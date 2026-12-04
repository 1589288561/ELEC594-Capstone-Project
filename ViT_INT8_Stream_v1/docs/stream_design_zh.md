# ViT INT8 流式硬件：设计说明

## 1. 和 ViT_INT8_PSPL 的区别

| | ViT_INT8_PSPL | ViT_INT8_Stream（本版本） |
|---|---|---|
| 每拍做多少 | 每一级一拍算完整张图（50×64） | 每个单元一次处理一个 token 行（或一个 query 行），每拍算几列 |
| 吞吐 / 延迟 | 每拍一张，延迟 91 拍 | 约每 2.1 万拍一张，延迟约 13 万拍（全部 head 保留） |
| attention | 4 个 head 同时算，mask 只置零 | head 串行，被剪掉的 head 直接跳过，剪枝减少周期 |
| 中间数据 | 全部在流水线寄存器里 | 放在片上 buffer（block RAM）里 |
| 除法、开方 | 一拍内组合完成 | 多拍流水（每级算出一位），结果不变 |
| 算术 | INT8，2 的幂 scale | **完全相同**，golden 不变 |

## 2. 整体结构

```
像素（每次一行 28 个） -> frontend -> block 1 -> ... -> block 6 -> final_stage -> logits、类别
```

- 各级之间用 valid/ready 握手，每次传一个 token 行（64 个 INT8），带 image id。
- 每一级一次处理一张图，处理完发出去再接下一张；最多 8 张图同时在不同的级里。
- 吞吐由最慢的一级决定。

## 3. 一个 block 内部（一次一张图，按阶段顺序执行）

| 阶段 | 做什么 | 每拍做多少 | 拍数（约） |
|---|---|---|---|
| IN | 接收 50 行，存进 X buffer | 一行 | 50 行 |
| LN1 | X → H | 8 个元素 | 2 遍 × 400 |
| 每个保留的 head：QKV | H 的一行 × Wq、Wk、Wv 的这个 head 的 16 列 | Q、K、V 各一列（3 个 64 项点积） | 800 |
| SCORE | q[t] · k[j] | 一行 query 的 5 个 key（5 个 16 项点积） | 500 |
| SUM | exp(score − 行最大值)，行求和 | 5 个元素 | 500 |
| PROB | prob = (e·128 + sum/2) / sum | 5 个元素（5 个除法器） | 500 |
| PV | ctx[t][c] = prob[t] · V 的第 c 列 | 一列（50 项点积） | 800 |
| RES1 | X = sat8(X + ctx)，被剪 head 的列按 0 算 | 一行 | 50 |
| LN2 | X → H | 8 个元素 | 2 遍 × 400 |
| FC1 + GELU | H → G | 2 列（2 个 64 项点积） | 3200 |
| FC2 + 残差 | G、X → H | 1 列（128 项点积） | 3200 |
| OUT | 发送 H 的 50 行 | 一行 | 每行 3 拍 |

每个阶段另外有几拍流水线延迟。全部 head 保留时一个 block 约 21,000 拍，每剪掉一个 head 少约 3,150 拍。
`python3 python/perf_model.py` 按 mask 给出估算，TB 打印实测值。

乘法器（每个 block）：Q/K/V 192、score 80、P·V 50、FC1 128、FC2 128、LayerNorm 32，约 610 个；
加上 patch embedding 和分类器，全部约 3,800 个。

## 4. 存储

| buffer | 大小 | 用途 |
|---|---|---|
| X | 50 × 64 INT8 | block 输入；RES1 之后存残差 1 的结果 |
| H | 50 × 64 INT8 | LN1 / LN2 的输出；FC2 之后存 block 输出 |
| C | 50 × 64 INT8 | 各 head 的 ctx |
| G | 50 × 128 INT8 | FC1 + GELU 的输出 |
| Q | 50 × 16 | 当前 head 的 Q |
| K | 5 个 bank × 10 行 × 16 | key j 放在 bank j % 5、第 j / 5 行，一拍读出 5 个 key |
| Vᵀ | 16 × 50 | V 转置存放，一行就是 V 的一列，P·V 一拍读一列 |
| score | 500 × 5 个 20 位 | 一个字 = 一行里的 5 个 score |
| prob | 50 × 50 INT8 | P·V 一拍读一整行 |

权重和偏置放在 ROM 里（`mem/` 下的文件，`$readmemh` 初始化）。

## 5. 结果为什么和 golden 完全一致

- **LayerNorm**：sum((x − mean)²) = sum(x²) − 2·mean·sum(x) + 64·mean²，整数下完全成立，所以一遍就能算出方差；开方和除法用逐位流水实现，结果和 Python 的 `isqrt`、截断除法相同。
- **softmax**：SCORE 时顺便求出行最大值；SUM 和 PROB 各重新查一次 exp 表（结果相同）；除法器每级算出商的一位。
- **位宽**：除法器和开方的输入、输出范围由 `python/stream_model.py` 在 10,000 张图上检查（keep_all、prune4，logits 全部一致）。

## 6. 验证方法

- `run_smoke.do`：1 张图；`run_keep_all.do`、`run_prune4.do`：20 张图；`run_stress.do`：5 张图，输入随机空拍、输出随机反压（30%）。
- TB 记分：按 image id 比对 10 个 logits 和类别，检查缺失、重复、超时。
- 逐级检查：图 0 经过 frontend 和每个 block 后的 token 行，和 `data/<case>/debug/` 里的 `embed.txt`、`bN.res2.txt` 比对，报告每一级第一处不一致。
- 性能：打印每张图的延迟和相邻结果的间隔，和 `perf_model.py` 对照。

## 7. 之后可以做的优化

1. head 循环内重叠：算 head h 的 attention 时同时算 head h+1 的 Q/K/V。
2. block 内分两段：attention 部分和 MLP 部分用 ping-pong buffer 隔开，同时处理两张图。
3. 按 mask 和计算量在 block 之间、单元之间重新分配乘法器。
4. block 6 只算 token 0 的 attention 行和 MLP。
5. 各阶段之间流水重叠（例如 SCORE / SUM / PROB / PV 按行接力）。
