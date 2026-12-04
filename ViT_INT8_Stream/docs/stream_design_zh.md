# ViT INT8 流式硬件：设计说明（v2）

## 1. 和前两个版本的区别

| | ViT_INT8_PSPL | Stream v1 | Stream v2（本版本） |
|---|---|---|---|
| 并行方式 | 每级一拍算完整张图 | 每级一次一张图，级内各阶段顺序执行 | 级内所有单元同时工作，各自处理不同的 token / head / 图 |
| 吞吐（keep_all） | 每拍一张 | 约 21,045 拍一张 | 约 3,260 拍一张（模型估计） |
| 延迟（keep_all） | 91 拍 | 128,934 拍 | 约 35,500 拍（模型估计） |
| 乘法器利用率 | — | 约 14% | 约 96%（keep_all），约 89%（prune4） |
| attention | 4 个 head 同时算，mask 只置零 | head 串行，剪掉的 head 跳过 | 同 v1，另外下一个 head 的 Q/K/V 和当前 head 的 attention 同时算 |
| 算术 | INT8，2 的幂 scale | 完全相同 | 完全相同，golden 不变 |

乘法器总数和 v1 相同量级（预算 3,484，keep_all 实际用 3,404），吞吐约 6.5 倍。

## 2. 整体结构

```
像素 -> frontend -> block 1 -> ... -> block 6 -> final_stage -> logits、类别
```

- 各级之间用 valid/ready 传 token 行（64 个 INT8，带 image id）。
- block 一算完 token t 就往下一级送，不等 token 49，所以下一个 block 在上一个 block 还没算完时就开始工作。

## 3. 一个 block 内部

```
rows in -> X -> LN1 -> H1 -> QKV -> [3 个 head 槽] -> ATT -> C -> RES1 -> R1 -> LN2 -> H2
H2 -> FC1 + GELU -> G -> FC2 + 残差(R1) -> Y -> rows out
```

- X、H1、C、R1、H2、G、Y 都是 pp_buf：每个 bank 放一张图，带"已完成行数"。生产者写完一行，行数加一；消费者只要行数 > t 就能读第 t 行。
- 一个 bank 只有在所有消费者都用完之后才释放。X 有两个消费者（LN1、RES1），RES1 要等整个 attention 算完才用完 X，所以 X 用 3 个 bank，其它用 2 个。
- 每个单元一次处理一张图（QKV、ATT 一次处理一个 head），处理完就去拿下一张；只要下一张图的输入 bank 和自己的输出 bank 都可用，就马上开始。

### 3.1 三种衔接

| 衔接 | 怎么做到的 |
|---|---|
| 步骤与步骤 | 行数接力：LN1 → QKV（第一个 head）、RES1 → LN2 → FC1 → FC2 都是逐 token 跟着前一个单元走 |
| head 与 head | QKV 往一个槽写下一个 head 的 Q/K/V，ATT 同时读其它槽算当前 head（共 3 个槽，QKV 不用等 ATT）；ATT 内部 SCORE、SUM、PROB、PV 四段各处理不同的行，段与段之间有 4 行缓冲，足够盖住除法器和加法树的流水延迟 |
| 图与图 | ping-pong bank：上一张图还在后面的单元里时，下一张图已经进入前面的单元 |

### 3.2 各单元每张图的拍数

| 单元 | 每拍做多少（参数） | 每张图拍数 |
|---|---|---|
| LN1、LN2 | 8 个元素（8 个除法器），求和与开方流水 | 每 token 9 拍，约 505 |
| QKV | Wq、Wk、Wv 各 QC 列 | 保留 head 数 × 50 × ceil(16/QC) |
| ATT | KEYS 个 score / exp / 概率，PVC 列 P·V | 保留 head 数 × 50 × max(ceil(50/KEYS), ceil(16/PVC)) |
| RES1 | 一行 | 50 |
| FC1 + GELU | F1C 列（64 项） | 50 × ceil(128/F1C) |
| FC2 + 残差 | F2C 列（128 项） | 50 × ceil(64/F2C) |

吞吐由最慢的单元决定，所以要让各单元拍数接近。

## 4. 按 mask 分配乘法器

`python/alloc_search.py`：给定乘法器预算，找最小的目标拍数 T，使每个 block 的每个单元都用最少的并行度在 T 拍内算完一张图；被剪掉 head 的 block 需要的 QKV、ATT 乘法器更少。结果写进 `rtl/alloc_params.vh`，每个 mask 一组，编译时用 `+define+ALLOC_<MASK>` 选择（不加就是 keep_all）。

| 配置 | QC | KEYS（block 1–6） | PVC | F1C | F2C | PEC |
|---|---|---|---|---|---|---|
| keep_all | 1 | 4,4,4,4,4,4 | 1 | 2 | 1 | 2 |
| prune4 | 1 | 4,2,3,4,3,4 | 1 | 2 | 1 | 2 |

prune4 的 block 1、4、6 仍保留全部 head，所以吞吐和 keep_all 一样（约 3,260 拍），但少用约 64 个乘法器，延迟短约 2,700 拍。keep_all 的硬件也能跑 prune4 的 mask（`run_prune4_generic.do`），结果一样正确，只是那几个 block 的 attention 单元有空闲。

## 5. 精确的整数算法（和 v1 相同）

- LayerNorm：Σ(x−mean)² = Σx² − 2·mean·Σx + 64·mean²，开方和除法用逐位流水。
- Softmax：SCORE 时记下行最大值；SUM 查 exp 表并求和；PROB 用 KEYS 个流水除法器算 min(((e<<7)+sum/2)/sum, 127)。
- `python/stream_model.py` 用同样的位宽模拟这些算法，10,000 张图 keep_all、prune4 的 logits 与 golden 完全相同。

## 6. 仍然存在的空闲

- 流水线填充和排空：一张图刚进入或流水线刚启动时，后面的单元还没有数据。
- LN1、LN2、RES1、frontend、final_stage 每张图只用几百拍，大部分时间在等（它们的乘法器很少）。
- block 6 只有 token 0 送到 final_stage，后面 49 个 token 的 RES1 之后的计算可以省掉（暂不做）。
