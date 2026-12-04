# INT8 方案定稿说明（Python 阶段）

## 结论

- 原方案的 scale 基本保留，只改了一处：classifier 里 tanh 的输出从 2⁻⁴ 改为 2⁻⁷。
- MNIST 测试集 10,000 张：keep_all 99.35%（float 99.46%，−0.11 个百分点）；prune4 98.80%（float 98.99%，−0.19 个百分点）。
- `python/vit_int8.py` 是逐位模拟 RTL 的 INT8 golden model，RTL 要与它 bit-exact。

## 各项检查

1. Q/K 改 2⁻⁵：Q 最大 4.88、K 最大 4.68，超过 2⁻⁵ 的范围（±3.97），会饱和少量值；10,000 张准确率没有提升（99.30% vs 99.26%，在噪声范围内）。保持 2⁻⁴。
2. prob 用 UINT8、2⁻⁸：仍是 8 位整数，但乘法器要变成无符号×有符号；softmax 误差略小，准确率没有提升。保持 INT8、2⁻⁷，prob=1.0 时饱和到 127（0.992）。
3. tanh 输出 2⁻⁷：tanh 只在 ±1 之间，2⁻⁴ 只有 33 个等级。改为 2⁻⁷ 后 logits 的 scale 变为 2⁻¹⁴，argmax 不需要 requant，硬件不增加任何东西。准确率不变，tanh 和 logits 的误差略小。采用。
4. 激活统一 2⁻⁴：所有激活的最大值都在 ±8 以内（残差在第 6 个 block 最大 7.17，LN 输出最大 5.33，fc1 最大 5.07，classifier fc1 最大 5.85）。准确率只降 0.11 个百分点。确认可用。
5. 舍入：右移一律 `(x + 2^(s-1)) >>> s`（四舍五入，0.5 向正方向进位），再饱和；Python 用同样的整数表达式，不用 round()。离线量化用 floor(x·2^f + 0.5)。softmax 除法用 (e·2^f + sum/2) / sum，全部为非负数。LayerNorm 内部沿用 Q4.12 的截断和除法规则不变。

## 和 Q4.12 相比误差变大的地方

见 `results/stage_error_keep_all.txt`（200 张图，相对 float 的 RMS 误差，误差逐级累积）。

- Q4.12 全程在 1.3% 以内；INT8 从输入的 4.2% 开始，到第 6 个 block 约 12–15%。
- 第 1 个 block 里误差增加最多的步骤：V（9%）、prob（10%）、ctx（11%）、GELU（11%）、fc2（10%）。
- 后面几个 block 中最大的是 GELU/fc2（约 15%）、score 和 prob（约 15%）。
- 虽然中间误差大，最终 99.74% 的预测与 float 一致，准确率只降约 0.1 个百分点。

## 与前端（patch embedding 进 PL）的接口

block 1 的输入固定为：50×64 的 INT8，scale 2⁻⁴，token 0 是 CLS，1–49 是按行扫描的 patch。现在由 Python 量化得到；以后由 PL 前端产生同样格式的张量，后半部分不需要改。

## 之后可以做的优化

- 线性层权重目前统一 2⁻⁸，实际只用到 ±67；最大值小于 0.25 的层可以用 2⁻⁹。
- s3 score 第一版用 INT32。score 直接存 Q·Kᵀ 的累加值（1/4 并入 scale），|q·k| ≤ 128×128×16 = 2¹⁸，有符号 20 位即可。

## 前端：patch embedding 放进 PL（ViT_INT8_PSPL）

- PL 直接读 28×28 原图（8 位像素 0–255），不再需要 Python 预处理。
- 像素 q = p − 128，作为 INT8、2⁻⁷；硬件上就是把 p 的最高位取反。
- 软件归一化 x = (p/255 − 0.5)/0.5 折进卷积：W' = W × 128/127.5（INT8，2⁻⁸），b' = b + ΣW/255（INT32，2⁻¹⁵）。已在浮点下验证与原 embedding 一致（误差 1e-15）。
- 位置向量表 50×64：第 0 行是 CLS + 位置 0，其余是各 patch 的位置向量。用 INT8、2⁻⁷（最大 0.56）。patch 行在累加器里与卷积结果相加后只舍入一次；第 0 行右移 3 位得到 CLS token。
- 最初的做法是位置向量用 2⁻⁴、卷积结果先舍入再相加，prune4 准确率会降到 98.62%；改成上面的做法后恢复到 98.80%，存储位宽不变。
- 10,000 张测试图：keep_all 99.39%，prune4 98.80%。
- RTL：新增 patch_embed_50x64.v 和 frontend_microstage_pipeline.sv（p0 输入寄存器、p1 patch embedding），延迟从 89 拍变为 91 拍。block 1 之后的部分没有改动。
