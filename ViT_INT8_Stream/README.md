# ViT INT8, streaming hardware

INT8 MNIST Vision Transformer built from small, reusable compute units, the way it would be
built for an FPGA: each unit processes one token row (or one query row) at a time with a
few dot products per cycle, intermediate data sits in on-chip buffers (block RAM), and every
long computation is pipelined (adder trees, dividers and the square root one level per
cycle). Attention is computed one head at a time and pruned heads are skipped, so head
pruning shortens the computation.

The arithmetic is the INT8 model of ViT_INT8_PSPL unchanged (raw image in, power-of-two
scales, rounded right shifts, same lookup tables): the testbench checks every logit
bit-exactly against the Python golden model python/vit_int8.py.

## Structure

```text
pixels -> frontend -> block 1 -> ... -> block 6 -> final_stage -> logits, class
```

Stages are connected by valid/ready streams of token rows (50 rows of 64 INT8 values per
image, carrying the image id). Inside a block every unit runs at the same time on its own
image or head; units are connected by ping-pong buffers (pp_buf.sv) with row counts:

```text
rows in -> X -> LN1 -> H1 -> QKV -> [3 head slots] -> ATT -> C -> RES1 -> R1 -> LN2 -> H2
H2 -> FC1 + GELU -> G -> FC2 + residual (R1) -> Y -> rows out
```

- token relay: a unit starts on token t as soon as the previous unit has written it, so
  LN1, QKV (first head), RES1, LN2, FC1 and FC2 follow each other token by token, and a
  block passes token t on before it has finished token 49;
- head overlap: QKV fills a head slot while ATT works on the others, and ATT runs the
  rows of a head through SCORE, SUM, PROB, PV, each stage on a different row;
- image overlap: the next image enters as soon as a buffer bank is free (X has 3 banks
  because RES1 needs it until the attention is finished, the others 2);
- pruned heads are not computed (no Q/K/V, no attention; their context columns are 0).

| Unit | Work per cycle (parameter) | Cycles per image |
|---|---|---|
| LN1, LN2 | 8 elements (8 dividers), sums and square root pipelined | 9 per token |
| QKV | QC columns of each of Wq, Wk, Wv | kept heads x 50 x ceil(16/QC) |
| ATT | KEYS scores / exp / probabilities, PVC columns of P.V | kept heads x 50 x max(ceil(50/KEYS), ceil(16/PVC)) |
| RES1 | one row | 50 |
| FC1 + GELU | F1C columns (64 terms) | 50 x ceil(128/F1C) |
| FC2 + residual | F2C columns (128 terms) | 50 x ceil(64/F2C) |

The parallelism of every unit of every block is chosen per head mask by
`python3 python/alloc_search.py` (written to rtl/alloc_params.vh) so that all units of all
blocks take about the same time per image within a multiplier budget (default 3,484, the
number of the previous version). A configuration is selected at compile time with
`+define+ALLOC_<MASK>`; without a define the keep_all one is used.

Estimate (`python3 python/perf_model.py`; the testbench measures the real numbers):

| Mask, hardware | Cycles between results | Latency of one image | Matrix multipliers | Utilization |
|---|---|---|---|---|
| keep_all, keep_all | ~3,260 | ~35,500 | 3,404 | ~96% |
| prune4, prune4 | ~3,260 | ~32,800 | 3,340 | ~89% |
| prune4, keep_all | ~3,260 | ~32,100 | 3,404 | ~87% |

Exact integer results everywhere:

- LayerNorm: the mean and the variance come from the sums of q and q^2 of a token,
  sum((x - mean)^2) = sum(x^2) - 2 * mean * sum(x) + 64 * mean^2 (exact in integers); the
  square root and the division are pipelined (one result bit per stage).
- Softmax: SUM recomputes e = exp(score - row max) and sums the row; PROB recomputes e and
  divides with pipelined dividers; the row maximum is kept during SCORE.
- python/stream_model.py models these algorithms with the exact divider and square-root
  widths and checks them against the golden model (10,000 images, keep_all and prune4:
  identical logits).

## Running the testbench (Questa)

```text
vsim -c -do "do run_smoke.do; quit -f"            first image, all heads kept
vsim -c -do "do run_keep_all.do; quit -f"         20 images, all heads kept
vsim -c -do "do run_prune4.do; quit -f"           20 images, prune4 mask, prune4 hardware
vsim -c -do "do run_prune4_generic.do; quit -f"   20 images, prune4 mask, keep_all hardware
vsim -c -do "do run_stress.do; quit -f"           5 images, random input gaps and output backpressure
```

PASS means every logit and every class equals the golden model. The testbench also checks
the token rows of image 0 after the frontend and after every block against
`data/<case>/debug/embed.txt` and `bN.res2.txt`, and every write of image 0 into the
buffers H1, C, R1, H2 and G of every block against `bN.ln1/ctx/res1/ln2/gelu.txt`; the
first mismatch of each is printed, which locates a problem to one unit.

## RTL files

```text
rtl/int8_params.vh      sizes, element widths
rtl/int8_quant.vh       fraction bits and shifts (generated)
rtl/stream_params.vh    LayerNorm lanes, divider and square-root widths
rtl/alloc_params.vh     parallelism of the units per head mask (generated, alloc_search.py)
rtl/int8_math.vh        round_shift, saturation
rtl/exp_lut.vh          exp table, 129 entries (generated)
rtl/gelu_lut.vh         GELU table, 256 entries (generated)
rtl/tanh_lut.vh         tanh table, 256 entries (generated)
rtl/row_ram.sv          small RAM: registered read, per-lane write enables
rtl/pp_buf.sv           ping-pong image buffer with row counts, several consumers
rtl/dot_pipe.sv         pipelined dot product (multipliers + adder tree)
rtl/div_pipe.sv         pipelined restoring divider
rtl/isqrt_pipe.sv       pipelined integer square root
rtl/linear_engine.sv    linear layer over the rows of a buffer, weights in ROM
rtl/ln_unit.sv          streaming LayerNorm, one token after another
rtl/ln_engine.sv        LayerNorm over a small buffer (final stage)
rtl/qkv_unit.sv         Q/K/V of one head at a time into the head slots
rtl/att_unit.sv         attention of one head at a time: SCORE, SUM, PROB, PV
rtl/encoder_block.sv    one encoder block: units and buffers
rtl/frontend.sv         image input and patch embedding
rtl/final_stage.sv      final LayerNorms, classifier, argmax
rtl/vit_stream_top.sv   top level
tb/tb_vit.sv            testbench
```

## Folders

```text
python/vit_common.py       sizes, float weights, MNIST, float model
python/vit_int8.py         bit-exact INT8 model (golden reference) and scale settings
python/stream_model.py     the hardware algorithms, checked against the golden model
python/perf_model.py       cycle and multiplier estimate per head mask
python/alloc_search.py     parallelism of the units per head mask -> rtl/alloc_params.vh
python/export_rtl_data.py  ROM contents (mem/), test inputs and golden outputs (data/)
python/make_rtl_files.py   rtl/int8_quant.vh and the three lookup tables
python/eval_int8.py        accuracy on the test set
mem/                       ROM contents, one folder per block, patch_embed/, final/
weights_float/             float weights of the trained model
checkpoint/                trained PyTorch checkpoint
data/                      MNIST test set, exported images, labels and golden outputs
head_masks/                6 x 4 head masks (keep_all, prune4)
docs/                      design notes
```

## Regenerating the data

```text
cd python
python3 make_rtl_files.py               after any change of Int8Config
python3 export_rtl_data.py --samples 20
python3 alloc_search.py                 after a change of the head masks or the budget
```
