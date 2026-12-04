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
image, carrying the image id). Each stage holds one image, so up to eight images are in
flight; the slowest stage sets the time between results.

One encoder block works in phases:

| Phase | Unit | Work per cycle | Cycles |
|---|---|---|---|
| IN | | receive one row | 50 rows |
| LN1 | ln_engine | 8 elements | 2 passes x 400 |
| per kept head: QKV | 3 x linear_engine | one column of Wq, Wk, Wv (3 x 64 terms) | 800 |
| per kept head: SCORE | head_engine | 5 keys of one query row (5 x 16 terms) | 500 |
| per kept head: SUM | head_engine | 5 exp values of a row | 500 |
| per kept head: PROB | head_engine | 5 probabilities (5 dividers) | 500 |
| per kept head: PV | head_engine | one column of V (50 terms) | 800 |
| RES1 | | one row | 50 |
| LN2 | ln_engine | 8 elements | 2 passes x 400 |
| FC1 + GELU | linear_engine | 2 columns (2 x 64 terms) | 3200 |
| FC2 + residual | linear_engine | 1 column (128 terms) | 3200 |
| OUT | | one row | 50 rows |

Plus a few cycles of pipeline latency per phase. `python3 python/perf_model.py` gives the
estimate per block and mask (about 21,000 cycles per block with all heads, about 3,150 fewer
per pruned head); the testbench prints the measured latency and the cycles between results.

Multipliers per block: Q/K/V 192, score 80, P.V 50, FC1 128, FC2 128, LayerNorm 32, i.e.
about 610; about 3,800 in total with the patch embedding and the classifier.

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
vsim -c -do "do run_smoke.do; quit -f"      first image, all heads kept
vsim -c -do "do run_keep_all.do; quit -f"   20 images, all heads kept
vsim -c -do "do run_prune4.do; quit -f"     20 images, 4 heads pruned
vsim -c -do "do run_stress.do; quit -f"     5 images, random input gaps and output backpressure
```

PASS means every logit and every class equals the golden model. The testbench also checks
the token rows of image 0 after the frontend and after every block against
`data/<case>/debug/embed.txt` and `bN.res2.txt` and reports the first wrong row of each
stage, which locates a problem to one stage.

## RTL files

```text
rtl/int8_params.vh      sizes, element widths
rtl/int8_quant.vh       fraction bits and shifts (generated)
rtl/stream_params.vh    parallelism of the units, divider and square-root widths
rtl/int8_math.vh        round_shift, saturation
rtl/exp_lut.vh          exp table, 129 entries (generated)
rtl/gelu_lut.vh         GELU table, 256 entries (generated)
rtl/tanh_lut.vh         tanh table, 256 entries (generated)
rtl/row_ram.sv          buffer RAM: registered read, per-lane write enables
rtl/dot_pipe.sv         pipelined dot product (multipliers + adder tree)
rtl/div_pipe.sv         pipelined restoring divider
rtl/isqrt_pipe.sv       pipelined integer square root
rtl/linear_engine.sv    linear layer over the rows of a buffer, weights in ROM
rtl/ln_engine.sv        LayerNorm over the rows of a buffer
rtl/head_engine.sv      one attention head: Q/K/V, scores, softmax, P.V
rtl/encoder_block.sv    one encoder block, phase control, buffers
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
```
