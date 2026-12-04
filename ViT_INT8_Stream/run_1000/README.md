# Large test run (1000 images)

Runs all RTL tests on the first 1000 MNIST test images and collects the results. Only Questa
(vlib, vlog, vsim) is needed: the images and golden outputs are already in data/ (exported with
make_data.py). Everything the run creates stays inside this
folder; the rest of the project is only read.

The run reads ../rtl, ../tb, ../mem and ../head_masks, so upload at least those four folders
together with run_1000/, keeping the same layout.

```text
bash run_1000/run_all.sh                 from the project root (or: cd run_1000; bash run_all.sh)
PARALLEL=1 bash run_1000/run_all.sh      simulations at the same time (one Questa license each)
```

Each 1000-image simulation takes about an hour.

| Test | Hardware | Head mask | Images |
|---|---|---|---|
| smoke | all heads | keep_all | 1 |
| keep_all | all heads | keep_all | 1000 |
| prune4 | pruned allocation | prune4 | 1000 |
| prune4_generic | all heads | prune4 | 1000 |
| stress | all heads, 30% random input gaps and backpressure | keep_all | 100 (STRESS_N) |

Every test compares every logit and class with the Python INT8 model, the token rows after the
frontend and every block, and every write of image 0 into the internal buffers.

Python golden model on these 1000 images (data/python_golden_accuracy.txt):
keep_all INT8 99.20% (float 99.30%), prune4 INT8 98.30% (float 98.60%).

Output:

```text
results/summary.txt    readable summary of all tests
results/summary.csv    the same as a table
logs/<test>.log        full simulation log of each test, logs/compile_*.log compile logs
```

To export a different number of images (on a machine with python3 and numpy, not needed for
the run): `python3 make_data.py --samples N` inside this folder.
