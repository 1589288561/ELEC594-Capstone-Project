"""Cycle and multiplier estimate of the streaming RTL (rtl/), per head mask.

Each phase of a block is a loop with one issue per cycle plus a pipeline latency; the
numbers below follow the RTL (stream_params.vh) and are accurate to a few cycles per phase.
The testbench prints the measured latency and the cycles between results; compare them
with this model.

    python3 perf_model.py                 # keep_all and every mask in head_masks/
    python3 perf_model.py --cases prune4
"""

import argparse
import math

from vit_common import BLOCKS, MASK_DIR, read_head_mask

T, D, DFF, HD, PATCHES, IMG = 50, 64, 128, 16, 49, 28
FC1_COLS, SCORE_KEYS, LN_LANES = 2, 5, 8
LN_DIV_Q, SM_DIV_Q, ISQRT_STAGES = 23, 8, 16


def lin_cycles(rows, groups, in_dim):
    """linear_engine run: rows * groups issues, latency 3 + clog2(in_dim), start and done."""
    return rows * groups + 3 + math.ceil(math.log2(in_dim)) + 2


def ln_cycles(n_tok):
    per_pass = n_tok * (D // LN_LANES)
    pass1 = per_pass + 5 + ISQRT_STAGES + 1       # lane sums, token sums, variance, square root
    pass2 = per_pass + 1 + LN_DIV_Q + 1 + 1       # row read, divider, scaling, last write
    return pass1 + pass2 + 2


def head_cycles():
    qkv = lin_cycles(T, HD, D)
    score = T * (T // SCORE_KEYS) + 1 + 1 + math.ceil(math.log2(HD)) + 1
    sm_sum = T * (T // SCORE_KEYS) + 4 + 1
    sm_prob = T * (T // SCORE_KEYS) + 3 + SM_DIV_Q + 1 + 1
    pv = T * HD + 1 + 1 + math.ceil(math.log2(T)) + 2
    return {"QKV": qkv, "SCORE": score, "SUM": sm_sum, "PROB": sm_prob, "PV": pv}


def block_phases(kept_heads):
    h = sum(head_cycles().values()) + 2
    return {
        "IN": 3 * T,                          # rows arrive from the previous stage, 3 cycles each
        "LN1": ln_cycles(T),
        "HEADS": kept_heads * h,
        "RES1": T + 3,
        "LN2": ln_cycles(T),
        "FC1": lin_cycles(T, DFF // FC1_COLS, D),
        "FC2": lin_cycles(T, D, DFF) + 2,
        "OUT": 3 * T,
    }


def frontend_cycles():
    return IMG + 2 + lin_cycles(PATCHES, D, 16) + 2 + 3 * T


def final_cycles():
    return 3 * T + 2 * ln_cycles(1) + lin_cycles(1, D, D) + lin_cycles(1, 10, D) + 2


MULTIPLIERS = {   # INT8 x INT8 multipliers per block (the LayerNorm and gamma ones are wider)
    "Q/K/V (3 columns x 64 terms)": 3 * D,
    "score (5 keys x 16 terms)": SCORE_KEYS * HD,
    "P.V (1 column x 50 terms)": T,
    "FC1 (2 columns x 64 terms)": FC1_COLS * D,
    "FC2 (1 column x 128 terms)": DFF,
    "LayerNorm x2 (8 squares + 8 gamma)": 2 * 2 * LN_LANES,
}


def report(case):
    mask = read_head_mask(case)
    print(f"[{case}] kept heads per block: {[int(k) for k in mask.sum(axis=1)]}")
    blocks = []
    for b in range(BLOCKS):
        ph = block_phases(int(mask[b].sum()))
        blocks.append(sum(ph.values()))
        print(f"  block {b + 1}: {blocks[-1]:6d} cycles  " + "  ".join(f"{k}={v}" for k, v in ph.items()))
    fe, fi = frontend_cycles(), final_cycles()
    print(f"  frontend {fe} cycles, final stage {fi} cycles")
    # A stage receives the rows while the previous stage sends them, so IN is not counted twice.
    print(f"  latency of one image   ~ {fe + sum(blocks) - BLOCKS * 3 * T + fi - 3 * T} cycles")
    print(f"  cycles between results ~ {max([fe, fi] + blocks)} (slowest stage)")


def main():
    ap = argparse.ArgumentParser(description="Cycle and multiplier estimate of the streaming RTL.")
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()
    cases = args.cases or sorted(p.stem for p in MASK_DIR.glob("*.txt"))
    print("Multipliers per block:")
    for k, v in MULTIPLIERS.items():
        print(f"  {k:38s} {v}")
    per_block = sum(MULTIPLIERS.values())
    print(f"  total per block {per_block}; 6 blocks + patch embedding (16) + classifier (64) + "
          f"final LayerNorms (32) = {6 * per_block + 16 + 64 + 32}")
    print("Per head:", head_cycles())
    for case in cases:
        report(case)


if __name__ == "__main__":
    main()
