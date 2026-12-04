"""Cycle and multiplier model of the streaming RTL (rtl/), used by alloc_search.py.

Unit parallelism of one block (rtl/alloc_params.vh):
    qc    Q/K/V: columns of each of Wq, Wk, Wv per cycle (64-term dot products)
    keys  scores per cycle (16-term dot products); also the softmax lanes
    pvc   P.V: columns per cycle (50-term dot products)
    f1c   FC1: columns per cycle (64-term dot products)
    f2c   FC2: columns per cycle (128-term dot products)
A column group that is not full (e.g. 16 columns, 3 per cycle) still takes a cycle.

Time between results: every unit handles one image (or one head) after the other, so the
pipeline delivers an image every max(unit time per image) cycles. Latency: a token-level
model of one image going through an empty pipeline (each unit starts on token t when the
previous unit has finished it). Both are estimates within a few percent; the testbench
measures the real numbers.

    python3 perf_model.py                    # uses rtl/alloc_params.vh as written
"""

import math

from vit_common import BLOCKS, HEADS, MASK_DIR, read_head_mask

T, D, DFF, HD, PATCHES, IMG = 50, 64, 128, 16, 49, 28
LN_LANES = 8

# pipeline latencies of the units (cycles), from the RTL
LAT_LIN64, LAT_LIN128, LAT_LIN16 = 3 + 6, 3 + 7, 3 + 4
LAT_LN = 1 + 7 + 2 + 17 + 1 + 1 + 1 + 23 + 2       # read, sums, mean/var, sqrt, FIFO, divider, write
LN_TOKEN = D // LN_LANES + 1                        # cycles per token (one bubble)
ATT_HEAD_EXTRA = 15                                 # stage switch and drain per head
ATT_FILL = 1 + 1 + 5 + 1 + 1 + 3 + 1 + 1 + 9 + 2    # first row through SCORE, SUM, PROB


def ceil(a, b):
    return -(-a // b)


def unit_times(p, k):
    """Cycles per image of every unit of a block with k kept heads."""
    att_row = max(ceil(T, p["keys"]), ceil(HD, p["pvc"]))
    return {
        "LN1": T * LN_TOKEN + LAT_LN,
        "QKV": k * (T * ceil(HD, p["qc"]) + LAT_LIN64 + 2) if k else 2,
        "ATT": k * (T * att_row + ATT_HEAD_EXTRA) if k else 3,
        "RES1": T + 3,
        "LN2": T * LN_TOKEN + LAT_LN,
        "FC1": T * ceil(DFF, p["f1c"]) + LAT_LIN64 + 1,
        "FC2": T * ceil(D, p["f2c"]) + LAT_LIN128 + 3,
    }


def block_mults(p):
    return {
        "Q/K/V": 3 * D * p["qc"],
        "score": HD * p["keys"],
        "P.V": T * p["pvc"],
        "FC1": D * p["f1c"],
        "FC2": DFF * p["f2c"],
    }


LN_MULTS = 2 * (D + LN_LANES)      # per block: 64 squares + 8 gamma multipliers per LayerNorm


def frontend_time(pec):
    return IMG + 2 + PATCHES * ceil(D, pec) + LAT_LIN16 + 2 + 3 * T


def block_latency(p, k, arrive):
    """Token-level model of one image in an empty block. arrive[t]: cycle token t arrives.
    Returns the cycles at which the 50 output rows leave."""
    # LN1, one token per LN_TOKEN cycles
    ln1, t_free = [], 0
    for t in range(T):
        start = max(arrive[t], t_free)
        t_free = start + LN_TOKEN
        ln1.append(start + LAT_LN)
    # heads
    per_row_qkv = ceil(HD, p["qc"])
    att_row = max(ceil(T, p["keys"]), ceil(HD, p["pvc"]))
    res_in = ln1                                    # rows that RES1 waits for (no heads: LN1 done)
    q_done = 0
    a_free = 0
    for h in range(k):
        # Q/K/V of head h (head 0 follows LN1 row by row)
        t_q = q_done
        for t in range(T):
            t_q = max(t_q, ln1[t]) + per_row_qkv
        q_done = t_q + LAT_LIN64 + 2
        # attention of head h starts when its slot is full and the previous head is done
        a_start = max(q_done, a_free)
        rows = [a_start + ATT_FILL + att_row * (t + 1) + 10 for t in range(T)]
        a_free = rows[-1] + 5
        res_in = rows
    # RES1, LN2, FC1, FC2 row by row
    out, f1_free, f2_free, ln2_free = [], 0, 0, 0
    f1_row = ceil(DFF, p["f1c"])
    f2_row = ceil(D, p["f2c"])
    for t in range(T):
        r1 = res_in[t] + 2
        l2s = max(r1, ln2_free)
        ln2_free = l2s + LN_TOKEN
        l2 = l2s + LAT_LN
        f1s = max(l2, f1_free)
        f1_free = f1s + f1_row
        f1 = f1_free + LAT_LIN64 + 1
        f2s = max(f1, f2_free)
        f2_free = f2s + f2_row
        f2 = f2_free + LAT_LIN128 + 2
        out.append(f2 + 3)
    return out


def model(params, pec, mask):
    """params: list of 6 dicts. Returns (cycles between results, latency, unit times per block)."""
    times = [unit_times(params[b], int(mask[b].sum())) for b in range(BLOCKS)]
    fe = frontend_time(pec)
    interval = max([fe] + [max(t.values()) for t in times])
    rows = [fe - 3 * T + 3 * (t + 1) for t in range(T)]      # frontend sends its rows at the end
    for b in range(BLOCKS):
        rows = block_latency(params[b], int(mask[b].sum()), rows)
    final = rows[0] + 2 * 70 + (D + LAT_LIN64 + 2) + (10 + LAT_LIN64 + 2) + 2
    return interval, final, times


def parse_alloc(path):
    """Read the configurations of rtl/alloc_params.vh: {name: (params, pec)}."""
    import re
    text = path.read_text()
    configs = {}
    for m in re.finditer(r"// config (\w+)\n(.*?)// end (\w+)", text, re.S):
        body = m.group(2)
        vals = {k: [int(v) for v in re.search(rf"ALLOC_{k.upper()}\s+'\{{([^}}]*)\}}", body).group(1).split(",")]
                for k in ("qc", "keys", "pvc", "f1c", "f2c")}
        pec = int(re.search(r"ALLOC_PEC\s+(\d+)", body).group(1))
        params = [{k: vals[k][b] for k in vals} for b in range(BLOCKS)]
        configs[m.group(1)] = (params, pec)
    return configs


def report(name, params, pec, mask):
    interval, latency, times = model(params, pec, mask)
    mults = [sum(block_mults(p).values()) for p in params]
    total = sum(mults) + 16 * pec
    print(f"[{name}] kept heads {[int(k) for k in mask.sum(axis=1)]}")
    for b in range(BLOCKS):
        t = times[b]
        busiest = max(t.values())
        print(f"  block {b + 1}: {params[b]}  multipliers {mults[b]:4d}  unit cycles/image " +
              " ".join(f"{u}={v}" for u, v in t.items()) + f"  -> {busiest}")
    print(f"  frontend {frontend_time(pec)} cycles/image (PEC={pec})")
    print(f"  matrix multipliers {total} (+ LayerNorm {BLOCKS * LN_MULTS})")
    print(f"  cycles between results ~ {interval}, latency of one image ~ {latency}")
    work = sum(T * 3 * HD * D * int(mask[b].sum()) + T * T * HD * 2 * int(mask[b].sum()) + 2 * T * D * DFF
               for b in range(BLOCKS))
    print(f"  multiplier utilization ~ {work / (sum(mults) * interval):.0%}")


if __name__ == "__main__":
    from vit_common import ROOT
    configs = parse_alloc(ROOT / "rtl" / "alloc_params.vh")
    for case in sorted(p.stem for p in MASK_DIR.glob("*.txt")):
        mask = read_head_mask(case)
        for name, (params, pec) in configs.items():
            report(f"mask {case}, hardware {name}", params, pec, mask)
