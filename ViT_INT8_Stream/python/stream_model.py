"""Integer model of the streaming RTL (rtl/ in this folder), written the way the hardware
computes: LayerNorm statistics from lane sums, a digit-by-digit square root, restoring
dividers of fixed width, softmax in passes (row max, row sum, probabilities), Q/K/V and
attention one head at a time with pruned heads skipped.

It must give exactly the same logits as the golden model vit_int8.Int8ViT; check_stream()
compares the two on many test images. Use it to check a change of the hardware algorithm
before it goes into the RTL.

    python3 stream_model.py --samples 2000
"""

import argparse

import numpy as np

from vit_common import BLOCKS, D, HEAD_DIM, HEADS, T, load_float_weights, load_mnist_test, read_head_mask
from vit_int8 import (GRID, INT8_MAX, INT8_MIN, INT32_MAX, INT32_MIN, LN_EPS, PATCH, PATCH_PIXELS, Q412_FRAC,
                      Int8Config, Int8ViT, quantize_weights, round_shift, sat, sat8)

# Divider widths used in the RTL (rtl/stream_params.vh).
LN_DIV_N, LN_DIV_D, LN_DIV_Q = 29, 16, 23     # |dx << 12| < 2^29, std < 2^16, |norm| < 2^23
SM_DIV_N, SM_DIV_D, SM_DIV_Q = 16, 14, 8      # numerator < 2^16, row sum < 2^14, quotient < 2^8
ISQRT_IN = 32                                 # (var + EPS) << 12 < 2^32


def div_restoring(num, den, n_w, d_w, q_w):
    """Unsigned restoring division as in rtl/div_pipe.sv. num, den: int64 arrays."""
    num = np.asarray(num, dtype=np.int64)
    den = np.asarray(den, dtype=np.int64)
    assert np.all(num >= 0) and np.all(num < (1 << n_w)), "divider numerator out of range"
    assert np.all(den > 0) and np.all(den < (1 << d_w)), "divider denominator out of range"
    rem = num >> q_w                       # top n_w - q_w bits
    assert np.all(rem < den), "divider quotient does not fit in q_w bits"
    q = np.zeros_like(num)
    for i in range(q_w - 1, -1, -1):
        rem = (rem << 1) | ((num >> i) & 1)
        ge = rem >= den
        rem = np.where(ge, rem - den, rem)
        q = (q << 1) | ge.astype(np.int64)
    return q


def isqrt_digits(x, in_w=ISQRT_IN):
    """floor(sqrt(x)), one result bit per step, as in rtl/isqrt_pipe.sv."""
    x = np.asarray(x, dtype=np.int64)
    assert np.all(x >= 0) and np.all(x < (1 << in_w)), "isqrt input out of range"
    rem = np.zeros_like(x)
    root = np.zeros_like(x)
    for i in range(in_w // 2 - 1, -1, -1):
        rem = (rem << 2) | ((x >> (2 * i)) & 3)
        trial = (root << 2) | 1
        ge = rem >= trial
        rem = np.where(ge, rem - trial, rem)
        root = (root << 1) | ge.astype(np.int64)
    return root


def layer_norm_stream(q, gamma, beta, in_shift, out_shift):
    """q: (..., 64) INT8. Statistics from the sums of q and q^2 (no second pass over dx)."""
    sq = q.sum(axis=-1, keepdims=True)
    sq2 = (q * q).sum(axis=-1, keepdims=True)
    s1 = sq << in_shift                   # sum(x),   x = q << in_shift
    s2 = sq2 << (2 * in_shift)            # sum(x^2)
    mean = s1 >> 6                        # floor, divide by D = 64
    sdx2 = s2 - 2 * mean * s1 + D * mean * mean      # = sum((x - mean)^2), exact
    var = (sdx2 >> 6) >> Q412_FRAC
    std = isqrt_digits((var + LN_EPS) << Q412_FRAC)
    dx = (q << in_shift) - mean
    num = dx << Q412_FRAC
    mag = div_restoring(np.abs(num), np.broadcast_to(std, num.shape), LN_DIV_N, LN_DIV_D, LN_DIV_Q)
    norm = np.where(num < 0, -mag, mag)   # truncate toward zero
    y = sat(((norm * gamma) >> Q412_FRAC) + beta, -(1 << 15), (1 << 15) - 1)
    return sat8(round_shift(y, out_shift))


class StreamViT(Int8ViT):
    """Same weights and tables as Int8ViT; only the algorithms that the RTL changes are replaced."""

    def layer_norm(self, x, weight, bias, f_in, f_out):
        return layer_norm_stream(np.asarray(x, dtype=np.int64), weight, bias, Q412_FRAC - f_in, Q412_FRAC - f_out)

    def attention(self, h, p, mask_row, taps=None, t=""):
        c, w = self.cfg, self.w
        n = h.shape[0]
        ctx = np.zeros((n, T, D), dtype=np.int64)
        for hd in range(HEADS):
            if not mask_row[hd]:
                continue                                    # pruned head: never computed
            cols = slice(hd * HEAD_DIM, (hd + 1) * HEAD_DIM)
            def proj(name, f_out):
                W = w[p + f"attention.{name}.weight"][cols]
                b = w[p + f"attention.{name}.bias"][cols]
                return sat8(round_shift(h @ W.T + b, c.f_ln + c.f_w - f_out))
            q, k, v = proj("wq", c.f_qk), proj("wk", c.f_qk), proj("wv", c.f_v)
            score = q @ k.transpose(0, 2, 1)                              # SCORE pass
            rowmax = score.max(axis=-1, keepdims=True)
            cen = sat(round_shift(score - rowmax, 2 * c.f_qk + 2 - c.f_exp_in), INT8_MIN, 0)
            e = self.exp_lut[-cen]
            esum = e.sum(axis=-1, keepdims=True)                        # SUM pass
            num = (e << c.f_p) + (esum >> 1)
            prob = np.minimum(div_restoring(num, np.broadcast_to(esum, num.shape), SM_DIV_N, SM_DIV_D, SM_DIV_Q),
                              self.prob_max)                            # PROB pass
            ctx[:, :, cols] = sat8(round_shift(prob @ v, c.f_p + c.f_v - c.f_x))   # PV pass
        return ctx


def check_stream(samples, cases):
    cfg = Int8Config()
    wq = quantize_weights(load_float_weights(), cfg)
    gold, stream = Int8ViT(wq, cfg), StreamViT(wq, cfg)
    images, labels = load_mnist_test(samples)
    for case in cases:
        mask = read_head_mask(case)
        bad = 0
        for i in range(0, samples, 250):
            lg, _ = gold.forward_images(images[i:i + 250], mask)
            ls, _ = stream.forward_images(images[i:i + 250], mask)
            bad += int(np.any(lg != ls, axis=1).sum())
        print(f"[{case}] images={samples} logits mismatches={bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check the streaming-RTL algorithms against the golden model.")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--cases", nargs="*", default=["keep_all", "prune4"])
    args = ap.parse_args()
    check_stream(args.samples, args.cases)
