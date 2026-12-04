"""Bit-exact Python model of the INT8 RTL (the golden reference for the testbench).

Number format: a stored integer n with fraction bits f means the real value n * 2^-f.
Activations and weights are INT8; products are accumulated in INT32; biases are INT32
at the accumulator scale. Every change of scale is a right shift with the rounding rule
of round_shift(), followed by saturation. All scales are powers of two fixed offline.

LayerNorm reuses the Q4.12 datapath: the INT8 input is shifted up to Q4.12, normalized
exactly as in the Q4.12 design, and rounded back to INT8.

The patch embedding is part of the integer model: raw 8-bit pixels go in, the software
normalization (p / 255 - 0.5) / 0.5 is folded into the convolution weights and bias, and
the CLS token and position embedding are added as INT8 constants.
"""

import math
from dataclasses import dataclass, asdict

import numpy as np

from vit_common import BLOCKS, D, DFF, HEAD_DIM, HEADS, N_CLASSES, T, gelu

IMG = 28
PATCH = 4
GRID = IMG // PATCH            # 7 x 7 patches
PATCH_PIXELS = PATCH * PATCH   # 16

INT8_MIN, INT8_MAX = -128, 127
UINT8_MAX = 255
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
Q412_FRAC = 12
Q412_MIN, Q412_MAX = -(1 << 15), (1 << 15) - 1
LN_EPS = 1          # added to the variance in Q4.12 LSBs, as in the Q4.12 design
EXP_OUT_FRAC = 8    # exp table output: 0 .. 256 (9 bit), 256 = 1.0


@dataclass(frozen=True)
class Int8Config:
    f_pix: int = 7      # pixel input: q = p - 128 (INT8), value q * 2^-7
    f_w_pe: int = 8     # patch-embedding convolution weights (folded)
    f_pos: int = 7      # position-embedding table (row 0 also holds the CLS token)
    f_x: int = 4        # residual stream: block input/output, residual 1, ctx, fc2 output
    f_ln: int = 4       # LayerNorm outputs
    f_qk: int = 4       # Q and K
    f_v: int = 4        # V
    f_exp_in: int = 4   # centered score fed to the exp table (clamped to <= 0)
    f_p: int = 7        # softmax probabilities
    prob_unsigned: bool = False  # True: prob stored as UINT8 (0 .. 255)
    f_fc1: int = 4      # fc1 output = GELU input
    f_gelu: int = 4     # GELU output = fc2 input
    f_cfc1: int = 4     # classifier fc1 output = tanh input
    f_tanh: int = 7     # tanh output = classifier fc2 input (|tanh| <= 1)
    f_w: int = 8        # weights of every linear layer except classifier fc2
    f_w_cfc2: int = 7   # classifier fc2 weights


# ---------------------------------------------------------------- integer helpers

def sat(x, lo, hi):
    return np.clip(x, lo, hi).astype(np.int64)


def sat8(x):
    return sat(x, INT8_MIN, INT8_MAX)


# Right shift by s with round-half-up: (x + 2^(s-1)) >>> s. numpy '>>' on int64 is an
# arithmetic shift (floor), exactly like '>>>' on a signed value in SystemVerilog.
def round_shift(x, s):
    x = np.asarray(x, dtype=np.int64)
    if s > 0:
        return (x + (1 << (s - 1))) >> s
    return x << (-s)


# Float -> integer with f fraction bits: round half up, then saturate. Used offline only.
def quantize(x, f, lo, hi):
    return sat(np.floor(np.asarray(x, dtype=np.float64) * (1 << f) + 0.5), lo, hi)


def isqrt(n):
    n = np.asarray(n, dtype=np.int64)
    r = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > n, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


# Integer division rounding toward zero, like Verilog '/' on signed values.
def trunc_div(a, b):
    q = np.abs(a) // np.abs(b)
    return np.where((a < 0) != (b < 0), -q, q)


# ---------------------------------------------------------------- tables

# exp table, input index i = 0 .. 128 means x = -i * 2^-f_in; output in 2^-8 (0 .. 256).
def build_exp_lut(cfg):
    i = np.arange(0, 129, dtype=np.int64)
    return quantize(np.exp(-i / (1 << cfg.f_exp_in)), EXP_OUT_FRAC, 0, 1 << EXP_OUT_FRAC)


# 256-entry tables indexed by (input + 128).
def build_gelu_lut(cfg):
    i = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    return quantize(gelu(i / (1 << cfg.f_fc1)), cfg.f_gelu, INT8_MIN, INT8_MAX)


def build_tanh_lut(cfg):
    i = np.arange(INT8_MIN, INT8_MAX + 1, dtype=np.int64)
    return quantize(np.tanh(i / (1 << cfg.f_cfc1)), cfg.f_tanh, INT8_MIN, INT8_MAX)


# ---------------------------------------------------------------- weights

LINEAR_LAYERS = ["attention.wq", "attention.wk", "attention.wv", "fc1", "fc2"]
NORM_LAYERS = ["norm1", "norm2"]


# Float weights -> integer weights. Linear weights INT8; biases INT32 at the scale of the
# accumulator they are added to (input fraction bits + weight fraction bits); LayerNorm
# gamma/beta stay 16-bit Q4.12.
def quantize_weights(w, cfg):
    q = {}
    in_frac = {"attention.wq": cfg.f_ln, "attention.wk": cfg.f_ln, "attention.wv": cfg.f_ln,
               "fc1": cfg.f_ln, "fc2": cfg.f_gelu}
    for b in range(BLOCKS):
        p = f"encoder.{b}."
        for name in LINEAR_LAYERS:
            q[p + name + ".weight"] = quantize(w[p + name + ".weight"], cfg.f_w, INT8_MIN, INT8_MAX)
            q[p + name + ".bias"] = quantize(w[p + name + ".bias"], in_frac[name] + cfg.f_w, INT32_MIN, INT32_MAX)
        for name in NORM_LAYERS:
            for kind in ("weight", "bias"):
                q[p + name + "." + kind] = quantize(w[p + name + "." + kind], Q412_FRAC, Q412_MIN, Q412_MAX)
    for name in ("encoder.6", "norm"):
        for kind in ("weight", "bias"):
            q[name + "." + kind] = quantize(w[name + "." + kind], Q412_FRAC, Q412_MIN, Q412_MAX)
    q["classifier.fc1.weight"] = quantize(w["classifier.fc1.weight"], cfg.f_w, INT8_MIN, INT8_MAX)
    q["classifier.fc1.bias"] = quantize(w["classifier.fc1.bias"], cfg.f_ln + cfg.f_w, INT32_MIN, INT32_MAX)
    q["classifier.fc2.weight"] = quantize(w["classifier.fc2.weight"], cfg.f_w_cfc2, INT8_MIN, INT8_MAX)
    q["classifier.fc2.bias"] = quantize(w["classifier.fc2.bias"], cfg.f_tanh + cfg.f_w_cfc2, INT32_MIN, INT32_MAX)
    q.update(quantize_patch_embedding(w, cfg))
    return q


# Patch embedding folded for 8-bit pixels. Software: x = (p - 127.5) / 127.5. With
# q = p - 128 stored as INT8 with 7 fraction bits (value q / 128):
#     x = (q + 0.5) / 127.5,   so   W.x + b = W'.(q / 128) + b'
#     W' = W * 128 / 127.5,    b' = b + sum(W) / 255
# The position table holds the CLS token plus position 0 in row 0 and the position
# embedding of every patch in rows 1 .. 49, all INT8 with f_pos fraction bits (|value| < 0.6).
def quantize_patch_embedding(w, cfg):
    conv_w = w["embedding.conv1.weight"].reshape(D, PATCH_PIXELS)
    conv_b = w["embedding.conv1.bias"]
    pos = w["embedding.pos_embedding"].reshape(T, D).copy()
    pos[0] += w["embedding.cls_token"].reshape(D)
    return {
        "pe.weight": quantize(conv_w * 128.0 / 127.5, cfg.f_w_pe, INT8_MIN, INT8_MAX),
        "pe.bias": quantize(conv_b + conv_w.sum(axis=1) / 255.0, cfg.f_pix + cfg.f_w_pe, INT32_MIN, INT32_MAX),
        "pe.pos": quantize(pos, cfg.f_pos, INT8_MIN, INT8_MAX),
    }


# Embedded tokens (float, from the software patch embedding) -> INT8 input of block 1.
def quantize_input(x, cfg):
    return quantize(x, cfg.f_x, INT8_MIN, INT8_MAX)


# ---------------------------------------------------------------- model

class Int8ViT:
    """Integer model; works on a batch x of shape (n, 50, 64) holding INT8 values."""

    def __init__(self, wq, cfg=Int8Config()):
        self.w = wq
        self.cfg = cfg
        self.exp_lut = build_exp_lut(cfg)
        self.gelu_lut = build_gelu_lut(cfg)
        self.tanh_lut = build_tanh_lut(cfg)
        self.prob_max = UINT8_MAX if cfg.prob_unsigned else INT8_MAX

    # INT8 x (f_in) times INT8 W (f_w) plus INT32 bias -> INT32 accumulator (f_in + f_w).
    @staticmethod
    def linear_acc(x, weight, bias):
        return x @ weight.T + bias

    def linear(self, x, weight, bias, f_in, f_w, f_out):
        return sat8(round_shift(self.linear_acc(x, weight, bias), f_in + f_w - f_out))

    # INT8 (f_in) -> Q4.12 -> LayerNorm exactly as in the Q4.12 design -> INT8 (f_out).
    def layer_norm(self, x, weight, bias, f_in, f_out):
        x = x << (Q412_FRAC - f_in)
        mean = x.sum(axis=-1, keepdims=True) >> 6
        dx = x - mean
        var = ((dx * dx).sum(axis=-1, keepdims=True) >> 6) >> Q412_FRAC
        std = isqrt((var + LN_EPS) << Q412_FRAC)
        norm = trunc_div(dx << Q412_FRAC, std)
        y = sat(((norm * weight) >> Q412_FRAC) + bias, Q412_MIN, Q412_MAX)
        return sat8(round_shift(y, Q412_FRAC - f_out))

    def attention(self, h, p, mask_row, taps=None, t=""):
        c, w = self.cfg, self.w
        n = h.shape[0]
        q = self.linear(h, w[p + "attention.wq.weight"], w[p + "attention.wq.bias"], c.f_ln, c.f_w, c.f_qk)
        k = self.linear(h, w[p + "attention.wk.weight"], w[p + "attention.wk.bias"], c.f_ln, c.f_w, c.f_qk)
        v = self.linear(h, w[p + "attention.wv.weight"], w[p + "attention.wv.bias"], c.f_ln, c.f_w, c.f_v)
        qh = q.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        kh = k.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        vh = v.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        # s3: Q.K^T; the 1/sqrt(16) = 1/4 is folded into the scale: score frac = 2*f_qk + 2.
        score = qh @ kh.transpose(0, 1, 3, 2)
        f_score = 2 * c.f_qk + 2
        # s4: subtract the row maximum, move to the exp-table scale, clamp to [-128, 0].
        centered = sat(round_shift(score - score.max(axis=-1, keepdims=True), f_score - c.f_exp_in), INT8_MIN, 0)
        # s5: exp table (0 .. 256) and row sum (< 2^14).
        e = self.exp_lut[-centered]
        esum = e.sum(axis=-1, keepdims=True)
        # s6: prob = round(e * 2^f_p / sum), saturated to the 8-bit range.
        prob = np.minimum(((e << c.f_p) + (esum >> 1)) // esum, self.prob_max)
        # s7: context = prob . V back to the residual scale; masked heads give zero.
        ctx = sat8(round_shift(prob @ vh, c.f_p + c.f_v - c.f_x))
        ctx = ctx * np.asarray(mask_row, dtype=np.int64).reshape(1, HEADS, 1, 1)
        ctx = ctx.transpose(0, 2, 1, 3).reshape(n, T, D)
        if taps is not None:
            taps[t + "q"], taps[t + "k"], taps[t + "v"] = (q, c.f_qk), (k, c.f_qk), (v, c.f_v)
            taps[t + "score"] = (score, f_score)
            taps[t + "centered"] = (centered, c.f_exp_in)
            taps[t + "prob"] = (prob, c.f_p)
            taps[t + "ctx"] = (ctx, c.f_x)
        return ctx

    def block(self, x, b, mask_row, taps=None):
        c, w = self.cfg, self.w
        p, t = f"encoder.{b}.", f"b{b + 1}."
        h = self.layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"], c.f_x, c.f_ln)
        x = sat8(x + self.attention(h, p, mask_row, taps, t))
        if taps is not None:
            taps[t + "ln1"], taps[t + "res1"] = (h, c.f_ln), (x, c.f_x)
        h = self.layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"], c.f_x, c.f_ln)
        f1 = self.linear(h, w[p + "fc1.weight"], w[p + "fc1.bias"], c.f_ln, c.f_w, c.f_fc1)
        g = self.gelu_lut[f1 - INT8_MIN]
        f2 = self.linear(g, w[p + "fc2.weight"], w[p + "fc2.bias"], c.f_gelu, c.f_w, c.f_x)
        x = sat8(x + f2)
        if taps is not None:
            taps[t + "ln2"], taps[t + "fc1"], taps[t + "gelu"] = (h, c.f_ln), (f1, c.f_fc1), (g, c.f_gelu)
            taps[t + "fc2"], taps[t + "res2"] = (f2, c.f_x), (x, c.f_x)
        return x

    # Raw pixels (n, 28, 28), 0 .. 255 -> INT8 tokens (n, 50, 64) with f_x fraction bits.
    # Token 0 is CLS; tokens 1 .. 49 are the 4 x 4 patches in raster order.
    def embed(self, images, taps=None):
        c, w = self.cfg, self.w
        p = np.asarray(images, dtype=np.int64)
        n = p.shape[0]
        q = p - 128                                    # INT8, f_pix fraction bits
        patches = q.reshape(n, GRID, PATCH, GRID, PATCH).transpose(0, 1, 3, 2, 4).reshape(n, GRID * GRID, PATCH_PIXELS)
        f_acc = c.f_pix + c.f_w_pe
        # Patch rows: convolution + bias + position, all at the accumulator scale, then one
        # rounding to f_x. Row 0 (CLS + position 0) is the table row moved to f_x.
        acc = patches @ w["pe.weight"].T + w["pe.bias"] + (w["pe.pos"][1:] << (f_acc - c.f_pos))
        x = np.empty((n, T, D), dtype=np.int64)
        x[:, 0, :] = sat8(round_shift(w["pe.pos"][0], c.f_pos - c.f_x))
        x[:, 1:, :] = sat8(round_shift(acc, f_acc - c.f_x))
        return x

    # Full model from raw pixels.
    def forward_images(self, images, head_mask=None, taps=None):
        return self.forward(self.embed(images, taps), head_mask, taps)

    # x: (n, 50, 64) INT8. Returns INT32 logits (n, 10) with f_tanh + f_w_cfc2 fraction
    # bits, and the predicted classes. If taps is a dict, every intermediate integer
    # tensor is stored in it as (values, fraction bits).
    def forward(self, x, head_mask=None, taps=None):
        c, w = self.cfg, self.w
        mask = np.ones((BLOCKS, HEADS), dtype=np.int64) if head_mask is None else np.asarray(head_mask, dtype=np.int64)
        x = np.asarray(x, dtype=np.int64)
        if x.ndim == 2:
            x = x[None]
        if taps is not None:
            taps["embed"] = (x, c.f_x)
        for b in range(BLOCKS):
            x = self.block(x, b, mask[b], taps)
        x = self.layer_norm(x, w["encoder.6.weight"], w["encoder.6.bias"], c.f_x, c.f_ln)
        y = self.layer_norm(x, w["norm.weight"], w["norm.bias"], c.f_ln, c.f_ln)
        c1 = self.linear(y[:, 0, :], w["classifier.fc1.weight"], w["classifier.fc1.bias"], c.f_ln, c.f_w, c.f_cfc1)
        th = self.tanh_lut[c1 - INT8_MIN]
        logits = sat(self.linear_acc(th, w["classifier.fc2.weight"], w["classifier.fc2.bias"]), INT32_MIN, INT32_MAX)
        if taps is not None:
            taps["enc_ln"], taps["model_ln"] = (x, c.f_ln), (y, c.f_ln)
            taps["cls_fc1"], taps["tanh"] = (c1, c.f_cfc1), (th, c.f_tanh)
            taps["logits"] = (logits, c.f_tanh + c.f_w_cfc2)
        return logits, logits.argmax(axis=1)


def describe(cfg):
    return ", ".join(f"{k}={v}" for k, v in asdict(cfg).items())
