"""Shared pieces for the INT8 work: model sizes, float weights, MNIST test data,
software patch embedding, and the floating-point reference forward pass."""

import gzip
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLOAT_DIR = ROOT / "weights_float"
MNIST_RAW = ROOT / "data" / "mnist" / "MNIST" / "raw"
MASK_DIR = ROOT / "head_masks"

T = 50
D = 64
HEADS = 4
HEAD_DIM = 16
DFF = 128
BLOCKS = 6
N_CLASSES = 10


def load_float_weights(folder=FLOAT_DIR):
    return {p.stem.replace("__", "."): np.load(p).astype(np.float64) for p in Path(folder).glob("*.npy")}


def _read_idx(path):
    path = Path(path)
    gz = path.with_name(path.name + ".gz")
    data = path.read_bytes() if path.exists() else gzip.open(gz, "rb").read()
    magic = int.from_bytes(data[0:4], "big")
    if magic == 2051:
        n, rows, cols = (int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(3))
        return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, rows, cols)
    return np.frombuffer(data, dtype=np.uint8, offset=8)


def load_mnist_test(count=None, raw_dir=MNIST_RAW):
    images = _read_idx(Path(raw_dir) / "t10k-images-idx3-ubyte")
    labels = _read_idx(Path(raw_dir) / "t10k-labels-idx1-ubyte")
    if count is not None:
        images, labels = images[:count], labels[:count]
    return images, labels.astype(np.int64)


def read_head_mask(name_or_path):
    path = Path(name_or_path)
    if not path.exists():
        path = MASK_DIR / f"{name_or_path}.txt"
    values = [int(v) for v in path.read_text().split()]
    return np.array(values, dtype=np.int64).reshape(BLOCKS, HEADS)


def gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


# Patch embedding, CLS token and position embedding in float.
# Returns (n, 50, 64): token 0 is CLS, tokens 1 .. 49 are the 4 x 4 patches in raster order.
def embed(images, w):
    x = (images.astype(np.float64) / 255.0 - 0.5) / 0.5
    n = x.shape[0]
    patches = x.reshape(n, 7, 4, 7, 4).transpose(0, 1, 3, 2, 4).reshape(n, 49, 16)
    conv_w = w["embedding.conv1.weight"].reshape(D, 16)
    tokens = patches @ conv_w.T + w["embedding.conv1.bias"]
    cls = np.broadcast_to(w["embedding.cls_token"].reshape(1, 1, D), (n, 1, D))
    return np.concatenate([cls, tokens], axis=1) + w["embedding.pos_embedding"].reshape(1, T, D)


def _layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * weight + bias


# Float forward pass from the embedded tokens to the logits.
# If taps is a dict, every intermediate tensor is stored in it under "<name>" or "b<k>.<name>".
def float_forward(x, w, head_mask=None, taps=None):
    mask = np.ones((BLOCKS, HEADS)) if head_mask is None else np.asarray(head_mask, dtype=np.float64)
    n = x.shape[0]

    def tap(name, v):
        if taps is not None:
            taps[name] = v
        return v

    tap("embed", x)
    for b in range(BLOCKS):
        p = f"encoder.{b}."
        t = f"b{b + 1}."
        h = tap(t + "ln1", _layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"]))
        q = tap(t + "q", h @ w[p + "attention.wq.weight"].T + w[p + "attention.wq.bias"])
        k = tap(t + "k", h @ w[p + "attention.wk.weight"].T + w[p + "attention.wk.bias"])
        v = tap(t + "v", h @ w[p + "attention.wv.weight"].T + w[p + "attention.wv.bias"])
        q = q.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = k.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v.reshape(n, T, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        s = tap(t + "score", q @ k.transpose(0, 1, 3, 2) / math.sqrt(HEAD_DIM))
        c = tap(t + "centered", s - s.max(axis=-1, keepdims=True))
        e = np.exp(c)
        prob = tap(t + "prob", e / e.sum(axis=-1, keepdims=True))
        ctx = (prob @ v) * mask[b].reshape(1, HEADS, 1, 1)
        ctx = tap(t + "ctx", ctx.transpose(0, 2, 1, 3).reshape(n, T, D))
        x = tap(t + "res1", x + ctx)
        h = tap(t + "ln2", _layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"]))
        f1 = tap(t + "fc1", h @ w[p + "fc1.weight"].T + w[p + "fc1.bias"])
        g = tap(t + "gelu", gelu(f1))
        f2 = tap(t + "fc2", g @ w[p + "fc2.weight"].T + w[p + "fc2.bias"])
        x = tap(t + "res2", x + f2)
    x = tap("enc_ln", _layer_norm(x, w["encoder.6.weight"], w["encoder.6.bias"]))
    x = tap("model_ln", _layer_norm(x, w["norm.weight"], w["norm.bias"]))
    c1 = tap("cls_fc1", x[:, 0, :] @ w["classifier.fc1.weight"].T + w["classifier.fc1.bias"])
    th = tap("tanh", np.tanh(c1))
    return tap("logits", th @ w["classifier.fc2.weight"].T + w["classifier.fc2.bias"])
