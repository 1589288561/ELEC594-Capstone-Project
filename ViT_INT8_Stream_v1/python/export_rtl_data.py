"""Export the ROM contents, the first N test images and the golden outputs for the testbench.

mem/                  ROM contents for the RTL, read with $readmemh: one word per line in hex,
                      element i of a word in bits [i*w +: w] (w = element width)
  blockN/             ln1_g, ln1_b, ln2_g, ln2_b   64 words of 16 bits (Q4.12 gamma / beta)
                      wq, wk, wv                   64 words, word j = column j (64 INT8 weights)
                      bq, bk, bv                   64 words of 32 bits (INT32 bias)
                      fc1_w                        64 words, word i = columns 2i, 2i+1 (2 x 64 INT8)
                      fc1_b                        64 words, biases of columns 2i, 2i+1 (2 x 32 bits)
                      fc2_w, fc2_b                 64 words, word j = column j (128 INT8) / its bias
  patch_embed/        pe_w (64 words of 16 INT8), pe_b (64 x INT32), pos (50 rows of 64 INT8,
                      row 0 = CLS + position 0)
  final/              enc_g, enc_b, mod_g, mod_b (encoder and model LayerNorm), cfc1_w, cfc1_b
                      (64 columns), cfc2_w, cfc2_b (10 columns)
mem/quant_config.json the scales of vit_int8.Int8Config
data/                 image_input.txt (one 28 x 28 image per line, pixels 0 .. 255, row-major),
                      label.txt, sample_count.txt
data/<case>/          golden_logits.txt (INT32), golden_pred.txt, float_pred.txt for every
                      mask in head_masks/
data/<case>/debug/    every intermediate tensor of image 0 from the golden model; the testbench
                      compares the frontend output (embed) and every block output (bN.res2)
"""

import argparse
import json
from dataclasses import asdict

import numpy as np

from vit_common import BLOCKS, MASK_DIR, ROOT, embed, float_forward, load_float_weights, load_mnist_test, read_head_mask
from vit_int8 import Int8Config, Int8ViT, quantize_weights

MEM_DIR = ROOT / "mem"
DATA_DIR = ROOT / "data"

FC1_COLS = 2      # FC1 columns per ROM word (rtl/stream_params.vh, FC1_COLS)


def write_column(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(int(v)) for v in np.ravel(values)) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(str(int(v)) for v in np.ravel(r)) for r in rows) + "\n")


def write_mem(path, words, elem_w):
    """words: 2-D array, one ROM word per row; element i of a word goes to bits [i*elem_w +: elem_w]."""
    words = np.asarray(words, dtype=np.int64)
    if words.ndim == 1:
        words = words[:, None]
    n_elem = words.shape[1]
    digits = (n_elem * elem_w + 3) // 4
    mask = (1 << elem_w) - 1
    lines = []
    for row in words:
        value = 0
        for i, v in enumerate(row):
            value |= (int(v) & mask) << (i * elem_w)
        lines.append(f"{value:0{digits}x}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export_mem(wq, cfg):
    for b in range(BLOCKS):
        d = MEM_DIR / f"block{b + 1}"
        p = f"encoder.{b}."
        for ln in ("1", "2"):
            write_mem(d / f"ln{ln}_g.mem", wq[p + f"norm{ln}.weight"], 16)
            write_mem(d / f"ln{ln}_b.mem", wq[p + f"norm{ln}.bias"], 16)
        for m in ("q", "k", "v"):
            write_mem(d / f"w{m}.mem", wq[p + f"attention.w{m}.weight"], 8)
            write_mem(d / f"b{m}.mem", wq[p + f"attention.w{m}.bias"], 32)
        w1 = wq[p + "fc1.weight"]                                    # (128, 64)
        write_mem(d / "fc1_w.mem", w1.reshape(-1, FC1_COLS * w1.shape[1]), 8)
        write_mem(d / "fc1_b.mem", wq[p + "fc1.bias"].reshape(-1, FC1_COLS), 32)
        write_mem(d / "fc2_w.mem", wq[p + "fc2.weight"], 8)          # (64, 128)
        write_mem(d / "fc2_b.mem", wq[p + "fc2.bias"], 32)
    d = MEM_DIR / "patch_embed"
    write_mem(d / "pe_w.mem", wq["pe.weight"], 8)                    # (64, 16)
    write_mem(d / "pe_b.mem", wq["pe.bias"], 32)
    write_mem(d / "pos.mem", wq["pe.pos"], 8)                        # (50, 64)
    d = MEM_DIR / "final"
    for name, key in (("enc", "encoder.6"), ("mod", "norm")):
        write_mem(d / f"{name}_g.mem", wq[key + ".weight"], 16)
        write_mem(d / f"{name}_b.mem", wq[key + ".bias"], 16)
    write_mem(d / "cfc1_w.mem", wq["classifier.fc1.weight"], 8)      # (64, 64)
    write_mem(d / "cfc1_b.mem", wq["classifier.fc1.bias"], 32)
    write_mem(d / "cfc2_w.mem", wq["classifier.fc2.weight"], 8)      # (10, 64)
    write_mem(d / "cfc2_b.mem", wq["classifier.fc2.bias"], 32)
    (MEM_DIR / "quant_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Export INT8 weights, test inputs and golden outputs for the RTL testbench.")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--cases", nargs="*", default=None, help="head mask names under head_masks/ (default: all)")
    args = ap.parse_args()

    cfg = Int8Config()
    w = load_float_weights()
    wq = quantize_weights(w, cfg)
    export_mem(wq, cfg)

    images, labels = load_mnist_test(args.samples)
    x_float = embed(images, w)
    write_rows(DATA_DIR / "image_input.txt", images.reshape(args.samples, -1))
    write_column(DATA_DIR / "label.txt", labels)
    (DATA_DIR / "sample_count.txt").write_text(f"{args.samples}\n")

    model = Int8ViT(wq, cfg)
    cases = args.cases or sorted(p.stem for p in MASK_DIR.glob("*.txt"))
    for case in cases:
        mask = read_head_mask(case)
        logits, pred = model.forward_images(images, mask)
        float_pred = float_forward(x_float, w, mask).argmax(axis=1)
        write_rows(DATA_DIR / case / "golden_logits.txt", logits)
        write_column(DATA_DIR / case / "golden_pred.txt", pred)
        write_column(DATA_DIR / case / "float_pred.txt", float_pred)
        taps = {}
        model.forward_images(images[:1], mask, taps=taps)
        for name, (values, frac) in taps.items():
            write_column(DATA_DIR / case / "debug" / f"{name}.txt", values)
        print(f"[{case}] samples={args.samples} int8_acc={np.mean(pred == labels):.4f} "
              f"float_acc={np.mean(float_pred == labels):.4f} int8_vs_float_agree={np.mean(pred == float_pred):.4f}")

    print(f"ROM contents written to {MEM_DIR}")
    print(f"Test data written to {DATA_DIR}")


if __name__ == "__main__":
    main()
