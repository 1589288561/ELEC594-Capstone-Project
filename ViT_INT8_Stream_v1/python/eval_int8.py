"""Accuracy of INT8 configurations against the float model on the MNIST test set.

Predictions are saved per chunk in results/preds/, so a long run can be split:
    python3 eval_int8.py --variants proposed --start 0 --count 5000
    python3 eval_int8.py --variants proposed --start 5000 --count 5000
    python3 eval_int8.py --summary
"""

import argparse
import time

import numpy as np

from vit_common import ROOT, embed, float_forward, load_float_weights, load_mnist_test, read_head_mask
from vit_int8 import Int8Config, Int8ViT, quantize_input, quantize_weights

PRED_DIR = ROOT / "results" / "preds"

VARIANTS = {
    "plan":          Int8Config(f_tanh=4),      # original plan, every activation at 2^-4
    "tanh7":         Int8Config(),              # plan with the tanh output at 2^-7 (embedding from float)
    "pspl":          Int8Config(),              # same scales, patch embedding in integer from raw pixels
    "proposed":      Int8Config(f_p=8, prob_unsigned=True, f_tanh=7),
    "proposed_qk5":  Int8Config(f_qk=5, f_p=8, prob_unsigned=True, f_tanh=7),
    "fine5":         Int8Config(f_ln=5, f_qk=5, f_v=5, f_p=8, prob_unsigned=True, f_tanh=7),
}


def run(args):
    w = load_float_weights()
    mask = read_head_mask(args.case)
    images, labels = load_mnist_test(args.start + args.count)
    images, labels = images[args.start:], labels[args.start:]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.case}_{args.start:05d}_{args.count:05d}"
    fpath = PRED_DIR / f"float_{tag}.npy"
    if not fpath.exists():
        fp = np.concatenate([float_forward(embed(images[s:s + 250], w), w, mask).argmax(axis=1)
                             for s in range(0, len(images), 250)])
        np.save(fpath, fp)
    np.save(PRED_DIR / f"label_{tag}.npy", labels)
    for name in args.variants:
        t0 = time.time()
        cfg = VARIANTS[name]
        m = Int8ViT(quantize_weights(w, cfg), cfg)
        if name == "pspl":
            p = np.concatenate([m.forward_images(images[s:s + 250], mask)[1] for s in range(0, len(images), 250)])
        else:
            p = np.concatenate([m.forward(quantize_input(embed(images[s:s + 250], w), cfg), mask)[1]
                                for s in range(0, len(images), 250)])
        np.save(PRED_DIR / f"{name}_{tag}.npy", p)
        print(f"{name} {tag}: acc={np.mean(p == labels):.4%} ({time.time() - t0:.0f} s)")


def summary():
    rows = {}
    for f in sorted(PRED_DIR.glob("*.npy")):
        prefix = "_".join(f.stem.split("_")[:-2])
        name = max((n for n in list(VARIANTS) + ["float", "label"] if prefix.startswith(n + "_")), key=len)
        case = prefix[len(name) + 1:]
        rows.setdefault((case, name), []).append(np.load(f))
    for case in sorted({c for c, _ in rows}):
        labels = np.concatenate(rows[(case, "label")])
        flt = np.concatenate(rows[(case, "float")])
        print(f"case={case} samples={len(labels)}")
        print(f"  {'float':14s} acc={np.mean(flt == labels):.4%}")
        for (c, name), parts in sorted(rows.items()):
            if c != case or name in ("label", "float"):
                continue
            p = np.concatenate(parts)
            if len(p) != len(labels):
                print(f"  {name:14s} incomplete ({len(p)} samples)")
                continue
            print(f"  {name:14s} acc={np.mean(p == labels):.4%}  agree_with_float={np.mean(p == flt):.4%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10000)
    ap.add_argument("--case", default="keep_all")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    summary() if args.summary else run(args)


if __name__ == "__main__":
    main()
