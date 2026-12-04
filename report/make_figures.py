"""Figures of the final report (vector PDF, column width).

Data: measured RTL results (Questa logs) and the Python models of the project; the values
are copied here so the figures can be rebuilt without the rest of the project.
    python3 make_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, GRAY, ORANGE, LIGHT = "#1B2759", "#A6A6A6", "#D9541E", "#E9A07F"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- head pruning
importance = np.array([[0.369, 0.490, 0.515, 0.599], [0.741, 0.352, 0.492, 0.291], [0.446, 0.525, 0.338, 0.642],
                       [0.530, 0.461, 0.488, 0.518], [0.699, 0.349, 0.406, 0.474], [0.423, 0.383, 0.420, 0.706]])
removed = {(1, 1), (1, 3), (2, 2), (4, 1)}                 # (block - 1, head)
acc = [99.46, 99.31, 99.16, 99.03, 98.99, 97.81, 96.81, 95.01, 92.66, 88.29, 84.90, 77.46, 73.68, 71.71,
       29.68, 30.20, 29.58, 26.07, 28.27, 26.02, 11.38, 10.97, 10.12, 9.74, 9.58]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.55), gridspec_kw={"width_ratios": [1.55, 1]})
a1.plot(range(25), acc, "-o", color=NAVY, ms=2.0, lw=0.9)
a1.plot(4, acc[4], "o", ms=5.5, mfc="none", mec=ORANGE, mew=1.0)
a1.annotate("4 heads: 98.99%", xy=(4, acc[4]), xytext=(14.5, 62), fontsize=7, color=ORANGE,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=ORANGE))
a1.set_xlabel("Heads removed (of 24)"); a1.set_ylabel("Test accuracy (%)")
a1.set_xlim(-0.5, 24.5); a1.set_ylim(0, 105); a1.set_xticks([0, 4, 8, 12, 16, 20, 24]); a1.grid(lw=0.3, alpha=0.5)
a1.set_title("(a) Accuracy vs. heads removed", fontsize=7.5)
im = a2.imshow(importance, cmap="Blues", vmin=0.2, vmax=0.8, aspect="auto")
for b in range(6):
    for h in range(4):
        v = importance[b, h]
        if (b, h) in removed:
            a2.text(h, b, "×", ha="center", va="center", fontsize=9, color=ORANGE, fontweight="bold")
        else:
            a2.text(h, b, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="white" if v > 0.6 else "black")
a2.set_xticks(range(4)); a2.set_xticklabels([f"H{h}" for h in range(4)])
a2.set_yticks(range(6)); a2.set_yticklabels([f"B{b + 1}" for b in range(6)])
a2.tick_params(length=0)
for s in a2.spines.values(): s.set_visible(False)
a2.set_title("(b) Head importance", fontsize=7.5)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig("fig_pruning.pdf")
plt.close(fig)

# ---------------------------------------------------------------- unit balance
fig, ax = plt.subplots(figsize=(3.45, 1.6))
names = ["LN1", "QKV", "ATT", "RES1", "LN2", "FC1", "FC2"]
cyc = [505, 3244, 3260, 53, 505, 3210, 3213]
mul = [72, 192, 114, 0, 72, 128, 128]
ax.bar([f"{n}\n{m}" for n, m in zip(names, mul)], cyc, width=0.6, color=[GRAY if c < 1000 else NAVY for c in cyc])
ax.axhline(3244, color=ORANGE, ls="--", lw=0.9)
ax.text(3.0, 3420, "measured interval: 3,244", ha="center", fontsize=7, color=ORANGE)
for i, c in enumerate(cyc):
    if c > 1000:
        ax.text(i, c - 420, f"{c:,}", ha="center", fontsize=6.0, color="white")
    else:
        ax.text(i, c + 70, f"{c:,}", ha="center", fontsize=6.3)
ax.set_ylim(0, 3900); ax.set_ylabel("Cycles per image")
ax.tick_params(axis="x", length=0, labelsize=7)
ax.text(-0.95, -560, "mult.", ha="right", fontsize=7, color="#444444")
fig.tight_layout(pad=0.3)
fig.savefig("fig_units.pdf")
plt.close(fig)

# ---------------------------------------------------------------- results
fig, (r1, r2) = plt.subplots(1, 2, figsize=(3.45, 1.6), gridspec_kw={"width_ratios": [1, 1.05]})
lab = ["v1\n(seq.)", "v2\n(stream.)", "bound"]
val = [21045, 3244, 3106]
bars = r1.bar(lab, val, color=[GRAY, NAVY, "white"], edgecolor=[GRAY, NAVY, NAVY], width=0.6, lw=0.8)
bars[2].set_linestyle("--")
for i, v in enumerate(val): r1.text(i, v + 400, f"{v:,}", ha="center", fontsize=6.5)
r1.set_ylabel("Cycles per image"); r1.set_ylim(0, 24500); r1.set_title("(a) Throughput", fontsize=7.5)
r1.tick_params(axis="x", length=0, labelsize=6.5)
lab2 = ["all\nheads", "pruned,\nown\nalloc.", "pruned,\nall-heads\nhw"]
val2 = [35270, 32707, 32026]
r2.bar(lab2, val2, color=[NAVY, ORANGE, LIGHT], width=0.6)
for i, v in enumerate(val2):
    r2.text(i, v + 600, f"{v:,}" + ("" if i == 0 else f"\n({(v - val2[0]) / val2[0]:+.0%})"), ha="center", fontsize=6.3)
r2.set_ylim(0, 44000); r2.set_ylabel("Cycles, first image"); r2.set_title("(b) Single-image latency", fontsize=7.5)
r2.tick_params(axis="x", length=0, labelsize=6.5)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig("fig_results.pdf")
plt.close(fig)
print("ok")
