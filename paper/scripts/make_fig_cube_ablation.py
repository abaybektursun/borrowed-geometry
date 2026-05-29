"""Cube-task1 head-ablation bar chart (E4) — single-figure standalone build.

Inputs hardcoded from the §5 table in the paper (n=30 paired episodes per
condition); raw episode dumps live on Modal infrastructure, not in-tree.
Error bars are binomial-std approximations: sqrt(p*(1-p)/n) for n=30 episodes.
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import scienceplots  # noqa: F401
from pathlib import Path

plt.style.use(["science", "nature", "no-latex"])

TOL = {"blue": "#4477AA", "red": "#CC6677", "gray": "#999999", "black": "#111111"}

mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.top": False,
    "ytick.right": False,
})

# Data: §5 table (n=30 paired-seed episodes)
labels = ["Baseline\n(no ablation)", "L26.28 zero\n(NAMED)", "L26.5 zero\n(NEG)"]
values = [63.3, 10.0, 46.7]
n = 30
errs = [math.sqrt(p / 100 * (1 - p / 100) / n) * 100 for p in values]
colors = [TOL["gray"], TOL["red"], TOL["blue"]]

fig, ax = plt.subplots(figsize=(3.0, 2.0), frameon=False)
fig.patch.set_visible(False)

x = np.arange(len(labels))
ax.bar(
    x, values, yerr=errs, color=colors, edgecolor=TOL["black"], linewidth=0.5,
    error_kw={"elinewidth": 0.6, "capsize": 2.5, "ecolor": TOL["black"]},
    width=0.62,
)

# Value + Δ stacked above each bar (single label, no inside-bar text)
deltas = [None, values[1] - values[0], values[2] - values[0]]
for xi, v, e, d in zip(x, values, errs, deltas):
    label = f"{v:.1f}%"
    if d is not None:
        label = f"{v:.1f}%\n($\\Delta = {d:+.1f}$pp)"
    ax.text(
        xi, v + e + 1.5, label, ha="center", va="bottom",
        fontsize=7.5, color=TOL["black"], linespacing=1.05,
    )

# 3.2× specificity arrow connecting NAMED ↔ NEG at a clear height
ARROW_Y = 32
ax.annotate(
    "", xy=(1.05, ARROW_Y), xytext=(1.95, ARROW_Y),
    arrowprops=dict(arrowstyle="<->", color=TOL["black"], lw=0.6, shrinkA=0, shrinkB=0),
)
ax.text(1.5, ARROW_Y + 1.5, r"$3.2\times$ specificity",
        ha="center", va="bottom", fontsize=7, color=TOL["black"])

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Cube-task1 success (%)")
ax.set_ylim(0, 90)
ax.set_yticks([0, 20, 40, 60, 80])
ax.tick_params(axis="x", which="both", length=0)  # cleaner — drop x-tick marks
ax.margins(x=0.08)

OUT = Path(__file__).resolve().parent.parent / "figures" / "fig16_cube_head_ablation.pdf"
plt.savefig(OUT)
print(f"wrote {OUT}")
