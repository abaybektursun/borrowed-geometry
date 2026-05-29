"""Generate figures/fig17_l26_perhead.pdf — multi-panel per-head ablation
distribution for L26 / L27 / L28 cube_iql sweeps (M1a + L27 + L28 sweeps).

Three panels stacked vertically. Bars sorted by drop magnitude; named heads
highlighted in red, layer-matched negative-control heads (low TxtCopy) in blue.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# §4.3 named heads per layer
NAMED = {26: [28], 27: [28, 2, 3], 28: [2]}
# layer-matched negative controls (chosen from low-TxtCopy heads in each layer)
NEG = {26: [5], 27: [5], 28: [0]}


def load_layer(layer: int):
    """Returns (drops_sorted, head_idx_sorted, baseline)."""
    if layer == 26:
        d = Path("/tmp/m1a")
    elif layer == 27:
        d = Path("/tmp/m1a_l27")
    elif layer == 28:
        d = Path("/tmp/m1a_l28")
    else:
        raise ValueError(layer)

    per_head = {}
    for f in sorted(d.glob(f"L{layer}.*.json")):
        h = int(f.stem.split(".")[1])
        per_head[h] = json.loads(f.read_text())["success_rate"]
    baseline = json.loads((d / "baseline.json").read_text())["success_rate"]
    return per_head, baseline


def main():
    fig, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)

    for ax, layer in zip(axes, [26, 27, 28]):
        per_head, baseline = load_layer(layer)
        sorted_heads = sorted(per_head.items(), key=lambda x: x[1])
        heads = [h for h, _ in sorted_heads]
        drops = [s - baseline for _, s in sorted_heads]

        named_set = set(NAMED.get(layer, []))
        neg_set = set(NEG.get(layer, []))
        colors = []
        for h in heads:
            if h in named_set:
                colors.append("#cc3311")  # named: red
            elif h in neg_set:
                colors.append("#0077bb")  # neg: blue
            else:
                colors.append("#999999")  # gray

        x = np.arange(len(heads))
        ax.bar(x, drops, color=colors, edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.5)

        # Annotate named heads. Stagger annotations to avoid collision when
        # multiple named heads cluster in the same region.
        named_sorted_by_rank = sorted(named_set, key=lambda h: heads.index(h))
        for k, h in enumerate(named_sorted_by_rank):
            i = heads.index(h)
            rank = i + 1
            # Alternate vertical offset per index in the layer to avoid overlap.
            yoff = -7 if k % 2 == 0 else -14
            xoff = 1 if k % 2 == 0 else 1.5
            ax.annotate(
                f"L{layer}.{h} (rank {rank})",
                xy=(i, drops[i]),
                xytext=(i + xoff, drops[i] + yoff),
                fontsize=8, color="#cc3311", fontweight="bold",
                ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color="#cc3311", lw=0.6),
            )

        ax.set_ylabel(f"L{layer}\nΔ success (pp)", fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.set_xticks([])

        ymax = max(drops) + 5
        ymin = min(drops) - 12
        ax.set_ylim(ymin, ymax)

        # Layer-specific stats
        ax.text(0.99, 0.05,
                f"baseline {baseline:.1f}%; ρ(TxtCopy, drop) = "
                + ("$+0.37$" if layer == 26 else "$+0.32$" if layer == 27 else "$+0.04$"),
                transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
                color="#444444")

    axes[-1].set_xlabel("head (sorted by ablation impact, leftmost = largest drop)",
                        fontsize=10)
    fig.suptitle(
        "Per-head ablation impact across L26 / L27 / L28 cube\\_iql ($n{=}30$ each)\n"
        "named heads (red) tend to fall in top half; within-layer ρ(TxtCopy, drop) is positive (anti-causal)",
        fontsize=10, y=1.0)
    plt.tight_layout()
    out_pdf = Path("/Users/abaybektursun/projects/ntm-frozen-gemma/paper/figures/fig17_l26_perhead.pdf")
    plt.savefig(out_pdf)
    plt.savefig(out_pdf.with_suffix(".png"), dpi=150)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
