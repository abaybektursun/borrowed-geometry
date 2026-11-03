"""SPEC9 SAMEWEIGHTS figure from verdict_sameweights.json only. PNG and SVG.

    python3 studies/reuse/scripts/figures_sameweights.py --verdict studies/reuse/results/sameweights/verdict_sameweights.json --out studies/reuse/results/sameweights/figures

One panel per set: the overlap of the new cluster's drivers with the old cluster's (s_O), with other neurons' contexts read through the same pole
(s_swap), against the two-neuron 95th percentile (0.060) and the same-cluster halves (0.38); the paired difference d with its interval and the line.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID, PRIM, SWAP, REAL = "#222222", "#666666", "#DDDDDD", "#0072B2", "#E69F00", "#B2182B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)
    for ax, tag, rule in zip(axes, ("primary", "fresh"), ("W2", "W2f")):
        r = V["reported"][tag]; d = V["rules"][rule]
        bars = [("two clusters\nof the pole (s_O)", r["s_O_T15"], PRIM), ("other neurons' contexts read\nthrough the pole, which is silent on them (s_swap)", r["s_swap"], SWAP)]
        x = np.arange(2)
        ax.bar(x, [b[1]["value"] for b in bars], 0.55, color=[b[2] for b in bars], alpha=0.9)
        ax.errorbar(x, [b[1]["value"] for b in bars], yerr=[[b[1]["value"] - b[1]["lo"] for b in bars], [b[1]["hi"] - b[1]["value"] for b in bars]], fmt="none", ecolor=INK, lw=1)
        ax.axhline(0.060, color=REAL, lw=1, ls="--"); ax.text(1.45, 0.066, "two unrelated neurons, 95th pct 0.060", fontsize=7, color=REAL, ha="right")
        if tag == "primary":
            ax.axhline(0.38, color=MUTED, lw=1, ls=":"); ax.text(1.45, 0.386, "one cluster split in two, 0.38 (primary splits)", fontsize=7, color=MUTED, ha="right")
        ax.axhline(0.125, color="#555555", lw=1, ls="-."); ax.text(1.45, 0.131, "the pole's other clusters, 0.125 (exploratory, 108 cases)", fontsize=7, color="#555555", ha="right")
        ax.text(0.02, 0.97, f"d = s_O − s_swap: {d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] against the line 0.03\n{d['verdict'].split(':')[0]}; s_O > s_swap in {r['share_s_O_gt_s_swap']['value']:.2f} of cases",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
        ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=8); ax.set_ylim(0, 0.45)
        ax.set_ylabel("overlap of top-50 driver sets at T_15 (median, share of 50)", color=INK, fontsize=8)
        ax.set_title(f"{tag} ({r['n_live']} live cases): specific against contexts where the pole is silent;\nnot against the pole's own other clusters", color=INK, fontsize=8.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=9)
    fig.text(0.5, 0.005, f"SPEC9 (reuse-freeze-9); the pole is silent on the swapped contexts (3 of 729 sets at a tenth of its activation on J), a limit; source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_sameweights.{ext}")
    print("FIGURES_SAMEWEIGHTS_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
