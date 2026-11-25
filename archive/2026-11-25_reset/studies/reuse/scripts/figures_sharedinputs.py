"""SPEC10 SHAREDINPUTS figure from verdict_sharedinputs.json only. PNG and SVG.

    python3 studies/reuse/scripts/figures_sharedinputs.py --verdict studies/reuse/results/sharedinputs/verdict_sharedinputs.json --out studies/reuse/results/sharedinputs/figures

One panel per set: the newer cluster's dependence on the older cluster's drivers (I_O) against its dependence on the pole's other clusters' drivers
(I_K), with intervals; SPEC4's two-neuron null′ at T_15 (0.065) and the same-cluster halves' ratio (0.67) as the reference lines; the paired
difference d with its interval and the line 0.05.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID, OLD, OTHER, REAL = "#222222", "#666666", "#DDDDDD", "#0072B2", "#E69F00", "#B2182B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)
    for ax, tag, rule in zip(axes, ("primary", "fresh"), ("X1", "X1f")):
        r = V["reported"][tag]; d = V["rules"][rule]
        bars = [("older cluster's drivers\nreplaced (I_O)", r["I_O"], OLD), ("the pole's other clusters'\ndrivers replaced (I_K)", r["I_K"], OTHER)]
        x = np.arange(2)
        ax.bar(x, [b[1]["value"] for b in bars], 0.55, color=[b[2] for b in bars], alpha=0.9)
        ax.errorbar(x, [b[1]["value"] for b in bars], yerr=[[b[1]["value"] - b[1]["lo"] for b in bars], [b[1]["hi"] - b[1]["value"] for b in bars]], fmt="none", ecolor=INK, lw=1)
        ax.axhline(0.065, color=REAL, lw=1, ls="--"); ax.text(1.45, 0.072, "two unrelated neurons at T_15, 0.065 (SPEC4)", fontsize=7, color=REAL, ha="right")
        ax.axhline(0.67, color=MUTED, lw=1, ls=":"); ax.text(1.45, 0.60, "one cluster split in two, 0.65 to 0.68 (SPEC4)", fontsize=7, color=MUTED, ha="right")
        ax.text(0.02, 0.97, f"d = I_O − I_K: {d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] against the line 0.05\n{d['verdict'].split(':')[0]}; I_O > I_K in {r['share_I_O_gt_I_K']['value']:.2f} of cases\nK's own fall {r['K_own_fall']['value']:.2f}; the reverse arm {r['reverse_ratio']['value']:.2f} of it",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
        ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=8); ax.set_ylim(0, 0.80)
        ax.set_ylabel("fall of the pole on the newer cluster, over its own-driver fall (median)", color=INK, fontsize=8)
        reading = "not larger on the older cluster by the 0.05 line (H_old refuted)" if rule == "X1f" else "not separated at the 0.05 line"
        ax.set_title(f"{tag} ({r['n_live']} live cases on {r['n_neurons']} neurons): {reading}", color=INK, fontsize=8.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=9)
    fig.text(0.5, 0.005, f"SPEC10 (reuse-freeze-10), T_15, the 1% exclusion, free scale; source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_sharedinputs.{ext}")
    print("FIGURES_SHAREDINPUTS_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
