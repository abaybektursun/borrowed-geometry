"""SPEC8 BIRTHOBJECT figure from verdict_birthobject.json only. PNG and SVG.

    python3 studies/reuse/scripts/figures_birthobject.py --verdict studies/reuse/results/birthobject/verdict_birthobject.json --out studies/reuse/results/birthobject/figures

Panel 1: J/O* (the pole's mean activation on the new cluster over the old) aligned to UNITE's birth, medians over the live cases of the third set.
Panel 2: E1, the threshold-free break of log J/O* relative to t_b, with the share within one step against the shuffled-births null's 95th percentile.
Panel 3: E3, the two-step ratios into the birth under the layer's scale g_L (J and O*) with their intervals and the frozen lines; beside them SPEC5's
D2 form under the pole's own median scale on this set.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
PRIM, OLD, REAL, FRESH = "#0072B2", "#444444", "#B2182B", "#E69F00"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); R = V["rules"]; rep = V["reported"]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160, gridspec_kw={"width_ratios": [1.1, 1.0, 0.9]})
    ax = axes[0]
    al = rep["JO_aligned_to_tb"]; offs = sorted(int(k) for k in al)
    ax.plot(offs, [al[str(o)]["median"] for o in offs], color=PRIM, lw=2.2, marker="o", ms=4, label=f"third set, {V['count']['live']} live cases")
    for o in offs:
        ax.text(o, al[str(o)]["median"] + 0.03, str(al[str(o)]["n"]), ha="center", fontsize=6, color=MUTED)
    ax.axhline(1.0, color=MUTED, lw=1, ls=":"); ax.axvline(0, color=MUTED, lw=1, ls=":")
    g = rep["gain_over_elsewhere"]
    ax.text(0.02, 0.97, f"gain from t_b−2 to t_b over the case's own two-step gain elsewhere:\n{g['value']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}] (n {g['n_rows']})\n"
            "(SPEC5's fresh set: 0.97 [0.85, 1.06]); the small numbers are the cases entering at each offset", transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(offs); ax.set_ylim(0, 1.2)
    ax.set_xlabel("grid checkpoints from UNITE's birth (J's median activation crosses the pole's 99.9th percentile)", color=INK, fontsize=8)
    ax.set_ylabel("J/O*: the pole's mean activation on the new cluster over the old (median)", color=INK, fontsize=8)
    ax.set_title("J/O* aligned to the birth (medians over the cases entering at each offset; the pre-birth\nrise is composition, not a within-case trend); the gain into the birth is not above the case's gain elsewhere", color=INK, fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right"); style(ax)
    ax = axes[1]
    e1 = R["E1"]; d = e1["break_minus_tb"]; ks = sorted(int(k) for k in d)
    ax.bar(ks, [d[str(k)] for k in ks], color=PRIM, alpha=0.85)
    ax.axvspan(-1.5, 1.5, color=REAL, alpha=0.08)
    ax.text(0.02, 0.97, f"share within one step of t_b: {e1['value']:.3f} [{e1['lo']:.3f}, {e1['hi']:.3f}]\nshuffled-births null, 95th percentile: {e1['null_p95']:.3f}\nE1: {e1['verdict']}",
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("break(log J/O*, 1) minus t_b, in grid steps (Chen et al. 2024's dating rule)", color=INK, fontsize=8); ax.set_ylabel("live cases", color=INK)
    ax.set_title("E1: the share of breaks within one step of the birth is not separated\nfrom the shuffled-births null", color=INK, fontsize=9); style(ax)
    ax = axes[2]
    e3 = R["E3"]; d5 = rep["SPEC5_D1_D3"]
    bars = [("J, layer scale", e3["r_J_ratio"], PRIM), ("O*, layer scale", e3["r_O_ratio"], OLD),
            ("J, pole's median scale", d5["median"]["D2_r_J_ratio"], "#7FB8DC"), ("O*, pole's median scale", d5["median"]["D2_r_O_ratio"], "#999999")]
    x = np.arange(len(bars))
    ax.bar(x, [b[1]["value"] for b in bars], 0.6, color=[b[2] for b in bars], alpha=0.9)
    ax.errorbar(x, [b[1]["value"] for b in bars], yerr=[[b[1]["value"] - b[1]["lo"] for b in bars], [b[1]["hi"] - b[1]["value"] for b in bars]], fmt="none", ecolor=INK, lw=1)
    ax.axhline(1.2, color=REAL, lw=1, ls="--"); ax.text(0.55, 1.23, "J line 1.2", fontsize=7, color=REAL, ha="left")
    ax.axhline(0.8, color=MUTED, lw=1, ls=":"); ax.text(0.55, 0.83, "O* line 0.8", fontsize=7, color=MUTED, ha="left")
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=7.5, rotation=15)
    ax.set_ylabel("two-step ratio into the birth: value at t_b over value at t_b−2 (median)", color=INK, fontsize=8)
    ax.set_title("E3: under the layer's scale both clusters rise into the birth (the scale falls 2.2×);\nunder the pole's own scale the old cluster falls by a tenth and the new one holds", color=INK, fontsize=8.5); style(ax)
    fig.text(0.5, 0.005, f"SPEC8 (reuse-freeze-8), the third case set (127 cases on 65 neurons, layers 0 to 30); source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_birthobject.{ext}")
    print("FIGURES_BIRTHOBJECT_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
