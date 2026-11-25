"""SPEC5 DATING figures from verdict_dating.json only. PNG and SVG.

    python3 studies/reuse/scripts/figures_dating.py --verdict studies/reuse/results/dating/verdict_dating.json --out studies/reuse/results/dating/figures

Panel 1: the new region's relative activation r_J(t) per live case (thin) with the medians per set and the old region's median, over the grid.
Panel 2: the same aligned to each case's birth (t − t_b), medians with interquartile bands, both sets.
Panel 3: the largest adjacent ratio per live case, with the doubling line and D1's share per set.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
PRIM, FRESH, OLD, REAL = "#0072B2", "#E69F00", "#444444", "#B2182B"   # Okabe–Ito blue and orange (validated), dark grey, red
BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in V["cases"] if c["live"]]
    ts = sorted(int(k[2:]) for k in V["reported"]["curves"]["primary"].keys())
    T = len(ts)

    def arr(c, key):
        v = np.array(c[key], float)
        ok = np.array(c["valid"], bool)
        v[~ok] = np.nan
        return v
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160, gridspec_kw={"width_ratios": [1.1, 1.1, 0.8]})
    ax = axes[0]
    for c in cases:
        ax.plot(ts, arr(c, "r_J"), color=PRIM if c["set"] == "primary" else FRESH, lw=0.5, alpha=0.18, zorder=2)
    for tag, col in (("primary", PRIM), ("fresh", FRESH)):
        med = [np.nanmedian([arr(c, "r_J")[i] for c in cases if c["set"] == tag]) for i in range(T)]
        ax.plot(ts, med, color=col, lw=2.2, zorder=5, label=f"r_J median, {tag}")
    medO = [np.nanmedian([arr(c, "r_O")[i] for c in cases]) for i in range(T)]
    ax.plot(ts, medO, color=OLD, lw=1.8, ls="--", zorder=5, label="r_O median, both sets")
    ax.set_xticks(ts)
    ax.set_xticklabels([f"T_{t}" for t in ts], rotation=60, fontsize=7)
    ax.set_ylim(-0.25, 3.25)
    ax.text(0.02, 0.03, "early checkpoints: few valid cases and small scales (see the valid shares)", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_ylabel("relative activation: mean a_P on the region / the pole's scale s_P(t)", color=INK, fontsize=8)
    ax.set_title(f"The pole's response to the new region (J) and the old one (O*) across the grid\n({len(cases)} live cases; thin lines are cases on valid checkpoints)", color=INK, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    style(ax)
    ax = axes[1]
    offs = list(range(-8, 4))
    for tag, col in (("primary", PRIM), ("fresh", FRESH)):
        rows = []
        for c in cases:
            if c["set"] != tag:
                continue
            r = arr(c, "r_J"); b = ts.index(c["birth"])
            rows.append([r[b + o] if 0 <= b + o < T else np.nan for o in offs])
        R = np.array(rows)
        med, q1, q3 = np.nanmedian(R, 0), np.nanpercentile(R, 25, 0), np.nanpercentile(R, 75, 0)
        n = np.sum(np.isfinite(R), 0)
        ax.fill_between(offs, q1, q3, color=col, alpha=0.15, lw=0)
        ax.plot(offs, med, color=col, lw=2.2, marker="o", ms=4, label=f"r_J median, {tag} (n at t_b {int(n[offs.index(0)])})")
    rowsO = []
    for c in cases:
        r = arr(c, "r_O"); b = ts.index(c["birth"])
        rowsO.append([r[b + o] if 0 <= b + o < T else np.nan for o in offs])
    ax.plot(offs, np.nanmedian(np.array(rowsO), 0), color=OLD, lw=1.8, ls="--", label="r_O median, both sets")
    ax.axvline(0, color=MUTED, lw=1.0, ls=":")
    ax.text(0.1, 1.75, "t_b: UNITE's birth\n(J's median activation crosses\nthe pole's 99.9th percentile)", color=MUTED, fontsize=7, va="top")
    ax.set_xticks(offs)
    ax.set_xticklabels([str(o) for o in offs], fontsize=8)
    ax.set_xlabel("grid checkpoints from the birth checkpoint", color=INK)
    ax.set_ylim(-0.25, 1.85)
    ax.set_title("The same, aligned to each case's birth (median with interquartile band)", color=INK, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    style(ax)
    ax = axes[2]
    R = V["rules"]
    for tag, col, shift in (("primary", PRIM, -0.2), ("fresh", FRESH, 0.2)):
        vals = [c["largest_adjacent_ratio"] for c in cases if c["set"] == tag and c.get("largest_adjacent_ratio") is not None and np.isfinite(c["largest_adjacent_ratio"])]
        vals = np.clip(vals, 0, 6)
        ax.hist(vals, bins=np.linspace(0, 6, 25), color=col, alpha=0.5, label=f"{tag} ({len(vals)})")
    ax.axvline(2.0, color=REAL, lw=1.4, ls="--")
    d1 = {tag: R.get(f"D1 {tag}", {}) for tag in ("primary", "fresh")}
    txt = "; ".join(f"{tag}: D1 {d['value']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]" if "value" in d else f"{tag}: D1 {d.get('verdict', 'not read')}" for tag, d in d1.items())
    ax.text(0.02, 0.98, "share of live cases with a doubling pair\n" + txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=REAL, bbox=BOX)
    ax.set_xlabel("largest ratio of r_J between adjacent valid checkpoints (clipped at 6)", color=INK, fontsize=8)
    ax.set_ylabel("live cases", color=INK)
    ax.set_title("Doubling pairs: the line at 2", color=INK, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    style(ax)
    if V.get("amendment"):
        fig.text(0.5, 0.005, f"SPEC5 amendment {V['amendment']}, a post-unblinding exploratory deviation (no rule reading): s_P(t) is the scale pipeline's own median at each checkpoint ({V['inputs'].get('scale_run', 'scale run')}); "
                 f"source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    else:
        fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_dating.{ext}")
    plt.close(fig)
    print("FIGURES_DATING_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
