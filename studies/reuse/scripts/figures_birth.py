"""SPEC4 BIRTH figures (studies/reuse/SPEC4_birth.md §12 item 8), from verdict_birth.json and the earlier verdict files only. PNG and SVG.

    python3 studies/reuse/scripts/figures_birth.py --verdict studies/reuse/results/birth/verdict_birth.json --out studies/reuse/results/birth/figures

1. Part A, one point per case live at birth: r_a (the new region's driver activity at t_b−1 relative to the old region's) against r_ω (the pole's
   reading of those drivers, likewise); the 0.5 lines split the plane into L1's four readings; the medians of each set with their intervals.
2. The high-background term: I at birth and at T_15 before the exclusion (the primary and amend2 banks) beside I′ after it (this run), each
   against its own null (median with interval, and the 95th percentile the room gate reads) and its ceiling.
Regenerated after any correction: the figures read the verdict files only.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
TER = {0: "#0072B2", 1: "#E69F00", 2: "#009E73"}       # Okabe–Ito, fixed order by tercile (validated: all pairs pass; orange carries labels)
TER_NAME = {0: "L 0–10", 1: "L 11–21", 2: "L 22–31"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
NULL, CEIL, REAL = "#999999", "#444444", "#B2182B"
BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def iv(b):
    return f"{b['value']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}]"


def fig_part_a(V, out):
    PA, cases = V["part_a"], V["cases"]
    live = {r["job"] for k in ("primary_birth", "fresh_birth") for r in cases[k] if not r["cancelled"]}
    rows = [x for x in PA.values() if x["job"] in live]
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=160)
    lim = 2.0
    out_of = 0
    for x in rows:
        ra, rw = x["r_a"], x["r_w"]
        if not (np.isfinite(ra) and np.isfinite(rw)):
            out_of += 1
            continue
        cx, cy = min(ra, lim), min(rw, lim)
        if cx != ra or cy != rw:
            out_of += 1
        m = "o" if x["set"] == "primary" else "^"
        ax.plot(cx, cy, marker=m, ms=5 if m == "o" else 6, mfc=TER[x["tercile"]] if m == "o" else "white", mec=TER[x["tercile"]], mew=1.0, ls="none", alpha=0.85, zorder=3)
    ax.axvline(0.5, color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.axhline(0.5, color=MUTED, lw=1.0, ls="--", zorder=1)
    for tag, mk in (("primary", "o"), ("fresh", "^")):
        r = V["rules"].get(f"L1 {tag}", {})
        if "medians" in r:
            a, w = r["medians"]["r_a"], r["medians"]["r_w"]
            ax.errorbar([min(a["value"], lim)], [min(w["value"], lim)], xerr=[[a["value"] - a["lo"]], [a["hi"] - a["value"]]], yerr=[[w["value"] - w["lo"]], [w["hi"] - w["value"]]],
                        fmt=mk, color=REAL, mfc=REAL if mk == "o" else "white", ms=9, capsize=4, lw=1.6, zorder=6)
            ax.text(0.03, 1.72 - (0.0 if tag == "primary" else 0.16), f"{tag}: r_a {iv(a)}, r_ω {iv(w)}\n{r['verdict']} ({r['n_cases']} live)", color=REAL, fontsize=8, bbox=BOX, zorder=7, va="top")
    for (x, y, s, ha, va) in ((lim - 0.02, 0.02, "H_read: drivers active, reading not yet", "right", "bottom"), (0.02, lim - 0.02, "H_arrive: reading set, drivers not yet", "left", "top"),
                              (lim - 0.02, lim - 0.02, "both present (H_gate if the gate is down)", "right", "top"), (0.02, 0.28, "H_both: neither", "left", "bottom")):
        ax.text(x, y, s, color=MUTED, fontsize=8, ha=ha, va=va, style="italic")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("r_a: J's drivers' activity at t_b−1 over t_b, relative to O*'s", color=INK)
    ax.set_ylabel("r_ω: P's alignment with J's drivers at t_b−1 over t_b, relative to O*'s", color=INK)
    style(ax)
    h = [plt.Line2D([], [], marker="o", color=TER[t], ls="none", ms=5, label=TER_NAME[t]) for t in (0, 1, 2)]
    h += [plt.Line2D([], [], marker="o", color=MUTED, ls="none", ms=5, label="primary case (re-analysis)"), plt.Line2D([], [], marker="^", color=MUTED, mfc="white", ls="none", ms=6, label="fresh case (confirmatory)")]
    ax.legend(handles=h, fontsize=8, loc="lower center", frameon=False, ncol=2)
    ax.set_title(f"Part A: what is in place the checkpoint before a birth ({len(rows)} live cases; {out_of} clipped at {lim:.0f} or undefined)", color=INK, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_part_a.{ext}")
    plt.close(fig)


def before():
    v1 = json.load(open(REPO / "studies/reuse/results/primary/verdict.json"))
    v2 = json.load(open(REPO / "studies/reuse/results/amend2/verdict2.json"))
    m15 = json.load(open(REPO / "studies/reuse/results/amend2/1/t15/metrics.json"))
    ceil15 = [x for x in m15["summary"]["ceiling_I"].values() if x is not None and np.isfinite(x)]
    pl15 = v1["references"]["planted"]
    return {"birth": {"I": v1["rules"]["R1"], "null": v2["reported"]["planted_birth"], "ceil": v1["reported"]["I_ceil_own_birth_ceilings"]["value"]},
            "T15": {"I": v1["reported"]["I_T15"], "null": {**v2["reported"]["t15_comparison"]["planted_T15"], "p95": pl15["p95"]}, "ceil": float(np.median(ceil15))}}


def fig_hub(V, out):
    B = before()
    R, G = V["reported"], V["gates"]
    cols = [("birth", "I (primary bank)", B["birth"]["I"], B["birth"]["null"], B["birth"]["ceil"]),
            ("birth", "I′ (B_t excluded)", R["I_prime"]["birth_primary"], R["nulls"]["birth"], G["room_c"]["ceiling_median"]),
            ("T_15", "I (primary bank)", B["T15"]["I"], B["T15"]["null"], B["T15"]["ceil"]),
            ("T_15", "I′ (B_t excluded)", R["I_prime"]["T15_primary"], R["nulls"]["T15"], G["room_c15"]["ceiling_median"])]
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=160)
    for i, (t, name, I, nl, ce) in enumerate(cols):
        x = i + (0.25 if i >= 2 else 0)
        ax.add_patch(plt.Rectangle((x - 0.32, nl["lo"]), 0.64, nl["hi"] - nl["lo"], color=NULL, alpha=0.25, lw=0, zorder=1))
        ax.hlines(nl["value"], x - 0.32, x + 0.32, color=NULL, lw=1.4, zorder=2)
        ax.hlines(nl["p95"], x - 0.32, x + 0.32, color=NULL, lw=1.0, ls=":", zorder=2)
        ax.text(x + 0.34, nl["p95"], "null p95", color=MUTED, fontsize=7, va="center")
        ax.hlines(ce, x - 0.32, x + 0.32, color=CEIL, lw=1.4, ls="--", zorder=2)
        ax.text(x + 0.34, ce, "ceiling", color=CEIL, fontsize=7, va="center")
        ax.errorbar([x], [I["value"]], yerr=[[I["value"] - I["lo"]], [I["hi"] - I["value"]]], fmt="o", color=REAL, ms=7, capsize=4, lw=1.6, zorder=5)
        ax.text(x - 0.36, I["value"], iv(I), color=REAL, fontsize=8, ha="right", va="center", bbox=BOX)
        ax.text(x, -0.1, f"{name}\nnull {nl['value']:.3f}, p95 {nl['p95']:.2f}\nroom {ce - nl['p95']:.2f}", color=MUTED, fontsize=7.5, ha="center", va="top")
    ax.set_xticks([0, 1, 2.25, 3.25]); ax.set_xticklabels(["birth", "birth", "T_15", "T_15"], color=INK)
    ax.set_xlim(-1.0, 3.9)
    lo = min(0.0, min(c[3]["lo"] for c in cols)) - 0.05
    hi = max(max(c[4] for c in cols), max(c[2]["hi"] for c in cols)) + 0.1
    ax.set_ylim(lo - 0.25, hi)
    ax.set_ylabel("reuse ratio I (old-region drivers' fall / own drivers' fall)", color=INK)
    style(ax)
    h = [plt.Line2D([], [], marker="o", color=REAL, ls="none", label="median over live primary cases, 95% interval"), plt.Rectangle((0, 0), 1, 1, color=NULL, alpha=0.4, label="two-neuron null: median, interval, 95th percentile"),
         plt.Line2D([], [], color=CEIL, ls="--", label="same-cluster ceiling, median")]
    ax.legend(handles=h, fontsize=8, loc="upper left", frameon=False)
    ax.set_title("The high-background term: I before and I′ after excluding the top 1% of upstream neurons\nby background activation, same cases, each against its own null and ceiling", color=INK, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig2_hub.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_part_a(V, out)
    fig_hub(V, out)
    print("FIGURES_BIRTH_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
