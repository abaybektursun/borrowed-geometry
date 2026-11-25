"""INSTRUMENTS E6 figures (studies/instruments/SPEC_instruments.md, section "E6"; §16), drawn from verdict_e6b.json and verdict_e6c.json only (fig_e6a
is drawn by e6a_writes.py).

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e6.py --part b|c
        [--verdict studies/instruments/results/e6/verdict_e6<part>.json] [--out studies/instruments/results/e6/figures]

fig_e6b. Panel a: N_O2 (cross/own, side J, unexcluded, mean value, verdict_e1's null with its bootstrap interval) beside E1's Olmo-3 0.163, E1b's
gemma-3 and Qwen3 and E5's N_T4 (E1b's rule on Olmo-3), each with its interval from its verdict file; the 0.10, 0.05 and 0.03 lines. Panel b: the
per-layer |ā| profile of OLMo-2 and Olmo-3 (E1b's 200 background positions, the same positions on both): the median |ā| over a layer's neurons
(solid) and the layer's top-1% cut (dashed), log scale.
fig_e6c. Panel a: per case I_marked (the marked-token write) against I_free (E1's write at every position), excluded construction, mean value,
cases live under both; the marked null's 95th percentile and median drawn on the I_marked axis, the identity line dotted. Panel b: the medians with
their intervals over neurons: I_free (E1's bank), I_marked under mean and zero, and the own_e fall under the marked write with its 0.10 room line.
A verdict whose run is not under studies/instruments/results/ is stamped DRY RUN; cancelled readings are stamped in their panel.
"""
import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import figures_e5 as F5  # noqa: E402  (style, point, hline, stamp and the palette; unchanged)

RES = REPO / "studies/instruments/results"


def dry_of(V: dict) -> bool:
    return not V["inputs"]["run"].startswith("studies/instruments/results/")


def fig_b(V: dict, out: pathlib.Path):
    R, rp = V["reading"], V["reported"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.28})
    for x in (ax_a, ax_b):
        F5.style(x)
    pts = [("E6b\nOLMo-2-1124-7B", R["N_O2"], F5.SERIES[0])] + [(k.replace(" (", "\n(").replace(" ", "\n", 1).replace("-4b-pt", "\n4b-pt").replace("-4B-Base", "\n4B-Base"), d, F5.INK2) for k, d in rp["references"].items()]
    for i, (lab, d, c) in enumerate(pts):
        F5.point(ax_a, i, d, c, ms=8 if i == 0 else 6)
        ax_a.annotate(f"{d['value']:.3f}", (i, d["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=F5.INK2)
    for y in (0.10, 0.05, 0.03):
        F5.hline(ax_a, y, f"{y:.2f}")
    ax_a.axhline(0, color=F5.GREY, lw=0.8)
    ax_a.set_xticks(range(len(pts)), [p[0] for p in pts], fontsize=7.5)
    ax_a.set_ylabel("N = cross fall / own fall (side J, unexcluded, mean value)", fontsize=8.5, color=F5.INK)
    ax_a.set_title("a  the generic term on OLMo-2 beside the earlier models", loc="left", fontsize=9.5, color=F5.INK)
    ax_a.text(0.0, -0.22, f"reading: {R['reading']}", transform=ax_a.transAxes, fontsize=8, color=F5.INK, wrap=True)
    for (mk, lab), c in zip((("o2", "OLMo-2-1124-7B"), ("o7_e5_t4", "Olmo-3-1025-7B stage1-step1413814 (E5 T4)")), (F5.SERIES[0], F5.SERIES[1])):
        p = rp["abar_profile"][mk]
        L = np.arange(p["n_layers"])
        ax_b.plot(L, p["median_abs"], color=c, lw=1.8, label=f"{lab}: median |ā|")
        ax_b.plot(L, p["top1pct_cut"], color=c, lw=1.4, ls=(0, (4, 2)), label=f"{lab}: top-1% cut")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("layer", fontsize=8.5, color=F5.INK)
    ax_b.set_ylabel("|ā| over E1b's 200 background positions", fontsize=8.5, color=F5.INK)
    ax_b.set_title("b  per-layer |ā| profile", loc="left", fontsize=9.5, color=F5.INK)
    ax_b.legend(frameon=False, fontsize=7.5)
    if R["reading"].startswith("cancelled"):
        F5.stamp(ax_a, R["reading"])
    if dry_of(V):
        F5.stamp(ax_b, "DRY RUN")
    save(fig, out, "fig_e6b")


def fig_c(V: dict, out: pathlib.Path):
    rp, R = V["reported"], V["readings"]["I_marked_mean_e"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.3})
    for x in (ax_a, ax_b):
        F5.style(x)
    rows = [r for r in rp["per_case"] if r["live_marked"] and r["live_free"] and np.isfinite(r["I_marked_mean_e"])]
    xf, ym = np.array([r["I_free_mean_e"] for r in rows]), np.array([r["I_marked_mean_e"] for r in rows])
    ax_a.scatter(xf, ym, s=16, color=F5.SERIES[0], edgecolor="white", linewidth=0.4)
    lo, hi = float(min(xf.min(), ym.min(), 0)), float(max(xf.max(), ym.max(), 0.2))
    ax_a.plot([lo, hi], [lo, hi], color=F5.GREY, lw=1, ls=":")
    F5.hline(ax_a, R["lines"]["null_p95"], f"null p95 {R['lines']['null_p95']:.3f}")
    F5.hline(ax_a, R["lines"]["null_median"], f"null median {R['lines']['null_median']:.3f}")
    ax_a.set_xlabel("I_free (E1: the value written at every window position)", fontsize=8.5, color=F5.INK)
    ax_a.set_ylabel("I_marked (the value written at the marked token only)", fontsize=8.5, color=F5.INK)
    ax_a.set_title(f"a  per case, excluded, mean value ({len(rows)} cases live under both)", loc="left", fontsize=9.5, color=F5.INK)
    ax_a.text(0.0, -0.2, f"reading: {R['reading']}", transform=ax_a.transAxes, fontsize=8, color=F5.INK, wrap=True)
    pts = [("I_free\n(E1)", rp["I_free_E1"], F5.INK2), ("I_marked\nmean", rp["I_marked"]["mean__e"], F5.SERIES[0]),
           ("I_marked\nzero", rp["I_marked"]["zero__e"], F5.SERIES[0]), ("own_e fall\nmarked, mean", rp["own_e_fall_marked"]["mean"], F5.SERIES[1])]
    for i, (lab, d, c) in enumerate(pts):
        F5.point(ax_b, i, d, c)
        ax_b.annotate(f"{d['value']:.3f}", (i, d["hi"]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=F5.INK2)
    ax_b.axhline(0.10, color=F5.INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax_b.annotate("room 0.10 (own_e fall)", (1.0, 0.10), xycoords=("axes fraction", "data"), xytext=(2, 7), textcoords="offset points",
                  fontsize=7.5, color=F5.INK2, va="center")
    ax_b.axhline(R["lines"]["null_p95"], color=F5.INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax_b.annotate(f"marked null p95 {R['lines']['null_p95']:.3f} (56 pairs)", (1.0, R["lines"]["null_p95"]), xycoords=("axes fraction", "data"),
                  xytext=(2, -7), textcoords="offset points", fontsize=7.5, color=F5.INK2, va="center")
    F5.hline(ax_b, R["lines"]["null_median"], f"marked null median {R['lines']['null_median']:.3f}")
    ax_b.axhline(0, color=F5.GREY, lw=0.8)
    ax_b.set_xticks(range(len(pts)), [p[0] for p in pts], fontsize=8)
    ax_b.set_title("b  medians over cases, bootstrap over neurons (2,000 draws, seed 0)", loc="left", fontsize=9.5, color=F5.INK)
    ax_b.text(0.0, -0.2, "the null's 95th percentile is a plain percentile over 56 pairs at layers 5, 15, 26; its own interval is [0.047, 0.206]\n"
              "(READ_e6ac.md); the zero-at-every-position null's 95th percentile is 0.205 [0.103, 0.376] (E1), overlapping",
              transform=ax_b.transAxes, fontsize=7.5, color=F5.INK2)
    if R["reading"].startswith("cancelled"):
        F5.stamp(ax_b, R["reading"])
    if dry_of(V):
        F5.stamp(ax_a, "DRY RUN")
    save(fig, out, "fig_e6c")


def save(fig, out: pathlib.Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["b", "c"])
    ap.add_argument("--verdict", default=None)
    ap.add_argument("--out", default=str(RES / "e6/figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict or RES / f"e6/verdict_e6{a.part}.json")
    V = json.loads(vp.read_text())
    (fig_b if a.part == "b" else fig_c)(V, pathlib.Path(a.out))
    print(f"FIGURES_E6 {a.part} -> {a.out}")


if __name__ == "__main__":
    main()
