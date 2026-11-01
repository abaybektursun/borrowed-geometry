"""REUSE figures (SPEC §13.4 item 6), three panels from verdict.json, each with the number, its interval and the null drawn on the panel.

    python3 studies/reuse/scripts/figures.py --verdict studies/reuse/results/primary/verdict.json --out studies/reuse/results/primary/figures

1. I per live job at its birth checkpoint, by depth tercile, against the planted band of its tercile (5th–95th percentile, the null), the planted
   weighted median with its interval, and the ceiling median over the jobs' own birth splits with its interval; R1's median I with its interval.
2. Cross fall against foreign fall per live job; the diagonal is the null (O*'s drivers no more than a busy neuron's); R2's median difference.
3. I at T_15 against I at birth for the jobs live at both; the diagonal is the null (no change); R3's median difference.
Regenerated after any correction: the figures read verdict.json only. Written as PNG and SVG.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TER = {0: "#0072B2", 1: "#E69F00", 2: "#009E73"}       # Okabe–Ito blue, orange, bluish green: fixed order by tercile
TER_NAME = {0: "L 0–10", 1: "L 11–21", 2: "L 22–31"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
NULL, CEIL, REAL = "#999999", "#444444", "#B2182B"


BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85)


def axis_range(vals, lo_floor=-0.4, hi_ceiling=1.2):
    """A square range that holds the 1st–99th percentile of the data and at least [−0.4, 1.2] … no wider than the data needs; points outside are counted."""
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    lo = min(0.0, float(np.percentile(v, 1))) - 0.05
    hi = float(np.percentile(v, 99)) + 0.05
    return max(lo, lo_floor), min(hi, hi_ceiling)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def iv(b):
    return f"{b['value']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}]"


def fig1(V, out):
    R1, rep, ref = V["rules"]["R1"], V["reported"], V["references"]["planted"]
    bands = {int(t): v for t, v in ref["bands"].items()}
    jobs = [j for j in V["jobs"] if j["birth_load"]]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    style(ax)
    for t in (0, 1, 2):
        lo, hi = bands[t]
        ax.add_patch(plt.Rectangle((t - 0.42, lo), 0.84, hi - lo, color=NULL, alpha=0.18, lw=0, zorder=1))
        ax.hlines(ref["tercile_medians"][str(t)], t - 0.42, t + 0.42, color=NULL, lw=1.2, zorder=2)
    n_out = 0
    for j in jobs:
        r = j["birth_load"]
        x = j["tercile"] + rng.uniform(-0.28, 0.28)
        if r["cancelled"]:
            ax.plot(x, r["I"], marker="x", ms=5, color=MUTED, mew=0.9, ls="none", zorder=3)
        else:
            ax.plot(x, r["I"], marker="o", ms=4.5, mfc=TER[j["tercile"]], mec="white", mew=0.6, ls="none", zorder=4)
    pl = R1["planted"]
    ax.axhspan(pl["lo"], pl["hi"], color=NULL, alpha=0.25, lw=0, zorder=0)
    ax.axhline(pl["value"], color=NULL, lw=1.4, zorder=2)
    ce = rep.get("I_ceil_own_birth_ceilings") or {}
    if ce.get("value") is not None:
        ax.axhspan(ce["lo"], ce["hi"], color=CEIL, alpha=0.12, lw=0, zorder=0)
        ax.axhline(ce["value"], color=CEIL, lw=1.4, ls="--", zorder=2)
        ax.text(2.55, ce["value"], f"ceiling, own birth splits {iv(ce)}", color=CEIL, fontsize=8, va="bottom", ha="left")
    ax.text(2.55, pl["value"], f"planted median {iv(pl)} (null)", color=MUTED, fontsize=8, va="top", ha="left")
    ax.errorbar([3.2], [R1["value"]], yerr=[[R1["value"] - R1["lo"]], [R1["hi"] - R1["value"]]], fmt="o", color=REAL, ms=7, capsize=4, lw=1.6, zorder=5)
    ax.text(3.2, R1["hi"] + 0.03, f"R1 median I\n{iv(R1)}\n{R1['n_rows']} live jobs", color=REAL, fontsize=8, ha="center", va="bottom")
    ax.set_xticks([0, 1, 2, 3.2])
    ax.set_xticklabels([TER_NAME[t] for t in (0, 1, 2)] + ["all"], color=INK)
    ax.set_xlim(-0.6, 4.6)
    ys = [j["birth_load"]["I"] for j in jobs if np.isfinite(j["birth_load"]["I"])]
    lo_y, hi_y = min(-0.3, np.percentile(ys, 1)), max(1.3, np.percentile(ys, 99))
    n_out = sum(1 for y in ys if y < lo_y or y > hi_y)
    ax.set_ylim(lo_y, hi_y + 0.25)
    ax.set_ylabel("I = Δ(D(O*); J) / Δ(D(J); J) at birth", color=INK, fontsize=10)
    ax.set_title("I per new job at its birth checkpoint, against the planted band of its tercile", color=INK, fontsize=11, loc="left")
    note = "grey box: planted 5th–95th percentile per tercile (count-matched, T_15); grey tick: planted tercile median; × cancelled job" \
        + (f"\n{n_out} live-job point(s) outside the axis range" if n_out else "")
    fig.text(0.01, 0.005, note, color=MUTED, fontsize=7.5, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_I_per_job.{ext}")
    plt.close(fig)


def fig2(V, out):
    R2 = V["rules"]["R2"]
    rows = [j for j in V["jobs"] if j["birth_load"] and not j["birth_load"]["cancelled"]]
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    xs = [j["birth_load"]["falls"]["cross"]["mean"] for j in rows]
    ys = [j["birth_load"]["falls"]["foreign"]["mean"] for j in rows]
    lo, hi = axis_range(xs + ys)
    n_out = sum(1 for x, y in zip(xs, ys) if not (lo <= x <= hi and lo <= y <= hi))
    ax.plot([lo, hi], [lo, hi], color=NULL, lw=1.2, ls="--", zorder=1)
    ax.text(hi, hi, "cross = foreign (null)", color=MUTED, fontsize=8, ha="right", va="bottom")
    if n_out:
        fig.text(0.01, 0.005, f"{n_out} point(s) outside the axis range", color=MUTED, fontsize=7.5, va="bottom")
    for t in (0, 1, 2):
        sel = [j for j in rows if j["tercile"] == t]
        ax.plot([j["birth_load"]["falls"]["cross"]["mean"] for j in sel], [j["birth_load"]["falls"]["foreign"]["mean"] for j in sel],
                marker="o", ms=4.5, mfc=TER[t], mec="white", mew=0.6, ls="none", label=TER_NAME[t], zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("cross fall Δ(D(O*); J) at birth", color=INK, fontsize=10)
    ax.set_ylabel("foreign fall Δ(D_foreign; J) at birth", color=INK, fontsize=10)
    ax.set_title("Is the cross fall specific to O*'s drivers?", color=INK, fontsize=11, loc="left")
    ax.text(0.03, 0.97, f"R2 median (cross − foreign) {iv(R2)}\n{R2['n_rows']} live jobs, {R2['n_neurons']} neurons\n{R2['verdict']}",
            transform=ax.transAxes, color=REAL, fontsize=8.5, va="top", ha="left", bbox=BOX)
    ax.legend(loc="lower right", frameon=False, fontsize=8, title="depth tercile", title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig2_cross_vs_foreign.{ext}")
    plt.close(fig)


def fig3(V, out):
    R3 = V["rules"]["R3"]
    rows = [j for j in V["jobs"] if j["birth_load"] and j["T15"] and not j["birth_load"]["cancelled"] and not j["T15"]["cancelled"]]
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
    style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    xs = [j["birth_load"]["I"] for j in rows]
    ys = [j["T15"]["I"] for j in rows]
    lo, hi = axis_range(xs + ys)
    n_out = sum(1 for x, y in zip(xs, ys) if not (lo <= x <= hi and lo <= y <= hi))
    ax.plot([lo, hi], [lo, hi], color=NULL, lw=1.2, ls="--", zorder=1)
    ax.text(hi, hi, "I_T15 = I_birth (null)", color=MUTED, fontsize=8, ha="right", va="bottom")
    if n_out:
        fig.text(0.01, 0.005, f"{n_out} point(s) outside the axis range", color=MUTED, fontsize=7.5, va="bottom")
    for t in (0, 1, 2):
        sel = [j for j in rows if j["tercile"] == t]
        ax.plot([j["birth_load"]["I"] for j in sel], [j["T15"]["I"] for j in sel], marker="o", ms=4.5, mfc=TER[t], mec="white", mew=0.6, ls="none", label=TER_NAME[t], zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("I at birth", color=INK, fontsize=10)
    ax.set_ylabel("I at T_15", color=INK, fontsize=10)
    ax.set_title("Does reuse grow over training?", color=INK, fontsize=11, loc="left")
    ax.text(0.03, 0.97, f"R3 median (I_T15 − I_birth) {iv(R3)}\n{R3['n_rows']} jobs live at both checkpoints\n{R3['verdict']}",
            transform=ax.transAxes, color=REAL, fontsize=8.5, va="top", ha="left", bbox=BOX)
    ax.legend(loc="lower right", frameon=False, fontsize=8, title="depth tercile", title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig3_I_birth_vs_T15.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.loads(pathlib.Path(a.verdict).read_text())
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(V, out)
    fig2(V, out)
    fig3(V, out)
    print("FIGURES_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
