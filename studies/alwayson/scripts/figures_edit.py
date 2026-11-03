"""ALWAYSON SPEC2 figure from verdict_edit.json and exploratory_rep_fable.json only. PNG and SVG.

    uv run --no-project --with matplotlib --with numpy python studies/alwayson/scripts/figures_edit.py \
        --verdict studies/alwayson/results/edit/verdict_edit.json --exploratory studies/alwayson/results/edit/exploratory_rep_fable.json \
        --out studies/alwayson/results/edit/figures

Left: the frozen loop flag (rep or cut) per arm with its interval, the room floor and the positive control's floor drawn.
Middle: the repetition flag alone per arm (amendment 2b, exploratory). Right: the reduction R^rep = rep_0 - rep_a per edited arm
with its interval; the E1 line (half of the editor's reduction) and the E2 line (0.05 above the random columns) drawn.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID, LINE = "#222222", "#666666", "#DDDDDD", "#B2182B"
ARMS = ("A0", "A1", "A2", "A3", "A4")
NAMES = {"A0": "base", "A1": "editor's edit", "A2": "always-on cols", "A3": "random cols", "A4": "editor's cols"}
NORMS = "‖ΔW‖_F per block (15 / 19): the editor's edit 1.75 / 1.40 on its 64 columns; the always-on, random and editor's columns at the matched 0.40 / 0.49 (64 columns each)"
COLOR = {"A0": "#777777", "A1": "#0072B2", "A2": "#E69F00", "A3": "#009E73", "A4": "#CC79A7"}


def bars(ax, vals, los, his, title, ylabel):
    x = np.arange(len(ARMS))
    ax.bar(x, vals, 0.55, color=[COLOR[a] for a in ARMS], alpha=0.9)
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="none", ecolor=INK, lw=1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([NAMES[a] for a in ARMS], fontsize=7.5); ax.set_ylim(0, 1.12)
    ax.set_ylabel(ylabel, color=INK, fontsize=8); ax.set_title(title, color=INK, fontsize=8.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--exploratory", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); X = json.load(open(a.exploratory)); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    arms = V["reported"]["arms"]; R = V["reported"]["R"]
    pc = V["gates"]["positive_control"]; room = V["gates"]["room"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160)
    ax = axes[0]
    L = [arms[k]["L"] for k in ARMS]; lo = [arms[k]["L_interval"]["lo"] for k in ARMS]; hi = [arms[k]["L_interval"]["hi"] for k in ARMS]
    bars(ax, L, lo, hi, f"frozen loop flag (rep or cut), 4,096-token cap: saturated\nR_1 = {R['A1']['R']:.3f} [{R['A1']['interval']['lo']:.3f}, {R['A1']['interval']['hi']:.3f}] under the positive control's floor 0.15; E1, E2 not read",
         "share of the 200 answers that loop (rep or cut)")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":"); ax.text(-0.3, 0.52, "room floor 0.50", fontsize=7, color=MUTED, ha="left")
    ax.axhline(L[0] - 0.15, color=LINE, lw=1, ls="--"); ax.text(4.4, L[0] - 0.15 - 0.045, "positive control: L_1 must fall under L_0 − 0.15", fontsize=7, color=LINE, ha="right")
    ax = axes[1]
    rep = [X["rep_share"][k] for k in ARMS]
    b0 = X["bootstraps"][0]
    rlo = [b0["share_intervals"][k][0] for k in ARMS]; rhi = [b0["share_intervals"][k][1] for k in ARMS]
    bars(ax, rep, rlo, rhi, f"repetition flag alone (amendment 2b, exploratory): reads\nR_1^rep = {X['R_rep']['A1']:.3f} [{b0['R_intervals']['A1'][0]:.3f}, {b0['R_intervals']['A1'][1]:.3f}] over the floor 0.15",
         "share of the 200 answers with a repeated 10-gram (3 times, within 100 tokens);\nintervals: each arm's own 95% bootstrap over problems")
    ax.axhline(0.5, color=MUTED, lw=1, ls=":"); ax.text(-0.3, 0.52, "room floor 0.50", fontsize=7, color=MUTED, ha="left")
    ax = axes[2]
    ks = ARMS[1:]; x = np.arange(len(ks))
    vals = [X["R_rep"][k] for k in ks]; los = [b0["R_intervals"][k][0] for k in ks]; his = [b0["R_intervals"][k][1] for k in ks]
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="o", color=INK, ecolor=INK, lw=1, ms=0)
    ax.scatter(x, vals, s=36, color=[COLOR[k] for k in ks], zorder=3)
    for i, v in enumerate(vals):
        ax.text(i + 0.1, v, f"{v:.3f}", fontsize=7, color=INK, va="center")
    e1 = 0.5 * X["R_rep"]["A1"]; ax.axhline(e1, color=LINE, lw=1, ls="--"); ax.text(3.4, e1 + 0.008, f"E1 line at half of the editor's point reduction ({e1:.3f}); the rule reads the ratio's interval", fontsize=6.5, color=LINE, ha="right")
    e2 = X["R_rep"]["A3"] + 0.05; ax.axhline(e2, color=MUTED, lw=1, ls=":"); ax.text(3.4, e2 - 0.02, f"E2 line at the random columns' point + 0.05 ({e2:.3f}); the rule reads the difference's interval", fontsize=6.5, color=MUTED, ha="right")
    ax.axhline(0, color=GRID, lw=0.8)
    rl = X["rules"]["seed0"]
    ax.text(0.02, 0.97, f"ρ^rep = R_2/R_1 = {X['rho_rep']:.3f} [{b0['rho_interval'][0]:.3f}, {b0['rho_interval'][1]:.3f}] against 0.5: {rl['E1']['position']}\nR_2 − R_3 = {X['e2_rep']:.3f} [{b0['e2_interval'][0]:.3f}, {b0['e2_interval'][1]:.3f}] against 0.05: {rl['E2']['position']}\n(exploratory; decides nothing pre-registered)",
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.set_xticks(x); ax.set_xticklabels([NAMES[k] for k in ks], fontsize=7.5); ax.set_ylim(-0.08, 0.45)
    ax.set_ylabel("reduction of the repetition share, R^rep = rep_0 − rep_a (paired)", color=INK, fontsize=8)
    ax.set_title("the always-on edit achieves 0.30 of the editor's reduction at the cap;\nnot separated from half of it nor from random columns at the same norm", color=INK, fontsize=8.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    fig.text(0.5, 0.022, NORMS, ha="center", va="bottom", fontsize=6.5, color=MUTED)
    fig.text(0.5, 0.005, f"ALWAYSON SPEC2 (alwayson-freeze-2), Qwen3.5-0.8B, 200 MATH-500 problems, one sample each, thinking on, 4,096-token cap; 95% bootstrap over problems; sources {pathlib.Path(a.verdict).as_posix()}, {pathlib.Path(a.exploratory).as_posix()}",
             ha="center", va="bottom", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_edit.{ext}")
    print("FIGURES_EDIT_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
