"""INSTRUMENTS E2 figure (studies/instruments/SPEC_instruments.md §16, fig_e2, panels a to d), drawn from verdict_e2.json alone.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e2.py
        [--verdict studies/reproductions/instruments_e2/results/verdict_e2.json] [--out studies/reproductions/instruments_e2/results/figures]

Panel a: R = rep_base - rep_arm per arm with its paired 95% interval; the 0.15 positive-control line (R1) and 0 (grey); the random-column
controls (R_norm, R_KL) drawn grey as the null. Title: R1 and R2's readings. Panel b: R against delta loss on the 500 held-out windows (both
intervals) for P16, P64, P256 joined in dose order, with E, D, A, R_norm and R_KL as labelled points; title: R5's reading. Panel c:
Kaplan-Meier share of answers without a repetition onset (first occurrence, amendment 11) against generated tokens for base, E and P64, censored
at the cap; medians in the legend (exact Kaplan-Meier, READ_e2 item 5) with the share of the verdict's bootstrap draws in which the
median is not reached (item 6); the 0.5 line. Panel d: accuracy per arm with its interval, the base arm's as a grey reference line;
censored at the cap (amendment 13). Footer: verdict path and commit. A verdict read from a bank under a dryrun directory is stamped DRY RUN.
"""
import argparse
import json
import pathlib
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
E2 = REPO / "studies/reproductions/instruments_e2/results"
INK, INK2, GRID, NULL = "#0b0b0b", "#52514e", "#d9d8d4", "#8a8984"
BLUE, ORANGE = "#2a78d6", "#eb6834"
ARMS = ("E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL")
COLOR = {"base": INK2, "E": BLUE, "D": ORANGE, "A": ORANGE, "P16": ORANGE, "P64": ORANGE, "P256": ORANGE, "R_norm": NULL, "R_KL": NULL}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def reading(r: dict) -> str:
    if "lo" in r:
        return f"{r['value']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]: {r['reading']}"
    return r["reading"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(E2 / "verdict_e2.json"))
    ap.add_argument("--out", default=str(E2 / "figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V = json.loads(vp.read_text())
    P, Ru = V["reported"]["per_arm"], V["rules"]
    dry = "dryrun" in pathlib.Path(V["inputs"]["bank"]).parts
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    done = [x for x in ARMS if P[x]["complete"] and "R" in P[x]]
    cap = P["base"]["km_first"]["cap"]
    fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(14, 10.5))
    for x in (ax, bx, cx, dx):
        style(x)

    # ------------------------------------------------------------------ panel a: R per arm
    for i, x in enumerate(done):
        r, iv = P[x]["R"], P[x]["R_interval"]
        ax.bar(i, r, width=0.6, color=COLOR[x], zorder=2)
        ax.plot([i, i], [iv["lo"], iv["hi"]], color=INK, lw=1.3, zorder=3)
        ax.text(i, max(r, iv["hi"]) + 0.01, f"{r:.2f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.axhline(0.15, color=INK2, ls="--", lw=1.1)
    ax.text(-0.45, 0.155, "positive-control line 0.15 (R1)", ha="left", va="bottom", color=INK2, fontsize=8, zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axhline(0, color=NULL, lw=0.8)
    ax.set_xticks(range(len(done)), done, color=INK)
    ax.set_ylabel("R = rep_base − rep_arm (repetition share, paired 95% CI)", color=INK)
    ax.set_title(f"a. R1 {reading(Ru['R1'])}\nR2 (Q = R_P64 / R_E) {reading(Ru['R2'])}", color=INK, fontsize=10, loc="left")

    # ------------------------------------------------------------------ panel b: dose and collateral
    dose = [x for x in ("P16", "P64", "P256") if x in done]
    bx.plot([P[x]["delta_loss"] for x in dose], [P[x]["R"] for x in dose], color=ORANGE, lw=2, zorder=2)
    for x in done:
        p = P[x]
        dl, r = p["delta_loss"], p["R"]
        bx.errorbar(dl, r, xerr=[[dl - p["delta_loss_interval"]["lo"]], [p["delta_loss_interval"]["hi"] - dl]],
                    yerr=[[r - p["R_interval"]["lo"]], [p["R_interval"]["hi"] - r]], fmt="o", ms=8, color=COLOR[x], ecolor=COLOR[x], elinewidth=1,
                    mec="white", mew=2, zorder=3)
        bx.annotate(x, (dl, r), xytext=(7, 5), textcoords="offset points", color=INK, fontsize=9)
    bx.axhline(0, color=NULL, lw=0.8)
    bx.axvline(0, color=NULL, lw=0.8)
    bx.set_xlabel("Δloss: NLL_arm − NLL_base, nats per token, 500 held-out windows (95% CI)", color=INK)
    bx.set_ylabel("R (paired 95% CI)", color=INK)
    r5 = Ru["R5"]
    bx.set_title(f"b. dose: R5 {r5['reading']}" + (f"\nR / Δloss: " + ", ".join(f"{k} {v:.1f}" for k, v in r5["effect_per_loss"].items() if v is not None)
                                                   if "effect_per_loss" in r5 else ""), color=INK, fontsize=10, loc="left")

    # ------------------------------------------------------------------ panel c: onset survival
    for x in ("base", "E", "P64"):
        p = P[x]
        if not p["complete"]:
            continue
        km = p["km_first"]
        t = [0.0] + [v for v in km["t"] for _ in (0, 1)] + [km["cap"]]
        s = [1.0, 1.0] + [v for v in km["s"] for _ in (0, 1)]
        s = s[:len(t)]
        med = p["onset_first_km"]["median"]
        nr = f"; not reached in {p['onset_first_km_boot_not_reached']:.0%} of {V['inputs']['n_boot']:,} bootstrap draws"
        cx.plot(t, s, color=COLOR[x] if x != "base" else INK, lw=2,
                label=f"{x}: median onset " + (f"{med:.0f} tokens" if med is not None else "not reached") + nr)
    cx.axhline(0.5, color=NULL, ls="--", lw=1)
    cx.set_xlim(0, P["base"]["km_first"]["cap"] if P["base"]["complete"] else None)
    cx.set_ylim(0, 1.02)
    cx.set_xlabel("generated tokens (Kaplan–Meier, censored at the cap)", color=INK)
    cx.set_ylabel("share of answers without a repetition onset", color=INK)
    cx.legend(frameon=False, fontsize=9, loc="lower left")
    cx.set_title("c. onset of the first repeated 10-gram (first occurrence)", color=INK, fontsize=10, loc="left")

    # ------------------------------------------------------------------ panel d: accuracy
    acc = [x for x in ("base",) + ARMS if P[x]["complete"]]
    for i, x in enumerate(acc):
        p = P[x]
        dx.plot(i, p["accuracy"], "o", ms=9, color=COLOR[x], mec="white", mew=2, zorder=3)
        dx.plot([i, i], [p["accuracy_interval"]["lo"], p["accuracy_interval"]["hi"]], color=COLOR[x], lw=1.3, zorder=2)
    if P["base"]["complete"]:
        dx.axhline(P["base"]["accuracy"], color=NULL, lw=1, ls="--")
        dx.text(len(acc) - 0.5, P["base"]["accuracy"], "base", ha="right", va="bottom", color=INK2, fontsize=8)
    dx.set_xticks(range(len(acc)), acc, color=INK)
    dx.set_ylabel("exact-match accuracy of the last boxed answer (95% CI)", color=INK)
    dx.set_title(f"d. accuracy, censored at the {cap:,}-token cap (amendment 13)", color=INK, fontsize=10, loc="left")

    n = P["base"]["n"]
    title = ("DRY RUN (planted bank). " if dry else "") + "E2: which factor of the attribution carries the loop edit (Qwen3.5-0.8B, blocks 15 and 19)"
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.022, f"{n} MATH-500 problems per arm, thinking on, temperature 0.6, presence penalty 1.5, cap {cap:,} new tokens; rep = a 10-gram three "
             f"times at equal intervals within 100 tokens; R_norm and R_KL (grey) are the random-column controls.", color=INK2, fontsize=8)
    fig.text(0.01, 0.006, f"Verdict {vp.relative_to(REPO) if vp.is_relative_to(REPO) else vp} (exit {V['exit']}), commit {commit}.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e2.{ext}", dpi=150)
    print("FIG_E2", out / "fig_e2.png")


if __name__ == "__main__":
    main()
