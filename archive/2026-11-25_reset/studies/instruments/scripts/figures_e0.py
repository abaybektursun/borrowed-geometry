"""INSTRUMENTS E0 figure (studies/instruments/SPEC_instruments.md §16, fig_e0), drawn from the verdict JSON only.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e0.py
        [--verdict studies/instruments/results/e0/verdict_e0.json] [--manifest studies/instruments/results/e0/manifest.json]
        [--out studies/instruments/results/e0/figures]

Panel a: share of sets labelled coherent by layer band (mean pole share, bootstrap interval over poles), the same-token and mixed controls (share
labelled coherent, bootstrap over sets) with gate coh's lines (0.85 coherent; 0.15 coherent = 0.85 mixed), Result 19's 0.155 (O* jobs with both
halves coherent) and SPEC3 Stage 1's single-set share as reference lines. Panel b: R0's difference with its interval, the 0.15 line and 0.
A verdict read from fabricated answers is stamped DRY RUN in the title.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
E0 = REPO / "studies/instruments/results/e0"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COLOR = {"low": "#2a78d6", "deep": "#eb6834", "same_token": "#8a8984", "mixed": "#8a8984"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(E0 / "verdict_e0.json"))
    ap.add_argument("--manifest", default=str(E0 / "manifest.json"))
    ap.add_argument("--out", default=str(E0 / "figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V, M = json.loads(vp.read_text()), json.loads(pathlib.Path(a.manifest).read_text())
    dry = "dryrun-fabricated" in V["inputs"]["response_models"]
    g, R0, sh = V["gate_coh"], V["R0"], V["shares"]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(vp)], capture_output=True, text=True, check=True).stdout.strip()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [2.4, 1]})
    for x in (ax, bx):
        x.spines[["top", "right"]].set_visible(False)
        x.tick_params(colors=INK2)
        x.yaxis.grid(True, color=GRID, lw=0.6)
        x.set_axisbelow(True)

    # ------------------------------------------------------------------ panel a
    bars = []
    for b, name in (("low", "layers 0 to 3"), ("deep", "layers 4 to 31")):
        s = sh["band"][b]
        y, ci = (R0[b]["share"], R0[b]["ci"]) if "value" in R0 else (s["pole_mean_share"], None)
        bars.append((f"{name}\n{s['n_sets']} sets, {s['n_poles']} poles", y, ci, COLOR[b], None))
    for kind, name in (("same_token", "same-token\ncontrol (30)"), ("mixed", "mixed\ncontrol (30)")):
        bars.append((name, g[kind]["coherent_share"], g[kind]["coherent_ci"], COLOR[kind], 0.85 if kind == "same_token" else 0.15))
    for i, (lab, y, ci, col, gate) in enumerate(bars):
        ax.bar(i, y, width=0.6, color=col, edgecolor="white", lw=2, hatch="//" if i >= 2 else None)
        if ci:
            ax.errorbar(i, y, yerr=[[y - ci[0]], [ci[1] - y]], color=INK, lw=1.4, capsize=5)
        ax.text(i, (ci[1] if ci else y) + 0.02, f"{y:.3f}", ha="center", va="bottom", color=INK, fontsize=9)
        if gate is not None:
            ax.hlines(gate, i - 0.38, i + 0.38, color=INK, lw=1.2, ls=(0, (2, 1.5)), label="gate coh line" if i == 2 else None)
    r19 = V["references"]["result19_O_star_both_halves"]
    single = V["references"]["spec3_single_set_shares"]["all_real_sets"]["share"]
    ax.hlines(r19, -0.4, 1.4, color=INK, lw=1.2, ls="--", label=f"Result 19: O* jobs with both halves coherent, {r19}")
    ax.hlines(single, -0.4, 1.4, color=INK2, lw=1.0, ls=":", label=f"SPEC3 Stage 1: single sets (halves and J) coherent, {single:.3f}")
    ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=INK2)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=9, color=INK)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("share of sets labelled coherent", color=INK)
    ax.set_title("a. reader's coherent share by layer band, with the controls", loc="left", fontsize=10, color=INK)

    # ------------------------------------------------------------------ panel b
    bx.axhline(0, color=INK2, lw=0.8)
    bx.axhline(R0.get("line", 0.15), color=INK, lw=1.2, ls="--")
    bx.text(0.55, 0.15, "R0 line 0.15", va="bottom", fontsize=8, color=INK2)
    if "value" in R0:
        bx.errorbar(0, R0["value"], yerr=[[R0["value"] - R0["lo"]], [R0["hi"] - R0["value"]]], fmt="o", ms=8, color=INK, capsize=6, lw=1.6)
        bx.text(0.08, R0["value"], f"{R0['value']:.3f}\n[{R0['lo']:.3f}, {R0['hi']:.3f}]\n{R0['reading']}", va="center", fontsize=9, color=INK)
        top = max(0.5, R0["hi"] + 0.1)
        bot = min(-0.1, R0["lo"] - 0.1)
    else:
        bx.text(0, 0.3, "R0 cancelled:\ngate coh failed", ha="center", fontsize=10, color=INK)
        top, bot = 0.5, -0.1
    bx.set_xlim(-0.5, 1.2)
    bx.set_ylim(bot, top)
    bx.set_xticks([0], ["low minus deep"], color=INK)
    bx.set_ylabel("difference in mean pole share", color=INK)
    bx.set_title("b. rule R0, bootstrap over poles", loc="left", fontsize=10, color=INK)

    # ------------------------------------------------------------------ title, caption, footer
    if "value" in R0:
        head = f"Low-layer jobs read coherent at {R0['low']['share']:.2f}, deep jobs at {R0['deep']['share']:.2f}: R0 {R0['reading']}"
    else:
        head = "Gate coh failed: the reader's labels are not used and R0 is cancelled"
    fig.suptitle(("DRY RUN, fabricated answers. " if dry else "") + head, x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    n_items = V["inputs"]["n_items"]
    cap = (f"Items: {sh['all']['n_sets']} clusterer sets (at least 6 contexts, sample 0, at most 12 passages each) on {sh['all']['n_poles']} poles of "
           f"Olmo-3-1025-7B at T_15; window {M['window']['before']} tokens before the marked token, {M['window']['after']} after; reader "
           f"{M['settings']['model']}, effort {M['settings']['effort']}; {n_items} requests with 30 same-token and 30 mixed controls blind in the batch; "
           f"{V['inputs']['n_declined']} declined (not coherent). Gate coh: same-token {g['same_token']['labelled_as_constructed']}/30 coherent, mixed "
           f"{g['mixed']['labelled_as_constructed']}/30 mixed -> {'pass' if g['pass'] else 'FAIL'}.")
    foot = (f"verdict: {vp.relative_to(REPO) if vp.is_relative_to(REPO) else vp} (sha256 {hashlib.sha256(vp.read_bytes()).hexdigest()[:12]}); "
            f"commit {commit}{' (verdict not committed)' if dirty else ''}")
    fig.text(0.01, 0.105, textwrap.fill(cap, 175), fontsize=8, color=INK2, va="top")
    fig.text(0.01, 0.015, foot, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e0.{ext}", dpi=160 if ext == "png" else None)
    print("FIG_E0", out / "fig_e0.png", out / "fig_e0.svg")


if __name__ == "__main__":
    main()
