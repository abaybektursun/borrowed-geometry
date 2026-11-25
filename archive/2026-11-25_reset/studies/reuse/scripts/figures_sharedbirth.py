"""SPEC11 SHAREDBIRTH figure from verdict_sharedbirth.json only. PNG and SVG.

    uv run --no-project --with matplotlib --with numpy python studies/reuse/scripts/figures_sharedbirth.py \
        --verdict studies/reuse/results/sharedbirth/verdict_sharedbirth.json --out studies/reuse/results/sharedbirth/figures

Left and middle: per set, at the newer cluster's birth checkpoint, the pole's fall on the newer cluster when the older cluster's
drivers are replaced (I_O) against the fall when another existing cluster's drivers are (I_K), as medians over live cases with
their bootstrap intervals over neurons; SPEC4's two-neuron null at the birth checkpoints (0.012, the 1% exclusion) and the
same-cluster halves' ratio at the birth checkpoints (0.64, SPEC4's nulls.birth_shuffled) as the reference lines; d = I_O - I_K with its interval and the line 0.05.
Right: every read (the older cluster's drivers on J, and each K's drivers on J), its ratio against the overlap of the two
driver sets, with the least-squares line over all reads.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID, OLD, OTHER, REAL = "#222222", "#666666", "#DDDDDD", "#0072B2", "#E69F00", "#B2182B"
NULL_BIRTH, HALVES_BIRTH = 0.012, 0.64  # SPEC4 verdict_birth.json -> reported.nulls.birth.value, reported.nulls.birth_shuffled.value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160, gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, tag, rule in zip(axes[:2], ("primary", "fresh"), ("Y1", "Y1f")):
        r = V["reported"][tag]; d = V["rules"][rule]
        bars = [("older cluster's drivers\nreplaced (I_O)", r["I_O"], OLD), ("another existing cluster's\ndrivers replaced (I_K)", r["I_K"], OTHER)]
        x = np.arange(2)
        ax.bar(x, [b[1]["value"] for b in bars], 0.55, color=[b[2] for b in bars], alpha=0.9)
        ax.errorbar(x, [b[1]["value"] for b in bars], yerr=[[b[1]["value"] - b[1]["lo"] for b in bars], [b[1]["hi"] - b[1]["value"] for b in bars]], fmt="none", ecolor=INK, lw=1)
        ax.axhline(NULL_BIRTH, color=REAL, lw=1, ls="--"); ax.text(1.45, NULL_BIRTH + 0.012, f"two unrelated neurons at the births, {NULL_BIRTH} (SPEC4)", fontsize=7, color=REAL, ha="right")
        ax.axhline(HALVES_BIRTH, color=MUTED, lw=1, ls=":"); ax.text(1.45, HALVES_BIRTH - 0.05, f"one cluster split in two at the births, {HALVES_BIRTH} (SPEC4 nulls.birth_shuffled)", fontsize=7, color=MUTED, ha="right")
        ax.text(0.02, 0.97, f"d = I_O − I_K: {d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] against the line 0.05\n{d['verdict'].split(':')[0]}; I_O > I_K in {r['share_I_O_gt_I_K']['value']:.2f} of cases\nK's own fall {r['K_own_fall']['value']:.2f}; the reverse arm {r['reverse_ratio']['value']:.2f} of it",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
        ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=8); ax.set_ylim(0, 0.80)
        ax.set_ylabel("fall of the pole on the newer cluster at its birth,\nover its own-driver fall (median)", color=INK, fontsize=8)
        ax.set_title(f"{tag} ({r['n_live']} live cases on {r['n_neurons']} neurons):\nnot larger on the older cluster by the 0.05 line (H_old-at-birth refuted)", color=INK, fontsize=8.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=9)
    ax = axes[2]
    xo, yo, xk, yk = [], [], [], []
    for c in V["cases"]:
        if not c["live"]:
            continue
        xo.append(c["s_JO"]); yo.append(c["I_O"])
        for k in c["K"]:
            xk.append(c["s_KJ"][str(k)]); yk.append(c["I_K_each"][str(k)])
    xs = np.array(xo + xk); ys = np.array(yo + yk)
    b1, b0 = np.polyfit(xs, ys, 1); rr = np.corrcoef(xs, ys)[0, 1]
    ax.scatter(xk, yk, s=16, color=OTHER, alpha=0.8, label=f"another existing cluster's drivers on J ({len(xk)} reads)")
    ax.scatter(xo, yo, s=16, color=OLD, alpha=0.8, label=f"the older cluster's drivers on J ({len(xo)} reads)")
    gx = np.linspace(0, max(xs.max(), 0.3), 50); ax.plot(gx, b0 + b1 * gx, color=INK, lw=1, ls="-")
    ax.text(0.02, 0.97, f"one line over all reads: I = {b0:.2f} + {b1:.2f} s (Pearson r {rr:.2f})", transform=ax.transAxes, va="top", fontsize=7.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel("overlap s of the replaced set with D′(J) (shared members over 50)", color=INK, fontsize=8)
    ax.set_ylabel("fall on J over J's own-driver fall, per read", color=INK, fontsize=8)
    ax.set_title("the ratio follows the shared drivers at the birth too\n(exploratory, no rule)", color=INK, fontsize=8.5)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    fig.text(0.5, 0.005, f"SPEC11 (reuse-freeze-11), loads T_7 to T_13 at each case's birth, the 1% exclusion, free scale; source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_sharedbirth.{ext}")
    print("FIGURES_SHAREDBIRTH_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
