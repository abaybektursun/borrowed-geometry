"""REALIZEDNULL figures (SPEC §9.2 N6, §10.3): F1–F5 from verdict.json only, PNG for review and PDF for the note.

    python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/pg1_full_a1/verdict.json

Each figure shows one claim. The title is the claim from verdict.json, the number and its interval are on the
panel, the null is drawn on the panel, the caption gives the raw costs, and the footer gives the run, the job
and analysis commits and the thresholds.json sha256. Nothing is computed here beyond placing points: every
number comes from verdict.json (scripts/realizednull_analyze.py --phase unblind). A figure whose required
elements are missing from verdict.json raises before anything is drawn. Regenerate all five after any
correction (§10.3).

    --titles <run-dir>/closeout_2026-11-02.json   (scripts/realizednull_closeout.py → figures)
replaces a figure's title with that file's "claim", appends its "caption_add" to the caption and names its
"code_tag" in the footer. The numbers on the panels still come from verdict.json alone.

Session 2 (SPEC §3.8, §9.6 step 7): a q14 verdict forms no θ_R and has no counted RT draw, so its F1 and F4 blocks
carry no claim and raise. `--only F2 F3 F5` checks and draws the named figures alone, and `--prefix q14_` writes
them as q14_F2.png etc. beside session 1's files. F5 draws G14-PRE (ppl(none) against GB-3's, and each banked
arm's relative ppl distance against the 1e-3 tolerance) when verdict.json → preflight carries it.

    python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/q14_full_a1/verdict.json \
        --out studies/realizednull/figures --only F2 F3 F5 --prefix q14_
"""
import argparse
import json
import math
import pathlib
import textwrap

import numpy as np

REQUIRED = ("label", "claim", "number", "interval", "null", "caption")
FIGURES = ("F1", "F2", "F3", "F4", "F5")
# Okabe–Ito, one colour per object in every figure; grey is the null.
PALETTE = {"band": "#000000", "em": "#D55E00", "spec": "#CC79A7", "rt": "#0072B2", "rtall": "#56B4E9",
           "emt": "#009E73", "haar": "#999999", "rthalf": "#E69F00", "rt2x": "#F0E442"}
NAME = {"em": "EM", "spec": "spec", "rt": "RT", "rtall": "RT_all", "emt": "EM_T", "haar": "Haar",
        "rthalf": "RT_half", "rt2x": "RT2x", "band": "band"}


def check(v, only=FIGURES):
    """Raise unless every element the figures in `only` need is in verdict.json: the footer's provenance and, per
    figure, the label, the claim (title), a finite number with a finite interval, the null and the caption."""
    p = v["provenance"]
    for k in ("run_dir", "run", "job_commit", "thresholds_sha256"):
        if not p.get(k):
            raise ValueError(f"verdict.json provenance.{k} is missing: the footer cannot be drawn")
    if not p["analysis"].get("commit_sha"):
        raise ValueError("verdict.json provenance.analysis.commit_sha is missing: the footer cannot be drawn")
    for f in only:
        b = v["figures"].get(f)
        if b is None:
            raise ValueError(f"{f} is missing from verdict.json → figures")
        missing = [k for k in REQUIRED if b.get(k) is None]
        if missing:
            raise ValueError(f"{f}: required elements missing from verdict.json: {missing}")
        iv = b["interval"]
        if not (math.isfinite(b["number"]) and len(iv) == 2 and all(math.isfinite(x) for x in iv)
                and iv[0] <= iv[1]):
            raise ValueError(f"{f}: number {b['number']} or interval {iv} is not a finite ordered pair")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _finish(plt, fig, v, key, out, prefix=""):
    b, p = v["figures"][key], v["provenance"]
    t = v.get("titles", {})
    claim = t.get(key, {}).get("claim", b["claim"])
    caption = " ".join(x for x in (b["caption"], t.get(key, {}).get("caption_add")) if x)
    status = ""
    if v["label"].startswith("RUN-DOES-NOT-COUNT"):         # S5d critic, 2026-11-03: a run that does not count says so
        if v["label"] not in claim:
            claim += f"; label {v['label']}"
        claim += " (the run does not count)"
        status = " (the run does not count)"
        caption = (f"Registered label {v['label']}: the run does not count; the tree stopped at the run gates, so "
                   "every number in this figure is reported only and enters no label. ") + caption
        if key == "F3":
            fam = v["families"]
            caption += " Counted draws in the fit: " + ", ".join(
                f"{NAME[f]} {len(fam[f]['F']['used'])}" for f in ("rt", "rthalf", "rt2x")) + "."
    fig.suptitle(textwrap.fill(claim, 115), fontsize=9.5, x=0.01, y=0.985, ha="left", va="top")
    fig.text(0.01, 0.135, textwrap.fill(caption, 185), fontsize=6.4, ha="left", va="top")
    dirty = " (dirty tree)" if p["analysis"]["dirty"] else ""
    tag = f" · code tag {t['code_tag']}" if t.get("code_tag") else ""
    footer = (f"{key} · {b['label']}{status} · run {p['run_dir']} ({p['run']}) · job commit {p['job_commit'][:12]}{tag} · "
              f"analysis commit {p['analysis']['commit_sha'][:12]}{dirty} · thresholds.json sha256 "
              f"{p['thresholds_sha256']}")
    fig.text(0.01, 0.008, textwrap.fill(footer, 200), fontsize=6, color="#555555", ha="left", va="bottom")
    fig.subplots_adjust(top=0.86, bottom=0.25, left=0.08, right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{prefix}{key}.{ext}", dpi=150)
    plt.close(fig)


def _number(ax, b, name, fmt=".3f", y=0.98):
    lo, hi = b["interval"]
    ax.text(0.99, y, f"{name} = {b['number']:{fmt}}  [{lo:{fmt}}, {hi:{fmt}}]", transform=ax.transAxes,
            ha="right", va="top" if y > 0.5 else "bottom", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#888888", "lw": 0.5})


def fig1(plt, v, out, prefix=""):
    """Per-draw r_d on F for EM, spec, RT, RT_all, EM_T and Haar against the band (zero-ablation)."""
    b, fam, d = v["figures"]["F1"], v["families"], v["numbers"]["delta"]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.axhspan(1 / d, d, color="#DDDDDD", label="[1/δ, δ]")
    ax.axhline(1.0, color=PALETTE["band"], lw=1.0, label="band (ratio 1)")
    order = ("em", "spec", "rt", "rtall", "emt", "haar")
    not_drawn = 0
    for x, f in enumerate(order):
        F, col = fam[f]["F"], PALETTE[f]
        n = len(F["r"])
        for i, (r, ci) in enumerate(zip(F["r"], F["r_ci"])):
            if r is None or r <= 0:
                not_drawn += r is not None
                continue
            xi = x - 0.3 + 0.6 * (i + 0.5) / n
            counted = i in F["used"]
            if ci is not None and ci[0] > 0:
                ax.plot([xi, xi], ci, color=col, lw=0.6, alpha=0.7)
            ax.plot(xi, r, "o", ms=3.5, mfc=col if counted else "white", mec=col, mew=0.8)
            if F["pivot"][i]:
                ax.plot(xi, r, "x", color="black", ms=5)
            if i in F["bracket_flagged"]:
                ax.plot(xi, r, "o", ms=9, mfc="none", mec="black", mew=0.8)
        iv = F["interval"]
        if iv is not None and iv["theta"] is not None:
            ax.plot([x + 0.38] * 2, [iv["lo"], iv["hi"]], color=col, lw=4, solid_capstyle="butt")
            ax.plot(x + 0.38, iv["theta"], "D", color=col, mec="black", ms=6)
    pi = b["null"]["rt_PI_ratio"]
    if pi is not None:
        x = order.index("rt")
        for y in pi:
            ax.plot([x - 0.4, x + 0.45], [y, y], ls="--", color=PALETTE["rt"], lw=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{NAME[f]}\n{len(fam[f]['F']['used'])}/{len(fam[f]['F']['arms'])} counted" for f in order])
    ax.set_ylabel("r_d = c(draw) / c(band) on F (log scale)")
    if not_drawn:
        ax.text(0.01, 0.02, f"{not_drawn} draws with r_d ≤ 0 are not drawn on the log axis", transform=ax.transAxes,
                fontsize=7)
    ax.plot([], [], ls="--", color=PALETTE["rt"], label="RT 95% prediction interval, one draw")
    ax.plot([], [], "D", color="#777777", mec="black", label="θ and decision interval")
    ax.plot([], [], "o", mfc="white", mec="#777777", label="draw does not count")
    _number(ax, b, "θ_R")
    ax.legend(loc="lower left", fontsize=7, frameon=False, bbox_to_anchor=(0.0, 0.06))
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    _finish(plt, fig, v, "F1", out, prefix)


def fig2(plt, v, out, prefix=""):
    """Zero vs mean: EM and RT draws against the band under each operation, the text-only rows, Haar as floor."""
    b, fam, arms = v["figures"]["F2"], v["families"], v["arms"]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    groups = (("em", ("em", "em_zt", "em_mean")), ("rt", ("rt", "rt_zt", "rt_mean")), ("haar", ("haar", None, "haar_mean")))
    marks = ("o", "s", "^")
    for g, (base, fams) in enumerate(groups):
        for k, f in enumerate(fams):
            x = g + (k - 1) * 0.27
            band_arm = ("band", "band_zt", "band_mean")[k]
            if f is None:
                continue
            ax.plot([x - 0.11, x + 0.11], [arms[band_arm]["F"]["c"]] * 2, color=PALETTE["band"], lw=2)
            F = fam[f]["F"]
            for i, c in enumerate(F["c"]):
                if c is None:
                    continue
                xi = x - 0.09 + 0.18 * (i + 0.5) / len(F["c"])
                ax.plot(xi, c, marks[k], ms=3.5, color=PALETTE[base], mfc=PALETTE[base] if i in F["used"] else "white")
    if v["gates"]["G-MDENOM"]["fires"]:
        y = arms["band_mean"]["F"]["c"] + b["null"]["eps_M"]
        ax.axhline(y, ls="--", color="#555555", lw=1, label="band_mean + ε_M")
        _number(ax, b, "Δ_M", ".4f")
    else:
        _number(ax, b, "θ_M")
    for k, lab in enumerate(("zero-ablation", "zero, text positions only", "mean-ablation")):
        ax.plot([], [], marks[k], color="#444444", label=lab)
    ax.plot([], [], color=PALETTE["band"], lw=2, label="band, same operation")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["EM draws", "RT draws", "Haar draws (null)"])
    ax.set_ylabel("c on F (nats/token)")
    ax.legend(loc="upper center", fontsize=7, frameon=False, ncol=3)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    _finish(plt, fig, v, "F2", out, prefix)


def fig3(plt, v, out, prefix=""):
    """Dose: ln c vs ln N (summed over layers) for RT_half, RT, RT2x, with the band, EM, EM_T and Haar placed."""
    b = v["figures"]["F3"]
    dose = v["exploratory"]["F"]["dose"]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for p in dose["points"]:
        if p["c"] > 0:
            col = PALETTE[p["family"]]
            ax.plot(math.log(p["N"]), math.log(p["c"]), "o", ms=4.5, color=col, mfc=col if p["in_fit"] else "white",
                    mec="black" if p["family"] == "rt2x" else col, mew=0.6)
    for p in dose["placed"]:
        if p["c"] > 0:
            m = "*" if p["family"] == "band" else "s"
            ax.plot(math.log(p["N"]), math.log(p["c"]), m, ms=12 if m == "*" else 4, color=PALETTE[p["family"]],
                    mfc=PALETTE[p["family"]] if p["family"] != "haar" else "white")
    xs = np.array([math.log(p["N"]) for p in dose["points"] + dose["placed"] if p["c"] > 0])
    line = np.linspace(xs.min(), xs.max(), 50)
    ax.plot(line, dose["a"] + dose["b"] * line, color=PALETTE["rt"], lw=1.2, label="fit over the RT family")
    ybar = float(np.mean([math.log(p["c"]) for p in dose["points"] if p["in_fit"]]))
    ax.plot(line, np.full_like(line, ybar), ls=":", color="#777777", lw=1, label="null: slope 0")
    for f in ("rthalf", "rt", "rt2x", "em", "emt", "haar", "band"):
        ax.plot([], [], {"band": "*", "em": "s", "emt": "s", "haar": "s"}.get(f, "o"), color=PALETTE[f],
                mfc="white" if f == "haar" else PALETTE[f], label=NAME[f] + (" (null)" if f == "haar" else ""))
    ax.set_xlabel("ln N (realized query perturbation, summed over layers, on C)")
    ax.set_ylabel("ln c on F (nats/token)")
    _number(ax, b, "b", ".2f")
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    _finish(plt, fig, v, "F3", out, prefix)


def fig4(plt, v, out, prefix=""):
    """The realized-perturbation match: summed N on C and on D, and per-layer N, band vs RT and EM_T draws."""
    b, Nb, fam = v["figures"]["F4"], v["N"]["bases"], v["families"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 6.4), gridspec_kw={"width_ratios": [1, 1.6]})
    tol = b["null"]["tolerance"]
    ax.axhspan(1 - tol["G-GEN"], 1 + tol["G-GEN"], color="#EEEEEE", label="±5% (G-GEN, D)")
    ax.axhspan(1 - tol["G-MATCH"], 1 + tol["G-MATCH"], color="#CCCCCC", label="±1% (G-MATCH, C)")
    used = {f: [a for i, a in enumerate(fam[f]["F"]["arms"]) if i in fam[f]["F"]["used"]] for f in ("rt", "emt")}
    for f, x0 in (("rt", 0.0), ("emt", 2.0)):
        for k, split in enumerate(("C_sum", "D_sum")):
            ys = [Nb[a][split] / Nb["band"][split] for a in used[f]]
            xs = x0 + k * 0.8 + np.linspace(-0.25, 0.25, max(len(ys), 1))[:len(ys)]
            ax.plot(xs, ys, "o", ms=3, color=PALETTE[f])
    ax.set_xticks([0, 0.8, 2.0, 2.8])
    ax.set_xticklabels(["RT C", "RT D", "EM_T C\n(null)", "EM_T D\n(null)"], fontsize=8)
    ax.set_ylabel("summed N(draw) / N(band)")
    ax.legend(loc="center left", fontsize=7, frameon=False)
    _number(ax, b, "median", ".4f", y=0.02)
    L = np.arange(len(Nb["band"]["C_layers"]))
    for h in v["N"]["heavy_layers"]:
        ax2.axvspan(h - 0.5, h + 0.5, color="#F2F2F2", lw=0)
    for f in ("rt", "emt"):
        M = np.array([Nb[a]["C_layers"] for a in used[f]])
        if M.size:
            ax2.fill_between(L, M.min(axis=0), M.max(axis=0), color=PALETTE[f], alpha=0.35,
                             label=f"{NAME[f]} draws, min–max")
    ax2.plot(L, Nb["band"]["C_layers"], "-o", ms=3, color=PALETTE["band"], label="band")
    ax2.set_yscale("log")
    ax2.set_xlabel("layer (shaded: heavy, ≥ 1% of N*)")
    ax2.set_ylabel("N_L on C (squared query units)")
    ax2.legend(loc="lower right", fontsize=7, frameon=False)
    for a in (ax, ax2):
        a.grid(alpha=0.25, lw=0.5)
    _finish(plt, fig, v, "F4", out, prefix)


def fig5(plt, v, out, prefix=""):
    """Preflight: native and forced-mask ppl(none) on windows 0–97 against GB-1's 22.0297 and [18, 28]."""
    b, pf = v["figures"]["F5"], v["preflight"]
    if "G14-PRE" in pf:
        return fig5_q14(plt, v, out, prefix)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    lo, hi = pf["frozen_band"]
    ax.axhspan(lo, hi, color="#EEEEEE", label=f"GB-1 frozen band [{lo:g}, {hi:g}]")
    ax.axhspan(*b["interval"], color="#BBBBBB", label="G-PRE1: rel 2e-3 of GB-1")
    ax.axhline(pf["gb1_ppl_none"], color="#555555", lw=1, ls="--", label=f"GB-1 ppl(none) {pf['gb1_ppl_none']:.4f}")
    names = [a for a in ("none", "none_causal", "none_bidir", "none_prefixlm") if a in pf["ppl_w0_97"]]
    vals = [pf["ppl_w0_97"][a] for a in names]
    ax.plot(range(len(names)), vals, "o", ms=8, color=PALETTE["rt"])
    for x, (a, y) in enumerate(zip(names, vals)):
        ax.text(x + 0.08, y, f"{y:.4f}", fontsize=8, va="center")
    labels = {"none": f"native ({pf['native_mode']})", "none_causal": "forced causal", "none_bidir": "forced bidir",
              "none_prefixlm": "forced prefixlm"}
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([labels[a] for a in names])
    ax.set_xlim(-0.5, len(names) - 0.3)
    ax.set_ylim(min(vals + [lo]) - 1, max(vals + [hi]) + 1)
    ax.set_ylabel("ppl(none), windows 0–97")
    _number(ax, b, "ppl", ".4f")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    _finish(plt, fig, v, "F5", out, prefix)


def fig5_q14(plt, v, out, prefix=""):
    """Session 2 preflight (§6.1 G14-PRE): ppl(none) on windows 0–97 against GB-3's with the tolerance band, and
    each banked arm's |ppl − GB-3's| / GB-3's against the tolerance."""
    b, g = v["figures"]["F5"], v["preflight"]["G14-PRE"]["value"]
    tol, gb3 = g["ppl_rel_tol"], b["null"]["gb3_ppl_none"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 6.4), gridspec_kw={"width_ratios": [1, 2.2]})
    ax.axhspan(*b["interval"], color="#BBBBBB", label=f"GB-3 ppl(none) ± rel {tol:g}")
    ax.axhline(gb3, color="#555555", lw=1, ls="--", label=f"GB-3 ppl(none) {gb3:.4f}")
    ax.plot(0, b["number"], "o", ms=8, color=PALETTE["rt"])
    ax.text(0.08, b["number"], f"{b['number']:.4f}", fontsize=8, va="center")
    ax.set_xticks([0])
    ax.set_xticklabels([f"native ({v['preflight']['native_mode']})"])
    ax.set_xlim(-0.5, 0.7)
    ax.set_ylabel("ppl(none), windows 0–97")
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    _number(ax, b, "ppl", ".4f", y=0.02)
    rel = b["null"]["rel_by_arm"]
    names = list(rel)
    ax2.axhline(tol, color="#555555", lw=1, ls="--", label=f"tolerance rel {tol:g}")
    ax2.plot(range(len(names)), [rel[a] for a in names], "o", ms=6, color=PALETTE["rt"])
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax2.set_ylabel("|ppl − GB-3's| / GB-3's, windows 0–97")
    ax2.legend(loc="lower right", fontsize=7, frameon=False)
    for a in (ax, ax2):
        a.grid(alpha=0.25, lw=0.5, axis="y")
    _finish(plt, fig, v, "F5", out, prefix)


def render(verdict_path, out=None, titles=None, only=FIGURES, prefix=""):
    verdict_path = pathlib.Path(verdict_path)
    v = json.loads(verdict_path.read_text())
    only = tuple(only)
    if not only or set(only) - set(FIGURES):
        raise ValueError(f"--only must name figures among {FIGURES}, got {only}")
    check(v, only)
    if titles:
        v["titles"] = json.loads(pathlib.Path(titles).read_text())["figures"]
    out = pathlib.Path(out) if out else verdict_path.parent / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    draws = dict(zip(FIGURES, (fig1, fig2, fig3, fig4, fig5)))
    for key in only:
        draws[key](plt, v, out, prefix)
    return sorted(str(out / f"{prefix}{key}.{ext}") for key in only for ext in ("png", "pdf"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="REALIZEDNULL figures F1–F5 from verdict.json (SPEC §10.3)")
    ap.add_argument("--verdict", required=True, help="verdict.json written by realizednull_analyze.py --phase unblind")
    ap.add_argument("--out", help="output folder (default: figures/ beside verdict.json)")
    ap.add_argument("--titles", help="closeout JSON whose 'figures' block retitles F1-F5 (realizednull_closeout.py)")
    ap.add_argument("--only", nargs="+", default=list(FIGURES), help="figures to check and draw (default: F1-F5)")
    ap.add_argument("--prefix", default="", help="prefix for the output file names, e.g. q14_")
    a = ap.parse_args(argv)
    for p in render(a.verdict, a.out, a.titles, a.only, a.prefix):
        print(p)


if __name__ == "__main__":
    main()
