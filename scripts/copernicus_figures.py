"""COPERNICUS figures — §10. Every sweep completely visualised.

House rules this file obeys, because they were each paid for:
  * ALL points and ALL component curves — no summary line standing in for a sweep.
  * THE WHOLE BATTERY on every axis (M-D95: a core-only panel reads as a clean positive while
    anti sits above it — here anti sits far above it, and the panel must show that).
  * CI bands and null overlays on every panel.
  * provenance footer: run id · commit sha · input hash · DISCOVERY/CONFIRMATORY tag.
  * PNG + PDF, colourblind-safe palette, log scales where the data spans decades.

    PYTHONPATH=. python3 scripts/copernicus_figures.py --a1 copernicus_a1 --a2 copernicus_a2_score4
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np

BUCKET = "pg-lineage-769063704696"
OUT = pathlib.Path("studies/lineage/paligemma1-pi0/research/figures")
# Okabe-Ito: colourblind-safe, and distinguishable in greyscale print.
CB = {"core": "#0072B2", "anti": "#D55E00", "topenergy": "#009E73", "random": "#999999",
      "topsigma": "#CC79A7", "bottomsigma": "#F0E442", "hadamard": "#D55E00",
      "unrotated": "#0072B2", "lr": "#009E73", "noise": "#CC79A7"}


def s3_json(uri):
    r = subprocess.run(["aws", "s3", "cp", uri, "-", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None


def _footer(fig, d, tag):
    p = (d.get("provenance") or {})
    # A scoring artifact carries no base_sha of its own (it scores another job's run), so name the
    # producer prefix instead of printing "base=None" and calling it provenance.
    src = d.get("base_sha") or d.get("a2_s3") or d.get("bank_s3") or "see artifact"
    fig.text(0.005, 0.005,
             f"run={d.get('object','?')} · sha={str(p.get('commit_sha'))[:12]} "
             f"· source={str(src)[:60]} · utc={d.get('utc')} · {tag}",
             fontsize=5.5, color="#555555", ha="left", va="bottom")


def fig_a1_dose(d, half="C"):
    """The full k dose curve: every adjudicated bank, every k, on ΔNLL, with the matched-random
    band drawn as a band and the saturation flag marked per point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = d[half]["arms"]
    ks = d["k_grid"]
    n_rand = len([n for n in arms if n.startswith("random") and n.endswith(f"/{ks[0]}")])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    for b in ("core", "anti", "topenergy"):
        y = [arms[f"{b}/{k}"]["dnll"] for k in ks if f"{b}/{k}" in arms]
        x = [k for k in ks if f"{b}/{k}" in arms]
        sat = [arms[f"{b}/{k}"]["cap_sat"] for k in x]
        ax.plot(x, y, "-o", color=CB[b], label=b, ms=4.5, lw=1.6)
        xs = [xx for xx, s in zip(x, sat) if s]
        ys = [yy for yy, s in zip(y, sat) if s]
        ax.plot(xs, ys, "x", color="black", ms=9, mew=1.4,
                label="saturation-flagged" if b == "core" and xs else None)
    # the null, as a BAND over its own draws, not a line
    lo = [min(arms[f"random{i}/{k}"]["dnll"] for i in range(n_rand)) for k in ks]
    hi = [max(arms[f"random{i}/{k}"]["dnll"] for i in range(n_rand)) for k in ks]
    ax.fill_between(ks, lo, hi, color=CB["random"], alpha=0.45,
                    label=f"matched-random band ({n_rand} nested draws)")
    for i in range(n_rand):
        ax.plot(ks, [arms[f"random{i}/{k}"]["dnll"] for k in ks], color=CB["random"],
                lw=0.6, alpha=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("k (subspace width)")
    ax.set_ylabel("ΔNLL  (log ppl$_{ablated}$ − log ppl$_{clean}$)")
    ax.set_title(f"CO-A1 dose curve, {half} half — q/k read-path ablation")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25, lw=0.5)

    # the same sweep on the PERPLEXITY scale, which is where the saturation cap is defined —
    # showing exactly why a ppl-scale cap cannot survive banks whose removal costs decades
    clean = d[half]["clean_ppl"]
    for b in ("core", "anti", "topenergy"):
        x = [k for k in ks if f"{b}/{k}" in arms]
        ax2.plot(x, [arms[f"{b}/{k}"]["ppl"] for k in x], "-o", color=CB[b], label=b, ms=4.5, lw=1.6)
    ax2.axhline(10 * clean, color="black", ls="--", lw=1.2,
                label=f"cap_sat = 10× clean ({10 * clean:.0f})")
    ax2.axhline(clean, color="#444444", ls=":", lw=1.0, label=f"clean ({clean:.2f})")
    ax2.set_yscale("log"); ax2.set_xscale("log", base=2)
    ax2.set_xticks(ks); ax2.set_xticklabels(ks)
    ax2.set_xlabel("k (subspace width)"); ax2.set_ylabel("perplexity (log scale)")
    ax2.set_title("the same sweep on the ppl scale, where cap_sat is defined")
    ax2.legend(fontsize=7, frameon=False); ax2.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _footer(fig, d, "CONFIRMATORY (CO-A1 primary)")
    return fig, f"copernicus_a1_dose_{half}"


def fig_a2_ladder(d):
    """§6.2.5's mandatory ladder-shape row: S against final ppl for EVERY arm, admissible or not,
    with hadamard marked and the surviving ladder's prediction interval drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = d["ladder_shape"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key in zip(axes, ("S_net", "S_path")):
        for kind, marker in (("unrotated", "s"), ("hadamard", "D"), ("lr", "o"), ("noise", "^")):
            pts = [r for r in rows if r["kind"] == kind]
            if not pts:
                continue
            ax.scatter([r["ppl"] for r in pts], [r[key] for r in pts],
                       c=[CB.get(kind, "#666666")] * len(pts), marker=marker, s=34,
                       edgecolors=["black" if r["admissible"] else "none" for r in pts],
                       linewidths=0.7, label=kind, zorder=3)
        lad = (d.get("ladders") or {}).get("lr", {})
        if key in lad:
            pi = lad[key]
            ax.errorbar([pi["x0"]], [(pi["pi_lo"] + pi["pi_hi"]) / 2],
                        yerr=[[(pi["pi_hi"] - pi["pi_lo"]) / 2], [(pi["pi_hi"] - pi["pi_lo"]) / 2]],
                        fmt="none", ecolor="black", elinewidth=2.4, capsize=7, zorder=2,
                        label="lr ladder 95% PI at hadamard's ppl")
            xs = np.linspace(min(r["ppl"] for r in rows), max(r["ppl"] for r in rows), 50)
            ax.plot(xs, pi["intercept"] + pi["slope"] * xs, color="black", lw=1.0, ls="--",
                    alpha=0.7, label="lr fit", zorder=1)
        ax.set_xlabel("final perplexity (the degradation dose axis)")
        ax.set_ylabel(f"release signature {key}")
        ax.set_title(f"CO-A2 ladder shape — {key}")
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _footer(fig, d, "CONFIRMATORY (CO-A2 primary)")
    return fig, "copernicus_a2_ladder"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT/name}.png and .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1", default="copernicus_a1")
    ap.add_argument("--a2", default="copernicus_a2_score4")
    ap.add_argument("--wf", default="", help="comma list of panel=prefix, e.g. f5=copernicus_f5d")
    a = ap.parse_args()
    made = []
    d1 = s3_json(f"s3://{BUCKET}/results/{a.a1}/out/copernicus_a1.json")
    if d1:
        for half in ("D", "C"):
            if half in d1:
                fig, name = fig_a1_dose(d1, half)
                save(fig, name)
                made.append(name)
    d2 = s3_json(f"s3://{BUCKET}/results/{a.a2}/out/copernicus_a2_score.json")
    if d2 and d2.get("ladder_shape"):
        fig, name = fig_a2_ladder(d2)
        save(fig, name)
        made.append(name)
    for spec in [x for x in a.wf.split(",") if x.strip()]:
        panel, _, prefix = spec.partition("=")
        panel = panel.strip()
        assert panel in WF_PANELS, f"unknown W-F panel {panel!r}; have {sorted(WF_PANELS)}"
        fname, fn = WF_PANELS[panel]
        d = s3_json(f"s3://{BUCKET}/results/{prefix.strip()}/out/{fname}")
        assert d, f"{panel}: no artifact at results/{prefix.strip()}/out/{fname}"
        save(fn(d), f"copernicus_{panel}")
        made.append(f"copernicus_{panel}")
    reg = OUT / "figures_registry.json"
    reg.write_text(json.dumps({"figures": made, "a1_prefix": a.a1, "a2_prefix": a.a2,
                               "generator": "scripts/copernicus_figures.py"}, indent=2))
    print(f"registry: {reg}")
    assert made, "no figures produced — no artifact carried the fields they need"


# ---------------------------------------------------------------------------
# W-F panels. Same house rules: all points, the null drawn as a band, a footer.
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_f5_drift(d):
    """Every one of the 216 cells, both fine-tunes distinguished, with the shuffled-pairing band
    drawn across the panel — the null the verdict is read against, not a summary of it."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    models = sorted({r["model"] for r in d["rows"]})
    for m, c in zip(models, (CB["core"], CB["anti"])):
        xs = [r["dW_fro"] for r in d["rows"] if r["model"] == m]
        ys = [r["drop"] for r in d["rows"] if r["model"] == m]
        ax.scatter(xs, ys, s=13, alpha=0.75, color=c,
                   label=f"{m} (rho={d['per_model_rho'][m]:+.3f})")
    ax.axhline(0.0, color="#999999", lw=0.8, ls=":")
    ax.set_xlabel(r"$\|\Delta W\|_F$ (per layer x type)")
    ax.set_ylabel("massive-activation overlap drop (base - ft)")
    ax.set_title(f"CO-F5 cells (n={d['n_cells']}, {d['n_models']} fine-tunes)")
    ax.legend(fontsize=7, frameon=False)

    sh, ci = d["shuffle_null"], d["bootstrap"]
    ax2.axhspan(sh["lo"], sh["hi"], color=CB["random"], alpha=0.35,
                label=f"shuffled-pairing null [{sh['lo']:+.3f}, {sh['hi']:+.3f}]")
    ax2.errorbar([0], [d["rho"]], yerr=[[d["rho"] - ci["ci_lo"]], [ci["ci_hi"] - d["rho"]]],
                 fmt="o", color=CB["core"], capsize=5, ms=7,
                 label=f"observed rho={d['rho']:+.4f}")
    for i, m in enumerate(models, start=1):
        ax2.plot([i], [d["per_model_rho"][m]], "s", color=CB["anti"], ms=6,
                 label="per-model rho" if i == 1 else None)
    ax2.axhline(0.0, color="#999999", lw=0.8, ls=":")
    ax2.set_xticks(range(len(models) + 1))
    ax2.set_xticklabels(["pooled"] + [m.replace("pg1-ft-", "") for m in models], fontsize=7)
    ax2.set_ylabel("Spearman rho")
    ax2.set_title(f"CO-F5 verdict: {d['verdict']}")
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / VERDICT-BEARING")
    return fig


def fig_f6_survival(d):
    """Predicted vs actual survival for all 72 cells against the predict-the-mean baseline the
    gate is defined on, plus the per-faculty MAE both models achieve."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    P = d["predictions"]
    facs = sorted({r["faculty"] for r in P})
    for f, c in zip(facs, (CB["core"], CB["anti"], CB["topenergy"])):
        xs = [r["S"] for r in P if r["faculty"] == f]
        ys = [r["forecast"] for r in P if r["faculty"] == f]
        ax.scatter(xs, ys, s=16, alpha=0.8, color=c, label=f)
    lo = min(min(r["S"] for r in P), min(r["forecast"] for r in P))
    hi = max(max(r["S"] for r in P), max(r["forecast"] for r in P))
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.9, color="#999999", label="perfect")
    ax.scatter([r["S"] for r in P], [r["no_model"] for r in P], s=9, marker="x",
               color=CB["random"], label="predict-the-mean")
    ax.set_xlabel("observed survival S"); ax.set_ylabel("leave-one-unit-out prediction")
    ax.set_title(f"CO-F6 ({d['n_units']} units x {len(facs)} faculties)")
    ax.legend(fontsize=7, frameon=False)

    labels, model, mean = [], [], []
    for f, v in d["per_faculty"].items():
        labels.append(f); model.append(v["mae_model"]); mean.append(v["mae_no_model"])
    labels.append("ALL"); model.append(d["delta_mae"]["mae_model"])
    mean.append(d["delta_mae"]["mae_no_model"])
    x = np.arange(len(labels))
    ax2.bar(x - 0.18, model, 0.36, color=CB["core"], label="M-C1 feature model")
    ax2.bar(x + 0.18, mean, 0.36, color=CB["random"], label="predict-the-mean")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylabel("MAE (lower is better)")
    dm = d["delta_mae"]
    ax2.set_title(f"CO-F6 {d['verdict']}: improvement {dm['improvement']:+.4f} "
                  f"[{dm['ci_lo']:+.4f}, {dm['ci_hi']:+.4f}]", fontsize=9)
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / VERDICT-BEARING")
    return fig


def fig_f10_verticality(d):
    """Raw verticality beside enrichment over chance — the panel exists because the two orderings
    are nearly reversed, and a raw-only chart would ship the wrong one."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    items = [(k.split("|")[0], v) for k, v in d["verticality"].items() if "skipped" not in v]
    items.sort(key=lambda kv: -kv[1]["mean_shared_fraction"])
    names = [k.replace("__", "/") for k, _ in items]
    raw = [v["mean_shared_fraction"] for _, v in items]
    ch = [v["chance"]["mean"] for _, v in items]
    en = [v["enrichment_over_chance"] for _, v in items]
    sp = [v["n_spikes_mean_per_layer"] for _, v in items]
    y = np.arange(len(names))
    ax.barh(y, raw, 0.6, color=CB["core"], label="observed")
    ax.barh(y, ch, 0.6, color=CB["random"], label="chance (observed set sizes)")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("cross-layer shared spike-coordinate fraction")
    ax.set_title("CO-F10 raw verticality (q_proj)")
    ax.legend(fontsize=7, frameon=False)

    order = np.argsort(en)
    ax2.barh(np.arange(len(names)), [en[i] for i in order], 0.6, color=CB["topenergy"])
    for j, i in enumerate(order):
        ax2.text(en[i], j, f"  {sp[i]:.1f} spikes/layer", va="center", fontsize=6.5,
                 color="#555555")
    ax2.set_yticks(np.arange(len(names)))
    ax2.set_yticklabels([names[i] for i in order], fontsize=7)
    ax2.set_xlabel("enrichment over chance (x)")
    ax2.set_title("CO-F10 enrichment — ordering nearly reverses")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / CHARTER")
    return fig


def fig_f8_coord(d):
    """The rank-1 leaderboard over ALL coordinates, plus 1967's rank by side — the control is the
    result, so the control is the panel."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    lb = d["rank1_leaderboard"]
    names = [str(r["coord"]) for r in lb]
    vals = [r["n_cells_rank1"] for r in lb]
    cols = [CB["anti"] if r["coord"] == d["subject_coord"] else CB["random"] for r in lb]
    ax.bar(range(len(names)), vals, color=cols)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, fontsize=7)
    ax.set_xlabel("coordinate"); ax.set_ylabel("cells where it is rank-1")
    ax.set_title(f"CO-F8 leaderboard (n_cells={d['summary']['n_cells']}, "
                 f"{d['n_distinct_rank1_coords']} distinct rank-1 coords)", fontsize=9)

    for side, c in (("col", CB["core"]), ("row", CB["anti"])):
        ranks = [r["coord_rank"] for r in d["cells"] if r["side"] == side]
        ax2.hist(ranks, bins=40, alpha=0.6, color=c,
                 label=f"{side} (n={len(ranks)}, rank-1 in "
                       f"{d['summary']['by_side'][side]['n_rank1']})")
    ax2.set_xlabel(f"rank of coordinate {d['subject_coord']} in the cell")
    ax2.set_ylabel("cells"); ax2.set_xscale("log")
    ax2.set_title("CO-F8 subject rank by side")
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / CHARTER")
    return fig


def fig_f7_overshoot(d):
    """Absolute overshoot beside the relative gap, because the arm's whole finding is that the
    second is a ratio of two thousandths of the first's units."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    rr = d["rungs"]
    r = [x["r"] for x in rr]
    ax.plot(r, [x["abs_overshoot_nats_mean"] for x in rr], "-o", color=CB["core"],
            label="mean(decoded - own fine-tune)")
    ax.plot(r, [x["decoded_minus_base_mean"] for x in rr], "-s", color=CB["anti"],
            label="mean(decoded - BASE)  [account A's killer]")
    ax.axhline(0.0, color="#999999", lw=0.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_xlabel("reconstruction rank r")
    ax.set_ylabel("task-loss difference (nats)")
    ax.set_title("CO-F7 absolute overshoot")
    ax.legend(fontsize=7, frameon=False)

    den = d["denominator"]
    ax2.plot(r, [x["relative_gap_worse_than_base_only"] for x in rr], "-o", color=CB["topenergy"],
             label=f"relative gap (n={rr[0]['n_in_relative_gap']} usable denominators)")
    ax2.axhline(0.0, color="#999999", lw=0.8, ls=":")
    ax2.set_xscale("log", base=2); ax2.set_xlabel("reconstruction rank r")
    ax2.set_ylabel("relative gap")
    ax2.set_title(f"denominator: mean {den['mean']:+.5f} nats, "
                  f"{den['n_worse_than_base']}/{den['n']} worse than base, "
                  f"sign stable={den['sign_is_stable']}", fontsize=8)
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / CHARTER")
    return fig


def fig_f4_depth(d):
    """The L0/L9/L17 profile — the dossier's claim is a depth claim, so the panel is the depth."""
    plt = _plt()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    dp = d["depth_profile"]
    Ls = [0, 9, 17]
    keys = [f"L{L}" for L in Ls]
    ax.plot(Ls, [dp["read_bank_leverage_max"][k] for k in keys], "-o", color=CB["core"],
            label="read bank leverage max")
    ax.plot(Ls, [dp["write_bank_leverage_max"][k] for k in keys], "-s", color=CB["anti"],
            label="write bank leverage max")
    ax.plot(Ls, [dp["read_lone_max_component"][k] for k in keys], "-^", color=CB["topenergy"],
            label="lone read direction, max component")
    haar = d["cells"]["L9"]["read"]["bank_leverage"]["haar_expectation"]
    ax.axhline(haar, color=CB["random"], ls="--", lw=1.0, label=f"Haar expectation {haar:.4f}")
    ax.set_xticks(Ls); ax.set_xlabel("layer"); ax.set_ylabel("leverage")
    ax.set_title("CO-F4 L9 dossier — leverage by depth")
    ax.legend(fontsize=7, frameon=False)

    ax2.plot(Ls, [dp["read_write_shared_coords"][k] for k in keys], "-o", color=CB["core"],
             label="read/write top-32 shared")
    ch = d["cells"]["L9"]["read_write_coordinate_agreement"]["chance_shared"]
    ax2.axhline(ch, color=CB["random"], ls="--", lw=1.0, label=f"chance {ch:.2f}")
    ax3 = ax2.twinx()
    ax3.plot(Ls, [dp["core_energy_over_haar"][k] for k in keys], "-s", color=CB["anti"],
             label="core activation energy / Haar")
    ax3.set_yscale("log"); ax3.set_ylabel("energy / Haar (log)", color=CB["anti"])
    ax2.set_xticks(Ls); ax2.set_xlabel("layer"); ax2.set_ylabel("shared coordinates of 32")
    ax2.set_title("CO-F4 read/write convergence and core energy")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    ax3.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _footer(fig, d, "W-F / CHARTER")
    return fig


WF_PANELS = {"f5": ("copernicus_f5.json", fig_f5_drift),
             "f6": ("copernicus_f6.json", fig_f6_survival),
             "f10": ("copernicus_f10.json", fig_f10_verticality),
             "f8": ("copernicus_f8.json", fig_f8_coord),
             "f7": ("copernicus_f7.json", fig_f7_overshoot),
             "f4": ("copernicus_f4.json", fig_f4_depth)}


if __name__ == "__main__":
    main()
