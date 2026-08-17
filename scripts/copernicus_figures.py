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
    reg = OUT / "figures_registry.json"
    reg.write_text(json.dumps({"figures": made, "a1_prefix": a.a1, "a2_prefix": a.a2,
                               "generator": "scripts/copernicus_figures.py"}, indent=2))
    print(f"registry: {reg}")
    assert made, "no figures produced — no artifact carried the fields they need"


if __name__ == "__main__":
    main()
