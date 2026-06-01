"""E2b figure suite — WEIGHT-FREE (pi-trajectory spec §E2b output). Renders from e2_geometry.json alone
(no models, no GPU) so it runs anywhere incl. locally. Every panel backs a number + its null + a
GEOMETRY-ONLY tag + a provenance footer. Mirrors the W12 weight-free-figures discipline.

  python -c "from infra.pg.e2_figures import render; render('e2_geometry.json','figs/', '<sha>')"
"""
from __future__ import annotations

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GEOM = "GEOMETRY-ONLY — computation untested (Tier-2 function arm gates promotion)"


def render(geometry_json, out_dir, provenance="(provenance: e2_geometry.json)"):
    import json
    import pathlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    d = json.loads(pathlib.Path(geometry_json).read_text())
    summ, per_tensor = d["summary"], d["per_tensor"]
    agg = summ["aggregation"]
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r_grid = sorted((int(r) for r in agg), key=int)
    foot = lambda fig: fig.text(0.005, 0.005, f"{provenance} | {GEOM}", fontsize=6, alpha=0.6)

    # fig1 — the PRIMARY: pooled ρ_L vs r (+ Haar-p95 null) and pooled signed a vs r (+ N1 a-band, G-power).
    fig, (axL, axA) = plt.subplots(1, 2, figsize=(11, 4))
    rs = [int(r) for r in r_grid]
    rhoL = [agg[str(r)]["pooled_energy_weighted_rho_L"] for r in rs]
    p95 = [agg[str(r)]["pooled_haar_L_p95"] for r in rs]
    axL.plot(rs, rhoL, "o-", label="pooled ρ_L (energy-wt)", color="C0")
    axL.plot(rs, p95, "s--", label="Haar-p95 null", color="grey")
    axL.set_xlabel("r (ΔW₁ top-r)"); axL.set_ylabel("ρ_L"); axL.set_title("Reuse: ρ_L vs architecture-intrinsic null")
    axL.legend(fontsize=8); axL.set_xticks(rs)
    aP = [agg[str(r)]["pooled_energy_weighted_a"] for r in rs]
    gp = summ.get("e1_gpower_halfwidth", {})
    axA.axhline(0, color="k", lw=0.5)
    axA.plot(rs, aP, "o-", color="C3", label="pooled signed a")
    for r in rs:
        hw = gp.get(str(r), gp.get(r, 0))
        axA.errorbar(r, 0, yerr=hw, color="grey", alpha=0.4, capsize=4)
        if hw > 0.5:
            axA.annotate("ρ_L-only\n(a blunt)", (r, 0), fontsize=6, ha="center", va="bottom", color="darkred")
    axA.set_ylim(-1.05, 1.05); axA.set_xlabel("r"); axA.set_ylabel("signed a")
    axA.set_title("Sign: extend (a>0) / undo (a<0) vs frozen G-power band"); axA.legend(fontsize=8); axA.set_xticks(rs)
    foot(fig); fig.tight_layout(); fig.savefig(out / "fig1_reuse_primary.png", dpi=140); plt.close(fig)

    # fig2 — per-type ρ_L at the headline r (bootstrap CI), which projection types reuse.
    r_head = rs[len(rs) // 2]
    bt = agg[str(r_head)]["by_type_rho_L"]
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = range(len(PROJ))
    pts = [bt[t]["point"] if bt.get(t) else float("nan") for t in PROJ]
    los = [bt[t]["point"] - bt[t]["lo"] if bt.get(t) else 0 for t in PROJ]
    his = [bt[t]["hi"] - bt[t]["point"] if bt.get(t) else 0 for t in PROJ]
    ax.bar(xs, pts, yerr=[los, his], capsize=4, color="C0", alpha=0.8)
    ax.set_xticks(list(xs)); ax.set_xticklabels(PROJ, rotation=30, ha="right")
    ax.set_ylabel(f"ρ_L (r={r_head})"); ax.set_title(f"Per-type reuse at r={r_head} (bootstrap 95% CI)")
    foot(fig); fig.tight_layout(); fig.savefig(out / "fig2_by_type.png", dpi=140); plt.close(fig)

    # fig3 — per-layer × type ρ_L heatmap at the headline r (depth structure; e.g. last-layer concentration).
    layers = sorted({rec["layer"] for rec in per_tensor})
    M = np.full((len(PROJ), len(layers)), np.nan)
    for rec in per_tensor:
        M[PROJ.index(rec["type"]), layers.index(rec["layer"])] = rec["reuse"][str(r_head)]["rho_L"]
    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(PROJ))); ax.set_yticklabels(PROJ)
    ax.set_xticks(range(len(layers))); ax.set_xticklabels(layers, fontsize=7)
    ax.set_xlabel("decoder layer"); ax.set_title(f"ρ_L by (type, layer) at r={r_head}")
    fig.colorbar(im, ax=ax, label="ρ_L"); foot(fig); fig.tight_layout()
    fig.savefig(out / "fig3_depth_heatmap.png", dpi=140); plt.close(fig)

    # fig4 — FORM arm: E_gain / C_route / f_perp per hop (FT#1 in W0 basis vs FT#2 in W1 basis), pooled mean.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ("E_gain", "C_route", "f_perp")):
        ft1 = [rec["form_ft1"][metric] for rec in per_tensor if rec["form_ft1"].get(metric) is not None]
        ft2 = [rec["form_ft2"][metric] for rec in per_tensor if rec["form_ft2"].get(metric) is not None]
        ax.bar([0, 1], [np.mean(ft1), np.mean(ft2)], color=["C0", "C1"], alpha=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["FT#1\n(PG1−G1)", "FT#2\n(π0−PG1)"])
        ax.set_title(metric);
        if metric != "f_perp":
            ax.axhline(1.0, color="grey", ls="--", lw=0.8, label="null=1"); ax.legend(fontsize=7)
    fig.suptitle("Form (§3.1): gain-enrichment / routing-concentration / out-of-span, per hop (own W_b basis)")
    foot(fig); fig.tight_layout(); fig.savefig(out / "fig4_form_per_hop.png", dpi=140); plt.close(fig)

    # fig5 — decision summary: per-tensor bin distribution per r + the headline + Tier-1 verdict.
    fig, ax = plt.subplots(figsize=(9, 4))
    bins_order = ["build_disjoint", "partial_reuse", "extend", "overwrite_undo"]
    cols = {"build_disjoint": "grey", "partial_reuse": "C0", "extend": "C2", "overwrite_undo": "C3"}
    bottom = np.zeros(len(rs))
    for b in bins_order:
        vals = [agg[str(r)]["per_tensor_bin_counts"].get(b, 0) for r in rs]
        ax.bar([str(r) for r in rs], vals, bottom=bottom, label=b, color=cols[b], alpha=0.85)
        bottom += np.array(vals)
    ax.set_xlabel("r"); ax.set_ylabel("# tensors"); ax.legend(fontsize=8, loc="upper right")
    head = summ["headline_bin_per_r"]
    ax.set_title("Per-tensor bins (diagnostic) — HEADLINE (energy-wt pooled): "
                 + ", ".join(f"r{r}:{head[str(r)]}" for r in rs))
    foot(fig); fig.text(0.005, 0.96, summ["tier1_verdict"][:110], fontsize=7, color="darkblue")
    fig.tight_layout(); fig.savefig(out / "fig5_decision.png", dpi=140); plt.close(fig)

    return sorted(str(p.name) for p in out.glob("*.png"))
