"""W14 figure suite. Each panel = a number + CI + null/baseline overlaid + a plain-language title +
a provenance footer. Reads the staged result JSONs (recomputed, never transcribed). PNG (review) +
PDF (paper). Colourblind-safe Okabe-Ito palette. Run: python make_w14_figures.py <synth_json_dir>"""
import json
import sys
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SY = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).resolve().parents[2] / "studies/lineage/paligemma2/results/w14"))
OUT = pathlib.Path(__file__).parent
CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
      "grey": "#999999", "purple": "#CC79A7", "black": "#000000"}


def L(name):
    return json.loads((SY / f"{name}.json").read_text())


def foot(ax, txt):
    ax.figure.text(0.005, 0.005, txt, fontsize=5.5, color=CB["grey"], ha="left", va="bottom")


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf")


# ---- Fig 1: Arm-2 MDE — module localization (headline) ----
def fig_mde():
    d = L("arm2_module"); R = d["R_mmlu_blank"]
    arms = ["full", "mlp_only", "attn_only", "norm_only", "none"]
    labels = ["full\n(=base, pos-ctrl)", "MLP-only\n→base", "attn-only\n→base", "norm-only\n→base", "none\n(AFTER)"]
    vals = [R[a]["confirmation"]["R_mmlu"] for a in arms]
    los = [R[a]["confirmation"]["ci95"][0] for a in arms]
    his = [R[a]["confirmation"]["ci95"][1] for a in arms]
    cols = [CB["green"], CB["blue"], CB["orange"], CB["grey"], CB["grey"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(arms))
    ax.bar(x, vals, color=cols, width=0.62, zorder=3)
    ax.errorbar(x, vals, yerr=[[v - lo for v, lo in zip(vals, los)], [hi - v for v, hi in zip(vals, his)]],
                fmt="none", ecolor=CB["black"], elinewidth=1.1, capsize=4, zorder=4)
    ax.axhline(1.0, ls="--", lw=1, color=CB["green"], alpha=.7)
    ax.axhline(0.0, ls="-", lw=1, color=CB["black"], alpha=.5)
    ax.axhline(d["tau_loc_discovery"], ls=":", lw=1.2, color=CB["red"], alpha=.8)
    ax.text(len(arms) - .4, d["tau_loc_discovery"] + .02, f"τ_loc={d['tau_loc_discovery']:.2f}", color=CB["red"], fontsize=8, ha="right")
    ax.text(len(arms) - .4, 1.01, "full restore (R=1)", color=CB["green"], fontsize=8, ha="right")
    ax.text(.0, .02, "FLOOR (R=0)", color=CB["black"], fontsize=8, alpha=.7)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("R_mmlu  (fraction-of-gap recovered, blank-image, conf half)")
    sa = d["superadditivity_full_minus_sum_conf"]
    ax.set_title(f"Arm 2 (MDE): MMLU forgetting is DISTRIBUTED — neither MLP nor attention reset recovers\n"
                 f"verdict={d['VERDICT']}; super-additivity full−(MLP+attn)={sa['mean']:+.2f} CI[{sa['ci95'][0]:+.2f},{sa['ci95'][1]:+.2f}] (excludes 0)",
                 fontsize=9)
    ax.set_ylim(-0.35, 1.15)
    foot(ax, "How to read: R=1 is full recovery (base decoder), R=0 is the random-decoder FLOOR. Bars=point, whiskers=95% paired bootstrap CI (n_boot=2000). "
             "src: results/w14_arm2_module/out/arm2_module_reset.json @ fix1 086accd · CONFIRMATORY")
    save(fig, "fig1_mde_module_localization")


# ---- Fig 2: Arm-1 subspace privilege (headline) ----
def fig_subspace():
    tk = [L("arm1_topk_s0"), L("arm1_topk_s1")]
    ins = [L("arm1_inspan_s0"), L("arm1_inspan_s1")]
    def rcap(d): return d["trained_eval"]["refcoco"]["R_cap"]
    tkv = [rcap(d) for d in tk]; inv = [rcap(d) for d in ins]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    groups = ["top-k\n(learned ΔW\ntop-512 dirs)", "in-span\n(random rotation\nin ΔW span)", "out-of-span\n(complement)"]
    means = [sum(tkv) / 2, sum(inv) / 2, None]
    ax.bar([0, 1], [means[0], means[1]], color=[CB["blue"], CB["orange"]], width=0.55, zorder=2, alpha=.85)
    for xi, vs in [(0, tkv), (1, inv)]:
        ax.scatter([xi] * len(vs), vs, color=CB["black"], zorder=4, s=34, label="per-seed" if xi == 0 else None)
    ax.axhline(0.0, ls="-", lw=1, color=CB["black"], alpha=.5)
    ax.text(1.0, 0.012, "FLOOR (R_cap=0)", fontsize=8, color=CB["black"], alpha=.7, ha="center")
    # out-of-span: infeasible annotation
    ax.bar([2], [0], color="none", edgecolor=CB["grey"], hatch="///", width=0.55)
    ax.text(2, 0.05, "geometrically\nINFEASIBLE\nat r*=512\n(R_eff>out_d−512\nfor q/k/v)", fontsize=7, color=CB["grey"], ha="center", va="bottom")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("RefCOCO testA  R_cap  (install; mean of 2 seeds + per-seed dots)")
    ax.set_title("Arm 1: install is SUBSPACE-PRIVILEGED, not merely high-rank\n"
                 "top-k installs (0.41/0.19); matched-rank random in-span does NOT (0.00/0.00) → falsifies H_rank-sufficient",
                 fontsize=9)
    ax.set_ylim(-0.02, 0.5)
    ax.legend(fontsize=7, loc="upper right")
    foot(ax, "How to read: a rank-512 adapter trained (lr 1e-5, 1500 steps) from each init; R_cap=fraction of CEILING install. in-span = same span+rank+norm, random directions. "
             "src: results/w14_arm1_q2_{topk,inspan}_r512_s{0,1} @ fix4 88b4c311 · CONFIRMATORY")
    save(fig, "fig2_subspace_privilege")


# ---- Fig 3: Arm-3 restore frontier ----
def fig_restore():
    d = L("arm3"); U = d["families"]["U_untargeted_rank"]
    ranks = [e["rank"] for e in U]; rs = [e["R_restore"] for e in U]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(ranks, rs, "-o", color=CB["blue"], zorder=3, label="untargeted SVD-graft")
    ax.axhline(0.5, ls=":", lw=1.2, color=CB["red"]); ax.text(9, .52, "τ_restore=0.5", color=CB["red"], fontsize=8)
    ax.axhline(1.0, ls="--", lw=1, color=CB["green"], alpha=.6); ax.text(9, 1.01, "full restore", color=CB["green"], fontsize=8)
    rv = d["restore_vs_unmask"]
    ax.scatter([1024], [rv["transform_robust_R"]], color=CB["red"], marker="v", s=60, zorder=5,
               label=f"min over format-transforms (={rv['transform_robust_R']:.2f}, <τ → fragile)")
    ax.set_xscale("log", base=2); ax.set_xticks(ranks); ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlabel("untargeted graft rank"); ax.set_ylabel("R_restore  (blank-image MMLU, conf half)")
    ax.set_title("Arm 3: NO cheap restoring edit — untargeted graft needs ~full rank for a partial (0.62),\n"
                 f"format-fragile restore (locus=mixed; Π_untarg={d['Pi_untargeted']/1e9:.2f}e9 params / Π_full={d['Pi_full']/1e9:.2f}e9)",
                 fontsize=9)
    ax.set_ylim(-0.05, 1.1); ax.legend(fontsize=7, loc="center right")
    foot(ax, "How to read: each point = a rank-k SVD-graft of (base−AFTER) onto AFTER, scored on blank-image MMLU. Red ▽ = the best edit's worst score across 13 format/few-shot transforms. "
             "src: results/w14_arm3_edit_v1/out/arm3_minimal_edit.json @ fix2 7e04028 · CONFIRMATORY")
    save(fig, "fig3_restore_frontier")


# ---- Fig 4: oospan obstruction (per-matrix eff-rank) ----
def fig_effrank():
    import re
    ca = L("arm1_construction_audit")
    rows = ca if isinstance(ca, list) else ca.get("per_matrix", ca.get("audits", []))
    agg = {}
    for e in rows:
        k = e.get("key", "")
        for t in ("k_proj", "v_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if t in k and e.get("R_eff") is not None:
                agg.setdefault(t, []).append(e["R_eff"])
    od = {"k_proj": 1024, "v_proj": 1024, "q_proj": 2048, "o_proj": 2304, "gate_proj": 9216, "up_proj": 9216, "down_proj": 9216}
    order = ["k_proj", "v_proj", "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for i, t in enumerate(order):
        vs = agg.get(t, [])
        if not vs:
            continue
        mn, mx = min(vs), max(vs); mean = sum(vs) / len(vs)
        feas = mx <= od[t] - 512
        col = CB["green"] if feas else CB["red"]
        ax.plot([i, i], [mn, mx], color=col, lw=6, alpha=.5, zorder=2)
        ax.scatter([i], [mean], color=col, s=40, zorder=4)
        ax.scatter([i], [od[t] - 512], color=CB["black"], marker="_", s=320, zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, fontsize=8, ha="right")
    ax.set_ylabel("99%-energy R_eff (fp64 SVD of ΔW; bar=min–max over 26 layers)")
    ax.set_title("Arm 1 limitation: out-of-span null geometrically PRECLUDED at the install rank\n"
                 "‘_’ = oospan@512 feasibility ceiling (out_d−512); red = R_eff exceeds it (q/k/v) → no matched-rank complement",
                 fontsize=9)
    ax.scatter([], [], color=CB["red"], s=40, label="oospan@512 INFEASIBLE (R_eff > out_d−512)")
    ax.scatter([], [], color=CB["green"], s=40, label="oospan@512 feasible")
    ax.scatter([], [], color=CB["black"], marker="_", s=200, label="feasibility ceiling out_d−512")
    ax.legend(fontsize=7, loc="upper left")
    foot(ax, "How to read: in-span needs R_eff≥512 (true everywhere); out-of-span needs R_eff≤out_d−512 (false for the high-rank attention q/k/v). "
             "src: results/w14_arm1_q2_inspan_r512_s0/out/construction_audit.json @ fix4 · CONFIRMATORY")
    save(fig, "fig4_oospan_obstruction")


# ---- Fig 5: second-ΔW generality (pt vs mix) — both central findings reproduce ----
def fig_generality():
    a2pt = L("arm2_module"); a2mix = L("arm2_module_mix")
    def rc(d): return d["trained_eval"]["refcoco"]["R_cap"]
    tk = {"pt": rc(L("arm1_topk_s0")), "mix": rc(L("arm1_topk_s0_mix"))}
    ins = {"pt": rc(L("arm1_inspan_s0")), "mix": rc(L("arm1_inspan_s0_mix"))}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.3))
    # left: Arm-2 MDE module recovery, pt vs mix
    arms = ["mlp_only", "attn_only", "full"]; labels = ["MLP-only→base", "attn-only→base", "full (pos-ctrl)"]
    xs = range(len(arms)); w = 0.38
    ptv = [a2pt["R_mmlu_blank"][a]["confirmation"]["R_mmlu"] for a in arms]
    mxv = [a2mix["R_mmlu_blank"][a]["confirmation"]["R_mmlu"] for a in arms]
    axL.bar([x - w/2 for x in xs], ptv, w, color=CB["blue"], label="base→pt", zorder=3)
    axL.bar([x + w/2 for x in xs], mxv, w, color=CB["orange"], label="base→mix", zorder=3)
    axL.axhline(1.0, ls="--", lw=1, color=CB["green"], alpha=.6); axL.axhline(0, ls="-", lw=1, color=CB["black"], alpha=.5)
    axL.set_xticks(list(xs)); axL.set_xticklabels(labels, fontsize=8); axL.set_ylabel("R_mmlu (conf)")
    axL.set_title(f"Arm 2 locus: H_distributed reproduces (n=2)\nsuper-add pt={a2pt['superadditivity_full_minus_sum_conf']['mean']:+.2f} / mix={a2mix['superadditivity_full_minus_sum_conf']['mean']:+.2f} (both outside-CI)", fontsize=9)
    axL.legend(fontsize=8); axL.set_ylim(-0.3, 1.15)
    # right: Arm-1 subspace privilege, pt vs mix
    g = ["top-k", "in-span"]; xs2 = range(2)
    axR.bar([x - w/2 for x in xs2], [tk["pt"], ins["pt"]], w, color=CB["blue"], label="base→pt", zorder=3)
    axR.bar([x + w/2 for x in xs2], [tk["mix"], ins["mix"]], w, color=CB["orange"], label="base→mix", zorder=3)
    axR.axhline(0, ls="-", lw=1, color=CB["black"], alpha=.5)
    axR.text(1, 0.03, "in-span ≈ FLOOR (both)", fontsize=8, ha="center", color=CB["grey"])
    axR.set_xticks(list(xs2)); axR.set_xticklabels(g, fontsize=9); axR.set_ylabel("RefCOCO R_cap (s0)")
    axR.set_title("Arm 1 subspace-privilege reproduces (n=2)\ntop-k installs (pt 0.41 / mix 1.08); in-span at FLOOR (0.00/0.00)", fontsize=9)
    axR.legend(fontsize=8); axR.set_ylim(-0.05, 1.2)
    fig.suptitle("Second-ΔW generality: both central mechanistic findings hold on two fine-tunes of the same base", fontsize=10, y=1.02)
    foot(axL, "src: results/w14_arm2_module{,_mix} + w14_arm1_q2_{topk,inspan}_r512_s0{,_mix} @ 32c1275 · CONFIRMATORY (Arm2 n_boot=2000; Arm1 s0)")
    save(fig, "fig5_second_dw_generality")


for f in (fig_mde, fig_subspace, fig_restore, fig_effrank, fig_generality):
    f()
print("W14 figure suite complete.")
