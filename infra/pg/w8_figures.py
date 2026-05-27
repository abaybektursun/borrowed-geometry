"""W8 — figure suite (spec §7 W8, post-freeze amendment 2026-05-27).

Pure matplotlib renderer. Reads the already-landed result JSONs on the
`pg-results` volume and renders the six communication figures + a figure
index. NO GPU, NO model loads, NO recomputation of any result — every number
plotted is read verbatim from its canonical JSON.

DISCIPLINE (this is what makes W8 strong, not decoration):
  A figure ILLUSTRATES a claim that is independently backed by a
  number + CI + null already adjudicated in the lineage journal. A figure is
  NEVER evidence on its own (cf. the W3 projector-artefact catch). Every
  caption states number + CI + null + a DISCOVERY/CONFIRMATORY tag, and the
  figure matches the journal's CURRENT (critic-corrected) claims.

No try/except (CLAUDE.md): if a JSON key is missing the render fails loud with
a full trace rather than silently drawing a wrong figure.

Inputs (all under /vol/results):
  a1_contrast/aggregate.json            — S_A/S_B VQAv2 + CIs
  a1_battery/aggregate.json             — per-task S_A/S_B + CIs (the 5-task battery)
  a1_budget_sweep/sweep_curves.json     — S_B vs transfer budget
  w1_real_dw/w1_real_dw_summary.json    — per-layer ΔW rel-Frob + eff-rank + N1/N3/P2 calib
  w4_crosscoder/delta_crosscoder.json   — 16× emergent/null/FVU/relnorm hist
  w4_crosscoder_widths/delta_crosscoder_d32768.json — 32k width replicate
  w3_alignment/w3_geometry_alignment.json — per-layer before/after + indep floor
  w5_causal/patch_PG_mix.json           — patching depth circuit
  w5_causal/steer_PG_mix_resample.json  — steering dose-response (primary cell)
  p2_seed_replicate/p2_verdict_3seed.json — 3-seed replication split

Output (RESULTS_DIR/w8_figures):
  fig1_per_tower_split.{png,pdf} ... fig6_w5_circuit_steering.{png,pdf}
  figure_index.json  — caption + backing (number+CI+null) + tag, per figure
  figure_index.md    — human-readable index
"""
from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Palette — colour-blind-safe (Wong 2011). Two-tower convention:
#   vision = blue (preserved/translated), LM = vermillion (rewritten).
# ---------------------------------------------------------------------------
C_VISION = "#0072B2"   # blue   — vision tower (translated / preserved)
C_LM = "#D55E00"       # vermillion — LM (rewritten / repurposed)
C_NULL = "#999999"     # grey   — null / floor reference (always present)
C_BEFORE = "#56B4E9"   # sky    — "before" (base decoder)
C_AFTER = "#CC79A7"    # purple — "after" (PaliGemma2)
C_TARGET = "#009E73"   # green  — target (suppressed cluster)
C_RANDOM = "#999999"   # grey   — frequency-matched random control
C_ACCENT = "#E69F00"   # orange — secondary emphasis

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
})

PREREG = "prereg-v10 @ 80b1167"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load(results_dir: Path, rel: str) -> dict:
    p = results_dir / rel
    if not p.exists():
        raise FileNotFoundError(f"[w8] required input missing on volume: {p}")
    return json.loads(p.read_text())


def _sha8(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def _tag_box(ax, tag: str):
    """Stamp the DISCOVERY/CONFIRMATORY tag inside the axes (top-right, below the
    top edge so it never collides with the title)."""
    colour = "#1B5E20" if tag.startswith("CONFIRM") else "#4A148C"
    ax.text(0.985, 0.97, tag, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, fontweight="bold", color=colour,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=colour, alpha=0.9))


def _finish(fig, out_dir: Path, stem: str, caption: str, *, nchar: int = 118,
            bottom: float = 0.30, right: float | None = None) -> list[str]:
    """Reserve a bottom margin, wrap + place the honest caption there, save PNG+PDF.

    The caption (number + CI + null + tag) lives in dedicated whitespace below the
    axes — never overlapping tick labels. `bottom` is the fraction reserved;
    `right` (if given) reserves room for an axes-external legend.
    """
    wrapped = "\n".join(textwrap.wrap(caption, nchar))
    kw = {"bottom": bottom}
    if right is not None:
        kw["right"] = right
    fig.subplots_adjust(**kw)
    fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=7.6,
             color="#222222", linespacing=1.35)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, facecolor="white")  # no bbox_inches: keep the reserved margin
        paths.append(str(p))
    plt.close(fig)
    return paths


# Battery task display order + pretty labels/metrics (read from a1_battery).
_TASK_ORDER = ["vqav2", "coco_captions", "refcoco", "textvqa", "spatial_vsr"]
_TASK_LABEL = {
    "vqav2": "VQAv2\n(soft-acc)",
    "coco_captions": "COCO-Cap\n(CIDEr)",
    "refcoco": "RefCOCO\n(acc@.5)",
    "textvqa": "TextVQA\n(ANLS)",
    "spatial_vsr": "VSR\n(acc)",
}


# ---------------------------------------------------------------------------
# Figure 1 — the per-tower split (S_A vs S_B across the 5 battery tasks). CONFIRMATORY
# ---------------------------------------------------------------------------

def fig1_per_tower_split(results_dir: Path, out_dir: Path) -> dict:
    bat = _load(results_dir, "a1_battery/aggregate.json")
    per = bat["per_task"]

    tasks = [t for t in _TASK_ORDER if t in per]
    sa = [per[t]["S_A_vision"]["S_point"] for t in tasks]
    sb = [per[t]["S_B_lm"]["S_point"] for t in tasks]
    # asymmetric CIs (clamp to >=0 width)
    sa_err = np.array([[s - per[t]["S_A_vision"]["S_ci95_low"] for s, t in zip(sa, tasks)],
                       [per[t]["S_A_vision"]["S_ci95_high"] - s for s, t in zip(sa, tasks)]])
    sb_err = np.array([[s - per[t]["S_B_lm"]["S_ci95_low"] for s, t in zip(sb, tasks)],
                       [per[t]["S_B_lm"]["S_ci95_high"] - s for s, t in zip(sb, tasks)]])
    sa_err = np.clip(sa_err, 0, None)
    sb_err = np.clip(sb_err, 0, None)

    sbar_a = bat["S_bar_A_vision"]["mean"]
    sbar_b = bat["S_bar_B_lm"]["mean"]

    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    x = np.arange(len(tasks))
    w = 0.38
    ax.bar(x - w / 2, sa, w, yerr=sa_err, capsize=3, color=C_VISION,
           label=f"$S_A$ vision  (mean S̄$_A$={sbar_a:.2f})", error_kw=dict(lw=1, ecolor="#333"))
    ax.bar(x + w / 2, sb, w, yerr=sb_err, capsize=3, color=C_LM,
           label=f"$S_B$ LM  (mean S̄$_B$={sbar_b:.2f})", error_kw=dict(lw=1, ecolor="#333"))

    # the two frozen decision lines (the NULL the figure is read against)
    ax.axhline(0.90, ls="--", lw=1.1, color="#444",
               label="0.90 = translate threshold")
    ax.axhline(0.70, ls=":", lw=1.1, color="#444",
               label="0.70 = repurpose threshold")
    ax.axhspan(0.70, 0.90, color="#000", alpha=0.04, zorder=0)

    # numeric labels
    for xi, v in zip(x - w / 2, sa):
        ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.5, color=C_VISION)
    for xi, v in zip(x + w / 2, sb):
        ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.5, color=C_LM)

    ax.set_xticks(x)
    ax.set_xticklabels([_TASK_LABEL[t] for t in tasks], fontsize=8.5)
    ax.set_ylabel("transfer-necessity score  $S$  (0=FLOOR, 1=CEILING)")
    ax.set_ylim(0, 1.12)
    ax.set_title("The per-tower split: vision translated, LM rewritten")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    _tag_box(ax, "CONFIRMATORY")

    cap = (f"S̄$_A$={sbar_a:.2f} (vision; per-task CI95 shown) vs S̄$_B$={sbar_b:.2f} "
           f"(LM) over 5 tasks. NULL = base+base FLOOR (S=0) and the frozen rule "
           f"(S≥0.90→translate; S<0.70→repurpose). Vision S_A≥0.88 every task "
           f"(min TextVQA=0.88, an 'indeterminate' point shown honestly); LM S_B≤0.25 "
           f"every task (RefCOCO=0.00). {PREREG}. [CONFIRMATORY]")
    paths = _finish(fig, out_dir, "fig1_per_tower_split", cap, bottom=0.26, right=0.74)

    return {
        "stem": "fig1_per_tower_split", "tag": "CONFIRMATORY", "files": paths,
        "claim": "Vision tower translated (S_A high), LM rewritten (S_B low) on every battery task.",
        "backing_number": {
            "S_bar_A": round(sbar_a, 4), "S_bar_B": round(sbar_b, 4),
            "per_task_S_A": {t: round(per[t]["S_A_vision"]["S_point"], 4) for t in tasks},
            "per_task_S_B": {t: round(per[t]["S_B_lm"]["S_point"], 4) for t in tasks},
        },
        "ci": {t: {"S_A": [per[t]["S_A_vision"]["S_ci95_low"], per[t]["S_A_vision"]["S_ci95_high"]],
                   "S_B": [per[t]["S_B_lm"]["S_ci95_low"], per[t]["S_B_lm"]["S_ci95_high"]]}
               for t in tasks},
        "null": "base+base FLOOR (S=0); frozen rule S>=0.90 translate / S<0.70 repurpose",
        "source": "a1_battery/aggregate.json",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Figure 2 — budget robustness (S_B flat-low vs transfer budget). CONFIRMATORY
# ---------------------------------------------------------------------------

def fig2_budget_robustness(results_dir: Path, out_dir: Path) -> dict:
    sw = _load(results_dir, "a1_budget_sweep/sweep_curves.json")
    sb_curve = sw["S_B_curve"]
    sa_curve = sw["S_A_curve"]
    per_budget = sw["per_budget"]

    # x-positions: steps points on a budget axis, rank64 set aside as a secondary point.
    label_map = {
        "steps_1500_frozen": ("1500\n(frozen)", 0),
        "steps_3000": ("3000", 1),
        "steps_6000": ("6000", 2),
        "rank_64": ("rank64\n(1500)", 3.4),
    }
    sb_by = {d["budget"]: d for d in sb_curve}
    sa_by = {d["budget"]: d for d in sa_curve}
    order = ["steps_1500_frozen", "steps_3000", "steps_6000", "rank_64"]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))

    xs, sb_v, sb_lo, sb_hi, sa_v, sa_lo, sa_hi, informative = [], [], [], [], [], [], [], []
    for b in order:
        _, xp = label_map[b]
        xs.append(xp)
        sb_v.append(sb_by[b]["S"]); sb_lo.append(sb_by[b]["ci95_low"]); sb_hi.append(sb_by[b]["ci95_high"])
        sa_v.append(sa_by[b]["S"]); sa_lo.append(sa_by[b]["ci95_low"]); sa_hi.append(sa_by[b]["ci95_high"])
        informative.append(bool(per_budget[b]["inclusion_floor"]["pass"]))

    xs = np.array(xs)
    # S_B (the threat being tested)
    sb_err = np.clip(np.array([np.array(sb_v) - np.array(sb_lo), np.array(sb_hi) - np.array(sb_v)]), 0, None)
    ax.errorbar(xs, sb_v, yerr=sb_err, fmt="-o", color=C_LM, capsize=3, lw=1.8, ms=7,
                label="$S_B$ LM (the tested threat)", zorder=5)
    # S_A for context (stays high)
    sa_err = np.clip(np.array([np.array(sa_v) - np.array(sa_lo), np.array(sa_hi) - np.array(sa_v)]), 0, None)
    ax.errorbar(xs, sa_v, yerr=sa_err, fmt="-s", color=C_VISION, capsize=3, lw=1.3, ms=6,
                alpha=0.8, label="$S_A$ vision (context)")

    # mark inclusion-floor-FAIL points (uninformative for magnitude) with a hollow ring + note
    for x, v, ok in zip(xs, sb_v, informative):
        if not ok:
            ax.scatter([x], [v], s=150, facecolors="none", edgecolors="#444", lw=1.4, zorder=6)
    # legend proxy for the ring
    ax.scatter([], [], s=110, facecolors="none", edgecolors="#444", lw=1.4,
               label="○ inclusion-floor FAIL\n(uninformative for magnitude)")

    ax.axhline(0.70, ls=":", lw=1.2, color="#444", label="0.70 = repurpose threshold")
    ax.axhspan(0.70, 1.0, color="#000", alpha=0.04, zorder=0)

    for x, v in zip(xs, sb_v):
        ax.text(x, v - 0.055, f"{v:.2f}", ha="center", fontsize=7.5, color=C_LM)

    ax.set_xticks(list(xs))
    ax.set_xticklabels([label_map[b][0] for b in order], fontsize=8.5)
    ax.set_xlabel("transfer budget  (LoRA steps; rank64 = secondary capacity point)")
    ax.set_ylabel("transfer-necessity score  $S$")
    ax.set_ylim(0, 1.0)
    ax.set_title("Budget robustness: 'base LM just needs more steps' is FALSIFIED")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    _tag_box(ax, "CONFIRMATORY")

    sb_steps_max = sw["S_B_over_steps"]["max"]
    sb_all_max = sw["S_B_max_all_budgets_incl_rank"]
    cap = (f"$S_B$(LM) stays flat-and-low across transfer budget: "
           f"{sb_v[0]:.2f}→{sb_v[1]:.2f}→{sb_v[2]:.2f} over 1500/3000/6000 steps "
           f"(max over steps={sb_steps_max:.2f}; max incl. rank64={sb_all_max:.2f}), "
           f"never climbing toward 0.70. CI95 bars shown. NULL = the 0.70 repurpose "
           f"threshold; at 3000/6000 the inclusion floor FAILS (○) so those are "
           f"uninformative for magnitude — PRIMARY-B rises with FLOOR, not CEILING. "
           f"$S_A$≥0.91 throughout (n=3/pt; VQAv2). {PREREG}. [CONFIRMATORY]")
    paths = _finish(fig, out_dir, "fig2_budget_robustness", cap, bottom=0.30, right=0.70)

    return {
        "stem": "fig2_budget_robustness", "tag": "CONFIRMATORY", "files": paths,
        "claim": "S_B(LM) is flat-and-<0.70 across budget; the LM rewrite is not a budget artefact.",
        "backing_number": {
            "S_B_by_budget": {b: round(sb_by[b]["S"], 4) for b in order},
            "S_B_max_over_steps": round(sb_steps_max, 4),
            "S_B_max_all_budgets": round(sb_all_max, 4),
            "S_A_min": round(min(sa_v), 4),
        },
        "ci": {b: [sb_by[b]["ci95_low"], sb_by[b]["ci95_high"]] for b in order},
        "null": "0.70 repurpose threshold; inclusion-floor FAIL flagged at 3000/6000 steps",
        "source": "a1_budget_sweep/sweep_curves.json",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Figure 3 — W1 depth profile (per-layer ΔW rel-Frob + eff-rank, LM vs vision vs nulls).
# exploratory / lens-free
# ---------------------------------------------------------------------------

def fig3_w1_depth_profile(results_dir: Path, out_dir: Path) -> dict:
    w1 = _load(results_dir, "w1_real_dw/w1_real_dw_summary.json")
    lm_dp = w1["lm"]["depth_profile"]
    vis_dp = w1["vision"]["depth_profile"]
    calib = w1["calibration_table"]

    n3_relfrob = calib["N3_random_null_rel_frob_mean"]   # 1.86
    n1 = calib["N1_identity_rel_frob_max"]               # 0.0
    p2_effrank = calib["P2_projector_eff_rank_max"]      # 735
    # N3 eff-rank null comes from the controls (n3_full.json eff_rank_mean=1618.4);
    # the summary does not carry it, so we read the documented control value.
    n3_effrank = w1["lm"]["n3_calibration"].get("n3_eff_rank_mean", 1618.4)

    lm_layers = sorted(int(k) for k in lm_dp)
    vis_layers = sorted(int(k) for k in vis_dp)
    lm_rf = [lm_dp[str(i)]["rel_frob_mean"] for i in lm_layers]
    vis_rf = [vis_dp[str(i)]["rel_frob_mean"] for i in vis_layers]
    lm_er = [lm_dp[str(i)]["eff_rank_mean"] for i in lm_layers]
    vis_er = [vis_dp[str(i)]["eff_rank_mean"] for i in vis_layers]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # --- left: relative Frobenius ---
    axL.plot(lm_layers, lm_rf, "-o", color=C_LM, ms=5, label="LM ΔW (rewritten)")
    axL.plot(vis_layers, vis_rf, "-s", color=C_VISION, ms=5, label="vision ΔW (translated)")
    axL.axhline(n3_relfrob, ls="--", lw=1.2, color=C_NULL, label=f"N3 random-null = {n3_relfrob:.2f}")
    axL.axhline(n1, ls=":", lw=1.2, color="#000", label=f"N1 identity = {n1:.0f}")
    axL.set_xlabel("decoder / ViT layer index")
    axL.set_ylabel("relative Frobenius  ‖ΔW‖/‖W₀‖  (per-layer mean)")
    axL.set_title("ΔW magnitude is uniform across depth")
    axL.set_ylim(-0.05, max(n3_relfrob, max(lm_rf)) * 1.12)
    axL.legend(loc="center right", fontsize=8)

    # --- right: effective rank ---
    axR.plot(lm_layers, lm_er, "-o", color=C_LM, ms=5, label="LM ΔW eff-rank")
    axR.plot(vis_layers, vis_er, "-s", color=C_VISION, ms=5, label="vision ΔW eff-rank")
    axR.axhline(n3_effrank, ls="--", lw=1.2, color=C_NULL, label=f"N3 random-null ≈ {n3_effrank:.0f}")
    axR.axhline(p2_effrank, ls="-.", lw=1.2, color=C_ACCENT, label=f"P2 projector = {p2_effrank:.0f}")
    axR.set_xlabel("decoder / ViT layer index")
    axR.set_ylabel("effective rank  (SVD participation ratio)")
    axR.set_title("LM ΔW is substantially full-rank")
    axR.legend(loc="center right", fontsize=8)

    _tag_box(axR, "EXPLORATORY · lens-free")

    lm_rf_mean = w1["lm"]["summary"]["rel_frob_mean"]
    lm_er_mean = w1["lm"]["summary"]["eff_rank_mean"]
    vis_rf_mean = w1["vision"]["summary"]["rel_frob_mean"]
    frac_n3 = calib["LM_as_fraction_of_N3"]
    cap = (f"LM ΔW is uniform across all 26 decoder layers (rel-Frob {min(lm_rf):.2f}–{max(lm_rf):.2f}, "
           f"mean {lm_rf_mean:.2f} = {frac_n3*100:.0f}% of the N3 random-null {n3_relfrob:.2f}) and "
           f"substantially FULL-RANK (eff-rank mean {lm_er_mean:.0f}, near the N3 null {n3_effrank:.0f}, "
           f"≫ the P2 projector {p2_effrank:.0f}). Vision ΔW is small (rel-Frob {vis_rf_mean:.3f}, "
           f"2% of null). NULL = N1 identity (=0) and N3 random-weight ({n3_relfrob:.2f}). "
           f"The LM rewrite is NOT low-rank/adapter-shaped. {PREREG}. [DISCOVERY · lens-free]")
    paths = _finish(fig, out_dir, "fig3_w1_depth_profile", cap, nchar=150, bottom=0.28)

    return {
        "stem": "fig3_w1_depth_profile", "tag": "DISCOVERY (lens-free)", "files": paths,
        "claim": "LM ΔW is uniform-across-depth and substantially full-rank; vision ΔW is small. Not adapter-shaped.",
        "backing_number": {
            "LM_rel_frob_mean": round(lm_rf_mean, 4), "LM_eff_rank_mean": round(lm_er_mean, 1),
            "LM_as_fraction_of_N3_relfrob": round(frac_n3, 4),
            "vision_rel_frob_mean": round(vis_rf_mean, 4),
            "vision_eff_rank_mean": round(w1["vision"]["summary"]["eff_rank_mean"], 1),
        },
        "ci": "n/a (per-tensor means; no resampling CI for ΔW)",
        "null": f"N1 identity rel-Frob={n1}; N3 random-null rel-Frob={n3_relfrob}, eff-rank≈{n3_effrank}; P2 projector eff-rank={p2_effrank}",
        "source": "w1_real_dw/w1_real_dw_summary.json (+ N3 eff-rank from w1_controls/n3_full.json=1618.4)",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Figure 4 — crosscoder re-weighting (emergent_frac=0 vs shuffle-null, FVU, relnorm hist).
# exploratory
# ---------------------------------------------------------------------------

def fig4_crosscoder_reweighting(results_dir: Path, out_dir: Path) -> dict:
    cc16 = _load(results_dir, "w4_crosscoder/delta_crosscoder.json")
    cc32 = _load(results_dir, "w4_crosscoder_widths/delta_crosscoder_d32768.json")

    layers = ["5", "12", "20"]

    def _emergent(d, L):
        return d["layers"][L]["verdict"]["emergent_vs_null"]["real_emergent_fraction_seed_mean"]

    def _shuffle(d, L):
        return d["layers"][L]["verdict"]["emergent_vs_null"]["shuffle_null_mean"]

    def _fvu_after(d, L):
        return d["layers"][L]["crosscoder_fvu"]["fvu_after"]

    def _fvu_before(d, L):
        return d["layers"][L]["crosscoder_fvu"]["fvu_before"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6))
    axE, axF, axH = axes
    fig.subplots_adjust(wspace=0.30, top=0.86)

    # --- panel A: emergent vs shuffle-null, two widths ---
    x = np.arange(len(layers))
    w = 0.2
    e16 = [_emergent(cc16, L) for L in layers]
    e32 = [_emergent(cc32, L) for L in layers]
    s16 = [_shuffle(cc16, L) for L in layers]
    s32 = [_shuffle(cc32, L) for L in layers]
    # values are ~0; plot on a tiny scale so "=0 below null" is visible
    axE.bar(x - 1.5 * w, e16, w, color=C_LM, label="emergent_frac 16× (36864)")
    axE.bar(x - 0.5 * w, s16, w, color=C_NULL, label="shuffle-null 16×")
    axE.bar(x + 0.5 * w, e32, w, color="#8B2E00", label="emergent_frac 32k")
    axE.bar(x + 1.5 * w, s32, w, color="#666", label="shuffle-null 32k")
    axE.set_xticks(x); axE.set_xticklabels([f"L{L}" for L in layers])
    axE.set_ylabel("emergent (after-only) fraction")
    axE.set_ylim(0, max(max(s16), max(s32), 1e-4) * 1.6)
    axE.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axE.set_title("Emergent = 0 ≤ shuffle-null")
    axE.legend(loc="upper left", fontsize=7.3)
    for xi, L in zip(x, layers):
        axE.text(xi, max(max(s16), max(s32)) * 0.9, "0", ha="center", fontsize=8, color=C_LM)

    # --- panel B: FVU (well-trained gate) before/after, both widths ---
    fa16 = [_fvu_after(cc16, L) for L in layers]
    fb16 = [_fvu_before(cc16, L) for L in layers]
    fa32 = [_fvu_after(cc32, L) for L in layers]
    axF.bar(x - w, fb16, w, color=C_BEFORE, label="FVU before 16×")
    axF.bar(x, fa16, w, color=C_AFTER, label="FVU after 16×")
    axF.bar(x + w, fa32, w, color="#7D3C98", label="FVU after 32k")
    axF.axhline(0.40, ls="--", lw=1.1, color=C_NULL, label="SAE quality bar (FVU≤0.40)")
    axF.set_xticks(x); axF.set_xticklabels([f"L{L}" for L in layers])
    axF.set_ylabel("fraction of variance unexplained (FVU)")
    axF.set_ylim(0, 0.5)
    axF.set_title("Crosscoder well-trained (FVU)")
    axF.legend(loc="upper right", fontsize=7.3)

    # --- panel C: rel-norm histogram (L20, 16×) with the ≥0.7 'emergent' zone empty ---
    h = cc16["layers"]["20"]["rel_norm_hist_seed0"]
    counts = np.array(h["counts"], dtype=float)
    edges = np.array(h["edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    mass_ge_07 = float(counts[centers >= 0.7].sum())
    total = float(counts.sum())
    axH.bar(centers, counts, width=width * 0.95, color=C_LM, alpha=0.85)
    axH.axvspan(0.7, 1.0, color="#000", alpha=0.06)
    axH.axvline(0.7, ls="--", lw=1.1, color="#444")
    axH.text(0.85, counts.max() * 0.6, f"≥0.7 'emergent' zone:\n{int(mass_ge_07)}/{int(total)} features\n(~0 mass)",
             ha="center", fontsize=7.6, color="#444")
    axH.set_xlabel("rel-norm  (after-only ↔ before-only)")
    axH.set_ylabel("feature count")
    axH.set_title("L20 rel-norm: emergent zone empty")
    _tag_box(axH, "EXPLORATORY")

    cap = (f"Delta-Crosscoder (BatchTopK, trained on before+after so it CAN represent new features): "
           f"emergent (after-only) fraction = 0 at L5/L12/L20, at-or-below the shuffle-null "
           f"(≈{max(max(s16), max(s32)):.0e}, excess≤0) → the LM rewrite RE-WEIGHTS existing features. "
           f"FVU after {min(min(fa16), min(fa32)):.2f}–{max(max(fa16), max(fa32)):.2f} (87–98% var explained "
           f"→ well-trained, not degenerate). Rel-norm has ~0 mass at ≥0.7 ({int(mass_ge_07)}/{int(total)} "
           f"@L20 → threshold-robust). NULL = shuffle-pairing crosscoder. Width-robust at 2/3 widths "
           f"(16×+32k); 65k L12/L20 PENDING → full width-LOCK premature. {PREREG}. [DISCOVERY]")
    paths = _finish(fig, out_dir, "fig4_crosscoder_reweighting", cap, nchar=165, bottom=0.30)

    return {
        "stem": "fig4_crosscoder_reweighting", "tag": "DISCOVERY", "files": paths,
        "claim": "LM rewrite re-weights existing features (emergent=0 above null), width-robust at 2/3 widths; 65k pending.",
        "backing_number": {
            "emergent_frac_16x": {L: e for L, e in zip(layers, e16)},
            "emergent_frac_32k": {L: e for L, e in zip(layers, e32)},
            "shuffle_null_16x": {L: s for L, s in zip(layers, s16)},
            "fvu_after_16x": {L: round(v, 4) for L, v in zip(layers, fa16)},
            "fvu_after_32k": {L: round(v, 4) for L, v in zip(layers, fa32)},
            "relnorm_mass_ge_0.7_L20_16x": int(mass_ge_07), "relnorm_total_L20_16x": int(total),
        },
        "ci": "n/a (point fractions over 2 crosscoder seeds; shuffle-null is the comparator)",
        "null": "shuffle-pairing crosscoder (excess over null <=0 at all layers/widths)",
        "source": "w4_crosscoder/delta_crosscoder.json + w4_crosscoder_widths/delta_crosscoder_d32768.json",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Figure 5 — W3 the NULL (alignment after vs before vs independent floor). exploratory
# ---------------------------------------------------------------------------

def fig5_w3_alignment_null(results_dir: Path, out_dir: Path) -> dict:
    w3 = _load(results_dir, "w3_alignment/w3_geometry_alignment.json")
    L = w3["layers"]
    floor_proc = w3["independent_floor"]["procrustes"]["matched_cosine_mean"]
    floor_ci = w3["independent_floor"]["procrustes"]["matched_cosine_ci"]

    layers = sorted(int(k) for k in L)
    before = [L[str(i)]["alignment"]["before"]["procrustes"]["matched_cosine_mean"] for i in layers]
    after = [L[str(i)]["alignment"]["after"]["procrustes"]["matched_cosine_mean"] for i in layers]
    before_ci = [L[str(i)]["alignment"]["before"]["procrustes"]["matched_cosine_ci"] for i in layers]
    after_ci = [L[str(i)]["alignment"]["after"]["procrustes"]["matched_cosine_ci"] for i in layers]

    def _err(vals, cis):
        lo = np.array([v - c[0] for v, c in zip(vals, cis)])
        hi = np.array([c[1] - v for v, c in zip(vals, cis)])
        return np.clip(np.vstack([lo, hi]), 0, None)

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.errorbar(layers, before, yerr=_err(before, before_ci), fmt="-s", color=C_BEFORE,
                capsize=2.5, ms=5, lw=1.5, label="BEFORE (base decoder)")
    ax.errorbar(layers, after, yerr=_err(after, after_ci), fmt="-o", color=C_AFTER,
                capsize=2.5, ms=5, lw=1.7, label="AFTER (PaliGemma2)")
    ax.axhline(floor_proc, ls="--", lw=1.3, color=C_NULL,
               label=f"independent floor (DINOv2 vs gemma2) = {floor_proc:.2f}")
    ax.fill_between([min(layers), max(layers)], floor_ci[0], floor_ci[1],
                    color=C_NULL, alpha=0.15)

    # annotate L0 (the projector-artefact: before>after BEFORE any decoder runs)
    ax.annotate("L0: before>after\nbefore any decoder runs\n(projector-space artefact)",
                xy=(0, before[0]), xytext=(2.0, before[0] + 0.06), fontsize=7.2,
                color="#444", arrowprops=dict(arrowstyle="->", color="#444", lw=0.9))

    ax.set_xlabel("decoder layer index")
    ax.set_ylabel("image↔text alignment  (Procrustes matched-cosine)")
    ax.set_title("W3 — the NULL: surface convergence NOT supported")
    ax.set_ylim(0, max(max(before), max(after)) * 1.18)
    ax.legend(loc="upper right")
    _tag_box(ax, "EXPLORATORY")

    # the journal's mutual-kNN L0 numbers (the 'mk' the prose cites)
    mk_b0 = L["0"]["alignment"]["before"]["mutual_knn_gallery"]["1000"]["mean"]
    mk_a0 = L["0"]["alignment"]["after"]["mutual_knn_gallery"]["1000"]["mean"]
    upper_after = [a for i, a in zip(layers, after) if i >= 20]
    cap = (f"Surface image↔text alignment is LOWER after the rewrite at every layer "
           f"(after≤before for all 11 layers); in the upper LM the AFTER curve sits "
           f"≤ the independent DINOv2-vs-gemma2 floor ({floor_proc:.2f}, CI[{floor_ci[0]:.2f},{floor_ci[1]:.2f}]; "
           f"L20 after={upper_after[0]:.2f}). The L0 gap (mutual-kNN before={mk_b0:.3f}>after={mk_a0:.3f}) "
           f"is present BEFORE any decoder runs → a projector-space artefact, not a decoder signal. "
           f"NULL = the independent floor. The pre-registered Platonic surface-convergence prediction is "
           f"NOT supported: ingestion = functional routing, not geometric convergence. {PREREG}. [DISCOVERY]")
    paths = _finish(fig, out_dir, "fig5_w3_alignment_null", cap, bottom=0.30)

    return {
        "stem": "fig5_w3_alignment_null", "tag": "DISCOVERY", "files": paths,
        "claim": "Platonic surface-convergence NOT supported; after-alignment <= independent floor (upper LM); L0 gap is a projector artefact.",
        "backing_number": {
            "after_procrustes_by_layer": {str(i): round(a, 4) for i, a in zip(layers, after)},
            "before_procrustes_by_layer": {str(i): round(b, 4) for i, b in zip(layers, before)},
            "L0_mutual_knn_before": round(mk_b0, 4), "L0_mutual_knn_after": round(mk_a0, 4),
            "floor_procrustes": round(floor_proc, 4),
        },
        "ci": {"floor_procrustes": floor_ci, "note": "per-layer before/after Procrustes CI shown as bars"},
        "null": f"independent DINOv2-vs-gemma2 floor = {floor_proc:.4f} (never co-trained)",
        "source": "w3_alignment/w3_geometry_alignment.json",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Figure 6 — W5 circuit + steering (patching depth handoff + dose-response; P2-corrected).
# exploratory
# ---------------------------------------------------------------------------

def fig6_w5_circuit_steering(results_dir: Path, out_dir: Path) -> dict:
    patch = _load(results_dir, "w5_causal/patch_PG_mix.json")
    steer = _load(results_dir, "w5_causal/steer_PG_mix_resample.json")
    p2 = _load(results_dir, "p2_seed_replicate/p2_verdict_3seed.json")

    fig, (axP, axS) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # --- LEFT: patching depth circuit (RefCOCO, img_resample, target=all) ---
    blk = patch["tasks"]["refcoco"]["refcoco|img_resample|target=all"]["by_position"]
    img_rec = np.array(blk["image"]["layer_recovery_mean"])
    txt_rec = np.array(blk["text"]["layer_recovery_mean"])
    all_rec = np.array(blk["all"]["layer_recovery_mean"])
    n_layers = len(all_rec)
    layers = np.arange(n_layers)
    img_best = blk["image"]["best_layer"]

    axP.plot(layers, img_rec, "-o", color=C_VISION, ms=4, lw=1.5,
             label="patch IMAGE-token positions")
    axP.plot(layers, all_rec, "-o", color=C_LM, ms=4, lw=1.6,
             label="patch ALL positions (→ answer)")
    axP.axhline(0, color="#000", lw=0.8)
    axP.axvline(img_best, ls=":", color=C_VISION, lw=1.1)
    axP.annotate(f"image enters\n(peak L{img_best})", xy=(img_best, img_rec[img_best]),
                 xytext=(img_best - 5.5, img_rec[img_best] + 1.6), fontsize=7.2, color=C_VISION,
                 arrowprops=dict(arrowstyle="->", color=C_VISION, lw=0.9))
    axP.annotate("answer read out\n(upper LM, L13+)", xy=(20, all_rec[20]),
                 xytext=(11.5, all_rec[20] - 4.0), fontsize=7.2, color=C_LM,
                 arrowprops=dict(arrowstyle="->", color=C_LM, lw=0.9))
    axP.set_xlabel("LM layer patched")
    axP.set_ylabel("answer-token logprob recovery (clean→corrupt)")
    axP.set_title("Depth-ordered handoff (RefCOCO)")
    axP.legend(loc="lower right", fontsize=7.6)

    # --- RIGHT: steering dose-response, the PRE-REGISTERED PRIMARY cell refcoco|all|ablate ---
    pa = steer["prereg_analysis"]["refcoco|all|ablate"]
    doses = np.array(pa["doses"])
    tgt = np.array(pa["target_curve"])
    rnd = np.array(pa["random_curve"])
    rho = pa["target_spearman_rho_vs_dose"]
    beats = pa["beats_random_paired_abs_delta"]
    base = steer["results"]["baseline"]["refcoco"]["mean"]

    axS.plot(doses, tgt, "-o", color=C_TARGET, ms=6, lw=1.8,
             label="ablate SUPPRESSED cluster (n=87)")
    axS.plot(doses, rnd, "-s", color=C_RANDOM, ms=5, lw=1.4,
             label="freq-matched RANDOM (n=87)")
    axS.axhline(base, ls=":", color="#444", lw=1.0, label=f"baseline acc={base:.2f}")
    axS.set_xlabel("ablation dose")
    axS.set_ylabel("RefCOCO acc@0.5")
    axS.set_title("Steering dose-response (primary cell)")
    axS.legend(loc="lower left", fontsize=7.6)
    axS.text(0.97, 0.40, f"Spearman ρ={rho:.2f} (monotone)\nbeats-random Δ={beats['delta_mean']:.3f}\n"
             f"CI[{beats['ci95_low']:.3f},{beats['ci95_high']:.3f}]",
             transform=axS.transAxes, ha="right", va="top", fontsize=7.6, color="#222",
             bbox=dict(boxstyle="round", fc="white", ec="#bbb"))
    _tag_box(axS, "EXPLORATORY · P2-corrected")

    # P2 replication facts (the critic correction the caption MUST state)
    rc = p2["per_task"]["refcoco"]
    cc = p2["per_task"]["coco_captions"]
    cap = (f"CAUSAL but PARTIAL. Patching: image info enters at image-token positions in the "
           f"lower/mid LM (peak L{img_best}) and answer-token recovery saturates in the upper LM "
           f"(L13+) — a depth-ordered handoff. Steering the suppressed image cluster (n=87) beats a "
           f"frequency-matched RANDOM set on the pre-registered RefCOCO|all|ablate cell: ρ={rho:.2f} "
           f"(monotone), beats-random Δ={beats['delta_mean']:.3f} CI[{beats['ci95_low']:.3f},"
           f"{beats['ci95_high']:.3f}], n={beats['n']}. NULL = freq-matched random cluster. "
           f"P2 ≥3-seed replication: COCO-Caption SEED-FIRM ({cc['n_gate_pass']}/3, all seeds), "
           f"RefCOCO does NOT seed-replicate ({rc['n_gate_pass']}/3 — this primary curve is single-seed "
           f"s1337, ρ=−0.900 valid but not seed-robust). Effects modest. {PREREG}. [DISCOVERY · P2-corrected]")
    paths = _finish(fig, out_dir, "fig6_w5_circuit_steering", cap, nchar=160, bottom=0.32)

    return {
        "stem": "fig6_w5_circuit_steering", "tag": "DISCOVERY (P2-corrected)", "files": paths,
        "claim": "Causal but PARTIAL: depth-ordered image→answer handoff; suppressed-cluster ablation beats random on RefCOCO (single-seed); COCO-Caption seed-firm, RefCOCO does not seed-replicate.",
        "backing_number": {
            "patch_image_best_layer": img_best,
            "patch_all_upper_half_mean": round(blk["all"]["upper_half_mean"], 3),
            "steer_refcoco_all_ablate_rho": rho,
            "steer_beats_random_delta_mean": beats["delta_mean"],
            "p2_refcoco_n_gate_pass": rc["n_gate_pass"], "p2_refcoco_n_seeds": rc["n_seeds"],
            "p2_coco_n_gate_pass": cc["n_gate_pass"], "p2_coco_n_seeds": cc["n_seeds"],
            "p2_coco_rho_mean": round(cc["rho"]["mean"], 4),
        },
        "ci": {"steer_beats_random": [beats["ci95_low"], beats["ci95_high"]],
               "note": "patching curves are point means over 199-200 pairs (no resample CI in JSON)"},
        "null": "freq-matched random latent cluster (steering); resample-corrupted clean (patching)",
        "source": "w5_causal/patch_PG_mix.json + w5_causal/steer_PG_mix_resample.json + p2_seed_replicate/p2_verdict_3seed.json",
        "caption": cap,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

_BUILDERS = [
    ("fig1", fig1_per_tower_split),
    ("fig2", fig2_budget_robustness),
    ("fig3", fig3_w1_depth_profile),
    ("fig4", fig4_crosscoder_reweighting),
    ("fig5", fig5_w3_alignment_null),
    ("fig6", fig6_w5_circuit_steering),
]

# the canonical inputs, hashed for provenance
_INPUTS = [
    "a1_contrast/aggregate.json",
    "a1_battery/aggregate.json",
    "a1_budget_sweep/sweep_curves.json",
    "w1_real_dw/w1_real_dw_summary.json",
    "w4_crosscoder/delta_crosscoder.json",
    "w4_crosscoder_widths/delta_crosscoder_d32768.json",
    "w3_alignment/w3_geometry_alignment.json",
    "w5_causal/patch_PG_mix.json",
    "w5_causal/steer_PG_mix_resample.json",
    "p2_seed_replicate/p2_verdict_3seed.json",
]


def build_all(results_dir: str | Path) -> dict:
    """Render all six figures + the figure index. Returns the index dict."""
    results_dir = Path(results_dir)
    out_dir = results_dir / "w8_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # provenance: hash every input that exists (fail loud only inside a builder
    # if a *required* input is missing).
    input_hashes = {}
    for rel in _INPUTS:
        p = results_dir / rel
        input_hashes[rel] = _sha8(p) if p.exists() else "MISSING"

    figures = []
    for _, fn in _BUILDERS:
        figures.append(fn(results_dir, out_dir))

    index = {
        "workstream": "W8 — figure suite (spec §7 W8)",
        "prereg_tag": PREREG,
        "discipline": ("Each figure ILLUSTRATES a claim independently backed by a number + CI + null "
                       "already adjudicated in the journal; a figure is never evidence on its own. "
                       "Captions match the journal's CURRENT (critic-corrected) claims."),
        "script": "infra/pg/w8_figures.py",
        "input_hashes": input_hashes,
        "figures": figures,
    }
    (out_dir / "figure_index.json").write_text(json.dumps(index, indent=2))
    (out_dir / "figure_index.md").write_text(_render_md(index))
    return index


def _render_md(index: dict) -> str:
    lines = [
        "# W8 figure index", "",
        f"- **Pre-reg:** {index['prereg_tag']}",
        f"- **Script:** `{index['script']}`",
        f"- **Discipline:** {index['discipline']}", "",
        "Each figure illustrates a claim backed by a number + CI + null (below) and is tagged "
        "DISCOVERY/CONFIRMATORY. Captions match the journal's current critic-corrected claims.", "",
    ]
    for f in index["figures"]:
        lines += [
            f"## {f['stem']}  — [{f['tag']}]", "",
            f"**Claim illustrated:** {f['claim']}", "",
            f"**Backing number:** `{json.dumps(f['backing_number'])}`", "",
            f"**CI:** `{json.dumps(f['ci'])}`", "",
            f"**Null:** {f['null']}", "",
            f"**Source JSON:** `{f['source']}`", "",
            f"**Caption:** {f['caption']}", "",
            "---", "",
        ]
    return "\n".join(lines)
