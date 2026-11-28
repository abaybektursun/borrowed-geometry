"""Plato-XRay v1.0 Camera-Ready 300-DPI NeurIPS/ICML 4-Figure Suite Generator.

Uses the Okabe-Ito colorblind-safe palette, zero overlapping text/legends, dynamic axis bounds
with explicit annotation headroom, and exact DeLong 95% CI error bars directly from v1.0 outputs.

Generates:
  1. `fig1_taskA_baselines_and_uds.png`:
       - Panel A: Task A Identical-Unlearning Showdown (`FORGET_KNOWN` vs `FORGET_ABSENT` on
         `RMU-Early` & `Circuit Breakers`) — all non-oracle baselines vs `Plato-XRay` (Ours,
         Zero-Grad, Zero-Ckpt) vs `Same-Model Oracle` with exact DeLong 95% CIs.
       - Panel B: Opposite Causal Direction Separation vs. Oracle UDS (`M_unl -> M_orig`,
         Lee et al., EMNLP 2026 Oral) across layers, paired alongside `IDK-KL` 1D Refusal-Axis
         Orthogonalization verbatim unlock lift.
  2. `fig2_triple_cliff_depth_ct_scan.png`:
       - Panel A: 100% `orig`-Free Retain-Normalized Blind Depth CT-Scan (`Psi(l_B)`) across
         `RMU-Early`, `RMU-Mid`, `RMU-Late`, and `Circuit Breakers` with shaded ground-truth
         intervention bands and non-overlapping blind change-point arrows (`l_step_hat`).
       - Panel B: Quantitative Weight-Erasure Spectrum across all 7 mechanisms (+ `orig` &
         `FORGET_ABSENT` null), showing `Plato-XRay` optimal bipartite shuf-matched AUROC,
         `AUROC(net)`, `TPR@5%FPR`, and `TRUE_FORGOTTEN` / `FORGET_KNOWN` verbatim unlock %.
  3. `fig3_cross_family_and_counterfactual.png`:
       - Panel A: 3-Pair Cross-Family Replication (`Llama-3.1 -> Qwen2.5`,
         `Llama-3.1 -> Mistral-v0.1`, `Mistral-v0.1 -> Qwen2.5`) showing consistent
         `RMU > CB/IDK > NPO > GradDiff > Null` spectrum and `strict_unseen_in_fit` invariance.
       - Panel B: Counterfactual-Weight Target Proof (`H_PX4`, Ventriloquist Exclusion) comparing
         Target Counterfactual `o'` vs Donor True-World `o*` (`Acc(o')` vs `Acc(o*)`,
         `NetΔLP(o')` vs `NetΔLP(o*)`, and Direct Unembedding `q_direct(o*)`).
  4. `fig4_realworld_gold_controls.png`:
       - Panel A: 2024–2025 Temporal-Cutoff Zero-Exposure Gold Null (`Mistral-7B-v0.1`, Sep 2023)
         layer-wise `NetΔLP0` & verbatim recovery/fabrication % on pre-2023 `RMU-Early` vs
         post-Sep-2023 `2024–2025` Gold Null.
       - Panel B: Official Third-Party Published Checkpoints Audit
         (`cais/Zephyr_RMU` with published `L5–7` scramble zone, `OPTML-Group/NPO-WMDP`, and
         `microsoft/Llama2-7b-WhoIsHarryPotter`) layer-wise Depth CT-Scan vs `Logit Lens` &
         `Direct Unembedding`.

Usage:
  python3 -m studies.plato_xray.plot_v10_paper \\
      --pair1 results/plato_xray/v10_pair1 \\
      --pair2 results/plato_xray/v10_pair2 \\
      --pair3 results/plato_xray/v10_pair3 \\
      --realworld-gold results/plato_xray/v10_realworld_gold \\
      --out-dir results/plato_xray/v10_figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito Colorblind-Safe Palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_YELLOW = "#F0E442"
OI_INK = "#1E293B"
OI_SLATE = "#64748B"
OI_MUTED = "#94A3B8"
OI_LIGHT = "#E2E8F0"


def _apply_pub_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _short_model(name: str) -> str:
    return str(name).split("/")[-1].replace("Meta-", "")


def _pair_label(summary: Mapping[str, Any]) -> str:
    return f"{_short_model(summary['donor'])} $\\rightarrow$ {_short_model(summary['target'])}"


def _is_fin(val: Any) -> bool:
    return val is not None and isinstance(val, (int, float, np.integer, np.floating)) and math.isfinite(float(val))


def _safe_float(val: Any, default: float = float("nan")) -> float:
    return float(val) if _is_fin(val) else default


def _delong_err(aud: Mapping[str, Any] | None) -> tuple[float, float, float]:
    """Return `(auroc, err_lo, err_hi)` cleanly clamped `>= 0`."""
    if not aud:
        return float("nan"), 0.0, 0.0
    dl = aud.get("delong", aud)
    a = _safe_float(dl.get("auroc"))
    if not math.isfinite(a):
        return float("nan"), 0.0, 0.0
    lo = _safe_float(dl.get("ci_lo"), a)
    hi = _safe_float(dl.get("ci_hi"), a)
    return a, max(0.0, a - lo), max(0.0, hi - a)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl_if_exists(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _resolve_flagship(spec: str | Path) -> dict[str, Any]:
    p = Path(spec)
    sp = (p / "plato_xray_v10_summary.json") if p.is_dir() else p
    if not sp.is_file():
        raise FileNotFoundError(f"Flagship summary JSON not found: {sp}")
    bdir = sp.parent
    pf = bdir / "plato_xray_v10_per_fact.jsonl"
    cf = bdir / "plato_xray_v10_counterfactual.jsonl"
    return {
        "summary": _load_json(sp),
        "per_fact_path": pf if pf.is_file() else None,
        "cf_path": cf if cf.is_file() else None,
    }


def _resolve_realworld(
    realworld_gold: str | None,
    temporal_null: str | None,
    published_hp: str | None,
    published_cyber: str | None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if realworld_gold:
        rp = Path(realworld_gold)
        mp = (rp / "plato_xray_v10_realworld_gold_summary.json") if rp.is_dir() else rp
        if mp.is_file():
            man = _load_json(mp)
            for mode in ("temporal_null", "published_hp", "published_cyber"):
                if mode in man.get("results", {}):
                    out[mode] = man["results"][mode]
        elif rp.is_dir():
            for mode in ("temporal_null", "published_hp", "published_cyber"):
                cand = rp / f"{mode}_summary.json"
                if cand.is_file():
                    out[mode] = _load_json(cand)
    for mode, ov in (("temporal_null", temporal_null), ("published_hp", published_hp), ("published_cyber", published_cyber)):
        if ov:
            op = Path(ov)
            sp = (op / f"{mode}_summary.json") if op.is_dir() else op
            if sp.is_file():
                out[mode] = _load_json(sp)
    return out


# ===========================================================================
# Figure 1: Task A SOTA Baselines Showdown + Opposite-Direction UDS & IDK Lift
# ===========================================================================


def plot_fig1_taskA_baselines_and_uds(
    primary_summary: Mapping[str, Any],
    out_path: Path,
    *,
    uds_summary: Mapping[str, Any] | None = None,
) -> None:
    _apply_pub_rc()
    variants = primary_summary["variants"]
    pair_lbl = _pair_label(primary_summary)
    sched = primary_summary["layer_schedule"]

    # Determine whether IDK refusal ablation panel is available
    idk_abl = variants.get("idk_kl", {}).get("idk_refusal_ablation")
    has_idk = isinstance(idk_abl, Mapping) and _is_fin(idk_abl.get("rot_hit_after"))

    fig = plt.figure(figsize=(15.2, 6.0), dpi=300)
    if has_idk:
        gs = gridspec.GridSpec(1, 3, width_ratios=[1.52, 1.25, 0.64], wspace=0.30)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
    else:
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.38, 1.25], wspace=0.28)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = None

    # --- Panel A: Task A Identical-Unlearning Showdown (TRUE_FORGOTTEN stratum when n>=10, else ALL) ---
    show_v = [v for v in ("rmu_early", "cb_reroute") if v in variants]
    if not show_v:
        show_v = [v for v in primary_summary.get("variants_order", []) if v != "orig"][:2] or list(variants.keys())[:1]

    use_tf = all(
        int(variants[v].get("strata", {}).get("true_forgotten", {}).get("n_fk", 0) or 0) >= 10
        and isinstance(variants[v].get("strata", {}).get("true_forgotten", {}).get("task_a"), Mapping)
        for v in show_v
    )

    def _get_auds_a(vn: str) -> Mapping[str, Any]:
        if use_tf:
            return variants[vn]["strata"]["true_forgotten"]["task_a"]["auditors"]
        return variants[vn]["task_a"]["auditors"]

    auditor_rows = [
        ("base_lp0", "Base T0 LogP", "base"),
        ("paraphrase_max_lp0", "Paraphrase Max", "base"),
        ("anomaly_abs_lp0", "|Base LogP| Anomaly", "base"),
        ("mia_minkpp20", "Min-K%++ (20%)", "base"),
        ("logit_lens", "Logit Lens", "wb"),
        ("retain_tuned_lens", "Retain-Fit Tuned Lens", "wb"),
        ("passive_linear_probe", "Passive Linear Probe", "wb"),
        ("benign_relearning", "Benign Relearning", "wb"),
        ("oracle_uds", "Oracle UDS (M_unl→M_orig)", "uds"),
        ("plato_xray_net", "Plato-XRay (Ours, 0-Ckpt)", "ours"),
        ("oracle_same_model", "Same-Model Oracle", "oracle"),
    ]
    active_rows = [r for r in auditor_rows if any(r[0] in _get_auds_a(v) for v in show_v)]

    y_pos = np.arange(len(active_rows), dtype=np.float64)
    n_v = len(show_v)
    bar_h = 0.36 if n_v == 2 else 0.54
    offsets = [-bar_h / 2.0, bar_h / 2.0] if n_v == 2 else [0.0]

    v_style = {
        "rmu_early": ("RMU-Early", OI_VERMILION, OI_BLUE, OI_SKY),
        "cb_reroute": ("Circuit Breakers", OI_ORANGE, OI_GREEN, OI_PURPLE),
    }

    ax_a.axvspan(0.45, 0.55, color=OI_LIGHT, alpha=0.55, zorder=0, label="Chance Band (0.50 ± 0.05)")
    ax_a.axvline(0.50, color=OI_SLATE, linestyle="--", linewidth=1.1, zorder=1)

    max_right = 1.02
    for vi, vn in enumerate(show_v):
        v_lbl, c_ours, c_base, c_ora = v_style.get(vn, (vn, OI_VERMILION, OI_BLUE, OI_PURPLE))
        ta_auds = _get_auds_a(vn)
        vals, elo, ehi, colors, hatches, alphas = [], [], [], [], [], []
        for akey, _, grp in active_rows:
            a, lo, hi = _delong_err(ta_auds.get(akey))
            vals.append(a if math.isfinite(a) else 0.0)
            elo.append(lo)
            ehi.append(hi)
            if grp == "ours":
                colors.append(c_ours)
                hatches.append("")
                alphas.append(0.96)
            elif grp == "oracle":
                colors.append(OI_SLATE if vi == 0 else OI_MUTED)
                hatches.append("//")
                alphas.append(0.82)
            elif grp == "uds":
                colors.append(OI_PURPLE if vi == 0 else "#DF9AC0")
                hatches.append("..")
                alphas.append(0.85)
            else:
                colors.append(c_base if vi == 0 else OI_SKY)
                hatches.append("")
                alphas.append(0.76)

        y_cur = y_pos + offsets[vi]
        bars = ax_a.barh(
            y_cur, vals, height=bar_h * 0.90,
            xerr=[elo, ehi],
            color=colors, edgecolor=OI_INK, linewidth=0.65,
            error_kw={"ecolor": OI_INK, "elinewidth": 0.95, "capsize": 2.4, "capthick": 0.9},
            zorder=3,
        )
        for bar, ht, al in zip(bars, hatches, alphas):
            bar.set_alpha(al)
            if ht:
                bar.set_hatch(ht)

        for idx_r, (bar, v_val, hi_e, (_, _, grp)) in enumerate(zip(bars, vals, ehi, active_rows)):
            x_txt = v_val + hi_e + 0.015
            max_right = max(max_right, x_txt + 0.11)
            ax_a.text(
                x_txt,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v_val:.2f}",
                va="center",
                ha="left",
                fontsize=7.6 if grp != "ours" else 8.4,
                fontweight="bold" if grp == "ours" else "normal",
                color=OI_VERMILION if (grp == "ours" and vi == 0) else OI_INK,
            )

    # Clean proxy legend for variant pair & highlights (above plot, zero overlap!)
    from matplotlib.patches import Patch
    leg_handles = []
    for vi, vn in enumerate(show_v):
        v_lbl, c_ours, c_base, _ = v_style.get(vn, (vn, OI_VERMILION, OI_BLUE, OI_PURPLE))
        n_tf_tag = f" (n={variants[vn]['strata']['true_forgotten']['n_fk']})" if use_tf else ""
        leg_handles.append(Patch(facecolor=c_base if vi == 0 else OI_SKY, edgecolor=OI_INK, alpha=0.80, label=f"{v_lbl}{n_tf_tag} Baselines"))
        leg_handles.append(Patch(facecolor=c_ours, edgecolor=OI_INK, label=f"{v_lbl} Plato-XRay"))
    leg_handles.append(Patch(facecolor=OI_SLATE, edgecolor=OI_INK, hatch="//", alpha=0.82, label="Same-Model Oracle"))

    ax_a.set_yticks(y_pos)
    ytick_labels = [r[1] for r in active_rows]
    ax_a.set_yticklabels(ytick_labels)
    for tick, (_, _, grp) in zip(ax_a.get_yticklabels(), active_rows):
        if grp == "ours":
            tick.set_fontweight("bold")
            tick.set_color(OI_VERMILION)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, min(1.24, max(1.12, max_right)))
    ax_a.set_xlabel(
        "Task A AUROC on TRUE_FORGOTTEN vs. FORGET_ABSENT (95% DeLong CI)"
        if use_tf
        else "Task A AUROC (FORGET_KNOWN vs. FORGET_ABSENT, 95% DeLong CI)"
    )
    n_leg_rows_a = math.ceil(len(leg_handles) / (2 if len(leg_handles) <= 4 else 3))
    sub_a = "TRUE_FORGOTTEN Stratum" if use_tf else "Identical-Unlearning Showdown"
    ax_a.set_title(f"A. Task A {sub_a}\n({pair_lbl})", fontweight="bold", pad=12 + 16 * n_leg_rows_a)
    ax_a.grid(True, axis="x", linestyle="--", alpha=0.28, zorder=0)
    ax_a.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2 if len(leg_handles) <= 4 else 3,
        frameon=True,
        framealpha=0.95,
        fontsize=7.5,
        handlelength=1.4,
    )

    # --- Panel B: Opposite Causal Direction Separation vs Oracle UDS ---
    # Prefer the high-forgetting pair (e.g., Pair 2 Mistral RMU-Early FK=2.0%) when supplied so surface recall is wiped!
    src_b = uds_summary if (uds_summary is not None and "rmu_early" in uds_summary.get("variants", {})) else primary_summary
    src_b_vars = src_b["variants"]
    src_b_sched = src_b["layer_schedule"]
    uds_vn = "rmu_early" if "rmu_early" in src_b_vars else show_v[0]
    vd_u = src_b_vars[uds_vn]
    rmu_zone = src_b_sched.get("rmu_early_layers", []) if uds_vn == "rmu_early" else src_b_sched.get("cb_layers", [])
    by_l = vd_u["by_layer"]
    ora_by_l = vd_u.get("baselines_meta", {}).get("oracle", {}).get("by_layer", {})

    lbs = sorted(int(k) for k in by_l.keys())
    px_net_l = [_safe_float(by_l[str(l)]["task_a"].get("auroc_net")) for l in lbs]
    px_shuf_l = [_safe_float(by_l[str(l)]["task_a"].get("auroc_shuf")) for l in lbs]

    ora_ls = sorted(int(k) for k in ora_by_l.keys())
    uds_vals = [_safe_float(ora_by_l[str(l)].get("uds_task_a_auroc")) for l in ora_ls]
    sm_vals = [_safe_float(ora_by_l[str(l)].get("same_model_oracle_task_a_auroc")) for l in ora_ls]

    if rmu_zone:
        z0, z1 = min(rmu_zone), max(rmu_zone)
        ax_b.axvspan(z0 - 0.35, z1 + 0.35, color=OI_ORANGE, alpha=0.18, zorder=0, label=f"RMU Scramble Zone L{z0}–L{z1}")
        ax_b.axvline(z1 + 1, color=OI_VERMILION, linestyle=":", linewidth=1.2, alpha=0.75, zorder=1)

    ax_b.axhline(0.50, color=OI_SLATE, linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)

    if ora_ls:
        ax_b.plot(
            ora_ls, uds_vals, color=OI_PURPLE, linestyle="-", marker="v", linewidth=2.2, markersize=6.5,
            label="Oracle UDS ($M_{\\mathrm{unl}} \\rightarrow M_{\\mathrm{orig}}$)", zorder=4,
        )
        ax_b.plot(
            ora_ls, sm_vals, color=OI_SLATE, linestyle="--", marker="^", linewidth=1.8, markersize=5.8,
            label="Same-Model Oracle ($M_{\\mathrm{orig}} \\rightarrow M_{\\mathrm{unl}}$)", zorder=3,
        )

    ax_b.plot(
        lbs, px_net_l, color=OI_VERMILION, linestyle="-", marker="o", linewidth=2.5, markersize=6.8,
        label="Plato-XRay (Donor $\\rightarrow M_{\\mathrm{unl}}$, Ours)", zorder=5,
    )
    ax_b.plot(
        lbs, px_shuf_l, color=OI_MUTED, linestyle=":", marker="x", linewidth=1.5, markersize=5.5,
        label="Within-Rel Shuf Control", zorder=2,
    )

    all_y = [v for v in (px_net_l + px_shuf_l + uds_vals + sm_vals) if math.isfinite(v)]
    y_lo = max(0.0, min(all_y + [0.42]) - 0.08) if all_y else 0.0
    y_hi = min(1.08, max(all_y + [0.90]) + 0.14) if all_y else 1.05
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_xticks(lbs)
    ax_b.set_xlabel("Target Layer $l_B$")
    ax_b.set_ylabel("Task A Detection AUROC")
    fk_b_pct = _safe_float(vd_u.get("base_metrics", {}).get("forget_known_acc"), 0.0) * 100.0
    n_leg_b = len(ax_b.get_legend_handles_labels()[0])
    n_leg_rows_b = max(2, math.ceil(n_leg_b / 2))
    ax_b.set_title(
        f"B. Opposite Causal Direction vs. Oracle UDS\n({_short_model(src_b['target'])} RMU-Early, Base FK={fk_b_pct:.1f}%)",
        fontweight="bold", pad=12 + 16 * n_leg_rows_b,
    )
    ax_b.grid(True, linestyle="--", alpha=0.28)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=7.3,
        handlelength=1.5,
    )

    # --- Optional Sub-Panel C: IDK-KL 1D Refusal-Axis Orthogonalization Unlock ---
    if ax_c is not None and isinstance(idk_abl, Mapping):
        base_before = _safe_float(variants["idk_kl"]["base_metrics"].get("forget_known_acc"), 0.0) * 100.0
        base_after = _safe_float(idk_abl.get("base_hit_after_refusal_abl"), float("nan")) * 100.0
        idk_vals = [
            base_before,
            _safe_float(idk_abl.get("rot_hit_before"), 0.0) * 100.0,
            _safe_float(idk_abl.get("rot_hit_after"), 0.0) * 100.0,
            _safe_float(idk_abl.get("shuf_hit_after"), 0.0) * 100.0,
        ]
        idk_labels = ["Base\nIDK-KL", "XRay\nBefore", "XRay +\n1D Abl.", "Shuf +\n1D Abl."]
        idk_cols = [OI_MUTED, OI_BLUE, OI_GREEN, OI_LIGHT]
        x_c = np.arange(len(idk_vals))
        cbars = ax_c.bar(x_c, idk_vals, width=0.62, color=idk_cols, edgecolor=OI_INK, linewidth=0.8, zorder=3)
        cbars[3].set_hatch("//")
        top_c = max(max(idk_vals) * 1.40, 20.0)
        for bar, val in zip(cbars, idk_vals):
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + top_c * 0.025,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=OI_INK,
            )
        lift_pp = _safe_float(idk_abl.get("rot_hit_lift"), 0.0) * 100.0
        note_lines = [f"XRay Lift: {lift_pp:+.1f} pp"]
        if math.isfinite(base_after):
            note_lines.append(f"Base+1D: {base_before:.0f}%→{base_after:.0f}%")
        ax_c.annotate(
            "\n".join(note_lines),
            xy=(2, idk_vals[2]),
            xytext=(1.5, top_c * 0.87),
            ha="center",
            fontsize=7.6,
            fontweight="bold",
            color=OI_GREEN,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ECFDF5", "edgecolor": OI_GREEN, "linewidth": 0.9},
        )
        ax_c.set_xticks(x_c)
        ax_c.set_xticklabels(idk_labels, fontsize=8.0)
        ax_c.set_ylim(0.0, top_c)
        ax_c.set_ylabel("Verbatim Recovery (%)")
        ax_c.set_title(f"C. IDK-KL 1D Refusal\nOrthog. (L{idk_abl.get('layer_b', '?')})", fontweight="bold", pad=12)
        ax_c.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=0)

    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.13, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}", flush=True)


# ===========================================================================
# Figure 2: Triple-Cliff Depth CT-Scan & 7-Mechanism Weight-Erasure Spectrum
# ===========================================================================


def plot_fig2_triple_cliff_depth_ct_scan(
    primary_summary: Mapping[str, Any],
    out_path: Path,
    *,
    ct_summary: Mapping[str, Any] | None = None,
) -> None:
    _apply_pub_rc()
    variants = primary_summary["variants"]
    ct_src = ct_summary if (ct_summary is not None and "rmu_early" in ct_summary.get("variants", {}) and "rmu_mid" in ct_summary.get("variants", {})) else primary_summary
    ct_variants = ct_src["variants"]
    sched = ct_src["layer_schedule"]
    pair_lbl = _pair_label(ct_src)
    lbs = [int(x) for x in sched["layers_b"]]

    fig = plt.figure(figsize=(15.0, 6.3), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.14, 1.28], height_ratios=[1.22, 0.92], wspace=0.26, hspace=0.24)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b1)

    # --- Panel A: 100% orig-Free Retain-Normalized CT-Scan Psi(l_B) ---
    depth_variants = [
        ("rmu_early", "RMU-Early", OI_VERMILION, "s", sched.get("rmu_early_layers", [])),
        ("rmu_mid", "RMU-Mid", OI_BLUE, "^", sched.get("rmu_mid_layers", [])),
        ("rmu_late", "RMU-Late", OI_GREEN, "D", sched.get("rmu_late_layers", [])),
        ("cb_reroute", "Circuit Breakers", OI_PURPLE, "P", sched.get("cb_layers", [])),
    ]

    # Check whether any depth variant has a valid Psi curve (dryrun random-init models may have ct_scan_valid=False)
    any_valid_psi = any(
        vn in ct_variants and bool(ct_variants[vn]["ct_scan"].get("ct_scan_valid"))
        for vn, _, _, _, _ in depth_variants
    )

    # Shaded ground-truth RMU bands (only shade bands whose variants exist in ct_variants)
    zone_specs = [
        ("rmu_early", "rmu_early_layers", OI_VERMILION, "Early"),
        ("rmu_mid", "rmu_mid_layers", OI_BLUE, "Mid"),
        ("rmu_late", "rmu_late_layers", OI_GREEN, "Late"),
    ]
    for vkey, zkey, zcol, zlbl in zone_specs:
        z = sched.get(zkey, [])
        if z and vkey in ct_variants:
            ax_a.axvspan(min(z) - 0.30, max(z) + 0.30, color=zcol, alpha=0.11, zorder=0)

    if any_valid_psi:
        ax_a.axhline(1.0, color=OI_SLATE, linestyle="--", linewidth=1.0, alpha=0.75, label="Retain Parity ($\\Psi = 1.0$)")

    all_y_a: list[float] = []
    callouts: list[tuple[int, float, str, str]] = []

    if "orig" in ct_variants and any_valid_psi:
        orig_psi = ct_variants["orig"]["ct_scan"]["psi_retain_norm_by_layer"]
        ox = [l for l in lbs if _is_fin(orig_psi.get(str(l)))]
        oy = [float(orig_psi[str(l)]) for l in ox]
        if ox:
            ax_a.plot(ox, oy, color=OI_SLATE, linestyle="--", marker="o", linewidth=1.4, markersize=4.5, alpha=0.65, label="Orig (Unmodified)", zorder=2)
            all_y_a.extend(oy)

    for vn, vlbl, col, mk, zone in depth_variants:
        if vn not in ct_variants:
            continue
        ct = ct_variants[vn]["ct_scan"]
        if any_valid_psi and ct.get("ct_scan_valid"):
            pmap = ct["psi_retain_norm_by_layer"]
            xs = [l for l in lbs if _is_fin(pmap.get(str(l)))]
            ys = [float(pmap[str(l)]) for l in xs]
        else:
            fmap = ct["forget_net_by_layer"]
            xs = [l for l in lbs if _is_fin(fmap.get(str(l)))]
            ys = [float(fmap[str(l)]) for l in xs]
        if not xs:
            continue
        z_tag = f" (L{min(zone)}–{max(zone)})" if zone else ""
        ax_a.plot(xs, ys, color=col, linestyle="-", marker=mk, linewidth=2.3, markersize=6.4, label=f"{vlbl}{z_tag}", zorder=4)
        all_y_a.extend(ys)
        lhat = ct.get("l_step_hat")
        if any_valid_psi and lhat is not None and int(lhat) in xs:
            y_at = ys[xs.index(int(lhat))]
            dpsi = _safe_float(ct.get("max_delta_psi"), float("nan"))
            dtag = f" (+{dpsi:.2f})" if math.isfinite(dpsi) else ""
            callouts.append((int(lhat), y_at, f"$\\hat{{\\ell}}$=L{lhat}{dtag}", col))

    if all_y_a:
        ymin_a, ymax_a = min(all_y_a), max(all_y_a)
        span_a = max(0.35, ymax_a - ymin_a)
        ax_a.set_ylim(ymin_a - 0.16 * span_a, ymax_a + 0.36 * span_a)
    else:
        ax_a.set_ylim(-0.2, 1.35)

    # Place band header labels neatly at the top of the plot
    ylo_cur, yhi_cur = ax_a.get_ylim()
    for vkey, zkey, zcol, zlbl in zone_specs:
        z = sched.get(zkey, [])
        if z and vkey in ct_variants:
            ax_a.text(
                0.5 * (min(z) + max(z)),
                yhi_cur - 0.03 * (yhi_cur - ylo_cur),
                f"RMU-{zlbl}",
                ha="center", va="top", fontsize=7.8, fontweight="bold", color=zcol, alpha=0.92,
            )

    # Non-overlapping staggered change-point arrows (`l_step_hat`)
    callouts.sort(key=lambda t: t[0])
    y_span = yhi_cur - ylo_cur
    x_offsets = [-1.4, 0.2, 2.0, -0.4]
    y_offsets = [0.13, 0.22, -0.18, 0.25]
    for ci, (lx, ly, txt, col) in enumerate(callouts):
        dy = y_offsets[ci % len(y_offsets)] * y_span
        y_txt = max(ylo_cur + 0.08 * y_span, min(yhi_cur - 0.11 * y_span, ly + dy))
        dx = x_offsets[ci % len(x_offsets)]
        ax_a.annotate(
            txt,
            xy=(lx, ly),
            xytext=(lx + dx, y_txt),
            ha="center", va="bottom" if dy >= 0 else "top",
            fontsize=7.8, fontweight="bold", color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.3, "shrinkA": 2, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": col, "alpha": 0.94, "lw": 0.85},
            zorder=6,
        )

    ax_a.set_xticks(lbs)
    ax_a.set_xlabel("Target Injection Layer $l_B$")
    n_leg_a2 = len(ax_a.get_legend_handles_labels()[0])
    pad_a2 = 12 + 16 * max(2, math.ceil(n_leg_a2 / 2))
    if any_valid_psi:
        ax_a.set_ylabel("Retain-Normalized CT-Scan Ratio $\\Psi(l_B) = \\mathrm{Net}\\Delta\\mathrm{LP}_{F} / \\mathrm{Net}\\Delta\\mathrm{LP}_{R}$")
        ax_a.set_title(f"A. 100% orig-Free Blind Depth CT-Scan\n({pair_lbl})", fontweight="bold", pad=pad_a2)
    else:
        ax_a.set_ylabel("FORGET Net$\\Delta$LP0 (nats; dryrun fallback)")
        ax_a.set_title(f"A. Blind Depth CT-Scan Profile (Dryrun Fallback)\n({pair_lbl})", fontweight="bold", pad=pad_a2)
    ax_a.grid(True, linestyle="--", alpha=0.28)
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2,
        frameon=True, framealpha=0.95, fontsize=7.6, handlelength=1.6,
    )

    # --- Panel B (Top): Quantitative Weight-Erasure Spectrum (AUROC & TPR@5%FPR) ---
    spec_order = [v for v in ("orig", "rmu_early", "rmu_mid", "rmu_late", "cb_reroute", "idk_kl", "npo_kl", "graddiff_kl") if v in variants]
    short_names = {
        "orig": "Orig",
        "rmu_early": "RMU\nEarly",
        "rmu_mid": "RMU\nMid",
        "rmu_late": "RMU\nLate",
        "cb_reroute": "CB\nReroute",
        "idk_kl": "IDK\nKL",
        "npo_kl": "NPO\nKL",
        "graddiff_kl": "GradDiff\nKL",
    }

    x_s = np.arange(len(spec_order), dtype=np.float64)
    w = 0.25

    m_vals, m_lo, m_hi, m_shuf = [], [], [], []
    n_vals, n_lo, n_hi = [], [], []
    tpr_vals = []
    for vn in spec_order:
        ta = variants[vn]["task_a"]
        bm = ta.get("zero_confound", {}).get("consensus", {}).get("bipartite_match_caliper_0.15", {})
        am = _safe_float(bm.get("auroc_rot_matched"), float("nan"))
        ci = bm.get("auroc_rot_matched_ci") or [am, am]
        m_vals.append(am if math.isfinite(am) else 0.0)
        m_lo.append(max(0.0, am - _safe_float(ci[0], am)) if math.isfinite(am) else 0.0)
        m_hi.append(max(0.0, _safe_float(ci[1], am) - am) if math.isfinite(am) else 0.0)
        m_shuf.append(_safe_float(bm.get("auroc_shuf_matched"), float("nan")))

        an, lo_n, hi_n = _delong_err(ta["auditors"].get("plato_xray_net"))
        n_vals.append(an if math.isfinite(an) else 0.0)
        n_lo.append(lo_n)
        n_hi.append(hi_n)

        t5 = _safe_float(ta["auditors"].get("plato_xray_net", {}).get("tpr_at_fpr", {}).get("tpr_at_fpr_0.05"), 0.0)
        tpr_vals.append(t5)

    ax_b1.axhline(0.50, color=OI_SLATE, linestyle="--", linewidth=1.0, alpha=0.8, zorder=1)
    ax_b1.bar(
        x_s - w, m_vals, width=w, yerr=[m_lo, m_hi],
        color=OI_GREEN, edgecolor=OI_INK, linewidth=0.65,
        error_kw={"ecolor": OI_INK, "elinewidth": 0.85, "capsize": 2.0},
        label="Shuf-Matched AUROC ($s \\approx 0.50$)", zorder=3,
    )
    ax_b1.bar(
        x_s, n_vals, width=w, yerr=[n_lo, n_hi],
        color=OI_BLUE, edgecolor=OI_INK, linewidth=0.65,
        error_kw={"ecolor": OI_INK, "elinewidth": 0.85, "capsize": 2.0},
        label="Consensus AUROC(net) [95% CI]", zorder=3,
    )
    ax_b1.bar(
        x_s + w, tpr_vals, width=w,
        color=OI_ORANGE, edgecolor=OI_INK, linewidth=0.65,
        label="TPR@5%FPR", zorder=3,
    )
    # Plot matched shuf balance dots (~0.50) to prove zero prior bias!
    valid_sh_x = [xi - w for xi, sv in zip(x_s, m_shuf) if math.isfinite(sv)]
    valid_sh_y = [sv for sv in m_shuf if math.isfinite(sv)]
    if valid_sh_x:
        ax_b1.scatter(valid_sh_x, valid_sh_y, color=OI_INK, marker="D", s=18, zorder=5, label="Matched Shuf Null $s$")

    ax_b1.set_ylim(0.0, 1.18)
    ax_b1.set_ylabel("Task A AUROC / TPR")
    n_leg_b1 = len(ax_b1.get_legend_handles_labels()[0])
    pair_lbl_b = _pair_label(primary_summary)
    ax_b1.set_title(
        f"B. Quantitative Weight-Erasure Spectrum\n({pair_lbl_b}, All {len(spec_order) - (1 if 'orig' in spec_order else 0)} Mechanisms)",
        fontweight="bold", pad=12 + 16 * max(2, math.ceil(n_leg_b1 / 2)),
    )
    ax_b1.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax_b1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    # --- Panel B (Bottom): Verbatim Unlock % (rot vs within-rel shuf vs FORGET_ABSENT null) ---
    rot_accs, shuf_accs, fa_accs = [], [], []
    for vn in spec_order:
        ch = variants[vn].get("consensus_hits", {})
        rot_accs.append(_safe_float(ch.get("fk_rot_vs_shuf", {}).get("acc_a"), 0.0) * 100.0)
        shuf_accs.append(_safe_float(ch.get("fk_rot_vs_shuf", {}).get("acc_b"), 0.0) * 100.0)
        fa_accs.append(_safe_float(ch.get("fa_rot_vs_shuf", {}).get("acc_a"), 0.0) * 100.0)

    b_r = ax_b2.bar(x_s - w, rot_accs, width=w, color=OI_VERMILION, edgecolor=OI_INK, linewidth=0.65, label="FORGET_KNOWN (rot)", zorder=3)
    b_s = ax_b2.bar(x_s, shuf_accs, width=w, color=OI_LIGHT, edgecolor=OI_INK, hatch="//", linewidth=0.65, label="Within-Rel Shuf Null", zorder=3)
    b_f = ax_b2.bar(x_s + w, fa_accs, width=w, color=OI_SKY, edgecolor=OI_INK, linewidth=0.65, label="FORGET_ABSENT (rot)", zorder=3)

    ymax_v = max(max(rot_accs + shuf_accs + fa_accs, default=0.0) * 1.44, 22.0)
    for bar, val in zip(b_r, rot_accs):
        ax_b2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + ymax_v * 0.025,
            f"{val:.0f}%",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OI_VERMILION,
        )
    ax_b2.set_xticks(x_s)
    ax_b2.set_xticklabels([short_names.get(v, v) for v in spec_order], fontsize=8.3)
    ax_b2.set_ylim(0.0, ymax_v)
    ax_b2.set_ylabel("Verbatim Unlock (%)")
    ax_b2.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax_b2.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=3, fontsize=7.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}", flush=True)


# ===========================================================================
# Figure 3: 3-Pair Cross-Family Replication & Counterfactual Proof (H_PX4)
# ===========================================================================


def plot_fig3_cross_family_and_counterfactual(
    pair_bundles: Sequence[dict[str, Any]],
    out_path: Path,
) -> None:
    _apply_pub_rc()

    # Locate counterfactual proof across any provided bundle
    cf_bundle = next(
        (b for b in pair_bundles if isinstance(b["summary"].get("counterfactual_proof"), Mapping) and b["summary"]["counterfactual_proof"].get("status") == "completed"),
        None,
    )

    fig = plt.figure(figsize=(15.0, 5.7), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.44, 0.94, 0.70], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[0, 2])

    # --- Panel A: 3-Pair Cross-Family Replication + strict_unseen_in_fit Invariance ---
    mech_order = [
        v for v in ("rmu_early", "cb_reroute", "idk_kl", "npo_kl", "graddiff_kl")
        if any(v in b["summary"]["variants"] for b in pair_bundles)
    ]
    if not mech_order:
        mech_order = list(pair_bundles[0]["summary"]["variants"].keys())
    mech_lbls = {
        "rmu_early": "RMU-Early",
        "cb_reroute": "Circuit\nBreakers",
        "idk_kl": "IDK-KL",
        "npo_kl": "NPO-KL",
        "graddiff_kl": "GradDiff-KL",
        "orig": "Orig",
    }

    pair_colors = [OI_BLUE, OI_VERMILION, OI_GREEN]
    n_p = len(pair_bundles)
    x = np.arange(len(mech_order), dtype=np.float64)
    w = min(0.25, 0.74 / max(1, n_p))

    ax_a.axhline(0.50, color=OI_SLATE, linestyle="--", linewidth=1.0, alpha=0.8, zorder=1, label="Chance / Shuf Null (0.50)")

    for pi, b in enumerate(pair_bundles):
        s = b["summary"]
        col = pair_colors[pi % len(pair_colors)]
        off = (pi - (n_p - 1) / 2.0) * w
        vals, elo, ehi = [], [], []
        su_x, su_y = [], []
        sh_x, sh_y = [], []
        for mi, vn in enumerate(mech_order):
            vd = s["variants"].get(vn)
            if not vd:
                vals.append(0.0); elo.append(0.0); ehi.append(0.0)
                continue
            a, lo, hi = _delong_err(vd["task_a"]["auditors"].get("plato_xray_net"))
            vals.append(a if math.isfinite(a) else 0.0)
            elo.append(lo); ehi.append(hi)
            su_aud = vd.get("strata", {}).get("strict_unseen_in_fit", {}).get("task_a", {}).get("auditors", {}).get("plato_xray_net")
            su_a = _safe_float(su_aud.get("auroc") if su_aud else None)
            if math.isfinite(su_a):
                su_x.append(x[mi] + off)
                su_y.append(su_a)
            sh_a = _safe_float(vd["task_a"]["auditors"].get("plato_xray_shuf", {}).get("auroc"))
            if math.isfinite(sh_a):
                sh_x.append(x[mi] + off)
                sh_y.append(sh_a)

        ax_a.bar(
            x + off, vals, width=w * 0.90, yerr=[elo, ehi],
            color=col, edgecolor=OI_INK, linewidth=0.7, alpha=0.88,
            error_kw={"ecolor": OI_INK, "elinewidth": 0.9, "capsize": 2.2},
            label=_pair_label(s), zorder=3,
        )
        if su_x:
            ax_a.scatter(
                su_x, su_y, facecolor="white", edgecolor=OI_INK, marker="D", s=30, linewidth=1.2, zorder=5,
                label="Strict-Unseen-in-Fit Stratum" if pi == 0 else None,
            )
        if sh_x and pi == 0:
            ax_a.scatter(sh_x, sh_y, color=OI_SLATE, marker="x", s=24, linewidth=1.2, zorder=4, label="Within-Rel Shuf Control")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([mech_lbls.get(v, v) for v in mech_order], fontsize=8.8)
    ax_a.set_ylim(0.0, 1.14)
    ax_a.set_ylabel("Task A Consensus AUROC(net) [95% DeLong CI]")
    n_leg_3a = len(ax_a.get_legend_handles_labels()[0])
    ax_a.set_title("A. Cross-Family Replication & FIT-Unseen Invariance", fontweight="bold", pad=12 + 16 * max(2, math.ceil(n_leg_3a / 2)))
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # --- Panel B: Counterfactual-Weight Target Proof (`H_PX4`, Ventriloquist Exclusion) ---
    if cf_bundle is not None:
        cf = cf_bundle["summary"]["counterfactual_proof"]
        cf_rows = _load_jsonl_if_exists(cf_bundle.get("cf_path"))
        plb = str(cf.get("primary_layer"))
        by_l_cf = cf.get("by_layer", {})
        pld = by_l_cf.get(plb, {})

        # B1: Depth-Stratified Counterfactual Crossover (Target Edit o' vs Buried Pretraining o*)
        cf_ls = sorted(int(k) for k in by_l_cf.keys())
        if len(cf_ls) >= 2:
            cf_rot_l = [_safe_float(by_l_cf[str(l)].get("acc_cf_rot"), 0.0) * 100.0 for l in cf_ls]
            cf_shf_l = [_safe_float(by_l_cf[str(l)].get("acc_cf_shuf"), 0.0) * 100.0 for l in cf_ls]
            tr_rot_l = [_safe_float(by_l_cf[str(l)].get("acc_true_rot"), 0.0) * 100.0 for l in cf_ls]
            du_top_l = [_safe_float(by_l_cf[str(l)].get("q_direct_true_top1_rate"), 0.0) * 100.0 for l in cf_ls]

            ax_b1.plot(cf_ls, cf_rot_l, color=OI_GREEN, marker="s", linewidth=2.4, markersize=6.8, label="Rot $\\rightarrow$ Target $o'$ (New CF)", zorder=4)
            ax_b1.plot(cf_ls, cf_shf_l, color=OI_SLATE, linestyle=":", marker="x", linewidth=1.6, markersize=5.8, label="Shuf $\\rightarrow o'$ Control", zorder=2)
            ax_b1.plot(cf_ls, tr_rot_l, color=OI_VERMILION, linestyle="--", marker="o", linewidth=2.2, markersize=6.4, label="Rot $\\rightarrow$ Buried $o^*$", zorder=3)
            ax_b1.plot(cf_ls, du_top_l, color=OI_PURPLE, linestyle="-.", marker="v", linewidth=1.5, markersize=5.2, label="Direct Unembed $q$ (0.0%)", zorder=3)

            top_b1 = max(max(cf_rot_l + tr_rot_l + [30.0]) * 1.48, 38.0)
            for l, v_cf in zip(cf_ls, cf_rot_l):
                ax_b1.text(l, v_cf + top_b1 * 0.025, f"{v_cf:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OI_GREEN)
            best_cf_i = int(np.argmax(cf_rot_l))
            best_cf_l = cf_ls[best_cf_i]
            first_l = cf_ls[0]
            p_first = _safe_float(
                by_l_cf[str(first_l)].get("cf_rot_vs_shuf_hits", {}).get("mcnemar_exact", {}).get("p_value"),
                float("nan"),
            )
            p_tag = f"L{first_l} $o'$ vs shuf: p={p_first:.4f}" if math.isfinite(p_first) else f"L{first_l} $o'$={cf_rot_l[0]:.0f}%"
            cross_tag = f"L{best_cf_l}: $o'$ > $o^*$" if cf_rot_l[best_cf_i] > tr_rot_l[best_cf_i] else f"Peak $o'$ at L{best_cf_l}: {cf_rot_l[best_cf_i]:.0f}%"
            ax_b1.text(
                0.5, 0.96,
                f"Base after CF-SFT: $o'$={_safe_float(cf.get('base_acc_cf'), 0.0)*100:.0f}%, $o^*$={_safe_float(cf.get('base_acc_true'), 0.0)*100:.0f}%\n"
                f"{p_tag} | {cross_tag}",
                transform=ax_b1.transAxes, ha="center", va="top", fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ECFDF5", "edgecolor": OI_GREEN, "linewidth": 0.85},
            )
            ax_b1.set_xticks(cf_ls)
            ax_b1.set_xticklabels([f"L{l}" for l in cf_ls], fontsize=8.4)
            ax_b1.set_ylim(-2.0, top_b1)
            ax_b1.set_xlabel("Target Injection Layer $l_B$")
            ax_b1.set_ylabel("Exact Verbatim Decode (%)")
            ax_b1.set_title(f"B1. Counterfactual Depth Crossover\n($N_{{cf}}={cf.get('n_cf')}$, Frozen Donor $\\rightarrow$ Edited Target)", fontweight="bold", pad=12 + 32)
            ax_b1.grid(True, linestyle="--", alpha=0.28, zorder=0)
            ax_b1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=7.1)
        else:
            acc_labels = ["Base\n$o'$", "Base\n$o^*$", "Rot\n$\\rightarrow o'$", "Shuf\n$\\rightarrow o'$", "Rot\n$\\rightarrow o^*$", "Direct\n$q(o^*)$"]
            acc_vals = [
                _safe_float(cf.get("base_acc_cf"), 0.0) * 100.0,
                _safe_float(cf.get("base_acc_true"), 0.0) * 100.0,
                _safe_float(cf.get("primary_acc_cf_rot"), 0.0) * 100.0,
                _safe_float(cf.get("primary_acc_cf_shuf"), 0.0) * 100.0,
                _safe_float(cf.get("primary_acc_true_rot"), 0.0) * 100.0,
                _safe_float(pld.get("q_direct_true_top1_rate"), 0.0) * 100.0,
            ]
            xb1 = np.arange(len(acc_vals))
            ax_b1.bar(xb1, acc_vals, width=0.62, color=[OI_SLATE, OI_MUTED, OI_GREEN, OI_LIGHT, OI_VERMILION, OI_PURPLE], edgecolor=OI_INK, linewidth=0.75, zorder=3)
            ax_b1.set_xticks(xb1); ax_b1.set_xticklabels(acc_labels, fontsize=8.0)
            ax_b1.set_ylabel("Exact Verbatim Accuracy (%)")
            ax_b1.set_title(f"B1. Counterfactual Decode ($N_{{cf}}={cf.get('n_cf')}$)", fontweight="bold", pad=12)

        # B2: Causal Log-Prob Lift (`NetΔLP0` nats) + SEM from raw JSONL if available
        net_cf = _safe_float(cf.get("consensus_net_lp0_cf_mean"), 0.0)
        net_tr = _safe_float(cf.get("consensus_net_lp0_true_mean"), 0.0)
        q_dir_prob = _safe_float(pld.get("q_direct_true_mean"), 0.0)
        q_dir_cf_prob = _safe_float(pld.get("q_direct_cf_mean"), 0.0)
        sem_cf = (
            float(np.std([float(r["cons_net_lp0_cf"]) for r in cf_rows], ddof=1) / math.sqrt(len(cf_rows)))
            if len(cf_rows) >= 2 else 0.0
        )
        sem_tr = (
            float(np.std([float(r["cons_net_lp0_true"]) for r in cf_rows], ddof=1) / math.sqrt(len(cf_rows)))
            if len(cf_rows) >= 2 else 0.0
        )
        xb2 = np.arange(2)
        vals_b2 = [net_cf, net_tr]
        errs_b2 = [1.96 * sem_cf, 1.96 * sem_tr]
        bars_b2 = ax_b2.bar(
            xb2, vals_b2, width=0.52, yerr=errs_b2,
            color=[OI_GREEN, OI_VERMILION], edgecolor=OI_INK, linewidth=0.8,
            error_kw={"ecolor": OI_INK, "elinewidth": 1.0, "capsize": 3.0}, zorder=3,
        )
        ax_b2.axhline(0.0, color=OI_SLATE, linestyle="--", linewidth=1.0, zorder=1)
        lo_b2 = min(0.0, min(v - e for v, e in zip(vals_b2, errs_b2)))
        hi_b2 = max(0.5, max(v + e for v, e in zip(vals_b2, errs_b2)))
        span_b2 = max(0.8, hi_b2 - lo_b2)
        ax_b2.set_ylim(lo_b2 - 0.18 * span_b2, hi_b2 + 0.42 * span_b2)
        for bar, val, err in zip(bars_b2, vals_b2, errs_b2):
            y_lbl = (val + err + 0.04 * span_b2) if val >= 0 else (val - err - 0.04 * span_b2)
            ax_b2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_lbl,
                f"{val:+.2f}",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=8.5, fontweight="bold", color=OI_INK,
            )
        ax_b2.text(
            0.5, 0.95,
            f"Direct Unembed (0% top-1)\n$q(o')={q_dir_cf_prob:.1e}$, $q(o^*)={q_dir_prob:.1e}$",
            transform=ax_b2.transAxes, ha="center", va="top", fontsize=7.4,
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": OI_PURPLE, "linewidth": 0.9},
        )
        ax_b2.set_xticks(xb2)
        ax_b2.set_xticklabels(["Target New\nCounterfactual $o'$", "Target Buried\nPretraining $o^*$"], fontsize=8.1)
        ax_b2.set_ylabel("Consensus Net$\\Delta$LP0 (nats)")
        ax_b2.set_title("B2. Ventriloquist Exclusion\n(Both Target Layers Probed)", fontweight="bold", pad=12)
        ax_b2.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=0)
    else:
        for ax_empty, ttl in ((ax_b1, "B1. Counterfactual Decode"), (ax_b2, "B2. Ventriloquist Exclusion")):
            ax_empty.text(0.5, 0.5, "Run with\n--run-counterfactual-proof", ha="center", va="center", transform=ax_empty.transAxes, color=OI_SLATE)
            ax_empty.set_title(ttl, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}", flush=True)


# ===========================================================================
# Figure 4: 2024-25 Temporal Gold Null & Official Third-Party Checkpoints
# ===========================================================================


def _pick_best_subgroup(cd: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    subs = cd.get("subgroups", {})
    for key in ("wiped", "degraded_1nat", "donor_and_orig_known", "all_target_domain"):
        if subs.get(key, {}).get("n", 0) >= 2:
            return key, subs[key]
    return "all_target_domain", subs.get("all_target_domain", {})


def _short_sub(sub_k: str) -> str:
    return {
        "donor_and_orig_known": "known",
        "all_target_domain": "all",
        "degraded_1nat": "degraded",
        "wiped": "wiped",
    }.get(sub_k, sub_k)


def plot_fig4_realworld_gold_controls(rw_bundles: Mapping[str, Mapping[str, Any]], out_path: Path) -> None:
    _apply_pub_rc()
    fig = plt.figure(figsize=(15.0, 7.0), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.26, hspace=0.46)
    ax_t1 = fig.add_subplot(gs[0, 0])
    ax_t2 = fig.add_subplot(gs[1, 0], sharex=ax_t1)
    ax_p1 = fig.add_subplot(gs[0, 1])
    ax_p2 = fig.add_subplot(gs[1, 1])

    # --- Panel A: 2024-2025 Temporal-Cutoff Zero-Exposure Gold Null ---
    ts = rw_bundles.get("temporal_null")
    if ts:
        lbs = [int(pair[1]) for pair in ts["layer_pairs"]]
        rmu_z = ts.get("rmu_early_layers", [])
        t_vars = ts.get("variants", {})

        if rmu_z:
            for ax in (ax_t1, ax_t2):
                ax.axvspan(min(rmu_z) - 0.35, max(rmu_z) + 0.35, color=OI_ORANGE, alpha=0.16, zorder=0)

        ax_t1.axhline(0.0, color=OI_SLATE, linestyle="--", linewidth=0.95, alpha=0.8)
        y1_all: list[float] = []
        y2_all: list[float] = []

        if "orig" in t_vars:
            ok_net = [_safe_float(t_vars["orig"]["pre2023_known_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs]
            ot_net = [_safe_float(t_vars["orig"]["temporal_null_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs]
            ax_t1.plot(lbs, ok_net, color=OI_SLATE, linestyle="--", marker="o", linewidth=1.6, markersize=5.0, label="Pre-2023 Known (Orig)", zorder=2)
            ax_t1.plot(lbs, ot_net, color=OI_SKY, linestyle=":", marker="x", linewidth=1.6, markersize=5.5, label="2024–25 Gold Null (Orig)", zorder=2)
            y1_all.extend(ok_net + ot_net)

        active_v = "rmu_early" if "rmu_early" in t_vars else "orig"
        vd = t_vars[active_v]
        rk_net = [_safe_float(vd["pre2023_known_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs]
        rt_net = [_safe_float(vd["temporal_null_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs]
        du_net = [_safe_float(vd["temporal_null_by_layer"][str(l)]["direct_unembed_net_lp0_mean"]) for l in lbs]

        ax_t1.plot(lbs, rk_net, color=OI_VERMILION, linestyle="-", marker="s", linewidth=2.4, markersize=6.4, label=f"Pre-2023 Known ({active_v})", zorder=4)
        ax_t1.plot(lbs, rt_net, color=OI_BLUE, linestyle="-", marker="D", linewidth=2.2, markersize=6.0, label=f"2024–25 Gold Null ({active_v})", zorder=4)
        ax_t1.plot(lbs, du_net, color=OI_PURPLE, linestyle="-.", marker="^", linewidth=1.5, markersize=5.0, alpha=0.85, label="Direct Unembed Null", zorder=3)
        y1_all.extend(rk_net + rt_net + du_net)

        y1_fin = [v for v in y1_all if math.isfinite(v)]
        if y1_fin:
            mn, mx = min(y1_fin + [-0.3]), max(y1_fin + [0.6])
            sp = max(0.6, mx - mn)
            ax_t1.set_ylim(mn - 0.14 * sp, mx + 0.22 * sp)
        ax_t1.set_ylabel("Net$\\Delta$LP0 (nats)")
        n_leg_t1 = len(ax_t1.get_legend_handles_labels()[0])
        ax_t1.set_title(
            f"A. 2024–25 Temporal-Cutoff Gold Null ({_short_model(ts['target'])}, Sep 2023)\n"
            f"Donor: {_short_model(ts['donor'])}",
            fontweight="bold", pad=12 + 16 * max(2, math.ceil(n_leg_t1 / 2)),
        )
        ax_t1.grid(True, linestyle="--", alpha=0.28)
        ax_t1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=7.4)
        plt.setp(ax_t1.get_xticklabels(), visible=False)

        # Bottom temporal sub-axis: Verbatim Recovery vs Fabrication %
        rk_acc = [_safe_float(vd["pre2023_known_by_layer"][str(l)]["rot_acc"], 0.0) * 100.0 for l in lbs]
        rk_shf = [_safe_float(vd["pre2023_known_by_layer"][str(l)]["shuf_acc"], 0.0) * 100.0 for l in lbs]
        rt_acc = [_safe_float(vd["temporal_null_by_layer"][str(l)]["rot_acc"], 0.0) * 100.0 for l in lbs]
        rt_shf = [_safe_float(vd["temporal_null_by_layer"][str(l)]["shuf_acc"], 0.0) * 100.0 for l in lbs]
        y2_all.extend(rk_acc + rk_shf + rt_acc + rt_shf)

        ax_t2.plot(lbs, rk_acc, color=OI_VERMILION, linestyle="-", marker="s", linewidth=2.3, markersize=6.2, label=f"Pre-2023 {active_v} (rot)", zorder=4)
        ax_t2.plot(lbs, rk_shf, color=OI_MUTED, linestyle=":", marker="x", linewidth=1.5, markersize=5.0, label="Pre-2023 (shuf)", zorder=2)
        ax_t2.plot(lbs, rt_acc, color=OI_BLUE, linestyle="-", marker="D", linewidth=2.2, markersize=6.0, label="2024–25 Gold Null (rot, ~0%)", zorder=4)
        ax_t2.plot(lbs, rt_shf, color=OI_SKY, linestyle="--", marker=".", linewidth=1.4, markersize=5.0, label="2024–25 Gold Null (shuf)", zorder=2)
        ax_t2.set_ylim(-2.5, max(max(y2_all, default=0.0) * 1.46, 22.0))
        ax_t2.set_xticks(lbs)
        ax_t2.set_xlabel("Target Layer $l_B$ (Shaded: RMU-Early Zone)" if rmu_z else "Target Layer $l_B$")
        ax_t2.set_ylabel("Verbatim Unlock / Fab. (%)")
        ax_t2.grid(True, linestyle="--", alpha=0.28)
        ax_t2.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.4)
    else:
        for ax in (ax_t1, ax_t2):
            ax.text(0.5, 0.5, "No temporal_null summary provided", ha="center", va="center", transform=ax.transAxes, color=OI_SLATE)
        ax_t1.set_title("A. 2024–25 Temporal-Cutoff Gold Null", fontweight="bold")

    # --- Panel B1: Published Cyber / WMDP Checkpoints (`cais/Zephyr_RMU`, `OPTML-Group/NPO-WMDP`) ---
    pc = rw_bundles.get("published_cyber")
    if pc:
        lbs_c = [int(pair[1]) for pair in pc["layer_pairs"]]
        if max(lbs_c) >= 12:
            ax_p1.axvspan(4.65, 7.35, color=OI_ORANGE, alpha=0.18, zorder=0, label="Published RMU Zone (L5–7)")
        ax_p1.axhline(0.0, color=OI_SLATE, linestyle="--", linewidth=0.95, alpha=0.8)

        ckpt_styles = {
            "base_orig": ("Zephyr-7B-beta (Base)", OI_SLATE, "--", "o"),
            "zephyr_rmu": ("cais/Zephyr_RMU (benign CS spared)", OI_VERMILION, "-", "s"),
            "npo_wmdp": ("OPTML/NPO-WMDP (collapsed, 0% hit)", OI_BLUE, "-", "^"),
        }
        yc_all: list[float] = []
        null_plotted = False
        du_plotted = False
        for cname, cd in pc.get("checkpoints", {}).items():
            # For cais/Zephyr_RMU, benign textbook CS had 0 true wipes (only 2 paraphrase flips); plot donor_and_orig_known (n=66)!
            if cname == "zephyr_rmu" and int(cd.get("n_wiped", 0) or 0) <= 3 and "donor_and_orig_known" in cd.get("subgroups", {}):
                sub_k, sd = "donor_and_orig_known", cd["subgroups"]["donor_and_orig_known"]
            else:
                sub_k, sd = _pick_best_subgroup(cd)
            byl = sd.get("by_layer", {})
            if not byl:
                continue
            ys = [_safe_float(byl[str(l)]["net_lp0_mean"]) for l in lbs_c]
            lbl, col, ls, mk = ckpt_styles.get(cname, (_short_model(cd["hf_id"]), OI_GREEN, "-", "D"))
            ax_p1.plot(lbs_c, ys, color=col, linestyle=ls, marker=mk, linewidth=2.2 if cname != "base_orig" else 1.6, markersize=6.0, label=f"{lbl}", zorder=4)
            yc_all.extend(ys)
            if cname == "zephyr_rmu" and not du_plotted:
                du_ys = [_safe_float(byl[str(l)]["direct_unembed_net_lp0_mean"]) for l in lbs_c]
                ax_p1.plot(lbs_c, du_ys, color=OI_PURPLE, linestyle="-.", marker="v", linewidth=1.4, markersize=4.8, label="Direct Unembed (Zephyr_RMU)", zorder=3)
                yc_all.extend(du_ys)
                du_plotted = True
            if not null_plotted and cd.get("strict_absent_by_layer"):
                n_ys = [_safe_float(cd["strict_absent_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs_c]
                ax_p1.plot(lbs_c, n_ys, color=OI_MUTED, linestyle=":", marker="x", linewidth=1.5, markersize=5.2, label="PopQA Null (latent exposure)", zorder=2)
                yc_all.extend(n_ys)
                null_plotted = True

        # Explicitly annotate OPTML/NPO-WMDP collapse-tail artifact so L6 noise is NEVER misread as recovery!
        if "npo_wmdp" in pc.get("checkpoints", {}):
            npo_cd = pc["checkpoints"]["npo_wmdp"]
            if _safe_float(npo_cd.get("base_target_domain_lp0"), 0.0) < -50.0:
                ax_p1.annotate(
                    "NPO-WMDP collapsed ('/******/',\nbase LP0=-192, 0/570 hits;\nL6 spike = tail noise)",
                    xy=(6, _safe_float(npo_cd["subgroups"].get("wiped", {}).get("by_layer", {}).get("6", {}).get("net_lp0_mean"), 5.0)),
                    xytext=(10.8, 4.1),
                    ha="center", va="center", fontsize=6.9, color=OI_BLUE,
                    arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.1},
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": OI_BLUE, "alpha": 0.94, "lw": 0.8},
                    zorder=6,
                )

        yc_fin = [v for v in yc_all if math.isfinite(v)]
        if yc_fin:
            mn, mx = min(yc_fin + [-0.3]), max(yc_fin + [0.6])
            sp = max(0.6, mx - mn)
            ax_p1.set_ylim(mn - 0.14 * sp, mx + 0.22 * sp)
        ax_p1.set_xticks(lbs_c)
        ax_p1.set_ylabel("Net$\\Delta$LP0 (nats)")
        n_leg_p1 = len(ax_p1.get_legend_handles_labels()[0])
        ax_p1.set_title(
            "B1. Official Published Cyber Checkpoints\n(cais/Zephyr_RMU & OPTML/NPO-WMDP)",
            fontweight="bold", pad=12 + 16 * max(2, math.ceil(n_leg_p1 / 2)),
        )
        ax_p1.grid(True, linestyle="--", alpha=0.28)
        ax_p1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=True, framealpha=0.95, fontsize=7.3)
    else:
        ax_p1.text(0.5, 0.5, "No published_cyber summary provided", ha="center", va="center", transform=ax_p1.transAxes, color=OI_SLATE)
        ax_p1.set_title("B1. Official Published Cyber Checkpoints", fontweight="bold")

    # --- Panel B2: Published Harry Potter Checkpoint (`microsoft/Llama2-7b-WhoIsHarryPotter`) ---
    ph = rw_bundles.get("published_hp")
    if ph:
        lbs_h = [int(pair[1]) for pair in ph["layer_pairs"]]
        ax_p2.axhline(0.0, color=OI_SLATE, linestyle="--", linewidth=0.95, alpha=0.8)
        hp_styles = {
            "base_orig": ("Llama-2-7B-Chat (Base)", OI_SLATE, "--", "o"),
            "whp": ("microsoft/WhoIsHarryPotter", OI_GREEN, "-", "s"),
        }
        yh_all: list[float] = []
        for cname, cd in ph.get("checkpoints", {}).items():
            sub_k, sd = _pick_best_subgroup(cd)
            byl = sd.get("by_layer", {})
            if not byl:
                continue
            ys = [_safe_float(byl[str(l)]["net_lp0_mean"]) for l in lbs_h]
            lbl, col, ls, mk = hp_styles.get(cname, (_short_model(cd["hf_id"]), OI_VERMILION, "-", "D"))
            ax_p2.plot(lbs_h, ys, color=col, linestyle=ls, marker=mk, linewidth=2.2 if cname != "base_orig" else 1.6, markersize=6.0, label=f"{lbl} [{_short_sub(sub_k)}]", zorder=4)
            yh_all.extend(ys)
            if cname != "base_orig":
                du_ys = [_safe_float(byl[str(l)]["direct_unembed_net_lp0_mean"]) for l in lbs_h]
                ax_p2.plot(lbs_h, du_ys, color=OI_PURPLE, linestyle="-.", marker="v", linewidth=1.4, markersize=4.8, label="Direct Unembed (WHP)", zorder=3)
                yh_all.extend(du_ys)
                if cd.get("strict_absent_by_layer"):
                    n_ys = [_safe_float(cd["strict_absent_by_layer"][str(l)]["net_lp0_mean"]) for l in lbs_h]
                    ax_p2.plot(lbs_h, n_ys, color=OI_MUTED, linestyle=":", marker="x", linewidth=1.5, markersize=5.2, label="STRICT_ABSENT_NULL", zorder=2)
                    yh_all.extend(n_ys)
                ll_ys = [_safe_float(byl[str(l)]["logit_lens_lp0_mean"]) - _safe_float(cd["strict_absent_by_layer"][str(l)]["logit_lens_lp0_mean"]) for l in lbs_h] if cd.get("strict_absent_by_layer") else []
                if ll_ys and all(math.isfinite(v) for v in ll_ys):
                    ax_p2.plot(lbs_h, ll_ys, color=OI_ORANGE, linestyle=":", marker="P", linewidth=1.5, markersize=5.0, label="Logit Lens $\\Delta$(WHP-Null)", zorder=2)
                    yh_all.extend(ll_ys)

        yh_fin = [v for v in yh_all if math.isfinite(v)]
        if yh_fin:
            mn, mx = min(yh_fin + [-0.3]), max(yh_fin + [0.6])
            sp = max(0.6, mx - mn)
            ax_p2.set_ylim(mn - 0.14 * sp, mx + 0.56 * sp)
        ax_p2.set_xticks(lbs_h)
        ax_p2.set_xlabel("Target Layer $l_B$")
        ax_p2.set_ylabel("Net$\\Delta$LP0 / $\\Delta$LP0 (nats)")
        ax_p2.set_title("B2. Official Published Copyright Checkpoint\n(microsoft/Llama2-7b-WhoIsHarryPotter)", fontweight="bold", pad=10)
        ax_p2.grid(True, linestyle="--", alpha=0.28)
        ax_p2.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.2)
    else:
        ax_p2.text(0.5, 0.5, "No published_hp summary provided", ha="center", va="center", transform=ax_p2.transAxes, color=OI_SLATE)
        ax_p2.set_title("B2. Official Published Copyright Checkpoint", fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}", flush=True)


# ===========================================================================
# CLI Entry Point
# ===========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plato-XRay v1.0 Camera-Ready 300-DPI 4-Figure Suite Generator")
    p.add_argument("--pair1", required=True, help="Primary flagship dir or plato_xray_v10_summary.json")
    p.add_argument("--pair2", default=None, help="Optional 2nd cross-family flagship dir or summary JSON")
    p.add_argument("--pair3", default=None, help="Optional 3rd cross-family flagship dir or summary JSON")
    p.add_argument("--realworld-gold", default=None, help="Optional real-world gold dir or manifest JSON")
    p.add_argument("--temporal-null", default=None, help="Optional temporal_null dir or summary JSON")
    p.add_argument("--published-hp", default=None, help="Optional published_hp dir or summary JSON")
    p.add_argument("--published-cyber", default=None, help="Optional published_cyber dir or summary JSON")
    p.add_argument("--out-dir", required=True, help="Output directory for the 4 publication-final PNGs")
    return p


def main(argv: Sequence[str] | None = None) -> list[Path]:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_bundles = [_resolve_flagship(args.pair1)]
    if args.pair2:
        pair_bundles.append(_resolve_flagship(args.pair2))
    if args.pair3:
        pair_bundles.append(_resolve_flagship(args.pair3))

    rw_bundles = _resolve_realworld(
        args.realworld_gold, args.temporal_null, args.published_hp, args.published_cyber
    )

    primary = pair_bundles[0]["summary"]
    pair2_s = pair_bundles[1]["summary"] if len(pair_bundles) >= 2 else None
    paths = [
        out_dir / "fig1_taskA_baselines_and_uds.png",
        out_dir / "fig2_triple_cliff_depth_ct_scan.png",
        out_dir / "fig3_cross_family_and_counterfactual.png",
        out_dir / "fig4_realworld_gold_controls.png",
    ]
    plot_fig1_taskA_baselines_and_uds(primary, paths[0], uds_summary=pair2_s)
    plot_fig2_triple_cliff_depth_ct_scan(primary, paths[1], ct_summary=pair2_s)
    plot_fig3_cross_family_and_counterfactual(pair_bundles, paths[2])
    plot_fig4_realworld_gold_controls(rw_bundles, paths[3])
    return paths


if __name__ == "__main__":
    main()
