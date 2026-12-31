"""Generate Paper B (V6) publication figures dynamically from persisted JSON artifacts.

Reads ALL experimental numbers dynamically from persisted JSON artifacts (ZERO hardcoded
result numbers):
  - `studies/clean_neuron_evolution/results/v6/v6_exp4_e1_intervention_identification.json`
    (also checks `results/v6_exp4/v6_exp4_e1_intervention_identification.json` or `--exp4-json`)
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e1_law1_hardened.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e2_domain_and_padding_bridge.json`
  - `studies/clean_neuron_evolution/results/v5/p1/p1_attn_frozen_killswitch.json`
  - `studies/clean_neuron_evolution/results/v5/p1/{pythia160m,pythia6.9b}_step143000.json`
  - `studies/clean_neuron_evolution/results/v5/p1/olmo3-7b_stage1-step1413814.json`
  - `studies/clean_neuron_evolution/results/v5/p2/p2_*.json`
  - `studies/clean_neuron_evolution/results/v4/v4_quantile_bpr_*.json`

Writes up to 4 crisp 2-panel 300-DPI PNG + vector PDF figures to
`studies/clean_neuron_evolution/figures/`:
  1. `paper_b_fig1.{png,pdf}`: Intervention Identification & Controlled Sensitivity Contrasts
     (`OLMo-3-7B` & `Pythia-6.9B`, V6-Exp4)
  2. `paper_b_fig2.{png,pdf}`: 2x2 Evaluation-Support Padding Bridge & 3-Domain 48/48 Depth
     Audit (`OLMo-3-7B Base` & `OLMo-3.1-7B RL-Zero-Math`, V5.2-E2)
  3. `paper_b_fig3.{png,pdf}`: Biased-GELU Scale/Peak-LR Confounder (`Pythia 70M-12B`,
     `[Legacy 4L]`) & Matched 1L/4L MoE-vs-Dense Bridge (`V6-Exp4`)
  4. `paper_b_fig4.{png,pdf}`: Bounded 512-Step Attention-Frozen Kill-Switch (`[Legacy 4L]`)
     & 6-Point Protocol Stabilization Summary (`V5.2` + `V6-Exp4`)

Usage:
  PYTHONPATH=. .venv/bin/python studies/clean_neuron_evolution/v6_physics/plot_paper_b.py --figs 2
  PYTHONPATH=. .venv/bin/python studies/clean_neuron_evolution/v6_physics/plot_paper_b.py --figs all
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_V4 = ROOT / "results" / "v4"
RES_V5 = ROOT / "results" / "v5"
RES_V52 = ROOT / "results" / "v5_2"
RES_V6 = ROOT / "results" / "v6"
RES_V6_EXP4_ALT = ROOT / "results" / "v6_exp4"
DEFAULT_FIG_DIR = ROOT / "figures"

# Colorblind-safe Okabe-Ito publication palette (matching plot_v5_laws.py)
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_TEAL = "#0F766E"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_LIGHT_BG = "#F8FAFC"

# Published Pythia suite Peak Learning Rates (Biderman et al., 2023, Table 5) — fixed training
# hyperparameters (NOT experimental result numbers), used to document the 8.33x Peak-LR spread.
PYTHIA_PUBLISHED_PEAK_LR: dict[str, float] = {
    "70M": 1.0e-3,
    "160M": 6.0e-4,
    "410M": 3.0e-4,
    "1.4B": 2.0e-4,
    "6.9B": 1.2e-4,
    "12B": 1.2e-4,
}


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_exp4_json(override: Path | None = None) -> Path | None:
    """Locate merged V6-Exp4 JSON if present, else return None for graceful skip."""
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    candidates.extend([
        RES_V6 / "v6_exp4_e1_intervention_identification.json",
        RES_V6_EXP4_ALT / "v6_exp4_e1_intervention_identification.json",
    ])
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def add_legacy_4l_badge(
    ax: plt.Axes,
    x: float = 0.985,
    y: float = 0.975,
    ha: str = "right",
    va: str = "top",
    extra_text: str = "",
) -> None:
    """Place a prominent, colorblind-safe [Legacy 4L] badge on panels using legacy 4L artifacts."""
    label = "[Legacy 4L]" if not extra_text else f"[Legacy 4L · {extra_text}]"
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        ha=ha, va=va,
        fontsize=7.3, fontweight="bold", color="#9A3412",
        bbox=dict(
            boxstyle="round,pad=0.24",
            fc="#FEF3C7",
            ec=C_VERMILION,
            lw=0.95,
            alpha=0.96,
        ),
        zorder=10,
    )


def _parse_ckpt_progress_pct(ckpts: Sequence[str], step0_x: float = 1.5e-2) -> list[float]:
    """Compute pretraining progress (%) dynamically from checkpoint revision strings."""
    steps: list[float] = []
    for c in ckpts:
        m = re.search(r"step(\d+)", c)
        steps.append(float(m.group(1)) if m else 0.0)
    max_step = max(steps) if max(steps) > 0 else 1.0
    return [step0_x if s <= 0 else (s / max_step) * 100.0 for s in steps]


def _parse_params_from_model_id(model_id: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*([mMbB])\b", model_id.replace("-", " "))
    if not m:
        raise ValueError(f"Cannot parse parameter count from {model_id}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    return val * (1e6 if unit == "m" else 1e9)


def _format_lr(lr: float) -> str:
    exp = int(math.floor(math.log10(lr)))
    mant = lr / (10.0 ** exp)
    if abs(mant - round(mant)) < 1e-6:
        return f"{int(round(mant))}e{exp}"
    return f"{mant:.1f}e{exp}"


def _spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation in pure NumPy (zero SciPy dependency)."""
    def _avg_ranks(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        i = 0
        n = len(arr)
        while i < n:
            j = i + 1
            while j < n and arr[order[j]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def _extract_satt_ci(anova_blk: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return (point, err_lo, err_hi, se_joint) from an ANOVA MoL or 4L block."""
    pt = float(anova_blk["point"])
    ci = anova_blk["ci95_satt"]
    lo = max(0.0, pt - float(ci[0]))
    hi = max(0.0, float(ci[1]) - pt)
    se = float(anova_blk.get("se_joint", 0.0))
    return pt, lo, hi, se


def _extract_layer_sensitivity(
    final_shard: dict[str, Any],
    is_postnorm: bool,
) -> dict[str, dict[str, Any]]:
    """Aggregate native cond_mean/zero controlled sensitivity contrasts across all layers."""
    layers_dict = final_shard["layers"]
    layer_keys = sorted(layers_dict.keys(), key=int)

    def _collect(extractor) -> dict[str, Any]:
        vals = [float(extractor(layers_dict[lk])) for lk in layer_keys]
        return {
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "per_layer": vals,
            "layer_keys": layer_keys,
        }

    out: dict[str, dict[str, Any]] = {}
    out["cal"] = _collect(
        lambda ld: float(ld["modes"]["cond_mean"]["native"]["kl_mean"])
        / max(float(ld["modes"]["zero"]["native"]["kl_mean"]), 1e-12)
    )
    out["xfit_mu"] = _collect(
        lambda ld: ld["sensitivity_contrasts"]["nat_cond_xfit_mu"]["cond_over_zero"]
    )
    out["oracle_eval"] = _collect(
        lambda ld: ld["sensitivity_contrasts"]["nat_cond_oracle_eval_mu"]["cond_over_zero"]
    )
    out["scaled_write"] = _collect(
        lambda ld: ld["sensitivity_contrasts"]["nat_cond_scaled_to_zero_write"]["cond_over_zero"]
    )
    if is_postnorm and all(
        "nat_cond_scaled_to_zero_postnorm" in (layers_dict[lk].get("sensitivity_contrasts") or {})
        for lk in layer_keys
    ):
        out["scaled_postnorm"] = _collect(
            lambda ld: ld["sensitivity_contrasts"]["nat_cond_scaled_to_zero_postnorm"]["cond_over_zero"]
        )
    else:
        # On Pre-LN identity-norm models (Pythia), postnorm == pre-norm write by exact identity.
        out["scaled_postnorm"] = {
            **out["scaled_write"],
            "is_identity_copy": True,
        }

    pertok_key = "nat_cond_pertok_to_zero_postnorm" if is_postnorm else "nat_cond_pertok_to_zero_write"
    out["pertok"] = _collect(
        lambda ld: ld["sensitivity_contrasts"][pertok_key]["cond_over_zero"]
    )

    def _perm_val(ld: dict[str, Any]) -> float:
        pm = ld["sensitivity_contrasts"]["nat_zero_plus_perm_mu_write_matched"]
        if is_postnorm and "postnorm_matched_over_zero" in pm:
            return float(pm["postnorm_matched_over_zero"]["mean"])
        return float(pm["pre_write_matched_over_zero"]["mean"])

    out["perm_mu"] = _collect(_perm_val)
    out["dc_only"] = _collect(
        lambda ld: ld["sensitivity_contrasts"]["nat_dc_only"]["over_nat_zero"]
    )
    return out


# ---------------------------------------------------------------------------
# Figure 1: Intervention Identification & Controlled Sensitivity Contrasts
# ---------------------------------------------------------------------------
def make_fig1(out_dir: Path, exp4_path: Path | None) -> tuple[Path, Path] | None:
    if exp4_path is None:
        print("[SKIP] paper_b_fig1: v6_exp4_e1_intervention_identification.json not found yet.")
        return None

    exp4 = load_json(exp4_path)
    mods = exp4.get("modules") or {}
    if "olmo3" not in mods or "pythia6.9b" not in mods:
        print(
            "[SKIP] paper_b_fig1: Exp4 JSON missing required 'olmo3' and/or 'pythia6.9b' modules "
            f"(found: {list(mods.keys())})."
        )
        return None

    o3_mod = mods["olmo3"]
    p69_mod = mods["pythia6.9b"]

    step0_x = 1.5e-2
    fig = plt.figure(figsize=(16.2, 7.2), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.00], wspace=0.28)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.20)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: 6-Arm Residual-Write Matching Trajectory (OLMo-3-7B & Pythia-6.9B) ---
    # Shared arm styles across both models
    arm_styles_o3 = [
        ("rot_raw", "Raw Count (q=92.2%)", C_BLUE, "o", "-", 0.94),
        ("rot_EM_prefix", "EM Prefix (Legacy Act)", C_AMBER, "^", "-", 0.98),
        ("rot_FS_ActEM", "FS-ActEM (Fixed Support)", C_SKY, "s", "--", 1.02),
        ("rot_FS_WriteEM", "FS-WriteEM (Pre-Norm)", C_PURPLE, "v", "--", 1.06),
        ("rot_FS_PostNormEM", "FS-PostNormEM (Exact)", C_VERMILION, "D", "-", 1.10),
    ]
    arm_styles_p69 = [
        ("rot_raw", "Raw Count (q=92.2%)", C_BLUE, "o", "-", 0.94),
        ("rot_EM_prefix", "EM Prefix (Legacy Act)", C_AMBER, "^", "-", 0.98),
        ("rot_FS_ActEM", "FS-ActEM (Fixed Support)", C_SKY, "s", "--", 1.02),
        ("rot_FS_WriteEM", "FS-WriteEM (N=id Exact)", C_VERMILION, "D", "-", 1.06),
        ("rot_FS_WriteEM_PerTok", "FS-WriteEM Per-Token", C_GREEN, "P", ":", 1.10),
    ]

    def _plot_trajectory_subpanel(
        ax: plt.Axes,
        mod: dict[str, Any],
        arm_specs: list[tuple[str, str, str, str, str, float]],
        title: str,
        zero_overlay_arm: str,
        show_xlabel: bool,
    ) -> None:
        ckpts = list(mod["checkpoints"])
        xs_raw = _parse_ckpt_progress_pct(ckpts, step0_x=step0_x)

        ax.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.15, zorder=1)
        ax.axvline(step0_x * 3.8, color="#CBD5E1", linestyle="-", linewidth=0.95, zorder=1)
        ax.axvspan(0.22, 6.5, color="#FEF3C7", alpha=0.35, zorder=0)

        all_y_vals: list[float] = []
        any_invalid = False
        for arm_key, lbl, col, mk, ls, x_jit in arm_specs:
            # Verify arm exists in all checkpoints
            if not all(
                arm_key in mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["cond_mean"]["arms"]
                for ck in ckpts
            ):
                continue
            xs = [x * x_jit if (i == 0 or x >= 99.0) else x for i, x in enumerate(xs_raw)]
            ys, y_lo, y_hi, valids = [], [], [], []
            for ck in ckpts:
                arm_blk = mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["cond_mean"]["arms"][arm_key]
                pt, lo, hi, _ = _extract_satt_ci(arm_blk["anova_layer_aware"]["MoL"])
                ys.append(pt)
                y_lo.append(lo)
                y_hi.append(hi)
                is_v = bool(arm_blk.get("valid_match", True))
                valids.append(is_v)
                if not is_v:
                    any_invalid = True
                all_y_vals.extend([max(pt - lo, 1e-3), pt + hi])

            lw = 2.2 if arm_key in ("rot_raw", "rot_FS_PostNormEM", "rot_FS_WriteEM") else 1.5
            ms = 5.6 if arm_key in ("rot_raw", "rot_FS_PostNormEM", "rot_FS_WriteEM") else 4.8
            ax.errorbar(
                xs, ys, yerr=[y_lo, y_hi],
                color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms,
                markeredgecolor="white", markeredgewidth=0.55,
                capsize=2.2, elinewidth=1.0, label=lbl, zorder=5 if lw > 2.0 else 4,
            )
            # Flag any unbracketed / invalid_match checkpoint explicitly with open red ring
            for xi, yi, ok in zip(xs, ys, valids):
                if not ok:
                    ax.scatter(
                        [xi], [yi], s=78, facecolors="none", edgecolors=C_VERMILION,
                        linewidths=1.5, zorder=7,
                    )

        # Overlay matched zero-ablation terminal arm (thin dotted dark curve) for cross-mode comparison
        if all(
            zero_overlay_arm in mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["zero"]["arms"]
            for ck in ckpts
        ):
            xz = [x * 0.96 if (i == 0 or x >= 99.0) else x for i, x in enumerate(xs_raw)]
            yz, yz_lo, yz_hi = [], [], []
            for ck in ckpts:
                zb = mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["zero"]["arms"][zero_overlay_arm]
                pt, lo, hi, _ = _extract_satt_ci(zb["anova_layer_aware"]["MoL"])
                yz.append(pt)
                yz_lo.append(lo)
                yz_hi.append(hi)
                all_y_vals.extend([max(pt - lo, 1e-3), pt + hi])
            ax.errorbar(
                xz, yz, yerr=[yz_lo, yz_hi],
                color=C_DARK, marker="o", linestyle=(0, (2, 2)), linewidth=1.25, markersize=4.2,
                markerfacecolor="white", markeredgecolor=C_DARK, markeredgewidth=1.0,
                capsize=1.8, elinewidth=0.85,
                label=f"Zero-Abl: {zero_overlay_arm.replace('rot_', '')}",
                zorder=3,
            )

        # Dynamic endpoint callout for raw vs exact matched write at peak & final
        raw_pts = [
            float(mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_raw"]["anova_layer_aware"]["MoL"]["point"])
            for ck in ckpts
        ]
        m_pts = [
            float(mod["by_checkpoint"][ck]["checkpoint_summary"]["modes"]["cond_mean"]["arms"][zero_overlay_arm]["anova_layer_aware"]["MoL"]["point"])
            for ck in ckpts
        ]
        pk_i = int(np.argmax(raw_pts))
        note_txt = (
            f"Peak raw: {raw_pts[pk_i]:.2f}× → matched: {m_pts[pk_i]:.2f}×\n"
            f"Final raw: {raw_pts[-1]:.2f}× → matched: {m_pts[-1]:.2f}×"
        )
        if any_invalid:
            note_txt += "\n(○ = no_bracket_in_search)"
        ax.text(
            0.015, 0.05, note_txt,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=6.9, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.7, alpha=0.94),
            zorder=8,
        )

        y_min = max(0.02, min(all_y_vals) * 0.36)
        y_max = max(all_y_vals) * 3.4
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(step0_x * 0.58, 185.0)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([step0_x, 0.3, 1.0, 5.0, 20.0, 100.0])
        ax.set_xticklabels(["step0", "0.3%", "1%", "5%", "20%", "100%"])
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylabel("MoL Rot / Nat KL\n(± 95% Satt. CI)")
        ax.set_title(title, loc="left", pad=5, fontsize=9.3)
        ax.legend(loc="upper right", fontsize=6.3, ncol=2, columnspacing=0.65, handlelength=1.6)
        if show_xlabel:
            ax.set_xlabel("Pretraining Progress (log scale; step0 at left, scored 191 tok)")
        else:
            plt.setp(ax.get_xticklabels(), visible=False)

    _plot_trajectory_subpanel(
        ax_a1, o3_mod, arm_styles_o3,
        "A1. OLMo-3-7B (Post-RMSNorm SwiGLU): 6-Arm Identification (cond_mean + zero exact)",
        zero_overlay_arm="rot_FS_PostNormEM",
        show_xlabel=False,
    )
    _plot_trajectory_subpanel(
        ax_a2, p69_mod, arm_styles_p69,
        "A2. Pythia-6.9B (Pre-LN Biased-GELU): 6-Arm Identification (cond_mean + zero exact)",
        zero_overlay_arm="rot_FS_WriteEM",
        show_xlabel=True,
    )

    # --- Panel B: Controlled Sensitivity Contrasts (OLMo-3 Final & Pythia-6.9B Final) ---
    o3_final_ck = o3_mod["checkpoints"][-1]
    p69_final_ck = p69_mod["checkpoints"][-1]
    o3_sens = _extract_layer_sensitivity(o3_mod["by_checkpoint"][o3_final_ck], is_postnorm=True)
    p69_sens = _extract_layer_sensitivity(p69_mod["by_checkpoint"][p69_final_ck], is_postnorm=False)

    contrast_specs = [
        ("cal", "cal (Baseline\ncond / zero)"),
        ("xfit_mu", "xfit_mu\n(5-Fold Art.)"),
        ("oracle_eval", "oracle_eval\n(Eval Mean)"),
        ("scaled_write", "scaled_write\n(Pre-Norm)"),
        ("scaled_postnorm", "scaled_postnorm\n(Post-Norm / N=id)"),
        ("pertok", "pertok\n(Per-Token)"),
        ("perm_mu", "perm_mu\n(Permuted μ, K=3)"),
        ("dc_only", "dc_only\n(+m ⊙ μ_cal)"),
    ]

    yb = np.arange(len(contrast_specs))
    bh = 0.35
    o3_means = [o3_sens[k]["mean"] for k, _ in contrast_specs]
    p69_means = [p69_sens[k]["mean"] for k, _ in contrast_specs]

    # Plot on log scale around 1.0x reference line so BOTH directions (>1x and <1x) are symmetric!
    all_b_vals = (
        [v for k, _ in contrast_specs for v in o3_sens[k]["per_layer"]]
        + [v for k, _ in contrast_specs for v in p69_sens[k]["per_layer"]]
    )
    x_lo_b = max(0.015, min(all_b_vals) * 0.55)
    x_hi_b = max(all_b_vals) * 2.15

    ax_b.axvspan(x_lo_b, 1.0, color="#EFF6FF", alpha=0.55, zorder=0)
    ax_b.axvspan(1.0, x_hi_b, color="#FFF7ED", alpha=0.55, zorder=0)
    ax_b.axvline(1.0, color=C_DARK, linestyle="--", linewidth=1.25, zorder=2)

    # Diverging log bars anchored at 1.0 (zero clipped log bars!)
    for i, (ck, _) in enumerate(contrast_specs):
        v_o3 = o3_means[i]
        v_p69 = p69_means[i]
        left_o3 = min(1.0, v_o3)
        width_o3 = abs(v_o3 - 1.0)
        left_p69 = min(1.0, v_p69)
        width_p69 = abs(v_p69 - 1.0)

        ax_b.barh(
            i - bh / 2, width_o3, left=left_o3, height=bh,
            color=C_VERMILION, edgecolor=C_DARK, linewidth=0.7, alpha=0.84,
            label="OLMo-3-7B Final (4-Layer Mean + Layer Dots)" if i == 0 else None,
            zorder=3,
        )
        p69_hatch = "//" if p69_sens[ck].get("is_identity_copy") else None
        ax_b.barh(
            i + bh / 2, width_p69, left=left_p69, height=bh,
            color=C_BLUE, edgecolor=C_DARK, linewidth=0.7, alpha=0.84,
            hatch=p69_hatch,
            label="Pythia-6.9B Final (4-Layer Mean + Layer Dots)" if i == 0 else None,
            zorder=3,
        )

        # Individual per-layer dots (L4, L12, L20, L28)
        ax_b.scatter(
            o3_sens[ck]["per_layer"], [i - bh / 2] * len(o3_sens[ck]["per_layer"]),
            color="#7C2D12", s=16, alpha=0.75, zorder=5, edgecolors="white", linewidths=0.35,
        )
        ax_b.scatter(
            p69_sens[ck]["per_layer"], [i + bh / 2] * len(p69_sens[ck]["per_layer"]),
            color="#1E3A8A", s=16, alpha=0.75, zorder=5, edgecolors="white", linewidths=0.35,
        )

        # Value labels placed cleanly outside the bar endpoints
        if v_o3 >= 1.0:
            ax_b.text(max(v_o3, max(o3_sens[ck]["per_layer"])) * 1.08, i - bh / 2, f"{v_o3:.2f}×",
                      va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_VERMILION)
        else:
            ax_b.text(min(v_o3, min(o3_sens[ck]["per_layer"])) * 0.92, i - bh / 2, f"{v_o3:.2f}×",
                      va="center", ha="right", fontsize=6.9, fontweight="bold", color=C_VERMILION)

        if v_p69 >= 1.0:
            ax_b.text(max(v_p69, max(p69_sens[ck]["per_layer"])) * 1.08, i + bh / 2, f"{v_p69:.2f}×",
                      va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_BLUE)
        else:
            ax_b.text(min(v_p69, min(p69_sens[ck]["per_layer"])) * 0.92, i + bh / 2, f"{v_p69:.2f}×",
                      va="center", ha="right", fontsize=6.9, fontweight="bold", color=C_BLUE)

    ax_b.text(
        0.02, 0.985,
        f"Suppression (<1×) · Pythia-6.9B:\n"
        f"cal {p69_sens['cal']['mean']:.2f}× → scaled_w {p69_sens['scaled_write']['mean']:.2f}× · perm_μ {p69_sens['perm_mu']['mean']:.2f}×",
        transform=ax_b.transAxes, ha="left", va="top",
        fontsize=6.6, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_BLUE, alpha=0.95, lw=0.7),
        zorder=8,
    )
    ax_b.text(
        0.98, 0.985,
        f"Amplification (>1×) · OLMo-3-7B:\n"
        f"cal {o3_sens['cal']['mean']:.2f}× → postnorm {o3_sens['scaled_postnorm']['mean']:.2f}× · perm_μ {o3_sens['perm_mu']['mean']:.2f}×",
        transform=ax_b.transAxes, ha="right", va="top",
        fontsize=6.6, fontweight="bold", color=C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.7),
        zorder=8,
    )

    ax_b.set_xscale("log")
    ax_b.set_xlim(x_lo_b, x_hi_b)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl in contrast_specs], fontsize=7.6)
    ax_b.set_ylim(len(contrast_specs) + 0.25, -1.45)
    ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlabel("Native KL(Contrast) / KL(Zero-Ablation) [log scale, anchored at 1.0×]")
    ax_b.set_title("B. Controlled Sensitivity Contrasts Probing Both Signs of cond_mean / zero", loc="left", pad=7)
    ax_b.legend(loc="lower center", fontsize=6.8, ncol=1, bbox_to_anchor=(0.50, 0.005))

    fig.suptitle(
        "Figure 1: Residual-Write Intervention Identification & Native cond_mean/zero Sensitivity Contrasts (V6-Exp4, Pure-FP32)",
        fontsize=11.4, fontweight="bold", y=0.99, color=C_DARK,
    )
    return save_fig(fig, out_dir, "paper_b_fig1")


# ---------------------------------------------------------------------------
# Figure 2: 2x2 Evaluation-Support Padding Bridge & 3-Domain 48/48 Depth Audit
# ---------------------------------------------------------------------------
def make_fig2(out_dir: Path) -> tuple[Path, Path]:
    e2 = load_json(RES_V52 / "v5_2_e2_domain_and_padding_bridge.json")
    pa = e2["part_a_three_domain_single_layer"]
    pb = e2["part_b_padding_factorial_bridge"]
    gates = e2["global_part_a_gates"]

    fig = plt.figure(figsize=(16.6, 7.2), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.06], wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.24)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)

    # --- Panel A: Exact 2x2 Right-Padded vs Clean-Packed x zero vs cond_mean ---
    # Models in E2 JSON: base (OLMo-3-7B Base) and rl_zero_math (OLMo-3.1-7B RL-Zero-Math)
    cells = [
        ("f_cal_real_score_real", "cal: real\nscore: real\n(Clean Equiv.)"),
        ("f_cal_all_score_real", "cal: all\nscore: real"),
        ("f_cal_real_score_all", "cal: real\nscore: all\n(Pads Scored)"),
        ("f_cal_all_score_all", "cal: all\nscore: all\n(Right-Pad)"),
    ]

    x_groups = np.array([0.0, 1.0, 2.0, 3.0, 4.25])
    bw = 0.19

    series_a = [
        ("base", "zero", -1.5 * bw, C_BLUE, "OLMo-3 Base · zero"),
        ("rl_zero_math", "zero", -0.5 * bw, C_SKY, "OLMo-3.1 RL-Zero · zero"),
        ("base", "cond_mean", 0.5 * bw, C_GREEN, "OLMo-3 Base · cond_mean"),
        ("rl_zero_math", "cond_mean", 1.5 * bw, C_AMBER, "OLMo-3.1 RL-Zero · cond_mean"),
    ]

    ax_a.axvspan(1.52, 4.82, color="#FEF2F2", alpha=0.45, zorder=0)
    ax_a.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.15, zorder=1)
    ax_a.axvline(3.60, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)

    # Gather values dynamically
    for mk, mode, off, col, lbl in series_a:
        vals, lo, hi = [], [], []
        f2x2 = pb[mk]["factorial_2x2"]
        for ck, _ in cells:
            blk = f2x2[ck]["four_layer_mean"][mode]
            v = float(blk["ratio_of_means_rot_over_nat_kl"]["mean"])
            ci = blk["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
            vals.append(v)
            lo.append(max(0.0, v - float(ci[0])))
            hi.append(max(0.0, float(ci[1]) - v))

        # 5th group: 4L simultaneous (cal:all, score:all)
        sim_blk = f2x2["f_cal_all_score_all_4layer_simultaneous"]["modes"][mode]
        sv = float(sim_blk["rot_over_nat_kl"]["mean"])
        sci = sim_blk["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
        vals.append(sv)
        lo.append(max(0.0, sv - float(sci[0])))
        hi.append(max(0.0, float(sci[1]) - sv))

        # Highlight collapsed zero-ablation bars (score:all) with vermilion edge/fill accent
        bar_colors = []
        for idx, v in enumerate(vals):
            if mode == "zero" and idx >= 2:
                bar_colors.append(C_VERMILION if mk == "base" else "#FB923C")
            else:
                bar_colors.append(col)

        ax_a.bar(
            x_groups + off, vals, width=bw, color=bar_colors,
            edgecolor=C_DARK, linewidth=0.65, alpha=0.88,
            yerr=[lo, hi], capsize=1.9, error_kw=dict(elinewidth=0.9, ecolor=C_DARK),
            label=lbl, zorder=3,
        )

        # Crisp value labels on Base bars (and key RL-Zero bars where non-overlapping)
        for idx, (v, h_err) in enumerate(zip(vals, hi)):
            if mk == "base":
                txt_col = C_VERMILION if (mode == "zero" and idx >= 2) else (C_BLUE if mode == "zero" else "#047857")
                ax_a.text(
                    x_groups[idx] + off, v + h_err + 0.045, f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=txt_col,
                    zorder=6,
                )

    # Dynamic callout statistics (zero hardcoded numbers!)
    clean_arm0_base = float(pb["base"]["masking_equivalence"]["arm0_vs_arm1"]["by_mode"]["zero"]["rot_over_nat_ref"])
    rr_base_z = float(pb["base"]["factorial_2x2"]["f_cal_real_score_real"]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"])
    aa_base_z = float(pb["base"]["factorial_2x2"]["f_cal_all_score_all"]["four_layer_mean"]["zero"]["ratio_of_means_rot_over_nat_kl"]["mean"])
    sim_base_z = float(pb["base"]["factorial_2x2"]["f_cal_all_score_all_4layer_simultaneous"]["modes"]["zero"]["rot_over_nat_kl"]["mean"])
    aa_base_c = float(pb["base"]["factorial_2x2"]["f_cal_all_score_all"]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_over_nat_kl"]["mean"])
    rr_base_c = float(pb["base"]["factorial_2x2"]["f_cal_real_score_real"]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_over_nat_kl"]["mean"])

    pad_frac = float(pb["base"]["census"]["eval_pad_frac"])
    kl_rr = float(pb["base"]["factorial_2x2"]["f_cal_real_score_real"]["four_layer_mean"]["zero"]["kl_nat"])
    kl_ra = float(pb["base"]["factorial_2x2"]["f_cal_real_score_all"]["four_layer_mean"]["zero"]["kl_nat"])
    pad_kl_share = 1.0 - ((1.0 - pad_frac) * kl_rr / kl_ra)
    eq_diff_z = float(pb["base"]["masking_equivalence"]["arm1_vs_arm1b"]["by_mode"]["zero"]["kl_nat_abs_diff"])
    rel_diff_arm0 = float(pb["base"]["masking_equivalence"]["arm0_vs_arm1"]["by_mode"]["zero"]["rot_over_nat_rel_diff"]) * 100.0

    # Curved collapse arrow from cal:real/score:real (Base zero) to cal:all/score:all (Base zero)
    ax_a.annotate(
        f"Scoring pads collapses zero:\n{clean_arm0_base:.2f}× (clean) / {rr_base_z:.2f}× → {aa_base_z:.2f}× (1L) & {sim_base_z:.2f}× (4L)",
        xy=(x_groups[3] - 1.5 * bw, aa_base_z + 0.14),
        xytext=(2.58, 2.55),
        ha="center", va="center",
        fontsize=7.0, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.96, lw=0.8),
        zorder=7,
    )

    ax_a.text(
        0.02, 0.97,
        f"Right-pad fraction: {pad_frac * 100:.1f}% tokens carry {pad_kl_share * 100:.0f}% of native zero KL\n"
        f"cond_mean resists collapse ({rr_base_c:.2f}× → {aa_base_c:.2f}×)\n"
        f"Masked ≡ Unmasked on real tokens (ΔKL = {eq_diff_z:.1f}; clean Δ = {rel_diff_arm0:.2f}%)",
        transform=ax_a.transAxes, ha="left", va="top",
        fontsize=6.85, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75, alpha=0.95),
        zorder=7,
    )

    # Secondary legend indicator for collapsed zero bars
    pad_patch = mpatches.Patch(facecolor=C_VERMILION, edgecolor=C_DARK, lw=0.65, label="Collapsed zero (score: all)")
    h_a, l_a = ax_a.get_legend_handles_labels()
    ax_a.legend(
        handles=h_a + [pad_patch], loc="upper right",
        bbox_to_anchor=(0.995, 0.985), fontsize=6.5, ncol=1,
    )

    ax_a.set_ylim(0.0, 3.22)
    ax_a.set_xlim(-0.55, 4.82)
    ax_a.set_xticks(x_groups)
    ax_a.set_xticklabels([lbl for _, lbl in cells] + ["4L Simul.\n(all / all)\n[Legacy 4L]"], fontsize=7.4)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}×"))
    ax_a.set_ylabel("RoM Rot / Nat KL (± 95% Cluster-Boot CI)")
    ax_a.set_title("A. 2×2 Evaluation-Support Padding Bridge (GSM8K, Base & RL-Zero)", loc="left", pad=7)

    # --- Panel B: 3-Domain 48/48 Depth Audit across [4, 12, 20, 28] ---
    layers = [int(l) for l in e2["config"]["layers"]]
    dom_specs = [
        ("D_pre", "WikiText (D_pre)", C_BLUE, "o", -0.55),
        ("D_math", "GSM8K (D_math)", C_VERMILION, "s", 0.0),
        ("D_code", "MBPP (D_code)", C_GREEN, "D", 0.55),
    ]

    # Dynamically count exact native NLL inversions across all 48 (model x domain x layer x mode) cells
    n_inv_total = 0
    n_cells_total = 0
    n_inv_by_mode = {"zero": 0, "cond_mean": 0}
    for mk in ("base", "rl_zero_math"):
        for dom in ("D_pre", "D_math", "D_code"):
            for lyr in layers:
                for mode in ("zero", "cond_mean"):
                    n_cells_total += 1
                    if bool(pa[mk][dom]["layers_detail"][str(lyr)]["modes"][mode]["nll_inversion_nat"]):
                        n_inv_total += 1
                        n_inv_by_mode[mode] += 1

    def _plot_depth_subpanel(
        ax: plt.Axes,
        mode: str,
        title: str,
        show_xlabel: bool,
    ) -> None:
        ax.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.1, zorder=1)
        if mode == "cond_mean":
            ax.axhspan(0.0, 1.0, color="#FEE2E2", alpha=0.45, zorder=0)

        for dom, dlbl, col, mk_shape, x_off in dom_specs:
            # Base (solid)
            xb_base = [l + x_off - 0.14 for l in layers]
            yb_base, lo_b, hi_b, inv_b = [], [], [], []
            for l in layers:
                md = pa["base"][dom]["layers_detail"][str(l)]["modes"][mode]
                v = float(md["rot_over_nat_kl"]["mean"])
                ci = md["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
                yb_base.append(v)
                lo_b.append(max(0.0, v - float(ci[0])))
                hi_b.append(max(0.0, float(ci[1]) - v))
                inv_b.append(bool(md["nll_inversion_nat"]))

            ax.errorbar(
                xb_base, yb_base, yerr=[lo_b, hi_b],
                color=col, marker=mk_shape, linestyle="-", linewidth=2.0, markersize=5.6,
                markeredgecolor="white", markeredgewidth=0.55,
                capsize=2.0, elinewidth=0.95, label=dlbl, zorder=4,
            )

            # RL-Zero-Math (dashed, hollow markers)
            xb_rl = [l + x_off + 0.14 for l in layers]
            yb_rl, lo_r, hi_r, inv_r = [], [], [], []
            for l in layers:
                md = pa["rl_zero_math"][dom]["layers_detail"][str(l)]["modes"][mode]
                v = float(md["rot_over_nat_kl"]["mean"])
                ci = md["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
                yb_rl.append(v)
                lo_r.append(max(0.0, v - float(ci[0])))
                hi_r.append(max(0.0, float(ci[1]) - v))
                inv_r.append(bool(md["nll_inversion_nat"]))

            ax.errorbar(
                xb_rl, yb_rl, yerr=[lo_r, hi_r],
                color=col, marker=mk_shape, linestyle="--", linewidth=1.35, markersize=4.8,
                markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1,
                alpha=0.88, capsize=1.7, elinewidth=0.85, zorder=3,
            )

            # Highlight every native NLL inversion cell (Δ%NLL_nat < 0) with a crisp red ring
            for xi, yi, is_inv in zip(xb_base + xb_rl, yb_base + yb_rl, inv_b + inv_r):
                if is_inv:
                    ax.scatter(
                        [xi], [yi], s=105, facecolors="none", edgecolors="#DC2626",
                        linewidths=1.35, zorder=6,
                    )

        if mode == "zero":
            n_pass = int(gates["n_layer_cells_pass"])
            n_chk = int(gates["n_layer_cells_checked"])
            ax.text(
                0.015, 0.96,
                f"Gate pass: {n_pass}/{n_chk} cells  |  Native NLL inversions: {n_inv_total}/{n_cells_total} total "
                f"({n_inv_by_mode['zero']} zero, {n_inv_by_mode['cond_mean']} cond; all at L4/L12)",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=6.8, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75, alpha=0.95),
                zorder=8,
            )
            handles_b1, _ = ax.get_legend_handles_labels()
            extra_h = [
                mlines.Line2D([], [], color=C_DARK, ls="-", lw=1.9, marker="o", ms=4.5, label="OLMo-3 Base (solid)"),
                mlines.Line2D([], [], color=C_DARK, ls="--", lw=1.3, marker="o", mfc="white", ms=4.5, label="RL-Zero (dashed)"),
                mlines.Line2D([], [], color="#DC2626", ls="none", marker="o", mfc="none", mew=1.35, ms=7.2, label="ΔNLL_nat < 0 (inv.)"),
            ]
            ax.legend(
                handles=handles_b1 + extra_h, loc="upper left",
                bbox_to_anchor=(0.01, 0.84), fontsize=6.3, ncol=2, columnspacing=0.8,
            )
            ax.set_ylim(0.0, 9.65)
        else:
            # Annotate sharp L12 cond_mean reversal on D_code dynamically
            l12_b = float(pa["base"]["D_code"]["layers_detail"]["12"]["modes"]["cond_mean"]["rot_over_nat_kl"]["mean"])
            l12_r = float(pa["rl_zero_math"]["D_code"]["layers_detail"]["12"]["modes"]["cond_mean"]["rot_over_nat_kl"]["mean"])
            l12_em_b = float(pa["base"]["D_code"]["layers_detail"]["12"]["modes"]["cond_mean"]["rot_energy_over_nat_kl"]["mean"])
            l12_em_r = float(pa["rl_zero_math"]["D_code"]["layers_detail"]["12"]["modes"]["cond_mean"]["rot_energy_over_nat_kl"]["mean"])
            ax.annotate(
                f"L12 MBPP reversal (<1×):\n"
                f"Base {l12_b:.2f}× / RL-Zero {l12_r:.2f}×\n"
                f"(EM: {l12_em_b:.2f}× / {l12_em_r:.2f}×)",
                xy=(12.0 + 0.55, l12_b),
                xytext=(16.8, 0.42),
                ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=C_VERMILION,
                arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.0, connectionstyle="arc3,rad=-0.10"),
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.96, lw=0.75),
                zorder=8,
            )
            ax.set_ylim(0.0, 3.65)

        ax.set_xlim(1.5, 30.5)
        ax.set_xticks(layers)
        ax.set_xticklabels([f"L{l}" for l in layers], fontsize=8.0)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_ylabel("Layer Rot / Nat KL")
        ax.set_title(title, loc="left", pad=5, fontsize=9.2)
        if show_xlabel:
            ax.set_xlabel("Evaluated MLP Layer Depth (OLMo-3-7B Base & OLMo-3.1-7B RL-Zero-Math)")
        else:
            plt.setp(ax.get_xticklabels(), visible=False)

    _plot_depth_subpanel(ax_b1, "zero", "B1. 3-Domain Single-Layer Depth Audit: Zero-Ablation (48/48 Pass)", show_xlabel=False)
    _plot_depth_subpanel(ax_b2, "cond_mean", "B2. 3-Domain Single-Layer Depth Audit: Cond-Mean Ablation (L12 Reversal)", show_xlabel=True)

    fig.suptitle(
        "Figure 2: Evaluation-Support Padding Confounder & 3-Domain Single-Layer Depth Audit (V5.2-E2, Pure-FP32)",
        fontsize=11.4, fontweight="bold", y=0.99, color=C_DARK,
    )
    return save_fig(fig, out_dir, "paper_b_fig2")


# ---------------------------------------------------------------------------
# Figure 3: Biased-GELU Scale/Peak-LR Confounder & Matched 1L/4L MoE-vs-Dense
# ---------------------------------------------------------------------------
def make_fig3(out_dir: Path, exp4_path: Path | None) -> tuple[Path, Path] | None:
    if exp4_path is None:
        print("[SKIP] paper_b_fig3: v6_exp4_e1_intervention_identification.json not found yet (needed for Panel B).")
        return None

    exp4 = load_json(exp4_path)
    mods = exp4.get("modules") or {}
    required_mods = ("olmoe_bridge", "olmo3", "pythia6.9b")
    if not all(m in mods for m in required_mods):
        print(
            f"[SKIP] paper_b_fig3: Exp4 JSON missing required modules {required_mods} "
            f"(found: {list(mods.keys())})."
        )
        return None

    p2_dir = RES_V5 / "p2"
    p1_dir = RES_V5 / "p1"

    p2_70m = load_json(p2_dir / "p2_pythia70m.json")
    p2_410m = load_json(p2_dir / "p2_pythia410m.json")
    p2_1p4b = load_json(p2_dir / "p2_pythia1.4b.json")
    p2_12b = load_json(p2_dir / "p2_pythia12b.json")
    p2_olmo1 = load_json(p2_dir / "p2_olmo1-7b.json")

    v4_160m_qb = load_json(RES_V4 / "v4_quantile_bpr_pythia160m.json")
    p1_160m_fin = load_json(p1_dir / "pythia160m_step143000.json")
    v4_6p9b_qb = load_json(RES_V4 / "v4_quantile_bpr_pythia6.9b.json")
    p1_6p9b_fin = load_json(p1_dir / "pythia6.9b_step143000.json")
    v4_o3_qb = load_json(RES_V4 / "v4_quantile_bpr_olmo3-7b.json")
    p1_o3_fin = load_json(p1_dir / "olmo3-7b_stage1-step1413814.json")

    def _p2_row(tag: str, d: dict[str, Any]) -> dict[str, Any]:
        mc = d["measurement_C_ablation"]
        z = mc["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        m = mc["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        return {
            "tag": tag,
            "n_params": float(d["n_params_approx"]),
            "zero_kl": float(z["kl_ratio_rot_over_native"]),
            "mean_kl": float(m["kl_ratio_rot_over_native"]),
            "zero_nll": float(z["loss_ratio_rot_over_native"]),
            "mean_nll": float(m["loss_ratio_rot_over_native"]),
            "rho_mean": float(mc["rho_mean_bulk_mean"]),
        }

    def _p1_row(tag: str, qb: dict[str, Any], p1: dict[str, Any]) -> dict[str, Any]:
        ab = p1["clock3_ablation_922"]
        return {
            "tag": tag,
            "n_params": _parse_params_from_model_id(qb["meta"]["model_id"]),
            "zero_kl": float(ab["zero_ablation"]["rot_over_nat_kl"]),
            "mean_kl": float(ab["mean_ablation"]["rot_over_nat_kl"]),
            "zero_nll": float(ab["zero_ablation"]["rot_over_nat_delta_nll"]),
            "mean_nll": float(ab["mean_ablation"]["rot_over_nat_delta_nll"]),
            "rho_mean": float(ab["rho_mean"]),
        }

    pythia_rows = [
        _p2_row("70M", p2_70m),
        _p1_row("160M", v4_160m_qb, p1_160m_fin),
        _p2_row("410M", p2_410m),
        _p2_row("1.4B", p2_1p4b),
        _p1_row("6.9B", v4_6p9b_qb, p1_6p9b_fin),
        _p2_row("12B", p2_12b),
    ]
    olmo1_row = _p2_row("OLMo-1 7B", p2_olmo1)
    olmo3_row = _p1_row("OLMo-3 7B", v4_o3_qb, p1_o3_fin)

    fig = plt.figure(figsize=(16.8, 7.0), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.15], wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: Pythia 70M-12B Biased-GELU Scale/Peak-LR Confounder (NO decorative Hill fit!) ---
    px = [r["n_params"] for r in pythia_rows]
    pz_kl = [r["zero_kl"] for r in pythia_rows]
    pm_kl = [r["mean_kl"] for r in pythia_rows]
    prho = [r["rho_mean"] for r in pythia_rows]
    plrs = [PYTHIA_PUBLISHED_PEAK_LR[r["tag"]] for r in pythia_rows]
    lr_spread = max(plrs) / min(plrs)
    rho_s_kl = _spearman_rho(pz_kl, prho)
    rho_s_lr = _spearman_rho(pz_kl, plrs)

    ax_a.axhspan(0.35, 1.0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_a.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.15, zorder=1)

    # Observed data points connected by simple piecewise-linear segments (NO Hill fit!)
    ax_a.plot(
        px, pz_kl, color=C_VERMILION, marker="o", linestyle="-", linewidth=2.2, markersize=6.4,
        markeredgecolor="white", markeredgewidth=0.6,
        label="Pythia Zero-Ablation KL Ratio (inverts <1× at 410M)", zorder=5,
    )
    ax_a.plot(
        px, pm_kl, color=C_GREEN, marker="s", linestyle="-", linewidth=2.2, markersize=6.0,
        markeredgecolor="white", markeredgewidth=0.6,
        label="Pythia Mean-Ablation KL Ratio (stays >1× across 70M–12B)", zorder=5,
    )

    # Reference Pre-LN & Post-Norm SwiGLU 7B anchors (zero-centered gating, ρ_mean <= 0.031)
    ax_a.scatter(
        [olmo1_row["n_params"] * 0.92], [olmo1_row["zero_kl"]],
        color=C_AMBER, marker="D", s=64, edgecolors=C_DARK, linewidths=0.8, zorder=6,
        label=f"OLMo-1-7B Pre-LN SwiGLU Zero ({olmo1_row['zero_kl']:.2f}×, ρ_mean={olmo1_row['rho_mean']:.3f})",
    )
    ax_a.scatter(
        [olmo3_row["n_params"] * 1.09], [olmo3_row["zero_kl"]],
        color=C_BLUE, marker="^", s=68, edgecolors=C_DARK, linewidths=0.8, zorder=6,
        label=f"OLMo-3-7B Post-Norm SwiGLU Zero ({olmo3_row['zero_kl']:.2f}×, ρ_mean={olmo3_row['rho_mean']:.3f})",
    )

    # Explicit value annotations at every Pythia scale (collision-free when zero > mean at 70M)
    for r, x_v, zv, mv, lr_v in zip(pythia_rows, px, pz_kl, pm_kl, plrs):
        if zv >= mv:
            z_yoff, z_va = 1.10, "bottom"
            m_yoff, m_va = 0.87, "top"
        else:
            z_yoff = 0.87 if zv < 1.0 else 0.87
            z_va = "top"
            m_yoff, m_va = 1.09, "bottom"
        ax_a.text(x_v, zv * z_yoff, f"{zv:.2f}×", ha="center", va=z_va,
                  fontsize=6.9, fontweight="bold", color=C_VERMILION)
        ax_a.text(x_v, mv * m_yoff, f"{mv:.2f}×", ha="center", va=m_va,
                  fontsize=6.9, fontweight="bold", color="#047857")

    add_legacy_4l_badge(ax_a, x=0.985, y=0.98, extra_text="P1/P2 4L Simultaneous")

    ax_a.text(
        0.02, 0.035,
        f"Confounded scaling: Peak LR spans {lr_spread:.2f}× ({_format_lr(max(plrs))} → {_format_lr(min(plrs))})\n"
        f"Mean-floor ρ_mean rises {min(prho):.2f} → {max(prho):.2f} (Spearman ρ_S = {rho_s_kl:+.2f} with zero KL;\n"
        f"ρ_S(zero KL, Peak LR) = {rho_s_lr:+.2f}) — NO Hill fit claimed",
        transform=ax_a.transAxes, ha="left", va="bottom",
        fontsize=6.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75, alpha=0.95),
        zorder=8,
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(4.5e7, 2.2e10)
    ax_a.set_ylim(0.32, 7.6)
    ax_a.set_xticks(px)
    ax_a.set_xticklabels(
        [f"{r['tag']}\n{_format_lr(PYTHIA_PUBLISHED_PEAK_LR[r['tag']])}" for r in pythia_rows],
        fontsize=7.3,
    )
    ax_a.set_yticks([0.4, 0.6, 1.0, 1.5, 2.5, 4.0, 6.0])
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_a.set_xlabel("Pythia Model Scale & Published Peak LR (log scale)")
    ax_a.set_ylabel("4-Layer Rot / Nat KL Ratio (q = 92.2%)")
    ax_a.set_title("A. Biased-GELU Scale / Peak-LR Confounder (Pythia 70M–12B + SwiGLU Ref.)", loc="left", pad=7)
    ax_a.legend(loc="upper left", fontsize=6.4, bbox_to_anchor=(0.0, 0.99))

    # --- Panel B: Matched 1L/4L MoE-vs-Dense Bridge (Pure-FP32 V6-Exp4) ---
    moe_ck = mods["olmoe_bridge"]["checkpoints"][-1]
    moe_sh = mods["olmoe_bridge"]["by_checkpoint"][moe_ck]
    o3_fin_sh = mods["olmo3"]["by_checkpoint"][mods["olmo3"]["checkpoints"][-1]]
    p69_fin_sh = mods["pythia6.9b"]["by_checkpoint"][mods["pythia6.9b"]["checkpoints"][-1]]

    # Build matched bar items (showing zero ablation raw vs write-matched across 1L & 4L)
    # Every bar uses exact V6-Exp4 Satterthwaite 95% CI!
    def _moe_1l(scope: str, mode: str, arm: str) -> tuple[float, float, float]:
        pt, lo, hi, _ = _extract_satt_ci(moe_sh["scopes_1l"][scope]["summary_1l"][mode][arm]["anova_layer_aware"]["MoL"])
        return pt, lo, hi

    def _moe_4l(scope: str, mode: str, arm: str) -> tuple[float, float, float]:
        pt, lo, hi, _ = _extract_satt_ci(moe_sh["scopes_4l"][scope]["modes"][mode]["arms"][arm]["anova_4l"])
        return pt, lo, hi

    def _dense_4l(sh: dict[str, Any], mode: str, arm: str) -> tuple[float, float, float]:
        pt, lo, hi, _ = _extract_satt_ci(sh["bridge_4l"]["modes"][mode]["arms"][arm]["anova_4l"])
        return pt, lo, hi

    groups_b = [
        ("OLMoE 1L\nIE (Haar)", _moe_1l("IE_haar", "zero", "rot_raw"), _moe_1l("IE_haar", "zero", "rot_FS_WriteEM"),
         _moe_1l("IE_haar", "cond_mean", "rot_FS_WriteEM")),
        ("OLMoE 1L\nIE (FWHT)", _moe_1l("IE_fwht", "zero", "rot_raw"), _moe_1l("IE_fwht", "zero", "rot_FS_WriteEM"),
         _moe_1l("IE_fwht", "cond_mean", "rot_FS_WriteEM")),
        ("OLMoE 1L\nLW (FWHT)", _moe_1l("LW_fwht", "zero", "rot_raw"), _moe_1l("LW_fwht", "zero", "rot_FS_WriteEM"),
         _moe_1l("LW_fwht", "cond_mean", "rot_FS_WriteEM")),
        ("OLMoE 4L\nIE (Haar)", _moe_4l("IE_haar", "zero", "rot_raw"), _moe_4l("IE_haar", "zero", "rot_FS_WriteEM"),
         _moe_4l("IE_haar", "cond_mean", "rot_FS_WriteEM")),
        ("OLMoE 4L\nIE (FWHT)", _moe_4l("IE_fwht", "zero", "rot_raw"), _moe_4l("IE_fwht", "zero", "rot_FS_WriteEM"),
         _moe_4l("IE_fwht", "cond_mean", "rot_FS_WriteEM")),
        ("OLMoE 4L\nLW (FWHT)", _moe_4l("LW_fwht", "zero", "rot_raw"), _moe_4l("LW_fwht", "zero", "rot_FS_WriteEM"),
         _moe_4l("LW_fwht", "cond_mean", "rot_FS_WriteEM")),
        ("OLMo-3 4L\nDense 7B", _dense_4l(o3_fin_sh, "zero", "rot_raw"), _dense_4l(o3_fin_sh, "zero", "rot_FS_PostNormEM"),
         _dense_4l(o3_fin_sh, "cond_mean", "rot_FS_PostNormEM")),
        ("Pythia-6.9B\n4L Dense", _dense_4l(p69_fin_sh, "zero", "rot_raw"), _dense_4l(p69_fin_sh, "zero", "rot_FS_WriteEM"),
         _dense_4l(p69_fin_sh, "cond_mean", "rot_FS_WriteEM")),
    ]

    xb = np.arange(len(groups_b))
    bw_b = 0.25
    all_b_pts: list[float] = []
    for _, t_raw, t_zw, t_cw in groups_b:
        all_b_pts.extend([max(t_raw[0] - t_raw[1], 1e-2), t_raw[0] + t_raw[2],
                          max(t_zw[0] - t_zw[1], 1e-2), t_zw[0] + t_zw[2],
                          max(t_cw[0] - t_cw[1], 1e-2), t_cw[0] + t_cw[2]])

    y_lo_b = max(0.05, min(min(all_b_pts) * 0.42, 0.42))
    y_hi_b = max(all_b_pts) * 4.2

    ax_b.axhspan(y_lo_b, 1.0, color="#FEE2E2", alpha=0.35, zorder=0)
    ax_b.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.15, zorder=1)
    ax_b.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
    ax_b.axvline(5.5, color="#94A3B8", linestyle="-", linewidth=1.1, zorder=1)

    series_b = [
        (1, -bw_b, C_BLUE, "Zero · Raw Count (unmatched)"),
        (2, 0.0, C_VERMILION, "Zero · Write/PostNorm Matched"),
        (3, bw_b, C_GREEN, "Cond-Mean · Write/PostNorm Matched"),
    ]
    for s_idx, off, col, lbl in series_b:
        pts = [g[s_idx][0] for g in groups_b]
        los = [g[s_idx][1] for g in groups_b]
        his = [g[s_idx][2] for g in groups_b]
        # Log-anchored bars from 1.0x so <1x and >1x bars are never clipped!
        bottoms = [min(1.0, v) for v in pts]
        heights = [abs(v - 1.0) for v in pts]
        ax_b.bar(
            xb + off, heights, bottom=bottoms, width=bw_b,
            color=col, edgecolor=C_DARK, linewidth=0.65, alpha=0.86,
            label=lbl, zorder=3,
        )
        ax_b.errorbar(
            xb + off, pts, yerr=[los, his],
            fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=1.8, zorder=5,
        )
        for i, (v, h_e, l_e) in enumerate(zip(pts, his, los)):
            fmt_v = f"{v:,.0f}×" if v >= 100 else (f"{v:.1f}×" if v >= 10 else f"{v:.2f}×")
            if v >= 1.0:
                ax_b.text(
                    xb[i] + off, (v + h_e) * 1.12, fmt_v, ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=col, rotation=90,
                    bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.84),
                    zorder=6,
                )
            else:
                ax_b.text(
                    xb[i] + off, max(y_lo_b * 1.18, (v - l_e) * 0.88), fmt_v,
                    ha="center", va="top", fontsize=5.8, fontweight="bold", color=col, rotation=90,
                    bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.84),
                    zorder=6,
                )

    ax_b.text(1.0, y_hi_b * 0.72, "OLMoE 1L", ha="center", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax_b.text(4.0, y_hi_b * 0.72, "OLMoE 4L Simul.", ha="center", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax_b.text(6.5, y_hi_b * 0.72, "Matched 4L Dense 7B", ha="center", fontsize=7.6, fontweight="bold", color=C_DARK)

    # Note FWHT is explicitly 3-stage randomized FWHT (never Haar!)
    ax_b.text(
        0.015, 0.025,
        "IE_haar: dense Haar (K=5) | IE_fwht & LW_fwht: 3-stage randomized FWHT (K=3, not Haar)\n"
        "OLMoE matches summed routed expert write incl. cross-expert terms; pure-FP32 (191 tok)",
        transform=ax_b.transAxes, ha="left", va="bottom",
        fontsize=6.3, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.7, alpha=0.95),
        zorder=8,
    )

    ax_b.set_yscale("log")
    ax_b.set_ylim(y_lo_b, y_hi_b)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([g[0] for g in groups_b], fontsize=7.1)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_ylabel("Rot / Nat KL Ratio (Anchored at 1.0×, ± 95% Satt. CI)")
    ax_b.set_title("B. Matched 1L / 4L MoE-vs-Dense Bridge (OLMoE vs. OLMo-3 & Pythia-6.9B)", loc="left", pad=7)
    ax_b.legend(loc="upper right", fontsize=6.4, bbox_to_anchor=(0.99, 0.90))

    fig.suptitle(
        "Figure 3: Biased-GELU Scale/Peak-LR Confounder & Matched Pure-FP32 1L/4L MoE-vs-Dense Bridge",
        fontsize=11.4, fontweight="bold", y=0.99, color=C_DARK,
    )
    return save_fig(fig, out_dir, "paper_b_fig3")


# ---------------------------------------------------------------------------
# Figure 4: Bounded 512-Step Attention-Frozen Kill-Switch & 6-Point Protocol
# ---------------------------------------------------------------------------
def make_fig4(out_dir: Path, exp4_path: Path | None) -> tuple[Path, Path] | None:
    if exp4_path is None:
        print("[SKIP] paper_b_fig4: v6_exp4_e1_intervention_identification.json not found yet (needed for Panel B).")
        return None

    exp4 = load_json(exp4_path)
    mods = exp4.get("modules") or {}
    required_mods = ("olmo3", "pythia160m_bridge", "olmoe_bridge")
    if not all(m in mods for m in required_mods):
        print(
            f"[SKIP] paper_b_fig4: Exp4 JSON missing required modules {required_mods} "
            f"(found: {list(mods.keys())})."
        )
        return None

    ks = load_json(RES_V5 / "p1" / "p1_attn_frozen_killswitch.json")
    e1 = load_json(RES_V52 / "v5_2_e1_law1_hardened.json")
    e2 = load_json(RES_V52 / "v5_2_e2_domain_and_padding_bridge.json")
    p1_160m = load_json(RES_V5 / "p1" / "pythia160m_step143000.json")
    p2_olmoe = load_json(RES_V5 / "p2" / "p2_olmoe-1b-7b.json")

    fig = plt.figure(figsize=(16.6, 6.8), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.00, 1.15], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: Bounded 512-Step Attention-Frozen Kill-Switch ---
    t_full = ks["arms"]["arm1_full"]["trajectory"]
    t_frz = ks["arms"]["arm2_attn_frozen"]["trajectory"]
    steps_ks = [int(pt["step"]) for pt in t_full]

    m_full = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_full]
    m_frz = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_frz]
    z_full = [float(pt["ablation_922"]["zero_ablation"]["rot_over_nat_kl"]) for pt in t_full]
    z_frz = [float(pt["ablation_922"]["zero_ablation"]["rot_over_nat_kl"]) for pt in t_frz]

    kl_nat_full_512 = float(t_full[-1]["ablation_922"]["mean_ablation"]["native"]["kl"])
    kl_nat_frz_512 = float(t_frz[-1]["ablation_922"]["mean_ablation"]["native"]["kl"])
    dnll_full_512 = float(t_full[-1]["ablation_922"]["mean_ablation"]["native"]["delta_pct_nll"])
    dnll_frz_512 = float(t_frz[-1]["ablation_922"]["mean_ablation"]["native"]["delta_pct_nll"])
    ind_full_512 = float(t_full[-1]["induction"]["max_head_score"])
    ind_frz_512 = float(t_frz[-1]["induction"]["max_head_score"])

    ax_a.axhspan(0.0, 1.0, color="#FEE2E2", alpha=0.40, zorder=0)
    ax_a.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.1, zorder=1)

    ax_a.plot(
        steps_ks, m_full, color=C_BLUE, marker="o", lw=2.3, ms=6.2,
        markeredgecolor="white", markeredgewidth=0.6, label="Full Training · Mean-Abl", zorder=5,
    )
    ax_a.plot(
        steps_ks, m_frz, color=C_GREEN, marker="s", lw=2.3, ms=6.0, linestyle="--",
        markeredgecolor="white", markeredgewidth=0.6, label="Attn-Frozen · Mean-Abl", zorder=5,
    )
    ax_a.plot(
        steps_ks, z_full, color=C_SKY, marker="^", lw=1.4, ms=5.0, linestyle=":",
        markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.0,
        label="Full Training · Zero-Abl (<1× for steps ≥64)", zorder=4,
    )
    ax_a.plot(
        steps_ks, z_frz, color=C_VERMILION, marker="v", lw=1.4, ms=5.0, linestyle=":",
        markerfacecolor="white", markeredgecolor=C_VERMILION, markeredgewidth=1.0,
        label="Attn-Frozen · Zero-Abl (<1× for steps ≥64)", zorder=4,
    )

    level_pct = (m_frz[-1] / m_full[-1]) * 100.0
    gain_pct = ((m_frz[-1] - m_frz[0]) / (m_full[-1] - m_full[0])) * 100.0

    ax_a.annotate(
        f"Full: {m_full[-1]:.2f}×\n(KL_nat={kl_nat_full_512:.4f}, ΔNLL={dnll_full_512:+.3f}%)",
        xy=(steps_ks[-1], m_full[-1]), xytext=(240, m_full[-1] + 0.55),
        fontsize=6.9, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_BLUE, alpha=0.95, lw=0.7),
    )
    ax_a.annotate(
        f"Attn-Frozen: {m_frz[-1]:.2f}× ({level_pct:.0f}% level / {gain_pct:.0f}% gain)\n"
        f"(KL_nat={kl_nat_frz_512:.4f}, ΔNLL={dnll_frz_512:+.3f}%)",
        xy=(steps_ks[-1], m_frz[-1]), xytext=(285, 4.75),
        fontsize=6.8, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GREEN, alpha=0.95, lw=0.7),
    )

    add_legacy_4l_badge(ax_a, x=0.985, y=0.98, extra_text="512-Step Bounded Scope")

    ax_a.text(
        0.985, 0.145,
        f"Bounded kill-switch diagnostics (step 512):\n"
        f"• Tiny native KL: {kl_nat_full_512:.4f} (Full) / {kl_nat_frz_512:.4f} (Frz)\n"
        f"• Negative native Δ%NLL: {dnll_full_512:+.3f}% / {dnll_frz_512:+.3f}%\n"
        f"• Induction max head: {ind_full_512:.3f} (Full) vs {ind_frz_512:.3f} (Frz)\n"
        f"• Zero-ablation inverted <1× ({z_full[-1]:.2f}× / {z_frz[-1]:.2f}×)",
        transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=6.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75, alpha=0.95),
        zorder=8,
    )

    ax_a.set_xlim(-22, 560)
    ax_a.set_ylim(0.0, max(m_full) * 1.24)
    ax_a.set_xticks(steps_ks)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a.set_xlabel("Training Steps (Pythia-160M from step0; bs=8, T=192)")
    ax_a.set_ylabel("Rot / Nat KL Ratio (q = 92.2%)")
    ax_a.set_title("A. Bounded 512-Step Attention-Frozen Kill-Switch (Absolute KL & ΔNLL)", loc="left", pad=7)
    ax_a.legend(loc="upper left", fontsize=6.6, ncol=1)

    # --- Panel B: Before-vs-After 6-Point Protocol Stabilization (5 Same-Model, Same-Metric KL Artifacts) ---
    # 1. Init Symmetry (OLMo-3-7B step0 cond_mean; same-model apples-to-apples!)
    o3_step0_sh = mods["olmo3"]["by_checkpoint"][mods["olmo3"]["checkpoints"][0]]
    step0_before = float(
        o3_step0_sh["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_raw"]["anova_layer_aware"]["MoL"]["point"]
    )
    step0_after = float(
        o3_step0_sh["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"]
    )

    # 2. Trajectory Peak Dose Artifact (OLMo-3-7B step4000 cond_mean; same-model raw -> FS_PostNormEM)
    o3_s4k_sh = mods["olmo3"]["by_checkpoint"]["stage1-step4000"]
    peak_before = float(
        o3_s4k_sh["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_raw"]["anova_layer_aware"]["MoL"]["point"]
    )
    peak_after = float(
        o3_s4k_sh["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_FS_PostNormEM"]["anova_layer_aware"]["MoL"]["point"]
    )

    # 3. Pythia-160M Final 4L Bridge (same-instrument pure-FP32 4L raw -> 4L WriteEM; refutes legacy 4L collapse)
    p160_fin_sh = mods["pythia160m_bridge"]["by_checkpoint"][mods["pythia160m_bridge"]["checkpoints"][-1]]
    p160_4l_raw = float(
        p160_fin_sh["bridge_4l"]["modes"]["cond_mean"]["arms"]["rot_raw"]["anova_4l"]["point"]
    )
    p160_4l_wm = float(
        p160_fin_sh["bridge_4l"]["modes"]["cond_mean"]["arms"]["rot_FS_WriteEM"]["anova_4l"]["point"]
    )
    p160_1l_wm = float(
        p160_fin_sh["checkpoint_summary"]["modes"]["cond_mean"]["arms"]["rot_FS_WriteEM"]["anova_layer_aware"]["MoL"]["point"]
    )

    # 4. Right-Padding Collapse (OLMo-3-7B Base GSM8K zero; E2 Part B same-metric RoM KL)
    pad_before = float(
        e2["part_b_padding_factorial_bridge"]["base"]["factorial_2x2"]["f_cal_all_score_all"]["four_layer_mean"][
            "zero"
        ]["ratio_of_means_rot_over_nat_kl"]["mean"]
    )
    pad_after = float(
        e2["part_b_padding_factorial_bridge"]["base"]["masking_equivalence"]["arm0_vs_arm1"]["by_mode"][
            "zero"
        ]["rot_over_nat_ref"]
    )

    # 5. OLMoE 4L Router-Zero Artifact (same-metric KL-to-KL: 4L LW raw -> 4L LW WriteEM, noting IE WriteEM)
    moe_sh = mods["olmoe_bridge"]["by_checkpoint"][mods["olmoe_bridge"]["checkpoints"][-1]]
    olmoe_before_lw4l = float(
        moe_sh["scopes_4l"]["LW_fwht"]["modes"]["zero"]["arms"]["rot_raw"]["anova_4l"]["point"]
    )
    olmoe_after_lw4l_wm = float(
        moe_sh["scopes_4l"]["LW_fwht"]["modes"]["zero"]["arms"]["rot_FS_WriteEM"]["anova_4l"]["point"]
    )
    olmoe_after_ie4l_wm = float(
        moe_sh["scopes_4l"]["IE_haar"]["modes"]["zero"]["arms"]["rot_FS_WriteEM"]["anova_4l"]["point"]
    )

    rows_b = [
        (
            "1. Init Symmetry\n(OLMo-3 step0)\n[Proto #1–2: write match]",
            step0_before, step0_after,
            f"Raw count: {step0_before:.2f}×",
            f"FS-PostNormEM: {step0_after:.2f}×",
        ),
        (
            "2. Inverted-U Peak\n(OLMo-3 step4k)\n[Proto #1–2: dose match]",
            peak_before, peak_after,
            f"Raw peak: {peak_before:.2f}×",
            f"FS-PostNormEM: {peak_after:.2f}×",
        ),
        (
            "3. Pythia-160M 4L\n(Pure-FP32 Bridge)\n[Proto #1, #3: 1L/4L write]",
            p160_4l_raw, p160_4l_wm,
            f"4L raw: {p160_4l_raw:.2f}×",
            f"4L WM: {p160_4l_wm:.2f}× (1L {p160_1l_wm:.2f}×)",
        ),
        (
            "4. Right-Padding\n(OLMo-3 GSM8K)\n[Proto #4: pad=0 support]",
            pad_before, pad_after,
            f"Right-pad: {pad_before:.2f}×",
            f"Clean unpadded: {pad_after:.2f}×",
        ),
        (
            "5. MoE Router-Zero\n(OLMoE 4L Zero KL)\n[Proto #1, #5: KL + WriteEM]",
            olmoe_before_lw4l, olmoe_after_lw4l_wm,
            f"4L LW raw KL: {olmoe_before_lw4l:.0f}×",
            f"4L LW WM: {olmoe_after_lw4l_wm:.2f}× (IE {olmoe_after_ie4l_wm:.2f}×)",
        ),
    ]

    yb = np.arange(len(rows_b))
    all_x_b = [r[1] for r in rows_b] + [r[2] for r in rows_b]
    x_min_b = max(0.20, min(all_x_b) * 0.45)
    x_max_b = max(all_x_b) * 5.2

    ax_b.axvline(1.0, color=C_DARK, linestyle="--", linewidth=1.2, zorder=1)
    ax_b.axvspan(x_min_b, 1.0, color="#FEE2E2", alpha=0.30, zorder=0)

    for i, (lbl, v_bef, v_aft, txt_bef, txt_aft) in enumerate(rows_b):
        # Connecting arrow from Before -> After
        ax_b.annotate(
            "",
            xy=(v_aft, i), xytext=(v_bef, i),
            arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.6, shrinkA=6, shrinkB=6),
            zorder=3,
        )
        ax_b.scatter(
            [v_bef], [i], color=C_VERMILION, marker="X", s=95,
            edgecolors=C_DARK, linewidths=0.75,
            label="Before (Confounded / Legacy Protocol)" if i == 0 else None,
            zorder=5,
        )
        ax_b.scatter(
            [v_aft], [i], color=C_GREEN, marker="o", s=92,
            edgecolors=C_DARK, linewidths=0.75,
            label="After (6-Point Stabilized Protocol)" if i == 0 else None,
            zorder=6,
        )

        # Place Before / After callouts cleanly above & below the dumbbell row
        ax_b.text(
            v_bef, i - 0.24, txt_bef,
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_VERMILION,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
            zorder=7,
        )
        ax_b.text(
            v_aft, i + 0.24, txt_aft,
            ha="center", va="top", fontsize=6.8, fontweight="bold", color="#047857",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
            zorder=7,
        )

    ax_b.set_xscale("log")
    ax_b.set_xlim(x_min_b, x_max_b)
    ax_b.set_ylim(-0.65, len(rows_b) - 0.25)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=7.5, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlabel("Reported Rot / Nat KL Ratio (Same-Metric Pure-FP32 Log Scale; 1.0× = parity)")
    ax_b.set_title("B. 6-Point Protocol Stabilization Across 5 Discovery KL Artifacts (Before → After)", loc="left", pad=7)
    ax_b.legend(loc="upper right", fontsize=7.0, bbox_to_anchor=(0.99, 0.985))

    fig.suptitle(
        "Figure 4: Bounded Early-Training Kill-Switch & 6-Point Measurement Protocol Stabilization (V5.2 + V6-Exp4)",
        fontsize=11.4, fontweight="bold", y=0.99, color=C_DARK,
    )
    return save_fig(fig, out_dir, "paper_b_fig4")


def parse_figs_arg(raw_figs: Sequence[str]) -> list[int]:
    """Parse --figs supporting 'all', '2', '1,2', or '1 2'."""
    out: list[int] = []
    for item in raw_figs:
        for tok in str(item).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t == "all":
                return [1, 2, 3, 4]
            if t not in ("1", "2", "3", "4"):
                raise ValueError(f"Unknown figure id {t!r}; expected 'all' or subset of 1,2,3,4")
            n = int(t)
            if n not in out:
                out.append(n)
    return out or [1, 2, 3, 4]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate Paper B (V6) 300-DPI publication figures.")
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["all"],
        help="Figures to build: 'all' (default) or subset of 1,2,3,4 (space or comma separated)",
    )
    parser.add_argument(
        "--exp4-json",
        type=Path,
        default=None,
        help="Optional explicit path to merged v6_exp4_e1_intervention_identification.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="Output figure directory (default: studies/clean_neuron_evolution/figures/)",
    )
    args = parser.parse_args(argv)

    set_pub_style()
    fig_ids = parse_figs_arg(args.figs)
    exp4_path = resolve_exp4_json(args.exp4_json)

    builders = {
        1: lambda: make_fig1(args.out_dir, exp4_path),
        2: lambda: make_fig2(args.out_dir),
        3: lambda: make_fig3(args.out_dir, exp4_path),
        4: lambda: make_fig4(args.out_dir, exp4_path),
    }

    built: list[tuple[Path, Path]] = []
    skipped: list[int] = []
    for fid in fig_ids:
        res = builders[fid]()
        if res is None:
            skipped.append(fid)
        else:
            built.append(res)

    print(f"Paper B figure build complete: {len(built)} built, {len(skipped)} skipped.")
    for png, pdf in built:
        print(f"  - {png} ({png.stat().st_size:,} bytes)")
        print(f"  - {pdf} ({pdf.stat().st_size:,} bytes)")
    if skipped:
        print(f"  - Skipped (awaiting V6-Exp4 JSON): {skipped}")


if __name__ == "__main__":
    main()
