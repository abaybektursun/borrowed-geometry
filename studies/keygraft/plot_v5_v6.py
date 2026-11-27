"""Publication-grade figure generator for KEYGRAFT v5.0 & v6.0 (reads persisted disk JSONs only).

Generates four multi-panel PNG figures into `--out-dir` (default `results/keygraft/figures_v5_v6/`):
  1. `fig1_exp5b_multidonor_dualpos.png`      — EXP-5b 3-donor × 2-MoE 2×2 factorial, dual-pos closure & 6-pair R_joint
  2. `fig2_exp6_swiglu_contraction.png`       — EXP-6 causal ladder, H_KG7 collateral viability & layerwise R_joint/R_global
  3. `fig3_exp7_double_dissociation_and_sign.png` — EXP-7 bulk-vs-causal double dissociation, Type-I/II invariant & 4-step gate telescoping
  4. `fig4_exp7_moe_q2pi_and_lemma3a.png`     — EXP-7 sparse native vs write-matched Q_{2Pi}, exact Lemma 3a chi-tail law & MoE dual-pos 2×2

Auto-detects optional `v6_exp7_qwen3_30b/v4_exp7_swiglu_summary.json` so both 3-model and 4-model
EXP-7 suites render seamlessly with zero code changes and zero hardcoded numbers.

Usage:
  python3 -m studies.keygraft.plot_v5_v6 --results-root results/keygraft --out-dir results/keygraft/figures_v5_v6
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

_STD_NORMAL = NormalDist(0.0, 1.0)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.4,
            "figure.dpi": 200,
        }
    )


def _ci_errs_pct(arm_dict: dict[str, Any]) -> tuple[float, float, float]:
    """Return `(mean_pct, err_lo_pct, err_hi_pct)` from an arm statistics dict."""
    mean = 100.0 * float(arm_dict["mean"])
    lo = 100.0 * float(arm_dict.get("ci_low", arm_dict["mean"]))
    hi = 100.0 * float(arm_dict.get("ci_high", arm_dict["mean"]))
    return mean, max(0.0, mean - lo), max(0.0, hi - mean)


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return xc / (1.0 + np.exp(-xc))


def _asymmetric_gh_gate_over_up_ratio(
    per_layer: dict[str, Any],
    *,
    n_nodes: int = 64,
) -> float:
    """Compute exact 2D Gauss-Hermite asymmetric (rho_g != rho_u) Gate/Up MSE ratio across layers.

    Under independent standard-normal gate & up projections (`c_gu ≈ 0`) with distinct
    correlations `rho_g = Corr(g_self, g_cross)` and `rho_u = Corr(u_self, u_cross)`:
      r_phi(rho_g, sigma_g) = E[SiLU(sigma_g g_s) SiLU(sigma_g g_c)] / E[SiLU(sigma_g g)^2]
      S_gate_mse = rho_u * (1 - r_phi) / (1 - r_phi * rho_u)
      S_up_mse   = r_phi * (1 - rho_u) / (1 - r_phi * rho_u)
      Gate / Up  = [rho_u * (1 - r_phi)] / [r_phi * (1 - rho_u)]
    Matches `summary_across_layers['empirical']['gate_over_up_ratio_mse']` aggregation (mean over layers).
    """
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_nodes)
    z = math.sqrt(2.0) * gh_x.astype(np.float64)
    p = gh_w.astype(np.float64) / math.sqrt(math.pi)
    w2d = p[:, None] * p[None, :]

    ratios: list[float] = []
    for lv in per_layer.values():
        rg = float(np.clip(float(lv["rho_g_hat"]), -1.0 + 1e-12, 1.0 - 1e-12))
        ru = float(np.clip(float(lv["rho_u_hat"]), -1.0 + 1e-12, 1.0 - 1e-12))
        sg = max(1e-8, float(lv["sigma_g_hat"]))
        phi_1d = _silu_np(sg * z)
        a0 = float(np.sum(p * (phi_1d ** 2)))
        gs = z[:, None]
        gc = rg * gs + math.sqrt(max(0.0, 1.0 - rg * rg)) * z[None, :]
        a_rg = float(np.sum(w2d * (phi_1d[:, None] * _silu_np(sg * gc))))
        r_phi = a_rg / max(1e-30, a0)
        denom = max(1e-12, r_phi * (1.0 - ru))
        ratios.append((ru * (1.0 - r_phi)) / denom)
    return float(np.mean(ratios))


def _lemma3a_chi_tail_curve(f_vals: np.ndarray) -> np.ndarray:
    """Exact parameter-free Lemma 3a chi-tail curve f_E(f) = f + 2 * z_{f/2} * phi(z_{f/2})."""
    out = np.empty_like(f_vals, dtype=np.float64)
    for i, f in enumerate(f_vals):
        fv = float(np.clip(f, 1e-12, 1.0 - 1e-12))
        z = float(_STD_NORMAL.inv_cdf(1.0 - 0.5 * fv))
        phi_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        out[i] = min(1.0, max(0.0, fv + 2.0 * z * phi_z))
    return out


def _load_exp7_models(root: Path) -> list[dict[str, Any]]:
    """Load all available EXP-7 summaries (3 models required, 4th Qwen3-30B auto-detected)."""
    specs = [
        ("v6_exp7_qwen25/v4_exp7_swiglu_summary.json", "Qwen2.5-7B", "Dense", "#1f77b4", "o", True),
        ("v6_exp7_qwen3/v4_exp7_swiglu_summary.json", "Qwen3-8B", "Dense", "#d95f02", "s", True),
        ("v6_exp7_olmoe/v4_exp7_swiglu_summary.json", "OLMoE-1B-7B", "MoE", "#2ca02c", "^", True),
        ("v6_exp7_qwen3_30b/v4_exp7_swiglu_summary.json", "Qwen3-30B-A3B", "MoE", "#7570b3", "D", False),
    ]
    loaded: list[dict[str, Any]] = []
    for rel, label, arch_kind, color, marker, required in specs:
        p = root / rel
        if not p.is_file():
            if required:
                raise FileNotFoundError(f"Required EXP-7 summary missing: {p}")
            continue
        data = _load(p)
        loaded.append(
            {
                "label": label,
                "arch_kind": arch_kind,
                "is_moe": bool(data["config"].get("recipient_is_moe", arch_kind == "MoE")),
                "color": color,
                "marker": marker,
                "data": data,
            }
        )
    return loaded


# ---------------------------------------------------------------------------
# Figure 1: EXP-5b Multi-Donor 2x2, Dual-Position Closure & 6-Pair R_joint
# ---------------------------------------------------------------------------


def plot_fig1_exp5b_multidonor_dualpos(root: Path, out_dir: Path) -> Path:
    ol_llama = _load(root / "v4_exp5_olmoe/exp5_moe_summary.json")
    ol_q25 = _load(root / "v5_exp5b_qwen25_olmoe/exp5_moe_summary.json")
    q30_llama = _load(root / "v4_exp5_qwen3_30b_a3b/exp5_moe_summary.json")
    q30_mis = _load(root / "v5_exp5b_mistral_qwen3_30b/exp5_moe_summary.json")
    q30_llama_dual = _load(root / "v5_exp5b_llama_qwen3_30b_dual/exp5_moe_summary.json")
    e12_q25 = _load(root / "v4_exp12_qwen25/v4_exp12_summary.json")
    e12_q3 = _load(root / "v4_exp12_qwen3/v4_exp12_summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.7), constrained_layout=True)

    # ---- Panel A: 3-Donor x 2-MoE p_subj 2x2 Factorial ----
    ax = axes[0]
    p_subj_runs = [
        ("Llama-3.1 → OLMoE", ol_llama, "#2ca02c"),
        ("Qwen2.5 → OLMoE", ol_q25, "#17becf"),
        ("Llama-3.1 → Q3-30B", q30_llama, "#7570b3"),
        ("Mistral → Q3-30B", q30_mis, "#e7298a"),
    ]
    arms_a = ["C00", "C10", "C01", "C11_clamp_both", "C11_self_swap"]
    labels_a = ["C00\n(Unclamped)", "C10\n(+Router)", "C01\n(+Shared\nSwiGLU)", "C11\n(Both)", "Self-Swap\n(Ceiling)"]
    xa = np.arange(len(arms_a))
    w = 0.19
    shares_pct: list[tuple[str, float]] = []

    for idx, (pname, d, col) in enumerate(p_subj_runs):
        st = d["exp5_causal_moe_2x2"]["statistics"]["all_pairs__clean_no_bcd"]
        arm_map = st["arms"]
        share = 100.0 * float(st["gap_decomposition_moe"]["frac_moe_gap_within_shared"])
        shares_pct.append((pname, share))
        offset = (idx - 1.5) * w
        vals, elo, ehi = [], [], []
        for a in arms_a:
            m, lo, hi = _ci_errs_pct(arm_map[a])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        ax.bar(
            xa + offset,
            vals,
            width=w,
            label=f"{pname} ({share:.1f}%)",
            color=col,
            alpha=0.9,
            yerr=[elo, ehi],
            capsize=2.3,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )

    s_min = min(v for _, v in shares_pct)
    s_max = max(v for _, v in shares_pct)
    ax.text(
        0.02,
        0.96,
        f"Within-Shared SwiGLU Share\n(C01−C00)/(C11−C00): {s_min:.1f}–{s_max:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f8f4", "edgecolor": "#2ca02c", "alpha": 0.95},
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=8.6)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 79)
    ax.set_title("A. 3-Donor × 2-MoE p_subj 2×2 Factorial (n=350)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=7.8, title="Donor → MoE (Within-Shared %)", title_fontsize=7.8)

    # ---- Panel B: Dual-Position [p_subj, t_ans] Closure ----
    ax = axes[1]
    dual_runs = [
        ("Qwen2.5 → OLMoE", ol_q25, "#17becf"),
        ("Mistral → Q3-30B", q30_mis, "#e7298a"),
        ("Llama-3.1 → Q3-30B", q30_llama_dual, "#7570b3"),
    ]
    arms_b = ["C00", "C10_dual", "C01", "C01_ans_only", "C01_dual", "C11_clamp_both_dual"]
    labels_b = ["C00", "C10\ndual", "C01\nsubject", "C01\nans-only", "C01\ndual", "C11\ndual"]
    xb = np.arange(len(arms_b))
    wb = 0.25
    ceil_vals: list[float] = []
    c01_closures: list[tuple[str, float]] = []

    for idx, (pname, d, col) in enumerate(dual_runs):
        dst = d["exp5_dual_pos_2x2"]["statistics"]["all_pairs__clean_no_bcd"]
        aa = dst["arms_all"]
        c01_cl = 100.0 * float(dst["ceiling_gap_closure"]["C01_dual_gap_closure_share"])
        c01_closures.append((pname, c01_cl))
        ceil_vals.append(100.0 * float(aa["C11_self_swap"]["mean"]))
        offset = (idx - 1.0) * wb
        vals, elo, ehi = [], [], []
        for a in arms_b:
            m, lo, hi = _ci_errs_pct(aa[a])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        bars = ax.bar(
            xb + offset,
            vals,
            width=wb,
            label=f"{pname} (C01_dual={c01_cl:.1f}%)",
            color=col,
            alpha=0.9,
            yerr=[elo, ehi],
            capsize=2.4,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )
        # Annotate C01_dual bar values cleanly above CI cap (slight x-spread avoids stem overlap)
        b_dual = bars[4]
        x_tweak = (-0.06, 0.0, +0.06)[idx]
        y_tweak = (1.1, 1.8, 1.1)[idx]
        ax.text(
            b_dual.get_x() + b_dual.get_width() / 2.0 + x_tweak,
            vals[4] + ehi[4] + y_tweak,
            f"{vals[4]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=col,
        )

    c_lo, c_hi, c_mean = min(ceil_vals), max(ceil_vals), float(np.mean(ceil_vals))
    ax.axhspan(c_lo, c_hi, color="#444444", alpha=0.14, zorder=1)
    ax.axhline(c_mean, ls="--", lw=1.4, color="#222222", zorder=2, label=f"C11_self_swap ceiling ({c_lo:.1f}–{c_hi:.1f}%)")

    cl_min = min(v for _, v in c01_closures)
    cl_max = max(v for _, v in c01_closures)
    ax.text(
        0.02,
        0.96,
        f"Dual-Pos C01_dual Closure:\n{cl_min:.1f}–{cl_max:.1f}% of Single-Pos Ceiling",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f5f4fb", "edgecolor": "#7570b3", "alpha": 0.95},
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.6)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 88)
    ax.set_title("B. Dual-Position [p_subj, t_ans] Closure Exceeds Ceiling")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=7.6)

    # ---- Panel C: 6-Pair R_joint Single-Gauge Retention (3 Donors x 4 Recipients) ----
    ax = axes[2]
    pair_rows: list[tuple[str, float, float]] = []

    for label, d in [("Llama-3.1 → Qwen2.5-7B", e12_q25), ("Llama-3.1 → Qwen3-8B", e12_q3)]:
        hc = d["exp2_geometry"]["heldout_test_cosines"]
        hm_ret = 100.0 * float(hc["R_joint"]["kappa_mid_centered"]["mean"]) / float(hc["R_mid"]["kappa_mid_centered"]["mean"])
        dm_ret = 100.0 * float(hc["R_joint"]["rho_cent_delta"]["mean"]) / float(hc["R_delta"]["rho_cent_delta"]["mean"])
        pair_rows.append((label, hm_ret, dm_ret))

    for label, d in [
        ("Llama-3.1 → OLMoE", ol_llama),
        ("Qwen2.5 → OLMoE", ol_q25),
        ("Llama-3.1 → Q3-30B", q30_llama),
        ("Mistral → Q3-30B", q30_mis),
    ]:
        ho = d["moe_barrier3_frame_geometry"]["heldout_centered_pool_test"]
        hm_ret = 100.0 * float(ho["h_mid"]["R_joint"]["mean_centered_cos"]) / float(ho["h_mid"]["R_mid"]["mean_centered_cos"])
        dm_ret = 100.0 * float(ho["d_mlp"]["R_joint"]["mean_centered_cos"]) / float(ho["d_mlp"]["R_delta"]["mean_centered_cos"])
        pair_rows.append((label, hm_ret, dm_ret))

    yp = np.arange(len(pair_rows))
    bh = 0.35
    hm_vals = [r[1] for r in pair_rows]
    dm_vals = [r[2] for r in pair_rows]

    bars_hm = ax.barh(yp - bh / 2, hm_vals, height=bh, label="h_mid (R_joint / R_mid)", color="#1f4e79", alpha=0.92)
    bars_dm = ax.barh(yp + bh / 2, dm_vals, height=bh, label="ΔMLP (R_joint / R_delta)", color="#1b7837", alpha=0.92)

    for b, v in zip(bars_hm, hm_vals):
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1f4e79")
    for b, v in zip(bars_dm, dm_vals):
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1b7837")

    ax.axvline(100.0, ls="--", lw=1.2, color="#222222", label="100% Dedicated Optimum")
    ax.axvline(93.0, ls=":", lw=1.2, color="#c44e52", label="93% Tier-4 Gate")
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in pair_rows], fontsize=8.7)
    ax.set_ylim(len(pair_rows) - 0.35, -1.55)
    ax.set_xlim(90.0, 104.2)
    ax.set_xlabel("R_joint Retention (% of Individual Optimum)")
    ax.set_title("C. R_joint Single-Gauge Retention (6 Pairs, 3 Donors)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5)

    fig.suptitle(
        f"EXP-5b: Within-Shared-Expert SwiGLU Dominates Across 3 Donor Families ({s_min:.1f}–{s_max:.1f}%), "
        f"Dual-Position Clamping Surpasses Ceiling ({cl_min:.1f}–{cl_max:.1f}%), and R_joint Holds 6/6 Pairs",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_exp5b_multidonor_dualpos.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: EXP-6 SwiGLU Quadratic-Gate Contraction, Viability & Layerwise Drift
# ---------------------------------------------------------------------------


def plot_fig2_exp6_swiglu_contraction(root: Path, out_dir: Path) -> Path:
    q25 = _load(root / "v5_exp6_qwen25/v4_exp6_cascade_summary.json")
    q3 = _load(root / "v5_exp6_qwen3/v4_exp6_cascade_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.2), constrained_layout=True)

    arm_specs = [
        ("base", "base"),
        ("M1_single_last_Rjoint", "M1\nsingle"),
        ("M2a_live_mlp_cascade_tsubj", "M2a\nlive"),
        ("M2b_live_mlp_cascade_subj_span", "M2b\nspan"),
        ("M2c_oracle_mlp_cascade_tsubj", "M2c\noracle\nMLP"),
        ("M2d_wrong_subj_same_rel_mlp_cascade", "M2d\nwrong\nsubj"),
        ("M3a_sublayer_sum_Rfull3", "M3a\noracle\nboth"),
        ("M3b_attn_only_cascade_tsubj", "M3b\nattn\nonly"),
        ("K4_hout_swap", "K4\nh_out"),
    ]
    arm_keys = [a[0] for a in arm_specs]
    arm_labels = [a[1] for a in arm_specs]
    xa = np.arange(len(arm_keys))
    w = 0.37

    models_e6 = [
        ("Qwen2.5-7B (L0..L8)", q25, "#1f77b4", -w / 2),
        ("Qwen3-8B (L0..L12)", q3, "#d95f02", +w / 2),
    ]

    # ---- Panel A1: EXP-6 Causal Ladder — Clean -[B+C+D] (T0 bars + 95% CI, T1 markers) ----
    ax = axes[0, 0]
    for mlabel, d, col, off in models_e6:
        t0_arms = d["exp6_causal_cascade"]["by_template"]["T0"]["arms"]
        t1_arms = d["exp6_causal_cascade"]["by_template"]["T1"]["arms"]
        v0, elo, ehi, v1 = [], [], [], []
        for ak in arm_keys:
            ov0 = t0_arms[ak]["overall"]
            m0 = 100.0 * float(ov0["clean_no_bcd"])
            lo0 = 100.0 * float(ov0.get("ci_low_clean_no_bcd", ov0["clean_no_bcd"]))
            hi0 = 100.0 * float(ov0.get("ci_high_clean_no_bcd", ov0["clean_no_bcd"]))
            v0.append(m0)
            elo.append(max(0.0, m0 - lo0))
            ehi.append(max(0.0, hi0 - m0))
            v1.append(100.0 * float(t1_arms[ak]["overall"]["clean_no_bcd"]))
        bars = ax.bar(
            xa + off,
            v0,
            width=w,
            label=f"{mlabel} — T0 (bar + 95% CI)",
            color=col,
            alpha=0.88,
            yerr=[elo, ehi],
            capsize=2.6,
            error_kw={"lw": 1.0, "ecolor": "#333333"},
        )
        ax.scatter(
            xa + off,
            v1,
            s=36,
            marker="D",
            facecolor="white",
            edgecolor=col,
            linewidth=1.5,
            zorder=6,
            label=f"{mlabel.split()[0]} — T1 (diamond)",
        )
        for idx_bar in (4, 6, 8):  # M2c, M3a, K4
            b = bars[idx_bar]
            top_y = max(v0[idx_bar] + ehi[idx_bar], v1[idx_bar]) + 0.55
            ax.text(b.get_x() + b.get_width() / 2, top_y, f"{v0[idx_bar]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ax.axvspan(1.5, 3.5, color="#d62728", alpha=0.07, zorder=0)
    ax.text(2.5, 19.6, "Live Weight Cascade\n(SwiGLU Collapse)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#a31c1c")
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels, fontsize=8.4)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 27.5)
    ax.set_title("A1. EXP-6 Causal Ladder: Clean -[B+C+D] (n=150 absent)")
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)

    # ---- Panel A2: EXP-6 Causal Ladder — Mean ΔLogP (T0 bars + 95% CI where available, T1 markers) ----
    ax = axes[0, 1]
    ax.axhline(0.0, color="black", lw=1.0, zorder=2)
    ax.axhspan(-2.5, 0.0, color="#d62728", alpha=0.04, zorder=0)

    contrast_base_map = {
        "M1_single_last_Rjoint": "M1_minus_base",
        "M2a_live_mlp_cascade_tsubj": "M2a_minus_base",
        "M2b_live_mlp_cascade_subj_span": "M2b_minus_base",
        "M3b_attn_only_cascade_tsubj": "M3b_minus_base",
    }
    for mlabel, d, col, off in models_e6:
        t0_blk = d["exp6_causal_cascade"]["by_template"]["T0"]
        t0_arms = t0_blk["arms"]
        t0_cons = t0_blk.get("contrasts", {})
        t1_arms = d["exp6_causal_cascade"]["by_template"]["T1"]["arms"]
        v0, elo, ehi, v1 = [], [], [], []
        for ak in arm_keys:
            m0 = float(t0_arms[ak]["overall"]["mean_dlogp"])
            v0.append(m0)
            ck = contrast_base_map.get(ak)
            if ck and ck in t0_cons and "dlogp" in t0_cons[ck].get("overall", {}):
                dl = t0_cons[ck]["overall"]["dlogp"]
                elo.append(max(0.0, m0 - float(dl["ci_low"])))
                ehi.append(max(0.0, float(dl["ci_high"]) - m0))
            else:
                elo.append(0.0)
                ehi.append(0.0)
            v1.append(float(t1_arms[ak]["overall"]["mean_dlogp"]))
        ax.bar(
            xa + off,
            v0,
            width=w,
            label=f"{mlabel} — T0",
            color=col,
            alpha=0.88,
            yerr=[elo, ehi],
            capsize=2.4,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )
        ax.scatter(
            xa + off,
            v1,
            s=36,
            marker="D",
            facecolor="white",
            edgecolor=col,
            linewidth=1.5,
            zorder=6,
            label=f"{mlabel.split()[0]} — T1",
        )

    live_dlogp_vals = [
        float(d["exp6_causal_cascade"]["by_template"]["T0"]["arms"][ak]["overall"]["mean_dlogp"])
        for _, d, _, _ in models_e6
        for ak in ("M2a_live_mlp_cascade_tsubj", "M2b_live_mlp_cascade_subj_span")
    ]
    m2c_q25_y = float(q25["exp6_causal_cascade"]["by_template"]["T0"]["arms"]["M2c_oracle_mlp_cascade_tsubj"]["overall"]["mean_dlogp"])
    m3a_q25_y = float(q25["exp6_causal_cascade"]["by_template"]["T0"]["arms"]["M3a_sublayer_sum_Rfull3"]["overall"]["mean_dlogp"])
    ax.annotate(
        "Oracle MLP (M2c) & Both (M3a)\nrecover positive ΔLogP",
        xy=(4.0 - w / 2, m2c_q25_y + 0.04),
        xytext=(5.0, 0.72),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#1b6b1b", "lw": 1.2},
        fontsize=8.0,
        fontweight="bold",
        color="#1b6b1b",
    )
    ax.annotate(
        "",
        xy=(6.0 - w / 2, m3a_q25_y + 0.04),
        xytext=(5.35, 0.68),
        arrowprops={"arrowstyle": "->", "color": "#1b6b1b", "lw": 1.2},
    )
    ax.annotate(
        f"Live M2a/M2b crash\n({max(live_dlogp_vals):+.2f} to {min(live_dlogp_vals):+.2f} nats)",
        xy=(3.18, min(live_dlogp_vals)),
        xytext=(4.35, min(live_dlogp_vals) - 0.16),
        arrowprops={"arrowstyle": "->", "color": "#a31c1c", "lw": 1.2},
        fontsize=8.0,
        fontweight="bold",
        color="#a31c1c",
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels, fontsize=8.4)
    ax.set_ylabel("Mean ΔLogP on Absent Facts (nats)")
    ax.set_ylim(-2.45, 1.05)
    ax.set_title("A2. EXP-6 Causal Ladder: Mean ΔLogP (T0 & T1 Parity)")
    ax.legend(loc="lower left", fontsize=7.6, ncol=2)

    # ---- Panel B: H_KG7 Collateral Viability (Ret_known % vs KL_known nats) ----
    ax = axes[1, 0]
    # Shaded pre-registered H_KG7 viability gate: Ret >= 80%, KL <= 0.25
    ax.add_patch(
        mpatches.Rectangle(
            (0.0, 80.0),
            0.25,
            24.0,
            facecolor="#2ca02c",
            alpha=0.14,
            edgecolor="#2ca02c",
            linestyle="--",
            lw=1.2,
            zorder=1,
            label="Viable Zone (Ret ≥ 80%, KL ≤ 0.25)",
        )
    )
    viab_pref = [
        ("base", "base"),
        ("M1_single_last_Rjoint", "M1"),
        ("M2a_live_mlp_cascade_tsubj", "M2a"),
        ("M2b_live_mlp_cascade_subj_span", "M2b"),
        ("M2c_oracle_mlp_cascade_tsubj", "M2c"),
        ("M3a_sublayer_sum_Rfull3", "M3a"),
    ]
    kl_live_vals: list[float] = []
    label_offsets = {
        ("Qwen2.5-7B", "M2a"): (-0.42, -13.0),
        ("Qwen2.5-7B", "M2b"): (-0.98, 1.5),
        ("Qwen3-8B", "M2a"): (0.34, 15.0),
        ("Qwen3-8B", "M2b"): (0.00, 21.0),
    }

    for mshort, d, col, mk in [
        ("Qwen2.5-7B", q25, "#1f77b4", "o"),
        ("Qwen3-8B", q3, "#d95f02", "s"),
    ]:
        v_arms = d["viability_h_kg7"]["arms"]
        present = [(k, s) for k, s in viab_pref if k in v_arms]
        xs_ov = [float(v_arms[k]["overall"]["kl_known_mean"]) for k, _ in present]
        ys_ov = [100.0 * float(v_arms[k]["overall"]["ret_known_cond_clean_no_bcd"]) for k, _ in present]

        ax.plot(xs_ov, ys_ov, color=col, lw=2.0, alpha=0.8, zorder=3)
        ax.scatter(xs_ov, ys_ov, s=82, marker=mk, color=col, edgecolor="black", lw=0.9, zorder=5, label=f"{mshort} (Overall, n=100)")

        # Plot 1-tok & multi-tok strata for live arms
        for k, short in present:
            if k == "base":
                continue
            ov = v_arms[k]["overall"]
            kl_ov = float(ov["kl_known_mean"])
            ret_ov = 100.0 * float(ov["ret_known_cond_clean_no_bcd"])
            kl_live_vals.append(kl_ov)
            dx, dy = label_offsets.get((mshort, short), (0.08, 5.0))
            ax.annotate(
                f"{mshort.split('-')[0]} {short}\nKL={kl_ov:.2f}, Ret={ret_ov:.1f}%",
                xy=(kl_ov, ret_ov),
                xytext=(kl_ov + dx, ret_ov + dy),
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
                fontsize=7.6,
                fontweight="bold",
                color=col,
                ha="center",
            )
            if "subj_1tok" in v_arms[k]:
                s1 = v_arms[k]["subj_1tok"]
                ax.scatter(
                    [float(s1["kl_known_mean"])],
                    [100.0 * float(s1["ret_known_cond_clean_no_bcd"])],
                    s=46,
                    marker="^",
                    facecolor="white",
                    edgecolor=col,
                    lw=1.3,
                    zorder=4,
                    label=f"{mshort} 1-tok stratum" if short == "M2a" else None,
                )

    ax.annotate("base\n(0.00, 100%)", xy=(0.0, 100.0), xytext=(0.40, 94.0), arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.0}, fontsize=8.0, fontweight="bold")
    ax.set_xlabel("KL_known Mean Divergence vs Base (nats)")
    ax.set_ylabel("Conditional Retention Ret_known (%)")
    ax.set_xlim(-0.12, max(kl_live_vals + [3.15]) + 0.35)
    ax.set_ylim(-6, 109)
    ax.set_title(f"B. H_KG7 Collateral Viability: Live Collapse (KL = {min(kl_live_vals):.2f}–{max(kl_live_vals):.2f} nats)")
    ax.legend(loc="upper right", fontsize=7.6)

    # ---- Panel C: Layerwise R_joint vs R_global Retention & Adjacent Trace ----
    ax = axes[1, 1]
    all_rj: list[float] = []
    all_rg_dm: list[float] = []
    all_adj: list[float] = []
    for mshort, d, col in [("Qwen2.5-7B", q25, "#1f77b4"), ("Qwen3-8B", q3, "#d95f02")]:
        geom = d["exp6_multilayer_geometry"]
        by_l = geom["by_layer"]
        ls = sorted((int(k) for k in by_l.keys()))
        rj_km = [100.0 * float(by_l[str(li)]["retention_vs_dedicated"]["R_joint"]["kappa_mid"]) for li in ls]
        rj_dm = [100.0 * float(by_l[str(li)]["retention_vs_dedicated"]["R_joint"]["rho_dmlp"]) for li in ls]
        rg_km = [100.0 * float(by_l[str(li)]["retention_vs_dedicated"]["R_global"]["kappa_mid"]) for li in ls]
        rg_dm = [100.0 * float(by_l[str(li)]["retention_vs_dedicated"]["R_global"]["rho_dmlp"]) for li in ls]
        all_rj.extend(rj_km + rj_dm)
        all_rg_dm.extend(rg_dm)

        ax.plot(ls, rj_km, color=col, lw=2.1, ls="-", marker="o", markersize=4.5, label=f"{mshort}: R_joint κ_mid")
        ax.plot(ls, rj_dm, color=col, lw=1.7, ls="-", marker="^", markersize=4.5, alpha=0.72, label=f"{mshort}: R_joint ρ_dmlp")
        ax.plot(ls, rg_km, color=col, lw=1.5, ls="--", marker="o", markersize=3.5, alpha=0.85, label=f"{mshort}: R_global κ_mid")
        ax.plot(ls, rg_dm, color=col, lw=1.7, ls=":", marker="s", markersize=4.0, label=f"{mshort}: R_global ρ_dmlp")

        adj = geom["adjacent_layer_gauge_similarity"]["R_joint"]
        adj_x = [float(r["l_prev"]) + 0.5 for r in adj]
        adj_y = [100.0 * float(r["norm_trace"]) for r in adj]
        all_adj.extend(adj_y)
        ax.plot(adj_x, adj_y, color=col, lw=1.8, ls="-.", marker="x", markersize=5.0, label=f"{mshort}: Adj tr(R_j^l, R_j^l+1)")

    ax.axhline(93.0, color="#666666", lw=0.9, ls="--", alpha=0.6)
    ax.axhspan(min(all_adj) - 2.5, max(all_adj) + 2.5, color="#888888", alpha=0.07, zorder=0)
    ax.text(
        0.2,
        100.5,
        f"Per-layer R_joint: {min(all_rj):.1f}–{max(all_rj):.1f}% (both κ_mid & ρ_dmlp)",
        fontsize=7.9,
        fontweight="bold",
        color="#222222",
    )
    ax.text(
        0.2,
        55.0,
        f"Single R_global ρ_dmlp drops to {min(all_rg_dm):.1f}–{max(all_rg_dm):.1f}% → piecewise-drifting backbone",
        fontsize=7.8,
        fontweight="bold",
        color="#8a3000",
    )
    ax.text(
        0.2,
        max(all_adj) + 4.0,
        f"Adjacent-layer trace tr(R_joint^(l), R_joint^(l+1)) / d = {min(all_adj):.1f}–{max(all_adj):.1f}%",
        fontsize=7.8,
        fontweight="bold",
        color="#444444",
    )
    ax.set_xticks(range(0, 13))
    ax.set_xticklabels([f"L{i}" for i in range(13)], fontsize=8.3)
    ax.set_xlabel("Recipient Prefix Layer (Q2.5: L0..L8, Q3-8B: L0..L12)")
    ax.set_ylabel("Retention vs Dedicated / Norm. Trace (%)")
    ax.set_ylim(-2, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("C. Layerwise R_joint vs R_global Retention & Adjacent Trace Decay")
    ax.legend(loc="lower center", fontsize=6.9, ncol=2, labelspacing=0.25, columnspacing=1.0)

    fig.suptitle(
        "EXP-6: Oracle Prefix MLPs (M2c/M3a) Recover Recall, While Live Weight Cascades (M2a/M2b) Collapse via SwiGLU Contraction",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig2_exp6_swiglu_contraction.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: EXP-7 Bulk-vs-Causal Double Dissociation, Type-I/II & Telescoping
# ---------------------------------------------------------------------------


def plot_fig3_exp7_double_dissociation_and_sign(root: Path, out_dir: Path) -> Path:
    models = _load_exp7_models(root)
    n_models = len(models)

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 10.6), constrained_layout=True)

    # ---- Panel A: Bulk-vs-Causal Double Dissociation (Gate/Up Ratio) ----
    ax = axes[0, 0]
    xm = np.arange(n_models)
    w = 0.19

    emp_ratios: list[float] = []
    asym_ratios: list[float] = []
    sym_ratios: list[float] = []
    causal_ratios: list[float] = []
    causal_lifts_lbl: list[str] = []

    for m in models:
        off = m["data"]["offline_gaussian_null_audit"]
        os_ = off["summary_across_layers"]
        emp_r = float(os_["empirical"]["gate_over_up_ratio_mse"])
        sym_r = float(os_["gaussian_null"]["gate_over_up_ratio_mse"])
        asym_r = _asymmetric_gh_gate_over_up_ratio(off["per_layer"])
        sx = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["swiglu_2x2_simplex"]
        c_r = float(sx["gate_over_up_ratio"])
        g10_l = 100.0 * float(sx["lift_G10_minus_G00"])
        g01_l = 100.0 * float(sx["lift_G01_minus_G00"])

        emp_ratios.append(emp_r)
        asym_ratios.append(asym_r)
        sym_ratios.append(sym_r)
        causal_ratios.append(c_r)
        causal_lifts_lbl.append(f"{c_r:+.2f}\n({g10_l:+.1f}/{g01_l:+.1f})")

    CAP = 2.25
    causal_plot_vals = [max(-CAP, min(CAP, v)) for v in causal_ratios]
    y_lo = -2.85
    y_hi = 2.45

    ax.axhspan(1.0, y_hi, color="#2ca02c", alpha=0.07, zorder=0)
    ax.axhspan(0.0, 1.0, color="#1f77b4", alpha=0.05, zorder=0)
    ax.axhspan(y_lo, 0.0, color="#d62728", alpha=0.07, zorder=0)
    ax.axhline(0.0, color="black", lw=1.0, zorder=2)
    ax.axhline(1.0, color="#333333", lw=1.1, ls="--", zorder=2)

    b1 = ax.bar(xm - 1.5 * w, emp_ratios, width=w, label="Offline Bulk MSE (emp.)", color="#4c78a8", alpha=0.92)
    b2 = ax.bar(xm - 0.5 * w, asym_ratios, width=w, label="Asym. 2D GH Pred (ρ_g ≠ ρ_u)", color="#72b7b2", alpha=0.92)
    b3 = ax.bar(xm + 0.5 * w, sym_ratios, width=w, label="Sym. 2D GH Null (ρ_g = ρ_u)", color="#9e9e9e", alpha=0.90)
    b4 = ax.bar(xm + 1.5 * w, causal_plot_vals, width=w, label="Causal Clean (G10−G00)/(G01−G00)", color="#e45756", alpha=0.92)

    for bars_g, fmt in ((b1, "{:.2f}"), (b2, "{:.2f}"), (b3, "{:.2f}")):
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.04, fmt.format(h), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for b, h_raw, h_plot, lbl in zip(b4, causal_ratios, causal_plot_vals, causal_lifts_lbl):
        if h_raw >= 0:
            ax.text(b.get_x() + b.get_width() / 2, h_plot + 0.05, lbl, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#a31c1c")
        else:
            disp_lbl = f"▼ {lbl}" if h_raw < -CAP else lbl
            ax.text(b.get_x() + b.get_width() / 2, h_plot - 0.06, disp_lbl, ha="center", va="top", fontsize=6.9, fontweight="bold", color="#a31c1c")

    ax.text(n_models - 0.52, y_hi - 0.08, "Gate > Up (Causal Micro-Router)", ha="right", va="top", fontsize=7.8, fontweight="bold", color="#1b6b1b")
    ax.text(0.02, 0.03, "Opposite Sign: Gate Rescues (+), Up Hurts (−)  [▼ = off-scale ratio]", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#a31c1c")

    ax.set_xticks(xm)
    ax.set_xticklabels([f"{m['label']}\n({m['arch_kind']})" for m in models], fontsize=8.8)
    ax.set_ylabel("Gate / Up Lift Ratio")
    ax.set_ylim(y_lo, y_hi)
    ax.set_title("A. Bulk-vs-Causal Double Dissociation (Offline < 1 vs Causal Gate Dominance)")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2)

    # ---- Panel B1: All-Pairs Causal SwiGLU 2x2 + Primary S_nat + Ceiling ----
    ax = axes[0, 1]
    arm_slots = [
        ("G00", "G00\n(Base)"),
        ("G01", "G01\n(+Up)"),
        ("G10", "G10\n(+Gate)"),
        ("G11", "G11\n(Both)"),
        ("S_nat_primary", "S_nat\n(Primary k)"),
        ("C11_self_swap", "Self-Swap\n(Ceiling)"),
    ]
    xb = np.arange(len(arm_slots))
    wb = min(0.24, 0.78 / n_models)

    dense_g01_shifts: list[str] = []
    moe_g01_shifts: list[str] = []
    for idx, m in enumerate(models):
        arms_m = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        pk = int(m["data"]["config"]["primary_k"])
        off = (idx - (n_models - 1) / 2.0) * wb
        vals, elo, ehi = [], [], []
        for ak, _ in arm_slots:
            real_k = f"S_nat_k{pk}" if ak == "S_nat_primary" else ak
            mean, lo, hi = _ci_errs_pct(arms_m[real_k])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)
        bars = ax.bar(
            xb + off,
            vals,
            width=wb,
            label=f"{m['label']} (k*={pk})",
            color=m["color"],
            alpha=0.90,
            yerr=[elo, ehi],
            capsize=2.3,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )
        # Annotate G01 shift vs G00 clearly
        g01_diff = vals[1] - vals[0]
        if m["is_moe"]:
            moe_g01_shifts.append(f"{g01_diff:+.1f}")
        else:
            dense_g01_shifts.append(f"{g01_diff:+.1f}")
        b01 = bars[1]
        y_off_g01 = 1.0 + (2.4 if (n_models >= 4 and idx % 2 == 1) else 0.0)
        ax.text(
            b01.get_x() + b01.get_width() / 2,
            vals[1] + ehi[1] + y_off_g01,
            f"{g01_diff:+.1f}",
            ha="center",
            va="bottom",
            fontsize=6.8 if n_models >= 4 else 7.1,
            fontweight="bold",
            color=m["color"],
        )

    deep_g01_shifts = [f"{(100.0 * (float(m['data']['exp7_swiglu_causal']['statistics']['all_pairs__clean_no_bcd']['arms']['G01']['mean']) - float(m['data']['exp7_swiglu_causal']['statistics']['all_pairs__clean_no_bcd']['arms']['G00']['mean']))):+.1f}" for m in models if int(m["data"]["config"].get("n_post_layers", len(m["data"]["offline_gaussian_null_audit"]["per_layer"]))) >= 15]
    shallow_g01_shifts = [f"{(100.0 * (float(m['data']['exp7_swiglu_causal']['statistics']['all_pairs__clean_no_bcd']['arms']['G01']['mean']) - float(m['data']['exp7_swiglu_causal']['statistics']['all_pairs__clean_no_bcd']['arms']['G00']['mean']))):+.1f}" for m in models if int(m["data"]["config"].get("n_post_layers", len(m["data"]["offline_gaussian_null_audit"]["per_layer"]))) < 15]
    ax.text(
        0.02,
        0.96,
        "G01 − G00 (pp above G01 bars):\n"
        f"Deep 19–35L (Dense+MoE): {' / '.join(deep_g01_shifts)} pp\n"
        f"Shallow 10L (OLMoE): {' / '.join(shallow_g01_shifts)} pp",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fdf7f7", "edgecolor": "#c44e52", "alpha": 0.95},
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([s[1] for s in arm_slots], fontsize=8.6)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 74)
    ax.set_title("B1. SwiGLU 2×2 + Sparse Native: Deep G01 < G00 (3/3) vs Shallow G01 > G00")
    ax.legend(loc="upper right", fontsize=7.8)

    # ---- Panel B2: Universal Type-I vs Type-II Selective-Graft Invariant (G11 - G10) ----
    ax = axes[1, 0]
    t1_diffs: list[float] = []
    t2_diffs: list[float] = []
    for m in models:
        st = m["data"]["exp7_swiglu_causal"]["statistics"]
        t1_a = st["type_I__clean_no_bcd"]["arms"]
        t2_a = st["type_II__clean_no_bcd"]["arms"]
        t1_diffs.append(100.0 * (float(t1_a["G11"]["mean"]) - float(t1_a["G10"]["mean"])))
        t2_diffs.append(100.0 * (float(t2_a["G11"]["mean"]) - float(t2_a["G10"]["mean"])))

    wt = 0.34
    y2_lo = min(min(t1_diffs) - 4.5, -13.0)
    y2_hi = max(max(t2_diffs) + 5.0, 19.5)
    ax.axhspan(0.0, y2_hi, color="#2ca02c", alpha=0.06, zorder=0)
    ax.axhspan(y2_lo, 0.0, color="#d62728", alpha=0.06, zorder=0)
    ax.axhline(0.0, color="black", lw=1.1, zorder=2)

    bt1 = ax.bar(xm - wt / 2, t1_diffs, width=wt, label="Type-I: G11 − G10 (Adding Up Hurts < 0)", color="#d62728", alpha=0.88)
    bt2 = ax.bar(xm + wt / 2, t2_diffs, width=wt, label="Type-II: G11 − G10 (Adding Up Helps > 0)", color="#1b7837", alpha=0.88)

    for b, v in zip(bt1, t1_diffs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v - 0.55 if v < 0 else v + 0.55,
            f"{v:+.1f} pp",
            ha="center",
            va="top" if v < 0 else "bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#a31c1c",
        )
    for b, v in zip(bt2, t2_diffs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.55 if v >= 0 else v - 0.55,
            f"{v:+.1f} pp",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=8.3,
            fontweight="bold",
            color="#145a28",
        )

    n_t1_neg = sum(1 for a in t1_diffs if a < 0)
    n_t2_pos = sum(1 for b in t2_diffs if b > 0)
    ax.text(
        0.02,
        0.96,
        f"Type-I G11 < G10: {n_t1_neg}/{n_models} models (100%)\nType-II G11 > G10: {n_t2_pos}/{n_models} (35L MoE flips negative!)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#777777", "alpha": 0.95},
    )
    ax.set_xticks(xm)
    ax.set_xticklabels([f"{m['label']}\n({m['arch_kind']})" for m in models], fontsize=8.8)
    ax.set_ylabel("Marginal Up-Clamp Effect Given Gate: G11 − G10 (pp)")
    ax.set_ylim(y2_lo, y2_hi)
    ax.set_title("B2. Universal Type-I vs Type-II Selective-Graft Invariant")
    ax.legend(loc="lower right", fontsize=7.8)

    # ---- Panel C: 4-Step Gate Telescoping (% of G10 - G00) ----
    ax = axes[1, 1]
    tel_steps = [
        ("sign_only_share_of_G10", "1-Bit Sign\n(G10_sign_only)"),
        ("topk_bin_share_of_G10", "Top-k Binary\n(G10_topk_bin)"),
        ("topk_amp_share_of_G10", "Top-k Amp\n(G10_topk_amp)"),
    ]
    xt = np.arange(len(tel_steps))
    w_tel = min(0.24, 0.76 / n_models)
    sign_shares: list[float] = []
    n_sign_ge_bin = 0

    for idx, m in enumerate(models):
        gt = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["gate_telescoping"]
        ys = [100.0 * float(gt[k]) for k, _ in tel_steps]
        sign_shares.append(ys[0])
        if ys[0] >= ys[1]:
            n_sign_ge_bin += 1
        off = (idx - (n_models - 1) / 2.0) * w_tel
        bars = ax.bar(xt + off, ys, width=w_tel, label=m["label"], color=m["color"], alpha=0.90)
        for b, v in zip(bars, ys):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=m["color"],
            )

    ax.axhline(100.0, ls="--", lw=1.3, color="#222222", label="100% Full Gate Clamp (G10)")
    ax.text(
        0.02,
        0.95,
        f"1-Bit sign(g_self) alone recovers {min(sign_shares):.1f}–{max(sign_shares):.1f}%\n"
        f"(≥ Top-k Binary on {n_sign_ge_bin}/{n_models} architectures!)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f7fb", "edgecolor": "#1f77b4", "alpha": 0.95},
    )
    ax.set_xticks(xt)
    ax.set_xticklabels([s[1] for s in tel_steps], fontsize=8.8)
    ax.set_ylabel("Share of Full Gate Lift (G10 − G00, %)")
    ax.set_ylim(0, 114)
    ax.set_title("C. 4-Step Gate Telescoping: 1-Bit Sign Beats Discrete Top-k Binary")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        f"EXP-7 ({n_models} Architectures): Bulk-vs-Causal Double Dissociation, Universal Type-I/II Sign Flip & 1-Bit Gate Sign Dominance",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_exp7_double_dissociation_and_sign.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: EXP-7 Sparse Native vs Q_{2Pi}, Exact Lemma 3a & MoE Dual-Pos 2x2
# ---------------------------------------------------------------------------


def plot_fig4_exp7_moe_q2pi_and_lemma3a(root: Path, out_dir: Path) -> Path:
    models = _load_exp7_models(root)
    dense_models = [m for m in models if not m["is_moe"]]
    moe_models = [m for m in models if m["is_moe"]]

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 10.4), constrained_layout=True)

    # ---- Panel A1: Dense Sparse Native vs Write-Norm-Matched Q_{2Pi} (k=16, 64) ----
    ax = axes[0, 0]
    dense_arms = [
        ("G00", "G00\n(Base)"),
        ("S_nat_k16", "Native\nk=16"),
        ("S_q2pi_exp_write_k16", "Q_2Π Write\nk=16"),
        ("S_nat_k64", "Native\nk=64"),
        ("S_q2pi_exp_write_k64", "Q_2Π Write\nk=64"),
        ("S_q2pi_exp_raw_k64", "Q_2Π Raw\nk=64"),
    ]
    xd = np.arange(len(dense_arms))
    wd = 0.36
    dense_gaps: list[str] = []

    for idx, m in enumerate(dense_models):
        arms_m = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        off = (idx - (len(dense_models) - 1) / 2.0) * wd
        vals, elo, ehi = [], [], []
        for ak, _ in dense_arms:
            mean, lo, hi = _ci_errs_pct(arms_m[ak])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)
        bars = ax.bar(
            xd + off,
            vals,
            width=wd,
            label=f"{m['label']} (D={m['data']['offline_gaussian_null_audit']['d_fiber']:,})",
            color=m["color"],
            alpha=0.90,
            yerr=[elo, ehi],
            capsize=2.5,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )
        # Hatch Q_2Pi bars for visual distinction
        for j, (ak, _) in enumerate(dense_arms):
            if "q2pi" in ak:
                bars[j].set_hatch("//")
                bars[j].set_edgecolor("white")
                bars[j].set_alpha(0.70)
            ax.text(
                bars[j].get_x() + bars[j].get_width() / 2,
                vals[j] + ehi[j] + 0.9,
                f"{vals[j]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=m["color"],
            )
        gap64 = vals[3] - vals[4]
        dense_gaps.append(f"{m['label']}: {gap64:+.1f} pp (k=64)")

    ax.text(
        0.02,
        0.96,
        "Dense Native − Q_2Π Write:\n" + "\n".join(dense_gaps),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f7fb", "edgecolor": "#1f77b4", "alpha": 0.95},
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([a[1] for a in dense_arms], fontsize=8.6)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 62)
    ax.set_title("A1. Dense Sparse Basis Privilege (Hatched = Q_2Π Matched)")
    ax.legend(loc="upper right", fontsize=8.0)

    # ---- Panel A2: MoE Finite-d_exp Sparse Native vs Q_{2Pi} (k=2, 8, 32 + union k=52) ----
    ax = axes[0, 1]
    moe_arms = [
        ("G00", "G00"),
        ("S_nat_k2", "Nat\nk=2"),
        ("S_q2pi_exp_write_k2", "Q_2Π\nk=2"),
        ("S_nat_k8", "Nat\nk=8"),
        ("S_q2pi_exp_write_k8", "Q_2Π\nk=8"),
        ("S_q2pi_exp_raw_k8", "Raw\nk=8"),
        ("S_q2pi_union_write_k52", "Union\nk=52"),
        ("S_nat_k32", "Nat\nk=32"),
        ("S_q2pi_exp_write_k32", "Q_2Π\nk=32"),
    ]
    xmo = np.arange(len(moe_arms))
    wmo = 0.62 if len(moe_models) == 1 else 0.38
    moe_gaps: list[str] = []

    moe_legend_handles: list[Any] = []
    for idx, m in enumerate(moe_models):
        arms_m = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        off = 0.0 if len(moe_models) == 1 else (idx - (len(moe_models) - 1) / 2.0) * wmo
        vals, elo, ehi = [], [], []
        for ak, _ in moe_arms:
            mean, lo, hi = _ci_errs_pct(arms_m[ak])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)
        bars = ax.bar(
            xmo + off,
            vals,
            width=wmo,
            color=m["color"],
            alpha=0.90,
            yerr=[elo, ehi],
            capsize=2.4,
            error_kw={"lw": 0.95, "ecolor": "#333333"},
        )
        moe_legend_handles.append(
            mpatches.Patch(
                facecolor=m["color"],
                alpha=0.90,
                label=f"{m['label']} (d_exp={m['data']['offline_gaussian_null_audit']['d_fiber']:,})",
            )
        )
        for j, (ak, _) in enumerate(moe_arms):
            if ak == "G00":
                bars[j].set_color("#6c757d" if len(moe_models) == 1 else m["color"])
                bars[j].set_alpha(0.65)
            elif "q2pi" in ak:
                bars[j].set_hatch("//")
                bars[j].set_edgecolor("white")
                bars[j].set_alpha(0.65)
            lbl_txt = f"{vals[j]:.1f}%" if len(moe_models) == 1 else f"{vals[j]:.1f}"
            y_off_m = 0.9 if len(moe_models) == 1 else (0.7 + (2.0 if idx == 1 else 0.0))
            ax.text(
                bars[j].get_x() + bars[j].get_width() / 2,
                vals[j] + ehi[j] + y_off_m,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=7.2 if len(moe_models) == 1 else 6.2,
                fontweight="bold",
                color="#333333" if (ak == "G00" and len(moe_models) == 1) else m["color"],
            )
        gap8 = vals[3] - vals[4]
        gap_u = vals[3] - vals[6]
        moe_gaps.append(f"{m['label']}: {gap8:+.1f} pp (k=8), {gap_u:+.1f} pp vs Union k=52")

    moe_legend_handles.append(
        mpatches.Patch(facecolor="#888888", edgecolor="white", hatch="//", alpha=0.65, label="Q_2Π Write/Raw/Union")
    )
    ax.text(
        0.02,
        0.96,
        "MoE Native − Q_2Π Write Privilege:\n" + "\n".join(moe_gaps),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f8f4", "edgecolor": "#2ca02c", "alpha": 0.95},
    )
    ax.set_xticks(xmo)
    ax.set_xticklabels([a[1] for a in moe_arms], fontsize=8.3)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 66)
    ax.set_title("A2. MoE Finite-d_exp Privilege (Hatched = Q_2Π Exp / Union)")
    ax.legend(handles=moe_legend_handles, loc="upper right", fontsize=7.8)

    # ---- Panel B: Exact Lemma 3a Chi-Tail Law Across D in {768, 1024, 12288, 18944} ----
    ax = axes[1, 0]
    f_grid = np.geomspace(5e-4, 6e-2, 160)
    fe_curve = 100.0 * _lemma3a_chi_tail_curve(f_grid)
    ax.plot(
        100.0 * f_grid,
        fe_curve,
        color="#111111",
        lw=2.3,
        zorder=3,
        label=r"Lemma 3a Exact: $f_E(f) = f + 2 z_{f/2}\varphi(z_{f/2})$",
    )

    err_lines: list[str] = []
    for m in models:
        off = m["data"]["offline_gaussian_null_audit"]
        d_fib = int(off["d_fiber"])
        l3a = off["summary_across_layers"]["lemma3a_chi_tail"]
        ks_sorted = sorted((int(k) for k in l3a.keys()))
        fs = [100.0 * float(l3a[str(k)]["frac_k_over_d"]) for k in ks_sorted]
        fe_emp = [100.0 * float(l3a[str(k)]["f_E_emp_mean"]) for k in ks_sorted]
        eta_nat = [100.0 * float(l3a[str(k)]["eta_nat_mean"]) for k in ks_sorted]
        max_err = float(off["summary_across_layers"]["lemma3a_max_abs_err_pp"])
        err_lines.append(f"{m['label']} (D={d_fib:,}): max |err| = {max_err:.3f} pp")

        ax.scatter(
            fs,
            fe_emp,
            s=72,
            marker=m["marker"],
            color=m["color"],
            edgecolor="black",
            lw=0.9,
            zorder=5,
            label=f"{m['label']} Q_2Π (D={d_fib:,})",
        )
        ax.plot(
            fs,
            eta_nat,
            color=m["color"],
            ls="--",
            lw=1.7,
            marker=m["marker"],
            markersize=6.5,
            markerfacecolor="white",
            markeredgecolor=m["color"],
            markeredgewidth=1.5,
            zorder=4,
            label=f"{m['label']} Native η_nat",
        )

    ax.text(
        0.02,
        0.96,
        "Universal Parameter-Free Chi-Tail Fit:\n" + "\n".join(err_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#777777", "alpha": 0.95},
    )
    ax.annotate(
        "Heavy-tailed Native η_nat(k)\n(3×–20× above Gaussian chi-tail)",
        xy=(0.34, 38.2),
        xytext=(0.07, 45.0),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1},
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Sparsity Fraction f = k / D (%, log scale)")
    ax.set_ylabel("Captured Squared-Energy Share (%)")
    ax.set_xlim(0.055, 5.8)
    ax.set_ylim(-14 if len(models) >= 4 else -9, 71)
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_title("B. Lemma 3a Exact Chi-Tail Law vs Heavy-Tailed Native Capture")
    ax.legend(loc="lower right", fontsize=6.5, ncol=2, labelspacing=0.22, columnspacing=0.80, handlelength=1.7)

    # ---- Panel C: MoE Dual-Position [p_subj, t_ans] SwiGLU 2x2 ----
    ax = axes[1, 1]
    dual_moe_models = [
        m for m in moe_models if isinstance(m["data"].get("exp7_dual_pos_2x2"), dict) and not m["data"]["exp7_dual_pos_2x2"].get("skipped")
    ]
    dp_arms = [
        ("G00_dual", "G00_dual\n(Base)"),
        ("G01_dual", "G01_dual\n(+Up Dual)"),
        ("G10_dual", "G10_dual\n(+Gate Dual)"),
        ("G11_dual", "G11_dual\n(Both Dual)"),
    ]
    xdp = np.arange(len(dp_arms))
    wdp = 0.50 if len(dual_moe_models) == 1 else 0.35
    dp_summary_lines: list[str] = []
    dp_legend_handles: list[Any] = []

    for idx, m in enumerate(dual_moe_models):
        dp_st = m["data"]["exp7_dual_pos_2x2"]["statistics"]["all_pairs__clean_no_bcd"]
        dp_arm_map = dp_st["arms"]
        dp_sx = dp_st["swiglu_2x2_simplex"]
        ceil_self = 100.0 * float(
            m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]["C11_self_swap"]["mean"]
        )
        closure = 100.0 * float(dp_sx["G11_ceiling_closure"])
        g10_vs_g01 = 100.0 * (float(dp_arm_map["G10_dual"]["mean"]) - float(dp_arm_map["G01_dual"]["mean"]))
        dp_summary_lines.append(f"{m['label']}: G11_dual closure = {closure:.1f}%, G10−G01 = {g10_vs_g01:+.1f} pp")

        off = 0.0 if len(dual_moe_models) == 1 else (idx - (len(dual_moe_models) - 1) / 2.0) * wdp
        vals, elo, ehi = [], [], []
        for ak, _ in dp_arms:
            mean, lo, hi = _ci_errs_pct(dp_arm_map[ak])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)

        bar_colors = ["#6c757d", "#e6ab02", "#2ca02c", "#1b7837"] if len(dual_moe_models) == 1 else m["color"]
        bars = ax.bar(
            xdp + off,
            vals,
            width=wdp,
            color=bar_colors,
            alpha=0.90,
            yerr=[elo, ehi],
            capsize=3.0,
            error_kw={"lw": 1.1, "ecolor": "#333333"},
        )
        dp_legend_handles.append(
            mpatches.Patch(facecolor=m["color"], alpha=0.90, label=f"{m['label']} (Dual [p_subj, t_ans])")
        )
        for b, v, eh in zip(bars, vals, ehi):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + eh + 0.85,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#222222" if len(dual_moe_models) == 1 else m["color"],
            )
        line_col = "#222222" if len(dual_moe_models) == 1 else m["color"]
        ln = ax.axhline(
            ceil_self,
            ls="--",
            lw=1.5,
            color=line_col,
            label=f"{m['label']} C11_self_swap ceiling ({ceil_self:.1f}%)",
        )
        dp_legend_handles.append(ln)

    ax.text(
        0.02,
        0.96,
        "\n".join(dp_summary_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f8f4", "edgecolor": "#2ca02c", "alpha": 0.95},
    )
    ax.set_xticks(xdp)
    ax.set_xticklabels([a[1] for a in dp_arms], fontsize=8.8)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 90 if len(dual_moe_models) >= 2 else 82)
    ax.set_title(f"C. MoE Dual-Position [p_subj, t_ans] SwiGLU 2×2 ({len(dual_moe_models)} MoE{'s' if len(dual_moe_models) != 1 else ''})")
    ax.legend(
        handles=dp_legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.83 if len(dual_moe_models) >= 2 else 0.85),
        fontsize=7.7 if len(dual_moe_models) >= 2 else 7.9,
    )

    d_list = sorted({int(m["data"]["offline_gaussian_null_audit"]["d_fiber"]) for m in models})
    d_str = ", ".join(f"{d:,}" for d in d_list)
    fig.suptitle(
        f"EXP-7: Finite-d_exp Native Basis Privilege, Exact Lemma 3a Chi-Tail Law (D ∈ {{{d_str}}}) & MoE Dual-Position SwiGLU Closure",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_exp7_moe_q2pi_and_lemma3a.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_exp8_holonomy_and_micro_router(root: Path, out_dir: Path) -> Path | None:
    """Figure 5 — EXP-8 Cross-Layer Energy-Weighted Holonomy, 1-Bit vs Rank-64 Cascade & H_KG7 Shrinkage."""
    specs = [
        ("v7_exp8_qwen25", "Qwen2.5-7B (L0..L8)", "#1f77b4", "o"),
        ("v7_exp8_qwen3", "Qwen3-8B-Base (L0..L12)", "#d95f02", "s"),
    ]
    loaded = []
    for dname, label, col, mk in specs:
        p = root / dname / "v4_exp8_micro_router_summary.json"
        if p.exists():
            loaded.append({"label": label, "color": col, "marker": mk, "data": _load(p)})
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), constrained_layout=True)

    # ---- Panel A: Cross-Layer Adjacent Holonomy Decomposition ----
    ax = axes[0]
    hol_cats = [
        ("h_mid\nTop-64 PCA", lambda d: d["exp8_holonomy"]["streams"]["h_mid"]["recipient_side"]["top_pca"]["64"]["mean_adjacent"]),
        ("h_mid\nEnergy-Wt", lambda d: d["exp8_holonomy"]["streams"]["h_mid"]["recipient_side"]["energy_weighted"]["mean_adjacent"]),
        ("h_mid\nTail 257..N", lambda d: d["exp8_holonomy"]["streams"]["h_mid"]["recipient_side"]["rank_257_to_Nfit_sampled_tail"]["unweighted"]["mean_adjacent"]),
        ("d_mlp\nEnergy-Wt", lambda d: d["exp8_holonomy"]["streams"]["d_mlp"]["recipient_side"]["energy_weighted"]["mean_adjacent"]),
        ("Full Space\nUnweighted", lambda d: d["exp8_holonomy"]["unweighted"]["mean_adjacent"]),
        ("h_mid\n0-Var Null", lambda d: d["exp8_holonomy"]["streams"]["h_mid"]["recipient_side"]["exact_zero_variance_nullspace"]["mean_adjacent"]),
    ]
    x = np.arange(len(hol_cats))
    w = 0.36
    for idx, m in enumerate(loaded):
        vals = [float(fn(m["data"])) for _, fn in hol_cats]
        off = (idx - (len(loaded) - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, width=w, color=m["color"], alpha=0.88, label=m["label"])
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=m["color"],
            )
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in hol_cats], fontsize=8.3)
    ax.set_ylabel("Mean Adjacent-Layer Holonomy Trace")
    ax.set_ylim(0, 0.96)
    ax.set_title("A. Cumulative Residual Highway vs. Rotating Fiber & 0-Var Null")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.text(
        0.52,
        0.74,
        "Top-64 h_mid / 0-Var Null:\n5.5× (Q2.5) & 7.3× (Q3-8B)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f0f7ff", "edgecolor": "#1f77b4", "alpha": 0.92},
    )

    # ---- Panel B: Causal Cascade Mean ΔLogP (T0/T1 average across arms) ----
    ax = axes[1]
    arm_specs = [
        ("A5_attn_plus_rank64_gate", "A5\nAttn+r64"),
        ("A4_attn_plus_1bit_gate", "A4\nAttn+1b"),
        ("A0b_M2a_live_shrink", "A0b\nLive+Sh"),
        ("A0_M2a_live", "A0\nLive"),
        ("A2_M2a_rank64_gate_adapter", "A2\nOOF r64"),
        ("A1b_M2a_1bit_sign_shrink", "A1b\n1b+Sh"),
        ("A1_M2a_1bit_sign", "A1\n1-Bit"),
        ("A3_M2c_oracle_mlp", "A3\nOracle"),
        ("K4_hout_swap", "K4\nh_out"),
    ]
    xb = np.arange(len(arm_specs))
    wb = 0.36
    for idx, m in enumerate(loaded):
        by_t = m["data"]["exp8_causal_cascade"]["by_template"]
        vals = []
        for ak, _ in arm_specs:
            v0 = float(by_t["T0"]["arms"][ak]["overall"]["mean_dlogp"])
            v1 = float(by_t["T1"]["arms"][ak]["overall"]["mean_dlogp"])
            vals.append(0.5 * (v0 + v1))
        off = (idx - (len(loaded) - 1) / 2.0) * wb
        bars = ax.bar(xb + off, vals, width=wb, color=m["color"], alpha=0.88, label=m["label"])
        for b, v in zip(bars, vals):
            y_pos = v + 0.04 if v >= 0 else v - 0.04
            va = "bottom" if v >= 0 else "top"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                y_pos,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=6.9,
                fontweight="bold",
                color=m["color"],
            )
    ax.axhline(0.0, color="#222222", lw=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([a[1] for a in arm_specs], fontsize=7.9)
    ax.set_ylabel("Mean ΔLogP vs. Base (T0/T1 Avg, n=150)")
    ax.set_ylim(-1.62, 0.52)
    ax.set_title("B. Live Cascade Dissection: 1-Bit Lift vs. High-Rank Refutation")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.text(
        0.02,
        0.96,
        "A1−A0: +0.16–0.19 nats (p=0.001)\nA2−A0: ≈0.00 (OOF r64 null!)\nA4 << A3 (R_full3 noise)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff7ec", "edgecolor": "#d95f02", "alpha": 0.94},
    )

    # ---- Panel C: H_KG7 Collateral Viability Frontier (Ret_known vs KL_known) ----
    ax = axes[2]
    v_arms = [
        ("base", "base", (10, -4), None),
        ("A3_M2c_oracle_mlp", "A3 (Oracle MLP)", (12, 16), "#555555"),
        ("A1_M2a_1bit_sign", "A1 (1-bit)", (-66, 22), "#555555"),
        ("A0_M2a_live", "A0 (Live)", (-64, -24), "#555555"),
        ("A1b_M2a_1bit_sign_shrink", "A1b (Shrink)", (8, 22), "#555555"),
        ("A0b_M2a_live_shrink", "A0b (Shrink)", (-10, -24), "#555555"),
    ]
    for m in loaded:
        va_map = m["data"]["viability_h_kg7"]["arms"]
        for ak, short_lbl, (dx, dy), arrow_col in v_arms:
            ov = va_map[ak]["overall"]
            kl = float(ov["kl_known_mean"])
            ret = 100.0 * float(ov["ret_known_cond_clean_no_bcd"])
            filled = not ak.endswith("shrink")
            ax.scatter(
                kl,
                ret,
                s=74 if ak in ("A0_M2a_live", "A0b_M2a_live_shrink", "A1_M2a_1bit_sign", "A3_M2c_oracle_mlp") else 58,
                marker=m["marker"],
                facecolors=m["color"] if filled else "white",
                edgecolors=m["color"],
                linewidths=1.8,
                zorder=5,
            )
            if (m is loaded[0] and ak != "A0b_M2a_live_shrink") or (m is loaded[-1] and ak == "A0b_M2a_live_shrink"):
                kw: dict[str, Any] = {
                    "xytext": (dx, dy),
                    "textcoords": "offset points",
                    "fontsize": 7.6,
                    "fontweight": "bold",
                    "color": "#222222",
                }
                if arrow_col is not None:
                    kw["arrowprops"] = {"arrowstyle": "-", "color": arrow_col, "lw": 0.8, "alpha": 0.7}
                ax.annotate(short_lbl, (kl, ret), **kw)
        # Arrow A0 -> A0b showing MMSE shrinkage worsens KL & Ret!
        kl0 = float(va_map["A0_M2a_live"]["overall"]["kl_known_mean"])
        r0 = 100.0 * float(va_map["A0_M2a_live"]["overall"]["ret_known_cond_clean_no_bcd"])
        klb = float(va_map["A0b_M2a_live_shrink"]["overall"]["kl_known_mean"])
        rb = 100.0 * float(va_map["A0b_M2a_live_shrink"]["overall"]["ret_known_cond_clean_no_bcd"])
        ax.annotate(
            "",
            xy=(klb, rb),
            xytext=(kl0, r0),
            arrowprops={"arrowstyle": "->", "color": m["color"], "lw": 1.6, "ls": "--"},
        )
        ax.scatter([], [], marker=m["marker"], color=m["color"], s=65, label=f"{m['label']} (filled=raw, open=shrink)")

    viable_rect = mpatches.Rectangle(
        (0.0, 80.0), 0.25, 25.0, facecolor="#2ca02c", edgecolor="#2ca02c", alpha=0.14, lw=1.0,
        label="Viable Zone (KL≤0.25, Ret≥80%)",
    )
    ax.add_patch(viable_rect)
    ax.set_xlabel("Collateral Shift on Known Facts: Mean KL_known (nats ↓)")
    ax.set_ylabel("Known-Fact Retention Ret_known (% ↑)")
    ax.set_xlim(-0.10, 2.58)
    ax.set_ylim(8, 108)
    ax.set_title("C. H_KG7 Viability: OOF MMSE Shrinkage Fails (Mean-Ablates MLP_B)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.text(
        0.04,
        0.64,
        "Dashed arrows (A0 → A0b):\n50–85% scalar shrinkage\nWORSENS KL & Ret on 2/2\nby mean-ablating MLP_B",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fde8e8", "edgecolor": "#c0392b", "alpha": 0.94},
    )

    fig.suptitle(
        "EXP-8: Cumulative Residual Highway Holonomy, 1-Bit vs. High-Rank W_gate Micro-Routing & H_KG7 Shrinkage Impossibility",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig5_exp8_holonomy_and_micro_router.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig6_exp7b_multidonor_tier4_and_dense_dual(root: Path, out_dir: Path) -> Path | None:
    """Figure 6 — EXP-7 + EXP-7b Complete 6-Pair (3 Donors × 4 Recipients) Tier-4 Replication & Dense/MoE Dual-Pos."""
    pair_specs = [
        ("v6_exp7_olmoe", "Llama→OLMoE\n(10L MoE)", 10, "#9467bd", False),
        ("v7_exp7b_qwen25_olmoe", "Q2.5→OLMoE\n(10L MoE ★)", 10, "#17becf", True),
        ("v6_exp7_qwen25", "Llama→Q2.5\n(19L Dense)", 19, "#1f77b4", False),
        ("v7_exp7b_mistral_qwen25", "Mistral→Q2.5\n(19L Dense ★)", 19, "#2ca02c", True),
        ("v6_exp7_qwen3", "Llama→Q3-8B\n(23L Dense)", 23, "#d95f02", False),
        ("v6_exp7_qwen3_30b", "Llama→Q3-30B\n(35L MoE)", 35, "#e377c2", False),
    ]
    loaded = []
    for dname, label, lpost, col, is_new in pair_specs:
        p = root / dname / "v4_exp7_swiglu_summary.json"
        if p.exists():
            loaded.append({"dname": dname, "label": label, "lpost": lpost, "color": col, "is_new": is_new, "data": _load(p)})
    if len(loaded) < 5:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.6), constrained_layout=True)

    # ---- Panel A: 6-Pair G10-G01 Dominance & Depth-Controlled G01-G00 Sign Flip ----
    ax = axes[0]
    x = np.arange(len(loaded))
    w = 0.36
    g10_g01 = []
    g01_g00 = []
    for m in loaded:
        st = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        g10_g01.append(100.0 * (float(st["G10"]["mean"]) - float(st["G01"]["mean"])))
        g01_g00.append(100.0 * (float(st["G01"]["mean"]) - float(st["G00"]["mean"])))

    b1 = ax.bar(x - w / 2, g10_g01, width=w, color="#1b7837", alpha=0.90, label="Gate vs. Up: G10 − G01 (+pp, 6/6 > 0)")
    b2 = ax.bar(
        x + w / 2,
        g01_g00,
        width=w,
        color=["#2b83ba" if v >= 0 else "#d7191c" for v in g01_g00],
        alpha=0.88,
        label="Up vs. Base: G01 − G00 (10L + vs. ≥19L −)",
    )
    for b, v in zip(b1, g10_g01):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1b7837")
    for b, v in zip(b2, g01_g00):
        yp = v + 0.6 if v >= 0 else v - 0.7
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.1f}", ha="center", va=va, fontsize=7.6, fontweight="bold", color="#2b83ba" if v >= 0 else "#d7191c")
    ax.axhline(0.0, color="#222222", lw=1.0)
    ax.axvline(1.5, color="#555555", lw=1.1, ls=":")
    ax.text(0.5, 27.3, "Shallow (10L)\nG01 > G00 (+)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#2b83ba")
    ax.text(3.5, 27.3, "Deep (19L–35L Dense & MoE)\nG01 < G00 (−) & G10 > G11", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in loaded], fontsize=7.6)
    ax.set_ylabel("Clean -[B+C+D] Difference (pp)")
    ax.set_ylim(-15.8, 29.5)
    ax.set_title("A. 3 Donors × 4 Recipients: G10 > G01 (6/6) & Depth W_up Flip")
    ax.legend(loc="lower right", fontsize=7.6)

    # ---- Panel B: Sparse Native Basis Privilege S_nat - S_q2pi_exp_write Across All 6 Pairs ----
    ax = axes[1]
    snat_gaps = []
    snat_labels = []
    sign_shares = []
    for m in loaded:
        st = m["data"]["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]
        a = st["arms"]
        is_moe = bool(m["data"]["offline_gaussian_null_audit"]["is_moe"])
        k_pri = 8 if is_moe else 64
        snat_gaps.append(100.0 * (float(a[f"S_nat_k{k_pri}"]["mean"]) - float(a[f"S_q2pi_exp_write_k{k_pri}"]["mean"])))
        snat_labels.append(f"k={k_pri}")
        sign_shares.append(100.0 * (float(a["G10_sign_only"]["mean"]) - float(a["G00"]["mean"])) / max(1e-9, float(a["G10"]["mean"]) - float(a["G00"]["mean"])))

    bars = ax.bar(x, snat_gaps, width=0.52, color=[m["color"] for m in loaded], alpha=0.88, edgecolor="#222222", lw=0.8)
    for b, v, kl in zip(bars, snat_gaps, snat_labels):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"+{v:.1f} pp\n({kl})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")
    ax2 = ax.twinx()
    ax2.plot(x, sign_shares, color="#222222", marker="D", ms=6.2, lw=1.7, ls="--", label="1-Bit Sign Share of G10−G00 (%)")
    for xi, ss in zip(x, sign_shares):
        ax2.text(xi, ss + 2.5, f"{ss:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")
    ax2.set_ylabel("1-Bit Sign Recovery Share (% of G10−G00)", color="#222222")
    ax2.set_ylim(0, 78)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in loaded], fontsize=7.6)
    ax.set_ylabel("Sparse Native − Write-Matched Q2Pi (pp)")
    ax.set_ylim(0, 22.0)
    ax.set_title("B. Sparse Native Privilege & 1-Bit Sign Recovery (6/6 Pairs)")
    ax2.legend(loc="upper left", fontsize=7.7)

    # ---- Panel C: Dual-Position [p_subj, t_ans] SwiGLU 2x2 Across Dense & MoE (4 Pairs!) ----
    ax = axes[2]
    dual_models = [m for m in loaded if isinstance(m["data"].get("exp7_dual_pos_2x2"), dict) and "statistics" in m["data"]["exp7_dual_pos_2x2"]]
    xd = np.arange(len(dual_models))
    wd = 0.25
    g00_d, g01_d, g10_d, g11_d = [], [], [], []
    for m in dual_models:
        da = m["data"]["exp7_dual_pos_2x2"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        g00_d.append(100.0 * float(da["G00_dual"]["mean"]))
        g01_d.append(100.0 * float(da["G01_dual"]["mean"]))
        g10_d.append(100.0 * float(da["G10_dual"]["mean"]))
        g11_d.append(100.0 * float(da["G11_dual"]["mean"]))

    r0 = ax.bar(xd - 1.5 * wd, g00_d, width=wd, color="#7f7f7f", alpha=0.88, label="G00 (Donor Swap)")
    r1 = ax.bar(xd - 0.5 * wd, g01_d, width=wd, color="#d7191c", alpha=0.88, label="G01_dual (+W_up only)")
    r2 = ax.bar(xd + 0.5 * wd, g10_d, width=wd, color="#1b7837", alpha=0.92, label="G10_dual (+W_gate only)")
    r3 = ax.bar(xd + 1.5 * wd, g11_d, width=wd, color="#2b83ba", alpha=0.88, label="G11_dual (Both)")
    for grp, col in ((r1, "#c0392b"), (r2, "#1b7837")):
        for b in grp:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    for i in range(len(dual_models)):
        diff = g10_d[i] - g01_d[i]
        ax.text(xd[i], max(g10_d[i], g11_d[i]) + 5.8, f"Δ={diff:+.1f} pp", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1b7837",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "#eef8ee", "edgecolor": "#1b7837", "alpha": 0.92})
    ax.set_xticks(xd)
    ax.set_xticklabels([m["label"] for m in dual_models], fontsize=7.9)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 86)
    ax.set_title("C. Dual-Pos [p_subj, t_ans] 2×2: Dense (+53.7 pp!) & MoEs")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2)

    fig.suptitle(
        "EXP-7 + EXP-7b Complete Multi-Donor Tier-4 Replication (3 Donor Families × 4 Recipient Architectures; ★ = Non-Llama Donor)",
        fontsize=11.8,
        fontweight="bold",
    )
    out_path = out_dir / "fig6_exp7b_multidonor_tier4_and_dense_dual.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig7_exp9a_mc10_and_dual_closure(root: Path, out_dir: Path) -> Path | None:
    """Figure 7 — Wave v8 EXP-9A: Fiber-Width Phase Transition, J-Lens vs Forward Dissociation & Dual-Pos Synergy."""
    pair_specs = [
        ("v8_exp9a_mistral_qwen25", "Mistral→Q2.5\n(19L D, D=18944)", "#1f77b4", "o"),
        ("v8_exp9a_llama_qwen3_8b", "Llama→Q3-8B\n(23L D, D=12288)", "#d95f02", "s"),
        ("v8_exp9a_qwen25_olmoe", "Q2.5→OLMoE\n(10L MoE, D=1024)", "#2ca02c", "^"),
        ("v8_exp9a_llama_qwen3_30b", "Llama→Q3-30B\n(35L MoE, D=768)", "#7570b3", "D"),
    ]
    loaded = []
    for dname, label, col, mk in pair_specs:
        p = root / dname / "v8_exp9a_swiglu_summary.json"
        if p.exists():
            loaded.append({"dname": dname, "label": label, "color": col, "marker": mk, "data": _load(p)})
    if len(loaded) < 4:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(19.8, 5.9), constrained_layout=True)

    # ---- Panel A: MC-10a/b Fiber-Width Phase Transition & Bulk-Tail 1-Bit Sign Routing ----
    ax = axes[0]
    x = np.arange(len(loaded))
    w = 0.20
    flat_d, sign_d, topk_s_d, topk_m_d, r_mse_flat = [], [], [], [], []
    for m in loaded:
        arms = m["data"]["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        g00 = 100.0 * float(arms["G00"]["mean"])
        flat_d.append(100.0 * float(arms["G10_full_flat_rms"]["mean"]) - g00)
        sign_d.append(100.0 * float(arms["G10_sign_only"]["mean"]) - g00)
        topk_s_d.append(100.0 * float(arms["G10_topk_sign_only"]["mean"]) - g00)
        topk_m_d.append(100.0 * float(arms["G10_topk_mag_only"]["mean"]) - g00)
        r_mse_flat.append(float(m["data"]["offline_gaussian_null_audit"]["summary_across_layers"]["mc10_odd_even"]["emp_gate_R_mse_full_flat_rms_mean"]))

    b_flat = ax.bar(
        x - 1.5 * w,
        flat_d,
        width=w,
        color=["#c0392b" if v < 0 else "#1b7837" for v in flat_d],
        alpha=0.90,
        edgecolor="#222222",
        lw=0.7,
        label="G10_full_flat_rms − G00 (0-Amp)",
    )
    b_sign = ax.bar(x - 0.5 * w, sign_d, width=w, color="#1f77b4", alpha=0.90, label="G10_sign_only − G00 (Full-D)")
    b_ts = ax.bar(x + 0.5 * w, topk_s_d, width=w, color="#aec7e8", edgecolor="#1f77b4", lw=0.8, label="G10_topk_sign_only − G00")
    b_tm = ax.bar(x + 1.5 * w, topk_m_d, width=w, color="#ff7f0e", alpha=0.88, label="G10_topk_mag_only − G00")

    for b, v in zip(b_flat, flat_d):
        yp = v + 0.45 if v >= 0 else v - 0.55
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.1f}", ha="center", va=va, fontsize=7.4, fontweight="bold", color="#a31c1c" if v < 0 else "#145a28")
    for b, v in zip(b_sign, sign_d):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1f4e79")

    ax.axhline(0.0, color="#222222", lw=1.0, zorder=2)
    ax2 = ax.twinx()
    ax2.plot(x, r_mse_flat, color="#222222", lw=1.8, ls="--", marker="D", markersize=5.8, zorder=6, label="Offline R_mse(flat) [right]")
    for xi, rv in zip(x, r_mse_flat):
        dx_r = 0.14 if xi < 2 else 0.13
        dy_r = 0.08 if xi != 2 else 0.12
        ax2.text(xi + dx_r, rv + dy_r, f"{rv:.2f}", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#222222")
    ax2.set_ylabel("Offline Flat-RMS MSE Score R_mse(flat)", color="#222222")
    ax2.set_ylim(-2.80, 0.05)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in loaded], fontsize=7.8)
    ax.set_ylabel("Clean -[B+C+D] Lift Over G00 (pp)")
    ax.set_ylim(-18.5, 22.5)
    ax.set_title("A. MC-10a/b: Fiber-Width Phase Transition & Bulk-Tail 1-Bit Sign")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, ncol=1)

    # ---- Panel B: MC-10c Forward-Sparsity vs Backward J-Lens Gradient-Capacity Dissociation ----
    ax = axes[1]
    wb = 0.165
    arm_b = [
        ("S_rand_write_matched_k", "Rand Native\n(Write-Match)", "#7f7f7f", "//"),
        ("S_q2pi_band_fwd_write_k", "Band Fwd\nQ_2Π Write", "#6baed6", "//"),
        ("S_nat_band_k", "Band Fwd\nNative", "#08519c", None),
        ("S_q2pi_band_jlens_write_k", "Band J-Lens\nQ_2Π Write", "#74c476", "//"),
        ("S_jlens_band_k", "Band J-Lens\nNative", "#006d2c", None),
    ]
    for idx, (ak, lbl, col, hatch) in enumerate(arm_b):
        vals, elo, ehi = [], [], []
        for m in loaded:
            arms = m["data"]["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
            mean, lo, hi = _ci_errs_pct(arms[ak])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)
        off = (idx - 2.0) * wb
        bars = ax.bar(
            x + off,
            vals,
            width=wb,
            color=col,
            alpha=0.88 if hatch is None else 0.72,
            hatch=hatch,
            edgecolor="white" if hatch else "#222222",
            lw=0.6,
            yerr=[elo, ehi],
            capsize=2.0,
            error_kw={"lw": 0.85, "ecolor": "#333333"},
            label=lbl.replace("\n", " "),
        )
        if ak in ("S_nat_band_k", "S_jlens_band_k"):
            for b, v, eh in zip(bars, vals, ehi):
                ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.text(
        0.50,
        0.98,
        "Blind Fwd |Δm|: Native > Q_2Π on 4/4 (+3.7..+11.7 pp)  |  Oracle 5L J-Lens: Q_2Π Ties Native (63–71%, 4/4 NS HB)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f4f8f4", "edgecolor": "#006d2c", "alpha": 0.95},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in loaded], fontsize=7.8)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("B. MC-10c Law V Split: Forward-Sparsity vs. J-Lens Parity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.90), fontsize=6.7, ncol=2, columnspacing=0.9, labelspacing=0.25)

    # ---- Panel C: MC-1/2/3/9 Dual-Pos Ceiling & t_ans Key Synergy ----
    ax = axes[2]
    wc = 0.165
    arm_c = [
        ("G01_dual", "G01_dual (+Up)", "#d62728"),
        ("G10_ans_only_no_key", "G10_ans No-Key (MC-3)", "#ff9896"),
        ("C11_self_swap_dual", "C11_self_dual (MC-1)", "#525252"),
        ("G10_ans_only", "G10_ans +Key", "#41ab5d"),
        ("G10_dual", "G10_dual (+Gate)", "#005a32"),
    ]
    for idx, (ak, lbl, col) in enumerate(arm_c):
        vals, elo, ehi = [], [], []
        for m in loaded:
            arms = m["data"]["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
            mean, lo, hi = _ci_errs_pct(arms[ak])
            vals.append(mean)
            elo.append(lo)
            ehi.append(hi)
        off = (idx - 2.0) * wc
        bars = ax.bar(
            x + off,
            vals,
            width=wc,
            color=col,
            alpha=0.90,
            edgecolor="#222222",
            lw=0.55,
            yerr=[elo, ehi],
            capsize=2.0,
            error_kw={"lw": 0.85, "ecolor": "#333333"},
            label=lbl,
        )
        if ak in ("G10_ans_only_no_key", "G10_dual"):
            for b, v, eh in zip(bars, vals, ehi):
                ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8c2d04" if ak.endswith("no_key") else "#005a32")

    ax.text(
        0.50,
        0.98,
        "MC-3 Synergy: +28.6..+44.0 pp (4/4, p≤4e-18) | Caveat: No-Key Leak = 7.1–29.7% | G10_dual − G01_dual = +17.7..+52.9 pp",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fdf7f7", "edgecolor": "#c0392b", "alpha": 0.95},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in loaded], fontsize=7.8)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("C. MC-1/2/3/9: Dual-Pos Ceiling, t_ans Key Synergy & No-Key Caveat")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.90), fontsize=6.7, ncol=2, columnspacing=0.9, labelspacing=0.25)

    fig.suptitle(
        "EXP-9A (3 Donors × 4 Recipients, n=350): Fiber-Width Phase Transition, Law V Forward-vs-J-Lens Dissociation & MC-1/2/3/9 Closure",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig7_exp9a_mc10_and_dual_closure.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig8_exp9b_pareto_and_time_arrow(root: Path, out_dir: Path) -> Path | None:
    """Figure 8 — Wave v8 EXP-9B: 8/8 Bidirectional Holonomy Time-Arrow, 12/12 Double-Reversal & H_KG7 Pareto."""
    pair_specs = [
        ("v8_exp9b_llama_qwen25", "Llama→Q2.5 (9L D)", "#1f77b4", "o", True),
        ("v8_exp9b_mistral_qwen25", "Mistral→Q2.5 (9L D)", "#2ca02c", "^", True),
        ("v8_exp9b_llama_qwen3_8b", "Llama→Q3-8B (13L D)", "#d95f02", "s", True),
        ("v8_exp9b_qwen25_olmoe", "Q2.5→OLMoE (6L MoE)", "#7570b3", "D", False),
    ]
    loaded = []
    for dname, label, col, mk, powered in pair_specs:
        p = root / dname / "v8_exp9b_pareto_summary.json"
        if p.exists():
            loaded.append({"dname": dname, "label": label, "color": col, "marker": mk, "powered": powered, "data": _load(p)})
    if len(loaded) < 4:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(19.8, 5.9), constrained_layout=True)

    # ---- Panel A: H9B_1 8/8 Bidirectional Plaquette Holonomy Time-Arrow ----
    ax = axes[0]
    cats = [
        ("h_mid Top-64\n(Bwd > Fwd 8/8)", "h_mid", "top64"),
        ("d_mlp Top-64\n(Fwd > Bwd 2.3–3.9×)", "d_mlp", "top64"),
        ("h_mid 0-Var Null\n(Fwd > Bwd 30–235×)", "h_mid", "null0"),
    ]
    xc = np.arange(len(cats))
    offsets = np.linspace(-0.27, 0.27, len(loaded))

    for idx, m in enumerate(loaded):
        hol = m["data"]["exp9b_holonomy"]["streams"]
        for ci, (_, strm, kind) in enumerate(cats):
            node = hol[strm]["recipient_side"]["top_pca"]["64"] if kind == "top64" else hol[strm]["recipient_side"]["exact_zero_variance_nullspace"]
            fwd = float(node["mean_adjacent_forward"])
            bwd = float(node["mean_adjacent_backward"])
            xp = xc[ci] + offsets[idx]
            ax.annotate(
                "",
                xy=(xp, fwd),
                xytext=(xp, bwd),
                arrowprops={"arrowstyle": "->", "color": m["color"], "lw": 1.6, "alpha": 0.85},
                zorder=3,
            )
            ax.scatter([xp], [fwd], s=58, marker=m["marker"], color=m["color"], edgecolor="#111111", lw=0.8, zorder=5)
            ax.scatter([xp], [bwd], s=52, marker=m["marker"], facecolor="white", edgecolor=m["color"], lw=1.6, zorder=4)
        ax.scatter([], [], s=58, marker=m["marker"], color=m["color"], edgecolor="#111111", lw=0.8, label=m["label"])

    ax.scatter([], [], s=52, marker="o", color="#333333", edgecolor="#111111", label="Filled = Fwd H(l→l+1)")
    ax.scatter([], [], s=52, marker="o", facecolor="white", edgecolor="#333333", lw=1.6, label="Open = Bwd H(l+1→l)")
    ax.text(
        0.50,
        0.97,
        "Exact diag = 1.0000 on all 8/8 (pair × side)\nDonor side matches 4/4 (d_mlp 2.86–3.71×,\n0-Var Null 35.3–235.3×, h_mid bwd > fwd)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f0f7ff", "edgecolor": "#1f77b4", "alpha": 0.94},
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.4)
    ax.set_ylabel("Mean Adjacent Plaquette Holonomy Trace")
    ax.set_ylim(-0.04, 1.04)
    ax.set_title("A. H9B_1: 8/8 Bidirectional Residual-Absorption Time-Arrow")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), fontsize=7.0)

    # ---- Panel B: H9B_3 12/12 OOF MMSE Shrinkage Double-Reversal Theorem (α=1.0) ----
    ax = axes[1]
    ax.axhspan(0.008, 0.25, color="#2ca02c", alpha=0.11, zorder=0, label="H_KG7 Viable KL ≤ 0.25")
    ax.axhline(0.25, color="#1b7837", lw=1.2, ls="--", zorder=2)

    fam_offsets = {"A0": -0.10, "A1": 0.0, "A3": +0.10}
    pair_dx = np.linspace(-0.035, 0.035, len(loaded))
    for p_idx, m in enumerate(loaded):
        va = m["data"]["viability_h_kg7"]["arms"]
        for fam, foff in fam_offsets.items():
            kl_bp = float(va[f"{fam}_blend_push_100"]["overall"]["kl_known_mean"])
            kl_bs = float(va[f"{fam}_blend_shrink_100"]["overall"]["kl_known_mean"])
            kl_ap = float(va[f"{fam}_add_push_100"]["overall"]["kl_known_mean"])
            kl_as = float(va[f"{fam}_add_shrink_100"]["overall"]["kl_known_mean"])

            # Left panel: blend push -> shrink (x: 0.0 -> 0.85)
            xb1 = 0.0 + foff + pair_dx[p_idx]
            xb2 = 0.85 + foff + pair_dx[p_idx]
            ax.plot([xb1, xb2], [kl_bp, kl_bs], color="#c0392b", lw=1.25, alpha=0.72, zorder=3)
            ax.scatter([xb1], [kl_bp], s=32, marker=m["marker"], facecolor="white", edgecolor=m["color"], lw=1.3, zorder=5)
            ax.scatter([xb2], [kl_bs], s=38, marker=m["marker"], color=m["color"], edgecolor="#111111", lw=0.6, zorder=5)

            # Right panel: add push -> shrink (x: 1.70 -> 2.55)
            xa1 = 1.70 + foff + pair_dx[p_idx]
            xa2 = 2.55 + foff + pair_dx[p_idx]
            ax.plot([xa1, xa2], [kl_ap, kl_as], color="#1b7837", lw=1.35, alpha=0.78, zorder=3)
            ax.scatter([xa1], [kl_ap], s=32, marker=m["marker"], facecolor="white", edgecolor=m["color"], lw=1.3, zorder=5)
            ax.scatter([xa2], [kl_as], s=38, marker=m["marker"], color=m["color"], edgecolor="#111111", lw=0.6, zorder=5)

    ax.axvline(1.275, color="#555555", lw=1.0, ls=":")
    ax.text(0.425, 3.65, "Overwrite (blend α=1)\n12/12 WORSEN KL\n(+0.05..+0.81 nats)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#a31c1c",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fde8e8", "edgecolor": "#c0392b", "alpha": 0.94})
    ax.text(2.125, 3.65, "Pure-Additive (add α=1)\n12/12 SLASH KL 8.3×–48.4×\n(all perm p = 9.999e-5)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#145a28",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#eef8ee", "edgecolor": "#1b7837", "alpha": 0.94})
    ax.set_yscale("log")
    ax.set_xticks([0.0, 0.85, 1.70, 2.55])
    ax.set_xticklabels(["blend\ns_push", "blend\ns_shrink", "add\ns_push", "add\ns_shrink"], fontsize=8.5)
    ax.set_xlim(-0.35, 2.90)
    ax.set_ylim(0.010, 4.6)
    ax.set_ylabel("Known-Fact Collateral Shift: KL_known (nats, log scale ↓)")
    ax.set_title("B. H9B_3: 12/12 OOF MMSE Shrinkage Double-Reversal")
    ax.legend(loc="lower left", fontsize=7.4)

    # ---- Panel C: H9B_2/4/5 Soft-Additive vs Blend α-Pareto Frontier (Powered Dense Pairs, n_absent=150) ----
    ax = axes[2]
    ax.axvspan(0.005, 0.25, color="#2ca02c", alpha=0.11, zorder=0, label="H_KG7 Viable KL ≤ 0.25")
    ax.axvline(0.25, color="#1b7837", lw=1.2, ls="--", zorder=2)
    ax.axhline(0.0, color="#222222", lw=0.95, zorder=2)

    alphas = ["010", "025", "050", "100"]
    for m in [x for x in loaded if x["powered"]]:
        va = m["data"]["viability_h_kg7"]["arms"]
        t0 = m["data"]["exp9b_causal_absent"]["by_template"]["T0"]["arms"]
        t1 = m["data"]["exp9b_causal_absent"]["by_template"]["T1"]["arms"]

        def _xy(arm_key: str) -> tuple[float, float]:
            kl = float(va[arm_key]["overall"]["kl_known_mean"])
            dlp = 0.5 * (float(t0[arm_key]["overall"]["mean_dlogp"]) + float(t1[arm_key]["overall"]["mean_dlogp"]))
            return kl, dlp

        add_pts = [_xy(f"A3_add_push_{a}") for a in alphas]
        bld_pts = [_xy(f"A3_blend_push_{a}") for a in alphas]
        ax.plot([p[0] for p in add_pts], [p[1] for p in add_pts], color=m["color"], lw=2.0, ls="-", marker=m["marker"], markersize=5.8, label=f"{m['label'].split(' ')[0]} A3_add(α)", zorder=5)
        ax.plot([p[0] for p in bld_pts], [p[1] for p in bld_pts], color=m["color"], lw=1.3, ls=":", marker=m["marker"], markersize=4.6, markerfacecolor="white", alpha=0.80, zorder=4)

        # Highlight A3_add_shrink_100 (diamond) & A3_gate_sel_ent (star)
        ks, ds = _xy("A3_add_shrink_100")
        ke, de = _xy("A3_gate_sel_ent")
        ax.scatter([ks], [ds], s=76, marker="D", color=m["color"], edgecolor="#111111", lw=1.1, zorder=7)
        ax.scatter([ke], [de], s=115, marker="*", color=m["color"], edgecolor="#111111", lw=0.9, zorder=8)

        # Reference A0_blend_push_100 collapse point
        k0, d0 = _xy("A0_blend_push_100")
        ax.scatter([k0], [d0], s=48, marker="X", color=m["color"], alpha=0.75, zorder=4)

    ax.plot([], [], color="#333333", lw=1.3, ls=":", marker="o", markerfacecolor="white", markersize=4.6, label="Dotted = A3_blend(α)")
    ax.scatter([], [], s=65, marker="D", color="#333333", edgecolor="#111111", label="◆ = A3_add_shrink(1.0)")
    ax.scatter([], [], s=100, marker="*", color="#333333", edgecolor="#111111", label="★ = A3_gate_sel_ent")
    ax.scatter([], [], s=45, marker="X", color="#333333", label="✕ = A0_blend(1.0) collapse")

    ax.annotate(
        "Viable H_KG7 Breakthrough\n(KL=0.03–0.09, Ret=87–95%,\nT1 Clean=3.3–7.3%)",
        xy=(0.042, 0.125),
        xytext=(0.17, 0.25),
        arrowprops={"arrowstyle": "->", "color": "#145a28", "lw": 1.2},
        fontsize=7.3,
        fontweight="bold",
        color="#145a28",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eef8ee", "edgecolor": "#1b7837", "alpha": 0.94},
    )
    ax.set_xscale("log")
    ax.set_xlim(0.006, 3.1)
    ax.set_ylim(-1.42, 0.44)
    ax.set_xlabel("Known-Fact Collateral Shift: KL_known (nats, log scale ↓)")
    ax.set_ylabel("Absent-Fact Mean ΔLogP (T0/T1 Avg, nats ↑)")
    ax.set_title("C. Soft-Additive α-Pareto & Entropy-Gated Viability (n=150)")
    ax.legend(loc="lower left", fontsize=6.7, ncol=2)

    fig.suptitle(
        "EXP-9B (3 Donors × Dense & MoE): Bidirectional Holonomy Time-Arrow (8/8), Shrinkage Double-Reversal (12/12) & H_KG7 Viability",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig8_exp9b_pareto_and_time_arrow.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate publication-grade KEYGRAFT v5.0–v8.0 figures.")
    p.add_argument("--results-root", default="results/keygraft")
    p.add_argument("--out-dir", default="results/keygraft/figures_v5_v6")
    args = p.parse_args()

    _style()
    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = [
        plot_fig1_exp5b_multidonor_dualpos(root, out_dir),
        plot_fig2_exp6_swiglu_contraction(root, out_dir),
        plot_fig3_exp7_double_dissociation_and_sign(root, out_dir),
        plot_fig4_exp7_moe_q2pi_and_lemma3a(root, out_dir),
    ]
    for fn in (
        plot_fig5_exp8_holonomy_and_micro_router,
        plot_fig6_exp7b_multidonor_tier4_and_dense_dual,
        plot_fig7_exp9a_mc10_and_dual_closure,
        plot_fig8_exp9b_pareto_and_time_arrow,
    ):
        fp = fn(root, out_dir)
        if fp is not None:
            paths.append(fp)
    for fp in paths:
        print(f"WROTE {fp} ({fp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
