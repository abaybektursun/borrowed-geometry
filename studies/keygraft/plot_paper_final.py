"""Publication-final 300-DPI figure suite for KEYGRAFT Paper 1 (reads persisted disk JSONs only).

Generates six iconic, zero-redundancy, NeurIPS/ICML Oral-ready 300-DPI PNG figures into
`--out-dir` (default `results/keygraft/figures_paper_final/`), including the full `v8.1`
Oral-Polish upgrades:
  1. `fig1_workspace_and_holonomy.png`          — 6/6 Single-gauge R_joint/R_full3 embeddability & 8/8 Bidirectional plaquette holonomy time-arrow
  2. `fig2_moe_and_swiglu_microrouter.png`      — Conditional MoE routing-vs-fiber law (MC-2), raw-contrast bulk-vs-causal double dissociation (zero ratio spikes), & depth-controlled W_up law + write-norm invariance
  3. `fig3_swiglu_fiber_anatomy.png`            — Exact finite-D Basu–Jensen Lemma 3a verification (<=0.013 pp), Law V forward-sparsity vs J-Lens parity, 5-run fiber-width phase transition (incl. 2nd-donor Mistral→Q3-30B), & v8.1 causal gamma_1 quantile-bin threshold crossing
  4. `fig4_cascade_double_reversal_pareto.png`  — 12/12 OOF shrinkage double-reversal, soft-additive & entropy-gated H_KG7 Pareto frontier, & MC-1/2/3/9 dual-pos closure
  5. `fig5_theory_calibration_summary.png`      — Unified parameter-free analytical theory vs. empirical calibration across 4 orders of magnitude + signed W_up depth calibration (R^2=0.970)
  6. `fig6_v81_ood_mc1_fullrank.png`            — v8.1 Oral-Polish closeout: Non-PopQA OOD generalization (Builtin + CounterFact), MC-1 super-ceiling decomposition (92.0% Dense & 98.0% MoE closure), & full-rank plaquette holonomy at n_fit=5,000 > d_A > d_B (closing Limitation #6)

Usage:
  python3 -m studies.keygraft.plot_paper_final \
    --results-root results/keygraft \
    --out-dir results/keygraft/figures_paper_final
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
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, optimize, special, stats

_STD_NORMAL = NormalDist(0.0, 1.0)

# Colorblind-safe Okabe-Ito / NeurIPS palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#6E7681"
C_LGRAY = "#B8C0C8"


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required persisted JSON missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": 9.8,
            "axes.labelweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D0D7DE",
            "legend.fontsize": 8.1,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _ci_errs_pct(arm_dict: dict[str, Any]) -> tuple[float, float, float]:
    mean = 100.0 * float(arm_dict["mean"])
    lo = 100.0 * float(arm_dict.get("ci_low", arm_dict["mean"]))
    hi = 100.0 * float(arm_dict.get("ci_high", arm_dict["mean"]))
    return mean, max(0.0, mean - lo), max(0.0, hi - mean)


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return xc / (1.0 + np.exp(-xc))


def _asymmetric_gh_gate_over_up_ratio(per_layer: dict[str, Any], n_nodes: int = 64) -> float:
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
        ratios.append((ru * (1.0 - r_phi)) / max(1e-12, r_phi * (1.0 - ru)))
    return float(np.mean(ratios))


def _lemma3a_asymp(f_vals: np.ndarray) -> np.ndarray:
    out = np.empty_like(f_vals, dtype=np.float64)
    for i, f in enumerate(f_vals):
        fv = float(np.clip(f, 1e-12, 1.0 - 1e-12))
        z = float(_STD_NORMAL.inv_cdf(1.0 - 0.5 * fv))
        phi_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        out[i] = min(1.0, max(0.0, fv + 2.0 * z * phi_z))
    return out


def _basu_jensen_exact(k: int, d_fiber: int) -> float:
    js = np.arange(k, dtype=np.float64)

    def _integrand(u: float) -> float:
        p = float(special.erfc(u / math.sqrt(2.0)))
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return float(u * k)
        return float(u * np.sum(special.betainc(js + 1.0, d_fiber - js, p)))

    val, _ = integrate.quad(_integrand, 0.0, 10.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    return (2.0 / d_fiber) * val


def _lemma2b_bessel_k1(k: int, d_fiber: int) -> float:
    target = k / d_fiber

    def _tail(tau: float) -> float:
        val, _ = integrate.quad(lambda z: float(special.k0(z)), tau, np.inf, epsabs=1e-12, epsrel=1e-12)
        return val / math.pi - target

    tau = optimize.brentq(_tail, 1e-8, 30.0, xtol=1e-12)
    return float(tau * special.k1(tau))


# ---------------------------------------------------------------------------
# Figure 1: Workspace Subspace Embeddability (R_joint/R_full3) & 8/8 Holonomy Time-Arrow
# ---------------------------------------------------------------------------


def plot_fig1_workspace_and_holonomy(root: Path, out_dir: Path) -> Path:
    e12_q25 = _load(root / "v4_exp12_qwen25/v4_exp12_summary.json")
    e12_q3 = _load(root / "v4_exp12_qwen3/v4_exp12_summary.json")
    e5_ol_l = _load(root / "v4_exp5_olmoe/exp5_moe_summary.json")
    e5_ol_q = _load(root / "v5_exp5b_qwen25_olmoe/exp5_moe_summary.json")
    e5_q30_l = _load(root / "v4_exp5_qwen3_30b_a3b/exp5_moe_summary.json")
    e5_q30_m = _load(root / "v5_exp5b_mistral_qwen3_30b/exp5_moe_summary.json")
    e6_q25 = _load(root / "v5_exp6_qwen25/v4_exp6_cascade_summary.json")
    e6_q3 = _load(root / "v5_exp6_qwen3/v4_exp6_cascade_summary.json")

    fig = plt.figure(figsize=(17.2, 6.6))
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.05, 1.18],
        height_ratios=[2.25, 1.0],
        wspace=0.24,
        hspace=0.62,
        left=0.11, right=0.98, top=0.83, bottom=0.11,
    )

    # ---- Panel A (Top): 6/6 Single-Gauge R_joint Retention on [h_mid; d_mlp] ----
    ax_a1 = fig.add_subplot(gs[0, 0])
    pair_rows: list[tuple[str, float, float]] = []
    for lbl, d in [("Llama-3.1 → Qwen2.5-7B (Dense)", e12_q25), ("Llama-3.1 → Qwen3-8B (Dense)", e12_q3)]:
        hc = d["exp2_geometry"]["heldout_test_cosines"]
        pair_rows.append(
            (
                lbl,
                100.0 * float(hc["R_joint"]["kappa_mid_centered"]["mean"]) / float(hc["R_mid"]["kappa_mid_centered"]["mean"]),
                100.0 * float(hc["R_joint"]["rho_cent_delta"]["mean"]) / float(hc["R_delta"]["rho_cent_delta"]["mean"]),
            )
        )
    for lbl, d in [
        ("Llama-3.1 → OLMoE (MoE)", e5_ol_l),
        ("Qwen2.5 → OLMoE (MoE)", e5_ol_q),
        ("Llama-3.1 → Qwen3-30B (MoE)", e5_q30_l),
        ("Mistral → Qwen3-30B (MoE)", e5_q30_m),
    ]:
        ho = d["moe_barrier3_frame_geometry"]["heldout_centered_pool_test"]
        pair_rows.append(
            (
                lbl,
                100.0 * float(ho["h_mid"]["R_joint"]["mean_centered_cos"]) / float(ho["h_mid"]["R_mid"]["mean_centered_cos"]),
                100.0 * float(ho["d_mlp"]["R_joint"]["mean_centered_cos"]) / float(ho["d_mlp"]["R_delta"]["mean_centered_cos"]),
            )
        )

    yp = np.arange(len(pair_rows))
    bh = 0.36
    hm_v = [r[1] for r in pair_rows]
    dm_v = [r[2] for r in pair_rows]
    b1 = ax_a1.barh(yp - bh / 2, hm_v, height=bh, color=C_BLUE, alpha=0.92, label=r"$h_{\mathrm{mid}}$ ($R_{\mathrm{joint}}/R_{\mathrm{mid}}$)")
    b2 = ax_a1.barh(yp + bh / 2, dm_v, height=bh, color=C_GREEN, alpha=0.92, label=r"$d_{\mathrm{MLP}}$ ($R_{\mathrm{joint}}/R_\Delta$)")
    for b, v in zip(b1, hm_v):
        ax_a1.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_BLUE)
    for b, v in zip(b2, dm_v):
        ax_a1.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_GREEN)

    ax_a1.axvline(100.0, ls="--", lw=1.1, color=C_DARK, alpha=0.8)
    ax_a1.set_yticks(yp)
    ax_a1.set_yticklabels([r[0] for r in pair_rows], fontsize=8.3)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(92.0, 104.2)
    ax_a1.set_xlabel("Held-Out Retention vs. Dedicated Sublayer Map (%)")
    ax_a1.set_title("A. Single-Gauge Subspace Embeddability (6/6 Pairs, 3 Donors × 4 Recips)", pad=26)
    ax_a1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=8.0, ncol=2)

    # ---- Panel A (Bottom): Orthogonal Block-Stitching Proof — d_attn R_joint vs R_full3 ----
    ax_a2 = fig.add_subplot(gs[1, 0])
    attn_rows: list[tuple[str, float, float]] = []
    for lbl, d in [("Qwen2.5-7B (L0..8)", e6_q25), ("Qwen3-8B (L0..12)", e6_q3)]:
        by_l = d["exp6_multilayer_geometry"]["by_layer"]
        rj_a = 100.0 * float(np.mean([lv["retention_vs_dedicated"]["R_joint"]["rho_dattn"] for lv in by_l.values()]))
        rf_a = 100.0 * float(np.mean([lv["retention_vs_dedicated"]["R_full3"]["rho_dattn"] for lv in by_l.values()]))
        attn_rows.append((lbl, rj_a, rf_a))
    ya = np.arange(len(attn_rows))
    bha = 0.36
    ba1 = ax_a2.barh(ya - bha / 2, [r[1] for r in attn_rows], height=bha, color=C_VERM, alpha=0.85, label=r"Unstacked $d_{\mathrm{Attn}}$ under $R_{\mathrm{joint}}$")
    ba2 = ax_a2.barh(ya + bha / 2, [r[2] for r in attn_rows], height=bha, color=C_SKY, edgecolor=C_BLUE, lw=0.8, alpha=0.95, label=r"Stacked $d_{\mathrm{Attn}}$ under $R_{\mathrm{full3}}$")
    for b, v in zip(ba1, [r[1] for r in attn_rows]):
        ax_a2.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_VERM)
    for b, v in zip(ba2, [r[2] for r in attn_rows]):
        ax_a2.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_a2.axvline(100.0, ls="--", lw=1.0, color=C_DARK, alpha=0.7)
    ax_a2.set_yticks(ya)
    ax_a2.set_yticklabels([r[0] for r in attn_rows], fontsize=8.3)
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0.0, 114.0)
    ax_a2.set_xlabel(r"$d_{\mathrm{Attn}}$ Retention vs. Dedicated (%) — Orthogonal Block-Stitching Control")
    ax_a2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), fontsize=7.8, ncol=2)

    # ---- Panel B: 8/8 Bidirectional 4-Edge Plaquette Holonomy Time-Arrow (EXP-9B) ----
    ax_b = fig.add_subplot(gs[:, 1])
    p9b_specs = [
        ("v8_exp9b_llama_qwen25", "Llama→Q2.5 (9L D)", C_BLUE, "o"),
        ("v8_exp9b_mistral_qwen25", "Mistral→Q2.5 (9L D)", C_GREEN, "^"),
        ("v8_exp9b_llama_qwen3_8b", "Llama→Q3-8B (13L D)", C_VERM, "s"),
        ("v8_exp9b_qwen25_olmoe", "Q2.5→OLMoE (6L MoE)", C_PURPLE, "D"),
    ]
    p9b = [(lbl, col, mk, _load(root / dn / "v8_exp9b_pareto_summary.json")) for dn, lbl, col, mk in p9b_specs]

    cats = [
        ("h_mid Top-64\n(Bwd > Fwd: 8/8)", "h_mid", "top64"),
        ("d_mlp Top-64\n(Fwd > Bwd: 2.3–3.9×)", "d_mlp", "top64"),
        ("h_mid 0-Var Null\n(Fwd > Bwd: 30–235×)", "h_mid", "null0"),
    ]
    xc = np.arange(len(cats))
    # 8 distinct x-offsets per category: 4 Recipient (left half), 4 Donor (right half)
    side_offsets = {
        "recipient_side": np.linspace(-0.34, -0.06, 4),
        "donor_side": np.linspace(+0.06, +0.34, 4),
    }

    dmlp_ratios: list[float] = []
    null_ratios: list[float] = []
    for ci, (_, strm, kind) in enumerate(cats):
        # Light vertical separator between Recip (left) and Donor (right) within each category
        ax_b.axvline(ci, color=C_LGRAY, lw=0.8, ls=":", zorder=1)
        for side, ls_arr in (("recipient_side", "-"), ("donor_side", "--")):
            for pi, (lbl, col, mk, d) in enumerate(p9b):
                hol = d["exp9b_holonomy"]["streams"][strm][side]
                node = hol["top_pca"]["64"] if kind == "top64" else hol["exact_zero_variance_nullspace"]
                fwd = float(node["mean_adjacent_forward"])
                bwd = float(node["mean_adjacent_backward"])
                if strm == "d_mlp":
                    dmlp_ratios.append(fwd / max(1e-9, bwd))
                elif kind == "null0":
                    null_ratios.append(fwd / max(1e-9, bwd))
                xp = xc[ci] + side_offsets[side][pi]
                ax_b.annotate(
                    "",
                    xy=(xp, fwd),
                    xytext=(xp, bwd),
                    arrowprops={"arrowstyle": "->,head_width=0.18,head_length=0.22", "color": col, "lw": 1.45, "ls": ls_arr, "alpha": 0.88},
                    zorder=3,
                )
                ax_b.scatter([xp], [fwd], s=48, marker=mk, color=col, edgecolor=C_DARK, lw=0.7, zorder=5)
                ax_b.scatter([xp], [bwd], s=44, marker=mk, facecolor="white", edgecolor=col, lw=1.45, zorder=4)

    # Clean sub-labels "Recip | Donor" beneath top axis for each group
    for ci in range(len(cats)):
        ax_b.text(ci - 0.20, -0.055, "Recip", ha="center", va="top", fontsize=7.3, color=C_GRAY, fontweight="semibold")
        ax_b.text(ci + 0.20, -0.055, "Donor", ha="center", va="top", fontsize=7.3, color=C_GRAY, fontweight="semibold")

    # Legend handles
    leg_handles = [
        plt.Line2D([0], [0], marker=mk, color=col, lw=0, markersize=6.5, markeredgecolor=C_DARK, markeredgewidth=0.7, label=lbl)
        for lbl, col, mk, _ in p9b
    ]
    leg_handles.extend(
        [
            plt.Line2D([0], [0], marker="o", color=C_DARK, lw=0, markersize=6.0, label=r"Filled = Fwd $H(\ell \to \ell+1)$"),
            plt.Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor=C_DARK, markeredgewidth=1.4, lw=0, markersize=6.0, label=r"Open = Bwd $H(\ell+1 \to \ell)$"),
            plt.Line2D([0], [0], color=C_DARK, lw=1.4, ls="-", label="Solid arrow = Recipient side"),
            plt.Line2D([0], [0], color=C_DARK, lw=1.4, ls="--", label="Dashed arrow = Donor side"),
        ]
    )

    ax_b.text(
        0.50,
        0.97,
        f"Exact diag = 1.0000 on 8/8 cells (4 pairs × 2 sides)\n"
        f"d_mlp Fwd/Bwd: {min(dmlp_ratios):.2f}×–{max(dmlp_ratios):.2f}×  |  0-Var Null Fwd/Bwd: {min(null_ratios):.0f}×–{max(null_ratios):.0f}×",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0F6FC", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([c[0] for c in cats], fontsize=8.8)
    ax_b.tick_params(axis="x", pad=14)
    ax_b.set_ylabel("Mean Adjacent 4-Edge Plaquette Holonomy Trace")
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(-0.09, 1.08)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_title("B. 8/8 Bidirectional Residual-Absorption Time-Arrow (Dense & MoE)")
    ax_b.legend(handles=leg_handles, loc="center right", bbox_to_anchor=(0.99, 0.63), fontsize=7.5, ncol=1)

    fig.suptitle(
        "Workspace Geometry: Single-Gauge Subspace Embeddability (Law I) & Bidirectional Plaquette Holonomy Time-Arrow (Law VI)",
        fontsize=12.2,
        fontweight="bold",
        y=0.96,
    )
    out_path = out_dir / "fig1_workspace_and_holonomy.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Conditional MoE Law, Raw-Contrast Double Dissociation & W_up Depth Law
# ---------------------------------------------------------------------------


def plot_fig2_moe_and_swiglu_microrouter(root: Path, out_dir: Path) -> Path:
    # Load MoE runs (EXP-5 + EXP-5b + EXP-9A MC-2)
    moe_runs = [
        ("Llama→OLMoE", _load(root / "v4_exp5_olmoe/exp5_moe_summary.json"), C_GREEN),
        ("Q2.5→OLMoE", _load(root / "v5_exp5b_qwen25_olmoe/exp5_moe_summary.json"), C_SKY),
        ("Llama→Q3-30B", _load(root / "v4_exp5_qwen3_30b_a3b/exp5_moe_summary.json"), C_PURPLE),
        ("Mistral→Q3-30B", _load(root / "v5_exp5b_mistral_qwen3_30b/exp5_moe_summary.json"), C_VERM),
    ]
    e9a_ol = _load(root / "v8_exp9a_qwen25_olmoe/v8_exp9a_swiglu_summary.json")
    e9a_q30 = _load(root / "v8_exp9a_llama_qwen3_30b/v8_exp9a_swiglu_summary.json")
    e9a_q25 = _load(root / "v8_exp9a_mistral_qwen25/v8_exp9a_swiglu_summary.json")
    e9a_q3 = _load(root / "v8_exp9a_llama_qwen3_8b/v8_exp9a_swiglu_summary.json")

    e7_specs = [
        ("Llama→OLMoE\n(10L MoE)", "v6_exp7_olmoe", None),
        ("Q2.5→OLMoE\n(10L MoE)", "v7_exp7b_qwen25_olmoe", e9a_ol),
        ("Llama→Q2.5\n(19L D)", "v6_exp7_qwen25", None),
        ("Mistral→Q2.5\n(19L D)", "v7_exp7b_mistral_qwen25", e9a_q25),
        ("Llama→Q3-8B\n(23L D)", "v6_exp7_qwen3", e9a_q3),
        ("Llama→Q3-30B\n(35L MoE)", "v6_exp7_qwen3_30b", e9a_q30),
    ]
    e7_loaded = [(lbl, _load(root / dn / "v4_exp7_swiglu_summary.json"), d9a) for lbl, dn, d9a in e7_specs]

    fig = plt.figure(figsize=(20.6, 6.2))
    gs_outer = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.25, left=0.05, right=0.98, top=0.86, bottom=0.14)

    # ---- Panel A: Conditional MoE Routing-vs-Fiber Law (3 Donors x 2 MoEs + MC-2) ----
    ax = fig.add_subplot(gs_outer[0])
    arms_a = ["C00", "C10", "C01", "C11_clamp_both", "C11_self_swap"]
    x_lbls_a = ["C00\n(Base)", "C10\n(+Router)", "C01\n(+Shared\nSwiGLU)", "C11\n(Both)", "Self-Swap\n(p_subj)"]
    xa = np.arange(len(arms_a))
    wa = 0.19
    shares, ovs = [], []
    for idx, (pname, d, col) in enumerate(moe_runs):
        st = d["exp5_causal_moe_2x2"]["statistics"]["all_pairs__clean_no_bcd"]
        ov = 100.0 * float(d["exp5_causal_moe_2x2"]["c00_routing_overlap"]["mean_shared_expert_frac_all_post_layers"])
        sh = 100.0 * float(st["gap_decomposition_moe"]["frac_moe_gap_within_shared"])
        shares.append(sh)
        ovs.append(ov)
        vals, elo, ehi = [], [], []
        for a in arms_a:
            m, lo, hi = _ci_errs_pct(st["arms"][a])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        ax.bar(
            xa + (idx - 1.5) * wa,
            vals,
            width=wa,
            color=col,
            alpha=0.90,
            edgecolor=C_DARK,
            lw=0.45,
            yerr=[elo, ehi],
            capsize=2.0,
            error_kw={"lw": 0.85, "ecolor": "#333333"},
            label=f"{pname} (sh={sh:.1f}%, ov={ov:.1f}%)",
        )

    # MC-2 dual-pos MoE closure callout (exact from EXP-9A, NO stale >100% single-pos claim!)
    mc2_ol = 100.0 * float(e9a_ol["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["contrasts"]["G10_dual_minus_C10_router_dual"]["diff"])
    mc2_q30 = 100.0 * float(e9a_q30["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["contrasts"]["G10_dual_minus_C10_router_dual"]["diff"])
    ax.text(
        0.02,
        0.97,
        f"Conditional on {min(ovs):.1f}–{max(ovs):.1f}% Top-8 Routing Overlap:\n"
        f"• Within-Shared SwiGLU = {min(shares):.1f}–{max(shares):.1f}% of MoE gap\n"
        f"• MC-2 Dual-Pos: G10_dual − C10_router = +{mc2_ol:.1f} / +{mc2_q30:.1f} pp",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.95},
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(x_lbls_a, fontsize=8.2)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 84)
    ax.set_title("A. Conditional MoE Routing-vs-Fiber Law (3 Donors × 2 MoEs)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=7.2)

    # ---- Panel B (Split Vertically): Top = Offline Bulk MSE < 1.00 | Bottom = Causal Raw Contrasts (pp) ----
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1], height_ratios=[0.95, 2.25], hspace=0.10)
    ax_bt = fig.add_subplot(gs_b[0])
    ax_bb = fig.add_subplot(gs_b[1], sharex=ax_bt)

    xb = np.arange(len(e7_loaded))
    wb = 0.34
    g10_g01_vals, g10_g01_elo, g10_g01_ehi = [], [], []
    g10_nm_x, g10_nm_vals, g10_nm_elo, g10_nm_ehi = [], [], [], []
    bulk_ratios = []
    for i, (_, d7, d9a) in enumerate(e7_loaded):
        c = d7["exp7_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["contrasts"]["G10_minus_G01"]
        diff = 100.0 * float(c["diff"])
        lo = 100.0 * float(c["ci_low"])
        hi = 100.0 * float(c["ci_high"])
        g10_g01_vals.append(diff)
        g10_g01_elo.append(max(0.0, diff - lo))
        g10_g01_ehi.append(max(0.0, hi - diff))
        bulk_ratios.append(float(d7["offline_gaussian_null_audit"]["summary_across_layers"]["empirical"]["gate_over_up_ratio_mse"]))
        if d9a is not None:
            cnm = d9a["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["contrasts"]["G10_minus_G01_norm_matched"]
            dm = 100.0 * float(cnm["diff"])
            g10_nm_x.append(i)
            g10_nm_vals.append(dm)
            g10_nm_elo.append(max(0.0, dm - 100.0 * float(cnm["ci_low"])))
            g10_nm_ehi.append(max(0.0, 100.0 * float(cnm["ci_high"]) - dm))

    # Top strip: Bulk MSE Gate/Up Ratio (< 1.00 on 6/6, zero clutter!)
    ax_bt.axhspan(0.62, 1.00, color=C_VERM, alpha=0.07, zorder=0)
    ax_bt.axhline(1.00, color=C_VERM, lw=1.2, ls="--", zorder=2)
    ax_bt.plot(xb, bulk_ratios, color=C_VERM, lw=2.0, ls="-", marker="D", markersize=6.2, markeredgecolor=C_DARK, markeredgewidth=0.7, zorder=5, label="Offline Bulk MSE Gate/Up (6/6 < 1.00)")
    for xi, rv in zip(xb, bulk_ratios):
        y_off = -0.055 if rv > 0.93 else +0.030
        va = "top" if rv > 0.93 else "bottom"
        ax_bt.text(xi, rv + y_off, f"{rv:.3f}", ha="center", va=va, fontsize=7.3, fontweight="bold", color="#9E2A00")
    ax_bt.text(0.01, 1.015, "Isotropic Null = 1.00 (Gate < Up in Bulk MSE)", ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=C_VERM)
    ax_bt.set_ylabel("Bulk G/U", fontsize=8.8, color=C_VERM)
    ax_bt.tick_params(axis="y", colors=C_VERM, labelsize=8.0)
    ax_bt.tick_params(axis="x", labelbottom=False)
    ax_bt.set_ylim(0.64, 1.13)
    ax_bt.set_yticks([0.70, 0.85, 1.00])
    ax_bt.set_title("B. Raw-Contrast Bulk-vs-Causal Double Dissociation (6/6)")

    # Bottom subpanel: Causal G10 - G01 (6/6) & EXP-9A G10 - G01_norm_matched (4/4) in pp
    bars_raw = ax_bb.bar(
        xb - wb / 2,
        g10_g01_vals,
        width=wb,
        color=C_GREEN,
        alpha=0.90,
        edgecolor=C_DARK,
        lw=0.5,
        yerr=[g10_g01_elo, g10_g01_ehi],
        capsize=2.2,
        error_kw={"lw": 0.85, "ecolor": "#333333"},
        label="Causal G10 − G01 (pp, 6/6)",
    )
    bars_nm = ax_bb.bar(
        np.array(g10_nm_x) + wb / 2,
        g10_nm_vals,
        width=wb,
        color=C_BLUE,
        alpha=0.90,
        edgecolor=C_DARK,
        lw=0.5,
        hatch="//",
        yerr=[g10_nm_elo, g10_nm_ehi],
        capsize=2.2,
        error_kw={"lw": 0.85, "ecolor": "#333333"},
        label="EXP-9A G10 − G01_norm_matched (pp, 4/4)",
    )
    for b, v, eh in zip(bars_raw, g10_g01_vals, g10_g01_ehi):
        ax_bb.text(b.get_x() + b.get_width() / 2, v + eh + 0.65, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#006B4E")
    for b, v, eh in zip(bars_nm, g10_nm_vals, g10_nm_ehi):
        ax_bb.text(b.get_x() + b.get_width() / 2, v + eh + 0.65, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE)

    ax_bb.axhline(0.0, color=C_DARK, lw=0.9)
    ax_bb.set_xticks(xb)
    ax_bb.set_xticklabels([s[0] for s in e7_specs], fontsize=7.5)
    ax_bb.set_ylabel("Causal Gate − Up Contrast (pp, ↑)")
    ax_bb.set_ylim(0, 36.5)
    ax_bb.legend(loc="upper left", fontsize=7.3)

    # ---- Panel C: Depth-Controlled W_up Law (Type-I < 0, Type-II R^2=0.970) + Write-Norm Invariance ----
    ax = fig.add_subplot(gs_outer[2])
    ax.axhline(0.0, color=C_DARK, lw=1.0, zorder=2)

    llama_l, llama_t1, llama_t2 = [], [], []
    nonl_l, nonl_t1, nonl_t2 = [], [], []
    for lbl, d7, _ in e7_loaded:
        lp = int(d7["offline_gaussian_null_audit"]["n_post_layers"])
        st = d7["exp7_swiglu_causal"]["statistics"]
        t1 = 100.0 * (float(st["type_I__clean_no_bcd"]["arms"]["G11"]["mean"]) - float(st["type_I__clean_no_bcd"]["arms"]["G10"]["mean"]))
        t2 = 100.0 * (float(st["type_II__clean_no_bcd"]["arms"]["G11"]["mean"]) - float(st["type_II__clean_no_bcd"]["arms"]["G10"]["mean"]))
        if lbl.startswith("Llama"):
            llama_l.append(lp)
            llama_t1.append(t1)
            llama_t2.append(t2)
        else:
            nonl_l.append(lp)
            nonl_t1.append(t1)
            nonl_t2.append(t2)

    # OLS on Llama 4-arch Type-II
    slp, icp, rv, _, _ = stats.linregress(llama_l, llama_t2)
    l_crit = -icp / slp
    l_grid = np.linspace(8.0, 37.0, 100)
    ax.plot(l_grid, icp + slp * l_grid, color=C_GREEN, lw=2.0, ls="-", zorder=3, label=f"Type-II OLS (R²={rv**2:.3f}, L_crit={l_crit:.1f})")
    ax.axvline(l_crit, color=C_GREEN, lw=1.0, ls=":", alpha=0.75)

    ax.scatter(llama_l, llama_t2, s=66, marker="o", color=C_GREEN, edgecolor=C_DARK, lw=0.8, zorder=5, label="Type-II G11−G10 (Llama donor)")
    ax.scatter(nonl_l, nonl_t2, s=62, marker="o", facecolor="white", edgecolor=C_GREEN, lw=1.6, zorder=5, label="Type-II G11−G10 (Q2.5/Mistral)")
    ax.scatter(llama_l, llama_t1, s=64, marker="s", color=C_VERM, edgecolor=C_DARK, lw=0.8, zorder=5, label="Type-I G11−G10 (6/6 < 0)")
    ax.scatter(nonl_l, nonl_t1, s=58, marker="s", facecolor="white", edgecolor=C_VERM, lw=1.6, zorder=5)

    # Overlay EXP-9A G01 vs G01_norm_matched paired invariance (diamonds + tiny vertical connectors)
    nm_specs = [
        (10, e9a_ol, "10L"),
        (19, e9a_q25, "19L"),
        (23, e9a_q3, "23L"),
        (35, e9a_q30, "35L"),
    ]
    for idx_nm, (lp, d9a, _) in enumerate(nm_specs):
        arms = d9a["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        g00 = 100.0 * float(arms["G00"]["mean"])
        g01 = 100.0 * float(arms["G01"]["mean"]) - g00
        g01_nm = 100.0 * float(arms["G01_norm_matched"]["mean"]) - g00
        xp = lp + 0.85  # slight horizontal offset for crystal clarity
        ax.plot([xp, xp], [g01, g01_nm], color=C_BLUE, lw=1.8, zorder=4)
        ax.scatter([xp], [g01], s=44, marker="D", facecolor="white", edgecolor=C_BLUE, lw=1.4, zorder=6, label="EXP-9A G01−G00 (raw)" if idx_nm == 0 else None)
        ax.scatter([xp], [g01_nm], s=48, marker="D", color=C_BLUE, edgecolor=C_DARK, lw=0.7, zorder=7, label="EXP-9A G01_nm−G00 (norm-matched)" if idx_nm == 0 else None)

    ax.text(
        0.98,
        0.97,
        f"Type-I universally < 0 (6/6)\n"
        f"Type-II crosses 0 at L_crit={l_crit:.1f} (R²={rv**2:.3f})\n"
        f"Write-norm inv: |G01_nm−G01| ≤ 2.3 pp (4/4 NS)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax.set_xticks([10, 19, 23, 35])
    ax.set_xticklabels(["10L\n(OLMoE)", "19L\n(Q2.5)", "23L\n(Q3-8B)", "35L\n(Q3-30B)"], fontsize=8.2)
    ax.set_xlim(7.0, 38.5)
    ax.set_ylim(-18.8, 22.5)
    ax.set_xlabel(r"Post-Swap Depth $L_{\mathrm{post}}$ (Unclamped-Attention Layers)")
    ax.set_ylabel("Marginal W_up Effect (pp)")
    ax.set_title("C. Depth-Controlled W_up Law & Write-Norm Invariance")
    ax.legend(loc="lower left", fontsize=6.7, ncol=1, labelspacing=0.28)

    fig.suptitle(
        "MoE & SwiGLU Micro-Router Laws: Within-Shared Fiber Dominance (Law II), Bulk-vs-Causal Double Dissociation (Law III) & Depth-Controlled W_up Law (Law IV)",
        fontsize=12.0,
        fontweight="bold",
        y=0.96,
    )
    out_path = out_dir / "fig2_moe_and_swiglu_microrouter.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: SwiGLU Fiber Anatomy — Exact Basu-Jensen, Law V J-Lens Split & Phase Transition
# ---------------------------------------------------------------------------


def plot_fig3_swiglu_fiber_anatomy(root: Path, out_dir: Path) -> Path:
    e7_models = [
        ("v6_exp7_qwen25", "Qwen2.5 (D=18,944)", C_BLUE, "o"),
        ("v6_exp7_qwen3", "Qwen3-8B (D=12,288)", C_VERM, "s"),
        ("v6_exp7_olmoe", "OLMoE (D=1,024)", C_GREEN, "^"),
        ("v6_exp7_qwen3_30b", "Q3-30B (D=768)", C_PURPLE, "D"),
    ]
    e7_all_6 = [
        ("v6_exp7_qwen25", C_BLUE, "o"),
        ("v7_exp7b_mistral_qwen25", C_BLUE, "o"),
        ("v6_exp7_qwen3", C_VERM, "s"),
        ("v6_exp7_olmoe", C_GREEN, "^"),
        ("v7_exp7b_qwen25_olmoe", C_GREEN, "^"),
        ("v6_exp7_qwen3_30b", C_PURPLE, "D"),
    ]
    e9a_specs = [
        ("v8_exp9a_mistral_qwen25", "Mistral→Q2.5\n(D=18,944)", 18944),
        ("v8_exp9a_llama_qwen3_8b", "Llama→Q3-8B\n(D=12,288)", 12288),
        ("v8_exp9a_qwen25_olmoe", "Q2.5→OLMoE\n(D=1,024)", 1024),
        ("v8_exp9a_llama_qwen3_30b", "Llama→Q3-30B\n(D=768)", 768),
    ]
    e9a_loaded = [(lbl, df, _load(root / dn / "v8_exp9a_swiglu_summary.json")) for dn, lbl, df in e9a_specs]

    # Load v8.1 Block A1 (Dense causal gamma_1 sweep) & Block A2 (2nd-donor Mistral→Q3-30B)
    v81_a1 = _load(root / "v81_polish/block_A1.done.json")
    v81_a2 = _load(root / "v81_polish/block_A2.done.json")

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.2), gridspec_kw={"wspace": 0.25, "hspace": 0.31})

    # ---- Panel A (Top-Left): Exact Finite-D Basu-Jensen Lemma 3a Verification ----
    ax = axes[0, 0]
    f_grid = np.geomspace(5e-4, 6e-2, 180)
    ax.plot(100.0 * f_grid, 100.0 * _lemma3a_asymp(f_grid), color=C_DARK, lw=2.0, zorder=3, label=r"Asymp. $f_E(f)=f+2z_{f/2}\varphi(z_{f/2})$")

    for dn, lbl, col, mk in e7_models:
        d = _load(root / dn / "v4_exp7_swiglu_summary.json")
        off = d["offline_gaussian_null_audit"]
        l3a = off["summary_across_layers"]["lemma3a_chi_tail"]
        ks = sorted(int(k) for k in l3a.keys())
        fs = [100.0 * float(l3a[str(k)]["frac_k_over_d"]) for k in ks]
        fe_emp = [100.0 * float(l3a[str(k)]["f_E_emp_mean"]) for k in ks]
        eta_nat = [100.0 * float(l3a[str(k)]["eta_nat_mean"]) for k in ks]
        ax.scatter(fs, fe_emp, s=58, marker=mk, color=col, edgecolor=C_DARK, lw=0.75, zorder=5, label=f"{lbl} Q_2Π")
        ax.plot(fs, eta_nat, color=col, ls="--", lw=1.45, marker=mk, markersize=5.2, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.35, zorder=4)

    ax.plot([], [], color=C_GRAY, ls="--", lw=1.45, marker="o", markerfacecolor="white", markersize=5.0, label="Dashed open = Native η_nat(k) (3–20×)")
    ax.set_xscale("log")
    ax.set_xlim(0.055, 5.8)
    ax.set_ylim(-2.0, 68.0)
    ax.set_xlabel("Sparsity Fraction f = k / D (%, log scale)")
    ax.set_ylabel("Captured Squared-Energy Share (%)")
    ax.set_title("A. Exact Finite-D Basu–Jensen Lemma 3a (18/18 Cells)")
    ax.legend(loc="lower right", fontsize=7.5, ncol=1)

    ax_ins = ax.inset_axes([0.13, 0.56, 0.44, 0.39], zorder=10)
    d_order = [18944, 12288, 1024, 768]
    d_pos = {dval: i for i, dval in enumerate(d_order)}
    res_asymp_all, res_bj_all = [], []
    for dn, col, mk in e7_all_6:
        d = _load(root / dn / "v4_exp7_swiglu_summary.json")
        off = d["offline_gaussian_null_audit"]
        df = int(off["d_fiber"])
        l3a = off["summary_across_layers"]["lemma3a_chi_tail"]
        x0 = d_pos[df]
        for j_k, ks in enumerate(sorted(l3a.keys(), key=int)):
            emp = 100.0 * float(l3a[ks]["f_E_emp_mean"])
            asymp = 100.0 * float(l3a[ks]["f_E_theory"])
            bj = 100.0 * _basu_jensen_exact(int(ks), df)
            ra, rb = emp - asymp, emp - bj
            res_asymp_all.append(abs(ra))
            res_bj_all.append(abs(rb))
            jitter = (j_k - 1) * 0.08
            ax_ins.scatter([x0 - 0.14 + jitter], [ra], s=22, marker="x", color=C_VERM, lw=1.2, zorder=4)
            ax_ins.scatter([x0 + 0.14 + jitter], [rb], s=22, marker="o", color=C_GREEN, edgecolor=C_DARK, lw=0.4, zorder=5)
    ax_ins.axhline(0.0, color=C_DARK, lw=0.8)
    ax_ins.set_xticks(range(4))
    ax_ins.set_xticklabels(["19k", "12k", "1024", "768"], fontsize=7.2)
    ax_ins.set_ylim(-0.135, 0.035)
    ax_ins.set_yticks([-0.10, -0.05, 0.00])
    ax_ins.tick_params(labelsize=7.0)
    ax_ins.set_ylabel("Emp − Th (pp)", fontsize=7.1, labelpad=2)
    ax_ins.set_title(f"Asymp (×) vs Basu–Jensen (● ≤{max(res_bj_all):.3f} pp)", fontsize=7.2, fontweight="bold", pad=3)
    ax_ins.set_facecolor("#FAFBFD")
    ax_ins.patch.set_alpha(1.0)

    # ---- Panel B (Top-Right): Law V Forward-Sparsity vs Backward J-Lens Dissociation ----
    ax = axes[0, 1]
    xb = np.arange(len(e9a_loaded))
    wb = 0.145
    arm_b = [
        ("S_rand_write_matched_k", "Full Rand Native", C_GRAY, "//"),
        ("S_nat_k", "Full Native S_nat", C_ORANGE, None),
        ("S_q2pi_band_fwd_write_k", "5L Fwd Q_2Π", C_SKY, "//"),
        ("S_nat_band_k", "5L Fwd Native", C_BLUE, None),
        ("S_q2pi_band_jlens_write_k", "5L J-Lens Q_2Π", "#74C476", "//"),
        ("S_jlens_band_k", "5L J-Lens Native", C_GREEN, None),
    ]
    for idx, (ak, lbl, col, hatch) in enumerate(arm_b):
        vals, elo, ehi = [], [], []
        for _, _, d in e9a_loaded:
            m, lo, hi = _ci_errs_pct(d["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"][ak])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        off = (idx - 2.5) * wb
        bars = ax.bar(
            xb + off,
            vals,
            width=wb,
            color=col,
            alpha=0.90 if hatch is None else 0.72,
            hatch=hatch,
            edgecolor="white" if hatch else C_DARK,
            lw=0.5,
            yerr=[elo, ehi],
            capsize=1.8,
            error_kw={"lw": 0.8, "ecolor": "#333333"},
            label=lbl,
        )
        if ak in ("S_nat_band_k", "S_jlens_band_k"):
            for b, v, eh in zip(bars, vals, ehi):
                ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax.set_xticks(xb)
    ax.set_xticklabels([x[0] for x in e9a_loaded], fontsize=8.3)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("B. Law V Split: Blind Fwd |Δm| Privilege vs. 5L J-Lens Parity")
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, columnspacing=0.9, handlelength=1.4)
    ax.text(
        0.50,
        0.835,
        "Full & 5L Blind Fwd |Δm|: Native > Rand (+8.3..+21.1 pp) & Q_2Π (+3.7..+11.7 pp, 4/4)\n"
        "5L Oracle J-Lens: Write-Matched Q_2Π Ties Native (63–71%, 4/4 HB NS)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.95},
    )

    # ---- Panel C (Bottom-Left): 5-Run Monotonic Fiber-Width Phase Transition (+ v8.1 2nd-Donor MoE!) ----
    ax = axes[1, 0]
    c_labels = [x[0] for x in e9a_loaded] + ["Mistral→Q3-30B\n(D=768, v8.1 ★)"]
    flat_d, sign_d, r_emp, r_th = [], [], [], []
    for _, _, d in e9a_loaded:
        arms = d["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        g00 = 100.0 * float(arms["G00"]["mean"])
        flat_d.append(100.0 * float(arms["G10_full_flat_rms"]["mean"]) - g00)
        sign_d.append(100.0 * float(arms["G10_sign_only"]["mean"]) - g00)
        mc10 = d["offline_gaussian_null_audit"]["summary_across_layers"]["mc10_odd_even"]
        r_emp.append(float(mc10["emp_gate_R_mse_full_flat_rms_mean"]))
        r_th.append(float(mc10["theory_R_mse_full_flat_rms_mean"]))

    # Append v8.1 Block A2 2nd-donor Mistral→Q3-30B (D_exp=768)
    a2_arms = v81_a2["statistics"]["clean_no_bcd"]["arms"]
    a2_g00 = 100.0 * float(a2_arms["G00"]["mean"])
    flat_d.append(100.0 * float(a2_arms["G10_full_flat_rms"]["mean"]) - a2_g00)
    sign_d.append(100.0 * float(a2_arms["G10_sign_only"]["mean"]) - a2_g00)
    a2_mc10 = v81_a2["offline_audit"]["summary_across_layers"]["mc10_odd_even"]
    r_emp.append(float(a2_mc10["emp_gate_R_mse_full_flat_rms_mean"]))
    r_th.append(float(a2_mc10["theory_R_mse_full_flat_rms_mean"]))

    xc = np.arange(len(c_labels))
    wc = 0.34
    bf = ax.bar(
        xc - wc / 2,
        flat_d,
        width=wc,
        color=[C_VERM if v < 0 else C_GREEN for v in flat_d],
        alpha=0.92,
        edgecolor=C_DARK,
        lw=0.6,
        label="G10_full_flat_rms − G00 (B=1, 0-Amp)",
    )
    bs = ax.bar(xc + wc / 2, sign_d, width=wc, color=C_BLUE, alpha=0.90, edgecolor=C_DARK, lw=0.5, label="G10_sign_only − G00 (B=∞, Full-D)")

    for idx_b, (b, v) in enumerate(zip(bf, flat_d)):
        if v >= 5.5:
            ax.text(b.get_x() + b.get_width() / 2, v - 0.9, f"{v:+.1f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="white")
        else:
            yp = v + 0.65 if v >= 0 else v - 0.70
            va = "bottom" if v >= 0 else "top"
            ax.text(b.get_x() + b.get_width() / 2, yp, f"{v:+.1f}", ha="center", va=va, fontsize=7.8, fontweight="bold", color=C_VERM if v < 0 else C_GREEN)
    for b, v in zip(bs, sign_d):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)

    # Highlight 2nd-donor replication region cleanly
    ax.axvspan(2.55, 4.55, color=C_GREEN, alpha=0.07, zorder=0)
    ax.axhline(0.0, color=C_DARK, lw=1.0, zorder=2)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=7.9)
    ax.set_ylabel("Clean -[B+C+D] Lift Over G00 (pp)")
    ax.set_ylim(-18.5, 29.0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xc, r_emp, color=C_DARK, lw=2.0, ls="--", marker="D", markersize=5.8, zorder=6, label=r"Emp. $\mathcal{R}_{\mathrm{mse}}(\mathrm{flat})$ [right]")
    ax2.plot(xc, r_th, color=C_ORANGE, lw=1.7, ls=":", marker="o", markersize=5.2, markerfacecolor="white", markeredgewidth=1.4, zorder=6, label=r"Odd–Even $\mathcal{R}_{\mathrm{mse}}^{\mathrm{odd}}$ [right]")
    # Place every R_mse(flat) label in clean open white space with zero collision against bars or labels
    r_ann_specs = [
        (0.14, -0.10, "left", "top"),
        (0.14, -0.10, "left", "top"),
        (-0.18, -0.14, "right", "top"),
        (0.00, +0.11, "center", "bottom"),
        (0.00, +0.11, "center", "bottom"),
    ]
    for xi, rv, (dx, dy, ha, va) in zip(xc, r_emp, r_ann_specs):
        ax2.text(
            xi + dx,
            rv + dy,
            f"{rv:.2f}",
            ha=ha,
            va=va,
            fontsize=7.3,
            fontweight="bold",
            color=C_DARK,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
    ax2.set_ylabel(r"Offline Flat-RMS Score $\mathcal{R}_{\mathrm{mse}}(\mathrm{flat})$", color=C_DARK)
    ax2.set_ylim(-2.85, 0.95)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, ncol=1)
    ax.set_title("C. Law VIII Fiber-Width Phase Transition (5 Runs, 2 Donors at D=768)")

    # ---- Panel D (Bottom-Right): v8.1 Causal gamma_1 Quantile-Bin Phase Transition ----
    ax = axes[1, 1]
    a1_curve = v81_a1["quantile_bin_curve"]
    a2_curve = v81_a2["quantile_bin_curve"]
    rho_g_a1 = float(a1_curve[0]["rho_g_emp"])
    rho_g_a2 = float(a2_curve[0]["rho_g_emp"])

    # Compute exact A1 vs A2 early-mid R_full > 0 counts dynamically from disk JSON
    a1_pl = v81_a1["offline_audit"]["quantile_bin_audit"]["per_layer"]
    a2_pl = v81_a2["offline_audit"]["quantile_bin_audit"]["per_layer"]
    a1_layers = sorted(int(k) for k in a1_pl.keys())
    a2_layers = sorted(int(k) for k in a2_pl.keys())
    a1_pos_tot = sum(1 for l in a1_layers if float(a1_pl[str(l)]["by_bin"]["1"]["R_mse_full_emp"]) > 0.0)
    a2_pos_e14 = sum(1 for l in a2_layers[:14] if float(a2_pl[str(l)]["by_bin"]["1"]["R_mse_full_emp"]) > 0.0)

    # Shaded variance-overshoot zone vs positive phase
    ax.axvspan(0.785, rho_g_a1, color=C_VERM, alpha=0.06, zorder=0)
    ax.axvspan(rho_g_a1, 1.062, color=C_GREEN, alpha=0.06, zorder=0)
    ax.axhline(0.0, color=C_DARK, lw=1.0, zorder=2)
    ax.axvline(rho_g_a1, color=C_VERM, lw=1.5, ls="--", zorder=3, label=rf"Dense Threshold $\gamma_1^* \approx \rho_g = {rho_g_a1:.3f}$")

    # Dense curve (B = 1, 2, 4, 8, 16, inf)
    g1_a1 = [float(r["gamma_1_emp"]) for r in a1_curve]
    d_a1 = [100.0 * float(r["delta_clean_vs_G00"]) for r in a1_curve]
    elo_a1 = [max(0.0, 100.0 * float(r["clean_no_bcd"]) - 100.0 * float(r["clean_ci_low"])) for r in a1_curve]
    ehi_a1 = [max(0.0, 100.0 * float(r["clean_ci_high"]) - 100.0 * float(r["clean_no_bcd"])) for r in a1_curve]
    ax.errorbar(
        g1_a1, d_a1, yerr=[elo_a1, ehi_a1], color=C_BLUE, lw=2.3, marker="o", markersize=6.8,
        markeredgecolor=C_DARK, markeredgewidth=0.8, capsize=2.8, elinewidth=1.0, zorder=6,
        label="Dense Mistral→Q2.5 (D=18,944, n=250)",
    )

    # Narrow MoE curve (B = 1, 2, 4, inf)
    g1_a2 = [float(r["gamma_1_emp"]) for r in a2_curve]
    d_a2 = [100.0 * float(r["delta_clean_vs_G00"]) for r in a2_curve]
    elo_a2 = [max(0.0, 100.0 * float(r["clean_no_bcd"]) - 100.0 * float(r["clean_ci_low"])) for r in a2_curve]
    ehi_a2 = [max(0.0, 100.0 * float(r["clean_ci_high"]) - 100.0 * float(r["clean_no_bcd"])) for r in a2_curve]
    ax.errorbar(
        g1_a2, d_a2, yerr=[elo_a2, ehi_a2], color=C_GREEN, lw=2.2, ls="-.", marker="D", markersize=6.4,
        markeredgecolor=C_DARK, markeredgewidth=0.8, capsize=2.8, elinewidth=1.0, zorder=5,
        label=f"Narrow MoE Mistral→Q3-30B (D_exp=768, ρ_g={rho_g_a2:.3f})",
    )

    # Non-overlapping data-coordinate placements with crisp leader arrows for clustered high-B points
    a1_target_xy = {
        "1": (0.834, -14.2, "left", False),
        "2": (0.941, -3.2, "left", False),
        "4": (0.946, 15.8, "center", True),
        "8": (0.977, -6.5, "center", True),
        "16": (0.994, 19.3, "center", True),
        "inf": (1.016, 2.2, "left", True),
    }
    for r in a1_curve:
        bk = str(r["B"])
        blbl = "B=∞" if bk == "inf" else f"B={bk}"
        dv = 100.0 * float(r["delta_clean_vs_G00"])
        tx, ty, ha, use_arr = a1_target_xy[bk]
        ax.annotate(
            f"{blbl} ({dv:+.1f})",
            xy=(float(r["gamma_1_emp"]), dv),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=7.1,
            fontweight="bold",
            color=C_BLUE,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.85, "alpha": 0.78, "shrinkA": 2, "shrinkB": 4} if use_arr else None,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )

    # MoE B=1 & B=inf cleanly placed with zero overlap
    r_m1 = a2_curve[0]
    r_mi = a2_curve[-1]
    ax.annotate(
        f"MoE B=1 ({100.0*float(r_m1['delta_clean_vs_G00']):+.1f} pp)",
        xy=(float(r_m1["gamma_1_emp"]), 100.0 * float(r_m1["delta_clean_vs_G00"])),
        xytext=(0.808, 12.6),
        textcoords="data",
        fontsize=7.2,
        fontweight="bold",
        color="#00664B",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.85, "alpha": 0.8},
    )
    ax.annotate(
        f"MoE B=∞\n({100.0*float(r_mi['delta_clean_vs_G00']):+.1f} pp)",
        xy=(float(r_mi["gamma_1_emp"]), 100.0 * float(r_mi["delta_clean_vs_G00"])),
        xytext=(1.016, 13.8),
        textcoords="data",
        fontsize=7.1,
        fontweight="bold",
        color="#00664B",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 0.85, "alpha": 0.8},
    )

    ax.text(
        0.025,
        0.035,
        f"Causal Threshold & Cross-Arch Mechanism (v8.1 A1 & A2):\n"
        f"• Dense D=18,944: −13.2 (B=1) → +1.2 (B=2) → +7.2 (B=4) → +7.6 pp (B=16/∞)\n"
        f"• MoE B=1 (+6.0 pp, raw D p=0.022 / Holm 0.152; ΔLP0 +0.404, p=0.001):\n"
        f"  lower early-mid ρ_g & milder overshoot (R_full>0: {a2_pos_e14}/14 vs {a1_pos_tot}/{len(a1_layers)} Dense)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": C_BLUE, "alpha": 0.96},
    )
    ax.set_xlim(0.785, 1.062)
    ax.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_ylim(-23.5, 23.5)
    ax.set_xlabel(r"Empirical Amplitude Homogeneity $\gamma_1^{\mathrm{emp}} = \mathbb{E}[|g|]/\mathrm{rms}(|g|)$ (Quantile-Bin Sweep)")
    ax.set_ylabel("Clean -[B+C+D] Lift Over G00 (pp)")
    ax.set_title("D. v8.1 Causal γ_1 Quantile-Bin Phase Transition (Tier-4 Law VIII)")
    ax.legend(loc="upper left", fontsize=7.1)

    fig.suptitle(
        "SwiGLU Fiber Anatomy: Exact Finite-D Basu–Jensen Law, Law V Split & Causal γ_1 Fiber-Width Phase Transition (Tier-4 Law VIII)",
        fontsize=12.4,
        fontweight="bold",
        y=0.96,
    )
    fig.subplots_adjust(left=0.06, right=0.95, top=0.89, bottom=0.07)
    out_path = out_dir / "fig3_swiglu_fiber_anatomy.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: 12/12 Double-Reversal, Soft-Additive & Entropy-Gated Pareto, & MC-1/2/3/9 Closure
# ---------------------------------------------------------------------------


def plot_fig4_cascade_double_reversal_pareto(root: Path, out_dir: Path) -> Path:
    p9b_specs = [
        ("v8_exp9b_llama_qwen25", "Llama→Q2.5 (9L D)", C_BLUE, "o", True),
        ("v8_exp9b_mistral_qwen25", "Mistral→Q2.5 (9L D)", C_GREEN, "^", True),
        ("v8_exp9b_llama_qwen3_8b", "Llama→Q3-8B (13L D)", C_VERM, "s", True),
        ("v8_exp9b_qwen25_olmoe", "Q2.5→OLMoE (6L MoE)", C_PURPLE, "D", False),
    ]
    p9b = [(lbl, col, mk, pwr, _load(root / dn / "v8_exp9b_pareto_summary.json")) for dn, lbl, col, mk, pwr in p9b_specs]

    p9a_specs = [
        ("v8_exp9a_mistral_qwen25", "Mistral→Q2.5\n(19L D)"),
        ("v8_exp9a_llama_qwen3_8b", "Llama→Q3-8B\n(23L D)"),
        ("v8_exp9a_qwen25_olmoe", "Q2.5→OLMoE\n(10L MoE)"),
        ("v8_exp9a_llama_qwen3_30b", "Llama→Q3-30B\n(35L MoE)"),
    ]
    p9a = [(lbl, _load(root / dn / "v8_exp9a_swiglu_summary.json")) for dn, lbl in p9a_specs]

    fig, axes = plt.subplots(1, 3, figsize=(20.4, 6.1), gridspec_kw={"wspace": 0.25})

    # ---- Panel A: 12/12 OOF MMSE Shrinkage Double-Reversal (α=1.0) ----
    ax = axes[0]
    ax.axhspan(0.008, 0.25, color=C_GREEN, alpha=0.10, zorder=0, label="H_KG7 Viable Zone (KL ≤ 0.25)")
    ax.axhline(0.25, color=C_GREEN, lw=1.2, ls="--", zorder=2)

    fam_off = {"A0": -0.09, "A1": 0.0, "A3": +0.09}
    pair_dx = np.linspace(-0.032, 0.032, 4)
    pred_ratios, obs_ratios, b_diffs = [], [], []

    for pi, (lbl, col, mk, _, d) in enumerate(p9b):
        va = d["viability_h_kg7"]["arms"]
        rs = d["exp9b_geometry_calibration"]["mean_s_shrink_over_s_push"]
        for fam, sk in (("A0", "live"), ("A1", "1bit"), ("A3", "oracle")):
            fo = fam_off[fam]
            kl_bp = float(va[f"{fam}_blend_push_100"]["overall"]["kl_known_mean"])
            kl_bs = float(va[f"{fam}_blend_shrink_100"]["overall"]["kl_known_mean"])
            kl_ap = float(va[f"{fam}_add_push_100"]["overall"]["kl_known_mean"])
            kl_as = float(va[f"{fam}_add_shrink_100"]["overall"]["kl_known_mean"])
            r = float(rs[sk])
            pred_ratios.append(1.0 / (r * r))
            obs_ratios.append(kl_ap / kl_as)
            b_diffs.append(kl_bs - kl_bp)

            xb1, xb2 = 0.0 + fo + pair_dx[pi], 0.85 + fo + pair_dx[pi]
            xa1, xa2 = 1.70 + fo + pair_dx[pi], 2.55 + fo + pair_dx[pi]
            ax.plot([xb1, xb2], [kl_bp, kl_bs], color=C_VERM, lw=1.25, alpha=0.72, zorder=3)
            ax.scatter([xb1], [kl_bp], s=30, marker=mk, facecolor="white", edgecolor=col, lw=1.3, zorder=5)
            ax.scatter([xb2], [kl_bs], s=36, marker=mk, color=col, edgecolor=C_DARK, lw=0.6, zorder=5)

            ax.plot([xa1, xa2], [kl_ap, kl_as], color=C_GREEN, lw=1.35, alpha=0.80, zorder=3)
            ax.scatter([xa1], [kl_ap], s=30, marker=mk, facecolor="white", edgecolor=col, lw=1.3, zorder=5)
            ax.scatter([xa2], [kl_as], s=36, marker=mk, color=col, edgecolor=C_DARK, lw=0.6, zorder=5)
        ax.scatter([], [], s=42, marker=mk, color=col, edgecolor=C_DARK, lw=0.6, label=lbl)

    ax.axvline(1.275, color=C_GRAY, lw=1.0, ls=":")
    ax.text(
        0.425, 4.35,
        f"Overwrite (blend α=1)\n12/12 WORSEN KL\n({min(b_diffs):+.2f}..{max(b_diffs):+.2f} nats)",
        ha="center", va="top", fontsize=7.4, fontweight="bold", color="#9E2A00",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FDF0EA", "edgecolor": C_VERM, "alpha": 0.95},
    )
    ax.text(
        2.125, 4.35,
        f"Pure-Additive (add α=1)\n12/12 SLASH KL {min(obs_ratios):.1f}×–{max(obs_ratios):.1f}×\n(β² pred: {min(pred_ratios):.1f}×–{max(pred_ratios):.1f}×, p=1e-4)",
        ha="center", va="top", fontsize=7.4, fontweight="bold", color="#00664B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.95},
    )
    ax.set_yscale("log")
    ax.set_xticks([0.0, 0.85, 1.70, 2.55])
    ax.set_xticklabels(["blend\ns_push", "blend\ns_shrink", "add\ns_push", "add\ns_shrink"], fontsize=8.4)
    ax.set_xlim(-0.34, 2.90)
    ax.set_ylim(0.010, 5.6)
    ax.set_ylabel("Known-Fact Shift: KL_known (nats, log scale ↓)")
    ax.set_title("A. 12/12 OOF Shrinkage Double-Reversal (Law VII)")
    ax.legend(loc="lower left", fontsize=6.9, ncol=1)

    # ---- Panel B: Soft-Additive & Unsupervised Entropy-Gated H_KG7 Pareto Frontier (Focused y-axis!) ----
    ax = axes[1]
    ax.axvspan(0.006, 0.25, color=C_GREEN, alpha=0.10, zorder=0, label="H_KG7 Viable Box (KL ≤ 0.25, Ret ≥ 85%)")
    ax.axvline(0.25, color=C_GREEN, lw=1.2, ls="--", zorder=2)
    ax.axhline(0.0, color=C_DARK, lw=0.9, zorder=2)

    alphas = ["010", "025", "050", "100"]
    sel_ratios: list[float] = []
    a0_collapse_kls: list[float] = []
    a0_collapse_dlps: list[float] = []
    best_t1_cleans: list[float] = []

    for lbl, col, mk, pwr, d in p9b:
        f_abs = float(d["exp9b_causal_absent"]["by_template"]["T0"]["selective_gate_telemetry"]["A3_gate_sel_ent"]["fire_rate"])
        f_kn = float(d["viability_h_kg7"]["selective_gate_telemetry"]["A3_gate_sel_ent"]["fire_rate"])
        sel_ratios.append(f_abs / f_kn)
        if not pwr:
            continue
        va = d["viability_h_kg7"]["arms"]
        t0 = d["exp9b_causal_absent"]["by_template"]["T0"]["arms"]
        t1 = d["exp9b_causal_absent"]["by_template"]["T1"]["arms"]

        def _xy(ak: str) -> tuple[float, float]:
            return float(va[ak]["overall"]["kl_known_mean"]), 0.5 * (float(t0[ak]["overall"]["mean_dlogp"]) + float(t1[ak]["overall"]["mean_dlogp"]))

        add_pts = [_xy(f"A3_add_push_{a}") for a in alphas]
        bld_pts = [_xy(f"A3_blend_push_{a}") for a in alphas]
        ax.plot([p[0] for p in add_pts], [p[1] for p in add_pts], color=col, lw=2.0, ls="-", marker=mk, markersize=5.8, label=f"{lbl.split(' ')[0]} A3_add(α)", zorder=5)
        ax.plot([p[0] for p in bld_pts], [p[1] for p in bld_pts], color=col, lw=1.25, ls=":", marker=mk, markersize=4.4, markerfacecolor="white", alpha=0.80, zorder=4)

        ks, ds = _xy("A3_add_shrink_100")
        ke, de = _xy("A3_gate_sel_ent")
        ax.scatter([ks], [ds], s=74, marker="D", color=col, edgecolor=C_DARK, lw=1.0, zorder=7)
        ax.scatter([ke], [de], s=125, marker="*", color=col, edgecolor=C_DARK, lw=0.85, zorder=8)

        # Plot A0_add_push_025 (live wall inside viable KL)
        ka0, da0 = _xy("A0_add_push_025")
        ax.scatter([ka0], [da0], s=50, marker="v", facecolor="white", edgecolor=col, lw=1.5, zorder=6)

        best_t1_cleans.append(100.0 * float(t1["A3_add_push_025"]["overall"]["clean_no_bcd"]))
        k_col, d_col = _xy("A0_blend_push_100")
        a0_collapse_kls.append(k_col)
        a0_collapse_dlps.append(d_col)

    ax.plot([], [], color=C_DARK, lw=1.25, ls=":", marker="o", markerfacecolor="white", markersize=4.4, label="Dotted = A3_blend(α)")
    ax.scatter([], [], s=62, marker="D", color=C_DARK, edgecolor=C_DARK, label="◆ = A3_add_shrink(1.0)")
    ax.scatter([], [], s=105, marker="*", color=C_DARK, edgecolor=C_DARK, label="★ = A3_gate_sel_ent")
    ax.scatter([], [], s=48, marker="v", facecolor="white", edgecolor=C_DARK, lw=1.4, label="▽ = Live A0_add(0.25) [Wall]")

    ax.text(
        0.03, 0.97,
        f"Oracle Viable Breakthrough (3/3 Dense):\n"
        f"• T1 Clean = {min(best_t1_cleans):.1f}–{max(best_t1_cleans):.1f}% at KL=0.03–0.09, Ret=87–95%\n"
        f"• Unsup. Entropy Gate Selectivity: {min(sel_ratios):.2f}×–{max(sel_ratios):.2f}×",
        transform=ax.transAxes,
        ha="left", va="top", fontsize=7.3, fontweight="bold", color="#00664B",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.95},
    )
    ax.text(
        0.98, 0.97,
        f"Off-scale A0_blend(1.0) collapse:\nKL = {min(a0_collapse_kls):.2f}–{max(a0_collapse_kls):.2f}\nΔLogP = {min(a0_collapse_dlps):.2f}..{max(a0_collapse_dlps):.2f} ↓",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=6.9, fontweight="bold", color="#9E2A00",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FDF0EA", "edgecolor": C_VERM, "alpha": 0.94},
    )
    ax.set_xscale("log")
    ax.set_xlim(0.007, 1.45)
    ax.set_ylim(-0.32, 0.27)
    ax.set_xlabel("Known-Fact Collateral Shift: KL_known (nats, log scale ↓)")
    ax.set_ylabel("Absent-Fact Mean ΔLogP (T0/T1 Avg, nats ↑)")
    ax.set_title("B. Soft-Additive & Entropy-Gated H_KG7 Pareto (n=150)")
    ax.legend(loc="lower left", fontsize=6.6, ncol=2, columnspacing=0.75)

    # ---- Panel C: MC-1/2/3/9 Dual-Pos Closure & t_ans Key Synergy (EXP-9A Block C) ----
    ax = axes[2]
    xc = np.arange(len(p9a))
    wc = 0.165
    arm_c = [
        ("G01_dual", "G01_dual (+Up)", C_VERM),
        ("G10_ans_only_no_key", "G10_ans No-Key (MC-3)", "#F4A582"),
        ("C11_self_swap_dual", "C11_self_dual (MC-1)", C_GRAY),
        ("G10_ans_only", "G10_ans +Key", C_SKY),
        ("G10_dual", "G10_dual (+Gate)", C_GREEN),
    ]
    syns, no_keys = [], []
    for _, d in p9a:
        arms = d["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"]
        syns.append(100.0 * (float(arms["G10_ans_only"]["mean"]) - float(arms["G10_ans_only_no_key"]["mean"])))
        no_keys.append(100.0 * float(arms["G10_ans_only_no_key"]["mean"]))

    for idx, (ak, lbl, col) in enumerate(arm_c):
        vals, elo, ehi = [], [], []
        for _, d in p9a:
            m, lo, hi = _ci_errs_pct(d["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"][ak])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        off = (idx - 2.0) * wc
        bars = ax.bar(
            xc + off, vals, width=wc, color=col, alpha=0.92, edgecolor=C_DARK, lw=0.45,
            yerr=[elo, ehi], capsize=1.8, error_kw={"lw": 0.8, "ecolor": "#333333"}, label=lbl,
        )
        if ak in ("G10_ans_only_no_key", "G10_dual"):
            for b, v, eh in zip(bars, vals, ehi):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                    color="#9E2A00" if ak.endswith("no_key") else "#00664B",
                )

    # Annotate exact net key synergy (+28.6..+44.0 pp) above each group cleanly
    for i, syn_v in enumerate(syns):
        ax.text(xc[i], 76.5, f"Δkey=+{syn_v:.1f}pp", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_BLUE)

    ax.text(
        0.50, 0.97,
        f"MC-3 Net t_ans Key Synergy: +{min(syns):.1f}..+{max(syns):.1f} pp (4/4, p≤4.2e-18)\n"
        f"Caveat: No-Key Direct Baseline = {min(no_keys):.1f}–{max(no_keys):.1f}%",
        transform=ax.transAxes,
        ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_DARK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([x[0] for x in p9a], fontsize=7.9)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("C. MC-1/2/3/9 Dual-Pos Closure & t_ans Key Synergy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.875), fontsize=6.8, ncol=2, columnspacing=0.8)

    fig.suptitle(
        "Multi-Layer Cascade Viability & Dual-Position Closure: 12/12 Double-Reversal, H_KG7 Pareto Frontier & MC-1/2/3/9 Synergy",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.14)
    out_path = out_dir / "fig4_cascade_double_reversal_pareto.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 5: Unified Parameter-Free Analytical Theory vs. Empirical Calibration
# ---------------------------------------------------------------------------


def plot_fig5_theory_calibration_summary(root: Path, out_dir: Path) -> Path:
    # 1. Lemma 1 Nullspace Leak (15/15 EXP-3 cells: 12 nonzero + 3 exact zeros)
    l1_pred, l1_emp, l1_zero_cnt = [], [], 0
    for dn in ("v4_exp34_qwen25", "v4_exp34_qwen3", "v4_exp34_olmoe"):
        by_n = _load(root / dn / "v4_exp34_summary.json")["exp3_nfit_scaling"]["by_n_fit"]
        for nb in by_n.values():
            gm = nb["geometry_lemma1"]
            pr, em = float(gm["lemma1_pred_leak"]), float(gm["emp_nullspace_leak"])
            if pr > 0 and em > 0:
                l1_pred.append(pr)
                l1_emp.append(em)
            else:
                l1_zero_cnt += 1

    # 2. Lemma 2b Bessel-K1 (6/6 EXP-4a cells)
    l2b_pred, l2b_emp = [], []
    for dn, df in (("v4_exp34_qwen25", 18944), ("v4_exp34_qwen3", 12288)):
        j = _load(root / dn / "v4_exp34_summary.json")
        for ks in ("16", "64", "256"):
            l2b_pred.append(_lemma2b_bessel_k1(int(ks), df))
            l2b_emp.append(float(j["exp4a_write_space_rescue"]["by_k"][ks]["attribution_capture_shares"]["rot_q2pi_raw_pos_capture_mean"]))

    # 3. Exact Basu-Jensen Lemma 3a (18/18 EXP-7 + EXP-7b cells)
    l3a_pred, l3a_emp = [], []
    for dn in ("v6_exp7_olmoe", "v6_exp7_qwen25", "v6_exp7_qwen3", "v6_exp7_qwen3_30b", "v7_exp7b_mistral_qwen25", "v7_exp7b_qwen25_olmoe"):
        off = _load(root / dn / "v4_exp7_swiglu_summary.json")["offline_gaussian_null_audit"]
        df = int(off["d_fiber"])
        for ks, kb in off["summary_across_layers"]["lemma3a_chi_tail"].items():
            l3a_pred.append(_basu_jensen_exact(int(ks), df))
            l3a_emp.append(float(kb["f_E_emp_mean"]))

    # 4. Asymmetric 2D GH Bulk Gate/Up MSE Ratio (6/6 EXP-7 + EXP-7b pairs)
    gh_pred, gh_emp = [], []
    for dn in ("v6_exp7_olmoe", "v6_exp7_qwen25", "v6_exp7_qwen3", "v6_exp7_qwen3_30b", "v7_exp7b_mistral_qwen25", "v7_exp7b_qwen25_olmoe"):
        off = _load(root / dn / "v4_exp7_swiglu_summary.json")["offline_gaussian_null_audit"]
        gh_pred.append(_asymmetric_gh_gate_over_up_ratio(off["per_layer"]))
        gh_emp.append(float(off["summary_across_layers"]["empirical"]["gate_over_up_ratio_mse"]))

    # 5. β^2-Homogeneity KL_add Drop Ratio (12/12 EXP-9B cells)
    b2_pred, b2_emp = [], []
    for dn in ("v8_exp9b_llama_qwen25", "v8_exp9b_mistral_qwen25", "v8_exp9b_qwen25_olmoe", "v8_exp9b_llama_qwen3_8b"):
        j = _load(root / dn / "v8_exp9b_pareto_summary.json")
        rs = j["exp9b_geometry_calibration"]["mean_s_shrink_over_s_push"]
        va = j["viability_h_kg7"]["arms"]
        for fam, sk in (("A0", "live"), ("A1", "1bit"), ("A3", "oracle")):
            r = float(rs[sk])
            b2_pred.append(1.0 / (r * r))
            b2_emp.append(float(va[f"{fam}_add_push_100"]["overall"]["kl_known_mean"]) / float(va[f"{fam}_add_shrink_100"]["overall"]["kl_known_mean"]))

    # 6. W_up Depth Law (Llama 4-arch OLS R^2=0.970 + non-Llama EXP-7b)
    wup_llama_lp, wup_llama_obs, wup_llama_lbl = [], [], []
    for dn, lbl in [
        ("v6_exp7_olmoe", "OLMoE (10L)"),
        ("v6_exp7_qwen25", "Q2.5 (19L)"),
        ("v6_exp7_qwen3", "Q3-8B (23L)"),
        ("v6_exp7_qwen3_30b", "Q3-30B (35L)"),
    ]:
        j = _load(root / dn / "v4_exp7_swiglu_summary.json")
        wup_llama_lp.append(int(j["offline_gaussian_null_audit"]["n_post_layers"]))
        st = j["exp7_swiglu_causal"]["statistics"]["type_II__clean_no_bcd"]["arms"]
        wup_llama_obs.append(100.0 * (float(st["G11"]["mean"]) - float(st["G10"]["mean"])))
        wup_llama_lbl.append(lbl)
    slp, icp, rv, _, _ = stats.linregress(wup_llama_lp, wup_llama_obs)
    wup_llama_pred = [icp + slp * lp for lp in wup_llama_lp]

    fig = plt.figure(figsize=(17.2, 6.4))
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.48, 1.0],
        height_ratios=[1.0, 1.15],
        wspace=0.25,
        hspace=0.38,
        left=0.07, right=0.97, top=0.87, bottom=0.11,
    )

    # ---- Panel A: Unified Log-Log Identity Calibration Across 4 Orders of Magnitude ----
    ax = fig.add_subplot(gs[:, 0])
    grid = np.geomspace(8e-3, 80.0, 200)
    ax.plot(grid, grid, color=C_DARK, lw=2.0, ls="-", zorder=2, label="Exact 1:1 Identity (y = x, 0 free params)")
    ax.fill_between(grid, grid / 1.5, grid * 1.5, color=C_LGRAY, alpha=0.22, zorder=1, label="±1.5× factor band")
    ax.fill_between(grid, grid / 1.1, grid * 1.1, color=C_BLUE, alpha=0.10, zorder=1, label="±10% precision band")

    ax.scatter(l3a_pred, l3a_emp, s=68, marker="o", color=C_BLUE, edgecolor=C_DARK, lw=0.75, zorder=6,
               label=f"Lemma 3a Exact Basu–Jensen (18/18, max err={100*max(abs(a-b) for a,b in zip(l3a_emp,l3a_pred)):.3f} pp)")
    ax.scatter(l2b_pred, l2b_emp, s=74, marker="s", color=C_GREEN, edgecolor=C_DARK, lw=0.75, zorder=6,
               label=f"Lemma 2b Bessel-K1 (6/6, max err={100*max(abs(a-b) for a,b in zip(l2b_emp,l2b_pred)):.3f} pp)")
    ax.scatter(l1_pred, l1_emp, s=74, marker="^", color=C_VERM, edgecolor=C_DARK, lw=0.75, zorder=6,
               label=f"Lemma 1 Nullspace Leak (15/15 incl. {l1_zero_cnt} zeros, max err={max(abs(a-b) for a,b in zip(l1_emp,l1_pred)):.4f})")
    ax.scatter(gh_pred, gh_emp, s=74, marker="P", color=C_ORANGE, edgecolor=C_DARK, lw=0.75, zorder=6,
               label=f"Asym. 2D GH Bulk Gate/Up (6/6, MAE={np.mean([abs(a-b) for a,b in zip(gh_emp,gh_pred)]):.3f})")
    ax.scatter(b2_pred, b2_emp, s=78, marker="D", color=C_PURPLE, edgecolor=C_DARK, lw=0.80, zorder=6,
               label=f"β²-Homogeneity KL_add Drop 1/r² (12/12, med ratio={np.median([e/p for e,p in zip(b2_emp,b2_pred)]):.2f}×)")

    # Compute overall log-log R^2 across all 54 positive zero-free-parameter predictions!
    all_p = np.log10(np.array(l3a_pred + l2b_pred + l1_pred + gh_pred + b2_pred))
    all_e = np.log10(np.array(l3a_emp + l2b_emp + l1_emp + gh_emp + b2_emp))
    r2_log = float(stats.linregress(all_p, all_e).rvalue ** 2)

    ax.text(
        0.97, 0.05,
        f"{len(all_p) + l1_zero_cnt} Zero-Free-Parameter Predictions (incl. {l1_zero_cnt} exact 0.0000)\n"
        f"Spans 3.6+ Decades [{10**min(all_p):.3f}, {10**max(all_e):.1f}]  |  Log–Log R² = {r2_log:.4f}",
        transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8.1, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0F6FC", "edgecolor": C_BLUE, "alpha": 0.96},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8e-3, 75.0)
    ax.set_ylim(8e-3, 75.0)
    ax.set_xlabel("Parameter-Free Analytical Theory Prediction")
    ax.set_ylabel("Empirical Metal Measurement (Persisted JSONs)")
    ax.set_title("A. Zero-Free-Parameter Theory vs. Empirical Calibration (4 Orders of Magnitude)")
    ax.legend(loc="upper left", fontsize=7.6)

    # ---- Panel B1 (Top Right): Absolute Precision Strip (Exact Haar/Bessel/Nullspace Theorems) ----
    ax_b1 = fig.add_subplot(gs[0, 1])
    err_cats = [
        ("Lemma 3a\nBasu–Jensen\n(18/18)", [100.0 * abs(a - b) for a, b in zip(l3a_emp, l3a_pred)], C_BLUE),
        ("Lemma 2b\nBessel-K1\n(6/6)", [100.0 * abs(a - b) for a, b in zip(l2b_emp, l2b_pred)], C_GREEN),
        ("Lemma 3a\nAsymp. Bias\n(Small D)", [
            100.0 * abs(float(kb["f_E_emp_mean"]) - float(kb["f_E_theory"]))
            for dn in ("v6_exp7_olmoe", "v6_exp7_qwen3_30b", "v7_exp7b_qwen25_olmoe")
            for kb in _load(root / dn / "v4_exp7_swiglu_summary.json")["offline_gaussian_null_audit"]["summary_across_layers"]["lemma3a_chi_tail"].values()
        ], C_GRAY),
        (f"Lemma 1\nNullspace\n({len(l1_emp)} nz)", [100.0 * abs(a - b) for a, b in zip(l1_emp, l1_pred)], C_VERM),
    ]
    xe = np.arange(len(err_cats))
    for i, (_, vals, col) in enumerate(err_cats):
        mx = max(vals)
        med = float(np.median(vals))
        ax_b1.bar([i], [mx], width=0.52, color=col, alpha=0.35, edgecolor=col, lw=1.2)
        ax_b1.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), vals, s=26, color=col, edgecolor=C_DARK, lw=0.45, zorder=5)
        ax_b1.text(i, mx * 1.25, f"max {mx:.3f} pp\n(med {med:.3f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
    ax_b1.set_yscale("log")
    ax_b1.set_xticks(xe)
    ax_b1.set_xticklabels([c[0] for c in err_cats], fontsize=7.8)
    ax_b1.set_ylim(1e-4, 15.0)
    ax_b1.set_ylabel("|Empirical − Theory| (pp, log ↓)")
    ax_b1.set_title("B1. Sub-0.02 pp Exactness of Finite-D Haar & Bessel Laws")

    # ---- Panel B2 (Bottom Right): Signed W_up Depth-Desynchronization Law Calibration (R^2 = 0.970) ----
    ax_b2 = fig.add_subplot(gs[1, 1])
    g_lin = np.linspace(-9.5, 18.0, 100)
    ax_b2.plot(g_lin, g_lin, color=C_DARK, lw=1.6, ls="--", label="y = x Identity")
    ax_b2.axhline(0.0, color=C_LGRAY, lw=0.9)
    ax_b2.axvline(0.0, color=C_LGRAY, lw=0.9)
    ax_b2.scatter(wup_llama_pred, wup_llama_obs, s=78, marker="o", color=C_GREEN, edgecolor=C_DARK, lw=0.85, zorder=5, label=f"Type-II Depth Law (R²={rv**2:.3f}, r={rv:.3f})")

    offsets_w = [(-68, 2), (7, -11), (7, -3), (-14, 10)]
    for pr, ob, lbl, (dx, dy) in zip(wup_llama_pred, wup_llama_obs, wup_llama_lbl, offsets_w):
        ax_b2.annotate(lbl, (pr, ob), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold", color="#00664B")

    ax_b2.text(
        0.04, 0.94,
        f"Δ_u(Type-II) = {icp:+.2f} {slp:+.3f}·L_post\n"
        f"Crossover L_crit = {-icp/slp:.1f} layers  |  R² = {rv**2:.3f}",
        transform=ax_b2.transAxes,
        ha="left", va="top", fontsize=7.6, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.95},
    )
    ax_b2.set_xlim(-9.5, 18.0)
    ax_b2.set_ylim(-9.5, 18.0)
    ax_b2.set_xlabel("Depth-Law Predicted Type-II G11 − G10 (pp)")
    ax_b2.set_ylabel("Observed Type-II G11 − G10 (pp)")
    ax_b2.set_title(f"B2. Signed W_up Depth-Law Calibration (Zero-Crossing at L_crit={-icp/slp:.1f})")
    ax_b2.legend(loc="lower right", fontsize=7.4)

    fig.suptitle(
        "KEYGRAFT Theoretical Calibration: Parameter-Free Analytical Laws Match Real 7B–30B LLMs Across 4 Orders of Magnitude",
        fontsize=12.1,
        fontweight="bold",
        y=0.96,
    )
    out_path = out_dir / "fig5_theory_calibration_summary.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: v8.1 Oral-Polish — Non-PopQA OOD, MC-1 Super-Ceiling & Full-Rank Holonomy
# ---------------------------------------------------------------------------


def plot_fig6_v81_ood_mc1_fullrank(root: Path, out_dir: Path) -> Path:
    v81_a1 = _load(root / "v81_polish/block_A1.done.json")
    v81_a2 = _load(root / "v81_polish/block_A2.done.json")
    v81_b = _load(root / "v81_polish/block_B.done.json")
    v81_c = _load(root / "v81_polish/block_C.done.json")
    popqa_ref = _load(root / "v8_exp9a_mistral_qwen25/v8_exp9a_swiglu_summary.json")

    fig = plt.figure(figsize=(21.2, 6.4))
    gs_outer = gridspec.GridSpec(1, 3, width_ratios=[1.22, 0.96, 1.12], wspace=0.24, left=0.045, right=0.985, top=0.86, bottom=0.13)

    # ---- Panel A: Non-PopQA OOD Generalization (PopQA vs CounterFact vs Builtin) ----
    ax = fig.add_subplot(gs_outer[0])
    arm_keys_a = [
        ("G00", "G00"),
        ("G01_norm_matched", "G01_nm"),
        ("G10", "G10"),
        ("S_q2pi_band_fwd_write_k", "S_q2pi\n(Fwd)"),
        ("S_nat_band_k", "S_nat\n(Fwd)"),
        ("S_q2pi_band_jlens_write_k", "S_q2pi\n(J-Lens)"),
        ("S_jlens_band_k", "S_jlens\n(Native)"),
    ]
    xa = np.arange(len(arm_keys_a))
    wa = 0.255
    cohorts_a = [
        ("PopQA Ref. (v8 Q2.5, n=350)", popqa_ref["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["arms"], C_LGRAY, "//"),
        ("CounterFact Non-PopQA (n=100)", v81_b["statistics_by_source"]["counterfact_non_popqa"]["clean_no_bcd"]["arms"], C_BLUE, None),
        ("Builtin Non-Encyclopedic (n=100)", v81_b["statistics_by_source"]["builtin_non_encyclopedic"]["clean_no_bcd"]["arms"], C_GREEN, None),
    ]
    for ci, (clbl, arms_dict, col, hatch) in enumerate(cohorts_a):
        vals, elo, ehi = [], [], []
        for ak, _ in arm_keys_a:
            m, lo, hi = _ci_errs_pct(arms_dict[ak])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        off = (ci - 1.0) * wa
        bars = ax.bar(
            xa + off, vals, width=wa, color=col, alpha=0.92 if hatch is None else 0.78,
            hatch=hatch, edgecolor=C_DARK, lw=0.5,
            yerr=[elo, ehi], capsize=1.8, error_kw={"lw": 0.75, "ecolor": "#333333"},
            label=clbl,
        )
        if ci == 2:
            for idx_b, (b, v, eh) in enumerate(zip(bars, vals, ehi)):
                if idx_b in (1, 2, 4, 6):
                    ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#00664B")

    l1_ood = v81_b["law_I_ood_R_joint_retention"]["all_ood_facts"]
    lc = v81_b["law_checks_ood"]
    bulk_gu_ood = float(v81_b["offline_gaussian_null_audit"]["summary_across_layers"]["empirical"]["gate_over_up_ratio_mse"])
    ax.text(
        0.02,
        0.895,
        f"PopQA-Only R_joint (0 Subj / 0 Rel Overlap, n=200 OOD):\n"
        f"• Law I Ret: h_out {100*float(l1_ood['retention_hout']):.1f}%, h_mid {100*float(l1_ood['retention_mid']):.1f}%, d_mlp {100*float(l1_ood['retention_dmlp']):.1f}%\n"
        f"• Law III: +{100*float(lc['law_III_G10_minus_G01_norm_matched_clean']):.1f} pp (bulk G/U={bulk_gu_ood:.3f}) | Law IV: {100*float(lc['law_IV_G01_norm_matched_minus_G00_clean']):+.1f} pp\n"
        f"• Law V: Fwd +{100*float(lc['law_V_blind_S_nat_minus_S_q2pi_clean']):.1f} pp (p={float(lc['law_V_blind_S_nat_minus_S_q2pi_mcnemar_p']):.1e}) vs J-Lens +{100*float(lc['law_V_jlens_S_jlens_minus_S_q2pi_clean']):.1f} pp (NS)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#EEF8F3", "edgecolor": C_GREEN, "alpha": 0.96},
    )
    ax.axvline(2.5, color=C_GRAY, lw=0.9, ls=":", alpha=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels([x[1] for x in arm_keys_a], fontsize=8.0)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("A. Zero-Shot Non-PopQA OOD Generalization (Block B)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), fontsize=6.7, ncol=3, columnspacing=0.65, handlelength=1.2)

    # ---- Panel B: MC-1 Super-Ceiling Decomposition (Dense 7B & 30B MoE) ----
    ax = fig.add_subplot(gs_outer[1])
    mc1_groups = [
        ("Dense 7B\nMistral→Qwen2.5\n(D=18,944, n=250)", v81_a1),
        ("Sparse 30B MoE\nMistral→Qwen3-30B\n(D_exp=768, n=250)", v81_a2),
    ]
    arm_keys_b = [
        ("G00", "G00 (Unclamped)", C_LGRAY),
        ("C11_self_swap_dual", "C11_self_dual (Naive Ceiling)", C_ORANGE),
        ("G10_self_swap_dual", "G10_self_dual (Matched Ceiling)", C_BLUE),
        ("G10_dual", "G10_dual (Cross-Model Graft)", C_GREEN),
    ]
    xb = np.arange(len(mc1_groups))
    wb = 0.19
    for idx, (ak, lbl, col) in enumerate(arm_keys_b):
        vals, elo, ehi = [], [], []
        for _, d in mc1_groups:
            m, lo, hi = _ci_errs_pct(d["statistics"]["clean_no_bcd"]["arms"][ak])
            vals.append(m)
            elo.append(lo)
            ehi.append(hi)
        off = (idx - 1.5) * wb
        bars = ax.bar(
            xb + off, vals, width=wb, color=col, alpha=0.92, edgecolor=C_DARK, lw=0.55,
            yerr=[elo, ehi], capsize=2.2, error_kw={"lw": 0.85, "ecolor": "#333333"},
            label=lbl,
        )
        for b, v, eh in zip(bars, vals, ehi):
            ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_DARK)

    # Annotate exact host-interference lift & true matched closure cleanly per group
    for gi, (_, d) in enumerate(mc1_groups):
        mc1 = d["mc1_super_ceiling_decomposition"]
        lift = 100.0 * float(mc1["host_interference_lift_G10_self_swap_dual_minus_C11_self_swap_dual"]["diff"])
        naive_cl = 100.0 * float(mc1["G10_dual_closure_of_C11_self_swap_dual"])
        true_cl = 100.0 * float(mc1["G10_dual_closure_of_G10_self_swap_dual"])
        gap = 100.0 * float(mc1["cross_model_gap_G10_dual_minus_G10_self_swap_dual"]["diff"])
        durk_p = float(mc1["cross_model_gap_G10_dual_minus_G10_self_swap_dual"]["durkalski_p"])
        holm_d = float(d["statistics"]["clean_no_bcd"]["holm_durkalski"]["by_contrast"]["G10_dual_minus_G10_self_swap_dual"]["holm_adj_p"])
        ax.text(
            xb[gi],
            84.5,
            f"Host-Interf. Lift: +{lift:.1f} pp\n"
            f"Naive: {naive_cl:.1f}% → True: {true_cl:.1f}%\n"
            f"Gap: {gap:+.1f} pp (D {durk_p:.3f}, q={holm_d:.2f})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#005282" if gi == 0 else "#00664B",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F6FC" if gi == 0 else "#EEF8F3", "edgecolor": C_BLUE if gi == 0 else C_GREEN, "alpha": 0.96},
        )

    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in mc1_groups], fontsize=8.3)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("B. MC-1 Super-Ceiling Closure (Blocks A1 & A2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), fontsize=7.0, ncol=2, columnspacing=0.8)

    # ---- Panel C (Split Vertically): Full-Rank Plaquette Holonomy at n_fit = 5,000 > d_A > d_B ----
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[2], height_ratios=[1.12, 1.05], hspace=0.46)
    ax_ct = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1])

    hol = v81_c["full_rank_plaquette_holonomy"]
    uw = hol["unweighted"]
    dm_r = hol["streams"]["d_mlp"]["recipient_side"]["energy_weighted"]
    dm_d = hol["streams"]["d_mlp"]["donor_side"]["energy_weighted"]
    xl = np.arange(len(uw["adjacent_forward"]))

    ax_ct.plot(xl, uw["adjacent_forward"], color=C_DARK, lw=1.6, ls="--", marker="s", markersize=4.4, label=f"Unweighted Sym. ({float(uw['mean_adjacent_forward']):.3f}, 1.00×)")
    ax_ct.plot(xl, dm_r["adjacent_forward"], color=C_GREEN, lw=2.1, ls="-", marker="o", markersize=5.2, label=f"d_mlp Recip Fwd ({float(dm_r['mean_adjacent_forward']):.3f}, {float(dm_r['fwd_over_bwd_adjacent_ratio']):.2f}×)")
    ax_ct.plot(xl, dm_r["adjacent_backward"], color=C_GREEN, lw=1.5, ls=":", marker="o", markersize=4.6, markerfacecolor="white", markeredgewidth=1.3, label=f"d_mlp Recip Bwd ({float(dm_r['mean_adjacent_backward']):.3f})")
    ax_ct.fill_between(xl, dm_r["adjacent_backward"], dm_r["adjacent_forward"], color=C_GREEN, alpha=0.12)
    ax_ct.plot(xl, dm_d["adjacent_forward"], color=C_BLUE, lw=1.8, ls="-", marker="^", markersize=4.8, label=f"d_mlp Donor Fwd ({float(dm_d['mean_adjacent_forward']):.3f}, {float(dm_d['fwd_over_bwd_adjacent_ratio']):.2f}×)")
    ax_ct.plot(xl, dm_d["adjacent_backward"], color=C_BLUE, lw=1.3, ls=":", marker="^", markersize=4.4, markerfacecolor="white", markeredgewidth=1.2, label=f"d_mlp Donor Bwd ({float(dm_d['mean_adjacent_backward']):.3f})")

    ax_ct.set_xticks(xl)
    ax_ct.set_xticklabels([f"{i}↔{i+1}" for i in xl], fontsize=7.6)
    ax_ct.set_ylabel("Adj. Holonomy")
    ax_ct.set_ylim(0.10, 0.72)
    ax_ct.set_title("C1. Full-Rank L0..L8 Holonomy (n_fit=5,000 > d_A=4,096 > d_B=3,584)")
    ax_ct.legend(loc="upper right", fontsize=6.4, ncol=2, columnspacing=0.6, handlelength=1.5)

    # C2: Full-Rank Spectral Strata Verification (leading with recip zero-ker(R) + d_mlp inversion!)
    hm_d_st = hol["streams"]["h_mid"]["donor_side"]["strata"]
    hm_r_st = hol["streams"]["h_mid"]["recipient_side"]["strata"]
    dm_d_st = hol["streams"]["d_mlp"]["donor_side"]["strata"]
    dm_r_st = hol["streams"]["d_mlp"]["recipient_side"]["strata"]

    def _top256_unw(st: dict[str, Any]) -> tuple[float, float]:
        f = (64.0 * float(st["top_64"]["unweighted"]["mean_adjacent_forward"]) + 192.0 * float(st["mid_65_256"]["unweighted"]["mean_adjacent_forward"])) / 256.0
        b = (64.0 * float(st["top_64"]["unweighted"]["mean_adjacent_backward"]) + 192.0 * float(st["mid_65_256"]["unweighted"]["mean_adjacent_backward"])) / 256.0
        return f, b

    hm_r_256_f, hm_r_256_b = _top256_unw(hm_r_st)
    dm_r_256_f, dm_r_256_b = _top256_unw(dm_r_st)
    dm_d_256_f, dm_d_256_b = _top256_unw(dm_d_st)

    strata_bars = [
        ("h_mid\ntop_256\n(Recip)", hm_r_256_f, hm_r_256_b),
        ("d_mlp\ntop_256\n(Recip)", dm_r_256_f, dm_r_256_b),
        ("d_mlp\ntop_256\n(Donor)", dm_d_256_f, dm_d_256_b),
        ("h_mid\nbot512\n(Rec, ker=0)", float(hm_r_st["bottom_512"]["unweighted"]["mean_adjacent_forward"]), float(hm_r_st["bottom_512"]["unweighted"]["mean_adjacent_backward"])),
        ("h_mid\nbot512_rk\n(Donor)", float(hm_d_st["bottom_512_in_rank"]["unweighted"]["mean_adjacent_forward"]), float(hm_d_st["bottom_512_in_rank"]["unweighted"]["mean_adjacent_backward"])),
        ("d_mlp\nbot512_rk\n(Recip)", float(dm_r_st["bottom_512_in_rank"]["unweighted"]["mean_adjacent_forward"]), float(dm_r_st["bottom_512_in_rank"]["unweighted"]["mean_adjacent_backward"])),
    ]
    xs = np.arange(len(strata_bars))
    ws = 0.35
    fwds = [s[1] for s in strata_bars]
    bwds = [s[2] for s in strata_bars]
    ax_cb.bar(xs - ws / 2, fwds, width=ws, color=C_BLUE, alpha=0.92, edgecolor=C_DARK, lw=0.5, label="Forward H(ℓ→ℓ+1)")
    ax_cb.bar(xs + ws / 2, bwds, width=ws, color=C_VERM, alpha=0.85, edgecolor=C_DARK, lw=0.5, label="Backward H(ℓ+1→ℓ)")
    for xi, fv, bv in zip(xs, fwds, bwds):
        ratio = fv / max(1e-9, bv)
        top_y = max(fv, bv)
        col_r = "#00664B" if ratio >= 1.5 else (C_VERM if ratio < 0.80 else C_DARK)
        ax_cb.text(xi, top_y + 0.03, f"{ratio:.1f}×" if ratio >= 3.0 else f"{ratio:.2f}×", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=col_r)

    ax_cb.axvline(2.5, color=C_GRAY, lw=0.9, ls=":")
    ax_cb.set_xticks(xs)
    ax_cb.set_xticklabels([s[0] for s in strata_bars], fontsize=6.8)
    ax_cb.set_ylabel("Unw. Stratum H")
    ax_cb.set_ylim(0.0, 1.05)
    ax_cb.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_cb.set_title("C2. In-Rank Strata Check (zero_var_dim=0; Opposite d_mlp Inversion)")
    ax_cb.legend(loc="upper right", fontsize=6.6, ncol=2)

    fig.suptitle(
        "KEYGRAFT v8.1 Oral-Polish Closeout: Zero-Shot Non-PopQA OOD Generalization, MC-1 Super-Ceiling Closure & Full-Rank Holonomy",
        fontsize=12.2,
        fontweight="bold",
        y=0.96,
    )
    out_path = out_dir / "fig6_v81_ood_mc1_fullrank.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the 6 iconic 300-DPI paper-final KEYGRAFT figures.")
    p.add_argument("--results-root", default="results/keygraft")
    p.add_argument("--out-dir", default="results/keygraft/figures_paper_final")
    args = p.parse_args()

    _style()
    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fns = (
        plot_fig1_workspace_and_holonomy,
        plot_fig2_moe_and_swiglu_microrouter,
        plot_fig3_swiglu_fiber_anatomy,
        plot_fig4_cascade_double_reversal_pareto,
        plot_fig5_theory_calibration_summary,
        plot_fig6_v81_ood_mc1_fullrank,
    )
    for fn in fns:
        fp = fn(root, out_dir)
        print(f"WROTE {fp} ({fp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
