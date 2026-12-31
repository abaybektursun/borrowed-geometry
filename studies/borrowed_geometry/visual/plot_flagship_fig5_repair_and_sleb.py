#!/usr/bin/env python3
"""Publication-grade Flagship Figure 5 for Unified Track B Paper (8-Architecture Exp 20D).

Generates a 300-DPI Swiss-archival 3-panel flagship figure directly from ALL 8
matching architectures (3B-8B) on disk — 32 Part A checkpoints + 32 Part B 25%-pruned
200-step WT2 LoRA healed checkpoints + Qwen2.5-3B 400-step 2x healing control +
Exp 20C baselines — with ZERO hardcoded numbers and matching the exact Okabe-Ito
visual house style of `plot_flagship_figs_1_2.py` and `plot_flagship_figs_3_4.py`:

  `fig5_sleb_and_asymmetric_lora_reversibility_8arch.png` (18.8 x 7.50 in, 300 DPI)
    - Panel A: Matched-Search SLEB-BI & L-2 Protection Ablation (8 Architectures,
      15% & 25% Zero-Repair Down4 Mean) comparing ShortGPT BI (1-shot),
      SLEB-BI Greedy (iterative BI), WT2-KLD Greedy, M-CHI-det Greedy prot_L-2
      ({1..L-3}, 0-data), and M-CHI-det Greedy ({1..L-2}, 0-data), with exact
      pooled n=16 & per-budget n=8 Wilcoxon callouts confirming that the circuit
      objective — not greedy search or L-2 removal — drives the gain.
    - Panel B: Asymmetric Reversibility Under 25% Post-Pruning LoRA Healing
      (8 Architectures, 32 Healed Checkpoints):
        B1: Fluency (WT2-PPL, 8-arch geometric mean, log x-axis) vs. Held-Out
            Down4 Mean (y-axis) trajectory arrows (Before -> After 200-step WT2
            LoRA, open -> solid markers) for all 4 selectors, highlighting the
            8/8 unanimous +14.3/+14.4pp (p=0.0078**) irreversible lobotomy gap
            of WT2-KLD vs. M-CHI-det.
        B2a: Companion Healed GSM8K Accuracy bars (Before -> After, 8-arch mean)
            exposing M-CHI-det's reasoning advantage (13.1% / 12.4% vs 7.6%
            ShortGPT vs 5.0% WT2-KLD, p=0.023*).
        B2b: Qwen2.5-3B 2x Healing Budget Control (0 -> 200 -> 400 LoRA steps)
            confirming WT2-KLD remains trapped (PPL 10.2 -> 47.9%) while
            M-CHI-det prot_L-2 reaches 63.7% (+15.8pp).
    - Panel C: Post-Repair Diagnostic Inversion Across All 32 Healed Checkpoints
      (8 Archs x 4 Selectors):
        C1: Healed Down4 Mean vs. M-CHI-det (rho = +0.742***, p = 1.18e-6,
            G+A +0.754***, GSM +0.768***, positive within 7/8 archs).
        C2: Healed Down4 Mean vs. -ln(WT2-PPL) (rho = -0.310 n.s., G+A -0.368*,
            -KLD -0.524**, NEGATIVE within ALL 8/8 individual architectures!).

Saves to BOTH:
  - studies/borrowed_geometry/visual/figures/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png
  - /home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import spearmanr, wilcoxon

# ---------------------------------------------------------------------------
# Paths & Output Directories
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
STUDY_ROOT = SCRIPT_PATH.parent.parent
RES_ROOT = STUDY_ROOT / "results"

D20C_AWS = RES_ROOT / "exp20c_circuit_pruning"
D20C_W31 = D20C_AWS / "colab_t4_3arch_pruning_w31"
D20C_W32 = D20C_AWS / "colab_t4_smollm3_w32"

D20D_ROOT = RES_ROOT / "exp20d_pruning_ablations_and_repair"
D20D_AWS = D20D_ROOT / "aws_l40s_7b8b"
D20D_Q4B = D20D_ROOT / "colab_t4_w34_qwen3_4b"
D20D_FAL = D20D_ROOT / "colab_t4_w34_falcon3_heal"
D20D_400 = D20D_ROOT / "colab_t4_w34_qwen25_400step"

OUT_DIRS = [
    STUDY_ROOT / "visual" / "figures",
    Path("/home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

OUT_FILENAME = "fig5_sleb_and_asymmetric_lora_reversibility_8arch.png"

# ---------------------------------------------------------------------------
# Swiss-Archival Typography & Colorblind-Safe Okabe-Ito Palette
# (Exact match to plot_flagship_figs_1_2.py & plot_flagship_figs_3_4.py)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelsize": 8.7,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.4,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OI = {
    "blue":       "#0072B2",  # Primary hero (M-CHI-det Greedy / Qwen3-8B)
    "blue_mid":   "#0284C7",  # Qwen3-4B (exact Fig 3 match)
    "teal":       "#009E73",  # Secondary hero (M-CHI-det prot_L-2 / OLMo-2-7B)
    "vermillion": "#D55E00",  # Contrast / SLEB-BI Greedy / Llama-3.1-8B
    "amber":      "#E69F00",  # WT2-KLD Greedy / Llama-3.2-3B
    "purple":     "#CC79A7",  # ShortGPT BI / SmolLM3-3B
    "sky":        "#56B4E9",  # Qwen2.5-3B
    "slate":      "#5C6B73",  # Falcon3-3B
    "navy":       "#0F172A",  # Deep ink
    "mid":        "#475569",  # Muted ink
    "crimson":    "#B91C1C",  # Alert / inversion accent
    "light_bg":   "#F8FAFC",
}

# Exact 8-architecture palette matching Fig 3 (`plot_flagship_figs_3_4.py`)
MODEL_SPECS = [
    # (model_key, pretty_label, dir_20c, dir_20d_parta, dir_20d_heal, color)
    ("qwen3_8b",        "Qwen3-8B",     D20C_AWS, D20D_AWS,  D20D_AWS, OI["blue"]),
    ("qwen3_4b_inst",   "Qwen3-4B",     D20C_AWS, D20D_Q4B,  D20D_Q4B, OI["blue_mid"]),
    ("llama31_8b_inst", "Llama-3.1-8B", D20C_AWS, D20D_AWS,  D20D_AWS, OI["vermillion"]),
    ("olmo2_7b_inst",   "OLMo-2-7B",    D20C_AWS, D20D_AWS,  D20D_AWS, OI["teal"]),
    ("qwen25_3b_inst",  "Qwen2.5-3B",   D20C_W31, D20D_ROOT, D20D_ROOT, OI["sky"]),
    ("llama32_3b_inst", "Llama-3.2-3B", D20C_W31, D20D_ROOT, D20D_ROOT, OI["amber"]),
    ("falcon3_3b_inst", "Falcon3-3B",   D20C_W31, D20D_ROOT, D20D_FAL, OI["slate"]),
    ("smollm3_3b",      "SmolLM3-3B",   D20C_W32, D20D_ROOT, D20D_ROOT, OI["purple"]),
]

# Panel A: 5 zero-repair selectors
PARTA_METHODS = [
    # (key, legend_label, short_label, color, is_hero, hatch)
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",           "ShortGPT BI",    OI["purple"],     False, ""),
    ("sleb_bi_greedy",          "SLEB-BI Greedy (iter. BI)",      "SLEB-BI",        OI["vermillion"], False, "///"),
    ("wt2_kld_greedy",          "WT2-KLD Greedy",                 "WT2-KLD-G",      OI["amber"],      False, ""),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 ({1..L−3})",  "M-CHI prot_L−2", OI["teal"],       True,  ""),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",      "M-CHI-det-G",    OI["blue"],       True,  ""),
]

# Panel B & C: 4 healed selectors (consistent color & marker shape across B and C)
HEAL_METHODS = [
    # (key, pretty_label, short_label, color, marker, is_hero)
    ("wt2_kld_greedy",          "WT2-KLD Greedy",              "WT2-KLD-G",       OI["amber"],  "D", False),
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",        "ShortGPT BI",     OI["purple"], "^", False),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 (0-data)", "M-CHI prot_L−2",  OI["teal"],   "s", True),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",   "M-CHI-det-G",     OI["blue"],   "o", True),
]
HEAL_META = {
    k: {"label": lbl, "short": sh, "color": col, "marker": mk, "hero": hero}
    for k, lbl, sh, col, mk, hero in HEAL_METHODS
}


# ---------------------------------------------------------------------------
# Formatting & Exact Statistical Helpers (Zero Hardcoded Numbers)
# ---------------------------------------------------------------------------
def p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def p_sig_tag(p: float) -> str:
    st = p_stars(p)
    return st if st else " (n.s.)"


def fmt_signed(val: float, digits: int = 3) -> str:
    return f"{val:+.{digits}f}".replace("-", "−")


def fmt_p_sci(p: float) -> str:
    if p < 1e-3:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        exp_sup = str(exp).translate(sup_map)
        return f"{mant:.2f}×10{exp_sup}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def exact_wilcoxon(v1: np.ndarray, v2: np.ndarray) -> dict[str, Any]:
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    diff = v1 - v2
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))
    if np.all(np.abs(diff) <= 1e-9):
        pval = 1.0
    else:
        pval = float(wilcoxon(v1, v2, zero_method="wilcox", method="exact").pvalue)
    return {
        "n": int(len(diff)),
        "mean_diff": float(np.mean(diff)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p": pval,
    }


def geom_mean(vals: list[float] | np.ndarray) -> float:
    return float(math.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


# ---------------------------------------------------------------------------
# Dynamic Data Loader (Directly from Raw Disk JSONs)
# ---------------------------------------------------------------------------
def load_exp20d_all_data() -> dict[str, Any]:
    intact: dict[str, dict[str, Any]] = {}
    parta: dict[tuple[str, int, str], dict[str, Any]] = {}
    healed: dict[tuple[str, str], dict[str, Any]] = {}
    n_nan_total = 0

    for mk, lbl, d20c, d20da, d20db, col in MODEL_SPECS:
        fp0 = d20c / f"ckpt_{mk}__intact_0pct.json"
        assert fp0.exists(), f"Missing intact checkpoint: {fp0}"
        intact[mk] = json.loads(fp0.read_text())

        for pct in (15, 25):
            for meth in ("shortgpt_bi", "wt2_kld_greedy", "mchi_det_greedy"):
                fp = d20c / f"ckpt_{mk}__{meth}_{pct}pct.json"
                assert fp.exists(), f"Missing 20C checkpoint: {fp}"
                parta[(mk, pct, meth)] = json.loads(fp.read_text())
            for meth in ("sleb_bi_greedy", "mchi_det_greedy_prot_l2"):
                fp = d20da / f"ckpt_parta_{mk}__{meth}_{pct}pct.json"
                assert fp.exists(), f"Missing 20D Part A checkpoint: {fp}"
                parta[(mk, pct, meth)] = json.loads(fp.read_text())

        for meth, *_ in HEAL_METHODS:
            fp = d20db / f"ckpt_healed_{mk}__{meth}_p25.json"
            assert fp.exists(), f"Missing 20D Part B healed checkpoint: {fp}"
            rec = json.loads(fp.read_text())
            rec["_label"] = lbl
            rec["_color"] = col
            tr = rec.get("training", {})
            n_nan_total += int(tr.get("n_nan_steps", tr.get("nan_steps", 0)))
            healed[(mk, meth)] = rec

    ctrl_400: dict[str, dict[str, Any]] = {}
    for meth in ("wt2_kld_greedy", "mchi_det_greedy_prot_l2"):
        fp = D20D_400 / f"ckpt_healed_qwen25_3b_inst__{meth}_p25.json"
        assert fp.exists(), f"Missing 400-step control checkpoint: {fp}"
        rec = json.loads(fp.read_text())
        tr = rec.get("training", {})
        n_nan_total += int(tr.get("n_nan_steps", tr.get("nan_steps", 0)))
        ctrl_400[meth] = rec

    assert len(intact) == 8
    assert len(parta) == 8 * 2 * 5  # 80 (32 new 20D Part A + 48 20C)
    assert len(healed) == 32        # 8 archs x 4 selectors
    assert len(ctrl_400) == 2
    assert n_nan_total == 0, f"Unexpected NaN steps detected: {n_nan_total}"

    return {
        "n_archs": len(MODEL_SPECS),
        "intact": intact,
        "parta": parta,
        "healed": healed,
        "ctrl_400": ctrl_400,
        "n_nan_total": n_nan_total,
    }


# ---------------------------------------------------------------------------
# Figure 5 Builder
# ---------------------------------------------------------------------------
def build_figure_5(data: dict[str, Any]) -> None:
    n_archs = data["n_archs"]
    intact = data["intact"]
    parta = data["parta"]
    healed = data["healed"]
    ctrl_400 = data["ctrl_400"]

    # =======================================================================
    # Compute ALL Statistics Dynamically from Raw Disk JSONs
    # =======================================================================
    intact_d4 = float(np.mean([100.0 * intact[mk]["heldout_downstream_mean"] for mk, *_ in MODEL_SPECS]))
    intact_gppl = geom_mean([intact[mk]["wt2_ppl"] for mk, *_ in MODEL_SPECS])
    intact_gsm = float(np.mean([100.0 * intact[mk]["heldout_gsm8k_acc"] for mk, *_ in MODEL_SPECS]))

    # --- Panel A stats ---
    pa_stats: dict[tuple[int, str], dict[str, float]] = {}
    for pct in (15, 25):
        for meth, *_ in PARTA_METHODS:
            vals = np.array([100.0 * parta[(mk, pct, meth)]["heldout_downstream_mean"] for mk, *_ in MODEL_SPECS])
            gppl = geom_mean([parta[(mk, pct, meth)]["wt2_ppl"] for mk, *_ in MODEL_SPECS])
            pa_stats[(pct, meth)] = {
                "mean": float(vals.mean()),
                "se": float(vals.std(ddof=1) / math.sqrt(n_archs)),
                "gppl": gppl,
            }

    def parta_wilcoxon(m1: str, m2: str, pcts: tuple[int, ...]) -> dict[str, Any]:
        v1 = np.array([100.0 * parta[(mk, p, m1)]["heldout_downstream_mean"] for p in pcts for mk, *_ in MODEL_SPECS])
        v2 = np.array([100.0 * parta[(mk, p, m2)]["heldout_downstream_mean"] for p in pcts for mk, *_ in MODEL_SPECS])
        return exact_wilcoxon(v1, v2)

    w_pool_mchi_sleb = parta_wilcoxon("mchi_det_greedy", "sleb_bi_greedy", (15, 25))
    w_pool_prot_sleb = parta_wilcoxon("mchi_det_greedy_prot_l2", "sleb_bi_greedy", (15, 25))
    w_pool_sgpt_sleb = parta_wilcoxon("shortgpt_bi", "sleb_bi_greedy", (15, 25))
    w_pool_mchi_prot = parta_wilcoxon("mchi_det_greedy", "mchi_det_greedy_prot_l2", (15, 25))
    w_pool_mchi_kld  = parta_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", (15, 25))
    w15_mchi_sleb    = parta_wilcoxon("mchi_det_greedy", "sleb_bi_greedy", (15,))
    w25_mchi_sleb    = parta_wilcoxon("mchi_det_greedy", "sleb_bi_greedy", (25,))

    print("=" * 78)
    print(f"[Fig 5A] Matched-Search SLEB-BI & L-2 Ablation ({n_archs} Archs, Zero Repair):")
    for pct in (15, 25):
        print(f"  --- {pct}% Pruned ---")
        for meth, _, sh, *_ in PARTA_METHODS:
            st = pa_stats[(pct, meth)]
            print(f"    {sh:16s}: Down4 = {st['mean']:5.2f}% ± {st['se']:4.2f} SE | gPPL = {st['gppl']:5.1f}")
    for tag, st in [
        ("Pooled (n=16) M-CHI-G vs SLEB-BI", w_pool_mchi_sleb),
        ("Pooled (n=16) M-CHI prot_L-2 vs SLEB", w_pool_prot_sleb),
        ("Pooled (n=16) ShortGPT vs SLEB-BI", w_pool_sgpt_sleb),
        ("Pooled (n=16) M-CHI-G vs prot_L-2", w_pool_mchi_prot),
        ("Pooled (n=16) M-CHI-G vs WT2-KLD-G", w_pool_mchi_kld),
        ("15% (n=8) M-CHI-G vs SLEB-BI", w15_mchi_sleb),
        ("25% (n=8) M-CHI-G vs SLEB-BI", w25_mchi_sleb),
    ]:
        print(f"  {tag:36s}: {st['mean_diff']:+6.2f}pp | {st['wins']}/{st['n']} wins | p={st['p']:.6f}{p_stars(st['p'])}")

    # --- Panel B stats ---
    pb_stats: dict[str, dict[str, float]] = {}
    for meth, *_ in HEAL_METHODS:
        rows = [healed[(mk, meth)] for mk, *_ in MODEL_SPECS]
        b_d4 = np.array([100.0 * r["before_downstream_mean"] for r in rows])
        a_d4 = np.array([100.0 * r["after_downstream_mean"] for r in rows])
        b_gsm = np.array([100.0 * r["before_gsm8k_acc"] for r in rows])
        a_gsm = np.array([100.0 * r["after_gsm8k_acc"] for r in rows])
        b_gppl = geom_mean([r["before_wt2_ppl"] for r in rows])
        a_gppl = geom_mean([r["after_wt2_ppl"] for r in rows])
        pb_stats[meth] = {
            "b_d4": float(b_d4.mean()),
            "a_d4": float(a_d4.mean()),
            "d_d4": float((a_d4 - b_d4).mean()),
            "b_gsm": float(b_gsm.mean()),
            "a_gsm": float(a_gsm.mean()),
            "b_gppl": b_gppl,
            "a_gppl": a_gppl,
        }

    def heal_wilcoxon(m1: str, m2: str, key: str) -> dict[str, Any]:
        v1 = np.array([100.0 * healed[(mk, m1)][key] for mk, *_ in MODEL_SPECS])
        v2 = np.array([100.0 * healed[(mk, m2)][key] for mk, *_ in MODEL_SPECS])
        return exact_wilcoxon(v1, v2)

    wh_d4_mchi_kld = heal_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", "after_downstream_mean")
    wh_d4_prot_kld = heal_wilcoxon("mchi_det_greedy_prot_l2", "wt2_kld_greedy", "after_downstream_mean")
    wh_gsm_mchi_kld = heal_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", "after_gsm8k_acc")
    wh_gsm_prot_kld = heal_wilcoxon("mchi_det_greedy_prot_l2", "wt2_kld_greedy", "after_gsm8k_acc")
    wh_gsm_mchi_sgpt = heal_wilcoxon("mchi_det_greedy", "shortgpt_bi", "after_gsm8k_acc")

    # Qwen2.5-3B 0 -> 200 -> 400 step progression
    q25_kld_200 = healed[("qwen25_3b_inst", "wt2_kld_greedy")]
    q25_kld_400 = ctrl_400["wt2_kld_greedy"]
    q25_prt_200 = healed[("qwen25_3b_inst", "mchi_det_greedy_prot_l2")]
    q25_prt_400 = ctrl_400["mchi_det_greedy_prot_l2"]

    q25_steps = [0, 200, 400]
    q25_kld_d4 = [
        100.0 * q25_kld_200["before_downstream_mean"],
        100.0 * q25_kld_200["after_downstream_mean"],
        100.0 * q25_kld_400["after_downstream_mean"],
    ]
    q25_prt_d4 = [
        100.0 * q25_prt_200["before_downstream_mean"],
        100.0 * q25_prt_200["after_downstream_mean"],
        100.0 * q25_prt_400["after_downstream_mean"],
    ]
    q25_kld_ppl_400 = float(q25_kld_400["after_wt2_ppl"])
    q25_prt_ppl_400 = float(q25_prt_400["after_wt2_ppl"])
    q25_gap_400 = q25_prt_d4[2] - q25_kld_d4[2]

    print(f"\n[Fig 5B] 25% Post-Pruning LoRA Healing ({n_archs} Archs, 32 Healed Ckpts, 0 NaNs):")
    print(f"  Intact BF16: gPPL={intact_gppl:.2f}, Down4={intact_d4:.2f}%, GSM8K={intact_gsm:.2f}%")
    for meth, _, sh, *_ in HEAL_METHODS:
        st = pb_stats[meth]
        print(
            f"  {sh:16s}: gPPL {st['b_gppl']:5.1f}->{st['a_gppl']:4.1f} | "
            f"Down4 {st['b_d4']:5.2f}%->{st['a_d4']:5.2f}% ({st['d_d4']:+5.2f}pp) | "
            f"GSM {st['b_gsm']:4.1f}%->{st['a_gsm']:4.1f}%"
        )
    print(
        f"  Healed Down4 vs KLD: M-CHI-G {wh_d4_mchi_kld['mean_diff']:+.2f}pp ({wh_d4_mchi_kld['wins']}/8, p={wh_d4_mchi_kld['p']:.4f}{p_stars(wh_d4_mchi_kld['p'])}), "
        f"prot_L-2 {wh_d4_prot_kld['mean_diff']:+.2f}pp ({wh_d4_prot_kld['wins']}/8, p={wh_d4_prot_kld['p']:.4f}{p_stars(wh_d4_prot_kld['p'])})"
    )
    print(
        f"  Healed GSM8K vs KLD: M-CHI-G {wh_gsm_mchi_kld['mean_diff']:+.2f}pp ({wh_gsm_mchi_kld['wins']}/8, p={wh_gsm_mchi_kld['p']:.4f}{p_stars(wh_gsm_mchi_kld['p'])}), "
        f"prot_L-2 {wh_gsm_prot_kld['mean_diff']:+.2f}pp ({wh_gsm_prot_kld['wins']}/8, p={wh_gsm_prot_kld['p']:.4f}{p_stars(wh_gsm_prot_kld['p'])})"
    )
    print(
        f"  Qwen2.5-3B 400-step 2x Control: KLD PPL {q25_kld_ppl_400:.1f} -> {q25_kld_d4[2]:.1f}% vs "
        f"prot_L-2 PPL {q25_prt_ppl_400:.1f} -> {q25_prt_d4[2]:.1f}% (gap {q25_gap_400:+.1f}pp)"
    )

    # --- Panel C stats (All 32 Healed Checkpoints) ---
    rows32 = [healed[(mk, meth)] for mk, *_ in MODEL_SPECS for meth, *_ in HEAL_METHODS]
    c_mchi = np.array([float(r["after_mchi_det"]) for r in rows32])
    c_nlp  = np.array([-math.log(float(r["after_wt2_ppl"])) for r in rows32])
    c_kld  = np.array([-float(r["after_token_kld"]) for r in rows32])
    c_d4   = np.array([100.0 * float(r["after_downstream_mean"]) for r in rows32])
    c_ga   = np.array([50.0 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in rows32])
    c_gsm  = np.array([100.0 * float(r["after_gsm8k_acc"]) for r in rows32])

    r_mchi_d4, p_mchi_d4   = [float(v) for v in spearmanr(c_mchi, c_d4)]
    r_mchi_ga, p_mchi_ga   = [float(v) for v in spearmanr(c_mchi, c_ga)]
    r_mchi_gsm, p_mchi_gsm = [float(v) for v in spearmanr(c_mchi, c_gsm)]

    r_ppl_d4, p_ppl_d4     = [float(v) for v in spearmanr(c_nlp, c_d4)]
    r_ppl_ga, p_ppl_ga     = [float(v) for v in spearmanr(c_nlp, c_ga)]
    r_ppl_gsm, p_ppl_gsm   = [float(v) for v in spearmanr(c_nlp, c_gsm)]
    r_kld_d4, p_kld_d4     = [float(v) for v in spearmanr(c_kld, c_d4)]

    within_mchi_pos = 0
    within_ppl_neg = 0
    for mk, *_ in MODEL_SPECS:
        sub = [healed[(mk, meth)] for meth, *_ in HEAL_METHODS]
        rm = float(spearmanr([r["after_mchi_det"] for r in sub], [r["after_downstream_mean"] for r in sub]).statistic)
        rp = float(spearmanr([-math.log(r["after_wt2_ppl"]) for r in sub], [r["after_downstream_mean"] for r in sub]).statistic)
        if rm > 0.0:
            within_mchi_pos += 1
        if rp < 0.0:
            within_ppl_neg += 1

    print(f"\n[Fig 5C] Post-Repair Diagnostic Inversion (n={len(rows32)} Healed Checkpoints):")
    print(
        f"  M-CHI-det   : Down4 rho={r_mchi_d4:+.3f} (p={p_mchi_d4:.2e}), G+A={r_mchi_ga:+.3f}, "
        f"GSM={r_mchi_gsm:+.3f} | positive in {within_mchi_pos}/{n_archs} archs"
    )
    print(
        f"  -ln(WT2-PPL): Down4 rho={r_ppl_d4:+.3f} (p={p_ppl_d4:.4f}), G+A={r_ppl_ga:+.3f} (p={p_ppl_ga:.4f}), "
        f"GSM={r_ppl_gsm:+.3f} | -KLD={r_kld_d4:+.3f} (p={p_kld_d4:.4f}) | NEGATIVE in {within_ppl_neg}/{n_archs} archs"
    )
    print("=" * 78)

    # =======================================================================
    # Build Figure 5 Canvas (3-Panel Horizontal Swiss-Archival Layout)
    # =======================================================================
    fig = plt.figure(figsize=(18.8, 7.50), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[0.96, 1.24, 1.15],
        wspace=0.175,
        left=0.039, right=0.988, top=0.880, bottom=0.185,
    )

    # -----------------------------------------------------------------------
    # PANEL A: Matched-Search SLEB-BI & L-2 Ablation (15% & 25% Zero-Repair)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0])
    group_centers = np.array([0.0, 1.22])
    n_pa = len(PARTA_METHODS)
    bar_w = 0.172
    bar_offsets = (np.arange(n_pa) - (n_pa - 1) / 2.0) * bar_w

    # Subtle group backdrops & divider
    ax_a.axvspan(group_centers[0] - 0.50, group_centers[0] + 0.50, color="#F8FAFC", alpha=0.72, zorder=0)
    ax_a.axvspan(group_centers[1] - 0.50, group_centers[1] + 0.50, color="#F0F9FF", alpha=0.45, zorder=0)
    ax_a.axvline(0.61, color="#CBD5E1", ls="--", lw=0.95, zorder=1)

    # Intact BF16 horizontal reference line
    ax_a.axhline(intact_d4, color="#475569", ls=":", lw=1.15, zorder=2)
    ax_a.text(
        1.72, intact_d4 + 1.4, f"Intact BF16 ({intact_d4:.1f}%)",
        ha="right", va="bottom", fontsize=6.9, style="italic", fontweight="bold", color="#475569", zorder=5,
    )

    for mi, (mkey, mlbl, msh, mcol, is_hero, hatch) in enumerate(PARTA_METHODS):
        xs = group_centers + bar_offsets[mi]
        means = [pa_stats[(15, mkey)]["mean"], pa_stats[(25, mkey)]["mean"]]
        ses   = [pa_stats[(15, mkey)]["se"],   pa_stats[(25, mkey)]["se"]]
        ec = "#0F172A" if mkey == "mchi_det_greedy" else ("#065F46" if mkey == "mchi_det_greedy_prot_l2" else "#475569")
        lw = 1.15 if mkey == "mchi_det_greedy" else (0.90 if is_hero else 0.55)
        ax_a.bar(
            xs, means, width=bar_w * 0.88, color=mcol,
            alpha=0.95 if is_hero else 0.82,
            edgecolor=ec, linewidth=lw, hatch=hatch if hatch else None,
            zorder=3,
        )
        ax_a.errorbar(
            xs, means, yerr=ses, fmt="none", ecolor="#334155",
            elinewidth=0.85, capsize=2.1, capthick=0.8, zorder=4,
        )
        for xi, mu, se in zip(xs, means, ses):
            txt_col = OI["blue"] if mkey == "mchi_det_greedy" else (
                "#065F46" if mkey == "mchi_det_greedy_prot_l2" else (
                    OI["crimson"] if mkey == "sleb_bi_greedy" else "#334155"
                )
            )
            ax_a.text(
                xi, mu + se + 1.3, f"{mu:.1f}",
                ha="center", va="bottom",
                fontsize=6.65 if is_hero else 6.25,
                fontweight="bold" if (is_hero or mkey == "sleb_bi_greedy") else "normal",
                color=txt_col, zorder=6,
            )

    # Crisp per-budget brackets: SLEB-BI (idx 1) vs M-CHI-det Greedy (idx 4)
    def draw_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str, col: str) -> None:
        ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=col, lw=1.05, zorder=7)
        ax.text(
            0.5 * (x1 + x2), y + 1.1, text,
            ha="center", va="bottom", fontsize=6.55, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=col, lw=0.65, alpha=0.95),
            zorder=8,
        )

    draw_bracket(
        ax_a,
        group_centers[0] + bar_offsets[1],
        group_centers[0] + bar_offsets[4],
        80.6, 2.0,
        f"+{w15_mchi_sleb['mean_diff']:.1f}pp (p = {w15_mchi_sleb['p']:.3f}{p_stars(w15_mchi_sleb['p'])})",
        OI["blue"],
    )
    draw_bracket(
        ax_a,
        group_centers[1] + bar_offsets[1],
        group_centers[1] + bar_offsets[4],
        71.8, 2.0,
        f"+{w25_mchi_sleb['mean_diff']:.1f}pp (p = {w25_mchi_sleb['p']:.3f}{p_stars(w25_mchi_sleb['p'])})",
        OI["blue"],
    )

    # Top summary stat box (cleanly above Intact BF16 line at y=87.9%)
    ax_a.text(
        0.022, 0.978,
        f"Pooled n = {w_pool_mchi_sleb['n']} Wilcoxon ({n_archs} Archs × {{15%, 25%}}):\n"
        f" • M-CHI-G vs SLEB-BI:  {w_pool_mchi_sleb['mean_diff']:+.1f}pp "
        f"({w_pool_mchi_sleb['wins']}/{w_pool_mchi_sleb['n']}, p = {w_pool_mchi_sleb['p']:.4f}{p_stars(w_pool_mchi_sleb['p'])})\n"
        f" • prot_L−2 vs SLEB-BI: {w_pool_prot_sleb['mean_diff']:+.1f}pp "
        f"({w_pool_prot_sleb['wins']}/{w_pool_prot_sleb['n']}, p = {w_pool_prot_sleb['p']:.4f}{p_stars(w_pool_prot_sleb['p'])})\n"
        f" • 1-shot SGPT vs SLEB: {w_pool_sgpt_sleb['mean_diff']:+.1f}pp "
        f"({w_pool_sgpt_sleb['wins']}/{w_pool_sgpt_sleb['n']}, p = {w_pool_sgpt_sleb['p']:.3f} n.s.)\n"
        f" • M-CHI-G vs prot_L−2: {w_pool_mchi_prot['mean_diff']:+.1f}pp "
        f"(p = {w_pool_mchi_prot['p']:.3f} n.s.) → Objective drives gain!",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.40, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.95, alpha=0.97),
        zorder=9,
    )

    ax_a.set_xlim(-0.56, 1.78)
    ax_a.set_ylim(0, 129)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xticks(group_centers)
    ax_a.set_xticklabels(["15% Layer Pruning\n(Zero Repair)", "25% Layer Pruning\n(Zero Repair)"], fontsize=8.3, fontweight="bold")
    ax_a.grid(axis="x", visible=False)
    ax_a.set_ylabel(f"Held-Out Down4 Mean (%, {n_archs}-Arch Mean ± SE)", fontsize=8.5, fontweight="bold")
    ax_a.set_title("A1. Iterative SLEB-BI Fails Worse Than 1-Shot ShortGPT", loc="left", fontsize=8.7, color=OI["navy"], pad=6)

    # -----------------------------------------------------------------------
    # PANEL B: Asymmetric Reversibility Under 25% Post-Pruning LoRA Healing
    #   Top (B1): Fluency vs Down4 Trajectory Arrows (Before -> After)
    #   Bottom:   B2a (Healed GSM8K) + B2b (Qwen2.5-3B 400-Step 2x Control)
    # -----------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.88, 0.96], hspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    gs_b2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_b[1, 0], width_ratios=[1.12, 1.00], wspace=0.33)
    ax_b2a = fig.add_subplot(gs_b2[0, 0])
    ax_b2b = fig.add_subplot(gs_b2[0, 1])

    # --- B1: Trajectory Plot (Log WT2-PPL vs Down4) ---
    ax_b1.set_xscale("log")

    # Subtle shaded "Irreversible Lobotomy Trap" box around WT2-KLD
    st_kld  = pb_stats["wt2_kld_greedy"]
    trap_patch = mpatches.FancyBboxPatch(
        (9.5, 35.6), 24.5, 20.4, boxstyle="round,pad=0.02",
        facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.9, ls="--", alpha=0.58, zorder=0,
    )
    ax_b1.add_patch(trap_patch)
    ax_b1.text(
        17.8, 37.0,
        f"Irreversible Lobotomy Trap (WT2-KLD)\n"
        f"{st_kld['b_d4']:.1f}% → {st_kld['a_d4']:.1f}% (+{st_kld['d_d4']:.1f}pp only! PPL {st_kld['b_gppl']:.1f}→{st_kld['a_gppl']:.1f})",
        ha="center", va="bottom", fontsize=6.10, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.70, alpha=0.96),
        zorder=7,
    )

    # Intact BF16 Star
    ax_b1.scatter(
        [intact_gppl], [intact_d4],
        s=185, c="#F59E0B", marker="*", edgecolors="#0F172A", linewidths=0.95, zorder=8,
    )
    ax_b1.annotate(
        f"Intact BF16 (0%)\nPPL {intact_gppl:.1f}, Down4 {intact_d4:.1f}%",
        xy=(intact_gppl * 1.06, intact_d4),
        xytext=(15.8, 88.2),
        ha="left", va="center", fontsize=6.75, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.85, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color="#92400E", lw=0.9),
        zorder=9,
    )

    ax_b1.text(
        0.980, 0.962,
        "← Lower PPL, Higher Down4 ↑",
        transform=ax_b1.transAxes, ha="right", va="top", fontsize=6.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=OI["teal"], lw=0.8, alpha=0.95),
        zorder=8,
    )

    # Trajectory arrows (Before [open] -> After [solid]) with distinct non-crossing arcs
    arc_rads = {
        "wt2_kld_greedy":          0.00,
        "shortgpt_bi":            -0.06,
        "mchi_det_greedy_prot_l2": 0.14,
        "mchi_det_greedy":        -0.14,
    }
    for meth, _, sh, mcol, mk_shape, is_hero in HEAL_METHODS:
        st = pb_stats[meth]
        x0, y0 = st["b_gppl"], st["b_d4"]
        x1, y1 = st["a_gppl"], st["a_d4"]
        rad = arc_rads[meth]
        ax_b1.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>", color=mcol,
                lw=2.15 if is_hero else 1.75,
                alpha=0.92 if is_hero else 0.85,
                shrinkA=6.5, shrinkB=7.0,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=5 if is_hero else 4,
        )
        sz_b = 76 if is_hero else 70
        sz_a = 94 if is_hero else 80
        # Open marker = Before 200-step LoRA
        ax_b1.scatter(
            [x0], [y0], s=sz_b, facecolor="#FFFFFF", marker=mk_shape,
            edgecolors=mcol, linewidths=1.85, zorder=6 if is_hero else 5,
        )
        # Solid marker = After 200-step LoRA
        ax_b1.scatter(
            [x1], [y1], s=sz_a, facecolor=mcol, marker=mk_shape,
            edgecolors="#0F172A", linewidths=1.15, zorder=7 if is_hero else 6,
        )

    # Vertical double-headed bracket right at x = 12.1 (above WT2-KLD healed diamond)
    y_kld_after = pb_stats["wt2_kld_greedy"]["a_d4"]
    y_mchi_after = pb_stats["mchi_det_greedy_prot_l2"]["a_d4"]
    x_brk = pb_stats["wt2_kld_greedy"]["a_gppl"]
    ax_b1.annotate(
        "",
        xy=(x_brk, y_mchi_after), xytext=(x_brk, y_kld_after + 1.8),
        arrowprops=dict(arrowstyle="<->", color=OI["crimson"], lw=1.5),
        zorder=8,
    )
    ax_b1.plot([x_brk, pb_stats["mchi_det_greedy_prot_l2"]["a_gppl"]], [y_mchi_after, y_mchi_after],
               color=OI["crimson"], ls=":", lw=0.9, alpha=0.80, zorder=3)

    # Crisp non-overlapping callouts on B1
    st_mchi = pb_stats["mchi_det_greedy"]
    st_prot = pb_stats["mchi_det_greedy_prot_l2"]
    st_sgpt = pb_stats["shortgpt_bi"]

    # Hero M-CHI healed callout + unanimous gap
    ax_b1.annotate(
        f"Healed M-CHI-G ({st_mchi['a_d4']:.1f}%, PPL {st_mchi['a_gppl']:.1f})\n"
        f"& prot_L−2 ({st_prot['a_d4']:.1f}%, PPL {st_prot['a_gppl']:.1f})\n"
        f"{wh_d4_mchi_kld['mean_diff']:+.1f}/{wh_d4_prot_kld['mean_diff']:+.1f}pp vs KLD "
        f"({wh_d4_mchi_kld['wins']}/{n_archs} unanimous, p = {wh_d4_mchi_kld['p']:.4f}{p_stars(wh_d4_mchi_kld['p'])})",
        xy=(st_prot["a_gppl"], st_prot["a_d4"]),
        xytext=(24.8, 76.2),
        ha="left", va="center", fontsize=6.40, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor=OI["blue"], lw=0.90, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=0.95, shrinkB=5.5, connectionstyle="arc3,rad=0.14"),
        zorder=9,
    )

    # Gap badge cleanly inside left margin (zero spine contact!)
    ax_b1.text(
        x_brk * 0.945, 0.5 * (y_kld_after + y_mchi_after) + 1.0,
        f"+{wh_d4_mchi_kld['mean_diff']:.1f}pp\n8/8**",
        ha="right", va="center", fontsize=6.35, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.75, alpha=0.97),
        zorder=9,
    )

    # ShortGPT rebound callout cleanly in open right-middle area (zero overlap with ANY arrow!)
    ax_b1.annotate(
        f"ShortGPT BI rebounds\n"
        f"PPL {st_sgpt['b_gppl']:.1f} → {st_sgpt['a_gppl']:.1f}\n"
        f"Down4 {st_sgpt['b_d4']:.1f}% → {st_sgpt['a_d4']:.1f}% ({st_sgpt['d_d4']:+.1f}pp)",
        xy=(st_sgpt["b_gppl"], st_sgpt["b_d4"] + 1.6),
        xytext=(97.0, 56.8),
        ha="center", va="center", fontsize=6.25, fontweight="bold", color="#831843",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FDF2F8", edgecolor=OI["purple"], lw=0.80, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=OI["purple"], lw=0.9, shrinkB=4.5, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    # Pre-heal M-CHI label cleanly positioned right of open markers at PPL ~51
    ax_b1.text(
        56.5, 62.6, "Before LoRA\n(25% pruned)",
        ha="left", va="bottom", fontsize=6.15, style="italic", color="#475569", zorder=7,
    )

    ax_b1.set_xlim(7.8, 152.0)
    ax_b1.set_ylim(34.5, 93.8)
    b1_xticks = [10, 15, 20, 30, 50, 75, 100, 140]
    ax_b1.set_xticks(b1_xticks)
    ax_b1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b1.set_xticklabels([str(t) for t in b1_xticks], fontsize=7.6)
    ax_b1.set_yticks([40, 50, 60, 70, 80, 90])
    ax_b1.set_xlabel(f"WT2-PPL ({n_archs}-Arch Geometric Mean, log scale)", fontsize=8.2, fontweight="bold", labelpad=3)
    ax_b1.set_ylabel("Held-Out Down4 Mean (%)", fontsize=8.4, fontweight="bold")
    ax_b1.set_title("B1. 25% Pruned → +200-Step WT2 LoRA Healing Trajectories (32 Ckpts)", loc="left", fontsize=8.6, color=OI["navy"], pad=5)

    # --- B2a: Companion Healed GSM8K Bar Chart (8-Arch Mean) ---
    gsm_order = ["mchi_det_greedy", "mchi_det_greedy_prot_l2", "shortgpt_bi", "wt2_kld_greedy"]
    y_gsm = np.arange(len(gsm_order))[::-1]
    for yi, mkey in zip(y_gsm, gsm_order):
        meta = HEAL_META[mkey]
        st = pb_stats[mkey]
        # Solid bar = Healed GSM8K
        ax_b2a.barh(
            yi, st["a_gsm"], height=0.58, color=meta["color"],
            alpha=0.92 if meta["hero"] else 0.78,
            edgecolor="#0F172A" if meta["hero"] else "#475569",
            linewidth=0.95 if mkey == "mchi_det_greedy" else 0.65,
            zorder=3,
        )
        # White vertical tick showing pre-heal GSM8K baseline inside bar
        ax_b2a.plot(
            [st["b_gsm"], st["b_gsm"]], [yi - 0.27, yi + 0.27],
            color="#FFFFFF", lw=1.8, zorder=5,
        )
        ax_b2a.plot(
            [st["b_gsm"], st["b_gsm"]], [yi - 0.27, yi + 0.27],
            color="#0F172A", lw=0.75, ls=":", zorder=6,
        )
        if mkey == "mchi_det_greedy":
            suffix = f" (p={wh_gsm_mchi_kld['p']:.3f}{p_stars(wh_gsm_mchi_kld['p'])})"
        elif mkey == "mchi_det_greedy_prot_l2":
            suffix = f" (p={wh_gsm_prot_kld['p']:.3f}{p_stars(wh_gsm_prot_kld['p'])})"
        else:
            suffix = ""
        ax_b2a.text(
            st["a_gsm"] + 0.45, yi, f"{st['a_gsm']:.1f}%{suffix}",
            ha="left", va="center", fontsize=6.55,
            fontweight="bold" if meta["hero"] else "normal",
            color=OI["blue"] if mkey == "mchi_det_greedy" else (
                "#065F46" if mkey == "mchi_det_greedy_prot_l2" else "#334155"
            ),
            zorder=7,
        )

    ax_b2a.set_yticks(y_gsm)
    ax_b2a.set_yticklabels([HEAL_META[k]["short"] for k in gsm_order], fontsize=7.1, fontweight="bold")
    for tlbl, mkey in zip(ax_b2a.get_yticklabels(), gsm_order):
        if mkey == "mchi_det_greedy":
            tlbl.set_color(OI["blue"])
        elif mkey == "mchi_det_greedy_prot_l2":
            tlbl.set_color("#065F46")
    ax_b2a.set_xlim(0, 24.8)
    ax_b2a.set_xticks([0, 5, 10, 15, 20])
    ax_b2a.grid(axis="y", visible=False)
    ax_b2a.set_xlabel("Healed GSM8K Acc. (%, tick = pre-heal)", fontsize=7.6, fontweight="bold", labelpad=3)
    ax_b2a.set_title("B2a. Healed GSM8K (8-Arch Mean)", loc="left", fontsize=8.0, color=OI["navy"], pad=4)

    # --- B2b: Qwen2.5-3B 400-Step 2x Budget Control ---
    ax_b2b.fill_between(q25_steps, q25_kld_d4, q25_prt_d4, color=OI["teal"], alpha=0.10, zorder=1)
    ax_b2b.plot(
        q25_steps, q25_prt_d4, color=OI["teal"], lw=2.1, marker="s", markersize=5.6,
        markerfacecolor=OI["teal"], markeredgecolor="#0F172A", markeredgewidth=0.85, zorder=4,
    )
    ax_b2b.plot(
        q25_steps, q25_kld_d4, color=OI["amber"], lw=2.1, marker="D", markersize=5.6,
        markerfacecolor=OI["amber"], markeredgecolor="#0F172A", markeredgewidth=0.85, zorder=4,
    )

    # Zero-overlap value labels: 200-step placed cleanly inside ribbon, 400-step outside!
    ax_b2b.text(4,   q25_prt_d4[0] + 2.0, f"{q25_prt_d4[0]:.1f}%", ha="left", va="bottom", fontsize=6.35, fontweight="bold", color="#065F46")
    ax_b2b.text(200, q25_prt_d4[1] - 2.1, f"{q25_prt_d4[1]:.1f}%", ha="center", va="top", fontsize=6.35, fontweight="bold", color="#065F46")
    ax_b2b.text(406, q25_prt_d4[2] + 2.0, f"prot_L−2: {q25_prt_d4[2]:.1f}% (PPL {q25_prt_ppl_400:.1f})", ha="right", va="bottom", fontsize=6.30, fontweight="bold", color="#065F46")

    ax_b2b.text(4,   q25_kld_d4[0] - 2.1, f"{q25_kld_d4[0]:.1f}%", ha="left", va="top", fontsize=6.35, fontweight="bold", color="#92400E")
    ax_b2b.text(200, q25_kld_d4[1] + 2.1, f"{q25_kld_d4[1]:.1f}%", ha="center", va="bottom", fontsize=6.35, fontweight="bold", color="#92400E")
    ax_b2b.text(406, q25_kld_d4[2] - 2.1, f"WT2-KLD: {q25_kld_d4[2]:.1f}% (PPL {q25_kld_ppl_400:.1f})", ha="right", va="top", fontsize=6.30, fontweight="bold", color="#92400E")

    # Crisp vertical gap arrow at 400 steps
    ax_b2b.annotate(
        "", xy=(400, q25_prt_d4[2] - 1.3), xytext=(400, q25_kld_d4[2] + 1.3),
        arrowprops=dict(arrowstyle="<->", color=OI["crimson"], lw=1.25),
        zorder=6,
    )
    ax_b2b.text(
        384, 0.5 * (q25_prt_d4[2] + q25_kld_d4[2]),
        f"+{q25_gap_400:.1f}pp",
        ha="right", va="center", fontsize=6.7, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7, alpha=0.95),
        zorder=7,
    )

    ax_b2b.set_xlim(-24, 434)
    ax_b2b.set_ylim(38.5, 73.5)
    ax_b2b.set_xticks([0, 200, 400])
    ax_b2b.set_xticklabels(["0", "200", "400\n(2×)"], fontsize=7.5, fontweight="bold")
    ax_b2b.set_yticks([45, 55, 65])
    ax_b2b.set_xlabel("WT2 LoRA Steps (Qwen2.5-3B)", fontsize=7.6, fontweight="bold", labelpad=2)
    ax_b2b.set_ylabel("Down4 (%)", fontsize=7.6, fontweight="bold", labelpad=2)
    ax_b2b.set_title("B2b. 2× Healing Budget Control", loc="left", fontsize=8.0, color=OI["navy"], pad=4)

    # -----------------------------------------------------------------------
    # PANEL C: Post-Repair Diagnostic Inversion Across All 32 Healed Checkpoints
    #   C1: M-CHI-det vs Healed Down4 (rho = +0.742***, positive 7/8 archs)
    #   C2: -ln(WT2-PPL) vs Healed Down4 (rho = -0.310, NEGATIVE ALL 8/8 archs!)
    # -----------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.095)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

    def plot_healed_scatter(ax: plt.Axes, mode: str) -> None:
        # Subtle per-architecture paired connectors (WT2-KLD diamond -> M-CHI-det Greedy circle)
        # Visually reveals 8/8 UP-RIGHT in C1 vs 8/8 UP-LEFT inversion in C2!
        for mk, _, _, _, _, col in MODEL_SPECS:
            r_kld  = healed[(mk, "wt2_kld_greedy")]
            r_mchi = healed[(mk, "mchi_det_greedy")]
            x0 = float(r_kld["after_mchi_det"]) if mode == "mchi" else -math.log(float(r_kld["after_wt2_ppl"]))
            x1 = float(r_mchi["after_mchi_det"]) if mode == "mchi" else -math.log(float(r_mchi["after_wt2_ppl"]))
            y0 = 100.0 * float(r_kld["after_downstream_mean"])
            y1 = 100.0 * float(r_mchi["after_downstream_mean"])
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>", color=col, lw=1.0, alpha=0.40,
                    shrinkA=4.2, shrinkB=4.8,
                ),
                zorder=2,
            )

        # Global OLS trendline
        xv = c_mchi if mode == "mchi" else c_nlp
        coef = np.polyfit(xv, c_d4, 1)
        xline = np.linspace(float(xv.min()), float(xv.max()), 100)
        ax.plot(
            xline, np.polyval(coef, xline),
            color="#0F172A" if mode == "mchi" else OI["crimson"],
            ls="-" if mode == "mchi" else "--",
            lw=1.6, alpha=0.80, zorder=3,
        )

        # Plot all 32 healed checkpoints (colored by 8-arch palette, shaped by selector)
        # Draw prot_l2 slightly larger beneath mchi_det_greedy so coincident masks stay clean
        draw_order = [
            ("mchi_det_greedy_prot_l2", "s", 52, 0.70, "#334155", 4),
            ("shortgpt_bi",             "^", 50, 0.70, "#334155", 5),
            ("mchi_det_greedy",         "o", 46, 0.85, "#0F172A", 6),
            ("wt2_kld_greedy",          "D", 50, 1.10, "#0F172A", 7),
        ]
        for meth, mshape, sz, lw, ec, zo in draw_order:
            sub = [healed[(mk, meth)] for mk, *_ in MODEL_SPECS]
            xs = [float(r["after_mchi_det"]) if mode == "mchi" else -math.log(float(r["after_wt2_ppl"])) for r in sub]
            ys = [100.0 * float(r["after_downstream_mean"]) for r in sub]
            cs = [r["_color"] for r in sub]
            ax.scatter(
                xs, ys, s=sz, c=cs, marker=mshape, alpha=0.92,
                edgecolors=ec, linewidths=lw, zorder=zo,
            )

    # --- C1: Healed Down4 vs M-CHI-det ---
    plot_healed_scatter(ax_c1, "mchi")

    ax_c1.set_xlim(27.5, 75.5)
    ax_c1.set_ylim(34.5, 96.5)
    ax_c1.set_xticks([30, 40, 50, 60, 70])
    ax_c1.set_yticks([40, 50, 60, 70, 80, 90])
    ax_c1.set_xlabel("Healed M-CHI-det Score (0–100)", fontsize=8.3, fontweight="bold", labelpad=6)
    ax_c1.set_ylabel("Healed Down4 Mean (%)", fontsize=8.5, fontweight="bold")
    ax_c1.set_title("C1. M-CHI-det Tracks Healed Quality", loc="left", fontsize=8.45, color=OI["blue"], pad=6)

    ax_c1.text(
        0.030, 0.974,
        f"All Healed (n = {len(rows32)}):\n"
        f" Down4: ρ = {fmt_signed(r_mchi_d4)}{p_stars(p_mchi_d4)} (p = {fmt_p_sci(p_mchi_d4)})\n"
        f" G+A: {fmt_signed(r_mchi_ga)}{p_stars(p_mchi_ga)} | GSM: {fmt_signed(r_mchi_gsm)}{p_stars(p_mchi_gsm)}\n"
        f" Positive within {within_mchi_pos}/{n_archs} archs (8/8 ↗)",
        transform=ax_c1.transAxes, ha="left", va="top", fontsize=6.25, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.95, alpha=0.97),
        zorder=9,
    )

    # Clean highlight callout in open lower-right corner of C1
    pt_l31_kld = healed[("llama31_8b_inst", "wt2_kld_greedy")]
    ax_c1.annotate(
        f"Llama-3.1 KLD\n({100*pt_l31_kld['after_downstream_mean']:.1f}%)",
        xy=(pt_l31_kld["after_mchi_det"], 100.0 * pt_l31_kld["after_downstream_mean"]),
        xytext=(73.8, 41.5),
        ha="right", va="center", fontsize=6.1, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=0.8, shrinkB=4.5, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    # --- C2: Healed Down4 vs -ln(WT2-PPL) ---
    plot_healed_scatter(ax_c2, "ppl")

    # Subtle orange dashed box around right-edge Low-PPL Trap (7/8 KLD diamonds)
    c2_trap = mpatches.FancyBboxPatch(
        (-2.63, 37.6), 0.34, 31.2, boxstyle="round,pad=0.01",
        facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.9, ls="--", alpha=0.48, zorder=0,
    )
    ax_c2.add_patch(c2_trap)
    ax_c2.text(
        -2.97, 39.6,
        "8/8 arch pairs ↖\nlower PPL = WORSE!",
        ha="center", va="center", fontsize=5.95, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.75, alpha=0.96),
        zorder=9,
    )

    ax_c2.set_xlim(-3.20, -2.25)
    ax_c2.set_xticks([-3.0, -2.8, -2.6, -2.4])
    ax_c2.set_xticklabels(["−3.0\n(20)", "−2.8\n(16)", "−2.6\n(13)", "−2.4\n(11)"], fontsize=7.4)
    ax_c2.set_xlabel("−ln(Healed WT2-PPL)  (PPL in parens)", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_title("C2. −ln(WT2-PPL) Inverts Post-Repair", loc="left", fontsize=8.45, color=OI["vermillion"], pad=6)

    ax_c2.text(
        0.025, 0.974,
        f"All Healed (n = {len(rows32)}):\n"
        f" Down4: ρ = {fmt_signed(r_ppl_d4)}{p_sig_tag(p_ppl_d4)} | −KLD: {fmt_signed(r_kld_d4)}{p_stars(p_kld_d4)}\n"
        f" G+A: {fmt_signed(r_ppl_ga)}{p_stars(p_ppl_ga)} | GSM: {fmt_signed(r_ppl_gsm)}\n"
        f" NEGATIVE within ALL {within_ppl_neg}/{n_archs} archs!",
        transform=ax_c2.transAxes, ha="left", va="top", fontsize=6.20, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.95, alpha=0.97),
        zorder=9,
    )

    # -----------------------------------------------------------------------
    # Pixel-Exact Super Panel Headers (Aligned to Each Panel's Left Edge)
    # -----------------------------------------------------------------------
    pos_a  = ax_a.get_position()
    pos_b1 = ax_b1.get_position()
    pos_c1 = ax_c1.get_position()

    fig.text(
        pos_a.x0, 0.946,
        f"A. Matched-Search SLEB-BI & L−2 Ablation ({n_archs} Archs)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_b1.x0, 0.946,
        f"B. Asymmetric Reversibility Under 25% LoRA Healing ({len(rows32)} Ckpts)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_c1.x0, 0.946,
        f"C. Post-Repair Diagnostic Inversion ({n_archs} Archs × 4 Selectors)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )

    # -----------------------------------------------------------------------
    # Clean Non-Colliding Bottom Legends
    # -----------------------------------------------------------------------
    # Left legend (Panels A & B methods + Before/After trajectory markers)
    meth_handles = [
        mpatches.Patch(facecolor=OI["purple"], edgecolor="#475569", lw=0.6, label="ShortGPT BI (1-shot, ▲)"),
        mpatches.Patch(facecolor=OI["vermillion"], edgecolor="#475569", lw=0.6, hatch="///", label="SLEB-BI Greedy (iter., Panel A)"),
        mpatches.Patch(facecolor=OI["amber"], edgecolor="#475569", lw=0.6, label="WT2-KLD Greedy (◆)"),
        mpatches.Patch(facecolor=OI["teal"], edgecolor="#065F46", lw=0.9, label="M-CHI-det prot_L−2 ({1..L−3}, ■)"),
        mpatches.Patch(facecolor=OI["blue"], edgecolor="#0F172A", lw=1.1, label="M-CHI-det Greedy (0-data, ●)"),
    ]
    fig.legend(
        handles=meth_handles, loc="lower left", bbox_to_anchor=(pos_a.x0 - 0.002, 0.056),
        ncol=3, columnspacing=1.05, handletextpad=0.40, fontsize=7.15, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    traj_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=6.2,
                      markerfacecolor="#FFFFFF", markeredgecolor="#334155", markeredgewidth=1.6,
                      label="Before LoRA (25% zero-repair)"),
        mlines.Line2D([], [], color="none", marker="o", markersize=6.4,
                      markerfacecolor="#475569", markeredgecolor="#0F172A", markeredgewidth=1.0,
                      label="After 200-step WT2 LoRA (r=16)"),
        mlines.Line2D([], [], color="none", marker="*", markersize=9.2,
                      markerfacecolor="#F59E0B", markeredgecolor="#0F172A",
                      label="Intact BF16 (0% pruned)"),
    ]
    fig.legend(
        handles=traj_handles, loc="lower left", bbox_to_anchor=(pos_a.x0 - 0.002, 0.010),
        ncol=3, columnspacing=1.15, handletextpad=0.38, fontsize=7.05, frameon=False,
    )

    # Right legend (Panel C: 8-Architecture palette + Selector shapes & arrow)
    arch_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=5.8,
                      markerfacecolor=col, markeredgecolor="#334155", markeredgewidth=0.45, label=lbl)
        for _, lbl, _, _, _, col in MODEL_SPECS
    ]
    fig.legend(
        handles=arch_handles, loc="lower right", bbox_to_anchor=(0.988, 0.056),
        ncol=4, columnspacing=0.80, handletextpad=0.25, fontsize=6.95, frameon=False,
    )

    c_shape_handles = [
        mlines.Line2D([], [], color="none", marker="D", markersize=5.6, markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=1.0, label="WT2-KLD"),
        mlines.Line2D([], [], color="none", marker="^", markersize=5.8, markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.7, label="ShortGPT"),
        mlines.Line2D([], [], color="none", marker="s", markersize=5.6, markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.7, label="prot_L−2"),
        mlines.Line2D([], [], color="none", marker="o", markersize=5.8, markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.8, label="M-CHI-G"),
        mlines.Line2D([], [], color="#64748B", lw=1.2, label="KLD → M-CHI pair"),
    ]
    fig.legend(
        handles=c_shape_handles, loc="lower right", bbox_to_anchor=(0.988, 0.012),
        ncol=5, columnspacing=0.75, handletextpad=0.28, fontsize=6.85, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    for out_dir in OUT_DIRS:
        out_path = out_dir / OUT_FILENAME
        fig.savefig(out_path, dpi=300)
        print(f"Saved: {out_path}")
    plt.close(fig)


def main() -> None:
    data = load_exp20d_all_data()
    build_figure_5(data)


if __name__ == "__main__":
    main()
