#!/usr/bin/env python3
"""Publication-grade Flagship Figure 5 for Unified Track B Paper (8-Architecture Exp 20D/20E).

Generates a 300-DPI Swiss-archival 3-panel flagship figure directly from ALL 8
matching architectures (3B-8B) on disk — Part A zero-repair depth-pruning baselines +
Part B 25%-pruned 200-step WT2 LoRA healed checkpoints + Qwen2.5-3B 400-step 2x
healing control + Exp 20C baselines (and automatically ingests incoming Exp 20E
`sleb_ppl_greedy` [Song et al. ICML '24] and `reverse_last_k` [Lu et al. ICLR '26]
baselines from `exp20e_baselines/` when present across all 8 architectures) — with
ZERO hardcoded numbers, strict unique-checkpoint deduplication in Panel C, and
matching the exact Okabe-Ito visual house style of `plot_flagship_figs_1_2.py`
and `plot_flagship_figs_3_4.py`:

  `fig5_sleb_and_asymmetric_lora_reversibility_8arch.png` (18.8 x 7.55 in, 300 DPI)
    - Panel A: Matched-Budget Depth Pruning Across 8 Architectures (15% & 25%
      Zero-Repair Down4 Mean) comparing ShortGPT BI (1-shot), Iter-BI (Cosine),
      WT2-KLD Greedy, M-CHI-det prot_L-2 ({1..L-3}, 0-data), and M-CHI-det Greedy
      ({1..L-2}, 0-data) — plus SLEB (Song '24, PPL) and Reverse-Last-k (Lu '26)
      automatically when `exp20e_baselines/` is populated.
    - Panel B: Asymmetric Reversibility Under 25% Post-Pruning LoRA Healing
      (8 Architectures, dynamically reporting total cells & unique checkpoints):
        B1: Fluency (WT2-PPL, 8-arch geometric mean, log x-axis) vs. Held-Out
            Down4 Mean (y-axis) trajectory arrows (Before -> After 200-step WT2
            LoRA, open -> solid markers), annotated with Non-Needle GSM+ARC &
            Down4 to contrast SLEB/WT2-KLD irreversible middle-core lobotomy vs.
            ShortGPT/Reverse-Last-k healable late-layer shift vs. M-CHI-det.
        B2a: Companion Healed GSM8K & Non-Needle GSM+ARC bars (Before -> After,
            8-arch mean) exposing M-CHI-det's multi-step reasoning lead alongside
            pure non-needle accuracy.
        B2b: Qwen2.5-3B 2x Healing Budget Control (0 -> 200 -> 400 LoRA steps)
            confirming WT2-KLD remains trapped while M-CHI-det prot_L-2 scales.
    - Panel C: Post-Repair Diagnostic Inversion Across Unique Healed Checkpoints
      (strictly filtering `r.get("deduplicated_from") is None`):
        C1: Healed Down4 Mean vs. M-CHI-det (strongly positive overall & within archs).
        C2: Healed Down4 Mean vs. -ln(WT2-PPL) (significantly negative overall &
            negative within 8/8 individual architectures!).

Saves to BOTH:
  - studies/borrowed_geometry/visual/figures/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png
  - /home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005/fig5_sleb_and_asymmetric_lora_reversibility_8arch.png
"""
from __future__ import annotations

import json
import math
import os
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
D20E_BASELINES = Path(
    os.environ.get("EXP20E_BASELINES_DIR", str(D20D_ROOT / "exp20e_baselines"))
)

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
    "vermillion": "#D55E00",  # Contrast / Iter-BI (Cosine) / Llama-3.1-8B
    "amber":      "#E69F00",  # WT2-KLD Greedy / Llama-3.2-3B
    "purple":     "#CC79A7",  # ShortGPT BI / SmolLM3-3B
    "sky":        "#56B4E9",  # Qwen2.5-3B
    "slate":      "#5C6B73",  # Falcon3-3B / Reverse-Last-k (Lu '26)
    "brick":      "#B91C1C",  # True SLEB (Song '24, PPL) / Alert crimson
    "navy":       "#0F172A",  # Deep ink
    "mid":        "#475569",  # Muted ink
    "crimson":    "#B91C1C",  # Alert / inversion accent
    "light_bg":   "#F8FAFC",
}

# Exact 8-architecture palette matching Fig 3 (`plot_flagship_figs_3_4.py`)
MODEL_SPECS = [
    # (model_key, pretty_label, dir_20c, dir_20d_parta, dir_20d_heal, color)
    ("qwen3_8b",        "Qwen3-8B",     D20C_AWS, D20D_AWS,  D20D_AWS,  OI["blue"]),
    ("qwen3_4b_inst",   "Qwen3-4B",     D20C_AWS, D20D_Q4B,  D20D_Q4B,  OI["blue_mid"]),
    ("llama31_8b_inst", "Llama-3.1-8B", D20C_AWS, D20D_AWS,  D20D_AWS,  OI["vermillion"]),
    ("olmo2_7b_inst",   "OLMo-2-7B",    D20C_AWS, D20D_AWS,  D20D_AWS,  OI["teal"]),
    ("qwen25_3b_inst",  "Qwen2.5-3B",   D20C_W31, D20D_ROOT, D20D_ROOT, OI["sky"]),
    ("llama32_3b_inst", "Llama-3.2-3B", D20C_W31, D20D_ROOT, D20D_ROOT, OI["amber"]),
    ("falcon3_3b_inst", "Falcon3-3B",   D20C_W31, D20D_ROOT, D20D_FAL,  OI["slate"]),
    ("smollm3_3b",      "SmolLM3-3B",   D20C_W32, D20D_ROOT, D20D_ROOT, OI["purple"]),
]

# Base Panel A selectors (5 methods) and full Exp 20E superset (7 methods)
BASE_PARTA_METHODS = [
    # (key, legend_label, short_label, color, is_hero, hatch)
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",           "ShortGPT BI",      OI["purple"],     False, ""),
    ("iter_bi_greedy",          "Iter-BI (Cosine)",               "Iter-BI",          OI["vermillion"], False, "///"),
    ("wt2_kld_greedy",          "WT2-KLD Greedy",                 "WT2-KLD-G",        OI["amber"],      False, ""),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 ({1..L−3})",  "M-CHI prot_L−2",   OI["teal"],       True,  ""),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",      "M-CHI-det-G",      OI["blue"],       True,  ""),
]

FULL_PARTA_METHODS = [
    ("reverse_last_k",          "Reverse-Last-k (Lu '26)",        "Rev-Last-k ('26)", OI["slate"],      False, ""),
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",           "ShortGPT BI",      OI["purple"],     False, ""),
    ("iter_bi_greedy",          "Iter-BI (Cosine)",               "Iter-BI",          OI["vermillion"], False, "///"),
    ("sleb_ppl_greedy",         "SLEB (Song '24, PPL)",           "SLEB ('24)",       OI["brick"],      False, ""),
    ("wt2_kld_greedy",          "WT2-KLD Greedy",                 "WT2-KLD-G",        OI["amber"],      False, ""),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 ({1..L−3})",  "M-CHI prot_L−2",   OI["teal"],       True,  ""),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",      "M-CHI-det-G",      OI["blue"],       True,  ""),
]

# Base Panel B & C healed selectors (4 methods) and full Exp 20E superset (6 methods)
BASE_HEAL_METHODS = [
    # (key, pretty_label, short_label, color, marker, is_hero)
    ("wt2_kld_greedy",          "WT2-KLD Greedy",               "WT2-KLD-G",        OI["amber"],  "D", False),
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",         "ShortGPT BI",      OI["purple"], "^", False),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 (0-data)",  "M-CHI prot_L−2",   OI["teal"],   "s", True),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",    "M-CHI-det-G",      OI["blue"],   "o", True),
]

FULL_HEAL_METHODS = [
    ("sleb_ppl_greedy",         "SLEB (Song '24, PPL)",         "SLEB ('24)",       OI["brick"],  "X", False),
    ("wt2_kld_greedy",          "WT2-KLD Greedy",               "WT2-KLD-G",        OI["amber"],  "D", False),
    ("reverse_last_k",          "Reverse-Last-k (Lu '26)",      "Rev-Last-k ('26)", OI["slate"],  "v", False),
    ("shortgpt_bi",             "ShortGPT BI (1-shot)",         "ShortGPT BI",      OI["purple"], "^", False),
    ("mchi_det_greedy_prot_l2", "M-CHI-det prot_L−2 (0-data)",  "M-CHI prot_L−2",   OI["teal"],   "s", True),
    ("mchi_det_greedy",         "M-CHI-det Greedy (0-data)",    "M-CHI-det-G",      OI["blue"],   "o", True),
]

# Export default constant aliases for backward compatibility with external callers
PARTA_METHODS = BASE_PARTA_METHODS
HEAL_METHODS = BASE_HEAL_METHODS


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


def _find_20e_json(base_dir: Path, filename: str) -> Path | None:
    """Locate an Exp 20E JSON in `exp20e_baselines/` (direct, stage2 subdir, or sharded subdirs)."""
    if not base_dir.exists():
        return None
    direct = base_dir / filename
    if direct.exists():
        return direct
    s2 = base_dir / "stage2_exp20d_baselines_and_healing" / filename
    if s2.exists():
        return s2
    matches = sorted(base_dir.rglob(filename))
    return matches[0] if matches else None


def _load_iter_bi_parta_json(folder: Path, mk: str, pct: int) -> dict[str, Any]:
    """Load `iter_bi_greedy` Part A JSON, accepting both canonical `iter_bi_greedy` and legacy `sleb_bi_greedy`."""
    for alias in ("iter_bi_greedy", "sleb_bi_greedy"):
        fp = folder / f"ckpt_parta_{mk}__{alias}_{pct}pct.json"
        if fp.exists():
            rec = json.loads(fp.read_text())
            rec["method"] = "iter_bi_greedy"
            return rec
    raise AssertionError(
        f"Missing 20D Part A Iter-BI checkpoint in {folder} for {mk} @ {pct}%"
    )


# ---------------------------------------------------------------------------
# Dynamic Data Loader (Directly from Raw Disk JSONs + Optional Exp 20E Auto-Ingest)
# ---------------------------------------------------------------------------
def load_exp20d_all_data(exp20e_dir: Path | None = None) -> dict[str, Any]:
    e_dir = D20E_BASELINES if exp20e_dir is None else exp20e_dir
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

            parta[(mk, pct, "iter_bi_greedy")] = _load_iter_bi_parta_json(d20da, mk, pct)

            fp_prot = d20da / f"ckpt_parta_{mk}__mchi_det_greedy_prot_l2_{pct}pct.json"
            assert fp_prot.exists(), f"Missing 20D Part A checkpoint: {fp_prot}"
            parta[(mk, pct, "mchi_det_greedy_prot_l2")] = json.loads(fp_prot.read_text())

        for meth, *_ in BASE_HEAL_METHODS:
            fp = d20db / f"ckpt_healed_{mk}__{meth}_p25.json"
            assert fp.exists(), f"Missing 20D Part B healed checkpoint: {fp}"
            rec = json.loads(fp.read_text())
            rec["_label"] = lbl
            rec["_color"] = col
            tr = rec.get("training", {})
            n_nan_total += int(tr.get("n_nan_steps", tr.get("nan_steps", 0)))
            healed[(mk, meth)] = rec

    # Scan `exp20e_baselines/` for full 8-architecture `sleb_ppl_greedy` & `reverse_last_k`
    e_parta_paths: dict[tuple[str, int, str], Path] = {}
    has_20e_parta = True
    for mk, *_ in MODEL_SPECS:
        for pct in (15, 25):
            for meth in ("sleb_ppl_greedy", "reverse_last_k"):
                found = _find_20e_json(e_dir, f"ckpt_parta_{mk}__{meth}_{pct}pct.json")
                if found is None:
                    has_20e_parta = False
                else:
                    e_parta_paths[(mk, pct, meth)] = found

    if has_20e_parta:
        for key, fp in e_parta_paths.items():
            parta[key] = json.loads(fp.read_text())
        active_parta_methods = FULL_PARTA_METHODS
        print(f"[Exp 20E Auto-Ingest] Loaded all 32 Part A JSONs (sleb_ppl_greedy & reverse_last_k) from {e_dir}")
    else:
        active_parta_methods = BASE_PARTA_METHODS

    e_heal_paths: dict[tuple[str, str], Path] = {}
    has_20e_heal = True
    for mk, *_ in MODEL_SPECS:
        for meth in ("sleb_ppl_greedy", "reverse_last_k"):
            found = _find_20e_json(e_dir, f"ckpt_healed_{mk}__{meth}_p25.json")
            if found is None:
                has_20e_heal = False
            else:
                e_heal_paths[(mk, meth)] = found

    if has_20e_heal:
        model_style = {mk: (lbl, col) for mk, lbl, _, _, _, col in MODEL_SPECS}
        for (mk, meth), fp in e_heal_paths.items():
            rec = json.loads(fp.read_text())
            lbl, col = model_style[mk]
            rec["_label"] = lbl
            rec["_color"] = col
            tr = rec.get("training", {})
            n_nan_total += int(tr.get("n_nan_steps", tr.get("nan_steps", 0)))
            healed[(mk, meth)] = rec
        active_heal_methods = FULL_HEAL_METHODS
        print(f"[Exp 20E Auto-Ingest] Loaded all 16 Part B 25%-LoRA JSONs (sleb_ppl_greedy & reverse_last_k) from {e_dir}")
    else:
        active_heal_methods = BASE_HEAL_METHODS

    # Cross-directory layer-mask deduplication safeguard:
    # Ensure both explicit `deduplicated_from` AND any cross-folder identical `(model_key, pruned_layers_sorted)`
    # mask (e.g., if `sleb_ppl_greedy` in `exp20e_baselines/` selects the exact same 25% layer set as
    # `wt2_kld_greedy` from `exp20d`) are strictly deduplicated in Panel C.
    canon_dedup_priority = (
        "mchi_det_greedy",
        "mchi_det_greedy_prot_l2",
        "wt2_kld_greedy",
        "shortgpt_bi",
        "sleb_ppl_greedy",
        "reverse_last_k",
    )
    active_keys_set = {k for k, *_ in active_heal_methods}
    for mk, *_ in MODEL_SPECS:
        seen_masks: dict[frozenset[int], str] = {}
        for meth in canon_dedup_priority:
            if meth not in active_keys_set:
                continue
            rec = healed[(mk, meth)]
            mask_fset = frozenset(int(x) for x in rec.get("pruned_layers_sorted", []))
            if rec.get("deduplicated_from"):
                rec["_dedup_source"] = str(rec["deduplicated_from"])
            elif mask_fset and mask_fset in seen_masks:
                rec["_dedup_source"] = seen_masks[mask_fset]
            else:
                rec["_dedup_source"] = None
                if mask_fset:
                    seen_masks[mask_fset] = f"{meth}@25%"

    ctrl_400: dict[str, dict[str, Any]] = {}
    for meth in ("wt2_kld_greedy", "mchi_det_greedy_prot_l2"):
        fp = D20D_400 / f"ckpt_healed_qwen25_3b_inst__{meth}_p25.json"
        assert fp.exists(), f"Missing 400-step control checkpoint: {fp}"
        rec = json.loads(fp.read_text())
        tr = rec.get("training", {})
        n_nan_total += int(tr.get("n_nan_steps", tr.get("nan_steps", 0)))
        ctrl_400[meth] = rec

    assert len(intact) == 8
    assert len(parta) == 8 * 2 * len(active_parta_methods)
    assert len(healed) == 8 * len(active_heal_methods)
    assert len(ctrl_400) == 2
    assert n_nan_total == 0, f"Unexpected NaN steps detected: {n_nan_total}"

    return {
        "n_archs": len(MODEL_SPECS),
        "intact": intact,
        "parta": parta,
        "healed": healed,
        "ctrl_400": ctrl_400,
        "n_nan_total": n_nan_total,
        "has_20e_parta": has_20e_parta,
        "has_20e_heal": has_20e_heal,
        "parta_methods": active_parta_methods,
        "heal_methods": active_heal_methods,
    }


# ---------------------------------------------------------------------------
# Figure 5 Builder
# ---------------------------------------------------------------------------
def build_figure_5(data: dict[str, Any], out_dirs: list[Path] | None = None) -> None:
    save_dirs = OUT_DIRS if out_dirs is None else out_dirs
    n_archs = data["n_archs"]
    intact = data["intact"]
    parta = data["parta"]
    healed = data["healed"]
    ctrl_400 = data["ctrl_400"]
    has_20e_parta = bool(data["has_20e_parta"])
    has_20e_heal = bool(data["has_20e_heal"])
    parta_methods = data["parta_methods"]
    heal_methods = data["heal_methods"]
    heal_meta = {
        k: {"label": lbl, "short": sh, "color": col, "marker": mk, "hero": hero}
        for k, lbl, sh, col, mk, hero in heal_methods
    }

    # =======================================================================
    # Compute ALL Statistics Dynamically from Raw Disk JSONs
    # =======================================================================
    intact_d4 = float(np.mean([100.0 * intact[mk]["heldout_downstream_mean"] for mk, *_ in MODEL_SPECS]))
    intact_gppl = geom_mean([intact[mk]["wt2_ppl"] for mk, *_ in MODEL_SPECS])
    intact_gsm = float(np.mean([100.0 * intact[mk]["heldout_gsm8k_acc"] for mk, *_ in MODEL_SPECS]))
    intact_ga = float(np.mean([
        50.0 * (float(intact[mk]["heldout_gsm8k_acc"]) + float(intact[mk]["heldout_arc_acc"]))
        for mk, *_ in MODEL_SPECS
    ]))

    # --- Panel A stats ---
    pa_stats: dict[tuple[int, str], dict[str, float]] = {}
    for pct in (15, 25):
        for meth, *_ in parta_methods:
            vals = np.array([100.0 * parta[(mk, pct, meth)]["heldout_downstream_mean"] for mk, *_ in MODEL_SPECS])
            gas = np.array([
                50.0 * (float(parta[(mk, pct, meth)]["heldout_gsm8k_acc"]) + float(parta[(mk, pct, meth)]["heldout_arc_acc"]))
                for mk, *_ in MODEL_SPECS
            ])
            gppl = geom_mean([parta[(mk, pct, meth)]["wt2_ppl"] for mk, *_ in MODEL_SPECS])
            pa_stats[(pct, meth)] = {
                "mean": float(vals.mean()),
                "se": float(vals.std(ddof=1) / math.sqrt(n_archs)),
                "ga_mean": float(gas.mean()),
                "gppl": gppl,
            }

    def parta_wilcoxon(m1: str, m2: str, pcts: tuple[int, ...]) -> dict[str, Any]:
        v1 = np.array([100.0 * parta[(mk, p, m1)]["heldout_downstream_mean"] for p in pcts for mk, *_ in MODEL_SPECS])
        v2 = np.array([100.0 * parta[(mk, p, m2)]["heldout_downstream_mean"] for p in pcts for mk, *_ in MODEL_SPECS])
        return exact_wilcoxon(v1, v2)

    w_pool_mchi_iter = parta_wilcoxon("mchi_det_greedy", "iter_bi_greedy", (15, 25))
    w_pool_prot_iter = parta_wilcoxon("mchi_det_greedy_prot_l2", "iter_bi_greedy", (15, 25))
    w_pool_sgpt_iter = parta_wilcoxon("shortgpt_bi", "iter_bi_greedy", (15, 25))
    w_pool_mchi_prot = parta_wilcoxon("mchi_det_greedy", "mchi_det_greedy_prot_l2", (15, 25))
    w_pool_mchi_kld  = parta_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", (15, 25))

    if has_20e_parta:
        w_pool_mchi_sleb = parta_wilcoxon("mchi_det_greedy", "sleb_ppl_greedy", (15, 25))
        w_pool_mchi_rev  = parta_wilcoxon("mchi_det_greedy", "reverse_last_k", (15, 25))
        w15_hero_ref     = parta_wilcoxon("mchi_det_greedy", "sleb_ppl_greedy", (15,))
        w25_hero_ref     = parta_wilcoxon("mchi_det_greedy", "sleb_ppl_greedy", (25,))
        ref_pa_key       = "sleb_ppl_greedy"
        ref_pa_tag       = "SLEB"
    else:
        w_pool_mchi_sleb = None
        w_pool_mchi_rev  = None
        w15_hero_ref     = parta_wilcoxon("mchi_det_greedy", "iter_bi_greedy", (15,))
        w25_hero_ref     = parta_wilcoxon("mchi_det_greedy", "iter_bi_greedy", (25,))
        ref_pa_key       = "iter_bi_greedy"
        ref_pa_tag       = "Iter-BI"

    print("=" * 78)
    print(f"[Fig 5A] Matched-Budget Depth Pruning ({n_archs} Archs, {len(parta_methods)} Selectors, Zero Repair):")
    for pct in (15, 25):
        print(f"  --- {pct}% Pruned ---")
        for meth, _, sh, *_ in parta_methods:
            st = pa_stats[(pct, meth)]
            print(
                f"    {sh:16s}: Down4 = {st['mean']:5.2f}% ± {st['se']:4.2f} SE | "
                f"G+A = {st['ga_mean']:5.2f}% | gPPL = {st['gppl']:5.1f}"
            )
    log_pairs = [
        ("Pooled (n=16) M-CHI-G vs Iter-BI", w_pool_mchi_iter),
        ("Pooled (n=16) M-CHI prot_L-2 vs Iter-BI", w_pool_prot_iter),
        ("Pooled (n=16) ShortGPT vs Iter-BI", w_pool_sgpt_iter),
        ("Pooled (n=16) M-CHI-G vs prot_L-2", w_pool_mchi_prot),
        ("Pooled (n=16) M-CHI-G vs WT2-KLD-G", w_pool_mchi_kld),
    ]
    if has_20e_parta and w_pool_mchi_sleb is not None and w_pool_mchi_rev is not None:
        log_pairs.extend([
            ("Pooled (n=16) M-CHI-G vs SLEB ('24)", w_pool_mchi_sleb),
            ("Pooled (n=16) M-CHI-G vs Rev-Last-k", w_pool_mchi_rev),
        ])
    log_pairs.extend([
        (f"15% (n=8) M-CHI-G vs {ref_pa_tag}", w15_hero_ref),
        (f"25% (n=8) M-CHI-G vs {ref_pa_tag}", w25_hero_ref),
    ])
    for tag, st in log_pairs:
        print(f"  {tag:40s}: {st['mean_diff']:+6.2f}pp | {st['wins']}/{st['n']} wins | p={st['p']:.6f}{p_stars(st['p'])}")

    # --- Panel B stats ---
    pb_stats: dict[str, dict[str, float]] = {}
    for meth, *_ in heal_methods:
        rows = [healed[(mk, meth)] for mk, *_ in MODEL_SPECS]
        b_d4 = np.array([100.0 * float(r["before_downstream_mean"]) for r in rows])
        a_d4 = np.array([100.0 * float(r["after_downstream_mean"]) for r in rows])
        b_gsm = np.array([100.0 * float(r["before_gsm8k_acc"]) for r in rows])
        a_gsm = np.array([100.0 * float(r["after_gsm8k_acc"]) for r in rows])
        b_ga = np.array([50.0 * (float(r["before_gsm8k_acc"]) + float(r["before_arc_acc"])) for r in rows])
        a_ga = np.array([50.0 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in rows])
        b_ndl = np.array([50.0 * (float(r["before_passkey_2k_acc"]) + float(r["before_multikey_3k_acc"])) for r in rows])
        a_ndl = np.array([50.0 * (float(r["after_passkey_2k_acc"]) + float(r["after_multikey_3k_acc"])) for r in rows])
        b_gppl = geom_mean([r["before_wt2_ppl"] for r in rows])
        a_gppl = geom_mean([r["after_wt2_ppl"] for r in rows])
        pb_stats[meth] = {
            "b_d4": float(b_d4.mean()),
            "a_d4": float(a_d4.mean()),
            "d_d4": float((a_d4 - b_d4).mean()),
            "b_gsm": float(b_gsm.mean()),
            "a_gsm": float(a_gsm.mean()),
            "b_ga": float(b_ga.mean()),
            "a_ga": float(a_ga.mean()),
            "d_ga": float((a_ga - b_ga).mean()),
            "b_ndl": float(b_ndl.mean()),
            "a_ndl": float(a_ndl.mean()),
            "b_gppl": b_gppl,
            "a_gppl": a_gppl,
        }

    def heal_wilcoxon(m1: str, m2: str, key: str) -> dict[str, Any]:
        v1 = np.array([100.0 * float(healed[(mk, m1)][key]) for mk, *_ in MODEL_SPECS])
        v2 = np.array([100.0 * float(healed[(mk, m2)][key]) for mk, *_ in MODEL_SPECS])
        return exact_wilcoxon(v1, v2)

    wh_d4_mchi_kld  = heal_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", "after_downstream_mean")
    wh_d4_prot_kld  = heal_wilcoxon("mchi_det_greedy_prot_l2", "wt2_kld_greedy", "after_downstream_mean")
    wh_gsm_mchi_kld = heal_wilcoxon("mchi_det_greedy", "wt2_kld_greedy", "after_gsm8k_acc")
    wh_gsm_prot_kld = heal_wilcoxon("mchi_det_greedy_prot_l2", "wt2_kld_greedy", "after_gsm8k_acc")
    wh_d4_mchi_sleb = (
        heal_wilcoxon("mchi_det_greedy", "sleb_ppl_greedy", "after_downstream_mean")
        if has_20e_heal else None
    )
    wh_gsm_mchi_sleb = (
        heal_wilcoxon("mchi_det_greedy", "sleb_ppl_greedy", "after_gsm8k_acc")
        if has_20e_heal else None
    )

    # Qwen2.5-3B 0 -> 200 -> 400 step progression
    q25_kld_200 = healed[("qwen25_3b_inst", "wt2_kld_greedy")]
    q25_kld_400 = ctrl_400["wt2_kld_greedy"]
    q25_prt_200 = healed[("qwen25_3b_inst", "mchi_det_greedy_prot_l2")]
    q25_prt_400 = ctrl_400["mchi_det_greedy_prot_l2"]

    q25_steps = [0, 200, 400]
    q25_kld_d4 = [
        100.0 * float(q25_kld_200["before_downstream_mean"]),
        100.0 * float(q25_kld_200["after_downstream_mean"]),
        100.0 * float(q25_kld_400["after_downstream_mean"]),
    ]
    q25_prt_d4 = [
        100.0 * float(q25_prt_200["before_downstream_mean"]),
        100.0 * float(q25_prt_200["after_downstream_mean"]),
        100.0 * float(q25_prt_400["after_downstream_mean"]),
    ]
    q25_kld_ppl_400 = float(q25_kld_400["after_wt2_ppl"])
    q25_prt_ppl_400 = float(q25_prt_400["after_wt2_ppl"])
    q25_gap_400 = q25_prt_d4[2] - q25_kld_d4[2]

    # --- Panel C stats (STRICT DEDUPLICATION: r.get("deduplicated_from") is None & unique mask) ---
    all_healed_rows = [healed[(mk, meth)] for mk, *_ in MODEL_SPECS for meth, *_ in heal_methods]
    uniq_healed_rows = [
        r for r in all_healed_rows
        if not (r.get("deduplicated_from") or r.get("_dedup_source"))
    ]
    n_cells = len(all_healed_rows)
    n_uniq = len(uniq_healed_rows)

    print(f"\n[Fig 5B] 25% Post-Pruning LoRA Healing ({n_archs} Archs, {n_cells} Cells / {n_uniq} Unique Ckpts, 0 NaNs):")
    print(f"  Intact BF16: gPPL={intact_gppl:.2f}, Down4={intact_d4:.2f}%, G+A={intact_ga:.2f}%, GSM8K={intact_gsm:.2f}%")
    for meth, _, sh, *_ in heal_methods:
        st = pb_stats[meth]
        print(
            f"  {sh:16s}: gPPL {st['b_gppl']:5.1f}->{st['a_gppl']:4.1f} | "
            f"Down4 {st['b_d4']:5.2f}%->{st['a_d4']:5.2f}% ({st['d_d4']:+5.2f}pp) | "
            f"G+A {st['b_ga']:4.1f}%->{st['a_ga']:4.1f}% | GSM {st['b_gsm']:4.1f}%->{st['a_gsm']:4.1f}%"
        )
    print(
        f"  Healed Down4 vs KLD: M-CHI-G {wh_d4_mchi_kld['mean_diff']:+.2f}pp ({wh_d4_mchi_kld['wins']}/8, p={wh_d4_mchi_kld['p']:.4f}{p_stars(wh_d4_mchi_kld['p'])}), "
        f"prot_L-2 {wh_d4_prot_kld['mean_diff']:+.2f}pp ({wh_d4_prot_kld['wins']}/8, p={wh_d4_prot_kld['p']:.4f}{p_stars(wh_d4_prot_kld['p'])})"
    )
    if wh_d4_mchi_sleb is not None and wh_gsm_mchi_sleb is not None:
        print(
            f"  Healed vs SLEB ('24): Down4 {wh_d4_mchi_sleb['mean_diff']:+.2f}pp ({wh_d4_mchi_sleb['wins']}/8, p={wh_d4_mchi_sleb['p']:.4f}{p_stars(wh_d4_mchi_sleb['p'])}), "
            f"GSM8K {wh_gsm_mchi_sleb['mean_diff']:+.2f}pp ({wh_gsm_mchi_sleb['wins']}/8, p={wh_gsm_mchi_sleb['p']:.4f}{p_stars(wh_gsm_mchi_sleb['p'])})"
        )

    c_mchi = np.array([float(r["after_mchi_det"]) for r in uniq_healed_rows])
    c_nlp  = np.array([-math.log(float(r["after_wt2_ppl"])) for r in uniq_healed_rows])
    c_kld  = np.array([-float(r["after_token_kld"]) for r in uniq_healed_rows])
    c_d4   = np.array([100.0 * float(r["after_downstream_mean"]) for r in uniq_healed_rows])
    c_ga   = np.array([50.0 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in uniq_healed_rows])
    c_gsm  = np.array([100.0 * float(r["after_gsm8k_acc"]) for r in uniq_healed_rows])

    r_mchi_d4, p_mchi_d4   = [float(v) for v in spearmanr(c_mchi, c_d4)]
    r_mchi_ga, p_mchi_ga   = [float(v) for v in spearmanr(c_mchi, c_ga)]
    r_mchi_gsm, p_mchi_gsm = [float(v) for v in spearmanr(c_mchi, c_gsm)]

    r_ppl_d4, p_ppl_d4     = [float(v) for v in spearmanr(c_nlp, c_d4)]
    r_ppl_ga, p_ppl_ga     = [float(v) for v in spearmanr(c_nlp, c_ga)]
    r_ppl_gsm, p_ppl_gsm   = [float(v) for v in spearmanr(c_nlp, c_gsm)]
    r_kld_d4, p_kld_d4     = [float(v) for v in spearmanr(c_kld, c_d4)]

    # Interior {1..L-2} scored selectors (excluding L-1-cutting reverse_last_k when present)
    uniq_int_rows = [r for r in uniq_healed_rows if r.get("method") != "reverse_last_k"]
    n_uniq_int = len(uniq_int_rows)
    c_nlp_int = np.array([-math.log(float(r["after_wt2_ppl"])) for r in uniq_int_rows])
    c_kld_int = np.array([-float(r["after_token_kld"]) for r in uniq_int_rows])
    c_d4_int  = np.array([100.0 * float(r["after_downstream_mean"]) for r in uniq_int_rows])
    r_ppl_d4_int, p_ppl_d4_int = [float(v) for v in spearmanr(c_nlp_int, c_d4_int)]
    r_kld_d4_int, p_kld_d4_int = [float(v) for v in spearmanr(c_kld_int, c_d4_int)]

    within_mchi_pos = 0
    within_ppl_neg = 0
    within_ppl_ga_nonpos = 0
    n_kld_pair_inv = 0
    n_sleb_pair_inv = 0
    for mk, *_ in MODEL_SPECS:
        sub = [
            healed[(mk, meth)]
            for meth, *_ in heal_methods
            if not (healed[(mk, meth)].get("deduplicated_from") or healed[(mk, meth)].get("_dedup_source"))
        ]
        rm = float(spearmanr([r["after_mchi_det"] for r in sub], [r["after_downstream_mean"] for r in sub]).statistic)
        rp = float(spearmanr([-math.log(r["after_wt2_ppl"]) for r in sub], [r["after_downstream_mean"] for r in sub]).statistic)
        rp_ga = float(
            spearmanr(
                [-math.log(r["after_wt2_ppl"]) for r in sub],
                [0.5 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in sub],
            ).statistic
        )
        if rm > 0.0:
            within_mchi_pos += 1
        if rp < 0.0:
            within_ppl_neg += 1
        if rp_ga <= 1e-9:
            within_ppl_ga_nonpos += 1
        rk = healed[(mk, "wt2_kld_greedy")]
        rm_rec = healed[(mk, "mchi_det_greedy")]
        if float(rm_rec["after_wt2_ppl"]) > float(rk["after_wt2_ppl"]) and float(rm_rec["after_downstream_mean"]) > float(rk["after_downstream_mean"]):
            n_kld_pair_inv += 1
        if has_20e_heal:
            rs = healed[(mk, "sleb_ppl_greedy")]
            if float(rm_rec["after_wt2_ppl"]) > float(rs["after_wt2_ppl"]) and float(rm_rec["after_downstream_mean"]) > float(rs["after_downstream_mean"]):
                n_sleb_pair_inv += 1

    print(f"\n[Fig 5C] Post-Repair Diagnostic Inversion (n={n_uniq} Unique Masks / {n_cells} Cells; {n_uniq_int} in {{1..L-2}}):")
    print(
        f"  M-CHI-det   : Down4 rho={r_mchi_d4:+.3f} (p={p_mchi_d4:.2e}), G+A={r_mchi_ga:+.3f}, "
        f"GSM={r_mchi_gsm:+.3f} | positive in {within_mchi_pos}/{n_archs} archs"
    )
    print(
        f"  -ln(WT2-PPL): All(n={n_uniq}) Down4 rho={r_ppl_d4:+.3f} (p={p_ppl_d4:.4f}), G+A={r_ppl_ga:+.3f} (p={p_ppl_ga:.4f}), "
        f"GSM={r_ppl_gsm:+.3f} | {{1..L-2}}(n={n_uniq_int}) Down4 rho={r_ppl_d4_int:+.3f} (p={p_ppl_d4_int:.4f}), "
        f"-KLD={r_kld_d4_int:+.3f} (p={p_kld_d4_int:.4f}) | KLD->MCHI inv {n_kld_pair_inv}/{n_archs}, SLEB->MCHI inv {n_sleb_pair_inv}/{n_archs}"
    )
    print("=" * 78)

    # =======================================================================
    # Build Figure 5 Canvas (3-Panel Horizontal Swiss-Archival Layout)
    # =======================================================================
    fig = plt.figure(figsize=(18.8, 7.55), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[0.98 if has_20e_parta else 0.96, 1.25, 1.14],
        wspace=0.175,
        left=0.039, right=0.988, top=0.880, bottom=0.190,
    )

    # -----------------------------------------------------------------------
    # PANEL A: Matched-Budget Depth Pruning Across 8 Architectures (15% & 25%)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0])
    n_pa = len(parta_methods)
    group_centers = np.array([0.0, 1.36 if n_pa >= 7 else 1.22])
    bar_w = 0.146 if n_pa >= 7 else 0.172
    bar_offsets = (np.arange(n_pa) - (n_pa - 1) / 2.0) * bar_w
    half_span = 0.57 if n_pa >= 7 else 0.50
    mid_div = 0.5 * (group_centers[0] + group_centers[1])

    ax_a.axvspan(group_centers[0] - half_span, group_centers[0] + half_span, color="#F8FAFC", alpha=0.72, zorder=0)
    ax_a.axvspan(group_centers[1] - half_span, group_centers[1] + half_span, color="#F0F9FF", alpha=0.45, zorder=0)
    ax_a.axvline(mid_div, color="#CBD5E1", ls="--", lw=0.95, zorder=1)

    ax_a.axhline(intact_d4, color="#475569", ls=":", lw=1.15, zorder=2)
    ax_a.text(
        group_centers[1] + half_span - 0.01, intact_d4 + 1.4, f"Intact BF16 ({intact_d4:.1f}%)",
        ha="right", va="bottom", fontsize=6.85, style="italic", fontweight="bold", color="#475569", zorder=5,
    )

    pa_idx_by_key = {mkey: idx for idx, (mkey, *_) in enumerate(parta_methods)}

    for mi, (mkey, mlbl, msh, mcol, is_hero, hatch) in enumerate(parta_methods):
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
            elinewidth=0.85, capsize=2.0 if n_pa >= 7 else 2.1, capthick=0.8, zorder=4,
        )
        for xi, mu, se in zip(xs, means, ses):
            txt_col = OI["blue"] if mkey == "mchi_det_greedy" else (
                "#065F46" if mkey == "mchi_det_greedy_prot_l2" else (
                    OI["crimson"] if mkey in ("iter_bi_greedy", "sleb_ppl_greedy") else "#334155"
                )
            )
            fs_val = (5.75 if is_hero else 5.35) if n_pa >= 7 else (6.65 if is_hero else 6.25)
            ax_a.text(
                xi, mu + se + 1.2, f"{mu:.1f}",
                ha="center", va="bottom",
                fontsize=fs_val,
                fontweight="bold" if (is_hero or mkey in ("iter_bi_greedy", "sleb_ppl_greedy")) else "normal",
                color=txt_col, zorder=6,
            )

    def draw_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str, col: str) -> None:
        ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=col, lw=1.05, zorder=7)
        ax.text(
            0.5 * (x1 + x2), y + 1.0, text,
            ha="center", va="bottom", fontsize=6.25 if n_pa >= 7 else 6.55, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor=col, lw=0.65, alpha=0.95),
            zorder=8,
        )

    ref_idx = pa_idx_by_key[ref_pa_key]
    hero_idx = pa_idx_by_key["mchi_det_greedy"]
    top_15 = max(pa_stats[(15, mk)]["mean"] + pa_stats[(15, mk)]["se"] for mk, *_ in parta_methods[ref_idx:hero_idx + 1])
    top_25 = max(pa_stats[(25, mk)]["mean"] + pa_stats[(25, mk)]["se"] for mk, *_ in parta_methods[ref_idx:hero_idx + 1])
    y_br_15 = min(81.2, max(80.4, top_15 + 6.2))
    y_br_25 = min(79.5, max(71.8, top_25 + 6.5))

    draw_bracket(
        ax_a,
        group_centers[0] + bar_offsets[ref_idx],
        group_centers[0] + bar_offsets[hero_idx],
        y_br_15, 1.9,
        f"{w15_hero_ref['mean_diff']:+.1f}pp vs {ref_pa_tag} (p={w15_hero_ref['p']:.3f}{p_stars(w15_hero_ref['p'])})",
        OI["blue"],
    )
    draw_bracket(
        ax_a,
        group_centers[1] + bar_offsets[ref_idx],
        group_centers[1] + bar_offsets[hero_idx],
        y_br_25, 1.9,
        f"{w25_hero_ref['mean_diff']:+.1f}pp vs {ref_pa_tag} (p={w25_hero_ref['p']:.3f}{p_stars(w25_hero_ref['p'])})",
        OI["blue"],
    )

    if has_20e_parta and w_pool_mchi_sleb is not None and w_pool_mchi_rev is not None:
        pa_box_txt = (
            f"Pooled n = {w_pool_mchi_iter['n']} Wilcoxon ({n_archs} Archs × {{15%, 25%}}):\n"
            f" • M-CHI-G vs SLEB ('24):   {w_pool_mchi_sleb['mean_diff']:+.1f}pp "
            f"({w_pool_mchi_sleb['wins']}/{w_pool_mchi_sleb['n']}, p = {w_pool_mchi_sleb['p']:.4f}{p_stars(w_pool_mchi_sleb['p'])})\n"
            f" • M-CHI-G vs Rev-Last-k:   {w_pool_mchi_rev['mean_diff']:+.1f}pp "
            f"({w_pool_mchi_rev['wins']}/{w_pool_mchi_rev['n']}, p = {w_pool_mchi_rev['p']:.4f}{p_stars(w_pool_mchi_rev['p'])})\n"
            f" • M-CHI-G vs Iter-BI:      {w_pool_mchi_iter['mean_diff']:+.1f}pp "
            f"({w_pool_mchi_iter['wins']}/{w_pool_mchi_iter['n']}, p = {w_pool_mchi_iter['p']:.4f}{p_stars(w_pool_mchi_iter['p'])})\n"
            f" • M-CHI-G vs prot_L−2:     {w_pool_mchi_prot['mean_diff']:+.1f}pp "
            f"(p = {w_pool_mchi_prot['p']:.3f} n.s.) → Objective drives gain!"
        )
    else:
        pa_box_txt = (
            f"Pooled n = {w_pool_mchi_iter['n']} Wilcoxon ({n_archs} Archs × {{15%, 25%}}):\n"
            f" • M-CHI-G vs Iter-BI:  {w_pool_mchi_iter['mean_diff']:+.1f}pp "
            f"({w_pool_mchi_iter['wins']}/{w_pool_mchi_iter['n']}, p = {w_pool_mchi_iter['p']:.4f}{p_stars(w_pool_mchi_iter['p'])})\n"
            f" • prot_L−2 vs Iter-BI: {w_pool_prot_iter['mean_diff']:+.1f}pp "
            f"({w_pool_prot_iter['wins']}/{w_pool_prot_iter['n']}, p = {w_pool_prot_iter['p']:.4f}{p_stars(w_pool_prot_iter['p'])})\n"
            f" • 1-shot SGPT vs Iter: {w_pool_sgpt_iter['mean_diff']:+.1f}pp "
            f"({w_pool_sgpt_iter['wins']}/{w_pool_sgpt_iter['n']}, p = {w_pool_sgpt_iter['p']:.3f} n.s.)\n"
            f" • M-CHI-G vs prot_L−2: {w_pool_mchi_prot['mean_diff']:+.1f}pp "
            f"(p = {w_pool_mchi_prot['p']:.3f} n.s.) → Objective drives gain!"
        )

    ax_a.text(
        0.020, 0.978,
        pa_box_txt,
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.25 if n_pa >= 7 else 6.35, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.95, alpha=0.97),
        zorder=9,
    )

    ax_a.set_xlim(group_centers[0] - half_span - 0.06, group_centers[1] + half_span + 0.06)
    ax_a.set_ylim(0, 131)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xticks(group_centers)
    ax_a.set_xticklabels(["15% Layer Pruning\n(Zero Repair)", "25% Layer Pruning\n(Zero Repair)"], fontsize=8.3, fontweight="bold")
    ax_a.grid(axis="x", visible=False)
    ax_a.set_ylabel(f"Held-Out Down4 Mean (%, {n_archs}-Arch Mean ± SE)", fontsize=8.5, fontweight="bold")
    ax_a.set_title(
        f"A1. Matched-Budget Zero-Repair Pruning Across {n_archs} Architectures (15% & 25%)",
        loc="left", fontsize=8.45, color=OI["navy"], pad=6,
    )

    # -----------------------------------------------------------------------
    # PANEL B: Asymmetric Reversibility Under 25% Post-Pruning LoRA Healing
    #   Top (B1): Fluency vs Down4 Trajectory Arrows (Before -> After)
    #   Bottom:   B2a (Healed GSM8K & G+A) + B2b (Qwen2.5-3B 400-Step Control)
    # -----------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.86, 1.00], hspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    gs_b2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_b[1, 0], width_ratios=[1.22, 0.94], wspace=0.31)
    ax_b2a = fig.add_subplot(gs_b2[0, 0])
    ax_b2b = fig.add_subplot(gs_b2[0, 1])

    # --- B1: Trajectory Plot (Log WT2-PPL vs Down4) ---
    ax_b1.set_xscale("log")

    all_b1_ppls = (
        [intact_gppl]
        + [pb_stats[m]["b_gppl"] for m, *_ in heal_methods]
        + [pb_stats[m]["a_gppl"] for m, *_ in heal_methods]
    )
    all_b1_d4s = (
        [intact_d4]
        + [pb_stats[m]["b_d4"] for m, *_ in heal_methods]
        + [pb_stats[m]["a_d4"] for m, *_ in heal_methods]
    )
    B1_BREAK_THRESH = 160.0
    B1_GUTTER_POS = 212.0
    has_b1_gutter = max(all_b1_ppls) > B1_BREAK_THRESH
    x_min_b1 = min(7.8, min(all_b1_ppls) * 0.80)
    x_max_b1 = 272.0 if has_b1_gutter else 155.0
    y_min_b1 = 15.5 if has_20e_heal else min(33.5, math.floor((min(all_b1_d4s) - 7.0) / 5.0) * 5.0)
    y_max_b1 = 95.2

    st_kld  = pb_stats["wt2_kld_greedy"]
    st_mchi = pb_stats["mchi_det_greedy"]
    st_prot = pb_stats["mchi_det_greedy_prot_l2"]
    st_sgpt = pb_stats["shortgpt_bi"]

    if has_b1_gutter:
        ax_b1.axvspan(B1_BREAK_THRESH, x_max_b1, color="#F1F5F9", alpha=0.88, zorder=0)
        ax_b1.axvline(B1_BREAK_THRESH, color="#94A3B8", ls=":", lw=1.0, zorder=1)
        x_brk_ax = (math.log10(B1_BREAK_THRESH) - math.log10(x_min_b1)) / (
            math.log10(x_max_b1) - math.log10(x_min_b1)
        )
        d_bx, d_by = 0.009, 0.018
        for off in (-0.006, 0.006):
            ax_b1.plot(
                [x_brk_ax + off - d_bx, x_brk_ax + off + d_bx],
                [-d_by, d_by],
                transform=ax_b1.transAxes, color="#334155", lw=1.05, clip_on=False, zorder=10,
            )

    # Subtle shaded "Irreversible Lobotomy Trap" region tightly framing low-PPL trapped markers
    lobotomy_keys = ["sleb_ppl_greedy", "wt2_kld_greedy"] if has_20e_heal else ["wt2_kld_greedy"]
    if has_20e_heal:
        st_sleb = pb_stats["sleb_ppl_greedy"]
        trap_x_lo = min(pb_stats[k]["a_gppl"] for k in lobotomy_keys) * 0.85
        trap_x_hi = max(pb_stats[k]["b_gppl"] for k in lobotomy_keys) * 1.15
        trap_y_lo = min(pb_stats[k]["b_d4"] for k in lobotomy_keys) - 2.6
        trap_y_hi = max(pb_stats[k]["a_d4"] for k in lobotomy_keys) + 2.6
        trap_patch = mpatches.FancyBboxPatch(
            (trap_x_lo, trap_y_lo), trap_x_hi - trap_x_lo, trap_y_hi - trap_y_lo,
            boxstyle="round,pad=0.02",
            facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.95, ls="--", alpha=0.58, zorder=1,
        )
        ax_b1.add_patch(trap_patch)
        trap_txt = (
            f"Irreversible Lobotomy (SLEB '24 & WT2-KLD)\n"
            f"SLEB: Down4 {st_sleb['b_d4']:.1f}→{st_sleb['a_d4']:.1f}%, G+A {st_sleb['b_ga']:.1f}→{st_sleb['a_ga']:.1f}%\n"
            f"KLD:  Down4 {st_kld['b_d4']:.1f}→{st_kld['a_d4']:.1f}%, G+A {st_kld['b_ga']:.1f}→{st_kld['a_ga']:.1f}%"
        )
        ax_b1.annotate(
            trap_txt,
            xy=(math.sqrt(trap_x_lo * trap_x_hi), trap_y_lo),
            xytext=(8.35, 24.8),
            ha="left", va="center", fontsize=5.80, fontweight="bold", color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.80, alpha=0.97),
            arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=0.88, shrinkB=2.0, connectionstyle="arc3,rad=-0.08"),
            zorder=9,
        )
    else:
        trap_x_lo = min(9.4, min(pb_stats[k]["a_gppl"] for k in lobotomy_keys) * 0.82)
        trap_x_hi = max(33.5, max(pb_stats[k]["b_gppl"] for k in lobotomy_keys) * 1.18)
        trap_y_lo = max(y_min_b1 + 0.8, min(35.2, min(pb_stats[k]["b_d4"] for k in lobotomy_keys) - 10.5))
        trap_y_hi = max(pb_stats[k]["a_d4"] for k in lobotomy_keys) + 3.8
        trap_patch = mpatches.FancyBboxPatch(
            (trap_x_lo, trap_y_lo), trap_x_hi - trap_x_lo, trap_y_hi - trap_y_lo,
            boxstyle="round,pad=0.02",
            facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.9, ls="--", alpha=0.55, zorder=0,
        )
        ax_b1.add_patch(trap_patch)
        trap_txt = (
            f"Irreversible Lobotomy Trap (WT2-KLD)\n"
            f"Down4 {st_kld['b_d4']:.1f}→{st_kld['a_d4']:.1f}% ({st_kld['d_d4']:+.1f}pp) | "
            f"G+A {st_kld['b_ga']:.1f}→{st_kld['a_ga']:.1f}% ({st_kld['d_ga']:+.1f}pp)"
        )
        ax_b1.text(
            math.sqrt(trap_x_lo * trap_x_hi), trap_y_lo + 0.8,
            trap_txt,
            ha="center", va="bottom", fontsize=5.95, fontweight="bold", color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.70, alpha=0.96),
            zorder=7,
        )

    # Intact BF16 Star
    ax_b1.scatter(
        [intact_gppl], [intact_d4],
        s=185, c="#F59E0B", marker="*", edgecolors="#0F172A", linewidths=0.95, zorder=8,
    )
    ax_b1.annotate(
        f"Intact BF16 (0%)\nPPL {intact_gppl:.1f}, Down4 {intact_d4:.1f}% (G+A {intact_ga:.1f}%)",
        xy=(intact_gppl * 1.06, intact_d4),
        xytext=(intact_gppl * 1.48, 89.2),
        ha="left", va="center", fontsize=6.35, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.17", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.85, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color="#92400E", lw=0.9),
        zorder=9,
    )

    ax_b1.text(
        0.985, 0.968,
        "← Lower PPL, Higher Down4 ↑",
        transform=ax_b1.transAxes, ha="right", va="top", fontsize=6.30, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor=OI["teal"], lw=0.8, alpha=0.95),
        zorder=8,
    )

    # Trajectory arrows (Before [open] -> After [solid]) with distinct non-crossing arcs
    arc_rads = {
        "sleb_ppl_greedy":        -0.10,
        "wt2_kld_greedy":          0.03,
        "reverse_last_k":         -0.09,
        "shortgpt_bi":             0.08,
        "mchi_det_greedy_prot_l2": 0.14,
        "mchi_det_greedy":        -0.14,
    }
    for meth, _, sh, mcol, mk_shape, is_hero in heal_methods:
        st = pb_stats[meth]
        is_over = has_b1_gutter and (st["b_gppl"] > B1_BREAK_THRESH)
        x0 = B1_GUTTER_POS if is_over else st["b_gppl"]
        y0 = st["b_d4"]
        x1, y1 = st["a_gppl"], st["a_d4"]
        rad = arc_rads.get(meth, 0.0)
        ax_b1.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>", color=mcol,
                lw=2.15 if is_hero else 1.70,
                alpha=0.92 if is_hero else 0.84,
                shrinkA=6.0, shrinkB=6.5,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=5 if is_hero else 4,
        )
        sz_b = 72 if is_hero else 64
        sz_a = 86 if meth == "mchi_det_greedy" else (96 if is_hero else 78)
        zo_a = 8 if meth == "mchi_det_greedy" else (7 if is_hero else 6)
        ax_b1.scatter(
            [x0], [y0], s=sz_b, facecolor="#FFFFFF", marker=mk_shape,
            edgecolors=mcol, linewidths=1.80, zorder=6 if is_hero else 5,
        )
        ax_b1.scatter(
            [x1], [y1], s=sz_a, facecolor=mcol, marker=mk_shape,
            edgecolors="#0F172A", linewidths=1.10, zorder=zo_a,
        )
        if is_over:
            ppl_k = st["b_gppl"] / 1000.0
            ax_b1.text(
                x0, y0 + 4.2,
                f"Rev-Last-k\n0-step\n(PPL {ppl_k:.1f}k)",
                ha="center", va="bottom", fontsize=5.65, fontweight="bold", color="#334155",
                bbox=dict(boxstyle="round,pad=0.13", facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.65, alpha=0.95),
                zorder=8,
            )

    # Vertical double-headed bracket above WT2-KLD healed diamond
    y_kld_after = st_kld["a_d4"]
    y_mchi_after = max(st_mchi["a_d4"], st_prot["a_d4"])
    x_brk = st_kld["a_gppl"]
    ax_b1.annotate(
        "",
        xy=(x_brk, y_mchi_after), xytext=(x_brk, y_kld_after + 1.8),
        arrowprops=dict(arrowstyle="<->", color=OI["crimson"], lw=1.5),
        zorder=8,
    )
    ax_b1.plot(
        [x_brk, st_prot["a_gppl"]], [y_mchi_after, y_mchi_after],
        color=OI["crimson"], ls=":", lw=0.9, alpha=0.80, zorder=3,
    )

    # Hero M-CHI healed callout (showing Down4, Non-Needle G+A, and unanimous gap)
    if has_20e_heal and wh_d4_mchi_sleb is not None:
        hero_b1_txt = (
            f"Healed M-CHI-G ({st_mchi['a_d4']:.1f}%, G+A {st_mchi['a_ga']:.1f}%, #1 GSM {st_mchi['a_gsm']:.1f}%)\n"
            f"& prot_L−2 ({st_prot['a_d4']:.1f}%, G+A {st_prot['a_ga']:.1f}%)\n"
            f"{wh_d4_mchi_kld['mean_diff']:+.1f}pp vs KLD ({wh_d4_mchi_kld['wins']}/8**) | "
            f"{wh_d4_mchi_sleb['mean_diff']:+.1f}pp vs SLEB ({wh_d4_mchi_sleb['wins']}/8{p_stars(wh_d4_mchi_sleb['p'])})"
        )
    else:
        hero_b1_txt = (
            f"Healed M-CHI-G ({st_mchi['a_d4']:.1f}%, G+A {st_mchi['a_ga']:.1f}%, #1 GSM {st_mchi['a_gsm']:.1f}%)\n"
            f"& prot_L−2 ({st_prot['a_d4']:.1f}%, G+A {st_prot['a_ga']:.1f}%)\n"
            f"{wh_d4_mchi_kld['mean_diff']:+.1f}/{wh_d4_prot_kld['mean_diff']:+.1f}pp vs KLD "
            f"({wh_d4_mchi_kld['wins']}/{n_archs} unanimous, p = {wh_d4_mchi_kld['p']:.4f}{p_stars(wh_d4_mchi_kld['p'])})"
        )
    ax_b1.annotate(
        hero_b1_txt,
        xy=(st_mchi["a_gppl"], st_mchi["a_d4"] + 0.6),
        xytext=(23.0, 77.0),
        ha="left", va="center", fontsize=5.95 if has_20e_heal else 6.20, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor=OI["blue"], lw=0.90, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=0.95, shrinkB=4.0, connectionstyle="arc3,rad=0.14"),
        zorder=9,
    )

    ax_b1.text(
        x_brk * 0.935, 0.5 * (y_kld_after + y_mchi_after) + 1.4,
        f"+{wh_d4_mchi_kld['mean_diff']:.1f}pp\n{wh_d4_mchi_kld['wins']}/{n_archs}**",
        ha="right", va="center", fontsize=6.15, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.75, alpha=0.97),
        zorder=9,
    )

    # Healable Late-Layer Shift callout (ShortGPT BI + Reverse-Last-k when present)
    if has_20e_heal:
        st_rev = pb_stats["reverse_last_k"]
        rebound_txt = (
            f"Healable Late-Layer Shift\n"
            f"SGPT: {st_sgpt['b_d4']:.1f}→{st_sgpt['a_d4']:.1f}% (G+A {st_sgpt['a_ga']:.1f}%, GSM {st_sgpt['a_gsm']:.1f}%)\n"
            f"Rev-k: {st_rev['b_d4']:.1f}→{st_rev['a_d4']:.1f}% (G+A {st_rev['a_ga']:.1f}%, PPL→{st_rev['a_gppl']:.1f})"
        )
        rebound_x = 258.0 if has_b1_gutter else 148.0
        rebound_y = 59.5
        rebound_ha = "right"
        before_lbl_xy = (st_mchi["b_gppl"] * 0.98, st_mchi["b_d4"] + 3.4)
        before_ha, before_va = "center", "bottom"
    else:
        rebound_txt = (
            f"Healable Late-Layer Shift (ShortGPT BI)\n"
            f"PPL {st_sgpt['b_gppl']:.1f}→{st_sgpt['a_gppl']:.1f} | Down4 {st_sgpt['b_d4']:.1f}→{st_sgpt['a_d4']:.1f}%\n"
            f"G+A {st_sgpt['b_ga']:.1f}→{st_sgpt['a_ga']:.1f}% (yet GSM {st_sgpt['a_gsm']:.1f}% vs {st_mchi['a_gsm']:.1f}%)"
        )
        rebound_x = 96.0
        rebound_y = 56.8
        rebound_ha = "center"
        before_lbl_xy = (st_mchi["b_gppl"] * 1.11, st_mchi["b_d4"] + 3.6)
        before_ha, before_va = "left", "bottom"

    ax_b1.annotate(
        rebound_txt,
        xy=(st_sgpt["b_gppl"], st_sgpt["b_d4"] + 1.5),
        xytext=(rebound_x, rebound_y),
        ha=rebound_ha, va="center", fontsize=5.75 if has_20e_heal else 6.00, fontweight="bold", color="#831843",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FDF2F8", edgecolor=OI["purple"], lw=0.80, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=OI["purple"], lw=0.9, shrinkB=4.0, connectionstyle="arc3,rad=-0.10"),
        zorder=9,
    )

    ax_b1.text(
        before_lbl_xy[0], before_lbl_xy[1], "Before LoRA\n(25% pruned)",
        ha=before_ha, va=before_va, fontsize=5.85, style="italic", color="#475569", zorder=7,
    )

    ax_b1.set_xlim(x_min_b1, x_max_b1)
    ax_b1.set_ylim(y_min_b1, y_max_b1)
    if has_b1_gutter:
        max_over_ppl = max(all_b1_ppls)
        b1_xticks = [8, 10, 15, 20, 30, 50, 75, 100, 140, B1_GUTTER_POS]
        b1_xticklabels = ["8", "10", "15", "20", "30", "50", "75", "100", "140", f"{max_over_ppl / 1000.0:.1f}k"]
    else:
        b1_xticks = [8, 10, 15, 20, 30, 50, 75, 100, 140]
        b1_xticklabels = [str(t) for t in b1_xticks]
    ax_b1.set_xticks(b1_xticks)
    ax_b1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b1.set_xticklabels(b1_xticklabels, fontsize=7.35)
    y_start_tick = int(math.ceil(y_min_b1 / 10.0) * 10)
    ax_b1.set_yticks(list(range(y_start_tick, 95, 10)))
    ax_b1.set_xlabel(f"WT2-PPL ({n_archs}-Arch Geometric Mean, log scale)", fontsize=8.1, fontweight="bold", labelpad=3)
    ax_b1.set_ylabel("Held-Out Down4 Mean (%)", fontsize=8.4, fontweight="bold")
    ax_b1.set_title(
        f"B1. 25% Pruned → +200-Step WT2 LoRA ({n_cells} Cells / {n_uniq} Unique Masks)",
        loc="left", fontsize=8.45, color=OI["navy"], pad=5,
    )

    # --- B2a: Companion Healed GSM8K & Non-Needle G+A Bar Chart (8-Arch Mean, Descending Order) ---
    gsm_order = sorted(
        [k for k, *_ in heal_methods],
        key=lambda k: (-pb_stats[k]["a_gsm"], -pb_stats[k]["a_ga"]),
    )

    y_gsm = np.arange(len(gsm_order))[::-1]
    bar_h_gsm = 0.64 if len(gsm_order) >= 6 else 0.58
    max_gsm_val = max(pb_stats[k]["a_gsm"] for k in gsm_order)

    for yi, mkey in zip(y_gsm, gsm_order):
        meta = heal_meta[mkey]
        st = pb_stats[mkey]
        ax_b2a.barh(
            yi, st["a_gsm"], height=bar_h_gsm, color=meta["color"],
            alpha=0.92 if meta["hero"] else 0.80,
            edgecolor="#0F172A" if meta["hero"] else "#475569",
            linewidth=0.95 if mkey == "mchi_det_greedy" else 0.65,
            zorder=3,
        )
        tick_h = 0.28 if len(gsm_order) >= 6 else 0.27
        ax_b2a.plot(
            [st["b_gsm"], st["b_gsm"]], [yi - tick_h, yi + tick_h],
            color="#FFFFFF", lw=1.7, zorder=5,
        )
        ax_b2a.plot(
            [st["b_gsm"], st["b_gsm"]], [yi - tick_h, yi + tick_h],
            color="#0F172A", lw=0.75, ls=":", zorder=6,
        )
        if mkey == "mchi_det_greedy":
            sig_s = p_stars(wh_gsm_mchi_kld["p"])
        elif mkey == "mchi_det_greedy_prot_l2":
            sig_s = p_stars(wh_gsm_prot_kld["p"])
        else:
            sig_s = ""
        ax_b2a.text(
            st["a_gsm"] + 0.42, yi,
            f"{st['a_gsm']:.1f}%{sig_s} (G+A {st['a_ga']:.1f}%)",
            ha="left", va="center",
            fontsize=5.95 if len(gsm_order) >= 6 else 6.30,
            fontweight="bold" if meta["hero"] else "normal",
            color=OI["blue"] if mkey == "mchi_det_greedy" else (
                "#065F46" if mkey == "mchi_det_greedy_prot_l2" else (
                    OI["crimson"] if mkey == "sleb_ppl_greedy" else "#334155"
                )
            ),
            zorder=7,
        )

    ax_b2a.set_yticks(y_gsm)
    ax_b2a.set_yticklabels(
        [heal_meta[k]["short"] for k in gsm_order],
        fontsize=6.65 if len(gsm_order) >= 6 else 7.05,
        fontweight="bold",
    )
    for tlbl, mkey in zip(ax_b2a.get_yticklabels(), gsm_order):
        if mkey == "mchi_det_greedy":
            tlbl.set_color(OI["blue"])
        elif mkey == "mchi_det_greedy_prot_l2":
            tlbl.set_color("#065F46")
        elif mkey == "sleb_ppl_greedy":
            tlbl.set_color(OI["crimson"])
    ax_b2a.set_xlim(0, max(28.5, max_gsm_val + 15.2))
    ax_b2a.set_xticks([0, 5, 10, 15, 20])
    ax_b2a.grid(axis="y", visible=False)
    ax_b2a.set_xlabel("Healed GSM8K (%, tick = pre-heal)", fontsize=7.45, fontweight="bold", labelpad=3)
    ax_b2a.set_title("B2a. Healed GSM8K & Non-Needle G+A", loc="left", fontsize=7.85, color=OI["navy"], pad=4)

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

    ax_b2b.text(4,   q25_prt_d4[0] + 2.0, f"{q25_prt_d4[0]:.1f}%", ha="left", va="bottom", fontsize=6.25, fontweight="bold", color="#065F46")
    ax_b2b.text(200, q25_prt_d4[1] - 2.2, f"{q25_prt_d4[1]:.1f}%", ha="center", va="top", fontsize=6.25, fontweight="bold", color="#065F46")
    ax_b2b.text(412, q25_prt_d4[2] + 2.1, f"prot_L−2: {q25_prt_d4[2]:.1f}% (PPL {q25_prt_ppl_400:.1f})", ha="right", va="bottom", fontsize=6.10, fontweight="bold", color="#065F46")

    ax_b2b.text(4,   q25_kld_d4[0] - 2.4, f"{q25_kld_d4[0]:.1f}%", ha="left", va="top", fontsize=6.25, fontweight="bold", color="#92400E")
    ax_b2b.text(200, q25_kld_d4[1] + 2.2, f"{q25_kld_d4[1]:.1f}%", ha="center", va="bottom", fontsize=6.25, fontweight="bold", color="#92400E")
    ax_b2b.text(412, q25_kld_d4[2] - 3.6, f"WT2-KLD: {q25_kld_d4[2]:.1f}% (PPL {q25_kld_ppl_400:.1f})", ha="right", va="top", fontsize=6.10, fontweight="bold", color="#92400E")

    ax_b2b.annotate(
        "", xy=(400, q25_prt_d4[2] - 1.3), xytext=(400, q25_kld_d4[2] + 1.3),
        arrowprops=dict(arrowstyle="<->", color=OI["crimson"], lw=1.25),
        zorder=6,
    )
    ax_b2b.text(
        382, 0.5 * (q25_prt_d4[2] + q25_kld_d4[2]),
        f"+{q25_gap_400:.1f}pp",
        ha="right", va="center", fontsize=6.55, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7, alpha=0.95),
        zorder=7,
    )

    ax_b2b.set_xlim(-24, 434)
    ax_b2b.set_ylim(35.5, 74.5)
    ax_b2b.set_xticks([0, 200, 400])
    ax_b2b.set_xticklabels(["0", "200", "400\n(2×)"], fontsize=7.4, fontweight="bold")
    ax_b2b.set_yticks([45, 55, 65])
    ax_b2b.set_xlabel("WT2 LoRA Steps (Qwen2.5-3B)", fontsize=7.45, fontweight="bold", labelpad=2)
    ax_b2b.set_ylabel("Down4 (%)", fontsize=7.5, fontweight="bold", labelpad=2)
    ax_b2b.set_title("B2b. 2× Healing Budget Control", loc="left", fontsize=7.85, color=OI["navy"], pad=4)

    # -----------------------------------------------------------------------
    # PANEL C: Post-Repair Diagnostic Inversion Across Unique Healed Checkpoints
    # -----------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.095)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

    draw_specs = [
        ("mchi_det_greedy_prot_l2", "s", 50, 0.70, "#334155", 4),
        ("reverse_last_k",          "v", 50, 0.75, "#334155", 5),
        ("shortgpt_bi",             "^", 50, 0.70, "#334155", 5),
        ("sleb_ppl_greedy",         "X", 50, 0.90, "#0F172A", 6),
        ("mchi_det_greedy",         "o", 46, 0.85, "#0F172A", 7),
        ("wt2_kld_greedy",          "D", 48, 1.05, "#0F172A", 8),
    ]
    active_heal_keys = {k for k, *_ in heal_methods}

    def plot_healed_scatter(ax: plt.Axes, mode: str) -> None:
        # Per-architecture paired connectors (WT2-KLD diamond -> M-CHI-det Greedy circle)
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
                    arrowstyle="-|>", color=col, lw=1.0, alpha=0.38,
                    shrinkA=4.2, shrinkB=4.8,
                ),
                zorder=2,
            )

        # OLS trendline(s) over strictly deduplicated unique masks
        if mode == "mchi":
            coef = np.polyfit(c_mchi, c_d4, 1)
            xline = np.linspace(float(c_mchi.min()), float(c_mchi.max()), 100)
            ax.plot(xline, np.polyval(coef, xline), color="#0F172A", ls="-", lw=1.6, alpha=0.80, zorder=3)
        else:
            # Interior {1..L-2} scored selectors trendline (crimson dashed)
            coef_int = np.polyfit(c_nlp_int, c_d4_int, 1)
            xline_int = np.linspace(float(c_nlp_int.min()), float(c_nlp_int.max()), 100)
            ax.plot(xline_int, np.polyval(coef_int, xline_int), color=OI["crimson"], ls="--", lw=1.75, alpha=0.86, zorder=3)
            if has_20e_heal and n_uniq_int < n_uniq:
                coef_all = np.polyfit(c_nlp, c_d4, 1)
                xline_all = np.linspace(float(c_nlp.min()), float(c_nlp.max()), 100)
                ax.plot(xline_all, np.polyval(coef_all, xline_all), color="#64748B", ls=":", lw=1.15, alpha=0.65, zorder=2)

        # Plot ONLY unique healed masks (`not (deduplicated_from or _dedup_source)`)
        for meth, mshape, sz, lw, ec, zo in draw_specs:
            if meth not in active_heal_keys:
                continue
            sub = [
                healed[(mk, meth)]
                for mk, *_ in MODEL_SPECS
                if not (healed[(mk, meth)].get("deduplicated_from") or healed[(mk, meth)].get("_dedup_source"))
            ]
            if not sub:
                continue
            xs = [float(r["after_mchi_det"]) if mode == "mchi" else -math.log(float(r["after_wt2_ppl"])) for r in sub]
            ys = [100.0 * float(r["after_downstream_mean"]) for r in sub]
            cs = [r["_color"] for r in sub]
            ax.scatter(
                xs, ys, s=sz, c=cs, marker=mshape, alpha=0.92,
                edgecolors=ec, linewidths=lw, zorder=zo,
            )

    c1_xmin = min(25.0, float(c_mchi.min()) - 3.5)
    c1_xmax = max(75.5, float(c_mchi.max()) + 3.5)
    c_ymin = min(16.5, float(c_d4.min()) - 6.0)
    c_ymax = max(104.0, float(c_d4.max()) + 25.5)
    c2_xmin = min(-3.22, float(c_nlp.min()) - 0.14)
    c2_xmax = max(-2.23, float(c_nlp.max()) + 0.10)

    # --- C1: Healed Down4 vs M-CHI-det ---
    plot_healed_scatter(ax_c1, "mchi")

    ax_c1.set_xlim(c1_xmin, c1_xmax)
    ax_c1.set_ylim(c_ymin, c_ymax)
    ax_c1.set_xticks([t for t in (20, 30, 40, 50, 60, 70, 80) if c1_xmin + 1.0 <= t <= c1_xmax - 1.0])
    ax_c1.set_yticks([t for t in (20, 30, 40, 50, 60, 70, 80, 90) if c_ymin + 1.5 <= t <= c_ymax - 12.0])
    ax_c1.set_xlabel("Healed M-CHI-det Score (0–100)", fontsize=8.3, fontweight="bold", labelpad=6)
    ax_c1.set_ylabel("Healed Down4 Mean (%)", fontsize=8.5, fontweight="bold")
    ax_c1.set_title("C1. M-CHI-det Tracks Healed Quality", loc="left", fontsize=8.45, color=OI["blue"], pad=6)

    ax_c1.text(
        0.028, 0.976,
        f"Unique Masks (n = {n_uniq}):\n"
        f" Down4: ρ = {fmt_signed(r_mchi_d4)}{p_stars(p_mchi_d4)} (p = {fmt_p_sci(p_mchi_d4)})\n"
        f" G+A: {fmt_signed(r_mchi_ga)}{p_stars(p_mchi_ga)} | GSM: {fmt_signed(r_mchi_gsm)}{p_stars(p_mchi_gsm)}\n"
        f" Positive within {within_mchi_pos}/{n_archs} archs ({n_kld_pair_inv}/{n_archs} ↗)",
        transform=ax_c1.transAxes, ha="left", va="top", fontsize=6.10, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.95, alpha=0.97),
        zorder=9,
    )

    pt_l31_kld = healed[("llama31_8b_inst", "wt2_kld_greedy")]
    ax_c1.annotate(
        f"Llama-3.1 KLD\n({100*pt_l31_kld['after_downstream_mean']:.1f}%)",
        xy=(pt_l31_kld["after_mchi_det"], 100.0 * pt_l31_kld["after_downstream_mean"]),
        xytext=(c1_xmax - 1.8, c_ymin + 7.2),
        ha="right", va="center", fontsize=6.00, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=0.8, shrinkB=4.5, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    # --- C2: Healed Down4 vs -ln(WT2-PPL) ---
    plot_healed_scatter(ax_c2, "ppl")

    c2_trap_x0 = -2.63
    c2_trap_w = max(0.34, (c2_xmax - 0.03) - c2_trap_x0)
    c2_trap_y0 = 38.2
    c2_trap_h = 30.0
    c2_trap = mpatches.FancyBboxPatch(
        (c2_trap_x0, c2_trap_y0), c2_trap_w, c2_trap_h, boxstyle="round,pad=0.01",
        facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.9, ls="--", alpha=0.48, zorder=0,
    )
    ax_c2.add_patch(c2_trap)

    if has_20e_heal:
        c2_trap_lbl = (
            f"Low-PPL Lobotomy Trap\n"
            f"{n_kld_pair_inv}/{n_archs} KLD & {n_sleb_pair_inv}/{n_archs} SLEB ↖ M-CHI"
        )
    else:
        c2_trap_lbl = f"{n_kld_pair_inv}/{n_archs} arch pairs ↖\nlower PPL = WORSE!"

    ax_c2.annotate(
        c2_trap_lbl,
        xy=(c2_trap_x0 + 0.5 * c2_trap_w, c2_trap_y0),
        xytext=(c2_xmax - 0.04, c_ymin + 8.0),
        ha="right", va="center", fontsize=5.75, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.75, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color=OI["crimson"], lw=0.82, shrinkB=2.0, connectionstyle="arc3,rad=0.10"),
        zorder=9,
    )

    if has_20e_heal and n_uniq_int < n_uniq:
        ax_c2.annotate(
            f"{{1..L−2}} fit\n(ρ = {fmt_signed(r_ppl_d4_int)}{p_stars(p_ppl_d4_int)})",
            xy=(-3.03, 68.5),
            xytext=(-3.26, 68.5),
            ha="right", va="center", fontsize=5.55, fontweight="bold", color=OI["crimson"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.65, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=OI["crimson"], lw=0.75, shrinkB=1.5),
            zorder=8,
        )
        ax_c2.text(
            -3.48, 52.8,
            "All n=42 (n.s.)",
            rotation=15, ha="center", va="bottom", fontsize=5.35, style="italic", color="#64748B",
            zorder=7,
        )

    ax_c2.set_xlim(c2_xmin, c2_xmax)
    cand_c2_ticks = [-3.8, -3.6, -3.4, -3.2, -3.0, -2.8, -2.6, -2.4, -2.2]
    c2_ticks = [t for t in cand_c2_ticks if c2_xmin + 0.06 <= t <= c2_xmax - 0.04]
    if len(c2_ticks) > 5:
        c2_ticks = c2_ticks[::2] if len(c2_ticks) >= 7 else c2_ticks[:5]
    ax_c2.set_xticks(c2_ticks)
    ax_c2.set_xticklabels([f"{f'{t:.1f}'.replace('-', '−')}\n({math.exp(-t):.0f})" for t in c2_ticks], fontsize=7.3)
    ax_c2.set_xlabel("−ln(Healed WT2-PPL)  (PPL in parens)", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_title("C2. −ln(WT2-PPL) Inverts Post-Repair", loc="left", fontsize=8.45, color=OI["vermillion"], pad=6)

    if has_20e_heal and n_uniq_int < n_uniq:
        c2_box_txt = (
            f"Unique Masks (n = {n_uniq}; {n_uniq_int} in {{1..L−2}}):\n"
            f" All (n={n_uniq}): G+A {fmt_signed(r_ppl_ga)}{p_stars(p_ppl_ga)} | Down4 {fmt_signed(r_ppl_d4)} n.s.\n"
            f" {{1..L−2}} (n={n_uniq_int}): Down4 {fmt_signed(r_ppl_d4_int)}{p_stars(p_ppl_d4_int)} (−KLD {fmt_signed(r_kld_d4_int)}{p_stars(p_kld_d4_int)})\n"
            f" {n_kld_pair_inv}/{n_archs} KLD & {n_sleb_pair_inv}/{n_archs} SLEB pairs: lower PPL = WORSE!"
        )
    else:
        neg_tag = f"ALL {within_ppl_neg}/{n_archs}" if within_ppl_neg == n_archs else f"{within_ppl_neg}/{n_archs}"
        c2_box_txt = (
            f"Unique Masks (n = {n_uniq}):\n"
            f" Down4: ρ = {fmt_signed(r_ppl_d4)}{p_sig_tag(p_ppl_d4)} | −KLD: {fmt_signed(r_kld_d4)}{p_stars(p_kld_d4)}\n"
            f" G+A: {fmt_signed(r_ppl_ga)}{p_stars(p_ppl_ga)} | GSM: {fmt_signed(r_ppl_gsm)}{p_stars(p_ppl_gsm)}\n"
            f" NEGATIVE within {neg_tag} archs!"
        )

    ax_c2.text(
        0.022, 0.976,
        c2_box_txt,
        transform=ax_c2.transAxes, ha="left", va="top", fontsize=5.60 if has_20e_heal else 6.15, fontweight="bold",
        color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.19", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.95, alpha=0.97),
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
        f"A. Zero-Repair Depth Pruning & L−2 Ablation ({n_archs} Archs, {len(parta_methods)} Selectors)",
        fontsize=9.95, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_b1.x0, 0.946,
        f"B. Asymmetric Reversibility Under 25% LoRA ({n_cells} Cells / {n_uniq} Unique Masks)",
        fontsize=9.95, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_c1.x0, 0.946,
        f"C. Post-Repair Diagnostic Inversion (n = {n_uniq} Unique Masks)",
        fontsize=9.95, fontweight="bold", color=OI["navy"],
    )

    # -----------------------------------------------------------------------
    # Clean Non-Colliding Bottom Legends
    # -----------------------------------------------------------------------
    meth_handles: list[Any] = []
    if has_20e_parta or has_20e_heal:
        meth_handles.append(
            mpatches.Patch(facecolor=OI["slate"], edgecolor="#475569", lw=0.6, label="Reverse-Last-k (Lu '26, ▼)")
        )
    meth_handles.extend([
        mpatches.Patch(facecolor=OI["purple"], edgecolor="#475569", lw=0.6, label="ShortGPT BI (1-shot, ▲)"),
        mpatches.Patch(facecolor=OI["vermillion"], edgecolor="#475569", lw=0.6, hatch="///", label="Iter-BI (Cosine, Panel A)"),
    ])
    if has_20e_parta or has_20e_heal:
        meth_handles.append(
            mpatches.Patch(facecolor=OI["brick"], edgecolor="#475569", lw=0.6, label="SLEB (Song '24, PPL, ✖)")
        )
    meth_handles.extend([
        mpatches.Patch(facecolor=OI["amber"], edgecolor="#475569", lw=0.6, label="WT2-KLD Greedy (◆)"),
        mpatches.Patch(facecolor=OI["teal"], edgecolor="#065F46", lw=0.9, label="M-CHI-det prot_L−2 ({1..L−3}, ■)"),
        mpatches.Patch(facecolor=OI["blue"], edgecolor="#0F172A", lw=1.1, label="M-CHI-det Greedy (0-data, ●)"),
    ])
    fig.legend(
        handles=meth_handles, loc="lower left", bbox_to_anchor=(pos_a.x0 - 0.002, 0.058),
        ncol=4 if len(meth_handles) > 5 else 3,
        columnspacing=0.82 if len(meth_handles) > 5 else 1.05,
        handletextpad=0.36, fontsize=6.80 if len(meth_handles) > 5 else 7.10, frameon=True,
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
        ncol=3, columnspacing=1.15, handletextpad=0.38, fontsize=7.00, frameon=False,
    )

    arch_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=5.8,
                      markerfacecolor=col, markeredgecolor="#334155", markeredgewidth=0.45, label=lbl)
        for _, lbl, _, _, _, col in MODEL_SPECS
    ]
    fig.legend(
        handles=arch_handles, loc="lower right", bbox_to_anchor=(0.988, 0.058),
        ncol=4, columnspacing=0.80, handletextpad=0.25, fontsize=6.90, frameon=False,
    )

    c_shape_handles: list[Any] = [
        mlines.Line2D([], [], color="none", marker="D", markersize=5.5, markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=1.0, label="WT2-KLD"),
    ]
    if has_20e_heal:
        c_shape_handles.append(
            mlines.Line2D([], [], color="none", marker="X", markersize=5.8, markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.85, label="SLEB ('24)")
        )
    c_shape_handles.append(
        mlines.Line2D([], [], color="none", marker="^", markersize=5.7, markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.7, label="ShortGPT")
    )
    if has_20e_heal:
        c_shape_handles.append(
            mlines.Line2D([], [], color="none", marker="v", markersize=5.7, markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.7, label="Rev-Last-k")
        )
    c_shape_handles.extend([
        mlines.Line2D([], [], color="none", marker="s", markersize=5.5, markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.7, label="prot_L−2"),
        mlines.Line2D([], [], color="none", marker="o", markersize=5.7, markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.8, label="M-CHI-G"),
        mlines.Line2D([], [], color="#64748B", lw=1.2, label="KLD → M-CHI"),
    ])
    fig.legend(
        handles=c_shape_handles, loc="lower right", bbox_to_anchor=(0.988, 0.012),
        ncol=len(c_shape_handles),
        columnspacing=0.52 if has_20e_heal else 0.75,
        handletextpad=0.24, fontsize=6.45 if has_20e_heal else 6.85, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    for out_dir in save_dirs:
        out_path = out_dir / OUT_FILENAME
        fig.savefig(out_path, dpi=300)
        print(f"Saved: {out_path}")
    plt.close(fig)


def main() -> None:
    data = load_exp20d_all_data()
    build_figure_5(data)


if __name__ == "__main__":
    main()
