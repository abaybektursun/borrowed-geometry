#!/usr/bin/env python3
"""Publication-grade Flagship Figure 6 for Unified Track B Paper
(Exp 20F 8/8-Architecture SOTA & Confound-Closure Kill-Tests + Colab W41/W42/W44).

Generates a 300-DPI Swiss-archival 4-panel (2x2) publication figure loading
ONLY directly from the saved raw JSON files on disk (zero hardcoded magic
arrays):

  Panel A — 25% SOTA Head-to-Head (8/8 Archs, disjoint_haystack=True, T=I+ΔT):
    Side-by-side 8-arch Mean Down4 & pure non-needle G+A horizontal bars across:
      1. M-CHI-det Greedy (Zero-Repair -> +200w LoRA)
      2. M-CHI-det + Linear (T=I+ΔT, 0 FT) [stagec_idridge_4arch + W43 + W44]
      3. Depth-Matched Rand (8x3=24 seeds, ZR -> LoRA)
      4. ReplaceMe Linear (T=I+ΔT, 0 FT)  [stagec_idridge_4arch + W43 + W44]
      5. GDPruner (NeurIPS '26, ZR -> LoRA)
      6. Full-Cal SLEB 128x2048 Train (ZR -> LoRA, n=4 AWS, 81m vs 3.5m L40S)
    Annotated with exact geometric mean WT2-PPL (gPPL) to highlight the
    fluency-vs-circuit inversion.

  Panel B — Depth-Matched Random Kill-Test (8/8 Archs, 24 Paired Seeds):
    Paired arch-mean slopes + faint individual 24-seed slopes comparing
    mchi_det_greedy vs depth-matched random (s0, s1, s2 x 8 archs) across
    15% ZR, 25% ZR, and 25% Healed on both Down4 and G+A, with exact 8-arch
    Wilcoxon p_arch AND 24-seed Wilcoxon p_24, W-T-L records, and
    within-DM-Rand (n=24, Arch FE + Depth) correlation callout box.

  Panel C — LongPPL (ICLR '25, Oracle Parent Judge, n=163) Head-to-Head:
    Grouped Spearman rho bars comparing M-CHI-det, TwoAxis_n1, LongPPL, and
    WT2-PPL across Half-1 Ref-Free (n=76), Half-1 Cliff ΔDown3 (n=25),
    Half-1 Parent-FE Cliff (n=25), Half-2 Pruned 15% (n=37), and
    Half-2 Pruned 25% (n=37), annotated with 5,000-iter paired bootstrap p_boot.

  Panel D — Clean Prompt-Masked gsm8k_clean_wt2 (W42+W44, n=5) & LoRA r=64 (W41, n=3):
    Left: W42+W44 gsm8k_clean_wt2 comparing M-CHI-det vs ShortGPT BI vs SLEB ('24)
      across GSM8K, ARC-C (annotating Before->After zero-collision recovery!),
      and Down4 (5-0-0 vs SLEB).
    Right: W41 4x-rank LoRA r=64 vs matched r=16 on Down4 across M-CHI-det,
      WT2-KLD, and SLEB ('24) (3-0-0 vs SLEB).

Saves to BOTH:
  - /home/ubuntu/projects/interp_research/studies/borrowed_geometry/visual/fig6_exp20f_sota_and_confound_closure.png
  - /home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005/fig6_exp20f_sota_and_confound_closure.png
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Paths & Output Targets
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
STUDY_ROOT = SCRIPT_PATH.parent.parent
REPO_ROOT = STUDY_ROOT.parent.parent
RES_ROOT = STUDY_ROOT / "results"

EXP20F_ROOT = RES_ROOT / "exp20f_sota_closure"
STAGEC_IDRIDGE = EXP20F_ROOT / "stagec_idridge_4arch"
W43_BCD_DIR = EXP20F_ROOT / "colab_w43_bcd_3b_3arch"
W44_BCD_DIR = EXP20F_ROOT / "colab_w44_bcd_qwen3_4b"
SHARD5_LONGPPL = EXP20F_ROOT / "shard5_longppl" / "stage_e_longppl" / "stage_e_longppl_ledger.json"

EXP20C_ROOT = RES_ROOT / "exp20c_circuit_pruning"
EXP20D_ROOT = RES_ROOT / "exp20d_pruning_ablations_and_repair"
EXP20E_3B4B = EXP20D_ROOT / "exp20e_baselines" / "shard2_3b4b"
W41_DIR = EXP20D_ROOT / "colab_t4_w41_rank64_partial"
W42_DIR = EXP20D_ROOT / "colab_t4_w42_gsm8k_clean_4arch"
W44_GSM_DIR = EXP20D_ROOT / "colab_t4_w44_gsm8k_clean_qwen3_4b"

OUT_PATHS = [
    STUDY_ROOT / "visual" / "fig6_exp20f_sota_and_confound_closure.png",
    Path("/home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005/fig6_exp20f_sota_and_confound_closure.png"),
]
for p in OUT_PATHS:
    p.parent.mkdir(parents=True, exist_ok=True)

BOOT_SEED = 202099

# ---------------------------------------------------------------------------
# Swiss-Archival Typography & Colorblind-Safe Okabe-Ito Palette
# (Exact match to plot_flagship_fig5_repair_and_sleb.py)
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
    "axes.labelsize": 8.6,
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
    "blue_lt":    "#7CC4E8",  # M-CHI-det Zero-Repair light tint
    "teal":       "#009E73",  # M-CHI+Linear / TwoAxis_n1 / OLMo-2-7B
    "vermillion": "#D55E00",  # GDPruner / LongPPL / Llama-3.1-8B
    "verm_lt":    "#F5B084",  # GDPruner ZR light tint
    "amber":      "#E69F00",  # ReplaceMe Linear / WT2-PPL / WT2-KLD
    "amber_lt":   "#F7D488",  # WT2-KLD r=16 tint
    "purple":     "#CC79A7",  # ShortGPT BI
    "sky":        "#56B4E9",  # Qwen2.5-3B
    "slate":      "#5C6B73",  # Depth-Matched Random
    "slate_lt":   "#B4C0C7",  # Depth-Matched Random ZR tint
    "brick":      "#B91C1C",  # Full-Cal SLEB ('24)
    "brick_lt":   "#E89B9B",  # SLEB ZR / r=16 tint
    "violet":     "#7C3AED",  # Qwen3-4B
    "navy":       "#0F172A",  # Deep ink
    "mid":        "#475569",  # Muted ink
    "crimson":    "#B91C1C",  # Alert accent
    "light_bg":   "#F8FAFC",
}

EXP20F_ARCHS = [
    # (model_key, stage_bd_dir, stage_c_dir, has_sleb, pretty_label, color)
    ("qwen25_3b_inst",  EXP20F_ROOT / "shard1_qwen25_3b",  STAGEC_IDRIDGE, True,  "Qwen2.5-3B",   OI["sky"]),
    ("olmo2_7b_inst",   EXP20F_ROOT / "shard2_olmo2_7b",   STAGEC_IDRIDGE, True,  "OLMo-2-7B",    OI["teal"]),
    ("llama31_8b_inst", EXP20F_ROOT / "shard3_llama31_8b", STAGEC_IDRIDGE, True,  "Llama-3.1-8B", OI["vermillion"]),
    ("qwen3_8b",        EXP20F_ROOT / "shard4_qwen3_8b",   STAGEC_IDRIDGE, True,  "Qwen3-8B",     OI["blue"]),
    ("llama32_3b_inst", W43_BCD_DIR,                       W43_BCD_DIR,    False, "Llama-3.2-3B", OI["amber"]),
    ("falcon3_3b_inst", W43_BCD_DIR,                       W43_BCD_DIR,    False, "Falcon3-3B",   OI["purple"]),
    ("smollm3_3b",      W43_BCD_DIR,                       W43_BCD_DIR,    False, "SmolLM3-3B",   OI["slate"]),
    ("qwen3_4b_inst",   W44_BCD_DIR,                       W44_BCD_DIR,    False, "Qwen3-4B",     OI["violet"]),
]

W42_W44_ARCHS = [
    ("llama32_3b_inst", W42_DIR),
    ("falcon3_3b_inst", W42_DIR),
    ("qwen25_3b_inst",  W42_DIR),
    ("smollm3_3b",      W42_DIR),
    ("qwen3_4b_inst",   W44_GSM_DIR),
]
W41_ARCHS = ["llama32_3b_inst", "falcon3_3b_inst", "qwen25_3b_inst"]


# ---------------------------------------------------------------------------
# Statistical & Parsing Helpers (Zero Hardcoded Numbers)
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict[str, Any]:
    assert path.exists(), f"Missing required JSON: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def geom_mean(vals: Sequence[float]) -> float:
    return float(math.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def p_stars(p: float) -> str:
    if not math.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p_compact(p: float) -> str:
    if p < 1e-4:
        s = f"{p:.1e}".replace("e-0", "e-")
        return s.replace(".0e", "e")
    if p < 0.001:
        return f"{p:.5f}".lstrip("0")
    if p < 0.01:
        return f"{p:.4f}".lstrip("0")
    return f"{p:.3f}".lstrip("0")


def fmt_p_arch(p: float) -> str:
    if p < 0.01:
        return f"{p:.4f}"
    if p < 0.05:
        return f"{p:.4f}"
    return f"{p:.3f}"


def sig_tag(p: float) -> str:
    st = p_stars(p)
    return st if st else " n.s."


def phi_sym(m: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(m) / 6.0))


def extract_mchi_det(d: dict[str, Any]) -> float:
    if d.get("mchi_det") is not None:
        return float(d["mchi_det"])
    det = d.get("mchi_v2_detail", {})
    p1 = det["induction_lag_margin"]
    p2 = det["multihop_pointer_chasing"]
    p4 = det["trace_termination_integrity"]
    c1 = 0.5 * float(p1["mean_top1_acc"]) + 0.5 * phi_sym(float(p1["mean_signed_margin"]))
    c2 = 0.5 * float(p2["mean_cand_acc"]) + 0.5 * phi_sym(float(p2["mean_cand_margin"]))
    c4 = 0.5 * float(p4["final_state_cand_acc"]) + 0.5 * phi_sym(float(p4["final_state_margin"]))
    return round(100.0 * (c1 + c2 + c4) / 3.0, 2)


def extract_20f_metrics(rec: dict[str, Any], healed: bool = False) -> dict[str, float]:
    sub = rec["after"] if healed else rec
    gsm = 100.0 * float(sub["heldout_gsm8k_acc"])
    arc = 100.0 * float(sub["heldout_arc_acc"])
    pk = 100.0 * float(sub["heldout_passkey_2k_acc"])
    mk = 100.0 * float(sub["heldout_multikey_3k_acc"])
    d4 = 100.0 * float(sub["heldout_downstream_mean"])
    ga = 0.5 * (gsm + arc)
    ppl = float(sub["wt2_ppl"])
    mchi = extract_mchi_det(sub)
    return {"gsm": gsm, "arc": arc, "pk": pk, "mk": mk, "d4": d4, "ga": ga, "ppl": ppl, "mchi": mchi}


def exact_sign_flip_perm_p(diffs: Sequence[float]) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    obs = abs(float(np.mean(arr)))
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    means = np.abs((signs * arr[None, :]).mean(axis=1))
    return float(np.sum(means >= obs - 1e-12)) / float(len(means))


def wtl(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> tuple[int, int, int]:
    w = t = l = 0
    for x, y in zip(a, b):
        diff = x - y
        if abs(diff) <= tol:
            t += 1
        elif diff > 0:
            w += 1
        else:
            l += 1
    return w, t, l


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if int(ok.sum()) < 3 or np.std(xa[ok]) < 1e-12 or np.std(ya[ok]) < 1e-12:
        return float("nan"), float("nan")
    res = sp_stats.spearmanr(xa[ok], ya[ok])
    return float(res.statistic), float(res.pvalue)


def residualize_ols(vals: Sequence[float], groups: Sequence[str], covs: Sequence[float] | None = None) -> np.ndarray:
    y = np.asarray(vals, dtype=np.float64)
    uniq = sorted(set(groups))
    cols = [np.array([1.0 if gi == g else 0.0 for gi in groups], dtype=np.float64) for g in uniq]
    if covs is not None:
        cols.append(np.asarray(covs, dtype=np.float64))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.round(y - X @ beta, 12)


def parent_fe_spearman(x: Sequence[float], y: Sequence[float], parents: Sequence[str]) -> tuple[float, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya)
    groups: dict[str, list[int]] = {}
    for i, b in enumerate(ok):
        if b:
            groups.setdefault(parents[i], []).append(i)
    xr, yr = [], []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        mx, my = float(np.mean(xa[idxs])), float(np.mean(ya[idxs]))
        for i in idxs:
            xr.append(round(float(xa[i] - mx), 12))
            yr.append(round(float(ya[i] - my), 12))
    if len(xr) < 4:
        return float("nan"), float("nan")
    return safe_spearman(xr, yr)


def boot_paired_spearman_diff(
    x1: Sequence[float],
    x2: Sequence[float],
    y: Sequence[float],
    n_boot: int = 5000,
    seed: int = BOOT_SEED,
    parents: Sequence[str] | None = None,
    mode: str = "pooled",
) -> float:
    a1 = np.asarray(x1, dtype=np.float64)
    a2 = np.asarray(x2, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a1) & np.isfinite(a2) & np.isfinite(ya)
    idx_ok = np.where(ok)[0]
    a1, a2, ya = a1[idx_ok], a2[idx_ok], ya[idx_ok]
    p_sub = [parents[i] for i in idx_ok] if parents is not None else None

    def eval_pair(v1, v2, vy, vp):
        if mode == "pooled":
            return safe_spearman(v1, vy)[0], safe_spearman(v2, vy)[0]
        return parent_fe_spearman(v1, vy, vp)[0], parent_fe_spearman(v2, vy, vp)[0]

    r1_obs, r2_obs = eval_pair(a1, a2, ya, p_sub)
    d_obs = r1_obs - r2_obs
    n = len(ya)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        bi = rng.integers(0, n, size=n)
        vp_b = [p_sub[i] for i in bi] if p_sub is not None else None
        r1_b, r2_b = eval_pair(a1[bi], a2[bi], ya[bi], vp_b)
        if math.isfinite(r1_b) and math.isfinite(r2_b):
            diffs.append(r1_b - r2_b)
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return float("nan")
    c = int(np.sum(arr <= 0.0)) if d_obs >= 0 else int(np.sum(arr >= 0.0))
    return min(1.0, 2.0 * (1 + c) / float(len(arr) + 1))


# ---------------------------------------------------------------------------
# Dynamic Data Loading from Disk JSONs
# ---------------------------------------------------------------------------
def load_all_panel_data() -> dict[str, Any]:
    # --- Panel A & Panel B: Complete 8/8-Arch Exp 20F (Shards 1-4 + stagec_idridge_4arch + W43 + W44) ---
    intact_20f = {}
    stage_a_25_zr, stage_a_25_hl = {}, {}
    stage_b_mchi = {}  # (mk, regime) -> dict
    stage_b_dmr = {}   # (mk, regime, seed) -> dict
    stage_c_mchi_lin, stage_c_rep_lin = {}, {}
    stage_d_25_zr, stage_d_25_hl = {}, {}
    sleb_sel_secs = []
    sleb_archs = []

    for mk, sdir, cdir, has_sleb, lbl, col in EXP20F_ARCHS:
        intact_20f[mk] = extract_20f_metrics(load_json(sdir / f"ckpt_intact_{mk}_disjoint.json"))

        if has_sleb:
            sleb_archs.append(mk)
            ra_zr = load_json(sdir / f"ckpt_stage_a_{mk}__sleb_full_train_25pct.json")
            sleb_sel_secs.append(float(ra_zr["selection_elapsed_sec"]))
            stage_a_25_zr[mk] = extract_20f_metrics(ra_zr, healed=False)
            stage_a_25_hl[mk] = extract_20f_metrics(
                load_json(sdir / f"ckpt_stage_a_{mk}__sleb_full_train_25pct_healed.json"), healed=True
            )

        # Stage B: 15% ZR, 25% ZR, 25% Healed
        for reg, suf, hl in [("15zr", "15pct", False), ("25zr", "25pct", False), ("25hl", "25pct_healed", True)]:
            rm = load_json(sdir / f"ckpt_stage_b_{mk}__mchi_det_greedy_{suf}.json")
            mm = extract_20f_metrics(rm, healed=hl)
            mm["mean_depth"] = float(rm["mean_depth"])
            stage_b_mchi[(mk, reg)] = mm
            for seed in (0, 1, 2):
                rr = load_json(sdir / f"ckpt_stage_b_{mk}__depth_matched_rand_s{seed}_{suf}.json")
                mr = extract_20f_metrics(rr, healed=hl)
                mr["mean_depth"] = float(rr["mean_depth"])
                stage_b_dmr[(mk, reg, seed)] = mr

        # FIXED Stage C (Identity-Centered Residual Ridge T = I + dT across all 8 archs!)
        rc_mchi = load_json(cdir / f"ckpt_stage_c_{mk}__mchi_det_greedy_linear_25pct.json")
        rc_rep = load_json(cdir / f"ckpt_stage_c_{mk}__replaceme_contig_linear_25pct.json")
        stage_c_mchi_lin[mk] = extract_20f_metrics(rc_mchi, healed=False)
        stage_c_rep_lin[mk] = extract_20f_metrics(rc_rep, healed=False)

        # Stage D: GDPruner (NeurIPS '26) across all 8 archs
        stage_d_25_zr[mk] = extract_20f_metrics(
            load_json(sdir / f"ckpt_stage_d_{mk}__gdpruner_greedy_25pct.json"), healed=False
        )
        stage_d_25_hl[mk] = extract_20f_metrics(
            load_json(sdir / f"ckpt_stage_d_{mk}__gdpruner_greedy_25pct_healed.json"), healed=True
        )

    # M-CHI-det L40S selection time (3 7B/8B architectures on AWS L40S from exp20c)
    mchi_l40s_secs = [
        float(load_json(EXP20C_ROOT / f"ckpt_{mk}__mchi_det_greedy_25pct.json")["selection_elapsed_sec"])
        for mk in ("olmo2_7b_inst", "llama31_8b_inst", "qwen3_8b")
    ]

    # --- Panel C: Stage E LongPPL (n=163) ---
    ledger = load_json(SHARD5_LONGPPL)
    joined_e = []
    for e in ledger["entries"]:
        raw = load_json(REPO_ROOT / e["rel_path"])
        lp = e["longppl_eval"]
        mchi_det = extract_mchi_det(raw)
        gsm = 100.0 * float(raw["heldout_gsm8k_acc"])
        arc = 100.0 * float(raw["heldout_arc_acc"])
        pk = 100.0 * float(raw["heldout_passkey_2k_acc"])
        down3 = (gsm + arc + pk) / 3.0
        down4 = 100.0 * float(raw["heldout_downstream_mean"]) if e["experiment"] in ("exp20c2", "exp20d_parta") else float("nan")
        regime = raw.get("regime", raw.get("method", e["variant_or_method"]))
        is_intact = (
            regime in ("bf16_intact", "intact", "intact_bf16")
            or raw.get("prune_pct") == 0
            or "intact" in str(e["variant_or_method"]).lower()
        )
        joined_e.append({
            "experiment": e["experiment"],
            "parent_repo": e["parent_repo"],
            "model_key": e["model_key"],
            "is_intact": is_intact,
            "prune_pct": raw.get("prune_pct"),
            "pruned_sorted": tuple(sorted(raw.get("pruned_layers_sorted", []))),
            "down3": down3,
            "down4": down4,
            "mchi_det": mchi_det,
            "log_wt2_ppl": float(raw.get("log_wt2_ppl", math.log(max(float(raw["wt2_ppl"]), 1e-12)))),
            "delta_log_wt2_ppl": float(raw.get("delta_log_wt2_ppl", float("nan"))),
            "token_kld": float(raw.get("token_kld", float("nan"))),
            "log_longppl": float(lp["log_longppl"]),
            "delta_log_longppl": float(lp["delta_log_longppl"]),
        })

    # Half-1 unique (dedup identical intact parent rows -> n=76)
    h1_raw = [r for r in joined_e if r["experiment"] in ("exp20b", "exp20c1")]
    h1_uniq, seen_intact, intact_by_parent = [], set(), {}
    for r in h1_raw:
        if r["is_intact"]:
            if r["parent_repo"] in seen_intact:
                continue
            seen_intact.add(r["parent_repo"])
            intact_by_parent[r["parent_repo"]] = r
        h1_uniq.append(r)
    for r in h1_raw:
        if r["is_intact"] and r["parent_repo"] not in intact_by_parent:
            intact_by_parent[r["parent_repo"]] = r
    for r in h1_uniq:
        p0 = intact_by_parent[r["parent_repo"]]
        r["drop_down3"] = p0["down3"] - r["down3"]
        r["drop_mchi_det"] = p0["mchi_det"] - r["mchi_det"]
        r["two_axis_n1"] = (r["drop_mchi_det"] / 10.0) + math.log1p(max(r["token_kld"], 0.0) / 0.10)

    h1_cliff = [r for r in h1_uniq if (not r["is_intact"]) and r["drop_down3"] >= 10.0]

    def dedup_h2(rows):
        seen, out = set(), []
        for r in rows:
            key = (r["model_key"], r["prune_pct"], r["pruned_sorted"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    h2_all = [r for r in joined_e if r["experiment"] in ("exp20c2", "exp20d_parta")]
    h2_15 = dedup_h2([r for r in h2_all if r["prune_pct"] == 15])
    h2_25 = dedup_h2([r for r in h2_all if r["prune_pct"] == 25])

    assert len(joined_e) == 163
    assert len(h1_uniq) == 76
    assert len(h1_cliff) == 25
    assert len(h2_15) == 37
    assert len(h2_25) == 37

    # Compute exact Panel C Spearman rhos and paired bootstrap p-values
    def corr_group(rows, y_key, x_specs, mode="pooled"):
        y = [r[y_key] for r in rows]
        ps = [r["parent_repo"] for r in rows]
        vals = {}
        vecs = {}
        for k, fn in x_specs.items():
            vec = [fn(r) for r in rows]
            vecs[k] = vec
            vals[k] = safe_spearman(vec, y)[0] if mode == "pooled" else parent_fe_spearman(vec, y, ps)[0]
        p_mchi_vs_lp = boot_paired_spearman_diff(vecs["mchi"], vecs["longppl"], y, n_boot=5000, parents=ps, mode=mode)
        p_mchi_vs_wt2 = boot_paired_spearman_diff(vecs["mchi"], vecs["wt2"], y, n_boot=5000, parents=ps, mode=mode)
        p_2a_vs_lp = (
            boot_paired_spearman_diff(vecs["two_axis"], vecs["longppl"], y, n_boot=5000, parents=ps, mode=mode)
            if "two_axis" in vecs else float("nan")
        )
        return {
            "n": len(rows),
            "vals": vals,
            "p_mchi_vs_lp": p_mchi_vs_lp,
            "p_mchi_vs_wt2": p_mchi_vs_wt2,
            "p_2a_vs_lp": p_2a_vs_lp,
        }

    panel_c = [
        ("Half-1\nRef-Free\n(n=76)", corr_group(
            h1_uniq, "down3",
            {"mchi": lambda r: r["mchi_det"], "longppl": lambda r: -r["log_longppl"], "wt2": lambda r: -r["log_wt2_ppl"]},
            mode="pooled",
        )),
        ("Half-1 Cliff\nΔDown3\n(n=25)", corr_group(
            h1_cliff, "drop_down3",
            {
                "mchi": lambda r: r["drop_mchi_det"],
                "two_axis": lambda r: r["two_axis_n1"],
                "longppl": lambda r: r["delta_log_longppl"],
                "wt2": lambda r: r["delta_log_wt2_ppl"],
            },
            mode="pooled",
        )),
        ("Half-1 Cliff\nParent-FE\n(n=25)", corr_group(
            h1_cliff, "drop_down3",
            {
                "mchi": lambda r: r["drop_mchi_det"],
                "two_axis": lambda r: r["two_axis_n1"],
                "longppl": lambda r: r["delta_log_longppl"],
                "wt2": lambda r: r["delta_log_wt2_ppl"],
            },
            mode="parent_fe",
        )),
        ("Half-2\nPruned 15%\n(n=37)", corr_group(
            h2_15, "down4",
            {"mchi": lambda r: r["mchi_det"], "longppl": lambda r: -r["log_longppl"], "wt2": lambda r: -r["log_wt2_ppl"]},
            mode="pooled",
        )),
        ("Half-2\nPruned 25%\n(n=37)", corr_group(
            h2_25, "down4",
            {"mchi": lambda r: r["mchi_det"], "longppl": lambda r: -r["log_longppl"], "wt2": lambda r: -r["log_wt2_ppl"]},
            mode="pooled",
        )),
    ]

    # --- Panel D: W42+W44 (gsm8k_clean_wt2, n=5) & W41 (r=64 vs matched r=16, n=3) ---
    w42 = {}
    for meth in ("mchi_det_greedy", "shortgpt_bi", "sleb_ppl_greedy"):
        recs = [load_json(wdir / f"ckpt_healed_{mk}__{meth}_p25.json") for mk, wdir in W42_W44_ARCHS]
        w42[meth] = {
            "gsm_bef": [100.0 * float(r["before_gsm8k_acc"]) for r in recs],
            "gsm_aft": [100.0 * float(r["after_gsm8k_acc"]) for r in recs],
            "arc_bef": [100.0 * float(r["before_arc_acc"]) for r in recs],
            "arc_aft": [100.0 * float(r["after_arc_acc"]) for r in recs],
            "d4_bef":  [100.0 * float(r["before_downstream_mean"]) for r in recs],
            "d4_aft":  [100.0 * float(r["after_downstream_mean"]) for r in recs],
            "ppl_aft": [float(r["after_wt2_ppl"]) for r in recs],
        }

    def load_matched_r16(mk: str, meth: str) -> dict[str, Any]:
        if meth == "sleb_ppl_greedy":
            return load_json(EXP20E_3B4B / f"ckpt_healed_{mk}__{meth}_p25.json")
        if mk == "falcon3_3b_inst":
            return load_json(EXP20D_ROOT / "colab_t4_w34_falcon3_heal" / f"ckpt_healed_{mk}__{meth}_p25.json")
        return load_json(EXP20D_ROOT / f"ckpt_healed_{mk}__{meth}_p25.json")

    w41 = {}
    for meth in ("mchi_det_greedy", "wt2_kld_greedy", "sleb_ppl_greedy"):
        recs64 = [load_json(W41_DIR / f"ckpt_healed_{mk}__{meth}_p25.json") for mk in W41_ARCHS]
        recs16 = [load_matched_r16(mk, meth) for mk in W41_ARCHS]
        w41[meth] = {
            "d4_16": [100.0 * float(r["after_downstream_mean"]) for r in recs16],
            "d4_64": [100.0 * float(r["after_downstream_mean"]) for r in recs64],
            "ga_16": [50.0 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in recs16],
            "ga_64": [50.0 * (float(r["after_gsm8k_acc"]) + float(r["after_arc_acc"])) for r in recs64],
            "ppl_16": [float(r["after_wt2_ppl"]) for r in recs16],
            "ppl_64": [float(r["after_wt2_ppl"]) for r in recs64],
        }

    return {
        "intact_20f": intact_20f,
        "sleb_archs": sleb_archs,
        "stage_a_25_zr": stage_a_25_zr,
        "stage_a_25_hl": stage_a_25_hl,
        "stage_b_mchi": stage_b_mchi,
        "stage_b_dmr": stage_b_dmr,
        "stage_c_mchi_lin": stage_c_mchi_lin,
        "stage_c_rep_lin": stage_c_rep_lin,
        "stage_d_25_zr": stage_d_25_zr,
        "stage_d_25_hl": stage_d_25_hl,
        "sleb_sel_min": float(np.mean(sleb_sel_secs)) / 60.0,
        "mchi_l40s_min": float(np.mean(mchi_l40s_secs)) / 60.0,
        "panel_c": panel_c,
        "w42": w42,
        "w41": w41,
    }


# ---------------------------------------------------------------------------
# Figure 6 Builder (2x2 Swiss-Archival Publication Layout)
# ---------------------------------------------------------------------------
def build_figure_6(data: dict[str, Any]) -> None:
    arch_keys = [mk for mk, *_ in EXP20F_ARCHS]
    sleb_keys = list(data["sleb_archs"])
    n_archs = len(arch_keys)
    n_sleb = len(sleb_keys)

    # --- Compute Panel A summary rows dynamically ---
    intact_d4 = float(np.mean([data["intact_20f"][mk]["d4"] for mk in arch_keys]))
    intact_ga = float(np.mean([data["intact_20f"][mk]["ga"] for mk in arch_keys]))
    intact_gppl = geom_mean([data["intact_20f"][mk]["ppl"] for mk in arch_keys])

    def agg_arch(d_map: dict[str, dict[str, float]], keys: Sequence[str] = arch_keys) -> dict[str, float]:
        return {
            "d4": float(np.mean([d_map[mk]["d4"] for mk in keys])),
            "ga": float(np.mean([d_map[mk]["ga"] for mk in keys])),
            "gppl": geom_mean([d_map[mk]["ppl"] for mk in keys]),
        }

    def agg_dmr(reg: str) -> dict[str, float]:
        recs = [data["stage_b_dmr"][(mk, reg, s)] for mk in arch_keys for s in (0, 1, 2)]
        return {
            "d4": float(np.mean([r["d4"] for r in recs])),
            "ga": float(np.mean([r["ga"] for r in recs])),
            "gppl": geom_mean([r["ppl"] for r in recs]),
        }

    mchi_25_zr_map = {mk: data["stage_b_mchi"][(mk, "25zr")] for mk in arch_keys}
    mchi_25_hl_map = {mk: data["stage_b_mchi"][(mk, "25hl")] for mk in arch_keys}
    mchi_25_zr = agg_arch(mchi_25_zr_map)
    mchi_25_hl = agg_arch(mchi_25_hl_map)
    mchi_4_hl = agg_arch(mchi_25_hl_map, keys=sleb_keys)
    mchi_lin = agg_arch(data["stage_c_mchi_lin"])
    dmr_25_zr = agg_dmr("25zr")
    dmr_25_hl = agg_dmr("25hl")
    rep_lin = agg_arch(data["stage_c_rep_lin"])
    gd_25_zr = agg_arch(data["stage_d_25_zr"])
    gd_25_hl = agg_arch(data["stage_d_25_hl"])
    sleb_25_zr = agg_arch(data["stage_a_25_zr"], keys=sleb_keys)
    sleb_25_hl = agg_arch(data["stage_a_25_hl"], keys=sleb_keys)

    lin_beats_zr = sum(data["stage_c_mchi_lin"][mk]["d4"] > mchi_25_zr_map[mk]["d4"] for mk in arch_keys)
    gd_beats_mchi = sum(data["stage_d_25_hl"][mk]["d4"] > mchi_25_hl_map[mk]["d4"] for mk in arch_keys)

    sleb_min = data["sleb_sel_min"]
    mchi_min = data["mchi_l40s_min"]

    panel_a_rows = [
        {
            "label": f"M-CHI-det Greedy\n(0-data, {mchi_min:.1f}m L40S)",
            "kind": "zr_lora",
            "zr": mchi_25_zr,
            "hl": mchi_25_hl,
            "col_zr": OI["blue_lt"],
            "col_hl": OI["blue"],
            "hero": True,
        },
        {
            "label": f"M-CHI-det + Linear\n(T=I+ΔT, 0 FT; {lin_beats_zr}/{n_archs} > ZR)",
            "kind": "linear",
            "lin": mchi_lin,
            "col": OI["teal"],
            "hero": True,
        },
        {
            "label": f"Depth-Matched Rand\n({n_archs}×3={3*n_archs} seeds, |Δd|≤.013)",
            "kind": "zr_lora",
            "zr": dmr_25_zr,
            "hl": dmr_25_hl,
            "col_zr": OI["slate_lt"],
            "col_hl": OI["slate"],
            "hero": False,
        },
        {
            "label": "ReplaceMe Linear\n(T=I+ΔT, 0 FT)",
            "kind": "linear",
            "lin": rep_lin,
            "col": OI["amber"],
            "hero": False,
        },
        {
            "label": f"GDPruner (NeurIPS '26)\n(Tail-KL; {gd_beats_mchi}/{n_archs} vs MCHI)",
            "kind": "zr_lora",
            "zr": gd_25_zr,
            "hl": gd_25_hl,
            "col_zr": OI["verm_lt"],
            "col_hl": OI["vermillion"],
            "hero": False,
        },
        {
            "label": f"Full-Cal SLEB ('24, n={n_sleb})\n(128×2048 AWS, {sleb_min:.0f}m)",
            "kind": "zr_lora",
            "zr": sleb_25_zr,
            "hl": sleb_25_hl,
            "col_zr": OI["brick_lt"],
            "col_hl": OI["brick"],
            "hero": False,
        },
    ]

    # --- Compute Panel B stats dynamically (8 archs x 3 seeds = 24 paired seeds) ---
    all_ddepth = []
    pb_regimes = []
    for reg, rlbl in [("15zr", "15% ZR"), ("25zr", "25% ZR"), ("25hl", "25% Healed")]:
        m_d4, r_d4, m_ga, r_ga, m_by_arch, r_by_arch = [], [], [], [], {}, {}
        m_d4_arch, r_d4_arch, m_ga_arch, r_ga_arch = [], [], [], []
        for mk, _, _, _, _, col in EXP20F_ARCHS:
            mm = data["stage_b_mchi"][(mk, reg)]
            m_by_arch[mk] = mm
            r_by_arch[mk] = []
            for s in (0, 1, 2):
                mr = data["stage_b_dmr"][(mk, reg, s)]
                r_by_arch[mk].append(mr)
                all_ddepth.append(abs(mm["mean_depth"] - mr["mean_depth"]))
                m_d4.append(mm["d4"]); r_d4.append(mr["d4"])
                m_ga.append(mm["ga"]); r_ga.append(mr["ga"])
            m_d4_arch.append(mm["d4"])
            r_d4_arch.append(float(np.mean([mr["d4"] for mr in r_by_arch[mk]])))
            m_ga_arch.append(mm["ga"])
            r_ga_arch.append(float(np.mean([mr["ga"] for mr in r_by_arch[mk]])))
        dd4 = np.asarray(m_d4) - np.asarray(r_d4)
        dga = np.asarray(m_ga) - np.asarray(r_ga)
        p_arch_d4 = float(sp_stats.wilcoxon(m_d4_arch, r_d4_arch).pvalue)
        p_arch_ga = float(sp_stats.wilcoxon(m_ga_arch, r_ga_arch).pvalue)
        p_24_d4 = float(sp_stats.wilcoxon(m_d4, r_d4).pvalue)
        p_24_ga = float(sp_stats.wilcoxon(m_ga, r_ga).pvalue)
        pb_regimes.append({
            "reg": reg, "label": rlbl,
            "m_by_arch": m_by_arch, "r_by_arch": r_by_arch,
            "m_d4_mean": float(np.mean(m_d4)), "r_d4_mean": float(np.mean(r_d4)),
            "d4_diff": float(np.mean(dd4)),
            "d4_wtl": wtl(m_d4, r_d4),
            "d4_wtl_arch": wtl(m_d4_arch, r_d4_arch),
            "d4_p_arch": p_arch_d4,
            "d4_p_24": p_24_d4,
            "m_ga_mean": float(np.mean(m_ga)), "r_ga_mean": float(np.mean(r_ga)),
            "ga_diff": float(np.mean(dga)),
            "ga_wtl": wtl(m_ga, r_ga),
            "ga_wtl_arch": wtl(m_ga_arch, r_ga_arch),
            "ga_p_arch": p_arch_ga,
            "ga_p_24": p_24_ga,
        })
    max_ddepth = max(all_ddepth)

    # Within-depth-matched-random (n=24 random seeds only) Arch FE + Depth partial rho
    dmr_fe_stats = {}
    for reg in ("25zr", "25hl"):
        archs_24, depths_24, mchi_24, nlp_24, d4_24 = [], [], [], [], []
        for mk, *_ in EXP20F_ARCHS:
            for s in (0, 1, 2):
                mr = data["stage_b_dmr"][(mk, reg, s)]
                archs_24.append(mk)
                depths_24.append(mr["mean_depth"])
                mchi_24.append(mr["mchi"])
                nlp_24.append(-math.log(mr["ppl"]))
                d4_24.append(mr["d4"])
        em = residualize_ols(mchi_24, archs_24, depths_24)
        ep = residualize_ols(nlp_24, archs_24, depths_24)
        ey = residualize_ols(d4_24, archs_24, depths_24)
        rm, pm = safe_spearman(em, ey)
        rp, pp = safe_spearman(ep, ey)
        dmr_fe_stats[reg] = {"r_mchi": rm, "p_mchi": pm, "r_ppl": rp, "p_ppl": pp}

    # --- Print verified dynamic audit summary ---
    print("=" * 92)
    print(f"[Fig 6A] 25% SOTA Head-to-Head ({n_archs}/{n_archs} Archs, disjoint_haystack=True, SLEB n={n_sleb} AWS):")
    print(f"  Intact BF16 ({n_archs}/{n_archs}): Down4={intact_d4:.1f}%, G+A={intact_ga:.1f}%, gPPL={intact_gppl:.2f}")
    for row in panel_a_rows:
        nm = row["label"].replace("\n", " ")
        if row["kind"] == "zr_lora":
            z, h = row["zr"], row["hl"]
            print(f"  {nm:50s} | D4 {z['d4']:4.1f}->{h['d4']:4.1f}% | G+A {z['ga']:4.1f}->{h['ga']:4.1f}% | gPPL {z['gppl']:4.1f}->{h['gppl']:4.1f}")
        else:
            l = row["lin"]
            print(f"  {nm:50s} | D4 {l['d4']:4.1f}%     | G+A {l['ga']:4.1f}%     | gPPL {l['gppl']:4.1f}")
    print(f"  M-CHI+Linear > M-CHI ZR: {lin_beats_zr}/{n_archs} archs | GDPruner > M-CHI HL: {gd_beats_mchi}/{n_archs} archs")
    print(f"\n[Fig 6B] Depth-Matched Random Kill-Test (max|ΔDepth|={max_ddepth:.4f}, {n_archs}/{n_archs} Archs, {3*n_archs} Paired Seeds):")
    for rg in pb_regimes:
        print(
            f"  {rg['label']:10s} | D4: {rg['m_d4_mean']:4.1f} vs {rg['r_d4_mean']:4.1f} ({rg['d4_diff']:+5.1f}pp, "
            f"arch {rg['d4_wtl_arch'][0]}/{n_archs} p_arch={rg['d4_p_arch']:.4f}, 24s {rg['d4_wtl']} p_24={rg['d4_p_24']:.2e}) "
            f"| G+A: {rg['m_ga_mean']:4.1f} vs {rg['r_ga_mean']:4.1f} ({rg['ga_diff']:+5.1f}pp, "
            f"arch {rg['ga_wtl_arch'][0]}/{n_archs} p_arch={rg['ga_p_arch']:.4f}, 24s {rg['ga_wtl']} p_24={rg['ga_p_24']:.2e})"
        )
    for reg, st in dmr_fe_stats.items():
        print(f"  Within-DMR FE+Depth (n={3*n_archs}, {reg}): M-CHI rho={st['r_mchi']:+.3f} (p={st['p_mchi']:.2e}) vs -lnPPL rho={st['r_ppl']:+.3f} (p={st['p_ppl']:.4f})")
    print("\n[Fig 6C] Stage E LongPPL (n=163) Head-to-Head:")
    for lbl, st in data["panel_c"]:
        v = st["vals"]
        s2a = f", 2A={v['two_axis']:+.3f} (p_2a_lp={st['p_2a_vs_lp']:.4f})" if "two_axis" in v else ""
        print(f"  {lbl.replace(chr(10),' '):28s} | MCHI={v['mchi']:+.3f}{s2a}, LPPL={v['longppl']:+.3f} (p_m_lp={st['p_mchi_vs_lp']:.4f}), WT2={v['wt2']:+.3f} (p_m_wt2={st['p_mchi_vs_wt2']:.4f})")
    print(f"\n[Fig 6D] W42+W44 (gsm8k_clean_wt2, n={len(W42_W44_ARCHS)}) & W41 (r=64 vs r=16, n={len(W41_ARCHS)}):")
    for meth in ("mchi_det_greedy", "shortgpt_bi", "sleb_ppl_greedy"):
        r = data["w42"][meth]
        print(f"  W42+W44 {meth:16s}: GSM={np.mean(r['gsm_aft']):4.1f}%, ARC={np.mean(r['arc_aft']):4.1f}% (ΔBef={np.mean(r['arc_aft'])-np.mean(r['arc_bef']):+.1f}pp), D4={np.mean(r['d4_aft']):4.1f}%")
    for meth in ("mchi_det_greedy", "wt2_kld_greedy", "sleb_ppl_greedy"):
        r = data["w41"][meth]
        print(f"  W41     {meth:16s}: r=16 D4={np.mean(r['d4_16']):4.1f}% -> r=64 D4={np.mean(r['d4_64']):4.1f}%")
    print("=" * 92)

    # =======================================================================
    # Build 2x2 Publication Canvas
    # =======================================================================
    fig = plt.figure(figsize=(18.8, 12.6), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.15, 1.00],
        height_ratios=[1.07, 0.95],
        wspace=0.175, hspace=0.43,
        left=0.116, right=0.986, top=0.896, bottom=0.066,
    )

    # -----------------------------------------------------------------------
    # PANEL A: 25% SOTA Head-to-Head (A1: Down4 | A2: Pure Non-Needle G+A)
    # -----------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.20, 1.02], wspace=0.075)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)

    n_rows = len(panel_a_rows)
    ys = np.arange(n_rows)[::-1]  # Top row = M-CHI-det Greedy
    bh = 0.31

    # Subtle alternating row bands for Swiss-archival scannability
    for yi in range(n_rows):
        bg_col = "#F0F9FF" if yi >= n_rows - 2 else ("#F8FAFC" if yi % 2 == 0 else "#FFFFFF")
        alpha_bg = 0.55 if yi >= n_rows - 2 else 0.75
        ax_a1.axhspan(yi - 0.48, yi + 0.48, color=bg_col, alpha=alpha_bg, zorder=0)
        ax_a2.axhspan(yi - 0.48, yi + 0.48, color=bg_col, alpha=alpha_bg, zorder=0)

    # Intact reference line on A1 — placed cleanly in open white space at mid-right (y=2.0)
    ax_a1.axvline(intact_d4, color="#64748B", ls=":", lw=1.15, zorder=1)
    ax_a1.text(
        intact_d4 + 1.5, 2.0, f"Intact\nBF16\n({intact_d4:.1f}%)",
        ha="left", va="center", fontsize=6.4, style="italic", fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    for idx, row in enumerate(panel_a_rows):
        y = ys[idx]
        if row["kind"] == "zr_lora":
            zr, hl = row["zr"], row["hl"]
            # Top slim bar = Zero-Repair (hatched light), Bottom slim bar = +200w LoRA (solid rich)
            for ax, key in ((ax_a1, "d4"), (ax_a2, "ga")):
                ax.barh(
                    y + bh / 2.0 + 0.015, zr[key], height=bh,
                    color=row["col_zr"], edgecolor="#334155", linewidth=0.65,
                    hatch="///", alpha=0.92, zorder=3,
                )
                ax.barh(
                    y - bh / 2.0 - 0.015, hl[key], height=bh,
                    color=row["col_hl"], edgecolor="#0F172A" if row["hero"] else "#334155",
                    linewidth=1.1 if row["hero"] else 0.75, alpha=0.96, zorder=3,
                )
            # Value + gPPL labels on A1 (Down4)
            ax_a1.text(
                zr["d4"] + 1.1, y + bh / 2.0 + 0.015,
                f"{zr['d4']:.1f}% (gPPL {zr['gppl']:.1f})",
                ha="left", va="center", fontsize=6.25, color="#334155",
                bbox=dict(boxstyle="round,pad=0.04", facecolor="#FFFFFF", edgecolor="none", alpha=0.75),
                zorder=6,
            )
            hl_col = OI["blue"] if row["hero"] else (OI["crimson"] if idx >= 4 else "#1E293B")
            ax_a1.text(
                hl["d4"] + 1.1, y - bh / 2.0 - 0.015,
                f"{hl['d4']:.1f}% (gPPL {hl['gppl']:.1f})",
                ha="left", va="center", fontsize=6.45,
                fontweight="bold",
                color=hl_col,
                bbox=dict(boxstyle="round,pad=0.04", facecolor="#FFFFFF", edgecolor="none", alpha=0.75),
                zorder=6,
            )
            # Value labels on A2 (G+A)
            ax_a2.text(
                zr["ga"] + 1.0, y + bh / 2.0 + 0.015, f"{zr['ga']:.1f}%",
                ha="left", va="center", fontsize=6.35, color="#334155", zorder=6,
            )
            ax_a2.text(
                hl["ga"] + 1.0, y - bh / 2.0 - 0.015, f"{hl['ga']:.1f}%",
                ha="left", va="center", fontsize=6.55,
                fontweight="bold",
                color=hl_col, zorder=6,
            )
        else:
            lin = row["lin"]
            for ax, key in ((ax_a1, "d4"), (ax_a2, "ga")):
                ax.barh(
                    y, lin[key], height=bh * 1.28,
                    color=row["col"], edgecolor="#065F46" if row["hero"] else "#78350F",
                    linewidth=1.05 if row["hero"] else 0.8, alpha=0.95, zorder=3,
                )
            tcol = "#065F46" if row["hero"] else "#92400E"
            ax_a1.text(
                lin["d4"] + 1.1, y, f"{lin['d4']:.1f}% (gPPL {lin['gppl']:.1f})",
                ha="left", va="center", fontsize=6.45, fontweight="bold", color=tcol,
                bbox=dict(boxstyle="round,pad=0.04", facecolor="#FFFFFF", edgecolor="none", alpha=0.75),
                zorder=6,
            )
            ax_a2.text(
                lin["ga"] + 1.0, y, f"{lin['ga']:.1f}%",
                ha="left", va="center", fontsize=6.55, fontweight="bold", color=tcol, zorder=6,
            )

    ax_a1.set_yticks(ys)
    ax_a1.set_yticklabels([r["label"] for r in panel_a_rows], fontsize=7.55)
    for tick_lbl, row in zip(ax_a1.get_yticklabels(), panel_a_rows):
        if row["hero"]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(OI["navy"])
        else:
            tick_lbl.set_color("#334155")

    ax_a1.set_xlim(0, 114)
    ax_a1.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a1.set_xlabel(f"{n_archs}-Arch Mean Down4 (%) [SLEB: n={n_sleb} AWS]", fontsize=8.1, fontweight="bold")
    ax_a1.set_title("A1. Down4 Accuracy & gPPL", loc="left", fontsize=8.6, color=OI["navy"], pad=5)
    ax_a1.set_ylim(-0.62, n_rows - 0.35)

    ax_a2.set_xlim(0, 62)
    ax_a2.set_xticks([0, 15, 30, 45, 60])
    ax_a2.set_xlabel("Pure Non-Needle G+A (%)", fontsize=8.1, fontweight="bold")
    ax_a2.set_title("A2. Non-Needle (GSM8K+ARC)", loc="left", fontsize=8.6, color=OI["navy"], pad=5)
    ax_a2.tick_params(axis="y", labelleft=False)

    # Compact fluency-vs-circuit callout cleanly in open bottom-right of A2 (x=28..61, y=0..1.7)
    ax_a2.text(
        0.985, 0.032,
        "Fluency–Circuit Inversion:\n"
        f"GDPR ({n_archs}/{n_archs}): gPPL {gd_25_hl['gppl']:.1f}, −{mchi_25_hl['ga'] - gd_25_hl['ga']:.1f}pp G+A\n"
        f"SLEB (n={n_sleb}): gPPL {sleb_25_hl['gppl']:.1f}, −{mchi_4_hl['ga'] - sleb_25_hl['ga']:.1f}pp* G+A\n"
        f"Cal: {sleb_min:.0f}m vs {mchi_min:.1f}m L40S (*4-arch)",
        transform=ax_a2.transAxes, ha="right", va="bottom",
        fontsize=5.85, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.85, alpha=0.96),
        zorder=8,
    )

    # Clean horizontal Panel A legend below A1/A2 (zero overlap with bars or Panel C title)
    a_leg = [
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#334155", hatch="///", lw=0.6, label="Zero-Repair (ZR)"),
        mpatches.Patch(facecolor="#475569", edgecolor="#0F172A", lw=0.8, label="+200w WT2 LoRA (r=16)"),
        mpatches.Patch(facecolor=OI["teal"], edgecolor="#065F46", lw=0.8, label="Linear T=I+ΔT (0 FT)"),
    ]
    ax_a1.legend(
        handles=a_leg, loc="upper left", bbox_to_anchor=(0.0, -0.148),
        ncol=3, columnspacing=1.0, handlelength=1.45, handletextpad=0.38,
        fontsize=6.85, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    # -----------------------------------------------------------------------
    # PANEL B: Depth-Matched Random Kill-Test (8/8 Archs, 24 Paired Seeds)
    # -----------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    seed_jitters = (-0.038, 0.0, 0.038)
    for ax_b, metric, ylabel, title_b, ylim_b, yticks_b in [
        (ax_b1, "d4", "Down4 Mean (%)", f"B1. Down4 ({3*n_archs} Paired Seeds)", (0, 114), [0, 20, 40, 60, 80]),
        (ax_b2, "ga", "Non-Needle G+A (%)", "B2. Pure Non-Needle G+A", (0, 99), [0, 20, 40, 60, 80]),
    ]:
        xs_reg = np.arange(len(pb_regimes), dtype=float)
        # Compute dynamic vertical stagger if adjacent regime mean pills are close in y
        r_y_nudge = [0.0] * len(pb_regimes)
        m_y_nudge = [0.0] * len(pb_regimes)
        for ri in range(len(pb_regimes) - 1):
            mmu_cur = pb_regimes[ri][f"m_{metric}_mean"]
            rmu_nxt = pb_regimes[ri + 1][f"r_{metric}_mean"]
            if abs(mmu_cur - rmu_nxt) < 4.5:
                m_y_nudge[ri] += 2.2
                r_y_nudge[ri + 1] -= 2.2

        for ri, rg in enumerate(pb_regimes):
            x_rand = ri - 0.155
            x_mchi = ri + 0.155
            ax_b.axvspan(ri - 0.43, ri + 0.43, color="#F8FAFC" if ri % 2 == 0 else "#F0F9FF", alpha=0.55, zorder=0)

            for mk, _, _, _, _, col in EXP20F_ARCHS:
                ym = rg["m_by_arch"][mk][metric]
                yrs = [mr[metric] for mr in rg["r_by_arch"][mk]]
                yr_mean = float(np.mean(yrs))
                # Faint individual seed slopes + small open seed dots (24 paired seeds)
                for si, yr in enumerate(yrs):
                    xr_j = x_rand + seed_jitters[si]
                    ax_b.plot([xr_j, x_mchi], [yr, ym], color=col, lw=0.45, alpha=0.18, zorder=1)
                    ax_b.scatter(
                        xr_j, yr, s=11, facecolor="#FFFFFF", edgecolor=col,
                        linewidths=0.75, alpha=0.52, marker="o", zorder=3,
                    )
                # Crisp 8-arch mean slope + arch-mean open circle -> solid M-CHI circle
                ax_b.plot([x_rand, x_mchi], [yr_mean, ym], color=col, lw=1.05, alpha=0.72, zorder=2)
                ax_b.scatter(
                    x_rand, yr_mean, s=26, facecolor="#FFFFFF", edgecolor=col,
                    linewidths=1.25, marker="o", zorder=4,
                )
                ax_b.scatter(
                    x_mchi, ym, s=34, facecolor=col, edgecolor="#0F172A",
                    linewidths=0.75, marker="o", zorder=5,
                )

            # Group grand-mean bars & connecting bold arrow
            rmu = rg[f"r_{metric}_mean"]
            mmu = rg[f"m_{metric}_mean"]
            ax_b.plot([x_rand - 0.062, x_rand + 0.062], [rmu, rmu], color=OI["navy"], lw=2.3, zorder=6)
            ax_b.plot([x_mchi - 0.062, x_mchi + 0.062], [mmu, mmu], color=OI["blue"], lw=2.5, zorder=6)
            ax_b.annotate(
                "", xy=(x_mchi - 0.022, mmu), xytext=(x_rand + 0.022, rmu),
                arrowprops=dict(arrowstyle="-|>", color=OI["navy"], lw=1.35, alpha=0.88),
                zorder=6,
            )

            # Place mean labels cleanly in outer gutters with opaque pill (zero dot/pill collision)
            ax_b.text(
                x_rand - 0.078, rmu + r_y_nudge[ri],
                f"{rmu:.1f}", ha="right", va="center", fontsize=5.95, fontweight="bold",
                color=OI["mid"],
                bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.4, alpha=0.93),
                zorder=7,
            )
            ax_b.text(
                x_mchi + 0.078, mmu + m_y_nudge[ri],
                f"{mmu:.1f}", ha="left", va="center", fontsize=6.1, fontweight="bold",
                color=OI["blue"],
                bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="#93C5FD", lw=0.45, alpha=0.95),
                zorder=7,
            )

            # Top significance badge per regime (both 8-arch p_arch AND 24-seed p_24!)
            diff = rg[f"{metric}_diff"]
            w, t, l = rg[f"{metric}_wtl"]
            wa, ta, la = rg[f"{metric}_wtl_arch"]
            pa = rg[f"{metric}_p_arch"]
            p24 = rg[f"{metric}_p_24"]
            is_sweep = (wa == n_archs and la == 0)
            badge_y = ylim_b[1] - 1.8
            badge_txt = (
                f"{diff:+.1f}pp ({w}-{t}-{l})\n"
                f"p₈={fmt_p_arch(pa)}{p_stars(pa)}\n"
                f"p₂₄={fmt_p_compact(p24)}{p_stars(p24)}"
            )
            ax_b.text(
                ri, badge_y, badge_txt,
                ha="center", va="top", fontsize=5.65, fontweight="bold",
                color=OI["crimson"] if is_sweep else OI["blue"],
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="#FEF2F2" if is_sweep else "#F0F9FF",
                    edgecolor=OI["crimson"] if is_sweep else OI["blue"],
                    lw=0.9 if is_sweep else 0.75, alpha=0.96,
                ),
                zorder=8,
            )

        ax_b.set_xticks(xs_reg)
        ax_b.set_xticklabels([rg["label"] for rg in pb_regimes], fontsize=7.8, fontweight="bold")
        ax_b.set_xlim(-0.68, len(pb_regimes) - 0.32)
        ax_b.set_ylim(*ylim_b)
        ax_b.set_yticks(yticks_b)
        ax_b.set_ylabel(ylabel, fontsize=8.3, fontweight="bold")
        ax_b.set_title(title_b, loc="left", fontsize=8.55, color=OI["navy"], pad=5)

    # Crisp Within-DM-Rand (n=24, Arch FE + Depth) callout box strictly in open upper-right of B2
    fe_zr = dmr_fe_stats["25zr"]
    fe_hl = dmr_fe_stats["25hl"]
    fe_box = (
        f"Within DM-Rand (n={3*n_archs}, Arch FE+Depth):\n"
        f"25% ZR: M-CHI ρ={fe_zr['r_mchi']:+.3f}{sig_tag(fe_zr['p_mchi'])}, −lnPPL {fe_zr['r_ppl']:+.3f}{sig_tag(fe_zr['p_ppl'])}\n"
        f"25% Hl: M-CHI ρ={fe_hl['r_mchi']:+.3f}{sig_tag(fe_hl['p_mchi'])}, −lnPPL {fe_hl['r_ppl']:+.3f}{sig_tag(fe_hl['p_ppl'])}"
    )
    ax_b2.text(
        0.985, 0.742, fe_box,
        transform=ax_b2.transAxes, ha="right", va="top",
        fontsize=5.45, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.19", facecolor="#FFFBEB", edgecolor=OI["amber"], lw=0.85, alpha=0.97),
        zorder=9,
    )

    # Compact 2-row architecture + open/solid legend below B1/B2 (well above Panel D!)
    b_handles = [
        mlines.Line2D([], [], color="none", marker="o", ms=5.0, mfc="#FFFFFF", mec="#334155", mew=1.15, label="DM-Rand (μ+3s)"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc="#475569", mec="#0F172A", mew=0.8, label="M-CHI-det"),
    ] + [
        mlines.Line2D([], [], color="none", marker="o", ms=4.8, mfc=col, mec="#334155", mew=0.5, label=lbl)
        for _, _, _, _, lbl, col in EXP20F_ARCHS
    ]
    ax_b1.legend(
        handles=b_handles, loc="upper left", bbox_to_anchor=(-0.03, -0.140),
        ncol=5, columnspacing=0.65, handletextpad=0.22, labelspacing=0.28, fontsize=6.25,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    # -----------------------------------------------------------------------
    # PANEL C: LongPPL (ICLR '25, Oracle Parent Judge, n=163) Head-to-Head
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    pc_groups = data["panel_c"]
    n_cg = len(pc_groups)
    xc = np.arange(n_cg, dtype=float)

    ax_c.axvspan(-0.48, 2.48, color="#F8FAFC", alpha=0.70, zorder=0)
    ax_c.axvspan(2.52, 4.48, color="#FEF2F2", alpha=0.35, zorder=0)
    ax_c.axvline(2.5, color="#94A3B8", ls="--", lw=1.0, zorder=1)
    ax_c.axhline(0.0, color="#334155", lw=0.95, zorder=2)

    c_style = {
        "mchi":     ("M-CHI-det (0-data)",        OI["blue"],       "#0F172A", 1.05),
        "two_axis": ("TwoAxis_n1 (M-CHI + KLD)",  OI["teal"],       "#065F46", 0.95),
        "longppl":  ("LongPPL (ICLR '25 Oracle)", OI["vermillion"], "#7C2D12", 0.75),
        "wt2":      ("WT2-PPL (Short Context)",   OI["amber"],      "#78350F", 0.70),
    }

    bw_c = 0.192
    bar_x_pos: dict[tuple[int, str], float] = {}

    for gi, (glbl, st) in enumerate(pc_groups):
        keys = ["mchi", "two_axis", "longppl", "wt2"] if "two_axis" in st["vals"] else ["mchi", "longppl", "wt2"]
        offs = (np.arange(len(keys)) - (len(keys) - 1) / 2.0) * (bw_c + 0.022)
        for ki, k in enumerate(keys):
            xi = gi + offs[ki]
            val = st["vals"][k]
            bar_x_pos[(gi, k)] = xi
            _, fcol, ecol, lw = c_style[k]
            ax_c.bar(xi, val, width=bw_c, color=fcol, edgecolor=ecol, linewidth=lw, alpha=0.94, zorder=3)
            txt = f"{val:+.2f}".replace("-", "−")
            if val >= 0:
                ax_c.text(
                    xi, val + 0.022, txt, ha="center", va="bottom",
                    fontsize=6.15, fontweight="bold" if k in ("mchi", "two_axis") else "normal",
                    color=OI["blue"] if k == "mchi" else ("#065F46" if k == "two_axis" else "#334155"),
                    zorder=6,
                )
            else:
                ax_c.text(
                    xi, val - 0.026, txt, ha="center", va="top",
                    fontsize=6.15, fontweight="bold", color=OI["crimson"], zorder=6,
                )

    def draw_c_bracket(x1: float, x2: float, y: float, h: float, text: str, col: str) -> None:
        ax_c.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=col, lw=0.95, zorder=7)
        ax_c.text(
            0.5 * (x1 + x2), y + 0.015, text,
            ha="center", va="bottom", fontsize=6.15, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.11", facecolor="#FFFFFF", edgecolor=col, lw=0.65, alpha=0.96),
            zorder=8,
        )

    p0_wt2 = pc_groups[0][1]["p_mchi_vs_wt2"]
    draw_c_bracket(
        bar_x_pos[(0, "mchi")], bar_x_pos[(0, "wt2")], 1.055, 0.028,
        f"vs WT2: p={p0_wt2:.4f}{p_stars(p0_wt2)}", OI["blue"],
    )
    p1_2a = pc_groups[1][1]["p_2a_vs_lp"]
    p1_m  = pc_groups[1][1]["p_mchi_vs_lp"]
    draw_c_bracket(
        bar_x_pos[(1, "two_axis")], bar_x_pos[(1, "longppl")], 1.055, 0.028,
        f"2A vs LPPL: p={p1_2a:.4f}{p_stars(p1_2a)}\nM-CHI: p={p1_m:.3f}{p_stars(p1_m)}", OI["teal"],
    )
    p2_2a = pc_groups[2][1]["p_2a_vs_lp"]
    draw_c_bracket(
        bar_x_pos[(2, "two_axis")], bar_x_pos[(2, "longppl")], 1.055, 0.028,
        f"2A vs LPPL: p={p2_2a:.3f}{p_stars(p2_2a)}", OI["teal"],
    )
    p3_m = pc_groups[3][1]["p_mchi_vs_lp"]
    draw_c_bracket(
        bar_x_pos[(3, "mchi")], bar_x_pos[(3, "longppl")], 0.94, 0.028,
        f"vs LPPL: p={p3_m:.4f}{p_stars(p3_m)}", OI["blue"],
    )
    p4_m = pc_groups[4][1]["p_mchi_vs_lp"]
    draw_c_bracket(
        bar_x_pos[(4, "mchi")], bar_x_pos[(4, "longppl")], 0.94, 0.028,
        f"vs LPPL: p={p4_m:.3f}{p_stars(p4_m)}", OI["blue"],
    )

    ax_c.text(1.0, -0.545, "Half-1: Quantization & KV/Head Regimes", ha="center", va="bottom",
              fontsize=6.85, style="italic", fontweight="bold", color="#475569")
    ax_c.text(3.5, -0.545, "Half-2: Fixed-Budget Depth Pruning", ha="center", va="bottom",
              fontsize=6.85, style="italic", fontweight="bold", color=OI["crimson"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for lbl, _ in pc_groups], fontsize=7.6, fontweight="bold")
    ax_c.set_xlim(-0.54, n_cg - 0.46)
    ax_c.set_ylim(-0.59, 1.25)
    ax_c.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Spearman ρ vs Held-Out Accuracy", fontsize=8.4, fontweight="bold")

    c_handles = [
        mpatches.Patch(facecolor=fcol, edgecolor=ecol, lw=lw, label=lbl)
        for lbl, fcol, ecol, lw in c_style.values()
    ]
    ax_c.legend(
        handles=c_handles, loc="lower left", bbox_to_anchor=(0.008, 0.09),
        ncol=2, columnspacing=0.85, handletextpad=0.35, fontsize=6.6,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # -----------------------------------------------------------------------
    # PANEL D: W42+W44 (gsm8k_clean_wt2, n=5) & W41 (LoRA r=64 vs r=16, n=3)
    # -----------------------------------------------------------------------
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[1.50, 1.04], wspace=0.14)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1], sharey=ax_d1)

    # --- D1: W42+W44 Clean Prompt-Masked gsm8k_clean_wt2 (5 Archs) ---
    w42 = data["w42"]
    n_w42 = len(W42_W44_ARCHS)
    d1_metrics = [("gsm_aft", "GSM8K"), ("arc_aft", "ARC-C\n(0-Collision)"), ("d4_aft", "Down4\nMean")]
    d1_meths = [
        ("mchi_det_greedy", "M-CHI-det", OI["blue"], "#0F172A", 1.05),
        ("shortgpt_bi",     "ShortGPT BI", OI["purple"], "#475569", 0.75),
        ("sleb_ppl_greedy", "SLEB ('24)", OI["brick"], "#7F1D1D", 0.80),
    ]
    xd1 = np.arange(len(d1_metrics), dtype=float)
    bw_d1 = 0.23
    offs_d1 = (-bw_d1 - 0.018, 0.0, bw_d1 + 0.018)

    ax_d1.axvspan(1 - 0.44, 1 + 0.44, color="#ECFDF5", alpha=0.55, zorder=0)
    for mi, (mkey, mlbl, fcol, ecol, lw) in enumerate(d1_meths):
        vals = [float(np.mean(w42[mkey][mk_metric])) for mk_metric, _ in d1_metrics]
        xs = xd1 + offs_d1[mi]
        ax_d1.bar(xs, vals, width=bw_d1, color=fcol, edgecolor=ecol, linewidth=lw, alpha=0.94, zorder=3)
        for xi, v, (mk_metric, _) in zip(xs, vals, d1_metrics):
            tcol = OI["blue"] if mkey == "mchi_det_greedy" else (OI["crimson"] if mkey == "sleb_ppl_greedy" else "#581C87")
            ax_d1.text(
                xi, v + 1.1, f"{v:.1f}", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=tcol, zorder=6,
            )
            if mk_metric == "arc_aft":
                d_arc = float(np.mean(w42[mkey]["arc_aft"]) - np.mean(w42[mkey]["arc_bef"]))
                ax_d1.text(
                    xi, v - 3.6, f"{d_arc:+.1f}", ha="center", va="top",
                    fontsize=5.6, fontweight="bold", color="#FFFFFF", zorder=7,
                )

    d_arcs = [float(np.mean(w42[m]["arc_aft"]) - np.mean(w42[m]["arc_bef"])) for m, *_ in d1_meths]
    ax_d1.text(
        1.0, 61.5,
        f"Prompt-masked fix:\n+{min(d_arcs):.1f}..+{max(d_arcs):.1f}pp vs Before!",
        ha="center", va="bottom", fontsize=5.95, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor=OI["teal"], lw=0.75, alpha=0.96),
        zorder=8,
    )
    w_d4_42 = wtl(w42["mchi_det_greedy"]["d4_aft"], w42["sleb_ppl_greedy"]["d4_aft"])
    diff_d4_42 = float(np.mean(w42["mchi_det_greedy"]["d4_aft"]) - np.mean(w42["sleb_ppl_greedy"]["d4_aft"]))
    y_br_d1 = 73.0
    x1_d1 = xd1[2] + offs_d1[0]
    x2_d1 = xd1[2] + offs_d1[2]
    ax_d1.plot([x1_d1, x1_d1, x2_d1, x2_d1], [y_br_d1 - 2.0, y_br_d1, y_br_d1, y_br_d1 - 2.0], color=OI["blue"], lw=1.0, zorder=7)
    ax_d1.text(
        0.5 * (x1_d1 + x2_d1), y_br_d1 + 1.0,
        f"+{diff_d4_42:.1f}pp ({w_d4_42[0]}-{w_d4_42[1]}-{w_d4_42[2]})",
        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.7, alpha=0.96),
        zorder=8,
    )

    ax_d1.set_xticks(xd1)
    ax_d1.set_xticklabels([lbl for _, lbl in d1_metrics], fontsize=7.8, fontweight="bold")
    ax_d1.set_xlim(-0.52, 2.52)
    ax_d1.set_ylim(0, 84)
    ax_d1.set_yticks([0, 20, 40, 60, 80])
    ax_d1.set_ylabel("Healed Accuracy (%)", fontsize=8.4, fontweight="bold")
    ax_d1.set_title(f"D1. W42+W44 Prompt-Masked (n={n_w42})", loc="left", fontsize=8.5, color=OI["navy"], pad=5)

    d1_leg = [mpatches.Patch(facecolor=fc, edgecolor=ec, lw=lw, label=lbl) for _, lbl, fc, ec, lw in d1_meths]
    ax_d1.legend(
        handles=d1_leg, loc="upper left", bbox_to_anchor=(0.01, 0.99),
        fontsize=6.3, handlelength=1.2, handletextpad=0.35, borderpad=0.28,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # --- D2: W41 4x-Rank LoRA r=64 vs Matched r=16 (3 Archs) ---
    w41 = data["w41"]
    d2_meths = [
        ("mchi_det_greedy", "M-CHI\ndet", OI["blue_lt"],  OI["blue"],  "#0F172A"),
        ("wt2_kld_greedy",  "WT2\nKLD",   OI["amber_lt"], OI["amber"], "#78350F"),
        ("sleb_ppl_greedy", "SLEB\n('24)",OI["brick_lt"], OI["brick"], "#7F1D1D"),
    ]
    xd2 = np.arange(len(d2_meths), dtype=float)
    bw_d2 = 0.30

    for mi, (mkey, mlbl, c16, c64, ec) in enumerate(d2_meths):
        v16 = float(np.mean(w41[mkey]["d4_16"]))
        v64 = float(np.mean(w41[mkey]["d4_64"]))
        x_l = xd2[mi] - bw_d2 / 2.0 - 0.028
        x_r = xd2[mi] + bw_d2 / 2.0 + 0.028
        ax_d2.bar(
            x_l, v16, width=bw_d2,
            color=c16, edgecolor="#475569", linewidth=0.65, hatch="///", alpha=0.92, zorder=3,
        )
        ax_d2.bar(
            x_r, v64, width=bw_d2,
            color=c64, edgecolor=ec, linewidth=1.05 if mkey == "mchi_det_greedy" else 0.8, alpha=0.96, zorder=3,
        )
        ax_d2.text(
            x_l, v16 + 1.0, f"{v16:.1f}",
            ha="center", va="bottom", fontsize=5.95, color="#475569", zorder=6,
        )
        ax_d2.text(
            x_r, v64 + 1.0, f"{v64:.1f}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=OI["blue"] if mkey == "mchi_det_greedy" else (OI["crimson"] if mkey == "sleb_ppl_greedy" else "#92400E"),
            zorder=6,
        )

    w_d4_41 = wtl(w41["mchi_det_greedy"]["d4_64"], w41["sleb_ppl_greedy"]["d4_64"])
    diff_d4_41 = float(np.mean(w41["mchi_det_greedy"]["d4_64"]) - np.mean(w41["sleb_ppl_greedy"]["d4_64"]))
    sleb_rank_gain = float(np.mean(w41["sleb_ppl_greedy"]["d4_64"]) - np.mean(w41["sleb_ppl_greedy"]["d4_16"]))
    y_br_d2 = 73.0
    x1_d2 = xd2[0] + bw_d2 / 2.0 + 0.028
    x2_d2 = xd2[2] + bw_d2 / 2.0 + 0.028
    ax_d2.plot([x1_d2, x1_d2, x2_d2, x2_d2], [y_br_d2 - 2.0, y_br_d2, y_br_d2, y_br_d2 - 2.0], color=OI["blue"], lw=1.0, zorder=7)
    ax_d2.text(
        0.5 * (x1_d2 + x2_d2), y_br_d2 + 1.0,
        f"+{diff_d4_41:.1f}pp ({w_d4_41[0]}-{w_d4_41[1]}-{w_d4_41[2]})",
        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.7, alpha=0.96),
        zorder=8,
    )
    ax_d2.text(
        0.97, 0.72,
        f"4× rank (r=64):\nSLEB {sleb_rank_gain:+.1f}pp only",
        transform=ax_d2.transAxes, ha="right", va="top",
        fontsize=6.0, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.75, alpha=0.96),
        zorder=8,
    )

    ax_d2.set_xticks(xd2)
    ax_d2.set_xticklabels([lbl for _, lbl, *_ in d2_meths], fontsize=7.6, fontweight="bold")
    ax_d2.set_xlim(-0.58, 2.58)
    ax_d2.tick_params(axis="y", labelleft=False)
    ax_d2.set_title("D2. W41 LoRA r=64 Down4 (n=3)", loc="left", fontsize=8.5, color=OI["navy"], pad=5)

    d2_leg = [
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#475569", hatch="///", lw=0.6, label="r=16 (WT2)"),
        mpatches.Patch(facecolor="#475569", edgecolor="#0F172A", lw=0.8, label="r=64 (4× rank)"),
    ]
    ax_d2.legend(
        handles=d2_leg, loc="lower right", bbox_to_anchor=(0.99, 0.02),
        fontsize=6.15, handlelength=1.2, handletextpad=0.32, borderpad=0.26,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # -----------------------------------------------------------------------
    # Super Panel Headers & Main Figure Title (Pixel-Aligned to Subplots)
    # -----------------------------------------------------------------------
    pos_a1 = ax_a1.get_position()
    pos_b1 = ax_b1.get_position()
    pos_c  = ax_c.get_position()
    pos_d1 = ax_d1.get_position()

    fig.text(
        0.50, 0.967,
        "SOTA Head-to-Head & Confound-Closure Kill-Tests: Circuit Integrity Beats Fluency, Depth Priors, Linear Replacement, and Rank Scaling",
        ha="center", va="center", fontsize=11.4, fontweight="bold", color=OI["navy"],
    )

    fig.text(
        pos_a1.x0, 0.927,
        f"A. 25% SOTA Head-to-Head ({n_archs}/{n_archs} Archs, Disjoint Haystack, T=I+ΔT Ridge)",
        fontsize=9.5, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_b1.x0, 0.927,
        f"B. Depth-Matched Random Kill-Test ({n_archs}/{n_archs} Archs, {3*n_archs} Paired Seeds, |Δd| ≤ {max_ddepth:.3f})",
        fontsize=9.5, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_c.x0, pos_c.y1 + 0.033,
        "C. LongPPL (ICLR '25, Oracle Parent Judge, n = 163) Diagnostic Head-to-Head",
        fontsize=9.5, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        pos_d1.x0, pos_c.y1 + 0.033,
        f"D. Prompt-Masked Healing (W42+W44, n={n_w42}) & 4× LoRA Rank Scaling (W41, n={len(W41_ARCHS)})",
        fontsize=9.5, fontweight="bold", color=OI["navy"],
    )

    # Save to both required locations at 300 DPI
    for out_path in OUT_PATHS:
        fig.savefig(out_path, dpi=300)
        print(f"Saved: {out_path}")
    plt.close(fig)


def main() -> None:
    data = load_all_panel_data()
    build_figure_6(data)


if __name__ == "__main__":
    main()
