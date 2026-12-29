"""Phase 3: Mid-Training Annealing -> SFT -> DPO -> RLVR Lifecycle & V4+N13 Double-Dissociation.

Tests Laws 4 & 5 of the Physics of Neuron Evolution across verified OLMo-3-7B and OLMo-2-7B
post-training lineages:

  Mode 1 (`atlas` — Law 4 Annealing Crystallization + Law 5 Frozen Skeleton):
    - Tracks Stage 1 (100%) -> Stage 2 (Annealing) -> [Base] -> SFT -> DPO -> RLVR
      (and for olmo3-7b, Base -> RL-Zero-Math bypassing SFT) on dual corpora:
        D_pre : WikiText-103 (256 docs x 192 tok; 32 in --smoke)
        D_post: GSM8K test prompt+solution pairs (256 seqs x 192 tok; 32 in --smoke)
    - Measures per stage & corpus:
        * Stage-1 top_1pct neuron identity preservation: Jaccard(Stage1, Stage_k)
        * F1(top_1pct), BPR_imm(bot_92.2pct), rot/nat KL(q=92.2%) (zero & mean ablation)
        * Law 4 Annealing metric: R_ang/rad = ||Delta w_hat|| / |Delta ln ||w|||
        * Law 5 Fisher-Valley metric: Pi_loc = E_{top-8% F1}[||Delta w_j||^2] / E_{bot-92% F1}[||Delta w_j||^2]
          and Spearman(Base F1(j), ||Delta w_j||^2)
        * Stratified by lexical (E_tok > 0.85) vs contextual (E_tok < 0.70) neurons.

  Mode 2 (`double_dissoc` — Direct V4 + N13 Bridge on Base -> RL-Zero-Math / Instruct):
    - On GSM8K test problems (n=128 full / 16 smoke, greedy decoding max_new_tokens=256) + WikiText-103 NLL:
        1. Quantile-Gated Ablation (q in {0.50, 0.75, 0.922}, native vs Haar-rotated across 4 probe layers
           AND all-32 layers at q=0.922): measures BOTH WikiText Delta% NLL AND GSM8K pass@1 + CoT answer-token KL.
        2. Dynamic Zone-Masked Delta W_RL Transplant: starting from W_base, applies Delta W_RL strictly
           to activations in Zone 1 (|a| > q_92.2) vs Zone 2 (|a| <= q_92.2) + matched-Frobenius random-mask control.

  Mode 3 (`spectral_regate` — SwiGLU Delta W_gate / Delta W_up / Delta W_down + Top-r SVD vs Top-k Neurons vs DARE 0.1%):
    - Computes exact Delta W = W_rl - W_base in fp32 across all layers:
        1. Singular-vector delocalization: effective rank (participation ratio) & native-basis excess kurtosis
           of top-16 singular vectors of Delta W_Stage2, Delta W_SFT, Delta W_RLVR.
        2. Causal 3-way SwiGLU transplant (Delta W_gate, Delta W_up, Delta W_down, gate+down, full MLP)
           evaluated on GSM8K pass@1 & teacher-forced answer-token KL.
        3. Top-r SVD (r in {4, 16, 64}) vs matched-Frobenius top-k neurons vs DARE random q=0.1% (1/q)
           evaluated on GSM8K pass@1 & teacher-forced answer-token KL.

Resumable atomic shards per (lineage, mode, stage) + automatic HF cache eviction between 7B models
so peak disk usage stays < 60 GB.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.stats import atomic_write_json


# ---------------------------------------------------------------------------
# Verified HuggingFace Lineages (queried via HF Hub API metadata)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StageSpec:
    name: str
    repo_id: str
    revision: str
    parent: Optional[str] = None  # Previous stage for weight-delta transitions


LINEAGE_SPECS: Dict[str, Dict[str, Any]] = {
    "olmo3-7b": {
        "family": "olmo3",
        "probe_layers": [4, 12, 20, 28],
        "n_layers": 32,
        "batch_size": 8,
        "stages": [
            StageSpec("stage1", "allenai/Olmo-3-1025-7B", "stage1-step1413814", parent=None),
            StageSpec("stage2", "allenai/Olmo-3-1025-7B", "stage2-step47684", parent="stage1"),
            StageSpec("base", "allenai/Olmo-3-1025-7B", "main", parent="stage2"),
            StageSpec("sft", "allenai/Olmo-3-7B-Think-SFT", "main", parent="base"),
            StageSpec("dpo", "allenai/Olmo-3-7B-Think-DPO", "main", parent="sft"),
            StageSpec("rlvr", "allenai/Olmo-3-7B-Think", "main", parent="dpo"),
            StageSpec("rl_zero_math", "allenai/Olmo-3.1-7B-RL-Zero-Math", "main", parent="base"),
        ],
        "double_dissoc_base": "base",
        "double_dissoc_rl": "rl_zero_math",
        "spectral_transitions": [
            ("stage2", "stage1", "stage2"),
            ("sft", "base", "sft"),
            ("rlvr_think", "dpo", "rlvr"),
            ("rl_zero_math", "base", "rl_zero_math"),
        ],
    },
    "olmo2-7b": {
        "family": "olmo2",
        "probe_layers": [4, 12, 20, 28],
        "n_layers": 32,
        "batch_size": 8,
        "stages": [
            StageSpec("stage1", "allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B", parent=None),
            StageSpec("stage2", "allenai/OLMo-2-1124-7B", "main", parent="stage1"),
            StageSpec("sft", "allenai/OLMo-2-1124-7B-SFT", "main", parent="stage2"),
            StageSpec("dpo", "allenai/OLMo-2-1124-7B-DPO", "main", parent="sft"),
            StageSpec("rlvr", "allenai/OLMo-2-1124-7B-Instruct", "main", parent="dpo"),
        ],
        "double_dissoc_base": "stage2",
        "double_dissoc_rl": "rlvr",
        "spectral_transitions": [
            ("stage2", "stage1", "stage2"),
            ("sft", "stage2", "sft"),
            ("rlvr", "stage2", "rlvr"),
        ],
    },
}

DEFAULT_Q_LEVELS: Tuple[float, ...] = (0.50, 0.75, 0.922)
DEFAULT_SVD_RANKS: Tuple[int, ...] = (4, 16, 64)
DEFAULT_DARE_KEEP_PROB: float = 0.001  # 0.1%


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [P3] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure Math & Parsing Primitives (strictly fp32 / fp64, CPU-unit-tested)
# ---------------------------------------------------------------------------

def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last \\boxed{...} expression, supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def normalize_numeric_answer(raw: Optional[str]) -> Optional[float]:
    """Normalize a numeric/fraction/currency string to float, or None if unparseable."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Strip LaTeX wrappers like \text{...}, \mathrm{...}, $, %, commas, trailing punctuation
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    # Handle \frac{a}{b} or \dfrac{a}{b}
    frac_m = re.fullmatch(r"[-+]?\\d?frac\{([^}]+)\}\{([^}]+)\}", s.replace(" ", ""))
    if frac_m:
        sign = -1.0 if s.lstrip().startswith("-") else 1.0
        num = normalize_numeric_answer(frac_m.group(1))
        den = normalize_numeric_answer(frac_m.group(2))
        if num is not None and den is not None and abs(den) > 1e-12:
            return sign * abs(num) / den
        return None
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = s.rstrip(".,;:!?")
    # Handle simple a/b fraction
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?\s*/\s*[-+]?\d+(?:\.\d+)?", s):
        parts = s.split("/")
        den = float(parts[1].strip())
        if abs(den) > 1e-12:
            return float(parts[0].strip()) / den
        return None
    # Direct float parse
    try:
        val = float(s)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    # Extract last numeric token inside the candidate string
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?", s)
    if matches:
        try:
            val = float(matches[-1])
            if math.isfinite(val):
                return val
        except ValueError:
            pass
    return None


def extract_gsm8k_answer(text: str) -> Optional[float]:
    """Extract final numeric answer from GSM8K gold or model completion.

    Priority:
      1. Last \\boxed{...}
      2. Last #### <answer>
      3. Explicit 'final answer is' / 'answer:' line
      4. Fallback: last standalone number in text
    """
    if not text:
        return None

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        val = normalize_numeric_answer(boxed)
        if val is not None:
            return val

    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        val = normalize_numeric_answer(hash_matches[-1])
        if val is not None:
            return val

    phrase_matches = re.findall(
        r"(?:final\s+answer\s+is|the\s+answer\s+is|answer\s*:)\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        val = normalize_numeric_answer(phrase_matches[-1])
        if val is not None:
            return val

    # Fallback: last number in text (strip commas inside numbers first)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if nums:
        return normalize_numeric_answer(nums[-1])
    return None


def is_gsm8k_correct(pred_text: str, gold_text: str, tol: float = 1e-4) -> bool:
    """Return True iff parsed numeric prediction matches parsed numeric gold answer."""
    pred = extract_gsm8k_answer(pred_text)
    gold = extract_gsm8k_answer(gold_text)
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= tol * max(1.0, abs(gold))


def kl_div_from_logits_fp32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact KL(P || Q) in fp32 over the last (vocab) dimension."""
    log_p = F.log_softmax(logits_p.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_q.to(torch.float32), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


def compute_angular_radial_velocity(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Compute Law 4 Angular-to-Radial Velocity Ratio R_ang/rad = ||Delta w_hat|| / |Delta ln ||w|||.

    Args:
        w_a: [d_mlp, d_in] weights at stage A (converted to fp32).
        w_b: [d_mlp, d_in] weights at stage B (converted to fp32).

    Returns:
        Dict with per-neuron arrays and robust summary statistics (ratio_of_medians,
        ratio_of_means, median_ratio, mean_angular_step, mean_radial_step, mean_geodesic_rad).
    """
    wa = w_a.detach().to(torch.float32)
    wb = w_b.detach().to(torch.float32)
    if wa.shape != wb.shape or wa.ndim != 2:
        raise ValueError(f"Expected matching 2D weight shapes, got {tuple(wa.shape)} vs {tuple(wb.shape)}")

    ra = torch.linalg.norm(wa, dim=-1).clamp_min(eps)
    rb = torch.linalg.norm(wb, dim=-1).clamp_min(eps)

    wa_hat = wa / ra.unsqueeze(-1)
    wb_hat = wb / rb.unsqueeze(-1)

    d_ang = torch.linalg.norm(wb_hat - wa_hat, dim=-1)
    cos_sim = torch.sum(wa_hat * wb_hat, dim=-1).clamp(-1.0, 1.0)
    d_psi = torch.acos(cos_sim)
    d_rad = torch.abs(torch.log(rb) - torch.log(ra))

    d_ang_np = d_ang.cpu().numpy().astype(np.float64)
    d_rad_np = d_rad.cpu().numpy().astype(np.float64)
    d_psi_np = d_psi.cpu().numpy().astype(np.float64)

    ratio_per_neuron = d_ang_np / np.maximum(d_rad_np, eps)
    med_ang = float(np.median(d_ang_np))
    med_rad = float(np.median(d_rad_np))
    mean_ang = float(np.mean(d_ang_np))
    mean_rad = float(np.mean(d_rad_np))

    return {
        "r_ang_rad_ratio_of_medians": float(med_ang / max(med_rad, eps)),
        "r_ang_rad_ratio_of_means": float(mean_ang / max(mean_rad, eps)),
        "r_ang_rad_median_of_ratios": float(np.median(ratio_per_neuron)),
        "mean_d_ang": mean_ang,
        "median_d_ang": med_ang,
        "mean_d_rad": mean_rad,
        "median_d_rad": med_rad,
        "mean_d_psi_rad": float(np.mean(d_psi_np)),
        "per_neuron_d_ang": d_ang_np,
        "per_neuron_d_rad": d_rad_np,
        "per_neuron_ratio": ratio_per_neuron,
    }


def compute_fisher_valley_metrics(
    base_f1: np.ndarray,
    delta_w_sq_norms: np.ndarray,
    top_frac: float = 0.08,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Compute Law 5 Post-Training Localization Number Pi_loc and Spearman(Base F1, ||Delta w_j||^2).

    Pi_loc = E_{j in top-8% F1}[||Delta w_j||^2] / E_{j in bot-92% F1}[||Delta w_j||^2].
    """
    f1 = np.asarray(base_f1, dtype=np.float64).reshape(-1)
    dw2 = np.asarray(delta_w_sq_norms, dtype=np.float64).reshape(-1)
    if f1.shape != dw2.shape or f1.size < 2:
        raise ValueError(f"Expected matching 1D arrays of length >= 2, got {f1.shape} and {dw2.shape}")
    if not (0.0 < top_frac < 1.0):
        raise ValueError(f"top_frac must be in (0, 1), got {top_frac}")

    n = f1.size
    k_top = max(1, min(n - 1, int(round(top_frac * n))))
    order = np.argsort(f1)
    bot_idx = order[: n - k_top]
    top_idx = order[n - k_top :]

    mean_top = float(np.mean(dw2[top_idx]))
    mean_bot = float(np.mean(dw2[bot_idx]))
    med_top = float(np.median(dw2[top_idx]))
    med_bot = float(np.median(dw2[bot_idx]))

    pi_loc = float(mean_top / max(mean_bot, eps))
    pi_loc_median = float(med_top / max(med_bot, eps))

    if np.std(f1) < 1e-15 or np.std(dw2) < 1e-15:
        rho, pval = 0.0, 1.0
    else:
        res = spearmanr(f1, dw2)
        rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    return {
        "pi_loc": pi_loc,
        "pi_loc_median": pi_loc_median,
        "mean_dw2_top8": mean_top,
        "mean_dw2_bot92": mean_bot,
        "spearman_f1_dw2": rho,
        "spearman_pval": pval,
        "n_neurons": int(n),
        "n_top": int(k_top),
    }


def compute_neuron_f1_and_quantiles(
    act_flat: torch.Tensor,
    top_frac: float = 0.01,
    q_bulk: float = 0.922,
    eps: float = 1e-30,
) -> Dict[str, np.ndarray]:
    """Compute per-neuron F1(top_1pct), F1(bot_92.2pct), mean, and |a| quantile threshold tau_q in fp32.

    Args:
        act_flat: [N_tok, d_mlp] activation tensor.
    """
    a = act_flat.detach().to(torch.float32)
    if a.ndim != 2 or a.shape[0] < 2:
        raise ValueError(f"act_flat must be 2D [N_tok>=2, d_mlp], got {tuple(a.shape)}")
    n_tok, d_mlp = a.shape
    abs_a = a.abs()
    a2 = a.pow(2)
    mean_a2 = a2.mean(dim=0).clamp_min(eps)  # [d_mlp]
    mean_a = a.mean(dim=0)  # [d_mlp]

    k_top = max(1, int(round(top_frac * n_tok)))
    top_vals, _ = torch.topk(abs_a, k=k_top, dim=0, largest=True, sorted=False)
    f1_top = (top_vals.pow(2).mean(dim=0) / mean_a2).cpu().numpy().astype(np.float64)

    # Exact q_bulk threshold per neuron
    k_bulk = max(1, min(n_tok, int(math.floor(q_bulk * n_tok))))
    # kthvalue is 1-indexed
    tau_q = torch.kthvalue(abs_a, k=k_bulk, dim=0).values  # [d_mlp]
    bot_mask = abs_a <= tau_q.unsqueeze(0)
    bot_count = bot_mask.sum(dim=0).clamp_min(1).to(torch.float32)
    bot_a2_mean = (a2 * bot_mask.to(torch.float32)).sum(dim=0) / bot_count
    f1_bot = (bot_a2_mean / mean_a2).cpu().numpy().astype(np.float64)

    return {
        "f1_top1pct": f1_top,
        "f1_bot92_2pct": f1_bot,
        "tau_q": tau_q.cpu().numpy().astype(np.float32),
        "mean_a": mean_a.cpu().numpy().astype(np.float32),
    }


def compute_etok_stratification(
    act_3d: torch.Tensor,
    token_ids_2d: torch.Tensor,
    top_frac: float = 0.01,
) -> np.ndarray:
    """Compute out-of-sample lexical predictability E_tok(j) in [0.5, 1.0] for every neuron j.

    Splits documents 50/50 into train and eval. On train docs, estimates per-token-id
    mean |a_j|; on eval docs, computes AUROC of that token-id score for separating
    top_1pct activating positions from non-top_1pct positions.
    Lexical neurons: E_tok > 0.85; Contextual neurons: E_tok < 0.70.
    """
    a = act_3d.detach().to(torch.float32)  # [B, T, d_mlp]
    toks = token_ids_2d.detach().to(torch.long)  # [B, T]
    if a.ndim != 3 or toks.ndim != 2 or a.shape[:2] != toks.shape:
        raise ValueError(f"Shape mismatch: act_3d={tuple(a.shape)}, token_ids_2d={tuple(toks.shape)}")
    n_docs, seq_len, d_mlp = a.shape
    if n_docs < 2:
        return np.full(d_mlp, 0.5, dtype=np.float64)

    # Exclude position 0 (BOS) if seq_len > 1
    if seq_len > 1:
        a = a[:, 1:, :]
        toks = toks[:, 1:]

    mid = n_docs // 2
    a_tr = a[:mid].abs().reshape(-1, d_mlp)  # [N_tr, d_mlp]
    t_tr = toks[:mid].reshape(-1)
    a_ev = a[mid:].abs().reshape(-1, d_mlp)  # [N_ev, d_mlp]
    t_ev = toks[mid:].reshape(-1)

    # Map unique train tokens to compact indices
    uniq_toks, inv_tr = torch.unique(t_tr, return_inverse=True)
    n_uniq = int(uniq_toks.numel())
    device = a.device
    counts = torch.bincount(inv_tr, minlength=n_uniq).to(torch.float32).clamp_min(1.0)  # [U]
    sum_a = torch.zeros((n_uniq, d_mlp), dtype=torch.float32, device=device)
    sum_a.index_add_(0, inv_tr, a_tr)
    tok_mean = sum_a / counts.unsqueeze(1)  # [U, d_mlp]
    global_mean = a_tr.mean(dim=0, keepdim=True)  # [1, d_mlp]

    # Lookup eval tokens in uniq_toks via searchsorted (uniq_toks is sorted)
    idx_ev = torch.searchsorted(uniq_toks, t_ev)
    in_bounds = idx_ev < n_uniq
    idx_safe = idx_ev.clamp(max=max(0, n_uniq - 1))
    found = in_bounds & (uniq_toks[idx_safe] == t_ev)

    scores_ev = global_mean.expand(t_ev.numel(), d_mlp).clone()
    if found.any():
        scores_ev[found] = tok_mean[idx_safe[found]]

    # Vectorized Mann-Whitney AUROC across all d_mlp neurons
    n_ev = int(a_ev.shape[0])
    k_pos = max(1, int(round(top_frac * n_ev)))
    k_neg = max(1, n_ev - k_pos)
    _, top_idx = torch.topk(a_ev, k=k_pos, dim=0, largest=True, sorted=False)
    pos_mask = torch.zeros((n_ev, d_mlp), dtype=torch.bool, device=device)
    pos_mask.scatter_(0, top_idx, True)

    # Compute mid-ranks via double argsort (exact average ranks for ties via forward+backward)
    order_asc = torch.argsort(scores_ev, dim=0, stable=True)
    order_desc = torch.argsort(-scores_ev, dim=0, stable=True)
    ranks_asc = torch.empty_like(scores_ev)
    ranks_desc = torch.empty_like(scores_ev)
    arange = torch.arange(1, n_ev + 1, dtype=torch.float32, device=device).unsqueeze(1).expand(n_ev, d_mlp)
    ranks_asc.scatter_(0, order_asc, arange)
    ranks_desc.scatter_(0, order_desc, (n_ev + 1) - arange)
    mid_ranks = 0.5 * (ranks_asc + ranks_desc)

    sum_pos_ranks = (mid_ranks * pos_mask.to(torch.float32)).sum(dim=0)
    u_stat = sum_pos_ranks - (k_pos * (k_pos + 1) / 2.0)
    auroc = (u_stat / float(k_pos * k_neg)).clamp(0.0, 1.0)
    return auroc.cpu().numpy().astype(np.float64)


def compute_top1pct_jaccard(
    top_idx_a: np.ndarray,
    top_idx_b: np.ndarray,
) -> np.ndarray:
    """Compute per-neuron Jaccard overlap between Stage-A and Stage-B top_1pct token index sets.

    Args:
        top_idx_a: [K_top, n_neurons] int array of flattened token indices.
        top_idx_b: [K_top, n_neurons] int array of flattened token indices.

    Returns:
        [n_neurons] float64 Jaccard values in [0, 1].
    """
    a = np.asarray(top_idx_a)
    b = np.asarray(top_idx_b)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes [K_top, n_neurons], got {a.shape} vs {b.shape}")
    n_neurons = a.shape[1]
    out = np.zeros(n_neurons, dtype=np.float64)
    for j in range(n_neurons):
        sa = set(a[:, j].tolist())
        sb = set(b[:, j].tolist())
        union = len(sa | sb)
        out[j] = float(len(sa & sb)) / float(union) if union > 0 else 1.0
    return out


def analyze_delta_w_spectrum(
    delta_w: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    top_k_sv: int = 16,
) -> Dict[str, Any]:
    """Compute Law 5 singular-vector delocalization metrics on Delta W in fp32.

    Args:
        delta_w: 2D weight delta matrix ([d_mlp, d_model] for gate/up, [d_model, d_mlp] for down).
        neuron_axis: Axis corresponding to native MLP neurons (0 for gate/up, 1 for down).
        top_k_sv: Number of leading singular vectors to measure native-basis excess kurtosis on.

    Returns:
        Dict with frob_norm, eff_rank_pr (participation ratio), eff_rank_entropy,
        top_singular_values, mean_excess_kurtosis, median_excess_kurtosis,
        per_sv_excess_kurtosis, mean_ipr.
    """
    dw = delta_w.detach().to(torch.float32)
    if dw.ndim != 2:
        raise ValueError(f"delta_w must be 2D, got shape {tuple(dw.shape)}")
    frob_norm = float(torch.linalg.norm(dw).item())
    if frob_norm < 1e-15:
        return {
            "frob_norm": 0.0,
            "eff_rank_pr": 0.0,
            "eff_rank_entropy": 0.0,
            "top_singular_values": [],
            "mean_excess_kurtosis": 0.0,
            "median_excess_kurtosis": 0.0,
            "per_sv_excess_kurtosis": [],
            "mean_ipr": 0.0,
        }

    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    s64 = s.detach().cpu().numpy().astype(np.float64)
    s2 = s64 ** 2
    s2_sum = float(np.sum(s2))
    s4_sum = float(np.sum(s2 ** 2))
    eff_rank_pr = float((s2_sum ** 2) / max(s4_sum, 1e-30))
    p = s2 / max(s2_sum, 1e-30)
    p_nz = p[p > 1e-30]
    eff_rank_entropy = float(np.exp(-np.sum(p_nz * np.log(p_nz))))

    k = min(int(top_k_sv), int(s64.size))
    # Singular vectors along native neuron axis
    if neuron_axis == 0:
        vecs = u[:, :k].detach().cpu().numpy().astype(np.float64).T  # [k, d_mlp]
    else:
        vecs = vh[:k, :].detach().cpu().numpy().astype(np.float64)  # [k, d_mlp]

    d_n = vecs.shape[1]
    kurts: List[float] = []
    iprs: List[float] = []
    for i in range(k):
        v = vecs[i]
        vc = v - np.mean(v)
        var = float(np.mean(vc ** 2))
        if var < 1e-30:
            kurts.append(0.0)
        else:
            kurts.append(float(np.mean(vc ** 4) / (var ** 2) - 3.0))
        iprs.append(float(d_n * np.sum(v ** 4)))

    return {
        "frob_norm": frob_norm,
        "eff_rank_pr": eff_rank_pr,
        "eff_rank_entropy": eff_rank_entropy,
        "top_singular_values": [float(x) for x in s64[:k]],
        "mean_excess_kurtosis": float(np.mean(kurts)),
        "median_excess_kurtosis": float(np.median(kurts)),
        "per_sv_excess_kurtosis": kurts,
        "mean_ipr": float(np.mean(iprs)),
    }


def build_top_r_svd_delta(delta_w: torch.Tensor, rank: int) -> torch.Tensor:
    """Exact rank-r truncated SVD approximation of delta_w strictly in fp32."""
    dw = delta_w.detach().to(torch.float32)
    r = max(1, min(int(rank), min(dw.shape)))
    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    return (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]


def build_matched_frobenius_topk_neuron_delta(
    dw_gate: torch.Tensor,
    dw_up: torch.Tensor,
    dw_down: torch.Tensor,
    target_frob_sq: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Select top-k neurons by per-neuron ||Delta w_j||^2 to match target_frob_sq.

    Returns (masked_dw_gate, masked_dw_up, masked_dw_down, k_selected).
    All math in fp32.
    """
    dg = dw_gate.detach().to(torch.float32)
    du = dw_up.detach().to(torch.float32)
    dd = dw_down.detach().to(torch.float32)
    d_mlp = dg.shape[0]
    if du.shape[0] != d_mlp or dd.shape[1] != d_mlp:
        raise ValueError(
            f"Inconsistent d_mlp across gate={tuple(dg.shape)}, up={tuple(du.shape)}, down={tuple(dd.shape)}"
        )

    neuron_sq = dg.pow(2).sum(dim=1) + du.pow(2).sum(dim=1) + dd.pow(2).sum(dim=0)
    order = torch.argsort(neuron_sq, descending=True)
    cum_sq = torch.cumsum(neuron_sq[order], dim=0)
    hits = torch.nonzero(cum_sq >= float(target_frob_sq), as_tuple=False)
    k = int(hits[0].item()) + 1 if hits.numel() > 0 else d_mlp
    k = max(1, min(k, d_mlp))

    mask = torch.zeros(d_mlp, dtype=torch.float32, device=dg.device)
    mask[order[:k]] = 1.0
    return (
        dg * mask.unsqueeze(1),
        du * mask.unsqueeze(1),
        dd * mask.unsqueeze(0),
        k,
    )


def build_dare_delta(
    delta_w: torch.Tensor,
    keep_prob: float = DEFAULT_DARE_KEEP_PROB,
    seed: int = 42,
) -> torch.Tensor:
    """DARE random sparse rescaling: M ~ Bernoulli(q), return (Delta W * M) / q in fp32."""
    if not (0.0 < keep_prob <= 1.0):
        raise ValueError(f"keep_prob must be in (0, 1], got {keep_prob}")
    dw = delta_w.detach().to(torch.float32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mask = (torch.rand(dw.shape, generator=gen, dtype=torch.float32) < float(keep_prob)).to(
        device=dw.device, dtype=torch.float32
    )
    return (dw * mask) * (1.0 / float(keep_prob))


# ---------------------------------------------------------------------------
# Dynamic Hooks: Quantile-Gated Ablation & Zone-1/Zone-2 Masked Delta W_RL
# ---------------------------------------------------------------------------

class QuantileAblationContext:
    """Context manager for layer-wide weakest-q% ablation (native or Haar-rotated, zero or mean).

    All projection / thresholding math runs strictly in fp32.
    """

    def __init__(
        self,
        adapter: MLPAdapter,
        layers: Sequence[int],
        q: float,
        basis: Literal["native", "rotated"] = "native",
        mode: Literal["zero", "mean"] = "zero",
        tau_map: Optional[Dict[int, torch.Tensor]] = None,
        mean_map: Optional[Dict[int, torch.Tensor]] = None,
        rot_map: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.adapter = adapter
        self.layers = [int(l) for l in layers]
        self.q = float(q)
        self.basis = basis
        self.mode = mode
        self.tau_map = tau_map or {}
        self.mean_map = mean_map or {}
        self.rot_map = rot_map or {}
        self._handles: List[Any] = []

    def __enter__(self) -> "QuantileAblationContext":
        for l in self.layers:
            down_mod = self.adapter._down_proj_module(l)
            dev_l = down_mod.weight.device
            tau_l = self.tau_map.get(l)
            mean_l = self.mean_map.get(l)
            rot_l = self.rot_map.get(l)

            if self.basis == "rotated" and rot_l is None:
                raise ValueError(f"rot_map missing layer {l} for rotated quantile ablation")
            if self.mode == "mean" and mean_l is None:
                raise ValueError(f"mean_map missing layer {l} for mean quantile ablation")

            tau_dev = tau_l.to(device=dev_l, dtype=torch.float32) if tau_l is not None else None
            mean_dev = mean_l.to(device=dev_l, dtype=torch.float32) if mean_l is not None else None
            rot_dev = rot_l.to(device=dev_l, dtype=torch.float32) if (self.basis == "rotated" and rot_l is not None) else None

            def _make_hook(
                tau_t: Optional[torch.Tensor],
                mean_t: Optional[torch.Tensor],
                r_t: Optional[torch.Tensor],
            ):
                def _hook(_mod, args):
                    a = args[0]
                    orig_dtype = a.dtype
                    a32 = a.to(torch.float32)

                    if self.basis == "rotated":
                        assert r_t is not None
                        z = torch.matmul(a32, r_t.t())
                    else:
                        z = a32

                    if tau_t is not None:
                        weak_mask = z.abs() <= tau_t
                    else:
                        flat_abs = z.abs().reshape(-1, z.shape[-1])
                        k = max(1, min(flat_abs.shape[0], int(math.floor(self.q * flat_abs.shape[0]))))
                        thresh = torch.kthvalue(flat_abs, k=k, dim=0).values
                        weak_mask = z.abs() <= thresh

                    if self.mode == "zero":
                        z_mod = torch.where(weak_mask, torch.zeros_like(z), z)
                    else:
                        assert mean_t is not None
                        z_mod = torch.where(weak_mask, mean_t.expand_as(z), z)

                    if self.basis == "rotated":
                        assert r_t is not None
                        a_out = torch.matmul(z_mod, r_t)
                    else:
                        a_out = z_mod

                    return (a_out.to(orig_dtype),) + args[1:]

                return _hook

            self._handles.append(down_mod.register_forward_pre_hook(_make_hook(tau_dev, mean_dev, rot_dev)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class DynamicZoneDeltaContext:
    """Context manager applying Delta W_RL strictly to Zone 1 (|a_base| > tau),
    Zone 2 (|a_base| <= tau), matched-Frobenius random mask, or full MLP.

    Installed on a SwiGLU model loaded at W_base. Runs all delta arithmetic in fp32
    so both teacher-forced KL and autoregressive generation work seamlessly.
    """

    def __init__(
        self,
        adapter: MLPAdapter,
        delta_weights: Dict[int, Dict[str, torch.Tensor]],
        tau_map: Dict[int, torch.Tensor],
        zone: Literal["zone1", "zone2", "random_matched_z2", "random_matched_z1", "full"],
        q_zone2: float = 0.922,
        seed: int = 42,
    ) -> None:
        if adapter.arch != "swiglu":
            raise ValueError("DynamicZoneDeltaContext requires a SwiGLU adapter (OLMo-2/3)")
        self.adapter = adapter
        self.delta_weights = delta_weights
        self.tau_map = tau_map
        self.zone = zone
        self.q_zone2 = float(q_zone2)
        self.seed = int(seed)
        self._handles: List[Any] = []
        self._call_counter = 0

    def __enter__(self) -> "DynamicZoneDeltaContext":
        self._gpu_cache: List[torch.Tensor] = []
        for l, dw in self.delta_weights.items():
            mlp = self.adapter.layers[l].mlp
            dev_l = mlp.gate_proj.weight.device
            w_dtype = mlp.gate_proj.weight.dtype
            dg_dev = dw["gate_proj"].to(device=dev_l, dtype=w_dtype)
            du_dev = dw["up_proj"].to(device=dev_l, dtype=w_dtype)
            dd_dev = dw["down_proj"].to(device=dev_l, dtype=w_dtype)
            tau_dev = self.tau_map[l].to(device=dev_l, dtype=torch.float32)
            self._gpu_cache.extend([dg_dev, du_dev, dd_dev, tau_dev])

            def _make_mlp_hook(
                layer_idx: int,
                mlp_mod: nn.Module,
                dg_d: torch.Tensor,
                du_d: torch.Tensor,
                dd_d: torch.Tensor,
                tau_d: torch.Tensor,
            ):
                def _hook(_mod, inp, _out):
                    x = inp[0]
                    orig_dtype = x.dtype
                    dev = x.device

                    wg_b = mlp_mod.gate_proj.weight.detach()
                    wu_b = mlp_mod.up_proj.weight.detach()
                    wd_b = mlp_mod.down_proj.weight.detach()

                    g_base = F.linear(x, wg_b).to(torch.float32)
                    u_base = F.linear(x, wu_b).to(torch.float32)
                    a_base = F.silu(g_base) * u_base

                    g_rl = g_base + F.linear(x, dg_d).to(torch.float32)
                    u_rl = u_base + F.linear(x, du_d).to(torch.float32)
                    a_rl = F.silu(g_rl) * u_rl

                    if self.zone == "full":
                        y_out = F.linear(a_rl.to(wd_b.dtype), wd_b + dd_d)
                        return y_out.to(orig_dtype)

                    m_z1 = (a_base.abs() > tau_d).to(torch.float32)
                    m_z2 = 1.0 - m_z1

                    if self.zone == "zone1":
                        mask = m_z1
                    elif self.zone == "zone2":
                        mask = m_z2
                    else:
                        target_mask = m_z2 if self.zone == "random_matched_z2" else m_z1
                        p_target = target_mask.mean()
                        self._call_counter += 1
                        gen = torch.Generator(device=dev)
                        gen.manual_seed(self.seed + layer_idx * 10007 + self._call_counter)
                        rand_mask = (
                            torch.rand(a_base.shape, generator=gen, device=dev, dtype=torch.float32) < p_target
                        ).to(dtype=torch.float32)

                        y_base = F.linear(a_base.to(wd_b.dtype), wd_b).to(torch.float32)
                        a_tgt = a_base + target_mask * (a_rl - a_base)
                        y_tgt = F.linear(a_tgt.to(wd_b.dtype), wd_b).to(torch.float32) + F.linear((target_mask * a_tgt).to(dd_d.dtype), dd_d).to(torch.float32)
                        dy_tgt_norm = torch.linalg.norm(y_tgt - y_base)

                        a_rnd = a_base + rand_mask * (a_rl - a_base)
                        y_rnd = F.linear(a_rnd.to(wd_b.dtype), wd_b).to(torch.float32) + F.linear((rand_mask * a_rnd).to(dd_d.dtype), dd_d).to(torch.float32)
                        dy_rnd = y_rnd - y_base
                        dy_rnd_norm = torch.linalg.norm(dy_rnd)
                        scale = dy_tgt_norm / dy_rnd_norm.clamp_min(1e-12)
                        return (y_base + dy_rnd * scale).to(orig_dtype)

                    a_masked = a_base + mask * (a_rl - a_base)
                    y_out = F.linear(a_masked.to(wd_b.dtype), wd_b).to(torch.float32) + F.linear((mask * a_masked).to(dd_d.dtype), dd_d).to(torch.float32)
                    return y_out.to(orig_dtype)

                return _hook

            self._handles.append(
                mlp.register_forward_hook(_make_mlp_hook(l, mlp, dg_dev, du_dev, dd_dev, tau_dev))
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if hasattr(self, "_gpu_cache"):
            self._gpu_cache.clear()


# ---------------------------------------------------------------------------
# HF Cache Eviction & Model / Dataset Loading
# ---------------------------------------------------------------------------

def get_hf_hub_cache_dir() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return Path(HF_HUB_CACHE)
    except Exception:
        hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        return Path(hf_home) / "hub"


def evict_hf_repo_cache(repo_id: str) -> bool:
    """Delete a specific HuggingFace model repo from local hub cache to keep disk < 60GB."""
    cache_dir = get_hf_hub_cache_dir()
    folder_name = "models--" + repo_id.replace("/", "--")
    target = cache_dir / folder_name
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        _log(f"Evicted HF cache for {repo_id} ({target})")
        return True
    return False


def release_model(model: Optional[nn.Module]) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_hf_model_and_tokenizer(
    repo_id: str,
    revision: str,
    device: torch.device,
    dtype: torch.dtype,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading {repo_id} @ {revision} ({dtype} on {device})...")
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        torch_dtype=dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def load_wikitext103_tokens(
    tokenizer,
    n_docs: int,
    seq_len: int,
    seed: int = 42,
) -> torch.Tensor:
    """Load deterministic WikiText-103 token matrix [n_docs, seq_len]."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    texts = [row["text"] for row in ds if row.get("text") and len(row["text"].strip()) > 60]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))

    chunks: List[List[int]] = []
    buf: List[int] = []
    for idx in order:
        ids = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= seq_len and len(chunks) < n_docs:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= n_docs:
            break
    if len(chunks) < n_docs:
        raise RuntimeError(f"WikiText-103 produced only {len(chunks)} chunks < requested {n_docs}")
    return torch.tensor(chunks, dtype=torch.long)


def load_gsm8k_problems(n_problems: int, seed: int = 42) -> List[Dict[str, str]]:
    """Load deterministic GSM8K test problems (question, answer)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = np.random.default_rng(seed)
    n_total = len(ds)
    idx = rng.choice(n_total, size=min(n_problems, n_total), replace=False)
    idx = np.sort(idx)
    return [{"question": str(ds[int(i)]["question"]), "answer": str(ds[int(i)]["answer"])} for i in idx]


def tokenize_gsm8k_pairs(
    tokenizer,
    problems: Sequence[Dict[str, str]],
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize GSM8K prompt+solution pairs to [N, seq_len] plus boolean answer_mask [N, seq_len]."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    seqs: List[List[int]] = []
    ans_masks: List[List[bool]] = []
    for prob in problems:
        prompt = f"Question: {prob['question']}\nAnswer: "
        full = f"{prompt}{prob['answer']}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        f_ids = tokenizer.encode(full, add_special_tokens=True)
        p_len = min(len(p_ids), seq_len)
        if len(f_ids) >= seq_len:
            ids = f_ids[:seq_len]
            mask = [i >= p_len for i in range(seq_len)]
        else:
            pad_n = seq_len - len(f_ids)
            ids = f_ids + [pad_id] * pad_n
            mask = [i >= p_len and i < len(f_ids) for i in range(seq_len)]
        seqs.append(ids)
        ans_masks.append(mask)
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(ans_masks, dtype=torch.bool)


# ---------------------------------------------------------------------------
# GPU Execution Helpers (Eval, Capture, Weight Extraction)
# ---------------------------------------------------------------------------

def extract_mlp_weights_cpu(
    adapter: MLPAdapter,
    layers: Sequence[int],
    dtype: torch.dtype = torch.float16,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract MLP (gate_proj, up_proj, down_proj) weights to CPU for given layers."""
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in layers:
        mlp = adapter.layers[int(l)].mlp
        out[int(l)] = {
            "gate_proj": mlp.gate_proj.weight.detach().to(device="cpu", dtype=dtype).clone(),
            "up_proj": mlp.up_proj.weight.detach().to(device="cpu", dtype=dtype).clone(),
            "down_proj": mlp.down_proj.weight.detach().to(device="cpu", dtype=dtype).clone(),
        }
    return out


def compute_mlp_deltas_fp32(
    w_base: Dict[int, Dict[str, torch.Tensor]],
    w_target: Dict[int, Dict[str, torch.Tensor]],
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Compute exact Delta W = W_target.float() - W_base.float() on CPU in fp32."""
    deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in sorted(w_base.keys()):
        deltas[l] = {
            k: w_target[l][k].to(torch.float32) - w_base[l][k].to(torch.float32)
            for k in ("gate_proj", "up_proj", "down_proj")
        }
    return deltas


@torch.inference_mode()
def apply_mlp_delta_inplace(
    adapter: MLPAdapter,
    w_base_cpu: Dict[int, Dict[str, torch.Tensor]],
    deltas_cpu: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
) -> None:
    """Restore W_base and add optional fp32 deltas cleanly with zero cumulative rounding drift."""
    for l, wb in w_base_cpu.items():
        mlp = adapter.layers[l].mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            param = getattr(mlp, name).weight
            w = wb[name].to(device=param.device, dtype=torch.float32)
            if deltas_cpu is not None and l in deltas_cpu and name in deltas_cpu[l]:
                w = w + deltas_cpu[l][name].to(device=param.device, dtype=torch.float32)
            param.data.copy_(w.to(dtype=param.dtype))


@torch.inference_mode()
def compute_nll_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    """Compute exact next-token NLL (cross-entropy) in fp32 over input_ids [N, T]."""
    total_loss = 0.0
    total_toks = 0
    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        out = model(input_ids=batch)
        logits = out.logits[:, :-1, :].to(torch.float32)
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_toks += int(targets.numel())
    return total_loss / max(1, total_toks)


@torch.inference_mode()
def compute_logits_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run forward pass and return next-token logits [N, T-1, V] on CPU in fp32 (only for small batches/evals)."""
    chunks = []
    for i in range(0, input_ids.shape[0], batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        out = model(input_ids=batch)
        chunks.append(out.logits[:, :-1, :].to(torch.float32).cpu())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def compute_masked_kl_vs_ref_fp32(
    model: nn.Module,
    ref_logits_cpu: torch.Tensor,
    input_ids: torch.Tensor,
    token_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> float:
    """Compute mean KL(P_ref || P_model) in fp32 over masked next-token positions."""
    total_kl = 0.0
    total_count = 0
    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        out = model(input_ids=batch)
        logits_q = out.logits[:, :-1, :].to(torch.float32)
        logits_p = ref_logits_cpu[i : i + batch_size].to(device=device, dtype=torch.float32)
        kl = kl_div_from_logits_fp32(logits_p, logits_q)  # [B, T-1]
        if token_mask is not None:
            m = token_mask[i : i + batch_size, 1:].to(device=device, dtype=torch.bool)
            if m.any():
                total_kl += float(kl[m].sum().item())
                total_count += int(m.sum().item())
        else:
            total_kl += float(kl.sum().item())
            total_count += int(kl.numel())
    return total_kl / max(1, total_count)


@torch.inference_mode()
def capture_activations_corpus(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Capture post-nonlinearity activations a [N, T, d_mlp] on CPU in fp16 (converted to fp32 per layer)."""
    buffers: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        io = adapter.capture_mlp_io_fp32(batch, layers=layers, token_positions=None, fold_pre_ln=True)
        for l in layers:
            buffers[int(l)].append(io[int(l)]["a"].to(dtype=torch.float16, device="cpu"))
    return {l: torch.cat(chunks, dim=0) for l, chunks in buffers.items()}


@torch.inference_mode()
def calibrate_layer_quantiles_and_means(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    q_levels: Sequence[float],
    batch_size: int,
    device: torch.device,
    rot_map: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[Dict[float, Dict[int, torch.Tensor]], Dict[int, torch.Tensor], Dict[float, Dict[int, torch.Tensor]], Dict[int, torch.Tensor]]:
    """Calibrate per-layer native & rotated |a| quantile thresholds and means strictly in fp32."""
    acts = capture_activations_corpus(adapter, input_ids, layers, batch_size, device)
    tau_nat: Dict[float, Dict[int, torch.Tensor]] = {float(q): {} for q in q_levels}
    mean_nat: Dict[int, torch.Tensor] = {}
    tau_rot: Dict[float, Dict[int, torch.Tensor]] = {float(q): {} for q in q_levels}
    mean_rot: Dict[int, torch.Tensor] = {}

    for l in layers:
        a = acts[int(l)][:, 1:, :].reshape(-1, adapter.d_mlp).to(device=device, dtype=torch.float32)
        n_tok = a.shape[0]
        mean_nat[int(l)] = a.mean(dim=0).cpu()
        abs_a = a.abs()
        for q in q_levels:
            k = max(1, min(n_tok, int(math.floor(float(q) * n_tok))))
            tau_nat[float(q)][int(l)] = torch.kthvalue(abs_a, k=k, dim=0).values.cpu()

        if rot_map is not None and int(l) in rot_map:
            R = rot_map[int(l)].to(device=device, dtype=torch.float32)
            z = torch.matmul(a, R.t())
            mean_rot[int(l)] = z.mean(dim=0).cpu()
            abs_z = z.abs()
            for q in q_levels:
                k = max(1, min(n_tok, int(math.floor(float(q) * n_tok))))
                tau_rot[float(q)][int(l)] = torch.kthvalue(abs_z, k=k, dim=0).values.cpu()
        del a
    return tau_nat, mean_nat, tau_rot, mean_rot


@torch.inference_mode()
def evaluate_gsm8k_pass1(
    model: nn.Module,
    tokenizer,
    problems: Sequence[Dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 256,
    gen_batch_size: int = 8,
) -> Dict[str, Any]:
    """Greedy-decode GSM8K problems and return pass@1 accuracy + sample outputs."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    records: List[Dict[str, Any]] = []
    try:
        prompts = [
            f"Solve the following math problem step by step and put your final numeric answer in \\boxed{{}}.\n\nQuestion: {p['question']}\nAnswer:"
            for p in problems
        ]
        for i in range(0, len(prompts), gen_batch_size):
            batch_prompts = prompts[i : i + gen_batch_size]
            batch_probs = problems[i : i + gen_batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j, prob in enumerate(batch_probs):
                completion = tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
                ok = is_gsm8k_correct(completion, prob["answer"])
                correct += int(ok)
                if len(records) < 8:
                    records.append({
                        "gold": extract_gsm8k_answer(prob["answer"]),
                        "pred": extract_gsm8k_answer(completion),
                        "correct": ok,
                        "completion_tail": completion[-200:],
                    })
    finally:
        tokenizer.padding_side = orig_padding_side

    n = len(problems)
    return {
        "pass_at_1": float(correct) / max(1, n),
        "n_correct": int(correct),
        "n_total": int(n),
        "samples": records,
    }


# ---------------------------------------------------------------------------
# Mode 1: Atlas (Law 4 Annealing Crystallization + Law 5 Frozen Skeleton)
# ---------------------------------------------------------------------------

def _measure_bpr_imm_bot92(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layer: int,
    act_3d: torch.Tensor,
    rot_mat: torch.Tensor,
    n_neurons: int,
    n_samples: int,
    device: torch.device,
    rng: np.random.Generator,
) -> float:
    """Measure immediate single-neuron BPR_imm(bot_92.2pct) = E[KL_nat] / E[KL_rot] in fp32."""
    d_mlp = adapter.d_mlp
    n_docs, seq_len, _ = act_3d.shape
    a_sub = act_3d[:, 1:, :].to(torch.float32)  # [B, T-1, d_mlp]
    abs_a = a_sub.abs()

    neuron_ids = rng.choice(d_mlp, size=min(n_neurons, d_mlp), replace=False)
    kl_nat_vals: List[float] = []
    kl_rot_vals: List[float] = []

    for j in neuron_ids.tolist():
        vals = abs_a[:, :, j].reshape(-1).numpy()
        thresh = float(np.quantile(vals, 0.922))
        bot_flat = np.flatnonzero(vals <= thresh)
        if bot_flat.size == 0:
            continue
        chosen = rng.choice(bot_flat, size=min(n_samples, bot_flat.size), replace=False)
        b_idx = chosen // (seq_len - 1)
        s_idx = (chosen % (seq_len - 1)) + 1

        # Evaluate on unique docs containing chosen pairs
        uniq_docs, inv_d = np.unique(b_idx, return_inverse=True)
        batch_ids = input_ids[uniq_docs].to(device)
        with torch.inference_mode():
            logits_clean = adapter.model(input_ids=batch_ids).logits.to(torch.float32)
            logits_abl = adapter.ablate_marked_tokens_fp32(
                batch_ids,
                layer=layer,
                neuron_indices=[j],
                token_positions=(inv_d, s_idx),
                mode="zero",
            )
        kl_nat = kl_div_from_logits_fp32(
            logits_clean[inv_d, s_idx, :],
            logits_abl[inv_d, s_idx, :],
        )
        kl_nat_vals.append(float(kl_nat.mean().item()))

        # Rotated virtual neuron j: ablate projection onto r_j at same (doc, pos) pairs
        r_vec = rot_mat[j].to(device=device, dtype=torch.float32)  # [d_mlp]
        down_mod = adapter._down_proj_module(layer)
        inv_t = torch.as_tensor(inv_d, dtype=torch.long, device=device)
        s_t = torch.as_tensor(s_idx, dtype=torch.long, device=device)

        def _rot_ablate_hook(_mod, args):
            a = args[0].clone()
            a_sel = a[inv_t, s_t, :].to(torch.float32)
            proj = torch.matmul(a_sel, r_vec).unsqueeze(-1) * r_vec.unsqueeze(0)
            a[inv_t, s_t, :] = (a_sel - proj).to(a.dtype)
            return (a,) + args[1:]

        h = down_mod.register_forward_pre_hook(_rot_ablate_hook)
        try:
            with torch.inference_mode():
                logits_rot = adapter.model(input_ids=batch_ids).logits.to(torch.float32)
        finally:
            h.remove()
        kl_rot = kl_div_from_logits_fp32(
            logits_clean[inv_d, s_idx, :],
            logits_rot[inv_d, s_idx, :],
        )
        kl_rot_vals.append(float(kl_rot.mean().item()))

    mean_nat = float(np.mean(kl_nat_vals)) if kl_nat_vals else 0.0
    mean_rot = float(np.mean(kl_rot_vals)) if kl_rot_vals else 1e-30
    return float(mean_nat / max(mean_rot, 1e-30))


def _fast_haar_orthogonal_fp32(d: int, seed: int, device: torch.device) -> torch.Tensor:
    """Fast Mezzadri-corrected Haar orthogonal matrix on CUDA (0.3s for d=11008 vs 120s CPU)."""
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
    gen.manual_seed(int(seed))
    Z = torch.randn((d, d), generator=gen, device=device, dtype=torch.float32)
    Q, R = torch.linalg.qr(Z, mode="reduced")
    diag_sign = torch.sign(torch.diag(R))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    Q = Q * diag_sign.unsqueeze(0)
    return Q.detach().cpu()


def run_mode_atlas(
    lineage_name: str,
    spec: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    smoke: bool,
    seed: int,
    evict_cache: bool,
    force: bool,
) -> Dict[str, Any]:
    """Run Mode 1 (Atlas) across all stages with resumable atomic shards."""
    mode_dir = out_dir / lineage_name / "atlas"
    mode_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / lineage_name / "_probe_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    probe_layers = spec["probe_layers"]
    batch_size = int(spec["batch_size"])
    n_docs = 32 if smoke else 256
    seq_len = 192
    n_track_neurons = 32 if smoke else 128
    n_bpr_neurons = 4 if smoke else 16
    n_bpr_samples = 8 if smoke else 24

    stages: List[StageSpec] = spec["stages"]
    rng_global = np.random.default_rng(seed)

    # Load tokenizer from first stage to build fixed dual corpora
    first_stage = stages[0]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(first_stage.repo_id, revision=first_stage.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    d_pre_ids = load_wikitext103_tokens(tok, n_docs=n_docs, seq_len=seq_len, seed=seed)
    gsm_probs = load_gsm8k_problems(n_problems=n_docs, seed=seed)
    d_post_ids, _ = tokenize_gsm8k_pairs(tok, gsm_probs, seq_len=seq_len)

    # Pre-generate deterministic Haar rotations per probe layer (shared across all stages)
    rot_map: Dict[int, torch.Tensor] = {}
    summary_stages: Dict[str, Any] = {}

    for stage in stages:
        shard_path = mode_dir / f"shard_{stage.name}.json"
        w_snap_path = cache_dir / f"mlp_probe_{stage.name}.pt"
        s1_ref_path = cache_dir / "stage1_ref.pt"

        if shard_path.exists() and w_snap_path.exists() and (stage.name != "stage1" or s1_ref_path.exists()) and not force:
            _log(f"[atlas] Resuming from existing shard: {shard_path}")
            import json
            summary_stages[stage.name] = json.loads(shard_path.read_text())
            continue

        model, _ = load_hf_model_and_tokenizer(stage.repo_id, stage.revision, device, dtype)
        adapter = MLPAdapter.from_model(model)
        if not rot_map:
            for l in probe_layers:
                rot_map[l] = _fast_haar_orthogonal_fp32(adapter.d_mlp, seed=seed + l * 97, device=device)

        # Extract & save probe-layer MLP weights for Law 4 / Law 5 transitions
        w_probe = extract_mlp_weights_cpu(adapter, probe_layers, dtype=torch.float32)
        torch.save(w_probe, w_snap_path)

        stage_res: Dict[str, Any] = {
            "stage": stage.name,
            "repo_id": stage.repo_id,
            "revision": stage.revision,
            "parent": stage.parent,
            "corpora": {},
            "transitions": {},
        }

        s1_ref = torch.load(s1_ref_path, weights_only=False) if s1_ref_path.exists() else None
        new_s1_ref: Dict[str, Any] = {"tracked_neurons": {}, "top1pct": {}, "etok": {}, "f1_top1pct": {}}

        for corpus_name, c_ids in (("D_pre", d_pre_ids), ("D_post", d_post_ids)):
            acts = capture_activations_corpus(adapter, c_ids, probe_layers, batch_size, device)
            # Reference clean logits on a subset for rot/nat KL(q=92.2%)
            n_kl_docs = min(16 if smoke else 64, c_ids.shape[0])
            kl_ids = c_ids[:n_kl_docs]
            ref_logits = compute_logits_fp32(model, kl_ids, batch_size, device)

            # Calibrate native & rotated quantiles/means on this corpus
            tau_nat, mean_nat, tau_rot, mean_rot = calibrate_layer_quantiles_and_means(
                adapter, c_ids, probe_layers, [0.922], batch_size, device, rot_map=rot_map
            )

            # Layer-wide rot/nat KL(q=92.2%) for zero and mean ablation
            rot_nat_metrics: Dict[str, Any] = {}
            for ab_mode in ("zero", "mean"):
                with QuantileAblationContext(
                    adapter, probe_layers, q=0.922, basis="native", mode=ab_mode,
                    tau_map=tau_nat[0.922], mean_map=mean_nat,
                ):
                    kl_nat = compute_masked_kl_vs_ref_fp32(model, ref_logits, kl_ids, None, batch_size, device)
                with QuantileAblationContext(
                    adapter, probe_layers, q=0.922, basis="rotated", mode=ab_mode,
                    tau_map=tau_rot[0.922], mean_map=mean_rot, rot_map=rot_map,
                ):
                    kl_rot = compute_masked_kl_vs_ref_fp32(model, ref_logits, kl_ids, None, batch_size, device)
                rot_nat_metrics[ab_mode] = {
                    "kl_nat": kl_nat,
                    "kl_rot": kl_rot,
                    "rot_over_nat": float(kl_rot / max(kl_nat, 1e-30)),
                }

            layer_metrics: Dict[str, Any] = {}
            for l in probe_layers:
                a_3d = acts[l]
                a_flat = a_3d[:, 1:, :].reshape(-1, adapter.d_mlp)
                q_stats = compute_neuron_f1_and_quantiles(a_flat, top_frac=0.01, q_bulk=0.922)
                etok = compute_etok_stratification(a_3d.to(device), c_ids.to(device), top_frac=0.01)

                lex_mask = etok > 0.85
                ctx_mask = etok < 0.70

                # Tracked neurons for Stage-1 top_1pct Jaccard
                k_top = max(1, int(round(0.01 * a_flat.shape[0])))
                if stage.name == "stage1":
                    f1_arr = q_stats["f1_top1pct"]
                    top_half = np.argsort(f1_arr)[-(n_track_neurons // 2) :]
                    rem = np.setdiff1d(np.arange(adapter.d_mlp), top_half)
                    rnd_half = rng_global.choice(rem, size=min(n_track_neurons - top_half.size, rem.size), replace=False)
                    tracked = np.sort(np.concatenate([top_half, rnd_half]))
                    new_s1_ref["tracked_neurons"][f"{corpus_name}_L{l}"] = tracked
                    new_s1_ref["etok"][f"{corpus_name}_L{l}"] = etok
                    new_s1_ref["f1_top1pct"][f"{corpus_name}_L{l}"] = f1_arr
                else:
                    assert s1_ref is not None
                    tracked = s1_ref["tracked_neurons"][f"{corpus_name}_L{l}"]

                _, top_idx_t = torch.topk(
                    a_flat[:, tracked].abs().to(torch.float32), k=k_top, dim=0, largest=True, sorted=False
                )
                top_idx_np = top_idx_t.cpu().numpy().astype(np.int32)
                if stage.name == "stage1":
                    new_s1_ref["top1pct"][f"{corpus_name}_L{l}"] = top_idx_np
                    jacc_all = np.ones(tracked.size, dtype=np.float64)
                    etok_ref = etok[tracked]
                else:
                    assert s1_ref is not None
                    jacc_all = compute_top1pct_jaccard(s1_ref["top1pct"][f"{corpus_name}_L{l}"], top_idx_np)
                    etok_ref = s1_ref["etok"][f"{corpus_name}_L{l}"][tracked]

                bpr_bot92 = _measure_bpr_imm_bot92(
                    adapter, c_ids, l, a_3d, rot_map[l],
                    n_neurons=n_bpr_neurons, n_samples=n_bpr_samples,
                    device=device, rng=rng_global,
                )

                tr_lex = etok_ref > 0.85
                tr_ctx = etok_ref < 0.70
                layer_metrics[str(l)] = {
                    "f1_top1pct_mean": float(np.mean(q_stats["f1_top1pct"])),
                    "f1_top1pct_lexical": float(np.mean(q_stats["f1_top1pct"][lex_mask])) if lex_mask.any() else None,
                    "f1_top1pct_contextual": float(np.mean(q_stats["f1_top1pct"][ctx_mask])) if ctx_mask.any() else None,
                    "f1_bot92_2pct_mean": float(np.mean(q_stats["f1_bot92_2pct"])),
                    "bpr_imm_bot92_2pct": bpr_bot92,
                    "jaccard_stage1_top1pct_mean": float(np.mean(jacc_all)),
                    "jaccard_stage1_lexical": float(np.mean(jacc_all[tr_lex])) if tr_lex.any() else None,
                    "jaccard_stage1_contextual": float(np.mean(jacc_all[tr_ctx])) if tr_ctx.any() else None,
                    "n_lexical": int(lex_mask.sum()),
                    "n_contextual": int(ctx_mask.sum()),
                }

            stage_res["corpora"][corpus_name] = {
                "rot_nat_q92_2": rot_nat_metrics,
                "layers": layer_metrics,
            }

        if stage.name == "stage1":
            torch.save(new_s1_ref, s1_ref_path)
            s1_ref = new_s1_ref

        # Law 4 (R_ang/rad) & Law 5 (Pi_loc, Spearman) vs parent stage
        if stage.parent is not None:
            parent_snap_path = cache_dir / f"mlp_probe_{stage.parent}.pt"
            if parent_snap_path.exists():
                w_parent = torch.load(parent_snap_path, weights_only=False)
                trans_layers: Dict[str, Any] = {}
                for l in probe_layers:
                    # Concatenate [w_g, w_u, w_d^T] per neuron for unified neuron vector
                    w_a_cat = torch.cat(
                        [w_parent[l]["gate_proj"], w_parent[l]["up_proj"], w_parent[l]["down_proj"].t()], dim=1
                    )
                    w_b_cat = torch.cat(
                        [w_probe[l]["gate_proj"], w_probe[l]["up_proj"], w_probe[l]["down_proj"].t()], dim=1
                    )
                    vel_cat = compute_angular_radial_velocity(w_a_cat, w_b_cat)
                    vel_gate = compute_angular_radial_velocity(w_parent[l]["gate_proj"], w_probe[l]["gate_proj"])
                    vel_up = compute_angular_radial_velocity(w_parent[l]["up_proj"], w_probe[l]["up_proj"])
                    vel_down = compute_angular_radial_velocity(w_parent[l]["down_proj"].t(), w_probe[l]["down_proj"].t())

                    dw_sq = (w_b_cat - w_a_cat).pow(2).sum(dim=1).cpu().numpy().astype(np.float64)
                    assert s1_ref is not None
                    f1_base = s1_ref["f1_top1pct"][f"D_pre_L{l}"]
                    etok_base = s1_ref["etok"][f"D_pre_L{l}"]
                    fv_all = compute_fisher_valley_metrics(f1_base, dw_sq, top_frac=0.08)
                    lex_m = etok_base > 0.85
                    ctx_m = etok_base < 0.70
                    fv_lex = compute_fisher_valley_metrics(f1_base[lex_m], dw_sq[lex_m]) if int(lex_m.sum()) >= 10 else None
                    fv_ctx = compute_fisher_valley_metrics(f1_base[ctx_m], dw_sq[ctx_m]) if int(ctx_m.sum()) >= 10 else None

                    trans_layers[str(l)] = {
                        "r_ang_rad_all": vel_cat["r_ang_rad_ratio_of_medians"],
                        "r_ang_rad_mean_ratio": vel_cat["r_ang_rad_ratio_of_means"],
                        "r_ang_rad_gate": vel_gate["r_ang_rad_ratio_of_medians"],
                        "r_ang_rad_up": vel_up["r_ang_rad_ratio_of_medians"],
                        "r_ang_rad_down": vel_down["r_ang_rad_ratio_of_medians"],
                        "mean_d_ang": vel_cat["mean_d_ang"],
                        "mean_d_rad": vel_cat["mean_d_rad"],
                        "fisher_valley_all": fv_all,
                        "fisher_valley_lexical": fv_lex,
                        "fisher_valley_contextual": fv_ctx,
                    }
                stage_res["transitions"][f"{stage.parent}->{stage.name}"] = trans_layers

        atomic_write_json(shard_path, stage_res)
        summary_stages[stage.name] = stage_res
        release_model(model)
        if evict_cache:
            # Only evict if next stage uses a different repo_id
            next_repos = {s.repo_id for s in stages[stages.index(stage) + 1 :]}
            if stage.repo_id not in next_repos:
                evict_hf_repo_cache(stage.repo_id)

    summary = {"lineage": lineage_name, "mode": "atlas", "smoke": smoke, "stages": summary_stages}
    atomic_write_json(out_dir / f"p3_{lineage_name}_atlas_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Double-Dissociation (Direct V4 + N13 Bridge on Base -> RLVR)
# ---------------------------------------------------------------------------

def run_mode_double_dissoc(
    lineage_name: str,
    spec: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    smoke: bool,
    seed: int,
    evict_cache: bool,
    force: bool,
) -> Dict[str, Any]:
    """Run Mode 2: Quantile-Gated Ablation + Dynamic Zone-1/Zone-2 Masked Delta W_RL Transplant."""
    mode_dir = out_dir / lineage_name / "double_dissoc"
    mode_dir.mkdir(parents=True, exist_ok=True)
    shard_q = mode_dir / "shard_quantile_ablation.json"
    shard_z = mode_dir / "shard_zone_transplant.json"

    stage_by_name = {s.name: s for s in spec["stages"]}
    base_stage = stage_by_name[spec["double_dissoc_base"]]
    rl_stage = stage_by_name[spec["double_dissoc_rl"]]

    probe_layers = spec["probe_layers"]
    all_layers = list(range(int(spec["n_layers"])))
    batch_size = int(spec["batch_size"])
    n_gsm = 16 if smoke else 128
    n_wiki = 32 if smoke else 128
    seq_len = 192
    max_new_tokens = 128 if smoke else 256

    import json
    if shard_q.exists() and shard_z.exists() and not force:
        _log(f"[double_dissoc] Resuming from existing shards in {mode_dir}")
        res = {
            "lineage": lineage_name,
            "mode": "double_dissoc",
            "smoke": smoke,
            "quantile_ablation": json.loads(shard_q.read_text()),
            "zone_transplant": json.loads(shard_z.read_text()),
        }
        atomic_write_json(out_dir / f"p3_{lineage_name}_double_dissoc_summary.json", res)
        return res

    # Step 1: Load RL model -> extract full 32-layer MLP weights, compute ref logits, run Quantile-Gated Ablation
    model_rl, tok = load_hf_model_and_tokenizer(rl_stage.repo_id, rl_stage.revision, device, dtype)
    adapter_rl = MLPAdapter.from_model(model_rl)

    wiki_ids = load_wikitext103_tokens(tok, n_docs=n_wiki, seq_len=seq_len, seed=seed)
    gsm_probs = load_gsm8k_problems(n_problems=n_gsm, seed=seed)
    gsm_ids, gsm_ans_mask = tokenize_gsm8k_pairs(tok, gsm_probs, seq_len=seq_len)

    # Extract RL 32-layer MLP weights to CPU (bf16/fp16 ~8.6 GB) for Step 2
    w_rl_cpu = extract_mlp_weights_cpu(adapter_rl, all_layers, dtype=torch.bfloat16)

    # Reference RL logits on GSM8K for teacher-forced answer-token KL
    ref_gsm_logits_rl = compute_logits_fp32(model_rl, gsm_ids, batch_size, device)

    if shard_q.exists() and not force:
        q_res = json.loads(shard_q.read_text())
    else:
        nll_wiki_clean = compute_nll_fp32(model_rl, wiki_ids, batch_size, device)
        gsm_clean = evaluate_gsm8k_pass1(model_rl, tok, gsm_probs, device, max_new_tokens=max_new_tokens)

        rot_map_probe = {
            l: _fast_haar_orthogonal_fp32(adapter_rl.d_mlp, seed=seed + l * 131, device=device)
            for l in probe_layers
        }
        tau_nat, mean_nat, tau_rot, mean_rot = calibrate_layer_quantiles_and_means(
            adapter_rl, wiki_ids, all_layers, DEFAULT_Q_LEVELS, batch_size, device, rot_map=rot_map_probe
        )

        q_res: Dict[str, Any] = {
            "rl_repo": rl_stage.repo_id,
            "rl_revision": rl_stage.revision,
            "clean": {"wiki_nll": nll_wiki_clean, "gsm8k": gsm_clean},
            "conditions": {},
        }

        eval_grid = [
            ("probe4", probe_layers, q, basis)
            for q in DEFAULT_Q_LEVELS
            for basis in ("native", "rotated")
        ] + [
            ("all32", all_layers, 0.922, "native")
        ]

        for tag, lyrs, q, basis in eval_grid:
            key = f"{tag}_q{q}_{basis}"
            _log(f"[double_dissoc] Running quantile ablation {key}...")
            t_map = tau_nat[q] if basis == "native" else tau_rot[q]
            with QuantileAblationContext(
                adapter_rl, lyrs, q=q, basis=basis, mode="zero",
                tau_map=t_map, rot_map=rot_map_probe if basis == "rotated" else None,
            ):
                nll_abl = compute_nll_fp32(model_rl, wiki_ids, batch_size, device)
                ans_kl = compute_masked_kl_vs_ref_fp32(model_rl, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
                gsm_abl = evaluate_gsm8k_pass1(model_rl, tok, gsm_probs, device, max_new_tokens=max_new_tokens)

            q_res["conditions"][key] = {
                "layers_tag": tag,
                "q": q,
                "basis": basis,
                "wiki_nll": nll_abl,
                "wiki_delta_pct_nll": 100.0 * (nll_abl - nll_wiki_clean) / max(nll_wiki_clean, 1e-12),
                "gsm8k_pass_at_1": gsm_abl["pass_at_1"],
                "gsm8k_delta_pp": 100.0 * (gsm_abl["pass_at_1"] - gsm_clean["pass_at_1"]),
                "gsm8k_answer_kl": ans_kl,
            }

        atomic_write_json(shard_q, q_res)

    release_model(model_rl)
    if evict_cache and rl_stage.repo_id != base_stage.repo_id:
        evict_hf_repo_cache(rl_stage.repo_id)

    # Step 2: Load Base model -> compute exact fp32 Delta W_RL, run Dynamic Zone-1 / Zone-2 / Random-Matched transplant
    if shard_z.exists() and not force:
        z_res = json.loads(shard_z.read_text())
    else:
        model_base, tok_base = load_hf_model_and_tokenizer(base_stage.repo_id, base_stage.revision, device, dtype)
        adapter_base = MLPAdapter.from_model(model_base)
        w_base_cpu = extract_mlp_weights_cpu(adapter_base, all_layers, dtype=torch.bfloat16)
        deltas_fp32 = compute_mlp_deltas_fp32(w_base_cpu, w_rl_cpu)
        del w_rl_cpu
        gc.collect()

        # Calibrate Base |a_base| q=92.2% thresholds on GSM8K corpus across all 32 layers
        tau_base_nat, _, _, _ = calibrate_layer_quantiles_and_means(
            adapter_base, gsm_ids, all_layers, [0.922], batch_size, device, rot_map=None
        )
        tau_92_map = tau_base_nat[0.922]

        gsm_base = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
        kl_base = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)

        z_res: Dict[str, Any] = {
            "base_repo": base_stage.repo_id,
            "base_revision": base_stage.revision,
            "base": {"gsm8k": gsm_base, "gsm8k_answer_kl_to_rl": kl_base},
            "zones": {},
        }

        for zone in ("zone1", "zone2", "random_matched_z2", "random_matched_z1", "full"):
            _log(f"[double_dissoc] Running dynamic zone transplant: {zone}...")
            with DynamicZoneDeltaContext(
                adapter_base, deltas_fp32, tau_92_map, zone=zone, q_zone2=0.922, seed=seed
            ):
                gsm_z = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
                kl_z = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
            z_res["zones"][zone] = {
                "gsm8k_pass_at_1": gsm_z["pass_at_1"],
                "gsm8k_n_correct": gsm_z["n_correct"],
                "gsm8k_answer_kl_to_rl": kl_z,
            }

        atomic_write_json(shard_z, z_res)
        release_model(model_base)
        if evict_cache:
            evict_hf_repo_cache(base_stage.repo_id)

    summary = {
        "lineage": lineage_name,
        "mode": "double_dissoc",
        "smoke": smoke,
        "quantile_ablation": q_res,
        "zone_transplant": z_res,
    }
    atomic_write_json(out_dir / f"p3_{lineage_name}_double_dissoc_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Mode 3: Spectral Re-Gating (SwiGLU 3-way + Top-r SVD vs Top-k vs DARE 0.1%)
# ---------------------------------------------------------------------------

def run_mode_spectral_regate(
    lineage_name: str,
    spec: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    smoke: bool,
    seed: int,
    evict_cache: bool,
    force: bool,
) -> Dict[str, Any]:
    """Run Mode 3: Spectral delocalization, 3-way SwiGLU transplant, SVD vs top-k vs DARE 0.1%."""
    mode_dir = out_dir / lineage_name / "spectral_regate"
    mode_dir.mkdir(parents=True, exist_ok=True)
    shard_spec = mode_dir / "shard_delocalization.json"
    shard_swiglu = mode_dir / "shard_swiglu_3way.json"
    shard_svd = mode_dir / "shard_svd_vs_topk_vs_dare.json"

    stage_by_name = {s.name: s for s in spec["stages"]}
    base_stage = stage_by_name[spec["double_dissoc_base"]]
    rl_stage = stage_by_name[spec["double_dissoc_rl"]]
    probe_layers = spec["probe_layers"]
    all_layers = list(range(int(spec["n_layers"])))
    batch_size = int(spec["batch_size"])
    n_gsm = 16 if smoke else 128
    seq_len = 192
    max_new_tokens = 128 if smoke else 256

    import json

    # 3A: Singular-vector delocalization on probe layers for Stage2, SFT, RLVR transitions
    if shard_spec.exists() and not force:
        spec_res = json.loads(shard_spec.read_text())
    else:
        probe_cache = out_dir / lineage_name / "_probe_cache"
        probe_cache.mkdir(parents=True, exist_ok=True)
        needed_stages = sorted({s for _, a, b in spec["spectral_transitions"] for s in (a, b)})
        for s_name in needed_stages:
            snap_path = probe_cache / f"mlp_probe_{s_name}.pt"
            if not snap_path.exists():
                st = stage_by_name[s_name]
                m, _ = load_hf_model_and_tokenizer(st.repo_id, st.revision, device, dtype)
                ad = MLPAdapter.from_model(m)
                torch.save(extract_mlp_weights_cpu(ad, probe_layers, dtype=torch.float32), snap_path)
                release_model(m)
                if evict_cache and st.repo_id not in (base_stage.repo_id, rl_stage.repo_id):
                    evict_hf_repo_cache(st.repo_id)

        spec_res: Dict[str, Any] = {"transitions": {}}
        for t_name, a_name, b_name in spec["spectral_transitions"]:
            wa = torch.load(probe_cache / f"mlp_probe_{a_name}.pt", weights_only=False)
            wb = torch.load(probe_cache / f"mlp_probe_{b_name}.pt", weights_only=False)
            t_out: Dict[str, Any] = {}
            for l in probe_layers:
                l_out: Dict[str, Any] = {}
                for proj, n_axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                    dw = (wb[l][proj].to(torch.float32) - wa[l][proj].to(torch.float32)).to(device)
                    l_out[proj] = analyze_delta_w_spectrum(dw, neuron_axis=n_axis, top_k_sv=16)
                t_out[str(l)] = l_out
            spec_res["transitions"][t_name] = t_out
        atomic_write_json(shard_spec, spec_res)

    # 3B & 3C: Causal 3-way SwiGLU transplant + Top-r SVD vs matched-Frobenius top-k neurons vs DARE 0.1%
    if shard_swiglu.exists() and shard_svd.exists() and not force:
        swiglu_res = json.loads(shard_swiglu.read_text())
        svd_res = json.loads(shard_svd.read_text())
    else:
        # Load RL model to extract 32-layer MLP weights & ref logits
        model_rl, tok = load_hf_model_and_tokenizer(rl_stage.repo_id, rl_stage.revision, device, dtype)
        adapter_rl = MLPAdapter.from_model(model_rl)
        gsm_probs = load_gsm8k_problems(n_problems=n_gsm, seed=seed)
        gsm_ids, gsm_ans_mask = tokenize_gsm8k_pairs(tok, gsm_probs, seq_len=seq_len)

        w_rl_cpu = extract_mlp_weights_cpu(adapter_rl, all_layers, dtype=torch.bfloat16)
        ref_gsm_logits_rl = compute_logits_fp32(model_rl, gsm_ids, batch_size, device)
        gsm_rl_clean = evaluate_gsm8k_pass1(model_rl, tok, gsm_probs, device, max_new_tokens=max_new_tokens)

        release_model(model_rl)
        if evict_cache and rl_stage.repo_id != base_stage.repo_id:
            evict_hf_repo_cache(rl_stage.repo_id)

        # Load Base model & compute exact fp32 deltas
        model_base, tok_base = load_hf_model_and_tokenizer(base_stage.repo_id, base_stage.revision, device, dtype)
        adapter_base = MLPAdapter.from_model(model_base)
        w_base_cpu = extract_mlp_weights_cpu(adapter_base, all_layers, dtype=torch.bfloat16)
        deltas_fp32 = compute_mlp_deltas_fp32(w_base_cpu, w_rl_cpu)
        del w_rl_cpu
        gc.collect()

        gsm_base = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
        kl_base = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)

        # 3B: Causal 3-way SwiGLU transplant
        if shard_swiglu.exists() and not force:
            swiglu_res = json.loads(shard_swiglu.read_text())
        else:
            swiglu_res = {
                "base": {"gsm8k_pass_at_1": gsm_base["pass_at_1"], "gsm8k_answer_kl_to_rl": kl_base},
                "full_rl_model": {"gsm8k_pass_at_1": gsm_rl_clean["pass_at_1"]},
                "conditions": {},
            }
            swiglu_configs = {
                "gate_only": ("gate_proj",),
                "up_only": ("up_proj",),
                "down_only": ("down_proj",),
                "gate_and_down": ("gate_proj", "down_proj"),
                "full_mlp": ("gate_proj", "up_proj", "down_proj"),
            }
            for cname, active_projs in swiglu_configs.items():
                _log(f"[spectral_regate] 3-way SwiGLU transplant: {cname}...")
                sub_deltas = {
                    l: {p: deltas_fp32[l][p] for p in active_projs}
                    for l in all_layers
                }
                apply_mlp_delta_inplace(adapter_base, w_base_cpu, sub_deltas)
                gsm_c = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
                kl_c = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
                swiglu_res["conditions"][cname] = {
                    "gsm8k_pass_at_1": gsm_c["pass_at_1"],
                    "gsm8k_n_correct": gsm_c["n_correct"],
                    "gsm8k_answer_kl_to_rl": kl_c,
                }
            apply_mlp_delta_inplace(adapter_base, w_base_cpu, None)
            atomic_write_json(shard_swiglu, swiglu_res)

        # 3C: Top-r SVD vs matched-Frobenius top-k neurons vs DARE 0.1% (1/q)
        if shard_svd.exists() and not force:
            svd_res = json.loads(shard_svd.read_text())
        else:
            svd_res = {
                "base": {"gsm8k_pass_at_1": gsm_base["pass_at_1"], "gsm8k_answer_kl_to_rl": kl_base},
                "full_rl_model": {"gsm8k_pass_at_1": gsm_rl_clean["pass_at_1"]},
                "conditions": {},
            }
            for r in DEFAULT_SVD_RANKS:
                _log(f"[spectral_regate] Building top-{r} SVD & matched-Frobenius top-k neurons...")
                svd_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
                topk_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
                k_list: List[int] = []
                for l in all_layers:
                    sg = build_top_r_svd_delta(deltas_fp32[l]["gate_proj"].to(device), rank=r).cpu()
                    su = build_top_r_svd_delta(deltas_fp32[l]["up_proj"].to(device), rank=r).cpu()
                    sd = build_top_r_svd_delta(deltas_fp32[l]["down_proj"].to(device), rank=r).cpu()
                    svd_deltas[l] = {"gate_proj": sg, "up_proj": su, "down_proj": sd}

                    target_frob_sq = float(sg.pow(2).sum().item() + su.pow(2).sum().item() + sd.pow(2).sum().item())
                    tg, tu, td, k_sel = build_matched_frobenius_topk_neuron_delta(
                        deltas_fp32[l]["gate_proj"], deltas_fp32[l]["up_proj"], deltas_fp32[l]["down_proj"],
                        target_frob_sq=target_frob_sq,
                    )
                    topk_deltas[l] = {"gate_proj": tg, "up_proj": tu, "down_proj": td}
                    k_list.append(k_sel)

                apply_mlp_delta_inplace(adapter_base, w_base_cpu, svd_deltas)
                gsm_s = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
                kl_s = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
                svd_res["conditions"][f"svd_r{r}"] = {
                    "rank": r,
                    "gsm8k_pass_at_1": gsm_s["pass_at_1"],
                    "gsm8k_n_correct": gsm_s["n_correct"],
                    "gsm8k_answer_kl_to_rl": kl_s,
                }

                apply_mlp_delta_inplace(adapter_base, w_base_cpu, topk_deltas)
                gsm_k = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
                kl_k = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
                svd_res["conditions"][f"topk_neurons_match_r{r}"] = {
                    "matched_rank": r,
                    "mean_k_neurons": float(np.mean(k_list)),
                    "gsm8k_pass_at_1": gsm_k["pass_at_1"],
                    "gsm8k_n_correct": gsm_k["n_correct"],
                    "gsm8k_answer_kl_to_rl": kl_k,
                }

            # DARE random q=0.1% (1/q)
            _log(f"[spectral_regate] Building DARE random q={DEFAULT_DARE_KEEP_PROB} (1/q)...")
            dare_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
            for l in all_layers:
                dare_deltas[l] = {
                    p: build_dare_delta(deltas_fp32[l][p], keep_prob=DEFAULT_DARE_KEEP_PROB, seed=seed + l * 31 + pi)
                    for pi, p in enumerate(("gate_proj", "up_proj", "down_proj"))
                }
            apply_mlp_delta_inplace(adapter_base, w_base_cpu, dare_deltas)
            gsm_d = evaluate_gsm8k_pass1(model_base, tok_base, gsm_probs, device, max_new_tokens=max_new_tokens)
            kl_d = compute_masked_kl_vs_ref_fp32(model_base, ref_gsm_logits_rl, gsm_ids, gsm_ans_mask, batch_size, device)
            svd_res["conditions"]["dare_0.1pct"] = {
                "keep_prob": DEFAULT_DARE_KEEP_PROB,
                "gsm8k_pass_at_1": gsm_d["pass_at_1"],
                "gsm8k_n_correct": gsm_d["n_correct"],
                "gsm8k_answer_kl_to_rl": kl_d,
            }
            apply_mlp_delta_inplace(adapter_base, w_base_cpu, None)
            atomic_write_json(shard_svd, svd_res)

        release_model(model_base)
        if evict_cache:
            evict_hf_repo_cache(base_stage.repo_id)

    summary = {
        "lineage": lineage_name,
        "mode": "spectral_regate",
        "smoke": smoke,
        "delocalization": spec_res,
        "swiglu_3way": swiglu_res,
        "svd_vs_topk_vs_dare": svd_res,
    }
    atomic_write_json(out_dir / f"p3_{lineage_name}_spectral_regate_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3: Post-Training Physics & V4+N13 Double-Dissociation")
    p.add_argument("--lineage", choices=sorted(LINEAGE_SPECS.keys()), default="olmo3-7b")
    p.add_argument("--mode", choices=("atlas", "double_dissoc", "spectral_regate", "all"), default="all")
    p.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v5/p3"))
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (32 docs / 16 GSM8K problems)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_evict_cache", action="store_true", help="Disable automatic HF cache eviction")
    p.add_argument("--force", action="store_true", help="Re-run even if resumable shards exist")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    spec = LINEAGE_SPECS[args.lineage]
    device = torch.device(args.device)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    evict_cache = not args.no_evict_cache

    modes = ("atlas", "double_dissoc", "spectral_regate") if args.mode == "all" else (args.mode,)
    for m in modes:
        _log(f"=== Starting Phase 3 | lineage={args.lineage} | mode={m} | smoke={args.smoke} ===")
        if m == "atlas":
            run_mode_atlas(args.lineage, spec, args.out_dir, device, dtype, args.smoke, args.seed, evict_cache, args.force)
        elif m == "double_dissoc":
            run_mode_double_dissoc(args.lineage, spec, args.out_dir, device, dtype, args.smoke, args.seed, evict_cache, args.force)
        elif m == "spectral_regate":
            run_mode_spectral_regate(args.lineage, spec, args.out_dir, device, dtype, args.smoke, args.seed, evict_cache, args.force)
        _log(f"=== Finished Phase 3 | lineage={args.lineage} | mode={m} ===")


if __name__ == "__main__":
    main()
