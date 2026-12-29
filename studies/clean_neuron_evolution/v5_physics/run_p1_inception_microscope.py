"""Phase 1: Inception Microscope (t = 0 -> 5% -> 100%) + GELU Mean-Ablation Flip.

Tracks the 4 physical clocks of neuron symmetry breaking across pretraining checkpoints
strictly in fp32/fp64 with zero Procrustes alignment:
  - Clock 1 (Delta_ctx(t)): Alignment-free dual/Woodbury Ridge AUROC_probe(H(t) -> T_final)
    vs AUROC_neuron(a_j(t) -> T_final), plus prefix-matching induction-head score.
  - Clock 2 (F1(t) & SwiGLU B_j(t)): F1_trained(t), F1_init(t), F1_learned_ratio(t) at
    top_1pct and bot_92.2pct, plus SwiGLU |cos(w_g, w_u)| for rare-tail vs bulk neurons.
  - Clock 3 (rot/nat KL at q = 92.2%, Zero-Ablation AND Mean-Ablation): Native vs
    Haar-rotated Delta% NLL and KL when replacing bottom 92.2% of |a| with (a) 0.0 and
    (b) per-neuron mean(a_j), plus mean-floor energy ratio rho_mean.
  - Clock 4 (t_commit & Law 3 Cone-Turnover): Jaccard(top-32(t), top-32(final)),
    weight drift angle Delta_psi, h_perp spherical-cap aperture theta_cap(t),
    dead-neuron fraction, and val_loss.

Shard-resumable: saves atomic per-checkpoint JSON `<out_dir>/{family}_{ckpt}.json`
(skipping completed shards) and aggregates into `<out_dir>/{family}_inception_summary.json`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.stats import atomic_write_json, atomic_write_npz
from studies.clean_neuron_evolution.lib.ward_geometry import (
    cosine_normalize,
    orthogonalize_residuals,
)
from studies.clean_neuron_evolution.experiments.run_v4_forensic_and_halign import (
    compute_auroc_fp64,
    fit_eval_ridge_probe_auroc,
    select_top_k_one_per_doc,
)
from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    compute_f1_trained_vs_init_fp32,
    kl_div_from_logits_fp32,
    make_full_orthogonal_matrix_fp32,
)


# ---------------------------------------------------------------------------
# Verified Family & Checkpoint Grids
# ---------------------------------------------------------------------------

P1_FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "pythia160m": {
        "model_id": "EleutherAI/pythia-160m",
        "checkpoints": [
            "step0", "step1", "step2", "step4", "step8", "step16", "step32",
            "step64", "step128", "step256", "step512", "step1000", "step2000",
            "step4000", "step7000", "step143000",
        ],
        "layers": [2, 5, 8, 10],
        "batch_size": 32,
        "evict_cache": False,
    },
    "pythia6.9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "checkpoints": [
            "step0", "step4", "step16", "step64", "step128", "step256",
            "step512", "step1000", "step2000", "step7000", "step143000",
        ],
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
        "evict_cache": True,
    },
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "checkpoints": [
            "stage1-step0", "stage1-step1000", "stage1-step2000", "stage1-step4000",
            "stage1-step7000", "stage1-step28000", "stage1-step71000", "stage1-step1413814",
        ],
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
        "evict_cache": True,
    },
    "olmo2-1b": {
        "model_id": "allenai/OLMo-2-0425-1B",
        "checkpoints": [
            "stage1-step0-tokens0B",
            "stage1-step300-tokens1B",
            "stage1-step10000-tokens21B",
            "main",
        ],
        "layers": [3, 7, 11, 14],
        "batch_size": 16,
        "evict_cache": False,
    },
}

P1_F1_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("top_1pct", 0.990, 1.000),
    ("bot_92.2pct", 0.000, 0.922),
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def cleanup_hf_model_cache(model_id: str) -> None:
    """Remove downloaded HF hub snapshots/blobs/xet for model_id to keep disk bounded."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    if repo_dir.is_dir():
        shutil.rmtree(repo_dir, ignore_errors=True)
    for extra in ("blobs", "xet"):
        d = hub_dir / extra
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pure Math Core (CPU unit-tested, fp32/fp64)
# ---------------------------------------------------------------------------

def mask_weakest_native_fp32(
    a: torch.Tensor,
    threshold: float,
    mode: Literal["zero", "mean"] = "zero",
    mean_vec: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Replace |a| < threshold in native neuron basis with 0.0 or per-neuron mean_vec (fp32)."""
    a32 = a.to(torch.float32)
    keep = a32.abs() >= float(threshold)
    if mode == "zero":
        masked = torch.where(keep, a32, torch.zeros_like(a32))
    elif mode == "mean":
        if mean_vec is None:
            raise ValueError("mean_vec must be provided when mode='mean'")
        mu = mean_vec.to(device=a32.device, dtype=torch.float32)
        while mu.ndim < a32.ndim:
            mu = mu.unsqueeze(0)
        masked = torch.where(keep, a32, mu.expand_as(a32))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")
    frac_ablated = float(1.0 - keep.to(torch.float32).mean().item())
    return masked, frac_ablated


def mask_weakest_rotated_fp32(
    a: torch.Tensor,
    R: torch.Tensor,
    threshold: float,
    mode: Literal["zero", "mean"] = "zero",
    mean_rot_vec: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Rotate a_rot = a @ R.T, replace |a_rot| < threshold with 0.0 or mean_rot_vec, rotate back (fp32)."""
    a32 = a.to(torch.float32)
    R32 = R.to(device=a32.device, dtype=torch.float32)
    a_rot = torch.matmul(a32, R32.t())
    keep = a_rot.abs() >= float(threshold)
    if mode == "zero":
        a_rot_masked = torch.where(keep, a_rot, torch.zeros_like(a_rot))
    elif mode == "mean":
        if mean_rot_vec is None:
            raise ValueError("mean_rot_vec must be provided when mode='mean'")
        mu = mean_rot_vec.to(device=a32.device, dtype=torch.float32)
        while mu.ndim < a_rot.ndim:
            mu = mu.unsqueeze(0)
        a_rot_masked = torch.where(keep, a_rot, mu.expand_as(a_rot))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")
    a_back = torch.matmul(a_rot_masked, R32)
    frac_ablated = float(1.0 - keep.to(torch.float32).mean().item())
    return a_back, frac_ablated


def compute_rho_mean_fp64(
    a_flat: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute Law 2 mean-floor energy ratio rho_mean = ||mu_bulk||^2 / E[||a_bulk - mu_bulk||^2].

    Here a_bulk = a * 1_{|a| < threshold} is the exact vector zeroed by bottom-q% zero-ablation.
    Its mean mu_bulk = E[a_bulk] is the coherent rank-1 shift injected by zero-ablation,
    and E[||a_bulk - mu_bulk||^2] is its centered fluctuation energy.
    """
    arr = np.asarray(a_flat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"a_flat must be 2D [N_tok, d_mlp], got {arr.shape}")
    bulk = np.where(np.abs(arr) < float(threshold), arr, 0.0)
    mu_bulk = np.mean(bulk, axis=0)
    centered = bulk - mu_bulk[None, :]
    mean_energy = float(np.dot(mu_bulk, mu_bulk))
    var_energy = float(np.mean(np.sum(centered * centered, axis=1)))
    rho_mean = float(mean_energy / max(var_energy, 1e-12))
    return {
        "rho_mean": rho_mean,
        "mean_bulk_sq_norm": mean_energy,
        "centered_bulk_var": var_energy,
    }


def score_prefix_matching_from_attentions(
    attentions: Sequence[torch.Tensor],
    half_len: int,
    has_bos: bool = False,
) -> Dict[str, Any]:
    """Compute Olsson et al. prefix-matching induction-head score from attention tensors.

    For repeated random sequences [t_0..t_{L-1}, t_0..t_{L-1}] (or with leading BOS),
    at query position q = offset + i + L (second occurrence of t_i), measures attention
    weight back to key position k = offset + i + 1 (token following first occurrence of t_i),
    averaged over i = 0 .. L - 2 and batch items.
    """
    L = int(half_len)
    offset = 1 if has_bos else 0
    if L < 2:
        raise ValueError(f"half_len must be >= 2, got {L}")

    q_idx = torch.arange(offset + L, offset + 2 * L - 1, dtype=torch.long)
    k_idx = torch.arange(offset + 1, offset + L, dtype=torch.long)

    per_head_scores: List[float] = []
    per_layer_max: List[float] = []
    best_layer = -1
    best_head = -1
    best_score = -1.0

    for l_i, attn in enumerate(attentions):
        # attn: [B, H, T, T]
        a32 = attn.detach().to(torch.float32)
        if a32.ndim != 4:
            raise ValueError(f"Expected 4D attention tensor [B, H, T, T], got {tuple(a32.shape)}")
        T = a32.shape[-1]
        if int(q_idx[-1].item()) >= T:
            raise ValueError(f"Attention seq_len {T} too short for half_len={L}, has_bos={has_bos}")
        qi = q_idx.to(device=a32.device)
        ki = k_idx.to(device=a32.device)
        # Gather diagonal offset [B, H, L-1]
        diag_vals = a32[:, :, qi, ki]
        head_means = diag_vals.mean(dim=(0, 2)).cpu().numpy().astype(np.float64)
        layer_max = float(np.max(head_means))
        per_layer_max.append(layer_max)
        for h_i, sc in enumerate(head_means.tolist()):
            per_head_scores.append(float(sc))
            if sc > best_score:
                best_score = float(sc)
                best_layer = int(l_i)
                best_head = int(h_i)

    arr = np.asarray(per_head_scores, dtype=np.float64)
    top_k = min(10, arr.size)
    top10_mean = float(np.mean(np.sort(arr)[-top_k:])) if arr.size > 0 else 0.0
    return {
        "max_head_score": float(best_score) if arr.size > 0 else 0.0,
        "top10_head_mean": top10_mean,
        "all_heads_mean": float(np.mean(arr)) if arr.size > 0 else 0.0,
        "best_layer": best_layer,
        "best_head": best_head,
        "per_layer_max": per_layer_max,
    }


@torch.inference_mode()
def compute_induction_head_score(
    model,
    vocab_size: int,
    device: torch.device,
    n_seqs: int = 16,
    half_len: int = 40,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Run 16 synthetic repeated random sequences of length 2*40 and score induction heads."""
    rng = np.random.default_rng(int(seed))
    # Avoid very low special-token IDs (0..99) when vocab is large
    lo_id = 100 if vocab_size > 1000 else 0
    hi_id = max(lo_id + 10, vocab_size - 10)
    half = rng.integers(lo_id, hi_id, size=(int(n_seqs), int(half_len)), dtype=np.int64)
    seqs = np.concatenate([half, half], axis=1)  # [n_seqs, 2*half_len]
    input_ids = torch.as_tensor(seqs, dtype=torch.long, device=device)

    # Ensure eager attention so output_attentions=True returns attention weights reliably
    cfg = getattr(model, "config", None)
    prev_impl = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    switched = False
    try:
        if cfg is not None and prev_impl != "eager":
            try:
                model.set_attn_implementation("eager")
                switched = True
            except Exception:
                try:
                    cfg._attn_implementation = "eager"
                    switched = True
                except Exception:
                    pass
        out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
        attentions = getattr(out, "attentions", None)
        if attentions is None or len(attentions) == 0 or attentions[0] is None:
            raise RuntimeError("Model returned empty attentions even with output_attentions=True")
        return score_prefix_matching_from_attentions(attentions, half_len=half_len, has_bos=False)
    finally:
        if switched and cfg is not None and prev_impl is not None:
            try:
                model.set_attn_implementation(prev_impl)
            except Exception:
                try:
                    cfg._attn_implementation = prev_impl
                except Exception:
                    pass


def compute_swiglu_bilinear_alignment_fp64(
    W_g: np.ndarray,
    W_u: np.ndarray,
    rare_indices: Sequence[int],
) -> Dict[str, float]:
    """Compute Law 1 SwiGLU bilinear alignment B_j = cos(w_g,j, w_u,j) for rare-tail vs bulk."""
    Wg = np.asarray(W_g, dtype=np.float64)
    Wu = np.asarray(W_u, dtype=np.float64)
    if Wg.ndim != 2 or Wu.shape != Wg.shape:
        raise ValueError(f"W_g and W_u must be 2D of matching shape, got {Wg.shape} vs {Wu.shape}")
    d_mlp = Wg.shape[0]
    Wg_n = cosine_normalize(Wg)
    Wu_n = cosine_normalize(Wu)
    signed_cos = np.sum(Wg_n * Wu_n, axis=1)
    abs_cos = np.abs(signed_cos)

    rare_mask = np.zeros(d_mlp, dtype=bool)
    for idx in rare_indices:
        if 0 <= int(idx) < d_mlp:
            rare_mask[int(idx)] = True
    bulk_mask = ~rare_mask

    rare_abs = float(np.mean(abs_cos[rare_mask])) if np.any(rare_mask) else 0.0
    bulk_abs = float(np.mean(abs_cos[bulk_mask])) if np.any(bulk_mask) else 0.0
    rare_signed = float(np.mean(signed_cos[rare_mask])) if np.any(rare_mask) else 0.0
    bulk_signed = float(np.mean(signed_cos[bulk_mask])) if np.any(bulk_mask) else 0.0
    return {
        "rare_mean_abs_cos": rare_abs,
        "bulk_mean_abs_cos": bulk_abs,
        "rare_mean_signed_cos": rare_signed,
        "bulk_mean_signed_cos": bulk_signed,
        "rare_minus_bulk_abs_cos": float(rare_abs - bulk_abs),
        "n_rare": int(np.sum(rare_mask)),
        "n_bulk": int(np.sum(bulk_mask)),
    }


def compute_weight_drift_angle_fp64(w_t: np.ndarray, w_final: np.ndarray) -> float:
    """Compute angular weight drift Delta_psi = arccos(clamp(w_hat(t) . w_hat(final), -1, 1))."""
    a = np.asarray(w_t, dtype=np.float64).reshape(-1)
    b = np.asarray(w_final, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return float(math.pi / 2.0)
    cos_val = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(math.acos(cos_val))


def compute_hperp_cap_aperture_fp64(
    h_top: np.ndarray,
    w_basis: np.ndarray,
) -> Dict[str, float]:
    """Compute h_perp spherical-cap aperture theta_cap = arccos(clamp(mean_cos_hperp, -1, 1))."""
    h_perp = orthogonalize_residuals(np.asarray(h_top, dtype=np.float64), np.asarray(w_basis, dtype=np.float64))
    Xn = cosine_normalize(h_perp)
    n = Xn.shape[0]
    if n < 2:
        return {"mean_cos_hperp": 0.0, "theta_cap_rad": float(math.pi / 2.0)}
    G = Xn @ Xn.T
    mean_cos = float((np.sum(G) - np.trace(G)) / float(n * (n - 1)))
    mean_cos_c = float(np.clip(mean_cos, -1.0, 1.0))
    return {
        "mean_cos_hperp": mean_cos_c,
        "theta_cap_rad": float(math.acos(mean_cos_c)),
    }


def fit_law3_cone_turnover_regression(
    jaccards: Sequence[float],
    delta_psis: Sequence[float],
    theta_caps: Sequence[float],
    theta_caps_final: Optional[Sequence[float]] = None,
    jacc_floor: float = 1e-4,
) -> Dict[str, Any]:
    """Fit Law 3 OLS regression: -ln(Jaccard) = a + b * x, where x = (Delta_psi / theta_cap)^2.

    If theta_caps_final is provided, uses the symmetric denominator
    x = Delta_psi^2 / (theta_cap(t)^2 + theta_cap(final)^2), matching MASTER_PLAN Law 3;
    otherwise uses x = (Delta_psi / theta_cap(t))^2.
    """
    j = np.asarray(jaccards, dtype=np.float64)
    dp = np.asarray(delta_psis, dtype=np.float64)
    tc = np.asarray(theta_caps, dtype=np.float64)
    if not (j.ndim == dp.ndim == tc.ndim == 1 and j.shape == dp.shape == tc.shape):
        raise ValueError("jaccards, delta_psis, and theta_caps must be 1D of equal length")

    if theta_caps_final is not None:
        tcf = np.asarray(theta_caps_final, dtype=np.float64)
        if tcf.shape != tc.shape:
            raise ValueError("theta_caps_final shape mismatch")
        denom = np.maximum(tc * tc + tcf * tcf, 1e-8)
        x = (dp * dp) / denom
    else:
        denom = np.maximum(tc, 1e-4)
        x = (dp / denom) ** 2

    finite = np.isfinite(j) & np.isfinite(x)
    j = j[finite]
    x = x[finite]

    def _ols(x_arr: np.ndarray, y_arr: np.ndarray) -> Dict[str, Any]:
        n = int(x_arr.size)
        if n < 3 or float(np.std(x_arr)) < 1e-12 or float(np.std(y_arr)) < 1e-12:
            return {
                "n_obs": n,
                "slope": 0.0,
                "intercept": 0.0,
                "r2": 0.0,
                "pearson_r": 0.0,
                "spearman_rho": 0.0,
            }
        X = np.column_stack([np.ones(n, dtype=np.float64), x_arr])
        beta, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
        pred = X @ beta
        ss_res = float(np.sum((y_arr - pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = 0.0 if ss_tot <= 1e-15 else float(1.0 - ss_res / ss_tot)
        pr = float(pearsonr(x_arr, y_arr).statistic)
        sr = float(spearmanr(x_arr, y_arr).statistic)
        return {
            "n_obs": n,
            "slope": float(beta[1]),
            "intercept": float(beta[0]),
            "r2": r2,
            "pearson_r": pr if np.isfinite(pr) else 0.0,
            "spearman_rho": sr if np.isfinite(sr) else 0.0,
        }

    y_all = -np.log(np.clip(j, jacc_floor, 1.0))
    pos_mask = j > 0.0
    res_all = _ols(x, y_all)
    res_pos = _ols(x[pos_mask], -np.log(np.clip(j[pos_mask], 1e-12, 1.0))) if np.any(pos_mask) else _ols(np.zeros(0), np.zeros(0))
    return {
        "all_floored": res_all,
        "positive_jaccard_only": res_pos,
    }


# ---------------------------------------------------------------------------
# Corpus & Model Helpers
# ---------------------------------------------------------------------------

def load_or_build_p1_corpus(
    cache_path: Path,
    tokenizer,
    n_docs: int,
    n_heldout: int,
    seq_len: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Deterministic Salesforce/wikitext (wikitext-103-raw-v1) corpus with train + heldout split."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["train_ids"].shape == (n_docs, seq_len) and d["heldout_ids"].shape == (n_heldout, seq_len):
                return {k: np.asarray(d[k], dtype=np.int64) for k in d.files}

    from datasets import load_dataset

    total_needed = int(n_docs) + int(n_heldout)
    _log(
        f"Streaming {total_needed} docs ({n_docs} train + {n_heldout} held-out) x {seq_len} tokens "
        "from Salesforce/wikitext (wikitext-103-raw-v1)..."
    )
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    seen_hashes: set[bytes] = set()
    collected: List[np.ndarray] = []

    for row in ds:
        txt = row.get("text", "")
        if not isinstance(txt, str):
            continue
        txt_s = txt.strip()
        if len(txt_s) < 200 or txt_s.startswith("="):
            continue
        h = hashlib.blake2b(txt_s.encode("utf-8", errors="ignore"), digest_size=16).digest()
        if h in seen_hashes:
            continue
        toks = tokenizer.encode(txt_s, add_special_tokens=False)
        if len(toks) < seq_len:
            continue
        seen_hashes.add(h)
        collected.append(np.asarray(toks[:seq_len], dtype=np.int64))
        if len(collected) >= total_needed:
            break

    if len(collected) < total_needed:
        raise RuntimeError(f"Only collected {len(collected)}/{total_needed} wikitext docs")

    all_ids = np.stack(collected, axis=0)
    train_ids = all_ids[:n_docs]
    heldout_ids = all_ids[n_docs : n_docs + n_heldout]

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_docs)
    half = n_docs // 2
    d_train_docs = np.sort(perm[:half]).astype(np.int64)
    d_eval_docs = np.sort(perm[half : 2 * half]).astype(np.int64)

    out = {
        "train_ids": train_ids,
        "heldout_ids": heldout_ids,
        "d_train_docs": d_train_docs,
        "d_eval_docs": d_eval_docs,
    }
    atomic_write_npz(cache_path, **out)
    return out


def load_hf_model(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def stream_layer_kurtosis_and_dead_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, Dict[str, Any]]:
    """Stream exact fp64 moments per neuron across input_ids[:, 1:] to select rare_tail & dead frac."""
    n_docs, seq_len = input_ids.shape
    d_mlp = adapter.d_mlp
    s1 = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    s2 = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    s3 = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    s4 = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    max_abs = {l: np.zeros(d_mlp, dtype=np.float64) for l in layers}
    total_tok = 0

    for start in range(0, n_docs, batch_size):
        b_ids = torch.as_tensor(input_ids[start : start + batch_size], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        for l in layers:
            a = io[l]["a"][:, 1:, :].reshape(-1, d_mlp).to(torch.float64)
            s1[l] += a.sum(dim=0).cpu().numpy()
            a2 = a * a
            s2[l] += a2.sum(dim=0).cpu().numpy()
            s3[l] += (a2 * a).sum(dim=0).cpu().numpy()
            s4[l] += (a2 * a2).sum(dim=0).cpu().numpy()
            b_max = a.abs().max(dim=0).values.cpu().numpy()
            max_abs[l] = np.maximum(max_abs[l], b_max)
        total_tok += int(b_ids.shape[0] * (seq_len - 1))

    out: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        m1 = s1[l] / max(total_tok, 1)
        m2 = s2[l] / max(total_tok, 1)
        m3 = s3[l] / max(total_tok, 1)
        m4 = s4[l] / max(total_tok, 1)
        var = np.maximum(m2 - m1 * m1, 0.0)
        std = np.sqrt(var)
        mu4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 * m1) * m2 - 3.0 * (m1 ** 4)
        kurt = np.where(var > 1e-12, mu4 / np.maximum(var * var, 1e-24) - 3.0, -1e9)
        dead_mask = (std < 1e-6) | (max_abs[l] < 1e-6)
        out[l] = {
            "kurtosis": kurt,
            "std": std,
            "dead_frac": float(np.mean(dead_mask)),
        }
    return out


@torch.inference_mode()
def capture_selected_neurons_and_h_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    neurons_by_layer: Dict[int, List[int]],
    batch_size: int,
    device: torch.device,
) -> Dict[int, np.ndarray]:
    """Capture [n_docs, seq_len, K_layer] activations for anchored neurons across input_ids."""
    n_docs, seq_len = input_ids.shape
    layers = sorted(neurons_by_layer.keys())
    acts = {
        l: np.empty((n_docs, seq_len, len(neurons_by_layer[l])), dtype=np.float32)
        for l in layers
    }
    idx_t = {l: torch.as_tensor(neurons_by_layer[l], dtype=torch.long, device=device) for l in layers}

    for start in range(0, n_docs, batch_size):
        end = min(n_docs, start + batch_size)
        b_ids = torch.as_tensor(input_ids[start:end], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        for l in layers:
            acts[l][start:end] = io[l]["a"][:, :, idx_t[l]].cpu().numpy()
    return acts


@torch.inference_mode()
def capture_h_in_at_pairs_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    pairs_by_layer: Dict[int, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> Dict[int, np.ndarray]:
    """Capture fp32 h_in vectors at exact (doc_idx, tok_pos) pairs per layer."""
    layers = sorted(pairs_by_layer.keys())
    d_model = adapter.d_model
    out = {l: np.zeros((pairs_by_layer[l].shape[0], d_model), dtype=np.float32) for l in layers}

    # Build doc -> list of (layer, row_idx, pos)
    doc_to_reqs: Dict[int, List[Tuple[int, int, int]]] = {}
    for l in layers:
        pairs = pairs_by_layer[l]
        for row_i in range(pairs.shape[0]):
            d = int(pairs[row_i, 0])
            p = int(pairs[row_i, 1])
            doc_to_reqs.setdefault(d, []).append((l, row_i, p))

    unique_docs = sorted(doc_to_reqs.keys())
    for start in range(0, len(unique_docs), batch_size):
        batch_docs = unique_docs[start : start + batch_size]
        b_ids = torch.as_tensor(input_ids[batch_docs], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        for b_i, d in enumerate(batch_docs):
            for l, row_i, p in doc_to_reqs[d]:
                out[l][row_i] = io[l]["h_in"][b_i, p].cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Clock 3: Simultaneous 4-Layer q=92.2% Zero-Ablation & Mean-Ablation Eval
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_clock3_zero_and_mean_ablation(
    adapter: MLPAdapter,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    q: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate simultaneous 4-layer q=92.2% native vs Haar-rotated Zero & Mean ablation."""
    n_seq, seq_len = heldout_ids.shape
    d_mlp = adapter.d_mlp
    rng_sub = np.random.default_rng(int(seed) + 777)

    R_by_layer: Dict[int, torch.Tensor] = {}
    for l_idx, lyr in enumerate(layers):
        R_by_layer[lyr] = make_full_orthogonal_matrix_fp32(
            d_mlp=d_mlp, seed=int(seed) + 5000 + l_idx * 97, device=device
        )

    # Pass 1: baseline NLL, baseline logits, per-neuron means, and quantile thresholds
    max_q_samples = 2_000_000
    n_batches = int(math.ceil(n_seq / max(1, batch_size)))
    per_batch_cap = max(1, max_q_samples // max(1, n_batches))

    nat_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rot_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rho_buffers: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rot_buffers: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    baseline_nll_sum = 0.0
    total_pred_tokens = 0
    baseline_logits_cpu: List[torch.Tensor] = []

    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        captured_a: Dict[int, torch.Tensor] = {}
        handles = []
        for lyr in layers:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured_a[l_key] = args[0].detach().to(torch.float32)
                return _hook
            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_cap(lyr)))
        try:
            out = adapter.model(input_ids=b_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = b_ids[:, 1:].contiguous()
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        baseline_nll_sum += float(nll.item())
        total_pred_tokens += int(shift_labels.numel())
        baseline_logits_cpu.append(shift_logits.cpu())

        for lyr in layers:
            a = captured_a[lyr]  # [B, T, d_mlp]
            a_flat = a.reshape(-1, d_mlp)

            a_rot = torch.matmul(a, R_by_layer[lyr].t())
            a_rot_flat = a_rot.reshape(-1, d_mlp)

            nat_abs_flat = a_flat.abs().reshape(-1)
            rot_abs_flat = a_rot_flat.abs().reshape(-1)
            if nat_abs_flat.numel() > per_batch_cap:
                idx = torch.as_tensor(
                    rng_sub.integers(0, nat_abs_flat.numel(), size=per_batch_cap),
                    dtype=torch.long,
                    device=device,
                )
                nat_abs_samples[lyr].append(nat_abs_flat[idx].cpu().numpy())
                rot_abs_samples[lyr].append(rot_abs_flat[idx].cpu().numpy())
            else:
                nat_abs_samples[lyr].append(nat_abs_flat.cpu().numpy())
                rot_abs_samples[lyr].append(rot_abs_flat.cpu().numpy())

            # Subsample up to 256 tokens per batch for rho_mean and conditional bulk mean estimation
            n_t = a_flat.shape[0]
            take = min(256, n_t)
            t_idx = rng_sub.choice(n_t, size=take, replace=False) if n_t > take else np.arange(n_t)
            rho_buffers[lyr].append(a_flat[t_idx].cpu().numpy())
            rot_buffers[lyr].append(a_rot_flat[t_idx].cpu().numpy())
            del a, a_flat, a_rot, a_rot_flat

    val_loss = float(baseline_nll_sum / max(total_pred_tokens, 1))
    tau_nat: Dict[int, float] = {}
    tau_rot: Dict[int, float] = {}
    mu_nat: Dict[int, torch.Tensor] = {}
    mu_rot: Dict[int, torch.Tensor] = {}
    rho_by_layer: Dict[str, Dict[str, float]] = {}

    def _cond_bulk_mean(buf: np.ndarray, tau: float) -> torch.Tensor:
        mask = np.abs(buf) < float(tau)
        counts = mask.sum(axis=0)
        sums = np.where(mask, buf, 0.0).sum(axis=0, dtype=np.float64)
        fallback = buf.mean(axis=0, dtype=np.float64)
        mu = np.where(counts > 0, sums / np.maximum(counts, 1), fallback)
        return torch.as_tensor(mu, dtype=torch.float32, device=device)

    for lyr in layers:
        tau_nat[lyr] = float(np.quantile(np.concatenate(nat_abs_samples[lyr]), q))
        tau_rot[lyr] = float(np.quantile(np.concatenate(rot_abs_samples[lyr]), q))
        nat_buf = np.concatenate(rho_buffers[lyr], axis=0)
        rot_buf = np.concatenate(rot_buffers[lyr], axis=0)
        mu_nat[lyr] = _cond_bulk_mean(nat_buf, tau_nat[lyr])
        mu_rot[lyr] = _cond_bulk_mean(rot_buf, tau_rot[lyr])
        rho_by_layer[str(lyr)] = compute_rho_mean_fp64(nat_buf, tau_nat[lyr])

    mean_rho = float(np.mean([v["rho_mean"] for v in rho_by_layer.values()]))

    def _run_condition(basis: Literal["native", "rotated"], mode: Literal["zero", "mean"]) -> Dict[str, float]:
        nll_sum = 0.0
        kl_sum = 0.0
        frac_sum = 0.0
        n_batches_run = 0

        for b_i, start in enumerate(range(0, n_seq, batch_size)):
            b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
            batch_fracs: List[float] = []
            handles = []

            for lyr in layers:
                def _make_hook(l_key: int):
                    def _hook(_mod, args):
                        a = args[0]
                        if basis == "native":
                            a_new, fr = mask_weakest_native_fp32(
                                a, tau_nat[l_key], mode=mode, mean_vec=mu_nat[l_key]
                            )
                        else:
                            a_new, fr = mask_weakest_rotated_fp32(
                                a, R_by_layer[l_key], tau_rot[l_key], mode=mode, mean_rot_vec=mu_rot[l_key]
                            )
                        batch_fracs.append(fr)
                        return (a_new.to(dtype=a.dtype),) + args[1:]
                    return _hook
                handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_hook(lyr)))

            try:
                out = adapter.model(input_ids=b_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = b_ids[:, 1:].contiguous()
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="sum",
            )
            nll_sum += float(nll.item())
            base_l = baseline_logits_cpu[b_i].to(device=device)
            kl_vals = kl_div_from_logits_fp32(base_l, shift_logits)
            kl_sum += float(kl_vals.sum().item())
            frac_sum += float(np.mean(batch_fracs)) if batch_fracs else 0.0
            n_batches_run += 1

        abl_nll = float(nll_sum / max(total_pred_tokens, 1))
        delta_pct_nll = float(100.0 * (abl_nll - val_loss) / max(val_loss, 1e-12))
        mean_kl = float(kl_sum / max(total_pred_tokens, 1))
        return {
            "abl_nll": abl_nll,
            "delta_pct_nll": delta_pct_nll,
            "kl": mean_kl,
            "frac_ablated": float(frac_sum / max(n_batches_run, 1)),
        }

    zero_nat = _run_condition("native", "zero")
    zero_rot = _run_condition("rotated", "zero")
    mean_nat = _run_condition("native", "mean")
    mean_rot = _run_condition("rotated", "mean")

    del R_by_layer, baseline_logits_cpu
    return {
        "q": float(q),
        "val_loss": val_loss,
        "rho_mean": mean_rho,
        "rho_by_layer": rho_by_layer,
        "zero_ablation": {
            "native": zero_nat,
            "rotated": zero_rot,
            "rot_over_nat_kl": float(zero_rot["kl"] / max(zero_nat["kl"], 1e-12)),
            "rot_over_nat_delta_nll": float(
                zero_rot["delta_pct_nll"] / max(abs(zero_nat["delta_pct_nll"]), 1e-12)
            ),
        },
        "mean_ablation": {
            "native": mean_nat,
            "rotated": mean_rot,
            "rot_over_nat_kl": float(mean_rot["kl"] / max(mean_nat["kl"], 1e-12)),
            "rot_over_nat_delta_nll": float(
                mean_rot["delta_pct_nll"] / max(abs(mean_nat["delta_pct_nll"]), 1e-12)
            ),
        },
    }


# ---------------------------------------------------------------------------
# Phase 1 Anchor (t_final) & Per-Checkpoint Evaluation
# ---------------------------------------------------------------------------

def build_or_load_final_anchor(
    family: str,
    model_id: str,
    final_ckpt: str,
    layers: Sequence[int],
    corpus: Dict[str, np.ndarray],
    out_dir: Path,
    n_neurons_per_layer: int,
    k_top: int,
    n_neg: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    evict_cache: bool,
) -> Dict[str, Any]:
    """Select 24 rare_tail neurons at t_final, harvest T_final, save w(final), compute E_tok AUROC."""
    anchor_json = out_dir / f"{family}_anchor_final.json"
    anchor_npz = out_dir / f"{family}_anchor_final.npz"
    if anchor_json.is_file() and anchor_npz.is_file():
        _log(f"Loaded cached final anchor from {anchor_json}")
        with open(anchor_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with np.load(anchor_npz, allow_pickle=False) as d:
            arrays = {k: np.asarray(d[k]) for k in d.files}
        return {"meta": meta, "arrays": arrays}

    _log(f"Building t_final anchor for {family} @ {final_ckpt}...")
    model = load_hf_model(model_id, final_ckpt, device)
    adapter = MLPAdapter.from_model(model)
    train_ids = corpus["train_ids"]
    d_train_docs = corpus["d_train_docs"]
    d_eval_docs = corpus["d_eval_docs"]

    moments = stream_layer_kurtosis_and_dead_fp32(adapter, train_ids, layers, batch_size, device)
    neurons_by_layer: Dict[int, List[int]] = {}
    neuron_records: List[Dict[str, Any]] = []
    for l in layers:
        kurt = moments[l]["kurtosis"]
        top_n = np.argsort(-kurt, kind="mergesort")[:n_neurons_per_layer]
        neurons_by_layer[l] = [int(x) for x in top_n.tolist()]
        for n_idx in neurons_by_layer[l]:
            neuron_records.append({
                "uid": f"L{l}N{n_idx}",
                "layer": int(l),
                "neuron": int(n_idx),
                "kurtosis_final": float(kurt[n_idx]),
            })

    acts_final = capture_selected_neurons_and_h_fp32(adapter, train_ids, neurons_by_layer, batch_size, device)
    rng = np.random.default_rng(int(seed) + 4242)
    seq_len = train_ids.shape[1]

    # Sample shared doc-disjoint negative pools for D_train and D_eval
    def _sample_neg_pairs(doc_pool: np.ndarray, k_n: int) -> np.ndarray:
        chosen_docs = rng.choice(doc_pool, size=k_n, replace=(k_n > doc_pool.size))
        chosen_pos = rng.integers(1, seq_len, size=k_n)
        return np.stack([chosen_docs, chosen_pos], axis=1).astype(np.int64)

    neg_train_pairs = _sample_neg_pairs(d_train_docs, n_neg)
    neg_eval_pairs = _sample_neg_pairs(d_eval_docs, n_neg)

    embed_w = model.get_input_embeddings().weight.detach().to(torch.float32).cpu().numpy()

    arrays_to_save: Dict[str, np.ndarray] = {
        "neg_train_pairs": neg_train_pairs,
        "neg_eval_pairs": neg_eval_pairs,
    }
    e_tok_aurocs: List[float] = []
    pairs_for_hcap: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    for rec in neuron_records:
        l = rec["layer"]
        n_idx = rec["neuron"]
        uid = rec["uid"]
        local_i = neurons_by_layer[l].index(n_idx)
        scores_all = acts_final[l][:, :, local_i]  # [n_docs, seq_len]

        # Top-32 across all train_ids (for Clock 4 Jaccard)
        t_final_all, _ = select_top_k_one_per_doc(
            scores_all, np.arange(train_ids.shape[0]), k=min(k_top, train_ids.shape[0])
        )
        # Doc-disjoint top-k on D_train and D_eval (for Clock 1 probe)
        k_split = min(k_top, d_train_docs.size, d_eval_docs.size)
        pos_train_pairs, _ = select_top_k_one_per_doc(scores_all[d_train_docs], d_train_docs, k=k_split)
        pos_eval_pairs, _ = select_top_k_one_per_doc(scores_all[d_eval_docs], d_eval_docs, k=k_split)

        arrays_to_save[f"{uid}_T_final"] = t_final_all
        arrays_to_save[f"{uid}_pos_train"] = pos_train_pairs
        arrays_to_save[f"{uid}_pos_eval"] = pos_eval_pairs
        pairs_for_hcap[l].append(t_final_all)

        # Save final weights
        w_obj = adapter.extract_neuron_weights_fp32(l, n_idx, fold_pre_ln=True)
        if adapter.arch == "gelu_bias":
            arrays_to_save[f"{uid}_w_in_final"] = w_obj.w_in
        else:
            arrays_to_save[f"{uid}_w_in_final"] = w_obj.w_u
            arrays_to_save[f"{uid}_w_gate_final"] = w_obj.w_g

        # Static lexical E_tok -> T_final AUROC
        tr_pairs = np.concatenate([pos_train_pairs, neg_train_pairs], axis=0)
        ev_pairs = np.concatenate([pos_eval_pairs, neg_eval_pairs], axis=0)
        y_tr = np.concatenate([np.ones(pos_train_pairs.shape[0], dtype=np.int64), np.zeros(neg_train_pairs.shape[0], dtype=np.int64)])
        y_ev = np.concatenate([np.ones(pos_eval_pairs.shape[0], dtype=np.int64), np.zeros(neg_eval_pairs.shape[0], dtype=np.int64)])

        X_tr_emb = embed_w[train_ids[tr_pairs[:, 0], tr_pairs[:, 1]]]
        X_ev_emb = embed_w[train_ids[ev_pairs[:, 0], ev_pairs[:, 1]]]
        res_emb = fit_eval_ridge_probe_auroc(X_tr_emb, y_tr, X_ev_emb, y_ev)
        rec["e_tok_auroc"] = float(res_emb["auroc"])
        e_tok_aurocs.append(float(res_emb["auroc"]))

    # Capture h_in at T_final to record theta_cap_final
    flat_pairs_by_layer = {l: np.concatenate(pairs_for_hcap[l], axis=0) for l in layers}
    h_cap_final = capture_h_in_at_pairs_fp32(adapter, train_ids, flat_pairs_by_layer, batch_size, device)
    offsets = {l: 0 for l in layers}
    for rec in neuron_records:
        l = rec["layer"]
        uid = rec["uid"]
        k_n = arrays_to_save[f"{uid}_T_final"].shape[0]
        h_top = h_cap_final[l][offsets[l] : offsets[l] + k_n]
        offsets[l] += k_n
        if adapter.arch == "gelu_bias":
            w_basis = arrays_to_save[f"{uid}_w_in_final"]
        else:
            w_basis = np.stack([arrays_to_save[f"{uid}_w_gate_final"], arrays_to_save[f"{uid}_w_in_final"]], axis=0)
        cap = compute_hperp_cap_aperture_fp64(h_top, w_basis)
        rec["theta_cap_final"] = float(cap["theta_cap_rad"])
        rec["mean_cos_hperp_final"] = float(cap["mean_cos_hperp"])

    meta = {
        "family": family,
        "model_id": model_id,
        "final_ckpt": final_ckpt,
        "arch": adapter.arch,
        "d_model": int(adapter.d_model),
        "d_mlp": int(adapter.d_mlp),
        "layers": [int(l) for l in layers],
        "neurons": neuron_records,
        "mean_e_tok_auroc": float(np.mean(e_tok_aurocs)),
    }

    atomic_write_npz(anchor_npz, **arrays_to_save)
    atomic_write_json(anchor_json, meta)

    del model, adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if evict_cache:
        cleanup_hf_model_cache(model_id)

    return {"meta": meta, "arrays": arrays_to_save}


def eval_single_checkpoint(
    family: str,
    model_id: str,
    ckpt: str,
    anchor: Dict[str, Any],
    corpus: Dict[str, np.ndarray],
    batch_size: int,
    n_dirs_f1: int,
    n_init_seeds: int,
    n_ind_seqs: int,
    seed: int,
    device: torch.device,
    evict_cache: bool,
) -> Dict[str, Any]:
    """Evaluate Clocks 1, 2, 3, 4 at a single checkpoint strictly in fp32/fp64."""
    t0 = time.time()
    _log(f"=== Evaluating {family} @ {ckpt} ===")
    model = load_hf_model(model_id, ckpt, device)
    adapter = MLPAdapter.from_model(model)

    meta = anchor["meta"]
    arrays = anchor["arrays"]
    layers: List[int] = [int(l) for l in meta["layers"]]
    neuron_records: List[Dict[str, Any]] = meta["neurons"]
    train_ids = corpus["train_ids"]
    heldout_ids = corpus["heldout_ids"]

    neurons_by_layer: Dict[int, List[int]] = {l: [] for l in layers}
    for rec in neuron_records:
        neurons_by_layer[int(rec["layer"])].append(int(rec["neuron"]))

    # --- Clock 1b: Prefix-matching induction-head score ---
    vocab_size = int(model.get_input_embeddings().weight.shape[0])
    induction = compute_induction_head_score(
        model, vocab_size=vocab_size, device=device, n_seqs=n_ind_seqs, half_len=40, seed=seed + 111
    )

    # --- Clock 1a + Clock 4: Activations on train_ids & h_in at probe / top-32 pairs ---
    moments = stream_layer_kurtosis_and_dead_fp32(adapter, train_ids, layers, batch_size, device)
    dead_frac_mean = float(np.mean([moments[l]["dead_frac"] for l in layers]))

    acts_t = capture_selected_neurons_and_h_fp32(adapter, train_ids, neurons_by_layer, batch_size, device)
    neg_tr = arrays["neg_train_pairs"]
    neg_ev = arrays["neg_eval_pairs"]

    # Collect all (doc, pos) pairs needed per layer for Clock 1 probe AND Clock 4 top-32 h_perp
    probe_pairs_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    top_t_pairs_by_uid: Dict[str, np.ndarray] = {}
    for rec in neuron_records:
        l = int(rec["layer"])
        uid = rec["uid"]
        local_i = neurons_by_layer[l].index(int(rec["neuron"]))
        k_top = arrays[f"{uid}_T_final"].shape[0]
        top_t_pairs, _ = select_top_k_one_per_doc(
            acts_t[l][:, :, local_i], np.arange(train_ids.shape[0]), k=k_top
        )
        top_t_pairs_by_uid[uid] = top_t_pairs
        probe_pairs_by_layer[l].append(arrays[f"{uid}_pos_train"])
        probe_pairs_by_layer[l].append(arrays[f"{uid}_pos_eval"])
        probe_pairs_by_layer[l].append(top_t_pairs)

    # Append shared negatives once per layer
    for l in layers:
        probe_pairs_by_layer[l].append(neg_tr)
        probe_pairs_by_layer[l].append(neg_ev)

    concat_pairs = {l: np.concatenate(probe_pairs_by_layer[l], axis=0) for l in layers}
    h_captured = capture_h_in_at_pairs_fp32(adapter, train_ids, concat_pairs, batch_size, device)

    # Extract shared negative h_in slices from end of each layer's captured array
    h_neg_tr: Dict[int, np.ndarray] = {}
    h_neg_ev: Dict[int, np.ndarray] = {}
    for l in layers:
        n_nt = neg_tr.shape[0]
        n_ne = neg_ev.shape[0]
        h_neg_tr[l] = h_captured[l][-(n_nt + n_ne) : -n_ne]
        h_neg_ev[l] = h_captured[l][-n_ne:]

    offsets = {l: 0 for l in layers}
    per_neuron_out: List[Dict[str, Any]] = []

    for rec in neuron_records:
        l = int(rec["layer"])
        n_idx = int(rec["neuron"])
        uid = rec["uid"]
        local_i = neurons_by_layer[l].index(n_idx)

        pos_tr = arrays[f"{uid}_pos_train"]
        pos_ev = arrays[f"{uid}_pos_eval"]
        top_t = top_t_pairs_by_uid[uid]
        t_fin = arrays[f"{uid}_T_final"]

        n_pt, n_pe, n_tt = pos_tr.shape[0], pos_ev.shape[0], top_t.shape[0]
        off = offsets[l]
        h_pt = h_captured[l][off : off + n_pt]
        h_pe = h_captured[l][off + n_pt : off + n_pt + n_pe]
        h_tt = h_captured[l][off + n_pt + n_pe : off + n_pt + n_pe + n_tt]
        offsets[l] = off + n_pt + n_pe + n_tt

        X_tr = np.concatenate([h_pt, h_neg_tr[l]], axis=0)
        y_tr = np.concatenate([np.ones(n_pt, dtype=np.int64), np.zeros(neg_tr.shape[0], dtype=np.int64)])
        X_ev = np.concatenate([h_pe, h_neg_ev[l]], axis=0)
        y_ev = np.concatenate([np.ones(n_pe, dtype=np.int64), np.zeros(neg_ev.shape[0], dtype=np.int64)])

        probe_res = fit_eval_ridge_probe_auroc(X_tr, y_tr, X_ev, y_ev)
        auroc_probe = float(probe_res["auroc"])

        # AUROC_neuron(a_j(t) -> T_final) on identical D_eval pairs
        scores_mat = acts_t[l][:, :, local_i]
        s_pos = scores_mat[pos_ev[:, 0], pos_ev[:, 1]]
        s_neg = scores_mat[neg_ev[:, 0], neg_ev[:, 1]]
        auroc_neuron = compute_auroc_fp64(y_ev, np.concatenate([s_pos, s_neg], axis=0))

        # Clock 4: Jaccard(top-32(t), top-32(final))
        set_t = {(int(d), int(p)) for d, p in top_t.tolist()}
        set_f = {(int(d), int(p)) for d, p in t_fin.tolist()}
        jacc = float(len(set_t & set_f) / max(len(set_t | set_f), 1))

        # Weight drift angle Delta_psi & h_perp spherical-cap aperture theta_cap(t)
        w_t = adapter.extract_neuron_weights_fp32(l, n_idx, fold_pre_ln=True)
        if adapter.arch == "gelu_bias":
            delta_psi = compute_weight_drift_angle_fp64(w_t.w_in, arrays[f"{uid}_w_in_final"])
            w_basis = w_t.w_in
        else:
            vec_t = np.concatenate([w_t.w_g, w_t.w_u], axis=0)
            vec_f = np.concatenate([arrays[f"{uid}_w_gate_final"], arrays[f"{uid}_w_in_final"]], axis=0)
            delta_psi = compute_weight_drift_angle_fp64(vec_t, vec_f)
            w_basis = np.stack([w_t.w_g, w_t.w_u], axis=0)

        cap_t = compute_hperp_cap_aperture_fp64(h_tt, w_basis)

        per_neuron_out.append({
            "uid": uid,
            "layer": l,
            "neuron": n_idx,
            "auroc_probe": auroc_probe,
            "auroc_neuron": float(auroc_neuron),
            "delta_ctx": float(auroc_probe - auroc_neuron),
            "e_tok_auroc": float(rec["e_tok_auroc"]),
            "jaccard_to_final": jacc,
            "delta_psi_rad": float(delta_psi),
            "theta_cap_rad": float(cap_t["theta_cap_rad"]),
            "theta_cap_final_rad": float(rec["theta_cap_final"]),
            "mean_cos_hperp": float(cap_t["mean_cos_hperp"]),
        })

    # --- Clock 2: F1(t) vs F1_init(t) & SwiGLU Bilinear Alignment B_j(t) ---
    # Capture h_in on heldout_ids across the 4 layers
    h_held_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    for start in range(0, heldout_ids.shape[0], batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        for l in layers:
            h_held_by_layer[l].append(io[l]["h_in"][:, 1:, :].reshape(-1, adapter.d_model))

    f1_by_layer: Dict[str, Any] = {}
    swiglu_b_by_layer: Dict[str, Any] = {}
    for l_idx, l in enumerate(layers):
        h_cat = torch.cat(h_held_by_layer[l], dim=0)
        w_layer = adapter._extract_layer_weights_fp32_torch(l, fold_pre_ln=True)
        f1_by_layer[str(l)] = compute_f1_trained_vs_init_fp32(
            h_in=h_cat,
            arch=adapter.arch,
            weights_trained=w_layer,
            gelu_approx=adapter.gelu_approx,
            bin_specs=P1_F1_BINS,
            n_dirs=n_dirs_f1,
            n_init_seeds=n_init_seeds,
            seed=seed + 300 + l_idx * 17,
        )
        if adapter.arch == "swiglu":
            swiglu_b_by_layer[str(l)] = compute_swiglu_bilinear_alignment_fp64(
                w_layer["W_g"].cpu().numpy(),
                w_layer["W_u"].cpu().numpy(),
                rare_indices=neurons_by_layer[l],
            )
        del h_cat, w_layer
    del h_held_by_layer

    f1_agg: Dict[str, Dict[str, float]] = {}
    for b_name, _, _ in P1_F1_BINS:
        f1_agg[b_name] = {
            "F1_trained": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_trained"] for l in layers])),
            "F1_init": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_init"] for l in layers])),
            "F1_learned_ratio": float(np.mean([f1_by_layer[str(l)]["bins"][b_name]["F1_learned_ratio"] for l in layers])),
        }

    swiglu_b_agg: Optional[Dict[str, float]] = None
    if adapter.arch == "swiglu" and swiglu_b_by_layer:
        swiglu_b_agg = {
            "rare_mean_abs_cos": float(np.mean([v["rare_mean_abs_cos"] for v in swiglu_b_by_layer.values()])),
            "bulk_mean_abs_cos": float(np.mean([v["bulk_mean_abs_cos"] for v in swiglu_b_by_layer.values()])),
            "rare_mean_signed_cos": float(np.mean([v["rare_mean_signed_cos"] for v in swiglu_b_by_layer.values()])),
            "bulk_mean_signed_cos": float(np.mean([v["bulk_mean_signed_cos"] for v in swiglu_b_by_layer.values()])),
        }

    # --- Clock 3: q = 92.2% Zero-Ablation AND Mean-Ablation ---
    clock3 = eval_clock3_zero_and_mean_ablation(
        adapter=adapter,
        heldout_ids=heldout_ids,
        layers=layers,
        q=0.922,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )

    mean_probe = float(np.mean([x["auroc_probe"] for x in per_neuron_out]))
    mean_neuron = float(np.mean([x["auroc_neuron"] for x in per_neuron_out]))
    mean_delta_ctx = float(mean_probe - mean_neuron)
    mean_jacc = float(np.mean([x["jaccard_to_final"] for x in per_neuron_out]))
    mean_psi = float(np.mean([x["delta_psi_rad"] for x in per_neuron_out]))
    mean_cap = float(np.mean([x["theta_cap_rad"] for x in per_neuron_out]))

    shard = {
        "family": family,
        "model_id": model_id,
        "ckpt": ckpt,
        "arch": adapter.arch,
        "elapsed_sec": float(time.time() - t0),
        "clock1_ctx": {
            "auroc_probe_mean": mean_probe,
            "auroc_neuron_mean": mean_neuron,
            "delta_ctx_mean": mean_delta_ctx,
            "e_tok_auroc_mean": float(meta["mean_e_tok_auroc"]),
            "l_mn_ratio": float((mean_probe - 0.5) / max(mean_neuron - 0.5, 1e-4)),
            "induction": induction,
        },
        "clock2_f1": {
            "aggregate": f1_agg,
            "by_layer": f1_by_layer,
            "swiglu_bilinear_alignment": swiglu_b_agg,
            "swiglu_bilinear_by_layer": swiglu_b_by_layer if swiglu_b_by_layer else None,
        },
        "clock3_ablation_922": clock3,
        "clock4_commit": {
            "jaccard_mean": mean_jacc,
            "delta_psi_mean_rad": mean_psi,
            "theta_cap_mean_rad": mean_cap,
            "dead_neuron_frac": dead_frac_mean,
            "val_loss": float(clock3["val_loss"]),
        },
        "per_neuron": per_neuron_out,
    }

    del model, adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if evict_cache:
        cleanup_hf_model_cache(model_id)

    return shard


def summarize_inception_shards(
    family: str,
    model_id: str,
    checkpoints: Sequence[str],
    shards: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-checkpoint shards, fit Law 3 regression, and compute 4-clock ignition steps."""
    final_ckpt = checkpoints[-1]
    e_tok = float(shards[0]["clock1_ctx"]["e_tok_auroc_mean"]) if shards else 0.5

    # Collect Law 3 pairs across all t < t_final
    jacc_all: List[float] = []
    psi_all: List[float] = []
    cap_all: List[float] = []
    cap_fin_all: List[float] = []
    for sh in shards:
        if sh["ckpt"] == final_ckpt:
            continue
        for pn in sh["per_neuron"]:
            jacc_all.append(float(pn["jaccard_to_final"]))
            psi_all.append(float(pn["delta_psi_rad"]))
            cap_all.append(float(pn["theta_cap_rad"]))
            cap_fin_all.append(float(pn["theta_cap_final_rad"]))

    law3_reg = fit_law3_cone_turnover_regression(
        jaccards=jacc_all,
        delta_psis=psi_all,
        theta_caps=cap_all,
        theta_caps_final=cap_fin_all,
    ) if len(jacc_all) >= 3 else {"all_floored": {"n_obs": len(jacc_all)}, "positive_jaccard_only": {"n_obs": 0}}

    # Compute 4-clock ignition milestones
    t_ignite_ctx: Optional[str] = None
    t_ignite_f1: Optional[str] = None
    t_ignite_clean_mean: Optional[str] = None
    t_ignite_clean_zero: Optional[str] = None
    t_commit_25: Optional[str] = None

    timeline: List[Dict[str, Any]] = []
    for sh in shards:
        ck = sh["ckpt"]
        c1 = sh["clock1_ctx"]
        c2 = sh["clock2_f1"]["aggregate"]
        c3 = sh["clock3_ablation_922"]
        c4 = sh["clock4_commit"]

        probe = float(c1["auroc_probe_mean"])
        f1_rat = float(c2["top_1pct"]["F1_learned_ratio"])
        rn_mean = float(c3["mean_ablation"]["rot_over_nat_kl"])
        rn_zero = float(c3["zero_ablation"]["rot_over_nat_kl"])
        jacc = float(c4["jaccard_mean"])

        if t_ignite_ctx is None and (probe >= max(0.88, e_tok + 0.03)):
            t_ignite_ctx = ck
        if t_ignite_f1 is None and f1_rat >= 1.25:
            t_ignite_f1 = ck
        if t_ignite_clean_mean is None and rn_mean >= 1.50:
            t_ignite_clean_mean = ck
        if t_ignite_clean_zero is None and rn_zero >= 1.50:
            t_ignite_clean_zero = ck
        if t_commit_25 is None and jacc >= 0.25:
            t_commit_25 = ck

        timeline.append({
            "ckpt": ck,
            "val_loss": float(c4["val_loss"]),
            "auroc_probe": probe,
            "auroc_neuron": float(c1["auroc_neuron_mean"]),
            "delta_ctx": float(c1["delta_ctx_mean"]),
            "induction_max_head": float(c1["induction"]["max_head_score"]),
            "F1_top1_trained": float(c2["top_1pct"]["F1_trained"]),
            "F1_top1_init": float(c2["top_1pct"]["F1_init"]),
            "F1_top1_learned_ratio": f1_rat,
            "F1_bot922_learned_ratio": float(c2["bot_92.2pct"]["F1_learned_ratio"]),
            "rot_nat_kl_zero": rn_zero,
            "rot_nat_kl_mean": rn_mean,
            "rho_mean": float(c3["rho_mean"]),
            "jaccard_to_final": jacc,
            "delta_psi_rad": float(c4["delta_psi_mean_rad"]),
            "theta_cap_rad": float(c4["theta_cap_mean_rad"]),
            "dead_neuron_frac": float(c4["dead_neuron_frac"]),
            "swiglu_B_rare": (
                sh["clock2_f1"]["swiglu_bilinear_alignment"]["rare_mean_abs_cos"]
                if sh["clock2_f1"]["swiglu_bilinear_alignment"] is not None
                else None
            ),
            "swiglu_B_bulk": (
                sh["clock2_f1"]["swiglu_bilinear_alignment"]["bulk_mean_abs_cos"]
                if sh["clock2_f1"]["swiglu_bilinear_alignment"] is not None
                else None
            ),
        })

    return {
        "family": family,
        "model_id": model_id,
        "checkpoints": list(checkpoints),
        "e_tok_auroc_mean": e_tok,
        "ignition_milestones": {
            "t_ignite_ctx": t_ignite_ctx,
            "t_ignite_f1": t_ignite_f1,
            "t_ignite_clean": t_ignite_clean_mean,
            "t_ignite_clean_zero": t_ignite_clean_zero,
            "t_commit_25": t_commit_25,
        },
        "law3_cone_turnover_regression": law3_reg,
        "timeline": timeline,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Inception Microscope + GELU Mean-Ablation Flip")
    parser.add_argument(
        "--family",
        type=str,
        required=True,
        choices=list(P1_FAMILY_SPECS.keys()),
        help="Model family to evaluate",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v5/p1",
        help="Output directory for shards and summary JSON",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=0, help="Override family default batch size")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test mode")
    args = parser.parse_args()

    spec = P1_FAMILY_SPECS[args.family]
    model_id: str = spec["model_id"]
    checkpoints: List[str] = list(spec["checkpoints"])
    layers: List[int] = list(spec["layers"])
    batch_size = int(args.batch_size) if args.batch_size > 0 else int(spec["batch_size"])
    evict_cache = bool(spec["evict_cache"])

    if args.smoke:
        checkpoints = [checkpoints[0], checkpoints[1], checkpoints[-1]]
        n_docs, n_heldout, seq_len = 64, 16, 192
        n_neurons_per_layer = 2
        k_top, n_neg = 16, 32
        n_dirs_f1, n_init_seeds, n_ind_seqs = 32, 1, 8
    else:
        n_docs, n_heldout, seq_len = 512, 64, 192
        n_neurons_per_layer = 6
        k_top, n_neg = 32, 128
        n_dirs_f1, n_init_seeds, n_ind_seqs = 64, 3, 16

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Phase 1 Inception Microscope | family={args.family} | device={device} | smoke={args.smoke}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    corpus_path = out_dir / f"corpus_{args.family}_{n_docs}_{n_heldout}_{seq_len}.npz"
    corpus = load_or_build_p1_corpus(corpus_path, tokenizer, n_docs, n_heldout, seq_len, seed=args.seed)

    anchor = build_or_load_final_anchor(
        family=args.family,
        model_id=model_id,
        final_ckpt=checkpoints[-1],
        layers=layers,
        corpus=corpus,
        out_dir=out_dir,
        n_neurons_per_layer=n_neurons_per_layer,
        k_top=k_top,
        n_neg=n_neg,
        batch_size=batch_size,
        seed=args.seed,
        device=device,
        evict_cache=evict_cache,
    )

    shards: List[Dict[str, Any]] = []
    for ckpt in checkpoints:
        shard_path = out_dir / f"{args.family}_{ckpt}.json"
        if shard_path.is_file():
            _log(f"Skipping completed shard: {shard_path}")
            with open(shard_path, "r", encoding="utf-8") as f:
                shards.append(json.load(f))
            continue

        shard = eval_single_checkpoint(
            family=args.family,
            model_id=model_id,
            ckpt=ckpt,
            anchor=anchor,
            corpus=corpus,
            batch_size=batch_size,
            n_dirs_f1=n_dirs_f1,
            n_init_seeds=n_init_seeds,
            n_ind_seqs=n_ind_seqs,
            seed=args.seed,
            device=device,
            evict_cache=evict_cache,
        )
        atomic_write_json(shard_path, shard)
        shards.append(shard)
        _log(
            f"Saved {shard_path.name} | val_loss={shard['clock4_commit']['val_loss']:.3f} | "
            f"probe={shard['clock1_ctx']['auroc_probe_mean']:.3f} | "
            f"F1_rat={shard['clock2_f1']['aggregate']['top_1pct']['F1_learned_ratio']:.2f} | "
            f"rot/nat(zero)={shard['clock3_ablation_922']['zero_ablation']['rot_over_nat_kl']:.2f}x | "
            f"rot/nat(mean)={shard['clock3_ablation_922']['mean_ablation']['rot_over_nat_kl']:.2f}x"
        )

    summary = summarize_inception_shards(args.family, model_id, checkpoints, shards)
    summary_path = out_dir / f"{args.family}_inception_summary.json"
    atomic_write_json(summary_path, summary)
    _log(f"Wrote aggregated summary: {summary_path}")


if __name__ == "__main__":
    main()
