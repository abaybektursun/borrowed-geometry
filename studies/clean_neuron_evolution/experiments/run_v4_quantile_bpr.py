"""V4 P3 Quantile BPR_kl, F1_init Decomposition, and 92.2% Weak-Activation Ablation.

Lean, fp32-exact experiment script across Pythia-160M, Pythia-6.9B, and OLMo-3-7B:
  - Measurement A: Quantile 3-Factor BPR_kl Law (F1, F2, F3 immediate t* & horizon h9 [t*, t*+8])
    across 5 |a| quantile bins:
      top_1pct    [99.0%, 100.0%]
      top_7.8pct  [92.2%, 100.0%]  (Goodfire Nov 10 retained regime)
      upper_bulk  [50.0%,  92.2%]
      lower_bulk  [ 0.0%,  50.0%]
      bot_92.2pct [ 0.0%,  92.2%]  (Goodfire Nov 10 ablated weak-activation regime)
  - Measurement B: F1_trained / F1_init decomposition on identical captured h_in batches
    (exact Frobenius-norm matched Gaussian W_in / W_gate / W_up, preserving GELU / SwiGLU).
  - Measurement C: Layer-wide weakest-q% activation ablation (q in {50%, 75%, 92.2%, 95%, 99%})
    in native neuron basis vs Haar-random orthogonal basis R, per layer and all 4 layers simultaneously.
  - Raw Peak Token Inspection: top-8 raw activating snippets (+-8 tokens context) for top-10 highest-F1 neurons.

Outputs:
  <out_dir>/v4_quantile_bpr_{family}.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.stats import (
    atomic_write_json,
    hierarchical_bootstrap_ci,
)


# ---------------------------------------------------------------------------
# Family specifications & quantile bin definitions
# ---------------------------------------------------------------------------

V4_FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "pythia160m": {
        "model_id": "EleutherAI/pythia-160m",
        "revision": "step143000",
        "layers": [2, 5, 8, 10],
        "batch_size": 32,
    },
    "pythia6.9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "revision": "step143000",
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
    },
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "revision": "stage1-step1413814",
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
    },
}

QUANTILE_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("top_1pct", 0.990, 1.000),
    ("top_7.8pct", 0.922, 1.000),
    ("upper_bulk", 0.500, 0.922),
    ("lower_bulk", 0.000, 0.500),
    ("bot_92.2pct", 0.000, 0.922),
)

F1_INIT_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("top_1pct", 0.990, 1.000),
    ("top_7.8pct", 0.922, 1.000),
    ("bot_92.2pct", 0.000, 0.922),
)

ABLATION_Q_LEVELS: Tuple[float, ...] = (0.50, 0.75, 0.922, 0.95, 0.99)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure fp32 math & statistical helpers (unit-tested on CPU)
# ---------------------------------------------------------------------------

def kl_div_from_logits_fp32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact KL(P || Q) in fp32 over the last (vocab) dimension."""
    log_p = F.log_softmax(logits_p.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_q.to(torch.float32), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


def sample_quantile_bin_positions(
    abs_act_2d: np.ndarray,
    bin_specs: Sequence[Tuple[str, float, float]],
    n_samples: int,
    rng: np.random.Generator,
    pos_offset: int = 1,
) -> Dict[str, np.ndarray]:
    """Sample (doc_idx, tok_pos) pairs from each |a| rank-quantile bin.

    Uses rank ordering with deterministic random tie-breaking so bins remain
    exact even when many activations are identically zero (e.g. GELU/ReLU lower_bulk).

    Args:
        abs_act_2d: 2D non-negative array of shape [n_docs, n_pos] (typically |a[:, 1:]|).
        bin_specs: Sequence of (bin_name, q_lo, q_hi) with 0.0 <= q_lo < q_hi <= 1.0.
        n_samples: Number of (doc_idx, tok_pos) pairs to sample per bin.
        rng: Deterministic numpy Generator.
        pos_offset: Offset added to column index to recover original sequence position
            (default 1 because position 0 is excluded).

    Returns:
        Dict mapping bin_name -> int64 array of shape [K, 2] with columns (doc_idx, tok_pos).
    """
    arr = np.asarray(abs_act_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"abs_act_2d must be 2D, got shape {arr.shape}")
    n_docs, n_pos = arr.shape
    total = n_docs * n_pos
    if total == 0:
        raise ValueError("abs_act_2d must be non-empty")

    flat = arr.reshape(-1)
    # Deterministic random tie-breaker: lexsort sorts by last key first
    tie_noise = rng.random(total)
    order = np.lexsort((tie_noise, flat))

    out: Dict[str, np.ndarray] = {}
    for name, q_lo, q_hi in bin_specs:
        if not (0.0 <= q_lo < q_hi <= 1.0):
            raise ValueError(f"Invalid quantile bounds for {name!r}: [{q_lo}, {q_hi}]")
        lo_idx = int(math.floor(q_lo * total))
        hi_idx = int(math.ceil(q_hi * total))
        lo_idx = max(0, min(lo_idx, total - 1))
        hi_idx = max(lo_idx + 1, min(hi_idx, total))
        pool = order[lo_idx:hi_idx]

        k = min(int(n_samples), pool.size)
        # Prefer distinct documents when possible
        pool_docs = pool // n_pos
        perm = rng.permutation(pool.size)
        chosen: List[int] = []
        used_docs: set[int] = set()
        for idx_in_pool in perm.tolist():
            d = int(pool_docs[idx_in_pool])
            if d not in used_docs:
                used_docs.add(d)
                chosen.append(int(pool[idx_in_pool]))
                if len(chosen) >= k:
                    break
        if len(chosen) < k:
            chosen_set = set(chosen)
            for idx_in_pool in perm.tolist():
                val = int(pool[idx_in_pool])
                if val not in chosen_set:
                    chosen.append(val)
                    chosen_set.add(val)
                    if len(chosen) >= k:
                        break

        chosen_arr = np.asarray(chosen, dtype=np.int64)
        docs = chosen_arr // n_pos
        pos = (chosen_arr % n_pos) + int(pos_offset)
        out[name] = np.stack([docs, pos], axis=1)
    return out


def ratio_hierarchical_bootstrap_ci(
    num_vals: Sequence[float],
    num_nids: Sequence[Any],
    num_dids: Sequence[Any],
    den_vals: Sequence[float],
    den_nids: Sequence[Any],
    den_dids: Sequence[Any],
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Two-way hierarchical cluster bootstrap 95% CI for E[num] / E[den].

    Independently resamples numerator neurons, denominator directions, and shared
    documents (when doc_ids overlap, the same document weights apply to both
    numerator and denominator to capture paired corpus correlation).
    """
    nv = np.asarray(num_vals, dtype=np.float64)
    dv = np.asarray(den_vals, dtype=np.float64)
    if nv.size == 0 or dv.size == 0:
        raise ValueError("num_vals and den_vals must be non-empty")

    _, n_inv = np.unique(np.asarray(num_nids), return_inverse=True)
    _, r_inv = np.unique(np.asarray(den_nids), return_inverse=True)

    all_docs = np.concatenate([np.asarray(num_dids), np.asarray(den_dids)])
    _, all_d_inv = np.unique(all_docs, return_inverse=True)
    nd_inv = all_d_inv[: nv.size]
    dd_inv = all_d_inv[nv.size :]

    u_n = int(n_inv.max()) + 1
    u_r = int(r_inv.max()) + 1
    u_d = int(all_d_inv.max()) + 1

    rng = np.random.default_rng(int(seed))
    p_n = np.full(u_n, 1.0 / u_n, dtype=np.float64)
    p_r = np.full(u_r, 1.0 / u_r, dtype=np.float64)
    p_d = np.full(u_d, 1.0 / u_d, dtype=np.float64)

    ratios = np.empty(n_boot, dtype=np.float64)
    filled = 0
    batch = min(n_boot, 256)
    max_attempts = n_boot * 10
    attempts = 0

    while filled < n_boot and attempts < max_attempts:
        need = min(batch, n_boot - filled)
        wn = rng.multinomial(u_n, p_n, size=need)
        wr = rng.multinomial(u_r, p_r, size=need)
        wd = rng.multinomial(u_d, p_d, size=need)

        w_num = wn[:, n_inv] * wd[:, nd_inv]
        w_den = wr[:, r_inv] * wd[:, dd_inv]
        sum_wn = w_num.sum(axis=1)
        sum_wd = w_den.sum(axis=1)

        valid = (sum_wn > 0) & (sum_wd > 0)
        if np.any(valid):
            m_num = (w_num[valid] @ nv) / sum_wn[valid]
            m_den = (w_den[valid] @ dv) / sum_wd[valid]
            ok = m_den > 1e-12
            if np.any(ok):
                r_batch = m_num[ok] / m_den[ok]
                take = min(r_batch.size, n_boot - filled)
                ratios[filled : filled + take] = r_batch[:take]
                filled += take
        attempts += need

    if filled < n_boot:
        raise RuntimeError(f"Ratio bootstrap collected only {filled}/{n_boot} valid replicates")

    return (
        float(np.quantile(ratios, alpha / 2.0)),
        float(np.quantile(ratios, 1.0 - alpha / 2.0)),
    )


def quantile_mean_sq_energy_fp32(
    act_2d: np.ndarray,
    bin_specs: Sequence[Tuple[str, float, float]],
) -> Dict[str, float]:
    """Compute mean(a^2) in each |a| quantile bin across [N_tok, K_dirs] in fp64."""
    arr = np.asarray(act_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"act_2d must be 2D [N_tok, K], got {arr.shape}")
    n_tok, k_dirs = arr.shape
    if n_tok == 0 or k_dirs == 0:
        raise ValueError("act_2d must be non-empty")

    # Sort each column by |a|
    abs_sorted = np.sort(np.abs(arr), axis=0)  # [N_tok, K]
    sq_sorted = abs_sorted * abs_sorted

    out: Dict[str, float] = {}
    for name, q_lo, q_hi in bin_specs:
        lo = max(0, min(int(math.floor(q_lo * n_tok)), n_tok - 1))
        hi = max(lo + 1, min(int(math.ceil(q_hi * n_tok)), n_tok))
        out[name] = float(np.mean(sq_sorted[lo:hi, :]))
    return out


def compute_f1_trained_vs_init_fp32(
    h_in: torch.Tensor,
    arch: Literal["gelu_bias", "swiglu"],
    weights_trained: Dict[str, torch.Tensor],
    gelu_approx: Literal["none", "tanh"] = "none",
    bin_specs: Sequence[Tuple[str, float, float]] = F1_INIT_BINS,
    n_dirs: int = 64,
    n_init_seeds: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute F1_trained, F1_init, and F1_learned_ratio = F1_trained / F1_init on identical h_in.

    Replaces W_in (for GELU) or W_g and W_u (for SwiGLU) with fresh i.i.d. Gaussian matrices
    rescaled to match the EXACT Frobenius norm of the trained weights, with zero bias for init
    (plus a secondary matched-bias-norm variant for GELU). Preserves the exact nonlinearity.
    """
    h = h_in.detach().to(torch.float32)
    if h.ndim != 2:
        raise ValueError(f"h_in must be 2D [N_tok, d_model], got {tuple(h.shape)}")
    device = h.device
    rng_np = np.random.default_rng(int(seed))

    if arch == "gelu_bias":
        W_in = weights_trained["W_in"].detach().to(device=device, dtype=torch.float32)
        b_in = weights_trained["b_in"].detach().to(device=device, dtype=torch.float32)
        d_mlp, d_model = W_in.shape
        a_trained = F.gelu(torch.matmul(h, W_in.t()) + b_in.unsqueeze(0), approximate=gelu_approx)
        frob_w_in = float(torch.linalg.norm(W_in, ord="fro").item())
        norm_b_in = float(torch.linalg.norm(b_in, ord=2).item())
    elif arch == "swiglu":
        W_g = weights_trained["W_g"].detach().to(device=device, dtype=torch.float32)
        W_u = weights_trained["W_u"].detach().to(device=device, dtype=torch.float32)
        d_mlp, d_model = W_g.shape
        a_trained = F.silu(torch.matmul(h, W_g.t())) * torch.matmul(h, W_u.t())
        frob_w_g = float(torch.linalg.norm(W_g, ord="fro").item())
        frob_w_u = float(torch.linalg.norm(W_u, ord="fro").item())
    else:
        raise ValueError(f"Unsupported arch: {arch!r}")

    k = min(int(n_dirs), d_mlp)
    nat_idx = np.sort(rng_np.choice(d_mlp, size=k, replace=False))
    R_np = make_random_rotation_basis(d_mlp, seed=int(seed) + 101, n_rows=k)
    R_t = torch.as_tensor(R_np, dtype=torch.float32, device=device)

    def _eval_f1_bins(a_mat: torch.Tensor) -> Dict[str, Dict[str, float]]:
        a_nat = a_mat[:, nat_idx].cpu().numpy()
        a_rot = torch.matmul(a_mat, R_t.t()).cpu().numpy()
        e_nat = quantile_mean_sq_energy_fp32(a_nat, bin_specs)
        e_rot = quantile_mean_sq_energy_fp32(a_rot, bin_specs)
        res: Dict[str, Dict[str, float]] = {}
        for name, _, _ in bin_specs:
            res[name] = {
                "e_nat": e_nat[name],
                "e_rot": e_rot[name],
                "f1": float(e_nat[name] / max(e_rot[name], 1e-12)),
            }
        return res

    trained_stats = _eval_f1_bins(a_trained)
    del a_trained

    init_f1_accum: Dict[str, List[float]] = {name: [] for name, _, _ in bin_specs}
    init_e_nat_accum: Dict[str, List[float]] = {name: [] for name, _, _ in bin_specs}
    init_e_rot_accum: Dict[str, List[float]] = {name: [] for name, _, _ in bin_specs}
    init_matched_bias_f1_accum: Dict[str, List[float]] = {name: [] for name, _, _ in bin_specs}
    frob_check_errors: List[float] = []

    for s_idx in range(max(1, int(n_init_seeds))):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 1000 + s_idx * 37)

        if arch == "gelu_bias":
            W_raw = torch.randn((d_mlp, d_model), generator=gen, dtype=torch.float32).to(device)
            raw_norm = float(torch.linalg.norm(W_raw, ord="fro").item())
            W_init = W_raw * (frob_w_in / max(raw_norm, 1e-12))
            frob_err = abs(float(torch.linalg.norm(W_init, ord="fro").item()) - frob_w_in) / max(frob_w_in, 1e-12)
            frob_check_errors.append(frob_err)

            a_init = F.gelu(torch.matmul(h, W_init.t()), approximate=gelu_approx)
            st = _eval_f1_bins(a_init)
            for name, _, _ in bin_specs:
                init_f1_accum[name].append(st[name]["f1"])
                init_e_nat_accum[name].append(st[name]["e_nat"])
                init_e_rot_accum[name].append(st[name]["e_rot"])
            del a_init

            # Secondary control: matched-bias-norm Gaussian bias
            if norm_b_in > 0.0:
                b_raw = torch.randn((d_mlp,), generator=gen, dtype=torch.float32).to(device)
                b_init = b_raw * (norm_b_in / max(float(torch.linalg.norm(b_raw, ord=2).item()), 1e-12))
                a_init_b = F.gelu(torch.matmul(h, W_init.t()) + b_init.unsqueeze(0), approximate=gelu_approx)
                st_b = _eval_f1_bins(a_init_b)
                for name, _, _ in bin_specs:
                    init_matched_bias_f1_accum[name].append(st_b[name]["f1"])
                del a_init_b
            del W_raw, W_init
        else:
            Wg_raw = torch.randn((d_mlp, d_model), generator=gen, dtype=torch.float32).to(device)
            Wu_raw = torch.randn((d_mlp, d_model), generator=gen, dtype=torch.float32).to(device)
            Wg_init = Wg_raw * (frob_w_g / max(float(torch.linalg.norm(Wg_raw, ord="fro").item()), 1e-12))
            Wu_init = Wu_raw * (frob_w_u / max(float(torch.linalg.norm(Wu_raw, ord="fro").item()), 1e-12))
            err_g = abs(float(torch.linalg.norm(Wg_init, ord="fro").item()) - frob_w_g) / max(frob_w_g, 1e-12)
            err_u = abs(float(torch.linalg.norm(Wu_init, ord="fro").item()) - frob_w_u) / max(frob_w_u, 1e-12)
            frob_check_errors.append(max(err_g, err_u))

            a_init = F.silu(torch.matmul(h, Wg_init.t())) * torch.matmul(h, Wu_init.t())
            st = _eval_f1_bins(a_init)
            for name, _, _ in bin_specs:
                init_f1_accum[name].append(st[name]["f1"])
                init_e_nat_accum[name].append(st[name]["e_nat"])
                init_e_rot_accum[name].append(st[name]["e_rot"])
            del a_init, Wg_raw, Wu_raw, Wg_init, Wu_init

    bins_out: Dict[str, Any] = {}
    for name, _, _ in bin_specs:
        f1_tr = trained_stats[name]["f1"]
        f1_in = float(np.mean(init_f1_accum[name]))
        entry: Dict[str, Any] = {
            "F1_trained": f1_tr,
            "F1_init": f1_in,
            "F1_init_std": float(np.std(init_f1_accum[name])),
            "F1_learned_ratio": float(f1_tr / max(f1_in, 1e-12)),
            "e_nat_trained": trained_stats[name]["e_nat"],
            "e_rot_trained": trained_stats[name]["e_rot"],
            "e_nat_init": float(np.mean(init_e_nat_accum[name])),
            "e_rot_init": float(np.mean(init_e_rot_accum[name])),
        }
        if init_matched_bias_f1_accum[name]:
            f1_in_mb = float(np.mean(init_matched_bias_f1_accum[name]))
            entry["F1_init_matched_bias"] = f1_in_mb
            entry["F1_learned_ratio_matched_bias"] = float(f1_tr / max(f1_in_mb, 1e-12))
        bins_out[name] = entry

    return {
        "arch": arch,
        "n_tokens": int(h.shape[0]),
        "n_dirs": int(k),
        "n_init_seeds": int(n_init_seeds),
        "max_frobenius_rel_err": float(max(frob_check_errors)) if frob_check_errors else 0.0,
        "bins": bins_out,
    }


def make_full_orthogonal_matrix_fp32(
    d_mlp: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate a Haar-uniform full d_mlp x d_mlp orthogonal matrix in fp32 via QR + Mezzadri sign fix."""
    if d_mlp <= 0:
        raise ValueError(f"d_mlp must be positive, got {d_mlp}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g = torch.randn((d_mlp, d_mlp), generator=gen, dtype=torch.float32).to(device)
    q, r = torch.linalg.qr(g, mode="complete")
    diag = torch.diagonal(r)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs.unsqueeze(0)
    del g, r, diag, signs
    return q.contiguous()


def mask_weakest_native_fp32(
    a: torch.Tensor,
    threshold: float,
) -> Tuple[torch.Tensor, float]:
    """Zero out activations with |a| < threshold in the native neuron basis (strictly fp32)."""
    a32 = a.to(torch.float32)
    keep = a32.abs() >= float(threshold)
    masked = a32 * keep.to(torch.float32)
    frac_zeroed = float(1.0 - keep.to(torch.float32).mean().item())
    return masked, frac_zeroed


def mask_weakest_rotated_fp32(
    a: torch.Tensor,
    R: torch.Tensor,
    threshold: float,
) -> Tuple[torch.Tensor, float]:
    """Rotate a_rot = a @ R.T, zero |a_rot| < threshold, and rotate back a_rot_masked @ R (fp32)."""
    a32 = a.to(torch.float32)
    a_rot = torch.matmul(a32, R.t())
    keep = a_rot.abs() >= float(threshold)
    a_rot_masked = a_rot * keep.to(torch.float32)
    a_back = torch.matmul(a_rot_masked, R)
    frac_zeroed = float(1.0 - keep.to(torch.float32).mean().item())
    return a_back, frac_zeroed


# ---------------------------------------------------------------------------
# Corpus loader (deterministic Salesforce/wikitext wikitext-103-raw-v1)
# ---------------------------------------------------------------------------

def load_wikitext_corpus(
    tokenizer,
    n_docs: int,
    n_heldout: int,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically stream & tokenize n_docs main + n_heldout non-overlapping sequences."""
    from datasets import load_dataset

    total_needed = int(n_docs) + int(n_heldout)
    _log(
        f"Streaming {total_needed} docs ({n_docs} main + {n_heldout} held-out) x {seq_len} tokens "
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
        raise RuntimeError(
            f"Collected only {len(collected)}/{total_needed} wikitext docs of length >= {seq_len}"
        )

    all_ids = np.stack(collected, axis=0)
    return all_ids[:n_docs], all_ids[n_docs : n_docs + n_heldout]


# ---------------------------------------------------------------------------
# Model hooks for Measurements A & C
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _ablate_rotated_direction_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layer: int,
    rot_row: np.ndarray,
    token_positions: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Rank-1 directional ablation a -> a - (a . r) r strictly at marked tokens in fp32."""
    b_idx, s_idx = token_positions
    down_mod = adapter._down_proj_module(layer)
    r_vec = torch.as_tensor(rot_row, dtype=torch.float32, device=input_ids.device)
    r_vec = r_vec / (torch.linalg.norm(r_vec) + 1e-12)

    def _hook(_mod, args):
        a = args[0]
        a_mod = a.clone()
        a_sel = a_mod[b_idx, s_idx, :].to(torch.float32)
        proj = torch.matmul(a_sel, r_vec)
        a_new = a_sel - proj.unsqueeze(-1) * r_vec.unsqueeze(0)
        a_mod[b_idx, s_idx, :] = a_new.to(dtype=a_mod.dtype)
        return (a_mod,) + args[1:]

    handle = down_mod.register_forward_pre_hook(_hook)
    try:
        out = adapter.model(input_ids=input_ids)
    finally:
        handle.remove()
    logits = out.logits if hasattr(out, "logits") else out
    return logits.to(torch.float32)


@torch.inference_mode()
def _ablate_signed_matched_norm_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layer: int,
    out_dir: np.ndarray,
    token_positions: Tuple[torch.Tensor, torch.Tensor],
    signs: np.ndarray,
    eps: float,
) -> torch.Tensor:
    """Inject -sign_i * eps * (out_dir / ||out_dir||) into MLP residual output strictly at marked tokens.

    Guarantees exact L2 perturbation norm |eps| opposing each token's activation sign,
    with zero finite-step saturation and bit-exact preservation of all unmarked tokens.
    """
    b_idx, s_idx = token_positions
    u = torch.as_tensor(out_dir, dtype=torch.float32, device=input_ids.device)
    u_norm = float(torch.linalg.norm(u).item())
    if u_norm <= 1e-12:
        raise ValueError("out_dir must have non-zero L2 norm")
    u_hat = u / u_norm  # [d_model]
    s_t = torch.as_tensor(signs, dtype=torch.float32, device=input_ids.device)  # [N]
    deltas_fp32 = (-float(eps)) * s_t.unsqueeze(-1) * u_hat.unsqueeze(0)  # [N, d_model]

    target_mod = adapter._post_mlp_norm(layer)
    if target_mod is None:
        target_mod = adapter.layers[layer].mlp

    def _inject_hook(_mod, _inp, out):
        is_tuple = isinstance(out, tuple)
        y = out[0] if is_tuple else out
        y_mod = y.clone()
        y_sel = y_mod[b_idx, s_idx, :].to(torch.float32) + deltas_fp32
        y_mod[b_idx, s_idx, :] = y_sel.to(dtype=y_mod.dtype)
        if is_tuple:
            return (y_mod,) + out[1:]
        return y_mod

    handle = target_mod.register_forward_hook(_inject_hook)
    try:
        out = adapter.model(input_ids=input_ids)
    finally:
        handle.remove()
    logits = out.logits if hasattr(out, "logits") else out
    return logits.to(torch.float32)


@torch.inference_mode()
def run_layer_wide_ablation_eval(
    adapter: MLPAdapter,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    q_levels: Sequence[float],
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Core Measurement C: Layer-wide weakest-q% ablation in native vs Haar-rotated basis.

    Evaluates each selected layer individually AND all selected layers simultaneously
    across q_levels (e.g. 50%, 75%, 92.2%, 95%, 99%) on heldout_ids.
    """
    n_seq, seq_len = heldout_ids.shape
    d_mlp = adapter.d_mlp
    rng_sub = np.random.default_rng(int(seed) + 777)

    # 1. Baseline next-token NLL & per-layer activation quantiles (native and rotated)
    _log(f"Measurement C: Computing baseline NLL & orthogonal bases R for {len(layers)} layers...")
    R_by_layer: Dict[int, torch.Tensor] = {}
    for l_idx, lyr in enumerate(layers):
        R_by_layer[lyr] = make_full_orthogonal_matrix_fp32(
            d_mlp=d_mlp, seed=int(seed) + 5000 + l_idx * 97, device=device
        )

    # Subsample cap per layer for exact/near-exact quantile calculation (avoids torch.quantile 16M limit)
    max_q_samples = 4_000_000
    n_batches = int(math.ceil(n_seq / max(1, batch_size)))
    per_batch_cap = max(1, max_q_samples // max(1, n_batches))

    nat_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rot_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    baseline_nll_sum = 0.0
    total_pred_tokens = 0
    baseline_logits_cpu: List[torch.Tensor] = []

    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        captured_a: Dict[int, torch.Tensor] = {}
        handles = []
        for lyr in layers:
            def _make_cap(l_i: int):
                def _hook(_mod, args):
                    captured_a[l_i] = args[0].detach().to(torch.float32)
                return _hook
            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_cap(lyr)))
        try:
            out = adapter.model(input_ids=b_ids)
        finally:
            for h in handles:
                h.remove()

        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = b_ids[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        baseline_nll_sum += float(loss_sum.item())
        total_pred_tokens += int(shift_labels.numel())
        # Keep baseline log_softmax in fp16 on CPU only if small? Better: recompute or keep logits_clean
        # Wait: 64 * 191 * 50k * 2 bytes = 1.2 GB in fp16, or 2.4 GB in fp32 — wait, for OLMo-3 vocab=100k -> 4.8 GB!
        # Instead of storing all baseline logits, store per-batch clean log_probs only during the per-batch loop,
        # OR simply compute baseline logits per batch when evaluating each (target, q) — wait:
        # 5 targets x 5 q-levels x 2 bases = 50 passes; computing clean once per batch inside the target loop
        # adds only 1 pass per batch (or 0 if we iterate batches outer, targets inner!).
        # Let's store nothing here and iterate cleanly below!
        for lyr in layers:
            a_mat = captured_a[lyr]  # [B, T, d_mlp]
            a_nat_abs = a_mat.abs().reshape(-1)
            a_rot_abs = torch.matmul(a_mat, R_by_layer[lyr].t()).abs().reshape(-1)
            n_el = int(a_nat_abs.numel())
            if n_el <= per_batch_cap:
                nat_abs_samples[lyr].append(a_nat_abs.cpu().numpy())
                rot_abs_samples[lyr].append(a_rot_abs.cpu().numpy())
            else:
                idx = torch.as_tensor(
                    rng_sub.choice(n_el, size=per_batch_cap, replace=False),
                    dtype=torch.long,
                    device=device,
                )
                nat_abs_samples[lyr].append(a_nat_abs[idx].cpu().numpy())
                rot_abs_samples[lyr].append(a_rot_abs[idx].cpu().numpy())
        del b_ids, out, logits, shift_logits, shift_labels, captured_a

    baseline_nll = baseline_nll_sum / max(1, total_pred_tokens)
    _log(f"Measurement C: Baseline NLL = {baseline_nll:.6f} ({total_pred_tokens} predicted tokens)")

    # Compute quantile thresholds per layer
    thresh_native: Dict[int, Dict[float, float]] = {l: {} for l in layers}
    thresh_rot: Dict[int, Dict[float, float]] = {l: {} for l in layers}
    for lyr in layers:
        nat_all = np.concatenate(nat_abs_samples[lyr], axis=0)
        rot_all = np.concatenate(rot_abs_samples[lyr], axis=0)
        q_arr = np.asarray(list(q_levels), dtype=np.float64)
        nat_qs = np.quantile(nat_all, q_arr)
        rot_qs = np.quantile(rot_all, q_arr)
        for q_val, nq, rq in zip(q_levels, nat_qs.tolist(), rot_qs.tolist()):
            thresh_native[lyr][float(q_val)] = float(nq)
            thresh_rot[lyr][float(q_val)] = float(rq)
        del nat_all, rot_all
    del nat_abs_samples, rot_abs_samples

    # 2. Evaluate each single layer + all selected layers simultaneously
    targets: List[Tuple[str, List[int]]] = [(f"layer_{l}", [l]) for l in layers]
    if len(layers) > 1:
        targets.append((f"all_{len(layers)}_layers", list(layers)))

    # Accumulators: results[target_name][q_key]
    acc: Dict[str, Dict[str, Dict[str, float]]] = {}
    for t_name, _ in targets:
        acc[t_name] = {}
        for q_val in q_levels:
            q_key = f"q_{q_val:g}"
            acc[t_name][q_key] = {
                "nll_nat_sum": 0.0,
                "nll_rot_sum": 0.0,
                "kl_nat_sum": 0.0,
                "kl_rot_sum": 0.0,
                "frac_nat_sum": 0.0,
                "frac_rot_sum": 0.0,
                "n_batches": 0.0,
            }

    # Outer loop over batches so clean logits are computed ONCE per batch!
    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        shift_labels = b_ids[:, 1:].contiguous()

        out_clean = adapter.model(input_ids=b_ids)
        logits_clean = (out_clean.logits if hasattr(out_clean, "logits") else out_clean).to(torch.float32)
        shift_clean = logits_clean[:, :-1, :].contiguous()
        del out_clean, logits_clean

        for t_name, t_layers in targets:
            for q_val in q_levels:
                q_key = f"q_{q_val:g}"

                # (a) Native basis weakest-q% masking
                frac_list_nat: List[float] = []
                handles_nat = []
                for lyr in t_layers:
                    thr = thresh_native[lyr][float(q_val)]
                    def _make_nat_hook(t_val: float):
                        def _hook(_mod, args):
                            a = args[0]
                            a_masked, fz = mask_weakest_native_fp32(a, t_val)
                            frac_list_nat.append(fz)
                            return (a_masked.to(dtype=a.dtype),) + args[1:]
                        return _hook
                    handles_nat.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_nat_hook(thr)))
                try:
                    out_nat = adapter.model(input_ids=b_ids)
                finally:
                    for h in handles_nat:
                        h.remove()
                logits_nat = (out_nat.logits if hasattr(out_nat, "logits") else out_nat).to(torch.float32)
                shift_nat = logits_nat[:, :-1, :].contiguous()
                nll_nat = float(
                    F.cross_entropy(
                        shift_nat.view(-1, shift_nat.shape[-1]),
                        shift_labels.view(-1),
                        reduction="sum",
                    ).item()
                )
                kl_nat = float(kl_div_from_logits_fp32(shift_clean, shift_nat).sum().item())
                del out_nat, logits_nat, shift_nat

                # (b) Haar-rotated basis weakest-q% masking
                frac_list_rot: List[float] = []
                handles_rot = []
                for lyr in t_layers:
                    thr = thresh_rot[lyr][float(q_val)]
                    R_l = R_by_layer[lyr]
                    def _make_rot_hook(t_val: float, R_mat: torch.Tensor):
                        def _hook(_mod, args):
                            a = args[0]
                            a_masked, fz = mask_weakest_rotated_fp32(a, R_mat, t_val)
                            frac_list_rot.append(fz)
                            return (a_masked.to(dtype=a.dtype),) + args[1:]
                        return _hook
                    handles_rot.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_rot_hook(thr, R_l)))
                try:
                    out_rot = adapter.model(input_ids=b_ids)
                finally:
                    for h in handles_rot:
                        h.remove()
                logits_rot = (out_rot.logits if hasattr(out_rot, "logits") else out_rot).to(torch.float32)
                shift_rot = logits_rot[:, :-1, :].contiguous()
                nll_rot = float(
                    F.cross_entropy(
                        shift_rot.view(-1, shift_rot.shape[-1]),
                        shift_labels.view(-1),
                        reduction="sum",
                    ).item()
                )
                kl_rot = float(kl_div_from_logits_fp32(shift_clean, shift_rot).sum().item())
                del out_rot, logits_rot, shift_rot

                st = acc[t_name][q_key]
                st["nll_nat_sum"] += nll_nat
                st["nll_rot_sum"] += nll_rot
                st["kl_nat_sum"] += kl_nat
                st["kl_rot_sum"] += kl_rot
                st["frac_nat_sum"] += float(np.mean(frac_list_nat))
                st["frac_rot_sum"] += float(np.mean(frac_list_rot))
                st["n_batches"] += 1.0

        del b_ids, shift_labels, shift_clean

    # Clean up GPU orthogonal matrices
    R_by_layer.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary: Dict[str, Any] = {
        "n_sequences": int(n_seq),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred_tokens),
        "baseline_nll": float(baseline_nll),
        "q_levels": [float(q) for q in q_levels],
        "targets": {},
    }

    for t_name, t_layers in targets:
        summary["targets"][t_name] = {"layers": t_layers, "by_q": {}}
        for q_val in q_levels:
            q_key = f"q_{q_val:g}"
            st = acc[t_name][q_key]
            nll_nat = st["nll_nat_sum"] / max(1, total_pred_tokens)
            nll_rot = st["nll_rot_sum"] / max(1, total_pred_tokens)
            d_nll_nat = nll_nat - baseline_nll
            d_nll_rot = nll_rot - baseline_nll
            pct_nat = 100.0 * d_nll_nat / max(baseline_nll, 1e-12)
            pct_rot = 100.0 * d_nll_rot / max(baseline_nll, 1e-12)
            kl_nat = st["kl_nat_sum"] / max(1, total_pred_tokens)
            kl_rot = st["kl_rot_sum"] / max(1, total_pred_tokens)
            nb = max(1.0, st["n_batches"])
            summary["targets"][t_name]["by_q"][q_key] = {
                "q_level": float(q_val),
                "nll_native": float(nll_nat),
                "nll_rot": float(nll_rot),
                "delta_nll_native": float(d_nll_nat),
                "delta_nll_rot": float(d_nll_rot),
                "pct_loss_increase_native": float(pct_nat),
                "pct_loss_increase_rot": float(pct_rot),
                "kl_native": float(kl_nat),
                "kl_rot": float(kl_rot),
                "loss_ratio_rot_over_native": float(d_nll_rot / max(abs(d_nll_nat), 1e-12)),
                "kl_ratio_rot_over_native": float(kl_rot / max(kl_nat, 1e-12)),
                "actual_frac_zeroed_native": float(st["frac_nat_sum"] / nb),
                "actual_frac_zeroed_rot": float(st["frac_rot_sum"] / nb),
            }
    return summary


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V4 P3 Quantile BPR_kl, F1_init Decomposition, and 92.2% Weak-Activation Ablation"
    )
    p.add_argument(
        "--family",
        type=str,
        required=True,
        choices=sorted(V4_FAMILY_SPECS.keys()),
        help="Model family to evaluate.",
    )
    p.add_argument("--out_dir", type=str, default="results/v4")
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (64 docs, fewer neurons/tokens).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_docs", type=int, default=0, help="Override main corpus docs (0 = 512 full / 64 smoke).")
    p.add_argument("--n_heldout", type=int, default=0, help="Override held-out docs (0 = 64 full / 16 smoke).")
    p.add_argument("--seq_len", type=int, default=192)
    p.add_argument("--batch_size", type=int, default=0, help="Override batch size (0 = family default).")
    p.add_argument("--layers", type=str, default="", help="Optional comma-separated layer indices override.")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def _load_model(model_id: str, revision: str, device: torch.device):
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


def _compute_layer_moments(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Stream input_ids to compute exact per-neuron mean, std, and excess kurtosis in fp64."""
    d_mlp = adapter.d_mlp
    acc: Dict[int, Dict[str, torch.Tensor]] = {
        l: {
            "s1": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s2": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s3": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s4": torch.zeros(d_mlp, dtype=torch.float64, device=device),
        }
        for l in layers
    }
    total_toks = 0
    with torch.inference_mode():
        for start in range(0, len(input_ids), batch_size):
            b_ids = torch.as_tensor(input_ids[start : start + batch_size], dtype=torch.long, device=device)
            io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
            total_toks += int(b_ids.shape[0] * (b_ids.shape[1] - 1))
            for l in layers:
                a = io[l]["a"][:, 1:, :].reshape(-1, d_mlp).to(torch.float64)
                a2 = a * a
                acc[l]["s1"] += a.sum(dim=0)
                acc[l]["s2"] += a2.sum(dim=0)
                acc[l]["s3"] += (a2 * a).sum(dim=0)
                acc[l]["s4"] += (a2 * a2).sum(dim=0)
            del io, b_ids

    denom = max(float(total_toks), 1.0)
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for l in layers:
        m1 = (acc[l]["s1"] / denom).cpu().numpy()
        m2 = (acc[l]["s2"] / denom).cpu().numpy()
        m3 = (acc[l]["s3"] / denom).cpu().numpy()
        m4 = (acc[l]["s4"] / denom).cpu().numpy()
        var = np.maximum(m2 - m1 * m1, 1e-12)
        mu4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 * m1) * m2 - 3.0 * (m1 ** 4)
        kurt = (mu4 / (var * var)) - 3.0
        kurt = np.where(np.isfinite(kurt), kurt, 0.0)
        out[l] = {
            "mean": m1.astype(np.float32),
            "std": np.sqrt(var).astype(np.float32),
            "kurtosis": kurt.astype(np.float32),
        }
    return out


def _select_neurons_and_rotations(
    layers: Sequence[int],
    d_mlp: int,
    moments: Dict[int, Dict[str, np.ndarray]],
    n_rare_per_layer: int,
    n_bulk_per_layer: int,
    seed: int,
) -> Tuple[Dict[int, List[Tuple[int, str, float]]], Dict[int, np.ndarray]]:
    """Select n_rare_per_layer top-1% kurtosis + n_bulk_per_layer bulk neurons, plus matched Haar rotations."""
    rng = np.random.default_rng(int(seed))
    n_total = int(n_rare_per_layer) + int(n_bulk_per_layer)
    nat_by_layer: Dict[int, List[Tuple[int, str, float]]] = {}
    rot_by_layer: Dict[int, np.ndarray] = {}

    for l_idx, lyr in enumerate(layers):
        kurt = moments[lyr]["kurtosis"]
        top1_pool_size = max(n_rare_per_layer, int(math.ceil(0.01 * d_mlp)))
        order = np.argsort(-kurt)
        rare_pool = order[:top1_pool_size]
        if rare_pool.size >= n_rare_per_layer:
            rare_idx = np.sort(rng.choice(rare_pool, size=n_rare_per_layer, replace=False))
        else:
            rare_idx = rare_pool

        rare_set = set(int(x) for x in rare_idx.tolist())
        bulk_pool = np.asarray([i for i in range(d_mlp) if i not in rare_set], dtype=np.int64)
        bulk_idx = np.sort(rng.choice(bulk_pool, size=min(n_bulk_per_layer, bulk_pool.size), replace=False))

        chosen: List[Tuple[int, str, float]] = []
        for idx in rare_idx.tolist():
            chosen.append((int(idx), "rare_tail", float(kurt[idx])))
        for idx in bulk_idx.tolist():
            chosen.append((int(idx), "bulk", float(kurt[idx])))
        nat_by_layer[lyr] = chosen
        rot_by_layer[lyr] = make_random_rotation_basis(
            d_mlp, seed=int(seed) + 2000 + l_idx * 31, n_rows=n_total
        )

    return nat_by_layer, rot_by_layer


def main() -> None:
    t0 = time.time()
    args = parse_args()
    spec = V4_FAMILY_SPECS[args.family]
    model_id = str(spec["model_id"])
    revision = str(spec["revision"])

    n_docs = args.n_docs if args.n_docs > 0 else (64 if args.smoke else 512)
    n_heldout = args.n_heldout if args.n_heldout > 0 else (16 if args.smoke else 64)
    seq_len = int(args.seq_len)
    batch_size = args.batch_size if args.batch_size > 0 else int(spec["batch_size"])
    layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers.strip()
        else list(spec["layers"])
    )

    n_rare_per_layer = 3 if args.smoke else 12
    n_bulk_per_layer = 3 if args.smoke else 12
    n_tok_per_bin = 4 if args.smoke else 16
    n_boot = 200 if args.smoke else 500
    n_init_tokens = 1024 if args.smoke else 4096
    n_init_seeds = 1 if args.smoke else 3
    n_init_dirs = 24 if args.smoke else 64

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"v4_quantile_bpr_{args.family}.json"

    _log(
        f"=== V4 Quantile BPR_kl & F1_init: family={args.family} ({model_id} @ {revision}) | "
        f"layers={layers} | n_docs={n_docs} + {n_heldout} heldout x {seq_len} | "
        f"smoke={args.smoke} | device={device} ==="
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    main_ids, heldout_ids = load_wikitext_corpus(
        tokenizer=tokenizer, n_docs=n_docs, n_heldout=n_heldout, seq_len=seq_len
    )

    _log(f"Loading model {model_id} @ {revision}...")
    model = _load_model(model_id, revision, device)
    adapter = MLPAdapter.from_model(model)
    _log(f"Adapter ready: family={adapter.model_family}, arch={adapter.arch}, d_model={adapter.d_model}, d_mlp={adapter.d_mlp}")

    # Gate-0 fp32 parity check
    g0_ids = torch.as_tensor(main_ids[: min(2, n_docs), : min(32, seq_len)], dtype=torch.long, device=device)
    g0_err = adapter.gate0_parity_check(g0_ids, layers=layers, fold_pre_ln=True, tol=2e-2)
    _log(f"Gate-0 fp32 parity: max_rel_err={g0_err['max_rel_err']:.3e} (PASS)")

    # -----------------------------------------------------------------------
    # Pass 1: Moments across main corpus -> select 12 rare_tail + 12 bulk + 24 rotated
    # -----------------------------------------------------------------------
    _log("Pass 1: Computing per-neuron kurtosis across main corpus...")
    moments = _compute_layer_moments(adapter, main_ids, layers, batch_size, device)
    nat_by_layer, rot_by_layer = _select_neurons_and_rotations(
        layers=layers,
        d_mlp=adapter.d_mlp,
        moments=moments,
        n_rare_per_layer=n_rare_per_layer,
        n_bulk_per_layer=n_bulk_per_layer,
        seed=args.seed,
    )

    # -----------------------------------------------------------------------
    # Pass 2: Capture [n_docs, seq_len-1, n_dirs] activations for selected native & rotated
    #         + capture h_in batch for Measurement B (F1_trained / F1_init)
    # -----------------------------------------------------------------------
    _log("Pass 2: Capturing full-corpus activations for selected directions & h_in batch for F1_init...")
    n_pos = seq_len - 1
    n_dirs = n_rare_per_layer + n_bulk_per_layer
    act_nat: Dict[int, np.ndarray] = {l: np.empty((n_docs, n_pos, n_dirs), dtype=np.float32) for l in layers}
    act_rot: Dict[int, np.ndarray] = {l: np.empty((n_docs, n_pos, n_dirs), dtype=np.float32) for l in layers}
    h_in_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    h_in_collected = 0

    rot_t_by_layer: Dict[int, torch.Tensor] = {
        l: torch.as_tensor(rot_by_layer[l], dtype=torch.float32, device=device) for l in layers
    }
    nat_idx_t_by_layer: Dict[int, torch.Tensor] = {
        l: torch.as_tensor([x[0] for x in nat_by_layer[l]], dtype=torch.long, device=device) for l in layers
    }

    with torch.inference_mode():
        for start in range(0, n_docs, batch_size):
            end = min(n_docs, start + batch_size)
            b_ids = torch.as_tensor(main_ids[start:end], dtype=torch.long, device=device)
            io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
            for l in layers:
                a_slice = io[l]["a"][:, 1:, :]  # [B, T-1, d_mlp] fp32
                act_nat[l][start:end] = a_slice[:, :, nat_idx_t_by_layer[l]].cpu().numpy()
                act_rot[l][start:end] = torch.matmul(a_slice, rot_t_by_layer[l].t()).cpu().numpy()
                if h_in_collected < n_init_tokens:
                    h_flat = io[l]["h_in"][:, 1:, :].reshape(-1, adapter.d_model).cpu()
                    h_in_chunks[l].append(h_flat)
            if h_in_collected < n_init_tokens:
                h_in_collected += int((end - start) * n_pos)
            del io, b_ids

    del rot_t_by_layer, nat_idx_t_by_layer

    # -----------------------------------------------------------------------
    # Core Measurement B: F1_trained / F1_init Decomposition
    # -----------------------------------------------------------------------
    _log("Core Measurement B: Computing F1_trained / F1_init decomposition per layer...")
    f1_init_by_layer: Dict[str, Any] = {}
    for l_idx, lyr in enumerate(layers):
        h_all = torch.cat(h_in_chunks[lyr], dim=0)[:n_init_tokens].to(device)
        w_tr = adapter._extract_layer_weights_fp32_torch(lyr, fold_pre_ln=True)
        res_b = compute_f1_trained_vs_init_fp32(
            h_in=h_all,
            arch=adapter.arch,
            weights_trained=w_tr,
            gelu_approx=adapter.gelu_approx,
            bin_specs=F1_INIT_BINS,
            n_dirs=n_init_dirs,
            n_init_seeds=n_init_seeds,
            seed=args.seed + 3000 + l_idx * 17,
        )
        f1_init_by_layer[f"layer_{lyr}"] = res_b
        _log(
            f"  L{lyr:02d} top_1pct: F1_trained={res_b['bins']['top_1pct']['F1_trained']:.3f}, "
            f"F1_init={res_b['bins']['top_1pct']['F1_init']:.3f}, "
            f"learned_ratio={res_b['bins']['top_1pct']['F1_learned_ratio']:.3f} | "
            f"bot_92.2pct: learned_ratio={res_b['bins']['bot_92.2pct']['F1_learned_ratio']:.3f}"
        )
        del h_all, w_tr
    h_in_chunks.clear()

    # Aggregate Measurement B across layers
    f1_init_overall: Dict[str, Any] = {}
    for b_name, _, _ in F1_INIT_BINS:
        tr_vals = [f1_init_by_layer[f"layer_{l}"]["bins"][b_name]["F1_trained"] for l in layers]
        in_vals = [f1_init_by_layer[f"layer_{l}"]["bins"][b_name]["F1_init"] for l in layers]
        lr_vals = [f1_init_by_layer[f"layer_{l}"]["bins"][b_name]["F1_learned_ratio"] for l in layers]
        f1_init_overall[b_name] = {
            "F1_trained_mean": float(np.mean(tr_vals)),
            "F1_init_mean": float(np.mean(in_vals)),
            "F1_learned_ratio_mean": float(np.mean(lr_vals)),
            "F1_learned_ratio_ratio_of_means": float(np.mean(tr_vals) / max(float(np.mean(in_vals)), 1e-12)),
        }

    # -----------------------------------------------------------------------
    # Core Measurement A: Quantile 3-Factor BPR_kl Law
    # -----------------------------------------------------------------------
    _log("Core Measurement A: Running Quantile 3-Factor BPR_kl across 5 |a| quantile bins...")
    rng_a = np.random.default_rng(args.seed + 4000)

    # Pre-extract fp32 write vectors & norms
    nat_wout: Dict[Tuple[int, int], np.ndarray] = {}
    rot_wout: Dict[Tuple[int, int], np.ndarray] = {}
    for lyr in layers:
        for j, (nrn_idx, _, _) in enumerate(nat_by_layer[lyr]):
            nat_wout[(lyr, j)] = adapter.extract_write_vector_fp32(lyr, nrn_idx)
        for j in range(n_dirs):
            rot_wout[(lyr, j)] = adapter.extract_rotated_write_vector_fp32(lyr, rot_by_layer[lyr][j])

    # Sample 16 marked positions per neuron/direction in each of the 5 quantile bins
    nat_sampled: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    rot_sampled: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    for lyr in layers:
        for j in range(n_dirs):
            nat_sampled[(lyr, j)] = sample_quantile_bin_positions(
                np.abs(act_nat[lyr][:, :, j]), QUANTILE_BINS, n_tok_per_bin, rng_a, pos_offset=1
            )
            rot_sampled[(lyr, j)] = sample_quantile_bin_positions(
                np.abs(act_rot[lyr][:, :, j]), QUANTILE_BINS, n_tok_per_bin, rng_a, pos_offset=1
            )

    # Compute per-(layer, bin) median native write norm eps_bin to guarantee zero finite-step saturation
    eps_by_layer_bin: Dict[Tuple[int, str], float] = {}
    for lyr in layers:
        for b_name, _, _ in QUANTILE_BINS:
            write_norms: List[float] = []
            for j in range(n_dirs):
                w_norm = float(np.linalg.norm(nat_wout[(lyr, j)]))
                pairs = nat_sampled[(lyr, j)][b_name]
                a_vals = act_nat[lyr][pairs[:, 0], pairs[:, 1] - 1, j]
                write_norms.extend((np.abs(a_vals) * w_norm).tolist())
            med_wn = float(np.median(write_norms)) if write_norms else 1e-4
            eps_by_layer_bin[(lyr, b_name)] = max(med_wn, 1e-4)

    def _empty_obs() -> Dict[str, List[Any]]:
        return {
            "kl_raw_imm": [],
            "kl_raw_h9": [],
            "kl_f3_imm": [],
            "kl_f3_h9": [],
            "a_sq": [],
            "w_norm_sq": [],
            "uid": [],
            "doc": [],
            "panel": [],
        }

    overall_nat_obs: Dict[str, Dict[str, List[Any]]] = {b: _empty_obs() for b, _, _ in QUANTILE_BINS}
    overall_rot_obs: Dict[str, Dict[str, List[Any]]] = {b: _empty_obs() for b, _, _ in QUANTILE_BINS}
    per_layer_nat_obs: Dict[int, Dict[str, Dict[str, List[Any]]]] = {
        l: {b: _empty_obs() for b, _, _ in QUANTILE_BINS} for l in layers
    }
    per_layer_rot_obs: Dict[int, Dict[str, Dict[str, List[Any]]]] = {
        l: {b: _empty_obs() for b, _, _ in QUANTILE_BINS} for l in layers
    }

    # Track per-neuron top_1pct F1 for Raw Peak Token Inspection
    per_neuron_top1_a_sq: Dict[Tuple[int, int], float] = {}
    per_layer_rot_top1_a_sq: Dict[int, List[float]] = {l: [] for l in layers}

    for lyr in layers:
        _log(f"  Measurement A — Layer {lyr}...")
        for b_name, _, _ in QUANTILE_BINS:
            eps_bin = eps_by_layer_bin[(lyr, b_name)]

            # Native neurons
            for j, (nrn_idx, panel, _kurt) in enumerate(nat_by_layer[lyr]):
                pairs = nat_sampled[(lyr, j)][b_name]
                b_ids = torch.as_tensor(main_ids[pairs[:, 0]], dtype=torch.long, device=device)
                pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
                B, T_seq = b_ids.shape
                b_ar = torch.arange(B, dtype=torch.long, device=device)

                a_at_t = act_nat[lyr][pairs[:, 0], pairs[:, 1] - 1, j]
                signs = np.where(a_at_t >= 0.0, 1.0, -1.0)
                w_out = nat_wout[(lyr, j)]
                w_norm_sq = float(np.dot(w_out, w_out))
                uid = f"L{lyr:02d}N{nrn_idx}"

                if b_name == "top_1pct":
                    per_neuron_top1_a_sq[(lyr, j)] = float(np.mean(a_at_t.astype(np.float64) ** 2))

                with torch.inference_mode():
                    out_clean = adapter.model(input_ids=b_ids)
                    logits_clean = (out_clean.logits if hasattr(out_clean, "logits") else out_clean).to(torch.float32)

                    logits_raw = adapter.ablate_marked_tokens_fp32(
                        b_ids, layer=lyr, neuron_indices=[nrn_idx],
                        token_positions=(b_ar, pos_t), mode="zero",
                    )
                    kl_raw_mat = kl_div_from_logits_fp32(logits_clean, logits_raw).cpu().numpy()

                    logits_f3 = _ablate_signed_matched_norm_fp32(
                        adapter, b_ids, layer=lyr, out_dir=w_out,
                        token_positions=(b_ar, pos_t), signs=signs, eps=eps_bin,
                    )
                    kl_f3_mat = kl_div_from_logits_fp32(logits_clean, logits_f3).cpu().numpy()

                for bi in range(B):
                    t_star = int(pairs[bi, 1])
                    t_end = min(T_seq, t_star + 9)
                    ki = float(kl_raw_mat[bi, t_star])
                    kh = float(np.mean(kl_raw_mat[bi, t_star:t_end]))
                    f3i = float(kl_f3_mat[bi, t_star])
                    f3h = float(np.mean(kl_f3_mat[bi, t_star:t_end]))
                    asq = float(float(a_at_t[bi]) ** 2)
                    doc_i = int(pairs[bi, 0])

                    for target_obs in (overall_nat_obs[b_name], per_layer_nat_obs[lyr][b_name]):
                        target_obs["kl_raw_imm"].append(ki)
                        target_obs["kl_raw_h9"].append(kh)
                        target_obs["kl_f3_imm"].append(f3i)
                        target_obs["kl_f3_h9"].append(f3h)
                        target_obs["a_sq"].append(asq)
                        target_obs["w_norm_sq"].append(w_norm_sq)
                        target_obs["uid"].append(uid)
                        target_obs["doc"].append(doc_i)
                        target_obs["panel"].append(panel)

                del b_ids, out_clean, logits_clean, logits_raw, logits_f3

            # Haar-rotated virtual directions
            for j in range(n_dirs):
                pairs = rot_sampled[(lyr, j)][b_name]
                b_ids = torch.as_tensor(main_ids[pairs[:, 0]], dtype=torch.long, device=device)
                pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
                B, T_seq = b_ids.shape
                b_ar = torch.arange(B, dtype=torch.long, device=device)

                a_at_t = act_rot[lyr][pairs[:, 0], pairs[:, 1] - 1, j]
                signs = np.where(a_at_t >= 0.0, 1.0, -1.0)
                r_vec = rot_by_layer[lyr][j]
                w_out = rot_wout[(lyr, j)]
                w_norm_sq = float(np.dot(w_out, w_out))
                uid = f"L{lyr:02d}R{j}"

                if b_name == "top_1pct":
                    per_layer_rot_top1_a_sq[lyr].append(float(np.mean(a_at_t.astype(np.float64) ** 2)))

                with torch.inference_mode():
                    out_clean = adapter.model(input_ids=b_ids)
                    logits_clean = (out_clean.logits if hasattr(out_clean, "logits") else out_clean).to(torch.float32)

                    logits_raw = _ablate_rotated_direction_fp32(
                        adapter, b_ids, layer=lyr, rot_row=r_vec, token_positions=(b_ar, pos_t)
                    )
                    kl_raw_mat = kl_div_from_logits_fp32(logits_clean, logits_raw).cpu().numpy()

                    logits_f3 = _ablate_signed_matched_norm_fp32(
                        adapter, b_ids, layer=lyr, out_dir=w_out,
                        token_positions=(b_ar, pos_t), signs=signs, eps=eps_bin,
                    )
                    kl_f3_mat = kl_div_from_logits_fp32(logits_clean, logits_f3).cpu().numpy()

                for bi in range(B):
                    t_star = int(pairs[bi, 1])
                    t_end = min(T_seq, t_star + 9)
                    ki = float(kl_raw_mat[bi, t_star])
                    kh = float(np.mean(kl_raw_mat[bi, t_star:t_end]))
                    f3i = float(kl_f3_mat[bi, t_star])
                    f3h = float(np.mean(kl_f3_mat[bi, t_star:t_end]))
                    asq = float(float(a_at_t[bi]) ** 2)
                    doc_i = int(pairs[bi, 0])

                    for target_obs in (overall_rot_obs[b_name], per_layer_rot_obs[lyr][b_name]):
                        target_obs["kl_raw_imm"].append(ki)
                        target_obs["kl_raw_h9"].append(kh)
                        target_obs["kl_f3_imm"].append(f3i)
                        target_obs["kl_f3_h9"].append(f3h)
                        target_obs["a_sq"].append(asq)
                        target_obs["w_norm_sq"].append(w_norm_sq)
                        target_obs["uid"].append(uid)
                        target_obs["doc"].append(doc_i)
                        target_obs["panel"].append("rotated")

                del b_ids, out_clean, logits_clean, logits_raw, logits_f3

    def _summarize_bin(
        nat_o: Dict[str, List[Any]],
        rot_o: Dict[str, List[Any]],
        boot_seed: int,
        panel_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        if panel_filter is not None:
            keep = [i for i, p in enumerate(nat_o["panel"]) if p == panel_filter]
            n_sub = {k: [v[i] for i in keep] for k, v in nat_o.items()}
        else:
            n_sub = nat_o

        def _ratio(key: str) -> float:
            return float(np.mean(n_sub[key]) / max(float(np.mean(rot_o[key])), 1e-12))

        bpr_imm = _ratio("kl_raw_imm")
        bpr_h9 = _ratio("kl_raw_h9")
        f1 = _ratio("a_sq")
        f2 = _ratio("w_norm_sq")
        f3_imm = _ratio("kl_f3_imm")
        f3_h9 = _ratio("kl_f3_h9")

        ci_imm = ratio_hierarchical_bootstrap_ci(
            n_sub["kl_raw_imm"], n_sub["uid"], n_sub["doc"],
            rot_o["kl_raw_imm"], rot_o["uid"], rot_o["doc"],
            n_boot=n_boot, seed=boot_seed,
        )
        ci_h9 = ratio_hierarchical_bootstrap_ci(
            n_sub["kl_raw_h9"], n_sub["uid"], n_sub["doc"],
            rot_o["kl_raw_h9"], rot_o["uid"], rot_o["doc"],
            n_boot=n_boot, seed=boot_seed + 1,
        )
        ci_f1 = ratio_hierarchical_bootstrap_ci(
            n_sub["a_sq"], n_sub["uid"], n_sub["doc"],
            rot_o["a_sq"], rot_o["uid"], rot_o["doc"],
            n_boot=n_boot, seed=boot_seed + 2,
        )
        ci_f3_imm = ratio_hierarchical_bootstrap_ci(
            n_sub["kl_f3_imm"], n_sub["uid"], n_sub["doc"],
            rot_o["kl_f3_imm"], rot_o["uid"], rot_o["doc"],
            n_boot=n_boot, seed=boot_seed + 3,
        )
        ci_f3_h9 = ratio_hierarchical_bootstrap_ci(
            n_sub["kl_f3_h9"], n_sub["uid"], n_sub["doc"],
            rot_o["kl_f3_h9"], rot_o["uid"], rot_o["doc"],
            n_boot=n_boot, seed=boot_seed + 4,
        )

        return {
            "BPR_kl_raw_imm": bpr_imm,
            "BPR_kl_raw_imm_ci95": [ci_imm[0], ci_imm[1]],
            "BPR_kl_raw_h9": bpr_h9,
            "BPR_kl_raw_h9_ci95": [ci_h9[0], ci_h9[1]],
            "F1": f1,
            "F1_ci95": [ci_f1[0], ci_f1[1]],
            "F2": f2,
            "F3_imm": f3_imm,
            "F3_imm_ci95": [ci_f3_imm[0], ci_f3_imm[1]],
            "F3_h9": f3_h9,
            "F3_h9_ci95": [ci_f3_h9[0], ci_f3_h9[1]],
            "F1_x_F2_x_F3_imm": float(f1 * f2 * f3_imm),
            "F1_x_F2_x_F3_h9": float(f1 * f2 * f3_h9),
            "nat_kl_raw_imm_mean": float(np.mean(n_sub["kl_raw_imm"])),
            "rot_kl_raw_imm_mean": float(np.mean(rot_o["kl_raw_imm"])),
            "nat_kl_raw_h9_mean": float(np.mean(n_sub["kl_raw_h9"])),
            "rot_kl_raw_h9_mean": float(np.mean(rot_o["kl_raw_h9"])),
            "nat_a_sq_mean": float(np.mean(n_sub["a_sq"])),
            "rot_a_sq_mean": float(np.mean(rot_o["a_sq"])),
            "nat_kl_f3_imm_mean": float(np.mean(n_sub["kl_f3_imm"])),
            "rot_kl_f3_imm_mean": float(np.mean(rot_o["kl_f3_imm"])),
            "n_obs_nat": len(n_sub["kl_raw_imm"]),
            "n_obs_rot": len(rot_o["kl_raw_imm"]),
        }

    meas_a_overall: Dict[str, Any] = {}
    meas_a_rare_tail: Dict[str, Any] = {}
    meas_a_bulk: Dict[str, Any] = {}
    meas_a_by_layer: Dict[str, Dict[str, Any]] = {f"layer_{l}": {} for l in layers}

    for b_idx, (b_name, _, _) in enumerate(QUANTILE_BINS):
        meas_a_overall[b_name] = _summarize_bin(
            overall_nat_obs[b_name], overall_rot_obs[b_name], boot_seed=args.seed + 6000 + b_idx * 20
        )
        meas_a_rare_tail[b_name] = _summarize_bin(
            overall_nat_obs[b_name], overall_rot_obs[b_name],
            boot_seed=args.seed + 6200 + b_idx * 20, panel_filter="rare_tail",
        )
        meas_a_bulk[b_name] = _summarize_bin(
            overall_nat_obs[b_name], overall_rot_obs[b_name],
            boot_seed=args.seed + 6400 + b_idx * 20, panel_filter="bulk",
        )
        _log(
            f"  [Overall {b_name:11s}] BPR_imm={meas_a_overall[b_name]['BPR_kl_raw_imm']:.3f} "
            f"[{meas_a_overall[b_name]['BPR_kl_raw_imm_ci95'][0]:.3f}, {meas_a_overall[b_name]['BPR_kl_raw_imm_ci95'][1]:.3f}] | "
            f"F1={meas_a_overall[b_name]['F1']:.3f} | F2={meas_a_overall[b_name]['F2']:.3f} | "
            f"F3_imm={meas_a_overall[b_name]['F3_imm']:.3f} | BPR_h9={meas_a_overall[b_name]['BPR_kl_raw_h9']:.3f}"
        )
        for l_idx, lyr in enumerate(layers):
            st_l = _summarize_bin(
                per_layer_nat_obs[lyr][b_name], per_layer_rot_obs[lyr][b_name],
                boot_seed=args.seed + 7000 + l_idx * 100 + b_idx * 10,
            )
            st_l["eps_bin"] = float(eps_by_layer_bin[(lyr, b_name)])
            meas_a_by_layer[f"layer_{lyr}"][b_name] = st_l

    # -----------------------------------------------------------------------
    # Raw Peak Token Inspection: top-8 raw activating snippets (+-8 tokens)
    # for the top-10 highest-F1 neurons
    # -----------------------------------------------------------------------
    _log("Extracting top-8 raw activating text snippets for top-10 highest-F1 neurons...")
    neuron_f1_ranking: List[Tuple[float, int, int, int, str, float]] = []
    for lyr in layers:
        rot_denom = max(float(np.mean(per_layer_rot_top1_a_sq[lyr])), 1e-12)
        for j, (nrn_idx, panel, kurt) in enumerate(nat_by_layer[lyr]):
            f1_nrn = float(per_neuron_top1_a_sq[(lyr, j)] / rot_denom)
            neuron_f1_ranking.append((f1_nrn, lyr, j, nrn_idx, panel, kurt))
    neuron_f1_ranking.sort(key=lambda x: -x[0])

    top_k_neurons = min(10, len(neuron_f1_ranking))
    raw_peak_inspection: List[Dict[str, Any]] = []
    for f1_nrn, lyr, j, nrn_idx, panel, kurt in neuron_f1_ranking[:top_k_neurons]:
        a_2d = act_nat[lyr][:, :, j]  # [n_docs, seq_len - 1]
        abs_flat = np.abs(a_2d).reshape(-1)
        order = np.argsort(-abs_flat)
        snippets: List[Dict[str, Any]] = []
        used_docs: set[int] = set()
        for flat_i in order.tolist():
            doc_i = int(flat_i // n_pos)
            if doc_i in used_docs and len(used_docs) < n_docs:
                continue
            used_docs.add(doc_i)
            pos_i = int(flat_i % n_pos) + 1
            a_val = float(a_2d[doc_i, pos_i - 1])
            left_ids = main_ids[doc_i, max(0, pos_i - 8) : pos_i].tolist()
            peak_id = int(main_ids[doc_i, pos_i])
            right_ids = main_ids[doc_i, pos_i + 1 : min(seq_len, pos_i + 9)].tolist()

            left_txt = tokenizer.decode(left_ids)
            peak_txt = tokenizer.decode([peak_id])
            right_txt = tokenizer.decode(right_ids)
            snippets.append(
                {
                    "doc_id": doc_i,
                    "pos": pos_i,
                    "activation": a_val,
                    "peak_token": peak_txt,
                    "left_context": left_txt,
                    "right_context": right_txt,
                    "snippet": f"{left_txt} [[{peak_txt}]] {right_txt}",
                }
            )
            if len(snippets) >= 8:
                break

        raw_peak_inspection.append(
            {
                "layer": int(lyr),
                "neuron": int(nrn_idx),
                "panel": panel,
                "kurtosis": float(kurt),
                "top_1pct_F1": float(f1_nrn),
                "top_8_snippets": snippets,
            }
        )

    # Free activation arrays before Measurement C
    act_nat.clear()
    act_rot.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Core Measurement C: Layer-Wide 92.2% Weak-Activation Ablation
    # -----------------------------------------------------------------------
    meas_c = run_layer_wide_ablation_eval(
        adapter=adapter,
        heldout_ids=heldout_ids,
        layers=layers,
        q_levels=ABLATION_Q_LEVELS,
        batch_size=batch_size,
        seed=args.seed,
        device=device,
    )

    all_key = f"all_{len(layers)}_layers" if len(layers) > 1 else f"layer_{layers[0]}"
    c92 = meas_c["targets"][all_key]["by_q"]["q_0.922"]
    _log(
        f"Measurement C [{all_key} @ 92.2% zeroed]: "
        f"native +{c92['pct_loss_increase_native']:.2f}% NLL (KL={c92['kl_native']:.4f}) vs "
        f"rotated +{c92['pct_loss_increase_rot']:.2f}% NLL (KL={c92['kl_rot']:.4f}) | "
        f"rot/nat KL ratio={c92['kl_ratio_rot_over_native']:.2f}x"
    )

    # -----------------------------------------------------------------------
    # Save final JSON atomically
    # -----------------------------------------------------------------------
    result: Dict[str, Any] = {
        "meta": {
            "family": args.family,
            "model_id": model_id,
            "revision": revision,
            "arch": adapter.arch,
            "model_family": adapter.model_family,
            "d_model": int(adapter.d_model),
            "d_mlp": int(adapter.d_mlp),
            "n_layers_total": int(adapter.n_layers),
            "selected_layers": layers,
            "n_docs": int(n_docs),
            "n_heldout": int(n_heldout),
            "seq_len": int(seq_len),
            "n_rare_per_layer": int(n_rare_per_layer),
            "n_bulk_per_layer": int(n_bulk_per_layer),
            "n_tok_per_bin": int(n_tok_per_bin),
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "gate0_parity_max_rel_err": float(g0_err["max_rel_err"]),
            "elapsed_sec": float(time.time() - t0),
        },
        "measurement_a_quantile_bpr": {
            "quantile_bins": [
                {"name": name, "q_lo": q_lo, "q_hi": q_hi} for name, q_lo, q_hi in QUANTILE_BINS
            ],
            "overall": meas_a_overall,
            "by_panel": {
                "rare_tail": meas_a_rare_tail,
                "bulk": meas_a_bulk,
            },
            "by_layer": meas_a_by_layer,
        },
        "measurement_b_f1_init": {
            "overall": f1_init_overall,
            "by_layer": f1_init_by_layer,
        },
        "measurement_c_layer_wide_ablation": meas_c,
        "raw_peak_token_inspection": raw_peak_inspection,
    }

    atomic_write_json(out_path, result)
    _log(f"Saved V4 results to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
