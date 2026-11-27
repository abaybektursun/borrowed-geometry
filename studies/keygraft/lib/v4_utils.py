"""Shared verified utilities for KEYGRAFT v4 Verification Suite (EXP-1 through EXP-5).

Centralizes:
1. Canonical PopQA alias bucketing (Buckets A/B/C/D) and multi-level clean grading
   (`raw`, `clean_no_cd`, `clean_no_bcd`, `obj_only`) so every v4 artifact is 100%
   reproducible from repository code.
2. Exact fp64 joint Procrustes (`fit_joint_procrustes`) for stacked normalized
   `[h_mid ; d_mlp]` single-gauge testing (`EXP-2`).
3. Exact two-sided permutation tests (`exact_permutation_diff_p`) for small-G
   group comparisons (preventing unstudentized small-sample bootstrap shrinkage).
4. Write-space (`||W_down @ delta_a||_2`) AND hidden-space (`||delta_a||_2`)
   iso-energy matched restoration hook (`V4RecipientRestoreHook`) for `EXP-4a`.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import unicodedata
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes
from studies.keygraft.lib.data import grade_multi_match, normalize_text_nfkc
from studies.keygraft.lib.hooks import (
    FastOrthogonalTransform,
    _ensure_adapter,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import ModelAdapter
from studies.keygraft.lib.stats import sha256_seed

__all__ = [
    "STOPWORDS",
    "configure_blas_threads",
    "resolve_linalg_device",
    "content_tokens",
    "classify_alias_bucket",
    "filter_clean_answers",
    "fact_alias_profile",
    "grade_all_clean_modes",
    "fit_joint_procrustes",
    "spectral_effective_rank_and_e8_gram",
    "spectral_effective_rank_and_e8_from_gram",
    "spectral_effective_rank_and_e8_indexed_gram",
    "exact_permutation_diff_p",
    "V4RecipientRestoreHook",
]


def configure_blas_threads(max_threads: int = 8) -> int:
    """Cap BLAS/OpenMP/PyTorch CPU thread pools (default 8) to prevent high-vCPU futex thrashing.

    Uses ``os.environ.setdefault`` so explicit caller environment overrides are respected,
    and safely caps ``torch.set_num_threads`` without oversubscribing smaller hosts.
    """
    target = max(1, int(max_threads))
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, str(target))

    eff = target
    raw_env = os.environ.get("OPENBLAS_NUM_THREADS", "")
    try:
        parsed = int(raw_env)
        if parsed >= 1:
            eff = parsed
    except ValueError:
        eff = target

    try:
        cur = int(torch.get_num_threads())
        if cur > eff:
            torch.set_num_threads(eff)
    except Exception:
        pass
    return eff


_FAST_CUDA_FP64_SUBSTRINGS: tuple[str, ...] = (
    "a100",
    "a800",
    "h100",
    "h200",
    "h800",
    "b100",
    "b200",
    "gb200",
    "v100",
    "p100",
    "mi250",
    "mi300",
)


def _has_fast_cuda_fp64() -> bool:
    """Return True iff the active CUDA GPU has full-rate datacenter FP64 (1:2), not 1:64 workstation FP64.

    Measured 2026-11-27 on Colab G4 (NVIDIA RTX PRO 6000 Blackwell, 1:64 FP64):
    (4096, 3584) fp64 SVD takes 22.72s on CUDA vs 2.94s on CPU (7.7x slower on CUDA).
    """
    if not torch.cuda.is_available():
        return False
    try:
        name = str(torch.cuda.get_device_name(0)).lower()
    except Exception:
        return False
    return any(tok in name for tok in _FAST_CUDA_FP64_SUBSTRINGS)


def resolve_linalg_device(device: str | torch.device | None = None) -> str:
    """Return the optimal fp64-capable linear-algebra device.

    Routes ``'auto'`` / ``None`` to ``'cuda'`` ONLY on datacenter full-rate FP64 GPUs
    (A100/H100/H200/B200/V100), and to ``'cpu'`` on 1:64 workstation/inference GPUs
    (L4, L40, RTX PRO 6000 Blackwell, T4, A10, RTX) as well as Apple MPS/CPU.
    Respects explicit ``'cuda'`` / ``'cpu'`` requests.
    """
    cuda_ok = bool(torch.cuda.is_available())
    if device is None:
        return "cuda" if _has_fast_cuda_fp64() else "cpu"
    if isinstance(device, torch.device):
        if device.type == "cuda" and cuda_ok:
            return f"cuda:{device.index}" if device.index is not None else "cuda"
        return "cpu"
    dev_str = str(device).strip().lower()
    if not dev_str or dev_str == "auto":
        return "cuda" if _has_fast_cuda_fp64() else "cpu"
    if dev_str.startswith("cuda"):
        return dev_str if cuda_ok else "cpu"
    return "cpu"

STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "by",
        "with",
        "from",
        "as",
        "de",
        "la",
        "le",
        "el",
        "al",
        "van",
        "von",
        "der",
        "den",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def content_tokens(text: str) -> set[str]:
    """Extract normalized alphanumeric content tokens (falling back to all tokens if only stopwords)."""
    norm = normalize_text_nfkc(unicodedata.normalize("NFKC", str(text)))
    toks = _TOKEN_RE.findall(norm)
    content = {t for t in toks if t not in STOPWORDS}
    return content if content else set(toks)


def classify_alias_bucket(obj: str, alias: str) -> str:
    """Classify an alias string relative to canonical `obj`:
      - 'A': alias contains every content token of `obj` (canonical / fuller title)
      - 'B': alias content tokens are a strict non-empty subset of `obj`'s content tokens
      - 'C': partial non-subset overlap between alias and `obj`
      - 'D': zero shared content tokens with `obj` (distinct/contaminated alias)
    """
    t_obj = content_tokens(obj)
    t_al = content_tokens(alias)
    if not t_obj or not t_al:
        return "D"
    if t_obj.issubset(t_al):
        return "A"
    inter = t_obj & t_al
    if not inter:
        return "D"
    if t_al.issubset(t_obj):
        return "B"
    return "C"


def filter_clean_answers(
    obj: str,
    possible_answers: Sequence[str],
    *,
    mode: str = "clean_no_bcd",
) -> list[str]:
    """Filter `possible_answers` by canonical alias bucket mode.

    Modes:
      - 'raw': original possible_answers (ensuring obj is present)
      - 'clean_no_cd': keep obj + buckets {'A', 'B'} (removes partial/disjoint C+D)
      - 'clean_no_bcd': keep obj + bucket {'A'} only (strict; removes B+C+D)
      - 'obj_only': canonical [obj] strictly
    """
    obj_clean = str(obj).strip()
    if mode == "obj_only":
        return [obj_clean] if obj_clean else []
    if mode == "raw":
        out = [str(a).strip() for a in possible_answers if str(a).strip()]
        if obj_clean and obj_clean not in out:
            out.insert(0, obj_clean)
        return out
    allowed = {"A", "B"} if mode == "clean_no_cd" else {"A"}
    if mode not in ("clean_no_cd", "clean_no_bcd"):
        raise ValueError(f"Unknown clean grading mode: {mode}")
    out = [obj_clean] if obj_clean else []
    seen = {obj_clean.lower()} if obj_clean else set()
    for a in possible_answers:
        a_s = str(a).strip()
        if not a_s or a_s.lower() in seen:
            continue
        if classify_alias_bucket(obj_clean, a_s) in allowed:
            out.append(a_s)
            seen.add(a_s.lower())
    return out


def fact_alias_profile(obj: str, possible_answers: Sequence[str]) -> dict[str, Any]:
    """Summarize alias contamination profile for a single PopQA fact."""
    buckets = [classify_alias_bucket(obj, a) for a in possible_answers if str(a).strip()]
    counts = {k: sum(1 for b in buckets if b == k) for k in ("A", "B", "C", "D")}
    return {
        "n_aliases": len(buckets),
        "counts": counts,
        "has_cd": bool(counts["C"] + counts["D"] > 0),
        "has_bcd": bool(counts["B"] + counts["C"] + counts["D"] > 0),
    }


def grade_all_clean_modes(
    generated_text: str,
    obj: str,
    possible_answers: Sequence[str],
) -> dict[str, bool]:
    """Grade one decoded string under raw, clean_no_cd, clean_no_bcd, and obj_only."""
    return {
        "raw": bool(grade_multi_match(generated_text, filter_clean_answers(obj, possible_answers, mode="raw"))),
        "clean_no_cd": bool(
            grade_multi_match(generated_text, filter_clean_answers(obj, possible_answers, mode="clean_no_cd"))
        ),
        "clean_no_bcd": bool(
            grade_multi_match(generated_text, filter_clean_answers(obj, possible_answers, mode="clean_no_bcd"))
        ),
        "obj_only": bool(
            grade_multi_match(generated_text, filter_clean_answers(obj, possible_answers, mode="obj_only"))
        ),
    }


def fit_joint_procrustes(
    X_mid_A: torch.Tensor | np.ndarray,
    X_mid_B: torch.Tensor | np.ndarray,
    D_mlp_A: torch.Tensor | np.ndarray,
    D_mlp_B: torch.Tensor | np.ndarray,
    *,
    device: str | torch.device | None = None,
    truncate_to_sample_rank: bool = False,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Fit ONE single global orthogonal map R_joint on variance-normalized stacked [h_mid ; d_mlp].

    Runs exact fp64 SVD on ``resolve_linalg_device(device)`` (CUDA when available, CPU on
    MPS/CPU) while always returning CPU float32 tensors for zero VRAM retention and exact
    mathematical equivalence (<= 1e-10 vs CPU fp64).
    """
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        xm_a = torch.as_tensor(X_mid_A, dtype=torch.float64, device=linalg_dev)
        xm_b = torch.as_tensor(X_mid_B, dtype=torch.float64, device=linalg_dev)
        dm_a = torch.as_tensor(D_mlp_A, dtype=torch.float64, device=linalg_dev)
        dm_b = torch.as_tensor(D_mlp_B, dtype=torch.float64, device=linalg_dev)
        if xm_a.shape != dm_a.shape or xm_b.shape != dm_b.shape or xm_a.shape[0] != xm_b.shape[0]:
            raise ValueError(
                f"Shape mismatch in fit_joint_procrustes: xm_a={tuple(xm_a.shape)}, xm_b={tuple(xm_b.shape)}, "
                f"dm_a={tuple(dm_a.shape)}, dm_b={tuple(dm_b.shape)}"
            )

        mu_a_mid = xm_a.mean(dim=0)
        mu_b_mid = xm_b.mean(dim=0)
        mu_a_del = dm_a.mean(dim=0)
        mu_b_del = dm_b.mean(dim=0)

        xm_a_c = xm_a - mu_a_mid
        xm_b_c = xm_b - mu_b_mid
        dm_a_c = dm_a - mu_a_del
        dm_b_c = dm_b - mu_b_del

        # Equalize Frobenius energy of mid and delta blocks so neither overwhelms the cross-covariance!
        nx_a = float(torch.linalg.norm(xm_a_c).clamp_min(eps).item())
        nx_b = float(torch.linalg.norm(xm_b_c).clamp_min(eps).item())
        nd_a = float(torch.linalg.norm(dm_a_c).clamp_min(eps).item())
        nd_b = float(torch.linalg.norm(dm_b_c).clamp_min(eps).item())

        Z_joint_A = torch.cat([xm_a_c / nx_a, dm_a_c / nd_a], dim=0)
        Z_joint_B = torch.cat([xm_b_c / nx_b, dm_b_c / nd_b], dim=0)

        map_joint_dev = fit_procrustes(
            Z_joint_A,
            Z_joint_B,
            device=linalg_dev,
            truncate_to_sample_rank=truncate_to_sample_rank,
        )
        R64 = map_joint_dev.R.to(device=linalg_dev, dtype=torch.float64)

        # Compute exact block-specific global & push/pull scales using the single shared R_joint.
        s_pk_mid = float(nx_b / max(nx_a, eps))
        s_pk_del = float(nd_b / max(nd_a, eps))
        s_push_mid = float((nx_b / torch.linalg.norm(xm_a_c @ R64.T).clamp_min(eps)).item())
        s_pull_mid = float((nx_a / torch.linalg.norm(xm_b_c @ R64).clamp_min(eps)).item())
        s_push_del = float((nd_b / torch.linalg.norm(dm_a_c @ R64.T).clamp_min(eps)).item())
        s_pull_del = float((nd_a / torch.linalg.norm(dm_b_c @ R64).clamp_min(eps)).item())

        n_rows = int(xm_a.shape[0])
        map_joint = map_joint_dev.to("cpu")
        mu_a_mid_cpu = mu_a_mid.detach().cpu().float()
        mu_b_mid_cpu = mu_b_mid.detach().cpu().float()
        mu_a_del_cpu = mu_a_del.detach().cpu().float()
        mu_b_del_cpu = mu_b_del.detach().cpu().float()

    map_mid_view = ProcrustesMap(
        R=map_joint.R.clone(),
        mu_A=mu_a_mid_cpu,
        mu_B=mu_b_mid_cpu,
        s_pk=s_pk_mid,
        s_pull=s_pull_mid,
        s_push=s_push_mid,
        d_A=map_joint.d_A,
        d_B=map_joint.d_B,
        n_train=n_rows,
        rank=map_joint.rank,
        kind="procrustes_joint_mid",
        metadata={
            "kind": "joint_mid_view",
            "truncate_to_sample_rank": bool(truncate_to_sample_rank),
            "linalg_device": linalg_dev,
        },
    )
    map_del_view = ProcrustesMap(
        R=map_joint.R.clone(),
        mu_A=mu_a_del_cpu,
        mu_B=mu_b_del_cpu,
        s_pk=s_pk_del,
        s_pull=s_pull_del,
        s_push=s_push_del,
        d_A=map_joint.d_A,
        d_B=map_joint.d_B,
        n_train=n_rows,
        rank=map_joint.rank,
        kind="procrustes_joint_delta",
        metadata={
            "kind": "joint_delta_view",
            "truncate_to_sample_rank": bool(truncate_to_sample_rank),
            "linalg_device": linalg_dev,
        },
    )
    return {
        "R": map_joint.R.clone(),
        "map_joint": map_joint,
        "map_mid_view": map_mid_view,
        "map_delta_view": map_del_view,
        "s_push_mid": s_push_mid,
        "s_pull_mid": s_pull_mid,
        "s_push_delta": s_push_del,
        "s_pull_delta": s_pull_del,
    }


def _r_eff_and_e8_from_sym_gram_fp64(Gc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized fp64 Roy-Vetterli effective rank r_eff and top-8 variance fraction e_8.

    Expects symmetric PSD (double-centered) Gram matrix ``Gc`` of shape ``[..., m, m]`` in fp64.
    """
    eigvals = torch.linalg.eigvalsh(Gc)  # ascending [..., m]
    s2 = eigvals.flip(dims=(-1,)).clamp_min(0.0)
    total = s2.sum(dim=-1)
    valid = torch.isfinite(total) & (total > 1e-30)
    safe_total = torch.where(valid, total, torch.ones_like(total))
    probs = s2 / safe_total.unsqueeze(-1)

    m_dim = int(Gc.shape[-1])
    # Filter sub-machine-precision Gram eigvalsh rounding noise on exact-zero modes
    # (critical when bootstrap resampling with replacement creates duplicate rows).
    prob_floor = max(1e-30, float(m_dim) * 1e-15)
    nz = probs > prob_floor
    safe_p = torch.where(nz, probs, torch.ones_like(probs))
    entropy = -torch.where(nz, probs * torch.log(safe_p), torch.zeros_like(probs)).sum(dim=-1)

    nan_t = torch.full_like(total, float("nan"))
    r_eff = torch.where(valid, torch.exp(entropy), nan_t)
    k8 = min(8, m_dim)
    e8 = torch.where(valid, s2[..., :k8].sum(dim=-1) / safe_total, nan_t)
    return r_eff, e8


def spectral_effective_rank_and_e8_from_gram(
    G: torch.Tensor | np.ndarray,
    *,
    double_center: bool = True,
    device: str | torch.device | None = None,
    batch_chunk: int = 512,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Fast batched fp64 `(r_eff, e_8)` from Gram matrices `[n, n]` or `[B, n, n]` via `eigvalsh`.

    Runs in `float64` on `resolve_linalg_device(device)` (CUDA or CPU). When `double_center=True`,
    applies exact Gram double-centering `G_c = H G H` before `torch.linalg.eigvalsh`.
    """
    with torch.no_grad():
        g_t = torch.as_tensor(G, dtype=torch.float64)
        if g_t.ndim not in (2, 3) or g_t.shape[-1] != g_t.shape[-2]:
            raise ValueError(f"Expected Gram shape [n, n] or [B, n, n], got {tuple(g_t.shape)}")
        n = int(g_t.shape[-1])
        is_2d = g_t.ndim == 2
        if n < 2:
            if is_2d:
                return float("nan"), float("nan")
            b = int(g_t.shape[0])
            return np.full(b, np.nan, dtype=np.float64), np.full(b, np.nan, dtype=np.float64)

        linalg_dev = resolve_linalg_device(device)
        if is_2d:
            g_dev = g_t.to(device=linalg_dev, dtype=torch.float64)
            if double_center:
                g_dev = (
                    g_dev
                    - g_dev.mean(dim=-1, keepdim=True)
                    - g_dev.mean(dim=-2, keepdim=True)
                    + g_dev.mean(dim=(-2, -1), keepdim=True)
                )
            g_dev = 0.5 * (g_dev + g_dev.transpose(-1, -2))
            r_t, e_t = _r_eff_and_e8_from_sym_gram_fp64(g_dev)
            return float(r_t.item()), float(e_t.item())

        b_tot = int(g_t.shape[0])
        r_out = np.empty(b_tot, dtype=np.float64)
        e_out = np.empty(b_tot, dtype=np.float64)
        chunk = max(1, int(batch_chunk))
        for s in range(0, b_tot, chunk):
            e = min(b_tot, s + chunk)
            g_dev = g_t[s:e].to(device=linalg_dev, dtype=torch.float64)
            if double_center:
                g_dev = (
                    g_dev
                    - g_dev.mean(dim=-1, keepdim=True)
                    - g_dev.mean(dim=-2, keepdim=True)
                    + g_dev.mean(dim=(-2, -1), keepdim=True)
                )
            g_dev = 0.5 * (g_dev + g_dev.transpose(-1, -2))
            r_t, e_t = _r_eff_and_e8_from_sym_gram_fp64(g_dev)
            r_out[s:e] = r_t.detach().cpu().numpy()
            e_out[s:e] = e_t.detach().cpu().numpy()
        return r_out, e_out


def spectral_effective_rank_and_e8_gram(
    X_centered: torch.Tensor | np.ndarray,
    *,
    center: bool = False,
    device: str | torch.device | None = None,
    batch_chunk: int = 256,
) -> tuple[float, float] | tuple[np.ndarray, np.ndarray]:
    """Fast batched fp64 `(r_eff, e_8)` via the smaller Gram matrix + `torch.linalg.eigvalsh`.

    Accepts 2D `[n, d]` (returns `(float, float)`) or 3D `[B, n, d]` (returns `(np.ndarray, np.ndarray)`).
    Forms `G = X_c @ X_c.T` (`n x n` when `n <= d`, or `X_c.T @ X_c` when `n > d`) in `float64`
    on `resolve_linalg_device(device)` so nonzero eigenvalues equal squared singular values `sigma_i^2`
    to `< 1e-10` while running orders of magnitude faster than CPU `np.linalg.svd`.
    """
    with torch.no_grad():
        x_t = torch.as_tensor(X_centered, dtype=torch.float64)
        if x_t.ndim not in (2, 3):
            raise ValueError(f"Expected X_centered shape [n, d] or [B, n, d], got {tuple(x_t.shape)}")
        n, d = int(x_t.shape[-2]), int(x_t.shape[-1])
        is_2d = x_t.ndim == 2
        if n < 2 or d < 1:
            if is_2d:
                return float("nan"), float("nan")
            b = int(x_t.shape[0])
            return np.full(b, np.nan, dtype=np.float64), np.full(b, np.nan, dtype=np.float64)

        linalg_dev = resolve_linalg_device(device)

        def _batch_eval(x_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            xc = x_chunk.to(device=linalg_dev, dtype=torch.float64)
            if center:
                xc = xc - xc.mean(dim=-2, keepdim=True)
            if n <= d:
                gram = xc @ xc.transpose(-1, -2)
            else:
                gram = xc.transpose(-1, -2) @ xc
            gram = 0.5 * (gram + gram.transpose(-1, -2))
            return _r_eff_and_e8_from_sym_gram_fp64(gram)

        if is_2d:
            r_t, e_t = _batch_eval(x_t)
            return float(r_t.item()), float(e_t.item())

        b_tot = int(x_t.shape[0])
        r_out = np.empty(b_tot, dtype=np.float64)
        e_out = np.empty(b_tot, dtype=np.float64)
        chunk = max(1, int(batch_chunk))
        for s in range(0, b_tot, chunk):
            e = min(b_tot, s + chunk)
            r_t, e_t = _batch_eval(x_t[s:e])
            r_out[s:e] = r_t.detach().cpu().numpy()
            e_out[s:e] = e_t.detach().cpu().numpy()
        return r_out, e_out


def spectral_effective_rank_and_e8_indexed_gram(
    G_full: torch.Tensor | np.ndarray,
    indices: torch.Tensor | np.ndarray,
    *,
    double_center: bool = True,
    device: str | torch.device | None = None,
    batch_chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched `(r_eff, e_8)` over `[B, m]` index draws sliced from a precomputed `[N, N]` Gram matrix.

    Avoids materializing `[B, m, d]` matrices or looping over individual CPU `eigvalsh` calls:
    gathers `[chunk, m, m]` sub-Gram matrices directly on `resolve_linalg_device(device)`,
    double-centers in batch, and calls batched `torch.linalg.eigvalsh`.
    """
    with torch.no_grad():
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        if idx_t.ndim != 2:
            raise ValueError(f"indices must be 2D [B, m], got {tuple(idx_t.shape)}")
        b_tot, m = int(idx_t.shape[0]), int(idx_t.shape[1])
        if b_tot == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if m < 2:
            return np.full(b_tot, np.nan, dtype=np.float64), np.full(b_tot, np.nan, dtype=np.float64)

        linalg_dev = resolve_linalg_device(device)
        g_dev = torch.as_tensor(G_full, dtype=torch.float64, device=linalg_dev)
        if g_dev.ndim != 2 or g_dev.shape[0] != g_dev.shape[1]:
            raise ValueError(f"G_full must be 2D square [N, N], got {tuple(g_dev.shape)}")

        r_out = np.empty(b_tot, dtype=np.float64)
        e_out = np.empty(b_tot, dtype=np.float64)
        chunk = max(1, int(batch_chunk))
        for s in range(0, b_tot, chunk):
            e = min(b_tot, s + chunk)
            idx_c = idx_t[s:e].to(device=linalg_dev)
            g_sub = g_dev[idx_c.unsqueeze(2), idx_c.unsqueeze(1)]  # [chunk, m, m]
            if double_center:
                g_sub = (
                    g_sub
                    - g_sub.mean(dim=-1, keepdim=True)
                    - g_sub.mean(dim=-2, keepdim=True)
                    + g_sub.mean(dim=(-2, -1), keepdim=True)
                )
            g_sub = 0.5 * (g_sub + g_sub.transpose(-1, -2))
            r_t, e_t = _r_eff_and_e8_from_sym_gram_fp64(g_sub)
            r_out[s:e] = r_t.detach().cpu().numpy()
            e_out[s:e] = e_t.detach().cpu().numpy()
        return r_out, e_out


def exact_permutation_diff_p(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    max_comb: int = 50000,
    n_mc: int = 20000,
    seed: Any = "exact_perm",
) -> dict[str, Any]:
    """Exact two-sided difference-in-means permutation test (falls back to MC if comb > max_comb)."""
    a = np.asarray([float(v) for v in x if math.isfinite(float(v))], dtype=np.float64)
    b = np.asarray([float(v) for v in y if math.isfinite(float(v))], dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return {"available": False, "n_x": int(a.size), "n_y": int(b.size)}
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n1 = int(a.size)
    n2 = int(b.size)
    n_tot = n1 + n2
    n_comb = math.comb(n_tot, n1)
    if n_comb <= max_comb:
        tot_sum = float(pooled.sum())
        extreme = 0
        for idx in itertools.combinations(range(n_tot), n1):
            s1 = float(pooled[list(idx)].sum())
            d = (s1 / n1) - ((tot_sum - s1) / n2)
            if abs(d) >= abs(obs) - 1e-12:
                extreme += 1
        p_val = float(extreme / n_comb)
        exact = True
    else:
        rng = np.random.default_rng(sha256_seed("perm_mc", seed, n1, n2))
        extreme = 0
        for _ in range(n_mc):
            p = rng.permutation(pooled)
            d = float(p[:n1].mean() - p[n1:].mean())
            if abs(d) >= abs(obs) - 1e-12:
                extreme += 1
        p_val = float((extreme + 1) / (n_mc + 1))
        exact = False
    return {
        "available": True,
        "mean_x": float(a.mean()),
        "mean_y": float(b.mean()),
        "diff": obs,
        "p_value": p_val,
        "exact": exact,
        "n_x": n1,
        "n_y": n2,
        "n_comb": int(n_comb),
    }


class V4RecipientRestoreHook:
    """E1.4 causal restoration hook supporting BOTH hidden-space (`||delta_a||_2`)
    AND write-space (`||W_down @ delta_a||_2`) exact iso-energy matching.

    Directly resolves Opus Audit Catch 1b / Makelov et al. (2311.17030): verifies whether
    native-neuron superiority holds when the residual-stream write norm ||W_down @ delta_a||_2
    is matched to <= 1e-5 relative error across `restore_native_k` and `restore_rot_q2pi_k`.
    """

    VALID_MODES = (
        "restore_native_k",
        "restore_rot_q2pi_k",
        "restore_random_k",
        "restore_no_key_k",
    )

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        k: int,
        positions: int | Sequence[int],
        target_acts_by_layer: Mapping[int, torch.Tensor],
        native_indices_by_layer: Mapping[int, torch.Tensor],
        rot_indices_by_layer: Mapping[int, torch.Tensor] | None = None,
        target_energy_by_layer: Mapping[int, torch.Tensor] | None = None,
        match_space: str = "write",
        seed: int = 0,
        fact_ids: Sequence[str] | None = None,
        kv_cache_safe: bool = True,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}")
        if match_space not in ("hidden", "write"):
            raise ValueError(f"match_space must be 'hidden' or 'write', got {match_space!r}")
        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers]
        self.mode = mode
        self.k = int(k)
        self.positions = positions
        self.target_acts_by_layer = {int(l): v.detach().float() for l, v in target_acts_by_layer.items()}
        self.native_indices_by_layer = {int(l): v.detach().long() for l, v in native_indices_by_layer.items()}
        self.rot_indices_by_layer = (
            {int(l): v.detach().long() for l, v in rot_indices_by_layer.items()}
            if rot_indices_by_layer is not None
            else {}
        )
        self.target_energy_by_layer = (
            {int(l): v.detach().float() for l, v in target_energy_by_layer.items()}
            if target_energy_by_layer is not None
            else {}
        )
        self.match_space = match_space
        self.seed = int(seed)
        self.fact_ids = list(fact_ids) if fact_ids is not None else None
        self.kv_cache_safe = bool(kv_cache_safe)

        self.recorded_hidden_energy_by_layer: dict[int, torch.Tensor] = {}
        self.recorded_write_energy_by_layer: dict[int, torch.Tensor] = {}
        self.recorded_realized_write_energy_by_layer: dict[int, torch.Tensor] = {}
        self._transforms: dict[tuple[int, int], FastOrthogonalTransform] = {}
        self._handles: list[Any] = []
        self._prefill_done_layers: set[int] = set()
        self._batch_shape: tuple[int, int] | None = None

    def _get_q2pi(self, layer_idx: int, d_act: int, device: torch.device) -> FastOrthogonalTransform:
        key = (layer_idx, d_act)
        tr = self._transforms.get(key)
        if tr is None:
            tr = make_q2pi_transform(layer_idx=layer_idx, d_act=d_act, seed=self.seed, device=device)
            self._transforms[key] = tr
        else:
            tr.to(device)
        return tr

    def _write_energy(self, layer_idx: int, delta_a: torch.Tensor) -> torch.Tensor:
        """Compute ||W_down @ delta_a||_2^2 in fp32 (multiplying post_ffn_norm gain if present)."""
        spec = self.adapter.get_layer(layer_idx)
        assert spec.dense_mlp is not None
        w_down = spec.dense_mlp.down_proj.weight.detach().to(device=delta_a.device, dtype=torch.float32)  # [d_B, d_act]
        write_vec = delta_a @ w_down.T  # [B, d_B]
        if spec.post_ffn_norm is not None:
            from studies.keygraft.lib.models import get_effective_rmsnorm_weight_fp32
            gamma, _, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
            write_vec = write_vec * gamma.to(device=delta_a.device, dtype=torch.float32)
        return (write_vec ** 2).sum(dim=-1)

    def _compute_delta(self, layer_idx: int, a_curr: torch.Tensor) -> torch.Tensor:
        b_sz, d_act = a_curr.shape
        device = a_curr.device
        a_tgt = self.target_acts_by_layer[layer_idx].to(device=device, dtype=torch.float32)
        if a_tgt.ndim == 1:
            a_tgt = a_tgt.unsqueeze(0).expand(b_sz, d_act)
        deficit = a_tgt - a_curr
        k_eff = min(self.k, d_act)

        nat_idx = self.native_indices_by_layer[layer_idx].to(device=device, dtype=torch.long)
        if nat_idx.ndim == 1:
            nat_idx = nat_idx[:k_eff].unsqueeze(0).expand(b_sz, -1)
        else:
            nat_idx = nat_idx[:, :k_eff]

        delta_native = torch.zeros_like(deficit)
        delta_native.scatter_(-1, nat_idx, deficit.gather(-1, nat_idx))
        nat_h_e = (delta_native ** 2).sum(dim=-1)
        nat_w_e = self._write_energy(layer_idx, delta_native)

        if self.mode in ("restore_native_k", "restore_no_key_k"):
            self.recorded_hidden_energy_by_layer[layer_idx] = nat_h_e.detach().cpu()
            self.recorded_write_energy_by_layer[layer_idx] = nat_w_e.detach().cpu()
            return delta_native

        if self.mode == "restore_rot_q2pi_k":
            tr = self._get_q2pi(layer_idx, d_act, device)
            d_rot = tr.forward(deficit)
            if layer_idx in self.rot_indices_by_layer:
                r_idx = self.rot_indices_by_layer[layer_idx].to(device=device, dtype=torch.long)
                if r_idx.ndim == 1:
                    r_idx = r_idx[:k_eff].unsqueeze(0).expand(b_sz, -1)
                else:
                    r_idx = r_idx[:, :k_eff]
            else:
                _, r_idx = torch.topk(d_rot.abs(), k=k_eff, dim=-1, largest=True, sorted=False)
            d_rot_masked = torch.zeros_like(d_rot)
            d_rot_masked.scatter_(-1, r_idx, d_rot.gather(-1, r_idx))
            delta_raw = tr.inverse(d_rot_masked)
        elif self.mode == "restore_random_k":
            if self.fact_ids is not None:
                rand_rows = []
                fb_rows = []
                for fid in self.fact_ids:
                    g = torch.Generator(device="cpu")
                    g.manual_seed(sha256_seed("v4_restore_random_k", layer_idx, d_act, k_eff, self.seed, fid))
                    rand_rows.append(torch.rand((d_act,), generator=g, dtype=torch.float32))
                    fb_rows.append(torch.randn((k_eff,), generator=g, dtype=torch.float32))
                rand_scores = torch.stack(rand_rows, dim=0).to(device)
                fb_randn = torch.stack(fb_rows, dim=0).to(device)
            else:
                g = torch.Generator(device="cpu")
                g.manual_seed(sha256_seed("v4_restore_random_k", layer_idx, d_act, k_eff, self.seed))
                rand_scores = torch.rand((b_sz, d_act), generator=g, dtype=torch.float32).to(device)
                fb_randn = torch.randn((b_sz, k_eff), generator=g, dtype=torch.float32).to(device)
            _, rand_idx = torch.topk(rand_scores, k=k_eff, dim=-1, largest=True, sorted=False)
            delta_raw = torch.zeros_like(deficit)
            delta_raw.scatter_(-1, rand_idx, deficit.gather(-1, rand_idx))
            raw_e = (delta_raw ** 2).sum(dim=-1)
            zero_rows = raw_e < 1e-24
            if zero_rows.any():
                fb_signs = torch.where(fb_randn >= 0.0, torch.ones_like(fb_randn), -torch.ones_like(fb_randn))
                fb = torch.zeros_like(deficit)
                fb.scatter_(-1, rand_idx, fb_signs)
                delta_raw = torch.where(zero_rows.unsqueeze(-1), fb, delta_raw)
        else:
            raise ValueError(f"Unhandled mode: {self.mode}")

        if layer_idx in self.target_energy_by_layer:
            tgt_e = self.target_energy_by_layer[layer_idx].to(device=device, dtype=torch.float32)
            if tgt_e.ndim == 0:
                tgt_e = tgt_e.expand(b_sz)
        else:
            tgt_e = nat_w_e if self.match_space == "write" else nat_h_e

        raw_e = self._write_energy(layer_idx, delta_raw) if self.match_space == "write" else (delta_raw ** 2).sum(dim=-1)
        raw_norm = torch.sqrt(raw_e.clamp_min(0.0))
        tgt_norm = torch.sqrt(tgt_e.clamp_min(0.0))
        scale = torch.where(raw_norm > 1e-8, tgt_norm / raw_norm.clamp_min(1e-8), torch.zeros_like(raw_norm))
        delta_matched = delta_raw * scale.unsqueeze(-1)

        self.recorded_hidden_energy_by_layer[layer_idx] = (delta_matched ** 2).sum(dim=-1).detach().cpu()
        self.recorded_write_energy_by_layer[layer_idx] = self._write_energy(layer_idx, delta_matched).detach().cpu()
        return delta_matched

    def reset(self) -> None:
        self._prefill_done_layers = set()
        self.recorded_hidden_energy_by_layer.clear()
        self.recorded_write_energy_by_layer.clear()
        self.recorded_realized_write_energy_by_layer.clear()

    def _resolve_pos_tensor(self, b_sz: int, seq_len: int, device: torch.device) -> torch.Tensor:
        pos_list = [int(self.positions)] * b_sz if isinstance(self.positions, int) else [int(p) for p in self.positions]
        resolved = [p if p >= 0 else seq_len + p for p in pos_list]
        for p in resolved:
            if not (0 <= p < seq_len):
                raise IndexError(f"V4RecipientRestoreHook position {p} out of bounds for seq_len={seq_len}")
        return torch.tensor(resolved, dtype=torch.long, device=device)

    def attach(self) -> "V4RecipientRestoreHook":
        if self._handles:
            raise RuntimeError("V4RecipientRestoreHook already attached")
        self.reset()
        try:
            for l in self.layers:
                spec = self.adapter.get_layer(l)
                if spec.dense_mlp is None:
                    raise ValueError(f"Layer {l} has no dense_mlp for V4RecipientRestoreHook")
                mlp = spec.dense_mlp

                def _make_pre_mlp(layer_idx: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if args and isinstance(args[0], torch.Tensor) and args[0].ndim == 3:
                            self._batch_shape = (int(args[0].shape[0]), int(args[0].shape[1]))
                    return _pre

                def _make_down_pre(layer_idx: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        if not args or not isinstance(args[0], torch.Tensor):
                            return args
                        a = args[0]
                        orig_dtype = a.dtype
                        if a.ndim == 3:
                            b_sz, seq_len, d_act = a.shape
                            if self.kv_cache_safe and seq_len == 1 and layer_idx in self._prefill_done_layers:
                                return args
                            pos_t = self._resolve_pos_tensor(b_sz, seq_len, a.device)
                            a_fp32 = a.float().clone()
                            b_idx = torch.arange(b_sz, device=a.device)
                            curr_rows = a_fp32[b_idx, pos_t]
                            delta = self._compute_delta(layer_idx, curr_rows)
                            new_rows_cast = (curr_rows + delta).to(orig_dtype)
                            realized_delta = new_rows_cast.float() - curr_rows.to(orig_dtype).float()
                            self.recorded_realized_write_energy_by_layer[layer_idx] = self._write_energy(
                                layer_idx, realized_delta
                            ).detach().cpu()
                            a_out = a.clone()
                            a_out[b_idx, pos_t] = new_rows_cast
                            self._prefill_done_layers.add(layer_idx)
                            return (a_out, *args[1:])
                        elif a.ndim == 2 and self._batch_shape is not None:
                            b_sz, seq_len = self._batch_shape
                            if a.shape[0] != b_sz * seq_len:
                                return args
                            if self.kv_cache_safe and seq_len == 1 and layer_idx in self._prefill_done_layers:
                                return args
                            pos_t = self._resolve_pos_tensor(b_sz, seq_len, a.device)
                            a3 = a.float().view(b_sz, seq_len, -1).clone()
                            b_idx = torch.arange(b_sz, device=a.device)
                            curr_rows = a3[b_idx, pos_t]
                            delta = self._compute_delta(layer_idx, curr_rows)
                            new_rows_cast = (curr_rows + delta).to(orig_dtype)
                            realized_delta = new_rows_cast.float() - curr_rows.to(orig_dtype).float()
                            self.recorded_realized_write_energy_by_layer[layer_idx] = self._write_energy(
                                layer_idx, realized_delta
                            ).detach().cpu()
                            a3_out = a.view(b_sz, seq_len, -1).clone()
                            a3_out[b_idx, pos_t] = new_rows_cast
                            self._prefill_done_layers.add(layer_idx)
                            return (a3_out.view_as(a), *args[1:])
                        return args
                    return _pre

                self._handles.append(mlp.register_forward_pre_hook(_make_pre_mlp(l)))
                self._handles.append(mlp.down_proj.register_forward_pre_hook(_make_down_pre(l)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "V4RecipientRestoreHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()
