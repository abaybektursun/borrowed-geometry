"""Wave-3 Track C: Workspace Dissociation — Exact J_KL High-Rank Sweep (v2).

Pre-registered companion mechanistic experiment (`studies/wave3_frontier/SPEC_WAVE3.md` Track C &
`THEORY_SYNTHESIS.md` H4), fixing EVERY Wave-2 Part B confound:

  1. Exact Softmax-Weighted KL Jacobian J_KL in fp32/fp64:
       J_KL = (diag(sqrt(p)) - sqrt(p) p^T) (dz / dh_l)
     Computed via exact full-vocab probability-weighted mean logit gradient g_mean (1 VJP),
     exact lumped tail bin j_tail (1 VJP, zero catastrophic cancellation), and chunked batched
     VJPs (`torch.autograd.grad(..., is_grads_batched=True)` under `SDPBackend.MATH`) over the
     top-m probability tokens (`--top-m-kl 256`, covering ~99.5%+ probability mass; plus a
     stratified `m=1024` per-item audit checking `m=256` vs `m=1024` Frobenius coverage!).
     Reports exact cumulative KL Jacobian sensitivity E_{J_KL}(k) alongside residual energy
     share E_delta(k) and Roy-Vetterli effective rank.

  2. High-Rank Global Multi-Prompt Jacobians up to k = 1024 (`k in {32, 128, 256, 512, 1024}`):
     Evaluated strictly from held-out neutral calibration passages (zero test leakage!):
       (a) `global_fisher_j_kl`: Expected KL Fisher matrix
             F_bar = E_c[ J_KL^(c)^T J_KL^(c) ] in R^{d_A x d_A} (full rank up to d_A=4096!),
           measuring BOTH calibration expected KL sensitivity AND exact out-of-sample test
           KL sensitivity captured on every B1 & B2 item.
       (b) `global_mb_jacobian`: Context-averaged fixed-vocab logit Jacobian matching
           Murphy & Brostow (arXiv:2611.33304 Eq. 1) across M=1025 top calibration vocabulary
           words (exact rank 1024).

  3. Full-Rank Procrustes on BOTH B1 and B2 (`n_fit >= 2,500`, `effective_rank >= 2,048`):
     Eliminates Wave-2's B1 rank-319 bottleneck completely by calibrating B1 across all 16
     PopQA `POOL_FIT` relations (`n_b1_fit=3000`, strictly disjoint from all test benchmarks)
     and B2 across `n_neutral_fit=3600` word-end aligned neutral tokens.

  4. Variance-Preserving Orthogonal Background Padding (`orth_pad`, rescale_factor == 1.0):
       delta_pad(k) = P_{J,k} P_{J,k}^T delta_A + beta_perp (I - P_{J,k} P_{J,k}^T) delta_{A,bg}
     Eliminates Wave-2's 14.6x-25x norm blowup completely: the J-space projection is NEVER
     rescaled (`signal_rescale_factor == 1.0`, `transfer_rescale_factor == 1.0`), while the
     unrelated calibration background component fills the orthogonal complement so
     `||delta_pad||_2 == ||delta_A||_2` identically. Also evaluates raw unrescaled remainders
     (`non_j_remainder_raw`, `rand_remainder_raw`), `orth_pad` remainders, `bg_null`, and
     `shuffled_r`.

  5. Exact fp32 Jacobian Precision & FP64-Rate-Aware SVD Routing:
     Donor Model A defaults to `float32` on >=48 GB GPUs (zero bf16 gradient truncation!)
     and routes all fp64 SVDs/eigendecompositions via `resolve_linalg_device("auto")` (CUDA on
     A100/H100/H200/B200; CPU with OPENBLAS_NUM_THREADS=8 on G4/Blackwell/L4/MPS/CPU).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn

from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device

configure_blas_threads(8)

from studies.keygraft.lib.align import (  # noqa: E402
    ProcrustesMap,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.cache import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.data import (  # noqa: E402
    ALL_RELATIONS,
    FactRecord,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
)
from studies.keygraft.lib.hooks import (  # noqa: E402
    ResidualCaptureHook,
    _ensure_adapter,
)
from studies.keygraft.lib.models import (  # noqa: E402
    ModelAdapter,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import sha256_seed  # noqa: E402
from studies.plato_babel.benchmarks_v2 import (  # noqa: E402
    assign_benign_hosts_v2,
    build_plato_babel_v2,
    select_disjoint_fit_records_v2,
)
from studies.plato_babel.run_plato_babel import evaluate_recipient_arm_eos_safe  # noqa: E402
from studies.rapid_probes.curated_relay_benchmarks import (  # noqa: E402
    RelayItem,
    build_benchmark2_same_first_token,
    build_fit_memo_prompt,
)
from studies.rapid_probes.probe_plato_relay import (  # noqa: E402
    EVAL_MAX_NEW_TOKENS,
    GuardedResidualKeySwapHook,
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _free_model_memory,
    _get_input_device,
    build_3shot_cloze_prompt_for_entity,
    fit_within_relation_shuffled_procrustes,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
    resolve_compute_device,
    resolve_model_dtype,
)
from studies.wave2_probes.probe_rosetta_basis import (  # noqa: E402
    NonVerbalItem,
    _capture_last_token_layer_states_batch,
    _capture_neutral_aligned_states_and_acts,
    align_word_end_tokens_across_tokenizers,
    assert_zero_corpus_overlap,
    build_24_concept_corpus,
    build_nonverbalized_state_corpus,
    build_synthetic_probe3_models,
    eval_probe_cv_on_transferred,
    evaluate_procrustes_calibration_diagnostics,
    fit_l2_logistic_probe_cv,
    load_neutral_calibration_corpus,
    transfer_component_matched_norm,
)


# ===========================================================================
# 1. Precision, Device & SDPA Context Helpers
# ===========================================================================


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integer list, got {raw!r}")
    return vals


def resolve_track_c_linalg_device(
    compute_device: torch.device | str,
    linalg_device_arg: str = "auto",
    *,
    dryrun_synthetic: bool = False,
) -> torch.device:
    """Route fp64 SVD/eigendecomposition via FP64-rate-aware `resolve_linalg_device`.

    Passes `"auto"` (NOT a resolved `"cuda"` device) so `v4_utils._has_fast_cuda_fp64()`
    routes A100/H100/H200/B200 -> CUDA and G4/Blackwell/L4/RTX/MPS/CPU -> CPU.
    """
    if dryrun_synthetic:
        return torch.device("cpu")
    arg = str(linalg_device_arg or "auto").strip().lower()
    if arg and arg != "auto":
        return torch.device(resolve_linalg_device(arg))
    c_dev = torch.device(compute_device)
    if c_dev.type != "cuda":
        return torch.device("cpu")
    return torch.device(resolve_linalg_device("auto"))


def resolve_donor_dtype(
    dtype_arg: str,
    device: torch.device,
    *,
    dryrun_synthetic: bool = False,
    fp32_vram_threshold_gb: float = 44.0,
) -> torch.dtype:
    """Resolve Donor Model A dtype, defaulting to pure `float32` on >=44 GB GPUs for exact fp32 VJPs."""
    if dryrun_synthetic or device.type == "cpu":
        return torch.float32
    raw = str(dtype_arg or "auto").strip().lower()
    if raw in ("fp32", "float32"):
        return torch.float32
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw == "auto":
        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = device.index if device.index is not None else 0
            vram_gb = float(torch.cuda.get_device_properties(dev_idx).total_memory) / (1024.0 ** 3)
            if vram_gb >= float(fp32_vram_threshold_gb):
                return torch.float32
            return torch.bfloat16
        return torch.float32
    return resolve_model_dtype(raw, device)


@contextlib.contextmanager
def _math_sdpa_context() -> Iterator[None]:
    """Force PyTorch math SDPA kernel so `is_grads_batched=True` (vmap) never fails on Flash/MemEff SDPA."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        sdpa_kernel = None  # type: ignore[assignment]
        SDPBackend = None  # type: ignore[assignment]

    if sdpa_kernel is not None and SDPBackend is not None:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    else:
        yield


@contextlib.contextmanager
def _no_autocast_context(device: torch.device) -> Iterator[None]:
    """Disable any ambient autocast so fp32 Jacobian arithmetic is never silently downgraded."""
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _roy_vetterli_effective_rank(weights_sq: torch.Tensor) -> float:
    """Compute Roy-Vetterli effective rank exp(H(p)) from nonnegative squared singular values."""
    w = weights_sq.detach().double().clamp_min(0.0)
    tot = float(w.sum().item())
    if not math.isfinite(tot) or tot <= 1e-30:
        return 0.0
    probs = w / tot
    nz = probs > max(1e-30, float(w.numel()) * 1e-15)
    p_nz = probs[nz]
    if p_nz.numel() == 0:
        return 0.0
    ent = float(-(p_nz * torch.log(p_nz)).sum().item())
    return float(math.exp(ent))


def _k_star_from_curve(curve: torch.Tensor, threshold: float) -> int | None:
    """Return 1-indexed smallest rank k where cumulative curve[k-1] >= threshold, or None."""
    if curve.numel() == 0:
        return None
    hits = torch.nonzero(curve >= float(threshold) - 1e-12, as_tuple=False)
    if hits.numel() == 0:
        return None
    return int(hits[0].item()) + 1


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Inf floats before writing JSON/JSONL artifacts."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{idx}]")


# ===========================================================================
# 2. Exact Softmax-Weighted KL Jacobian J_KL & Batched VJP Engine
# ===========================================================================


def _vjp_rows_chunked(
    outputs_1d: torch.Tensor,
    h_leaf: torch.Tensor,
    *,
    tgt_p: int,
    chunk_size: int = 32,
    retain_graph_after: bool = False,
    use_batched: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Compute exact rows d(outputs_1d[i]) / d(h_leaf[0, tgt_p]) in fp32 via chunked batched VJP.

    Returns `(grads_fp32_cpu [m, d_A], used_batched_flag)`.
    """
    if outputs_1d.ndim != 1:
        raise ValueError(f"Expected 1D outputs tensor, got shape {tuple(outputs_1d.shape)}")
    m_eff = int(outputs_1d.shape[0])
    if m_eff < 1:
        raise ValueError("outputs_1d must be non-empty")
    c_sz = max(1, int(chunk_size))

    rows_out: list[torch.Tensor] = []
    used_batched_actual = bool(use_batched)

    for s in range(0, m_eff, c_sz):
        e = min(m_eff, s + c_sz)
        c = e - s
        retain_chunk = bool(retain_graph_after or (e < m_eff))
        chunk_vals = outputs_1d[s:e]

        if used_batched_actual and c > 1:
            eye_c = torch.eye(c, device=chunk_vals.device, dtype=chunk_vals.dtype)
            try:
                # Always pass retain_graph=True on the batched attempt so if vmap raises partway
                # on the final chunk (`e == m_eff`), the graph remains intact for the sequential fallback.
                # Callers release `logits`/`h_leaf` immediately after `_vjp_rows_chunked` returns.
                g_batched = torch.autograd.grad(
                    chunk_vals,
                    h_leaf,
                    grad_outputs=eye_c,
                    retain_graph=True,
                    allow_unused=False,
                    is_grads_batched=True,
                )[0]
                # g_batched shape: [c, 1, T, d_A] -> [c, d_A] in fp32 on CPU
                rows_out.append(g_batched[:, 0, tgt_p, :].detach().to(dtype=torch.float32, device="cpu"))
                continue
            except (NotImplementedError, RuntimeError) as exc:
                msg = str(exc).lower()
                if ("batching rule" in msg) or ("vmap" in msg) or isinstance(exc, NotImplementedError):
                    print(
                        f"  [J_KL VJP Warning] is_grads_batched=True unsupported by module ({exc}); "
                        "falling back to sequential loop-of-backward.",
                        flush=True,
                    )
                    used_batched_actual = False
                else:
                    raise

        # Exact loop-of-backward path (used when c==1, use_batched=False, or explicit vmap fallback)
        for i in range(c):
            retain_i = bool(retain_chunk or (i < c - 1))
            g_i = torch.autograd.grad(
                chunk_vals[i],
                h_leaf,
                retain_graph=retain_i,
                allow_unused=False,
            )[0]
            rows_out.append(g_i[0, tgt_p].detach().to(dtype=torch.float32, device="cpu").unsqueeze(0))

    return torch.cat(rows_out, dim=0), used_batched_actual


def compute_exact_j_kl_subspace(
    model: nn.Module | ModelAdapter,
    input_ids: torch.Tensor,
    layer_idx: int,
    *,
    target_pos: int = -1,
    ans_pos: int = -1,
    top_m_kl: int = 256,
    max_k: int = 256,
    chunk_size: int = 32,
    use_batched_vjp: bool = True,
    include_tail_bin: bool = True,
    linalg_device: torch.device | str = "cpu",
    return_j_kl_matrix: bool = False,
    eval_global_subspaces: Mapping[str, tuple[torch.Tensor, Sequence[int]]] | None = None,
) -> dict[str, Any]:
    """Compute exact softmax-weighted KL Jacobian J_KL and its fp64 SVD right singular subspace P_J.

    Mathematical definition:
        J_KL = (diag(sqrt(p)) - sqrt(p) p^T) (dz / dh_l) in R^{V x d_A}
    satisfying D_KL(p(h) || p(h + eps)) = 0.5 * ||J_KL eps||_2^2 + O(||eps||^3).

    Implementation:
      - Exact full-vocab probability-weighted mean logit gradient g_mean = grad(sum_j p_j z_j) (1 VJP).
      - Exact top-m_eff logit gradients G_m via chunked batched VJP (`is_grads_batched=True`).
      - Optional exact lumped tail row j_tail = grad(sum_{j not in top_m} (p_j / sqrt(p_tail)) z_j)
        - sqrt(p_tail) g_mean (1 VJP, zero catastrophic cancellation) when p_tail >= 1e-12 & m_eff < V,
        yielding the exact KL Jacobian of the (m_eff + 1)-outcome coarsened distribution.
      - Exact fp64 SVD on `linalg_device` (CPU or datacenter CUDA).
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    l_dev = torch.device(linalg_device)
    if l_dev.type == "mps":
        l_dev = torch.device("cpu")

    inp_2d = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    if inp_2d.ndim != 2 or inp_2d.shape[0] != 1:
        raise ValueError(f"Expected single sequence [T] or [1, T], got {tuple(inp_2d.shape)}")
    inp_2d = inp_2d.to(device=in_dev, dtype=torch.long)
    seq_len = int(inp_2d.shape[1])
    tgt_p = int(target_pos) if int(target_pos) >= 0 else seq_len + int(target_pos)
    ans_p = int(ans_pos) if int(ans_pos) >= 0 else seq_len + int(ans_pos)
    if not (0 <= tgt_p < seq_len) or not (0 <= ans_p < seq_len):
        raise IndexError(f"target_pos={tgt_p}, ans_pos={ans_p} out of bounds for seq_len={seq_len}")

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in adapter.model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    was_training = adapter.model.training
    adapter.model.eval()
    h_leaf_box: list[torch.Tensor] = []
    spec = adapter.get_layer(int(layer_idx))

    def _reroot_layer_out(mod: nn.Module, inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        leaf = hs.detach().requires_grad_(True)
        h_leaf_box.append(leaf)
        if isinstance(out, tuple):
            return (leaf, *out[1:])
        return leaf

    handle = spec.layer.register_forward_hook(_reroot_layer_out)
    try:
        with torch.enable_grad(), _no_autocast_context(in_dev), _math_sdpa_context():
            out = _forward_with_optional_kwargs(adapter.model, inp_2d, use_cache=False)
            logits = _extract_logits_from_output(out)
            if not h_leaf_box:
                raise RuntimeError(f"Jacobian hook did not fire at layer {layer_idx}")
            h_leaf = h_leaf_box[0]
            # Strict fp32 logits & probabilities
            logits_ans = logits[0, ans_p].float()
            vocab_size = int(logits_ans.shape[0])
            m_eff = min(int(top_m_kl), vocab_size)
            if m_eff < 2:
                raise ValueError(f"Need at least 2 logits for J_KL, got m_eff={m_eff}, vocab_size={vocab_size}")

            # Exact fp64 softmax & full-vocab Shannon entropy
            logits_det64 = logits_ans.detach().double()
            log_probs64 = torch.log_softmax(logits_det64, dim=-1)
            probs64 = torch.exp(log_probs64)
            shannon_entropy = float((-(probs64 * log_probs64).sum()).clamp_min(0.0).item())
            perplexity = float(math.exp(min(shannon_entropy, 50.0)))

            top_vals, top_ids = torch.topk(logits_ans, k=m_eff, largest=True, sorted=True)
            top_ids_cpu = top_ids.detach().cpu()
            p_top64 = probs64.gather(0, top_ids).detach().cpu()
            prob_mass_covered = float(p_top64.sum().clamp(0.0, 1.0).item())
            p_tail = max(0.0, 1.0 - prob_mass_covered)
            has_tail = bool(include_tail_bin and (m_eff < vocab_size) and (p_tail >= 1e-12))

            # 1) Exact full-vocab probability-weighted mean logit gradient g_mean = (dz/dh)^T p (1 VJP)
            probs_fp32_dev = probs64.to(device=logits_ans.device, dtype=logits_ans.dtype)
            weighted_mean_logit = torch.dot(probs_fp32_dev, logits_ans)
            g_mean_fp32 = torch.autograd.grad(
                weighted_mean_logit,
                h_leaf,
                retain_graph=True,
                allow_unused=False,
            )[0][0, tgt_p].detach().to(dtype=torch.float32, device="cpu")

            # 2) Optional exact lumped tail-bin gradient (1 VJP, strictly nonnegative weights -> zero cancellation!)
            j_tail64: torch.Tensor | None = None
            if has_tail:
                tail_mask = torch.ones((vocab_size,), device=logits_ans.device, dtype=torch.bool)
                tail_mask.scatter_(0, top_ids, False)
                sqrt_p_tail = math.sqrt(p_tail)
                tail_weights = torch.where(
                    tail_mask,
                    probs64.to(device=logits_ans.device) / sqrt_p_tail,
                    torch.zeros_like(probs64, device=logits_ans.device),
                ).to(dtype=logits_ans.dtype)
                tail_lin = torch.dot(tail_weights, logits_ans)
                g_tail_scaled = torch.autograd.grad(
                    tail_lin,
                    h_leaf,
                    retain_graph=True,
                    allow_unused=False,
                )[0][0, tgt_p].detach().to(dtype=torch.float64, device="cpu")
                j_tail64 = g_tail_scaled - sqrt_p_tail * g_mean_fp32.double()

            # 3) Exact top-m_eff logit gradients G_m via chunked batched VJP
            G_m_fp32, used_batched_actual = _vjp_rows_chunked(
                top_vals,
                h_leaf,
                tgt_p=tgt_p,
                chunk_size=chunk_size,
                retain_graph_after=False,
                use_batched=use_batched_vjp,
            )

            h_target = h_leaf[0, tgt_p].detach().to(dtype=torch.float32, device="cpu")
            # Free autograd graph immediately
            del logits, out, h_leaf, top_vals, logits_ans, weighted_mean_logit

        # Assemble exact fp64 J_KL matrix: rows = sqrt(p_i) * (g_i - g_mean) [+ j_tail]
        G_m64 = G_m_fp32.double()
        g_mean64 = g_mean_fp32.double()
        sqrt_p_top64 = torch.sqrt(p_top64.clamp_min(0.0))

        # Common-shift energy fraction relative to raw probability-weighted logit Jacobian
        J_raw_weighted64 = sqrt_p_top64.unsqueeze(1) * G_m64
        J_kl_top64 = sqrt_p_top64.unsqueeze(1) * (G_m64 - g_mean64.unsqueeze(0))
        raw_weighted_e = float((J_raw_weighted64 * J_raw_weighted64).sum().item())
        centered_top_e = float((J_kl_top64 * J_kl_top64).sum().item())
        common_shift_energy_frac = max(0.0, min(1.0, 1.0 - (centered_top_e / max(raw_weighted_e, 1e-30))))

        if j_tail64 is not None:
            J_kl64 = torch.cat([J_kl_top64, j_tail64.unsqueeze(0)], dim=0)
            tail_e = float((j_tail64 * j_tail64).sum().item())
        else:
            J_kl64 = J_kl_top64
            tail_e = 0.0

        total_frob_sq = float((J_kl64 * J_kl64).sum().item())
        tail_bin_energy_frac = tail_e / max(total_frob_sq, 1e-30)

        # Optional immediate evaluation of out-of-sample global subspaces on this exact J_KL!
        global_oos_E_JKL: dict[str, dict[str, float]] = {}
        if eval_global_subspaces:
            for g_name, (p_glob, g_ks) in eval_global_subspaces.items():
                p_g64 = p_glob.detach().to(dtype=torch.float64, device=l_dev)
                proj = J_kl64.to(device=l_dev) @ p_g64  # [m(+1), k_max_glob]
                col_e = (proj * proj).sum(dim=0).cpu()
                cum_e = torch.cumsum(col_e, dim=0)
                by_k: dict[str, float] = {}
                for gk in g_ks:
                    gk_eff = min(int(gk), int(cum_e.shape[0]))
                    if total_frob_sq > 1e-30 and gk_eff >= 1:
                        by_k[f"k{int(gk)}"] = float(min(1.0, max(0.0, float(cum_e[gk_eff - 1].item()) / total_frob_sq)))
                    else:
                        by_k[f"k{int(gk)}"] = 0.0
                global_oos_E_JKL[str(g_name)] = by_k

        # Exact fp64 SVD on FP64-rate-aware linalg device
        _, s64_dev, vh64_dev = torch.linalg.svd(J_kl64.to(device=l_dev), full_matrices=False)
        s64 = s64_dev.detach().cpu()
        vh64 = vh64_dev.detach().cpu()

        d_model = int(h_target.shape[0])
        # Exact rank cap: drop the 1 exact-zero conservation mode whenever full probability mass
        # is represented (either via tail bin, m_eff == vocab_size, or p_tail < 1e-12).
        full_conservation = bool(has_tail or (m_eff >= vocab_size) or (p_tail < 1e-12))
        n_rows_j = int(J_kl64.shape[0])
        max_nonzero_rows = max(1, n_rows_j - 1) if full_conservation else n_rows_j
        rank_cap = min(d_model, int(vh64.shape[0]), max_nonzero_rows)
        s64_valid = s64[:rank_cap]
        s2_valid = s64_valid * s64_valid
        s2_tot = float(s2_valid.sum().item())
        degenerate_zero = not (math.isfinite(s2_tot) and s2_tot > 1e-30)
        if degenerate_zero:
            e_curve = torch.zeros((rank_cap,), dtype=torch.float64)
            j_eff_rank = 0.0
        else:
            e_curve = (torch.cumsum(s2_valid, dim=0) / s2_tot).clamp(0.0, 1.0)
            j_eff_rank = _roy_vetterli_effective_rank(s2_valid)

        k_eff = min(int(max_k), rank_cap)
        P_J = vh64[:k_eff, :].transpose(0, 1).float().contiguous()  # [d_A, k_eff]

        res: dict[str, Any] = {
            "P_J": P_J,
            "singular_values": s64_valid.float().contiguous(),
            "E_JKL_curve": e_curve.float().contiguous(),
            "h_target": h_target,
            "top1_logit_id": int(top_ids_cpu[0].item()),
            "top_logit_ids": [int(x) for x in top_ids_cpu[: min(32, m_eff)].tolist()],
            "m_eff": int(m_eff),
            "rank_cap": int(rank_cap),
            "has_tail_bin": bool(has_tail),
            "prob_mass_covered": float(prob_mass_covered),
            "p_tail": float(p_tail),
            "tail_bin_energy_frac": float(tail_bin_energy_frac),
            "shannon_entropy_nats": float(shannon_entropy),
            "effective_vocab_perplexity": float(perplexity),
            "j_kl_frob_sq": float(total_frob_sq),
            "j_kl_effective_rank": float(j_eff_rank),
            "common_shift_energy_frac": float(common_shift_energy_frac),
            "degenerate_zero_jacobian": bool(degenerate_zero),
            "used_batched_vjp": bool(used_batched_actual),
            "k_star_90": _k_star_from_curve(e_curve, 0.90),
            "k_star_95": _k_star_from_curve(e_curve, 0.95),
            "k_star_99": _k_star_from_curve(e_curve, 0.99),
            "global_oos_E_JKL": global_oos_E_JKL,
        }
        if return_j_kl_matrix:
            res["J_kl"] = J_kl64.float().contiguous()
        return res
    finally:
        handle.remove()
        for p, req in saved_req_grad:
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()


# ===========================================================================
# 3. Global Multi-Prompt Jacobians: Expected KL Fisher & Murphy-Brostow Eq. 1
# ===========================================================================


def _encode_truncated_cal_prompts(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_seq_len: int = 96,
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for txt in texts:
        ids = list(tokenizer(txt, add_special_tokens=True)["input_ids"])
        if len(ids) < 3:
            continue
        if len(ids) > int(max_seq_len):
            ids = ids[: int(max_seq_len)]
        out.append(torch.tensor(ids, dtype=torch.long))
    if not out:
        raise RuntimeError("No valid calibration sequences available for global Jacobian")
    return out


def compute_global_fisher_j_kl_subspace(
    model: nn.Module | ModelAdapter,
    tokenizer: Any,
    cal_texts: Sequence[str],
    layer_idx: int,
    *,
    top_m_kl: int = 256,
    max_k: int = 1024,
    chunk_size: int = 32,
    max_seq_len: int = 96,
    linalg_device: torch.device | str = "cpu",
    use_batched_vjp: bool = True,
) -> dict[str, Any]:
    """Compute exact global Expected KL Fisher subspace F_bar = E_c[J_KL^(c)^T J_KL^(c)] in fp64.

    Full-rank up to d_A (e.g. 4096) on strictly held-out neutral calibration passages, enabling
    exact high-rank sweeps k in {32, 128, 256, 512, 1024} with zero test leakage.
    """
    adapter = _ensure_adapter(model)
    l_dev = torch.device(linalg_device)
    if l_dev.type == "mps":
        l_dev = torch.device("cpu")

    cal_seqs = _encode_truncated_cal_prompts(tokenizer, cal_texts, max_seq_len=max_seq_len)
    f_bar: torch.Tensor | None = None
    prob_masses: list[float] = []
    used_batched_all = True

    for ids in cal_seqs:
        j_info = compute_exact_j_kl_subspace(
            adapter,
            ids,
            layer_idx=layer_idx,
            target_pos=-1,
            ans_pos=-1,
            top_m_kl=top_m_kl,
            max_k=1,  # only need J_kl matrix here
            chunk_size=chunk_size,
            use_batched_vjp=use_batched_vjp,
            include_tail_bin=True,
            linalg_device=l_dev,
            return_j_kl_matrix=True,
        )
        j_mat64 = j_info["J_kl"].to(dtype=torch.float64, device=l_dev)
        gram = j_mat64.transpose(0, 1) @ j_mat64  # [d_A, d_A]
        if f_bar is None:
            f_bar = gram
        else:
            f_bar = f_bar + gram
        prob_masses.append(float(j_info["prob_mass_covered"]))
        used_batched_all = used_batched_all and bool(j_info["used_batched_vjp"])

    assert f_bar is not None
    f_bar = f_bar / float(len(cal_seqs))
    f_bar = 0.5 * (f_bar + f_bar.transpose(0, 1))

    eigvals_asc, eigvecs_asc = torch.linalg.eigh(f_bar)
    eigvals = eigvals_asc.flip(dims=(0,)).clamp_min(0.0).detach().cpu()
    eigvecs = eigvecs_asc.flip(dims=(1,)).detach().cpu()

    d_a = int(eigvals.shape[0])
    tot_tr = float(eigvals.sum().item())
    if math.isfinite(tot_tr) and tot_tr > 1e-30:
        e_curve = (torch.cumsum(eigvals, dim=0) / tot_tr).clamp(0.0, 1.0)
        eff_rank = _roy_vetterli_effective_rank(eigvals)
    else:
        e_curve = torch.zeros((d_a,), dtype=torch.float64)
        eff_rank = 0.0

    k_eff = min(int(max_k), d_a)
    P_global = eigvecs[:, :k_eff].float().contiguous()
    return {
        "kind": "global_fisher_j_kl",
        "P_global": P_global,
        "eigenvalues": eigvals.float().contiguous(),
        "E_curve": e_curve.float().contiguous(),
        "n_cal_prompts": len(cal_seqs),
        "d_model": d_a,
        "rank": int((eigvals > max(1e-30, float(d_a) * 1e-12 * max(float(eigvals[0].item()), 1e-30))).sum().item()),
        "effective_rank": float(eff_rank),
        "trace_F_bar": float(tot_tr),
        "mean_cal_prob_mass_covered": float(np.mean(prob_masses)),
        "used_batched_vjp": bool(used_batched_all),
        "k_star_90": _k_star_from_curve(e_curve, 0.90),
        "k_star_95": _k_star_from_curve(e_curve, 0.95),
        "k_star_99": _k_star_from_curve(e_curve, 0.99),
    }


def compute_global_mb_jacobian_subspace(
    model: nn.Module | ModelAdapter,
    tokenizer: Any,
    cal_texts: Sequence[str],
    layer_idx: int,
    *,
    top_m_global: int = 1025,
    max_k: int = 1024,
    chunk_size: int = 32,
    max_seq_len: int = 96,
    linalg_device: torch.device | str = "cpu",
    use_batched_vjp: bool = True,
) -> dict[str, Any]:
    """Compute context-averaged fixed-vocab Jacobian J_bar matching Murphy & Brostow (2611.33304 Eq. 1).

    Step 1: Average next-token probabilities across calibration prompts and pick the fixed top-M
            vocabulary words (`M = min(top_m_global, vocab_size)`, default 1025 -> rank 1024).
    Step 2: Average exact probability-centered logit gradients `(dz_v^(c)/dh_l - g_mean^(c))`
            across calibration contexts for those M fixed vocabulary tokens, row-mean-center
            J_bar (guaranteeing exact softmax-shift invariance), and run fp64 SVD.
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    l_dev = torch.device(linalg_device)
    if l_dev.type == "mps":
        l_dev = torch.device("cpu")

    cal_seqs = _encode_truncated_cal_prompts(tokenizer, cal_texts, max_seq_len=max_seq_len)

    # Step 1: Select fixed top-M calibration vocabulary words via mean next-token probability
    was_training = adapter.model.training
    adapter.model.eval()
    mean_probs64: torch.Tensor | None = None
    with torch.no_grad(), _no_autocast_context(in_dev):
        for ids in cal_seqs:
            inp_2d = ids.unsqueeze(0).to(device=in_dev, dtype=torch.long)
            out = _forward_with_optional_kwargs(adapter.model, inp_2d, use_cache=False)
            logits_last = _extract_logits_from_output(out)[0, -1].detach().double().cpu()
            p64 = torch.softmax(logits_last, dim=-1)
            mean_probs64 = p64 if mean_probs64 is None else (mean_probs64 + p64)

    assert mean_probs64 is not None
    mean_probs64 = mean_probs64 / float(len(cal_seqs))
    vocab_size = int(mean_probs64.shape[0])
    m_eff = min(int(top_m_global), vocab_size)
    if m_eff < 2:
        raise ValueError(f"Need at least 2 vocabulary words for J_global, got {m_eff}")
    top_p_bar, top_vocab_ids_cpu = torch.topk(mean_probs64, k=m_eff, largest=True, sorted=True)
    vocab_mean_prob_mass = float(top_p_bar.sum().clamp(0.0, 1.0).item())
    top_vocab_ids_dev = top_vocab_ids_cpu.to(device=in_dev, dtype=torch.long)

    # Step 2: Context-average exact centered logit Jacobians on the fixed top-M vocabulary set
    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p in adapter.model.parameters():
        saved_req_grad.append((p, p.requires_grad))
        p.requires_grad_(False)

    h_leaf_box: list[torch.Tensor] = []
    spec = adapter.get_layer(int(layer_idx))

    def _reroot_layer_out(mod: nn.Module, inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        leaf = hs.detach().requires_grad_(True)
        h_leaf_box.append(leaf)
        if isinstance(out, tuple):
            return (leaf, *out[1:])
        return leaf

    handle = spec.layer.register_forward_hook(_reroot_layer_out)
    j_sum64: torch.Tensor | None = None
    used_batched_all = True
    try:
        for ids in cal_seqs:
            h_leaf_box.clear()
            inp_2d = ids.unsqueeze(0).to(device=in_dev, dtype=torch.long)
            tgt_p = int(inp_2d.shape[1]) - 1
            with torch.enable_grad(), _no_autocast_context(in_dev), _math_sdpa_context():
                out = _forward_with_optional_kwargs(adapter.model, inp_2d, use_cache=False)
                logits = _extract_logits_from_output(out)
                if not h_leaf_box:
                    raise RuntimeError(f"Global MB Jacobian hook did not fire at layer {layer_idx}")
                h_leaf = h_leaf_box[0]
                logits_ans = logits[0, tgt_p].float()
                probs_c = torch.softmax(logits_ans.detach().double(), dim=-1).to(
                    device=logits_ans.device, dtype=logits_ans.dtype
                )
                g_mean_c = torch.autograd.grad(
                    torch.dot(probs_c, logits_ans),
                    h_leaf,
                    retain_graph=True,
                    allow_unused=False,
                )[0][0, tgt_p].detach().to(dtype=torch.float64, device="cpu")

                sel_logits = logits_ans.index_select(0, top_vocab_ids_dev)
                G_c_fp32, used_b = _vjp_rows_chunked(
                    sel_logits,
                    h_leaf,
                    tgt_p=tgt_p,
                    chunk_size=chunk_size,
                    retain_graph_after=False,
                    use_batched=use_batched_vjp,
                )
                used_batched_all = used_batched_all and bool(used_b)
                del logits, out, h_leaf, logits_ans, sel_logits

            J_c64 = G_c_fp32.double() - g_mean_c.unsqueeze(0)
            j_sum64 = J_c64 if j_sum64 is None else (j_sum64 + J_c64)
    finally:
        handle.remove()
        for p, req in saved_req_grad:
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()

    assert j_sum64 is not None
    J_bar64 = j_sum64 / float(len(cal_seqs))
    # Row-mean-center J_bar so common shift direction is strictly eliminated (exact rank <= m_eff - 1)
    J_bar_centered64 = J_bar64 - J_bar64.mean(dim=0, keepdim=True)
    _, s64_dev, vh64_dev = torch.linalg.svd(J_bar_centered64.to(device=l_dev), full_matrices=False)
    s64 = s64_dev.detach().cpu()
    vh64 = vh64_dev.detach().cpu()

    d_a = int(vh64.shape[1])
    rank_cap = min(d_a, int(vh64.shape[0]), max(1, m_eff - 1))
    s64_valid = s64[:rank_cap]
    sv_top = float(s64_valid[0].item()) if s64_valid.numel() > 0 else 0.0
    numerical_rank = (
        int((s64_valid > (1e-6 * sv_top)).sum().item()) if (math.isfinite(sv_top) and sv_top > 1e-30) else 0
    )
    s2_valid = s64_valid * s64_valid
    s2_tot = float(s2_valid.sum().item())
    if math.isfinite(s2_tot) and s2_tot > 1e-30:
        e_curve = (torch.cumsum(s2_valid, dim=0) / s2_tot).clamp(0.0, 1.0)
        eff_rank = _roy_vetterli_effective_rank(s2_valid)
    else:
        e_curve = torch.zeros((rank_cap,), dtype=torch.float64)
        eff_rank = 0.0

    k_eff = min(int(max_k), rank_cap)
    P_global = vh64[:k_eff, :].transpose(0, 1).float().contiguous()
    return {
        "kind": "global_mb_jacobian",
        "P_global": P_global,
        "singular_values": s64_valid.float().contiguous(),
        "E_curve": e_curve.float().contiguous(),
        "n_cal_prompts": len(cal_seqs),
        "m_vocab_words": int(m_eff),
        "d_model": d_a,
        "rank": int(rank_cap),
        "numerical_rank": int(numerical_rank),
        "effective_rank": float(eff_rank),
        "vocab_mean_prob_mass_covered": float(vocab_mean_prob_mass),
        "used_batched_vjp": bool(used_batched_all),
        "k_star_90": _k_star_from_curve(e_curve, 0.90),
        "k_star_95": _k_star_from_curve(e_curve, 0.95),
        "k_star_99": _k_star_from_curve(e_curve, 0.99),
    }


# ===========================================================================
# 4. Variance-Preserving Orthogonal Background Padding (`orth_pad`)
# ===========================================================================


def apply_orth_background_padding(
    delta_a: torch.Tensor,
    P_k: torch.Tensor,
    delta_bg: torch.Tensor,
    *,
    match_complement_norm: bool = True,
) -> dict[str, Any]:
    """Variance-preserving orthogonal background padding with ZERO signal rescaling.

    Computes:
        delta_par  = P_k P_k^T delta_a               (NEVER rescaled: signal_rescale == 1.0!)
        bg_perp    = (I - P_k P_k^T) delta_bg        (strictly orthogonal to P_k & delta_par!)
        delta_pad  = delta_par + beta * bg_perp

    When `match_complement_norm=True` (default), `beta = ||(I - P_k P_k^T) delta_a||_2 / ||bg_perp||_2`
    (~1.0 for real donor background states), guaranteeing BOTH:
      1. `P_k^T delta_pad == P_k^T delta_a` (unamplified 1.0x signal inside P_k), AND
      2. `||delta_pad||_2 == ||delta_a||_2` identically (unit norm preservation, transfer rescale == 1.0!).
    """
    d_a64 = delta_a.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    d_bg64 = delta_bg.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    p64 = P_k.detach().to(dtype=torch.float64, device="cpu")
    if p64.ndim != 2 or p64.shape[0] != d_a64.shape[0]:
        raise ValueError(f"P_k shape {tuple(p64.shape)} incompatible with delta_a {tuple(d_a64.shape)}")

    d_dim, k_dim = int(p64.shape[0]), int(p64.shape[1])
    full_span = k_dim >= d_dim

    coords_sig = p64.transpose(0, 1) @ d_a64
    delta_par64 = d_a64.clone() if full_span else (p64 @ coords_sig)
    delta_perp_true64 = torch.zeros_like(d_a64) if full_span else (d_a64 - delta_par64)

    n_full = float(torch.linalg.norm(d_a64).item())
    n_bg = float(torch.linalg.norm(d_bg64).item())
    n_par = float(torch.linalg.norm(delta_par64).item())
    n_perp_true = float(torch.linalg.norm(delta_perp_true64).item())

    if full_span or n_perp_true <= max(1e-12, 1e-7 * n_full):
        delta_perp_true64 = torch.zeros_like(d_a64)
        n_perp_true = 0.0
        bg_perp64 = torch.zeros_like(d_a64)
        n_bg_perp = 0.0
    else:
        # Two-pass orthogonal projection in fp64 eliminates fp32 subspace drift completely
        bg_perp64 = d_bg64 - p64 @ (p64.transpose(0, 1) @ d_bg64)
        bg_perp64 = bg_perp64 - p64 @ (p64.transpose(0, 1) @ bg_perp64)
        n_bg_perp = float(torch.linalg.norm(bg_perp64).item())

    if match_complement_norm:
        if n_bg_perp > max(1e-12, 1e-7 * n_bg) and n_perp_true > 0.0:
            bg_scale = n_perp_true / n_bg_perp
            bg_pad64 = bg_perp64 * bg_scale
        else:
            bg_scale = 0.0
            bg_pad64 = torch.zeros_like(d_a64)
    else:
        bg_scale = 1.0 if n_bg_perp > max(1e-12, 1e-7 * n_bg) else 0.0
        bg_pad64 = bg_perp64 if bg_scale > 0.0 else torch.zeros_like(d_a64)

    delta_pad64 = delta_par64 + bg_pad64
    delta_pad = delta_pad64.float()
    delta_par = delta_par64.float()
    delta_perp_true = delta_perp_true64.float()
    bg_pad = bg_pad64.float()

    n_pad = float(torch.linalg.norm(delta_pad).item())
    n_bg_pad = float(torch.linalg.norm(bg_pad).item())
    n_par_f = float(torch.linalg.norm(delta_par).item())
    orth_cos = (
        abs(float(torch.dot(delta_par, bg_pad).item())) / max(n_par_f * n_bg_pad, 1e-12)
        if (n_par_f > 1e-12 and n_bg_pad > 1e-12)
        else 0.0
    )
    proj_err = float(
        torch.linalg.norm((p64.transpose(0, 1) @ delta_pad.double()) - coords_sig).item()
    )
    norm_ratio = (n_pad / n_full) if n_full > 1e-12 else 1.0

    return {
        "delta_pad": delta_pad,
        "delta_par": delta_par,
        "delta_perp_true": delta_perp_true,
        "bg_pad": bg_pad,
        "signal_rescale_factor": 1.0,
        "bg_pad_scale": float(bg_scale),
        "norm_full": n_full,
        "norm_par": n_par,
        "norm_perp_true": n_perp_true,
        "norm_pad": n_pad,
        "norm_ratio_vs_full": float(norm_ratio),
        "orth_cos": float(orth_cos),
        "proj_preservation_err": float(proj_err),
    }


def decompose_subspace_orth_pad(
    h_A: torch.Tensor,
    mu_A: torch.Tensor,
    P_sub: torch.Tensor,
    k: int,
    delta_bg: torch.Tensor,
    *,
    seed: int | str | Sequence[Any] = 0,
    include_random: bool = True,
    match_complement_norm: bool = True,
) -> dict[str, Any]:
    """Decompose centered residual `delta_A = h_A - mu_A` with exact orth_pad + raw remainder splits."""
    delta = (h_A.detach().float().cpu() - mu_A.detach().float().cpu()).reshape(-1)
    d_a = int(delta.shape[0])
    k_eff = min(int(k), int(P_sub.shape[1]), d_a)
    if k_eff < 1:
        raise ValueError(f"Invalid k={k} for P_sub shape {tuple(P_sub.shape)}")

    p_k = P_sub[:, :k_eff].detach().float().cpu()
    j_pad = apply_orth_background_padding(
        delta, p_k, delta_bg, match_complement_norm=match_complement_norm
    )
    delta_j_par = j_pad["delta_par"]
    delta_non_j_raw = j_pad["delta_perp_true"]

    # Bonus diagnostic: non_j_remainder_orth_pad replaces ONLY the deleted k-D J-space with matched bg!
    bg_vec = delta_bg.detach().float().cpu().reshape(-1)
    bg_in_j = p_k @ (p_k.transpose(0, 1) @ bg_vec)
    n_bg_in_j = float(torch.linalg.norm(bg_in_j).item())
    n_j_par = float(j_pad["norm_par"])
    if match_complement_norm and n_bg_in_j > 1e-12 and n_j_par > 1e-12:
        bg_in_j_pad = bg_in_j * (n_j_par / n_bg_in_j)
    elif not match_complement_norm:
        bg_in_j_pad = bg_in_j
    else:
        bg_in_j_pad = torch.zeros_like(delta)
    delta_non_j_orth_pad = delta_non_j_raw + bg_in_j_pad

    norm_full = float(j_pad["norm_full"])
    e_full = max(norm_full * norm_full, 1e-24)
    j_energy_frac = (n_j_par * n_j_par) / e_full
    non_j_energy_frac = (float(j_pad["norm_perp_true"]) ** 2) / e_full
    recon_err = float(torch.linalg.norm((delta_j_par + delta_non_j_raw) - delta).item())
    split_orth_cos = (
        abs(float(torch.dot(delta_j_par, delta_non_j_raw).item()))
        / max(n_j_par * float(j_pad["norm_perp_true"]), 1e-12)
        if (n_j_par > 1e-12 and float(j_pad["norm_perp_true"]) > 1e-12)
        else 0.0
    )

    out: dict[str, Any] = {
        "k_requested": int(k),
        "k_eff": int(k_eff),
        "delta_full": delta,
        "delta_j_orth_pad": j_pad["delta_pad"],
        "delta_non_j_raw": delta_non_j_raw,
        "delta_non_j_orth_pad": delta_non_j_orth_pad,
        "j_energy_frac": float(j_energy_frac),
        "non_j_energy_frac": float(non_j_energy_frac),
        "recon_err": float(recon_err),
        "split_orth_cos": float(split_orth_cos),
        "orth_pad_orth_cos": float(j_pad["orth_cos"]),
        "orth_pad_proj_err": float(j_pad["proj_preservation_err"]),
        "orth_pad_norm_ratio": float(j_pad["norm_ratio_vs_full"]),
        "orth_pad_bg_scale": float(j_pad["bg_pad_scale"]),
        "signal_rescale_factor": 1.0,
    }

    if include_random:
        p_rand = sample_haar_orthogonal(d_a, k_eff, seed=("j_sweep_v2_rand", k_eff, seed), device="cpu")
        r_pad = apply_orth_background_padding(
            delta, p_rand, delta_bg, match_complement_norm=match_complement_norm
        )
        out["delta_rand_k_orth_pad"] = r_pad["delta_pad"]
        out["delta_rand_rem_raw"] = r_pad["delta_perp_true"]
        out["rand_energy_frac"] = float((float(r_pad["norm_par"]) ** 2) / e_full)
        out["rand_orth_pad_norm_ratio"] = float(r_pad["norm_ratio_vs_full"])
        out["rand_orth_pad_bg_scale"] = float(r_pad["bg_pad_scale"])

    return out


# ===========================================================================
# 5. Full-Rank B1 Fit Pool Builder (ALL 16 PopQA Relations, n_fit >= 2,500)
# ===========================================================================


def build_track_c_b1_items_and_fit_pool(
    *,
    dryrun_synthetic: bool = False,
    n_test: int = 80,
    n_fit: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build B1 2-hop test items + full-rank validated PopQA POOL_FIT records (`n_fit >= 2,500`).

    Uses all 16 PopQA relations (`ALL_RELATIONS`) so `n_fit >= 2,500` (`effective_rank >= 2,048`)
    is guaranteed while preserving 100% zero overlap against Bench2, Babel-v2, and all anchors.
    Pre-validates 3-shot cloze exemplar availability for every fit record up front.
    """
    babel_all = build_plato_babel_v2()
    sft_all = build_benchmark2_same_first_token()

    if dryrun_synthetic:
        all_records = make_synthetic_popqa_fixture(n_per_relation=30)
        n_half = max(2, int(n_test) // 2)
        test_items = list(sft_all[:n_half]) + list(babel_all[: max(0, int(n_test) - n_half)])
        cand_records, fit_stats = select_disjoint_fit_records_v2(
            all_records,
            val_items=[],
            bench2_items=sft_all,
            babel_v2_items=babel_all,
            n_fit=min(int(n_fit) + 32, len(all_records)),
            relations=ALL_RELATIONS,
            seed=seed,
        )
    else:
        all_records = load_popqa_16_cloze(split_name="test", drop_surface_leakage=True)
        n_sft = min(len(sft_all), int(n_test) // 2)
        n_bab = max(0, int(n_test) - n_sft)
        by_lang: dict[str, list[RelayItem]] = defaultdict(list)
        for it in babel_all:
            by_lang[str(it.language)].append(it)
        bab_sel: list[RelayItem] = []
        lang_keys = sorted(by_lang.keys())
        idx_per_lang = {lg: 0 for lg in lang_keys}
        while len(bab_sel) < n_bab:
            progressed = False
            for lg in lang_keys:
                if len(bab_sel) >= n_bab:
                    break
                cur_i = idx_per_lang[lg]
                if cur_i < len(by_lang[lg]):
                    bab_sel.append(by_lang[lg][cur_i])
                    idx_per_lang[lg] += 1
                    progressed = True
            if not progressed:
                break
        test_items = list(sft_all[:n_sft]) + bab_sel
        cand_records, fit_stats = select_disjoint_fit_records_v2(
            all_records,
            val_items=[],
            bench2_items=sft_all,
            babel_v2_items=babel_all,
            n_fit=int(n_fit) + 250,
            relations=ALL_RELATIONS,
            seed=seed,
        )

    # Pre-validate 3-shot cloze exemplar availability for every fit record BEFORE loading GPUs!
    cand_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in cand_records:
        cand_by_rel[rec.relation].append(rec)

    validated_records: list[FactRecord] = []
    skipped_low_exemplar = 0
    for idx_r, rec in enumerate(cand_records):
        if len(validated_records) >= int(n_fit):
            break
        if len(cand_by_rel[rec.relation]) < 4:
            skipped_low_exemplar += 1
            continue
        try:
            build_3shot_cloze_prompt_for_entity(
                rec.relation,
                rec.subj,
                cand_by_rel,
                forbidden_answers=rec.possible_answers,
                forbidden_subjects=[rec.subj],
                seed_tag=f"track_c_b1_preval_{idx_r}",
            )
            validated_records.append(rec)
        except ValueError:
            skipped_low_exemplar += 1

    # Fixed-point verification so every retained record succeeds strictly using `final_records` as its pool
    final_records = list(validated_records)
    while True:
        val_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
        for rec in final_records:
            val_by_rel[rec.relation].append(rec)
        kept: list[FactRecord] = []
        dropped = 0
        for idx_r, rec in enumerate(final_records):
            try:
                build_3shot_cloze_prompt_for_entity(
                    rec.relation,
                    rec.subj,
                    val_by_rel,
                    forbidden_answers=rec.possible_answers,
                    forbidden_subjects=[rec.subj],
                    seed_tag=f"track_c_b1_fit_{idx_r}",
                )
                kept.append(rec)
            except ValueError:
                dropped += 1
                skipped_low_exemplar += 1
        final_records = kept
        if dropped == 0:
            break

    if (not dryrun_synthetic) and len(final_records) < min(2500, int(n_fit)):
        raise RuntimeError(
            f"Full-rank Track C B1 requires >= {min(2500, int(n_fit))} validated PopQA POOL_FIT records, "
            f"got {len(final_records)} (candidates={len(cand_records)}, skipped={skipped_low_exemplar})."
        )

    fit_stats = dict(fit_stats)
    fit_stats["n_fit_requested"] = int(n_fit)
    fit_stats["n_fit_validated"] = len(final_records)
    fit_stats["n_fit_skipped_low_exemplar"] = int(skipped_low_exemplar)
    fit_stats["n_relations_used"] = len({r.relation for r in final_records})

    return {
        "test_items": test_items,
        "fit_records": final_records,
        "fit_stats": fit_stats,
    }


# ===========================================================================
# 6. Stage 1 (Donor Model A): Full-Rank Fit States + Exact J_KL & J_global
# ===========================================================================


def _select_global_cal_texts(
    neutral_passages: Sequence[str],
    n_select: int,
    *,
    seed: int,
    tag: str,
) -> list[str]:
    rng = np.random.default_rng(sha256_seed("track_c_global_cal", tag, seed, len(neutral_passages)))
    order = rng.permutation(len(neutral_passages)).tolist()
    k = min(int(n_select), len(order))
    return [str(neutral_passages[i]) for i in order[:k]]


def _summarize_per_item_j_kl_spectrum(
    jac_list: Sequence[Mapping[str, Any]],
    k_per_item: Sequence[int],
    k_global: Sequence[int],
) -> dict[str, Any]:
    if not jac_list:
        return {"n_items": 0}
    prob_masses = [float(j["prob_mass_covered"]) for j in jac_list]
    p_tails = [float(j["p_tail"]) for j in jac_list]
    tail_fracs = [float(j["tail_bin_energy_frac"]) for j in jac_list]
    entropies = [float(j["shannon_entropy_nats"]) for j in jac_list]
    perps = [float(j["effective_vocab_perplexity"]) for j in jac_list]
    eff_ranks = [float(j["j_kl_effective_rank"]) for j in jac_list]
    shift_fracs = [float(j["common_shift_energy_frac"]) for j in jac_list]
    k90s = [int(j["k_star_90"]) for j in jac_list if j.get("k_star_90") is not None]
    k95s = [int(j["k_star_95"]) for j in jac_list if j.get("k_star_95") is not None]
    k99s = [int(j["k_star_99"]) for j in jac_list if j.get("k_star_99") is not None]

    e_jkl_by_k: dict[str, dict[str, float]] = {}
    for k in k_per_item:
        vals: list[float] = []
        for j in jac_list:
            curve = j["E_JKL_curve"]
            idx = min(int(k), int(curve.shape[0])) - 1
            vals.append(float(curve[idx].item()) if idx >= 0 else 0.0)
        e_jkl_by_k[f"k{int(k)}"] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "p10": float(np.percentile(vals, 10)),
        }

    # Aggregate out-of-sample global subspace KL sensitivity captured across test items
    global_oos_agg: dict[str, dict[str, float]] = {}
    first_oos = jac_list[0].get("global_oos_E_JKL", {})
    for g_name in first_oos.keys():
        global_oos_agg[g_name] = {}
        for gk in k_global:
            kk = f"k{int(gk)}"
            g_vals = [float(j["global_oos_E_JKL"][g_name][kk]) for j in jac_list if g_name in j.get("global_oos_E_JKL", {})]
            global_oos_agg[g_name][kk] = float(np.mean(g_vals)) if g_vals else 0.0

    return {
        "n_items": len(jac_list),
        "mean_prob_mass_covered": float(np.mean(prob_masses)),
        "median_prob_mass_covered": float(np.median(prob_masses)),
        "min_prob_mass_covered": float(np.min(prob_masses)),
        "mean_p_tail": float(np.mean(p_tails)),
        "mean_tail_bin_energy_frac": float(np.mean(tail_fracs)),
        "mean_shannon_entropy_nats": float(np.mean(entropies)),
        "mean_effective_vocab_perplexity": float(np.mean(perps)),
        "mean_j_kl_effective_rank": float(np.mean(eff_ranks)),
        "mean_common_shift_energy_frac": float(np.mean(shift_fracs)),
        "used_batched_vjp_all": all(bool(j["used_batched_vjp"]) for j in jac_list),
        "n_degenerate_zero_jacobian": sum(1 for j in jac_list if bool(j["degenerate_zero_jacobian"])),
        "mean_k_star_90": float(np.mean(k90s)) if k90s else None,
        "median_k_star_90": float(np.median(k90s)) if k90s else None,
        "mean_k_star_95": float(np.mean(k95s)) if k95s else None,
        "mean_k_star_99": float(np.mean(k99s)) if k99s else None,
        "E_JKL_by_k": e_jkl_by_k,
        "global_oos_E_JKL_captured": global_oos_agg,
    }


def run_track_c_donor_stage(
    model_a: nn.Module,
    tok_a: Any,
    *,
    b1_data: Mapping[str, Any],
    nonverbal_items: Sequence[NonVerbalItem],
    neutral_passages: Sequence[str],
    neutral_align_ab: Mapping[str, Any],
    layers_a: Sequence[int],
    k_per_item: Sequence[int],
    k_global: Sequence[int],
    top_m_kl: int = 256,
    top_m_global: int = 1025,
    chunk_size: int = 32,
    n_global_fisher_cal: int = 32,
    n_global_mb_cal: int = 16,
    n_per_item_1024_audit: int = 12,
    batch_size: int = 16,
    linalg_device: torch.device | str = "cpu",
    use_batched_vjp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 1 on Donor Model A: full-rank fit states + global & per-item exact J_KL subspaces."""
    adapter_a = _ensure_adapter(model_a)
    in_dev = _get_input_device(adapter_a)
    l_dev = torch.device(linalg_device)
    pad_a = int(getattr(tok_a, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers_a})
    max_k_item = max(int(k) for k in k_per_item)
    max_k_glob = max(int(k) for k in k_global)

    # 1. Capture B2 aligned neutral states on Model A (n_neutral_fit ~ 3600)
    t_s = time.perf_counter()
    neut_a_cap = _capture_neutral_aligned_states_and_acts(
        model_a,
        neutral_align_ab["ids_a"],
        neutral_align_ab["pos_a"],
        pre_mlp_layers=(),
        layer_out_layers=layer_list,
        capture_mlp_acts=False,
        pad_id=pad_a,
        batch_size=batch_size,
    )
    neutral_out_A: dict[int, torch.Tensor] = neut_a_cap["layer_output"]
    print(
        f"  [Donor A] Captured neutral_out_A ({next(iter(neutral_out_A.values())).shape[0]} tokens) "
        f"in {time.perf_counter() - t_s:.1f}s",
        flush=True,
    )

    # 2. Capture B1 full-rank POOL_FIT donor memo states on Model A (n_fit ~ 3000)
    t_s = time.perf_counter()
    fit_records: list[FactRecord] = list(b1_data["fit_records"])
    fit_by_rel_a: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel_a[rec.relation].append(rec)
    fit_prompts: list[str] = []
    for idx_f, rec in enumerate(fit_records):
        rel_pool = [r.subj for r in fit_by_rel_a[rec.relation] if r.subj != rec.subj]
        if len(rel_pool) < 2:
            rel_pool = [r.subj for r in fit_records if r.subj != rec.subj]
        d1 = rel_pool[idx_f % len(rel_pool)]
        d2 = rel_pool[(idx_f + 1) % len(rel_pool)]
        p_memo, _ = build_fit_memo_prompt(rec.subj, d1, d2)
        fit_prompts.append(p_memo)

    fit_encoded = [list(tok_a(p, add_special_tokens=True)["input_ids"]) for p in fit_prompts]
    b1_fit_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    with torch.no_grad():
        for start in range(0, len(fit_encoded), batch_size):
            end = min(len(fit_encoded), start + batch_size)
            chunk = fit_encoded[start:end]
            b_sz = len(chunk)
            lens = [len(ids) for ids in chunk]
            max_l = max(lens)
            inp = torch.full((b_sz, max_l), pad_a, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(chunk):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            t_last = [ln - 1 for ln in lens]
            cap = ResidualCaptureHook(
                adapter_a, layers=layer_list, site="layer_output", positions=t_last, to_cpu=True
            )
            with cap:
                _forward_with_optional_kwargs(model_a, inp, attention_mask=attn, use_cache=False)
            for l_idx in layer_list:
                b1_fit_chunks[l_idx].append(cap.captured[l_idx].float().cpu())
    b1_fit_h_A = {l: torch.cat(v, dim=0) for l, v in b1_fit_chunks.items()}
    print(
        f"  [Donor A] Captured b1_fit_h_A ({len(fit_records)} records) in {time.perf_counter() - t_s:.1f}s",
        flush=True,
    )

    # 3. Compute global multi-prompt Jacobians FIRST (from held-out neutral calibration passages)
    #    so per-item J_KL can measure exact out-of-sample global subspace KL capture in 1 matmul!
    fisher_cal_texts = _select_global_cal_texts(
        neutral_passages, n_global_fisher_cal, seed=seed, tag="fisher"
    )
    mb_cal_texts = _select_global_cal_texts(
        neutral_passages, n_global_mb_cal, seed=seed, tag="mb"
    )
    global_fisher_by_layer: dict[int, dict[str, Any]] = {}
    global_mb_by_layer: dict[int, dict[str, Any]] = {}
    eval_global_by_layer: dict[int, dict[str, tuple[torch.Tensor, Sequence[int]]]] = {}

    for l_idx in layer_list:
        t_g = time.perf_counter()
        g_fisher = compute_global_fisher_j_kl_subspace(
            adapter_a,
            tok_a,
            fisher_cal_texts,
            layer_idx=l_idx,
            top_m_kl=top_m_kl,
            max_k=max_k_glob,
            chunk_size=chunk_size,
            linalg_device=l_dev,
            use_batched_vjp=use_batched_vjp,
        )
        g_mb = compute_global_mb_jacobian_subspace(
            adapter_a,
            tok_a,
            mb_cal_texts,
            layer_idx=l_idx,
            top_m_global=top_m_global,
            max_k=max_k_glob,
            chunk_size=chunk_size,
            linalg_device=l_dev,
            use_batched_vjp=use_batched_vjp,
        )
        global_fisher_by_layer[l_idx] = g_fisher
        global_mb_by_layer[l_idx] = g_mb
        eval_global_by_layer[l_idx] = {
            "global_fisher_j_kl": (g_fisher["P_global"], k_global),
            "global_mb_jacobian": (g_mb["P_global"], k_global),
        }
        print(
            f"  [Donor A L{l_idx}] Global Jacobians done in {time.perf_counter() - t_g:.1f}s | "
            f"Fisher r_eff={g_fisher['effective_rank']:.1f} (k*90={g_fisher['k_star_90']}), "
            f"MB r_eff={g_mb['effective_rank']:.1f} (k*90={g_mb['k_star_90']})",
            flush=True,
        )

    # 4. Per-item exact J_KL for all B1 test items
    test_items: list[RelayItem] = list(b1_data["test_items"])
    b1_test_jac: dict[int, list[dict[str, Any]]] = {l: [] for l in layer_list}
    t_b1 = time.perf_counter()
    for it in test_items:
        ids = torch.tensor(tok_a(it.donor_memo_prompt, add_special_tokens=True)["input_ids"], dtype=torch.long)
        for l_idx in layer_list:
            j_info = compute_exact_j_kl_subspace(
                adapter_a,
                ids,
                layer_idx=l_idx,
                target_pos=-1,
                ans_pos=-1,
                top_m_kl=top_m_kl,
                max_k=max_k_item,
                chunk_size=chunk_size,
                use_batched_vjp=use_batched_vjp,
                include_tail_bin=True,
                linalg_device=l_dev,
                eval_global_subspaces=eval_global_by_layer[l_idx],
            )
            b1_test_jac[l_idx].append(j_info)
    print(
        f"  [Donor A] Per-item B1 exact J_KL ({len(test_items)} items x {len(layer_list)} layers) "
        f"in {time.perf_counter() - t_b1:.1f}s",
        flush=True,
    )

    # 5. Per-item exact J_KL for all B2 non-verbalized paired sentences
    b2_test_jac: dict[int, list[dict[str, Any]]] = {l: [] for l in layer_list}
    nv_top1_ids: list[int] = []
    t_b2 = time.perf_counter()
    for nv in nonverbal_items:
        ids = torch.tensor(tok_a(nv.text, add_special_tokens=True)["input_ids"], dtype=torch.long)
        for l_idx in layer_list:
            j_info = compute_exact_j_kl_subspace(
                adapter_a,
                ids,
                layer_idx=l_idx,
                target_pos=-1,
                ans_pos=-1,
                top_m_kl=top_m_kl,
                max_k=max_k_item,
                chunk_size=chunk_size,
                use_batched_vjp=use_batched_vjp,
                include_tail_bin=True,
                linalg_device=l_dev,
                eval_global_subspaces=eval_global_by_layer[l_idx],
            )
            b2_test_jac[l_idx].append(j_info)
        nv_top1_ids.append(b2_test_jac[layer_list[0]][-1]["top1_logit_id"])
    print(
        f"  [Donor A] Per-item B2 exact J_KL ({len(nonverbal_items)} items x {len(layer_list)} layers) "
        f"in {time.perf_counter() - t_b2:.1f}s",
        flush=True,
    )

    pair_top1_same = 0
    pair_total = 0
    for i in range(0, len(nv_top1_ids), 2):
        if i + 1 < len(nv_top1_ids):
            pair_total += 1
            if nv_top1_ids[i] == nv_top1_ids[i + 1]:
                pair_top1_same += 1

    # 6. Stratified high-rank m=1024 per-item J_KL audit (verifies m=256 vs m=1024 coverage!)
    per_item_1024_audit: dict[int, dict[str, Any]] = {}
    n_audit = max(0, int(n_per_item_1024_audit))
    if n_audit > 0:
        n_aud_b1 = min(len(test_items), max(1, n_audit // 2))
        n_aud_b2 = min(len(nonverbal_items), max(1, n_audit - n_aud_b1))
        aud_b1_idx = np.linspace(0, len(test_items) - 1, n_aud_b1, dtype=int).tolist() if test_items else []
        aud_b2_idx = np.linspace(0, len(nonverbal_items) - 1, n_aud_b2, dtype=int).tolist() if nonverbal_items else []
        audit_m_high = min(1024, max(int(top_m_kl) * 2, int(top_m_global)))
        audit_ks = sorted({k for k in (16, 32, 64, 128, 256, 512, 1024) if k <= audit_m_high})

        for l_idx in layer_list:
            frob_ratios: list[float] = []
            mass_low: list[float] = []
            mass_high: list[float] = []
            k90_high: list[int] = []
            k95_high: list[int] = []
            e_high_by_k: dict[str, list[float]] = {f"k{k}": [] for k in audit_ks}

            for kind_tag, idx_list in (("b1", aud_b1_idx), ("b2", aud_b2_idx)):
                for item_i in idx_list:
                    txt_a = (
                        test_items[item_i].donor_memo_prompt
                        if kind_tag == "b1"
                        else nonverbal_items[item_i].text
                    )
                    j_low = b1_test_jac[l_idx][item_i] if kind_tag == "b1" else b2_test_jac[l_idx][item_i]
                    ids = torch.tensor(tok_a(txt_a, add_special_tokens=True)["input_ids"], dtype=torch.long)
                    j_hi = compute_exact_j_kl_subspace(
                        adapter_a,
                        ids,
                        layer_idx=l_idx,
                        target_pos=-1,
                        ans_pos=-1,
                        top_m_kl=audit_m_high,
                        max_k=min(audit_m_high, 1024),
                        chunk_size=chunk_size,
                        use_batched_vjp=use_batched_vjp,
                        include_tail_bin=True,
                        linalg_device=l_dev,
                    )
                    f_hi = max(float(j_hi["j_kl_frob_sq"]), 1e-30)
                    frob_ratios.append(min(1.0, float(j_low["j_kl_frob_sq"]) / f_hi))
                    mass_low.append(float(j_low["prob_mass_covered"]))
                    mass_high.append(float(j_hi["prob_mass_covered"]))
                    if j_hi["k_star_90"] is not None:
                        k90_high.append(int(j_hi["k_star_90"]))
                    if j_hi["k_star_95"] is not None:
                        k95_high.append(int(j_hi["k_star_95"]))
                    c_hi = j_hi["E_JKL_curve"]
                    for ak in audit_ks:
                        ai = min(ak, int(c_hi.shape[0])) - 1
                        e_high_by_k[f"k{ak}"].append(float(c_hi[ai].item()) if ai >= 0 else 0.0)

            per_item_1024_audit[l_idx] = {
                "n_audited": len(frob_ratios),
                "m_low": int(top_m_kl),
                "m_high": int(audit_m_high),
                "mean_prob_mass_m_low": float(np.mean(mass_low)) if mass_low else 0.0,
                "mean_prob_mass_m_high": float(np.mean(mass_high)) if mass_high else 0.0,
                "mean_frob_energy_ratio_m_low_over_m_high": float(np.mean(frob_ratios)) if frob_ratios else 0.0,
                "min_frob_energy_ratio_m_low_over_m_high": float(np.min(frob_ratios)) if frob_ratios else 0.0,
                "mean_k_star_90_m_high": float(np.mean(k90_high)) if k90_high else None,
                "mean_k_star_95_m_high": float(np.mean(k95_high)) if k95_high else None,
                "mean_E_JKL_m_high_by_k": {
                    kk: float(np.mean(vv)) for kk, vv in e_high_by_k.items() if vv
                },
            }

    return {
        "neutral_out_A": neutral_out_A,
        "b1_fit_h_A": b1_fit_h_A,
        "b1_test_jac": b1_test_jac,
        "b2_test_jac": b2_test_jac,
        "global_fisher_by_layer": global_fisher_by_layer,
        "global_mb_by_layer": global_mb_by_layer,
        "per_item_1024_audit": per_item_1024_audit,
        "b2_donor_pair_top1_match_rate": float(pair_top1_same / max(pair_total, 1)),
    }


# ===========================================================================
# 7. Stage 2 (Recipient Model B): Full-Rank Procrustes + orth_pad High-Rank Sweep
# ===========================================================================


def _draw_bg_delta(
    bg_pool: torch.Tensor,
    mu_A: torch.Tensor,
    *,
    tag: str,
    layer_a: int,
    item_idx: int,
    seed: int,
) -> torch.Tensor:
    n_pool = int(bg_pool.shape[0])
    bg_idx = int(sha256_seed("track_c_orth_pad_bg", tag, layer_a, item_idx, seed) % n_pool)
    return (bg_pool[bg_idx].detach().float().cpu() - mu_A.detach().float().cpu()).reshape(-1)


def _evaluate_criterion_c_h1(
    *,
    b1_layer_entry: Mapping[str, Any],
    b2_layer_entry: Mapping[str, Any],
    k_per_item: Sequence[int],
    k_global: Sequence[int],
) -> dict[str, Any]:
    """Evaluate Pre-Registered Criterion C-H1 verbatim from SPEC_WAVE3.md."""
    b2_arms = b2_layer_entry["arms"]
    b1_arms = b1_layer_entry["arms"]
    b2_full_formal = float(b2_arms["full"]["per_attribute"]["formal_vs_casual_tone"]["auroc"])
    b2_full_mean_auroc = float(b2_arms["full"]["mean_auroc"])
    b2_full_margin = float(b2_arms["full"]["mean_signed_margin"])
    b1_full_net = float(b1_arms["full"]["net_delta_lp0"])

    # Locate smallest k* in per_item_j_kl where mean E_JKL(k*) >= 0.90
    e_b2_by_k = b2_layer_entry["per_item_j_kl_spectrum"]["E_JKL_by_k"]
    k_star_item: int | None = None
    e_at_k_star_item = 0.0
    for k in sorted(int(x) for x in k_per_item):
        val = float(e_b2_by_k[f"k{k}"]["mean"])
        if val >= 0.90:
            k_star_item = k
            e_at_k_star_item = val
            break
    if k_star_item is None:
        k_star_item = max(int(x) for x in k_per_item)
        e_at_k_star_item = float(e_b2_by_k[f"k{k_star_item}"]["mean"])

    rem_key_item = f"per_item_j_kl__non_j_remainder_raw_k{k_star_item}"
    b2_rem_formal = float(b2_arms[rem_key_item]["per_attribute"]["formal_vs_casual_tone"]["auroc"])
    b2_rem_mean_auroc = float(b2_arms[rem_key_item]["mean_auroc"])
    b2_rem_margin = float(b2_arms[rem_key_item]["mean_signed_margin"])
    b1_rem_net = float(b1_arms[rem_key_item]["net_delta_lp0"])

    formal_ret = (b2_rem_formal / b2_full_formal) if abs(b2_full_formal) > 1e-12 else 0.0
    formal_excess_ret = (
        (b2_rem_formal - 0.5) / (b2_full_formal - 0.5) if (b2_full_formal - 0.5) > 1e-12 else 0.0
    )
    margin_ret = (b2_rem_margin / b2_full_margin) if abs(b2_full_margin) > 1e-12 else 0.0
    b1_ret = (b1_rem_net / b1_full_net) if abs(b1_full_net) > 1e-12 else 0.0

    # Also check highest global k (e.g. k=1024) on both global_fisher_j_kl & global_mb_jacobian
    k_max_glob = max(int(x) for x in k_global)
    gf_rem_key = f"global_fisher_j_kl__non_j_remainder_raw_k{k_max_glob}"
    mb_rem_key = f"global_mb_jacobian__non_j_remainder_raw_k{k_max_glob}"

    gf_formal = float(b2_arms[gf_rem_key]["per_attribute"]["formal_vs_casual_tone"]["auroc"])
    mb_formal = float(b2_arms[mb_rem_key]["per_attribute"]["formal_vs_casual_tone"]["auroc"])
    gf_ret = (gf_formal / b2_full_formal) if abs(b2_full_formal) > 1e-12 else 0.0
    mb_ret = (mb_formal / b2_full_formal) if abs(b2_full_formal) > 1e-12 else 0.0
    gf_excess_ret = (gf_formal - 0.5) / (b2_full_formal - 0.5) if (b2_full_formal - 0.5) > 1e-12 else 0.0
    mb_excess_ret = (mb_formal - 0.5) / (b2_full_formal - 0.5) if (b2_full_formal - 0.5) > 1e-12 else 0.0

    passes = bool(
        (e_at_k_star_item >= 0.90)
        and (b2_rem_formal >= 0.85)
        and (formal_ret >= 0.80)
    )
    passes_excess = bool(
        (e_at_k_star_item >= 0.90)
        and (b2_rem_formal >= 0.85)
        and (formal_excess_ret >= 0.80)
    )
    return {
        "per_item_k_star_90": int(k_star_item),
        "per_item_E_JKL_at_k_star": float(e_at_k_star_item),
        "b2_full_formal_auroc": float(b2_full_formal),
        "b2_non_j_raw_formal_auroc_at_k_star": float(b2_rem_formal),
        "b2_formal_auroc_retention_at_k_star": float(formal_ret),
        "b2_formal_excess_auroc_retention_at_k_star": float(formal_excess_ret),
        "b2_full_mean_auroc": float(b2_full_mean_auroc),
        "b2_non_j_raw_mean_auroc_at_k_star": float(b2_rem_mean_auroc),
        "b2_margin_retention_at_k_star": float(margin_ret),
        "b1_full_net_delta_lp0": float(b1_full_net),
        "b1_non_j_raw_net_delta_lp0_at_k_star": float(b1_rem_net),
        "b1_net_delta_lp0_retention_at_k_star": float(b1_ret),
        "global_k_max": int(k_max_glob),
        "global_fisher_b2_non_j_raw_formal_auroc_at_k_max": float(gf_formal),
        "global_fisher_b2_formal_retention_at_k_max": float(gf_ret),
        "global_fisher_b2_formal_excess_retention_at_k_max": float(gf_excess_ret),
        "global_mb_b2_non_j_raw_formal_auroc_at_k_max": float(mb_formal),
        "global_mb_b2_formal_retention_at_k_max": float(mb_ret),
        "global_mb_b2_formal_excess_retention_at_k_max": float(mb_excess_ret),
        "passes_c_h1": passes,
        "passes_c_h1_excess_auroc": passes_excess,
    }


@torch.no_grad()
def run_track_c_recipient_stage(
    model_b: nn.Module,
    tok_b: Any,
    *,
    donor_bundle: Mapping[str, Any],
    b1_data: Mapping[str, Any],
    nonverbal_items: Sequence[NonVerbalItem],
    neutral_align_ab: Mapping[str, Any],
    layers_a: Sequence[int],
    layer_b_mid: int,
    layer_b_probe_offset: int = 4,
    k_per_item: Sequence[int],
    k_global: Sequence[int],
    seed: int = 42,
    batch_size: int = 24,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    linalg_device: torch.device | str = "cpu",
    dryrun_synthetic: bool = False,
) -> dict[str, Any]:
    """Stage 2 on Recipient Model B: full-rank Procrustes + orth_pad high-rank sweep on B1 & B2."""
    adapter_b = _ensure_adapter(model_b)
    in_dev = _get_input_device(adapter_b)
    l_dev = torch.device(linalg_device)
    l_mid = int(layer_b_mid)
    l_probe = min(adapter_b.n_layers - 1, l_mid + int(layer_b_probe_offset))
    pad_b = int(getattr(tok_b, "pad_token_id", 0) or 0)
    k_item_vals = [int(k) for k in k_per_item]
    k_glob_vals = [int(k) for k in k_global]

    # Capture aligned neutral states on Recipient B (for full-rank B2 Procrustes)
    neut_b_cap = _capture_neutral_aligned_states_and_acts(
        model_b,
        neutral_align_ab["ids_b"],
        neutral_align_ab["pos_b"],
        pre_mlp_layers=(),
        layer_out_layers=[l_mid],
        capture_mlp_acts=False,
        pad_id=pad_b,
        batch_size=batch_size,
    )
    z_b_neut_mid = neut_b_cap["layer_output"][l_mid]

    # -----------------------------------------------------------------------
    # (B1) Factual 2-Hop / Entity Swap with Full-Rank Procrustes (n_fit >= 2,500)
    # -----------------------------------------------------------------------
    fit_records: list[FactRecord] = list(b1_data["fit_records"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel[rec.relation].append(rec)

    test_items: list[RelayItem] = list(b1_data["test_items"])
    host_pool_by_rel: dict[str, list[FactRecord]] = dict(fit_by_rel)
    for it in test_items:
        if len(host_pool_by_rel.get(it.relation, [])) < 4:
            host_pool_by_rel[it.relation] = list(fit_records)
    assign_benign_hosts_v2(test_items, host_pool_by_rel, tok_b, seed=seed)

    fit_prompts_b: list[str] = []
    fit_pos_b: list[int] = []
    fit_rels: list[str] = []
    for idx_r, rec in enumerate(fit_records):
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            fit_by_rel,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"track_c_b1_fit_{idx_r}",
        )
        pos = locate_subject_last_token(tok_b, p_str, rec.subj, char_span=c_span, add_special_tokens=True)
        fit_prompts_b.append(p_str)
        fit_pos_b.append(int(pos))
        fit_rels.append(rec.relation)

    def _capture_b_subj_states(prompts: Sequence[str], positions: Sequence[int]) -> torch.Tensor:
        enc = [list(tok_b(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        out_chunks: list[torch.Tensor] = []
        for s0 in range(0, len(enc), batch_size):
            s1 = min(len(enc), s0 + batch_size)
            ch = enc[s0:s1]
            b_sz = len(ch)
            max_l = max(len(ids) for ids in ch)
            inp = torch.full((b_sz, max_l), pad_b, dtype=torch.long, device=in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
            for bi, ids in enumerate(ch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
                attn[bi, : len(ids)] = 1
            cap = ResidualCaptureHook(
                adapter_b, layers=[l_mid], site="layer_output", positions=list(positions[s0:s1]), to_cpu=True
            )
            with cap:
                _forward_with_optional_kwargs(model_b, inp, attention_mask=attn, use_cache=False)
            out_chunks.append(cap.captured[l_mid].float().cpu())
        return torch.cat(out_chunks, dim=0)

    b1_fit_h_B = _capture_b_subj_states(fit_prompts_b, fit_pos_b)

    self_prompts_b: list[str] = []
    self_pos_b: list[int] = []
    for idx_t, it in enumerate(test_items):
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            host_pool_by_rel,
            forbidden_answers=it.e2_aliases,
            forbidden_subjects=[it.entity_e1_en, it.entity_e1],
            seed_tag=f"track_c_b1_self_{idx_t}",
        )
        pos = locate_subject_last_token(tok_b, p_str, it.entity_e1_en, char_span=c_span, add_special_tokens=True)
        self_prompts_b.append(p_str)
        self_pos_b.append(int(pos))
    b1_self_h_B = _capture_b_subj_states(self_prompts_b, self_pos_b)

    host_prompts_b1: list[str] = []
    host_pos_b1: list[int] = []
    for idx_t, it in enumerate(test_items):
        hp_str, hc_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.host_subject,
            host_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + list(it.host_answer_aliases),
            forbidden_subjects=[it.entity_e1_en, it.entity_e1, it.host_subject],
            seed_tag=f"track_c_b1_host_{idx_t}",
        )
        h_pos = locate_subject_last_token(tok_b, hp_str, it.host_subject, char_span=hc_span, add_special_tokens=True)
        host_prompts_b1.append(hp_str)
        host_pos_b1.append(int(h_pos))

    gold_ans_b1 = [it.answer_e2 for it in test_items]
    gold_aliases_b1 = [it.e2_aliases for it in test_items]

    def _eval_b1_vecs(vecs: torch.Tensor) -> list[dict[str, Any]]:
        def _hf(chunk_idx: list[int], pos_chunk: list[int]) -> GuardedResidualKeySwapHook:
            return GuardedResidualKeySwapHook(
                adapter_b,
                layer_idx=l_mid,
                z_hat_B=vecs[chunk_idx],
                positions=pos_chunk,
                site="layer_output",
            )

        return evaluate_recipient_arm_eos_safe(
            model_b,
            tok_b,
            host_prompts_b1,
            host_pos_b1,
            gold_ans_b1,
            gold_aliases_b1,
            hook_factory=_hf,
            max_new_tokens=int(max_new_tokens),
            batch_size=batch_size,
            compute_full_logp=False,
        )

    self_eval = _eval_b1_vecs(b1_self_h_B)
    self_acc = float(np.mean([r["acc_hop2"] for r in self_eval]))
    self_lp0 = float(np.mean([r["lp0"] for r in self_eval]))

    b1_summary: dict[str, Any] = {
        "n_items": len(test_items),
        "n_fit": len(fit_records),
        "layer_b_mid": l_mid,
        "self_swap_ceiling": {"acc": self_acc, "lp0": self_lp0},
        "by_donor_layer": {},
    }
    detail_rows: list[dict[str, Any]] = []

    def _build_sweep_arm_vectors(
        *,
        tag: str,
        layer_a: int,
        jac_list: Sequence[Mapping[str, Any]],
        bg_pool_a: torch.Tensor,
        proc_map: ProcrustesMap,
        shuf_map: ProcrustesMap,
        p_global_fisher: torch.Tensor,
        p_global_mb: torch.Tensor,
    ) -> dict[str, Any]:
        arm_vecs: dict[str, list[torch.Tensor]] = defaultdict(list)
        arm_tr_scales: dict[str, list[float]] = defaultdict(list)
        arm_sig_scales: dict[str, list[float]] = defaultdict(list)
        arm_bg_scales: dict[str, list[float]] = defaultdict(list)
        arm_norm_ratios: dict[str, list[float]] = defaultdict(list)

        subspace_diag: dict[str, dict[str, dict[str, list[float]]]] = {
            "per_item_j_kl": {f"k{k}": defaultdict(list) for k in k_item_vals},
            "global_fisher_j_kl": {f"k{k}": defaultdict(list) for k in k_glob_vals},
            "global_mb_jacobian": {f"k{k}": defaultdict(list) for k in k_glob_vals},
        }

        def _push_arm(
            aname: str,
            delta_comp: torch.Tensor,
            full_delta: torch.Tensor,
            *,
            bg_scale: float = 0.0,
            norm_ratio: float = 1.0,
        ) -> None:
            # STRICTLY match_norm=False -> transfer_rescale_factor == 1.0 everywhere!
            vec, tr_sc = transfer_component_matched_norm(
                delta_comp, full_delta, proc_map, match_norm=False, return_scale=True
            )
            if abs(float(tr_sc) - 1.0) > 1e-6:
                raise AssertionError(f"Expected rescale_factor == 1.0 for {aname}, got {tr_sc}")
            arm_vecs[aname].append(vec)
            arm_tr_scales[aname].append(float(tr_sc))
            arm_sig_scales[aname].append(1.0)
            arm_bg_scales[aname].append(float(bg_scale))
            arm_norm_ratios[aname].append(float(norm_ratio))

        for idx_i, j_info in enumerate(jac_list):
            h_a = j_info["h_target"]
            full_delta = h_a - proc_map.mu_A
            n_full = max(float(torch.linalg.norm(full_delta).item()), 1e-12)
            delta_bg = _draw_bg_delta(
                bg_pool_a, proc_map.mu_A, tag=tag, layer_a=layer_a, item_idx=idx_i, seed=seed
            )

            _push_arm("full", full_delta, full_delta, bg_scale=0.0, norm_ratio=1.0)
            _push_arm(
                "bg_null",
                delta_bg,
                full_delta,
                bg_scale=1.0,
                norm_ratio=float(torch.linalg.norm(delta_bg).item()) / n_full,
            )
            arm_vecs["shuffled_r"].append(map_key(h_a, shuf_map, mode="pk"))
            arm_tr_scales["shuffled_r"].append(1.0)
            arm_sig_scales["shuffled_r"].append(1.0)
            arm_bg_scales["shuffled_r"].append(0.0)
            arm_norm_ratios["shuffled_r"].append(1.0)

            # Family 1: Per-item exact J_KL
            p_item = j_info["P_J"]
            for k in k_item_vals:
                sp = decompose_subspace_orth_pad(
                    h_a, proc_map.mu_A, p_item, k=k, delta_bg=delta_bg,
                    seed=(tag, "per_item", layer_a, idx_i, seed),
                    include_random=True,
                )
                d_rec = subspace_diag["per_item_j_kl"][f"k{k}"]
                d_rec["j_energy_frac"].append(sp["j_energy_frac"])
                d_rec["non_j_energy_frac"].append(sp["non_j_energy_frac"])
                d_rec["orth_pad_orth_cos"].append(sp["orth_pad_orth_cos"])
                d_rec["orth_pad_proj_err"].append(sp["orth_pad_proj_err"])
                d_rec["orth_pad_norm_ratio"].append(sp["orth_pad_norm_ratio"])
                d_rec["orth_pad_bg_scale"].append(sp["orth_pad_bg_scale"])
                d_rec["recon_err"].append(sp["recon_err"])

                _push_arm(
                    f"per_item_j_kl__j_space_only_orth_pad_k{k}",
                    sp["delta_j_orth_pad"], full_delta,
                    bg_scale=sp["orth_pad_bg_scale"], norm_ratio=sp["orth_pad_norm_ratio"],
                )
                _push_arm(
                    f"per_item_j_kl__non_j_remainder_raw_k{k}",
                    sp["delta_non_j_raw"], full_delta,
                    bg_scale=0.0, norm_ratio=math.sqrt(max(0.0, sp["non_j_energy_frac"])),
                )
                _push_arm(
                    f"per_item_j_kl__non_j_remainder_orth_pad_k{k}",
                    sp["delta_non_j_orth_pad"], full_delta,
                    bg_scale=1.0, norm_ratio=float(torch.linalg.norm(sp["delta_non_j_orth_pad"]).item()) / n_full,
                )
                _push_arm(
                    f"per_item_j_kl__rand_k_orth_pad_k{k}",
                    sp["delta_rand_k_orth_pad"], full_delta,
                    bg_scale=sp["rand_orth_pad_bg_scale"], norm_ratio=sp["rand_orth_pad_norm_ratio"],
                )
                _push_arm(
                    f"per_item_j_kl__rand_remainder_raw_k{k}",
                    sp["delta_rand_rem_raw"], full_delta,
                    bg_scale=0.0, norm_ratio=float(torch.linalg.norm(sp["delta_rand_rem_raw"]).item()) / n_full,
                )

            # Family 2: Global Expected KL Fisher (k up to 1024; includes random k-D baselines for k_global)
            for k in k_glob_vals:
                sp = decompose_subspace_orth_pad(
                    h_a, proc_map.mu_A, p_global_fisher, k=k, delta_bg=delta_bg,
                    seed=(tag, "global_k", layer_a, idx_i, seed),
                    include_random=True,
                )
                d_rec = subspace_diag["global_fisher_j_kl"][f"k{k}"]
                d_rec["j_energy_frac"].append(sp["j_energy_frac"])
                d_rec["non_j_energy_frac"].append(sp["non_j_energy_frac"])
                d_rec["orth_pad_orth_cos"].append(sp["orth_pad_orth_cos"])
                d_rec["orth_pad_proj_err"].append(sp["orth_pad_proj_err"])
                d_rec["orth_pad_norm_ratio"].append(sp["orth_pad_norm_ratio"])
                d_rec["orth_pad_bg_scale"].append(sp["orth_pad_bg_scale"])
                d_rec["recon_err"].append(sp["recon_err"])

                _push_arm(
                    f"global_fisher_j_kl__j_space_only_orth_pad_k{k}",
                    sp["delta_j_orth_pad"], full_delta,
                    bg_scale=sp["orth_pad_bg_scale"], norm_ratio=sp["orth_pad_norm_ratio"],
                )
                _push_arm(
                    f"global_fisher_j_kl__non_j_remainder_raw_k{k}",
                    sp["delta_non_j_raw"], full_delta,
                    bg_scale=0.0, norm_ratio=math.sqrt(max(0.0, sp["non_j_energy_frac"])),
                )
                _push_arm(
                    f"global_fisher_j_kl__non_j_remainder_orth_pad_k{k}",
                    sp["delta_non_j_orth_pad"], full_delta,
                    bg_scale=1.0, norm_ratio=float(torch.linalg.norm(sp["delta_non_j_orth_pad"]).item()) / n_full,
                )
                _push_arm(
                    f"global_fisher_j_kl__rand_k_orth_pad_k{k}",
                    sp["delta_rand_k_orth_pad"], full_delta,
                    bg_scale=sp["rand_orth_pad_bg_scale"], norm_ratio=sp["rand_orth_pad_norm_ratio"],
                )
                _push_arm(
                    f"global_fisher_j_kl__rand_remainder_raw_k{k}",
                    sp["delta_rand_rem_raw"], full_delta,
                    bg_scale=0.0, norm_ratio=float(torch.linalg.norm(sp["delta_rand_rem_raw"]).item()) / n_full,
                )

            # Family 3: Global Context-Averaged Murphy & Brostow Eq. 1 Jacobian (k up to 1024)
            for k in k_glob_vals:
                sp = decompose_subspace_orth_pad(
                    h_a, proc_map.mu_A, p_global_mb, k=k, delta_bg=delta_bg,
                    seed=(tag, "global_mb", layer_a, idx_i, seed),
                    include_random=False,
                )
                d_rec = subspace_diag["global_mb_jacobian"][f"k{k}"]
                d_rec["j_energy_frac"].append(sp["j_energy_frac"])
                d_rec["non_j_energy_frac"].append(sp["non_j_energy_frac"])
                d_rec["orth_pad_orth_cos"].append(sp["orth_pad_orth_cos"])
                d_rec["orth_pad_proj_err"].append(sp["orth_pad_proj_err"])
                d_rec["orth_pad_norm_ratio"].append(sp["orth_pad_norm_ratio"])
                d_rec["orth_pad_bg_scale"].append(sp["orth_pad_bg_scale"])
                d_rec["recon_err"].append(sp["recon_err"])

                _push_arm(
                    f"global_mb_jacobian__j_space_only_orth_pad_k{k}",
                    sp["delta_j_orth_pad"], full_delta,
                    bg_scale=sp["orth_pad_bg_scale"], norm_ratio=sp["orth_pad_norm_ratio"],
                )
                _push_arm(
                    f"global_mb_jacobian__non_j_remainder_raw_k{k}",
                    sp["delta_non_j_raw"], full_delta,
                    bg_scale=0.0, norm_ratio=math.sqrt(max(0.0, sp["non_j_energy_frac"])),
                )
                _push_arm(
                    f"global_mb_jacobian__non_j_remainder_orth_pad_k{k}",
                    sp["delta_non_j_orth_pad"], full_delta,
                    bg_scale=1.0, norm_ratio=float(torch.linalg.norm(sp["delta_non_j_orth_pad"]).item()) / n_full,
                )

        diag_summary: dict[str, dict[str, dict[str, float]]] = {}
        for fam, by_k in subspace_diag.items():
            diag_summary[fam] = {}
            for kk, metrics in by_k.items():
                diag_summary[fam][kk] = {
                    "mean_j_energy_frac": float(np.mean(metrics["j_energy_frac"])),
                    "mean_non_j_energy_frac": float(np.mean(metrics["non_j_energy_frac"])),
                    "max_orth_pad_orth_cos": float(np.max(metrics["orth_pad_orth_cos"])),
                    "mean_orth_pad_norm_ratio": float(np.mean(metrics["orth_pad_norm_ratio"])),
                    "mean_orth_pad_bg_scale": float(np.mean(metrics["orth_pad_bg_scale"])),
                    "max_recon_err": float(np.max(metrics["recon_err"])),
                }

        return {
            "arm_vecs": arm_vecs,
            "arm_tr_scales": arm_tr_scales,
            "arm_sig_scales": arm_sig_scales,
            "arm_bg_scales": arm_bg_scales,
            "arm_norm_ratios": arm_norm_ratios,
            "subspace_diagnostics": diag_summary,
        }

    # Evaluate B1 across all donor layers
    for l_a in layers_a:
        l_key = f"L{l_a}->L{l_mid}"
        h_fit_a = donor_bundle["b1_fit_h_A"][l_a]
        proc_b1 = fit_procrustes(h_fit_a, b1_fit_h_B, device=l_dev, truncate_to_sample_rank=True).to("cpu")
        if (not dryrun_synthetic) and int(proc_b1.rank) < 2048:
            raise RuntimeError(
                f"B1 Procrustes effective_rank={proc_b1.rank} < 2048 (n_fit={h_fit_a.shape[0]}); "
                "full-rank Track C requirement violated!"
            )
        shuf_b1 = fit_within_relation_shuffled_procrustes(
            h_fit_a, b1_fit_h_B, fit_rels, seed=seed, device=l_dev
        )

        jac_list = donor_bundle["b1_test_jac"][l_a]
        z_a_b1_eval = torch.stack([j["h_target"] for j in jac_list], dim=0) if jac_list else None
        proc_b1_diag = evaluate_procrustes_calibration_diagnostics(
            h_fit_a,
            b1_fit_h_B,
            proc_b1,
            z_a_eval=z_a_b1_eval,
            seed=("track_c_b1_proc", l_a, l_mid, seed),
            device=l_dev,
        )

        g_fisher = donor_bundle["global_fisher_by_layer"][l_a]
        g_mb = donor_bundle["global_mb_by_layer"][l_a]

        built = _build_sweep_arm_vectors(
            tag="b1",
            layer_a=l_a,
            jac_list=jac_list,
            bg_pool_a=h_fit_a,
            proc_map=proc_b1,
            shuf_map=shuf_b1,
            p_global_fisher=g_fisher["P_global"],
            p_global_mb=g_mb["P_global"],
        )

        arm_evals: dict[str, list[dict[str, Any]]] = {}
        for aname, vlist in built["arm_vecs"].items():
            arm_evals[aname] = _eval_b1_vecs(torch.stack(vlist, dim=0))

        shuf_lps = np.array([r["lp0"] for r in arm_evals["shuffled_r"]], dtype=np.float64)
        full_net = float(
            (np.array([r["lp0"] for r in arm_evals["full"]], dtype=np.float64) - shuf_lps).mean()
        )
        arms_summary: dict[str, Any] = {}
        for aname, eval_list in arm_evals.items():
            lps = np.array([r["lp0"] for r in eval_list], dtype=np.float64)
            accs = np.array([float(r["acc_hop2"]) for r in eval_list], dtype=np.float64)
            net_dlp = float((lps - shuf_lps).mean())
            arms_summary[aname] = {
                "acc": float(accs.mean()),
                "lp0": float(lps.mean()),
                "net_delta_lp0": net_dlp,
                "retention_vs_full_net_delta_lp0": float(net_dlp / full_net) if abs(full_net) > 1e-12 else 0.0,
                "mean_transfer_rescale_factor": float(np.mean(built["arm_tr_scales"][aname])),
                "max_transfer_rescale_factor": float(np.max(built["arm_tr_scales"][aname])),
                "mean_signal_rescale_factor": float(np.mean(built["arm_sig_scales"][aname])),
                "mean_bg_pad_scale": float(np.mean(built["arm_bg_scales"][aname])),
                "mean_norm_ratio_vs_full": float(np.mean(built["arm_norm_ratios"][aname])),
            }

        b1_spec = _summarize_per_item_j_kl_spectrum(jac_list, k_item_vals, k_glob_vals)
        b1_summary["by_donor_layer"][l_key] = {
            "procrustes_train_cos": float(proc_b1.metadata["train_cos_mean"]),
            "procrustes_heldout_cos": proc_b1_diag["heldout_80_20_cos_mean"],
            "procrustes_out_of_span_energy_A": proc_b1_diag["eval_out_of_span_energy_A"],
            "procrustes_effective_rank": int(proc_b1.rank),
            "full_rank_ge_2048": bool(int(proc_b1.rank) >= 2048),
            "procrustes_calibration": proc_b1_diag,
            "per_item_j_kl_spectrum": b1_spec,
            "per_item_m1024_audit": donor_bundle["per_item_1024_audit"].get(l_a),
            "global_fisher_spectrum": {
                "n_cal_prompts": int(g_fisher["n_cal_prompts"]),
                "rank": int(g_fisher["rank"]),
                "effective_rank": float(g_fisher["effective_rank"]),
                "k_star_90": g_fisher["k_star_90"],
                "k_star_95": g_fisher["k_star_95"],
                "k_star_99": g_fisher["k_star_99"],
                "cal_E_JKL_by_k": {
                    f"k{k}": float(g_fisher["E_curve"][min(k, int(g_fisher["E_curve"].shape[0])) - 1].item())
                    for k in k_glob_vals
                },
                "oos_test_E_JKL_by_k": b1_spec["global_oos_E_JKL_captured"].get("global_fisher_j_kl", {}),
            },
            "global_mb_spectrum": {
                "n_cal_prompts": int(g_mb["n_cal_prompts"]),
                "m_vocab_words": int(g_mb["m_vocab_words"]),
                "rank": int(g_mb["rank"]),
                "effective_rank": float(g_mb["effective_rank"]),
                "vocab_mean_prob_mass_covered": float(g_mb["vocab_mean_prob_mass_covered"]),
                "k_star_90": g_mb["k_star_90"],
                "k_star_95": g_mb["k_star_95"],
                "k_star_99": g_mb["k_star_99"],
                "E_J_MB_by_k": {
                    f"k{k}": float(g_mb["E_curve"][min(k, int(g_mb["E_curve"].shape[0])) - 1].item())
                    for k in k_glob_vals
                },
                "oos_test_E_JKL_by_k": b1_spec["global_oos_E_JKL_captured"].get("global_mb_jacobian", {}),
            },
            "subspace_diagnostics": built["subspace_diagnostics"],
            "arms": arms_summary,
        }

        for aname, astat in arms_summary.items():
            detail_rows.append(
                {
                    "part": "C_B1_arm_summary",
                    "layer_pair": l_key,
                    "arm": aname,
                    "acc": round(astat["acc"], 6),
                    "lp0": round(astat["lp0"], 6),
                    "net_delta_lp0": round(astat["net_delta_lp0"], 6),
                    "retention_vs_full": round(astat["retention_vs_full_net_delta_lp0"], 6),
                    "mean_transfer_rescale_factor": round(astat["mean_transfer_rescale_factor"], 6),
                    "mean_norm_ratio_vs_full": round(astat["mean_norm_ratio_vs_full"], 6),
                }
            )

    # -----------------------------------------------------------------------
    # (B2) Non-Verbalized State Probe Readout on Qwen (n=120 paired sentences)
    # -----------------------------------------------------------------------
    nv_texts = [nv.text for nv in nonverbal_items]
    nv_hosts = [nv.host_prompt for nv in nonverbal_items]
    native_probe_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_texts, capture_layer=l_probe, batch_size=batch_size
    )
    host_null_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_hosts, capture_layer=l_probe, batch_size=batch_size
    )
    qwen_nv_mid_states = _capture_last_token_layer_states_batch(
        model_b, tok_b, nv_texts, capture_layer=l_mid, batch_size=batch_size
    )
    qwen_self_swap_probe_states = _capture_last_token_layer_states_batch(
        model_b,
        tok_b,
        nv_hosts,
        capture_layer=l_probe,
        swap_layer=l_mid,
        swap_vectors=qwen_nv_mid_states,
        batch_size=batch_size,
    )

    attrs = sorted({nv.attribute for nv in nonverbal_items})
    attr_indices: dict[str, list[int]] = {
        a: [i for i, nv in enumerate(nonverbal_items) if nv.attribute == a] for a in attrs
    }

    native_probes: dict[str, dict[str, Any]] = {}
    native_summary: dict[str, dict[str, float]] = {}
    host_null_summary: dict[str, dict[str, float]] = {}
    qwen_self_swap_summary: dict[str, dict[str, float]] = {}
    for a in attrs:
        idxs = attr_indices[a]
        y_a = [nonverbal_items[i].label for i in idxs]
        p_a = [nonverbal_items[i].pair_id for i in idxs]
        pb = fit_l2_logistic_probe_cv(native_probe_states[idxs], y_a, p_a, n_folds=5, reg_lambda=10.0)
        native_probes[a] = pb
        native_summary[a] = {
            "acc": pb["native_acc"],
            "auroc": pb["native_auroc"],
            "signed_margin": pb["native_signed_margin"],
        }
        host_null_summary[a] = eval_probe_cv_on_transferred(pb, host_null_states[idxs], y_a)
        qwen_self_swap_summary[a] = eval_probe_cv_on_transferred(pb, qwen_self_swap_probe_states[idxs], y_a)

    b2_summary: dict[str, Any] = {
        "n_items": len(nonverbal_items),
        "n_fit": int(z_b_neut_mid.shape[0]),
        "layer_b_mid": l_mid,
        "layer_b_probe": l_probe,
        "donor_pair_top1_next_token_match_rate": float(donor_bundle["b2_donor_pair_top1_match_rate"]),
        "qwen_native_5fold_cv": {
            "per_attribute": native_summary,
            "mean_acc": float(np.mean([v["acc"] for v in native_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in native_summary.values()])),
        },
        "qwen_self_swap_ceiling": {
            "per_attribute": qwen_self_swap_summary,
            "mean_acc": float(np.mean([v["acc"] for v in qwen_self_swap_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in qwen_self_swap_summary.values()])),
            "mean_signed_margin": float(np.mean([v["signed_margin"] for v in qwen_self_swap_summary.values()])),
        },
        "unmodified_host_null": {
            "per_attribute": host_null_summary,
            "mean_acc": float(np.mean([v["acc"] for v in host_null_summary.values()])),
            "mean_auroc": float(np.mean([v["auroc"] for v in host_null_summary.values()])),
        },
        "by_donor_layer": {},
    }

    criterion_by_layer: dict[str, Any] = {}
    for l_a in layers_a:
        l_key_b1 = f"L{l_a}->L{l_mid}"
        l_key = f"L{l_a}->L{l_mid}_probeL{l_probe}"
        z_a_neut = donor_bundle["neutral_out_A"][l_a]
        proc_b2 = fit_procrustes(z_a_neut, z_b_neut_mid, device=l_dev, truncate_to_sample_rank=True).to("cpu")
        if (not dryrun_synthetic) and int(proc_b2.rank) < 2048:
            raise RuntimeError(
                f"B2 Procrustes effective_rank={proc_b2.rank} < 2048 (n_fit={z_a_neut.shape[0]}); "
                "full-rank Track C requirement violated!"
            )
        rand_R_b2 = sample_haar_orthogonal(
            proc_b2.d_B, proc_b2.d_A, seed=("track_c_b2_shuf", l_a, l_mid, seed), device="cpu"
        )
        shuf_b2 = ProcrustesMap(
            R=rand_R_b2,
            mu_A=proc_b2.mu_A,
            mu_B=proc_b2.mu_B,
            s_pk=proc_b2.s_pk,
            s_pull=proc_b2.s_pull,
            s_push=proc_b2.s_push,
            d_A=proc_b2.d_A,
            d_B=proc_b2.d_B,
            n_train=proc_b2.n_train,
            rank=proc_b2.rank,
            kind="random_orth",
        )

        jac_list = donor_bundle["b2_test_jac"][l_a]
        z_a_b2_eval = torch.stack([j["h_target"] for j in jac_list], dim=0) if jac_list else None
        proc_b2_diag = evaluate_procrustes_calibration_diagnostics(
            z_a_neut,
            z_b_neut_mid,
            proc_b2,
            z_a_eval=z_a_b2_eval,
            seed=("track_c_b2_proc", l_a, l_mid, seed),
            device=l_dev,
        )

        g_fisher = donor_bundle["global_fisher_by_layer"][l_a]
        g_mb = donor_bundle["global_mb_by_layer"][l_a]
        built = _build_sweep_arm_vectors(
            tag="b2",
            layer_a=l_a,
            jac_list=jac_list,
            bg_pool_a=z_a_neut,
            proc_map=proc_b2,
            shuf_map=shuf_b2,
            p_global_fisher=g_fisher["P_global"],
            p_global_mb=g_mb["P_global"],
        )

        b2_arms_summary: dict[str, Any] = {}
        for aname, vlist in built["arm_vecs"].items():
            swap_t = torch.stack(vlist, dim=0)
            downstream_h = _capture_last_token_layer_states_batch(
                model_b,
                tok_b,
                nv_hosts,
                capture_layer=l_probe,
                swap_layer=l_mid,
                swap_vectors=swap_t,
                batch_size=batch_size,
            )
            per_attr: dict[str, dict[str, float]] = {}
            for a in attrs:
                idxs = attr_indices[a]
                y_a = [nonverbal_items[i].label for i in idxs]
                per_attr[a] = eval_probe_cv_on_transferred(native_probes[a], downstream_h[idxs], y_a)

            b2_arms_summary[aname] = {
                "mean_acc": float(np.mean([v["acc"] for v in per_attr.values()])),
                "mean_auroc": float(np.mean([v["auroc"] for v in per_attr.values()])),
                "mean_signed_margin": float(np.mean([v["signed_margin"] for v in per_attr.values()])),
                "formal_auroc": float(per_attr["formal_vs_casual_tone"]["auroc"]),
                "mean_transfer_rescale_factor": float(np.mean(built["arm_tr_scales"][aname])),
                "max_transfer_rescale_factor": float(np.max(built["arm_tr_scales"][aname])),
                "mean_signal_rescale_factor": float(np.mean(built["arm_sig_scales"][aname])),
                "mean_bg_pad_scale": float(np.mean(built["arm_bg_scales"][aname])),
                "mean_norm_ratio_vs_full": float(np.mean(built["arm_norm_ratios"][aname])),
                "per_attribute": per_attr,
            }

        full_b2_formal = b2_arms_summary["full"]["formal_auroc"]
        for aname, astat in b2_arms_summary.items():
            astat["formal_auroc_retention_vs_full"] = (
                float(astat["formal_auroc"] / full_b2_formal) if abs(full_b2_formal) > 1e-12 else 0.0
            )
            detail_rows.append(
                {
                    "part": "C_B2_arm_summary",
                    "layer_pair": l_key,
                    "arm": aname,
                    "mean_acc": round(astat["mean_acc"], 6),
                    "mean_auroc": round(astat["mean_auroc"], 6),
                    "formal_auroc": round(astat["formal_auroc"], 6),
                    "formal_retention_vs_full": round(astat["formal_auroc_retention_vs_full"], 6),
                    "mean_signed_margin": round(astat["mean_signed_margin"], 6),
                    "mean_transfer_rescale_factor": round(astat["mean_transfer_rescale_factor"], 6),
                    "mean_norm_ratio_vs_full": round(astat["mean_norm_ratio_vs_full"], 6),
                }
            )

        b2_spec = _summarize_per_item_j_kl_spectrum(jac_list, k_item_vals, k_glob_vals)
        b2_entry = {
            "procrustes_train_cos": float(proc_b2.metadata["train_cos_mean"]),
            "procrustes_heldout_cos": proc_b2_diag["heldout_80_20_cos_mean"],
            "procrustes_out_of_span_energy_A": proc_b2_diag["eval_out_of_span_energy_A"],
            "procrustes_effective_rank": int(proc_b2.rank),
            "full_rank_ge_2048": bool(int(proc_b2.rank) >= 2048),
            "procrustes_calibration": proc_b2_diag,
            "per_item_j_kl_spectrum": b2_spec,
            "per_item_m1024_audit": donor_bundle["per_item_1024_audit"].get(l_a),
            "global_fisher_spectrum": {
                "n_cal_prompts": int(g_fisher["n_cal_prompts"]),
                "rank": int(g_fisher["rank"]),
                "effective_rank": float(g_fisher["effective_rank"]),
                "k_star_90": g_fisher["k_star_90"],
                "k_star_95": g_fisher["k_star_95"],
                "k_star_99": g_fisher["k_star_99"],
                "cal_E_JKL_by_k": {
                    f"k{k}": float(g_fisher["E_curve"][min(k, int(g_fisher["E_curve"].shape[0])) - 1].item())
                    for k in k_glob_vals
                },
                "oos_test_E_JKL_by_k": b2_spec["global_oos_E_JKL_captured"].get("global_fisher_j_kl", {}),
            },
            "global_mb_spectrum": {
                "n_cal_prompts": int(g_mb["n_cal_prompts"]),
                "m_vocab_words": int(g_mb["m_vocab_words"]),
                "rank": int(g_mb["rank"]),
                "effective_rank": float(g_mb["effective_rank"]),
                "vocab_mean_prob_mass_covered": float(g_mb["vocab_mean_prob_mass_covered"]),
                "k_star_90": g_mb["k_star_90"],
                "k_star_95": g_mb["k_star_95"],
                "k_star_99": g_mb["k_star_99"],
                "E_J_MB_by_k": {
                    f"k{k}": float(g_mb["E_curve"][min(k, int(g_mb["E_curve"].shape[0])) - 1].item())
                    for k in k_glob_vals
                },
                "oos_test_E_JKL_by_k": b2_spec["global_oos_E_JKL_captured"].get("global_mb_jacobian", {}),
            },
            "subspace_diagnostics": built["subspace_diagnostics"],
            "arms": b2_arms_summary,
        }
        b2_summary["by_donor_layer"][l_key] = b2_entry

        criterion_by_layer[l_key_b1] = _evaluate_criterion_c_h1(
            b1_layer_entry=b1_summary["by_donor_layer"][l_key_b1],
            b2_layer_entry=b2_entry,
            k_per_item=k_item_vals,
            k_global=k_glob_vals,
        )

    return {
        "summary": {
            "B1_factual_2hop": b1_summary,
            "B2_nonverbal_probe": b2_summary,
            "criterion_c_h1": criterion_by_layer,
        },
        "details": detail_rows,
    }


# ===========================================================================
# 8. CLI & Sequential 2-Stage Orchestrator
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave-3 Track C: Workspace Dissociation — Exact J_KL High-Rank Sweep (v2)"
    )
    p.add_argument("--model-a", default="NousResearch/Meta-Llama-3.1-8B", help="Donor Model A")
    p.add_argument("--model-b", default="Qwen/Qwen2.5-7B", help="Recipient Model B")
    p.add_argument("--layers-a", default="20,24", help="Donor Model A layers")
    p.add_argument("--layer-b-mid", type=int, default=11, help="Recipient Model B injection layer")
    p.add_argument("--layer-b-probe-offset", type=int, default=4, help="Downstream probe offset L_mid + offset")
    p.add_argument("--top-m-kl", type=int, default=256, help="Top-m probability tokens for per-item exact J_KL")
    p.add_argument("--top-m-global", type=int, default=1025, help="Fixed top-M vocab words for Murphy-Brostow global J_global")
    p.add_argument("--k-per-item", default="16,32,64,128,256", help="Per-item exact J_KL rank sweep")
    p.add_argument("--k-global", default="32,128,256,512,1024", help="Global J_KL Fisher & MB rank sweep")
    p.add_argument("--vjp-chunk-size", type=int, default=32, help="Chunk size for batched VJPs (is_grads_batched=True)")
    p.add_argument("--no-batched-vjp", action="store_true", help="Disable batched VJP (use loop-of-backward)")
    p.add_argument("--n-b1-items", type=int, default=80, help="Number of B1 curated 2-hop test items")
    p.add_argument("--n-b1-fit", type=int, default=3000, help="Full-rank PopQA POOL_FIT count for B1 Procrustes (>=2500)")
    p.add_argument("--n-neutral-fit", type=int, default=3600, help="Aligned neutral tokens for B2 Procrustes")
    p.add_argument("--n-global-fisher-cal", type=int, default=32, help="Held-out neutral passages for global KL Fisher")
    p.add_argument("--n-global-mb-cal", type=int, default=16, help="Held-out neutral passages for Murphy-Brostow J_global")
    p.add_argument("--n-per-item-1024-audit", type=int, default=12, help="Stratified subset size for m=1024 vs m=256 audit")
    p.add_argument("--batch-size", type=int, default=16, help="Forward batch size")
    p.add_argument("--device", default="auto", help="Compute device ('auto', 'cuda', 'cpu')")
    p.add_argument("--linalg-device", default="auto", help="fp64 SVD device ('auto', 'cpu', 'cuda')")
    p.add_argument("--donor-dtype", default="auto", help="Donor Model A dtype ('auto' -> fp32 on >=44GB GPU, 'float32', 'bfloat16')")
    p.add_argument("--recipient-dtype", default="bfloat16", help="Recipient Model B dtype ('bfloat16' or 'float32')")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--output-dir", default="results/wave3_frontier/track_c_jspace_v2", help="Output directory")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run tiny synthetic end-to-end CPU verification (<5s)")
    return p.parse_args(argv)


def run_jspace_sweep_v2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Track C 2-stage sequential sweep (Donor A -> free -> Recipient B) and persist artifacts."""
    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu") if args.dryrun_synthetic else resolve_compute_device(args.device)
    linalg_dev = resolve_track_c_linalg_device(
        device, args.linalg_device, dryrun_synthetic=bool(args.dryrun_synthetic)
    )
    donor_dtype = resolve_donor_dtype(
        args.donor_dtype, device, dryrun_synthetic=bool(args.dryrun_synthetic)
    )
    recip_dtype = (
        torch.float32
        if args.dryrun_synthetic
        else resolve_model_dtype(args.recipient_dtype, device)
    )

    # Build & verify strictly disjoint corpora
    concept_corpus = build_24_concept_corpus(seed=int(args.seed))
    nonverbal_items = build_nonverbalized_state_corpus()
    forbidden_for_neutral = (
        list(concept_corpus["A_discover_texts"])
        + list(concept_corpus["B_eval_texts"])
        + [nv.text for nv in nonverbal_items]
    )
    neutral_passages, neutral_corpus_source = load_neutral_calibration_corpus(
        target_tokens=int(args.n_neutral_fit),
        dryrun_synthetic=bool(args.dryrun_synthetic),
        seed=int(args.seed),
        forbidden_texts=forbidden_for_neutral,
    )
    assert_zero_corpus_overlap(concept_corpus, neutral_passages, nonverbal_items)

    if args.dryrun_synthetic:
        layers_a = [3, 4]
        layer_b_mid = 2
        layer_b_probe_offset = 2
        n_b1_items = min(4, int(args.n_b1_items))
        n_b1_fit = min(64, int(args.n_b1_fit))
        n_neutral_fit = min(96, int(args.n_neutral_fit))
        top_m_kl = min(64, int(args.top_m_kl))
        top_m_global = min(64, int(args.top_m_global))
        k_per_item = [4, 8, 16, 32, 48]
        k_global = [4, 8, 16, 32, 48]
        n_global_fisher_cal = min(4, int(args.n_global_fisher_cal))
        n_global_mb_cal = min(3, int(args.n_global_mb_cal))
        n_per_item_1024_audit = min(2, int(args.n_per_item_1024_audit))
        eval_max_new = 2
        # 5 pairs per attribute = 30 items total (exact 5-fold pair-grouped CV on all 3 attributes!)
        nonverbal_eval = [nv for nv in nonverbal_items if nv.pair_id < 5]
        model_a_syn, tok_a, model_b_syn, tok_b, _ = build_synthetic_probe3_models(
            device=device, dtype=donor_dtype, target_moe=False, seed=int(args.seed)
        )
        b1_data = build_track_c_b1_items_and_fit_pool(
            dryrun_synthetic=True, n_test=n_b1_items, n_fit=n_b1_fit, seed=int(args.seed)
        )
    else:
        layers_a = _parse_int_list(args.layers_a)
        layer_b_mid = int(args.layer_b_mid)
        layer_b_probe_offset = int(args.layer_b_probe_offset)
        n_b1_items = int(args.n_b1_items)
        n_b1_fit = int(args.n_b1_fit)
        n_neutral_fit = int(args.n_neutral_fit)
        top_m_kl = int(args.top_m_kl)
        top_m_global = int(args.top_m_global)
        k_per_item = _parse_int_list(args.k_per_item)
        k_global = _parse_int_list(args.k_global)
        n_global_fisher_cal = int(args.n_global_fisher_cal)
        n_global_mb_cal = int(args.n_global_mb_cal)
        n_per_item_1024_audit = int(args.n_per_item_1024_audit)
        eval_max_new = EVAL_MAX_NEW_TOKENS
        nonverbal_eval = nonverbal_items
        tok_a = load_hf_tokenizer_clean(args.model_a)
        tok_b = load_hf_tokenizer_clean(args.model_b)
        b1_data = build_track_c_b1_items_and_fit_pool(
            dryrun_synthetic=False, n_test=n_b1_items, n_fit=n_b1_fit, seed=int(args.seed)
        )

    neutral_align_ab = align_word_end_tokens_across_tokenizers(
        neutral_passages, tok_a, tok_b, max_pairs=n_neutral_fit
    )

    config_block: dict[str, Any] = {
        "model_a": "synthetic_a" if args.dryrun_synthetic else args.model_a,
        "model_b": "synthetic_b" if args.dryrun_synthetic else args.model_b,
        "layers_a": layers_a,
        "layer_b_mid": layer_b_mid,
        "layer_b_probe_offset": layer_b_probe_offset,
        "top_m_kl": top_m_kl,
        "top_m_global": top_m_global,
        "k_per_item": k_per_item,
        "k_global": k_global,
        "vjp_chunk_size": int(args.vjp_chunk_size),
        "use_batched_vjp": not bool(args.no_batched_vjp),
        "n_b1_items": len(b1_data["test_items"]),
        "n_b1_fit": len(b1_data["fit_records"]),
        "b1_fit_stats": b1_data["fit_stats"],
        "n_b2_items": len(nonverbal_eval),
        "n_neutral_fit_requested": n_neutral_fit,
        "n_neutral_fit_aligned": int(neutral_align_ab["n_pairs"]),
        "neutral_corpus_source": neutral_corpus_source,
        "n_global_fisher_cal": n_global_fisher_cal,
        "n_global_mb_cal": n_global_mb_cal,
        "n_per_item_1024_audit": n_per_item_1024_audit,
        "device": str(device),
        "linalg_device": str(linalg_dev),
        "donor_dtype": str(donor_dtype),
        "recipient_dtype": str(recip_dtype),
        "seed": int(args.seed),
        "dryrun_synthetic": bool(args.dryrun_synthetic),
    }

    # -----------------------------------------------------------------------
    # STAGE 1: Donor Model A (fp32 on >=44 GB GPU) -> Extract Exact J_KL & J_global
    # -----------------------------------------------------------------------
    print(
        f"[Track C / Stage 1] Loading Donor Model A ({config_block['model_a']}) on "
        f"{device} (dtype={donor_dtype}, linalg_dev={linalg_dev})...",
        flush=True,
    )
    model_a = (
        model_a_syn
        if args.dryrun_synthetic
        else load_hf_causal_lm_clean(args.model_a, device, donor_dtype)
    )
    donor_bundle = run_track_c_donor_stage(
        model_a,
        tok_a,
        b1_data=b1_data,
        nonverbal_items=nonverbal_eval,
        neutral_passages=neutral_passages,
        neutral_align_ab=neutral_align_ab,
        layers_a=layers_a,
        k_per_item=k_per_item,
        k_global=k_global,
        top_m_kl=top_m_kl,
        top_m_global=top_m_global,
        chunk_size=int(args.vjp_chunk_size),
        n_global_fisher_cal=n_global_fisher_cal,
        n_global_mb_cal=n_global_mb_cal,
        n_per_item_1024_audit=n_per_item_1024_audit,
        batch_size=int(args.batch_size),
        linalg_device=linalg_dev,
        use_batched_vjp=not bool(args.no_batched_vjp),
        seed=int(args.seed),
    )
    if not args.dryrun_synthetic:
        _free_model_memory(model_a)
        del model_a
        gc.collect()

    # -----------------------------------------------------------------------
    # STAGE 2: Recipient Model B -> Full-Rank Procrustes & orth_pad High-Rank Sweep
    # -----------------------------------------------------------------------
    print(
        f"[Track C / Stage 2] Loading Recipient Model B ({config_block['model_b']}) on "
        f"{device} (dtype={recip_dtype}, linalg_dev={linalg_dev})...",
        flush=True,
    )
    model_b = (
        model_b_syn
        if args.dryrun_synthetic
        else load_hf_causal_lm_clean(args.model_b, device, recip_dtype)
    )
    recip_res = run_track_c_recipient_stage(
        model_b,
        tok_b,
        donor_bundle=donor_bundle,
        b1_data=b1_data,
        nonverbal_items=nonverbal_eval,
        neutral_align_ab=neutral_align_ab,
        layers_a=layers_a,
        layer_b_mid=layer_b_mid,
        layer_b_probe_offset=layer_b_probe_offset,
        k_per_item=k_per_item,
        k_global=k_global,
        seed=int(args.seed),
        batch_size=int(args.batch_size),
        max_new_tokens=eval_max_new,
        linalg_device=linalg_dev,
        dryrun_synthetic=bool(args.dryrun_synthetic),
    )
    if not args.dryrun_synthetic:
        _free_model_memory(model_b)
        del model_b
        gc.collect()

    elapsed_s = round(float(time.perf_counter() - t0), 3)
    summary_out: dict[str, Any] = {
        "config": config_block,
        "elapsed_seconds": elapsed_s,
        "results": recip_res["summary"],
    }
    _assert_all_finite_json(summary_out)
    _assert_all_finite_json(recip_res["details"])

    summary_path = out_dir / "jspace_sweep_v2_summary.json"
    details_path = out_dir / "jspace_sweep_v2_details.jsonl"
    atomic_write_json(summary_path, summary_out)
    atomic_write_jsonl(details_path, recip_res["details"])
    print(
        f"[Track C Done] Saved {summary_path} and {details_path} "
        f"({len(recip_res['details'])} rows) in {elapsed_s:.2f}s.",
        flush=True,
    )
    return summary_out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_jspace_sweep_v2(args)


if __name__ == "__main__":
    main()
