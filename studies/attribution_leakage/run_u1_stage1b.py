#!/usr/bin/env python3
"""Stage-1B Multi-Layer Circuit Benchmark Runner (`SVA` + `MIB IOI` across `Llama-3.1-8B` & `Gemma-2-2B`).

Evaluates Attribution-Faithfulness Circularity across standard multi-layer 5-layer MLP circuit
discovery benchmarks under Logit-Diff Faithfulness (`F_LD`, `F_LD_band`), KL Faithfulness (`F_KL`),
paired Rademacher odd/even (`odd_m`, `even_m`, `odd_z_tilde_good`), and MIB `CPR`/`CMD` AUCs:

  - Model 1: `NousResearch/Meta-Llama-3.1-8B`, 5-layer band `[10, 12, 14, 16, 18]`
      Bases: `swiglu_mlp`, `sae_8x` (`fnlp/Llama3_1-8B-Base-LXM-8x`),
             `transcoder_8x` (`fnlp/Llama3_1-8B-Base-LXTC-8x`), `w_down_svd`
  - Model 2: `unsloth/gemma-2-2b`, 5-layer band `[4, 6, 8, 10, 12]`
      Bases: `geglu_mlp_postnorm_lin`, `sae_16k` (`google/gemma-scope-2b-pt-mlp`),
             `transcoder_16k` (`google/gemma-scope-2b-pt-transcoders`, auto `ln2_norm` vs `ln2_unit_rms`),
             `w_down_svd`
  - Benchmarks (`n_eval=100` each): `sva` (balanced `simple`/`nounpp`/`rc_attractor`), `mib_ioi`
  - Pooled multi-layer budgets `K_total`: `[32, 128, 512]`
  - All 12 selectors covering all 3 aggregation regimes:
      1. Per-item label-free cures: `blind`, `unsup_jlens`
      2. Per-item circular selectors: `atp_signed`, `atp_unsigned`, `relp_1bwd_no_ah`,
         `relp_1bwd_ah`, `ig_10`
      3. Dataset-level in-sample vs strictly held-out 2-fold CV (`S_K^global(train) -> test`):
         `atp_insample`, `atp_prompt_split`, `relp_insample`, `relp_prompt_split`,
         `ig10_prompt_split`
  - All 6 variants per `(basis, selector, K_total)`:
      `native`, `q2pi_D_raw`, `q2pi_D_norm_matched`, `q_resid_d_norm_matched`,
      `pure_noise_raw`, `pure_noise_norm_matched`

Includes atomic per-unit checkpointing + exact `--resume`, strict Gate-4 parity verification
(`verify_stage1b_parity`, writing `gate4_stage1b_parity_report.json`), and markdown reporting
(`write_stage1b_report`, writing `stage1b_report.md`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.hooks import _ensure_adapter, make_q2pi_transform
from studies.keygraft.lib.models import get_effective_rmsnorm_weight_fp32
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.rapid_probes.probe_plato_relay import (
    _free_model_memory,
    _get_input_device,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
    resolve_compute_device,
    resolve_model_dtype,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    SyntheticGemma2CausalLM,
    _PlatoV2SyntheticTokenizer,
)

from studies.attribution_leakage.basis_algebra import (
    LinearizedPostFFNBasis,
    materialize_orthogonal_matrix,
    solve_min_norm_dict_coords,
)
from studies.attribution_leakage.benchmarks import (
    load_mib_ioi_dataset,
    load_sva_dataset,
)
from studies.attribution_leakage.multilayer_circuits import (
    STAGE1B_SCHEMA_VERSION,
    STAGE1B_SELECTORS,
    STAGE1B_VARIANTS,
    LayerBasisSpec,
    MultiLayerAttributionSignals,
    MultiLayerBasisContext,
    MultiLayerCircuitEvaluator,
    _verify_single_token_pair,
    compute_mib_cpr_cmd,
    compute_multilayer_selector_arms,
    prepare_contrastive_pairs,
)
from studies.attribution_leakage.sae_transcoders import (
    GemmaScopeJumpReLUSAE,
    LoadedDictionary,
    build_synthetic_dictionary,
    load_gemma_scope_2b_transcoder,
    load_llama_scope_sae,
    load_llama_scope_transcoder,
)

configure_blas_threads(8)


# ===========================================================================
# 1. Stage-1B Model & Basis Registry
# ===========================================================================

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "llama3_8b": {
        "hf_id": "NousResearch/Meta-Llama-3.1-8B",
        "synthetic_id": "synthetic_llama3_8b",
        "family": "llama",
        "layers": (10, 12, 14, 16, 18),
        "synthetic_layers": (1, 2, 3, 4, 5),
        "bases": ("swiglu_mlp", "sae_8x", "transcoder_8x", "w_down_svd"),
    },
    "gemma2_2b": {
        "hf_id": "unsloth/gemma-2-2b",
        "synthetic_id": "synthetic_gemma2_2b",
        "family": "gemma2",
        "layers": (4, 6, 8, 10, 12),
        "synthetic_layers": (1, 2, 3, 4, 5),
        "bases": ("geglu_mlp_postnorm_lin", "sae_16k", "transcoder_16k", "w_down_svd"),
    },
}

DEFAULT_BENCHMARKS: tuple[str, ...] = ("sva", "mib_ioi")
DEFAULT_K_GRID: tuple[int, ...] = (32, 128, 512)

# Verified/preferred L0 search window for google/gemma-scope-2b-pt-mlp
GEMMA_SCOPE_2B_MLP_REPO = "google/gemma-scope-2b-pt-mlp"


# ===========================================================================
# 2. Small Utilities, JSON Sanitization, & Atomic Checkpoint Helpers
# ===========================================================================


def _slugify(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val)).strip("_")


def _parse_csv_str(raw: str) -> list[str]:
    vals = [tok.strip() for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty CSV strings, got {raw!r}")
    return vals


def _parse_csv_int(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty CSV integers, got {raw!r}")
    return vals


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return _sanitize_for_json(obj.item())
        return [_sanitize_for_json(v) for v in obj.detach().cpu().tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                continue
            out[str(k)] = _sanitize_for_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unit_slug(model_name: str, benchmark: str, basis: str) -> str:
    return f"stage1b__{_slugify(model_name)}__{_slugify(benchmark)}__{_slugify(basis)}"


def _checkpoint_paths(ckpt_dir: Path, slug: str) -> tuple[Path, Path]:
    return ckpt_dir / f"unit_{slug}.done.json", ckpt_dir / f"unit_{slug}.per_item.jsonl"


def _checkpoint_is_complete(ckpt_dir: Path, slug: str) -> bool:
    done_p, jl_p = _checkpoint_paths(ckpt_dir, slug)
    return done_p.is_file() and jl_p.is_file()


def _load_checkpoint_unit(ckpt_dir: Path, slug: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    done_p, jl_p = _checkpoint_paths(ckpt_dir, slug)
    payload = json.loads(done_p.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    with jl_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return payload, rows


def _save_checkpoint_unit(
    ckpt_dir: Path,
    slug: str,
    payload: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    done_p, jl_p = _checkpoint_paths(ckpt_dir, slug)
    # Write per-item JSONL FIRST, then atomic .done.json commit sentinel LAST
    atomic_write_jsonl(jl_p, rows)
    atomic_write_json(done_p, _sanitize_for_json(payload))


# ===========================================================================
# 3. Gemma-Scope 2B MLP SAE Loader (`google/gemma-scope-2b-pt-mlp`)
# ===========================================================================


def _discover_gemma2b_mlp_l0_dir(
    layer: int,
    width_dir: str = "width_16k",
    *,
    l0_min: int = 55,
    l0_max: int = 110,
    target_l0: int = 80,
) -> str:
    """Auto-discover closest `average_l0_*` directory near `[55, 110]` on `google/gemma-scope-2b-pt-mlp`."""
    from huggingface_hub import HfApi

    api = HfApi()
    parent = f"layer_{int(layer)}/{width_dir}"
    entries = list(api.list_repo_tree(GEMMA_SCOPE_2B_MLP_REPO, path_in_repo=parent))
    cands: list[tuple[int, str]] = []
    for entry in entries:
        name = Path(entry.path).name
        m = re.fullmatch(r"average_l0_(\d+)", name)
        if m:
            cands.append((int(m.group(1)), name))
    if not cands:
        raise RuntimeError(f"No average_l0_* directories found under {GEMMA_SCOPE_2B_MLP_REPO}/{parent}")
    in_band = [c for c in cands if int(l0_min) <= c[0] <= int(l0_max)]
    pool = in_band if in_band else cands
    pool.sort(key=lambda pair: (abs(pair[0] - int(target_l0)), pair[0]))
    return pool[0][1]


def load_gemma_scope_2b_mlp_sae(
    layer: int,
    *,
    width_dir: str = "width_16k",
    target_l0: int = 80,
    device: torch.device | str = "cpu",
) -> LoadedDictionary:
    """Load official Google DeepMind `google/gemma-scope-2b-pt-mlp` JumpReLU SAE."""
    l0_dir = _discover_gemma2b_mlp_l0_dir(int(layer), width_dir=width_dir, target_l0=target_l0)
    folder = f"layer_{int(layer)}/{width_dir}/{l0_dir}"
    filename = f"{folder}/params.npz"
    spec = {
        "family": "gemma_scope_2b_mlp",
        "repo_id": GEMMA_SCOPE_2B_MLP_REPO,
        "folder": folder,
        "filename": filename,
        "width_dir": width_dir,
        "l0_dir": l0_dir,
        "site": "mlp_out",
    }
    sae = GemmaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=GEMMA_SCOPE_2B_MLP_REPO,
        filename=filename,
        device=device,
        metadata=spec,
    )
    return LoadedDictionary(
        name=f"gemma_scope_2b_L{int(layer)}_mlp_out_16k_{l0_dir}",
        family="gemma_scope_2b_mlp",
        site="mlp_out",
        layer=int(layer),
        d_model=sae.d_model,
        d_sae=sae.d_sae,
        kind="sae",
        sae_obj=sae,
        metadata={**spec, **sae.metadata},
    )


# ===========================================================================
# 4. Synthetic Model Builder & Contrastive Calibration (`--dryrun-synthetic`)
# ===========================================================================


def _build_synthetic_stage1b_model(
    family: str,
    *,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    tag: str,
) -> tuple[nn.Module, Any]:
    tok = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=512)
    d_mlp = int(d_model * 2)
    if family == "gemma2":
        model: nn.Module = SyntheticGemma2CausalLM(
            vocab_size=512,
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_layers=6,
            num_heads=4,
            final_logit_softcapping=30.0,
            seed_tag=f"u1_s1b_gemma2_{tag}_s{seed}",
        ).to(device=device, dtype=dtype)
    elif family == "llama":
        model = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"u1_s1b_llama_{tag}_s{seed}",
        ).to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported synthetic family {family!r}")
    model.eval()
    return model, tok


@torch.no_grad()
def calibrate_synthetic_lm_head_for_benchmark(
    model: nn.Module,
    tokenizer: Any,
    benchmark: str,
    *,
    n_pairs: int,
    seed: int,
) -> dict[str, Any]:
    """Calibrate synthetic model's `lm_head` so clean/corrupt benchmark pairs pass MIB/SVA filtering.

    Leaves all transformer layers untouched and solves a tiny exact fp64 ridge update on `lm_head.weight`
    so `logit(good) > logit(bad)` on clean prompts and `logit(bad) > logit(good)` on corrupt prompts.
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    lm_head = adapter.lm_head
    if lm_head is None:
        return {"calibrated": False, "reason": "no_lm_head"}

    raw_pool = (
        load_sva_dataset(n_eval=max(n_pairs * 2, 24), construction="mixed", tokenizer=None, synthetic=True, seed=seed)
        if benchmark == "sva"
        else load_mib_ioi_dataset(
            n_eval=max(n_pairs * 2, 24), split="dev", tokenizer=None, synthetic=True, seed=seed
        )
    )
    verified = []
    seen = set()
    for r in raw_pool:
        k = (r.p_clean, r.p_corrupt, r.gold_answer, r.corrupt_answer)
        if k in seen:
            continue
        it = _verify_single_token_pair(r, tokenizer)
        if it is not None:
            seen.add(k)
            verified.append(it)

    d_model = int(adapter.d_model)
    max_unique_prompts = max(4, d_model - 4)
    prompt_pos: dict[str, set[int]] = defaultdict(set)
    prompt_neg: dict[str, set[int]] = defaultdict(set)
    prompt_order: list[str] = []

    def _add_target(p: str, pos_t: int, neg_t: int) -> bool:
        if p not in prompt_pos and len(prompt_order) >= max_unique_prompts:
            return False
        if p not in prompt_pos:
            prompt_order.append(p)
        prompt_pos[p].add(int(pos_t))
        prompt_neg[p].add(int(neg_t))
        return True

    n_used_pairs = 0
    for it in verified:
        if n_used_pairs >= int(n_pairs):
            break
        # Ensure both prompts fit within d_model - 4 capacity
        need_new = int(it.p_clean not in prompt_pos) + int(it.p_corrupt not in prompt_pos)
        if len(prompt_order) + need_new > max_unique_prompts:
            break
        _add_target(it.p_clean, it.good_tid, it.bad_tid)
        _add_target(it.p_corrupt, it.bad_tid, it.good_tid)
        n_used_pairs += 1

    if not prompt_order:
        return {"calibrated": False, "reason": "empty_prompts"}

    captured: list[torch.Tensor] = []

    def _cap_pre(mod: nn.Module, inp: tuple[Any, ...]) -> None:
        captured.append(inp[0][:, -1, :].detach().float().cpu())

    h = lm_head.register_forward_pre_hook(_cap_pre)
    try:
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        for p in prompt_order:
            ids = list(tokenizer(p, add_special_tokens=True)["input_ids"])
            inp_t = torch.tensor([ids], device=in_dev, dtype=torch.long)
            attn_t = (inp_t != pad_id).long()
            model(inp_t, attention_mask=attn_t, use_cache=False)
    finally:
        h.remove()

    H = torch.cat(captured, dim=0).to(dtype=torch.float64)  # [M, d]
    W0 = lm_head.weight.detach().to(device="cpu", dtype=torch.float64)  # [V, d]
    M, V = int(H.shape[0]), int(W0.shape[0])
    Y = H @ W0.transpose(0, 1)
    for i, p in enumerate(prompt_order):
        for tid in prompt_neg[p]:
            if 0 <= tid < V and tid not in prompt_pos[p]:
                Y[i, tid] = -4.0
        for tid in prompt_pos[p]:
            if 0 <= tid < V:
                Y[i, tid] = 6.0

    R = Y - (H @ W0.transpose(0, 1))
    gram = H @ H.transpose(0, 1)
    ridge = 1e-4 * float(torch.diag(gram).mean().clamp_min(1e-8).item())
    coeff = torch.linalg.solve(gram + ridge * torch.eye(M, dtype=torch.float64), R)
    dW_T = H.transpose(0, 1) @ coeff
    W_new = (W0 + dW_T.transpose(0, 1)).to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)
    lm_head.weight.copy_(W_new)

    return {
        "calibrated": True,
        "benchmark": benchmark,
        "n_pairs": int(n_used_pairs),
        "n_unique_prompts": int(M),
        "d_model": int(d_model),
    }


# ===========================================================================
# 5. Multi-Layer Basis Builders (All 4 Bases per Model Family)
# ===========================================================================


def _make_q_resid(layer: int, d_model: int, seed: int, tag: str, device: torch.device) -> tuple[torch.Tensor, float]:
    q_tr = make_q2pi_transform(layer_idx=layer, d_act=d_model, seed=seed, tag=tag, device=device)
    q_mat = materialize_orthogonal_matrix(q_tr, device=device)
    orth_err = float(
        (
            torch.linalg.norm(q_mat.transpose(0, 1) @ q_mat - torch.eye(d_model, device=device))
            / math.sqrt(float(d_model))
        ).item()
    )
    if orth_err >= 1e-4:
        raise AssertionError(f"Q_resid orthogonality FAILED ({tag}, L{layer}): err={orth_err:.3e}")
    return q_mat, orth_err


@torch.no_grad()
def _fit_w_down_svd(w_down: torch.Tensor, linalg_dev: torch.device, out_dev: torch.device) -> torch.Tensor:
    svd_dev = torch.device("cpu") if linalg_dev.type == "mps" else linalg_dev
    u64, _, _ = torch.linalg.svd(w_down.detach().to(device=svd_dev, dtype=torch.float64), full_matrices=False)
    return u64.to(device=out_dev, dtype=torch.float32).contiguous()


@torch.no_grad()
def build_multilayer_basis_context(
    *,
    evaluator: MultiLayerCircuitEvaluator,
    model_key: str,
    model_family: str,
    benchmark: str,
    basis_name: str,
    seed: int,
    is_synthetic: bool,
) -> tuple[MultiLayerBasisContext, dict[str, Any]]:
    """Construct 5-layer `MultiLayerBasisContext` + per-layer reconstruction/FVU diagnostics.

    Immediately offloads/deletes SAE and Transcoder encoders after encoding each layer to keep
    peak VRAM low across the entire 5-layer band!
    """
    in_dev = evaluator.in_dev
    linalg_dev = torch.device(resolve_linalg_device(in_dev))
    layers = evaluator.layers
    d_model = evaluator.d_model

    layer_bases: dict[int, LayerBasisSpec] = {}
    per_layer_diag: dict[str, Any] = {}

    for l_idx in layers:
        st = evaluator.layer_states[l_idx]
        spec = evaluator.layer_specs[l_idx]
        q_resid_mat, q_orth_err = _make_q_resid(
            l_idx,
            d_model,
            seed,
            tag=f"u1_s1b_{model_key}_{benchmark}_qres_L{l_idx}",
            device=in_dev,
        )
        delta_m_post = (st.clean_m_post - st.corrupt_m_post).to(device=in_dev, dtype=torch.float32)

        if basis_name == "swiglu_mlp":
            assert spec.dense_mlp is not None
            assert st.clean_mlp_acts is not None and st.corrupt_mlp_acts is not None
            w_down = spec.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            w_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
            w_unit = w_down / w_norms.unsqueeze(0)
            delta_a = (st.clean_mlp_acts - st.corrupt_mlp_acts).to(device=in_dev, dtype=torch.float32)
            dc = (delta_a * w_norms.unsqueeze(0)).cpu()
            dc_qr = solve_min_norm_dict_coords(w_unit, delta_m_post @ q_resid_mat, is_orthonormal=False).cpu()
            q2pi_tr = make_q2pi_transform(
                layer_idx=l_idx,
                d_act=int(w_unit.shape[1]),
                seed=seed,
                tag=f"u1_s1b_{model_key}_{benchmark}_swi_L{l_idx}",
                device=in_dev,
            )
            layer_bases[l_idx] = LayerBasisSpec(
                layer=l_idx,
                W_unit=w_unit,
                delta_c=dc,
                delta_c_qresid=dc_qr,
                Q_2pi_transform=q2pi_tr,
                Q_resid_mat=q_resid_mat,
                q_resid_orth_err=q_orth_err,
            )
            per_layer_diag[str(l_idx)] = {"d_basis": int(w_unit.shape[1]), "q_resid_orth_err": q_orth_err}

        elif basis_name == "geglu_mlp_postnorm_lin":
            assert spec.dense_mlp is not None and spec.post_ffn_norm is not None
            assert st.clean_mlp_acts is not None and st.corrupt_mlp_acts is not None
            gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
            gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)
            w_down = spec.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            w_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
            w_unit = w_down / w_norms.unsqueeze(0)
            m_corr_raw = st.corrupt_m_raw.to(device=in_dev, dtype=torch.float32)
            lin_b = LinearizedPostFFNBasis(
                w_unit,
                m_corr_raw,
                gamma_post,
                eps_post,
                normalize_columns=True,
                device=in_dev,
            )
            assert lin_b.nu is not None
            delta_a = (st.clean_mlp_acts - st.corrupt_mlp_acts).to(device=in_dev, dtype=torch.float32)
            dc_lin = ((delta_a * w_norms.unsqueeze(0)) * lin_b.nu).cpu()
            dy_lin_full = lin_b.decode_coords(dc_lin)
            dc_lin_qr = lin_b.solve_min_norm_coords(dy_lin_full @ q_resid_mat).cpu()
            lin_cos = float(F.cosine_similarity(delta_m_post, dy_lin_full, dim=-1).mean().item())
            q2pi_tr = make_q2pi_transform(
                layer_idx=l_idx,
                d_act=lin_b.d_basis,
                seed=seed,
                tag=f"u1_s1b_{model_key}_{benchmark}_geglu_lin_L{l_idx}",
                device=in_dev,
            )
            layer_bases[l_idx] = LayerBasisSpec(
                layer=l_idx,
                W_unit=None,
                delta_c=dc_lin,
                delta_c_qresid=dc_lin_qr,
                Q_2pi_transform=q2pi_tr,
                Q_resid_mat=q_resid_mat,
                q_resid_orth_err=q_orth_err,
                lin_post_basis=lin_b,
            )
            per_layer_diag[str(l_idx)] = {
                "d_basis": int(lin_b.d_basis),
                "linearization_cos": lin_cos,
                "q_resid_orth_err": q_orth_err,
            }

        elif basis_name == "w_down_svd":
            assert spec.dense_mlp is not None
            w_down = spec.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            u_svd = _fit_w_down_svd(w_down, linalg_dev=linalg_dev, out_dev=in_dev)
            dc = (delta_m_post @ u_svd).cpu()
            dc_qr = ((delta_m_post @ q_resid_mat) @ u_svd).cpu()
            q2pi_tr = make_q2pi_transform(
                layer_idx=l_idx,
                d_act=int(u_svd.shape[1]),
                seed=seed,
                tag=f"u1_s1b_{model_key}_{benchmark}_svd_L{l_idx}",
                device=in_dev,
            )
            layer_bases[l_idx] = LayerBasisSpec(
                layer=l_idx,
                W_unit=u_svd,
                delta_c=dc,
                delta_c_qresid=dc_qr,
                Q_2pi_transform=q2pi_tr,
                Q_resid_mat=q_resid_mat,
                q_resid_orth_err=q_orth_err,
            )
            per_layer_diag[str(l_idx)] = {"d_basis": int(u_svd.shape[1]), "q_resid_orth_err": q_orth_err}

        elif basis_name in ("sae_8x", "sae_16k"):
            if is_synthetic:
                d_syn = max(256, d_model * 4)
                loaded = build_synthetic_dictionary(
                    d_model,
                    d_syn,
                    kind="sae",
                    family=("gemma_scope_2b" if model_family == "gemma2" else "llama_scope"),
                    site="mlp_out",
                    layer=l_idx,
                    seed=seed + l_idx * 13,
                    device=in_dev,
                )
            elif basis_name == "sae_8x":
                loaded = load_llama_scope_sae(layer=l_idx, site="mlp_out", width_spec="8x", device=in_dev)
            else:
                loaded = load_gemma_scope_2b_mlp_sae(layer=l_idx, target_l0=80, device=in_dev)

            xc = st.clean_m_post.to(device=in_dev, dtype=torch.float32)
            xp = st.corrupt_m_post.to(device=in_dev, dtype=torch.float32)
            xc_hat, c_clean, m_clean_stats = loaded.forward_with_metrics(xc)
            xp_hat, c_corr, m_corr_stats = loaded.forward_with_metrics(xp)

            mu_x = xc.mean(dim=0, keepdim=True)
            xc_rot = mu_x + (xc - mu_x) @ q_resid_mat
            xp_rot = mu_x + (xp - mu_x) @ q_resid_mat
            _, c_clean_qr, m_qr_c = loaded.forward_with_metrics(xc_rot)
            _, c_corr_qr, m_qr_p = loaded.forward_with_metrics(xp_rot)

            s_diag: dict[str, Any] = {
                "sae_name": loaded.name,
                "d_basis": int(loaded.d_sae),
                "clean": m_clean_stats,
                "corrupt": m_corr_stats,
                "q_resid_clean": m_qr_c,
                "q_resid_corrupt": m_qr_p,
                "delta_recon_cos": float(
                    F.cosine_similarity(xc - xp, xc_hat - xp_hat, dim=-1).mean().item()
                ),
                "q_resid_orth_err": q_orth_err,
            }
            if model_family == "gemma2":
                m_raw_c = st.clean_m_raw.to(device=in_dev, dtype=torch.float32)
                _, _, m_raw_stats = loaded.forward_with_metrics(m_raw_c)
                s_diag["clean_fvu_m_post"] = float(m_clean_stats["fvu"])
                s_diag["clean_fvu_m_raw"] = float(m_raw_stats["fvu"])
                s_diag["m_post_beats_m_raw"] = bool(m_clean_stats["fvu"] < m_raw_stats["fvu"])
                if not is_synthetic and not (m_clean_stats["fvu"] < m_raw_stats["fvu"]):
                    raise AssertionError(
                        f"Gemma-2-2B SAE L{l_idx} FVU invariant FAILED: "
                        f"m_post={m_clean_stats['fvu']:.4f} >= m_raw={m_raw_stats['fvu']:.4f}"
                    )

            dc = (c_clean - c_corr).detach().cpu()
            dc_qr = (c_clean_qr - c_corr_qr).detach().cpu()
            loaded.offload_encoder(delete=True)
            w_unit = loaded.W_unit.detach()

            q2pi_tr = make_q2pi_transform(
                layer_idx=l_idx,
                d_act=int(loaded.d_sae),
                seed=seed,
                tag=f"u1_s1b_{model_key}_{benchmark}_{basis_name}_L{l_idx}",
                device=in_dev,
            )
            layer_bases[l_idx] = LayerBasisSpec(
                layer=l_idx,
                W_unit=w_unit,
                delta_c=dc,
                delta_c_qresid=dc_qr,
                Q_2pi_transform=q2pi_tr,
                Q_resid_mat=q_resid_mat,
                q_resid_orth_err=q_orth_err,
            )
            per_layer_diag[str(l_idx)] = s_diag
            del loaded

        elif basis_name in ("transcoder_8x", "transcoder_16k"):
            if is_synthetic:
                d_syn = max(256, d_model * 4)
                loaded_tc = build_synthetic_dictionary(
                    d_model,
                    d_syn,
                    kind="transcoder",
                    family=("gemma_scope_2b" if model_family == "gemma2" else "llama_scope"),
                    site="mlp_out",
                    layer=l_idx,
                    seed=seed + l_idx * 29 + 7,
                    device=in_dev,
                )
            elif basis_name == "transcoder_8x":
                loaded_tc = load_llama_scope_transcoder(layer=l_idx, width_spec="8x", device=in_dev)
            else:
                loaded_tc = load_gemma_scope_2b_transcoder(
                    layer=l_idx, width_spec="16k", target_l0=None, allow_hf_discovery=True, device=in_dev
                )

            y_clean = st.clean_m_post.to(device=in_dev, dtype=torch.float32)
            y_corr = st.corrupt_m_post.to(device=in_dev, dtype=torch.float32)

            # Auto-probe `ln2_norm` vs `ln2_unit_rms` for BOTH Llama-Scope LXTC & Gemma-Scope 2B
            # transcoders (both families use `fold_ln=True` unit-RMS pre-MLP inputs!).
            x_norm_c = st.clean_ln2_norm.to(device=in_dev, dtype=torch.float32)
            x_unit_c = st.clean_ln2_unit_rms.to(device=in_dev, dtype=torch.float32)
            yc_hat_n, c_c_n, m_n = loaded_tc.forward_with_metrics(x_norm_c, target_y=y_clean)
            yc_hat_u, c_c_u, m_u = loaded_tc.forward_with_metrics(x_unit_c, target_y=y_clean)
            fvu_n = float(m_n["fvu"])
            fvu_u = float(m_u["fvu"])
            if math.isfinite(fvu_u) and ((not math.isfinite(fvu_n)) or (fvu_u + 1e-6 < fvu_n)):
                chosen_in = "ln2_unit_rms"
                yc_hat, c_clean, m_clean_stats = yc_hat_u, c_c_u, m_u
                x_corr_use = st.corrupt_ln2_unit_rms.to(device=in_dev, dtype=torch.float32)
            else:
                chosen_in = "ln2_norm"
                yc_hat, c_clean, m_clean_stats = yc_hat_n, c_c_n, m_n
                x_corr_use = st.corrupt_ln2_norm.to(device=in_dev, dtype=torch.float32)
            yp_hat, c_corr, m_corr_stats = loaded_tc.forward_with_metrics(x_corr_use, target_y=y_corr)
            tc_in_diag = {
                "chosen_input_site": chosen_in,
                "fvu_ln2_norm": fvu_n,
                "fvu_ln2_unit_rms": fvu_u,
            }

            clean_fvu_tc = float(m_clean_stats["fvu"])
            clean_cos_tc = float(m_clean_stats["mean_cos"])
            clean_l0_tc = float(m_clean_stats["mean_l0"])
            if not is_synthetic:
                print(
                    f"  [Transcoder Check] {basis_name} L{l_idx} | hook={chosen_in} | "
                    f"fvu(norm={fvu_n:.4f}, unit_rms={fvu_u:.4f}) | "
                    f"clean_fvu={clean_fvu_tc:.4f} cos={clean_cos_tc:.4f} L0={clean_l0_tc:.1f}",
                    flush=True,
                )
                # Note: On single-template benchmarks (e.g. MIB IOI where every item shares the
                # same final token), centered Var(y) is tiny so centered FVU can exceed 1.0 even
                # when reconstruction cosine (~0.55-0.85) and L0 (~40-120) are completely healthy.
                # Fail loudly only on non-finite FVU, broken cosine (<=0.35), or dead L0 (<=1.0).
                if (
                    (not math.isfinite(clean_fvu_tc))
                    or clean_cos_tc <= 0.35
                    or clean_l0_tc <= 1.0
                ):
                    raise AssertionError(
                        f"Transcoder {basis_name} L{l_idx} broken reconstruction / hook mismatch: "
                        f"fvu={clean_fvu_tc:.4f} cos={clean_cos_tc:.4f} L0={clean_l0_tc:.1f} "
                        f"(diag={tc_in_diag})"
                    )
                if clean_fvu_tc >= 0.85:
                    print(
                        f"  [WARN Transcoder] {basis_name} L{l_idx}: centered FVU={clean_fvu_tc:.4f} "
                        f"(expected on narrow-template prompts; cos={clean_cos_tc:.4f}, L0={clean_l0_tc:.1f}, "
                        f"hook={chosen_in} beats alt).",
                        flush=True,
                    )

            dc = (c_clean - c_corr).detach().cpu()
            dy_tc_full = (yc_hat - yp_hat).detach()
            loaded_tc.offload_encoder(delete=True)
            w_unit = loaded_tc.W_unit.detach()

            # Exact Q_resid-rotated transcoder output dictionary coordinates (zero nullspace leakage)
            dc_qr = solve_min_norm_dict_coords(
                w_unit, dy_tc_full @ q_resid_mat, is_orthonormal=False
            ).cpu()

            q2pi_tr = make_q2pi_transform(
                layer_idx=l_idx,
                d_act=int(loaded_tc.d_sae),
                seed=seed,
                tag=f"u1_s1b_{model_key}_{benchmark}_{basis_name}_L{l_idx}",
                device=in_dev,
            )
            layer_bases[l_idx] = LayerBasisSpec(
                layer=l_idx,
                W_unit=w_unit,
                delta_c=dc,
                delta_c_qresid=dc_qr,
                Q_2pi_transform=q2pi_tr,
                Q_resid_mat=q_resid_mat,
                q_resid_orth_err=q_orth_err,
            )
            per_layer_diag[str(l_idx)] = {
                "tc_name": loaded_tc.name,
                "d_basis": int(loaded_tc.d_sae),
                **tc_in_diag,
                "clean": m_clean_stats,
                "corrupt": m_corr_stats,
                "delta_recon_cos": float(
                    F.cosine_similarity(y_clean - y_corr, dy_tc_full, dim=-1).mean().item()
                ),
                "q_resid_orth_err": q_orth_err,
            }
            del loaded_tc

        else:
            raise ValueError(f"Unsupported basis_name={basis_name!r}")

    bctx = MultiLayerBasisContext(
        name=basis_name,
        layer_bases=layer_bases,
        compute_device=in_dev,
        pure_noise_seed_parts=("u1_stage1b_pn", model_key, benchmark, basis_name, seed),
    )
    return bctx, {
        "basis": basis_name,
        "d_model": int(bctx.d_model),
        "d_total": int(bctx.d_total),
        "layers": list(layers),
        "max_q_resid_orth_err": float(bctx.max_q_resid_orth_err),
        "per_layer": per_layer_diag,
    }


# ===========================================================================
# 6. Cell & Per-Item Row Construction + Unit Evaluation
# ===========================================================================


def _build_stage1b_cell_and_rows(
    *,
    model_name: str,
    model_family: str,
    benchmark: str,
    layers: Sequence[int],
    basis_name: str,
    selector: str,
    k_total: int,
    variant: str,
    d_model: int,
    d_total: int,
    is_synthetic: bool,
    q_resid_orth_err: float,
    prefix_cache_parity_ok: bool,
    ig10_completeness_ok: bool,
    filter_pass_rate: float,
    ev: Mapping[str, Any],
    sel_stats: Mapping[str, Any],
    items: Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summ = ev["summary"]
    pi = ev["per_item"]
    n_items = int(summ["n_items"])

    cell: dict[str, Any] = {
        "model": str(model_name),
        "model_family": str(model_family),
        "benchmark": str(benchmark),
        "layers": [int(l) for l in layers],
        "basis": str(basis_name),
        "selector": str(selector),
        "k_total": int(k_total),
        "variant": str(variant),
        "d_model": int(d_model),
        "d_total": int(d_total),
        "n_items": n_items,
        "paired": bool(summ["paired"]),
        "is_synthetic": bool(is_synthetic),
        "q_resid_orth_err": float(q_resid_orth_err),
        "prefix_cache_parity_ok": bool(prefix_cache_parity_ok),
        "ig10_completeness_ok": bool(ig10_completeness_ok),
        "filter_pass_rate": float(filter_pass_rate),
        "max_norm_mismatch": float(sel_stats["max_norm_mismatch"]),
        "mean_raw_norm": float(sel_stats["mean_raw_norm"]),
        "mean_matched_norm": float(sel_stats["mean_matched_norm"]),
        "mean_scale": float(sel_stats["mean_scale"]),
        "n_zero_write_items": int(sel_stats["n_zero_write_items"]),
        "mean_effective_nonzero_delta_c": float(sel_stats["mean_effective_nonzero_delta_c"]),
        "mean_total_nonzero_delta_c": float(sel_stats["mean_total_nonzero_delta_c"]),
        "frac_items_k_saturated": float(sel_stats["frac_items_k_saturated"]),
        "mean_k_per_layer": dict(sel_stats["mean_k_per_layer"]),
        "mean_norm_per_layer": dict(sel_stats["mean_norm_per_layer"]),
        "mean_cos_with_grad_atp": _opt_float(sel_stats["mean_cos_with_grad_atp"]),
        "mean_g_atp_dot_dx": _opt_float(sel_stats["mean_g_atp_dot_dx"]),
        "mean_cos_with_g_method": _opt_float(sel_stats["mean_cos_with_g_method"]),
        "mean_g_method_dot_dx": _opt_float(sel_stats["mean_g_method_dot_dx"]),
    }

    for k, v in summ.items():
        if k not in ("n_items", "paired"):
            cell[k] = _opt_float(v)

    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        row: dict[str, Any] = {
            "model": str(model_name),
            "benchmark": str(benchmark),
            "basis": str(basis_name),
            "selector": str(selector),
            "k_total": int(k_total),
            "variant": str(variant),
            "item_idx": int(i),
            "item_id": str(items[i].item_id),
            "paired": True,
            "m_plus": float(pi["m_plus"][i]),
            "m_minus": float(pi["m_minus"][i]),
            "m_empty": float(pi["m_empty"][i]),
            "delta_m": float(pi["delta_m"][i]),
            "delta_m_minus": float(pi["delta_m_minus"][i]),
            "odd_m": float(pi["odd_m"][i]),
            "even_m": float(pi["even_m"][i]),
            "ztg_plus": float(pi["ztg_plus"][i]),
            "ztg_minus": float(pi["ztg_minus"][i]),
            "ztg_empty": float(pi["ztg_empty"][i]),
            "dz_tilde_good": float(pi["dz_tilde_good"][i]),
            "odd_z_tilde_good": float(pi["odd_z_tilde_good"][i]),
            "even_z_tilde_good": float(pi["even_z_tilde_good"][i]),
            "F_LD": _opt_float(pi["F_LD"][i]),
            "F_LD_itemwise": _opt_float(pi["F_LD_itemwise"][i]),
            "F_LD_band": _opt_float(pi["F_LD_band"][i]),
            "odd_F_LD": _opt_float(pi["odd_F_LD"][i]),
            "even_F_LD": _opt_float(pi["even_F_LD"][i]),
            "kl_M_C": float(pi["kl_M_C"][i]),
            "kl_M_C_minus": float(pi["kl_M_C_minus"][i]),
            "F_KL": _opt_float(pi["F_KL"][i]),
            "F_KL_minus": _opt_float(pi["F_KL_minus"][i]),
            "acc_clean_pred": float(pi["acc_clean_pred"][i]),
            "acc_clean_pred_minus": float(pi["acc_clean_pred_minus"][i]),
        }
        rows.append(row)

    return cell, rows


def _compute_mib_curves_for_cells(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate MIB `CPR` / `CMD` curves across `k_total` for each `(model, benchmark, basis, selector, variant)`."""
    grouped: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for c in cells:
        key = (
            str(c["model"]),
            str(c["benchmark"]),
            str(c["basis"]),
            str(c["selector"]),
            str(c["variant"]),
        )
        grouped[key].append(c)

    curves: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        grp = sorted(grouped[key], key=lambda x: int(x["k_total"]))
        ks = [int(x["k_total"]) for x in grp]
        ld_auc = compute_mib_cpr_cmd(ks, [x.get("F_LD") for x in grp])
        band_auc = compute_mib_cpr_cmd(ks, [x.get("F_LD_band") for x in grp])
        kl_auc = compute_mib_cpr_cmd(ks, [x.get("F_KL") for x in grp])
        odd_auc = compute_mib_cpr_cmd(ks, [x.get("odd_F_LD") for x in grp])
        curves.append(
            {
                "model": key[0],
                "benchmark": key[1],
                "basis": key[2],
                "selector": key[3],
                "variant": key[4],
                "k_grid": ks,
                "F_LD_curve": [_opt_float(x.get("F_LD")) for x in grp],
                "F_LD_band_curve": [_opt_float(x.get("F_LD_band")) for x in grp],
                "F_KL_curve": [_opt_float(x.get("F_KL")) for x in grp],
                "odd_F_LD_curve": [_opt_float(x.get("odd_F_LD")) for x in grp],
                "CPR": ld_auc["cpr"],
                "CMD": ld_auc["cmd"],
                "CPR_band": band_auc["cpr"],
                "CMD_band": band_auc["cmd"],
                "CPR_KL": kl_auc["cpr"],
                "CMD_KL": kl_auc["cmd"],
                "CPR_odd": odd_auc["cpr"],
                "CMD_odd": odd_auc["cmd"],
            }
        )
    return curves


def _evaluate_and_checkpoint_unit(
    *,
    ckpt_dir: Path,
    model_name: str,
    model_family: str,
    benchmark: str,
    evaluator: MultiLayerCircuitEvaluator,
    signals: MultiLayerAttributionSignals,
    basis_ctx: MultiLayerBasisContext,
    basis_diag: Mapping[str, Any],
    filter_stats: Mapping[str, Any],
    attrib_diag: Mapping[str, Any],
    prefix_parity: Mapping[str, Any],
    clean_traj_parity: Mapping[str, Any],
    selectors: Sequence[str],
    k_grid: Sequence[int],
    is_synthetic: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    slug = _unit_slug(model_name, benchmark, basis_ctx.name)
    k_eff_grid = list(dict.fromkeys([max(1, min(int(k), basis_ctx.d_total)) for k in k_grid]))

    unit_cells: list[dict[str, Any]] = []
    unit_rows: list[dict[str, Any]] = []

    q_orth = float(basis_ctx.max_q_resid_orth_err)
    pref_ok = bool(prefix_parity["passed"])
    ig_ok = bool(attrib_diag["ig10_completeness"]["passed"])
    pass_rate = float(filter_stats["pass_rate"])

    for selector in selectors:
        for k_val in k_eff_grid:
            arms = compute_multilayer_selector_arms(
                basis_ctx,
                signals,
                selector,
                k_total=int(k_val),
                match_qresid_k_eff=True,
            )
            for variant in STAGE1B_VARIANTS:
                dx_by_layer, sel_stats = arms[variant]
                ev = evaluator.eval_deltas_paired(dx_by_layer, eval_minus=True)
                cell, rows = _build_stage1b_cell_and_rows(
                    model_name=model_name,
                    model_family=model_family,
                    benchmark=benchmark,
                    layers=evaluator.layers,
                    basis_name=basis_ctx.name,
                    selector=selector,
                    k_total=int(k_val),
                    variant=variant,
                    d_model=basis_ctx.d_model,
                    d_total=basis_ctx.d_total,
                    is_synthetic=is_synthetic,
                    q_resid_orth_err=q_orth,
                    prefix_cache_parity_ok=pref_ok,
                    ig10_completeness_ok=ig_ok,
                    filter_pass_rate=pass_rate,
                    ev=ev,
                    sel_stats=sel_stats,
                    items=evaluator.items,
                )
                unit_cells.append(cell)
                unit_rows.extend(rows)

    unit_curves = _compute_mib_curves_for_cells(unit_cells)
    unit_meta = {
        "slug": slug,
        "model": str(model_name),
        "model_family": str(model_family),
        "benchmark": str(benchmark),
        "layers": [int(l) for l in evaluator.layers],
        "basis": str(basis_ctx.name),
        "d_model": int(basis_ctx.d_model),
        "d_total": int(basis_ctx.d_total),
        "k_grid": k_eff_grid,
        "selectors": list(selectors),
        "variants": list(STAGE1B_VARIANTS),
        "n_cells": len(unit_cells),
        "n_rows": len(unit_rows),
        "n_curves": len(unit_curves),
        "is_synthetic": bool(is_synthetic),
        "filter_stats": _sanitize_for_json(filter_stats),
        "reference_summary": _sanitize_for_json(evaluator.reference_summary()),
        "prefix_cache_parity": _sanitize_for_json(prefix_parity),
        "clean_trajectory_parity": _sanitize_for_json(clean_traj_parity),
        "attribution_diagnostics": _sanitize_for_json(attrib_diag),
        "basis_diagnostics": _sanitize_for_json(basis_diag),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
    }
    payload = {
        "schema_version": STAGE1B_SCHEMA_VERSION,
        "slug": slug,
        "unit_meta": unit_meta,
        "cells": _sanitize_for_json(unit_cells),
        "mib_curves": _sanitize_for_json(unit_curves),
    }
    _save_checkpoint_unit(ckpt_dir, slug, payload, unit_rows)
    print(
        f"  [done] {slug} | cells={len(unit_cells)} rows={len(unit_rows)} "
        f"F_LD_all5={evaluator.F_LD_all5:.3f} ({unit_meta['elapsed_seconds']:.2f}s)",
        flush=True,
    )
    return payload, unit_rows


# ===========================================================================
# 7. Built-In Strict Gate-4 Parity Verifier (`verify_stage1b_parity`)
# ===========================================================================


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant encountered: {token!r}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _load_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s, parse_constant=_reject_constant)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected object")
            rows.append(obj)
    return rows


def _scan_nonfinite(obj: Any, path: str = "", out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            out.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _scan_nonfinite(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_nonfinite(v, f"{path}[{i}]", out)
    return out


def verify_stage1b_parity(
    out_dir: str | Path,
    *,
    mean_tol: float = 1e-4,
    se_tol: float = 1e-4,
    pair_tol: float = 1e-5,
    curve_tol: float = 1e-5,
    write_report: bool = True,
) -> dict[str, Any]:
    """Strict Gate-4 parity verifier for Stage-1B `summary.json` + `per_item.jsonl`.

    Verifies:
      1. Zero `NaN` / `Infinity` / `-Infinity` anywhere in `summary.json` or `per_item.jsonl`.
      2. Exact 6-tuple cell bijection `(model, benchmark, basis, selector, k_total, variant)` and item counts.
      3. Exact JSON-vs-JSONL mean & SE (`ddof=1 / sqrt(n)`) parity `< 1e-4` across all metrics.
      4. Exact paired Rademacher identities `< 1e-5` on EVERY row (`odd_m`, `even_m`,
         `odd_z_tilde_good`, `even_z_tilde_good`).
      5. Exact MIB `CPR` / `CMD` trapezoidal AUC recomputation parity `< 1e-5`.
      6. Structural invariants (`q_resid_orth_err < 1e-4`, `max_norm_mismatch < 1e-4`,
         `prefix_cache_parity_ok == True`, `ig10_completeness_ok == True`, `filter_pass_rate >= 0.60`).
    Writes `gate4_stage1b_parity_report.json` (`allow_nan=False`).
    """
    out_path = Path(out_dir)
    summary_p = out_path / "summary.json"
    jsonl_p = out_path / "per_item.jsonl"
    errors: list[str] = []

    if not summary_p.is_file():
        errors.append(f"Missing summary.json at {summary_p}")
    if not jsonl_p.is_file():
        errors.append(f"Missing per_item.jsonl at {jsonl_p}")

    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    if not errors:
        try:
            summary = _load_json_strict(summary_p)
        except Exception as exc:
            errors.append(f"Strict JSON load failed for summary.json: {exc}")
        try:
            rows = _load_jsonl_strict(jsonl_p)
        except Exception as exc:
            errors.append(f"Strict JSONL load failed for per_item.jsonl: {exc}")

    if not errors:
        nf_s = _scan_nonfinite(summary, "summary")
        if nf_s:
            errors.extend([f"Non-finite in summary: {x}" for x in nf_s[:20]])
        nf_r = _scan_nonfinite(rows, "per_item")
        if nf_r:
            errors.extend([f"Non-finite in per_item: {x}" for x in nf_r[:20]])

    cell_key_fields = ("model", "benchmark", "basis", "selector", "k_total", "variant")
    summary_cells: dict[tuple[Any, ...], dict[str, Any]] = {}
    if not errors:
        raw_cells = summary.get("cells")
        if not isinstance(raw_cells, list) or len(raw_cells) == 0:
            errors.append("summary.json: missing or empty 'cells' list")
        else:
            for idx, c in enumerate(raw_cells):
                key = tuple(
                    int(c[f]) if f == "k_total" else str(c[f])
                    for f in cell_key_fields
                )
                if key in summary_cells:
                    errors.append(f"Duplicate summary cell key at index {idx}: {key}")
                summary_cells[key] = c

    grouped_rows: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    if not errors:
        for idx, r in enumerate(rows):
            key = tuple(
                int(r[f]) if f == "k_total" else str(r[f])
                for f in cell_key_fields
            )
            grouped_rows[key].append(r)

    n_mean_checks = 0
    n_se_checks = 0
    n_pair_checks = 0
    n_curve_checks = 0
    n_inv_checks = 0
    max_mean_diff = 0.0
    max_se_diff = 0.0
    max_pair_err = 0.0
    max_curve_err = 0.0

    checked_metrics = (
        "delta_m",
        "delta_m_minus",
        "odd_m",
        "even_m",
        "dz_tilde_good",
        "odd_z_tilde_good",
        "even_z_tilde_good",
        "F_LD",
        "F_LD_itemwise",
        "F_LD_band",
        "odd_F_LD",
        "even_F_LD",
        "kl_M_C",
        "kl_M_C_minus",
        "F_KL",
        "F_KL_minus",
        "acc_clean_pred",
        "acc_clean_pred_minus",
    )

    if not errors:
        # 1. Bijection check
        s_keys = set(summary_cells.keys())
        r_keys = set(grouped_rows.keys())
        for k in sorted(s_keys - r_keys)[:10]:
            errors.append(f"Cell in summary.json missing from per_item.jsonl: {k}")
        for k in sorted(r_keys - s_keys)[:10]:
            errors.append(f"Cell in per_item.jsonl missing from summary.json: {k}")

        # 2. Per-cell mean/SE bijection + structural invariants + row paired identities
        for key in sorted(s_keys & r_keys):
            cell = summary_cells[key]
            c_rows = grouped_rows[key]
            if len(c_rows) != int(cell.get("n_items", -1)):
                errors.append(
                    f"{key}: item count mismatch summary={cell.get('n_items')} vs jsonl={len(c_rows)}"
                )
                continue

            # Structural invariants
            n_inv_checks += 5
            if float(cell.get("q_resid_orth_err", 1.0)) >= 1e-4:
                errors.append(f"{key}: q_resid_orth_err={cell.get('q_resid_orth_err')} >= 1e-4")
            if float(cell.get("max_norm_mismatch", 1.0)) >= 1e-4:
                errors.append(f"{key}: max_norm_mismatch={cell.get('max_norm_mismatch')} >= 1e-4")
            if not bool(cell.get("prefix_cache_parity_ok", False)):
                errors.append(f"{key}: prefix_cache_parity_ok is not True")
            if not bool(cell.get("ig10_completeness_ok", False)):
                errors.append(f"{key}: ig10_completeness_ok is not True")
            if float(cell.get("filter_pass_rate", 0.0)) < 0.60:
                errors.append(f"{key}: filter_pass_rate={cell.get('filter_pass_rate')} < 0.60")

            # Paired odd/even row identities (< 1e-5)
            for r in c_rows:
                n_pair_checks += 4
                e_om = abs(float(r["odd_m"]) - 0.5 * (float(r["m_plus"]) - float(r["m_minus"])))
                e_em = abs(
                    float(r["even_m"])
                    - (0.5 * (float(r["m_plus"]) + float(r["m_minus"])) - float(r["m_empty"]))
                )
                e_oz = abs(
                    float(r["odd_z_tilde_good"])
                    - 0.5 * (float(r["ztg_plus"]) - float(r["ztg_minus"]))
                )
                e_ez = abs(
                    float(r["even_z_tilde_good"])
                    - (0.5 * (float(r["ztg_plus"]) + float(r["ztg_minus"])) - float(r["ztg_empty"]))
                )
                for lbl, ev_err in (
                    ("odd_m", e_om),
                    ("even_m", e_em),
                    ("odd_z_tilde_good", e_oz),
                    ("even_z_tilde_good", e_ez),
                ):
                    if ev_err > max_pair_err:
                        max_pair_err = ev_err
                    if ev_err >= pair_tol:
                        errors.append(f"{key}[item={r['item_idx']}].{lbl}: pair err {ev_err:.3e} >= {pair_tol:.1e}")

            # Mean & SE exact recomputation
            for mk in checked_metrics:
                rep_m = cell.get(mk)
                rep_se = cell.get(f"{mk}_se")
                vals = [r.get(mk) for r in c_rows]
                if all(v is None for v in vals):
                    if rep_m is not None or rep_se is not None:
                        errors.append(f"{key}.{mk}: all rows None but reported mean={rep_m}, se={rep_se}")
                    continue
                if any(v is None for v in vals):
                    errors.append(f"{key}.{mk}: mixed None/finite values in per_item rows")
                    continue
                arr = np.asarray([float(v) for v in vals], dtype=np.float64)
                rec_m = float(np.mean(arr))
                rec_se = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
                n_mean_checks += 1
                n_se_checks += 1
                if rep_m is None or rep_se is None:
                    errors.append(f"{key}.{mk}: missing reported mean/se ({rep_m}, {rep_se})")
                    continue
                dm = abs(rec_m - float(rep_m))
                ds = abs(rec_se - float(rep_se))
                if dm > max_mean_diff:
                    max_mean_diff = dm
                if ds > max_se_diff:
                    max_se_diff = ds
                if dm >= mean_tol:
                    errors.append(f"{key}.{mk}: mean diff {dm:.3e} >= {mean_tol:.1e}")
                if ds >= se_tol:
                    errors.append(f"{key}.{mk}_se: se diff {ds:.3e} >= {se_tol:.1e}")

        # 3. Verify MIB CPR / CMD curves against recomputed cells
        rep_curves = summary.get("mib_curves", [])
        rec_curves = _compute_mib_curves_for_cells(list(summary_cells.values()))
        rep_map = {
            (c["model"], c["benchmark"], c["basis"], c["selector"], c["variant"]): c for c in rep_curves
        }
        rec_map = {
            (c["model"], c["benchmark"], c["basis"], c["selector"], c["variant"]): c for c in rec_curves
        }
        if set(rep_map.keys()) != set(rec_map.keys()):
            errors.append(
                f"MIB curves key mismatch: reported={len(rep_map)} vs recomputed={len(rec_map)}"
            )
        for ck in sorted(set(rep_map.keys()) & set(rec_map.keys())):
            for field in ("CPR", "CMD", "CPR_band", "CMD_band", "CPR_KL", "CMD_KL", "CPR_odd", "CMD_odd"):
                v_rep = rep_map[ck].get(field)
                v_rec = rec_map[ck].get(field)
                if v_rep is None and v_rec is None:
                    continue
                n_curve_checks += 1
                if v_rep is None or v_rec is None:
                    errors.append(f"MIB curve {ck}.{field}: None mismatch rep={v_rep} rec={v_rec}")
                    continue
                diff = abs(float(v_rep) - float(v_rec))
                if diff > max_curve_err:
                    max_curve_err = diff
                if diff >= curve_tol:
                    errors.append(f"MIB curve {ck}.{field}: diff {diff:.3e} >= {curve_tol:.1e}")

    report = {
        "schema_version": STAGE1B_SCHEMA_VERSION,
        "summary_path": str(summary_p),
        "per_item_path": str(jsonl_p),
        "status": "PASS" if len(errors) == 0 else "FAIL",
        "passed": len(errors) == 0,
        "n_errors": len(errors),
        "n_summary_cells": len(summary_cells),
        "n_jsonl_rows": len(rows),
        "n_mean_checks": n_mean_checks,
        "n_se_checks": n_se_checks,
        "n_pair_checks": n_pair_checks,
        "n_curve_checks": n_curve_checks,
        "n_invariant_checks": n_inv_checks,
        "max_mean_diff": float(max_mean_diff),
        "max_se_diff": float(max_se_diff),
        "max_pair_err": float(max_pair_err),
        "max_curve_err": float(max_curve_err),
        "errors": errors,
    }
    if write_report:
        report_p = out_path / "gate4_stage1b_parity_report.json"
        report_p.parent.mkdir(parents=True, exist_ok=True)
        report_p.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


# ===========================================================================
# 8. Crisp Markdown Report Generator (`write_stage1b_report`)
# ===========================================================================


def _fmt(v: float | None, prec: int = 3) -> str:
    if v is None or not math.isfinite(float(v)):
        return "N/A"
    return f"{float(v):.{prec}f}"


def write_stage1b_report(out_dir: str | Path, out_md: str | Path | None = None) -> Path:
    """Generate crisp Stage-1B markdown summary covering ceilings, CPR/CMD, and F_LD/F_KL/odd_m."""
    out_path = Path(out_dir)
    md_path = Path(out_md) if out_md is not None else (out_path / "stage1b_report.md")
    summary = _load_json_strict(out_path / "summary.json")

    lines: list[str] = [
        "# U1 Stage-1B Multi-Layer Circuit Benchmark Report (`SVA` + `MIB IOI`)",
        "",
        f"- **Schema:** `{summary.get('schema_version')}`",
        f"- **Models:** `{summary.get('models')}`",
        f"- **Benchmarks:** `{summary.get('benchmarks')}`",
        f"- **K_total grid:** `{summary.get('k_grid')}`",
        f"- **Synthetic dryrun:** `{summary.get('dryrun_synthetic')}`",
        f"- **Total cells:** `{len(summary.get('cells', []))}` | **MIB curves:** `{len(summary.get('mib_curves', []))}`",
        "",
        "## 1. Benchmark Filter Pass Rates, 5-Layer Ceilings & IG-10 Completeness",
        "",
        "| Model | Benchmark | Layers | Filter Pass | `m(M)` | `m(∅)` | `F_LD(C_all5)` | `F_KL(C_all5)` | IG-10 Max Rel Err |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    seen_mb: set[tuple[str, str]] = set()
    for um in summary.get("unit_metadata", []):
        mb = (str(um["model"]), str(um["benchmark"]))
        if mb in seen_mb:
            continue
        seen_mb.add(mb)
        fs = um.get("filter_stats", {})
        rs = um.get("reference_summary", {})
        ig = um.get("attribution_diagnostics", {}).get("ig10_completeness", {})
        lines.append(
            f"| `{mb[0]}` | `{mb[1]}` | `{um.get('layers')}` | "
            f"{fs.get('n_passed')}/{fs.get('n_single_token_candidates')} ({_fmt(100.0 * fs.get('pass_rate', 0.0), 1)}%) | "
            f"{_fmt(rs.get('m_M_mean'), 2)} | {_fmt(rs.get('m_empty_mean'), 2)} | "
            f"{_fmt(rs.get('F_LD_all5'), 3)} | {_fmt(rs.get('F_KL_all5'), 3)} | "
            f"{_fmt(ig.get('max_item_rel_err'), 5)} |"
        )

    lines.extend(
        [
            "",
            "## 2. MIB `CPR` & `CMD` Across All 3 Aggregation Regimes (`native` vs De-Confounded Nulls)",
            "",
        ]
    )

    # Index curves by (model, benchmark, basis, selector, variant)
    curve_map: dict[tuple[str, str, str, str, str], dict[str, Any]] = {
        (c["model"], c["benchmark"], c["basis"], c["selector"], c["variant"]): c
        for c in summary.get("mib_curves", [])
    }
    mb_basis_pairs = sorted({(c["model"], c["benchmark"], c["basis"]) for c in summary.get("mib_curves", [])})

    for model_n, bench_n, basis_n in mb_basis_pairs:
        lines.extend(
            [
                f"### `{model_n}` | `{bench_n}` | `{basis_n}`",
                "",
                "| Selector | `CPR(nat)` | `CPR(pure_noise_nm)` | `CPR(q2pi_nm)` | `CPR(qres_nm)` | `CMD(nat)` | `CMD(pure_noise_nm)` | `CPR_KL(nat)` | `CPR_KL(pn_nm)` | `CPR_odd(pn_nm)` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sel in STAGE1B_SELECTORS:
            c_nat = curve_map.get((model_n, bench_n, basis_n, sel, "native"))
            c_pn = curve_map.get((model_n, bench_n, basis_n, sel, "pure_noise_norm_matched"))
            c_q2 = curve_map.get((model_n, bench_n, basis_n, sel, "q2pi_D_norm_matched"))
            c_qr = curve_map.get((model_n, bench_n, basis_n, sel, "q_resid_d_norm_matched"))
            if c_nat is None:
                continue
            lines.append(
                f"| `{sel}` | {_fmt(c_nat.get('CPR'))} | "
                f"{_fmt(c_pn.get('CPR') if c_pn else None)} | "
                f"{_fmt(c_q2.get('CPR') if c_q2 else None)} | "
                f"{_fmt(c_qr.get('CPR') if c_qr else None)} | "
                f"{_fmt(c_nat.get('CMD'))} | "
                f"{_fmt(c_pn.get('CMD') if c_pn else None)} | "
                f"{_fmt(c_nat.get('CPR_KL'))} | "
                f"{_fmt(c_pn.get('CPR_KL') if c_pn else None)} | "
                f"{_fmt(c_pn.get('CPR_odd') if c_pn else None)} |"
            )
        lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


# ===========================================================================
# 9. Main Orchestrator (`run_stage1b` + CLI)
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage-1B Multi-Layer Circuit Benchmarks (SVA + MIB IOI across Llama-3.1-8B & Gemma-2-2B)"
    )
    ap.add_argument("--models", default="llama3_8b,gemma2_2b", help="CSV of model keys (llama3_8b,gemma2_2b)")
    ap.add_argument("--benchmarks", default="sva,mib_ioi", help="CSV of benchmarks (sva,mib_ioi)")
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--k-grid", default="32,128,512")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-batch-size", type=int, default=8)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--ig-steps", type=int, default=10)
    ap.add_argument("--min-pass-rate", type=float, default=0.60)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results/attribution_leakage_stage1b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dryrun-synthetic", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    return ap.parse_args(argv)


def run_stage1b(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        rep = verify_stage1b_parity(out_dir, write_report=True)
        print(
            f"[stage1b verify] status={rep['status']} n_errors={rep['n_errors']} "
            f"cells={rep['n_summary_cells']} rows={rep['n_jsonl_rows']} "
            f"max_mean_diff={rep['max_mean_diff']:.2e} max_se_diff={rep['max_se_diff']:.2e} "
            f"max_pair_err={rep['max_pair_err']:.2e}",
            flush=True,
        )
        if not rep["passed"]:
            for e in rep["errors"][:15]:
                print(f"  ERROR: {e}", flush=True)
            raise SystemExit(1)
        return rep

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    is_syn = bool(args.dryrun_synthetic)
    model_keys = _parse_csv_str(args.models)
    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {mk!r}; expected subset of {sorted(MODEL_SPECS.keys())}")
    benchmarks = _parse_csv_str(args.benchmarks)
    for b in benchmarks:
        if b not in ("sva", "mib_ioi"):
            raise ValueError(f"Unknown benchmark {b!r}; expected 'sva' or 'mib_ioi'")
    k_grid = _parse_csv_int(args.k_grid)
    n_eval = int(args.n_eval)

    device = resolve_compute_device(args.device)
    dtype = resolve_model_dtype(args.dtype, device)
    t_global = time.perf_counter()

    print(
        f"[U1 Stage-1B] models={model_keys} benchmarks={benchmarks} n_eval={n_eval} "
        f"k_grid={k_grid} device={device} dtype={dtype} synthetic={is_syn} resume={args.resume}",
        flush=True,
    )

    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    n_computed = 0
    n_skipped = 0

    for mk in model_keys:
        mspec = MODEL_SPECS[mk]
        model_name = mspec["synthetic_id"] if is_syn else mspec["hf_id"]
        model_family = mspec["family"]
        layers = list(mspec["synthetic_layers"] if is_syn else mspec["layers"])
        bases = list(mspec["bases"])

        # Check whether ALL units for this model are already checkpointed
        planned = [(bench, bname) for bench in benchmarks for bname in bases]
        missing = [
            (bench, bname)
            for bench, bname in planned
            if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(model_name, bench, bname)))
        ]
        if not missing:
            print(f"[Stage-1B {model_name}] All {len(planned)} units complete; skipping model load.", flush=True)
            for bench, bname in planned:
                slug = _unit_slug(model_name, bench, bname)
                payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                registry.append((slug, payload, rows))
                n_skipped += 1
            continue

        # Load real HF model once per model_key; in synthetic mode build fresh per benchmark for clean calibration
        real_model: nn.Module | None = None
        real_tok: Any = None
        if not is_syn:
            print(f"[Stage-1B] Loading {model_name} on {device} ({dtype})...", flush=True)
            real_tok = load_hf_tokenizer_clean(model_name)
            real_model = load_hf_causal_lm_clean(model_name, device=device, dtype=dtype)

        try:
            for bench in benchmarks:
                bench_missing = [
                    bname
                    for bname in bases
                    if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(model_name, bench, bname)))
                ]
                if not bench_missing:
                    for bname in bases:
                        slug = _unit_slug(model_name, bench, bname)
                        payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                        registry.append((slug, payload, rows))
                        n_skipped += 1
                    continue

                if is_syn:
                    syn_d = max(64, 2 * max(n_eval + 4, 12) + 16)
                    model, tok = _build_synthetic_stage1b_model(
                        model_family,
                        d_model=syn_d,
                        device=device,
                        dtype=dtype,
                        seed=args.seed,
                        tag=f"{mk}_{bench}",
                    )
                    calibrate_synthetic_lm_head_for_benchmark(
                        model, tok, bench, n_pairs=max(n_eval + 4, 12), seed=args.seed
                    )
                else:
                    assert real_model is not None and real_tok is not None
                    model, tok = real_model, real_tok

                try:
                    print(f"[Stage-1B] Preparing {model_name} | {bench} | layers={layers}...", flush=True)
                    items, filter_stats = prepare_contrastive_pairs(
                        model,
                        tok,
                        bench,
                        n_eval=n_eval,
                        synthetic=is_syn,
                        seed=args.seed,
                        batch_size=args.batch_size,
                        min_pass_rate=args.min_pass_rate,
                        max_candidates=(max(n_eval + 4, 12) if is_syn else None),
                    )
                    print(
                        f"  [filter] {bench}: passed={filter_stats['n_passed']}/"
                        f"{filter_stats['n_single_token_candidates']} ({filter_stats['pass_rate']:.1%}) "
                        f"constructions={filter_stats['construction_counts']}",
                        flush=True,
                    )

                    evaluator = MultiLayerCircuitEvaluator(
                        model,
                        tok,
                        layers=layers,
                        items=items,
                        batch_size=args.batch_size,
                        grad_batch_size=args.grad_batch_size,
                        patch_mode="replace",
                    )
                    prefix_parity = evaluator.verify_prefix_cache_parity(
                        evaluator.full_clean_deltas, max_items=min(4, evaluator.n_items)
                    )
                    if not prefix_parity["passed"]:
                        raise AssertionError(f"Prefix-cache parity FAILED: {prefix_parity}")
                    clean_traj_parity = evaluator.verify_clean_trajectory_identity(
                        max_items=min(4, evaluator.n_items)
                    )
                    if not clean_traj_parity["passed"]:
                        raise AssertionError(f"Clean trajectory identity FAILED: {clean_traj_parity}")

                    print(
                        f"  [ceiling] F_LD(C_all5)={evaluator.F_LD_all5:.3f} "
                        f"F_KL(C_all5)={evaluator.F_KL_all5:.3f} | computing 5-layer gradients...",
                        flush=True,
                    )
                    signals, attrib_diag = evaluator.compute_all_attribution_signals(
                        top_m=args.top_m,
                        ig_steps=args.ig_steps,
                        grad_batch_size=args.grad_batch_size,
                    )
                    ig_c = attrib_diag["ig10_completeness"]
                    print(
                        f"  [IG-10] completeness passed={ig_c['passed']} "
                        f"max_rel_err={ig_c['max_item_rel_err']:.3e} mean_rel_diff={ig_c['mean_rel_diff']:.3e}",
                        flush=True,
                    )
                    if not ig_c["passed"]:
                        raise AssertionError(f"IG-10 5-layer completeness FAILED: {ig_c}")

                    for bname in bases:
                        slug = _unit_slug(model_name, bench, bname)
                        if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                            registry.append((slug, payload, rows))
                            n_skipped += 1
                            continue

                        bctx, b_diag = build_multilayer_basis_context(
                            evaluator=evaluator,
                            model_key=mk,
                            model_family=model_family,
                            benchmark=bench,
                            basis_name=bname,
                            seed=args.seed,
                            is_synthetic=is_syn,
                        )
                        try:
                            payload, rows = _evaluate_and_checkpoint_unit(
                                ckpt_dir=ckpt_dir,
                                model_name=model_name,
                                model_family=model_family,
                                benchmark=bench,
                                evaluator=evaluator,
                                signals=signals,
                                basis_ctx=bctx,
                                basis_diag=b_diag,
                                filter_stats=filter_stats,
                                attrib_diag=attrib_diag,
                                prefix_parity=prefix_parity,
                                clean_traj_parity=clean_traj_parity,
                                selectors=STAGE1B_SELECTORS,
                                k_grid=k_grid,
                                is_synthetic=is_syn,
                            )
                            registry.append((slug, payload, rows))
                            n_computed += 1
                        finally:
                            del bctx
                            _clear_cuda_cache()

                    del evaluator, signals
                    _clear_cuda_cache()
                finally:
                    if is_syn:
                        del model
                        _clear_cuda_cache()
        finally:
            if real_model is not None:
                _free_model_memory(real_model)
                del real_model
                _clear_cuda_cache()

    # Merge all units into top-level summary.json & per_item.jsonl
    all_cells: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    all_unit_meta: list[dict[str, Any]] = []
    for _, payload, rows in registry:
        all_unit_meta.append(payload["unit_meta"])
        all_cells.extend(payload["cells"])
        all_rows.extend(rows)

    all_curves = _compute_mib_curves_for_cells(all_cells)
    summary_doc: dict[str, Any] = {
        "schema_version": STAGE1B_SCHEMA_VERSION,
        "models": model_keys,
        "benchmarks": benchmarks,
        "n_eval": n_eval,
        "k_grid": k_grid,
        "selectors": list(STAGE1B_SELECTORS),
        "variants": list(STAGE1B_VARIANTS),
        "seed": int(args.seed),
        "device": str(device),
        "dtype": str(dtype),
        "dryrun_synthetic": is_syn,
        "elapsed_seconds": round(float(time.perf_counter() - t_global), 3),
        "resume_stats": {
            "n_computed": int(n_computed),
            "n_skipped": int(n_skipped),
            "n_total_units": int(n_computed + n_skipped),
        },
        "unit_metadata": _sanitize_for_json(all_unit_meta),
        "cells": _sanitize_for_json(all_cells),
        "mib_curves": _sanitize_for_json(all_curves),
    }

    atomic_write_jsonl(out_dir / "per_item.jsonl", all_rows)
    atomic_write_json(out_dir / "summary.json", summary_doc)

    # Built-in strict Gate-4 parity check + crisp markdown report!
    parity_report = verify_stage1b_parity(out_dir, write_report=True)
    if not parity_report["passed"]:
        raise AssertionError(
            f"Stage-1B built-in Gate-4 parity FAILED ({parity_report['n_errors']} errors): "
            f"{parity_report['errors'][:10]}"
        )
    md_path = write_stage1b_report(out_dir, out_dir / "stage1b_report.md")
    print(
        f"[U1 Stage-1B COMPLETE] computed={n_computed} skipped={n_skipped} "
        f"cells={len(all_cells)} rows={len(all_rows)} parity=PASS "
        f"({summary_doc['elapsed_seconds']:.1f}s) -> {md_path}",
        flush=True,
    )
    return summary_doc


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage1b(args)


if __name__ == "__main__":
    main()
