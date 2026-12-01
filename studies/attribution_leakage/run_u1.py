#!/usr/bin/env python3
"""Stage-0A & Stage-0B Unified Runner for U1 (`studies/attribution_leakage/`).

Executes the locked pre-registered U1 Stage-0A and Stage-0B experiment matrices:

  Stage-0A:
    1. `unsloth/gemma-2-9b` (`donor=NousResearch/Meta-Llama-3.1-8B`), `L10` (`donor_layer=7`),
       sites `mlp_out` (`width_131k`, `l0=83`) & `resid_post` (`width_131k`, `l0=84`),
       regimes `in_dist_cf` & `plato_xfamily`.
       - `mlp_out` bases: `sae_131k`, `geglu_mlp_exact_prenorm`, `geglu_mlp_postnorm_lin`, `w_down_svd`.
       - `resid_post` bases: `sae_131k`, `resid_pca_svd`.
       - Selectors: `blind`, `unsup_jlens`, `atp_signed`, `atp_unsigned`.
       - Sequential VRAM staging: loads donor `Llama-3.1-8B` FIRST -> `capture_donor_bundle` ->
         frees donor + `torch.cuda.empty_cache()` -> loads target `Gemma-2-9B`; calls
         `loaded_dict.offload_encoder(delete=True)` immediately after SAE encoding (`<= 28 GB`).
    2. `NousResearch/Meta-Llama-3.1-8B`, `L16` `resid_post` `8x` (`in_dist_cf`, optional via
       `--include-llama-c8` / `--no-include-llama-c8`, default `True`), bases `sae_8x` &
       `resid_pca_svd`, selectors `blind`, `unsup_jlens`, `atp_signed` (Wave-3 `C8` cure test).

  Stage-0B:
    - `NousResearch/Meta-Llama-3.1-8B`, `L16` `mlp_out`, widths `8x` (`32,768`) & `32x`
      (`131,072`), regime `in_dist_cf`.
    - Bases: `sae_8x`, `sae_32x`, `swiglu_mlp`, `w_down_svd`.
    - Selectors (all 8): `blind`, `unsup_jlens`, `atp_signed`, `atp_unsigned`,
      `relp_1bwd_no_ah`, `relp_1bwd_ah`, `ig_10`, `prompt_split`.
    - Case-B `evaluate_relp_per_pert_check` at `k=64` on `sae_8x` & `sae_32x`.
    - Exact `Theorem 1*` Bessel-K0 + Sigma_W frame quantitative validation & R^2 across all
      `(basis, signed_selector, k)`.

All arms run with exact paired Rademacher (`+dx` / `-dx`), strict fp32 residual math, atomic
per-unit checkpointing (`checkpoints/cell_<slug>.done.json` + `.per_item.jsonl`), exact `--resume`
merging into top-level `summary.json` and `per_item.jsonl`, and 100% Gate-4 `audit_u1_parity.py`
schema parity.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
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
from studies.keygraft.lib.models import apply_rmsnorm_fp32, get_effective_rmsnorm_weight_fp32
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.rapid_probes.probe_plato_relay import (
    _free_model_memory,
    _get_input_device,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    SyntheticGemma2CausalLM,
    _PlatoV2SyntheticTokenizer,
)

from studies.attribution_leakage.attribution_selectors import (
    SelectorSignals,
    compute_selector_arms,
    evaluate_relp_per_pert_check,
)
from studies.attribution_leakage.basis_algebra import (
    LinearizedPostFFNBasis,
    U1BasisContext,
    materialize_orthogonal_matrix,
    rmsnorm_vjp_fp32,
    sample_matched_pure_noise_delta_c,
    solve_min_norm_dict_coords,
)
from studies.attribution_leakage.benchmarks import (
    U1RegimeState,
    align_word_end_tokens_across_tokenizers,
    build_facts_and_fit_pool,
    build_in_dist_cf_items,
    capture_donor_bundle,
    load_neutral_calibration_corpus,
    prepare_u1_regime_state,
)
from studies.attribution_leakage.sae_transcoders import (
    LoadedDictionary,
    build_synthetic_dictionary,
    load_gemma_scope_9b_sae,
    load_llama_scope_sae,
)
from studies.attribution_leakage.schema import (
    U1_SCHEMA_VERSION,
    compute_empirical_frame_metrics,
    predict_theorem1_star_cosine,
)
from studies.attribution_leakage.suffix_engine import U1SuffixEvaluator

configure_blas_threads(8)


# ===========================================================================
# 1. Experiment Constants & Stage Specifications
# ===========================================================================

DEFAULT_GEMMA_MODEL = "unsloth/gemma-2-9b"
DEFAULT_GEMMA_DONOR = "NousResearch/Meta-Llama-3.1-8B"
DEFAULT_GEMMA_LAYER = 10
DEFAULT_GEMMA_DONOR_LAYER = 7

DEFAULT_LLAMA_MODEL = "NousResearch/Meta-Llama-3.1-8B"
DEFAULT_LLAMA_LAYER = 16

SYNTHETIC_GEMMA_MODEL = "synthetic_gemma2_9b"
SYNTHETIC_LLAMA_MODEL = "synthetic_llama3_8b"
SYNTHETIC_LAYER = 3
SYNTHETIC_DONOR_LAYER = 2

STAGE0A_GEMMA_SELECTORS: tuple[str, ...] = (
    "blind",
    "unsup_jlens",
    "atp_signed",
    "atp_unsigned",
)
STAGE0A_LLAMA_C8_SELECTORS: tuple[str, ...] = (
    "blind",
    "unsup_jlens",
    "atp_signed",
)
STAGE0B_SELECTORS: tuple[str, ...] = (
    "blind",
    "unsup_jlens",
    "atp_signed",
    "atp_unsigned",
    "relp_1bwd_no_ah",
    "relp_1bwd_ah",
    "ig_10",
    "prompt_split",
)
THEOREM1_STAR_SELECTORS: tuple[str, ...] = (
    "atp_signed",
    "relp_1bwd_no_ah",
    "relp_1bwd_ah",
    "ig_10",
)

GEMMA_MLP_BASES: tuple[str, ...] = (
    "sae_131k",
    "geglu_mlp_exact_prenorm",
    "geglu_mlp_postnorm_lin",
    "w_down_svd",
)
GEMMA_RESID_BASES: tuple[str, ...] = (
    "sae_131k",
    "resid_pca_svd",
)
LLAMA_C8_RESID_BASES: tuple[str, ...] = (
    "sae_8x",
    "resid_pca_svd",
)
STAGE0B_MLP_BASES: tuple[str, ...] = (
    "sae_8x",
    "sae_32x",
    "swiglu_mlp",
    "w_down_svd",
)


# ===========================================================================
# 2. Small Utilities, JSON Sanitization, & Checkpoint Helpers
# ===========================================================================


def _slugify(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val)).strip("_")


def _parse_csv_int(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integers, got {raw!r}")
    return vals


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert tensors/numpy values to strict JSON types (non-finite -> None)."""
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


def _mean_vec_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float().to(device=af.device)
    an = torch.linalg.norm(af, dim=-1).clamp_min(1e-30)
    bn = torch.linalg.norm(bf, dim=-1).clamp_min(1e-30)
    return float(((af * bf).sum(dim=-1) / (an * bn)).mean().item())


def _unit_slug(
    stage_tag: str,
    model: str,
    layer: int,
    site: str,
    regime: str,
    basis: str,
) -> str:
    return (
        f"{_slugify(stage_tag)}__{_slugify(model)}__L{int(layer)}"
        f"__{_slugify(site)}__{_slugify(regime)}__{_slugify(basis)}"
    )


def _checkpoint_paths(ckpt_dir: Path, slug: str) -> tuple[Path, Path]:
    return ckpt_dir / f"cell_{slug}.done.json", ckpt_dir / f"cell_{slug}.per_item.jsonl"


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
    # Write JSONL FIRST, then atomic .done.json commit sentinel LAST
    atomic_write_jsonl(jl_p, rows)
    atomic_write_json(done_p, _sanitize_for_json(payload))


def _clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ===========================================================================
# 3. Synthetic Model Builder & Linear Readout Calibration (`--dryrun-synthetic`)
# ===========================================================================


@torch.no_grad()
def _calibrate_synthetic_lm_head(
    model: nn.Module,
    tokenizer: Any,
    c_data: Mapping[str, Any],
    *,
    seed: int,
    n_calibrate: int,
) -> dict[str, Any]:
    """Calibrate synthetic model's `lm_head` so `in_dist_cf` pairs are genuinely known.

    Solves a tiny exact minimum-norm ridge update on `lm_head.weight` (leaving all
    transformer blocks untouched) so the synthetic model truly predicts `gold_first_tid`
    on clean prompts and `corrupt_own_first_tid` on corrupt prompts (`corrupt_own_known_frac=1.0`),
    exercising real Tier-1 filtering and the genuine `z_corrupt >> z_gold` C8 regime.
    """
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    lm_head = adapter.lm_head
    if lm_head is None:
        return {"calibrated": False, "reason": "no_lm_head"}

    cf_items = build_in_dist_cf_items(
        list(c_data["test_candidates"]),
        list(c_data["fit_records"]),
        tokenizer,
        seed=seed,
    )
    if not cf_items:
        return {"calibrated": False, "reason": "no_cf_items"}

    d_model = int(adapter.d_model)
    # Keep total distinct prompts strictly < d_model so exact minimum-norm interpolation succeeds
    max_pairs = min(len(cf_items), max(1, min(int(n_calibrate), (d_model - 4) // 2)))
    prompt_targets: dict[str, tuple[int, int]] = {}
    for it in cf_items[:max_pairs]:
        prompt_targets.setdefault(it.p_clean, (int(it.gold_first_tid), int(it.corrupt_own_first_tid)))
        prompt_targets.setdefault(it.p_corrupt, (int(it.corrupt_own_first_tid), int(it.gold_first_tid)))

    prompts = list(prompt_targets.keys())
    targets = [prompt_targets[p] for p in prompts]
    if not prompts:
        return {"calibrated": False, "reason": "empty_prompts"}

    # Capture final pre-lm_head hidden vectors via a clean forward pre-hook on lm_head
    captured: list[torch.Tensor] = []

    def _cap_pre(mod: nn.Module, inp: tuple[Any, ...]) -> None:
        x = inp[0]
        captured.append(x[:, -1, :].detach().float().cpu())

    h = lm_head.register_forward_pre_hook(_cap_pre)
    try:
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        for p in prompts:
            ids = list(tokenizer(p, add_special_tokens=True)["input_ids"])
            inp_t = torch.tensor([ids], device=in_dev, dtype=torch.long)
            attn_t = (inp_t != pad_id).long()
            model(inp_t, attention_mask=attn_t, use_cache=False)
    finally:
        h.remove()

    H = torch.cat(captured, dim=0).to(dtype=torch.float64)  # [M, d]
    W0 = lm_head.weight.detach().to(device="cpu", dtype=torch.float64)  # [V, d]
    M = int(H.shape[0])
    Y = H @ W0.transpose(0, 1)  # [M, V]
    for i, (pos_tid, neg_tid) in enumerate(targets):
        Y[i, pos_tid] = 8.0
        if 0 <= neg_tid < Y.shape[1] and neg_tid != pos_tid:
            Y[i, neg_tid] = -4.0

    R = Y - (H @ W0.transpose(0, 1))  # [M, V]
    gram = H @ H.transpose(0, 1)  # [M, M]
    ridge = 1e-4 * float(torch.diag(gram).mean().clamp_min(1e-8).item())
    coeff = torch.linalg.solve(gram + ridge * torch.eye(M, dtype=torch.float64), R)  # [M, V]
    dW_T = H.transpose(0, 1) @ coeff  # [d, V]
    W_new = (W0 + dW_T.transpose(0, 1)).to(device=lm_head.weight.device, dtype=lm_head.weight.dtype)
    lm_head.weight.copy_(W_new)

    return {
        "calibrated": True,
        "n_pairs": int(max_pairs),
        "n_prompts": int(M),
        "d_model": int(d_model),
    }


def _build_synthetic_model(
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
            seed_tag=f"u1_syn_gemma2_{tag}_s{seed}",
        ).to(device=device, dtype=dtype)
    elif family == "llama":
        model = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=d_model,
            intermediate_size=d_mlp,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"u1_syn_llama_{tag}_s{seed}",
        ).to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported synthetic family {family!r}")
    model.eval()
    return model, tok


# ===========================================================================
# 4. Exact Schema Builders (100% Parity with `audit_u1_parity.py`)
# ===========================================================================


def _build_cell_and_rows(
    *,
    model: str,
    model_family: str,
    stage: str,
    layer: int,
    layer_perturb: int,
    site: str,
    regime: str,
    basis: str,
    selector: str,
    k: int,
    variant: str,
    d_model: int,
    d_basis: int,
    has_post_ffn_norm: bool,
    is_synthetic: bool,
    q_resid_orth_err: float,
    suffix_cache_parity_ok: bool,
    corrupt_own_known_frac: float | None,
    ev: Mapping[str, Any],
    sel_stats: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construct one summary cell dict and its exact `n_items` paired JSONL rows."""
    summ = dict(ev["summary"])
    plus = ev["plus"]
    minus = ev["minus"]
    pert = ev["pert"]
    paired = ev["paired"]
    if minus is None or paired is None:
        raise ValueError("U1 requires paired Rademacher (+dx / -dx) evaluation (minus cannot be None)")

    n_items = int(summ["n_items"])
    max_nm = float(sel_stats.get("max_norm_mismatch", 0.0))
    max_q2 = float(sel_stats.get("max_q2pi_norm_mismatch", 0.0))

    diag_clean = _sanitize_for_json(
        {k_s: v_s for k_s, v_s in sel_stats.items() if not isinstance(v_s, torch.Tensor)}
    )

    cell_id = (
        f"{_slugify(stage)}__{_slugify(model)}__L{int(layer)}__{site}__{regime}"
        f"__{basis}__{selector}__k{int(k)}__{variant}"
    )

    cell: dict[str, Any] = {
        "cell_id": cell_id,
        "model": str(model),
        "model_family": str(model_family),
        "layer": int(layer),
        "layer_perturb": int(layer_perturb),
        "site": str(site),
        "regime": str(regime),
        "basis": str(basis),
        "selector": str(selector),
        "k": int(k),
        "variant": str(variant),
        "d_model": int(d_model),
        "d_basis": int(d_basis),
        "f": float(k) / float(max(1, d_basis)),
        "has_post_ffn_norm": bool(has_post_ffn_norm),
        "is_synthetic": bool(is_synthetic),
        "paired": True,
        "q_resid_orth_err": float(q_resid_orth_err),
        "max_norm_mismatch": max_nm,
        "max_q2pi_norm_mismatch": max_q2,
        "suffix_cache_parity_ok": bool(suffix_cache_parity_ok),
        "corrupt_own_known_frac": _opt_float(corrupt_own_known_frac),
        "diagnostics": diag_clean,
        "metadata": {"stage": str(stage)},
    }
    # Merge all summarized paired metrics (exact keys from schema.summarize_paired_arm)
    for mk, mv in summ.items():
        cell[mk] = _sanitize_for_json(mv)

    p_lp0 = paired["lp0"]
    p_ztg = paired["z_tilde_gold"]
    p_nztc = paired["neg_z_tilde_corrupt"]

    rows: list[dict[str, Any]] = []
    for i in range(n_items):
        lp_p = float(plus["lp0"][i])
        lp_m = float(minus["lp0"][i])
        lp_0 = float(pert["lp0"][i])
        ztg_p = float(plus["z_tilde_gold"][i])
        ztg_m = float(minus["z_tilde_gold"][i])
        ztg_0 = float(pert["z_tilde_gold"][i])
        nztc_p = _opt_float(plus["neg_z_tilde_corrupt"][i])
        nztc_m = _opt_float(minus["neg_z_tilde_corrupt"][i])
        nztc_0 = _opt_float(pert["neg_z_tilde_corrupt"][i])
        acc_p = float(plus["acc_top1"][i])
        acc_m = float(minus["acc_top1"][i])
        acc_0 = float(pert["acc_top1"][i])

        rows.append(
            {
                "model": str(model),
                "layer": int(layer),
                "site": str(site),
                "regime": str(regime),
                "basis": str(basis),
                "selector": str(selector),
                "k": int(k),
                "variant": str(variant),
                "item_idx": int(i),
                "paired": True,
                "lp0_plus": lp_p,
                "lp0_minus": lp_m,
                "lp0_pert": lp_0,
                "dlp0": float(p_lp0["delta_plus"][i]),
                "dlp0_minus": float(p_lp0["delta_minus"][i]),
                "odd_lp0": float(p_lp0["odd"][i]),
                "even_lp0": float(p_lp0["even"][i]),
                "ztg_plus": ztg_p,
                "ztg_minus": ztg_m,
                "ztg_pert": ztg_0,
                "dz_tilde_gold": float(p_ztg["delta_plus"][i]),
                "odd_z_tilde_gold": float(p_ztg["odd"][i]),
                "even_z_tilde_gold": float(p_ztg["even"][i]),
                "nztc_plus": nztc_p,
                "nztc_minus": nztc_m,
                "nztc_pert": nztc_0,
                "dneg_z_tilde_corrupt": _opt_float(p_nztc["delta_plus"][i]),
                "odd_neg_z_tilde_corrupt": _opt_float(p_nztc["odd"][i]),
                "even_neg_z_tilde_corrupt": _opt_float(p_nztc["even"][i]),
                "acc_plus": acc_p,
                "acc_minus": acc_m,
                "acc_pert": acc_0,
                "dacc_plus": float(acc_p - acc_0),
            }
        )

    return cell, rows


# ===========================================================================
# 5. Core Basis-Unit Evaluator, Residual PCA, & Theorem 1* Fit Aggregator
# ===========================================================================


@torch.no_grad()
def _fit_resid_pca_svd_basis(
    clean_x_resid: torch.Tensor,  # [N, d]
    pert_x_resid: torch.Tensor,  # [N, d]
    *,
    linalg_dev: torch.device,
    out_dev: torch.device,
) -> tuple[torch.Tensor, float]:
    """Fit an exact `[d, d]` orthonormal PCA/SVD basis on centered `[clean_x_resid; pert_x_resid]`."""
    svd_dev = torch.device("cpu") if linalg_dev.type == "mps" else linalg_dev
    x_all = torch.cat([clean_x_resid.detach(), pert_x_resid.detach()], dim=0).to(
        device=svd_dev, dtype=torch.float64
    )
    x_cent = x_all - x_all.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_cent, full_matrices=True)  # vh: [d, d]
    w_pca = vh.transpose(0, 1).to(device=out_dev, dtype=torch.float32).contiguous()  # [d, d]
    d_m = int(w_pca.shape[0])
    orth_err = float(
        (
            torch.linalg.norm(w_pca.transpose(0, 1) @ w_pca - torch.eye(d_m, device=out_dev))
            / math.sqrt(float(d_m))
        ).item()
    )
    if orth_err >= 1e-4:
        raise AssertionError(f"resid_pca_svd orthogonality failed: err={orth_err:.3e}")
    return w_pca, orth_err


@torch.no_grad()
def _fit_w_down_svd_basis(
    w_down: torch.Tensor,  # [d, D_mlp]
    *,
    linalg_dev: torch.device,
    out_dev: torch.device,
) -> torch.Tensor:
    svd_dev = torch.device("cpu") if linalg_dev.type == "mps" else linalg_dev
    u64, _, _ = torch.linalg.svd(w_down.detach().to(device=svd_dev, dtype=torch.float64), full_matrices=False)
    return u64.to(device=out_dev, dtype=torch.float32).contiguous()


def _compute_r2_and_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float | None]:
    if not y_true or len(y_true) != len(y_pred):
        return {"n": 0, "r2": None, "mae": None, "rmse": None, "pearson_r": None}
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(yt.size)
    if n == 0:
        return {"n": 0, "r2": None, "mae": None, "rmse": None, "pearson_r": None}
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
    if n >= 2 and float(np.std(yt)) > 1e-12 and float(np.std(yp)) > 1e-12:
        pr = float(np.corrcoef(yt, yp)[0, 1])
    else:
        pr = None
    return {
        "n": n,
        "r2": _opt_float(r2),
        "mae": _opt_float(mae),
        "rmse": _opt_float(rmse),
        "pearson_r": _opt_float(pr),
    }


def _evaluate_and_checkpoint_basis_unit(
    *,
    ckpt_dir: Path,
    stage: str,
    model_name: str,
    model_family: str,
    layer: int,
    layer_perturb: int,
    site: str,
    regime: str,
    basis: U1BasisContext,
    signals: SelectorSignals,
    evaluator: U1SuffixEvaluator,
    selectors: Sequence[str],
    k_grid: Sequence[int],
    seed: int,
    has_post_ffn_norm: bool,
    is_synthetic: bool,
    q_resid_orth_err: float,
    suffix_cache_parity_ok: bool,
    suffix_parity_stats: Mapping[str, Any],
    corrupt_own_known_frac: float | None,
    extra_unit_meta: Mapping[str, Any] | None = None,
    theorem1_eval_grads: Mapping[str, torch.Tensor] | None = None,
    case_b_kwargs: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one `(stage, model, layer, site, regime, basis)` unit and checkpoint atomically."""
    t0 = time.perf_counter()
    slug = _unit_slug(stage, model_name, layer, site, regime, basis.name)
    k_eff_grid = list(dict.fromkeys([max(1, min(int(k), basis.d_basis)) for k in k_grid]))

    # Shared pure-noise coordinates across all selectors on this basis for apples-to-apples comparison
    pure_noise_dc = sample_matched_pure_noise_delta_c(
        basis.delta_c,
        seed_parts=("u1_pure_noise", stage, model_name, layer, site, regime, basis.name, seed),
    )

    unit_cells: list[dict[str, Any]] = []
    unit_rows: list[dict[str, Any]] = []
    theorem1_entries: list[dict[str, Any]] = []

    # Cache Sigma_W empirical frame metrics per signed selector (independent of k!)
    frame_cache_lp0: dict[str, dict[str, Any]] = {}
    frame_cache_ztg: dict[str, dict[str, Any]] = {}

    def _method_grad_for_t1(sel_name: str) -> torch.Tensor | None:
        if sel_name == "atp_signed":
            return signals.grad_atp
        if sel_name == "relp_1bwd_no_ah":
            return signals.grad_relp_no_ah
        if sel_name == "relp_1bwd_ah":
            return signals.grad_relp_ah
        if sel_name == "ig_10":
            return signals.grad_ig10
        return None

    for selector in selectors:
        for k_val in k_eff_grid:
            arms = compute_selector_arms(
                basis,
                signals,
                selector,
                k=int(k_val),
                include_nulls=True,
                include_pure_noise=True,
                pure_noise_delta_c=pure_noise_dc,
                match_qresid_k_eff=True,
            )
            for variant, (dx_out, sel_stats) in arms.items():
                ev = evaluator.eval_delta_paired(dx_out, eval_minus=True)
                cell, rows = _build_cell_and_rows(
                    model=model_name,
                    model_family=model_family,
                    stage=stage,
                    layer=layer,
                    layer_perturb=layer_perturb,
                    site=site,
                    regime=regime,
                    basis=basis.name,
                    selector=selector,
                    k=int(k_val),
                    variant=variant,
                    d_model=basis.d_model,
                    d_basis=basis.d_basis,
                    has_post_ffn_norm=has_post_ffn_norm,
                    is_synthetic=is_synthetic,
                    q_resid_orth_err=q_resid_orth_err,
                    suffix_cache_parity_ok=suffix_cache_parity_ok,
                    corrupt_own_known_frac=corrupt_own_known_frac,
                    ev=ev,
                    sel_stats=sel_stats,
                )
                unit_cells.append(cell)
                unit_rows.extend(rows)

            # Exact Theorem 1* Bessel-K0 + Sigma_W frame quantitative check (Stage-0B)
            if (
                theorem1_eval_grads is not None
                and selector in THEOREM1_STAR_SELECTORS
                and basis.W_unit is not None
            ):
                g_meth = _method_grad_for_t1(selector)
                g_lp0 = theorem1_eval_grads.get("grad_lp0")
                g_ztg = theorem1_eval_grads.get("grad_z_tilde")
                if g_meth is not None and g_lp0 is not None:
                    if selector not in frame_cache_lp0:
                        frame_cache_lp0[selector] = compute_empirical_frame_metrics(
                            basis.W_unit, g_meth, g_lp0
                        )
                    fm_lp0 = frame_cache_lp0[selector]
                    pred_lp0 = predict_theorem1_star_cosine(
                        d=basis.d_model,
                        D_eff=float(basis.d_basis),
                        k=int(k_val),
                        cos_sg_grad=float(fm_lp0["cos_sg_grad"]),
                        lam_eff=float(fm_lp0["lam_eff"]),
                    )
                    emp_q2_lp0 = _mean_vec_cosine(arms["q2pi_D_norm_matched"][0], g_lp0)
                    emp_pn_lp0 = _mean_vec_cosine(arms["pure_noise_norm_matched"][0], g_lp0)

                    t1_entry: dict[str, Any] = {
                        "model": str(model_name),
                        "layer": int(layer),
                        "site": str(site),
                        "regime": str(regime),
                        "basis": str(basis.name),
                        "selector": str(selector),
                        "k": int(k_val),
                        "d": int(basis.d_model),
                        "D_eff": float(basis.d_basis),
                        "lam_eff": float(fm_lp0["lam_eff"]),
                        "cos_sg_grad": float(fm_lp0["cos_sg_grad"]),
                        "cos_g_grad": float(fm_lp0["cos_g_grad"]),
                        "u_kurtosis": float(fm_lp0["u_kurtosis"]),
                        "alpha_k": float(pred_lp0["alpha_k"]),
                        "pred_cos": float(pred_lp0["pred_cos"]),
                        "emp_cos_q2pi": float(emp_q2_lp0),
                        "emp_cos_pure_noise": float(emp_pn_lp0),
                        "abs_err_pure_noise": abs(float(emp_pn_lp0) - float(pred_lp0["pred_cos"])),
                        "abs_err_q2pi": abs(float(emp_q2_lp0) - float(pred_lp0["pred_cos"])),
                    }
                    if g_ztg is not None:
                        if selector not in frame_cache_ztg:
                            frame_cache_ztg[selector] = compute_empirical_frame_metrics(
                                basis.W_unit, g_meth, g_ztg
                            )
                        fm_zt = frame_cache_ztg[selector]
                        pred_zt = predict_theorem1_star_cosine(
                            d=basis.d_model,
                            D_eff=float(basis.d_basis),
                            k=int(k_val),
                            cos_sg_grad=float(fm_zt["cos_sg_grad"]),
                            lam_eff=float(fm_zt["lam_eff"]),
                        )
                        t1_entry["pred_cos_z_tilde"] = float(pred_zt["pred_cos"])
                        t1_entry["emp_cos_q2pi_z_tilde"] = float(
                            _mean_vec_cosine(arms["q2pi_D_norm_matched"][0], g_ztg)
                        )
                        t1_entry["emp_cos_pure_noise_z_tilde"] = float(
                            _mean_vec_cosine(arms["pure_noise_norm_matched"][0], g_ztg)
                        )
                    theorem1_entries.append(t1_entry)

    # Optional Stage-0B Case-B `relp_per_pert` midpoint verification
    case_b_res: dict[str, Any] | None = None
    if case_b_kwargs is not None:
        case_b_res = evaluate_relp_per_pert_check(
            evaluator,
            basis,
            pure_noise_delta_c=pure_noise_dc,
            eval_minus=True,
            **case_b_kwargs,
        )

    unit_meta: dict[str, Any] = {
        "slug": slug,
        "stage": stage,
        "model": model_name,
        "model_family": model_family,
        "layer": int(layer),
        "layer_perturb": int(layer_perturb),
        "site": site,
        "regime": regime,
        "basis": basis.name,
        "d_model": int(basis.d_model),
        "d_basis": int(basis.d_basis),
        "k_grid": k_eff_grid,
        "selectors": list(selectors),
        "n_cells": len(unit_cells),
        "n_rows": len(unit_rows),
        "q_resid_orth_err": float(q_resid_orth_err),
        "suffix_cache_parity_ok": bool(suffix_cache_parity_ok),
        "suffix_cache_parity": _sanitize_for_json(suffix_parity_stats),
        "corrupt_own_known_frac": _opt_float(corrupt_own_known_frac),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
    }
    if extra_unit_meta:
        unit_meta.update(_sanitize_for_json(extra_unit_meta))
    if case_b_res is not None:
        unit_meta["case_b_relp_per_pert"] = _sanitize_for_json(case_b_res)

    payload = {
        "schema_version": U1_SCHEMA_VERSION,
        "slug": slug,
        "unit_meta": unit_meta,
        "theorem1_star_entries": _sanitize_for_json(theorem1_entries),
        "cells": _sanitize_for_json(unit_cells),
    }
    _save_checkpoint_unit(ckpt_dir, slug, payload, unit_rows)
    print(
        f"  [done] {slug} | cells={len(unit_cells)} rows={len(unit_rows)} "
        f"({unit_meta['elapsed_seconds']:.2f}s)",
        flush=True,
    )
    return payload, unit_rows


# ===========================================================================
# 6. Shared Helper: Load SAE, Encode + Offload Encoder Immediately
# ===========================================================================


@torch.no_grad()
def _encode_sae_and_offload(
    loaded_dict: LoadedDictionary,
    *,
    x_clean: torch.Tensor,
    x_pert: torch.Tensor,
    q_resid_mat: torch.Tensor,
    m_clean_raw_for_gemma_audit: torch.Tensor | None = None,
    is_synthetic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Encode clean, pert, and Q_resid-rotated pairs, run Gemma-2 FVU check, then delete encoder!"""
    dev = q_resid_mat.device
    xc = x_clean.to(device=dev, dtype=torch.float32)
    xp = x_pert.to(device=dev, dtype=torch.float32)

    x_clean_hat, c_clean, m_clean_stats = loaded_dict.forward_with_metrics(xc)
    x_pert_hat, c_pert, m_pert_stats = loaded_dict.forward_with_metrics(xp)

    # Exact Q_resid rotation around clean mean
    mu_x = xc.mean(dim=0, keepdim=True)
    xc_rot = mu_x + (xc - mu_x) @ q_resid_mat
    xp_rot = mu_x + (xp - mu_x) @ q_resid_mat
    _, c_clean_qres, m_qres_clean = loaded_dict.forward_with_metrics(xc_rot)
    _, c_pert_qres, m_qres_pert = loaded_dict.forward_with_metrics(xp_rot)

    diag: dict[str, Any] = {
        "sae_name": loaded_dict.name,
        "d_sae": int(loaded_dict.d_sae),
        "clean": m_clean_stats,
        "perturbed": m_pert_stats,
        "q_resid_clean": m_qres_clean,
        "q_resid_perturbed": m_qres_pert,
        "delta_recon_cos": float(
            F.cosine_similarity(xc - xp, x_clean_hat - x_pert_hat, dim=-1).mean().item()
        ),
    }

    if m_clean_raw_for_gemma_audit is not None:
        m_raw = m_clean_raw_for_gemma_audit.to(device=dev, dtype=torch.float32)
        m_raw_hat, _, m_raw_stats = loaded_dict.forward_with_metrics(m_raw)
        clean_fvu_m_post = float(m_clean_stats["fvu"])
        clean_fvu_m_raw = float(m_raw_stats["fvu"])
        clean_cos_m_post = float(F.cosine_similarity(xc, x_clean_hat, dim=-1).mean().item())
        clean_cos_m_raw = float(F.cosine_similarity(m_raw, m_raw_hat, dim=-1).mean().item())
        diag["clean_fvu_m_post"] = clean_fvu_m_post
        diag["clean_fvu_m_raw"] = clean_fvu_m_raw
        diag["clean_cos_m_post"] = clean_cos_m_post
        diag["clean_cos_m_raw"] = clean_cos_m_raw
        diag["m_post_beats_m_raw"] = bool(clean_fvu_m_post < clean_fvu_m_raw)
        if not is_synthetic:
            if not (clean_fvu_m_post < clean_fvu_m_raw):
                raise AssertionError(
                    f"Gemma-2 mlp_out SAE FVU invariant FAILED: "
                    f"clean_fvu_m_post ({clean_fvu_m_post:.6f}) >= clean_fvu_m_raw ({clean_fvu_m_raw:.6f})"
                )
            if clean_fvu_m_post >= 1.0 or clean_cos_m_post <= 0.50:
                raise AssertionError(
                    f"Gemma-2 mlp_out SAE recon quality FAILED: "
                    f"clean_fvu_m_post={clean_fvu_m_post:.4f}, cos={clean_cos_m_post:.4f}"
                )

    delta_c = (c_clean - c_pert).detach().cpu()
    delta_c_qres = (c_clean_qres - c_pert_qres).detach().cpu()

    # Immediately delete encoder weights to keep peak VRAM <= 28 GB!
    loaded_dict.offload_encoder(delete=True)
    w_unit = loaded_dict.W_unit.detach()  # [d_model, d_sae] fp32 on device
    return w_unit, delta_c, delta_c_qres, diag


def _verify_suffix_parity(
    evaluator: U1SuffixEvaluator,
    delta_test: torch.Tensor,
    model: nn.Module,
    tag: str,
) -> tuple[bool, dict[str, Any]]:
    stats = evaluator.verify_parity_against_full_forward(
        delta_test.detach().cpu(),
        max_items=min(4, evaluator.n_items),
    )
    model_dtype = next(model.parameters()).dtype
    lp0_tol = 1e-4 if model_dtype == torch.float32 else 5e-2
    ok = bool(math.isfinite(stats["max_abs_lp0_diff"]) and stats["max_abs_lp0_diff"] <= lp0_tol)
    if not ok:
        raise AssertionError(
            f"Suffix-cache parity FAILED for {tag}: "
            f"max_abs_lp0_diff={stats['max_abs_lp0_diff']:.4e} > tol={lp0_tol:.1e} "
            f"(max_abs_logit_diff={stats['max_abs_logit_diff']:.4e})"
        )
    return ok, stats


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
        raise AssertionError(f"Q_resid orthogonality check FAILED ({tag}): err={orth_err:.3e}")
    return q_mat, orth_err


# ===========================================================================
# 7. Stage-0A Gemma-2 9B Runner (Sequential Donor -> Target Staging)
# ===========================================================================


def _run_stage0a_gemma2(
    *,
    args: argparse.Namespace,
    ckpt_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    k_grid: list[int],
    n_eval: int,
    n_fit_xfamily: int,
    c_data: Mapping[str, Any],
    syn_d_model: int,
    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: dict[str, int],
) -> None:
    is_syn = bool(args.dryrun_synthetic)
    model_name = SYNTHETIC_GEMMA_MODEL if is_syn else DEFAULT_GEMMA_MODEL
    donor_name = SYNTHETIC_LLAMA_MODEL if is_syn else DEFAULT_GEMMA_DONOR
    layer = SYNTHETIC_LAYER if is_syn else DEFAULT_GEMMA_LAYER
    donor_layer = SYNTHETIC_DONOR_LAYER if is_syn else DEFAULT_GEMMA_DONOR_LAYER
    grad_bs = int(args.grad_batch_size) if args.grad_batch_size is not None else 12

    planned_units: list[tuple[str, str, str]] = []  # (regime, site, basis)
    for regime in ("in_dist_cf", "plato_xfamily"):
        for bname in GEMMA_MLP_BASES:
            planned_units.append((regime, "mlp_out", bname))
        for bname in GEMMA_RESID_BASES:
            planned_units.append((regime, "resid_post", bname))

    missing_units = [
        u
        for u in planned_units
        if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug("stage0a", model_name, layer, u[1], u[0], u[2])))
    ]

    if not missing_units:
        print(f"[Stage-0A Gemma-2] All {len(planned_units)} units already complete; skipping model load.", flush=True)
        for regime, site, bname in planned_units:
            slug = _unit_slug("stage0a", model_name, layer, site, regime, bname)
            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
            registry.append((slug, payload, rows))
            resume_counters["n_skipped_units"] += 1
        return

    need_plato = any(u[0] == "plato_xfamily" for u in missing_units)
    target_tok: Any
    donor_bundle: dict[str, Any] | None = None
    neutral_align: dict[str, Any] | None = None

    # 1. Sequential VRAM staging: load donor FIRST for plato_xfamily, capture bundle, then FREE donor!
    if is_syn:
        target_model, target_tok = _build_synthetic_model(
            "gemma2", d_model=syn_d_model, device=device, dtype=dtype, seed=args.seed, tag="tgt"
        )
        _calibrate_synthetic_lm_head(
            target_model, target_tok, c_data, seed=args.seed, n_calibrate=max(n_eval + 4, 12)
        )
        if need_plato:
            donor_model, donor_tok = _build_synthetic_model(
                "llama", d_model=max(40, syn_d_model - 16), device=device, dtype=dtype, seed=args.seed, tag="don"
            )
            n_neutral = max(0, int(n_fit_xfamily) - len(c_data["fit_records"]))
            if n_neutral > 0:
                passages, _ = load_neutral_calibration_corpus(
                    target_tokens=n_neutral, synthetic=True, seed=args.seed
                )
                neutral_align = align_word_end_tokens_across_tokenizers(
                    passages, donor_tok, target_tok, max_pairs=n_neutral
                )
            donor_bundle = capture_donor_bundle(
                donor_model,
                donor_tok,
                [donor_layer],
                c_data=c_data,
                neutral_align=neutral_align,
                batch_size=args.batch_size,
            )
            del donor_model
            _clear_cuda_cache()
    else:
        target_tok = load_hf_tokenizer_clean(model_name)
        if need_plato:
            print(f"[Stage-0A Gemma-2] Loading donor {donor_name} FIRST (sequential VRAM staging)...", flush=True)
            donor_tok = load_hf_tokenizer_clean(donor_name)
            donor_model = load_hf_causal_lm_clean(donor_name, device=device, dtype=dtype)
            n_neutral = max(0, int(n_fit_xfamily) - len(c_data["fit_records"]))
            if n_neutral > 0:
                passages, _ = load_neutral_calibration_corpus(
                    target_tokens=n_neutral, synthetic=False, seed=args.seed
                )
                neutral_align = align_word_end_tokens_across_tokenizers(
                    passages, donor_tok, target_tok, max_pairs=n_neutral
                )
            donor_bundle = capture_donor_bundle(
                donor_model,
                donor_tok,
                [donor_layer],
                c_data=c_data,
                neutral_align=neutral_align,
                batch_size=args.batch_size,
            )
            _free_model_memory(donor_model)
            del donor_model
            _clear_cuda_cache()
            print("[Stage-0A Gemma-2] Donor bundle captured and donor model freed.", flush=True)

        print(f"[Stage-0A Gemma-2] Loading target {model_name}...", flush=True)
        target_model = load_hf_causal_lm_clean(model_name, device=device, dtype=dtype)

    try:
        adapter = _ensure_adapter(target_model)
        in_dev = _get_input_device(adapter)
        linalg_dev = torch.device(resolve_linalg_device(in_dev))
        spec_bas = adapter.get_layer(layer)
        assert spec_bas.dense_mlp is not None
        has_post_ffn = bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None)
        if not has_post_ffn:
            raise RuntimeError(f"Expected Gemma-2 layer {layer} to have post_feedforward_layernorm")
        gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec_bas.post_ffn_norm)
        gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)

        w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)  # [d, D_mlp]
        d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
        w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
        w_mlp_unit = w_down / w_down_norms.unsqueeze(0)
        u_svd_unit = _fit_w_down_svd_basis(w_down, linalg_dev=linalg_dev, out_dev=in_dev)

        for regime in ("in_dist_cf", "plato_xfamily"):
            reg_units = [(s, b) for r, s, b in planned_units if r == regime]
            reg_missing = [
                (s, b)
                for s, b in reg_units
                if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug("stage0a", model_name, layer, s, regime, b)))
            ]
            if not reg_missing:
                for site, bname in reg_units:
                    slug = _unit_slug("stage0a", model_name, layer, site, regime, bname)
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                continue

            print(f"[Stage-0A Gemma-2] Preparing regime={regime} at L{layer}...", flush=True)
            state: U1RegimeState = prepare_u1_regime_state(
                target_model,
                target_tok,
                None,
                None,
                layer_idx=layer,
                donor_layer_idx=donor_layer if regime == "plato_xfamily" else None,
                regime=regime,
                n_eval=n_eval,
                n_fit_xfamily=n_fit_xfamily,
                synthetic=is_syn,
                seed=args.seed,
                batch_size=args.batch_size,
                c_data=c_data,
                donor_bundle=donor_bundle if regime == "plato_xfamily" else None,
                neutral_align=neutral_align if regime == "plato_xfamily" else None,
            )

            corrupt_own_frac = state.metadata.get("corrupt_own_known_frac")
            evaluator = U1SuffixEvaluator(
                target_model,
                target_tok,
                layer_idx=layer,
                prompts=state.prompts,
                positions=state.positions,
                grades=state.grades,
                gold_tids=state.gold_tids,
                corrupt_tids=state.corrupt_tids,
                pool_cands_per_item=state.pool_cands_per_item,
                batch_size=args.batch_size,
                grad_batch_size=grad_bs,
                layer_perturb=state.layer_perturb,
                swap_vectors=state.swap_vectors,
            )
            delta_m_post_full = (state.clean_m_post - state.pert_m_post).to(device=in_dev, dtype=torch.float32)
            delta_m_raw_full = (state.clean_m_raw - state.pert_m_raw).to(device=in_dev, dtype=torch.float32)
            delta_resid_full = (state.clean_x_resid - state.pert_x_resid).to(device=in_dev, dtype=torch.float32)
            assert state.clean_mlp_acts is not None and state.pert_mlp_acts is not None
            delta_a = (state.clean_mlp_acts - state.pert_mlp_acts).to(device=in_dev, dtype=torch.float32)
            m_pert_raw = state.pert_m_raw.to(device=in_dev, dtype=torch.float32)
            m_pert_post = state.pert_m_post.to(device=in_dev, dtype=torch.float32)

            parity_ok, parity_stats = _verify_suffix_parity(
                evaluator, delta_m_post_full, target_model, tag=f"{model_name}_L{layer}_{regime}"
            )
            q_resid_mat, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_gemma2_{regime}_q_resid", device=in_dev
            )

            # Shared AtP + top-16 Jacobian signals (post-norm residual space)
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=grad_bs)
            sig_post = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"],
                jac_topm=atp_sigs["jac_topm"],
            )

            # Pre-norm VJP gradients for geglu_mlp_exact_prenorm
            g_raw = rmsnorm_vjp_fp32(m_pert_raw, gamma_post, eps_post, atp_sigs["grad_margin"].to(in_dev)).cpu()
            j_in = atp_sigs["jac_topm"].to(in_dev)
            j_raw = rmsnorm_vjp_fp32(m_pert_raw.unsqueeze(1).expand_as(j_in), gamma_post, eps_post, j_in).cpu()
            sig_prenorm = SelectorSignals(grad_atp=g_raw, jac_topm=j_raw)

            def _run_or_load(site: str, bname: str, build_fn: Any) -> None:
                slug = _unit_slug("stage0a", model_name, layer, site, regime, bname)
                if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                    return
                bctx, b_sigs, extra_meta, cleanup_obj = build_fn()
                try:
                    payload, rows = _evaluate_and_checkpoint_basis_unit(
                        ckpt_dir=ckpt_dir,
                        stage="stage0a",
                        model_name=model_name,
                        model_family="gemma2",
                        layer=layer,
                        layer_perturb=state.layer_perturb,
                        site=site,
                        regime=regime,
                        basis=bctx,
                        signals=b_sigs,
                        evaluator=evaluator,
                        selectors=STAGE0A_GEMMA_SELECTORS,
                        k_grid=k_grid,
                        seed=args.seed,
                        has_post_ffn_norm=True,
                        is_synthetic=is_syn,
                        q_resid_orth_err=q_resid_orth_err,
                        suffix_cache_parity_ok=parity_ok,
                        suffix_parity_stats=parity_stats,
                        corrupt_own_known_frac=corrupt_own_frac,
                        extra_unit_meta=extra_meta,
                    )
                    registry.append((slug, payload, rows))
                    resume_counters["n_computed_units"] += 1
                finally:
                    del bctx, cleanup_obj
                    _clear_cuda_cache()

            # --- Site 1: mlp_out ---
            def _build_gemma_mlp_sae() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                loaded = (
                    build_synthetic_dictionary(
                        d_model,
                        max(256, d_model * 4),
                        kind="sae",
                        family="gemma_scope_9b",
                        site="mlp_out",
                        layer=layer,
                        seed=args.seed,
                        device=in_dev,
                    )
                    if is_syn
                    else load_gemma_scope_9b_sae(layer=layer, site="mlp_out", width_spec="131k", device=in_dev)
                )
                w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                    loaded,
                    x_clean=state.clean_m_post,
                    x_pert=state.pert_m_post,
                    q_resid_mat=q_resid_mat,
                    m_clean_raw_for_gemma_audit=state.clean_m_raw,
                    is_synthetic=is_syn,
                )
                bctx = U1BasisContext(
                    name="sae_131k",
                    W_unit=w_u,
                    delta_c=dc,
                    delta_c_qresid=dc_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=loaded.d_sae, seed=args.seed, tag=f"u1_g2_mlp_sae_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=8 if loaded.d_sae >= 65536 else 16,
                    compute_device=in_dev,
                )
                extra = {
                    "sae_diagnostics": s_diag,
                    "clean_fvu_m_post": s_diag["clean_fvu_m_post"],
                    "clean_fvu_m_raw": s_diag["clean_fvu_m_raw"],
                    "regime_diagnostics": state.metadata,
                }
                return bctx, sig_post, extra, loaded

            def _build_gemma_geglu_prenorm() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                dc_raw = (delta_a * w_down_norms.unsqueeze(0)).cpu()
                dc_raw_qr = solve_min_norm_dict_coords(
                    w_mlp_unit, delta_m_raw_full @ q_resid_mat, is_orthonormal=False
                ).cpu()

                def _lift(
                    dm_raw: torch.Tensor,
                    _mp: torch.Tensor = m_pert_raw,
                    _mpp: torch.Tensor = m_pert_post,
                    _gp: torch.Tensor = gamma_post,
                    _ep: float = eps_post,
                ) -> torch.Tensor:
                    return apply_rmsnorm_fp32(_mp + dm_raw.to(_mp.device), _gp, _ep) - _mpp

                bctx = U1BasisContext(
                    name="geglu_mlp_exact_prenorm",
                    W_unit=w_mlp_unit,
                    delta_c=dc_raw,
                    delta_c_qresid=dc_raw_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=d_mlp, seed=args.seed, tag=f"u1_g2_prenorm_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    post_ffn_lift_fn=_lift,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_prenorm, {"regime_diagnostics": state.metadata}, None

            def _build_gemma_geglu_postnorm_lin() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                lin_b = LinearizedPostFFNBasis(
                    w_mlp_unit,
                    m_pert_raw,
                    gamma_post,
                    eps_post,
                    normalize_columns=True,
                    device=in_dev,
                )
                assert lin_b.nu is not None
                dc_lin = ((delta_a * w_down_norms.unsqueeze(0)) * lin_b.nu).cpu()
                dy_lin_full = lin_b.decode_coords(dc_lin)
                dc_lin_qr = lin_b.solve_min_norm_coords(dy_lin_full @ q_resid_mat).cpu()
                lin_cos = float(F.cosine_similarity(delta_m_post_full, dy_lin_full, dim=-1).mean().item())
                bctx = U1BasisContext(
                    name="geglu_mlp_postnorm_lin",
                    W_unit=None,
                    delta_c=dc_lin,
                    delta_c_qresid=dc_lin_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=d_mlp, seed=args.seed, tag=f"u1_g2_postlin_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    lin_post_basis=lin_b,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_post, {"linearization_cos": lin_cos, "regime_diagnostics": state.metadata}, lin_b

            def _build_gemma_w_down_svd() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                dc_svd = (delta_m_post_full @ u_svd_unit).cpu()
                dc_svd_qr = ((delta_m_post_full @ q_resid_mat) @ u_svd_unit).cpu()
                bctx = U1BasisContext(
                    name="w_down_svd",
                    W_unit=u_svd_unit,
                    delta_c=dc_svd,
                    delta_c_qresid=dc_svd_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=d_model, seed=args.seed, tag=f"u1_g2_svd_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_post, {"regime_diagnostics": state.metadata}, None

            _run_or_load("mlp_out", "sae_131k", _build_gemma_mlp_sae)
            _run_or_load("mlp_out", "geglu_mlp_exact_prenorm", _build_gemma_geglu_prenorm)
            _run_or_load("mlp_out", "geglu_mlp_postnorm_lin", _build_gemma_geglu_postnorm_lin)
            _run_or_load("mlp_out", "w_down_svd", _build_gemma_w_down_svd)

            # --- Site 2: resid_post ---
            def _build_gemma_resid_sae() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                loaded = (
                    build_synthetic_dictionary(
                        d_model,
                        max(256, d_model * 4),
                        kind="sae",
                        family="gemma_scope_9b",
                        site="resid_post",
                        layer=layer,
                        seed=args.seed + 11,
                        device=in_dev,
                    )
                    if is_syn
                    else load_gemma_scope_9b_sae(layer=layer, site="resid_post", width_spec="131k", device=in_dev)
                )
                w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                    loaded,
                    x_clean=state.clean_x_resid,
                    x_pert=state.pert_x_resid,
                    q_resid_mat=q_resid_mat,
                    m_clean_raw_for_gemma_audit=None,
                    is_synthetic=is_syn,
                )
                bctx = U1BasisContext(
                    name="sae_131k",
                    W_unit=w_u,
                    delta_c=dc,
                    delta_c_qresid=dc_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=loaded.d_sae, seed=args.seed, tag=f"u1_g2_res_sae_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=8 if loaded.d_sae >= 65536 else 16,
                    compute_device=in_dev,
                )
                return bctx, sig_post, {"sae_diagnostics": s_diag, "regime_diagnostics": state.metadata}, loaded

            def _build_gemma_resid_pca() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                w_pca, pca_err = _fit_resid_pca_svd_basis(
                    state.clean_x_resid, state.pert_x_resid, linalg_dev=linalg_dev, out_dev=in_dev
                )
                dc_pca = (delta_resid_full @ w_pca).cpu()
                dc_pca_qr = ((delta_resid_full @ q_resid_mat) @ w_pca).cpu()
                bctx = U1BasisContext(
                    name="resid_pca_svd",
                    W_unit=w_pca,
                    delta_c=dc_pca,
                    delta_c_qresid=dc_pca_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer, d_act=d_model, seed=args.seed, tag=f"u1_g2_res_pca_{regime}", device=in_dev
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_post, {"pca_orth_err": pca_err, "regime_diagnostics": state.metadata}, w_pca

            _run_or_load("resid_post", "sae_131k", _build_gemma_resid_sae)
            _run_or_load("resid_post", "resid_pca_svd", _build_gemma_resid_pca)

            del evaluator, state, atp_sigs
            _clear_cuda_cache()
    finally:
        if not is_syn:
            _free_model_memory(target_model)
        del target_model
        _clear_cuda_cache()


# ===========================================================================
# 8. Shared Llama-3.1-8B L16 Runner (Stage-0A C8 + Stage-0B RelP/IG-10/T1*)
# ===========================================================================


def _run_llama_l16_stages(
    *,
    args: argparse.Namespace,
    ckpt_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    k_grid: list[int],
    n_eval: int,
    c_data: Mapping[str, Any],
    syn_d_model: int,
    run_stage0a_c8: bool,
    run_stage0b: bool,
    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: dict[str, int],
) -> None:
    if not (run_stage0a_c8 or run_stage0b):
        return

    is_syn = bool(args.dryrun_synthetic)
    model_name = SYNTHETIC_LLAMA_MODEL if is_syn else DEFAULT_LLAMA_MODEL
    layer = SYNTHETIC_LAYER if is_syn else DEFAULT_LLAMA_LAYER
    grad_bs = int(args.grad_batch_size) if args.grad_batch_size is not None else 16
    regime = "in_dist_cf"

    planned_c8 = [("stage0a", "resid_post", b) for b in LLAMA_C8_RESID_BASES] if run_stage0a_c8 else []
    planned_0b = [("stage0b", "mlp_out", b) for b in STAGE0B_MLP_BASES] if run_stage0b else []
    planned_all = planned_c8 + planned_0b

    missing = [
        u
        for u in planned_all
        if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(u[0], model_name, layer, u[1], regime, u[2])))
    ]
    if not missing:
        print(f"[Llama L{layer}] All {len(planned_all)} units already complete; skipping model load.", flush=True)
        for st, site, bname in planned_all:
            slug = _unit_slug(st, model_name, layer, site, regime, bname)
            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
            registry.append((slug, payload, rows))
            resume_counters["n_skipped_units"] += 1
        return

    if is_syn:
        llama_model, llama_tok = _build_synthetic_model(
            "llama", d_model=syn_d_model, device=device, dtype=dtype, seed=args.seed + 7, tag="llama_main"
        )
        _calibrate_synthetic_lm_head(
            llama_model, llama_tok, c_data, seed=args.seed, n_calibrate=max(n_eval + 4, 12)
        )
    else:
        print(f"[Llama L{layer}] Loading {model_name}...", flush=True)
        llama_tok = load_hf_tokenizer_clean(model_name)
        llama_model = load_hf_causal_lm_clean(model_name, device=device, dtype=dtype)

    try:
        adapter = _ensure_adapter(llama_model)
        in_dev = _get_input_device(adapter)
        linalg_dev = torch.device(resolve_linalg_device(in_dev))
        spec_bas = adapter.get_layer(layer)
        assert spec_bas.dense_mlp is not None

        w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
        d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
        w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
        w_mlp_unit = w_down / w_down_norms.unsqueeze(0)

        print(f"[Llama L{layer}] Preparing shared in_dist_cf state...", flush=True)
        state: U1RegimeState = prepare_u1_regime_state(
            llama_model,
            llama_tok,
            None,
            None,
            layer_idx=layer,
            donor_layer_idx=None,
            regime=regime,
            n_eval=n_eval,
            synthetic=is_syn,
            seed=args.seed,
            batch_size=args.batch_size,
            c_data=c_data,
        )
        corrupt_own_frac = state.metadata.get("corrupt_own_known_frac")

        evaluator = U1SuffixEvaluator(
            llama_model,
            llama_tok,
            layer_idx=layer,
            prompts=state.prompts,
            positions=state.positions,
            grades=state.grades,
            gold_tids=state.gold_tids,
            corrupt_tids=state.corrupt_tids,
            pool_cands_per_item=state.pool_cands_per_item,
            batch_size=args.batch_size,
            grad_batch_size=grad_bs,
            layer_perturb=state.layer_perturb,
            swap_vectors=state.swap_vectors,
        )
        delta_m_full = (state.clean_m_post - state.pert_m_post).to(device=in_dev, dtype=torch.float32)
        delta_resid_full = (state.clean_x_resid - state.pert_x_resid).to(device=in_dev, dtype=torch.float32)
        assert state.clean_mlp_acts is not None and state.pert_mlp_acts is not None
        delta_a = (state.clean_mlp_acts - state.pert_mlp_acts).to(device=in_dev, dtype=torch.float32)

        parity_ok, parity_stats = _verify_suffix_parity(
            evaluator, delta_m_full, llama_model, tag=f"{model_name}_L{layer}_{regime}"
        )
        q_resid_mat, q_resid_orth_err = _make_q_resid(
            layer, d_model, args.seed, tag="u1_llama_q_resid", device=in_dev
        )

        # Shared AtP + top-16 Jacobian signals
        atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=grad_bs)
        sig_c8 = SelectorSignals(
            grad_atp=atp_sigs["grad_margin"],
            jac_topm=atp_sigs["jac_topm"],
        )

        # --- Stage-0A Llama C8 (`L16 resid_post 8x` + `resid_pca_svd`) ---
        if run_stage0a_c8:
            for bname in LLAMA_C8_RESID_BASES:
                slug = _unit_slug("stage0a", model_name, layer, "resid_post", regime, bname)
                if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                    continue

                cleanup_obj: Any = None
                if bname == "sae_8x":
                    loaded = (
                        build_synthetic_dictionary(
                            d_model,
                            max(256, d_model * 4),
                            kind="sae",
                            family="llama_scope",
                            site="resid_post",
                            layer=layer,
                            seed=args.seed + 21,
                            device=in_dev,
                        )
                        if is_syn
                        else load_llama_scope_sae(layer=layer, site="resid_post", width_spec="8x", device=in_dev)
                    )
                    w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                        loaded,
                        x_clean=state.clean_x_resid,
                        x_pert=state.pert_x_resid,
                        q_resid_mat=q_resid_mat,
                        is_synthetic=is_syn,
                    )
                    bctx = U1BasisContext(
                        name="sae_8x",
                        W_unit=w_u,
                        delta_c=dc,
                        delta_c_qresid=dc_qr,
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer, d_act=loaded.d_sae, seed=args.seed, tag="u1_llama_c8_sae8x", device=in_dev
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta: dict[str, Any] = {"sae_diagnostics": s_diag, "regime_diagnostics": state.metadata}
                    cleanup_obj = loaded
                else:
                    w_pca, pca_err = _fit_resid_pca_svd_basis(
                        state.clean_x_resid, state.pert_x_resid, linalg_dev=linalg_dev, out_dev=in_dev
                    )
                    bctx = U1BasisContext(
                        name="resid_pca_svd",
                        W_unit=w_pca,
                        delta_c=(delta_resid_full @ w_pca).cpu(),
                        delta_c_qresid=((delta_resid_full @ q_resid_mat) @ w_pca).cpu(),
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer, d_act=d_model, seed=args.seed, tag="u1_llama_c8_pca", device=in_dev
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta = {"pca_orth_err": pca_err, "regime_diagnostics": state.metadata}
                    cleanup_obj = w_pca

                try:
                    payload, rows = _evaluate_and_checkpoint_basis_unit(
                        ckpt_dir=ckpt_dir,
                        stage="stage0a",
                        model_name=model_name,
                        model_family="llama",
                        layer=layer,
                        layer_perturb=state.layer_perturb,
                        site="resid_post",
                        regime=regime,
                        basis=bctx,
                        signals=sig_c8,
                        evaluator=evaluator,
                        selectors=STAGE0A_LLAMA_C8_SELECTORS,
                        k_grid=k_grid,
                        seed=args.seed,
                        has_post_ffn_norm=False,
                        is_synthetic=is_syn,
                        q_resid_orth_err=q_resid_orth_err,
                        suffix_cache_parity_ok=parity_ok,
                        suffix_parity_stats=parity_stats,
                        corrupt_own_known_frac=corrupt_own_frac,
                        extra_unit_meta=extra_meta,
                    )
                    registry.append((slug, payload, rows))
                    resume_counters["n_computed_units"] += 1
                finally:
                    del bctx, cleanup_obj
                    _clear_cuda_cache()

        # --- Stage-0B Llama (`L16 mlp_out`, 8x & 32x + SwiGLU + W_down SVD, ALL 8 Selectors) ---
        if run_stage0b:
            missing_0b = [
                b
                for b in STAGE0B_MLP_BASES
                if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug("stage0b", model_name, layer, "mlp_out", regime, b)))
            ]
            if not missing_0b:
                for bname in STAGE0B_MLP_BASES:
                    slug = _unit_slug("stage0b", model_name, layer, "mlp_out", regime, bname)
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
            else:
                print(f"[Stage-0B Llama L{layer}] Computing RelP (no-AH & AH) + IG-10 gradients...", flush=True)
                grad_relp_no_ah = evaluator.compute_relp_1bwd(
                    attn_mode="none", objective="margin", grad_batch_size=grad_bs
                )
                grad_relp_ah = evaluator.compute_relp_1bwd(
                    attn_mode="freeze_qk", objective="margin", grad_batch_size=grad_bs
                )
                grad_ig10 = evaluator.compute_ig10(
                    delta_m_full.cpu(),
                    n_steps=10,
                    quadrature="gauss_legendre",
                    objective="margin",
                    grad_batch_size=grad_bs,
                )
                sig_0b = SelectorSignals(
                    grad_atp=atp_sigs["grad_margin"],
                    grad_relp_no_ah=grad_relp_no_ah,
                    grad_relp_ah=grad_relp_ah,
                    grad_ig10=grad_ig10,
                    jac_topm=atp_sigs["jac_topm"],
                    prompt_split_base="atp_signed",
                )
                t1_eval_grads = {
                    "grad_lp0": atp_sigs["grad_lp0"],
                    "grad_z_tilde": atp_sigs["grad_z_tilde"],
                    "grad_margin": atp_sigs["grad_margin"],
                }
                u_svd_unit = _fit_w_down_svd_basis(w_down, linalg_dev=linalg_dev, out_dev=in_dev)
                case_b_k_default = min(64, max(k_grid)) if is_syn else 64

                for bname in STAGE0B_MLP_BASES:
                    slug = _unit_slug("stage0b", model_name, layer, "mlp_out", regime, bname)
                    if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                        payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                        registry.append((slug, payload, rows))
                        resume_counters["n_skipped_units"] += 1
                        continue

                    cleanup_obj = None
                    case_b_kw: dict[str, Any] | None = None
                    if bname in ("sae_8x", "sae_32x"):
                        width_spec = "8x" if bname == "sae_8x" else "32x"
                        d_sae_syn = max(256, d_model * 4) if bname == "sae_8x" else max(512, d_model * 8)
                        loaded = (
                            build_synthetic_dictionary(
                                d_model,
                                d_sae_syn,
                                kind="sae",
                                family="llama_scope",
                                site="mlp_out",
                                layer=layer,
                                seed=args.seed + (31 if bname == "sae_8x" else 37),
                                device=in_dev,
                            )
                            if is_syn
                            else load_llama_scope_sae(layer=layer, site="mlp_out", width_spec=width_spec, device=in_dev)
                        )
                        w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                            loaded,
                            x_clean=state.clean_m_post,
                            x_pert=state.pert_m_post,
                            q_resid_mat=q_resid_mat,
                            is_synthetic=is_syn,
                        )
                        bctx = U1BasisContext(
                            name=bname,
                            W_unit=w_u,
                            delta_c=dc,
                            delta_c_qresid=dc_qr,
                            Q_2pi_transform=make_q2pi_transform(
                                layer_idx=layer, d_act=loaded.d_sae, seed=args.seed, tag=f"u1_0b_{bname}", device=in_dev
                            ),
                            Q_resid_mat=q_resid_mat,
                            chunk_size=8 if loaded.d_sae >= 65536 else 16,
                            compute_device=in_dev,
                        )
                        extra_meta = {
                            "sae_diagnostics": s_diag,
                            "sae_width": width_spec,
                            "regime_diagnostics": state.metadata,
                        }
                        case_b_kw = {
                            "g_relp_pert": grad_relp_ah,
                            "grad_atp": atp_sigs["grad_margin"],
                            "k": min(case_b_k_default, loaded.d_sae),
                            "attn_mode": "freeze_qk",
                            "objective": "margin",
                            "grad_batch_size": grad_bs,
                        }
                        cleanup_obj = loaded
                    elif bname == "swiglu_mlp":
                        dc_mlp = (delta_a * w_down_norms.unsqueeze(0)).cpu()
                        dc_mlp_qr = solve_min_norm_dict_coords(
                            w_mlp_unit, delta_m_full @ q_resid_mat, is_orthonormal=False
                        ).cpu()
                        bctx = U1BasisContext(
                            name="swiglu_mlp",
                            W_unit=w_mlp_unit,
                            delta_c=dc_mlp,
                            delta_c_qresid=dc_mlp_qr,
                            Q_2pi_transform=make_q2pi_transform(
                                layer_idx=layer, d_act=d_mlp, seed=args.seed, tag="u1_0b_swiglu", device=in_dev
                            ),
                            Q_resid_mat=q_resid_mat,
                            chunk_size=16,
                            compute_device=in_dev,
                        )
                        extra_meta = {"regime_diagnostics": state.metadata}
                    else:  # w_down_svd
                        dc_svd = (delta_m_full @ u_svd_unit).cpu()
                        dc_svd_qr = ((delta_m_full @ q_resid_mat) @ u_svd_unit).cpu()
                        bctx = U1BasisContext(
                            name="w_down_svd",
                            W_unit=u_svd_unit,
                            delta_c=dc_svd,
                            delta_c_qresid=dc_svd_qr,
                            Q_2pi_transform=make_q2pi_transform(
                                layer_idx=layer, d_act=d_model, seed=args.seed, tag="u1_0b_svd", device=in_dev
                            ),
                            Q_resid_mat=q_resid_mat,
                            chunk_size=16,
                            compute_device=in_dev,
                        )
                        extra_meta = {"regime_diagnostics": state.metadata}

                    try:
                        payload, rows = _evaluate_and_checkpoint_basis_unit(
                            ckpt_dir=ckpt_dir,
                            stage="stage0b",
                            model_name=model_name,
                            model_family="llama",
                            layer=layer,
                            layer_perturb=state.layer_perturb,
                            site="mlp_out",
                            regime=regime,
                            basis=bctx,
                            signals=sig_0b,
                            evaluator=evaluator,
                            selectors=STAGE0B_SELECTORS,
                            k_grid=k_grid,
                            seed=args.seed,
                            has_post_ffn_norm=False,
                            is_synthetic=is_syn,
                            q_resid_orth_err=q_resid_orth_err,
                            suffix_cache_parity_ok=parity_ok,
                            suffix_parity_stats=parity_stats,
                            corrupt_own_known_frac=corrupt_own_frac,
                            extra_unit_meta=extra_meta,
                            theorem1_eval_grads=t1_eval_grads,
                            case_b_kwargs=case_b_kw,
                        )
                        registry.append((slug, payload, rows))
                        resume_counters["n_computed_units"] += 1
                    finally:
                        del bctx, cleanup_obj
                        _clear_cuda_cache()

        del evaluator, state, atp_sigs
        _clear_cuda_cache()
    finally:
        if not is_syn:
            _free_model_memory(llama_model)
        del llama_model
        _clear_cuda_cache()


# ===========================================================================
# 9. Top-Level Orchestrator & CLI
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="U1 Stage-0A & Stage-0B Runner (Attribution-Faithfulness Circularity & Two-Site Basis Law)"
    )
    p.add_argument(
        "--stage",
        default="both",
        choices=["stage0a", "stage0b", "both"],
        help="Which U1 stage(s) to run",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="results/attribution_leakage",
        help="Output directory for summary.json, per_item.jsonl, and checkpoints/",
    )
    p.add_argument("--n-eval", type=int, default=100, help="Number of factual evaluation items per cell")
    p.add_argument(
        "--n-fit-xfamily",
        type=int,
        default=3600,
        help="Total Procrustes calibration samples for plato_xfamily",
    )
    p.add_argument("--k-grid", type=str, default="16,64,256", help="Comma-separated sparse budgets k")
    p.add_argument("--batch-size", type=int, default=32, help="Forward batch size")
    p.add_argument(
        "--grad-batch-size",
        type=int,
        default=None,
        help="Gradient micro-batch size (default: 12 for Gemma-2, 16 for Llama)",
    )
    p.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float32"],
        help="Model dtype (default: bfloat16 on CUDA, float32 on CPU)",
    )
    p.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device (default: auto-detect cuda if available else cpu)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed per-unit checkpoints (checkpoints/cell_<slug>.done.json) and merge cleanly",
    )
    p.add_argument(
        "--include-llama-c8",
        dest="include_llama_c8",
        action="store_true",
        default=True,
        help="Include Llama-3.1-8B L16 resid_post 8x C8 Rademacher cure cell in Stage-0A (default: True)",
    )
    p.add_argument(
        "--no-include-llama-c8",
        dest="include_llama_c8",
        action="store_false",
        help="Disable Llama-3.1-8B L16 resid_post 8x C8 cell in Stage-0A",
    )
    p.add_argument(
        "--dryrun-synthetic",
        action="store_true",
        help="Run fast synthetic Stage-0A + Stage-0B end-to-end verification (<20s on CPU)",
    )
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    return p.parse_args(argv)


def _resolve_device_and_dtype(args: argparse.Namespace) -> tuple[torch.device, torch.dtype]:
    if args.device is not None:
        dev_str = str(args.device)
    else:
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev_str)

    if args.dtype is not None:
        dt_str = str(args.dtype)
    else:
        dt_str = "bfloat16" if device.type == "cuda" else "float32"
    dtype = torch.bfloat16 if dt_str == "bfloat16" else torch.float32
    return device, dtype


def run_u1(args: argparse.Namespace) -> dict[str, Any]:
    """Execute requested U1 stages, merge checkpoints atomically, and return top-level summary."""
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = _resolve_device_and_dtype(args)
    is_syn = bool(args.dryrun_synthetic)

    raw_k_grid = _parse_csv_int(args.k_grid)
    if is_syn:
        n_eval = min(int(args.n_eval), 12)
        n_fit_xfamily = min(int(args.n_fit_xfamily), 96)
        syn_d_model = max(64, 2 * (n_eval + 4) + 16)
        if args.k_grid.strip() == "16,64,256":
            k_grid = [4, 8, 16]
        else:
            k_grid = list(dict.fromkeys([max(1, min(k, syn_d_model)) for k in raw_k_grid]))
        n_fact_fit = 56
        c_data = build_facts_and_fit_pool(
            synthetic=True,
            n_test_pool=max(n_eval * 3, 24),
            n_fit=n_fact_fit,
            seed=args.seed,
        )
    else:
        n_eval = int(args.n_eval)
        n_fit_xfamily = int(args.n_fit_xfamily)
        syn_d_model = 64
        k_grid = raw_k_grid
        n_fact_fit = min(320, n_fit_xfamily)
        c_data = build_facts_and_fit_pool(
            synthetic=False,
            n_test_pool=max(300, n_eval * 3),
            n_fit=n_fact_fit,
            seed=args.seed,
        )

    run_s0a = args.stage in ("stage0a", "both")
    run_s0b = args.stage in ("stage0b", "both")
    run_s0a_c8 = bool(run_s0a and args.include_llama_c8)

    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    resume_counters = {"n_skipped_units": 0, "n_computed_units": 0}

    if run_s0a:
        _run_stage0a_gemma2(
            args=args,
            ckpt_dir=ckpt_dir,
            device=device,
            dtype=dtype,
            k_grid=k_grid,
            n_eval=n_eval,
            n_fit_xfamily=n_fit_xfamily,
            c_data=c_data,
            syn_d_model=syn_d_model,
            registry=registry,
            resume_counters=resume_counters,
        )

    if run_s0a_c8 or run_s0b:
        _run_llama_l16_stages(
            args=args,
            ckpt_dir=ckpt_dir,
            device=device,
            dtype=dtype,
            k_grid=k_grid,
            n_eval=n_eval,
            c_data=c_data,
            syn_d_model=syn_d_model,
            run_stage0a_c8=run_s0a_c8,
            run_stage0b=run_s0b,
            registry=registry,
            resume_counters=resume_counters,
        )

    # Merge all unit checkpoints deterministically into top-level summary.json & per_item.jsonl
    all_cells: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    cell_meta_by_slug: dict[str, Any] = {}
    t1_entries: list[dict[str, Any]] = []
    case_b_by_basis: dict[str, Any] = {}

    for slug, payload, rows in registry:
        all_cells.extend(payload["cells"])
        all_rows.extend(rows)
        um = dict(payload["unit_meta"])
        cell_meta_by_slug[slug] = um
        t1_entries.extend(payload.get("theorem1_star_entries", []))
        if "case_b_relp_per_pert" in um:
            case_b_by_basis[um["basis"]] = um["case_b_relp_per_pert"]

    # Aggregate Theorem 1* quantitative fit metrics across all Stage-0B entries
    t1_lp0_pn = _compute_r2_and_mae(
        [e["emp_cos_pure_noise"] for e in t1_entries],
        [e["pred_cos"] for e in t1_entries],
    )
    t1_lp0_q2 = _compute_r2_and_mae(
        [e["emp_cos_q2pi"] for e in t1_entries],
        [e["pred_cos"] for e in t1_entries],
    )
    t1_zt_entries = [e for e in t1_entries if "pred_cos_z_tilde" in e]
    t1_zt_pn = _compute_r2_and_mae(
        [e["emp_cos_pure_noise_z_tilde"] for e in t1_zt_entries],
        [e["pred_cos_z_tilde"] for e in t1_zt_entries],
    )
    t1_zt_q2 = _compute_r2_and_mae(
        [e["emp_cos_q2pi_z_tilde"] for e in t1_zt_entries],
        [e["pred_cos_z_tilde"] for e in t1_zt_entries],
    )

    theorem1_star_summary: dict[str, Any] = {
        "n_entries": len(t1_entries),
        "theorem1_star_r2": t1_lp0_pn["r2"],
        "pure_noise_lp0_fit": t1_lp0_pn,
        "q2pi_lp0_fit": t1_lp0_q2,
        "pure_noise_z_tilde_fit": t1_zt_pn,
        "q2pi_z_tilde_fit": t1_zt_q2,
        "entries": t1_entries,
    }

    summary: dict[str, Any] = _sanitize_for_json(
        {
            "schema_version": U1_SCHEMA_VERSION,
            "synthetic": is_syn,
            "config": {
                "stage": args.stage,
                "out_dir": str(out_dir),
                "n_eval": int(n_eval),
                "n_fit_xfamily": int(n_fit_xfamily),
                "k_grid": k_grid,
                "batch_size": int(args.batch_size),
                "grad_batch_size_override": args.grad_batch_size,
                "device": str(device),
                "dtype": str(dtype).replace("torch.", ""),
                "include_llama_c8": bool(args.include_llama_c8),
                "resume": bool(args.resume),
                "synthetic": is_syn,
                "seed": int(args.seed),
            },
            "resume_stats": dict(resume_counters),
            "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
            "cell_meta": {
                "units": cell_meta_by_slug,
                "case_b_relp_per_pert": case_b_by_basis,
            },
            "theorem1_star": theorem1_star_summary,
            "theorem1_star_r2": t1_lp0_pn["r2"],
            "case_b_relp_per_pert": case_b_by_basis,
            "cells": all_cells,
        }
    )

    summary_path = out_dir / "summary.json"
    per_item_path = out_dir / "per_item.jsonl"
    atomic_write_jsonl(per_item_path, all_rows)
    atomic_write_json(summary_path, summary)

    print(
        f"[U1 Complete] stage={args.stage} synthetic={is_syn} | "
        f"units={len(registry)} (computed={resume_counters['n_computed_units']}, "
        f"skipped={resume_counters['n_skipped_units']}) | "
        f"cells={len(all_cells)} rows={len(all_rows)} | "
        f"T1*_R2={theorem1_star_summary['theorem1_star_r2']} | "
        f"elapsed={summary['elapsed_seconds']:.2f}s -> {out_dir}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_u1(args)


if __name__ == "__main__":
    main()
