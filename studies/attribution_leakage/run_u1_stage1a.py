#!/usr/bin/env python3
"""Stage-1A Runner for U1 (`studies/attribution_leakage/`).

Executes the three locked Stage-1A experimental blocks:

  Part 1 — Llama-3.1-8B Transcoders & 2nd Active Layer (`NousResearch/Meta-Llama-3.1-8B`, `in_dist_cf`):
    - Layer `L16` (`mlp_out`): `transcoder_8x` (`fnlp/Llama3_1-8B-Base-LXTC-8x`) &
      `transcoder_32x` (`fnlp/Llama3_1-8B-Base-LXTC-32x`) across all 8 selectors +
      `pure_noise` + `Q_2pi` + exact output-space `Q_resid` + exact `Theorem 1*` fit.
    - Layer `L12` (`mlp_out`): `transcoder_8x`, `sae_8x` (`LXM-8x`), `swiglu_mlp`, `w_down_svd`
      across all 8 selectors + `Theorem 1*` fit (2nd active SwiGLU layer replication).

  Part 2 — Gemma-2-2B Transcoders & Two-Site Matrix (`unsloth/gemma-2-2b`, `in_dist_cf`):
    - Logs `full_mlp` ceiling at `L6`, `L10`, `L12`; selects `L6` & `L12` (auto-swapping `L10`
      if either has `full_mlp < 0.05`) and records exact selection metadata in `summary.json`.
    - Probes BOTH `ln2_norm` and `ln2_unit_rms` on 5 clean items for every Gemma-Scope 2B
      transcoder (`google/gemma-scope-2b-pt-transcoders`) against `clean_m_post`, selects the
      strictly lower-FVU input hook, and logs both FVUs cleanly.
    - At each active layer:
        * `mlp_out`: `transcoder_16k`, `sae_16k` (`google/gemma-scope-2b-pt-mlp`),
          `geglu_mlp_exact_prenorm`, `geglu_mlp_postnorm_lin`, `w_down_svd` across all 8
          selectors + `Theorem 1*` fit.
        * `resid_post`: `sae_16k` (`google/gemma-scope-2b-pt-res`), `resid_pca_svd` across
          `("blind", "unsup_jlens", "atp_signed", "relp_1bwd_ah", "ig_10", "prompt_split")`.

  Part 3 — Pure `fp32` `RelP` / `IG-10` Parity Anchor (`NousResearch/Meta-Llama-3.1-8B`,
           `L16 mlp_out`, `in_dist_cf`, `n_eval=50`, `torch.float32`, `grad_batch_size=4`):
    - Runs `sae_8x` + `swiglu_mlp` across `("blind", "atp_signed", "relp_1bwd_no_ah",
      "relp_1bwd_ah", "ig_10")` at `k in {16, 64, 256}` and writes separate clean
      `<out_dir>/fp32_anchor/summary.json` + `per_item.jsonl` so `audit_u1_parity.py`
      validates BOTH main Stage-1A AND `fp32_anchor` with 0 errors.

All units checkpoint atomically (`checkpoints/cell_<slug>.done.json` + `.per_item.jsonl`)
and support exact `--resume` skipping with zero duplicate computation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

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

from studies.attribution_leakage.attribution_selectors import SelectorSignals
from studies.attribution_leakage.basis_algebra import (
    LinearizedPostFFNBasis,
    U1BasisContext,
    rmsnorm_vjp_fp32,
    solve_min_norm_dict_coords,
)
from studies.attribution_leakage.benchmarks import (
    U1RegimeState,
    build_facts_and_fit_pool,
    prepare_u1_regime_state,
)
from studies.attribution_leakage.run_u1 import (
    DEFAULT_LLAMA_MODEL,
    STAGE0B_SELECTORS,
    SYNTHETIC_LLAMA_MODEL,
    _build_synthetic_model,
    _calibrate_synthetic_lm_head,
    _checkpoint_is_complete,
    _clear_cuda_cache,
    _compute_r2_and_mae,
    _encode_sae_and_offload,
    _evaluate_and_checkpoint_basis_unit,
    _fit_resid_pca_svd_basis,
    _fit_w_down_svd_basis,
    _load_checkpoint_unit,
    _make_q_resid,
    _opt_float,
    _parse_csv_int,
    _sanitize_for_json,
    _unit_slug,
    _verify_suffix_parity,
)
from studies.attribution_leakage.sae_transcoders import (
    GemmaScopeJumpReLUSAE,
    LoadedDictionary,
    _compute_recon_metrics,
    _discover_gemma_l0_dir,
    build_synthetic_dictionary,
    load_gemma_scope_2b_transcoder,
    load_llama_scope_sae,
    load_llama_scope_transcoder,
)
from studies.attribution_leakage.schema import U1_SCHEMA_VERSION
from studies.attribution_leakage.suffix_engine import U1SuffixEvaluator

configure_blas_threads(8)


# ===========================================================================
# 1. Stage-1A Constants & Verified HF Specs
# ===========================================================================

DEFAULT_GEMMA2B_MODEL = "unsloth/gemma-2-2b"
SYNTHETIC_GEMMA2B_MODEL = "synthetic_gemma2_2b"

LLAMA_PRIMARY_LAYER = 16
LLAMA_SECOND_LAYER = 12
SYNTHETIC_LLAMA_PRIMARY_LAYER = 4
SYNTHETIC_LLAMA_SECOND_LAYER = 2

GEMMA2B_PRIMARY_LAYERS: tuple[int, int] = (6, 12)
GEMMA2B_BACKUP_LAYER = 10
GEMMA2B_PROBE_LAYERS: tuple[int, int, int] = (6, 10, 12)

SYNTHETIC_GEMMA2B_PRIMARY_LAYERS: tuple[int, int] = (2, 4)
SYNTHETIC_GEMMA2B_BACKUP_LAYER = 3
SYNTHETIC_GEMMA2B_PROBE_LAYERS: tuple[int, int, int] = (2, 3, 4)

GEMMA2B_FULL_MLP_MIN_CEILING: float = 0.05

# Live-verified HuggingFace `average_l0_*` directories for `google/gemma-scope-2b-pt-{mlp,res,transcoders}`
GEMMA_SCOPE_2B_SAE_CANONICAL_L0: dict[tuple[str, int], str] = {
    ("mlp_out", 6): "average_l0_55",
    ("mlp_out", 10): "average_l0_110",
    ("mlp_out", 12): "average_l0_108",
    ("resid_post", 6): "average_l0_70",
    ("resid_post", 10): "average_l0_77",
    ("resid_post", 12): "average_l0_82",
}
GEMMA_SCOPE_2B_TC_CANONICAL_L0_STAGE1A: dict[int, str] = {
    6: "average_l0_95",
    10: "average_l0_88",
    12: "average_l0_111",
}

ALL_8_SELECTORS: tuple[str, ...] = STAGE0B_SELECTORS
GEMMA2B_RESID_SELECTORS: tuple[str, ...] = (
    "blind",
    "unsup_jlens",
    "atp_signed",
    "relp_1bwd_ah",
    "ig_10",
    "prompt_split",
)
FP32_ANCHOR_SELECTORS: tuple[str, ...] = (
    "blind",
    "atp_signed",
    "relp_1bwd_no_ah",
    "relp_1bwd_ah",
    "ig_10",
)

LLAMA_L16_BASES: tuple[str, ...] = ("transcoder_8x", "transcoder_32x")
LLAMA_L12_BASES: tuple[str, ...] = ("transcoder_8x", "sae_8x", "swiglu_mlp", "w_down_svd")
GEMMA2B_MLP_BASES: tuple[str, ...] = (
    "transcoder_16k",
    "sae_16k",
    "geglu_mlp_exact_prenorm",
    "geglu_mlp_postnorm_lin",
    "w_down_svd",
)
GEMMA2B_RESID_BASES: tuple[str, ...] = ("sae_16k", "resid_pca_svd")
FP32_ANCHOR_BASES: tuple[str, ...] = ("sae_8x", "swiglu_mlp")


# ===========================================================================
# 2. Gemma-Scope 2B SAE Loader & Transcoder Encoding / Input-Hook Verification
# ===========================================================================


def load_gemma_scope_2b_sae(
    layer: int,
    site: str = "mlp_out",
    device: torch.device | str = "cpu",
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> LoadedDictionary:
    """Load an official Gemma-Scope 2B 16k SAE (`google/gemma-scope-2b-pt-{mlp,res}`)."""
    if site == "mlp_out":
        repo_id = "google/gemma-scope-2b-pt-mlp"
    elif site == "resid_post":
        repo_id = "google/gemma-scope-2b-pt-res"
    else:
        raise ValueError(f"Unsupported Gemma-Scope 2B SAE site {site!r}; expected 'mlp_out' or 'resid_post'")

    layer_i = int(layer)
    width_dir = "width_16k"
    if target_l0 is None and (site, layer_i) in GEMMA_SCOPE_2B_SAE_CANONICAL_L0:
        l0_dir = GEMMA_SCOPE_2B_SAE_CANONICAL_L0[(site, layer_i)]
    else:
        if not allow_hf_discovery:
            raise ValueError(
                f"No canonical Gemma-Scope 2B SAE L0 registered for ({site}, layer={layer_i}) "
                "and allow_hf_discovery=False"
            )
        l0_dir = _discover_gemma_l0_dir(repo_id, f"layer_{layer_i}/{width_dir}", target_l0=target_l0 or 100)

    folder = f"layer_{layer_i}/{width_dir}/{l0_dir}"
    filename = f"{folder}/params.npz"
    spec = {
        "family": "gemma_scope_2b",
        "repo_id": repo_id,
        "folder": folder,
        "filename": filename,
        "width_dir": width_dir,
        "l0_dir": l0_dir,
        "width_label": "16k",
        "site": site,
    }
    sae = GemmaScopeJumpReLUSAE.from_pretrained_hf(
        repo_id=repo_id,
        filename=filename,
        device=device,
        metadata=spec,
    )
    return LoadedDictionary(
        name=f"gemma_scope_2b_L{layer_i}_{site}_16k",
        family="gemma_scope_2b",
        site=site,
        layer=layer_i,
        d_model=sae.d_model,
        d_sae=sae.d_sae,
        kind="sae",
        sae_obj=sae,
        metadata={**spec, **sae.metadata},
    )


@torch.no_grad()
def _encode_transcoder_and_offload(
    loaded_dict: LoadedDictionary,
    *,
    clean_ln2_norm: torch.Tensor,
    pert_ln2_norm: torch.Tensor,
    clean_ln2_unit_rms: torch.Tensor,
    pert_ln2_unit_rms: torch.Tensor,
    clean_y_target: torch.Tensor,
    pert_y_target: torch.Tensor,
    q_resid_mat: torch.Tensor,
    target_fvu_thresh: float = 0.50,
    hard_fail_fvu: float = 0.85,
    is_synthetic: bool = False,
    clean_m_raw_alt: torch.Tensor | None = None,
    probe_items: int = 5,
    strict_fvu_assert: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Encode pre-MLP transcoder inputs (`ln2_norm` vs `ln2_unit_rms`), verify FVU against
    `clean_y_target`, offload encoder immediately, and compute exact output-space `Q_resid` coords!

    Mathematical invariant for output-space `Q_resid` null:
      In column notation `W_tilde = Q_resid @ W_unit`, we need `W_tilde @ dc_qresid = delta_y`,
      i.e. `W_unit @ dc_qresid = Q_resid^T @ delta_y`. In PyTorch `[N, d]` row-vector convention,
      `(Q_resid^T @ delta_y_col)^T = delta_y_row @ Q_resid`, so:
          `delta_c_qresid = solve_min_norm_dict_coords(W_unit, (clean_y - pert_y) @ Q_resid_mat)`
      and decoding with `apply_qresid_out=True` yields `(delta_c_qresid @ W_unit^T) @ Q_resid_mat^T
      == clean_y - pert_y` to exact machine precision!
    """
    dev = q_resid_mat.device
    yc = clean_y_target.to(device=dev, dtype=torch.float32)
    yp = pert_y_target.to(device=dev, dtype=torch.float32)
    n_tot = int(yc.shape[0])
    n_probe = max(1, min(int(probe_items), n_tot))

    ln_norm_c = clean_ln2_norm.to(device=dev, dtype=torch.float32)
    ln_norm_p = pert_ln2_norm.to(device=dev, dtype=torch.float32)
    ln_unit_c = clean_ln2_unit_rms.to(device=dev, dtype=torch.float32)
    ln_unit_p = pert_ln2_unit_rms.to(device=dev, dtype=torch.float32)

    # 1. Fast 5-item input-hook probe comparing `ln2_norm` (with RMSNorm gain) vs `ln2_unit_rms`
    _, _, probe_norm_stats = loaded_dict.forward_with_metrics(
        ln_norm_c[:n_probe], target_y=yc[:n_probe]
    )
    _, _, probe_unit_stats = loaded_dict.forward_with_metrics(
        ln_unit_c[:n_probe], target_y=yc[:n_probe]
    )
    fvu_ln2_norm = float(probe_norm_stats["fvu"])
    fvu_ln2_unit_rms = float(probe_unit_stats["fvu"])

    # Prefer `ln2_norm` on exact ties (e.g. synthetic models with unit RMSNorm weights)
    if math.isfinite(fvu_ln2_unit_rms) and (
        (not math.isfinite(fvu_ln2_norm)) or (fvu_ln2_unit_rms + 1e-6 < fvu_ln2_norm)
    ):
        selected_input_hook = "ln2_unit_rms"
        x_in_clean, x_in_pert = ln_unit_c, ln_unit_p
    else:
        selected_input_hook = "ln2_norm"
        x_in_clean, x_in_pert = ln_norm_c, ln_norm_p

    # Diagnostic check: FVU if mistakenly fed `clean_y_target` (output instead of pre-MLP input)
    _, _, wrong_in_stats = loaded_dict.forward_with_metrics(yc[:n_probe], target_y=yc[:n_probe])
    fvu_wrong_output_as_input = float(wrong_in_stats["fvu"])

    # 2. Full-dataset clean & perturbed transcoder encoding
    y_clean_hat, c_clean, m_clean_stats = loaded_dict.forward_with_metrics(x_in_clean, target_y=yc)
    y_pert_hat, c_pert, m_pert_stats = loaded_dict.forward_with_metrics(x_in_pert, target_y=yp)

    clean_fvu_tc = float(m_clean_stats["fvu"])
    clean_cos_tc = float(m_clean_stats["mean_cos"])
    clean_l0_tc = float(m_clean_stats["mean_l0"])
    delta_y = yc - yp
    delta_y_hat = y_clean_hat - y_pert_hat
    delta_recon_cos = float(F.cosine_similarity(delta_y, delta_y_hat, dim=-1).mean().item())

    fvu_below_target = bool(math.isfinite(clean_fvu_tc) and clean_fvu_tc < float(target_fvu_thresh))
    fvu_warning = bool((not is_synthetic) and (not fvu_below_target))

    print(
        f"  [Transcoder Check] {loaded_dict.name} | hook={selected_input_hook} | "
        f"probe_fvu(ln2_norm={fvu_ln2_norm:.4f}, ln2_unit_rms={fvu_ln2_unit_rms:.4f}, "
        f"wrong_y_in={fvu_wrong_output_as_input:.4f}) | "
        f"full clean_fvu_transcoder={clean_fvu_tc:.4f} cos={clean_cos_tc:.4f} "
        f"L0={clean_l0_tc:.1f} delta_cos={delta_recon_cos:.4f}",
        flush=True,
    )

    if not is_synthetic:
        if strict_fvu_assert and not fvu_below_target:
            raise AssertionError(
                f"Transcoder {loaded_dict.name} failed strict FVU threshold: "
                f"clean_fvu_transcoder={clean_fvu_tc:.4f} >= {target_fvu_thresh:.2f} "
                f"(hook={selected_input_hook}, fvu_ln2_norm={fvu_ln2_norm:.4f}, "
                f"fvu_ln2_unit_rms={fvu_ln2_unit_rms:.4f})"
            )
        if (
            (not math.isfinite(clean_fvu_tc))
            or (clean_fvu_tc >= float(hard_fail_fvu) and clean_cos_tc <= 0.65)
            or clean_fvu_tc >= 1.25
            or clean_cos_tc <= 0.40
            or clean_l0_tc <= 1.0
        ):
            raise AssertionError(
                f"Transcoder {loaded_dict.name} encoder input-hook mismatch / broken reconstruction! "
                f"selected_hook={selected_input_hook}, clean_fvu_transcoder={clean_fvu_tc:.4f}, "
                f"cos={clean_cos_tc:.4f}, L0={clean_l0_tc:.2f}, "
                f"fvu_ln2_norm={fvu_ln2_norm:.4f}, fvu_ln2_unit_rms={fvu_ln2_unit_rms:.4f}"
            )
        if fvu_warning:
            print(
                f"  [WARNING] Transcoder {loaded_dict.name}: clean_fvu_transcoder={clean_fvu_tc:.4f} "
                f">= target {target_fvu_thresh:.2f} (still < hard_fail {hard_fail_fvu:.2f} with "
                f"cos={clean_cos_tc:.4f}, L0={clean_l0_tc:.1f}); continuing and logging warning.",
                flush=True,
            )

    diag: dict[str, Any] = {
        "transcoder_name": loaded_dict.name,
        "d_sae": int(loaded_dict.d_sae),
        "selected_input_hook": selected_input_hook,
        "fvu_ln2_norm": fvu_ln2_norm,
        "fvu_ln2_unit_rms": fvu_ln2_unit_rms,
        "min_probe_fvu": min(fvu_ln2_norm, fvu_ln2_unit_rms),
        "fvu_wrong_output_as_input": fvu_wrong_output_as_input,
        "clean_fvu_transcoder": clean_fvu_tc,
        "target_fvu_thresh": float(target_fvu_thresh),
        "fvu_below_target": fvu_below_target,
        "fvu_warning": fvu_warning,
        "clean": m_clean_stats,
        "perturbed": m_pert_stats,
        "delta_recon_cos": delta_recon_cos,
    }
    if clean_m_raw_alt is not None:
        m_raw_dev = clean_m_raw_alt.to(device=dev, dtype=torch.float32)
        alt_stats = _compute_recon_metrics(m_raw_dev, y_clean_hat, c_clean)
        diag["tc_target_fvu_m_post"] = clean_fvu_tc
        diag["tc_target_fvu_m_raw"] = float(alt_stats["fvu"])

    delta_c = (c_clean - c_pert).detach().cpu()

    # 3. Immediately free encoder weights BEFORE fp64 min-norm Q_resid solve!
    loaded_dict.offload_encoder(delete=True)
    w_unit = loaded_dict.W_unit.detach()  # [d_model, d_sae] fp32 on device

    # 4. Exact output-space Q_resid null coordinates:
    #    W_unit @ dc_qresid^T = Q_resid^T @ delta_y^T  <=>  dc_qresid @ W_unit^T = delta_y @ Q_resid
    delta_c_qresid = solve_min_norm_dict_coords(
        w_unit,
        delta_y @ q_resid_mat,
        is_orthonormal=False,
    ).cpu()

    # Verify exact Q_resid output reconstruction parity on a small slice
    n_chk = min(8, n_tot)
    y_qr_recon = (
        delta_c_qresid[:n_chk].to(device=dev, dtype=torch.float32) @ w_unit.transpose(0, 1)
    ) @ q_resid_mat.transpose(0, 1)
    qr_rel_err = float(
        (
            torch.linalg.norm(y_qr_recon - delta_y[:n_chk], dim=-1)
            / torch.linalg.norm(delta_y[:n_chk], dim=-1).clamp_min(1e-12)
        )
        .max()
        .item()
    )
    diag["qresid_min_norm_recon_max_rel_err"] = qr_rel_err
    if not math.isfinite(qr_rel_err) or qr_rel_err >= 1e-2:
        raise AssertionError(
            f"Transcoder {loaded_dict.name} output-space Q_resid min-norm solve failed: "
            f"max_rel_err={qr_rel_err:.3e}"
        )

    return w_unit, delta_c, delta_c_qresid, diag


# ===========================================================================
# 3. Full-MLP Ceiling Probe & Pre-Norm VJP Signal Pullback
# ===========================================================================


@torch.no_grad()
def _measure_full_mlp_ceiling(
    evaluator: U1SuffixEvaluator,
    delta_m_post_full: torch.Tensor,
) -> dict[str, Any]:
    """Measure exact paired full-MLP restoration ceiling (`dlp0`, `odd_lp0`, `odd_ztg`, `dacc`)."""
    ev = evaluator.eval_delta_paired(delta_m_post_full.detach().cpu(), eval_minus=True)
    s = ev["summary"]
    return _sanitize_for_json(
        {
            "n_items": int(s["n_items"]),
            "full_mlp_dlp0": _opt_float(s.get("dlp0")),
            "full_mlp_dlp0_se": _opt_float(s.get("dlp0_se")),
            "full_mlp_odd_lp0": _opt_float(s.get("odd_lp0")),
            "full_mlp_odd_z_tilde_gold": _opt_float(s.get("odd_z_tilde_gold")),
            "full_mlp_dacc_plus": _opt_float(s.get("dacc_plus")),
            "full_mlp_acc_plus": _opt_float(s.get("acc_plus")),
            "full_mlp_acc_pert": _opt_float(s.get("acc_pert")),
        }
    )


def _select_gemma2b_active_layers(
    ceilings_by_layer: Mapping[int, Mapping[str, Any]],
    *,
    primary_layers: tuple[int, int],
    backup_layer: int,
    min_ceiling: float = GEMMA2B_FULL_MLP_MIN_CEILING,
) -> dict[str, Any]:
    """Select 2 active Gemma-2-2B layers: default `(L6, L12)`, auto-swapping `L10` if either `< 0.05`."""
    l_a, l_b = int(primary_layers[0]), int(primary_layers[1])
    l_bak = int(backup_layer)

    def _score(l_idx: int) -> float:
        v = ceilings_by_layer[l_idx].get("full_mlp_dlp0")
        return float(v) if (v is not None and math.isfinite(float(v))) else float("-inf")

    sa, sb, sbak = _score(l_a), _score(l_b), _score(l_bak)
    a_low = sa < float(min_ceiling)
    b_low = sb < float(min_ceiling)

    swapped = False
    swap_reason = "primary_layers_above_threshold"
    if (not a_low) and (not b_low):
        selected = [l_a, l_b]
    elif a_low and (not b_low):
        if sbak > sa:
            selected = sorted([l_bak, l_b])
            swapped = True
            swap_reason = f"L{l_a}_below_{min_ceiling}_swapped_L{l_bak}"
        else:
            selected = [l_a, l_b]
            swap_reason = f"L{l_a}_below_{min_ceiling}_kept_over_lower_L{l_bak}"
    elif b_low and (not a_low):
        if sbak > sb:
            selected = sorted([l_a, l_bak])
            swapped = True
            swap_reason = f"L{l_b}_below_{min_ceiling}_swapped_L{l_bak}"
        else:
            selected = [l_a, l_b]
            swap_reason = f"L{l_b}_below_{min_ceiling}_kept_over_lower_L{l_bak}"
    else:
        # Both primary layers below threshold: pick top-2 among all 3 candidates by full_mlp_dlp0
        ranked = sorted([l_a, l_bak, l_b], key=lambda l: (-_score(l), l))
        selected = sorted(ranked[:2])
        swapped = selected != sorted([l_a, l_b])
        swap_reason = f"both_primary_below_{min_ceiling}_picked_top2_by_full_mlp"

    return _sanitize_for_json(
        {
            "primary_layers": [l_a, l_b],
            "backup_layer": l_bak,
            "min_ceiling_threshold": float(min_ceiling),
            "swapped": bool(swapped),
            "swap_reason": swap_reason,
            "selected_layers": [int(x) for x in selected],
            "probed_ceilings": {f"L{int(k)}": dict(v) for k, v in sorted(ceilings_by_layer.items())},
        }
    )


@torch.no_grad()
def _pullback_signals_prenorm(
    signals_post: SelectorSignals,
    m_pert_raw: torch.Tensor,
    gamma_post: torch.Tensor,
    eps_post: float,
) -> SelectorSignals:
    """Pull back ALL post-FFN-norm attribution gradients + Jacobian to pre-norm `m_raw` space."""
    dev = m_pert_raw.device

    def _vjp_opt(g: torch.Tensor | None) -> torch.Tensor | None:
        if g is None:
            return None
        return rmsnorm_vjp_fp32(m_pert_raw, gamma_post, eps_post, g.to(device=dev, dtype=torch.float32)).cpu()

    j_raw: torch.Tensor | None = None
    if signals_post.jac_topm is not None:
        j_in = signals_post.jac_topm.to(device=dev, dtype=torch.float32)
        j_raw = rmsnorm_vjp_fp32(m_pert_raw.unsqueeze(1).expand_as(j_in), gamma_post, eps_post, j_in).cpu()

    return SelectorSignals(
        grad_atp=_vjp_opt(signals_post.grad_atp),
        grad_relp_no_ah=_vjp_opt(signals_post.grad_relp_no_ah),
        grad_relp_ah=_vjp_opt(signals_post.grad_relp_ah),
        grad_ig10=_vjp_opt(signals_post.grad_ig10),
        jac_topm=j_raw,
        fold_ids=signals_post.fold_ids,
        prompt_split_base=signals_post.prompt_split_base,
    )


# ===========================================================================
# 4. Part 1 — Llama-3.1-8B Transcoders (L16) & 2nd Active Layer (L12)
# ===========================================================================


def _run_part1_llama(
    *,
    args: argparse.Namespace,
    ckpt_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    k_grid: list[int],
    n_eval: int,
    c_data: Mapping[str, Any],
    syn_d_model: int,
    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: dict[str, int],
    layer_ceilings: dict[str, Any],
) -> None:
    is_syn = bool(args.dryrun_synthetic)
    model_name = SYNTHETIC_LLAMA_MODEL if is_syn else DEFAULT_LLAMA_MODEL
    l_primary = SYNTHETIC_LLAMA_PRIMARY_LAYER if is_syn else LLAMA_PRIMARY_LAYER
    l_second = SYNTHETIC_LLAMA_SECOND_LAYER if is_syn else LLAMA_SECOND_LAYER
    regime = "in_dist_cf"
    stage = "stage1a_llama"

    layer_plan: list[tuple[int, tuple[str, ...]]] = [
        (l_primary, LLAMA_L16_BASES),
        (l_second, LLAMA_L12_BASES),
    ]
    planned_units = [(layer, bname) for layer, bases in layer_plan for bname in bases]
    ceil_ckpt = ckpt_dir / "llama_layer_ceilings.json"

    missing = [
        (layer, bname)
        for layer, bname in planned_units
        if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)))
    ]
    if not missing:
        print(f"[Stage-1A Part 1 Llama] All {len(planned_units)} units already complete; skipping model load.", flush=True)
        if ceil_ckpt.is_file():
            layer_ceilings["llama"] = json.loads(ceil_ckpt.read_text(encoding="utf-8"))
        for layer, bname in planned_units:
            slug = _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)
            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
            registry.append((slug, payload, rows))
            resume_counters["n_skipped_units"] += 1
        return

    if is_syn:
        llama_model, llama_tok = _build_synthetic_model(
            "llama", d_model=syn_d_model, device=device, dtype=dtype, seed=args.seed + 101, tag="s1a_llama"
        )
        _calibrate_synthetic_lm_head(
            llama_model, llama_tok, c_data, seed=args.seed, n_calibrate=max(n_eval + 4, 12)
        )
    else:
        print(f"[Stage-1A Part 1 Llama] Loading {model_name} ({dtype})...", flush=True)
        llama_tok = load_hf_tokenizer_clean(model_name)
        llama_model = load_hf_causal_lm_clean(model_name, device=device, dtype=dtype)

    llama_ceilings: dict[str, Any] = (
        json.loads(ceil_ckpt.read_text(encoding="utf-8")) if (args.resume and ceil_ckpt.is_file()) else {}
    )

    try:
        adapter = _ensure_adapter(llama_model)
        in_dev = _get_input_device(adapter)
        linalg_dev = torch.device(resolve_linalg_device(in_dev))

        for layer, bases in layer_plan:
            layer_missing = [
                b
                for b in bases
                if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(stage, model_name, layer, "mlp_out", regime, b)))
            ]
            if not layer_missing:
                for bname in bases:
                    slug = _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                continue

            print(f"[Stage-1A Part 1 Llama] Preparing in_dist_cf at L{layer}...", flush=True)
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
            assert state.clean_ln2_norm is not None and state.pert_ln2_norm is not None
            assert state.clean_ln2_unit_rms is not None and state.pert_ln2_unit_rms is not None
            assert state.clean_mlp_acts is not None and state.pert_mlp_acts is not None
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
                grad_batch_size=args.grad_batch_size,
                layer_perturb=state.layer_perturb,
                swap_vectors=state.swap_vectors,
            )

            spec_bas = adapter.get_layer(layer)
            assert spec_bas.dense_mlp is not None
            w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
            w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
            w_mlp_unit = w_down / w_down_norms.unsqueeze(0)

            delta_m_full = (state.clean_m_raw - state.pert_m_raw).to(device=in_dev, dtype=torch.float32)
            delta_a = (state.clean_mlp_acts - state.pert_mlp_acts).to(device=in_dev, dtype=torch.float32)

            parity_ok, parity_stats = _verify_suffix_parity(
                evaluator, delta_m_full, llama_model, tag=f"{model_name}_L{layer}_{regime}"
            )
            q_resid_mat, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_s1a_llama_L{layer}_q_resid", device=in_dev
            )

            ceil_stats = _measure_full_mlp_ceiling(evaluator, delta_m_full)
            llama_ceilings[f"L{layer}"] = ceil_stats
            atomic_write_json(ceil_ckpt, llama_ceilings)
            print(
                f"  [Llama L{layer} full_mlp ceiling] dlp0={ceil_stats['full_mlp_dlp0']} "
                f"odd_ztg={ceil_stats['full_mlp_odd_z_tilde_gold']} dacc={ceil_stats['full_mlp_dacc_plus']}",
                flush=True,
            )

            print(f"  [Llama L{layer}] Computing AtP + top-16 Jacobian + RelP (no-AH & AH) + IG-10...", flush=True)
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=args.grad_batch_size)
            grad_relp_no_ah = evaluator.compute_relp_1bwd(
                attn_mode="none", objective="margin", grad_batch_size=args.grad_batch_size
            )
            grad_relp_ah = evaluator.compute_relp_1bwd(
                attn_mode="freeze_qk", objective="margin", grad_batch_size=args.grad_batch_size
            )
            grad_ig10 = evaluator.compute_ig10(
                delta_m_full.cpu(),
                n_steps=10,
                quadrature="gauss_legendre",
                objective="margin",
                grad_batch_size=args.grad_batch_size,
            )
            sig_all = SelectorSignals(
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
            u_svd_unit = (
                _fit_w_down_svd_basis(w_down, linalg_dev=linalg_dev, out_dev=in_dev)
                if "w_down_svd" in layer_missing
                else None
            )

            for bname in bases:
                slug = _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)
                if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                    continue

                cleanup_obj: Any = None
                if bname in ("transcoder_8x", "transcoder_32x"):
                    width_spec = "8x" if bname == "transcoder_8x" else "32x"
                    d_sae_syn = max(256, d_model * 4) if bname == "transcoder_8x" else max(512, d_model * 8)
                    loaded = (
                        build_synthetic_dictionary(
                            d_model,
                            d_sae_syn,
                            kind="transcoder",
                            family="llama_scope_transcoder",
                            site="mlp_out",
                            layer=layer,
                            seed=args.seed + (41 if bname == "transcoder_8x" else 43) + layer,
                            device=in_dev,
                        )
                        if is_syn
                        else load_llama_scope_transcoder(layer=layer, width_spec=width_spec, device=in_dev)
                    )
                    w_u, dc, dc_qr, tc_diag = _encode_transcoder_and_offload(
                        loaded,
                        clean_ln2_norm=state.clean_ln2_norm,
                        pert_ln2_norm=state.pert_ln2_norm,
                        clean_ln2_unit_rms=state.clean_ln2_unit_rms,
                        pert_ln2_unit_rms=state.pert_ln2_unit_rms,
                        clean_y_target=state.clean_m_raw,
                        pert_y_target=state.pert_m_raw,
                        q_resid_mat=q_resid_mat,
                        target_fvu_thresh=0.50,
                        hard_fail_fvu=0.85,
                        is_synthetic=is_syn,
                    )
                    bctx = U1BasisContext(
                        name=bname,
                        W_unit=w_u,
                        delta_c=dc,
                        delta_c_qresid=dc_qr,
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer,
                            d_act=loaded.d_sae,
                            seed=args.seed,
                            tag=f"u1_s1a_llama_L{layer}_{bname}",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=8 if loaded.d_sae >= 65536 else 16,
                        compute_device=in_dev,
                    )
                    extra_meta: dict[str, Any] = {
                        "transcoder_diagnostics": tc_diag,
                        "clean_fvu_transcoder": tc_diag["clean_fvu_transcoder"],
                        "selected_input_hook": tc_diag["selected_input_hook"],
                        "sae_width": width_spec,
                        "full_mlp_ceiling": ceil_stats,
                        "regime_diagnostics": state.metadata,
                    }
                    cleanup_obj = loaded
                elif bname == "sae_8x":
                    loaded = (
                        build_synthetic_dictionary(
                            d_model,
                            max(256, d_model * 4),
                            kind="sae",
                            family="llama_scope",
                            site="mlp_out",
                            layer=layer,
                            seed=args.seed + 51 + layer,
                            device=in_dev,
                        )
                        if is_syn
                        else load_llama_scope_sae(layer=layer, site="mlp_out", width_spec="8x", device=in_dev)
                    )
                    w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                        loaded,
                        x_clean=state.clean_m_raw,
                        x_pert=state.pert_m_raw,
                        q_resid_mat=q_resid_mat,
                        is_synthetic=is_syn,
                    )
                    bctx = U1BasisContext(
                        name="sae_8x",
                        W_unit=w_u,
                        delta_c=dc,
                        delta_c_qresid=dc_qr,
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer,
                            d_act=loaded.d_sae,
                            seed=args.seed,
                            tag=f"u1_s1a_llama_L{layer}_sae8x",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta = {
                        "sae_diagnostics": s_diag,
                        "sae_width": "8x",
                        "full_mlp_ceiling": ceil_stats,
                        "regime_diagnostics": state.metadata,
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
                            layer_idx=layer,
                            d_act=d_mlp,
                            seed=args.seed,
                            tag=f"u1_s1a_llama_L{layer}_swiglu",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta = {"full_mlp_ceiling": ceil_stats, "regime_diagnostics": state.metadata}
                elif bname == "w_down_svd":
                    assert u_svd_unit is not None
                    dc_svd = (delta_m_full @ u_svd_unit).cpu()
                    dc_svd_qr = ((delta_m_full @ q_resid_mat) @ u_svd_unit).cpu()
                    bctx = U1BasisContext(
                        name="w_down_svd",
                        W_unit=u_svd_unit,
                        delta_c=dc_svd,
                        delta_c_qresid=dc_svd_qr,
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer,
                            d_act=d_model,
                            seed=args.seed,
                            tag=f"u1_s1a_llama_L{layer}_svd",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta = {"full_mlp_ceiling": ceil_stats, "regime_diagnostics": state.metadata}
                else:
                    raise ValueError(f"Unsupported Llama Stage-1A basis: {bname!r}")

                try:
                    payload, rows = _evaluate_and_checkpoint_basis_unit(
                        ckpt_dir=ckpt_dir,
                        stage=stage,
                        model_name=model_name,
                        model_family="llama",
                        layer=layer,
                        layer_perturb=state.layer_perturb,
                        site="mlp_out",
                        regime=regime,
                        basis=bctx,
                        signals=sig_all,
                        evaluator=evaluator,
                        selectors=ALL_8_SELECTORS,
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
                    )
                    registry.append((slug, payload, rows))
                    resume_counters["n_computed_units"] += 1
                finally:
                    del bctx, cleanup_obj
                    _clear_cuda_cache()

            del evaluator, state, atp_sigs, grad_relp_no_ah, grad_relp_ah, grad_ig10, u_svd_unit
            _clear_cuda_cache()
    finally:
        layer_ceilings["llama"] = llama_ceilings
        if not is_syn:
            _free_model_memory(llama_model)
        del llama_model
        _clear_cuda_cache()


# ===========================================================================
# 5. Part 2 — Gemma-2-2B Transcoders & Two-Site Matrix (`unsloth/gemma-2-2b`)
# ===========================================================================


def _gemma2b_planned_units_for_layers(layers: Sequence[int]) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for layer in layers:
        for bname in GEMMA2B_MLP_BASES:
            out.append((int(layer), "mlp_out", bname))
        for bname in GEMMA2B_RESID_BASES:
            out.append((int(layer), "resid_post", bname))
    return out


def _run_part2_gemma2b(
    *,
    args: argparse.Namespace,
    ckpt_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    k_grid: list[int],
    n_eval: int,
    c_data: Mapping[str, Any],
    syn_d_model: int,
    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: dict[str, int],
    layer_ceilings: dict[str, Any],
) -> dict[str, Any]:
    is_syn = bool(args.dryrun_synthetic)
    model_name = SYNTHETIC_GEMMA2B_MODEL if is_syn else DEFAULT_GEMMA2B_MODEL
    primary_layers = SYNTHETIC_GEMMA2B_PRIMARY_LAYERS if is_syn else GEMMA2B_PRIMARY_LAYERS
    backup_layer = SYNTHETIC_GEMMA2B_BACKUP_LAYER if is_syn else GEMMA2B_BACKUP_LAYER
    probe_layers = SYNTHETIC_GEMMA2B_PROBE_LAYERS if is_syn else GEMMA2B_PROBE_LAYERS
    regime = "in_dist_cf"
    stage = "stage1a_gemma2b"
    sel_ckpt = ckpt_dir / "gemma2b_layer_selection.json"

    # Fast full-resume check if layer selection was already saved and every unit is complete
    saved_selection: dict[str, Any] | None = None
    if args.resume and sel_ckpt.is_file():
        saved_selection = json.loads(sel_ckpt.read_text(encoding="utf-8"))
        saved_layers = [int(x) for x in saved_selection["selected_layers"]]
        planned = _gemma2b_planned_units_for_layers(saved_layers)
        missing = [
            u
            for u in planned
            if not _checkpoint_is_complete(ckpt_dir, _unit_slug(stage, model_name, u[0], u[1], regime, u[2]))
        ]
        if not missing:
            print(
                f"[Stage-1A Part 2 Gemma-2-2B] All {len(planned)} units across layers {saved_layers} "
                "already complete; skipping model load.",
                flush=True,
            )
            layer_ceilings["gemma2b"] = saved_selection.get("probed_ceilings", {})
            for layer, site, bname in planned:
                slug = _unit_slug(stage, model_name, layer, site, regime, bname)
                payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                registry.append((slug, payload, rows))
                resume_counters["n_skipped_units"] += 1
            return saved_selection

    if is_syn:
        gemma_model, gemma_tok = _build_synthetic_model(
            "gemma2", d_model=syn_d_model, device=device, dtype=dtype, seed=args.seed + 202, tag="s1a_g2b"
        )
        _calibrate_synthetic_lm_head(
            gemma_model, gemma_tok, c_data, seed=args.seed, n_calibrate=max(n_eval + 4, 12)
        )
    else:
        print(f"[Stage-1A Part 2 Gemma-2-2B] Loading {model_name} ({dtype})...", flush=True)
        gemma_tok = load_hf_tokenizer_clean(model_name)
        gemma_model = load_hf_causal_lm_clean(model_name, device=device, dtype=dtype)

    layer_selection: dict[str, Any] = {}
    try:
        adapter = _ensure_adapter(gemma_model)
        in_dev = _get_input_device(adapter)
        linalg_dev = torch.device(resolve_linalg_device(in_dev))

        # 1. Probe full_mlp ceilings at (L6, L10, L12) (or reuse saved layer selection on --resume)
        cached_layer_objs: dict[int, tuple[U1RegimeState, U1SuffixEvaluator]] = {}
        if saved_selection is not None:
            layer_selection = saved_selection
            selected_layers = [int(x) for x in layer_selection["selected_layers"]]
            print(
                f"[Stage-1A Part 2 Gemma-2-2B] Resuming with saved layer selection: {selected_layers}",
                flush=True,
            )
        else:
            ceilings_by_layer: dict[int, dict[str, Any]] = {}
            print(
                f"[Stage-1A Part 2 Gemma-2-2B] Probing full_mlp ceilings at layers {list(probe_layers)}...",
                flush=True,
            )
            for l_probe in probe_layers:
                st_p = prepare_u1_regime_state(
                    gemma_model,
                    gemma_tok,
                    None,
                    None,
                    layer_idx=l_probe,
                    donor_layer_idx=None,
                    regime=regime,
                    n_eval=n_eval,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    c_data=c_data,
                )
                ev_p = U1SuffixEvaluator(
                    gemma_model,
                    gemma_tok,
                    layer_idx=l_probe,
                    prompts=st_p.prompts,
                    positions=st_p.positions,
                    grades=st_p.grades,
                    gold_tids=st_p.gold_tids,
                    corrupt_tids=st_p.corrupt_tids,
                    pool_cands_per_item=st_p.pool_cands_per_item,
                    batch_size=args.batch_size,
                    grad_batch_size=args.grad_batch_size,
                    layer_perturb=st_p.layer_perturb,
                    swap_vectors=st_p.swap_vectors,
                )
                dm_post = (st_p.clean_m_post - st_p.pert_m_post).to(device=in_dev, dtype=torch.float32)
                c_stat = _measure_full_mlp_ceiling(ev_p, dm_post)
                ceilings_by_layer[int(l_probe)] = c_stat
                cached_layer_objs[int(l_probe)] = (st_p, ev_p)
                print(
                    f"  [Gemma-2-2B probe L{l_probe}] full_mlp dlp0={c_stat['full_mlp_dlp0']} "
                    f"odd_ztg={c_stat['full_mlp_odd_z_tilde_gold']} dacc={c_stat['full_mlp_dacc_plus']}",
                    flush=True,
                )

            layer_selection = _select_gemma2b_active_layers(
                ceilings_by_layer,
                primary_layers=primary_layers,
                backup_layer=backup_layer,
                min_ceiling=GEMMA2B_FULL_MLP_MIN_CEILING,
            )
            atomic_write_json(sel_ckpt, layer_selection)
            selected_layers = [int(x) for x in layer_selection["selected_layers"]]
            print(
                f"[Stage-1A Part 2 Gemma-2-2B] Selected active layers={selected_layers} "
                f"(swapped={layer_selection['swapped']}, reason={layer_selection['swap_reason']})",
                flush=True,
            )
            # Free unselected probe layer immediately
            for l_drop in list(cached_layer_objs.keys()):
                if l_drop not in selected_layers:
                    del cached_layer_objs[l_drop]
            _clear_cuda_cache()

        layer_ceilings["gemma2b"] = layer_selection.get("probed_ceilings", {})

        # 2. Run full two-site matrix on each selected active layer
        for layer in selected_layers:
            layer_units = [
                ("mlp_out", b) for b in GEMMA2B_MLP_BASES
            ] + [
                ("resid_post", b) for b in GEMMA2B_RESID_BASES
            ]
            layer_missing = [
                (s, b)
                for s, b in layer_units
                if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(stage, model_name, layer, s, regime, b)))
            ]
            if not layer_missing:
                if layer in cached_layer_objs:
                    del cached_layer_objs[layer]
                for site, bname in layer_units:
                    slug = _unit_slug(stage, model_name, layer, site, regime, bname)
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                continue

            if layer in cached_layer_objs:
                state, evaluator = cached_layer_objs.pop(layer)
            else:
                print(f"[Stage-1A Part 2 Gemma-2-2B] Preparing in_dist_cf at L{layer}...", flush=True)
                state = prepare_u1_regime_state(
                    gemma_model,
                    gemma_tok,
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
                evaluator = U1SuffixEvaluator(
                    gemma_model,
                    gemma_tok,
                    layer_idx=layer,
                    prompts=state.prompts,
                    positions=state.positions,
                    grades=state.grades,
                    gold_tids=state.gold_tids,
                    corrupt_tids=state.corrupt_tids,
                    pool_cands_per_item=state.pool_cands_per_item,
                    batch_size=args.batch_size,
                    grad_batch_size=args.grad_batch_size,
                    layer_perturb=state.layer_perturb,
                    swap_vectors=state.swap_vectors,
                )

            assert state.clean_ln2_norm is not None and state.pert_ln2_norm is not None
            assert state.clean_ln2_unit_rms is not None and state.pert_ln2_unit_rms is not None
            assert state.clean_mlp_acts is not None and state.pert_mlp_acts is not None
            corrupt_own_frac = state.metadata.get("corrupt_own_known_frac")

            spec_bas = adapter.get_layer(layer)
            assert spec_bas.dense_mlp is not None
            has_post_ffn = bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None)
            if not has_post_ffn:
                raise RuntimeError(f"Expected Gemma-2-2B layer {layer} to have post_feedforward_layernorm")
            gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec_bas.post_ffn_norm)
            gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)

            w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
            w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
            w_mlp_unit = w_down / w_down_norms.unsqueeze(0)

            delta_m_post_full = (state.clean_m_post - state.pert_m_post).to(device=in_dev, dtype=torch.float32)
            delta_m_raw_full = (state.clean_m_raw - state.pert_m_raw).to(device=in_dev, dtype=torch.float32)
            delta_resid_full = (state.clean_x_resid - state.pert_x_resid).to(device=in_dev, dtype=torch.float32)
            delta_a = (state.clean_mlp_acts - state.pert_mlp_acts).to(device=in_dev, dtype=torch.float32)
            m_pert_raw = state.pert_m_raw.to(device=in_dev, dtype=torch.float32)
            m_pert_post = state.pert_m_post.to(device=in_dev, dtype=torch.float32)

            parity_ok, parity_stats = _verify_suffix_parity(
                evaluator, delta_m_post_full, gemma_model, tag=f"{model_name}_L{layer}_{regime}"
            )
            q_resid_mat, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_s1a_g2b_L{layer}_q_resid", device=in_dev
            )

            need_mlp = any(s == "mlp_out" for s, _ in layer_missing)
            need_res = any(s == "resid_post" for s, _ in layer_missing)

            print(
                f"  [Gemma-2-2B L{layer}] Computing AtP + top-16 Jacobian + RelP + site-matched IG-10...",
                flush=True,
            )
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=args.grad_batch_size)
            grad_relp_ah = evaluator.compute_relp_1bwd(
                attn_mode="freeze_qk", objective="margin", grad_batch_size=args.grad_batch_size
            )
            grad_relp_no_ah = (
                evaluator.compute_relp_1bwd(
                    attn_mode="none", objective="margin", grad_batch_size=args.grad_batch_size
                )
                if need_mlp
                else None
            )
            grad_ig10_mlp = (
                evaluator.compute_ig10(
                    delta_m_post_full.cpu(),
                    n_steps=10,
                    quadrature="gauss_legendre",
                    objective="margin",
                    grad_batch_size=args.grad_batch_size,
                )
                if need_mlp
                else None
            )
            grad_ig10_res = (
                evaluator.compute_ig10(
                    delta_resid_full.cpu(),
                    n_steps=10,
                    quadrature="gauss_legendre",
                    objective="margin",
                    grad_batch_size=args.grad_batch_size,
                )
                if need_res
                else None
            )

            sig_mlp_post = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"],
                grad_relp_no_ah=grad_relp_no_ah,
                grad_relp_ah=grad_relp_ah,
                grad_ig10=grad_ig10_mlp,
                jac_topm=atp_sigs["jac_topm"],
                prompt_split_base="atp_signed",
            )
            sig_mlp_prenorm = (
                _pullback_signals_prenorm(sig_mlp_post, m_pert_raw, gamma_post, eps_post)
                if any(s == "mlp_out" and b == "geglu_mlp_exact_prenorm" for s, b in layer_missing)
                else None
            )
            sig_res_post = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"],
                grad_relp_ah=grad_relp_ah,
                grad_ig10=grad_ig10_res,
                jac_topm=atp_sigs["jac_topm"],
                prompt_split_base="atp_signed",
            )
            t1_eval_grads = {
                "grad_lp0": atp_sigs["grad_lp0"],
                "grad_z_tilde": atp_sigs["grad_z_tilde"],
                "grad_margin": atp_sigs["grad_margin"],
            }
            u_svd_unit = (
                _fit_w_down_svd_basis(w_down, linalg_dev=linalg_dev, out_dev=in_dev)
                if any(s == "mlp_out" and b == "w_down_svd" for s, b in layer_missing)
                else None
            )
            layer_ceil = layer_selection.get("probed_ceilings", {}).get(f"L{layer}")

            def _run_or_load_g2b(
                site: str,
                bname: str,
                selectors: Sequence[str],
                build_fn: Any,
                use_t1: bool,
            ) -> None:
                slug = _unit_slug(stage, model_name, layer, site, regime, bname)
                if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                    payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                    registry.append((slug, payload, rows))
                    resume_counters["n_skipped_units"] += 1
                    return
                bctx, b_sigs, extra_meta, cleanup_obj = build_fn()
                try:
                    payload, rows = _evaluate_and_checkpoint_basis_unit(
                        ckpt_dir=ckpt_dir,
                        stage=stage,
                        model_name=model_name,
                        model_family="gemma2",
                        layer=layer,
                        layer_perturb=state.layer_perturb,
                        site=site,
                        regime=regime,
                        basis=bctx,
                        signals=b_sigs,
                        evaluator=evaluator,
                        selectors=selectors,
                        k_grid=k_grid,
                        seed=args.seed,
                        has_post_ffn_norm=True,
                        is_synthetic=is_syn,
                        q_resid_orth_err=q_resid_orth_err,
                        suffix_cache_parity_ok=parity_ok,
                        suffix_parity_stats=parity_stats,
                        corrupt_own_known_frac=corrupt_own_frac,
                        extra_unit_meta=extra_meta,
                        theorem1_eval_grads=t1_eval_grads if use_t1 else None,
                    )
                    registry.append((slug, payload, rows))
                    resume_counters["n_computed_units"] += 1
                finally:
                    del bctx, cleanup_obj
                    _clear_cuda_cache()

            # --- Site 1: mlp_out ---
            def _build_g2b_transcoder() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                if is_syn:
                    loaded = build_synthetic_dictionary(
                        d_model,
                        max(256, d_model * 4),
                        kind="transcoder",
                        family="gemma_scope_2b_transcoder",
                        site="mlp_out",
                        layer=layer,
                        seed=args.seed + 61 + layer,
                        device=in_dev,
                    )
                else:
                    l0_override = GEMMA_SCOPE_2B_TC_CANONICAL_L0_STAGE1A.get(layer)
                    w_spec = f"16k:{l0_override}" if l0_override else "16k"
                    loaded = load_gemma_scope_2b_transcoder(layer=layer, width_spec=w_spec, device=in_dev)
                w_u, dc, dc_qr, tc_diag = _encode_transcoder_and_offload(
                    loaded,
                    clean_ln2_norm=state.clean_ln2_norm,
                    pert_ln2_norm=state.pert_ln2_norm,
                    clean_ln2_unit_rms=state.clean_ln2_unit_rms,
                    pert_ln2_unit_rms=state.pert_ln2_unit_rms,
                    clean_y_target=state.clean_m_post,
                    pert_y_target=state.pert_m_post,
                    q_resid_mat=q_resid_mat,
                    target_fvu_thresh=0.55,
                    hard_fail_fvu=0.85,
                    is_synthetic=is_syn,
                    clean_m_raw_alt=state.clean_m_raw,
                )
                bctx = U1BasisContext(
                    name="transcoder_16k",
                    W_unit=w_u,
                    delta_c=dc,
                    delta_c_qresid=dc_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer,
                        d_act=loaded.d_sae,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_tc16k",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                extra = {
                    "transcoder_diagnostics": tc_diag,
                    "clean_fvu_transcoder": tc_diag["clean_fvu_transcoder"],
                    "fvu_ln2_norm": tc_diag["fvu_ln2_norm"],
                    "fvu_ln2_unit_rms": tc_diag["fvu_ln2_unit_rms"],
                    "selected_input_hook": tc_diag["selected_input_hook"],
                    "full_mlp_ceiling": layer_ceil,
                    "regime_diagnostics": state.metadata,
                }
                return bctx, sig_mlp_post, extra, loaded

            def _build_g2b_mlp_sae() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                loaded = (
                    build_synthetic_dictionary(
                        d_model,
                        max(256, d_model * 4),
                        kind="sae",
                        family="gemma_scope_2b",
                        site="mlp_out",
                        layer=layer,
                        seed=args.seed + 71 + layer,
                        device=in_dev,
                    )
                    if is_syn
                    else load_gemma_scope_2b_sae(layer=layer, site="mlp_out", device=in_dev)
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
                    name="sae_16k",
                    W_unit=w_u,
                    delta_c=dc,
                    delta_c_qresid=dc_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer,
                        d_act=loaded.d_sae,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_mlp_sae16k",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                extra = {
                    "sae_diagnostics": s_diag,
                    "clean_fvu_m_post": s_diag["clean_fvu_m_post"],
                    "clean_fvu_m_raw": s_diag["clean_fvu_m_raw"],
                    "full_mlp_ceiling": layer_ceil,
                    "regime_diagnostics": state.metadata,
                }
                return bctx, sig_mlp_post, extra, loaded

            def _build_g2b_geglu_prenorm() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                assert sig_mlp_prenorm is not None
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
                        layer_idx=layer,
                        d_act=d_mlp,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_prenorm",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    post_ffn_lift_fn=_lift,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_mlp_prenorm, {"full_mlp_ceiling": layer_ceil, "regime_diagnostics": state.metadata}, None

            def _build_g2b_geglu_postnorm_lin() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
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
                        layer_idx=layer,
                        d_act=d_mlp,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_postlin",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    lin_post_basis=lin_b,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return (
                    bctx,
                    sig_mlp_post,
                    {"linearization_cos": lin_cos, "full_mlp_ceiling": layer_ceil, "regime_diagnostics": state.metadata},
                    lin_b,
                )

            def _build_g2b_w_down_svd() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                assert u_svd_unit is not None
                dc_svd = (delta_m_post_full @ u_svd_unit).cpu()
                dc_svd_qr = ((delta_m_post_full @ q_resid_mat) @ u_svd_unit).cpu()
                bctx = U1BasisContext(
                    name="w_down_svd",
                    W_unit=u_svd_unit,
                    delta_c=dc_svd,
                    delta_c_qresid=dc_svd_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer,
                        d_act=d_model,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_svd",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_mlp_post, {"full_mlp_ceiling": layer_ceil, "regime_diagnostics": state.metadata}, None

            _run_or_load_g2b("mlp_out", "transcoder_16k", ALL_8_SELECTORS, _build_g2b_transcoder, use_t1=True)
            _run_or_load_g2b("mlp_out", "sae_16k", ALL_8_SELECTORS, _build_g2b_mlp_sae, use_t1=True)
            _run_or_load_g2b("mlp_out", "geglu_mlp_exact_prenorm", ALL_8_SELECTORS, _build_g2b_geglu_prenorm, use_t1=False)
            _run_or_load_g2b("mlp_out", "geglu_mlp_postnorm_lin", ALL_8_SELECTORS, _build_g2b_geglu_postnorm_lin, use_t1=False)
            _run_or_load_g2b("mlp_out", "w_down_svd", ALL_8_SELECTORS, _build_g2b_w_down_svd, use_t1=True)

            # --- Site 2: resid_post ---
            def _build_g2b_resid_sae() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
                loaded = (
                    build_synthetic_dictionary(
                        d_model,
                        max(256, d_model * 4),
                        kind="sae",
                        family="gemma_scope_2b",
                        site="resid_post",
                        layer=layer,
                        seed=args.seed + 81 + layer,
                        device=in_dev,
                    )
                    if is_syn
                    else load_gemma_scope_2b_sae(layer=layer, site="resid_post", device=in_dev)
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
                    name="sae_16k",
                    W_unit=w_u,
                    delta_c=dc,
                    delta_c_qresid=dc_qr,
                    Q_2pi_transform=make_q2pi_transform(
                        layer_idx=layer,
                        d_act=loaded.d_sae,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_res_sae16k",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_res_post, {"sae_diagnostics": s_diag, "regime_diagnostics": state.metadata}, loaded

            def _build_g2b_resid_pca() -> tuple[U1BasisContext, SelectorSignals, dict[str, Any], Any]:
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
                        layer_idx=layer,
                        d_act=d_model,
                        seed=args.seed,
                        tag=f"u1_s1a_g2b_L{layer}_res_pca",
                        device=in_dev,
                    ),
                    Q_resid_mat=q_resid_mat,
                    chunk_size=16,
                    compute_device=in_dev,
                )
                return bctx, sig_res_post, {"pca_orth_err": pca_err, "regime_diagnostics": state.metadata}, w_pca

            _run_or_load_g2b("resid_post", "sae_16k", GEMMA2B_RESID_SELECTORS, _build_g2b_resid_sae, use_t1=True)
            _run_or_load_g2b("resid_post", "resid_pca_svd", GEMMA2B_RESID_SELECTORS, _build_g2b_resid_pca, use_t1=True)

            del evaluator, state, atp_sigs, grad_relp_no_ah, grad_relp_ah, grad_ig10_mlp, grad_ig10_res, u_svd_unit
            _clear_cuda_cache()
    finally:
        if not is_syn:
            _free_model_memory(gemma_model)
        del gemma_model
        _clear_cuda_cache()

    return layer_selection


# ===========================================================================
# 6. Part 3 — Pure `fp32` `RelP` / `IG-10` Parity Anchor (`fp32_anchor/`)
# ===========================================================================


def _run_part3_fp32_anchor(
    *,
    args: argparse.Namespace,
    anchor_dir: Path,
    device: torch.device,
    k_grid: list[int],
    n_eval_main: int,
    c_data: Mapping[str, Any],
    syn_d_model: int,
) -> dict[str, Any]:
    """Run pure `torch.float32` Llama-3.1-8B L16 mlp_out parity anchor into `anchor_dir`."""
    t0 = time.perf_counter()
    ckpt_dir = anchor_dir / "checkpoints"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    is_syn = bool(args.dryrun_synthetic)
    model_name = SYNTHETIC_LLAMA_MODEL if is_syn else DEFAULT_LLAMA_MODEL
    layer = SYNTHETIC_LLAMA_PRIMARY_LAYER if is_syn else LLAMA_PRIMARY_LAYER
    regime = "in_dist_cf"
    stage = "stage1a_fp32"

    fp32_n_eval = min(int(n_eval_main), 50)
    fp32_grad_bs = max(1, min(int(args.grad_batch_size), 4))
    fp32_batch_size = max(1, min(int(args.batch_size), 8))

    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    resume_counters = {"n_skipped_units": 0, "n_computed_units": 0}

    missing = [
        b
        for b in FP32_ANCHOR_BASES
        if not (args.resume and _checkpoint_is_complete(ckpt_dir, _unit_slug(stage, model_name, layer, "mlp_out", regime, b)))
    ]

    if not missing:
        print(
            f"[Stage-1A Part 3 fp32_anchor] All {len(FP32_ANCHOR_BASES)} units already complete; skipping model load.",
            flush=True,
        )
        for bname in FP32_ANCHOR_BASES:
            slug = _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)
            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
            registry.append((slug, payload, rows))
            resume_counters["n_skipped_units"] += 1
    else:
        _clear_cuda_cache()
        if is_syn:
            llama_fp32, llama_tok = _build_synthetic_model(
                "llama", d_model=syn_d_model, device=device, dtype=torch.float32, seed=args.seed + 303, tag="s1a_fp32"
            )
            _calibrate_synthetic_lm_head(
                llama_fp32, llama_tok, c_data, seed=args.seed, n_calibrate=max(fp32_n_eval + 4, 12)
            )
        else:
            print(
                f"[Stage-1A Part 3 fp32_anchor] Loading {model_name} in PURE torch.float32 "
                f"(n_eval={fp32_n_eval}, batch_size={fp32_batch_size}, grad_batch_size={fp32_grad_bs})...",
                flush=True,
            )
            llama_tok = load_hf_tokenizer_clean(model_name)
            llama_fp32 = load_hf_causal_lm_clean(model_name, device=device, dtype=torch.float32)

        try:
            adapter = _ensure_adapter(llama_fp32)
            in_dev = _get_input_device(adapter)
            spec_bas = adapter.get_layer(layer)
            assert spec_bas.dense_mlp is not None

            # Verify weights are genuinely float32
            actual_dtype = next(llama_fp32.parameters()).dtype
            if actual_dtype != torch.float32:
                raise AssertionError(f"Part 3 fp32_anchor expected torch.float32, got {actual_dtype}")

            w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)
            d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
            w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)
            w_mlp_unit = w_down / w_down_norms.unsqueeze(0)

            state: U1RegimeState = prepare_u1_regime_state(
                llama_fp32,
                llama_tok,
                None,
                None,
                layer_idx=layer,
                donor_layer_idx=None,
                regime=regime,
                n_eval=fp32_n_eval,
                synthetic=is_syn,
                seed=args.seed,
                batch_size=fp32_batch_size,
                c_data=c_data,
            )
            assert state.clean_mlp_acts is not None and state.pert_mlp_acts is not None
            corrupt_own_frac = state.metadata.get("corrupt_own_known_frac")

            evaluator = U1SuffixEvaluator(
                llama_fp32,
                llama_tok,
                layer_idx=layer,
                prompts=state.prompts,
                positions=state.positions,
                grades=state.grades,
                gold_tids=state.gold_tids,
                corrupt_tids=state.corrupt_tids,
                pool_cands_per_item=state.pool_cands_per_item,
                batch_size=fp32_batch_size,
                grad_batch_size=fp32_grad_bs,
                layer_perturb=state.layer_perturb,
                swap_vectors=state.swap_vectors,
            )
            delta_m_full = (state.clean_m_raw - state.pert_m_raw).to(device=in_dev, dtype=torch.float32)
            delta_a = (state.clean_mlp_acts - state.pert_mlp_acts).to(device=in_dev, dtype=torch.float32)

            parity_ok, parity_stats = _verify_suffix_parity(
                evaluator, delta_m_full, llama_fp32, tag=f"{model_name}_fp32_L{layer}_{regime}"
            )
            q_resid_mat, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_s1a_fp32_L{layer}_q_resid", device=in_dev
            )

            print(
                f"  [fp32_anchor L{layer}] Computing pure-fp32 AtP (top_m=0) + RelP (no-AH & AH) + IG-10...",
                flush=True,
            )
            # top_m=0 skips unused 16x Jacobian backward passes, keeping fp32 peak VRAM lean!
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=0, grad_batch_size=fp32_grad_bs)
            grad_relp_no_ah = evaluator.compute_relp_1bwd(
                attn_mode="none", objective="margin", grad_batch_size=fp32_grad_bs
            )
            grad_relp_ah = evaluator.compute_relp_1bwd(
                attn_mode="freeze_qk", objective="margin", grad_batch_size=fp32_grad_bs
            )
            grad_ig10 = evaluator.compute_ig10(
                delta_m_full.cpu(),
                n_steps=10,
                quadrature="gauss_legendre",
                objective="margin",
                grad_batch_size=fp32_grad_bs,
            )
            sig_fp32 = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"],
                grad_relp_no_ah=grad_relp_no_ah,
                grad_relp_ah=grad_relp_ah,
                grad_ig10=grad_ig10,
                jac_topm=None,
            )
            t1_eval_grads = {
                "grad_lp0": atp_sigs["grad_lp0"],
                "grad_z_tilde": atp_sigs["grad_z_tilde"],
                "grad_margin": atp_sigs["grad_margin"],
            }

            for bname in FP32_ANCHOR_BASES:
                slug = _unit_slug(stage, model_name, layer, "mlp_out", regime, bname)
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
                            site="mlp_out",
                            layer=layer,
                            seed=args.seed + 91,
                            device=in_dev,
                        )
                        if is_syn
                        else load_llama_scope_sae(layer=layer, site="mlp_out", width_spec="8x", device=in_dev)
                    )
                    w_u, dc, dc_qr, s_diag = _encode_sae_and_offload(
                        loaded,
                        x_clean=state.clean_m_raw,
                        x_pert=state.pert_m_raw,
                        q_resid_mat=q_resid_mat,
                        is_synthetic=is_syn,
                    )
                    bctx = U1BasisContext(
                        name="sae_8x",
                        W_unit=w_u,
                        delta_c=dc,
                        delta_c_qresid=dc_qr,
                        Q_2pi_transform=make_q2pi_transform(
                            layer_idx=layer,
                            d_act=loaded.d_sae,
                            seed=args.seed,
                            tag="u1_s1a_fp32_sae8x",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta: dict[str, Any] = {
                        "model_dtype": "float32",
                        "sae_diagnostics": s_diag,
                        "sae_width": "8x",
                        "regime_diagnostics": state.metadata,
                    }
                    cleanup_obj = loaded
                else:  # swiglu_mlp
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
                            layer_idx=layer,
                            d_act=d_mlp,
                            seed=args.seed,
                            tag="u1_s1a_fp32_swiglu",
                            device=in_dev,
                        ),
                        Q_resid_mat=q_resid_mat,
                        chunk_size=16,
                        compute_device=in_dev,
                    )
                    extra_meta = {"model_dtype": "float32", "regime_diagnostics": state.metadata}

                try:
                    payload, rows = _evaluate_and_checkpoint_basis_unit(
                        ckpt_dir=ckpt_dir,
                        stage=stage,
                        model_name=model_name,
                        model_family="llama",
                        layer=layer,
                        layer_perturb=state.layer_perturb,
                        site="mlp_out",
                        regime=regime,
                        basis=bctx,
                        signals=sig_fp32,
                        evaluator=evaluator,
                        selectors=FP32_ANCHOR_SELECTORS,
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
                    )
                    registry.append((slug, payload, rows))
                    resume_counters["n_computed_units"] += 1
                finally:
                    del bctx, cleanup_obj
                    _clear_cuda_cache()

            del evaluator, state, atp_sigs, grad_relp_no_ah, grad_relp_ah, grad_ig10
            _clear_cuda_cache()
        finally:
            if not is_syn:
                _free_model_memory(llama_fp32)
            del llama_fp32
            _clear_cuda_cache()

    return _merge_and_write_summary(
        out_dir=anchor_dir,
        stage_label="stage1a_fp32_anchor",
        is_syn=is_syn,
        config={
            "parts": "fp32",
            "out_dir": str(anchor_dir),
            "n_eval": int(fp32_n_eval),
            "k_grid": k_grid,
            "batch_size": int(fp32_batch_size),
            "grad_batch_size": int(fp32_grad_bs),
            "device": str(device),
            "dtype": "float32",
            "resume": bool(args.resume),
            "synthetic": is_syn,
            "seed": int(args.seed),
        },
        registry=registry,
        resume_counters=resume_counters,
        t0=t0,
    )


# ===========================================================================
# 7. Summary Merger & Markdown Digest Builder
# ===========================================================================


def _aggregate_theorem1_summary(t1_entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    t1_lp0_pn = _compute_r2_and_mae(
        [float(e["emp_cos_pure_noise"]) for e in t1_entries],
        [float(e["pred_cos"]) for e in t1_entries],
    )
    t1_lp0_q2 = _compute_r2_and_mae(
        [float(e["emp_cos_q2pi"]) for e in t1_entries],
        [float(e["pred_cos"]) for e in t1_entries],
    )
    t1_zt_entries = [e for e in t1_entries if "pred_cos_z_tilde" in e]
    t1_zt_pn = _compute_r2_and_mae(
        [float(e["emp_cos_pure_noise_z_tilde"]) for e in t1_zt_entries],
        [float(e["pred_cos_z_tilde"]) for e in t1_zt_entries],
    )
    t1_zt_q2 = _compute_r2_and_mae(
        [float(e["emp_cos_q2pi_z_tilde"]) for e in t1_zt_entries],
        [float(e["pred_cos_z_tilde"]) for e in t1_zt_entries],
    )

    by_group: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for e in t1_entries:
        gkey = f"{e.get('model')}__L{e.get('layer')}__{e.get('site')}"
        groups.setdefault(gkey, []).append(e)
    for gkey, g_ents in sorted(groups.items()):
        by_group[gkey] = {
            "n_entries": len(g_ents),
            "pure_noise_lp0_fit": _compute_r2_and_mae(
                [float(x["emp_cos_pure_noise"]) for x in g_ents],
                [float(x["pred_cos"]) for x in g_ents],
            ),
            "q2pi_lp0_fit": _compute_r2_and_mae(
                [float(x["emp_cos_q2pi"]) for x in g_ents],
                [float(x["pred_cos"]) for x in g_ents],
            ),
        }

    return {
        "n_entries": len(t1_entries),
        "theorem1_star_r2": t1_lp0_pn["r2"],
        "pure_noise_lp0_fit": t1_lp0_pn,
        "q2pi_lp0_fit": t1_lp0_q2,
        "pure_noise_z_tilde_fit": t1_zt_pn,
        "q2pi_z_tilde_fit": t1_zt_q2,
        "by_model_layer_site": by_group,
        "entries": list(t1_entries),
    }


def _merge_and_write_summary(
    *,
    out_dir: Path,
    stage_label: str,
    is_syn: bool,
    config: Mapping[str, Any],
    registry: Sequence[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: Mapping[str, int],
    t0: float,
    extra_top_level: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    all_cells: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    cell_meta_by_slug: dict[str, Any] = {}
    t1_entries: list[dict[str, Any]] = []

    for slug, payload, rows in registry:
        all_cells.extend(payload["cells"])
        all_rows.extend(rows)
        cell_meta_by_slug[slug] = dict(payload["unit_meta"])
        t1_entries.extend(payload.get("theorem1_star_entries", []))

    t1_summary = _aggregate_theorem1_summary(t1_entries)

    summary_raw: dict[str, Any] = {
        "schema_version": U1_SCHEMA_VERSION,
        "stage": stage_label,
        "synthetic": is_syn,
        "config": dict(config),
        "resume_stats": dict(resume_counters),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
        "cell_meta": {"units": cell_meta_by_slug},
        "theorem1_star": t1_summary,
        "theorem1_star_r2": t1_summary["theorem1_star_r2"],
        "cells": all_cells,
    }
    if extra_top_level:
        for k, v in extra_top_level.items():
            summary_raw[k] = v

    summary = _sanitize_for_json(summary_raw)
    atomic_write_jsonl(out_dir / "per_item.jsonl", all_rows)
    atomic_write_json(out_dir / "summary.json", summary)

    print(
        f"[{stage_label} Complete] synthetic={is_syn} | units={len(registry)} "
        f"(computed={resume_counters['n_computed_units']}, skipped={resume_counters['n_skipped_units']}) | "
        f"cells={len(all_cells)} rows={len(all_rows)} | "
        f"T1*_R2={t1_summary['theorem1_star_r2']} | elapsed={summary['elapsed_seconds']:.2f}s -> {out_dir}",
        flush=True,
    )
    return summary


def _fmt_num(val: Any, digits: int = 4, signed: bool = True) -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "—"
    v = float(val)
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "_(no matching cells)_\n"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


def _index_summary_cells(summary: Mapping[str, Any]) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    idx: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for c in summary.get("cells") or []:
        if not isinstance(c, Mapping):
            continue
        key = (
            str(c["model"]),
            int(c["layer"]),
            str(c["site"]),
            str(c["regime"]),
            str(c["basis"]),
            str(c["selector"]),
            int(c["k"]),
            str(c["variant"]),
        )
        idx[key] = c
    return idx


def _cell_diff(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None, key: str) -> float | None:
    if a is None or b is None:
        return None
    va, vb = a.get(key), b.get(key)
    if isinstance(va, bool) or isinstance(vb, bool):
        return None
    if not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
        return None
    fa, fb = float(va), float(vb)
    return (fa - fb) if (math.isfinite(fa) and math.isfinite(fb)) else None


def build_stage1a_digest(
    out_dir: Path,
    *,
    main_summary: Mapping[str, Any] | None = None,
    fp32_summary: Mapping[str, Any] | None = None,
) -> str:
    """Build a concise, zero-KeyError Stage-1A markdown digest covering main + fp32_anchor."""
    if main_summary is None and (out_dir / "summary.json").is_file():
        main_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    if fp32_summary is None and (out_dir / "fp32_anchor" / "summary.json").is_file():
        fp32_summary = json.loads((out_dir / "fp32_anchor" / "summary.json").read_text(encoding="utf-8"))

    lines: list[str] = ["# U1 Stage-1A Digest (Transcoders, Multi-Layer Dense, & `fp32` Parity Anchor)", ""]

    if main_summary is not None:
        cfg = main_summary.get("config") or {}
        t1 = main_summary.get("theorem1_star") or {}
        pn_fit = t1.get("pure_noise_lp0_fit") or {}
        lines.append(
            f"- **Main Stage-1A:** `parts={cfg.get('parts')}` | `synthetic={main_summary.get('synthetic')}` | "
            f"`n_eval={cfg.get('n_eval')}` | `cells={len(main_summary.get('cells') or [])}` | "
            f"`T1* R²(pure_noise)={_fmt_num(pn_fit.get('r2'), 4, signed=False)}` "
            f"(MAE={_fmt_num(pn_fit.get('mae'), 4, signed=False)}, n={t1.get('n_entries', 0)})"
        )

        # Transcoder FVU diagnostics
        units = (main_summary.get("cell_meta") or {}).get("units") or {}
        tc_rows: list[list[str]] = []
        for slug, um in sorted(units.items()):
            td = um.get("transcoder_diagnostics")
            if isinstance(td, Mapping):
                tc_rows.append(
                    [
                        f"{str(um.get('model')).rsplit('/', 1)[-1]} L{um.get('layer')}",
                        str(um.get("basis")),
                        str(td.get("selected_input_hook")),
                        _fmt_num(td.get("fvu_ln2_norm"), 4, signed=False),
                        _fmt_num(td.get("fvu_ln2_unit_rms"), 4, signed=False),
                        _fmt_num(td.get("clean_fvu_transcoder"), 4, signed=False),
                        _fmt_num((td.get("clean") or {}).get("mean_cos"), 4, signed=False),
                        _fmt_num((td.get("clean") or {}).get("mean_l0"), 1, signed=False),
                        f"{float(td['qresid_min_norm_recon_max_rel_err']):.2e}"
                        if isinstance(td.get("qresid_min_norm_recon_max_rel_err"), (int, float))
                        and math.isfinite(float(td["qresid_min_norm_recon_max_rel_err"]))
                        else "—",
                    ]
                )
        if tc_rows:
            lines.extend(["", "## 1. Transcoder Input-Hook & FVU Verification", ""])
            lines.append(
                _render_md_table(
                    ["Model/Layer", "Basis", "Hook", "fvu(ln2_norm)", "fvu(ln2_unit)", "clean_fvu", "cos", "L0", "Qres err"],
                    tc_rows,
                )
            )

        # Gemma-2-2B Layer Selection
        g2_sel = main_summary.get("gemma2b_layer_selection")
        if isinstance(g2_sel, Mapping) and g2_sel.get("probed_ceilings"):
            lines.extend(
                [
                    "## 2. Gemma-2-2B Layer Ceiling Probe & Active Selection",
                    "",
                    f"- **Selected:** `{g2_sel.get('selected_layers')}` | "
                    f"**Swapped:** `{g2_sel.get('swapped')}` (`{g2_sel.get('swap_reason')}`)",
                    "",
                ]
            )
            c_rows = [
                [
                    lname,
                    _fmt_num(cd.get("full_mlp_dlp0")),
                    _fmt_num(cd.get("full_mlp_odd_z_tilde_gold")),
                    _fmt_num(cd.get("full_mlp_dacc_plus")),
                ]
                for lname, cd in sorted((g2_sel.get("probed_ceilings") or {}).items())
            ]
            lines.append(_render_md_table(["Layer", "full_mlp dlp0", "full_mlp odd_ztg", "full_mlp dacc"], c_rows))

        # Main cell table (key selectors / budgets)
        idx = _index_summary_cells(main_summary)
        combos = sorted({k[:7] for k in idx.keys()})
        m_rows: list[list[str]] = []
        for model, layer, site, regime, basis, sel, k in combos:
            cn = idx.get((model, layer, site, regime, basis, sel, k, "native"))
            cq2 = idx.get((model, layer, site, regime, basis, sel, k, "q2pi_D_norm_matched"))
            cqr = idx.get((model, layer, site, regime, basis, sel, k, "q_resid_d_norm_matched"))
            cpn = idx.get((model, layer, site, regime, basis, sel, k, "pure_noise_norm_matched"))
            if cn is None:
                continue
            m_rows.append(
                [
                    f"{model.rsplit('/', 1)[-1]} L{layer}",
                    site,
                    basis,
                    sel,
                    str(k),
                    _fmt_num(cn.get("dlp0")),
                    _fmt_num(cpn.get("dlp0") if cpn else None),
                    _fmt_num(cpn.get("odd_z_tilde_gold") if cpn else None),
                    _fmt_num(_cell_diff(cn, cq2, "dlp0")),
                    _fmt_num(_cell_diff(cn, cqr, "dlp0")),
                ]
            )
        lines.extend(["## 3. Main Stage-1A Matrix Summary", ""])
        lines.append(
            _render_md_table(
                ["Model/Layer", "Site", "Basis", "Selector", "k", "nat dlp0", "noise match dlp0", "noise odd_ztg", "adv_Q2", "adv_Qr"],
                m_rows,
            )
        )

    if fp32_summary is not None:
        cfg_f = fp32_summary.get("config") or {}
        t1_f = fp32_summary.get("theorem1_star") or {}
        pn_f = t1_f.get("pure_noise_lp0_fit") or {}
        lines.extend(
            [
                "## 4. Pure `fp32` `RelP` / `IG-10` Parity Anchor (`fp32_anchor/`)",
                "",
                f"- **Config:** `dtype={cfg_f.get('dtype')}` | `n_eval={cfg_f.get('n_eval')}` | "
                f"`grad_batch_size={cfg_f.get('grad_batch_size')}` | "
                f"`cells={len(fp32_summary.get('cells') or [])}` | "
                f"`T1* R²(pure_noise)={_fmt_num(pn_f.get('r2'), 4, signed=False)}`",
                "",
            ]
        )
        idx_f = _index_summary_cells(fp32_summary)
        f_rows: list[list[str]] = []
        for model, layer, site, regime, basis, sel, k in sorted({k[:7] for k in idx_f.keys()}):
            cn = idx_f.get((model, layer, site, regime, basis, sel, k, "native"))
            cq2 = idx_f.get((model, layer, site, regime, basis, sel, k, "q2pi_D_norm_matched"))
            cpn = idx_f.get((model, layer, site, regime, basis, sel, k, "pure_noise_norm_matched"))
            if cn is None:
                continue
            f_rows.append(
                [
                    basis,
                    sel,
                    str(k),
                    _fmt_num(cn.get("dlp0")),
                    _fmt_num(cpn.get("dlp0") if cpn else None),
                    _fmt_num(cpn.get("odd_z_tilde_gold") if cpn else None),
                    _fmt_num(_cell_diff(cn, cq2, "dlp0")),
                ]
            )
        lines.append(
            _render_md_table(
                ["Basis", "Selector", "k", "nat dlp0", "noise match dlp0", "noise odd_ztg", "adv_Q2"],
                f_rows,
            )
        )

    return "\n".join(lines).rstrip() + "\n"


# ===========================================================================
# 8. CLI & Top-Level Orchestrator
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="U1 Stage-1A Runner (Transcoders + Multi-Layer Dense + fp32 RelP/IG-10 Parity Anchor)"
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="results/attribution_leakage/stage1a",
        help="Output directory for main summary.json/per_item.jsonl and fp32_anchor/",
    )
    p.add_argument("--n-eval", type=int, default=100, help="Number of in_dist_cf evaluation items per cell")
    p.add_argument("--k-grid", type=str, default="16,64,256", help="Comma-separated sparse budgets k")
    p.add_argument("--batch-size", type=int, default=24, help="Forward batch size")
    p.add_argument("--grad-batch-size", type=int, default=8, help="Gradient micro-batch size")
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Model dtype for Parts 1 & 2 (Part 3 always runs in pure torch.float32)",
    )
    p.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Compute device (default: cuda)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed per-unit checkpoints and merge cleanly",
    )
    p.add_argument(
        "--dryrun-synthetic",
        action="store_true",
        help="Run fast synthetic end-to-end verification across all requested parts",
    )
    p.add_argument("--seed", type=int, default=0, help="Global deterministic seed")
    p.add_argument(
        "--parts",
        default="all",
        choices=["all", "llama", "gemma2b", "fp32"],
        help="Which Stage-1A part(s) to execute (default: all)",
    )
    return p.parse_args(argv)


def _resolve_device_and_dtype(args: argparse.Namespace) -> tuple[torch.device, torch.dtype]:
    dev_str = str(args.device)
    if dev_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    device = torch.device(dev_str)
    dtype = torch.bfloat16 if str(args.dtype) == "bfloat16" else torch.float32
    return device, dtype


def run_u1_stage1a(args: argparse.Namespace) -> dict[str, Any]:
    """Execute requested Stage-1A parts, write atomic summaries + digest, and return results."""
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
        syn_d_model = max(64, 2 * (n_eval + 4) + 16)
        if args.k_grid.strip() == "16,64,256":
            k_grid = [4, 8, 16]
        else:
            k_grid = list(dict.fromkeys([max(1, min(k, syn_d_model)) for k in raw_k_grid]))
        c_data = build_facts_and_fit_pool(
            synthetic=True,
            n_test_pool=max(n_eval * 3, 24),
            n_fit=56,
            seed=args.seed,
        )
    else:
        n_eval = int(args.n_eval)
        syn_d_model = 64
        k_grid = raw_k_grid
        # Generous top-popularity candidate pool so Gemma-2-2B hits >= 100 tier1 in_dist_cf pairs
        c_data = build_facts_and_fit_pool(
            synthetic=False,
            n_test_pool=max(450, n_eval * 4),
            n_fit=320,
            seed=args.seed,
        )

    run_llama = args.parts in ("all", "llama")
    run_gemma2b = args.parts in ("all", "gemma2b")
    run_fp32 = args.parts in ("all", "fp32")

    main_registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    main_resume = {"n_skipped_units": 0, "n_computed_units": 0}
    layer_ceilings: dict[str, Any] = {}
    gemma2b_layer_selection: dict[str, Any] | None = None

    if run_llama:
        _run_part1_llama(
            args=args,
            ckpt_dir=ckpt_dir,
            device=device,
            dtype=dtype,
            k_grid=k_grid,
            n_eval=n_eval,
            c_data=c_data,
            syn_d_model=syn_d_model,
            registry=main_registry,
            resume_counters=main_resume,
            layer_ceilings=layer_ceilings,
        )

    if run_gemma2b:
        gemma2b_layer_selection = _run_part2_gemma2b(
            args=args,
            ckpt_dir=ckpt_dir,
            device=device,
            dtype=dtype,
            k_grid=k_grid,
            n_eval=n_eval,
            c_data=c_data,
            syn_d_model=syn_d_model,
            registry=main_registry,
            resume_counters=main_resume,
            layer_ceilings=layer_ceilings,
        )

    main_summary: dict[str, Any] | None = None
    if run_llama or run_gemma2b:
        extra_top: dict[str, Any] = {"layer_ceilings": layer_ceilings}
        if gemma2b_layer_selection is not None:
            extra_top["gemma2b_layer_selection"] = gemma2b_layer_selection
        main_summary = _merge_and_write_summary(
            out_dir=out_dir,
            stage_label="stage1a",
            is_syn=is_syn,
            config={
                "parts": str(args.parts),
                "out_dir": str(out_dir),
                "n_eval": int(n_eval),
                "k_grid": k_grid,
                "batch_size": int(args.batch_size),
                "grad_batch_size": int(args.grad_batch_size),
                "device": str(device),
                "dtype": str(dtype).replace("torch.", ""),
                "resume": bool(args.resume),
                "synthetic": is_syn,
                "seed": int(args.seed),
            },
            registry=main_registry,
            resume_counters=main_resume,
            t0=t0,
            extra_top_level=extra_top,
        )

    fp32_summary: dict[str, Any] | None = None
    if run_fp32:
        fp32_summary = _run_part3_fp32_anchor(
            args=args,
            anchor_dir=out_dir / "fp32_anchor",
            device=device,
            k_grid=k_grid,
            n_eval_main=n_eval,
            c_data=c_data,
            syn_d_model=syn_d_model,
        )

    # Write clean markdown digest
    digest_md = build_stage1a_digest(out_dir, main_summary=main_summary, fp32_summary=fp32_summary)
    (out_dir / "stage1a_digest.md").write_text(digest_md, encoding="utf-8")

    fp32_res = (fp32_summary or {}).get("resume_stats") or {"n_computed_units": 0, "n_skipped_units": 0}
    total_computed = int(main_resume["n_computed_units"]) + int(fp32_res["n_computed_units"])
    total_skipped = int(main_resume["n_skipped_units"]) + int(fp32_res["n_skipped_units"])

    return {
        "main": main_summary,
        "fp32_anchor": fp32_summary,
        "resume_stats": {
            "n_computed_units": total_computed,
            "n_skipped_units": total_skipped,
            "main_computed": int(main_resume["n_computed_units"]),
            "main_skipped": int(main_resume["n_skipped_units"]),
            "fp32_computed": int(fp32_res["n_computed_units"]),
            "fp32_skipped": int(fp32_res["n_skipped_units"]),
        },
        "digest_path": str(out_dir / "stage1a_digest.md"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_u1_stage1a(args)


if __name__ == "__main__":
    main()
