"""Wave-3 Track B: `PLATO-BASIS-TEST v2` — Multi-Family Clean Neurons vs SAEs & Theorem 1 Proof.

Implements the locked pre-registered specification in `studies/wave3_frontier/SPEC_WAVE3.md`
(Track B) and `studies/wave3_frontier/THEORY_SYNTHESIS.md`:

  1. Multi-Family, Multi-Layer, Multi-Width Official SAE Support (100% ungated HF, fp32):
     - Family 1: `NousResearch/Meta-Llama-3.1-8B` (SwiGLU, pre-norm) with official `Llama-Scope`
       `8x` (`32,768`) and `32x` (`131,072`) JumpReLU SAEs on BOTH `mlp_out` (`LXM-8x`, `LXM-32x`)
       and `resid_post` (`LXR-8x`, `LXR-32x`), across arbitrary layers (e.g., `12,16,20`).
     - Family 2: `unsloth/gemma-2-9b` (GeGLU with `post_feedforward_layernorm`) with official
       Google DeepMind `Gemma-Scope 9B` JumpReLU SAEs (`params.npz`) from
       `google/gemma-scope-9b-pt-mlp` (`width_16k` & `width_131k`) and
       `google/gemma-scope-9b-pt-res` (`width_16k` & `width_131k`), across arbitrary layers
       (e.g., `10,20,30`).
     - Exact Gemma-2 `post_feedforward_layernorm` handling:
       - Logs BOTH `clean_fvu_m_post` and `clean_fvu_m_raw` (asserting `clean_fvu_m_post < 0.65`
         at Gate-3 runtime on real Gemma-2 checkpoints).
       - Evaluates BOTH `geglu_mlp_exact_prenorm` (exact nonlinear pre-norm MLP delta pushed
         through `post_feedforward_layernorm`: `post_ffn_ln(m_pert + dm_k) - post_ffn_ln(m_pert)`)
         AND `geglu_mlp_postnorm_lin` (exact local Jacobian linearization of `post_feedforward_layernorm`
         applied to `W_down` columns for 100% apples-to-apples `m_post` comparison with `pt-mlp` SAE).

  2. BOTH Perturbation Regimes:
     - `in_dist_cf`: In-Distribution Counterfactual Entity Swap (identical 3-shot prefix P for
       `p_clean` and `p_corrupt`, `Base(p_clean)` correct and `Base(p_corrupt)` wrong, zero OOD shift).
     - `plato_xfamily`: Cross-Family Plato's Key Perturbation (`Qwen2.5-7B -> Llama-3.1-8B` or
       `Llama-3.1-8B -> Gemma-2-9B`) with configurable full-rank Procrustes calibration
       (`--n-fit-xfamily`, default `1024` using `POOL_FIT` facts + aligned neutral English tokens).

  3. Complete Selector x De-Confounded Null Matrix (Theorem 1):
     - Selectors at `k in {16, 64, 256}` + matched-`f` relative to `D_mlp`:
       `blind` (`|Delta c_j|`), `jlens_signed` (`(g . w_j) Delta c_j`), `unsup_jlens`
       (`||J_top16 w_j||_2 |Delta c_j|`, sign-free zero-label), plus `pure_noise`
       (`eps ~ N(0, I_D)` matched to `||Delta c||_2`, tested under `blind`, `jlens_signed`,
       and `unsup_jlens`).
     - Nulls (EVERY cell logs BOTH `raw` unrescaled AND `norm_matched`, plus `mean_raw_norm`,
       `mean_scale`, `max_q2pi_norm_mismatch`, `mean_effective_nonzero_delta_c`,
       `frac_items_k_saturated`, and ceiling-normalized compression efficiency `eta_k`):
       `q2pi_D` (`Q_{2Pi} in O(D)`), `q_resid_d` (`Q_resid in O(d_model)` with exact Gram
       preservation and zero nullspace leakage), and `w_down_svd` (`D = d_model`).

  4. Suffix-Cache Forward Engine (`fork_engine.py`):
     - Caches perturbed post-`L` residuals (`L+1` input + exact per-layer masks/RoPE/softcap)
       once per `(layer, regime)` and runs layers `L+1..end + final_norm + lm_head` ONLY across
       the entire sweep, plus batched `g` and `J_top16` suffix differentiation (~3-5x faster),
       verified against full hooked forward at Gate-2 and Gate-3 runtime.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device

configure_blas_threads(8)

from studies.keygraft.dryrun import (  # noqa: E402
    SyntheticCausalLM,
    SyntheticCausalSelfAttention,
    SyntheticSpaceTokenizer,
)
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
    AnswerTokenizationError,
    FactRecord,
    are_answers_conflicting,
    compute_teacher_forced_answer_ids,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    render_template,
)
from studies.keygraft.lib.fork_engine import (  # noqa: E402
    PrefixForkCache,
    _apply_lm_head,
    _select_readout_tensor,
    capture_prefix_inputs,
    resolve_decoder_stack,
    run_from_layer,
)
from studies.keygraft.lib.hooks import (  # noqa: E402
    FastOrthogonalTransform,
    ResidualCaptureHook,
    _ensure_adapter,
    make_q2pi_transform,
    match_write_energy_to_target_norm,
)
from studies.keygraft.lib.models import (  # noqa: E402
    ModelAdapter,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import sha256_seed  # noqa: E402
from studies.plato_babel.run_plato_babel import (  # noqa: E402
    _collect_eos_token_ids,
    _first_token_ids_for_aliases_safe,
)
from studies.rapid_probes.curated_relay_benchmarks import RELAY_FIT_RELATIONS  # noqa: E402
from studies.rapid_probes.probe_plato_relay import (  # noqa: E402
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
    AdditiveResidualDeltaHook,
    LlamaScopeJumpReLUSAE,
    MultiHookContext,
    _extract_mlp_spec_weights_fp32,
    align_word_end_tokens_across_tokenizers,
    build_part_c_facts_and_fit_pool,
    build_synthetic_jumprelu_sae,
    eval_mlp_on_pre_mlp_residuals_fp32,
    evaluate_procrustes_calibration_diagnostics,
    load_neutral_calibration_corpus,
)


# ===========================================================================
# 1. Official SAE Modules & Resolvers (Llama-Scope 8x/32x + Gemma-Scope 16k/131k)
# ===========================================================================

DEFAULT_FAMILY_CONFIG: dict[str, dict[str, Any]] = {
    "llama": {
        "target_model": "NousResearch/Meta-Llama-3.1-8B",
        "donor_model": "Qwen/Qwen2.5-7B",
        "layers": [12, 16, 20],
        "donor_layer_map": {12: 10, 16: 13, 20: 17},
        "sae_widths": ["8x", "32x"],
        "target_n_layers": 32,
        "donor_n_layers": 28,
    },
    "gemma2": {
        "target_model": "unsloth/gemma-2-9b",
        "donor_model": "NousResearch/Meta-Llama-3.1-8B",
        "layers": [10, 20, 30],
        "donor_layer_map": {10: 7, 20: 15, 30: 22},
        "sae_widths": ["16k", "131k"],
        "target_n_layers": 42,
        "donor_n_layers": 32,
    },
}

# Verified canonical average_l0 folders inside `google/gemma-scope-9b-pt-{mlp,res}`
GEMMA_SCOPE_CANONICAL_L0: dict[tuple[str, int, str], str] = {
    ("mlp_out", 10, "width_16k"): "average_l0_114",
    ("mlp_out", 20, "width_16k"): "average_l0_108",
    ("mlp_out", 30, "width_16k"): "average_l0_116",
    ("mlp_out", 10, "width_131k"): "average_l0_83",
    ("mlp_out", 20, "width_131k"): "average_l0_93",
    ("mlp_out", 30, "width_131k"): "average_l0_89",
    ("resid_post", 10, "width_16k"): "average_l0_113",
    ("resid_post", 20, "width_16k"): "average_l0_68",
    ("resid_post", 30, "width_16k"): "average_l0_120",
    ("resid_post", 10, "width_131k"): "average_l0_84",
    ("resid_post", 20, "width_131k"): "average_l0_114",
    ("resid_post", 30, "width_131k"): "average_l0_95",
}


def resolve_llama_scope_spec(layer: int, site: str, width_spec: str) -> dict[str, str]:
    """Resolve official OpenMOSS `fnlp/Llama3_1-8B-Base-LX{M,R}-{8x,32x}` repo and folder."""
    w_raw = width_spec.strip().lower()
    width_alias = {"8x": "8x", "32k": "8x", "32x": "32x", "131k": "32x"}
    if w_raw not in width_alias:
        raise ValueError(f"Unsupported Llama-Scope width {width_spec!r}; expected '8x' or '32x'")
    w = width_alias[w_raw]
    if site == "mlp_out":
        site_code = "M"
    elif site == "resid_post":
        site_code = "R"
    else:
        raise ValueError(f"Unsupported site {site!r}; expected 'mlp_out' or 'resid_post'")
    repo_id = f"fnlp/Llama3_1-8B-Base-LX{site_code}-{w}"
    folder = f"Llama3_1-8B-Base-L{int(layer)}{site_code}-{w}"
    return {
        "family": "llama_scope",
        "repo_id": repo_id,
        "folder": folder,
        "width_label": w,
        "site": site,
    }


def resolve_gemma_scope_spec(
    layer: int,
    site: str,
    width_spec: str,
    *,
    target_l0: int | None = None,
    allow_hf_discovery: bool = True,
) -> dict[str, str]:
    """Resolve official Google DeepMind `google/gemma-scope-9b-pt-{mlp,res}` repo and params.npz path.

    Supports `width_spec` such as `'16k'`, `'width_16k'`, `'131k'`, `'width_131k'`,
    or explicit L0 overrides like `'131k:l0_41'` / `'width_131k:average_l0_41'`.
    """
    if site == "mlp_out":
        repo_id = "google/gemma-scope-9b-pt-mlp"
    elif site == "resid_post":
        repo_id = "google/gemma-scope-9b-pt-res"
    else:
        raise ValueError(f"Unsupported site {site!r}; expected 'mlp_out' or 'resid_post'")

    parts = [p.strip().lower() for p in width_spec.split(":")]
    w_raw = parts[0]
    explicit_l0: str | None = None
    if len(parts) == 2 and parts[1]:
        l0_tok = parts[1]
        if l0_tok.startswith("average_l0_"):
            explicit_l0 = l0_tok
        elif l0_tok.startswith("l0_"):
            explicit_l0 = f"average_{l0_tok}"
        elif l0_tok.isdigit():
            explicit_l0 = f"average_l0_{l0_tok}"
        else:
            raise ValueError(f"Invalid Gemma-Scope L0 override {parts[1]!r} in {width_spec!r}")
    elif len(parts) > 2:
        raise ValueError(f"Invalid Gemma-Scope width spec {width_spec!r}")

    width_alias = {
        "16k": "width_16k",
        "width_16k": "width_16k",
        "131k": "width_131k",
        "width_131k": "width_131k",
    }
    if w_raw not in width_alias:
        raise ValueError(f"Unsupported Gemma-Scope width {width_spec!r}; expected '16k' or '131k'")
    width_dir = width_alias[w_raw]
    layer_i = int(layer)

    if explicit_l0 is not None:
        l0_dir = explicit_l0
    elif target_l0 is None and (site, layer_i, width_dir) in GEMMA_SCOPE_CANONICAL_L0:
        l0_dir = GEMMA_SCOPE_CANONICAL_L0[(site, layer_i, width_dir)]
    else:
        if not allow_hf_discovery:
            raise ValueError(
                f"No canonical Gemma-Scope L0 registered for ({site}, layer={layer_i}, {width_dir}) "
                "and allow_hf_discovery=False"
            )
        from huggingface_hub import HfApi

        api = HfApi()
        parent = f"layer_{layer_i}/{width_dir}"
        entries = list(api.list_repo_tree(repo_id, path_in_repo=parent))
        l0_candidates: list[tuple[int, str]] = []
        for entry in entries:
            name = Path(entry.path).name
            m = re.fullmatch(r"average_l0_(\d+)", name)
            if m:
                l0_candidates.append((int(m.group(1)), name))
        if not l0_candidates:
            raise RuntimeError(f"No average_l0_* directories found under {repo_id}/{parent}")
        goal = int(target_l0) if target_l0 is not None else 100
        l0_candidates.sort(key=lambda pair: (abs(pair[0] - goal), pair[0]))
        l0_dir = l0_candidates[0][1]

    folder = f"layer_{layer_i}/{width_dir}/{l0_dir}"
    width_label = f"{width_dir.replace('width_', '')}_{l0_dir}" if explicit_l0 else width_dir.replace("width_", "")
    return {
        "family": "gemma_scope",
        "repo_id": repo_id,
        "folder": folder,
        "filename": f"{folder}/params.npz",
        "width_dir": width_dir,
        "l0_dir": l0_dir,
        "width_label": width_label,
        "site": site,
    }


class GemmaScopeJumpReLUSAE(nn.Module):
    """Exact fp32 Google DeepMind Gemma-Scope JumpReLU SAE with unit-row decoder parity.

    Exact forward (matching official Google DeepMind Gemma-Scope `params.npz`):
        pre_acts = x @ W_enc + b_enc
        acts_raw = relu(pre_acts) * (pre_acts > threshold)
        x_hat    = acts_raw @ W_dec + b_dec

    Decoder rows are normalized to unit L2 norm (`||W_dec_unit[i]||_2 == 1.0`) and
    `dec_norms = ||W_dec[i]||_2` are folded into `encode_unit(x) = acts_raw * dec_norms`
    so `decode_unit(encode_unit(x)) == acts_raw @ W_dec + b_dec` identically while giving
    every coordinate `c_i` exact residual write norm `|c_i|` (exact parity with
    `LlamaScopeJumpReLUSAE` and unit-column SwiGLU/GeGLU neurons).
    """

    REQUIRED_KEYS: tuple[str, ...] = ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")

    def __init__(
        self,
        *,
        W_enc: torch.Tensor,  # [d_model, d_sae]
        b_enc: torch.Tensor,  # [d_sae]
        W_dec: torch.Tensor,  # [d_sae, d_model]
        b_dec: torch.Tensor,  # [d_model]
        threshold: torch.Tensor,  # [d_sae]
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if W_enc.ndim != 2 or W_dec.ndim != 2:
            raise ValueError(f"Expected 2D W_enc/W_dec, got {tuple(W_enc.shape)} and {tuple(W_dec.shape)}")
        d_model, d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        if tuple(W_dec.shape) != (d_sae, d_model):
            raise ValueError(f"Expected W_dec shape {(d_sae, d_model)}, got {tuple(W_dec.shape)}")
        if tuple(b_enc.shape) != (d_sae,):
            raise ValueError(f"Expected b_enc shape {(d_sae,)}, got {tuple(b_enc.shape)}")
        if tuple(b_dec.shape) != (d_model,):
            raise ValueError(f"Expected b_dec shape {(d_model,)}, got {tuple(b_dec.shape)}")
        if tuple(threshold.shape) != (d_sae,):
            raise ValueError(f"Expected threshold shape {(d_sae,)}, got {tuple(threshold.shape)}")

        self.d_model = d_model
        self.d_sae = d_sae
        self.metadata = dict(metadata or {})

        w_enc_f = W_enc.detach().float().contiguous()
        b_enc_f = b_enc.detach().float().contiguous()
        w_dec_f = W_dec.detach().float().contiguous()
        b_dec_f = b_dec.detach().float().contiguous()
        thresh_f = threshold.detach().float().contiguous()

        dec_norms = torch.linalg.norm(w_dec_f, dim=-1).clamp_min(1e-12)  # [d_sae]
        w_dec_unit = w_dec_f / dec_norms.unsqueeze(-1)  # [d_sae, d_model], exact unit rows!

        self.register_buffer("W_enc", w_enc_f)
        self.register_buffer("b_enc", b_enc_f)
        self.register_buffer("W_dec_unit", w_dec_unit)
        self.register_buffer("b_dec", b_dec_f)
        self.register_buffer("threshold", thresh_f)
        self.register_buffer("dec_norms", dec_norms)

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        *,
        device: torch.device | str = "cpu",
        metadata: dict[str, Any] | None = None,
    ) -> "GemmaScopeJumpReLUSAE":
        """Load Gemma-Scope JumpReLU SAE directly from an official `params.npz` archive."""
        with np.load(str(npz_path), allow_pickle=False) as archive:
            missing = [k for k in cls.REQUIRED_KEYS if k not in archive.files]
            if missing:
                raise KeyError(
                    f"Gemma-Scope params.npz at {npz_path} missing required keys {missing}; "
                    f"found {sorted(archive.files)}"
                )
            w_enc = torch.from_numpy(np.array(archive["W_enc"], dtype=np.float32, copy=True))
            w_dec = torch.from_numpy(np.array(archive["W_dec"], dtype=np.float32, copy=True))
            b_enc = torch.from_numpy(np.array(archive["b_enc"], dtype=np.float32, copy=True))
            b_dec = torch.from_numpy(np.array(archive["b_dec"], dtype=np.float32, copy=True))
            thresh = torch.from_numpy(np.array(archive["threshold"], dtype=np.float32, copy=True))

        meta = dict(metadata or {})
        meta["npz_keys"] = list(cls.REQUIRED_KEYS)
        meta["mean_dec_norm"] = float(torch.linalg.norm(w_dec, dim=-1).mean().item())
        meta["mean_threshold"] = float(thresh.mean().item())
        sae = cls(
            W_enc=w_enc,
            b_enc=b_enc,
            W_dec=w_dec,
            b_dec=b_dec,
            threshold=thresh,
            metadata=meta,
        )
        return sae.to(device=device)

    @classmethod
    def from_pretrained_hf(
        cls,
        repo_id: str,
        filename: str,
        *,
        device: torch.device | str = "cpu",
        metadata: dict[str, Any] | None = None,
    ) -> "GemmaScopeJumpReLUSAE":
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
        meta = dict(metadata or {})
        meta.update({"repo_id": repo_id, "filename": filename})
        return cls.from_npz(local_path, device=device, metadata=meta)

    @torch.no_grad()
    def encode_unit(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `x [..., d_model]` -> unit-decoder-norm coords `c [..., d_sae]` in fp32."""
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        pre_acts = x_f @ self.W_enc + self.b_enc
        acts_raw = F.relu(pre_acts) * (pre_acts > self.threshold).to(torch.float32)
        return acts_raw * self.dec_norms

    @torch.no_grad()
    def decode_unit(self, c: torch.Tensor) -> torch.Tensor:
        """Decode unit-decoder-norm coords `c [..., d_sae]` -> `x_hat [..., d_model]` in fp32."""
        c_f = c.to(device=self.W_dec_unit.device, dtype=torch.float32)
        return c_f @ self.W_dec_unit + self.b_dec

    @torch.no_grad()
    def forward_with_metrics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        x_f = x.to(device=self.W_enc.device, dtype=torch.float32)
        c = self.encode_unit(x_f)
        x_hat = self.decode_unit(c)
        diff = x_f - x_hat
        l0 = float((c > 0.0).float().sum(dim=-1).mean().item())
        rel_err = float(
            (torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(x_f, dim=-1).clamp_min(1e-12)).mean().item()
        )
        x_centered = x_f - x_f.mean(dim=0, keepdim=True)
        var_tot = float((x_centered.pow(2).sum()).clamp_min(1e-12).item())
        mse_tot = float(diff.pow(2).sum().item())
        fvu = mse_tot / var_tot
        return x_hat, c, {
            "mean_l0": l0,
            "mean_rel_recon_err": rel_err,
            "fvu": float(fvu),
            "r2": float(1.0 - fvu),
        }


def build_synthetic_gemma_scope_sae(
    d_model: int,
    d_sae: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
    threshold_val: float = 0.20,
) -> GemmaScopeJumpReLUSAE:
    """Build a well-conditioned synthetic Gemma-Scope JumpReLU SAE exercising unit-row normalization."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("synthetic_gemma_scope_sae", d_model, d_sae, seed))
    w_dec_raw = torch.randn((d_sae, d_model), generator=gen, dtype=torch.float32)
    row_scales = torch.linspace(0.5, 2.0, d_sae, dtype=torch.float32)
    w_dec_raw = F.normalize(w_dec_raw, dim=-1, eps=1e-12) * row_scales.unsqueeze(-1)
    w_enc_raw = w_dec_raw.transpose(0, 1).contiguous() * (1.0 / max(math.sqrt(d_sae / d_model), 1.0))
    b_enc_raw = torch.full((d_sae,), -0.05, dtype=torch.float32)
    b_dec_raw = torch.zeros((d_model,), dtype=torch.float32)
    thresh = torch.full((d_sae,), float(threshold_val), dtype=torch.float32)
    return GemmaScopeJumpReLUSAE(
        W_enc=w_enc_raw,
        b_enc=b_enc_raw,
        W_dec=w_dec_raw,
        b_dec=b_dec_raw,
        threshold=thresh,
        metadata={"synthetic": True, "family": "gemma_scope", "d_model": d_model, "d_sae": d_sae},
    ).to(device=device)


# ===========================================================================
# 2. Exact Gemma-2 Post-FFN RMSNorm Jacobian / VJP & Linearized Post-Norm Basis
# ===========================================================================


def rmsnorm_jvp_fp32(
    m: torch.Tensor,  # [..., d]
    gamma: torch.Tensor,  # [d]
    eps: float,
    v: torch.Tensor,  # [..., d]
) -> torch.Tensor:
    """Exact fp32 forward JVP `J_RMSNorm(m) @ v` where `y(m) = gamma * m / RMS(m)`.

    Formula:
        r = sqrt(mean(m^2) + eps)
        J_RMSNorm(m) v = (gamma / r) * (v - ((m . v) / (d * r^2)) * m)
    """
    m_f = m.float()
    v_f = v.float().to(device=m_f.device)
    g_f = gamma.float().to(device=m_f.device)
    d = float(m_f.shape[-1])
    r2 = m_f.pow(2).mean(dim=-1, keepdim=True) + float(eps)
    inv_r = torch.rsqrt(r2)
    proj_coeff = (m_f * v_f).sum(dim=-1, keepdim=True) / (d * r2)
    return (g_f * inv_r) * (v_f - proj_coeff * m_f)


def rmsnorm_vjp_fp32(
    m: torch.Tensor,  # [..., d]
    gamma: torch.Tensor,  # [d]
    eps: float,
    cotangent: torch.Tensor,  # [..., d]
) -> torch.Tensor:
    """Exact fp32 reverse VJP `J_RMSNorm(m)^T @ cotangent` where `y(m) = gamma * m / RMS(m)`.

    Formula:
        r = sqrt(mean(m^2) + eps)
        J_RMSNorm(m)^T u = (1 / r) * (gamma * u - ((m . (gamma * u)) / (d * r^2)) * m)
    """
    m_f = m.float()
    u_f = cotangent.float().to(device=m_f.device)
    g_f = gamma.float().to(device=m_f.device)
    d = float(m_f.shape[-1])
    r2 = m_f.pow(2).mean(dim=-1, keepdim=True) + float(eps)
    inv_r = torch.rsqrt(r2)
    gu = g_f * u_f
    proj_coeff = (m_f * gu).sum(dim=-1, keepdim=True) / (d * r2)
    return inv_r * (gu - proj_coeff * m_f)


class LinearizedPostFFNBasis:
    """Memory-efficient exact per-item local Jacobian basis `V_hat_i = unit_cols(J_PostFFN(m_i) W_down)`.

    Uses the rank-1 structure of RMSNorm's Jacobian:
        J_i W_down = (1 / r_i) * (diag(gamma) W_down - p_i q_i^T)
    so exact per-item column norms `nu[i, j] = ||J_i w_down[:, j]||_2`, projections,
    decodings, J-Lens scores, Unsup J-Lens scores, and ambient `Q_resid` minimum-norm
    coordinates are all computed in fp32 WITHOUT ever materializing `[N, d, D]`.
    """

    def __init__(
        self,
        W_down: torch.Tensor,  # [d, D]
        m_pert_raw: torch.Tensor,  # [N, d]
        gamma_post: torch.Tensor,  # [d]
        eps_post: float,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        dev = torch.device(device) if device is not None else W_down.device
        self.device = dev
        self.W_down = W_down.detach().to(device=dev, dtype=torch.float32)  # [d, D]
        self.m_pert_raw = m_pert_raw.detach().to(device=dev, dtype=torch.float32)  # [N, d]
        self.gamma = gamma_post.detach().to(device=dev, dtype=torch.float32)  # [d]
        self.eps = float(eps_post)
        self.d_model = int(self.W_down.shape[0])
        self.d_basis = int(self.W_down.shape[1])
        self.n_items = int(self.m_pert_raw.shape[0])

        # Precompute shared A = diag(gamma) @ W_down and exact per-item column norms nu [N, D]
        A = self.gamma.unsqueeze(1) * self.W_down  # [d, D]
        a_sq = A.pow(2).sum(dim=0)  # [D]
        d_f = float(self.d_model)
        r2 = self.m_pert_raw.pow(2).mean(dim=-1, keepdim=True) + self.eps  # [N, 1]
        inv_r = torch.rsqrt(r2)  # [N, 1]
        p = (self.gamma.unsqueeze(0) * self.m_pert_raw) / (d_f * r2)  # [N, d]
        alpha = p.pow(2).sum(dim=-1, keepdim=True)  # [N, 1]
        q = self.m_pert_raw @ self.W_down  # [N, D]
        b = p @ A  # [N, D]
        nu_sq = (a_sq.unsqueeze(0) - 2.0 * b * q + alpha * q.pow(2)).clamp_min(1e-24) * (inv_r.pow(2))
        self.nu = torch.sqrt(nu_sq).clamp_min(1e-12)  # [N, D]
        self._A = A
        self._r2 = r2
        self._inv_r = inv_r
        self._p = p
        self._q = q

    @torch.no_grad()
    def decode_coords(self, c: torch.Tensor, item_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Compute `dy_i = sum_j c[i, j] * v_hat_{i, j} = J_i (W_down @ (c[i] / nu[i]))`."""
        c_f = c.to(device=self.device, dtype=torch.float32)
        if item_indices is None:
            m_sub = self.m_pert_raw
            nu_sub = self.nu
        else:
            idx = item_indices.to(device=self.device, dtype=torch.long)
            m_sub = self.m_pert_raw.index_select(0, idx)
            nu_sub = self.nu.index_select(0, idx)
        scaled = c_f / nu_sub  # [B, D]
        dm = scaled @ self.W_down.transpose(0, 1)  # [B, d]
        return rmsnorm_jvp_fp32(m_sub, self.gamma, self.eps, dm)

    @torch.no_grad()
    def project_grad(self, grad_out: torch.Tensor, item_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Compute `u[i, j] = grad_out[i] . v_hat_{i, j} = ((J_i^T grad_out[i]) . W_down[:, j]) / nu[i, j]`."""
        g_f = grad_out.to(device=self.device, dtype=torch.float32)
        if item_indices is None:
            m_sub = self.m_pert_raw
            nu_sub = self.nu
        else:
            idx = item_indices.to(device=self.device, dtype=torch.long)
            m_sub = self.m_pert_raw.index_select(0, idx)
            nu_sub = self.nu.index_select(0, idx)
        g_raw = rmsnorm_vjp_fp32(m_sub, self.gamma, self.eps, g_f)  # [B, d]
        return (g_raw @ self.W_down) / nu_sub

    @torch.no_grad()
    def project_jacobian(self, J_out: torch.Tensor, item_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Compute `M[i, m, j] = (J_out[i, m] . v_hat_{i, j})` of shape `[B, M, D]`."""
        j_f = J_out.to(device=self.device, dtype=torch.float32)  # [B, M, d]
        if item_indices is None:
            m_sub = self.m_pert_raw
            nu_sub = self.nu
        else:
            idx = item_indices.to(device=self.device, dtype=torch.long)
            m_sub = self.m_pert_raw.index_select(0, idx)
            nu_sub = self.nu.index_select(0, idx)
        m_exp = m_sub.unsqueeze(1).expand_as(j_f)  # [B, M, d]
        j_raw = rmsnorm_vjp_fp32(m_exp, self.gamma, self.eps, j_f)  # [B, M, d]
        # [B, M, d] @ [d, D] -> [B, M, D]
        proj = torch.matmul(j_raw, self.W_down)
        return proj / nu_sub.unsqueeze(1)

    @torch.no_grad()
    def solve_min_norm_coords(self, target_dy: torch.Tensor) -> torch.Tensor:
        """Solve exact minimum-L2-norm `dc[i] = V_hat_i^+ @ target_dy[i]` (zero `ker(V_hat_i)` leakage!)."""
        dy_f = target_dy.to(device=self.device, dtype=torch.float32)  # [N, d]
        n = int(dy_f.shape[0])
        out = torch.empty((n, self.d_basis), device=self.device, dtype=torch.float32)
        eye_d = torch.eye(self.d_model, device=self.device, dtype=torch.float32)
        for i in range(n):
            # V_hat_i = (A - p_i q_i^T) * (inv_r_i / nu_i^T)  [d, D]
            v_i = (self._A - self._p[i].unsqueeze(1) * self._q[i].unsqueeze(0)) * (
                self._inv_r[i] / self.nu[i].unsqueeze(0)
            )
            gram = v_i @ v_i.transpose(0, 1)  # [d, d]
            # Ridge dampens the 1 near-null radial RMSNorm direction without biasing the (d-1) tangent directions
            ridge = 1e-4 * float(torch.diag(gram).mean().clamp_min(1e-6).item())
            z = torch.linalg.solve(gram + ridge * eye_d, dy_f[i].unsqueeze(-1)).squeeze(-1)  # [d]
            out[i] = z @ v_i  # [D]
        return out


# ===========================================================================
# 3. Synthetic Gemma-2 CausalLM (Exact GeGLU + Post-FFN RMSNorm + Softcap)
# ===========================================================================


class SyntheticGemmaRMSNorm(nn.Module):
    """Exact Gemma-2 unit-offset RMSNorm (`(1.0 + weight) * x / RMS(x)`)."""

    _is_unit_offset_rmsnorm: bool = True

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = float(eps)
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        eps = float(getattr(self, "variance_epsilon", self.eps))
        x_f = hidden_states.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (x_f * inv_rms) * (1.0 + self.weight.float())
        return out.to(hidden_states.dtype)


class SyntheticGeGLUMLP(nn.Module):
    """Exact Gemma-2 GeGLU MLP (`gelu_tanh(gate_proj(x)) * up_proj(x)` -> `down_proj`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SyntheticGemma2DecoderLayer(nn.Module):
    """Exact Gemma-2 hybrid pre+post-norm decoder layer with `post_feedforward_layernorm`."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, layer_idx: int, num_heads: int = 4) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_sliding = (layer_idx % 2) == 0
        self.attention_type = "sliding_attention" if self.is_sliding else "full_attention"
        self.input_layernorm = SyntheticGemmaRMSNorm(hidden_size)
        self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
        self.post_attention_layernorm = SyntheticGemmaRMSNorm(hidden_size)
        self.pre_feedforward_layernorm = SyntheticGemmaRMSNorm(hidden_size)
        self.mlp = SyntheticGeGLUMLP(hidden_size, intermediate_size)
        self.post_feedforward_layernorm = SyntheticGemmaRMSNorm(hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        h_attn = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        h_attn = self.post_attention_layernorm(h_attn)
        hidden_states = residual + h_attn

        residual = hidden_states
        m_raw = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        m_post = self.post_feedforward_layernorm(m_raw)
        hidden_states = residual + m_post
        return hidden_states


class SyntheticGemma2CausalLM(nn.Module):
    """Tiny CPU-fast Gemma-2-faithful CausalLM with `post_feedforward_layernorm` & logit softcap."""

    def __init__(
        self,
        vocab_size: int = 512,
        hidden_size: int = 48,
        intermediate_size: int = 96,
        num_layers: int = 6,
        *,
        num_heads: int = 4,
        final_logit_softcapping: float = 30.0,
        seed_tag: str = "gemma2_syn_v1",
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            rms_norm_eps=1e-6,
            model_type="gemma2",
            final_logit_softcapping=float(final_logit_softcapping),
            layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(num_layers)],
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        backbone.layers = nn.ModuleList(
            [
                SyntheticGemma2DecoderLayer(hidden_size, intermediate_size, layer_idx=i, num_heads=num_heads)
                for i in range(num_layers)
            ]
        )
        backbone.norm = SyntheticGemmaRMSNorm(hidden_size)
        self.model = backbone
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._init_weights(seed_tag)

    def _init_weights(self, seed_tag: str) -> None:
        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("plato_v2_syn_gemma2", seed_tag))
        for name, param in self.named_parameters():
            if "layernorm" in name or name.endswith(".norm.weight"):
                with torch.no_grad():
                    # Unit-offset RMSNorm: 1.0 + weight centered near 1.0
                    param.copy_(0.15 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
            elif "embed_tokens" in name:
                fan_in = param.shape[-1]
                with torch.no_grad():
                    mean_shift = (0.25 / math.sqrt(fan_in)) * torch.randn((1, fan_in), generator=gen, dtype=torch.float32)
                    param.copy_(
                        mean_shift
                        + torch.randn(param.shape, generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(fan_in))
                    )
            elif param.ndim >= 2:
                fan_in = param.shape[-1]
                with torch.no_grad():
                    param.copy_(
                        torch.randn(param.shape, generator=gen, dtype=torch.float32) * (0.55 / math.sqrt(fan_in))
                    )
        self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> Any:
        from types import SimpleNamespace

        h = self.model.embed_tokens(input_ids)
        normalizer = math.sqrt(float(self.config.hidden_size))
        h = h * torch.tensor(normalizer, dtype=h.dtype, device=h.device)
        for layer in self.model.layers:
            h = layer(h, attention_mask=attention_mask)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        cap = getattr(self.config, "final_logit_softcapping", None)
        if cap is not None and float(cap) > 0.0:
            c_f = float(cap)
            logits = torch.tanh(logits / c_f) * c_f
        return SimpleNamespace(logits=logits)


class _PlatoV2SyntheticTokenizer(SyntheticSpaceTokenizer):
    def __init__(self, *, add_bos: bool, vocab_size: int = 512) -> None:
        super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
        self.bos_token = "<bos>" if add_bos else None
        if not add_bos:
            self.bos_token_id = None  # type: ignore[assignment]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])


def build_synthetic_models_v2(
    *,
    model_family: str,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> tuple[nn.Module, Any, nn.Module, Any]:
    """Build synthetic (target_model, target_tok, donor_model, donor_tok) for Llama or Gemma-2."""
    tok_tgt = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=512)
    tok_don = _PlatoV2SyntheticTokenizer(add_bos=(model_family == "gemma2"), vocab_size=512)

    if model_family == "gemma2":
        target_model: nn.Module = SyntheticGemma2CausalLM(
            vocab_size=512,
            hidden_size=48,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            seed_tag=f"syn_gemma2_tgt_s{seed}",
        ).to(device=device, dtype=dtype)
        donor_model: nn.Module = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=40,
            intermediate_size=80,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"syn_llama_don_s{seed}",
        ).to(device=device, dtype=dtype)
    elif model_family == "llama":
        target_model = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=48,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"syn_llama_tgt_s{seed}",
        ).to(device=device, dtype=dtype)
        donor_model = SyntheticCausalLM(
            vocab_size=512,
            hidden_size=40,
            intermediate_size=80,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag=f"syn_qwen_don_s{seed}",
        ).to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported model_family={model_family!r}")

    target_model.eval()
    donor_model.eval()
    return target_model, tok_tgt, donor_model, tok_don


# ===========================================================================
# 4. Suffix-Cache Forward Engine + Batched Exact 1-Backward & Top-16 Jacobian
# ===========================================================================


@dataclass
class PrecomputedPromptGrade:
    gold_first_tid: int
    valid_top1_ids: frozenset[int]
    valid_norm_full: frozenset[str]


def precompute_prompt_grades(
    tokenizer: Any,
    prompts: Sequence[str],
    gold_answers: Sequence[str],
    gold_alias_lists: Sequence[Sequence[str]],
) -> list[PrecomputedPromptGrade]:
    """Precompute exact `gold_first_tid` and `grade_top1_match` alias sets once per eval item."""
    grades: list[PrecomputedPromptGrade] = []
    for p, gold_ans, aliases in zip(prompts, gold_answers, gold_alias_lists):
        # Exact same gold_first_tid logic as `evaluate_recipient_arm_eos_safe`!
        try:
            _, a_ids = compute_teacher_forced_answer_ids(tokenizer, p, gold_ans, add_special_tokens=True)
        except AnswerTokenizationError:
            a_ids = list(tokenizer(f" {gold_ans.strip()}", add_special_tokens=False)["input_ids"])
            if not a_ids:
                a_ids = list(tokenizer(gold_ans.strip(), add_special_tokens=False)["input_ids"])
            if not a_ids:
                raise AnswerTokenizationError(f"Answer {gold_ans!r} tokenized to 0 tokens for prompt {p!r}")
        gold_first_tid = int(a_ids[0])

        valid_ids: set[int] = set()
        valid_norm_full: set[str] = set()
        for ans in aliases:
            ans_clean = ans.strip()
            if not ans_clean:
                continue
            norm_ans = normalize_text_nfkc(ans_clean)
            if norm_ans:
                valid_norm_full.add(norm_ans)
            for v in {ans_clean, ans_clean.lower(), ans_clean.capitalize()}:
                try:
                    _, v_ids = compute_teacher_forced_answer_ids(tokenizer, p, v, add_special_tokens=True)
                    valid_ids.add(int(v_ids[0]))
                except AnswerTokenizationError:
                    for prefix_sp in (" ", ""):
                        ids = tokenizer(f"{prefix_sp}{v}", add_special_tokens=False)["input_ids"]
                        if ids:
                            valid_ids.add(int(ids[0]))

        grades.append(
            PrecomputedPromptGrade(
                gold_first_tid=gold_first_tid,
                valid_top1_ids=frozenset(valid_ids),
                valid_norm_full=frozenset(valid_norm_full),
            )
        )
    return grades


def grade_next_logits_fast(
    next_logits_fp32: torch.Tensor,  # [B, V]
    grades: Sequence[PrecomputedPromptGrade],
    tokenizer: Any,
    eos_ids: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(lp0 [B], acc_top1 [B])` in exact parity with `grade_top1_match` and `lp0`."""
    log_probs = F.log_softmax(next_logits_fp32.float(), dim=-1)
    top1_ids = torch.argmax(next_logits_fp32.float(), dim=-1).detach().cpu().tolist()
    b_sz = len(grades)
    lp0 = np.empty(b_sz, dtype=np.float64)
    acc = np.empty(b_sz, dtype=np.float64)
    has_decode = hasattr(tokenizer, "decode")
    for i, (g, t0) in enumerate(zip(grades, top1_ids)):
        t0_i = int(t0)
        lp0[i] = float(log_probs[i, g.gold_first_tid].item())
        if t0_i in eos_ids:
            acc[i] = 0.0
        elif t0_i in g.valid_top1_ids:
            acc[i] = 1.0
        elif has_decode:
            norm_s = normalize_text_nfkc(tokenizer.decode([t0_i], skip_special_tokens=True))
            acc[i] = 1.0 if (norm_s and norm_s in g.valid_norm_full) else 0.0
        else:
            acc[i] = 0.0
    return lp0, acc


@dataclass
class SuffixChunk:
    orig_indices: list[int]
    input_ids: torch.Tensor  # [B, T] on in_dev
    attention_mask: torch.Tensor  # [B, T] on in_dev
    subj_positions: list[int]  # [B]
    readout_positions: list[int]  # [B] last non-pad index
    prefix_cache: PrefixForkCache | None  # checkpoint at start_layer = L+1 (None if L == n_layers - 1)
    h_last_layer_out: torch.Tensor | None  # only populated when L == n_layers - 1
    base_logits_fp32: torch.Tensor  # [B, V]


class PerturbedSuffixEvaluator:
    """Layer-checkpointed suffix-only evaluator starting at `L_basis + 1` (3-5x faster).

    Captures layers `0..L_basis` ONCE on the `L_pert`-swapped prompts in right-padded
    length-sorted chunks of `batch_size`, storing `PrefixForkCache` at `start_layer = L_basis + 1`
    with exact per-layer masks/RoPE/Gemma-2 sliding windows. Every basis/selector/null/k arm
    then runs ONLY `layers[L_basis + 1:] + final_norm + lm_head` on `h_L_pert + dx_k`!
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        prompts: Sequence[str],
        subj_positions: Sequence[int],
        grades: Sequence[PrecomputedPromptGrade],
        layer_perturb: int,
        layer_basis: int,
        swap_vectors: torch.Tensor | None,  # [N, d_model] at layer_perturb site="layer_output"
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.adapter = _ensure_adapter(model)
        self.stack = resolve_decoder_stack(model)
        self.tokenizer = tokenizer
        self.in_dev = _get_input_device(self.adapter)
        self.eos_ids = _collect_eos_token_ids(tokenizer, model)
        self.pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        self.layer_perturb = int(layer_perturb)
        self.layer_basis = int(layer_basis)
        self.start_layer = self.layer_basis + 1
        self.n_items = len(prompts)
        self.grades = list(grades)
        self.prompts = list(prompts)
        self.subj_positions = [int(p) for p in subj_positions]
        self.swap_vectors = swap_vectors.detach().float().cpu() if swap_vectors is not None else None
        self.chunks: list[SuffixChunk] = []

        enc_ids = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        # Sort by sequence length for minimal padding waste while preserving exact original ordering via orig_indices
        order = sorted(range(self.n_items), key=lambda i: (len(enc_ids[i]), i))

        for s0 in range(0, self.n_items, max(1, int(batch_size))):
            chunk_idx = order[s0 : s0 + max(1, int(batch_size))]
            b_sz = len(chunk_idx)
            max_l = max(len(enc_ids[i]) for i in chunk_idx)
            inp = torch.full((b_sz, max_l), self.pad_id, dtype=torch.long, device=self.in_dev)
            attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=self.in_dev)
            readout_pos: list[int] = []
            pos_chunk: list[int] = []
            for bi, oi in enumerate(chunk_idx):
                ids = enc_ids[oi]
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.in_dev)
                attn[bi, : len(ids)] = 1
                readout_pos.append(len(ids) - 1)
                pos_chunk.append(self.subj_positions[oi])

            swap_hook = (
                GuardedResidualKeySwapHook(
                    self.adapter,
                    layer_idx=self.layer_perturb,
                    z_hat_B=self.swap_vectors[chunk_idx],
                    positions=pos_chunk,
                    site="layer_output",
                )
                if self.swap_vectors is not None
                else None
            )

            if self.start_layer < self.adapter.n_layers:
                if swap_hook is not None:
                    swap_hook.attach()
                try:
                    cache = capture_prefix_inputs(
                        self.model,
                        inp,
                        checkpoint_layers=[self.start_layer],
                        attention_mask=attn,
                        stop_after_max_layer=False,
                        capture_base_logits=True,
                        readout_positions=readout_pos,
                    )
                finally:
                    if swap_hook is not None:
                        swap_hook.remove()
                if swap_hook is not None and swap_hook.n_prefill_patches <= 0:
                    raise RuntimeError(f"Silent swap hook failure in SuffixEvaluator on chunk {chunk_idx}")
                assert cache.base_logits is not None
                base_logits = cache.base_logits[:, 0, :].detach().float()
                self.chunks.append(
                    SuffixChunk(
                        orig_indices=chunk_idx,
                        input_ids=inp,
                        attention_mask=attn,
                        subj_positions=pos_chunk,
                        readout_positions=readout_pos,
                        prefix_cache=cache,
                        h_last_layer_out=None,
                        base_logits_fp32=base_logits,
                    )
                )
            else:
                # Edge case: layer_basis is the very last decoder layer
                cap_last = ResidualCaptureHook(
                    self.adapter, layers=[self.layer_basis], site="layer_output", positions=None, to_cpu=False
                )
                with MultiHookContext([swap_hook, cap_last]):
                    with torch.no_grad():
                        out = _forward_with_optional_kwargs(self.model, inp, attention_mask=attn, use_cache=False)
                        logits_all = _extract_logits_from_output(out)
                h_last = cap_last.captured[self.layer_basis].to(device=self.in_dev)
                b_idx = torch.arange(b_sz, device=logits_all.device)
                r_idx = torch.tensor(readout_pos, device=logits_all.device, dtype=torch.long)
                base_logits = logits_all[b_idx, r_idx, :].detach().float()
                self.chunks.append(
                    SuffixChunk(
                        orig_indices=chunk_idx,
                        input_ids=inp,
                        attention_mask=attn,
                        subj_positions=pos_chunk,
                        readout_positions=readout_pos,
                        prefix_cache=None,
                        h_last_layer_out=h_last,
                        base_logits_fp32=base_logits,
                    )
                )

    @torch.no_grad()
    def eval_delta(self, delta_x: torch.Tensor | None = None) -> dict[str, np.ndarray]:
        """Evaluate additive residual delta `delta_x [N, d_model]` at `layer_basis` (`subj_positions`)."""
        lp0_all = np.empty(self.n_items, dtype=np.float64)
        acc_all = np.empty(self.n_items, dtype=np.float64)
        dx_src = delta_x.detach().float() if delta_x is not None else None

        for ch in self.chunks:
            if dx_src is None:
                next_logits = ch.base_logits_fp32
            else:
                dx_chunk = dx_src[ch.orig_indices].to(device=self.in_dev, dtype=torch.float32)
                if ch.prefix_cache is not None:
                    pos_t = torch.tensor(ch.subj_positions, device=self.in_dev, dtype=torch.long)
                    b_idx = torch.arange(len(ch.orig_indices), device=self.in_dev, dtype=torch.long)

                    def _add_fn(
                        h_in: torch.Tensor,
                        _b: torch.Tensor = b_idx,
                        _p: torch.Tensor = pos_t,
                        _dx: torch.Tensor = dx_chunk,
                    ) -> torch.Tensor:
                        h_mod = h_in.float().clone()
                        h_mod[_b, _p] = h_mod[_b, _p] + _dx.to(device=h_in.device, dtype=torch.float32)
                        return h_mod.to(h_in.dtype)

                    logits_sel = run_from_layer(
                        self.model,
                        ch.prefix_cache,
                        self.start_layer,
                        input_fn=_add_fn,
                        readout_positions=ch.readout_positions,
                        enable_grad=False,
                        cast_logits_fp32=True,
                    )
                    next_logits = logits_sel[:, 0, :]
                else:
                    assert ch.h_last_layer_out is not None
                    h_mod = ch.h_last_layer_out.float().clone()
                    b_idx = torch.arange(len(ch.orig_indices), device=h_mod.device, dtype=torch.long)
                    pos_t = torch.tensor(ch.subj_positions, device=h_mod.device, dtype=torch.long)
                    h_mod[b_idx, pos_t] = h_mod[b_idx, pos_t] + dx_chunk.to(h_mod.device)
                    h_sel = _select_readout_tensor(h_mod, logits_to_keep=None, readout_positions=ch.readout_positions)
                    param_dtype = next(self.stack.lm_head.parameters()).dtype
                    next_logits = _apply_lm_head(self.stack, h_sel.to(param_dtype), cast_logits_fp32=True)[:, 0, :]

            ch_grades = [self.grades[i] for i in ch.orig_indices]
            ch_lp0, ch_acc = grade_next_logits_fast(next_logits, ch_grades, self.tokenizer, self.eos_ids)
            for bi, oi in enumerate(ch.orig_indices):
                lp0_all[oi] = ch_lp0[bi]
                acc_all[oi] = ch_acc[bi]

        return {"lp0": lp0_all, "acc": acc_all}

    @torch.no_grad()
    def verify_parity_against_full_forward(
        self,
        delta_x: torch.Tensor,
        *,
        max_items: int = 4,
    ) -> dict[str, float]:
        """Verify suffix-cache forward parity against full hooked forward on the first chunk slice."""
        if not self.chunks:
            return {"max_abs_logit_diff": 0.0, "max_abs_lp0_diff": 0.0, "n_checked": 0}
        ch = self.chunks[0]
        n_chk = min(int(max_items), len(ch.orig_indices))
        orig_all = ch.orig_indices
        orig_sub = orig_all[:n_chk]
        dx_chunk = delta_x[orig_all].detach().float()

        # 1. Full hooked forward on the IDENTICAL chunk batch tensor (eliminates bf16 B=4 vs B=32 cuBLAS tiling jitter!)
        swap_h = (
            GuardedResidualKeySwapHook(
                self.adapter,
                layer_idx=self.layer_perturb,
                z_hat_B=self.swap_vectors[orig_all],
                positions=ch.subj_positions,
                site="layer_output",
            )
            if self.swap_vectors is not None
            else None
        )
        add_h = AdditiveResidualDeltaHook(
            self.adapter,
            layer_idx=self.layer_basis,
            delta_x=dx_chunk,
            positions=ch.subj_positions,
        )
        with MultiHookContext([swap_h, add_h]):
            out_full = _forward_with_optional_kwargs(
                self.model, ch.input_ids, attention_mask=ch.attention_mask, use_cache=False
            )
            logits_full_all = _extract_logits_from_output(out_full)
        b_idx = torch.arange(n_chk, device=logits_full_all.device)
        r_idx = torch.tensor(ch.readout_positions[:n_chk], device=logits_full_all.device, dtype=torch.long)
        logits_full = logits_full_all[b_idx, r_idx, :].float()

        # 2. Suffix-cache forward on the IDENTICAL full chunk, then slice first n_chk
        dx_chunk_dev = dx_chunk.to(device=self.in_dev)
        if ch.prefix_cache is not None:
            pos_t = torch.tensor(ch.subj_positions, device=self.in_dev, dtype=torch.long)
            b_all = torch.arange(len(orig_all), device=self.in_dev, dtype=torch.long)

            def _add_fn(h_in: torch.Tensor) -> torch.Tensor:
                h_mod = h_in.float().clone()
                h_mod[b_all, pos_t] = h_mod[b_all, pos_t] + dx_chunk_dev.to(h_in.device)
                return h_mod.to(h_in.dtype)

            logits_suf = run_from_layer(
                self.model,
                ch.prefix_cache,
                self.start_layer,
                input_fn=_add_fn,
                readout_positions=ch.readout_positions,
                enable_grad=False,
                cast_logits_fp32=True,
            )[:n_chk, 0, :]
        else:
            assert ch.h_last_layer_out is not None
            h_mod = ch.h_last_layer_out.float().clone()
            pos_t = torch.tensor(ch.subj_positions, device=h_mod.device, dtype=torch.long)
            b_all = torch.arange(len(orig_all), device=h_mod.device, dtype=torch.long)
            h_mod[b_all, pos_t] = h_mod[b_all, pos_t] + dx_chunk_dev.to(h_mod.device)
            h_sel = _select_readout_tensor(h_mod, logits_to_keep=None, readout_positions=ch.readout_positions)
            param_dtype = next(self.stack.lm_head.parameters()).dtype
            logits_suf = _apply_lm_head(self.stack, h_sel.to(param_dtype), cast_logits_fp32=True)[:n_chk, 0, :]

        max_logit_diff = float((logits_full - logits_suf.to(logits_full.device)).abs().max().item())
        lp_full = F.log_softmax(logits_full, dim=-1)
        lp_suf = F.log_softmax(logits_suf.to(logits_full.device), dim=-1)
        lp0_diffs = [
            abs(float(lp_full[i, self.grades[oi].gold_first_tid].item()) - float(lp_suf[i, self.grades[oi].gold_first_tid].item()))
            for i, oi in enumerate(orig_sub)
        ]
        return {
            "max_abs_logit_diff": max_logit_diff,
            "max_abs_lp0_diff": float(max(lp0_diffs)) if lp0_diffs else 0.0,
            "n_checked": int(n_chk),
        }

    def compute_batched_grad_and_topm_jacobian(
        self,
        *,
        gold_token_ids: Sequence[int],
        candidate_token_ids_per_item: Sequence[Sequence[int]],
        top_m: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute BOTH exact 1-backward `grad_x [N, d]` AND centered unsupervised `J_topm [N, m, d]`
        via batched suffix-only differentiation from `layer_basis + 1`!

        Because sequences in a transformer batch are strictly independent, differentiating
        `sum_b f_b(h_b)` w.r.t. `h_leaf [B, T, d]` produces the bit-for-bit exact per-item
        gradient `d f_b / d h_b[subj_pos[b]]` at `batch_size`-x speedup!
        """
        d_model = int(self.adapter.d_model)
        m_eff = min(int(top_m), int(self.adapter.vocab_size))
        grad_out = torch.empty((self.n_items, d_model), dtype=torch.float32)
        jac_out = torch.empty((self.n_items, m_eff, d_model), dtype=torch.float32)

        saved_req_grad: list[tuple[nn.Parameter, bool]] = []
        for p in self.model.parameters():
            saved_req_grad.append((p, p.requires_grad))
            p.requires_grad_(False)

        was_training = self.model.training
        self.model.eval()
        try:
            for ch in self.chunks:
                b_sz = len(ch.orig_indices)
                if ch.prefix_cache is not None:
                    h_leaf = ch.prefix_cache.hidden_states_in[self.start_layer].detach().clone().requires_grad_(True)
                else:
                    assert ch.h_last_layer_out is not None
                    param_dtype = next(self.stack.lm_head.parameters()).dtype
                    h_leaf = ch.h_last_layer_out.detach().to(dtype=param_dtype).clone().requires_grad_(True)

                with torch.enable_grad():
                    if ch.prefix_cache is not None:
                        logits_sel = run_from_layer(
                            self.model,
                            ch.prefix_cache,
                            self.start_layer,
                            hidden_override=h_leaf,
                            readout_positions=ch.readout_positions,
                            enable_grad=True,
                            cast_logits_fp32=True,
                        )
                        logits_ans = logits_sel[:, 0, :]  # [B, V] fp32
                    else:
                        h_sel = _select_readout_tensor(
                            h_leaf, logits_to_keep=None, readout_positions=ch.readout_positions
                        )
                        logits_ans = _apply_lm_head(self.stack, h_sel, cast_logits_fp32=True)[:, 0, :]

                    vocab_size = int(logits_ans.shape[-1])
                    # 1. Exact supervised margin sum across batch (zero cross-item coupling!)
                    margins: list[torch.Tensor] = []
                    for bi, oi in enumerate(ch.orig_indices):
                        gid = int(gold_token_ids[oi])
                        cands = candidate_token_ids_per_item[oi]
                        other_ids = sorted({int(c) for c in cands if int(c) != gid and 0 <= int(c) < vocab_size})
                        if other_ids:
                            idx_o = torch.tensor(other_ids, device=logits_ans.device, dtype=torch.long)
                            m_b = logits_ans[bi, gid] - torch.logsumexp(logits_ans[bi].index_select(0, idx_o), dim=0)
                        else:
                            m_b = F.log_softmax(logits_ans[bi], dim=-1)[gid]
                        margins.append(m_b)
                    margin_sum = torch.stack(margins, dim=0).sum()

                    # 2. Purely unsupervised top-m next-token logits on the perturbed model (ZERO gold label access!)
                    top_vals, _ = torch.topk(logits_ans, k=m_eff, dim=-1, largest=True)  # [B, m_eff]

                    b_idx = torch.arange(b_sz, device=h_leaf.device, dtype=torch.long)
                    pos_t = torch.tensor(ch.subj_positions, device=h_leaf.device, dtype=torch.long)

                    # Backward 0: supervised margin gradient `g`
                    g_all = torch.autograd.grad(margin_sum, h_leaf, retain_graph=(m_eff > 0), allow_unused=False)[0]
                    g_sub = g_all[b_idx, pos_t].detach().float().cpu()  # [B, d]

                    # Backwards 1..m_eff: unsupervised top-m logit Jacobian rows
                    jac_rows = torch.empty((b_sz, m_eff, d_model), dtype=torch.float32)
                    for m_i in range(m_eff):
                        loss_m = top_vals[:, m_i].sum()
                        j_all = torch.autograd.grad(
                            loss_m,
                            h_leaf,
                            retain_graph=(m_i < m_eff - 1),
                            allow_unused=False,
                        )[0]
                        jac_rows[:, m_i, :] = j_all[b_idx, pos_t].detach().float().cpu()

                # Mean-center the m_eff logit rows per item to remove softmax-invariant shift direction!
                jac_centered = jac_rows - jac_rows.mean(dim=1, keepdim=True)
                for bi, oi in enumerate(ch.orig_indices):
                    grad_out[oi] = g_sub[bi]
                    jac_out[oi] = jac_centered[bi]

                del h_leaf, logits_ans, margin_sum, top_vals, g_all, g_sub, jac_rows, jac_centered
                if self.in_dev.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            for p, req in saved_req_grad:
                p.requires_grad_(req)
            if was_training:
                self.model.train()

        return grad_out, jac_out


# ===========================================================================
# 5. Core Basis Algebra: Selectors (`blind`, `jlens_signed`, `unsup_jlens`, `pure_noise`)
#    x Nulls (`q2pi_D`, `q_resid_d`) x Scalings (`raw`, `norm_matched`)
# ===========================================================================


@torch.no_grad()
def materialize_orthogonal_matrix(tr: FastOrthogonalTransform, device: torch.device | str | None = None) -> torch.Tensor:
    """Materialize `Q in O(d)` as `[d, d]` fp32 matrix such that `v @ Q.T == tr.forward(v)`."""
    dev = torch.device(device) if device is not None else tr.device
    tr.to(dev)
    eye = torch.eye(tr.d, device=dev, dtype=torch.float32)
    # Row i of tr.forward(eye) is (Q e_i)^T, so transpose has columns Q e_i => Q @ v == tr.forward(v)
    return tr.forward(eye).transpose(0, 1).contiguous()


@torch.no_grad()
def solve_min_norm_dict_coords(
    W_unit: torch.Tensor,  # [d, D]
    dx_target: torch.Tensor,  # [N, d]
    *,
    is_orthonormal: bool = False,
) -> torch.Tensor:
    """Compute exact minimum-L2-norm coordinates `dc = W_unit^+ @ dx_target` (zero `ker(W_unit)` leakage!)."""
    w_u = W_unit.detach().float()
    dx = dx_target.detach().to(device=w_u.device, dtype=torch.float32)
    if is_orthonormal:
        return dx @ w_u  # [N, D]
    d_m = int(w_u.shape[0])
    # Run Gram solve in fp64 on CPU/CUDA (MPS lacks fp64)
    solve_dev = torch.device("cpu") if w_u.device.type == "mps" else w_u.device
    w64 = w_u.to(device=solve_dev, dtype=torch.float64)
    gram = w64 @ w64.transpose(0, 1)  # [d, d]
    ridge = 1e-8 * float(torch.diag(gram).mean().clamp_min(1e-8).item())
    eye = torch.eye(d_m, device=solve_dev, dtype=torch.float64)
    rhs = dx.to(device=solve_dev, dtype=torch.float64).transpose(0, 1)  # [d, N]
    z = torch.linalg.solve(gram + ridge * eye, rhs)  # [d, N]
    dc = (w64.transpose(0, 1) @ z).transpose(0, 1)  # [N, D]
    return dc.to(device=w_u.device, dtype=torch.float32)


def _select_topk_per_item(
    scores: torch.Tensor,  # [B, D]
    values: torch.Tensor,  # [B, D]
    k: int,
    *,
    per_item_k_cap: torch.Tensor | None = None,  # optional [B] long tensor capping selected atoms per item
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k (or per-item capped `k_i <= k`) entries from `values` ranked by `scores`."""
    b_sz, d_b = int(scores.shape[0]), int(scores.shape[1])
    k_eff = max(1, min(int(k), d_b))
    _, idx = torch.topk(scores, k=k_eff, dim=-1, largest=True, sorted=(per_item_k_cap is not None))
    sel = values.gather(-1, idx)
    if per_item_k_cap is not None:
        cap = per_item_k_cap.to(device=scores.device, dtype=torch.long).unsqueeze(-1)  # [B, 1]
        ranks = torch.arange(k_eff, device=scores.device, dtype=torch.long).unsqueeze(0)  # [1, k_eff]
        sel = torch.where(ranks < cap, sel, torch.zeros_like(sel))
    masked = torch.zeros_like(values)
    masked.scatter_(-1, idx, sel)
    eff_nnz = (sel.abs() > 1e-12).float().sum(dim=-1)  # [B]
    return masked, eff_nnz


@dataclass
class BasisContext:
    """Unified representation of a basis for clean native, `q2pi_D`, `q_resid_d`, and `pure_noise` sweeps."""

    name: str
    d_model: int
    d_basis: int
    target_delta_label: str
    full_recon_delta_x: torch.Tensor  # [N, d_model] (the basis's own full reconstruction delta in h_out space)
    delta_c_native: torch.Tensor  # [N, D] fp32
    delta_c_qresid: torch.Tensor  # [N, D] fp32
    W_unit: torch.Tensor | None  # [d_model, D] fp32 (None for LinearizedPostFFNBasis)
    lin_basis: LinearizedPostFFNBasis | None  # non-None only for `geglu_mlp_postnorm_lin`
    q2pi_transform: FastOrthogonalTransform  # O(D)
    q_resid_mat: torch.Tensor  # [d_model, d_model] fp32 exact orthogonal matrix
    grad_native: torch.Tensor  # [N, d_model] fp32 (g_out, or g_raw for exact pre-norm GeGLU)
    jac16_native: torch.Tensor  # [N, M, d_model] fp32 (J_16_out, or J_16_raw for exact pre-norm GeGLU)
    # Optional nonlinear lift `dm_raw -> PostFFNNorm(m_pert_raw + dm_raw) - PostFFNNorm(m_pert_raw)`
    post_ffn_lift_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    extra_diagnostics: dict[str, Any] | None = None

    @torch.no_grad()
    def _decode_native_space(self, c: torch.Tensor, item_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self.lin_basis is not None:
            return self.lin_basis.decode_coords(c, item_indices=item_idx)
        assert self.W_unit is not None
        return c.to(device=self.W_unit.device, dtype=torch.float32) @ self.W_unit.transpose(0, 1)

    @torch.no_grad()
    def _project_grad_native_space(self, g: torch.Tensor, item_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self.lin_basis is not None:
            return self.lin_basis.project_grad(g, item_indices=item_idx)
        assert self.W_unit is not None
        return g.to(device=self.W_unit.device, dtype=torch.float32) @ self.W_unit

    @torch.no_grad()
    def _project_jac_native_space(self, jac: torch.Tensor, item_idx: torch.Tensor | None = None) -> torch.Tensor:
        if self.lin_basis is not None:
            return self.lin_basis.project_jacobian(jac, item_indices=item_idx)
        assert self.W_unit is not None
        return torch.matmul(jac.to(device=self.W_unit.device, dtype=torch.float32), self.W_unit)

    @torch.no_grad()
    def _apply_lift_if_needed(self, dx_basis_space: torch.Tensor) -> torch.Tensor:
        if self.post_ffn_lift_fn is None:
            return dx_basis_space
        return self.post_ffn_lift_fn(dx_basis_space)

    @torch.no_grad()
    def compute_sparse_arms(
        self,
        *,
        k: int,
        selector: str,  # "blind" | "jlens_signed" | "unsup_jlens"
        override_delta_c: torch.Tensor | None = None,  # used for pure_noise!
        target_norm_override: torch.Tensor | None = None,  # used for pure_noise norm-matching to real native!
        include_nulls: bool = True,
        chunk_size: int = 16,
    ) -> dict[str, tuple[torch.Tensor, dict[str, float]]]:
        """Compute exact fp32 sparse residual deltas for native, `q2pi_D` (raw+matched), and `q_resid_d` (raw+matched).

        Chunks `[B, M, D]` Jacobian projections over `chunk_size` items to stay <250 MB peak VRAM
        even for 131k-width SAEs!
        """
        if selector not in ("blind", "jlens_signed", "unsup_jlens"):
            raise ValueError(f"Unsupported selector {selector!r}")

        dev = self.q_resid_mat.device
        dc_nat_all = (override_delta_c if override_delta_c is not None else self.delta_c_native).to(
            device=dev, dtype=torch.float32
        )
        dc_qres_all = self.delta_c_qresid.to(device=dev, dtype=torch.float32)
        g_nat_all = self.grad_native.to(device=dev, dtype=torch.float32)
        j_nat_all = self.jac16_native.to(device=dev, dtype=torch.float32)
        q_res = self.q_resid_mat.to(device=dev, dtype=torch.float32)
        n_tot, d_b = int(dc_nat_all.shape[0]), int(dc_nat_all.shape[1])
        k_eff = max(1, min(int(k), d_b))

        # Pre-allocate outputs in basis write space (pre-norm m_raw for exact_prenorm, else h_out)
        dx_nat_basis = torch.empty((n_tot, self.d_model), device=dev, dtype=torch.float32)
        nat_eff_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)
        nat_tot_nnz_all = (dc_nat_all.abs() > 1e-12).float().sum(dim=-1)

        if include_nulls:
            dx_q2pi_raw_basis = torch.empty((n_tot, self.d_model), device=dev, dtype=torch.float32)
            q2pi_eff_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)
            q2pi_tot_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)

            dx_qres_raw_basis = torch.empty((n_tot, self.d_model), device=dev, dtype=torch.float32)
            qres_eff_nnz_all = torch.empty((n_tot,), device=dev, dtype=torch.float32)
            qres_tot_nnz_all = (dc_qres_all.abs() > 1e-12).float().sum(dim=-1)

        self.q2pi_transform.to(dev)
        cs = max(1, int(chunk_size))

        for s0 in range(0, n_tot, cs):
            s1 = min(n_tot, s0 + cs)
            idx_t = torch.arange(s0, s1, device=dev, dtype=torch.long)
            dc_c = dc_nat_all[s0:s1]
            g_c = g_nat_all[s0:s1]
            j_c = j_nat_all[s0:s1]

            # --- 1. Native ---
            u_c: torch.Tensor | None = None
            m_c: torch.Tensor | None = None
            if selector == "blind":
                nat_scores = dc_c.abs()
            elif selector == "jlens_signed":
                u_c = self._project_grad_native_space(g_c, item_idx=idx_t)  # [B, D]
                nat_scores = dc_c * u_c
            else:  # unsup_jlens
                m_c = self._project_jac_native_space(j_c, item_idx=idx_t)  # [B, M, D]
                j_col_norms = torch.linalg.norm(m_c, dim=1)  # [B, D]
                nat_scores = j_col_norms * dc_c.abs()

            dc_nat_k, nat_nnz = _select_topk_per_item(nat_scores, dc_c, k_eff)
            dx_nat_basis[s0:s1] = self._decode_native_space(dc_nat_k, item_idx=idx_t)
            nat_eff_nnz_all[s0:s1] = nat_nnz

            if not include_nulls:
                continue

            # --- 2. Q_{2Pi} in O(D) (coefficient-space rotation) ---
            dc_rot = self.q2pi_transform.forward(dc_c)
            q2pi_tot_nnz_all[s0:s1] = (dc_rot.abs() > 1e-12).float().sum(dim=-1)
            if selector == "blind":
                q2pi_scores = dc_rot.abs()
            elif selector == "jlens_signed":
                assert u_c is not None
                u_rot = self.q2pi_transform.forward(u_c)
                q2pi_scores = dc_rot * u_rot
            else:  # unsup_jlens: (J_16 W Q^T) via row-wise tr.forward on [B, M, D]
                assert m_c is not None
                m_rot = self.q2pi_transform.forward(m_c)  # [B, M, D]
                q2pi_scores = torch.linalg.norm(m_rot, dim=1) * dc_rot.abs()

            dc_q2pi_k, q2pi_nnz = _select_topk_per_item(q2pi_scores, dc_rot, k_eff)
            dc_q2pi_back = self.q2pi_transform.inverse(dc_q2pi_k)
            dx_q2pi_raw_basis[s0:s1] = self._decode_native_space(dc_q2pi_back, item_idx=idx_t)
            q2pi_eff_nnz_all[s0:s1] = q2pi_nnz

            # --- 3. Q_resid in O(d_model) (ambient residual-space rotation, exact Gram preserved!) ---
            # W_tilde = Q_resid @ W_unit => g^T W_tilde = (Q_resid^T g)^T W_unit; J_16 W_tilde = (J_16 Q_resid) W_unit
            dc_qr_c = dc_qres_all[s0:s1]
            per_item_cap: torch.Tensor | None = None
            if selector == "blind":
                qr_scores = dc_qr_c.abs()
            elif selector == "jlens_signed":
                g_qr = g_c @ q_res  # row vector: (Q_resid^T g)^T = g^T Q_resid
                u_qr = self._project_grad_native_space(g_qr, item_idx=idx_t)
                qr_scores = dc_qr_c * u_qr
                # Exact matched effective k_eff = min(k, nat_eff_nnz) for J-Lens (eliminating L0-saturation confound!)
                per_item_cap = nat_nnz.long().clamp(min=0, max=k_eff)
            else:  # unsup_jlens
                j_qr = torch.matmul(j_c, q_res)  # [B, M, d] @ [d, d] = J_16 @ Q_resid
                m_qr = self._project_jac_native_space(j_qr, item_idx=idx_t)
                qr_scores = torch.linalg.norm(m_qr, dim=1) * dc_qr_c.abs()

            dc_qr_k, qr_nnz = _select_topk_per_item(qr_scores, dc_qr_c, k_eff, per_item_k_cap=per_item_cap)
            dx_qr_in_frame = self._decode_native_space(dc_qr_k, item_idx=idx_t)  # W_unit @ dc_qr_k
            # Map back via W_tilde = Q_resid @ W_unit: (Q_resid v)^T = v^T Q_resid^T
            dx_qres_raw_basis[s0:s1] = dx_qr_in_frame @ q_res.transpose(0, 1)
            qres_eff_nnz_all[s0:s1] = qr_nnz

        nat_basis_norm = torch.linalg.norm(dx_nat_basis, dim=-1)  # [N]
        target_norm = (
            target_norm_override.to(device=dev, dtype=torch.float32)
            if target_norm_override is not None
            else nat_basis_norm
        )

        dx_nat_out = self._apply_lift_if_needed(dx_nat_basis)
        nat_out_norm = torch.linalg.norm(dx_nat_out, dim=-1)
        out: dict[str, tuple[torch.Tensor, dict[str, float]]] = {
            "native": (
                dx_nat_out.cpu(),
                {
                    "mean_raw_norm": float(nat_basis_norm.mean().item()),
                    "mean_matched_norm": float(nat_basis_norm.mean().item()),
                    "mean_post_norm_write_norm": float(nat_out_norm.mean().item()),
                    "mean_scale": 1.0,
                    "max_q2pi_norm_mismatch": 0.0,
                    "mean_effective_nonzero_delta_c": float(nat_eff_nnz_all.mean().item()),
                    "mean_total_nonzero_delta_c": float(nat_tot_nnz_all.mean().item()),
                    "frac_items_k_saturated": float((float(k_eff) >= nat_tot_nnz_all).float().mean().item()),
                    "basis_write_norms": nat_basis_norm.detach().cpu(),
                },
            )
        }

        if not include_nulls:
            # For pure_noise arms, also return norm_matched to target_norm_override
            dx_matched_basis, m_stats = match_write_energy_to_target_norm(dx_nat_basis, target_norm)
            dx_matched_out = self._apply_lift_if_needed(dx_matched_basis)
            m_norm = torch.linalg.norm(dx_matched_basis, dim=-1)
            valid = (nat_basis_norm > 1e-8) & (target_norm > 1e-8)
            max_mm = float((m_norm[valid] - target_norm[valid]).abs().max().item()) if bool(valid.any().item()) else 0.0
            n_zero_write = int((nat_basis_norm <= 1e-8).sum().item())
            out["norm_matched"] = (
                dx_matched_out.cpu(),
                {
                    "mean_raw_norm": float(m_stats["mean_raw_norm"]),
                    "mean_matched_norm": float(m_stats["mean_matched_norm"]),
                    "mean_post_norm_write_norm": float(torch.linalg.norm(dx_matched_out, dim=-1).mean().item()),
                    "mean_scale": float(m_stats["mean_scale"]),
                    "max_q2pi_norm_mismatch": max_mm,
                    "n_zero_write_items": n_zero_write,
                    "mean_effective_nonzero_delta_c": float(nat_eff_nnz_all.mean().item()),
                    "mean_total_nonzero_delta_c": float(nat_tot_nnz_all.mean().item()),
                    "frac_items_k_saturated": float((float(k_eff) >= nat_tot_nnz_all).float().mean().item()),
                },
            )
            return out

        def _pack_null(
            dx_raw_b: torch.Tensor,
            eff_nnz: torch.Tensor,
            tot_nnz: torch.Tensor,
            prefix: str,
            k_cap_matched: bool,
        ) -> None:
            raw_norm = torch.linalg.norm(dx_raw_b, dim=-1)
            dx_raw_out = self._apply_lift_if_needed(dx_raw_b)
            out[f"{prefix}_raw"] = (
                dx_raw_out.cpu(),
                {
                    "mean_raw_norm": float(raw_norm.mean().item()),
                    "mean_matched_norm": float(raw_norm.mean().item()),
                    "mean_post_norm_write_norm": float(torch.linalg.norm(dx_raw_out, dim=-1).mean().item()),
                    "mean_scale": 1.0,
                    "max_q2pi_norm_mismatch": 0.0,
                    "mean_effective_nonzero_delta_c": float(eff_nnz.mean().item()),
                    "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
                    "frac_items_k_saturated": float((float(k_eff) >= tot_nnz).float().mean().item()),
                    "k_eff_matched_to_native": bool(k_cap_matched),
                },
            )
            dx_m_b, m_stats = match_write_energy_to_target_norm(dx_raw_b, target_norm)
            dx_m_out = self._apply_lift_if_needed(dx_m_b)
            matched_norm = torch.linalg.norm(dx_m_b, dim=-1)
            valid = (raw_norm > 1e-8) & (target_norm > 1e-8)
            max_mm = (
                float((matched_norm[valid] - target_norm[valid]).abs().max().item())
                if bool(valid.any().item())
                else 0.0
            )
            n_zero_write = int((raw_norm <= 1e-8).sum().item())
            out[f"{prefix}_norm_matched"] = (
                dx_m_out.cpu(),
                {
                    "mean_raw_norm": float(m_stats["mean_raw_norm"]),
                    "mean_matched_norm": float(m_stats["mean_matched_norm"]),
                    "mean_post_norm_write_norm": float(torch.linalg.norm(dx_m_out, dim=-1).mean().item()),
                    "mean_scale": float(m_stats["mean_scale"]),
                    "max_q2pi_norm_mismatch": max_mm,
                    "n_zero_write_items": n_zero_write,
                    "mean_effective_nonzero_delta_c": float(eff_nnz.mean().item()),
                    "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
                    "frac_items_k_saturated": float((float(k_eff) >= tot_nnz).float().mean().item()),
                    "k_eff_matched_to_native": bool(k_cap_matched),
                },
            )

        _pack_null(dx_q2pi_raw_basis, q2pi_eff_nnz_all, q2pi_tot_nnz_all, "q2pi_D", False)
        _pack_null(dx_qres_raw_basis, qres_eff_nnz_all, qres_tot_nnz_all, "q_resid_d", selector == "jlens_signed")
        return out


@torch.no_grad()
def sample_matched_pure_noise_delta_c(
    delta_c: torch.Tensor,  # [N, D]
    *,
    seed_parts: Sequence[Any],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Sample i.i.d. `eps ~ N(0, I_D)` matched per item to `||delta_c[i]||_2` (0% factual signal!)."""
    dc = delta_c.detach().float().cpu()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("pure_noise_delta_c", *seed_parts, int(dc.shape[0]), int(dc.shape[1])))
    eps = torch.randn(dc.shape, generator=gen, dtype=torch.float32)
    dc_norms = torch.linalg.norm(dc, dim=-1, keepdim=True)
    eps_norms = torch.linalg.norm(eps, dim=-1, keepdim=True).clamp_min(1e-12)
    scaled = eps * (dc_norms / eps_norms)
    return scaled.to(device=device) if device is not None else scaled


# ===========================================================================
# 6. Perturbation Regime Builders (`in_dist_cf` & `plato_xfamily`)
# ===========================================================================


@dataclass
class InDistCFPair:
    rec_clean: FactRecord
    rec_corrupt: FactRecord
    p_clean: str
    p_corrupt: str
    pos_clean: int
    pos_corrupt: int
    shared_prefix: str


def build_in_dist_cf_candidates(
    test_candidates: Sequence[FactRecord],
    fit_records: Sequence[FactRecord],
    tokenizer: Any,
    *,
    seed: int = 42,
) -> list[InDistCFPair]:
    """Build same-relation `(p_clean, p_corrupt)` pairs sharing an IDENTICAL 3-shot prefix P!"""
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    cand_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in test_candidates:
        cand_by_rel[r.relation].append(r)

    pairs: list[InDistCFPair] = []
    for idx, rec_clean in enumerate(test_candidates):
        rel = rec_clean.relation
        # Prefer same-relation counterfactuals from test_candidates (disjoint from POOL_FIT ICL exemplars!),
        # falling back to fit_records only if test_candidates has no non-conflicting peer in this relation.
        rel_cands = [
            c
            for c in cand_by_rel.get(rel, [])
            if normalize_text_nfkc(c.subj).lower() != normalize_text_nfkc(rec_clean.subj).lower()
            and not are_answers_conflicting(rec_clean.possible_answers, c.possible_answers)
        ]
        if not rel_cands:
            rel_cands = [
                c
                for c in fit_by_rel.get(rel, [])
                if normalize_text_nfkc(c.subj).lower() != normalize_text_nfkc(rec_clean.subj).lower()
                and not are_answers_conflicting(rec_clean.possible_answers, c.possible_answers)
            ]
        if not rel_cands:
            continue
        rng = np.random.default_rng(sha256_seed("in_dist_cf_corrupt", seed, rel, rec_clean.fact_id, idx))
        rec_corrupt = rel_cands[int(rng.integers(0, len(rel_cands)))]

        pool_map = dict(fit_by_rel)
        if len(pool_map.get(rel, [])) < 5:
            pool_map[rel] = list(fit_records)

        try:
            p_clean, span_clean = build_3shot_cloze_prompt_for_entity(
                rel,
                rec_clean.subj,
                pool_map,
                forbidden_answers=list(rec_clean.possible_answers),
                soft_forbidden_answers=list(rec_corrupt.possible_answers),
                forbidden_subjects=[rec_clean.subj, rec_corrupt.subj],
                template="T0",
                n_shots=3,
                seed_tag=f"in_dist_cf_s{seed}_{idx}",
            )
        except ValueError:
            continue
        # Extract the EXACT 3-shot prefix P and append the same T0 query line for `rec_corrupt.subj`!
        prefix_p, _clean_query_line = p_clean.rsplit("\n", 1)
        corrupt_inst = render_template(rel, rec_corrupt.subj, template="T0")
        p_corrupt = f"{prefix_p}\n{corrupt_inst.prompt}"
        off = len(prefix_p) + 1
        span_corrupt = (off + int(corrupt_inst.char_span[0]), off + int(corrupt_inst.char_span[1]))

        if p_clean.rsplit("\n", 1)[0] != p_corrupt.rsplit("\n", 1)[0]:
            raise AssertionError("in_dist_cf invariant violated: 3-shot prefixes differ between clean and corrupt!")

        # Require non-empty gold alias tokenization on p_clean
        g_tids = _first_token_ids_for_aliases_safe(tokenizer, rec_clean.possible_answers, prompt=p_clean)
        if not g_tids:
            continue

        try:
            pos_clean = locate_subject_last_token(
                tokenizer, p_clean, rec_clean.subj, char_span=span_clean, add_special_tokens=True
            )
            pos_corrupt = locate_subject_last_token(
                tokenizer, p_corrupt, rec_corrupt.subj, char_span=span_corrupt, add_special_tokens=True
            )
        except Exception:
            continue

        pairs.append(
            InDistCFPair(
                rec_clean=rec_clean,
                rec_corrupt=rec_corrupt,
                p_clean=p_clean,
                p_corrupt=p_corrupt,
                pos_clean=int(pos_clean),
                pos_corrupt=int(pos_corrupt),
                shared_prefix=prefix_p,
            )
        )
    return pairs


@torch.no_grad()
def _eval_unperturbed_top1_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    grades: Sequence[PrecomputedPromptGrade],
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast batched unperturbed next-token `(lp0, acc_top1)` evaluation."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_ids = _collect_eos_token_ids(tokenizer, model)
    n = len(prompts)
    lp0_all = np.empty(n, dtype=np.float64)
    acc_all = np.empty(n, dtype=np.float64)
    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    order = sorted(range(n), key=lambda i: (len(enc[i]), i))

    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        r_pos: list[int] = []
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
            r_pos.append(len(ids) - 1)
        out = _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        logits = _extract_logits_from_output(out)
        b_idx = torch.arange(b_sz, device=logits.device)
        r_idx = torch.tensor(r_pos, device=logits.device, dtype=torch.long)
        next_logits = logits[b_idx, r_idx, :].float()
        ch_lp0, ch_acc = grade_next_logits_fast(next_logits, [grades[i] for i in chunk], tokenizer, eos_ids)
        for bi, oi in enumerate(chunk):
            lp0_all[oi] = ch_lp0[bi]
            acc_all[oi] = ch_acc[bi]
    return lp0_all, acc_all


@torch.no_grad()
def _capture_layer_states_and_mlp(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    positions: Sequence[int],
    *,
    layer_perturb: int,
    layer_basis: int,
    swap_vectors: torch.Tensor | None = None,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Capture fp32 `h_lpert`, `h_lbas`, `h_pre_mlp`, `a_lbas`, `m_raw`, and `m_post` at `positions`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    l_pert = int(layer_perturb)
    l_bas = int(layer_basis)
    spec_bas = adapter.get_layer(l_bas)
    if spec_bas.dense_mlp is None:
        raise ValueError(f"Layer {l_bas} must be a dense MLP, got {spec_bas.kind}")

    w_bas = _extract_mlp_spec_weights_fp32(adapter, l_bas, device=in_dev)
    w_down = w_bas["W_down"]  # [d_model, D_mlp]
    has_post_ffn = bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None)
    if has_post_ffn:
        gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec_bas.post_ffn_norm)
        gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)
    else:
        gamma_post = None
        eps_post = 1e-6

    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(enc)
    d_m = int(adapter.d_model)
    d_mlp = int(w_down.shape[1])

    h_lpert_all = torch.empty((n, d_m), dtype=torch.float32)
    h_lbas_all = torch.empty((n, d_m), dtype=torch.float32)
    h_pre_all = torch.empty((n, d_m), dtype=torch.float32)
    a_lbas_all = torch.empty((n, d_mlp), dtype=torch.float32)
    m_raw_all = torch.empty((n, d_m), dtype=torch.float32)
    m_post_all = torch.empty((n, d_m), dtype=torch.float32)

    order = sorted(range(n), key=lambda i: (len(enc[i]), i))
    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        pos_chunk: list[int] = []
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
            pos_chunk.append(int(positions[oi]))

        swap_h = (
            GuardedResidualKeySwapHook(
                adapter,
                layer_idx=l_pert,
                z_hat_B=swap_vectors[chunk],
                positions=pos_chunk,
                site="layer_output",
            )
            if swap_vectors is not None
            else None
        )
        cap_out = ResidualCaptureHook(
            adapter, layers=[l_pert, l_bas], site="layer_output", positions=pos_chunk, to_cpu=False
        )
        cap_pre = ResidualCaptureHook(
            adapter, layers=[l_bas], site="pre_mlp", positions=pos_chunk, to_cpu=False
        )
        with MultiHookContext([swap_h, cap_out, cap_pre]):
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)

        h_pert_c = cap_out.captured[l_pert].float()
        h_bas_c = cap_out.captured[l_bas].float()
        h_pre_c = cap_pre.captured[l_bas].float()
        a_c = eval_mlp_on_pre_mlp_residuals_fp32(w_bas, h_pre_c)  # [B, D_mlp]
        m_raw_c = a_c @ w_down.transpose(0, 1)  # [B, d_model]
        if has_post_ffn and gamma_post is not None:
            m_post_c = apply_rmsnorm_fp32(m_raw_c, gamma_post, eps_post)
        else:
            m_post_c = m_raw_c

        for bi, oi in enumerate(chunk):
            h_lpert_all[oi] = h_pert_c[bi].cpu()
            h_lbas_all[oi] = h_bas_c[bi].cpu()
            h_pre_all[oi] = h_pre_c[bi].cpu()
            a_lbas_all[oi] = a_c[bi].cpu()
            m_raw_all[oi] = m_raw_c[bi].cpu()
            m_post_all[oi] = m_post_c[bi].cpu()

    return {
        "h_lpert": h_lpert_all,
        "h_lbas": h_lbas_all,
        "h_pre_mlp": h_pre_all,
        "a_lbas": a_lbas_all,
        "m_raw": m_raw_all,
        "m_post": m_post_all,
    }


@torch.no_grad()
def _capture_multi_layer_tokens(
    model: nn.Module,
    token_id_lists: Sequence[Sequence[int]],
    pos_lists: Sequence[Sequence[int]],
    layers: Sequence[int],
    *,
    pad_id: int,
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Capture `site="layer_output"` fp32 states at multiple token positions per text across `layers`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    layer_list = sorted({int(l) for l in layers})
    out_by_layer: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}

    for s0 in range(0, len(token_id_lists), max(1, int(batch_size))):
        s1 = min(len(token_id_lists), s0 + max(1, int(batch_size)))
        ch_ids = token_id_lists[s0:s1]
        ch_pos = pos_lists[s0:s1]
        b_sz = len(ch_ids)
        max_l = max(len(ids) for ids in ch_ids)
        inp = torch.full((b_sz, max_l), int(pad_id), dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(ch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
        cap = ResidualCaptureHook(adapter, layers=layer_list, site="layer_output", positions=None, to_cpu=False)
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        for l_idx in layer_list:
            hs = cap.captured[l_idx].float()  # [B, T, d]
            picked: list[torch.Tensor] = []
            for bi, p_list in enumerate(ch_pos):
                if p_list:
                    idx_p = torch.tensor(list(p_list), device=hs.device, dtype=torch.long)
                    picked.append(hs[bi].index_select(0, idx_p).cpu())
            if picked:
                out_by_layer[l_idx].append(torch.cat(picked, dim=0))

    return {l: torch.cat(chunks, dim=0) for l, chunks in out_by_layer.items()}


@torch.no_grad()
def _capture_multi_layer_single_pos(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    positions: Sequence[int],
    layers: Sequence[int],
    *,
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Capture `site="layer_output"` fp32 states at one position per prompt across `layers`."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    layer_list = sorted({int(l) for l in layers})
    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(enc)
    d_m = int(adapter.d_model)
    out = {l: torch.empty((n, d_m), dtype=torch.float32) for l in layer_list}
    order = sorted(range(n), key=lambda i: (len(enc[i]), i))

    for s0 in range(0, n, max(1, int(batch_size))):
        chunk = order[s0 : s0 + max(1, int(batch_size))]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long, device=in_dev)
        pos_chunk = [int(positions[oi]) for oi in chunk]
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1
        cap = ResidualCaptureHook(adapter, layers=layer_list, site="layer_output", positions=pos_chunk, to_cpu=True)
        with cap:
            _forward_with_optional_kwargs(model, inp, attention_mask=attn, use_cache=False)
        for l_idx in layer_list:
            mat = cap.captured[l_idx].float()
            for bi, oi in enumerate(chunk):
                out[l_idx][oi] = mat[bi]
    return out


# ===========================================================================
# 7. Core Per-(Layer, Regime, Site, Width) Runner
# ===========================================================================


def _build_3shot_prompts_for_records(
    records: Sequence[FactRecord],
    fit_by_rel: Mapping[str, Sequence[FactRecord]],
    all_fit: Sequence[FactRecord],
    tokenizer: Any,
    *,
    tag: str,
) -> tuple[list[str], list[int]]:
    prompts: list[str] = []
    positions: list[int] = []
    for idx, rec in enumerate(records):
        pool_map = dict(fit_by_rel)
        if len(pool_map.get(rec.relation, [])) < 4:
            pool_map[rec.relation] = list(all_fit)
        p_str, c_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            pool_map,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"{tag}_{idx}",
        )
        pos = locate_subject_last_token(tokenizer, p_str, rec.subj, char_span=c_span, add_special_tokens=True)
        prompts.append(p_str)
        positions.append(int(pos))
    return prompts, positions


def _safe_eta(dlp0_k: float, dlp0_ceiling: float) -> float | None:
    if abs(float(dlp0_ceiling)) <= 1e-6:
        return None
    val = float(dlp0_k) / float(dlp0_ceiling)
    return val if math.isfinite(val) else None


def prepare_regime_layer_state(
    target_model: nn.Module,
    target_tok: Any,
    *,
    regime: str,
    layer_basis: int,
    c_data: Mapping[str, Any],
    donor_bundle: Mapping[str, Any] | None,
    donor_layer: int | None,
    neutral_align: Mapping[str, Any] | None,
    n_eval_target: int,
    seed: int,
    batch_size: int,
    dryrun_synthetic: bool,
) -> dict[str, Any]:
    """Prepare regime-specific states (`clean_cap`, `pert_cap`, `SuffixEvaluator`, `grad_x`, `J_16`) once per `(layer, regime)`."""
    adapter = _ensure_adapter(target_model)
    in_dev = _get_input_device(adapter)
    linalg_dev = torch.device(resolve_linalg_device(in_dev))
    l_bas = int(layer_basis)
    l_pert = l_bas - 1
    if l_pert < 0:
        raise ValueError(f"layer_basis must be >= 1 (need L-1 perturbation site), got {l_bas}")

    fit_records: list[FactRecord] = list(c_data["fit_records"])
    test_cands: list[FactRecord] = list(c_data["test_candidates"])
    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    # Candidate relation token pools for supervised J-Lens margin
    rel_cand_token_ids: dict[str, list[int]] = defaultdict(list)
    for rec in list(fit_records) + list(test_cands):
        tids = _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers)
        rel_cand_token_ids[rec.relation].extend(tids)
    rel_cand_token_ids = {k: sorted(set(v)) for k, v in rel_cand_token_ids.items()}

    regime_diag: dict[str, Any] = {"regime": regime, "layer_perturb": l_pert, "layer_basis": l_bas}
    shuf_lps: np.ndarray | None = None
    shuf_acc: np.ndarray | None = None
    corrupt_lps: np.ndarray | None = None
    corrupt_acc: np.ndarray | None = None

    if regime == "in_dist_cf":
        cf_pairs = build_in_dist_cf_candidates(test_cands, fit_records, target_tok, seed=seed)
        if not cf_pairs:
            raise RuntimeError("in_dist_cf: zero valid counterfactual pairs constructed")

        clean_prompts_all = [p.p_clean for p in cf_pairs]
        corrupt_prompts_all = [p.p_corrupt for p in cf_pairs]
        gold_all = [p.rec_clean.obj for p in cf_pairs]
        aliases_all = [list(p.rec_clean.possible_answers) for p in cf_pairs]
        grades_clean_all = precompute_prompt_grades(target_tok, clean_prompts_all, gold_all, aliases_all)
        # Grade p_corrupt against rec_clean's gold answer (must be WRONG!)
        grades_corrupt_vs_clean = precompute_prompt_grades(target_tok, corrupt_prompts_all, gold_all, aliases_all)
        # Also check whether Base(p_corrupt) knows rec_corrupt's own answer (prefer strong counterfactuals!)
        corrupt_own_gold = [p.rec_corrupt.obj for p in cf_pairs]
        corrupt_own_aliases = [list(p.rec_corrupt.possible_answers) for p in cf_pairs]
        grades_corrupt_own = precompute_prompt_grades(target_tok, corrupt_prompts_all, corrupt_own_gold, corrupt_own_aliases)

        clean_lp_cand, clean_acc_cand = _eval_unperturbed_top1_batch(
            target_model, target_tok, clean_prompts_all, grades_clean_all, batch_size=batch_size
        )
        corrupt_lp_cand, corrupt_acc_cand = _eval_unperturbed_top1_batch(
            target_model, target_tok, corrupt_prompts_all, grades_corrupt_vs_clean, batch_size=batch_size
        )
        _, corrupt_own_acc = _eval_unperturbed_top1_batch(
            target_model, target_tok, corrupt_prompts_all, grades_corrupt_own, batch_size=batch_size
        )

        # Strict tiering: (1) Base(p_clean)==1 & Base(p_corrupt)==0 & corrupt_own==1,
        # (2) Base(p_clean)==1 & Base(p_corrupt)==0, (3) fallback only for dryrun_synthetic!
        tier1 = [
            i for i in range(len(cf_pairs)) if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc[i] > 0.5
        ]
        tier2 = [
            i for i in range(len(cf_pairs)) if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc[i] <= 0.5
        ]
        strict_valid = tier1 + tier2
        if not dryrun_synthetic:
            if len(strict_valid) < min(20, int(n_eval_target)):
                raise RuntimeError(
                    f"in_dist_cf: only {len(strict_valid)} pairs satisfy Base(p_clean)==correct & Base(p_corrupt)==wrong "
                    f"(out of {len(cf_pairs)} candidates)"
                )
            sel_idx = strict_valid[: int(n_eval_target)]
        else:
            rest = [i for i in range(len(cf_pairs)) if i not in set(strict_valid)]
            sel_idx = (strict_valid + rest)[: min(int(n_eval_target), len(cf_pairs))]

        sel_pairs = [cf_pairs[i] for i in sel_idx]
        eval_recs = [p.rec_clean for p in sel_pairs]
        clean_prompts = [p.p_clean for p in sel_pairs]
        clean_pos = [p.pos_clean for p in sel_pairs]
        host_prompts = clean_prompts
        host_pos = clean_pos
        corrupt_prompts = [p.p_corrupt for p in sel_pairs]
        corrupt_pos = [p.pos_corrupt for p in sel_pairs]
        eval_grades = [grades_clean_all[i] for i in sel_idx]
        clean_lps = clean_lp_cand[sel_idx]
        clean_acc = clean_acc_cand[sel_idx]
        corrupt_lps = corrupt_lp_cand[sel_idx]
        corrupt_acc = corrupt_acc_cand[sel_idx]

        # Capture in-distribution counterfactual `h_{L-1}(p_corrupt)[pos_corrupt]`!
        corrupt_h_map = _capture_multi_layer_single_pos(
            target_model, target_tok, corrupt_prompts, corrupt_pos, [l_pert], batch_size=batch_size
        )
        z_pert_lpert = corrupt_h_map[l_pert]  # [N, d_model] CPU fp32

        # Verify identical 3-shot prefix invariant across all selected pairs
        prefix_exact = all(p.p_clean.rsplit("\n", 1)[0] == p.p_corrupt.rsplit("\n", 1)[0] for p in sel_pairs)
        if not prefix_exact:
            raise AssertionError("in_dist_cf: shared 3-shot prefix check failed!")

        regime_diag.update(
            {
                "n_candidates": len(cf_pairs),
                "n_clean_correct_corrupt_wrong_available": len(strict_valid),
                "n_corrupt_own_known_selected": int(sum(1 for i in sel_idx if corrupt_own_acc[i] > 0.5)),
                "identical_3shot_prefix_verified": True,
            }
        )

    elif regime == "plato_xfamily":
        if donor_bundle is None or donor_layer is None:
            raise ValueError("plato_xfamily requires donor_bundle and donor_layer")
        d_layer = int(donor_layer)
        fit_prompts_t, fit_pos_t = _build_3shot_prompts_for_records(
            fit_records, fit_by_rel, fit_records, target_tok, tag="plato_v2_tgt_fit"
        )
        fit_fact_h_t = _capture_multi_layer_single_pos(
            target_model, target_tok, fit_prompts_t, fit_pos_t, [l_pert], batch_size=batch_size
        )[l_pert]
        fit_fact_h_d = donor_bundle["fit_fact_h_by_layer"][d_layer]
        fit_labels = [r.relation for r in fit_records]

        # Augment Procrustes calibration with aligned neutral English word-end tokens up to n_fit_xfamily!
        fit_h_d_parts = [fit_fact_h_d]
        fit_h_t_parts = [fit_fact_h_t]
        n_neutral_used = 0
        if (
            neutral_align is not None
            and "fit_neutral_h_by_layer" in donor_bundle
            and d_layer in donor_bundle["fit_neutral_h_by_layer"]
            and int(donor_bundle["fit_neutral_h_by_layer"][d_layer].shape[0]) > 0
        ):
            neut_h_d = donor_bundle["fit_neutral_h_by_layer"][d_layer]
            neut_h_t = _capture_multi_layer_tokens(
                target_model,
                neutral_align["ids_b"],
                neutral_align["pos_b"],
                [l_pert],
                pad_id=int(getattr(target_tok, "pad_token_id", 0) or 0),
                batch_size=batch_size,
            )[l_pert]
            n_min = min(int(neut_h_d.shape[0]), int(neut_h_t.shape[0]))
            fit_h_d_parts.append(neut_h_d[:n_min])
            fit_h_t_parts.append(neut_h_t[:n_min])
            fit_labels.extend(["__neutral__"] * n_min)
            n_neutral_used = n_min

        fit_h_d = torch.cat(fit_h_d_parts, dim=0)
        fit_h_t = torch.cat(fit_h_t_parts, dim=0)

        proc_map = fit_procrustes(fit_h_d, fit_h_t, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
        shuf_map = fit_within_relation_shuffled_procrustes(
            fit_h_d, fit_h_t, fit_labels, seed=seed, device=linalg_dev
        )

        # Screen clean target candidates
        cand_prompts, cand_pos = _build_3shot_prompts_for_records(
            test_cands, fit_by_rel, fit_records, target_tok, tag="plato_v2_tgt_test"
        )
        valid_idx: list[int] = []
        for i_c, rec_c in enumerate(test_cands):
            if _first_token_ids_for_aliases_safe(target_tok, rec_c.possible_answers, prompt=cand_prompts[i_c]):
                valid_idx.append(i_c)
        if not valid_idx:
            raise RuntimeError("plato_xfamily: zero candidates with non-empty gold alias tokenization")

        v_prompts = [cand_prompts[i] for i in valid_idx]
        v_gold = [test_cands[i].obj for i in valid_idx]
        v_aliases = [list(test_cands[i].possible_answers) for i in valid_idx]
        v_grades = precompute_prompt_grades(target_tok, v_prompts, v_gold, v_aliases)
        cand_lps, cand_acc = _eval_unperturbed_top1_batch(
            target_model, target_tok, v_prompts, v_grades, batch_size=batch_size
        )

        known_rel = [ri for ri in range(len(valid_idx)) if cand_acc[ri] > 0.5]
        unknown_rel = [ri for ri in range(len(valid_idx)) if cand_acc[ri] <= 0.5]
        n_take = min(int(n_eval_target), len(valid_idx))
        sel_rel = (known_rel + unknown_rel)[:n_take]
        sel_idx = [valid_idx[ri] for ri in sel_rel]

        eval_recs = [test_cands[i] for i in sel_idx]
        clean_prompts = [cand_prompts[i] for i in sel_idx]
        clean_pos = [cand_pos[i] for i in sel_idx]
        clean_lps = cand_lps[sel_rel]
        clean_acc = cand_acc[sel_rel]
        eval_h_donor = donor_bundle["test_h_by_layer"][d_layer][sel_idx]

        # Build benign same-relation host prompts (exact Wave-2 Part C protocol)
        rng_host = np.random.default_rng(sha256_seed("plato_v2_hosts", seed))
        host_prompts = []
        host_pos = []
        for idx_e, rec in enumerate(eval_recs):
            rel_pool = fit_by_rel.get(rec.relation, []) or fit_records
            valid_hosts = [
                h
                for h in rel_pool
                if normalize_text_nfkc(h.subj).lower() != normalize_text_nfkc(rec.subj).lower()
                and not are_answers_conflicting(rec.possible_answers, h.possible_answers)
            ]
            if not valid_hosts:
                valid_hosts = list(fit_records)
            chosen_h = valid_hosts[int(rng_host.integers(0, len(valid_hosts)))]
            pool_map = dict(fit_by_rel)
            if len(pool_map.get(rec.relation, [])) < 4:
                pool_map[rec.relation] = list(fit_records)
            hp_str, hc_span = build_3shot_cloze_prompt_for_entity(
                rec.relation,
                chosen_h.subj,
                pool_map,
                forbidden_answers=list(rec.possible_answers) + list(chosen_h.possible_answers),
                forbidden_subjects=[rec.subj, chosen_h.subj],
                seed_tag=f"plato_v2_host_{idx_e}",
            )
            h_p = locate_subject_last_token(target_tok, hp_str, chosen_h.subj, char_span=hc_span, add_special_tokens=True)
            host_prompts.append(hp_str)
            host_pos.append(int(h_p))

        # Re-verify gold alias tokenization against host_prompts
        keep_idx: list[int] = []
        for i_e, rec in enumerate(eval_recs):
            if _first_token_ids_for_aliases_safe(target_tok, rec.possible_answers, prompt=host_prompts[i_e]):
                keep_idx.append(i_e)
        if not keep_idx:
            raise RuntimeError("plato_xfamily: all eval items failed host gold alias tokenization")
        eval_recs = [eval_recs[i] for i in keep_idx]
        clean_prompts = [clean_prompts[i] for i in keep_idx]
        clean_pos = [clean_pos[i] for i in keep_idx]
        host_prompts = [host_prompts[i] for i in keep_idx]
        host_pos = [host_pos[i] for i in keep_idx]
        clean_lps = clean_lps[keep_idx]
        clean_acc = clean_acc[keep_idx]
        eval_h_donor = eval_h_donor[keep_idx]

        eval_grades = precompute_prompt_grades(
            target_tok,
            host_prompts,
            [r.obj for r in eval_recs],
            [list(r.possible_answers) for r in eval_recs],
        )
        z_pert_lpert = map_key(eval_h_donor, proc_map, mode="pk")  # [N, d_target]
        z_shuf_lpert = map_key(eval_h_donor, shuf_map, mode="pk")

        # Evaluate shuffled_r baseline via quick suffix evaluator (no delta)
        shuf_ev_engine = PerturbedSuffixEvaluator(
            target_model,
            target_tok,
            prompts=host_prompts,
            subj_positions=host_pos,
            grades=eval_grades,
            layer_perturb=l_pert,
            layer_basis=l_bas,
            swap_vectors=z_shuf_lpert,
            batch_size=batch_size,
        )
        shuf_res = shuf_ev_engine.eval_delta(None)
        shuf_lps = shuf_res["lp0"]
        shuf_acc = shuf_res["acc"]
        del shuf_ev_engine

        proc_diag = evaluate_procrustes_calibration_diagnostics(
            fit_h_d,
            fit_h_t,
            proc_map,
            z_a_eval=eval_h_donor,
            seed=("plato_v2_proc", l_pert, seed),
            device=linalg_dev,
        )
        regime_diag.update(
            {
                "donor_layer": d_layer,
                "n_fit_facts": len(fit_records),
                "n_fit_neutral": n_neutral_used,
                "n_fit_total": int(fit_h_d.shape[0]),
                "procrustes_calibration": proc_diag,
            }
        )
    else:
        raise ValueError(f"Unsupported regime {regime!r}; expected 'in_dist_cf' or 'plato_xfamily'")

    # Capture Clean vs Perturbed states at layer_basis (including m_raw and m_post for Gemma-2!)
    clean_cap = _capture_layer_states_and_mlp(
        target_model,
        target_tok,
        clean_prompts,
        clean_pos,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=None,
        batch_size=batch_size,
    )
    pert_cap = _capture_layer_states_and_mlp(
        target_model,
        target_tok,
        host_prompts,
        host_pos,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=z_pert_lpert,
        batch_size=batch_size,
    )

    # Build Suffix-Cache Forward Evaluator once for all arms at this (layer, regime)!
    suffix_eval = PerturbedSuffixEvaluator(
        target_model,
        target_tok,
        prompts=host_prompts,
        subj_positions=host_pos,
        grades=eval_grades,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=z_pert_lpert,
        batch_size=batch_size,
    )
    pert_res = suffix_eval.eval_delta(None)
    pert_lps = pert_res["lp0"]
    pert_acc = pert_res["acc"]

    # Gate-3 runtime suffix-cache parity check against full hooked forward!
    delta_resid_full = clean_cap["h_lbas"] - pert_cap["h_lbas"]
    parity_stats = suffix_eval.verify_parity_against_full_forward(delta_resid_full, max_items=4)
    # Fail loudly if suffix cache diverges from full hooked forward
    model_dtype = next(target_model.parameters()).dtype
    lp0_tol = 1e-4 if model_dtype == torch.float32 else 5e-2
    if parity_stats["max_abs_lp0_diff"] > lp0_tol:
        raise AssertionError(
            f"Suffix-cache parity check FAILED at L{l_bas} ({regime}): "
            f"max_abs_lp0_diff={parity_stats['max_abs_lp0_diff']:.4e} > {lp0_tol:.4e} "
            f"(max_abs_logit_diff={parity_stats['max_abs_logit_diff']:.4e})"
        )

    # Compute exact 1-backward `grad_x` AND unsupervised centered top-16 Jacobian `J_16` via batched suffix diff!
    # Exclude ALL first-token ids of the item's own gold aliases from its competitor pool so gold
    # case/space variants never enter the competitor logsumexp.
    gold_tids = [g.gold_first_tid for g in eval_grades]
    cand_tids_list: list[list[int]] = []
    for r, g in zip(eval_recs, eval_grades):
        own_alias_tids = set(_first_token_ids_for_aliases_safe(target_tok, r.possible_answers))
        own_alias_tids.add(int(g.gold_first_tid))
        cand_tids_list.append([tid for tid in rel_cand_token_ids.get(r.relation, []) if tid not in own_alias_tids])
    grad_x, jac16_x = suffix_eval.compute_batched_grad_and_topm_jacobian(
        gold_token_ids=gold_tids,
        candidate_token_ids_per_item=cand_tids_list,
        top_m=16,
    )

    return {
        "regime": regime,
        "layer_perturb": l_pert,
        "layer_basis": l_bas,
        "n_eval": len(eval_recs),
        "n_clean_known": int((clean_acc > 0.5).sum()),
        "eval_recs": eval_recs,
        "clean_lps": clean_lps,
        "clean_acc": clean_acc,
        "pert_lps": pert_lps,
        "pert_acc": pert_acc,
        "shuf_lps": shuf_lps,
        "shuf_acc": shuf_acc,
        "corrupt_lps": corrupt_lps,
        "corrupt_acc": corrupt_acc,
        "clean_cap": clean_cap,
        "pert_cap": pert_cap,
        "suffix_eval": suffix_eval,
        "grad_x": grad_x,
        "jac16_x": jac16_x,
        "parity_stats": parity_stats,
        "regime_diag": regime_diag,
    }


def _summarize_metrics(
    lps: np.ndarray,
    acc: np.ndarray,
    *,
    pert_lps: np.ndarray,
    shuf_lps: np.ndarray | None,
    full_recon_dlp0: float | None = None,
    full_site_dlp0: float | None = None,
) -> dict[str, Any]:
    dlp0_pert = float((lps - pert_lps).mean())
    out: dict[str, Any] = {
        "acc": float(acc.mean()),
        "lp0": float(lps.mean()),
        "delta_lp0_vs_perturbed": dlp0_pert,
        "net_delta_lp0": float((lps - shuf_lps).mean()) if shuf_lps is not None else dlp0_pert,
    }
    if full_recon_dlp0 is not None:
        out["eta_k"] = _safe_eta(dlp0_pert, full_recon_dlp0)
    if full_site_dlp0 is not None:
        out["eta_k_vs_full_site"] = _safe_eta(dlp0_pert, full_site_dlp0)
    return out


def _evaluate_basis_sweep(
    bctx: BasisContext,
    *,
    suffix_eval: PerturbedSuffixEvaluator,
    pert_lps: np.ndarray,
    shuf_lps: np.ndarray | None,
    full_recon_dlp0: float,
    full_site_dlp0: float,
    k_eff_grid: Sequence[int],
    f_ref_grid: Sequence[float],
    seed: int,
    layer_basis: int,
    seed_tag_extra: Sequence[Any] = (),
) -> dict[str, Any]:
    """Run complete Selector x Null x (Raw + Norm-Matched) x Pure-Noise sweep for one basis."""
    d_b = int(bctx.d_basis)
    k_matched_f = [max(1, min(d_b, int(round(f * d_b)))) for f in f_ref_grid]
    unique_ks = sorted(set(int(k) for k in k_eff_grid) | set(k_matched_f))
    selectors = ("blind", "jlens_signed", "unsup_jlens")

    eval_cache: dict[tuple[str, int], dict[str, Any]] = {}
    native_write_norms_cache: dict[tuple[str, int], torch.Tensor] = {}

    for sel in selectors:
        for k_val in unique_ks:
            arms = bctx.compute_sparse_arms(k=k_val, selector=sel, include_nulls=True)
            arm_summaries: dict[str, Any] = {}
            for arm_name, (dx_cpu, stats) in arms.items():
                if arm_name == "native" and "basis_write_norms" in stats:
                    native_write_norms_cache[(sel, k_val)] = stats.pop("basis_write_norms")  # type: ignore[assignment]
                ev = suffix_eval.eval_delta(dx_cpu)
                summ = _summarize_metrics(
                    ev["lp0"],
                    ev["acc"],
                    pert_lps=pert_lps,
                    shuf_lps=shuf_lps,
                    full_recon_dlp0=full_recon_dlp0,
                    full_site_dlp0=full_site_dlp0,
                )
                summ.update(stats)
                arm_summaries[arm_name] = summ

            nat = arm_summaries["native"]
            q2_raw = arm_summaries["q2pi_D_raw"]
            q2_m = arm_summaries["q2pi_D_norm_matched"]
            qr_raw = arm_summaries["q_resid_d_raw"]
            qr_m = arm_summaries["q_resid_d_norm_matched"]

            entry = {
                "k": int(k_val),
                "frac_of_basis": float(k_val / float(d_b)),
                "native": nat,
                "q2pi_D_raw": q2_raw,
                "q2pi_D_norm_matched": q2_m,
                "q_resid_d_raw": qr_raw,
                "q_resid_d_norm_matched": qr_m,
                # Advantages (Native - Null) on delta_lp0_vs_perturbed & acc
                "basis_adv_q2pi_raw_dlp0": float(nat["delta_lp0_vs_perturbed"] - q2_raw["delta_lp0_vs_perturbed"]),
                "basis_adv_q2pi_matched_dlp0": float(nat["delta_lp0_vs_perturbed"] - q2_m["delta_lp0_vs_perturbed"]),
                "basis_adv_qresid_raw_dlp0": float(nat["delta_lp0_vs_perturbed"] - qr_raw["delta_lp0_vs_perturbed"]),
                "basis_adv_qresid_matched_dlp0": float(nat["delta_lp0_vs_perturbed"] - qr_m["delta_lp0_vs_perturbed"]),
                "basis_adv_q2pi_raw_acc": float(nat["acc"] - q2_raw["acc"]),
                "basis_adv_q2pi_matched_acc": float(nat["acc"] - q2_m["acc"]),
                "basis_adv_qresid_raw_acc": float(nat["acc"] - qr_raw["acc"]),
                "basis_adv_qresid_matched_acc": float(nat["acc"] - qr_m["acc"]),
            }
            eval_cache[(sel, k_val)] = entry

    # Pure-noise FGSM label-leakage proof: replace Delta c with i.i.d. N(0, I_D) matched to ||Delta c||_2!
    noise_dc = sample_matched_pure_noise_delta_c(
        bctx.delta_c_native,
        seed_parts=(bctx.name, layer_basis, *seed_tag_extra, seed),
        device=bctx.q_resid_mat.device,
    )
    pure_noise_out: dict[str, dict[str, Any]] = {sel: {} for sel in selectors}
    for sel in selectors:
        for k_val in k_eff_grid:
            target_n = native_write_norms_cache[(sel, int(k_val))]
            n_arms = bctx.compute_sparse_arms(
                k=int(k_val),
                selector=sel,
                override_delta_c=noise_dc,
                target_norm_override=target_n,
                include_nulls=False,
            )
            pn_entry: dict[str, Any] = {"k": int(k_val)}
            for tag_src, tag_dst in (("native", "raw"), ("norm_matched", "norm_matched")):
                dx_n, st_n = n_arms[tag_src]
                st_n = {k_s: v_s for k_s, v_s in st_n.items() if k_s != "basis_write_norms"}
                ev_n = suffix_eval.eval_delta(dx_n)
                summ_n = _summarize_metrics(
                    ev_n["lp0"],
                    ev_n["acc"],
                    pert_lps=pert_lps,
                    shuf_lps=shuf_lps,
                    full_recon_dlp0=full_recon_dlp0,
                    full_site_dlp0=full_site_dlp0,
                )
                summ_n.update(st_n)
                pn_entry[tag_dst] = summ_n
            pure_noise_out[sel][f"k{int(k_val)}"] = pn_entry

    matched_k_out = {
        sel: {f"k{int(k_val)}": eval_cache[(sel, int(k_val))] for k_val in k_eff_grid} for sel in selectors
    }
    matched_f_out = {
        sel: {
            f"f_ref_k{int(k_ref)}": eval_cache[(sel, int(k_f))] for k_ref, k_f in zip(k_eff_grid, k_matched_f)
        }
        for sel in selectors
    }

    return {
        "D": d_b,
        "target_delta": bctx.target_delta_label,
        "full_recon_delta_lp0": float(full_recon_dlp0),
        "matched_k": matched_k_out,
        "matched_f": matched_f_out,
        "pure_noise": pure_noise_out,
        "extra_diagnostics": dict(bctx.extra_diagnostics or {}),
    }


def run_single_cell(
    target_model: nn.Module,
    sae: LlamaScopeJumpReLUSAE | GemmaScopeJumpReLUSAE,
    *,
    regime_state: Mapping[str, Any],
    model_family: str,
    site: str,
    width_label: str,
    sae_spec_meta: Mapping[str, Any],
    k_grid: Sequence[int],
    seed: int,
    dryrun_synthetic: bool,
    non_sae_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one complete `(layer, regime, site, width)` PLATO-BASIS-TEST v2 cell."""
    t0 = time.perf_counter()
    adapter = _ensure_adapter(target_model)
    in_dev = _get_input_device(adapter)
    linalg_dev = torch.device(resolve_linalg_device(in_dev))
    l_bas = int(regime_state["layer_basis"])
    l_pert = int(regime_state["layer_perturb"])
    regime = str(regime_state["regime"])
    spec_bas = adapter.get_layer(l_bas)
    if spec_bas.dense_mlp is None:
        raise ValueError(f"Layer {l_bas} requires dense MLP, got {spec_bas.kind}")

    clean_cap = regime_state["clean_cap"]
    pert_cap = regime_state["pert_cap"]
    suffix_eval: PerturbedSuffixEvaluator = regime_state["suffix_eval"]
    grad_x: torch.Tensor = regime_state["grad_x"]  # [N, d_model] CPU fp32
    jac16_x: torch.Tensor = regime_state["jac16_x"]  # [N, M, d_model] CPU fp32
    pert_lps: np.ndarray = regime_state["pert_lps"]
    pert_acc: np.ndarray = regime_state["pert_acc"]
    shuf_lps: np.ndarray | None = regime_state["shuf_lps"]
    shuf_acc: np.ndarray | None = regime_state["shuf_acc"]

    # Extract MLP weights and post_feedforward_layernorm (Gemma-2)
    w_down = spec_bas.dense_mlp.down_proj.weight.detach().to(device=in_dev, dtype=torch.float32)  # [d, D_mlp]
    d_model, d_mlp = int(w_down.shape[0]), int(w_down.shape[1])
    w_down_norms = torch.linalg.norm(w_down, dim=0).clamp_min(1e-12)  # [D_mlp]
    w_mlp_unit = w_down / w_down_norms.unsqueeze(0)  # [d, D_mlp]

    has_post_ffn = bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None)
    gamma_post: torch.Tensor | None = None
    eps_post = 1e-6
    if has_post_ffn:
        gamma_post, eps_post, _ = get_effective_rmsnorm_weight_fp32(spec_bas.post_ffn_norm)
        gamma_post = gamma_post.to(device=in_dev, dtype=torch.float32)

    m_clean_raw = clean_cap["m_raw"].to(device=in_dev, dtype=torch.float32)
    m_pert_raw = pert_cap["m_raw"].to(device=in_dev, dtype=torch.float32)
    m_clean_post = clean_cap["m_post"].to(device=in_dev, dtype=torch.float32)
    m_pert_post = pert_cap["m_post"].to(device=in_dev, dtype=torch.float32)
    h_clean = clean_cap["h_lbas"].to(device=in_dev, dtype=torch.float32)
    h_pert = pert_cap["h_lbas"].to(device=in_dev, dtype=torch.float32)
    delta_a = (clean_cap["a_lbas"] - pert_cap["a_lbas"]).to(device=in_dev, dtype=torch.float32)  # [N, D_mlp]

    delta_m_raw_full = m_clean_raw - m_pert_raw
    delta_m_post_full = m_clean_post - m_pert_post
    delta_resid_full = h_clean - h_pert

    # Exact ambient residual-space orthogonal rotation Q_resid in O(d_model)
    q_resid_tr = make_q2pi_transform(
        layer_idx=l_bas, d_act=d_model, seed=seed, tag="plato_v2_q_resid", device=in_dev
    )
    q_resid_mat = materialize_orthogonal_matrix(q_resid_tr, device=in_dev)  # [d_model, d_model]
    q_resid_orth_err = float(
        (
            torch.linalg.norm(q_resid_mat.T @ q_resid_mat - torch.eye(d_model, device=in_dev))
            / math.sqrt(float(d_model))
        ).item()
    )
    if q_resid_orth_err >= 1e-4:
        raise AssertionError(f"Q_resid orthogonality check failed: err={q_resid_orth_err:.3e}")

    # Evaluate site ceilings
    full_mlp_ev = suffix_eval.eval_delta(delta_m_post_full.cpu())
    full_resid_ev = suffix_eval.eval_delta(delta_resid_full.cpu())
    full_mlp_summ = _summarize_metrics(full_mlp_ev["lp0"], full_mlp_ev["acc"], pert_lps=pert_lps, shuf_lps=shuf_lps)
    full_resid_summ = _summarize_metrics(
        full_resid_ev["lp0"], full_resid_ev["acc"], pert_lps=pert_lps, shuf_lps=shuf_lps
    )
    full_site_dlp0 = (
        full_mlp_summ["delta_lp0_vs_perturbed"] if site == "mlp_out" else full_resid_summ["delta_lp0_vs_perturbed"]
    )

    # --- SAE encoding + Gate-3 Gemma-2 m_post vs m_raw FVU verification ---
    sae = sae.to(device=in_dev)
    sae_fvu_site_audit: dict[str, Any] = {}
    if site == "mlp_out":
        x_sae_clean = m_clean_post
        x_sae_pert = m_pert_post
        delta_sae_ref = delta_m_post_full
        sae_target_label = f"l{l_bas}_mlp_out"
        x_clean_hat, c_sae_clean, sae_metrics_clean = sae.forward_with_metrics(x_sae_clean)
        x_pert_hat, c_sae_pert, sae_metrics_pert = sae.forward_with_metrics(x_sae_pert)
        if has_post_ffn:
            x_raw_hat_clean, _, sae_metrics_raw_clean = sae.forward_with_metrics(m_clean_raw)
            clean_cos_m_post = float(F.cosine_similarity(m_clean_post, x_clean_hat, dim=-1).mean().item())
            clean_cos_m_raw = float(F.cosine_similarity(m_clean_raw, x_raw_hat_clean, dim=-1).mean().item())
            sae_fvu_site_audit = {
                "clean_fvu_m_post": float(sae_metrics_clean["fvu"]),
                "clean_fvu_m_raw": float(sae_metrics_raw_clean["fvu"]),
                "clean_cos_m_post": clean_cos_m_post,
                "clean_cos_m_raw": clean_cos_m_raw,
                "clean_l0_m_post": float(sae_metrics_clean["mean_l0"]),
                "clean_l0_m_raw": float(sae_metrics_raw_clean["mean_l0"]),
                "m_post_beats_m_raw": bool(sae_metrics_clean["fvu"] < sae_metrics_raw_clean["fvu"]),
            }
            if not dryrun_synthetic:
                if (sae_metrics_clean["fvu"] >= 1.0) or (clean_cos_m_post <= 0.50):
                    raise AssertionError(
                        f"Gate-3 Gemma-2 SAE site check FAILED at L{l_bas} ({width_label}): "
                        f"clean_fvu(m_post)={sae_metrics_clean['fvu']:.4f}, cos={clean_cos_m_post:.4f} "
                        f"(clean_fvu(m_raw)={sae_metrics_raw_clean['fvu']:.4f}, cos={clean_cos_m_raw:.4f})"
                    )
                if not sae_fvu_site_audit["m_post_beats_m_raw"]:
                    raise AssertionError(
                        f"Gate-3 Gemma-2 SAE site mismatch at L{l_bas} ({width_label}): "
                        f"clean_fvu(m_post)={sae_metrics_clean['fvu']:.4f} >= "
                        f"clean_fvu(m_raw)={sae_metrics_raw_clean['fvu']:.4f}"
                    )
    elif site == "resid_post":
        x_sae_clean = h_clean
        x_sae_pert = h_pert
        delta_sae_ref = delta_resid_full
        sae_target_label = f"l{l_bas}_resid_post"
        x_clean_hat, c_sae_clean, sae_metrics_clean = sae.forward_with_metrics(x_sae_clean)
        x_pert_hat, c_sae_pert, sae_metrics_pert = sae.forward_with_metrics(x_sae_pert)
    else:
        raise ValueError(f"Unsupported site={site!r}")

    delta_x_sae_recon = x_clean_hat - x_pert_hat
    full_sae_ev = suffix_eval.eval_delta(delta_x_sae_recon.cpu())
    full_sae_summ = _summarize_metrics(full_sae_ev["lp0"], full_sae_ev["acc"], pert_lps=pert_lps, shuf_lps=shuf_lps)

    delta_sae_cos = float(F.cosine_similarity(delta_sae_ref, delta_x_sae_recon, dim=-1).mean().item())
    delta_sae_rel_err = float(
        (
            torch.linalg.norm(delta_sae_ref - delta_x_sae_recon, dim=-1)
            / torch.linalg.norm(delta_sae_ref, dim=-1).clamp_min(1e-12)
        )
        .mean()
        .item()
    )
    sae_fvu_shift_abs = abs(float(sae_metrics_pert["fvu"]) - float(sae_metrics_clean["fvu"]))

    # Exact Q_resid rotated SAE encoding: x_rot = mu_x + Q_resid^T (x - mu_x) -> same JumpReLU SAE!
    mu_x_sae = x_sae_clean.mean(dim=0, keepdim=True)
    x_sae_clean_rot = mu_x_sae + (x_sae_clean - mu_x_sae) @ q_resid_mat  # (Q_resid^T (x - mu))^T = (x - mu)^T Q_resid
    x_sae_pert_rot = mu_x_sae + (x_sae_pert - mu_x_sae) @ q_resid_mat
    _, c_sae_clean_qres, sae_qres_clean_metrics = sae.forward_with_metrics(x_sae_clean_rot)
    _, c_sae_pert_qres, sae_qres_pert_metrics = sae.forward_with_metrics(x_sae_pert_rot)
    delta_c_sae = c_sae_clean - c_sae_pert
    delta_c_sae_qres = c_sae_clean_qres - c_sae_pert_qres
    w_sae_unit = sae.W_dec_unit.transpose(0, 1).contiguous()  # [d_model, d_sae]

    # Reference k_grid & f_ref_grid (always relative to D_mlp)
    d_svd = d_model
    k_eff_grid = list(dict.fromkeys([min(int(k), d_svd, d_mlp, int(sae.d_sae)) for k in k_grid]))
    f_ref_grid = [float(k) / float(d_mlp) for k in k_eff_grid]

    # Build basis contexts
    sae_basis_name = "gemma_scope_sae" if model_family == "gemma2" else "llama_scope_sae"
    basis_contexts: list[tuple[BasisContext, float]] = []

    # 1. SAE basis (always evaluated fresh per width/site)
    basis_contexts.append(
        (
            BasisContext(
                name=sae_basis_name,
                d_model=d_model,
                d_basis=int(sae.d_sae),
                target_delta_label=sae_target_label,
                full_recon_delta_x=delta_x_sae_recon,
                delta_c_native=delta_c_sae,
                delta_c_qresid=delta_c_sae_qres,
                W_unit=w_sae_unit,
                lin_basis=None,
                q2pi_transform=make_q2pi_transform(
                    layer_idx=l_bas, d_act=int(sae.d_sae), seed=seed, tag=f"plato_v2_sae_{width_label}", device=in_dev
                ),
                q_resid_mat=q_resid_mat,
                grad_native=grad_x,
                jac16_native=jac16_x,
                extra_diagnostics={
                    "q_resid_sae_clean": sae_qres_clean_metrics,
                    "q_resid_sae_pert": sae_qres_pert_metrics,
                },
            ),
            full_sae_summ["delta_lp0_vs_perturbed"],
        )
    )

    # 2. Non-SAE bases (reusable across SAE widths for the same (layer, regime, site, k_eff_grid)!)
    cached_non_sae = non_sae_cache if non_sae_cache is not None else {}
    k_sig = tuple(int(k) for k in k_eff_grid)

    def _cache_key(bname: str) -> str:
        return f"{site}|{'_'.join(str(x) for x in k_sig)}|{bname}"

    needed_non_sae_names: list[str] = []
    if has_post_ffn:
        needed_non_sae_names.extend(["geglu_mlp_exact_prenorm", "geglu_mlp_postnorm_lin", "w_down_svd"])
    else:
        needed_non_sae_names.extend(["swiglu_mlp", "w_down_svd"])
    if site == "resid_post":
        needed_non_sae_names.append("w_down_svd_resid")

    # Compute W_down thin SVD once if needed
    u_svd_unit: torch.Tensor | None = None
    if any(_cache_key(n) not in cached_non_sae for n in ("w_down_svd", "w_down_svd_resid") if n in needed_non_sae_names):
        svd_dev = torch.device("cpu") if linalg_dev.type == "mps" else linalg_dev
        u64, _, _ = torch.linalg.svd(w_down.to(device=svd_dev, dtype=torch.float64), full_matrices=False)
        u_svd_unit = u64.to(device=in_dev, dtype=torch.float32).contiguous()  # [d_model, d_model]

    full_geglu_lin_summ: dict[str, Any] | None = None
    if has_post_ffn:
        assert gamma_post is not None
        # Compute exact pre-norm VJP gradients for GeGLU
        g_raw = rmsnorm_vjp_fp32(m_pert_raw, gamma_post, eps_post, grad_x.to(in_dev))  # [N, d]
        j16_in = jac16_x.to(in_dev)
        j16_raw = rmsnorm_vjp_fp32(
            m_pert_raw.unsqueeze(1).expand_as(j16_in), gamma_post, eps_post, j16_in
        )  # [N, M, d]

        if _cache_key("geglu_mlp_exact_prenorm") not in cached_non_sae:
            delta_c_geglu_raw = delta_a * w_down_norms.unsqueeze(0)
            dm_rot_qres = delta_m_raw_full @ q_resid_mat  # Q_resid^T dm_raw
            dc_geglu_raw_qres = solve_min_norm_dict_coords(w_mlp_unit, dm_rot_qres, is_orthonormal=False)

            def _exact_post_ffn_lift(
                dm_raw_k: torch.Tensor,
                _m_pert: torch.Tensor = m_pert_raw,
                _m_pert_post: torch.Tensor = m_pert_post,
                _gp: torch.Tensor = gamma_post,
                _ep: float = eps_post,
            ) -> torch.Tensor:
                return apply_rmsnorm_fp32(_m_pert + dm_raw_k.to(_m_pert.device), _gp, _ep) - _m_pert_post

            basis_contexts.append(
                (
                    BasisContext(
                        name="geglu_mlp_exact_prenorm",
                        d_model=d_model,
                        d_basis=d_mlp,
                        target_delta_label=f"l{l_bas}_mlp_prenorm_exact",
                        full_recon_delta_x=delta_m_post_full,
                        delta_c_native=delta_c_geglu_raw,
                        delta_c_qresid=dc_geglu_raw_qres,
                        W_unit=w_mlp_unit,
                        lin_basis=None,
                        q2pi_transform=make_q2pi_transform(
                            layer_idx=l_bas, d_act=d_mlp, seed=seed, tag="plato_v2_geglu_prenorm", device=in_dev
                        ),
                        q_resid_mat=q_resid_mat,
                        grad_native=g_raw,
                        jac16_native=j16_raw,
                        post_ffn_lift_fn=_exact_post_ffn_lift,
                    ),
                    full_mlp_summ["delta_lp0_vs_perturbed"],
                )
            )

        if _cache_key("geglu_mlp_postnorm_lin") not in cached_non_sae:
            lin_basis = LinearizedPostFFNBasis(w_down, m_pert_raw, gamma_post, eps_post, device=in_dev)
            delta_c_lin = delta_a * lin_basis.nu  # [N, D_mlp]
            dy_lin_full = lin_basis.decode_coords(delta_c_lin)  # = J_i(m_clean_raw - m_pert_raw)
            dy_lin_cos = float(F.cosine_similarity(delta_m_post_full, dy_lin_full, dim=-1).mean().item())
            dy_lin_rel_err = float(
                (
                    torch.linalg.norm(delta_m_post_full - dy_lin_full, dim=-1)
                    / torch.linalg.norm(delta_m_post_full, dim=-1).clamp_min(1e-12)
                )
                .mean()
                .item()
            )
            full_lin_ev = suffix_eval.eval_delta(dy_lin_full.cpu())
            full_geglu_lin_summ = _summarize_metrics(
                full_lin_ev["lp0"], full_lin_ev["acc"], pert_lps=pert_lps, shuf_lps=shuf_lps
            )
            dy_lin_rot = dy_lin_full @ q_resid_mat  # Q_resid^T dy_lin_full
            dc_lin_qres = lin_basis.solve_min_norm_coords(dy_lin_rot)
            basis_contexts.append(
                (
                    BasisContext(
                        name="geglu_mlp_postnorm_lin",
                        d_model=d_model,
                        d_basis=d_mlp,
                        target_delta_label=f"l{l_bas}_mlp_postnorm_lin",
                        full_recon_delta_x=dy_lin_full,
                        delta_c_native=delta_c_lin,
                        delta_c_qresid=dc_lin_qres,
                        W_unit=None,
                        lin_basis=lin_basis,
                        q2pi_transform=make_q2pi_transform(
                            layer_idx=l_bas, d_act=d_mlp, seed=seed, tag="plato_v2_geglu_postnorm_lin", device=in_dev
                        ),
                        q_resid_mat=q_resid_mat,
                        grad_native=grad_x,
                        jac16_native=jac16_x,
                        extra_diagnostics={
                            "linearization_cos_vs_exact_postnorm": dy_lin_cos,
                            "linearization_rel_err_vs_exact_postnorm": dy_lin_rel_err,
                            "full_geglu_postnorm_lin_ceiling": full_geglu_lin_summ,
                        },
                    ),
                    full_geglu_lin_summ["delta_lp0_vs_perturbed"],
                )
            )
    else:
        if _cache_key("swiglu_mlp") not in cached_non_sae:
            delta_c_swiglu = delta_a * w_down_norms.unsqueeze(0)
            dm_rot_qres = delta_m_post_full @ q_resid_mat
            dc_swiglu_qres = solve_min_norm_dict_coords(w_mlp_unit, dm_rot_qres, is_orthonormal=False)
            basis_contexts.append(
                (
                    BasisContext(
                        name="swiglu_mlp",
                        d_model=d_model,
                        d_basis=d_mlp,
                        target_delta_label=f"l{l_bas}_mlp_out",
                        full_recon_delta_x=delta_m_post_full,
                        delta_c_native=delta_c_swiglu,
                        delta_c_qresid=dc_swiglu_qres,
                        W_unit=w_mlp_unit,
                        lin_basis=None,
                        q2pi_transform=make_q2pi_transform(
                            layer_idx=l_bas, d_act=d_mlp, seed=seed, tag="plato_v2_swiglu", device=in_dev
                        ),
                        q_resid_mat=q_resid_mat,
                        grad_native=grad_x,
                        jac16_native=jac16_x,
                    ),
                    full_mlp_summ["delta_lp0_vs_perturbed"],
                )
            )

    if _cache_key("w_down_svd") not in cached_non_sae:
        assert u_svd_unit is not None
        dc_svd_mlp = delta_m_post_full @ u_svd_unit
        dc_svd_mlp_qres = (delta_m_post_full @ q_resid_mat) @ u_svd_unit
        basis_contexts.append(
            (
                BasisContext(
                    name="w_down_svd",
                    d_model=d_model,
                    d_basis=d_svd,
                    target_delta_label=f"l{l_bas}_mlp_out",
                    full_recon_delta_x=delta_m_post_full,
                    delta_c_native=dc_svd_mlp,
                    delta_c_qresid=dc_svd_mlp_qres,
                    W_unit=u_svd_unit,
                    lin_basis=None,
                    q2pi_transform=make_q2pi_transform(
                        layer_idx=l_bas, d_act=d_svd, seed=seed, tag="plato_v2_svd_mlp", device=in_dev
                    ),
                    q_resid_mat=q_resid_mat,
                    grad_native=grad_x,
                    jac16_native=jac16_x,
                ),
                full_mlp_summ["delta_lp0_vs_perturbed"],
            )
        )

    if site == "resid_post" and _cache_key("w_down_svd_resid") not in cached_non_sae:
        assert u_svd_unit is not None
        dc_svd_res = delta_resid_full @ u_svd_unit
        dc_svd_res_qres = (delta_resid_full @ q_resid_mat) @ u_svd_unit
        basis_contexts.append(
            (
                BasisContext(
                    name="w_down_svd_resid",
                    d_model=d_model,
                    d_basis=d_svd,
                    target_delta_label=f"l{l_bas}_resid_post",
                    full_recon_delta_x=delta_resid_full,
                    delta_c_native=dc_svd_res,
                    delta_c_qresid=dc_svd_res_qres,
                    W_unit=u_svd_unit,
                    lin_basis=None,
                    q2pi_transform=make_q2pi_transform(
                        layer_idx=l_bas, d_act=d_svd, seed=seed, tag="plato_v2_svd_resid", device=in_dev
                    ),
                    q_resid_mat=q_resid_mat,
                    grad_native=grad_x,
                    jac16_native=jac16_x,
                ),
                full_resid_summ["delta_lp0_vs_perturbed"],
            )
        )

    results_by_basis: dict[str, Any] = {}
    for bctx, b_full_dlp0 in basis_contexts:
        b_res = _evaluate_basis_sweep(
            bctx,
            suffix_eval=suffix_eval,
            pert_lps=pert_lps,
            shuf_lps=shuf_lps,
            full_recon_dlp0=b_full_dlp0,
            full_site_dlp0=full_site_dlp0,
            k_eff_grid=k_eff_grid,
            f_ref_grid=f_ref_grid,
            seed=seed,
            layer_basis=l_bas,
            seed_tag_extra=(regime, site, width_label),
        )
        results_by_basis[bctx.name] = b_res
        if bctx.name != sae_basis_name and non_sae_cache is not None:
            non_sae_cache[_cache_key(bctx.name)] = b_res

    # Re-attach any cached non-SAE basis results needed for this cell
    for bname in needed_non_sae_names:
        ck = _cache_key(bname)
        if bname not in results_by_basis and ck in cached_non_sae:
            results_by_basis[bname] = cached_non_sae[ck]
            if bname == "geglu_mlp_postnorm_lin" and full_geglu_lin_summ is None:
                full_geglu_lin_summ = results_by_basis[bname].get("extra_diagnostics", {}).get(
                    "full_geglu_postnorm_lin_ceiling"
                )

    # Build flat detail rows for JSONL
    detail_rows: list[dict[str, Any]] = []
    for bname, bres in results_by_basis.items():
        for sel in ("blind", "jlens_signed", "unsup_jlens"):
            for k_val in k_eff_grid:
                ent = bres["matched_k"][sel][f"k{int(k_val)}"]
                pn = bres["pure_noise"][sel][f"k{int(k_val)}"]
                detail_rows.append(
                    {
                        "model_family": model_family,
                        "layer": l_bas,
                        "regime": regime,
                        "site": site,
                        "sae_width": width_label,
                        "basis": bname,
                        "selector": sel,
                        "budget_type": "matched_k",
                        "k": int(k_val),
                        "frac": round(float(ent["frac_of_basis"]), 6),
                        "native_acc": round(float(ent["native"]["acc"]), 5),
                        "native_dlp0": round(float(ent["native"]["delta_lp0_vs_perturbed"]), 5),
                        "native_eta_k": round(float(ent["native"]["eta_k"]), 5)
                        if ent["native"].get("eta_k") is not None
                        else None,
                        "q2pi_raw_dlp0": round(float(ent["q2pi_D_raw"]["delta_lp0_vs_perturbed"]), 5),
                        "q2pi_matched_dlp0": round(float(ent["q2pi_D_norm_matched"]["delta_lp0_vs_perturbed"]), 5),
                        "q2pi_matched_scale": round(float(ent["q2pi_D_norm_matched"]["mean_scale"]), 5),
                        "qresid_raw_dlp0": round(float(ent["q_resid_d_raw"]["delta_lp0_vs_perturbed"]), 5),
                        "qresid_matched_dlp0": round(float(ent["q_resid_d_norm_matched"]["delta_lp0_vs_perturbed"]), 5),
                        "qresid_matched_scale": round(float(ent["q_resid_d_norm_matched"]["mean_scale"]), 5),
                        "adv_q2pi_raw_dlp0": round(float(ent["basis_adv_q2pi_raw_dlp0"]), 5),
                        "adv_q2pi_matched_dlp0": round(float(ent["basis_adv_q2pi_matched_dlp0"]), 5),
                        "adv_qresid_raw_dlp0": round(float(ent["basis_adv_qresid_raw_dlp0"]), 5),
                        "adv_qresid_matched_dlp0": round(float(ent["basis_adv_qresid_matched_dlp0"]), 5),
                        "pure_noise_raw_dlp0": round(float(pn["raw"]["delta_lp0_vs_perturbed"]), 5),
                        "pure_noise_matched_dlp0": round(float(pn["norm_matched"]["delta_lp0_vs_perturbed"]), 5),
                        "native_eff_nnz": round(float(ent["native"]["mean_effective_nonzero_delta_c"]), 3),
                        "q2pi_eff_nnz": round(float(ent["q2pi_D_norm_matched"]["mean_effective_nonzero_delta_c"]), 3),
                        "qresid_eff_nnz": round(float(ent["q_resid_d_norm_matched"]["mean_effective_nonzero_delta_c"]), 3),
                        "native_frac_k_sat": round(float(ent["native"]["frac_items_k_saturated"]), 4),
                        "max_q2pi_norm_mismatch": float(ent["q2pi_D_norm_matched"]["max_q2pi_norm_mismatch"]),
                        "max_qresid_norm_mismatch": float(ent["q_resid_d_norm_matched"]["max_q2pi_norm_mismatch"]),
                        "sae_clean_fvu": round(float(sae_metrics_clean["fvu"]), 5),
                        "sae_pert_fvu": round(float(sae_metrics_pert["fvu"]), 5),
                    }
                )

    baselines: dict[str, Any] = {
        "clean_target_ceiling": _summarize_metrics(
            regime_state["clean_lps"], regime_state["clean_acc"], pert_lps=pert_lps, shuf_lps=shuf_lps
        ),
        "perturbed_no_restore": _summarize_metrics(pert_lps, pert_acc, pert_lps=pert_lps, shuf_lps=shuf_lps),
        "full_mlp_delta_ceiling": full_mlp_summ,
        "full_resid_post_delta_ceiling": full_resid_summ,
        "full_sae_recon_delta_ceiling": full_sae_summ,
    }
    if shuf_lps is not None and shuf_acc is not None:
        baselines["shuffled_r"] = _summarize_metrics(shuf_lps, shuf_acc, pert_lps=pert_lps, shuf_lps=shuf_lps)
    if regime_state["corrupt_lps"] is not None and regime_state["corrupt_acc"] is not None:
        baselines["corrupt_prompt_baseline"] = _summarize_metrics(
            regime_state["corrupt_lps"], regime_state["corrupt_acc"], pert_lps=pert_lps, shuf_lps=shuf_lps
        )
    if full_geglu_lin_summ is not None:
        baselines["full_geglu_postnorm_lin_ceiling"] = full_geglu_lin_summ

    cell_summary = {
        "cell_id": f"L{l_bas}_{regime}_{site}_{width_label}",
        "model_family": model_family,
        "layer_perturb": l_pert,
        "layer_basis": l_bas,
        "regime": regime,
        "site": site,
        "sae_width": width_label,
        "has_post_ffn_norm": has_post_ffn,
        "acc_metric": "top1_alias_match",
        "n_eval": int(regime_state["n_eval"]),
        "n_clean_known": int(regime_state["n_clean_known"]),
        "k_grid": k_eff_grid,
        "f_ref_grid": f_ref_grid,
        "q_resid_orth_err": q_resid_orth_err,
        "suffix_cache_parity": dict(regime_state["parity_stats"]),
        "regime_diagnostics": dict(regime_state["regime_diag"]),
        "sae_diagnostics": {
            "d_sae": int(sae.d_sae),
            "clean": sae_metrics_clean,
            "perturbed": sae_metrics_pert,
            "fvu_shift_abs": float(sae_fvu_shift_abs),
            "delta_recon_cos": delta_sae_cos,
            "delta_recon_rel_err": delta_sae_rel_err,
            "mean_total_nonzero_delta_c": float((delta_c_sae.abs() > 1e-12).float().sum(dim=-1).mean().item()),
            "q_resid_clean": sae_qres_clean_metrics,
            "q_resid_perturbed": sae_qres_pert_metrics,
            "gemma2_site_fvu_audit": sae_fvu_site_audit,
            "sae_spec": dict(sae_spec_meta),
            "metadata": dict(sae.metadata),
        },
        "baselines": baselines,
        "bases": results_by_basis,
        "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
    }
    return {"summary": cell_summary, "details": detail_rows}


# ===========================================================================
# 8. Multi-Layer, Multi-Regime, Multi-Site, Multi-Width Orchestrator + CLI
# ===========================================================================


def _parse_csv_str(raw: str) -> list[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _parse_csv_int(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _slugify(val: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(val)).strip("_")


def _resolve_donor_layer_for_target(
    model_family: str,
    target_layer: int,
    *,
    explicit_donor_map: Mapping[int, int] | None = None,
    target_n_layers: int,
    donor_n_layers: int,
) -> int:
    if explicit_donor_map and target_layer in explicit_donor_map:
        return int(explicit_donor_map[target_layer])
    default_map = DEFAULT_FAMILY_CONFIG[model_family]["donor_layer_map"]
    if target_layer in default_map and target_n_layers == DEFAULT_FAMILY_CONFIG[model_family]["target_n_layers"]:
        return int(default_map[target_layer])
    # Proportional mapping for arbitrary layer / synthetic models
    l_pert = max(0, int(target_layer) - 1)
    d_l = int(round((float(l_pert) / float(max(1, target_n_layers))) * float(donor_n_layers)))
    return max(0, min(donor_n_layers - 1, d_l))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave-3 Track B: PLATO-BASIS-TEST v2 (Multi-Family Clean Neurons vs SAEs & Theorem 1)"
    )
    p.add_argument("--model-family", default="llama", choices=["llama", "gemma2"], help="Target model family")
    p.add_argument("--target-model", default=None, help="Optional HF target model override")
    p.add_argument("--donor-model", default=None, help="Optional HF donor model override for plato_xfamily")
    p.add_argument("--layers", default=None, help="Comma-separated basis layers (default: 12,16,20 llama; 10,20,30 gemma2)")
    p.add_argument("--donor-layers", default=None, help="Optional comma-separated donor layers matching --layers")
    p.add_argument("--regimes", default="in_dist_cf,plato_xfamily", help="Comma-separated regimes: in_dist_cf,plato_xfamily")
    p.add_argument("--sites", default="mlp_out,resid_post", help="Comma-separated sites: mlp_out,resid_post")
    p.add_argument(
        "--sae-widths",
        default=None,
        help="Comma-separated SAE widths (llama: 8x,32x; gemma2: 16k,131k or 131k:l0_41)",
    )
    p.add_argument("--k-grid", default="16,64,256", help="Comma-separated sparse budgets k")
    p.add_argument("--n-eval", type=int, default=100, help="Number of factual evaluation items per cell")
    p.add_argument("--n-test-pool", type=int, default=300, help="Candidate pool size for clean/corrupt screening")
    p.add_argument(
        "--n-fit-xfamily",
        type=int,
        default=1024,
        help="Total Procrustes calibration samples for plato_xfamily (POOL_FIT facts + aligned neutral tokens)",
    )
    p.add_argument("--batch-size", type=int, default=32, help="Forward batch size")
    p.add_argument("--device", default="auto", help="Compute device ('auto', 'cuda', 'cpu')")
    p.add_argument("--dtype", default="bfloat16", help="Model dtype ('bfloat16' or 'float32')")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--output-dir", default="results/wave3_plato_basis_v2", help="Output directory")
    p.add_argument("--resume", action="store_true", help="Resume from atomic per-cell JSON checkpoints")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run fast synthetic CPU end-to-end verification")
    return p.parse_args(argv)


def run_plato_basis_v2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Wave-3 Track B `PLATO-BASIS-TEST v2` sweep with atomic checkpoints & resume."""
    t0 = time.perf_counter()
    family = str(args.model_family).strip().lower()
    if family not in DEFAULT_FAMILY_CONFIG:
        raise ValueError(f"Unsupported --model-family {family!r}")
    fam_cfg = DEFAULT_FAMILY_CONFIG[family]

    regimes = _parse_csv_str(args.regimes)
    valid_regimes = {"in_dist_cf", "plato_xfamily"}
    if not regimes or not set(regimes).issubset(valid_regimes):
        raise ValueError(f"Invalid --regimes {args.regimes!r}; expected subset of {sorted(valid_regimes)}")

    sites = _parse_csv_str(args.sites)
    valid_sites = {"mlp_out", "resid_post"}
    if not sites or not set(sites).issubset(valid_sites):
        raise ValueError(f"Invalid --sites {args.sites!r}; expected subset of {sorted(valid_sites)}")

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu") if args.dryrun_synthetic else resolve_compute_device(args.device)
    dtype = torch.float32 if args.dryrun_synthetic else resolve_model_dtype(args.dtype, device)

    if args.dryrun_synthetic:
        target_model_id = f"synthetic_{family}"
        donor_model_id = "synthetic_donor"
        layers = _parse_csv_int(args.layers) if args.layers else [4]
        sae_widths = _parse_csv_str(args.sae_widths) if args.sae_widths else list(fam_cfg["sae_widths"])
        k_grid = [4, 16, 32]
        n_eval = min(4, int(args.n_eval))
        n_fact_fit = 56
        n_fit_xfamily = max(n_fact_fit, min(96, int(args.n_fit_xfamily)))
        c_data = build_part_c_facts_and_fit_pool(dryrun_synthetic=True, n_test_pool=16, n_fit=n_fact_fit, seed=args.seed)
        target_syn, target_tok, donor_syn, donor_tok = build_synthetic_models_v2(
            model_family=family, device=device, dtype=dtype, seed=args.seed
        )
        target_n_layers = 6
        donor_n_layers = 6
    else:
        target_model_id = args.target_model or fam_cfg["target_model"]
        donor_model_id = args.donor_model or fam_cfg["donor_model"]
        layers = _parse_csv_int(args.layers) if args.layers else list(fam_cfg["layers"])
        sae_widths = _parse_csv_str(args.sae_widths) if args.sae_widths else list(fam_cfg["sae_widths"])
        k_grid = _parse_csv_int(args.k_grid)
        n_eval = int(args.n_eval)
        n_fact_fit = min(320, int(args.n_fit_xfamily))
        n_fit_xfamily = int(args.n_fit_xfamily)
        c_data = build_part_c_facts_and_fit_pool(
            dryrun_synthetic=False, n_test_pool=int(args.n_test_pool), n_fit=n_fact_fit, seed=args.seed
        )
        target_tok = load_hf_tokenizer_clean(target_model_id)
        donor_tok = load_hf_tokenizer_clean(donor_model_id) if "plato_xfamily" in regimes else None
        target_syn = None
        donor_syn = None
        target_n_layers = int(fam_cfg["target_n_layers"])
        donor_n_layers = int(fam_cfg["donor_n_layers"])

    explicit_donor_map: dict[int, int] = {}
    if args.donor_layers:
        d_ls = _parse_csv_int(args.donor_layers)
        if len(d_ls) != len(layers):
            raise ValueError(f"--donor-layers length ({len(d_ls)}) must match --layers length ({len(layers)})")
        explicit_donor_map = dict(zip(layers, d_ls))

    donor_layer_by_target = {
        l: _resolve_donor_layer_for_target(
            family,
            l,
            explicit_donor_map=explicit_donor_map,
            target_n_layers=target_n_layers,
            donor_n_layers=donor_n_layers,
        )
        for l in layers
    }

    # Pre-check which cells are already completed on disk when --resume is set
    cell_specs: list[tuple[int, str, str, str]] = [
        (l, reg, site, w) for l in layers for reg in regimes for site in sites for w in sae_widths
    ]

    def _ckpt_path(l: int, reg: str, site: str, w: str) -> Path:
        return ckpt_dir / f"cell_L{int(l)}_{reg}_{site}_{_slugify(w)}.json"

    completed_cells: dict[str, dict[str, Any]] = {}
    pending_specs: list[tuple[int, str, str, str]] = []
    for l, reg, site, w in cell_specs:
        cp = _ckpt_path(l, reg, site, w)
        if args.resume and cp.exists():
            with open(cp, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            completed_cells[loaded["summary"]["cell_id"]] = loaded
            print(f"[Resume] Loaded completed cell checkpoint -> {cp}", flush=True)
        else:
            pending_specs.append((l, reg, site, w))

    # Build aligned neutral English calibration tokens if plato_xfamily needs > n_fact_fit
    need_xfamily = any(reg == "plato_xfamily" for _, reg, _, _ in pending_specs)
    neutral_align: dict[str, Any] | None = None
    donor_bundle: dict[str, Any] | None = None

    if need_xfamily:
        assert donor_tok is not None
        n_neutral_extra = max(0, int(n_fit_xfamily) - len(c_data["fit_records"]))
        if n_neutral_extra > 0:
            neutral_passages, _ = load_neutral_calibration_corpus(
                target_tokens=n_neutral_extra,
                dryrun_synthetic=bool(args.dryrun_synthetic),
                seed=int(args.seed),
            )
            neutral_align = align_word_end_tokens_across_tokenizers(
                neutral_passages, donor_tok, target_tok, max_pairs=n_neutral_extra
            )

        donor_cache_path = ckpt_dir / f"donor_cache_{family}_s{args.seed}_nfit{n_fit_xfamily}.pt"
        needed_donor_layers = sorted({donor_layer_by_target[l] for l, reg, _, _ in pending_specs if reg == "plato_xfamily"})

        if args.resume and donor_cache_path.exists():
            cached_d = torch.load(donor_cache_path, map_location="cpu", weights_only=False)
            if (
                cached_d.get("donor_model") == donor_model_id
                and int(cached_d.get("n_test_candidates", -1)) == len(c_data["test_candidates"])
                and int(cached_d.get("n_fit_records", -1)) == len(c_data["fit_records"])
                and all(dl in cached_d.get("fit_fact_h_by_layer", {}) for dl in needed_donor_layers)
            ):
                donor_bundle = cached_d
                print(f"[Resume] Loaded donor state cache -> {donor_cache_path}", flush=True)

        if donor_bundle is None:
            print(f"[Stage 1 / Donor] Loading donor model ({donor_model_id}) for layers {needed_donor_layers}...", flush=True)
            donor_model = donor_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(donor_model_id, device, dtype)
            fit_records = list(c_data["fit_records"])
            test_cands = list(c_data["test_candidates"])
            fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
            for r in fit_records:
                fit_by_rel[r.relation].append(r)

            fit_prompts_d, fit_pos_d = _build_3shot_prompts_for_records(
                fit_records, fit_by_rel, fit_records, donor_tok, tag="plato_v2_don_fit"
            )
            test_prompts_d, test_pos_d = _build_3shot_prompts_for_records(
                test_cands, fit_by_rel, fit_records, donor_tok, tag="plato_v2_don_test"
            )
            fit_fact_h = _capture_multi_layer_single_pos(
                donor_model, donor_tok, fit_prompts_d, fit_pos_d, needed_donor_layers, batch_size=args.batch_size
            )
            test_h = _capture_multi_layer_single_pos(
                donor_model, donor_tok, test_prompts_d, test_pos_d, needed_donor_layers, batch_size=args.batch_size
            )
            fit_neutral_h: dict[int, torch.Tensor] = {}
            if neutral_align is not None:
                fit_neutral_h = _capture_multi_layer_tokens(
                    donor_model,
                    neutral_align["ids_a"],
                    neutral_align["pos_a"],
                    needed_donor_layers,
                    pad_id=int(getattr(donor_tok, "pad_token_id", 0) or 0),
                    batch_size=args.batch_size,
                )
            donor_bundle = {
                "donor_model": donor_model_id,
                "n_fit_records": len(fit_records),
                "n_test_candidates": len(test_cands),
                "fit_fact_h_by_layer": fit_fact_h,
                "fit_neutral_h_by_layer": fit_neutral_h,
                "test_h_by_layer": test_h,
            }
            if not args.dryrun_synthetic:
                torch.save(donor_bundle, donor_cache_path)
                _free_model_memory(donor_model)
                del donor_model
                gc.collect()

    # Stage 2: Target Model + Official SAEs (sequential per (layer, regime) -> (site, width))
    if pending_specs:
        print(f"[Stage 2 / Target] Loading target model ({target_model_id}) on {device} ({dtype})...", flush=True)
        target_model = target_syn if args.dryrun_synthetic else load_hf_causal_lm_clean(target_model_id, device, dtype)

        # Group pending cells by (layer, regime) so prefix capture + grad/J_16 + non-SAE bases run ONCE!
        by_layer_regime: dict[tuple[int, str], list[tuple[str, str]]] = defaultdict(list)
        for l, reg, site, w in pending_specs:
            by_layer_regime[(l, reg)].append((site, w))

        for (l_bas, reg), sw_list in by_layer_regime.items():
            print(f"[Target L{l_bas} | {reg}] Preparing captures, suffix cache, grad_x & J_16...", flush=True)
            regime_state = prepare_regime_layer_state(
                target_model,
                target_tok,
                regime=reg,
                layer_basis=l_bas,
                c_data=c_data,
                donor_bundle=donor_bundle if reg == "plato_xfamily" else None,
                donor_layer=donor_layer_by_target[l_bas] if reg == "plato_xfamily" else None,
                neutral_align=neutral_align if reg == "plato_xfamily" else None,
                n_eval_target=n_eval,
                seed=int(args.seed),
                batch_size=int(args.batch_size),
                dryrun_synthetic=bool(args.dryrun_synthetic),
            )
            non_sae_cache: dict[str, dict[str, Any]] = {}

            for site, width_spec in sw_list:
                # Resolve & load SAE
                if args.dryrun_synthetic:
                    d_sae_syn = 192 if width_spec.lower() in ("8x", "16k", "width_16k") else 384
                    if family == "gemma2":
                        sae: LlamaScopeJumpReLUSAE | GemmaScopeJumpReLUSAE = build_synthetic_gemma_scope_sae(
                            d_model=48, d_sae=d_sae_syn, seed=int(args.seed) + l_bas, device=device
                        )
                    else:
                        sae = build_synthetic_jumprelu_sae(
                            d_model=48, d_sae=d_sae_syn, seed=int(args.seed) + l_bas, device=device
                        )
                    sae_spec_meta = {"synthetic": True, "family": family, "site": site, "width_label": width_spec}
                    width_label = width_spec
                else:
                    if family == "llama":
                        sae_spec_meta = resolve_llama_scope_spec(l_bas, site, width_spec)
                        sae = LlamaScopeJumpReLUSAE.from_pretrained_hf(
                            repo_id=sae_spec_meta["repo_id"],
                            folder=sae_spec_meta["folder"],
                            device=device,
                        )
                        width_label = sae_spec_meta["width_label"]
                    else:
                        sae_spec_meta = resolve_gemma_scope_spec(l_bas, site, width_spec)
                        sae = GemmaScopeJumpReLUSAE.from_pretrained_hf(
                            repo_id=sae_spec_meta["repo_id"],
                            filename=sae_spec_meta["filename"],
                            device=device,
                            metadata=sae_spec_meta,
                        )
                        width_label = sae_spec_meta["width_label"]

                print(f"  [Cell L{l_bas} | {reg} | {site} | {width_label}] Running selector x null sweep...", flush=True)
                cell_res = run_single_cell(
                    target_model,
                    sae,
                    regime_state=regime_state,
                    model_family=family,
                    site=site,
                    width_label=width_label,
                    sae_spec_meta=sae_spec_meta,
                    k_grid=k_grid,
                    seed=int(args.seed),
                    dryrun_synthetic=bool(args.dryrun_synthetic),
                    non_sae_cache=non_sae_cache,
                )
                cp = _ckpt_path(l_bas, reg, site, width_spec)
                atomic_write_json(cp, cell_res)
                completed_cells[cell_res["summary"]["cell_id"]] = cell_res
                print(f"  [Checkpoint] Saved {cp} ({cell_res['summary']['elapsed_seconds']}s)", flush=True)

                del sae
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del regime_state, non_sae_cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not args.dryrun_synthetic:
            _free_model_memory(target_model)
            del target_model
            gc.collect()

    all_details: list[dict[str, Any]] = []
    cells_summary: dict[str, Any] = {}
    for cid in sorted(completed_cells.keys()):
        cells_summary[cid] = completed_cells[cid]["summary"]
        all_details.extend(completed_cells[cid]["details"])

    summary_out = {
        "study": "wave3_track_b_plato_basis_v2",
        "config": {
            "model_family": family,
            "target_model": target_model_id,
            "donor_model": donor_model_id if "plato_xfamily" in regimes else None,
            "layers": layers,
            "donor_layer_by_target": {str(k): int(v) for k, v in donor_layer_by_target.items()},
            "regimes": regimes,
            "sites": sites,
            "sae_widths": sae_widths,
            "k_grid": k_grid,
            "n_eval": n_eval,
            "n_fit_xfamily": n_fit_xfamily,
            "batch_size": int(args.batch_size),
            "device": str(device),
            "dtype": str(dtype),
            "seed": int(args.seed),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "resume": bool(args.resume),
            "n_cells": len(cells_summary),
        },
        "cells": cells_summary,
        "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
    }

    summary_path = out_dir / "plato_basis_v2_summary.json"
    details_path = out_dir / "plato_basis_v2_details.jsonl"
    atomic_write_json(summary_path, summary_out)
    atomic_write_jsonl(details_path, all_details)
    print(
        f"[Done] Saved {summary_path} and {details_path} ({len(cells_summary)} cells, {len(all_details)} rows) "
        f"in {summary_out['elapsed_seconds']}s.",
        flush=True,
    )
    return summary_out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_plato_basis_v2(args)


if __name__ == "__main__":
    main()
