"""Phase XII — Exp 17P: Breaking the Preconditioning vs. Forgetting Pareto Frontier —
Causal Surgical Dissection of Parallel & Serial Hybrid SSM+Attention Models.

Directly tests the sharpest, most falsifiable prediction of Phase XI's
Preconditioning vs. Forgetting Duality Law (Exp 17O):
  - Class I (Self-Normalizing Denominators: Softmax + RWKV-4 1D quotient) stays
    flat under 100x ill-conditioning (kappa=100 MSE 0.23-0.35), yet Softmax
    retains stale pre-shock context (flush = 1.08-1.49, C2 shock tau_1/2 = 14-32).
  - Class II (Unnormalized Selective Linear SSMs: Mamba-1/2, Codestral-7B)
    actively flushes shocks (flush = 0.72-0.85, C2 shock tau_1/2 = 5-8) and solves
    high-dim d=16 C1a (0.37-0.45), yet degrades under kappa=100 (0.54-0.74).

Exp 17P tests 4 independent open-weights Hybrid SSM+Attention families from 3 labs
(BOTH Parallel and Serial Interleaved topologies) on the 100% bit-identical Exp 17O
coordinate-free Jacobian + kappa=1..100 + C1a/C2 t=32 shock + d=8/16/32 + Lorenz-96
battery PLUS native closed-loop robotics (quad2d + arm2link, 64 shock episodes):

  1. TII Falcon-H1-3B-Base (PARALLEL Mamba-2 || Softmax Attention in ALL 32 layers!):
       - hybrid_0mlp         : BOTH Mamba-2 + Softmax Attention, 0% MLPs!
       - mamba_only_0mlp     : ZERO Attention branch -> jumps UP-LEFT to Class II?
       - attn_only_0mlp      : ZERO Mamba-2 branch   -> jumps DOWN-RIGHT to Class I?
       - hybrid_no_sel_0mlp  : Freeze Mamba-2 selectivity (LTI S4) + intact Attention, 0% MLPs!
       - hybrid_intact       : BOTH + intact MLPs (0%-MLP vs intact check)
       - null_no_both_0mlp   : ZERO Attention + Mamba-2 LTI S4, 0% MLPs (causal null!)
  2. Zyphra Zamba2-2.7B (SERIAL Shared-Attention + Mamba-2, L12..25: 3 Attn + 14 Mamba-2):
       - hybrid_0mlp, hybrid_intact, mamba_only_0mlp, hybrid_no_sel_0mlp
  3. IBM Bamba-9B-v2 (SERIAL Sparse-Attention + Mamba-2, L8..19: 2 Full Attn + 10 Mamba-2):
       - hybrid_0mlp, mamba_only_0mlp, hybrid_no_sel_0mlp
  4. IBM Granite-4.0-H-1B-Base (SERIAL Dense Hybrid, L14..27: 2 Full Attn + 12 Mamba-2):
       - hybrid_0mlp, mamba_only_0mlp, hybrid_no_sel_0mlp
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import _eval_cl_env
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    ShuffledHaarLorenz96Task,
    _predict_transfer_model,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    eval_analytical_lds,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.lib.backbones import evict_hf_model_cache
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.tasks import InContextLDSTask, InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. Registry of Hybrid Families & Surgical Interventions
# ---------------------------------------------------------------------------

HYBRID_FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "falcon_h1_3b": {
        "repo": "tiiuae/Falcon-H1-3B-Base",
        "family": "falcon_h1",
        "topology": "parallel",
        "slice": (12, 19),  # 8 parallel layers (8 Mamba-2 || 8 Softmax Attention)
        "lr": 5e-3,
        "pre_rmsnorm": True,
        "modes": (
            "hybrid_0mlp",
            "mamba_only_0mlp",
            "attn_only_0mlp",
            "hybrid_no_sel_0mlp",
            "hybrid_intact",
            "null_no_both_0mlp",
        ),
        "robotics_modes": ("hybrid_0mlp", "mamba_only_0mlp", "attn_only_0mlp"),
    },
    "zamba2_2.7b": {
        "repo": "Zyphra/Zamba2-2.7B",
        "family": "zamba2",
        "topology": "serial_shared",
        "slice": (12, 25),  # 14 layers: 3 shared Attention blocks (12, 18, 24) + 14 Mamba-2
        "lr": 5e-3,
        "pre_rmsnorm": True,
        "modes": (
            "hybrid_0mlp",
            "hybrid_intact",
            "mamba_only_0mlp",
            "hybrid_no_sel_0mlp",
        ),
        "robotics_modes": ("hybrid_0mlp", "mamba_only_0mlp"),
    },
    "granite4_h_1b": {
        "repo": "ibm-granite/granite-4.0-h-1b-base",
        "family": "granitemoehybrid",
        "topology": "serial_interleaved",
        "slice": (14, 27),  # 14 layers: 2 full Attention (15, 25) + 12 Mamba-2
        "lr": 5e-3,
        "pre_rmsnorm": True,
        "modes": (
            "hybrid_0mlp",
            "mamba_only_0mlp",
            "hybrid_no_sel_0mlp",
        ),
        "robotics_modes": ("hybrid_0mlp",),
    },
    "bamba_9b": {
        "repo": "ibm-ai-platform/Bamba-9B-v2",
        "family": "bamba",
        "topology": "serial_sparse",
        "slice": (8, 19),  # 12 layers: 2 full Attention (9, 18) + 10 Mamba-2
        "lr": 5e-3,
        "pre_rmsnorm": True,
        "modes": (
            "hybrid_0mlp",
            "mamba_only_0mlp",
            "hybrid_no_sel_0mlp",
        ),
        "robotics_modes": ("hybrid_0mlp",),
    },
}

ALL_HYBRID_FAMILIES: tuple[str, ...] = (
    "falcon_h1_3b",
    "zamba2_2.7b",
    "granite4_h_1b",
    "bamba_9b",
)

VALID_MODES: tuple[str, ...] = (
    "hybrid_0mlp",
    "hybrid_intact",
    "mamba_only_0mlp",
    "attn_only_0mlp",
    "hybrid_no_sel_0mlp",
    "null_no_both_0mlp",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Exact 1-Chunk Mamba-2 SSD Dual Matmul & Calibrated LTI S4 Knockout
# ---------------------------------------------------------------------------


def _apply_conv1d_silu(mixer: nn.Module, xBC: Tensor) -> Tensor:
    """Exact causal depthwise conv1d + activation matching HF Mamba-2 mixers."""
    T = int(xBC.shape[1])
    y = mixer.conv1d(xBC.transpose(1, 2))[..., :T]
    act = getattr(mixer, "activation", "silu")
    if act in ("silu", "swish", None):
        y = F.silu(y)
    elif act == "gelu":
        y = F.gelu(y)
    return y.transpose(1, 2)


def _project_mamba2_inputs(mixer: nn.Module, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Run input scaling + in_proj + optional mup_vector + split into (gate, xBC, dt_raw)."""
    x = h
    if hasattr(mixer, "ssm_in_multiplier"):
        x = x * mixer.ssm_in_multiplier
    proj = mixer.in_proj(x)
    if hasattr(mixer, "mup_vector"):
        proj = proj * mixer.mup_vector
    return proj.split(
        [int(mixer.intermediate_size), int(mixer.conv_dim), int(mixer.num_heads)],
        dim=-1,
    )


def _fast_hybrid_mamba2_mixer(
    mixer: nn.Module,
    h: Tensor,
    *,
    lti_stats: dict[str, Tensor] | None = None,
) -> Tensor:
    """Exact 1-chunk Structured State Space Duality (SSD) forward across ALL 4 Hybrid
    Mamba-2 mixer classes (FalconH1Mixer, Zamba2MambaMixer, BambaMixer, GraniteMoeHybridMambaLayer).

    - Matches stock HF ``mamba2_scan_forward`` to ``< 1e-5`` max_abs_diff with 14,000x less VRAM.
    - When ``lti_stats`` is provided, freezes ``(dt_raw, B, C)`` to strictly constant calibrated
      LTI S4 tensors (0% future leak, exact selectivity knockout!).
    """
    dtype = h.dtype
    B_sz, T, _ = h.shape
    gate, xBC_pre, dt_raw = _project_mamba2_inputs(mixer, h)
    xBC = _apply_conv1d_silu(mixer, xBC_pre)
    H = int(mixer.num_heads)
    P = int(mixer.head_dim)
    G = int(mixer.n_groups)
    N = int(mixer.ssm_state_size)
    x, B_mat, C_mat = torch.split(xBC, [int(mixer.intermediate_size), G * N, G * N], dim=-1)

    if lti_stats is not None:
        dt_raw = lti_stats["dt_raw"].to(device=h.device, dtype=dt_raw.dtype).view(1, 1, H).expand(B_sz, T, H)
        B_mat = lti_stats["B_mat"].to(device=h.device, dtype=B_mat.dtype).view(1, 1, G * N).expand(B_sz, T, G * N)
        C_mat = lti_stats["C_mat"].to(device=h.device, dtype=C_mat.dtype).view(1, 1, G * N).expand(B_sz, T, G * N)

    dt = F.softplus(dt_raw.float() + mixer.dt_bias.float())
    lo_dt, hi_dt = mixer.time_step_limit
    dt = dt.clamp(min=float(lo_dt), max=float(hi_dt))
    A = -torch.exp(mixer.A_log.float())  # [H]

    x_hp = x.float().view(B_sz, T, H, P)
    B_hn = B_mat.float().view(B_sz, T, G, N).repeat_interleave(H // G, dim=2)
    C_hn = C_mat.float().view(B_sz, T, G, N).repeat_interleave(H // G, dim=2)

    a_cs = torch.cumsum(dt * A[None, None, :], dim=1)  # [B, T, H]
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))
    diff = (a_cs[:, :, None, :] - a_cs[:, None, :, :]).masked_fill(~causal[None, :, :, None], -1e9)
    L_mat = torch.exp(diff) * causal[None, :, :, None].to(torch.float32)

    CB = torch.einsum("bthn,bshn->btsh", C_hn, B_hn)
    M = CB * L_mat
    y = torch.einsum("btsh,bshp->bthp", M, x_hp * dt.unsqueeze(-1))
    y = y + mixer.D.float()[None, None, :, None] * x_hp
    y = y.reshape(B_sz, T, int(mixer.intermediate_size))

    if getattr(mixer, "mamba_rms_norm", True) and hasattr(mixer, "norm") and mixer.norm is not None:
        y = mixer.norm(y.to(dtype), gate)
    else:
        y = (y * F.silu(gate.float())).to(dtype)
    return mixer.out_proj(y.to(dtype))


@torch.no_grad()
def _calibrate_mixer_lti_stats(
    mixer: nn.Module,
    d_model: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 17901,
) -> dict[str, Tensor]:
    """Compute strictly fixed input-independent (dt_raw, B_mat, C_mat) calibration constants
    on stationary Gaussian probes so ``no_selectivity`` has ZERO batch/sequence leak!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    probe = torch.randn(4, 16, int(d_model), generator=gen).to(device=device, dtype=dtype)
    _, xBC_pre, dt_raw = _project_mamba2_inputs(mixer, probe)
    xBC = _apply_conv1d_silu(mixer, xBC_pre)
    G = int(mixer.n_groups)
    N = int(mixer.ssm_state_size)
    _, B_mat, C_mat = torch.split(xBC, [int(mixer.intermediate_size), G * N, G * N], dim=-1)
    # Use RMS-preserving constant unit-direction vector if mean is near zero so LTI state stays alive
    b_mean = B_mat.float().mean(dim=(0, 1))
    c_mean = C_mat.float().mean(dim=(0, 1))
    b_rms = float(B_mat.float().pow(2).mean().sqrt().item())
    c_rms = float(C_mat.float().pow(2).mean().sqrt().item())
    if float(b_mean.pow(2).mean().sqrt().item()) < 0.1 * b_rms:
        b_mean = torch.full_like(b_mean, b_rms)
    if float(c_mean.pow(2).mean().sqrt().item()) < 0.1 * c_rms:
        c_mean = torch.full_like(c_mean, c_rms)
    return {
        "dt_raw": dt_raw.float().mean(dim=(0, 1)).cpu(),
        "B_mat": b_mean.cpu(),
        "C_mat": c_mean.cpu(),
    }


def _make_causal_4d_mask(T: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Additive 4D causal attention mask ``[1, 1, T, T]`` (0 for allowed, -inf for future)."""
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((T, T), neg_inf, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# 3. Unified FrozenHybridSlice With Mode Switching (Zero Weight Mutation!)
# ---------------------------------------------------------------------------


class FrozenHybridSlice(nn.Module):
    """Frozen layer-band wrapper over any of the 4 native HF Hybrid SSM+Attention models
    (``falcon_h1``, ``zamba2``, ``bamba``, ``granitemoehybrid``) with non-mutating
    surgical mode switching across ``VALID_MODES``.
    """

    def __init__(
        self,
        full_model: nn.Module,
        *,
        family: str,
        start: int,
        end: int,
        mode: str = "hybrid_0mlp",
        compute_dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        super().__init__()
        if family not in ("falcon_h1", "zamba2", "bamba", "granitemoehybrid"):
            raise ValueError(f"Unsupported hybrid family: {family!r}")
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode!r}")

        base = getattr(full_model, "model", full_model)
        self.family = str(family)
        self.start = int(start)
        self.end = int(end)
        self.mode = str(mode)
        self.compute_dtype = compute_dtype
        self.hidden_dim = int(full_model.config.hidden_size)
        self.hidden_size = self.hidden_dim
        self.d_model = self.hidden_dim

        # Extract exact slice layers & rotary_emb onto target device/dtype (deep-copied; keep rotary_emb strictly fp32!)
        self.layers = nn.ModuleList([copy.deepcopy(base.layers[i]) for i in range(self.start, self.end + 1)])
        raw_rot = getattr(base, "rotary_emb", None)
        self.rotary_emb = copy.deepcopy(raw_rot) if raw_rot is not None else None
        self.use_mem_rope = bool(getattr(full_model.config, "use_mem_rope", True))

        self.layers.to(device=device, dtype=compute_dtype)
        if self.rotary_emb is not None:
            self.rotary_emb.to(device=device, dtype=torch.float32)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

        # Precompute strictly causal LTI S4 calibration constants for every Mamba-2 mixer in slice
        self._lti_stats: dict[int, dict[str, Tensor]] = {}
        for local_i, layer in enumerate(self.layers):
            mixer = self._get_layer_mamba_mixer(layer)
            if mixer is not None:
                self._lti_stats[local_i] = _calibrate_mixer_lti_stats(
                    mixer, self.hidden_dim, device=device, dtype=compute_dtype, seed=17901 + local_i * 13
                )

    def train(self, mode: bool = True) -> "FrozenHybridSlice":
        return super().train(False)

    def _get_layer_mamba_mixer(self, layer: nn.Module) -> nn.Module | None:
        if self.family == "falcon_h1":
            return getattr(layer, "mamba", None)
        if self.family == "zamba2":
            if hasattr(layer, "mamba_decoder"):
                return layer.mamba_decoder.mamba
            return getattr(layer, "mamba", None)
        if self.family == "bamba":
            return layer.mamba if getattr(layer, "block_type", "") == "linear_attention" else None
        if self.family == "granitemoehybrid":
            return getattr(layer, "mamba", None)
        return None

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = str(mode)

    def _mode_flags(self) -> tuple[bool, bool, bool, bool]:
        """Return ``(use_mamba, use_attn, use_mlp, freeze_mamba_sel)``."""
        m = self.mode
        if m == "hybrid_0mlp":
            return True, True, False, False
        if m == "hybrid_intact":
            return True, True, True, False
        if m == "mamba_only_0mlp":
            return True, False, False, False
        if m == "attn_only_0mlp":
            return False, True, False, False
        if m == "hybrid_no_sel_0mlp":
            return True, True, False, True
        if m == "null_no_both_0mlp":
            return True, False, False, True
        raise ValueError(f"Unknown mode {m!r}")

    def _run_self_attn(
        self,
        attn_mod: nn.Module,
        h_in: Tensor,
        position_ids: Tensor,
        pos_emb: tuple[Tensor, Tensor] | None,
        *,
        layer_idx: int | None = None,
    ) -> Tensor:
        # Pass attention_mask=None so HF SDPA dispatches native FlashAttention/cuDNN is_causal=True
        # (avoids CUDA MemEfficient SDPA odd-length bias alignment errors on T=33/129 and is 3x faster!)
        kwargs: dict[str, Any] = {
            "hidden_states": h_in,
            "attention_mask": None,
            "position_embeddings": pos_emb,
            "use_cache": False,
        }
        if self.family == "zamba2":
            kwargs["layer_idx"] = int(layer_idx)
        elif self.family in ("falcon_h1", "bamba"):
            kwargs["position_ids"] = position_ids
        out = attn_mod(**kwargs)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, hidden_states: Tensor, position_ids: Tensor | None = None) -> Tensor:
        in_dtype = hidden_states.dtype
        h = hidden_states.to(dtype=self.compute_dtype)
        orig_h = h.clone()
        B_sz, T, _ = h.shape
        device = h.device

        if position_ids is None:
            position_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)
        else:
            position_ids = position_ids.to(device=device, dtype=torch.long)
            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)
        pos_emb = None
        if self.rotary_emb is not None and (self.family != "zamba2" or self.use_mem_rope):
            pos_emb = self.rotary_emb(h, position_ids=position_ids)

        use_mamba, use_attn, use_mlp, freeze_sel = self._mode_flags()

        for local_i, layer in enumerate(self.layers):
            global_idx = self.start + local_i
            lti = self._lti_stats.get(local_i) if freeze_sel else None

            if self.family == "falcon_h1":
                residual = h
                h_ln = layer.input_layernorm(h)
                delta = torch.zeros_like(h)
                if use_mamba:
                    m_out = _fast_hybrid_mamba2_mixer(layer.mamba, h_ln, lti_stats=lti)
                    delta = delta + m_out * layer.ssm_out_multiplier
                if use_attn:
                    a_out = self._run_self_attn(
                        layer.self_attn,
                        h_ln * layer.attention_in_multiplier,
                        position_ids,
                        pos_emb,
                    )
                    delta = delta + a_out * layer.attn_out_multiplier
                h = residual + delta
                if use_mlp:
                    h = h + layer.feed_forward(layer.pre_ff_layernorm(h))

            elif self.family == "zamba2":
                if hasattr(layer, "shared_transformer"):
                    t_out: Tensor | None = None
                    if use_attn:
                        st = layer.shared_transformer
                        cat = torch.cat([h, orig_h], dim=-1)
                        cat = st.input_layernorm(cat)
                        t_out = self._run_self_attn(
                            st.self_attn, cat, position_ids, pos_emb, layer_idx=global_idx
                        )
                        if use_mlp:
                            t_out = st.feed_forward(st.pre_ff_layernorm(t_out), global_idx)
                        t_out = layer.linear(t_out)
                    m_dec = layer.mamba_decoder
                    residual = h
                    h_in = h + t_out if t_out is not None else h
                    if use_mamba:
                        h_ln = m_dec.input_layernorm(h_in)
                        m_out = _fast_hybrid_mamba2_mixer(m_dec.mamba, h_ln, lti_stats=lti)
                        h = residual + m_out
                    else:
                        h = h_in
                else:
                    if use_mamba:
                        residual = h
                        h_ln = layer.input_layernorm(h)
                        m_out = _fast_hybrid_mamba2_mixer(layer.mamba, h_ln, lti_stats=lti)
                        h = residual + m_out

            elif self.family == "bamba":
                residual = h
                h_ln = layer.input_layernorm(h)
                if layer.block_type == "linear_attention":
                    if use_mamba:
                        h = residual + _fast_hybrid_mamba2_mixer(layer.mamba, h_ln, lti_stats=lti)
                elif layer.block_type == "full_attention":
                    if use_attn:
                        a_out = self._run_self_attn(
                            layer.self_attn, h_ln, position_ids, pos_emb
                        )
                        h = residual + a_out
                if use_mlp:
                    h = h + layer.feed_forward(layer.pre_ff_layernorm(h))

            elif self.family == "granitemoehybrid":
                residual = h
                h_ln = layer.input_layernorm(h)
                delta = None
                if layer.mamba is not None:
                    if use_mamba:
                        delta = _fast_hybrid_mamba2_mixer(layer.mamba, h_ln, lti_stats=lti)
                else:
                    if use_attn:
                        delta = self._run_self_attn(
                            layer.self_attn, h_ln, position_ids, pos_emb
                        )
                if delta is not None:
                    h = residual + delta * layer.residual_multiplier
                if use_mlp:
                    h_mlp = layer.post_attention_layernorm(h)
                    if getattr(layer, "has_experts", False):
                        m_out = layer.block_sparse_moe(h_mlp) + layer.shared_mlp(h_mlp)
                    else:
                        m_out = layer.shared_mlp(h_mlp)
                    h = h + m_out * layer.residual_multiplier

        return h.to(dtype=in_dtype)


# ---------------------------------------------------------------------------
# 4. Synthetic Tiny Hybrid Builders (for Gate-2 CPU Parity & Dry Runs)
# ---------------------------------------------------------------------------


def build_synthetic_hybrid_model(family: str, *, seed: int = 17801) -> nn.Module:
    """Build a deterministic tiny HF Hybrid CausalLM for CPU Gate-2 testing."""
    from transformers import (
        BambaConfig,
        BambaForCausalLM,
        FalconH1Config,
        FalconH1ForCausalLM,
        GraniteMoeHybridConfig,
        GraniteMoeHybridForCausalLM,
        Zamba2Config,
        Zamba2ForCausalLM,
    )

    torch.manual_seed(int(seed))
    if family == "falcon_h1":
        cfg = FalconH1Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            mamba_d_ssm=32, mamba_n_heads=4, mamba_d_head=8, mamba_d_state=8,
            mamba_d_conv=4, mamba_n_groups=1,
        )
        return FalconH1ForCausalLM(cfg).eval()
    if family == "zamba2":
        cfg = Zamba2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=4, attention_hidden_size=64,
            layers_block_type=["mamba", "hybrid", "mamba", "hybrid"],
            n_mamba_heads=4, mamba_d_state=8, mamba_d_conv=4, mamba_expand=2,
            mamba_ngroups=1, num_mem_blocks=1, use_shared_attention_adapter=False,
            use_mem_rope=True,
        )
        return Zamba2ForCausalLM(cfg).eval()
    if family == "bamba":
        cfg = BambaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, attn_layer_indices=[1],
            mamba_n_heads=4, mamba_d_head=8, mamba_d_state=8, mamba_d_conv=4,
            mamba_n_groups=1, mamba_expand=1,
        )
        return BambaForCausalLM(cfg).eval()
    if family == "granitemoehybrid":
        cfg = GraniteMoeHybridConfig(
            vocab_size=64, hidden_size=32, shared_intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2,
            layer_types=["mamba", "attention", "mamba"],
            mamba_n_heads=4, mamba_d_head=8, mamba_d_state=8, mamba_d_conv=4,
            mamba_n_groups=1, mamba_expand=1, num_local_experts=0,
        )
        return GraniteMoeHybridForCausalLM(cfg).eval()
    raise ValueError(f"Unknown hybrid family {family!r}")


def load_hybrid_full_model(family_key: str, *, compute_dtype: torch.dtype, dry: bool) -> nn.Module:
    spec = HYBRID_FAMILY_SPECS[family_key]
    if dry:
        return build_synthetic_hybrid_model(spec["family"], seed=17801 + abs(hash(family_key)) % 97)
    from transformers import AutoModelForCausalLM

    print(f"[Exp17P] Loading pretrained {spec['repo']} ({compute_dtype})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"],
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 5. Native Closed-Loop Robotics Probe (quad2d + arm2link, 64 Shock Episodes)
# ---------------------------------------------------------------------------


def _eval_native_robotics(
    bb: nn.Module,
    *,
    device: torch.device,
    pre_rmsnorm: bool,
    dry: bool,
    tag: str,
) -> dict[str, Any]:
    envs = {
        "quad2d": CLQuad2DEnv(),
        "arm2link": CLArm2LinkEnv(),
    }
    res: dict[str, Any] = {}
    n_rounds = 1 if dry else 4
    init_steps = 4 if dry else 1200
    dagger_steps = 2 if dry else 400
    n_rollout = 4 if dry else 48
    n_eval_eps = 4 if dry else 64
    bs = 4 if dry else 32

    for ename, env in envs.items():
        m = LinearTransferModel(
            bb,
            input_dim=env.input_dim,
            output_dim=env.output_dim,
            loss_kind="mse",
            pre_readout_rmsnorm=pre_rmsnorm,
            init_seed=17950 + abs(hash((tag, ename))) % 97,
        ).to(device)
        train_closed_loop_dagger(
            m, env, device=device,
            n_rounds=n_rounds, init_steps=init_steps, dagger_steps=dagger_steps,
            batch_size=bs, n_rollout_eps=n_rollout, lr=2e-3,
            seed=17960, verbose=False,
        )
        ev = _eval_cl_env(env, m, device=device, n_eval_eps=n_eval_eps, seed=18430)
        res[ename] = ev
        print(
            f"    [Robotics {tag} | {ename}] post_shock_rmse={ev['post_shock_rmse']:.4f} "
            f"crash={ev['crash_rate']*100:.0f}%",
            flush=True,
        )
        del m
        _cleanup_mem()
    return res


# ---------------------------------------------------------------------------
# 6. Main Runner (100% Bit-Identical Exp 17O Probes + Robotics)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Phase XII — Exp 17P: Hybrid SSM+Attention Pareto Frontier Dissection"
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--families", type=str, default=",".join(ALL_HYBRID_FAMILIES))
    p.add_argument("--exp17o-probe-dir", type=Path, default=None,
                   help="Optional Exp 17O probe_arrays dir for direct cross-paradigm Jacobian cosines.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--n-jac", type=int, default=24)
    p.add_argument("--skip-robotics", action="store_true")
    p.add_argument("--force-pre-rmsnorm", type=str, default="auto", choices=["auto", "true", "false"],
                   help="Force pre_readout_rmsnorm (auto/true/false) for matched-hyperparam ablation controls.")
    p.add_argument("--evict-cache", action="store_true")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "models"
    items_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    s3_sync_uri: str | None = args.s3_sync_prefix
    if s3_sync_uri and not s3_sync_uri.startswith("s3://"):
        s3_sync_uri = f"s3://pg-lineage-769063704696/{s3_sync_uri.lstrip('/')}"
    args.s3_sync_prefix = s3_sync_uri

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    # EXACT same dimensions, lengths, and seeds as Phase XI (Exp 17O)!
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    d_l96 = 8 if args.dry else 16
    scale_dims = (4, 8) if args.dry else (8, 16, 32)
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else int(args.n_eval)
    n_jac = 4 if args.dry else int(args.n_jac)
    train_steps = 4 if args.dry else int(args.train_steps)
    batch_size = 4 if args.dry else int(args.batch_size)
    min_t_jac = 4 if args.dry else 8

    print("[Exp17P] Building bit-identical Exp 17O coordinate-free probe suites...", flush=True)
    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(
        16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201
    )
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)

    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(
        n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211
    )
    kappa_batches: dict[str, tuple[Any, Tensor, Tensor, Tensor]] = {}
    for ki, kap in enumerate(kappas):
        kappa_batches[f"k{int(kap)}"] = sample_anisotropic_c1a(
            n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13
        )
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(
        n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251
    )
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(
        n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261
    )

    algo_jacs: dict[str, Tensor] = {}
    algo_preds_jac: dict[str, Tensor] = {}
    algo_summary: dict[str, Any] = {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds_jac[algo] = p_j
        algo_jacs[algo] = j_all[:n_jac]

    rls_jac_ref = algo_jacs["rls_exact"]
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        jac_stats = analyze_jacobian_physics(algo_jacs[algo], rls_jac_ref, min_t=min_t_jac)
        k_mse = {}
        for kkey, (_, xk, yk, _) in kappa_batches.items():
            pk, _ = eval_analytical_c1a(algo, xk, yk, **hp)
            k_mse[kkey] = float(((pk[:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2).mean().item())
        p_sh, j_sh = eval_analytical_c1a(algo, xs_sh, ys_sh, **hp)
        sh_stats = compute_shock_metrics(p_sh, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=j_sh[:n_jac])
        algo_summary[algo] = {"hparams": algo_hparams[algo], "jacobian": jac_stats, "kappa_mse": k_mse, "shock_c1a": sh_stats}

    lds_algo_summary = {
        lalgo: compute_shock_metrics(eval_analytical_lds(lalgo, xs_c2_sh, xtgt_c2_sh, alpha=0.05), xtgt_c2_sh, shock_step=shock_t)
        for lalgo in ("rls_lds", "ff_rls_lds_090", "ff_rls_lds_080", "persistence")
    }

    # Optional Phase XI reference Jacobians for immediate cross-paradigm cosine alignment
    ref_17o_jacs: dict[str, Tensor] = {}
    if args.exp17o_probe_dir is not None and args.exp17o_probe_dir.is_dir():
        for npz_p in sorted(args.exp17o_probe_dir.glob("*.npz")):
            z = np.load(npz_p)
            j_ref = torch.from_numpy(z["jac"])
            if tuple(j_ref.shape) == (n_jac, n_jac_len, n_jac_len):
                ref_17o_jacs[npz_p.stem] = j_ref

    l96_train = ShuffledHaarLorenz96Task(
        d=d_l96, pool_size=32 if args.dry else 1024, pool_length=16 if args.dry else 64,
        pool_seed=17281, pool_device=str(device),
    )
    l96_eval = ShuffledHaarLorenz96Task(
        d=d_l96, pool_size=32 if args.dry else 256, pool_length=16 if args.dry else 64,
        pool_seed=17299, pool_device=str(device),
    )
    c1a_base_task = InContextLinearRegressionTask(d=d_c1a, noise_std=0.1)
    c2_base_task = InContextLDSTask(d=d_c2)
    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    y_true_j = ys_jac.squeeze(-1)[:, min_t_jac:]

    # ---- Run Model-Grouped Surgical Dissections ----
    family_keys = [f.strip() for f in args.families.split(",") if f.strip()]
    results: dict[str, Any] = {}
    hybrid_jacs: dict[str, Tensor] = {}
    hybrid_preds_jac: dict[str, Tensor] = {}

    for fkey in family_keys:
        if fkey not in HYBRID_FAMILY_SPECS:
            raise ValueError(f"Unknown hybrid family key {fkey!r}; valid={list(HYBRID_FAMILY_SPECS)}")
        spec = HYBRID_FAMILY_SPECS[fkey]
        modes = spec["modes"]
        tags_for_fam = [f"{fkey}__{m}" for m in modes]

        # Check if all modes for this family are already finished under --resume
        if args.resume and all(is_valid_json(items_dir / f"{t}.json") and (arrays_dir / f"{t}.npz").is_file() for t in tags_for_fam):
            print(f"[Exp17P] Skipping completed family {fkey} (--resume)", flush=True)
            for t in tags_for_fam:
                results[t] = json.loads((items_dir / f"{t}.json").read_text(encoding="utf-8"))
                z = np.load(arrays_dir / f"{t}.npz")
                hybrid_jacs[t] = torch.from_numpy(z["jac"])
                hybrid_preds_jac[t] = torch.from_numpy(z["preds_jac"])
            continue

        # Load pretrained hybrid model ONCE, slice cleanly onto GPU, free full model immediately!
        full_model = load_hybrid_full_model(fkey, compute_dtype=compute_dtype, dry=args.dry)
        lo, hi = (0, len(full_model.model.layers) - 1) if args.dry else spec["slice"]
        bb = FrozenHybridSlice(
            full_model,
            family=spec["family"],
            start=lo,
            end=hi,
            mode="hybrid_0mlp",
            compute_dtype=compute_dtype,
            device=device,
        )
        del full_model
        _cleanup_mem()

        for mode in modes:
            tag = f"{fkey}__{mode}"
            mpath = items_dir / f"{tag}.json"
            apath = arrays_dir / f"{tag}.npz"
            if args.resume and is_valid_json(mpath) and apath.is_file():
                print(f"[Exp17P] Skipping completed {tag} (--resume)", flush=True)
                results[tag] = json.loads(mpath.read_text(encoding="utf-8"))
                z = np.load(apath)
                hybrid_jacs[tag] = torch.from_numpy(z["jac"])
                hybrid_preds_jac[tag] = torch.from_numpy(z["preds_jac"])
                continue

            t_m = time.time()
            bb.set_mode(mode)
            lr = 1e-2 if args.dry else float(spec["lr"])
            # Lesson #94(a): avoid pre_rmsnorm saddle on pure Softmax Attention branch!
            if args.force_pre_rmsnorm == "false":
                pre_rms = False
                lr = 1e-2 if not args.dry else 1e-2
            elif args.force_pre_rmsnorm == "true":
                pre_rms = True
            else:
                pre_rms = False if mode == "attn_only_0mlp" else bool(spec["pre_rmsnorm"])
                if mode == "attn_only_0mlp" and not args.dry:
                    lr = 1e-2
            print(f"\n[Exp17P] === Evaluating {tag} (slice=[{lo},{hi}], pre_rms={pre_rms}, lr={lr:.1e}) ===", flush=True)

            # A. Fit C1a adapter with automatic saddle-escape retry (also tries pre_rmsnorm flip!)
            c1a_mod, c1a_ev = _fit_and_eval_adapter(
                bb, c1a_base_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr, pre_readout_rmsnorm=pre_rms, seed=17301, dry=args.dry,
            )
            if not args.dry and mode != "null_no_both_0mlp" and float(c1a_ev["eval_l64"]) > 0.65:
                alt_rms = not pre_rms
                alt_lr = 1e-2 if not alt_rms else 5e-3
                print(f"  [{tag}] C1a={c1a_ev['eval_l64']:.4f} > 0.65; retrying with pre_rms={alt_rms}, lr={alt_lr:.1e}...", flush=True)
                c1a_mod2, c1a_ev2 = _fit_and_eval_adapter(
                    bb, c1a_base_task, device=device, train_steps=int(train_steps * 1.2), batch_size=batch_size,
                    lr=alt_lr, pre_readout_rmsnorm=alt_rms, seed=17377, dry=args.dry,
                )
                if float(c1a_ev2["eval_l64"]) < float(c1a_ev["eval_l64"]):
                    c1a_mod, c1a_ev, pre_rms, lr = c1a_mod2, c1a_ev2, alt_rms, alt_lr

            # B. Exact Coordinate-Free Jacobian J_{t,s}
            p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
                c1a_mod, b_jac, d=d_c1a, device=device, eps=0.02,
                eval_batch_size=min(32, max(8, batch_size)), jac_episodes=n_jac,
            )
            jac_stats = analyze_jacobian_physics(jac_m, rls_jac_ref, min_t=min_t_jac)
            hybrid_jacs[tag] = jac_m
            hybrid_preds_jac[tag] = p_j

            err_m = (p_j[:, min_t_jac:] - y_true_j).reshape(-1)
            jm_flat = jac_m[:, valid_tril].reshape(-1)
            jac_cos_vs_algos: dict[str, float] = {}
            err_corr_vs_algos: dict[str, float] = {}
            for algo in ANALYTICAL_ALGOS:
                err_a = (algo_preds_jac[algo][:, min_t_jac:] - y_true_j).reshape(-1)
                ec = float(torch.corrcoef(torch.stack([err_m, err_a]))[0, 1].item()) if err_m.std() > 1e-8 and err_a.std() > 1e-8 else 0.0
                err_corr_vs_algos[algo] = ec if math.isfinite(ec) else 0.0
                ja_flat = algo_jacs[algo][:, valid_tril].reshape(-1)
                cos = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
                jac_cos_vs_algos[algo] = cos if math.isfinite(cos) else 0.0

            jac_cos_vs_17o: dict[str, float] = {}
            for rname, jref in ref_17o_jacs.items():
                jr_flat = jref[:, valid_tril].reshape(-1)
                cos = float((jm_flat @ jr_flat) / (jm_flat.norm() * jr_flat.norm()).clamp_min(1e-12))
                jac_cos_vs_17o[rname] = round(cos if math.isfinite(cos) else 0.0, 5)

            # C. Zero-Shot OOD Ill-Conditioned Stress (kappa in {1, 5, 20, 100})
            k_mse: dict[str, float] = {}
            preds_k: dict[str, Tensor] = {}
            for kkey, (bk, _, yk, _) in kappa_batches.items():
                pk, _ = extract_neural_c1a_preds_and_jacobian(
                    c1a_mod, bk, d=d_c1a, device=device, eps=0.02,
                    eval_batch_size=min(32, max(8, batch_size)), jac_episodes=0,
                )
                preds_k[kkey] = pk
                yt_k = yk.squeeze(-1)[:, min_t_jac:]
                k_mse[kkey] = float(((pk[:, min_t_jac:] - yt_k) ** 2).mean().item())

            # D. Non-Stationary Mid-Context Shock C1a + Shock Jacobian Flush Ratio!
            p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
                c1a_mod, b_shock_c1a, d=d_c1a, device=device, eps=0.02,
                eval_batch_size=min(32, max(8, batch_size)), jac_episodes=min(12, n_jac),
            )
            shock_c1a_stats = compute_shock_metrics(p_sh_c1a, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a)
            del c1a_mod

            # E. Non-Stationary Mid-Context Shock C2 LDS (A_1 -> A_2 at t=32)
            c2_mod, c2_ev = _fit_and_eval_adapter(
                bb, c2_base_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr, pre_readout_rmsnorm=pre_rms, seed=17311, dry=args.dry,
            )
            c2_mod.eval()
            p_c2_chunks: list[Tensor] = []
            with torch.no_grad():
                for i in range(0, n_eval, max(8, batch_size)):
                    out = _predict_transfer_model(c2_mod, b_shock_c2.inputs[i : i + max(8, batch_size)].to(device))
                    p_c2_chunks.append(out[:, 1:, :].float().cpu())
            p_sh_c2 = torch.cat(p_c2_chunks, dim=0)
            shock_c2_stats = compute_shock_metrics(p_sh_c2, xtgt_c2_sh, shock_step=shock_t)
            del c2_mod

            # F. High-Dim Scaling (d=8, 16, 32) & 16-Mode Chaotic Lorenz-96
            dim_scaling: dict[str, dict[str, float]] = {
                f"d{d_c1a}": {"eval_l16": float(c1a_ev["eval_l16"]), "eval_l64": float(c1a_ev["eval_l64"])}
            }
            for sd in scale_dims:
                if sd == d_c1a:
                    continue
                t_sd = InContextLinearRegressionTask(d=sd, noise_std=0.1)
                _, ev_sd = _fit_and_eval_adapter(
                    bb, t_sd, device=device, train_steps=train_steps, batch_size=batch_size,
                    lr=lr, pre_readout_rmsnorm=pre_rms, seed=17320 + sd, dry=args.dry,
                )
                dim_scaling[f"d{sd}"] = {"eval_l16": float(ev_sd["eval_l16"]), "eval_l64": float(ev_sd["eval_l64"])}

            _, l96_ev = _fit_and_eval_adapter(
                bb, l96_train, eval_task=l96_eval, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr, pre_readout_rmsnorm=pre_rms, seed=17391, dry=args.dry,
            )

            # G. Native Closed-Loop Robotics (quad2d + arm2link, 64 Shock Episodes) on selected flagship modes
            robotics_res: dict[str, Any] = {}
            if not args.skip_robotics and mode in spec.get("robotics_modes", ()):
                robotics_res = _eval_native_robotics(
                    bb, device=device, pre_rmsnorm=pre_rms, dry=args.dry, tag=tag
                )

            rec = {
                "schema_version": SCHEMA_VERSION,
                "tag": tag,
                "family_key": fkey,
                "mode": mode,
                "meta": {
                    "repo": spec["repo"],
                    "family": spec["family"],
                    "topology": spec["topology"],
                    "slice": [lo, hi],
                    "hidden_size": bb.hidden_dim,
                    "lr": lr,
                    "pre_rmsnorm": pre_rms,
                },
                "c1a_base": c1a_ev,
                "c2_base": c2_ev,
                "jacobian": jac_stats,
                "jac_cos_vs_algos": jac_cos_vs_algos,
                "err_corr_vs_algos": err_corr_vs_algos,
                "jac_cos_vs_exp17o": jac_cos_vs_17o,
                "kappa_mse": k_mse,
                "shock_c1a": shock_c1a_stats,
                "shock_c2": shock_c2_stats,
                "dim_scaling_c1a": dim_scaling,
                "lorenz96_d16": {
                    "d": d_l96,
                    "eval_l16": float(l96_ev["eval_l16"]),
                    "eval_l64": float(l96_ev["eval_l64"]),
                    "length_gain": float(l96_ev["eval_l16"] - l96_ev["eval_l64"]),
                },
                "robotics": robotics_res,
                "elapsed_sec": float(time.time() - t_m),
            }
            results[tag] = rec
            atomic_write_json(mpath, strip_non_json(rec))
            np.savez_compressed(
                apath,
                jac=jac_m.numpy(),
                preds_jac=p_j.numpy(),
                **{f"preds_{kkey}": preds_k[kkey].numpy() for kkey in kappa_batches},
            )
            sync_dir_to_s3(out_dir, args.s3_sync_prefix)

            print(
                f"  [{tag:30s}] C1a={c1a_ev['eval_l64']:.4f} k1={k_mse['k1']:.3f}->{k_mse[f'k{int(kappas[-1])}']:.3f} "
                f"flush={shock_c1a_stats['shock_flush_ratio_stale_over_fresh']:.3f} "
                f"shC1a={shock_c1a_stats['late_post_mse']:.3f} shC2={shock_c2_stats['late_post_mse']:.3f}(t1/2={shock_c2_stats['recovery_half_life_steps']:.0f}) "
                f"d16={dim_scaling.get('d16', dim_scaling.get('d8', {})).get('eval_l64', -1):.3f} ({time.time()-t_m:.0f}s)",
                flush=True,
            )

        del bb
        _cleanup_mem()
        if args.evict_cache and not args.dry:
            evict_hf_model_cache(spec["repo"])

    # ---- Build Cross-Condition Jacobian Cosine Matrix ----
    all_names = list(results.keys()) + list(ANALYTICAL_ALGOS)
    jac_vecs: dict[str, Tensor] = {}
    for name in all_names:
        jm = hybrid_jacs[name] if name in hybrid_jacs else algo_jacs[name]
        jac_vecs[name] = jm[:, valid_tril].reshape(-1).double()

    n_all = len(all_names)
    jac_cos_mat = [[0.0] * n_all for _ in range(n_all)]
    for i, ni in enumerate(all_names):
        vi = jac_vecs[ni]
        for j, nj in enumerate(all_names):
            vj = jac_vecs[nj]
            cos = float((vi @ vj) / (vi.norm() * vj.norm()).clamp_min(1e-12))
            jac_cos_mat[i][j] = round(cos if math.isfinite(cos) else 0.0, 5)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17p_hybrid_pareto_dissection",
        "n_conditions": len(results),
        "models": results,
        "analytical_c1a": algo_summary,
        "analytical_c2_lds": lds_algo_summary,
        "matrix_names": all_names,
        "jacobian_cosine_matrix": jac_cos_mat,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17P] ALL DONE ({len(results)} conditions) in {(time.time() - t0_all)/60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
