#!/usr/bin/env python3
"""Phase IX — Exp 17L: Third-Party Biological Protein LLMs (Salesforce ProGen2 vs. ProtGPT2 vs. ESM-2),
Zero-Ontology Cross-Kingdom Rigid Procrustes (ProGen2 <-> 0-SGD Feynman v2 <-> Qwen2.5-7B),
Zero-Shot Protein-LLM Closed-Loop Quadrotor Flight, & Exact Universal Operator Gauge Group
(O(d) x R_+ vs. Zero-Shear Spectral-Whitened O(r) x D_+ vs. GL(d) Ridge).

Eliminates the "same training codebase" critique on cross-universe Platonic Operators by evaluating
independent, publicly pretrained third-party biological protein LLMs trained exclusively on UniRef/BFD
amino-acid sequences by external labs (zero English tokens, zero shared training code):
  - Salesforce ProGen2-small  (151M, 12L, d=1024, 16H, rotary_dim=32, vocab=32, Causal + RoPE)
  - Salesforce ProGen2-medium (764M, 27L, d=1536, 16H, rotary_dim=48, vocab=32, Causal + RoPE)
  - Salesforce ProGen2-large  (2.7B, 32L, d=2560, 32H, rotary_dim=64, Causal + RoPE)
  - ProtGPT2                  (738M, 36L, d=1280, 20H, Causal + Learned Absolute PE)
  (Contrasted directly with Phase V's verified ESM-2-650M [Bidirectional MLM + RoPE, C1a=0.999].)

Three modular, resumable phases:
  1. ``protein_axiom_triple``:
     - Exact white-box Φ_Platonic = Φ_K-comp x P_prev + layer-wise PrevToken & Induction tomography.
     - 0%-MLP C1a across β-temperature phase curve {0.25, 0.5, 1.0, 2.0, 4.0, 8.0}, C2, GPU-pooled
       Shuffled-P2 (Lorenz-63), and matched RowShuffle kill-switch.
     - Causal PE (no_pe / native_pe / shuffled_pe) & Early-MLP (keep L0..1 / intact) anatomy on ProtGPT2.
  2. ``thirdparty_cross_kingdom_stitch``:
     - Depth-matched bidirectional Rigid Procrustes (O(d) x R_+, n_perm=50, byp1/byp2 double-necessity,
       0 proteins, 0 English!) between Salesforce ProGen2-medium/large <-> 2 MB 0-SGD Feynman v2
       AND Salesforce ProGen2-medium/large <-> Qwen2.5-7B (English).
  3. ``protein_quadrotor_and_gauge_group``:
     - Zero-shot closed-loop 2D Quadrotor (CLQuad2DEnv, 64 unseen mid-flight shock episodes, 0 target
       robotics episodes, 0 target grad steps, 0 text/protein tokens!) teleportation onto frozen 0%-MLP
       Salesforce ProGen2-medium (32-char protein vocab!) & ProGen2-large from BOTH Qwen2.5-7B (English)
       and 2 MB 0-SGD Feynman v2, PLUS Feynman v2 -> Qwen2.5-7B.
     - Exact Lie-group gauge dissection comparing:
         (a) Isotropic Rigid Procrustes O(d) x R_+
         (b) Zero-Shear Spectral-Whitened Orthogonal Isometry O(r) x D_+ (exact Q* in O(r), kappa(Q*)=1!)
         (c) Unconstrained GL(d) Ridge
         (d) Matched-Spectrum Haar Null O(r)_rand x D_+ (same diagonal spectra, random Q_rand in O(r)!)
         (e) Ambient Haar Random O(d) & RowShuffle(Target) causal kill-switch.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17d_colab_hard_science import (
    NativePEBackboneWrapper,
    _build_partial_mlp_abspos_slice,
    _extract_scaled_native_pe,
    _fit_and_eval_adapter,
)
from studies.borrowed_geometry.experiments.exp17j_zeroshot_robotics_teleport import (
    D_BUS,
    DEFAULT_CONTEXT_LEN,
    MODEL_SPECS,
    AffineGaugeLayer,
    BusCoupledControllerModel,
    SyntheticTestToneBusTask,
    _collect_synthetic_probe_states,
    _fit_ridge_map,
    _rms_norm,
    build_teleported_controller,
    fit_zero_text_bus_gauges,
    train_bus_adapter_on_test_tone,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, evict_hf_model_cache
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    CanonicalAttnWeights,
    ShuffledHaarLorenz63Task,
    compute_phi_platonic_and_beta_eff,
    compute_phi_platonic_from_factors,
    evaluate_airtight_stitch,
    extract_wilson_factors_streaming,
    is_valid_json,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import fit_exact_procrustes_gauge
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OracleController,
    evaluate_closed_loop_controller,
    export_demo_trajectories,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)

__all__ = [
    "PROGEN2_SPECS",
    "ProGenAttnOnlyLayer",
    "FrozenProGenAttnSlice",
    "fit_spectral_whitened_orth_gauge",
    "measure_progen_induction_profile",
    "build_parser",
    "main",
]

PROGEN2_SPECS: dict[str, dict[str, Any]] = {
    "progen2_small": {
        "repo": "hugohrban/progen2-small",
        "n_layer": 12,
        "hidden_size": 1024,
        "n_head": 16,
        "rotary_dim": 32,
        "vocab_size": 32,
    },
    "progen2_medium": {
        "repo": "hugohrban/progen2-medium",
        "n_layer": 27,
        "hidden_size": 1536,
        "n_head": 16,
        "rotary_dim": 48,
        "vocab_size": 32,
    },
    "progen2_large": {
        "repo": "hugohrban/progen2-large",
        "n_layer": 32,
        "hidden_size": 2560,
        "n_head": 32,
        "rotary_dim": 64,
        "vocab_size": 51200,
    },
}


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Self-Contained Exact Salesforce ProGen2 Attention Crystal (Zero remote-code fragility)
# ---------------------------------------------------------------------------


def _progen_fixed_pos_emb(seq_len: int, rotary_dim: int, device: torch.device) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / float(rotary_dim)))
    sinusoid = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    return torch.sin(sinusoid), torch.cos(sinusoid)


def _progen_rotate_every_two(x: Tensor) -> Tensor:
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _progen_apply_rotary(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    # sin, cos: [T, rotary_dim // 2] -> [1, T, 1, rotary_dim]
    sin_f = sin[None, : x.shape[1], None, :].repeat_interleave(2, dim=-1).to(dtype=x.dtype)
    cos_f = cos[None, : x.shape[1], None, :].repeat_interleave(2, dim=-1).to(dtype=x.dtype)
    return (x * cos_f) + (_progen_rotate_every_two(x) * sin_f)


def unpack_progen_qkv_weights(qkv_weight: Tensor, mp_num: int = 8) -> tuple[Tensor, Tensor, Tensor]:
    """Exact inverse of ProGenAttention's ``mp_num = 8`` Q/V/K fused layout.

    In ``modeling_progen.py``:
      qkv = qkv_proj(x)                                        # [B, T, 3*E]
      qkv_split = qkv.reshape(B, T, 8, 3*E // 8)
      query, value, key = torch.split(qkv_split, E // 8, -1)   # note Q, V, K order!
      query = query.reshape(B, T, E) ...
    """
    e3, e = qkv_weight.shape
    assert e3 == 3 * e, f"Expected [3E, E], got {tuple(qkv_weight.shape)}"
    assert e % mp_num == 0, f"embed_dim={e} not divisible by mp_num={mp_num}"
    chunk = e // mp_num
    w = qkv_weight.view(mp_num, 3 * chunk, e)
    wq, wv, wk = torch.split(w, chunk, dim=1)
    return (
        wq.reshape(e, e).contiguous(),
        wk.reshape(e, e).contiguous(),
        wv.reshape(e, e).contiguous(),
    )


class ProGenAttnOnlyLayer(nn.Module):
    """Bit-exact 0%-MLP Salesforce ProGen2 parallel-residual attention block with temperature ``beta``."""

    def __init__(
        self,
        *,
        layer_idx: int,
        embed_dim: int,
        n_head: int,
        rotary_dim: int,
        ln_weight: Tensor,
        ln_bias: Tensor,
        qkv_weight: Tensor,
        out_weight: Tensor,
        ln_eps: float = 1e-5,
        beta: float = 1.0,
        mp_num: int = 8,
        compute_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.embed_dim = int(embed_dim)
        self.n_head = int(n_head)
        self.head_dim = self.embed_dim // self.n_head
        self.rotary_dim = int(rotary_dim)
        self.beta = float(beta)
        self.mp_num = int(mp_num)

        self.ln_1 = nn.LayerNorm(self.embed_dim, eps=float(ln_eps))
        with torch.no_grad():
            self.ln_1.weight.copy_(ln_weight.to(dtype=compute_dtype))
            self.ln_1.bias.copy_(ln_bias.to(dtype=compute_dtype))
        self.ln_1.to(dtype=compute_dtype)

        wq, wk, wv = unpack_progen_qkv_weights(qkv_weight, mp_num=self.mp_num)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(wq.to(dtype=compute_dtype))
            self.k_proj.weight.copy_(wk.to(dtype=compute_dtype))
            self.v_proj.weight.copy_(wv.to(dtype=compute_dtype))
            self.out_proj.weight.copy_(out_weight.to(dtype=compute_dtype))
        self.q_proj.to(dtype=compute_dtype)
        self.k_proj.to(dtype=compute_dtype)
        self.v_proj.to(dtype=compute_dtype)
        self.out_proj.to(dtype=compute_dtype)

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        hidden_states: Tensor,
        sin: Tensor,
        cos: Tensor,
        causal_mask: Tensor,
        *,
        beta_override: float | None = None,
        return_attn: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, float]:
        B, T, E = hidden_states.shape
        h = self.ln_1(hidden_states)
        q = self.q_proj(h).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(h).view(B, T, self.n_head, self.head_dim)
        v = self.v_proj(h).view(B, T, self.n_head, self.head_dim).permute(0, 2, 1, 3)

        if self.rotary_dim > 0:
            q_rot = _progen_apply_rotary(q[:, :, :, : self.rotary_dim], sin, cos)
            k_rot = _progen_apply_rotary(k[:, :, :, : self.rotary_dim], sin, cos)
            if self.rotary_dim < self.head_dim:
                q = torch.cat([q_rot, q[:, :, :, self.rotary_dim :]], dim=-1)
                k = torch.cat([k_rot, k[:, :, :, self.rotary_dim :]], dim=-1)
            else:
                q, k = q_rot, k_rot

        q = q.permute(0, 2, 1, 3).float()
        k = k.permute(0, 2, 1, 3).float()
        eff_beta = float(self.beta if beta_override is None else beta_override)
        scale = eff_beta / math.sqrt(float(self.head_dim))
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale

        logit_rms = 0.0
        if return_attn:
            # Measure unmasked lower-triangular logit RMS before softmax
            tril = ~causal_mask
            logit_rms = float(logits[:, :, tril].pow(2).mean().sqrt().item())

        logits = logits.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
        attn_w = F.softmax(logits, dim=-1)
        attn_out = torch.matmul(attn_w.to(dtype=v.dtype), v)
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, T, E)
        out = hidden_states + self.out_proj(attn_out)
        if return_attn:
            return out, attn_w, logit_rms
        return out


class FrozenProGenAttnSlice(nn.Module):
    """Self-contained 0%-MLP Salesforce ProGen2 Attention Crystal compatible with ALL
    Platonic Operator evaluation, ``evaluate_airtight_stitch``, and ``Exp 17J`` robotics helpers.
    """

    def __init__(
        self,
        layers: Sequence[ProGenAttnOnlyLayer],
        *,
        embed_dim: int,
        n_head: int,
        rotary_dim: int,
        compute_dtype: torch.dtype,
        beta: float = 1.0,
        layer_indices: Sequence[int] | None = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(list(layers))
        self.hidden_dim = int(embed_dim)
        self.hidden_size = int(embed_dim)
        self.n_head = int(n_head)
        self.head_dim = self.hidden_dim // self.n_head
        self.rotary_dim = int(rotary_dim)
        self.compute_dtype = compute_dtype
        self.beta = float(beta)
        self.n_layers = len(self.layers)
        self.num_layers = self.n_layers
        self.layer_indices = list(layer_indices) if layer_indices is not None else [int(l.layer_idx) for l in self.layers]
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenProGenAttnSlice":
        return super().train(False)

    def with_beta(self, beta: float) -> "FrozenProGenAttnSlice":
        return FrozenProGenAttnSlice(
            list(self.layers),
            embed_dim=self.hidden_dim,
            n_head=self.n_head,
            rotary_dim=self.rotary_dim,
            compute_dtype=self.compute_dtype,
            beta=float(beta),
            layer_indices=list(self.layer_indices),
        )

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenProGenAttnSlice":
        lo, hi = int(local_start), int(local_end)
        sub_lyrs = list(self.layers[lo : hi + 1])
        sub_idxs = list(self.layer_indices[lo : hi + 1])
        return FrozenProGenAttnSlice(
            sub_lyrs,
            embed_dim=self.hidden_dim,
            n_head=self.n_head,
            rotary_dim=self.rotary_dim,
            compute_dtype=self.compute_dtype,
            beta=self.beta,
            layer_indices=sub_idxs,
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        del position_ids
        h = x.to(dtype=self.compute_dtype)
        T = int(h.shape[1])
        sin, cos = _progen_fixed_pos_emb(T, self.rotary_dim, h.device)
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h.device), diagonal=1)
        tap_set = {int(i) for i in tap_local_indices} if tap_local_indices is not None else None
        taps: dict[int, Tensor] = {}
        for li, blk in enumerate(self.layers):
            h = blk(h, sin, cos, causal_mask, beta_override=self.beta, return_attn=False)
            if tap_set is not None and li in tap_set:
                taps[li] = h
        if tap_set is not None:
            return h, taps
        return h

    def to_canonical_attn_weights(self, l_ref: int = 64) -> list[CanonicalAttnWeights]:
        """Convert every ProGen2 layer directly into ``CanonicalAttnWeights`` for exact
        ``compute_phi_platonic_from_factors`` parity with every other model in the paper!

        ProGen2 uses GPT-J interleaved partial RoPE ``(0,1), (2,3), ..., (rot-2, rot-1)``
        and ``nn.LayerNorm`` with affine ``(gamma, beta)``. ``compute_p_prev_probe_layer``
        expects NeoX half-split partial RoPE ``[even_rot, odd_rot, pass]`` and folded
        ``LayerNorm`` mean-centering + bias shifts (``b_Q = W_Q @ beta``, ``b_K = W_K @ beta``).
        Permuting head channels by the orthogonal basis permutation
        ``perm = [0,2,...,rot-2, 1,3,...,rot-1, rot..hd-1]`` preserves ``W_Q^T W_K`` and
        ``W_O W_V`` bit-for-bit while making ``_apply_rope_fp64`` mathematically identical
        to ``_progen_apply_rotary`` (error < 1e-12 in fp64).
        """
        out: list[CanonicalAttnWeights] = []
        d = self.hidden_dim
        H = self.n_head
        hd = self.head_dim
        rot = self.rotary_dim

        # Exact orthogonal permutation from GPT-J interleaved partial RoPE -> NeoX half-split
        perm = torch.tensor(
            list(range(0, rot, 2)) + list(range(1, rot, 2)) + list(range(rot, hd)),
            dtype=torch.long,
        )
        m_rot = rot // 2
        omegas = torch.zeros(hd, dtype=torch.float64)
        if rot > 0:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot, 2, dtype=torch.float64) / float(rot)))
            omegas[:m_rot] = inv_freq
            omegas[m_rot:rot] = inv_freq
        lowfreq_mask = (omegas * float(l_ref)) < (math.pi / 2.0)
        lowfreq_cos_w = torch.cos((omegas * float(l_ref)).clamp(max=math.pi / 2.0))

        for blk in self.layers:
            gamma = blk.ln_1.weight.detach().double().cpu()
            beta_ln = blk.ln_1.bias.detach().double().cpu()

            W_Q_raw = blk.q_proj.weight.detach().double().cpu().view(H, hd, d)
            W_K_raw = blk.k_proj.weight.detach().double().cpu().view(H, hd, d)
            W_V_raw = blk.v_proj.weight.detach().double().cpu().view(H, hd, d)
            W_O_raw = blk.out_proj.weight.detach().double().cpu().view(d, H, hd).permute(1, 0, 2).contiguous()

            # Exact LayerNorm bias folding matching lib/exp17a_physics.py
            b_Q = torch.einsum("hjd,d->hj", W_Q_raw, beta_ln)[:, perm].contiguous()
            b_K = torch.einsum("hjd,d->hj", W_K_raw, beta_ln)[:, perm].contiguous()

            # Exact LayerNorm gamma + mean-centering projector P_c = I - (1/d) 1 1^T
            def _fold_ln(W: Tensor) -> Tensor:
                U = W * gamma.view(1, 1, d)
                U = U - U.mean(dim=-1, keepdim=True)
                return U[:, perm, :].contiguous()

            W_Q = _fold_ln(W_Q_raw)
            W_K = _fold_ln(W_K_raw)
            W_V = _fold_ln(W_V_raw)
            W_O = W_O_raw[:, :, perm].contiguous()  # [H, d, hd]

            out.append(
                CanonicalAttnWeights(
                    layer_idx=int(blk.layer_idx),
                    arch="progen2",
                    d_model=d,
                    n_q_heads=H,
                    n_kv_heads=H,
                    head_dim=hd,
                    W_Q_tilde=W_Q,
                    W_K_tilde=W_K,
                    W_V_tilde=W_V,
                    W_Q_hat=W_Q,
                    W_K_hat=W_K,
                    W_Q_bar=W_Q,
                    W_K_bar=W_K,
                    W_O=W_O,
                    b_Q=b_Q,
                    b_K=b_K,
                    norm_type="layernorm",
                    has_qk_norm=False,
                    qk_norm_mode="none",
                    rope_omegas=omegas.clone(),
                    lowfreq_mask=lowfreq_mask.clone(),
                    lowfreq_cos_weights=lowfreq_cos_w.clone(),
                )
            )
        return out

    @classmethod
    def from_pretrained_safetensors(
        cls,
        repo_id: str,
        *,
        start: int | None = None,
        end: int | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        beta: float = 1.0,
        seed: int = 17910,
        device: torch.device | str = "cpu",
    ) -> "FrozenProGenAttnSlice":
        """Stream ONLY attention + LayerNorm weights directly from HuggingFace safetensors
        (0% MLPs ever allocated on GPU, zero ``trust_remote_code`` fragility!).
        """
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        cfg_path = hf_hub_download(repo_id, "config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        n_layer = int(cfg["n_layer"])
        embed_dim = int(cfg.get("n_embd") or cfg.get("embed_dim"))
        n_head = int(cfg["n_head"])
        rotary_dim = int(cfg.get("rotary_dim", embed_dim // n_head))
        ln_eps = float(cfg.get("layer_norm_epsilon", 1e-5))

        lo = 0 if start is None else int(start)
        hi = (n_layer - 1) if end is None else int(end)

        # Locate safetensor file(s)
        weight_map: dict[str, str] | None = None
        single_path: str | None = None
        try:
            idx_path = hf_hub_download(repo_id, "model.safetensors.index.json")
            weight_map = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
        except Exception:
            single_path = hf_hub_download(repo_id, "model.safetensors")

        shard_cache: dict[str, str] = {}

        def _get_tensor(key: str) -> Tensor:
            if weight_map is not None:
                fname = weight_map[key]
                if fname not in shard_cache:
                    shard_cache[fname] = hf_hub_download(repo_id, fname)
                fpath = shard_cache[fname]
            else:
                assert single_path is not None
                fpath = single_path
            with safe_open(fpath, framework="pt", device="cpu") as f:
                return f.get_tensor(key)

        layers: list[ProGenAttnOnlyLayer] = []
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 997)
        for li in range(lo, hi + 1):
            p = f"transformer.h.{li}"
            ln_w = _get_tensor(f"{p}.ln_1.weight")
            ln_b = _get_tensor(f"{p}.ln_1.bias")
            qkv_w = _get_tensor(f"{p}.attn.qkv_proj.weight")
            out_w = _get_tensor(f"{p}.attn.out_proj.weight")

            if mode == "row_shuffle":
                # Deterministic row-shuffle preserving exact row-norm distribution while breaking QK/OV alignment
                qkv_w = qkv_w[torch.randperm(qkv_w.shape[0], generator=gen)].contiguous()
                out_w = out_w[torch.randperm(out_w.shape[0], generator=gen)].contiguous()

            blk = ProGenAttnOnlyLayer(
                layer_idx=li,
                embed_dim=embed_dim,
                n_head=n_head,
                rotary_dim=rotary_dim,
                ln_weight=ln_w,
                ln_bias=ln_b,
                qkv_weight=qkv_w,
                out_weight=out_w,
                ln_eps=ln_eps,
                beta=beta,
                mp_num=8,
                compute_dtype=compute_dtype,
            )
            layers.append(blk)

        return cls(
            layers,
            embed_dim=embed_dim,
            n_head=n_head,
            rotary_dim=rotary_dim,
            compute_dtype=compute_dtype,
            beta=beta,
            layer_indices=list(range(lo, hi + 1)),
        ).to(device)

    @classmethod
    def build_synthetic_dry(
        cls,
        *,
        n_layer: int = 4,
        embed_dim: int = 32,
        n_head: int = 4,
        rotary_dim: int = 4,
        seed: int = 42,
        mode: str = "pretrained",
        beta: float = 1.0,
        device: torch.device | str = "cpu",
    ) -> "FrozenProGenAttnSlice":
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + (777 if mode == "row_shuffle" else 0))
        layers: list[ProGenAttnOnlyLayer] = []
        for li in range(int(n_layer)):
            ln_w = torch.ones(embed_dim)
            ln_b = torch.zeros(embed_dim)
            qkv_w = torch.randn((3 * embed_dim, embed_dim), generator=gen) * (1.0 / math.sqrt(embed_dim))
            out_w = torch.randn((embed_dim, embed_dim), generator=gen) * (1.0 / math.sqrt(embed_dim))
            layers.append(
                ProGenAttnOnlyLayer(
                    layer_idx=li,
                    embed_dim=embed_dim,
                    n_head=n_head,
                    rotary_dim=rotary_dim,
                    ln_weight=ln_w,
                    ln_bias=ln_b,
                    qkv_weight=qkv_w,
                    out_weight=out_w,
                    beta=beta,
                    mp_num=8,
                    compute_dtype=torch.float32,
                )
            )
        return cls(
            layers,
            embed_dim=embed_dim,
            n_head=n_head,
            rotary_dim=rotary_dim,
            compute_dtype=torch.float32,
            beta=beta,
        ).to(device)


@torch.no_grad()
def measure_progen_induction_profile(
    crystal: FrozenProGenAttnSlice,
    *,
    device: torch.device,
    batch_size: int = 16,
    half_len: int = 32,
    seed: int = 17915,
) -> dict[str, Any]:
    """Measure layer-by-layer PrevToken mass, Induction mass (repeated Gaussian token stream
    ``[A_0..A_{31}, A_0..A_{31}]``), and pre-softmax logit RMS across all layers of ``crystal``.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_half = torch.randn((int(batch_size), int(half_len), crystal.hidden_dim), generator=gen)
    x_rep = torch.cat([x_half, x_half], dim=1).to(device=device, dtype=crystal.compute_dtype)
    T = int(x_rep.shape[1])
    sin, cos = _progen_fixed_pos_emb(T, crystal.rotary_dim, device)
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1)

    idx_prev = torch.arange(1, T, device=device)
    idx_ind = torch.arange(half_len, T - 1, device=device)

    prev_by_layer: list[float] = []
    ind_by_layer: list[float] = []
    logit_rms_by_layer: list[float] = []
    h = x_rep
    for blk in crystal.layers:
        h, aw, lrms = blk(h, sin, cos, causal_mask, beta_override=crystal.beta, return_attn=True)
        prev_h = aw[:, :, idx_prev, idx_prev - 1].mean(dim=(0, 2))
        ind_h = aw[:, :, idx_ind, idx_ind - (half_len - 1)].mean(dim=(0, 2))
        prev_by_layer.append(float(prev_h.max().item()))
        ind_by_layer.append(float(ind_h.max().item()))
        logit_rms_by_layer.append(float(lrms))

    peak_prev_idx = int(max(range(len(prev_by_layer)), key=lambda i: prev_by_layer[i]))
    peak_ind_idx = int(max(range(len(ind_by_layer)), key=lambda i: ind_by_layer[i]))
    return {
        "prev_by_layer": prev_by_layer,
        "ind_by_layer": ind_by_layer,
        "logit_rms_by_layer": logit_rms_by_layer,
        "peak_prev_layer": int(crystal.layer_indices[peak_prev_idx]),
        "peak_prev_val": float(prev_by_layer[peak_prev_idx]),
        "peak_ind_layer": int(crystal.layer_indices[peak_ind_idx]),
        "peak_ind_val": float(ind_by_layer[peak_ind_idx]),
        "mean_logit_rms": float(statistics.mean(logit_rms_by_layer)),
        "max_logit_rms": float(max(logit_rms_by_layer)),
    }


# ---------------------------------------------------------------------------
# 2. Exact Zero-Shear Spectral-Whitened Orthogonal Gauge: O(r) x D_+
# ---------------------------------------------------------------------------


def fit_spectral_whitened_orth_gauge(
    H_in: Tensor,
    H_out: Tensor,
    *,
    rank_cap: int = 64,
    var_thresh: float = 0.995,
    reg_rel: float = 0.05,
    n_rand_draws: int = 5,
    seed: int = 17985,
) -> dict[str, Any]:
    """Fit Exact Zero-Shear Spectral-Whitened Orthogonal Isometry ``O(r) x D_+`` mapping ``H_in -> H_out``:

      W^T = V_x[:, :r] @ diag(d_x_inv) @ Q* @ diag(S_y[:r]) @ V_y[:, :r]^T

    where:
      - ``V_x in O(d_in, r)`` and ``V_y in O(d_out, r)`` are EACH crystal's own PCA eigenbases,
      - ``d_x_inv`` and ``S_y`` are STRICTLY DIAGONAL per-mode spectral gains (0 off-diagonal mixing!),
      - ``Q* in O(r)`` is a STRICTLY ORTHOGONAL rotation (``||Q*^T Q* - I_r||_F < 1e-12``, ``kappa(Q*) = 1``!).

    Also constructs ``n_rand_draws`` matched-spectrum null controls ``O(r)_rand x D_+`` with IDENTICAL
    ``(V_x, d_x_inv, S_y, V_y)`` and Haar random ``Q_rand in O(r)`` to isolate the exact causal role of ``Q*``.
    """
    X = H_in.reshape(-1, H_in.shape[-1]).double().cpu()
    Y = H_out.reshape(-1, H_out.shape[-1]).double().cpu()
    N, d_in = X.shape
    d_out = Y.shape[1]

    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    # Thin SVDs of each crystal's own covariance (unsupervised per-crystal geometry)
    _, Sx, Vhx = torch.linalg.svd(Xc, full_matrices=False)
    _, Sy, Vhy = torch.linalg.svd(Yc, full_matrices=False)

    max_r = min(int(rank_cap), int(d_in), int(d_out), int(N))
    min_r = min(32, max_r)
    cum_x = torch.cumsum(Sx.pow(2), dim=0) / Sx.pow(2).sum().clamp_min(1e-30)
    cum_y = torch.cumsum(Sy.pow(2), dim=0) / Sy.pow(2).sum().clamp_min(1e-30)
    rx = int((cum_x < float(var_thresh)).sum().item()) + 1
    ry = int((cum_y < float(var_thresh)).sum().item()) + 1
    r = max(min_r, min(max_r, max(rx, ry)))

    Vx = Vhx[:r].T.contiguous()  # [d_in, r]
    Vy = Vhy[:r].T.contiguous()  # [d_out, r]
    sx = Sx[:r].contiguous()
    sy = Sy[:r].contiguous()

    # Tikhonov-regularized diagonal whitening (strictly diagonal in each crystal's principal basis)
    tau_x = float(reg_rel) * float(sx[0].item())
    tau_y = float(reg_rel) * float(sy[0].item())
    dx_inv = sx / (sx.pow(2) + tau_x * tau_x).clamp_min(1e-30)
    dy_inv = sy / (sy.pow(2) + tau_y * tau_y).clamp_min(1e-30)

    # Two strictly zero-shear initializations in O(r) x D_+:
    #   (1) Whitened init: a = dx_inv (handles steep spectral tilt Σ_x != Σ_y)
    #   (2) Unwhitened init: a = 1 (contains Isotropic Procrustes O(d) x R_+ strictly as a=1, b=s!)
    # For each init, run 5 monotonic alternating steps solving:
    #   min_{Q in O(r), d >= 0} || Ty - (Tx @ diag(a)) @ Q @ diag(d) ||_F^2
    # where Q* is STRICTLY ORTHOGONAL (||Q*^T Q* - I_r||_F < 1e-13, kappa(Q*) = 1, ZERO shear!).
    Tx = Xc @ Vx  # [N, r]
    Ty = Yc @ Vy  # [N, r]
    sst = float(Yc.pow(2).sum().item())

    def _solve_for_a(a_vec: Tensor) -> tuple[Tensor, Tensor, Tensor, float, float]:
        Za = Tx * a_vec[None, :]  # [N, r]
        Yw_loc = Ty * dy_inv[None, :]
        M0 = Za.T @ Yw_loc
        U0, g0, Vh0 = torch.linalg.svd(M0, full_matrices=False)
        Q = U0 @ Vh0
        wcos = float(g0.sum().item() / max(float(torch.linalg.norm(Za).item() * torch.linalg.norm(Yw_loc).item()), 1e-30))
        d_vec = sy.clone()
        for _ in range(6):
            Z = Za @ Q
            d_vec = ((Z * Ty).sum(dim=0) / Z.pow(2).sum(dim=0).clamp_min(1e-30)).clamp_min(0.0)
            M_st = Za.T @ (Ty * d_vec[None, :])
            Um, _, Vhm = torch.linalg.svd(M_st, full_matrices=False)
            Q = Um @ Vhm
        Z_fin = Za @ Q
        d_vec = ((Z_fin * Ty).sum(dim=0) / Z_fin.pow(2).sum(dim=0).clamp_min(1e-30)).clamp_min(0.0)
        W_T_loc = (Vx * a_vec[None, :]) @ Q @ (d_vec[:, None] * Vy.T)
        pred_loc = Xc @ W_T_loc
        r2_loc = float(1.0 - float((Yc - pred_loc).pow(2).sum().item()) / max(sst, 1e-12))
        return Q, d_vec, W_T_loc, r2_loc, wcos

    cand1 = _solve_for_a(dx_inv)
    cand2 = _solve_for_a(torch.ones_like(dx_inv))
    if cand1[3] >= cand2[3]:
        a_best = dx_inv
        Q_star, d_diag, W_T, fit_r2, whitened_cos = cand1
    else:
        a_best = torch.ones_like(dx_inv)
        Q_star, d_diag, W_T, fit_r2, whitened_cos = cand2

    orth_err = float(torch.linalg.norm(Q_star.T @ Q_star - torch.eye(r, dtype=torch.float64)).item())
    b = mu_y - mu_x @ W_T

    # Also measure per-crystal spectral condition numbers in the r-dim active bus subspace
    kappa_x = float(sx[0].item() / max(float(sx[-1].item()), 1e-12))
    kappa_y = float(sy[0].item() / max(float(sy[-1].item()), 1e-12))
    spec_ratio = (sy / sy[0].clamp_min(1e-12)) / (sx / sx[0].clamp_min(1e-12)).clamp_min(1e-12)
    spectral_anisotropy_ratio = float(spec_ratio.max().item() / max(float(spec_ratio.min().item()), 1e-12))

    # Matched-spectrum Haar random orthogonal controls: exact same (Vx, a_best, Vy) + Wiener-optimal d_rand >= 0,
    # with Q* replaced by Haar random Q_rand in O(r)!
    Za_best = Tx * a_best[None, :]
    rand_draws: list[dict[str, Any]] = []
    for di in range(int(n_rand_draws)):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 173 * di)
        G = torch.randn((r, r), generator=gen, dtype=torch.float64)
        U_r, _, Vh_r = torch.linalg.svd(G, full_matrices=False)
        Q_rand = U_r @ Vh_r
        Z_r = Za_best @ Q_rand
        d_r = ((Z_r * Ty).sum(dim=0) / Z_r.pow(2).sum(dim=0).clamp_min(1e-30)).clamp_min(0.0)
        W_T_r = (Vx * a_best[None, :]) @ Q_rand @ (d_r[:, None] * Vy.T)
        b_r = mu_y - mu_x @ W_T_r
        pred_r = X @ W_T_r + b_r
        r2_r = float(1.0 - float((Y - pred_r).pow(2).sum().item()) / max(sst, 1e-12))
        rand_draws.append({
            "S": W_T_r.T.float().contiguous(),
            "b": b_r.float().contiguous(),
            "fit_r2": r2_r,
        })

    return {
        "S": W_T.T.float().contiguous(),
        "b": b.float().contiguous(),
        "Q_star": Q_star.float().contiguous(),
        "rank_r": int(r),
        "orth_err": orth_err,
        "whitened_cos": whitened_cos,
        "fit_r2": fit_r2,
        "kappa_x": kappa_x,
        "kappa_y": kappa_y,
        "spectral_anisotropy_ratio": spectral_anisotropy_ratio,
        "rand_draws": rand_draws,
    }


# ---------------------------------------------------------------------------
# 3. Phase 1 — In-the-Wild Biological Protein Axiom Triple
# ---------------------------------------------------------------------------


def _eval_progen_model(
    tag: str,
    spec: dict[str, Any],
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    dry: bool,
) -> dict[str, Any]:
    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 6)
    shuf_p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 2048, pool_length=16 if dry else 64, pool_seed=17921, pool_device=str(device)
    )
    shuf_p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 512, pool_length=16 if dry else 64, pool_seed=17929, pool_device=str(device)
    )

    if dry:
        crystal = FrozenProGenAttnSlice.build_synthetic_dry(
            n_layer=4, embed_dim=32, n_head=4, rotary_dim=4, seed=42 + len(tag), device=device
        )
        crystal_rs = FrozenProGenAttnSlice.build_synthetic_dry(
            n_layer=4, embed_dim=32, n_head=4, rotary_dim=4, seed=42 + len(tag), mode="row_shuffle", device=device
        )
    else:
        crystal = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(spec["repo"]), compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        crystal_rs = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(spec["repo"]), compute_dtype=compute_dtype, mode="row_shuffle", device=device
        )

    # 1. Exact white-box Φ_Platonic = Φ_K-comp x P_prev + Layer Induction Profile
    can_layers = crystal.to_canonical_attn_weights(l_ref=64)
    factors, rec_gpu = extract_wilson_factors_streaming(can_layers, l_ref=64, seq_len=64)
    phi_res = compute_phi_platonic_from_factors(factors, use_gpu_blas=(rec_gpu and device.type == "cuda"))
    ind_prof = measure_progen_induction_profile(crystal, device=device)

    # Pick optimal 8-layer induction-circuit slice centered on peak induction layer (or full for <=12L)
    L_tot = crystal.n_layers
    if L_tot <= 12:
        opt_lo, opt_hi = 0, L_tot - 1
    else:
        pk = int(ind_prof["peak_ind_layer"])
        # Keep 4 layers before induction peak (for prev-token heads!) through 3 layers after peak
        opt_lo = max(0, min(pk - 4, L_tot - 8))
        opt_hi = min(L_tot - 1, opt_lo + 7)
    sl_opt = crystal.sub_slice(opt_lo, opt_hi)
    sl_opt_rs = crystal_rs.sub_slice(opt_lo, opt_hi)

    # 2. Full-depth β-temperature sweep on C1a (0% MLPs, linear adapter only!)
    betas = (1.0, 2.0) if dry else (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    beta_sweep_full: dict[str, Any] = {}
    best_beta_full = 1.0
    best_c1a_full = float("inf")
    for b in betas:
        _, ev = _fit_and_eval_adapter(
            crystal.with_beta(b), c1a_task, device=device,
            train_steps=train_steps, batch_size=batch_size, lr=3e-3,
            pre_readout_rmsnorm=False, seed=17930, dry=dry,
        )
        beta_sweep_full[f"{b:g}"] = ev
        l64 = float(ev["eval_l64"])
        if l64 < best_c1a_full:
            best_c1a_full = l64
            best_beta_full = float(b)

    # Also test optimal induction-band slice at β=1.0 and best_beta_full
    opt_slice_c1a: dict[str, Any] = {}
    best_beta_opt = 1.0
    best_c1a_opt = float("inf")
    for b in sorted({1.0, best_beta_full, 0.5, 2.0} if not dry else {1.0}):
        _, ev_o = _fit_and_eval_adapter(
            sl_opt.with_beta(b), c1a_task, device=device,
            train_steps=train_steps, batch_size=batch_size, lr=3e-3,
            pre_readout_rmsnorm=False, seed=17931, dry=dry,
        )
        opt_slice_c1a[f"{b:g}"] = ev_o
        if float(ev_o["eval_l64"]) < best_c1a_opt:
            best_c1a_opt = float(ev_o["eval_l64"])
            best_beta_opt = float(b)

    # Pick whichever operating crystal (full vs induction slice) achieved sharper C1a for C2 & Shuffled-P2
    use_slice = best_c1a_opt < best_c1a_full
    active_bb = sl_opt.with_beta(best_beta_opt) if use_slice else crystal.with_beta(best_beta_full)
    active_rs = sl_opt_rs.with_beta(best_beta_opt) if use_slice else crystal_rs.with_beta(best_beta_full)
    active_desc = f"slice_{opt_lo}_{opt_hi}_beta_{best_beta_opt:g}" if use_slice else f"full_beta_{best_beta_full:g}"

    # 3. C2 + GPU-pooled Shuffled-P2 + RowShuffle kill-switch
    _, ev_c2_b1 = _fit_and_eval_adapter(
        crystal.with_beta(1.0), c2_task, device=device,
        train_steps=train_steps, batch_size=batch_size, lr=3e-3,
        pre_readout_rmsnorm=False, seed=17932, dry=dry,
    )
    _, ev_c2_best = _fit_and_eval_adapter(
        active_bb, c2_task, device=device,
        train_steps=train_steps, batch_size=batch_size, lr=3e-3,
        pre_readout_rmsnorm=False, seed=17933, dry=dry,
    )
    _, ev_c1a_rs = _fit_and_eval_adapter(
        active_rs, c1a_task, device=device,
        train_steps=train_steps, batch_size=batch_size, lr=3e-3,
        pre_readout_rmsnorm=False, seed=17934, dry=dry,
    )
    _, ev_c2_rs = _fit_and_eval_adapter(
        active_rs, c2_task, device=device,
        train_steps=train_steps, batch_size=batch_size, lr=3e-3,
        pre_readout_rmsnorm=False, seed=17935, dry=dry,
    )
    _, shuf_p2_best = _fit_and_eval_adapter(
        active_bb, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
        train_steps=p2_train_steps, batch_size=batch_size, lr=1e-2,
        pre_readout_rmsnorm=True, seed=17936, dry=dry,
    )
    shuf_p2_best["length_gain"] = float(shuf_p2_best["eval_l16"] - shuf_p2_best["eval_l64"])
    _, shuf_p2_rs = _fit_and_eval_adapter(
        active_rs, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
        train_steps=p2_train_steps, batch_size=batch_size, lr=1e-2,
        pre_readout_rmsnorm=True, seed=17937, dry=dry,
    )
    shuf_p2_rs["length_gain"] = float(shuf_p2_rs["eval_l16"] - shuf_p2_rs["eval_l64"])

    res = {
        "schema_version": SCHEMA_VERSION,
        "tag": tag,
        "repo": str(spec["repo"]),
        "pe_type": "rope_partial_gptj",
        "modality": "biological_proteins_3rd_party",
        "vocab_size": int(spec["vocab_size"]),
        "n_layer": L_tot,
        "hidden_size": crystal.hidden_dim,
        "rotary_dim": crystal.rotary_dim,
        "phi_platonic": float(phi_res["phi_platonic"]),
        "phi_kcomp": float(phi_res["phi_kcomp"]),
        "p_prev_max": float(
            max(
                (max(row) if isinstance(row, (list, tuple)) else float(row))
                for row in phi_res["p_prev_per_layer"]
            )
        ) if phi_res.get("p_prev_per_layer") else float(ind_prof["peak_prev_val"]),
        "phi_best_pair": phi_res.get("best_pair", {}),
        "induction_profile": ind_prof,
        "opt_slice": [opt_lo, opt_hi],
        "beta_sweep_full_c1a": beta_sweep_full,
        "opt_slice_c1a": opt_slice_c1a,
        "best_c1a_full": best_c1a_full,
        "best_beta_full": best_beta_full,
        "best_c1a_opt_slice": best_c1a_opt,
        "best_beta_opt_slice": best_beta_opt,
        "active_crystal_desc": active_desc,
        "c1a_best_l64": min(best_c1a_full, best_c1a_opt),
        "c1a_b1_full_l64": float(beta_sweep_full["1"]["eval_l64"]),
        "c1a_row_shuffle_l64": float(ev_c1a_rs["eval_l64"]),
        "c2_b1_full": ev_c2_b1,
        "c2_best": ev_c2_best,
        "c2_row_shuffle": ev_c2_rs,
        "shuf_p2_best": shuf_p2_best,
        "shuf_p2_row_shuffle": shuf_p2_rs,
    }
    del crystal, crystal_rs, sl_opt, sl_opt_rs
    _cleanup_mem()
    return res


def _eval_protgpt2_abspos(
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    dry: bool,
) -> dict[str, Any]:
    """Evaluate third-party Causal + Learned Absolute-PE biological protein LLM ``nferruz/ProtGPT2``
    across causal PE interventions (no_pe / native_pe / shuffled_pe) AND Early-MLP restoration!
    """
    repo = "nferruz/ProtGPT2"
    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 6)
    shuf_p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 2048, pool_length=16 if dry else 64, pool_seed=17941, pool_device=str(device)
    )
    shuf_p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 512, pool_length=16 if dry else 64, pool_seed=17949, pool_device=str(device)
    )

    if dry:
        from transformers import GPT2Config, GPT2Model

        torch.manual_seed(17940)
        m = GPT2Model(GPT2Config(vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_positions=128)).eval()
    else:
        from transformers import AutoModel

        m = AutoModel.from_pretrained(repo, dtype=compute_dtype).eval()

    phi_res = compute_phi_platonic_and_beta_eff(m, l_ref=64)
    pe_table, pe_wte_ratio = _extract_scaled_native_pe(m, max_len=256)
    n_lyrs = len(m.h)

    sl_base = FrozenHFSlice.from_hf_model(m, 0, n_lyrs - 1, compute_dtype=compute_dtype, zero_mlp=True).to(device)
    sl_l01 = _build_partial_mlp_abspos_slice(m, {0, 1}, pe_table=pe_table, compute_dtype=compute_dtype).to(device)
    sl_intact = _build_partial_mlp_abspos_slice(m, set(range(n_lyrs)), pe_table=pe_table, compute_dtype=compute_dtype).to(device)
    del m
    _cleanup_mem()

    gen_p = torch.Generator(device="cpu").manual_seed(17945)
    shuf_pe = pe_table[torch.randperm(pe_table.shape[0], generator=gen_p)].contiguous() if pe_table is not None else None

    conds: list[tuple[str, nn.Module]] = [
        ("no_pe_0mlp", sl_base),
        ("native_pe_0mlp", NativePEBackboneWrapper(sl_base, pe_table, add_pe_at_entry=True).to(device)),
        ("shuffled_pe_0mlp", NativePEBackboneWrapper(sl_base, shuf_pe, add_pe_at_entry=True).to(device)),
        ("native_pe_keep_L0_1_mlp", sl_l01),
        ("native_pe_intact_all_mlp", sl_intact),
    ]
    cond_out: dict[str, Any] = {}
    for cname, mod in conds:
        _, ev_c1a = _fit_and_eval_adapter(
            mod, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17946, dry=dry,
        )
        _, ev_c2 = _fit_and_eval_adapter(
            mod, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17947, dry=dry,
        )
        _, ev_p2 = _fit_and_eval_adapter(
            mod, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
            train_steps=p2_train_steps, batch_size=batch_size, lr=1e-2,
            pre_readout_rmsnorm=True, seed=17948, dry=dry,
        )
        ev_p2["length_gain"] = float(ev_p2["eval_l16"] - ev_p2["eval_l64"])
        cond_out[cname] = {"c1a": ev_c1a, "c2": ev_c2, "shuf_p2": ev_p2}
        print(
            f"[Exp17L ProtGPT2 {cname}] C1a={ev_c1a['eval_l64']:.4f} C2={ev_c2['eval_l64']:.4f} "
            f"Shuf-P2={ev_p2['eval_l64']:.4f}",
            flush=True,
        )

    del sl_base, sl_l01, sl_intact
    _cleanup_mem()
    return {
        "schema_version": SCHEMA_VERSION,
        "tag": "protgpt2_738m",
        "repo": repo,
        "pe_type": "abs_learned",
        "modality": "biological_proteins_3rd_party",
        "n_layer": n_lyrs,
        "pe_wte_ratio": float(pe_wte_ratio),
        "phi_platonic": float(phi_res["phi_platonic"]),
        "phi_kcomp": float(phi_res["phi_kcomp"]),
        "conditions": cond_out,
    }


def run_phase1_protein_axiom_triple(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    progen_models: Sequence[str],
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    pdir = out_dir / "phase1_protein_axiom_triple"
    pdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for tag in progen_models:
        spec = PROGEN2_SPECS[tag]
        ip = pdir / f"{tag}.json"
        if resume and is_valid_json(ip):
            print(f"[Exp17L Phase1] Skipping completed {tag} (--resume)", flush=True)
            results[tag] = _load_json(ip)
            continue
        print(f"[Exp17L Phase1] === Evaluating Salesforce {tag} ({spec['repo']}) ===", flush=True)
        res = _eval_progen_model(
            tag, spec, device=device, compute_dtype=compute_dtype,
            train_steps=train_steps, p2_train_steps=p2_train_steps, batch_size=batch_size, dry=dry,
        )
        atomic_write_json(ip, strip_non_json(res))
        results[tag] = res
        print(
            f"[Exp17L Phase1 {tag}] Phi_Plat={res['phi_platonic']:.5f} peak_ind=L{res['induction_profile']['peak_ind_layer']} "
            f"C1a(best)={res['c1a_best_l64']:.4f} (b1={res['c1a_b1_full_l64']:.4f}, RS={res['c1a_row_shuffle_l64']:.4f}) "
            f"C2={res['c2_best']['eval_l64']:.4f} Shuf-P2={res['shuf_p2_best']['eval_l64']:.4f}",
            flush=True,
        )
        if s3_sync_prefix:
            sync_dir_to_s3(out_dir, s3_sync_prefix)

    # ProtGPT2 (Causal + Learned Absolute PE biological protein LLM)
    pg_path = pdir / "protgpt2_738m.json"
    if resume and is_valid_json(pg_path):
        print("[Exp17L Phase1] Skipping completed protgpt2_738m (--resume)", flush=True)
        results["protgpt2_738m"] = _load_json(pg_path)
    else:
        print("[Exp17L Phase1] === Evaluating ProtGPT2 (Causal + Learned Abs-PE Proteins) ===", flush=True)
        res_pg = _eval_protgpt2_abspos(
            device=device, compute_dtype=compute_dtype,
            train_steps=train_steps, p2_train_steps=p2_train_steps, batch_size=batch_size, dry=dry,
        )
        atomic_write_json(pg_path, strip_non_json(res_pg))
        results["protgpt2_738m"] = res_pg
        if s3_sync_prefix:
            sync_dir_to_s3(out_dir, s3_sync_prefix)
        if not dry:
            evict_hf_model_cache("nferruz/ProtGPT2")

    summary = {"schema_version": SCHEMA_VERSION, "models": results}
    atomic_write_json(out_dir / "phase1_summary.json", strip_non_json(summary))
    return summary


# ---------------------------------------------------------------------------
# 4. Phase 2 — Third-Party Cross-Kingdom Zero-Ontology Rigid Procrustes
# ---------------------------------------------------------------------------


def _load_stitch_crystal(
    tag: str,
    *,
    phase1_results: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[nn.Module, int, float]:
    """Return ``(backbone, suggested_split_idx, lr)`` cutting strictly BEFORE the induction peak."""
    if tag in PROGEN2_SPECS:
        p1 = phase1_results.get(tag, {})
        opt_lo, opt_hi = p1.get("opt_slice", [0, 3 if dry else 7])
        best_beta = float(p1.get("best_beta_opt_slice", p1.get("best_beta_full", 1.0)))
        if dry:
            bb = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=32, n_head=4, rotary_dim=4, seed=42 + len(tag), beta=best_beta, device=device
            )
            return bb, 2, 1e-2
        bb = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(PROGEN2_SPECS[tag]["repo"]),
            start=int(opt_lo),
            end=int(opt_hi),
            compute_dtype=compute_dtype,
            beta=best_beta,
            device=device,
        )
        # Cut right before the peak induction layer inside [opt_lo, opt_hi] (Lesson #91b!)
        pk = int(p1.get("induction_profile", {}).get("peak_ind_layer", (opt_lo + opt_hi) // 2))
        local_pk = max(1, min(bb.n_layers - 1, pk - int(opt_lo)))
        return bb, local_pk, 3e-3

    if tag == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=torch.float32 if dry else compute_dtype, seed=42,
        ).to(device).eval()
        for p in op.parameters():
            p.requires_grad_(False)
        # Feynman v2 has L0=PrevToken and L1..3=Induction, so split_idx=1 cuts strictly before induction!
        return op, 1, 1e-2

    if tag == "qwen25_7b":
        if dry:
            cfg = CompilerConfig(
                n_layers=4, hidden_size=48, n_heads=4, head_dim=12, ffn_size=96,
                vocab_size=128, max_seq_len=128, rope_theta=10000.0, tie_word_embeddings=True,
            )
            torch.manual_seed(17955)
            lm = TinyCompilerLM(cfg)
            return FrozenCompilerSlice(lm, start=0, end=3, compute_dtype=torch.float32, zero_mlp=True).to(device), 2, 1e-2
        sl = FrozenHFSlice.from_pretrained_selective(
            "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype,
            zero_mlp=True, grad_checkpointing=False, device=device,
        )
        return sl.eval(), 4, 3e-3

    raise ValueError(f"Unknown stitch crystal {tag!r}")


def run_phase2_cross_kingdom_stitch(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    phase1_results: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    progen_models: Sequence[str],
    n_perm: int,
    dry: bool,
    resume: bool,
    stitch_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    pdir = out_dir / "phase2_cross_kingdom_stitch"
    pdir.mkdir(parents=True, exist_ok=True)
    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)

    # Fit C1a adapters for targets (feynman_v2, qwen25_7b) and each progen2 crystal
    pairs: list[tuple[str, str]] = []
    if stitch_pairs is not None:
        pairs = list(stitch_pairs)
    else:
        for pm in progen_models:
            if pm == "progen2_small" and not dry:
                continue
            pairs.append((pm, "feynman_v2"))
            pairs.append((pm, "qwen25_7b"))
    if dry:
        pairs = [("progen2_small", "feynman_v2"), ("progen2_small", "qwen25_7b")]

    cache_mods: dict[str, tuple[nn.Module, int, dict[str, Any]]] = {}

    def _get_fitted(tag: str) -> tuple[nn.Module, int, dict[str, Any]]:
        if tag not in cache_mods:
            bb, sp, lr = _load_stitch_crystal(
                tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype, dry=dry
            )
            mod, ev = _fit_and_eval_adapter(
                bb, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr, pre_readout_rmsnorm=False, seed=17960 + abs(hash(tag)) % 97, dry=dry,
            )
            cache_mods[tag] = (mod, sp, ev)
            print(f"[Exp17L Phase2 Fit {tag}] sp={sp}/{len(bb.layers)} C1a_L64={ev['eval_l64']:.4f}", flush=True)
        return cache_mods[tag]

    stitch_out: dict[str, Any] = {}
    for a_tag, b_tag in pairs:
        pkey = f"{a_tag}__vs__{b_tag}"
        ppath = pdir / f"{pkey}.json"
        if resume and is_valid_json(ppath):
            print(f"[Exp17L Phase2] Skipping completed {pkey} (--resume)", flush=True)
            stitch_out[pkey] = _load_json(ppath)
            continue

        mod_a, sp_a, ev_a = _get_fitted(a_tag)
        mod_b, sp_b, ev_b = _get_fitted(b_tag)

        # Sweep candidate splits around measured induction peak for ProGen2 (sp_a-1, sp_a, sp_a+1)
        n_a = len(mod_a.backbone.layers)
        cand_a = sorted({max(1, min(n_a - 1, sp_a + d)) for d in ((-1, 0, 1) if not dry else (0,))})
        best_res: dict[str, Any] | None = None
        best_score = float("inf")
        all_splits: dict[str, Any] = {}

        for sa in cand_a:
            st = strip_non_json(
                evaluate_airtight_stitch(
                    mod_a, mod_b, c1a_task, sa, sp_b,
                    cal_length=8 if dry else 16,
                    test_length=16 if dry else 64,
                    n_cal=32 if dry else 256,
                    n_test=32 if dry else 256,
                    n_perm=4 if dry else int(n_perm),
                    device=device,
                    batch_size=min(batch_size, 32),
                    perm_seed=17970 + sa,
                )
            )
            all_splits[f"sp_{sa}_{sp_b}"] = st
            ab_mse = float(st["a_to_b"]["procrustes"]["stitched_mse"])
            ba_mse = float(st["b_to_a"]["procrustes"]["stitched_mse"])
            sc = 0.5 * (ab_mse + ba_mse)
            if sc < best_score:
                best_score = sc
                best_res = {"split_a": sa, "split_b": sp_b, **st}

        rec = {
            "schema_version": SCHEMA_VERSION,
            "pair": pkey,
            "model_a": a_tag,
            "model_b": b_tag,
            "intact_c1a_a": ev_a,
            "intact_c1a_b": ev_b,
            "best": best_res,
            "all_splits": all_splits,
        }
        atomic_write_json(ppath, strip_non_json(rec))
        stitch_out[pkey] = rec
        assert best_res is not None
        ab = best_res["a_to_b"]["procrustes"]
        ba = best_res["b_to_a"]["procrustes"]
        ab_z = ab.get("perm_z")
        ba_z = ba.get("perm_z")
        print(
            f"[Exp17L Phase2 {pkey} sp=({best_res['split_a']},{best_res['split_b']})] "
            f"A->B Proc={ab['stitched_mse']:.4f} (z={0.0 if ab_z is None else ab_z:+.1f}s, PASS={ab['airtight_pass']}) | "
            f"B->A Proc={ba['stitched_mse']:.4f} (z={0.0 if ba_z is None else ba_z:+.1f}s, PASS={ba['airtight_pass']})",
            flush=True,
        )
        if s3_sync_prefix:
            sync_dir_to_s3(out_dir, s3_sync_prefix)

    cache_mods.clear()
    _cleanup_mem()
    summary = {"schema_version": SCHEMA_VERSION, "pairs": stitch_out}
    atomic_write_json(out_dir / "phase2_summary.json", strip_non_json(summary))
    return summary


# ---------------------------------------------------------------------------
# 5. Phase 3 — Zero-Shot Protein-LLM Closed-Loop Quadrotor Flight & O(r) x D_+ Gauge Dissection
# ---------------------------------------------------------------------------


def _load_robotics_crystal(
    tag: str,
    *,
    phase1_results: dict[str, Any],
    mode: str = "pretrained",
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[nn.Module, int]:
    if tag in PROGEN2_SPECS:
        p1 = phase1_results.get(tag, {})
        opt_lo, opt_hi = p1.get("opt_slice", [0, 3 if dry else 7])
        best_beta = float(p1.get("best_beta_opt_slice", p1.get("best_beta_full", 1.0)))
        if dry:
            bb = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=32, n_head=4, rotary_dim=4, seed=42 + len(tag), mode=mode, beta=best_beta, device=device
            )
            return bb, bb.hidden_dim
        bb = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(PROGEN2_SPECS[tag]["repo"]),
            start=int(opt_lo),
            end=int(opt_hi),
            compute_dtype=compute_dtype,
            mode=mode,
            beta=best_beta,
            device=device,
        )
        return bb, bb.hidden_dim

    if tag == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=torch.float32 if dry else compute_dtype, seed=42,
        ).to(device).eval()
        if mode == "row_shuffle":
            gen = torch.Generator(device="cpu").manual_seed(17999)
            with torch.no_grad():
                for p in op.parameters():
                    if p.ndim >= 2:
                        perm = torch.randperm(p.shape[0], generator=gen).to(p.device)
                        p.copy_(p[perm])
        for p in op.parameters():
            p.requires_grad_(False)
        return op, d

    if tag == "qwen25_7b":
        if dry:
            cfg = CompilerConfig(
                n_layers=2, hidden_size=48, n_heads=4, head_dim=12, ffn_size=96,
                vocab_size=128, max_seq_len=128, rope_theta=10000.0, tie_word_embeddings=True,
            )
            torch.manual_seed(17991 + (17 if mode == "row_shuffle" else 0))
            lm = TinyCompilerLM(cfg)
            return FrozenCompilerSlice(lm, start=0, end=1, compute_dtype=torch.float32, mode=mode, zero_mlp=True).to(device), 48
        sl = FrozenHFSlice.from_pretrained_selective(
            "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype,
            mode=mode, zero_mlp=True, grad_checkpointing=False, device=device,
        )
        return sl.eval(), 3584

    raise ValueError(f"Unknown robotics crystal {tag!r}")


def _eval_cl_env(
    env: Any,
    model: nn.Module,
    *,
    device: torch.device,
    n_eval_eps: int,
    seed: int = 17990,
) -> dict[str, float]:
    ctrl = FrozenControllerWrapper(model, env, device=device, context_len=DEFAULT_CONTEXT_LEN)
    return evaluate_closed_loop_controller(
        ctrl, env, n_episodes=int(n_eval_eps), seed=int(seed),
    )


def run_phase3_protein_quadrotor_and_gauge_group(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    phase1_results: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    bus_steps: int,
    dagger_rounds: int,
    dagger_eps: int,
    dagger_updates: int,
    n_eval_eps: int,
    pairs: Sequence[tuple[str, str]],
    envs_to_run: Sequence[str],
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    pdir = out_dir / "phase3_protein_quadrotor_and_gauge"
    pdir.mkdir(parents=True, exist_ok=True)

    env_objs = {
        "quad2d": CLQuad2DEnv(),
        "arm2link": CLArm2LinkEnv(),
    }

    # Classical baselines (fast, deterministic)
    cb_path = pdir / "classical_baselines.json"
    if resume and is_valid_json(cb_path):
        classical_baselines = _load_json(cb_path)
    else:
        classical_baselines = {}
        for ename in envs_to_run:
            env = env_objs[ename]
            classical_baselines[ename] = {
                "oracle": evaluate_closed_loop_controller(OracleController(), env, n_episodes=n_eval_eps, seed=17990),
                "ff_rls": evaluate_closed_loop_controller(ForgettingFactorRLSController(), env, n_episodes=n_eval_eps, seed=17990),
                "nominal_pd": evaluate_closed_loop_controller(NominalPDController(), env, n_episodes=n_eval_eps, seed=17990),
            }
        atomic_write_json(cb_path, strip_non_json(classical_baselines))

    # Group pairs by source so we train each Source DAgger policy ONCE!
    by_src: dict[str, list[str]] = {}
    for src, tgt in pairs:
        by_src.setdefault(src, []).append(tgt)

    pair_results: dict[str, Any] = {}
    for src_tag, tgt_list in by_src.items():
        # Skip entire source if all targets already completed on --resume
        if resume and all(is_valid_json(pdir / f"teleport_{src_tag}_to_{t}.json") for t in tgt_list):
            for t in tgt_list:
                pair_results[f"{src_tag}_to_{t}"] = _load_json(pdir / f"teleport_{src_tag}_to_{t}.json")
            continue

        print(f"[Exp17L Phase3] === Preparing Source Crystal: {src_tag} ===", flush=True)
        src_bb, d_src = _load_robotics_crystal(
            src_tag, phase1_results=phase1_results, mode="pretrained",
            device=device, compute_dtype=compute_dtype, dry=dry,
        )
        w_bus_src, bus_meta_src = train_bus_adapter_on_test_tone(
            src_bb, d_model=d_src, steps=bus_steps, batch_size=8 if dry else 64,
            lr=3e-3, device=device, seed=17980 + abs(hash(src_tag)) % 53, label=f"src:{src_tag}",
        )
        X_src, H_src = _collect_synthetic_probe_states(
            src_bb, w_bus_src, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
            batch_size=8 if dry else 32, device=device, seed=17982,
        )

        # Train Source closed-loop robotics controller(s) via DAgger ONLY on Source!
        src_ctrls: dict[str, BusCoupledControllerModel] = {}
        src_evals: dict[str, dict[str, float]] = {}
        dag_init = 5 if dry else 400
        for ename in envs_to_run:
            env = env_objs[ename]
            ctrl_m = BusCoupledControllerModel(
                src_bb, w_bus_src, env.input_dim, env.output_dim,
                seed=17984 + abs(hash((src_tag, ename))) % 97,
            ).to(device)
            train_closed_loop_dagger(
                ctrl_m, env, device=device, n_rounds=dagger_rounds,
                init_steps=dag_init, dagger_steps=dagger_updates,
                batch_size=4 if dry else 32, n_rollout_eps=dagger_eps,
                lr=2e-3, seed=17986, verbose=False,
            )
            ev_s = _eval_cl_env(env, ctrl_m, device=device, n_eval_eps=n_eval_eps, seed=17990)
            src_ctrls[ename] = ctrl_m
            src_evals[ename] = ev_s
            print(
                f"[Exp17L Phase3 Source {src_tag} | {ename}] RMSE={ev_s['post_shock_rmse']:.4f} "
                f"crash={ev_s['crash_rate']*100:.1f}% tq={ev_s['torque_mse_post']:.2f}",
                flush=True,
            )

        # Keep CPU copies of lightweight source controller weights (free source backbone VRAM before loading target!)
        src_cpu_state = {
            ename: {
                "obs_to_bus": copy.deepcopy(m.obs_to_bus).cpu(),
                "input_enc": copy.deepcopy(m.input_enc).cpu(),
                "decoder": copy.deepcopy(m.decoder).cpu(),
            }
            for ename, m in src_ctrls.items()
        }
        del src_bb, w_bus_src, src_ctrls
        _cleanup_mem()

        for tgt_tag in tgt_list:
            pkey = f"{src_tag}_to_{tgt_tag}"
            ppath = pdir / f"teleport_{pkey}.json"
            if resume and is_valid_json(ppath):
                print(f"[Exp17L Phase3] Skipping completed {pkey} (--resume)", flush=True)
                pair_results[pkey] = _load_json(ppath)
                continue

            print(f"[Exp17L Phase3] === Zero-Shot Teleport: {src_tag} -> {tgt_tag} ===", flush=True)
            tgt_bb, d_tgt = _load_robotics_crystal(
                tgt_tag, phase1_results=phase1_results, mode="pretrained",
                device=device, compute_dtype=compute_dtype, dry=dry,
            )
            w_bus_tgt, bus_meta_tgt = train_bus_adapter_on_test_tone(
                tgt_bb, d_model=d_tgt, steps=bus_steps, batch_size=8 if dry else 64,
                lr=3e-3, device=device, seed=17990 + abs(hash(tgt_tag)) % 53, label=f"tgt:{tgt_tag}",
            )
            X_tgt, H_tgt = _collect_synthetic_probe_states(
                tgt_bb, w_bus_tgt, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
                batch_size=8 if dry else 32, device=device, seed=17982,
            )

            # 1. Fit ALL Gauge Groups STRICTLY on zero-robotics synthetic test-tone states!
            #    (a) Isotropic O(d) x R_+, GL(d) Ridge, ambient Haar O(d) nulls
            gauges = fit_zero_text_bus_gauges(
                X_src, H_src, X_tgt, H_tgt, n_rand_draws=2 if dry else 5, seed=17992
            )
            #    (b) Zero-Shear Spectral-Whitened Orthogonal Isometry O(r) x D_+ + matched-spectrum Haar null O(r)_rand x D_+!
            out_sw_orth = fit_spectral_whitened_orth_gauge(
                H_tgt, H_src, rank_cap=32 if dry else 128, var_thresh=0.999, reg_rel=0.05,
                n_rand_draws=2 if dry else 5, seed=17994,
            )
            in_sw_orth = fit_spectral_whitened_orth_gauge(
                X_src, X_tgt, rank_cap=32 if dry else 64, var_thresh=0.999, reg_rel=0.05,
                n_rand_draws=2 if dry else 3, seed=17995,
            )
            print(
                f"[Exp17L Gauge {pkey}] R2_out: IsoProc={gauges['diagnostics']['out_proc_ols_fit_r2']:.4f} | "
                f"ZeroShear_O(r)xD+={out_sw_orth['fit_r2']:.4f} (r={out_sw_orth['rank_r']}, "
                f"orth_err={out_sw_orth['orth_err']:.1e}, whitened_cos={out_sw_orth['whitened_cos']:.4f}, "
                f"aniso={out_sw_orth['spectral_anisotropy_ratio']:.2f}x) | "
                f"GL_Ridge={gauges['diagnostics']['out_ridge_fit_r2']:.4f}",
                flush=True,
            )

            # Build lightweight dummy source controller shell for build_teleported_controller
            env_res: dict[str, Any] = {}
            for ename in envs_to_run:
                env = env_objs[ename]
                sc = src_cpu_state[ename]

                class _SrcShell:
                    obs_to_bus = sc["obs_to_bus"]
                    input_enc = sc["input_enc"]
                    decoder = sc["decoder"]

                # Evaluate ALL 6 zero-shot teleportation arms (0 target robotics episodes, 0 target grad steps!)
                m_iso_proc = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"],
                    input_mode="bus", device=device,
                )
                ev_iso_proc = _eval_cl_env(env, m_iso_proc, device=device, n_eval_eps=n_eval_eps, seed=17990)

                m_sw_orth = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    out_sw_orth["S"], out_sw_orth["b"],
                    input_mode="bus", device=device,
                )
                ev_sw_orth = _eval_cl_env(env, m_sw_orth, device=device, n_eval_eps=n_eval_eps, seed=17990)

                # Pure zero-shear on BOTH input & output (NO W_bus_tgt used during deployment!)
                m_sw_both = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    out_sw_orth["S"], out_sw_orth["b"],
                    input_mode="orth_in", in_gauge_S=in_sw_orth["S"], in_gauge_b=in_sw_orth["b"],
                    device=device,
                )
                ev_sw_both = _eval_cl_env(env, m_sw_both, device=device, n_eval_eps=n_eval_eps, seed=17990)

                m_ridge = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    gauges["out_ridge"]["S"], gauges["out_ridge"]["b"],
                    input_mode="bus", device=device,
                )
                ev_ridge = _eval_cl_env(env, m_ridge, device=device, n_eval_eps=n_eval_eps, seed=17990)

                # Matched-spectrum Haar Null O(r)_rand x D_+ (same diagonal spectra, random Q_rand!)
                sw_rand_evals = []
                for rd in out_sw_orth["rand_draws"]:
                    m_sr = build_teleported_controller(
                        _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                        rd["S"], rd["b"], input_mode="bus", device=device,
                    )
                    sw_rand_evals.append(_eval_cl_env(env, m_sr, device=device, n_eval_eps=n_eval_eps, seed=17990))
                sw_rand_mean = {
                    k: float(statistics.mean(e[k] for e in sw_rand_evals))
                    for k in ("post_shock_rmse", "crash_rate", "torque_mse_post")
                }

                # Ambient Haar random orthogonal O(d)
                amb_rand_evals = []
                for rd in gauges["out_rand"]:
                    m_ar = build_teleported_controller(
                        _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                        rd["S"], rd["b"], input_mode="bus", device=device,
                    )
                    amb_rand_evals.append(_eval_cl_env(env, m_ar, device=device, n_eval_eps=n_eval_eps, seed=17990))
                amb_rand_mean = {
                    k: float(statistics.mean(e[k] for e in amb_rand_evals))
                    for k in ("post_shock_rmse", "crash_rate", "torque_mse_post")
                }

                # Native Target DAgger Ceiling (upper bound — WITH target robotics episodes)
                nat_m = BusCoupledControllerModel(
                    tgt_bb, w_bus_tgt, env.input_dim, env.output_dim,
                    seed=17996 + abs(hash((tgt_tag, ename))) % 97,
                ).to(device)
                train_closed_loop_dagger(
                    nat_m, env, device=device, n_rounds=dagger_rounds,
                    init_steps=dag_init, dagger_steps=dagger_updates,
                    batch_size=4 if dry else 32, n_rollout_eps=dagger_eps,
                    lr=2e-3, seed=17997, verbose=False,
                )
                ev_native = _eval_cl_env(env, nat_m, device=device, n_eval_eps=n_eval_eps, seed=17990)

                # Export live closed-loop trajectory demo JSON for quad2d
                if ename == "quad2d":
                    demo_path = pdir / f"demo_quad2d_{pkey}.json"
                    demo_ctrls = {
                        "zero_shot_sw_orth": FrozenControllerWrapper(m_sw_orth, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "zero_shot_iso_proc": FrozenControllerWrapper(m_iso_proc, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "zero_shot_ridge": FrozenControllerWrapper(m_ridge, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "native_target": FrozenControllerWrapper(nat_m, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "nominal_pd": NominalPDController(),
                        "oracle": OracleController(),
                    }
                    export_demo_trajectories(demo_ctrls, env, seed=17999, n_episodes=2, output_path=demo_path)

                env_res[ename] = {
                    "source_eval": src_evals[ename],
                    "native_target": ev_native,
                    "zeroshot_iso_proc": ev_iso_proc,
                    "zeroshot_sw_orth": ev_sw_orth,
                    "zeroshot_sw_both": ev_sw_both,
                    "zeroshot_ridge": ev_ridge,
                    "zeroshot_sw_rand_mean": sw_rand_mean,
                    "zeroshot_sw_rand_draws": sw_rand_evals,
                    "zeroshot_amb_rand_mean": amb_rand_mean,
                }
                print(
                    f"[Exp17L Phase3 {pkey} | {ename}] Native={ev_native['post_shock_rmse']:.4f} | "
                    f"IsoProc={ev_iso_proc['post_shock_rmse']:.4f} ({ev_iso_proc['crash_rate']*100:.0f}%cr) | "
                    f"ZeroShear_O(r)xD+={ev_sw_orth['post_shock_rmse']:.4f} ({ev_sw_orth['crash_rate']*100:.0f}%cr) | "
                    f"SW_Both={ev_sw_both['post_shock_rmse']:.4f} ({ev_sw_both['crash_rate']*100:.0f}%cr) | "
                    f"Ridge={ev_ridge['post_shock_rmse']:.4f} ({ev_ridge['crash_rate']*100:.0f}%cr) | "
                    f"SW_Rand={sw_rand_mean['post_shock_rmse']:.4f} | Amb_Rand={amb_rand_mean['post_shock_rmse']:.4f}",
                    flush=True,
                )

            del tgt_bb, w_bus_tgt
            _cleanup_mem()

            # RowShuffle(Target) causal kill-switch on the exact same Zero-Shot O(r)xD_+ & Ridge pipeline!
            rs_bb, _ = _load_robotics_crystal(
                tgt_tag, phase1_results=phase1_results, mode="row_shuffle",
                device=device, compute_dtype=compute_dtype, dry=dry,
            )
            w_bus_rs, _ = train_bus_adapter_on_test_tone(
                rs_bb, d_model=d_tgt, steps=bus_steps, batch_size=8 if dry else 64,
                lr=3e-3, device=device, seed=17998, label=f"rs:{tgt_tag}",
            )
            _, H_rs = _collect_synthetic_probe_states(
                rs_bb, w_bus_rs, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
                batch_size=8 if dry else 32, device=device, seed=17982,
            )
            rs_sw = fit_spectral_whitened_orth_gauge(
                H_rs, H_src, rank_cap=32 if dry else 128, var_thresh=0.999, reg_rel=0.05, n_rand_draws=1, seed=17999
            )
            rs_ridge = _fit_ridge_map(H_rs, H_src, ridge_rel=0.05)
            for ename in envs_to_run:
                env = env_objs[ename]
                sc = src_cpu_state[ename]

                class _SrcShellRS:
                    obs_to_bus = sc["obs_to_bus"]
                    input_enc = sc["input_enc"]
                    decoder = sc["decoder"]

                m_rs_sw = build_teleported_controller(
                    _SrcShellRS, rs_bb, w_bus_rs, rs_sw["S"], rs_sw["b"], input_mode="bus", device=device  # type: ignore[arg-type]
                )
                m_rs_rg = build_teleported_controller(
                    _SrcShellRS, rs_bb, w_bus_rs, rs_ridge["S"], rs_ridge["b"], input_mode="bus", device=device  # type: ignore[arg-type]
                )
                env_res[ename]["row_shuffle_sw_orth"] = _eval_cl_env(env, m_rs_sw, device=device, n_eval_eps=n_eval_eps, seed=17990)
                env_res[ename]["row_shuffle_ridge"] = _eval_cl_env(env, m_rs_rg, device=device, n_eval_eps=n_eval_eps, seed=17990)
                print(
                    f"[Exp17L Phase3 {pkey} | {ename} RowShuffle] "
                    f"RS_SW={env_res[ename]['row_shuffle_sw_orth']['post_shock_rmse']:.4f} "
                    f"({env_res[ename]['row_shuffle_sw_orth']['crash_rate']*100:.0f}%cr) | "
                    f"RS_Ridge={env_res[ename]['row_shuffle_ridge']['post_shock_rmse']:.4f}",
                    flush=True,
                )
            del rs_bb, w_bus_rs
            _cleanup_mem()

            rec = {
                "schema_version": SCHEMA_VERSION,
                "pair": pkey,
                "source": src_tag,
                "target": tgt_tag,
                "d_src": d_src,
                "d_tgt": d_tgt,
                "bus_meta_src": bus_meta_src,
                "bus_meta_tgt": bus_meta_tgt,
                "gauge_diagnostics": {
                    **gauges["diagnostics"],
                    "out_sw_orth_fit_r2": float(out_sw_orth["fit_r2"]),
                    "out_sw_orth_rank_r": int(out_sw_orth["rank_r"]),
                    "out_sw_orth_orth_err": float(out_sw_orth["orth_err"]),
                    "out_sw_orth_whitened_cos": float(out_sw_orth["whitened_cos"]),
                    "out_sw_orth_kappa_tgt": float(out_sw_orth["kappa_x"]),
                    "out_sw_orth_kappa_src": float(out_sw_orth["kappa_y"]),
                    "out_sw_orth_aniso_ratio": float(out_sw_orth["spectral_anisotropy_ratio"]),
                    "out_sw_rand_mean_r2": float(statistics.mean(d["fit_r2"] for d in out_sw_orth["rand_draws"])),
                    "in_sw_orth_fit_r2": float(in_sw_orth["fit_r2"]),
                    "row_shuffle_sw_fit_r2": float(rs_sw["fit_r2"]),
                },
                "envs": env_res,
            }
            atomic_write_json(ppath, strip_non_json(rec))
            pair_results[pkey] = rec
            if s3_sync_prefix:
                sync_dir_to_s3(out_dir, s3_sync_prefix)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "classical_baselines": classical_baselines,
        "pairs": pair_results,
    }
    atomic_write_json(out_dir / "phase3_summary.json", strip_non_json(summary))
    return summary


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase IX — Exp 17L: Third-Party Protein LLMs (ProGen2 vs ProtGPT2), Cross-Kingdom Stitch, Protein Quadrotor & O(r) x D_+ Gauge Dissection."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--phases", default="1,2,3", help="Comma-separated phases to run: 1,2,3")
    p.add_argument("--progen-models", default="progen2_small,progen2_medium,progen2_large")
    p.add_argument("--stitch-pairs", default=None, help="Optional comma-separated Phase 2 pairs a:b")
    p.add_argument("--teleport-pairs", default="qwen25_7b:progen2_medium,qwen25_7b:progen2_large,feynman_v2:progen2_medium,feynman_v2:progen2_large,feynman_v2:qwen25_7b")
    p.add_argument("--envs", default="quad2d,arm2link")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--p2-train-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-perm", type=int, default=50)
    p.add_argument("--bus-steps", type=int, default=1200)
    p.add_argument("--dagger-rounds", type=int, default=4)
    p.add_argument("--dagger-eps", type=int, default=48)
    p.add_argument("--dagger-updates", type=int, default=120)
    p.add_argument("--n-eval-eps", type=int, default=64)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    compute_dtype = torch.float32 if (args.dry or dev.type == "cpu") else dtype_map[args.dtype]

    phases = {s.strip() for s in args.phases.split(",") if s.strip()}
    progen_models = [s.strip() for s in args.progen_models.split(",") if s.strip() and s.strip().lower() != "none"]
    if args.dry:
        progen_models = ["progen2_small"]
    raw_pairs = [tuple(p.strip().split(":")) for p in args.teleport_pairs.split(",") if ":" in p]
    if args.dry:
        raw_pairs = [("qwen25_7b", "progen2_small"), ("feynman_v2", "qwen25_7b")]
    envs_to_run = [s.strip() for s in args.envs.split(",") if s.strip()]
    if args.dry:
        envs_to_run = ["quad2d"]

    t0 = time.time()
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17l_thirdparty_protein_and_gauge",
        "device": str(dev),
        "dtype": str(compute_dtype),
        "dry": bool(args.dry),
    }

    p1_models: dict[str, Any] = {}
    if is_valid_json(out_dir / "phase1_summary.json"):
        p1_models = dict(_load_json(out_dir / "phase1_summary.json").get("models", {}))
    if "1" in phases:
        p1 = run_phase1_protein_axiom_triple(
            out_dir=out_dir,
            s3_sync_prefix=args.s3_sync_prefix,
            device=dev,
            compute_dtype=compute_dtype,
            train_steps=12 if args.dry else int(args.train_steps),
            p2_train_steps=12 if args.dry else int(args.p2_train_steps),
            batch_size=8 if args.dry else int(args.batch_size),
            progen_models=progen_models,
            dry=bool(args.dry),
            resume=bool(args.resume),
        )
        p1_models.update(p1["models"])
        summary["phase1"] = {"schema_version": SCHEMA_VERSION, "models": p1_models}

    if "2" in phases:
        spairs = (
            [tuple(x.strip().split(":")) for x in args.stitch_pairs.split(",") if ":" in x]
            if args.stitch_pairs
            else None
        )
        p2 = run_phase2_cross_kingdom_stitch(
            out_dir=out_dir,
            s3_sync_prefix=args.s3_sync_prefix,
            phase1_results=p1_models,
            device=dev,
            compute_dtype=compute_dtype,
            train_steps=12 if args.dry else int(args.train_steps),
            batch_size=8 if args.dry else int(args.batch_size),
            progen_models=progen_models,
            n_perm=4 if args.dry else int(args.n_perm),
            dry=bool(args.dry),
            resume=bool(args.resume),
            stitch_pairs=spairs,  # type: ignore[arg-type]
        )
        summary["phase2"] = p2

    if "3" in phases:
        p3 = run_phase3_protein_quadrotor_and_gauge_group(
            out_dir=out_dir,
            s3_sync_prefix=args.s3_sync_prefix,
            phase1_results=p1_models,
            device=dev,
            compute_dtype=compute_dtype,
            bus_steps=15 if args.dry else int(args.bus_steps),
            dagger_rounds=1 if args.dry else int(args.dagger_rounds),
            dagger_eps=2 if args.dry else int(args.dagger_eps),
            dagger_updates=5 if args.dry else int(args.dagger_updates),
            n_eval_eps=4 if args.dry else int(args.n_eval_eps),
            pairs=raw_pairs,  # type: ignore[arg-type]
            envs_to_run=envs_to_run,
            dry=bool(args.dry),
            resume=bool(args.resume),
        )
        summary["phase3"] = p3

    summary["elapsed_sec"] = float(time.time() - t0)
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    if args.s3_sync_prefix:
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17L] ALL REQUESTED PHASES COMPLETE in {summary['elapsed_sec']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
