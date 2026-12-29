"""Phase 2: Architecture x Scale x MoE Phase Diagram (V5 Physics of Neuron Evolution).

Supports 6 families across dense Pre-LN SwiGLU, Sparse MoE SwiGLU, and Biased-GELU scale ladder:
  - olmo1-7b     : allenai/OLMo-7B-0424-hf   (Pre-LN SwiGLU; 5%=step32500-tokens136B, 100%=step651581-tokens2731B)
  - olmoe-1b-7b  : allenai/OLMoE-1B-7B-0924  (Sparse MoE SwiGLU 64E top-8; 5%=step60000-tokens251B, 100%=step1220000-tokens5117B)
  - pythia70m    : EleutherAI/pythia-70m     (Biased GELU; 5%=step7000, 100%=step143000)
  - pythia410m   : EleutherAI/pythia-410m    (Biased GELU; 5%=step7000, 100%=step143000)
  - pythia1.4b   : EleutherAI/pythia-1.4b    (Biased GELU; 5%=step7000, 100%=step143000)
  - pythia12b    : EleutherAI/pythia-12b     (Biased GELU; 5%=step7000, 100%=step143000)

Measurements (strictly fp32 / fp64):
  - Gate-0: Exact fp32 MLP/MoE recomputation parity check.
  - Measurement A: Quantile 3-Factor BPR_kl (top_1pct, top_7.8pct, bot_92.2pct;
    BPR_kl_raw_imm, BPR_kl_raw_h9, F1, F2, F3_imm, F3_h9 + 95% CIs) across 4 layers.
    For MoE: BOTH total_routed (layer-wide across 64 experts) AND intra_expert (active tokens).
  - Measurement B: F1_trained / F1_init (Frobenius-matched Gaussian weights; top_1pct,
    top_7.8pct, bot_92.2pct). For MoE: BOTH total_routed AND intra_expert.
  - Measurement C: Layer-wide weak-activation ablation (q in {0.50, 0.75, 0.922, 0.95, 0.99})
    native vs Haar-rotated BOTH Zero-Ablation AND Mean-Ablation + rho_mean.
    For MoE: BOTH intra_expert AND layer_wide.
  - Measurement D: Alignment-Free H_ALIGN at 5% -> 100% (E_tok, AUROC_probe(5%),
    AUROC_neuron(5%), Delta_align(5%), h_perp within-cluster cosine rare_tail vs rotated,
    and frac(K* >= 2)).

Output:
  <out_dir>/p2_{family}.json (atomic write, HF cache evicted between checkpoints).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    _is_rms_norm,
    _layer_norm_unit,
    _norm_eps,
    _rms_norm_unit,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adaptive_ward_select_k,
    orthogonalize_residuals,
    sample_distinct_token_twins,
    ward_cluster_fit,
)
from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    ABLATION_Q_LEVELS,
    F1_INIT_BINS,
    _ablate_rotated_direction_fp32,
    _ablate_signed_matched_norm_fp32,
    compute_f1_trained_vs_init_fp32,
    kl_div_from_logits_fp32,
    load_wikitext_corpus,
    make_full_orthogonal_matrix_fp32,
    mask_weakest_native_fp32,
    mask_weakest_rotated_fp32,
    quantile_mean_sq_energy_fp32,
    ratio_hierarchical_bootstrap_ci,
    sample_quantile_bin_positions,
)
from studies.clean_neuron_evolution.experiments.run_v4_forensic_and_halign import (
    _cleanup_hf_model_cache,
    compute_auroc_fp64,
    compute_within_cluster_cosine_tightness,
    fit_eval_ridge_probe_auroc,
)


# ---------------------------------------------------------------------------
# Verified Hugging Face Repositories & Revisions for Phase 2
# ---------------------------------------------------------------------------

P2_FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "olmo1-7b": {
        "model_id": "allenai/OLMo-7B-0424-hf",
        "rev_5pct": "step32500-tokens136B",      # 4.99% of 651,581 steps
        "rev_final": "step651581-tokens2731B",   # 100% (2.73T tokens)
        "layers": [4, 12, 20, 28],               # 32 layers total
        "batch_size": 8,
        "is_moe": False,
        "both_poles": True,
        "n_params_approx": 6.89e9,
    },
    "olmoe-1b-7b": {
        "model_id": "allenai/OLMoE-1B-7B-0924",
        "rev_5pct": "step60000-tokens251B",      # 4.92% of 1,220,000 steps
        "rev_final": "step1220000-tokens5117B",  # 100% (5.12T tokens)
        "layers": [2, 6, 10, 14],                # 16 layers total
        "batch_size": 8,
        "is_moe": True,
        "both_poles": True,
        "n_params_approx": 6.92e9,
        "n_active_params_approx": 1.3e9,
    },
    "pythia70m": {
        "model_id": "EleutherAI/pythia-70m",
        "rev_5pct": "step7000",                  # 4.90% of 143,000 steps
        "rev_final": "step143000",
        "layers": [1, 2, 3, 4],                  # 6 layers total
        "batch_size": 32,
        "is_moe": False,
        "both_poles": False,
        "n_params_approx": 7.0e7,
    },
    "pythia410m": {
        "model_id": "EleutherAI/pythia-410m",
        "rev_5pct": "step7000",
        "rev_final": "step143000",
        "layers": [3, 9, 15, 21],                # 24 layers total
        "batch_size": 16,
        "is_moe": False,
        "both_poles": False,
        "n_params_approx": 4.05e8,
    },
    "pythia1.4b": {
        "model_id": "EleutherAI/pythia-1.4b",
        "rev_5pct": "step7000",
        "rev_final": "step143000",
        "layers": [3, 9, 15, 21],                # 24 layers total
        "batch_size": 12,
        "is_moe": False,
        "both_poles": False,
        "n_params_approx": 1.41e9,
    },
    "pythia12b": {
        "model_id": "EleutherAI/pythia-12b",
        "rev_5pct": "step7000",
        "rev_final": "step143000",
        "layers": [4, 13, 22, 31],               # 36 layers total
        "batch_size": 4,
        "is_moe": False,
        "both_poles": False,
        "n_params_approx": 1.18e10,
    },
}

P2_QUANTILE_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("top_1pct", 0.990, 1.000),
    ("top_7.8pct", 0.922, 1.000),
    ("bot_92.2pct", 0.000, 0.922),
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure fp32 Mean-Ablation, rho_mean, and Fast Orthogonal Transform Helpers
# ---------------------------------------------------------------------------

def mask_weakest_native_mean_fp32(
    a: torch.Tensor,
    mean_vec: torch.Tensor,
    threshold: float,
) -> Tuple[torch.Tensor, float]:
    """Mean-ablate activations with |a| < threshold in the native basis (strictly fp32).

    Replaces masked entries with per-neuron corpus mean mu_j instead of 0.0,
    eliminating coherent rank-1 mean-shift bias in biased GELU MLPs.
    """
    a32 = a.to(torch.float32)
    mu32 = mean_vec.to(device=a32.device, dtype=torch.float32)
    while mu32.ndim < a32.ndim:
        mu32 = mu32.unsqueeze(0)
    keep = a32.abs() >= float(threshold)
    masked = torch.where(keep, a32, mu32.expand_as(a32))
    frac_ablated = float(1.0 - keep.to(torch.float32).mean().item())
    return masked, frac_ablated


def mask_weakest_rotated_mean_fp32(
    a: torch.Tensor,
    R: torch.Tensor,
    mean_vec: torch.Tensor,
    threshold: float,
) -> Tuple[torch.Tensor, float]:
    """Mean-ablate weakest |a_rot| < threshold in Haar-rotated basis R and rotate back (fp32).

    In rotated coordinates a_rot = a @ R.T, the exact coordinate mean is mu_rot = mu @ R.T.
    """
    a32 = a.to(torch.float32)
    mu32 = mean_vec.to(device=a32.device, dtype=torch.float32)
    a_rot = torch.matmul(a32, R.t())
    mu_rot = torch.matmul(mu32, R.t())
    while mu_rot.ndim < a_rot.ndim:
        mu_rot = mu_rot.unsqueeze(0)
    keep = a_rot.abs() >= float(threshold)
    a_rot_masked = torch.where(keep, a_rot, mu_rot.expand_as(a_rot))
    a_back = torch.matmul(a_rot_masked, R)
    frac_ablated = float(1.0 - keep.to(torch.float32).mean().item())
    return a_back, frac_ablated


def compute_rho_mean_fp64(
    a_samples: np.ndarray,
    bulk_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute mean-floor bias energy rho_mean = ||mu||_2^2 / E[||a - mu||_2^2] in fp64.

    Reports both full-layer rho_mean_all and bulk (|a| < bulk_threshold) rho_mean_bulk.
    """
    arr = np.asarray(a_samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"a_samples must be 2D [N>=2, D], got {arr.shape}")

    mu_all = arr.mean(axis=0)
    var_all = np.mean((arr - mu_all[None, :]) ** 2, axis=0)
    mean_e_all = float(np.dot(mu_all, mu_all))
    var_e_all = float(np.sum(var_all))
    rho_all = float(mean_e_all / max(var_e_all, 1e-12))

    if bulk_threshold is None:
        bulk_threshold = float(np.quantile(np.abs(arr), 0.922))
    bulk = np.where(np.abs(arr) < float(bulk_threshold), arr, 0.0)
    mu_bulk = bulk.mean(axis=0)
    var_bulk = np.mean((bulk - mu_bulk[None, :]) ** 2, axis=0)
    mean_e_bulk = float(np.dot(mu_bulk, mu_bulk))
    var_e_bulk = float(np.sum(var_bulk))
    rho_bulk = float(mean_e_bulk / max(var_e_bulk, 1e-12))

    return {
        "rho_mean_all": rho_all,
        "rho_mean_bulk": rho_bulk,
        "mean_energy_all": mean_e_all,
        "var_energy_all": var_e_all,
        "mean_energy_bulk": mean_e_bulk,
        "var_energy_bulk": var_e_bulk,
        "bulk_threshold_922": float(bulk_threshold),
    }


def fwht_fp32(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (exact orthogonal)."""
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {d}")
    y = x.to(torch.float32)
    orig_shape = y.shape
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return y.reshape(orig_shape) * (1.0 / math.sqrt(float(d)))


class FastOrthogonalTransform:
    """Memory-efficient exact orthogonal transform Q in O(D) for high-D spaces (e.g. D=65536).

    For D <= dense_threshold: uses exact dense Haar-uniform Q from QR + Mezzadri sign fix.
    For power-of-2 D > dense_threshold: uses exact orthogonal Q(x) = fwht(fwht(x * d1)[..., perm] * d2) * d3
    with exact inverse Q^T(y) = fwht(fwht(y * d3) * d2)[..., inv_perm] * d1.
    """

    def __init__(
        self,
        dim: int,
        seed: int,
        device: torch.device,
        dense_threshold: int = 8192,
    ) -> None:
        self.dim = int(dim)
        self.device = device
        self.use_dense = (self.dim <= int(dense_threshold)) or ((self.dim & (self.dim - 1)) != 0)
        if self.use_dense:
            self.Q: Optional[torch.Tensor] = make_full_orthogonal_matrix_fp32(self.dim, seed=seed, device=device)
            self.d1 = self.d2 = self.d3 = self.perm = self.inv_perm = None
        else:
            self.Q = None
            rng = np.random.default_rng(int(seed))
            d1 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
            d2 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
            d3 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
            perm = rng.permutation(self.dim).astype(np.int64)
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(self.dim, dtype=np.int64)
            self.d1 = torch.as_tensor(d1, dtype=torch.float32, device=device)
            self.d2 = torch.as_tensor(d2, dtype=torch.float32, device=device)
            self.d3 = torch.as_tensor(d3, dtype=torch.float32, device=device)
            self.perm = torch.as_tensor(perm, dtype=torch.long, device=device)
            self.inv_perm = torch.as_tensor(inv_perm, dtype=torch.long, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute x @ Q.T strictly in fp32."""
        x32 = x.to(torch.float32)
        if self.use_dense:
            assert self.Q is not None
            return torch.matmul(x32, self.Q.t())
        assert self.d1 is not None and self.d2 is not None and self.d3 is not None and self.perm is not None
        y = fwht_fp32(x32 * self.d1)
        y = y[..., self.perm]
        y = fwht_fp32(y * self.d2) * self.d3
        return y

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Compute y @ Q strictly in fp32 (exact inverse of forward)."""
        y32 = y.to(torch.float32)
        if self.use_dense:
            assert self.Q is not None
            return torch.matmul(y32, self.Q)
        assert self.d1 is not None and self.d2 is not None and self.d3 is not None and self.inv_perm is not None
        x = fwht_fp32(y32 * self.d3) * self.d2
        x = x[..., self.inv_perm]
        x = fwht_fp32(x) * self.d1
        return x


# ---------------------------------------------------------------------------
# Unified fp32 Sparse MoE Adapter (supports OlmoeExperts fused & ModuleList)
# ---------------------------------------------------------------------------

class OlmoeAdapter:
    """Unified fp32 adapter for OlmoeForCausalLM (and mock SwiGLU Sparse MoE models).

    Handles BOTH:
      - transformers >= 5.x fused OlmoeExperts (3D gate_up_proj & down_proj + OlmoeTopKRouter)
      - transformers 4.x / ModuleList experts (experts[e].{gate_proj, up_proj, down_proj} + nn.Linear gate)

    Strictly computes routing, pre-MLP RMSNorm folding, intra-expert SwiGLU activations,
    routed layer-wide activations, Gate-0 fp32 parity, and zero/mean ablation hooks in fp32.
    """

    def __init__(self, model: nn.Module, layers: Sequence[nn.Module]) -> None:
        self.model = model
        self.model_family = "olmoe"
        self.arch = "swiglu_moe"
        self.layers = list(layers)
        self.n_layers = len(self.layers)
        if self.n_layers == 0:
            raise ValueError("MoE model has zero decoder layers")

        mlp0 = self.layers[0].mlp
        self.is_fused = hasattr(mlp0.experts, "gate_up_proj")
        if self.is_fused:
            self.num_experts = int(mlp0.experts.gate_up_proj.shape[0])
            self.d_exp = int(mlp0.experts.down_proj.shape[2])
            self.d_model = int(mlp0.experts.down_proj.shape[1])
        else:
            self.num_experts = len(mlp0.experts)
            self.d_exp = int(mlp0.experts[0].down_proj.weight.shape[1])
            self.d_model = int(mlp0.experts[0].down_proj.weight.shape[0])

        self.d_total = self.num_experts * self.d_exp
        cfg = getattr(model, "config", None)
        gate0 = mlp0.gate
        self.top_k = int(
            getattr(gate0, "top_k", getattr(mlp0, "top_k", getattr(cfg, "num_experts_per_tok", 8)))
        )
        self.norm_topk_prob = bool(
            getattr(gate0, "norm_topk_prob", getattr(mlp0, "norm_topk_prob", getattr(cfg, "norm_topk_prob", False)))
        )

    @classmethod
    def from_model(cls, model: nn.Module) -> "OlmoeAdapter":
        tower = getattr(model, "model", model)
        if not hasattr(tower, "layers"):
            raise ValueError("MoE model missing .model.layers")
        layers = list(tower.layers)
        if not layers or not hasattr(layers[0], "mlp") or not hasattr(layers[0].mlp, "experts"):
            raise ValueError("Layer 0 missing .mlp.experts for OlmoeAdapter")
        return cls(model=model, layers=layers)

    def _pre_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        return getattr(self.layers[layer], "post_attention_layernorm", None)

    def get_router_weight_fp32(self, layer: int) -> torch.Tensor:
        return self.layers[layer].mlp.gate.weight.detach().to(torch.float32)

    def get_expert_weights_fp32(
        self,
        layer: int,
        expert_idx: int,
        fold_pre_ln: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Return fp32 {'W_g', 'W_u', 'W_down'} for expert_idx in layer."""
        mlp = self.layers[layer].mlp
        if self.is_fused:
            gu = mlp.experts.gate_up_proj[expert_idx].detach().to(torch.float32)
            W_g, W_u = gu.chunk(2, dim=0)
            W_down = mlp.experts.down_proj[expert_idx].detach().to(torch.float32)
        else:
            exp = mlp.experts[expert_idx]
            W_g = exp.gate_proj.weight.detach().to(torch.float32)
            W_u = exp.up_proj.weight.detach().to(torch.float32)
            W_down = exp.down_proj.weight.detach().to(torch.float32)

        if fold_pre_ln:
            pre_norm = self._pre_mlp_norm(layer)
            if pre_norm is not None and getattr(pre_norm, "weight", None) is not None:
                gamma = pre_norm.weight.detach().to(torch.float32)
                W_g = W_g * gamma.unsqueeze(0)
                W_u = W_u * gamma.unsqueeze(0)
        return {"W_g": W_g.contiguous(), "W_u": W_u.contiguous(), "W_down": W_down.contiguous()}

    def route_fp32(self, layer: int, h_post_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact fp32 top-k routing matching OlmoeTopKRouter.

        Args:
            h_post_norm: [..., d_model] post-RMSNorm MLP input.
        Returns:
            top_k_weights: [N, top_k] fp32
            top_k_index:   [N, top_k] int64
        """
        h_flat = h_post_norm.reshape(-1, self.d_model).to(torch.float32)
        w_gate = self.get_router_weight_fp32(layer).to(device=h_flat.device)
        router_logits = F.linear(h_flat, w_gate)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return top_k_weights, top_k_index

    def compute_moe_forward_fp32(
        self,
        layer: int,
        h_post_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Exact fp32 forward pass through MoE block returning routed activations & output.

        Args:
            h_post_norm: [B, T, d_model] (output of post_attention_layernorm).
        Returns dict with:
            'h_post_norm': [B, T, d_model] fp32
            'top_k_weights': [B, T, top_k] fp32
            'top_k_index': [B, T, top_k] int64
            'y_out': [B, T, d_model] fp32
        """
        B, T, D = h_post_norm.shape
        h_flat = h_post_norm.reshape(-1, D).to(torch.float32)
        top_k_weights, top_k_index = self.route_fp32(layer, h_flat)
        y_flat = torch.zeros_like(h_flat, dtype=torch.float32)

        for e in range(self.num_experts):
            hit_mask = (top_k_index == e)
            if not bool(hit_mask.any().item()):
                continue
            tok_idx, k_pos = torch.where(hit_mask)
            w_e = self.get_expert_weights_fp32(layer, e, fold_pre_ln=False)
            he = h_flat[tok_idx]
            u_e = F.silu(F.linear(he, w_e["W_g"])) * F.linear(he, w_e["W_u"])
            a_e = u_e * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            y_e = F.linear(a_e, w_e["W_down"])
            y_flat.index_add_(0, tok_idx, y_e)

        return {
            "h_post_norm": h_post_norm.to(torch.float32),
            "top_k_weights": top_k_weights.reshape(B, T, self.top_k),
            "top_k_index": top_k_index.reshape(B, T, self.top_k),
            "y_out": y_flat.reshape(B, T, D),
        }

    @torch.inference_mode()
    def capture_moe_io_fp32(
        self,
        input_ids: torch.Tensor,
        layers: Sequence[int],
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """Capture exact fp32 post-norm MLP input h_in, routing (top_k_weights, top_k_index), and live y_out."""
        cap_in: Dict[int, torch.Tensor] = {}
        cap_out: Dict[int, torch.Tensor] = {}
        handles = []
        for lyr in layers:
            def _make_hook(l_i: int):
                def _hook(_mod, inp, out):
                    cap_in[l_i] = inp[0].detach().to(torch.float32)
                    y = out[0] if isinstance(out, tuple) else out
                    cap_out[l_i] = y.detach().to(torch.float32)
                return _hook
            handles.append(self.layers[lyr].mlp.register_forward_hook(_make_hook(lyr)))
        try:
            _ = self.model(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()

        out_dict: Dict[int, Dict[str, torch.Tensor]] = {}
        for lyr in layers:
            h_in = cap_in[lyr]
            B, T, _ = h_in.shape
            tk_w, tk_idx = self.route_fp32(lyr, h_in)
            out_dict[lyr] = {
                "h_in": h_in,
                "y_out": cap_out[lyr],
                "top_k_weights": tk_w.reshape(B, T, self.top_k),
                "top_k_index": tk_idx.reshape(B, T, self.top_k),
            }
        return out_dict

    @torch.inference_mode()
    def gate0_parity_check(
        self,
        input_ids: torch.Tensor,
        layers: Sequence[int],
        tol: float = 2e-2,
    ) -> Dict[str, Any]:
        """Verify our fp32 MoE forward recomputation matches live layer.mlp output within tol."""
        io = self.capture_moe_io_fp32(input_ids, layers=layers)
        max_rel_err = 0.0
        per_layer: Dict[int, float] = {}
        for lyr in layers:
            recomp = self.compute_moe_forward_fp32(lyr, io[lyr]["h_in"])["y_out"]
            live = io[lyr]["y_out"]
            diff = float(torch.linalg.norm(recomp - live).item())
            denom = max(float(torch.linalg.norm(live).item()), 1e-8)
            rel_err = diff / denom
            per_layer[int(lyr)] = rel_err
            max_rel_err = max(max_rel_err, rel_err)
        if max_rel_err > tol:
            raise RuntimeError(f"MoE Gate-0 parity failed: max_rel_err={max_rel_err:.4e} > tol={tol:.4e}")
        return {"max_rel_err": float(max_rel_err), "per_layer": per_layer}

    def extract_write_vector_fp32(self, layer: int, expert_idx: int, neuron_idx: int) -> np.ndarray:
        w_e = self.get_expert_weights_fp32(layer, expert_idx, fold_pre_ln=False)
        return w_e["W_down"][:, neuron_idx].cpu().numpy().astype(np.float32, copy=True)

    def extract_intra_rotated_write_vector_fp32(
        self, layer: int, expert_idx: int, rot_row: np.ndarray
    ) -> np.ndarray:
        w_e = self.get_expert_weights_fp32(layer, expert_idx, fold_pre_ln=False)
        r = torch.as_tensor(rot_row, dtype=torch.float32, device=w_e["W_down"].device)
        return torch.matmul(w_e["W_down"], r).cpu().numpy().astype(np.float32, copy=True)

    def extract_total_rotated_write_vector_fp32(
        self, layer: int, rot_row: np.ndarray
    ) -> np.ndarray:
        """Compute exact W_down_total @ r = sum_e W_down[e] @ r_e in fp32."""
        r_full = np.asarray(rot_row, dtype=np.float32).reshape(self.num_experts, self.d_exp)
        w0 = self.get_expert_weights_fp32(layer, 0, fold_pre_ln=False)["W_down"]
        acc = torch.zeros(self.d_model, dtype=torch.float32, device=w0.device)
        for e in range(self.num_experts):
            w_d = self.get_expert_weights_fp32(layer, e, fold_pre_ln=False)["W_down"]
            r_e = torch.as_tensor(r_full[e], dtype=torch.float32, device=w_d.device)
            acc += torch.matmul(w_d, r_e)
        return acc.cpu().numpy().astype(np.float32, copy=True)

    @torch.inference_mode()
    def inject_delta_at_tokens_fp32(
        self,
        input_ids: torch.Tensor,
        layer: int,
        token_positions: Tuple[torch.Tensor, torch.Tensor],
        deltas_fp32: torch.Tensor,
    ) -> torch.Tensor:
        """Add deltas_fp32 [N, d_model] to layer.mlp output strictly at marked token positions."""
        b_idx, s_idx = token_positions
        deltas_t = deltas_fp32.to(device=input_ids.device, dtype=torch.float32)

        def _hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            y = out[0] if is_tuple else out
            y_mod = y.clone()
            y_sel = y_mod[b_idx, s_idx, :].to(torch.float32) + deltas_t
            y_mod[b_idx, s_idx, :] = y_sel.to(dtype=y_mod.dtype)
            return (y_mod,) + out[1:] if is_tuple else y_mod

        handle = self.layers[layer].mlp.register_forward_hook(_hook)
        try:
            out = self.model(input_ids=input_ids)
        finally:
            handle.remove()
        logits = out.logits if hasattr(out, "logits") else out
        return logits.to(torch.float32)

    def make_ablation_forward_hook(
        self,
        layer: int,
        scope: Literal["intra_expert", "layer_wide"],
        basis: Literal["native", "rotated"],
        mode: Literal["zero", "mean"],
        threshold: float,
        mean_by_expert: Optional[Dict[int, torch.Tensor]] = None,
        R_by_expert: Optional[Dict[int, torch.Tensor]] = None,
        mean_layer_wide: Optional[torch.Tensor] = None,
        ortho_layer_wide: Optional[FastOrthogonalTransform] = None,
        frac_tracker: Optional[List[float]] = None,
    ):
        """Return a forward hook on layer.mlp that replaces its output with fp32 ablated MoE output."""
        adapter = self

        def _hook(_mod, inp, out):
            is_tuple = isinstance(out, tuple)
            y_orig = out[0] if is_tuple else out
            h_in = inp[0].to(torch.float32)
            B, T, D = h_in.shape
            N = B * T
            h_flat = h_in.reshape(N, D)
            tk_w, tk_idx = adapter.route_fp32(layer, h_flat)

            if scope == "intra_expert":
                y_flat = torch.zeros_like(h_flat, dtype=torch.float32)
                n_abl = 0
                n_tot = 0
                for e in range(adapter.num_experts):
                    hit_mask = (tk_idx == e)
                    if not bool(hit_mask.any().item()):
                        continue
                    tok_idx, k_pos = torch.where(hit_mask)
                    w_e = adapter.get_expert_weights_fp32(layer, e, fold_pre_ln=False)
                    he = h_flat[tok_idx]
                    u_e = F.silu(F.linear(he, w_e["W_g"])) * F.linear(he, w_e["W_u"])
                    a_e = u_e * tk_w[tok_idx, k_pos].unsqueeze(-1)  # [n_hit, d_exp]

                    if basis == "native":
                        if mode == "zero":
                            a_mod, fz = mask_weakest_native_fp32(a_e, threshold)
                        else:
                            assert mean_by_expert is not None
                            a_mod, fz = mask_weakest_native_mean_fp32(a_e, mean_by_expert[e], threshold)
                    else:
                        assert R_by_expert is not None
                        R_e = R_by_expert[e]
                        if mode == "zero":
                            a_mod, fz = mask_weakest_rotated_fp32(a_e, R_e, threshold)
                        else:
                            assert mean_by_expert is not None
                            a_mod, fz = mask_weakest_rotated_mean_fp32(a_e, R_e, mean_by_expert[e], threshold)

                    n_el = int(a_e.numel())
                    n_abl += int(round(fz * n_el))
                    n_tot += n_el
                    y_e = F.linear(a_mod, w_e["W_down"])
                    y_flat.index_add_(0, tok_idx, y_e)

                if frac_tracker is not None and n_tot > 0:
                    frac_tracker.append(float(n_abl / n_tot))
                y_new = y_flat.reshape(B, T, D).to(dtype=y_orig.dtype)
                return (y_new,) + out[1:] if is_tuple else y_new

            # scope == "layer_wide": full [N, E * d_exp] routed activation space
            # Process in token chunks to keep peak GPU memory bounded (~64 * 65536 * 4B = 16MB)
            chunk_size = 64
            y_flat = torch.zeros_like(h_flat, dtype=torch.float32)
            n_abl = 0
            n_tot = 0
            # Pre-stack down_proj weights [E, d_model, d_exp] or iterate experts
            w_cache = [adapter.get_expert_weights_fp32(layer, e, fold_pre_ln=False) for e in range(adapter.num_experts)]

            for c0 in range(0, N, chunk_size):
                c1 = min(N, c0 + chunk_size)
                nc = c1 - c0
                h_c = h_flat[c0:c1]
                tk_w_c = tk_w[c0:c1]
                tk_i_c = tk_idx[c0:c1]
                a_full = torch.zeros((nc, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device=h_c.device)

                for e in range(adapter.num_experts):
                    hm = (tk_i_c == e)
                    if not bool(hm.any().item()):
                        continue
                    t_loc, k_loc = torch.where(hm)
                    he = h_c[t_loc]
                    u_e = F.silu(F.linear(he, w_cache[e]["W_g"])) * F.linear(he, w_cache[e]["W_u"])
                    a_full[t_loc, e, :] = u_e * tk_w_c[t_loc, k_loc].unsqueeze(-1)

                a_2d = a_full.reshape(nc, adapter.d_total)
                if basis == "native":
                    if mode == "zero":
                        a_mod_2d, fz = mask_weakest_native_fp32(a_2d, threshold)
                    else:
                        assert mean_layer_wide is not None
                        a_mod_2d, fz = mask_weakest_native_mean_fp32(a_2d, mean_layer_wide, threshold)
                else:
                    assert ortho_layer_wide is not None
                    a_rot = ortho_layer_wide.forward(a_2d)
                    if mode == "zero":
                        keep = a_rot.abs() >= float(threshold)
                        a_rot_m = a_rot * keep.to(torch.float32)
                        fz = float(1.0 - keep.to(torch.float32).mean().item())
                    else:
                        assert mean_layer_wide is not None
                        mu_rot = ortho_layer_wide.forward(mean_layer_wide.to(device=a_2d.device, dtype=torch.float32))
                        keep = a_rot.abs() >= float(threshold)
                        a_rot_m = torch.where(keep, a_rot, mu_rot.unsqueeze(0).expand_as(a_rot))
                        fz = float(1.0 - keep.to(torch.float32).mean().item())
                    a_mod_2d = ortho_layer_wide.inverse(a_rot_m)

                n_el = int(a_2d.numel())
                n_abl += int(round(fz * n_el))
                n_tot += n_el

                a_mod_3d = a_mod_2d.reshape(nc, adapter.num_experts, adapter.d_exp)
                y_c = torch.zeros((nc, D), dtype=torch.float32, device=h_c.device)
                for e in range(adapter.num_experts):
                    # Even inactive experts can have non-zero entries after rotated or mean ablation!
                    ae_m = a_mod_3d[:, e, :]
                    if bool((ae_m != 0).any().item()):
                        y_c += F.linear(ae_m, w_cache[e]["W_down"])
                y_flat[c0:c1] = y_c

            if frac_tracker is not None and n_tot > 0:
                frac_tracker.append(float(n_abl / n_tot))
            y_new = y_flat.reshape(B, T, D).to(dtype=y_orig.dtype)
            return (y_new,) + out[1:] if is_tuple else y_new

        return _hook


# ---------------------------------------------------------------------------
# MoE F1_trained / F1_init (Measurement B: BOTH total_routed & intra_expert)
# ---------------------------------------------------------------------------

def compute_moe_f1_trained_vs_init_fp32(
    adapter: OlmoeAdapter,
    layer: int,
    h_in: torch.Tensor,
    bin_specs: Sequence[Tuple[str, float, float]] = F1_INIT_BINS,
    n_dirs: int = 64,
    n_init_seeds: int = 3,
    n_experts_intra: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute MoE F1_trained / F1_init in BOTH total_routed and intra_expert regimes (fp32)."""
    h = h_in.detach().to(torch.float32)
    if h.ndim != 2:
        raise ValueError(f"h_in must be 2D [N_tok, d_model], got {tuple(h.shape)}")
    N, D = h.shape
    device = h.device
    rng_np = np.random.default_rng(int(seed))

    tk_w, tk_idx = adapter.route_fp32(layer, h)  # [N, top_k]
    routed_zero_frac = 1.0 - float(adapter.top_k) / float(adapter.num_experts)

    # --- 1. Intra-expert F1_trained / F1_init (on active tokens of top-hit experts) ---
    counts = torch.bincount(tk_idx.reshape(-1), minlength=adapter.num_experts).cpu().numpy()
    top_experts = np.argsort(-counts)[: min(int(n_experts_intra), adapter.num_experts)].tolist()
    intra_per_exp: List[Dict[str, Any]] = []
    for e_i, e in enumerate(top_experts):
        hm = (tk_idx == e)
        tok_idx, k_pos = torch.where(hm)
        if tok_idx.numel() < 16:
            continue
        he = h[tok_idx]
        w_e = adapter.get_expert_weights_fp32(layer, int(e), fold_pre_ln=False)
        res_e = compute_f1_trained_vs_init_fp32(
            h_in=he,
            arch="swiglu",
            weights_trained={"W_g": w_e["W_g"], "W_u": w_e["W_u"]},
            bin_specs=bin_specs,
            n_dirs=min(int(n_dirs), adapter.d_exp),
            n_init_seeds=n_init_seeds,
            seed=int(seed) + 100 + e_i * 19,
        )
        intra_per_exp.append(res_e)

    intra_bins: Dict[str, Any] = {}
    for b_name, _, _ in bin_specs:
        if intra_per_exp:
            tr_v = [r["bins"][b_name]["F1_trained"] for r in intra_per_exp]
            in_v = [r["bins"][b_name]["F1_init"] for r in intra_per_exp]
            lr_v = [r["bins"][b_name]["F1_learned_ratio"] for r in intra_per_exp]
            intra_bins[b_name] = {
                "F1_trained": float(np.mean(tr_v)),
                "F1_init": float(np.mean(in_v)),
                "F1_learned_ratio": float(np.mean(lr_v)),
            }
        else:
            intra_bins[b_name] = {"F1_trained": float("nan"), "F1_init": float("nan"), "F1_learned_ratio": float("nan")}

    # --- 2. Total-routed F1_trained / F1_init across all E * d_exp neurons ---
    k_tot = min(int(n_dirs), adapter.d_total)
    nat_global_idx = np.sort(rng_np.choice(adapter.d_total, size=k_tot, replace=False))
    # Sparse thin-QR Haar directions in R^{E * d_exp}
    R_tot_np = make_random_rotation_basis(adapter.d_total, seed=int(seed) + 505, n_rows=k_tot)  # [k_tot, d_total]
    R_tot_3d = torch.as_tensor(
        R_tot_np.reshape(k_tot, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device=device
    )

    # Pre-group selected native indices by expert
    nat_by_exp: Dict[int, List[Tuple[int, int]]] = {}
    for col_j, g_idx in enumerate(nat_global_idx.tolist()):
        e_id = g_idx // adapter.d_exp
        n_id = g_idx % adapter.d_exp
        nat_by_exp.setdefault(e_id, []).append((col_j, n_id))

    frob_g: List[float] = []
    frob_u: List[float] = []

    def _eval_total_routed(init_seed: Optional[int]) -> Dict[str, Dict[str, float]]:
        a_nat = torch.zeros((N, k_tot), dtype=torch.float32, device=device)
        a_rot = torch.zeros((N, k_tot), dtype=torch.float32, device=device)
        gen = None
        if init_seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(init_seed))

        for e in range(adapter.num_experts):
            hm = (tk_idx == e)
            if init_seed is None:
                w_e = adapter.get_expert_weights_fp32(layer, e, fold_pre_ln=False)
                Wg, Wu = w_e["W_g"], w_e["W_u"]
                frob_g.append(float(torch.linalg.norm(Wg, ord="fro").item()))
                frob_u.append(float(torch.linalg.norm(Wu, ord="fro").item()))
            else:
                assert gen is not None
                Wg_raw = torch.randn((adapter.d_exp, D), generator=gen, dtype=torch.float32).to(device)
                Wu_raw = torch.randn((adapter.d_exp, D), generator=gen, dtype=torch.float32).to(device)
                Wg = Wg_raw * (frob_g[e] / max(float(torch.linalg.norm(Wg_raw, ord="fro").item()), 1e-12))
                Wu = Wu_raw * (frob_u[e] / max(float(torch.linalg.norm(Wu_raw, ord="fro").item()), 1e-12))

            if not bool(hm.any().item()):
                continue
            tok_idx, k_pos = torch.where(hm)
            he = h[tok_idx]
            u_e = F.silu(F.linear(he, Wg)) * F.linear(he, Wu)
            a_e = u_e * tk_w[tok_idx, k_pos].unsqueeze(-1)  # [n_hit, d_exp]

            # Accumulate rotated projection: a_rot[tok_idx] += a_e @ R_tot_3d[:, e, :].T
            proj_e = torch.matmul(a_e, R_tot_3d[:, e, :].t())
            a_rot.index_add_(0, tok_idx, proj_e)

            if e in nat_by_exp:
                for col_j, n_id in nat_by_exp[e]:
                    a_nat[tok_idx, col_j] = a_e[:, n_id]

        e_nat = quantile_mean_sq_energy_fp32(a_nat.cpu().numpy(), bin_specs)
        e_rot = quantile_mean_sq_energy_fp32(a_rot.cpu().numpy(), bin_specs)
        return {
            name: {
                "e_nat": e_nat[name],
                "e_rot": e_rot[name],
                "f1": float(e_nat[name] / max(e_rot[name], 1e-12)),
            }
            for name, _, _ in bin_specs
        }

    tr_tot = _eval_total_routed(init_seed=None)
    init_tot_acc: Dict[str, List[float]] = {b: [] for b, _, _ in bin_specs}
    for s_idx in range(max(1, int(n_init_seeds))):
        st_in = _eval_total_routed(init_seed=int(seed) + 2000 + s_idx * 41)
        for b, _, _ in bin_specs:
            init_tot_acc[b].append(st_in[b]["f1"])

    tot_bins: Dict[str, Any] = {}
    for b, _, _ in bin_specs:
        f1_tr = tr_tot[b]["f1"]
        f1_in = float(np.mean(init_tot_acc[b]))
        tot_bins[b] = {
            "F1_trained": f1_tr,
            "F1_init": f1_in,
            "F1_init_std": float(np.std(init_tot_acc[b])),
            "F1_learned_ratio": float(f1_tr / max(f1_in, 1e-12)),
            "e_nat_trained": tr_tot[b]["e_nat"],
            "e_rot_trained": tr_tot[b]["e_rot"],
        }

    return {
        "arch": "swiglu_moe",
        "num_experts": adapter.num_experts,
        "top_k": adapter.top_k,
        "routed_hard_zero_frac": routed_zero_frac,
        "n_tokens": int(N),
        "total_routed": {"bins": tot_bins},
        "intra_expert": {"n_experts_sampled": len(intra_per_exp), "bins": intra_bins},
    }


# ---------------------------------------------------------------------------
# Measurement C: Layer-Wide Weak-Activation Ablation (Zero + Mean + rho_mean)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_dense_ablation_zero_and_mean_fp32(
    adapter: MLPAdapter,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    q_levels: Sequence[float],
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measurement C for dense models: BOTH zero-ablation and mean-ablation + rho_mean (fp32)."""
    n_seq, seq_len = heldout_ids.shape
    d_mlp = adapter.d_mlp
    rng_sub = np.random.default_rng(int(seed) + 777)

    # Pass 1: Baseline NLL, per-neuron mean mu_j, rho_mean, and native/rotated quantile thresholds
    baseline_nll_sum = 0.0
    total_pred_tokens = 0
    sum_a: Dict[int, torch.Tensor] = {l: torch.zeros(d_mlp, dtype=torch.float64, device=device) for l in layers}
    n_tok_layer = 0

    max_q_samples = 2_000_000
    n_batches = int(math.ceil(n_seq / max(1, batch_size)))
    per_batch_cap = max(1, max_q_samples // max(1, n_batches))
    rho_row_cap = max(32, 2048 // max(1, n_batches))

    # Generate orthogonal matrices one layer at a time or keep in memory (use FastOrthogonalTransform if huge)
    ortho_by_layer: Dict[int, FastOrthogonalTransform] = {}
    for l_idx, lyr in enumerate(layers):
        # For dense models (up to Pythia-12B d_mlp=20480), keep dense QR up to 20480 if GPU has RAM,
        # else still exact dense QR on device (20480^2 * 4B = 1.6GB -> move to CPU when not active).
        ortho_by_layer[lyr] = FastOrthogonalTransform(
            dim=d_mlp, seed=int(seed) + 5000 + l_idx * 97, device=torch.device("cpu"), dense_threshold=24576
        )

    nat_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rot_abs_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    rho_rows: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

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
        baseline_nll_sum += float(
            F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), reduction="sum").item()
        )
        total_pred_tokens += int(shift_labels.numel())
        n_tok_layer += int(b_ids.shape[0] * b_ids.shape[1])

        for lyr in layers:
            a_mat = captured_a[lyr]  # [B, T, d_mlp]
            a_2d = a_mat.reshape(-1, d_mlp)
            sum_a[lyr] += a_2d.to(torch.float64).sum(dim=0)

            # Sample rows for rho_mean
            n_r = a_2d.shape[0]
            take_r = min(n_r, rho_row_cap)
            r_idx = rng_sub.choice(n_r, size=take_r, replace=False)
            rho_rows[lyr].append(a_2d[r_idx].cpu().numpy())

            # Native & rotated abs samples for quantile thresholds
            Q_dev = ortho_by_layer[lyr].Q.to(device) if ortho_by_layer[lyr].Q is not None else None
            a_rot_abs = (
                torch.matmul(a_mat, Q_dev.t()).abs().reshape(-1)
                if Q_dev is not None
                else ortho_by_layer[lyr].forward(a_mat.cpu()).abs().reshape(-1).to(device)
            )
            a_nat_abs = a_mat.abs().reshape(-1)
            n_el = int(a_nat_abs.numel())
            if n_el <= per_batch_cap:
                nat_abs_samples[lyr].append(a_nat_abs.cpu().numpy())
                rot_abs_samples[lyr].append(a_rot_abs.cpu().numpy())
            else:
                idx = torch.as_tensor(rng_sub.choice(n_el, size=per_batch_cap, replace=False), dtype=torch.long, device=device)
                nat_abs_samples[lyr].append(a_nat_abs[idx].cpu().numpy())
                rot_abs_samples[lyr].append(a_rot_abs[idx].cpu().numpy())
            del Q_dev, a_rot_abs, a_nat_abs

        del b_ids, out, logits, shift_logits, shift_labels, captured_a

    baseline_nll = baseline_nll_sum / max(1, total_pred_tokens)
    mean_by_layer: Dict[int, torch.Tensor] = {
        l: (sum_a[l] / max(float(n_tok_layer), 1.0)).to(torch.float32) for l in layers
    }

    thresh_nat: Dict[int, Dict[float, float]] = {l: {} for l in layers}
    thresh_rot: Dict[int, Dict[float, float]] = {l: {} for l in layers}
    rho_mean_by_layer: Dict[str, Any] = {}
    for lyr in layers:
        nat_all = np.concatenate(nat_abs_samples[lyr], axis=0)
        rot_all = np.concatenate(rot_abs_samples[lyr], axis=0)
        q_arr = np.asarray(list(q_levels), dtype=np.float64)
        for q_val, nq, rq in zip(q_levels, np.quantile(nat_all, q_arr).tolist(), np.quantile(rot_all, q_arr).tolist()):
            thresh_nat[lyr][float(q_val)] = float(nq)
            thresh_rot[lyr][float(q_val)] = float(rq)
        rho_mat = np.concatenate(rho_rows[lyr], axis=0)
        thr_922 = thresh_nat[lyr].get(0.922, float(np.quantile(nat_all, 0.922)))
        rho_mean_by_layer[f"layer_{lyr}"] = compute_rho_mean_fp64(rho_mat, bulk_threshold=thr_922)
        del nat_all, rot_all, rho_mat
    del nat_abs_samples, rot_abs_samples, rho_rows

    # Pass 2: Evaluate per-layer + all-layers across q_levels for BOTH zero & mean ablation
    targets: List[Tuple[str, List[int]]] = [(f"layer_{l}", [l]) for l in layers]
    if len(layers) > 1:
        targets.append((f"all_{len(layers)}_layers", list(layers)))

    modes: Tuple[Literal["zero", "mean"], ...] = ("zero", "mean")
    acc: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {
        m: {
            t_name: {
                f"q_{q_val:g}": {
                    "nll_nat_sum": 0.0, "nll_rot_sum": 0.0,
                    "kl_nat_sum": 0.0, "kl_rot_sum": 0.0,
                    "frac_nat_sum": 0.0, "frac_rot_sum": 0.0,
                    "n_batches": 0.0,
                }
                for q_val in q_levels
            }
            for t_name, _ in targets
        }
        for m in modes
    }

    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        shift_labels = b_ids[:, 1:].contiguous()
        out_clean = adapter.model(input_ids=b_ids)
        logits_clean = (out_clean.logits if hasattr(out_clean, "logits") else out_clean).to(torch.float32)
        shift_clean = logits_clean[:, :-1, :].contiguous()
        del out_clean, logits_clean

        for t_name, t_layers in targets:
            # Move only needed Q matrices to device
            Q_dev_map = {
                l: ortho_by_layer[l].Q.to(device)
                for l in t_layers
                if ortho_by_layer[l].Q is not None
            }
            for mode in modes:
                for q_val in q_levels:
                    q_key = f"q_{q_val:g}"

                    # (a) Native basis
                    frac_nat: List[float] = []
                    h_nat = []
                    for lyr in t_layers:
                        thr = thresh_nat[lyr][float(q_val)]
                        mu_l = mean_by_layer[lyr]
                        def _mk_nat(t_v: float, m_v: torch.Tensor, md: str):
                            def _hk(_mod, args):
                                a = args[0]
                                if md == "zero":
                                    am, fz = mask_weakest_native_fp32(a, t_v)
                                else:
                                    am, fz = mask_weakest_native_mean_fp32(a, m_v, t_v)
                                frac_nat.append(fz)
                                return (am.to(dtype=a.dtype),) + args[1:]
                            return _hk
                        h_nat.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_mk_nat(thr, mu_l, mode)))
                    try:
                        out_nat = adapter.model(input_ids=b_ids)
                    finally:
                        for h in h_nat:
                            h.remove()
                    shift_nat = (out_nat.logits if hasattr(out_nat, "logits") else out_nat)[:, :-1, :].to(torch.float32).contiguous()
                    nll_nat = float(F.cross_entropy(shift_nat.view(-1, shift_nat.shape[-1]), shift_labels.view(-1), reduction="sum").item())
                    kl_nat = float(kl_div_from_logits_fp32(shift_clean, shift_nat).sum().item())
                    del out_nat, shift_nat

                    # (b) Rotated basis
                    frac_rot: List[float] = []
                    h_rot = []
                    for lyr in t_layers:
                        thr = thresh_rot[lyr][float(q_val)]
                        mu_l = mean_by_layer[lyr]
                        R_l = Q_dev_map[lyr]
                        def _mk_rot(t_v: float, R_m: torch.Tensor, m_v: torch.Tensor, md: str):
                            def _hk(_mod, args):
                                a = args[0]
                                if md == "zero":
                                    am, fz = mask_weakest_rotated_fp32(a, R_m, t_v)
                                else:
                                    am, fz = mask_weakest_rotated_mean_fp32(a, R_m, m_v, t_v)
                                frac_rot.append(fz)
                                return (am.to(dtype=a.dtype),) + args[1:]
                            return _hk
                        h_rot.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_mk_rot(thr, R_l, mu_l, mode)))
                    try:
                        out_rot = adapter.model(input_ids=b_ids)
                    finally:
                        for h in h_rot:
                            h.remove()
                    shift_rot = (out_rot.logits if hasattr(out_rot, "logits") else out_rot)[:, :-1, :].to(torch.float32).contiguous()
                    nll_rot = float(F.cross_entropy(shift_rot.view(-1, shift_rot.shape[-1]), shift_labels.view(-1), reduction="sum").item())
                    kl_rot = float(kl_div_from_logits_fp32(shift_clean, shift_rot).sum().item())
                    del out_rot, shift_rot

                    st = acc[mode][t_name][q_key]
                    st["nll_nat_sum"] += nll_nat
                    st["nll_rot_sum"] += nll_rot
                    st["kl_nat_sum"] += kl_nat
                    st["kl_rot_sum"] += kl_rot
                    st["frac_nat_sum"] += float(np.mean(frac_nat))
                    st["frac_rot_sum"] += float(np.mean(frac_rot))
                    st["n_batches"] += 1.0
            Q_dev_map.clear()
        del b_ids, shift_labels, shift_clean

    ortho_by_layer.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _finalize(mode_acc: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
        out_t: Dict[str, Any] = {}
        for t_name, t_layers in targets:
            out_t[t_name] = {"layers": t_layers, "by_q": {}}
            for q_val in q_levels:
                q_key = f"q_{q_val:g}"
                st = mode_acc[t_name][q_key]
                nll_nat = st["nll_nat_sum"] / max(1, total_pred_tokens)
                nll_rot = st["nll_rot_sum"] / max(1, total_pred_tokens)
                d_nat = nll_nat - baseline_nll
                d_rot = nll_rot - baseline_nll
                kl_nat = st["kl_nat_sum"] / max(1, total_pred_tokens)
                kl_rot = st["kl_rot_sum"] / max(1, total_pred_tokens)
                nb = max(1.0, st["n_batches"])
                out_t[t_name]["by_q"][q_key] = {
                    "q_level": float(q_val),
                    "nll_native": float(nll_nat),
                    "nll_rot": float(nll_rot),
                    "delta_nll_native": float(d_nat),
                    "delta_nll_rot": float(d_rot),
                    "pct_loss_increase_native": float(100.0 * d_nat / max(baseline_nll, 1e-12)),
                    "pct_loss_increase_rot": float(100.0 * d_rot / max(baseline_nll, 1e-12)),
                    "kl_native": float(kl_nat),
                    "kl_rot": float(kl_rot),
                    "loss_ratio_rot_over_native": float(d_rot / max(abs(d_nat), 1e-12)),
                    "kl_ratio_rot_over_native": float(kl_rot / max(kl_nat, 1e-12)),
                    "actual_frac_ablated_native": float(st["frac_nat_sum"] / nb),
                    "actual_frac_ablated_rot": float(st["frac_rot_sum"] / nb),
                }
        return out_t

    return {
        "n_sequences": int(n_seq),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred_tokens),
        "baseline_nll": float(baseline_nll),
        "q_levels": [float(q) for q in q_levels],
        "rho_mean_by_layer": rho_mean_by_layer,
        "rho_mean_bulk_mean": float(np.mean([v["rho_mean_bulk"] for v in rho_mean_by_layer.values()])),
        "rho_mean_all_mean": float(np.mean([v["rho_mean_all"] for v in rho_mean_by_layer.values()])),
        "zero_ablation": {"targets": _finalize(acc["zero"])},
        "mean_ablation": {"targets": _finalize(acc["mean"])},
    }


@torch.inference_mode()
def run_moe_ablation_zero_and_mean_fp32(
    adapter: OlmoeAdapter,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    q_levels: Sequence[float],
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measurement C for MoE: BOTH intra_expert AND layer_wide, BOTH zero & mean ablation + rho_mean."""
    n_seq, seq_len = heldout_ids.shape
    rng_sub = np.random.default_rng(int(seed) + 777)

    # Orthogonal transforms per layer
    R_intra: Dict[int, Dict[int, torch.Tensor]] = {}
    ortho_lw: Dict[int, FastOrthogonalTransform] = {}
    for l_idx, lyr in enumerate(layers):
        R_intra[lyr] = {
            e: make_full_orthogonal_matrix_fp32(adapter.d_exp, seed=int(seed) + 6000 + l_idx * 1000 + e, device=device)
            for e in range(adapter.num_experts)
        }
        ortho_lw[lyr] = FastOrthogonalTransform(
            dim=adapter.d_total, seed=int(seed) + 9000 + l_idx * 97, device=device, dense_threshold=4096
        )

    # Pass 1: Baseline NLL, per-expert active means, layer-wide means, thresholds, and rho_mean
    baseline_nll_sum = 0.0
    total_pred_tokens = 0
    n_tok_total = 0

    sum_intra: Dict[int, Dict[int, torch.Tensor]] = {
        l: {e: torch.zeros(adapter.d_exp, dtype=torch.float64, device=device) for e in range(adapter.num_experts)}
        for l in layers
    }
    cnt_intra: Dict[int, Dict[int, int]] = {l: {e: 0 for e in range(adapter.num_experts)} for l in layers}
    sum_lw: Dict[int, torch.Tensor] = {l: torch.zeros(adapter.d_total, dtype=torch.float64, device=device) for l in layers}

    intra_nat_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    intra_rot_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    lw_nat_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    lw_rot_samples: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    intra_rho_rows: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    cap_per_batch = 500_000 // max(1, int(math.ceil(n_seq / max(1, batch_size))))

    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        io = adapter.capture_moe_io_fp32(b_ids, layers=layers)
        out = adapter.model(input_ids=b_ids)
        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = b_ids[:, 1:].contiguous()
        baseline_nll_sum += float(
            F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), reduction="sum").item()
        )
        total_pred_tokens += int(shift_labels.numel())
        n_tok_total += int(b_ids.shape[0] * b_ids.shape[1])

        for lyr in layers:
            h_flat = io[lyr]["h_in"].reshape(-1, adapter.d_model)
            tk_w = io[lyr]["top_k_weights"].reshape(-1, adapter.top_k)
            tk_i = io[lyr]["top_k_index"].reshape(-1, adapter.top_k)
            N = h_flat.shape[0]

            # Build layer-wide sample in chunks
            a_intra_nat_buf = []
            a_intra_rot_buf = []
            a_lw_nat_buf = []
            a_lw_rot_buf = []

            for c0 in range(0, N, 64):
                c1 = min(N, c0 + 64)
                nc = c1 - c0
                h_c = h_flat[c0:c1]
                tk_w_c = tk_w[c0:c1]
                tk_i_c = tk_i[c0:c1]
                a_full = torch.zeros((nc, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device=device)

                for e in range(adapter.num_experts):
                    hm = (tk_i_c == e)
                    if not bool(hm.any().item()):
                        continue
                    t_loc, k_loc = torch.where(hm)
                    w_e = adapter.get_expert_weights_fp32(lyr, e, fold_pre_ln=False)
                    he = h_c[t_loc]
                    u_e = F.silu(F.linear(he, w_e["W_g"])) * F.linear(he, w_e["W_u"])
                    a_e = u_e * tk_w_c[t_loc, k_loc].unsqueeze(-1)
                    a_full[t_loc, e, :] = a_e

                    sum_intra[lyr][e] += a_e.to(torch.float64).sum(dim=0)
                    cnt_intra[lyr][e] += int(a_e.shape[0])
                    a_intra_nat_buf.append(a_e.abs().reshape(-1))
                    a_intra_rot_buf.append(torch.matmul(a_e, R_intra[lyr][e].t()).abs().reshape(-1))
                    if len(intra_rho_rows[lyr]) < 16 and e == 0:
                        intra_rho_rows[lyr].append(a_e[: min(64, a_e.shape[0])].cpu().numpy())

                a_2d = a_full.reshape(nc, adapter.d_total)
                sum_lw[lyr] += a_2d.to(torch.float64).sum(dim=0)
                a_lw_nat_buf.append(a_2d.abs().reshape(-1))
                a_lw_rot_buf.append(ortho_lw[lyr].forward(a_2d).abs().reshape(-1))

            for buf, dst in (
                (a_intra_nat_buf, intra_nat_samples[lyr]),
                (a_intra_rot_buf, intra_rot_samples[lyr]),
                (a_lw_nat_buf, lw_nat_samples[lyr]),
                (a_lw_rot_buf, lw_rot_samples[lyr]),
            ):
                if not buf:
                    continue
                cat = torch.cat(buf, dim=0)
                if cat.numel() <= cap_per_batch:
                    dst.append(cat.cpu().numpy())
                else:
                    idx = torch.as_tensor(rng_sub.choice(cat.numel(), size=cap_per_batch, replace=False), dtype=torch.long, device=device)
                    dst.append(cat[idx].cpu().numpy())

        del b_ids, io, out, logits, shift_logits, shift_labels

    baseline_nll = baseline_nll_sum / max(1, total_pred_tokens)
    mean_intra: Dict[int, Dict[int, torch.Tensor]] = {
        l: {
            e: (sum_intra[l][e] / max(float(cnt_intra[l][e]), 1.0)).to(torch.float32)
            for e in range(adapter.num_experts)
        }
        for l in layers
    }
    mean_lw: Dict[int, torch.Tensor] = {
        l: (sum_lw[l] / max(float(n_tok_total), 1.0)).to(torch.float32) for l in layers
    }

    thresh: Dict[str, Dict[int, Dict[str, Dict[float, float]]]] = {
        "intra_expert": {l: {"native": {}, "rotated": {}} for l in layers},
        "layer_wide": {l: {"native": {}, "rotated": {}} for l in layers},
    }
    rho_mean_by_layer: Dict[str, Any] = {}
    q_arr = np.asarray(list(q_levels), dtype=np.float64)
    for lyr in layers:
        for sc, n_s, r_s in (
            ("intra_expert", intra_nat_samples[lyr], intra_rot_samples[lyr]),
            ("layer_wide", lw_nat_samples[lyr], lw_rot_samples[lyr]),
        ):
            na = np.concatenate(n_s, axis=0)
            ra = np.concatenate(r_s, axis=0)
            for q_val, nq, rq in zip(q_levels, np.quantile(na, q_arr).tolist(), np.quantile(ra, q_arr).tolist()):
                thresh[sc][lyr]["native"][float(q_val)] = float(nq)
                thresh[sc][lyr]["rotated"][float(q_val)] = float(rq)
        if intra_rho_rows[lyr]:
            rm = np.concatenate(intra_rho_rows[lyr], axis=0)
            if rm.shape[0] >= 2:
                rho_mean_by_layer[f"layer_{lyr}"] = compute_rho_mean_fp64(
                    rm, bulk_threshold=thresh["intra_expert"][lyr]["native"].get(0.922, None)
                )
        if f"layer_{lyr}" not in rho_mean_by_layer:
            rho_mean_by_layer[f"layer_{lyr}"] = {"rho_mean_all": 0.0, "rho_mean_bulk": 0.0}

    targets: List[Tuple[str, List[int]]] = [(f"layer_{l}", [l]) for l in layers]
    if len(layers) > 1:
        targets.append((f"all_{len(layers)}_layers", list(layers)))

    scopes: Tuple[Literal["intra_expert", "layer_wide"], ...] = ("intra_expert", "layer_wide")
    modes: Tuple[Literal["zero", "mean"], ...] = ("zero", "mean")
    acc: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, float]]]]] = {
        sc: {
            md: {
                t_name: {
                    f"q_{q_val:g}": {
                        "nll_nat_sum": 0.0, "nll_rot_sum": 0.0,
                        "kl_nat_sum": 0.0, "kl_rot_sum": 0.0,
                        "frac_nat_sum": 0.0, "frac_rot_sum": 0.0,
                        "n_batches": 0.0,
                    }
                    for q_val in q_levels
                }
                for t_name, _ in targets
            }
            for md in modes
        }
        for sc in scopes
    }

    for start in range(0, n_seq, batch_size):
        b_ids = torch.as_tensor(heldout_ids[start : start + batch_size], dtype=torch.long, device=device)
        shift_labels = b_ids[:, 1:].contiguous()
        out_clean = adapter.model(input_ids=b_ids)
        shift_clean = (out_clean.logits if hasattr(out_clean, "logits") else out_clean)[:, :-1, :].to(torch.float32).contiguous()
        del out_clean

        for sc in scopes:
            for t_name, t_layers in targets:
                for md in modes:
                    for q_val in q_levels:
                        q_key = f"q_{q_val:g}"

                        # Native
                        f_nat: List[float] = []
                        hs = []
                        for lyr in t_layers:
                            hk = adapter.make_ablation_forward_hook(
                                layer=lyr, scope=sc, basis="native", mode=md,
                                threshold=thresh[sc][lyr]["native"][float(q_val)],
                                mean_by_expert=mean_intra[lyr],
                                mean_layer_wide=mean_lw[lyr],
                                frac_tracker=f_nat,
                            )
                            hs.append(adapter.layers[lyr].mlp.register_forward_hook(hk))
                        try:
                            out_n = adapter.model(input_ids=b_ids)
                        finally:
                            for h in hs:
                                h.remove()
                        sh_n = (out_n.logits if hasattr(out_n, "logits") else out_n)[:, :-1, :].to(torch.float32).contiguous()
                        nll_n = float(F.cross_entropy(sh_n.view(-1, sh_n.shape[-1]), shift_labels.view(-1), reduction="sum").item())
                        kl_n = float(kl_div_from_logits_fp32(shift_clean, sh_n).sum().item())
                        del out_n, sh_n

                        # Rotated
                        f_rot: List[float] = []
                        hs = []
                        for lyr in t_layers:
                            hk = adapter.make_ablation_forward_hook(
                                layer=lyr, scope=sc, basis="rotated", mode=md,
                                threshold=thresh[sc][lyr]["rotated"][float(q_val)],
                                mean_by_expert=mean_intra[lyr],
                                R_by_expert=R_intra[lyr],
                                mean_layer_wide=mean_lw[lyr],
                                ortho_layer_wide=ortho_lw[lyr],
                                frac_tracker=f_rot,
                            )
                            hs.append(adapter.layers[lyr].mlp.register_forward_hook(hk))
                        try:
                            out_r = adapter.model(input_ids=b_ids)
                        finally:
                            for h in hs:
                                h.remove()
                        sh_r = (out_r.logits if hasattr(out_r, "logits") else out_r)[:, :-1, :].to(torch.float32).contiguous()
                        nll_r = float(F.cross_entropy(sh_r.view(-1, sh_r.shape[-1]), shift_labels.view(-1), reduction="sum").item())
                        kl_r = float(kl_div_from_logits_fp32(shift_clean, sh_r).sum().item())
                        del out_r, sh_r

                        st = acc[sc][md][t_name][q_key]
                        st["nll_nat_sum"] += nll_n
                        st["nll_rot_sum"] += nll_r
                        st["kl_nat_sum"] += kl_n
                        st["kl_rot_sum"] += kl_r
                        st["frac_nat_sum"] += float(np.mean(f_nat)) if f_nat else 0.0
                        st["frac_rot_sum"] += float(np.mean(f_rot)) if f_rot else 0.0
                        st["n_batches"] += 1.0

        del b_ids, shift_labels, shift_clean

    def _finalize(mode_acc: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
        out_t: Dict[str, Any] = {}
        for t_name, t_layers in targets:
            out_t[t_name] = {"layers": t_layers, "by_q": {}}
            for q_val in q_levels:
                q_key = f"q_{q_val:g}"
                st = mode_acc[t_name][q_key]
                nll_n = st["nll_nat_sum"] / max(1, total_pred_tokens)
                nll_r = st["nll_rot_sum"] / max(1, total_pred_tokens)
                dn = nll_n - baseline_nll
                dr = nll_r - baseline_nll
                kn = st["kl_nat_sum"] / max(1, total_pred_tokens)
                kr = st["kl_rot_sum"] / max(1, total_pred_tokens)
                nb = max(1.0, st["n_batches"])
                out_t[t_name]["by_q"][q_key] = {
                    "q_level": float(q_val),
                    "nll_native": float(nll_n),
                    "nll_rot": float(nll_r),
                    "delta_nll_native": float(dn),
                    "delta_nll_rot": float(dr),
                    "pct_loss_increase_native": float(100.0 * dn / max(baseline_nll, 1e-12)),
                    "pct_loss_increase_rot": float(100.0 * dr / max(baseline_nll, 1e-12)),
                    "kl_native": float(kn),
                    "kl_rot": float(kr),
                    "loss_ratio_rot_over_native": float(dr / max(abs(dn), 1e-12)),
                    "kl_ratio_rot_over_native": float(kr / max(kn, 1e-12)),
                    "actual_frac_ablated_native": float(st["frac_nat_sum"] / nb),
                    "actual_frac_ablated_rot": float(st["frac_rot_sum"] / nb),
                }
        return out_t

    return {
        "n_sequences": int(n_seq),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred_tokens),
        "baseline_nll": float(baseline_nll),
        "q_levels": [float(q) for q in q_levels],
        "rho_mean_by_layer": rho_mean_by_layer,
        "rho_mean_bulk_mean": float(np.mean([v["rho_mean_bulk"] for v in rho_mean_by_layer.values()])),
        "intra_expert": {
            "zero_ablation": {"targets": _finalize(acc["intra_expert"]["zero"])},
            "mean_ablation": {"targets": _finalize(acc["intra_expert"]["mean"])},
        },
        "layer_wide": {
            "zero_ablation": {"targets": _finalize(acc["layer_wide"]["zero"])},
            "mean_ablation": {"targets": _finalize(acc["layer_wide"]["mean"])},
        },
    }


# ---------------------------------------------------------------------------
# Measurement A Helper: Summarize 3-Factor BPR_kl with 95% Bootstrap CIs
# ---------------------------------------------------------------------------

def summarize_bpr_observations(
    nat_obs: Dict[str, Dict[str, List[Any]]],
    rot_obs: Dict[str, Dict[str, List[Any]]],
    bin_specs: Sequence[Tuple[str, float, float]] = P2_QUANTILE_BINS,
    n_boot: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute BPR_kl_raw_imm, BPR_kl_raw_h9, F1, F2, F3_imm, F3_h9 with 95% CIs."""
    out: Dict[str, Any] = {}
    for b_idx, (b_name, _, _) in enumerate(bin_specs):
        n = nat_obs[b_name]
        r = rot_obs[b_name]
        if not n["kl_raw_imm"] or not r["kl_raw_imm"]:
            out[b_name] = {"n_nat": len(n["kl_raw_imm"]), "n_rot": len(r["kl_raw_imm"])}
            continue

        def _ratio_ci(key: str, offset: int) -> Tuple[float, Tuple[float, float]]:
            nv = np.asarray(n[key], dtype=np.float64)
            dv = np.asarray(r[key], dtype=np.float64)
            est = float(np.mean(nv) / max(float(np.mean(dv)), 1e-12))
            ci = ratio_hierarchical_bootstrap_ci(
                nv, n["uid"], n["doc"], dv, r["uid"], r["doc"],
                n_boot=n_boot, seed=int(seed) + b_idx * 100 + offset,
            )
            return est, ci

        bpr_imm, bpr_imm_ci = _ratio_ci("kl_raw_imm", 1)
        bpr_h9, bpr_h9_ci = _ratio_ci("kl_raw_h9", 2)
        f1, f1_ci = _ratio_ci("a_sq", 3)
        f2, f2_ci = _ratio_ci("w_norm_sq", 4)
        f3_imm, f3_imm_ci = _ratio_ci("kl_f3_imm", 5)
        f3_h9, f3_h9_ci = _ratio_ci("kl_f3_h9", 6)

        out[b_name] = {
            "n_nat": len(n["kl_raw_imm"]),
            "n_rot": len(r["kl_raw_imm"]),
            "BPR_kl_raw_imm": bpr_imm,
            "BPR_kl_raw_imm_ci95": [bpr_imm_ci[0], bpr_imm_ci[1]],
            "BPR_kl_raw_h9": bpr_h9,
            "BPR_kl_raw_h9_ci95": [bpr_h9_ci[0], bpr_h9_ci[1]],
            "F1": f1,
            "F1_ci95": [f1_ci[0], f1_ci[1]],
            "F2": f2,
            "F2_ci95": [f2_ci[0], f2_ci[1]],
            "F3_imm": f3_imm,
            "F3_imm_ci95": [f3_imm_ci[0], f3_imm_ci[1]],
            "F3_h9": f3_h9,
            "F3_h9_ci95": [f3_h9_ci[0], f3_h9_ci[1]],
            "F1_F2_F3_imm_product": float(f1 * f2 * f3_imm),
        }
    return out


# ---------------------------------------------------------------------------
# Measurement D Helper: Alignment-Free H_ALIGN (5% -> 100%) + h_perp Geometry
# ---------------------------------------------------------------------------

def _get_input_embeddings_fp32(model: nn.Module) -> torch.Tensor:
    emb_mod = model.get_input_embeddings()
    return emb_mod.weight.detach().to(torch.float32)


def compute_h_perp_geometry_for_targets(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    dir_vec: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute h_perp within-cluster cosine tightness and adaptive Ward K* (fp64)."""
    # Orthogonalize positive residuals against firing direction dir_vec
    h_perp = orthogonalize_residuals(
        np.asarray(h_pos, dtype=np.float64),
        np.asarray(dir_vec, dtype=np.float64).reshape(1, -1),
    )
    mid = max(4, h_perp.shape[0] // 2)
    x_clu = h_perp[:mid]
    x_ev = h_perp[mid:] if h_perp.shape[0] - mid >= 4 else h_perp
    k_max = min(6, max(2, min(x_clu.shape[0], x_ev.shape[0]) // 4))
    ward_sel = adaptive_ward_select_k(x_clu, x_ev, k_max=k_max)
    k_star = int(ward_sel["k_star"])
    if k_star >= 2:
        labels, _ = ward_cluster_fit(h_perp, n_clusters=k_star)
    else:
        labels = np.zeros(h_perp.shape[0], dtype=np.int64)
    tight = compute_within_cluster_cosine_tightness(h_perp, labels=labels)
    return {
        "k_star": k_star,
        "overall_mean_cos": float(tight["overall_mean_cos"]),
        "within_cluster_mean_cos": float(tight["within_cluster_mean_cos"]),
    }


@torch.inference_mode()
def _extract_h_and_act_at_pairs_dense(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    pairs: np.ndarray,
    layer: int,
    neuron_idx: int,
    sign: int,
    is_rotated: bool,
    rot_row: Optional[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract upstream h_in [N, d_model] and scalar activation [N] at (doc, pos) pairs."""
    n = pairs.shape[0]
    h_out = np.empty((n, adapter.d_model), dtype=np.float32)
    a_out = np.empty(n, dtype=np.float32)
    r_t = torch.as_tensor(rot_row, dtype=torch.float32, device=device) if (is_rotated and rot_row is not None) else None

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        p_b = pairs[start:end]
        b_ids = torch.as_tensor(input_ids[p_b[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(p_b[:, 1], dtype=torch.long, device=device)
        b_ar = torch.arange(end - start, dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=[layer], fold_pre_ln=True)
        h_sel = io[layer]["h_in"][b_ar, pos_t, :]
        a_sel = io[layer]["a"][b_ar, pos_t, :]
        h_out[start:end] = h_sel.cpu().numpy()
        if is_rotated and r_t is not None:
            a_out[start:end] = torch.matmul(a_sel, r_t).cpu().numpy() * float(sign)
        else:
            a_out[start:end] = a_sel[:, neuron_idx].cpu().numpy() * float(sign)
        del b_ids, io
    return h_out, a_out


@torch.inference_mode()
def _extract_h_and_act_at_pairs_moe(
    adapter: OlmoeAdapter,
    input_ids: np.ndarray,
    pairs: np.ndarray,
    layer: int,
    expert_idx: int,
    neuron_idx: int,
    sign: int,
    is_rotated: bool,
    rot_row: Optional[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract upstream h_in [N, d_model] and routed scalar activation [N] at (doc, pos) pairs for MoE."""
    n = pairs.shape[0]
    h_out = np.empty((n, adapter.d_model), dtype=np.float32)
    a_out = np.empty(n, dtype=np.float32)
    r_t = torch.as_tensor(rot_row, dtype=torch.float32, device=device) if (is_rotated and rot_row is not None) else None
    w_e = adapter.get_expert_weights_fp32(layer, expert_idx, fold_pre_ln=False)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        p_b = pairs[start:end]
        b_ids = torch.as_tensor(input_ids[p_b[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(p_b[:, 1], dtype=torch.long, device=device)
        b_ar = torch.arange(end - start, dtype=torch.long, device=device)
        io = adapter.capture_moe_io_fp32(b_ids, layers=[layer])
        h_sel = io[layer]["h_in"][b_ar, pos_t, :]  # [B, d_model]
        tk_w = io[layer]["top_k_weights"][b_ar, pos_t, :]  # [B, top_k]
        tk_i = io[layer]["top_k_index"][b_ar, pos_t, :]    # [B, top_k]
        h_out[start:end] = h_sel.cpu().numpy()

        # Routed weight for expert_idx (0 if inactive)
        mask_e = (tk_i == expert_idx)
        g_e = (tk_w * mask_e.to(torch.float32)).sum(dim=-1)  # [B]
        u_e = F.silu(F.linear(h_sel, w_e["W_g"])) * F.linear(h_sel, w_e["W_u"])  # [B, d_exp]
        a_e = u_e * g_e.unsqueeze(-1)
        if is_rotated and r_t is not None:
            a_out[start:end] = torch.matmul(a_e, r_t).cpu().numpy() * float(sign)
        else:
            a_out[start:end] = a_e[:, neuron_idx].cpu().numpy() * float(sign)
        del b_ids, io
    return h_out, a_out


# ---------------------------------------------------------------------------
# Dense & MoE Pipeline Drivers
# ---------------------------------------------------------------------------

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


def _empty_bpr_obs() -> Dict[str, List[Any]]:
    return {
        "kl_raw_imm": [], "kl_raw_h9": [],
        "kl_f3_imm": [], "kl_f3_h9": [],
        "a_sq": [], "w_norm_sq": [],
        "uid": [], "doc": [], "panel": [],
    }


def _run_dense_family(
    family: str,
    spec: Dict[str, Any],
    main_ids: np.ndarray,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    smoke: bool,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    model_id = str(spec["model_id"])
    rev_final = str(spec["rev_final"])
    rev_5pct = str(spec["rev_5pct"])
    both_poles = bool(spec["both_poles"])
    n_docs, seq_len = main_ids.shape
    n_pos = seq_len - 1

    n_rare_l = 2 if smoke else 8
    n_bulk_l = 2 if smoke else 8
    n_tok_bin = 4 if smoke else 12
    n_boot = 150 if smoke else 400
    n_init_toks = 1024 if smoke else 4096
    n_init_seeds = 1 if smoke else 3
    n_init_dirs = 24 if smoke else 64
    k_halign = 16 if smoke else 48
    n_halign_rare_l = 2 if smoke else 6
    n_halign_rot_l = 2 if smoke else 4

    # ---------------- FINAL CHECKPOINT (100%) ----------------
    _log(f"[{family}] Loading final checkpoint: {model_id} @ {rev_final}")
    model = _load_model(model_id, rev_final, device)
    adapter = MLPAdapter.from_model(model)
    _log(f"Adapter ready: family={adapter.model_family}, arch={adapter.arch}, d_model={adapter.d_model}, d_mlp={adapter.d_mlp}")

    g0_ids = torch.as_tensor(main_ids[: min(2, n_docs), : min(32, seq_len)], dtype=torch.long, device=device)
    g0 = adapter.gate0_parity_check(g0_ids, layers=layers, fold_pre_ln=True, tol=2e-2)
    _log(f"Gate-0 fp32 parity PASS: max_rel_err={g0['max_rel_err']:.3e}")

    # Pass 1: Moments for neuron selection
    d_mlp = adapter.d_mlp
    acc_m = {l: {k: torch.zeros(d_mlp, dtype=torch.float64, device=device) for k in ("s1", "s2", "s3", "s4")} for l in layers}
    tot_t = 0
    with torch.inference_mode():
        for s in range(0, n_docs, batch_size):
            b_ids = torch.as_tensor(main_ids[s : s + batch_size], dtype=torch.long, device=device)
            io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
            tot_t += int(b_ids.shape[0] * (b_ids.shape[1] - 1))
            for l in layers:
                a = io[l]["a"][:, 1:, :].reshape(-1, d_mlp).to(torch.float64)
                a2 = a * a
                acc_m[l]["s1"] += a.sum(dim=0)
                acc_m[l]["s2"] += a2.sum(dim=0)
                acc_m[l]["s3"] += (a2 * a).sum(dim=0)
                acc_m[l]["s4"] += (a2 * a2).sum(dim=0)
            del io, b_ids

    moments: Dict[int, Dict[str, np.ndarray]] = {}
    for l in layers:
        m1 = (acc_m[l]["s1"] / max(float(tot_t), 1.0)).cpu().numpy()
        m2 = (acc_m[l]["s2"] / max(float(tot_t), 1.0)).cpu().numpy()
        m3 = (acc_m[l]["s3"] / max(float(tot_t), 1.0)).cpu().numpy()
        m4 = (acc_m[l]["s4"] / max(float(tot_t), 1.0)).cpu().numpy()
        var = np.maximum(m2 - m1 * m1, 1e-12)
        mu4 = m4 - 4 * m1 * m3 + 6 * (m1 * m1) * m2 - 3 * (m1 ** 4)
        kurt = np.where(np.isfinite((mu4 / (var * var)) - 3.0), (mu4 / (var * var)) - 3.0, 0.0)
        moments[l] = {"mean": m1.astype(np.float32), "std": np.sqrt(var).astype(np.float32), "kurtosis": kurt.astype(np.float32)}

    rng = np.random.default_rng(int(seed))
    n_dirs = n_rare_l + n_bulk_l
    nat_by_layer: Dict[int, List[Tuple[int, str, float]]] = {}
    rot_by_layer: Dict[int, np.ndarray] = {}
    for l_idx, lyr in enumerate(layers):
        kurt = moments[lyr]["kurtosis"]
        order = np.argsort(-kurt)
        top1_pool = order[: max(n_rare_l, int(math.ceil(0.01 * d_mlp)))]
        rare_idx = np.sort(rng.choice(top1_pool, size=min(n_rare_l, top1_pool.size), replace=False))
        rare_set = set(int(x) for x in rare_idx.tolist())
        bulk_pool = np.asarray([i for i in range(d_mlp) if i not in rare_set], dtype=np.int64)
        bulk_idx = np.sort(rng.choice(bulk_pool, size=min(n_bulk_l, bulk_pool.size), replace=False))
        nat_by_layer[lyr] = [(int(i), "rare_tail", float(kurt[i])) for i in rare_idx.tolist()] + [
            (int(i), "bulk", float(kurt[i])) for i in bulk_idx.tolist()
        ]
        rot_by_layer[lyr] = make_random_rotation_basis(d_mlp, seed=int(seed) + 2000 + l_idx * 31, n_rows=n_dirs)

    # Pass 2: Capture activations for selected dirs + h_in batch for F1_init
    act_nat = {l: np.empty((n_docs, n_pos, n_dirs), dtype=np.float32) for l in layers}
    act_rot = {l: np.empty((n_docs, n_pos, n_dirs), dtype=np.float32) for l in layers}
    h_in_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    h_collected = 0
    rot_t = {l: torch.as_tensor(rot_by_layer[l], dtype=torch.float32, device=device) for l in layers}
    nat_t = {l: torch.as_tensor([x[0] for x in nat_by_layer[l]], dtype=torch.long, device=device) for l in layers}

    with torch.inference_mode():
        for s in range(0, n_docs, batch_size):
            e = min(n_docs, s + batch_size)
            b_ids = torch.as_tensor(main_ids[s:e], dtype=torch.long, device=device)
            io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
            for l in layers:
                a_sl = io[l]["a"][:, 1:, :]
                act_nat[l][s:e] = a_sl[:, :, nat_t[l]].cpu().numpy()
                act_rot[l][s:e] = torch.matmul(a_sl, rot_t[l].t()).cpu().numpy()
                if h_collected < n_init_toks:
                    h_in_chunks[l].append(io[l]["h_in"][:, 1:, :].reshape(-1, adapter.d_model).cpu())
            if h_collected < n_init_toks:
                h_collected += int((e - s) * n_pos)
            del io, b_ids
    del rot_t, nat_t

    # --- Measurement B: F1_trained / F1_init ---
    _log(f"[{family}] Measurement B: F1_trained / F1_init...")
    meas_b_layers: Dict[str, Any] = {}
    for l_idx, lyr in enumerate(layers):
        h_all = torch.cat(h_in_chunks[lyr], dim=0)[:n_init_toks].to(device)
        w_tr = adapter._extract_layer_weights_fp32_torch(lyr, fold_pre_ln=True)
        meas_b_layers[f"layer_{lyr}"] = compute_f1_trained_vs_init_fp32(
            h_in=h_all, arch=adapter.arch, weights_trained=w_tr, gelu_approx=adapter.gelu_approx,
            bin_specs=F1_INIT_BINS, n_dirs=n_init_dirs, n_init_seeds=n_init_seeds,
            seed=int(seed) + 3000 + l_idx * 17,
        )
        del h_all, w_tr
    h_in_chunks.clear()
    meas_b_overall = {
        b: {
            "F1_trained_mean": float(np.mean([meas_b_layers[f"layer_{l}"]["bins"][b]["F1_trained"] for l in layers])),
            "F1_init_mean": float(np.mean([meas_b_layers[f"layer_{l}"]["bins"][b]["F1_init"] for l in layers])),
            "F1_learned_ratio_mean": float(np.mean([meas_b_layers[f"layer_{l}"]["bins"][b]["F1_learned_ratio"] for l in layers])),
        }
        for b, _, _ in F1_INIT_BINS
    }

    # --- Measurement A: Quantile 3-Factor BPR_kl ---
    _log(f"[{family}] Measurement A: Quantile 3-Factor BPR_kl...")
    rng_a = np.random.default_rng(int(seed) + 4000)
    nat_wout = {(l, j): adapter.extract_write_vector_fp32(l, nat_by_layer[l][j][0]) for l in layers for j in range(n_dirs)}
    rot_wout = {(l, j): adapter.extract_rotated_write_vector_fp32(l, rot_by_layer[l][j]) for l in layers for j in range(n_dirs)}
    nat_samp = {(l, j): sample_quantile_bin_positions(np.abs(act_nat[l][:, :, j]), P2_QUANTILE_BINS, n_tok_bin, rng_a, pos_offset=1) for l in layers for j in range(n_dirs)}
    rot_samp = {(l, j): sample_quantile_bin_positions(np.abs(act_rot[l][:, :, j]), P2_QUANTILE_BINS, n_tok_bin, rng_a, pos_offset=1) for l in layers for j in range(n_dirs)}

    eps_lb: Dict[Tuple[int, str], float] = {}
    for l in layers:
        for b_name, _, _ in P2_QUANTILE_BINS:
            wns = []
            for j in range(n_dirs):
                wn = float(np.linalg.norm(nat_wout[(l, j)]))
                ps = nat_samp[(l, j)][b_name]
                wns.extend((np.abs(act_nat[l][ps[:, 0], ps[:, 1] - 1, j]) * wn).tolist())
            eps_lb[(l, b_name)] = max(float(np.median(wns)) if wns else 1e-4, 1e-4)

    overall_nat = {b: _empty_bpr_obs() for b, _, _ in P2_QUANTILE_BINS}
    overall_rot = {b: _empty_bpr_obs() for b, _, _ in P2_QUANTILE_BINS}
    for lyr in layers:
        for b_name, _, _ in P2_QUANTILE_BINS:
            eps_b = eps_lb[(lyr, b_name)]
            for j, (nrn_idx, panel, _) in enumerate(nat_by_layer[lyr]):
                ps = nat_samp[(lyr, j)][b_name]
                b_ids = torch.as_tensor(main_ids[ps[:, 0]], dtype=torch.long, device=device)
                pos_t = torch.as_tensor(ps[:, 1], dtype=torch.long, device=device)
                B, T_s = b_ids.shape
                b_ar = torch.arange(B, dtype=torch.long, device=device)
                a_v = act_nat[lyr][ps[:, 0], ps[:, 1] - 1, j]
                sgns = np.where(a_v >= 0.0, 1.0, -1.0)
                w_out = nat_wout[(lyr, j)]
                w_sq = float(np.dot(w_out, w_out))
                uid = f"L{lyr:02d}N{nrn_idx}"
                with torch.inference_mode():
                    lc = adapter.model(input_ids=b_ids).logits.to(torch.float32)
                    lr_raw = adapter.ablate_marked_tokens_fp32(b_ids, layer=lyr, neuron_indices=[nrn_idx], token_positions=(b_ar, pos_t), mode="zero")
                    lr_f3 = _ablate_signed_matched_norm_fp32(adapter, b_ids, layer=lyr, out_dir=w_out, token_positions=(b_ar, pos_t), signs=sgns, eps=eps_b)
                    kr = kl_div_from_logits_fp32(lc, lr_raw).cpu().numpy()
                    kf = kl_div_from_logits_fp32(lc, lr_f3).cpu().numpy()
                for bi in range(B):
                    ts = int(ps[bi, 1])
                    te = min(T_s, ts + 9)
                    ob = overall_nat[b_name]
                    ob["kl_raw_imm"].append(float(kr[bi, ts]))
                    ob["kl_raw_h9"].append(float(np.mean(kr[bi, ts:te])))
                    ob["kl_f3_imm"].append(float(kf[bi, ts]))
                    ob["kl_f3_h9"].append(float(np.mean(kf[bi, ts:te])))
                    ob["a_sq"].append(float(float(a_v[bi]) ** 2))
                    ob["w_norm_sq"].append(w_sq)
                    ob["uid"].append(uid)
                    ob["doc"].append(int(ps[bi, 0]))
                    ob["panel"].append(panel)
                del b_ids, lc, lr_raw, lr_f3

            for j in range(n_dirs):
                ps = rot_samp[(lyr, j)][b_name]
                b_ids = torch.as_tensor(main_ids[ps[:, 0]], dtype=torch.long, device=device)
                pos_t = torch.as_tensor(ps[:, 1], dtype=torch.long, device=device)
                B, T_s = b_ids.shape
                b_ar = torch.arange(B, dtype=torch.long, device=device)
                a_v = act_rot[lyr][ps[:, 0], ps[:, 1] - 1, j]
                sgns = np.where(a_v >= 0.0, 1.0, -1.0)
                w_out = rot_wout[(lyr, j)]
                w_sq = float(np.dot(w_out, w_out))
                uid = f"L{lyr:02d}R{j}"
                with torch.inference_mode():
                    lc = adapter.model(input_ids=b_ids).logits.to(torch.float32)
                    lr_raw = _ablate_rotated_direction_fp32(adapter, b_ids, layer=lyr, rot_row=rot_by_layer[lyr][j], token_positions=(b_ar, pos_t))
                    lr_f3 = _ablate_signed_matched_norm_fp32(adapter, b_ids, layer=lyr, out_dir=w_out, token_positions=(b_ar, pos_t), signs=sgns, eps=eps_b)
                    kr = kl_div_from_logits_fp32(lc, lr_raw).cpu().numpy()
                    kf = kl_div_from_logits_fp32(lc, lr_f3).cpu().numpy()
                for bi in range(B):
                    ts = int(ps[bi, 1])
                    te = min(T_s, ts + 9)
                    ob = overall_rot[b_name]
                    ob["kl_raw_imm"].append(float(kr[bi, ts]))
                    ob["kl_raw_h9"].append(float(np.mean(kr[bi, ts:te])))
                    ob["kl_f3_imm"].append(float(kf[bi, ts]))
                    ob["kl_f3_h9"].append(float(np.mean(kf[bi, ts:te])))
                    ob["a_sq"].append(float(float(a_v[bi]) ** 2))
                    ob["w_norm_sq"].append(w_sq)
                    ob["uid"].append(uid)
                    ob["doc"].append(int(ps[bi, 0]))
                    ob["panel"].append("rotated")
                del b_ids, lc, lr_raw, lr_f3

    meas_a = summarize_bpr_observations(overall_nat, overall_rot, P2_QUANTILE_BINS, n_boot=n_boot, seed=seed)

    # --- Measurement C: Layer-Wide Zero + Mean Ablation + rho_mean ---
    _log(f"[{family}] Measurement C: Zero + Mean Ablation + rho_mean...")
    meas_c = run_dense_ablation_zero_and_mean_fp32(
        adapter, heldout_ids, layers=layers, q_levels=ABLATION_Q_LEVELS,
        batch_size=batch_size, seed=seed, device=device,
    )

    # --- Measurement D (Part 1 at 100%): Harvest final targets, E_tok, h_perp geometry ---
    _log(f"[{family}] Measurement D (100%): Harvesting targets, E_tok, h_perp Ward geometry...")
    half = n_docs // 2
    tr_docs = np.arange(0, half, dtype=np.int64)
    ev_docs = np.arange(half, n_docs, dtype=np.int64)
    emb_w = _get_input_embeddings_fp32(model).cpu().numpy()

    halign_targets: List[Dict[str, Any]] = []
    rng_d = np.random.default_rng(int(seed) + 8000)

    def _harvest_split(act_3d: np.ndarray, doc_pool: np.ndarray, col_j: int, sgn: int, k: int) -> np.ndarray:
        vals = act_3d[doc_pool, :, col_j] * float(sgn)  # [len(doc_pool), n_pos]
        best_p = np.argmax(vals, axis=1)
        best_v = vals[np.arange(len(doc_pool)), best_p]
        top_i = np.argsort(-best_v)[: min(k, len(doc_pool))]
        return np.stack([doc_pool[top_i], best_p[top_i] + 1], axis=1).astype(np.int64)

    def _sample_bg_pairs(
        token_ids: np.ndarray,
        pos_pairs: np.ndarray,
        doc_pool: np.ndarray,
        rng: np.random.Generator,
        n_neg: int = 256,
    ) -> np.ndarray:
        seq_len = int(token_ids.shape[1])
        pos_docs = set(int(d) for d in pos_pairs[:, 0].tolist())
        avail_docs = np.array([int(d) for d in doc_pool if int(d) not in pos_docs], dtype=np.int64)
        if len(avail_docs) == 0:
            avail_docs = np.asarray(doc_pool, dtype=np.int64)
        n_take = min(int(n_neg), len(avail_docs))
        chosen_docs = rng.choice(avail_docs, size=n_take, replace=False)
        chosen_pos = rng.integers(1, seq_len, size=n_take, dtype=np.int64)
        return np.stack([chosen_docs, chosen_pos], axis=1).astype(np.int64)

    for lyr in layers:
        # Rare-tail neurons
        for j in range(min(n_halign_rare_l, n_rare_l)):
            nrn_idx, _, _ = nat_by_layer[lyr][j]
            sgn = 1 if (not both_poles or float(np.mean(act_nat[lyr][:, :, j] > 0)) >= 0.5) else -1
            p_tr = _harvest_split(act_nat[lyr], tr_docs, j, sgn, k_halign)
            p_ev = _harvest_split(act_nat[lyr], ev_docs, j, sgn, k_halign)
            neg_tr = _sample_bg_pairs(main_ids, p_tr, doc_pool=tr_docs, rng=rng_d)
            neg_ev = _sample_bg_pairs(main_ids, p_ev, doc_pool=ev_docs, rng=rng_d)

            # E_tok baseline
            X_tr_e = np.vstack([emb_w[main_ids[p_tr[:, 0], p_tr[:, 1]]], emb_w[main_ids[neg_tr[:, 0], neg_tr[:, 1]]]])
            y_tr = np.concatenate([np.ones(len(p_tr), dtype=np.int64), np.zeros(len(neg_tr), dtype=np.int64)])
            X_ev_e = np.vstack([emb_w[main_ids[p_ev[:, 0], p_ev[:, 1]]], emb_w[main_ids[neg_ev[:, 0], neg_ev[:, 1]]]])
            y_ev = np.concatenate([np.ones(len(p_ev), dtype=np.int64), np.zeros(len(neg_ev), dtype=np.int64)])
            e_tok = fit_eval_ridge_probe_auroc(X_tr_e, y_tr, X_ev_e, y_ev)["auroc"]

            # h_perp geometry at 100%
            h_pos_ev, _ = _extract_h_and_act_at_pairs_dense(adapter, main_ids, p_ev, lyr, nrn_idx, sgn, False, None, batch_size, device)
            w_n = adapter.extract_neuron_weights_fp32(lyr, nrn_idx, fold_pre_ln=True)
            dir_v = w_n.w_in if w_n.arch == "gelu_bias" else (w_n.w_g + w_n.w_u)
            geom = compute_h_perp_geometry_for_targets(h_pos_ev, h_pos_ev, dir_v, seed=seed)

            halign_targets.append({
                "panel": "rare_tail", "layer": lyr, "neuron": nrn_idx, "sign": sgn,
                "is_rotated": False, "rot_row": None,
                "p_tr": p_tr, "neg_tr": neg_tr, "p_ev": p_ev, "neg_ev": neg_ev,
                "e_tok": float(e_tok), "geom_100pct": geom,
            })

        # Rotated directions (for h_perp geometry comparison)
        for j in range(min(n_halign_rot_l, n_dirs)):
            p_ev = _harvest_split(act_rot[lyr], ev_docs, j, 1, k_halign)
            h_pos_ev, _ = _extract_h_and_act_at_pairs_dense(
                adapter, main_ids, p_ev, lyr, j, 1, True, rot_by_layer[lyr][j], batch_size, device
            )
            mean_dir = h_pos_ev.mean(axis=0)
            geom = compute_h_perp_geometry_for_targets(h_pos_ev, h_pos_ev, mean_dir, seed=seed)
            halign_targets.append({
                "panel": "rotated", "layer": lyr, "neuron": j, "sign": 1,
                "is_rotated": True, "rot_row": rot_by_layer[lyr][j],
                "geom_100pct": geom,
            })

    # Free final model & evict HF cache before loading 5% checkpoint
    del model, adapter, act_nat, act_rot, emb_w
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _cleanup_hf_model_cache(model_id)

    # ---------------- 5% CHECKPOINT ----------------
    _log(f"[{family}] Measurement D (5%): Loading {model_id} @ {rev_5pct}...")
    model_5 = _load_model(model_id, rev_5pct, device)
    adapter_5 = MLPAdapter.from_model(model_5)

    rare_e_tok, rare_probe, rare_nrn, rare_delta, rare_cos, rare_k2 = [], [], [], [], [], []
    rot_cos, rot_k2 = [], []
    for tgt in halign_targets:
        if tgt["panel"] == "rotated":
            rot_cos.append(tgt["geom_100pct"]["within_cluster_mean_cos"])
            rot_k2.append(1.0 if tgt["geom_100pct"]["k_star"] >= 2 else 0.0)
            continue

        lyr = tgt["layer"]
        nrn = tgt["neuron"]
        sgn = tgt["sign"]
        h_ptr, _ = _extract_h_and_act_at_pairs_dense(adapter_5, main_ids, tgt["p_tr"], lyr, nrn, sgn, False, None, batch_size, device)
        h_ntr, _ = _extract_h_and_act_at_pairs_dense(adapter_5, main_ids, tgt["neg_tr"], lyr, nrn, sgn, False, None, batch_size, device)
        h_pev, a_pev = _extract_h_and_act_at_pairs_dense(adapter_5, main_ids, tgt["p_ev"], lyr, nrn, sgn, False, None, batch_size, device)
        h_nev, a_nev = _extract_h_and_act_at_pairs_dense(adapter_5, main_ids, tgt["neg_ev"], lyr, nrn, sgn, False, None, batch_size, device)

        X_tr = np.vstack([h_ptr, h_ntr])
        y_tr = np.concatenate([np.ones(len(h_ptr), dtype=np.int64), np.zeros(len(h_ntr), dtype=np.int64)])
        X_ev = np.vstack([h_pev, h_nev])
        y_ev = np.concatenate([np.ones(len(h_pev), dtype=np.int64), np.zeros(len(h_nev), dtype=np.int64)])

        auroc_probe = fit_eval_ridge_probe_auroc(X_tr, y_tr, X_ev, y_ev)["auroc"]
        auroc_nrn = compute_auroc_fp64(y_ev, np.concatenate([a_pev, a_nev]))
        rare_e_tok.append(tgt["e_tok"])
        rare_probe.append(auroc_probe)
        rare_nrn.append(auroc_nrn)
        rare_delta.append(auroc_probe - auroc_nrn)
        rare_cos.append(tgt["geom_100pct"]["within_cluster_mean_cos"])
        rare_k2.append(1.0 if tgt["geom_100pct"]["k_star"] >= 2 else 0.0)

    del model_5, adapter_5
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _cleanup_hf_model_cache(model_id)

    meas_d = {
        "rev_5pct": rev_5pct,
        "rev_final": rev_final,
        "n_rare_targets": len(rare_probe),
        "n_rot_targets": len(rot_cos),
        "E_tok_mean": float(np.mean(rare_e_tok)) if rare_e_tok else float("nan"),
        "AUROC_probe_5pct_mean": float(np.mean(rare_probe)) if rare_probe else float("nan"),
        "AUROC_neuron_5pct_mean": float(np.mean(rare_nrn)) if rare_nrn else float("nan"),
        "Delta_align_5pct_mean": float(np.mean(rare_delta)) if rare_delta else float("nan"),
        "h_perp_within_cluster_cos_rare_tail": float(np.mean(rare_cos)) if rare_cos else float("nan"),
        "h_perp_within_cluster_cos_rotated": float(np.mean(rot_cos)) if rot_cos else float("nan"),
        "frac_K_star_ge_2_rare_tail": float(np.mean(rare_k2)) if rare_k2 else float("nan"),
        "frac_K_star_ge_2_rotated": float(np.mean(rot_k2)) if rot_k2 else float("nan"),
    }

    return {
        "gate0": g0,
        "measurement_A_bpr_kl": meas_a,
        "measurement_B_f1_init": {"overall": meas_b_overall, "by_layer": meas_b_layers},
        "measurement_C_ablation": meas_c,
        "measurement_D_halign": meas_d,
    }


def _run_moe_family(
    family: str,
    spec: Dict[str, Any],
    main_ids: np.ndarray,
    heldout_ids: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    smoke: bool,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    model_id = str(spec["model_id"])
    rev_final = str(spec["rev_final"])
    rev_5pct = str(spec["rev_5pct"])
    n_docs, seq_len = main_ids.shape
    n_pos = seq_len - 1

    n_dirs_per_l = 4 if smoke else 12
    n_tok_bin = 4 if smoke else 12
    n_boot = 150 if smoke else 400
    n_init_toks = 512 if smoke else 2048
    n_init_seeds = 1 if smoke else 3
    n_init_dirs = 24 if smoke else 64
    k_halign = 16 if smoke else 48
    n_halign_rare_l = 2 if smoke else 6
    n_halign_rot_l = 2 if smoke else 4

    _log(f"[{family}] Loading final MoE checkpoint: {model_id} @ {rev_final}")
    model = _load_model(model_id, rev_final, device)
    adapter = OlmoeAdapter.from_model(model)
    _log(
        f"OlmoeAdapter ready: E={adapter.num_experts}, top_k={adapter.top_k}, "
        f"d_model={adapter.d_model}, d_exp={adapter.d_exp}, d_total={adapter.d_total}, fused={adapter.is_fused}"
    )

    g0_ids = torch.as_tensor(main_ids[: min(2, n_docs), : min(32, seq_len)], dtype=torch.long, device=device)
    g0 = adapter.gate0_parity_check(g0_ids, layers=layers, tol=2e-2)
    _log(f"MoE Gate-0 fp32 parity PASS: max_rel_err={g0['max_rel_err']:.3e}")

    # Collect h_in batch for Measurement B + pick top-active experts per layer
    h_in_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    exp_counts: Dict[int, np.ndarray] = {l: np.zeros(adapter.num_experts, dtype=np.int64) for l in layers}
    h_collected = 0
    with torch.inference_mode():
        for s in range(0, n_docs, batch_size):
            e = min(n_docs, s + batch_size)
            b_ids = torch.as_tensor(main_ids[s:e], dtype=torch.long, device=device)
            io = adapter.capture_moe_io_fp32(b_ids, layers=layers)
            for l in layers:
                tk_i = io[l]["top_k_index"][:, 1:, :].reshape(-1).cpu().numpy()
                exp_counts[l] += np.bincount(tk_i, minlength=adapter.num_experts)
                if h_collected < n_init_toks:
                    h_in_chunks[l].append(io[l]["h_in"][:, 1:, :].reshape(-1, adapter.d_model).cpu())
            if h_collected < n_init_toks:
                h_collected += int((e - s) * n_pos)
            del io, b_ids

    # --- Measurement B: MoE F1_trained / F1_init (total_routed AND intra_expert) ---
    _log(f"[{family}] Measurement B (MoE): total_routed & intra_expert F1_trained / F1_init...")
    meas_b_layers: Dict[str, Any] = {}
    for l_idx, lyr in enumerate(layers):
        h_all = torch.cat(h_in_chunks[lyr], dim=0)[:n_init_toks].to(device)
        meas_b_layers[f"layer_{lyr}"] = compute_moe_f1_trained_vs_init_fp32(
            adapter, lyr, h_all, bin_specs=F1_INIT_BINS,
            n_dirs=n_init_dirs, n_init_seeds=n_init_seeds,
            n_experts_intra=4 if smoke else 8, seed=int(seed) + 3000 + l_idx * 17,
        )
        del h_all
    h_in_chunks.clear()

    meas_b_overall = {
        scope: {
            b: {
                "F1_trained_mean": float(np.mean([meas_b_layers[f"layer_{l}"][scope]["bins"][b]["F1_trained"] for l in layers])),
                "F1_init_mean": float(np.mean([meas_b_layers[f"layer_{l}"][scope]["bins"][b]["F1_init"] for l in layers])),
                "F1_learned_ratio_mean": float(np.mean([meas_b_layers[f"layer_{l}"][scope]["bins"][b]["F1_learned_ratio"] for l in layers])),
            }
            for b, _, _ in F1_INIT_BINS
        }
        for scope in ("total_routed", "intra_expert")
    }

    # --- Measurement A (MoE): Quantile 3-Factor BPR_kl (intra_expert + total_routed) ---
    _log(f"[{family}] Measurement A (MoE): Quantile 3-Factor BPR_kl (intra_expert & total_routed)...")
    rng_a = np.random.default_rng(int(seed) + 4000)
    # Pick top-4 most active experts per layer and select native neurons + intra-expert rotations + total rotations
    top_exp_by_l = {l: np.argsort(-exp_counts[l])[: min(4, adapter.num_experts)].tolist() for l in layers}
    nat_specs_l: Dict[int, List[Tuple[int, int]]] = {}  # (expert_idx, neuron_idx)
    rot_intra_l: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    rot_total_l: Dict[int, np.ndarray] = {}

    for l_idx, lyr in enumerate(layers):
        exps = top_exp_by_l[lyr]
        nat_specs_l[lyr] = []
        rot_intra_l[lyr] = []
        for j in range(n_dirs_per_l):
            e_id = int(exps[j % len(exps)])
            n_id = int(rng_a.integers(0, adapter.d_exp))
            nat_specs_l[lyr].append((e_id, n_id))
            r_in = make_random_rotation_basis(adapter.d_exp, seed=int(seed) + 4500 + l_idx * 100 + j, n_rows=1)[0]
            rot_intra_l[lyr].append((e_id, r_in))
        rot_total_l[lyr] = make_random_rotation_basis(adapter.d_total, seed=int(seed) + 4800 + l_idx * 31, n_rows=n_dirs_per_l)

    # Stream main_ids to record scalar routed activations for selected native, intra-rot, and total-rot directions
    act_nat = {l: np.zeros((n_docs, n_pos, n_dirs_per_l), dtype=np.float32) for l in layers}
    act_nat_active = {l: np.zeros((n_docs, n_pos, n_dirs_per_l), dtype=bool) for l in layers}
    act_rot_intra = {l: np.zeros((n_docs, n_pos, n_dirs_per_l), dtype=np.float32) for l in layers}
    act_rot_total = {l: np.zeros((n_docs, n_pos, n_dirs_per_l), dtype=np.float32) for l in layers}

    with torch.inference_mode():
        for s in range(0, n_docs, batch_size):
            end = min(n_docs, s + batch_size)
            b_ids = torch.as_tensor(main_ids[s:end], dtype=torch.long, device=device)
            io = adapter.capture_moe_io_fp32(b_ids, layers=layers)
            for lyr in layers:
                h_sl = io[lyr]["h_in"][:, 1:, :]           # [B, n_pos, d_model]
                tk_w = io[lyr]["top_k_weights"][:, 1:, :]  # [B, n_pos, top_k]
                tk_i = io[lyr]["top_k_index"][:, 1:, :]    # [B, n_pos, top_k]
                B_c = end - s
                R_tot_3d = torch.as_tensor(
                    rot_total_l[lyr].reshape(n_dirs_per_l, adapter.num_experts, adapter.d_exp),
                    dtype=torch.float32, device=device,
                )
                rot_tot_acc = torch.zeros((B_c, n_pos, n_dirs_per_l), dtype=torch.float32, device=device)
                for e in range(adapter.num_experts):
                    hm = (tk_i == e)
                    if not bool(hm.any().item()):
                        continue
                    g_e = (tk_w * hm.to(torch.float32)).sum(dim=-1)  # [B_c, n_pos]
                    w_e = adapter.get_expert_weights_fp32(lyr, e, fold_pre_ln=False)
                    u_e = F.silu(F.linear(h_sl, w_e["W_g"])) * F.linear(h_sl, w_e["W_u"])
                    a_e = u_e * g_e.unsqueeze(-1)
                    rot_tot_acc += torch.matmul(a_e, R_tot_3d[:, e, :].t())

                    for j, (e_id, n_id) in enumerate(nat_specs_l[lyr]):
                        if e_id == e:
                            act_nat[lyr][s:end, :, j] = a_e[:, :, n_id].cpu().numpy()
                            act_nat_active[lyr][s:end, :, j] = hm.any(dim=-1).cpu().numpy()
                    for j, (e_id, r_in) in enumerate(rot_intra_l[lyr]):
                        if e_id == e:
                            r_t = torch.as_tensor(r_in, dtype=torch.float32, device=device)
                            act_rot_intra[lyr][s:end, :, j] = torch.matmul(a_e, r_t).cpu().numpy()
                act_rot_total[lyr][s:end, :, :] = rot_tot_acc.cpu().numpy()
            del io, b_ids

    # Evaluate BPR_kl for total_routed (all tokens) AND intra_expert (active tokens only)
    def _eval_moe_bpr(scope: Literal["total_routed", "intra_expert"]) -> Dict[str, Any]:
        o_nat = {b: _empty_bpr_obs() for b, _, _ in P2_QUANTILE_BINS}
        o_rot = {b: _empty_bpr_obs() for b, _, _ in P2_QUANTILE_BINS}
        for lyr in layers:
            for b_name, _, _ in P2_QUANTILE_BINS:
                # Estimate eps_b from native write norms
                wns = []
                for j, (e_id, n_id) in enumerate(nat_specs_l[lyr]):
                    w_out = adapter.extract_write_vector_fp32(lyr, e_id, n_id)
                    vals = np.abs(act_nat[lyr][:, :, j])
                    if scope == "intra_expert":
                        vals = vals[act_nat_active[lyr][:, :, j]]
                    if vals.size > 0:
                        wns.append(float(np.median(vals) * np.linalg.norm(w_out)))
                eps_b = max(float(np.median(wns)) if wns else 1e-4, 1e-4)

                for j, (e_id, n_id) in enumerate(nat_specs_l[lyr]):
                    arr_abs = np.abs(act_nat[lyr][:, :, j])
                    if scope == "intra_expert":
                        # Mask inactive tokens to -1 so quantile sampling picks only active tokens when possible
                        active_m = act_nat_active[lyr][:, :, j]
                        active_pos = np.argwhere(active_m)
                        if active_pos.shape[0] < n_tok_bin:
                            continue
                        a_vals_act = arr_abs[active_pos[:, 0], active_pos[:, 1]]
                        q_lo, q_hi = [x[1:] for x in P2_QUANTILE_BINS if x[0] == b_name][0]
                        ord_i = np.argsort(a_vals_act)
                        lo = max(0, int(math.floor(q_lo * len(ord_i))))
                        hi = max(lo + 1, int(math.ceil(q_hi * len(ord_i))))
                        pick = rng_a.choice(ord_i[lo:hi], size=min(n_tok_bin, hi - lo), replace=False)
                        ps = np.stack([active_pos[pick, 0], active_pos[pick, 1] + 1], axis=1)
                    else:
                        ps = sample_quantile_bin_positions(arr_abs, [(b_name, *[x[1:] for x in P2_QUANTILE_BINS if x[0] == b_name][0])], n_tok_bin, rng_a, pos_offset=1)[b_name]

                    b_ids = torch.as_tensor(main_ids[ps[:, 0]], dtype=torch.long, device=device)
                    pos_t = torch.as_tensor(ps[:, 1], dtype=torch.long, device=device)
                    B, T_s = b_ids.shape
                    b_ar = torch.arange(B, dtype=torch.long, device=device)
                    a_v = act_nat[lyr][ps[:, 0], ps[:, 1] - 1, j]
                    sgns = np.where(a_v >= 0.0, 1.0, -1.0)
                    w_out = adapter.extract_write_vector_fp32(lyr, e_id, n_id)
                    w_t = torch.as_tensor(w_out, dtype=torch.float32, device=device)
                    w_hat = w_t / max(float(torch.linalg.norm(w_t).item()), 1e-12)
                    deltas_raw = -torch.as_tensor(a_v, dtype=torch.float32, device=device).unsqueeze(-1) * w_t.unsqueeze(0)
                    deltas_f3 = -eps_b * torch.as_tensor(sgns, dtype=torch.float32, device=device).unsqueeze(-1) * w_hat.unsqueeze(0)
                    with torch.inference_mode():
                        lc = adapter.model(input_ids=b_ids).logits.to(torch.float32)
                        lr_raw = adapter.inject_delta_at_tokens_fp32(b_ids, lyr, (b_ar, pos_t), deltas_raw)
                        lr_f3 = adapter.inject_delta_at_tokens_fp32(b_ids, lyr, (b_ar, pos_t), deltas_f3)
                        kr = kl_div_from_logits_fp32(lc, lr_raw).cpu().numpy()
                        kf = kl_div_from_logits_fp32(lc, lr_f3).cpu().numpy()
                    uid = f"L{lyr:02d}E{e_id}N{n_id}"
                    w_sq = float(np.dot(w_out, w_out))
                    for bi in range(B):
                        ts = int(ps[bi, 1])
                        te = min(T_s, ts + 9)
                        ob = o_nat[b_name]
                        ob["kl_raw_imm"].append(float(kr[bi, ts]))
                        ob["kl_raw_h9"].append(float(np.mean(kr[bi, ts:te])))
                        ob["kl_f3_imm"].append(float(kf[bi, ts]))
                        ob["kl_f3_h9"].append(float(np.mean(kf[bi, ts:te])))
                        ob["a_sq"].append(float(float(a_v[bi]) ** 2))
                        ob["w_norm_sq"].append(w_sq)
                        ob["uid"].append(uid)
                        ob["doc"].append(int(ps[bi, 0]))
                        ob["panel"].append("native")

                for j in range(n_dirs_per_l):
                    if scope == "intra_expert":
                        e_id, r_in = rot_intra_l[lyr][j]
                        arr_abs = np.abs(act_rot_intra[lyr][:, :, j])
                        active_m = act_nat_active[lyr][:, :, j]
                        active_pos = np.argwhere(active_m)
                        if active_pos.shape[0] < n_tok_bin:
                            continue
                        a_vals_act = arr_abs[active_pos[:, 0], active_pos[:, 1]]
                        q_lo, q_hi = [x[1:] for x in P2_QUANTILE_BINS if x[0] == b_name][0]
                        ord_i = np.argsort(a_vals_act)
                        lo = max(0, int(math.floor(q_lo * len(ord_i))))
                        hi = max(lo + 1, int(math.ceil(q_hi * len(ord_i))))
                        pick = rng_a.choice(ord_i[lo:hi], size=min(n_tok_bin, hi - lo), replace=False)
                        ps = np.stack([active_pos[pick, 0], active_pos[pick, 1] + 1], axis=1)
                        a_v = act_rot_intra[lyr][ps[:, 0], ps[:, 1] - 1, j]
                        w_out = adapter.extract_intra_rotated_write_vector_fp32(lyr, e_id, r_in)
                    else:
                        arr_abs = np.abs(act_rot_total[lyr][:, :, j])
                        ps = sample_quantile_bin_positions(arr_abs, [(b_name, *[x[1:] for x in P2_QUANTILE_BINS if x[0] == b_name][0])], n_tok_bin, rng_a, pos_offset=1)[b_name]
                        a_v = act_rot_total[lyr][ps[:, 0], ps[:, 1] - 1, j]
                        w_out = adapter.extract_total_rotated_write_vector_fp32(lyr, rot_total_l[lyr][j])

                    b_ids = torch.as_tensor(main_ids[ps[:, 0]], dtype=torch.long, device=device)
                    pos_t = torch.as_tensor(ps[:, 1], dtype=torch.long, device=device)
                    B, T_s = b_ids.shape
                    b_ar = torch.arange(B, dtype=torch.long, device=device)
                    sgns = np.where(a_v >= 0.0, 1.0, -1.0)
                    w_t = torch.as_tensor(w_out, dtype=torch.float32, device=device)
                    w_hat = w_t / max(float(torch.linalg.norm(w_t).item()), 1e-12)
                    deltas_raw = -torch.as_tensor(a_v, dtype=torch.float32, device=device).unsqueeze(-1) * w_t.unsqueeze(0)
                    deltas_f3 = -eps_b * torch.as_tensor(sgns, dtype=torch.float32, device=device).unsqueeze(-1) * w_hat.unsqueeze(0)
                    with torch.inference_mode():
                        lc = adapter.model(input_ids=b_ids).logits.to(torch.float32)
                        lr_raw = adapter.inject_delta_at_tokens_fp32(b_ids, lyr, (b_ar, pos_t), deltas_raw)
                        lr_f3 = adapter.inject_delta_at_tokens_fp32(b_ids, lyr, (b_ar, pos_t), deltas_f3)
                        kr = kl_div_from_logits_fp32(lc, lr_raw).cpu().numpy()
                        kf = kl_div_from_logits_fp32(lc, lr_f3).cpu().numpy()
                    uid = f"L{lyr:02d}R{j}"
                    w_sq = float(np.dot(w_out, w_out))
                    for bi in range(B):
                        ts = int(ps[bi, 1])
                        te = min(T_s, ts + 9)
                        ob = o_rot[b_name]
                        ob["kl_raw_imm"].append(float(kr[bi, ts]))
                        ob["kl_raw_h9"].append(float(np.mean(kr[bi, ts:te])))
                        ob["kl_f3_imm"].append(float(kf[bi, ts]))
                        ob["kl_f3_h9"].append(float(np.mean(kf[bi, ts:te])))
                        ob["a_sq"].append(float(float(a_v[bi]) ** 2))
                        ob["w_norm_sq"].append(w_sq)
                        ob["uid"].append(uid)
                        ob["doc"].append(int(ps[bi, 0]))
                        ob["panel"].append("rotated")
        return summarize_bpr_observations(o_nat, o_rot, P2_QUANTILE_BINS, n_boot=n_boot, seed=seed)

    meas_a = {
        "total_routed": _eval_moe_bpr("total_routed"),
        "intra_expert": _eval_moe_bpr("intra_expert"),
    }

    # --- Measurement C (MoE): Intra-expert & Layer-wide Zero + Mean Ablation ---
    _log(f"[{family}] Measurement C (MoE): Zero + Mean Ablation (intra_expert & layer_wide)...")
    meas_c = run_moe_ablation_zero_and_mean_fp32(
        adapter, heldout_ids, layers=layers, q_levels=ABLATION_Q_LEVELS,
        batch_size=batch_size, seed=seed, device=device,
    )

    # --- Measurement D (MoE): Alignment-Free H_ALIGN 5% -> 100% ---
    _log(f"[{family}] Measurement D (MoE 100%): Harvesting targets, E_tok, h_perp Ward geometry...")
    half = n_docs // 2
    tr_docs = np.arange(0, half, dtype=np.int64)
    ev_docs = np.arange(half, n_docs, dtype=np.int64)
    emb_w = _get_input_embeddings_fp32(model).cpu().numpy()
    rng_d = np.random.default_rng(int(seed) + 8000)

    def _harvest_split(act_3d: np.ndarray, doc_pool: np.ndarray, col_j: int, sgn: int, k: int) -> np.ndarray:
        vals = act_3d[doc_pool, :, col_j] * float(sgn)
        best_p = np.argmax(vals, axis=1)
        best_v = vals[np.arange(len(doc_pool)), best_p]
        top_i = np.argsort(-best_v)[: min(k, len(doc_pool))]
        return np.stack([doc_pool[top_i], best_p[top_i] + 1], axis=1).astype(np.int64)

    def _sample_bg_pairs_moe(
        token_ids: np.ndarray,
        pos_pairs: np.ndarray,
        doc_pool: np.ndarray,
        rng: np.random.Generator,
        n_neg: int = 256,
    ) -> np.ndarray:
        seq_len = int(token_ids.shape[1])
        pos_docs = set(int(d) for d in pos_pairs[:, 0].tolist())
        avail_docs = np.array([int(d) for d in doc_pool if int(d) not in pos_docs], dtype=np.int64)
        if len(avail_docs) == 0:
            avail_docs = np.asarray(doc_pool, dtype=np.int64)
        n_take = min(int(n_neg), len(avail_docs))
        chosen_docs = rng.choice(avail_docs, size=n_take, replace=False)
        chosen_pos = rng.integers(1, seq_len, size=n_take, dtype=np.int64)
        return np.stack([chosen_docs, chosen_pos], axis=1).astype(np.int64)

    halign_targets: List[Dict[str, Any]] = []
    for lyr in layers:
        for j in range(min(n_halign_rare_l, n_dirs_per_l)):
            e_id, n_id = nat_specs_l[lyr][j]
            p_tr = _harvest_split(act_nat[lyr], tr_docs, j, 1, k_halign)
            p_ev = _harvest_split(act_nat[lyr], ev_docs, j, 1, k_halign)
            neg_tr = _sample_bg_pairs_moe(main_ids, p_tr, doc_pool=tr_docs, rng=rng_d)
            neg_ev = _sample_bg_pairs_moe(main_ids, p_ev, doc_pool=ev_docs, rng=rng_d)
            X_tr_e = np.vstack([emb_w[main_ids[p_tr[:, 0], p_tr[:, 1]]], emb_w[main_ids[neg_tr[:, 0], neg_tr[:, 1]]]])
            y_tr = np.concatenate([np.ones(len(p_tr), dtype=np.int64), np.zeros(len(neg_tr), dtype=np.int64)])
            X_ev_e = np.vstack([emb_w[main_ids[p_ev[:, 0], p_ev[:, 1]]], emb_w[main_ids[neg_ev[:, 0], neg_ev[:, 1]]]])
            y_ev = np.concatenate([np.ones(len(p_ev), dtype=np.int64), np.zeros(len(neg_ev), dtype=np.int64)])
            e_tok = fit_eval_ridge_probe_auroc(X_tr_e, y_tr, X_ev_e, y_ev)["auroc"]

            h_pos_ev, _ = _extract_h_and_act_at_pairs_moe(adapter, main_ids, p_ev, lyr, e_id, n_id, 1, False, None, batch_size, device)
            w_e = adapter.get_expert_weights_fp32(lyr, e_id, fold_pre_ln=False)
            dir_v = (w_e["W_g"][n_id] + w_e["W_u"][n_id]).cpu().numpy()
            geom = compute_h_perp_geometry_for_targets(h_pos_ev, h_pos_ev, dir_v, seed=seed)
            halign_targets.append({
                "panel": "rare_tail", "layer": lyr, "expert": e_id, "neuron": n_id,
                "p_tr": p_tr, "neg_tr": neg_tr, "p_ev": p_ev, "neg_ev": neg_ev,
                "e_tok": float(e_tok), "geom_100pct": geom,
            })

        for j in range(min(n_halign_rot_l, n_dirs_per_l)):
            e_id, r_in = rot_intra_l[lyr][j]
            p_ev = _harvest_split(act_rot_intra[lyr], ev_docs, j, 1, k_halign)
            h_pos_ev, _ = _extract_h_and_act_at_pairs_moe(adapter, main_ids, p_ev, lyr, e_id, 0, 1, True, r_in, batch_size, device)
            geom = compute_h_perp_geometry_for_targets(h_pos_ev, h_pos_ev, h_pos_ev.mean(axis=0), seed=seed)
            halign_targets.append({"panel": "rotated", "layer": lyr, "geom_100pct": geom})

    del model, adapter, act_nat, act_rot_intra, act_rot_total, emb_w
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _cleanup_hf_model_cache(model_id)

    _log(f"[{family}] Measurement D (MoE 5%): Loading {model_id} @ {rev_5pct}...")
    model_5 = _load_model(model_id, rev_5pct, device)
    adapter_5 = OlmoeAdapter.from_model(model_5)

    rare_e_tok, rare_probe, rare_nrn, rare_delta, rare_cos, rare_k2 = [], [], [], [], [], []
    rot_cos, rot_k2 = [], []
    for tgt in halign_targets:
        if tgt["panel"] == "rotated":
            rot_cos.append(tgt["geom_100pct"]["within_cluster_mean_cos"])
            rot_k2.append(1.0 if tgt["geom_100pct"]["k_star"] >= 2 else 0.0)
            continue
        lyr, e_id, n_id = tgt["layer"], tgt["expert"], tgt["neuron"]
        h_ptr, _ = _extract_h_and_act_at_pairs_moe(adapter_5, main_ids, tgt["p_tr"], lyr, e_id, n_id, 1, False, None, batch_size, device)
        h_ntr, _ = _extract_h_and_act_at_pairs_moe(adapter_5, main_ids, tgt["neg_tr"], lyr, e_id, n_id, 1, False, None, batch_size, device)
        h_pev, a_pev = _extract_h_and_act_at_pairs_moe(adapter_5, main_ids, tgt["p_ev"], lyr, e_id, n_id, 1, False, None, batch_size, device)
        h_nev, a_nev = _extract_h_and_act_at_pairs_moe(adapter_5, main_ids, tgt["neg_ev"], lyr, e_id, n_id, 1, False, None, batch_size, device)

        X_tr = np.vstack([h_ptr, h_ntr])
        y_tr = np.concatenate([np.ones(len(h_ptr), dtype=np.int64), np.zeros(len(h_ntr), dtype=np.int64)])
        X_ev = np.vstack([h_pev, h_nev])
        y_ev = np.concatenate([np.ones(len(h_pev), dtype=np.int64), np.zeros(len(h_nev), dtype=np.int64)])

        auroc_probe = fit_eval_ridge_probe_auroc(X_tr, y_tr, X_ev, y_ev)["auroc"]
        auroc_nrn = compute_auroc_fp64(y_ev, np.concatenate([a_pev, a_nev]))
        rare_e_tok.append(tgt["e_tok"])
        rare_probe.append(auroc_probe)
        rare_nrn.append(auroc_nrn)
        rare_delta.append(auroc_probe - auroc_nrn)
        rare_cos.append(tgt["geom_100pct"]["within_cluster_mean_cos"])
        rare_k2.append(1.0 if tgt["geom_100pct"]["k_star"] >= 2 else 0.0)

    del model_5, adapter_5
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _cleanup_hf_model_cache(model_id)

    meas_d = {
        "rev_5pct": rev_5pct,
        "rev_final": rev_final,
        "n_rare_targets": len(rare_probe),
        "n_rot_targets": len(rot_cos),
        "E_tok_mean": float(np.mean(rare_e_tok)) if rare_e_tok else float("nan"),
        "AUROC_probe_5pct_mean": float(np.mean(rare_probe)) if rare_probe else float("nan"),
        "AUROC_neuron_5pct_mean": float(np.mean(rare_nrn)) if rare_nrn else float("nan"),
        "Delta_align_5pct_mean": float(np.mean(rare_delta)) if rare_delta else float("nan"),
        "h_perp_within_cluster_cos_rare_tail": float(np.mean(rare_cos)) if rare_cos else float("nan"),
        "h_perp_within_cluster_cos_rotated": float(np.mean(rot_cos)) if rot_cos else float("nan"),
        "frac_K_star_ge_2_rare_tail": float(np.mean(rare_k2)) if rare_k2 else float("nan"),
        "frac_K_star_ge_2_rotated": float(np.mean(rot_k2)) if rot_k2 else float("nan"),
    }

    return {
        "gate0": g0,
        "measurement_A_bpr_kl": meas_a,
        "measurement_B_f1_init": {"overall": meas_b_overall, "by_layer": meas_b_layers},
        "measurement_C_ablation": meas_c,
        "measurement_D_halign": meas_d,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5 Phase 2: Architecture x Scale x MoE Phase Diagram"
    )
    p.add_argument(
        "--family",
        type=str,
        required=True,
        choices=sorted(P2_FAMILY_SPECS.keys()),
        help="Target model family.",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v5/p2",
    )
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (64 docs, fewer targets).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_docs", type=int, default=0)
    p.add_argument("--n_heldout", type=int, default=0)
    p.add_argument("--seq_len", type=int, default=192)
    p.add_argument("--batch_size", type=int, default=0)
    p.add_argument("--layers", type=str, default="")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    spec = P2_FAMILY_SPECS[args.family]
    model_id = str(spec["model_id"])

    n_docs = args.n_docs if args.n_docs > 0 else (64 if args.smoke else 512)
    n_heldout = args.n_heldout if args.n_heldout > 0 else (16 if args.smoke else 64)
    seq_len = int(args.seq_len)
    batch_size = args.batch_size if args.batch_size > 0 else int(spec["batch_size"])
    layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers.strip()
        else list(spec["layers"])
    )
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"p2_{args.family}.json"

    _log(
        f"=== V5 Phase 2: family={args.family} ({model_id}) | "
        f"5%={spec['rev_5pct']} -> 100%={spec['rev_final']} | "
        f"layers={layers} | docs={n_docs}+{n_heldout} x {seq_len} | smoke={args.smoke} | device={device} ==="
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    main_ids, heldout_ids = load_wikitext_corpus(
        tokenizer=tokenizer, n_docs=n_docs, n_heldout=n_heldout, seq_len=seq_len
    )

    if spec["is_moe"]:
        payload = _run_moe_family(
            args.family, spec, main_ids, heldout_ids, layers, batch_size, args.smoke, args.seed, device
        )
    else:
        payload = _run_dense_family(
            args.family, spec, main_ids, heldout_ids, layers, batch_size, args.smoke, args.seed, device
        )

    result = {
        "schema_version": "v5_p2_arch_scale_moe_v1",
        "family": args.family,
        "model_id": model_id,
        "rev_5pct": spec["rev_5pct"],
        "rev_final": spec["rev_final"],
        "is_moe": bool(spec["is_moe"]),
        "n_params_approx": spec["n_params_approx"],
        "layers": layers,
        "n_docs": int(n_docs),
        "n_heldout": int(n_heldout),
        "seq_len": int(seq_len),
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "elapsed_sec": float(time.time() - t0),
        **payload,
    }
    atomic_write_json(out_path, result)
    _log(f"Saved atomic JSON -> {out_path} ({result['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
