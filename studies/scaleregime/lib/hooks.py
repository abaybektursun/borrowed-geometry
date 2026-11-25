"""Unified fp32 MLP / MoE / Parallel-Branch intervention hooks for SCALEREGIME.

Matches transformers 5.22.x exact module signatures:
  - Dense MLP: Qwen3MLP, Gemma4TextMLP (gate_proj, up_proj, down_proj, act_fn)
  - MoE Experts: Qwen3MoeExperts, Qwen3_5MoeExperts, Gemma4TextExperts, OlmoeExperts
    with 3D nn.Parameter gate_up_proj [E, 2*d_exp, d_model], down_proj [E, d_model, d_exp],
    act_fn, and forward(hidden_states, top_k_index, top_k_weights)
  - MoE + Shared Expert: Qwen3_5MoeSparseMoeBlock (experts + shared_expert)
  - Parallel Dense + MoE: Gemma4TextDecoderLayer (mlp + experts +
    post_feedforward_layernorm_1 + post_feedforward_layernorm_2)

All residual/activation arithmetic and statistics accumulation run in fp32.
Fail loudly on any invalid configuration or missing metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .orth import ExactHaarTransform, FastOrthogonalTransform, verify_orthogonality
from .stats import effective_rank_from_cov, sha256_seed


VALID_MODES = frozenset(
    {
        "identity",
        "native_global",
        "native_per_expert",
        "wnorm_global",
        "rot_within",
        "rot_across",
        "bulk_native",
        "bulk_within",
        "bulk_across",
        "rand_energy_matched",
        "isotropic_shrink_matched",
        "svd_within",
        "inverted_mask",
    }
)
VALID_BRANCHES = frozenset({"dense", "moe", "both"})
VALID_SHARED_MODES = frozenset({"routed_only", "include_shared"})
VALID_MASK_SCOPES = frozenset({"global", "per_expert"})
VALID_ORTH_TYPES = frozenset({"fast_dct", "exact_haar"})


@dataclass
class LayerTarget:
    layer_idx: int
    layer: nn.Module
    kind: str  # "dense" | "moe" | "moe_shared" | "parallel_dense_moe"
    d_model: int
    dense_mlp: nn.Module | None = None
    experts: nn.Module | None = None
    shared_expert: nn.Module | None = None
    norm1: nn.Module | None = None
    norm2: nn.Module | None = None
    d_dense: int | None = None
    num_experts: int | None = None
    d_exp: int | None = None


@dataclass
class InterventionConfig:
    mode: str = "identity"
    p: float = 0.0
    seed: int = 0
    include_bos: bool = False
    branch: str = "both"
    shared_expert_mode: str = "routed_only"
    layer_indices: list[int] | None = None
    mask_scope: str = "global"
    orth_type: str = "fast_dct"
    orth_perturb_eps: float = 0.0
    static_outlier_indices: dict[int, torch.Tensor] | None = None
    branch_shrink_alpha: dict[str, float] | None = None
    identity_perturbation: float = 0.0
    rand_match_energy: bool = False
    collect_stats: bool = False
    record_per_token_h_route: bool = False

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{self.mode}'. Expected one of {sorted(VALID_MODES)}")
        if not (0.0 <= self.p <= 1.0):
            raise ValueError(f"Ablation fraction p must be in [0, 1], got {self.p}")
        if self.branch not in VALID_BRANCHES:
            raise ValueError(f"Unknown branch '{self.branch}'. Expected one of {sorted(VALID_BRANCHES)}")
        if self.shared_expert_mode not in VALID_SHARED_MODES:
            raise ValueError(
                f"Unknown shared_expert_mode '{self.shared_expert_mode}'. "
                f"Expected one of {sorted(VALID_SHARED_MODES)}"
            )
        if self.mask_scope not in VALID_MASK_SCOPES:
            raise ValueError(
                f"Unknown mask_scope '{self.mask_scope}'. Expected one of {sorted(VALID_MASK_SCOPES)}"
            )
        if self.orth_type not in VALID_ORTH_TYPES:
            raise ValueError(
                f"Unknown orth_type '{self.orth_type}'. Expected one of {sorted(VALID_ORTH_TYPES)}"
            )
        if self.orth_perturb_eps != 0.0 and self.orth_type != "exact_haar":
            raise ValueError("orth_perturb_eps != 0.0 is only supported with orth_type='exact_haar'")
        if self.branch_shrink_alpha is not None:
            for k, v in self.branch_shrink_alpha.items():
                if k not in ("dense", "moe"):
                    raise ValueError(f"branch_shrink_alpha keys must be 'dense' or 'moe', got '{k}'")
                if not math.isfinite(v) or not (0.0 <= v <= 1.0):
                    raise ValueError(f"branch_shrink_alpha['{k}'] must be in [0, 1], got {v}")


def _is_dense_mlp(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "gate_proj")
        and hasattr(mod, "up_proj")
        and hasattr(mod, "down_proj")
        and hasattr(mod, "act_fn")
        and isinstance(mod.down_proj, nn.Linear)
    )


def _is_moe_experts(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "gate_up_proj")
        and hasattr(mod, "down_proj")
        and hasattr(mod, "act_fn")
        and isinstance(mod.gate_up_proj, nn.Parameter)
        and isinstance(mod.down_proj, nn.Parameter)
        and mod.gate_up_proj.ndim == 3
        and mod.down_proj.ndim == 3
    )


def find_mlp_layers(model: nn.Module) -> list[LayerTarget]:
    """Locate transformer decoder layers across Qwen3, Qwen3-MoE, Qwen3.5-MoE, Gemma4, OLMoE."""
    layers_container = None
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            layers_container = cur
            break

    if layers_container is None:
        raise ValueError(
            "Could not locate transformer layers on model. Checked paths: "
            "model.language_model.layers, language_model.layers, model.layers, layers."
        )

    targets: list[LayerTarget] = []
    for idx, layer in enumerate(layers_container):
        has_parallel_moe = (
            getattr(layer, "enable_moe_block", False)
            and hasattr(layer, "mlp")
            and _is_dense_mlp(layer.mlp)
            and hasattr(layer, "experts")
            and _is_moe_experts(layer.experts)
        )
        if has_parallel_moe:
            dense_mlp = layer.mlp
            experts = layer.experts
            d_model = int(dense_mlp.down_proj.out_features)
            d_dense = int(dense_mlp.down_proj.in_features)
            num_experts = int(experts.down_proj.shape[0])
            d_exp = int(experts.down_proj.shape[2])
            targets.append(
                LayerTarget(
                    layer_idx=idx,
                    layer=layer,
                    kind="parallel_dense_moe",
                    d_model=d_model,
                    dense_mlp=dense_mlp,
                    experts=experts,
                    norm1=getattr(layer, "post_feedforward_layernorm_1", None),
                    norm2=getattr(layer, "post_feedforward_layernorm_2", None),
                    d_dense=d_dense,
                    num_experts=num_experts,
                    d_exp=d_exp,
                )
            )
            continue

        mlp_mod = getattr(layer, "mlp", None)
        if mlp_mod is None:
            raise ValueError(f"Layer {idx} has no 'mlp' attribute")

        if hasattr(mlp_mod, "experts") and _is_moe_experts(mlp_mod.experts):
            experts = mlp_mod.experts
            d_model = int(experts.down_proj.shape[1])
            num_experts = int(experts.down_proj.shape[0])
            d_exp = int(experts.down_proj.shape[2])
            shared = getattr(mlp_mod, "shared_expert", None)
            if shared is not None and _is_dense_mlp(shared):
                targets.append(
                    LayerTarget(
                        layer_idx=idx,
                        layer=layer,
                        kind="moe_shared",
                        d_model=d_model,
                        experts=experts,
                        shared_expert=shared,
                        d_dense=int(shared.down_proj.in_features),
                        num_experts=num_experts,
                        d_exp=d_exp,
                    )
                )
            else:
                targets.append(
                    LayerTarget(
                        layer_idx=idx,
                        layer=layer,
                        kind="moe",
                        d_model=d_model,
                        experts=experts,
                        num_experts=num_experts,
                        d_exp=d_exp,
                    )
                )
        elif _is_dense_mlp(mlp_mod):
            d_model = int(mlp_mod.down_proj.out_features)
            d_dense = int(mlp_mod.down_proj.in_features)
            targets.append(
                LayerTarget(
                    layer_idx=idx,
                    layer=layer,
                    kind="dense",
                    d_model=d_model,
                    dense_mlp=mlp_mod,
                    d_dense=d_dense,
                )
            )
        else:
            raise ValueError(
                f"Layer {idx} mlp ({type(mlp_mod).__name__}) is neither a recognized "
                "dense MLP nor a recognized 3D-parameter MoE block."
            )

    return targets


class LayerStatsAccumulator:
    """Zero-extra-pass fp32 streaming statistics accumulator for one layer branch.

    Keeps all per-batch scalar sums, covariance, corpus neuron energy, and Gini
    computations on-device with zero GPU->CPU syncs in update(), transferring to
    CPU only once inside finalize().
    """

    def __init__(
        self,
        d_model: int,
        is_moe: bool,
        neuron_shape: tuple[int, ...],
        record_per_token_h_route: bool = False,
    ) -> None:
        self.d_model = int(d_model)
        self.is_moe = bool(is_moe)
        self.neuron_shape = tuple(neuron_shape)
        self.record_per_token_h_route = bool(record_per_token_h_route)

        self.n_tokens: int = 0
        self.sum_total_h2: float = 0.0
        self.sum_dropped_h2: float = 0.0
        self.sum_token_eta: float = 0.0
        self.sum_n_eff: float = 0.0
        self.sum_kurtosis: float = 0.0
        self.sum_gini_wnorm: float = 0.0
        self.sum_dyn_top16_share: float = 0.0
        self.sum_h_route: float = 0.0
        self.per_token_h_route: list[float] = []

        # On-device fp64 scalar accumulators (transferred once in finalize()):
        # [total_h2, dropped_h2, token_eta, n_eff, kurtosis, gini_wnorm, dyn_top16_share, h_route]
        self._scalar_sums: torch.Tensor | None = None
        self._per_token_h_route_chunks: list[torch.Tensor] = []
        self._gini_ranks: torch.Tensor | None = None

        # Streaming O(1)-memory write covariance [d_model, d_model] in fp32 (CPU synced in finalize())
        self.cov_dx: torch.Tensor | None = None
        self.sum_dx: torch.Tensor | None = None
        # Corpus neuron energy sum(h^2) per neuron coordinate ([d_dense] or [E, d_exp])
        self._corpus_energy_buf: torch.Tensor | None = None
        self.corpus_neuron_energy: torch.Tensor | None = None

        # Parallel-branch post-layernorm norm^2 tracking (on-device fp64: [dense_sum, moe_sum])
        self.n_norm1_tokens: int = 0
        self.sum_h1_norm_sq: float = 0.0
        self.n_norm2_tokens: int = 0
        self.sum_h2_norm_sq: float = 0.0
        self._branch_norm_sums: torch.Tensor | None = None

    @torch.no_grad()
    def update(
        self,
        active_h: torch.Tensor,
        modified_h: torch.Tensor,
        dx_out: torch.Tensor,
        write_norms: torch.Tensor,
        top_k_index: torch.Tensor | None = None,
    ) -> None:
        """Accumulate batch statistics over non-BOS intervened tokens in fp32 (zero CPU syncs).

        Shapes:
          - Dense: active_h, modified_h, write_norms are [M, d_act]; dx_out is [M, d_model]
          - MoE:   active_h, modified_h, write_norms are [M, K, d_exp];
                   top_k_index is [M, K]; dx_out is [M, d_model]
        """
        m = int(active_h.shape[0])
        if m == 0:
            return
        device = active_h.device

        if self._scalar_sums is None:
            self._scalar_sums = torch.zeros(8, device=device, dtype=torch.float64)

        h_flat = active_h.reshape(m, -1)
        d_flat = int(h_flat.shape[-1])
        h2 = h_flat * h_flat
        tok_total_h2 = h2.sum(dim=-1)
        tok_total_h2_safe = tok_total_h2.clamp_min(1e-30)

        total_h2_sum = tok_total_h2.sum(dtype=torch.float64)
        if modified_h is active_h:
            zero_s = torch.zeros((), device=device, dtype=torch.float64)
            dropped_h2_sum = zero_s
            token_eta_sum = zero_s
        else:
            delta_flat = h_flat - modified_h.reshape(m, -1)
            tok_dropped_h2 = (delta_flat * delta_flat).sum(dim=-1)
            dropped_h2_sum = tok_dropped_h2.sum(dtype=torch.float64)
            token_eta_sum = (tok_dropped_h2 / tok_total_h2_safe).sum(dtype=torch.float64)

        # N_eff = (sum h^2)^2 / sum h^4
        tok_s4 = (h2 * h2).sum(dim=-1)
        n_eff_sum = ((tok_total_h2 * tok_total_h2) / tok_s4.clamp_min(1e-30)).sum(dtype=torch.float64)

        # Per-token excess kurtosis (avoid slow pow(**4))
        centered = h_flat - h_flat.mean(dim=-1, keepdim=True)
        c2 = centered * centered
        m2 = c2.mean(dim=-1)
        m4 = (c2 * c2).mean(dim=-1)
        kurt_sum = (m4 / (m2 * m2).clamp_min(1e-30) - 3.0).sum(dtype=torch.float64)

        # Vectorized GPU Gini of write norms |h_j| * ||W_down[:, j]||_2
        wn_flat = write_norms.reshape(m, d_flat)
        sorted_w, _ = torch.sort(wn_flat, dim=-1)
        if (
            self._gini_ranks is None
            or self._gini_ranks.shape[0] != d_flat
            or self._gini_ranks.device != device
        ):
            self._gini_ranks = torch.arange(1, d_flat + 1, device=device, dtype=torch.float32)
        w_sum = sorted_w.sum(dim=-1).clamp_min(1e-30)
        gini_t = (2.0 * (sorted_w * self._gini_ranks).sum(dim=-1)) / (d_flat * w_sum) - (
            (d_flat + 1.0) / d_flat
        )
        gini_sum = gini_t.clamp(0.0, 1.0).sum(dtype=torch.float64)

        # Dynamic top-16 energy share
        k16 = min(16, d_flat)
        top16_vals, _ = torch.topk(h2, k=k16, dim=-1, largest=True, sorted=False)
        dyn16_sum = (top16_vals.sum(dim=-1) / tok_total_h2_safe).sum(dtype=torch.float64)

        # Static corpus neuron energy accumulator (zero boolean-mask CPU syncs)
        if self._corpus_energy_buf is None:
            if self.is_moe:
                num_e = self.neuron_shape[0]
                self._corpus_energy_buf = torch.zeros(
                    (num_e + 1, *self.neuron_shape[1:]), device=device, dtype=torch.float32
                )
                self.corpus_neuron_energy = self._corpus_energy_buf[:num_e]
            else:
                self._corpus_energy_buf = torch.zeros(
                    self.neuron_shape, device=device, dtype=torch.float32
                )
                self.corpus_neuron_energy = self._corpus_energy_buf

        if self.is_moe:
            assert top_k_index is not None
            num_e = self.neuron_shape[0]
            e_clamped = top_k_index.reshape(-1).clamp(0, num_e)
            h2_ek = h2.view(-1, active_h.shape[-1])
            self._corpus_energy_buf.index_add_(0, e_clamped, h2_ek)

            # Per-token router energy entropy H_route(t) reusing h2
            slot_energy = h2.view(m, active_h.shape[1], active_h.shape[2]).sum(dim=-1)  # [M, K]
            q_route = slot_energy / slot_energy.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            h_route_t = -(q_route * torch.log(q_route.clamp_min(1e-30))).sum(dim=-1)
            h_route_sum = h_route_t.sum(dtype=torch.float64)
            if self.record_per_token_h_route:
                self._per_token_h_route_chunks.append(h_route_t.detach())
        else:
            self._corpus_energy_buf.add_(h2.sum(dim=0))
            h_route_sum = torch.zeros((), device=device, dtype=torch.float64)

        self._scalar_sums.add_(
            torch.stack(
                (
                    total_h2_sum,
                    dropped_h2_sum,
                    token_eta_sum,
                    n_eff_sum,
                    kurt_sum,
                    gini_sum,
                    dyn16_sum,
                    h_route_sum,
                )
            )
        )

        # Streaming write covariance C = sum(dx^T dx) in fp32
        dx_fp32 = dx_out.float().reshape(m, self.d_model)
        if self.cov_dx is None:
            self.cov_dx = torch.zeros((self.d_model, self.d_model), device=device, dtype=torch.float32)
            self.sum_dx = torch.zeros((self.d_model,), device=device, dtype=torch.float32)
        self.cov_dx.addmm_(dx_fp32.transpose(0, 1), dx_fp32)
        self.sum_dx.add_(dx_fp32.sum(dim=0))

        self.n_tokens += m

    @torch.no_grad()
    def update_branch_norm(self, which: str, h_post: torch.Tensor) -> None:
        m = int(h_post.shape[0])
        if m == 0:
            return
        if self._branch_norm_sums is None:
            self._branch_norm_sums = torch.zeros(2, device=h_post.device, dtype=torch.float64)
        norm_sq = (h_post.float() ** 2).sum(dtype=torch.float64)
        if which == "dense":
            self.n_norm1_tokens += m
            self._branch_norm_sums[0].add_(norm_sq)
        elif which == "moe":
            self.n_norm2_tokens += m
            self._branch_norm_sums[1].add_(norm_sq)
        else:
            raise ValueError(f"Unknown branch norm tag: {which}")

    def get_static_outlier_indices(self, m: int = 16) -> torch.Tensor:
        if self.corpus_neuron_energy is None:
            raise RuntimeError("No corpus neuron energy recorded yet; run a forward pass with collect_stats=True")
        energy = self.corpus_neuron_energy.detach().cpu()
        if self.is_moe:
            k = min(m, energy.shape[-1])
            _, idx = torch.topk(energy, k=k, dim=-1, largest=True, sorted=True)
            return idx  # [E, k]
        k = min(m, energy.shape[0])
        _, idx = torch.topk(energy, k=k, dim=0, largest=True, sorted=True)
        return idx  # [k]

    def finalize(self) -> dict[str, Any]:
        if self._branch_norm_sums is not None:
            b_vals = self._branch_norm_sums.detach().cpu().tolist()
            self.sum_h1_norm_sq = float(b_vals[0])
            self.sum_h2_norm_sq = float(b_vals[1])

        if self.n_tokens == 0:
            return {
                "n_tokens": 0,
                "mean_h1_norm_sq": (
                    self.sum_h1_norm_sq / self.n_norm1_tokens if self.n_norm1_tokens > 0 else None
                ),
                "mean_h2_norm_sq": (
                    self.sum_h2_norm_sq / self.n_norm2_tokens if self.n_norm2_tokens > 0 else None
                ),
            }

        if self._scalar_sums is not None:
            s_vals = self._scalar_sums.detach().cpu().tolist()
            self.sum_total_h2 = float(s_vals[0])
            self.sum_dropped_h2 = float(s_vals[1])
            self.sum_token_eta = float(s_vals[2])
            self.sum_n_eff = float(s_vals[3])
            self.sum_kurtosis = float(s_vals[4])
            self.sum_gini_wnorm = float(s_vals[5])
            self.sum_dyn_top16_share = float(s_vals[6])
            self.sum_h_route = float(s_vals[7])

        n = float(self.n_tokens)
        eta_energy_weighted = (
            self.sum_dropped_h2 / self.sum_total_h2 if self.sum_total_h2 > 0.0 else 0.0
        )

        # Static top-16 energy share across corpus
        static_top16_share = 0.0
        if self.corpus_neuron_energy is not None:
            total_e = float(self.corpus_neuron_energy.sum().item())
            if total_e > 0.0:
                flat_e = self.corpus_neuron_energy.reshape(-1)
                k16 = min(16, flat_e.numel())
                top_static = float(torch.topk(flat_e, k=k16, largest=True, sorted=False).values.sum().item())
                static_top16_share = top_static / total_e

        r_eff, r_eff_norm = effective_rank_from_cov(self.cov_dx)
        out: dict[str, Any] = {
            "n_tokens": self.n_tokens,
            "eta_nat": float(eta_energy_weighted),
            "mean_token_eta": float(self.sum_token_eta / n),
            "n_eff": float(self.sum_n_eff / n),
            "excess_kurtosis": float(self.sum_kurtosis / n),
            "gini_write_norm": float(self.sum_gini_wnorm / n),
            "dyn_top16_energy_share": float(self.sum_dyn_top16_share / n),
            "static_top16_energy_share": float(static_top16_share),
            "r_eff": float(r_eff),
            "r_eff_over_d_model": float(r_eff_norm),
            "h_route_mean": float(self.sum_h_route / n) if self.is_moe else None,
        }
        if self.n_norm1_tokens > 0:
            out["mean_h1_norm_sq"] = float(self.sum_h1_norm_sq / self.n_norm1_tokens)
        if self.n_norm2_tokens > 0:
            out["mean_h2_norm_sq"] = float(self.sum_h2_norm_sq / self.n_norm2_tokens)
        if self.record_per_token_h_route and self.is_moe:
            if self._per_token_h_route_chunks:
                self.per_token_h_route = (
                    torch.cat(self._per_token_h_route_chunks, dim=0).cpu().tolist()
                )
            out["per_token_h_route"] = list(self.per_token_h_route)
        return out


def _mask_smallest_last_dim(x: torch.Tensor, p: float, invert: bool = False) -> torch.Tensor:
    """Zero smallest floor(p * D) coordinates along last dim (or largest if invert=True)."""
    d = x.shape[-1]
    k_zero = int(math.floor(p * d))
    if k_zero <= 0:
        return x
    if k_zero >= d:
        return torch.zeros_like(x)
    k_keep = d - k_zero
    _, idx = torch.topk(x.abs(), k=k_keep, dim=-1, largest=not invert, sorted=False)
    out = torch.zeros_like(x)
    out.scatter_(-1, idx, x.gather(-1, idx))
    return out


def _mask_by_score_last_dim(x: torch.Tensor, score: torch.Tensor, p: float) -> torch.Tensor:
    d = x.shape[-1]
    k_zero = int(math.floor(p * d))
    if k_zero <= 0:
        return x
    if k_zero >= d:
        return torch.zeros_like(x)
    k_keep = d - k_zero
    _, idx = torch.topk(score, k=k_keep, dim=-1, largest=True, sorted=False)
    out = torch.zeros_like(x)
    out.scatter_(-1, idx, x.gather(-1, idx))
    return out


def _apply_isotropic_shrink_matched(x: torch.Tensor, p: float) -> torch.Tensor:
    """Radially shrink x so ||delta_h||_2^2 matches native smallest-magnitude masking at fraction p."""
    if p <= 0.0:
        return x
    native_out = _mask_smallest_last_dim(x, p, invert=False)
    nat_drop_e = ((x - native_out) ** 2).sum(dim=-1, keepdim=True)
    tot_e = (x ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-30)
    alpha = torch.sqrt((nat_drop_e / tot_e).clamp(0.0, 1.0))
    return (1.0 - alpha) * x


class ScaleRegimeHookController:
    """Reversible controller attaching SCALEREGIME interventions and stats to HF models."""

    def __init__(self, model: nn.Module, config: InterventionConfig) -> None:
        config.validate()
        self.model = model
        self.config = config
        self.targets: list[LayerTarget] = find_mlp_layers(model)
        self._active_layer_set: set[int] = (
            set(config.layer_indices)
            if config.layer_indices is not None
            else {t.layer_idx for t in self.targets}
        )

        self._seq_len: int | None = None
        self._explicit_seq_len: bool = False
        self._attached: bool = False
        self._saved_forwards: list[tuple[nn.Module, Callable[..., Any]]] = []
        self._hook_handles: list[Any] = []

        # Cached transforms, down_proj column norms, SVD bases, and bulk index maps.
        self._transforms: dict[tuple[int, str, int], FastOrthogonalTransform | ExactHaarTransform] = {}
        self._down_norms_dense: dict[tuple[int, str], torch.Tensor] = {}
        self._down_norms_moe: dict[int, torch.Tensor] = {}
        self._svd_dense: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._svd_moe: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._bulk_maps: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._rand_step: dict[tuple[int, str], int] = {}

        # Per-(layer_idx, branch_tag) accumulators
        self.stats: dict[tuple[int, str], LayerStatsAccumulator] = {}
        self._init_accumulators()

    def _init_accumulators(self) -> None:
        self.stats.clear()
        for t in self.targets:
            if t.dense_mlp is not None and t.d_dense is not None:
                self.stats[(t.layer_idx, "dense")] = LayerStatsAccumulator(
                    d_model=t.d_model,
                    is_moe=False,
                    neuron_shape=(t.d_dense,),
                    record_per_token_h_route=False,
                )
            if t.experts is not None and t.num_experts is not None and t.d_exp is not None:
                self.stats[(t.layer_idx, "moe")] = LayerStatsAccumulator(
                    d_model=t.d_model,
                    is_moe=True,
                    neuron_shape=(t.num_experts, t.d_exp),
                    record_per_token_h_route=self.config.record_per_token_h_route,
                )
            if t.shared_expert is not None and t.d_dense is not None:
                self.stats[(t.layer_idx, "shared")] = LayerStatsAccumulator(
                    d_model=t.d_model,
                    is_moe=False,
                    neuron_shape=(t.d_dense,),
                    record_per_token_h_route=False,
                )

    def reset_stats(self) -> None:
        self._rand_step.clear()
        self._init_accumulators()

    def set_seq_len(self, seq_len: int | None) -> None:
        if seq_len is not None and seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        self._seq_len = seq_len
        self._explicit_seq_len = seq_len is not None

    def _get_transform(
        self, layer_idx: int, tag: str, dim: int, device: torch.device
    ) -> FastOrthogonalTransform | ExactHaarTransform:
        key = (layer_idx, tag, dim)
        tr = self._transforms.get(key)
        if tr is None:
            seed_parts = (tag, layer_idx, dim, self.config.seed)
            if self.config.orth_type == "fast_dct":
                tr = FastOrthogonalTransform(d=dim, seed=seed_parts, device=device)
            else:
                tr = ExactHaarTransform(
                    d=dim,
                    seed=seed_parts,
                    device=device,
                    perturb_eps=self.config.orth_perturb_eps,
                )
            self._transforms[key] = tr
        else:
            tr.to(device)
        return tr

    def verify_all_transforms(self, tol: float = 1e-5, raise_on_fail: bool = True) -> dict[str, Any]:
        """Verify orthogonality of all instantiated rotation transforms."""
        results: dict[str, Any] = {}
        max_err = 0.0
        all_passed = True
        for (layer_idx, tag, dim), tr in self._transforms.items():
            res = verify_orthogonality(
                tr,
                d=dim,
                device=tr.device,
                tol=tol,
                seed=sha256_seed("verify", layer_idx, tag, dim, self.config.seed),
                raise_on_fail=raise_on_fail,
            )
            results[f"L{layer_idx}_{tag}_{dim}"] = res
            max_err = max(max_err, float(res["max_rel_err"]))
            all_passed = all_passed and bool(res["passed"])
        return {
            "n_transforms": len(results),
            "max_rel_err": max_err,
            "passed": all_passed,
            "details": results,
        }

    def _get_dense_down_norms(
        self, layer_idx: int, tag: str, mlp: nn.Module, device: torch.device
    ) -> torch.Tensor:
        key = (layer_idx, tag)
        norms = self._down_norms_dense.get(key)
        if norms is None:
            norms = torch.linalg.norm(mlp.down_proj.weight.detach().float(), dim=0).to(device)
            self._down_norms_dense[key] = norms
        elif norms.device != device:
            norms = norms.to(device)
            self._down_norms_dense[key] = norms
        return norms

    def _get_moe_down_norms(
        self, layer_idx: int, experts: nn.Module, device: torch.device
    ) -> torch.Tensor:
        norms = self._down_norms_moe.get(layer_idx)
        if norms is None:
            # down_proj: [E, d_model, d_exp] -> norm over dim=1 -> [E, d_exp]
            norms = torch.linalg.norm(experts.down_proj.detach().float(), dim=1).to(device)
            self._down_norms_moe[layer_idx] = norms
        elif norms.device != device:
            norms = norms.to(device)
            self._down_norms_moe[layer_idx] = norms
        return norms

    def _get_dense_svd(
        self, layer_idx: int, tag: str, mlp: nn.Module, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, tag)
        cached = self._svd_dense.get(key)
        if cached is None:
            w = mlp.down_proj.weight.detach().float()
            _, s, vh = torch.linalg.svd(w, full_matrices=False)
            cached = (s.to(device), vh.to(device))
            self._svd_dense[key] = cached
        elif cached[0].device != device:
            cached = (cached[0].to(device), cached[1].to(device))
            self._svd_dense[key] = cached
        return cached

    def _get_moe_svd(
        self, layer_idx: int, experts: nn.Module, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._svd_moe.get(layer_idx)
        if cached is None:
            # down_proj: [E, d_model, d_exp] -> batched compact SVD: S [E, r], Vh [E, r, d_exp]
            w = experts.down_proj.detach().float()
            _, s, vh = torch.linalg.svd(w, full_matrices=False)
            cached = (s.to(device), vh.to(device))
            self._svd_moe[layer_idx] = cached
        elif cached[0].device != device:
            cached = (cached[0].to(device), cached[1].to(device))
            self._svd_moe[layer_idx] = cached
        return cached

    def _get_bulk_map_dense(
        self, layer_idx: int, d_act: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, "dense")
        cached = self._bulk_maps.get(key)
        if cached is None:
            if self.config.static_outlier_indices is None or layer_idx not in self.config.static_outlier_indices:
                raise ValueError(
                    f"Mode '{self.config.mode}' requires static_outlier_indices for layer {layer_idx}"
                )
            out_idx = self.config.static_outlier_indices[layer_idx].to(dtype=torch.long).reshape(-1)
            out_idx = torch.unique(out_idx, sorted=True)
            if out_idx.numel() >= d_act:
                raise ValueError(f"Outlier count {out_idx.numel()} >= d_act {d_act}")
            mask = torch.ones(d_act, dtype=torch.bool)
            mask[out_idx.cpu()] = False
            bulk_idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
            cached = (out_idx.to(device), bulk_idx.to(device))
            self._bulk_maps[key] = cached
        elif cached[0].device != device:
            cached = (cached[0].to(device), cached[1].to(device))
            self._bulk_maps[key] = cached
        return cached

    def _get_bulk_map_moe(
        self, layer_idx: int, num_experts: int, d_exp: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, "moe")
        cached = self._bulk_maps.get(key)
        if cached is None:
            if self.config.static_outlier_indices is None or layer_idx not in self.config.static_outlier_indices:
                raise ValueError(
                    f"Mode '{self.config.mode}' requires static_outlier_indices for layer {layer_idx}"
                )
            raw = self.config.static_outlier_indices[layer_idx].to(dtype=torch.long).cpu()
            if raw.ndim == 1:
                out_idx = raw.unsqueeze(0).expand(num_experts, -1).contiguous()
            elif raw.ndim == 2 and raw.shape[0] == num_experts:
                out_idx = raw.contiguous()
            else:
                raise ValueError(
                    f"MoE static_outlier_indices[{layer_idx}] must have shape [m] or [{num_experts}, m], "
                    f"got {tuple(raw.shape)}"
                )
            m = out_idx.shape[1]
            if m >= d_exp:
                raise ValueError(f"Outlier count {m} >= d_exp {d_exp}")
            bulk_rows = []
            for e in range(num_experts):
                row_out = torch.unique(out_idx[e], sorted=True)
                if row_out.numel() != m:
                    raise ValueError(f"Duplicate outlier indices in layer {layer_idx} expert {e}")
                mask = torch.ones(d_exp, dtype=torch.bool)
                mask[row_out] = False
                bulk_rows.append(torch.nonzero(mask, as_tuple=False).reshape(-1))
            bulk_idx = torch.stack(bulk_rows, dim=0)
            cached = (out_idx.to(device), bulk_idx.to(device))
            self._bulk_maps[key] = cached
        elif cached[0].device != device:
            cached = (cached[0].to(device), cached[1].to(device))
            self._bulk_maps[key] = cached
        return cached

    def _intervene_dense(
        self,
        layer_idx: int,
        tag: str,
        mlp: nn.Module,
        x_work: torch.Tensor,
    ) -> torch.Tensor:
        """Apply intervention in fp32 to non-BOS dense activations x_work: [M, d_act]."""
        mode = self.config.mode
        p = self.config.p
        m_tok, d_act = x_work.shape
        device = x_work.device

        if mode == "identity":
            if self.config.identity_perturbation != 0.0:
                return x_work + float(self.config.identity_perturbation)
            return x_work

        if mode in ("native_global", "native_per_expert"):
            return _mask_smallest_last_dim(x_work, p, invert=False)

        if mode == "inverted_mask":
            return _mask_smallest_last_dim(x_work, p, invert=True)

        if mode == "wnorm_global":
            norms = self._get_dense_down_norms(layer_idx, tag, mlp, device)
            return _mask_by_score_last_dim(x_work, x_work.abs() * norms, p)

        if mode in ("rot_within", "rot_across"):
            tr = self._get_transform(layer_idx, f"{mode}_{tag}", d_act, device)
            z = tr.forward(x_work)
            z_masked = _mask_smallest_last_dim(z, p, invert=False)
            return tr.inverse(z_masked)

        if mode in ("bulk_native", "bulk_within", "bulk_across"):
            _, bulk_idx = self._get_bulk_map_dense(layer_idx, d_act, device)
            x_bulk = x_work.index_select(-1, bulk_idx)
            if mode == "bulk_native":
                bulk_out = _mask_smallest_last_dim(x_bulk, p, invert=False)
            else:
                tr = self._get_transform(layer_idx, f"{mode}_{tag}", bulk_idx.numel(), device)
                z_bulk = tr.forward(x_bulk)
                z_masked = _mask_smallest_last_dim(z_bulk, p, invert=False)
                bulk_out = tr.inverse(z_masked)
            out = x_work.clone()
            out.index_copy_(-1, bulk_idx, bulk_out)
            return out

        if mode == "rand_energy_matched":
            return self._apply_random_mask(layer_idx, tag, x_work, p)

        if mode == "isotropic_shrink_matched":
            return _apply_isotropic_shrink_matched(x_work, p)

        if mode == "svd_within":
            if p == 0.0:
                return x_work
            s, vh = self._get_dense_svd(layer_idx, tag, mlp, device)
            r = s.shape[0]
            k_zero = int(math.floor(p * d_act))
            k_keep = max(0, d_act - k_zero)
            if k_keep == 0:
                return torch.zeros_like(x_work)
            # Project into row-space singular basis: c = h @ Vh^T ([M, r])
            c = F.linear(x_work, vh)
            if k_keep < r:
                score = (c * s).abs()
                _, idx = torch.topk(score, k=k_keep, dim=-1, largest=True, sorted=False)
                c_masked = torch.zeros_like(c)
                c_masked.scatter_(-1, idx, c.gather(-1, idx))
            else:
                c_masked = c
            return F.linear(c_masked, vh.transpose(0, 1))

        raise ValueError(f"Unhandled dense intervention mode: {mode}")

    def _intervene_moe(
        self,
        layer_idx: int,
        experts: nn.Module,
        x_work: torch.Tensor,
        top_k_idx_work: torch.Tensor,
    ) -> torch.Tensor:
        """Apply intervention in fp32 to non-BOS MoE active_h x_work: [M, K, d_exp]."""
        mode = self.config.mode
        p = self.config.p
        m_tok, k_top, d_exp = x_work.shape
        d_total = k_top * d_exp
        device = x_work.device
        num_experts = int(experts.down_proj.shape[0])

        if mode == "identity":
            if self.config.identity_perturbation != 0.0:
                return x_work + float(self.config.identity_perturbation)
            return x_work

        if mode == "native_global":
            return _mask_smallest_last_dim(x_work.reshape(m_tok, d_total), p, invert=False).reshape(
                m_tok, k_top, d_exp
            )

        if mode == "inverted_mask":
            return _mask_smallest_last_dim(x_work.reshape(m_tok, d_total), p, invert=True).reshape(
                m_tok, k_top, d_exp
            )

        if mode == "native_per_expert":
            return _mask_smallest_last_dim(x_work, p, invert=False)

        if mode == "wnorm_global":
            expert_norms = self._get_moe_down_norms(layer_idx, experts, device)  # [E, d_exp]
            safe_idx = top_k_idx_work.clamp(0, num_experts - 1)
            norms = expert_norms[safe_idx]  # [M, K, d_exp]
            score = (x_work.abs() * norms).reshape(m_tok, d_total)
            return _mask_by_score_last_dim(x_work.reshape(m_tok, d_total), score, p).reshape(
                m_tok, k_top, d_exp
            )

        if mode == "rot_within":
            tr = self._get_transform(layer_idx, "rot_within_moe", d_exp, device)
            z = tr.forward(x_work)  # [M, K, d_exp]
            if self.config.mask_scope == "per_expert":
                z_masked = _mask_smallest_last_dim(z, p, invert=False)
            else:
                z_masked = _mask_smallest_last_dim(
                    z.reshape(m_tok, d_total), p, invert=False
                ).reshape(m_tok, k_top, d_exp)
            return tr.inverse(z_masked)

        if mode == "rot_across":
            tr = self._get_transform(layer_idx, "rot_across_moe", d_total, device)
            z = tr.forward(x_work.reshape(m_tok, d_total))
            z_masked = _mask_smallest_last_dim(z, p, invert=False)
            return tr.inverse(z_masked).reshape(m_tok, k_top, d_exp)

        if mode in ("bulk_native", "bulk_within", "bulk_across"):
            _, bulk_idx_all = self._get_bulk_map_moe(layer_idx, num_experts, d_exp, device)
            safe_idx = top_k_idx_work.clamp(0, num_experts - 1)
            blk_idx = bulk_idx_all[safe_idx]  # [M, K, d_bulk]
            d_bulk = blk_idx.shape[-1]
            x_bulk = x_work.gather(-1, blk_idx)  # [M, K, d_bulk]

            if mode == "bulk_native":
                if self.config.mask_scope == "per_expert":
                    bulk_out = _mask_smallest_last_dim(x_bulk, p, invert=False)
                else:
                    bulk_out = _mask_smallest_last_dim(
                        x_bulk.reshape(m_tok, k_top * d_bulk), p, invert=False
                    ).reshape(m_tok, k_top, d_bulk)
            elif mode == "bulk_within":
                tr = self._get_transform(layer_idx, "bulk_within_moe", d_bulk, device)
                z_bulk = tr.forward(x_bulk)
                if self.config.mask_scope == "per_expert":
                    z_masked = _mask_smallest_last_dim(z_bulk, p, invert=False)
                else:
                    z_masked = _mask_smallest_last_dim(
                        z_bulk.reshape(m_tok, k_top * d_bulk), p, invert=False
                    ).reshape(m_tok, k_top, d_bulk)
                bulk_out = tr.inverse(z_masked)
            else:  # bulk_across
                tr = self._get_transform(layer_idx, "bulk_across_moe", k_top * d_bulk, device)
                z_bulk = tr.forward(x_bulk.reshape(m_tok, k_top * d_bulk))
                z_masked = _mask_smallest_last_dim(z_bulk, p, invert=False)
                bulk_out = tr.inverse(z_masked).reshape(m_tok, k_top, d_bulk)

            out = x_work.clone()
            out.scatter_(-1, blk_idx, bulk_out)
            return out

        if mode == "rand_energy_matched":
            return self._apply_random_mask(
                layer_idx, "moe", x_work.reshape(m_tok, d_total), p
            ).reshape(m_tok, k_top, d_exp)

        if mode == "isotropic_shrink_matched":
            if self.config.mask_scope == "per_expert":
                return _apply_isotropic_shrink_matched(x_work, p)
            return _apply_isotropic_shrink_matched(
                x_work.reshape(m_tok, d_total), p
            ).reshape(m_tok, k_top, d_exp)

        if mode == "svd_within":
            if p == 0.0:
                return x_work
            s_all, vh_all = self._get_moe_svd(layer_idx, experts, device)  # [E, r], [E, r, d_exp]
            r = s_all.shape[1]
            safe_idx = top_k_idx_work.clamp(0, num_experts - 1)
            # Single-sort vectorized expert dispatch (1 GPU->CPU sync instead of E).
            flat_e = safe_idx.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            counts_list = torch.bincount(flat_e, minlength=num_experts)[:num_experts].tolist()
            x_sorted = x_work.reshape(m_tok * k_top, d_exp).index_select(0, order)
            c_sorted = torch.empty((m_tok * k_top, r), device=device, dtype=torch.float32)
            score_sorted = torch.empty((m_tok * k_top, r), device=device, dtype=torch.float32)
            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                c_e = F.linear(x_sorted[offset:end], vh_all[e])  # [cnt, r]
                c_sorted[offset:end] = c_e
                score_sorted[offset:end] = (c_e * s_all[e]).abs()
                offset = end

            c_flat_orig = torch.empty((m_tok * k_top, r), device=device, dtype=torch.float32)
            s_flat_orig = torch.empty((m_tok * k_top, r), device=device, dtype=torch.float32)
            c_flat_orig.index_copy_(0, order, c_sorted)
            s_flat_orig.index_copy_(0, order, score_sorted)
            c = c_flat_orig.view(m_tok, k_top, r)
            score = s_flat_orig.view(m_tok, k_top, r)

            if self.config.mask_scope == "per_expert":
                k_zero = int(math.floor(p * d_exp))
                k_keep = max(0, d_exp - k_zero)
                if k_keep == 0:
                    return torch.zeros_like(x_work)
                if k_keep < r:
                    _, idx = torch.topk(score, k=k_keep, dim=-1, largest=True, sorted=False)
                    c_masked = torch.zeros_like(c)
                    c_masked.scatter_(-1, idx, c.gather(-1, idx))
                else:
                    c_masked = c
            else:
                k_zero = int(math.floor(p * d_total))
                k_keep = max(0, d_total - k_zero)
                if k_keep == 0:
                    return torch.zeros_like(x_work)
                if k_keep < k_top * r:
                    c_flat = c.reshape(m_tok, k_top * r)
                    s_flat = score.reshape(m_tok, k_top * r)
                    _, idx = torch.topk(s_flat, k=k_keep, dim=-1, largest=True, sorted=False)
                    c_masked_flat = torch.zeros_like(c_flat)
                    c_masked_flat.scatter_(-1, idx, c_flat.gather(-1, idx))
                    c_masked = c_masked_flat.reshape(m_tok, k_top, r)
                else:
                    c_masked = c

            c_masked_sorted = c_masked.reshape(m_tok * k_top, r).index_select(0, order)
            out_sorted = torch.empty((m_tok * k_top, d_exp), device=device, dtype=torch.float32)
            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                out_sorted[offset:end] = F.linear(
                    c_masked_sorted[offset:end], vh_all[e].transpose(0, 1)
                )
                offset = end
            out_flat = torch.empty((m_tok * k_top, d_exp), device=device, dtype=torch.float32)
            out_flat.index_copy_(0, order, out_sorted)
            return out_flat.view(m_tok, k_top, d_exp)

        raise ValueError(f"Unhandled MoE intervention mode: {mode}")

    def _apply_random_mask(
        self, layer_idx: int, tag: str, x_flat: torch.Tensor, p: float
    ) -> torch.Tensor:
        m_tok, d = x_flat.shape
        k_zero = int(math.floor(p * d))
        if k_zero <= 0:
            return x_flat
        if k_zero >= d:
            return torch.zeros_like(x_flat)

        step = self._rand_step.get((layer_idx, tag), 0)
        self._rand_step[(layer_idx, tag)] = step + 1
        gen = torch.Generator(device="cpu")
        gen.manual_seed(sha256_seed("rand_mask", layer_idx, tag, self.config.seed, step))
        scores = torch.rand((m_tok, d), generator=gen, dtype=torch.float32).to(x_flat.device)
        k_keep = d - k_zero
        _, keep_idx = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False)
        keep_mask = torch.zeros((m_tok, d), device=x_flat.device, dtype=torch.bool)
        keep_mask.scatter_(-1, keep_idx, True)

        if not self.config.rand_match_energy:
            return torch.where(keep_mask, x_flat, torch.zeros_like(x_flat))

        # Energy-matched soft control: scale dropped random coordinates so dropped h^2 matches native tail.
        native_out = _mask_smallest_last_dim(x_flat, p, invert=False)
        nat_drop_e = ((x_flat - native_out) ** 2).sum(dim=-1, keepdim=True)
        rand_drop = torch.where(keep_mask, torch.zeros_like(x_flat), x_flat)
        rand_drop_e = (rand_drop ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        scale = torch.sqrt((nat_drop_e / rand_drop_e).clamp(0.0, 1.0))
        return x_flat - scale * rand_drop

    def _non_bos_slice_info(
        self, n_tokens: int, seq_len_hint: int | None
    ) -> tuple[bool, int, int]:
        """Return (all_tokens, batch_size, seq_len) with zero GPU->CPU syncs."""
        if self.config.include_bos:
            return True, 1, n_tokens
        seq_len = self._seq_len if self._explicit_seq_len else (seq_len_hint or self._seq_len)
        if seq_len is None:
            raise RuntimeError(
                "include_bos=False requires sequence length T to exclude BOS positions "
                "(token_idx % T == 0). Call controller.set_seq_len(T) before forward()."
            )
        if n_tokens % seq_len != 0:
            raise RuntimeError(
                f"Flattened token count N={n_tokens} is not divisible by seq_len={seq_len}"
            )
        return False, n_tokens // seq_len, seq_len

    @staticmethod
    def _select_non_bos(
        x: torch.Tensor, all_tokens: bool, batch_size: int, seq_len: int
    ) -> torch.Tensor:
        if all_tokens:
            return x
        return x.reshape(batch_size, seq_len, *x.shape[1:])[:, 1:].reshape(
            batch_size * (seq_len - 1), *x.shape[1:]
        )

    @staticmethod
    def _scatter_non_bos(
        base: torch.Tensor, mod_work: torch.Tensor, all_tokens: bool, batch_size: int, seq_len: int
    ) -> torch.Tensor:
        if all_tokens:
            return mod_work
        out = base.clone(memory_format=torch.contiguous_format)
        out.view(batch_size, seq_len, *base.shape[1:])[:, 1:] = mod_work.reshape(
            batch_size, seq_len - 1, *base.shape[1:]
        )
        return out

    def _wrap_dense_mlp(self, target: LayerTarget, mlp: nn.Module, tag: str) -> None:
        orig_forward = mlp.forward
        self._saved_forwards.append((mlp, orig_forward))
        layer_idx = target.layer_idx
        should_intervene = (layer_idx in self._active_layer_set) and (
            (tag == "dense" and self.config.branch in ("dense", "both"))
            or (tag == "shared" and self.config.shared_expert_mode == "include_shared")
        )
        is_pure_identity = (not should_intervene) or (
            self.config.mode == "identity" and self.config.identity_perturbation == 0.0
        )

        def wrapped_forward(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            seq_hint = orig_shape[1] if x.ndim == 3 else None
            x_2d = x.reshape(-1, orig_shape[-1])
            n_tok = x_2d.shape[0]
            all_tokens, b_sz, seq_len = self._non_bos_slice_info(n_tok, seq_len_hint=seq_hint)
            has_non_bos = (n_tok > 0) and (all_tokens or seq_len > 1)
            collect_this = self.config.collect_stats and has_non_bos

            if (is_pure_identity or (not has_non_bos)) and (not collect_this):
                return orig_forward(x)

            gate = mlp.gate_proj(x_2d)
            up = mlp.up_proj(x_2d)
            h_base = mlp.act_fn(gate) * up
            down_w_dtype = mlp.down_proj.weight.dtype

            if is_pure_identity or (not has_non_bos):
                out_2d = mlp.down_proj(h_base.to(down_w_dtype))
                if collect_this:
                    active_h = h_base.float()
                    x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
                    dx_work = self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                    acc = self.stats[(layer_idx, tag)]
                    norms = self._get_dense_down_norms(layer_idx, tag, mlp, x.device)
                    w_norms = x_work.abs() * norms
                    acc.update(
                        active_h=x_work,
                        modified_h=x_work,
                        dx_out=dx_work,
                        write_norms=w_norms,
                    )
                return out_2d.reshape(orig_shape)

            active_h = h_base.float()
            x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
            mod_work = self._intervene_dense(layer_idx, tag, mlp, x_work)
            modified_h = (
                active_h
                if mod_work is x_work
                else self._scatter_non_bos(active_h, mod_work, all_tokens, b_sz, seq_len)
            )
            # Cast modified_h cleanly to weight dtype: lossless for unmodified bf16/fp16/fp32.
            out_2d = mlp.down_proj(modified_h.to(down_w_dtype))

            if collect_this:
                acc = self.stats[(layer_idx, tag)]
                norms = self._get_dense_down_norms(layer_idx, tag, mlp, x.device)
                w_norms = x_work.abs() * norms
                dx_work = self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                acc.update(
                    active_h=x_work,
                    modified_h=mod_work,
                    dx_out=dx_work,
                    write_norms=w_norms,
                )

            return out_2d.reshape(orig_shape)

        mlp.forward = wrapped_forward

    def _wrap_moe_experts(self, target: LayerTarget, experts: nn.Module) -> None:
        orig_forward = experts.forward
        self._saved_forwards.append((experts, orig_forward))
        layer_idx = target.layer_idx
        should_intervene = (layer_idx in self._active_layer_set) and (
            self.config.branch in ("moe", "both")
        )
        is_pure_identity = (not should_intervene) or (
            self.config.mode == "identity" and self.config.identity_perturbation == 0.0
        )

        def wrapped_forward(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            n_tok, d_model = hidden_states.shape
            k_top = top_k_index.shape[1]
            num_experts = int(experts.down_proj.shape[0])
            d_exp = int(experts.down_proj.shape[2])
            device = hidden_states.device
            out_dtype = hidden_states.dtype

            if n_tok == 0:
                return torch.zeros_like(hidden_states)

            all_tokens, b_sz, seq_len = self._non_bos_slice_info(n_tok, seq_len_hint=None)
            has_non_bos = all_tokens or (seq_len > 1)
            collect_this = self.config.collect_stats and has_non_bos

            # Exact zero-overhead passthrough when this MoE branch is untouched and no stats
            # are requested (avoids grouped_mm vs F.linear bf16 drift on parallel branches).
            if (is_pure_identity or (not has_non_bos)) and (not collect_this):
                return orig_forward(hidden_states, top_k_index, top_k_weights)

            # Single-sort vectorized expert dispatch (zero one_hot, zero torch.where,
            # 1 GPU->CPU sync per layer). Transposing [N, K] -> [K, N] preserves HF's exact
            # (top_k_pos, token_idx) row order inside each expert for bit-for-bit parity.
            flat_e = top_k_index.transpose(0, 1).contiguous().reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            counts_list = torch.bincount(flat_e, minlength=num_experts)[:num_experts].tolist()
            total_valid = sum(counts_list)
            order_valid = order if total_valid == n_tok * k_top else order[:total_valid]
            all_top_k_pos = torch.div(order_valid, n_tok, rounding_mode="floor")
            all_token_idx = order_valid - all_top_k_pos * n_tok
            flat_slot_idx = all_token_idx * k_top + all_top_k_pos
            all_hidden = hidden_states.index_select(0, all_token_idx)
            all_g_w = (
                top_k_weights.transpose(0, 1)
                .contiguous()
                .reshape(-1)
                .index_select(0, order_valid)
                .unsqueeze(-1)
            )

            # Fast zero-delta single-loop path: accumulates directly in out_dtype, matching
            # HF experts.forward bit-for-bit (0.000000 nats G_IDENT in fp32 and bf16).
            if is_pure_identity or (not has_non_bos):
                final_out = torch.zeros_like(hidden_states)
                h_base_sorted: torch.Tensor | None = None
                offset = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    end = offset + cnt
                    token_idx = all_token_idx[offset:end]
                    current_state = all_hidden[offset:end]
                    gate, up = F.linear(current_state, experts.gate_up_proj[e]).chunk(2, dim=-1)
                    h_base = experts.act_fn(gate) * up
                    g_w = all_g_w[offset:end]
                    if collect_this:
                        if h_base_sorted is None:
                            h_base_sorted = torch.empty(
                                (total_valid, d_exp), device=device, dtype=h_base.dtype
                            )
                        h_base_sorted[offset:end] = h_base
                    contrib = (F.linear(h_base, experts.down_proj[e]) * g_w).to(out_dtype)
                    final_out.index_add_(0, token_idx, contrib)
                    offset = end

                if collect_this:
                    if total_valid == n_tok * k_top:
                        active_flat = torch.empty(
                            (n_tok * k_top, d_exp), device=device, dtype=torch.float32
                        )
                    else:
                        active_flat = torch.zeros(
                            (n_tok * k_top, d_exp), device=device, dtype=torch.float32
                        )
                    if h_base_sorted is not None:
                        active_flat.index_copy_(0, flat_slot_idx, h_base_sorted.float() * all_g_w.float())
                    active_h = active_flat.view(n_tok, k_top, d_exp)
                    x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
                    tk_work = self._select_non_bos(top_k_index, all_tokens, b_sz, seq_len)
                    dx_work = self._select_non_bos(final_out, all_tokens, b_sz, seq_len)
                    acc = self.stats[(layer_idx, "moe")]
                    expert_norms = self._get_moe_down_norms(layer_idx, experts, device)
                    safe_idx = tk_work.clamp(0, num_experts - 1)
                    w_norms = x_work.abs() * expert_norms[safe_idx]
                    acc.update(
                        active_h=x_work,
                        modified_h=x_work,
                        dx_out=dx_work,
                        write_norms=w_norms,
                        top_k_index=tk_work,
                    )
                return final_out

            # Step 1: Gather active expert pre-down_proj activations [N, K, d_exp] in fp32
            # weighted by top_k_weights, keeping contiguous sorted h_base for exact bf16 parity.
            h_base_sorted = None
            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                current_state = all_hidden[offset:end]
                gate, up = F.linear(current_state, experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_base = experts.act_fn(gate) * up
                if h_base_sorted is None:
                    h_base_sorted = torch.empty((total_valid, d_exp), device=device, dtype=h_base.dtype)
                h_base_sorted[offset:end] = h_base
                offset = end

            if total_valid == n_tok * k_top:
                active_flat = torch.empty((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
            else:
                active_flat = torch.zeros((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
            if h_base_sorted is not None:
                active_flat.index_copy_(0, flat_slot_idx, h_base_sorted.float() * all_g_w.float())
            active_h = active_flat.view(n_tok, k_top, d_exp)

            # Step 2: Apply chosen fp32 intervention on non-BOS tokens.
            x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
            tk_work = self._select_non_bos(top_k_index, all_tokens, b_sz, seq_len)
            mod_work = self._intervene_moe(
                layer_idx=layer_idx,
                experts=experts,
                x_work=x_work,
                top_k_idx_work=tk_work,
            )
            modified_h = (
                active_h
                if mod_work is x_work
                else self._scatter_non_bos(active_h, mod_work, all_tokens, b_sz, seq_len)
            )

            # Step 3: Project back through down_proj[e] with exact out_dtype parity.
            # base_out = (F.linear(h_base, down_w) * g_w).to(out_dtype) matches HF experts.forward
            # bit-for-bit; for bf16/fp16, (base_out.float() + delta_out.float()).to(out_dtype)
            # rounds ~1e-7 rot(p=0) noise right back to base_out while accurately applying p > 0 masks.
            final_out = torch.zeros_like(hidden_states)
            down_dtype = experts.down_proj.dtype

            if mod_work is x_work:
                if h_base_sorted is not None:
                    offset = 0
                    for e, cnt in enumerate(counts_list):
                        if cnt == 0:
                            continue
                        end = offset + cnt
                        token_idx = all_token_idx[offset:end]
                        contrib = (
                            F.linear(h_base_sorted[offset:end], experts.down_proj[e])
                            * all_g_w[offset:end]
                        ).to(out_dtype)
                        final_out.index_add_(0, token_idx, contrib)
                        offset = end
            elif down_dtype == torch.float32:
                mod_sorted = modified_h.reshape(n_tok * k_top, d_exp).index_select(0, flat_slot_idx)
                offset = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    end = offset + cnt
                    token_idx = all_token_idx[offset:end]
                    contrib = F.linear(mod_sorted[offset:end], experts.down_proj[e]).to(out_dtype)
                    final_out.index_add_(0, token_idx, contrib)
                    offset = end
            else:
                delta_h = modified_h - active_h
                delta_sorted = delta_h.reshape(n_tok * k_top, d_exp).index_select(0, flat_slot_idx)
                if h_base_sorted is not None:
                    offset = 0
                    for e, cnt in enumerate(counts_list):
                        if cnt == 0:
                            continue
                        end = offset + cnt
                        token_idx = all_token_idx[offset:end]
                        down_w = experts.down_proj[e]
                        base_out = (F.linear(h_base_sorted[offset:end], down_w) * all_g_w[offset:end]).to(
                            out_dtype
                        )
                        delta_out = F.linear(delta_sorted[offset:end].to(down_dtype), down_w)
                        contrib = (base_out.float() + delta_out.float()).to(out_dtype)
                        final_out.index_add_(0, token_idx, contrib)
                        offset = end

            if collect_this:
                acc = self.stats[(layer_idx, "moe")]
                expert_norms = self._get_moe_down_norms(layer_idx, experts, device)
                safe_idx = tk_work.clamp(0, num_experts - 1)
                w_norms = x_work.abs() * expert_norms[safe_idx]
                dx_work = self._select_non_bos(final_out, all_tokens, b_sz, seq_len)
                acc.update(
                    active_h=x_work,
                    modified_h=mod_work,
                    dx_out=dx_work,
                    write_norms=w_norms,
                    top_k_index=tk_work,
                )

            return final_out

        experts.forward = wrapped_forward

    def _register_parallel_branch_hooks(self, target: LayerTarget) -> None:
        """Attach C3 post_feedforward_layernorm_{1,2} norm-logging and shrinkage hooks."""
        layer_idx = target.layer_idx
        alphas = self.config.branch_shrink_alpha or {}
        in_band = layer_idx in self._active_layer_set

        def _make_norm_hook(which: str, alpha: float) -> Callable[..., Any]:
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                orig_shape = out.shape
                seq_hint = orig_shape[1] if out.ndim == 3 else None
                out_2d = out.reshape(-1, orig_shape[-1])
                n_tok = out_2d.shape[0]
                all_tokens, b_sz, seq_len = self._non_bos_slice_info(n_tok, seq_len_hint=seq_hint)
                has_non_bos = (n_tok > 0) and (all_tokens or seq_len > 1)

                if self.config.collect_stats and has_non_bos:
                    acc_key = (layer_idx, "dense") if which == "dense" else (layer_idx, "moe")
                    if acc_key in self.stats:
                        self.stats[acc_key].update_branch_norm(
                            which, self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                        )

                if in_band and alpha != 0.0 and has_non_bos:
                    scale_factor = 1.0 - float(alpha)
                    if all_tokens:
                        return (out_2d.float() * scale_factor).to(out.dtype).reshape(orig_shape)
                    scaled = out_2d.float()
                    scaled_view = scaled.view(b_sz, seq_len, orig_shape[-1])
                    scaled_view[:, 1:].mul_(scale_factor)
                    return scaled.to(out.dtype).reshape(orig_shape)
                return out

            return _hook

        if target.norm1 is not None:
            h1 = target.norm1.register_forward_hook(
                _make_norm_hook("dense", float(alphas.get("dense", 0.0)))
            )
            self._hook_handles.append(h1)
        if target.norm2 is not None:
            h2 = target.norm2.register_forward_hook(
                _make_norm_hook("moe", float(alphas.get("moe", 0.0)))
            )
            self._hook_handles.append(h2)

    def _register_seq_len_sniffer(self, target: LayerTarget) -> None:
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self._explicit_seq_len:
                return
            hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                self._seq_len = int(hs.shape[1])

        handle = target.layer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        self._hook_handles.append(handle)

    def attach(self) -> "ScaleRegimeHookController":
        if self._attached:
            raise RuntimeError("ScaleRegimeHookController is already attached")
        for target in self.targets:
            self._register_seq_len_sniffer(target)
            if target.dense_mlp is not None:
                self._wrap_dense_mlp(target, target.dense_mlp, tag="dense")
            if target.experts is not None:
                self._wrap_moe_experts(target, target.experts)
            if target.shared_expert is not None:
                self._wrap_dense_mlp(target, target.shared_expert, tag="shared")
            if target.kind == "parallel_dense_moe":
                self._register_parallel_branch_hooks(target)
        self._attached = True
        return self

    def remove(self) -> None:
        for mod, orig_fwd in reversed(self._saved_forwards):
            mod.forward = orig_fwd
        self._saved_forwards.clear()
        for handle in reversed(self._hook_handles):
            handle.remove()
        self._hook_handles.clear()
        self._attached = False

    def __enter__(self) -> "ScaleRegimeHookController":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()

    def get_static_outlier_indices(self, m: int = 16, branch: str = "auto") -> dict[int, torch.Tensor]:
        """Extract top-m corpus-mean-energy neuron indices per layer for bulk rotation."""
        out: dict[int, torch.Tensor] = {}
        for t in self.targets:
            if branch == "auto":
                key = (t.layer_idx, "moe") if t.experts is not None else (t.layer_idx, "dense")
            else:
                key = (t.layer_idx, branch)
            if key in self.stats and self.stats[key].corpus_neuron_energy is not None:
                out[t.layer_idx] = self.stats[key].get_static_outlier_indices(m=m)
        if not out:
            raise RuntimeError("No corpus neuron energy recorded; run with collect_stats=True first")
        return out

    def finalize_stats(self) -> dict[str, Any]:
        """Return per-layer and aggregated statistics across all hooked modules."""
        per_layer: dict[str, dict[str, Any]] = {}
        for (layer_idx, tag), acc in sorted(self.stats.items()):
            per_layer[f"L{layer_idx}_{tag}"] = acc.finalize()

        def _mean_field(field_name: str, tag_filter: str | None = None) -> float | None:
            vals = [
                v[field_name]
                for k, v in per_layer.items()
                if (tag_filter is None or k.endswith(f"_{tag_filter}"))
                and v.get("n_tokens", 0) > 0
                and v.get(field_name) is not None
            ]
            return float(sum(vals) / len(vals)) if vals else None

        summary = {
            "mean_eta_nat": _mean_field("eta_nat"),
            "mean_n_eff": _mean_field("n_eff"),
            "mean_excess_kurtosis": _mean_field("excess_kurtosis"),
            "mean_gini_write_norm": _mean_field("gini_write_norm"),
            "mean_dyn_top16_energy_share": _mean_field("dyn_top16_energy_share"),
            "mean_static_top16_energy_share": _mean_field("static_top16_energy_share"),
            "mean_r_eff": _mean_field("r_eff"),
            "mean_r_eff_over_d_model": _mean_field("r_eff_over_d_model"),
            "mean_h_route": _mean_field("h_route_mean", tag_filter="moe"),
            "mean_h1_norm_sq": _mean_field("mean_h1_norm_sq", tag_filter="dense"),
            "mean_h2_norm_sq": _mean_field("mean_h2_norm_sq", tag_filter="moe"),
        }
        return {"summary": summary, "per_layer": per_layer}
