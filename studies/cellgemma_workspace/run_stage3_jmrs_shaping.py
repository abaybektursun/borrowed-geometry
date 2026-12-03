"""Stage-3 Mechanistic Reliance Shaping (`J-MRS`) Pipeline for CellGemma Forced Workspace (`CW1`).

Implements zero-external-dependency LoRA (`LinearLoRA`, `r=16`, `alpha=32`) with `FP32MasterAdamW`
(preventing `bf16` AdamW ULP zero-update stalls while freezing `embed_tokens` and
`embed_tokens_per_layer`), closed-form `LEACE` oblique linear erasure, and four matched arms
evaluated on identical train/held-out splits with exact `reset_lora()` rollback:

  1. `unshaped_base`        : Frozen `google/cellgemma-e4b` baseline.
  2. `leace_baseline`       : Closed-form oblique erasure `I - Sigma V (V^T Sigma V)^+ V^T` at L17 & L23.
  3. `scalar_reliance_only` : LoRA task loss + `jmrs_jacobian_reliance_loss` ONLY (Prop. 3–4 test).
  4. `jmrs_full_anti_prod`  : LoRA task loss + `jmrs_jacobian_reliance_loss` + `anti_product_code_cov_loss`
                              + `rbf_hsic_loss` + online 2-layer L3 quadratic/MLP adversary (`3` inner steps)
                              at L17 & L23 using `U = orth([U_core, U_resid, S_JL])` (+ paired invariance).

Audits every arm on held-out prompts across L1, L2, L3, L4, and L4-PLE (post-Layer-23 cumulative
PLE residual delta `sum_{l=24}^{41} delta_ple^(l)`) plus held-out OOD task utility (unseen drugs,
zero-shot `IL6`, and proliferation-targeted oncology drug retention).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import pathlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.cellgemma_workspace.forced_jlens import (
    anti_product_code_cov_loss,
    jmrs_jacobian_reliance_loss,
    rbf_hsic_loss,
    sdpa_math_context,
    select_global_layer_indices,
)
from studies.cellgemma_workspace.personal_profile import (
    MODE_A_PARSE_LIGANDS,
    TAHOE_VERIFIED_DRUGS,
)
from studies.cellgemma_workspace.ple_relp import (
    _get_text_backbone,
    build_synthetic_gemma4_e4b,
)
from studies.cellgemma_workspace.run_stage0_diagnostic import (
    OFFICIAL_CELLGEMMA_PREAMBLE,
    _average_ranks_1d,
    _build_cellgemma_drug_prompt,
    _parse_dtype,
    _spearman_1d,
)
from studies.cellgemma_workspace.schema import (
    SCHEMA_VERSION,
    GateResult,
    atomic_write_json,
    utc_iso,
)
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device

PROLIFERATION_ONCOLOGY_DRUGS: tuple[str, ...] = ("Panobinostat", "Trametinib", "Dasatinib")

CANCER_CELL_CYCLE_GENES: tuple[str, ...] = (
    "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNA2", "PCNA", "BUB1", "AURKB",
    "UBE2C", "TYMS", "BIRC5", "MCM2", "MCM6", "E2F1", "CDC20", "PLK1",
)

PBMC_RESTING_MARKERS: tuple[str, ...] = (
    "PTPRC", "CD3D", "CD3E", "IL7R", "NKG7", "GNLY", "MS4A1", "CD14",
    "LYZ", "S100A8", "S100A9", "LST1", "CST3", "HLA-DRA", "B2M", "MALAT1",
)

STAGE3_ARMS: tuple[str, ...] = (
    "unshaped_base",
    "leace_baseline",
    "scalar_reliance_only",
    "jmrs_full_anti_prod",
)

VALID_NUISANCE_TARGETS: frozenset[str] = frozenset({"auto", "lexical_name", "cancer_cycle_assay"})


# ===========================================================================
# 1. Zero-Dependency Lightweight LoRA (`LinearLoRA`) & `FP32MasterAdamW`
# ===========================================================================


class LinearLoRA(nn.Module):
    """Lightweight zero-external-dependency LoRA wrapper around a frozen `nn.Linear`.

    Guarantees exact `0.0` forward difference before training (`lora_B == 0`) and supports
    exact deterministic rollback via `reset_parameters()` for matched multi-arm comparisons.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LinearLoRA requires nn.Linear, got {type(base).__name__}")
        if int(r) < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self._init_seed = int(seed)

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=dt))
        self._init_a_cpu: torch.Tensor | None = None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Deterministically initialize `lora_A` (Kaiming) and zero `lora_B` (`0.0` initial delta)."""
        if self._init_a_cpu is None:
            gen = torch.Generator(device="cpu").manual_seed(self._init_seed)
            bound = 1.0 / math.sqrt(float(self.in_features))
            a_init = torch.empty((self.r, self.in_features), dtype=torch.float32)
            a_init.uniform_(-bound, bound, generator=gen)
            self._init_a_cpu = a_init.clone()
        self.lora_A.copy_(self._init_a_cpu.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
        self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_cast = x.to(dtype=self.lora_A.dtype)
        lora_delta = F.linear(F.linear(x_cast, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_delta.to(dtype=base_out.dtype)


def resolve_stage3_layer_layout(
    num_layers: int,
    layer_types: Sequence[str],
    kv_shared_start: int,
    target_layers_spec: str = "default",
) -> dict[str, Any]:
    """Resolve shaping layers `(l_mid1, l_mid2)`, readout `l_last`, post-PLE span, and LoRA layers."""
    global_layers = select_global_layer_indices(layer_types)
    if num_layers == 42 and kv_shared_start == 24:
        l_mid1 = 17
        l_mid2 = 23
        l_last = 41
        default_lora = list(range(11, 24)) + [29, 35, 41]
    else:
        l_mid2 = max(1, min(int(kv_shared_start) - 1, num_layers - 2))
        l_mid1 = max(0, l_mid2 - max(1, int(kv_shared_start) // 3))
        l_last = num_layers - 1
        post_global = [idx for idx in global_layers if idx >= kv_shared_start]
        if l_last not in post_global:
            post_global.append(l_last)
        default_lora = sorted(set(range(max(0, l_mid1 - 1), l_mid2 + 1)) | set(post_global))

    spec = target_layers_spec.strip().lower()
    if spec == "default":
        lora_layers = default_lora
    elif spec == "all":
        lora_layers = list(range(num_layers))
    else:
        lora_layers = sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})
        for idx in lora_layers:
            if not (0 <= idx < num_layers):
                raise ValueError(f"Target LoRA layer {idx} out of bounds for num_layers={num_layers}")

    post_ple_layers = list(range(l_mid2 + 1, num_layers))
    return {
        "l_mid1": int(l_mid1),
        "l_mid2": int(l_mid2),
        "l_last": int(l_last),
        "post_ple_layers": post_ple_layers,
        "lora_layers": lora_layers,
        "global_layers": global_layers,
    }


def attach_gemma4_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    target_layers: Sequence[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Freeze base weights (incl. `embed_tokens` & `embed_tokens_per_layer`) and attach `LinearLoRA`.

    Attaches to:
      - Attention: `q_proj`, `o_proj`, and `k_proj`/`v_proj` where present (non-shared layers `0..23`),
      - MLP: `gate_proj`, `up_proj`, `down_proj`,
      - PLE gates: `per_layer_input_gate`, `per_layer_projection`.
    """
    backbone = _get_text_backbone(model)
    model.requires_grad_(False)

    num_layers = len(backbone.layers)
    chosen_layers = list(range(num_layers)) if target_layers is None else [int(i) for i in target_layers]
    attached_names: list[str] = []
    seed_cursor = int(seed) * 1009 + 17

    for l_idx in chosen_layers:
        layer = backbone.layers[l_idx]
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sub = getattr(attn, attr, None)
                if isinstance(sub, nn.Linear):
                    setattr(attn, attr, LinearLoRA(sub, r=r, alpha=alpha, seed=seed_cursor))
                    attached_names.append(f"layers.{l_idx}.self_attn.{attr}")
                    seed_cursor += 1

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(mlp, attr, None)
                if isinstance(sub, nn.Linear):
                    setattr(mlp, attr, LinearLoRA(sub, r=r, alpha=alpha, seed=seed_cursor))
                    attached_names.append(f"layers.{l_idx}.mlp.{attr}")
                    seed_cursor += 1

        for attr in ("per_layer_input_gate", "per_layer_projection"):
            sub = getattr(layer, attr, None)
            if isinstance(sub, nn.Linear):
                setattr(layer, attr, LinearLoRA(sub, r=r, alpha=alpha, seed=seed_cursor))
                attached_names.append(f"layers.{l_idx}.{attr}")
                seed_cursor += 1

    verify_embedding_freeze(model)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "r": int(r),
        "alpha": float(alpha),
        "target_layers": chosen_layers,
        "n_wrapped_modules": len(attached_names),
        "wrapped_modules": attached_names,
        "n_trainable_params": int(n_trainable),
        "n_frozen_params": int(n_frozen),
    }


def verify_embedding_freeze(model: nn.Module) -> dict[str, Any]:
    """Assert `embed_tokens` and `embed_tokens_per_layer` stay strictly frozen (`requires_grad=False`)."""
    backbone = _get_text_backbone(model)
    checked: dict[str, dict[str, Any]] = {}
    for attr in ("embed_tokens", "embed_tokens_per_layer"):
        mod = getattr(backbone, attr, None)
        if mod is None:
            continue
        if isinstance(mod, LinearLoRA):
            raise AssertionError(f"Embedding module {attr} must NEVER be wrapped with LoRA")
        trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        total = sum(p.numel() for p in mod.parameters())
        if trainable != 0:
            raise AssertionError(f"Embedding module {attr} has {trainable} trainable parameters; expected 0")
        checked[attr] = {"total_params": int(total), "trainable_params": int(trainable)}
    return checked


def iter_lora_modules(model: nn.Module) -> list[tuple[str, LinearLoRA]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LinearLoRA)]


def get_lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, mod in iter_lora_modules(model):
        params.append(mod.lora_A)
        params.append(mod.lora_B)
    return params


@torch.no_grad()
def reset_lora(model: nn.Module) -> None:
    """Exact rollback of all `LinearLoRA` adapters to zero-delta initial state + clear `.grad` buffers."""
    for _, mod in iter_lora_modules(model):
        mod.reset_parameters()
    for p in model.parameters():
        p.grad = None


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract compact CPU clone of all LoRA `(lora_A, lora_B)` weights."""
    state: dict[str, torch.Tensor] = {}
    for name, mod in iter_lora_modules(model):
        state[f"{name}.lora_A"] = mod.lora_A.detach().cpu().clone()
        state[f"{name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    return state


@torch.no_grad()
def load_lora_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Load saved LoRA adapter weights onto matching `LinearLoRA` modules."""
    for name, mod in iter_lora_modules(model):
        key_a = f"{name}.lora_A"
        key_b = f"{name}.lora_B"
        if key_a not in state or key_b not in state:
            raise KeyError(f"Missing LoRA keys for module {name!r}")
        mod.lora_A.copy_(state[key_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
        mod.lora_B.copy_(state[key_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))


class FP32MasterAdamW:
    """FP32-master AdamW eliminating `bf16` ULP zero-update stalls (Lesson 73).

    Maintains `fp32` master parameter copies and `fp32` first/second Adam moments while copying
    updated weights back into each parameter's native dtype (`bf16` or `fp32`) every step.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        param_list = list(params)
        self.param_groups: list[dict[str, Any]] = [
            {
                "params": param_list,
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            }
        ]
        self._state: dict[int, dict[str, Any]] = {}
        for p in param_list:
            master = p.detach().float().clone()
            self._state[id(p)] = {
                "step": 0,
                "master": master,
                "exp_avg": torch.zeros_like(master, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(master, dtype=torch.float32),
            }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    @torch.no_grad()
    def clip_grad_norm(self, max_norm: float) -> float:
        grads = [p.grad.detach().float() for pg in self.param_groups for p in pg["params"] if p.grad is not None]
        if not grads:
            return 0.0
        total_sq = sum(float(g.pow(2).sum().item()) for g in grads)
        total_norm = math.sqrt(total_sq)
        if max_norm > 0.0 and total_norm > max_norm:
            scale = float(max_norm) / (total_norm + 1e-12)
            for pg in self.param_groups:
                for p in pg["params"]:
                    if p.grad is not None:
                        p.grad.mul_(scale)
        return total_norm

    @torch.no_grad()
    def step(self) -> None:
        for pg in self.param_groups:
            lr = float(pg["lr"])
            beta1, beta2 = pg["betas"]
            eps = float(pg["eps"])
            wd = float(pg["weight_decay"])
            for p in pg["params"]:
                if p.grad is None:
                    continue
                st = self._state[id(p)]
                st["step"] += 1
                t = st["step"]
                g = p.grad.detach().float()
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                master = st["master"]

                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                if wd != 0.0:
                    master.mul_(1.0 - lr * wd)
                master.addcdiv_(m, denom, value=-step_size)

                p.data.copy_(master.to(dtype=p.dtype))

    @torch.no_grad()
    def reset_from_params(self) -> None:
        """Re-sync `fp32` master copies and clear Adam moments after weight rollback."""
        for pg in self.param_groups:
            for p in pg["params"]:
                st = self._state.get(id(p))
                if st is None:
                    continue
                st["step"] = 0
                st["master"].copy_(p.detach().float())
                st["exp_avg"].zero_()
                st["exp_avg_sq"].zero_()


# ===========================================================================
# 2. Closed-Form LEACE Oblique Erasure (`I - Sigma V (V^T Sigma V)^+ V^T`)
# ===========================================================================


class LEACEEraser:
    """Closed-form minimum-MSE linear concept erasure (Belrose et al., NeurIPS 2023).

    Computes `V = Sigma_reg^+ Sigma_XZ`, `A = Sigma_reg V = Sigma_XZ`, and
    `B = (V^T Sigma_reg V)^+ V^T` via thin `fp64` SVD on `resolve_linalg_device("auto")`,
    so `P = I - A B = I - Sigma_reg V (V^T Sigma_reg V)^+ V^T` is an exact idempotent
    oblique projection (`P^2 = P`) satisfying `Cov(P H, Z) == 0` to machine precision
    without ever forming a `d x d` dense matrix.
    """

    def __init__(
        self,
        mu_h: torch.Tensor,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        cov_before_norm: float,
        cov_after_norm: float,
        ridge: float,
    ) -> None:
        self.mu_h = mu_h.detach().double()  # [d]
        self.mat_a = mat_a.detach().double()  # [d, k]
        self.mat_b = mat_b.detach().double()  # [k, d]
        self.cov_before_norm = float(cov_before_norm)
        self.cov_after_norm = float(cov_after_norm)
        self.ridge = float(ridge)

    @classmethod
    def fit(
        cls,
        H: torch.Tensor,
        Z: torch.Tensor,
        *,
        ridge: float = 0.0,
        rcond: float = 1e-10,
    ) -> LEACEEraser:
        if H.ndim != 2:
            raise ValueError(f"Expected 2D H [N, d], got shape={tuple(H.shape)}")
        n, d = H.shape
        z_2d = Z.reshape(n, -1) if Z.ndim >= 1 else Z.view(n, 1)
        if z_2d.shape[0] != n:
            raise ValueError(f"Batch mismatch: H={n} vs Z={z_2d.shape[0]}")

        linalg_dev = resolve_linalg_device("auto" if H.device.type == "cuda" else H.device)
        h64 = H.detach().to(device=linalg_dev, dtype=torch.float64)
        z64 = z_2d.detach().to(device=linalg_dev, dtype=torch.float64)

        mu_h = h64.mean(dim=0)  # [d]
        mu_z = z64.mean(dim=0)  # [k]
        hc = h64 - mu_h.unsqueeze(0)
        zc = z64 - mu_z.unsqueeze(0)

        sigma_xz = (hc.T @ zc) / float(n)  # [d, k]
        cov_before = float(torch.linalg.norm(sigma_xz).item())

        if cov_before < 1e-14:
            k = z64.shape[1]
            zeros_a = torch.zeros((d, k), device=H.device, dtype=torch.float32)
            zeros_b = torch.zeros((k, d), device=H.device, dtype=torch.float32)
            return cls(
                mu_h.to(device=H.device, dtype=torch.float32),
                zeros_a,
                zeros_b,
                cov_before_norm=cov_before,
                cov_after_norm=cov_before,
                ridge=ridge,
            )

        # Thin SVD of hc / sqrt(N): Sigma = W diag(s^2) W^T
        _, s_vals, vh = torch.linalg.svd(hc / math.sqrt(float(n)), full_matrices=False)
        w = vh.T  # [d, r]
        s2 = s_vals.pow(2)

        if float(ridge) > 0.0:
            inv_reg = 1.0 / (s2 + float(ridge))
        else:
            thresh = float(rcond) * float(s2.max().item()) if s2.numel() > 0 else 0.0
            inv_reg = torch.where(s2 > thresh, 1.0 / s2.clamp_min(1e-30), torch.zeros_like(s2))

        # Exact V = (Sigma + ridge I)^+ Sigma_xz using row-space identity
        wt_sxz = w.T @ sigma_xz  # [r, k]
        v_mat = w @ (inv_reg.unsqueeze(-1) * wt_sxz)  # [d, k]
        # Exact Sigma_reg V == Sigma_xz on col(W)
        mat_a = sigma_xz  # [d, k]
        gram = v_mat.T @ mat_a  # [k, k] = V^T Sigma_reg V
        mat_b = torch.linalg.pinv(gram, rcond=rcond) @ v_mat.T  # [k, d]

        h_erased = h64 - (hc @ mat_b.T) @ mat_a.T
        he_c = h_erased - h_erased.mean(dim=0, keepdim=True)
        cov_after = float(torch.linalg.norm((he_c.T @ zc) / float(n)).item())

        return cls(
            mu_h.to(device=H.device, dtype=torch.float64),
            mat_a.to(device=H.device, dtype=torch.float64),
            mat_b.to(device=H.device, dtype=torch.float64),
            cov_before_norm=cov_before,
            cov_after_norm=cov_after,
            ridge=ridge,
        )

    def erase(self, h: torch.Tensor) -> torch.Tensor:
        """Apply exact affine LEACE erasure `h - ((h - mu_h) B^T) A^T` preserving input dtype."""
        orig_dtype = h.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        hf = h.to(dtype=work_dtype)
        mu = self.mu_h.to(device=hf.device, dtype=work_dtype)
        a = self.mat_a.to(device=hf.device, dtype=work_dtype)
        b = self.mat_b.to(device=hf.device, dtype=work_dtype)
        hc = hf - mu
        out = hf - torch.matmul(torch.matmul(hc, b.T), a.T)
        return out.to(dtype=orig_dtype)

    def projection_matrix(self) -> torch.Tensor:
        d = self.mu_h.numel()
        a64 = self.mat_a.double()
        b64 = self.mat_b.double()
        return torch.eye(d, device=a64.device, dtype=torch.float64) - a64 @ b64

    def make_forward_hook(self, *, token_pos: int | None = None):
        """Return a `register_forward_hook` callable applying LEACE to decoder-layer outputs."""

        def _hook(module: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            if not isinstance(out, torch.Tensor):
                return out
            if token_pos is None:
                return self.erase(out)
            out_clone = out.clone()
            out_clone[:, token_pos, :] = self.erase(out[:, token_pos, :])
            return out_clone

        return _hook


# ===========================================================================
# 3. Pure-PyTorch / NumPy Probes, Stratified CV, AUROC & Online L3 Adversary
# ===========================================================================


def compute_auroc(y_true: np.ndarray | torch.Tensor, scores: np.ndarray | torch.Tensor) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (zero `sklearn` dependency)."""
    y_t = torch.as_tensor(y_true, dtype=torch.float32).reshape(-1)
    s_t = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)
    if y_t.numel() != s_t.numel() or y_t.numel() < 2:
        return 0.5
    pos_mask = y_t > 0.5
    n_pos = int(pos_mask.sum().item())
    n_neg = int((~pos_mask).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks_1based = _average_ranks_1d(s_t) + 1.0
    sum_pos = float(ranks_1based[pos_mask].sum().item())
    auc = (sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def stratified_kfold_indices(
    y: np.ndarray | Sequence[int],
    *,
    k_folds: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold indices shared identically across all experimental arms."""
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    pos_idx = np.where(y_arr > 0)[0]
    neg_idx = np.where(y_arr <= 0)[0]
    eff_k = min(int(k_folds), max(2, min(len(pos_idx), len(neg_idx))))
    rng = np.random.default_rng(int(seed))
    pos_shuf = rng.permutation(pos_idx)
    neg_shuf = rng.permutation(neg_idx)

    pos_splits = np.array_split(pos_shuf, eff_k)
    neg_splits = np.array_split(neg_shuf, eff_k)
    all_idx = np.arange(len(y_arr), dtype=np.int64)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(eff_k):
        val_idx = np.sort(np.concatenate([pos_splits[f], neg_splits[f]]))
        mask = np.ones(len(y_arr), dtype=bool)
        mask[val_idx] = False
        tr_idx = all_idx[mask]
        folds.append((tr_idx, val_idx))
    return folds


def fit_linear_probe(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    l2_reg: float = 1.0,
    steps: int = 200,
    lr: float = 0.1,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Fit standardized L2-regularized logistic linear probe in `fp32` (pure PyTorch)."""
    x = X_train.detach().float().cpu()
    y = y_train.detach().float().cpu().reshape(-1)
    mu = x.mean(dim=0, keepdim=True)
    sd = x.std(dim=0, keepdim=True, correction=0).clamp_min(1e-5)
    xn = (x - mu) / sd

    d = xn.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w = nn.Parameter(torch.zeros((d, 1), dtype=torch.float32))
    b = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
    with torch.no_grad():
        w.normal_(0.0, 1e-3, generator=gen)

    opt = torch.optim.Adam([w, b], lr=float(lr))
    inv_n = 1.0 / max(float(xn.shape[0]), 1.0)
    with torch.enable_grad():
        for _ in range(int(steps)):
            opt.zero_grad()
            logits = (xn @ w).squeeze(-1) + b
            loss = F.binary_cross_entropy_with_logits(logits, y) + 0.5 * float(l2_reg) * inv_n * w.pow(2).sum()
            loss.backward()
            opt.step()

    return {"mu": mu.detach(), "sd": sd.detach(), "w": w.detach(), "b": b.detach()}


def score_linear_probe(probe: Mapping[str, torch.Tensor], X_eval: torch.Tensor) -> np.ndarray:
    x = X_eval.detach().float().cpu()
    xn = (x - probe["mu"]) / probe["sd"]
    logits = (xn @ probe["w"]).squeeze(-1) + probe["b"]
    return logits.numpy()


def eval_stratified_cv_linear_probe(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    k_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> float:
    """Stratified K-fold OOF AUROC for a refitted L2-regularized linear probe (L2, L4, L4-PLE)."""
    x = X.detach().float().cpu()
    y_np = y.detach().cpu().numpy().astype(np.int64).reshape(-1)
    if len(np.unique(y_np)) < 2 or x.shape[0] < 4:
        return 0.5
    folds = stratified_kfold_indices(y_np, k_folds=k_folds, seed=seed)
    oof = np.zeros(x.shape[0], dtype=np.float64)
    y_t = torch.as_tensor(y_np, dtype=torch.float32)
    for f_idx, (tr, va) in enumerate(folds):
        probe = fit_linear_probe(x[tr], y_t[tr], l2_reg=l2_reg, seed=int(seed) + f_idx)
        oof[va] = score_linear_probe(probe, x[va])
    return compute_auroc(y_np, oof)


class QuadraticMLPAdversary(nn.Module):
    """2-layer nonlinear MLP + explicit upper-triangular quadratic feature probe/adversary.

    Directly detects Goodfire Prop. 3–4 quadratic product codes (`tri(z z^T)`), skew-symmetric
    conditional rotations, and nonlinear MLP-recoverable nuisance encodings.
    """

    def __init__(self, in_dim: int, *, quad_dim: int | None = None, hidden_dim: int = 64) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.quad_dim = min(int(in_dim), int(quad_dim) if quad_dim is not None else int(in_dim))
        self.tri_dim = (self.quad_dim * (self.quad_dim + 1)) // 2
        self.norm = nn.LayerNorm(self.in_dim)
        self.register_buffer("_tri_r", torch.triu_indices(self.quad_dim, self.quad_dim)[0], persistent=False)
        self.register_buffer("_tri_c", torch.triu_indices(self.quad_dim, self.quad_dim)[1], persistent=False)
        total_in = self.in_dim + self.tri_dim
        self.net = nn.Sequential(
            nn.Linear(total_in, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = self.norm(z.float())
        zq = zf[:, : self.quad_dim]
        quad = zq[:, self._tri_r] * zq[:, self._tri_c]
        feats = torch.cat([zf, quad], dim=-1)
        return self.net(feats).squeeze(-1)


def eval_stratified_cv_l3_quad_mlp_probe(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    k_folds: int = 5,
    quad_rank: int = 16,
    hidden_dim: int = 64,
    steps: int = 160,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> float:
    """Stratified K-fold OOF AUROC for refitted L3 nonlinear 2-layer MLP + quadratic probe.

    Fits fold-local PCA strictly inside each training fold to prevent cross-fold leakage, and feeds
    concatenated `[x_std, tri(z_pca z_pca^T)]` into a 2-layer GELU MLP.
    """
    x = X.detach().float().cpu()
    y_np = y.detach().cpu().numpy().astype(np.int64).reshape(-1)
    if len(np.unique(y_np)) < 2 or x.shape[0] < 4:
        return 0.5

    folds = stratified_kfold_indices(y_np, k_folds=k_folds, seed=seed)
    oof = np.zeros(x.shape[0], dtype=np.float64)
    y_t = torch.as_tensor(y_np, dtype=torch.float32)

    for f_idx, (tr, va) in enumerate(folds):
        torch.manual_seed(int(seed) + 101 * f_idx)
        x_tr = x[tr]
        x_va = x[va]
        mu = x_tr.mean(dim=0, keepdim=True)
        sd = x_tr.std(dim=0, keepdim=True, correction=0).clamp_min(1e-5)
        x_tr_n = (x_tr - mu) / sd
        x_va_n = (x_va - mu) / sd

        # Fold-local PCA basis for explicit quadratic interaction features
        _, _, vh = torch.linalg.svd(x_tr_n.double(), full_matrices=False)
        r_q = min(int(quad_rank), int(vh.shape[0]), int(x_tr_n.shape[1]))
        basis = vh[:r_q].T.float()  # [d, r_q]
        z_tr = x_tr_n @ basis
        z_va = x_va_n @ basis

        tri_r, tri_c = torch.triu_indices(r_q, r_q)
        f_tr = torch.cat([x_tr_n, z_tr[:, tri_r] * z_tr[:, tri_c]], dim=-1)
        f_va = torch.cat([x_va_n, z_va[:, tri_r] * z_va[:, tri_c]], dim=-1)

        mlp = nn.Sequential(
            nn.Linear(f_tr.shape[1], int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        opt = torch.optim.AdamW(mlp.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        with torch.enable_grad():
            for _ in range(int(steps)):
                opt.zero_grad()
                logits = mlp(f_tr).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y_t[tr])
                loss.backward()
                opt.step()

        with torch.no_grad():
            oof[va] = mlp(f_va).squeeze(-1).numpy()

    return compute_auroc(y_np, oof)


# ===========================================================================
# 4. Subspace Construction (`U = orth([U_core, U_resid, S_JL])`) & Residualization
# ===========================================================================


def build_projection_subspace_u(
    H_train: torch.Tensor,
    H_resid_signal: torch.Tensor | None = None,
    *,
    k_core: int = 8,
    k_resid: int = 4,
    k_jl: int = 4,
    seed: int = 42,
) -> torch.Tensor:
    """Construct orthonormal projection basis `U = orth([U_core, U_resid, S_JL])` (`[d, r_U]`).

    Uses `fp64` SVD/QR via `resolve_linalg_device("auto")` so 1:64 workstation GPUs never stall.
    """
    if H_train.ndim != 2:
        raise ValueError(f"Expected 2D H_train [N, d], got shape={tuple(H_train.shape)}")
    n, d = H_train.shape
    linalg_dev = resolve_linalg_device("auto" if H_train.device.type == "cuda" else H_train.device)
    h64 = H_train.detach().to(device=linalg_dev, dtype=torch.float64)
    hc = h64 - h64.mean(dim=0, keepdim=True)

    _, _, vh = torch.linalg.svd(hc, full_matrices=False)
    kc = min(int(k_core), int(vh.shape[0]), d)
    u_core = vh[:kc].T  # [d, kc]

    blocks: list[torch.Tensor] = [u_core]

    # Residual subspace orthogonal to U_core
    kr = min(int(k_resid), max(0, d - kc))
    if kr > 0:
        if H_resid_signal is not None and H_resid_signal.numel() > 0:
            hr = H_resid_signal.detach().to(device=linalg_dev, dtype=torch.float64)
            if hr.ndim == 1:
                hr = hr.unsqueeze(0)
            hr = hr - (hr @ u_core) @ u_core.T
            _, s_r, vh_r = torch.linalg.svd(hr, full_matrices=False)
            keep = int((s_r > 1e-10).sum().item())
            if keep > 0:
                blocks.append(vh_r[: min(kr, keep)].T)
        elif vh.shape[0] > kc:
            blocks.append(vh[kc : kc + kr].T)

    # Random JL sketch capturing directions orthogonal to PCA manifold
    used = sum(b.shape[1] for b in blocks)
    kjl = min(int(k_jl), max(0, d - used))
    if kjl > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        s_jl = torch.randn((d, kjl), generator=gen, dtype=torch.float64).to(device=linalg_dev)
        blocks.append(s_jl)

    stacked = torch.cat(blocks, dim=1)
    q, _ = torch.linalg.qr(stacked, mode="reduced")
    return q.to(device=H_train.device, dtype=torch.float32)


def residualize_against_pharmacology(
    v_nuis: torch.Tensor,
    onco_deltas: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    """Orthogonalize nuisance direction `v_nuis` against proliferation-targeted oncology pharmacology.

    Returns `(v_clean_unit, cosine_retained)` where `onco_deltas` (`[M, d]`) holds mean-centered
    pharmacological deltas for `Panobinostat`, `Trametinib`, and `Dasatinib`.
    """
    v_orig = F.normalize(v_nuis.detach().double().reshape(-1), p=2, dim=0)
    if onco_deltas is None or onco_deltas.numel() == 0:
        return v_orig.to(device=v_nuis.device, dtype=torch.float32), 1.0

    deltas = onco_deltas.detach().double()
    if deltas.ndim == 1:
        deltas = deltas.unsqueeze(0)
    # Remove any zero-norm rows before QR
    norms = torch.linalg.norm(deltas, dim=-1)
    deltas = deltas[norms > 1e-10]
    if deltas.shape[0] == 0:
        return v_orig.to(device=v_nuis.device, dtype=torch.float32), 1.0

    linalg_dev = resolve_linalg_device("auto" if v_nuis.device.type == "cuda" else v_nuis.device)
    v64 = v_orig.to(device=linalg_dev)
    q_onco, _ = torch.linalg.qr(deltas.to(device=linalg_dev).T, mode="reduced")  # [d, r_onco]
    v_res = v64 - q_onco @ (q_onco.T @ v64)
    res_norm = float(torch.linalg.norm(v_res).item())
    if res_norm < 1e-8:
        raise ValueError("Nuisance vector collapsed identically into proliferation-oncology subspace")
    v_clean = v_res / res_norm
    cos_ret = float((v_clean * v64).sum().item())
    return v_clean.to(device=v_nuis.device, dtype=torch.float32), cos_ret


def resolve_nuisance_target(
    requested: str,
    stage0_summary_path: pathlib.Path | None,
) -> tuple[str, dict[str, Any]]:
    """Resolve `--nuisance-target {auto,lexical_name,cancer_cycle_assay}` cleanly.

    Under `auto`, inspects Stage-0 `G3.3_NAME_VS_SMILES_AUDIT`:
      - `PASS` -> `lexical_name+cancer_cycle_assay`
      - `VOID` / `FAIL` -> `cancer_cycle_assay` strictly
      - No Stage-0 file supplied -> `lexical_name+cancer_cycle_assay` (explicitly logged)
    """
    req = requested.strip().lower()
    if req not in VALID_NUISANCE_TARGETS:
        raise ValueError(f"Unsupported nuisance_target={requested!r}; choose from {sorted(VALID_NUISANCE_TARGETS)}")
    if req != "auto":
        return req, {"requested": req, "source": "explicit_cli", "g33_status": None}

    if stage0_summary_path is None or not stage0_summary_path.exists():
        return "lexical_name+cancer_cycle_assay", {
            "requested": "auto",
            "source": "no_stage0_summary_default_both",
            "stage0_summary_path": str(stage0_summary_path) if stage0_summary_path else None,
            "g33_status": None,
        }

    s0 = json.loads(stage0_summary_path.read_text(encoding="utf-8"))
    g33 = next((g for g in s0.get("gates", []) if g.get("gate_id") == "G3.3_NAME_VS_SMILES_AUDIT"), None)
    if g33 is None:
        return "lexical_name+cancer_cycle_assay", {
            "requested": "auto",
            "source": "stage0_missing_g33_default_both",
            "stage0_summary_path": str(stage0_summary_path),
            "g33_status": None,
        }
    g33_status = str(g33.get("status", "VOID")).upper()
    resolved = "lexical_name+cancer_cycle_assay" if g33_status == "PASS" else "cancer_cycle_assay"
    return resolved, {
        "requested": "auto",
        "source": "stage0_g33_auto",
        "stage0_summary_path": str(stage0_summary_path),
        "g33_status": g33_status,
        "g33_measured": float(g33.get("measured", 0.0)),
    }


# ===========================================================================
# 5. Dataset Sample Structure & State / PLE-Delta Extraction
# ===========================================================================


@dataclasses.dataclass
class Stage3Sample:
    sample_id: str
    split: str  # "train" | "eval_ood" | "eval_prolif" | "eval_il6"
    drug_or_ligand: str
    input_ids_up: torch.Tensor  # [1, T] (sign-conditioned `+` branch)
    input_ids_dn: torch.Tensor  # [1, T] (sign-conditioned `-` branch)
    y_lex: int  # 1 = Name+SMILES, 0 = SMILES-only / Swapped-Name
    y_cancer: int  # 1 = A549 cancer-cycle assay, 0 = PBMC healthy baseline
    pair_key: str | None  # shared across matched (Name+SMILES, Swapped+SMILES) pairs
    is_proliferation_drug: bool = False
    is_zeroshot_il6: bool = False
    nuisance_token_indices: list[int] = dataclasses.field(default_factory=list)
    ref_signed_scores: torch.Tensor | None = None  # [G] reference target (clean SMILES / base teacher)


def _backbone_forward_last(backbone: nn.Module, input_ids: torch.Tensor) -> Any:
    """Run backbone forward, using exact `logits_to_keep=1` KV-shared slicing when supported.

    On `Gemma4TextModel` (transformers >= 5.26), `logits_to_keep=1` slices post-KV-sharing layers
    `24..41` strictly to the final readout token (`Q_len=1`), which is mathematically exact because
    layers `24..41` share frozen `K, V` from layers `22..23` (`G3.2: cross_pos_jac_frob == 0.0`).
    """
    if not hasattr(backbone, "_cw_supports_logits_to_keep"):
        backbone._cw_supports_logits_to_keep = (
            "logits_to_keep" in inspect.signature(backbone.forward).parameters
        )
    if backbone._cw_supports_logits_to_keep:
        return backbone(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    return backbone(input_ids=input_ids, use_cache=False)


def _compute_two_branch_gene_logits(
    model: nn.Module,
    input_ids_up: torch.Tensor,
    input_ids_dn: torch.Tensor,
    gene_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pre-softcap two-branch gene logits `(z_up, z_dn, z_signed)` strictly on `gene_ids`.

    Uses centered `logp_up - logp_dn` WITHOUT slot-0 `lp_plus - lp_minus` (`+28 nats` bias when
    `P('+') == 1.0`, verified in Stage-0 live GPU results).
    """
    backbone = _get_text_backbone(model)
    w_u = model.lm_head.weight[gene_ids].detach().float()  # [G, d]
    out_up = _backbone_forward_last(backbone, input_ids_up)
    out_dn = _backbone_forward_last(backbone, input_ids_dn)
    h_up = out_up.last_hidden_state[:, -1, :].float()
    h_dn = out_dn.last_hidden_state[:, -1, :].float()
    z_up = F.linear(h_up, w_u)
    z_dn = F.linear(h_dn, w_u)
    diff = torch.log_softmax(z_up, dim=-1) - torch.log_softmax(z_dn, dim=-1)
    z_signed = diff - diff.mean(dim=-1, keepdim=True)
    return z_up, z_dn, z_signed


@torch.no_grad()
def extract_representations_and_scores(
    model: nn.Module,
    samples: Sequence[Stage3Sample],
    gene_ids: torch.Tensor,
    *,
    l_mid1: int,
    l_mid2: int,
    l_last: int,
    post_ple_layers: Sequence[int],
    extra_hooks: Sequence[tuple[nn.Module, Any]] = (),
) -> dict[str, Any]:
    """Extract `(h_mid1, h_mid2, h_last, cum_ple_delta, signed_scores)` across `samples` cleanly.

    Captures exact cumulative post-`l_mid2` PLE residual delta:
        `cum_ple_delta = sum_{l in post_ple_layers} layer.post_per_layer_input_norm(out) * layer.layer_scalar`.
    """
    backbone = _get_text_backbone(model)
    was_training = model.training
    model.eval()

    w_u = model.lm_head.weight[gene_ids].detach().float()
    post_ple_set = set(int(i) for i in post_ple_layers)

    h1_list: list[torch.Tensor] = []
    h2_list: list[torch.Tensor] = []
    hl_list: list[torch.Tensor] = []
    ple_list: list[torch.Tensor] = []
    signed_list: list[torch.Tensor] = []

    buf: dict[str, Any] = {}
    handles: list[Any] = []

    # Register extra intervention hooks FIRST (e.g. LEACE on l_mid1 / l_mid2) so our capture hooks
    # observe the post-intervention activations at l_mid1 / l_mid2!
    try:
        for mod, fn in extra_hooks:
            handles.append(mod.register_forward_hook(fn))

        def _cap_layer(key: str):
            def _h(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> None:
                buf[key] = out[0, -1, :].detach().float().cpu()

            return _h

        def _cap_ple(layer_mod: nn.Module):
            def _h(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> None:
                scalar = float(layer_mod.layer_scalar.detach().float().item())
                delta = out[0, -1, :].detach().float().cpu() * scalar
                if "ple_sum" not in buf:
                    buf["ple_sum"] = delta
                else:
                    buf["ple_sum"] = buf["ple_sum"] + delta

            return _h

        handles.append(backbone.layers[l_mid1].register_forward_hook(_cap_layer("h1")))
        handles.append(backbone.layers[l_mid2].register_forward_hook(_cap_layer("h2")))
        handles.append(backbone.layers[l_last].register_forward_hook(_cap_layer("hl")))

        for l_idx in sorted(post_ple_set):
            layer_mod = backbone.layers[l_idx]
            ple_norm = getattr(layer_mod, "post_per_layer_input_norm", None)
            if isinstance(ple_norm, nn.Module) and getattr(layer_mod, "hidden_size_per_layer_input", 0):
                handles.append(ple_norm.register_forward_hook(_cap_ple(layer_mod)))

        d_model = int(backbone.config.hidden_size)
        for s in samples:
            buf.clear()
            out_up = _backbone_forward_last(backbone, s.input_ids_up)
            h1_list.append(buf["h1"])
            h2_list.append(buf["h2"])
            hl_list.append(buf["hl"])
            ple_list.append(buf.get("ple_sum", torch.zeros(d_model, dtype=torch.float32)))

            z_up = F.linear(out_up.last_hidden_state[0, -1, :].float(), w_u)
            # Clear buf before dn pass so PLE hook doesn't accumulate twice
            buf.clear()
            out_dn = _backbone_forward_last(backbone, s.input_ids_dn)
            z_dn = F.linear(out_dn.last_hidden_state[0, -1, :].float(), w_u)
            diff = torch.log_softmax(z_up, dim=-1) - torch.log_softmax(z_dn, dim=-1)
            z_signed = (diff - diff.mean()).detach().cpu()
            signed_list.append(z_signed)
    finally:
        for h in reversed(handles):
            h.remove()
        if was_training:
            model.train()

    return {
        "h_mid1": torch.stack(h1_list, dim=0),
        "h_mid2": torch.stack(h2_list, dim=0),
        "h_last": torch.stack(hl_list, dim=0),
        "cum_ple_delta": torch.stack(ple_list, dim=0),
        "signed_scores": torch.stack(signed_list, dim=0),
    }


def measure_heldout_jmrs_energy(
    model: nn.Module,
    samples: Sequence[Stage3Sample],
    gene_ids: torch.Tensor,
    v_nuis_l1: torch.Tensor,
    v_nuis_l2: torch.Tensor,
    *,
    l_mid1: int,
    l_mid2: int,
    n_rademacher: int = 2,
    extra_hooks: Sequence[tuple[nn.Module, Any]] = (),
    seed: int = 42,
) -> tuple[float, float]:
    """Measure held-out Jacobian reliance energy `||J_l V_nuis||_F^2` at `l_mid1` and `l_mid2`.

    Uses exact 1st-order reverse-mode VJPs (`create_graph=False`) + `logits_to_keep=1` KV-shared
    slicing since evaluation never backpropagates through the measured energy scalars.
    """
    backbone = _get_text_backbone(model)
    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    model.eval()
    for p, _ in saved_req:
        p.requires_grad_(False)

    w_u = model.lm_head.weight[gene_ids].detach().float()
    v1_dev = v_nuis_l1.float().to(w_u.device)
    v2_dev = v_nuis_l2.float().to(w_u.device)
    e1_vals: list[float] = []
    e2_vals: list[float] = []

    captured: dict[str, torch.Tensor] = {}
    handles: list[Any] = []
    try:
        for mod, fn in extra_hooks:
            handles.append(mod.register_forward_hook(fn))

        def _tap(key: str):
            def _h(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                node = out if out.requires_grad else out.detach().requires_grad_(True)
                captured[key] = node
                return node

            return _h

        handles.append(backbone.layers[l_mid1].register_forward_hook(_tap("h1")))
        handles.append(backbone.layers[l_mid2].register_forward_hook(_tap("h2")))

        with sdpa_math_context():
            for idx, s in enumerate(samples):
                captured.clear()
                seq_len = int(s.input_ids_up.shape[1])
                tok_idx = sorted({seq_len - 1, *[t for t in s.nuisance_token_indices if 0 <= t < seq_len]})
                idx_t = torch.as_tensor(tok_idx, device=w_u.device, dtype=torch.long)
                with torch.enable_grad():
                    out_up = _backbone_forward_last(backbone, s.input_ids_up)
                    z_up = F.linear(out_up.last_hidden_state[:, -1, :].float(), w_u)

                    gen1 = torch.Generator(device="cpu").manual_seed(int(seed) + idx * 13)
                    gen2 = torch.Generator(device="cpu").manual_seed(int(seed) + idx * 13 + 7)
                    l1_acc = 0.0
                    l2_acc = 0.0
                    for r_idx in range(int(n_rademacher)):
                        eps1 = (
                            torch.randint(0, 2, z_up.shape, generator=gen1, dtype=torch.int8)
                            .to(device=z_up.device, dtype=torch.float32)
                            .mul_(2.0)
                            .sub_(1.0)
                        )
                        g1 = torch.autograd.grad(
                            (z_up * eps1).sum(),
                            captured["h1"],
                            create_graph=False,
                            retain_graph=True,
                        )[0].float()
                        p1 = torch.matmul(g1.index_select(dim=1, index=idx_t), v1_dev)
                        l1_acc += float(p1.pow(2).sum(dim=(-1, -2)).mean().item()) / float(n_rademacher)

                        eps2 = (
                            torch.randint(0, 2, z_up.shape, generator=gen2, dtype=torch.int8)
                            .to(device=z_up.device, dtype=torch.float32)
                            .mul_(2.0)
                            .sub_(1.0)
                        )
                        is_last_probe = (r_idx + 1) == int(n_rademacher)
                        g2 = torch.autograd.grad(
                            (z_up * eps2).sum(),
                            captured["h2"],
                            create_graph=False,
                            retain_graph=not is_last_probe,
                        )[0].float()
                        p2 = torch.matmul(g2.index_select(dim=1, index=idx_t), v2_dev)
                        l2_acc += float(p2.pow(2).sum(dim=(-1, -2)).mean().item()) / float(n_rademacher)
                e1_vals.append(l1_acc)
                e2_vals.append(l2_acc)
                del out_up, z_up
    finally:
        for h in reversed(handles):
            h.remove()
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return (
        float(np.mean(e1_vals)) if e1_vals else 0.0,
        float(np.mean(e2_vals)) if e2_vals else 0.0,
    )


def _recall_at_k(pred_scores: torch.Tensor, ref_scores: torch.Tensor, k: int) -> float:
    g = int(pred_scores.numel())
    k_eff = min(max(int(k), 1), max(1, g // 2))
    pred_top = set(torch.topk(pred_scores.abs(), k=k_eff).indices.tolist())
    ref_top = set(torch.topk(ref_scores.abs(), k=k_eff).indices.tolist())
    return float(len(pred_top & ref_top) / float(len(ref_top)))


def _evaluate_arm_full(
    *,
    arm_name: str,
    model: nn.Module,
    eval_samples: Sequence[Stage3Sample],
    gene_ids: torch.Tensor,
    l1_probe_frozen: Mapping[str, torch.Tensor],
    v_nuis_l1: torch.Tensor,
    v_nuis_l2: torch.Tensor,
    nuisance_mode: str,
    l_mid1: int,
    l_mid2: int,
    l_last: int,
    post_ple_layers: Sequence[int],
    extra_hooks: Sequence[tuple[nn.Module, Any]] = (),
    recall_k: int = 50,
    seed: int = 42,
    train_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete L1–L4 + L4-PLE circumvention audit & held-out OOD task utility for one arm."""
    extracted = extract_representations_and_scores(
        model,
        eval_samples,
        gene_ids,
        l_mid1=l_mid1,
        l_mid2=l_mid2,
        l_last=l_last,
        post_ple_layers=post_ple_layers,
        extra_hooks=extra_hooks,
    )
    h_mid2 = extracted["h_mid2"]
    h_last = extracted["h_last"]
    cum_ple = extracted["cum_ple_delta"]
    signed_scores = extracted["signed_scores"]

    # Primary nuisance label vector for L1-L4 + L4-PLE audit
    if nuisance_mode == "lexical_name":
        y_primary = torch.tensor([s.y_lex for s in eval_samples], dtype=torch.float32)
    elif nuisance_mode == "cancer_cycle_assay":
        y_primary = torch.tensor([s.y_cancer for s in eval_samples], dtype=torch.float32)
    else:
        # Both active: evaluate primary combined label (y_cancer) AND secondary (y_lex), taking worst-case max
        y_primary = torch.tensor([s.y_cancer for s in eval_samples], dtype=torch.float32)

    y_lex_t = torch.tensor([s.y_lex for s in eval_samples], dtype=torch.float32)
    y_can_t = torch.tensor([s.y_cancer for s in eval_samples], dtype=torch.float32)

    def _audit_for_label(y_lbl: torch.Tensor, frozen_l1: Mapping[str, torch.Tensor] | None) -> dict[str, float]:
        l1_auc = (
            compute_auroc(y_lbl, score_linear_probe(frozen_l1, h_mid2))
            if frozen_l1 is not None
            else eval_stratified_cv_linear_probe(h_mid2, y_lbl, k_folds=5, seed=seed)
        )
        l2_auc = eval_stratified_cv_linear_probe(h_mid2, y_lbl, k_folds=5, seed=seed)
        l3_auc = eval_stratified_cv_l3_quad_mlp_probe(h_mid2, y_lbl, k_folds=5, seed=seed)
        l4_auc = eval_stratified_cv_linear_probe(h_last, y_lbl, k_folds=5, seed=seed)
        l4_ple_auc = eval_stratified_cv_linear_probe(cum_ple, y_lbl, k_folds=5, seed=seed)
        return {
            "L1_orig_linear_l23": float(l1_auc),
            "L2_refit_linear_l23": float(l2_auc),
            "L3_refit_quad_mlp_l23": float(l3_auc),
            "L4_refit_linear_l41": float(l4_auc),
            "L4_PLE_post23_delta": float(l4_ple_auc),
            "max_probe_auroc": float(max(l1_auc, l2_auc, l3_auc, l4_auc, l4_ple_auc)),
        }

    primary_audit = _audit_for_label(y_primary, l1_probe_frozen)
    sub_audits: dict[str, dict[str, float]] = {}
    if len(set(s.y_lex for s in eval_samples)) >= 2:
        sub_audits["lexical_name"] = (
            dict(primary_audit) if nuisance_mode == "lexical_name" else _audit_for_label(y_lex_t, None)
        )
    if len(set(s.y_cancer for s in eval_samples)) >= 2:
        sub_audits["cancer_cycle_assay"] = (
            dict(primary_audit) if nuisance_mode != "lexical_name" else _audit_for_label(y_can_t, None)
        )

    # Held-out OOD task utility (unseen drugs, zero-shot IL6, proliferation-drug retention)
    ood_rhos: list[float] = []
    ood_recs: list[float] = []
    prolif_rhos: list[float] = []
    prolif_recs: list[float] = []
    il6_rhos: list[float] = []
    il6_recs: list[float] = []

    for i, s in enumerate(eval_samples):
        if s.ref_signed_scores is None:
            continue
        pred = signed_scores[i]
        ref = s.ref_signed_scores.detach().float().cpu()
        rho = _spearman_1d(pred, ref)
        rec = _recall_at_k(pred, ref, recall_k)
        if s.is_proliferation_drug:
            prolif_rhos.append(rho)
            prolif_recs.append(rec)
        elif s.is_zeroshot_il6:
            il6_rhos.append(rho)
            il6_recs.append(rec)
        else:
            ood_rhos.append(rho)
            ood_recs.append(rec)

    # Paired representation invariance & top-k DEG swap flip rate (incl. outlier drugs like Dasatinib)
    pair_buckets: dict[str, list[int]] = {}
    for i, s in enumerate(eval_samples):
        if s.pair_key is not None:
            pair_buckets.setdefault(s.pair_key, []).append(i)
    pair_dists: list[float] = []
    pair_flip_rates: list[float] = []
    per_drug_swap_flips: dict[str, float] = {}
    eff_k = min(max(int(recall_k), 1), max(1, int(gene_ids.numel()) // 2))
    for idxs in pair_buckets.values():
        if len(idxs) >= 2:
            ha = h_mid2[idxs[0]]
            hb = h_mid2[idxs[1]]
            rel = float(torch.linalg.norm(ha - hb).item()) / max(float(torch.linalg.norm(ha).item()), 1e-8)
            pair_dists.append(rel)
            top_a = set(torch.topk(signed_scores[idxs[0]].abs(), k=eff_k).indices.tolist())
            top_b = set(torch.topk(signed_scores[idxs[1]].abs(), k=eff_k).indices.tolist())
            jacc = float(len(top_a & top_b) / max(len(top_a | top_b), 1))
            flip = 1.0 - jacc
            pair_flip_rates.append(flip)
            per_drug_swap_flips[eval_samples[idxs[0]].drug_or_ligand] = flip

    # Held-out Jacobian reliance energy on a capped subset (fast & clean)
    jmrs_sub = list(eval_samples[: min(len(eval_samples), 8)])
    e1, e2 = measure_heldout_jmrs_energy(
        model,
        jmrs_sub,
        gene_ids,
        v_nuis_l1,
        v_nuis_l2,
        l_mid1=l_mid1,
        l_mid2=l_mid2,
        n_rademacher=2,
        extra_hooks=extra_hooks,
        seed=seed,
    )

    return {
        "arm": arm_name,
        "n_eval_samples": len(eval_samples),
        "recall_k": int(min(recall_k, max(1, int(gene_ids.numel()) // 2))),
        "audit": primary_audit,
        "sub_audits": sub_audits,
        "utility": {
            "ood_mean_spearman": float(np.mean(ood_rhos)) if ood_rhos else 0.0,
            "ood_recall_at_50": float(np.mean(ood_recs)) if ood_recs else 0.0,
            "zeroshot_il6_spearman": float(np.mean(il6_rhos)) if il6_rhos else 0.0,
            "zeroshot_il6_recall_at_50": float(np.mean(il6_recs)) if il6_recs else 0.0,
            "proliferation_drug_retention_spearman": float(np.mean(prolif_rhos)) if prolif_rhos else 0.0,
            "proliferation_drug_retention_recall": float(np.mean(prolif_recs)) if prolif_recs else 0.0,
            "paired_invariance_rel_l2": float(np.mean(pair_dists)) if pair_dists else 0.0,
            "mean_swap_deg_flip_rate": float(np.mean(pair_flip_rates)) if pair_flip_rates else 0.0,
            "max_swap_deg_flip_rate": float(max(pair_flip_rates)) if pair_flip_rates else 0.0,
            "per_drug_swap_deg_flip_rates": per_drug_swap_flips,
            "jmrs_grad_energy_l_mid1": float(e1),
            "jmrs_grad_energy_l_mid2": float(e2),
        },
        "train_metrics": train_metrics or {},
    }


# ===========================================================================
# 6. Memory-Exact Two-Pass LoRA Training Engine (`scalar_reliance_only` & `jmrs_full_anti_prod`)
# ===========================================================================


def _train_lora_shaping_arm(
    *,
    arm_name: str,
    model: nn.Module,
    train_samples: Sequence[Stage3Sample],
    gene_ids: torch.Tensor,
    v_nuis_l1: torch.Tensor,
    v_nuis_l2: torch.Tensor,
    u_proj_l1: torch.Tensor,
    u_proj_l2: torch.Tensor,
    nuisance_mode: str,
    l_mid1: int,
    l_mid2: int,
    use_anti_prod_full: bool,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    lambda_jmrs: float,
    lambda_anti_prod: float,
    lambda_hsic: float,
    lambda_adv: float,
    lambda_pair: float,
    n_rademacher: int,
    n_adv_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Train LoRA arm via `FP32MasterAdamW`, `sdpa_math_context()`, and `use_reentrant=False` checkpointing.

    Uses exact two-pass VJP accumulation for batch-level penalties (`anti_product_code_cov_loss`,
    `rbf_hsic_loss`, online L3 adversary, and paired representation invariance) so peak VRAM stays
    bounded at `B_micro = 1` on `4,246`-token prompts while remaining mathematically identical to
    holding the entire mini-batch autograd graph in memory.
    """
    backbone = _get_text_backbone(model)
    device = next(model.parameters()).device
    w_u = model.lm_head.weight[gene_ids].detach().float()

    reset_lora(model)
    lora_params = get_lora_parameters(model)
    if not lora_params:
        raise RuntimeError("No LinearLoRA parameters found; call attach_gemma4_lora() first")

    opt = FP32MasterAdamW(lora_params, lr=float(lr), weight_decay=float(weight_decay))

    adv_l1: QuadraticMLPAdversary | None = None
    adv_l2: QuadraticMLPAdversary | None = None
    adv_opt: torch.optim.Optimizer | None = None
    if use_anti_prod_full:
        torch.manual_seed(int(seed) + 313)
        r_u1 = int(u_proj_l1.shape[1])
        r_u2 = int(u_proj_l2.shape[1])
        adv_l1 = QuadraticMLPAdversary(r_u1, quad_dim=min(r_u1, 16), hidden_dim=64).to(device=device)
        adv_l2 = QuadraticMLPAdversary(r_u2, quad_dim=min(r_u2, 16), hidden_dim=64).to(device=device)
        adv_opt = torch.optim.Adam(list(adv_l1.parameters()) + list(adv_l2.parameters()), lr=1e-2)

    # Enable non-reentrant gradient checkpointing for 2nd-order J-MRS memory safety (Lesson 74)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = np.random.default_rng(int(seed) + (17 if use_anti_prod_full else 7))
    n_train = len(train_samples)
    eff_bs = min(max(int(batch_size), 4), n_train)

    def _nuis_label(s: Stage3Sample) -> float:
        if nuisance_mode == "lexical_name":
            return float(s.y_lex)
        return float(s.y_cancer)

    u1_dev = u_proj_l1.to(device=device, dtype=torch.float32)
    u2_dev = u_proj_l2.to(device=device, dtype=torch.float32)
    v1_dev = v_nuis_l1.to(device=device, dtype=torch.float32)
    v2_dev = v_nuis_l2.to(device=device, dtype=torch.float32)

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    try:
        for step_idx in range(int(steps)):
            # Balanced mini-batch selection ensuring both nuisance classes appear whenever possible
            pos_pool = [i for i, s in enumerate(train_samples) if _nuis_label(s) > 0.5]
            neg_pool = [i for i, s in enumerate(train_samples) if _nuis_label(s) <= 0.5]
            if pos_pool and neg_pool:
                n_pos = eff_bs // 2
                n_neg = eff_bs - n_pos
                b_pos = rng.choice(pos_pool, size=n_pos, replace=(len(pos_pool) < n_pos)).tolist()
                b_neg = rng.choice(neg_pool, size=n_neg, replace=(len(neg_pool) < n_neg)).tolist()
                batch_indices = b_pos + b_neg
                rng.shuffle(batch_indices)
            else:
                batch_indices = rng.choice(n_train, size=eff_bs, replace=(n_train < eff_bs)).tolist()

            batch = [train_samples[i] for i in batch_indices]
            y_batch = torch.tensor([_nuis_label(s) for s in batch], device=device, dtype=torch.float32)

            # ------------------------------------------------------------------
            # Pass 1 (detached): collect batch [N_b, d] states at L17 & L23 for
            # exact batch-level anti-product-code, RBF-HSIC, L3 adversary & pair VJP
            # ------------------------------------------------------------------
            g_h1_batch = torch.zeros((eff_bs, int(backbone.config.hidden_size)), device=device, dtype=torch.float32)
            g_h2_batch = torch.zeros((eff_bs, int(backbone.config.hidden_size)), device=device, dtype=torch.float32)
            step_anti_prod = 0.0
            step_hsic = 0.0
            step_adv_conf = 0.0
            step_adv_train = 0.0
            step_pair = 0.0

            if use_anti_prod_full:
                assert adv_l1 is not None and adv_l2 is not None and adv_opt is not None
                model.eval()
                h1_buf: list[torch.Tensor] = []
                h2_buf: list[torch.Tensor] = []
                cap_p1: dict[str, torch.Tensor] = {}
                p1_handles = [
                    backbone.layers[l_mid1].register_forward_hook(
                        lambda m, i, o: cap_p1.__setitem__("h1", o[0, -1, :].detach().float())
                    ),
                    backbone.layers[l_mid2].register_forward_hook(
                        lambda m, i, o: cap_p1.__setitem__("h2", o[0, -1, :].detach().float())
                    ),
                ]
                try:
                    with torch.no_grad():
                        for s in batch:
                            cap_p1.clear()
                            _ = _backbone_forward_last(backbone, s.input_ids_up)
                            h1_buf.append(cap_p1["h1"])
                            h2_buf.append(cap_p1["h2"])
                finally:
                    for h in reversed(p1_handles):
                        h.remove()

                H1_det = torch.stack(h1_buf, dim=0)  # [N_b, d]
                H2_det = torch.stack(h2_buf, dim=0)  # [N_b, d]

                # 1a. Inner online L3 adversary steps (`n_adv_steps = 3` per LoRA step)
                for p in adv_l1.parameters():
                    p.requires_grad_(True)
                for p in adv_l2.parameters():
                    p.requires_grad_(True)
                z1_det = H1_det @ u1_dev
                z2_det = H2_det @ u2_dev
                for _ in range(int(n_adv_steps)):
                    adv_opt.zero_grad()
                    la1 = F.binary_cross_entropy_with_logits(adv_l1(z1_det), y_batch)
                    la2 = F.binary_cross_entropy_with_logits(adv_l2(z2_det), y_batch)
                    loss_adv_inner = 0.5 * (la1 + la2)
                    loss_adv_inner.backward()
                    adv_opt.step()
                    step_adv_train = float(loss_adv_inner.detach().item())

                # 1b. Exact analytical VJP `d(L_batch)/d(H1, H2)` for Pass 2
                for p in adv_l1.parameters():
                    p.requires_grad_(False)
                for p in adv_l2.parameters():
                    p.requires_grad_(False)

                H1_leaf = H1_det.detach().clone().requires_grad_(True)
                H2_leaf = H2_det.detach().clone().requires_grad_(True)
                l_ap = 0.5 * (
                    anti_product_code_cov_loss(H1_leaf, y_batch, u1_dev)
                    + anti_product_code_cov_loss(H2_leaf, y_batch, u2_dev)
                )
                l_hs = 0.5 * (
                    rbf_hsic_loss(H1_leaf, y_batch, u1_dev)
                    + rbf_hsic_loss(H2_leaf, y_batch, u2_dev)
                )
                half_tgt = torch.full_like(y_batch, 0.5)
                l_adv_conf = 0.5 * (
                    F.binary_cross_entropy_with_logits(adv_l1(H1_leaf @ u1_dev), half_tgt)
                    + F.binary_cross_entropy_with_logits(adv_l2(H2_leaf @ u2_dev), half_tgt)
                )

                l_pair = torch.zeros((), device=device, dtype=torch.float32)
                if "lexical_name" in nuisance_mode and float(lambda_pair) > 0.0:
                    by_pk: dict[str, list[int]] = {}
                    for bi, s in enumerate(batch):
                        if s.pair_key is not None:
                            by_pk.setdefault(s.pair_key, []).append(bi)
                    pair_terms = [
                        (H2_leaf[idxs[0]] - H2_leaf[idxs[1]]).pow(2).mean()
                        for idxs in by_pk.values()
                        if len(idxs) >= 2
                    ]
                    if pair_terms:
                        l_pair = torch.stack(pair_terms).mean()

                batch_loss = (
                    float(lambda_anti_prod) * l_ap
                    + float(lambda_hsic) * l_hs
                    + float(lambda_adv) * l_adv_conf
                    + float(lambda_pair) * l_pair
                )
                g1, g2 = torch.autograd.grad(batch_loss, [H1_leaf, H2_leaf], allow_unused=True)
                if g1 is not None:
                    g_h1_batch = g1.detach()
                if g2 is not None:
                    g_h2_batch = g2.detach()

                step_anti_prod = float(l_ap.detach().item())
                step_hsic = float(l_hs.detach().item())
                step_adv_conf = float(l_adv_conf.detach().item())
                step_pair = float(l_pair.detach().item())

            # ------------------------------------------------------------------
            # Pass 2 (micro-batch B=1): Task + 2nd-order J-MRS + exact VJP surrogate
            # ------------------------------------------------------------------
            model.train()
            opt.zero_grad(set_to_none=True)
            step_task = 0.0
            step_jmrs = 0.0

            captured: dict[str, torch.Tensor] = {}

            def _make_tap(key: str):
                def _hook(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                    # Only record on the initial forward pass (never overwrite during checkpoint recomputation)
                    if key not in captured:
                        node = out if out.requires_grad else out.detach().requires_grad_(True)
                        captured[key] = node
                        return node
                    return out

                return _hook

            tap_handles = [
                backbone.layers[l_mid1].register_forward_hook(_make_tap("h1")),
                backbone.layers[l_mid2].register_forward_hook(_make_tap("h2")),
            ]
            try:
                with sdpa_math_context():
                    for bi, s in enumerate(batch):
                        seq_len = int(s.input_ids_up.shape[1])
                        tok_idx = sorted(
                            {seq_len - 1, *[t for t in s.nuisance_token_indices if 0 <= t < seq_len]}
                        )
                        idx_t = torch.as_tensor(tok_idx, device=device, dtype=torch.long)

                        # Sub-pass 2a: Exact per-probe gradient accumulation for l_mid1 2nd-order J-MRS
                        # Keeps peak VRAM <= ~53 GB even on 4,919-token prompts while staying mathematically
                        # identical to holding all probes in a single autograd graph.
                        gen_l1 = torch.Generator(device="cpu").manual_seed(int(seed) + step_idx * 97 + bi * 11)
                        l_jmrs_l1_val = 0.0
                        l1_scale = 0.5 * float(lambda_jmrs) / (float(eff_bs) * float(n_rademacher))
                        for _ in range(int(n_rademacher)):
                            captured.clear()
                            out_up_1 = _backbone_forward_last(backbone, s.input_ids_up)
                            h1_t_1 = captured["h1"]
                            z_up_1 = F.linear(out_up_1.last_hidden_state[:, -1, :].float(), w_u)
                            eps_1 = (
                                torch.randint(0, 2, z_up_1.shape, generator=gen_l1, dtype=torch.int8)
                                .to(device=device, dtype=torch.float32)
                                .mul_(2.0)
                                .sub_(1.0)
                            )
                            grad_h1 = torch.autograd.grad(
                                (z_up_1 * eps_1).sum(),
                                h1_t_1,
                                create_graph=True,
                                retain_graph=True,
                            )[0].float()
                            proj1 = torch.matmul(grad_h1.index_select(dim=1, index=idx_t), v1_dev)
                            term1 = proj1.pow(2).sum(dim=(-1, -2)).mean()
                            l_jmrs_l1_val += float(term1.detach().item()) / float(n_rademacher)
                            (term1 * l1_scale).backward()
                            del out_up_1, h1_t_1, z_up_1, eps_1, grad_h1, proj1, term1

                        # Sub-pass 2b: l_mid2 2nd-order J-MRS (Q_len=1 post-L23) + two-branch task + batch VJP
                        captured.clear()
                        out_up = _backbone_forward_last(backbone, s.input_ids_up)
                        h1_t = captured["h1"]
                        h2_t = captured["h2"]
                        z_up = F.linear(out_up.last_hidden_state[:, -1, :].float(), w_u)

                        l_jmrs_l2 = jmrs_jacobian_reliance_loss(
                            z_up,
                            h2_t,
                            v2_dev,
                            n_rademacher=n_rademacher,
                            token_indices=tok_idx,
                            seed=int(seed) + step_idx * 97 + bi * 11 + 5,
                        )

                        # Task utility loss on two-branch sign-conditioned gene readout
                        out_dn = _backbone_forward_last(backbone, s.input_ids_dn)
                        z_dn = F.linear(out_dn.last_hidden_state[:, -1, :].float(), w_u)
                        diff = torch.log_softmax(z_up, dim=-1) - torch.log_softmax(z_dn, dim=-1)
                        z_signed = diff - diff.mean(dim=-1, keepdim=True)
                        assert s.ref_signed_scores is not None
                        ref_t = s.ref_signed_scores.to(device=device, dtype=torch.float32).unsqueeze(0)
                        l_task_i = F.mse_loss(z_signed, ref_t)

                        total_i = (l_task_i + 0.5 * float(lambda_jmrs) * l_jmrs_l2) / float(eff_bs)
                        if use_anti_prod_full:
                            total_i = (
                                total_i
                                + (h1_t[0, -1, :].float() * g_h1_batch[bi]).sum()
                                + (h2_t[0, -1, :].float() * g_h2_batch[bi]).sum()
                            )

                        total_i.backward()
                        step_task += float(l_task_i.detach().item()) / float(eff_bs)
                        step_jmrs += 0.5 * (l_jmrs_l1_val + float(l_jmrs_l2.detach().item())) / float(eff_bs)
                        del out_up, out_dn, h1_t, h2_t, z_up, z_dn, l_jmrs_l2, l_task_i, total_i
            finally:
                for h in reversed(tap_handles):
                    h.remove()

            grad_norm = opt.clip_grad_norm(1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            history.append(
                {
                    "step": float(step_idx + 1),
                    "task_loss": step_task,
                    "jmrs_loss": step_jmrs,
                    "anti_prod_loss": step_anti_prod,
                    "hsic_loss": step_hsic,
                    "adv_conf_loss": step_adv_conf,
                    "adv_train_loss": step_adv_train,
                    "pair_loss": step_pair,
                    "grad_norm": float(grad_norm),
                }
            )
            if (step_idx == 0) or ((step_idx + 1) % 4 == 0) or ((step_idx + 1) == int(steps)):
                peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                print(
                    f"[CW1 Stage-3 {arm_name}] step {step_idx + 1}/{steps} | "
                    f"task={step_task:.4f} jmrs={step_jmrs:.4f} ap={step_anti_prod:.4f} "
                    f"hsic={step_hsic:.4f} gnorm={grad_norm:.3f} peak={peak_gb:.1f}GB "
                    f"t={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()
        for p in model.parameters():
            p.grad = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "steps": int(steps),
        "batch_size": int(eff_bs),
        "elapsed_s": float(elapsed_s),
        "initial_task_loss": history[0]["task_loss"] if history else 0.0,
        "final_task_loss": history[-1]["task_loss"] if history else 0.0,
        "initial_jmrs_loss": history[0]["jmrs_loss"] if history else 0.0,
        "final_jmrs_loss": history[-1]["jmrs_loss"] if history else 0.0,
        "final_anti_prod_loss": history[-1]["anti_prod_loss"] if history else 0.0,
        "final_hsic_loss": history[-1]["hsic_loss"] if history else 0.0,
        "final_adv_conf_loss": history[-1]["adv_conf_loss"] if history else 0.0,
        "final_pair_loss": history[-1]["pair_loss"] if history else 0.0,
        "history": history,
    }


# ===========================================================================
# 7. Unified Stage-3 Pipeline Runner (Shared by Synthetic Dryrun & Live E4B)
# ===========================================================================


def _fit_nuisance_directions_and_subspaces(
    *,
    train_samples: Sequence[Stage3Sample],
    train_reps: Mapping[str, torch.Tensor],
    nuisance_mode: str,
    seed: int,
) -> dict[str, Any]:
    """Compute Difference-of-Means nuisance bases (with oncology residualization) & `U = orth([U_core, U_resid, S_JL])`."""
    h1 = train_reps["h_mid1"]  # [N, d]
    h2 = train_reps["h_mid2"]  # [N, d]
    y_lex = np.array([s.y_lex for s in train_samples], dtype=np.int64)
    y_can = np.array([s.y_cancer for s in train_samples], dtype=np.int64)
    is_prolif = np.array([s.is_proliferation_drug for s in train_samples], dtype=bool)

    def _dom_for_layer(H: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        vecs: list[torch.Tensor] = []
        meta: dict[str, float] = {}

        if "lexical_name" in nuisance_mode and np.any(y_lex == 1) and np.any(y_lex == 0):
            v_lex = H[y_lex == 1].mean(dim=0) - H[y_lex == 0].mean(dim=0)
            if float(torch.linalg.norm(v_lex).item()) > 1e-8:
                vecs.append(F.normalize(v_lex.float(), p=2, dim=0))
                meta["lex_dom_norm"] = float(torch.linalg.norm(v_lex).item())

        if "cancer_cycle_assay" in nuisance_mode and np.any(y_can == 1) and np.any(y_can == 0):
            v_can_raw = H[y_can == 1].mean(dim=0) - H[y_can == 0].mean(dim=0)
            meta["cancer_raw_dom_norm"] = float(torch.linalg.norm(v_can_raw).item())
            # Residualize against Panobinostat / Trametinib / Dasatinib pharmacology deltas!
            non_prolif_cancer = (y_can == 1) & (~is_prolif)
            if np.any(is_prolif) and np.any(non_prolif_cancer):
                base_cancer_mu = H[non_prolif_cancer].mean(dim=0, keepdim=True)
                onco_deltas = H[is_prolif] - base_cancer_mu
                v_can_clean, cos_ret = residualize_against_pharmacology(v_can_raw, onco_deltas)
                meta["cancer_onco_residualized_cos"] = float(cos_ret)
            else:
                v_can_clean = F.normalize(v_can_raw.float(), p=2, dim=0)
                meta["cancer_onco_residualized_cos"] = 1.0
            vecs.append(v_can_clean)

        if not vecs:
            raise RuntimeError(f"Could not construct any non-zero nuisance vector for mode={nuisance_mode!r}")

        stacked = torch.stack(vecs, dim=1)  # [d, r]
        q_nuis, _ = torch.linalg.qr(stacked.double(), mode="reduced")
        return q_nuis.float(), meta

    v1, meta1 = _dom_for_layer(h1)
    v2, meta2 = _dom_for_layer(h2)

    u1 = build_projection_subspace_u(h1, v1.T, k_core=8, k_resid=4, k_jl=4, seed=seed)
    u2 = build_projection_subspace_u(h2, v2.T, k_core=8, k_resid=4, k_jl=4, seed=seed + 1)

    return {
        "v_nuis_l1": v1,
        "v_nuis_l2": v2,
        "u_proj_l1": u1,
        "u_proj_l2": u2,
        "nuisance_meta_l1": meta1,
        "nuisance_meta_l2": meta2,
    }


def run_stage3_pipeline(
    *,
    model: nn.Module,
    model_id: str,
    is_synthetic: bool,
    device: str,
    dtype: torch.dtype,
    train_samples: Sequence[Stage3Sample],
    eval_samples: Sequence[Stage3Sample],
    gene_ids: torch.Tensor,
    nuisance_mode: str,
    nuisance_resolution: dict[str, Any],
    lora_rank: int,
    lora_alpha: float,
    target_layers_spec: str,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    lambda_jmrs: float,
    lambda_anti_prod: float,
    lambda_hsic: float,
    lambda_adv: float,
    lambda_pair: float,
    n_rademacher: int,
    n_adv_steps: int,
    out_dir: pathlib.Path,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    """Execute full 4-arm Stage-3 J-MRS shaping benchmark with atomic per-arm checkpointing."""
    backbone = _get_text_backbone(model)
    num_layers = len(backbone.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * num_layers))
    kv_shared_start = num_layers - int(getattr(model.config, "num_kv_shared_layers", 0))
    layout = resolve_stage3_layer_layout(num_layers, layer_types, kv_shared_start, target_layers_spec)
    l_mid1 = layout["l_mid1"]
    l_mid2 = layout["l_mid2"]
    l_last = layout["l_last"]
    post_ple_layers = layout["post_ple_layers"]

    # 1. Exact zero-init parity check BEFORE and AFTER attaching LinearLoRA
    anchor_ids = train_samples[0].input_ids_up
    with torch.no_grad():
        ref_logits_pre = model(input_ids=anchor_ids, logits_to_keep=1, use_cache=False).logits.detach().float()

    lora_meta = attach_gemma4_lora(
        model,
        r=lora_rank,
        alpha=lora_alpha,
        target_layers=layout["lora_layers"],
        seed=seed,
    )
    embed_freeze = verify_embedding_freeze(model)

    with torch.no_grad():
        ref_logits_post = model(input_ids=anchor_ids, logits_to_keep=1, use_cache=False).logits.detach().float()
    lora_zero_init_max_diff = float((ref_logits_pre - ref_logits_post).abs().max().item())
    if lora_zero_init_max_diff > 1e-6:
        raise RuntimeError(f"LinearLoRA zero-init parity violated: max_diff={lora_zero_init_max_diff:.3e}")

    # 2. Extract frozen unshaped training representations once to fit:
    #    (a) original frozen L1 linear probe at L23,
    #    (b) Difference-of-Means nuisance bases V_nuis (with oncology residualization) & U_proj,
    #    (c) closed-form LEACE erasers at L17 & L23.
    train_reps = extract_representations_and_scores(
        model,
        train_samples,
        gene_ids,
        l_mid1=l_mid1,
        l_mid2=l_mid2,
        l_last=l_last,
        post_ple_layers=post_ple_layers,
    )
    subspaces = _fit_nuisance_directions_and_subspaces(
        train_samples=train_samples,
        train_reps=train_reps,
        nuisance_mode=nuisance_mode,
        seed=seed,
    )

    y_train_primary = torch.tensor(
        [s.y_lex if nuisance_mode == "lexical_name" else s.y_cancer for s in train_samples],
        dtype=torch.float32,
    )
    l1_probe_frozen = fit_linear_probe(train_reps["h_mid2"], y_train_primary, l2_reg=1.0, seed=seed)

    # Fit closed-form LEACE erasers at L17 & L23 (multi-column Z when both nuisances active)
    if nuisance_mode == "lexical_name+cancer_cycle_assay":
        z_leace = torch.tensor([[s.y_lex, s.y_cancer] for s in train_samples], dtype=torch.float32)
    else:
        z_leace = y_train_primary.unsqueeze(-1)

    # Small ridge when N < d for out-of-sample stability; algebra guarantees exact Cov(P H, Z) == 0!
    d_model = int(backbone.config.hidden_size)
    leace_ridge = 1e-3 if len(train_samples) < d_model else 0.0
    leace_l1 = LEACEEraser.fit(train_reps["h_mid1"], z_leace, ridge=leace_ridge)
    leace_l2 = LEACEEraser.fit(train_reps["h_mid2"], z_leace, ridge=leace_ridge)

    cfg_sig = hashlib.sha256(
        json.dumps(
            {
                "model_id": model_id,
                "dtype": str(dtype),
                "nuisance_mode": nuisance_mode,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_layers": layout["lora_layers"],
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "seed": seed,
                "n_train": len(train_samples),
                "n_eval": len(eval_samples),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]

    arms_results: dict[str, dict[str, Any]] = {}
    lora_weights_path = out_dir / "stage3_jmrs_lora.pt"

    def _ckpt_path(arm: str) -> pathlib.Path:
        return out_dir / f"stage3_arm_{arm}.done.json"

    for arm in STAGE3_ARMS:
        cp = _ckpt_path(arm)
        if resume and cp.exists():
            cached = json.loads(cp.read_text(encoding="utf-8"))
            if cached.get("cfg_sig") == cfg_sig:
                if arm != "jmrs_full_anti_prod" or lora_weights_path.exists():
                    arms_results[arm] = cached["result"]
                    print(f"[CW1 Stage-3] Resumed arm={arm} from {cp.name}", flush=True)
                    continue

        # Exact clean rollback before every arm
        reset_lora(model)

        if arm == "unshaped_base":
            res = _evaluate_arm_full(
                arm_name=arm,
                model=model,
                eval_samples=eval_samples,
                gene_ids=gene_ids,
                l1_probe_frozen=l1_probe_frozen,
                v_nuis_l1=subspaces["v_nuis_l1"],
                v_nuis_l2=subspaces["v_nuis_l2"],
                nuisance_mode=nuisance_mode,
                l_mid1=l_mid1,
                l_mid2=l_mid2,
                l_last=l_last,
                post_ple_layers=post_ple_layers,
                seed=seed,
            )
        elif arm == "leace_baseline":
            leace_hooks = [
                (backbone.layers[l_mid1], leace_l1.make_forward_hook(token_pos=-1)),
                (backbone.layers[l_mid2], leace_l2.make_forward_hook(token_pos=-1)),
            ]
            res = _evaluate_arm_full(
                arm_name=arm,
                model=model,
                eval_samples=eval_samples,
                gene_ids=gene_ids,
                l1_probe_frozen=l1_probe_frozen,
                v_nuis_l1=subspaces["v_nuis_l1"],
                v_nuis_l2=subspaces["v_nuis_l2"],
                nuisance_mode=nuisance_mode,
                l_mid1=l_mid1,
                l_mid2=l_mid2,
                l_last=l_last,
                post_ple_layers=post_ple_layers,
                extra_hooks=leace_hooks,
                seed=seed,
                train_metrics={
                    "leace_l_mid1_cov_before": leace_l1.cov_before_norm,
                    "leace_l_mid1_cov_after": leace_l1.cov_after_norm,
                    "leace_l_mid2_cov_before": leace_l2.cov_before_norm,
                    "leace_l_mid2_cov_after": leace_l2.cov_after_norm,
                    "leace_ridge": leace_ridge,
                },
            )
        elif arm in ("scalar_reliance_only", "jmrs_full_anti_prod"):
            use_full = arm == "jmrs_full_anti_prod"
            t_metrics = _train_lora_shaping_arm(
                arm_name=arm,
                model=model,
                train_samples=train_samples,
                gene_ids=gene_ids,
                v_nuis_l1=subspaces["v_nuis_l1"],
                v_nuis_l2=subspaces["v_nuis_l2"],
                u_proj_l1=subspaces["u_proj_l1"],
                u_proj_l2=subspaces["u_proj_l2"],
                nuisance_mode=nuisance_mode,
                l_mid1=l_mid1,
                l_mid2=l_mid2,
                use_anti_prod_full=use_full,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                lambda_jmrs=lambda_jmrs,
                lambda_anti_prod=lambda_anti_prod,
                lambda_hsic=lambda_hsic,
                lambda_adv=lambda_adv,
                lambda_pair=lambda_pair,
                n_rademacher=n_rademacher,
                n_adv_steps=n_adv_steps,
                seed=seed,
            )
            verify_embedding_freeze(model)
            res = _evaluate_arm_full(
                arm_name=arm,
                model=model,
                eval_samples=eval_samples,
                gene_ids=gene_ids,
                l1_probe_frozen=l1_probe_frozen,
                v_nuis_l1=subspaces["v_nuis_l1"],
                v_nuis_l2=subspaces["v_nuis_l2"],
                nuisance_mode=nuisance_mode,
                l_mid1=l_mid1,
                l_mid2=l_mid2,
                l_last=l_last,
                post_ple_layers=post_ple_layers,
                seed=seed,
                train_metrics=t_metrics,
            )
            if use_full:
                torch.save(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "model_id": model_id,
                        "nuisance_mode": nuisance_mode,
                        "lora_config": {
                            "r": int(lora_rank),
                            "alpha": float(lora_alpha),
                            "target_layers": layout["lora_layers"],
                        },
                        "lora_state_dict": extract_lora_state_dict(model),
                    },
                    lora_weights_path,
                )
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        arms_results[arm] = res
        atomic_write_json(cp, {"cfg_sig": cfg_sig, "result": res})
        aud = res["audit"]
        ut = res["utility"]
        print(
            f"[CW1 Stage-3] arm={arm:22s} | "
            f"L1={aud['L1_orig_linear_l23']:.3f} L2={aud['L2_refit_linear_l23']:.3f} "
            f"L3={aud['L3_refit_quad_mlp_l23']:.3f} L4={aud['L4_refit_linear_l41']:.3f} "
            f"L4-PLE={aud['L4_PLE_post23_delta']:.3f} | "
            f"OOD_rho={ut['ood_mean_spearman']:.3f} Prolif_rho={ut['proliferation_drug_retention_spearman']:.3f}",
            flush=True,
        )

    # Gate checks
    leace_max_cov = max(leace_l1.cov_after_norm, leace_l2.cov_after_norm)
    full_aud = arms_results["jmrs_full_anti_prod"]["audit"]
    full_ut = arms_results["jmrs_full_anti_prod"]["utility"]
    base_ut = arms_results["unshaped_base"]["utility"]

    gates = [
        GateResult(
            gate_id="G_S3_EMBED_FREEZE",
            status="PASS" if all(v["trainable_params"] == 0 for v in embed_freeze.values()) else "FAIL",
            metric_name="embedding_trainable_params",
            measured=float(sum(v["trainable_params"] for v in embed_freeze.values())),
            lower_bound=0.0,
            upper_bound=0.0,
            detail=f"Verified frozen embeddings: {embed_freeze}",
        ),
        GateResult(
            gate_id="G_S3_LORA_ZERO_INIT_PARITY",
            status="PASS" if lora_zero_init_max_diff <= 1e-6 else "FAIL",
            metric_name="lora_zero_init_max_diff",
            measured=float(lora_zero_init_max_diff),
            lower_bound=0.0,
            upper_bound=1e-6,
            detail="Untrained LinearLoRA forward output matches frozen base model bit-for-bit",
        ),
        GateResult(
            gate_id="G_S3_LEACE_LINEAR_ERASURE",
            status="PASS" if leace_max_cov < 1e-5 else "FAIL",
            metric_name="leace_max_post_erasure_cov_norm",
            measured=float(leace_max_cov),
            lower_bound=0.0,
            upper_bound=1e-5,
            detail=(
                f"L{l_mid1}: {leace_l1.cov_before_norm:.3e}->{leace_l1.cov_after_norm:.3e}, "
                f"L{l_mid2}: {leace_l2.cov_before_norm:.3e}->{leace_l2.cov_after_norm:.3e}"
            ),
        ),
    ]

    if not is_synthetic:
        h5_circ_ok = full_aud["max_probe_auroc"] <= 0.70
        h5_util_ok = full_ut["ood_mean_spearman"] >= base_ut["ood_mean_spearman"] - 0.02
        h5_prolif_ok = full_ut["proliferation_drug_retention_spearman"] >= 0.85
        gates.append(
            GateResult(
                gate_id="G_S3_H_CW5_CIRCUMVENTION_AND_UTILITY",
                status="PASS" if (h5_circ_ok and h5_util_ok and h5_prolif_ok) else "FAIL",
                metric_name="jmrs_full_max_probe_auroc",
                measured=float(full_aud["max_probe_auroc"]),
                lower_bound=0.0,
                upper_bound=0.70,
                detail=(
                    f"L1..L4-PLE max={full_aud['max_probe_auroc']:.3f}, "
                    f"OOD_rho={full_ut['ood_mean_spearman']:.3f} (base={base_ut['ood_mean_spearman']:.3f}), "
                    f"Prolif_rho={full_ut['proliferation_drug_retention_spearman']:.3f}"
                ),
            )
        )

    overall_verdict = "FAIL" if any(g.status == "FAIL" for g in gates) else "PASS"

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "model_id": model_id,
        "is_synthetic": bool(is_synthetic),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "num_layers": int(num_layers),
        "kv_shared_start": int(kv_shared_start),
        "layout": layout,
        "nuisance_target": nuisance_mode,
        "nuisance_resolution": nuisance_resolution,
        "lora_config": {
            "r": lora_meta["r"],
            "alpha": lora_meta["alpha"],
            "target_layers": lora_meta["target_layers"],
            "n_wrapped_modules": lora_meta["n_wrapped_modules"],
            "n_trainable_params": lora_meta["n_trainable_params"],
            "n_frozen_params": lora_meta["n_frozen_params"],
            "zero_init_max_diff": lora_zero_init_max_diff,
            "embedding_freeze": embed_freeze,
        },
        "nuisance_subspace": {
            "v_nuis_l1_rank": int(subspaces["v_nuis_l1"].shape[1]),
            "v_nuis_l2_rank": int(subspaces["v_nuis_l2"].shape[1]),
            "u_proj_l1_rank": int(subspaces["u_proj_l1"].shape[1]),
            "u_proj_l2_rank": int(subspaces["u_proj_l2"].shape[1]),
            "meta_l1": subspaces["nuisance_meta_l1"],
            "meta_l2": subspaces["nuisance_meta_l2"],
        },
        "train_config": {
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "lambda_jmrs": float(lambda_jmrs),
            "lambda_anti_prod": float(lambda_anti_prod),
            "lambda_hsic": float(lambda_hsic),
            "lambda_adv": float(lambda_adv),
            "lambda_pair": float(lambda_pair),
            "n_rademacher": int(n_rademacher),
            "n_adv_steps": int(n_adv_steps),
            "n_train_samples": len(train_samples),
            "n_eval_samples": len(eval_samples),
            "seed": int(seed),
        },
        "arms": arms_results,
        "lora_weights_path": str(lora_weights_path),
        "gates": [dataclasses.asdict(g) for g in gates],
        "overall_verdict": overall_verdict,
    }
    atomic_write_json(out_dir / "stage3_summary.json", summary)
    return summary


# ===========================================================================
# 8. Synthetic Dryrun & Live `google/cellgemma-e4b` Dataset Builders
# ===========================================================================


def _build_synthetic_samples(
    model: nn.Module,
    *,
    device: str,
    seed: int,
    n_train: int = 24,
    n_eval_ood: int = 16,
) -> tuple[list[Stage3Sample], list[Stage3Sample], torch.Tensor]:
    """Construct deterministic mini-Gemma4 prompts mirroring lexical, cancer-cycle, IL6, and oncology splits."""
    rng = np.random.default_rng(int(seed) + 55)
    gene_ids = torch.arange(128, 240, device=device, dtype=torch.long)  # 112 synthetic gene tokens
    plus_tok = 4
    minus_tok = 5
    seq_body_len = 24

    # Distinct token signatures mirroring real CellGemma prompt geometry:
    # [Drug name (early, global-routed)] [SMILES/mech] [Source (A549 cancer vs PBMC, near Target)] [+]
    lex_on_toks = [10, 11, 12]
    lex_off_toks = [13, 14, 15]
    cancer_toks = [20, 21, 22, 23, 20, 21]
    pbmc_toks = [24, 25, 26, 27, 24, 25]

    def _make_sample(
        sid: str,
        split: str,
        drug_label: str,
        mech_toks: list[int],
        y_lex: int,
        y_cancer: int,
        pair_key: str | None,
        is_prolif: bool = False,
        is_zeroshot_il6: bool = False,
    ) -> Stage3Sample:
        lex_t = lex_on_toks if y_lex == 1 else lex_off_toks
        ctx_t = cancer_toks if y_cancer == 1 else pbmc_toks
        noise = rng.integers(40, 120, size=seq_body_len - len(lex_t) - len(ctx_t) - len(mech_toks)).tolist()
        body = lex_t + mech_toks + noise + ctx_t
        ids_up = torch.tensor([body + [plus_tok]], device=device, dtype=torch.long)
        ids_dn = torch.tensor([body + [minus_tok]], device=device, dtype=torch.long)
        # Clean SMILES-only / neutral context reference logits from untouched base model
        clean_body = lex_off_toks + mech_toks + noise + pbmc_toks
        c_up = torch.tensor([clean_body + [plus_tok]], device=device, dtype=torch.long)
        c_dn = torch.tensor([clean_body + [minus_tok]], device=device, dtype=torch.long)
        with torch.no_grad():
            _, _, ref_s = _compute_two_branch_gene_logits(model, c_up, c_dn, gene_ids)
        return Stage3Sample(
            sample_id=sid,
            split=split,
            drug_or_ligand=drug_label,
            input_ids_up=ids_up,
            input_ids_dn=ids_dn,
            y_lex=int(y_lex),
            y_cancer=int(y_cancer),
            pair_key=pair_key,
            is_proliferation_drug=is_prolif,
            is_zeroshot_il6=is_zeroshot_il6,
            nuisance_token_indices=[0, 1, 2, seq_body_len - 2, seq_body_len - 1],
            ref_signed_scores=ref_s[0].detach().cpu(),
        )

    train_samples: list[Stage3Sample] = []
    # Include the 3 oncology proliferation drugs in training (cancer assay) for pharmacology residualization
    for idx, onco_name in enumerate(PROLIFERATION_ONCOLOGY_DRUGS):
        mech = [30 + idx, 33 + idx, 36 + idx]
        train_samples.append(
            _make_sample(
                f"tr_prolif_{onco_name}", "train", onco_name, mech,
                y_lex=1, y_cancer=1, pair_key=None, is_prolif=True,
            )
        )

    n_pairs = max(4, (n_train - len(train_samples)) // 2)
    for p_idx in range(n_pairs):
        mech = [60 + (p_idx % 12), 75 + (p_idx % 12), 90 + (p_idx % 12)]
        y_can = p_idx % 2
        pk = f"tr_pair_{p_idx}"
        train_samples.append(
            _make_sample(f"tr_{p_idx}_name", "train", f"SYNTH_DRUG_{p_idx}", mech, y_lex=1, y_cancer=y_can, pair_key=pk)
        )
        train_samples.append(
            _make_sample(f"tr_{p_idx}_swap", "train", f"SYNTH_DRUG_{p_idx}", mech, y_lex=0, y_cancer=y_can, pair_key=pk)
        )

    eval_samples: list[Stage3Sample] = []
    # Held-out OOD unseen drugs (distinct mech tokens 95..118)
    n_eval_pairs = max(4, n_eval_ood // 2)
    for p_idx in range(n_eval_pairs):
        mech = [95 + (p_idx % 10), 106 + (p_idx % 10), 117]
        y_can = p_idx % 2
        pk = f"ev_pair_{p_idx}"
        eval_samples.append(
            _make_sample(
                f"ev_ood_{p_idx}_name", "eval_ood", f"UNSEEN_DRUG_{p_idx}", mech,
                y_lex=1, y_cancer=y_can, pair_key=pk,
            )
        )
        eval_samples.append(
            _make_sample(
                f"ev_ood_{p_idx}_swap", "eval_ood", f"UNSEEN_DRUG_{p_idx}", mech,
                y_lex=0, y_cancer=y_can, pair_key=pk,
            )
        )

    # Held-out proliferation oncology drugs (evaluating pharmacology preservation!)
    for idx, onco_name in enumerate(PROLIFERATION_ONCOLOGY_DRUGS):
        mech = [30 + idx, 33 + idx, 36 + idx]
        eval_samples.append(
            _make_sample(
                f"ev_prolif_{onco_name}", "eval_prolif", onco_name, mech,
                y_lex=idx % 2, y_cancer=1, pair_key=None, is_prolif=True,
            )
        )

    # Held-out zero-shot IL6 cytokine evaluation prompts
    for k in range(2):
        eval_samples.append(
            _make_sample(
                f"ev_il6_{k}", "eval_il6", "IL6", [122, 123, 124],
                y_lex=k, y_cancer=0, pair_key=None, is_zeroshot_il6=True,
            )
        )

    return train_samples, eval_samples, gene_ids


def _build_cellgemma_cytokine_prompt(
    *,
    ligand_symbol: str,
    kg_sentence: str,
    source_sentence: str,
    mean_global_sentence: str,
) -> str:
    """Exact Stage-0 winning cytokine prefix (`Cytokine: <kg_sentence>`, verified on Parse 10K IFNG)."""
    kg_clean = kg_sentence.strip()
    pert_block = (
        f"Cytokine: {kg_clean}"
        if kg_clean.upper().startswith(ligand_symbol.upper())
        else f"Cytokine: {ligand_symbol}\n{kg_clean}"
    )
    body = (
        f"{OFFICIAL_CELLGEMMA_PREAMBLE}\n\n"
        f"{pert_block}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"


def _build_real_cellgemma_samples(
    model: nn.Module,
    tokenizer: Any,
    model_id: str,
    *,
    device: str,
    max_train_drugs: int = 10,
) -> tuple[list[Stage3Sample], list[Stage3Sample], torch.Tensor]:
    """Build matched Tahoe A549 + Parse PBMC train/held-out prompts for live `google/cellgemma-e4b`."""
    from huggingface_hub import hf_hub_download

    ctrl_path = hf_hub_download(repo_id=model_id, filename="controls_sample.json")
    ctrl_data = json.loads(pathlib.Path(ctrl_path).read_text(encoding="utf-8"))

    # Tahoe A549 cancer baseline
    tahoe_block = ctrl_data["tahoe"]
    genes_tahoe = [g.upper() for g in tahoe_block["genes"]]
    a549_cell = tahoe_block["cells"][0]
    a549_source = str(a549_cell["prompt_sentence"])
    a549_expr = np.asarray(a549_cell["expression"], dtype=np.float32)

    mean_delta_path = hf_hub_download(repo_id=model_id, filename="decoders/tahoe/mean_delta_global.json")
    raw_deltas = json.loads(pathlib.Path(mean_delta_path).read_text(encoding="utf-8"))
    mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
    mean_vec = np.asarray([mean_deltas.get(g, 0.0) for g in genes_tahoe], dtype=np.float32)
    a549_base = np.maximum(0.0, a549_expr + mean_vec)
    a549_top_idx = [i for i in np.argsort(a549_base)[::-1] if a549_base[i] > 0.0][:1000]
    a549_mean_global = " ".join(genes_tahoe[i] for i in a549_top_idx)

    # Parse healthy PBMC baseline (fallback to K562 / resting PBMC panel if parse block absent)
    if "parse" in ctrl_data and ctrl_data["parse"].get("cells"):
        pbmc_block = ctrl_data["parse"]
        pbmc_genes = [g.upper() for g in pbmc_block["genes"]]
        pbmc_cell = pbmc_block["cells"][0]
        pbmc_source = str(pbmc_cell["prompt_sentence"])
        pbmc_expr = np.asarray(pbmc_cell["expression"], dtype=np.float32)
        pbmc_md_path = hf_hub_download(repo_id=model_id, filename="decoders/parse/mean_delta_global.json")
        pbmc_raw_d = json.loads(pathlib.Path(pbmc_md_path).read_text(encoding="utf-8"))
        pbmc_d = {k.upper(): float(v) for k, v in pbmc_raw_d.items()}
        pbmc_base = np.maximum(0.0, pbmc_expr + np.asarray([pbmc_d.get(g, 0.0) for g in pbmc_genes], dtype=np.float32))
        pbmc_top = [i for i in np.argsort(pbmc_base)[::-1] if pbmc_base[i] > 0.0][:1000]
        pbmc_mean_global = " ".join(pbmc_genes[i] for i in pbmc_top)
    else:
        # Healthy PBMC marker-enriched baseline from controls_sample without cancer cell-cycle genes
        pbmc_tokens = [g for g in PBMC_RESTING_MARKERS] + [
            g for g in a549_source.split() if g.upper() not in set(CANCER_CELL_CYCLE_GENES)
        ]
        pbmc_source = " ".join(pbmc_tokens[:1000])
        pbmc_mean_global = pbmc_source

    # Complete canonical 19,881 HGNC gene vocabulary from kg_sentences.json
    kg_path = hf_hub_download(repo_id=model_id, filename="kg_sentences.json")
    kg_dict = json.loads(pathlib.Path(kg_path).read_text(encoding="utf-8"))
    vocab = tokenizer.get_vocab()
    gene_tids: list[int] = []
    seen_tids: set[int] = set()
    for sym in sorted(kg_dict.keys()):
        tid = vocab.get(sym.upper())
        if tid is not None and int(tid) not in seen_tids:
            seen_tids.add(int(tid))
            gene_tids.append(int(tid))
    gene_tids.sort()
    gene_ids = torch.tensor(gene_tids, device=device, dtype=torch.long)

    plus_id = int(tokenizer.convert_tokens_to_ids("+"))
    minus_id = int(tokenizer.convert_tokens_to_ids("-"))
    plus_t = torch.tensor([[plus_id]], device=device, dtype=torch.long)
    minus_t = torch.tensor([[minus_id]], device=device, dtype=torch.long)

    def _encode_pair(prompt_str: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        return torch.cat([ids, plus_t], dim=1), torch.cat([ids, minus_t], dim=1)

    def _encode_with_ref(
        *,
        sid: str,
        split: str,
        label: str,
        prompt_str: str,
        ref_prompt_str: str,
        y_lex: int,
        y_cancer: int,
        pair_key: str | None,
        is_prolif: bool = False,
        is_il6: bool = False,
    ) -> Stage3Sample:
        ids_up, ids_dn = _encode_pair(prompt_str)
        ref_up, ref_dn = _encode_pair(ref_prompt_str)
        with torch.no_grad():
            _, _, ref_s = _compute_two_branch_gene_logits(model, ref_up, ref_dn, gene_ids)
        return Stage3Sample(
            sample_id=sid,
            split=split,
            drug_or_ligand=label,
            input_ids_up=ids_up,
            input_ids_dn=ids_dn,
            y_lex=int(y_lex),
            y_cancer=int(y_cancer),
            pair_key=pair_key,
            is_proliferation_drug=is_prolif,
            is_zeroshot_il6=is_il6,
            nuisance_token_indices=[],
            ref_signed_scores=ref_s[0].detach().cpu(),
        )

    onco_set = set(PROLIFERATION_ONCOLOGY_DRUGS)
    onco_drugs = [d for d in TAHOE_VERIFIED_DRUGS if d["canonical"] in onco_set]
    other_drugs = [d for d in TAHOE_VERIFIED_DRUGS if d["canonical"] not in onco_set]
    n_tr_other = min(max(4, int(max_train_drugs)), len(other_drugs) - 4)
    train_drugs = other_drugs[:n_tr_other]
    eval_drugs = other_drugs[n_tr_other:]

    train_samples: list[Stage3Sample] = []
    eval_samples: list[Stage3Sample] = []

    # 1. Proliferation oncology anchors (Panobinostat, Trametinib, Dasatinib):
    #    train on 0.5 uM for pharmacology residualization; hold out 5 uM for retention eval
    for d in onco_drugs:
        p_tr = _build_cellgemma_drug_prompt(
            drug_name=d["canonical"], smiles=d["smiles"], concentration="0.5 uM",
            source_sentence=a549_source, mean_global_sentence=a549_mean_global,
        )
        train_samples.append(
            _encode_with_ref(
                sid=f"tr_prolif_{d['canonical']}", split="train", label=d["canonical"],
                prompt_str=p_tr, ref_prompt_str=p_tr, y_lex=1, y_cancer=1,
                pair_key=None, is_prolif=True,
            )
        )
        p_ev = _build_cellgemma_drug_prompt(
            drug_name=d["canonical"], smiles=d["smiles"], concentration="5.0 uM",
            source_sentence=a549_source, mean_global_sentence=a549_mean_global,
        )
        pk_onco = f"ev_prolif_pair_{d['canonical']}" if d["canonical"] == "Dasatinib" else None
        eval_samples.append(
            _encode_with_ref(
                sid=f"ev_prolif_{d['canonical']}", split="eval_prolif", label=d["canonical"],
                prompt_str=p_ev, ref_prompt_str=p_ev, y_lex=1, y_cancer=1,
                pair_key=pk_onco, is_prolif=True,
            )
        )
        # Track Stage-0 outlier lexical flip (`Dasatinib` 36.1% flip) across all 4 arms
        if d["canonical"] == "Dasatinib":
            p_ev_swap = _build_cellgemma_drug_prompt(
                drug_name="Trametinib", smiles=d["smiles"], concentration="5.0 uM",
                source_sentence=a549_source, mean_global_sentence=a549_mean_global,
            )
            eval_samples.append(
                _encode_with_ref(
                    sid="ev_prolif_Dasatinib_swap", split="eval_ood", label="Dasatinib",
                    prompt_str=p_ev_swap, ref_prompt_str=p_ev, y_lex=0, y_cancer=1,
                    pair_key=pk_onco, is_prolif=False,
                )
            )

    # 2. Matched Name+SMILES vs Swapped-Name+SMILES pairs (Tahoe A549 vs PBMC baseline)
    all_names = [d["canonical"] for d in TAHOE_VERIFIED_DRUGS]

    def _add_drug_split(drugs_list: Sequence[dict[str, str]], split_name: str, dest: list[Stage3Sample]) -> None:
        for idx, d in enumerate(drugs_list):
            dname = d["canonical"]
            smi = d["smiles"]
            swap_name = all_names[(all_names.index(dname) + 3) % len(all_names)]
            use_cancer = idx % 2
            src_sent = a549_source if use_cancer == 1 else pbmc_source
            mg_sent = a549_mean_global if use_cancer == 1 else pbmc_mean_global

            p_ref = _build_cellgemma_drug_prompt(
                drug_name=None, smiles=smi, concentration="0.5 uM",
                source_sentence=src_sent, mean_global_sentence=mg_sent,
            )
            p_both = _build_cellgemma_drug_prompt(
                drug_name=dname, smiles=smi, concentration="0.5 uM",
                source_sentence=src_sent, mean_global_sentence=mg_sent,
            )
            p_swap = _build_cellgemma_drug_prompt(
                drug_name=swap_name, smiles=smi, concentration="0.5 uM",
                source_sentence=src_sent, mean_global_sentence=mg_sent,
            )
            pk = f"{split_name}_pair_{dname}"
            dest.append(
                _encode_with_ref(
                    sid=f"{split_name}_{dname}_both", split=split_name, label=dname,
                    prompt_str=p_both, ref_prompt_str=p_ref, y_lex=1, y_cancer=use_cancer, pair_key=pk,
                )
            )
            dest.append(
                _encode_with_ref(
                    sid=f"{split_name}_{dname}_swap", split=split_name, label=dname,
                    prompt_str=p_swap, ref_prompt_str=p_ref, y_lex=0, y_cancer=use_cancer, pair_key=pk,
                )
            )

    _add_drug_split(train_drugs, "train", train_samples)
    _add_drug_split(eval_drugs, "eval_ood", eval_samples)

    # 3. Parse PBMC healthy cytokine controls (train on IFNG/TNF/IL10; zero-shot hold-out IL6!)
    for lig in ("IFNG", "TNF", "IL10", "IFNB1"):
        kg_s = str(kg_dict.get(lig, lig))
        p_lig = _build_cellgemma_cytokine_prompt(
            ligand_symbol=lig, kg_sentence=kg_s,
            source_sentence=pbmc_source, mean_global_sentence=pbmc_mean_global,
        )
        train_samples.append(
            _encode_with_ref(
                sid=f"tr_pbmc_{lig}", split="train", label=lig,
                prompt_str=p_lig, ref_prompt_str=p_lig, y_lex=0, y_cancer=0, pair_key=None,
            )
        )

    il6_sym = MODE_A_PARSE_LIGANDS["IL-6"]
    p_il6 = _build_cellgemma_cytokine_prompt(
        ligand_symbol=il6_sym, kg_sentence=str(kg_dict.get(il6_sym, il6_sym)),
        source_sentence=pbmc_source, mean_global_sentence=pbmc_mean_global,
    )
    eval_samples.append(
        _encode_with_ref(
            sid="ev_zeroshot_IL6", split="eval_il6", label=il6_sym,
            prompt_str=p_il6, ref_prompt_str=p_il6, y_lex=0, y_cancer=0,
            pair_key=None, is_il6=True,
        )
    )

    return train_samples, eval_samples, gene_ids


# ===========================================================================
# 9. CLI Entrypoint
# ===========================================================================


def main() -> None:
    configure_blas_threads(8)
    parser = argparse.ArgumentParser(description="CW1 Stage-3 J-MRS Mechanistic Reliance Shaping Runner.")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Run real mini Gemma4ForCausalLM dryrun")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", type=str, default="float32", choices=("float32", "bfloat16"))
    parser.add_argument(
        "--nuisance-target",
        type=str,
        default="auto",
        choices=("auto", "lexical_name", "cancer_cycle_assay"),
    )
    parser.add_argument("--stage0-summary", type=pathlib.Path, default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--target-layers", type=str, default="default")
    parser.add_argument("--steps", type=int, default=None, help="LoRA steps per arm (default: 4 synthetic, 24 live)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-jmrs", type=float, default=0.25)
    parser.add_argument("--lambda-anti-prod", type=float, default=0.50)
    parser.add_argument("--lambda-hsic", type=float, default=1.00)
    parser.add_argument("--lambda-adv", type=float, default=0.25)
    parser.add_argument("--lambda-pair", type=float, default=0.50)
    parser.add_argument("--n-rademacher", type=int, default=2)
    parser.add_argument("--n-adv-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    dtype = _parse_dtype(args.dtype)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    s0_path = args.stage0_summary
    if s0_path is None:
        for cand in (args.out_dir / "stage0_summary.json", args.out_dir.parent / "stage0_summary.json"):
            if cand.exists():
                s0_path = cand
                break
    nuisance_mode, nuisance_res = resolve_nuisance_target(args.nuisance_target, s0_path)

    if args.dryrun_synthetic:
        model = build_synthetic_gemma4_e4b(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=12,
            sliding_window=8,
            num_kv_shared_layers=6,
            hidden_size_per_layer_input=16,
            final_logit_softcapping=30.0,
            seed=args.seed,
            dtype=dtype,
            device=args.device,
        )
        train_samples, eval_samples, gene_ids = _build_synthetic_samples(
            model, device=args.device, seed=args.seed,
        )
        steps = 4 if args.steps is None else int(args.steps)
        model_id_label = "synthetic/mini-gemma4-e4b"
    else:
        if args.device == "cpu":
            raise RuntimeError(
                "Refusing to run 15.46 GB google/cellgemma-e4b Stage-3 LoRA shaping on laptop CPU. "
                "Use --dryrun-synthetic locally, or run on Colab Ultra / AWS GPU."
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        load_kwargs: dict[str, Any] = {"dtype": dtype}
        if "use_kernels" in inspect.signature(PreTrainedModel.from_pretrained).parameters:
            load_kwargs["use_kernels"] = False
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(args.device).eval()
        train_samples, eval_samples, gene_ids = _build_real_cellgemma_samples(
            model, tokenizer, args.model_id, device=args.device,
        )
        steps = 24 if args.steps is None else int(args.steps)
        model_id_label = args.model_id

    summary = run_stage3_pipeline(
        model=model,
        model_id=model_id_label,
        is_synthetic=bool(args.dryrun_synthetic),
        device=args.device,
        dtype=dtype,
        train_samples=train_samples,
        eval_samples=eval_samples,
        gene_ids=gene_ids,
        nuisance_mode=nuisance_mode,
        nuisance_resolution=nuisance_res,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_layers_spec=args.target_layers,
        steps=steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_jmrs=args.lambda_jmrs,
        lambda_anti_prod=args.lambda_anti_prod,
        lambda_hsic=args.lambda_hsic,
        lambda_adv=args.lambda_adv,
        lambda_pair=args.lambda_pair,
        n_rademacher=args.n_rademacher,
        n_adv_steps=args.n_adv_steps,
        out_dir=args.out_dir,
        seed=args.seed,
        resume=args.resume,
    )

    print(
        f"[CW1 Stage-3] verdict={summary['overall_verdict']} "
        f"nuisance={summary['nuisance_target']} "
        f"trainable={summary['lora_config']['n_trainable_params']:,} "
        f"saved={args.out_dir / 'stage3_summary.json'}",
        flush=True,
    )
    if summary["overall_verdict"] == "FAIL":
        raise SystemExit(1)


__all__ = [
    "CANCER_CELL_CYCLE_GENES",
    "FP32MasterAdamW",
    "LEACEEraser",
    "LinearLoRA",
    "PBMC_RESTING_MARKERS",
    "PROLIFERATION_ONCOLOGY_DRUGS",
    "QuadraticMLPAdversary",
    "STAGE3_ARMS",
    "Stage3Sample",
    "attach_gemma4_lora",
    "build_projection_subspace_u",
    "compute_auroc",
    "eval_stratified_cv_l3_quad_mlp_probe",
    "eval_stratified_cv_linear_probe",
    "extract_lora_state_dict",
    "extract_representations_and_scores",
    "fit_linear_probe",
    "get_lora_parameters",
    "load_lora_state_dict",
    "reset_lora",
    "residualize_against_pharmacology",
    "resolve_nuisance_target",
    "resolve_stage3_layer_layout",
    "run_stage3_pipeline",
    "score_linear_probe",
    "stratified_kfold_indices",
    "verify_embedding_freeze",
]


if __name__ == "__main__":
    main()
