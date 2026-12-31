"""V6-Exp4 — E1 Intervention Identification, Controlled Sensitivity Contrasts & 1L/4L Bridges.

Implements ALL Audit-Gate-0 locked specifications from `V6_MASTER_PLAN.md` (§2, §2.4, §3.5):
  1. Strict pure-FP32 (`allow_tf32=False`, matmul precision `highest`) + exact FP64 KL,
     energy, spectral gain, bisection, QR, ANOVA, and bootstrap reductions.
  2. Dependency-hashed atomic shard caching (`shards_v6_exp4/`) hashing config,
     `v6_exp4_e1_intervention_identification.py`, `v6_common.py`, backend flags,
     resolved HF commit SHA, and disjoint WikiText tensor SHA-256s.
  3. Exact `191`-token scored support (`0..T-2`, matching `logits[:, :-1, :]` and leaving
     position `T-1` bit-exact untouched in EVERY hook), explicit `191-vs-192` parity audit
     on `OLMo-3-7B` final, AND zero-extra-forward-pass position-0 BOS/sink diagnostic
     (`kl_no_pos0`, `rot_over_nat_no_pos0`, `pos0_energy_share`, `pos0_kl_share`) on EVERY arm.
  4. Full 4-checkpoint dense coverage on `OLMo-3-7B` (`stage1-step0, 4000, 28000, 1413814`)
     and `Pythia-6.9B` (`step0, 512, 2000, 143000`), `layers=[4,12,20,28]`, `K=5`,
     `N_cal=N_eval=64`, `T=192`, `pad_count==0`, `article_overlap==0`, with exact suffix-layer
     execution gated by `assert_parity_gate` (`max_abs_kl < 1e-6`, `rms_logit < 1e-5`,
     `max_abs_logit < 5e-5`; loud fallback to full forward pass if violated).
  5. 6-Arm Fixed-Support Identification Matrix (`native`, `rot_raw`, `rot_EM_prefix`,
     `rot_FS_ActEM`, `rot_FS_WriteEM`, `rot_FS_PostNormEM` [OLMo-3 nonmonotone dense-scan
     + 60-step FP64 bisection with explicit `no_bracket_in_search` flag; Pythia `N=id`
     asserted & Arm 6 runs `rot_FS_WriteEM_PerTok`], plus `rot_FS_PostNormEM_PerTok` on
     `OLMo-3` final), PLUS native & rotated dose curves (`alpha in {0.25, 0.50, 1.00}`) on
     both `OLMo-3` final and `Pythia-6.9B` final.
  6. Controlled sensitivity contrasts for native `cond_mean` vs `zero` on BOTH `OLMo-3` final
     and `Pythia-6.9B` final: `nat_cond_xfit_mu` (5-fold article-cross-fitted bulk mean),
     `nat_cond_oracle_eval_mu`, `nat_cond_scaled_to_zero_write`,
     `nat_cond_scaled_to_zero_postnorm` (OLMo-3), `nat_cond_pertok_to_zero_postnorm`/`write`,
     `nat_zero_plus_perm_mu_write_matched` (`K=3` seeds `{7,8,9}`, pre-norm & OLMo-3 post-norm),
     `nat_dc_only`, plus full FP64 diagnostics (`E_act, E_write, E_post`, Rayleigh gain
     `G_W_down`, `chi_cross`, radial/tangential split, exact 3-term pre-norm DC bias identity
     asserted `< 1e-9`, cal-vs-eval drift, `Q1..Q5` token-norm quintiles).
  7. Layer-aware vs tuple-aware approximate uncertainty decomposition: full `(layer, rot_k,
     block_i)` KL tensors + article cluster IDs, article-conditional bootstrap (`B=10,000`),
     across-rotation `SD`/`SE`/`[min, max]` + independent-layer `MoL` rotation SE,
     approximate two-way crossed random-effects ANOVA on block-count-weighted delta-method
     linearized ratios (`f_art, f_rot, f_int`) + Satterthwaite joint t-CI, layer-aware `MoL`
     pigeonhole bootstrap vs tuple-aware `4L` bootstrap, fixed-peak & reselected-peak frequencies.
  8. Matched 1L vs 4L Bridges:
     - Bridge A: `Pythia-160M` (`step512`, `step143000`, `[2,5,8,10]`, `K=5`) `1L` & simultaneous
       `4L` across `zero`, `cond_mean`, and legacy `uncond_mean`, logging live downstream writes.
     - Bridge B1: `OLMoE-1B-7B-0924` (`step1220000-tokens5117B`, `[2,6,10,14]`) pure-FP32
       Gate-0 parity (`< 1e-4`), `1L` & `4L` across `IE_haar` (`K=5`), `IE_fwht` (`K=3`), and
       `LW_fwht` (`K=3`, never called Haar!) matching summed routed expert write including
       cross-expert interference terms.
     - Bridge B2: Matched simultaneous `4L` dense 7B comparators (`OLMo-3-7B` final &
       `Pythia-6.9B` final, `[4,12,20,28]`, `K=5`, zero extra model load).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.stats import t as _scipy_student_t
except ImportError:
    _scipy_student_t = None

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter, _norm_eps
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    V6_COMMON_PATH,
    assert_parity_gate,
    atomic_write_json,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    generate_haar_orthogonal_fp64_to_fp32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    kl_div_from_logits_fp64,
    load_verified_cache,
    post_rmsnorm_write_sq_from_6scalars,
    sha256_json_obj,
    solve_scale_nonmonotone,
)


# ---------------------------------------------------------------------------
# 0. Pure-Python Student-t PPF Fallback & Zero-SciPy Guarded v5 Imports
# ---------------------------------------------------------------------------

def _betacf_pure(a: float, b: float, x: float, max_iter: int = 500, eps: float = 3e-15) -> float:
    """Lentz continued fraction for the regularized incomplete beta function."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return float(h)


def _betainc_uv_pure(a: float, b: float, u: float, z: float) -> float:
    """Regularized incomplete beta I_u(a, b) with explicit z = 1 - u to prevent cancellation."""
    if u <= 0.0:
        return 0.0
    if z <= 0.0 or u >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(u)
        + b * math.log(z)
    )
    bt = math.exp(log_bt)
    if u < (a + 1.0) / (a + b + 2.0):
        return float(bt * _betacf_pure(a, b, u) / a)
    return float(1.0 - bt * _betacf_pure(b, a, z) / b)


def _norm_ppf_pure(p: float) -> float:
    """Exact pure-Python inverse standard normal CDF via math.erfc bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_norm_ppf_pure(1.0 - p)
    target_erfc = 2.0 * (1.0 - p)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    lo = 0.0
    hi = 1.0
    while math.erfc(hi * inv_sqrt2) > target_erfc and hi < 64.0:
        lo = hi
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid * inv_sqrt2) > target_erfc:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return float(0.5 * (lo + hi))


def _student_t_ppf_pure(p: float, df: float) -> float:
    """Exact pure-Python Student-t quantile using regularized incomplete beta + Cornish-Fisher."""
    pf = float(p)
    nu = float(df)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {pf}")
    if not (math.isfinite(nu) and nu > 0.0):
        raise ValueError(f"df must be finite and positive, got {nu}")
    if pf == 0.5:
        return 0.0
    if pf < 0.5:
        return -_student_t_ppf_pure(1.0 - pf, nu)
    if nu == 1.0:
        return float(math.tan(math.pi * (pf - 0.5)))
    if nu == 2.0:
        return float((2.0 * pf - 1.0) * math.sqrt(2.0 / max(4.0 * pf * (1.0 - pf), 1e-300)))
    if nu >= 1e6:
        z0 = _norm_ppf_pure(pf)
        z2 = z0 * z0
        g1 = (z2 * z0 + z0) / 4.0
        g2 = (5.0 * z2 * z2 * z0 + 16.0 * z2 * z0 + 3.0 * z0) / 96.0
        g3 = (3.0 * (z2 ** 3) * z0 + 19.0 * (z2 ** 2) * z0 + 17.0 * z2 * z0 - 15.0 * z0) / 384.0
        g4 = (
            79.0 * (z2 ** 4) * z0
            + 776.0 * (z2 ** 3) * z0
            + 1482.0 * (z2 ** 2) * z0
            - 1920.0 * z2 * z0
            - 945.0 * z0
        ) / 92160.0
        return float(z0 + g1 / nu + g2 / (nu ** 2) + g3 / (nu ** 3) + g4 / (nu ** 4))

    target_i = 2.0 * pf - 1.0
    half_nu = 0.5 * nu

    def _half_cdf(t_val: float) -> float:
        t2 = t_val * t_val
        denom = nu + t2
        u = t2 / denom
        z = nu / denom
        return _betainc_uv_pure(0.5, half_nu, u, z)

    lo = 0.0
    hi = 1.0
    while _half_cdf(hi) < target_i and hi < 1e15:
        lo = hi
        hi *= 2.0
    for _ in range(95):
        mid = 0.5 * (lo + hi)
        if _half_cdf(mid) < target_i:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * max(1.0, hi):
            break
    return float(0.5 * (lo + hi))


def student_t_ppf(p: float, df: float) -> float:
    """Student-t inverse CDF using scipy when installed, else exact pure-Python fallback."""
    if _scipy_student_t is not None:
        return float(_scipy_student_t.ppf(float(p), df=float(df)))
    return _student_t_ppf_pure(float(p), float(df))


try:
    from studies.clean_neuron_evolution.v5_physics.run_p2_arch_scale_moe import (
        OlmoeAdapter,
        fwht_fp32,
    )
except ImportError as _exc_p2:
    if "scipy" not in str(_exc_p2):
        raise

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

    class OlmoeAdapter:  # type: ignore[no-redef]
        """Zero-scipy fallback fp32 adapter for OlmoeForCausalLM & mock SwiGLU Sparse MoE models."""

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
                getattr(
                    gate0,
                    "norm_topk_prob",
                    getattr(mlp0, "norm_topk_prob", getattr(cfg, "norm_topk_prob", False)),
                )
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
            h_flat = h_post_norm.reshape(-1, self.d_model).to(torch.float32)
            w_gate = self.get_router_weight_fp32(layer).to(device=h_flat.device)
            router_logits = F.linear(h_flat, w_gate)
            router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
            top_k_weights, top_k_index = torch.topk(router_probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return top_k_weights, top_k_index

        def compute_moe_forward_fp32(self, layer: int, h_post_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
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


try:
    from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
        evict_hf_repo_cache,
    )
except ImportError as _exc_p3:
    if "scipy" not in str(_exc_p3):
        raise

    def _get_hf_hub_cache_dir_fallback() -> Path:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            return Path(HF_HUB_CACHE)
        except Exception:
            hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
            return Path(hf_home) / "hub"

    def evict_hf_repo_cache(repo_id: str) -> bool:
        cache_dir = _get_hf_hub_cache_dir_fallback()
        target = cache_dir / ("models--" + repo_id.replace("/", "--"))
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            return True
        return False


try:
    from studies.clean_neuron_evolution.v5_physics.v5_2_e1_law1_hardened import (
        build_energy_matched_mask,
        build_exact_rank_mask,
        compute_cond_bulk_mean_fp32,
        inspect_hf_checkpoint_provenance,
        load_disjoint_wikitext_splits,
        resolve_hf_commit_sha,
    )
except ImportError as _exc_v52:
    if "scipy" not in str(_exc_v52):
        raise

    _FALLBACK_TOP_HEADING_RE = re.compile(r"^= [^=].* =$")

    def _fallback_select_exact_k_from_threshold(
        values_flat: torch.Tensor,
        tau_tensor: torch.Tensor,
        k_select: int,
        tie_seed: int,
    ) -> Tuple[torch.Tensor, int]:
        n_total = int(values_flat.numel())
        if k_select <= 0:
            return torch.zeros(n_total, dtype=torch.bool, device=values_flat.device), 0
        if k_select >= n_total:
            return torch.ones(n_total, dtype=torch.bool, device=values_flat.device), 0
        mask_flat = values_flat < tau_tensor
        n_lt = int(mask_flat.sum().item())
        rem = int(k_select - n_lt)
        n_eq = 0
        if rem > 0:
            eq_idx = torch.nonzero(values_flat == tau_tensor, as_tuple=False).squeeze(-1)
            n_eq = int(eq_idx.numel())
            assert n_eq >= rem, (
                f"Boundary tie selection invariant failed: need rem={rem}, found n_eq={n_eq}"
            )
            if rem == n_eq:
                mask_flat[eq_idx] = True
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(tie_seed))
                perm = torch.randperm(n_eq, generator=gen)[:rem]
                if eq_idx.device.type != "cpu":
                    perm = perm.to(device=eq_idx.device)
                mask_flat[eq_idx[perm]] = True
        assert int(mask_flat.sum().item()) == k_select
        return mask_flat, n_eq

    def build_exact_rank_mask(
        abs_tensor: torch.Tensor,
        q: float,
        tie_seed: int,
    ) -> Tuple[torch.Tensor, float, float, int]:
        if not (0.0 <= float(q) <= 1.0):
            raise ValueError(f"q must be in [0, 1], got {q}")
        flat = abs_tensor.reshape(-1)
        n_total = int(flat.numel())
        if n_total == 0:
            raise ValueError("abs_tensor must be non-empty")
        assert bool(torch.isfinite(flat).all().item()), "abs_tensor contains non-finite values"
        k_mask = int(round(float(q) * n_total))
        if k_mask <= 0:
            return torch.zeros_like(abs_tensor, dtype=torch.bool), 0.0, 0.0, 0
        if k_mask >= n_total:
            return torch.ones_like(abs_tensor, dtype=torch.bool), float(flat.max().item()), 1.0, 0
        tau_t = torch.kthvalue(flat, k_mask).values
        mask_flat, n_eq = _fallback_select_exact_k_from_threshold(flat, tau_t, k_mask, tie_seed=tie_seed)
        return mask_flat.view_as(abs_tensor), float(tau_t.item()), float(k_mask) / float(n_total), int(n_eq)

    def build_energy_matched_mask(
        energy_tensor: torch.Tensor,
        target_energy: float,
        tie_seed: int,
        sort_key_tensor: Optional[torch.Tensor] = None,
        chunk_size: int = 4_000_000,
    ) -> Tuple[torch.Tensor, int, float, float, float]:
        flat_e = energy_tensor.reshape(-1)
        n_total = int(flat_e.numel())
        if n_total == 0:
            raise ValueError("energy_tensor must be non-empty")
        assert bool(torch.isfinite(flat_e).all().item()), "energy_tensor contains non-finite values"
        assert bool((flat_e >= 0).all().item()), "energy_tensor must be non-negative"
        if sort_key_tensor is not None:
            if sort_key_tensor.shape != energy_tensor.shape:
                raise ValueError(f"sort_key_tensor shape {tuple(sort_key_tensor.shape)} != {tuple(energy_tensor.shape)}")
            flat_key = sort_key_tensor.reshape(-1)
            assert bool(torch.isfinite(flat_key).all().item())
        else:
            flat_key = flat_e
        target = float(target_energy)
        if target <= 0.0:
            return torch.zeros_like(energy_tensor, dtype=torch.bool), 0, 0.0, 0.0, 0.0
        order: Optional[torch.Tensor] = None
        if sort_key_tensor is None:
            sorted_key = torch.msort(flat_e)
        else:
            sorted_key, order = torch.sort(flat_key, stable=True)
        running_sum = 0.0
        k_energy = n_total
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            chunk_e = (
                sorted_key[start:end].to(torch.float64)
                if order is None
                else flat_e[order[start:end]].to(torch.float64)
            )
            chunk_sum = float(chunk_e.sum().item())
            if running_sum + chunk_sum < target:
                running_sum += chunk_sum
                continue
            cs = running_sum + torch.cumsum(chunk_e, dim=0)
            idx = int(torch.searchsorted(cs, torch.tensor(target, dtype=torch.float64, device=cs.device)).item())
            idx = min(idx, int(chunk_e.numel()) - 1)
            e_hi = float(cs[idx].item())
            k_hi = start + idx + 1
            e_lo = float(cs[idx - 1].item()) if idx > 0 else running_sum
            k_lo = start + idx
            k_energy = k_lo if abs(e_lo - target) <= abs(e_hi - target) else k_hi
            break
        if k_energy <= 0:
            return torch.zeros_like(energy_tensor, dtype=torch.bool), 0, 0.0, 0.0, 1.0
        if k_energy >= n_total:
            mask = torch.ones_like(energy_tensor, dtype=torch.bool)
            achieved = sum(
                float(flat_e[s : min(s + chunk_size, n_total)].to(torch.float64).sum().item())
                for s in range(0, n_total, chunk_size)
            )
            return mask, n_total, 1.0, achieved, float(abs(achieved - target) / max(target, 1e-12))
        tau_key = sorted_key[k_energy - 1].clone()
        del sorted_key
        if order is not None:
            del order
        mask_flat, _ = _fallback_select_exact_k_from_threshold(flat_key, tau_key, k_energy, tie_seed=tie_seed)
        achieved = 0.0
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            m_c = mask_flat[start:end]
            if bool(m_c.any().item()):
                achieved += float(flat_e[start:end][m_c].to(torch.float64).sum().item())
        return mask_flat.view_as(energy_tensor), int(k_energy), float(k_energy) / float(n_total), achieved, float(abs(achieved - target) / max(target, 1e-12))

    def compute_cond_bulk_mean_fp32(
        act: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        d_mlp = int(act.shape[-1])
        a_2d = act.reshape(-1, d_mlp)
        m_2d = mask.reshape(-1, d_mlp)
        counts = m_2d.sum(dim=0, dtype=torch.int64)
        sums = torch.zeros(d_mlp, dtype=torch.float64, device=act.device)
        for c0 in range(0, d_mlp, 2048):
            c1 = min(c0 + 2048, d_mlp)
            sums[c0:c1] = (a_2d[:, c0:c1].to(torch.float64) * m_2d[:, c0:c1].to(torch.float64)).sum(dim=0)
        n_empty = int((counts == 0).sum().item())
        mu64 = torch.where(counts > 0, sums / counts.clamp_min(1).to(torch.float64), torch.zeros_like(sums))
        return mu64.to(torch.float32), n_empty

    def resolve_hf_commit_sha(model_id: str, revision: str) -> Optional[str]:
        try:
            import huggingface_hub
            info = huggingface_hub.model_info(model_id, revision=revision)
            sha = getattr(info, "sha", None)
            if sha:
                return str(sha)
        except Exception:
            pass
        return None

    def inspect_hf_checkpoint_provenance(
        model_id: str,
        revision: str,
        resolved_commit_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        prov: Dict[str, Any] = {
            "model_id": model_id,
            "revision": revision,
            "resolved_commit_sha": str(resolved_commit_sha) if resolved_commit_sha else resolve_hf_commit_sha(model_id, revision),
            "config_torch_dtype": None,
            "native_shard_dtypes": [],
        }
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(model_id, revision=prov["resolved_commit_sha"] or revision)
            cfg_dtype = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
            if cfg_dtype is not None:
                prov["config_torch_dtype"] = str(cfg_dtype)
        except Exception as exc:
            prov["config_inspect_error"] = str(exc)
        return prov

    def _fallback_tensor_sha256(tensor: torch.Tensor) -> str:
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.int64))
        h = hashlib.sha256()
        h.update(f"shape={arr.shape}|dtype=int64|".encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()

    def load_disjoint_wikitext_splits(
        tokenizer: Any,
        n_cal: int = 64,
        n_eval: int = 64,
        seq_len: int = 192,
        seed: int = 42,
    ) -> Dict[str, Any]:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        lines = [row["text"] for row in ds if isinstance(row.get("text"), str)]
        articles: List[Dict[str, Any]] = []
        cur_title: Optional[str] = None
        cur_lines: List[str] = []
        for raw_line in lines:
            st = raw_line.strip()
            if st and bool(_FALLBACK_TOP_HEADING_RE.match(st)):
                if cur_title is not None and cur_lines:
                    joined = "\n".join(cur_lines).strip()
                    if joined:
                        articles.append({"article_id": len(articles), "title": cur_title, "text": joined})
                cur_title = st
                cur_lines = [st]
            elif cur_title is not None and st:
                cur_lines.append(st)
        if cur_title is not None and cur_lines:
            joined = "\n".join(cur_lines).strip()
            if joined:
                articles.append({"article_id": len(articles), "title": cur_title, "text": joined})
        rng = np.random.default_rng(int(seed))
        shuffled = [articles[int(i)] for i in rng.permutation(len(articles))]
        mid = len(shuffled) // 2
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_int = int(pad_id) if pad_id is not None else None
        eos_int = int(eos_id) if eos_id is not None else None
        use_eos = eos_int is not None and (pad_int is None or eos_int != pad_int)

        def _pack(arts: Sequence[Dict[str, Any]], n_blks: int) -> Tuple[torch.Tensor, List[int], int]:
            per_art: List[Tuple[int, List[List[int]]]] = []
            for a in arts:
                raw_ids = tokenizer.encode(str(a["text"]), add_special_tokens=False)
                ids = [int(t) for t in raw_ids if pad_int is None or int(t) != pad_int]
                if not ids:
                    continue
                if use_eos and eos_int is not None:
                    ids.append(eos_int)
                nf = len(ids) // seq_len
                if nf > 0:
                    per_art.append((int(a["article_id"]), [ids[i * seq_len : (i + 1) * seq_len] for i in range(nf)]))
            sel_b: List[List[int]] = []
            sel_a: List[int] = []
            r_idx = 0
            while len(sel_b) < n_blks:
                prog = False
                for aid, blks in per_art:
                    if r_idx < len(blks):
                        sel_b.append(blks[r_idx])
                        sel_a.append(aid)
                        prog = True
                        if len(sel_b) >= n_blks:
                            break
                if not prog:
                    break
                r_idx += 1
            toks = torch.tensor(sel_b, dtype=torch.long)
            pc = int((toks == pad_int).sum().item()) if pad_int is not None else 0
            assert pc == 0
            return toks, sel_a, pc

        cal_ids, cal_aids, cal_pad = _pack(shuffled[:mid], n_cal)
        eval_ids, eval_aids, eval_pad = _pack(shuffled[mid:], n_eval)
        assert len(set(cal_aids) & set(eval_aids)) == 0
        return {
            "cal_ids": cal_ids,
            "eval_ids": eval_ids,
            "cal_article_ids": cal_aids,
            "eval_article_ids": eval_aids,
            "meta": {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-103-raw-v1",
                "split": "test",
                "seed": int(seed),
                "n_total_articles": len(articles),
                "n_cal_blocks": int(cal_ids.shape[0]),
                "n_eval_blocks": int(eval_ids.shape[0]),
                "seq_len": int(seq_len),
                "n_unique_cal_articles": len(set(cal_aids)),
                "n_unique_eval_articles": len(set(eval_aids)),
                "article_overlap": 0,
                "cal_pad_count": int(cal_pad),
                "eval_pad_count": int(eval_pad),
                "cal_ids_sha256": _fallback_tensor_sha256(cal_ids),
                "eval_ids_sha256": _fallback_tensor_sha256(eval_ids),
                "cal_article_ids": cal_aids,
                "eval_article_ids": eval_aids,
            },
        }


# ---------------------------------------------------------------------------
# 1. Constants, Model Specifications & Deterministic Seed Helpers
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
_STUDY_ROOT = SCRIPT_PATH.parents[1]
V5_2_E1_PATH = _STUDY_ROOT / "v5_physics" / "v5_2_e1_law1_hardened.py"
P2_MOE_PATH = _STUDY_ROOT / "v5_physics" / "run_p2_arch_scale_moe.py"
SCHEMA_VERSION: str = "v6_exp4_r1"

DEFAULT_Q: float = 0.922
DEFAULT_K_ROTATIONS: int = 5
DEFAULT_K_FWHT: int = 3
DEFAULT_N_CAL: int = 64
DEFAULT_N_EVAL: int = 64
DEFAULT_SEQ_LEN: int = 192
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_N_BOOT: int = 10_000
DEFAULT_SEED: int = 42

DOSE_ALPHAS: Tuple[float, ...] = (0.25, 0.50, 1.00)
PERM_MU_SEEDS: Tuple[int, ...] = (7, 8, 9)

IDENTITY_KL_GATE: float = 1e-7
MOE_IDENTITY_KL_GATE: float = 1e-6
MOE_PARITY_TOL: float = 1e-4
DC_IDENTITY_TOL: float = 1e-9
POSTNORM_ALPHA_MAX: float = 16.0
POSTNORM_N_BISECT: int = 60

ALL_MODULES: Tuple[str, ...] = (
    "olmo3",
    "pythia6.9b",
    "pythia160m_bridge",
    "olmoe_bridge",
)

V6_EXP4_SPECS: Dict[str, Dict[str, Any]] = {
    "olmo3": {
        "model_key": "olmo3-7b",
        "model_id": "allenai/Olmo-3-1025-7B",
        "checkpoints": [
            "stage1-step0",
            "stage1-step4000",
            "stage1-step28000",
            "stage1-step1413814",
        ],
        "final_ckpt": "stage1-step1413814",
        "layers": [4, 12, 20, 28],
        "modes": ["zero", "cond_mean"],
        "is_moe": False,
    },
    "pythia6.9b": {
        "model_key": "pythia-6.9b",
        "model_id": "EleutherAI/pythia-6.9b",
        "checkpoints": [
            "step0",
            "step512",
            "step2000",
            "step143000",
        ],
        "final_ckpt": "step143000",
        "layers": [4, 12, 20, 28],
        "modes": ["zero", "cond_mean"],
        "is_moe": False,
    },
    "pythia160m_bridge": {
        "model_key": "pythia-160m",
        "model_id": "EleutherAI/pythia-160m",
        "checkpoints": [
            "step512",
            "step143000",
        ],
        "final_ckpt": "step143000",
        "layers": [2, 5, 8, 10],
        "modes": ["zero", "cond_mean", "uncond_mean"],
        "is_moe": False,
    },
    "olmoe_bridge": {
        "model_key": "olmoe-1b-7b",
        "model_id": "allenai/OLMoE-1B-7B-0924",
        "checkpoints": [
            "step1220000-tokens5117B",
        ],
        "final_ckpt": "step1220000-tokens5117B",
        "layers": [2, 6, 10, 14],
        "modes": ["zero", "cond_mean"],
        "is_moe": True,
    },
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V6-Exp4] {msg}", flush=True)


def derive_seed(*parts: Any) -> int:
    """Deterministic 63-bit integer seed derived from arbitrary tuple of tags."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & ((1 << 63) - 1)


def _clear_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Exact 3-Stage Randomized FWHT (Never Called Haar!)
# ---------------------------------------------------------------------------

class RandomizedFWHT3Stage:
    """Exact orthogonal 3-stage randomized FWHT in O(D) for power-of-2 D.

    Operator:
        Q(x)   = H(P2(H(P1(H(x * d1) * d2)) * d3))
        Q^T(y) = H(P1^T(H(P2^T(H(y) * d3)) * d2)) * d1

    where H is the normalized Walsh-Hadamard transform (H = H^T = H^{-1}),
    d1, d2, d3 in {-1, +1}^D are i.i.d. Rademacher signs, and P1, P2 are
    uniformly random coordinate permutations. Strictly orthogonal (never
    described as Haar-distributed!).
    """

    ensemble_name: str = "3stage_randomized_fwht_not_haar"

    def __init__(self, dim: int, seed: int, device: Union[str, torch.device] = "cpu") -> None:
        self.dim = int(dim)
        self.seed = int(seed)
        self.device = torch.device(device)
        if self.dim <= 0 or (self.dim & (self.dim - 1)) != 0:
            raise ValueError(f"RandomizedFWHT3Stage requires power-of-2 dim, got {self.dim}")

        rng = np.random.default_rng(self.seed)
        d1 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
        d2 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
        d3 = rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32)
        p1 = rng.permutation(self.dim).astype(np.int64)
        p2 = rng.permutation(self.dim).astype(np.int64)
        inv_p1 = np.empty_like(p1)
        inv_p1[p1] = np.arange(self.dim, dtype=np.int64)
        inv_p2 = np.empty_like(p2)
        inv_p2[p2] = np.arange(self.dim, dtype=np.int64)

        self.d1 = torch.as_tensor(d1, dtype=torch.float32, device=self.device)
        self.d2 = torch.as_tensor(d2, dtype=torch.float32, device=self.device)
        self.d3 = torch.as_tensor(d3, dtype=torch.float32, device=self.device)
        self.p1 = torch.as_tensor(p1, dtype=torch.long, device=self.device)
        self.p2 = torch.as_tensor(p2, dtype=torch.long, device=self.device)
        self.inv_p1 = torch.as_tensor(inv_p1, dtype=torch.long, device=self.device)
        self.inv_p2 = torch.as_tensor(inv_p2, dtype=torch.long, device=self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = fwht_fp32(x.to(torch.float32) * self.d1)
        y = fwht_fp32(y[..., self.p1] * self.d2)
        y = fwht_fp32(y[..., self.p2] * self.d3)
        return y

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        x = fwht_fp32(y.to(torch.float32)) * self.d3
        x = x[..., self.inv_p2]
        x = fwht_fp32(x) * self.d2
        x = x[..., self.inv_p1]
        x = fwht_fp32(x) * self.d1
        return x

    def check_roundtrip_ortho(self, n_probes: int = 8) -> float:
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.seed + 1337) & ((1 << 63) - 1))
        x = torch.randn((n_probes, self.dim), generator=gen, dtype=torch.float32).to(self.device)
        y = self.forward(x)
        x_rec = self.inverse(y)
        err = float(
            (torch.linalg.norm((x_rec - x).to(torch.float64)) / torch.linalg.norm(x.to(torch.float64)).clamp_min(1e-30)).item()
        )
        norm_err = float(
            (abs(torch.linalg.norm(y.to(torch.float64)).item() - torch.linalg.norm(x.to(torch.float64)).item())
             / max(torch.linalg.norm(x.to(torch.float64)).item(), 1e-30))
        )
        max_err = max(err, norm_err)
        assert math.isfinite(max_err) and max_err < 1e-5, (
            f"3-stage FWHT orthogonality check FAILED (dim={self.dim}, seed={self.seed}): err={max_err:.3e}"
        )
        return max_err


# ---------------------------------------------------------------------------
# 3. Exact FP64 Energies, Post-RMSNorm Solvers & Mechanistic Diagnostics
# ---------------------------------------------------------------------------

def compute_uncond_mean_fp32(act: torch.Tensor) -> torch.Tensor:
    """Compute exact per-neuron unconditional corpus mean E[a_j] in fp64 -> fp32."""
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    n_tok = int(a_2d.shape[0])
    if n_tok == 0:
        return torch.zeros(d_mlp, dtype=torch.float32, device=act.device)
    sums = torch.zeros(d_mlp, dtype=torch.float64, device=act.device)
    col_chunk = 2048
    for c0 in range(0, d_mlp, col_chunk):
        c1 = min(c0 + col_chunk, d_mlp)
        sums[c0:c1] = a_2d[:, c0:c1].to(torch.float64).sum(dim=0)
    return (sums / float(n_tok)).to(torch.float32)


def extract_post_rmsnorm_params(
    post_norm: Optional[nn.Module],
    d_model: int,
    device: torch.device,
) -> Tuple[bool, Optional[torch.Tensor], float]:
    """Return `(is_identity_norm, gamma_fp64_on_device, eps)` for a post-MLP norm module."""
    if post_norm is None:
        return True, None, 0.0
    eps = _norm_eps(post_norm)
    w = getattr(post_norm, "weight", None)
    if w is None:
        gamma = torch.ones(d_model, dtype=torch.float64, device=device)
    else:
        gamma = w.detach().to(device=device, dtype=torch.float64)
    return False, gamma, float(eps)


def compute_6scalars_from_y_dy(
    y_base: torch.Tensor,
    dy: torch.Tensor,
    gamma_fp64: Optional[torch.Tensor],
    is_identity_norm: bool,
) -> Dict[str, np.ndarray]:
    """Compute exact fp64 per-token 6-scalars `(yy, yd, dd, uu, uv, vv)` of shape `[N, S]`."""
    y64 = y_base.to(torch.float64)
    d64 = dy.to(torch.float64)
    yy = torch.sum(y64 * y64, dim=-1).cpu().numpy()
    yd = torch.sum(y64 * d64, dim=-1).cpu().numpy()
    dd = torch.sum(d64 * d64, dim=-1).cpu().numpy()
    if is_identity_norm or gamma_fp64 is None:
        return {"yy": yy, "yd": yd, "dd": dd, "uu": yy, "uv": yd, "vv": dd}
    g = gamma_fp64.view(1, 1, -1)
    gy = y64 * g
    gd = d64 * g
    uu = torch.sum(gy * gy, dim=-1).cpu().numpy()
    uv = torch.sum(gy * gd, dim=-1).cpu().numpy()
    vv = torch.sum(gd * gd, dim=-1).cpu().numpy()
    return {"yy": yy, "yd": yd, "dd": dd, "uu": uu, "uv": uv, "vv": vv}


def compute_write_and_postnorm_stats(
    da: torch.Tensor,
    dy: torch.Tensor,
    y_base: torch.Tensor,
    gamma_fp64: Optional[torch.Tensor],
    eps: float,
    is_identity_norm: bool,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact fp64 activation, pre-norm write, post-norm write, pos0 shares & radial/tan split."""
    s = float(scale)
    d_model = int(y_base.shape[-1])
    da_sq_tok = torch.sum(da.to(torch.float64) ** 2, dim=-1).cpu().numpy() * (s * s)  # [N, S]
    e_act = float(np.sum(da_sq_tok))
    e_act_pos0 = float(np.sum(da_sq_tok[:, 0])) if da_sq_tok.shape[1] > 0 else 0.0

    sc = compute_6scalars_from_y_dy(y_base, dy, gamma_fp64, is_identity_norm)
    e_write_tok = np.maximum(0.0, (s * s) * sc["dd"])  # [N, S]
    e_write = float(np.sum(e_write_tok))
    e_write_pos0 = float(np.sum(e_write_tok[:, 0])) if e_write_tok.shape[1] > 0 else 0.0

    e_post_tok = post_rmsnorm_write_sq_from_6scalars(
        **sc,
        scale=s,
        d_model=d_model,
        eps=eps,
        is_identity_norm=is_identity_norm,
    )
    e_post = float(np.sum(e_post_tok))
    e_post_pos0 = float(np.sum(e_post_tok[:, 0])) if e_post_tok.shape[1] > 0 else 0.0

    # Radial vs tangential decomposition of dy relative to y_base (exact fp64)
    yy = sc["yy"]
    yd_s = s * sc["yd"]
    dd_s = e_write_tok
    rad_sq = np.where(yy > 1e-30, (yd_s * yd_s) / np.maximum(yy, 1e-30), 0.0)
    rad_sq = np.minimum(rad_sq, dd_s)
    tan_sq = np.maximum(0.0, dd_s - rad_sq)
    denom_rad = max(e_write, 1e-30)
    rad_frac = float(np.sum(rad_sq) / denom_rad)
    tan_frac = float(np.sum(tan_sq) / denom_rad)
    cos_denom = np.sqrt(np.maximum(yy * dd_s, 1e-30))
    valid_cos = (yy > 1e-30) & (dd_s > 1e-30)
    mean_cos = float(np.mean(yd_s[valid_cos] / cos_denom[valid_cos])) if np.any(valid_cos) else 0.0

    n_tok = int(da_sq_tok.size)
    g_w_down = float(e_write / max(e_act, 1e-30)) if e_act > 0.0 else 0.0

    return {
        "E_act": e_act,
        "E_write": e_write,
        "E_post": e_post,
        "pre_norm_write_rms": float(math.sqrt(e_write / max(n_tok, 1))),
        "post_norm_write_rms": float(math.sqrt(e_post / max(n_tok, 1))),
        "pos0_act_energy_share": float(e_act_pos0 / max(e_act, 1e-30)) if e_act > 0.0 else 0.0,
        "pos0_write_energy_share": float(e_write_pos0 / max(e_write, 1e-30)) if e_write > 0.0 else 0.0,
        "pos0_post_energy_share": float(e_post_pos0 / max(e_post, 1e-30)) if e_post > 0.0 else 0.0,
        "G_W_down": g_w_down,
        "radial_energy_frac": rad_frac,
        "tangential_energy_frac": tan_frac,
        "mean_cos_dy_y": mean_cos,
        "_scalars": sc,
        "_e_write_tok": e_write_tok,
        "_e_post_tok": e_post_tok,
        "_e_act_tok": da_sq_tok,
    }


def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def compute_chi_cross_fp64(
    coord_delta: torch.Tensor,
    W_eff: torch.Tensor,
    e_write: float,
) -> Dict[str, float]:
    """Compute cross-neuron write interference `chi_cross = S_write / S_write_diag` in fp64.

    `W_eff` has shape `[d_model, d_basis]` (native: `W_down`; rotated: `W_down @ R.T`).
    `S_write_diag = sum_j ||W_eff[:, j]||_2^2 * sum_{b,t} coord_delta[b, t, j]^2`.
    """
    d_basis = int(coord_delta.shape[-1])
    col_sq_norm = torch.sum(W_eff.to(torch.float64) ** 2, dim=0)  # [d_basis]
    cd_2d = coord_delta.reshape(-1, d_basis)
    s_diag = 0.0
    col_chunk = 2048
    for c0 in range(0, d_basis, col_chunk):
        c1 = min(c0 + col_chunk, d_basis)
        sum_sq_j = torch.sum(cd_2d[:, c0:c1].to(torch.float64) ** 2, dim=0)
        s_diag += float(torch.sum(col_sq_norm[c0:c1] * sum_sq_j).item())
    chi = float(e_write / max(s_diag, 1e-30)) if s_diag > 0.0 else 0.0
    return {
        "S_write": float(e_write),
        "S_write_diag": float(s_diag),
        "chi_cross": chi,
    }


def solve_global_postnorm_scale(
    scalars: Dict[str, np.ndarray],
    target_e_post: float,
    d_model: int,
    eps: float,
    is_identity_norm: bool,
    alpha_max: float = POSTNORM_ALPHA_MAX,
    n_bisect: int = POSTNORM_N_BISECT,
) -> Dict[str, Any]:
    """Solve global scale `alpha` matching total Post-RMSNorm write energy using Codex P0-2 contract."""
    if is_identity_norm:
        e_write = float(np.sum(scalars["dd"]))
        if target_e_post == 0.0:
            return {
                "scale": 0.0,
                "achieved": 0.0,
                "target": 0.0,
                "rel_err": 0.0,
                "status": "exact_zero",
                "valid_match": True,
                "validity_status": "valid",
                "bracket": [0.0, 0.0],
                "grid_max_val": 0.0,
                "postnorm_is_identity": True,
            }
        alpha = math.sqrt(float(target_e_post) / max(e_write, 1e-30)) if e_write > 0.0 else 0.0
        ach = (alpha * alpha) * e_write
        rel_err = abs(ach - target_e_post) / max(target_e_post, 1e-30)
        ok = (e_write > 0.0) and (rel_err <= 1e-6)
        return {
            "scale": float(alpha),
            "achieved": float(ach),
            "target": float(target_e_post),
            "rel_err": float(rel_err),
            "status": "matched" if ok else "no_bracket_in_search",
            "valid_match": bool(ok),
            "validity_status": "valid" if ok else "no_bracket_in_search_does_not_count",
            "bracket": [0.0, max(alpha, 1.0)] if ok else None,
            "grid_max_val": float(ach),
            "postnorm_is_identity": True,
        }

    def _eval_fn(s: float) -> float:
        return float(
            np.sum(
                post_rmsnorm_write_sq_from_6scalars(
                    **scalars,
                    scale=s,
                    d_model=d_model,
                    eps=eps,
                    is_identity_norm=False,
                )
            )
        )

    sol = solve_scale_nonmonotone(
        eval_fn=_eval_fn,
        target=float(target_e_post),
        alpha_max=float(alpha_max),
        n_bisect=int(n_bisect),
        rel_tol=1e-6,
    )
    valid = sol["status"] in ("matched", "exact_zero")
    sol["valid_match"] = bool(valid)
    sol["validity_status"] = "valid" if valid else f"{sol['status']}_does_not_count"
    sol["postnorm_is_identity"] = False
    return sol


def solve_pertok_postnorm_scales(
    scalars: Dict[str, np.ndarray],
    target_e_post_tok: np.ndarray,
    d_model: int,
    eps: float,
    is_identity_norm: bool,
    alpha_max: float = POSTNORM_ALPHA_MAX,
    n_bisect: int = POSTNORM_N_BISECT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Vectorized exact fp64 per-token Post-RMSNorm (or Pre-LN write) scale solver.

    Uses the exact same dense pre-scan grid + 60-step fp64 bisection smallest-crossing
    contract as `solve_scale_nonmonotone`, vectorized over all `M = N * S` tokens.
    """
    tgt = np.asarray(target_e_post_tok, dtype=np.float64)
    orig_shape = tgt.shape
    tgt_flat = tgt.reshape(-1)
    n_tok = int(tgt_flat.size)

    if is_identity_norm:
        dd_flat = np.asarray(scalars["dd"], dtype=np.float64).reshape(-1)
        zero_tgt = tgt_flat <= 0.0
        zero_dd = (dd_flat <= 1e-30) & (~zero_tgt)
        scales = np.where(
            zero_tgt,
            0.0,
            np.where(dd_flat > 1e-30, np.sqrt(np.maximum(tgt_flat, 0.0) / np.maximum(dd_flat, 1e-30)), 0.0),
        )
        ach = (scales * scales) * dd_flat
        tot_tgt = float(np.sum(tgt_flat))
        tot_ach = float(np.sum(ach))
        rel_err = float(abs(tot_ach - tot_tgt) / max(tot_tgt, 1e-30)) if tot_tgt > 0.0 else 0.0
        n_no_bracket = int(np.sum(zero_dd))
        meta = {
            "n_tokens": n_tok,
            "n_no_bracket_tokens": n_no_bracket,
            "frac_no_bracket_tokens": float(n_no_bracket / max(n_tok, 1)),
            "target_total": tot_tgt,
            "achieved_total": tot_ach,
            "rel_err_total": rel_err,
            "scale_mean": float(np.mean(scales)),
            "scale_median": float(np.median(scales)),
            "scale_min": float(np.min(scales)),
            "scale_max": float(np.max(scales)),
            "valid_match": bool(n_no_bracket == 0 and rel_err <= 1e-6),
            "validity_status": "valid" if (n_no_bracket == 0 and rel_err <= 1e-6) else "no_bracket_in_search_does_not_count",
            "postnorm_is_identity": True,
        }
        return scales.reshape(orig_shape), meta

    # Build exact same dense grid as v6_common.solve_scale_nonmonotone
    g_small = np.linspace(0.0, 2.0, 81)
    g_tiny = np.geomspace(1e-5, 0.025, 20)
    if alpha_max > 2.0:
        g_big = np.geomspace(2.0, float(alpha_max), 48)[1:]
        grid = np.unique(np.concatenate([g_tiny, g_small, g_big]))
    else:
        grid = np.unique(np.concatenate([g_tiny, np.linspace(0.0, float(alpha_max), 81)]))

    yy = np.asarray(scalars["yy"], dtype=np.float64).reshape(-1)
    yd = np.asarray(scalars["yd"], dtype=np.float64).reshape(-1)
    dd = np.asarray(scalars["dd"], dtype=np.float64).reshape(-1)
    uu = np.asarray(scalars["uu"], dtype=np.float64).reshape(-1)
    uv = np.asarray(scalars["uv"], dtype=np.float64).reshape(-1)
    vv = np.asarray(scalars["vv"], dtype=np.float64).reshape(-1)

    inv_r0 = 1.0 / np.sqrt(yy / float(d_model) + float(eps))  # [M]

    def _eval_vec(s_arr: np.ndarray, idx: Optional[np.ndarray] = None) -> np.ndarray:
        if idx is None:
            yy_s = np.maximum(0.0, yy + 2.0 * s_arr * yd + (s_arr * s_arr) * dd)
            inv_rs = 1.0 / np.sqrt(yy_s / float(d_model) + float(eps))
            a = inv_rs - inv_r0
            b = s_arr * inv_rs
            return np.maximum(0.0, (a * a) * uu + 2.0 * (a * b) * uv + (b * b) * vv)
        yy_i = yy[idx]
        yd_i = yd[idx]
        dd_i = dd[idx]
        uu_i = uu[idx]
        uv_i = uv[idx]
        vv_i = vv[idx]
        ir0_i = inv_r0[idx]
        yy_s = np.maximum(0.0, yy_i + 2.0 * s_arr * yd_i + (s_arr * s_arr) * dd_i)
        inv_rs = 1.0 / np.sqrt(yy_s / float(d_model) + float(eps))
        a = inv_rs - ir0_i
        b = s_arr * inv_rs
        return np.maximum(0.0, (a * a) * uu_i + 2.0 * (a * b) * uv_i + (b * b) * vv_i)

    # Evaluate on dense grid [M, G]
    n_grid = int(grid.size)
    vals = np.empty((n_tok, n_grid), dtype=np.float64)
    for gi, g_s in enumerate(grid):
        vals[:, gi] = _eval_vec(np.full(n_tok, float(g_s), dtype=np.float64))

    v0 = vals[:, :-1]
    v1 = vals[:, 1:]
    t_col = tgt_flat[:, None]
    cross = ((v0 <= t_col) & (t_col <= v1)) | ((v0 >= t_col) & (t_col >= v1))
    has_cross = np.any(cross, axis=1)
    first_idx = np.argmax(cross, axis=1)

    scales = np.zeros(n_tok, dtype=np.float64)
    zero_mask = tgt_flat <= 0.0
    solve_mask = has_cross & (~zero_mask)
    no_bracket_mask = (~has_cross) & (~zero_mask)

    if np.any(no_bracket_mask):
        nb_idx = np.nonzero(no_bracket_mask)[0]
        best_g = np.argmin(np.abs(vals[nb_idx] - tgt_flat[nb_idx, None]), axis=1)
        scales[nb_idx] = grid[best_g]

    if np.any(solve_mask):
        s_idx = np.nonzero(solve_mask)[0]
        fi = first_idx[s_idx]
        lo = grid[fi].copy()
        hi = grid[fi + 1].copy()
        f_lo = vals[s_idx, fi]
        f_hi = vals[s_idx, fi + 1]
        inc = f_hi >= f_lo
        tgt_s = tgt_flat[s_idx]
        for _ in range(int(n_bisect)):
            mid = 0.5 * (lo + hi)
            f_mid = _eval_vec(mid, idx=s_idx)
            go_right = np.where(inc, f_mid < tgt_s, f_mid > tgt_s)
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
        scales[s_idx] = 0.5 * (lo + hi)

    ach = _eval_vec(scales)
    tot_tgt = float(np.sum(tgt_flat))
    tot_ach = float(np.sum(ach))
    rel_err = float(abs(tot_ach - tot_tgt) / max(tot_tgt, 1e-30)) if tot_tgt > 0.0 else 0.0
    n_no_bracket = int(np.sum(no_bracket_mask))
    meta = {
        "n_tokens": n_tok,
        "n_no_bracket_tokens": n_no_bracket,
        "frac_no_bracket_tokens": float(n_no_bracket / max(n_tok, 1)),
        "target_total": tot_tgt,
        "achieved_total": tot_ach,
        "rel_err_total": rel_err,
        "scale_mean": float(np.mean(scales)),
        "scale_median": float(np.median(scales)),
        "scale_min": float(np.min(scales)),
        "scale_max": float(np.max(scales)),
        "valid_match": bool(n_no_bracket == 0 and rel_err <= 1e-6),
        "validity_status": "valid" if (n_no_bracket == 0 and rel_err <= 1e-6) else "no_bracket_in_search_does_not_count",
        "postnorm_is_identity": False,
    }
    return scales.reshape(orig_shape), meta


def compute_dc_bias_3term_identity_fp64(
    dy_zero: torch.Tensor,
    dy_dc: torch.Tensor,
    dy_cond: torch.Tensor,
    tol: float = DC_IDENTITY_TOL,
) -> Dict[str, Any]:
    """Verify exact 3-term pre-norm DC bias identity `||u + v||^2 = ||u||^2 + 2<u,v> + ||v||^2`.

    Here `u = W_down (-m * a)` (`dy_zero`), `v = W_down (+m * mu)` (`dy_dc`).
    Asserts algebraic identity residual `< tol` (`1e-9`) in `fp64` AND reports the
    `fp32` linearity gap between `dy_cond` and `u + v`.
    """
    u64 = dy_zero.to(torch.float64)
    v64 = dy_dc.to(torch.float64)
    uv_sum = u64 + v64
    norm_u_sq = float(torch.sum(u64 * u64).item())
    norm_v_sq = float(torch.sum(v64 * v64).item())
    cross_2uv = float(2.0 * torch.sum(u64 * v64).item())
    lhs = float(torch.sum(uv_sum * uv_sum).item())
    rhs = norm_u_sq + cross_2uv + norm_v_sq
    denom = max(lhs, norm_u_sq + norm_v_sq, 1e-30)
    rel_residual = float(abs(lhs - rhs) / denom)
    assert math.isfinite(rel_residual) and rel_residual < float(tol), (
        f"3-term DC bias identity FAILED: rel_residual={rel_residual:.3e} >= {tol:.1e}"
    )

    c64 = dy_cond.to(torch.float64)
    norm_cond_fp32_sq = float(torch.sum(c64 * c64).item())
    fp32_linearity_rel_err = float(abs(norm_cond_fp32_sq - lhs) / max(lhs, 1e-30))
    cos_uv = float((0.5 * cross_2uv) / max(math.sqrt(max(norm_u_sq * norm_v_sq, 0.0)), 1e-30))

    return {
        "norm_u_sq_zero": norm_u_sq,
        "cross_2uv": cross_2uv,
        "norm_v_sq_dc": norm_v_sq,
        "lhs_u_plus_v_sq": lhs,
        "rhs_3term_sum": rhs,
        "rel_residual": rel_residual,
        "identity_gate_pass": bool(rel_residual < float(tol)),
        "norm_cond_fp32_sq": norm_cond_fp32_sq,
        "fp32_linearity_rel_err": fp32_linearity_rel_err,
        "cos_u_v": cos_uv,
        "cond_over_zero_write_energy": float(lhs / max(norm_u_sq, 1e-30)) if norm_u_sq > 0.0 else 0.0,
    }


def compute_cal_eval_drift_fp64(
    mu_cal: torch.Tensor,
    act_eval: torch.Tensor,
    mask_eval: torch.Tensor,
    W_eff: torch.Tensor,
) -> Dict[str, float]:
    """Measure calibration-vs-eval bulk-mean drift in both activation space and write space."""
    mu_eval, n_empty_eval = compute_cond_bulk_mean_fp32(act_eval, mask_eval)
    mc = mu_cal.to(device=W_eff.device, dtype=torch.float64)
    me = mu_eval.to(device=W_eff.device, dtype=torch.float64)
    diff = mc - me
    norm_mc = float(torch.linalg.norm(mc).item())
    norm_me = float(torch.linalg.norm(me).item())
    norm_diff = float(torch.linalg.norm(diff).item())
    cos_act = float(torch.dot(mc, me).item() / max(norm_mc * norm_me, 1e-30)) if (norm_mc > 0 and norm_me > 0) else 0.0

    W64 = W_eff.to(torch.float64)
    w_mc = torch.matmul(W64, mc)
    w_me = torch.matmul(W64, me)
    w_diff = w_mc - w_me
    wn_mc = float(torch.linalg.norm(w_mc).item())
    wn_me = float(torch.linalg.norm(w_me).item())
    wn_diff = float(torch.linalg.norm(w_diff).item())
    cos_w = float(torch.dot(w_mc, w_me).item() / max(wn_mc * wn_me, 1e-30)) if (wn_mc > 0 and wn_me > 0) else 0.0

    return {
        "mu_cal_l2": norm_mc,
        "mu_eval_l2": norm_me,
        "mu_drift_l2": norm_diff,
        "mu_drift_rel": float(norm_diff / max(norm_me, 1e-30)) if norm_me > 0.0 else 0.0,
        "mu_cos": cos_act,
        "write_mu_cal_l2": wn_mc,
        "write_mu_eval_l2": wn_me,
        "write_mu_drift_l2": wn_diff,
        "write_mu_drift_rel": float(wn_diff / max(wn_me, 1e-30)) if wn_me > 0.0 else 0.0,
        "write_mu_cos": cos_w,
        "n_empty_bulk_neurons_eval": int(n_empty_eval),
    }


def compute_quintile_diagnostics(
    act_norm_tok: np.ndarray,
    kl_zero_tok: np.ndarray,
    kl_cond_tok: np.ndarray,
    e_write_zero_tok: np.ndarray,
    e_write_cond_tok: np.ndarray,
    e_post_zero_tok: np.ndarray,
    e_post_cond_tok: np.ndarray,
) -> Dict[str, Any]:
    """Partition scored tokens into Q1..Q5 quintiles by ||a_t||_2 and summarize cond_mean vs zero."""
    norms = np.asarray(act_norm_tok, dtype=np.float64).reshape(-1)
    kz = np.asarray(kl_zero_tok, dtype=np.float64).reshape(-1)
    kc = np.asarray(kl_cond_tok, dtype=np.float64).reshape(-1)
    wz = np.asarray(e_write_zero_tok, dtype=np.float64).reshape(-1)
    wc = np.asarray(e_write_cond_tok, dtype=np.float64).reshape(-1)
    pz = np.asarray(e_post_zero_tok, dtype=np.float64).reshape(-1)
    pc = np.asarray(e_post_cond_tok, dtype=np.float64).reshape(-1)

    n = int(norms.size)
    order = np.argsort(norms, kind="mergesort")
    splits = np.array_split(order, 5)
    out: Dict[str, Any] = {}
    for qi, idx in enumerate(splits, start=1):
        if idx.size == 0:
            continue
        m_kz = float(np.mean(kz[idx]))
        m_kc = float(np.mean(kc[idx]))
        out[f"Q{qi}"] = {
            "n_tokens": int(idx.size),
            "act_norm_mean": float(np.mean(norms[idx])),
            "act_norm_min": float(np.min(norms[idx])),
            "act_norm_max": float(np.max(norms[idx])),
            "kl_zero_mean": m_kz,
            "kl_cond_mean": m_kc,
            "kl_cond_minus_zero": float(m_kc - m_kz),
            "kl_cond_over_zero": float(m_kc / max(m_kz, 1e-12)),
            "E_write_zero_per_tok": float(np.mean(wz[idx])),
            "E_write_cond_per_tok": float(np.mean(wc[idx])),
            "E_post_zero_per_tok": float(np.mean(pz[idx])),
            "E_post_cond_per_tok": float(np.mean(pc[idx])),
        }
    return {"n_tokens": n, "quintiles": out}


def build_5fold_article_xfit_folds(
    eval_article_ids: Sequence[int],
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """Build deterministic K-fold article-grouped CV splits with hard zero-overlap assertion."""
    art_ids = np.asarray(eval_article_ids, dtype=np.int64)
    unique_arts = np.unique(art_ids)
    n_unique = int(unique_arts.size)
    eff_folds = min(int(n_folds), n_unique)
    if eff_folds < 2:
        raise ValueError(f"Need >= 2 unique eval articles for cross-fitting, got {n_unique}")

    rng = np.random.default_rng(int(seed) + 9001)
    # Sort by descending block count with randomized tie-breaking for balanced folds
    counts = np.array([int(np.sum(art_ids == a)) for a in unique_arts], dtype=np.int64)
    tie_jitter = rng.random(n_unique)
    order = np.lexsort((tie_jitter, -counts))
    ordered_arts = unique_arts[order]

    fold_articles: List[List[int]] = [[] for _ in range(eff_folds)]
    for idx_i, a in enumerate(ordered_arts.tolist()):
        fold_articles[idx_i % eff_folds].append(int(a))

    folds: List[Dict[str, Any]] = []
    covered: List[int] = []
    for f in range(eff_folds):
        val_set = set(fold_articles[f])
        train_set = set(int(a) for a in unique_arts.tolist()) - val_set
        assert val_set.isdisjoint(train_set), f"Article leakage detected in CV fold {f}!"
        val_blocks = [i for i, a in enumerate(art_ids.tolist()) if int(a) in val_set]
        train_blocks = [i for i, a in enumerate(art_ids.tolist()) if int(a) in train_set]
        assert set(art_ids[val_blocks].tolist()).isdisjoint(set(art_ids[train_blocks].tolist()))
        covered.extend(val_blocks)
        folds.append({
            "fold": int(f),
            "val_articles": sorted(val_set),
            "train_articles": sorted(train_set),
            "val_blocks": val_blocks,
            "train_blocks": train_blocks,
        })
    assert sorted(covered) == list(range(int(art_ids.size))), "CV folds do not partition all eval blocks!"
    return folds


# ---------------------------------------------------------------------------
# 4. Approximate Uncertainty Decomposition (Two-Way ANOVA + Bootstraps)
# ---------------------------------------------------------------------------

def _cluster_sums_matrix(
    arr_k_n: np.ndarray,
    inv: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Aggregate `[..., N]` into `[..., G]` cluster sums in fp64."""
    lead_shape = arr_k_n.shape[:-1]
    n_blocks = int(arr_k_n.shape[-1])
    flat = arr_k_n.reshape(-1, n_blocks)
    out = np.zeros((flat.shape[0], n_clusters), dtype=np.float64)
    for row_i in range(flat.shape[0]):
        out[row_i] = np.bincount(inv, weights=flat[row_i], minlength=n_clusters)
    return out.reshape(lead_shape + (n_clusters,))


def _satterthwaite_two_way_from_ms(
    ms_art: float,
    df_art: float,
    ms_rot: float,
    df_rot: float,
    ms_int: float,
    df_int: float,
    n_art: int,
    n_rot: int,
) -> Dict[str, Any]:
    """Compute method-of-moments variance components and Satterthwaite df for crossed `(G, K)`."""
    sigma2_int = max(0.0, float(ms_int))
    sigma2_art = max(0.0, (float(ms_art) - float(ms_int)) / max(float(n_rot), 1.0))
    sigma2_rot = max(0.0, (float(ms_rot) - float(ms_int)) / max(float(n_art), 1.0))

    v_art = sigma2_art / max(float(n_art), 1.0)
    v_rot = sigma2_rot / max(float(n_rot), 1.0)
    v_int = sigma2_int / max(float(n_art * n_rot), 1.0)
    v_tot = v_art + v_rot + v_int

    if v_tot > 0.0:
        f_art = v_art / v_tot
        f_rot = v_rot / v_tot
        f_int = v_int / v_tot
    else:
        f_art = f_rot = f_int = 0.0

    # Satterthwaite df handling boundary truncation cleanly
    art_pos = (ms_art > ms_int) and (df_art > 0.0)
    rot_pos = (ms_rot > ms_int) and (df_rot > 0.0)
    if art_pos and rot_pos:
        num = (ms_art + ms_rot - ms_int) ** 2
        den = (
            (ms_art ** 2) / max(df_art, 1e-12)
            + (ms_rot ** 2) / max(df_rot, 1e-12)
            + (ms_int ** 2) / max(df_int, 1e-12)
        )
        nu_satt = float(num / max(den, 1e-30))
    elif art_pos and not rot_pos:
        nu_satt = float(df_art)
    elif rot_pos and not art_pos:
        nu_satt = float(df_rot)
    else:
        nu_satt = float(max(df_int, 1.0))

    nu_satt = float(max(1.0, nu_satt)) if math.isfinite(nu_satt) else 1.0
    t_crit = float(student_t_ppf(0.975, df=nu_satt))
    se_joint = float(math.sqrt(max(v_tot, 0.0)))
    return {
        "ms_art": float(ms_art),
        "ms_rot": float(ms_rot),
        "ms_int": float(ms_int),
        "df_art": float(df_art),
        "df_rot": float(df_rot),
        "df_int": float(df_int),
        "sigma2_art": float(sigma2_art),
        "sigma2_rot": float(sigma2_rot),
        "sigma2_int": float(sigma2_int),
        "v_art": float(v_art),
        "v_rot": float(v_rot),
        "v_int": float(v_int),
        "v_total": float(v_tot),
        "se_joint": se_joint,
        "f_art": float(f_art),
        "f_rot": float(f_rot),
        "f_int": float(f_int),
        "nu_satt": nu_satt,
        "t_crit_95": t_crit,
    }


def two_way_crossed_anova_from_table(Z: np.ndarray) -> Dict[str, Any]:
    """Exact two-way crossed random-effects ANOVA on a `[G, K]` observation table."""
    Z64 = np.asarray(Z, dtype=np.float64)
    if Z64.ndim != 2:
        raise ValueError(f"Expected 2D [G, K] table, got shape {Z64.shape}")
    G, K = int(Z64.shape[0]), int(Z64.shape[1])
    point = float(np.mean(Z64))
    if G < 2 or K < 2:
        return {
            "uncertainty_label": "approximate",
            "method": "approximate_two_way_crossed_anova_satterthwaite",
            "G": G,
            "K": K,
            "point": point,
            "se_joint": 0.0,
            "ci95_satt": [point, point],
            "f_art": 0.0,
            "f_rot": 0.0,
            "f_int": 0.0,
            "sigma2_art": 0.0,
            "sigma2_rot": 0.0,
            "sigma2_int": 0.0,
            "nu_satt": 1.0,
            "t_crit_95": float(student_t_ppf(0.975, df=1.0)),
        }

    row_means = np.mean(Z64, axis=1)  # [G]
    col_means = np.mean(Z64, axis=0)  # [K]
    ms_art = float(K * np.sum((row_means - point) ** 2) / float(G - 1))
    ms_rot = float(G * np.sum((col_means - point) ** 2) / float(K - 1))
    resid = Z64 - row_means[:, None] - col_means[None, :] + point
    ms_int = float(np.sum(resid * resid) / float((G - 1) * (K - 1)))

    satt = _satterthwaite_two_way_from_ms(
        ms_art=ms_art,
        df_art=float(G - 1),
        ms_rot=ms_rot,
        df_rot=float(K - 1),
        ms_int=ms_int,
        df_int=float((G - 1) * (K - 1)),
        n_art=G,
        n_rot=K,
    )
    half = satt["t_crit_95"] * satt["se_joint"]
    return {
        "uncertainty_label": "approximate",
        "method": "approximate_two_way_crossed_anova_satterthwaite",
        "G": G,
        "K": K,
        "point": point,
        **satt,
        "ci95_satt": [float(point - half), float(point + half)],
    }


def linearize_ratio_table_gk(
    kl_rot_k_n: np.ndarray,
    kl_nat_n: np.ndarray,
    article_ids: Sequence[int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build block-count-weighted delta-method linearized `[G, K]` table for ratio `mean(rot)/mean(nat)`.

    Properties verified analytically & in unit tests:
      - Grand mean of Z equals `mean_k(mean(rot_k)/mean(nat))` identically.
      - Column mean `mean_g Z[g, k]` equals `mean(rot_k) / mean(nat)` identically.
      - Row mean `mean_k Z[g, k]` gives exact cluster-sandwich variance across unequal `n_g`.
    """
    rot = np.asarray(kl_rot_k_n, dtype=np.float64)
    nat = np.asarray(kl_nat_n, dtype=np.float64)
    art = np.asarray(article_ids, dtype=np.int64)
    K, N = int(rot.shape[0]), int(rot.shape[1])
    assert nat.shape == (N,) and art.shape == (N,)

    uniq_art, inv = np.unique(art, return_inverse=True)
    G = int(uniq_art.size)
    n_g = np.bincount(inv, minlength=G).astype(np.float64)

    X_k_g = _cluster_sums_matrix(rot, inv, G)  # [K, G]
    Y_g = _cluster_sums_matrix(nat, inv, G)  # [G]
    bar_Y = float(np.sum(Y_g) / max(float(N), 1.0))
    bar_X_k = np.sum(X_k_g, axis=1) / max(float(N), 1.0)  # [K]
    r_k = bar_X_k / max(bar_Y, 1e-12)
    r_hat = float(np.mean(r_k))

    # Z[g, k] = r_hat + (G / (N * bar_Y)) * (X[k, g] - r_hat * Y[g])
    scale = float(G) / max(float(N) * max(bar_Y, 1e-12), 1e-30)
    Z = r_hat + scale * (X_k_g.T - r_hat * Y_g[:, None])  # [G, K]

    sd_rot = float(np.std(r_k, ddof=1)) if K > 1 else 0.0
    se_rot = float(sd_rot / math.sqrt(float(K))) if K > 0 else 0.0
    meta = {
        "G": G,
        "K": K,
        "N": N,
        "n_g": [int(x) for x in n_g.tolist()],
        "point": r_hat,
        "per_rotation_ratio": [float(x) for x in r_k.tolist()],
        "rot_only_sd": sd_rot,
        "rot_only_se": se_rot,
        "rot_min": float(np.min(r_k)),
        "rot_max": float(np.max(r_k)),
    }
    return Z, meta


def two_way_crossed_anova_ratio(
    kl_rot_k_n: np.ndarray,
    kl_nat_n: np.ndarray,
    article_ids: Sequence[int],
) -> Dict[str, Any]:
    """Single-layer or simultaneous-4L approximate two-way crossed ANOVA + Satterthwaite CI."""
    Z, meta = linearize_ratio_table_gk(kl_rot_k_n, kl_nat_n, article_ids)
    anova = two_way_crossed_anova_from_table(Z)
    return {
        **anova,
        "per_rotation_ratio": meta["per_rotation_ratio"],
        "rot_only_sd": meta["rot_only_sd"],
        "rot_only_se": meta["rot_only_se"],
        "rot_min": meta["rot_min"],
        "rot_max": meta["rot_max"],
        "cluster_sizes": meta["n_g"],
    }


def two_way_crossed_anova_mol(
    kl_rot_l_k_n: np.ndarray,
    kl_nat_l_n: np.ndarray,
    article_ids: Sequence[int],
) -> Dict[str, Any]:
    """Layer-aware approximate two-way crossed ANOVA for `MoL` and `RoM` across `L` independent layers.

    Articles are shared across layers (capturing cross-layer article correlation); rotations are
    independent across layers (yielding `se_rot_mol_indep = sqrt(sum_l s_l^2 / K) / L` and
    combined Satterthwaite df for rotation & interaction terms).
    """
    rot = np.asarray(kl_rot_l_k_n, dtype=np.float64)
    nat = np.asarray(kl_nat_l_n, dtype=np.float64)
    L, K, N = int(rot.shape[0]), int(rot.shape[1]), int(rot.shape[2])
    assert nat.shape == (L, N)

    Z_layers: List[np.ndarray] = []
    per_layer_stats: List[Dict[str, Any]] = []
    y_means = np.zeros(L, dtype=np.float64)
    for l in range(L):
        Z_l, meta_l = linearize_ratio_table_gk(rot[l], nat[l], article_ids)
        Z_layers.append(Z_l)
        per_layer_stats.append({**two_way_crossed_anova_from_table(Z_l), **meta_l})
        y_means[l] = float(np.mean(nat[l]))

    G = int(Z_layers[0].shape[0])

    def _combine_weighted(weights: np.ndarray, label: str, point_val: float, z_art_g: np.ndarray) -> Dict[str, Any]:
        w = np.asarray(weights, dtype=np.float64)
        w2 = w * w
        # Article MS on shared cluster influence vector
        ms_art = float(K * np.var(z_art_g, ddof=1)) if G >= 2 else 0.0
        df_art = float(max(G - 1, 1))

        # Independent-layer rotation & interaction mean squares
        ms_rot_terms = np.array([w2[l] * per_layer_stats[l]["ms_rot"] for l in range(L)], dtype=np.float64)
        ms_int_terms = np.array([w2[l] * per_layer_stats[l]["ms_int"] for l in range(L)], dtype=np.float64)
        ms_rot = float(np.sum(ms_rot_terms))
        ms_int = float(np.sum(ms_int_terms))

        df_rot_single = float(max(K - 1, 1))
        df_int_single = float(max((G - 1) * (K - 1), 1))
        df_rot = (
            float((ms_rot ** 2) / np.sum((ms_rot_terms ** 2) / df_rot_single))
            if ms_rot > 0.0
            else df_rot_single
        )
        df_int = (
            float((ms_int ** 2) / np.sum((ms_int_terms ** 2) / df_int_single))
            if ms_int > 0.0
            else df_int_single
        )

        satt = _satterthwaite_two_way_from_ms(
            ms_art=ms_art,
            df_art=df_art,
            ms_rot=ms_rot,
            df_rot=df_rot,
            ms_int=ms_int,
            df_int=df_int,
            n_art=G,
            n_rot=K,
        )
        half = satt["t_crit_95"] * satt["se_joint"]
        rot_sds = np.array([per_layer_stats[l]["rot_only_sd"] for l in range(L)], dtype=np.float64)
        se_rot_indep = float(math.sqrt(float(np.sum(w2 * (rot_sds ** 2) / max(float(K), 1.0)))))
        return {
            "uncertainty_label": "approximate",
            "method": f"approximate_layer_aware_two_way_anova_{label}",
            "L": L,
            "G": G,
            "K": K,
            "point": float(point_val),
            "se_rot_indep": se_rot_indep,
            **satt,
            "ci95_satt": [float(point_val - half), float(point_val + half)],
        }

    # MoL: equal weights 1/L
    w_mol = np.full(L, 1.0 / float(L), dtype=np.float64)
    z_art_mol = np.mean([np.mean(Z_l, axis=1) for Z_l in Z_layers], axis=0)
    point_mol = float(np.mean([s["point"] for s in per_layer_stats]))
    mol_anova = _combine_weighted(w_mol, "MoL", point_mol, z_art_mol)
    mol_anova["se_rot_mol_indep"] = mol_anova["se_rot_indep"]

    # RoM: natural layer denominator weights w_l = mean(nat_l) / sum(mean(nat))
    sum_y = max(float(np.sum(y_means)), 1e-12)
    w_rom = y_means / sum_y
    point_rom = float(np.mean(rot) / max(float(np.mean(nat)), 1e-12))
    # Exact cluster-level influence for RoM across layers
    uniq_art, inv = np.unique(np.asarray(article_ids, dtype=np.int64), return_inverse=True)
    x_bar_all = np.mean(rot, axis=(0, 1))  # [N]
    y_all = np.mean(nat, axis=0)  # [N]
    Xg_all = _cluster_sums_matrix(x_bar_all, inv, G)
    Yg_all = _cluster_sums_matrix(y_all, inv, G)
    bar_Y_all = max(float(np.mean(nat)), 1e-12)
    z_art_rom = point_rom + (float(G) / (float(N) * bar_Y_all)) * (Xg_all - point_rom * Yg_all)
    rom_anova = _combine_weighted(w_rom, "RoM", point_rom, z_art_rom)

    return {
        "MoL": mol_anova,
        "RoM": rom_anova,
        "per_layer_rot_se": [float(s["rot_only_se"]) for s in per_layer_stats],
        "per_layer_rot_sd": [float(s["rot_only_sd"]) for s in per_layer_stats],
    }


def _summarize_boot_vec(samples: np.ndarray, point: float, label: str, method: str) -> Dict[str, Any]:
    s = np.asarray(samples, dtype=np.float64)
    return {
        "uncertainty_label": label,
        "method": method,
        "point": float(point),
        "se": float(np.std(s, ddof=1)) if s.size > 1 else 0.0,
        "ci95": [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))],
        "boot_mean": float(np.mean(s)),
        "boot_median": float(np.median(s)),
    }


def bootstrap_layer_aware_mol(
    kl_rot_l_k_n: np.ndarray,
    kl_nat_l_n: np.ndarray,
    article_ids: Sequence[int],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Article-conditional AND layer-aware pigeonhole bootstrap for 1L / MoL / RoM.

    In the layer-aware pigeonhole bootstrap:
      - `G` article clusters are resampled ONCE jointly across all `L` layers per draw.
      - `K` rotation indices are resampled INDEPENDENTLY within EACH layer `l = 0..L-1`.
    """
    rot = np.asarray(kl_rot_l_k_n, dtype=np.float64)
    nat = np.asarray(kl_nat_l_n, dtype=np.float64)
    art = np.asarray(article_ids, dtype=np.int64)
    L, K, N = int(rot.shape[0]), int(rot.shape[1]), int(rot.shape[2])
    uniq_art, inv = np.unique(art, return_inverse=True)
    G = int(uniq_art.size)
    n_g = np.bincount(inv, minlength=G).astype(np.float64)

    X_l_k_g = _cluster_sums_matrix(rot, inv, G)  # [L, K, G]
    Y_l_g = _cluster_sums_matrix(nat, inv, G)  # [L, G]
    X_l_bar_g = np.mean(X_l_k_g, axis=1)  # [L, G]

    # Point estimates
    obs_layer_r = np.sum(X_l_bar_g, axis=1) / np.maximum(np.sum(Y_l_g, axis=1), 1e-12 * N)
    obs_mol = float(np.mean(obs_layer_r))
    obs_rom = float(np.sum(X_l_bar_g) / max(float(np.sum(Y_l_g)), 1e-12 * N * L))

    rng = np.random.default_rng(int(seed))
    p_g = np.full(G, 1.0 / float(G), dtype=np.float64)
    p_k = np.full(K, 1.0 / float(K), dtype=np.float64)
    W_art = rng.multinomial(G, p_g, size=int(n_boot)).astype(np.float64)  # [B, G]
    denom_n = np.maximum(W_art @ n_g, 1.0)  # [B]

    # 1. Article-conditional (holding rotations fixed)
    den_b_l = np.einsum("bg,lg->bl", W_art, Y_l_g, optimize=True)  # [B, L]
    num_art_b_l = np.einsum("bg,lg->bl", W_art, X_l_bar_g, optimize=True)  # [B, L]
    r_art_b_l = num_art_b_l / np.maximum(den_b_l, 1e-12 * denom_n[:, None])
    mol_art_b = np.mean(r_art_b_l, axis=1)
    rom_art_b = np.sum(num_art_b_l, axis=1) / np.maximum(np.sum(den_b_l, axis=1), 1e-12 * denom_n * L)

    # 2. Layer-aware pigeonhole (independent rotation draws per layer l!)
    num_pig_b_l = np.zeros((int(n_boot), L), dtype=np.float64)
    for l in range(L):
        W_rot_l = rng.multinomial(K, p_k, size=int(n_boot)).astype(np.float64) / float(K)  # [B, K]
        # sum_{g, k} W_art[b, g] * W_rot_l[b, k] * X[l, k, g]
        wx = W_art @ X_l_k_g[l].T  # [B, K]
        num_pig_b_l[:, l] = np.sum(wx * W_rot_l, axis=1)
    r_pig_b_l = num_pig_b_l / np.maximum(den_b_l, 1e-12 * denom_n[:, None])
    mol_pig_b = np.mean(r_pig_b_l, axis=1)
    rom_pig_b = np.sum(num_pig_b_l, axis=1) / np.maximum(np.sum(den_b_l, axis=1), 1e-12 * denom_n * L)

    return {
        "n_boot": int(n_boot),
        "G": G,
        "K": K,
        "L": L,
        "article_conditional": {
            "MoL": _summarize_boot_vec(mol_art_b, obs_mol, "approximate", "approximate_article_conditional_bootstrap_MoL"),
            "RoM": _summarize_boot_vec(rom_art_b, obs_rom, "approximate", "approximate_article_conditional_bootstrap_RoM"),
            "per_layer": [
                _summarize_boot_vec(r_art_b_l[:, l], float(obs_layer_r[l]), "approximate", "approximate_article_conditional_bootstrap_1L")
                for l in range(L)
            ],
        },
        "layer_aware_pigeonhole": {
            "MoL": _summarize_boot_vec(mol_pig_b, obs_mol, "approximate", "approximate_layer_aware_pigeonhole_bootstrap_MoL"),
            "RoM": _summarize_boot_vec(rom_pig_b, obs_rom, "approximate", "approximate_layer_aware_pigeonhole_bootstrap_RoM"),
            "per_layer": [
                _summarize_boot_vec(r_pig_b_l[:, l], float(obs_layer_r[l]), "approximate", "approximate_pigeonhole_bootstrap_1L")
                for l in range(L)
            ],
        },
    }


def bootstrap_tuple_aware_4l(
    kl_rot_k_n: np.ndarray,
    kl_nat_n: np.ndarray,
    article_ids: Sequence[int],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Article-conditional AND tuple-aware pigeonhole bootstrap for simultaneous 4L interventions.

    Resamples whole observed rotation tuples `(Q_{1k}, ..., Q_{4k})` jointly — NEVER
    recombining unevaluated cross-layer tuples!
    """
    rot = np.asarray(kl_rot_k_n, dtype=np.float64)
    nat = np.asarray(kl_nat_n, dtype=np.float64)
    art = np.asarray(article_ids, dtype=np.int64)
    K, N = int(rot.shape[0]), int(rot.shape[1])
    uniq_art, inv = np.unique(art, return_inverse=True)
    G = int(uniq_art.size)
    n_g = np.bincount(inv, minlength=G).astype(np.float64)

    X_k_g = _cluster_sums_matrix(rot, inv, G)  # [K, G]
    Y_g = _cluster_sums_matrix(nat, inv, G)  # [G]
    X_bar_g = np.mean(X_k_g, axis=0)  # [G]
    obs_r = float(np.sum(X_bar_g) / max(float(np.sum(Y_g)), 1e-12 * N))

    rng = np.random.default_rng(int(seed))
    p_g = np.full(G, 1.0 / float(G), dtype=np.float64)
    p_k = np.full(K, 1.0 / float(K), dtype=np.float64)
    W_art = rng.multinomial(G, p_g, size=int(n_boot)).astype(np.float64)
    W_tup = rng.multinomial(K, p_k, size=int(n_boot)).astype(np.float64) / float(K)
    denom_n = np.maximum(W_art @ n_g, 1.0)

    den_b = W_art @ Y_g
    num_art_b = W_art @ X_bar_g
    r_art_b = num_art_b / np.maximum(den_b, 1e-12 * denom_n)

    wx = W_art @ X_k_g.T  # [B, K]
    num_tup_b = np.sum(wx * W_tup, axis=1)
    r_tup_b = num_tup_b / np.maximum(den_b, 1e-12 * denom_n)

    return {
        "n_boot": int(n_boot),
        "G": G,
        "K": K,
        "article_conditional": _summarize_boot_vec(
            r_art_b, obs_r, "approximate", "approximate_article_conditional_bootstrap_4L"
        ),
        "tuple_aware_pigeonhole": _summarize_boot_vec(
            r_tup_b, obs_r, "approximate", "approximate_tuple_aware_4L_bootstrap"
        ),
    }


def _cell_is_valid_match(entry: Dict[str, Any]) -> Tuple[bool, str]:
    """Inspect a single arm / dose cell for any match validity failure."""
    if not bool(entry.get("valid_match", True)):
        return False, str(entry.get("validity_status") or entry.get("match_status") or "invalid_match")
    ms = entry.get("match_status")
    if ms is not None and str(ms) not in ("matched", "exact_zero", "unscaled"):
        return False, str(ms)
    vs = entry.get("validity_status")
    if vs is not None and str(vs) != "valid":
        return False, str(vs)
    solver = entry.get("solver")
    if isinstance(solver, dict):
        s_valid = solver.get("valid_match", True)
        s_status = solver.get("status")
        if (not bool(s_valid)) or (s_status is not None and str(s_status) not in ("matched", "exact_zero", "unscaled")):
            return False, str(s_status or "solver_invalid")
    pt = entry.get("pertok_meta")
    if isinstance(pt, dict):
        if (not bool(pt.get("valid_match", True))) or int(pt.get("n_no_bracket_tokens", 0)) > 0:
            return False, "pertok_no_bracket_in_search"
    return True, "valid"


def _aggregate_validity(
    valid_flags: Sequence[bool],
    invalid_cells: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate match validity across cells; ANY failure marks the aggregate invalid."""
    n_invalid = sum(0 if bool(v) else 1 for v in valid_flags)
    all_valid = (n_invalid == 0)
    return {
        "valid_match": bool(all_valid),
        "all_valid_match": bool(all_valid),
        "validity_status": "valid" if all_valid else "no_bracket_in_search_does_not_count",
        "n_invalid_match_rotations": int(n_invalid),
        "n_invalid_cells": int(n_invalid),
        "invalid_cells": list(invalid_cells),
    }


def bootstrap_trajectory_curves(
    checkpoints: Sequence[str],
    eval_article_ids: Sequence[int],
    kl_rot_by_ckpt: Dict[str, np.ndarray],  # each [L, K, N]
    kl_nat_by_ckpt: Dict[str, np.ndarray],  # each [L, N]
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    validity_by_ckpt: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Multi-checkpoint trajectory bootstrap (article-conditional & layer-aware pigeonhole).

    Preserves **paired** rotation index `k` across checkpoints within each layer `l` (since
    the same `K` Haar seeds are shared across checkpoints at a given layer) while keeping
    rotations independent across distinct layers `l = 0..L-1`.
    Propagates `valid_match` / `validity_status` across checkpoints without dropping failed
    rotations from diagnostic point/CI outputs.
    Reports BOTH fixed-observed-peak and reselected-peak frequencies transparently.
    """
    ckpts = list(checkpoints)
    C = len(ckpts)
    art = np.asarray(eval_article_ids, dtype=np.int64)
    uniq_art, inv = np.unique(art, return_inverse=True)
    G = int(uniq_art.size)
    n_g = np.bincount(inv, minlength=G).astype(np.float64)

    first_rot = np.asarray(kl_rot_by_ckpt[ckpts[0]], dtype=np.float64)
    L, K, N = int(first_rot.shape[0]), int(first_rot.shape[1]), int(first_rot.shape[2])

    X_c_l_k_g = np.zeros((C, L, K, G), dtype=np.float64)
    Y_c_l_g = np.zeros((C, L, G), dtype=np.float64)
    for c_i, ck in enumerate(ckpts):
        X_c_l_k_g[c_i] = _cluster_sums_matrix(np.asarray(kl_rot_by_ckpt[ck], dtype=np.float64), inv, G)
        Y_c_l_g[c_i] = _cluster_sums_matrix(np.asarray(kl_nat_by_ckpt[ck], dtype=np.float64), inv, G)
    X_c_l_bar_g = np.mean(X_c_l_k_g, axis=2)  # [C, L, G]

    obs_mol = np.mean(np.sum(X_c_l_bar_g, axis=2) / np.maximum(np.sum(Y_c_l_g, axis=2), 1e-12 * N), axis=1)  # [C]
    obs_rom = np.sum(X_c_l_bar_g, axis=(1, 2)) / np.maximum(np.sum(Y_c_l_g, axis=(1, 2)), 1e-12 * N * L)  # [C]

    rng = np.random.default_rng(int(seed))
    p_g = np.full(G, 1.0 / float(G), dtype=np.float64)
    p_k = np.full(K, 1.0 / float(K), dtype=np.float64)
    W_art = rng.multinomial(G, p_g, size=int(n_boot)).astype(np.float64)  # [B, G]
    denom_n = np.maximum(W_art @ n_g, 1.0)

    den_b_c_l = np.einsum("bg,clg->bcl", W_art, Y_c_l_g, optimize=True)
    num_art_b_c_l = np.einsum("bg,clg->bcl", W_art, X_c_l_bar_g, optimize=True)
    mol_art = np.mean(num_art_b_c_l / np.maximum(den_b_c_l, 1e-12 * denom_n[:, None, None]), axis=2)  # [B, C]
    rom_art = np.sum(num_art_b_c_l, axis=2) / np.maximum(np.sum(den_b_c_l, axis=2), 1e-12 * denom_n[:, None] * L)

    # Layer-aware pigeonhole preserving PAIRED rotation index k across checkpoints within each layer l
    num_pig_b_c_l = np.zeros((int(n_boot), C, L), dtype=np.float64)
    for l in range(L):
        W_rot_l = rng.multinomial(K, p_k, size=int(n_boot)).astype(np.float64) / float(K)  # [B, K]
        for c_i in range(C):
            wx = W_art @ X_c_l_k_g[c_i, l].T  # [B, K]
            num_pig_b_c_l[:, c_i, l] = np.sum(wx * W_rot_l, axis=1)
    mol_pig = np.mean(num_pig_b_c_l / np.maximum(den_b_c_l, 1e-12 * denom_n[:, None, None]), axis=2)
    rom_pig = np.sum(num_pig_b_c_l, axis=2) / np.maximum(np.sum(den_b_c_l, axis=2), 1e-12 * denom_n[:, None] * L)

    # Build per-checkpoint & trajectory-level validity markers
    norm_val_by_ck: Dict[str, Dict[str, Any]] = {}
    all_invalid_cells: List[Dict[str, Any]] = []
    for ck in ckpts:
        if validity_by_ckpt is not None and ck in validity_by_ckpt:
            v_ck = dict(validity_by_ckpt[ck])
            ck_ok = bool(v_ck.get("valid_match", True))
            ck_cells = list(v_ck.get("invalid_cells", []))
            norm_val_by_ck[ck] = {
                "valid_match": ck_ok,
                "validity_status": "valid" if ck_ok else "no_bracket_in_search_does_not_count",
                "n_invalid_cells": int(v_ck.get("n_invalid_cells", len(ck_cells))),
                "invalid_cells": ck_cells,
            }
            all_invalid_cells.extend(ck_cells)
        else:
            norm_val_by_ck[ck] = {
                "valid_match": True,
                "validity_status": "valid",
                "n_invalid_cells": 0,
                "invalid_cells": [],
            }
    traj_valid = all(v["valid_match"] for v in norm_val_by_ck.values())
    traj_status = "valid" if traj_valid else "no_bracket_in_search_does_not_count"
    traj_n_invalid = sum(int(v["n_invalid_cells"]) for v in norm_val_by_ck.values())

    def _summarize_curve(boot_mat: np.ndarray, obs_vec: np.ndarray, method: str) -> Dict[str, Any]:
        obs_pk = int(np.argmax(obs_vec))
        boot_pk = np.argmax(boot_mat, axis=1)
        boot_pk_val = boot_mat[np.arange(int(n_boot)), boot_pk]
        obs_pk_val = float(obs_vec[obs_pk])
        obs_s0 = float(obs_vec[0])
        obs_fin = float(obs_vec[-1])
        fixed_p_s0 = boot_mat[:, obs_pk] / np.maximum(boot_mat[:, 0], 1e-12)
        fixed_p_fin = boot_mat[:, obs_pk] / np.maximum(boot_mat[:, -1], 1e-12)
        resel_p_s0 = boot_pk_val / np.maximum(boot_mat[:, 0], 1e-12)
        resel_p_fin = boot_pk_val / np.maximum(boot_mat[:, -1], 1e-12)
        return {
            "uncertainty_label": "approximate",
            "method": method,
            "valid_match": bool(traj_valid),
            "all_valid_match": bool(traj_valid),
            "validity_status": traj_status,
            "n_invalid_cells": int(traj_n_invalid),
            "by_checkpoint": {
                ckpts[c_i]: {
                    **_summarize_boot_vec(boot_mat[:, c_i], float(obs_vec[c_i]), "approximate", method),
                    "valid_match": bool(norm_val_by_ck[ckpts[c_i]]["valid_match"]),
                    "validity_status": norm_val_by_ck[ckpts[c_i]]["validity_status"],
                }
                for c_i in range(C)
            },
            "observed_peak_ckpt": ckpts[obs_pk],
            "observed_peak_val": obs_pk_val,
            "peak_ckpt_boot_freq": {ckpts[c_i]: float(np.mean(boot_pk == c_i)) for c_i in range(C)},
            "fixed_observed_peak_over_step0": {
                **_summarize_boot_vec(fixed_p_s0, obs_pk_val / max(obs_s0, 1e-12), "approximate", f"{method}_fixed_peak"),
                "prob_gt_1": float(np.mean(fixed_p_s0 > 1.0)),
                "valid_match": bool(traj_valid),
                "validity_status": traj_status,
            },
            "fixed_observed_peak_over_final": {
                **_summarize_boot_vec(fixed_p_fin, obs_pk_val / max(obs_fin, 1e-12), "approximate", f"{method}_fixed_peak"),
                "prob_gt_1": float(np.mean(fixed_p_fin > 1.0)),
                "valid_match": bool(traj_valid),
                "validity_status": traj_status,
            },
            "reselected_peak_over_step0": {
                **_summarize_boot_vec(resel_p_s0, obs_pk_val / max(obs_s0, 1e-12), "approximate", f"{method}_reselected_peak"),
                "valid_match": bool(traj_valid),
                "validity_status": traj_status,
            },
            "reselected_peak_over_final": {
                **_summarize_boot_vec(resel_p_fin, obs_pk_val / max(obs_fin, 1e-12), "approximate", f"{method}_reselected_peak"),
                "valid_match": bool(traj_valid),
                "validity_status": traj_status,
            },
        }

    return {
        "n_boot": int(n_boot),
        "G": G,
        "K": K,
        "L": L,
        "checkpoints": ckpts,
        "rotation_pairing_across_checkpoints": "paired_by_k_within_layer",
        "valid_match": bool(traj_valid),
        "all_valid_match": bool(traj_valid),
        "validity_status": traj_status,
        "n_invalid_cells": int(traj_n_invalid),
        "invalid_cells": all_invalid_cells,
        "by_checkpoint_validity": norm_val_by_ck,
        "article_conditional": {
            "MoL": _summarize_curve(mol_art, obs_mol, "approximate_article_conditional_bootstrap_MoL"),
            "RoM": _summarize_curve(rom_art, obs_rom, "approximate_article_conditional_bootstrap_RoM"),
        },
        "layer_aware_pigeonhole": {
            "MoL": _summarize_curve(mol_pig, obs_mol, "approximate_layer_aware_pigeonhole_bootstrap_MoL"),
            "RoM": _summarize_curve(rom_pig, obs_rom, "approximate_layer_aware_pigeonhole_bootstrap_RoM"),
        },
    }


# ---------------------------------------------------------------------------
# 5. Exact Suffix-Layer Runner & Scored-Support Metrics
# ---------------------------------------------------------------------------

def _find_final_norm_and_lm_head(model: nn.Module) -> Tuple[Optional[nn.Module], nn.Module]:
    """Locate `(final_norm, lm_head)` across OLMo-2/3, OLMoE, GPT-NeoX/Pythia, and mocks."""
    final_norm: Optional[nn.Module] = None
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        final_norm = model.model.norm
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "final_layer_norm"):
        final_norm = model.gpt_neox.final_layer_norm
    elif hasattr(model, "norm"):
        final_norm = model.norm

    lm_head: Optional[nn.Module] = None
    if hasattr(model, "lm_head"):
        lm_head = model.lm_head
    elif hasattr(model, "embed_out"):
        lm_head = model.embed_out
    elif hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise AttributeError(f"Could not locate lm_head / embed_out on {type(model).__name__}")
    return final_norm, lm_head


def _detach_nested(obj: Any, device: Optional[torch.device] = None) -> Any:
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        return t.to(device=device) if device is not None else t
    if isinstance(obj, tuple):
        return tuple(_detach_nested(x, device=device) for x in obj)
    if isinstance(obj, list):
        return [_detach_nested(x, device=device) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_nested(v, device=device) for k, v in obj.items()}
    return obj


def _score_shift_logits(
    shift_logits: torch.Tensor,
    shift_labels: torch.Tensor,
    base_shift_logits: torch.Tensor,
    val_loss_full: float,
    val_loss_no_pos0: float,
    return_per_tok_kl: bool = False,
) -> Dict[str, Any]:
    """Compute exact fp64 KL and NLL on BOTH full scored support (0..S-1) AND no_pos0 (1..S-1)."""
    kl_tok = kl_div_from_logits_fp64(base_shift_logits, shift_logits)  # [B, S] fp64
    nll_tok = F.cross_entropy(
        shift_logits.to(torch.float32).reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape(shift_labels.shape).to(torch.float64)

    S = int(kl_tok.shape[1])
    kl_per_seq = kl_tok.mean(dim=1).cpu().tolist()
    nll_per_seq = nll_tok.mean(dim=1).cpu().tolist()
    kl_sum = float(kl_tok.sum().item())
    kl_max = float(kl_tok.max().item()) if kl_tok.numel() > 0 else 0.0
    nll_sum = float(nll_tok.sum().item())
    n_tok = int(kl_tok.numel())

    pos0_kl_sum = float(kl_tok[:, 0].sum().item()) if S > 0 else 0.0
    if S > 1:
        kl_no0 = kl_tok[:, 1:]
        nll_no0 = nll_tok[:, 1:]
        kl_no0_per_seq = kl_no0.mean(dim=1).cpu().tolist()
        nll_no0_per_seq = nll_no0.mean(dim=1).cpu().tolist()
        kl_no0_sum = float(kl_no0.sum().item())
        nll_no0_sum = float(nll_no0.sum().item())
        n_tok_no0 = int(kl_no0.numel())
    else:
        kl_no0_per_seq = [0.0 for _ in kl_per_seq]
        nll_no0_per_seq = [0.0 for _ in nll_per_seq]
        kl_no0_sum = 0.0
        nll_no0_sum = 0.0
        n_tok_no0 = 0

    out: Dict[str, Any] = {
        "kl_sum": kl_sum,
        "kl_max_tok": kl_max,
        "kl_per_seq": kl_per_seq,
        "nll_sum": nll_sum,
        "nll_per_seq": nll_per_seq,
        "n_tok": n_tok,
        "pos0_kl_sum": pos0_kl_sum,
        "kl_no_pos0_sum": kl_no0_sum,
        "kl_no_pos0_per_seq": kl_no0_per_seq,
        "nll_no_pos0_sum": nll_no0_sum,
        "nll_no_pos0_per_seq": nll_no0_per_seq,
        "n_tok_no0": n_tok_no0,
    }
    if return_per_tok_kl:
        out["_kl_tok"] = kl_tok.cpu().numpy()
    return out


def _finalize_scored_batches(
    batch_stats: List[Dict[str, Any]],
    val_loss_full: float,
    val_loss_no_pos0: float,
    return_per_tok_kl: bool = False,
) -> Dict[str, Any]:
    kl_sum = sum(b["kl_sum"] for b in batch_stats)
    n_tok = sum(b["n_tok"] for b in batch_stats)
    nll_sum = sum(b["nll_sum"] for b in batch_stats)
    pos0_kl_sum = sum(b["pos0_kl_sum"] for b in batch_stats)
    kl_no0_sum = sum(b["kl_no_pos0_sum"] for b in batch_stats)
    nll_no0_sum = sum(b["nll_no_pos0_sum"] for b in batch_stats)
    n_tok_no0 = sum(b["n_tok_no0"] for b in batch_stats)

    kl_mean = float(kl_sum / max(n_tok, 1))
    abl_nll = float(nll_sum / max(n_tok, 1))
    delta_pct_nll = float(100.0 * (abl_nll - val_loss_full) / max(val_loss_full, 1e-12))

    kl_no0_mean = float(kl_no0_sum / max(n_tok_no0, 1)) if n_tok_no0 > 0 else 0.0
    abl_nll_no0 = float(nll_no0_sum / max(n_tok_no0, 1)) if n_tok_no0 > 0 else 0.0
    delta_pct_nll_no0 = (
        float(100.0 * (abl_nll_no0 - val_loss_no_pos0) / max(val_loss_no_pos0, 1e-12))
        if n_tok_no0 > 0
        else 0.0
    )

    res: Dict[str, Any] = {
        "kl_mean": kl_mean,
        "kl_max_tok": float(max((b["kl_max_tok"] for b in batch_stats), default=0.0)),
        "kl_per_seq": [x for b in batch_stats for x in b["kl_per_seq"]],
        "abl_nll": abl_nll,
        "nll_per_seq": [x for b in batch_stats for x in b["nll_per_seq"]],
        "delta_pct_nll": delta_pct_nll,
        "kl_no_pos0_mean": kl_no0_mean,
        "kl_no_pos0_per_seq": [x for b in batch_stats for x in b["kl_no_pos0_per_seq"]],
        "abl_nll_no_pos0": abl_nll_no0,
        "delta_pct_nll_no_pos0": delta_pct_nll_no0,
        "pos0_kl_share": float(pos0_kl_sum / max(kl_sum, 1e-30)) if kl_sum > 0.0 else 0.0,
    }
    if return_per_tok_kl:
        res["_kl_per_tok"] = np.concatenate([b["_kl_tok"] for b in batch_stats], axis=0)
    return res


class SuffixExecutionContext:
    """Bit-exact suffix-layer execution context with automatic parity gate & full-pass fallback.

    Works uniformly for Post-RMSNorm OLMo-3, Pre-LN Pythia/GPT-NeoX, OLMoE, and CPU mocks.
    """

    def __init__(
        self,
        model: nn.Module,
        layers_all: Sequence[nn.Module],
        target_layers: Sequence[int],
        eval_ids: torch.Tensor,
        batch_size: int,
        device: torch.device,
        capture_down_pre_fn: Optional[Callable[[int], nn.Module]] = None,
        post_norm_fn: Optional[Callable[[int], Optional[nn.Module]]] = None,
        force_full_pass: bool = False,
    ) -> None:
        self.model = model
        self.layers_all = list(layers_all)
        self.n_layers = len(self.layers_all)
        self.target_layers = [int(l) for l in target_layers]
        self.eval_ids = eval_ids
        self.n_eval = int(eval_ids.shape[0])
        self.seq_len = int(eval_ids.shape[1])
        self.scored_len = self.seq_len - 1
        self.batch_size = int(batch_size)
        self.device = device
        self.capture_down_pre_fn = capture_down_pre_fn
        self.post_norm_fn = post_norm_fn
        self.force_full_pass = bool(force_full_pass)

        self.final_norm, self.lm_head = _find_final_norm_and_lm_head(model)
        _fwd_params = inspect.signature(model.forward).parameters
        self.fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in _fwd_params else {}

        self.baseline_logits_cpu: List[torch.Tensor] = []
        self.baseline_nll_per_seq: List[float] = []
        self.baseline_nll_no_pos0_per_seq: List[float] = []
        self.val_loss: float = 0.0
        self.val_loss_no_pos0: float = 0.0

        self.a_eval_cpu: Dict[int, torch.Tensor] = {}
        self.h_in_mlp_cpu: Dict[int, torch.Tensor] = {}
        self.y_base_cpu: Dict[int, torch.Tensor] = {}
        self.h_after_L_base_cpu: Dict[int, torch.Tensor] = {}
        self.layer_call_sig: List[Dict[int, Tuple[Tuple[Any, ...], Dict[str, Any]]]] = []

        self.use_suffix: Dict[int, bool] = {l: (not self.force_full_pass) for l in self.target_layers}
        self.parity_reports: Dict[int, Dict[str, Any]] = {}

        self._capture_baseline()

    @torch.inference_mode()
    def _capture_baseline(self) -> None:
        min_target = min(self.target_layers)
        a_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        h_in_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        y_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        h_after_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}

        nll_sum = 0.0
        n_tok_tot = 0
        nll_no0_sum = 0.0
        n_tok_no0 = 0

        for start in range(0, self.n_eval, self.batch_size):
            end = min(start + self.batch_size, self.n_eval)
            b_ids = self.eval_ids[start:end].to(self.device)
            cap_a: Dict[int, torch.Tensor] = {}
            cap_hin: Dict[int, torch.Tensor] = {}
            cap_y: Dict[int, torch.Tensor] = {}
            cap_hafter: Dict[int, torch.Tensor] = {}
            cap_sig: Dict[int, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
            handles = []

            for lyr in self.target_layers:
                if self.capture_down_pre_fn is not None:
                    def _mk_a(lk: int):
                        def _h(_m, args):
                            cap_a[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                        return _h
                    handles.append(self.capture_down_pre_fn(lyr).register_forward_pre_hook(_mk_a(lyr)))

                def _mk_mlp(lk: int):
                    def _h(_m, inp, out):
                        cap_hin[lk] = inp[0].detach().to(dtype=torch.float32, device="cpu")
                        y = out[0] if isinstance(out, tuple) else out
                        cap_y[lk] = y.detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(self.layers_all[lyr].mlp.register_forward_hook(_mk_mlp(lyr)))

                def _mk_layer_out(lk: int):
                    def _h(_m, _inp, out):
                        ho = out[0] if isinstance(out, tuple) else out
                        cap_hafter[lk] = ho.detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(self.layers_all[lyr].register_forward_hook(_mk_layer_out(lyr)))

            for j in range(min_target + 1, self.n_layers):
                def _mk_sig(jk: int):
                    def _h(_m, args, kwargs):
                        cap_sig[jk] = (
                            _detach_nested(args[1:], device=torch.device("cpu")),
                            _detach_nested(kwargs, device=torch.device("cpu")),
                        )
                    return _h
                handles.append(self.layers_all[j].register_forward_pre_hook(_mk_sig(j), with_kwargs=True))

            try:
                out = self.model(input_ids=b_ids, **self.fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()

            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = b_ids[:, 1:].contiguous()
            nll_tok = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(shift_labels.shape).to(torch.float64)

            self.baseline_nll_per_seq.extend(nll_tok.mean(dim=1).cpu().tolist())
            nll_sum += float(nll_tok.sum().item())
            n_tok_tot += int(nll_tok.numel())
            if nll_tok.shape[1] > 1:
                self.baseline_nll_no_pos0_per_seq.extend(nll_tok[:, 1:].mean(dim=1).cpu().tolist())
                nll_no0_sum += float(nll_tok[:, 1:].sum().item())
                n_tok_no0 += int(nll_tok[:, 1:].numel())
            else:
                self.baseline_nll_no_pos0_per_seq.extend([0.0] * int(nll_tok.shape[0]))

            self.baseline_logits_cpu.append(shift_logits.cpu())
            self.layer_call_sig.append(cap_sig)

            for lyr in self.target_layers:
                if lyr in cap_a:
                    a_chunks[lyr].append(cap_a[lyr])
                h_in_chunks[lyr].append(cap_hin[lyr])
                y_chunks[lyr].append(cap_y[lyr])
                h_after_chunks[lyr].append(cap_hafter[lyr])
            del out, logits, shift_logits, nll_tok

        self.val_loss = float(nll_sum / max(n_tok_tot, 1))
        self.val_loss_no_pos0 = float(nll_no0_sum / max(n_tok_no0, 1)) if n_tok_no0 > 0 else 0.0
        for lyr in self.target_layers:
            if a_chunks[lyr]:
                self.a_eval_cpu[lyr] = torch.cat(a_chunks[lyr], dim=0).contiguous()
            self.h_in_mlp_cpu[lyr] = torch.cat(h_in_chunks[lyr], dim=0).contiguous()
            self.y_base_cpu[lyr] = torch.cat(y_chunks[lyr], dim=0).contiguous()
            self.h_after_L_base_cpu[lyr] = torch.cat(h_after_chunks[lyr], dim=0).contiguous()

    def _run_suffix_batch(
        self,
        layer: int,
        batch_idx: int,
        start: int,
        end: int,
        delta_y_batch: torch.Tensor,
        scored_only: bool = True,
    ) -> torch.Tensor:
        """Execute suffix layers `layer+1..n_layers-1` + final_norm + lm_head on `[:, :-1, :]`."""
        post_norm = self.post_norm_fn(layer) if self.post_norm_fn is not None else None
        dy = delta_y_batch.to(device=self.device, dtype=torch.float32)

        if post_norm is not None:
            y_b = self.y_base_cpu[layer][start:end].to(device=self.device, dtype=torch.float32)
            h_mid = self.h_in_mlp_cpu[layer][start:end].to(device=self.device, dtype=torch.float32)
            y_new = y_b.clone()
            if scored_only:
                y_new[:, :-1, :] = y_b[:, :-1, :] + dy
            else:
                y_new = y_b + dy
            h = h_mid + post_norm(y_new)
        else:
            h_after = self.h_after_L_base_cpu[layer][start:end].to(device=self.device, dtype=torch.float32)
            h = h_after.clone()
            if scored_only:
                h[:, :-1, :] = h_after[:, :-1, :] + dy
            else:
                h = h_after + dy

        sig_map = self.layer_call_sig[batch_idx]
        for j in range(layer + 1, self.n_layers):
            extra_args_cpu, kwargs_cpu = sig_map[j]
            extra_args = _detach_nested(extra_args_cpu, device=self.device)
            kwargs = _detach_nested(kwargs_cpu, device=self.device)
            out_j = self.layers_all[j](h, *extra_args, **kwargs)
            h = out_j[0] if isinstance(out_j, tuple) else out_j

        h_scored = h[:, :-1, :]
        if self.final_norm is not None:
            h_scored = self.final_norm(h_scored)
        shift_logits = self.lm_head(h_scored).to(torch.float32)
        return shift_logits

    def _run_full_batch_delta_y(
        self,
        layer: int,
        start: int,
        end: int,
        delta_y_batch: torch.Tensor,
        scored_only: bool = True,
    ) -> torch.Tensor:
        """Full model forward pass injecting `delta_y_batch` at `layer.mlp` output."""
        b_ids = self.eval_ids[start:end].to(self.device)
        dy = delta_y_batch.to(device=self.device, dtype=torch.float32)

        def _hook(_mod, _inp, out):
            is_tup = isinstance(out, tuple)
            y = out[0] if is_tup else out
            y_mod = y.clone()
            if scored_only:
                y_mod[:, :-1, :] = y[:, :-1, :].to(torch.float32) + dy
            else:
                y_mod = y.to(torch.float32) + dy
            y_mod = y_mod.to(dtype=y.dtype)
            return (y_mod,) + out[1:] if is_tup else y_mod

        handle = self.layers_all[layer].mlp.register_forward_hook(_hook)
        try:
            out = self.model(input_ids=b_ids, **self.fwd_kwargs)
        finally:
            handle.remove()
        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        return logits[:, :-1, :].contiguous()

    @torch.inference_mode()
    def verify_suffix_parity(
        self,
        layer: int,
        delta_y_full_tensor: torch.Tensor,
        delta_a_full_tensor: Optional[torch.Tensor] = None,
        scored_only: bool = True,
    ) -> Dict[str, Any]:
        """Run Audit-Gate-0 parity gate comparing suffix vs full forward pass on batch 0.

        When `delta_a_full_tensor` and `capture_down_pre_fn` are provided, compares against
        a real `down_proj` pre-hook full pass (testing both linearity/bias and suffix layers!).
        Loudly falls back to full passes if violated.
        """
        end0 = min(self.batch_size, self.n_eval)
        b_ids0 = self.eval_ids[:end0].to(self.device)
        base_l0 = self.baseline_logits_cpu[0].to(device=self.device)
        dy0 = delta_y_full_tensor[:end0]

        if delta_a_full_tensor is not None and self.capture_down_pre_fn is not None:
            da0 = delta_a_full_tensor[:end0].to(device=self.device, dtype=torch.float32)

            def _pre_hook(_mod, args):
                a = args[0]
                a_mod = a.clone()
                if scored_only:
                    a_mod[:, :-1, :] = a[:, :-1, :].to(torch.float32) + da0
                else:
                    a_mod = a.to(torch.float32) + da0
                return (a_mod.to(dtype=a.dtype),) + args[1:]

            h = self.capture_down_pre_fn(layer).register_forward_pre_hook(_pre_hook)
            try:
                out = self.model(input_ids=b_ids0, **self.fwd_kwargs)
            finally:
                h.remove()
            logits_full = (out.logits if hasattr(out, "logits") else out).to(torch.float32)[:, :-1, :].contiguous()
        else:
            logits_full = self._run_full_batch_delta_y(layer, 0, end0, dy0, scored_only=scored_only)

        logits_suf = self._run_suffix_batch(layer, 0, 0, end0, dy0, scored_only=scored_only)
        kl_full = kl_div_from_logits_fp64(base_l0, logits_full)
        kl_suf = kl_div_from_logits_fp64(base_l0, logits_suf)

        rep = assert_parity_gate(
            kl_full,
            kl_suf,
            logits_full,
            logits_suf,
            kl_tol=1e-6,
            rms_logit_tol=1e-5,
            max_logit_tol=5e-5,
            label=f"suffix_parity_L{layer}",
            raise_on_fail=False,
        )
        if not rep["passed"]:
            _log(f"WARNING: Suffix parity gate FAILED at L={layer} ({rep}) — falling back to FULL forward pass!")
            self.use_suffix[layer] = False
        else:
            self.use_suffix[layer] = not self.force_full_pass
        rep["using_suffix"] = bool(self.use_suffix[layer])
        self.parity_reports[layer] = rep
        return rep

    @torch.inference_mode()
    def eval_delta_y(
        self,
        layer: int,
        delta_y_all: torch.Tensor,
        scored_only: bool = True,
        return_per_tok_kl: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate perturbation `delta_y_all` (`[N_eval, S, d_model]`) across all eval batches."""
        batch_stats: List[Dict[str, Any]] = []
        use_suf = self.use_suffix.get(layer, False) and (not self.force_full_pass)
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            b_ids = self.eval_ids[start:end].to(self.device)
            base_l = self.baseline_logits_cpu[b_i].to(device=self.device)
            dy_b = delta_y_all[start:end]
            if use_suf:
                shift_logits = self._run_suffix_batch(layer, b_i, start, end, dy_b, scored_only=scored_only)
            else:
                shift_logits = self._run_full_batch_delta_y(layer, start, end, dy_b, scored_only=scored_only)
            batch_stats.append(
                _score_shift_logits(
                    shift_logits=shift_logits,
                    shift_labels=b_ids[:, 1:].contiguous(),
                    base_shift_logits=base_l,
                    val_loss_full=self.val_loss,
                    val_loss_no_pos0=self.val_loss_no_pos0,
                    return_per_tok_kl=return_per_tok_kl,
                )
            )
            del shift_logits, base_l
        return _finalize_scored_batches(
            batch_stats,
            val_loss_full=self.val_loss,
            val_loss_no_pos0=self.val_loss_no_pos0,
            return_per_tok_kl=return_per_tok_kl,
        )

    @torch.inference_mode()
    def eval_multi_layer_delta_y(
        self,
        delta_y_by_layer: Dict[int, torch.Tensor],
        scored_only: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate simultaneous multi-layer `delta_y_by_layer` via full hooked pass."""
        batch_stats: List[Dict[str, Any]] = []
        hooked_layers = sorted(delta_y_by_layer.keys())
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            b_ids = self.eval_ids[start:end].to(self.device)
            base_l = self.baseline_logits_cpu[b_i].to(device=self.device)
            handles = []
            for lyr in hooked_layers:
                dy_b = delta_y_by_layer[lyr][start:end].to(device=self.device, dtype=torch.float32)

                def _mk_hook(dy_local: torch.Tensor):
                    def _hook(_mod, _inp, out):
                        is_tup = isinstance(out, tuple)
                        y = out[0] if is_tup else out
                        y_mod = y.clone()
                        if scored_only:
                            y_mod[:, :-1, :] = y[:, :-1, :].to(torch.float32) + dy_local
                        else:
                            y_mod = y.to(torch.float32) + dy_local
                        y_mod = y_mod.to(dtype=y.dtype)
                        return (y_mod,) + out[1:] if is_tup else y_mod
                    return _hook

                handles.append(self.layers_all[lyr].mlp.register_forward_hook(_mk_hook(dy_b)))
            try:
                out = self.model(input_ids=b_ids, **self.fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()
            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            shift_logits = logits[:, :-1, :].contiguous()
            batch_stats.append(
                _score_shift_logits(
                    shift_logits=shift_logits,
                    shift_labels=b_ids[:, 1:].contiguous(),
                    base_shift_logits=base_l,
                    val_loss_full=self.val_loss,
                    val_loss_no_pos0=self.val_loss_no_pos0,
                    return_per_tok_kl=False,
                )
            )
            del out, logits, shift_logits, base_l
        return _finalize_scored_batches(
            batch_stats,
            val_loss_full=self.val_loss,
            val_loss_no_pos0=self.val_loss_no_pos0,
            return_per_tok_kl=False,
        )

    @torch.inference_mode()
    def eval_down_pre_hook(
        self,
        layer: int,
        pre_hook_builder: Callable[[int, int], Callable],
    ) -> Dict[str, Any]:
        """Run full forward pass with a `down_proj` pre-hook (used for exact identity controls)."""
        assert self.capture_down_pre_fn is not None
        down_mod = self.capture_down_pre_fn(layer)
        batch_stats: List[Dict[str, Any]] = []
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            b_ids = self.eval_ids[start:end].to(self.device)
            base_l = self.baseline_logits_cpu[b_i].to(device=self.device)
            h = down_mod.register_forward_pre_hook(pre_hook_builder(start, end))
            try:
                out = self.model(input_ids=b_ids, **self.fwd_kwargs)
            finally:
                h.remove()
            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            shift_logits = logits[:, :-1, :].contiguous()
            batch_stats.append(
                _score_shift_logits(
                    shift_logits=shift_logits,
                    shift_labels=b_ids[:, 1:].contiguous(),
                    base_shift_logits=base_l,
                    val_loss_full=self.val_loss,
                    val_loss_no_pos0=self.val_loss_no_pos0,
                    return_per_tok_kl=False,
                )
            )
            del out, logits, shift_logits, base_l
        return _finalize_scored_batches(
            batch_stats,
            val_loss_full=self.val_loss,
            val_loss_no_pos0=self.val_loss_no_pos0,
            return_per_tok_kl=False,
        )

    def release_layer_cache(self, layer: int) -> None:
        self.a_eval_cpu.pop(layer, None)
        self.h_in_mlp_cpu.pop(layer, None)
        self.y_base_cpu.pop(layer, None)
        self.h_after_L_base_cpu.pop(layer, None)


# ---------------------------------------------------------------------------
# 6. Dense 6-Arm Identification Matrix, Dose Curves, Contrasts & 4L Bridge
# ---------------------------------------------------------------------------

def _capture_cal_activations_dense(
    adapter: MLPAdapter,
    cal_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Capture unablated fp32 `down_proj` pre-inputs on `cal_ids` across `layers`."""
    _fwd_params = inspect.signature(adapter.model.forward).parameters
    fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in _fwd_params else {}
    n_cal = int(cal_ids.shape[0])
    chunks: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    with torch.inference_mode():
        for start in range(0, n_cal, batch_size):
            b_ids = cal_ids[start : start + batch_size].to(device)
            cap: Dict[int, torch.Tensor] = {}
            handles = []
            for lyr in layers:
                def _mk(lk: int):
                    def _h(_m, args):
                        cap[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(adapter._down_proj_module(int(lyr)).register_forward_pre_hook(_mk(int(lyr))))
            try:
                adapter.model(input_ids=b_ids, **fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()
            for lyr in layers:
                chunks[int(lyr)].append(cap[int(lyr)])
            del cap
    return {int(l): torch.cat(chunks[int(l)], dim=0).contiguous() for l in layers}


def _build_mode_delta_coord(
    coord: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    mu_vec: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return coordinate perturbation `delta` on `[N, S, D]` for `zero` / `cond_mean` / `uncond_mean`."""
    if mode == "zero":
        return torch.where(mask, -coord, torch.zeros_like(coord))
    assert mu_vec is not None
    mu_b = mu_vec.to(device=coord.device, dtype=torch.float32).view(1, 1, -1)
    return torch.where(mask, mu_b - coord, torch.zeros_like(coord))


def _ratio_dict(rot_res: Dict[str, Any], nat_res: Dict[str, Any]) -> Dict[str, float]:
    r_full = float(rot_res["kl_mean"] / max(float(nat_res["kl_mean"]), 1e-12))
    r_no0 = float(rot_res["kl_no_pos0_mean"] / max(float(nat_res["kl_no_pos0_mean"]), 1e-12))
    return {
        "rot_over_nat": r_full,
        "rot_over_nat_no_pos0": r_no0,
    }


def _summarize_rot_scalars(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    se = float(sd / math.sqrt(float(arr.size))) if arr.size > 0 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "se": se,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_rotation": [float(x) for x in arr.tolist()],
    }


@torch.inference_mode()
def evaluate_dense_191_vs_192_audit(
    adapter: MLPAdapter,
    ctx: SuffixExecutionContext,
    a_cal_by_layer: Dict[int, torch.Tensor],
    layers: Sequence[int],
    model_key: str,
    q: float,
    seed: int,
    device: torch.device,
    ref_191_by_layer: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Explicit 191-vs-192 scored-support parity audit on `native` + `rot_k=0` (`raw` & `EM_prefix`)."""
    d_mlp = int(adapter.d_mlp)
    per_layer: Dict[str, Any] = {}

    for lyr in [int(l) for l in layers]:
        W_down = adapter._down_proj_module(lyr).weight.detach().to(device=device, dtype=torch.float32)
        a_cal_192 = a_cal_by_layer[lyr].to(device=device, dtype=torch.float32)  # [N_cal, T, d_mlp]
        a_eval_192 = ctx.a_eval_cpu[lyr].to(device=device, dtype=torch.float32)  # [N_eval, T, d_mlp]

        m_cal_nat, _, _, _ = build_exact_rank_mask(
            a_cal_192.abs(), q=float(q), tie_seed=derive_seed("v6_audit192_cal_nat", model_key, lyr, seed)
        )
        mu_nat_192, _ = compute_cond_bulk_mean_fp32(a_cal_192, m_cal_nat)
        m_eval_nat, _, frac_nat_192, _ = build_exact_rank_mask(
            a_eval_192.abs(), q=float(q), tie_seed=derive_seed("v6_audit192_eval_nat", model_key, lyr, seed)
        )

        rot_seed = derive_seed("v6_exp4_haar", model_key, lyr, 0, seed)
        R_dev, _ = generate_haar_orthogonal_fp64_to_fp32(d_mlp, seed=rot_seed, device=device)

        z_cal_192 = torch.matmul(a_cal_192, R_dev.t())
        m_cal_rot, _, _, _ = build_exact_rank_mask(
            z_cal_192.abs(), q=float(q), tie_seed=derive_seed("v6_audit192_cal_rot", model_key, lyr, 0, seed)
        )
        mu_rot_192, _ = compute_cond_bulk_mean_fp32(z_cal_192, m_cal_rot)
        del z_cal_192, m_cal_rot

        z_eval_192 = torch.matmul(a_eval_192, R_dev.t())
        m_eval_rot, _, frac_rot_192, _ = build_exact_rank_mask(
            z_eval_192.abs(), q=float(q), tie_seed=derive_seed("v6_audit192_eval_rot", model_key, lyr, 0, seed)
        )
        assert abs(frac_nat_192 - frac_rot_192) == 0.0

        mode_out: Dict[str, Any] = {}
        for mode in ("zero", "cond_mean"):
            da_nat_192 = _build_mode_delta_coord(a_eval_192, m_eval_nat, mode, mu_nat_192)
            dy_nat_192 = F.linear(da_nat_192, W_down)
            e_nat_192 = float(torch.sum(da_nat_192.to(torch.float64) ** 2).item())
            nat_192_res = ctx.eval_delta_y(lyr, dy_nat_192, scored_only=False)

            dz_rot_192 = _build_mode_delta_coord(z_eval_192, m_eval_rot, mode, mu_rot_192)
            da_rot_192 = torch.matmul(dz_rot_192, R_dev)
            dy_rot_192 = F.linear(da_rot_192, W_down)
            rot_raw_192_res = ctx.eval_delta_y(lyr, dy_rot_192, scored_only=False)

            e_elem = (
                z_eval_192.pow(2)
                if mode == "zero"
                else (z_eval_192 - mu_rot_192.view(1, 1, -1)).pow(2)
            )
            m_em_192, _, frac_em_192, _, _ = build_energy_matched_mask(
                e_elem,
                target_energy=e_nat_192,
                tie_seed=derive_seed("v6_audit192_em", model_key, lyr, 0, mode, seed),
                sort_key_tensor=z_eval_192.abs(),
            )
            dz_em_192 = _build_mode_delta_coord(z_eval_192, m_em_192, mode, mu_rot_192)
            dy_em_192 = F.linear(torch.matmul(dz_em_192, R_dev), W_down)
            rot_em_192_res = ctx.eval_delta_y(lyr, dy_em_192, scored_only=False)

            ref_m = ref_191_by_layer[str(lyr)]["modes"][mode]
            nat_191_kl = float(ref_m["native"]["kl_mean"])
            rot_raw_191_kl = float(ref_m["rotations"][0]["arms"]["rot_raw"]["kl_mean"])
            rot_em_191_kl = float(ref_m["rotations"][0]["arms"]["rot_EM_prefix"]["kl_mean"])
            r_raw_191 = rot_raw_191_kl / max(nat_191_kl, 1e-12)
            r_em_191 = rot_em_191_kl / max(nat_191_kl, 1e-12)
            r_raw_192 = float(rot_raw_192_res["kl_mean"]) / max(float(nat_192_res["kl_mean"]), 1e-12)
            r_em_192 = float(rot_em_192_res["kl_mean"]) / max(float(nat_192_res["kl_mean"]), 1e-12)

            mode_out[mode] = {
                "nat_kl_191": nat_191_kl,
                "nat_kl_192": float(nat_192_res["kl_mean"]),
                "nat_kl_abs_diff": float(abs(nat_191_kl - float(nat_192_res["kl_mean"]))),
                "rot_raw_kl_191": rot_raw_191_kl,
                "rot_raw_kl_192": float(rot_raw_192_res["kl_mean"]),
                "rot_raw_ratio_191": r_raw_191,
                "rot_raw_ratio_192": r_raw_192,
                "rot_raw_ratio_abs_diff": float(abs(r_raw_191 - r_raw_192)),
                "rot_EM_prefix_kl_191": rot_em_191_kl,
                "rot_EM_prefix_kl_192": float(rot_em_192_res["kl_mean"]),
                "rot_EM_prefix_frac_192": float(frac_em_192),
                "rot_EM_prefix_ratio_191": r_em_191,
                "rot_EM_prefix_ratio_192": r_em_192,
                "rot_EM_prefix_ratio_abs_diff": float(abs(r_em_191 - r_em_192)),
            }

        del a_cal_192, a_eval_192, z_eval_192, R_dev
        per_layer[str(lyr)] = mode_out

    return {
        "scored_len_new": int(ctx.scored_len),
        "legacy_len_old": int(ctx.seq_len),
        "rot_k": 0,
        "layers": per_layer,
    }


@torch.inference_mode()
def evaluate_dense_4l_simultaneous(
    adapter: MLPAdapter,
    ctx: SuffixExecutionContext,
    a_cal_by_layer: Dict[int, torch.Tensor],
    eval_article_ids: Sequence[int],
    layers: Sequence[int],
    modes: Sequence[str],
    model_key: str,
    q: float,
    k_rotations: int,
    n_boot: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Simultaneous 4-layer dense intervention bridge (batch-size-invariant, 191-token scored support).

    Logs exact live downstream write norms at EVERY hooked layer (`L_0, L_1, L_2, L_3`),
    `pct_loss_increase_nat`, `pct_loss_increase_rot`, `no_pos0`, identity control (`< 1e-7`),
    tuple-aware 4L bootstrap CI, and 4L two-way crossed ANOVA.
    """
    layers_sorted = sorted(int(l) for l in layers)
    d_mlp = int(adapter.d_mlp)
    d_model = int(adapter.d_model)
    n_eval = ctx.n_eval
    batch_size = ctx.batch_size
    has_post_norm = adapter._post_mlp_norm(layers_sorted[0]) is not None

    # Precompute calibration means for native (per layer) on scored support 0..T-2
    mu_cal_nat: Dict[int, Dict[str, Optional[torch.Tensor]]] = {}
    for lyr in layers_sorted:
        a_cal_s = a_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        m_cal, _, _, _ = build_exact_rank_mask(
            a_cal_s.abs(), q=float(q), tie_seed=derive_seed("v6_4l_cal_nat", model_key, lyr, seed)
        )
        mu_cond, _ = compute_cond_bulk_mean_fp32(a_cal_s, m_cal)
        mu_uncond = compute_uncond_mean_fp32(a_cal_s) if "uncond_mean" in modes else None
        mu_cal_nat[lyr] = {"zero": None, "cond_mean": mu_cond.cpu(), "uncond_mean": mu_uncond.cpu() if mu_uncond is not None else None}
        del a_cal_s, m_cal

    def _capture_live_at_layer(
        target_lyr: int,
        prev_dy_by_layer: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Capture live `(a_live[:, :-1], y_base_live[:, :-1])` at `target_lyr` given upstream `prev_dy_by_layer`."""
        a_chunks: List[torch.Tensor] = []
        y_chunks: List[torch.Tensor] = []
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            b_ids = ctx.eval_ids[start:end].to(device)
            cap: Dict[str, torch.Tensor] = {}
            handles = []
            for pl, pdy in prev_dy_by_layer.items():
                pdy_b = pdy[start:end].to(device=device, dtype=torch.float32)

                def _mk_prev(dy_loc: torch.Tensor):
                    def _h(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        y = out[0] if is_t else out
                        ym = y.clone()
                        ym[:, :-1, :] = y[:, :-1, :].to(torch.float32) + dy_loc
                        ym = ym.to(dtype=y.dtype)
                        return (ym,) + out[1:] if is_t else ym
                    return _h

                handles.append(adapter.layers[pl].mlp.register_forward_hook(_mk_prev(pdy_b)))

            def _cap_a(_m, args):
                cap["a"] = args[0][:, :-1, :].detach().to(dtype=torch.float32, device="cpu")

            def _cap_y(_m, _i, out):
                y = out[0] if isinstance(out, tuple) else out
                cap["y"] = y[:, :-1, :].detach().to(dtype=torch.float32, device="cpu")

            handles.append(adapter._down_proj_module(target_lyr).register_forward_pre_hook(_cap_a))
            handles.append(adapter.layers[target_lyr].mlp.register_forward_hook(_cap_y))
            try:
                adapter.model(input_ids=b_ids, **ctx.fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()
            a_chunks.append(cap["a"])
            y_chunks.append(cap["y"])
        return torch.cat(a_chunks, dim=0).contiguous(), torch.cat(y_chunks, dim=0).contiguous()

    # Verify 4L simultaneous identity control on tuple k=0 across all 4 layers
    id_handles_R: Dict[int, torch.Tensor] = {}
    for lyr in layers_sorted:
        rs = derive_seed("v6_exp4_haar", model_key, lyr, 0, seed)
        R_d, _ = generate_haar_orthogonal_fp64_to_fp32(d_mlp, seed=rs, device=device)
        id_handles_R[lyr] = R_d
    id_batches: List[Dict[str, Any]] = []
    for b_i, start in enumerate(range(0, n_eval, batch_size)):
        end = min(start + batch_size, n_eval)
        b_ids = ctx.eval_ids[start:end].to(device)
        base_l = ctx.baseline_logits_cpu[b_i].to(device=device)
        handles = []
        for lyr in layers_sorted:
            R_l = id_handles_R[lyr]

            def _mk_id(Rl: torch.Tensor):
                def _h(_m, args):
                    a = args[0]
                    a_mod = a.clone()
                    a_s = a[:, :-1, :].to(torch.float32)
                    a_mod[:, :-1, :] = torch.matmul(torch.matmul(a_s, Rl.t()), Rl).to(dtype=a.dtype)
                    return (a_mod,) + args[1:]
                return _h

            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_mk_id(R_l)))
        try:
            out = adapter.model(input_ids=b_ids, **ctx.fwd_kwargs)
        finally:
            for h in handles:
                h.remove()
        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        id_batches.append(
            _score_shift_logits(
                logits[:, :-1, :].contiguous(),
                b_ids[:, 1:].contiguous(),
                base_l,
                ctx.val_loss,
                ctx.val_loss_no_pos0,
            )
        )
        del out, logits, base_l
    id_4l_res = _finalize_scored_batches(id_batches, ctx.val_loss, ctx.val_loss_no_pos0)
    del id_handles_R
    _clear_torch_memory()
    assert id_4l_res["kl_mean"] < IDENTITY_KL_GATE, (
        f"4L identity control gate FAILED for {model_key}: kl={id_4l_res['kl_mean']:.3e}"
    )

    arm_names = ["rot_raw", "rot_FS_ActEM", "rot_FS_WriteEM"]
    if has_post_norm:
        arm_names.append("rot_FS_PostNormEM")

    # Compute native 4L first for all modes so live targets exist before the single-QR-per-(rot_k, lyr) loop
    nat_4l_by_mode: Dict[str, Dict[str, Any]] = {}
    nat_targets_by_mode: Dict[str, Dict[int, Dict[str, float]]] = {}
    for mode in modes:
        nat_dy: Dict[int, torch.Tensor] = {}
        nat_live_stats: Dict[str, Any] = {}
        nat_targets: Dict[int, Dict[str, float]] = {}

        for lyr in layers_sorted:
            if not nat_dy:
                a_live = ctx.a_eval_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                y_live = ctx.y_base_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
            else:
                a_c, y_c = _capture_live_at_layer(lyr, nat_dy)
                a_live = a_c.to(device=device, dtype=torch.float32)
                y_live = y_c.to(device=device, dtype=torch.float32)

            W_down = adapter._down_proj_module(lyr).weight.detach().to(device=device, dtype=torch.float32)
            is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(adapter._post_mlp_norm(lyr), d_model, device)
            m_live, _, frac_live, _ = build_exact_rank_mask(
                a_live.abs(), q=float(q), tie_seed=derive_seed("v6_4l_nat", model_key, lyr, mode, seed)
            )
            mu_n = mu_cal_nat[lyr][mode]
            da_live = _build_mode_delta_coord(a_live, m_live, mode, mu_n.to(device) if mu_n is not None else None)
            dy_live = F.linear(da_live, W_down)
            st = compute_write_and_postnorm_stats(da_live, dy_live, y_live, gamma64, eps_n, is_id_norm, scale=1.0)
            nat_dy[lyr] = dy_live.cpu()
            nat_targets[lyr] = {
                "E_act": st["E_act"],
                "E_write": st["E_write"],
                "E_post": st["E_post"],
                "frac": float(frac_live),
            }
            nat_live_stats[str(lyr)] = {
                "actual_frac": float(frac_live),
                **_strip_private(st),
            }
            del a_live, y_live, m_live, da_live, dy_live

        nat_4l_res = ctx.eval_multi_layer_delta_y(nat_dy, scored_only=True)
        nat_4l_res["pct_loss_increase_nat"] = float(nat_4l_res["delta_pct_nll"])
        nat_4l_res["live_by_layer"] = nat_live_stats
        nat_4l_by_mode[mode] = nat_4l_res
        nat_targets_by_mode[mode] = nat_targets
        del nat_dy

    # 2. Rotated 4L arms across K tuples — strictly ONE Haar QR per (rot_k, lyr) shared across all (mode, arm)!
    rot_arms_by_mode_name: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        m: {a: [] for a in arm_names} for m in modes
    }
    for rot_k in range(int(k_rotations)):
        rot_dy_state: Dict[Tuple[str, str], Dict[int, torch.Tensor]] = {
            (m, a): {} for m in modes for a in arm_names
        }
        arm_live_state: Dict[Tuple[str, str], Dict[str, Any]] = {
            (m, a): {} for m in modes for a in arm_names
        }
        arm_valid_state: Dict[Tuple[str, str], bool] = {
            (m, a): True for m in modes for a in arm_names
        }

        for lyr in layers_sorted:
            rot_seed = derive_seed("v6_exp4_haar", model_key, lyr, rot_k, seed)
            R_dev, _ = generate_haar_orthogonal_fp64_to_fp32(d_mlp, seed=rot_seed, device=device)
            W_down = adapter._down_proj_module(lyr).weight.detach().to(device=device, dtype=torch.float32)
            is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(adapter._post_mlp_norm(lyr), d_model, device)

            # Precompute rotated cal means ONCE for this (rot_k, lyr)
            mu_r_by_mode: Dict[str, Optional[torch.Tensor]] = {"zero": None}
            if any(m != "zero" for m in modes):
                a_cal_s = a_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                z_cal_s = torch.matmul(a_cal_s, R_dev.t())
                del a_cal_s
                if "cond_mean" in modes:
                    mc_r, _, _, _ = build_exact_rank_mask(
                        z_cal_s.abs(), q=float(q), tie_seed=derive_seed("v6_4l_cal_rot", model_key, lyr, rot_k, seed)
                    )
                    mu_c, _ = compute_cond_bulk_mean_fp32(z_cal_s, mc_r)
                    mu_r_by_mode["cond_mean"] = mu_c
                    del mc_r
                if "uncond_mean" in modes:
                    mu_r_by_mode["uncond_mean"] = compute_uncond_mean_fp32(z_cal_s)
                del z_cal_s

            for mode in modes:
                nat_tgt = nat_targets_by_mode[mode][lyr]
                mu_r_dev = mu_r_by_mode.get(mode)
                for arm_name in arm_names:
                    prev_dy = rot_dy_state[(mode, arm_name)]
                    if not prev_dy:
                        a_live = ctx.a_eval_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                        y_live = ctx.y_base_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                    else:
                        a_c, y_c = _capture_live_at_layer(lyr, prev_dy)
                        a_live = a_c.to(device=device, dtype=torch.float32)
                        y_live = y_c.to(device=device, dtype=torch.float32)

                    z_live = torch.matmul(a_live, R_dev.t())
                    del a_live
                    m_live_r, _, frac_r, _ = build_exact_rank_mask(
                        z_live.abs(), q=float(q), tie_seed=derive_seed("v6_4l_rot", model_key, lyr, rot_k, mode, seed)
                    )
                    assert abs(frac_r - nat_tgt["frac"]) == 0.0

                    dz_live = _build_mode_delta_coord(z_live, m_live_r, mode, mu_r_dev)
                    del z_live, m_live_r
                    da_live = torch.matmul(dz_live, R_dev)
                    del dz_live
                    dy_live = F.linear(da_live, W_down)
                    st_raw = compute_write_and_postnorm_stats(da_live, dy_live, y_live, gamma64, eps_n, is_id_norm, scale=1.0)

                    scale_info: Dict[str, Any] = {"scale": 1.0, "status": "unscaled", "valid_match": True}
                    if arm_name == "rot_raw":
                        alpha = 1.0
                    elif arm_name == "rot_FS_ActEM":
                        alpha = math.sqrt(nat_tgt["E_act"] / max(st_raw["E_act"], 1e-30)) if st_raw["E_act"] > 0.0 else 0.0
                        scale_info = {"scale": float(alpha), "status": "matched", "valid_match": True}
                    elif arm_name == "rot_FS_WriteEM":
                        alpha = math.sqrt(nat_tgt["E_write"] / max(st_raw["E_write"], 1e-30)) if st_raw["E_write"] > 0.0 else 0.0
                        scale_info = {"scale": float(alpha), "status": "matched", "valid_match": True}
                    elif arm_name == "rot_FS_PostNormEM":
                        sol = solve_global_postnorm_scale(
                            st_raw["_scalars"],
                            target_e_post=nat_tgt["E_post"],
                            d_model=d_model,
                            eps=eps_n,
                            is_identity_norm=is_id_norm,
                        )
                        alpha = float(sol["scale"])
                        scale_info = sol
                        if not sol["valid_match"]:
                            arm_valid_state[(mode, arm_name)] = False
                    else:
                        raise ValueError(f"Unknown 4L arm {arm_name}")

                    st_eff = compute_write_and_postnorm_stats(da_live, dy_live, y_live, gamma64, eps_n, is_id_norm, scale=alpha)
                    prev_dy[lyr] = (dy_live * float(alpha)).cpu()
                    arm_live_state[(mode, arm_name)][str(lyr)] = {
                        "actual_frac": float(frac_r),
                        "scale_info": scale_info,
                        **_strip_private(st_eff),
                    }
                    del da_live, dy_live, y_live

            del R_dev, mu_r_by_mode
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for mode in modes:
            nat_4l_res = nat_4l_by_mode[mode]
            for arm_name in arm_names:
                arm_res = ctx.eval_multi_layer_delta_y(rot_dy_state[(mode, arm_name)], scored_only=True)
                rot_dy_state[(mode, arm_name)].clear()
                is_valid_rot = bool(arm_valid_state[(mode, arm_name)])
                rot_arms_by_mode_name[mode][arm_name].append({
                    "rot_k": int(rot_k),
                    **arm_res,
                    "pct_loss_increase_rot": float(arm_res["delta_pct_nll"]),
                    **_ratio_dict(arm_res, nat_4l_res),
                    "valid_match": is_valid_rot,
                    "validity_status": "valid" if is_valid_rot else "no_bracket_in_search_does_not_count",
                    "live_by_layer": arm_live_state[(mode, arm_name)],
                })

    modes_out: Dict[str, Any] = {}
    for mode in modes:
        nat_4l_res = nat_4l_by_mode[mode]
        arms_summary: Dict[str, Any] = {}
        nat_kl_vec = np.asarray(nat_4l_res["kl_per_seq"], dtype=np.float64)
        nat_kl_no0_vec = np.asarray(nat_4l_res["kl_no_pos0_per_seq"], dtype=np.float64)
        for arm_name in arm_names:
            entries = rot_arms_by_mode_name[mode][arm_name]
            rot_k_n = np.asarray([e["kl_per_seq"] for e in entries], dtype=np.float64)
            rot_k_n_no0 = np.asarray([e["kl_no_pos0_per_seq"] for e in entries], dtype=np.float64)
            val_flags_4l = []
            inv_cells_4l = []
            for e in entries:
                ok_e, reason_e = _cell_is_valid_match(e)
                val_flags_4l.append(ok_e)
                if not ok_e:
                    inv_cells_4l.append({"rot_k": int(e["rot_k"]), "reason": reason_e})
            val_agg_4l = _aggregate_validity(val_flags_4l, inv_cells_4l)
            arms_summary[arm_name] = {
                "rot_over_nat": _summarize_rot_scalars([e["rot_over_nat"] for e in entries]),
                "rot_over_nat_no_pos0": _summarize_rot_scalars([e["rot_over_nat_no_pos0"] for e in entries]),
                **val_agg_4l,
                "anova_4l": two_way_crossed_anova_ratio(rot_k_n, nat_kl_vec, eval_article_ids),
                "bootstrap_4l": bootstrap_tuple_aware_4l(rot_k_n, nat_kl_vec, eval_article_ids, n_boot=n_boot, seed=seed),
                "anova_4l_no_pos0": two_way_crossed_anova_ratio(rot_k_n_no0, nat_kl_no0_vec, eval_article_ids),
                "bootstrap_4l_no_pos0": bootstrap_tuple_aware_4l(rot_k_n_no0, nat_kl_no0_vec, eval_article_ids, n_boot=n_boot, seed=seed + 1),
                "per_rotation": entries,
            }

        modes_out[mode] = {
            "native": nat_4l_res,
            "arms": arms_summary,
            "postnorm_is_identity": bool(not has_post_norm),
        }

    return {
        "layers": layers_sorted,
        "k_rotations": int(k_rotations),
        "identity_control_4l": {
            "kl_mean": float(id_4l_res["kl_mean"]),
            "kl_max_tok": float(id_4l_res["kl_max_tok"]),
            "gate_pass": bool(id_4l_res["kl_mean"] < IDENTITY_KL_GATE),
        },
        "modes": modes_out,
    }


@torch.inference_mode()
def evaluate_dense_checkpoint_v6_exp4(
    adapter: MLPAdapter,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    eval_article_ids: Sequence[int],
    layers: Sequence[int],
    model_key: str,
    modes: Sequence[str] = ("zero", "cond_mean"),
    q: float = DEFAULT_Q,
    k_rotations: int = DEFAULT_K_ROTATIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    device: Optional[torch.device] = None,
    run_final_extras: bool = False,
    run_191_vs_192_audit: bool = False,
    run_4l_bridge: bool = False,
    force_full_pass: bool = False,
) -> Dict[str, Any]:
    """Run full V6-Exp4 pure-FP32 dense checkpoint evaluation.

    Includes:
      - Exact 191-token scored support (0..T-2) + zero-cost `no_pos0` & `pos0_energy_share`.
      - Exact suffix-layer execution gated by `assert_parity_gate` on every layer.
      - Full 6-arm fixed-support identification matrix (`native`, `rot_raw`, `rot_EM_prefix`,
        `rot_FS_ActEM`, `rot_FS_WriteEM`, `rot_FS_PostNormEM` / Pythia `rot_FS_WriteEM_PerTok`,
        plus `rot_FS_PostNormEM_PerTok` on OLMo-3 final).
      - Full FP64 diagnostics (energies, `G_W_down`, `chi_cross`, radial/tangential, 3-term DC
        identity `< 1e-9`, cal-vs-eval drift, `Q1..Q5` quintiles).
      - On final checkpoints (`run_final_extras=True`): native & rotated dose curves
        (`alpha in {0.25, 0.50, 1.00}`) + 7 controlled sensitivity contrasts (5-fold article
        cross-fit, eval oracle, write-matched, postnorm-matched, pertok-matched, K=3 permuted-mu
        direction control, DC-only).
      - Optional `191-vs-192` parity audit (`OLMo-3` final) and simultaneous `4L` bridge.
    """
    enforce_pure_fp32_env_res = enforce_pure_fp32_no_tf32()
    if device is None:
        device = next(adapter.model.parameters()).device

    loaded_param_dtypes = sorted({str(p.dtype) for p in adapter.model.parameters() if p.is_floating_point()})
    assert loaded_param_dtypes == ["torch.float32"], (
        f"Pure FP32 gate FAILED: found param dtypes {loaded_param_dtypes}"
    )

    cal_t = torch.as_tensor(cal_ids, dtype=torch.long)
    eval_t = torch.as_tensor(eval_ids, dtype=torch.long)
    layers_list = [int(l) for l in layers]
    modes_list = list(modes)
    d_mlp = int(adapter.d_mlp)
    d_model = int(adapter.d_model)
    has_post_norm = adapter._post_mlp_norm(layers_list[0]) is not None

    # Pass 1a: Capture calibration activations on cal_ids
    a_cal_by_layer = _capture_cal_activations_dense(
        adapter=adapter,
        cal_ids=cal_t,
        layers=layers_list,
        batch_size=int(batch_size),
        device=device,
    )

    # Pass 1b: Build exact suffix execution context on eval_ids
    ctx = SuffixExecutionContext(
        model=adapter.model,
        layers_all=adapter.layers,
        target_layers=layers_list,
        eval_ids=eval_t,
        batch_size=int(batch_size),
        device=device,
        capture_down_pre_fn=adapter._down_proj_module,
        post_norm_fn=adapter._post_mlp_norm,
        force_full_pass=force_full_pass,
    )

    arm6_name = "rot_FS_PostNormEM" if has_post_norm else "rot_FS_WriteEM_PerTok"
    core_rot_arms = ["rot_raw", "rot_EM_prefix", "rot_FS_ActEM", "rot_FS_WriteEM", arm6_name]
    if has_post_norm and run_final_extras:
        core_rot_arms.append("rot_FS_PostNormEM_PerTok")

    per_layer_results: Dict[str, Any] = {}
    parity_by_layer: Dict[str, Any] = {}

    for lyr in layers_list:
        W_down = adapter._down_proj_module(lyr).weight.detach().to(device=device, dtype=torch.float32)
        post_norm = adapter._post_mlp_norm(lyr)
        is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(post_norm, d_model, device)

        # Strict 191-token scored support (0..T-2); position T-1 untouched!
        a_cal_s = a_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        a_eval_s = ctx.a_eval_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        y_base_s = ctx.y_base_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)

        # Calibration native masks & means
        mask_cal_nat, tau_cal_nat, frac_cal_nat, _ = build_exact_rank_mask(
            a_cal_s.abs(), q=float(q), tie_seed=derive_seed("v6_cal_nat", model_key, lyr, seed)
        )
        mu_cal_nat_cond, n_empty_nat_cal = compute_cond_bulk_mean_fp32(a_cal_s, mask_cal_nat)
        mu_cal_nat_uncond = compute_uncond_mean_fp32(a_cal_s) if "uncond_mean" in modes_list else None
        del mask_cal_nat

        # Eval native exact-rank mask on scored support 0..T-2
        mask_eval_nat, tau_eval_nat, frac_eval_nat, ties_eval_nat = build_exact_rank_mask(
            a_eval_s.abs(), q=float(q), tie_seed=derive_seed("v6_eval_nat", model_key, lyr, seed)
        )
        cal_eval_drift_nat = compute_cal_eval_drift_fp64(mu_cal_nat_cond, a_eval_s, mask_eval_nat, W_down)

        # Precompute native deltas & run parity gate on nat_zero
        nat_mode_data: Dict[str, Dict[str, Any]] = {}
        nat_da_cache: Dict[str, torch.Tensor] = {}
        nat_dy_cache: Dict[str, torch.Tensor] = {}
        nat_kl_tok_cache: Dict[str, np.ndarray] = {}
        nat_stats_cache: Dict[str, Dict[str, Any]] = {}

        for mode in modes_list:
            mu_m = (
                None
                if mode == "zero"
                else (mu_cal_nat_cond if mode == "cond_mean" else mu_cal_nat_uncond)
            )
            da_nat = _build_mode_delta_coord(a_eval_s, mask_eval_nat, mode, mu_m)
            dy_nat = F.linear(da_nat, W_down)

            if mode == "zero":
                parity_rep = ctx.verify_suffix_parity(
                    layer=lyr,
                    delta_y_full_tensor=dy_nat,
                    delta_a_full_tensor=da_nat,
                    scored_only=True,
                )
                parity_by_layer[str(lyr)] = parity_rep

            st_nat = compute_write_and_postnorm_stats(da_nat, dy_nat, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
            chi_nat = compute_chi_cross_fp64(da_nat, W_down, st_nat["E_write"])
            need_tok_kl = (mode in ("zero", "cond_mean"))
            eval_nat = ctx.eval_delta_y(lyr, dy_nat, scored_only=True, return_per_tok_kl=need_tok_kl)
            if need_tok_kl:
                nat_kl_tok_cache[mode] = eval_nat.pop("_kl_per_tok")

            nat_da_cache[mode] = da_nat
            nat_dy_cache[mode] = dy_nat
            nat_stats_cache[mode] = st_nat
            nat_mode_data[mode] = {
                **eval_nat,
                "actual_frac": float(frac_eval_nat),
                "tau_eval": float(tau_eval_nat),
                "n_boundary_ties": int(ties_eval_nat),
                "chi_cross_diag": chi_nat,
                **_strip_private(st_nat),
            }

        # Exact 3-term DC bias identity & Q1..Q5 quintiles for native cond_mean vs zero
        nat_dc_identity: Optional[Dict[str, Any]] = None
        nat_quintiles: Optional[Dict[str, Any]] = None
        dy_nat_dc: Optional[torch.Tensor] = None
        if "zero" in modes_list and "cond_mean" in modes_list:
            da_nat_dc = torch.where(mask_eval_nat, mu_cal_nat_cond.view(1, 1, -1).expand_as(a_eval_s), torch.zeros_like(a_eval_s))
            dy_nat_dc = F.linear(da_nat_dc, W_down)
            nat_dc_identity = compute_dc_bias_3term_identity_fp64(
                dy_zero=nat_dy_cache["zero"],
                dy_dc=dy_nat_dc,
                dy_cond=nat_dy_cache["cond_mean"],
            )
            act_norm_tok = torch.linalg.norm(a_eval_s.to(torch.float64), dim=-1).cpu().numpy()
            nat_quintiles = compute_quintile_diagnostics(
                act_norm_tok=act_norm_tok,
                kl_zero_tok=nat_kl_tok_cache["zero"],
                kl_cond_tok=nat_kl_tok_cache["cond_mean"],
                e_write_zero_tok=nat_stats_cache["zero"]["_e_write_tok"],
                e_write_cond_tok=nat_stats_cache["cond_mean"]["_e_write_tok"],
                e_post_zero_tok=nat_stats_cache["zero"]["_e_post_tok"],
                e_post_cond_tok=nat_stats_cache["cond_mean"]["_e_post_tok"],
            )
            del da_nat_dc

        # Native dose curves (if run_final_extras)
        dose_curves_native: Dict[str, Dict[str, Any]] = {}
        if run_final_extras:
            for mode in ("zero", "cond_mean"):
                if mode not in modes_list:
                    continue
                dose_curves_native[mode] = {}
                for alpha_d in DOSE_ALPHAS:
                    a_key = f"{alpha_d:.2f}"
                    if math.isclose(alpha_d, 1.0):
                        dose_curves_native[mode][a_key] = {
                            "alpha": float(alpha_d),
                            "kl_mean": float(nat_mode_data[mode]["kl_mean"]),
                            "kl_max_tok": float(nat_mode_data[mode]["kl_max_tok"]),
                            "kl_per_seq": list(nat_mode_data[mode]["kl_per_seq"]),
                            "abl_nll": float(nat_mode_data[mode]["abl_nll"]),
                            "nll_per_seq": list(nat_mode_data[mode]["nll_per_seq"]),
                            "delta_pct_nll": float(nat_mode_data[mode]["delta_pct_nll"]),
                            "kl_no_pos0_mean": float(nat_mode_data[mode]["kl_no_pos0_mean"]),
                            "kl_no_pos0_per_seq": list(nat_mode_data[mode]["kl_no_pos0_per_seq"]),
                            "abl_nll_no_pos0": float(nat_mode_data[mode]["abl_nll_no_pos0"]),
                            "delta_pct_nll_no_pos0": float(nat_mode_data[mode]["delta_pct_nll_no_pos0"]),
                            "pos0_kl_share": float(nat_mode_data[mode]["pos0_kl_share"]),
                            **_strip_private(nat_stats_cache[mode]),
                        }
                    else:
                        st_d = compute_write_and_postnorm_stats(
                            nat_da_cache[mode], nat_dy_cache[mode], y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_d
                        )
                        ev_d = ctx.eval_delta_y(lyr, nat_dy_cache[mode] * float(alpha_d), scored_only=True)
                        dose_curves_native[mode][a_key] = {
                            "alpha": float(alpha_d),
                            **ev_d,
                            **_strip_private(st_d),
                        }

        # Controlled sensitivity contrasts for native cond_mean vs zero (OLMo-3 final & Pythia-6.9B final)
        sensitivity_contrasts: Optional[Dict[str, Any]] = None
        if run_final_extras and ("zero" in modes_list) and ("cond_mean" in modes_list):
            sensitivity_contrasts = {}
            st_z = nat_stats_cache["zero"]
            st_c = nat_stats_cache["cond_mean"]
            dy_z = nat_dy_cache["zero"]
            dy_c = nat_dy_cache["cond_mean"]
            da_c = nat_da_cache["cond_mean"]

            # 1. nat_cond_xfit_mu: 5-fold article-cross-fitted bulk mean
            folds = build_5fold_article_xfit_folds(eval_article_ids, n_folds=5, seed=seed)
            da_xfit = torch.zeros_like(a_eval_s)
            fold_meta: List[Dict[str, Any]] = []
            for f_info in folds:
                tr_idx = torch.as_tensor(f_info["train_blocks"], dtype=torch.long, device=device)
                va_idx = torch.as_tensor(f_info["val_blocks"], dtype=torch.long, device=device)
                a_tr = a_eval_s.index_select(0, tr_idx)
                m_tr, _, _, _ = build_exact_rank_mask(
                    a_tr.abs(), q=float(q), tie_seed=derive_seed("v6_xfit_tr", model_key, lyr, f_info["fold"], seed)
                )
                mu_fold, n_emp_f = compute_cond_bulk_mean_fp32(a_tr, m_tr)
                a_va = a_eval_s.index_select(0, va_idx)
                m_va = mask_eval_nat.index_select(0, va_idx)
                da_va = _build_mode_delta_coord(a_va, m_va, "cond_mean", mu_fold)
                da_xfit.index_copy_(0, va_idx, da_va)
                fold_meta.append({
                    "fold": f_info["fold"],
                    "n_val_articles": len(f_info["val_articles"]),
                    "n_train_articles": len(f_info["train_articles"]),
                    "n_val_blocks": len(f_info["val_blocks"]),
                    "n_empty_bulk_neurons": int(n_emp_f),
                })
                del a_tr, m_tr, mu_fold, a_va, m_va, da_va
            dy_xfit = F.linear(da_xfit, W_down)
            st_xfit = compute_write_and_postnorm_stats(da_xfit, dy_xfit, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
            ev_xfit = ctx.eval_delta_y(lyr, dy_xfit, scored_only=True)
            sensitivity_contrasts["nat_cond_xfit_mu"] = {
                **ev_xfit,
                **_strip_private(st_xfit),
                "cond_over_zero": float(ev_xfit["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                "folds": fold_meta,
            }
            del da_xfit, dy_xfit

            # 2. nat_cond_oracle_eval_mu: transductive eval-mean diagnostic
            mu_oracle, n_emp_ora = compute_cond_bulk_mean_fp32(a_eval_s, mask_eval_nat)
            da_ora = _build_mode_delta_coord(a_eval_s, mask_eval_nat, "cond_mean", mu_oracle)
            dy_ora = F.linear(da_ora, W_down)
            st_ora = compute_write_and_postnorm_stats(da_ora, dy_ora, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
            ev_ora = ctx.eval_delta_y(lyr, dy_ora, scored_only=True)
            sensitivity_contrasts["nat_cond_oracle_eval_mu"] = {
                **ev_ora,
                **_strip_private(st_ora),
                "cond_over_zero": float(ev_ora["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                "n_empty_bulk_neurons": int(n_emp_ora),
            }
            del mu_oracle, da_ora, dy_ora

            # 3. nat_cond_scaled_to_zero_write: scale cond_mean delta to match zero pre-norm write
            alpha_cw = math.sqrt(st_z["E_write"] / max(st_c["E_write"], 1e-30)) if st_c["E_write"] > 0.0 else 0.0
            st_cw = compute_write_and_postnorm_stats(da_c, dy_c, y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_cw)
            ev_cw = ctx.eval_delta_y(lyr, dy_c * float(alpha_cw), scored_only=True)
            sensitivity_contrasts["nat_cond_scaled_to_zero_write"] = {
                "scale": float(alpha_cw),
                **ev_cw,
                **_strip_private(st_cw),
                "cond_over_zero": float(ev_cw["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
            }

            # 4. nat_cond_scaled_to_zero_postnorm (OLMo-3 only)
            if not is_id_norm:
                sol_cp = solve_global_postnorm_scale(
                    st_c["_scalars"],
                    target_e_post=st_z["E_post"],
                    d_model=d_model,
                    eps=eps_n,
                    is_identity_norm=False,
                )
                a_cp = float(sol_cp["scale"])
                st_cp = compute_write_and_postnorm_stats(da_c, dy_c, y_base_s, gamma64, eps_n, is_id_norm, scale=a_cp)
                ev_cp = ctx.eval_delta_y(lyr, dy_c * a_cp, scored_only=True)
                sensitivity_contrasts["nat_cond_scaled_to_zero_postnorm"] = {
                    "scale_info": sol_cp,
                    **ev_cp,
                    **_strip_private(st_cp),
                    "cond_over_zero": float(ev_cp["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                }

            # 5. nat_cond_pertok_to_zero_postnorm (OLMo-3) / nat_cond_pertok_to_zero_write (Pythia)
            pt_scales, pt_meta = solve_pertok_postnorm_scales(
                st_c["_scalars"],
                target_e_post_tok=st_z["_e_post_tok"],
                d_model=d_model,
                eps=eps_n,
                is_identity_norm=is_id_norm,
            )
            pt_scales_t = torch.as_tensor(pt_scales, dtype=torch.float32, device=device).unsqueeze(-1)
            dy_pt = dy_c * pt_scales_t
            da_pt = da_c * pt_scales_t
            st_pt = compute_write_and_postnorm_stats(da_pt, dy_pt, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
            ev_pt = ctx.eval_delta_y(lyr, dy_pt, scored_only=True)
            pt_key = "nat_cond_pertok_to_zero_postnorm" if not is_id_norm else "nat_cond_pertok_to_zero_write"
            sensitivity_contrasts[pt_key] = {
                "pertok_meta": pt_meta,
                **ev_pt,
                **_strip_private(st_pt),
                "cond_over_zero": float(ev_pt["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
            }
            del pt_scales_t, dy_pt, da_pt

            # 6. nat_zero_plus_perm_mu_write_matched (Claude P0-6: K=3 seeds {7,8,9}, pre-norm + OLMo-3 post-norm!)
            perm_entries: List[Dict[str, Any]] = []
            for p_seed in PERM_MU_SEEDS:
                rng_p = np.random.default_rng(int(derive_seed("v6_perm_mu", model_key, lyr, p_seed)))
                perm_idx = rng_p.permutation(d_mlp)
                if d_mlp > 1 and np.array_equal(perm_idx, np.arange(d_mlp)):
                    perm_idx = np.roll(perm_idx, 1)
                mu_perm = mu_cal_nat_cond.index_select(0, torch.as_tensor(perm_idx, dtype=torch.long, device=device))
                da_perm = _build_mode_delta_coord(a_eval_s, mask_eval_nat, "cond_mean", mu_perm)
                dy_perm = F.linear(da_perm, W_down)
                st_perm_raw = compute_write_and_postnorm_stats(da_perm, dy_perm, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)

                # Pre-norm write-matched to nat_cond
                alpha_pw = math.sqrt(st_c["E_write"] / max(st_perm_raw["E_write"], 1e-30)) if st_perm_raw["E_write"] > 0.0 else 0.0
                st_pw = compute_write_and_postnorm_stats(da_perm, dy_perm, y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_pw)
                ev_pw = ctx.eval_delta_y(lyr, dy_perm * float(alpha_pw), scored_only=True)

                entry_p: Dict[str, Any] = {
                    "perm_seed": int(p_seed),
                    "raw_energies": _strip_private(st_perm_raw),
                    "pre_write_matched": {
                        "scale": float(alpha_pw),
                        **ev_pw,
                        **_strip_private(st_pw),
                        "over_nat_zero": float(ev_pw["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                        "over_nat_cond": float(ev_pw["kl_mean"] / max(nat_mode_data["cond_mean"]["kl_mean"], 1e-12)),
                    },
                }

                # On OLMo-3, ALSO match exact Post-RMSNorm write of nat_cond!
                if not is_id_norm:
                    sol_pp = solve_global_postnorm_scale(
                        st_perm_raw["_scalars"],
                        target_e_post=st_c["E_post"],
                        d_model=d_model,
                        eps=eps_n,
                        is_identity_norm=False,
                    )
                    a_pp = float(sol_pp["scale"])
                    st_pp = compute_write_and_postnorm_stats(da_perm, dy_perm, y_base_s, gamma64, eps_n, is_id_norm, scale=a_pp)
                    ev_pp = ctx.eval_delta_y(lyr, dy_perm * a_pp, scored_only=True)
                    entry_p["postnorm_matched"] = {
                        "scale_info": sol_pp,
                        **ev_pp,
                        **_strip_private(st_pp),
                        "over_nat_zero": float(ev_pp["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                        "over_nat_cond": float(ev_pp["kl_mean"] / max(nat_mode_data["cond_mean"]["kl_mean"], 1e-12)),
                    }
                perm_entries.append(entry_p)
                del mu_perm, da_perm, dy_perm

            perm_summary: Dict[str, Any] = {
                "seeds": [int(s) for s in PERM_MU_SEEDS],
                "pre_write_matched_kl": _summarize_rot_scalars([e["pre_write_matched"]["kl_mean"] for e in perm_entries]),
                "pre_write_matched_over_zero": _summarize_rot_scalars([e["pre_write_matched"]["over_nat_zero"] for e in perm_entries]),
                "pre_write_matched_over_cond": _summarize_rot_scalars([e["pre_write_matched"]["over_nat_cond"] for e in perm_entries]),
                "per_seed": perm_entries,
            }
            if not is_id_norm:
                perm_summary["postnorm_matched_kl"] = _summarize_rot_scalars([e["postnorm_matched"]["kl_mean"] for e in perm_entries])
                perm_summary["postnorm_matched_over_zero"] = _summarize_rot_scalars([e["postnorm_matched"]["over_nat_zero"] for e in perm_entries])
                perm_summary["postnorm_matched_over_cond"] = _summarize_rot_scalars([e["postnorm_matched"]["over_nat_cond"] for e in perm_entries])
            sensitivity_contrasts["nat_zero_plus_perm_mu_write_matched"] = perm_summary

            # 7. nat_dc_only (+m * mu_cal alone)
            assert dy_nat_dc is not None
            da_dc_only = torch.where(mask_eval_nat, mu_cal_nat_cond.view(1, 1, -1).expand_as(a_eval_s), torch.zeros_like(a_eval_s))
            st_dc = compute_write_and_postnorm_stats(da_dc_only, dy_nat_dc, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
            ev_dc = ctx.eval_delta_y(lyr, dy_nat_dc, scored_only=True)
            sensitivity_contrasts["nat_dc_only"] = {
                **ev_dc,
                **_strip_private(st_dc),
                "over_nat_zero": float(ev_dc["kl_mean"] / max(nat_mode_data["zero"]["kl_mean"], 1e-12)),
                "over_nat_cond": float(ev_dc["kl_mean"] / max(nat_mode_data["cond_mean"]["kl_mean"], 1e-12)),
            }
            del da_dc_only

        # Stream K Haar rotations strictly ONE matrix at a time!
        rotations_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes_list}
        identity_controls: List[Dict[str, Any]] = []
        dose_curves_rot_matched: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            m: {f"{a:.2f}": [] for a in DOSE_ALPHAS} for m in ("zero", "cond_mean") if m in modes_list
        }
        dose_curves_rot_pre_write: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            m: {f"{a:.2f}": [] for a in DOSE_ALPHAS} for m in ("zero", "cond_mean") if m in modes_list
        }
        dose_curves_rot_raw: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            m: {f"{a:.2f}": [] for a in DOSE_ALPHAS} for m in ("zero", "cond_mean") if m in modes_list
        }

        for rot_k in range(int(k_rotations)):
            rot_seed = derive_seed("v6_exp4_haar", model_key, lyr, rot_k, seed)
            R_dev, ortho_diag = generate_haar_orthogonal_fp64_to_fp32(d_mlp, seed=rot_seed, device=device)

            # Identity control strictly on scored support 0..T-2 (position T-1 untouched!)
            def _id_builder(_s: int, _e: int):
                def _hook(_mod, args):
                    a = args[0]
                    a_mod = a.clone()
                    a_s = a[:, :-1, :].to(torch.float32)
                    a_mod[:, :-1, :] = torch.matmul(torch.matmul(a_s, R_dev.t()), R_dev).to(dtype=a.dtype)
                    return (a_mod,) + args[1:]
                return _hook

            id_res = ctx.eval_down_pre_hook(lyr, _id_builder)
            assert id_res["kl_mean"] < IDENTITY_KL_GATE, (
                f"Identity control FAILED at {model_key} L={lyr} k={rot_k}: kl={id_res['kl_mean']:.3e}"
            )
            identity_controls.append({
                "rot_k": int(rot_k),
                "rot_seed": int(rot_seed),
                "kl_identity_control": float(id_res["kl_mean"]),
                "kl_identity_control_max_tok": float(id_res["kl_max_tok"]),
                "kl_identity_no_pos0": float(id_res["kl_no_pos0_mean"]),
                **ortho_diag,
                "gate_pass": bool(id_res["kl_mean"] < IDENTITY_KL_GATE),
            })

            # Fit rotated calibration means on scored support 0..T-2
            z_cal_s = torch.matmul(a_cal_s, R_dev.t())
            mask_cal_rot, _, _, _ = build_exact_rank_mask(
                z_cal_s.abs(), q=float(q), tie_seed=derive_seed("v6_cal_rot", model_key, lyr, rot_k, seed)
            )
            mu_cal_rot_cond, n_empty_rot_cal = compute_cond_bulk_mean_fp32(z_cal_s, mask_cal_rot)
            mu_cal_rot_uncond = compute_uncond_mean_fp32(z_cal_s) if "uncond_mean" in modes_list else None
            del z_cal_s, mask_cal_rot

            # Eval rotated exact-rank mask on scored support 0..T-2
            z_eval_s = torch.matmul(a_eval_s, R_dev.t())
            mask_eval_rot, tau_eval_rot, frac_eval_rot, ties_eval_rot = build_exact_rank_mask(
                z_eval_s.abs(), q=float(q), tie_seed=derive_seed("v6_eval_rot", model_key, lyr, rot_k, seed)
            )
            assert abs(frac_eval_nat - frac_eval_rot) == 0.0, (
                f"Exact count match FAILED at L={lyr} k={rot_k}: nat={frac_eval_nat}, rot={frac_eval_rot}"
            )

            W_rot_eff = torch.matmul(W_down, R_dev.t())  # [d_model, d_mlp]
            cal_eval_drift_rot = compute_cal_eval_drift_fp64(mu_cal_rot_cond, z_eval_s, mask_eval_rot, W_rot_eff)

            rot_dy_mode_cache: Dict[str, torch.Tensor] = {}

            for mode in modes_list:
                mu_rm = (
                    None
                    if mode == "zero"
                    else (mu_cal_rot_cond if mode == "cond_mean" else mu_cal_rot_uncond)
                )
                dz_rot = _build_mode_delta_coord(z_eval_s, mask_eval_rot, mode, mu_rm)
                da_rot = torch.matmul(dz_rot, R_dev)
                dy_rot = F.linear(da_rot, W_down)
                rot_dy_mode_cache[mode] = dy_rot

                st_raw = compute_write_and_postnorm_stats(da_rot, dy_rot, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
                chi_rot = compute_chi_cross_fp64(dz_rot, W_rot_eff, st_raw["E_write"])

                nat_m = nat_mode_data[mode]
                nat_st = nat_stats_cache[mode]
                arms_out: Dict[str, Any] = {}

                # Arm 2: rot_raw (92.2% exact count match)
                ev_raw = ctx.eval_delta_y(lyr, dy_rot, scored_only=True)
                arms_out["rot_raw"] = {
                    **ev_raw,
                    **_ratio_dict(ev_raw, nat_m),
                    "actual_frac": float(frac_eval_rot),
                    "frac_diff_vs_nat": float(frac_eval_rot - frac_eval_nat),
                    "scale": 1.0,
                    "valid_match": True,
                    "validity_status": "valid",
                    "chi_cross_diag": chi_rot,
                    **_strip_private(st_raw),
                }

                # Arm 3: rot_EM_prefix (legacy support-shrinking activation-energy prefix)
                e_elem = (
                    z_eval_s.pow(2)
                    if mode == "zero"
                    else (z_eval_s - mu_rm.view(1, 1, -1)).pow(2)
                )
                m_em, k_em, frac_em, ach_em_act, rel_em_act = build_energy_matched_mask(
                    e_elem,
                    target_energy=nat_st["E_act"],
                    tie_seed=derive_seed("v6_em_prefix", model_key, lyr, rot_k, mode, seed),
                    sort_key_tensor=z_eval_s.abs(),
                )
                dz_em = _build_mode_delta_coord(z_eval_s, m_em, mode, mu_rm)
                da_em = torch.matmul(dz_em, R_dev)
                dy_em = F.linear(da_em, W_down)
                st_em = compute_write_and_postnorm_stats(da_em, dy_em, y_base_s, gamma64, eps_n, is_id_norm, scale=1.0)
                ev_em = ctx.eval_delta_y(lyr, dy_em, scored_only=True)
                arms_out["rot_EM_prefix"] = {
                    **ev_em,
                    **_ratio_dict(ev_em, nat_m),
                    "k_energy": int(k_em),
                    "rot_frac_ablated": float(frac_em),
                    "target_E_act": float(nat_st["E_act"]),
                    "achieved_E_act": float(st_em["E_act"]),
                    "E_act_rel_err": float(abs(st_em["E_act"] - nat_st["E_act"]) / max(nat_st["E_act"], 1e-30)),
                    "valid_match": True,
                    "validity_status": "valid",
                    **_strip_private(st_em),
                }
                del e_elem, m_em, dz_em, da_em, dy_em

                # Arm 4: rot_FS_ActEM (fixed 92.2% support, alpha_act = ||d_nat||_F / ||d_rot||_F)
                alpha_act = math.sqrt(nat_st["E_act"] / max(st_raw["E_act"], 1e-30)) if st_raw["E_act"] > 0.0 else 0.0
                st_act = compute_write_and_postnorm_stats(da_rot, dy_rot, y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_act)
                ev_act = ctx.eval_delta_y(lyr, dy_rot * float(alpha_act), scored_only=True)
                e_act_rel_err = float(abs(st_act["E_act"] - nat_st["E_act"]) / max(nat_st["E_act"], 1e-30))
                act_valid = bool((nat_st["E_act"] == 0.0) or (st_raw["E_act"] > 0.0 and e_act_rel_err <= 1e-6))
                arms_out["rot_FS_ActEM"] = {
                    **ev_act,
                    **_ratio_dict(ev_act, nat_m),
                    "actual_frac": float(frac_eval_rot),
                    "alpha_act": float(alpha_act),
                    "E_act_rel_err": e_act_rel_err,
                    "valid_match": act_valid,
                    "validity_status": "valid" if act_valid else "no_bracket_in_search_does_not_count",
                    **_strip_private(st_act),
                }

                # Arm 5: rot_FS_WriteEM (fixed 92.2% support, alpha_write = ||W_down d_nat||_F / ||W_down d_rot||_F)
                alpha_write = math.sqrt(nat_st["E_write"] / max(st_raw["E_write"], 1e-30)) if st_raw["E_write"] > 0.0 else 0.0
                st_wr = compute_write_and_postnorm_stats(da_rot, dy_rot, y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_write)
                ev_wr = ctx.eval_delta_y(lyr, dy_rot * float(alpha_write), scored_only=True)
                e_wr_rel_err = float(abs(st_wr["E_write"] - nat_st["E_write"]) / max(nat_st["E_write"], 1e-30))
                wr_valid = bool((nat_st["E_write"] == 0.0) or (st_raw["E_write"] > 0.0 and e_wr_rel_err <= 1e-6))
                arms_out["rot_FS_WriteEM"] = {
                    **ev_wr,
                    **_ratio_dict(ev_wr, nat_m),
                    "actual_frac": float(frac_eval_rot),
                    "alpha_write": float(alpha_write),
                    "E_write_rel_err": e_wr_rel_err,
                    "valid_match": wr_valid,
                    "validity_status": "valid" if wr_valid else "no_bracket_in_search_does_not_count",
                    **_strip_private(st_wr),
                }

                # Arm 6: OLMo-3 -> rot_FS_PostNormEM (+ PerTok on final); Pythia -> assert alpha_post == alpha_write & run rot_FS_WriteEM_PerTok
                sol_post = solve_global_postnorm_scale(
                    st_raw["_scalars"],
                    target_e_post=nat_st["E_post"],
                    d_model=d_model,
                    eps=eps_n,
                    is_identity_norm=is_id_norm,
                )
                a_post_for_dose = float(sol_post["scale"])
                st_post_for_dose: Optional[Dict[str, Any]] = None
                ev_post_for_dose: Optional[Dict[str, Any]] = None
                if is_id_norm:
                    assert abs(float(sol_post["scale"]) - float(alpha_write)) <= 1e-12 * max(1.0, abs(alpha_write)), (
                        f"Pythia PostNorm identity assertion FAILED: alpha_post={sol_post['scale']} vs alpha_write={alpha_write}"
                    )
                    arms_out["rot_FS_WriteEM"]["postnorm_is_identity"] = True
                    arms_out["rot_FS_WriteEM"]["alpha_post_equals_alpha_write_verified"] = True

                    # Arm 6 slot on Pythia: rot_FS_WriteEM_PerTok
                    pt_sc, pt_meta = solve_pertok_postnorm_scales(
                        st_raw["_scalars"],
                        target_e_post_tok=nat_st["_e_write_tok"],
                        d_model=d_model,
                        eps=eps_n,
                        is_identity_norm=True,
                    )
                    pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=device).unsqueeze(-1)
                    dy_pt = dy_rot * pt_t
                    da_pt = da_rot * pt_t
                    st_pt = compute_write_and_postnorm_stats(da_pt, dy_pt, y_base_s, gamma64, eps_n, True, scale=1.0)
                    ev_pt = ctx.eval_delta_y(lyr, dy_pt, scored_only=True)
                    arms_out["rot_FS_WriteEM_PerTok"] = {
                        **ev_pt,
                        **_ratio_dict(ev_pt, nat_m),
                        "actual_frac": float(frac_eval_rot),
                        "pertok_meta": pt_meta,
                        "valid_match": bool(pt_meta["valid_match"]),
                        "validity_status": "valid" if pt_meta["valid_match"] else "no_bracket_in_search_does_not_count",
                        **_strip_private(st_pt),
                    }
                    del pt_t, dy_pt, da_pt
                else:
                    a_post = float(sol_post["scale"])
                    st_post = compute_write_and_postnorm_stats(da_rot, dy_rot, y_base_s, gamma64, eps_n, False, scale=a_post)
                    ev_post = ctx.eval_delta_y(lyr, dy_rot * a_post, scored_only=True)
                    st_post_for_dose = st_post
                    ev_post_for_dose = ev_post
                    arms_out["rot_FS_PostNormEM"] = {
                        **ev_post,
                        **_ratio_dict(ev_post, nat_m),
                        "actual_frac": float(frac_eval_rot),
                        "alpha_post": a_post,
                        "solver": sol_post,
                        "valid_match": bool(sol_post["valid_match"]),
                        "validity_status": "valid" if sol_post["valid_match"] else "no_bracket_in_search_does_not_count",
                        "E_post_rel_err": float(abs(st_post["E_post"] - nat_st["E_post"]) / max(nat_st["E_post"], 1e-30)),
                        **_strip_private(st_post),
                    }

                    # On OLMo-3 final, ALSO run rot_FS_PostNormEM_PerTok
                    if run_final_extras:
                        pt_sc, pt_meta = solve_pertok_postnorm_scales(
                            st_raw["_scalars"],
                            target_e_post_tok=nat_st["_e_post_tok"],
                            d_model=d_model,
                            eps=eps_n,
                            is_identity_norm=False,
                        )
                        pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=device).unsqueeze(-1)
                        dy_pt = dy_rot * pt_t
                        da_pt = da_rot * pt_t
                        st_pt = compute_write_and_postnorm_stats(da_pt, dy_pt, y_base_s, gamma64, eps_n, False, scale=1.0)
                        ev_pt = ctx.eval_delta_y(lyr, dy_pt, scored_only=True)
                        arms_out["rot_FS_PostNormEM_PerTok"] = {
                            **ev_pt,
                            **_ratio_dict(ev_pt, nat_m),
                            "actual_frac": float(frac_eval_rot),
                            "pertok_meta": pt_meta,
                            "valid_match": bool(pt_meta["valid_match"]),
                            "validity_status": "valid" if pt_meta["valid_match"] else "no_bracket_in_search_does_not_count",
                            **_strip_private(st_pt),
                        }
                        del pt_t, dy_pt, da_pt

                # Write-matched rotated dose curves (Codex P0-5: alpha in {0.25, 0.50, 1.00}) on final checkpoints
                if run_final_extras and mode in ("zero", "cond_mean"):
                    for alpha_d in DOSE_ALPHAS:
                        a_key = f"{alpha_d:.2f}"
                        nat_d = dose_curves_native[mode][a_key]
                        tgt_w_d = float(nat_d["E_write"])
                        tgt_p_d = float(nat_d["E_post"])

                        # Closed-form pre-norm write match scale
                        alpha_rot_w_d = (
                            math.sqrt(tgt_w_d / max(st_raw["E_write"], 1e-30))
                            if st_raw["E_write"] > 0.0
                            else 0.0
                        )

                        if is_id_norm:
                            if math.isclose(alpha_d, 1.0):
                                sol_dm = sol_post
                                alpha_match_d = float(alpha_write)
                                st_dm = st_wr
                                ev_dm = ev_wr
                            else:
                                sol_dm = solve_global_postnorm_scale(
                                    st_raw["_scalars"],
                                    target_e_post=tgt_w_d,
                                    d_model=d_model,
                                    eps=eps_n,
                                    is_identity_norm=True,
                                )
                                assert abs(float(sol_dm["scale"]) - float(alpha_rot_w_d)) <= 1e-12 * max(
                                    1.0, abs(alpha_rot_w_d)
                                ), (
                                    f"Pythia dose scale identity FAILED at alpha={alpha_d}: "
                                    f"sol={sol_dm['scale']} vs closed={alpha_rot_w_d}"
                                )
                                alpha_match_d = float(alpha_rot_w_d)
                                st_dm = compute_write_and_postnorm_stats(
                                    da_rot, dy_rot, y_base_s, gamma64, eps_n, True, scale=alpha_match_d
                                )
                                ev_dm = ctx.eval_delta_y(lyr, dy_rot * alpha_match_d, scored_only=True)
                            rel_err_primary = float(abs(st_dm["E_write"] - tgt_w_d) / max(tgt_w_d, 1e-30)) if tgt_w_d > 0.0 else 0.0
                            matched_qty = "pre_norm_write_energy_identity_norm"
                        else:
                            if math.isclose(alpha_d, 1.0):
                                sol_dm = sol_post
                                alpha_match_d = float(a_post_for_dose)
                                assert st_post_for_dose is not None and ev_post_for_dose is not None
                                st_dm = st_post_for_dose
                                ev_dm = ev_post_for_dose
                            else:
                                sol_dm = solve_global_postnorm_scale(
                                    st_raw["_scalars"],
                                    target_e_post=tgt_p_d,
                                    d_model=d_model,
                                    eps=eps_n,
                                    is_identity_norm=False,
                                )
                                alpha_match_d = float(sol_dm["scale"])
                                st_dm = compute_write_and_postnorm_stats(
                                    da_rot, dy_rot, y_base_s, gamma64, eps_n, False, scale=alpha_match_d
                                )
                                ev_dm = ctx.eval_delta_y(lyr, dy_rot * alpha_match_d, scored_only=True)
                            rel_err_primary = float(abs(st_dm["E_post"] - tgt_p_d) / max(tgt_p_d, 1e-30)) if tgt_p_d > 0.0 else 0.0
                            matched_qty = "post_rmsnorm_write_energy"

                            # Secondary diagnostic on OLMo-3: pre-norm write-matched rotated dose
                            if math.isclose(alpha_d, 1.0):
                                st_pw_d = st_wr
                                ev_pw_d = ev_wr
                            else:
                                st_pw_d = compute_write_and_postnorm_stats(
                                    da_rot, dy_rot, y_base_s, gamma64, eps_n, False, scale=alpha_rot_w_d
                                )
                                ev_pw_d = ctx.eval_delta_y(lyr, dy_rot * float(alpha_rot_w_d), scored_only=True)
                            pw_rel_err_d = float(abs(st_pw_d["E_write"] - tgt_w_d) / max(tgt_w_d, 1e-30)) if tgt_w_d > 0.0 else 0.0
                            pw_valid_d = bool((tgt_w_d == 0.0) or (st_raw["E_write"] > 0.0 and pw_rel_err_d <= 1e-6))
                            dose_curves_rot_pre_write[mode][a_key].append({
                                "rot_k": int(rot_k),
                                "alpha": float(alpha_d),
                                "native_alpha": float(alpha_d),
                                "alpha_rot_match": float(alpha_rot_w_d),
                                "target_E_write": tgt_w_d,
                                "target_E_post": tgt_p_d,
                                "E_write_rel_err": pw_rel_err_d,
                                "rel_err": pw_rel_err_d,
                                "match_status": "matched" if pw_valid_d else "no_bracket_in_search",
                                "valid_match": pw_valid_d,
                                "validity_status": "valid" if pw_valid_d else "no_bracket_in_search_does_not_count",
                                **_ratio_dict(ev_pw_d, nat_d),
                                **ev_pw_d,
                                **_strip_private(st_pw_d),
                            })

                        e_w_err_d = float(abs(st_dm["E_write"] - tgt_w_d) / max(tgt_w_d, 1e-30)) if tgt_w_d > 0.0 else 0.0
                        e_p_err_d = float(abs(st_dm["E_post"] - tgt_p_d) / max(tgt_p_d, 1e-30)) if tgt_p_d > 0.0 else 0.0
                        dm_valid = bool(sol_dm["valid_match"])
                        dose_curves_rot_matched[mode][a_key].append({
                            "rot_k": int(rot_k),
                            "alpha": float(alpha_d),
                            "native_alpha": float(alpha_d),
                            "alpha_rot_match": float(alpha_match_d),
                            "alpha_rot_write": float(alpha_rot_w_d),
                            "matched_quantity": matched_qty,
                            "target_E_write": tgt_w_d,
                            "target_E_post": tgt_p_d,
                            "E_write_rel_err": e_w_err_d,
                            "E_post_rel_err": e_p_err_d,
                            "rel_err": float(sol_dm["rel_err"]),
                            "achieved_rel_err": rel_err_primary,
                            "match_status": str(sol_dm["status"]),
                            "valid_match": dm_valid,
                            "validity_status": "valid" if dm_valid else "no_bracket_in_search_does_not_count",
                            "solver": sol_dm,
                            **_ratio_dict(ev_dm, nat_d),
                            **ev_dm,
                            **_strip_private(st_dm),
                        })

                        # Secondary diagnostic: unmatched raw-alpha rotated dose (rot_raw_alpha)
                        if math.isclose(alpha_d, 1.0):
                            st_dr = st_raw
                            ev_dr = ev_raw
                        else:
                            st_dr = compute_write_and_postnorm_stats(
                                da_rot, dy_rot, y_base_s, gamma64, eps_n, is_id_norm, scale=alpha_d
                            )
                            ev_dr = ctx.eval_delta_y(lyr, dy_rot * float(alpha_d), scored_only=True)
                        dose_curves_rot_raw[mode][a_key].append({
                            "rot_k": int(rot_k),
                            "alpha": float(alpha_d),
                            "native_alpha": float(alpha_d),
                            **_ratio_dict(ev_dr, nat_d),
                            **ev_dr,
                            **_strip_private(st_dr),
                        })

                rotations_by_mode[mode].append({
                    "rot_k": int(rot_k),
                    "rot_seed": int(rot_seed),
                    "tau_eval": float(tau_eval_rot),
                    "n_boundary_ties": int(ties_eval_rot),
                    "n_empty_bulk_neurons_cal": int(n_empty_rot_cal),
                    "cal_eval_drift": cal_eval_drift_rot,
                    "arms": arms_out,
                })
                del dz_rot, da_rot

            # Rotated 3-term DC bias identity (cond_mean vs zero) for this rotation
            if "zero" in modes_list and "cond_mean" in modes_list:
                dz_rot_dc = torch.where(
                    mask_eval_rot,
                    mu_cal_rot_cond.view(1, 1, -1).expand_as(z_eval_s),
                    torch.zeros_like(z_eval_s),
                )
                dy_rot_dc = F.linear(torch.matmul(dz_rot_dc, R_dev), W_down)
                rot_dc_id = compute_dc_bias_3term_identity_fp64(
                    dy_zero=rot_dy_mode_cache["zero"],
                    dy_dc=dy_rot_dc,
                    dy_cond=rot_dy_mode_cache["cond_mean"],
                )
                rotations_by_mode["cond_mean"][-1]["dc_bias_3term_identity"] = rot_dc_id
                del dz_rot_dc, dy_rot_dc

            del R_dev, W_rot_eff, z_eval_s, mask_eval_rot, mu_cal_rot_cond, mu_cal_rot_uncond, rot_dy_mode_cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Per-layer uncertainty summaries per mode & arm
        modes_layer_out: Dict[str, Any] = {}
        for mode in modes_list:
            nat_kl_seq = np.asarray(nat_mode_data[mode]["kl_per_seq"], dtype=np.float64)
            nat_kl_no0_seq = np.asarray(nat_mode_data[mode]["kl_no_pos0_per_seq"], dtype=np.float64)
            arm_summaries: Dict[str, Any] = {}
            for arm_name in core_rot_arms:
                r_entries = rotations_by_mode[mode]
                rot_k_n = np.asarray([r["arms"][arm_name]["kl_per_seq"] for r in r_entries], dtype=np.float64)
                rot_k_n_no0 = np.asarray([r["arms"][arm_name]["kl_no_pos0_per_seq"] for r in r_entries], dtype=np.float64)
                v_flags_l: List[bool] = []
                inv_cells_l: List[Dict[str, Any]] = []
                for r in r_entries:
                    ok_r, reason_r = _cell_is_valid_match(r["arms"][arm_name])
                    v_flags_l.append(ok_r)
                    if not ok_r:
                        inv_cells_l.append({"layer": int(lyr), "rot_k": int(r["rot_k"]), "reason": reason_r})
                val_agg_l = _aggregate_validity(v_flags_l, inv_cells_l)
                arm_summaries[arm_name] = {
                    "rot_over_nat": _summarize_rot_scalars([r["arms"][arm_name]["rot_over_nat"] for r in r_entries]),
                    "rot_over_nat_no_pos0": _summarize_rot_scalars([r["arms"][arm_name]["rot_over_nat_no_pos0"] for r in r_entries]),
                    **val_agg_l,
                    "anova_1l": two_way_crossed_anova_ratio(rot_k_n, nat_kl_seq, eval_article_ids),
                    "anova_1l_no_pos0": two_way_crossed_anova_ratio(rot_k_n_no0, nat_kl_no0_seq, eval_article_ids),
                }
            modes_layer_out[mode] = {
                "native": nat_mode_data[mode],
                "rotations": rotations_by_mode[mode],
                "arm_summaries": arm_summaries,
            }

        dose_summary_layer: Optional[Dict[str, Any]] = None
        if run_final_extras:
            dose_summary_layer = {}
            dose_matching_mode = "pre_norm_write_energy_matched" if is_id_norm else "postnorm_write_energy_matched"

            def _summarize_dose_rot_list(ents_by_alpha: Dict[str, List[Dict[str, Any]]], is_matched: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                out_by_a: Dict[str, Any] = {}
                all_flags: List[bool] = []
                all_inv: List[Dict[str, Any]] = []
                for alpha_d in DOSE_ALPHAS:
                    a_key = f"{alpha_d:.2f}"
                    ents = ents_by_alpha[a_key]
                    v_f: List[bool] = []
                    v_inv: List[Dict[str, Any]] = []
                    if is_matched:
                        for e in ents:
                            ok_e, reason_e = _cell_is_valid_match(e)
                            v_f.append(ok_e)
                            all_flags.append(ok_e)
                            if not ok_e:
                                rec = {"layer": int(lyr), "alpha": a_key, "rot_k": int(e["rot_k"]), "reason": reason_e}
                                v_inv.append(rec)
                                all_inv.append(rec)
                    a_dict: Dict[str, Any] = {
                        "alpha": float(alpha_d),
                        "kl_mean": _summarize_rot_scalars([e["kl_mean"] for e in ents]),
                        "kl_no_pos0_mean": _summarize_rot_scalars([e["kl_no_pos0_mean"] for e in ents]),
                        "rot_over_nat": _summarize_rot_scalars([e["rot_over_nat"] for e in ents]),
                        "rot_over_nat_no_pos0": _summarize_rot_scalars([e["rot_over_nat_no_pos0"] for e in ents]),
                        "E_write": _summarize_rot_scalars([e["E_write"] for e in ents]),
                        "E_post": _summarize_rot_scalars([e["E_post"] for e in ents]),
                        "pre_norm_write_rms": _summarize_rot_scalars([e["pre_norm_write_rms"] for e in ents]),
                        "post_norm_write_rms": _summarize_rot_scalars([e["post_norm_write_rms"] for e in ents]),
                        "pos0_act_energy_share": _summarize_rot_scalars([e["pos0_act_energy_share"] for e in ents]),
                        "pos0_write_energy_share": _summarize_rot_scalars([e["pos0_write_energy_share"] for e in ents]),
                        "pos0_post_energy_share": _summarize_rot_scalars([e["pos0_post_energy_share"] for e in ents]),
                        "pos0_kl_share": _summarize_rot_scalars([e["pos0_kl_share"] for e in ents]),
                        "per_rotation": ents,
                    }
                    if is_matched:
                        a_dict["alpha_rot_match"] = _summarize_rot_scalars([e["alpha_rot_match"] for e in ents])
                        a_dict.update(_aggregate_validity(v_f, v_inv))
                    out_by_a[a_key] = a_dict
                return out_by_a, _aggregate_validity(all_flags, all_inv)

            for mode in ("zero", "cond_mean"):
                if mode not in dose_curves_native:
                    continue
                rot_matched_sum, rot_matched_val = _summarize_dose_rot_list(dose_curves_rot_matched[mode], is_matched=True)
                rot_raw_sum, _ = _summarize_dose_rot_list(dose_curves_rot_raw[mode], is_matched=False)
                dc_entry: Dict[str, Any] = {
                    "matching_mode": dose_matching_mode,
                    "primary_rotated_key": "rot_write_matched_dose",
                    **rot_matched_val,
                    "native": dose_curves_native[mode],
                    "rot_write_matched_dose": rot_matched_sum,
                    "rot_raw_alpha": rot_raw_sum,
                }
                if not is_id_norm:
                    rot_pw_sum, _ = _summarize_dose_rot_list(dose_curves_rot_pre_write[mode], is_matched=True)
                    dc_entry["rot_pre_write_matched_dose"] = rot_pw_sum
                dose_summary_layer[mode] = dc_entry

        per_layer_results[str(lyr)] = {
            "layer": int(lyr),
            "postnorm_is_identity": bool(is_id_norm),
            "suffix_parity": parity_by_layer[str(lyr)],
            "n_empty_nat_cal": int(n_empty_nat_cal),
            "cal_eval_drift_nat": cal_eval_drift_nat,
            "nat_dc_bias_3term_identity": nat_dc_identity,
            "nat_quintiles_Q1_Q5": nat_quintiles,
            "identity_controls": identity_controls,
            "modes": modes_layer_out,
            "dose_curves": dose_summary_layer,
            "sensitivity_contrasts": sensitivity_contrasts,
        }

        del a_cal_s, a_eval_s, y_base_s, mask_eval_nat, mu_cal_nat_cond, mu_cal_nat_uncond
        del nat_da_cache, nat_dy_cache, nat_kl_tok_cache, nat_stats_cache, dy_nat_dc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Optional explicit 191-vs-192 parity audit (before releasing ctx layer caches!)
    audit_191_vs_192: Optional[Dict[str, Any]] = None
    if run_191_vs_192_audit:
        audit_191_vs_192 = evaluate_dense_191_vs_192_audit(
            adapter=adapter,
            ctx=ctx,
            a_cal_by_layer=a_cal_by_layer,
            layers=layers_list,
            model_key=model_key,
            q=float(q),
            seed=int(seed),
            device=device,
            ref_191_by_layer=per_layer_results,
        )

    # Optional matched simultaneous 4L bridge (zero extra model load!)
    bridge_4l: Optional[Dict[str, Any]] = None
    if run_4l_bridge:
        bridge_4l = evaluate_dense_4l_simultaneous(
            adapter=adapter,
            ctx=ctx,
            a_cal_by_layer=a_cal_by_layer,
            eval_article_ids=eval_article_ids,
            layers=layers_list,
            modes=modes_list,
            model_key=model_key,
            q=float(q),
            k_rotations=int(k_rotations),
            n_boot=int(n_boot),
            seed=int(seed),
            device=device,
        )

    # Checkpoint-level MoL & RoM uncertainty decomposition (layer-aware ANOVA + pigeonhole + article-conditional)
    checkpoint_summary: Dict[str, Any] = {
        "val_loss": float(ctx.val_loss),
        "val_loss_no_pos0": float(ctx.val_loss_no_pos0),
        "baseline_nll_per_seq": [float(x) for x in ctx.baseline_nll_per_seq],
        "baseline_nll_no_pos0_per_seq": [float(x) for x in ctx.baseline_nll_no_pos0_per_seq],
        "n_layers": len(layers_list),
        "layers": layers_list,
        "k_rotations": int(k_rotations),
        "scored_len": int(ctx.scored_len),
        "seq_len": int(ctx.seq_len),
        "all_suffix_parity_passed": bool(all(r["passed"] for r in parity_by_layer.values())),
        "max_identity_kl": float(
            max(
                ic["kl_identity_control"]
                for lyr_d in per_layer_results.values()
                for ic in lyr_d["identity_controls"]
            )
        ),
        "modes": {},
    }

    for mode in modes_list:
        nat_l_n = np.asarray(
            [per_layer_results[str(l)]["modes"][mode]["native"]["kl_per_seq"] for l in layers_list],
            dtype=np.float64,
        )
        nat_l_n_no0 = np.asarray(
            [per_layer_results[str(l)]["modes"][mode]["native"]["kl_no_pos0_per_seq"] for l in layers_list],
            dtype=np.float64,
        )
        mode_arms_sum: Dict[str, Any] = {}
        for arm_name in core_rot_arms:
            rot_l_k_n = np.asarray(
                [
                    [r["arms"][arm_name]["kl_per_seq"] for r in per_layer_results[str(l)]["modes"][mode]["rotations"]]
                    for l in layers_list
                ],
                dtype=np.float64,
            )
            rot_l_k_n_no0 = np.asarray(
                [
                    [r["arms"][arm_name]["kl_no_pos0_per_seq"] for r in per_layer_results[str(l)]["modes"][mode]["rotations"]]
                    for l in layers_list
                ],
                dtype=np.float64,
            )
            val_flags_ck: List[bool] = []
            inv_cells_ck: List[Dict[str, Any]] = []
            for l in layers_list:
                for r in per_layer_results[str(l)]["modes"][mode]["rotations"]:
                    ok_r, reason_r = _cell_is_valid_match(r["arms"][arm_name])
                    val_flags_ck.append(ok_r)
                    if not ok_r:
                        inv_cells_ck.append({"layer": int(l), "rot_k": int(r["rot_k"]), "reason": reason_r})
            val_agg_ck = _aggregate_validity(val_flags_ck, inv_cells_ck)
            mode_arms_sum[arm_name] = {
                **val_agg_ck,
                "anova_layer_aware": two_way_crossed_anova_mol(rot_l_k_n, nat_l_n, eval_article_ids),
                "bootstrap_layer_aware": bootstrap_layer_aware_mol(
                    rot_l_k_n, nat_l_n, eval_article_ids, n_boot=int(n_boot), seed=int(seed)
                ),
                "anova_layer_aware_no_pos0": two_way_crossed_anova_mol(rot_l_k_n_no0, nat_l_n_no0, eval_article_ids),
                "bootstrap_layer_aware_no_pos0": bootstrap_layer_aware_mol(
                    rot_l_k_n_no0, nat_l_n_no0, eval_article_ids, n_boot=int(n_boot), seed=int(seed) + 17
                ),
            }
        checkpoint_summary["modes"][mode] = {
            "mean_kl_nat": float(np.mean(nat_l_n)),
            "mean_kl_nat_no_pos0": float(np.mean(nat_l_n_no0)),
            "arms": mode_arms_sum,
        }

    # Checkpoint-level matched dose-curve validity aggregation (when final extras enabled)
    if run_final_extras:
        dose_val_by_mode: Dict[str, Any] = {}
        all_dose_flags: List[bool] = []
        all_dose_inv: List[Dict[str, Any]] = []
        for mode in ("zero", "cond_mean"):
            if mode not in modes_list:
                continue
            m_flags: List[bool] = []
            m_inv: List[Dict[str, Any]] = []
            for l in layers_list:
                dc_l = per_layer_results[str(l)].get("dose_curves") or {}
                dc_m = dc_l.get(mode)
                if not dc_m:
                    continue
                for a_key, a_blk in dc_m.get("rot_write_matched_dose", {}).items():
                    for ent in a_blk.get("per_rotation", []):
                        ok_e, reason_e = _cell_is_valid_match(ent)
                        m_flags.append(ok_e)
                        all_dose_flags.append(ok_e)
                        if not ok_e:
                            rec = {"mode": mode, "layer": int(l), "alpha": a_key, "rot_k": int(ent["rot_k"]), "reason": reason_e}
                            m_inv.append(rec)
                            all_dose_inv.append(rec)
            dose_val_by_mode[mode] = _aggregate_validity(m_flags, m_inv)
        checkpoint_summary["dose_curves_validity"] = {
            **_aggregate_validity(all_dose_flags, all_dose_inv),
            "by_mode": dose_val_by_mode,
        }

    for lyr in layers_list:
        ctx.release_layer_cache(lyr)
    del a_cal_by_layer, ctx
    _clear_torch_memory()

    return {
        "schema_version": SCHEMA_VERSION,
        "precision_backend": enforce_pure_fp32_env_res,
        "loaded_param_dtypes": loaded_param_dtypes,
        "model_key": model_key,
        "arch": str(adapter.arch),
        "d_model": d_model,
        "d_mlp": d_mlp,
        "q": float(q),
        "k_rotations": int(k_rotations),
        "n_cal": int(cal_t.shape[0]),
        "n_eval": int(eval_t.shape[0]),
        "seq_len": int(eval_t.shape[1]),
        "scored_len": int(eval_t.shape[1] - 1),
        "eval_article_ids": [int(x) for x in eval_article_ids],
        "layers": per_layer_results,
        "checkpoint_summary": checkpoint_summary,
        "audit_191_vs_192": audit_191_vs_192,
        "bridge_4l": bridge_4l,
    }


# ---------------------------------------------------------------------------
# 7. OLMoE-1B-7B-0924 Bridge B1 (`IE_haar`, `IE_fwht`, `LW_fwht` × `1L` & `4L`)
# ---------------------------------------------------------------------------

def _capture_cal_h_in_moe(
    adapter: OlmoeAdapter,
    cal_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Capture unablated fp32 post-attention-LN MLP inputs `h_in` on `cal_ids`."""
    _fwd_params = inspect.signature(adapter.model.forward).parameters
    fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in _fwd_params else {}
    n_cal = int(cal_ids.shape[0])
    chunks: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    with torch.inference_mode():
        for start in range(0, n_cal, batch_size):
            b_ids = cal_ids[start : start + batch_size].to(device)
            cap: Dict[int, torch.Tensor] = {}
            handles = []
            for lyr in layers:
                def _mk(lk: int):
                    def _h(_m, inp, _out):
                        cap[lk] = inp[0].detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(adapter.layers[int(lyr)].mlp.register_forward_hook(_mk(int(lyr))))
            try:
                adapter.model(input_ids=b_ids, **fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()
            for lyr in layers:
                chunks[int(lyr)].append(cap[int(lyr)])
            del cap
    return {int(l): torch.cat(chunks[int(l)], dim=0).contiguous() for l in layers}


def _compute_moe_ie_active_activations(
    adapter: OlmoeAdapter,
    layer: int,
    h_scored: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute active routed expert activations `a_active [N_tok, top_k, d_exp]` and routing `(tk_w, tk_idx)`."""
    N, S, D = h_scored.shape
    n_tok = N * S
    h_flat = h_scored.reshape(n_tok, D).to(torch.float32)
    tk_w, tk_idx = adapter.route_fp32(layer, h_flat)  # [n_tok, top_k]
    a_active = torch.zeros((n_tok, adapter.top_k, adapter.d_exp), dtype=torch.float32, device=h_flat.device)
    for e in range(adapter.num_experts):
        hm = (tk_idx == e)
        if not bool(hm.any().item()):
            continue
        t_idx, k_pos = torch.where(hm)
        he = h_flat[t_idx]
        we = w_cache[e]
        u_e = F.silu(F.linear(he, we["W_g"])) * F.linear(he, we["W_u"])
        a_active[t_idx, k_pos, :] = u_e * tk_w[t_idx, k_pos].unsqueeze(-1)
    return a_active, tk_w, tk_idx


def _compute_moe_lw_full_activations(
    adapter: OlmoeAdapter,
    layer: int,
    h_scored: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full layer-wide routed activations `a_full [N_tok, E * d_exp]` including 87.5% router zeros."""
    N, S, D = h_scored.shape
    n_tok = N * S
    h_flat = h_scored.reshape(n_tok, D).to(torch.float32)
    tk_w, tk_idx = adapter.route_fp32(layer, h_flat)
    a_full = torch.zeros((n_tok, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device=h_flat.device)
    for e in range(adapter.num_experts):
        hm = (tk_idx == e)
        if not bool(hm.any().item()):
            continue
        t_idx, k_pos = torch.where(hm)
        he = h_flat[t_idx]
        we = w_cache[e]
        u_e = F.silu(F.linear(he, we["W_g"])) * F.linear(he, we["W_u"])
        a_full[t_idx, e, :] = u_e * tk_w[t_idx, k_pos].unsqueeze(-1)
    return a_full.reshape(n_tok, adapter.d_total), tk_w, tk_idx


def _moe_summed_write_from_ie_delta(
    adapter: OlmoeAdapter,
    da_active: torch.Tensor,  # [n_tok, top_k, d_exp]
    tk_idx: torch.Tensor,     # [n_tok, top_k]
    w_cache: List[Dict[str, torch.Tensor]],
    n_eval: int,
    scored_len: int,
) -> Dict[str, Any]:
    """Compute exact summed routed expert write `dy_t = sum_{e in TopK(t)} W_{down,e} da_{t,e}`
    AND separate-expert energy sum `S_write_expert_sep = sum_{t,e} ||W_{down,e} da_{t,e}||^2` in fp64!
    """
    n_tok = n_eval * scored_len
    device = da_active.device
    dy_flat = torch.zeros((n_tok, adapter.d_model), dtype=torch.float32, device=device)
    s_write_expert_sep = 0.0
    e_act_tok = torch.sum(da_active.to(torch.float64) ** 2, dim=(1, 2)).reshape(n_eval, scored_len).cpu().numpy()

    for e in range(adapter.num_experts):
        hm = (tk_idx == e)
        if not bool(hm.any().item()):
            continue
        t_idx, k_pos = torch.where(hm)
        da_e = da_active[t_idx, k_pos, :]
        dy_e = F.linear(da_e, w_cache[e]["W_down"])
        s_write_expert_sep += float(torch.sum(dy_e.to(torch.float64) ** 2).item())
        dy_flat.index_add_(0, t_idx, dy_e)

    dy_3d = dy_flat.reshape(n_eval, scored_len, adapter.d_model)
    e_write_tok = torch.sum(dy_3d.to(torch.float64) ** 2, dim=-1).cpu().numpy()
    e_act = float(np.sum(e_act_tok))
    e_write = float(np.sum(e_write_tok))
    e_act_pos0 = float(np.sum(e_act_tok[:, 0])) if scored_len > 0 else 0.0
    e_write_pos0 = float(np.sum(e_write_tok[:, 0])) if scored_len > 0 else 0.0
    chi_cross_expert = float(e_write / max(s_write_expert_sep, 1e-30)) if s_write_expert_sep > 0.0 else 0.0

    return {
        "dy": dy_3d,
        "E_act": e_act,
        "E_write": e_write,
        "S_write_expert_sep": float(s_write_expert_sep),
        "chi_cross_expert": chi_cross_expert,
        "pre_norm_write_rms": float(math.sqrt(e_write / max(n_tok, 1))),
        "pos0_act_energy_share": float(e_act_pos0 / max(e_act, 1e-30)) if e_act > 0.0 else 0.0,
        "pos0_write_energy_share": float(e_write_pos0 / max(e_write, 1e-30)) if e_write > 0.0 else 0.0,
    }


def _moe_summed_write_from_lw_delta(
    adapter: OlmoeAdapter,
    da_full: torch.Tensor,  # [n_tok, E * d_exp]
    w_cache: List[Dict[str, torch.Tensor]],
    n_eval: int,
    scored_len: int,
    tok_chunk: int = 512,
) -> Dict[str, Any]:
    """Compute exact summed residual write `dy_t = sum_{e=0}^{E-1} W_{down,e} da_{t,e}` across all experts."""
    n_tok = n_eval * scored_len
    device = da_full.device
    dy_flat = torch.zeros((n_tok, adapter.d_model), dtype=torch.float32, device=device)
    s_write_expert_sep = 0.0
    e_act_tok = np.zeros(n_tok, dtype=np.float64)

    for c0 in range(0, n_tok, tok_chunk):
        c1 = min(c0 + tok_chunk, n_tok)
        da_c = da_full[c0:c1].reshape(c1 - c0, adapter.num_experts, adapter.d_exp)
        e_act_tok[c0:c1] = torch.sum(da_c.to(torch.float64) ** 2, dim=(1, 2)).cpu().numpy()
        y_c = torch.zeros((c1 - c0, adapter.d_model), dtype=torch.float32, device=device)
        for e in range(adapter.num_experts):
            da_e = da_c[:, e, :]
            if not bool((da_e != 0).any().item()):
                continue
            dy_e = F.linear(da_e, w_cache[e]["W_down"])
            s_write_expert_sep += float(torch.sum(dy_e.to(torch.float64) ** 2).item())
            y_c += dy_e
        dy_flat[c0:c1] = y_c

    dy_3d = dy_flat.reshape(n_eval, scored_len, adapter.d_model)
    e_act_2d = e_act_tok.reshape(n_eval, scored_len)
    e_write_tok = torch.sum(dy_3d.to(torch.float64) ** 2, dim=-1).cpu().numpy()
    e_act = float(np.sum(e_act_2d))
    e_write = float(np.sum(e_write_tok))
    e_act_pos0 = float(np.sum(e_act_2d[:, 0])) if scored_len > 0 else 0.0
    e_write_pos0 = float(np.sum(e_write_tok[:, 0])) if scored_len > 0 else 0.0
    chi_cross_expert = float(e_write / max(s_write_expert_sep, 1e-30)) if s_write_expert_sep > 0.0 else 0.0

    return {
        "dy": dy_3d,
        "E_act": e_act,
        "E_write": e_write,
        "S_write_expert_sep": float(s_write_expert_sep),
        "chi_cross_expert": chi_cross_expert,
        "pre_norm_write_rms": float(math.sqrt(e_write / max(n_tok, 1))),
        "pos0_act_energy_share": float(e_act_pos0 / max(e_act, 1e-30)) if e_act > 0.0 else 0.0,
        "pos0_write_energy_share": float(e_write_pos0 / max(e_write, 1e-30)) if e_write > 0.0 else 0.0,
    }


def _compute_ie_per_expert_cond_means(
    a_active: torch.Tensor,  # [n_tok, top_k, d_exp]
    mask_active: torch.Tensor,  # [n_tok, top_k, d_exp] bool
    tk_idx: torch.Tensor,  # [n_tok, top_k]
    num_experts: int,
) -> Tuple[torch.Tensor, int]:
    """Compute per-expert conditional bulk means `[E, d_exp]` in fp64 -> fp32 (empty fallback 0.0)."""
    d_exp = int(a_active.shape[-1])
    device = a_active.device
    mus = torch.zeros((num_experts, d_exp), dtype=torch.float32, device=device)
    n_empty_experts = 0
    for e in range(num_experts):
        hm = (tk_idx == e)
        if not bool(hm.any().item()):
            n_empty_experts += 1
            continue
        t_idx, k_pos = torch.where(hm)
        ae = a_active[t_idx, k_pos, :]
        me = mask_active[t_idx, k_pos, :]
        mu_e, _ = compute_cond_bulk_mean_fp32(ae.unsqueeze(0), me.unsqueeze(0))
        mus[e] = mu_e
    return mus, n_empty_experts


def _apply_ie_mode_delta(
    coord_active: torch.Tensor,  # [n_tok, top_k, d_exp]
    mask_active: torch.Tensor,
    tk_idx: torch.Tensor,
    mode: str,
    mu_by_exp: Optional[torch.Tensor],  # [E, d_exp]
) -> torch.Tensor:
    if mode == "zero":
        return torch.where(mask_active, -coord_active, torch.zeros_like(coord_active))
    assert mu_by_exp is not None
    mu_gathered = mu_by_exp[tk_idx]  # [n_tok, top_k, d_exp]
    return torch.where(mask_active, mu_gathered - coord_active, torch.zeros_like(coord_active))


def _build_moe_ie_transforms(
    scope: Literal["IE_haar", "IE_fwht"],
    num_experts: int,
    d_exp: int,
    model_key: str,
    layer: int,
    rot_k: int,
    seed: int,
    device: torch.device,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build per-expert orthogonal transforms for `IE_haar` or `IE_fwht`."""
    if scope == "IE_haar":
        mats: List[torch.Tensor] = []
        max_err64 = 0.0
        max_err32 = 0.0
        for e in range(num_experts):
            es = derive_seed("v6_moe_ie_haar", model_key, layer, rot_k, e, seed)
            Q, od = generate_haar_orthogonal_fp64_to_fp32(d_exp, seed=es, device=device)
            mats.append(Q)
            max_err64 = max(max_err64, od["ortho_err_fp64"])
            max_err32 = max(max_err32, od["ortho_err_fp32"])
        return mats, {
            "transform_ensemble": "exact_dense_haar_fp64_qr",
            "max_ortho_err_fp64": float(max_err64),
            "max_ortho_err_fp32": float(max_err32),
        }
    fws: List[RandomizedFWHT3Stage] = []
    max_err = 0.0
    for e in range(num_experts):
        es = derive_seed("v6_moe_ie_fwht", model_key, layer, rot_k, e, seed)
        fw = RandomizedFWHT3Stage(d_exp, seed=es, device=device)
        max_err = max(max_err, fw.check_roundtrip_ortho(n_probes=4))
        fws.append(fw)
    return fws, {
        "transform_ensemble": RandomizedFWHT3Stage.ensemble_name,
        "max_roundtrip_ortho_err": float(max_err),
    }


def _apply_ie_transform(
    a_active: torch.Tensor,
    tk_idx: torch.Tensor,
    transforms: List[Any],
    scope: Literal["IE_haar", "IE_fwht"],
    inverse: bool = False,
) -> torch.Tensor:
    out = torch.zeros_like(a_active)
    for e, tr in enumerate(transforms):
        hm = (tk_idx == e)
        if not bool(hm.any().item()):
            continue
        t_idx, k_pos = torch.where(hm)
        ae = a_active[t_idx, k_pos, :]
        if scope == "IE_haar":
            out[t_idx, k_pos, :] = torch.matmul(ae, tr) if inverse else torch.matmul(ae, tr.t())
        else:
            out[t_idx, k_pos, :] = tr.inverse(ae) if inverse else tr.forward(ae)
    return out


def _apply_lw_fwht_chunked(
    x_2d: torch.Tensor,
    fw: RandomizedFWHT3Stage,
    inverse: bool = False,
    tok_chunk: int = 512,
) -> torch.Tensor:
    n_tok = int(x_2d.shape[0])
    out = torch.empty_like(x_2d)
    for c0 in range(0, n_tok, tok_chunk):
        c1 = min(c0 + tok_chunk, n_tok)
        out[c0:c1] = fw.inverse(x_2d[c0:c1]) if inverse else fw.forward(x_2d[c0:c1])
    return out


@torch.inference_mode()
def evaluate_olmoe_bridge_v6_exp4(
    adapter: OlmoeAdapter,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    eval_article_ids: Sequence[int],
    layers: Sequence[int],
    model_key: str = "olmoe-1b-7b",
    modes: Sequence[str] = ("zero", "cond_mean"),
    q: float = DEFAULT_Q,
    k_haar: int = DEFAULT_K_ROTATIONS,
    k_fwht: int = DEFAULT_K_FWHT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    device: Optional[torch.device] = None,
    moe_parity_tol: float = MOE_PARITY_TOL,
    force_full_pass: bool = False,
) -> Dict[str, Any]:
    """Run V6-Exp4 Bridge B1 on `OLMoE-1B-7B-0924` (pure-FP32, `1L` & `4L`, 3 scopes).

    Scopes:
      1. `IE_haar`: intra-expert exact dense Haar `O(d_exp)` per expert (`K = k_haar`).
      2. `IE_fwht`: intra-expert 3-stage randomized FWHT `O(d_exp)` (`K = k_fwht`, same-ensemble control vs `LW_fwht`!).
      3. `LW_fwht`: layer-wide 3-stage randomized FWHT `O(E * d_exp)` over all experts including
         `87.5%` router-zeros with deterministic tie-breaking (`K = k_fwht`, never called Haar!).

    For all 3 scopes, evaluates `native`, `rot_raw`, `rot_FS_ActEM`, `rot_FS_WriteEM` matching
    the exact **summed routed expert write** `||sum_e W_{down,e} da_{t,e}||_F` (including
    cross-expert interference terms) across `zero` & `cond_mean`, on BOTH `1L` and simultaneous `4L`!
    """
    precision_backend = enforce_pure_fp32_no_tf32()
    if device is None:
        device = next(adapter.model.parameters()).device

    loaded_param_dtypes = sorted({str(p.dtype) for p in adapter.model.parameters() if p.is_floating_point()})
    assert loaded_param_dtypes == ["torch.float32"], (
        f"Pure FP32 gate FAILED for OLMoE: found param dtypes {loaded_param_dtypes}"
    )

    cal_t = torch.as_tensor(cal_ids, dtype=torch.long)
    eval_t = torch.as_tensor(eval_ids, dtype=torch.long)
    layers_list = sorted(int(l) for l in layers)
    modes_list = list(modes)
    n_eval = int(eval_t.shape[0])
    scored_len = int(eval_t.shape[1] - 1)

    # Gate-0 MoE parity check (< 1e-4!)
    gate0_n = min(4, n_eval)
    gate0_report = adapter.gate0_parity_check(eval_t[:gate0_n].to(device), layers=layers_list, tol=float(moe_parity_tol))

    # Capture cal h_in and build exact suffix context on eval_ids
    h_cal_by_layer = _capture_cal_h_in_moe(adapter, cal_t, layers_list, int(batch_size), device)
    ctx = SuffixExecutionContext(
        model=adapter.model,
        layers_all=adapter.layers,
        target_layers=layers_list,
        eval_ids=eval_t,
        batch_size=int(batch_size),
        device=device,
        capture_down_pre_fn=None,
        post_norm_fn=None,
        force_full_pass=force_full_pass,
    )

    scope_specs: List[Tuple[str, int, str]] = [
        ("IE_haar", int(k_haar), "exact_dense_haar_fp64_qr"),
        ("IE_fwht", int(k_fwht), RandomizedFWHT3Stage.ensemble_name),
        ("LW_fwht", int(k_fwht), RandomizedFWHT3Stage.ensemble_name),
    ]
    rot_arm_names = ["rot_raw", "rot_FS_ActEM", "rot_FS_WriteEM"]

    # Pre-cache expert weights per layer (lightweight references in fp32)
    def _get_w_cache(lyr: int) -> List[Dict[str, torch.Tensor]]:
        return [adapter.get_expert_weights_fp32(lyr, e, fold_pre_ln=False) for e in range(adapter.num_experts)]

    # Helper to capture live h_in at target_lyr given upstream 4L deltas
    def _capture_live_h_in_moe(target_lyr: int, prev_dy: Dict[int, torch.Tensor]) -> torch.Tensor:
        if not prev_dy:
            return ctx.h_in_mlp_cpu[target_lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        chunks: List[torch.Tensor] = []
        for start in range(0, n_eval, int(batch_size)):
            end = min(start + int(batch_size), n_eval)
            b_ids = eval_t[start:end].to(device)
            cap: Dict[str, torch.Tensor] = {}
            handles = []
            for pl, pdy in prev_dy.items():
                pdy_b = pdy[start:end].to(device=device, dtype=torch.float32)

                def _mk_prev(dy_loc: torch.Tensor):
                    def _h(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        y = out[0] if is_t else out
                        ym = y.clone()
                        ym[:, :-1, :] = y[:, :-1, :].to(torch.float32) + dy_loc
                        ym = ym.to(dtype=y.dtype)
                        return (ym,) + out[1:] if is_t else ym
                    return _h

                handles.append(adapter.layers[pl].mlp.register_forward_hook(_mk_prev(pdy_b)))

            def _cap_h(_m, inp, _out):
                cap["h"] = inp[0][:, :-1, :].detach().to(dtype=torch.float32, device="cpu")

            handles.append(adapter.layers[target_lyr].mlp.register_forward_hook(_cap_h))
            try:
                adapter.model(input_ids=b_ids, **ctx.fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()
            chunks.append(cap["h"])
        return torch.cat(chunks, dim=0).to(device=device, dtype=torch.float32)

    # Helper to compute native OR rotated delta bundle for a single (layer, scope, mode) on live h_scored
    def _compute_moe_delta_bundle(
        *,
        lyr: int,
        scope: str,
        mode: str,
        h_eval_s: torch.Tensor,
        h_cal_s: torch.Tensor,
        w_cache: List[Dict[str, torch.Tensor]],
        basis: Literal["native", "rotated"],
        rot_k: int,
        tie_tag: str,
    ) -> Dict[str, Any]:
        is_ie = scope in ("IE_haar", "IE_fwht")
        if is_ie:
            a_eval, _, tk_idx_eval = _compute_moe_ie_active_activations(adapter, lyr, h_eval_s, w_cache)
            if basis == "native":
                mu_exp: Optional[torch.Tensor] = None
                n_emp = 0
                if mode == "cond_mean":
                    a_cal, _, tk_idx_cal = _compute_moe_ie_active_activations(adapter, lyr, h_cal_s, w_cache)
                    mc, _, _, _ = build_exact_rank_mask(
                        a_cal.abs(), q=float(q), tie_seed=derive_seed("v6_moe_cal", tie_tag, scope, lyr, -1, seed)
                    )
                    mu_exp, n_emp = _compute_ie_per_expert_cond_means(a_cal, mc, tk_idx_cal, adapter.num_experts)
                    del a_cal, mc, tk_idx_cal
                m_eval, _, frac_eval, _ = build_exact_rank_mask(
                    a_eval.abs(), q=float(q), tie_seed=derive_seed("v6_moe_eval", tie_tag, scope, lyr, -1, seed)
                )
                da_active = _apply_ie_mode_delta(a_eval, m_eval, tk_idx_eval, mode, mu_exp)
                wr = _moe_summed_write_from_ie_delta(adapter, da_active, tk_idx_eval, w_cache, n_eval, scored_len)
                del a_eval, m_eval, da_active, mu_exp
                return {**wr, "actual_frac": float(frac_eval), "n_empty_experts_cal": int(n_emp)}

            # Rotated IE (IE_haar or IE_fwht)
            transforms, ortho_meta = _build_moe_ie_transforms(
                scope,  # type: ignore[arg-type]
                adapter.num_experts,
                adapter.d_exp,
                model_key,
                lyr,
                rot_k,
                seed,
                device,
            )
            # Identity roundtrip delta (for identity control)
            z_eval = _apply_ie_transform(a_eval, tk_idx_eval, transforms, scope, inverse=False)  # type: ignore[arg-type]
            a_rt = _apply_ie_transform(z_eval, tk_idx_eval, transforms, scope, inverse=True)  # type: ignore[arg-type]
            id_wr = _moe_summed_write_from_ie_delta(adapter, a_rt - a_eval, tk_idx_eval, w_cache, n_eval, scored_len)
            del a_rt

            mu_exp_r: Optional[torch.Tensor] = None
            n_emp_r = 0
            if mode == "cond_mean":
                a_cal, _, tk_idx_cal = _compute_moe_ie_active_activations(adapter, lyr, h_cal_s, w_cache)
                z_cal = _apply_ie_transform(a_cal, tk_idx_cal, transforms, scope, inverse=False)  # type: ignore[arg-type]
                del a_cal
                mc_r, _, _, _ = build_exact_rank_mask(
                    z_cal.abs(), q=float(q), tie_seed=derive_seed("v6_moe_cal", tie_tag, scope, lyr, rot_k, seed)
                )
                mu_exp_r, n_emp_r = _compute_ie_per_expert_cond_means(z_cal, mc_r, tk_idx_cal, adapter.num_experts)
                del z_cal, mc_r, tk_idx_cal

            m_eval_r, _, frac_eval_r, _ = build_exact_rank_mask(
                z_eval.abs(), q=float(q), tie_seed=derive_seed("v6_moe_eval", tie_tag, scope, lyr, rot_k, seed)
            )
            dz_active = _apply_ie_mode_delta(z_eval, m_eval_r, tk_idx_eval, mode, mu_exp_r)
            da_active = _apply_ie_transform(dz_active, tk_idx_eval, transforms, scope, inverse=True)  # type: ignore[arg-type]
            wr = _moe_summed_write_from_ie_delta(adapter, da_active, tk_idx_eval, w_cache, n_eval, scored_len)
            del a_eval, z_eval, m_eval_r, dz_active, da_active, mu_exp_r, transforms
            return {
                **wr,
                "actual_frac": float(frac_eval_r),
                "n_empty_experts_cal": int(n_emp_r),
                "ortho_meta": ortho_meta,
                "id_dy": id_wr["dy"],
            }

        # scope == "LW_fwht"
        a_eval_full, _, _ = _compute_moe_lw_full_activations(adapter, lyr, h_eval_s, w_cache)
        if basis == "native":
            mu_lw: Optional[torch.Tensor] = None
            if mode == "cond_mean":
                a_cal_full, _, _ = _compute_moe_lw_full_activations(adapter, lyr, h_cal_s, w_cache)
                mc_lw, _, _, _ = build_exact_rank_mask(
                    a_cal_full.abs(), q=float(q), tie_seed=derive_seed("v6_moe_cal", tie_tag, scope, lyr, -1, seed)
                )
                mu_lw, _ = compute_cond_bulk_mean_fp32(a_cal_full.unsqueeze(0), mc_lw.unsqueeze(0))
                del a_cal_full, mc_lw
            m_eval_lw, _, frac_eval_lw, ties_lw = build_exact_rank_mask(
                a_eval_full.abs(), q=float(q), tie_seed=derive_seed("v6_moe_eval", tie_tag, scope, lyr, -1, seed)
            )
            if mode == "zero":
                da_lw = torch.where(m_eval_lw, -a_eval_full, torch.zeros_like(a_eval_full))
            else:
                assert mu_lw is not None
                da_lw = torch.where(m_eval_lw, mu_lw.unsqueeze(0) - a_eval_full, torch.zeros_like(a_eval_full))
            del a_eval_full, m_eval_lw, mu_lw
            wr = _moe_summed_write_from_lw_delta(adapter, da_lw, w_cache, n_eval, scored_len)
            del da_lw
            return {
                **wr,
                "actual_frac": float(frac_eval_lw),
                "n_boundary_ties": int(ties_lw),
                "routed_zero_frac": float(1.0 - float(adapter.top_k) / float(adapter.num_experts)),
            }

        # Rotated LW_fwht (compute cal mean BEFORE z_eval_full and chunk roundtrip to keep VRAM <= 40 GB!)
        fw_seed = derive_seed("v6_moe_lw_fwht", model_key, lyr, rot_k, seed)
        fw = RandomizedFWHT3Stage(adapter.d_total, seed=fw_seed, device=device)
        ortho_err = fw.check_roundtrip_ortho(n_probes=4)
        ortho_meta = {
            "transform_ensemble": RandomizedFWHT3Stage.ensemble_name,
            "roundtrip_ortho_err": float(ortho_err),
            "fw_seed": int(fw_seed),
        }

        mu_lw_r: Optional[torch.Tensor] = None
        if mode == "cond_mean":
            a_cal_full, _, _ = _compute_moe_lw_full_activations(adapter, lyr, h_cal_s, w_cache)
            z_cal_full = _apply_lw_fwht_chunked(a_cal_full, fw, inverse=False)
            del a_cal_full
            mc_lw_r, _, _, _ = build_exact_rank_mask(
                z_cal_full.abs(), q=float(q), tie_seed=derive_seed("v6_moe_cal", tie_tag, scope, lyr, rot_k, seed)
            )
            mu_lw_r, _ = compute_cond_bulk_mean_fp32(z_cal_full.unsqueeze(0), mc_lw_r.unsqueeze(0))
            del z_cal_full, mc_lw_r

        # Chunked forward + identity round-trip delta (avoids duplicating 3.2 GB tensor!)
        n_tok_lw = int(a_eval_full.shape[0])
        z_eval_full = torch.empty_like(a_eval_full)
        id_dy_flat = torch.zeros((n_tok_lw, adapter.d_model), dtype=torch.float32, device=device)
        for c0 in range(0, n_tok_lw, 512):
            c1 = min(c0 + 512, n_tok_lw)
            ac = a_eval_full[c0:c1]
            zc = fw.forward(ac)
            z_eval_full[c0:c1] = zc
            diff_c = (fw.inverse(zc) - ac).reshape(c1 - c0, adapter.num_experts, adapter.d_exp)
            yc = torch.zeros((c1 - c0, adapter.d_model), dtype=torch.float32, device=device)
            for e in range(adapter.num_experts):
                yc += F.linear(diff_c[:, e, :], w_cache[e]["W_down"])
            id_dy_flat[c0:c1] = yc
            del ac, zc, diff_c, yc
        id_dy_3d = id_dy_flat.reshape(n_eval, scored_len, adapter.d_model)
        del a_eval_full, id_dy_flat

        m_eval_lw_r, _, frac_eval_lw_r, ties_lw_r = build_exact_rank_mask(
            z_eval_full.abs(), q=float(q), tie_seed=derive_seed("v6_moe_eval", tie_tag, scope, lyr, rot_k, seed)
        )
        if mode == "zero":
            dz_lw = torch.where(m_eval_lw_r, -z_eval_full, torch.zeros_like(z_eval_full))
        else:
            assert mu_lw_r is not None
            dz_lw = torch.where(m_eval_lw_r, mu_lw_r.unsqueeze(0) - z_eval_full, torch.zeros_like(z_eval_full))
        del z_eval_full, m_eval_lw_r, mu_lw_r
        da_lw_r = _apply_lw_fwht_chunked(dz_lw, fw, inverse=True)
        del dz_lw, fw
        wr = _moe_summed_write_from_lw_delta(adapter, da_lw_r, w_cache, n_eval, scored_len)
        del da_lw_r
        return {
            **wr,
            "actual_frac": float(frac_eval_lw_r),
            "n_boundary_ties": int(ties_lw_r),
            "ortho_meta": ortho_meta,
            "id_dy": id_dy_3d,
        }

    # --- 1L Evaluation across all 3 scopes ---
    scopes_1l_out: Dict[str, Any] = {}
    parity_verified_layers: Dict[int, Dict[str, Any]] = {}

    def _reset_cuda_peak_mem() -> None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

    def _read_cuda_peak_mem() -> Dict[str, Any]:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_alloc = int(torch.cuda.max_memory_allocated(device))
            peak_res = int(torch.cuda.max_memory_reserved(device))
            return {
                "device": str(device),
                "peak_memory_allocated_bytes": peak_alloc,
                "peak_memory_allocated_gb": float(peak_alloc / (1024.0 ** 3)),
                "peak_memory_reserved_bytes": peak_res,
                "peak_memory_reserved_gb": float(peak_res / (1024.0 ** 3)),
            }
        return {
            "device": str(device),
            "peak_memory_allocated_bytes": 0,
            "peak_memory_allocated_gb": 0.0,
            "peak_memory_reserved_bytes": 0,
            "peak_memory_reserved_gb": 0.0,
        }

    lw_fwht_vram_1l_by_layer: Dict[str, Dict[str, Any]] = {}
    lw_fwht_vram_1l_max_bytes = 0
    lw_fwht_vram_1l_max_res_bytes = 0

    for scope, k_sc, ensemble_label in scope_specs:
        per_layer_sc: Dict[str, Any] = {}
        for lyr in layers_list:
            if scope == "LW_fwht":
                _reset_cuda_peak_mem()
            w_cache = _get_w_cache(lyr)
            h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
            h_eval_s = ctx.h_in_mlp_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)

            modes_sc_lyr: Dict[str, Any] = {}
            id_controls_lyr: List[Dict[str, Any]] = []
            for mode in modes_list:
                nat_b = _compute_moe_delta_bundle(
                    lyr=lyr, scope=scope, mode=mode, h_eval_s=h_eval_s, h_cal_s=h_cal_s,
                    w_cache=w_cache, basis="native", rot_k=-1, tie_tag="1L"
                )
                if lyr not in parity_verified_layers:
                    parity_verified_layers[lyr] = ctx.verify_suffix_parity(
                        layer=lyr, delta_y_full_tensor=nat_b["dy"], delta_a_full_tensor=None, scored_only=True
                    )
                nat_ev = ctx.eval_delta_y(lyr, nat_b["dy"], scored_only=True)
                nat_info = {
                    **nat_ev,
                    **{k: v for k, v in nat_b.items() if k != "dy"},
                }
                del nat_b["dy"]

                rot_entries: List[Dict[str, Any]] = []
                for rot_k in range(k_sc):
                    rot_b = _compute_moe_delta_bundle(
                        lyr=lyr, scope=scope, mode=mode, h_eval_s=h_eval_s, h_cal_s=h_cal_s,
                        w_cache=w_cache, basis="rotated", rot_k=rot_k, tie_tag="1L"
                    )
                    assert abs(rot_b["actual_frac"] - nat_info["actual_frac"]) == 0.0, (
                        f"MoE exact count match FAILED ({scope} L={lyr} k={rot_k}): "
                        f"nat={nat_info['actual_frac']} vs rot={rot_b['actual_frac']}"
                    )

                    # Identity control once per (scope, lyr, rot_k) on first mode
                    if mode == modes_list[0]:
                        id_ev = ctx.eval_delta_y(lyr, rot_b["id_dy"], scored_only=True)
                        assert id_ev["kl_mean"] < MOE_IDENTITY_KL_GATE, (
                            f"MoE identity control FAILED ({scope} L={lyr} k={rot_k}): kl={id_ev['kl_mean']:.3e}"
                        )
                        id_controls_lyr.append({
                            "rot_k": int(rot_k),
                            "kl_identity_control": float(id_ev["kl_mean"]),
                            "kl_identity_control_max_tok": float(id_ev["kl_max_tok"]),
                            "gate_tol": float(MOE_IDENTITY_KL_GATE),
                            "gate_pass": bool(id_ev["kl_mean"] < MOE_IDENTITY_KL_GATE),
                            **rot_b["ortho_meta"],
                        })
                    del rot_b["id_dy"]

                    dy_r = rot_b.pop("dy")
                    alpha_act = math.sqrt(nat_info["E_act"] / max(rot_b["E_act"], 1e-30)) if rot_b["E_act"] > 0.0 else 0.0
                    alpha_wr = math.sqrt(nat_info["E_write"] / max(rot_b["E_write"], 1e-30)) if rot_b["E_write"] > 0.0 else 0.0

                    ev_raw = ctx.eval_delta_y(lyr, dy_r, scored_only=True)
                    ev_act = ctx.eval_delta_y(lyr, dy_r * float(alpha_act), scored_only=True)
                    ev_wr = ctx.eval_delta_y(lyr, dy_r * float(alpha_wr), scored_only=True)
                    del dy_r

                    e_act_scaled = float((alpha_act ** 2) * rot_b["E_act"])
                    e_wr_from_act = float((alpha_act ** 2) * rot_b["E_write"])
                    e_act_rel_err = float(abs(e_act_scaled - nat_info["E_act"]) / max(nat_info["E_act"], 1e-30))
                    act_valid_m = bool((nat_info["E_act"] == 0.0) or (rot_b["E_act"] > 0.0 and e_act_rel_err <= 1e-6))

                    e_act_from_wr = float((alpha_wr ** 2) * rot_b["E_act"])
                    e_wr_scaled = float((alpha_wr ** 2) * rot_b["E_write"])
                    e_wr_rel_err = float(abs(e_wr_scaled - nat_info["E_write"]) / max(nat_info["E_write"], 1e-30))
                    wr_valid_m = bool((nat_info["E_write"] == 0.0) or (rot_b["E_write"] > 0.0 and e_wr_rel_err <= 1e-6))
                    n_tok_moe = max(n_eval * scored_len, 1)

                    rot_entries.append({
                        "rot_k": int(rot_k),
                        "actual_frac": float(rot_b["actual_frac"]),
                        "chi_cross_expert": float(rot_b["chi_cross_expert"]),
                        "S_write_expert_sep_raw": float(rot_b["S_write_expert_sep"]),
                        "arms": {
                            "rot_raw": {
                                **ev_raw,
                                **_ratio_dict(ev_raw, nat_info),
                                "scale": 1.0,
                                "E_act": float(rot_b["E_act"]),
                                "E_write": float(rot_b["E_write"]),
                                "pre_norm_write_rms": float(rot_b["pre_norm_write_rms"]),
                                "S_write_expert_sep": float(rot_b["S_write_expert_sep"]),
                                "chi_cross_expert": float(rot_b["chi_cross_expert"]),
                                "pos0_act_energy_share": float(rot_b["pos0_act_energy_share"]),
                                "pos0_write_energy_share": float(rot_b["pos0_write_energy_share"]),
                                "valid_match": True,
                                "validity_status": "valid",
                            },
                            "rot_FS_ActEM": {
                                **ev_act,
                                **_ratio_dict(ev_act, nat_info),
                                "alpha_act": float(alpha_act),
                                "E_act": e_act_scaled,
                                "E_write": e_wr_from_act,
                                "pre_norm_write_rms": float(math.sqrt(e_wr_from_act / n_tok_moe)),
                                "chi_cross_expert": float(rot_b["chi_cross_expert"]),
                                "pos0_act_energy_share": float(rot_b["pos0_act_energy_share"]) if alpha_act > 0.0 else 0.0,
                                "pos0_write_energy_share": float(rot_b["pos0_write_energy_share"]) if alpha_act > 0.0 else 0.0,
                                "E_act_rel_err": e_act_rel_err,
                                "valid_match": act_valid_m,
                                "validity_status": "valid" if act_valid_m else "no_bracket_in_search_does_not_count",
                            },
                            "rot_FS_WriteEM": {
                                **ev_wr,
                                **_ratio_dict(ev_wr, nat_info),
                                "alpha_write": float(alpha_wr),
                                "E_act": e_act_from_wr,
                                "E_write": e_wr_scaled,
                                "pre_norm_write_rms": float(math.sqrt(e_wr_scaled / n_tok_moe)),
                                "S_write_expert_sep_scaled": float((alpha_wr ** 2) * rot_b["S_write_expert_sep"]),
                                "chi_cross_expert": float(rot_b["chi_cross_expert"]),
                                "pos0_act_energy_share": float(rot_b["pos0_act_energy_share"]) if alpha_wr > 0.0 else 0.0,
                                "pos0_write_energy_share": float(rot_b["pos0_write_energy_share"]) if alpha_wr > 0.0 else 0.0,
                                "E_write_rel_err": e_wr_rel_err,
                                "valid_match": wr_valid_m,
                                "validity_status": "valid" if wr_valid_m else "no_bracket_in_search_does_not_count",
                                "matched_quantity": "summed_routed_expert_write_with_cross_expert_terms",
                            },
                        },
                    })
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                nat_vec = np.asarray(nat_info["kl_per_seq"], dtype=np.float64)
                arm_sums: Dict[str, Any] = {}
                for an in rot_arm_names:
                    rk_n = np.asarray([e["arms"][an]["kl_per_seq"] for e in rot_entries], dtype=np.float64)
                    v_flags_m = []
                    v_inv_m = []
                    for e in rot_entries:
                        ok_e, reason_e = _cell_is_valid_match(e["arms"][an])
                        v_flags_m.append(ok_e)
                        if not ok_e:
                            v_inv_m.append({"layer": int(lyr), "rot_k": int(e["rot_k"]), "reason": reason_e})
                    arm_sums[an] = {
                        "rot_over_nat": _summarize_rot_scalars([e["arms"][an]["rot_over_nat"] for e in rot_entries]),
                        "rot_over_nat_no_pos0": _summarize_rot_scalars([e["arms"][an]["rot_over_nat_no_pos0"] for e in rot_entries]),
                        **_aggregate_validity(v_flags_m, v_inv_m),
                        "anova_1l": two_way_crossed_anova_ratio(rk_n, nat_vec, eval_article_ids),
                    }
                modes_sc_lyr[mode] = {
                    "native": nat_info,
                    "rotations": rot_entries,
                    "arm_summaries": arm_sums,
                }

            layer_rec: Dict[str, Any] = {
                "layer": int(lyr),
                "identity_controls": id_controls_lyr,
                "modes": modes_sc_lyr,
            }
            if scope == "LW_fwht":
                vram_l = _read_cuda_peak_mem()
                layer_rec["gpu_vram_peak"] = vram_l
                lw_fwht_vram_1l_by_layer[str(lyr)] = vram_l
                lw_fwht_vram_1l_max_bytes = max(lw_fwht_vram_1l_max_bytes, int(vram_l["peak_memory_allocated_bytes"]))
                lw_fwht_vram_1l_max_res_bytes = max(lw_fwht_vram_1l_max_res_bytes, int(vram_l["peak_memory_reserved_bytes"]))
                _log(
                    f"OLMoE LW_fwht 1L L={lyr} peak GPU VRAM: "
                    f"allocated={vram_l['peak_memory_allocated_gb']:.3f} GB, "
                    f"reserved={vram_l['peak_memory_reserved_gb']:.3f} GB"
                )
            per_layer_sc[str(lyr)] = layer_rec
            del h_cal_s, h_eval_s, w_cache

        # Scope-level 1L MoL & RoM layer-aware ANOVA + pigeonhole bootstrap
        scope_summary_1l: Dict[str, Any] = {}
        for mode in modes_list:
            nat_l_n = np.asarray([per_layer_sc[str(l)]["modes"][mode]["native"]["kl_per_seq"] for l in layers_list], dtype=np.float64)
            nat_l_n_no0 = np.asarray([per_layer_sc[str(l)]["modes"][mode]["native"]["kl_no_pos0_per_seq"] for l in layers_list], dtype=np.float64)
            scope_summary_1l[mode] = {}
            for an in rot_arm_names:
                rot_l_k_n = np.asarray(
                    [[r["arms"][an]["kl_per_seq"] for r in per_layer_sc[str(l)]["modes"][mode]["rotations"]] for l in layers_list],
                    dtype=np.float64,
                )
                rot_l_k_n_no0 = np.asarray(
                    [[r["arms"][an]["kl_no_pos0_per_seq"] for r in per_layer_sc[str(l)]["modes"][mode]["rotations"]] for l in layers_list],
                    dtype=np.float64,
                )
                scope_summary_1l[mode][an] = {
                    "anova_layer_aware": two_way_crossed_anova_mol(rot_l_k_n, nat_l_n, eval_article_ids),
                    "bootstrap_layer_aware": bootstrap_layer_aware_mol(rot_l_k_n, nat_l_n, eval_article_ids, n_boot=int(n_boot), seed=int(seed)),
                    "anova_layer_aware_no_pos0": two_way_crossed_anova_mol(rot_l_k_n_no0, nat_l_n_no0, eval_article_ids),
                    "bootstrap_layer_aware_no_pos0": bootstrap_layer_aware_mol(rot_l_k_n_no0, nat_l_n_no0, eval_article_ids, n_boot=int(n_boot), seed=int(seed) + 19),
                }

        sc1_entry: Dict[str, Any] = {
            "scope": scope,
            "transform_ensemble": ensemble_label,
            "is_haar": bool(scope == "IE_haar"),
            "k_rotations": int(k_sc),
            "layers": per_layer_sc,
            "summary_1l": scope_summary_1l,
        }
        if scope == "LW_fwht":
            sc1_entry["gpu_vram_peak"] = {
                "device": str(device),
                "peak_memory_allocated_bytes": int(lw_fwht_vram_1l_max_bytes),
                "peak_memory_allocated_gb": float(lw_fwht_vram_1l_max_bytes / (1024.0 ** 3)),
                "peak_memory_reserved_bytes": int(lw_fwht_vram_1l_max_res_bytes),
                "peak_memory_reserved_gb": float(lw_fwht_vram_1l_max_res_bytes / (1024.0 ** 3)),
                "by_layer": lw_fwht_vram_1l_by_layer,
            }
        scopes_1l_out[scope] = sc1_entry

    # --- Simultaneous 4L Evaluation across all 3 scopes ---
    scopes_4l_out: Dict[str, Any] = {}
    lw_fwht_vram_4l: Dict[str, Any] = _read_cuda_peak_mem()
    for scope, k_sc, ensemble_label in scope_specs:
        if scope == "LW_fwht":
            _reset_cuda_peak_mem()
        modes_4l: Dict[str, Any] = {}
        for mode in modes_list:
            # 1. Native 4L sequential live capture
            nat_dy: Dict[int, torch.Tensor] = {}
            nat_targets: Dict[int, Dict[str, float]] = {}
            nat_live_stats: Dict[str, Any] = {}
            for lyr in layers_list:
                w_cache = _get_w_cache(lyr)
                h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                h_live = _capture_live_h_in_moe(lyr, nat_dy)
                nb = _compute_moe_delta_bundle(
                    lyr=lyr, scope=scope, mode=mode, h_eval_s=h_live, h_cal_s=h_cal_s,
                    w_cache=w_cache, basis="native", rot_k=-1, tie_tag="4L"
                )
                nat_dy[lyr] = nb.pop("dy").cpu()
                nat_targets[lyr] = {"E_act": nb["E_act"], "E_write": nb["E_write"], "frac": nb["actual_frac"]}
                nat_live_stats[str(lyr)] = nb
                del h_cal_s, h_live, w_cache

            nat_4l_res = ctx.eval_multi_layer_delta_y(nat_dy, scored_only=True)
            nat_4l_res["pct_loss_increase_nat"] = float(nat_4l_res["delta_pct_nll"])
            nat_4l_res["live_by_layer"] = nat_live_stats
            del nat_dy

            # 2. Rotated 4L across K tuples
            arm_entries: Dict[str, List[Dict[str, Any]]] = {an: [] for an in rot_arm_names}
            n_tok_moe_4l = max(n_eval * scored_len, 1)
            for rot_k in range(k_sc):
                for an in rot_arm_names:
                    rot_dy: Dict[int, torch.Tensor] = {}
                    live_by_l: Dict[str, Any] = {}
                    rot_valid_4l = True
                    for lyr in layers_list:
                        w_cache = _get_w_cache(lyr)
                        h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                        h_live = _capture_live_h_in_moe(lyr, rot_dy)
                        rb = _compute_moe_delta_bundle(
                            lyr=lyr, scope=scope, mode=mode, h_eval_s=h_live, h_cal_s=h_cal_s,
                            w_cache=w_cache, basis="rotated", rot_k=rot_k, tie_tag="4L"
                        )
                        rb.pop("id_dy", None)
                        assert abs(rb["actual_frac"] - nat_targets[lyr]["frac"]) == 0.0
                        dy_r = rb.pop("dy")
                        if an == "rot_raw":
                            alpha = 1.0
                            lyr_ok = True
                        elif an == "rot_FS_ActEM":
                            alpha = math.sqrt(nat_targets[lyr]["E_act"] / max(rb["E_act"], 1e-30)) if rb["E_act"] > 0.0 else 0.0
                            lyr_ok = bool(nat_targets[lyr]["E_act"] == 0.0 or rb["E_act"] > 0.0)
                        else:
                            alpha = math.sqrt(nat_targets[lyr]["E_write"] / max(rb["E_write"], 1e-30)) if rb["E_write"] > 0.0 else 0.0
                            lyr_ok = bool(nat_targets[lyr]["E_write"] == 0.0 or rb["E_write"] > 0.0)
                        if not lyr_ok:
                            rot_valid_4l = False
                        rot_dy[lyr] = (dy_r * float(alpha)).cpu()
                        sc_e_act = float((alpha ** 2) * rb["E_act"])
                        sc_e_wr = float((alpha ** 2) * rb["E_write"])
                        live_by_l[str(lyr)] = {
                            **rb,
                            "scale": float(alpha),
                            "scaled_E_act": sc_e_act,
                            "scaled_E_write": sc_e_wr,
                            "scaled_pre_norm_write_rms": float(math.sqrt(sc_e_wr / n_tok_moe_4l)),
                            "pos0_act_energy_share": float(rb["pos0_act_energy_share"]) if alpha > 0.0 else 0.0,
                            "pos0_write_energy_share": float(rb["pos0_write_energy_share"]) if alpha > 0.0 else 0.0,
                            "valid_match": lyr_ok,
                            "validity_status": "valid" if lyr_ok else "no_bracket_in_search_does_not_count",
                        }
                        del dy_r, h_cal_s, h_live, w_cache
                    ev_4l = ctx.eval_multi_layer_delta_y(rot_dy, scored_only=True)
                    del rot_dy
                    arm_entries[an].append({
                        "rot_k": int(rot_k),
                        **ev_4l,
                        "pct_loss_increase_rot": float(ev_4l["delta_pct_nll"]),
                        **_ratio_dict(ev_4l, nat_4l_res),
                        "valid_match": rot_valid_4l,
                        "validity_status": "valid" if rot_valid_4l else "no_bracket_in_search_does_not_count",
                        "live_by_layer": live_by_l,
                    })
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            nat_vec = np.asarray(nat_4l_res["kl_per_seq"], dtype=np.float64)
            nat_no0_vec = np.asarray(nat_4l_res["kl_no_pos0_per_seq"], dtype=np.float64)
            arms_4l_sum: Dict[str, Any] = {}
            for an in rot_arm_names:
                ents = arm_entries[an]
                rk_n = np.asarray([e["kl_per_seq"] for e in ents], dtype=np.float64)
                rk_n_no0 = np.asarray([e["kl_no_pos0_per_seq"] for e in ents], dtype=np.float64)
                arms_4l_sum[an] = {
                    "rot_over_nat": _summarize_rot_scalars([e["rot_over_nat"] for e in ents]),
                    "rot_over_nat_no_pos0": _summarize_rot_scalars([e["rot_over_nat_no_pos0"] for e in ents]),
                    **_aggregate_validity(
                        [bool(e["valid_match"]) for e in ents],
                        [{"rot_k": int(e["rot_k"]), "reason": e["validity_status"]} for e in ents if not e["valid_match"]],
                    ),
                    "anova_4l": two_way_crossed_anova_ratio(rk_n, nat_vec, eval_article_ids),
                    "bootstrap_4l": bootstrap_tuple_aware_4l(rk_n, nat_vec, eval_article_ids, n_boot=int(n_boot), seed=int(seed)),
                    "anova_4l_no_pos0": two_way_crossed_anova_ratio(rk_n_no0, nat_no0_vec, eval_article_ids),
                    "bootstrap_4l_no_pos0": bootstrap_tuple_aware_4l(rk_n_no0, nat_no0_vec, eval_article_ids, n_boot=int(n_boot), seed=int(seed) + 23),
                    "per_rotation": ents,
                }
            modes_4l[mode] = {
                "native": nat_4l_res,
                "arms": arms_4l_sum,
            }

        sc4_entry: Dict[str, Any] = {
            "scope": scope,
            "transform_ensemble": ensemble_label,
            "is_haar": bool(scope == "IE_haar"),
            "k_rotations": int(k_sc),
            "layers": layers_list,
            "modes": modes_4l,
        }
        if scope == "LW_fwht":
            lw_fwht_vram_4l = _read_cuda_peak_mem()
            sc4_entry["gpu_vram_peak"] = lw_fwht_vram_4l
            _log(
                f"OLMoE LW_fwht 4L peak GPU VRAM: "
                f"allocated={lw_fwht_vram_4l['peak_memory_allocated_gb']:.3f} GB, "
                f"reserved={lw_fwht_vram_4l['peak_memory_reserved_gb']:.3f} GB"
            )
        scopes_4l_out[scope] = sc4_entry

    lw_fwht_overall_alloc = max(lw_fwht_vram_1l_max_bytes, int(lw_fwht_vram_4l["peak_memory_allocated_bytes"]))
    lw_fwht_overall_res = max(lw_fwht_vram_1l_max_res_bytes, int(lw_fwht_vram_4l["peak_memory_reserved_bytes"]))
    lw_fwht_peak_gpu_vram = {
        "device": str(device),
        "peak_memory_allocated_bytes": int(lw_fwht_overall_alloc),
        "peak_memory_allocated_gb": float(lw_fwht_overall_alloc / (1024.0 ** 3)),
        "peak_memory_reserved_bytes": int(lw_fwht_overall_res),
        "peak_memory_reserved_gb": float(lw_fwht_overall_res / (1024.0 ** 3)),
        "peak_1l": scopes_1l_out["LW_fwht"]["gpu_vram_peak"],
        "peak_4l": lw_fwht_vram_4l,
    }

    for lyr in layers_list:
        ctx.release_layer_cache(lyr)
    val_loss = float(ctx.val_loss)
    val_loss_no_pos0 = float(ctx.val_loss_no_pos0)
    del h_cal_by_layer, ctx
    _clear_torch_memory()

    return {
        "schema_version": SCHEMA_VERSION,
        "precision_backend": precision_backend,
        "loaded_param_dtypes": loaded_param_dtypes,
        "model_key": model_key,
        "arch": "swiglu_moe",
        "num_experts": int(adapter.num_experts),
        "top_k": int(adapter.top_k),
        "d_model": int(adapter.d_model),
        "d_exp": int(adapter.d_exp),
        "d_total": int(adapter.d_total),
        "q": float(q),
        "layers": layers_list,
        "n_cal": int(cal_t.shape[0]),
        "n_eval": n_eval,
        "seq_len": int(eval_t.shape[1]),
        "scored_len": scored_len,
        "eval_article_ids": [int(x) for x in eval_article_ids],
        "val_loss": val_loss,
        "val_loss_no_pos0": val_loss_no_pos0,
        "gate0_moe_parity": gate0_report,
        "suffix_parity_by_layer": {str(k): v for k, v in parity_verified_layers.items()},
        "lw_fwht_peak_gpu_vram": lw_fwht_peak_gpu_vram,
        "scopes_1l": scopes_1l_out,
        "scopes_4l": scopes_4l_out,
    }


# ---------------------------------------------------------------------------
# 8. HF Pure-FP32 Loader, Dependency-Hashed Caching, Suite Runner & CLI
# ---------------------------------------------------------------------------

def _load_hf_model_fp32(model_id: str, revision: str, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    enforce_pure_fp32_no_tf32()
    _log(f"Loading {model_id} @ {revision} strictly in torch.float32 on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device=device, dtype=torch.float32)
    model.eval()
    loaded = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
    assert loaded == ["torch.float32"], f"Expected strictly torch.float32 for {model_id}@{revision}, got {loaded}"
    return model


def compute_article_ids_sha256(
    eval_article_ids: Sequence[int],
    cal_article_ids: Optional[Sequence[int]] = None,
) -> str:
    """Compute exact deterministic SHA-256 over article-group assignments."""
    payload: Dict[str, Any] = {
        "eval_article_ids": [int(x) for x in eval_article_ids],
    }
    if cal_article_ids is not None:
        payload["cal_article_ids"] = [int(x) for x in cal_article_ids]
    return sha256_json_obj(payload)


def _build_shard_fingerprint(
    *,
    module_name: str,
    model_id: str,
    ckpt: str,
    resolved_commit_sha: Optional[str],
    layers: Sequence[int],
    modes: Sequence[str],
    q: float,
    k_rotations: int,
    k_fwht: int,
    n_cal: int,
    n_eval: int,
    seq_len: int,
    batch_size: int,
    n_boot: int,
    seed: int,
    smoke: bool,
    cal_ids_sha256: str,
    eval_ids_sha256: str,
    backend_flags: Dict[str, Any],
    article_ids_sha256: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = {
        "schema_version": SCHEMA_VERSION,
        "module": str(module_name),
        "model_id": str(model_id),
        "ckpt": str(ckpt),
        "resolved_commit_sha": str(resolved_commit_sha) if resolved_commit_sha else None,
        "layers": [int(l) for l in layers],
        "modes": list(modes),
        "q": float(q),
        "k_rotations": int(k_rotations),
        "k_fwht": int(k_fwht),
        "n_cal": int(n_cal),
        "n_eval": int(n_eval),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "smoke": bool(smoke),
        "dtype": "torch.float32",
        "allow_tf32": False,
        "scored_support": int(seq_len - 1),
    }
    extra_hashes = {
        "cal_ids_sha256": str(cal_ids_sha256),
        "eval_ids_sha256": str(eval_ids_sha256),
        "article_ids_sha256": str(article_ids_sha256),
        "torch_version": str(backend_flags.get("torch_version")),
        "transformers_version": str(backend_flags.get("transformers_version")),
        "cuda_version": str(backend_flags.get("cuda_version")),
        "allow_tf32_matmul": str(backend_flags.get("allow_tf32_matmul")),
        "allow_tf32_cudnn": str(backend_flags.get("allow_tf32_cudnn")),
        "allow_fp16_reduced_precision_reduction": str(
            backend_flags.get("allow_fp16_reduced_precision_reduction")
        ),
        "allow_bf16_reduced_precision_reduction": str(
            backend_flags.get("allow_bf16_reduced_precision_reduction")
        ),
        "float32_matmul_precision": str(backend_flags.get("float32_matmul_precision")),
    }
    dep_paths = get_core_scientific_helper_paths([SCRIPT_PATH, V5_2_E1_PATH, P2_MOE_PATH])
    fp = compute_dependency_fingerprint(
        config=cfg,
        dependency_files=dep_paths,
        extra_hashes=extra_hashes,
        include_v6_common=True,
    )
    return cfg, fp


def _build_module_trajectory_bootstrap(
    checkpoints: Sequence[str],
    eval_article_ids: Sequence[int],
    ckpt_shards: Dict[str, Dict[str, Any]],
    layers: Sequence[int],
    modes: Sequence[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Compute multi-checkpoint trajectory bootstrap propagating `valid_match` across every `(ckpt, layer, rot_k)`."""
    if len(checkpoints) < 2:
        return {}
    first_shard = ckpt_shards[checkpoints[0]]
    out: Dict[str, Any] = {}
    for mode in modes:
        first_mode_arms = list(first_shard["checkpoint_summary"]["modes"][mode]["arms"].keys())
        # Keep only arms common across all checkpoints (e.g. PerTok on OLMo-3 final only is audited in validity_summary)
        common_arms = [
            an
            for an in first_mode_arms
            if all(an in ckpt_shards[ck]["checkpoint_summary"]["modes"][mode]["arms"] for ck in checkpoints)
        ]
        out[mode] = {}
        for an in common_arms:
            rot_by_ck: Dict[str, np.ndarray] = {}
            nat_by_ck: Dict[str, np.ndarray] = {}
            validity_by_ck: Dict[str, Dict[str, Any]] = {}
            for ck in checkpoints:
                sh = ckpt_shards[ck]
                nat_by_ck[ck] = np.asarray(
                    [sh["layers"][str(l)]["modes"][mode]["native"]["kl_per_seq"] for l in layers],
                    dtype=np.float64,
                )
                rot_by_ck[ck] = np.asarray(
                    [
                        [r["arms"][an]["kl_per_seq"] for r in sh["layers"][str(l)]["modes"][mode]["rotations"]]
                        for l in layers
                    ],
                    dtype=np.float64,
                )
                ck_flags: List[bool] = []
                ck_inv: List[Dict[str, Any]] = []
                # Inspect every (layer, rot_k) cell AND layer/checkpoint arm summaries!
                ck_arm_sum = sh["checkpoint_summary"]["modes"][mode]["arms"].get(an, {})
                if "valid_match" in ck_arm_sum and not bool(ck_arm_sum["valid_match"]):
                    ck_flags.append(False)
                    ck_inv.append({
                        "ckpt": str(ck),
                        "layer": None,
                        "rot_k": None,
                        "reason": str(ck_arm_sum.get("validity_status", "checkpoint_summary_invalid")),
                    })
                elif "all_valid_match" in ck_arm_sum and not bool(ck_arm_sum["all_valid_match"]):
                    ck_flags.append(False)
                    ck_inv.append({
                        "ckpt": str(ck),
                        "layer": None,
                        "rot_k": None,
                        "reason": "checkpoint_all_valid_match_false",
                    })
                for l in layers:
                    lyr_mode = sh["layers"][str(l)]["modes"][mode]
                    lyr_sum = (lyr_mode.get("arm_summaries") or {}).get(an, {})
                    if "valid_match" in lyr_sum and not bool(lyr_sum["valid_match"]):
                        ck_flags.append(False)
                        ck_inv.append({
                            "ckpt": str(ck),
                            "layer": int(l),
                            "rot_k": None,
                            "reason": str(lyr_sum.get("validity_status", "layer_summary_invalid")),
                        })
                    for r in lyr_mode["rotations"]:
                        ok_r, reason_r = _cell_is_valid_match(r["arms"][an])
                        ck_flags.append(ok_r)
                        if not ok_r:
                            ck_inv.append({
                                "ckpt": str(ck),
                                "layer": int(l),
                                "rot_k": int(r.get("rot_k", -1)),
                                "reason": reason_r,
                            })
                validity_by_ck[ck] = _aggregate_validity(ck_flags, ck_inv)

            out[mode][an] = bootstrap_trajectory_curves(
                checkpoints=checkpoints,
                eval_article_ids=eval_article_ids,
                kl_rot_by_ckpt=rot_by_ck,
                kl_nat_by_ckpt=nat_by_ck,
                n_boot=int(n_boot),
                seed=int(seed),
                validity_by_ckpt=validity_by_ck,
            )
    return out


def _build_module_validity_summary(
    checkpoints: Sequence[str],
    ckpt_shards: Dict[str, Dict[str, Any]],
    layers: Sequence[int],
    modes: Sequence[str],
    is_moe: bool = False,
) -> Dict[str, Any]:
    """Audit `valid_match` across ALL checkpoints, arms (incl. final-only PerTok), and matched dose curves."""
    if is_moe:
        return {"valid_match": True, "validity_status": "valid", "by_checkpoint": {}}
    by_ckpt: Dict[str, Any] = {}
    overall_flags: List[bool] = []
    overall_inv: List[Dict[str, Any]] = []
    for ck in checkpoints:
        sh = ckpt_shards[ck]
        ck_arms: Dict[str, Any] = {}
        ck_dose: Dict[str, Any] = {}
        for mode in modes:
            ck_arms[mode] = {}
            arm_names = list(sh["checkpoint_summary"]["modes"][mode]["arms"].keys())
            for an in arm_names:
                fl: List[bool] = []
                iv: List[Dict[str, Any]] = []
                for l in layers:
                    for r in sh["layers"][str(l)]["modes"][mode]["rotations"]:
                        ok_r, reason_r = _cell_is_valid_match(r["arms"][an])
                        fl.append(ok_r)
                        overall_flags.append(ok_r)
                        if not ok_r:
                            rec = {"ckpt": str(ck), "mode": mode, "arm": an, "layer": int(l), "rot_k": int(r.get("rot_k", -1)), "reason": reason_r}
                            iv.append(rec)
                            overall_inv.append(rec)
                ck_arms[mode][an] = _aggregate_validity(fl, iv)

            # Inspect matched dose curves if present on this checkpoint
            dose_fl: List[bool] = []
            dose_iv: List[Dict[str, Any]] = []
            has_dose = False
            for l in layers:
                dc_l = sh["layers"][str(l)].get("dose_curves") or {}
                dc_m = dc_l.get(mode)
                if not dc_m:
                    continue
                has_dose = True
                for a_key, a_blk in dc_m.get("rot_write_matched_dose", {}).items():
                    for ent in a_blk.get("per_rotation", []):
                        ok_e, reason_e = _cell_is_valid_match(ent)
                        dose_fl.append(ok_e)
                        overall_flags.append(ok_e)
                        if not ok_e:
                            rec = {"ckpt": str(ck), "mode": mode, "dose_alpha": a_key, "layer": int(l), "rot_k": int(ent.get("rot_k", -1)), "reason": reason_e}
                            dose_iv.append(rec)
                            overall_inv.append(rec)
            if has_dose:
                ck_dose[mode] = _aggregate_validity(dose_fl, dose_iv)
        by_ckpt[ck] = {"arms": ck_arms, "matched_dose_curves": ck_dose}
    return {
        **_aggregate_validity(overall_flags, overall_inv),
        "by_checkpoint": by_ckpt,
    }


def _make_modules_tag(modules: Sequence[str]) -> str:
    return "_".join(str(m) for m in modules)


def _suite_output_filename(modules: Sequence[str]) -> str:
    if set(modules) == set(ALL_MODULES):
        return "v6_exp4_e1_intervention_identification.json"
    return f"v6_exp4_e1_subset_{_make_modules_tag(modules)}.json"


def merge_v6_exp4_module_outputs(
    out_dir: Path,
    modules: Sequence[str] = ALL_MODULES,
) -> Dict[str, Any]:
    """Merge per-module `v6_exp4_{mod}.json` shards cleanly into `v6_exp4_e1_intervention_identification.json`."""
    out_dir = Path(out_dir)
    mods_list = list(modules)
    if not mods_list:
        raise ValueError("Cannot merge empty module list")

    loaded_modules: Dict[str, Any] = {}
    merged_from_files: Dict[str, str] = {}
    ref_core_cfg: Optional[Dict[str, Any]] = None

    for mod_name in mods_list:
        if mod_name not in V6_EXP4_SPECS:
            raise ValueError(f"Unknown module {mod_name!r}; expected subset of {ALL_MODULES}")
        mod_path = out_dir / f"v6_exp4_{mod_name}.json"
        if not mod_path.exists():
            raise FileNotFoundError(
                f"Cannot merge V6-Exp4: missing module file {mod_path} for module={mod_name!r}"
            )
        with mod_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("module") != mod_name or "by_checkpoint" not in data:
            raise ValueError(f"Invalid or corrupt V6-Exp4 module payload at {mod_path}")

        # Cross-module core config sanity check when shard_config is available
        for ck, sh in (data.get("by_checkpoint") or {}).items():
            sc = sh.get("shard_config") if isinstance(sh, dict) else None
            if isinstance(sc, dict):
                core_cfg = {
                    "schema_version": sc.get("schema_version"),
                    "q": sc.get("q"),
                    "seq_len": sc.get("seq_len"),
                    "seed": sc.get("seed"),
                    "smoke": sc.get("smoke"),
                }
                if ref_core_cfg is None:
                    ref_core_cfg = core_cfg
                elif core_cfg != ref_core_cfg:
                    raise ValueError(
                        f"Incompatible shard configs across merged modules: "
                        f"{mod_name}@{ck} has {core_cfg} vs reference {ref_core_cfg}"
                    )

        loaded_modules[mod_name] = data
        merged_from_files[mod_name] = str(mod_path)

    backend_flags = enforce_pure_fp32_no_tf32()
    git_prov = get_git_provenance()
    unified: Dict[str, Any] = {
        "experiment": "V6_Exp4_E1_Intervention_Identification",
        "schema_version": SCHEMA_VERSION,
        "merged_only": True,
        "merged_modules": mods_list,
        "complete_all_modules": bool(set(mods_list) == set(ALL_MODULES)),
        "merged_from_files": merged_from_files,
        "backend_flags": backend_flags,
        "git_provenance": git_prov,
        "reference_core_config": ref_core_cfg,
        "modules": loaded_modules,
    }
    unified_path = out_dir / "v6_exp4_e1_intervention_identification.json"
    atomic_write_json(unified_path, unified)
    _log(f"Merged {len(mods_list)} V6-Exp4 module(s) {mods_list} -> {unified_path}")
    return unified


def run_v6_exp4_suite(
    out_dir: Path,
    modules: Sequence[str],
    olmo3_ckpts: Optional[Sequence[str]] = None,
    pythia69b_ckpts: Optional[Sequence[str]] = None,
    q: float = DEFAULT_Q,
    k_rotations: Optional[int] = None,
    n_cal: Optional[int] = None,
    n_eval: Optional[int] = None,
    seq_len: Optional[int] = None,
    batch_size: Optional[int] = None,
    n_boot: Optional[int] = None,
    smoke: bool = False,
    seed: int = DEFAULT_SEED,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute V6-Exp4 across requested modules with dependency-hashed shard caching.

    Writes per-module files `v6_exp4_{mod}.json` AND:
      - `v6_exp4_e1_intervention_identification.json` ONLY when running all modules (`--modules all`), OR
      - `v6_exp4_e1_subset_{modules_tag}.json` when running a strict subset (preventing multi-GPU clobbering!).
    """
    from transformers import AutoTokenizer

    backend_flags = enforce_pure_fp32_no_tf32()
    git_prov = get_git_provenance()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eff_k_rot = int(k_rotations if k_rotations is not None else (2 if smoke else DEFAULT_K_ROTATIONS))
    eff_k_fwht = min(eff_k_rot, 2 if smoke else DEFAULT_K_FWHT)
    eff_n_cal = int(n_cal if n_cal is not None else (16 if smoke else DEFAULT_N_CAL))
    eff_n_eval = int(n_eval if n_eval is not None else (16 if smoke else DEFAULT_N_EVAL))
    eff_seq_len = int(seq_len if seq_len is not None else DEFAULT_SEQ_LEN)
    eff_batch_size = int(batch_size if batch_size is not None else DEFAULT_BATCH_SIZE)
    eff_n_boot = int(n_boot if n_boot is not None else (500 if smoke else DEFAULT_N_BOOT))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards_v6_exp4"
    shards_dir.mkdir(parents=True, exist_ok=True)
    suite_out_path = out_dir / _suite_output_filename(modules)

    suite_results: Dict[str, Any] = {
        "experiment": "V6_Exp4_E1_Intervention_Identification",
        "schema_version": SCHEMA_VERSION,
        "backend_flags": backend_flags,
        "git_provenance": git_prov,
        "is_subset_run": bool(set(modules) != set(ALL_MODULES)),
        "output_filename": suite_out_path.name,
        "config": {
            "modules": list(modules),
            "q": float(q),
            "k_rotations": eff_k_rot,
            "k_fwht": eff_k_fwht,
            "n_cal": eff_n_cal,
            "n_eval": eff_n_eval,
            "seq_len": eff_seq_len,
            "scored_len": eff_seq_len - 1,
            "batch_size": eff_batch_size,
            "n_boot": eff_n_boot,
            "smoke": bool(smoke),
            "seed": int(seed),
            "evict_cache": bool(evict_cache),
        },
        "modules": {},
    }

    for mod_name in modules:
        if mod_name not in V6_EXP4_SPECS:
            raise ValueError(f"Unknown module {mod_name!r}; expected subset of {ALL_MODULES}")
        spec = V6_EXP4_SPECS[mod_name]
        model_key = str(spec["model_key"])
        model_id = str(spec["model_id"])
        layers = [int(l) for l in spec["layers"]]
        modes = list(spec["modes"])
        is_moe = bool(spec["is_moe"])
        final_ckpt = str(spec["final_ckpt"])

        if mod_name == "olmo3" and olmo3_ckpts:
            ckpts = list(olmo3_ckpts)
        elif mod_name == "pythia6.9b" and pythia69b_ckpts:
            ckpts = list(pythia69b_ckpts)
        else:
            ckpts = list(spec["checkpoints"])

        _log(
            f"=== Module {mod_name} ({model_id}) | ckpts={ckpts} | layers={layers} | "
            f"K={eff_k_rot} | N_cal={eff_n_cal} | N_eval={eff_n_eval} | T={eff_seq_len} (scored={eff_seq_len-1}) ==="
        )
        tok = AutoTokenizer.from_pretrained(model_id, revision=ckpts[-1])
        splits = load_disjoint_wikitext_splits(
            tokenizer=tok,
            n_cal=eff_n_cal,
            n_eval=eff_n_eval,
            seq_len=eff_seq_len,
            seed=int(seed),
        )
        cal_ids = splits["cal_ids"]
        eval_ids = splits["eval_ids"]
        eval_article_ids = splits["eval_article_ids"]
        cal_article_ids = splits.get("cal_article_ids")
        split_meta = dict(splits["meta"])
        article_ids_sha256 = compute_article_ids_sha256(eval_article_ids, cal_article_ids=cal_article_ids)
        split_meta["article_ids_sha256"] = article_ids_sha256
        assert split_meta["article_overlap"] == 0
        assert split_meta["cal_pad_count"] == 0 and split_meta["eval_pad_count"] == 0

        ckpt_shards: Dict[str, Any] = {}
        for ckpt in ckpts:
            t0 = time.time()
            resolved_sha = resolve_hf_commit_sha(model_id, ckpt)
            load_rev = resolved_sha if resolved_sha else ckpt
            shard_cfg, fp_info = _build_shard_fingerprint(
                module_name=mod_name,
                model_id=model_id,
                ckpt=ckpt,
                resolved_commit_sha=resolved_sha,
                layers=layers,
                modes=modes,
                q=float(q),
                k_rotations=eff_k_rot,
                k_fwht=eff_k_fwht,
                n_cal=eff_n_cal,
                n_eval=eff_n_eval,
                seq_len=eff_seq_len,
                batch_size=eff_batch_size,
                n_boot=eff_n_boot,
                seed=int(seed),
                smoke=bool(smoke),
                cal_ids_sha256=split_meta["cal_ids_sha256"],
                eval_ids_sha256=split_meta["eval_ids_sha256"],
                article_ids_sha256=article_ids_sha256,
                backend_flags=backend_flags,
            )
            safe_ckpt = ckpt.replace("/", "_")
            shard_path = shards_dir / f"{mod_name}_{safe_ckpt}_{fp_info['run_fingerprint']}.json"

            cached = load_verified_cache(
                shard_path,
                expected_fingerprint=fp_info["run_fingerprint"],
                expected_full=fp_info["run_fingerprint_full"],
                force=bool(force),
            )
            if cached is not None:
                _log(f"Loaded verified cached shard: {shard_path}")
                ckpt_shards[ckpt] = cached
                continue

            model: Any = None
            adapter: Any = None
            try:
                model = _load_hf_model_fp32(model_id, load_rev, device=device)
                hf_prov = inspect_hf_checkpoint_provenance(model_id, ckpt, resolved_commit_sha=resolved_sha)

                if is_moe:
                    adapter = OlmoeAdapter.from_model(model)
                    eval_res = evaluate_olmoe_bridge_v6_exp4(
                        adapter=adapter,
                        cal_ids=cal_ids,
                        eval_ids=eval_ids,
                        eval_article_ids=eval_article_ids,
                        layers=layers,
                        model_key=model_key,
                        modes=modes,
                        q=float(q),
                        k_haar=eff_k_rot,
                        k_fwht=eff_k_fwht,
                        batch_size=eff_batch_size,
                        n_boot=eff_n_boot,
                        seed=int(seed),
                        device=device,
                    )
                else:
                    adapter = MLPAdapter.from_model(model)
                    is_final = (ckpt == final_ckpt)
                    run_final_extras = is_final and (mod_name in ("olmo3", "pythia6.9b"))
                    run_191_192 = is_final and (mod_name == "olmo3")
                    run_4l = (mod_name == "pythia160m_bridge") or (is_final and mod_name in ("olmo3", "pythia6.9b"))
                    eval_res = evaluate_dense_checkpoint_v6_exp4(
                        adapter=adapter,
                        cal_ids=cal_ids,
                        eval_ids=eval_ids,
                        eval_article_ids=eval_article_ids,
                        layers=layers,
                        model_key=model_key,
                        modes=modes,
                        q=float(q),
                        k_rotations=eff_k_rot,
                        batch_size=eff_batch_size,
                        n_boot=eff_n_boot,
                        seed=int(seed),
                        device=device,
                        run_final_extras=run_final_extras,
                        run_191_vs_192_audit=run_191_192,
                        run_4l_bridge=run_4l,
                    )

                elapsed = time.time() - t0
                shard_payload = {
                    "run_fingerprint": fp_info["run_fingerprint"],
                    "run_fingerprint_full": fp_info["run_fingerprint_full"],
                    "dependency_hashes": fp_info["file_hashes"],
                    "extra_hashes": fp_info["extra_hashes"],
                    "article_ids_sha256": article_ids_sha256,
                    "shard_config": shard_cfg,
                    "hf_provenance": hf_prov,
                    "split_meta": split_meta,
                    "module": mod_name,
                    "ckpt": ckpt,
                    "elapsed_sec": float(elapsed),
                    **eval_res,
                }
                atomic_write_json(shard_path, shard_payload)
                _log(f"Saved shard [{mod_name} @ {ckpt}] -> {shard_path} ({elapsed:.1f}s)")
                ckpt_shards[ckpt] = shard_payload
            finally:
                del adapter
                del model
                _clear_torch_memory()

            if evict_cache:
                evict_hf_repo_cache(model_id)

        traj_boot = (
            {}
            if is_moe
            else _build_module_trajectory_bootstrap(
                checkpoints=ckpts,
                eval_article_ids=eval_article_ids,
                ckpt_shards=ckpt_shards,
                layers=layers,
                modes=modes,
                n_boot=eff_n_boot,
                seed=int(seed),
            )
        )
        validity_summary = _build_module_validity_summary(
            checkpoints=ckpts,
            ckpt_shards=ckpt_shards,
            layers=layers,
            modes=modes,
            is_moe=is_moe,
        )
        mod_payload = {
            "module": mod_name,
            "model_key": model_key,
            "model_id": model_id,
            "layers": layers,
            "modes": modes,
            "checkpoints": ckpts,
            "split_meta": split_meta,
            "by_checkpoint": ckpt_shards,
            "trajectory_bootstrap": traj_boot,
            "validity_summary": validity_summary,
        }
        atomic_write_json(out_dir / f"v6_exp4_{mod_name}.json", mod_payload)
        suite_results["modules"][mod_name] = mod_payload
        atomic_write_json(suite_out_path, suite_results)

    return suite_results


def _expand_modules_arg(raw_modules: Sequence[str]) -> List[str]:
    expanded: List[str] = []
    for item in raw_modules:
        for tok in str(item).split(","):
            t = tok.strip()
            if not t:
                continue
            if t == "all":
                for m in ALL_MODULES:
                    if m not in expanded:
                        expanded.append(m)
            else:
                if t not in ALL_MODULES:
                    raise ValueError(f"Unknown module {t!r}; valid choices: all, {', '.join(ALL_MODULES)}")
                if t not in expanded:
                    expanded.append(t)
    return expanded or list(ALL_MODULES)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V6-Exp4: E1 Intervention Identification, Sensitivity Contrasts & 1L/4L Bridges"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v6_exp4"),
        help="Output directory for shards_v6_exp4/ and aggregate JSONs",
    )
    p.add_argument(
        "--modules",
        nargs="+",
        default=["all"],
        help="Subset of olmo3,pythia6.9b,pythia160m_bridge,olmoe_bridge or all (space or comma separated)",
    )
    p.add_argument("--olmo3_ckpts", nargs="+", default=None, help="Optional subset of OLMo-3 checkpoints")
    p.add_argument("--pythia69b_ckpts", nargs="+", default=None, help="Optional subset of Pythia-6.9B checkpoints")
    p.add_argument("--k_rotations", type=int, default=DEFAULT_K_ROTATIONS, help="Haar rotations K (default: 5)")
    p.add_argument("--n_cal", type=int, default=DEFAULT_N_CAL, help="Calibration blocks (default: 64)")
    p.add_argument("--n_eval", type=int, default=DEFAULT_N_EVAL, help="Evaluation blocks (default: 64)")
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN, help="Sequence length T (default: 192; scored=T-1)")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Evaluation batch size (default: 64)")
    p.add_argument("--n_boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap draws B (default: 10000)")
    p.add_argument("--q", type=float, default=DEFAULT_Q, help="Target ablation fraction q (default: 0.922)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global deterministic seed (default: 42)")
    p.add_argument("--smoke", action="store_true", help="Fast smoke preset (N=16, K=2, B=500 unless overridden)")
    p.add_argument(
        "--evict_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict HF repo cache after each checkpoint (default: True)",
    )
    p.add_argument("--force", action="store_true", help="Re-run even if verified cached shard exists")
    p.add_argument(
        "--merge_only",
        action="store_true",
        help="Merge existing per-module v6_exp4_{mod}.json shards into v6_exp4_e1_intervention_identification.json without running models",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    modules = _expand_modules_arg(args.modules)
    if args.merge_only:
        merge_v6_exp4_module_outputs(out_dir=args.out_dir, modules=modules)
        return
    # When --smoke is passed and user left numeric flags at defaults, let run_v6_exp4_suite apply smoke presets
    k_rot = None if (args.smoke and args.k_rotations == DEFAULT_K_ROTATIONS) else int(args.k_rotations)
    n_cal = None if (args.smoke and args.n_cal == DEFAULT_N_CAL) else int(args.n_cal)
    n_eval = None if (args.smoke and args.n_eval == DEFAULT_N_EVAL) else int(args.n_eval)
    n_boot = None if (args.smoke and args.n_boot == DEFAULT_N_BOOT) else int(args.n_boot)
    run_v6_exp4_suite(
        out_dir=args.out_dir,
        modules=modules,
        olmo3_ckpts=args.olmo3_ckpts,
        pythia69b_ckpts=args.pythia69b_ckpts,
        q=float(args.q),
        k_rotations=k_rot,
        n_cal=n_cal,
        n_eval=n_eval,
        seq_len=int(args.seq_len),
        batch_size=int(args.batch_size),
        n_boot=n_boot,
        smoke=bool(args.smoke),
        seed=int(args.seed),
        evict_cache=bool(args.evict_cache),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
