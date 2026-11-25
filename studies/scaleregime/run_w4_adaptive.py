"""SCALEREGIME Wave 4 Adaptive Opportunity Runner (`SPEC_AMEND_W4`).

Executes two causal & practical experiments on the exact `confirm` corpus
(128 WikiText-2 test windows, `seq_len=256`, or zero-download synthetic CPU
targets `synthetic_dense` / `synthetic_moe` / `synthetic_parallel`):

  - Experiment W4-A (Angular-vs-Radial Causal Dissection of `BPR_mid < 1.0`):
      For each depth band `b in {early, mid, late}` (exact thirds via
      `_compute_depth_bands(n_layers)`):
        1. `band_{b}_native_p0.90`           - 90% native magnitude masking
        2. `band_{b}_rot_within_p0.90`       - 90% `rot_within` (`Q_{2Pi}`, seed 0)
        3. `band_{b}_iso_shrink_p0.90`       - `isotropic_shrink_matched` (pure radial)
        4. `band_{b}_rescaled_native_p0.90`  - norm-rescaled native masking (pure angular)
      Logs fp32 write-space (`cos(W_down h, W_down h_tilde)`, `||W_down h_tilde|| / ||W_down h||`)
      and activation-space angular/radial diagnostics directly during each arm.

  - Experiment W4-B (Zero-Training Depth-Adaptive Sparsity at EXACT 90.0% Budget):
      Compares `native_uniform_p0.90` against exact budget-matched schedules
      (exact same total kept active neurons across all layers, accounting for
      variable layer widths such as Gemma-4-E2B-it and parallel dense+MoE branches):
        1. `adaptive_mild_93_84_93`
        2. `adaptive_strong_95_80_95`
        3. `adaptive_bell_96_78_96`
        4. `adaptive_reversed_80_95_80` (negative control: prune mid harder)
        5. `adaptive_rescaled_strong_95_80_95` (`strong` + middle-band norm rescaling)

Usage:
  CPU verification (<10s, zero downloads):
    python3 -m studies.scaleregime.run_w4_adaptive --model synthetic_dense
    python3 -m studies.scaleregime.run_w4_adaptive --model synthetic_moe
    python3 -m studies.scaleregime.run_w4_adaptive --model synthetic_parallel

  Real HF models on GPU (~2-5 min per model):
    python3 -m studies.scaleregime.run_w4_adaptive --model Qwen/Qwen3-30B-A3B --out-dir ...
    python3 -m studies.scaleregime.run_w4_adaptive --model google/gemma-4-26B-A4B-it --out-dir ...
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.scaleregime.lib.data import (
    compute_bpb,
    load_lm_windows,
    write_samples_jsonl,
)
from studies.scaleregime.lib.gates import (
    GateResult,
    compute_verdict,
    gate_ident,
    gate_ortho,
    gate_pos_i1,
    gate_samples,
)
from studies.scaleregime.lib.hooks import (
    InterventionConfig,
    LayerTarget,
    ScaleRegimeHookController,
    _mask_smallest_last_dim,
    find_mlp_layers,
)
from studies.scaleregime.lib.stats import paired_bootstrap_ci, sha256_seed
from studies.scaleregime.run_model import (
    DEFAULT_MANIFEST_LM,
    SYNTHETIC_MODELS,
    _SyntheticTokenizer,
    _atomic_write_json,
    _boot_arm_delta,
    _boot_ratio,
    _build_gate_compatible_samples,
    _build_synthetic_model,
    _build_synthetic_windows,
    _compute_depth_bands,
    _extract_logits,
    _load_hf_model_and_tokenizer,
    _ratio_of_means,
    _reset_vram_peak,
    _strip_private,
    _vram_peak_gb,
)


# ---------------------------------------------------------------------------
# fp32 Write-Space & Activation-Space Angular/Radial Diagnostics
# ---------------------------------------------------------------------------


class WriteSpaceDiagAccumulator:
    """Zero-extra-sync fp32/fp64 streaming accumulator for angular & radial distortion."""

    def __init__(self) -> None:
        self.n_tokens: int = 0
        # [n_valid_write, sum_w_cos, sum_w_cos2, sum_w_ratio, sum_w_ratio2,
        #  n_valid_act,   sum_a_cos, sum_a_cos2, sum_a_ratio, sum_a_ratio2]
        self._sums: torch.Tensor | None = None

    @torch.no_grad()
    def update(
        self,
        active_h: torch.Tensor,
        modified_h: torch.Tensor,
        y_clean: torch.Tensor,
        y_tilde: torch.Tensor,
    ) -> None:
        m = int(y_clean.shape[0])
        if m == 0:
            return
        device = y_clean.device
        if self._sums is None:
            self._sums = torch.zeros(10, device=device, dtype=torch.float64)

        # Write-space diagnostics in fp32 -> fp64 accumulation
        yc = y_clean.float().reshape(m, -1)
        yt = y_tilde.float().reshape(m, -1)
        ny_c = torch.linalg.norm(yc, dim=-1)
        ny_t = torch.linalg.norm(yt, dim=-1)
        w_valid = ny_c > 1e-12
        w_mask = w_valid.to(torch.float64)
        w_dot = (yc * yt).sum(dim=-1)
        w_cos = torch.where(
            w_valid & (ny_t > 1e-12),
            (w_dot / (ny_c * ny_t).clamp_min(1e-24)).clamp(-1.0, 1.0),
            torch.zeros_like(ny_c),
        ).to(torch.float64)
        w_ratio = torch.where(
            w_valid,
            ny_t / ny_c.clamp_min(1e-12),
            torch.zeros_like(ny_c),
        ).to(torch.float64)

        # Activation-space diagnostics in fp32 -> fp64 accumulation
        hc = active_h.float().reshape(m, -1)
        ht = modified_h.float().reshape(m, -1)
        nh_c = torch.linalg.norm(hc, dim=-1)
        nh_t = torch.linalg.norm(ht, dim=-1)
        a_valid = nh_c > 1e-12
        a_mask = a_valid.to(torch.float64)
        a_dot = (hc * ht).sum(dim=-1)
        a_cos = torch.where(
            a_valid & (nh_t > 1e-12),
            (a_dot / (nh_c * nh_t).clamp_min(1e-24)).clamp(-1.0, 1.0),
            torch.zeros_like(nh_c),
        ).to(torch.float64)
        a_ratio = torch.where(
            a_valid,
            nh_t / nh_c.clamp_min(1e-12),
            torch.zeros_like(nh_c),
        ).to(torch.float64)

        self._sums.add_(
            torch.stack(
                (
                    w_mask.sum(),
                    (w_cos * w_mask).sum(),
                    (w_cos * w_cos * w_mask).sum(),
                    (w_ratio * w_mask).sum(),
                    (w_ratio * w_ratio * w_mask).sum(),
                    a_mask.sum(),
                    (a_cos * a_mask).sum(),
                    (a_cos * a_cos * a_mask).sum(),
                    (a_ratio * a_mask).sum(),
                    (a_ratio * a_ratio * a_mask).sum(),
                )
            )
        )
        self.n_tokens += m

    def finalize(self) -> dict[str, Any]:
        if self.n_tokens == 0 or self._sums is None:
            return {"n_tokens": 0}
        vals = self._sums.detach().cpu().tolist()
        nw, swc, swc2, swr, swr2, na, sac, sac2, sar, sar2 = vals

        def _mean_std(cnt: float, s1: float, s2: float) -> tuple[float | None, float | None]:
            if cnt <= 0.0:
                return None, None
            mu = s1 / cnt
            var = max(0.0, s2 / cnt - mu * mu)
            return float(mu), float(math.sqrt(var))

        w_cos_m, w_cos_s = _mean_std(nw, swc, swc2)
        w_rat_m, w_rat_s = _mean_std(nw, swr, swr2)
        a_cos_m, a_cos_s = _mean_std(na, sac, sac2)
        a_rat_m, a_rat_s = _mean_std(na, sar, sar2)
        return {
            "n_tokens": int(self.n_tokens),
            "n_valid_write": int(round(nw)),
            "write_cos_sim": w_cos_m,
            "write_cos_sim_std": w_cos_s,
            "write_norm_ratio": w_rat_m,
            "write_norm_ratio_std": w_rat_s,
            "n_valid_act": int(round(na)),
            "act_cos_sim": a_cos_m,
            "act_cos_sim_std": a_cos_s,
            "act_norm_ratio": a_rat_m,
            "act_norm_ratio_std": a_rat_s,
        }


# ---------------------------------------------------------------------------
# Wave 4 Hook Controller (Lightweight Subclass — Zero Edits to lib/hooks.py)
# ---------------------------------------------------------------------------


def _mask_exact_k_keep(x: torch.Tensor, k_keep: int) -> torch.Tensor:
    """Keep the largest `k_keep` coordinates by magnitude along the last dimension."""
    d = int(x.shape[-1])
    if k_keep >= d:
        return x
    if k_keep <= 0:
        return torch.zeros_like(x)
    _, idx = torch.topk(x.abs(), k=k_keep, dim=-1, largest=True, sorted=False)
    out = torch.zeros_like(x)
    out.scatter_(-1, idx, x.gather(-1, idx))
    return out


def _apply_norm_rescaled_mask(
    x: torch.Tensor,
    p: float | None = None,
    k_keep: int | None = None,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Norm-rescaled native masking: h_tilde = (||h||_2 / max(||M h||_2, 1e-8)) * M h.

    When alpha=1.0 (default), restores exact L2 norm (zero radial shrinkage, 100% pure
    angular distortion of native masking). When 0 < alpha < 1, interpolates scale linearly
    between 1.0 (unrescaled) and exact norm-matched scale.
    """
    d = int(x.shape[-1])
    if k_keep is not None:
        eff_k = max(0, min(d, int(k_keep)))
        x_masked = _mask_exact_k_keep(x, eff_k)
    else:
        assert p is not None
        k_zero = int(math.floor(float(p) * d))
        eff_k = max(0, d - k_zero)
        x_masked = _mask_smallest_last_dim(x, float(p), invert=False)

    norm_h = torch.linalg.norm(x, dim=-1, keepdim=True)
    norm_mh = torch.linalg.norm(x_masked, dim=-1, keepdim=True)
    scale = norm_h / norm_mh.clamp_min(1e-8)
    if alpha != 1.0:
        scale = 1.0 + float(alpha) * (scale - 1.0)
    return x_masked * scale, eff_k


class W4HookController(ScaleRegimeHookController):
    """Subclass of ScaleRegimeHookController adding Wave 4 interventions & diagnostics.

    Supports without modifying `lib/hooks.py`:
      - `w4_mode="rescaled_native"`: norm-rescaled native masking (pure angular distortion)
      - `w4_mode="adaptive_native"`: per-layer exact `k_keep` / `p_l` native masking
      - `w4_mode="adaptive_rescaled_native"`: per-layer adaptive masking + norm rescaling
        on `rescale_layers` (e.g., middle depth band)
      - In-situ fp32 write-space (`cos(W_down h, W_down h_tilde)`, `||W_down h_tilde|| / ||W_down h||`)
        and activation-space angular/radial diagnostics (`record_write_diag=True`)
      - Exact realized kept-neuron budget measurement (`record_budget_stats=True`)
      - Exact per-(layer_idx, tag) active-dimension observation (`observed_dims`)
    """

    VALID_W4_MODES = frozenset({None, "rescaled_native", "adaptive_native", "adaptive_rescaled_native"})

    def __init__(
        self,
        model: nn.Module,
        config: InterventionConfig,
        w4_mode: str | None = None,
        layer_p_map: dict[int, float] | None = None,
        layer_k_keep_map: dict[tuple[int, str], int] | None = None,
        rescale_layers: set[int] | None = None,
        rescale_alpha: float = 1.0,
        record_write_diag: bool = False,
        record_budget_stats: bool = False,
    ) -> None:
        if w4_mode not in self.VALID_W4_MODES:
            raise ValueError(f"Unknown w4_mode={w4_mode!r}; expected one of {self.VALID_W4_MODES}")
        super().__init__(model, config)
        self.w4_mode = w4_mode
        self.layer_p_map: dict[int, float] = dict(layer_p_map) if layer_p_map is not None else {}
        self.layer_k_keep_map: dict[tuple[int, str], int] = (
            dict(layer_k_keep_map) if layer_k_keep_map is not None else {}
        )
        self.rescale_layers: set[int] = set(rescale_layers) if rescale_layers is not None else set()
        self.rescale_alpha = float(rescale_alpha)
        self.record_write_diag = bool(record_write_diag)
        self.record_budget_stats = bool(record_budget_stats)

        self.observed_dims: dict[tuple[int, str], int] = {}
        self.write_diags: dict[tuple[int, str], WriteSpaceDiagAccumulator] = {}
        # Per-(layer_idx, tag): [kept_mask_neurons, total_neurons, n_tokens]
        self._budget_counts: dict[tuple[int, str], list[int]] = {}
        self._budget_nonzero_sums: dict[tuple[int, str], torch.Tensor] = {}

    def _get_write_diag(self, layer_idx: int, tag: str) -> WriteSpaceDiagAccumulator:
        key = (layer_idx, tag)
        acc = self.write_diags.get(key)
        if acc is None:
            acc = WriteSpaceDiagAccumulator()
            self.write_diags[key] = acc
        return acc

    def _record_budget(
        self,
        layer_idx: int,
        tag: str,
        n_tok: int,
        d_active: int,
        k_keep: int,
        mod_work: torch.Tensor,
    ) -> None:
        if not self.record_budget_stats or n_tok <= 0:
            return
        key = (layer_idx, tag)
        entry = self._budget_counts.get(key)
        if entry is None:
            entry = [0, 0, 0]
            self._budget_counts[key] = entry
        entry[0] += int(n_tok) * int(k_keep)
        entry[1] += int(n_tok) * int(d_active)
        entry[2] += int(n_tok)
        nz = (mod_work != 0).sum(dtype=torch.float64)
        if key not in self._budget_nonzero_sums:
            self._budget_nonzero_sums[key] = nz.clone()
        else:
            self._budget_nonzero_sums[key].add_(nz)

    def _w4_intervene_flat(
        self,
        layer_idx: int,
        tag: str,
        x_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Apply a W4 custom intervention to 2D fp32 tensor [M, D]; returns (mod, k_keep)."""
        d = int(x_flat.shape[-1])
        key = (layer_idx, tag)

        if self.w4_mode == "rescaled_native":
            p_l = self.layer_p_map.get(layer_idx, self.config.p)
            k_override = self.layer_k_keep_map.get(key)
            return _apply_norm_rescaled_mask(
                x_flat, p=p_l, k_keep=k_override, alpha=self.rescale_alpha
            )

        if self.w4_mode in ("adaptive_native", "adaptive_rescaled_native"):
            k_override = self.layer_k_keep_map.get(key)
            p_l = self.layer_p_map.get(layer_idx, self.config.p)
            do_rescale = (
                self.w4_mode == "adaptive_rescaled_native" and layer_idx in self.rescale_layers
            )
            if do_rescale:
                return _apply_norm_rescaled_mask(
                    x_flat, p=p_l, k_keep=k_override, alpha=self.rescale_alpha
                )
            if k_override is not None:
                eff_k = max(0, min(d, int(k_override)))
                return _mask_exact_k_keep(x_flat, eff_k), eff_k
            k_zero = int(math.floor(float(p_l) * d))
            eff_k = max(0, d - k_zero)
            return _mask_smallest_last_dim(x_flat, float(p_l), invert=False), eff_k

        raise ValueError(f"Unexpected w4_mode={self.w4_mode!r}")

    def _wrap_dense_mlp(self, target: LayerTarget, mlp: nn.Module, tag: str) -> None:
        orig_forward = mlp.forward
        self._saved_forwards.append((mlp, orig_forward))
        layer_idx = target.layer_idx
        should_intervene = (layer_idx in self._active_layer_set) and (
            (tag == "dense" and self.config.branch in ("dense", "both"))
            or (tag == "shared" and self.config.shared_expert_mode == "include_shared")
        )
        is_pure_identity = (not should_intervene) or (
            self.w4_mode is None
            and self.config.mode == "identity"
            and self.config.identity_perturbation == 0.0
        )

        def wrapped_forward(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            seq_hint = orig_shape[1] if x.ndim == 3 else None
            x_2d = x.reshape(-1, orig_shape[-1])
            n_tok = x_2d.shape[0]

            gate = mlp.gate_proj(x_2d)
            up = mlp.up_proj(x_2d)
            h_base = mlp.act_fn(gate) * up
            d_act = int(h_base.shape[-1])
            if (layer_idx, tag) not in self.observed_dims and (
                (tag == "dense" and self.config.branch in ("dense", "both"))
                or (tag == "shared" and self.config.shared_expert_mode == "include_shared")
            ):
                self.observed_dims[(layer_idx, tag)] = d_act

            all_tokens, b_sz, seq_len = self._non_bos_slice_info(n_tok, seq_len_hint=seq_hint)
            has_non_bos = (n_tok > 0) and (all_tokens or seq_len > 1)
            collect_this = self.config.collect_stats and has_non_bos
            down_w_dtype = mlp.down_proj.weight.dtype

            if is_pure_identity or (not has_non_bos):
                out_2d = mlp.down_proj(h_base.to(down_w_dtype))
                if collect_this:
                    active_h = h_base.float()
                    x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
                    dx_work = self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                    acc = self.stats[(layer_idx, tag)]
                    norms = self._get_dense_down_norms(layer_idx, tag, mlp, x.device)
                    acc.update(
                        active_h=x_work,
                        modified_h=x_work,
                        dx_out=dx_work,
                        write_norms=x_work.abs() * norms,
                    )
                return out_2d.reshape(orig_shape)

            active_h = h_base.float()
            x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
            m_work = int(x_work.shape[0])

            if self.w4_mode is not None:
                mod_work, k_keep = self._w4_intervene_flat(layer_idx, tag, x_work)
            else:
                mod_work = self._intervene_dense(layer_idx, tag, mlp, x_work)
                k_keep = max(0, d_act - int(math.floor(self.config.p * d_act)))

            self._record_budget(layer_idx, tag, m_work, d_act, k_keep, mod_work)

            modified_h = (
                active_h
                if mod_work is x_work
                else self._scatter_non_bos(active_h, mod_work, all_tokens, b_sz, seq_len)
            )
            out_2d = mlp.down_proj(modified_h.to(down_w_dtype))

            if self.record_write_diag:
                y_tilde = self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                x_clean_in = self._select_non_bos(h_base, all_tokens, b_sz, seq_len).to(down_w_dtype)
                y_clean = mlp.down_proj(x_clean_in)
                self._get_write_diag(layer_idx, tag).update(
                    active_h=x_work,
                    modified_h=mod_work,
                    y_clean=y_clean,
                    y_tilde=y_tilde,
                )

            if collect_this:
                acc = self.stats[(layer_idx, tag)]
                norms = self._get_dense_down_norms(layer_idx, tag, mlp, x.device)
                dx_work = self._select_non_bos(out_2d, all_tokens, b_sz, seq_len)
                acc.update(
                    active_h=x_work,
                    modified_h=mod_work,
                    dx_out=dx_work,
                    write_norms=x_work.abs() * norms,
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
            self.w4_mode is None
            and self.config.mode == "identity"
            and self.config.identity_perturbation == 0.0
        )

        def wrapped_forward(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            n_tok, _ = hidden_states.shape
            k_top = int(top_k_index.shape[1])
            num_experts = int(experts.down_proj.shape[0])
            d_exp = int(experts.down_proj.shape[2])
            d_total = k_top * d_exp
            device = hidden_states.device
            out_dtype = hidden_states.dtype

            if (layer_idx, "moe") not in self.observed_dims and self.config.branch in ("moe", "both"):
                self.observed_dims[(layer_idx, "moe")] = d_total

            if n_tok == 0:
                return torch.zeros_like(hidden_states)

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

            all_tokens, b_sz, seq_len = self._non_bos_slice_info(n_tok, seq_len_hint=None)
            has_non_bos = all_tokens or (seq_len > 1)
            collect_this = self.config.collect_stats and has_non_bos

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
                    active_flat = (
                        torch.empty((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
                        if total_valid == n_tok * k_top
                        else torch.zeros((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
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
                    acc.update(
                        active_h=x_work,
                        modified_h=x_work,
                        dx_out=dx_work,
                        write_norms=x_work.abs() * expert_norms[safe_idx],
                        top_k_index=tk_work,
                    )
                return final_out

            # Step 1: Gather active expert activations [N, K, d_exp] in fp32 weighted by g_w.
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

            active_flat = (
                torch.empty((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
                if total_valid == n_tok * k_top
                else torch.zeros((n_tok * k_top, d_exp), device=device, dtype=torch.float32)
            )
            if h_base_sorted is not None:
                active_flat.index_copy_(0, flat_slot_idx, h_base_sorted.float() * all_g_w.float())
            active_h = active_flat.view(n_tok, k_top, d_exp)

            # Step 2: Apply fp32 intervention on non-BOS tokens.
            x_work = self._select_non_bos(active_h, all_tokens, b_sz, seq_len)
            tk_work = self._select_non_bos(top_k_index, all_tokens, b_sz, seq_len)
            m_work = int(x_work.shape[0])

            if self.w4_mode is not None:
                mod_flat, k_keep = self._w4_intervene_flat(
                    layer_idx, "moe", x_work.reshape(m_work, d_total)
                )
                mod_work = mod_flat.reshape(m_work, k_top, d_exp)
            else:
                mod_work = self._intervene_moe(
                    layer_idx=layer_idx,
                    experts=experts,
                    x_work=x_work,
                    top_k_idx_work=tk_work,
                )
                k_keep = max(0, d_total - int(math.floor(self.config.p * d_total)))

            self._record_budget(layer_idx, "moe", m_work, d_total, k_keep, mod_work)

            modified_h = (
                active_h
                if mod_work is x_work
                else self._scatter_non_bos(active_h, mod_work, all_tokens, b_sz, seq_len)
            )

            # Step 3: Project back through down_proj[e] (+ clean_out when recording write diagnostics).
            final_out = torch.zeros_like(hidden_states)
            clean_out = torch.zeros_like(hidden_states) if self.record_write_diag else None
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
                if clean_out is not None:
                    clean_out = final_out
            elif down_dtype == torch.float32:
                mod_sorted = modified_h.reshape(n_tok * k_top, d_exp).index_select(0, flat_slot_idx)
                offset = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    end = offset + cnt
                    token_idx = all_token_idx[offset:end]
                    down_w = experts.down_proj[e]
                    contrib = F.linear(mod_sorted[offset:end], down_w).to(out_dtype)
                    final_out.index_add_(0, token_idx, contrib)
                    if clean_out is not None and h_base_sorted is not None:
                        base_c = (F.linear(h_base_sorted[offset:end], down_w) * all_g_w[offset:end]).to(
                            out_dtype
                        )
                        clean_out.index_add_(0, token_idx, base_c)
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
                        base_out = (
                            F.linear(h_base_sorted[offset:end], down_w) * all_g_w[offset:end]
                        ).to(out_dtype)
                        if clean_out is not None:
                            clean_out.index_add_(0, token_idx, base_out)
                        delta_out = F.linear(delta_sorted[offset:end].to(down_dtype), down_w)
                        contrib = (base_out.float() + delta_out.float()).to(out_dtype)
                        final_out.index_add_(0, token_idx, contrib)
                        offset = end

            if self.record_write_diag and clean_out is not None:
                y_clean = self._select_non_bos(clean_out, all_tokens, b_sz, seq_len)
                y_tilde = self._select_non_bos(final_out, all_tokens, b_sz, seq_len)
                self._get_write_diag(layer_idx, "moe").update(
                    active_h=x_work.reshape(m_work, d_total),
                    modified_h=mod_work.reshape(m_work, d_total),
                    y_clean=y_clean,
                    y_tilde=y_tilde,
                )

            if collect_this:
                acc = self.stats[(layer_idx, "moe")]
                expert_norms = self._get_moe_down_norms(layer_idx, experts, device)
                safe_idx = tk_work.clamp(0, num_experts - 1)
                dx_work = self._select_non_bos(final_out, all_tokens, b_sz, seq_len)
                acc.update(
                    active_h=x_work,
                    modified_h=mod_work,
                    dx_out=dx_work,
                    write_norms=x_work.abs() * expert_norms[safe_idx],
                    top_k_index=tk_work,
                )

            return final_out

        experts.forward = wrapped_forward

    def finalize_write_diags(self) -> dict[str, Any]:
        per_layer: dict[str, dict[str, Any]] = {}
        for (lidx, tag), acc in sorted(self.write_diags.items()):
            per_layer[f"L{lidx}_{tag}"] = acc.finalize()

        def _agg(field: str, tag_filter: str | None = None) -> float | None:
            vals = [
                float(v[field])
                for k, v in per_layer.items()
                if (tag_filter is None or k.endswith(f"_{tag_filter}"))
                and v.get("n_tokens", 0) > 0
                and v.get(field) is not None
            ]
            return float(sum(vals) / len(vals)) if vals else None

        summary: dict[str, Any] = {
            "n_layer_branches": len(per_layer),
            "mean_write_cos_sim": _agg("write_cos_sim"),
            "mean_write_norm_ratio": _agg("write_norm_ratio"),
            "mean_act_cos_sim": _agg("act_cos_sim"),
            "mean_act_norm_ratio": _agg("act_norm_ratio"),
        }
        tags_present = sorted({tag for _, tag in self.write_diags.keys()})
        if len(tags_present) > 1:
            summary["by_branch"] = {
                tg: {
                    "mean_write_cos_sim": _agg("write_cos_sim", tag_filter=tg),
                    "mean_write_norm_ratio": _agg("write_norm_ratio", tag_filter=tg),
                    "mean_act_cos_sim": _agg("act_cos_sim", tag_filter=tg),
                    "mean_act_norm_ratio": _agg("act_norm_ratio", tag_filter=tg),
                }
                for tg in tags_present
            }
        return {"summary": summary, "per_layer": per_layer}

    def finalize_budget_stats(self) -> dict[str, Any]:
        per_layer: dict[str, dict[str, Any]] = {}
        tot_kept = 0
        tot_all = 0
        tot_nz = 0.0
        by_branch: dict[str, list[int]] = {}
        for (lidx, tag), (kept, total, n_tok) in sorted(self._budget_counts.items()):
            nz_val = (
                float(self._budget_nonzero_sums[(lidx, tag)].detach().cpu().item())
                if (lidx, tag) in self._budget_nonzero_sums
                else 0.0
            )
            per_layer[f"L{lidx}_{tag}"] = {
                "n_tokens": int(n_tok),
                "kept_mask_neurons": int(kept),
                "total_neurons": int(total),
                "kept_neuron_frac": float(kept / total) if total > 0 else 0.0,
                "nonzero_frac": float(nz_val / total) if total > 0 else 0.0,
            }
            tot_kept += kept
            tot_all += total
            tot_nz += nz_val
            b = by_branch.setdefault(tag, [0, 0])
            b[0] += kept
            b[1] += total

        return {
            "total_kept_mask_neurons": int(tot_kept),
            "total_neurons": int(tot_all),
            "kept_neuron_frac": float(tot_kept / tot_all) if tot_all > 0 else 0.0,
            "mean_sparsity_p": float(1.0 - tot_kept / tot_all) if tot_all > 0 else 0.0,
            "nonzero_frac": float(tot_nz / tot_all) if tot_all > 0 else 0.0,
            "by_branch": {
                tg: {
                    "kept_mask_neurons": int(vals[0]),
                    "total_neurons": int(vals[1]),
                    "kept_neuron_frac": float(vals[0] / vals[1]) if vals[1] > 0 else 0.0,
                }
                for tg, vals in sorted(by_branch.items())
            },
            "per_layer": per_layer,
        }

    def clear_caches(self) -> None:
        self._transforms.clear()
        self._down_norms_dense.clear()
        self._down_norms_moe.clear()
        self._svd_dense.clear()
        self._svd_moe.clear()
        self._bulk_maps.clear()


# ---------------------------------------------------------------------------
# Exact Budget-Matched Depth-Adaptive Schedule Solver (W4-B)
# ---------------------------------------------------------------------------


def _normalize_continuous_schedule(
    raw_p: dict[int, float],
    layer_widths: dict[int, int],
    target_p: float = 0.90,
) -> dict[int, float]:
    """Normalize per-layer `p_l` so width-weighted mean kept fraction equals `1 - target_p` (< 1e-12).

    Uses iterative multiplicative scaling of kept fractions `q_l = 1 - p_l`, respecting
    strict bounds `q_l in [1e-4, 0.9999]`, so relative depth ratios are preserved even for
    variable-width models (e.g., Gemma-4-E2B-it) and non-divisible-by-3 layer counts.
    """
    layers = sorted(layer_widths.keys())
    total_w = float(sum(layer_widths[l] for l in layers))
    if total_w <= 0.0:
        raise ValueError("Total active layer width must be positive")

    target_q = 1.0 - float(target_p)
    q = {l: max(1e-6, min(1.0 - 1e-6, 1.0 - float(raw_p[l]))) for l in layers}
    lo_q, hi_q = 1e-4, 1.0 - 1e-4
    free = set(layers)

    for _ in range(32):
        fixed_sum = sum(layer_widths[l] * q[l] for l in layers if l not in free)
        rem_target = target_q * total_w - fixed_sum
        free_sum = sum(layer_widths[l] * q[l] for l in free)
        if free_sum <= 0.0 or not free:
            break
        scale = rem_target / free_sum
        clamped_any = False
        for l in list(free):
            new_q = q[l] * scale
            if new_q < lo_q:
                q[l] = lo_q
                free.remove(l)
                clamped_any = True
            elif new_q > hi_q:
                q[l] = hi_q
                free.remove(l)
                clamped_any = True
            else:
                q[l] = new_q
        if not clamped_any:
            break

    p_out = {l: float(1.0 - q[l]) for l in layers}
    realized_q = sum(layer_widths[l] * (1.0 - p_out[l]) for l in layers) / total_w
    if abs(realized_q - target_q) > 1e-9:
        raise RuntimeError(
            f"Continuous schedule solver failed to match target_q={target_q}: got {realized_q}"
        )
    return p_out


def _apportion_exact_k_keep(
    p_map: dict[int, float],
    observed_dims: dict[tuple[int, str], int],
    target_p: float = 0.90,
) -> dict[tuple[int, str], int]:
    """Hamilton largest-remainder apportionment guaranteeing exact integer kept-neuron parity.

    For each active branch tag (`dense`, `moe`, `shared`), ensures:
        sum_l k_keep[(l, tag)] == sum_l (D[(l, tag)] - floor(target_p * D[(l, tag)]))
    so the realized global kept-neuron fraction matches `native_uniform_p0.90` with 0 neuron drift.
    """
    tags = sorted({tag for _, tag in observed_dims.keys()})
    k_keep_map: dict[tuple[int, str], int] = {}

    for tag in tags:
        layers_tag = sorted(l for (l, t) in observed_dims.keys() if t == tag)
        dims = {l: int(observed_dims[(l, tag)]) for l in layers_tag}
        unif_k = {l: max(0, dims[l] - int(math.floor(target_p * dims[l]))) for l in layers_tag}
        k_target_total = sum(unif_k.values())

        desired_weights = {l: dims[l] * max(1e-9, 1.0 - float(p_map[l])) for l in layers_tag}
        sum_w = sum(desired_weights.values())
        exact_f = {l: k_target_total * desired_weights[l] / sum_w for l in layers_tag}

        # Floor allocation bounded to [min(1, D_l), D_l]
        alloc = {
            l: max(min(1, dims[l]), min(dims[l], int(math.floor(exact_f[l]))))
            for l in layers_tag
        }
        rem = k_target_total - sum(alloc.values())

        if rem > 0:
            # Add +1 to layers with largest positive fractional remainder
            order = sorted(
                layers_tag,
                key=lambda l: (exact_f[l] - alloc[l], dims[l], -l),
                reverse=True,
            )
            idx = 0
            while rem > 0:
                l = order[idx % len(order)]
                if alloc[l] < dims[l]:
                    alloc[l] += 1
                    rem -= 1
                idx += 1
        elif rem < 0:
            # Subtract 1 from layers with smallest fractional remainder (keeping >= 1)
            order = sorted(
                layers_tag,
                key=lambda l: (exact_f[l] - alloc[l], -dims[l], l),
            )
            idx = 0
            while rem < 0:
                l = order[idx % len(order)]
                if alloc[l] > 1:
                    alloc[l] -= 1
                    rem += 1
                idx += 1

        if sum(alloc.values()) != k_target_total:
            raise RuntimeError(
                f"Integer budget apportionment mismatch for branch '{tag}': "
                f"{sum(alloc.values())} != {k_target_total}"
            )
        for l in layers_tag:
            k_keep_map[(l, tag)] = int(alloc[l])

    return k_keep_map


def build_w4b_schedules(
    n_layers: int,
    bands: dict[str, list[int]],
    observed_dims: dict[tuple[int, str], int],
    target_p: float = 0.90,
) -> dict[str, dict[str, Any]]:
    """Build all 5 exact budget-matched W4-B depth-adaptive schedules."""
    layer_widths: dict[int, int] = {l: 0 for l in range(n_layers)}
    for (l, _tag), dim in observed_dims.items():
        layer_widths[l] += int(dim)
    if any(w <= 0 for w in layer_widths.values()):
        raise RuntimeError(f"Missing observed active dimensions for some layers: {layer_widths}")

    early_set = set(bands.get("early", []))
    mid_set = set(bands.get("mid", []))

    def _band_raw(p_early: float, p_mid: float, p_late: float) -> dict[int, float]:
        out: dict[int, float] = {}
        for l in range(n_layers):
            if l in early_set:
                out[l] = p_early
            elif l in mid_set:
                out[l] = p_mid
            else:
                out[l] = p_late
        return out

    # Smooth cosine-power bell: peaks at 0.96 at edges (u=0,1), dips to 0.78 at mid (u=0.5).
    raw_bell: dict[int, float] = {}
    for l in range(n_layers):
        u = float(l) / float(max(1, n_layers - 1))
        dip = math.sin(math.pi * u) ** 4
        raw_bell[l] = 0.96 - 0.18 * dip

    raw_specs: dict[str, tuple[dict[int, float], str]] = {
        "adaptive_mild_93_84_93": (
            _band_raw(0.93, 0.84, 0.93),
            "adaptive_native",
        ),
        "adaptive_strong_95_80_95": (
            _band_raw(0.95, 0.80, 0.95),
            "adaptive_native",
        ),
        "adaptive_bell_96_78_96": (
            raw_bell,
            "adaptive_native",
        ),
        "adaptive_reversed_80_95_80": (
            _band_raw(0.80, 0.95, 0.80),
            "adaptive_native",
        ),
        "adaptive_rescaled_strong_95_80_95": (
            _band_raw(0.95, 0.80, 0.95),
            "adaptive_rescaled_native",
        ),
    }

    total_w = float(sum(layer_widths.values()))
    unif_kept_total = sum(
        dim - int(math.floor(target_p * dim)) for dim in observed_dims.values()
    )
    unif_dim_total = sum(observed_dims.values())

    schedules: dict[str, dict[str, Any]] = {}
    for name, (raw_p, w4_mode) in raw_specs.items():
        p_map = _normalize_continuous_schedule(raw_p, layer_widths, target_p=target_p)
        k_keep_map = _apportion_exact_k_keep(p_map, observed_dims, target_p=target_p)

        cont_kept_frac = sum(layer_widths[l] * (1.0 - p_map[l]) for l in range(n_layers)) / total_w
        int_kept_total = sum(k_keep_map.values())
        int_kept_frac = float(int_kept_total / unif_dim_total)

        schedules[name] = {
            "w4_mode": w4_mode,
            "layer_p_map": p_map,
            "layer_k_keep_map": k_keep_map,
            "rescale_layers": set(mid_set) if w4_mode == "adaptive_rescaled_native" else set(),
            "continuous_mean_p": float(1.0 - cont_kept_frac),
            "continuous_kept_frac": float(cont_kept_frac),
            "continuous_p_mean_diff": abs(float(1.0 - cont_kept_frac) - target_p),
            "planned_int_kept_neurons": int(int_kept_total),
            "uniform_int_kept_neurons": int(unif_kept_total),
            "planned_int_kept_frac": int_kept_frac,
            "uniform_int_kept_frac": float(unif_kept_total / unif_dim_total),
            "planned_kept_frac_diff": abs(int_kept_frac - float(unif_kept_total / unif_dim_total)),
            "band_mean_p": {
                bname: float(sum(p_map[l] for l in blayers) / len(blayers))
                for bname, blayers in bands.items()
                if blayers
            },
        }
    return schedules


# ---------------------------------------------------------------------------
# Fast Vectorized Arm Evaluation using W4HookController
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_w4_arm(
    model: nn.Module,
    tokenizer: Any,
    windows: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
    arm_name: str,
    config: InterventionConfig | None,
    w4_mode: str | None = None,
    layer_p_map: dict[int, float] | None = None,
    layer_k_keep_map: dict[tuple[int, str], int] | None = None,
    rescale_layers: set[int] | None = None,
    rescale_alpha: float = 1.0,
    record_write_diag: bool = False,
    record_budget_stats: bool = False,
    verify_ortho: bool = False,
    samples_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one complete Wave 4 evaluation arm over all windows in fp32 loss arithmetic."""
    t0 = time.perf_counter()
    _reset_vram_peak(device)

    controller: W4HookController | None = None
    if config is not None:
        controller = W4HookController(
            model=model,
            config=config,
            w4_mode=w4_mode,
            layer_p_map=layer_p_map,
            layer_k_keep_map=layer_k_keep_map,
            rescale_layers=rescale_layers,
            rescale_alpha=rescale_alpha,
            record_write_diag=record_write_diag,
            record_budget_stats=record_budget_stats,
        )
        controller.attach()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    pad_id = int(pad_id)

    n_win = len(windows)
    win_total_nll = np.zeros(n_win, dtype=np.float64)
    win_scored_tokens = np.zeros(n_win, dtype=np.int64)
    win_utf8_bytes = np.zeros(n_win, dtype=np.int64)
    win_mean_nll = np.zeros(n_win, dtype=np.float64)

    best_correct: tuple[float, dict[str, Any]] | None = None
    best_any_low: tuple[float, dict[str, Any]] | None = None
    worst_wrong: tuple[float, dict[str, Any]] | None = None
    worst_any_high: tuple[float, dict[str, Any]] | None = None

    observed_dims: dict[tuple[int, str], int] = {}
    write_diags_out: dict[str, Any] | None = None
    budget_stats_out: dict[str, Any] | None = None
    ortho_check: dict[str, Any] | None = None
    stats_out: dict[str, Any] | None = None

    try:
        for start in range(0, n_win, batch_size):
            batch_wins = windows[start : start + batch_size]
            bsz = len(batch_wins)
            max_len = max(len(w["input_ids"]) for w in batch_wins)

            batch_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            batch_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for bi, w in enumerate(batch_wins):
                ids = w["input_ids"]
                l_i = len(ids)
                batch_ids[bi, :l_i] = torch.tensor(ids, dtype=torch.long, device=device)
                batch_mask[bi, :l_i] = 1

            if controller is not None:
                controller.set_seq_len(max_len)

            outputs = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False)
            logits = _extract_logits(outputs)
            shift_logits = logits[:, :-1, :].float()
            shift_labels = batch_ids[:, 1:]
            shift_valid = (batch_mask[:, :-1] == 1) & (batch_mask[:, 1:] == 1)

            bsz_v, t_m1, vocab = shift_logits.shape
            nll_tok = F.cross_entropy(
                shift_logits.reshape(-1, vocab),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(bsz_v, t_m1)

            if not bool(torch.isfinite(nll_tok[shift_valid]).all().item()):
                raise ValueError(f"Non-finite NLL encountered in arm '{arm_name}'")

            top_ids = torch.argmax(shift_logits, dim=-1)
            is_correct = top_ids == shift_labels

            nll_masked = torch.where(shift_valid, nll_tok, torch.zeros_like(nll_tok))
            win_sums = nll_masked.sum(dim=-1).cpu().numpy()
            win_counts = shift_valid.sum(dim=-1).cpu().numpy()

            for bi, w in enumerate(batch_wins):
                g_idx = start + bi
                w_sum = float(win_sums[bi])
                w_cnt = int(win_counts[bi])
                if w_cnt <= 0:
                    raise ValueError(f"Window {w['window_id']} has 0 valid scored tokens")
                win_total_nll[g_idx] = w_sum
                win_scored_tokens[g_idx] = w_cnt
                win_utf8_bytes[g_idx] = int(w["n_utf8_bytes"])
                win_mean_nll[g_idx] = w_sum / float(w_cnt)

            inf_pos = torch.full_like(nll_tok, float("inf"))
            inf_neg = torch.full_like(nll_tok, float("-inf"))

            def _pick_min(score_tensor: torch.Tensor) -> tuple[float, int, int] | None:
                flat = score_tensor.reshape(-1)
                val_t, idx_t = torch.min(flat, dim=0)
                val = float(val_t.item())
                if not math.isfinite(val):
                    return None
                idx = int(idx_t.item())
                return val, idx // t_m1, idx % t_m1

            def _pick_max(score_tensor: torch.Tensor) -> tuple[float, int, int] | None:
                flat = score_tensor.reshape(-1)
                val_t, idx_t = torch.max(flat, dim=0)
                val = float(val_t.item())
                if not math.isfinite(val):
                    return None
                idx = int(idx_t.item())
                return val, idx // t_m1, idx % t_m1

            def _make_cand(bi: int, ti: int) -> dict[str, Any]:
                w = batch_wins[bi]
                return {
                    "window_id": int(w["window_id"]),
                    "pos": int(ti),
                    "input_ids": list(w["input_ids"]),
                    "row_logits": shift_logits[bi, ti].detach().cpu().numpy().astype(np.float32, copy=True),
                }

            cand_al = _pick_min(torch.where(shift_valid, nll_tok, inf_pos))
            if cand_al is not None and (best_any_low is None or cand_al[0] < best_any_low[0]):
                best_any_low = (cand_al[0], _make_cand(cand_al[1], cand_al[2]))

            cand_ah = _pick_max(torch.where(shift_valid, nll_tok, inf_neg))
            if cand_ah is not None and (worst_any_high is None or cand_ah[0] > worst_any_high[0]):
                worst_any_high = (cand_ah[0], _make_cand(cand_ah[1], cand_ah[2]))

            cand_c = _pick_min(torch.where(shift_valid & is_correct, nll_tok, inf_pos))
            if cand_c is not None and (best_correct is None or cand_c[0] < best_correct[0]):
                best_correct = (cand_c[0], _make_cand(cand_c[1], cand_c[2]))

            cand_w = _pick_max(torch.where(shift_valid & (~is_correct), nll_tok, inf_neg))
            if cand_w is not None and (worst_wrong is None or cand_w[0] > worst_wrong[0]):
                worst_wrong = (cand_w[0], _make_cand(cand_w[1], cand_w[2]))

            del outputs, logits, shift_logits, nll_tok

        if controller is not None:
            observed_dims = dict(controller.observed_dims)
            if verify_ortho:
                ortho_check = controller.verify_all_transforms(tol=1e-5, raise_on_fail=False)
            if record_write_diag:
                write_diags_out = controller.finalize_write_diags()
            if record_budget_stats:
                budget_stats_out = controller.finalize_budget_stats()
            if config is not None and config.collect_stats:
                stats_out = controller.finalize_stats()
    finally:
        if controller is not None:
            controller.remove()
            controller.clear_caches()
        if config is not None and config.mode in ("rot_within", "rot_across"):
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_nll = float(win_total_nll.sum())
    total_tokens = int(win_scored_tokens.sum())
    total_bytes = int(win_utf8_bytes.sum())
    nll_per_token = total_nll / float(total_tokens)
    bpb = compute_bpb(total_nll, total_bytes)

    chosen_low = best_correct[1] if best_correct is not None else best_any_low[1]  # type: ignore[index]
    chosen_high = worst_wrong[1] if worst_wrong is not None else worst_any_high[1]  # type: ignore[index]
    sample_records = _build_gate_compatible_samples(chosen_low, chosen_high, tokenizer, arm_name)
    sample_path: str | None = None
    if samples_dir is not None:
        sp = write_samples_jsonl(samples_dir / f"{arm_name}.jsonl", sample_records, append=False)
        sample_path = str(sp)

    elapsed = time.perf_counter() - t0
    vram_peak = _vram_peak_gb(device)

    result: dict[str, Any] = {
        "arm": arm_name,
        "nll_nats": float(nll_per_token),
        "bpb": float(bpb),
        "total_nll_nats": float(total_nll),
        "total_scored_tokens": total_tokens,
        "total_utf8_bytes": total_bytes,
        "n_windows": n_win,
        "elapsed_sec": float(elapsed),
        "vram_peak_gb": float(vram_peak),
        "sample_path": sample_path,
        "_win_mean_nll": win_mean_nll,
        "_observed_dims": observed_dims,
    }
    if ortho_check is not None:
        result["ortho_check"] = {
            "n_transforms": ortho_check["n_transforms"],
            "max_rel_err": ortho_check["max_rel_err"],
            "passed": ortho_check["passed"],
        }
    if write_diags_out is not None:
        result["write_diag"] = write_diags_out
    if budget_stats_out is not None:
        result["budget_stats"] = budget_stats_out
    if stats_out is not None:
        result["stats_summary"] = stats_out["summary"]
    return result


# ---------------------------------------------------------------------------
# Paired Bootstrap Contrast Helpers & Wave 4 Budget Gate
# ---------------------------------------------------------------------------


def _rel_reduction_fn(da: np.ndarray, du: np.ndarray) -> float:
    """(mean(du) - mean(da)) / mean(du): positive means adaptive reduces dNLL vs uniform."""
    denom = float(np.mean(du))
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0.0 else -1e-12
    return float((float(np.mean(du)) - float(np.mean(da))) / denom)


def _rel_change_fn(da: np.ndarray, du: np.ndarray) -> float:
    """(mean(da) - mean(du)) / mean(du): positive means arm increases dNLL (worse) vs uniform."""
    denom = float(np.mean(du))
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0.0 else -1e-12
    return float((float(np.mean(da)) - float(np.mean(du))) / denom)


def _boot_w4a_pair(
    num_res: dict[str, Any],
    den_res: dict[str, Any],
    base_res: dict[str, Any],
    tag: str,
    n_boot: int,
) -> dict[str, Any]:
    """Paired bootstrap ratio (dNLL_num / dNLL_den) AND absolute difference (num - den)."""
    ratio_out = _boot_ratio([num_res], [den_res], base_res, tag=tag, n_boot=n_boot)
    diff_ci = paired_bootstrap_ci(
        num_res["_win_mean_nll"],
        den_res["_win_mean_nll"],
        stat_fn=np.mean,
        n_boot=n_boot,
        seed=sha256_seed("w4a_diff", tag),
    )
    ratio_out["dnll_diff_nats_exact"] = float(num_res["nll_nats"] - den_res["nll_nats"])
    ratio_out["dbpb_diff_exact"] = float(num_res["bpb"] - den_res["bpb"])
    ratio_out["dnll_diff_window_boot"] = diff_ci
    return ratio_out


def _boot_w4b_vs_uniform(
    arm_res: dict[str, Any],
    unif_res: dict[str, Any],
    base_res: dict[str, Any],
    tag: str,
    n_boot: int,
    direction: str = "reduction",
) -> dict[str, Any]:
    """Paired bootstrap contrast of a W4-B adaptive schedule vs `native_uniform_p0.90`."""
    base_w = base_res["_win_mean_nll"]
    da_w = arm_res["_win_mean_nll"] - base_w
    du_w = unif_res["_win_mean_nll"] - base_w

    dnll_a = float(arm_res["nll_nats"] - base_res["nll_nats"])
    dnll_u = float(unif_res["nll_nats"] - base_res["nll_nats"])
    denom = dnll_u if abs(dnll_u) > 1e-12 else (1e-12 if dnll_u >= 0.0 else -1e-12)

    rel_red_exact = float((dnll_u - dnll_a) / denom)
    rel_chg_exact = float((dnll_a - dnll_u) / denom)

    fn = _rel_reduction_fn if direction == "reduction" else _rel_change_fn
    point_exact = rel_red_exact if direction == "reduction" else rel_chg_exact

    rel_boot = paired_bootstrap_ci(
        da_w,
        du_w,
        stat_fn=fn,
        n_boot=n_boot,
        seed=sha256_seed("w4b_rel", tag, direction),
    )
    diff_boot = paired_bootstrap_ci(
        arm_res["_win_mean_nll"],
        unif_res["_win_mean_nll"],
        stat_fn=np.mean,
        n_boot=n_boot,
        seed=sha256_seed("w4b_diff", tag),
    )
    return {
        "sign_convention": (
            "(dNLL_uniform - dNLL_adaptive) / dNLL_uniform; positive = lower NLL than uniform"
            if direction == "reduction"
            else "(dNLL_arm - dNLL_uniform) / dNLL_uniform; positive = higher NLL (worse) than uniform"
        ),
        "point_exact": point_exact,
        "window_boot": rel_boot,
        "rel_dnll_reduction_exact": rel_red_exact,
        "rel_dnll_change_exact": rel_chg_exact,
        "dnll_adaptive_nats": dnll_a,
        "dnll_uniform_nats": dnll_u,
        "dnll_diff_vs_uniform_nats": float(arm_res["nll_nats"] - unif_res["nll_nats"]),
        "dbpb_diff_vs_uniform": float(arm_res["bpb"] - unif_res["bpb"]),
        "dnll_diff_vs_uniform_boot": diff_boot,
        "nll_adaptive_nats": float(arm_res["nll_nats"]),
        "nll_uniform_nats": float(unif_res["nll_nats"]),
    }


def gate_budget_w4b(
    uniform_kept_frac: float,
    adaptive_budget_checks: dict[str, dict[str, Any]],
    max_kept_frac_diff: float = 1e-4,
    max_cont_p_diff: float = 1e-6,
) -> GateResult:
    """G_BUDGET_W4B: Two-sided validity gate for exact global 90.0% sparsity budget parity."""
    lower = {
        "kept_neuron_frac_diff_min": 0.0,
        "continuous_p_mean_diff_min": 0.0,
        "uniform_kept_frac_min": 0.01,
    }
    upper = {
        "kept_neuron_frac_diff_max": float(max_kept_frac_diff),
        "continuous_p_mean_diff_max": float(max_cont_p_diff),
        "uniform_kept_frac_max": 0.25,
    }
    if not adaptive_budget_checks or not math.isfinite(uniform_kept_frac):
        return GateResult(
            gate_id="G_BUDGET_W4B",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"uniform_kept_frac": uniform_kept_frac, "n_arms": len(adaptive_budget_checks)},
            reason="VOID: missing W4-B adaptive budget measurements",
        )

    max_realized_diff = max(float(v["kept_neuron_frac_diff"]) for v in adaptive_budget_checks.values())
    max_cont_diff = max(float(v["continuous_p_mean_diff"]) for v in adaptive_budget_checks.values())
    obs = {
        "uniform_kept_frac": float(uniform_kept_frac),
        "n_adaptive_arms": len(adaptive_budget_checks),
        "max_kept_neuron_frac_diff": float(max_realized_diff),
        "max_continuous_p_mean_diff": float(max_cont_diff),
        "per_arm": {
            k: {
                "realized_kept_frac": v["realized_kept_frac"],
                "kept_neuron_frac_diff": v["kept_neuron_frac_diff"],
                "continuous_p_mean_diff": v["continuous_p_mean_diff"],
            }
            for k, v in adaptive_budget_checks.items()
        },
    }

    if not (lower["uniform_kept_frac_min"] <= uniform_kept_frac <= upper["uniform_kept_frac_max"]):
        return GateResult(
            gate_id="G_BUDGET_W4B",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: uniform kept fraction {uniform_kept_frac:.6f} outside [0.01, 0.25]",
        )
    if not (0.0 <= max_realized_diff < max_kept_frac_diff):
        return GateResult(
            gate_id="G_BUDGET_W4B",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"VOID: realized kept_neuron_frac_diff={max_realized_diff:.3e} >= {max_kept_frac_diff:.1e}"
            ),
        )
    if not (0.0 <= max_cont_diff < max_cont_p_diff):
        return GateResult(
            gate_id="G_BUDGET_W4B",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"VOID: continuous_p_mean_diff={max_cont_diff:.3e} >= {max_cont_p_diff:.1e}"
            ),
        )
    return GateResult(
        gate_id="G_BUDGET_W4B",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: all W4-B adaptive schedules match uniform 90.0% global neuron budget exactly",
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SCALEREGIME Wave 4 Adaptive Opportunity Runner (W4-A angular/radial + W4-B depth-adaptive sparsity)."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model ID or 'synthetic_dense' / 'synthetic_moe' / 'synthetic_parallel'",
    )
    parser.add_argument("--revision", type=str, default=None, help="Optional pinned HF git SHA")
    parser.add_argument("--split", type=str, choices=("calib", "confirm"), default="confirm")
    parser.add_argument(
        "--n-windows",
        type=int,
        default=None,
        help="Override window count (default: 128 for confirm, 64 for calib)",
    )
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=10000, help="Paired bootstrap resamples")
    parser.add_argument(
        "--branch",
        type=str,
        choices=("both", "dense", "moe"),
        default="both",
        help="Branch scope for parallel_dense_moe models (default: both)",
    )
    parser.add_argument(
        "--shared-expert-mode",
        type=str,
        choices=("routed_only", "include_shared"),
        default="routed_only",
        help="Shared expert handling on MoE+shared models (default: routed_only)",
    )
    parser.add_argument(
        "--mid-rescale-alpha",
        type=float,
        default=1.0,
        help="Rescaling strength in adaptive_rescaled_strong_95_80_95 (1.0 = exact norm-matched)",
    )
    parser.add_argument(
        "--manifest-lm",
        type=str,
        default=str(DEFAULT_MANIFEST_LM),
        help="Optional frozen LM manifest JSON path",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to OUT_DIR / CB_OUT_DIR or studies/scaleregime/results/w4_<model>)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_t0 = time.perf_counter()

    n_windows = int(args.n_windows) if args.n_windows is not None else (64 if args.split == "calib" else 128)
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif os.environ.get("OUT_DIR") or os.environ.get("CB_OUT_DIR"):
        out_dir = Path(os.environ.get("OUT_DIR") or os.environ.get("CB_OUT_DIR"))  # type: ignore[arg-type]
    else:
        safe_name = args.model.replace("/", "__")
        out_dir = Path(__file__).resolve().parent / "results" / f"w4_{safe_name}"

    samples_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    is_synthetic = args.model in SYNTHETIC_MODELS
    device = torch.device("cpu" if is_synthetic else ("cuda" if torch.cuda.is_available() else "cpu"))

    print(
        f"[SCALEREGIME W4] model={args.model} revision={args.revision} split={args.split} "
        f"n_windows={n_windows} seq_len={args.seq_len} batch_size={args.batch_size} "
        f"branch={args.branch} shared={args.shared_expert_mode} device={device} out_dir={out_dir}",
        flush=True,
    )

    # 1. Load model, tokenizer, and exact LM windows.
    if is_synthetic:
        synth_tok = _SyntheticTokenizer(vocab_size=64)
        lm_bundle = _build_synthetic_windows(
            synth_tok, n_windows=n_windows, seq_len=args.seq_len, split=args.split
        )
        model, tokenizer, model_meta = _build_synthetic_model(
            args.model, check_shared_rs=False, windows_data=lm_bundle
        )
    else:
        model, tokenizer, model_meta = _load_hf_model_and_tokenizer(args.model, args.revision, device)
        mpath_lm = Path(args.manifest_lm) if args.manifest_lm and Path(args.manifest_lm).exists() else None
        lm_bundle = load_lm_windows(
            split=args.split,
            n_windows=n_windows,
            seq_len=args.seq_len,
            tokenizer=tokenizer,
            source="wikitext2",
            manifest_path=mpath_lm,
            save_manifest=False,
        )

    targets: list[LayerTarget] = find_mlp_layers(model)
    n_layers = len(targets)
    bands = _compute_depth_bands(n_layers)
    kinds = sorted({t.kind for t in targets})
    is_moe = any(t.experts is not None for t in targets)
    has_shared = any(t.shared_expert is not None for t in targets)
    is_parallel = any(t.kind == "parallel_dense_moe" for t in targets)

    arch_summary = {
        "n_layers": n_layers,
        "layer_kinds": kinds,
        "is_moe": is_moe,
        "has_shared_expert": has_shared,
        "is_parallel_dense_moe": is_parallel,
        "d_model": targets[0].d_model,
        "d_dense_min": min((t.d_dense for t in targets if t.d_dense is not None), default=None),
        "d_dense_max": max((t.d_dense for t in targets if t.d_dense is not None), default=None),
        "num_experts_l0": targets[0].num_experts,
        "d_exp_l0": targets[0].d_exp,
    }
    print(f"[MODEL] {json.dumps(arch_summary)} bands={bands}", flush=True)

    windows: list[dict[str, Any]] = lm_bundle["windows"]

    # Incremental crash-safe payloads.
    metrics_payload: dict[str, Any] = {
        "spec_id": "SPEC_AMEND_W4",
        "wave": "w4",
        "model": args.model,
        "revision": args.revision,
        "split": args.split,
        "n_windows": len(windows),
        "seq_len": lm_bundle["seq_len"],
        "batch_size": args.batch_size,
        "n_boot": args.n_boot,
        "branch": args.branch,
        "shared_expert_mode": args.shared_expert_mode,
        "mid_rescale_alpha": float(args.mid_rescale_alpha),
        "device": str(device),
        "model_meta": model_meta,
        "arch_summary": arch_summary,
        "depth_bands": bands,
        "corpus": {
            "source": lm_bundle["source"],
            "hf_split": lm_bundle["hf_split"],
            "manifest_sha256": lm_bundle["manifest_sha256"],
            "loaded_from_manifest": lm_bundle["loaded_from_manifest"],
            "total_scored_tokens": lm_bundle["total_scored_tokens"],
            "total_utf8_bytes": lm_bundle["total_utf8_bytes"],
            "mean_bytes_per_token": lm_bundle["mean_bytes_per_token"],
        },
        "arms": {},
        "w4a": {},
        "w4b": {},
    }
    controls_payload: dict[str, Any] = {
        "spec_id": "SPEC_AMEND_W4",
        "wave": "w4",
        "model": args.model,
        "revision": args.revision,
        "arms": {},
        "checks": {},
    }
    progress_payload: dict[str, Any] = {
        "spec_id": "SPEC_AMEND_W4",
        "wave": "w4",
        "model": args.model,
        "status": "RUNNING",
        "started_unix": time.time(),
        "completed_arms": [],
        "n_completed": 0,
    }
    _atomic_write_json(out_dir / "progress.json", progress_payload)

    arms_runtime: dict[str, dict[str, Any]] = {}
    arm_counter = 0

    def _exec(
        arm_name: str,
        cfg: InterventionConfig | None,
        *,
        w4_mode: str | None = None,
        layer_p_map: dict[int, float] | None = None,
        layer_k_keep_map: dict[tuple[int, str], int] | None = None,
        rescale_layers: set[int] | None = None,
        rescale_alpha: float = 1.0,
        record_write_diag: bool = False,
        record_budget_stats: bool = False,
        verify_ortho: bool = False,
    ) -> dict[str, Any]:
        nonlocal arm_counter
        arm_counter += 1
        res = evaluate_w4_arm(
            model=model,
            tokenizer=tokenizer,
            windows=windows,
            batch_size=args.batch_size,
            device=device,
            arm_name=arm_name,
            config=cfg,
            w4_mode=w4_mode,
            layer_p_map=layer_p_map,
            layer_k_keep_map=layer_k_keep_map,
            rescale_layers=rescale_layers,
            rescale_alpha=rescale_alpha,
            record_write_diag=record_write_diag,
            record_budget_stats=record_budget_stats,
            verify_ortho=verify_ortho,
            samples_dir=samples_dir,
        )
        arms_runtime[arm_name] = res
        pub = _strip_private(res)

        base_ref = arms_runtime.get("identity") or arms_runtime.get("unwrapped_base")
        dnll = float(res["nll_nats"] - base_ref["nll_nats"]) if base_ref is not None else 0.0
        pub["dnll_nats_vs_base"] = dnll
        pub["rel_dnll_vs_base"] = (
            dnll / max(float(base_ref["nll_nats"]), 1e-12) if base_ref is not None else 0.0
        )

        metrics_payload["arms"][arm_name] = pub
        if arm_name in ("unwrapped_base", "identity", "rot_within_p0", "native_global_p0.99"):
            controls_payload["arms"][arm_name] = pub

        progress_payload["completed_arms"].append(arm_name)
        progress_payload["n_completed"] = len(progress_payload["completed_arms"])
        progress_payload["last_arm"] = arm_name
        progress_payload["last_updated_unix"] = time.time()

        _atomic_write_json(out_dir / "metrics.json", metrics_payload)
        _atomic_write_json(out_dir / "controls.json", controls_payload)
        _atomic_write_json(out_dir / "progress.json", progress_payload)

        extra_log = ""
        if "write_diag" in res:
            ws = res["write_diag"]["summary"]
            wc = ws.get("mean_write_cos_sim")
            wr = ws.get("mean_write_norm_ratio")
            if wc is not None and wr is not None:
                extra_log += f" w_cos={wc:.4f} w_norm_r={wr:.4f}"
        if "budget_stats" in res:
            bs = res["budget_stats"]
            extra_log += f" kept={bs['kept_neuron_frac']:.6f}"

        print(
            f"[W4 ARM #{arm_counter:02d}] {arm_name} "
            f"elapsed={res['elapsed_sec']:.2f}s vram={res['vram_peak_gb']:.2f}GB "
            f"nll={res['nll_nats']:.6f} bpb={res['bpb']:.6f} dnll={dnll:+.6f}{extra_log}",
            flush=True,
        )
        return res

    # 2. Baseline & gate control arms.
    base_res = _exec("unwrapped_base", None)
    ident_res = _exec(
        "identity",
        InterventionConfig(
            mode="identity",
            p=0.0,
            branch=args.branch,
            shared_expert_mode=args.shared_expert_mode,
            collect_stats=True,
        ),
    )
    rot_p0_res = _exec(
        "rot_within_p0",
        InterventionConfig(
            mode="rot_within",
            p=0.0,
            seed=0,
            branch=args.branch,
            shared_expert_mode=args.shared_expert_mode,
        ),
        verify_ortho=True,
    )
    pos_p99_res = _exec(
        "native_global_p0.99",
        InterventionConfig(
            mode="native_global",
            p=0.99,
            branch=args.branch,
            shared_expert_mode=args.shared_expert_mode,
        ),
    )

    observed_dims: dict[tuple[int, str], int] = ident_res["_observed_dims"]
    if not observed_dims:
        raise RuntimeError("Identity pass failed to observe active layer dimensions")
    metrics_payload["observed_active_dims"] = {
        f"L{l}_{tg}": int(dim) for (l, tg), dim in sorted(observed_dims.items())
    }

    # 3. Experiment W4-A: Angular-vs-Radial Causal Dissection across early / mid / late bands.
    band_order = [b for b in ("early", "mid", "late") if b in bands and bands[b]]
    if not band_order:
        band_order = [b for b, ls in bands.items() if ls]

    for bname in band_order:
        blayers = bands[bname]
        _exec(
            f"band_{bname}_native_p0.90",
            InterventionConfig(
                mode="native_global",
                p=0.90,
                layer_indices=blayers,
                branch=args.branch,
                shared_expert_mode=args.shared_expert_mode,
            ),
            record_write_diag=True,
        )
        _exec(
            f"band_{bname}_rot_within_p0.90",
            InterventionConfig(
                mode="rot_within",
                p=0.90,
                seed=0,
                layer_indices=blayers,
                branch=args.branch,
                shared_expert_mode=args.shared_expert_mode,
            ),
            record_write_diag=True,
        )
        _exec(
            f"band_{bname}_iso_shrink_p0.90",
            InterventionConfig(
                mode="isotropic_shrink_matched",
                p=0.90,
                seed=0,
                layer_indices=blayers,
                branch=args.branch,
                shared_expert_mode=args.shared_expert_mode,
            ),
            record_write_diag=True,
        )
        _exec(
            f"band_{bname}_rescaled_native_p0.90",
            InterventionConfig(
                mode="native_global",
                p=0.90,
                layer_indices=blayers,
                branch=args.branch,
                shared_expert_mode=args.shared_expert_mode,
            ),
            w4_mode="rescaled_native",
            rescale_alpha=1.0,
            record_write_diag=True,
        )

    # 4. Experiment W4-B: Exact Budget-Matched Depth-Adaptive Sparsity at Global 90.0%.
    unif_res = _exec(
        "native_uniform_p0.90",
        InterventionConfig(
            mode="native_global",
            p=0.90,
            branch=args.branch,
            shared_expert_mode=args.shared_expert_mode,
        ),
        record_budget_stats=True,
    )

    w4b_schedules = build_w4b_schedules(
        n_layers=n_layers,
        bands=bands,
        observed_dims=observed_dims,
        target_p=0.90,
    )

    for sched_name in (
        "adaptive_mild_93_84_93",
        "adaptive_strong_95_80_95",
        "adaptive_bell_96_78_96",
        "adaptive_reversed_80_95_80",
        "adaptive_rescaled_strong_95_80_95",
    ):
        spec = w4b_schedules[sched_name]
        _exec(
            sched_name,
            InterventionConfig(
                mode="native_global",
                p=0.90,
                branch=args.branch,
                shared_expert_mode=args.shared_expert_mode,
            ),
            w4_mode=spec["w4_mode"],
            layer_p_map=spec["layer_p_map"],
            layer_k_keep_map=spec["layer_k_keep_map"],
            rescale_layers=spec["rescale_layers"],
            rescale_alpha=float(args.mid_rescale_alpha),
            record_budget_stats=True,
        )

    # 5. Compute all paired 10,000-draw bootstrap contrasts for W4-A and W4-B.
    n_boot = int(args.n_boot)

    w4a_summary: dict[str, Any] = {
        "bands": {},
        "write_diagnostics_by_band": {},
    }
    for bname in band_order:
        nat_r = arms_runtime[f"band_{bname}_native_p0.90"]
        rot_r = arms_runtime[f"band_{bname}_rot_within_p0.90"]
        iso_r = arms_runtime[f"band_{bname}_iso_shrink_p0.90"]
        rsc_r = arms_runtime[f"band_{bname}_rescaled_native_p0.90"]

        b_dict: dict[str, Any] = {
            "layers": bands[bname],
            "native_p0.90": _boot_arm_delta(nat_r, ident_res, f"w4a_{bname}_nat", n_boot=n_boot),
            "rot_within_p0.90": _boot_arm_delta(rot_r, ident_res, f"w4a_{bname}_rot", n_boot=n_boot),
            "iso_shrink_p0.90": _boot_arm_delta(iso_r, ident_res, f"w4a_{bname}_iso", n_boot=n_boot),
            "rescaled_native_p0.90": _boot_arm_delta(rsc_r, ident_res, f"w4a_{bname}_rsc", n_boot=n_boot),
            "BPR_within": _boot_w4a_pair(rot_r, nat_r, ident_res, f"w4a_{bname}_bpr", n_boot=n_boot),
            "iso_vs_native": _boot_w4a_pair(iso_r, nat_r, ident_res, f"w4a_{bname}_iso_vs_nat", n_boot=n_boot),
            "rescaled_vs_native": _boot_w4a_pair(
                rsc_r, nat_r, ident_res, f"w4a_{bname}_rsc_vs_nat", n_boot=n_boot
            ),
            "rot_vs_iso": _boot_w4a_pair(rot_r, iso_r, ident_res, f"w4a_{bname}_rot_vs_iso", n_boot=n_boot),
        }
        w4a_summary["bands"][bname] = b_dict

        w4a_summary["write_diagnostics_by_band"][bname] = {
            "native": nat_r["write_diag"]["summary"],
            "rot_within": rot_r["write_diag"]["summary"],
            "iso_shrink": iso_r["write_diag"]["summary"],
            "rescaled_native": rsc_r["write_diag"]["summary"],
        }

    # Promote exact required headline W4-A keys to top level of `w4a` for easy downstream parsing.
    if "mid" in w4a_summary["bands"]:
        w4a_summary["band_mid_iso_vs_native"] = w4a_summary["bands"]["mid"]["iso_vs_native"]
        w4a_summary["band_mid_rescaled_vs_native"] = w4a_summary["bands"]["mid"]["rescaled_vs_native"]
        w4a_summary["band_mid_BPR_within"] = w4a_summary["bands"]["mid"]["BPR_within"]

    metrics_payload["w4a"] = w4a_summary

    # W4-B contrasts + realized budget parity audit.
    unif_kept_frac = float(unif_res["budget_stats"]["kept_neuron_frac"])
    adaptive_budget_checks: dict[str, dict[str, Any]] = {}
    schedules_pub: dict[str, Any] = {}
    for sched_name, spec in w4b_schedules.items():
        arm_r = arms_runtime[sched_name]
        realized_kf = float(arm_r["budget_stats"]["kept_neuron_frac"])
        diff_kf = abs(realized_kf - unif_kept_frac)
        adaptive_budget_checks[sched_name] = {
            "realized_kept_frac": realized_kf,
            "uniform_kept_frac": unif_kept_frac,
            "kept_neuron_frac_diff": float(diff_kf),
            "realized_kept_mask_neurons": int(arm_r["budget_stats"]["total_kept_mask_neurons"]),
            "uniform_kept_mask_neurons": int(unif_res["budget_stats"]["total_kept_mask_neurons"]),
            "continuous_mean_p": float(spec["continuous_mean_p"]),
            "continuous_p_mean_diff": float(spec["continuous_p_mean_diff"]),
            "band_mean_p": spec["band_mean_p"],
        }
        schedules_pub[sched_name] = {
            "w4_mode": spec["w4_mode"],
            "band_mean_p": spec["band_mean_p"],
            "continuous_mean_p": float(spec["continuous_mean_p"]),
            "continuous_p_mean_diff": float(spec["continuous_p_mean_diff"]),
            "layer_p": [float(spec["layer_p_map"][l]) for l in range(n_layers)],
            "rescale_layers": sorted(spec["rescale_layers"]),
        }

    w4b_summary: dict[str, Any] = {
        "uniform_p0.90": _boot_arm_delta(unif_res, ident_res, "w4b_unif", n_boot=n_boot),
        "rel_dnll_reduction_mild": _boot_w4b_vs_uniform(
            arms_runtime["adaptive_mild_93_84_93"],
            unif_res,
            ident_res,
            "mild",
            n_boot=n_boot,
            direction="reduction",
        ),
        "rel_dnll_reduction_strong": _boot_w4b_vs_uniform(
            arms_runtime["adaptive_strong_95_80_95"],
            unif_res,
            ident_res,
            "strong",
            n_boot=n_boot,
            direction="reduction",
        ),
        "rel_dnll_reduction_bell": _boot_w4b_vs_uniform(
            arms_runtime["adaptive_bell_96_78_96"],
            unif_res,
            ident_res,
            "bell",
            n_boot=n_boot,
            direction="reduction",
        ),
        "rel_dnll_change_reversed": _boot_w4b_vs_uniform(
            arms_runtime["adaptive_reversed_80_95_80"],
            unif_res,
            ident_res,
            "reversed",
            n_boot=n_boot,
            direction="change",
        ),
        "rel_dnll_reduction_rescaled_strong": _boot_w4b_vs_uniform(
            arms_runtime["adaptive_rescaled_strong_95_80_95"],
            unif_res,
            ident_res,
            "rescaled_strong",
            n_boot=n_boot,
            direction="reduction",
        ),
        "rescaled_strong_vs_strong": {
            "dnll_diff_nats": float(
                arms_runtime["adaptive_rescaled_strong_95_80_95"]["nll_nats"]
                - arms_runtime["adaptive_strong_95_80_95"]["nll_nats"]
            ),
            "window_boot": paired_bootstrap_ci(
                arms_runtime["adaptive_rescaled_strong_95_80_95"]["_win_mean_nll"],
                arms_runtime["adaptive_strong_95_80_95"]["_win_mean_nll"],
                stat_fn=np.mean,
                n_boot=n_boot,
                seed=sha256_seed("w4b_rsc_vs_strong"),
            ),
        },
        "budget_parity": {
            "uniform_kept_frac": unif_kept_frac,
            "max_kept_neuron_frac_diff": max(
                float(v["kept_neuron_frac_diff"]) for v in adaptive_budget_checks.values()
            ),
            "max_continuous_p_mean_diff": max(
                float(v["continuous_p_mean_diff"]) for v in adaptive_budget_checks.values()
            ),
            "per_arm": adaptive_budget_checks,
        },
        "schedules": schedules_pub,
    }
    metrics_payload["w4b"] = w4b_summary
    controls_payload["checks"]["w4b_budget_parity"] = w4b_summary["budget_parity"]

    # 6. Evaluate all validity gates via lib/gates.py + G_BUDGET_W4B.
    gate_results: dict[str, GateResult] = {}

    gate_results["G_IDENT"] = gate_ident(
        nll_base=base_res["nll_nats"],
        nll_ident=ident_res["nll_nats"],
        max_abs_diff=(5e-4 if (not is_synthetic and is_moe) else 1e-5),
    )

    dnll_p99 = float(pos_p99_res["nll_nats"] - ident_res["nll_nats"])
    gate_results["G_POS_I1"] = gate_pos_i1(
        nll_base=ident_res["nll_nats"],
        dnll_p99=dnll_p99,
        dnll_p99_low=(0.25 if has_shared else 0.50),
    )

    ortho_err = float(rot_p0_res.get("ortho_check", {}).get("max_rel_err", float("nan")))
    dnll_rot_p0 = float(rot_p0_res["nll_nats"] - ident_res["nll_nats"])
    gate_results["G_ORTHO"] = gate_ortho(
        ortho_err=ortho_err,
        dnll_rot_p0=dnll_rot_p0,
        tol=1e-5,
        dnll_tol=1e-5 if is_synthetic else 2e-3,
    )

    gate_results["G_BUDGET_W4B"] = gate_budget_w4b(
        uniform_kept_frac=unif_kept_frac,
        adaptive_budget_checks=adaptive_budget_checks,
        max_kept_frac_diff=1e-4,
        max_cont_p_diff=1e-6,
    )

    sample_paths = [r["sample_path"] for r in arms_runtime.values() if r.get("sample_path")]
    required_arms = list(arms_runtime.keys())
    gate_results["G_SAMPLES"] = gate_samples(
        sample_paths=sample_paths,
        required_arms=required_arms,
        max_nll=200.0,
    )

    verdict_payload = compute_verdict(gate_results, required_gates=list(gate_results.keys()))
    verdict_payload["spec_id"] = "SPEC_AMEND_W4"
    verdict_payload["wave"] = "w4"
    verdict_payload["model"] = args.model
    verdict_payload["revision"] = args.revision
    verdict_payload["total_elapsed_sec"] = float(time.perf_counter() - run_t0)

    controls_payload["gates"] = verdict_payload["gates"]
    metrics_payload["total_elapsed_sec"] = verdict_payload["total_elapsed_sec"]
    metrics_payload["verdict"] = verdict_payload["verdict"]
    progress_payload["status"] = "DONE" if verdict_payload["verdict"] == "PASS" else "VOID"
    progress_payload["finished_unix"] = time.time()
    progress_payload["total_elapsed_sec"] = verdict_payload["total_elapsed_sec"]

    _atomic_write_json(out_dir / "metrics.json", metrics_payload)
    _atomic_write_json(out_dir / "controls.json", controls_payload)
    _atomic_write_json(out_dir / "verdict.json", verdict_payload)
    _atomic_write_json(out_dir / "progress.json", progress_payload)

    print(
        f"[W4 VERDICT] {verdict_payload['verdict']} passed={verdict_payload['passed_gates']} "
        f"failed={verdict_payload['failed_gates']} "
        f"max_budget_diff={w4b_summary['budget_parity']['max_kept_neuron_frac_diff']:.2e} "
        f"elapsed={verdict_payload['total_elapsed_sec']:.2f}s",
        flush=True,
    )
    return 0 if verdict_payload["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
