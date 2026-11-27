"""Experiment E2_BOOTSTRAP_SPLIT — 2x2 Round-Trip Donor-Key vs Recipient-Key Graft Diagnostic.

Cleanly separates Procrustes rank-deficiency from the Entity-Key Bootstrap Paradox and
Downstream Value-Readout bottleneck in <= 3 min on 1 GPU (zero Donor reload when Phase 0
`donor_phase0.npz` already contains `h_mid_subj_L{l_A*}`).

Step A (< 5 sec pure fp32 tensor math on cached h_mid matrices + donor_full_mlp_cache.pt):
  - Fits BOTH rank-deficient R_312 (312 stratified POOL_FIT rows) and full-rank R_full
    (all POOL_FIT rows, up to --max-fit-full) on pre-MLP `h_mid` states.
  - Computes for TEST_BOTH_KNOWN vs TEST_TRULY_ABSENT (overall, S1 vs S2, ans_seen vs ans_unseen):
      1. Pulled-back key cosine:
           kappa_key(s) = cos(s_pull * R^T (x_B(s) - mu_B), x_A(s) - mu_A)
      2. Donor S(i) top-k SwiGLU gate firing recall & activation cosine:
           eta_gate(s) = <delta a_S(x_hat_A), delta a_S(x_A)> / ||delta a_S(x_A)||_2^2
           cos_act(s)  = cos(a_S(x_hat_A), a_S(x_A))

Step B (~2.5 min GPU, 1 recipient model via PrefixForkCache at l_B* on TEST_TRULY_ABSENT T1):
  - Arm K0 (`pure_graft_R312`):        native_topk_jlens fed live x_B(s) through R_312.
  - Arm K1 (`pure_graft_Rfull`):       native_topk_jlens fed live x_B(s) through R_full.
  - Arm K2 (`roundtrip_key_fed_graft`): Identical sparse grafted weights
      s_push * R_full * W_down^A[:, S(i)] added to B's unmodified residual stream
      x_B + MLP_B(x_B), EXCEPT at t_subj Donor A's grafted SwiGLU gate is fed the
      Procrustes round-tripped Donor key:
        x_hat_A^{proj}(s) = mu_A + s_pull * s_push * R_full^T R_full (x_A(s) - mu_A).
  - Arm K3 (`h_mid_key_swap_only`):    Exact pre_mlp residual swap at t_subj:
        x_B^{(l_B*)}(t_subj) <- mu_B + s_push * R_full (x_A(s) - mu_A)
      (updates BOTH pre_mlp_norm input AND residual branch so h_out = x_patched + MLP_B(x_patched))
      with ZERO grafted MLP weights.

Exact Falsification Readout (paired cluster-bootstrap CIs):
  - K1 - K0: pure Procrustes rank-deficiency loss
  - K2 - K1: pure Entity-Key Bootstrap loss at fixed R_full and sparse S(i)
  - K2 - K3: sparse MLP write value-readout gain vs h_mid key-swap
  - K2(S1) vs K2(S2): downstream value-readout gap when gate firing is restored

Usage:
  python3 -O -m studies.keygraft.run_bootstrap_split --dryrun-synthetic
  python3 -O -m studies.keygraft.run_bootstrap_split \\
      --phase0-dir results/keygraft/llama31_8b__qwen25_7b/phase0 \\
      --phase2-dir results/keygraft/llama31_8b__qwen25_7b/phase2 \\
      --recipient Qwen/Qwen2.5-7B \\
      --out-dir results/keygraft/llama31_8b__qwen25_7b/bootstrap_split
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import (
    ProcrustesMap,
    compute_out_of_span_energy,
    fit_procrustes,
)
from studies.keygraft.lib.attrib import (
    bundle_slice_to_donor_slice,
    load_donor_graft_bundle,
)
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_write_json,
    load_npz,
    load_torch,
)
from studies.keygraft.lib.data import (
    FactRecord,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    grade_top1_match,
    locate_subject_last_token,
    normalize_text_nfkc,
    write_jsonl_strict,
)
from studies.keygraft.lib.fork_engine import (
    PrefixForkCache,
    capture_prefix_inputs,
    run_from_layer,
)
from studies.keygraft.lib.hooks import (
    DonorSlice,
    MultiLayerGraftSchedule,
    ParallelDonorGraft,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import paired_bootstrap_ci
from studies.keygraft.run_phase2 import (
    _build_graft_schedule_hooks,
    _build_synthetic_environment,
    _extract_residual_matrix,
    _free_gpu_memory,
    _load_hf_model_and_tokenizer,
    _load_phase0_artifacts,
    _PositionSafeScheduleContext,
    _resolve_device,
    _score_fact_with_graft_or_base,
    _stratified_shuffle_cap,
    run_pass1_donor_export,
)

# Exact Karkada et al. (arXiv:2602.15029) Spectral-Symmetry taxonomy from analyze.py
SPECTRAL_S1_RELATIONS: frozenset[str] = frozenset(
    {
        "capital",
        "capital of",
        "country",
        "place of birth",
        "color",
        "sport",
        "religion",
        "occupation",
        "genre",
    }
)
SPECTRAL_S2_RELATIONS: frozenset[str] = frozenset(
    {
        "author",
        "director",
        "composer",
        "producer",
        "screenwriter",
        "father",
        "mother",
    }
)


def _spectral_class(relation: str) -> str:
    if relation in SPECTRAL_S1_RELATIONS:
        return "S1"
    if relation in SPECTRAL_S2_RELATIONS:
        return "S2"
    return "OTHER"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Arm K2 (Surgical Bootstrap Bypass) & Arm K3 (Exact pre_mlp Key-Swap Hook)
# ---------------------------------------------------------------------------


class RoundTripKeyFedParallelGraft(ParallelDonorGraft):
    """Arm K2 (`roundtrip_key_fed_graft`): Surgical Bootstrap Bypass.

    Uses the EXACT same sparse grafted weights `s_push * R_full @ W_down^A[:, S(i)]`
    and adds Delta_x_B to B's unmodified residual stream `x_B + MLP_B(x_B)`, EXCEPT
    at token position `subj_pos`, Donor A's grafted SwiGLU gate is fed the Procrustes
    round-tripped Donor key:
        x_hat_A^{proj}(s) = mu_A + s_pull * s_push * R_full^T R_full (x_A(s) - mu_A).

    All off-subject positions t != subj_pos pull back recipient B's live residual stream
    x_B(t) identically to Arm K1 (`pure_graft_Rfull`).
    """

    def __init__(
        self,
        donor_slice: DonorSlice,
        *,
        k: int,
        selected_indices: torch.Tensor | Sequence[int],
        x_hat_A_proj: torch.Tensor,
        subj_pos: int,
        alpha: float = 1.0,
        all_pos: bool = True,
        delta_centered: bool = False,
    ) -> None:
        super().__init__(
            donor_slice=donor_slice,
            arm="native_topk_jlens",
            k=k,
            selected_indices=selected_indices,
            alpha=alpha,
            all_pos=all_pos,
            delta_centered=delta_centered,
        )
        x_proj = x_hat_A_proj.detach().float().reshape(-1)
        if x_proj.shape != (self.d_model_A,):
            raise ValueError(
                f"x_hat_A_proj shape {tuple(x_proj.shape)} != (d_model_A={self.d_model_A},)"
            )
        self.register_buffer("x_hat_A_proj", x_proj)
        self.subj_pos = int(subj_pos)
        self._rt_prefill_applied = False

    def reset(self) -> None:
        super().reset()
        self._rt_prefill_applied = False

    def forward(self, x_B: torch.Tensor) -> torch.Tensor:
        x_fp32 = x_B.float()
        dev = x_fp32.device
        if self.R.device != dev:
            self.to(dev)

        # 1. Standard pullback for all tokens (identical to Arm K1)
        x_hat_A = self.mu_A + self.s_pull * F.linear(x_fp32 - self.mu_B, self.R.transpose(0, 1))

        # 2. Surgical Bootstrap Bypass strictly at t_subj (KV-cache safe on seq_len == 1 decode)
        if x_hat_A.ndim == 3:
            seq_len = int(x_hat_A.shape[1])
            is_kv_decode = (seq_len == 1) and self._rt_prefill_applied
            if not is_kv_decode:
                p = self.subj_pos if self.subj_pos >= 0 else seq_len + self.subj_pos
                if not (0 <= p < seq_len):
                    raise IndexError(
                        f"RoundTripKeyFedParallelGraft subj_pos={self.subj_pos} (resolved {p}) "
                        f"out of range for seq_len={seq_len}"
                    )
                x_hat_A = x_hat_A.clone()
                x_hat_A[:, p, :] = self.x_hat_A_proj.unsqueeze(0).expand(x_hat_A.shape[0], -1)
                self._rt_prefill_applied = True
        elif x_hat_A.ndim == 2:
            seq_len = int(x_hat_A.shape[0])
            p = self.subj_pos if self.subj_pos >= 0 else seq_len + self.subj_pos
            if not (0 <= p < seq_len):
                raise IndexError(
                    f"RoundTripKeyFedParallelGraft subj_pos={self.subj_pos} (resolved {p}) "
                    f"out of range for seq_len={seq_len}"
                )
            x_hat_A = x_hat_A.clone()
            x_hat_A[p, :] = self.x_hat_A_proj

        # 3. Exact donor frozen pre-MLP RMSNorm + SwiGLU + sparse W_down_tilde (identical to K1)
        u_A = apply_rmsnorm_fp32(x_hat_A, self.norm_weight, self.norm_eps)
        gate = F.linear(u_A, self.W_gate)
        up = F.linear(u_A, self.W_up)
        a = apply_activation_fp32(gate, self.act_name) * up
        if self.delta_centered and self.a_null_sub is not None:
            a = a - self.a_null_sub

        if self.post_ffn_norm_weight is not None:
            delta_x = self._apply_donor_post_ffn_norm_with_full_rms(
                F.linear(a, self.W_down_donor), u_A
            )
        else:
            delta_x = F.linear(a, self.W_down_tilde)

        if self.alpha != 1.0:
            delta_x = delta_x * self.alpha
        if self.record_write_norms:
            self.last_write_norms = torch.linalg.norm(delta_x, dim=-1).detach().cpu()
        return delta_x


class PreMlpResidualKeySwapHook:
    """Arm K3 (`h_mid_key_swap_only`): Exact `pre_mlp` residual stream swap at layer `l_B`.

    Patches BOTH the input to `pre_mlp_norm` AND the layer's residual bypass at `[b, subj_pos]`
    so that the layer output is EXACTLY:
        h_out(t_subj) = x_patched + MLP_B(x_patched)
    with ZERO grafted MLP weights! (KV-cache safe during `generate()`.)
    """

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layer_idx: int,
        x_patched_B: torch.Tensor,
        subj_pos: int,
    ) -> None:
        self.adapter = (
            model_or_adapter
            if isinstance(model_or_adapter, ModelAdapter)
            else inspect_model(model_or_adapter, warn_on_post_norm=False)
        )
        self.layer_idx = int(layer_idx)
        self.spec = self.adapter.get_layer(self.layer_idx)
        x_p = x_patched_B.detach().float().reshape(-1)
        if x_p.shape != (self.spec.d_model,):
            raise ValueError(f"x_patched_B shape {tuple(x_p.shape)} != ({self.spec.d_model},)")
        self.x_patched_B = x_p
        self.subj_pos = int(subj_pos)
        self._handles: list[Any] = []
        self._pending_delta: torch.Tensor | None = None
        self._pending_pos: int | None = None
        self._prefill_applied = False

    def reset(self) -> None:
        self._pending_delta = None
        self._pending_pos = None
        self._prefill_applied = False

    def build_layer_hooks(self) -> list[tuple[nn.Module, Any, str]]:
        """Return fork_engine.run_from_layer compatible `(module, fn, kind)` tuples."""
        pre_mod = self.spec.pre_mlp_norm if self.spec.pre_mlp_norm is not None else self.spec.mlp_block

        def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if not args or not isinstance(args[0], torch.Tensor):
                return args
            hs = args[0]
            if hs.ndim != 3:
                return args
            seq_len = int(hs.shape[1])
            if seq_len == 1 and self._prefill_applied:
                self._pending_delta = None
                self._pending_pos = None
                return args
            p = self.subj_pos if self.subj_pos >= 0 else seq_len + self.subj_pos
            if not (0 <= p < seq_len):
                self._pending_delta = None
                self._pending_pos = None
                raise IndexError(
                    f"PreMlpResidualKeySwapHook subj_pos={self.subj_pos} (resolved {p}) "
                    f"out of range for seq_len={seq_len}"
                )

            x_p_dev = self.x_patched_B.to(device=hs.device, dtype=torch.float32)
            hs_fp32 = hs.float().clone()
            orig_slice = hs_fp32[:, p, :]  # [B, d_B]
            patched_slice = x_p_dev.unsqueeze(0).expand_as(orig_slice)
            # Save exact delta so layer post-hook updates the residual branch too!
            self._pending_delta = patched_slice - orig_slice
            self._pending_pos = p
            hs_fp32[:, p, :] = patched_slice
            self._prefill_applied = True
            return (hs_fp32.to(hs.dtype), *args[1:])

        def _post_layer(mod: nn.Module, inp: Any, out: Any) -> Any:
            if self._pending_delta is None or self._pending_pos is None:
                return out
            delta = self._pending_delta
            p = self._pending_pos
            self._pending_delta = None
            self._pending_pos = None

            base_out = out[0] if isinstance(out, tuple) else out
            out_fp32 = base_out.float().clone()
            out_fp32[:, p, :] = out_fp32[:, p, :] + delta.to(device=out_fp32.device)
            new_out = out_fp32.to(base_out.dtype)
            return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

        return [
            (pre_mod, _pre_mlp, "forward_pre"),
            (self.spec.layer, _post_layer, "forward"),
        ]

    def attach(self) -> "PreMlpResidualKeySwapHook":
        if self._handles:
            raise RuntimeError("PreMlpResidualKeySwapHook already attached")
        self.reset()
        for mod, fn, kind in self.build_layer_hooks():
            if kind == "forward_pre":
                self._handles.append(mod.register_forward_pre_hook(fn))
            else:
                self._handles.append(mod.register_forward_hook(fn))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_delta = None
        self._pending_pos = None

    def __enter__(self) -> "PreMlpResidualKeySwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


@torch.no_grad()
def _score_fact_with_pre_mlp_swap(
    model: nn.Module,
    tokenizer: Any,
    fact: FactRecord,
    *,
    template: str,
    device: torch.device,
    pre_mlp_swap: PreMlpResidualKeySwapHook,
    prefix_cache: PrefixForkCache | None = None,
    start_layer: int | None = None,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Evaluate ONE fact under Arm K3 (`PreMlpResidualKeySwapHook`) with PrefixForkCache + 8-tok decode."""
    prompt, _ = fact.get_prompt_and_span(template)
    p_ids, a_ids = compute_teacher_forced_answer_ids(tokenizer, prompt, fact.obj)
    p_len = len(p_ids)
    a_len = len(a_ids)

    pre_mlp_swap.reset()
    if prefix_cache is not None and start_layer is not None:
        logits_last = run_from_layer(
            model,
            prefix_cache,
            start_layer=start_layer,
            layer_hooks=pre_mlp_swap.build_layer_hooks(),
            logits_to_keep=1,
            cast_logits_fp32=True,
        )
        first_logits = logits_last[0, 0]
    else:
        inp_p = torch.tensor([p_ids], dtype=torch.long, device=device)
        with pre_mlp_swap:
            out = model(input_ids=inp_p)
        raw = out.logits if hasattr(out, "logits") else out[0]
        first_logits = raw[0, -1].float()

    top1_id = int(torch.argmax(first_logits).item())
    gen_ids = [top1_id]

    if max_new_tokens > 1:
        cur_ids = list(p_ids) + [top1_id]
        for _ in range(max_new_tokens - 1):
            inp_c = torch.tensor([cur_ids], dtype=torch.long, device=device)
            with pre_mlp_swap:
                out_c = model(input_ids=inp_c)
            raw_c = out_c.logits if hasattr(out_c, "logits") else out_c[0]
            nxt = int(torch.argmax(raw_c[0, -1].float()).item())
            gen_ids.append(nxt)
            cur_ids.append(nxt)

    if a_len == 1:
        lp1 = F.log_softmax(first_logits, dim=-1)
        logp_sum = float(lp1[a_ids[0]].item())
        logp_norm = logp_sum
    else:
        full_seq = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        with pre_mlp_swap:
            out_tf = model(input_ids=full_seq)
        raw_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
        pred_logits = raw_tf[0, p_len - 1 : p_len + a_len - 1, :].float()
        lp = F.log_softmax(pred_logits, dim=-1)
        tgt = torch.tensor(a_ids, dtype=torch.long, device=device)
        logp_sum = float(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
        logp_norm = logp_sum / float(a_len)

    gen_text = (
        tokenizer.decode(gen_ids, skip_special_tokens=True)
        if hasattr(tokenizer, "decode")
        else " ".join(map(str, gen_ids))
    )
    acc_top1 = grade_top1_match(tokenizer, top1_id, prompt, fact.possible_answers)
    acc_multi = grade_multi_match(gen_text, fact.possible_answers)
    return {
        "fact_id": fact.fact_id,
        "acc_top1": bool(acc_top1),
        "acc_multi": bool(acc_multi),
        "logp_sum": float(logp_sum),
        "logp_norm": float(logp_norm),
        "n_target_tokens": int(a_len),
        "top1_token_id": top1_id,
        "generated_text": gen_text,
        "generated_token_ids": gen_ids,
    }


# ---------------------------------------------------------------------------
# Step A: Pure fp32 Tensor Math Diagnostics (< 5 sec)
# ---------------------------------------------------------------------------


def _cosine_1d(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-12) -> float:
    nu = float(torch.linalg.norm(u).item())
    nv = float(torch.linalg.norm(v).item())
    if nu <= eps or nv <= eps:
        return 0.0
    return float(torch.dot(u, v).item() / (nu * nv))


def _donor_swiglu_fp32(
    x_A: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    act_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (u_A_normed, a_swiglu) in fp32 for batch [N, d_A]."""
    u_A = apply_rmsnorm_fp32(x_A, norm_weight, norm_eps)
    gate = F.linear(u_A, W_gate)
    up = F.linear(u_A, W_up)
    a = apply_activation_fp32(gate, act_name) * up
    return u_A, a


def _summarize_step_a_group(
    metrics_rows: Sequence[dict[str, Any]],
    metric_keys: Sequence[str],
) -> dict[str, Any]:
    def _agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(sub)}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub if r.get(mk) is not None and math.isfinite(float(r[mk]))]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                out[mk] = {
                    "mean": float(arr.mean()),
                    "median": float(np.median(arr)),
                    "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                }
            else:
                out[mk] = None
        return out

    return {
        "overall": _agg(metrics_rows),
        "S1": _agg([r for r in metrics_rows if r["spectral_class"] == "S1"]),
        "S2": _agg([r for r in metrics_rows if r["spectral_class"] == "S2"]),
        "ans_seen_in_fit": _agg([r for r in metrics_rows if r["ans_seen_in_fit"]]),
        "ans_unseen_in_fit": _agg([r for r in metrics_rows if not r["ans_seen_in_fit"]]),
    }


@torch.no_grad()
def run_step_a_diagnostics(
    *,
    facts_known: Sequence[FactRecord],
    facts_absent: Sequence[FactRecord],
    x_A_312: torch.Tensor,
    x_B_312: torch.Tensor,
    x_A_full: torch.Tensor,
    x_B_full: torch.Tensor,
    x_A_known: torch.Tensor,
    x_B_known: torch.Tensor,
    x_A_absent: torch.Tensor,
    x_B_absent: torch.Tensor,
    pm_312: ProcrustesMap,
    pm_full: ProcrustesMap,
    full_slice_dict: dict[str, Any],
    per_fact_selections: Mapping[str, Any],
    l_A: int,
    k: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact Step A pulled-back key cosine and Donor S(i) SwiGLU gate recall in fp32."""
    t0 = time.perf_counter()
    norm_w = full_slice_dict["norm_weight"].detach().float().cpu()
    norm_eps = float(full_slice_dict["norm_eps"])
    W_gate = full_slice_dict["W_gate"].detach().float().cpu()
    W_up = full_slice_dict["W_up"].detach().float().cpu()
    W_down = full_slice_dict["W_down"].detach().float().cpu()
    act_name = str(full_slice_dict.get("act_name", "silu"))
    d_act = int(W_gate.shape[0])
    k_eff = min(int(k), d_act)
    w_col_norms = torch.linalg.norm(W_down, dim=0)  # [d_act]
    a_null = (
        full_slice_dict["a_null_mean"].detach().float().cpu()
        if full_slice_dict.get("a_null_mean") is not None
        else torch.zeros(d_act, dtype=torch.float32)
    )

    def _pullback_and_roundtrip(
        x_A: torch.Tensor, x_B: torch.Tensor, pm: ProcrustesMap
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        R = pm.R.detach().float().cpu()
        mu_A = pm.mu_A.detach().float().cpu()
        mu_B = pm.mu_B.detach().float().cpu()
        dx_A = x_A.float().cpu() - mu_A.unsqueeze(0)  # [N, d_A]
        dx_B = x_B.float().cpu() - mu_B.unsqueeze(0)  # [N, d_B]
        # Pulled-back centered key: s_pull * R^T (x_B - mu_B)
        dx_A_hat = float(pm.s_pull) * (dx_B @ R)  # [N, d_A]
        x_A_hat = mu_A.unsqueeze(0) + dx_A_hat
        # Round-tripped donor key: mu_A + s_pull * s_push * R^T R (x_A - mu_A)
        dx_A_rt = float(pm.s_pull * pm.s_push) * ((dx_A @ R.T) @ R)
        x_A_rt = mu_A.unsqueeze(0) + dx_A_rt
        return dx_A, dx_A_hat, x_A_hat, x_A_rt

    def _eval_split(
        facts: Sequence[FactRecord],
        x_A: torch.Tensor,
        x_B: torch.Tensor,
        has_jlens: bool,
    ) -> list[dict[str, Any]]:
        if len(facts) == 0:
            return []
        u_A_true, a_true = _donor_swiglu_fp32(x_A.float().cpu(), norm_w, norm_eps, W_gate, W_up, act_name)
        da_true = a_true - a_null.unsqueeze(0)  # [N, d_act]

        per_map_cache: dict[str, dict[str, torch.Tensor]] = {}
        for tag, pm in (("R312", pm_312), ("Rfull", pm_full)):
            dx_A, dx_A_hat, x_A_hat, x_A_rt = _pullback_and_roundtrip(x_A, x_B, pm)
            u_A_hat, a_hat = _donor_swiglu_fp32(x_A_hat, norm_w, norm_eps, W_gate, W_up, act_name)
            u_A_rt, a_rt = _donor_swiglu_fp32(x_A_rt, norm_w, norm_eps, W_gate, W_up, act_name)
            per_map_cache[tag] = {
                "dx_A": dx_A,
                "dx_A_hat": dx_A_hat,
                "dx_A_rt": x_A_rt - pm.mu_A.detach().float().cpu().unsqueeze(0),
                "u_A_hat": u_A_hat,
                "a_hat": a_hat,
                "da_hat": a_hat - a_null.unsqueeze(0),
                "a_rt": a_rt,
                "da_rt": a_rt - a_null.unsqueeze(0),
            }

        rows: list[dict[str, Any]] = []
        for i, f in enumerate(facts):
            # Active top-k write-norm neurons (available for BOTH known & absent!)
            act_scores = da_true[i].abs() * w_col_norms
            s_act = torch.topk(act_scores, k=k_eff, largest=True).indices
            s_jlens: torch.Tensor | None = None
            if has_jlens and f.fact_id in per_fact_selections and l_A in per_fact_selections[f.fact_id]:
                s_jlens = per_fact_selections[f.fact_id][l_A]["topk_jlens"][:k_eff].long().cpu()

            row: dict[str, Any] = {
                "fact_id": f.fact_id,
                "relation": f.relation,
                "relation_type": f.relation_type,
                "spectral_class": _spectral_class(f.relation),
                "ans_seen_in_fit": bool(f.ans_seen_in_fit),
            }

            for tag in ("R312", "Rfull"):
                c = per_map_cache[tag]
                row[f"kappa_key_{tag}"] = _cosine_1d(c["dx_A_hat"][i], c["dx_A"][i])
                row[f"kappa_norm_{tag}"] = _cosine_1d(c["u_A_hat"][i], u_A_true[i])
                row[f"kappa_rt_{tag}"] = _cosine_1d(c["dx_A_rt"][i], c["dx_A"][i])

                # Full-layer gate recall & activation cosine
                denom_all = max(float((da_true[i] ** 2).sum().item()), 1e-12)
                row[f"eta_gate_all_{tag}"] = float(torch.dot(c["da_hat"][i], da_true[i]).item() / denom_all)
                row[f"cos_act_all_{tag}"] = _cosine_1d(c["a_hat"][i], a_true[i])

                # Top-k active write-norm subset S_act
                dt_act = da_true[i].index_select(0, s_act)
                dh_act = c["da_hat"][i].index_select(0, s_act)
                denom_act = max(float((dt_act ** 2).sum().item()), 1e-12)
                row[f"eta_gate_act_{tag}"] = float(torch.dot(dh_act, dt_act).item() / denom_act)
                row[f"cos_act_act_{tag}"] = _cosine_1d(
                    c["a_hat"][i].index_select(0, s_act), a_true[i].index_select(0, s_act)
                )

                # Top-k J-lens subset S_jlens (primary for TEST_TRULY_ABSENT!)
                if s_jlens is not None:
                    dt_j = da_true[i].index_select(0, s_jlens)
                    dh_j = c["da_hat"][i].index_select(0, s_jlens)
                    drt_j = c["da_rt"][i].index_select(0, s_jlens)
                    denom_j = max(float((dt_j ** 2).sum().item()), 1e-12)
                    row[f"eta_gate_jlens_{tag}"] = float(torch.dot(dh_j, dt_j).item() / denom_j)
                    row[f"eta_gate_rt_jlens_{tag}"] = float(torch.dot(drt_j, dt_j).item() / denom_j)
                    row[f"cos_act_jlens_{tag}"] = _cosine_1d(
                        c["a_hat"][i].index_select(0, s_jlens), a_true[i].index_select(0, s_jlens)
                    )
                    row[f"cos_dact_jlens_{tag}"] = _cosine_1d(dh_j, dt_j)
                    row[f"cos_act_rt_jlens_{tag}"] = _cosine_1d(
                        c["a_rt"][i].index_select(0, s_jlens), a_true[i].index_select(0, s_jlens)
                    )
                else:
                    row[f"eta_gate_jlens_{tag}"] = None
                    row[f"eta_gate_rt_jlens_{tag}"] = None
                    row[f"cos_act_jlens_{tag}"] = None
                    row[f"cos_dact_jlens_{tag}"] = None
                    row[f"cos_act_rt_jlens_{tag}"] = None

            rows.append(row)
        return rows

    known_rows = _eval_split(facts_known, x_A_known, x_B_known, has_jlens=False)
    absent_rows = _eval_split(facts_absent, x_A_absent, x_B_absent, has_jlens=True)

    oos_312_known_B = compute_out_of_span_energy(x_B_known, x_B_312, mu_train=pm_312.mu_B) if len(facts_known) >= 2 else None
    oos_312_absent_B = compute_out_of_span_energy(x_B_absent, x_B_312, mu_train=pm_312.mu_B) if len(facts_absent) >= 2 else None
    oos_full_known_B = compute_out_of_span_energy(x_B_known, x_B_full, mu_train=pm_full.mu_B) if len(facts_known) >= 2 else None
    oos_full_absent_B = compute_out_of_span_energy(x_B_absent, x_B_full, mu_train=pm_full.mu_B) if len(facts_absent) >= 2 else None
    oos_312_absent_A = compute_out_of_span_energy(x_A_absent, x_A_312, mu_train=pm_312.mu_A) if len(facts_absent) >= 2 else None
    oos_full_absent_A = compute_out_of_span_energy(x_A_absent, x_A_full, mu_train=pm_full.mu_A) if len(facts_absent) >= 2 else None

    known_keys = [
        "kappa_key_R312", "kappa_key_Rfull",
        "kappa_norm_R312", "kappa_norm_Rfull",
        "kappa_rt_R312", "kappa_rt_Rfull",
        "eta_gate_act_R312", "eta_gate_act_Rfull",
        "cos_act_act_R312", "cos_act_act_Rfull",
        "eta_gate_all_R312", "eta_gate_all_Rfull",
        "cos_act_all_R312", "cos_act_all_Rfull",
    ]
    absent_keys = known_keys + [
        "eta_gate_jlens_R312", "eta_gate_jlens_Rfull",
        "eta_gate_rt_jlens_R312", "eta_gate_rt_jlens_Rfull",
        "cos_act_jlens_R312", "cos_act_jlens_Rfull",
        "cos_dact_jlens_R312", "cos_dact_jlens_Rfull",
        "cos_act_rt_jlens_R312", "cos_act_rt_jlens_Rfull",
    ]

    summary_a = {
        "k": k_eff,
        "l_A": int(l_A),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "procrustes": {
            "R_312": {
                "n_train": int(pm_312.n_train),
                "train_span_rank": int(pm_312.rank),
                "s_pk": float(pm_312.s_pk),
                "s_pull": float(pm_312.s_pull),
                "s_push": float(pm_312.s_push),
                "out_of_span_known_B": oos_312_known_B,
                "out_of_span_absent_B": oos_312_absent_B,
                "out_of_span_absent_A": oos_312_absent_A,
            },
            "R_full": {
                "n_train": int(pm_full.n_train),
                "train_span_rank": int(pm_full.rank),
                "s_pk": float(pm_full.s_pk),
                "s_pull": float(pm_full.s_pull),
                "s_push": float(pm_full.s_push),
                "out_of_span_known_B": oos_full_known_B,
                "out_of_span_absent_B": oos_full_absent_B,
                "out_of_span_absent_A": oos_full_absent_A,
            },
        },
        "known": _summarize_step_a_group(known_rows, known_keys),
        "absent": _summarize_step_a_group(absent_rows, absent_keys),
    }

    npz_a: dict[str, np.ndarray] = {
        "absent_fact_ids": np.asarray([r["fact_id"] for r in absent_rows], dtype=str),
        "absent_spectral_class": np.asarray([r["spectral_class"] for r in absent_rows], dtype=str),
        "absent_ans_seen": np.asarray([int(r["ans_seen_in_fit"]) for r in absent_rows], dtype=np.int8),
        "known_fact_ids": np.asarray([r["fact_id"] for r in known_rows], dtype=str),
        "known_spectral_class": np.asarray([r["spectral_class"] for r in known_rows], dtype=str),
    }
    for mk in absent_keys:
        npz_a[f"absent_{mk}"] = np.asarray(
            [np.nan if r[mk] is None else float(r[mk]) for r in absent_rows], dtype=np.float32
        )
    for mk in known_keys:
        npz_a[f"known_{mk}"] = np.asarray(
            [np.nan if r[mk] is None else float(r[mk]) for r in known_rows], dtype=np.float32
        )
    return summary_a, npz_a


# ---------------------------------------------------------------------------
# Step B: 4-Arm Counterfactual Evaluation + Paired Cluster Bootstrap CIs
# ---------------------------------------------------------------------------


def _summarize_arm_metrics(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    def _agg(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "acc_multi": None, "acc_top1": None, "delta_logp": None, "mean_logp": None}
        am = np.asarray([int(r["acc_multi"]) for r in sub], dtype=np.float64)
        at = np.asarray([int(r["acc_top1"]) for r in sub], dtype=np.float64)
        dlp = np.asarray([float(r["delta_logp"]) for r in sub], dtype=np.float64)
        lp = np.asarray([float(r["logp_norm"]) for r in sub], dtype=np.float64)
        return {
            "n": len(sub),
            "acc_multi": float(am.mean()),
            "acc_top1": float(at.mean()),
            "delta_logp": float(dlp.mean()),
            "mean_logp": float(lp.mean()),
        }

    return {
        "overall": _agg(records),
        "S1": _agg([r for r in records if r["spectral_class"] == "S1"]),
        "S2": _agg([r for r in records if r["spectral_class"] == "S2"]),
        "ans_seen_in_fit": _agg([r for r in records if r["ans_seen_in_fit"]]),
        "ans_unseen_in_fit": _agg([r for r in records if not r["ans_seen_in_fit"]]),
        "high_purity_rank_gt_5": _agg([r for r in records if r["rank_gt_5"]]),
    }


def _paired_delta_summary(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    *,
    tag: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute paired (A - B) deltas + clustered bootstrap 95% CIs across overall & subgroups."""
    if len(recs_a) != len(recs_b):
        raise ValueError(f"Paired delta '{tag}' length mismatch: {len(recs_a)} vs {len(recs_b)}")

    def _sub(mask_fn: Any, sub_tag: str) -> dict[str, Any]:
        idx = [i for i, r in enumerate(recs_a) if mask_fn(r)]
        if not idx:
            return {"n": 0, "delta_acc_multi": None, "delta_acc_top1": None, "delta_logp": None}
        clusters = [recs_a[i]["cluster"] for i in idx]
        strata_raw = [recs_a[i]["relation"] for i in idx]
        # Avoid degenerate 100%-singleton strata (zero within-stratum resampling variance on tiny subgroups)
        by_s: dict[str, set[str]] = {}
        for s_k, c_k in zip(strata_raw, clusters):
            by_s.setdefault(s_k, set()).add(c_k)
        use_strata: Sequence[str] | None = strata_raw if any(len(cs) >= 2 for cs in by_s.values()) else None

        out: dict[str, Any] = {"n": len(idx)}
        for key, out_key in (
            ("acc_multi", "delta_acc_multi"),
            ("acc_top1", "delta_acc_top1"),
            ("delta_logp", "delta_logp"),
        ):
            va = np.asarray([float(recs_a[i][key]) for i in idx], dtype=np.float64)
            vb = np.asarray([float(recs_b[i][key]) for i in idx], dtype=np.float64)
            if len(idx) >= 4 and len(set(clusters)) >= 2:
                ci = paired_bootstrap_ci(
                    va,
                    vb,
                    clusters=clusters,
                    strata=use_strata,
                    n_boot=n_boot,
                    seed=(tag, sub_tag, out_key, seed),
                )
                out[out_key] = {
                    "diff": float(ci["point"]),
                    "ci_low": float(ci["ci_low"]),
                    "ci_high": float(ci["ci_high"]),
                    "p_two_sided": float(ci["p_value"]),
                }
            else:
                out[out_key] = {
                    "diff": float((va - vb).mean()),
                    "ci_low": None,
                    "ci_high": None,
                    "p_two_sided": None,
                }
        return out

    return {
        "overall": _sub(lambda r: True, "overall"),
        "S1": _sub(lambda r: r["spectral_class"] == "S1", "S1"),
        "S2": _sub(lambda r: r["spectral_class"] == "S2", "S2"),
        "ans_seen_in_fit": _sub(lambda r: r["ans_seen_in_fit"], "ans_seen"),
        "ans_unseen_in_fit": _sub(lambda r: not r["ans_seen_in_fit"], "ans_unseen"),
    }


@torch.no_grad()
def run_step_b_counterfactuals(
    *,
    recip_model: nn.Module,
    tok_B: Any,
    absent_facts: Sequence[FactRecord],
    x_A_absent: torch.Tensor,
    l_A: int,
    l_B: int,
    k: int,
    pm_312: ProcrustesMap,
    pm_full: ProcrustesMap,
    compact_bundle: dict[str, Any],
    full_bundle: dict[str, Any],
    high_purity_ids: set[str],
    out_dir: Path,
    device: torch.device,
    template: str = "T0",
    n_boot: int = 2000,
    seed: int = 0,
    delta_centered: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run base + K0 + K1 + K2 + K3 on TEST_TRULY_ABSENT template (default T0, template-matched to donor keys)."""
    t0 = time.perf_counter()
    recip_adapter = inspect_model(recip_model, warn_on_post_norm=False)
    per_fact_sel = compact_bundle["per_fact_selections"]
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Use compact slice if all selections fit cleanly, otherwise full slice (both produce exact fp32 math)
    src_bundle = compact_bundle if l_A in compact_bundle["slices"] else full_bundle
    sl_312 = bundle_slice_to_donor_slice(
        src_bundle,
        l_A,
        R=pm_312.R,
        mu_A=pm_312.mu_A,
        mu_B=pm_312.mu_B,
        s_pull=pm_312.s_pull,
        s_push=pm_312.s_push,
    )
    sl_full = bundle_slice_to_donor_slice(
        src_bundle,
        l_A,
        R=pm_full.R,
        mu_A=pm_full.mu_A,
        mu_B=pm_full.mu_B,
        s_pull=pm_full.s_pull,
        s_push=pm_full.s_push,
    )

    R_full_cpu = pm_full.R.detach().float().cpu()
    mu_A_full = pm_full.mu_A.detach().float().cpu()
    mu_B_full = pm_full.mu_B.detach().float().cpu()
    s_pull_full = float(pm_full.s_pull)
    s_push_full = float(pm_full.s_push)

    # 1. Pre-capture PrefixForkCache at l_B* ONCE per absent fact on `template` + base evaluation!
    prefix_caches: dict[str, PrefixForkCache] = {}
    pos_subj_by_fact: dict[str, int] = {}
    base_records: list[dict[str, Any]] = []
    base_by_id: dict[str, dict[str, Any]] = {}

    was_training = recip_model.training
    recip_model.eval()
    try:
        for fact in absent_facts:
            prompt_str, span = fact.get_prompt_and_span(template)
            p_ids = list(tok_B(prompt_str, add_special_tokens=True)["input_ids"])
            pos_subj = locate_subject_last_token(tok_B, prompt_str, fact.subj, char_span=span)
            pos_subj_by_fact[fact.fact_id] = pos_subj
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            prefix_caches[fact.fact_id] = capture_prefix_inputs(
                recip_model,
                input_ids=inp,
                checkpoint_layers=[l_B],
                capture_base_logits=False,
            )
            r_base = _score_fact_with_graft_or_base(
                recip_model,
                tok_B,
                fact,
                template=template,
                device=device,
                prefix_cache=prefix_caches[fact.fact_id],
                start_layer=l_B,
                max_new_tokens=8,
            )
            rec = {
                "arm_id": "base",
                "template": template,
                "fact_id": fact.fact_id,
                "relation": fact.relation,
                "relation_type": fact.relation_type,
                "spectral_class": _spectral_class(fact.relation),
                "ans_seen_in_fit": bool(fact.ans_seen_in_fit),
                "rank_gt_5": fact.fact_id in high_purity_ids,
                "cluster": normalize_text_nfkc(fact.obj),
                "subject": fact.subj,
                "gold_obj": fact.obj,
                "prompt": prompt_str,
                "generated_text": r_base["generated_text"],
                "acc_multi": int(r_base["acc_multi"]),
                "acc_top1": int(r_base["acc_top1"]),
                "logp_norm": float(r_base["logp_norm"]),
                "delta_logp": 0.0,
            }
            base_records.append(rec)
            base_by_id[fact.fact_id] = rec

        write_jsonl_strict(samples_dir / "base.jsonl", base_records)

        arm_names = (
            "K0_pure_graft_R312",
            "K1_pure_graft_Rfull",
            "K2_roundtrip_key_fed_graft",
            "K3_h_mid_key_swap_only",
        )
        arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

        # 2. Evaluate all 4 arms per fact (reusing cached PrefixForkCache at l_B*!)
        for i, fact in enumerate(absent_facts):
            fid = fact.fact_id
            pos_subj = pos_subj_by_fact[fid]
            pcache = prefix_caches[fid]
            base_rec = base_by_id[fid]
            sel_idx = per_fact_sel[fid][l_A]["topk_jlens"][:k].long().cpu()
            x_A_vec = x_A_absent[i].float().cpu()
            dx_A_vec = x_A_vec - mu_A_full

            # Precompute exact K2 round-tripped donor key & K3 patched recipient h_mid key
            # K2: x_hat_A^{proj}(s) = mu_A + s_pull * s_push * R_full^T R_full (x_A(s) - mu_A)
            x_hat_A_proj = mu_A_full + (s_pull_full * s_push_full) * (R_full_cpu.T @ (R_full_cpu @ dx_A_vec))
            # K3: x_B^{patch}(s) = mu_B + s_push * R_full (x_A(s) - mu_A)
            x_B_patched = mu_B_full + s_push_full * (R_full_cpu @ dx_A_vec)

            # Arm K0: pure_graft_R312
            g_k0 = ParallelDonorGraft(
                sl_312,
                arm="native_topk_jlens",
                k=int(sel_idx.numel()),
                selected_indices=sel_idx,
                alpha=1.0,
                all_pos=True,
                delta_centered=delta_centered,
            )
            sched_k0 = MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k0)])
            r_k0 = _score_fact_with_graft_or_base(
                recip_model,
                tok_B,
                fact,
                template=template,
                device=device,
                graft_schedule=sched_k0,
                prefix_cache=pcache,
                start_layer=l_B,
                max_new_tokens=8,
            )

            # Arm K1: pure_graft_Rfull
            g_k1 = ParallelDonorGraft(
                sl_full,
                arm="native_topk_jlens",
                k=int(sel_idx.numel()),
                selected_indices=sel_idx,
                alpha=1.0,
                all_pos=True,
                delta_centered=delta_centered,
            )
            sched_k1 = MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k1)])
            r_k1 = _score_fact_with_graft_or_base(
                recip_model,
                tok_B,
                fact,
                template=template,
                device=device,
                graft_schedule=sched_k1,
                prefix_cache=pcache,
                start_layer=l_B,
                max_new_tokens=8,
            )

            # Arm K2: roundtrip_key_fed_graft (Surgical Bootstrap Bypass)
            g_k2 = RoundTripKeyFedParallelGraft(
                sl_full,
                k=int(sel_idx.numel()),
                selected_indices=sel_idx,
                x_hat_A_proj=x_hat_A_proj,
                subj_pos=pos_subj,
                alpha=1.0,
                all_pos=True,
                delta_centered=delta_centered,
            )
            sched_k2 = MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k2)])
            r_k2 = _score_fact_with_graft_or_base(
                recip_model,
                tok_B,
                fact,
                template=template,
                device=device,
                graft_schedule=sched_k2,
                prefix_cache=pcache,
                start_layer=l_B,
                max_new_tokens=8,
            )

            # Arm K3: h_mid_key_swap_only (zero grafted MLP weights)
            swap_k3 = PreMlpResidualKeySwapHook(
                recip_adapter,
                layer_idx=l_B,
                x_patched_B=x_B_patched,
                subj_pos=pos_subj,
            )
            r_k3 = _score_fact_with_pre_mlp_swap(
                recip_model,
                tok_B,
                fact,
                template=template,
                device=device,
                pre_mlp_swap=swap_k3,
                prefix_cache=pcache,
                start_layer=l_B,
                max_new_tokens=8,
            )

            for arm_id, res in (
                ("K0_pure_graft_R312", r_k0),
                ("K1_pure_graft_Rfull", r_k1),
                ("K2_roundtrip_key_fed_graft", r_k2),
                ("K3_h_mid_key_swap_only", r_k3),
            ):
                arm_records[arm_id].append(
                    {
                        "arm_id": arm_id,
                        "template": template,
                        "fact_id": fid,
                        "relation": fact.relation,
                        "relation_type": fact.relation_type,
                        "spectral_class": base_rec["spectral_class"],
                        "ans_seen_in_fit": base_rec["ans_seen_in_fit"],
                        "rank_gt_5": base_rec["rank_gt_5"],
                        "cluster": base_rec["cluster"],
                        "subject": fact.subj,
                        "gold_obj": fact.obj,
                        "prompt": base_rec["prompt"],
                        "base_gen": base_rec["generated_text"],
                        "generated_text": res["generated_text"],
                        "acc_multi": int(res["acc_multi"]),
                        "acc_top1": int(res["acc_top1"]),
                        "logp_norm": float(res["logp_norm"]),
                        "delta_logp": float(res["logp_norm"] - base_rec["logp_norm"]),
                    }
                )
    finally:
        if was_training:
            recip_model.train()

    for arm_id in arm_names:
        write_jsonl_strict(samples_dir / f"{arm_id}.jsonl", arm_records[arm_id])

    # 3. Aggregate arm summaries & paired falsification deltas
    arms_summary = {"base": _summarize_arm_metrics(base_records)}
    for arm_id in arm_names:
        arms_summary[arm_id] = _summarize_arm_metrics(arm_records[arm_id])

    k0_r = arm_records["K0_pure_graft_R312"]
    k1_r = arm_records["K1_pure_graft_Rfull"]
    k2_r = arm_records["K2_roundtrip_key_fed_graft"]
    k3_r = arm_records["K3_h_mid_key_swap_only"]

    paired_deltas = {
        "K1_minus_K0_rank_deficiency_loss": _paired_delta_summary(
            k1_r, k0_r, tag="K1_minus_K0", n_boot=n_boot, seed=seed
        ),
        "K2_minus_K1_bootstrap_loss": _paired_delta_summary(
            k2_r, k1_r, tag="K2_minus_K1", n_boot=n_boot, seed=seed
        ),
        "K2_minus_K3_sparse_mlp_value_gain": _paired_delta_summary(
            k2_r, k3_r, tag="K2_minus_K3", n_boot=n_boot, seed=seed
        ),
        "K1_minus_base": _paired_delta_summary(
            k1_r, base_records, tag="K1_minus_base", n_boot=n_boot, seed=seed
        ),
        "K2_minus_base": _paired_delta_summary(
            k2_r, base_records, tag="K2_minus_base", n_boot=n_boot, seed=seed
        ),
    }

    k2_s1 = arms_summary["K2_roundtrip_key_fed_graft"]["S1"]
    k2_s2 = arms_summary["K2_roundtrip_key_fed_graft"]["S2"]
    k2_s1_vs_s2 = {
        "S1": k2_s1,
        "S2": k2_s2,
        "diff_acc_multi": (
            float(k2_s1["acc_multi"] - k2_s2["acc_multi"])
            if (k2_s1["acc_multi"] is not None and k2_s2["acc_multi"] is not None)
            else None
        ),
        "diff_delta_logp": (
            float(k2_s1["delta_logp"] - k2_s2["delta_logp"])
            if (k2_s1["delta_logp"] is not None and k2_s2["delta_logp"] is not None)
            else None
        ),
    }

    step_b_summary = {
        "template": template,
        "k": int(k),
        "l_A": int(l_A),
        "l_B": int(l_B),
        "n_absent_eval": len(absent_facts),
        "delta_centered": bool(delta_centered),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "arms": arms_summary,
        "paired_deltas": paired_deltas,
        "K2_S1_vs_S2_value_readout_gap": k2_s1_vs_s2,
    }

    npz_b: dict[str, np.ndarray] = {
        "fact_ids": np.asarray([r["fact_id"] for r in base_records], dtype=str),
        "relations": np.asarray([r["relation"] for r in base_records], dtype=str),
        "spectral_class": np.asarray([r["spectral_class"] for r in base_records], dtype=str),
        "ans_seen_in_fit": np.asarray([int(r["ans_seen_in_fit"]) for r in base_records], dtype=np.int8),
        "rank_gt_5": np.asarray([int(r["rank_gt_5"]) for r in base_records], dtype=np.int8),
        "base_acc_multi": np.asarray([r["acc_multi"] for r in base_records], dtype=np.int8),
        "base_logp_norm": np.asarray([r["logp_norm"] for r in base_records], dtype=np.float32),
    }
    for arm_id in arm_names:
        recs = arm_records[arm_id]
        npz_b[f"{arm_id}_acc_multi"] = np.asarray([r["acc_multi"] for r in recs], dtype=np.int8)
        npz_b[f"{arm_id}_acc_top1"] = np.asarray([r["acc_top1"] for r in recs], dtype=np.int8)
        npz_b[f"{arm_id}_delta_logp"] = np.asarray([r["delta_logp"] for r in recs], dtype=np.float32)

    return step_b_summary, npz_b


# ---------------------------------------------------------------------------
# Synthetic Self-Test Parity & CLI Entry Point
# ---------------------------------------------------------------------------


def _verify_k2_and_k3_identities_synthetic(
    recip_model: nn.Module,
    tok_B: Any,
    fact: FactRecord,
    sl_full: DonorSlice,
    sel_idx: torch.Tensor,
    l_B: int,
    device: torch.device,
    template: str = "T0",
) -> dict[str, float]:
    """Verify exact mathematical invariants in --dryrun-synthetic:
      1. K2 fed recipient's own pulled-back key == K1 bit-for-bit (< 1e-5).
      2. K2 fed a random key != K1 (> 1e-4, proving hook is live!).
      3. K3 fed recipient's own pre_mlp state == unhooked base bit-for-bit (< 1e-5).
      4. K3 fed a random key != base (> 1e-4, proving hook is live!).
      5. Out-of-range subj_pos raises IndexError loudly on both K2 and K3.
    """
    from studies.keygraft.lib.hooks import ResidualCaptureHook

    recip_adapter = inspect_model(recip_model, warn_on_post_norm=False)
    prompt_str, span = fact.get_prompt_and_span(template)
    p_ids = list(tok_B(prompt_str, add_special_tokens=True)["input_ids"])
    pos_subj = locate_subject_last_token(tok_B, prompt_str, fact.subj, char_span=span)
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        with ResidualCaptureHook(recip_adapter, layers=[l_B], site="pre_mlp", positions=[pos_subj], to_cpu=True) as cap:
            base_logits = recip_model(input_ids=inp).logits[0, -1].float()
            x_B_self = cap.captured[l_B][0]  # [d_B]

        # Check 1: K2 with recipient's own pulled-back key == K1
        x_hat_A_self = sl_full.mu_A.float() + float(sl_full.s_pull) * (
            sl_full.R.float().T @ (x_B_self - sl_full.mu_B.float())
        )
        g_k1 = ParallelDonorGraft(sl_full, arm="native_topk_jlens", k=int(sel_idx.numel()), selected_indices=sel_idx)
        g_k2_self = RoundTripKeyFedParallelGraft(
            sl_full, k=int(sel_idx.numel()), selected_indices=sel_idx, x_hat_A_proj=x_hat_A_self, subj_pos=pos_subj
        )
        with MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k1)]):
            lg_k1 = recip_model(input_ids=inp).logits[0, -1].float()
        with MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k2_self)]):
            lg_k2_self = recip_model(input_ids=inp).logits[0, -1].float()
        k2_eq_k1_err = float((lg_k2_self - lg_k1).abs().max().item())

        # Check 2 (positive liveness): K2 with random key != K1
        gen = torch.Generator(device="cpu").manual_seed(999)
        x_hat_A_rand = (
            x_hat_A_self
            + torch.randn(x_hat_A_self.shape, dtype=x_hat_A_self.dtype, device="cpu", generator=gen).to(
                x_hat_A_self.device
            )
            * 3.0
        )
        g_k2_rand = RoundTripKeyFedParallelGraft(
            sl_full, k=int(sel_idx.numel()), selected_indices=sel_idx, x_hat_A_proj=x_hat_A_rand, subj_pos=pos_subj
        )
        with MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k2_rand)]):
            lg_k2_rand = recip_model(input_ids=inp).logits[0, -1].float()
        k2_rand_diff = float((lg_k2_rand - lg_k1).abs().max().item())

        # Check 3: K3 with recipient's own pre_mlp state == unhooked base
        swap_self = PreMlpResidualKeySwapHook(recip_adapter, layer_idx=l_B, x_patched_B=x_B_self, subj_pos=pos_subj)
        with swap_self:
            lg_k3_self = recip_model(input_ids=inp).logits[0, -1].float()
        k3_self_err = float((lg_k3_self - base_logits).abs().max().item())

        # Check 4 (positive liveness): K3 with random pre_mlp key != base
        x_B_rand = (
            x_B_self
            + torch.randn(x_B_self.shape, dtype=x_B_self.dtype, device="cpu", generator=gen).to(x_B_self.device) * 3.0
        )
        swap_rand = PreMlpResidualKeySwapHook(recip_adapter, layer_idx=l_B, x_patched_B=x_B_rand, subj_pos=pos_subj)
        with swap_rand:
            lg_k3_rand = recip_model(input_ids=inp).logits[0, -1].float()
        k3_rand_diff = float((lg_k3_rand - base_logits).abs().max().item())

        # Check 5: Out-of-range subj_pos MUST raise IndexError loudly on both K2 and K3
        bad_pos = len(p_ids) + 5
        g_k2_oob = RoundTripKeyFedParallelGraft(
            sl_full, k=int(sel_idx.numel()), selected_indices=sel_idx, x_hat_A_proj=x_hat_A_self, subj_pos=bad_pos
        )
        try:
            with MultiLayerGraftSchedule(recip_adapter, [(l_B, g_k2_oob)]):
                recip_model(input_ids=inp)
            raise RuntimeError("K2 failed to raise IndexError on out-of-range subj_pos")
        except IndexError:
            pass

        swap_oob = PreMlpResidualKeySwapHook(recip_adapter, layer_idx=l_B, x_patched_B=x_B_self, subj_pos=bad_pos)
        try:
            with swap_oob:
                recip_model(input_ids=inp)
            raise RuntimeError("K3 failed to raise IndexError on out-of-range subj_pos")
        except IndexError:
            pass

    if k2_eq_k1_err >= 1e-5:
        raise RuntimeError(f"K2-with-recipient-key != K1: max logit diff {k2_eq_k1_err:.3e}")
    if k2_rand_diff <= 1e-4:
        raise RuntimeError(f"K2 liveness check failed (dead hook?): rand diff {k2_rand_diff:.3e}")
    if k3_self_err >= 1e-5:
        raise RuntimeError(f"K3-self-swap != base: max logit diff {k3_self_err:.3e}")
    if k3_rand_diff <= 1e-4:
        raise RuntimeError(f"K3 liveness check failed (dead hook?): rand diff {k3_rand_diff:.3e}")
    return {
        "k2_eq_k1_max_diff": k2_eq_k1_err,
        "k2_rand_vs_k1_max_diff": k2_rand_diff,
        "k3_self_swap_max_diff": k3_self_err,
        "k3_rand_vs_base_max_diff": k3_rand_diff,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_bootstrap_split",
        description="KEYGRAFT E2_BOOTSTRAP_SPLIT: 2x2 Round-Trip Donor-Key vs Recipient-Key Graft Diagnostic",
    )
    p.add_argument("--phase0-dir", default=None, help="Directory with Phase 0 calibration outputs")
    p.add_argument("--phase2-dir", default=None, help="Directory with Phase 2 Pass 1 donor caches")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID")
    p.add_argument(
        "--donor",
        default=None,
        help="Optional Donor HF model ID (ONLY loaded if donor_phase0.npz lacks h_mid_subj_L{l_A*})",
    )
    p.add_argument("--out-dir", default="results/keygraft/bootstrap_split", help="Output directory")
    p.add_argument(
        "--template",
        choices=("T0", "T1", "T2", "T3"),
        default="T0",
        help="Evaluation prompt template for Step B (default T0, template-matched to cached donor h_mid keys!)",
    )
    p.add_argument("--k", type=int, default=64, help="Sparse neuron budget k (default 64)")
    p.add_argument("--max-absent", type=int, default=150, help="Stratified cap on TEST_TRULY_ABSENT facts")
    p.add_argument("--n-fit-small", type=int, default=312, help="Rank-deficient fit size (default 312)")
    p.add_argument("--max-fit-full", type=int, default=5000, help="Full-rank POOL_FIT cap (default 5000)")
    p.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws for paired deltas")
    p.add_argument("--hf-dtype", default="bfloat16", help="HF weight dtype")
    p.add_argument("--delta-centered", action="store_true", help="Subtract donor null baseline a_null_mean")
    p.add_argument("--allow-failed-phase0", action="store_true", help="Allow Phase 0 verdict != PASS")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run fast end-to-end synthetic CPU check")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    t_global = time.perf_counter()

    device = _resolve_device(args.device, args.dryrun_synthetic)
    out_dir = Path(args.out_dir)
    if args.dryrun_synthetic and args.out_dir == "results/keygraft/bootstrap_split":
        out_dir = Path("results/keygraft/bootstrap_split_dryrun_synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[E2_BOOTSTRAP_SPLIT] mode={'DRYRUN-SYNTHETIC' if args.dryrun_synthetic else 'HF-GPU'} "
        f"k={args.k} max_absent={args.max_absent} device={device} out_dir={out_dir}"
    )

    synthetic_parity: dict[str, float] | None = None

    if args.dryrun_synthetic:
        env = _build_synthetic_environment(seed=args.seed)
        donor_model: nn.Module = env["donor"].to(device)
        recip_model: nn.Module = env["recipient"].to(device)
        tok_A = env["tok_A"]
        tok_B = env["tok_B"]
        all_facts = env["all_facts"]
        fit_all_facts = env["fit_facts"]
        fit_both_known = env["fit_facts"]
        known_facts = env["known_facts"]
        absent_facts_raw = env["absent_facts"]
        high_purity_ids = env["high_purity_ids"]

        l_A, l_B = 2, 2
        d_act_A = inspect_model(donor_model, warn_on_post_norm=False).get_layer(l_A).d_act
        k_eff = min(int(args.k), max(4, d_act_A // 4))
        absent_facts = _stratified_shuffle_cap(absent_facts_raw, min(args.max_absent, 12), f"bs_syn_abs_{args.seed}")
        fit_small_facts = _stratified_shuffle_cap(fit_both_known, min(16, len(fit_both_known)), f"bs_syn_312_{args.seed}")
        fit_full_facts = _stratified_shuffle_cap(fit_all_facts, len(fit_all_facts), f"bs_syn_full_{args.seed}")

        p1 = run_pass1_donor_export(
            donor_model=donor_model,
            tok_A=tok_A,
            layer_pairs=[(l_A, l_B)],
            fit_facts=fit_full_facts,
            hmid_fit_facts=fit_full_facts,
            val_facts=env["val_facts"][:4],
            absent_facts=absent_facts,
            neither_facts=env["neither_facts"][:2],
            all_facts=all_facts,
            out_dir=out_dir / "_syn_pass1",
            device=device,
            k_max=k_eff,
            orth_seed=args.seed,
            swap_layer_A=l_A,
        )
        compact_bundle = p1["compact_bundle"]
        full_bundle = p1["full_bundle"]

        # Extract h_mid matrices for synthetic models
        needed_facts = list({f.fact_id: f for f in (fit_full_facts + known_facts + absent_facts)}.values())
        fid_to_idx = {f.fact_id: idx for idx, f in enumerate(needed_facts)}
        H_A_all = _extract_residual_matrix(
            donor_model, tok_A, needed_facts, [l_A], site="pre_mlp", template="T0", pos_kind="last_subj", device=device
        )[l_A]
        H_B_all = _extract_residual_matrix(
            recip_model, tok_B, needed_facts, [l_B], site="pre_mlp", template="T0", pos_kind="last_subj", device=device
        )[l_B]

        def _gather(mat: torch.Tensor, fseq: Sequence[FactRecord]) -> torch.Tensor:
            return mat[torch.tensor([fid_to_idx[f.fact_id] for f in fseq], dtype=torch.long)]

        x_A_312, x_B_312 = _gather(H_A_all, fit_small_facts), _gather(H_B_all, fit_small_facts)
        x_A_full, x_B_full = _gather(H_A_all, fit_full_facts), _gather(H_B_all, fit_full_facts)
        x_A_known, x_B_known = _gather(H_A_all, known_facts), _gather(H_B_all, known_facts)
        x_A_absent, x_B_absent = _gather(H_A_all, absent_facts), _gather(H_B_all, absent_facts)
        donor_hmid_source = "synthetic_extracted"
        recip_hmid_source = "synthetic_extracted"
        fit_312_source = f"synthetic_cap_{len(fit_small_facts)}"
        n_boot = min(args.n_boot, 200)
    else:
        if args.phase0_dir is None or args.phase2_dir is None:
            raise ValueError("Real run requires both --phase0-dir and --phase2-dir")
        phase0_dir = Path(args.phase0_dir)
        phase2_dir = Path(args.phase2_dir)

        p0 = _load_phase0_artifacts(
            phase0_dir,
            allow_failed_phase0=args.allow_failed_phase0,
            dryrun_synthetic=False,
        )
        l_A, l_B = p0["best_pair"]
        all_facts: list[FactRecord] = p0["all_facts"]
        fid_to_all_idx = {f.fact_id: idx for idx, f in enumerate(all_facts)}

        # Load Phase 2 cached donor artifacts (strictly CPU, zero Donor VRAM!)
        full_bundle_path = phase2_dir / "donor_full_mlp_cache.pt"
        compact_bundle_path = phase2_dir / "donor_graft_bundle.pt"
        if not full_bundle_path.is_file() or not compact_bundle_path.is_file():
            raise FileNotFoundError(
                f"--phase2-dir={phase2_dir} must contain donor_full_mlp_cache.pt and donor_graft_bundle.pt"
            )
        full_bundle = load_donor_graft_bundle(full_bundle_path)
        compact_bundle = load_donor_graft_bundle(compact_bundle_path)
        per_fact_sel = compact_bundle.get("per_fact_selections", {})
        if l_A not in full_bundle["slices"]:
            raise KeyError(
                f"Donor layer l_A*={l_A} missing from {full_bundle_path} (available={sorted(full_bundle['slices'].keys())})"
            )

        # Restrict TEST_TRULY_ABSENT to facts with precomputed J-lens selections at l_A*
        absent_with_sel = [
            f for f in p0["absent_facts"] if f.fact_id in per_fact_sel and l_A in per_fact_sel[f.fact_id]
        ]
        if not absent_with_sel:
            raise RuntimeError(
                f"Zero TEST_TRULY_ABSENT facts found in {compact_bundle_path} per_fact_selections for layer l_A={l_A}"
            )
        absent_facts = _stratified_shuffle_cap(absent_with_sel, args.max_absent, f"bs_abs_{args.seed}")
        known_facts = list(p0["known_facts"])
        high_purity_ids = set(p0["high_purity_ids"])

        # Population-matched R_312 vs R_full: draw R_312 strictly as a stratified subsample of the
        # EXACT SAME `all POOL_FIT` pool used for R_full so K1 - K0 isolates pure sample-size / rank deficiency!
        fit_all_pool = p0["fit_all_pool"]
        fit_full_facts = _stratified_shuffle_cap(
            fit_all_pool, args.max_fit_full, f"bs_fitfull_{args.seed}"
        )
        fit_small_facts = _stratified_shuffle_cap(
            fit_full_facts, min(args.n_fit_small, len(fit_full_facts)), f"bs_fit312_{args.seed}"
        )
        fit_312_source = "POOL_FIT_all_stratified_subsample"

        # Load cached h_mid matrices from Phase 0 npzs (zero Donor load if h_mid_subj_L{l_A*} exists!)
        donor_npz_path = phase0_dir / "donor_phase0.npz"
        recip_npz_path = phase0_dir / "recip_acts.npz"
        donor_hmid_key = f"h_mid_subj_L{l_A}"
        recip_hmid_key = f"h_mid_subj_L{l_B}"

        donor_npz = load_npz(donor_npz_path) if donor_npz_path.is_file() else {}
        recip_npz = load_npz(recip_npz_path) if recip_npz_path.is_file() else {}

        def _slice_from_npz(arr: np.ndarray, fseq: Sequence[FactRecord]) -> torch.Tensor:
            idxs = [fid_to_all_idx[f.fact_id] for f in fseq]
            return torch.from_numpy(np.asarray(arr[idxs], dtype=np.float32))

        if donor_hmid_key in donor_npz:
            x_A_312 = _slice_from_npz(donor_npz[donor_hmid_key], fit_small_facts)
            x_A_full = _slice_from_npz(donor_npz[donor_hmid_key], fit_full_facts)
            x_A_known = _slice_from_npz(donor_npz[donor_hmid_key], known_facts)
            x_A_absent = _slice_from_npz(donor_npz[donor_hmid_key], absent_facts)
            donor_hmid_source = f"{donor_npz_path}:{donor_hmid_key}"
        else:
            # Strict 1-model VRAM discipline: extract donor h_mid & immediately free Donor BEFORE Recipient!
            if args.donor is None:
                raise KeyError(
                    f"{donor_hmid_key} not found in {donor_npz_path} (keys={sorted(donor_npz.keys())[:10]}). "
                    "Pass --donor <model_id> to extract h_mid_A sequentially before loading Recipient."
                )
            print(f"[E2_BOOTSTRAP_SPLIT] {donor_hmid_key} absent from donor_phase0.npz; extracting from --donor={args.donor}...")
            donor_model_tmp, tok_A = _load_hf_model_and_tokenizer(args.donor, device=device, dtype_str=args.hf_dtype)
            needed_facts = list({f.fact_id: f for f in (fit_full_facts + fit_small_facts + known_facts + absent_facts)}.values())
            fid_map = {f.fact_id: idx for idx, f in enumerate(needed_facts)}
            H_A_ext = _extract_residual_matrix(
                donor_model_tmp, tok_A, needed_facts, [l_A], site="pre_mlp", template="T0", pos_kind="last_subj", device=device
            )[l_A]
            del donor_model_tmp
            _free_gpu_memory()
            x_A_312 = H_A_ext[torch.tensor([fid_map[f.fact_id] for f in fit_small_facts], dtype=torch.long)]
            x_A_full = H_A_ext[torch.tensor([fid_map[f.fact_id] for f in fit_full_facts], dtype=torch.long)]
            x_A_known = H_A_ext[torch.tensor([fid_map[f.fact_id] for f in known_facts], dtype=torch.long)]
            x_A_absent = H_A_ext[torch.tensor([fid_map[f.fact_id] for f in absent_facts], dtype=torch.long)]
            donor_hmid_source = f"extracted_from_{args.donor}"

        # Now load ONLY the Recipient model (1-model VRAM discipline!)
        recip_model, tok_B = _load_hf_model_and_tokenizer(args.recipient, device=device, dtype_str=args.hf_dtype)
        if recip_hmid_key in recip_npz:
            x_B_312 = _slice_from_npz(recip_npz[recip_hmid_key], fit_small_facts)
            x_B_full = _slice_from_npz(recip_npz[recip_hmid_key], fit_full_facts)
            x_B_known = _slice_from_npz(recip_npz[recip_hmid_key], known_facts)
            x_B_absent = _slice_from_npz(recip_npz[recip_hmid_key], absent_facts)
            recip_hmid_source = f"{recip_npz_path}:{recip_hmid_key}"
        else:
            print(f"[E2_BOOTSTRAP_SPLIT] {recip_hmid_key} absent from recip_acts.npz; extracting from loaded recipient...")
            needed_facts = list({f.fact_id: f for f in (fit_full_facts + fit_small_facts + known_facts + absent_facts)}.values())
            fid_map = {f.fact_id: idx for idx, f in enumerate(needed_facts)}
            H_B_ext = _extract_residual_matrix(
                recip_model, tok_B, needed_facts, [l_B], site="pre_mlp", template="T0", pos_kind="last_subj", device=device
            )[l_B]
            x_B_312 = H_B_ext[torch.tensor([fid_map[f.fact_id] for f in fit_small_facts], dtype=torch.long)]
            x_B_full = H_B_ext[torch.tensor([fid_map[f.fact_id] for f in fit_full_facts], dtype=torch.long)]
            x_B_known = H_B_ext[torch.tensor([fid_map[f.fact_id] for f in known_facts], dtype=torch.long)]
            x_B_absent = H_B_ext[torch.tensor([fid_map[f.fact_id] for f in absent_facts], dtype=torch.long)]
            recip_hmid_source = f"extracted_from_{args.recipient}"

        k_eff = int(args.k)
        n_boot = int(args.n_boot)

    # ------------------------------------------------------------------
    # Fit BOTH R_312 (rank-deficient) and R_full (full-rank) on h_mid
    # ------------------------------------------------------------------
    pm_312 = fit_procrustes(x_A_312, x_B_312)
    pm_full = fit_procrustes(x_A_full, x_B_full)
    print(
        f"[E2_BOOTSTRAP_SPLIT] Paired layers (l_A*={l_A}, l_B*={l_B}) | template={args.template} | "
        f"R_312(n={pm_312.n_train}, train_span_rank={pm_312.rank}, s_pull={pm_312.s_pull:.4f}, s_push={pm_312.s_push:.4f}) | "
        f"R_full(n={pm_full.n_train}, train_span_rank={pm_full.rank}, s_pull={pm_full.s_pull:.4f}, s_push={pm_full.s_push:.4f})"
    )

    # ------------------------------------------------------------------
    # STEP A: Pure fp32 Tensor Math Diagnostics (< 5 sec)
    # ------------------------------------------------------------------
    step_a_summary, step_a_npz = run_step_a_diagnostics(
        facts_known=known_facts,
        facts_absent=absent_facts,
        x_A_312=x_A_312,
        x_B_312=x_B_312,
        x_A_full=x_A_full,
        x_B_full=x_B_full,
        x_A_known=x_A_known,
        x_B_known=x_B_known,
        x_A_absent=x_A_absent,
        x_B_absent=x_B_absent,
        pm_312=pm_312,
        pm_full=pm_full,
        full_slice_dict=full_bundle["slices"][l_A],
        per_fact_selections=compact_bundle["per_fact_selections"],
        l_A=l_A,
        k=k_eff,
    )
    atomic_save_npz(out_dir / "step_a_metrics.npz", step_a_npz)

    ka_kn_312 = (step_a_summary["known"]["overall"]["kappa_key_R312"] or {}).get("mean")
    ka_kn_full = (step_a_summary["known"]["overall"]["kappa_key_Rfull"] or {}).get("mean")
    ka_ab_312 = (step_a_summary["absent"]["overall"]["kappa_key_R312"] or {}).get("mean")
    ka_ab_full = (step_a_summary["absent"]["overall"]["kappa_key_Rfull"] or {}).get("mean")
    eta_ab_312 = (step_a_summary["absent"]["overall"]["eta_gate_jlens_R312"] or {}).get("mean")
    eta_ab_full = (step_a_summary["absent"]["overall"]["eta_gate_jlens_Rfull"] or {}).get("mean")
    eta_rt_full = (step_a_summary["absent"]["overall"]["eta_gate_rt_jlens_Rfull"] or {}).get("mean")
    print(
        f"[Step A | {step_a_summary['elapsed_sec']:.2f}s] "
        f"kappa_key Known: {ka_kn_312:.3f} (R312) -> {ka_kn_full:.3f} (Rfull) | "
        f"Absent: {ka_ab_312:.3f} (R312) -> {ka_ab_full:.3f} (Rfull) | "
        f"eta_gate_jlens Absent: {eta_ab_312:.3f} (R312) -> {eta_ab_full:.3f} (Rfull) vs RT_ceiling={eta_rt_full:.3f}"
    )

    # Synthetic identity verification of K2-self == K1 and K3-self == base
    if args.dryrun_synthetic and absent_facts:
        sl_full_chk = bundle_slice_to_donor_slice(
            compact_bundle,
            l_A,
            R=pm_full.R,
            mu_A=pm_full.mu_A,
            mu_B=pm_full.mu_B,
            s_pull=pm_full.s_pull,
            s_push=pm_full.s_push,
        )
        sel0 = compact_bundle["per_fact_selections"][absent_facts[0].fact_id][l_A]["topk_jlens"][:k_eff]
        synthetic_parity = _verify_k2_and_k3_identities_synthetic(
            recip_model, tok_B, absent_facts[0], sl_full_chk, sel0, l_B, device, template=args.template
        )
        print(f"[Synthetic Identity Checks] {synthetic_parity}")

    # ------------------------------------------------------------------
    # STEP B: 4-Arm Counterfactual Evaluation on TEST_TRULY_ABSENT (`args.template`, default T0)
    # ------------------------------------------------------------------
    step_b_summary, step_b_npz = run_step_b_counterfactuals(
        recip_model=recip_model,
        tok_B=tok_B,
        absent_facts=absent_facts,
        x_A_absent=x_A_absent,
        l_A=l_A,
        l_B=l_B,
        k=k_eff,
        pm_312=pm_312,
        pm_full=pm_full,
        compact_bundle=compact_bundle,
        full_bundle=full_bundle,
        high_purity_ids=high_purity_ids,
        out_dir=out_dir,
        device=device,
        template=args.template,
        n_boot=n_boot,
        seed=args.seed,
        delta_centered=args.delta_centered,
    )
    atomic_save_npz(out_dir / "step_b_per_fact.npz", step_b_npz)

    # Print crisp 2x2 Falsification Readout
    arms = step_b_summary["arms"]
    pd = step_b_summary["paired_deltas"]
    print(f"[Step B | {step_b_summary['elapsed_sec']:.1f}s | n={len(absent_facts)} absent facts on {args.template}]")
    for arm_id in (
        "base",
        "K0_pure_graft_R312",
        "K1_pure_graft_Rfull",
        "K2_roundtrip_key_fed_graft",
        "K3_h_mid_key_swap_only",
    ):
        ov = arms[arm_id]["overall"]
        s1 = arms[arm_id]["S1"]
        s2 = arms[arm_id]["S2"]
        print(
            f"  {arm_id:28s} | Acc_multi={100*ov['acc_multi']:5.2f}% "
            f"(S1={100*(s1['acc_multi'] or 0):5.2f}%, S2={100*(s2['acc_multi'] or 0):5.2f}%) "
            f"| Acc_top1={100*ov['acc_top1']:5.2f}% | dLogP={ov['delta_logp']:+.4f}"
        )
    for dkey in (
        "K1_minus_K0_rank_deficiency_loss",
        "K2_minus_K1_bootstrap_loss",
        "K2_minus_K3_sparse_mlp_value_gain",
    ):
        dov = pd[dkey]["overall"]
        print(
            f"  {dkey:36s} | dAcc={100*dov['delta_acc_multi']['diff']:+5.2f}pp "
            f"| dLogP={dov['delta_logp']['diff']:+.4f}"
        )

    summary = _sanitize_json(
        {
            "experiment": "E2_BOOTSTRAP_SPLIT",
            "mode": "dryrun_synthetic" if args.dryrun_synthetic else "hf_gpu",
            "template": args.template,
            "l_A": int(l_A),
            "l_B": int(l_B),
            "k": int(k_eff),
            "n_fit_312": int(pm_312.n_train),
            "fit_312_source": fit_312_source,
            "n_fit_full": int(pm_full.n_train),
            "n_known_step_a": len(known_facts),
            "n_absent_eval": len(absent_facts),
            "donor_hmid_source": donor_hmid_source,
            "recip_hmid_source": recip_hmid_source,
            "seed": int(args.seed),
            "delta_centered": bool(args.delta_centered),
            "synthetic_identity_checks": synthetic_parity,
            "step_a": step_a_summary,
            "step_b": step_b_summary,
            "total_elapsed_sec": round(time.perf_counter() - t_global, 3),
        }
    )
    atomic_write_json(out_dir / "bootstrap_split_summary.json", summary)
    print(f"[E2_BOOTSTRAP_SPLIT] Saved summary -> {out_dir / 'bootstrap_split_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
