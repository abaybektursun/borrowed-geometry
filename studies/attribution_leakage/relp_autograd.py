"""Non-invasive RelP (arXiv:2508.21258) autograd propagation context manager.

Implements exact forward-preserving straight-through relevance propagation rules:
  1. RMSNorm / LayerNorm (`LN-rule`, `norm_rule=True`):
     Detaches `inv_rms` / `inv_std` while keeping linear scaling (and centering for LayerNorm)
     differentiable; handles Gemma-2 `(1 + weight)` RMSNorm via `get_effective_rmsnorm_weight_fp32`.
  2. SiLU / GELU / GELU-tanh / ReLU / fallback (`Identity-rule`, `act_rule=True`):
     Replaces `a(g)` backward with detached ratio `a(g) / g` (exact analytical factors for
     SiLU, GELU, GELU-tanh, ReLU; stabilized ratio fallback for arbitrary activations).
     Also applies the exact Identity-rule (`tanh(u)/u`) to Gemma-2 `final_logit_softcapping`.
  3. SwiGLU / GeGLU gating (`Half-rule`, `half_rule=True`):
     Splits backward relevance 50/50 across `act_fn(gate)` and `up_proj(x)` so their degree-2
     Hadamard product conserves exact Euler degree-1 relevance.
  4. MoE Support (`fused_3d` e.g. Qwen3MoE AND `module_list` e.g. OLMoE / SyntheticMoe):
     Detaches router weights (`top_k_weights.detach()`) and applies exact act-rule + half-rule
     to every expert (with forward-parity check on `fused_3d` wrappers).
  5. Attention (`AH-rule`, `attn_mode="freeze_qk"`):
     Detaches `q_proj` and `k_proj` outputs via pure forward hooks (FlashAttention / SDPA safe),
     passing linear relevance cleanly through `V -> O`.

All hooks and temporary wrappers are unconditionally removed in a `finally:` block.
"""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.models import (
    _is_fused_3d_moe_experts,
    get_effective_rmsnorm_weight_fp32,
    get_rmsnorm_eps,
    infer_activation_name,
    inspect_model,
)

VALID_RELP_ATTN_MODES: frozenset[str] = frozenset({"none", "freeze_qk"})


def _detect_act_name(act_fn: Any) -> str:
    """Detect canonical activation name without silently collapsing unknown activations to SiLU."""
    if act_fn is None:
        return "other"
    cls_name = type(act_fn).__name__.lower()
    fn_name = getattr(act_fn, "__name__", "").lower()
    combined = f"{cls_name} {fn_name}"
    if any(
        tok in combined
        for tok in ("silu", "swish", "gelu", "relu")
    ):
        return infer_activation_name(act_fn)
    return "other"


def _compute_act_relp_factor(
    g_det_f: torch.Tensor,
    a_out_det_f: torch.Tensor,
    act_name: str,
) -> torch.Tensor:
    """Compute detached fp32 multiplicative factor `a(g) / g` for Identity-rule."""
    if act_name == "silu":
        return torch.sigmoid(g_det_f)
    if act_name in ("gelu_tanh", "gelu_pytorch_tanh"):
        return 0.5 * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (g_det_f + 0.044715 * g_det_f.pow(3)))
        )
    if act_name == "gelu":
        return 0.5 * (1.0 + torch.erf(g_det_f / math.sqrt(2.0)))
    if act_name == "relu":
        return (g_det_f > 0.0).to(torch.float32)
    # Fallback for arbitrary activation functions: stabilized ratio a_out / g
    sign_nonzero = (g_det_f == 0.0).to(torch.float32) + torch.sign(g_det_f)
    g_stab = g_det_f + sign_nonzero * 1e-6
    return a_out_det_f / g_stab


def apply_softcap_relp(
    logits_raw: torch.Tensor,
    cap: float,
    *,
    act_rule: bool = True,
    ref_capped_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Gemma-2 logit softcap `cap * tanh(z / cap)` with exact RelP Identity-rule.

    Forward value is bit-exact (`ref_capped_logits` if provided, else `cap * tanh(z / cap)`).
    Backward multiplier w.r.t. `logits_raw` is `(tanh(u) / u).detach()` where `u = z / cap`,
    conserving exact Euler degree-1 homogeneity through `final_logit_softcapping`.
    """
    c = float(cap)
    y_true = ref_capped_logits if ref_capped_logits is not None else (torch.tanh(logits_raw / c) * c)
    if not act_rule:
        return y_true
    u = logits_raw.detach().float() / c
    small = u.abs() < 1e-3
    u_safe = torch.where(small, torch.ones_like(u), u)
    ratio_gen = torch.tanh(u_safe) / u_safe
    u2 = u * u
    ratio_small = 1.0 - (u2 / 3.0) + (2.0 * u2 * u2 / 15.0)
    factor = torch.where(small, ratio_small, ratio_gen)
    y_relp = (logits_raw.float() * factor).to(dtype=y_true.dtype)
    return y_relp + (y_true - y_relp).detach()


def _detach_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_detach_tree(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    return obj


def _make_rmsnorm_hook():
    def _hook(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
            return out
        x = inp[0]
        if not x.requires_grad:
            return out
        has_w = getattr(module, "weight", None) is not None
        if has_w:
            gamma, eps, _ = get_effective_rmsnorm_weight_fp32(module)
            gamma = gamma.to(device=x.device, dtype=torch.float32)
        else:
            raw_eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
            eps = float(raw_eps) if raw_eps is not None else float(torch.finfo(x.dtype).eps)
            gamma = None
        inv_rms = torch.rsqrt(x.detach().float().pow(2).mean(dim=-1, keepdim=True) + float(eps))
        y_relp_f = x.float() * inv_rms
        if gamma is not None:
            y_relp_f = y_relp_f * gamma
        y_relp = y_relp_f.to(dtype=out.dtype)
        return y_relp + (out - y_relp).detach()

    return _hook


def _make_layernorm_hook():
    def _hook(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
            return out
        x = inp[0]
        if not x.requires_grad:
            return out
        eps = get_rmsnorm_eps(module)
        x_f = x.float()
        x_cent = x_f - x_f.mean(dim=-1, keepdim=True)
        var = x_cent.detach().pow(2).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + float(eps))
        y_relp_f = x_cent * inv_std
        w = getattr(module, "weight", None)
        if w is not None:
            y_relp_f = y_relp_f * w.detach().float().to(device=x.device)
        b = getattr(module, "bias", None)
        if b is not None:
            y_relp_f = y_relp_f + b.detach().float().to(device=x.device)
        y_relp = y_relp_f.to(dtype=out.dtype)
        return y_relp + (out - y_relp).detach()

    return _hook


def _make_act_hook(act_name: str, *, act_rule: bool, half_rule: bool):
    def _hook(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
            return out
        g = inp[0]
        if not g.requires_grad:
            return out
        if act_rule:
            factor = _compute_act_relp_factor(g.detach().float(), out.detach().float(), act_name)
            a_relp = (g.float() * factor).to(dtype=out.dtype)
            a_relp = a_relp + (out - a_relp).detach()
        else:
            a_relp = out
        if half_rule:
            return 0.5 * a_relp + 0.5 * a_relp.detach()
        return a_relp

    return _hook


def _make_half_rule_hook():
    def _hook(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
        if not isinstance(out, torch.Tensor) or not out.requires_grad:
            return out
        return 0.5 * out + 0.5 * out.detach()

    return _hook


def _make_detach_hook():
    def _hook(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
        return _detach_tree(out)

    return _hook


def _wrap_fused_3d_experts(
    experts: nn.Module,
    *,
    layer_idx: int,
    act_rule: bool,
    half_rule: bool,
    verify_parity: bool = True,
) -> tuple[bool, Any]:
    """Temporarily replace `experts.forward` with exact RelP act-rule + half-rule + detached router weights.

    Returns `(had_instance_forward, orig_forward)` for exact restoration in `finally:`.
    """
    had_instance_forward = "forward" in experts.__dict__
    orig_forward = experts.__dict__["forward"] if had_instance_forward else experts.forward
    act_name = _detect_act_name(getattr(experts, "act_fn", None))
    num_experts = int(experts.down_proj.shape[0])
    parity_checked = [False]

    def _relp_fused_forward(
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        w_det = top_k_weights.detach()
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            unique_experts = torch.unique(top_k_index).tolist()

        for e_raw in unique_experts:
            e = int(e_raw)
            if e < 0 or e >= num_experts:
                continue
            mask = top_k_index == e
            tok_idx, top_k_pos = torch.where(mask)
            if tok_idx.numel() == 0:
                continue

            current_state = hidden_states[tok_idx]
            gu_w = experts.gate_up_proj[e]
            if gu_w.shape[-1] == current_state.shape[-1]:
                gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
            else:
                gate, up = torch.matmul(current_state, gu_w).chunk(2, dim=-1)

            a_raw = experts.act_fn(gate)
            if act_rule and gate.requires_grad:
                factor = _compute_act_relp_factor(gate.detach().float(), a_raw.detach().float(), act_name)
                a_relp = (gate.float() * factor).to(dtype=a_raw.dtype)
                a_relp = a_relp + (a_raw - a_relp).detach()
            else:
                a_relp = a_raw

            if half_rule and hidden_states.requires_grad:
                a_use = 0.5 * a_relp + 0.5 * a_relp.detach()
                u_use = 0.5 * up + 0.5 * up.detach()
            else:
                a_use = a_relp
                u_use = up

            h_mid = a_use * u_use
            dn_w = experts.down_proj[e]
            if dn_w.shape[-1] == h_mid.shape[-1]:
                out_e = F.linear(h_mid, dn_w)
            else:
                out_e = torch.matmul(h_mid, dn_w)

            out_e = out_e * w_det[tok_idx, top_k_pos].unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_idx, out_e.to(final_hidden_states.dtype))

        if verify_parity and not parity_checked[0]:
            with torch.no_grad():
                ref_out = orig_forward(
                    hidden_states.detach(),
                    top_k_index.detach(),
                    top_k_weights.detach(),
                )
                diff_f = (final_hidden_states.detach().float() - ref_out.float()).abs()
                max_diff = float(diff_f.max().item())
                ref_f = ref_out.float()
                ref_max = float(ref_f.abs().max().item())
                rel_l2 = float(
                    torch.linalg.norm(diff_f).item()
                    / max(float(torch.linalg.norm(ref_f).item()), 1e-12)
                )
                if hidden_states.dtype == torch.float32:
                    if max_diff > 1e-4:
                        raise AssertionError(
                            f"RelP fused_3d MoE forward parity failed at layer {layer_idx} (fp32): "
                            f"max_abs_diff={max_diff:.3e} > tol=1.0e-4 (rel_l2={rel_l2:.3e})"
                        )
                else:
                    # In bf16, 1 ULP on activations of magnitude ~2-10 is 0.015625-0.0625;
                    # enforce tight relative L2 parity (<= 2e-2) + scale-aware max_abs tol.
                    tol_bf16 = max(5e-2, 2e-2 * ref_max)
                    if rel_l2 > 2e-2 or max_diff > tol_bf16:
                        raise AssertionError(
                            f"RelP fused_3d MoE forward parity failed at layer {layer_idx} (bf16): "
                            f"max_abs_diff={max_diff:.3e} (tol={tol_bf16:.3e}), "
                            f"rel_l2={rel_l2:.3e} > 2.0e-2"
                        )
            parity_checked[0] = True

        return final_hidden_states

    experts.forward = _relp_fused_forward  # type: ignore[method-assign]
    return had_instance_forward, orig_forward


def _replace_output_logits(out: Any, new_logits: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        return new_logits
    if isinstance(out, SimpleNamespace):
        fields = dict(vars(out))
        fields["logits"] = new_logits
        return SimpleNamespace(**fields)
    if hasattr(out, "logits"):
        # HF ModelOutput subclasses support dict-like item assignment
        try:
            out["logits"] = new_logits
            return out
        except Exception:
            setattr(out, "logits", new_logits)
            return out
    return out


@contextlib.contextmanager
def relp_context(
    model: nn.Module,
    attn_mode: str = "none",
    half_rule: bool = True,
    norm_rule: bool = True,
    act_rule: bool = True,
    *,
    verify_fused_parity: bool = True,
) -> Iterator[dict[str, Any]]:
    """Non-invasive context manager installing exact RelP backward rules on `model`.

    Args:
        model: HF CausalLM (`Llama`, `Gemma2`, `Qwen2`, `Qwen3Moe`, etc.) or synthetic LM.
        attn_mode: `"none"` (standard attention backward) or `"freeze_qk"` (AH-rule detaching Q, K).
        half_rule: If True, apply 50/50 SwiGLU/GeGLU half-rule on `act_fn` and `up_proj`.
        norm_rule: If True, apply LN-rule on every RMSNorm and LayerNorm module.
        act_rule: If True, apply Identity-rule on MLP activations and Gemma-2 final logit softcap.
        verify_fused_parity: If True, assert forward parity on wrapped `fused_3d` MoE experts.

    Yields:
        Metadata dict describing attached hooks / wrapped modules.
    """
    if attn_mode not in VALID_RELP_ATTN_MODES:
        raise ValueError(
            f"Unsupported attn_mode={attn_mode!r}; expected one of {sorted(VALID_RELP_ATTN_MODES)}"
        )

    adapter = inspect_model(model, warn_on_post_norm=False)
    handles: list[Any] = []
    wrapped_fused: list[tuple[nn.Module, bool, Any]] = []
    hooked_norm_ids: set[int] = set()
    hooked_act_ids: set[int] = set()
    hooked_up_ids: set[int] = set()
    hooked_detach_ids: set[int] = set()
    last_raw_logits: list[torch.Tensor | None] = [None]

    def _hook_dense_mlp(mlp_mod: nn.Module) -> None:
        if (act_rule or half_rule) and hasattr(mlp_mod, "act_fn") and isinstance(mlp_mod.act_fn, nn.Module):
            act_mod = mlp_mod.act_fn
            if id(act_mod) not in hooked_act_ids:
                hooked_act_ids.add(id(act_mod))
                act_name = _detect_act_name(act_mod)
                handles.append(
                    act_mod.register_forward_hook(
                        _make_act_hook(act_name, act_rule=act_rule, half_rule=half_rule)
                    )
                )
        if half_rule and hasattr(mlp_mod, "up_proj") and isinstance(mlp_mod.up_proj, nn.Module):
            up_mod = mlp_mod.up_proj
            if id(up_mod) not in hooked_up_ids:
                hooked_up_ids.add(id(up_mod))
                handles.append(up_mod.register_forward_hook(_make_half_rule_hook()))

    def _hook_detach(mod: nn.Module | None) -> None:
        if mod is not None and isinstance(mod, nn.Module) and id(mod) not in hooked_detach_ids:
            hooked_detach_ids.add(id(mod))
            handles.append(mod.register_forward_hook(_make_detach_hook()))

    try:
        # 1. LN-rule on every RMSNorm and LayerNorm module across the model
        if norm_rule:
            rmsnorm_hook = _make_rmsnorm_hook()
            layernorm_hook = _make_layernorm_hook()
            for mod in model.modules():
                if id(mod) in hooked_norm_ids:
                    continue
                cls_low = type(mod).__name__.lower()
                if "rmsnorm" in cls_low:
                    hooked_norm_ids.add(id(mod))
                    handles.append(mod.register_forward_hook(rmsnorm_hook))
                elif isinstance(mod, nn.LayerNorm) or "layernorm" in cls_low:
                    hooked_norm_ids.add(id(mod))
                    handles.append(mod.register_forward_hook(layernorm_hook))

        # 2. MLP / MoE Identity-rule + Half-rule + Router Freeze, and Attention AH-rule
        for spec in adapter.layers:
            if spec.dense_mlp is not None:
                _hook_dense_mlp(spec.dense_mlp)
            if spec.shared_expert is not None:
                _hook_dense_mlp(spec.shared_expert)
                sh_gate = getattr(spec.mlp_block, "shared_expert_gate", None)
                if isinstance(sh_gate, nn.Module):
                    _hook_detach(sh_gate)

            if spec.is_moe:
                # Freeze router weights so expert mixing is linear degree-1 in hidden_states
                _hook_detach(spec.router)
                if spec.experts is not None and _is_fused_3d_moe_experts(spec.experts):
                    had_inst, orig_fwd = _wrap_fused_3d_experts(
                        spec.experts,
                        layer_idx=spec.layer_idx,
                        act_rule=act_rule,
                        half_rule=half_rule,
                        verify_parity=verify_fused_parity,
                    )
                    wrapped_fused.append((spec.experts, had_inst, orig_fwd))
                elif spec.experts_format == "module_list" and isinstance(spec.experts, nn.ModuleList):
                    for exp_mod in spec.experts:
                        _hook_dense_mlp(exp_mod)

            if attn_mode == "freeze_qk" and spec.self_attn is not None:
                _hook_detach(getattr(spec.self_attn, "q_proj", None))
                _hook_detach(getattr(spec.self_attn, "k_proj", None))

        # 3. Gemma-2 final_logit_softcapping Identity-rule on full model.forward()
        softcap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)
        softcap_hooked = False
        if act_rule and softcap is not None and float(softcap) > 0.0 and adapter.lm_head is not None:
            cap_val = float(softcap)

            def _capture_lm_head_raw(module: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                if isinstance(out, torch.Tensor) and out.requires_grad:
                    last_raw_logits[0] = out
                else:
                    last_raw_logits[0] = None

            def _softcap_model_post(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                z_raw = last_raw_logits[0]
                last_raw_logits[0] = None
                if z_raw is None:
                    return out
                logits = out.logits if hasattr(out, "logits") else (out if isinstance(out, torch.Tensor) else None)
                if not isinstance(logits, torch.Tensor) or logits.shape != z_raw.shape:
                    return out
                new_logits = apply_softcap_relp(
                    z_raw,
                    cap_val,
                    act_rule=True,
                    ref_capped_logits=logits,
                )
                return _replace_output_logits(out, new_logits)

            handles.append(adapter.lm_head.register_forward_hook(_capture_lm_head_raw))
            handles.append(model.register_forward_hook(_softcap_model_post))
            softcap_hooked = True

        yield {
            "attn_mode": attn_mode,
            "half_rule": bool(half_rule),
            "norm_rule": bool(norm_rule),
            "act_rule": bool(act_rule),
            "n_norm_hooks": len(hooked_norm_ids),
            "n_act_hooks": len(hooked_act_ids),
            "n_up_hooks": len(hooked_up_ids),
            "n_detach_hooks": len(hooked_detach_ids),
            "n_fused_moe_wrapped": len(wrapped_fused),
            "softcap_hooked": softcap_hooked,
        }
    finally:
        last_raw_logits[0] = None
        for h in reversed(handles):
            h.remove()
        for experts_mod, had_inst, orig_fwd in reversed(wrapped_fused):
            if had_inst:
                experts_mod.forward = orig_fwd  # type: ignore[method-assign]
            elif "forward" in experts_mod.__dict__:
                delattr(experts_mod, "forward")


def verify_relp_euler_conservation(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    target_token_id: int = 0,
    readout_pos: int = -1,
    tol: float = 1e-5,
) -> dict[str, float | bool]:
    """Verify exact forward parity and Euler degree-1 conservation `<h_0, grad_RelP(y)> == y`.

    Runs `model(input_ids)` once untouched and once inside `relp_context(model, attn_mode="freeze_qk")`,
    injecting a leaf tensor at `embed_tokens` output so `<h_0, d^{RelP} y / d h_0>` can be compared
    directly against `y = logits[0, readout_pos, target_token_id]`.
    """
    adapter = inspect_model(model, warn_on_post_norm=False)
    if adapter.embed_tokens is None:
        raise ValueError("Model must expose embed_tokens for Euler conservation verification")

    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    model.eval()
    for p, _ in saved_req:
        p.requires_grad_(False)

    leaf_box: list[torch.Tensor | None] = [None]

    def _capture_leaf(module: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
        leaf = out.detach().clone().requires_grad_(True)
        leaf_box[0] = leaf
        return leaf

    try:
        with torch.no_grad():
            out_ref = model(input_ids)
            logits_ref = (out_ref.logits if hasattr(out_ref, "logits") else out_ref).detach().float()

        emb_handle = adapter.embed_tokens.register_forward_hook(_capture_leaf)
        try:
            with relp_context(model, attn_mode="freeze_qk", half_rule=True, norm_rule=True, act_rule=True):
                with torch.enable_grad():
                    out_relp = model(input_ids)
                    logits_relp = out_relp.logits if hasattr(out_relp, "logits") else out_relp
                    y = logits_relp[0, readout_pos, int(target_token_id)]
                    h0_leaf = leaf_box[0]
                    assert h0_leaf is not None, "Failed to capture embed_tokens leaf"
                    grad_h0 = torch.autograd.grad(y, h0_leaf, allow_unused=False)[0]
        finally:
            emb_handle.remove()

        fwd_max_diff = float((logits_relp.detach().float() - logits_ref).abs().max().item())
        y_val = float(y.detach().float().item())
        euler_dot = float((h0_leaf.detach().float() * grad_h0.detach().float()).sum().item())
        abs_err = abs(euler_dot - y_val)
        rel_err = abs_err / max(abs(y_val), 1e-8)
        passed = math.isfinite(rel_err) and (rel_err < float(tol)) and (fwd_max_diff < float(tol))
        return {
            "y_val": y_val,
            "euler_dot": euler_dot,
            "abs_err": abs_err,
            "rel_err": rel_err,
            "fwd_max_diff": fwd_max_diff,
            "tol": float(tol),
            "passed": bool(passed),
        }
    finally:
        leaf_box[0] = None
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()


__all__ = [
    "VALID_RELP_ATTN_MODES",
    "apply_softcap_relp",
    "relp_context",
    "verify_relp_euler_conservation",
]
