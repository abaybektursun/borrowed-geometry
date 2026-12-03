"""Forced-System PLE-RelP Autograd Engine for Gemma 4 E4B (`google/cellgemma-e4b`).

Extends `studies/attribution_leakage/relp_autograd.py` to handle Gemma 4 E4B's Per-Layer
Embeddings (PLE), cross-layer KV sharing (layers 24..41), `logits_to_keep=1` low-VRAM
readouts, and dual-input `(inputs_embeds, per_layer_inputs)` forward semantics verified
against `transformers 5.22.2` `modeling_gemma4.py`.

Exact PLE computation inside `Gemma4TextDecoderLayer.forward`:
    residual = hidden_states
    hidden_states = self.per_layer_input_gate(hidden_states)
    hidden_states = self.act_fn(hidden_states)
    hidden_states = hidden_states * per_layer_input
    hidden_states = self.per_layer_projection(hidden_states)
    hidden_states = self.post_per_layer_input_norm(hidden_states)
    hidden_states = residual + hidden_states
    hidden_states *= self.layer_scalar

Under `ple_mode="half_rule"` + `attn_mode="freeze_qk"`, forward outputs are bit-exact and
backward relevance obeys exact joint Euler degree-1 conservation:
    <h_0, d^{PLE-RelP} y / d h_0> + <p_tok, d^{PLE-RelP} y / d p_tok> == y.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import pathlib
import sys
from typing import Any, Iterator

import torch
import torch.nn as nn

from studies.cellgemma_workspace.schema import EulerVerificationRecord, KVBoundaryLayerRecord


def _load_relp_autograd_module():
    """Load `studies/attribution_leakage/relp_autograd.py` directly without eager `__init__` deps."""
    mod_name = "_cw_relp_autograd"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    relp_path = pathlib.Path(__file__).resolve().parents[1] / "attribution_leakage" / "relp_autograd.py"
    if not relp_path.exists():
        raise FileNotFoundError(f"Expected shared RelP engine at {relp_path}")
    spec = importlib.util.spec_from_file_location(mod_name, relp_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to construct module spec for {relp_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_RELP_MOD = _load_relp_autograd_module()
_detect_act_name = _RELP_MOD._detect_act_name
_make_act_hook = _RELP_MOD._make_act_hook
_make_detach_hook = _RELP_MOD._make_detach_hook
relp_context = _RELP_MOD.relp_context

VALID_PLE_MODES: frozenset[str] = frozenset({"half_rule", "residual_only", "forcing_only", "none"})


def _get_text_backbone(model: nn.Module) -> nn.Module:
    """Return `Gemma4TextModel` backbone from `Gemma4ForCausalLM`, `Gemma4ForConditionalGeneration`, or direct backbone."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model
        if hasattr(inner, "layers"):
            return inner
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Unsupported model structure for PLE-RelP: {type(model).__name__}")


def _make_ple_input_pre_hook(mode: str):
    """Rewrite `per_layer_input` entering `Gemma4TextDecoderLayer.forward` without altering forward values."""

    def _transform_pli(pli: torch.Tensor) -> torch.Tensor:
        if not pli.requires_grad:
            return pli
        if mode == "half_rule":
            return 0.5 * pli + 0.5 * pli.detach()
        if mode == "residual_only":
            return pli.detach()
        if mode == "forcing_only":
            return pli
        return pli

    def _pre_hook(
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        if len(args) >= 2 and isinstance(args[1], torch.Tensor):
            new_args = (args[0], _transform_pli(args[1]), *args[2:])
            return new_args, kwargs
        if "per_layer_input" in kwargs and isinstance(kwargs["per_layer_input"], torch.Tensor):
            new_kwargs = dict(kwargs)
            new_kwargs["per_layer_input"] = _transform_pli(kwargs["per_layer_input"])
            return args, new_kwargs
        return None

    return _pre_hook


@contextlib.contextmanager
def ple_relp_context(
    model: nn.Module,
    *,
    attn_mode: str = "freeze_qk",
    ple_mode: str = "half_rule",
    half_rule: bool = True,
    norm_rule: bool = True,
    act_rule: bool = True,
    verify_fused_parity: bool = True,
) -> Iterator[dict[str, Any]]:
    """Install exact RelP + Gemma 4 PLE backward rules on `model`.

    NOTE: Never pass `labels=...` to `model.forward()` inside `ple_relp_context`, because HF
    computes loss before `relp_context`'s post-forward softcap hook executes.

    Args:
        model: `Gemma4ForCausalLM` (real `google/cellgemma-e4b` or synthetic mini Gemma 4).
        attn_mode: `"freeze_qk"` (AH-rule, Euler-conserving) or `"none"`.
        ple_mode:
            - `"half_rule"`: Identity-rule + 0.5 half-rule on `layer.act_fn`, 0.5 half-rule on
              `per_layer_input`. Conserves joint Euler degree-1 homogeneity across `(h_0, p_tok)`.
            - `"residual_only"`: Identity-rule on `layer.act_fn`, detaches `per_layer_input` (`p^(l)`),
              blocking both `p_tok` and `p_ctx(h_0)` through the PLE branch.
            - `"forcing_only"`: Detaches `layer.act_fn` while keeping `per_layer_input` linear
              (note: the main residual skip `h'` remains differentiable w.r.t. `h_0`).
            - `"none"`: Leaves PLE unpatched (matches stock `relp_context` for A/B testing).
    """
    if ple_mode not in VALID_PLE_MODES:
        raise ValueError(f"Unsupported ple_mode={ple_mode!r}; expected one of {sorted(VALID_PLE_MODES)}")

    backbone = _get_text_backbone(model)
    ple_handles: list[Any] = []
    n_ple_act_hooks = 0
    n_ple_pre_hooks = 0

    with relp_context(
        model,
        attn_mode=attn_mode,
        half_rule=half_rule,
        norm_rule=norm_rule,
        act_rule=act_rule,
        verify_fused_parity=verify_fused_parity,
    ) as base_meta:
        try:
            if ple_mode != "none":
                pre_hook_fn = _make_ple_input_pre_hook(ple_mode)
                for layer in backbone.layers:
                    if not getattr(layer, "hidden_size_per_layer_input", 0):
                        continue
                    act_mod = getattr(layer, "act_fn", None)
                    if isinstance(act_mod, nn.Module):
                        if ple_mode == "forcing_only":
                            ple_handles.append(act_mod.register_forward_hook(_make_detach_hook()))
                        else:
                            act_name = _detect_act_name(act_mod)
                            ple_handles.append(
                                act_mod.register_forward_hook(
                                    _make_act_hook(
                                        act_name,
                                        act_rule=act_rule,
                                        half_rule=(ple_mode == "half_rule"),
                                    )
                                )
                            )
                        n_ple_act_hooks += 1
                    ple_handles.append(layer.register_forward_pre_hook(pre_hook_fn, with_kwargs=True))
                    n_ple_pre_hooks += 1

            meta = dict(base_meta)
            meta.update(
                {
                    "ple_mode": ple_mode,
                    "n_ple_act_hooks": n_ple_act_hooks,
                    "n_ple_pre_hooks": n_ple_pre_hooks,
                }
            )
            yield meta
        finally:
            for h in reversed(ple_handles):
                h.remove()


def prepare_gemma4_ple_leaves(
    model: nn.Module,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build differentiable `(inputs_embeds, per_layer_inputs)` leaves avoiding HF's exact-equality trap."""
    backbone = _get_text_backbone(model)
    with torch.no_grad():
        h0 = backbone.embed_tokens(input_ids).detach().clone()
        if getattr(backbone, "hidden_size_per_layer_input", 0):
            p_tok = backbone.get_per_layer_inputs(input_ids).detach().clone()
        else:
            p_tok = None
    h0.requires_grad_(True)
    if p_tok is not None:
        p_tok.requires_grad_(True)
    return h0, p_tok


def compute_uncancelled_ple_share(
    h0_leaf: torch.Tensor,
    grad_h0: torch.Tensor | None,
    p_tok_leaf: torch.Tensor | None,
    grad_ptok: torch.Tensor | None,
) -> float:
    """Compute sign-cancellation-free PLE relevance share from token-layer L1 energies.

    Specifically:
        L1_res = sum_t |<h0[t], grad_h0[t]>|
        L1_ple = sum_{t, l} |<p_tok[t, l], grad_ptok[t, l]>|
        share  = L1_ple / (L1_res + L1_ple).
    """
    l1_res = (
        float((h0_leaf.detach().float() * grad_h0.detach().float()).sum(dim=-1).abs().sum().item())
        if grad_h0 is not None
        else 0.0
    )
    l1_ple = (
        float((p_tok_leaf.detach().float() * grad_ptok.detach().float()).sum(dim=-1).abs().sum().item())
        if (p_tok_leaf is not None and grad_ptok is not None)
        else 0.0
    )
    denom = l1_res + l1_ple
    return l1_ple / denom if denom > 1e-12 else 0.0


def verify_ple_euler_conservation(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    target_token_id: int = 0,
    readout_pos: int = -1,
    ple_mode: str = "half_rule",
    attn_mode: str = "freeze_qk",
    tol: float = 1e-5,
    fwd_tol: float | None = None,
) -> EulerVerificationRecord:
    """Verify forward parity and joint Euler conservation `<h_0, g_h0> + <p_tok, g_ptok> == y`.

    Uses `logits_to_keep=1` when `readout_pos == -1` to avoid materializing full `[1, T, V]`
    (282,240 vocab) logits across `apply_softcap_relp` (a >4,000x logit VRAM reduction on E4B).
    """
    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    model.eval()
    for p, _ in saved_req:
        p.requires_grad_(False)

    eff_fwd_tol = float(tol) if fwd_tol is None else float(fwd_tol)
    use_keep_last = int(readout_pos) == -1
    fwd_kwargs: dict[str, Any] = {"use_cache": False}
    if use_keep_last:
        fwd_kwargs["logits_to_keep"] = 1

    try:
        with torch.no_grad():
            out_ref = model(input_ids=input_ids, **fwd_kwargs)
            ref_slice = out_ref.logits[0, -1 if use_keep_last else readout_pos].detach().float()
            del out_ref

        h0_leaf, p_tok_leaf = prepare_gemma4_ple_leaves(model, input_ids)
        with ple_relp_context(
            model,
            attn_mode=attn_mode,
            ple_mode=ple_mode,
            half_rule=True,
            norm_rule=True,
            act_rule=True,
        ):
            with torch.enable_grad():
                out_relp = model(
                    inputs_embeds=h0_leaf,
                    per_layer_inputs=p_tok_leaf,
                    **fwd_kwargs,
                )
                relp_slice = out_relp.logits[0, -1 if use_keep_last else readout_pos]
                y = relp_slice[int(target_token_id)]
                targets = [h0_leaf] + ([p_tok_leaf] if p_tok_leaf is not None else [])
                grads = torch.autograd.grad(y, targets, allow_unused=True)

        grad_h0 = grads[0]
        grad_ptok = grads[1] if p_tok_leaf is not None else None
        res_euler = (
            float((h0_leaf.detach().float() * grad_h0.detach().float()).sum().item())
            if grad_h0 is not None
            else 0.0
        )
        ple_euler = (
            float((p_tok_leaf.detach().float() * grad_ptok.detach().float()).sum().item())
            if (p_tok_leaf is not None and grad_ptok is not None)
            else 0.0
        )
        total_euler = res_euler + ple_euler
        y_val = float(y.detach().float().item())
        fwd_max_diff = float((relp_slice.detach().float() - ref_slice).abs().max().item())
        abs_err = abs(total_euler - y_val)
        rel_err = abs_err / max(abs(y_val), 1e-8)
        ple_share_l1 = compute_uncancelled_ple_share(h0_leaf, grad_h0, p_tok_leaf, grad_ptok)
        passed = math.isfinite(rel_err) and (rel_err < float(tol)) and (fwd_max_diff < eff_fwd_tol)

        return EulerVerificationRecord(
            ple_mode=ple_mode,
            attn_mode=attn_mode,
            dtype=str(h0_leaf.dtype).replace("torch.", ""),
            y_val=y_val,
            residual_euler=res_euler,
            ple_euler=ple_euler,
            total_euler=total_euler,
            abs_err=abs_err,
            rel_err=rel_err,
            fwd_max_diff=fwd_max_diff,
            ple_relevance_share_l1=ple_share_l1,
            tol=float(tol),
            fwd_tol=eff_fwd_tol,
            passed=bool(passed),
        )
    finally:
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()


def audit_kv_sharing_boundary(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    source_pos: int = 0,
    target_pos: int = -1,
    n_probes: int = 4,
    seed: int = 0,
    use_ple_relp: bool = True,
) -> list[KVBoundaryLayerRecord]:
    """Measure exact cross-position (`source_pos -> target_pos`) vs same-position Jacobian norms per layer.

    Captures each layer input `h_in^(l)` (and `v_proj` output on non-shared layers). On Gemma 4
    E4B, cross-position Frobenius norms MUST vanish identically for every KV-shared layer
    `l >= L - num_kv_shared_layers` whenever `source_pos != target_pos`.
    """
    backbone = _get_text_backbone(model)
    seq_len = int(input_ids.shape[1])
    t_pos = target_pos if target_pos >= 0 else seq_len + target_pos
    s_pos = source_pos if source_pos >= 0 else seq_len + source_pos
    if not (0 <= s_pos < seq_len and 0 <= t_pos < seq_len):
        raise ValueError(f"Invalid positions s_pos={s_pos}, t_pos={t_pos} for seq_len={seq_len}")

    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    model.eval()
    for p, _ in saved_req:
        p.requires_grad_(False)

    num_layers = len(backbone.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * num_layers))
    captured: list[torch.Tensor | None] = [None] * num_layers
    captured_v: list[torch.Tensor | None] = [None] * num_layers
    handles: list[Any] = []

    def _make_capture(idx: int):
        def _pre_hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
            if not args or not isinstance(args[0], torch.Tensor):
                return None
            h_in = args[0] + 0.0
            h_in.retain_grad()
            captured[idx] = h_in
            return (h_in, *args[1:]), kwargs

        return _pre_hook

    def _make_v_capture(idx: int):
        def _v_hook(module: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            if isinstance(out, torch.Tensor) and out.requires_grad:
                v_out = out + 0.0
                v_out.retain_grad()
                captured_v[idx] = v_out
                return v_out
            return out

        return _v_hook

    try:
        for i, layer in enumerate(backbone.layers):
            handles.append(layer.register_forward_pre_hook(_make_capture(i), with_kwargs=True))
            v_proj = getattr(getattr(layer, "self_attn", None), "v_proj", None)
            if isinstance(v_proj, nn.Module):
                handles.append(v_proj.register_forward_hook(_make_v_capture(i)))

        cross_sq = [0.0] * num_layers
        same_sq = [0.0] * num_layers
        v_cross_sq = [0.0] * num_layers
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        ctx = (
            ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule")
            if use_ple_relp
            else contextlib.nullcontext()
        )
        with ctx:
            for _ in range(int(n_probes)):
                for i in range(num_layers):
                    captured[i] = None
                    captured_v[i] = None
                h0_leaf, p_tok_leaf = prepare_gemma4_ple_leaves(model, input_ids)
                with torch.enable_grad():
                    out_backbone = backbone(
                        inputs_embeds=h0_leaf,
                        per_layer_inputs=p_tok_leaf,
                        use_cache=False,
                    )
                    h_final = out_backbone.last_hidden_state[0, t_pos]
                    probe = (
                        torch.randint(0, 2, h_final.shape, generator=gen, dtype=torch.int8)
                        .to(device=h_final.device, dtype=torch.float32)
                        .mul_(2.0)
                        .sub_(1.0)
                    )
                    scalar = (h_final.float() * probe).sum()
                    scalar.backward()

                for i in range(num_layers):
                    t = captured[i]
                    assert t is not None, f"Layer {i} hidden state was not captured"
                    g = t.grad
                    if g is not None:
                        g_f = g.detach().float()
                        cross_sq[i] += float(g_f[0, s_pos].pow(2).sum().item())
                        same_sq[i] += float(g_f[0, t_pos].pow(2).sum().item())
                    tv = captured_v[i]
                    if tv is not None and tv.grad is not None:
                        gv_f = tv.grad.detach().float()
                        v_cross_sq[i] += float(gv_f[0, s_pos].pow(2).sum().item())

        records: list[KVBoundaryLayerRecord] = []
        for i, layer in enumerate(backbone.layers):
            is_shared = bool(getattr(layer.self_attn, "is_kv_shared_layer", False))
            records.append(
                KVBoundaryLayerRecord(
                    layer_idx=i,
                    layer_type=str(layer_types[i]),
                    is_kv_shared=is_shared,
                    cross_pos_jac_frob=math.sqrt(cross_sq[i] / max(int(n_probes), 1)),
                    same_pos_jac_frob=math.sqrt(same_sq[i] / max(int(n_probes), 1)),
                    v_write_cross_pos_frob=math.sqrt(v_cross_sq[i] / max(int(n_probes), 1)),
                )
            )
        return records
    finally:
        for h in reversed(handles):
            h.remove()
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()


def audit_global_funnel_share(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    source_pos: int | tuple[int, int] = 0,
    target_pos: int = -1,
    n_probes: int = 4,
    seed: int = 0,
    use_ple_relp: bool = True,
    include_ple: bool = True,
) -> dict[str, float]:
    """Exact forward-preserving path decomposition separating global-layer routing from sliding multi-hop.

    Detaches BOTH `v_proj` and `k_proj` on every `full_attention` layer in the sliding-only pass
    so forward activations stay bit-exact while zero gradient can cross any global attention layer
    (even when `use_ple_relp=False`). Supports a single `source_pos` int or `[start, end)` span tuple,
    and differentiates jointly over `(h_0, p_tok)` when `include_ple=True`.

    Reports `full_cross_frob`, `global_path_frob`, `sliding_only_frob`,
    `global_funnel_energy_share = 1 - sliding_only^2 / full^2`, `global_over_full_energy_ratio`,
    and `cos_global_sliding` (exposing any destructive interference).
    """
    backbone = _get_text_backbone(model)
    seq_len = int(input_ids.shape[1])
    t_pos = target_pos if target_pos >= 0 else seq_len + target_pos
    if isinstance(source_pos, tuple):
        s_start, s_end = source_pos
        if not (0 <= s_start < s_end <= seq_len):
            raise ValueError(f"Invalid source span ({s_start}, {s_end}) for seq_len={seq_len}")
    else:
        s_idx = source_pos if source_pos >= 0 else seq_len + source_pos
        if not (0 <= s_idx < seq_len):
            raise ValueError(f"Invalid source_pos={s_idx} for seq_len={seq_len}")
        s_start, s_end = s_idx, s_idx + 1
    if not (0 <= t_pos < seq_len):
        raise ValueError(f"Invalid target_pos={t_pos} for seq_len={seq_len}")

    num_layers = len(backbone.layers)
    layer_types = list(getattr(model.config, "layer_types", ["full_attention"] * num_layers))

    was_training = model.training
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    model.eval()
    for p, _ in saved_req:
        p.requires_grad_(False)

    def _run_grad(detach_global_kv: bool) -> list[torch.Tensor]:
        handles: list[Any] = []
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        grads: list[torch.Tensor] = []
        try:
            if detach_global_kv:
                for i, layer in enumerate(backbone.layers):
                    if layer_types[i] == "full_attention":
                        attn = getattr(layer, "self_attn", None)
                        for proj_name in ("v_proj", "k_proj"):
                            proj = getattr(attn, proj_name, None)
                            if isinstance(proj, nn.Module):
                                handles.append(proj.register_forward_hook(_make_detach_hook()))
            ctx = (
                ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule")
                if use_ple_relp
                else contextlib.nullcontext()
            )
            with ctx:
                for _ in range(int(n_probes)):
                    h0_leaf, p_tok_leaf = prepare_gemma4_ple_leaves(model, input_ids)
                    want_ple = include_ple and (p_tok_leaf is not None)
                    if not want_ple and p_tok_leaf is not None:
                        p_tok_leaf = p_tok_leaf.detach()
                    with torch.enable_grad():
                        out_b = backbone(
                            inputs_embeds=h0_leaf,
                            per_layer_inputs=p_tok_leaf,
                            use_cache=False,
                        )
                        h_final = out_b.last_hidden_state[0, t_pos]
                        probe = (
                            torch.randint(0, 2, h_final.shape, generator=gen, dtype=torch.int8)
                            .to(device=h_final.device, dtype=torch.float32)
                            .mul_(2.0)
                            .sub_(1.0)
                        )
                        scalar = (h_final.float() * probe).sum()
                        targets = [h0_leaf] + ([p_tok_leaf] if want_ple else [])
                        raw_grads = torch.autograd.grad(scalar, targets, allow_unused=True)

                    gh0 = (
                        raw_grads[0].detach().float()[0, s_start:s_end].reshape(-1)
                        if raw_grads[0] is not None
                        else torch.zeros_like(h0_leaf[0, s_start:s_end].detach().float().reshape(-1))
                    )
                    if want_ple:
                        assert p_tok_leaf is not None
                        gp = (
                            raw_grads[1].detach().float()[0, s_start:s_end].reshape(-1)
                            if raw_grads[1] is not None
                            else torch.zeros_like(p_tok_leaf[0, s_start:s_end].detach().float().reshape(-1))
                        )
                        grads.append(torch.cat([gh0, gp], dim=0))
                    else:
                        grads.append(gh0)
            return grads
        finally:
            for h in reversed(handles):
                h.remove()

    try:
        g_full = _run_grad(detach_global_kv=False)
        g_slide = _run_grad(detach_global_kv=True)
        n_p = max(int(n_probes), 1)
        full_sq = sum(float(g.pow(2).sum().item()) for g in g_full) / n_p
        slide_sq = sum(float(g.pow(2).sum().item()) for g in g_slide) / n_p
        glob_sq = sum(float((gf - gs).pow(2).sum().item()) for gf, gs in zip(g_full, g_slide)) / n_p
        dot_gs = sum(float(((gf - gs) * gs).sum().item()) for gf, gs in zip(g_full, g_slide)) / n_p
        full_frob = math.sqrt(full_sq)
        slide_frob = math.sqrt(slide_sq)
        glob_frob = math.sqrt(glob_sq)
        denom_cos = glob_frob * slide_frob
        cos_gs = (dot_gs / denom_cos) if denom_cos > 1e-12 else 0.0
        return {
            "full_cross_frob": full_frob,
            "global_path_frob": glob_frob,
            "sliding_only_frob": slide_frob,
            "global_funnel_energy_share": 1.0 - (slide_sq / max(full_sq, 1e-12)),
            "global_over_full_energy_ratio": glob_sq / max(full_sq, 1e-12),
            "cos_global_sliding": cos_gs,
        }
    finally:
        for p, req in saved_req:
            p.requires_grad_(req)
        if was_training:
            model.train()


def build_synthetic_gemma4_e4b(
    *,
    vocab_size: int = 256,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 12,
    sliding_window: int = 8,
    num_kv_shared_layers: int = 6,
    hidden_size_per_layer_input: int = 16,
    final_logit_softcapping: float = 30.0,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Instantiate a real mini `Gemma4ForCausalLM` mirroring `google/cellgemma-e4b`'s exact topology."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    if num_hidden_layers % 6 != 0:
        raise ValueError(f"num_hidden_layers must be a multiple of 6 for 5:1 ratio, got {num_hidden_layers}")
    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * (num_hidden_layers // 6)

    torch.manual_seed(int(seed))
    cfg = Gemma4TextConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_hidden_layers=int(num_hidden_layers),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=max(16, int(hidden_size) // 4),
        global_head_dim=max(32, int(hidden_size) // 2),
        sliding_window=int(sliding_window),
        layer_types=layer_types,
        num_kv_shared_layers=int(num_kv_shared_layers),
        hidden_size_per_layer_input=int(hidden_size_per_layer_input),
        vocab_size_per_layer_input=int(vocab_size),
        final_logit_softcapping=float(final_logit_softcapping),
        tie_word_embeddings=True,
        attention_k_eq_v=False,
    )
    model = Gemma4ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        for idx, layer in enumerate(model.model.layers):
            layer.layer_scalar.fill_(0.95 + 0.01 * (idx % 5))
    return model


__all__ = [
    "VALID_PLE_MODES",
    "audit_global_funnel_share",
    "audit_kv_sharing_boundary",
    "build_synthetic_gemma4_e4b",
    "compute_uncancelled_ple_share",
    "ple_relp_context",
    "prepare_gemma4_ple_leaves",
    "verify_ple_euler_conservation",
]
