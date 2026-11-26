"""Donor-only Jacobian-lens (J-lens / jmech) attribution & compact donor bundle export.

Computes exact within-relation donor logit margin:
    M_A(x) = logit_A(y* | x) - logsumexp_{y' in Y_rel \\ {y*}} logit_A(y' | x)
in fp32, runs ONE backward pass with frozen parameters to obtain exact residual-stream
gradients g_{l, t} = dM_A / dx_{l+1, t}, and computes:
    - attr_jlens(j)         = (a_j - a_null_j) * <g_{l, t}, W_down[:, j]>
    - attr_jlens_abs(j)     = |attr_jlens(j)|
    - attr_act_wnorm(j)     = |a_j - a_null_j| * ||W_down[:, j]||_2
    - attr_direct_unembed(j)= (a_j - a_null_j) * <W_U[y*] - mean(W_U[Y_rel\\{y*}]), W_down[:, j]>
    - attr_rot_q2pi(q)      = (Q_{2Pi}(a - a_null))_q * (Q_{2Pi}(W_down^T g))_q
    - attr_svd_jlens(q)     = sigma_q * <g, u_q> * (v_q^T (a - a_null))

Also exports compact donor graft bundles (<50 MB default) so the Donor model can be
completely freed from GPU VRAM before loading the Recipient model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .cache import atomic_save_torch
from .hooks import DonorSlice, compute_svd_rank_share_k, make_q2pi_transform
from .models import ModelAdapter, inspect_model


def _ensure_adapter(model_or_adapter: nn.Module | ModelAdapter) -> ModelAdapter:
    if isinstance(model_or_adapter, ModelAdapter):
        return model_or_adapter
    return inspect_model(model_or_adapter, warn_on_post_norm=False)


def compute_within_relation_margin(
    logits_at_ans: torch.Tensor,
    gold_token_id: int,
    candidate_token_ids: Sequence[int],
) -> torch.Tensor:
    """Exact fp32 within-relation logit margin M_A = logit(y*) - logsumexp_{y' != y*} logit(y')."""
    logits_fp32 = logits_at_ans.float()
    if logits_fp32.ndim == 2:
        if logits_fp32.shape[0] != 1:
            raise ValueError(f"Expected single-item logits [V] or [1, V], got {tuple(logits_fp32.shape)}")
        logits_fp32 = logits_fp32[0]
    if logits_fp32.ndim != 1:
        raise ValueError(f"Expected 1D vocab logits, got shape {tuple(logits_fp32.shape)}")

    vocab_size = int(logits_fp32.shape[0])
    gold_id = int(gold_token_id)
    if not (0 <= gold_id < vocab_size):
        raise IndexError(f"gold_token_id={gold_id} out of vocab range [0, {vocab_size})")

    # Deduplicate candidate ids while excluding gold_id
    other_ids = sorted({int(c) for c in candidate_token_ids if int(c) != gold_id})
    if not other_ids:
        raise ValueError(
            f"candidate_token_ids must contain at least one candidate != gold_token_id ({gold_id})"
        )
    if other_ids[0] < 0 or other_ids[-1] >= vocab_size:
        raise IndexError(f"candidate_token_ids out of vocab range [0, {vocab_size})")

    idx_other = torch.tensor(other_ids, device=logits_fp32.device, dtype=torch.long)
    gold_logit = logits_fp32[gold_id]
    lse_other = torch.logsumexp(logits_fp32.index_select(0, idx_other), dim=0)
    return gold_logit - lse_other


@torch.no_grad()
def compute_null_subject_baseline(
    model: nn.Module | ModelAdapter,
    null_input_ids_list: Sequence[torch.Tensor],
    layers: Sequence[int],
    positions_list: Sequence[int | Sequence[int]],
    device: torch.device | str | None = None,
) -> dict[int, torch.Tensor]:
    """Compute mean donor MLP activation a_null_mean[l] in fp32 over N_null distractor prompts.

    Supports either a single int position per null prompt (returns `[d_act]`) OR a sequence of P
    positions per null prompt such as `[t_subj, t_ans]` for `band_dual_stage` (returns `[P, d_act]`).
    """
    if len(null_input_ids_list) == 0:
        raise ValueError("null_input_ids_list must be non-empty")
    if len(null_input_ids_list) != len(positions_list):
        raise ValueError(
            f"len(null_input_ids_list)={len(null_input_ids_list)} != len(positions_list)={len(positions_list)}"
        )
    adapter = _ensure_adapter(model)
    layer_list = [int(l) for l in layers]
    if device is None:
        device = next(adapter.model.parameters()).device
    target_device = torch.device(device)

    sums: dict[int, torch.Tensor] = {}
    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    for l_idx in layer_list:
        spec = adapter.get_layer(l_idx)
        if spec.dense_mlp is None:
            raise ValueError(f"Donor layer {l_idx} is '{spec.kind}'; dense MLP required for J-lens baseline")

        def _pre(mod: nn.Module, args: tuple[Any, ...], li: int = l_idx) -> None:
            captured[li] = args[0].detach().float()

        handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_pre))

    was_training = adapter.model.training
    adapter.model.eval()
    try:
        n_null = len(null_input_ids_list)
        for inp, pos_spec in zip(null_input_ids_list, positions_list):
            if inp.ndim == 1:
                inp_2d = inp.unsqueeze(0).to(device=target_device, dtype=torch.long)
            else:
                inp_2d = inp.to(device=target_device, dtype=torch.long)
            if inp_2d.shape[0] != 1:
                raise ValueError(f"Expected single sequence per null prompt, got shape {tuple(inp_2d.shape)}")
            seq_len = int(inp_2d.shape[1])

            multi_pos = not isinstance(pos_spec, int)
            raw_ps = [int(p) for p in pos_spec] if multi_pos else [int(pos_spec)]
            norm_ps = [p if p >= 0 else seq_len + p for p in raw_ps]
            for p in norm_ps:
                if not (0 <= p < seq_len):
                    raise IndexError(f"Null prompt position {p} out of bounds for seq_len={seq_len}")
            p_idx_t = torch.tensor(norm_ps, device=target_device, dtype=torch.long)

            captured.clear()
            adapter.model(input_ids=inp_2d)
            for l_idx in layer_list:
                a_t = captured[l_idx]
                a_2d = a_t[0] if a_t.ndim == 3 else a_t
                sel = a_2d.index_select(0, p_idx_t)  # [P, d_act]
                vec_cpu = sel.cpu() if multi_pos else sel[0].cpu()
                if l_idx not in sums:
                    sums[l_idx] = vec_cpu.clone()
                else:
                    if sums[l_idx].shape != vec_cpu.shape:
                        raise ValueError(
                            f"Inconsistent null position count at layer {l_idx}: "
                            f"{tuple(sums[l_idx].shape)} vs {tuple(vec_cpu.shape)}"
                        )
                    sums[l_idx].add_(vec_cpu)

        return {l_idx: (sums[l_idx] / float(n_null)) for l_idx in layer_list}
    finally:
        for h in reversed(handles):
            h.remove()
        if was_training:
            adapter.model.train()


def compute_donor_jlens_attrib(
    model: nn.Module | ModelAdapter,
    input_ids: torch.Tensor,
    gold_token_id: int,
    candidate_token_ids: Sequence[int],
    layers: Sequence[int],
    positions: int | Sequence[int],
    ans_pos: int = -1,
    a_null_by_layer: dict[int, torch.Tensor] | None = None,
    allow_zero_baseline: bool = False,
    compute_rot_q2pi: bool = True,
    compute_svd: bool = True,
    svd_space: str = "donor",
    R_by_layer: dict[int, torch.Tensor] | None = None,
    s_push_by_layer: dict[int, float] | None = None,
    svd_cache_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    svd_recip_cache_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    orth_seed: int = 0,
    top_k_max: int = 1024,
    aggregate_positions: str = "max",
) -> dict[str, Any]:
    """Run 1 backward pass on Donor A to compute exact fp32 J-lens and diagnostic attributions.

    Args:
        model: Donor causal LM (or ModelAdapter). Parameters are frozen during backward.
        input_ids: Token IDs of shape [1, T] or [T].
        gold_token_id: Donor first-token ID of gold answer y*.
        candidate_token_ids: Relation candidate first-token IDs Y_rel.
        layers: Donor layer indices l_A to attribute simultaneously in ONE backward pass.
        positions: Token position(s) t in {t_subj} or [t_subj, t_ans] to attribute.
        ans_pos: Token position whose logits predict y* (default -1, last prompt token).
        a_null_by_layer: Dict[l_A -> Tensor[d_act] or Tensor[P, d_act]] of null-subject mean
            activations (supports separate per-position baselines for band_dual_stage!).
            Required unless `allow_zero_baseline=True` is explicitly passed.
        allow_zero_baseline: Must be True to explicitly allow zero baseline when a_null is absent.
        compute_rot_q2pi: Whether to compute Q_{2Pi}-basis J-lens scores.
        compute_svd: Whether to compute SVD-basis J-lens scores.
        svd_space: 'donor' (SVD of W_down_A), 'recipient' (SVD of s_push * R @ W_down_A), or 'both'.
        R_by_layer: Required when svd_space in ('recipient', 'both'): dict[l_A -> R [d_B, d_A]].
        s_push_by_layer: Optional dict[l_A -> float] pushforward scales (defaults to 1.0).
        svd_cache_by_layer: Optional precomputed donor-space {l_A: (U, S, Vh)}.
        svd_recip_cache_by_layer: Optional precomputed recipient-space {l_A: (U, S, Vh)}.
        orth_seed: Seed for Q_{2Pi} (must match ParallelDonorGraft.orth_seed!).
        top_k_max: Number of top indices to pre-extract per metric.
        aggregate_positions: 'max' (SPEC §1.4 for dual-stage) or 'sum' across multiple positions.

    Returns:
        Dict with margin, gold_logit, model_dtype, and per_layer attribution vectors/top-k indices (CPU fp32).
    """
    if aggregate_positions not in ("max", "sum"):
        raise ValueError(f"aggregate_positions must be 'max' or 'sum', got '{aggregate_positions}'")
    if svd_space not in ("donor", "recipient", "both"):
        raise ValueError(f"svd_space must be 'donor', 'recipient', or 'both', got '{svd_space}'")
    if compute_svd and svd_space in ("recipient", "both") and R_by_layer is None:
        raise ValueError(f"svd_space='{svd_space}' requires R_by_layer")
    if a_null_by_layer is None and not allow_zero_baseline:
        raise ValueError(
            "a_null_by_layer is required for counterfactual J-lens attribution; "
            "pass allow_zero_baseline=True explicitly if zero baseline is intended."
        )
    adapter = _ensure_adapter(model)
    layer_list = sorted({int(l) for l in layers})
    if not layer_list:
        raise ValueError("layers must be non-empty")

    if input_ids.ndim == 1:
        inp_2d = input_ids.unsqueeze(0)
    elif input_ids.ndim == 2 and input_ids.shape[0] == 1:
        inp_2d = input_ids
    else:
        raise ValueError(f"Expected input_ids shape [T] or [1, T], got {tuple(input_ids.shape)}")

    first_param = next(adapter.model.parameters())
    device = first_param.device
    model_dtype = str(first_param.dtype)
    inp_2d = inp_2d.to(device=device, dtype=torch.long)
    seq_len = int(inp_2d.shape[1])

    pos_raw = [int(positions)] if isinstance(positions, int) else [int(p) for p in positions]
    pos_list = [p if p >= 0 else seq_len + p for p in pos_raw]
    for p in pos_list:
        if not (0 <= p < seq_len):
            raise IndexError(f"Position {p} out of bounds for seq_len={seq_len}")
    pos_idx_t = torch.tensor(pos_list, device=device, dtype=torch.long)

    ans_p = int(ans_pos) if int(ans_pos) >= 0 else seq_len + int(ans_pos)
    if not (0 <= ans_p < seq_len):
        raise IndexError(f"ans_pos={ans_pos} out of bounds for seq_len={seq_len}")

    # Temporarily freeze all model parameters so backward computes ONLY activation gradients.
    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    for p_mod in adapter.model.parameters():
        saved_req_grad.append((p_mod, p_mod.requires_grad))
        p_mod.requires_grad_(False)

    act_by_layer: dict[int, torch.Tensor] = {}
    grad_by_layer: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    was_training = adapter.model.training
    adapter.model.eval()

    try:
        # Enable autograd graph starting at the earliest attributed layer input (zero overhead before it!).
        earliest_spec = adapter.get_layer(layer_list[0])

        def _enable_grad_pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if args and isinstance(args[0], torch.Tensor):
                hs = args[0]
                if not hs.requires_grad:
                    hs = hs.detach().requires_grad_(True)
                return (hs, *args[1:]), kwargs
            if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                hs = kwargs["hidden_states"]
                if not hs.requires_grad:
                    new_kw = dict(kwargs)
                    new_kw["hidden_states"] = hs.detach().requires_grad_(True)
                    return args, new_kw
            return args, kwargs

        handles.append(earliest_spec.layer.register_forward_pre_hook(_enable_grad_pre, with_kwargs=True))

        # Capture post-gating activations a_l and register exact gradient hook on MLP output
        for l_idx in layer_list:
            spec = adapter.get_layer(l_idx)
            if spec.dense_mlp is None:
                raise ValueError(
                    f"Donor layer {l_idx} is '{spec.kind}'; dense MLP required for compute_donor_jlens_attrib"
                )

            def _capture_a(mod: nn.Module, args: tuple[Any, ...], li: int = l_idx) -> None:
                a_t = args[0].detach().to(torch.float32)
                if a_t.ndim == 3:
                    a_sel = a_t[0].index_select(0, pos_idx_t)  # [P, d_act]
                else:
                    a_sel = a_t.index_select(0, pos_idx_t)
                act_by_layer[li] = a_sel.cpu()

            def _hook_mlp_out(mod: nn.Module, inp: Any, out: Any, li: int = l_idx) -> None:
                out_t = out[0] if isinstance(out, tuple) else out
                if not out_t.requires_grad:
                    raise RuntimeError(f"MLP output at layer {li} does not require grad")

                def _save_grad(grad: torch.Tensor) -> None:
                    # Accumulate gradient strictly in fp32
                    g_fp32 = grad.detach().to(torch.float32)
                    if g_fp32.ndim == 3:
                        g_sel = g_fp32[0].index_select(0, pos_idx_t)  # [P, d_A]
                    else:
                        g_sel = g_fp32.index_select(0, pos_idx_t)
                    grad_by_layer[li] = g_sel.cpu()

                out_t.register_hook(_save_grad)

            handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_capture_a))
            handles.append(spec.mlp_block.register_forward_hook(_hook_mlp_out))

        with torch.enable_grad():
            out = adapter.model(input_ids=inp_2d)
            logits = out.logits if hasattr(out, "logits") else out[0]
            # Explicit fp32 margin & backward seed
            logits_ans = logits[0, ans_p].to(torch.float32)
            margin = compute_within_relation_margin(
                logits_ans,
                gold_token_id=gold_token_id,
                candidate_token_ids=candidate_token_ids,
            ).to(torch.float32)
            margin.backward()

        margin_val = float(margin.detach().cpu().item())
        gold_logit_val = float(logits_ans[int(gold_token_id)].detach().cpu().item())

        # Direct unembedding vector for diagnostic comparison: W_U[y*] - mean(W_U[Y_rel \ {y*}])
        direct_u_dir: torch.Tensor | None = None
        if adapter.lm_head is not None and hasattr(adapter.lm_head, "weight"):
            w_u = adapter.lm_head.weight.detach()
            other_ids = sorted({int(c) for c in candidate_token_ids if int(c) != int(gold_token_id)})
            idx_o = torch.tensor(other_ids, device=w_u.device, dtype=torch.long)
            w_gold = w_u[int(gold_token_id)].to(torch.float32)
            w_other_mean = w_u.index_select(0, idx_o).to(torch.float32).mean(dim=0)
            direct_u_dir = (w_gold - w_other_mean).cpu()

        def _agg_pos(tensor_p: torch.Tensor) -> torch.Tensor:
            if tensor_p.shape[0] == 1:
                return tensor_p[0]
            if aggregate_positions == "max":
                return tensor_p.max(dim=0).values
            return tensor_p.sum(dim=0)

        per_layer: dict[int, dict[str, Any]] = {}
        with torch.no_grad():
            for l_idx in layer_list:
                if l_idx not in act_by_layer or l_idx not in grad_by_layer:
                    raise RuntimeError(f"Missing captured activation or gradient at donor layer {l_idx}")

                spec = adapter.get_layer(l_idx)
                assert spec.dense_mlp is not None
                w_down = spec.dense_mlp.down_proj.weight.detach().to(torch.float32).cpu()  # [d_A, d_act]
                d_A, d_act = int(w_down.shape[0]), int(w_down.shape[1])

                a_p = act_by_layer[l_idx]  # [P, d_act]
                g_p = grad_by_layer[l_idx]  # [P, d_A]
                n_pos = int(a_p.shape[0])

                # CRITICAL (#12): support [d_act] AND per-position [P, d_act] null baselines;
                # never silently substitute zeros when missing!
                if a_null_by_layer is not None and l_idx in a_null_by_layer:
                    a_null = a_null_by_layer[l_idx].detach().to(torch.float32).cpu()
                    if a_null.ndim == 1:
                        if a_null.shape != (d_act,):
                            raise ValueError(f"a_null[{l_idx}] shape {tuple(a_null.shape)} != ({d_act},)")
                        a_null_p = a_null.unsqueeze(0)  # [1, d_act] broadcasts to [P, d_act]
                    elif a_null.ndim == 2:
                        if a_null.shape != (n_pos, d_act):
                            raise ValueError(
                                f"Per-position a_null[{l_idx}] shape {tuple(a_null.shape)} != ({n_pos}, {d_act})"
                            )
                        a_null_p = a_null
                    else:
                        raise ValueError(
                            f"a_null[{l_idx}] must be 1D [d_act] or 2D [P, d_act], got {tuple(a_null.shape)}"
                        )
                elif allow_zero_baseline:
                    a_null_p = torch.zeros((1, d_act), dtype=torch.float32)
                else:
                    raise KeyError(
                        f"Missing null-subject baseline a_null_by_layer[{l_idx}]. "
                        "Provide baseline or set allow_zero_baseline=True explicitly."
                    )

                da_p = a_p - a_null_p  # [P, d_act]

                # 1. Exact J-lens attribution: (a_j - a_null_j) * <g_{l,t}, W_down[:, j]>
                u_p = g_p @ w_down
                jlens_p = da_p * u_p  # [P, d_act]

                # 2. Activation * write-norm diagnostic (blind to g_{l,t})
                w_col_norms = torch.linalg.norm(w_down, dim=0)  # [d_act]
                act_wnorm_p = da_p.abs() * w_col_norms.unsqueeze(0)

                # 3. Direct unembedding diagnostic
                if direct_u_dir is not None:
                    u_dir_proj = direct_u_dir @ w_down  # [d_act]
                    direct_unembed_p = da_p * u_dir_proj.unsqueeze(0)
                else:
                    direct_unembed_p = None

                attr_jlens = _agg_pos(jlens_p)
                attr_act_wnorm = _agg_pos(act_wnorm_p)
                attr_direct = _agg_pos(direct_unembed_p) if direct_unembed_p is not None else None
                attr_jlens_abs = attr_jlens.abs()
                k_save = min(int(top_k_max), d_act)

                entry: dict[str, Any] = {
                    "l_A": l_idx,
                    "d_model_A": d_A,
                    "d_act_A": d_act,
                    "positions": list(pos_list),
                    "act_a": a_p,
                    "grad_x": g_p,
                    "attr_jlens": attr_jlens,
                    "attr_jlens_abs": attr_jlens_abs,
                    "attr_act_wnorm": attr_act_wnorm,
                    "attr_direct_unembed": attr_direct,
                    "topk_jlens": torch.topk(attr_jlens, k=k_save, largest=True).indices,
                    "topk_jlens_abs": torch.topk(attr_jlens_abs, k=k_save, largest=True).indices,
                    "topk_act_wnorm": torch.topk(attr_act_wnorm, k=k_save, largest=True).indices,
                    "topk_direct_unembed": (
                        torch.topk(attr_direct, k=k_save, largest=True).indices
                        if attr_direct is not None
                        else None
                    ),
                }

                # 4. Q_{2Pi}-rotated hidden basis J-lens attribution: (Q da)_q * (Q u)_q
                if compute_rot_q2pi:
                    tr = make_q2pi_transform(layer_idx=l_idx, d_act=d_act, seed=orth_seed, device="cpu")
                    rot_da = tr.forward(da_p)
                    rot_u = tr.forward(u_p)
                    attr_rot = _agg_pos(rot_da * rot_u)
                    entry["attr_rot_q2pi"] = attr_rot
                    entry["topk_rot_q2pi"] = torch.topk(attr_rot, k=k_save, largest=True).indices

                # 5. SVD-basis J-lens attribution in donor space and/or recipient space (s_push * R @ W_down_A)
                if compute_svd:
                    if svd_space in ("donor", "both"):
                        if svd_cache_by_layer is not None and l_idx in svd_cache_by_layer:
                            u_w, s_w, vh_w = (t.detach().to(torch.float32).cpu() for t in svd_cache_by_layer[l_idx])
                        else:
                            u_w, s_w, vh_w = torch.linalg.svd(w_down, full_matrices=False)
                        r_d = min(int(s_w.shape[0]), d_A, d_act)
                        u_w, s_w, vh_w = u_w[:, :r_d], s_w[:r_d], vh_w[:r_d, :]
                        gu = g_p @ u_w  # [P, r_d]
                        va = da_p @ vh_w.transpose(0, 1)  # [P, r_d]
                        attr_svd_donor = _agg_pos(s_w.unsqueeze(0) * gu * va)
                        k_svd_d = min(int(top_k_max), r_d)
                        entry["attr_svd_donor_jlens"] = attr_svd_donor
                        entry["topk_svd_donor_jlens"] = torch.topk(
                            attr_svd_donor, k=k_svd_d, largest=True
                        ).indices
                        entry["svd_donor_rank_info"] = compute_svd_rank_share_k(
                            k=min(64, d_act),
                            d_act_A=d_act,
                            d_model_A=r_d,
                            singular_values=s_w,
                        )
                        if svd_space == "donor":
                            entry["attr_svd_jlens"] = attr_svd_donor
                            entry["topk_svd_jlens"] = entry["topk_svd_donor_jlens"]
                            entry["svd_rank_info"] = entry["svd_donor_rank_info"]

                    if svd_space in ("recipient", "both"):
                        assert R_by_layer is not None
                        if l_idx not in R_by_layer:
                            raise KeyError(f"Missing R_by_layer[{l_idx}] for svd_space='{svd_space}'")
                        R_l = R_by_layer[l_idx].detach().to(torch.float32).cpu()  # [d_B, d_A]
                        d_B = int(R_l.shape[0])
                        s_push_l = float(s_push_by_layer[l_idx]) if (s_push_by_layer and l_idx in s_push_by_layer) else 1.0
                        r_rec = min(d_B, d_A, d_act)
                        if svd_recip_cache_by_layer is not None and l_idx in svd_recip_cache_by_layer:
                            u_r, s_r, vh_r = (
                                t.detach().to(torch.float32).cpu() for t in svd_recip_cache_by_layer[l_idx]
                            )
                        else:
                            w_recip = s_push_l * (R_l @ w_down)
                            u_r, s_r, vh_r = torch.linalg.svd(w_recip, full_matrices=False)
                        u_r, s_r, vh_r = u_r[:, :r_rec], s_r[:r_rec], vh_r[:r_rec, :]
                        # <s_push^-1 R g, (s_push R W_down_A) da> = sum_q (s_push^-1 * sigma_q) <R g, u_q> (v_q^T da)
                        rg_p = g_p @ R_l.transpose(0, 1)  # [P, d_B]
                        rgu = rg_p @ u_r  # [P, r_rec]
                        va_r = da_p @ vh_r.transpose(0, 1)  # [P, r_rec]
                        inv_sp = 1.0 / max(abs(s_push_l), 1e-30)
                        attr_svd_recip = _agg_pos((s_r * inv_sp).unsqueeze(0) * rgu * va_r)
                        k_svd_r = min(int(top_k_max), r_rec)
                        entry["attr_svd_recip_jlens"] = attr_svd_recip
                        entry["topk_svd_recip_jlens"] = torch.topk(
                            attr_svd_recip, k=k_svd_r, largest=True
                        ).indices
                        entry["svd_recip_rank_info"] = compute_svd_rank_share_k(
                            k=min(64, d_act),
                            d_act_A=d_act,
                            d_model_A=r_rec,
                            singular_values=s_r,
                        )
                        if svd_space in ("recipient", "both") and "attr_svd_jlens" not in entry:
                            entry["attr_svd_jlens"] = attr_svd_recip
                            entry["topk_svd_jlens"] = entry["topk_svd_recip_jlens"]
                            entry["svd_rank_info"] = entry["svd_recip_rank_info"]

                per_layer[l_idx] = entry

        return {
            "margin": margin_val,
            "gold_logit": gold_logit_val,
            "gold_token_id": int(gold_token_id),
            "ans_pos": int(ans_p),
            "positions": list(pos_list),
            "model_dtype": model_dtype,
            "svd_space": svd_space,
            "per_layer": per_layer,
        }
    finally:
        for h in reversed(handles):
            h.remove()
        for p_mod, req in saved_req_grad:
            p_mod.requires_grad_(req)
        if was_training:
            adapter.model.train()


def aggregate_batch_attrib(
    per_fact_attribs: Sequence[dict[str, Any]],
    layers: Sequence[int],
    k: int,
    metric: str = "attr_jlens",
    mode: str = "mean",
) -> dict[int, torch.Tensor]:
    """Aggregate donor attributions across m absent facts for Regime 2B batch transplants."""
    if not per_fact_attribs:
        raise ValueError("per_fact_attribs must be non-empty")
    if mode not in ("mean", "sum", "max"):
        raise ValueError(f"mode must be 'mean', 'sum', or 'max', got '{mode}'")

    out: dict[int, torch.Tensor] = {}
    for l_idx in [int(l) for l in layers]:
        stacked = torch.stack(
            [item["per_layer"][l_idx][metric].detach().float().cpu() for item in per_fact_attribs],
            dim=0,
        )
        if mode == "mean":
            agg = stacked.mean(dim=0)
        elif mode == "sum":
            agg = stacked.sum(dim=0)
        else:
            agg = stacked.max(dim=0).values
        k_eff = min(int(k), int(agg.shape[0]))
        out[l_idx] = torch.topk(agg, k=k_eff, largest=True).indices
    return out


def export_donor_graft_bundle(
    model: nn.Module | ModelAdapter,
    layers: Sequence[int],
    selected_indices_by_layer: dict[int, torch.Tensor],
    a_null_by_layer: dict[int, torch.Tensor] | None = None,
    per_fact_selections: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    weight_dtype: torch.dtype = torch.bfloat16,
    include_full_weights: bool = False,
    max_compact_mb: float = 50.0,
) -> dict[str, Any]:
    """Export compact donor graft bundle so Donor can be freed before Recipient loads.

    By default (`include_full_weights=False`), slices ONLY the union of selected neurons
    per layer (storing weights in `weight_dtype` and RMSNorm / a_null_mean in `fp32`),
    producing a compact bundle (<50 MB for sparse Phase 2 budgets).
    """
    adapter = _ensure_adapter(model)
    layer_list = sorted({int(l) for l in layers})
    slices: dict[int, dict[str, Any]] = {}

    for l_idx in layer_list:
        w = adapter.extract_dense_mlp_weights_fp32(l_idx)
        d_act_full = int(w["d_act_A"])

        if include_full_weights:
            idx = torch.arange(d_act_full, dtype=torch.long)
            w_gate_s = w["W_gate"].cpu().to(weight_dtype)
            w_up_s = w["W_up"].cpu().to(weight_dtype)
            w_down_s = w["W_down"].cpu().to(weight_dtype)
            a_null_s = (
                a_null_by_layer[l_idx].detach().float().cpu()
                if (a_null_by_layer is not None and l_idx in a_null_by_layer)
                else None
            )
        else:
            if l_idx not in selected_indices_by_layer:
                raise KeyError(f"Missing selected_indices_by_layer for layer {l_idx}")
            raw_idx = selected_indices_by_layer[l_idx].detach().long().cpu().reshape(-1)
            idx = torch.unique(raw_idx, sorted=True)
            if idx.numel() == 0:
                raise ValueError(f"Empty neuron union for donor layer {l_idx}")
            if int(idx.max().item()) >= d_act_full or int(idx.min().item()) < 0:
                raise IndexError(f"Neuron indices out of range [0, {d_act_full}) at layer {l_idx}")
            w_gate_s = w["W_gate"].cpu().index_select(0, idx).to(weight_dtype).contiguous()
            w_up_s = w["W_up"].cpu().index_select(0, idx).to(weight_dtype).contiguous()
            w_down_s = w["W_down"].cpu().index_select(1, idx).to(weight_dtype).contiguous()
            a_null_s = (
                a_null_by_layer[l_idx].detach().float().cpu().index_select(0, idx).contiguous()
                if (a_null_by_layer is not None and l_idx in a_null_by_layer)
                else None
            )

        slices[l_idx] = {
            "l_A": l_idx,
            "d_model_A": int(w["d_model_A"]),
            "d_act_A_full": d_act_full,
            "neuron_indices": idx,
            "W_gate": w_gate_s,
            "W_up": w_up_s,
            "W_down": w_down_s,
            "norm_weight": w["norm_weight"].cpu().float(),
            "norm_eps": float(w["norm_eps"]),
            "act_name": w["act_name"],
            "a_null_mean": a_null_s,
            "has_post_ffn_norm": bool(w["has_post_ffn_norm"]),
            "post_ffn_norm_weight": (
                w["post_ffn_norm_weight"].cpu().float()
                if w["post_ffn_norm_weight"] is not None
                else None
            ),
            "post_ffn_norm_eps": w["post_ffn_norm_eps"],
            "is_full_layer": bool(include_full_weights),
        }

    tensor_bytes = 0
    for sl in slices.values():
        for k_t in ("W_gate", "W_up", "W_down", "norm_weight", "a_null_mean", "neuron_indices", "post_ffn_norm_weight"):
            t = sl.get(k_t)
            if isinstance(t, torch.Tensor):
                tensor_bytes += int(t.numel() * t.element_size())

    bundle: dict[str, Any] = {
        "format_version": "keygraft_donor_bundle_v1",
        "donor_arch": adapter.arch,
        "donor_d_model": adapter.d_model,
        "donor_n_layers": adapter.n_layers,
        "layers": layer_list,
        "include_full_weights": bool(include_full_weights),
        "slices": slices,
        "per_fact_selections": per_fact_selections or {},
        "metadata": dict(
            metadata or {},
            estimated_tensor_mb=round(tensor_bytes / (1024.0 * 1024.0), 4),
        ),
    }

    if output_path is not None:
        out_p = Path(output_path)
        atomic_save_torch(out_p, bundle)
        size_mb = out_p.stat().st_size / (1024.0 * 1024.0)
        bundle["metadata"] = dict(bundle["metadata"], bundle_size_mb=round(size_mb, 4))
        if (not include_full_weights) and (size_mb > float(max_compact_mb)):
            raise RuntimeError(
                f"Compact donor bundle at {out_p} exceeded {max_compact_mb:.1f} MB limit "
                f"(actual: {size_mb:.2f} MB). Reduce neuron union or pass include_full_weights=True."
            )

    return bundle


def load_donor_graft_bundle(path: str | Path) -> dict[str, Any]:
    """Load an exported donor graft bundle onto CPU."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Donor graft bundle not found: {p}")
    bundle = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(bundle, dict) or bundle.get("format_version") != "keygraft_donor_bundle_v1":
        raise ValueError(f"Invalid or corrupted donor bundle format at {p}")
    return bundle


def bundle_slice_to_donor_slice(
    bundle: dict[str, Any],
    layer_idx: int,
    R: torch.Tensor | None = None,
    mu_A: torch.Tensor | None = None,
    mu_B: torch.Tensor | None = None,
    s_pull: float | None = None,
    s_push: float | None = None,
    align_map: dict[str, Any] | None = None,
) -> DonorSlice:
    """Convert an exported bundle slice + alignment map into a typed `DonorSlice`.

    Accepts either explicit `(R, mu_A, mu_B, s_pull, s_push)` or an `align_map` dict
    containing those keys (explicit kwargs override `align_map`). Avoids `TypeError`
    from extra metadata keys (`is_full_layer`, `has_post_ffn_norm`, `d_model_A`) in
    `bundle["slices"][layer_idx]`.
    """
    slices = bundle.get("slices", {})
    l_key = int(layer_idx)
    if l_key not in slices:
        raise KeyError(f"Donor bundle does not contain layer {l_key} (available: {sorted(slices.keys())})")
    sl = slices[l_key]

    am = align_map or {}
    r_t = R if R is not None else am.get("R")
    mu_a_t = mu_A if mu_A is not None else am.get("mu_A")
    mu_b_t = mu_B if mu_B is not None else am.get("mu_B")
    s_pull_v = s_pull if s_pull is not None else am.get("s_pull")
    s_push_v = s_push if s_push is not None else am.get("s_push")

    missing = [
        name
        for name, val in (
            ("R", r_t),
            ("mu_A", mu_a_t),
            ("mu_B", mu_b_t),
            ("s_pull", s_pull_v),
            ("s_push", s_push_v),
        )
        if val is None
    ]
    if missing:
        raise ValueError(
            f"bundle_slice_to_donor_slice missing required alignment fields: {missing}"
        )

    return DonorSlice(
        l_A=int(sl["l_A"]),
        norm_weight=sl["norm_weight"],
        norm_eps=float(sl["norm_eps"]),
        W_gate=sl["W_gate"],
        W_up=sl["W_up"],
        W_down=sl["W_down"],
        R=r_t,
        mu_A=mu_a_t,
        mu_B=mu_b_t,
        s_pull=float(s_pull_v),
        s_push=float(s_push_v),
        a_null_mean=sl.get("a_null_mean"),
        act_name=str(sl.get("act_name", "silu")),
        d_act_A_full=int(sl["d_act_A_full"]) if sl.get("d_act_A_full") is not None else None,
        neuron_indices=sl.get("neuron_indices"),
        post_ffn_norm_weight=sl.get("post_ffn_norm_weight"),
        post_ffn_norm_eps=sl.get("post_ffn_norm_eps"),
    )


def remap_global_indices_to_bundle_slice(
    slice_dict: dict[str, Any],
    global_indices: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Map original donor neuron indices into local row positions inside a sparse bundle slice."""
    stored = slice_dict["neuron_indices"].detach().long().cpu()
    req = (
        global_indices.detach().long().cpu().reshape(-1)
        if isinstance(global_indices, torch.Tensor)
        else torch.tensor(list(global_indices), dtype=torch.long)
    )
    if slice_dict.get("is_full_layer", False):
        return req
    # stored is sorted unique -> searchsorted gives exact O(k log |S|) mapping
    pos = torch.searchsorted(stored, req)
    valid = (pos < stored.numel()) & (stored[pos.clamp_max(stored.numel() - 1)] == req)
    if not bool(valid.all().item()):
        missing = req[~valid].tolist()[:10]
        raise KeyError(
            f"Requested neuron indices {missing} not present in sparse bundle slice for layer {slice_dict['l_A']}"
        )
    return pos
