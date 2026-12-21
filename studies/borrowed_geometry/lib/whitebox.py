"""White-Box Algebraic Dissection, Circuit Sufficiency, Universal Bus, & Topological Stitching (Experiment 6).

Provides five clean, fp32/fp64-exact mechanistic & transfer probes built on top of
``FrozenHFSlice``, ``LinearTransferModel`` / ``DeepSoftRegModel``, ``mechanistic.py``,
and ``geometry.py``:

  1. ``run_sublayer_mlp_ablation``:
     Direct causal test of Hypothesis A (SwiGLU Bilinear Lifter) vs Hypothesis B
     (Softmax cosh Polynomial Kernel) via token-mean FFN sublayer ablation
     (intact, all MLPs, pre-induction MLPs, post-induction MLPs, and leave-one-MLP-out).
  2. ``probe_quadratic_feature_emergence``:
     Sublayer-resolved residual-stream probing (``entry -> L{l}_post_attn -> L{l}_post_mlp``)
     via episode-disjoint 75/25 5-fold CV fp64 SVD Ridge predicting linear features ``X``
     and orthogonal degree-2 monomials ``Phi_2(X)``, with exact per-sublayer
     ``delta_quad_r2`` attribution.
  3. ``run_circuit_sufficiency_curve``:
     GQA-safe, heterogeneous-``head_dim``-safe causal sufficiency curve: keeps ONLY the
     top ``k`` English circuit heads (mean-ablating the remaining 90%+ heads in the slice)
     versus layer-entropy-matched random sufficiency draws.
  4. ``run_universal_bus_swap`` & ``train_shared_multitask_bus`` (plus ``_pad_batch_to_c1a_layout``):
     Tests whether a frozen ``W_in + backbone`` acts as a universal computational bus
     requiring only a fresh ``H + 1`` linear readout to transfer across tasks.
  5. ``find_topological_split``:
     Finds the exact ``(best_prev_layer, best_ind_layer)`` circuit boundary inside a slice
     and returns ``split_local = (lp - s) + 1`` cutting strictly after PrevToken and before
     Induction for topological cross-family stitching.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .backbones import FrozenHFSlice
from .geometry import _check_finite, _svd_ridge_fit
from .mechanistic import (
    _attn_head_spec,
    _extract_primary_metric,
    _sample_layer_entropy_matched,
)
from .tasks import TaskBatch, derive_seed
from .transfer import (
    LinearTransferModel,
    TrainConfig,
    _compute_loss_and_metric,
    _cosine_lr,
    _rms_norm_paramfree,
    evaluate_lengths,
)


# ---------------------------------------------------------------------------
# Internal architecture-aware sublayer & batch helpers
# ---------------------------------------------------------------------------

def _get_ffn_ablation_module(layer: nn.Module, layer_id: int) -> tuple[nn.Module, str]:
    """Validate ``layer.mlp`` exists and return the exact FFN residual-write submodule.

    - Llama / Qwen2 / Mistral: ``layer.mlp`` writes directly to the residual stream.
    - Gemma4 / Gemma4Unified / OLMo2: ``layer.post_feedforward_layernorm`` wraps
      ``layer.mlp`` right before ``residual + hidden_states``, so mean-ablating
      ``post_feedforward_layernorm`` replaces the exact FFN residual branch without
      RMSNorm rescaling a small-norm mean vector back up.
    """
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        raise ValueError(
            f"Layer {layer_id} ({type(layer).__name__}) has no `.mlp` submodule; cannot run MLP ablation"
        )
    post_ffn_ln = getattr(layer, "post_feedforward_layernorm", None)
    if post_ffn_ln is not None:
        return post_ffn_ln, "post_feedforward_layernorm"
    return mlp, "mlp"


def _get_post_attn_residual_hook_target(layer: nn.Module, layer_id: int) -> tuple[nn.Module, str]:
    """Return the submodule whose forward input ``args[0]`` is the exact post-attention residual stream.

    Verified directly against HF decoder layer implementations:
      - Gemma4 / Gemma4Unified: ``pre_feedforward_layernorm`` takes ``residual + post_attn_ln(attn_out)``.
      - OLMo2 (has ``post_feedforward_layernorm`` but no ``pre_feedforward_layernorm``):
        ``mlp`` takes ``residual + post_attn_ln(attn_out)`` directly.
      - Llama / Qwen2 / Mistral: ``post_attention_layernorm`` takes ``residual + attn_out``.
    """
    pre_ffn_ln = getattr(layer, "pre_feedforward_layernorm", None)
    if pre_ffn_ln is not None:
        return pre_ffn_ln, "pre_feedforward_layernorm"
    post_ffn_ln = getattr(layer, "post_feedforward_layernorm", None)
    mlp = getattr(layer, "mlp", None)
    if post_ffn_ln is not None and mlp is not None:
        return mlp, "mlp"
    post_attn_ln = getattr(layer, "post_attention_layernorm", None)
    if post_attn_ln is not None:
        return post_attn_ln, "post_attention_layernorm"
    raise ValueError(
        f"Cannot determine exact post-attention residual hook point on layer {layer_id} ({type(layer).__name__})"
    )


def _sample_cache_batches(
    task: Any,
    lengths: Sequence[int],
    mean_cache_samples: int,
    batch_size: int,
    tag: str,
    seed: int,
) -> tuple[list[TaskBatch], int]:
    """Sample held-out cache batches distributed cleanly across ``lengths``."""
    per_len = max(1, math.ceil(int(mean_cache_samples) / len(lengths)))
    batches: list[TaskBatch] = []
    total = 0
    for L in lengths:
        L_int = int(L)
        n_b = max(1, math.ceil(per_len / batch_size))
        for bi in range(n_b):
            cur_bs = min(batch_size, per_len - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"{tag}::{seed}::{L_int}::{bi}")
            batches.append(task.sample(batch_size=cur_bs, length=L_int, seed=b_seed))
            total += cur_bs
    return batches, total


def _sample_eval_batches(
    task: Any,
    lengths: Sequence[int],
    eval_samples: int,
    batch_size: int,
    tag: str,
    seed: int,
) -> dict[int, list[TaskBatch]]:
    out: dict[int, list[TaskBatch]] = {}
    for L in lengths:
        L_int = int(L)
        n_b = max(1, math.ceil(eval_samples / batch_size))
        out[L_int] = [
            task.sample(
                batch_size=min(batch_size, eval_samples - bi * batch_size),
                length=L_int,
                seed=derive_seed(f"{tag}::{seed}::{L_int}::{bi}"),
            )
            for bi in range(n_b)
            if eval_samples - bi * batch_size > 0
        ]
    return out


def _eval_cached_batches(
    model: nn.Module,
    eval_batches: dict[int, list[TaskBatch]],
    lengths: Sequence[int],
    device: torch.device,
) -> tuple[dict[str, float], str]:
    metric_name = ""
    out: dict[str, float] = {}
    for L in lengths:
        L_int = int(L)
        tot_v = 0.0
        tot_n = 0
        for raw in eval_batches[L_int]:
            batch_dev = TaskBatch(
                inputs=raw.inputs.to(device),
                targets=raw.targets.to(device),
                mask=raw.mask.to(device),
                length=raw.length,
            )
            loss, metrics = model(batch_dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite eval loss at length={L_int}: {loss.item()}")
            mname, mval = _extract_primary_metric(model, metrics)
            if not metric_name:
                metric_name = mname
            bs = int(raw.inputs.shape[0])
            tot_v += float(mval) * bs
            tot_n += bs
        out[str(L_int)] = float(tot_v / max(tot_n, 1))
    return out, metric_name or "unknown"


# ---------------------------------------------------------------------------
# 5. Topological Circuit Boundary Finder (used also by item 1)
# ---------------------------------------------------------------------------

def find_topological_split(
    english_probe: dict[str, Any],
    layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Find exact ``(best_prev_layer, best_ind_layer)`` inside ``layer_indices`` and return
    ``split_local = (lp - s) + 1`` cutting strictly AFTER PrevToken and BEFORE Induction.

    Uses the exact ``prev_best * top2_ind`` circuit score and deterministic tie-breaker
    from ``mechanistic.select_circuit_slice``.
    """
    layers = [int(L) for L in layer_indices]
    if len(layers) < 2:
        raise ValueError(f"find_topological_split requires >= 2 layers, got {layers}")
    if layers != sorted(set(layers)):
        raise ValueError(f"layer_indices must be strictly increasing without duplicates, got {layers}")

    layer_set = set(layers)
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for h in english_probe["heads"]:
        gL = int(h["layer"])
        if gL in layer_set:
            by_layer.setdefault(gL, []).append(h)

    missing = [L for L in layers if L not in by_layer or not by_layer[L]]
    if missing:
        raise KeyError(f"Missing slice layers {missing} in english_probe['heads']")

    prev_best_by_layer: dict[int, tuple[float, int]] = {}
    ind_top2_by_layer: dict[int, tuple[float, list[int]]] = {}
    for L in layers:
        hlist = by_layer[L]
        best_prev = min(hlist, key=lambda r: (-float(r["prev_token"]), int(r["head"])))
        prev_best_by_layer[L] = (float(best_prev["prev_token"]), int(best_prev["head"]))
        top2 = sorted(hlist, key=lambda r: (-float(r["induction"]), int(r["head"])))[:2]
        ind_top2_by_layer[L] = (
            float(sum(float(r["induction"]) for r in top2)),
            [int(r["head"]) for r in top2],
        )

    mid_w = 0.5 * (layers[0] + layers[-1])
    best_pair: tuple[float, int, int, float, int, list[int], float] | None = None
    best_key: tuple[float, float, int, int] | None = None

    for i_p, lp in enumerate(layers[:-1]):
        p_val, p_head = prev_best_by_layer[lp]
        for li in layers[i_p + 1 :]:
            i_val, i_heads = ind_top2_by_layer[li]
            score = p_val * i_val
            pair_key = (round(score, 6), -abs(0.5 * (lp + li) - mid_w), -lp, -li)
            if best_key is None or pair_key > best_key:
                best_key = pair_key
                best_pair = (score, lp, p_head, p_val, li, i_heads, i_val)

    assert best_pair is not None
    score, lp, p_head, p_val, li, i_heads, i_val = best_pair
    loc_prev = layers.index(lp)
    loc_ind = layers.index(li)
    split_local = loc_prev + 1
    if not (0 < split_local <= loc_ind < len(layers)):
        raise RuntimeError(
            f"Invalid topological split_local={split_local} for prev_local={loc_prev}, ind_local={loc_ind}"
        )

    return {
        "layer_indices": layers,
        "best_prev_layer": int(lp),
        "best_prev_head": int(p_head),
        "best_prev_score": float(p_val),
        "best_ind_layer": int(li),
        "best_ind_heads": [int(h) for h in i_heads],
        "best_ind_top2_score": float(i_val),
        "circuit_score": float(score),
        "prev_local_idx": int(loc_prev),
        "ind_local_idx": int(loc_ind),
        "split_local": int(split_local),
        "first_half_layers": layers[:split_local],
        "second_half_layers": layers[split_local:],
    }


# ---------------------------------------------------------------------------
# 1. Sublayer MLP Mean-Ablation (Hypothesis A vs Hypothesis B)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_sublayer_mlp_ablation(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    lengths: Sequence[int],
    device: torch.device | str,
    eval_samples: int = 256,
    batch_size: int = 32,
    mean_cache_samples: int = 64,
    seed: int = 91001,
) -> dict[str, Any]:
    """Causal MLP sublayer mean-ablation testing SwiGLU Bilinear Lifter vs Softmax Kernel.

    Caches per-layer token-mean FFN outputs (fp32, ``[H]``) on held-out sequences and
    evaluates ``intact``, ``ablate_all_mlps``, ``ablate_pre_ind_mlps`` (``layer < ind_layer``),
    ``ablate_post_ind_mlps`` (``layer >= ind_layer``), and ``ablate_each_layer_mlp``
    (leave-one-MLP-out for every layer in the slice).
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    if not lengths or eval_samples < 1 or batch_size < 1 or mean_cache_samples < 1:
        raise ValueError(
            f"Invalid args: lengths={lengths}, eval_samples={eval_samples}, "
            f"batch_size={batch_size}, mean_cache_samples={mean_cache_samples}"
        )

    n_layers = len(backbone.layers)
    layer_indices = [int(L) for L in backbone.layer_indices]
    if n_layers < 1:
        raise ValueError("Backbone has zero layers")

    # Validate .mlp exists on EVERY layer (fail loud!) and resolve exact FFN residual write module.
    ffn_targets: list[tuple[nn.Module, str]] = [
        _get_ffn_ablation_module(lyr, gL) for lyr, gL in zip(backbone.layers, layer_indices)
    ]

    if n_layers >= 2:
        topo = find_topological_split(english_probe, layer_indices)
        ind_layer = int(topo["best_ind_layer"])
        prev_layer: int | None = int(topo["best_prev_layer"])
    else:
        ind_layer = layer_indices[0]
        prev_layer = None

    pre_ind_locs = [loc for loc, gL in enumerate(layer_indices) if gL < ind_layer]
    post_ind_locs = [loc for loc, gL in enumerate(layer_indices) if gL >= ind_layer]

    cache_batches, total_cache_seqs = _sample_cache_batches(
        task=task,
        lengths=lengths,
        mean_cache_samples=mean_cache_samples,
        batch_size=batch_size,
        tag="whitebox_mlp_cache",
        seed=seed,
    )
    eval_batches = _sample_eval_batches(
        task=task,
        lengths=lengths,
        eval_samples=eval_samples,
        batch_size=batch_size,
        tag="whitebox_mlp_eval",
        seed=seed,
    )

    dev = torch.device(device)
    was_training = model.training
    model.eval()

    try:
        # 1. Cache per-layer token-mean FFN outputs in fp64 -> fp32 [H] on disjoint held-out data.
        mean_sums: list[Tensor | None] = [None] * n_layers
        mean_counts = [0] * n_layers
        cache_handles: list[Any] = []
        for loc, (mod, _) in enumerate(ffn_targets):
            def _make_cache_hook(li: int):
                def _hook(_m: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if t.ndim != 3:
                        raise RuntimeError(f"Expected 3D FFN output at local layer {li}, got {tuple(t.shape)}")
                    s = t.detach().float().sum(dim=(0, 1)).double().cpu()
                    mean_sums[li] = s if mean_sums[li] is None else (mean_sums[li] + s)
                    mean_counts[li] += int(t.shape[0] * t.shape[1])
                return _hook
            cache_handles.append(mod.register_forward_hook(_make_cache_hook(loc)))

        try:
            for raw in cache_batches:
                batch_dev = TaskBatch(
                    inputs=raw.inputs.to(dev),
                    targets=raw.targets.to(dev),
                    mask=raw.mask.to(dev),
                    length=raw.length,
                )
                loss, _ = model(batch_dev)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss during MLP mean caching: {loss.item()}")
        finally:
            for h in cache_handles:
                h.remove()

        mean_vecs: list[Tensor] = []
        for loc in range(n_layers):
            s = mean_sums[loc]
            if s is None or mean_counts[loc] < 1:
                raise RuntimeError(f"Failed to cache MLP output at local layer {loc}")
            mv = (s / float(mean_counts[loc])).float().to(dev)
            _check_finite(mv, f"mlp_mean[{loc}]")
            mean_vecs.append(mv)

        def _eval_ablate_locs(locs: Sequence[int]) -> tuple[dict[str, float], str]:
            handles: list[Any] = []
            try:
                for loc in locs:
                    mod, _ = ffn_targets[loc]
                    mv = mean_vecs[loc]

                    def _make_ablate_hook(mvec: Tensor):
                        def _hook(_m: Any, _inp: Any, out: Any) -> Any:
                            if isinstance(out, tuple):
                                t = out[0]
                                repl = mvec.to(device=t.device, dtype=t.dtype).view(1, 1, -1).expand_as(t)
                                return (repl,) + out[1:]
                            return mvec.to(device=out.device, dtype=out.dtype).view(1, 1, -1).expand_as(out)
                        return _hook

                    handles.append(mod.register_forward_hook(_make_ablate_hook(mv)))
                return _eval_cached_batches(model, eval_batches, lengths, dev)
            finally:
                for h in handles:
                    h.remove()

        intact_res, metric_name = _eval_ablate_locs([])
        all_res, _ = _eval_ablate_locs(list(range(n_layers)))
        pre_res, _ = _eval_ablate_locs(pre_ind_locs)
        post_res, _ = _eval_ablate_locs(post_ind_locs)

        each_res: dict[str, dict[str, Any]] = {}
        for loc, gL in enumerate(layer_indices):
            per_len, _ = _eval_ablate_locs([loc])
            each_res[str(gL)] = {
                "local_idx": int(loc),
                "layer": int(gL),
                "is_pre_ind": bool(gL < ind_layer),
                "per_length": per_len,
            }
    finally:
        if was_training:
            model.train()

    return {
        "metric": metric_name,
        "lengths": [int(L) for L in lengths],
        "eval_samples": int(eval_samples),
        "mean_cache_samples": int(total_cache_seqs),
        "seed": int(seed),
        "layer_indices": layer_indices,
        "hook_targets": [name for _, name in ffn_targets],
        "ind_layer": int(ind_layer),
        "prev_layer": prev_layer,
        "pre_ind_layers": [layer_indices[loc] for loc in pre_ind_locs],
        "post_ind_layers": [layer_indices[loc] for loc in post_ind_locs],
        "intact": intact_res,
        "ablate_all_mlps": all_res,
        "ablate_pre_ind_mlps": pre_res,
        "ablate_post_ind_mlps": post_res,
        "ablate_each_layer_mlp": each_res,
    }


# ---------------------------------------------------------------------------
# 2. Sublayer-Resolved Quadratic Feature Emergence Probe
# ---------------------------------------------------------------------------

def _build_orthogonal_quadratic_features(X: Tensor) -> Tensor:
    """Build exact zero-mean, unit-variance, isotropic degree-2 monomials orthogonal to ``X``.

    For ``X`` of shape ``[..., d]`` with ``x ~ N(0, I_d)``, constructs:
      - diagonal: ``(x_a^2 - 1) / sqrt(2)`` for ``a = 0..d-1``  (mean 0, var 1)
      - off-diagonal: ``x_a * x_b`` for ``0 <= a < b < d``      (mean 0, var 1)

    Up to the constant global factor ``sqrt(2)``, this is identically
    ``[x_a^2 - 1, sqrt(2) * x_a * x_b]_{a<b}`` (Frobenius-isometric basis of ``x x^T - I_d``),
    so all ``d*(d+1)/2`` coordinates are mutually orthogonal, unit-variance, and strictly
    orthogonal to linear ``X``.
    """
    Xd = X.to(dtype=torch.float64)
    d = int(Xd.shape[-1])
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    cols: list[Tensor] = [(Xd[..., a] * Xd[..., a] - 1.0) * inv_sqrt2 for a in range(d)]
    for a in range(d):
        for b in range(a + 1, d):
            cols.append(Xd[..., a] * Xd[..., b])
    return torch.stack(cols, dim=-1).contiguous()


def _cv_svd_ridge_r2_multi_targets(
    H_ep: Tensor,
    targets_ep: dict[str, Tensor],
    train_frac: float = 0.75,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, dict[str, float]]:
    """Episode-disjoint 75/25 5-fold CV fp64 SVD Ridge sharing one SVD of ``H`` across targets."""
    if H_ep.ndim != 3:
        raise ValueError(f"Expected 3D H_ep [N, T_sel, H], got {tuple(H_ep.shape)}")
    N = int(H_ep.shape[0])
    if N < 4:
        raise ValueError(f"Requires N >= 4 episodes for 75/25 episode-disjoint CV, got N={N}")
    n_tr = max(2, min(N - 1, int(round(N * train_frac))))
    alpha_tuple = tuple(float(a) for a in alphas)
    d_x = int(H_ep.shape[-1])

    Hd = H_ep.detach().to(dtype=torch.float64)
    _check_finite(Hd, "H_ep")
    H_tr_ep = Hd[:n_tr]
    H_te_ep = Hd[n_tr:]

    Y_tr_ep: dict[str, Tensor] = {}
    Y_te_ep: dict[str, Tensor] = {}
    for name, Y in targets_ep.items():
        if Y.ndim != 3 or Y.shape[:2] != H_ep.shape[:2]:
            raise ValueError(f"Target {name!r} shape {tuple(Y.shape)} mismatches H_ep {tuple(H_ep.shape)}")
        Yd = Y.detach().to(dtype=torch.float64)
        _check_finite(Yd, f"target[{name}]")
        Y_tr_ep[name] = Yd[:n_tr]
        Y_te_ep[name] = Yd[n_tr:]

    n_folds = min(5, n_tr)
    fold_ids = torch.arange(n_tr) % n_folds
    cv_sse: dict[str, dict[float, float]] = {name: {a: 0.0 for a in alpha_tuple} for name in targets_ep}

    for f in range(n_folds):
        va_mask = fold_ids == f
        tr_mask = ~va_mask
        Xf = H_tr_ep[tr_mask].reshape(-1, d_x)
        Xv = H_tr_ep[va_mask].reshape(-1, d_x)
        mx = Xf.mean(dim=0)
        U, S, Vh = torch.linalg.svd(Xf - mx, full_matrices=False)
        eig_scale = float((S * S).mean().item())
        if eig_scale <= 0.0 or not math.isfinite(eig_scale):
            raise ValueError("Degenerate zero-variance hidden state fold in SVD Ridge")
        XvV = (Xv - mx) @ Vh.T  # [n_val, r]

        for name in targets_ep:
            d_y = int(Y_tr_ep[name].shape[-1])
            Yf = Y_tr_ep[name][tr_mask].reshape(-1, d_y)
            Yv = Y_tr_ep[name][va_mask].reshape(-1, d_y)
            my = Yf.mean(dim=0)
            UtY = U.T @ (Yf - my)
            Yv_c = Yv - my
            for a in alpha_tuple:
                lam = a * eig_scale
                filt = S / (S * S + lam)
                pred_c = (XvV * filt.unsqueeze(0)) @ UtY
                cv_sse[name][a] += float(((Yv_c - pred_c) ** 2).sum().item())

    # Full-train SVD once, refit each target with its own CV-selected alpha*
    X_tr_flat = H_tr_ep.reshape(-1, d_x)
    X_te_flat = H_te_ep.reshape(-1, d_x)
    mx_full = X_tr_flat.mean(dim=0)
    U_full, S_full, Vh_full = torch.linalg.svd(X_tr_flat - mx_full, full_matrices=False)
    eig_full = float((S_full * S_full).mean().item())
    if eig_full <= 0.0 or not math.isfinite(eig_full):
        raise ValueError("Degenerate zero-variance hidden state train split in SVD Ridge")
    X_te_V = (X_te_flat - mx_full) @ Vh_full.T

    results: dict[str, dict[str, float]] = {}
    for name in targets_ep:
        best_alpha = min(alpha_tuple, key=lambda a: cv_sse[name][a])
        d_y = int(Y_tr_ep[name].shape[-1])
        Y_tr_flat = Y_tr_ep[name].reshape(-1, d_y)
        Y_te_flat = Y_te_ep[name].reshape(-1, d_y)
        my_full = Y_tr_flat.mean(dim=0)
        lam = best_alpha * eig_full
        filt = S_full / (S_full * S_full + lam)
        UtY_full = U_full.T @ (Y_tr_flat - my_full)
        Y_hat = my_full + (X_te_V * filt.unsqueeze(0)) @ UtY_full

        sse = float(((Y_te_flat - Y_hat) ** 2).sum().item())
        sst = float(((Y_te_flat - Y_te_flat.mean(dim=0, keepdim=True)) ** 2).sum().item())
        if sst <= 0.0 or not math.isfinite(sst):
            raise ValueError(f"Degenerate zero-variance test target {name!r} in SVD Ridge")
        r2 = 1.0 - sse / sst
        results[name] = {"r2": float(r2), "best_alpha": float(best_alpha)}

    return results


@torch.no_grad()
def probe_quadratic_feature_emergence(
    model: nn.Module,
    task: Any,
    device: torch.device | str,
    length: int = 32,
    n_episodes: int = 128,
    batch_size: int = 32,
    seed: int = 91002,
) -> dict[str, Any]:
    """Probe linear ``X`` and orthogonal quadratic ``Phi_2(X)`` emergence at every sublayer.

    Captures residual stream at ``entry``, ``L{l}_post_attn``, and ``L{l}_post_mlp`` on
    second-half ``x``-query tokens (``t = 2i + 1``) and computes episode-disjoint 75/25
    5-fold CV fp64 SVD Ridge ``R^2`` plus exact per-sublayer ``delta_quad_r2`` attribution.
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    if not hasattr(task, "d"):
        raise ValueError(f"Task {type(task).__name__} must expose `.d`")
    if length < 2 or n_episodes < 4 or batch_size < 1:
        raise ValueError(f"Invalid args: length={length}, n_episodes={n_episodes}, batch_size={batch_size}")

    d = int(task.d)
    layer_indices = [int(L) for L in backbone.layer_indices]
    n_layers = len(backbone.layers)
    if n_layers < 1:
        raise ValueError("Backbone has zero layers")

    post_attn_targets = [
        _get_post_attn_residual_hook_target(lyr, gL)
        for lyr, gL in zip(backbone.layers, layer_indices)
    ]

    sublayer_order: list[str] = ["entry"]
    for gL in layer_indices:
        sublayer_order.append(f"L{gL}_post_attn")
        sublayer_order.append(f"L{gL}_post_mlp")

    q_start = length // 2
    query_positions = [2 * i + 1 for i in range(q_start, length)]
    expected_T = 2 * length + 1
    sel_pos_cpu = torch.tensor(query_positions, dtype=torch.long)

    dev = torch.device(device)
    sel_pos_dev = sel_pos_cpu.to(dev)
    was_training = model.training
    model.eval()

    chunks: dict[str, list[Tensor]] = {k: [] for k in sublayer_order}
    x_chunks: list[Tensor] = []

    try:
        n_batches = max(1, math.ceil(n_episodes / batch_size))
        for bi in range(n_batches):
            cur_bs = min(batch_size, n_episodes - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"whitebox_quad_probe::{seed}::{length}::{bi}")
            raw = task.sample(batch_size=cur_bs, length=length, seed=b_seed)
            T = int(raw.inputs.shape[1])
            if T != expected_T:
                raise ValueError(
                    f"Expected T = 2*length + 1 = {expected_T} for {type(task).__name__}, got T={T}"
                )

            x_sel = raw.inputs[:, sel_pos_cpu, :d].detach().cpu().double()  # [B, T_sel, d]
            x_chunks.append(x_sel)

            captured: dict[str, Tensor] = {}
            handles: list[Any] = []

            def _entry_pre_hook(_mod: Any, args: Any, kwargs: Any) -> None:
                t = args[0] if args else kwargs["hidden_states"]
                captured["entry"] = t.detach().float()

            handles.append(backbone.layers[0].register_forward_pre_hook(_entry_pre_hook, with_kwargs=True))

            for loc, gL in enumerate(layer_indices):
                pa_mod, _ = post_attn_targets[loc]
                pa_key = f"L{gL}_post_attn"
                pm_key = f"L{gL}_post_mlp"

                def _make_pa_hook(key: str):
                    def _pa_hook(_mod: Any, args: Any, kwargs: Any) -> None:
                        t = args[0] if args else kwargs["hidden_states"]
                        captured[key] = t.detach().float()
                    return _pa_hook

                def _make_pm_hook(key: str):
                    def _pm_hook(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        captured[key] = t.detach().float()
                    return _pm_hook

                handles.append(pa_mod.register_forward_pre_hook(_make_pa_hook(pa_key), with_kwargs=True))
                handles.append(backbone.layers[loc].register_forward_hook(_make_pm_hook(pm_key)))

            try:
                batch_dev = TaskBatch(
                    inputs=raw.inputs.to(dev),
                    targets=raw.targets.to(dev),
                    mask=raw.mask.to(dev),
                    length=raw.length,
                )
                loss, _ = model(batch_dev)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss during quadratic probe at batch {bi}: {loss.item()}")
            finally:
                for h in handles:
                    h.remove()

            for k in sublayer_order:
                if k not in captured:
                    raise RuntimeError(f"Failed to capture sublayer residual stream {k!r}")
                h_sel = captured[k][:, -T:, :].index_select(1, sel_pos_dev).cpu().float()
                _check_finite(h_sel, f"captured[{k}]")
                chunks[k].append(h_sel)
    finally:
        if was_training:
            model.train()

    X_ep = torch.cat(x_chunks, dim=0).contiguous()  # [N, T_sel, d] fp64
    Phi2_ep = _build_orthogonal_quadratic_features(X_ep)  # [N, T_sel, d*(d+1)//2] fp64
    targets_ep = {"linear": X_ep, "quad": Phi2_ep}

    N = int(X_ep.shape[0])
    n_tr = max(2, min(N - 1, int(round(N * 0.75))))
    n_te = N - n_tr

    sublayers_out: dict[str, dict[str, Any]] = {}
    prev_lin_r2: float | None = None
    prev_quad_r2: float | None = None

    for k in sublayer_order:
        H_ep = torch.cat(chunks[k], dim=0).contiguous()
        res = _cv_svd_ridge_r2_multi_targets(H_ep, targets_ep, train_frac=0.75)
        lin_r2 = float(res["linear"]["r2"])
        quad_r2 = float(res["quad"]["r2"])
        if k == "entry":
            kind = "entry"
            gL_val: int | None = None
        elif k.endswith("_post_attn"):
            kind = "post_attn"
            gL_val = int(k[1:].split("_")[0])
        else:
            kind = "post_mlp"
            gL_val = int(k[1:].split("_")[0])

        sublayers_out[k] = {
            "sublayer_kind": kind,
            "layer": gL_val,
            "linear_r2": lin_r2,
            "quad_r2": quad_r2,
            "best_alpha_linear": float(res["linear"]["best_alpha"]),
            "best_alpha_quad": float(res["quad"]["best_alpha"]),
            "delta_linear_r2": 0.0 if prev_lin_r2 is None else float(lin_r2 - prev_lin_r2),
            "delta_quad_r2": 0.0 if prev_quad_r2 is None else float(quad_r2 - prev_quad_r2),
        }
        prev_lin_r2 = lin_r2
        prev_quad_r2 = quad_r2

    per_layer_attribution: list[dict[str, Any]] = []
    tot_dq_attn = 0.0
    tot_dq_mlp = 0.0
    for loc, gL in enumerate(layer_indices):
        prev_key = "entry" if loc == 0 else f"L{layer_indices[loc - 1]}_post_mlp"
        attn_key = f"L{gL}_post_attn"
        mlp_key = f"L{gL}_post_mlp"

        dq_attn = float(sublayers_out[attn_key]["quad_r2"] - sublayers_out[prev_key]["quad_r2"])
        dq_mlp = float(sublayers_out[mlp_key]["quad_r2"] - sublayers_out[attn_key]["quad_r2"])
        dl_attn = float(sublayers_out[attn_key]["linear_r2"] - sublayers_out[prev_key]["linear_r2"])
        dl_mlp = float(sublayers_out[mlp_key]["linear_r2"] - sublayers_out[attn_key]["linear_r2"])
        tot_dq_attn += dq_attn
        tot_dq_mlp += dq_mlp
        per_layer_attribution.append(
            {
                "local_idx": int(loc),
                "layer": int(gL),
                "post_attn_hook": post_attn_targets[loc][1],
                "prev_quad_r2": float(sublayers_out[prev_key]["quad_r2"]),
                "post_attn_quad_r2": float(sublayers_out[attn_key]["quad_r2"]),
                "post_mlp_quad_r2": float(sublayers_out[mlp_key]["quad_r2"]),
                "delta_quad_r2_attn": dq_attn,
                "delta_quad_r2_mlp": dq_mlp,
                "delta_linear_r2_attn": dl_attn,
                "delta_linear_r2_mlp": dl_mlp,
            }
        )

    entry_q = float(sublayers_out["entry"]["quad_r2"])
    final_q = float(sublayers_out[sublayer_order[-1]]["quad_r2"])
    total_gain = float(final_q - entry_q)
    max_attn_row = max(per_layer_attribution, key=lambda r: r["delta_quad_r2_attn"])
    max_mlp_row = max(per_layer_attribution, key=lambda r: r["delta_quad_r2_mlp"])

    return {
        "length": int(length),
        "n_episodes": N,
        "n_train_episodes": int(n_tr),
        "n_test_episodes": int(n_te),
        "d": d,
        "quad_dim": int(Phi2_ep.shape[-1]),
        "selected_positions": query_positions,
        "layer_indices": layer_indices,
        "sublayer_order": sublayer_order,
        "sublayers": sublayers_out,
        "per_layer_attribution": per_layer_attribution,
        "summary": {
            "entry_linear_r2": float(sublayers_out["entry"]["linear_r2"]),
            "final_linear_r2": float(sublayers_out[sublayer_order[-1]]["linear_r2"]),
            "entry_quad_r2": entry_q,
            "final_quad_r2": final_q,
            "total_quad_r2_gain": total_gain,
            "total_delta_quad_r2_attn": float(tot_dq_attn),
            "total_delta_quad_r2_mlp": float(tot_dq_mlp),
            "mlp_share_of_quad_gain": float(tot_dq_mlp / total_gain) if abs(total_gain) > 1e-12 else 0.0,
            "max_attn_jump_layer": int(max_attn_row["layer"]),
            "max_attn_jump_delta": float(max_attn_row["delta_quad_r2_attn"]),
            "max_mlp_jump_layer": int(max_mlp_row["layer"]),
            "max_mlp_jump_delta": float(max_mlp_row["delta_quad_r2_mlp"]),
        },
    }


# ---------------------------------------------------------------------------
# 3. Circuit Sufficiency Curve (GQA-safe & heterogeneous head_dim-safe)
# ---------------------------------------------------------------------------

def _select_top_english_circuit_heads(
    slice_heads: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Select exact ``k`` deduplicated top English circuit heads (top Induction + top PrevToken)."""
    ind_desc = sorted(slice_heads, key=lambda h: (-float(h["induction"]), int(h["layer"]), int(h["head"])))
    prev_desc = sorted(slice_heads, key=lambda h: (-float(h["prev_token"]), int(h["layer"]), int(h["head"])))

    if k == 0:
        return []
    if k == 1:
        return [ind_desc[0]]

    k_ind = max(1, (k + 1) // 2)
    picked = list(ind_desc[:k_ind])
    seen = {(int(h["layer"]), int(h["head"])) for h in picked}
    for h in prev_desc:
        if len(picked) >= k:
            break
        key = (int(h["layer"]), int(h["head"]))
        if key not in seen:
            picked.append(h)
            seen.add(key)
    for h in ind_desc:
        if len(picked) >= k:
            break
        key = (int(h["layer"]), int(h["head"]))
        if key not in seen:
            picked.append(h)
            seen.add(key)
    if len(picked) != k:
        raise RuntimeError(f"Failed to select exact k={k} heads (got {len(picked)})")
    return picked


@torch.no_grad()
def run_circuit_sufficiency_curve(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    lengths: Sequence[int],
    device: torch.device | str,
    ks: Sequence[int] = (2, 4, 8, 16),
    n_random_draws: int = 10,
    eval_samples: int = 256,
    batch_size: int = 32,
    mean_cache_samples: int = 64,
    seed: int = 91003,
) -> dict[str, Any]:
    """Prove causal circuit SUFFICIENCY via GQA-safe ``o_proj`` pre-hook mean-ablation.

    For each ``k in ks``, keeps ONLY ``k`` top English circuit heads (PrevToken + Induction)
    and mean-ablates all remaining ``total_heads - k`` heads in the slice, comparing against
    ``n_random_draws`` layer-entropy-matched random sufficiency draws, ``intact`` (keep all),
    and ``ablate_all`` (keep 0).
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    if not lengths or not ks or eval_samples < 1 or batch_size < 1 or mean_cache_samples < 1 or n_random_draws < 1:
        raise ValueError(
            f"Invalid args: lengths={lengths}, ks={ks}, eval_samples={eval_samples}, "
            f"batch_size={batch_size}, mean_cache_samples={mean_cache_samples}, n_random_draws={n_random_draws}"
        )

    n_layers = len(backbone.layers)
    layer_indices = [int(L) for L in backbone.layer_indices]
    layer_specs = [_attn_head_spec(lyr.self_attn) for lyr in backbone.layers]
    n_heads = layer_specs[0][0]
    for loc, (nh, _) in enumerate(layer_specs[1:], start=1):
        if nh != n_heads:
            raise ValueError(
                f"Heterogeneous n_heads across slice layers: layer {layer_indices[loc]} has {nh} vs {n_heads}"
            )
    head_dims = [hd for _, hd in layer_specs]
    if int(english_probe["n_heads"]) != n_heads:
        raise ValueError(f"english_probe n_heads ({english_probe['n_heads']}) != backbone ({n_heads})")

    local_of_global = {gL: loc for loc, gL in enumerate(layer_indices)}
    slice_heads = [h for h in english_probe["heads"] if int(h["layer"]) in local_of_global]
    total_heads = n_layers * n_heads
    if len(slice_heads) != total_heads:
        raise ValueError(f"Expected {total_heads} slice heads in english_probe, got {len(slice_heads)}")
    for k in ks:
        if int(k) < 0 or int(k) > total_heads:
            raise ValueError(f"Invalid k={k} in ks={ks} for {total_heads} slice heads")

    cache_batches, total_cache_seqs = _sample_cache_batches(
        task=task,
        lengths=lengths,
        mean_cache_samples=mean_cache_samples,
        batch_size=batch_size,
        tag="whitebox_suff_cache",
        seed=seed,
    )
    eval_batches = _sample_eval_batches(
        task=task,
        lengths=lengths,
        eval_samples=eval_samples,
        batch_size=batch_size,
        tag="whitebox_suff_eval",
        seed=seed,
    )

    dev = torch.device(device)
    was_training = model.training
    model.eval()

    try:
        # 1. Cache per-layer per-head o_proj input means in fp64 -> fp32 [n_heads, head_dim[loc]].
        mean_sums = [torch.zeros(n_heads, head_dims[loc], dtype=torch.float64) for loc in range(n_layers)]
        mean_counts = [0] * n_layers
        cache_handles: list[Any] = []
        for loc, lyr in enumerate(backbone.layers):
            hd_loc = head_dims[loc]

            def _cache_pre(_m: Any, args: Any, _loc: int = loc, _hd: int = hd_loc) -> None:
                x = args[0]
                B, T, _ = x.shape
                mean_sums[_loc] += x.detach().float().reshape(B, T, n_heads, _hd).sum(dim=(0, 1)).double().cpu()
                mean_counts[_loc] += int(B * T)

            cache_handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(_cache_pre))

        try:
            for raw in cache_batches:
                batch_dev = TaskBatch(
                    inputs=raw.inputs.to(dev),
                    targets=raw.targets.to(dev),
                    mask=raw.mask.to(dev),
                    length=raw.length,
                )
                loss, _ = model(batch_dev)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss during sufficiency mean caching: {loss.item()}")
        finally:
            for h in cache_handles:
                h.remove()

        mean_acts = [
            (mean_sums[loc] / max(mean_counts[loc], 1)).float().to(dev)
            for loc in range(n_layers)
        ]

        def _eval_keep_heads(keep_heads: list[dict[str, Any]]) -> tuple[dict[str, float], str]:
            keep_set = {(int(h["layer"]), int(h["head"])) for h in keep_heads}
            by_loc: dict[int, list[int]] = {}
            for h in slice_heads:
                gL, hi = int(h["layer"]), int(h["head"])
                if (gL, hi) not in keep_set:
                    by_loc.setdefault(local_of_global[gL], []).append(hi)

            if not by_loc:
                return _eval_cached_batches(model, eval_batches, lengths, dev)

            handles: list[Any] = []
            try:
                for loc, h_idxs in by_loc.items():
                    idx_t = torch.tensor(sorted(set(h_idxs)), dtype=torch.long, device=dev)
                    mvec = mean_acts[loc]
                    hd_loc = head_dims[loc]

                    def _ablate_pre(
                        _m: Any,
                        args: Any,
                        _idx: Tensor = idx_t,
                        _mv: Tensor = mvec,
                        _hd: int = hd_loc,
                    ) -> tuple[Any, ...]:
                        x = args[0]
                        B, T, D = x.shape
                        xf = x.float().reshape(B, T, n_heads, _hd).clone()
                        xf[:, :, _idx, :] = _mv[_idx].view(1, 1, -1, _hd)
                        return (xf.reshape(B, T, D).to(x.dtype),) + args[1:]

                    handles.append(backbone.layers[loc].self_attn.o_proj.register_forward_pre_hook(_ablate_pre))
                return _eval_cached_batches(model, eval_batches, lengths, dev)
            finally:
                for h in handles:
                    h.remove()

        intact, metric_name = _eval_keep_heads(slice_heads)
        ablate_all, _ = _eval_keep_heads([])

        ind_desc = sorted(slice_heads, key=lambda h: (-float(h["induction"]), int(h["layer"]), int(h["head"])))
        by_k: dict[str, dict[str, Any]] = {}

        for k_raw in ks:
            k = int(k_raw)
            kept_eng = _select_top_english_circuit_heads(slice_heads, k)
            keep_eng_metric, _ = _eval_keep_heads(kept_eng)

            excl = {(int(h["layer"]), int(h["head"])) for h in kept_eng} | {
                (int(h["layer"]), int(h["head"])) for h in ind_desc[: max(8, k)]
            }
            rand_draws: list[dict[str, float]] = []
            if k == 0:
                for _ in range(n_random_draws):
                    rand_draws.append(dict(ablate_all))
            elif k == total_heads:
                # Keeping all heads leaves zero choice for random subsets.
                for _ in range(n_random_draws):
                    rand_draws.append(dict(intact))
            else:
                for di in range(n_random_draws):
                    rng = random.Random(derive_seed(f"whitebox_suff_rand::{seed}::{k}::{di}"))
                    rand_kept = _sample_layer_entropy_matched(kept_eng, slice_heads, excl, rng)
                    rm, _ = _eval_keep_heads(rand_kept)
                    rand_draws.append(rm)

            rand_mean: dict[str, float] = {}
            rand_std: dict[str, float] = {}
            suff_frac: dict[str, float] = {}
            rand_suff_frac: dict[str, float] = {}
            for L in lengths:
                lk = str(int(L))
                vals = [dr[lk] for dr in rand_draws]
                mu = sum(vals) / len(vals)
                var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
                rand_mean[lk] = float(mu)
                rand_std[lk] = float(math.sqrt(var))

                denom = ablate_all[lk] - intact[lk]
                if abs(denom) > 1e-12:
                    suff_frac[lk] = float((ablate_all[lk] - keep_eng_metric[lk]) / denom)
                    rand_suff_frac[lk] = float((ablate_all[lk] - rand_mean[lk]) / denom)
                else:
                    suff_frac[lk] = 0.0
                    rand_suff_frac[lk] = 0.0

            by_k[str(k)] = {
                "k": k,
                "n_kept": k,
                "n_ablated": int(total_heads - k),
                "kept_frac": float(k / total_heads),
                "ablated_frac": float((total_heads - k) / total_heads),
                "keep_english_heads": [[int(h["layer"]), int(h["head"])] for h in kept_eng],
                "keep_english_metric": keep_eng_metric,
                "keep_random_mean": rand_mean,
                "keep_random_std": rand_std,
                "keep_random_draws": rand_draws,
                "sufficiency_fraction": suff_frac,
                "random_sufficiency_fraction": rand_suff_frac,
            }
    finally:
        if was_training:
            model.train()

    return {
        "metric": metric_name,
        "lengths": [int(L) for L in lengths],
        "eval_samples": int(eval_samples),
        "mean_cache_samples": int(total_cache_seqs),
        "n_random_draws": int(n_random_draws),
        "seed": int(seed),
        "layer_indices": layer_indices,
        "n_heads_per_layer": int(n_heads),
        "n_heads_total": int(total_heads),
        "head_dim": head_dims[0] if len(set(head_dims)) == 1 else None,
        "head_dims_per_layer": head_dims,
        "intact": intact,
        "ablate_all": ablate_all,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# 4. Universal Computational Bus Swap & Shared Multi-Task Bus
# ---------------------------------------------------------------------------

def _pad_batch_to_c1a_layout(batch: TaskBatch, src_d: int, dst_d: int = 8) -> TaskBatch:
    """Align a ``d = src_d`` regression batch ``[x_{:src_d}, y, is_x, is_y, is_anchor]`` into
    the ``dst_d`` C1a layout ``[x_{:src_d}, 0_{dst_d-src_d}, y, is_x, is_y, is_anchor]``.

    Preserves exact semantic slots for ``y_val`` and all 3 token-type flags so a frozen
    ``W_in`` trained on ``d = dst_d`` sees zero semantic channel misalignment.
    """
    src_d_i = int(src_d)
    dst_d_i = int(dst_d)
    if src_d_i < 1 or dst_d_i < src_d_i:
        raise ValueError(f"Expected 1 <= src_d <= dst_d, got src_d={src_d_i}, dst_d={dst_d_i}")
    expected_src = src_d_i + 4
    if batch.inputs.ndim != 3 or int(batch.inputs.shape[-1]) != expected_src:
        raise ValueError(
            f"Expected batch.inputs [B, T, {expected_src}] for src_d={src_d_i}, got {tuple(batch.inputs.shape)}"
        )
    if src_d_i == dst_d_i:
        return batch

    B, T, _ = batch.inputs.shape
    padded = torch.zeros(B, T, dst_d_i + 4, dtype=batch.inputs.dtype, device=batch.inputs.device)
    padded[:, :, :src_d_i] = batch.inputs[:, :, :src_d_i]
    padded[:, :, dst_d_i : dst_d_i + 4] = batch.inputs[:, :, src_d_i : src_d_i + 4]
    return TaskBatch(inputs=padded, targets=batch.targets, mask=batch.mask, length=batch.length)


class _AlignedC1aTaskWrapper:
    """Thin task adapter mapping ``[x_{:src_d}, y, is_x, is_y, is_anchor]`` into ``dst_in_dim``."""

    def __init__(self, task: Any, dst_in_dim: int):
        self.task = task
        self.src_in_dim = int(task.input_dim)
        self.dst_in_dim = int(dst_in_dim)
        self.output_dim = int(task.output_dim)
        self.loss_kind = str(getattr(task, "loss_kind", "mse"))
        self.input_dim = self.dst_in_dim
        self.need_pad = self.src_in_dim != self.dst_in_dim

        if self.need_pad:
            if not hasattr(task, "d"):
                raise ValueError(
                    f"Cannot pad task {type(task).__name__} (in_dim={self.src_in_dim} -> {self.dst_in_dim}) without `.d`"
                )
            self.src_d = int(task.d)
            self.dst_d = self.dst_in_dim - 4
            if self.src_in_dim != self.src_d + 4 or self.dst_d < self.src_d:
                raise ValueError(
                    f"Incompatible C1a layout padding: src_in_dim={self.src_in_dim} (d={self.src_d}) -> dst_in_dim={self.dst_in_dim}"
                )
        else:
            self.src_d = int(getattr(task, "d", max(1, self.src_in_dim - 4)))
            self.dst_d = self.src_d

        if hasattr(task, "name"):
            self.name = task.name
        if hasattr(task, "d"):
            self.d = self.src_d

    def sample(self, batch_size: int, length: int, seed: int, **kwargs: Any) -> TaskBatch:
        batch = self.task.sample(batch_size=batch_size, length=length, seed=seed, **kwargs)
        if not self.need_pad:
            return batch
        return _pad_batch_to_c1a_layout(batch, src_d=self.src_d, dst_d=self.dst_d)


def _extract_pre_decoder_features(
    base_model: nn.Module,
    batch: TaskBatch,
    position_ids: Tensor | None = None,
) -> Tensor:
    """Run a ``LinearTransferModel`` or ``DeepSoftRegModel`` up to pre-``decoder`` features ``[B, T, D_readout]``."""
    x = batch.inputs.float()
    if hasattr(base_model, "tap_local_indices") and hasattr(base_model, "band_logits"):
        B = x.shape[0]
        P = int(base_model.num_registers)
        h_data = base_model.input_enc(x).float()
        if getattr(base_model, "proj_in", None) is not None:
            h_data = h_data @ base_model.proj_in.float()
        if P > 0:
            h_in = torch.cat([base_model.soft_registers.expand(B, -1, -1), h_data], dim=1)
        else:
            h_in = h_data
        h_in = base_model.rms_matcher(h_in)

        full_pos: Tensor | None = None
        if position_ids is not None:
            if P > 0:
                reg_pos = (
                    torch.arange(P, device=position_ids.device, dtype=position_ids.dtype)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
                full_pos = torch.cat([reg_pos, position_ids + P], dim=1)
            else:
                full_pos = position_ids

        _, taps = base_model.backbone(h_in, position_ids=full_pos, tap_local_indices=base_model.tap_local_indices)
        w_band = torch.softmax(base_model.band_logits.float(), dim=0)
        h_mix = torch.zeros_like(taps[base_model.tap_local_indices[0]][:, P:, :])
        for bi, idx in enumerate(base_model.tap_local_indices):
            h_mix = h_mix + w_band[bi] * _rms_norm_paramfree(taps[idx][:, P:, :], eps=base_model.rms_eps)
        if getattr(base_model, "proj_out", None) is not None:
            h_mix = h_mix @ base_model.proj_out.float()
        return h_mix

    h = base_model.input_enc(x).float()
    if getattr(base_model, "proj_in", None) is not None:
        h = h @ base_model.proj_in.float()
    if getattr(base_model, "stats_matcher", None) is not None:
        h = base_model.stats_matcher(h)
    h = base_model.backbone(h, position_ids=position_ids).float()
    if getattr(base_model, "proj_out", None) is not None:
        h = h @ base_model.proj_out.float()
    if getattr(base_model, "pre_readout_rmsnorm", False):
        h = _rms_norm_paramfree(h)
    return h


class _FrozenBusReadoutModel(nn.Module):
    """Strictly frozen ``base_model`` bus paired with a single trainable linear readout."""

    def __init__(
        self,
        base_model: nn.Module,
        output_dim: int,
        loss_kind: str = "mse",
        init_seed: int | None = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.loss_kind = str(loss_kind)
        readout_in_dim = (
            int(base_model.proj_dim)
            if getattr(base_model, "proj_dim", None) is not None
            else int(base_model.hidden_dim)
        )
        self.readout_in_dim = readout_in_dim
        self.output_dim = int(output_dim)
        if init_seed is not None:
            torch.manual_seed(int(init_seed))
        self.readout = nn.Linear(readout_in_dim, self.output_dim)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        with torch.no_grad():
            h = _extract_pre_decoder_features(self.base_model, batch, position_ids=position_ids)
        preds = self.readout(h.detach().float()).float()
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)


def _unpack_task_spec(spec: Any) -> tuple[Any, Any]:
    """Accept either a single task object or a ``(train_task, eval_task)`` pair."""
    if isinstance(spec, tuple) and len(spec) == 2:
        return spec[0], spec[1]
    return spec, spec


def run_universal_bus_swap(
    base_model: nn.Module,
    target_tasks: dict[str, Any],
    device: torch.device | str,
    steps: int = 1500,
    lr: float = 3e-3,
    batch_size: int = 64,
    eval_lengths: Sequence[int] = (8, 16, 32, 64),
    eval_samples: int = 256,
    seed: int = 91004,
    train_min_len: int | None = None,
    train_max_len: int | None = None,
    weight_decay: float = 0.01,
    eval_batch_size: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Freeze 100% of ``base_model`` (backbone + ``input_enc`` + ``stats_matcher``) and train
    ONLY a fresh ``nn.Linear(H, out_dim)`` readout on each target task.

    Automatically pads narrower ``d < dst_d`` regression batches via
    ``_pad_batch_to_c1a_layout`` so ``y_val`` and all 3 token-type flags stay aligned.
    """
    if not target_tasks:
        raise ValueError("target_tasks must be non-empty")
    if steps < 1 or batch_size < 1 or eval_samples < 1 or not eval_lengths:
        raise ValueError(
            f"Invalid args: steps={steps}, batch_size={batch_size}, eval_samples={eval_samples}, eval_lengths={eval_lengths}"
        )

    dev = torch.device(device)
    base_model = base_model.to(dev)

    # Strictly freeze 100% of base_model (backbone, input_enc, stats_matcher, decoder, etc.)
    for p in base_model.parameters():
        p.requires_grad_(False)
    for name, p in base_model.named_parameters():
        if p.requires_grad:
            raise AssertionError(f"base_model parameter {name!r} remained trainable after freeze")
    base_model.eval()

    bus_in_dim = int(base_model.input_dim)
    ev_lens = tuple(int(L) for L in eval_lengths)
    ev_bs = int(eval_batch_size) if eval_batch_size is not None else min(int(batch_size), 64)
    default_min_l = min(4, min(ev_lens))
    default_max_l = min(16, max(ev_lens))
    min_l = int(train_min_len) if train_min_len is not None else default_min_l
    max_l = int(train_max_len) if train_max_len is not None else max(min_l, default_max_l)
    if min_l < 1 or max_l < min_l:
        raise ValueError(f"Invalid train length bounds: [{min_l}, {max_l}]")

    warmup = min(100, max(1, steps // 10))
    lr_cfg = TrainConfig(
        total_steps=int(steps),
        lr=float(lr),
        min_lr_ratio=0.05,
        warmup_steps=warmup,
    )

    per_task_out: dict[str, Any] = {}
    for t_name, t_spec in target_tasks.items():
        t0 = time.time()
        raw_train_task, raw_eval_task = _unpack_task_spec(t_spec)
        tr_task = _AlignedC1aTaskWrapper(raw_train_task, dst_in_dim=bus_in_dim)
        ev_task = _AlignedC1aTaskWrapper(raw_eval_task, dst_in_dim=bus_in_dim)
        loss_kind = ev_task.loss_kind

        # Optional zero-shot base-decoder baseline when output_dim & loss_kind match
        zero_shot_base: dict[str, float] | None = None
        if int(base_model.output_dim) == ev_task.output_dim and str(base_model.loss_kind) == loss_kind:
            zero_shot_base = evaluate_lengths(
                model=base_model,
                task=ev_task,
                lengths=ev_lens,
                batch_size=ev_bs,
                samples_per_length=eval_samples,
                device=dev,
                eval_tag=f"whitebox_bus_swap::{seed}::{t_name}",
                return_details=False,
            )  # type: ignore[assignment]

        wrapper = _FrozenBusReadoutModel(
            base_model=base_model,
            output_dim=ev_task.output_dim,
            loss_kind=loss_kind,
            init_seed=derive_seed(f"bus_swap_init::{seed}::{t_name}"),
        ).to(dev)

        # Double-check zero trainable params inside base_model and exact H+1 readout params.
        for name, p in base_model.named_parameters():
            if p.requires_grad:
                raise AssertionError(f"base_model parameter {name!r} became trainable")
        expected_readout_params = wrapper.readout_in_dim * ev_task.output_dim + ev_task.output_dim
        if wrapper.trainable_param_count() != expected_readout_params:
            raise AssertionError(
                f"Expected {expected_readout_params} trainable readout params, got {wrapper.trainable_param_count()}"
            )

        opt = torch.optim.AdamW(
            list(wrapper.readout.parameters()),
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
        len_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"bus_swap_len::{seed}::{t_name}"))

        wrapper.readout.train()
        base_model.eval()
        last_loss = 0.0
        for step in range(steps):
            cur_lr = _cosine_lr(step, lr_cfg)
            for group in opt.param_groups:
                group["lr"] = cur_lr

            L_cur = int(torch.randint(min_l, max_l + 1, (1,), generator=len_gen).item())
            raw_b = tr_task.sample(
                batch_size=batch_size,
                length=L_cur,
                seed=derive_seed(f"bus_swap_train::{seed}::{t_name}::{step}"),
            )
            batch_dev = TaskBatch(
                inputs=raw_b.inputs.to(dev),
                targets=raw_b.targets.to(dev),
                mask=raw_b.mask.to(dev),
                length=raw_b.length,
            )
            opt.zero_grad(set_to_none=True)
            loss, _ = wrapper(batch_dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite readout loss on {t_name} at step {step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.readout.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())

        wrapper.eval()
        want_details = loss_kind in ("mse", "ce_groups")
        ev_res = evaluate_lengths(
            model=wrapper,
            task=ev_task,
            lengths=ev_lens,
            batch_size=ev_bs,
            samples_per_length=eval_samples,
            device=dev,
            eval_tag=f"whitebox_bus_swap::{seed}::{t_name}",
            return_details=want_details,
        )
        if want_details:
            final_eval, eval_details = ev_res  # type: ignore[misc]
        else:
            final_eval, eval_details = ev_res, {}  # type: ignore[assignment]

        if verbose:
            err_s = " ".join(f"L{k}={v:.4f}" for k, v in final_eval.items())
            print(f"[bus_swap:{t_name}] steps={steps} params={expected_readout_params} | {err_s}", flush=True)

        per_task_out[t_name] = {
            "loss_kind": loss_kind,
            "src_input_dim": tr_task.src_in_dim,
            "bus_input_dim": bus_in_dim,
            "padded_zero_channels": int(tr_task.dst_d - tr_task.src_d) if tr_task.need_pad else 0,
            "trainable_params": int(expected_readout_params),
            "frozen_params": int(wrapper.frozen_param_count()),
            "steps": int(steps),
            "lr": float(lr),
            "final_train_loss": float(last_loss),
            "zero_shot_base_eval": zero_shot_base,
            "final_eval": final_eval,
            "eval_details": eval_details,
            "wall_s": round(time.time() - t0, 2),
        }

    return {
        "bus_input_dim": bus_in_dim,
        "steps": int(steps),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "eval_lengths": list(ev_lens),
        "eval_samples": int(eval_samples),
        "seed": int(seed),
        "tasks": per_task_out,
    }


def train_shared_multitask_bus(
    backbone: nn.Module,
    stats_matcher: nn.Module | None,
    train_tasks: dict[str, Any],
    heldout_tasks: dict[str, Any],
    device: torch.device | str,
    steps: int = 4000,
    lr: float = 1e-3,
    batch_size: int = 64,
    eval_lengths: Sequence[int] = (8, 16, 32, 64),
    eval_samples: int = 256,
    heldout_readout_steps: int = 1500,
    heldout_readout_lr: float = 3e-3,
    seed: int = 91005,
    train_min_len: int | None = None,
    train_max_len: int | None = None,
    weight_decay: float = 0.01,
    eval_batch_size: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train ONE shared ``W_in`` jointly on ``train_tasks`` (e.g. ``{C1a, C1c}``) with tiny
    per-task linear readouts, freeze ``W_in``, and evaluate readout-only transfer to ``heldout_tasks``.
    """
    if not train_tasks:
        raise ValueError("train_tasks must be non-empty")
    if steps < 1 or batch_size < 1 or eval_samples < 1 or not eval_lengths:
        raise ValueError(
            f"Invalid args: steps={steps}, batch_size={batch_size}, eval_samples={eval_samples}, eval_lengths={eval_lengths}"
        )

    dev = torch.device(device)
    for name, p in backbone.named_parameters():
        if p.requires_grad:
            raise AssertionError(f"Backbone parameter {name!r} must be frozen in train_shared_multitask_bus")

    all_raw_tasks = []
    for spec in list(train_tasks.values()) + list(heldout_tasks.values()):
        tr_t, ev_t = _unpack_task_spec(spec)
        all_raw_tasks.extend([tr_t, ev_t])
    bus_in_dim = max(int(t.input_dim) for t in all_raw_tasks)

    ev_lens = tuple(int(L) for L in eval_lengths)
    ev_bs = int(eval_batch_size) if eval_batch_size is not None else min(int(batch_size), 64)
    min_l = int(train_min_len) if train_min_len is not None else min(4, min(ev_lens))
    max_l = int(train_max_len) if train_max_len is not None else max(min_l, min(16, max(ev_lens)))

    # Shared bus container: LinearTransferModel holds the single shared input_enc + stats_matcher + frozen backbone.
    first_train_raw = _unpack_task_spec(next(iter(train_tasks.values())))[0]
    shared_model = LinearTransferModel(
        backbone=backbone,
        input_dim=bus_in_dim,
        output_dim=int(first_train_raw.output_dim),
        stats_matcher=stats_matcher,
        init_seed=int(seed),
        loss_kind=str(getattr(first_train_raw, "loss_kind", "mse")),
    ).to(dev)
    # Freeze unused default decoder on shared_model; train dedicated per-task readouts instead.
    for p in shared_model.decoder.parameters():
        p.requires_grad_(False)

    aligned_train: dict[str, tuple[_AlignedC1aTaskWrapper, _AlignedC1aTaskWrapper]] = {}
    readouts = nn.ModuleDict()
    for t_name, t_spec in train_tasks.items():
        tr_raw, ev_raw = _unpack_task_spec(t_spec)
        tr_w = _AlignedC1aTaskWrapper(tr_raw, dst_in_dim=bus_in_dim)
        ev_w = _AlignedC1aTaskWrapper(ev_raw, dst_in_dim=bus_in_dim)
        aligned_train[t_name] = (tr_w, ev_w)
        torch.manual_seed(derive_seed(f"multitask_readout_init::{seed}::{t_name}"))
        readouts[t_name] = nn.Linear(int(shared_model.hidden_dim), ev_w.output_dim).to(dev)

    trainable_params: list[nn.Parameter] = [
        p for p in shared_model.parameters() if p.requires_grad
    ] + list(readouts.parameters())
    if not trainable_params:
        raise RuntimeError("No trainable parameters in train_shared_multitask_bus")

    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
    warmup = min(300, max(1, steps // 10))
    lr_cfg = TrainConfig(total_steps=int(steps), lr=float(lr), min_lr_ratio=0.05, warmup_steps=warmup)
    len_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"multitask_len::{seed}"))

    t0 = time.time()
    shared_model.train()
    backbone.eval()
    readouts.train()

    task_names = list(aligned_train.keys())
    last_losses: dict[str, float] = {}
    for step in range(steps):
        cur_lr = _cosine_lr(step, lr_cfg)
        for group in opt.param_groups:
            group["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        total_loss: Tensor | None = None
        for t_name in task_names:
            tr_w, _ = aligned_train[t_name]
            L_cur = int(torch.randint(min_l, max_l + 1, (1,), generator=len_gen).item())
            raw_b = tr_w.sample(
                batch_size=batch_size,
                length=L_cur,
                seed=derive_seed(f"multitask_train::{seed}::{t_name}::{step}"),
            )
            batch_dev = TaskBatch(
                inputs=raw_b.inputs.to(dev),
                targets=raw_b.targets.to(dev),
                mask=raw_b.mask.to(dev),
                length=raw_b.length,
            )
            h = _extract_pre_decoder_features(shared_model, batch_dev)
            preds = readouts[t_name](h).float()
            loss_t, _ = _compute_loss_and_metric(preds, batch_dev, tr_w.loss_kind)
            if not torch.isfinite(loss_t):
                raise RuntimeError(f"Non-finite multitask loss on {t_name} at step {step}: {loss_t.item()}")
            last_losses[t_name] = float(loss_t.item())
            scaled = loss_t / float(len(task_names))
            total_loss = scaled if total_loss is None else (total_loss + scaled)

        assert total_loss is not None
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

    train_wall_s = round(time.time() - t0, 2)

    # Freeze 100% of shared_model before evaluating train tasks & transferring to heldout tasks.
    for p in shared_model.parameters():
        p.requires_grad_(False)
    shared_model.eval()
    readouts.eval()

    train_task_evals: dict[str, Any] = {}
    for t_name in task_names:
        _, ev_w = aligned_train[t_name]
        eval_wrap = _FrozenBusReadoutModel(shared_model, output_dim=ev_w.output_dim, loss_kind=ev_w.loss_kind).to(dev)
        eval_wrap.readout.load_state_dict(readouts[t_name].state_dict())
        eval_wrap.eval()
        want_details = ev_w.loss_kind in ("mse", "ce_groups")
        ev_res = evaluate_lengths(
            model=eval_wrap,
            task=ev_w,
            lengths=ev_lens,
            batch_size=ev_bs,
            samples_per_length=eval_samples,
            device=dev,
            eval_tag=f"whitebox_multitask_train::{seed}::{t_name}",
            return_details=want_details,
        )
        if want_details:
            fe, ed = ev_res  # type: ignore[misc]
        else:
            fe, ed = ev_res, {}  # type: ignore[assignment]
        train_task_evals[t_name] = {
            "loss_kind": ev_w.loss_kind,
            "final_train_loss": float(last_losses.get(t_name, 0.0)),
            "readout_params": int(sum(p.numel() for p in readouts[t_name].parameters())),
            "final_eval": fe,
            "eval_details": ed,
        }
        if verbose:
            err_s = " ".join(f"L{k}={v:.4f}" for k, v in fe.items())
            print(f"[multitask_bus:{t_name}] {err_s}", flush=True)

    heldout_transfer: dict[str, Any] = {}
    if heldout_tasks:
        heldout_transfer = run_universal_bus_swap(
            base_model=shared_model,
            target_tasks=heldout_tasks,
            device=dev,
            steps=heldout_readout_steps,
            lr=heldout_readout_lr,
            batch_size=batch_size,
            eval_lengths=ev_lens,
            eval_samples=eval_samples,
            seed=derive_seed(f"multitask_heldout::{seed}"),
            train_min_len=min_l,
            train_max_len=max_l,
            weight_decay=weight_decay,
            eval_batch_size=ev_bs,
            verbose=verbose,
        )

    return {
        "bus_input_dim": int(bus_in_dim),
        "shared_encoder_params": int(sum(p.numel() for p in shared_model.input_enc.parameters())),
        "steps": int(steps),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "eval_lengths": list(ev_lens),
        "eval_samples": int(eval_samples),
        "seed": int(seed),
        "train_wall_s": train_wall_s,
        "train_tasks": train_task_evals,
        "heldout_transfer": heldout_transfer,
    }
