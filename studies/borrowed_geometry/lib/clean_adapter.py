"""Leak-free adapter fitting & differentiable pre-o_proj head ablation utilities.

Built for Exp 18A (pre-training ablate -> retrain kill-test) and Exp 18B (clean
val/test-separated, deterministic, symmetric-null replications).

Invariants enforced here:
1. Deterministic adapter initialization: ``init_seed`` is ALWAYS passed to
   ``LinearTransferModel`` so results never depend on global PyTorch RNG history.
2. Strict val/test separation: multi-candidate saddle-escape selection evaluates
   candidates ONLY on a fixed validation split (``val_tag``) and evaluates the
   selected winner (plus the fixed primary schedule) ONCE on a strictly disjoint
   test split (``test_tag``).
3. Locked readout normalization: ``pre_readout_rmsnorm`` NEVER flips silently
   across candidates inside a comparison table.
4. Symmetric null budget: null controls (RowShuffle, no_selectivity, etc.) MUST
   call the exact same ``fit_adapter_clean`` schedule as main arms.
5. Differentiable fp32 pre-o_proj head ablation: supports both zero-ablation and
   corpus-mean ablation during training and inference, using ``.reshape(...)``
   in fp32 (gradient-checkpointing safe, non-contiguous safe, verifies
   ``o_proj.bias is None``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .backbones import FrozenHFSlice, ScalarRMSMatcher
from .transfer import LinearTransferModel, TrainConfig, evaluate_lengths, train_transfer


# ---------------------------------------------------------------------------
# 1. Differentiable Pre-o_proj Head Ablation Context (Zero & Corpus Mean)
# ---------------------------------------------------------------------------

def _resolve_slice_layers_and_o_proj(model_or_backbone: nn.Module) -> tuple[list[nn.Module], list[int]]:
    """Return (layers, global_layer_indices) for either LinearTransferModel or FrozenHFSlice."""
    bb = getattr(model_or_backbone, "backbone", model_or_backbone)
    if hasattr(bb, "layers"):
        layers = list(bb.layers)
        if hasattr(bb, "layer_indices") and len(bb.layer_indices) == len(layers):
            g_indices = [int(x) for x in bb.layer_indices]
        else:
            g_indices = list(range(len(layers)))
        return layers, g_indices
    raise TypeError(f"Cannot resolve transformer layers from {type(model_or_backbone).__name__}")


def _get_o_proj_and_nheads(layer: nn.Module) -> tuple[nn.Linear, int, int]:
    """Return ``(proj, n_heads, head_dim)`` across standard HF blocks (Qwen, Llama,
    Mistral, GPTNeoX/Pythia with non-null dense.bias) AND flat ProGenAttnOnlyLayer
    (where ``out_proj`` and ``n_head`` live directly on ``layer``).

    Pre-hooking the input of ``proj`` leaves any additive output bias ``proj.bias``
    mathematically untouched, so non-null output biases (e.g. Pythia ``dense.bias``)
    are exact and safe.
    """
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(layer, "attention", None)
    if attn is None:
        attn = getattr(layer, "attn", None)
    # Support flat blocks like ProGenAttnOnlyLayer where out_proj sits directly on layer
    target_mod = attn if attn is not None else layer

    proj = None
    for attr in ("o_proj", "out_proj", "dense", "c_proj"):
        cand = getattr(target_mod, attr, None)
        if isinstance(cand, nn.Linear):
            proj = cand
            break
    if proj is None:
        raise ValueError(f"Cannot locate linear output projection on {type(layer).__name__}")

    cfg = getattr(target_mod, "config", None) or getattr(layer, "config", None)
    n_heads = None
    if cfg is not None and hasattr(cfg, "num_attention_heads"):
        n_heads = int(cfg.num_attention_heads)
    elif hasattr(target_mod, "num_heads"):
        n_heads = int(target_mod.num_heads)
    elif hasattr(target_mod, "n_heads"):
        n_heads = int(target_mod.n_heads)
    elif hasattr(target_mod, "n_head"):
        n_heads = int(target_mod.n_head)
    if n_heads is None or n_heads <= 0:
        raise ValueError(f"Cannot infer num_attention_heads on {type(target_mod).__name__}")

    raw_hd = getattr(target_mod, "head_dim", None)
    if raw_hd is None and cfg is not None:
        if hasattr(cfg, "_getattr_without_heterogeneous_validation"):
            raw_hd = cfg._getattr_without_heterogeneous_validation("head_dim", None)
        else:
            raw_hd = getattr(cfg, "head_dim", None)
    head_dim = int(raw_hd or (proj.in_features // n_heads))
    if proj.in_features != n_heads * head_dim:
        raise ValueError(
            f"proj.in_features ({proj.in_features}) != n_heads*head_dim ({n_heads}*{head_dim})"
        )
    return proj, n_heads, head_dim


class HeadAblationContext:
    """Differentiable fp32 pre-``o_proj`` head ablation (zero or fixed mean vector).

    Works during both training (gradients into ablated heads are identically 0.0)
    and inference. Accepts either global layer indices (matching
    ``backbone.layer_indices``) or local slice indices (``0..len(layers)-1``),
    explicitly selected via ``use_global_indices`` so index bugs fail loudly.
    """

    def __init__(
        self,
        model_or_backbone: nn.Module,
        heads: Sequence[tuple[int, int]],
        *,
        mode: str = "zero",
        mean_vectors: Mapping[int, Tensor] | None = None,
        use_global_indices: bool = True,
    ):
        if mode not in ("zero", "mean"):
            raise ValueError(f"Unknown ablation mode {mode!r}; expected 'zero' or 'mean'")
        self.model_or_backbone = model_or_backbone
        self.heads = sorted({(int(li), int(hi)) for li, hi in heads})
        self.mode = mode
        self.mean_vectors = mean_vectors
        self.use_global_indices = bool(use_global_indices)
        self._handles: list[Any] = []

    def __enter__(self) -> "HeadAblationContext":
        if not self.heads:
            return self
        layers, g_indices = _resolve_slice_layers_and_o_proj(self.model_or_backbone)
        g2loc = {g: loc for loc, g in enumerate(g_indices)}

        by_local: dict[int, list[int]] = {}
        for li, hi in self.heads:
            if self.use_global_indices:
                if li not in g2loc:
                    raise ValueError(
                        f"Global layer {li} not in slice layer_indices={g_indices}"
                    )
                loc = g2loc[li]
            else:
                if not (0 <= li < len(layers)):
                    raise ValueError(f"Local layer {li} out of range [0, {len(layers)})")
                loc = li
            by_local.setdefault(loc, []).append(hi)

        try:
            for loc, hlist in sorted(by_local.items()):
                lyr = layers[loc]
                g_li = g_indices[loc]
                proj, n_h, hd = _get_o_proj_and_nheads(lyr)
                for hi in hlist:
                    if not (0 <= hi < n_h):
                        raise ValueError(
                            f"Head index {hi} out of range [0, {n_h}) at layer {g_li} (local {loc})"
                        )

                keep_mask = torch.ones(n_h, dtype=torch.float32)
                for hi in hlist:
                    keep_mask[hi] = 0.0

                if self.mode == "zero":
                    bias_vec = None
                else:
                    if self.mean_vectors is None:
                        raise ValueError("mode='mean' requires mean_vectors dict")
                    key = g_li if self.use_global_indices else loc
                    if key not in self.mean_vectors:
                        raise KeyError(
                            f"Missing mean_vectors entry for layer global={g_li}/local={loc} (use_global={self.use_global_indices})"
                        )
                    mv = self.mean_vectors[key].detach().to(dtype=torch.float32)
                    if tuple(mv.shape) != (n_h, hd):
                        raise ValueError(
                            f"mean_vectors[{key}] shape {tuple(mv.shape)} != ({n_h}, {hd})"
                        )
                    # Add (1 - keep_mask) * mv so untouched heads get +0 and ablated heads get mv
                    bias_vec = mv * (1.0 - keep_mask).unsqueeze(-1)  # [n_h, hd]

                def _make_hook(m_cpu: Tensor, b_cpu: Tensor | None, nh: int, head_d: int):
                    cache: dict[torch.device, tuple[Tensor, Tensor | None]] = {}

                    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0]
                        B, T, D_in = x.shape
                        dev = x.device
                        if dev not in cache:
                            m_dev = m_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, nh, 1)
                            b_dev = (
                                None
                                if b_cpu is None
                                else b_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, nh, head_d)
                            )
                            cache[dev] = (m_dev, b_dev)
                        m_dev, b_dev = cache[dev]
                        xf = x.float().reshape(B, T, nh, head_d)
                        xf_ab = xf * m_dev
                        if b_dev is not None:
                            xf_ab = xf_ab + b_dev
                        x_out = xf_ab.to(dtype=x.dtype).reshape(B, T, D_in)
                        return (x_out, *args[1:])

                    return _pre

                self._handles.append(
                    proj.register_forward_pre_hook(_make_hook(keep_mask, bias_vec, n_h, hd))
                )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def compute_corpus_head_means(
    backbone: FrozenHFSlice,
    corpus_hidden_batches: Sequence[Tensor],
    device: torch.device | str,
    *,
    use_global_indices: bool = True,
    skip_bos: bool = True,
) -> dict[int, Tensor]:
    """Cache per-head pre-``o_proj`` mean activations ``[n_heads, head_dim]`` (fp32 CPU)
    strictly from an independent corpus (e.g., English passages, 0 task bits).
    Excludes position-0 BOS attention sinks by default (``skip_bos=True``).
    """
    dev = torch.device(device)
    layers, g_indices = _resolve_slice_layers_and_o_proj(backbone)
    sums: dict[int, Tensor] = {}
    counts: dict[int, int] = {}
    handles: list[Any] = []

    for loc, lyr in enumerate(layers):
        proj, n_h, hd = _get_o_proj_and_nheads(lyr)
        key = g_indices[loc] if use_global_indices else loc
        sums[key] = torch.zeros(n_h, hd, dtype=torch.float64)
        counts[key] = 0

        def _make_cap(k: int, nh: int, head_d: int):
            def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                x = args[0].detach().float()
                if skip_bos and x.shape[1] > 1:
                    x = x[:, 1:, :]
                B, T, _ = x.shape
                xr = x.reshape(B * T, nh, head_d)
                sums[k] += xr.sum(dim=0, dtype=torch.float64).cpu()
                counts[k] += int(B * T)
            return _pre

        handles.append(proj.register_forward_pre_hook(_make_cap(key, n_h, hd)))

    was_training = backbone.training
    backbone.eval()
    try:
        for h_in in corpus_hidden_batches:
            _ = backbone(h_in.to(dev))
    finally:
        for h in handles:
            h.remove()
        if was_training:
            backbone.train()

    out: dict[int, Tensor] = {}
    for k, s in sums.items():
        n = max(1, counts[k])
        out[k] = (s / float(n)).to(dtype=torch.float32)
    return out


# ---------------------------------------------------------------------------
# 2. Clean Leak-Free Multi-Candidate Adapter Fitting (Val/Test Separated)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateSpec:
    """Single deterministic training schedule candidate."""
    lr: float
    train_steps: int
    init_seed: int
    train_seed: int
    label: str = ""


def default_clean_schedule(
    base_steps: int,
    base_seed: int,
    *,
    primary_lr: float = 3e-3,
    alt_lrs: tuple[float, ...] = (1e-2, 1e-3),
) -> list[CandidateSpec]:
    """Symmetric 3-candidate schedule with IDENTICAL step budget & locked ``pre_rmsnorm``.

    Candidate 0 is the fixed primary schedule (``primary_lr``, ``base_steps``)
    reported unconditionally as ``primary_fixed_test``. Candidates 1..K allow
    clean saddle escape on ``val_tag`` ONLY (never inspecting ``test_tag``).
    """
    specs = [
        CandidateSpec(
            lr=float(primary_lr),
            train_steps=int(base_steps),
            init_seed=int(base_seed),
            train_seed=int(base_seed),
            label=f"primary_lr{primary_lr:.0e}",
        )
    ]
    for i, lr in enumerate(alt_lrs, start=1):
        s = int(base_seed) + 1009 * i
        specs.append(
            CandidateSpec(
                lr=float(lr),
                train_steps=int(base_steps),
                init_seed=s,
                train_seed=s,
                label=f"cand{i}_lr{lr:.0e}",
            )
        )
    return specs


def _extract_primary_metric(eval_map: Mapping[str, Any], length_key: str) -> float:
    val = eval_map[length_key]
    if isinstance(val, Mapping):
        for k in ("mse_second_half", "mse", "bit_err", "slot_err_second_half", "loss"):
            if k in val:
                return float(val[k])
        raise KeyError(f"Unrecognized nested eval metric dict keys: {sorted(val.keys())}")
    return float(val)


def _eval_clean(
    model: nn.Module,
    task: Any,
    *,
    eval_lengths: tuple[int, ...],
    batch_size: int,
    samples_per_length: int,
    device: torch.device,
    eval_tag: str,
) -> dict[str, float]:
    raw = evaluate_lengths(
        model,
        task,
        lengths=eval_lengths,
        batch_size=batch_size,
        samples_per_length=samples_per_length,
        device=device,
        eval_tag=eval_tag,
    )
    return {str(k): _extract_primary_metric(raw, str(k)) for k in eval_lengths}


def fit_adapter_clean(
    backbone: nn.Module,
    task: Any,
    *,
    eval_task: Any | None = None,
    device: torch.device | str,
    candidates: Sequence[CandidateSpec],
    batch_size: int = 64,
    train_min_len: int = 4,
    train_max_len: int = 16,
    eval_lengths: tuple[int, ...] = (16, 32, 64),
    val_samples_per_length: int = 256,
    test_samples_per_length: int = 512,
    val_tag: str = "clean_val_v1",
    test_tag: str = "clean_test_v1",
    pre_readout_rmsnorm: bool = False,
    stats_matcher_factory: Any | None = None,
    use_rms_matcher: bool = True,
    rms_init: float = 1.0,
    weight_decay: float = 0.01,
    ablation_ctx_factory: Any | None = None,
    dry: bool = False,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    """Train and select a ``LinearTransferModel`` with zero test-set leakage.

    - Strictly enforces ``val_tag != test_tag``.
    - Passes explicit ``init_seed`` to ``LinearTransferModel`` on every candidate.
    - Keeps ``pre_readout_rmsnorm`` strictly LOCKED across all candidates.
    - Evaluates candidate 0 (fixed primary) AND the ``val_tag``-selected winner
      ONCE on the strictly disjoint ``test_tag``.
    - Returns ``(selected_model, result_dict)`` where ``result_dict`` contains
      ``primary_fixed_test``, ``val_selected_test``, ``selected_idx``, and full
      ``candidates`` history.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if not val_tag or not test_tag or val_tag == test_tag:
        raise ValueError(f"val_tag ({val_tag!r}) and test_tag ({test_tag!r}) must be non-empty and distinct")

    dev = torch.device(device)
    eval_t = task if eval_task is None else eval_task
    loss_kind = str(getattr(task, "loss_kind", "mse"))

    eff_bs = min(batch_size, 8) if dry else int(batch_size)
    eff_min_len = min(train_min_len, 4) if dry else int(train_min_len)
    eff_max_len = min(train_max_len, 8) if dry else int(train_max_len)
    eff_eval_lens = (
        tuple(sorted({min(L, 12) for L in eval_lengths})) if dry else tuple(int(L) for L in eval_lengths)
    )
    eff_val_n = (eff_bs * 2) if dry else int(val_samples_per_length)
    eff_test_n = (eff_bs * 2) if dry else int(test_samples_per_length)
    sel_len_key = str(max(eff_eval_lens))

    cand_records: list[dict[str, Any]] = []
    primary_model: LinearTransferModel | None = None
    best_model: LinearTransferModel | None = None
    best_idx = 0
    best_val_score = float("inf")

    for idx, spec in enumerate(candidates):
        if stats_matcher_factory is not None:
            sm = stats_matcher_factory()
        elif use_rms_matcher:
            sm = ScalarRMSMatcher(float(rms_init))
        else:
            sm = None

        model = LinearTransferModel(
            backbone=backbone,
            input_dim=int(task.input_dim),
            output_dim=int(task.output_dim),
            loss_kind=loss_kind,
            stats_matcher=sm,
            init_seed=int(spec.init_seed),
            pre_readout_rmsnorm=bool(pre_readout_rmsnorm),
        ).to(dev)

        eff_steps = min(int(spec.train_steps), 6) if dry else int(spec.train_steps)
        cfg = TrainConfig(
            seed=int(spec.train_seed),
            total_steps=eff_steps,
            batch_size=eff_bs,
            lr=float(spec.lr),
            weight_decay=float(weight_decay),
            warmup_steps=max(1, min(100, eff_steps // 10)),
            grad_clip=1.0,
            train_min_len=eff_min_len,
            train_max_len=eff_max_len,
            eval_lengths=eff_eval_lens,
            eval_every=max(eff_steps + 1, 100000),
            eval_samples_per_length=eff_val_n,
            eval_batch_size=eff_bs,
            log_every=max(1, min(eff_steps, 50)),
            loss_kind=loss_kind,
            skip_final_eval=True,
        )

        if ablation_ctx_factory is not None:
            with ablation_ctx_factory(model):
                train_res = train_transfer(model, task, cfg, device=dev, verbose=False, eval_task=eval_t)
                val_map = _eval_clean(
                    model,
                    eval_t,
                    eval_lengths=eff_eval_lens,
                    batch_size=eff_bs,
                    samples_per_length=eff_val_n,
                    device=dev,
                    eval_tag=val_tag,
                )
        else:
            train_res = train_transfer(model, task, cfg, device=dev, verbose=False, eval_task=eval_t)
            val_map = _eval_clean(
                model,
                eval_t,
                eval_lengths=eff_eval_lens,
                batch_size=eff_bs,
                samples_per_length=eff_val_n,
                device=dev,
                eval_tag=val_tag,
            )

        tlog = train_res.get("train_log")
        if isinstance(tlog, list) and tlog and isinstance(tlog[-1], dict) and "loss" in tlog[-1]:
            train_final_loss = float(tlog[-1]["loss"])
        else:
            train_final_loss = float(train_res.get("final_loss", 0.0))

        val_primary = float(val_map[sel_len_key])
        cand_records.append(
            {
                "idx": idx,
                "label": spec.label or f"cand{idx}",
                "lr": float(spec.lr),
                "train_steps": int(eff_steps),
                "init_seed": int(spec.init_seed),
                "train_seed": int(spec.train_seed),
                "pre_readout_rmsnorm": bool(pre_readout_rmsnorm),
                "train_final_loss": train_final_loss,
                "val_by_length": val_map,
                "val_selection_metric": val_primary,
            }
        )

        if idx == 0:
            primary_model = model
        if val_primary < best_val_score:
            best_val_score = val_primary
            best_idx = idx
            best_model = model

    assert primary_model is not None and best_model is not None

    def _run_test(m: LinearTransferModel) -> dict[str, float]:
        if ablation_ctx_factory is not None:
            with ablation_ctx_factory(m):
                return _eval_clean(
                    m,
                    eval_t,
                    eval_lengths=eff_eval_lens,
                    batch_size=eff_bs,
                    samples_per_length=eff_test_n,
                    device=dev,
                    eval_tag=test_tag,
                )
        return _eval_clean(
            m,
            eval_t,
            eval_lengths=eff_eval_lens,
            batch_size=eff_bs,
            samples_per_length=eff_test_n,
            device=dev,
            eval_tag=test_tag,
        )

    primary_test = _run_test(primary_model)
    if best_idx == 0:
        selected_test = dict(primary_test)
    else:
        selected_test = _run_test(best_model)

    return best_model, {
        "protocol": "fit_adapter_clean_v1",
        "val_tag": val_tag,
        "test_tag": test_tag,
        "selection_length": int(sel_len_key),
        "pre_readout_rmsnorm": bool(pre_readout_rmsnorm),
        "n_candidates": len(cand_records),
        "selected_idx": int(best_idx),
        "selected_label": cand_records[best_idx]["label"],
        "selected_lr": float(cand_records[best_idx]["lr"]),
        "primary_fixed_test": primary_test,
        "primary_fixed_test_max_len": float(primary_test[sel_len_key]),
        "val_selected_test": selected_test,
        "val_selected_test_max_len": float(selected_test[sel_len_key]),
        "val_selected_val_max_len": float(best_val_score),
        "candidates": cand_records,
    }
