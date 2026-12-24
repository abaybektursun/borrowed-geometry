"""Exp 11A ("The Pure-Attention Crystal: Dense vs. MoE Factorization & Memory Boundary") core library.

Provides:
  - ``strip_mlps_inplace``: physically replace every layer's MLP/MoE with ``_ZeroMLP`` and
    report exact parameter compression.
  - ``benchmark_b1_latency``: measure true ``B=1, T=seq_len`` forward latency (ms, Hz) and
    exact serialized ``state_dict`` size on disk (MB).
  - ``evaluate_zero_shot_mlp_ablation``: apples-to-apples zero-shot MLP ablation on an
    already-trained ``LinearTransferModel`` WITHOUT retraining ``(W_in, W_out)``.
  - ``evaluate_symmetric_slice_wikitext_ppl``: full causal LM WikiText-2 PPL intact vs. with
    ONLY ``layers[start_layer:end_layer]`` MLPs replaced by ``_ZeroMLP``.
"""
from __future__ import annotations

import gc
import inspect
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    FrozenHFSlice,
    _ZeroMLP,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _layer_mlp_expects_tuple,
    _replace_layer_mlp_with_zero,
)
from .tasks import TaskBatch
from .transfer import LinearTransferModel, evaluate_lengths


def strip_mlps_inplace(slice_mod: FrozenHFSlice) -> dict[str, Any]:
    """Physically replace ``layer.mlp`` (or MoE MLP) on every layer of ``slice_mod`` with ``_ZeroMLP``.

    Frees all MLP/MoE parameter tensors in place and returns exact parameter compression stats:
    ``{removed_params, remaining_params, total_params_before, compression_ratio, num_layers_stripped}``.
    """
    layers = getattr(slice_mod, "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        raise ValueError(
            f"strip_mlps_inplace expected a module with a non-empty nn.ModuleList at .layers, "
            f"got {type(slice_mod).__name__}"
        )

    total_before = sum(p.numel() for p in slice_mod.parameters())
    removed_sum = 0
    for layer in layers:
        _, removed = _replace_layer_mlp_with_zero(layer)
        removed_sum += removed

    if hasattr(slice_mod, "zero_mlp"):
        slice_mod.zero_mlp = True

    remaining_params = sum(p.numel() for p in slice_mod.parameters())
    removed_params = total_before - remaining_params
    if removed_params != removed_sum:
        raise RuntimeError(
            f"Parameter accounting mismatch during strip_mlps_inplace: "
            f"delta={removed_params} vs layer_sum={removed_sum}"
        )

    compression_ratio = (
        float(total_before) / float(remaining_params) if remaining_params > 0 else float("inf")
    )
    return {
        "removed_params": int(removed_params),
        "remaining_params": int(remaining_params),
        "total_params_before": int(total_before),
        "compression_ratio": float(compression_ratio),
        "num_layers_stripped": int(len(layers)),
    }


def _build_dummy_transfer_batch(
    model: nn.Module,
    seq_len: int,
    input_dim: int,
    device: torch.device,
) -> TaskBatch:
    output_dim = int(getattr(model, "output_dim"))
    loss_kind = str(getattr(model, "loss_kind", "bce"))
    inputs = torch.randn((1, seq_len, input_dim), device=device, dtype=torch.float32)
    mask = torch.zeros((1, seq_len), device=device, dtype=torch.float32)
    mask[:, -1] = 1.0
    if loss_kind == "ce_groups":
        targets = torch.zeros((1, seq_len, 1), device=device, dtype=torch.long)
    elif loss_kind == "bce":
        targets = torch.zeros((1, seq_len, output_dim), device=device, dtype=torch.float32)
    else:
        targets = torch.zeros((1, seq_len, output_dim), device=device, dtype=torch.float32)
    return TaskBatch(inputs=inputs, targets=targets, mask=mask, length=seq_len)


@torch.no_grad()
def benchmark_b1_latency(
    model: nn.Module,
    seq_len: int = 32,
    input_dim: int | None = None,
    device: str | torch.device = "cpu",
    n_warmup: int = 10,
    n_iters: int = 50,
) -> dict[str, Any]:
    """Measure true ``B=1, T=seq_len`` forward latency (ms, Hz) and serialized ``state_dict`` size (MB).

    Supports both ``FrozenHFSlice``/backbone modules (taking ``[1, T, H]``) and transfer wrappers
    like ``LinearTransferModel`` (taking ``TaskBatch``). Synchronizes CUDA when ``device`` is CUDA.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    dev = torch.device(device)
    is_transfer_wrapper = isinstance(model, LinearTransferModel) or (
        hasattr(model, "input_enc")
        and hasattr(model, "decoder")
        and hasattr(model, "loss_kind")
        and hasattr(model, "output_dim")
    )

    if input_dim is None:
        if is_transfer_wrapper and hasattr(model, "input_dim"):
            resolved_input_dim = int(getattr(model, "input_dim"))
        elif hasattr(model, "hidden_dim"):
            resolved_input_dim = int(getattr(model, "hidden_dim"))
        elif hasattr(model, "input_dim"):
            resolved_input_dim = int(getattr(model, "input_dim"))
        else:
            raise ValueError(
                f"input_dim must be provided when {type(model).__name__} has no input_dim/hidden_dim"
            )
    else:
        resolved_input_dim = int(input_dim)
        if resolved_input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {resolved_input_dim}")

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != dev:
        model.to(device=dev)

    was_training = model.training
    model.eval()
    try:
        if is_transfer_wrapper:
            batch = _build_dummy_transfer_batch(model, seq_len, resolved_input_dim, dev)

            def _step() -> Any:
                return model(batch)
        else:
            x = torch.randn((1, seq_len, resolved_input_dim), device=dev, dtype=torch.float32)

            def _step() -> Any:
                return model(x)

        use_cuda_sync = dev.type == "cuda"
        for _ in range(n_warmup):
            _step()
        if use_cuda_sync:
            torch.cuda.synchronize(dev)

        latencies_ms: list[float] = []
        for _ in range(n_iters):
            if use_cuda_sync:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out = _step()
            if use_cuda_sync:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            # Fail loud on non-finite forward output
            out_t = out[0] if isinstance(out, tuple) else out
            if isinstance(out_t, Tensor) and not torch.isfinite(out_t).all():
                raise RuntimeError("Non-finite output encountered during benchmark_b1_latency")
    finally:
        if was_training:
            model.train(True)

    lat_sorted = sorted(latencies_ms)
    mean_ms = sum(lat_sorted) / float(len(lat_sorted))
    mid = len(lat_sorted) // 2
    median_ms = (
        lat_sorted[mid]
        if len(lat_sorted) % 2 == 1
        else 0.5 * (lat_sorted[mid - 1] + lat_sorted[mid])
    )
    p95_idx = min(len(lat_sorted) - 1, int(math.ceil(0.95 * len(lat_sorted))) - 1)
    p95_ms = lat_sorted[p95_idx]
    min_ms = lat_sorted[0]
    throughput_hz = (1000.0 / mean_ms) if mean_ms > 0.0 else float("inf")

    param_count = sum(p.numel() for p in model.parameters())
    param_bytes_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / float(1024**2)

    with tempfile.TemporaryDirectory(prefix="exp11_sd_size_") as tmpdir:
        sd_path = Path(tmpdir) / "state_dict.pt"
        torch.save(model.state_dict(), sd_path)
        state_dict_mb = float(os.path.getsize(sd_path)) / float(1024**2)

    return {
        "batch_size": 1,
        "seq_len": int(seq_len),
        "input_dim": int(resolved_input_dim),
        "device": str(dev),
        "n_warmup": int(n_warmup),
        "n_iters": int(n_iters),
        "latency_ms_mean": float(mean_ms),
        "latency_ms_median": float(median_ms),
        "latency_ms_p95": float(p95_ms),
        "latency_ms_min": float(min_ms),
        "throughput_hz": float(throughput_hz),
        "state_dict_mb": float(state_dict_mb),
        "param_count": int(param_count),
        "param_bytes_mb": float(param_bytes_mb),
    }


@torch.no_grad()
def evaluate_zero_shot_mlp_ablation(
    intact_linear_transfer_model: nn.Module,
    eval_task: Any,
    lengths: Sequence[int],
    n_eval_episodes: int,
    device: str | torch.device,
    eval_batch_size: int = 64,
    eval_tag: str = "heldout_v1",
) -> dict[str, Any]:
    """Evaluate an intact trained transfer model before and after zero-shot ``_ZeroMLP`` ablation.

    Temporarily swaps every layer's MLP/MoE on ``intact_linear_transfer_model.backbone`` with
    ``_ZeroMLP`` WITHOUT retraining ``(W_in, W_out)`` and WITHOUT cloning backbone weights,
    then restores the exact original MLP submodules before returning.
    """
    if not lengths:
        raise ValueError("lengths must be non-empty")
    if n_eval_episodes < 1:
        raise ValueError(f"n_eval_episodes must be >= 1, got {n_eval_episodes}")

    backbone = getattr(intact_linear_transfer_model, "backbone", None)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        raise ValueError(
            "intact_linear_transfer_model.backbone must expose a non-empty nn.ModuleList at .layers"
        )

    eff_bs = max(1, min(int(eval_batch_size), int(n_eval_episodes)))
    lengths_list = [int(L) for L in lengths]

    intact_eval = evaluate_lengths(
        intact_linear_transfer_model,
        eval_task,
        lengths=lengths_list,
        batch_size=eff_bs,
        samples_per_length=int(n_eval_episodes),
        device=device,
        eval_tag=eval_tag,
    )

    saved_mlps: list[tuple[nn.Module, str, nn.Module]] = []
    try:
        for layer in layers:
            mlp_attr = _get_layer_mlp_attr(layer)
            if mlp_attr is None:
                raise ValueError(
                    f"Layer {type(layer).__name__} has no recognized MLP submodule for zero-shot ablation"
                )
            orig_mlp = getattr(layer, mlp_attr)
            ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
            saved_mlps.append((layer, mlp_attr, orig_mlp))
            setattr(layer, mlp_attr, _ZeroMLP(return_tuple=ret_tuple))

        ablated_eval = evaluate_lengths(
            intact_linear_transfer_model,
            eval_task,
            lengths=lengths_list,
            batch_size=eff_bs,
            samples_per_length=int(n_eval_episodes),
            device=device,
            eval_tag=eval_tag,
        )
    finally:
        for layer, mlp_attr, orig_mlp in saved_mlps:
            setattr(layer, mlp_attr, orig_mlp)

    delta = {k: float(ablated_eval[k] - intact_eval[k]) for k in intact_eval}
    return {
        "intact": intact_eval,
        "zero_shot_mlp_ablated": ablated_eval,
        "delta": delta,
        "lengths": lengths_list,
        "n_eval_episodes": int(n_eval_episodes),
        "eval_tag": str(eval_tag),
    }


def _prepare_lm_token_chunks(
    texts: Sequence[str | Tensor],
    tokenizer: Any | None,
    max_tokens: int,
    max_seq_len: int,
) -> list[Tensor]:
    """Tokenize/normalize ``texts`` into ``[1, T]`` int64 chunks covering up to ``max_tokens`` targets."""
    if not texts:
        raise ValueError("texts must be non-empty")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")

    chunks: list[Tensor] = []
    target_tokens_total = 0

    for item in texts:
        if target_tokens_total >= max_tokens:
            break
        if isinstance(item, Tensor):
            ids = item.detach().long().cpu()
            if ids.ndim == 2:
                if ids.shape[0] != 1:
                    raise ValueError(f"Expected 1D or [1, T] token tensor, got {tuple(ids.shape)}")
                ids = ids.squeeze(0)
            elif ids.ndim != 1:
                raise ValueError(f"Expected 1D or [1, T] token tensor, got {tuple(ids.shape)}")
        else:
            text_s = str(item)
            if not text_s.strip():
                continue
            if tokenizer is None:
                raise ValueError("tokenizer is required when texts contains strings")
            enc = tokenizer(text_s, return_tensors="pt", add_special_tokens=True)
            ids = enc["input_ids"].squeeze(0).long().cpu()

        seq_len = int(ids.numel())
        if seq_len < 2:
            continue

        pos = 0
        while pos + 1 < seq_len and target_tokens_total < max_tokens:
            rem_targets = max_tokens - target_tokens_total
            # Need T tokens to get (T - 1) next-token prediction targets
            chunk_len = min(max_seq_len, seq_len - pos, rem_targets + 1)
            if chunk_len < 2:
                break
            chunk = ids[pos : pos + chunk_len].unsqueeze(0).contiguous()
            chunks.append(chunk)
            target_tokens_total += chunk_len - 1
            pos += chunk_len

    if not chunks or target_tokens_total == 0:
        raise RuntimeError("No valid >=2-token chunks produced for WikiText PPL evaluation")
    return chunks


@torch.no_grad()
def _eval_causal_lm_nll_ppl(
    model: nn.Module,
    token_chunks: Sequence[Tensor],
    device: torch.device,
) -> tuple[float, float, int]:
    """Compute exact fp32/fp64 mean NLL and perplexity over ``token_chunks``."""
    fwd_params = inspect.signature(model.forward).parameters
    extra_kw: dict[str, Any] = {"use_cache": False} if "use_cache" in fwd_params else {}
    total_nll = 0.0
    total_tokens = 0

    for chunk in token_chunks:
        ids = chunk.to(device=device, dtype=torch.long)
        out = model(input_ids=ids, **extra_kw)
        logits = out.logits[:, :-1, :].float()
        targets = ids[:, 1:].long()
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        nll_val = float(nll.double().item())
        if not math.isfinite(nll_val):
            raise RuntimeError(f"Non-finite NLL during causal LM PPL evaluation: {nll_val}")
        total_nll += nll_val
        total_tokens += int(targets.numel())

    if total_tokens == 0:
        raise RuntimeError("Zero target tokens evaluated in _eval_causal_lm_nll_ppl")

    mean_nll = total_nll / float(total_tokens)
    ppl = math.exp(mean_nll) if mean_nll < 700.0 else float("inf")
    return float(mean_nll), float(ppl), int(total_tokens)


@torch.no_grad()
def evaluate_symmetric_slice_wikitext_ppl(
    model_id_or_dir: str | Path,
    start_layer: int,
    end_layer: int,
    texts: Sequence[str | Tensor],
    device: str | torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_tokens: int = 8192,
    max_seq_len: int = 1024,
    revision: str | None = None,
) -> dict[str, Any]:
    """Evaluate full causal LM WikiText-2 PPL intact vs. with ONLY ``layers[start_layer:end_layer]`` MLPs zeroed.

    Uses standard Python half-open slice semantics ``layers[start_layer:end_layer]``
    (e.g., ``start_layer=8, end_layer=16`` ablates the 8 layers ``8..15``).
    Accepts either raw string ``texts`` (tokenized via ``AutoTokenizer``) or pre-tokenized
    1D/``[1, T]`` integer ``Tensor`` chunks.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    needs_tokenizer = any(not isinstance(item, Tensor) for item in texts)
    tokenizer = (
        AutoTokenizer.from_pretrained(str(model_id_or_dir), revision=revision)
        if needs_tokenizer
        else None
    )
    token_chunks = _prepare_lm_token_chunks(
        texts=texts,
        tokenizer=tokenizer,
        max_tokens=int(max_tokens),
        max_seq_len=int(max_seq_len),
    )

    model: nn.Module | None = None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_id_or_dir),
            revision=revision,
            dtype=dtype,
        )
        model.to(device=dev)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        layers = _get_decoder_layers(model)
        num_layers = len(layers)
        if not (0 <= start_layer < end_layer <= num_layers):
            raise ValueError(
                f"Invalid half-open slice [{start_layer}, {end_layer}) for {num_layers} layers"
            )

        intact_nll, intact_ppl, n_tokens = _eval_causal_lm_nll_ppl(model, token_chunks, dev)

        removed_params = 0
        for idx in range(start_layer, end_layer):
            _, rem = _replace_layer_mlp_with_zero(layers[idx])
            removed_params += rem

        ablated_nll, ablated_ppl, n_tokens_abl = _eval_causal_lm_nll_ppl(model, token_chunks, dev)
        if n_tokens_abl != n_tokens:
            raise RuntimeError(
                f"Token count mismatch between intact ({n_tokens}) and ablated ({n_tokens_abl}) evals"
            )

        ppl_ratio = (
            float(ablated_ppl / intact_ppl)
            if (intact_ppl > 0.0 and math.isfinite(ablated_ppl))
            else float("inf")
        )
        return {
            "model_id_or_dir": str(model_id_or_dir),
            "start_layer": int(start_layer),
            "end_layer": int(end_layer),
            "ablated_layer_indices": list(range(start_layer, end_layer)),
            "num_layers_total": int(num_layers),
            "num_eval_tokens": int(n_tokens),
            "removed_mlp_params": int(removed_params),
            "intact_nll": float(intact_nll),
            "intact_ppl": float(intact_ppl),
            "ablated_nll": float(ablated_nll),
            "ablated_ppl": float(ablated_ppl),
            "delta_nll": float(ablated_nll - intact_nll),
            "ppl_ratio": float(ppl_ratio),
        }
    finally:
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
