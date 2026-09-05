"""Head-ablation eval — fitness function for Phase 2 ES circuit-ID.

Loads a Phase-1-trained DT adapter checkpoint, installs per-head output-
gating hooks on the frozen Gemma slice, runs OGBench rollouts under the
ablation, returns success rate.

Mask layout
-----------
``head_mask_global`` is a 1-D bool array of length ``num_layers_in_slice ×
num_q_heads_per_layer`` (e.g. 6 × 32 = 192 for L24-29 of Gemma 4 31B).

  head_mask_global[layer_pos * heads_per_layer + head_idx] = True   → keep
                                                            = False  → ablate

Heads are indexed local to the slice: layer_pos ∈ [0, num_layers_in_slice).

Ablation mechanism
------------------
We install a forward pre-hook on each layer's ``self_attn.o_proj``. The hook
zeros the head_idx-th slice of the input (shape [B, T, num_heads * head_dim])
for every ablated head. Output projection then sees zeros for ablated heads;
other heads pass through untouched.

This zeros the *contribution* of each ablated head to the residual stream.
KV cache / attention weights of OTHER heads are unaffected (they don't depend
on the ablated head's output).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models.gemma_decision_transformer import GemmaDecisionTransformer
from .tasks.ogbench_dataset import OGBenchTrajectoryDataset
from .train_ogbench import evaluate_ogbench


def _gemma_attention_dims(self_attn) -> tuple[int, int]:
    """Returns (num_q_heads, head_dim) for a Gemma4TextAttention module.

    Reads the o_proj input dim and divides by num_attention_heads from the
    layer config. Fails loud if either is missing.
    """
    o_proj = getattr(self_attn, "o_proj", None)
    if o_proj is None or not hasattr(o_proj, "in_features"):
        raise AttributeError("self_attn has no .o_proj.in_features")
    in_features = o_proj.in_features
    cfg = getattr(self_attn, "config", None)
    if cfg is None:
        raise AttributeError("self_attn has no .config")
    num_q_heads = getattr(cfg, "num_attention_heads", None)
    if num_q_heads is None:
        raise AttributeError("self_attn.config has no num_attention_heads")
    head_dim = in_features // num_q_heads
    if head_dim * num_q_heads != in_features:
        raise ValueError(
            f"o_proj.in_features {in_features} not divisible by num_attention_heads "
            f"{num_q_heads}"
        )
    return num_q_heads, head_dim


def install_head_mask_hooks(
    gemma_slice, head_mask_global: np.ndarray,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Install per-head output-gating pre-hooks on every layer's o_proj.

    Returns the list of handles for cleanup. Caller MUST .remove() each.
    """
    handles: list = []
    layers = gemma_slice.layers
    n_layers = len(layers)

    # Derive per-layer head count from the first layer; assume homogeneous.
    num_q_heads, head_dim = _gemma_attention_dims(layers[0].self_attn)

    expected = n_layers * num_q_heads
    if head_mask_global.shape != (expected,):
        raise ValueError(
            f"head_mask_global shape {head_mask_global.shape} != ({expected},) "
            f"({n_layers} layers × {num_q_heads} heads)"
        )

    for layer_pos, layer in enumerate(layers):
        per_layer_keep = head_mask_global[
            layer_pos * num_q_heads : (layer_pos + 1) * num_q_heads
        ]
        # Build a [num_q_heads * head_dim] gate vector (1.0 for keep, 0.0 for ablate)
        gate = np.repeat(per_layer_keep.astype(np.float32), head_dim)
        gate_tensor = torch.from_numpy(gate)

        def _hook(_mod, args, _kwargs=None, *, _gate=gate_tensor):
            x = args[0]
            g = _gate.to(device=x.device, dtype=x.dtype)
            return (x * g,) + args[1:]

        handle = layer.self_attn.o_proj.register_forward_pre_hook(
            _hook, with_kwargs=False,
        )
        handles.append(handle)

    return handles


def eval_with_head_mask(
    *,
    phase1_ckpt: Path | str,
    head_mask: np.ndarray,
    n_episodes: int = 50,
    device: str = "cuda",
    seed_base: int = 0,
) -> float:
    """Load Phase-1 DT adapter, apply head-mask ablation, run rollouts,
    return success rate as a fraction in [0, 1].

    NOTE: this rebuilds the env from the ckpt's config (dataset name in
    cfg['env']['dataset']), and reuses ``evaluate_ogbench`` for the rollout
    so semantics (reward sign, RTG decrement, success detection) match
    training-time eval exactly.
    """
    phase1_ckpt = Path(phase1_ckpt)
    if not phase1_ckpt.exists():
        raise FileNotFoundError(phase1_ckpt)

    ckpt = torch.load(phase1_ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # Build dataset (just for env handle + state_mean/std/goal — we don't
    # iterate the data, but constructor side-effects pull these from disk).
    dataset = OGBenchTrajectoryDataset(
        dataset_name=cfg["env"]["dataset"],
        context_length=cfg.get("context_length", 20),
    )

    # Build model and load trainable params. Gemma slice is reloaded fresh
    # (frozen weights from disk); adapter params come from the ckpt.
    model = GemmaDecisionTransformer(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        context_length=cfg.get("context_length", 20),
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(device)

    own = dict(model.named_parameters())
    for name, tensor in ckpt["trainable"].items():
        if name not in own:
            raise KeyError(f"ckpt param '{name}' not in model")
        own[name].data.copy_(tensor.to(device))

    head_mask = np.asarray(head_mask, dtype=bool)
    handles = install_head_mask_hooks(model.gemma, head_mask)

    target_return = float(cfg.get("target_return", -100.0))
    max_ep_len = cfg.get("max_ep_len", 1000)
    context_length = cfg.get("context_length", 20)

    try:
        result = evaluate_ogbench(
            model=model,
            env=dataset.env,
            target_return=target_return,
            state_mean=dataset.state_mean,
            state_std=dataset.state_std,
            goal=dataset.goal,
            num_episodes=n_episodes,
            device=device,
            context_length=context_length,
            max_ep_len=max_ep_len,
        )
    finally:
        for h in handles:
            h.remove()

    return result["success_rate"] / 100.0  # 0..1
