"""Policy class for `train_pareto`-format checkpoints.

train_pareto saves:
    trainable_state_dict: { "slice.<k>": v, "head.<k>": v }   (LoRA + head params)
    config:               { slice, use_lora, lora_rank, lora_alpha, use_language,
                            pool_kind, loss_kind, head_hidden, num_queries,
                            action_horizon, action_dim, max_lang_length,
                            sample_steps, ... }

This class rebuilds the matching architecture from `config` then loads weights.
Supports all loss_kinds {mse, flow_matching, diffusion} — FAST+ wired but
requires the tokenizer to be loadable (still broken via HF).

Inference path:
    image → encode_vision → vision_tokens
    [optional] instruction → encode_instruction → lang_embeds
    concat → GemmaSlice (with optional LoRA) → slice_out
    CompositeHead(pool, loss_head).sample(slice_out, kpm, **kwargs) → action_chunk
"""
from __future__ import annotations

import numpy as np
import torch

from .base import BaseGemmaPolicy
from ..heads import AttentionPool, MeanPool
from ..action_losses import MSEHead, FlowMatchingHead, DiffusionHead
from ..action_losses.composite import CompositeHead
from ..language import encode_instruction
from ..lora import apply_lora_to_slice


def _build_pool_from_config(cfg: dict, device: str):
    if cfg["pool_kind"] == "mean":
        return MeanPool(hidden_in=cfg["hidden_dim"]).to(device)
    elif cfg["pool_kind"] == "attention":
        return AttentionPool(
            hidden_in=cfg["hidden_dim"],
            hidden_mid=cfg["head_hidden"],
            num_queries=cfg["num_queries"],
        ).to(device)
    raise ValueError(f"unknown pool_kind: {cfg['pool_kind']}")


def _build_loss_head_from_config(cfg: dict, feature_dim: int, device: str):
    common = dict(
        feature_dim=feature_dim,
        action_horizon=cfg["action_horizon"],
        action_dim=cfg["action_dim"],
        hidden_dim=cfg["head_hidden"],
    )
    if cfg["loss_kind"] == "mse":
        return MSEHead(**common).to(device)
    elif cfg["loss_kind"] == "flow_matching":
        return FlowMatchingHead(**common).to(device)
    elif cfg["loss_kind"] == "diffusion":
        return DiffusionHead(**common).to(device)
    elif cfg["loss_kind"] == "fast_tokens":
        from ..action_losses import FASTTokenizer, FASTTokenHead
        tokenizer = FASTTokenizer(max_length=cfg.get("max_fast_tokens", 32))
        return FASTTokenHead(
            **common,
            vocab_size=tokenizer.vocab_size,
            max_tokens=tokenizer.max_length,
            tokenizer=tokenizer,
        ).to(device), tokenizer
    raise ValueError(f"unknown loss_kind: {cfg['loss_kind']}")


class CompositeHeadPolicy(BaseGemmaPolicy):
    """Policy for train_pareto checkpoints. Auto-detects config + rebuilds."""

    def __init__(
        self,
        checkpoint_path: str,
        model_dir: str,
        device: str = "cuda",
    ):
        ckpt = torch.load(checkpoint_path, map_location=device)
        cfg = ckpt["config"]

        super().__init__(
            model_dir=model_dir, device=device,
            action_horizon=cfg["action_horizon"], action_dim=cfg["action_dim"],
        )
        self.cfg = cfg
        self.use_language = cfg["use_language"]
        if not self.use_language:
            self.discard_language_model()

        from src.backbone import GemmaSlice
        s, e = cfg["slice"]
        self.slice_start, self.slice_end = s, e
        print(f"[policy/composite] GemmaSlice L{s}-L{e} "
              f"(use_lora={cfg['use_lora']}, use_language={cfg['use_language']}, "
              f"pool={cfg['pool_kind']}, loss={cfg['loss_kind']})")
        self.gemma = GemmaSlice(start=s, end=e, model_dir=model_dir).to(device)
        if cfg["use_lora"]:
            apply_lora_to_slice(
                self.gemma,
                rank=cfg["lora_rank"], alpha=cfg["lora_alpha"],
            )

        pool = _build_pool_from_config(cfg, device)
        result = _build_loss_head_from_config(
            cfg, feature_dim=pool.feature_dim, device=device,
        )
        if isinstance(result, tuple):
            loss_head, self.fast_tokenizer = result
        else:
            loss_head = result
            self.fast_tokenizer = None

        self.head = CompositeHead(pool=pool, loss_head=loss_head).to(device)

        # Load weights. Keys are "slice.<name>" and "head.<name>".
        state = ckpt["trainable_state_dict"]
        slice_state = {k[len("slice."):]: v for k, v in state.items() if k.startswith("slice.")}
        head_state = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
        if slice_state:
            missing, unexpected = self.gemma.load_state_dict(slice_state, strict=False)
            if unexpected:
                print(f"[policy/composite] WARN unexpected slice keys: {unexpected[:3]}")
        if head_state:
            missing, unexpected = self.head.load_state_dict(head_state, strict=False)
            if unexpected:
                print(f"[policy/composite] WARN unexpected head keys: {unexpected[:3]}")

        self.gemma.eval()
        self.head.eval()
        print(f"[policy/composite] ready (best val_mse @ ep "
              f"{ckpt.get('best_epoch', '?')} = {ckpt.get('best_val_mse', '?')})")

    @torch.no_grad()
    def predict_chunk(
        self,
        image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        vis = self.encode_vision(image_uint8)                  # [1, T_v, H]
        if self.use_language:
            lang_embeds, lang_mask = encode_instruction(
                self.processor, self._full_model, instruction or "", self.device,
            )
            combined = torch.cat([lang_embeds, vis], dim=1)
            T_l = lang_embeds.size(1)
            T_v = vis.size(1)
            kpm = torch.zeros(1, T_l + T_v, dtype=torch.bool, device=self.device)
            kpm[:, :T_l] = (lang_mask == 0)
        else:
            combined = vis
            kpm = None
        slice_out = self.gemma(combined)

        sample_kwargs = {}
        if self.cfg["loss_kind"] in {"flow_matching", "diffusion"}:
            sample_kwargs["num_steps"] = self.cfg.get("sample_steps", 10)

        chunk = self.head.sample(
            slice_out=slice_out, key_padding_mask=kpm, **sample_kwargs,
        )
        # `chunk` shape varies: MSE → [1, H, action_dim], flow/diffusion → [1, H, action_dim]
        if isinstance(chunk, torch.Tensor):
            chunk = chunk[0].cpu().numpy()
        return np.clip(chunk, -1.0, 1.0).astype(np.float32)
