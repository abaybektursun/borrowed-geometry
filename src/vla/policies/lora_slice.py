"""S5: LoRA on GemmaSlice + instruction conditioning + attention-pool head.

Inference path:
    instruction → Gemma tokenizer → text token embeds [1, T_l, H]   ←─ lang
                                                                         │
    image → vision_tower → embed_vision → vision tokens [1, T_v, H] ←─ vision
                                                                         │
    concat([lang, vision]) → LoRA-wrapped GemmaSlice forward          ←─ adapt
                          → output [1, T_l+T_v, H]                       │
                          → AttentionPoolMLP (Q queries cross-attend)  ←─ spatial
                          → MLP → action_chunk [H_action, 7]              │
                          → clip [-1, 1]                                  └─ act
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import BaseGemmaPolicy
from ..heads import AttentionPoolMLP
from ..language import encode_instruction
from ..lora import apply_lora_to_slice


class LoRASlicePolicy(BaseGemmaPolicy):
    """S5 strategy. Frozen Gemma + LoRA on slice + instruction + spatial head."""

    def __init__(
        self,
        checkpoint_path: str,
        model_dir: str,
        slice_start: int,
        slice_end: int,
        action_horizon: int = 10,
        action_dim: int = 7,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        head_hidden: int = 1024,
        num_queries: int = 8,
        use_lora: bool = True,
        use_language: bool = True,
        device: str = "cuda",
    ):
        super().__init__(
            model_dir=model_dir, device=device,
            action_horizon=action_horizon, action_dim=action_dim,
        )
        self.use_lora = use_lora
        self.use_language = use_language
        if not use_language:
            # Don't need language model — free its VRAM.
            self.discard_language_model()

        from src.backbone import GemmaSlice
        self.slice_start = slice_start
        self.slice_end = slice_end
        print(f"[policy/lora-slice] loading GemmaSlice L{slice_start}-L{slice_end} "
              f"(use_lora={use_lora}, use_language={use_language})")
        self.gemma = GemmaSlice(
            start=slice_start, end=slice_end, model_dir=model_dir,
        ).to(device)

        if use_lora:
            n_lora = apply_lora_to_slice(self.gemma, rank=lora_rank, alpha=lora_alpha)
            print(f"[policy/lora-slice] LoRA rank={lora_rank} alpha={lora_alpha} "
                  f"→ {n_lora:,} trainable params on slice")
        else:
            n_lora = 0
            print(f"[policy/lora-slice] LoRA disabled — slice fully frozen")

        self.head = AttentionPoolMLP(
            hidden_in=self.gemma.hidden_dim,
            hidden_mid=head_hidden,
            action_dim_total=action_horizon * action_dim,
            num_queries=num_queries,
        ).to(device)

        print(f"[policy/lora-slice] loading LoRA + head from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        # Checkpoint stores LoRA state + head state under separate keys.
        self._load_trainable_state(ckpt)
        self.gemma.eval()
        self.head.eval()
        self._full_model.eval()
        print(f"[policy/lora-slice] ready (slice L{slice_start}-L{slice_end}, "
              f"queries={num_queries}, head_hidden={head_hidden})")

    def _trainable_state_dict(self) -> dict:
        """LoRA params + head params, no frozen base. Used for save/load."""
        sd = {}
        for name, param in self.gemma.named_parameters():
            if param.requires_grad:
                sd[f"slice.{name}"] = param.detach().cpu()
        for name, param in self.head.named_parameters():
            sd[f"head.{name}"] = param.detach().cpu()
        return sd

    def _load_trainable_state(self, ckpt: dict) -> None:
        state = ckpt["trainable_state_dict"]
        # Slice (LoRA) params
        slice_state = {
            k[len("slice."):]: v for k, v in state.items() if k.startswith("slice.")
        }
        missing, unexpected = self.gemma.load_state_dict(slice_state, strict=False)
        # missing will include the frozen base params — that's fine.
        # unexpected should be empty.
        if unexpected:
            print(f"[policy/lora-slice] WARN unexpected slice keys: "
                  f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
        # Head params
        head_state = {
            k[len("head."):]: v for k, v in state.items() if k.startswith("head.")
        }
        self.head.load_state_dict(head_state, strict=True)

    @torch.no_grad()
    def predict_chunk(
        self,
        image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        vis = self.encode_vision(image_uint8)                  # [1, T_v, H]
        if self.use_language:
            if instruction is None:
                instruction = ""
            lang_embeds, lang_mask = encode_instruction(
                self.processor, self._full_model, instruction, self.device,
            )                                                   # [1, T_l, H]
            combined = torch.cat([lang_embeds, vis], dim=1)
            T_l = lang_embeds.size(1)
            T_v = vis.size(1)
            kpm = torch.zeros(1, T_l + T_v, dtype=torch.bool, device=self.device)
            kpm[:, :T_l] = (lang_mask == 0)
        else:
            combined = vis
            kpm = None
        h = self.gemma(combined)
        flat = self.head(h, key_padding_mask=kpm)
        chunk = flat.view(self.action_horizon, self.action_dim).cpu().numpy()
        return np.clip(chunk, -1.0, 1.0).astype(np.float32)
