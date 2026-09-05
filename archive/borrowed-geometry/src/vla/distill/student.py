"""SmolVLA-450M student wrapper.

Wraps lerobot/smolvla_base. Hooks the input of action_out_proj to capture
suffix_out (the action-expert's final hidden state before action-dim
projection). Exposes:
  - forward(batch) -> (bc_loss, loss_dict, suffix_out)
  - select_action(batch) -> action chunk (inference path, unchanged)

suffix_out shape: [B, chunk_size, expert_hidden_size]. Pooled externally
via AttentionPool, then aligned to teacher via DistillLoss.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SmolVLAStudent(nn.Module):
    """SmolVLAPolicy wrapper exposing action-expert final hidden state.

    The forward pre-hook on action_out_proj stashes its input tensor on the
    instance; forward() returns that alongside the BC loss.
    """

    def __init__(
        self,
        checkpoint: str = "lerobot/smolvla_base",
        dataset_stats: dict | None = None,
        action_dim: int = 7,
        state_dim: int = 8,
    ):
        super().__init__()
        from dataclasses import replace
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        kw = {} if dataset_stats is None else {"dataset_stats": dataset_stats}
        self.policy: SmolVLAPolicy = SmolVLAPolicy.from_pretrained(checkpoint, **kw)
        # LIBERO is 7-action / 8-state, not the SO-100 default (6/6).
        # action_feature/robot_state_feature are properties derived from
        # output_features/input_features dicts — mutate those instead.
        cfg = self.policy.config
        for k, v in list(cfg.output_features.items()):
            if v.type.name == "ACTION":
                cfg.output_features[k] = replace(v, shape=(action_dim,))
        for k, v in list(cfg.input_features.items()):
            if v.type.name == "STATE":
                cfg.input_features[k] = replace(v, shape=(state_dim,))
        self._suffix_out: torch.Tensor | None = None

        # Tokenizer for task strings → observation.language.tokens.
        self.tokenizer = self.policy.model.vlm_with_expert.processor.tokenizer
        self.tokenizer_max_length = int(getattr(
            self.policy.config, "tokenizer_max_length", 48,
        ))

        # Hook input to action_out_proj. Different lerobot versions place
        # action_out_proj at different paths; search.
        target = self._find_action_out_proj()
        if target is None:
            raise RuntimeError(
                "Could not locate action_out_proj on SmolVLAPolicy. "
                "Run probe_smolvla to inspect named_modules."
            )
        self._action_out_proj_name = target[0]
        target[1].register_forward_pre_hook(self._capture_pre)

    def tokenize_tasks(
        self, instructions: list[str], device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (input_ids[Long], attention_mask[Bool])."""
        toks = self.tokenizer(
            instructions,
            padding="max_length",
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_tensors="pt",
        )
        ids = toks["input_ids"].to(device)
        mask = toks["attention_mask"].to(device).bool()
        return ids, mask

    def _find_action_out_proj(self) -> tuple[str, nn.Module] | None:
        for name, mod in self.policy.named_modules():
            if name.endswith("action_out_proj") and isinstance(mod, nn.Linear):
                return name, mod
        return None

    def _capture_pre(self, _module, args):
        # args = (input_tensor,). Stash a reference (no clone — caller pools
        # immediately, gradient still flows since we only stash).
        x = args[0]
        self._suffix_out = x

    @property
    def expert_hidden_size(self) -> int:
        """Last dim of suffix_out — i.e. action_out_proj.in_features."""
        for name, mod in self.policy.named_modules():
            if name == self._action_out_proj_name:
                return mod.in_features
        raise RuntimeError("action_out_proj missing post-init")

    def forward(
        self, batch: dict, noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """Run policy.forward(batch). Returns (bc_loss, loss_dict, suffix_out).

        noise/time: when given, passed through to SmolVLAPolicy.forward so the
        flow-matching noised action x_t is fixed. Used to compare a frozen and a
        tuned forward on the IDENTICAL x_t, so suffix_out differs only by weight
        drift (not by independent noise draws) — see mar_preserve usage."""
        self._suffix_out = None
        loss, loss_dict = self.policy.forward(batch, noise=noise, time=time)
        suffix_out = self._suffix_out
        self._suffix_out = None
        if suffix_out is None:
            raise RuntimeError(
                "action_out_proj hook did not fire — policy.forward did not "
                "reach the action head this step. Check batch keys."
            )
        return loss, loss_dict, suffix_out

    @torch.no_grad()
    def select_action(self, batch: dict) -> torch.Tensor:
        """Inference path — one action per call (SmolVLA's queue design)."""
        return self.policy.select_action(batch)

    @torch.no_grad()
    def get_action_chunk(self, batch: dict) -> torch.Tensor:
        """Full chunk: returns [B, chunk_size, action_feature.shape[0]] in one
        denoise pass. Bypasses select_action's queue."""
        return self.policy._get_action_chunk(batch)
