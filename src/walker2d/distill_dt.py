"""Distillation wrapper: small Tx student + frozen Gemma-DT teacher.

Forward returns student action predictions. Sets ``self.aux_loss_value`` to the
hidden-state hint MSE (student-projection vs teacher Gemma output) so the
training loop in src/train_d4rl.py can add it to the action loss.

Teacher is loaded from a finished E0_*_walker2d run checkpoint, frozen, eval
mode. No gradients flow through it.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..models.gemma_decision_transformer import GemmaDecisionTransformer
from .student_dt import StudentDecisionTransformer


class DistillDecisionTransformer(nn.Module):
    """Wraps StudentDecisionTransformer with a frozen GemmaDT teacher.

    Args:
      state_dim, action_dim, context_length: standard DT.
      teacher_*: frozen Gemma backbone params (start/end/model_dir/random_init).
      teacher_ckpt: path to a previously trained GemmaDT state_dict (e.g.
        runs/E0_5L_walker2d_s2024/checkpoints/final.pt). Adapter + stats_matcher
        + heads are loaded; Gemma layers themselves are re-loaded fresh from
        model_dir (or random-init).
      stats_path: gemma_stats.pt for the teacher's stats matcher.
      student_*: student arch params.
      alpha: hint loss weight in train loop.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        teacher_start: int = 25,
        teacher_end: int = 29,
        teacher_model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        teacher_random_init: bool = False,
        teacher_ckpt: str | None = None,
        stats_path: str = "data/gemma_stats.pt",
        student_hidden_dim: int = 512,
        student_n_layers: int = 8,
        student_n_heads: int = 8,
        student_mlp_dim: int | None = None,
    ):
        super().__init__()
        self.context_length = context_length
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Teacher: frozen Gemma-DT with prior trained adapter
        self.teacher = GemmaDecisionTransformer(
            state_dim=state_dim,
            action_dim=action_dim,
            context_length=context_length,
            gemma_start=teacher_start,
            gemma_end=teacher_end,
            model_dir=teacher_model_dir,
            stats_path=stats_path,
            random_init=teacher_random_init,
        )
        if teacher_ckpt is not None:
            ckpt_path = Path(teacher_ckpt)
            assert ckpt_path.exists(), f"teacher_ckpt not found: {ckpt_path}"
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # train_d4rl saves only trainable adapter params (frozen Gemma is
            # excluded to keep checkpoints small). Frozen Gemma is reloaded by
            # GemmaSlice.__init__ from model_dir. The trainable subset must
            # populate the teacher's adapter (embed/ln/stats/head) before any
            # forward — otherwise the teacher is random and the hint signal is
            # garbage.
            model_sd = sd["trainable"] if isinstance(sd, dict) and "trainable" in sd else sd
            missing, unexpected = self.teacher.load_state_dict(model_sd, strict=False)
            n_loaded = len(model_sd) - len(unexpected)
            print(f"[distill] teacher adapter loaded: {n_loaded} keys "
                  f"(missing={len(missing)} frozen-gemma keys is expected)")
            assert n_loaded > 0, (
                f"no teacher adapter keys loaded; ckpt format unexpected. "
                f"keys={list(model_sd.keys())[:5]}"
            )
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        # Forward hook on teacher's gemma slice -> capture last-layer hidden state.
        self._teacher_hidden: Tensor | None = None
        def _hook(_module, _inputs, output):
            # GemmaSlice.forward returns Tensor [B, 3K, 5376] (or list if
            # return_intermediates=True; in our forward path it's just Tensor).
            self._teacher_hidden = output
        self.teacher.gemma.register_forward_hook(_hook)

        # Student
        self.student = StudentDecisionTransformer(
            state_dim=state_dim,
            action_dim=action_dim,
            context_length=context_length,
            hidden_dim=student_hidden_dim,
            n_layers=student_n_layers,
            n_heads=student_n_heads,
            mlp_dim=student_mlp_dim,
        )

        # Project student hidden -> teacher hidden for MSE alignment
        self.proj = nn.Linear(student_hidden_dim, self.teacher.gemma.hidden_dim)

        self.aux_loss_value: Tensor | None = None

    def forward(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
        timesteps: Tensor | None = None,
    ) -> Tensor:
        # Teacher forward (no grad). Side-effect: hook populates self._teacher_hidden.
        with torch.no_grad():
            _ = self.teacher(returns_to_go, states, actions)
        teacher_h = self._teacher_hidden  # [B, 3K, 5376] in bf16/fp32
        assert teacher_h is not None, "teacher forward hook didn't fire"
        teacher_h = teacher_h.float()

        # Student forward
        action_preds, student_h = self.student._forward_with_hidden(
            returns_to_go, states, actions,
        )
        # student_h: [B, 3K, student_hidden_dim]
        proj_h = self.proj(student_h)  # [B, 3K, teacher_hidden_dim]
        self.aux_loss_value = F.mse_loss(proj_h, teacher_h)

        return action_preds

    def get_action(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
    ) -> Tensor:
        # Inference uses STUDENT only (the whole point: 0 Gemma at inference).
        return self.student.get_action(returns_to_go, states, actions)
