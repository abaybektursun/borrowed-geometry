"""Distillation loss: project teacher to student dim, apply alignment loss.

[R60] finding: Procrustes residual is trivially alignable regardless of
projection (fixed or learnable). Now supports loss_type:
- "procrustes" (legacy, trivial)
- "cka" (linear CKA — kernel alignment, batch-level structural match)
- "mse" (mse after learnable projection — direct value match)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.distill_losses import procrustes_residual, linear_cka, mse_projection, sliced_gw, sliced_gw_proper


class DistillLoss(nn.Module):
    """Teacher projection + ds_proc residual against student pooled.

    [V35] revision: original FIXED random Gaussian projection (paper App E.1)
    was empirically trivial — distill loss → 0 within ~100 steps across all 9
    experiments [R49-R58], V1≈V2 always. Now LEARNABLE projection by default
    and supports shuffle-test mode for [V19-P6] verification.
    """

    def __init__(
        self,
        teacher_pooled_dim: int,
        student_pooled_dim: int,
        learnable: bool = True,
        shuffle_teacher: bool = False,
        loss_type: str = "procrustes",
    ):
        super().__init__()
        assert loss_type in ("procrustes", "cka", "mse", "gw", "sgw"), f"unknown loss_type {loss_type}"
        self.shuffle_teacher = shuffle_teacher
        self.loss_type = loss_type
        if loss_type == "mse":
            # MSE applies its own learnable proj internally (student → teacher dim).
            self.mse_proj = nn.Linear(student_pooled_dim, teacher_pooled_dim, bias=False)
            self.teacher_proj = None
        elif loss_type in ("cka", "gw", "sgw"):
            # CKA / GW / SGW are basis-agnostic — no projection needed.
            self.teacher_proj = None
        elif learnable:
            self.teacher_proj = nn.Linear(teacher_pooled_dim, student_pooled_dim, bias=False)
            nn.init.normal_(self.teacher_proj.weight, std=1.0 / (teacher_pooled_dim ** 0.5))
        else:
            weight = torch.randn(student_pooled_dim, teacher_pooled_dim)
            weight *= 1.0 / (teacher_pooled_dim ** 0.5)
            self.register_buffer("teacher_proj_weight", weight)
            self.teacher_proj = None

    def forward(
        self, student_pooled: torch.Tensor, teacher_pooled: torch.Tensor,
    ) -> torch.Tensor:
        """student_pooled: [B, D_s], teacher_pooled: [B, D_t]. Both already pooled."""
        if self.shuffle_teacher:
            # [V19-P6] shuffle-test: break alignment by shuffling batch dim.
            # If loss still trains the model, distill signal is trivial/noise.
            perm = torch.randperm(teacher_pooled.shape[0], device=teacher_pooled.device)
            teacher_pooled = teacher_pooled[perm]
        teacher_pooled = teacher_pooled.to(torch.float32)
        if self.loss_type == "mse":
            return mse_projection(student_pooled, teacher_pooled, self.mse_proj)
        if self.loss_type == "cka":
            return linear_cka(student_pooled, teacher_pooled)
        if self.loss_type == "gw":
            return sliced_gw(student_pooled, teacher_pooled, n_slices=32)
        if self.loss_type == "sgw":
            return sliced_gw_proper(student_pooled, teacher_pooled, n_slices=32)
        # procrustes (legacy)
        if self.teacher_proj is not None:
            t_proj = self.teacher_proj(teacher_pooled.to(self.teacher_proj.weight.dtype))
        else:
            w = self.teacher_proj_weight
            t_proj = teacher_pooled @ w.T
        return procrustes_residual(student_pooled, t_proj)
