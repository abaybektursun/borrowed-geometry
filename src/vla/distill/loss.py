"""Distillation loss: project teacher to student dim, apply ds_proc residual.

Spec:
    student_rep = attention_pool(student.final_hidden)      # [B, D_s_pooled]
    teacher_rep = attention_pool(teacher.hs_L29, image_mask) # [B, D_t_pooled]
    teacher_proj = learnable_linear(teacher_rep)             # [B, D_s_pooled]
    loss = ds_proc(student_rep, teacher_proj)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.distill_losses import procrustes_residual


class DistillLoss(nn.Module):
    """Fixed random teacher projection + ds_proc residual against student pooled.

    Per paper App E.1: "Teacher is usually projected via a fixed random Gaussian
    to match student dim before CKA or Procrustes." Trainable teacher proj makes
    Procrustes trivial (residual → 0 quickly via projection absorbing alignment).
    Fixed projection keeps the loss informative: student must learn to match
    teacher's structure as preserved by the random projection.
    """

    def __init__(self, teacher_pooled_dim: int, student_pooled_dim: int):
        super().__init__()
        # Fixed random Gaussian projection (Johnson-Lindenstrauss style).
        # 1/sqrt(D_t) scaling preserves expected norm.
        weight = torch.randn(student_pooled_dim, teacher_pooled_dim)
        weight *= 1.0 / (teacher_pooled_dim ** 0.5)
        self.register_buffer("teacher_proj_weight", weight)

    def forward(
        self, student_pooled: torch.Tensor, teacher_pooled: torch.Tensor,
    ) -> torch.Tensor:
        """student_pooled: [B, D_s], teacher_pooled: [B, D_t]. Both already pooled."""
        # Cast teacher (likely bf16 from cache) for matmul, then project.
        # ds_proc runs SVD in fp64 internally.
        w = self.teacher_proj_weight
        t_proj = teacher_pooled.to(w.dtype) @ w.T
        return procrustes_residual(student_pooled, t_proj)
