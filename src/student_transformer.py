"""Small 4-layer student transformer with per-layer hint extraction.

Used by the geometry-distillation experiment (exp/extract-distill-geometry).
The student runs at its own hidden_dim (e.g. 256); an auxiliary loss aligns
its per-layer hidden states to cached Gemma activations. No Gemma forward
at inference.

Shape conventions:
    forward(x)           -> [B, T, H]  (final hidden)
    forward_with_hints(x) -> (final: [B, T, H], per_layer: list of [B, T, H])
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def _causal_mask(T: int, device: torch.device) -> Tensor:
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


class StudentTransformer(nn.Module):
    """Pre-LN decoder-only transformer with per-layer hint outputs.

    Args:
        hidden_dim: model width (d_model). Must be divisible by n_heads.
        n_layers: number of stacked layers.
        n_heads: number of attention heads per layer.
        mlp_dim: FFN inner dim. Default 4*hidden_dim.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        mlp_dim: int = 2048,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=mlp_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        T = x.shape[1]
        mask = _causal_mask(T, x.device)
        h = x
        for layer in self.layers:
            h = layer(h, src_mask=mask, is_causal=True)
        return self.final_norm(h)

    def forward_with_hints(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Return (final_output, list of per-layer outputs pre-final-norm).

        per_layer[i] is the output of layer i, shape [B, T, H]. The final
        element is the same tensor that goes through ``final_norm``.
        """
        T = x.shape[1]
        mask = _causal_mask(T, x.device)
        h = x
        per_layer: list[Tensor] = []
        for layer in self.layers:
            h = layer(h, src_mask=mask, is_causal=True)
            per_layer.append(h)
        return self.final_norm(h), per_layer


class DistillModel(nn.Module):
    """Student wrapper matching the existing task Model interface.

    task_input → input_enc(H) → StudentTransformer → decoder → loss

    Exposes ``forward_with_hints(batch)`` that additionally returns per-layer
    hidden states for the distill aux loss.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_layers: int,
        n_heads: int,
        mlp_dim: int,
        task_input_dim: int,
        task_output_dim: int,
        loss_type: str = "bce",
        decoder_hidden_dim: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.loss_type = loss_type

        self.input_enc = nn.Linear(task_input_dim, hidden_dim)
        self.student = StudentTransformer(
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_dim=mlp_dim,
        )
        if decoder_hidden_dim > 0:
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, decoder_hidden_dim),
                nn.GELU(),
                nn.Linear(decoder_hidden_dim, task_output_dim),
            )
        else:
            self.decoder = nn.Linear(hidden_dim, task_output_dim)

    def _compute_task_loss(
        self, logits: Tensor, y: Tensor, mask: Tensor
    ) -> tuple[Tensor, float]:
        import torch.nn.functional as F
        n = mask.sum().clamp_min(1.0)
        if self.loss_type == "ce":
            target_class = y.argmax(dim=-1)
            loss_per = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_class.reshape(-1),
                reduction="none",
            ).reshape(logits.shape[0], logits.shape[1])
            loss = (loss_per * mask).sum() / n
            with torch.no_grad():
                pred_class = logits.argmax(dim=-1)
                accuracy = ((pred_class == target_class).float() * mask).sum() / n
                bit_err = 1.0 - accuracy
        elif self.loss_type == "mse":
            loss_per = F.mse_loss(logits, y, reduction="none").mean(-1)
            loss = (loss_per * mask).sum() / n
            with torch.no_grad():
                bit_err = loss
        else:
            loss_unreduced = F.binary_cross_entropy_with_logits(
                logits, y, reduction="none"
            )
            n_ch = float(y.shape[-1])
            loss_per = loss_unreduced.mean(-1)
            loss = (loss_per * mask).sum() / n
            with torch.no_grad():
                pred = (torch.sigmoid(logits) > 0.5).float()
                err = (pred != y).float()
                bit_err = (err * mask.unsqueeze(-1)).sum() / (n * n_ch)
        return loss, float(bit_err.item())

    def forward(self, batch) -> tuple[Tensor, dict]:
        h = self.input_enc(batch.inputs)
        h = self.student(h)
        logits = self.decoder(h)
        loss, bit_err = self._compute_task_loss(logits, batch.targets, batch.mask)
        return loss, {"loss": loss.item(), "bit_err": bit_err}

    def forward_with_hints(
        self, batch
    ) -> tuple[Tensor, dict, list[Tensor]]:
        """Task forward + per-layer hidden states for aux loss."""
        h = self.input_enc(batch.inputs)
        final, per_layer = self.student.forward_with_hints(h)
        logits = self.decoder(final)
        loss, bit_err = self._compute_task_loss(logits, batch.targets, batch.mask)
        return loss, {"loss": loss.item(), "bit_err": bit_err}, per_layer


if __name__ == "__main__":
    # Smoke
    torch.manual_seed(0)
    m = DistillModel(
        hidden_dim=256, n_layers=4, n_heads=4, mlp_dim=2048,
        task_input_dim=10, task_output_dim=8,
    )
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params:,}")

    from src.task import CopyTask
    batch = CopyTask().sample(batch_size=4, length=5, seed=0)
    loss, metrics, hints = m.forward_with_hints(batch)
    assert len(hints) == 4
    for h in hints:
        assert h.shape == (4, 12, 256)
    print(f"forward OK: loss={loss.item():.4f}  hints={[tuple(h.shape) for h in hints]}")
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, f"{n} has no grad"
    print("gradient flow: OK")
