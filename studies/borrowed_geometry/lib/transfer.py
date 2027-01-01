"""Dead-simple frozen transfer model & fp32 cosine training/eval loop.

Architecture:
    input [B, T, in_dim]
      -> Linear(in_dim, H)               (trainable, fp32)
      -> [optional InputStatsMatcher]    (off by default; opt-in ablation only)
      -> Backbone                        (FrozenHFSlice or RoPETransformer)
      -> Linear(H, out_dim)              (trainable, fp32)

Supports:
  - Online length-OOD training (``finite_train_size=None``)
  - Fixed-length low-data sample-efficiency training (``finite_train_size=N``)
  - Ruoss-style randomized monotonic position IDs (``rand_pos_max > 0``) to
    give ``MT-RoPE`` zero RoPE phase-extrapolation disadvantage at OOD lengths.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import ScalarRMSMatcher
from .tasks import TaskBatch, derive_seed


def sample_pair_preserving_positions(
    batch_size: int,
    seq_len: int,
    max_pos: int,
    gen: torch.Generator,
    blocks: list[list[int]] | None = None,
) -> Tensor:
    """Sample monotonic [B, T] position_ids spanning [0, max_pos] while keeping
    each contiguous block's internal relative offsets fixed at +1 (Ruoss et al., ACL 2023).

    Pass task-specific ``blocks`` (e.g. ``task.position_blocks(length)``) so every
    (key, value) pair and query->readout tail stays consecutive (+1), while gaps between
    blocks are randomly stretched across ``[0, max_pos]``.
    """
    if max_pos < seq_len:
        raise ValueError(f"max_pos ({max_pos}) must be >= seq_len ({seq_len})")
    if blocks is None:
        # Default fallback: [0], [1,2], [3,4], ..., [T-1]
        blocks = [[0]]
        t = 1
        while t + 1 < seq_len:
            blocks.append([t, t + 1])
            t += 2
        if t < seq_len:
            blocks.append([t])
    else:
        flat = [tok for blk in blocks for tok in blk]
        if flat != list(range(seq_len)):
            raise ValueError(f"blocks must partition range({seq_len}), got {len(flat)} indices")

    slack = max_pos - seq_len
    n_gaps = len(blocks)  # gap before each block
    # Sample n_gaps sorted cutpoints in [0, slack] per batch item; cuts[b, bi] equals
    # the cumulative extra gap before block bi (telescoping sum of inter-block gaps).
    cuts = torch.randint(0, slack + 1, (batch_size, n_gaps), generator=gen).sort(dim=-1).values
    block_lens = torch.tensor([len(blk) for blk in blocks], dtype=torch.long)
    block_ids = torch.repeat_interleave(torch.arange(n_gaps, dtype=torch.long), block_lens)
    return cuts[:, block_ids] + torch.arange(seq_len, dtype=torch.long).unsqueeze(0)


def _mezzadri_orthonormal(rows: int, cols: int, seed: int) -> Tensor:
    """Sample a deterministic ``[rows, cols]`` (``rows >= cols``) fp32 matrix with
    Haar-uniform orthonormal columns (``Q.T @ Q == I``) via Mezzadri-corrected QR in fp64.
    """
    if rows < cols or cols < 1:
        raise ValueError(f"Expected rows >= cols >= 1, got ({rows}, {cols})")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((rows, cols), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag_r = torch.diagonal(r)
    sign = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
    q = q * sign.unsqueeze(0)
    return q.to(dtype=torch.float32).contiguous()


def _rms_norm_paramfree(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free causal per-token RMSNorm in fp32."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _compute_loss_and_metric(
    preds: Tensor,
    batch: TaskBatch,
    loss_kind: str,
    return_per_pos: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Shared fp32 loss and evaluation metric computation for bce, mse, and ce_groups."""
    preds_f = preds.float()
    mask = batch.mask.float()
    B, T = preds_f.shape[:2]

    if loss_kind == "bce":
        y = batch.targets.float()
        loss_per_bit = F.binary_cross_entropy_with_logits(preds_f, y, reduction="none")
        loss_per_pos = loss_per_bit.mean(dim=-1)
        denom = mask.sum().clamp_min(1.0)
        loss = (loss_per_pos * mask).sum() / denom

        with torch.no_grad():
            pred_bits = (torch.sigmoid(preds_f) > 0.5).float()
            bit_err = ((pred_bits != y).float().mean(dim=-1) * mask).sum() / denom

        return loss, {"loss": float(loss.item()), "bit_err": float(bit_err.item())}

    if loss_kind == "mse":
        y = batch.targets.float()
        mse_per_pos = F.mse_loss(preds_f, y, reduction="none").mean(dim=-1)  # [B, T]
        mask_bool = mask > 0
        mask_f = mask_bool.float()
        denom = mask_f.sum().clamp_min(1.0)
        loss = (mse_per_pos * mask_f).sum() / denom

        with torch.no_grad():
            counts = mask_bool.sum(dim=-1)
            if counts.numel() > 0 and (counts == counts[0]).all() and int(counts[0].item()) > 0:
                n_masked = int(counts[0].item())
                masked_mse = mse_per_pos[mask_bool].view(B, n_masked)
                per_pos_mse = masked_mse.mean(dim=0)  # [n_masked]
                mse_second_half = float(per_pos_mse[n_masked // 2 :].mean().item())
            else:
                sh_vals = []
                for b in range(B):
                    row = mse_per_pos[b][mask_bool[b]]
                    if row.numel() > 0:
                        sh_vals.append(row[row.numel() // 2 :].mean())
                mse_second_half = float(torch.stack(sh_vals).mean().item()) if sh_vals else 0.0
                per_pos_mse = mse_per_pos.mean(dim=0)

        metrics: dict[str, Any] = {
            "loss": float(loss.item()),
            "mse": float(loss.item()),
            "mse_second_half": mse_second_half,
        }
        if return_per_pos:
            metrics["mse_by_pos"] = per_pos_mse
        return loss, metrics

    if loss_kind == "ce_groups":
        y_long = batch.targets.long()
        if y_long.ndim != 3 or y_long.shape[:2] != (B, T):
            raise ValueError(
                f"ce_groups expects targets [B, T, K] matching preds[:2]={(B, T)}, got {tuple(y_long.shape)}"
            )
        K = int(y_long.shape[-1])
        out_dim = int(preds_f.shape[-1])
        if K < 1 or out_dim % K != 0:
            raise ValueError(f"ce_groups requires preds.shape[-1] ({out_dim}) divisible by K ({K})")
        C = out_dim // K
        if C < 2:
            raise ValueError(f"ce_groups requires C >= 2 classes per slot, got C={C}")

        logits = preds_f.view(B, T, K, C)
        ce_per_slot = F.cross_entropy(
            logits.reshape(-1, C), y_long.reshape(-1), reduction="none"
        ).view(B, T, K)
        ce_per_pos = ce_per_slot.mean(dim=-1)  # [B, T]
        mask_bool = mask > 0.5
        mask_f = mask_bool.float()
        denom = mask_f.sum().clamp_min(1.0)
        loss = (ce_per_pos * mask_f).sum() / denom

        with torch.no_grad():
            pred_cls = logits.argmax(dim=-1)  # [B, T, K]
            slot_err_per_pos = (pred_cls != y_long).float().mean(dim=-1)  # [B, T]
            slot_err_all = float(((slot_err_per_pos * mask_f).sum() / denom).item())
            counts = mask_bool.sum(dim=-1)
            if counts.numel() > 0 and (counts == counts[0]).all() and int(counts[0].item()) > 0:
                n_sup = int(counts[0].item())
                masked_err = slot_err_per_pos[mask_bool].view(B, n_sup)
                per_pos_err = masked_err.mean(dim=0)  # [n_sup]
                start_idx = 0 if n_sup == 1 else (n_sup // 2)
                slot_err_second_half = float(per_pos_err[start_idx:].mean().item())
            else:
                sh_vals = []
                for b in range(B):
                    row = slot_err_per_pos[b][mask_bool[b]]
                    if row.numel() > 0:
                        start_idx = 0 if row.numel() == 1 else (row.numel() // 2)
                        sh_vals.append(row[start_idx:].mean())
                slot_err_second_half = float(torch.stack(sh_vals).mean().item()) if sh_vals else 0.0
                per_pos_err = slot_err_per_pos.mean(dim=0)

        metrics = {
            "loss": float(loss.item()),
            "slot_err": slot_err_all,
            "slot_err_second_half": slot_err_second_half,
        }
        if return_per_pos:
            metrics["slot_err_by_pos"] = per_pos_err
        return loss, metrics

    raise ValueError(f"Unknown loss_kind: {loss_kind!r}; expected 'bce', 'mse', or 'ce_groups'")


class LinearTransferModel(nn.Module):
    """Minimal linear-interface wrapper around any sequence backbone.

    When ``proj_dim`` is provided (``0 < proj_dim < H``), sandwiches the backbone
    between two frozen deterministic Mezzadri-QR orthonormal projections
    (``proj_in: [proj_dim, H]`` and ``proj_out: [H, proj_dim]``) so trainable
    adapter capacity is matched across backbones of different hidden sizes ``H``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        stats_matcher: nn.Module | None = None,
        init_seed: int | None = None,
        loss_kind: str = "bce",
        proj_dim: int | None = None,
        proj_seed: int = 12345,
        pre_readout_rmsnorm: bool = False,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}; expected 'bce', 'mse', or 'ce_groups'")
        self.backbone = backbone
        self.hidden_dim = int(backbone.hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.stats_matcher = stats_matcher
        self.loss_kind = loss_kind
        self.proj_dim = int(proj_dim) if proj_dim is not None else None
        self.proj_seed = int(proj_seed)
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)

        if self.proj_dim is not None:
            if not (0 < self.proj_dim < self.hidden_dim):
                raise ValueError(
                    f"Expected 0 < proj_dim < hidden_dim ({self.hidden_dim}), got proj_dim={self.proj_dim}"
                )
            q_in = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_in::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            q_out = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_out::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            self.register_buffer("proj_in", q_in.T.contiguous())
            self.register_buffer("proj_out", q_out.contiguous())
            adapter_dim = self.proj_dim
        else:
            self.register_buffer("proj_in", None)
            self.register_buffer("proj_out", None)
            adapter_dim = self.hidden_dim

        if init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(init_seed)
                self.input_enc = nn.Linear(input_dim, adapter_dim)
                self.decoder = nn.Linear(adapter_dim, output_dim)
        else:
            self.input_enc = nn.Linear(input_dim, adapter_dim)
            self.decoder = nn.Linear(adapter_dim, output_dim)

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs.float()

        h = self.input_enc(x).float()
        if self.proj_in is not None:
            h = h @ self.proj_in.float()
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        h = self.backbone(h, position_ids=position_ids).float()
        if self.proj_out is not None:
            h = h @ self.proj_out.float()
        if self.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h)
        preds = self.decoder(h).float()

        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)


class DeepSoftRegModel(nn.Module):
    """Interface A: strictly-frozen deep slice with 1-scalar RMS docking,
    prepend soft registers, and convex multi-band parameter-free RMSNorm readout.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        num_registers: int = 8,
        init_rms: float = 1.0,
        tap_local_indices: Sequence[int] | None = None,
        init_seed: int | None = None,
        loss_kind: str = "bce",
        proj_dim: int | None = None,
        proj_seed: int = 12345,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}; expected 'bce', 'mse', or 'ce_groups'")
        if num_registers < 0:
            raise ValueError(f"num_registers must be >= 0, got {num_registers}")
        self.backbone = backbone
        self.hidden_dim = int(backbone.hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_registers = int(num_registers)
        self.loss_kind = loss_kind
        self.proj_dim = int(proj_dim) if proj_dim is not None else None
        self.proj_seed = int(proj_seed)
        self.rms_eps = float(rms_eps)
        self.stats_matcher = None

        depth = len(backbone.layers)
        if depth < 1:
            raise ValueError("backbone must have at least 1 layer")
        if tap_local_indices is None:
            self.tap_local_indices = sorted(
                {max(0, depth // 3 - 1), max(0, (2 * depth) // 3 - 1), depth - 1}
            )
        else:
            self.tap_local_indices = sorted({int(i) for i in tap_local_indices})
            if not self.tap_local_indices or any(not (0 <= i < depth) for i in self.tap_local_indices):
                raise ValueError(f"Invalid tap_local_indices={self.tap_local_indices} for depth={depth}")

        if self.proj_dim is not None:
            if not (0 < self.proj_dim < self.hidden_dim):
                raise ValueError(
                    f"Expected 0 < proj_dim < hidden_dim ({self.hidden_dim}), got proj_dim={self.proj_dim}"
                )
            q_in = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_in::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            q_out = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_out::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            self.register_buffer("proj_in", q_in.T.contiguous())
            self.register_buffer("proj_out", q_out.contiguous())
            adapter_dim = self.proj_dim
        else:
            self.register_buffer("proj_in", None)
            self.register_buffer("proj_out", None)
            adapter_dim = self.hidden_dim

        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.input_enc = nn.Linear(input_dim, adapter_dim)
        self.soft_registers = nn.Parameter(
            torch.randn(1, self.num_registers, self.hidden_dim, dtype=torch.float32) * 0.02
        )
        self.rms_matcher = ScalarRMSMatcher(init_rms=init_rms, eps=self.rms_eps)
        self.band_logits = nn.Parameter(torch.zeros(len(self.tap_local_indices), dtype=torch.float32))
        self.decoder = nn.Linear(adapter_dim, output_dim)

    def get_diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            w_band = torch.softmax(self.band_logits.float(), dim=0)
            return {
                "gamma": float(self.rms_matcher.gamma.item()),
                "w_band": [float(v) for v in w_band.detach().cpu().tolist()],
                "tap_local_indices": list(self.tap_local_indices),
            }

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs.float()
        B = x.shape[0]
        P = self.num_registers

        h_data = self.input_enc(x).float()
        if self.proj_in is not None:
            h_data = h_data @ self.proj_in.float()

        if P > 0:
            h_in = torch.cat([self.soft_registers.expand(B, -1, -1), h_data], dim=1)
        else:
            h_in = h_data
        h_in = self.rms_matcher(h_in)

        full_pos: Tensor | None = None
        if position_ids is not None:
            if P > 0:
                reg_pos = (
                    torch.arange(P, device=position_ids.device, dtype=position_ids.dtype)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
                full_pos = torch.cat([reg_pos, position_ids + P], dim=1)
            else:
                full_pos = position_ids

        _, taps = self.backbone(h_in, position_ids=full_pos, tap_local_indices=self.tap_local_indices)
        w_band = torch.softmax(self.band_logits.float(), dim=0)
        h_mix = torch.zeros_like(taps[self.tap_local_indices[0]][:, P:, :])
        for bi, idx in enumerate(self.tap_local_indices):
            h_mix = h_mix + w_band[bi] * _rms_norm_paramfree(taps[idx][:, P:, :], eps=self.rms_eps)

        if self.proj_out is not None:
            h_mix = h_mix @ self.proj_out.float()
        preds = self.decoder(h_mix).float()
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)


class LoopedFrozenControllerModel(nn.Module):
    """Interface B: Zero-Cheat Frozen-Controller NTM.

    Loops ``K`` passes through a strictly-frozen ``FrozenHFSlice`` with per-pass
    1-scalar RMS docking, prepend soft registers, and a strictly token-local (1x1,
    zero cross-token mixing) shared low-rank residual write-back bridge.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        num_registers: int = 8,
        num_passes: int = 3,
        bridge_rank: int = 4,
        init_rms: float = 1.0,
        init_seed: int | None = None,
        loss_kind: str = "bce",
        proj_dim: int | None = None,
        proj_seed: int = 12345,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}; expected 'bce', 'mse', or 'ce_groups'")
        if num_registers < 0:
            raise ValueError(f"num_registers must be >= 0, got {num_registers}")
        if num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {num_passes}")
        if bridge_rank < 1:
            raise ValueError(f"bridge_rank must be >= 1, got {bridge_rank}")

        self.backbone = backbone
        self.hidden_dim = int(backbone.hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_registers = int(num_registers)
        self.num_passes = int(num_passes)
        self.bridge_rank = int(bridge_rank)
        self.loss_kind = loss_kind
        self.proj_dim = int(proj_dim) if proj_dim is not None else None
        self.proj_seed = int(proj_seed)
        self.rms_eps = float(rms_eps)
        self.stats_matcher = None

        if self.proj_dim is not None:
            if not (0 < self.proj_dim < self.hidden_dim):
                raise ValueError(
                    f"Expected 0 < proj_dim < hidden_dim ({self.hidden_dim}), got proj_dim={self.proj_dim}"
                )
            q_in = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_in::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            q_out = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_out::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            self.register_buffer("proj_in", q_in.T.contiguous())
            self.register_buffer("proj_out", q_out.contiguous())
            adapter_dim = self.proj_dim
        else:
            self.register_buffer("proj_in", None)
            self.register_buffer("proj_out", None)
            adapter_dim = self.hidden_dim

        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.input_enc = nn.Linear(input_dim, adapter_dim)
        self.soft_registers = nn.Parameter(
            torch.randn(1, self.num_registers, self.hidden_dim, dtype=torch.float32) * 0.02
        )
        self.rms_matchers = nn.ModuleList(
            [ScalarRMSMatcher(init_rms=init_rms, eps=self.rms_eps) for _ in range(self.num_passes)]
        )
        # Strictly token-local (1x1) shared low-rank residual write-back bridge (ZERO-INIT bridge_up!).
        self.bridge_down = nn.Linear(self.hidden_dim, self.bridge_rank, bias=False)
        self.bridge_up = nn.Linear(self.bridge_rank, self.hidden_dim, bias=False)
        nn.init.zeros_(self.bridge_up.weight)

        n_trans = max(0, self.num_passes - 1)
        self.pass_gate_logits = nn.Parameter(torch.full((n_trans,), -2.0, dtype=torch.float32))
        self.pass_embeds = nn.Parameter(torch.zeros(n_trans, 1, self.hidden_dim, dtype=torch.float32))
        self.pass_mix_logits = nn.Parameter(torch.zeros(self.num_passes, dtype=torch.float32))
        self.decoder = nn.Linear(adapter_dim, output_dim)

    def get_diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            return {
                "gammas": [float(m.gamma.item()) for m in self.rms_matchers],
                "pass_gates": [
                    float(v) for v in torch.sigmoid(self.pass_gate_logits.float()).detach().cpu().tolist()
                ],
                "w_pass": [
                    float(v) for v in torch.softmax(self.pass_mix_logits.float(), dim=0).detach().cpu().tolist()
                ],
            }

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs.float()
        B = x.shape[0]
        P = self.num_registers

        h_data = self.input_enc(x).float()
        if self.proj_in is not None:
            h_data = h_data @ self.proj_in.float()

        if P > 0:
            h_0 = torch.cat([self.soft_registers.expand(B, -1, -1), h_data], dim=1)
        else:
            h_0 = h_data

        full_pos: Tensor | None = None
        if position_ids is not None:
            if P > 0:
                reg_pos = (
                    torch.arange(P, device=position_ids.device, dtype=position_ids.dtype)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
                full_pos = torch.cat([reg_pos, position_ids + P], dim=1)
            else:
                full_pos = position_ids

        h_k = h_0
        pass_outs: list[Tensor] = []
        for k in range(self.num_passes):
            out_k = self.backbone(self.rms_matchers[k](h_k), position_ids=full_pos).float()
            pass_outs.append(out_k)
            if k < self.num_passes - 1:
                u_k = _rms_norm_paramfree(out_k, eps=self.rms_eps)
                gate_k = torch.sigmoid(self.pass_gate_logits[k].float())
                bridge_k = self.bridge_up(F.silu(self.bridge_down(u_k)))
                h_k = h_0 + gate_k * (u_k + bridge_k) + self.pass_embeds[k].float()

        w_pass = torch.softmax(self.pass_mix_logits.float(), dim=0)
        h_final = torch.zeros_like(pass_outs[0][:, P:, :])
        for k in range(self.num_passes):
            h_final = h_final + w_pass[k] * _rms_norm_paramfree(pass_outs[k][:, P:, :], eps=self.rms_eps)

        if self.proj_out is not None:
            h_final = h_final @ self.proj_out.float()
        preds = self.decoder(h_final).float()
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 15000
    batch_size: int = 64
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    train_min_len: int = 2
    train_max_len: int = 8
    eval_lengths: tuple[int, ...] = (4, 8, 12, 20, 30, 60)
    eval_every: int = 1000
    eval_samples_per_length: int = 512
    eval_batch_size: int = 64
    log_every: int = 500
    rand_pos_max: int = 0          # >0 enables Ruoss pair-preserving random position IDs during train
    finite_train_size: int | None = None  # if set, sample a fixed pool of N sequences (low-data mode)
    loss_kind: str = "bce"
    save_checkpoint_path: str | None = None
    skip_final_eval: bool = False
    grad_accum_steps: int = 1


@torch.no_grad()
def evaluate_lengths(
    model: nn.Module,
    task: Any,
    lengths: tuple[int, ...] | list[int],
    batch_size: int,
    samples_per_length: int,
    device: torch.device | str,
    eval_tag: str = "heldout_v1",
    return_details: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Deterministic per-length evaluation across domain-separated held-out seeds.

    - For ``loss_kind == "bce"``: returns ``dict[str, float]`` of per-length bit error.
      If ``task`` is a ``JointMultiHopTask`` (has ``hop2_prob``), evaluates both
      ``force_hop=1`` (``"1hop_L{k}"``) and ``force_hop=2`` (``"2hop_L{k}"``).
    - For ``loss_kind == "mse"``: returns ``dict[str, float]`` of ``mse_second_half``
      (and when ``return_details=True``, also returns per-length ``mse_all``,
      ``mse_second_half``, and ``mse_by_pos``).
    - For ``loss_kind == "ce_groups"``: returns ``dict[str, float]`` of ``slot_err_second_half``
      (and when ``return_details=True``, also returns per-length ``slot_err_all``,
      ``slot_err_second_half``, and ``slot_err_by_pos``).
    """
    was_training = model.training
    model.eval()
    out: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}
    is_joint_multihop = hasattr(task, "hop2_prob")
    is_mse = model.loss_kind == "mse"
    is_ce_groups = model.loss_kind == "ce_groups"

    def _eval_one(length: int, key: str, force_hop: int | None = None) -> None:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        total_primary = 0.0
        total_all = 0.0
        per_pos_sum: Tensor | None = None
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"eval::{eval_tag}::{length}::{bi}")
            if force_hop is not None:
                batch = task.sample(batch_size=cur_bs, length=length, seed=seed, force_hop=force_hop)
            else:
                batch = task.sample(batch_size=cur_bs, length=length, seed=seed)
            batch = TaskBatch(
                inputs=batch.inputs.to(device),
                targets=batch.targets.to(device),
                mask=batch.mask.to(device),
                length=batch.length,
            )
            loss, m = model(batch, return_per_pos=((is_mse or is_ce_groups) and return_details))
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite eval loss at length={length} ({key}), batch={bi}: {loss.item()}"
                )
            if is_mse:
                total_primary += m["mse_second_half"] * cur_bs
                total_all += m["mse"] * cur_bs
                if return_details:
                    pos_vec = m["mse_by_pos"].detach().cpu().double() * cur_bs
                    per_pos_sum = pos_vec if per_pos_sum is None else per_pos_sum + pos_vec
            elif is_ce_groups:
                total_primary += m["slot_err_second_half"] * cur_bs
                total_all += m["slot_err"] * cur_bs
                if return_details:
                    pos_vec = m["slot_err_by_pos"].detach().cpu().double() * cur_bs
                    per_pos_sum = pos_vec if per_pos_sum is None else per_pos_sum + pos_vec
            else:
                total_primary += m["bit_err"] * cur_bs
            total_n += cur_bs

        denom = max(total_n, 1)
        out[key] = total_primary / denom
        if is_mse and return_details:
            details[key] = {
                "mse_all": total_all / denom,
                "mse_second_half": total_primary / denom,
                "mse_by_pos": (per_pos_sum / denom).tolist() if per_pos_sum is not None else [],
            }
        elif is_ce_groups and return_details:
            details[key] = {
                "slot_err_all": total_all / denom,
                "slot_err_second_half": total_primary / denom,
                "slot_err_by_pos": (per_pos_sum / denom).tolist() if per_pos_sum is not None else [],
            }

    try:
        for length in lengths:
            if is_joint_multihop:
                _eval_one(length, f"1hop_L{length}", force_hop=1)
                _eval_one(length, f"2hop_L{length}", force_hop=2)
            else:
                _eval_one(length, str(length), force_hop=None)
    finally:
        if was_training:
            model.train()

    if return_details:
        return out, details
    return out


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def _save_trainable_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: TrainConfig,
    final_eval: dict[str, float],
) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_state = model.trainable_state_dict()
    stats_matcher = getattr(model, "stats_matcher", None)
    stats_matcher_buffers = (
        {k: v.detach().cpu() for k, v in stats_matcher.named_buffers()}
        if stats_matcher is not None
        else {}
    )
    payload: dict[str, Any] = {
        "trainable_state_dict": trainable_state,
        "stats_matcher_buffers": stats_matcher_buffers,
        "proj_dim": getattr(model, "proj_dim", None),
        "proj_seed": getattr(model, "proj_seed", 12345),
        "config": asdict(cfg),
        "final_eval": final_eval,
    }
    if hasattr(model, "get_diagnostics"):
        payload["diagnostics"] = model.get_diagnostics()
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def train_transfer(
    model: nn.Module,
    task: Any,
    cfg: TrainConfig,
    device: torch.device | str,
    verbose: bool = True,
    eval_task: Any | None = None,
) -> dict[str, Any]:
    """Train with AdamW + cosine LR in fp32; fail loud on NaN/Inf.

    Note: callers should pass ``init_seed=cfg.seed`` when constructing the model
    for deterministic linear-interface initialization.
    """
    if model.loss_kind != cfg.loss_kind:
        raise ValueError(
            f"Mismatched loss_kind between model ({model.loss_kind!r}) and TrainConfig ({cfg.loss_kind!r})"
        )
    accum_steps = int(cfg.grad_accum_steps)
    if accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {accum_steps}")

    eval_src = eval_task if eval_task is not None else task
    is_mse = cfg.loss_kind == "mse"
    is_ce_groups = cfg.loss_kind == "ce_groups"
    primary_key = (
        "mse_second_half" if is_mse else ("slot_err_second_half" if is_ce_groups else "bit_err")
    )

    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{type(model).__name__} has zero trainable parameters")

    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    len_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"len::{cfg.seed}"))
    pos_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"pos::{cfg.seed}"))

    # Optional fixed finite training pool (for zero-OOD low-data sample-efficiency sweeps).
    finite_pool: TaskBatch | None = None
    pool_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"pool::{cfg.seed}"))
    if cfg.finite_train_size is not None:
        if cfg.train_min_len != cfg.train_max_len:
            raise ValueError("finite_train_size mode requires train_min_len == train_max_len")
        finite_pool = task.sample(
            batch_size=cfg.finite_train_size,
            length=cfg.train_min_len,
            seed=derive_seed(f"finite_pool::{cfg.seed}::{cfg.train_min_len}::{cfg.finite_train_size}"),
        )

    train_log: list[dict[str, float]] = []
    eval_log: list[dict[str, Any]] = []
    best_by_len: dict[str, dict[str, float]] = {}
    final_eval_details: dict[str, dict[str, Any]] = {}
    t0 = time.time()

    model.train()
    for step in range(cfg.total_steps):
        cur_lr = _cosine_lr(step, cfg)
        for group in opt.param_groups:
            group["lr"] = cur_lr

        if finite_pool is not None:
            idx = torch.randint(0, cfg.finite_train_size, (cfg.batch_size,), generator=pool_gen)
            batch_cpu = TaskBatch(
                inputs=finite_pool.inputs[idx],
                targets=finite_pool.targets[idx],
                mask=finite_pool.mask[idx],
                length=finite_pool.length,
            )
        else:
            length = int(
                torch.randint(cfg.train_min_len, cfg.train_max_len + 1, (1,), generator=len_gen).item()
            )
            batch_cpu = task.sample(
                batch_size=cfg.batch_size,
                length=length,
                seed=derive_seed(f"train::{cfg.seed}::{step}"),
            )

        pos_ids_cpu: Tensor | None = None
        if cfg.rand_pos_max > 0:
            blocks = task.position_blocks(batch_cpu.length) if hasattr(task, "position_blocks") else None
            pos_ids_cpu = sample_pair_preserving_positions(
                batch_size=batch_cpu.inputs.shape[0],
                seq_len=batch_cpu.inputs.shape[1],
                max_pos=cfg.rand_pos_max,
                gen=pos_gen,
                blocks=blocks,
            )

        opt.zero_grad(set_to_none=True)
        total_bs = int(batch_cpu.inputs.shape[0])
        if accum_steps == 1 or total_bs <= 1:
            batch = TaskBatch(
                inputs=batch_cpu.inputs.to(device),
                targets=batch_cpu.targets.to(device),
                mask=batch_cpu.mask.to(device),
                length=batch_cpu.length,
            )
            pos_ids = pos_ids_cpu.to(device) if pos_ids_cpu is not None else None
            loss, metrics = model(batch, position_ids=pos_ids)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
        else:
            n_chunks = min(accum_steps, total_bs)
            base_sz, rem = divmod(total_bs, n_chunks)
            metrics_acc: dict[str, float] = {}
            offset = 0
            for ci in range(n_chunks):
                cur_sz = base_sz + (1 if ci < rem else 0)
                sl = slice(offset, offset + cur_sz)
                offset += cur_sz
                mb = TaskBatch(
                    inputs=batch_cpu.inputs[sl].to(device),
                    targets=batch_cpu.targets[sl].to(device),
                    mask=batch_cpu.mask[sl].to(device),
                    length=batch_cpu.length,
                )
                mb_pos = pos_ids_cpu[sl].to(device) if pos_ids_cpu is not None else None
                loss_mb, m_mb = model(mb, position_ids=mb_pos)
                if not torch.isfinite(loss_mb):
                    raise RuntimeError(f"Non-finite loss at step {step} micro-batch {ci}: {loss_mb.item()}")
                weight = float(cur_sz) / float(total_bs)
                (loss_mb * weight).backward()
                for mk, mv in m_mb.items():
                    if isinstance(mv, (int, float)):
                        metrics_acc[mk] = metrics_acc.get(mk, 0.0) + float(mv) * weight
            metrics = metrics_acc

        torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
        opt.step()

        if (step + 1) % cfg.log_every == 0 or step == 0:
            if is_mse:
                train_log.append(
                    {
                        "step": step + 1,
                        "loss": metrics["loss"],
                        "mse": metrics["mse"],
                        "mse_second_half": metrics["mse_second_half"],
                        "lr": cur_lr,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                )
            elif is_ce_groups:
                train_log.append(
                    {
                        "step": step + 1,
                        "loss": metrics["loss"],
                        "slot_err": metrics["slot_err"],
                        "slot_err_second_half": metrics["slot_err_second_half"],
                        "lr": cur_lr,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                )
            else:
                train_log.append(
                    {
                        "step": step + 1,
                        "loss": metrics["loss"],
                        "bit_err": metrics["bit_err"],
                        "lr": cur_lr,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                )

        is_final = step == cfg.total_steps - 1
        if (step + 1) % cfg.eval_every == 0 or (is_final and not cfg.skip_final_eval):
            want_details = (is_mse or is_ce_groups) and is_final
            eval_res = evaluate_lengths(
                model=model,
                task=eval_src,
                lengths=cfg.eval_lengths,
                batch_size=cfg.eval_batch_size,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
                return_details=want_details,
            )
            if want_details:
                errs, final_eval_details = eval_res  # type: ignore[misc]
            else:
                errs = eval_res  # type: ignore[assignment]
            eval_log.append(
                {"step": step + 1, "per_length_err": errs, "elapsed_s": round(time.time() - t0, 2)}
            )
            for k, v in errs.items():
                if k not in best_by_len or v < best_by_len[k][primary_key]:
                    best_by_len[k] = {primary_key: v, "step": step + 1}
            if verbose:
                err_str = " ".join(
                    f"L{k}={v:.4f}" if k.isdigit() else f"{k}={v:.4f}" for k, v in errs.items()
                )
                print(
                    f"[step {step+1:5d}/{cfg.total_steps}] lr={cur_lr:.2e} "
                    f"loss={metrics['loss']:.4f} | {err_str}",
                    flush=True,
                )

    final_eval = eval_log[-1]["per_length_err"] if eval_log else {}
    if cfg.save_checkpoint_path is not None:
        _save_trainable_checkpoint(cfg.save_checkpoint_path, model, cfg, final_eval)

    bayes_floors = (
        {str(L): eval_src.bayes_bit_error_floor(L) for L in cfg.eval_lengths}
        if hasattr(eval_src, "bayes_bit_error_floor")
        else {}
    )
    result: dict[str, Any] = {
        "config": asdict(cfg),
        "trainable_params": model.trainable_param_count(),
        "frozen_params": model.frozen_param_count(),
        "bayes_bit_error_floor": bayes_floors,
        "final_eval": final_eval,
        "best_eval": best_by_len,
        "train_log": train_log,
        "eval_log": eval_log,
        "total_wall_s": round(time.time() - t0, 2),
    }
    if final_eval_details:
        result["eval_details"] = final_eval_details
    if hasattr(model, "get_diagnostics"):
        result["diagnostics"] = model.get_diagnostics()
    return result
