"""Model = input_enc → [stats_matcher] → backbone → [adapter] → NTM → decoder.

Backbone is invoked ONCE on the full ``[B, T, hidden_dim]`` sequence and
returns ``[B, T, hidden_dim]``. The NTM + adapter + decoder then run stepwise
on the backbone output to preserve the NTM's ``r_{t-1}`` recurrence via the
FiLM adapter conditioning. Kernel launch overhead per Gemma step is the
bottleneck (see WORK_LOG.md 2026-04-13 Stage 0 profile); batching the
backbone gives an order-of-magnitude speedup.

Deliberate deviation from EXPERIMENT_PLAN.md: the plan puts ``r_{t-1}`` in
the input encoder concat too. We keep ``r_{t-1}`` only in the FiLM adapter
(still recurrent), dropping it from ``input_enc``. Rationale: making the
pre-Gemma input independent of NTM state lets us forward the full sequence
through frozen Gemma in a single call.

Adapter and stats_matcher are optional — None for A0 baseline (pure LSTM+NTM).
Backbone, adapter, stats_matcher are injected as instances — construction
lives in train.py so Model stays ablation-agnostic.
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .ntm import NTMController
from .task import TaskBatch


class Model(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        hidden_dim: int,
        ntm_N: int = 128,
        ntm_M: int = 20,
        task_input_dim: int = 10,
        task_output_dim: int = 8,
        stats_matcher: nn.Module | None = None,
        adapter: nn.Module | None = None,
        freeze_read_head: bool = False,
        freeze_write_head: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.stats_matcher = stats_matcher
        self.adapter = adapter
        self.hidden_dim = hidden_dim
        self.ntm_M = ntm_M

        # input encoder: x_t (10) → hidden_dim. No r_{t-1} concat (see module docstring).
        self.input_enc = nn.Linear(task_input_dim, hidden_dim)
        self.ntm = NTMController(
            hidden_dim,
            N=ntm_N,
            M=ntm_M,
            freeze_read_head=freeze_read_head,
            freeze_write_head=freeze_write_head,
        )
        self.decoder = nn.Linear(hidden_dim + ntm_M, task_output_dim)

    def forward(
        self,
        batch: TaskBatch,
        *,
        collect_traces: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs            # [B, T, in_dim]
        y = batch.targets           # [B, T, out_dim]
        mask = batch.mask           # [B, T]
        B, T, _ = x.shape
        device = x.device

        # 1) Encode all timesteps in parallel
        enc = self.input_enc(x)                   # [B, T, hidden]
        if self.stats_matcher is not None:
            enc = self.stats_matcher(enc)         # normalises per-(B,T)
        # 2) Backbone processes the full sequence once
        h_seq = self.backbone(enc)                # [B, T, hidden]
        # 3) bf16 → fp32 boundary (plan: frozen bf16 / trainable fp32)
        h_seq = h_seq.float()

        # 4) Stepwise NTM + adapter + decoder (cheap; r_{t-1} recurrence lives here)
        ntm_state = self.ntm.init_state(B, device)
        logits_list = []
        if collect_traces:
            trace_lists: dict[str, list[Tensor]] = {
                "w_read": [], "w_write": [],
                "shift_read": [], "shift_write": [],
                "gamma_read": [], "gamma_write": [],
            }
        for t in range(T):
            h = h_seq[:, t]
            if self.adapter is not None:
                h = self.adapter(h, ntm_state.r_prev)
            if collect_traces:
                r, ntm_state, internals = self.ntm.step(
                    h, ntm_state, return_internals=True
                )
                for key in trace_lists:
                    trace_lists[key].append(internals[key])
            else:
                r, ntm_state = self.ntm.step(h, ntm_state)
            logits_list.append(self.decoder(torch.cat([h, r], dim=-1)))

        logits = torch.stack(logits_list, dim=1)      # [B, T, out_dim]

        loss_per = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        ).mean(-1)                                    # [B, T]
        n = mask.sum().clamp_min(1.0)
        loss = (loss_per * mask).sum() / n

        with torch.no_grad():
            pred = (torch.sigmoid(logits) > 0.5).float()
            bit_err = (
                (pred != y).float() * mask.unsqueeze(-1)
            ).sum() / (n * y.shape[-1])

        metrics: dict[str, Any] = {
            "loss": loss.item(), "bit_err": bit_err.item(),
        }
        if collect_traces:
            from .instrument import NTMTrace
            metrics["ntm_trace"] = NTMTrace(
                w_read=torch.stack(trace_lists["w_read"], dim=1),
                w_write=torch.stack(trace_lists["w_write"], dim=1),
                shift_read=torch.stack(trace_lists["shift_read"], dim=1),
                shift_write=torch.stack(trace_lists["shift_write"], dim=1),
                gamma_read=torch.stack(trace_lists["gamma_read"], dim=1),
                gamma_write=torch.stack(trace_lists["gamma_write"], dim=1),
            )

        return loss, metrics


if __name__ == "__main__":
    from .backbone import LSTMBackbone
    from .task import CopyTask

    torch.manual_seed(0)
    HID = 256
    task = CopyTask()
    bb = LSTMBackbone(hidden_dim=HID)
    model = Model(backbone=bb, hidden_dim=HID)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}")

    batch = task.sample(batch_size=16, length=5, seed=0)

    # forward once — shapes + finite
    loss, m = model(batch)
    assert torch.isfinite(loss).all()
    print(f"forward: loss={m['loss']:.4f}  bit_err={m['bit_err']:.4f}")

    # 100-step overfit, loss must decrease
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(100):
        loss, m = model(batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        losses.append(m["loss"])
        if step % 20 == 0:
            print(f"step {step:3d}  loss={m['loss']:.4f}  bit_err={m['bit_err']:.4f}")
    print(f"step  99  loss={losses[-1]:.4f}  bit_err={m['bit_err']:.4f}")

    assert losses[-1] < losses[0], f"loss did not decrease ({losses[0]:.4f} → {losses[-1]:.4f})"
    print(f"\nloss decreased {losses[0]:.4f} → {losses[-1]:.4f}  PASS")
