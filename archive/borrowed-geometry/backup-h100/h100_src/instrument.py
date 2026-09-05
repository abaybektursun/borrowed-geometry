"""Training instrumentation for NTM-frozen-gemma.

Designed to sit alongside ``src/train.py`` / ``src/model.py`` as a single
sidecar module. Keeps invasive changes small: ``train.py`` gains ~8 call
sites, ``model.py`` / ``ntm.py`` / ``backbone.py`` gain optional
``collect_traces`` / ``output_attentions`` flags that default off.

Integration points in train.py:
    from .instrument import Instrumenter
    inst = Instrumenter(model, out_dir, cfg, device, task)
    ...
    for step in range(total_steps):
        loss, m = model(batch)
        if not torch.isfinite(loss).all(): ...
        opt.zero_grad(); loss.backward()
        if inst.on_backward(model, batch, step, m["loss"]):
            continue     # NaN grad → skip opt.step
        gnorm = nn.utils.clip_grad_norm_(...)
        opt.step()
    ...
    eval_out = evaluate(...)
    inst.on_eval(model, step, eval_out)
    ...
    inst.on_end()

All instrumentation outputs go to ``{out_dir}/instr.jsonl`` (one JSON line
per event) plus optional ``{out_dir}/spikes/spike_{step}.pt`` dumps and
``{out_dir}/best_*.pt`` best-so-far checkpoints.

Everything is gated on ``cfg.get("instrument", {}).get("enabled", False)``
by default in train.py so primary's existing runs are unaffected.

The NTM / attention entropy paths require tiny additive patches to
Model/NTMController/GemmaSlice (optional kwargs). Those patches live in
this project but only take effect when ``collect_traces=True`` /
``output_attentions=True`` is passed, i.e. from inside this instrumenter.
"""
from __future__ import annotations

import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Per-module parameter groups used by grad-norm / weight-norm split logging
# (Tier 1 item #1, #2, #3, #5). Prefixes are matched against
# `model.named_parameters()` names.

MODULE_GROUPS: dict[str, list[str]] = {
    "input_enc":        ["input_enc"],
    "stats_gamma":      ["stats_matcher.gamma_stat"],
    "stats_beta":       ["stats_matcher.beta_stat"],
    "backbone_ln":      ["backbone.ln"],          # A1 IdentityBackbone LayerNorm only
    "backbone_lstm":    ["backbone.lstm"],        # A0 LSTMBackbone only
    "adapter_w1":       ["adapter.w1"],
    "adapter_w2":       ["adapter.w2"],
    "adapter_film":     ["adapter.film"],
    "ntm_read_head":    ["ntm.read_head"],
    "ntm_write_head":   ["ntm.write_head"],
    "ntm_mem":          ["ntm.mem_bias", "ntm.r_init"],
    "decoder":          ["decoder"],
}


def _param_in_group(name: str, prefixes: list[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _group_norm(model: nn.Module, prefixes: list[str], attr: str) -> float:
    total_sq = 0.0
    for name, p in model.named_parameters():
        if not _param_in_group(name, prefixes):
            continue
        if attr == "grad":
            if p.grad is None:
                continue
            t = p.grad.detach().float()
        else:
            t = p.detach().float()
        total_sq += float(t.norm().item()) ** 2
    return math.sqrt(total_sq)


def per_module_grad_norms(model: nn.Module) -> dict[str, float]:
    """Tier 1 #1: every-step per-module grad norm (post-backward, pre-clip)."""
    return {k: _group_norm(model, v, "grad") for k, v in MODULE_GROUPS.items()}


def per_module_weight_norms(model: nn.Module) -> dict[str, float]:
    """Tier 1 #2: per-eval per-module weight norm (drift vs init tracked
    separately by Instrumenter)."""
    return {k: _group_norm(model, v, "weight") for k, v in MODULE_GROUPS.items()}


def all_grads_finite(model: nn.Module) -> bool:
    """Tier 1 #5: per-tensor finite check. AdamW m/v stay clean if we skip
    the opt.step on any non-finite gradient instead of trusting the loss check.
    """
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            if not torch.isfinite(p.grad).all():
                return False
    return True


# ---------------------------------------------------------------------------
# Tier 2 #7: NTM addressing diagnostics. Requires
# ``Model.forward(collect_traces=True)`` to return a dict of per-step
# [B, T, N] addressing weights and [B, T, 3] shift distributions. Compute
# summary stats here so only scalars end up in instr.jsonl.

@dataclass
class NTMTrace:
    w_read: Tensor      # [B, T, N]
    w_write: Tensor     # [B, T, N]
    shift_read: Tensor  # [B, T, 3]  (from read head)
    shift_write: Tensor # [B, T, 3]
    gamma_read: Tensor  # [B, T, 1]
    gamma_write: Tensor # [B, T, 1]


def ntm_diagnostics(trace: NTMTrace) -> dict[str, float]:
    def _entropy(w, dim=-1, eps=1e-9):
        # w is a prob distribution along `dim`
        return -(w.clamp_min(eps) * (w.clamp_min(eps)).log()).sum(dim=dim)

    B, T, N = trace.w_read.shape
    out: dict[str, float] = {}

    # Addressing entropy, lower = sharper (max = log(N) ≈ 4.85 for N=128)
    out["ent_w_read"] = float(_entropy(trace.w_read).mean().item())
    out["ent_w_write"] = float(_entropy(trace.w_write).mean().item())

    # Shift distribution entropy (max = log(3) ≈ 1.0986)
    out["ent_shift_read"] = float(_entropy(trace.shift_read).mean().item())
    out["ent_shift_write"] = float(_entropy(trace.shift_write).mean().item())

    # Row usage: for each batch element, count rows used > 0.01 max over time
    max_w_write_over_t = trace.w_write.max(dim=1).values  # [B, N]
    rows_used = (max_w_write_over_t > 0.01).sum(dim=-1).float()  # [B]
    out["rows_used_mean"] = float(rows_used.mean().item())
    out["rows_used_min"] = float(rows_used.min().item())
    out["rows_used_max"] = float(rows_used.max().item())

    # Movement: ||w_t - w_{t-1}|| averaged over batch × time
    if T >= 2:
        dread = (trace.w_read[:, 1:] - trace.w_read[:, :-1]).norm(dim=-1).mean()
        dwrite = (trace.w_write[:, 1:] - trace.w_write[:, :-1]).norm(dim=-1).mean()
        out["dw_read"] = float(dread.item())
        out["dw_write"] = float(dwrite.item())

    # Gamma range
    out["gamma_read_mean"] = float(trace.gamma_read.mean().item())
    out["gamma_read_max"] = float(trace.gamma_read.max().item())
    out["gamma_write_mean"] = float(trace.gamma_write.mean().item())
    out["gamma_write_max"] = float(trace.gamma_write.max().item())

    return out


# ---------------------------------------------------------------------------
# Tier 2 #6: frozen-Gemma attention entropy per layer. Requires a dedicated
# eval pass through the backbone in **eager** attention mode so the
# attention weights are materialised. We can't use sdpa because it never
# forms the NxN attention matrix.

def attention_entropy_from_weights(attn: Tensor) -> float:
    """attn: [B, heads, T, T]  softmax-normalised along last dim.
    Returns mean entropy across (B, heads, T) in nats."""
    eps = 1e-9
    a = attn.clamp_min(eps)
    H = -(a * a.log()).sum(dim=-1)   # [B, heads, T]
    return float(H.mean().item())


# ---------------------------------------------------------------------------
# Tier 2 #9 + Tier 1 bookkeeping: backbone output statistics on a fixed
# calibration batch. Frozen + deterministic → drift comes purely from the
# trainable upstream (stats_matcher + input_enc).

def backbone_output_stats(h_seq: Tensor) -> dict[str, float]:
    """h_seq: [B, T, H]  — post-backbone, pre-.float()."""
    x = h_seq.detach().float()
    flat_abs = x.abs().flatten()
    # kthvalue is 1-indexed; for p=0.95 over n elements rank = max(1, floor(0.95*n))
    k = max(1, int(flat_abs.numel() * 0.95))
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std().item()),
        "abs_max": float(flat_abs.max().item()),
        "p95": float(flat_abs.kthvalue(k).values.item()),
    }


# ---------------------------------------------------------------------------
# Main Instrumenter — glues the above into train.py hooks.

class Instrumenter:
    HISTORY_LEN = 50
    CANARY_LENGTH = 20
    CANARY_LENGTH_OOD = 40           # OOD canary — outside the training range [1,20]
    CANARY_BATCH_SIZE = 8
    CANARY_SEED = 999_999
    CANARY_SEED_OOD = 999_998
    DEFAULT_SPIKE_THRESHOLD = 5.0
    DEFAULT_MAX_SPIKES = 100

    def __init__(
        self,
        model: nn.Module,
        out_dir: Path,
        cfg: dict,
        device: str,
        task,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.task = task
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.spike_dir = self.out_dir / "spikes"
        self.spike_dir.mkdir(exist_ok=True)
        self.instr_log = self.out_dir / "instr.jsonl"
        self.instr_fh = open(self.instr_log, "a")

        # Read tuning knobs from config (with defaults)
        instr_cfg = cfg.get("instrument", {}) or {}
        self.spike_threshold: float = float(
            instr_cfg.get("spike_gnorm_threshold", self.DEFAULT_SPIKE_THRESHOLD)
        )
        self.max_spikes: int = int(
            instr_cfg.get("max_spikes", self.DEFAULT_MAX_SPIKES)
        )
        self._spikes_dumped: int = 0

        # Feature detection — used to gate optional diagnostic paths without
        # try/except. If these attributes don't exist on the current model,
        # the corresponding hook silently returns None.
        forward_sig = inspect.signature(model.forward)
        self._supports_traces = "collect_traces" in forward_sig.parameters
        self._supports_attn = hasattr(model.backbone, "forward_with_attention")

        # Init-time weight norms for drift tracking
        self.init_weight_norms = per_module_weight_norms(model)

        # Rolling per-module grad-norm history for spike dumps
        self.grad_history: list[dict[str, float]] = []

        # Canary batches — fixed random samples, never change.
        # canary    = L=20 (top of training range, "in-distribution canary")
        # canary_ood= L=40 (out of distribution, "length-gen canary")
        # Both deterministic. Logged identically every eval. The OOD canary
        # is the high-leverage one for length-generalization-emerging-or-not
        # questions (audit recommendation).
        self.canary = _batch_to_device(
            task.sample(
                batch_size=self.CANARY_BATCH_SIZE,
                length=self.CANARY_LENGTH,
                seed=self.CANARY_SEED,
            ),
            device,
        )
        self.canary_ood = _batch_to_device(
            task.sample(
                batch_size=self.CANARY_BATCH_SIZE,
                length=self.CANARY_LENGTH_OOD,
                seed=self.CANARY_SEED_OOD,
            ),
            device,
        )

        # Best-so-far tracking
        self.best_metrics: dict[str, float] = {}

        # Step wall-time tracker
        self._t0 = time.time()
        self._last_step_t = self._t0

        # Dump init record
        self._log({
            "type": "init",
            "weight_norms": self.init_weight_norms,
            "module_groups": list(MODULE_GROUPS.keys()),
            "cfg_ablation": cfg.get("ablation"),
            "cfg_seed": cfg.get("seed"),
            "supports_traces": self._supports_traces,
            "supports_attn": self._supports_attn,
            "spike_threshold": self.spike_threshold,
            "max_spikes": self.max_spikes,
        })

    # -------- per-step hooks -------------------------------------------------

    def on_backward(
        self,
        model: nn.Module,
        batch,
        step: int,
        loss_value: float,
        opt: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Call AFTER loss.backward() and BEFORE clip/opt.step().
        Returns True if the caller should SKIP this optimizer step
        (non-finite grad detected). ``opt`` is optional; when provided it is
        included in spike dumps so AdamW m/v state can be inspected
        retroactively (audit #7 — momentum poisoning diagnostic)."""
        # Tier 1 #5: per-tensor finite-grad check
        if not all_grads_finite(model):
            self._log({"type": "nan_grad_skip", "step": step, "loss": loss_value})
            model.zero_grad(set_to_none=True)
            return True

        # Tier 1 #1: per-module grad norms
        per_grad = per_module_grad_norms(model)
        gnorm_sq = sum(v * v for v in per_grad.values())
        gnorm = math.sqrt(gnorm_sq)

        self.grad_history.append({"step": step, "gnorm": gnorm, **per_grad})
        if len(self.grad_history) > self.HISTORY_LEN:
            self.grad_history.pop(0)

        entry = {
            "type": "step_grad",
            "step": step,
            "gnorm": gnorm,
            "loss": loss_value,
            **per_grad,
        }

        # Tier 1 #3: spike dump (capped to avoid disk blow-up on noisy runs)
        if gnorm > self.spike_threshold and self._spikes_dumped < self.max_spikes:
            self._dump_spike(step, gnorm, batch, model, opt)
            self._spikes_dumped += 1
            entry["spike"] = True

        self._log(entry)
        return False

    def on_step(self, step: int):
        """Optional: called after opt.step. Tracks wall-time per step (#12)."""
        now = time.time()
        if step % 100 == 0:
            self._log({
                "type": "wall",
                "step": step,
                "elapsed_s": now - self._t0,
                "delta_s_per_100steps": now - self._last_step_t,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9
                    if torch.cuda.is_available() else 0.0,
            })
            self._last_step_t = now

    # -------- eval-time hooks ------------------------------------------------

    def on_eval(self, model: nn.Module, step: int, eval_out: dict):
        """Call after the normal per-length eval has produced ``eval_out``."""
        eval_out_f = {int(k): float(v) for k, v in eval_out.items()}

        # Tier 1 #2: per-module weight norms + drift
        weights = per_module_weight_norms(model)
        drift = {
            k: weights[k] - self.init_weight_norms.get(k, 0.0)
            for k in weights
        }

        # Tier 1 #4: in-dist vs OOD means
        in_errs = [v for L, v in eval_out_f.items() if L <= 20]
        ood_errs = [v for L, v in eval_out_f.items() if L >= 30]
        in_mean = sum(in_errs) / max(1, len(in_errs))
        ood_mean = sum(ood_errs) / max(1, len(ood_errs))

        # Tier 2 #7: NTM addressing diagnostics — call model with collect_traces
        ntm_diag = self._ntm_diagnostics_from_canary(model)

        # Tier 2 #6: frozen-Gemma attention entropy via eager-mode backbone pass
        attn_ent = self._attention_entropy_from_canary(model)

        # Tier 2 #9: backbone output stats (fixed canary)
        bb_stats = self._backbone_stats_from_canary(model)

        # Tier 1 #13: canary bit_err (fixed batches, deterministic).
        # Two canaries — in-dist (L=20) and OOD (L=40).
        canary_err = self._canary_bit_err(model, self.canary)
        canary_ood_err = self._canary_bit_err(model, self.canary_ood)

        # Tier 4 #17: best-so-far checkpoints
        self._maybe_save_best(model, step, in_mean, ood_mean, eval_out_f)

        self._log({
            "type": "eval",
            "step": step,
            "per_length": {str(L): v for L, v in eval_out_f.items()},
            "in_dist_mean": in_mean,
            "ood_mean": ood_mean,
            "canary_err": canary_err,
            "canary_ood_err": canary_ood_err,
            "weight_norms": weights,
            "weight_drift": drift,
            "backbone_out_stats": bb_stats,
            "ntm_diag": ntm_diag,
            "attn_entropy_per_layer": attn_ent,
        })

    def on_end(self):
        self._log({"type": "final_best", "best": self.best_metrics})
        self.instr_fh.flush()
        self.instr_fh.close()

    # -------- internals ------------------------------------------------------

    def _canary_bit_err(self, model: nn.Module, canary_batch=None) -> float:
        if canary_batch is None:
            canary_batch = self.canary
        was_training = model.training
        model.eval()
        with torch.no_grad():
            _, m = model(canary_batch)
        if was_training:
            model.train()
        return float(m["bit_err"])

    def _ntm_diagnostics_from_canary(self, model: nn.Module) -> dict | None:
        """Requires Model.forward to accept ``collect_traces=True`` and
        return ``ntm_trace`` in the metrics dict. Gated by the feature flag
        set in ``__init__`` — if the model doesn't support it, returns None
        without raising."""
        if not self._supports_traces:
            return None
        was_training = model.training
        model.eval()
        with torch.no_grad():
            _, m = model(self.canary, collect_traces=True)
        if was_training:
            model.train()
        trace = m.get("ntm_trace")
        if trace is None:
            return None
        return ntm_diagnostics(trace)

    def _attention_entropy_from_canary(self, model: nn.Module) -> dict | None:
        """Returns per-layer attention entropy on BOTH canary batches:
        ``in`` (training-range L=20) and ``ood`` (length-gen L=40). Lets
        post-hoc analysis check whether the frozen layers attend
        differently in/out of distribution. Gated by ``self._supports_attn``;
        returns None if backbone has no ``forward_with_attention``.
        """
        if not self._supports_attn:
            return None
        was_training = model.training
        model.eval()
        out: dict[str, dict[str, float]] = {}
        for tag, canary in (("in", self.canary), ("ood", self.canary_ood)):
            with torch.no_grad():
                x = model.input_enc(canary.inputs)
                if model.stats_matcher is not None:
                    x = model.stats_matcher(x)
                attn_dict = model.backbone.forward_with_attention(x)
            out[tag] = {
                f"L{i}": attention_entropy_from_weights(a)
                for i, a in attn_dict.items()
            }
        if was_training:
            model.train()
        return out

    def _backbone_stats_from_canary(self, model: nn.Module) -> dict:
        """Runs the encoder + stats_matcher + backbone on the canary batch
        and reports per-tensor summary stats. Not gated — every model has
        input_enc + backbone.forward."""
        was_training = model.training
        model.eval()
        with torch.no_grad():
            x = model.input_enc(self.canary.inputs)
            if model.stats_matcher is not None:
                x = model.stats_matcher(x)
            h_seq = model.backbone(x)
        if was_training:
            model.train()
        return backbone_output_stats(h_seq)

    def _dump_spike(
        self,
        step: int,
        gnorm: float,
        batch,
        model: nn.Module,
        opt: torch.optim.Optimizer | None = None,
    ):
        path = self.spike_dir / f"spike_{step:06d}.pt"
        # Capture per-trainable AdamW state (m, v, step) — diagnoses
        # "did the spike come from a huge raw gradient or from poisoned
        # second-moment running average?" (audit #7).
        opt_state: dict[str, dict] = {}
        if opt is not None:
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p in opt.state:
                    s = opt.state[p]
                    opt_state[n] = {
                        k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in s.items()
                    }
        torch.save(
            {
                "step": step,
                "gnorm": gnorm,
                "batch_inputs": batch.inputs.detach().cpu(),
                "batch_targets": batch.targets.detach().cpu(),
                "batch_mask": batch.mask.detach().cpu(),
                "batch_length": batch.length,
                "trainable": {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters() if p.requires_grad
                },
                "grad": {
                    n: p.grad.detach().cpu()
                    for n, p in model.named_parameters()
                    if p.requires_grad and p.grad is not None
                },
                "opt_state": opt_state,
                "grad_history": list(self.grad_history),
            },
            path,
        )

    def _maybe_save_best(
        self, model: nn.Module, step: int,
        in_mean: float, ood_mean: float, eval_out: dict,
    ):
        candidates: dict[str, float] = {}
        for L in (20, 30, 60):
            if L in eval_out:
                candidates[f"best_L{L}"] = float(eval_out[L])
        if any(L >= 30 for L in eval_out):
            candidates["best_avg_ood"] = ood_mean
        for key, val in candidates.items():
            prev = self.best_metrics.get(key, float("inf"))
            if val < prev:
                self.best_metrics[key] = val
                torch.save(
                    {
                        "trainable": {
                            n: p.detach().cpu()
                            for n, p in model.named_parameters() if p.requires_grad
                        },
                        "step": step,
                        "metric_name": key,
                        "metric_value": val,
                    },
                    self.out_dir / f"{key}.pt",
                )

    def _log(self, entry: dict):
        self.instr_fh.write(json.dumps(entry) + "\n")
        self.instr_fh.flush()


# ---------------------------------------------------------------------------

def _batch_to_device(batch, device):
    from .task import TaskBatch
    return TaskBatch(
        inputs=batch.inputs.to(device),
        targets=batch.targets.to(device),
        mask=batch.mask.to(device),
        length=batch.length,
    )


if __name__ == "__main__":
    # Smoke: verify module groups match a real Model.
    import torch
    from .adapter import FiLMAdapter
    from .backbone import IdentityBackbone, InputStatsMatcher
    from .model import Model

    H = 512
    stats = InputStatsMatcher(torch.zeros(H), torch.ones(H))
    bb = IdentityBackbone(H)
    adapter = FiLMAdapter(H, bottleneck=128, cond_dim=20)
    m = Model(
        backbone=bb, hidden_dim=H,
        stats_matcher=stats, adapter=adapter,
    )

    # Every trainable param name should match exactly one group (or be warned)
    matched = {k: [] for k in MODULE_GROUPS}
    unmatched = []
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        hits = [k for k, v in MODULE_GROUPS.items() if _param_in_group(name, v)]
        if len(hits) == 1:
            matched[hits[0]].append(name)
        elif len(hits) == 0:
            unmatched.append(name)
        else:
            print(f"WARN: {name} matched multiple groups: {hits}")

    for k, names in matched.items():
        print(f"{k:15s}: {len(names)} params")
    if unmatched:
        print(f"UNMATCHED: {unmatched}")
    else:
        print("All trainable params matched a group.")

    # Basic grad-norm call
    x = torch.randn(2, 10, 10)
    y = torch.randint(0, 2, (2, 10, 8)).float()
    mask = torch.ones(2, 10)
    from .task import TaskBatch
    batch = TaskBatch(inputs=x, targets=y, mask=mask, length=5)
    loss, _ = m(batch)
    loss.backward()
    print("per-module grad norms:", per_module_grad_norms(m))
    print("all_grads_finite:", all_grads_finite(m))
