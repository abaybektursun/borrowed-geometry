"""SCALEREGIME Wave Runner CLI (`python3 -m studies.scaleregime.run_model ...`).

Fast, crash-safe, incremental-flushing evaluation runner for Instruments I1, I2, and I4
across Dense, MoE, MoE+Shared, and Parallel Dense+MoE architectures (transformers 5.22.x),
plus zero-download synthetic CPU smoke targets (`synthetic_dense`, `synthetic_moe`,
`synthetic_parallel`).

Key invariants:
  - Model weights loaded in bfloat16 on CUDA; all residual/hook/loss arithmetic in fp32.
  - Memory-safe SVD caching (`MemorySafeHookController`) so 64-layer 32B/31B models never
    OOM during `svd_within` on 96GB GPUs.
  - Real per-arm samples (`samples/<arm>.jsonl`) extracted via `lib/data.py` in O(1) memory
    and validated with strict '\\n'-only JSONL parsing via `lib/gates.py`.
  - Atomic incremental flush of `metrics.json`, `controls.json`, and `progress.json` after
    every single arm.
  - Final `verdict.json` computed strictly from `lib/gates.py` (`PASS` or `VOID`).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata, t as student_t

from studies.scaleregime.lib.data import (
    compute_bpb,
    load_lm_windows,
    sample_record_from_logits,
    write_samples_jsonl,
)
from studies.scaleregime.lib.gates import (
    GateResult,
    compute_verdict,
    gate_ident,
    gate_ortho,
    gate_pos_i1,
    gate_pos_i2,
    gate_preflight,
    gate_samples,
)
from studies.scaleregime.lib.hooks import (
    InterventionConfig,
    LayerTarget,
    ScaleRegimeHookController,
    find_mlp_layers,
)
from studies.scaleregime.lib.orth import FastOrthogonalTransform
from studies.scaleregime.lib.probes import (
    DEFAULT_SUITE_NAMES,
    build_i2_suites,
    fit_i2_probes,
    make_synthetic_i2_probe_problem,
)
from studies.scaleregime.lib.stats import (
    paired_bootstrap_ci,
    sha256_seed,
    theoretical_gauss_eta,
)

SYNTHETIC_MODELS = frozenset({"synthetic_dense", "synthetic_moe", "synthetic_parallel"})
DEFAULT_MANIFEST_LM = Path(__file__).resolve().parent / "manifests" / "lm_windows_v1.json"
DEFAULT_MANIFEST_I2 = Path(__file__).resolve().parent / "manifests" / "i2_suites_v1.json"


# ---------------------------------------------------------------------------
# Atomic JSON & Telemetry Helpers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp_path, path)


def _vram_peak_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
    return 0.0


def _reset_vram_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _get_available_cpu_ram_bytes() -> int | None:
    """Return available host RAM in bytes on Linux/macOS, or None if unavailable."""
    try:
        if Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Memory-Safe Hook Controller (prevents 32B / 31B SVD OOM without editing lib/hooks.py)
# ---------------------------------------------------------------------------


class MemorySafeHookController(ScaleRegimeHookController):
    """Subclass of ScaleRegimeHookController that bounds GPU VRAM for `svd_within`.

    On large models (e.g., Qwen3-32B: 64 layers x [5120, 25600] = 33.5 GB fp32 V_h),
    caching all layers' SVD factors simultaneously on GPU would OOM a 96GB card.
    Instead:
      - If total SVD footprint <= 2.0 GiB, keep cached directly on `device`.
      - Else if host RAM has >= total_svd_bytes + 12 GiB headroom, compute SVD once on
        GPU per layer (chunked over experts for MoE), cache fp32 `(s, vh)` on CPU RAM,
        and stage only ONE layer at a time on GPU.
      - Else compute SVD lazily on GPU for the active layer and discard immediately.
    """

    def __init__(
        self,
        model: nn.Module,
        config: InterventionConfig,
        gpu_cache_budget_bytes: int = 2 * (1024**3),
    ) -> None:
        super().__init__(model, config)
        self._gpu_cache_budget_bytes = int(gpu_cache_budget_bytes)
        self._svd_cpu_dense: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._svd_cpu_moe: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._active_gpu_svd_key: tuple[Any, ...] | None = None
        self._active_gpu_svd_val: tuple[torch.Tensor, torch.Tensor] | None = None
        self._svd_strategy = self._plan_svd_strategy()

    def _estimate_svd_bytes(self) -> int:
        total = 0
        for t in self.targets:
            if t.layer_idx not in self._active_layer_set:
                continue
            if t.dense_mlp is not None and t.d_dense is not None and self.config.branch in ("dense", "both"):
                r = min(t.d_model, t.d_dense)
                total += 4 * (r + r * t.d_dense)
            if (
                t.experts is not None
                and t.num_experts is not None
                and t.d_exp is not None
                and self.config.branch in ("moe", "both")
            ):
                r = min(t.d_model, t.d_exp)
                total += 4 * t.num_experts * (r + r * t.d_exp)
            if (
                t.shared_expert is not None
                and t.d_dense is not None
                and self.config.shared_expert_mode == "include_shared"
            ):
                r = min(t.d_model, t.d_dense)
                total += 4 * (r + r * t.d_dense)
        return total

    def _plan_svd_strategy(self) -> str:
        est = self._estimate_svd_bytes()
        if est <= self._gpu_cache_budget_bytes:
            return "gpu_cache"
        avail_ram = _get_available_cpu_ram_bytes()
        headroom = 12 * (1024**3)
        if avail_ram is not None and avail_ram > est + headroom:
            return "cpu_offload"
        return "streaming"

    def _stage_on_device(
        self, key: tuple[Any, ...], pair_cpu: tuple[torch.Tensor, torch.Tensor], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._active_gpu_svd_key == key and self._active_gpu_svd_val is not None:
            if self._active_gpu_svd_val[0].device == device:
                return self._active_gpu_svd_val
        self._active_gpu_svd_val = None
        self._active_gpu_svd_key = None
        staged = (pair_cpu[0].to(device, non_blocking=False), pair_cpu[1].to(device, non_blocking=False))
        self._active_gpu_svd_key = key
        self._active_gpu_svd_val = staged
        return staged

    def _get_dense_svd(
        self, layer_idx: int, tag: str, mlp: nn.Module, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._svd_strategy == "gpu_cache" or device.type != "cuda":
            return super()._get_dense_svd(layer_idx, tag, mlp, device)

        key = (layer_idx, tag)
        if self._svd_strategy == "cpu_offload":
            cached_cpu = self._svd_cpu_dense.get(key)
            if cached_cpu is None:
                self._active_gpu_svd_val = None
                self._active_gpu_svd_key = None
                w = mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
                _, s, vh = torch.linalg.svd(w, full_matrices=False)
                del w
                cached_cpu = (s.cpu(), vh.cpu())
                self._svd_cpu_dense[key] = cached_cpu
                self._active_gpu_svd_key = ("dense", layer_idx, tag)
                self._active_gpu_svd_val = (s, vh)
                return s, vh
            return self._stage_on_device(("dense", layer_idx, tag), cached_cpu, device)

        # Streaming: compute on GPU and hold only the active layer.
        self._active_gpu_svd_val = None
        self._active_gpu_svd_key = None
        w = mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
        _, s, vh = torch.linalg.svd(w, full_matrices=False)
        del w
        self._active_gpu_svd_key = ("dense", layer_idx, tag)
        self._active_gpu_svd_val = (s, vh)
        return s, vh

    def _compute_moe_svd_chunked(
        self, experts: nn.Module, device: torch.device, chunk_size: int = 32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_experts = int(experts.down_proj.shape[0])
        s_chunks: list[torch.Tensor] = []
        vh_chunks: list[torch.Tensor] = []
        for start in range(0, num_experts, chunk_size):
            end = min(start + chunk_size, num_experts)
            w_c = experts.down_proj[start:end].detach().to(device=device, dtype=torch.float32)
            _, s_c, vh_c = torch.linalg.svd(w_c, full_matrices=False)
            del w_c
            s_chunks.append(s_c)
            vh_chunks.append(vh_c)
        return torch.cat(s_chunks, dim=0), torch.cat(vh_chunks, dim=0)

    def _get_moe_svd(
        self, layer_idx: int, experts: nn.Module, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._svd_strategy == "gpu_cache" or device.type != "cuda":
            cached = self._svd_moe.get(layer_idx)
            if cached is None:
                s, vh = self._compute_moe_svd_chunked(experts, device)
                cached = (s, vh)
                self._svd_moe[layer_idx] = cached
            elif cached[0].device != device:
                cached = (cached[0].to(device), cached[1].to(device))
                self._svd_moe[layer_idx] = cached
            return cached

        if self._svd_strategy == "cpu_offload":
            cached_cpu = self._svd_cpu_moe.get(layer_idx)
            if cached_cpu is None:
                self._active_gpu_svd_val = None
                self._active_gpu_svd_key = None
                s, vh = self._compute_moe_svd_chunked(experts, device)
                cached_cpu = (s.cpu(), vh.cpu())
                self._svd_cpu_moe[layer_idx] = cached_cpu
                self._active_gpu_svd_key = ("moe", layer_idx)
                self._active_gpu_svd_val = (s, vh)
                return s, vh
            return self._stage_on_device(("moe", layer_idx), cached_cpu, device)

        self._active_gpu_svd_val = None
        self._active_gpu_svd_key = None
        s, vh = self._compute_moe_svd_chunked(experts, device)
        self._active_gpu_svd_key = ("moe", layer_idx)
        self._active_gpu_svd_val = (s, vh)
        return s, vh

    def clear_caches(self) -> None:
        self._transforms.clear()
        self._down_norms_dense.clear()
        self._down_norms_moe.clear()
        self._svd_dense.clear()
        self._svd_moe.clear()
        self._svd_cpu_dense.clear()
        self._svd_cpu_moe.clear()
        self._bulk_maps.clear()
        self._active_gpu_svd_key = None
        self._active_gpu_svd_val = None


# ---------------------------------------------------------------------------
# Synthetic Models & Tokenizer (Zero-Download Laptop CPU Smoke Tests)
# ---------------------------------------------------------------------------


class _SyntheticTokenizer:
    """Deterministic toy tokenizer over a 64-token vocabulary for CPU smoke tests."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 0
        self.pad_token_id = 1
        self.is_fast = False
        self._tokens = [
            "<BOS>",
            "<PAD>",
            " A",
            "A",
            " the",
            " of",
            " and",
            " to",
            " in",
            " is",
            " that",
            " for",
            " with",
            " on",
            " as",
            " by",
        ] + [f" w{i}" for i in range(16, vocab_size)]
        self._str_to_id = {tok: idx for idx, tok in enumerate(self._tokens)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._str_to_id:
            return [self._str_to_id[text]]
        ids = [self.bos_token_id] if add_special_tokens else []
        for ch_idx, word in enumerate(text.split()):
            h = sha256_seed("synth_tok", word, ch_idx % 7)
            ids.append(2 + (h % (self.vocab_size - 2)))
        return ids if ids else [2, 3]

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        parts: list[str] = []
        for tid in token_ids:
            i = int(tid)
            if skip_special_tokens and i in (self.bos_token_id, self.pad_token_id):
                continue
            parts.append(self._tokens[i] if 0 <= i < len(self._tokens) else f"<tok_{i}>")
        return "".join(parts)


class _SynthRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class _SynthDenseMLP(nn.Module):
    def __init__(self, d: int, d_act: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_act, bias=False)
        self.up_proj = nn.Linear(d, d_act, bias=False)
        self.down_proj = nn.Linear(d_act, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _SynthMoeExperts(nn.Module):
    def __init__(self, num_experts: int, d: int, d_exp: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * d_exp, d))
        self.down_proj = nn.Parameter(torch.empty(num_experts, d, d_exp))
        self.act_fn = nn.SiLU()
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.down_proj, mean=0.0, std=1.0 / math.sqrt(d_exp))

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in expert_hit:
            e = int(e_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            gate, up = F.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            contrib = F.linear(h, self.down_proj[e]) * top_k_weights[token_idx, top_k_pos, None]
            out.index_add_(0, token_idx, contrib.to(out.dtype))
        return out


class _SynthRouter(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.proj = nn.Linear(d, num_experts, bias=False)

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(x_flat)
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(x_flat.dtype), indices


class _SynthMoeBlock(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int, d_exp: int, d_shared: int | None = None) -> None:
        super().__init__()
        self.gate = _SynthRouter(d, num_experts, top_k)
        self.experts = _SynthMoeExperts(num_experts, d, d_exp)
        self.shared_expert = _SynthDenseMLP(d, d_shared) if d_shared is not None else None
        self.shared_expert_gate = nn.Linear(d, 1, bias=False) if d_shared is not None else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, weights, indices = self.gate(flat)
        out = self.experts(flat, indices, weights)
        if self.shared_expert is not None and self.shared_expert_gate is not None:
            s_out = 0.35 * torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
            out = out + s_out
        return out.reshape(b, t, d)


class _SynthDenseLayer(nn.Module):
    def __init__(self, d: int, d_act: int) -> None:
        super().__init__()
        self.pre_norm = _SynthRMSNorm(d)
        self.mlp = _SynthDenseMLP(d, d_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 2.5 * self.mlp(self.pre_norm(x))


class _SynthMoeLayer(nn.Module):
    def __init__(self, d: int, num_experts: int, top_k: int, d_exp: int, d_shared: int | None = None) -> None:
        super().__init__()
        self.pre_norm = _SynthRMSNorm(d)
        self.mlp = _SynthMoeBlock(d, num_experts, top_k, d_exp, d_shared=d_shared)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 2.5 * self.mlp(self.pre_norm(x))


class _SynthParallelLayer(nn.Module):
    def __init__(self, d: int, d_dense: int, num_experts: int, top_k: int, d_exp: int) -> None:
        super().__init__()
        self.enable_moe_block = True
        self.pre_feedforward_layernorm = _SynthRMSNorm(d)
        self.mlp = _SynthDenseMLP(d, d_dense)
        self.post_feedforward_layernorm_1 = _SynthRMSNorm(d)
        self.router = _SynthRouter(d, num_experts, top_k)
        self.pre_feedforward_layernorm_2 = _SynthRMSNorm(d)
        self.experts = _SynthMoeExperts(num_experts, d, d_exp)
        self.post_feedforward_layernorm_2 = _SynthRMSNorm(d)
        self.post_feedforward_layernorm = _SynthRMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(x)))
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        h2 = self.experts(self.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights).reshape(
            residual.shape
        )
        h2 = self.post_feedforward_layernorm_2(h2)
        return residual + 2.0 * self.post_feedforward_layernorm(h1 + h2)


class _SynthCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: list[nn.Module], nest_language_model: bool) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        backbone = nn.Module()
        backbone.layers = nn.ModuleList(layers)
        backbone.norm = _SynthRMSNorm(d)
        if nest_language_model:
            wrapper = nn.Module()
            wrapper.language_model = backbone
            self.model = wrapper
        else:
            self.model = backbone
        self._backbone = backbone
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self._backbone.layers:
            x = layer(x)
        return self.lm_head(self._backbone.norm(x))


def _build_synthetic_windows(
    tokenizer: _SyntheticTokenizer, n_windows: int, seq_len: int, split: str
) -> dict[str, Any]:
    """Build deterministic toy LM windows strictly for `synthetic_*` CPU smoke tests."""
    # Use small seq_len cap for fast laptop CPU smoke if user did not shrink it.
    eff_seq_len = min(seq_len, 32)
    rng = np.random.default_rng(sha256_seed("synth_windows", split, n_windows, eff_seq_len))
    windows: list[dict[str, Any]] = []
    total_scored = 0
    total_bytes = 0
    for wid in range(n_windows):
        # Structured repeating-motif + noise sequences so tiny MLP learns strong next-token signal.
        motif_len = 6
        motif = rng.integers(2, 24, size=motif_len, dtype=np.int64)
        ids = [tokenizer.bos_token_id]
        for pos in range(eff_seq_len - 1):
            if rng.random() < 0.80:
                tok = int(motif[pos % motif_len])
            else:
                tok = int(rng.integers(2, tokenizer.vocab_size))
            ids.append(tok)
        scored_ids = ids[1:]
        scored_text = tokenizer.decode(scored_ids, skip_special_tokens=True)
        n_bytes = max(1, len(scored_text.encode("utf-8")))
        total_scored += len(scored_ids)
        total_bytes += n_bytes
        windows.append(
            {
                "window_id": wid,
                "raw_text": scored_text,
                "input_ids": ids,
                "has_bos": True,
                "n_tokens": len(ids),
                "n_scored_tokens": len(scored_ids),
                "n_utf8_bytes": n_bytes,
                "scored_text": scored_text,
            }
        )
    return {
        "split": split,
        "hf_split": f"synthetic_{split}",
        "source": "synthetic_smoke",
        "repo": "synthetic",
        "config": "synthetic",
        "n_windows": len(windows),
        "seq_len": eff_seq_len,
        "manifest_sha256": f"synthetic_{sha256_seed('synth_manifest', split, n_windows, eff_seq_len):08x}",
        "loaded_from_manifest": False,
        "windows": windows,
        "total_scored_tokens": total_scored,
        "total_utf8_bytes": total_bytes,
        "mean_bytes_per_token": total_bytes / float(max(1, total_scored)),
    }


def _build_synthetic_model(
    model_name: str,
    check_shared_rs: bool,
    windows_data: dict[str, Any],
) -> tuple[nn.Module, _SyntheticTokenizer, dict[str, Any]]:
    vocab = 64
    d = 32
    n_layers = 6  # >= 5 so post_se (layers 4..L-1) and 3 depth bands all exercise cleanly!
    tokenizer = _SyntheticTokenizer(vocab_size=vocab)

    if model_name == "synthetic_dense":
        layers = [_SynthDenseLayer(d=d, d_act=64) for _ in range(n_layers)]
        model = _SynthCausalLM(vocab, d, layers, nest_language_model=False)
        arch = "SyntheticDenseLM"
    elif model_name == "synthetic_moe":
        d_shared = 32 if check_shared_rs else None
        layers = [_SynthMoeLayer(d=d, num_experts=4, top_k=2, d_exp=32, d_shared=d_shared) for _ in range(n_layers)]
        model = _SynthCausalLM(vocab, d, layers, nest_language_model=bool(d_shared))
        arch = "SyntheticMoeSharedLM" if d_shared else "SyntheticMoeLM"
    elif model_name == "synthetic_parallel":
        layers = [_SynthParallelLayer(d=d, d_dense=48, num_experts=4, top_k=2, d_exp=32) for _ in range(n_layers)]
        model = _SynthCausalLM(vocab, d, layers, nest_language_model=True)
        arch = "SyntheticParallelDenseMoeLM"
    else:
        raise ValueError(f"Unknown synthetic model: {model_name}")

    torch.manual_seed(sha256_seed("synth_init", model_name, int(check_shared_rs)))
    for name, p in model.named_parameters():
        if "norm" in name and "weight" in name:
            nn.init.ones_(p)
        elif p.ndim >= 2:
            nn.init.normal_(p, mean=0.0, std=0.6 / math.sqrt(p.shape[-1]))

    # Brief deterministic fit (~0.2s on CPU) on the synthetic smoke windows so MLPs carry
    # real predictive signal (NLL_0 ~ 1.0-2.0 and positive dNLL across all ablation arms).
    train_ids = torch.tensor(
        [w["input_ids"] for w in windows_data["windows"]],
        dtype=torch.long,
    )
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=0.0)
    targets = train_ids[:, 1:]
    for _ in range(45):
        opt.zero_grad()
        logits = model(train_ids)[:, :-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        opt.step()
    model.eval()

    meta = {
        "architecture": arch,
        "is_synthetic": True,
        "dtype": "float32",
        "vocab_size": vocab,
        "n_layers": n_layers,
        "d_model": d,
    }
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Real Hugging Face Model Loader (transformers 5.22.1)
# ---------------------------------------------------------------------------


def _load_hf_model_and_tokenizer(
    model_id: str,
    revision: str | None,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    config_kwargs: dict[str, Any] = {}
    if revision:
        config_kwargs["revision"] = revision

    config = AutoConfig.from_pretrained(model_id, **config_kwargs)
    if not getattr(config, "architectures", None):
        raise ValueError(f"Config for {model_id} does not declare config.architectures")
    arch_name = str(config.architectures[0])
    if not hasattr(transformers, arch_name):
        raise ValueError(
            f"transformers {transformers.__version__} has no class '{arch_name}' for {model_id}"
        )
    model_cls = getattr(transformers, arch_name)

    tokenizer = AutoTokenizer.from_pretrained(model_id, **config_kwargs)

    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    common_kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        **config_kwargs,
    }
    if device.type == "cuda":
        common_kwargs["device_map"] = {"": device.index or 0}

    try:
        model = model_cls.from_pretrained(model_id, dtype=load_dtype, **common_kwargs)
    except TypeError:
        model = model_cls.from_pretrained(model_id, torch_dtype=load_dtype, **common_kwargs)

    if device.type != "cuda":
        model.to(device)
    model.eval()

    meta = {
        "architecture": arch_name,
        "transformers_version": str(transformers.__version__),
        "is_synthetic": False,
        "dtype": str(load_dtype),
        "revision": revision,
        "model_type": str(getattr(config, "model_type", "")),
    }
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Fast Vectorized Arm Evaluation & O(1)-Memory Sample Collection
# ---------------------------------------------------------------------------


def _extract_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0 and isinstance(outputs[0], torch.Tensor):
        return outputs[0]
    raise TypeError(f"Could not extract logits tensor from model output of type {type(outputs).__name__}")


def _build_gate_compatible_samples(
    cand_low: dict[str, Any],
    cand_high: dict[str, Any],
    tokenizer: Any,
    arm_name: str,
) -> list[dict[str, Any]]:
    """Build exact 2-sample list using `lib/data.py` and enrich with `lib/gates.py` schema."""
    out_records: list[dict[str, Any]] = []
    for bucket, expected_type, cand in (
        ("low_loss", "low_loss_correct", cand_low),
        ("high_loss", "high_loss_wrong", cand_high),
    ):
        ids_full: list[int] = cand["input_ids"]
        t_orig: int = int(cand["pos"])
        row_logits: np.ndarray = cand["row_logits"]  # [V] fp32
        vocab = int(row_logits.shape[0])

        # Slice at most 96 tokens of trailing prefix so memory stays < 100 MB even at V=262k,
        # while decoding far more than prompt_max_chars=240.
        start = max(0, t_orig - 95)
        ids_slice = ids_full[start : t_orig + 2]
        local_t = t_orig - start
        seq_slice = len(ids_slice)

        logits_slice = np.zeros((1, seq_slice, vocab), dtype=np.float32)
        logits_slice[0, local_t] = row_logits
        ids_arr = np.asarray([ids_slice], dtype=np.int64)
        mask_arr = np.zeros((1, seq_slice), dtype=np.int64)
        mask_arr[0, local_t] = 1
        mask_arr[0, local_t + 1] = 1

        recs = sample_record_from_logits(
            logits=logits_slice,
            input_ids=ids_arr,
            tokenizer=tokenizer,
            arm=arm_name,
            window_ids=[int(cand["window_id"])],
            attention_mask=mask_arr,
            prompt_max_chars=240,
            include_choice_probs=True,
        )
        # Pick the matching record (0 for low_loss, 1 for high_loss; with 1 masked pos both point to it).
        rec = dict(recs[0] if bucket == "low_loss" else recs[1])
        rec["sample_type"] = expected_type
        rec["position"] = t_orig
        # Add lib/gates.py G_SAMPLES required keys alongside lib/data.py keys.
        prompt_str = rec.get("prompt_text", "")
        if not prompt_str:
            prompt_str = f"<BOS:pos={t_orig}>"
            rec["prompt_text"] = prompt_str
        rec["prompt"] = prompt_str
        rec["gold_token"] = rec["gold_token_str"]
        rec["top_token"] = rec["top_token_str"]
        rec["nll"] = rec["nll_nats"]
        rec["bucket"] = bucket
        out_records.append(rec)
    return out_records


@torch.inference_mode()
def evaluate_arm(
    model: nn.Module,
    tokenizer: Any,
    windows: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
    arm_name: str,
    config: InterventionConfig | None,
    record_per_token_nll: bool = False,
    verify_ortho: bool = False,
    samples_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one complete evaluation arm over all windows in fp32 loss arithmetic."""
    t0 = time.perf_counter()
    _reset_vram_peak(device)

    controller: MemorySafeHookController | None = None
    if config is not None:
        controller = MemorySafeHookController(model, config)
        controller.attach()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    pad_id = int(pad_id)

    n_win = len(windows)
    win_total_nll = np.zeros(n_win, dtype=np.float64)
    win_scored_tokens = np.zeros(n_win, dtype=np.int64)
    win_utf8_bytes = np.zeros(n_win, dtype=np.int64)
    win_mean_nll = np.zeros(n_win, dtype=np.float64)

    # Global best low-loss/correct & worst high-loss/wrong trackers (O(V) memory only).
    best_correct: tuple[float, dict[str, Any]] | None = None
    best_any_low: tuple[float, dict[str, Any]] | None = None
    worst_wrong: tuple[float, dict[str, Any]] | None = None
    worst_any_high: tuple[float, dict[str, Any]] | None = None

    # Optional per-token NLL at non-BOS scored positions (pos=1..T-2) for H_ROUTING_ENTROPY.
    non_bos_scored_nlls: list[np.ndarray] = []
    # Keep per-batch boolean masks of aligned non-BOS positions (pos=1..T-2 within hooks' pos=1..T-1).
    non_bos_valid_masks: list[np.ndarray] = []

    try:
        for start in range(0, n_win, batch_size):
            batch_wins = windows[start : start + batch_size]
            bsz = len(batch_wins)
            max_len = max(len(w["input_ids"]) for w in batch_wins)

            batch_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            batch_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for bi, w in enumerate(batch_wins):
                ids = w["input_ids"]
                L_i = len(ids)
                batch_ids[bi, :L_i] = torch.tensor(ids, dtype=torch.long, device=device)
                batch_mask[bi, :L_i] = 1

            if controller is not None:
                controller.set_seq_len(max_len)

            outputs = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False)
            logits = _extract_logits(outputs)
            shift_logits = logits[:, :-1, :].float()  # [B, T-1, V]
            shift_labels = batch_ids[:, 1:]  # [B, T-1]
            shift_valid = (batch_mask[:, :-1] == 1) & (batch_mask[:, 1:] == 1)  # [B, T-1]

            bsz_v, t_m1, vocab = shift_logits.shape
            nll_tok = F.cross_entropy(
                shift_logits.reshape(-1, vocab),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(bsz_v, t_m1)

            if not bool(torch.isfinite(nll_tok[shift_valid]).all().item()):
                raise ValueError(f"Non-finite NLL encountered in arm '{arm_name}'")

            top_ids = torch.argmax(shift_logits, dim=-1)  # [B, T-1]
            is_correct = top_ids == shift_labels

            nll_masked = torch.where(shift_valid, nll_tok, torch.zeros_like(nll_tok))
            win_sums = nll_masked.sum(dim=-1).cpu().numpy()
            win_counts = shift_valid.sum(dim=-1).cpu().numpy()

            for bi, w in enumerate(batch_wins):
                g_idx = start + bi
                w_sum = float(win_sums[bi])
                w_cnt = int(win_counts[bi])
                if w_cnt <= 0:
                    raise ValueError(f"Window {w['window_id']} has 0 valid scored tokens")
                win_total_nll[g_idx] = w_sum
                win_scored_tokens[g_idx] = w_cnt
                win_utf8_bytes[g_idx] = int(w["n_utf8_bytes"])
                win_mean_nll[g_idx] = w_sum / float(w_cnt)

            # Track per-token non-BOS scored NLLs (positions t=1..T-2 inside [0..T-2]).
            if record_per_token_nll and t_m1 >= 2:
                # hooks.py records non_bos positions 1..T-1 (length T-1 per item).
                # Scored non-BOS positions are 1..T-2 (the first T-2 of those T-1 slots).
                valid_nb_scored = shift_valid[:, 1:]  # [B, T-2]
                non_bos_scored_nlls.append(nll_tok[:, 1:][valid_nb_scored].detach().cpu().numpy().astype(np.float32))
                # Full mask over hooks' [B, T-1] non_bos slots (last slot T-1 has no next token -> False).
                hook_mask = np.zeros((bsz_v, max_len - 1), dtype=bool)
                hook_mask[:, :-1] = valid_nb_scored.detach().cpu().numpy()
                non_bos_valid_masks.append(hook_mask.reshape(-1))

            # Update sample candidates in vectorized fp32 (materialize ONLY winning 1D [V] row).
            inf_pos = torch.full_like(nll_tok, float("inf"))
            inf_neg = torch.full_like(nll_tok, float("-inf"))

            def _pick_min(score_tensor: torch.Tensor) -> tuple[float, int, int] | None:
                flat = score_tensor.reshape(-1)
                val_t, idx_t = torch.min(flat, dim=0)
                val = float(val_t.item())
                if not math.isfinite(val):
                    return None
                idx = int(idx_t.item())
                return val, idx // t_m1, idx % t_m1

            def _pick_max(score_tensor: torch.Tensor) -> tuple[float, int, int] | None:
                flat = score_tensor.reshape(-1)
                val_t, idx_t = torch.max(flat, dim=0)
                val = float(val_t.item())
                if not math.isfinite(val):
                    return None
                idx = int(idx_t.item())
                return val, idx // t_m1, idx % t_m1

            def _make_cand(bi: int, ti: int) -> dict[str, Any]:
                w = batch_wins[bi]
                return {
                    "window_id": int(w["window_id"]),
                    "pos": int(ti),
                    "input_ids": list(w["input_ids"]),
                    "row_logits": shift_logits[bi, ti].detach().cpu().numpy().astype(np.float32, copy=True),
                }

            cand_al = _pick_min(torch.where(shift_valid, nll_tok, inf_pos))
            if cand_al is not None and (best_any_low is None or cand_al[0] < best_any_low[0]):
                best_any_low = (cand_al[0], _make_cand(cand_al[1], cand_al[2]))

            cand_ah = _pick_max(torch.where(shift_valid, nll_tok, inf_neg))
            if cand_ah is not None and (worst_any_high is None or cand_ah[0] > worst_any_high[0]):
                worst_any_high = (cand_ah[0], _make_cand(cand_ah[1], cand_ah[2]))

            cand_c = _pick_min(torch.where(shift_valid & is_correct, nll_tok, inf_pos))
            if cand_c is not None and (best_correct is None or cand_c[0] < best_correct[0]):
                best_correct = (cand_c[0], _make_cand(cand_c[1], cand_c[2]))

            cand_w = _pick_max(torch.where(shift_valid & (~is_correct), nll_tok, inf_neg))
            if cand_w is not None and (worst_wrong is None or cand_w[0] > worst_wrong[0]):
                worst_wrong = (cand_w[0], _make_cand(cand_w[1], cand_w[2]))

            del outputs, logits, shift_logits, nll_tok

        ortho_check: dict[str, Any] | None = None
        if controller is not None and verify_ortho:
            ortho_check = controller.verify_all_transforms(tol=1e-5, raise_on_fail=False)

        stats_out: dict[str, Any] | None = None
        static_outliers: dict[str, dict[int, torch.Tensor]] = {}
        if controller is not None and config is not None and config.collect_stats:
            stats_out = controller.finalize_stats()
            # Extract static top-16 outliers per available branch before releasing controller.
            has_dense = any((t.layer_idx, "dense") in controller.stats for t in controller.targets)
            has_moe = any((t.layer_idx, "moe") in controller.stats for t in controller.targets)
            if has_dense:
                try:
                    static_outliers["dense"] = controller.get_static_outlier_indices(m=16, branch="dense")
                except RuntimeError:
                    pass
            if has_moe:
                try:
                    static_outliers["moe"] = controller.get_static_outlier_indices(m=16, branch="moe")
                except RuntimeError:
                    pass
    finally:
        if controller is not None:
            controller.remove()
            controller.clear_caches()
        if config is not None and config.mode in ("svd_within", "rot_within", "rot_across"):
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_nll = float(win_total_nll.sum())
    total_tokens = int(win_scored_tokens.sum())
    total_bytes = int(win_utf8_bytes.sum())
    nll_per_token = total_nll / float(total_tokens)
    bpb = compute_bpb(total_nll, total_bytes)

    chosen_low = best_correct[1] if best_correct is not None else best_any_low[1]  # type: ignore[index]
    chosen_high = worst_wrong[1] if worst_wrong is not None else worst_any_high[1]  # type: ignore[index]
    sample_records = _build_gate_compatible_samples(chosen_low, chosen_high, tokenizer, arm_name)
    sample_path: str | None = None
    if samples_dir is not None:
        sp = write_samples_jsonl(samples_dir / f"{arm_name}.jsonl", sample_records, append=False)
        sample_path = str(sp)

    elapsed = time.perf_counter() - t0
    vram_peak = _vram_peak_gb(device)

    result: dict[str, Any] = {
        "arm": arm_name,
        "nll_nats": float(nll_per_token),
        "bpb": float(bpb),
        "total_nll_nats": float(total_nll),
        "total_scored_tokens": total_tokens,
        "total_utf8_bytes": total_bytes,
        "n_windows": n_win,
        "elapsed_sec": float(elapsed),
        "vram_peak_gb": float(vram_peak),
        "sample_path": sample_path,
        # Private runtime arrays (stripped before JSON dump)
        "_win_mean_nll": win_mean_nll,
        "_win_total_nll": win_total_nll,
        "_win_scored_tokens": win_scored_tokens,
        "_win_utf8_bytes": win_utf8_bytes,
        "_static_outliers": static_outliers,
    }
    if ortho_check is not None:
        result["ortho_check"] = {
            "n_transforms": ortho_check["n_transforms"],
            "max_rel_err": ortho_check["max_rel_err"],
            "passed": ortho_check["passed"],
        }
    if stats_out is not None:
        result["stats_summary"] = stats_out["summary"]
        # Store compact per-layer stats (strip giant per_token_h_route from JSON, keep privately).
        per_layer_clean: dict[str, dict[str, Any]] = {}
        per_layer_h_route: list[np.ndarray] = []
        for lk, lv in stats_out["per_layer"].items():
            lv_copy = dict(lv)
            if "per_token_h_route" in lv_copy:
                per_layer_h_route.append(np.asarray(lv_copy.pop("per_token_h_route"), dtype=np.float32))
            per_layer_clean[lk] = lv_copy
        result["stats_per_layer"] = per_layer_clean
        if per_layer_h_route:
            # Mean H_route(t) across all MoE layers.
            min_len = min(arr.shape[0] for arr in per_layer_h_route)
            stacked = np.stack([arr[:min_len] for arr in per_layer_h_route], axis=0)
            result["_mean_h_route_per_nonbos"] = stacked.mean(axis=0)
    if record_per_token_nll and non_bos_scored_nlls:
        result["_non_bos_scored_nll"] = np.concatenate(non_bos_scored_nlls, axis=0)
        result["_non_bos_valid_mask"] = np.concatenate(non_bos_valid_masks, axis=0)

    return result


# ---------------------------------------------------------------------------
# Bootstrap Contrasts & H_ROUTING_ENTROPY Partial Spearman
# ---------------------------------------------------------------------------


def _ratio_of_means(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.mean(b))
    if abs(denom) < 1e-12:
        denom = 1e-12 if denom >= 0.0 else -1e-12
    return float(np.mean(a) / denom)


def _boot_arm_delta(
    arm_res: dict[str, Any],
    base_res: dict[str, Any],
    tag: str,
    n_boot: int = 10000,
) -> dict[str, Any]:
    arm_w = arm_res["_win_mean_nll"]
    base_w = base_res["_win_mean_nll"]
    dnll_w = arm_w - base_w
    dnll_ci = paired_bootstrap_ci(
        arm_w, base_w, stat_fn=np.mean, n_boot=n_boot, seed=sha256_seed("dnll", tag)
    )
    rel_ci = paired_bootstrap_ci(
        dnll_w, base_w, stat_fn=_ratio_of_means, n_boot=n_boot, seed=sha256_seed("rel_dnll", tag)
    )
    # Exact token/byte weighted point values alongside window bootstrap CIs.
    dnll_exact = float(arm_res["nll_nats"] - base_res["nll_nats"])
    dbpb_exact = float(arm_res["bpb"] - base_res["bpb"])
    rel_exact = dnll_exact / max(float(base_res["nll_nats"]), 1e-12)
    return {
        "dnll_nats": dnll_exact,
        "dbpb": dbpb_exact,
        "rel_dnll": rel_exact,
        "dnll_window_boot": dnll_ci,
        "rel_dnll_window_boot": rel_ci,
    }


def _boot_ratio(
    num_arms: Sequence[dict[str, Any]],
    den_arms: Sequence[dict[str, Any]],
    base_res: dict[str, Any],
    tag: str,
    n_boot: int = 10000,
) -> dict[str, Any]:
    base_w = base_res["_win_mean_nll"]
    num_w = np.mean([a["_win_mean_nll"] - base_w for a in num_arms], axis=0)
    den_w = np.mean([a["_win_mean_nll"] - base_w for a in den_arms], axis=0)
    ci = paired_bootstrap_ci(
        num_w, den_w, stat_fn=_ratio_of_means, n_boot=n_boot, seed=sha256_seed("ratio", tag)
    )
    num_exact = float(np.mean([a["nll_nats"] - base_res["nll_nats"] for a in num_arms]))
    den_exact = float(np.mean([a["nll_nats"] - base_res["nll_nats"] for a in den_arms]))
    ratio_exact = num_exact / (den_exact if abs(den_exact) > 1e-12 else 1e-12)
    return {
        "point_exact": float(ratio_exact),
        "numerator_dnll_nats": num_exact,
        "denominator_dnll_nats": den_exact,
        "window_boot": ci,
    }


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, Any]:
    """Partial Spearman correlation rho(x, y | z) via OLS residualization on ranks."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr)
    x_f, y_f, z_f = x_arr[finite], y_arr[finite], z_arr[finite]
    n = int(x_f.size)
    if n < 5:
        return {"rho": None, "p_value": None, "n": n}

    rx = rankdata(x_f, method="average")
    ry = rankdata(y_f, method="average")
    rz = rankdata(z_f, method="average")

    rz_c = rz - rz.mean()
    z_var = float(np.dot(rz_c, rz_c))
    if z_var <= 1e-12:
        ex = rx - rx.mean()
        ey = ry - ry.mean()
    else:
        rx_c = rx - rx.mean()
        ry_c = ry - ry.mean()
        ex = rx_c - (float(np.dot(rx_c, rz_c)) / z_var) * rz_c
        ey = ry_c - (float(np.dot(ry_c, rz_c)) / z_var) * rz_c

    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    if denom <= 1e-12:
        return {"rho": 0.0, "p_value": 1.0, "n": n}

    r = float(np.clip(np.dot(ex, ey) / denom, -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(r) * math.sqrt((n - 3.0) / max(1.0 - r * r, 1e-30))
        pval = float(2.0 * student_t.sf(t_stat, df=n - 3))
    return {"rho": r, "p_value": pval, "n": n}


def _compute_routing_entropy_coupling(
    ident_res: dict[str, Any],
    nat_res: dict[str, Any] | None,
    rw_res: dict[str, Any] | None,
    ra_res: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compute H_ROUTING_ENTROPY per-token partial Spearman controlling for NLL_0(t)."""
    if "_mean_h_route_per_nonbos" not in ident_res or "_non_bos_scored_nll" not in ident_res:
        return None
    if "_non_bos_valid_mask" not in ident_res:
        return None
    h_all = ident_res["_mean_h_route_per_nonbos"]
    mask = ident_res["_non_bos_valid_mask"]
    n_align = min(h_all.shape[0], mask.shape[0])
    h_route = h_all[:n_align][mask[:n_align]]
    nll0 = ident_res["_non_bos_scored_nll"][: h_route.shape[0]]
    h_route = h_route[: nll0.shape[0]]

    out: dict[str, Any] = {
        "n_tokens": int(h_route.size),
        "h_route_mean": float(np.mean(h_route)) if h_route.size > 0 else None,
        "h_route_std": float(np.std(h_route)) if h_route.size > 0 else None,
    }
    if nat_res is not None and "_non_bos_scored_nll" in nat_res:
        dnll_nat = nat_res["_non_bos_scored_nll"][: h_route.shape[0]] - nll0
        out["partial_spearman_h_vs_dnll_nat_given_nll0"] = _partial_spearman(h_route, dnll_nat, nll0)

    if (
        rw_res is not None
        and ra_res is not None
        and "_non_bos_scored_nll" in rw_res
        and "_non_bos_scored_nll" in ra_res
    ):
        dnll_rw = rw_res["_non_bos_scored_nll"][: h_route.shape[0]] - nll0
        dnll_ra = ra_res["_non_bos_scored_nll"][: h_route.shape[0]] - nll0
        out["partial_spearman_h_vs_dnll_inter_diff_given_nll0"] = _partial_spearman(
            h_route, dnll_ra - dnll_rw, nll0
        )
        pos_both = (dnll_ra > 1e-6) & (dnll_rw > 1e-6)
        if int(pos_both.sum()) >= 10:
            log_bpr_inter = np.log(dnll_ra[pos_both] / dnll_rw[pos_both])
            out["partial_spearman_h_vs_log_bpr_inter_pos_given_nll0"] = _partial_spearman(
                h_route[pos_both], log_bpr_inter, nll0[pos_both]
            )
        else:
            out["partial_spearman_h_vs_log_bpr_inter_pos_given_nll0"] = {
                "rho": None,
                "p_value": None,
                "n": int(pos_both.sum()),
            }
    return out


# ---------------------------------------------------------------------------
# Instrument I2 Activation Extraction & Probing
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _extract_i2_activations_for_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    targets: list[LayerTarget],
    depth_layer_map: dict[str, int],
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract fp32 post-activation MLP vectors (mean_pool & last_token) at selected layers.

    Returns dict keyed by f"{depth_key}_{branch}" -> {"mean_pool": [N, D], "last_token": [N, D]}.
    Uses per-expert streaming accumulation so MoE extraction never materializes [B, T, E*d_exp].
    """
    layer_idx_to_keys: dict[int, list[str]] = {}
    for dkey, lidx in depth_layer_map.items():
        layer_idx_to_keys.setdefault(lidx, []).append(dkey)

    selected_targets = [t for t in targets if t.layer_idx in layer_idx_to_keys]
    n_texts = len(texts)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    pad_id = int(pad_id)
    bos_id = getattr(tokenizer, "bos_token_id", None)

    # Pre-tokenize all texts deterministically.
    encoded_list: list[list[int]] = []
    for txt in texts:
        ids = [int(x) for x in tokenizer.encode(txt, add_special_tokens=False)]
        if bos_id is not None:
            ids = [int(bos_id)] + ids[: max_seq_len - 1]
        else:
            ids = ids[:max_seq_len]
        if len(ids) < 2:
            ids = (ids + [pad_id, pad_id])[:2]
        encoded_list.append(ids)

    # Allocate output buffers on CPU in fp32.
    buffers: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for t in selected_targets:
        if t.dense_mlp is not None and t.d_dense is not None:
            buffers[(t.layer_idx, "dense")] = {
                "mean_pool": np.zeros((n_texts, t.d_dense), dtype=np.float32),
                "last_token": np.zeros((n_texts, t.d_dense), dtype=np.float32),
            }
        if t.experts is not None and t.num_experts is not None and t.d_exp is not None:
            d_tot = t.num_experts * t.d_exp
            buffers[(t.layer_idx, "moe")] = {
                "mean_pool": np.zeros((n_texts, d_tot), dtype=np.float32),
                "last_token": np.zeros((n_texts, d_tot), dtype=np.float32),
            }

    # Current batch metadata shared with read-only extraction wrappers.
    batch_ctx: dict[str, Any] = {}
    saved_fwds: list[tuple[nn.Module, Callable[..., Any]]] = []

    def _wrap_dense_extract(target: LayerTarget) -> None:
        mlp = target.dense_mlp
        assert mlp is not None
        orig = mlp.forward
        saved_fwds.append((mlp, orig))
        lidx = target.layer_idx

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            h = (mlp.act_fn(mlp.gate_proj(x_2d)) * mlp.up_proj(x_2d)).float()
            out_2d = mlp.down_proj(h.to(mlp.down_proj.weight.dtype))

            bsz_c = int(batch_ctx["bsz"])
            t_len = int(batch_ctx["t_len"])
            start_c = int(batch_ctx["start"])
            pool_mask: torch.Tensor = batch_ctx["pool_mask"]  # [B, T] bool
            last_pos: torch.Tensor = batch_ctx["last_pos"]  # [B] long

            h_3d = h.reshape(bsz_c, t_len, -1)
            counts = pool_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
            mean_v = (h_3d * pool_mask.unsqueeze(-1).float()).sum(dim=1) / counts
            last_v = h_3d[torch.arange(bsz_c, device=x.device), last_pos]
            buf = buffers[(lidx, "dense")]
            buf["mean_pool"][start_c : start_c + bsz_c] = mean_v.detach().cpu().numpy()
            buf["last_token"][start_c : start_c + bsz_c] = last_v.detach().cpu().numpy()
            return out_2d.reshape(orig_shape)

        mlp.forward = _fwd

    def _wrap_moe_extract(target: LayerTarget) -> None:
        experts = target.experts
        assert experts is not None
        orig = experts.forward
        saved_fwds.append((experts, orig))
        lidx = target.layer_idx
        num_e = int(experts.down_proj.shape[0])
        d_exp = int(experts.down_proj.shape[2])

        def _fwd(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            bsz_c = int(batch_ctx["bsz"])
            t_len = int(batch_ctx["t_len"])
            start_c = int(batch_ctx["start"])
            pool_mask_flat: torch.Tensor = batch_ctx["pool_mask"].reshape(-1)  # [B*T]
            last_pos: torch.Tensor = batch_ctx["last_pos"]  # [B]
            counts: torch.Tensor = batch_ctx["pool_mask"].sum(dim=1).clamp_min(1).float()  # [B]

            mean_buf = torch.zeros((bsz_c, num_e * d_exp), device=hidden_states.device, dtype=torch.float32)
            last_buf = torch.zeros((bsz_c, num_e * d_exp), device=hidden_states.device, dtype=torch.float32)

            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=num_e + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for e_t in expert_hit:
                e = int(e_t[0].item())
                if e == num_e:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hidden_states[token_idx]
                gate, up = F.linear(cur, experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_e = (experts.act_fn(gate) * up).float() * top_k_weights[token_idx, top_k_pos, None].float()

                b_idx = torch.div(token_idx, t_len, rounding_mode="floor")
                p_idx = token_idx % t_len
                in_pool = pool_mask_flat[token_idx]
                if bool(in_pool.any().item()):
                    b_p = b_idx[in_pool]
                    scaled = h_e[in_pool] / counts[b_p].unsqueeze(-1)
                    mean_buf[:, e * d_exp : (e + 1) * d_exp].index_add_(0, b_p, scaled)
                is_last = p_idx == last_pos[b_idx]
                if bool(is_last.any().item()):
                    b_l = b_idx[is_last]
                    last_buf[:, e * d_exp : (e + 1) * d_exp].index_add_(0, b_l, h_e[is_last])

            buf = buffers[(lidx, "moe")]
            buf["mean_pool"][start_c : start_c + bsz_c] = mean_buf.detach().cpu().numpy()
            buf["last_token"][start_c : start_c + bsz_c] = last_buf.detach().cpu().numpy()
            return orig(hidden_states, top_k_index, top_k_weights)

        experts.forward = _fwd

    for t in selected_targets:
        if (t.layer_idx, "dense") in buffers:
            _wrap_dense_extract(t)
        if (t.layer_idx, "moe") in buffers:
            _wrap_moe_extract(t)

    try:
        for start in range(0, n_texts, batch_size):
            chunk = encoded_list[start : start + batch_size]
            bsz = len(chunk)
            t_len = max(len(c) for c in chunk)
            batch_ids = torch.full((bsz, t_len), pad_id, dtype=torch.long, device=device)
            batch_mask = torch.zeros((bsz, t_len), dtype=torch.long, device=device)
            pool_mask = torch.zeros((bsz, t_len), dtype=torch.bool, device=device)
            last_pos = torch.zeros((bsz,), dtype=torch.long, device=device)
            for bi, ids in enumerate(chunk):
                L_i = len(ids)
                batch_ids[bi, :L_i] = torch.tensor(ids, dtype=torch.long, device=device)
                batch_mask[bi, :L_i] = 1
                start_pool = 1 if (bos_id is not None and L_i >= 2) else 0
                pool_mask[bi, start_pool:L_i] = True
                last_pos[bi] = L_i - 1

            batch_ctx["bsz"] = bsz
            batch_ctx["t_len"] = t_len
            batch_ctx["start"] = start
            batch_ctx["pool_mask"] = pool_mask
            batch_ctx["last_pos"] = last_pos

            _ = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False)
    finally:
        for mod, orig in reversed(saved_fwds):
            mod.forward = orig

    out: dict[str, dict[str, np.ndarray]] = {}
    for dkey, lidx in depth_layer_map.items():
        for br in ("dense", "moe"):
            if (lidx, br) in buffers:
                out[f"{dkey}_{br}"] = buffers[(lidx, br)]
    return out


def _make_i2_q_transform(d: int, tag: str) -> Callable[[Any, int], Any]:
    cache: dict[int, FastOrthogonalTransform] = {}

    def _transform(x: Any, seed: int) -> Any:
        tr = cache.get(seed)
        if tr is None:
            tr = FastOrthogonalTransform(d=d, seed=(tag, d, seed), device="cpu")
            cache[seed] = tr
        if isinstance(x, torch.Tensor):
            return tr.forward(x.float())
        return tr.forward(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()

    return _transform


def run_i2_suite(
    model: nn.Module,
    tokenizer: Any,
    targets: list[LayerTarget],
    is_synthetic: bool,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    i2_manifest_path: Path | None,
) -> tuple[dict[str, Any], GateResult]:
    """Run Instrument I2 across the 4 suites at depths 0.25, 0.50, 0.75 (mean_pool + last_token)."""
    n_layers = len(targets)
    depth_layer_map = {
        "d0.25": int(round(0.25 * (n_layers - 1))),
        "d0.50": int(round(0.50 * (n_layers - 1))),
        "d0.75": int(round(0.75 * (n_layers - 1))),
    }

    i2_results: dict[str, Any] = {
        "depth_layer_map": depth_layer_map,
        "suites": {},
    }

    if is_synthetic:
        # Synthetic smoke path ONLY: avoid network downloads when testing synthetic_* models.
        full_aurocs: list[float] = []
        shuf_aurocs: list[float] = []
        for s_idx, sname in enumerate(DEFAULT_SUITE_NAMES):
            X_tr, y_tr, X_te, y_te = make_synthetic_i2_probe_problem(
                n_train=128, n_test=128, d=64, n_signal_neurons=4, signal_strength=1.5, seed=s_idx
            )
            q_fn = _make_i2_q_transform(X_tr.shape[1], f"i2_synth_{sname}")
            res = fit_i2_probes(
                X_tr,
                y_tr,
                X_te,
                y_te,
                Q_transform=q_fn,
                ks=(1, 4, 16, 64),
                seeds=(0, 1, 2),
                n_shuffles=10,
            )
            i2_results["suites"][sname] = {"d0.50_dense": {"mean_pool": res}}
            full_aurocs.append(float(res["AUROC_full"]))
            shuf_aurocs.append(float(res["AUROC_shuf"]))
        g_i2 = gate_pos_i2(full_aurocs=full_aurocs, shuffled_aurocs=shuf_aurocs)
        i2_results["primary_gate_key"] = "d0.50_dense:mean_pool"
        return i2_results, g_i2

    mpath = i2_manifest_path if (i2_manifest_path is not None and i2_manifest_path.exists()) else None
    suites_bundle = build_i2_suites(
        n_train=256,
        n_test=256,
        manifest_path=mpath,
        save_manifest=False,
    )
    i2_results["manifest_sha256"] = suites_bundle["manifest_sha256"]
    i2_results["loaded_from_manifest"] = bool(suites_bundle["loaded_from_manifest"])

    primary_full: list[float] = []
    primary_shuf: list[float] = []
    primary_key: str | None = None

    for sname in DEFAULT_SUITE_NAMES:
        sdata = suites_bundle["suites"][sname]
        tr_acts = _extract_i2_activations_for_texts(
            model=model,
            tokenizer=tokenizer,
            texts=sdata["train_texts"],
            targets=targets,
            depth_layer_map=depth_layer_map,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=device,
        )
        te_acts = _extract_i2_activations_for_texts(
            model=model,
            tokenizer=tokenizer,
            texts=sdata["test_texts"],
            targets=targets,
            depth_layer_map=depth_layer_map,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=device,
        )
        y_tr = np.asarray(sdata["train_labels"], dtype=np.int64)
        y_te = np.asarray(sdata["test_labels"], dtype=np.int64)

        suite_out: dict[str, Any] = {}
        for act_key in sorted(tr_acts.keys()):
            d_feat = int(tr_acts[act_key]["mean_pool"].shape[1])
            q_fn = _make_i2_q_transform(d_feat, f"i2_{sname}_{act_key}")
            suite_out[act_key] = {}
            for pool_mode in ("mean_pool", "last_token"):
                probe_res = fit_i2_probes(
                    X_train=tr_acts[act_key][pool_mode],
                    y_train=y_tr,
                    X_test=te_acts[act_key][pool_mode],
                    y_test=y_te,
                    Q_transform=q_fn,
                    ks=(1, 4, 16, 64),
                    seeds=(0, 1, 2),
                )
                suite_out[act_key][pool_mode] = probe_res
        i2_results["suites"][sname] = suite_out

        # Primary G_POS_I2 readout: middle depth d0.50 mean_pool (preferring moe if MoE, else dense).
        if primary_key is None:
            if "d0.50_moe" in suite_out:
                primary_key = "d0.50_moe"
            elif "d0.50_dense" in suite_out:
                primary_key = "d0.50_dense"
            else:
                primary_key = sorted(suite_out.keys())[0]
        primary_full.append(float(suite_out[primary_key]["mean_pool"]["AUROC_full"]))
        primary_shuf.append(float(suite_out[primary_key]["mean_pool"]["AUROC_shuf"]))

    i2_results["primary_gate_key"] = f"{primary_key}:mean_pool"
    g_i2 = gate_pos_i2(full_aurocs=primary_full, shuffled_aurocs=primary_shuf)
    return i2_results, g_i2


# ---------------------------------------------------------------------------
# Arm Schedule Builder
# ---------------------------------------------------------------------------


def _compute_depth_bands(n_layers: int) -> dict[str, list[int]]:
    if n_layers < 3:
        return {"all": list(range(n_layers))}
    t1 = n_layers // 3
    t2 = (2 * n_layers) // 3
    return {
        "early": list(range(0, t1)),
        "mid": list(range(t1, t2)),
        "late": list(range(t2, n_layers)),
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _run_and_persist(
    arm_name: str,
    arm_idx: int,
    total_arms_est: int,
    model: nn.Module,
    tokenizer: Any,
    windows: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
    config: InterventionConfig | None,
    record_per_token_nll: bool,
    verify_ortho: bool,
    out_dir: Path,
    samples_dir: Path,
    arms_runtime: dict[str, dict[str, Any]],
    metrics_payload: dict[str, Any],
    controls_payload: dict[str, Any],
    progress_payload: dict[str, Any],
) -> dict[str, Any]:
    res = evaluate_arm(
        model=model,
        tokenizer=tokenizer,
        windows=windows,
        batch_size=batch_size,
        device=device,
        arm_name=arm_name,
        config=config,
        record_per_token_nll=record_per_token_nll,
        verify_ortho=verify_ortho,
        samples_dir=samples_dir,
    )
    arms_runtime[arm_name] = res
    pub = _strip_private(res)

    # Attach instant delta vs identity (or unwrapped_base) if available.
    base_ref = arms_runtime.get("identity") or arms_runtime.get("unwrapped_base")
    dnll = float(res["nll_nats"] - base_ref["nll_nats"]) if base_ref is not None else 0.0
    pub["dnll_nats_vs_base"] = dnll
    pub["rel_dnll_vs_base"] = dnll / max(float(base_ref["nll_nats"]), 1e-12) if base_ref is not None else 0.0

    metrics_payload["arms"][arm_name] = pub

    # Update controls.json for control arms immediately.
    if arm_name in ("unwrapped_base", "identity", "rot_within_p0", "native_global_p0.99") or arm_name.startswith(
        "haar_"
    ):
        controls_payload["arms"][arm_name] = pub

    progress_payload["completed_arms"].append(arm_name)
    progress_payload["n_completed"] = len(progress_payload["completed_arms"])
    progress_payload["last_arm"] = arm_name
    progress_payload["last_updated_unix"] = time.time()

    _atomic_write_json(out_dir / "metrics.json", metrics_payload)
    _atomic_write_json(out_dir / "controls.json", controls_payload)
    _atomic_write_json(out_dir / "progress.json", progress_payload)

    print(
        f"[ARM] #{arm_idx:02d} {arm_name} "
        f"elapsed={res['elapsed_sec']:.2f}s vram_peak={res['vram_peak_gb']:.2f}GB "
        f"nll={res['nll_nats']:.6f} bpb={res['bpb']:.6f} dnll={dnll:+.6f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SCALEREGIME Wave Runner (I1 + I2 + I4, fp32 hook math, crash-safe flush)."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model ID, or 'synthetic_dense' / 'synthetic_moe' / 'synthetic_parallel'",
    )
    parser.add_argument("--revision", type=str, default=None, help="Pinned HF git SHA")
    parser.add_argument("--split", type=str, choices=("calib", "confirm"), default="calib")
    parser.add_argument(
        "--n-windows",
        type=int,
        default=None,
        help="Override window count (default: 64 for calib, 128 for confirm)",
    )
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.environ.get("OUT_DIR") or os.environ.get("CB_OUT_DIR") or "studies/scaleregime/results/local",
    )
    parser.add_argument("--wave", type=str, choices=("w0", "w1", "w3"), default="w0")
    parser.add_argument("--mode", type=str, choices=("preflight", "full", "c3"), default="preflight")
    parser.add_argument("--run-i2", action="store_true", help="Run Instrument I2 probes across 4 suites")
    parser.add_argument(
        "--check-haar-equiv",
        action="store_true",
        help="Run 1 seed of ExactHaarTransform at p=0.90 to validate Q_{2Pi} equivalence",
    )
    parser.add_argument(
        "--check-shared-rs",
        action="store_true",
        help="Run BOTH routed_only and full_mlp (include_shared) protocols on MoE+shared models",
    )
    parser.add_argument("--skip-svd", action="store_true", help="Skip svd_within arm at p=0.90")
    parser.add_argument(
        "--manifest-lm",
        type=str,
        default=str(DEFAULT_MANIFEST_LM),
        help="Optional frozen LM manifest JSON path",
    )
    parser.add_argument(
        "--manifest-i2",
        type=str,
        default=str(DEFAULT_MANIFEST_I2),
        help="Optional frozen I2 manifest JSON path",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_t0 = time.perf_counter()

    n_windows = int(args.n_windows) if args.n_windows is not None else (64 if args.split == "calib" else 128)
    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    is_synthetic = args.model in SYNTHETIC_MODELS
    device = torch.device("cpu" if is_synthetic else ("cuda" if torch.cuda.is_available() else "cpu"))

    print(
        f"[SCALEREGIME] model={args.model} revision={args.revision} wave={args.wave} "
        f"mode={args.mode} split={args.split} n_windows={n_windows} seq_len={args.seq_len} "
        f"batch_size={args.batch_size} device={device} out_dir={out_dir}",
        flush=True,
    )

    # 1. Load model, tokenizer, and deterministic LM windows.
    if is_synthetic:
        synth_tok = _SyntheticTokenizer(vocab_size=64)
        lm_bundle = _build_synthetic_windows(synth_tok, n_windows=n_windows, seq_len=args.seq_len, split=args.split)
        model, tokenizer, model_meta = _build_synthetic_model(
            args.model, check_shared_rs=args.check_shared_rs, windows_data=lm_bundle
        )
    else:
        model, tokenizer, model_meta = _load_hf_model_and_tokenizer(args.model, args.revision, device)
        mpath_lm = Path(args.manifest_lm) if args.manifest_lm and Path(args.manifest_lm).exists() else None
        lm_bundle = load_lm_windows(
            split=args.split,
            n_windows=n_windows,
            seq_len=args.seq_len,
            tokenizer=tokenizer,
            source="wikitext2",
            manifest_path=mpath_lm,
            save_manifest=False,
        )

    targets = find_mlp_layers(model)
    n_layers = len(targets)
    kinds = sorted({t.kind for t in targets})
    is_moe = any(t.experts is not None for t in targets)
    has_shared = any(t.shared_expert is not None for t in targets)
    is_parallel = any(t.kind == "parallel_dense_moe" for t in targets)
    is_qwen36_35b = "qwen3.6-35b-a3b" in args.model.lower()

    if args.mode == "c3" and not is_parallel:
        raise ValueError(
            f"--mode c3 requires a parallel_dense_moe model (e.g. gemma-4-26B-A4B-it or synthetic_parallel), "
            f"got kinds={kinds}"
        )

    arch_summary = {
        "n_layers": n_layers,
        "layer_kinds": kinds,
        "is_moe": is_moe,
        "has_shared_expert": has_shared,
        "is_parallel_dense_moe": is_parallel,
        "d_model": targets[0].d_model,
        "d_dense_l0": targets[0].d_dense,
        "num_experts_l0": targets[0].num_experts,
        "d_exp_l0": targets[0].d_exp,
    }
    print(f"[MODEL] {json.dumps(arch_summary)}", flush=True)

    windows: list[dict[str, Any]] = lm_bundle["windows"]

    # Initialize incremental persistence payloads.
    metrics_payload: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "wave": args.wave,
        "mode": args.mode,
        "split": args.split,
        "n_windows": len(windows),
        "seq_len": lm_bundle["seq_len"],
        "batch_size": args.batch_size,
        "device": str(device),
        "model_meta": model_meta,
        "arch_summary": arch_summary,
        "corpus": {
            "source": lm_bundle["source"],
            "hf_split": lm_bundle["hf_split"],
            "manifest_sha256": lm_bundle["manifest_sha256"],
            "loaded_from_manifest": lm_bundle["loaded_from_manifest"],
            "total_scored_tokens": lm_bundle["total_scored_tokens"],
            "total_utf8_bytes": lm_bundle["total_utf8_bytes"],
            "mean_bytes_per_token": lm_bundle["mean_bytes_per_token"],
        },
        "arms": {},
        "contrasts": {},
    }
    controls_payload: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "wave": args.wave,
        "mode": args.mode,
        "arms": {},
        "checks": {},
    }
    progress_payload: dict[str, Any] = {
        "model": args.model,
        "wave": args.wave,
        "mode": args.mode,
        "status": "RUNNING",
        "started_unix": time.time(),
        "completed_arms": [],
        "n_completed": 0,
    }
    _atomic_write_json(out_dir / "progress.json", progress_payload)

    arms_runtime: dict[str, dict[str, Any]] = {}
    arm_counter = 0

    # Helper to schedule and run arms with incremental flush.
    def _exec(
        name: str,
        cfg: InterventionConfig | None,
        total_est: int,
        rec_tok: bool = False,
        ver_ortho: bool = False,
    ) -> dict[str, Any]:
        nonlocal arm_counter
        arm_counter += 1
        return _run_and_persist(
            arm_name=name,
            arm_idx=arm_counter,
            total_arms_est=total_est,
            model=model,
            tokenizer=tokenizer,
            windows=windows,
            batch_size=args.batch_size,
            device=device,
            config=cfg,
            record_per_token_nll=rec_tok,
            verify_ortho=ver_ortho,
            out_dir=out_dir,
            samples_dir=samples_dir,
            arms_runtime=arms_runtime,
            metrics_payload=metrics_payload,
            controls_payload=controls_payload,
            progress_payload=progress_payload,
        )

    # 2. Always-run baseline & gate-control arms.
    # Rough arm count estimate for readable progress logs.
    est_total = 32 if args.mode == "c3" else (30 if args.mode == "preflight" else 38)

    base_res = _exec("unwrapped_base", None, est_total)
    ident_res = _exec(
        "identity",
        InterventionConfig(
            mode="identity",
            p=0.0,
            collect_stats=True,
            record_per_token_h_route=is_moe,
        ),
        est_total,
        rec_tok=is_moe,
    )
    rot_p0_res = _exec(
        "rot_within_p0",
        InterventionConfig(mode="rot_within", p=0.0, seed=0),
        est_total,
        ver_ortho=True,
    )
    pos_p99_res = _exec(
        "native_global_p0.99",
        InterventionConfig(mode="native_global", p=0.99),
        est_total,
    )

    static_outliers_map: dict[str, dict[int, torch.Tensor]] = ident_res.get("_static_outliers", {})
    primary_outliers = static_outliers_map.get("moe") if is_moe else static_outliers_map.get("dense")

    # 3. Mode-specific arm sweeps.
    if args.mode == "c3":
        dense_outliers = static_outliers_map.get("dense")
        moe_outliers = static_outliers_map.get("moe")

        # Dense branch alone
        for p_val in (0.75, 0.90, 0.95, 1.0):
            _exec(
                f"c3_dense_native_p{p_val:g}",
                InterventionConfig(mode="native_global", p=p_val, branch="dense", collect_stats=(p_val == 0.90)),
                est_total,
            )
        _exec(
            "c3_dense_wnorm_p0.90",
            InterventionConfig(mode="wnorm_global", p=0.90, branch="dense"),
            est_total,
        )
        for seed in (0, 1, 2):
            _exec(
                f"c3_dense_rot_within_p0.90_s{seed}",
                InterventionConfig(mode="rot_within", p=0.90, seed=seed, branch="dense"),
                est_total,
            )
        if dense_outliers:
            _exec(
                "c3_dense_bulk_native_p0.90",
                InterventionConfig(
                    mode="bulk_native", p=0.90, branch="dense", static_outlier_indices=dense_outliers
                ),
                est_total,
            )
            for seed in (0, 1, 2):
                _exec(
                    f"c3_dense_bulk_within_p0.90_s{seed}",
                    InterventionConfig(
                        mode="bulk_within",
                        p=0.90,
                        seed=seed,
                        branch="dense",
                        static_outlier_indices=dense_outliers,
                    ),
                    est_total,
                )
        _exec(
            "c3_dense_shrink_a0.2",
            InterventionConfig(
                mode="identity", p=0.0, branch="dense", branch_shrink_alpha={"dense": 0.2}
            ),
            est_total,
        )
        if not args.skip_svd:
            _exec(
                "c3_dense_svd_within_p0.90",
                InterventionConfig(mode="svd_within", p=0.90, branch="dense"),
                est_total,
            )

        # MoE branch alone
        for p_val in (0.75, 0.90, 0.95, 1.0):
            _exec(
                f"c3_moe_native_p{p_val:g}",
                InterventionConfig(mode="native_global", p=p_val, branch="moe", collect_stats=(p_val == 0.90)),
                est_total,
                rec_tok=(p_val == 0.90),
            )
        _exec(
            "c3_moe_native_per_expert_p0.90",
            InterventionConfig(mode="native_per_expert", p=0.90, branch="moe"),
            est_total,
        )
        _exec(
            "c3_moe_wnorm_p0.90",
            InterventionConfig(mode="wnorm_global", p=0.90, branch="moe"),
            est_total,
        )
        for seed in (0, 1, 2):
            _exec(
                f"c3_moe_rot_within_p0.90_s{seed}",
                InterventionConfig(mode="rot_within", p=0.90, seed=seed, branch="moe"),
                est_total,
                rec_tok=(seed == 0),
            )
        _exec(
            "c3_moe_rot_within_per_expert_p0.90_s0",
            InterventionConfig(
                mode="rot_within", p=0.90, seed=0, branch="moe", mask_scope="per_expert"
            ),
            est_total,
        )
        for seed in (0, 1, 2):
            _exec(
                f"c3_moe_rot_across_p0.90_s{seed}",
                InterventionConfig(mode="rot_across", p=0.90, seed=seed, branch="moe"),
                est_total,
                rec_tok=(seed == 0),
            )
        if moe_outliers:
            _exec(
                "c3_moe_bulk_native_p0.90",
                InterventionConfig(
                    mode="bulk_native", p=0.90, branch="moe", static_outlier_indices=moe_outliers
                ),
                est_total,
            )
            for seed in (0, 1, 2):
                _exec(
                    f"c3_moe_bulk_within_p0.90_s{seed}",
                    InterventionConfig(
                        mode="bulk_within",
                        p=0.90,
                        seed=seed,
                        branch="moe",
                        static_outlier_indices=moe_outliers,
                    ),
                    est_total,
                )
            for seed in (0, 1, 2):
                _exec(
                    f"c3_moe_bulk_across_p0.90_s{seed}",
                    InterventionConfig(
                        mode="bulk_across",
                        p=0.90,
                        seed=seed,
                        branch="moe",
                        static_outlier_indices=moe_outliers,
                    ),
                    est_total,
                )
        _exec(
            "c3_moe_shrink_a0.2",
            InterventionConfig(mode="identity", p=0.0, branch="moe", branch_shrink_alpha={"moe": 0.2}),
            est_total,
        )
        if not args.skip_svd:
            _exec(
                "c3_moe_svd_within_p0.90",
                InterventionConfig(mode="svd_within", p=0.90, branch="moe"),
                est_total,
            )

        # Compute C3 branch-level contrasts.
        c3_out: dict[str, Any] = {
            "mean_h1_norm_sq": ident_res.get("stats_summary", {}).get("mean_h1_norm_sq"),
            "mean_h2_norm_sq": ident_res.get("stats_summary", {}).get("mean_h2_norm_sq"),
            "branches": {},
        }
        for br in ("dense", "moe"):
            nat90 = arms_runtime[f"c3_{br}_native_p0.9"]
            full10 = arms_runtime[f"c3_{br}_native_p1"]
            sh02 = arms_runtime[f"c3_{br}_shrink_a0.2"]
            rw90 = [arms_runtime[f"c3_{br}_rot_within_p0.90_s{s}"] for s in (0, 1, 2)]

            dnll_90 = float(nat90["nll_nats"] - ident_res["nll_nats"])
            dnll_full = float(full10["nll_nats"] - ident_res["nll_nats"])
            dnll_sh = float(sh02["nll_nats"] - ident_res["nll_nats"])
            fcl = (dnll_90 / dnll_full) if dnll_full > 1e-12 else None
            alpha_eq = (
                0.2 * math.sqrt(dnll_90 / dnll_sh)
                if (dnll_90 > 0.0 and dnll_sh > 0.0)
                else None
            )

            br_dict: dict[str, Any] = {
                "native_p0.90": _boot_arm_delta(nat90, ident_res, f"c3_{br}_nat90"),
                "full_p1.0": _boot_arm_delta(full10, ident_res, f"c3_{br}_full10"),
                "shrink_a0.2": _boot_arm_delta(sh02, ident_res, f"c3_{br}_sh02"),
                "FCL_0.90": float(fcl) if fcl is not None else None,
                "FCL_0.90_boot": _boot_ratio([nat90], [full10], ident_res, f"c3_{br}_fcl"),
                "alpha_eq_0.90": float(alpha_eq) if alpha_eq is not None else None,
                "BPR_within_0.90": _boot_ratio(rw90, [nat90], ident_res, f"c3_{br}_bpr_within"),
            }
            if f"c3_{br}_bulk_native_p0.90" in arms_runtime:
                bn90 = arms_runtime[f"c3_{br}_bulk_native_p0.90"]
                bw90 = [arms_runtime[f"c3_{br}_bulk_within_p0.90_s{s}"] for s in (0, 1, 2)]
                br_dict["BPR_bulk_within_0.90"] = _boot_ratio(bw90, [bn90], ident_res, f"c3_{br}_bpr_bulk")
            if br == "moe":
                ra90 = [arms_runtime[f"c3_moe_rot_across_p0.90_s{s}"] for s in (0, 1, 2)]
                br_dict["BPR_inter_0.90"] = _boot_ratio(ra90, rw90, ident_res, "c3_moe_bpr_inter")
                br_dict["BPR_across_0.90"] = _boot_ratio(ra90, [nat90], ident_res, "c3_moe_bpr_across")
                br_dict["BPR_within_per_expert_0.90"] = _boot_ratio(
                    [arms_runtime["c3_moe_rot_within_per_expert_p0.90_s0"]],
                    [arms_runtime["c3_moe_native_per_expert_p0.90"]],
                    ident_res,
                    "c3_moe_bpr_within_pe",
                )
                if "c3_moe_bulk_native_p0.90" in arms_runtime:
                    ba90 = [arms_runtime[f"c3_moe_bulk_across_p0.90_s{s}"] for s in (0, 1, 2)]
                    bw90_m = [arms_runtime[f"c3_moe_bulk_within_p0.90_s{s}"] for s in (0, 1, 2)]
                    bn90_m = arms_runtime["c3_moe_bulk_native_p0.90"]
                    br_dict["BPR_bulk_inter_0.90"] = _boot_ratio(ba90, bw90_m, ident_res, "c3_moe_bpr_bulk_inter")
                    br_dict["BPR_bulk_across_0.90"] = _boot_ratio(ba90, [bn90_m], ident_res, "c3_moe_bpr_bulk_across")
            c3_out["branches"][br] = br_dict

        metrics_payload["c3_parallel"] = c3_out
        metrics_payload["routing_entropy_coupling"] = _compute_routing_entropy_coupling(
            ident_res=ident_res,
            nat_res=arms_runtime.get("c3_moe_native_p0.9"),
            rw_res=arms_runtime.get("c3_moe_rot_within_p0.90_s0"),
            ra_res=arms_runtime.get("c3_moe_rot_across_p0.90_s0"),
        )

    else:
        # Standard preflight or full sweep
        native_ps = (0.75, 0.90, 0.921875, 0.95, 0.98) if args.mode == "preflight" else (
            0.50,
            0.75,
            0.90,
            0.921875,
            0.95,
            0.98,
        )
        rot_ps = (0.90, 0.921875) if args.mode == "preflight" else (0.75, 0.90, 0.921875, 0.95)
        bos_wnorm_ps = (0.90, 0.921875) if is_qwen36_35b else (0.90,)

        # Native global sweep
        for p_val in native_ps:
            _exec(
                f"native_global_p{p_val:g}",
                InterventionConfig(mode="native_global", p=p_val, collect_stats=(p_val in (0.90, 0.921875))),
                est_total,
                rec_tok=(is_moe and p_val == 0.90),
            )

        # BOS-included & write-norm controls
        for p_val in bos_wnorm_ps:
            _exec(
                f"native_global_bos_incl_p{p_val:g}",
                InterventionConfig(mode="native_global", p=p_val, include_bos=True),
                est_total,
            )
            _exec(
                f"wnorm_global_p{p_val:g}",
                InterventionConfig(mode="wnorm_global", p=p_val),
                est_total,
            )

        # MoE per-expert native masking
        if is_moe:
            for p_val in (0.90, 0.921875):
                _exec(
                    f"native_per_expert_p{p_val:g}",
                    InterventionConfig(mode="native_per_expert", p=p_val),
                    est_total,
                )

        # Shared expert R+S check (Qwen3.6-35B-A3B or synthetic_moe with --check-shared-rs)
        if args.check_shared_rs and has_shared:
            for p_val in (0.90, 0.921875):
                _exec(
                    f"native_global_rs_p{p_val:g}",
                    InterventionConfig(
                        mode="native_global", p=p_val, shared_expert_mode="include_shared"
                    ),
                    est_total,
                )
                for seed in (0, 1, 2):
                    _exec(
                        f"rot_within_rs_p{p_val:g}_s{seed}",
                        InterventionConfig(
                            mode="rot_within",
                            p=p_val,
                            seed=seed,
                            shared_expert_mode="include_shared",
                        ),
                        est_total,
                    )

        # Rotated within (3 seeds)
        for p_val in rot_ps:
            for seed in (0, 1, 2):
                _exec(
                    f"rot_within_p{p_val:g}_s{seed}",
                    InterventionConfig(mode="rot_within", p=p_val, seed=seed),
                    est_total,
                    rec_tok=(is_moe and p_val == 0.90 and seed == 0),
                )

        # MoE per-expert rotated within + rotated across (3 seeds)
        if is_moe:
            _exec(
                "rot_within_per_expert_p0.9_s0",
                InterventionConfig(mode="rot_within", p=0.90, seed=0, mask_scope="per_expert"),
                est_total,
            )
            for p_val in (0.90, 0.921875):
                for seed in (0, 1, 2):
                    _exec(
                        f"rot_across_p{p_val:g}_s{seed}",
                        InterventionConfig(mode="rot_across", p=p_val, seed=seed),
                        est_total,
                        rec_tok=(p_val == 0.90 and seed == 0),
                    )

        # Bulk (top-16 static corpus outliers protected)
        if primary_outliers:
            _exec(
                "bulk_native_p0.9",
                InterventionConfig(mode="bulk_native", p=0.90, static_outlier_indices=primary_outliers),
                est_total,
            )
            for seed in (0, 1, 2):
                _exec(
                    f"bulk_within_p0.9_s{seed}",
                    InterventionConfig(
                        mode="bulk_within", p=0.90, seed=seed, static_outlier_indices=primary_outliers
                    ),
                    est_total,
                )
            if is_moe:
                for seed in (0, 1, 2):
                    _exec(
                        f"bulk_across_p0.9_s{seed}",
                        InterventionConfig(
                            mode="bulk_across", p=0.90, seed=seed, static_outlier_indices=primary_outliers
                        ),
                        est_total,
                    )

        # Post-Super-Expert layers (4..L-1)
        post_se_start = 4 if n_layers > 4 else max(1, n_layers // 2)
        post_se_layers = list(range(post_se_start, n_layers))
        metrics_payload["post_se_layers"] = post_se_layers
        _exec(
            "post_se_native_global_p0.9",
            InterventionConfig(mode="native_global", p=0.90, layer_indices=post_se_layers),
            est_total,
        )
        _exec(
            "post_se_rot_within_p0.9_s0",
            InterventionConfig(mode="rot_within", p=0.90, seed=0, layer_indices=post_se_layers),
            est_total,
        )
        if is_moe:
            _exec(
                "post_se_rot_across_p0.9_s0",
                InterventionConfig(mode="rot_across", p=0.90, seed=0, layer_indices=post_se_layers),
                est_total,
            )

        # Depth bands (early / mid / late thirds)
        bands = _compute_depth_bands(n_layers)
        metrics_payload["depth_bands"] = bands
        for bname, blayers in bands.items():
            if not blayers:
                continue
            _exec(
                f"band_{bname}_native_global_p0.9",
                InterventionConfig(mode="native_global", p=0.90, layer_indices=blayers),
                est_total,
            )
            _exec(
                f"band_{bname}_rot_within_p0.9_s0",
                InterventionConfig(mode="rot_within", p=0.90, seed=0, layer_indices=blayers),
                est_total,
            )
            if is_moe:
                _exec(
                    f"band_{bname}_rot_across_p0.9_s0",
                    InterventionConfig(mode="rot_across", p=0.90, seed=0, layer_indices=blayers),
                    est_total,
                )

        # Energy-matched random masking control & radial isotropic shrinkage control
        _exec(
            "rand_energy_matched_p0.9",
            InterventionConfig(mode="rand_energy_matched", p=0.90, seed=0, rand_match_energy=True),
            est_total,
        )
        _exec(
            "isotropic_shrink_matched_p0.9",
            InterventionConfig(mode="isotropic_shrink_matched", p=0.90, seed=0),
            est_total,
        )

        # Structured SVD operator control (memory-safe)
        if not args.skip_svd:
            _exec(
                "svd_within_p0.9",
                InterventionConfig(mode="svd_within", p=0.90),
                est_total,
            )

        # Optional ExactHaar QR equivalence validation (Qwen3-1.7B in Wave 0)
        if args.check_haar_equiv:
            haar_res = _exec(
                "haar_within_p0.9_s0",
                InterventionConfig(mode="rot_within", orth_type="exact_haar", p=0.90, seed=0),
                est_total,
                ver_ortho=True,
            )
            q2pi_s0 = arms_runtime["rot_within_p0.9_s0"]
            dnll_haar = float(haar_res["nll_nats"] - ident_res["nll_nats"])
            dnll_q2pi = float(q2pi_s0["nll_nats"] - ident_res["nll_nats"])
            abs_diff_haar = abs(dnll_q2pi - dnll_haar)
            rel_diff_haar = abs_diff_haar / max(abs(dnll_haar), 1e-12)
            haar_equiv = {
                "dnll_q2pi_s0": dnll_q2pi,
                "dnll_haar_s0": dnll_haar,
                "abs_diff_nats": abs_diff_haar,
                "rel_diff": rel_diff_haar,
                "haar_ortho_check": haar_res.get("ortho_check"),
            }
            controls_payload["checks"]["haar_equiv_p0.90"] = haar_equiv
            metrics_payload["contrasts"]["haar_equiv_p0.90"] = haar_equiv

        # Compute paired 10,000-draw bootstrap CIs for all headline contrasts.
        contrasts: dict[str, Any] = metrics_payload["contrasts"]
        contrasts["gauss_eta_theory"] = {
            f"p{p_val:g}": theoretical_gauss_eta(p_val) for p_val in native_ps
        }
        for p_val in native_ps:
            contrasts[f"native_global_p{p_val:g}"] = _boot_arm_delta(
                arms_runtime[f"native_global_p{p_val:g}"], ident_res, f"nat_p{p_val:g}"
            )
        for p_val in rot_ps:
            nat_a = arms_runtime[f"native_global_p{p_val:g}"]
            rw_arms = [arms_runtime[f"rot_within_p{p_val:g}_s{s}"] for s in (0, 1, 2)]
            contrasts[f"BPR_within_p{p_val:g}"] = _boot_ratio(
                rw_arms, [nat_a], ident_res, f"bpr_within_p{p_val:g}"
            )
            if is_moe and f"rot_across_p{p_val:g}_s0" in arms_runtime:
                ra_arms = [arms_runtime[f"rot_across_p{p_val:g}_s{s}"] for s in (0, 1, 2)]
                contrasts[f"BPR_inter_p{p_val:g}"] = _boot_ratio(
                    ra_arms, rw_arms, ident_res, f"bpr_inter_p{p_val:g}"
                )
                contrasts[f"BPR_across_p{p_val:g}"] = _boot_ratio(
                    ra_arms, [nat_a], ident_res, f"bpr_across_p{p_val:g}"
                )
            else:
                contrasts[f"BPR_inter_p{p_val:g}"] = {"point_exact": 1.0, "dense_identity": True}
                contrasts[f"BPR_across_p{p_val:g}"] = contrasts[f"BPR_within_p{p_val:g}"]

        if is_moe:
            contrasts["BPR_within_per_expert_p0.9"] = _boot_ratio(
                [arms_runtime["rot_within_per_expert_p0.9_s0"]],
                [arms_runtime["native_per_expert_p0.9"]],
                ident_res,
                "bpr_within_pe_p0.9",
            )
            metrics_payload["routing_entropy_coupling"] = _compute_routing_entropy_coupling(
                ident_res=ident_res,
                nat_res=arms_runtime.get("native_global_p0.9"),
                rw_res=arms_runtime.get("rot_within_p0.9_s0"),
                ra_res=arms_runtime.get("rot_across_p0.9_s0"),
            )

        if "bulk_native_p0.9" in arms_runtime:
            bn = arms_runtime["bulk_native_p0.9"]
            bw = [arms_runtime[f"bulk_within_p0.9_s{s}"] for s in (0, 1, 2)]
            contrasts["BPR_bulk_p0.9"] = _boot_ratio(bw, [bn], ident_res, "bpr_bulk_p0.9")
            if is_moe and "bulk_across_p0.9_s0" in arms_runtime:
                ba = [arms_runtime[f"bulk_across_p0.9_s{s}"] for s in (0, 1, 2)]
                contrasts["BPR_bulk_inter_p0.9"] = _boot_ratio(ba, bw, ident_res, "bpr_bulk_inter_p0.9")
                contrasts["BPR_bulk_across_p0.9"] = _boot_ratio(ba, [bn], ident_res, "bpr_bulk_across_p0.9")

        contrasts["post_se_BPR_within_p0.9"] = _boot_ratio(
            [arms_runtime["post_se_rot_within_p0.9_s0"]],
            [arms_runtime["post_se_native_global_p0.9"]],
            ident_res,
            "post_se_bpr_within",
        )
        if is_moe and "post_se_rot_across_p0.9_s0" in arms_runtime:
            contrasts["post_se_BPR_inter_p0.9"] = _boot_ratio(
                [arms_runtime["post_se_rot_across_p0.9_s0"]],
                [arms_runtime["post_se_rot_within_p0.9_s0"]],
                ident_res,
                "post_se_bpr_inter",
            )
            contrasts["post_se_BPR_across_p0.9"] = _boot_ratio(
                [arms_runtime["post_se_rot_across_p0.9_s0"]],
                [arms_runtime["post_se_native_global_p0.9"]],
                ident_res,
                "post_se_bpr_across",
            )

        for bname in bands:
            if f"band_{bname}_native_global_p0.9" in arms_runtime:
                contrasts[f"band_{bname}_BPR_within_p0.9"] = _boot_ratio(
                    [arms_runtime[f"band_{bname}_rot_within_p0.9_s0"]],
                    [arms_runtime[f"band_{bname}_native_global_p0.9"]],
                    ident_res,
                    f"band_{bname}_bpr_within",
                )
                if is_moe and f"band_{bname}_rot_across_p0.9_s0" in arms_runtime:
                    contrasts[f"band_{bname}_BPR_across_p0.9"] = _boot_ratio(
                        [arms_runtime[f"band_{bname}_rot_across_p0.9_s0"]],
                        [arms_runtime[f"band_{bname}_native_global_p0.9"]],
                        ident_res,
                        f"band_{bname}_bpr_across",
                    )

        if args.check_shared_rs and has_shared:
            for p_val in (0.90, 0.921875):
                contrasts[f"native_global_rs_p{p_val:g}"] = _boot_arm_delta(
                    arms_runtime[f"native_global_rs_p{p_val:g}"], ident_res, f"nat_rs_p{p_val:g}"
                )
                contrasts[f"BPR_within_rs_p{p_val:g}"] = _boot_ratio(
                    [arms_runtime[f"rot_within_rs_p{p_val:g}_s{s}"] for s in (0, 1, 2)],
                    [arms_runtime[f"native_global_rs_p{p_val:g}"]],
                    ident_res,
                    f"bpr_within_rs_p{p_val:g}",
                )

        if "svd_within_p0.9" in arms_runtime:
            contrasts["svd_within_vs_native_p0.9"] = _boot_ratio(
                [arms_runtime["svd_within_p0.9"]],
                [arms_runtime["native_global_p0.9"]],
                ident_res,
                "svd_vs_nat_p0.9",
            )
            contrasts["svd_within_p0.9"] = _boot_arm_delta(
                arms_runtime["svd_within_p0.9"], ident_res, "svd_p0.9"
            )

        contrasts["rand_energy_matched_p0.9"] = _boot_arm_delta(
            arms_runtime["rand_energy_matched_p0.9"], ident_res, "rand_em_p0.9"
        )
        contrasts["isotropic_shrink_matched_p0.9"] = _boot_arm_delta(
            arms_runtime["isotropic_shrink_matched_p0.9"], ident_res, "iso_shrink_p0.9"
        )

    # 4. Optional Instrument I2 probing.
    gate_results: dict[str, GateResult] = {}
    if args.run_i2:
        t_i2 = time.perf_counter()
        mpath_i2 = Path(args.manifest_i2) if args.manifest_i2 else None
        i2_payload, g_i2 = run_i2_suite(
            model=model,
            tokenizer=tokenizer,
            targets=targets,
            is_synthetic=is_synthetic,
            batch_size=args.batch_size,
            max_seq_len=min(args.seq_len, 256),
            device=device,
            i2_manifest_path=mpath_i2,
        )
        i2_payload["elapsed_sec"] = float(time.perf_counter() - t_i2)
        metrics_payload["i2_probes"] = i2_payload
        gate_results["G_POS_I2"] = g_i2
        print(
            f"[I2] elapsed={i2_payload['elapsed_sec']:.2f}s G_POS_I2={g_i2.status} ({g_i2.reason})",
            flush=True,
        )

    # 5. Evaluate all applicable validity gates via lib/gates.py.
    g_ident = gate_ident(
        nll_base=base_res["nll_nats"],
        nll_ident=ident_res["nll_nats"],
        max_abs_diff=(2e-3 if (not is_synthetic and is_moe) else 1e-5),
    )
    gate_results["G_IDENT"] = g_ident

    dnll_p99 = float(pos_p99_res["nll_nats"] - ident_res["nll_nats"])
    g_pos1 = gate_pos_i1(
        nll_base=ident_res["nll_nats"],
        dnll_p99=dnll_p99,
        dnll_p99_low=(0.25 if has_shared else 0.50),
    )
    gate_results["G_POS_I1"] = g_pos1

    ortho_err = float(rot_p0_res.get("ortho_check", {}).get("max_rel_err", float("nan")))
    dnll_rot_p0 = float(rot_p0_res["nll_nats"] - ident_res["nll_nats"])
    ortho_dnll_tol = (
        1e-5
        if is_synthetic
        else max(2e-3, 1.5e-3 * abs(float(ident_res["nll_nats"])))
    )
    g_ortho = gate_ortho(
        ortho_err=ortho_err,
        dnll_rot_p0=dnll_rot_p0,
        tol=1e-5,
        dnll_tol=ortho_dnll_tol,
    )
    gate_results["G_ORTHO"] = g_ortho

    if is_qwen36_35b and "native_global_p0.921875" in arms_runtime:
        rel_320 = float(
            (arms_runtime["native_global_p0.921875"]["nll_nats"] - ident_res["nll_nats"])
            / max(float(ident_res["nll_nats"]), 1e-12)
        )
        gate_results["G_PREFLIGHT"] = gate_preflight(rel_dnll_nat=rel_320)

    sample_paths = [r["sample_path"] for r in arms_runtime.values() if r.get("sample_path")]
    required_arms = list(arms_runtime.keys())
    g_samples = gate_samples(sample_paths=sample_paths, required_arms=required_arms, max_nll=200.0)
    gate_results["G_SAMPLES"] = g_samples

    verdict_payload = compute_verdict(gate_results, required_gates=list(gate_results.keys()))
    verdict_payload["model"] = args.model
    verdict_payload["revision"] = args.revision
    verdict_payload["wave"] = args.wave
    verdict_payload["mode"] = args.mode
    verdict_payload["total_elapsed_sec"] = float(time.perf_counter() - run_t0)

    controls_payload["gates"] = verdict_payload["gates"]
    metrics_payload["total_elapsed_sec"] = verdict_payload["total_elapsed_sec"]
    metrics_payload["verdict"] = verdict_payload["verdict"]
    progress_payload["status"] = "DONE" if verdict_payload["verdict"] == "PASS" else "VOID"
    progress_payload["finished_unix"] = time.time()
    progress_payload["total_elapsed_sec"] = verdict_payload["total_elapsed_sec"]

    _atomic_write_json(out_dir / "metrics.json", metrics_payload)
    _atomic_write_json(out_dir / "controls.json", controls_payload)
    _atomic_write_json(out_dir / "verdict.json", verdict_payload)
    _atomic_write_json(out_dir / "progress.json", progress_payload)

    print(
        f"[VERDICT] {verdict_payload['verdict']} passed={verdict_payload['passed_gates']} "
        f"failed={verdict_payload['failed_gates']} elapsed={verdict_payload['total_elapsed_sec']:.2f}s",
        flush=True,
    )
    return 0 if verdict_payload["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
