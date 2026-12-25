#!/usr/bin/env python3
"""Exp 15C ("The Zero-Knowledge Calibration Ladder & Hot-Swappable von Neumann ROM Cartridge inside Natural Language").

Interrupt-safe, resumable runner:
  - ``olmoe_ladder``: ``allenai/OLMoE-1B-7B-0924``, full 16L (``L0..15``, 0% MoE), 5-rung calibration ladder
    (also saves calibrated Rung 3 state ``olmoe_rung3_state.pt`` for ``von_neumann``).
  - ``qwen_ladder``: ``Qwen/Qwen2.5-7B``, ``L10..17`` (0% MLP), 5-rung calibration ladder.
  - ``von_neumann``: on calibrated ``allenai/OLMoE-1B-7B-0924`` (``L0..15``, 0% MoE + Rung 3 bridges),
    trains a tiny hot-swappable SwiGLU ROM Cartridge (``d_ff=128`` on ``L4..11``) on 50 novel unseen facts
    and evaluates Hybrid 2-Hop Composition across unplugged / plugged_in / unplugged_again.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import RMSNorm, evict_hf_model_cache
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    build_bpe_clean_cpu_suite,
    run_calibration_ladder,
    run_von_neumann_rom_cartridge,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("olmoe_ladder", "qwen_ladder", "von_neumann")

OLMOE_REPO = "allenai/OLMoE-1B-7B-0924"
QWEN7B_REPO = "Qwen/Qwen2.5-7B"


# ---------------------------------------------------------------------------
# Dry-Mode Tiny Causal LM (Zero Network, HF-Compatible Structure)
# ---------------------------------------------------------------------------

class _DryAttn(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, H))


class _DryMLP(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_size, bias=False)
        self.down_proj = nn.Linear(ffn_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DryDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, ffn_size: int, n_heads: int = 4):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = _DryAttn(hidden_size, n_heads=n_heads)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp: nn.Module = _DryMLP(hidden_size, ffn_size)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        return x + mlp_out


class _DryCausalLM(nn.Module):
    """Minimal HF-structured causal LM for ``--dry`` smoke runs."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, n_layers: int = 4, ffn_size: int = 128):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_DryDecoderLayer(hidden_size, ffn_size) for _ in range(n_layers)]
        )
        self.model.norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: Tensor, use_cache: bool = False) -> SimpleNamespace:
        del use_cache
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# IO, Watchdog, Memory & Cache Helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    os.replace(tmp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return len(_read_json(path)) > 0
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "bfloat16":
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected 'bfloat16' or 'float32'")


def _watchdog_expired(run_start_ts: float, max_minutes: float, context: str) -> bool:
    if max_minutes <= 0.0:
        return False
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        print(
            f"[Exp15C Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {context}; stopping gracefully (re-run with --resume).",
            flush=True,
        )
        return True
    return False


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp15C Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


def _load_hf_lm(
    repo_id: str,
    device: torch.device,
    dtype: torch.dtype,
    dry: bool,
    seed: int,
) -> tuple[nn.Module, Any | None]:
    if dry:
        torch.manual_seed(int(seed))
        model = _DryCausalLM(vocab_size=256, hidden_size=64, n_layers=4, ffn_size=128).to(device=device)
        model.eval()
        return model, None

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype)
    model.to(device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Phase Runners
# ---------------------------------------------------------------------------

def _run_olmoe_ladder(
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    model, tokenizer = _load_hf_lm(OLMOE_REPO, device, dtype, args.dry, args.seed)
    try:
        vocab_size = int(getattr(model.config, "vocab_size", 256))
        n_layers = int(getattr(model.config, "num_hidden_layers", 16))
        layer_range = (0, n_layers - 1)
        n_items = 6 if args.dry else int(args.n_items)
        steps = 3 if args.dry else int(args.cal_steps)
        bs = 2 if args.dry else int(args.batch_size)
        rank = 8 if args.dry else int(args.rank)

        suite = build_bpe_clean_cpu_suite(
            tokenizer,
            vocab_size,
            n_items=n_items,
            seed=args.seed,
        )
        res = run_calibration_ladder(
            model,
            tokenizer,
            suite,
            device=device,
            layer_range=layer_range,
            steps=steps,
            batch_size=bs,
            lr=float(args.cal_lr),
            rank=rank,
            seed=args.seed,
            return_rung3_state=True,
        )
        rung3_state = res.pop("_rung3_state")
        torch.save(rung3_state, out_dir / "olmoe_rung3_state.pt")

        payload = {
            "phase": "olmoe_ladder",
            "repo_id": OLMOE_REPO,
            "dry": bool(args.dry),
            "elapsed_sec": float(time.time() - t0),
            "pool_sizes": {
                "cal": len(suite["pools"]["cal_ids"]),
                "eval": len(suite["pools"]["eval_ids"]),
                "cartridge": len(suite["pools"]["cartridge_ids"]),
                "bpe_verified": bool(suite["pools"]["bpe_verified"]),
            },
            "ladder": res,
        }
        _write_json_atomic(out_dir / "olmoe_ladder.json", payload)
        return payload, rung3_state
    finally:
        del model
        _cleanup_cuda()


def _run_qwen_ladder(
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
) -> dict[str, Any]:
    t0 = time.time()
    model, tokenizer = _load_hf_lm(QWEN7B_REPO, device, dtype, args.dry, args.seed + 1000)
    try:
        vocab_size = int(getattr(model.config, "vocab_size", 256))
        n_layers = int(getattr(model.config, "num_hidden_layers", 28))
        layer_range = (1, min(2, n_layers - 1)) if args.dry else (10, min(17, n_layers - 1))
        n_items = 6 if args.dry else int(args.n_items)
        steps = 3 if args.dry else int(args.cal_steps)
        bs = 2 if args.dry else int(args.batch_size)
        rank = 8 if args.dry else int(args.rank)

        suite = build_bpe_clean_cpu_suite(
            tokenizer,
            vocab_size,
            n_items=n_items,
            seed=args.seed + 1000,
        )
        res = run_calibration_ladder(
            model,
            tokenizer,
            suite,
            device=device,
            layer_range=layer_range,
            steps=steps,
            batch_size=bs,
            lr=float(args.cal_lr),
            rank=rank,
            seed=args.seed + 1000,
            return_rung3_state=False,
        )
        payload = {
            "phase": "qwen_ladder",
            "repo_id": QWEN7B_REPO,
            "dry": bool(args.dry),
            "elapsed_sec": float(time.time() - t0),
            "pool_sizes": {
                "cal": len(suite["pools"]["cal_ids"]),
                "eval": len(suite["pools"]["eval_ids"]),
                "cartridge": len(suite["pools"]["cartridge_ids"]),
                "bpe_verified": bool(suite["pools"]["bpe_verified"]),
            },
            "ladder": res,
        }
        _write_json_atomic(out_dir / "qwen_ladder.json", payload)
        return payload
    finally:
        del model
        _cleanup_cuda()
        _maybe_evict(QWEN7B_REPO, "qwen_ladder", args.dry, args.no_evict)


def _run_von_neumann(
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
) -> dict[str, Any]:
    t0 = time.time()
    model, tokenizer = _load_hf_lm(OLMOE_REPO, device, dtype, args.dry, args.seed)
    try:
        vocab_size = int(getattr(model.config, "vocab_size", 256))
        n_layers = int(getattr(model.config, "num_hidden_layers", 16))
        n_items = 6 if args.dry else int(args.n_items)
        cal_steps = 3 if args.dry else int(args.cal_steps)
        cart_steps = 3 if args.dry else int(args.cartridge_steps)
        n_facts = 6 if args.dry else int(args.n_facts)
        bs = 2 if args.dry else int(args.batch_size)
        rank = 8 if args.dry else int(args.rank)
        d_ff = 32 if args.dry else int(args.cartridge_dff)
        cart_layers = (1, min(2, n_layers - 1)) if args.dry else (4, min(11, n_layers - 1))

        suite = build_bpe_clean_cpu_suite(
            tokenizer,
            vocab_size,
            n_items=n_items,
            seed=args.seed,
        )

        r3_state_path = out_dir / "olmoe_rung3_state.pt"
        if r3_state_path.is_file():
            rung3_state = torch.load(r3_state_path, map_location="cpu", weights_only=False)
        else:
            # Calibrate Rung 3 on the fly if von_neumann is invoked standalone
            ladder_res = run_calibration_ladder(
                model,
                tokenizer,
                suite,
                device=device,
                layer_range=(0, n_layers - 1),
                steps=cal_steps,
                batch_size=bs,
                lr=float(args.cal_lr),
                rank=rank,
                seed=args.seed,
                return_rung3_state=True,
            )
            rung3_state = ladder_res.pop("_rung3_state")
            torch.save(rung3_state, r3_state_path)

        vn_res = run_von_neumann_rom_cartridge(
            model,
            tokenizer,
            suite,
            rung3_state,
            device=device,
            cartridge_layers=cart_layers,
            d_ff=d_ff,
            n_facts=n_facts,
            steps=cart_steps,
            batch_size=min(10, n_facts),
            lr=float(args.cartridge_lr),
            seed=args.seed + 300,
        )
        payload = {
            "phase": "von_neumann",
            "repo_id": OLMOE_REPO,
            "dry": bool(args.dry),
            "elapsed_sec": float(time.time() - t0),
            "von_neumann": vn_res,
        }
        _write_json_atomic(out_dir / "von_neumann.json", payload)
        return payload
    finally:
        del model
        _cleanup_cuda()
        _maybe_evict(OLMOE_REPO, "von_neumann", args.dry, args.no_evict)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exp 15C: Zero-Knowledge Calibration Ladder & Hot-Swappable von Neumann ROM Cartridge"
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON results")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (cuda / cpu)",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(VALID_PHASES),
        choices=VALID_PHASES,
        help="Phases to run",
    )
    parser.add_argument("--resume", action="store_true", help="Skip phases with valid JSON output")
    parser.add_argument("--dry", action="store_true", help="Fast synthetic dry run (no HF downloads)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--no-evict", action="store_true", help="Do not evict HF model caches")
    parser.add_argument("--cal-steps", type=int, default=400)
    parser.add_argument("--cartridge-steps", type=int, default=300)
    parser.add_argument("--n-items", type=int, default=64)
    parser.add_argument("--n-facts", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--cartridge-dff", type=int, default=128)
    parser.add_argument("--cal-lr", type=float, default=3e-3)
    parser.add_argument("--cartridge-lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=15042)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    run_start_ts = time.time()

    summary: dict[str, Any] = {
        "experiment": "exp15c_language_vonneumann",
        "dry": bool(args.dry),
        "device": str(device),
        "dtype": str(dtype),
        "phases_requested": list(args.phases),
        "phases": {},
    }

    def _update_summary() -> None:
        summary["elapsed_total_sec"] = float(time.time() - run_start_ts)
        _write_json_atomic(out_dir / "summary.json", summary)

    for phase in args.phases:
        phase_path = out_dir / f"{phase}.json"
        if args.resume and _is_valid_json(phase_path):
            print(f"[Exp15C] Resuming: skipping completed phase {phase!r}", flush=True)
            summary["phases"][phase] = _read_json(phase_path)
            _update_summary()
            continue

        if _watchdog_expired(run_start_ts, args.max_minutes, phase):
            break

        print(f"[Exp15C] Starting phase {phase!r} (dry={args.dry}, device={device})...", flush=True)
        if phase == "olmoe_ladder":
            payload, _ = _run_olmoe_ladder(out_dir, device, dtype, args)
            summary["phases"][phase] = payload
            if "von_neumann" not in args.phases:
                _maybe_evict(OLMOE_REPO, "olmoe_ladder", args.dry, args.no_evict)
        elif phase == "qwen_ladder":
            payload = _run_qwen_ladder(out_dir, device, dtype, args)
            summary["phases"][phase] = payload
        elif phase == "von_neumann":
            payload = _run_von_neumann(out_dir, device, dtype, args)
            summary["phases"][phase] = payload
        else:
            raise ValueError(f"Unknown phase: {phase!r}")

        _update_summary()
        print(f"[Exp15C] Finished phase {phase!r} in {payload['elapsed_sec']:.1f}s", flush=True)

    _update_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
