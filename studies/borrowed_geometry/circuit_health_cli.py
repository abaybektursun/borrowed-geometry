#!/usr/bin/env python3
"""Standalone CLI for the <1-minute Compression & Alignment Circuit Health Card (`circuit-health`).

Usage examples:
  python3 -m studies.borrowed_geometry.circuit_health_cli --model Qwen/Qwen2.5-7B-Instruct
  python3 -m studies.borrowed_geometry.circuit_health_cli --model Qwen/Qwen2.5-7B-Instruct --quant bnb_nf4 --parent Qwen/Qwen2.5-7B-Instruct
  python3 -m studies.borrowed_geometry.circuit_health_cli --dry --out-md /tmp/card.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.lib.circuit_health import (
    render_health_card_markdown,
    stage0_weight_audit,
    stage1_live_operator_battery,
)
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json


def _load_model(repo_id: str, quant: str, device: torch.device, dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM

    if quant == "none":
        return AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, device_map=None).to(device).eval()
    from transformers import BitsAndBytesConfig

    if quant == "bnb_int8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "bnb_nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    elif quant == "bnb_fp4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=dtype,
        )
    else:
        raise ValueError(f"Unsupported --quant: {quant}")
    return AutoModelForCausalLM.from_pretrained(repo_id, quantization_config=qcfg, device_map="auto").eval()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Circuit Health Card — <1-min compression & alignment diagnostic")
    ap.add_argument("--model", type=str, default=None, help="Target HF repo or local checkpoint path")
    ap.add_argument("--parent", type=str, default=None, help="Optional BF16 parent checkpoint for Stage-0 diff & delta gate")
    ap.add_argument("--quant", type=str, default="none", choices=["none", "bnb_int8", "bnb_nf4", "bnb_fp4"])
    ap.add_argument("--seed", type=int, default=20261230, help="Procedural probe randomization seed")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--dry", action="store_true", help="Run fast synthetic CPU smoke test")
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available() and not args.dry) else ("cpu" if args.dry else args.device))
    dt = torch.float32 if args.dry else getattr(torch, args.dtype)

    if args.dry:
        from transformers import LlamaConfig, LlamaForCausalLM
        from studies.borrowed_geometry.tests.test_circuit_health import _DummyWordTokenizer
        cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
        torch.manual_seed(args.seed)
        model = LlamaForCausalLM(cfg).to(device=dev, dtype=torch.float32).eval()
        tok = _DummyWordTokenizer(vocab_size=256)
        label = "dry_tiny_llama"
        s0 = stage0_weight_audit(model, l_ref=16)
        s1 = stage1_live_operator_battery(model, tok, device=dev, audit_seed=args.seed, lags=(8, 16), n_seqs_per_lag=2, n_items_per_probe=4)
        parent_s1 = None
    else:
        if not args.model:
            ap.error("--model is required unless --dry is set")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        parent_s1 = None
        parent_mod = None
        if args.parent:
            parent_mod = _load_model(args.parent, "none", device=dev, dtype=dt)
            parent_s1 = stage1_live_operator_battery(parent_mod, tok, device=dev, audit_seed=args.seed)
            if args.quant != "none":
                del parent_mod
                parent_mod = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        model = _load_model(args.model, args.quant, device=dev, dtype=dt)
        s0 = stage0_weight_audit(model, parent_model=parent_mod, l_ref=64) if args.quant == "none" else None
        s1 = stage1_live_operator_battery(model, tok, device=dev, audit_seed=args.seed)
        label = f"{args.model}" + (f" [{args.quant}]" if args.quant != "none" else "")

    md = render_health_card_markdown(label, s0, s1, parent_stage1=parent_s1)
    print(md)
    payload = strip_non_json({"model": label, "stage0": s0, "stage1": s1, "parent_stage1": parent_s1, "markdown": md})
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2))
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
