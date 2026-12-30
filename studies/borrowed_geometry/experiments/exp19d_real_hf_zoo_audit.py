#!/usr/bin/env python3
"""Exp 19D — Real-World Published HuggingFace Model Zoo & Real-Kernel Quantization Health Card Audit.

Evaluates 100% real off-the-shelf published HuggingFace checkpoints across:
  1. Real Post-Training / Alignment / Reasoning lineages (Base -> Instruct -> Math-SFT -> Hermes-3 -> DeepSeek-R1-Distill),
  2. Real fused-kernel production quantization (`bitsandbytes` LLM.int8(), NF4 double-quant, FP4 — zero fake hooks!),
using our <5-minute Two-Stage Circuit Health Card (`stage0_weight_audit` + `stage1_live_operator_battery`)
against legacy WikiText-2 PPL and real held-out benchmarks (4K-token Long-Context Passkey Haystack,
GSM8K CoT, and ARC-Challenge).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp19c_health_card_calibration import (
    _load_real_eval_corpora,
    eval_heldout_arc_mcq,
    eval_heldout_gsm8k_slice,
    eval_heldout_passkey_haystack,
    eval_wikitext2_ppl,
)
from studies.borrowed_geometry.lib.circuit_health import (
    _extract_model_operator_signatures,
    stage1_live_operator_battery,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


REAL_ZOO_SPECS: list[dict[str, Any]] = [
    # Qwen-2.5-7B Lineage + Real Fused Quantization Kernels
    {"id": "qwen25_7b_base_bf16", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-7B", "quant": "bf16", "stage": "base"},
    {"id": "qwen25_7b_inst_bf16", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bf16", "stage": "instruct"},
    {"id": "qwen25_7b_inst_int8", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_int8", "stage": "quant_int8"},
    {"id": "qwen25_7b_inst_nf4", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_nf4", "stage": "quant_nf4"},
    {"id": "qwen25_7b_inst_fp4", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_fp4", "stage": "quant_fp4"},
    {"id": "qwen25_math_7b_inst_bf16", "family": "qwen25_7b", "repo_id": "Qwen/Qwen2.5-Math-7B-Instruct", "quant": "bf16", "stage": "math_sft"},
    {"id": "deepseek_r1_distill_qwen7b_bf16", "family": "qwen25_7b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bf16", "stage": "r1_distill"},
    {"id": "deepseek_r1_distill_qwen7b_nf4", "family": "qwen25_7b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bnb_nf4", "stage": "r1_distill_nf4"},
    # Llama-3.1-8B Lineage + Real Fused Quantization Kernels
    {"id": "llama31_8b_base_bf16", "family": "llama31_8b", "repo_id": "NousResearch/Meta-Llama-3.1-8B", "quant": "bf16", "stage": "base"},
    {"id": "llama31_8b_inst_bf16", "family": "llama31_8b", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bf16", "stage": "instruct"},
    {"id": "llama31_8b_inst_int8", "family": "llama31_8b", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bnb_int8", "stage": "quant_int8"},
    {"id": "llama31_8b_inst_nf4", "family": "llama31_8b", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bnb_nf4", "stage": "quant_nf4"},
    {"id": "llama31_8b_inst_fp4", "family": "llama31_8b", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bnb_fp4", "stage": "quant_fp4"},
    {"id": "hermes3_llama31_8b_bf16", "family": "llama31_8b", "repo_id": "NousResearch/Hermes-3-Llama-3.1-8B", "quant": "bf16", "stage": "hermes_sft"},
    {"id": "deepseek_r1_distill_llama8b_bf16", "family": "llama31_8b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "quant": "bf16", "stage": "r1_distill"},
    {"id": "deepseek_r1_distill_llama8b_nf4", "family": "llama31_8b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "quant": "bnb_nf4", "stage": "r1_distill_nf4"},
    # Qwen-2.5-14B Scale Lineage + Real Fused Quantization Kernels (48GB L40S native!)
    {"id": "qwen25_14b_inst_bf16", "family": "qwen25_14b", "repo_id": "Qwen/Qwen2.5-14B-Instruct", "quant": "bf16", "stage": "instruct"},
    {"id": "qwen25_14b_inst_int8", "family": "qwen25_14b", "repo_id": "Qwen/Qwen2.5-14B-Instruct", "quant": "bnb_int8", "stage": "quant_int8"},
    {"id": "qwen25_14b_inst_nf4", "family": "qwen25_14b", "repo_id": "Qwen/Qwen2.5-14B-Instruct", "quant": "bnb_nf4", "stage": "quant_nf4"},
    {"id": "qwen25_14b_inst_fp4", "family": "qwen25_14b", "repo_id": "Qwen/Qwen2.5-14B-Instruct", "quant": "bnb_fp4", "stage": "quant_fp4"},
    {"id": "deepseek_r1_distill_qwen14b_bf16", "family": "qwen25_14b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "quant": "bf16", "stage": "r1_distill"},
    {"id": "deepseek_r1_distill_qwen14b_nf4", "family": "qwen25_14b", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "quant": "bnb_nf4", "stage": "r1_distill_nf4"},
    # Mistral-7B-v0.3 & Gemma-2-9B Real Fused Quantization Kernels
    {"id": "mistral7b_inst_bf16", "family": "mistral_gemma_bnb", "repo_id": "unsloth/mistral-7b-instruct-v0.3", "quant": "bf16", "stage": "instruct"},
    {"id": "mistral7b_inst_int8", "family": "mistral_gemma_bnb", "repo_id": "unsloth/mistral-7b-instruct-v0.3", "quant": "bnb_int8", "stage": "quant_int8"},
    {"id": "mistral7b_inst_nf4", "family": "mistral_gemma_bnb", "repo_id": "unsloth/mistral-7b-instruct-v0.3", "quant": "bnb_nf4", "stage": "quant_nf4"},
    {"id": "mistral7b_inst_fp4", "family": "mistral_gemma_bnb", "repo_id": "unsloth/mistral-7b-instruct-v0.3", "quant": "bnb_fp4", "stage": "quant_fp4"},
    {"id": "gemma2_9b_it_bf16", "family": "mistral_gemma_bnb", "repo_id": "unsloth/gemma-2-9b-it", "quant": "bf16", "stage": "instruct"},
    {"id": "gemma2_9b_it_int8", "family": "mistral_gemma_bnb", "repo_id": "unsloth/gemma-2-9b-it", "quant": "bnb_int8", "stage": "quant_int8"},
    {"id": "gemma2_9b_it_nf4", "family": "mistral_gemma_bnb", "repo_id": "unsloth/gemma-2-9b-it", "quant": "bnb_nf4", "stage": "quant_nf4"},
    {"id": "gemma2_9b_it_fp4", "family": "mistral_gemma_bnb", "repo_id": "unsloth/gemma-2-9b-it", "quant": "bnb_fp4", "stage": "quant_fp4"},
]


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_real_model(repo_id: str, quant: str, device: torch.device, compute_dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM

    if quant == "bf16":
        return AutoModelForCausalLM.from_pretrained(repo_id, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": device}).eval()

    from transformers import BitsAndBytesConfig

    if quant == "bnb_int8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "bnb_nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif quant == "bnb_fp4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Unknown quant mode: {quant}")
    return AutoModelForCausalLM.from_pretrained(repo_id, quantization_config=qcfg, device_map="auto").eval()


def run_real_zoo_audit(
    out_dir: Path,
    *,
    families: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if dry:
        specs = [{"id": "dry_zoo_base", "family": "dry", "repo_id": "dry", "quant": "bf16", "stage": "base"}]
    else:
        fam_set = set(families)
        specs = [s for s in REAL_ZOO_SPECS if s["family"] in fam_set]

    base_sigs: dict[str, dict[str, Any]] = {}

    for sp in specs:
        t0 = time.time()
        sid, fam, repo_id, quant = sp["id"], sp["family"], sp["repo_id"], sp["quant"]
        try:
            if dry:
                from transformers import LlamaConfig, LlamaForCausalLM
                from studies.borrowed_geometry.tests.test_circuit_health import _DummyWordTokenizer
                cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
                torch.manual_seed(19401)
                model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
                tok = _DummyWordTokenizer(vocab_size=256)
            else:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(repo_id)
                model = _load_real_model(repo_id, quant, device=device, compute_dtype=compute_dtype)
        except Exception as exc:
            print(f"  [Zoo | {sid:32s}] LOAD_ERROR: {type(exc).__name__}: {exc}", flush=True)
            records.append({**sp, "error": f"{type(exc).__name__}: {exc}"})
            atomic_write_json(out_dir / f"zoo_{sid}.json", strip_non_json(records[-1]))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            _cleanup()
            continue

        corpora = _load_real_eval_corpora(tok, dry=dry)
        # Stage-0 static audit (only when weights are standard float/bf16; quantized BnB kernels pack weights!)
        s0_diff = None
        if quant == "bf16":
            cur_sig = _extract_model_operator_signatures(model, l_ref=16 if dry else 64)
            if sp["stage"] == "base":
                base_sigs[fam] = cur_sig
            elif fam in base_sigs:
                bsig = base_sigs[fam]
                b_scores = sorted(
                    [(r["tr_qk_lo_norm"] + r["tr_ov_norm"], (r["layer"], r["head"])) for r in bsig["head_rows"]],
                    reverse=True,
                )
                top10 = {k for _, k in b_scores[: max(1, len(b_scores) // 10)]}
                ov_all, qk_all, ov_t10, ov_blk = [], [], [], []
                for k_h, v_c in cur_sig["ov_vecs"].items():
                    if k_h in bsig["ov_vecs"] and v_c.shape == bsig["ov_vecs"][k_h].shape:
                        vb = bsig["ov_vecs"][k_h]
                        dv = float(torch.linalg.norm(v_c.float() - vb.float()).item() / max(float(torch.linalg.norm(vb.float()).item()), 1e-12))
                        ov_all.append(dv)
                        (ov_t10 if k_h in top10 else ov_blk).append(dv)
                for k_h, v_c in cur_sig["qk_vecs"].items():
                    if k_h in bsig["qk_vecs"] and v_c.shape == bsig["qk_vecs"][k_h].shape:
                        vb = bsig["qk_vecs"][k_h]
                        qk_all.append(float(torch.linalg.norm(v_c.float() - vb.float()).item() / max(float(torch.linalg.norm(vb.float()).item()), 1e-12)))
                s0_diff = {
                    "mean_rel_qk_drift_vs_base": float(np.mean(qk_all)) if qk_all else None,
                    "mean_rel_ov_drift_vs_base": float(np.mean(ov_all)) if ov_all else None,
                    "top10_copy_head_ov_drift": float(np.mean(ov_t10)) if ov_t10 else None,
                    "bulk_head_ov_drift": float(np.mean(ov_blk)) if ov_blk else None,
                }
            if sp["stage"] != "base":
                del cur_sig
                _cleanup()

        s1 = stage1_live_operator_battery(
            model, tok, device=device, audit_seed=20261230,
            lags=(8, 16) if dry else (16, 64, 256, 512),
            n_seqs_per_lag=2 if dry else 12,
            n_items_per_probe=4 if dry else 24,
        )
        wt2_ppl = eval_wikitext2_ppl(
            model, tok, corpora["wt2_ids"], device=device,
            chunk_len=32 if dry else 512, n_chunks=2 if dry else 16,
        )
        if dry:
            passkey_acc, gsm_acc = 0.5, 0.5
        else:
            # Hard 8,000-char (~2K token) real WikiText-2 haystack to eliminate short-context ceiling!
            passkey_acc = eval_heldout_passkey_haystack(
                model, tok, corpora["haystack"], device=device, n_items=24, context_chars=8000,
            )
            gsm_acc = eval_heldout_gsm8k_slice(model, tok, corpora["gsm8k"], device=device)
        arc_acc = eval_heldout_arc_mcq(model, tok, corpora["arc"], device=device)

        p1, p2, p4 = s1["induction_lag_margin"], s1["multihop_pointer_chasing"], s1["trace_termination_integrity"]
        m1 = 1.0 / (1.0 + math.exp(-0.5 * float(p1["mean_signed_margin"])))
        m2 = 1.0 / (1.0 + math.exp(-0.5 * float(p2["mean_cand_margin"])))
        t4 = float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"]))
        mchi = round(100.0 * (0.35 * (0.5 * float(p1["mean_top1_acc"]) + 0.5 * m1) + 0.35 * (0.5 * float(p2["mean_cand_acc"]) + 0.5 * m2) + 0.30 * max(0.0, t4)), 2)

        rec: dict[str, Any] = {
            **sp,
            "stage0_diff_vs_base": s0_diff,
            "circuit_health_index": float(s1["circuit_health_index_100"]),
            "margin_chi": float(mchi),
            "stage1": s1,
            "wikitext2_ppl": float(wt2_ppl),
            "log_wikitext2_ppl": float(math.log(max(wt2_ppl, 1e-6))),
            "heldout_passkey_2k_acc": float(passkey_acc),
            "heldout_gsm8k_acc": float(gsm_acc),
            "heldout_arc_acc": float(arc_acc),
            "heldout_downstream_mean": float((passkey_acc + gsm_acc + arc_acc) / 3.0),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        records.append(rec)
        atomic_write_json(out_dir / f"zoo_{sid}.json", strip_non_json(rec))
        sync_dir_to_s3(out_dir, s3_sync_prefix)
        print(
            f"  [Zoo | {sid:32s}] CHI={rec['circuit_health_index']:5.1f} M-CHI={mchi:5.1f} | PPL={wt2_ppl:6.2f} | "
            f"PK2k={100*passkey_acc:5.1f}% GSM8K={100*gsm_acc:5.1f}% ARC={100*arc_acc:5.1f}% (Down={100*rec['heldout_downstream_mean']:5.1f}%)",
            flush=True,
        )
        del model
        _cleanup()

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp19d_real_hf_zoo_audit",
        "dry": bool(dry),
        "n_models": len(records),
        "records": records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 19D — Real-World HF Model Zoo & Real-Kernel Quantization Audit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--families", type=str, default="qwen25_7b,llama31_8b")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    run_real_zoo_audit(
        args.out_dir, families=fams, device=device, compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
