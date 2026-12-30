#!/usr/bin/env python3
"""Exp 19E — Circuit Health Production Serving Silent-Failure Audit, Native FP8,
5-Seed Reproducibility & High-Precision (n=256) Downstream Confirmation.

Closes the final three Systems/ML reviewer questions on `circuit-health` (M-CHI):
  1. `stability`: 5 independent random `audit_seed`s across 6 real models (Qwen2.5-7B-Inst,
     Llama-3.1-8B-Inst, DeepSeek-R1-Distill-Qwen-7B in BF16 and fused BnB-NF4) to measure
     exact seed variance (SD, ddof=1) and 5/5 traffic-light gate consistency.
  2. `serving`: Real-world inference/serving bugs & native FP8 precision on Qwen2.5-7B-Inst
     and Llama-3.1-8B-Inst (clean BF16, native FP8 E4M3 W+KV, native FP8 E5M2 KV, legacy
     rope_theta=10000 config bug, rope_scale=2.0 bug, attention QK scaling bugs 0.65x / 1.5x,
     and broken INT4 floor-vs-round K-cache zero-point bug) vs. WikiText-2 PPL & held-out
     Passkey-2K / GSM8K / ARC-Challenge.
  3. `confirm`: High-precision (n=256 GSM8K, n=256 ARC-Challenge, n=64 Passkey-2K)
     confirmation on key Exp 19D borderline fused BnB models to cut binomial SE in half.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch import Tensor, nn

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
from studies.borrowed_geometry.experiments.exp19d_real_hf_zoo_audit import _load_real_model
from studies.borrowed_geometry.lib.circuit_health import stage1_live_operator_battery
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


SERVING_REGIMES: tuple[str, ...] = (
    "clean_bf16",
    "fp8_e4m3_w_kv",
    "fp8_e5m2_kv",
    "bug_rope_theta_10k",
    "bug_rope_scale_2x",
    "bug_attn_scale_0.65x",
    "bug_attn_scale_1.5x",
    "bug_k_q4_floor",
)

STABILITY_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fp8_roundtrip(t: Tensor, fp8_dtype: torch.dtype, max_val: float, per_row: bool = True) -> Tensor:
    """Scaled native PyTorch FP8 round-trip (E4M3 max=448.0, E5M2 max=57344.0)."""
    orig_dtype = t.dtype
    xf = t.float()
    if per_row and xf.ndim >= 2:
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    else:
        amax = xf.abs().amax().clamp(min=1e-8)
    scale = amax / float(max_val)
    q = (xf / scale).clamp(-float(max_val), float(max_val)).to(fp8_dtype).float() * scale
    return q.to(dtype=orig_dtype)


def _k_q4_floor_bug(t: Tensor, block_size: int = 32) -> Tensor:
    """Classic off-by-half INT4 quantization implementation bug: torch.floor instead of torch.round."""
    orig_shape = t.shape
    orig_dtype = t.dtype
    d = orig_shape[-1]
    pad = (block_size - (d % block_size)) % block_size
    xf = t.float()
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    blk = xf.reshape(-1, block_size)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    # BUG: floor instead of round introduces systematic -0.5*scale negative bias across every K channel!
    q = torch.floor(blk / scale).clamp(-8.0, 7.0) * scale
    out = q.reshape(*orig_shape[:-1], d + pad)[..., :d]
    return out.to(dtype=orig_dtype)


def _iter_rotary_modules(model: nn.Module) -> list[nn.Module]:
    mods: list[nn.Module] = []
    seen: set[int] = set()
    for m in model.modules():
        if hasattr(m, "inv_freq") and isinstance(getattr(m, "inv_freq"), Tensor):
            if id(m) not in seen:
                seen.add(id(m))
                mods.append(m)
    return mods


@contextlib.contextmanager
def apply_serving_regime(model: nn.Module, regime: str) -> Iterator[None]:
    """Non-destructively inject a real production serving bug or native FP8 regime and restore cleanly."""
    if regime == "clean_bf16":
        yield
        return

    base = getattr(model, "model", model)
    layers = list(base.layers)
    handles: list[Any] = []
    saved_weights: list[tuple[nn.Parameter, Any]] = []
    saved_inv_freqs: list[tuple[nn.Module, Tensor]] = []
    tmp_dir: Path | None = None

    def _backup_param(param: nn.Parameter) -> None:
        nonlocal tmp_dir
        free_b = torch.cuda.mem_get_info()[0] if param.is_cuda else 0
        if param.is_cuda and free_b > 20 * (1024**3):
            saved_weights.append((param, param.detach().clone()))
        else:
            if tmp_dir is None:
                tmp_dir = Path(tempfile.mkdtemp(prefix="exp19e_bk_"))
            fp = tmp_dir / f"p_{len(saved_weights)}.pt"
            torch.save(param.detach().cpu(), fp)
            saved_weights.append((param, fp))

    try:
        if regime == "fp8_e4m3_w_kv":
            with torch.no_grad():
                for layer in layers:
                    for mod in layer.modules():
                        if isinstance(mod, nn.Linear):
                            _backup_param(mod.weight)
                            mod.weight.copy_(_fp8_roundtrip(mod.weight, torch.float8_e4m3fn, 448.0, per_row=True))

            def _fp8_kv_hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                return _fp8_roundtrip(out, torch.float8_e4m3fn, 448.0, per_row=True)

            for layer in layers:
                handles.append(layer.self_attn.k_proj.register_forward_hook(_fp8_kv_hook))
                handles.append(layer.self_attn.v_proj.register_forward_hook(_fp8_kv_hook))

        elif regime == "fp8_e5m2_kv":
            def _fp8_e5m2_hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                return _fp8_roundtrip(out, torch.float8_e5m2, 57344.0, per_row=True)

            for layer in layers:
                handles.append(layer.self_attn.k_proj.register_forward_hook(_fp8_e5m2_hook))
                handles.append(layer.self_attn.v_proj.register_forward_hook(_fp8_e5m2_hook))

        elif regime == "bug_rope_theta_10k":
            rot_mods = _iter_rotary_modules(model)
            if not rot_mods:
                raise RuntimeError("No rotary_emb module with inv_freq found on model")
            with torch.no_grad():
                for rm in rot_mods:
                    orig = rm.inv_freq.detach().clone()
                    saved_inv_freqs.append((rm, orig))
                    dim = int(orig.numel() * 2)
                    idx = torch.arange(0, dim, 2, device=orig.device, dtype=torch.float32)
                    bad_inv = 1.0 / (10000.0 ** (idx / float(dim)))
                    rm.inv_freq.copy_(bad_inv.to(dtype=orig.dtype))

        elif regime == "bug_rope_scale_2x":
            rot_mods = _iter_rotary_modules(model)
            if not rot_mods:
                raise RuntimeError("No rotary_emb module with inv_freq found on model")
            with torch.no_grad():
                for rm in rot_mods:
                    orig = rm.inv_freq.detach().clone()
                    saved_inv_freqs.append((rm, orig))
                    rm.inv_freq.copy_(orig * 0.5)

        elif regime in ("bug_attn_scale_0.65x", "bug_attn_scale_1.5x"):
            mult = 0.65 if "0.65" in regime else 1.5

            def _make_q_scale(c: float):
                def _hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return out * c
                return _hook

            for layer in layers:
                handles.append(layer.self_attn.q_proj.register_forward_hook(_make_q_scale(mult)))

        elif regime == "bug_k_q4_floor":
            def _floor_hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                return _k_q4_floor_bug(out, block_size=32)

            for layer in layers:
                handles.append(layer.self_attn.k_proj.register_forward_hook(_floor_hook))

        else:
            raise ValueError(f"Unknown serving regime: {regime}")

        yield
    finally:
        for h in handles:
            h.remove()
        if saved_inv_freqs:
            with torch.no_grad():
                for rm, orig in saved_inv_freqs:
                    rm.inv_freq.copy_(orig.to(device=rm.inv_freq.device, dtype=rm.inv_freq.dtype))
        if saved_weights:
            with torch.no_grad():
                for param, orig in saved_weights:
                    if isinstance(orig, Path):
                        t = torch.load(orig, map_location="cpu", weights_only=True)
                        param.copy_(t.to(device=param.device, dtype=param.dtype))
                        del t
                    else:
                        param.copy_(orig.to(device=param.device, dtype=param.dtype))
        if tmp_dir is not None:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        _cleanup()


def _load_large_confirm_corpora(tokenizer: Any, *, n_gsm: int, n_arc: int, dry: bool) -> dict[str, Any]:
    if dry:
        base = _load_real_eval_corpora(tokenizer, dry=True)
        return {
            "haystack_text": base["haystack"],
            "gsm_items": base["gsm8k"][:n_gsm],
            "arc_items": base["arc"][:n_arc],
        }
    from datasets import load_dataset

    wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [r["text"] for r in wt2 if isinstance(r.get("text"), str) and len(r["text"].strip()) > 60]
    haystack_text = "\n\n".join(texts[40:]) if len(texts) > 60 else "\n\n".join(texts)

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items: list[tuple[str, str]] = []
    for i in range(min(int(n_gsm), len(gsm_ds))):
        q = str(gsm_ds[i]["question"]).strip()
        a = str(gsm_ds[i]["answer"]).strip()
        m = re.search(r"####\s*(-?\d[\d,\.]*)", a)
        if m:
            gsm_items.append((q, m.group(1).replace(",", "").strip()))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items: list[tuple[str, list[str], int]] = []
    key_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    for i in range(min(int(n_arc), len(arc_ds))):
        row = arc_ds[i]
        ch = list(row["choices"]["text"])
        ak = str(row["answerKey"]).strip()
        if ak in key_map and key_map[ak] < len(ch) and len(ch) >= 4:
            arc_items.append((str(row["question"]).strip(), ch[:4], key_map[ak]))

    return {"haystack_text": haystack_text, "gsm_items": gsm_items, "arc_items": arc_items}


def _make_dry_model(device: torch.device):
    from transformers import LlamaConfig, LlamaForCausalLM
    from studies.borrowed_geometry.tests.test_circuit_health import _DummyWordTokenizer

    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    torch.manual_seed(19501)
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
    tok = _DummyWordTokenizer(vocab_size=256)
    return model, tok


def run_part_stability(
    out_dir: Path,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp 19E-1] 5-Seed Audit Stability & Gate Reproducibility ================", flush=True)
    specs = (
        [{"id": "dry_bf16", "repo_id": "dry", "quant": "bf16"}, {"id": "dry_nf4", "repo_id": "dry", "quant": "bf16"}]
        if dry
        else [
            {"id": "qwen25_7b_inst_bf16", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bf16"},
            {"id": "qwen25_7b_inst_nf4", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_nf4"},
            {"id": "deepseek_r1_qwen7b_bf16", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bf16"},
            {"id": "deepseek_r1_qwen7b_nf4", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bnb_nf4"},
            {"id": "llama31_8b_inst_bf16", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bf16"},
            {"id": "llama31_8b_inst_nf4", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bnb_nf4"},
        ]
    )
    seeds = STABILITY_SEEDS[:3] if dry else STABILITY_SEEDS
    lags = (8, 16) if dry else (16, 64, 256, 512)
    n_seqs = 3 if dry else 12
    n_items = 4 if dry else 24

    records: dict[str, Any] = {}
    for sp in specs:
        sid = sp["id"]
        if dry:
            model, tok = _make_dry_model(device)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(sp["repo_id"])
            model = _load_real_model(sp["repo_id"], sp["quant"], device=device, compute_dtype=compute_dtype)

        per_seed = []
        for sd in seeds:
            s1 = stage1_live_operator_battery(
                model, tok, device=device, audit_seed=int(sd),
                lags=lags, n_seqs_per_lag=n_seqs, n_items_per_probe=n_items,
            )
            per_seed.append({
                "audit_seed": int(sd),
                "chi": float(s1["circuit_health_index_100"]),
                "mchi": float(s1["margin_circuit_health_index_100"]),
                "p1_margin": float(s1["induction_lag_margin"]["mean_signed_margin"]),
                "p2_margin": float(s1["multihop_pointer_chasing"]["mean_cand_margin"]),
                "p4_acc": float(s1["trace_termination_integrity"]["final_state_cand_acc"]),
                "rep4": float(s1["trace_termination_integrity"]["greedy_rep4_loop_rate"]),
                "elapsed_sec": float(s1["elapsed_sec"]),
            })
        mchis = np.array([r["mchi"] for r in per_seed], dtype=np.float64)
        chis = np.array([r["chi"] for r in per_seed], dtype=np.float64)
        rec = {
            **sp,
            "seeds": list(seeds),
            "per_seed": per_seed,
            "mchi_mean": float(np.mean(mchis)),
            "mchi_sd": float(np.std(mchis, ddof=1)) if len(mchis) > 1 else 0.0,
            "chi_mean": float(np.mean(chis)),
            "chi_sd": float(np.std(chis, ddof=1)) if len(chis) > 1 else 0.0,
        }
        records[sid] = rec
        print(
            f"  [Stability | {sid:26s}] M-CHI={rec['mchi_mean']:5.2f} ± {rec['mchi_sd']:.2f} "
            f"| CHI={rec['chi_mean']:5.2f} ± {rec['chi_sd']:.2f}",
            flush=True,
        )
        del model
        _cleanup()
        atomic_write_json(out_dir / "part1_stability.json", strip_non_json({"schema_version": SCHEMA_VERSION, "records": records}))
        sync_dir_to_s3(out_dir, s3_sync_prefix)

    # Paired NF4 - BF16 gate agreement across seeds
    paired_gates: dict[str, Any] = {}
    pair_defs = (
        [("dry", "dry_bf16", "dry_nf4")]
        if dry
        else [
            ("qwen25_7b_inst", "qwen25_7b_inst_bf16", "qwen25_7b_inst_nf4"),
            ("deepseek_r1_qwen7b", "deepseek_r1_qwen7b_bf16", "deepseek_r1_qwen7b_nf4"),
            ("llama31_8b_inst", "llama31_8b_inst_bf16", "llama31_8b_inst_nf4"),
        ]
    )
    for nm, k_b, k_q in pair_defs:
        if k_b in records and k_q in records:
            dms = [records[k_q]["per_seed"][i]["mchi"] - records[k_b]["per_seed"][i]["mchi"] for i in range(len(seeds))]
            gates = ["GREEN" if d >= -3.0 else ("YELLOW" if d >= -8.0 else "RED") for d in dms]
            paired_gates[nm] = {
                "delta_mchi_per_seed": [round(float(d), 2) for d in dms],
                "delta_mchi_mean": float(np.mean(dms)),
                "delta_mchi_sd": float(np.std(dms, ddof=1)) if len(dms) > 1 else 0.0,
                "gates_per_seed": gates,
            }
            print(f"  [Paired Gate | {nm:20s}] ΔM-CHI={paired_gates[nm]['delta_mchi_mean']:+.2f} ± {paired_gates[nm]['delta_mchi_sd']:.2f} | gates={gates}", flush=True)

    out = {"schema_version": SCHEMA_VERSION, "part": "stability", "records": records, "paired_gates": paired_gates}
    atomic_write_json(out_dir / "part1_stability.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return out


def run_part_serving(
    out_dir: Path,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
    serving_models: Sequence[str] | None = None,
    serving_lags: Sequence[int] | None = None,
) -> dict[str, Any]:
    print("\n================ [Exp 19E-2] Production Serving Silent-Failure & Native FP8 Audit ================", flush=True)
    known_models = {
        "qwen25_7b_inst": "Qwen/Qwen2.5-7B-Instruct",
        "llama31_8b_inst": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "qwen25_3b_inst": "Qwen/Qwen2.5-3B-Instruct",
        "llama32_3b_inst": "unsloth/Llama-3.2-3B-Instruct",
    }
    if dry:
        models = [{"key": "dry_llama", "repo_id": "dry"}]
    elif serving_models:
        models = [{"key": k, "repo_id": known_models[k]} for k in serving_models]
    else:
        models = [
            {"key": "qwen25_7b_inst", "repo_id": known_models["qwen25_7b_inst"]},
            {"key": "llama31_8b_inst", "repo_id": known_models["llama31_8b_inst"]},
        ]
    lags_use = (8, 16) if dry else (tuple(int(x) for x in serving_lags) if serving_lags else (16, 64, 256, 512))
    regimes = SERVING_REGIMES if not dry else SERVING_REGIMES
    all_rows: list[dict[str, Any]] = []

    for mspec in models:
        mkey, repo_id = mspec["key"], mspec["repo_id"]
        if dry:
            model, tok = _make_dry_model(device)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = _load_real_model(repo_id, "bf16", device=device, compute_dtype=compute_dtype)

        corpora = _load_real_eval_corpora(tok, dry=dry)
        base_mchi: float | None = None
        base_ppl: float | None = None
        base_down: float | None = None

        for reg in regimes:
            t0 = time.time()
            with apply_serving_regime(model, reg):
                s1 = stage1_live_operator_battery(
                    model, tok, device=device, audit_seed=20261230,
                    lags=lags_use,
                    n_seqs_per_lag=3 if dry else (6 if max(lags_use) >= 1024 else 12),
                    n_items_per_probe=4 if dry else 24,
                )
                ppl = eval_wikitext2_ppl(
                    model, tok, corpora["wt2_ids"], device=device,
                    chunk_len=64 if dry else 512, n_chunks=4 if dry else 16,
                )
                pk2k = eval_heldout_passkey_haystack(
                    model, tok, corpora["haystack"], device=device,
                    n_items=2 if dry else 24, context_chars=300 if dry else 8000,
                )
                pk4k = eval_heldout_passkey_haystack(
                    model, tok, corpora["haystack"], device=device,
                    n_items=2 if dry else 16, context_chars=450 if dry else 16000, seed=19522,
                )
                gsm = eval_heldout_gsm8k_slice(model, tok, corpora["gsm8k"], device=device)
                arc = eval_heldout_arc_mcq(model, tok, corpora["arc"], device=device)

            mchi = float(s1["margin_circuit_health_index_100"])
            chi = float(s1["circuit_health_index_100"])
            down = float((pk2k + gsm + arc) / 3.0)
            down4 = float((pk2k + pk4k + gsm + arc) / 4.0)
            if reg == "clean_bf16":
                base_mchi, base_ppl, base_down = mchi, ppl, down
            dm = mchi - (base_mchi if base_mchi is not None else mchi)
            dppl_pct = 100.0 * (ppl - (base_ppl or ppl)) / max(base_ppl or 1.0, 1e-6)
            ddown_pp = 100.0 * (down - (base_down if base_down is not None else down))
            gate = "GREEN" if dm >= -3.0 else ("YELLOW" if dm >= -8.0 else "RED")

            rec = {
                "model_key": mkey,
                "repo_id": repo_id,
                "regime": reg,
                "circuit_health_index": chi,
                "margin_chi": mchi,
                "delta_mchi": round(dm, 2),
                "gate": gate,
                "wikitext2_ppl": ppl,
                "delta_ppl_pct": round(dppl_pct, 2),
                "heldout_passkey_2k_acc": pk2k,
                "heldout_passkey_4k_acc": pk4k,
                "heldout_gsm8k_acc": gsm,
                "heldout_arc_acc": arc,
                "heldout_downstream_mean": down,
                "heldout_downstream4_mean": down4,
                "delta_down_pp": round(ddown_pp, 2),
                "stage1": s1,
                "elapsed_sec": round(time.time() - t0, 2),
            }
            all_rows.append(rec)
            print(
                f"  [Serving | {mkey:14s} | {reg:22s}] M-CHI={mchi:5.2f} (Δ={dm:+6.2f} {gate:6s}) | "
                f"PPL={ppl:7.2f} ({dppl_pct:+6.1f}%) | PK2k={pk2k*100:4.0f}% PK4k={pk4k*100:4.0f}% "
                f"GSM={gsm*100:4.1f}% ARC={arc*100:4.1f}% Down={down*100:4.1f}%",
                flush=True,
            )
            atomic_write_json(out_dir / "part2_serving_bugs.json", strip_non_json({"schema_version": SCHEMA_VERSION, "records": all_rows}))
            sync_dir_to_s3(out_dir, s3_sync_prefix)

        del model
        _cleanup()

    out = {"schema_version": SCHEMA_VERSION, "part": "serving", "records": all_rows}
    atomic_write_json(out_dir / "part2_serving_bugs.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return out


def run_part_confirm(
    out_dir: Path,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    print("\n================ [Exp 19E-3] High-Precision (n=256) Downstream Confirmation ================", flush=True)
    specs = (
        [{"id": "dry_bf16", "repo_id": "dry", "quant": "bf16"}]
        if dry
        else [
            {"id": "qwen25_7b_inst_bf16", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bf16"},
            {"id": "qwen25_7b_inst_nf4", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_nf4"},
            {"id": "qwen25_7b_inst_fp4", "repo_id": "Qwen/Qwen2.5-7B-Instruct", "quant": "bnb_fp4"},
            {"id": "deepseek_r1_qwen7b_bf16", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bf16"},
            {"id": "deepseek_r1_qwen7b_nf4", "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "quant": "bnb_nf4"},
            {"id": "llama31_8b_inst_bf16", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bf16"},
            {"id": "llama31_8b_inst_nf4", "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct", "quant": "bnb_nf4"},
        ]
    )
    n_gsm = 4 if dry else 256
    n_arc = 4 if dry else 256
    n_pk = 2 if dry else 64

    rows: list[dict[str, Any]] = []
    for sp in specs:
        t0 = time.time()
        sid = sp["id"]
        if dry:
            model, tok = _make_dry_model(device)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(sp["repo_id"])
            model = _load_real_model(sp["repo_id"], sp["quant"], device=device, compute_dtype=compute_dtype)

        corpora = _load_large_confirm_corpora(tok, n_gsm=n_gsm, n_arc=n_arc, dry=dry)
        pk = eval_heldout_passkey_haystack(
            model, tok, corpora["haystack_text"], device=device,
            n_items=n_pk, context_chars=300 if dry else 8000,
        )
        gsm = eval_heldout_gsm8k_slice(model, tok, corpora["gsm_items"], device=device)
        arc = eval_heldout_arc_mcq(model, tok, corpora["arc_items"], device=device)
        down = float((pk + gsm + arc) / 3.0)
        rec = {
            **sp,
            "n_gsm": len(corpora["gsm_items"]),
            "n_arc": len(corpora["arc_items"]),
            "n_passkey": n_pk,
            "passkey_2k_acc": pk,
            "gsm8k_acc": gsm,
            "arc_acc": arc,
            "downstream_mean": down,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        rows.append(rec)
        print(
            f"  [Confirm n={len(corpora['gsm_items'])} | {sid:26s}] PK={pk*100:5.1f}% | "
            f"GSM8K={gsm*100:5.1f}% | ARC={arc*100:5.1f}% | Down={down*100:5.1f}% ({rec['elapsed_sec']:.1f}s)",
            flush=True,
        )
        del model
        _cleanup()
        atomic_write_json(out_dir / "part3_confirm_n256.json", strip_non_json({"schema_version": SCHEMA_VERSION, "records": rows}))
        sync_dir_to_s3(out_dir, s3_sync_prefix)

    out = {"schema_version": SCHEMA_VERSION, "part": "confirm", "records": rows}
    atomic_write_json(out_dir / "part3_confirm_n256.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 19E: Serving Silent-Bug Audit, 5-Seed Stability & n=256 Confirmation")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--parts", type=str, default="stability,serving,confirm")
    p.add_argument("--serving-models", type=str, default=None)
    p.add_argument("--serving-lags", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--dry", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device, bool(args.dry))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parts = [s.strip().lower() for s in args.parts.split(",") if s.strip()]
    s_models = [s.strip() for s in args.serving_models.split(",") if s.strip()] if args.serving_models else None
    s_lags = [int(s.strip()) for s in args.serving_lags.split(",") if s.strip()] if args.serving_lags else None

    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "experiment": "exp19e_serving_bugs_and_stability", "dry": bool(args.dry)}
    if "stability" in parts:
        summary["stability"] = run_part_stability(args.out_dir, device=device, compute_dtype=dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry)
    if "serving" in parts:
        summary["serving"] = run_part_serving(args.out_dir, device=device, compute_dtype=dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry, serving_models=s_models, serving_lags=s_lags)
    if "confirm" in parts:
        summary["confirm"] = run_part_confirm(args.out_dir, device=device, compute_dtype=dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry)

    atomic_write_json(args.out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(args.out_dir, args.s3_sync_prefix)
    print(f"\n[Exp 19E DONE] Saved summary to {args.out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
