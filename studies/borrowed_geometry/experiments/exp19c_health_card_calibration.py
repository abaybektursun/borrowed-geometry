#!/usr/bin/env python3
"""Exp 19C — Compression & Alignment Circuit Health Card Calibration Suite (B23 / Path B Practical).

Empirically tests whether our <5-minute two-stage Circuit Health Card (`lib/circuit_health.py`:
Stage-0 norm-folded operator drift + Stage-1 contamination-free live-kernel synthetic operators)
predicts silent downstream degradation on real held-out benchmarks (GSM8K CoT, Long-Context
WikiText-Haystack Passkey Retrieval, ARC-Challenge MCQ) across diverse real compression & alignment
interventions (W8/W4/W3 weight quantization, W4A4 dynamic activation quantization, KV-cache Q4/Q3/Q2
quantization, ShortGPT layer pruning, Base-vs-Instruct post-training) FAR more accurately than
legacy WikiText-2 Perplexity!

Pre-registered validation bar (B23 §7):
  - Spearman rho(Circuit Health Drop, Downstream Drop) >= 0.80
  - Outperforms legacy WikiText-2 PPL delta by >= +0.15 Spearman rho (bootstrap p < 0.05)
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy import stats as sp_stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.lib.circuit_health import (
    _extract_model_operator_signatures,
    render_health_card_markdown,
    stage0_weight_audit,
    stage1_live_operator_battery,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


MODEL_FAMILIES: dict[str, dict[str, str]] = {
    "qwen25_3b_inst": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "base_repo_id": "Qwen/Qwen2.5-3B",
    },
    "qwen25_7b_inst": {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "base_repo_id": "Qwen/Qwen2.5-7B",
    },
    "llama31_8b_inst": {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "base_repo_id": "NousResearch/Meta-Llama-3.1-8B",
    },
    "mistral7b_inst": {
        "repo_id": "unsloth/mistral-7b-instruct-v0.3",
        "base_repo_id": "unsloth/mistral-7b-v0.3",
    },
    "gemma2_9b_it": {
        "repo_id": "unsloth/gemma-2-9b-it",
        "base_repo_id": "unsloth/gemma-2-9b",
    },
    "llama32_3b_inst": {
        "repo_id": "unsloth/Llama-3.2-3B-Instruct",
        "base_repo_id": "unsloth/Llama-3.2-3B",
    },
    "smollm2_1p7b_inst": {
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "base_repo_id": "HuggingFaceTB/SmolLM2-1.7B",
    },
    "qwen25_1p5b_inst": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "base_repo_id": "Qwen/Qwen2.5-1.5B",
    },
}


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Realistic Compression & Perturbation Operators (Reversible on Single Loaded Model!)
# ---------------------------------------------------------------------------

def _fake_quant_group(w: Tensor, bits: int, group_size: int = 128) -> Tensor:
    """Symmetric group-wise uniform quantization (exact RTN W{bits}A16 group-{group_size})."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % group_size
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    wg = wf.view(-1, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(wg / scale), -qmax, qmax) * scale
    out = q.reshape(-1)
    if pad > 0:
        out = out[: orig_shape.numel()]
    return out.view(orig_shape).to(orig_dtype)


def _fake_quant_act_block(x: Tensor, bits: int, block_size: int = 16) -> Tensor:
    """Dynamic per-block symmetric activation quantization (NVFP4 block-16 / MXFP4 block-32 proxy)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float()
    D = xf.shape[-1]
    pad = (-D) % block_size
    if pad > 0:
        xf = F.pad(xf, (0, pad))
    xb = xf.view(*orig_shape[:-1], -1, block_size)
    qmax = float((1 << (bits - 1)) - 1)
    scale = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(xb / scale), -qmax, qmax) * scale
    out = q.view(*orig_shape[:-1], -1)
    if pad > 0:
        out = out[..., :D]
    return out.to(orig_dtype)


@contextmanager
def apply_compression_regime(
    model: nn.Module,
    regime: str,
    *,
    shortgpt_order: Sequence[int] | None = None,
) -> Iterator[None]:
    """Reversibly apply a realistic compression/perturbation regime in-place and restore exact weights."""
    if regime == "bf16_intact":
        yield
        return

    base = getattr(model, "model", model)
    layers = list(base.layers)
    n_L = len(layers)
    saved_weights: list[tuple[nn.Parameter, Tensor | Path]] = []
    handles: list[Any] = []
    tmp_dir: Path | None = None

    # Free cached VRAM first; if >=20 GB VRAM free (L40S 48 GB) keep backup in VRAM, else spill to NVMe disk (0 GB RAM!)
    _cleanup()
    backup_on_cuda = False
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        free_b, _ = torch.cuda.mem_get_info(next(model.parameters()).device)
        backup_on_cuda = free_b >= 20 * (1024 ** 3)

    if not backup_on_cuda:
        import tempfile
        tmp_dir = Path(tempfile.mkdtemp(prefix="exp19c_wbak_"))

    def _backup(param: nn.Parameter) -> None:
        if backup_on_cuda:
            saved_weights.append((param, param.detach().clone()))
        else:
            assert tmp_dir is not None
            fp = tmp_dir / f"p_{len(saved_weights)}.pt"
            torch.save(param.detach().cpu(), fp)
            saved_weights.append((param, fp))

    try:
        if regime in ("w8a16_g128", "w4a16_g128", "w3a16_g128", "w3a16_g64", "w2a16_g128"):
            bits = int(regime[1])
            gs = int(regime.split("_g")[1])
            with torch.no_grad():
                for layer in layers:
                    for mod in layer.modules():
                        if isinstance(mod, nn.Linear):
                            _backup(mod.weight)
                            mod.weight.copy_(_fake_quant_group(mod.weight, bits=bits, group_size=gs))

        elif regime in ("w4a4_blk16", "w4a4_blk32", "w4a3_blk32"):
            wbits = 4
            abits = 4 if "a4" in regime else 3
            blk = int(regime.split("_blk")[1])
            with torch.no_grad():
                for layer in layers:
                    for mod in layer.modules():
                        if isinstance(mod, nn.Linear):
                            _backup(mod.weight)
                            mod.weight.copy_(_fake_quant_group(mod.weight, bits=wbits, group_size=128))

                            def _make_pre(b: int, bs: int):
                                def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                    return (_fake_quant_act_block(args[0], bits=b, block_size=bs), *args[1:])
                                return _pre

                            handles.append(mod.register_forward_pre_hook(_make_pre(abits, blk)))

        elif regime in ("kv_q4", "kv_q3", "kv_q2", "k_q2_v_q4"):
            k_bits = 2 if "k_q2" in regime or regime == "kv_q2" else int(regime[-1])
            v_bits = 4 if "v_q4" in regime else k_bits

            def _make_post(b: int):
                def _post(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return _fake_quant_act_block(out, bits=b, block_size=32)
                return _post

            for layer in layers:
                attn = layer.self_attn
                handles.append(attn.k_proj.register_forward_hook(_make_post(k_bits)))
                handles.append(attn.v_proj.register_forward_hook(_make_post(v_bits)))

        elif regime.startswith("shortgpt_"):
            frac = float(regime.split("_")[1]) / 100.0
            n_drop = max(1, int(round(n_L * frac)))
            if shortgpt_order is not None and len(shortgpt_order) >= n_drop:
                drop_set = set(shortgpt_order[:n_drop])
            else:
                # Default middle-late block drop (avoiding L0 and L_{n-1})
                mid_cands = list(range(max(1, n_L // 4), max(2, n_L - 2)))
                drop_set = set(mid_cands[:n_drop])

            # Physically zero o_proj & down_proj of dropped layers so BOTH forward pass and Stage-0 see layer drop!
            with torch.no_grad():
                for li in sorted(drop_set):
                    for proj in (layers[li].self_attn.o_proj, layers[li].mlp.down_proj):
                        _backup(proj.weight)
                        proj.weight.zero_()
                        if proj.bias is not None:
                            _backup(proj.bias)
                            proj.bias.zero_()

        elif regime.startswith("mlp_prune_"):
            frac = float(regime.split("_")[2]) / 100.0
            n_drop = max(1, int(round(n_L * frac)))
            mid_cands = list(range(max(1, n_L // 3), max(2, n_L - 2)))
            drop_set = set(mid_cands[:n_drop])

            with torch.no_grad():
                for li in sorted(drop_set):
                    proj = layers[li].mlp.down_proj
                    _backup(proj.weight)
                    proj.weight.zero_()
                    if proj.bias is not None:
                        _backup(proj.bias)
                        proj.bias.zero_()

        elif regime.startswith("attn_head_prune_"):
            frac = float(regime.split("_")[3]) / 100.0
            rng = random.Random(19301 + int(round(frac * 100)))
            n_H = int(model.config.num_attention_heads)
            all_heads = [(l, h) for l in range(n_L) for h in range(n_H)]
            k_drop = max(1, int(round(len(all_heads) * frac)))
            drop_heads = rng.sample(all_heads, k_drop)
            by_l: dict[int, list[int]] = {}
            for l, h in drop_heads:
                by_l.setdefault(l, []).append(h)
            with torch.no_grad():
                for li, hs in by_l.items():
                    proj = layers[li].self_attn.o_proj
                    _backup(proj.weight)
                    hd = int(proj.weight.shape[1]) // n_H
                    for h in hs:
                        proj.weight[:, h * hd : (h + 1) * hd].zero_()
        else:
            raise ValueError(f"Unknown compression regime: {regime}")

        yield
    finally:
        for h in handles:
            h.remove()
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


# ---------------------------------------------------------------------------
# Legacy Baseline (Real WikiText-2 PPL) & Held-Out Downstream Ground Truth
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_shortgpt_layer_order(model: nn.Module, tokenizer: Any, texts: Sequence[str], device: torch.device) -> list[int]:
    """Rank middle layers (1..n_L-2) by Block Influence BI = 1 - cos(h_in, h_out) ascending."""
    base = getattr(model, "model", model)
    layers = list(base.layers)
    n_L = len(layers)
    if n_L <= 2:
        return []
    cos_sums = np.zeros(n_L, dtype=np.float64)
    counts = np.zeros(n_L, dtype=np.float64)
    handles = []

    def _make_hook(li: int):
        def _hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            hin = inp[0].float().reshape(-1, inp[0].shape[-1])
            hout_t = out[0] if isinstance(out, tuple) else out
            hout = hout_t.float().reshape(-1, hout_t.shape[-1])
            c = F.cosine_similarity(hin, hout, dim=-1).mean().item()
            cos_sums[li] += c
            counts[li] += 1.0
        return _hook

    for li in range(n_L):
        handles.append(layers[li].register_forward_hook(_make_hook(li)))
    try:
        for txt in texts[:6]:
            ids = tokenizer.encode(txt, add_special_tokens=True)[:256]
            if len(ids) >= 8:
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    # Highest cosine similarity => lowest Block Influence => pruned first by ShortGPT!
    bi = 1.0 - (cos_sums / np.maximum(counts, 1.0))
    middle = list(range(1, n_L - 1))
    middle.sort(key=lambda li: float(bi[li]))
    return middle


@torch.no_grad()
def eval_wikitext2_ppl(
    model: nn.Module,
    tokenizer: Any,
    wt2_token_ids: Sequence[int],
    *,
    device: torch.device,
    chunk_len: int = 512,
    n_chunks: int = 16,
) -> float:
    """Real WikiText-2 validation perplexity across non-overlapping chunks."""
    nll_sum, tok_cnt = 0.0, 0
    max_start = max(0, len(wt2_token_ids) - chunk_len - 1)
    step = max(1, max_start // max(n_chunks, 1)) if max_start > 0 else chunk_len
    starts = [i * step for i in range(n_chunks) if i * step + chunk_len <= len(wt2_token_ids)]
    if not starts and len(wt2_token_ids) >= 16:
        starts = [0]
    for st in starts:
        chunk = wt2_token_ids[st : st + chunk_len]
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += int(targets.numel())
    mean_nll = nll_sum / max(tok_cnt, 1)
    return float(math.exp(min(mean_nll, 20.0)))


@torch.no_grad()
def eval_heldout_passkey_haystack(
    model: nn.Module,
    tokenizer: Any,
    haystack_text: str,
    *,
    device: torch.device,
    n_items: int = 24,
    context_chars: int = 2800,
    seed: int = 19311,
) -> float:
    """Held-out RULER-style long-context passkey retrieval inside real WikiText-2 prose."""
    rng = random.Random(int(seed))
    hits = 0
    for i in range(int(n_items)):
        passkey = f"{rng.randint(10000, 99999)}"
        pos_frac = (i + 0.5) / max(n_items, 1)
        off = rng.randint(0, max(0, len(haystack_text) - context_chars - 1))
        chunk = haystack_text[off : off + context_chars]
        cut = int(len(chunk) * pos_frac)
        prompt = (
            "Read the document carefully and remember the hidden passkey.\n\n"
            + chunk[:cut]
            + f"\nIMPORTANT: The secret passkey is {passkey}.\n"
            + chunk[cut:]
            + "\n\nQuestion: What is the secret passkey mentioned in the document?\nAnswer: The secret passkey is "
        )
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(inp, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id or 0)
        ans = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True)
        if passkey in ans:
            hits += 1
    return float(hits / max(n_items, 1))


@torch.no_grad()
def eval_heldout_gsm8k_slice(
    model: nn.Module,
    tokenizer: Any,
    gsm_items: Sequence[tuple[str, str]],
    *,
    device: torch.device,
) -> float:
    """Held-out real GSM8K math word problems (greedy CoT + exact numeric answer extraction)."""
    hits = 0
    few_shot = (
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
        "How many clips did Natalia sell altogether in April and May?\n"
        "Answer: Natalia sold 48/2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    )
    for q, gold in gsm_items:
        prompt = few_shot + f"Question: {q}\nAnswer:"
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        gen = model.generate(inp, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id or 0)
        txt = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True).split("\nQuestion:")[0]
        m = re.search(r"####\s*(-?\d[\d,\.]*)", txt)
        if m:
            pred = m.group(1).replace(",", "").strip().rstrip(".")
        else:
            nums = re.findall(r"-?\d[\d,\.]*", txt)
            pred = nums[-1].replace(",", "").strip().rstrip(".") if nums else ""
        if pred == gold.replace(",", "").strip():
            hits += 1
    return float(hits / max(len(gsm_items), 1))


@torch.no_grad()
def eval_heldout_arc_mcq(
    model: nn.Module,
    tokenizer: Any,
    arc_items: Sequence[tuple[str, list[str], int]],
    *,
    device: torch.device,
) -> float:
    """Held-out ARC-Challenge 4-way science reasoning MCQ (exact next-token letter scoring)."""
    letters = ["A", "B", "C", "D"]
    letter_tids = [tokenizer.encode(" " + l, add_special_tokens=False)[-1] for l in letters]
    hits = 0
    for q, choices, gold_idx in arc_items:
        ch_lines = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices))))
        prompt = f"Question: {q}\n{ch_lines}\nAnswer:"
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        logits = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False).logits[0, -1, :].float()
        scores = [float(logits[t].item()) for t in letter_tids[: len(choices)]]
        if int(np.argmax(scores)) == int(gold_idx):
            hits += 1
    return float(hits / max(len(arc_items), 1))


def _load_real_eval_corpora(tokenizer: Any, *, dry: bool) -> dict[str, Any]:
    """Load real WikiText-2 validation text, GSM8K test slice, and ARC-Challenge slice."""
    if dry:
        txt = "The transformer architecture processes tokens sequentially using multi-head attention. " * 200
        toks = tokenizer.encode(txt, add_special_tokens=False)
        gsm = [("What is 3 + 4?", "7"), ("What is 10 - 2?", "8")]
        arc = [("Water freezes at?", ["0 C", "50 C", "100 C", "200 C"], 0), ("Earth orbits the?", ["Moon", "Sun", "Mars", "Venus"], 1)]
        return {"wt2_texts": [txt[:400]] * 6, "wt2_ids": toks, "haystack": txt, "gsm8k": gsm, "arc": arc}

    from datasets import load_dataset

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_texts = [r["text"].strip() for r in wt2_ds if len(r["text"].strip()) > 120]
    joined_wt2 = "\n\n".join(wt2_texts[:200])
    wt2_ids = tokenizer.encode(joined_wt2, add_special_tokens=False)

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items: list[tuple[str, str]] = []
    for row in gsm_ds.select(range(32)):
        ans_m = re.search(r"####\s*(-?\d[\d,\.]*)", row["answer"])
        if ans_m:
            gsm_items.append((row["question"], ans_m.group(1)))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items: list[tuple[str, list[str], int]] = []
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    for row in arc_ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ak = row["answerKey"]
        if len(texts) == 4 and ak in label_map:
            arc_items.append((row["question"], list(texts), label_map[ak]))
            if len(arc_items) >= 64:
                break

    return {
        "wt2_texts": wt2_texts,
        "wt2_ids": wt2_ids,
        "haystack": joined_wt2,
        "gsm8k": gsm_items,
        "arc": arc_items,
    }


def run_health_card_calibration(
    out_dir: Path,
    *,
    models: Sequence[str],
    regimes: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
    include_base: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    models_to_run = ["dry_llama"] if dry else list(models)
    regimes_to_run = ["bf16_intact", "w4a16_g128", "kv_q2", "shortgpt_25"] if dry else list(regimes)

    for mkey in models_to_run:
        if dry:
            from transformers import LlamaConfig, LlamaForCausalLM
            from studies.borrowed_geometry.tests.test_circuit_health import _DummyWordTokenizer
            cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)
            torch.manual_seed(19301)
            model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
            tok = _DummyWordTokenizer(vocab_size=256)
            repo_id = "dry_tiny_llama"
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            repo_id = MODEL_FAMILIES[mkey]["repo_id"]
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": device}).eval()

        corpora = _load_real_eval_corpora(tok, dry=dry)
        shortgpt_order = compute_shortgpt_layer_order(model, tok, corpora["wt2_texts"], device=device)
        parent_sig = _extract_model_operator_signatures(model, l_ref=16 if dry else 64)
        print(f"\n=== [Exp 19C] {mkey} ({repo_id}) | ShortGPT drop order[:8]={shortgpt_order[:8]} ===", flush=True)

        base_record: dict[str, Any] | None = None
        for reg in regimes_to_run:
            t0 = time.time()
            with apply_compression_regime(model, reg, shortgpt_order=shortgpt_order):
                # Stage-0 static weight drift vs intact BF16 parent (zero forward pass)
                cur_sig = _extract_model_operator_signatures(model, l_ref=16 if dry else 64)
                ov_drifts = []
                qk_drifts = []
                for k_h, v_cur in cur_sig["ov_vecs"].items():
                    v_par = parent_sig["ov_vecs"][k_h]
                    ov_drifts.append(float(torch.linalg.norm(v_cur.float() - v_par.float()).item() / max(float(torch.linalg.norm(v_par.float()).item()), 1e-12)))
                for k_h, v_cur in cur_sig["qk_vecs"].items():
                    v_par = parent_sig["qk_vecs"][k_h]
                    qk_drifts.append(float(torch.linalg.norm(v_cur.float() - v_par.float()).item() / max(float(torch.linalg.norm(v_par.float()).item()), 1e-12)))
                s0_mean_drift = float(0.5 * (np.mean(ov_drifts) + np.mean(qk_drifts))) if ov_drifts else 0.0
                s0_summary = {
                    "mean_rel_qk_drift": float(np.mean(qk_drifts)) if qk_drifts else 0.0,
                    "mean_rel_ov_drift": float(np.mean(ov_drifts)) if ov_drifts else 0.0,
                    "mean_combined_weight_drift": s0_mean_drift,
                }
                del cur_sig
                _cleanup()

                s1 = stage1_live_operator_battery(
                    model, tok, device=device, audit_seed=20261230,
                    lags=(8, 16) if dry else (16, 64, 256),
                    n_seqs_per_lag=2 if dry else 12,
                    n_items_per_probe=4 if dry else 24,
                )
                wt2_ppl = eval_wikitext2_ppl(
                    model, tok, corpora["wt2_ids"], device=device,
                    chunk_len=32 if dry else 512, n_chunks=2 if dry else 16,
                )
                if dry:
                    passkey_acc = 0.5
                    gsm_acc = 0.5
                else:
                    passkey_acc = eval_heldout_passkey_haystack(model, tok, corpora["haystack"], device=device, n_items=24)
                    gsm_acc = eval_heldout_gsm8k_slice(model, tok, corpora["gsm8k"], device=device)
                arc_acc = eval_heldout_arc_mcq(model, tok, corpora["arc"], device=device)

            downstream_mean = float((passkey_acc + gsm_acc + arc_acc) / 3.0)
            rec: dict[str, Any] = {
                "model_key": mkey,
                "repo_id": repo_id,
                "regime": reg,
                "stage0_weight_drift": s0_summary,
                "circuit_health_index": float(s1["circuit_health_index_100"]),
                "stage1": s1,
                "wikitext2_ppl": float(wt2_ppl),
                "log_wikitext2_ppl": float(math.log(max(wt2_ppl, 1e-6))),
                "heldout_passkey_acc": float(passkey_acc),
                "heldout_gsm8k_acc": float(gsm_acc),
                "heldout_arc_acc": float(arc_acc),
                "heldout_downstream_mean": downstream_mean,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            if reg == "bf16_intact":
                base_record = rec
            if base_record is not None:
                rec["delta_health_drop"] = float(base_record["circuit_health_index"] - rec["circuit_health_index"])
                rec["delta_ppl_increase"] = float(rec["wikitext2_ppl"] - base_record["wikitext2_ppl"])
                rec["delta_log_ppl_increase"] = float(rec["log_wikitext2_ppl"] - base_record["log_wikitext2_ppl"])
                rec["delta_downstream_drop"] = float(base_record["heldout_downstream_mean"] - rec["heldout_downstream_mean"])
                rec["health_card_md"] = render_health_card_markdown(
                    f"{mkey} [{reg}]",
                    {"parent_diff": {**s0_summary, "top10_copy_head_ov_drift": s0_summary["mean_rel_ov_drift"], "bulk_head_ov_drift": s0_summary["mean_rel_ov_drift"], "mean_moe_router_drift": None}},
                    s1, wikitext_ppl=wt2_ppl, parent_stage1=base_record["stage1"],
                )
            records.append(rec)
            atomic_write_json(out_dir / f"ckpt_{mkey}__{reg}.json", strip_non_json(rec))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            print(
                f"  [{mkey} | {reg:16s}] S0_drift={s0_mean_drift:.4f} | CHI={rec['circuit_health_index']:5.1f} | PPL={wt2_ppl:6.2f} | "
                f"Passkey={100*passkey_acc:5.1f}% GSM8K={100*gsm_acc:5.1f}% ARC={100*arc_acc:5.1f}% (Down={100*downstream_mean:5.1f}%)",
                flush=True,
            )

        del model
        _cleanup()

        # Optional Base-vs-Instruct Alignment-Drift audit (+~2.5 min, zero extra VRAM peak!)
        if include_base and (not dry) and mkey in MODEL_FAMILIES and MODEL_FAMILIES[mkey].get("base_repo_id"):
            base_repo = MODEL_FAMILIES[mkey]["base_repo_id"]
            t0_b = time.time()
            base_model = AutoModelForCausalLM.from_pretrained(base_repo, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": device}).eval()
            base_sig = _extract_model_operator_signatures(base_model, l_ref=64)
            # Compute Instruct-vs-Base Stage-0 drift (top-10% copy heads vs bulk heads)
            b_scores = sorted(
                [(r["tr_qk_lo_norm"] + r["tr_ov_norm"], (r["layer"], r["head"])) for r in base_sig["head_rows"]],
                reverse=True,
            )
            top10_b = {k for _, k in b_scores[: max(1, len(b_scores) // 10)]}
            ov_d_all, qk_d_all, ov_d_top10, ov_d_bulk = [], [], [], []
            for k_h, v_inst in parent_sig["ov_vecs"].items():
                if k_h in base_sig["ov_vecs"]:
                    v_b = base_sig["ov_vecs"][k_h]
                    d_v = float(torch.linalg.norm(v_inst.float() - v_b.float()).item() / max(float(torch.linalg.norm(v_b.float()).item()), 1e-12))
                    ov_d_all.append(d_v)
                    (ov_d_top10 if k_h in top10_b else ov_d_bulk).append(d_v)
            for k_h, v_inst in parent_sig["qk_vecs"].items():
                if k_h in base_sig["qk_vecs"]:
                    v_b = base_sig["qk_vecs"][k_h]
                    qk_d_all.append(float(torch.linalg.norm(v_inst.float() - v_b.float()).item() / max(float(torch.linalg.norm(v_b.float()).item()), 1e-12)))
            s0_b = {
                "mean_rel_qk_drift": float(np.mean(qk_d_all)) if qk_d_all else 0.0,
                "mean_rel_ov_drift": float(np.mean(ov_d_all)) if ov_d_all else 0.0,
                "top10_copy_head_ov_drift": float(np.mean(ov_d_top10)) if ov_d_top10 else 0.0,
                "bulk_head_ov_drift": float(np.mean(ov_d_bulk)) if ov_d_bulk else 0.0,
                "mean_combined_weight_drift": float(0.5 * (np.mean(ov_d_all) + np.mean(qk_d_all))) if ov_d_all else 0.0,
            }
            s1_b = stage1_live_operator_battery(
                base_model, tok, device=device, audit_seed=20261230,
                lags=(16, 64, 256), n_seqs_per_lag=12, n_items_per_probe=24,
            )
            wt2_b = eval_wikitext2_ppl(base_model, tok, corpora["wt2_ids"], device=device, chunk_len=512, n_chunks=16)
            pk_b = eval_heldout_passkey_haystack(base_model, tok, corpora["haystack"], device=device, n_items=24)
            gsm_b = eval_heldout_gsm8k_slice(base_model, tok, corpora["gsm8k"], device=device)
            arc_b = eval_heldout_arc_mcq(base_model, tok, corpora["arc"], device=device)
            down_b = float((pk_b + gsm_b + arc_b) / 3.0)
            rec_b: dict[str, Any] = {
                "model_key": mkey,
                "repo_id": base_repo,
                "regime": "base_pretrained",
                "stage0_weight_drift": s0_b,
                "circuit_health_index": float(s1_b["circuit_health_index_100"]),
                "stage1": s1_b,
                "wikitext2_ppl": float(wt2_b),
                "log_wikitext2_ppl": float(math.log(max(wt2_b, 1e-6))),
                "heldout_passkey_acc": float(pk_b),
                "heldout_gsm8k_acc": float(gsm_b),
                "heldout_arc_acc": float(arc_b),
                "heldout_downstream_mean": down_b,
                "elapsed_sec": round(time.time() - t0_b, 1),
            }
            if base_record is not None:
                rec_b["delta_health_drop"] = float(base_record["circuit_health_index"] - rec_b["circuit_health_index"])
                rec_b["delta_ppl_increase"] = float(rec_b["wikitext2_ppl"] - base_record["wikitext2_ppl"])
                rec_b["delta_log_ppl_increase"] = float(rec_b["log_wikitext2_ppl"] - base_record["log_wikitext2_ppl"])
                rec_b["delta_downstream_drop"] = float(base_record["heldout_downstream_mean"] - rec_b["heldout_downstream_mean"])
            records.append(rec_b)
            atomic_write_json(out_dir / f"ckpt_{mkey}__base_pretrained.json", strip_non_json(rec_b))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            print(
                f"  [{mkey} | base_pretrained ] S0_top10={s0_b['top10_copy_head_ov_drift']:.4f} vs bulk={s0_b['bulk_head_ov_drift']:.4f} | "
                f"CHI={rec_b['circuit_health_index']:5.1f} | PPL={wt2_b:6.2f} | Passkey={100*pk_b:5.1f}% GSM8K={100*gsm_b:5.1f}% ARC={100*arc_b:5.1f}%",
                flush=True,
            )
            del base_model
            _cleanup()

    # Global correlation audit across all perturbed checkpoints (excluding bf16 reference zero-point or including all)
    pert = [r for r in records if r["regime"] != "bf16_intact" and "delta_downstream_drop" in r]
    if len(pert) >= 3:
        d_s0 = np.asarray([r["stage0_weight_drift"]["mean_combined_weight_drift"] for r in pert], dtype=np.float64)
        d_chi = np.asarray([r["delta_health_drop"] for r in pert], dtype=np.float64)
        d_ppl = np.asarray([r["delta_log_ppl_increase"] for r in pert], dtype=np.float64)
        d_down = np.asarray([r["delta_downstream_drop"] for r in pert], dtype=np.float64)
        rho_s0, p_s0 = sp_stats.spearmanr(d_s0, d_down) if np.std(d_s0) > 1e-9 and np.std(d_down) > 1e-9 else (0.0, 1.0)
        rho_chi, p_chi = sp_stats.spearmanr(d_chi, d_down) if np.std(d_chi) > 1e-9 and np.std(d_down) > 1e-9 else (0.0, 1.0)
        rho_ppl, p_ppl = sp_stats.spearmanr(d_ppl, d_down) if np.std(d_ppl) > 1e-9 and np.std(d_down) > 1e-9 else (0.0, 1.0)
        rho_s0 = 0.0 if np.isnan(rho_s0) else float(rho_s0)
        p_s0 = 1.0 if np.isnan(p_s0) else float(p_s0)
        rho_chi = 0.0 if np.isnan(rho_chi) else float(rho_chi)
        rho_ppl = 0.0 if np.isnan(rho_ppl) else float(rho_ppl)
        p_chi = 1.0 if np.isnan(p_chi) else float(p_chi)
        p_ppl = 1.0 if np.isnan(p_ppl) else float(p_ppl)
    else:
        rho_s0, p_s0, rho_chi, p_chi, rho_ppl, p_ppl = 0.0, 1.0, 0.0, 1.0, 0.0, 1.0

    verdict = "PASS_HEALTH_CARD" if (rho_chi >= 0.80 and (rho_chi - rho_ppl) >= 0.15 and p_chi < 0.05) else "NEEDS_MORE_CKPTS_OR_KILL"
    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp19c_health_card_calibration",
        "dry": bool(dry),
        "n_checkpoints_total": len(records),
        "n_perturbed_checkpoints": len(pert),
        "spearman_rho_stage0_weight_only": rho_s0,
        "spearman_p_stage0_weight_only": p_s0,
        "spearman_rho_circuit_health": rho_chi,
        "spearman_p_circuit_health": p_chi,
        "spearman_rho_wikitext2_ppl": rho_ppl,
        "spearman_p_wikitext2_ppl": p_ppl,
        "delta_rho_chi_minus_ppl": rho_chi - rho_ppl,
        "verdict": verdict,
        "records": records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 19C VERDICT] {verdict} | rho(CHI)={rho_chi:+.3f} (p={p_chi:.4g}) vs rho(WT2-PPL)={rho_ppl:+.3f} vs rho(S0-Wt)={rho_s0:+.3f}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 19C — Compression & Alignment Circuit Health Card Calibration")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default="qwen25_3b_inst,qwen25_7b_inst,llama31_8b_inst")
    ap.add_argument(
        "--regimes",
        type=str,
        default="bf16_intact,w8a16_g128,w4a16_g128,w3a16_g128,w4a4_blk16,w4a4_blk32,kv_q4,kv_q3,kv_q2,k_q2_v_q4,shortgpt_15,shortgpt_25,mlp_prune_25,attn_head_prune_15,attn_head_prune_30",
    )
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--include-base", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    run_health_card_calibration(
        args.out_dir, models=models, regimes=regimes, device=device,
        compute_dtype=compute_dtype, s3_sync_prefix=args.s3_sync_prefix, dry=args.dry,
        include_base=bool(args.include_base),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
