"""V5.1 Control C2: Clean Unpadded 3-Domain Check + Proper GSM8K pass@1 & Matched-Count/Output-Norm Transplants.

Settles two V5 audit catches in one self-contained, resumable script:

  Part A — Clean Unpadded, In-Domain Calibrated 3-Domain Check (Settles Old Law 6):
    - Packs 3 domains into exact `seq_len=192` token blocks concatenated with `eos_token_id`
      with ZERO `pad_token_id` tokens anywhere (hard `assert pad_count == 0`):
        1. `D_pre` : `Salesforce/wikitext` (`wikitext-103-raw-v1`, `test` split, 64 x 192)
        2. `D_math`: `openai/gsm8k` (`main`, `test` split, packed Question+Answer, 64 x 192)
        3. `D_code`: `google-research-datasets/mbpp` (`full` `test` split, fallback `sanitized`
                     or `openai/openai_humaneval`, packed prompt+code, 64 x 192)
    - On `allenai/Olmo-3-1025-7B` (`main`) AND `allenai/Olmo-3.1-7B-RL-Zero-Math` (`main`),
      for EACH domain independently:
        * Calibrates `tau_nat`, `mean_nat`, `tau_rot`, `mean_rot` strictly IN-DOMAIN on that
          exact domain's unpadded activations across 4 probe layers `[4, 12, 20, 28]` using
          CUDA QR `_fast_haar_orthogonal_fp32` pre-staged on GPU.
        * Measures BOTH `zero` and `mean` `q=0.922` ablation (`kl_nat`, `kl_rot`,
          `rot_over_nat_kl`, `pct_nll_nat`, `pct_nll_rot`, `actual_frac_nat`,
          `actual_frac_rot`, `frac_diff`, `gate_pad_zero`, `gate_frac_pass`).

  Part B — Proper `RL-Zero-Math` GSM8K Eval + Matched-Count Zone & Output-Norm ΔW Controls:
    - Pilot Prompt Gate (`n=16` GSM8K test problems, batched left-padded generation with
      `attention_mask`, `max_new_tokens=1024`): compares 2 clean RL-Zero math prompts on
      `Olmo-3.1-7B-RL-Zero-Math`, picks the higher-scoring prompt, and checks
      `pilot_gate_pass` (`rl_pass >= 0.65` and `rl_pass - base_pass >= 0.20`).
    - Saves `RL-Zero-Math`'s own generated CoT rollouts (`n=64`, `max_new_tokens=1024`) to
      compute BOTH real `pass@1` AND on-policy CoT teacher-forced KL.
    - Matched-Count Zone Transplant (`Base + ΔW_RL`):
        `base`, `zone1_top7.8`, `zone2_sub7.8` (strictly inside Zone 2, exact matched 7.8%
        neuron count), `random_7.8`, `zone2_all92.2`, `random_92.2`, `full_mlp`.
    - Output-Norm-Matched SwiGLU 3-Way Transplant:
        `gate_only`, `up_only`, `down_only`, `gate_and_down`, `full_mlp`, PLUS
        `gate_norm_matched` and `up_norm_matched` (scaling each layer's MLP delta output
        `y_mod - y_base` by `||Δy_down||_2 / ||Δy_proj||_2` calibrated on-policy).

Saves intermediate atomic shards and final merged `v5_1_c2_clean_domain_and_gsm8k.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    _fast_haar_orthogonal_fp32,
    apply_mlp_delta_inplace,
    compute_mlp_deltas_fp32,
    evict_hf_repo_cache,
    extract_gsm8k_answer,
    extract_mlp_weights_cpu,
    is_gsm8k_correct,
    kl_div_from_logits_fp32,
    load_gsm8k_problems,
    load_hf_model_and_tokenizer,
    release_model,
)

BASE_REPO = "allenai/Olmo-3-1025-7B"
BASE_REV = "main"
RL_REPO = "allenai/Olmo-3.1-7B-RL-Zero-Math"
RL_REV = "main"
PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
Q_ABLATE: float = 0.922
FRAC_DIFF_GATE: float = 0.002

PROMPT_TEMPLATES: Dict[str, str] = {
    "prompt_a": "Question: {q}\nLet's think step by step and put your final answer within \\boxed{{}}.\nAnswer:",
    "prompt_b": "<|user|>\n{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n<|assistant|>\n<think>\n",
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.1-C2] {msg}", flush=True)


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Pure Packing & Tokenization Primitives (CPU-unit-tested)
# ---------------------------------------------------------------------------

def pack_unpadded_token_blocks(
    texts: Sequence[str],
    tokenizer: Any,
    n_docs: int,
    seq_len: int,
    seed: int = 42,
) -> Tuple[torch.Tensor, int]:
    """Pack raw text documents into exact `[n_docs, seq_len]` token blocks separated by `eos_token_id`.

    Guarantees ZERO `pad_token_id` tokens anywhere (`assert pad_count == 0`).
    Returns `(tokens, pad_count)`.
    """
    if n_docs <= 0 or seq_len <= 0:
        raise ValueError(f"n_docs and seq_len must be positive, got ({n_docs}, {seq_len})")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    use_eos_sep = eos_id is not None and (pad_id is None or int(eos_id) != int(pad_id))

    non_empty = [t for t in texts if isinstance(t, str) and len(t.strip()) > 0]
    if not non_empty:
        raise RuntimeError("No non-empty texts supplied to pack_unpadded_token_blocks")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(non_empty))

    chunks: List[List[int]] = []
    buf: List[int] = []
    for idx in order:
        ids = tokenizer.encode(non_empty[int(idx)], add_special_tokens=False)
        if pad_id is not None:
            pad_int = int(pad_id)
            ids = [int(t) for t in ids if int(t) != pad_int]
        else:
            ids = [int(t) for t in ids]
        if not ids:
            continue
        buf.extend(ids)
        if use_eos_sep:
            buf.append(int(eos_id))
        while len(buf) >= seq_len and len(chunks) < n_docs:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= n_docs:
            break

    if len(chunks) < n_docs:
        raise RuntimeError(
            f"Insufficient tokens for unpadded packing: produced {len(chunks)} < requested {n_docs} "
            f"blocks of seq_len={seq_len}"
        )

    tokens = torch.tensor(chunks, dtype=torch.long)
    pad_count = int((tokens == int(pad_id)).sum().item()) if pad_id is not None else 0
    assert pad_count == 0, f"Hard gate failed: found {pad_count} pad_token_id ({pad_id}) tokens in packed corpus!"
    return tokens, pad_count


def load_unpadded_three_domains(
    tokenizer: Any,
    n_docs: int,
    seq_len: int,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """Load and pack D_pre (WikiText-103), D_math (GSM8K), and D_code (MBPP/HumanEval) with ZERO padding."""
    from datasets import load_dataset

    corpora: Dict[str, torch.Tensor] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    # 1. D_pre: WikiText-103 test
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_texts = [row["text"] for row in ds_wt if row.get("text") and len(row["text"].strip()) > 60]
    wt_toks, wt_pad = pack_unpadded_token_blocks(wt_texts, tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed)
    corpora["D_pre"] = wt_toks
    meta["D_pre"] = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "test",
        "n_docs": int(wt_toks.shape[0]),
        "seq_len": int(wt_toks.shape[1]),
        "pad_count": int(wt_pad),
        "gate_pad_zero": bool(wt_pad == 0),
    }

    # 2. D_math: GSM8K test (Question + Answer packed without padding)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_texts = [
        f"Question: {str(row['question']).strip()}\nAnswer: {str(row['answer']).strip()}"
        for row in ds_gsm
        if row.get("question") and row.get("answer")
    ]
    gsm_toks, gsm_pad = pack_unpadded_token_blocks(gsm_texts, tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed + 1)
    corpora["D_math"] = gsm_toks
    meta["D_math"] = {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "n_docs": int(gsm_toks.shape[0]),
        "seq_len": int(gsm_toks.shape[1]),
        "pad_count": int(gsm_pad),
        "gate_pad_zero": bool(gsm_pad == 0),
    }

    # 3. D_code: google-research-datasets/mbpp (full -> sanitized -> openai/openai_humaneval fallback)
    code_texts: List[str] = []
    code_source: Dict[str, str] = {}
    attempts = [
        ("google-research-datasets/mbpp", "full", "test"),
        ("google-research-datasets/mbpp", "sanitized", "test"),
        ("openai/openai_humaneval", "openai_humaneval", "test"),
    ]
    last_err: Optional[Exception] = None
    for ds_id, cfg, split in attempts:
        try:
            ds_code = load_dataset(ds_id, cfg, split=split)
            cand_texts: List[str] = []
            for row in ds_code:
                if "code" in row:
                    prompt_str = str(row.get("text") or row.get("prompt") or "").strip()
                    code_str = str(row.get("code") or "").strip()
                    if prompt_str or code_str:
                        cand_texts.append(f"# {prompt_str}\n{code_str}")
                elif "prompt" in row and "canonical_solution" in row:
                    cand_texts.append(f"{str(row['prompt']).rstrip()}\n{str(row['canonical_solution']).lstrip()}")
            code_toks, code_pad = pack_unpadded_token_blocks(
                cand_texts, tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed + 2
            )
            corpora["D_code"] = code_toks
            code_source = {"dataset": ds_id, "config": cfg, "split": split}
            meta["D_code"] = {
                **code_source,
                "n_docs": int(code_toks.shape[0]),
                "seq_len": int(code_toks.shape[1]),
                "pad_count": int(code_pad),
                "gate_pad_zero": bool(code_pad == 0),
            }
            break
        except Exception as e:
            last_err = e
            _log(f"D_code loader attempt ({ds_id}, {cfg}, {split}) failed: {e}")

    if "D_code" not in corpora:
        raise RuntimeError(f"All D_code dataset attempts failed; last error: {last_err}")

    _log(
        f"Packed 3 unpadded domains ({n_docs}x{seq_len}, pad=0 verified): "
        f"D_pre=WikiText-103, D_math=GSM8K, D_code={code_source['dataset']}[{code_source['config']}/{code_source['split']}]"
    )
    return corpora, meta


def format_gsm8k_prompt(question: str, prompt_name: str) -> str:
    if prompt_name not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown prompt_name {prompt_name!r}; expected one of {sorted(PROMPT_TEMPLATES)}")
    return PROMPT_TEMPLATES[prompt_name].format(q=question.strip())


def build_on_policy_cot_tensors(
    tokenizer: Any,
    rollouts: Sequence[Dict[str, Any]],
    max_seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build right-padded `(input_ids, attention_mask, cot_mask)` tensors from generated RL-Zero CoT rollouts.

    `cot_mask[i, t]` is True ONLY on generated completion tokens (strictly False on prompt tokens and pad tokens).
    `attention_mask[i, t]` is 1 on real tokens and 0 on pad tokens.
    """
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    raw_seqs: List[List[int]] = []
    raw_cot_masks: List[List[bool]] = []

    for r in rollouts:
        p_ids = tokenizer.encode(str(r["prompt"]), add_special_tokens=False)
        c_ids = tokenizer.encode(str(r["completion"]), add_special_tokens=False)
        if not c_ids:
            # Ensure at least 1 token if completion was empty
            eos_id = getattr(tokenizer, "eos_token_id", None)
            c_ids = [int(eos_id) if eos_id is not None else pad_id]

        full_ids = (p_ids + c_ids)[:max_seq_len]
        p_len = min(len(p_ids), len(full_ids))
        cot_m = [t >= p_len for t in range(len(full_ids))]
        raw_seqs.append(full_ids)
        raw_cot_masks.append(cot_m)

    max_len = max(len(s) for s in raw_seqs)
    n = len(raw_seqs)
    input_ids = torch.full((n, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_len), dtype=torch.long)
    cot_mask = torch.zeros((n, max_len), dtype=torch.bool)

    for i, (ids, cm) in enumerate(zip(raw_seqs, raw_cot_masks)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        cot_mask[i, :L] = torch.tensor(cm, dtype=torch.bool)

    return input_ids, attention_mask, cot_mask


# ---------------------------------------------------------------------------
# Part A: Tracked Quantile Ablation Context (strictly fp32, exact frac tracking)
# ---------------------------------------------------------------------------

class TrackedQuantileAblationContext:
    """Layer-wide weakest-q% ablation (native or rotated, zero or mean) with exact ablated-fraction tracking."""

    def __init__(
        self,
        adapter: MLPAdapter,
        layers: Sequence[int],
        q: float,
        basis: Literal["native", "rotated"] = "native",
        mode: Literal["zero", "mean"] = "zero",
        tau_map: Optional[Dict[int, torch.Tensor]] = None,
        mean_map: Optional[Dict[int, torch.Tensor]] = None,
        rot_map: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.adapter = adapter
        self.layers = [int(l) for l in layers]
        self.q = float(q)
        self.basis = basis
        self.mode = mode
        self.tau_map = tau_map or {}
        self.mean_map = mean_map or {}
        self.rot_map = rot_map or {}
        self._handles: List[Any] = []
        self.ablated_counts: Dict[int, int] = {l: 0 for l in self.layers}
        self.total_counts: Dict[int, int] = {l: 0 for l in self.layers}

    def reset_counts(self) -> None:
        for l in self.layers:
            self.ablated_counts[l] = 0
            self.total_counts[l] = 0

    def get_actual_fracs(self) -> Tuple[float, Dict[int, float]]:
        per_layer: Dict[int, float] = {}
        tot_abl = 0
        tot_all = 0
        for l in self.layers:
            c_abl = self.ablated_counts[l]
            c_all = self.total_counts[l]
            per_layer[l] = float(c_abl) / max(1, c_all)
            tot_abl += c_abl
            tot_all += c_all
        return float(tot_abl) / max(1, tot_all), per_layer

    def __enter__(self) -> "TrackedQuantileAblationContext":
        self.reset_counts()
        for l in self.layers:
            down_mod = self.adapter._down_proj_module(l)
            dev_l = down_mod.weight.device
            tau_l = self.tau_map.get(l)
            mean_l = self.mean_map.get(l)
            rot_l = self.rot_map.get(l)

            if self.basis == "rotated" and rot_l is None:
                raise ValueError(f"rot_map missing layer {l} for rotated ablation")
            if self.mode == "mean" and mean_l is None:
                raise ValueError(f"mean_map missing layer {l} for mean ablation")

            tau_dev = tau_l.to(device=dev_l, dtype=torch.float32) if tau_l is not None else None
            mean_dev = mean_l.to(device=dev_l, dtype=torch.float32) if mean_l is not None else None
            rot_dev = rot_l.to(device=dev_l, dtype=torch.float32) if (self.basis == "rotated" and rot_l is not None) else None

            def _make_hook(
                layer_idx: int,
                tau_t: Optional[torch.Tensor],
                mean_t: Optional[torch.Tensor],
                r_t: Optional[torch.Tensor],
            ):
                def _hook(_mod, args):
                    a = args[0]
                    orig_dtype = a.dtype
                    a32 = a.to(torch.float32)

                    if self.basis == "rotated":
                        assert r_t is not None
                        z = torch.matmul(a32, r_t.t())
                    else:
                        z = a32

                    if tau_t is not None:
                        weak_mask = z.abs() <= tau_t
                    else:
                        flat_abs = z.abs().reshape(-1, z.shape[-1])
                        k = max(1, min(flat_abs.shape[0], int(math.floor(self.q * flat_abs.shape[0]))))
                        thresh = torch.kthvalue(flat_abs, k=k, dim=0).values
                        weak_mask = z.abs() <= thresh

                    self.ablated_counts[layer_idx] += int(weak_mask.sum().item())
                    self.total_counts[layer_idx] += int(weak_mask.numel())

                    if self.mode == "zero":
                        z_mod = torch.where(weak_mask, torch.zeros_like(z), z)
                    else:
                        assert mean_t is not None
                        z_mod = torch.where(weak_mask, mean_t.expand_as(z), z)

                    if self.basis == "rotated":
                        assert r_t is not None
                        a_out = torch.matmul(z_mod, r_t)
                    else:
                        a_out = z_mod

                    return (a_out.to(orig_dtype),) + args[1:]

                return _hook

            self._handles.append(down_mod.register_forward_pre_hook(_make_hook(l, tau_dev, mean_dev, rot_dev)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.inference_mode()
def calibrate_indomain_quantiles_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    q: float,
    batch_size: int,
    device: torch.device,
    rot_map_gpu: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Calibrate per-layer `(tau_nat, mean_nat, tau_rot, mean_rot)` strictly IN-DOMAIN on ALL unpadded tokens."""
    buffers: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        io = adapter.capture_mlp_io_fp32(batch, layers=layers, token_positions=None, fold_pre_ln=True)
        for l in layers:
            buffers[int(l)].append(io[int(l)]["a"].to(dtype=torch.float32, device="cpu"))

    tau_nat: Dict[int, torch.Tensor] = {}
    mean_nat: Dict[int, torch.Tensor] = {}
    tau_rot: Dict[int, torch.Tensor] = {}
    mean_rot: Dict[int, torch.Tensor] = {}

    for l in layers:
        li = int(l)
        a = torch.cat(buffers[li], dim=0).reshape(-1, adapter.d_mlp).to(device=device, dtype=torch.float32)
        n_tok = a.shape[0]
        k = max(1, min(n_tok, int(math.floor(float(q) * n_tok))))

        mean_nat[li] = a.mean(dim=0).cpu()
        tau_nat[li] = torch.kthvalue(a.abs(), k=k, dim=0).values.cpu()

        R = rot_map_gpu[li].to(device=device, dtype=torch.float32)
        z = torch.matmul(a, R.t())
        mean_rot[li] = z.mean(dim=0).cpu()
        tau_rot[li] = torch.kthvalue(z.abs(), k=k, dim=0).values.cpu()
        del a, z

    return tau_nat, mean_nat, tau_rot, mean_rot


@torch.inference_mode()
def evaluate_unpadded_domain_ablation(
    model: nn.Module,
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    pad_count: int,
    layers: Sequence[int],
    q: float,
    batch_size: int,
    device: torch.device,
    rot_map_gpu: Dict[int, torch.Tensor],
) -> Dict[str, Any]:
    """Calibrate strictly in-domain and evaluate BOTH `zero` and `mean` `q=0.922` ablation (native vs rotated)."""
    assert pad_count == 0, f"evaluate_unpadded_domain_ablation requires pad_count == 0, got {pad_count}"
    tau_nat, mean_nat, tau_rot, mean_rot = calibrate_indomain_quantiles_fp32(
        adapter=adapter,
        input_ids=input_ids,
        layers=layers,
        q=q,
        batch_size=batch_size,
        device=device,
        rot_map_gpu=rot_map_gpu,
    )

    nll_clean_sum = 0.0
    total_toks = 0

    modes: Tuple[Literal["zero", "mean"], ...] = ("zero", "mean")
    bases: Tuple[Literal["native", "rotated"], ...] = ("native", "rotated")

    nll_sums: Dict[Tuple[str, str], float] = {(m, b): 0.0 for m in modes for b in bases}
    kl_sums: Dict[Tuple[str, str], float] = {(m, b): 0.0 for m in modes for b in bases}
    abl_counts: Dict[Tuple[str, str], Dict[int, int]] = {
        (m, b): {int(l): 0 for l in layers} for m in modes for b in bases
    }
    tot_counts: Dict[Tuple[str, str], Dict[int, int]] = {
        (m, b): {int(l): 0 for l in layers} for m in modes for b in bases
    }

    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        targets = batch[:, 1:]
        n_batch_toks = int(targets.numel())
        total_toks += n_batch_toks

        logits_clean = model(input_ids=batch).logits[:, :-1, :].to(torch.float32)
        nll_clean_sum += float(
            F.cross_entropy(
                logits_clean.reshape(-1, logits_clean.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            ).item()
        )

        for mode in modes:
            for basis in bases:
                ctx = TrackedQuantileAblationContext(
                    adapter=adapter,
                    layers=layers,
                    q=q,
                    basis=basis,
                    mode=mode,
                    tau_map=tau_nat if basis == "native" else tau_rot,
                    mean_map=mean_nat if basis == "native" else mean_rot,
                    rot_map=rot_map_gpu if basis == "rotated" else None,
                )
                with ctx:
                    logits_abl = model(input_ids=batch).logits[:, :-1, :].to(torch.float32)

                nll_sums[(mode, basis)] += float(
                    F.cross_entropy(
                        logits_abl.reshape(-1, logits_abl.shape[-1]),
                        targets.reshape(-1),
                        reduction="sum",
                    ).item()
                )
                kl_sums[(mode, basis)] += float(kl_div_from_logits_fp32(logits_clean, logits_abl).sum().item())
                for l in layers:
                    li = int(l)
                    abl_counts[(mode, basis)][li] += ctx.ablated_counts[li]
                    tot_counts[(mode, basis)][li] += ctx.total_counts[li]
                del logits_abl

        del logits_clean

    nll_clean = nll_clean_sum / max(1, total_toks)
    results: Dict[str, Any] = {
        "q": float(q),
        "layers": [int(l) for l in layers],
        "n_docs": int(input_ids.shape[0]),
        "seq_len": int(input_ids.shape[1]),
        "pad_count": int(pad_count),
        "gate_pad_zero": bool(pad_count == 0),
        "nll_clean": float(nll_clean),
    }

    for mode in modes:
        nll_nat = nll_sums[(mode, "native")] / max(1, total_toks)
        nll_rot = nll_sums[(mode, "rotated")] / max(1, total_toks)
        kl_nat = kl_sums[(mode, "native")] / max(1, total_toks)
        kl_rot = kl_sums[(mode, "rotated")] / max(1, total_toks)
        pct_nll_nat = 100.0 * (nll_nat - nll_clean) / max(nll_clean, 1e-12)
        pct_nll_rot = 100.0 * (nll_rot - nll_clean) / max(nll_clean, 1e-12)

        per_layer_nat = {
            str(int(l)): float(abl_counts[(mode, "native")][int(l)]) / max(1, tot_counts[(mode, "native")][int(l)])
            for l in layers
        }
        per_layer_rot = {
            str(int(l)): float(abl_counts[(mode, "rotated")][int(l)]) / max(1, tot_counts[(mode, "rotated")][int(l)])
            for l in layers
        }
        actual_frac_nat = float(sum(abl_counts[(mode, "native")].values())) / max(
            1, sum(tot_counts[(mode, "native")].values())
        )
        actual_frac_rot = float(sum(abl_counts[(mode, "rotated")].values())) / max(
            1, sum(tot_counts[(mode, "rotated")].values())
        )
        frac_diff = abs(actual_frac_nat - actual_frac_rot)

        results[mode] = {
            "nll_clean": float(nll_clean),
            "nll_nat": float(nll_nat),
            "nll_rot": float(nll_rot),
            "kl_nat": float(kl_nat),
            "kl_rot": float(kl_rot),
            "rot_over_nat_kl": float(kl_rot / max(kl_nat, 1e-30)),
            "pct_nll_nat": float(pct_nll_nat),
            "pct_nll_rot": float(pct_nll_rot),
            "actual_frac_nat": float(actual_frac_nat),
            "actual_frac_rot": float(actual_frac_rot),
            "frac_diff": float(frac_diff),
            "per_layer_actual_frac_nat": per_layer_nat,
            "per_layer_actual_frac_rot": per_layer_rot,
            "gate_pad_zero": bool(pad_count == 0),
            "gate_frac_pass": bool(frac_diff < FRAC_DIFF_GATE),
        }

    return results


# ---------------------------------------------------------------------------
# Part B: Matched-Count Zone & Output-Norm-Matched SwiGLU Transplant Contexts
# ---------------------------------------------------------------------------

ZoneCondition = Literal[
    "zone1_top7.8",
    "zone2_sub7.8",
    "random_7.8",
    "zone2_all92.2",
    "random_92.2",
    "full_mlp",
]


def build_zone_mask_fp32(
    a_base: torch.Tensor,
    tau_d: torch.Tensor,
    condition: ZoneCondition,
    q_zone2: float = Q_ABLATE,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, int]:
    """Build exact binary neuron mask `[..., d_mlp]` in fp32 and return `(mask, overlap_with_zone1_count)`.

    For `zone2_sub7.8`:
      - Strictly disjoint from Zone 1 (`|a_base| > tau_d`): overlap is guaranteed 0.
      - Selects exact `k_small = round((1 - q_zone2) * d_mlp)` random neurons per token inside Zone 2
        (exact matched 7.8% neuron count to Zone 1).
    For `random_7.8` / `random_92.2`:
      - Selects exact `k_small` / `d_mlp - k_small` random neurons per token across all neurons.
    """
    d_mlp = int(a_base.shape[-1])
    k_small = max(1, min(d_mlp - 1, int(round((1.0 - float(q_zone2)) * d_mlp))))
    k_large = d_mlp - k_small

    m_z1 = a_base.abs() > tau_d
    m_z2 = ~m_z1

    if condition == "full_mlp":
        mask = torch.ones_like(a_base, dtype=torch.float32)
    elif condition == "zone1_top7.8":
        mask = m_z1.to(torch.float32)
    elif condition == "zone2_all92.2":
        mask = m_z2.to(torch.float32)
    elif condition == "zone2_sub7.8":
        u = torch.rand(a_base.shape, generator=generator, device=a_base.device, dtype=torch.float32)
        scores = torch.where(m_z2, u, torch.full_like(u, -1.0))
        topk_vals, topk_idx = torch.topk(scores, k=k_small, dim=-1)
        mask = torch.zeros_like(u)
        mask.scatter_(-1, topk_idx, (topk_vals >= 0.0).to(torch.float32))
    elif condition == "random_7.8":
        u = torch.rand(a_base.shape, generator=generator, device=a_base.device, dtype=torch.float32)
        _, topk_idx = torch.topk(u, k=k_small, dim=-1)
        mask = torch.zeros_like(u)
        mask.scatter_(-1, topk_idx, 1.0)
    elif condition == "random_92.2":
        u = torch.rand(a_base.shape, generator=generator, device=a_base.device, dtype=torch.float32)
        _, topk_idx = torch.topk(u, k=k_large, dim=-1)
        mask = torch.zeros_like(u)
        mask.scatter_(-1, topk_idx, 1.0)
    else:
        raise ValueError(f"Unknown zone condition: {condition!r}")

    overlap_z1 = int(((mask > 0.5) & m_z1).sum().item())
    return mask, overlap_z1


class MatchedCountZoneDeltaContext:
    """Context manager applying ΔW_RL to exact matched-count Zone-1 / Zone-2 / Random neuron subsets."""

    def __init__(
        self,
        adapter: MLPAdapter,
        delta_weights: Dict[int, Dict[str, torch.Tensor]],
        tau_map: Dict[int, torch.Tensor],
        condition: ZoneCondition,
        q_zone2: float = Q_ABLATE,
        seed: int = 42,
    ) -> None:
        if adapter.arch != "swiglu":
            raise ValueError("MatchedCountZoneDeltaContext requires a SwiGLU adapter (OLMo-2/3)")
        self.adapter = adapter
        self.delta_weights = delta_weights
        self.tau_map = tau_map
        self.condition = condition
        self.q_zone2 = float(q_zone2)
        self.seed = int(seed)
        self._handles: List[Any] = []
        self._gpu_cache: List[torch.Tensor] = []
        self._call_counter = 0
        self.mask_ones: int = 0
        self.mask_total: int = 0
        self.overlap_with_z1: int = 0

    def reset_stats(self) -> None:
        self.mask_ones = 0
        self.mask_total = 0
        self.overlap_with_z1 = 0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "mean_mask_density": float(self.mask_ones) / max(1, self.mask_total),
            "overlap_with_zone1": int(self.overlap_with_z1),
            "total_mask_entries": int(self.mask_total),
        }

    def __enter__(self) -> "MatchedCountZoneDeltaContext":
        self.reset_stats()
        self._gpu_cache = []
        for l, dw in self.delta_weights.items():
            mlp = self.adapter.layers[l].mlp
            dev_l = mlp.gate_proj.weight.device
            w_dtype = mlp.gate_proj.weight.dtype
            dg_dev = dw["gate_proj"].to(device=dev_l, dtype=w_dtype)
            du_dev = dw["up_proj"].to(device=dev_l, dtype=w_dtype)
            dd_dev = dw["down_proj"].to(device=dev_l, dtype=w_dtype)
            tau_dev = self.tau_map[l].to(device=dev_l, dtype=torch.float32)
            self._gpu_cache.extend([dg_dev, du_dev, dd_dev, tau_dev])

            def _make_hook(
                layer_idx: int,
                mlp_mod: nn.Module,
                dg_d: torch.Tensor,
                du_d: torch.Tensor,
                dd_d: torch.Tensor,
                tau_d: torch.Tensor,
            ):
                def _hook(_mod, inp, _out):
                    x = inp[0]
                    orig_dtype = x.dtype
                    dev = x.device

                    wg_b = mlp_mod.gate_proj.weight.detach()
                    wu_b = mlp_mod.up_proj.weight.detach()
                    wd_b = mlp_mod.down_proj.weight.detach()

                    g_base = F.linear(x, wg_b).to(torch.float32)
                    u_base = F.linear(x, wu_b).to(torch.float32)
                    a_base = F.silu(g_base) * u_base

                    g_rl = g_base + F.linear(x, dg_d).to(torch.float32)
                    u_rl = u_base + F.linear(x, du_d).to(torch.float32)
                    a_rl = F.silu(g_rl) * u_rl

                    if self.condition == "full_mlp":
                        self.mask_ones += int(a_base.numel())
                        self.mask_total += int(a_base.numel())
                        y_out = F.linear(a_rl.to(wd_b.dtype), wd_b + dd_d)
                        return y_out.to(orig_dtype)

                    self._call_counter += 1
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(self.seed + layer_idx * 10007 + self._call_counter)
                    mask, overlap_z1 = build_zone_mask_fp32(
                        a_base=a_base,
                        tau_d=tau_d,
                        condition=self.condition,
                        q_zone2=self.q_zone2,
                        generator=gen,
                    )
                    self.mask_ones += int((mask > 0.5).sum().item())
                    self.mask_total += int(mask.numel())
                    self.overlap_with_z1 += overlap_z1

                    a_masked = a_base + mask * (a_rl - a_base)
                    y_out = (
                        F.linear(a_masked.to(wd_b.dtype), wd_b).to(torch.float32)
                        + F.linear((mask * a_masked).to(dd_d.dtype), dd_d).to(torch.float32)
                    )
                    return y_out.to(orig_dtype)

                return _hook

            self._handles.append(
                mlp.register_forward_hook(_make_hook(l, mlp, dg_dev, du_dev, dd_dev, tau_dev))
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._gpu_cache.clear()


@torch.inference_mode()
def calibrate_swiglu_output_norms(
    model: nn.Module,
    adapter: MLPAdapter,
    delta_weights: Dict[int, Dict[str, torch.Tensor]],
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact per-layer `||Δy_gate||_2`, `||Δy_up||_2`, `||Δy_down||_2`, `||Δy_gd||_2`, `||Δy_full||_2`
    in fp32 on the calibration batch and compute exact output-norm-matching scales:
      `scale_gate[l] = ||Δy_down||_2 / ||Δy_gate||_2`
      `scale_up[l]   = ||Δy_down||_2 / ||Δy_up||_2`.
    """
    layers = sorted(delta_weights.keys())
    sq_sums: Dict[str, Dict[int, float]] = {
        k: {l: 0.0 for l in layers}
        for k in ("gate_only", "up_only", "down_only", "gate_and_down", "full_mlp")
    }
    tok_counts: Dict[int, int] = {l: 0 for l in layers}
    current_mask_ref: List[Optional[torch.Tensor]] = [None]

    handles: List[Any] = []
    gpu_cache: List[torch.Tensor] = []

    for l in layers:
        mlp = adapter.layers[l].mlp
        dev_l = mlp.gate_proj.weight.device
        dw = delta_weights[l]
        dg_d = dw["gate_proj"].to(device=dev_l, dtype=torch.float32)
        du_d = dw["up_proj"].to(device=dev_l, dtype=torch.float32)
        dd_d = dw["down_proj"].to(device=dev_l, dtype=torch.float32)
        gpu_cache.extend([dg_d, du_d, dd_d])

        def _make_hook(layer_idx: int, mlp_mod: nn.Module, dg: torch.Tensor, du: torch.Tensor, dd: torch.Tensor):
            def _hook(_mod, inp, _out):
                x = inp[0].to(torch.float32)
                m = current_mask_ref[0]
                if m is not None:
                    x_valid = x[m.to(device=x.device, dtype=torch.bool)]
                else:
                    x_valid = x.reshape(-1, x.shape[-1])
                if x_valid.numel() == 0:
                    return

                wg_b = mlp_mod.gate_proj.weight.detach().to(torch.float32)
                wu_b = mlp_mod.up_proj.weight.detach().to(torch.float32)
                wd_b = mlp_mod.down_proj.weight.detach().to(torch.float32)

                g_b = F.linear(x_valid, wg_b)
                u_b = F.linear(x_valid, wu_b)
                a_b = F.silu(g_b) * u_b
                y_b = F.linear(a_b, wd_b)

                g_rl = g_b + F.linear(x_valid, dg)
                u_rl = u_b + F.linear(x_valid, du)

                a_gate = F.silu(g_rl) * u_b
                a_up = F.silu(g_b) * u_rl
                a_full = F.silu(g_rl) * u_rl

                dy_gate = F.linear(a_gate - a_b, wd_b)
                dy_up = F.linear(a_up - a_b, wd_b)
                dy_down = F.linear(a_b, dd)
                dy_gd = F.linear(a_gate, wd_b + dd) - y_b
                dy_full = F.linear(a_full, wd_b + dd) - y_b

                sq_sums["gate_only"][layer_idx] += float(dy_gate.pow(2).sum().item())
                sq_sums["up_only"][layer_idx] += float(dy_up.pow(2).sum().item())
                sq_sums["down_only"][layer_idx] += float(dy_down.pow(2).sum().item())
                sq_sums["gate_and_down"][layer_idx] += float(dy_gd.pow(2).sum().item())
                sq_sums["full_mlp"][layer_idx] += float(dy_full.pow(2).sum().item())
                tok_counts[layer_idx] += int(x_valid.shape[0])

            return _hook

        handles.append(mlp.register_forward_hook(_make_hook(l, mlp, dg_d, du_d, dd_d)))

    try:
        n = input_ids.shape[0]
        for i in range(0, n, batch_size):
            batch = input_ids[i : i + batch_size].to(device)
            if attention_mask is not None:
                attn = attention_mask[i : i + batch_size].to(device)
                current_mask_ref[0] = attn
                model(input_ids=batch, attention_mask=attn)
            else:
                current_mask_ref[0] = None
                model(input_ids=batch)
    finally:
        for h in handles:
            h.remove()
        gpu_cache.clear()

    per_layer_norms: Dict[str, Dict[int, float]] = {
        k: {l: math.sqrt(max(sq_sums[k][l], 0.0)) for l in layers}
        for k in sq_sums
    }
    scale_gate: Dict[int, float] = {
        l: float(per_layer_norms["down_only"][l] / max(per_layer_norms["gate_only"][l], 1e-12))
        for l in layers
    }
    scale_up: Dict[int, float] = {
        l: float(per_layer_norms["down_only"][l] / max(per_layer_norms["up_only"][l], 1e-12))
        for l in layers
    }
    summary = {
        k: {
            "mean_layer_l2": float(np.mean([per_layer_norms[k][l] for l in layers])),
            "mean_token_rms": float(
                np.mean([
                    math.sqrt(max(sq_sums[k][l], 0.0) / max(1, tok_counts[l]))
                    for l in layers
                ])
            ),
        }
        for k in sq_sums
    }

    return {
        "per_layer_l2": {k: {str(l): per_layer_norms[k][l] for l in layers} for k in sq_sums},
        "scale_gate": scale_gate,
        "scale_up": scale_up,
        "mean_scale_gate": float(np.mean(list(scale_gate.values()))),
        "mean_scale_up": float(np.mean(list(scale_up.values()))),
        "summary": summary,
    }


class OutputNormMatchedMLPContext:
    """Apply a single SwiGLU projection delta (`gate_proj` or `up_proj`) with per-layer output-delta scaling:
       `y_out = y_base + scale_map[l] * (y_proj_mod - y_base)` in fp32.
    """

    def __init__(
        self,
        adapter: MLPAdapter,
        delta_weights: Dict[int, Dict[str, torch.Tensor]],
        proj_name: Literal["gate_proj", "up_proj"],
        scale_map: Dict[int, float],
    ) -> None:
        if adapter.arch != "swiglu":
            raise ValueError("OutputNormMatchedMLPContext requires a SwiGLU adapter")
        if proj_name not in ("gate_proj", "up_proj"):
            raise ValueError(f"proj_name must be 'gate_proj' or 'up_proj', got {proj_name!r}")
        self.adapter = adapter
        self.delta_weights = delta_weights
        self.proj_name = proj_name
        self.scale_map = {int(k): float(v) for k, v in scale_map.items()}
        self._handles: List[Any] = []
        self._gpu_cache: List[torch.Tensor] = []

    def __enter__(self) -> "OutputNormMatchedMLPContext":
        self._gpu_cache = []
        for l, dw in self.delta_weights.items():
            mlp = self.adapter.layers[l].mlp
            dev_l = mlp.gate_proj.weight.device
            w_dtype = mlp.gate_proj.weight.dtype
            dproj_dev = dw[self.proj_name].to(device=dev_l, dtype=w_dtype)
            scale_l = float(self.scale_map[int(l)])
            self._gpu_cache.append(dproj_dev)

            def _make_hook(mlp_mod: nn.Module, dp_d: torch.Tensor, scale: float):
                def _hook(_mod, inp, _out):
                    x = inp[0]
                    orig_dtype = x.dtype

                    wg_b = mlp_mod.gate_proj.weight.detach()
                    wu_b = mlp_mod.up_proj.weight.detach()
                    wd_b = mlp_mod.down_proj.weight.detach()

                    g_b = F.linear(x, wg_b).to(torch.float32)
                    u_b = F.linear(x, wu_b).to(torch.float32)
                    a_b = F.silu(g_b) * u_b

                    if self.proj_name == "gate_proj":
                        g_m = g_b + F.linear(x, dp_d).to(torch.float32)
                        a_m = F.silu(g_m) * u_b
                    else:
                        u_m = u_b + F.linear(x, dp_d).to(torch.float32)
                        a_m = F.silu(g_b) * u_m

                    # Linearity of down_proj: y_base + scale * (W_down @ a_m - W_down @ a_b)
                    # == W_down @ (a_b + scale * (a_m - a_b))
                    a_scaled = a_b + scale * (a_m - a_b)
                    y_out = F.linear(a_scaled.to(wd_b.dtype), wd_b).to(torch.float32)
                    return y_out.to(orig_dtype)

                return _hook

            self._handles.append(mlp.register_forward_hook(_make_hook(mlp, dproj_dev, scale_l)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._gpu_cache.clear()


# ---------------------------------------------------------------------------
# GPU Generation & On-Policy CoT KL Helpers
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_gsm8k_pass1_with_prompt(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[Dict[str, str]],
    prompt_name: str,
    device: torch.device,
    max_new_tokens: int = 1024,
    gen_batch_size: int = 16,
    return_all_rollouts: bool = False,
) -> Dict[str, Any]:
    """Batched left-padded greedy generation with explicit `attention_mask` on GSM8K."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    rollouts: List[Dict[str, Any]] = []
    try:
        prompts = [format_gsm8k_prompt(p["question"], prompt_name) for p in problems]
        for i in range(0, len(prompts), gen_batch_size):
            batch_prompts = prompts[i : i + gen_batch_size]
            batch_probs = problems[i : i + gen_batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j, (prompt_str, prob) in enumerate(zip(batch_prompts, batch_probs)):
                completion = tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
                ok = is_gsm8k_correct(completion, prob["answer"])
                correct += int(ok)
                if return_all_rollouts or len(rollouts) < 8:
                    entry: Dict[str, Any] = {
                        "idx": int(i + j),
                        "gold": extract_gsm8k_answer(prob["answer"]),
                        "pred": extract_gsm8k_answer(completion),
                        "correct": bool(ok),
                        "completion_tail": completion[-240:],
                    }
                    if return_all_rollouts:
                        entry["question"] = prob["question"]
                        entry["gold_text"] = prob["answer"]
                        entry["prompt"] = prompt_str
                        entry["completion"] = completion
                    rollouts.append(entry)
    finally:
        tokenizer.padding_side = orig_padding_side

    n = len(problems)
    out: Dict[str, Any] = {
        "prompt_name": prompt_name,
        "pass_at_1": float(correct) / max(1, n),
        "n_correct": int(correct),
        "n_total": int(n),
        "samples": rollouts[:8],
    }
    if return_all_rollouts:
        out["rollouts"] = rollouts
    return out


@torch.inference_mode()
def capture_masked_ref_logits_cpu(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cot_mask: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[torch.Tensor], str]:
    """Capture reference next-token logits ONLY at masked CoT positions (per batch) to keep CPU RAM bounded."""
    n = input_ids.shape[0]
    n_masked_total = int(cot_mask[:, 1:].sum().item())
    vocab_size = int(getattr(model.config, "vocab_size", 100278))
    est_fp32_gb = (n_masked_total * vocab_size * 4) / (1024 ** 3)
    store_dtype = torch.float32 if est_fp32_gb <= 8.0 else torch.float16
    _log(
        f"Capturing RL-Zero on-policy CoT reference logits: {n_masked_total} masked tokens "
        f"(est fp32={est_fp32_gb:.2f} GB -> storing in {store_dtype})"
    )

    chunks: List[torch.Tensor] = []
    for i in range(0, n, batch_size):
        b_ids = input_ids[i : i + batch_size].to(device)
        b_attn = attention_mask[i : i + batch_size].to(device)
        b_mask = cot_mask[i : i + batch_size, 1:].to(device=device, dtype=torch.bool)
        logits = model(input_ids=b_ids, attention_mask=b_attn).logits[:, :-1, :].to(torch.float32)
        if b_mask.any():
            chunks.append(logits[b_mask].to(dtype=store_dtype, device="cpu"))
        else:
            chunks.append(torch.empty((0, logits.shape[-1]), dtype=store_dtype))
        del logits
    return chunks, str(store_dtype)


@torch.inference_mode()
def compute_on_policy_cot_kl_fp32(
    model: nn.Module,
    ref_masked_chunks: Sequence[torch.Tensor],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cot_mask: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    """Compute exact mean KL(P_rl || P_model) in fp32 strictly over masked on-policy CoT tokens."""
    total_kl = 0.0
    total_count = 0
    n = input_ids.shape[0]
    for b_idx, i in enumerate(range(0, n, batch_size)):
        b_ids = input_ids[i : i + batch_size].to(device)
        b_attn = attention_mask[i : i + batch_size].to(device)
        b_mask = cot_mask[i : i + batch_size, 1:].to(device=device, dtype=torch.bool)
        if not b_mask.any():
            continue
        logits_q = model(input_ids=b_ids, attention_mask=b_attn).logits[:, :-1, :].to(torch.float32)
        q_sel = logits_q[b_mask]
        p_sel = ref_masked_chunks[b_idx].to(device=device, dtype=torch.float32)
        kl = kl_div_from_logits_fp32(p_sel, q_sel)
        total_kl += float(kl.sum().item())
        total_count += int(kl.numel())
        del logits_q, q_sel, p_sel
    return total_kl / max(1, total_count)


@torch.inference_mode()
def calibrate_all_layer_taus_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    q: float,
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Calibrate per-layer `|a_base|` quantile threshold `tau` across all layers strictly on valid tokens."""
    all_layers = list(range(adapter.n_layers))
    buffers: Dict[int, List[torch.Tensor]] = {l: [] for l in all_layers}
    n = input_ids.shape[0]
    for i in range(0, n, batch_size):
        b_ids = input_ids[i : i + batch_size].to(device)
        b_attn = attention_mask[i : i + batch_size].to(device) if attention_mask is not None else None
        # Capture activations with attention_mask respected
        io = adapter.capture_mlp_io_fp32(b_ids, layers=all_layers, token_positions=None, fold_pre_ln=True)
        for l in all_layers:
            a_l = io[l]["a"]  # [B, T, d_mlp]
            if b_attn is not None:
                valid = a_l[b_attn.to(dtype=torch.bool, device=a_l.device)]
            else:
                valid = a_l.reshape(-1, adapter.d_mlp)
            buffers[l].append(valid.to(dtype=torch.float16, device="cpu"))

    tau_map: Dict[int, torch.Tensor] = {}
    for l in all_layers:
        a = torch.cat(buffers[l], dim=0).to(device=device, dtype=torch.float32)
        n_tok = a.shape[0]
        k = max(1, min(n_tok, int(math.floor(float(q) * n_tok))))
        tau_map[l] = torch.kthvalue(a.abs(), k=k, dim=0).values.cpu()
        del a
    return tau_map


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def run_v5_1_c2(
    out_dir: Path,
    n_gsm: int = 64,
    max_new_tokens: int = 1024,
    n_docs: int = 64,
    seq_len: int = 192,
    pilot_n: int = 16,
    batch_size: int = 8,
    gen_batch_size: int = 16,
    seed: int = 42,
    dtype_str: str = "bfloat16",
    device_str: str = "cuda",
    smoke: bool = False,
    force: bool = False,
    evict_cache: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    if device.type == "cpu":
        dtype = torch.float32

    if smoke:
        n_gsm = 8
        max_new_tokens = 64
        n_docs = 16
        pilot_n = min(4, n_gsm)
        _log(f"SMOKE mode active: n_gsm={n_gsm}, max_new_tokens={max_new_tokens}, n_docs={n_docs}, pilot_n={pilot_n}")

    shard_part_a = out_dir / "v5_1_c2_part_a_domains.json"
    shard_rollouts = out_dir / "v5_1_c2_part_b_pilot_and_rollouts.json"
    shard_zones = out_dir / "v5_1_c2_part_b_zone_transplants.json"
    shard_swiglu = out_dir / "v5_1_c2_part_b_swiglu_transplants.json"
    final_path = out_dir / "v5_1_c2_clean_domain_and_gsm8k.json"

    t0_all = time.time()
    part_a_data = None if force else _load_json_if_exists(shard_part_a)
    if part_a_data is None:
        part_a_data = {"models": {}, "corpus_meta": {}}

    rollout_data = None if force else _load_json_if_exists(shard_rollouts)
    zone_data = None if force else _load_json_if_exists(shard_zones)
    if zone_data is None:
        zone_data = {"conditions": {}}
    swiglu_data = None if force else _load_json_if_exists(shard_swiglu)
    if swiglu_data is None:
        swiglu_data = {"conditions": {}}

    # Load GSM8K test problems deterministically (pilot is problems[:pilot_n])
    problems = load_gsm8k_problems(n_problems=n_gsm, seed=seed)
    pilot_problems = problems[:pilot_n]

    # Pre-stage Haar orthogonal matrices on GPU once (reused for both models in Part A)
    rot_map_gpu: Optional[Dict[int, torch.Tensor]] = None
    corpora: Optional[Dict[str, torch.Tensor]] = None
    corpus_meta: Optional[Dict[str, Dict[str, Any]]] = None

    # ------------------------------------------------------------------
    # PHASE 1: Load RL-Zero-Math (Part A RL-Zero + Part B Pilot & CoT Rollouts + Ref Logits + W_rl)
    # ------------------------------------------------------------------
    need_rl_part_a = "rl_zero_math" not in part_a_data["models"]
    need_rollouts = rollout_data is None or "rl_rollouts" not in rollout_data
    need_part_b = True  # We always need W_rl + ref_logits for any incomplete Part B conditions

    _log("=== Phase 1: Loading Olmo-3.1-7B-RL-Zero-Math ===")
    rl_model, tokenizer = load_hf_model_and_tokenizer(RL_REPO, RL_REV, device=device, dtype=dtype)
    rl_adapter = MLPAdapter.from_model(rl_model)

    if corpora is None:
        corpora, corpus_meta = load_unpadded_three_domains(tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed)
        part_a_data["corpus_meta"] = corpus_meta

    if need_rl_part_a:
        _log("Part A [rl_zero_math]: Generating Haar rotation matrices on GPU...")
        rot_map_gpu = {
            int(l): _fast_haar_orthogonal_fp32(rl_adapter.d_mlp, seed=seed + 1000 + int(l), device=device).to(device)
            for l in PROBE_LAYERS
        }
        rl_domain_res: Dict[str, Any] = {}
        for dom_name in ("D_pre", "D_math", "D_code"):
            _log(f"Part A [rl_zero_math] evaluating clean unpadded {dom_name}...")
            rl_domain_res[dom_name] = evaluate_unpadded_domain_ablation(
                model=rl_model,
                adapter=rl_adapter,
                input_ids=corpora[dom_name],
                pad_count=corpus_meta[dom_name]["pad_count"],
                layers=PROBE_LAYERS,
                q=Q_ABLATE,
                batch_size=batch_size,
                device=device,
                rot_map_gpu=rot_map_gpu,
            )
            z = rl_domain_res[dom_name]["zero"]
            m = rl_domain_res[dom_name]["mean"]
            _log(
                f"  [rl_zero_math | {dom_name}] zero: rot/nat={z['rot_over_nat_kl']:.3f}x "
                f"(frac_diff={z['frac_diff']:.4f}, gate={z['gate_frac_pass']}); "
                f"mean: rot/nat={m['rot_over_nat_kl']:.3f}x (frac_diff={m['frac_diff']:.4f})"
            )
        part_a_data["models"]["rl_zero_math"] = {
            "repo_id": RL_REPO,
            "revision": RL_REV,
            "domains": rl_domain_res,
        }
        atomic_write_json(shard_part_a, part_a_data)

    # Part B Pilot Prompt Gate + RL-Zero-Math CoT Rollouts
    if need_rollouts:
        _log(f"Part B Pilot: Evaluating prompt_a vs prompt_b on n={pilot_n} GSM8K problems...")
        pilot_a = evaluate_gsm8k_pass1_with_prompt(
            rl_model, tokenizer, pilot_problems, "prompt_a",
            device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
            return_all_rollouts=True,
        )
        pilot_b = evaluate_gsm8k_pass1_with_prompt(
            rl_model, tokenizer, pilot_problems, "prompt_b",
            device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
            return_all_rollouts=True,
        )
        if pilot_b["pass_at_1"] > pilot_a["pass_at_1"]:
            selected_prompt = "prompt_b"
            pilot_rl = pilot_b
        else:
            selected_prompt = "prompt_a"
            pilot_rl = pilot_a
        _log(
            f"Part B Pilot RL-Zero: prompt_a={pilot_a['pass_at_1']:.3f}, prompt_b={pilot_b['pass_at_1']:.3f} "
            f"-> selected={selected_prompt}"
        )

        # Generate remaining problems[pilot_n:] with selected_prompt
        if len(problems) > pilot_n:
            _log(f"Part B Rollouts: Generating remaining {len(problems) - pilot_n} RL-Zero CoT rollouts...")
            rest_eval = evaluate_gsm8k_pass1_with_prompt(
                rl_model, tokenizer, problems[pilot_n:], selected_prompt,
                device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                return_all_rollouts=True,
            )
            all_rollouts = list(pilot_rl["rollouts"])
            for r in rest_eval["rollouts"]:
                r_copy = dict(r)
                r_copy["idx"] = int(r["idx"]) + pilot_n
                all_rollouts.append(r_copy)
        else:
            all_rollouts = list(pilot_rl["rollouts"])

        n_correct_all = sum(int(r["correct"]) for r in all_rollouts)
        rl_full_pass = float(n_correct_all) / max(1, len(all_rollouts))
        _log(f"Part B RL-Zero full GSM8K pass@1 ({n_correct_all}/{len(all_rollouts)}) = {rl_full_pass:.4f}")

        rollout_data = {
            "selected_prompt": selected_prompt,
            "prompt_template": PROMPT_TEMPLATES[selected_prompt],
            "pilot_n": int(pilot_n),
            "pilot_rl_prompt_a": {k: v for k, v in pilot_a.items() if k != "rollouts"},
            "pilot_rl_prompt_b": {k: v for k, v in pilot_b.items() if k != "rollouts"},
            "pilot_rl_pass": float(pilot_rl["pass_at_1"]),
            "rl_full_pass_at_1": float(rl_full_pass),
            "rl_full_n_correct": int(n_correct_all),
            "rl_full_n_total": int(len(all_rollouts)),
            "rl_rollouts": all_rollouts,
        }
        atomic_write_json(shard_rollouts, rollout_data)

    selected_prompt = str(rollout_data["selected_prompt"])
    rl_rollouts = rollout_data["rl_rollouts"]

    # Build on-policy CoT teacher-forcing tensors & capture RL-Zero reference logits
    cot_input_ids, cot_attention_mask, cot_mask = build_on_policy_cot_tensors(
        tokenizer, rl_rollouts, max_seq_len=512
    )
    ref_masked_chunks, ref_dtype_str = capture_masked_ref_logits_cpu(
        rl_model, cot_input_ids, cot_attention_mask, cot_mask,
        batch_size=batch_size, device=device,
    )

    # Extract RL-Zero MLP weights across all 32 layers to CPU before releasing RL-Zero
    all_layers = list(range(rl_adapter.n_layers))
    w_rl_cpu = extract_mlp_weights_cpu(rl_adapter, all_layers, dtype=torch.float16)

    release_model(rl_model)
    del rl_adapter
    if evict_cache:
        evict_hf_repo_cache(RL_REPO)

    # ------------------------------------------------------------------
    # PHASE 2: Load Base Olmo-3-1025-7B (Part A Base + Part B Transplants)
    # ------------------------------------------------------------------
    _log("=== Phase 2: Loading Base Olmo-3-1025-7B ===")
    base_model, base_tokenizer = load_hf_model_and_tokenizer(BASE_REPO, BASE_REV, device=device, dtype=dtype)
    base_adapter = MLPAdapter.from_model(base_model)

    if "base" not in part_a_data["models"]:
        if rot_map_gpu is None:
            rot_map_gpu = {
                int(l): _fast_haar_orthogonal_fp32(base_adapter.d_mlp, seed=seed + 1000 + int(l), device=device).to(device)
                for l in PROBE_LAYERS
            }
        base_domain_res: Dict[str, Any] = {}
        for dom_name in ("D_pre", "D_math", "D_code"):
            _log(f"Part A [base] evaluating clean unpadded {dom_name}...")
            base_domain_res[dom_name] = evaluate_unpadded_domain_ablation(
                model=base_model,
                adapter=base_adapter,
                input_ids=corpora[dom_name],
                pad_count=corpus_meta[dom_name]["pad_count"],
                layers=PROBE_LAYERS,
                q=Q_ABLATE,
                batch_size=batch_size,
                device=device,
                rot_map_gpu=rot_map_gpu,
            )
            z = base_domain_res[dom_name]["zero"]
            m = base_domain_res[dom_name]["mean"]
            _log(
                f"  [base | {dom_name}] zero: rot/nat={z['rot_over_nat_kl']:.3f}x "
                f"(frac_diff={z['frac_diff']:.4f}, gate={z['gate_frac_pass']}); "
                f"mean: rot/nat={m['rot_over_nat_kl']:.3f}x (frac_diff={m['frac_diff']:.4f})"
            )
        part_a_data["models"]["base"] = {
            "repo_id": BASE_REPO,
            "revision": BASE_REV,
            "domains": base_domain_res,
        }
        atomic_write_json(shard_part_a, part_a_data)

    # Free Part A GPU rotation matrices before Part B transplants
    if rot_map_gpu is not None:
        rot_map_gpu.clear()
        rot_map_gpu = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Extract Base MLP weights & compute exact fp32 deltas ΔW_RL = W_rl - W_base
    w_base_cpu = extract_mlp_weights_cpu(base_adapter, all_layers, dtype=torch.float16)
    deltas_fp32 = compute_mlp_deltas_fp32(w_base_cpu, w_rl_cpu)
    del w_rl_cpu
    gc.collect()

    # Calibrate Base's per-layer tau_92.2 across all 32 layers on the on-policy CoT sequences
    _log("Part B: Calibrating Base per-layer tau_92.2 across all 32 layers on on-policy CoT...")
    tau_all_layers = calibrate_all_layer_taus_fp32(
        base_adapter, cot_input_ids, cot_attention_mask,
        q=Q_ABLATE, batch_size=batch_size, device=device,
    )

    # ------------------------------------------------------------------
    # Part B.1: Matched-Count Zone Transplants (base + 6 conditions)
    # ------------------------------------------------------------------
    zone_conditions: Tuple[str, ...] = (
        "base",
        "zone1_top7.8",
        "zone2_sub7.8",
        "random_7.8",
        "zone2_all92.2",
        "random_92.2",
        "full_mlp",
    )

    for cond in zone_conditions:
        if cond in zone_data["conditions"] and not force:
            _log(f"Part B Zone [{cond}]: loaded from shard.")
            continue

        _log(f"Part B Zone [{cond}]: evaluating on-policy CoT KL + GSM8K pass@1 (n={n_gsm})...")
        apply_mlp_delta_inplace(base_adapter, w_base_cpu, None)
        mask_stats: Optional[Dict[str, Any]] = None

        if cond == "base":
            kl_val = compute_on_policy_cot_kl_fp32(
                base_model, ref_masked_chunks, cot_input_ids, cot_attention_mask, cot_mask,
                batch_size=batch_size, device=device,
            )
            gsm_res = evaluate_gsm8k_pass1_with_prompt(
                base_model, base_tokenizer, problems, selected_prompt,
                device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                return_all_rollouts=True,
            )
            # Complete pilot gate using problems[:pilot_n]
            pilot_base_correct = sum(int(r["correct"]) for r in gsm_res["rollouts"][:pilot_n])
            pilot_base_pass = float(pilot_base_correct) / max(1, pilot_n)
            pilot_rl_pass = float(rollout_data["pilot_rl_pass"])
            rollout_data["pilot_base_pass"] = pilot_base_pass
            rollout_data["pilot_delta_pass"] = pilot_rl_pass - pilot_base_pass
            rollout_data["pilot_gate_pass"] = bool(
                pilot_rl_pass >= 0.65 and (pilot_rl_pass - pilot_base_pass) >= 0.20
            )
            atomic_write_json(shard_rollouts, rollout_data)
            _log(
                f"  Pilot Gate: RL-Zero={pilot_rl_pass:.3f} vs Base={pilot_base_pass:.3f} "
                f"(delta={pilot_rl_pass - pilot_base_pass:+.3f}) -> pilot_gate_pass={rollout_data['pilot_gate_pass']}"
            )
            gsm_res.pop("rollouts", None)

        elif cond == "full_mlp":
            apply_mlp_delta_inplace(base_adapter, w_base_cpu, deltas_fp32)
            kl_val = compute_on_policy_cot_kl_fp32(
                base_model, ref_masked_chunks, cot_input_ids, cot_attention_mask, cot_mask,
                batch_size=batch_size, device=device,
            )
            gsm_res = evaluate_gsm8k_pass1_with_prompt(
                base_model, base_tokenizer, problems, selected_prompt,
                device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
            )
            apply_mlp_delta_inplace(base_adapter, w_base_cpu, None)

        else:
            ctx = MatchedCountZoneDeltaContext(
                adapter=base_adapter,
                delta_weights=deltas_fp32,
                tau_map=tau_all_layers,
                condition=cond,  # type: ignore[arg-type]
                q_zone2=Q_ABLATE,
                seed=seed,
            )
            with ctx:
                kl_val = compute_on_policy_cot_kl_fp32(
                    base_model, ref_masked_chunks, cot_input_ids, cot_attention_mask, cot_mask,
                    batch_size=batch_size, device=device,
                )
                mask_stats = ctx.get_stats()
                gsm_res = evaluate_gsm8k_pass1_with_prompt(
                    base_model, base_tokenizer, problems, selected_prompt,
                    device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                )

        kl_base = float(zone_data["conditions"]["base"]["on_policy_cot_kl"]) if "base" in zone_data["conditions"] else float(kl_val)
        kl_closure = float(1.0 - kl_val / max(kl_base, 1e-12)) if cond != "base" else 0.0

        zone_data["conditions"][cond] = {
            "on_policy_cot_kl": float(kl_val),
            "kl_closure": float(kl_closure),
            "pass_at_1": float(gsm_res["pass_at_1"]),
            "n_correct": int(gsm_res["n_correct"]),
            "n_total": int(gsm_res["n_total"]),
            "samples": gsm_res["samples"],
            "mask_stats": mask_stats,
        }
        atomic_write_json(shard_zones, zone_data)
        _log(
            f"  [{cond}] pass@1={gsm_res['pass_at_1']:.4f} ({gsm_res['n_correct']}/{gsm_res['n_total']}), "
            f"on_policy_KL={kl_val:.5f} (closure={kl_closure:+.3f})"
        )

    kl_base_ref = float(zone_data["conditions"]["base"]["on_policy_cot_kl"])

    # ------------------------------------------------------------------
    # Part B.2: Output-Norm-Matched SwiGLU 3-Way Transplants
    # ------------------------------------------------------------------
    apply_mlp_delta_inplace(base_adapter, w_base_cpu, None)
    _log("Part B SwiGLU: Calibrating exact per-layer ||Δy_gate||_2, ||Δy_up||_2, ||Δy_down||_2...")
    norm_calib = calibrate_swiglu_output_norms(
        base_model, base_adapter, deltas_fp32,
        cot_input_ids, cot_attention_mask,
        batch_size=batch_size, device=device,
    )
    swiglu_data["output_norm_calibration"] = {
        "per_layer_l2": norm_calib["per_layer_l2"],
        "scale_gate": {str(k): v for k, v in norm_calib["scale_gate"].items()},
        "scale_up": {str(k): v for k, v in norm_calib["scale_up"].items()},
        "mean_scale_gate": norm_calib["mean_scale_gate"],
        "mean_scale_up": norm_calib["mean_scale_up"],
        "summary": norm_calib["summary"],
    }
    _log(
        f"  Output-norm calibration: mean_scale_gate={norm_calib['mean_scale_gate']:.4f}, "
        f"mean_scale_up={norm_calib['mean_scale_up']:.4f}"
    )

    swiglu_specs: List[Tuple[str, Optional[Tuple[str, ...]], Optional[str]]] = [
        ("gate_only", ("gate_proj",), None),
        ("up_only", ("up_proj",), None),
        ("down_only", ("down_proj",), None),
        ("gate_and_down", ("gate_proj", "down_proj"), None),
        ("full_mlp", ("gate_proj", "up_proj", "down_proj"), None),
        ("gate_norm_matched", None, "gate_proj"),
        ("up_norm_matched", None, "up_proj"),
    ]

    for cond_name, raw_projs, norm_match_proj in swiglu_specs:
        if cond_name in swiglu_data["conditions"] and not force:
            _log(f"Part B SwiGLU [{cond_name}]: loaded from shard.")
            continue

        if cond_name == "full_mlp" and "full_mlp" in zone_data["conditions"]:
            swiglu_data["conditions"]["full_mlp"] = dict(zone_data["conditions"]["full_mlp"])
            atomic_write_json(shard_swiglu, swiglu_data)
            _log("Part B SwiGLU [full_mlp]: reused from Zone transplant shard.")
            continue

        _log(f"Part B SwiGLU [{cond_name}]: evaluating on-policy CoT KL + GSM8K pass@1...")
        apply_mlp_delta_inplace(base_adapter, w_base_cpu, None)

        if raw_projs is not None:
            sub_deltas = {
                l: {k: deltas_fp32[l][k] for k in raw_projs}
                for l in all_layers
            }
            apply_mlp_delta_inplace(base_adapter, w_base_cpu, sub_deltas)
            kl_val = compute_on_policy_cot_kl_fp32(
                base_model, ref_masked_chunks, cot_input_ids, cot_attention_mask, cot_mask,
                batch_size=batch_size, device=device,
            )
            gsm_res = evaluate_gsm8k_pass1_with_prompt(
                base_model, base_tokenizer, problems, selected_prompt,
                device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
            )
            apply_mlp_delta_inplace(base_adapter, w_base_cpu, None)
        else:
            assert norm_match_proj in ("gate_proj", "up_proj")
            scale_map = norm_calib["scale_gate"] if norm_match_proj == "gate_proj" else norm_calib["scale_up"]
            with OutputNormMatchedMLPContext(
                adapter=base_adapter,
                delta_weights=deltas_fp32,
                proj_name=norm_match_proj,  # type: ignore[arg-type]
                scale_map=scale_map,
            ):
                kl_val = compute_on_policy_cot_kl_fp32(
                    base_model, ref_masked_chunks, cot_input_ids, cot_attention_mask, cot_mask,
                    batch_size=batch_size, device=device,
                )
                gsm_res = evaluate_gsm8k_pass1_with_prompt(
                    base_model, base_tokenizer, problems, selected_prompt,
                    device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                )

        kl_closure = float(1.0 - kl_val / max(kl_base_ref, 1e-12))
        swiglu_data["conditions"][cond_name] = {
            "on_policy_cot_kl": float(kl_val),
            "kl_closure": float(kl_closure),
            "pass_at_1": float(gsm_res["pass_at_1"]),
            "n_correct": int(gsm_res["n_correct"]),
            "n_total": int(gsm_res["n_total"]),
            "samples": gsm_res["samples"],
        }
        atomic_write_json(shard_swiglu, swiglu_data)
        _log(
            f"  [{cond_name}] pass@1={gsm_res['pass_at_1']:.4f} ({gsm_res['n_correct']}/{gsm_res['n_total']}), "
            f"on_policy_KL={kl_val:.5f} (closure={kl_closure:+.3f})"
        )

    release_model(base_model)
    del base_adapter

    # Merge final atomic JSON
    final_payload: Dict[str, Any] = {
        "control": "V5.1-C2",
        "config": {
            "base_repo": BASE_REPO,
            "rl_repo": RL_REPO,
            "probe_layers": list(PROBE_LAYERS),
            "q_ablate": float(Q_ABLATE),
            "n_gsm": int(n_gsm),
            "max_new_tokens": int(max_new_tokens),
            "n_docs": int(n_docs),
            "seq_len": int(seq_len),
            "pilot_n": int(pilot_n),
            "seed": int(seed),
            "smoke": bool(smoke),
            "ref_logits_dtype": ref_dtype_str,
            "elapsed_sec": float(time.time() - t0_all),
        },
        "part_a_clean_3domain": part_a_data,
        "part_b_pilot_and_rl": {k: v for k, v in rollout_data.items() if k != "rl_rollouts"},
        "part_b_zone_transplants": zone_data,
        "part_b_swiglu_transplants": swiglu_data,
    }
    atomic_write_json(final_path, final_payload)
    _log(f"Saved final merged C2 output -> {final_path} ({time.time() - t0_all:.1f}s)")
    return final_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V5.1 Control C2: Clean 3-Domain + GSM8K pass@1 & Transplants")
    p.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v5_1"))
    p.add_argument("--n_gsm", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--n_docs", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=192)
    p.add_argument("--pilot_n", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--evict_cache", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_v5_1_c2(
        out_dir=args.out_dir,
        n_gsm=args.n_gsm,
        max_new_tokens=args.max_new_tokens,
        n_docs=args.n_docs,
        seq_len=args.seq_len,
        pilot_n=args.pilot_n,
        batch_size=args.batch_size,
        gen_batch_size=args.gen_batch_size,
        seed=args.seed,
        dtype_str=args.dtype,
        device_str=args.device,
        smoke=args.smoke,
        force=args.force,
        evict_cache=args.evict_cache,
    )


if __name__ == "__main__":
    main()
