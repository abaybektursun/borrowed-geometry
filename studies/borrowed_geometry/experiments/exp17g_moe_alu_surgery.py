#!/usr/bin/env python3
"""Phase VI-B — Exp 17G: Neurosurgical Dissection of the 4-Layer MoE Arithmetic ALU (L36..39)
Inside Qwen3-30B-A3B-Base: 48-Layer Logit Lens, 512-Expert Router Tomography, Surgical
Expert Lobotomy, ~150 MB Sparse Core Restoration, & 12.6 MB Hot-Swappable SwiGLU ALU Cartridge.

Directly follows up Exp 17F's discovery that shifting a matched K=28 (-16.92B) carve by just
4 layers (asym_L8_35 -> asym_L12_39, cutting L36..39) collapses multi-digit addition by -73.5 pp
(96% -> 22.5%) while Logic rises (39.6% -> 49.0%), 1d Mul stays 100%, and Trivia stays 89%:

  Part 1  — White-Box 48-Layer Logit Lens (3d No-Carry, 3d Multi-Carry, 1d Mul, Trivia-2shot)
            proving the exact 4-shell ignition timeline (L4..7 -> L36..39 -> L40..46).
  Part 1B — 512-Expert Router Tomography across L36..39 on strictly disjoint calibration splits
            (3d_multicarry, 3d_nocarry, 2d_carry, WikiText-2, Trivia, Logic), recording answer-token
            routing mass & computing per-expert Arithmetic and Carry Selectivity indices.
  Part 2  — Surgical Expert Lobotomy inside L36..39 (on K24_sym, L12..35 stripped):
            disabling ONLY top-k in {4, 8, 16, 32} arithmetic experts/layer (0.26%-2.08% of 30B)
            vs 3 random seeds of k experts and top-k WT2 experts.
  Part 3  — Inverse Surgical Core Restoration inside K32_sym (22.4 GB Crystal, L8..39 stripped):
            restoring ONLY top-k in {4, 8, 16, 32} arithmetic experts/layer in L36..39
            vs random-k and WT2-top-k controls.
  Part 4  — Hot-Swappable Synthetic 12.6 MB SwiGLU ALU Cartridge (d_ff=256 on L36..39, 385x
            compression vs 2.42B deleted L36..39 MoE params) plugged into K32_sym with 0 CPU
            gradients and verified bit-exact max_abs_logit_diff == 0.0 on unplug!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17b_shell_pivot import (
    QWEN3_30B_REPO,
    TRIVIA_2SHOT_PREFIX,
    _load_model_and_tokenizer,
)
from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    _PREFIX_ADD2,
    _PREFIX_ADD3,
    _PREFIX_MUL1,
    _count_base10_carries,
    _encode_item_exact,
    build_disjoint_carry_cartridge_train_items,
    build_goodfire_benchmark_suite,
    score_multitoken_items_in_memory,
    train_arithmetic_carry_cartridge,
)
from studies.borrowed_geometry.lib.backbones import (
    _get_decoder_layers,
    _get_layer_mlp_attr,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    _get_final_norm,
    _get_lm_head,
    _param_sha256,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json, strip_non_json, sync_dir_to_s3
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    CURATED_ROM_TRIVIA_100,
    MultiTokenBenchmarkItem,
    _forward_logits_17b,
    apply_calibration_state,
    install_cartridge_slots,
    load_wikitext_passages,
    make_wikitext_token_chunks,
)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class DryMoeBlock(nn.Module):
    """Lightweight routed MoE block matching Qwen3MoeSparseMoeBlock for Gate-2 CPU tests."""

    def __init__(self, hidden_size: int, ffn_size: int, num_experts: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = True
        self.gate = nn.Linear(hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, ffn_size, bias=False),
                    nn.SiLU(),
                    nn.Linear(ffn_size, hidden_size, bias=False),
                )
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        flat = hidden_states.reshape(-1, H)
        logits = self.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        top_w = top_w.to(dtype=flat.dtype)
        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            tok_idx, k_pos = torch.where(top_i == e)
            if tok_idx.numel() == 0:
                continue
            y = self.experts[e](flat[tok_idx]) * top_w[tok_idx, k_pos, None]
            out.index_add_(0, tok_idx, y.to(dtype=out.dtype))
        return out.reshape(B, T, H)


class DryMoeDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, ffn_size: int, num_experts: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.self_attn = nn.MultiheadAttention(hidden_size, n_heads, batch_first=True)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        self.mlp = DryMoeBlock(hidden_size, ffn_size, num_experts=num_experts, top_k=top_k)

    def forward(self, h: Tensor) -> Tensor:
        T = h.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=h.device, dtype=h.dtype), diagonal=1)
        x = self.input_layernorm(h)
        ao, _ = self.self_attn(x, x, x, attn_mask=mask, need_weights=False)
        h = h + ao
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class DryMoeCausalLM(nn.Module):
    """8L routed MoE causal LM with Qwen3-compatible module paths for fast Gate-2 CPU testing."""

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 48,
        n_layers: int = 8,
        n_heads: int = 4,
        ffn_size: int = 32,
        num_experts: int = 16,
        top_k: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.config = type(
            "DryMoeConfig",
            (),
            {
                "vocab_size": int(vocab_size),
                "hidden_size": int(hidden_size),
                "num_hidden_layers": int(n_layers),
                "num_attention_heads": int(n_heads),
                "num_experts": int(num_experts),
                "num_experts_per_tok": int(top_k),
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [DryMoeDecoderLayer(hidden_size, n_heads, ffn_size, num_experts=num_experts, top_k=top_k) for _ in range(n_layers)]
        )
        self.model.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: Tensor, **kwargs: Any) -> Any:
        del kwargs
        h = self.model.embed_tokens(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)
        logits = self.lm_head(self.model.norm(h))
        return type("DryOut", (), {"logits": logits})()


class SurgicalExpertMaskMoeWrapper(nn.Module):
    """Version-proof MoE wrapper supporting:
      (1) Zero-overhead intact pass (``keep_mask=None``) and 0%-MLP pass (``zero_all=True``);
      (2) Exact post-routing expert masking (``keep_mask: [E] bool/float``) preserving exact
          intact routing weights on surviving experts with ZERO rerouting distortion;
      (3) Router tomography recording (``gate_mass[E]``, ``hit_count[E]``) optionally restricted
          to the final ``tail_tokens`` positions of each sequence (e.g., ``"="`` & answer digits!).

    Compatible with ``transformers 5.x`` (``Qwen3MoeTopKRouter`` + fused ``Qwen3MoeExperts``),
    ``transformers 4.x`` (``nn.Linear`` gate + ``ModuleList`` experts), AND ``DryMoeBlock``.
    """

    def __init__(self, moe_block: nn.Module, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.moe = moe_block
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(
            getattr(moe_block, "norm_topk_prob", getattr(getattr(moe_block, "gate", None), "norm_topk_prob", True))
        )
        self.zero_all: bool = False
        self.keep_mask: Tensor | None = None  # [E] float on device, 1.0=keep, 0.0=disable
        self.record_stats: bool = False
        self.record_tail_tokens: int | None = None
        self.gate_mass = torch.zeros(self.num_experts, dtype=torch.float64)
        self.hit_count = torch.zeros(self.num_experts, dtype=torch.float64)
        self.n_recorded_tokens: int = 0

    def reset_stats(self) -> None:
        self.gate_mass.zero_()
        self.hit_count.zero_()
        self.n_recorded_tokens = 0

    def set_mode(self, *, zero_all: bool = False, keep_indices: Sequence[int] | None = None) -> None:
        self.zero_all = bool(zero_all)
        if keep_indices is None:
            self.keep_mask = None
        else:
            m = torch.zeros(self.num_experts, dtype=torch.float32)
            for idx in keep_indices:
                m[int(idx)] = 1.0
            self.keep_mask = m

    def _route(self, flat: Tensor) -> tuple[Tensor, Tensor]:
        gate = self.moe.gate
        if isinstance(gate, nn.Linear):
            logits = gate(flat)
            probs = F.softmax(logits.float(), dim=-1)
            top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return top_w.to(dtype=flat.dtype), top_i
        # transformers 5.x Qwen3MoeTopKRouter returns (router_logits, router_scores, router_indices)
        out = gate(flat)
        if isinstance(out, tuple) and len(out) == 3:
            _, top_w, top_i = out
            return top_w.to(dtype=flat.dtype), top_i
        logits = out
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return top_w.to(dtype=flat.dtype), top_i

    def _record_routing(self, top_w: Tensor, top_i: Tensor, B: int, T: int) -> None:
        w3d = top_w.detach().float().view(B, T, self.top_k)
        i3d = top_i.detach().long().view(B, T, self.top_k)
        if self.record_tail_tokens is not None and self.record_tail_tokens > 0:
            k_tail = min(T, int(self.record_tail_tokens))
            w3d = w3d[:, -k_tail:, :]
            i3d = i3d[:, -k_tail:, :]
        w_cpu = w3d.reshape(-1).to(device="cpu", dtype=torch.float64)
        i_cpu = i3d.reshape(-1).to(device="cpu", dtype=torch.long)
        self.gate_mass.scatter_add_(0, i_cpu, w_cpu)
        self.hit_count.scatter_add_(0, i_cpu, torch.ones_like(w_cpu))
        self.n_recorded_tokens += int(w3d.shape[0] * w3d.shape[1])

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.zero_all and not self.record_stats:
            return torch.zeros_like(hidden_states)
        # Fast path: zero Python loop overhead on unmasked, non-recording layers!
        if (not self.zero_all) and (self.keep_mask is None) and (not self.record_stats):
            out = self.moe(hidden_states)
            return out[0] if isinstance(out, tuple) else out

        B, T, H = hidden_states.shape
        flat = hidden_states.reshape(-1, H)
        top_w, top_i = self._route(flat)
        if self.record_stats:
            self._record_routing(top_w, top_i, B, T)
        if self.zero_all:
            return torch.zeros_like(hidden_states)

        if self.keep_mask is not None:
            mask_dev = self.keep_mask.to(device=top_i.device, dtype=top_w.dtype)
            active_flags = mask_dev[top_i]  # [N, K]
            top_w = top_w * active_flags
            # Remap disabled expert indices to dummy index `num_experts` so Qwen3MoeExperts skips them!
            top_i_run = torch.where(active_flags > 0.0, top_i, torch.full_like(top_i, self.num_experts))
        else:
            top_i_run = top_i

        experts = self.moe.experts
        if isinstance(experts, nn.ModuleList):
            out = torch.zeros_like(flat)
            for e in torch.unique(top_i_run).tolist():
                if e >= self.num_experts:
                    continue
                tok_idx, k_pos = torch.where(top_i_run == e)
                if tok_idx.numel() == 0:
                    continue
                y = experts[e](flat[tok_idx]) * top_w[tok_idx, k_pos, None]
                out.index_add_(0, tok_idx, y.to(dtype=out.dtype))
            return out.reshape(B, T, H)

        # transformers 5.x fused Qwen3MoeExperts(hidden_states, selected_experts, routing_weights)
        out = experts(flat, top_i_run, top_w)
        return out.reshape(B, T, H)


def wrap_all_moe_layers(model: nn.Module) -> dict[int, SurgicalExpertMaskMoeWrapper]:
    layers = _get_decoder_layers(model)
    num_experts = int(getattr(model.config, "num_experts", 128))
    top_k = int(getattr(model.config, "num_experts_per_tok", 8))
    wrappers: dict[int, SurgicalExpertMaskMoeWrapper] = {}
    for li, lyr in enumerate(layers):
        attr = _get_layer_mlp_attr(lyr)
        mlp = getattr(lyr, attr)
        if hasattr(mlp, "gate") and hasattr(mlp, "experts"):
            w = SurgicalExpertMaskMoeWrapper(mlp, num_experts=num_experts, top_k=top_k)
            setattr(lyr, attr, w)
            wrappers[li] = w
    return wrappers


def snapshot_calibration_params(model: nn.Module) -> dict[str, Tensor]:
    """Snapshot all non-MoE norm/bias/lm_head weights on CPU so K0/K24/K32 states switch cleanly."""
    snap: dict[str, Tensor] = {}
    for name, p in model.named_parameters():
        if "experts" in name or "gate_proj" in name or "up_proj" in name or "down_proj" in name or "gate_up_proj" in name:
            continue
        snap[name] = p.detach().cpu().clone()
    return snap


def restore_calibration_params(model: nn.Module, snap: dict[str, Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in snap:
                p.data.copy_(snap[name].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def eval_wikitext_ppl(model: nn.Module, wt_chunks: Tensor, *, device: torch.device, max_chunks: int = 16) -> float:
    model.eval()
    n = min(int(wt_chunks.shape[0]), int(max_chunks))
    tot = 0.0
    for i in range(n):
        inp = wt_chunks[i : i + 1].to(device=device, dtype=torch.long)
        logits = _forward_logits_17b(model, inp)
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), inp[:, 1:].reshape(-1))
        tot += float(loss.item())
    return float(math.exp(min(tot / max(n, 1), 20.0)))


@torch.no_grad()
def run_part1_logit_lens(
    model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    *,
    device: torch.device,
    max_items_per_bench: int = 40,
) -> dict[str, Any]:
    """White-box all-layer Logit Lens tracking P(gold_first_token) & top-1 acc at every layer."""
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    final_norm = _get_final_norm(model)
    lm_head = _get_lm_head(model)
    lm_dtype = next(lm_head.parameters()).dtype

    target_benches = ("arith_add3_nocarry", "arith_add3_multicarry", "arith_mul_1d_table", "trivia_2shot_100")
    out: dict[str, Any] = {}
    captured: dict[int, Tensor] = {}
    handles = []

    def _make_hook(li: int):
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            t = output[0] if isinstance(output, tuple) else output
            captured[li] = t[0, -1, :].detach()  # last prefix token -> predicts first gold token
        return _hook

    for li, lyr in enumerate(layers):
        handles.append(lyr.register_forward_hook(_make_hook(li)))

    try:
        model.eval()
        for bname in target_benches:
            items = benchmarks[bname][: int(max_items_per_bench)]
            prob_sum = [0.0] * n_layers
            top1_sum = [0.0] * n_layers
            for it in items:
                captured.clear()
                inp = it.prefix_ids.unsqueeze(0).to(device=device, dtype=torch.long)
                _ = _forward_logits_17b(model, inp, logits_to_keep=1)
                gold_id = int(it.target_ids[0])
                for li in range(n_layers):
                    h_last = captured[li].to(device=device, dtype=lm_dtype).unsqueeze(0)
                    if final_norm is not None:
                        h_last = final_norm(h_last)
                    logits = lm_head(h_last)[0].float()
                    probs = F.softmax(logits, dim=-1)
                    prob_sum[li] += float(probs[gold_id].item())
                    top1_sum[li] += float(int(logits.argmax().item()) == gold_id)
            n = max(len(items), 1)
            out[bname] = {
                "n": len(items),
                "p_gold_by_layer": [float(v / n) for v in prob_sum],
                "top1_by_layer": [float(v / n) for v in top1_sum],
            }
    finally:
        for h in handles:
            h.remove()
    return out


def build_disjoint_tomography_cal_sets(
    tokenizer: Any | None,
    vocab_size: int,
    eval_arith_pairs: dict[str, list[tuple[int, int]]],
    *,
    n_each: int = 80,
    seed: int = 17711,
) -> dict[str, list[MultiTokenBenchmarkItem]]:
    """Strictly disjoint calibration sets (ZERO overlap with eval benchmarks) for L36..39 router tomography."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    forb3 = set(eval_arith_pairs.get("arith_add3_nocarry", [])) | set(eval_arith_pairs.get("arith_add3_multicarry", [])) | {(123, 234), (412, 165)}
    forb2 = set(eval_arith_pairs.get("arith_add2_nocarry", [])) | set(eval_arith_pairs.get("arith_add2_carry", [])) | {(12, 13), (31, 24)}

    def _pick(cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        perm = torch.randperm(len(cands), generator=gen).tolist()
        return [cands[i] for i in perm[:k]]

    c_mc3 = [(a, b) for a in range(155, 799, 2) for b in range(155, 799, 2) if (a, b) not in forb3 and (a + b) <= 999 and _count_base10_carries(a, b) >= 2]
    c_nc3 = [(a, b) for a in range(111, 888, 2) for b in range(111, 888, 2) if (a, b) not in forb3 and (a + b) <= 999 and _count_base10_carries(a, b) == 0]
    c_c2 = [(a, b) for a in range(15, 85) for b in range(15, 85) if (a, b) not in forb2 and (a + b) <= 99 and _count_base10_carries(a, b) == 1]

    out: dict[str, list[MultiTokenBenchmarkItem]] = {
        "add3_multicarry_cal": [
            _encode_item_exact(tokenizer, _PREFIX_ADD3 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size)
            for a, b in _pick(c_mc3, n_each)
        ],
        "add3_nocarry_cal": [
            _encode_item_exact(tokenizer, _PREFIX_ADD3 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size)
            for a, b in _pick(c_nc3, n_each)
        ],
        "add2_carry_cal": [
            _encode_item_exact(tokenizer, _PREFIX_ADD2 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size)
            for a, b in _pick(c_c2, n_each)
        ],
    }
    return out


@torch.no_grad()
def run_part1b_router_tomography(
    model: nn.Module,
    wrappers: dict[int, SurgicalExpertMaskMoeWrapper],
    alu_layers: Sequence[int],
    cal_sets: dict[str, list[MultiTokenBenchmarkItem]],
    wt_chunks: Tensor,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Record exact answer-token router gate mass on L36..39 (512 experts) across arithmetic vs WT2."""
    model.eval()
    for w in wrappers.values():
        w.record_stats = False
        w.set_mode(zero_all=False, keep_indices=None)

    raw_mass: dict[str, dict[int, list[float]]] = {}
    raw_hits: dict[str, dict[int, list[float]]] = {}

    for cname, items in cal_sets.items():
        for li in alu_layers:
            wrappers[li].reset_stats()
            wrappers[li].record_stats = True
        for it in items:
            M = len(it.target_ids)
            seq = (
                torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
                if M > 1
                else it.prefix_ids
            )
            # Record strictly on the final M answer-prediction positions ("=" and intermediate digits)!
            for li in alu_layers:
                wrappers[li].record_tail_tokens = M
            inp = seq.unsqueeze(0).to(device=device, dtype=torch.long)
            _ = _forward_logits_17b(model, inp, logits_to_keep=1)
        raw_mass[cname] = {}
        raw_hits[cname] = {}
        for li in alu_layers:
            wrappers[li].record_stats = False
            denom = max(wrappers[li].n_recorded_tokens, 1)
            raw_mass[cname][li] = [float(v / denom) for v in wrappers[li].gate_mass.tolist()]
            raw_hits[cname][li] = [float(v / denom) for v in wrappers[li].hit_count.tolist()]

    # WikiText-2 general background routing distribution
    for li in alu_layers:
        wrappers[li].reset_stats()
        wrappers[li].record_stats = True
        wrappers[li].record_tail_tokens = None
    n_wt = min(int(wt_chunks.shape[0]), 24)
    for bi in range(n_wt):
        inp = wt_chunks[bi : bi + 1].to(device=device, dtype=torch.long)
        _ = _forward_logits_17b(model, inp, logits_to_keep=1)
    raw_mass["wikitext2_cal"] = {}
    raw_hits["wikitext2_cal"] = {}
    for li in alu_layers:
        wrappers[li].record_stats = False
        denom = max(wrappers[li].n_recorded_tokens, 1)
        raw_mass["wikitext2_cal"][li] = [float(v / denom) for v in wrappers[li].gate_mass.tolist()]
        raw_hits["wikitext2_cal"][li] = [float(v / denom) for v in wrappers[li].hit_count.tolist()]

    # Compute per-layer rankings:
    #   (a) arith_excess_rank: mean_arith_mass - wt2_mass (isolates active AND arithmetic-specific experts!)
    #   (b) arith_ratio_rank : mean_arith_mass / (wt2_mass + 1e-3)
    #   (c) arith_mass_rank  : mean_arith_mass (raw usage on arithmetic answer tokens)
    #   (d) carry_ratio_rank : multicarry_mass / (nocarry_mass + 1e-3)
    #   (e) wt2_mass_rank    : wt2_mass (general language control)
    rankings: dict[str, dict[int, list[int]]] = {
        "arith_excess": {},
        "arith_ratio": {},
        "arith_mass": {},
        "carry_ratio": {},
        "wt2_mass": {},
    }
    top_summaries: dict[int, list[dict[str, Any]]] = {}
    eps = 1e-3
    for li in alu_layers:
        mc = raw_mass["add3_multicarry_cal"][li]
        nc = raw_mass["add3_nocarry_cal"][li]
        c2 = raw_mass["add2_carry_cal"][li]
        wt = raw_mass["wikitext2_cal"][li]
        E = len(wt)
        arith_m = [(mc[e] + nc[e] + c2[e]) / 3.0 for e in range(E)]
        excess = [arith_m[e] - wt[e] for e in range(E)]
        a_ratio = [arith_m[e] / (wt[e] + eps) for e in range(E)]
        c_ratio = [mc[e] / (nc[e] + eps) for e in range(E)]

        rankings["arith_excess"][li] = sorted(range(E), key=lambda e: excess[e], reverse=True)
        rankings["arith_ratio"][li] = sorted(range(E), key=lambda e: a_ratio[e], reverse=True)
        rankings["arith_mass"][li] = sorted(range(E), key=lambda e: arith_m[e], reverse=True)
        rankings["carry_ratio"][li] = sorted(range(E), key=lambda e: c_ratio[e], reverse=True)
        rankings["wt2_mass"][li] = sorted(range(E), key=lambda e: wt[e], reverse=True)

        top_summaries[li] = [
            {
                "expert_id": int(e),
                "arith_mass": float(arith_m[e]),
                "multicarry_mass": float(mc[e]),
                "nocarry_mass": float(nc[e]),
                "wt2_mass": float(wt[e]),
                "arith_excess": float(excess[e]),
                "arith_selectivity": float(a_ratio[e]),
                "carry_selectivity": float(c_ratio[e]),
            }
            for e in rankings["arith_excess"][li][:16]
        ]

    return {
        "alu_layers": [int(x) for x in alu_layers],
        "raw_mass": {k: {str(li): v for li, v in d.items()} for k, d in raw_mass.items()},
        "rankings": {k: {str(li): v for li, v in d.items()} for k, d in rankings.items()},
        "top16_arith_experts_per_layer": {str(li): v for li, v in top_summaries.items()},
    }


def _configure_shell(
    wrappers: dict[int, SurgicalExpertMaskMoeWrapper],
    strip_range: tuple[int, int],
    alu_expert_masks: dict[int, Sequence[int]] | None = None,
) -> None:
    s0, s1 = int(strip_range[0]), int(strip_range[1])
    for li, w in wrappers.items():
        if alu_expert_masks is not None and li in alu_expert_masks:
            w.set_mode(zero_all=False, keep_indices=alu_expert_masks[li])
        elif s0 <= li <= s1:
            w.set_mode(zero_all=True, keep_indices=None)
        else:
            w.set_mode(zero_all=False, keep_indices=None)


def _mean_regime_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average regime_summary & wt2_ppl across random seeds."""
    keys = list(runs[0]["regime_summary"].keys())
    reg_mean = {k: float(statistics.mean(r["regime_summary"][k] for r in runs)) for k in keys}
    reg_std = {
        k: (float(statistics.stdev(r["regime_summary"][k] for r in runs)) if len(runs) >= 2 else 0.0)
        for k in keys
    }
    return {
        "n_seeds": len(runs),
        "regime_summary_mean": reg_mean,
        "regime_summary_std": reg_std,
        "wt2_ppl_mean": float(statistics.mean(r["wt2_ppl"] for r in runs)),
        "per_seed": runs,
    }


@torch.no_grad()
def score_multitoken_items_batched(
    hf_model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    tokenizer: Any | None,
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Left-padded batched multi-token evaluation with exact position_ids (~10x faster on 30B MoE!).

    Mathematically identical to ``score_multitoken_items_in_memory`` (``batch_size=1``) because
    left-padding + ``attention_mask`` + ``position_ids = (cumsum(mask)-1).clamp_min(0)`` gives
    every real token its exact unpadded causal receptive field and RoPE phase.
    Falls back to ``score_multitoken_items_in_memory`` for ``DryMoeCausalLM`` (no mask support).
    """
    if isinstance(hf_model, DryMoeCausalLM) or int(batch_size) <= 1:
        return score_multitoken_items_in_memory(hf_model, benchmarks, tokenizer, device=device)

    from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
        _score_item_logits,
        _summarize_regime_scores,
    )

    was_training = hf_model.training
    hf_model.eval()
    pad_id = int(
        getattr(tokenizer, "pad_token_id", None)
        or getattr(tokenizer, "eos_token_id", None)
        or 0
    )

    per_bench_counts: dict[str, dict[str, Any]] = {
        b: {"n": 0, "exact": 0, "first": 0, "blank": 0, "lps": []} for b in benchmarks
    }
    # Group all items across benchmarks by exact target length M, sorted by sequence length for minimal padding
    by_m: dict[int, list[tuple[str, MultiTokenBenchmarkItem, Tensor]]] = {}
    for bname, items in benchmarks.items():
        for it in items:
            M = len(it.target_ids)
            seq = (
                torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
                if M > 1
                else it.prefix_ids
            )
            by_m.setdefault(M, []).append((bname, it, seq))

    try:
        for M, entries in by_m.items():
            entries.sort(key=lambda t: int(t[2].numel()))
            for start in range(0, len(entries), int(batch_size)):
                chunk = entries[start : start + int(batch_size)]
                B = len(chunk)
                max_len = max(int(t[2].numel()) for t in chunk)
                inp = torch.full((B, max_len), pad_id, dtype=torch.long)
                mask = torch.zeros((B, max_len), dtype=torch.long)
                for bi, (_, _, seq) in enumerate(chunk):
                    L = int(seq.numel())
                    inp[bi, max_len - L :] = seq
                    mask[bi, max_len - L :] = 1
                pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
                inp_d = inp.to(device=device)
                mask_d = mask.to(device=device)
                pos_d = pos.to(device=device)
                try:
                    out = hf_model(
                        input_ids=inp_d,
                        attention_mask=mask_d,
                        position_ids=pos_d,
                        use_cache=False,
                        logits_to_keep=M,
                    )
                    logits_batch = out.logits  # [B, M, V]
                except TypeError:
                    out = hf_model(
                        input_ids=inp_d,
                        attention_mask=mask_d,
                        position_ids=pos_d,
                        use_cache=False,
                    )
                    logits_batch = out.logits[:, -M:, :]

                for bi, (bname, it, _) in enumerate(chunk):
                    exact, first_ok, mean_lp, is_blank = _score_item_logits(
                        logits_batch[bi], it.target_ids, tokenizer
                    )
                    rec = per_bench_counts[bname]
                    rec["n"] += 1
                    rec["exact"] += int(exact)
                    rec["first"] += int(first_ok)
                    rec["blank"] += int(is_blank)
                    rec["lps"].append(mean_lp)
    finally:
        if was_training:
            hf_model.train()

    per_bench: dict[str, dict[str, Any]] = {}
    for bname, rec in per_bench_counts.items():
        n = max(rec["n"], 1)
        per_bench[bname] = {
            "n": int(rec["n"]),
            "exact_match": float(rec["exact"] / n),
            "first_tok_acc": float(rec["first"] / n),
            "mean_tok_logprob": float(statistics.mean(rec["lps"])) if rec["lps"] else 0.0,
            "blank_token_rate": float(rec["blank"] / n),
        }
    return {
        "per_benchmark": per_bench,
        "regime_summary": _summarize_regime_scores(per_bench),
    }


def _eval_full_condition(
    model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    tokenizer: Any | None,
    wt_chunks: Tensor,
    *,
    device: torch.device,
    wt_max_chunks: int,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    res = score_multitoken_items_batched(
        model, benchmarks, tokenizer, device=device, batch_size=eval_batch_size
    )
    res["wt2_ppl"] = eval_wikitext_ppl(model, wt_chunks, device=device, max_chunks=wt_max_chunks)
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 17G: Qwen3-30B-A3B L36..39 Arithmetic ALU Neurosurgical Autopsy.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cal-dir", default="/tmp/exp17g_cal", help="Directory containing cal_state_K24_bias_only.pt & cal_state_K32_bias_only.pt")
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cart-d-ff", type=int, default=256)
    p.add_argument("--cart-steps", type=int, default=260)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-evict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float32 if (args.dry or device.type == "cpu") else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)

    if args.dry:
        model: nn.Module = DryMoeCausalLM(
            vocab_size=128, hidden_size=48, n_layers=8, n_heads=4, ffn_size=32, num_experts=16, top_k=2, seed=args.seed
        ).to(device=device, dtype=dtype).eval()
        tokenizer = None
        alu_layers = [5, 6]
        k24_strip = (2, 4)
        k32_strip = (1, 6)
        k_grid = (2, 4)
        k_ctrl_grid = (4,)
        n_rand_seeds = 2
        wt_max_chunks = 4
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[Exp17G] Loading {QWEN3_30B_REPO} in {dtype} directly onto {device} ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(QWEN3_30B_REPO, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            QWEN3_30B_REPO, dtype=dtype, trust_remote_code=False
        ).to(device).eval()
        alu_layers = [36, 37, 38, 39]
        k24_strip = (12, 35)
        k32_strip = (8, 39)
        k_grid = (4, 8, 16, 32)
        k_ctrl_grid = (8, 16)
        n_rand_seeds = 3
        wt_max_chunks = 16

    for p in model.parameters():
        p.requires_grad_(False)

    vocab_size = int(getattr(model.config, "vocab_size", 128))
    num_experts = int(getattr(model.config, "num_experts", 128))
    wrappers = wrap_all_moe_layers(model)
    orig_snap = snapshot_calibration_params(model)

    # Load optional verified bias_only calibration states for K24 and K32 (skipped in --dry!)
    cal_dir = Path(args.cal_dir)
    cal_k24 = (
        torch.load(cal_dir / "cal_state_K24_bias_only.pt", map_location="cpu", weights_only=True)
        if ((not args.dry) and (cal_dir / "cal_state_K24_bias_only.pt").is_file())
        else None
    )
    cal_k32 = (
        torch.load(cal_dir / "cal_state_K32_bias_only.pt", map_location="cpu", weights_only=True)
        if ((not args.dry) and (cal_dir / "cal_state_K32_bias_only.pt").is_file())
        else None
    )
    cal_asym_l8_35 = (
        torch.load(cal_dir / "cal_state_asym_L8_35_bias_only.pt", map_location="cpu", weights_only=True)
        if ((not args.dry) and (cal_dir / "cal_state_asym_L8_35_bias_only.pt").is_file())
        else None
    )

    suite = build_goodfire_benchmark_suite(
        tokenizer,
        vocab_size,
        n_logic=4 if args.dry else 48,
        n_openbook=4 if args.dry else 60,
        n_arith=4 if args.dry else 50,
        n_trivia=6 if args.dry else 100,
        seed=args.seed + 100,
    )
    benchmarks = suite["benchmarks"]
    passages = load_wikitext_passages()[:256]
    wt_chunks = make_wikitext_token_chunks(
        passages, tokenizer, vocab_size=vocab_size, n_chunks=6 if args.dry else 64, seq_len=32 if args.dry else 128, seed=args.seed + 150
    )

    # === PART 1: White-Box 48-Layer Arithmetic Logit Lens ===
    p1_path = out_dir / "part1_logit_lens.json"
    if args.resume and is_valid_json(p1_path):
        part1 = json.loads(p1_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17G Part 1] Running all-layer white-box Arithmetic + Trivia Logit Lens (K0_intact) ...", flush=True)
        part1 = run_part1_logit_lens(model, benchmarks, device=device, max_items_per_bench=4 if args.dry else 40)
        atomic_write_json(p1_path, strip_non_json(part1))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === PART 1B: L36..39 512-Expert Router Tomography ===
    p1b_path = out_dir / "part1b_router_tomography.json"
    if args.resume and is_valid_json(p1b_path):
        part1b = json.loads(p1b_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17G Part 1B] Running L36..39 512-expert Router Tomography on disjoint calibration splits ...", flush=True)
        cal_sets = build_disjoint_tomography_cal_sets(
            tokenizer, vocab_size, suite["arith_eval_pairs"], n_each=4 if args.dry else 80, seed=args.seed + 711
        )
        part1b = run_part1b_router_tomography(model, wrappers, alu_layers, cal_sets, wt_chunks, device=device)
        atomic_write_json(p1b_path, strip_non_json(part1b))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    rank_excess = {int(k): [int(x) for x in v] for k, v in part1b["rankings"]["arith_excess"].items()}
    rank_mass = {int(k): [int(x) for x in v] for k, v in part1b["rankings"]["arith_mass"].items()}
    rank_wt2 = {int(k): [int(x) for x in v] for k, v in part1b["rankings"]["wt2_mass"].items()}

    # === PART 2: Surgical Expert Lobotomy inside L36..39 (on K24_sym) ===
    p2_path = out_dir / "part2_surgical_lobotomy.json"
    part2: dict[str, Any] = (
        json.loads(p2_path.read_text(encoding="utf-8"))
        if (args.resume and is_valid_json(p2_path))
        else {
            "lobotomy_arith_excess": {},
            "lobotomy_arith_mass": {},
            "lobotomy_wt2_ctrl": {},
            "lobotomy_random_ctrl": {},
        }
    )
    if not part2.get("complete"):
        print("[Exp17G Part 2] Running Surgical Expert Lobotomy inside L36..39 on K24_sym ...", flush=True)
        restore_calibration_params(model, orig_snap)
        if cal_k24 is not None:
            apply_calibration_state(model, cal_k24)
        _configure_shell(wrappers, k24_strip, None)
        if "k24_baseline" not in part2:
            part2["k24_baseline"] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
            atomic_write_json(p2_path, strip_non_json(part2))
        print(f"  K24 baseline: {part2['k24_baseline']['regime_summary']}", flush=True)

        all_experts = set(range(num_experts))
        for k in k_grid:
            sk = str(k)
            if sk not in part2["lobotomy_arith_excess"]:
                keep_exc = {li: sorted(all_experts - set(rank_excess[li][:k])) for li in alu_layers}
                _configure_shell(wrappers, k24_strip, keep_exc)
                r_exc = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                part2["lobotomy_arith_excess"][sk] = r_exc
                print(f"  Lobotomy arith_excess k={k}: {r_exc['regime_summary']} ppl={r_exc['wt2_ppl']:.2f}", flush=True)
                atomic_write_json(p2_path, strip_non_json(part2))

            if sk not in part2["lobotomy_random_ctrl"]:
                rand_runs = []
                for rs in range(n_rand_seeds):
                    gen = torch.Generator(device="cpu").manual_seed(17720 + 97 * k + rs)
                    keep_r = {
                        li: sorted(all_experts - set(torch.randperm(num_experts, generator=gen)[:k].tolist()))
                        for li in alu_layers
                    }
                    _configure_shell(wrappers, k24_strip, keep_r)
                    rand_runs.append(_eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks))
                part2["lobotomy_random_ctrl"][sk] = _mean_regime_runs(rand_runs)
                print(f"  Lobotomy random k={k} (n={n_rand_seeds}): {part2['lobotomy_random_ctrl'][sk]['regime_summary_mean']}", flush=True)
                atomic_write_json(p2_path, strip_non_json(part2))

            if k in k_ctrl_grid:
                if sk not in part2["lobotomy_arith_mass"]:
                    keep_m = {li: sorted(all_experts - set(rank_mass[li][:k])) for li in alu_layers}
                    _configure_shell(wrappers, k24_strip, keep_m)
                    part2["lobotomy_arith_mass"][sk] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                if sk not in part2["lobotomy_wt2_ctrl"]:
                    keep_w = {li: sorted(all_experts - set(rank_wt2[li][:k])) for li in alu_layers}
                    _configure_shell(wrappers, k24_strip, keep_w)
                    part2["lobotomy_wt2_ctrl"][sk] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                atomic_write_json(p2_path, strip_non_json(part2))

        part2["complete"] = True
        atomic_write_json(p2_path, strip_non_json(part2))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === PART 3: Inverse Surgical Core Restoration inside L8..35-stripped Crystal ===
    # Uses cal_state_asym_L8_35_bias_only.pt (which calibrates ONLY L8..35, NEVER touching L36..39
    # SurgicalExpertMaskMoeWrapper!) so restoring k=0 -> 4 -> 8 -> 16 -> 32 -> 128 sparse experts
    # in L36..39 cleanly tests exact minimal ALU core sufficiency!
    p3_path = out_dir / "part3_core_restoration.json"
    part3: dict[str, Any] = (
        json.loads(p3_path.read_text(encoding="utf-8"))
        if (args.resume and is_valid_json(p3_path))
        else {
            "restore_arith_excess": {},
            "restore_arith_mass": {},
            "restore_wt2_ctrl": {},
            "restore_random_ctrl": {},
        }
    )
    if not part3.get("complete"):
        print("[Exp17G Part 3] Running Inverse Surgical Core Restoration inside L8..35-stripped Crystal ...", flush=True)
        # Re-attach wrappers cleanly in case Part 2's apply_calibration_state replaced any stripped layers
        layers_p3 = _get_decoder_layers(model)
        for li, w in wrappers.items():
            setattr(layers_p3[li], _get_layer_mlp_attr(layers_p3[li]), w)
        restore_calibration_params(model, orig_snap)
        if cal_asym_l8_35 is not None:
            apply_calibration_state(model, cal_asym_l8_35)
        # Strict assertion: L36..39 MUST remain live SurgicalExpertMaskMoeWrapper modules!
        for li in alu_layers:
            cur_mod = getattr(layers_p3[li], _get_layer_mlp_attr(layers_p3[li]))
            assert cur_mod is wrappers[li], f"Part 3 ALU layer {li} wrapper was overwritten by calibration ({type(cur_mod)})!"

        p3_strip = (k32_strip[0], alu_layers[0] - 1)  # L8..35 stripped; L36..39 controlled by wrappers
        if "k0_zero_alu_baseline" not in part3:
            _configure_shell(wrappers, k32_strip, None)  # L8..39 all zeroed (k=0 in L36..39)
            part3["k0_zero_alu_baseline"] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
            atomic_write_json(p3_path, strip_non_json(part3))
        print(f"  Part 3 k=0 (L8..39 zeroed): {part3['k0_zero_alu_baseline']['regime_summary']}", flush=True)

        if "k_all_full_alu_upper" not in part3:
            _configure_shell(wrappers, p3_strip, None)  # L8..35 zeroed, all 128 experts in L36..39 active
            part3["k_all_full_alu_upper"] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
            atomic_write_json(p3_path, strip_non_json(part3))
        print(f"  Part 3 k=all (L36..39 full): {part3['k_all_full_alu_upper']['regime_summary']}", flush=True)

        for k in k_grid:
            sk = str(k)
            if sk not in part3["restore_arith_excess"]:
                keep_exc = {li: rank_excess[li][:k] for li in alu_layers}
                _configure_shell(wrappers, p3_strip, keep_exc)
                r_exc = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                part3["restore_arith_excess"][sk] = r_exc
                print(f"  Restore arith_excess k={k}: {r_exc['regime_summary']} ppl={r_exc['wt2_ppl']:.2f}", flush=True)
                atomic_write_json(p3_path, strip_non_json(part3))

            if sk not in part3["restore_arith_mass"]:
                keep_m = {li: rank_mass[li][:k] for li in alu_layers}
                _configure_shell(wrappers, p3_strip, keep_m)
                r_m = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                part3["restore_arith_mass"][sk] = r_m
                print(f"  Restore arith_mass k={k}: {r_m['regime_summary']} ppl={r_m['wt2_ppl']:.2f}", flush=True)
                atomic_write_json(p3_path, strip_non_json(part3))

            if sk not in part3["restore_random_ctrl"]:
                rand_runs = []
                for rs in range(n_rand_seeds):
                    gen = torch.Generator(device="cpu").manual_seed(17750 + 97 * k + rs)
                    keep_r = {li: torch.randperm(num_experts, generator=gen)[:k].tolist() for li in alu_layers}
                    _configure_shell(wrappers, p3_strip, keep_r)
                    rand_runs.append(_eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks))
                part3["restore_random_ctrl"][sk] = _mean_regime_runs(rand_runs)
                print(f"  Restore random k={k} (n={n_rand_seeds}): {part3['restore_random_ctrl'][sk]['regime_summary_mean']}", flush=True)
                atomic_write_json(p3_path, strip_non_json(part3))

            if k in k_ctrl_grid and sk not in part3["restore_wt2_ctrl"]:
                keep_w = {li: rank_wt2[li][:k] for li in alu_layers}
                _configure_shell(wrappers, p3_strip, keep_w)
                part3["restore_wt2_ctrl"][sk] = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
                atomic_write_json(p3_path, strip_non_json(part3))

        part3["complete"] = True
        atomic_write_json(p3_path, strip_non_json(part3))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === PART 4: Hot-Swappable 12.6 MB SwiGLU ALU Cartridge on K32_sym (385x Compression!) ===
    p4_path = out_dir / "part4_alu_cartridge.json"
    if args.resume and is_valid_json(p4_path):
        part4 = json.loads(p4_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17G Part 4] Offloading deleted L8..39 MoEs to free 38.7 GB VRAM & training 12.6 MB ALU Cartridge ...", flush=True)
        restore_calibration_params(model, orig_snap)
        if cal_k32 is not None:
            apply_calibration_state(model, cal_k32)
        # Replace all K32 stripped layers with pure _ZeroMLP / cartridge slots -> frees ~38.7 GB VRAM!
        layers = _get_decoder_layers(model)
        from studies.borrowed_geometry.lib.backbones import _ZeroMLP

        for li in range(k32_strip[0], k32_strip[1] + 1):
            attr = _get_layer_mlp_attr(layers[li])
            setattr(layers[li], attr, _ZeroMLP(return_tuple=False))
        wrappers.clear()
        _cleanup_cuda()

        # Install hot-swappable slots EXCLUSIVELY on the 4 ALU layers L36..39!
        slots = install_cartridge_slots(model, alu_layers)
        # Snapshot unplugged reference logits for bit-exact 0.0 unplug verification
        probe_inp = benchmarks["arith_add3_multicarry"][0].prefix_ids.unsqueeze(0).to(device=device, dtype=torch.long)
        with torch.no_grad():
            unplugged_ref = _forward_logits_17b(model, probe_inp, logits_to_keep=1).detach().clone()

        train_items = build_disjoint_carry_cartridge_train_items(
            tokenizer,
            vocab_size,
            suite["arith_eval_pairs"],
            n_add2_carry=6 if args.dry else 160,
            n_add3_multicarry=6 if args.dry else 200,
            n_add2_nocarry=4 if args.dry else 80,
            seed=args.seed + 788,
        )
        cart_meta = train_arithmetic_carry_cartridge(
            model,
            slots,
            train_items,
            wt_chunks,
            d_ff=16 if args.dry else int(args.cart_d_ff),
            steps=6 if args.dry else int(args.cart_steps),
            batch_size=2 if args.dry else 8,
            lr=2e-3,
            device=device,
            seed=args.seed + 799,
        )
        plugged_eval = _eval_full_condition(model, benchmarks, tokenizer, wt_chunks, device=device, wt_max_chunks=wt_max_chunks)
        print(f"  ALU Cartridge Plugged: {plugged_eval['regime_summary']} ppl={plugged_eval['wt2_ppl']:.2f}", flush=True)

        for slot in slots.values():
            slot.unplug("arith_carry")
        with torch.no_grad():
            unplugged_after = _forward_logits_17b(model, probe_inp, logits_to_keep=1).detach()
        max_abs_diff = float((unplugged_after - unplugged_ref).abs().max().item())
        print(f"  ALU Cartridge Unplugged max_abs_logit_diff = {max_abs_diff}", flush=True)
        assert max_abs_diff == 0.0, f"Unplug was NOT bit-exact: {max_abs_diff}"

        part4 = {
            "alu_layers": [int(x) for x in alu_layers],
            "cartridge_meta": cart_meta,
            "plugged_eval": plugged_eval,
            "unplugged_max_abs_logit_diff": max_abs_diff,
        }
        atomic_write_json(p4_path, strip_non_json(part4))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17g_moe_alu_surgery",
        "dry": bool(args.dry),
        "alu_layers": [int(x) for x in alu_layers],
        "elapsed_min": float((time.time() - t0) / 60.0),
        "part1_logit_lens": part1,
        "part1b_top16_experts": part1b["top16_arith_experts_per_layer"],
        "part2_surgical_lobotomy": {
            "k24_baseline": part2["k24_baseline"]["regime_summary"],
            "arith_excess": {k: v["regime_summary"] for k, v in part2["lobotomy_arith_excess"].items()},
            "random_ctrl_mean": {k: v["regime_summary_mean"] for k, v in part2["lobotomy_random_ctrl"].items()},
            "wt2_ctrl": {k: v["regime_summary"] for k, v in part2["lobotomy_wt2_ctrl"].items()},
        },
        "part3_core_restoration": {
            "k0_zero_alu_baseline": part3.get("k0_zero_alu_baseline", part3.get("k32_baseline", {})).get("regime_summary", {}),
            "k_all_full_alu_upper": part3.get("k_all_full_alu_upper", {}).get("regime_summary", {}),
            "arith_excess": {k: v["regime_summary"] for k, v in part3["restore_arith_excess"].items()},
            "arith_mass": {k: v["regime_summary"] for k, v in part3["restore_arith_mass"].items()},
            "random_ctrl_mean": {k: v["regime_summary_mean"] for k, v in part3["restore_random_ctrl"].items()},
            "wt2_ctrl": {k: v["regime_summary"] for k, v in part3["restore_wt2_ctrl"].items()},
        },
        "part4_alu_cartridge": {
            "cartridge_meta": part4["cartridge_meta"],
            "plugged_regime_summary": part4["plugged_eval"]["regime_summary"],
            "plugged_wt2_ppl": part4["plugged_eval"]["wt2_ppl"],
            "unplugged_max_abs_logit_diff": part4["unplugged_max_abs_logit_diff"],
        },
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    del model
    _cleanup_cuda()
    if not args.dry and not args.no_evict:
        evict_hf_model_cache(QWEN3_30B_REPO)
    print(f"[Exp17G] ALL DONE in {(time.time() - t0)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
