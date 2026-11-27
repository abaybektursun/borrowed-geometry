"""KEYGRAFT v4 Verification Suite — EXP-3 (Within-Pair N_fit Scaling & Nullspace Leak + EXP-4c Dark-Mem)
and EXP-4 (Write-Space E1.4 Rescue, Unconfounded Mid-Window E1.3, & Copy-Scissors Late Sweep).

Strictly sequential single-model VRAM residency:
  Pass 0: Load BOTH tokenizers + PopQA Wave-1 fixed-template filtered dataset.
  Pass 1: Load Donor A -> screen T0 + capture CPU fp32 h_out tensors -> free Donor A completely.
  Pass 2: Load Recipient B -> screen T0 + capture CPU fp32 h_out tensors -> run EXP-3 (+ EXP-4c)
          and (for dense recipients) EXP-4a, EXP-4b, EXP-4d -> free Recipient B.

All residual, Procrustes (fp64 SVD), energy-matching, teacher-forced ΔLogP, and CV logistic math
runs strictly in fp32/fp64. Saves strict-JSON summaries, compressed NPZ per-fact arrays, and
strict '\\n'-only JSONL decoded samples (including EVERY failed fact for EXP-4a).

Usage:
  # CPU synthetic dense & MoE verification:
  python3 -m studies.keygraft.run_v4_exp34 --dryrun-synthetic --out-dir /tmp/test_v4_exp34_dense
  python3 -m studies.keygraft.run_v4_exp34 --dryrun-synthetic --synthetic-moe --out-dir /tmp/test_v4_exp34_moe

  # Real GPU runs (OLMoE / Qwen2.5 / Qwen3):
  python3 -m studies.keygraft.run_v4_exp34 \\
      --donor NousResearch/Meta-Llama-3.1-8B \\
      --recipient Qwen/Qwen2.5-7B \\
      --l-a 8 --l-b 8 \\
      --out-dir results/keygraft/v4_exp34/llama31_qwen25
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import chi2

from studies.keygraft.lib.align import (
    ProcrustesMap,
    compute_out_of_span_energy,
    fit_pca_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    map_key,
)
from studies.keygraft.lib.attrib import compute_donor_jlens_attrib
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.data import (
    AnswerTokenizationError,
    FactRecord,
    assert_zero_subject_overlap,
    build_candidate_pool_by_relation,
    build_relation_candidate_pool,
    build_swap_pairs,
    compute_teacher_forced_answer_ids,
    filter_facts_for_tokenizers,
    grade_answer_batch,
    grade_top1_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    summarize_dataset,
    tag_answer_seen_in_fit,
)
from studies.keygraft.lib.hooks import (
    RecipientAnatomyCaptureHook,
    ResidualCaptureHook,
    ResidualKeySwapHook,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import (
    auroc_score,
    delong_roc_test,
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.keygraft.lib.v4_utils import (
    V4RecipientRestoreHook,
    configure_blas_threads,
    exact_permutation_diff_p,
    grade_all_clean_modes,
    resolve_linalg_device,
)
from studies.keygraft.run_phase0 import (
    MAX_NEW_TOKENS_SPEC,
    _sanitize_for_strict_json,
    build_synthetic_tokenizer,
    free_model_vram,
    load_hf_causal_lm,
    load_hf_tokenizer,
    resolve_device,
)

configure_blas_threads(8)
from studies.keygraft.run_phase1 import (
    E14_Q2PI_SEED,
    _build_design_matrix,
    _build_strata_cluster_lists,
    _fit_logistic_l2,
    _make_stratified_folds,
    _oof_logistic_with_folds,
    compute_centered_cosine,
    compute_wao,
)

# Exact Karkada et al. (arXiv:2602.15029) Spectral-Symmetry taxonomy matching analyze.py
SPECTRAL_S1_RELATIONS: frozenset[str] = frozenset(
    {
        "capital",
        "capital of",
        "country",
        "place of birth",
        "color",
        "sport",
        "religion",
        "occupation",
        "genre",
    }
)
SPECTRAL_S2_RELATIONS: frozenset[str] = frozenset(
    {
        "author",
        "director",
        "composer",
        "producer",
        "screenwriter",
        "father",
        "mother",
    }
)
CLEAN_MODES: tuple[str, ...] = ("raw", "clean_no_cd", "clean_no_bcd", "obj_only")


def spectral_class(relation: str) -> str:
    if relation in SPECTRAL_S1_RELATIONS:
        return "S1"
    if relation in SPECTRAL_S2_RELATIONS:
        return "S2"
    return "OTHER"


def _str_to_bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def _parse_int_csv(raw: str | None) -> list[int]:
    if raw is None or not str(raw).strip():
        return []
    return [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]


# ---------------------------------------------------------------------------
# Dataset Loading, Deterministic Nested Stratification, & Model Config Peeking
# ---------------------------------------------------------------------------


def load_popqa_filtered(
    tok_A: Any,
    tok_B: Any,
    *,
    dryrun_synthetic: bool = False,
    max_per_relation: int | None = None,
    max_facts: int | None = None,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Load Wave-1 fixed-template PopQA-16-Cloze (or offline synthetic fixture) and filter for both tokenizers."""
    if dryrun_synthetic:
        n_per_rel = 20 if max_per_relation is None else max(20, int(max_per_relation))
        raw_facts = make_synthetic_popqa_fixture(n_per_relation=n_per_rel)
    else:
        raw_facts = load_popqa_16_cloze(max_per_relation=max_per_relation, drop_surface_leakage=True)

    facts, drop_report = filter_facts_for_tokenizers(
        raw_facts,
        {"donor": tok_A, "recipient": tok_B},
        templates=("T0", "T1", "T2", "T3"),
        drop_surface_leakage=True,
        check_answer_prefix_invariance=True,
    )
    if max_facts is not None and len(facts) > int(max_facts):
        facts = stratified_nested_permutation(facts, seed="keygraft_v4_exp34_max_facts")[: int(max_facts)]
    assert_zero_subject_overlap(facts)
    tag_answer_seen_in_fit(facts)
    return facts, drop_report


def stratified_nested_permutation(
    facts: Sequence[FactRecord],
    *,
    seed: str,
) -> list[FactRecord]:
    """Proportional relation-stratified deterministic permutation so every prefix [:N] preserves relation mix."""
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation].append(f)

    scored: list[tuple[float, str, FactRecord]] = []
    for rel in sorted(by_rel.keys()):
        grp = sorted(
            by_rel[rel],
            key=lambda x: hashlib.sha256(f"{seed}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
        )
        m = len(grp)
        for j, f in enumerate(grp):
            tie = hashlib.sha256(f"{seed}|tie|{f.fact_id}".encode("utf-8")).hexdigest()
            scored.append(((j + 0.5) / float(m), tie, f))

    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored]


def stratified_cap_pairs(
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    max_pairs: int,
    *,
    seed: str,
    balance_type: bool = False,
) -> list[tuple[FactRecord, FactRecord]]:
    """Deterministically subsample swap pairs preserving balanced relation (and optionally Type-I/II) coverage."""
    if len(pairs) <= max_pairs:
        return list(pairs)

    def _order_by_rel(sub: Sequence[tuple[FactRecord, FactRecord]], tag: str) -> list[tuple[FactRecord, FactRecord]]:
        by_rel: dict[str, list[tuple[FactRecord, FactRecord]]] = defaultdict(list)
        for p in sub:
            by_rel[p[1].relation].append(p)
        scored: list[tuple[float, str, tuple[FactRecord, FactRecord]]] = []
        for rel in sorted(by_rel.keys()):
            grp = sorted(
                by_rel[rel],
                key=lambda x: hashlib.sha256(
                    f"{tag}|{rel}|{x[0].fact_id}|{x[1].fact_id}".encode("utf-8")
                ).hexdigest(),
            )
            m = len(grp)
            for j, p in enumerate(grp):
                tie = hashlib.sha256(f"{tag}|tie|{p[0].fact_id}|{p[1].fact_id}".encode("utf-8")).hexdigest()
                scored.append(((j + 0.5) / float(m), tie, p))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [t[2] for t in scored]

    if not balance_type:
        return _order_by_rel(pairs, seed)[:max_pairs]

    t1 = _order_by_rel([p for p in pairs if p[1].relation_type == "Type-I"], f"{seed}_t1")
    t2 = _order_by_rel([p for p in pairs if p[1].relation_type == "Type-II"], f"{seed}_t2")
    half = max_pairs // 2
    n1 = min(len(t1), half)
    n2 = min(len(t2), max_pairs - n1)
    if n1 + n2 < max_pairs:
        rem = max_pairs - (n1 + n2)
        if len(t1) > n1:
            add1 = min(len(t1) - n1, rem)
            n1 += add1
            rem -= add1
        if len(t2) > n2 and rem > 0:
            n2 += min(len(t2) - n2, rem)
    return t1[:n1] + t2[:n2]


def select_balanced_dark_mem(
    dark_facts: Sequence[FactRecord],
    max_dark: int,
    *,
    seed: str = "keygraft_v4_exp34_dark",
) -> list[FactRecord]:
    """Select up to `max_dark` TEST_DARK_MEM facts balanced across S1 & S2 and stratified by relation."""
    s1 = stratified_nested_permutation(
        [f for f in dark_facts if spectral_class(f.relation) == "S1"], seed=f"{seed}_s1"
    )
    s2 = stratified_nested_permutation(
        [f for f in dark_facts if spectral_class(f.relation) == "S2"], seed=f"{seed}_s2"
    )
    if len(s1) + len(s2) <= max_dark:
        return s1 + s2
    half = max_dark // 2
    n1 = min(len(s1), half)
    n2 = min(len(s2), max_dark - n1)
    if n1 + n2 < max_dark:
        rem = max_dark - (n1 + n2)
        if len(s1) > n1:
            add1 = min(len(s1) - n1, rem)
            n1 += add1
            rem -= add1
        if len(s2) > n2 and rem > 0:
            n2 += min(len(s2) - n2, rem)
    return s1[:n1] + s2[:n2]


def peek_recipient_config(
    recipient_name: str,
    *,
    dryrun_synthetic: bool,
    synthetic_moe: bool,
) -> tuple[int, bool]:
    """Read (L_B, is_moe_hint) without loading recipient weights (1 KB HF config JSON)."""
    if dryrun_synthetic:
        return 6, bool(synthetic_moe)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(recipient_name)
    n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 28)))
    mtype = str(getattr(cfg, "model_type", "")).lower()
    n_exp = getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None)
    is_moe = bool(("moe" in mtype) or (n_exp is not None and int(n_exp) > 1))
    return n_layers, is_moe


def auto_choose_scissors_layers(n_layers_B: int) -> list[int]:
    """Auto-choose recipient layers from 50%..L_B-1 with fine late copy-window resolution."""
    if n_layers_B <= 8:
        return list(range(max(1, n_layers_B // 2), n_layers_B))
    fracs = (0.50, 0.60, 0.70, 0.78, 0.85, 0.90, 0.94, 0.97)
    cand = {max(1, min(n_layers_B - 1, int(round(f * n_layers_B)))) for f in fracs}
    cand.add(n_layers_B - 2)
    cand.add(n_layers_B - 1)
    return sorted(cand)


def map_donor_layer(l_b: int, L_A: int, L_B: int) -> int:
    return max(1, min(L_A - 1, int(round(float(l_b) * float(L_A) / float(L_B)))))


# ---------------------------------------------------------------------------
# Lean Batched h_out Capture & Teacher-Forced + Multi-Mode Swap Evaluation
# ---------------------------------------------------------------------------


def _model_accepts_use_cache(model: nn.Module) -> bool:
    cached = getattr(model, "_kg_accepts_use_cache", None)
    if cached is not None:
        return bool(cached)
    sig = inspect.signature(model.forward)
    accepts = ("use_cache" in sig.parameters) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    setattr(model, "_kg_accepts_use_cache", accepts)
    return accepts


def _forward_no_cache(model: nn.Module, input_ids: torch.Tensor) -> Any:
    """Invoke model forward with use_cache=False only when supported (never masking hook TypeErrors)."""
    if _model_accepts_use_cache(model):
        return model(input_ids=input_ids, use_cache=False)
    return model(input_ids)


@torch.no_grad()
def capture_hout_batched(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    *,
    template: str = "T0",
    batch_size: int = 32,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Capture fp32 h_out at both t_subj and t_ans across `layers` in ONE batched pass (CPU arrays)."""
    adapter = inspect_model(model, warn_on_post_norm=False)
    d_model = adapter.d_model
    n_facts = len(facts)
    layer_list = sorted({int(l) for l in layers})

    prompt_ids_list: list[list[int]] = []
    subj_pos_arr = np.empty(n_facts, dtype=np.int32)
    ans_pos_arr = np.empty(n_facts, dtype=np.int32)
    by_len: dict[int, list[int]] = defaultdict(list)

    for i, fact in enumerate(facts):
        prompt, span = fact.get_prompt_and_span(template)
        p_subj = locate_subject_last_token(tokenizer, prompt, fact.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        subj_pos_arr[i] = p_subj
        ans_pos_arr[i] = len(ids) - 1
        by_len[len(ids)].append(i)

    h_subj: dict[int, np.ndarray] = {l: np.empty((n_facts, d_model), dtype=np.float32) for l in layer_list}
    h_ans: dict[int, np.ndarray] = {l: np.empty((n_facts, d_model), dtype=np.float32) for l in layer_list}

    was_training = model.training
    model.eval()
    try:
        with ResidualCaptureHook(adapter, layers=layer_list, site="layer_output", to_cpu=True) as cap_out:
            for slen, indices in by_len.items():
                for start in range(0, len(indices), batch_size):
                    chunk = indices[start : start + batch_size]
                    inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                    p_sub_t = torch.tensor([int(subj_pos_arr[i]) for i in chunk], dtype=torch.long, device=device)
                    p_pair = torch.stack([p_sub_t, torch.full_like(p_sub_t, slen - 1)], dim=1)
                    cap_out.clear()
                    cap_out.set_positions(p_pair)
                    _forward_no_cache(model, inp)
                    idx_np = np.asarray(chunk, dtype=np.int64)
                    for l in layer_list:
                        pair_arr = cap_out.captured[l].numpy()
                        h_subj[l][idx_np] = pair_arr[:, 0, :]
                        h_ans[l][idx_np] = pair_arr[:, 1, :]
    finally:
        if was_training:
            model.train()

    out: dict[str, np.ndarray] = {"subj_pos": subj_pos_arr, "ans_pos": ans_pos_arr}
    for l in layer_list:
        out[f"h_out_subj_L{l}"] = h_subj[l]
        out[f"h_out_ans_L{l}"] = h_ans[l]
    return out


def _safe_prompt_and_answer_ids(
    tokenizer: Any,
    prompt: str,
    answer: str,
) -> tuple[list[int], list[int]]:
    try:
        return compute_teacher_forced_answer_ids(tokenizer, prompt, answer, add_special_tokens=True)
    except AnswerTokenizationError:
        p_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        a_ids = list(tokenizer(f" {answer.strip()}", add_special_tokens=False)["input_ids"])
        if not a_ids:
            a_ids = list(tokenizer(answer.strip(), add_special_tokens=False)["input_ids"])
        return p_ids, a_ids


@torch.no_grad()
def compute_base_pair_logps(
    recipient: nn.Module,
    tokenizer_B: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    *,
    template: str = "T0",
    batch_size: int = 32,
    device: torch.device,
) -> dict[str, Any]:
    """Precompute unswapped base teacher-forced logp(target.obj | host.prompt) and tokenized buffers."""
    n = len(pairs)
    host_prompts: list[str] = []
    host_ids: list[list[int]] = []
    ans_ids: list[list[int]] = []
    host_p_subj: list[int] = []
    by_pa_len: dict[tuple[int, int], list[int]] = defaultdict(list)

    for i, (host_f, target_f) in enumerate(pairs):
        prompt, span = host_f.get_prompt_and_span(template)
        p_ids, a_ids = _safe_prompt_and_answer_ids(tokenizer_B, prompt, target_f.obj)
        p_subj = locate_subject_last_token(tokenizer_B, prompt, host_f.subj, char_span=span)
        host_prompts.append(prompt)
        host_ids.append(p_ids)
        ans_ids.append(a_ids)
        host_p_subj.append(p_subj)
        by_pa_len[(len(p_ids), len(a_ids))].append(i)

    base_logp_sum = np.zeros(n, dtype=np.float32)
    base_logp_norm = np.zeros(n, dtype=np.float32)

    was_training = recipient.training
    recipient.eval()
    try:
        for (p_len, a_len), idxs in by_pa_len.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                seqs = [host_ids[i] + ans_ids[i] for i in chunk]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                out = _forward_no_cache(recipient, inp)
                logits = out.logits if hasattr(out, "logits") else out[0]
                pred_logits = logits[:, p_len - 1 : p_len + a_len - 1, :].float()
                lp = F.log_softmax(pred_logits, dim=-1)
                targets = inp[:, p_len : p_len + a_len]
                tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                sums = tok_lp.sum(dim=-1).cpu().numpy()
                for bi, pi in enumerate(chunk):
                    s_val = float(sums[bi])
                    base_logp_sum[pi] = s_val
                    base_logp_norm[pi] = s_val / float(max(1, a_len))
    finally:
        if was_training:
            recipient.train()

    return {
        "host_prompts": host_prompts,
        "host_ids": host_ids,
        "ans_ids": ans_ids,
        "host_p_subj": host_p_subj,
        "base_logp_sum": base_logp_sum,
        "base_logp_norm": base_logp_norm,
    }


def _summarize_binary_and_dlogp(
    y_by_mode: Mapping[str, np.ndarray],
    y_top1: np.ndarray,
    dlogp_norm: np.ndarray,
    dlogp_sum: np.ndarray,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
) -> dict[str, Any]:
    """Summarize all 4 clean modes, Acc_top1, and ΔLogP overall + stratified by Type-I/II, S1/S2, seen/unseen."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0}
        return {
            "n": cnt,
            **{f"acc_{m}": float(y_by_mode[m][mask].mean()) for m in CLEAN_MODES},
            "acc_top1": float(y_top1[mask].mean()),
            "dlogp_norm_mean": float(dlogp_norm[mask].mean()),
            "dlogp_norm_median": float(np.median(dlogp_norm[mask])),
            "dlogp_sum_mean": float(dlogp_sum[mask].mean()),
        }

    all_mask = np.ones(n, dtype=bool)
    type1_mask = np.array([p[1].relation_type == "Type-I" for p in pairs], dtype=bool)
    type2_mask = np.array([p[1].relation_type == "Type-II" for p in pairs], dtype=bool)
    s1_mask = np.array([spectral_class(p[1].relation) == "S1" for p in pairs], dtype=bool)
    s2_mask = np.array([spectral_class(p[1].relation) == "S2" for p in pairs], dtype=bool)
    unseen_mask = np.array([not p[1].ans_seen_in_fit for p in pairs], dtype=bool)
    seen_mask = ~unseen_mask

    return {
        **_slice_stats(all_mask),
        "by_type": {"Type-I": _slice_stats(type1_mask), "Type-II": _slice_stats(type2_mask)},
        "by_spectral": {"S1": _slice_stats(s1_mask), "S2": _slice_stats(s2_mask)},
        "by_ans_seen": {"unseen_in_fit": _slice_stats(unseen_mask), "seen_in_fit": _slice_stats(seen_mask)},
    }


@torch.no_grad()
def evaluate_swap_with_dlogp_and_clean(
    recipient: nn.Module,
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    base_buf: Mapping[str, Any],
    z_hat_all: torch.Tensor,
    layer_B: int,
    *,
    condition_name: str,
    max_new_tokens: int = MAX_NEW_TOKENS_SPEC,
    batch_size: int = 32,
    device: torch.device,
    swap_at_ans_pos: bool = False,
) -> dict[str, Any]:
    """Evaluate a residual key-swap arm returning all 4 clean modes, Acc_top1, teacher-forced ΔLogP, and samples."""
    n = len(pairs)
    host_prompts: list[str] = base_buf["host_prompts"]
    host_ids: list[list[int]] = base_buf["host_ids"]
    ans_ids: list[list[int]] = base_buf["ans_ids"]
    host_p_subj: list[int] = base_buf["host_p_subj"]
    base_lp_norm: np.ndarray = base_buf["base_logp_norm"]
    base_lp_sum: np.ndarray = base_buf["base_logp_sum"]

    if n == 0:
        empty_i8 = np.zeros(0, dtype=np.int8)
        empty_f32 = np.zeros(0, dtype=np.float32)
        return {
            "condition": condition_name,
            "summary": {"n": 0},
            "y_by_mode": {m: empty_i8 for m in CLEAN_MODES},
            "y_top1": empty_i8,
            "dlogp_norm": empty_f32,
            "dlogp_sum": empty_f32,
            "samples": [],
        }

    swap_positions = [(len(host_ids[i]) - 1) if swap_at_ans_pos else host_p_subj[i] for i in range(n)]

    by_p_len: dict[int, list[int]] = defaultdict(list)
    by_pa_len: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in range(n):
        by_p_len[len(host_ids[i])].append(i)
        by_pa_len[(len(host_ids[i]), len(ans_ids[i]))].append(i)

    y_by_mode: dict[str, np.ndarray] = {m: np.zeros(n, dtype=np.int8) for m in CLEAN_MODES}
    y_top1 = np.zeros(n, dtype=np.int8)
    dlogp_norm = np.zeros(n, dtype=np.float32)
    dlogp_sum = np.zeros(n, dtype=np.float32)
    gen_texts: list[str] = [""] * n

    was_training = recipient.training
    recipient.eval()
    try:
        # 1. Greedy decode (8 tokens) in equal-length micro-batches
        for _slen, indices in by_p_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                cur = torch.tensor([host_ids[i] for i in chunk], dtype=torch.long, device=device)
                pos_t = torch.tensor([swap_positions[i] for i in chunk], dtype=torch.long, device=device)
                z_batch = z_hat_all[chunk].to(device=device, dtype=torch.float32)

                gen_cols: list[torch.Tensor] = []
                first_ids: list[int] = []
                with ResidualKeySwapHook(
                    adapter_B,
                    layer_idx=layer_B,
                    z_hat_B=z_batch,
                    positions=pos_t,
                    site="layer_output",
                    kv_cache_safe=False,
                ):
                    for step in range(max_new_tokens):
                        out = _forward_no_cache(recipient, cur)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                        next_tok = logits[:, -1, :].float().argmax(dim=-1)
                        if step == 0:
                            first_ids = [int(x) for x in next_tok.cpu().tolist()]
                        gen_cols.append(next_tok)
                        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)

                gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
                for bi, pi in enumerate(chunk):
                    target_f = pairs[pi][1]
                    gtxt = tokenizer_B.decode([int(t) for t in gen_mat[bi]], skip_special_tokens=True)
                    gen_texts[pi] = gtxt
                    grades = grade_all_clean_modes(gtxt, target_f.obj, target_f.possible_answers)
                    for m in CLEAN_MODES:
                        y_by_mode[m][pi] = 1 if grades[m] else 0
                    y_top1[pi] = (
                        1
                        if grade_top1_match(tokenizer_B, first_ids[bi], host_prompts[pi], target_f.possible_answers)
                        else 0
                    )

        # 2. Exact teacher-forced ΔLogP in equal-(P, A) micro-batches
        for (p_len, a_len), indices in by_pa_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                seqs = [host_ids[i] + ans_ids[i] for i in chunk]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                pos_t = torch.tensor([swap_positions[i] for i in chunk], dtype=torch.long, device=device)
                z_batch = z_hat_all[chunk].to(device=device, dtype=torch.float32)

                with ResidualKeySwapHook(
                    adapter_B,
                    layer_idx=layer_B,
                    z_hat_B=z_batch,
                    positions=pos_t,
                    site="layer_output",
                    kv_cache_safe=False,
                ):
                    out = _forward_no_cache(recipient, inp)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    pred_logits = logits[:, p_len - 1 : p_len + a_len - 1, :].float()
                    lp = F.log_softmax(pred_logits, dim=-1)
                    targets = inp[:, p_len : p_len + a_len]
                    tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    sums = tok_lp.sum(dim=-1).cpu().numpy()

                for bi, pi in enumerate(chunk):
                    s_val = float(sums[bi])
                    n_val = s_val / float(max(1, a_len))
                    dlogp_sum[pi] = s_val - float(base_lp_sum[pi])
                    dlogp_norm[pi] = n_val - float(base_lp_norm[pi])
    finally:
        if was_training:
            recipient.train()

    samples: list[dict[str, Any]] = []
    for pi, (host_f, target_f) in enumerate(pairs):
        samples.append(
            {
                "condition": condition_name,
                "layer_B": int(layer_B),
                "position": "ans_pos" if swap_at_ans_pos else "last_subj",
                "host_fact_id": host_f.fact_id,
                "target_fact_id": target_f.fact_id,
                "relation": target_f.relation,
                "relation_type": target_f.relation_type,
                "spectral_class": spectral_class(target_f.relation),
                "ans_seen_in_fit": bool(target_f.ans_seen_in_fit),
                "host_subj": host_f.subj,
                "target_subj": target_f.subj,
                "gold_obj": target_f.obj,
                "generated_text": gen_texts[pi],
                "acc_raw": bool(y_by_mode["raw"][pi]),
                "acc_clean_no_cd": bool(y_by_mode["clean_no_cd"][pi]),
                "acc_clean_no_bcd": bool(y_by_mode["clean_no_bcd"][pi]),
                "acc_obj_only": bool(y_by_mode["obj_only"][pi]),
                "acc_top1": bool(y_top1[pi]),
                "dlogp_norm": float(dlogp_norm[pi]),
                "dlogp_sum": float(dlogp_sum[pi]),
            }
        )

    summary = _summarize_binary_and_dlogp(y_by_mode, y_top1, dlogp_norm, dlogp_sum, pairs)
    return {
        "condition": condition_name,
        "summary": summary,
        "y_by_mode": y_by_mode,
        "y_top1": y_top1,
        "dlogp_norm": dlogp_norm,
        "dlogp_sum": dlogp_sum,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# EXP-3: Controlled Within-Pair N_fit Scaling, Lemma 1 Nullspace Leak, & EXP-4c Dark-Mem
# ---------------------------------------------------------------------------


def fit_band_procrustes_map(
    Z_A_fit: np.ndarray,
    Z_B_fit: np.ndarray,
    k_start: int,
    k_end: int,
    *,
    device: str | torch.device | None = None,
) -> tuple[ProcrustesMap | None, dict[str, Any]]:
    """Construct exact fp64 Procrustes projection onto singular modes [k_start : k_end] (0-indexed)."""
    if k_end <= k_start:
        return None, {
            "applicable": False,
            "reason": f"band_empty_k_end_{k_end}_le_k_start_{k_start}",
            "k_start": int(k_start),
            "k_end": int(k_end),
            "band_rank": 0,
        }
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        za64 = torch.as_tensor(Z_A_fit, dtype=torch.float64, device=linalg_dev)
        zb64 = torch.as_tensor(Z_B_fit, dtype=torch.float64, device=linalg_dev)
        n, d_a = int(za64.shape[0]), int(za64.shape[1])
        d_b = int(zb64.shape[1])
        mu_a64 = za64.mean(dim=0)
        mu_b64 = zb64.mean(dim=0)
        za_c64 = za64 - mu_a64
        zb_c64 = zb64 - mu_b64
        norm_a = float(torch.linalg.norm(za_c64).item())
        norm_b = float(torch.linalg.norm(zb_c64).item())

        cross_cov64 = zb_c64.transpose(0, 1) @ za_c64
        u64, s64, vh64 = torch.linalg.svd(cross_cov64, full_matrices=False)
        hi = min(int(k_end), int(s64.shape[0]))
        if hi <= k_start:
            return None, {
                "applicable": False,
                "reason": f"svd_rank_{hi}_le_k_start_{k_start}",
                "k_start": int(k_start),
                "k_end": int(hi),
                "band_rank": 0,
            }
        R_band64 = u64[:, k_start:hi] @ vh64[k_start:hi, :]
        push_proj64 = za_c64 @ R_band64.transpose(0, 1)
        pull_proj64 = zb_c64 @ R_band64
        push_norm = float(torch.linalg.norm(push_proj64).item())
        pull_norm = float(torch.linalg.norm(pull_proj64).item())
        s_pk = norm_b / max(norm_a, 1e-12)
        s_push = norm_b / max(push_norm, 1e-12)
        s_pull = norm_a / max(pull_norm, 1e-12)
        sv_band_energy_frac = float(
            ((s64[k_start:hi] ** 2).sum() / (s64 ** 2).sum().clamp_min(1e-30)).item()
        )
        var_a_band_frac = float((push_norm ** 2) / max(norm_a ** 2, 1e-30))

        pm = ProcrustesMap(
            R=R_band64.detach().cpu().to(torch.float32).contiguous(),
            mu_A=mu_a64.detach().cpu().to(torch.float32).contiguous(),
            mu_B=mu_b64.detach().cpu().to(torch.float32).contiguous(),
            s_pk=float(s_pk),
            s_pull=float(s_pull),
            s_push=float(s_push),
            d_A=d_a,
            d_B=d_b,
            n_train=n,
            rank=int(hi - k_start),
            kind="band_procrustes",
            metadata={
                "k_start": int(k_start),
                "k_end": int(hi),
                "sv_band_energy_frac": sv_band_energy_frac,
                "var_a_band_frac": var_a_band_frac,
            },
        )
        return pm, {
            "applicable": True,
            "k_start": int(k_start),
            "k_end": int(hi),
            "band_rank": int(hi - k_start),
            "sv_band_energy_frac": sv_band_energy_frac,
            "var_a_band_frac": var_a_band_frac,
            "s_pk": float(s_pk),
            "s_push": float(s_push),
        }


def compute_lemma1_nullspace_metrics(
    Z_A_fit: np.ndarray,
    Z_B_fit: np.ndarray,
    Z_A_test: np.ndarray,
    Z_B_test: np.ndarray,
    map_full: ProcrustesMap,
    map_trunc: ProcrustesMap,
    *,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Compute exact fp64 omega_A, r_span, rho_span, empirical nullspace leak, and Lemma 1 prediction."""
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        za_fit64 = torch.as_tensor(Z_A_fit, dtype=torch.float64, device=linalg_dev)
        zb_fit64 = torch.as_tensor(Z_B_fit, dtype=torch.float64, device=linalg_dev)
        za_te64 = torch.as_tensor(Z_A_test, dtype=torch.float64, device=linalg_dev)
        zb_te64 = torch.as_tensor(Z_B_test, dtype=torch.float64, device=linalg_dev)

        n_fit, d_a = int(za_fit64.shape[0]), int(za_fit64.shape[1])
        d_b = int(zb_fit64.shape[1])
        mu_a64 = za_fit64.mean(dim=0)
        mu_b64 = zb_fit64.mean(dim=0)

        oos_a = compute_out_of_span_energy(za_te64, za_fit64, mu_train=mu_a64, device=linalg_dev)
        oos_b = compute_out_of_span_energy(zb_te64, zb_fit64, mu_train=mu_b64, device=linalg_dev)

        r_span_a = int(oos_a["train_span_rank"])
        r_span_b = int(oos_b["train_span_rank"])
        r_eff = min(d_a, d_b, n_fit - 1)
        r_span = min(r_span_a, r_span_b, d_a, d_b)
        omega_a = float(oos_a["out_of_span_energy_frac"])
        rho_span = float(r_span) / float(d_b)
        rho_eff = float(r_eff) / float(d_b)

        za_fit_c = za_fit64 - mu_a64
        _, _s_a, vh_a = torch.linalg.svd(za_fit_c, full_matrices=False)
        basis_a = vh_a[:r_span_a, :]  # [r_span_a, d_A]

        zt_c = za_te64 - mu_a64
        zt_par = (zt_c @ basis_a.transpose(0, 1)) @ basis_a
        zt_perp = zt_c - zt_par

        R_full64 = map_full.R.detach().to(device=linalg_dev, dtype=torch.float64)
        R_trunc64 = map_trunc.R.detach().to(device=linalg_dev, dtype=torch.float64)
        R_perp64 = R_full64 - R_trunc64

        tot_e = float((zt_c * zt_c).sum().item())
        perp_e = float((zt_perp * zt_perp).sum().item())
        leak_perp_e = float(((zt_perp @ R_perp64.transpose(0, 1)) ** 2).sum().item())
        leak_all_e = float(((zt_c @ R_perp64.transpose(0, 1)) ** 2).sum().item())

        emp_null_leak = leak_perp_e / max(tot_e, 1e-30)
        emp_null_leak_all_z = leak_all_e / max(tot_e, 1e-30)
        emp_leak_cond_perp = leak_perp_e / max(perp_e, 1e-30) if perp_e > 1e-24 else 0.0

        # Exact Lemma 1 prediction: omega_A * (min(d_A, d_B) - r_span) / (d_A - r_span)
        # Note: for all real pairs d_B <= d_A, min(d_A, d_B) == d_B identically!
        if d_a > r_span:
            lemma1_factor_clamped = float(max(0, min(d_a, d_b) - r_span)) / float(d_a - r_span)
            lemma1_factor_raw = float(max(0, d_b - r_span)) / float(d_a - r_span)
        else:
            lemma1_factor_clamped = 0.0
            lemma1_factor_raw = 0.0
        lemma1_pred_leak = omega_a * lemma1_factor_clamped
        lemma1_pred_leak_raw = omega_a * lemma1_factor_raw

        # Held-out centered alignment cosines (R_full vs R_trunc)
        zb_te_c = zb_te64 - mu_b64
        cos_full = float(
            F.cosine_similarity(zt_c @ R_full64.transpose(0, 1), zb_te_c, dim=-1).mean().item()
        )
        cos_trunc = float(
            F.cosine_similarity(zt_c @ R_trunc64.transpose(0, 1), zb_te_c, dim=-1).mean().item()
        )

        return {
            "d_A": d_a,
            "d_B": d_b,
            "n_fit": n_fit,
            "r_span": r_span,
            "r_span_A": r_span_a,
            "r_span_B": r_span_b,
            "r_eff": r_eff,
            "rho_span": rho_span,
            "rho_eff": rho_eff,
            "omega_A": omega_a,
            "omega_A_row_mean": float(oos_a["mean_row_out_of_span_frac"]),
            "omega_B": float(oos_b["out_of_span_energy_frac"]),
            "emp_nullspace_leak": emp_null_leak,
            "emp_nullspace_leak_all_z": emp_null_leak_all_z,
            "emp_leak_given_perp": emp_leak_cond_perp,
            "lemma1_factor": lemma1_factor_clamped,
            "lemma1_factor_raw_dB_minus_r_over_dA_minus_r": lemma1_factor_raw,
            "lemma1_pred_leak": lemma1_pred_leak,
            "lemma1_pred_leak_raw": lemma1_pred_leak_raw,
            "lemma1_abs_err": abs(emp_null_leak - lemma1_pred_leak),
            "r_perp_frob_norm": float(torch.linalg.norm(R_perp64).item()),
            "test_centered_cos_full": cos_full,
            "test_centered_cos_trunc": cos_trunc,
        }


def _evaluate_dark_mem_block(
    recipient: nn.Module,
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    dark_facts: Sequence[FactRecord],
    dark_base_buf: Mapping[str, Any],
    z_a_dark: torch.Tensor,
    map_full: ProcrustesMap,
    map_trunc: ProcrustesMap,
    map_shuf: ProcrustesMap,
    *,
    l_B: int,
    n_fit_tag: str,
    batch_size: int,
    device: torch.device,
    n_boot: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run EXP-4c clean net-of-shuffled_R dark-memory evaluation + S1 vs S2 DiD."""
    dark_pairs = [(f, f) for f in dark_facts]
    n_dark = len(dark_facts)
    if n_dark == 0:
        return {"n_dark": 0, "applicable": False}, {}, []

    arms_z = {
        "rot_full": map_key(z_a_dark, map_full, mode="pk"),
        "rot_trunc": map_key(z_a_dark, map_trunc, mode="pk"),
        "shuffled_R": map_key(z_a_dark, map_shuf, mode="pk"),
    }
    arm_res: dict[str, dict[str, Any]] = {}
    samples_out: list[dict[str, Any]] = []
    npz_out: dict[str, np.ndarray] = {}

    for aname, z_mat in arms_z.items():
        res = evaluate_swap_with_dlogp_and_clean(
            recipient,
            adapter_B,
            tokenizer_B,
            dark_pairs,
            dark_base_buf,
            z_mat,
            layer_B=l_B,
            condition_name=f"dark_{n_fit_tag}_{aname}",
            batch_size=batch_size,
            device=device,
            swap_at_ans_pos=False,
        )
        arm_res[aname] = res
        samples_out.extend(res["samples"])
        for m in CLEAN_MODES:
            npz_out[f"dark_{n_fit_tag}_{aname}_{m}"] = res["y_by_mode"][m]
        npz_out[f"dark_{n_fit_tag}_{aname}_dlogp_norm"] = res["dlogp_norm"]
        npz_out[f"dark_{n_fit_tag}_{aname}_dlogp_sum"] = res["dlogp_sum"]

    clusters = [f.obj_id for f in dark_facts]
    strata = [f.relation for f in dark_facts]
    s1_mask = np.array([spectral_class(f.relation) == "S1" for f in dark_facts], dtype=bool)
    s2_mask = np.array([spectral_class(f.relation) == "S2" for f in dark_facts], dtype=bool)

    def _net_block(rot_key: str, mask: np.ndarray, sub_tag: str) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0}
        clu_m = [clusters[i] for i in range(n_dark) if mask[i]]
        str_m = [strata[i] for i in range(n_dark) if mask[i]]
        by_mode: dict[str, Any] = {}
        for m in CLEAN_MODES:
            yr = arm_res[rot_key]["y_by_mode"][m][mask]
            ys = arm_res["shuffled_R"]["y_by_mode"][m][mask]
            mcn = mcnemar_exact(yr, ys)
            ci = (
                paired_bootstrap_ci(
                    yr.astype(np.float64),
                    ys.astype(np.float64),
                    n_boot=n_boot,
                    seed=("exp4c_net", n_fit_tag, rot_key, sub_tag, m),
                    clusters=clu_m,
                    strata=str_m,
                )
                if cnt >= 2
                else None
            )
            by_mode[m] = {
                "rot_acc": float(yr.mean()),
                "shuffled_acc": float(ys.mean()),
                "net_acc": float(yr.mean() - ys.mean()),
                "mcnemar": mcn,
                "cluster_bootstrap": ci,
            }
        dl_r = arm_res[rot_key]["dlogp_norm"][mask].astype(np.float64)
        dl_s = arm_res["shuffled_R"]["dlogp_norm"][mask].astype(np.float64)
        dl_ci = (
            paired_bootstrap_ci(
                dl_r,
                dl_s,
                n_boot=n_boot,
                seed=("exp4c_net_dlogp", n_fit_tag, rot_key, sub_tag),
                clusters=clu_m,
                strata=str_m,
            )
            if cnt >= 2
            else None
        )
        return {
            "n": cnt,
            "by_clean_mode": by_mode,
            "dlogp_norm_rot": float(dl_r.mean()),
            "dlogp_norm_shuffled": float(dl_s.mean()),
            "dlogp_norm_net": float(dl_r.mean() - dl_s.mean()),
            "dlogp_norm_net_cluster_ci": dl_ci,
        }

    def _did_s1_vs_s2(rot_key: str) -> dict[str, Any]:
        n1, n2 = int(s1_mask.sum()), int(s2_mask.sum())
        if n1 < 2 or n2 < 2:
            return {"available": False, "n_s1": n1, "n_s2": n2}
        out_did: dict[str, Any] = {"available": True, "n_s1": n1, "n_s2": n2}
        for m in CLEAN_MODES:
            d1 = (
                arm_res[rot_key]["y_by_mode"][m][s1_mask].astype(np.float64)
                - arm_res["shuffled_R"]["y_by_mode"][m][s1_mask].astype(np.float64)
            )
            d2 = (
                arm_res[rot_key]["y_by_mode"][m][s2_mask].astype(np.float64)
                - arm_res["shuffled_R"]["y_by_mode"][m][s2_mask].astype(np.float64)
            )
            out_did[m] = exact_permutation_diff_p(
                d1, d2, n_mc=min(10000, max(2000, n_boot * 2)), seed=("exp4c_did", n_fit_tag, rot_key, m)
            )
        dl1 = (
            arm_res[rot_key]["dlogp_norm"][s1_mask].astype(np.float64)
            - arm_res["shuffled_R"]["dlogp_norm"][s1_mask].astype(np.float64)
        )
        dl2 = (
            arm_res[rot_key]["dlogp_norm"][s2_mask].astype(np.float64)
            - arm_res["shuffled_R"]["dlogp_norm"][s2_mask].astype(np.float64)
        )
        out_did["dlogp_norm"] = exact_permutation_diff_p(
            dl1, dl2, n_mc=min(10000, max(2000, n_boot * 2)), seed=("exp4c_did_dlogp", n_fit_tag, rot_key)
        )
        return out_did

    all_mask = np.ones(n_dark, dtype=bool)
    summary = {
        "applicable": True,
        "n_dark": n_dark,
        "n_s1": int(s1_mask.sum()),
        "n_s2": int(s2_mask.sum()),
        "arms": {k: arm_res[k]["summary"] for k in ("rot_full", "rot_trunc", "shuffled_R")},
        "net_rot_full_minus_shuffled": {
            "overall": _net_block("rot_full", all_mask, "all"),
            "S1": _net_block("rot_full", s1_mask, "S1"),
            "S2": _net_block("rot_full", s2_mask, "S2"),
            "S1_minus_S2_DiD": _did_s1_vs_s2("rot_full"),
        },
        "net_rot_trunc_minus_shuffled": {
            "overall": _net_block("rot_trunc", all_mask, "all"),
            "S1": _net_block("rot_trunc", s1_mask, "S1"),
            "S2": _net_block("rot_trunc", s2_mask, "S2"),
            "S1_minus_S2_DiD": _did_s1_vs_s2("rot_trunc"),
        },
    }
    return summary, npz_out, samples_out


# ---------------------------------------------------------------------------
# EXP-4a: E1.4 Write-Space vs Hidden-Space Causal Restoration (Dense Only)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_single_v4_rescue(
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    host_ids: list[int],
    gold_a_ids: list[int],
    host_prompt: str,
    host_p_subj: int,
    target_fact: FactRecord,
    base_logp_norm: float,
    base_logp_sum: float,
    z_hat_B: torch.Tensor,
    l_B: int,
    rescue_layers: Sequence[int],
    target_acts_by_layer: Mapping[int, torch.Tensor],
    native_idx_by_layer: Mapping[int, torch.Tensor],
    rot_idx_by_layer: Mapping[int, torch.Tensor],
    *,
    hook_mode: str,
    match_space: str,
    k: int,
    q2pi_seed: int,
    ranking_q2pi_by_layer: Mapping[int, Any] | None = None,
    target_energy_by_layer: Mapping[int, torch.Tensor] | None,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS_SPEC,
) -> dict[str, Any]:
    """Run one failed pair under V4RecipientRestoreHook (+ optional ResidualKeySwapHook) with greedy + ΔLogP."""
    restore_hook = V4RecipientRestoreHook(
        adapter_B,
        layers=rescue_layers,
        mode=hook_mode,
        k=k,
        positions=[host_p_subj],
        target_acts_by_layer=target_acts_by_layer,
        native_indices_by_layer=native_idx_by_layer,
        rot_indices_by_layer=rot_idx_by_layer,
        target_energy_by_layer=target_energy_by_layer,
        match_space=match_space,
        seed=q2pi_seed,
        fact_ids=[target_fact.fact_id],
        kv_cache_safe=False,
    )
    if hook_mode == "restore_rot_q2pi_k" and rescue_layers:
        for l_chk in rescue_layers:
            d_chk = adapter_B.get_layer(l_chk).d_act
            tr_hook = restore_hook._get_q2pi(l_chk, d_chk, device)
            if ranking_q2pi_by_layer is not None and l_chk in ranking_q2pi_by_layer:
                tr_rank = ranking_q2pi_by_layer[l_chk]
            else:
                tr_rank = make_q2pi_transform(layer_idx=l_chk, d_act=d_chk, seed=q2pi_seed, device="cpu")
            if tr_hook.seed_int != tr_rank.seed_int or tr_hook.d != tr_rank.d:
                raise AssertionError(
                    f"Q_2Pi transform mismatch at layer {l_chk}: ranking(seed={tr_rank.seed_int}, d={tr_rank.d}) "
                    f"!= hook(seed={tr_hook.seed_int}, d={tr_hook.d})"
                )

    use_key_swap = hook_mode != "restore_no_key_k"
    swap_hook = (
        ResidualKeySwapHook(
            adapter_B,
            layer_idx=l_B,
            z_hat_B=z_hat_B.unsqueeze(0),
            positions=[host_p_subj],
            site="layer_output",
            kv_cache_safe=False,
        )
        if use_key_swap
        else None
    )

    cur = torch.tensor([host_ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    first_id = 0
    rec_hidden: dict[int, torch.Tensor] = {}
    rec_write: dict[int, torch.Tensor] = {}
    rec_realized_write: dict[int, torch.Tensor] = {}

    if swap_hook is not None:
        swap_hook.attach()
    restore_hook.attach()
    try:
        for step in range(max_new_tokens):
            out = _forward_no_cache(adapter_B.model, cur)
            logits = out.logits if hasattr(out, "logits") else out[0]
            next_tok = int(logits[0, -1].float().argmax().item())
            if step == 0:
                first_id = next_tok
                rec_hidden = {l: e.clone() for l, e in restore_hook.recorded_hidden_energy_by_layer.items()}
                rec_write = {l: e.clone() for l, e in restore_hook.recorded_write_energy_by_layer.items()}
                rec_realized_write = {
                    l: e.clone() for l, e in restore_hook.recorded_realized_write_energy_by_layer.items()
                }
            gen_ids.append(next_tok)
            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=-1)

        # Exact teacher-forced ΔLogP under the same hooks
        p_len = len(host_ids)
        a_len = len(gold_a_ids)
        tf_inp = torch.tensor([host_ids + gold_a_ids], dtype=torch.long, device=device)
        tf_out = _forward_no_cache(adapter_B.model, tf_inp)
        tf_logits = tf_out.logits if hasattr(tf_out, "logits") else tf_out[0]
        pred_logits = tf_logits[:, p_len - 1 : p_len + a_len - 1, :].float()
        lp = F.log_softmax(pred_logits, dim=-1)
        targets = tf_inp[:, p_len : p_len + a_len]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        lp_sum = float(tok_lp.sum().item())
        lp_norm = lp_sum / float(max(1, a_len))
    finally:
        restore_hook.remove()
        if swap_hook is not None:
            swap_hook.remove()

    gen_text = tokenizer_B.decode(gen_ids, skip_special_tokens=True)
    clean_grades = grade_all_clean_modes(gen_text, target_fact.obj, target_fact.possible_answers)
    ok_top1 = grade_top1_match(tokenizer_B, first_id, host_prompt, target_fact.possible_answers)

    return {
        "generated_text": gen_text,
        "clean_grades": clean_grades,
        "acc_top1": bool(ok_top1),
        "dlogp_norm": lp_norm - float(base_logp_norm),
        "dlogp_sum": lp_sum - float(base_logp_sum),
        "recorded_hidden_energy_by_layer": rec_hidden,
        "recorded_write_energy_by_layer": rec_write,
        "recorded_realized_write_energy_by_layer": rec_realized_write,
    }


def run_exp4a_write_space_rescue(
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    test_pairs: Sequence[tuple[FactRecord, FactRecord]],
    base_buf: Mapping[str, Any],
    z_hat_rot: torch.Tensor,
    y_self_raw: np.ndarray,
    y_rot_raw: np.ndarray,
    ref_mlp_subj: Mapping[str, Mapping[int, torch.Tensor]],
    swap_mlp_subj: Mapping[int, Mapping[int, torch.Tensor]],
    rel_mean_mlp_subj: Mapping[tuple[str, int], torch.Tensor],
    rel_answers_all: Mapping[str, Sequence[str]],
    *,
    l_B: int,
    rescue_layers: Sequence[int],
    max_rescue: int,
    is_syn: bool,
    device: torch.device,
    n_boot: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run EXP-4a: 5-mode write-space vs hidden-space causal restoration with full sample & ratio provenance."""
    n_pairs = len(test_pairs)
    failed_indices = [pi for pi in range(n_pairs) if (y_self_raw[pi] == 1) and (y_rot_raw[pi] == 0)]
    synthetic_fallback = False
    if not failed_indices and is_syn:
        synthetic_fallback = True
        failed_indices = list(range(min(6, n_pairs)))
    if len(failed_indices) > max_rescue:
        # Stratified deterministic cap over failed swaps
        sub_pairs = [test_pairs[pi] for pi in failed_indices]
        by_rel: dict[str, list[int]] = defaultdict(list)
        for pi in failed_indices:
            by_rel[test_pairs[pi][1].relation].append(pi)
        scored: list[tuple[float, str, int]] = []
        for rel in sorted(by_rel.keys()):
            grp = sorted(
                by_rel[rel],
                key=lambda idx: hashlib.sha256(
                    f"exp4a_cap|{rel}|{test_pairs[idx][1].fact_id}".encode("utf-8")
                ).hexdigest(),
            )
            m = len(grp)
            for j, idx in enumerate(grp):
                tie = hashlib.sha256(f"exp4a_tie|{test_pairs[idx][1].fact_id}".encode("utf-8")).hexdigest()
                scored.append(((j + 0.5) / float(m), tie, idx))
        scored.sort(key=lambda t: (t[0], t[1]))
        failed_indices = [t[2] for t in scored[:max_rescue]]
        _ = sub_pairs

    n_fail = len(failed_indices)
    d_act_b = adapter_B.get_layer(rescue_layers[0]).d_act
    if is_syn:
        k_grid = sorted({min(8, d_act_b), min(24, d_act_b)})
    else:
        k_grid = [k for k in (16, 64, 256) if k <= d_act_b]
        if not k_grid:
            k_grid = [max(1, d_act_b // 4)]

    if n_fail == 0:
        return (
            {
                "applicable": True,
                "n_failed_swaps": 0,
                "rescue_layers": list(rescue_layers),
                "k_grid": k_grid,
                "by_k": {},
            },
            {},
            [],
        )

    # Compute exact recipient J-lens gradients g_l for unique target facts in failed_indices
    unique_tids = sorted({test_pairs[pi][1].fact_id for pi in failed_indices})
    fact_by_tid = {test_pairs[pi][1].fact_id: test_pairs[pi][1] for pi in failed_indices}
    global_mean_subj: dict[int, torch.Tensor] = {}
    for l in rescue_layers:
        vecs = [ref_mlp_subj[fid][l] for fid in ref_mlp_subj if l in ref_mlp_subj[fid]]
        global_mean_subj[l] = torch.stack(vecs, dim=0).mean(dim=0)

    target_grad_by_id: dict[str, dict[int, torch.Tensor]] = {}
    for tid in unique_tids:
        f = fact_by_tid[tid]
        prompt, span = f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer_B, prompt, f.subj, char_span=span)
        p_ids, a_ids = _safe_prompt_and_answer_ids(tokenizer_B, prompt, f.obj)
        gold_tok = int(a_ids[0])
        cand_strs = build_relation_candidate_pool(f, rel_answers_all.get(f.relation, [f.obj]), max_candidates=24)
        cand_toks = [gold_tok]
        for cs in cand_strs[1:]:
            try:
                _, ca = compute_teacher_forced_answer_ids(tokenizer_B, prompt, cs)
                if int(ca[0]) != gold_tok:
                    cand_toks.append(int(ca[0]))
            except AnswerTokenizationError:
                continue
        if len(cand_toks) < 2:
            cand_toks.append((gold_tok + 1) % max(2, adapter_B.vocab_size))

        a_null = {
            l: rel_mean_mlp_subj.get((f.relation, l), global_mean_subj[l])
            for l in rescue_layers
        }
        attr_res = compute_donor_jlens_attrib(
            adapter_B,
            torch.tensor([p_ids], dtype=torch.long),
            gold_token_id=gold_tok,
            candidate_token_ids=cand_toks,
            layers=rescue_layers,
            positions=[p_subj],
            ans_pos=-1,
            a_null_by_layer=a_null,
            compute_rot_q2pi=False,
            compute_svd=False,
            top_k_max=min(256, d_act_b),
        )
        target_grad_by_id[tid] = {l: attr_res["per_layer"][l]["grad_x"][0] for l in rescue_layers}

    q2pi_by_l = {
        l: make_q2pi_transform(layer_idx=l, d_act=adapter_B.get_layer(l).d_act, seed=E14_Q2PI_SEED)
        for l in rescue_layers
    }
    wdown_by_l = {
        l: adapter_B.get_layer(l).dense_mlp.down_proj.weight.detach().float().cpu()  # type: ignore[union-attr]
        for l in rescue_layers
    }

    mode_specs = (
        ("restore_native_k", "restore_native_k", "write"),
        ("restore_rot_q2pi_hidden_matched", "restore_rot_q2pi_k", "hidden"),
        ("restore_rot_q2pi_write_matched", "restore_rot_q2pi_k", "write"),
        ("restore_random_write_matched", "restore_random_k", "write"),
        ("restore_no_key_k", "restore_no_key_k", "write"),
    )
    mode_names = tuple(ms[0] for ms in mode_specs)

    failed_pairs = [test_pairs[pi] for pi in failed_indices]
    f_clusters = [p[1].obj_id for p in failed_pairs]
    f_strata = [p[1].relation for p in failed_pairs]
    s1_mask = np.array([spectral_class(p[1].relation) == "S1" for p in failed_pairs], dtype=bool)
    s2_mask = np.array([spectral_class(p[1].relation) == "S2" for p in failed_pairs], dtype=bool)
    t1_mask = np.array([p[1].relation_type == "Type-I" for p in failed_pairs], dtype=bool)
    t2_mask = np.array([p[1].relation_type == "Type-II" for p in failed_pairs], dtype=bool)

    e4a_by_k: dict[str, Any] = {}
    e4a_npz: dict[str, np.ndarray] = {
        "exp4a_failed_pair_indices": np.asarray(failed_indices, dtype=np.int64),
        "exp4a_target_fact_ids": np.asarray([p[1].fact_id for p in failed_pairs], dtype=str),
        "exp4a_relations": np.asarray([p[1].relation for p in failed_pairs], dtype=str),
    }
    e4a_samples: list[dict[str, Any]] = []

    for k_val in k_grid:
        y_modes: dict[str, dict[str, np.ndarray]] = {
            mn: {cm: np.zeros(n_fail, dtype=np.int8) for cm in CLEAN_MODES} for mn in mode_names
        }
        y_top1: dict[str, np.ndarray] = {mn: np.zeros(n_fail, dtype=np.int8) for mn in mode_names}
        dlogp_norm: dict[str, np.ndarray] = {mn: np.zeros(n_fail, dtype=np.float32) for mn in mode_names}
        dlogp_sum: dict[str, np.ndarray] = {mn: np.zeros(n_fail, dtype=np.float32) for mn in mode_names}

        model_dtype = next(adapter_B.model.parameters()).dtype
        realized_write_tol = 2e-2 if model_dtype in (torch.bfloat16, torch.float16) else 1e-3

        max_write_energy_rel_err_fp32 = 0.0
        max_realized_write_energy_rel_err = 0.0
        max_hidden_energy_rel_err = 0.0
        nat_pos_capture_fracs: list[float] = []
        rot_pos_capture_fracs: list[float] = []
        rot_hidden_scaled_capture_fracs: list[float] = []
        rot_write_scaled_capture_fracs: list[float] = []
        write_norm_ratios_offline: list[float] = []
        write_norm_ratios_live: list[float] = []
        write_norm_ratios_live_realized: list[float] = []
        per_fail_write_ratio_live = np.full(n_fail, np.nan, dtype=np.float32)

        # Transparent write-energy audit for restore_no_key_k vs restore_native_k (P1-6)
        nat_write_e_fp32_all: list[float] = []
        nat_write_e_real_all: list[float] = []
        nokey_write_e_fp32_all: list[float] = []
        nokey_write_e_real_all: list[float] = []
        nokey_over_nat_norm_ratio_fp32: list[float] = []
        nokey_over_nat_norm_ratio_real: list[float] = []
        nokey_max_rel_diff_fp32 = 0.0
        nokey_max_rel_diff_real = 0.0
        per_fail_nokey_ratio_real = np.full(n_fail, np.nan, dtype=np.float32)

        for fi_pos, pi in enumerate(failed_indices):
            host_f, target_f = test_pairs[pi]
            host_prompt = base_buf["host_prompts"][pi]
            host_ids = base_buf["host_ids"][pi]
            gold_a_ids = base_buf["ans_ids"][pi]
            host_p_subj = base_buf["host_p_subj"][pi]
            base_lp_n = float(base_buf["base_logp_norm"][pi])
            base_lp_s = float(base_buf["base_logp_sum"][pi])
            z_hat_vec = z_hat_rot[pi]

            tgt_acts_l = {l: ref_mlp_subj[target_f.fact_id][l] for l in rescue_layers}
            swp_acts_l = {l: swap_mlp_subj[pi][l] for l in rescue_layers}
            nat_idx_l: dict[int, torch.Tensor] = {}
            rot_idx_l: dict[int, torch.Tensor] = {}

            for l in rescue_layers:
                deficit = tgt_acts_l[l] - swp_acts_l[l]  # [d_act]
                g_l = target_grad_by_id[target_f.fact_id][l]  # [d_B]
                w_down_l = wdown_by_l[l]  # [d_B, d_act]
                u_l = g_l @ w_down_l  # [d_act]

                # Native attribution & capture share (Opus 1e)
                delta_attr = deficit * u_l
                k_eff = min(k_val, int(delta_attr.numel()))
                n_idx = torch.topk(delta_attr, k=k_eff, largest=True).indices
                nat_idx_l[l] = n_idx
                delta_nat = torch.zeros_like(deficit)
                delta_nat[n_idx] = deficit[n_idx]
                nat_rec_attr = float(torch.dot(delta_nat, u_l).item())
                nat_pos_tot = float(delta_attr.clamp_min(0.0).sum().item())
                if nat_pos_tot > 1e-8:
                    nat_pos_capture_fracs.append(nat_rec_attr / nat_pos_tot)

                # Rotated Q_{2Pi} attribution & capture share
                q_def = q2pi_by_l[l].forward(deficit.unsqueeze(0))[0]
                q_u = q2pi_by_l[l].forward(u_l.unsqueeze(0))[0]
                q_attr = q_def * q_u
                r_idx = torch.topk(q_attr, k=k_eff, largest=True).indices
                rot_idx_l[l] = r_idx
                q_masked = torch.zeros_like(q_def)
                q_masked[r_idx] = q_def[r_idx]
                delta_rot_raw = q2pi_by_l[l].inverse(q_masked.unsqueeze(0))[0]
                rot_rec_attr = float(torch.dot(delta_rot_raw, u_l).item())
                rot_pos_tot = float(q_attr.clamp_min(0.0).sum().item())
                if rot_pos_tot > 1e-8:
                    rot_pos_capture_fracs.append(rot_rec_attr / rot_pos_tot)

                # Quantify Opus 1b hidden-vs-write mismatch at the metal!
                h_nat = float(torch.linalg.norm(delta_nat).item())
                h_rot = float(torch.linalg.norm(delta_rot_raw).item())
                w_nat = float(torch.linalg.norm(w_down_l @ delta_nat).item())
                w_rot_raw = float(torch.linalg.norm(w_down_l @ delta_rot_raw).item())
                if h_rot > 1e-8 and w_rot_raw > 1e-8:
                    scale_h = h_nat / h_rot
                    scale_w = w_nat / w_rot_raw
                    w_rot_hidden = w_rot_raw * scale_h
                    if w_rot_hidden > 1e-8:
                        write_norm_ratios_offline.append(w_nat / w_rot_hidden)
                    if rot_pos_tot > 1e-8:
                        rot_hidden_scaled_capture_fracs.append((rot_rec_attr * scale_h) / rot_pos_tot)
                        rot_write_scaled_capture_fracs.append((rot_rec_attr * scale_w) / rot_pos_tot)

            # 1. Run restore_native_k first to record reference hidden, fp32 write, and realized write energies
            res_nat = _eval_single_v4_rescue(
                adapter_B,
                tokenizer_B,
                host_ids,
                gold_a_ids,
                host_prompt,
                host_p_subj,
                target_f,
                base_lp_n,
                base_lp_s,
                z_hat_vec,
                l_B,
                rescue_layers,
                tgt_acts_l,
                nat_idx_l,
                rot_idx_l,
                hook_mode="restore_native_k",
                match_space="write",
                k=k_val,
                q2pi_seed=E14_Q2PI_SEED,
                ranking_q2pi_by_layer=q2pi_by_l,
                target_energy_by_layer=None,
                device=device,
            )
            ref_h_e = res_nat["recorded_hidden_energy_by_layer"]
            ref_w_e = res_nat["recorded_write_energy_by_layer"]
            ref_real_w_e = res_nat["recorded_realized_write_energy_by_layer"]

            per_mode_res: dict[str, dict[str, Any]] = {"restore_native_k": res_nat}
            for mode_name, hook_mode, match_space in mode_specs[1:]:
                tgt_e = ref_w_e if match_space == "write" else ref_h_e
                res_c = _eval_single_v4_rescue(
                    adapter_B,
                    tokenizer_B,
                    host_ids,
                    gold_a_ids,
                    host_prompt,
                    host_p_subj,
                    target_f,
                    base_lp_n,
                    base_lp_s,
                    z_hat_vec,
                    l_B,
                    rescue_layers,
                    tgt_acts_l,
                    nat_idx_l,
                    rot_idx_l,
                    hook_mode=hook_mode,
                    match_space=match_space,
                    k=k_val,
                    q2pi_seed=E14_Q2PI_SEED,
                    ranking_q2pi_by_layer=q2pi_by_l,
                    target_energy_by_layer=tgt_e,
                    device=device,
                )
                per_mode_res[mode_name] = res_c

                if mode_name in ("restore_rot_q2pi_write_matched", "restore_random_write_matched"):
                    for l, e_ref in ref_w_e.items():
                        e_got = res_c["recorded_write_energy_by_layer"].get(l)
                        ref_val = float(e_ref.mean().item())
                        if e_got is not None and ref_val > 1e-8:
                            rel_e = abs(float(e_got.mean().item()) - ref_val) / ref_val
                            max_write_energy_rel_err_fp32 = max(max_write_energy_rel_err_fp32, rel_e)
                        e_ref_r = ref_real_w_e.get(l)
                        e_got_r = res_c["recorded_realized_write_energy_by_layer"].get(l)
                        if e_ref_r is not None and e_got_r is not None:
                            ref_r_val = float(e_ref_r.mean().item())
                            if ref_r_val > 1e-8:
                                rel_r = abs(float(e_got_r.mean().item()) - ref_r_val) / ref_r_val
                                max_realized_write_energy_rel_err = max(max_realized_write_energy_rel_err, rel_r)
                elif mode_name == "restore_rot_q2pi_hidden_matched":
                    live_ratios_pair: list[float] = []
                    for l, e_ref_h in ref_h_e.items():
                        e_got_h = res_c["recorded_hidden_energy_by_layer"].get(l)
                        ref_h_val = float(e_ref_h.mean().item())
                        if e_got_h is not None and ref_h_val > 1e-8:
                            rel_h = abs(float(e_got_h.mean().item()) - ref_h_val) / ref_h_val
                            max_hidden_energy_rel_err = max(max_hidden_energy_rel_err, rel_h)
                        e_nat_w = float(ref_w_e[l].mean().item())
                        e_rot_h_w = float(res_c["recorded_write_energy_by_layer"][l].mean().item())
                        if e_nat_w > 1e-12 and e_rot_h_w > 1e-12:
                            r_live = math.sqrt(e_nat_w / e_rot_h_w)
                            write_norm_ratios_live.append(r_live)
                            live_ratios_pair.append(r_live)
                        e_nat_rw = float(ref_real_w_e[l].mean().item())
                        e_rot_h_rw = float(res_c["recorded_realized_write_energy_by_layer"][l].mean().item())
                        if e_nat_rw > 1e-12 and e_rot_h_rw > 1e-12:
                            write_norm_ratios_live_realized.append(math.sqrt(e_nat_rw / e_rot_h_rw))
                    if live_ratios_pair:
                        per_fail_write_ratio_live[fi_pos] = float(np.mean(live_ratios_pair))
                elif mode_name == "restore_no_key_k":
                    nk_ratios_pair: list[float] = []
                    for l, e_ref in ref_w_e.items():
                        e_nat_w = float(e_ref.mean().item())
                        e_nk_w = float(res_c["recorded_write_energy_by_layer"][l].mean().item())
                        e_nat_rw = float(ref_real_w_e[l].mean().item())
                        e_nk_rw = float(res_c["recorded_realized_write_energy_by_layer"][l].mean().item())
                        nat_write_e_fp32_all.append(e_nat_w)
                        nokey_write_e_fp32_all.append(e_nk_w)
                        nat_write_e_real_all.append(e_nat_rw)
                        nokey_write_e_real_all.append(e_nk_rw)
                        if e_nat_w > 1e-8:
                            nokey_max_rel_diff_fp32 = max(nokey_max_rel_diff_fp32, abs(e_nk_w - e_nat_w) / e_nat_w)
                            nokey_over_nat_norm_ratio_fp32.append(math.sqrt(max(0.0, e_nk_w) / e_nat_w))
                        if e_nat_rw > 1e-8:
                            nokey_max_rel_diff_real = max(nokey_max_rel_diff_real, abs(e_nk_rw - e_nat_rw) / e_nat_rw)
                            r_nk = math.sqrt(max(0.0, e_nk_rw) / e_nat_rw)
                            nokey_over_nat_norm_ratio_real.append(r_nk)
                            nk_ratios_pair.append(r_nk)
                    if nk_ratios_pair:
                        per_fail_nokey_ratio_real[fi_pos] = float(np.mean(nk_ratios_pair))

            # Record outcomes and SAVE EVERY FACT'S DECODED TEXT for ALL 5 modes (fixing Opus 1c!)
            for mn in mode_names:
                rr = per_mode_res[mn]
                for cm in CLEAN_MODES:
                    y_modes[mn][cm][fi_pos] = 1 if rr["clean_grades"][cm] else 0
                y_top1[mn][fi_pos] = 1 if rr["acc_top1"] else 0
                dlogp_norm[mn][fi_pos] = float(rr["dlogp_norm"])
                dlogp_sum[mn][fi_pos] = float(rr["dlogp_sum"])

                e4a_samples.append(
                    {
                        "experiment": "EXP-4a",
                        "k": int(k_val),
                        "mode": mn,
                        "pair_idx": int(pi),
                        "host_fact_id": host_f.fact_id,
                        "target_fact_id": target_f.fact_id,
                        "relation": target_f.relation,
                        "relation_type": target_f.relation_type,
                        "spectral_class": spectral_class(target_f.relation),
                        "host_subj": host_f.subj,
                        "target_subj": target_f.subj,
                        "gold_obj": target_f.obj,
                        "generated_text": rr["generated_text"],
                        "acc_raw": bool(rr["clean_grades"]["raw"]),
                        "acc_clean_no_cd": bool(rr["clean_grades"]["clean_no_cd"]),
                        "acc_clean_no_bcd": bool(rr["clean_grades"]["clean_no_bcd"]),
                        "acc_obj_only": bool(rr["clean_grades"]["obj_only"]),
                        "acc_top1": bool(rr["acc_top1"]),
                        "dlogp_norm": float(rr["dlogp_norm"]),
                        "dlogp_sum": float(rr["dlogp_sum"]),
                        "write_norm_ratio_nat_over_rot_hidden": (
                            float(per_fail_write_ratio_live[fi_pos])
                            if math.isfinite(float(per_fail_write_ratio_live[fi_pos]))
                            else None
                        ),
                        "no_key_over_native_realized_write_norm_ratio": (
                            float(per_fail_nokey_ratio_real[fi_pos])
                            if math.isfinite(float(per_fail_nokey_ratio_real[fi_pos]))
                            else None
                        ),
                    }
                )

        # Hard runtime assertions on fp32 pre-cast, realized post-cast, and hidden-space energy matching!
        if max_write_energy_rel_err_fp32 >= 1e-3:
            raise AssertionError(
                f"EXP-4a fp32 write-space energy matching gate failed at k={k_val}: "
                f"max_write_energy_rel_err_fp32={max_write_energy_rel_err_fp32:.3e} >= 1e-3"
            )
        if max_realized_write_energy_rel_err >= realized_write_tol:
            raise AssertionError(
                f"EXP-4a realized post-cast write-space energy matching gate failed at k={k_val} "
                f"(dtype={model_dtype}): max_realized_write_energy_rel_err={max_realized_write_energy_rel_err:.3e} "
                f">= {realized_write_tol:.1e}"
            )
        if max_hidden_energy_rel_err >= 1e-3:
            raise AssertionError(
                f"EXP-4a hidden-space energy matching gate failed at k={k_val}: "
                f"max_hidden_energy_rel_err={max_hidden_energy_rel_err:.3e} >= 1e-3"
            )

        def _compare_pair(m_a: str, m_b: str, mask: np.ndarray, tag: str) -> dict[str, Any]:
            cnt = int(mask.sum())
            if cnt == 0:
                return {"n": 0}
            clu_m = [f_clusters[i] for i in range(n_fail) if mask[i]]
            str_m = [f_strata[i] for i in range(n_fail) if mask[i]]
            by_cm: dict[str, Any] = {}
            for cm in CLEAN_MODES:
                ya = y_modes[m_a][cm][mask]
                yb = y_modes[m_b][cm][mask]
                by_cm[cm] = {
                    "acc_a": float(ya.mean()),
                    "acc_b": float(yb.mean()),
                    "delta_acc": float(ya.mean() - yb.mean()),
                    "mcnemar": mcnemar_exact(ya, yb),
                    "cluster_bootstrap": (
                        paired_bootstrap_ci(
                            ya.astype(np.float64),
                            yb.astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp4a_ci", k_val, m_a, m_b, tag, cm),
                            clusters=clu_m,
                            strata=str_m,
                        )
                        if cnt >= 2
                        else None
                    ),
                }
            dla = dlogp_norm[m_a][mask].astype(np.float64)
            dlb = dlogp_norm[m_b][mask].astype(np.float64)
            return {
                "n": cnt,
                "by_clean_mode": by_cm,
                "dlogp_norm_a": float(dla.mean()),
                "dlogp_norm_b": float(dlb.mean()),
                "dlogp_norm_delta": float(dla.mean() - dlb.mean()),
                "dlogp_norm_cluster_ci": (
                    paired_bootstrap_ci(
                        dla,
                        dlb,
                        n_boot=n_boot,
                        seed=("exp4a_dlogp", k_val, m_a, m_b, tag),
                        clusters=clu_m,
                        strata=str_m,
                    )
                    if cnt >= 2
                    else None
                ),
            }

        all_mask = np.ones(n_fail, dtype=bool)
        strata_masks = {
            "overall": all_mask,
            "S1": s1_mask,
            "S2": s2_mask,
            "Type-I": t1_mask,
            "Type-II": t2_mask,
        }
        comparisons: dict[str, Any] = {}
        for ctrl in (
            "restore_rot_q2pi_write_matched",
            "restore_rot_q2pi_hidden_matched",
            "restore_random_write_matched",
            "restore_no_key_k",
        ):
            comparisons[f"native_vs_{ctrl}"] = {
                sk: _compare_pair("restore_native_k", ctrl, sm, sk) for sk, sm in strata_masks.items()
            }
        comparisons["rot_write_vs_rot_hidden"] = {
            sk: _compare_pair("restore_rot_q2pi_write_matched", "restore_rot_q2pi_hidden_matched", sm, sk)
            for sk, sm in strata_masks.items()
        }

        e4a_by_k[str(k_val)] = {
            "n_failed_swaps": n_fail,
            "k": int(k_val),
            "q2pi_seed": E14_Q2PI_SEED,
            "model_dtype": str(model_dtype),
            "max_write_energy_rel_err": max_write_energy_rel_err_fp32,
            "max_write_energy_rel_err_fp32": max_write_energy_rel_err_fp32,
            "max_realized_write_energy_rel_err": max_realized_write_energy_rel_err,
            "realized_write_energy_tol": realized_write_tol,
            "max_hidden_energy_rel_err": max_hidden_energy_rel_err,
            "write_norm_ratio_nat_over_rot_hidden": {
                "offline_mean": float(np.mean(write_norm_ratios_offline)) if write_norm_ratios_offline else None,
                "offline_median": float(np.median(write_norm_ratios_offline)) if write_norm_ratios_offline else None,
                "offline_std": float(np.std(write_norm_ratios_offline, ddof=1)) if len(write_norm_ratios_offline) > 1 else None,
                "live_mean": float(np.mean(write_norm_ratios_live)) if write_norm_ratios_live else None,
                "live_median": float(np.median(write_norm_ratios_live)) if write_norm_ratios_live else None,
                "live_std": float(np.std(write_norm_ratios_live, ddof=1)) if len(write_norm_ratios_live) > 1 else None,
                "live_realized_mean": (
                    float(np.mean(write_norm_ratios_live_realized)) if write_norm_ratios_live_realized else None
                ),
            },
            "no_key_write_energy_audit": {
                "native_mean_write_energy_fp32": float(np.mean(nat_write_e_fp32_all)) if nat_write_e_fp32_all else None,
                "no_key_mean_write_energy_fp32": float(np.mean(nokey_write_e_fp32_all)) if nokey_write_e_fp32_all else None,
                "native_mean_realized_write_energy": float(np.mean(nat_write_e_real_all)) if nat_write_e_real_all else None,
                "no_key_mean_realized_write_energy": float(np.mean(nokey_write_e_real_all)) if nokey_write_e_real_all else None,
                "no_key_over_native_write_norm_ratio_fp32_mean": (
                    float(np.mean(nokey_over_nat_norm_ratio_fp32)) if nokey_over_nat_norm_ratio_fp32 else None
                ),
                "no_key_over_native_realized_write_norm_ratio_mean": (
                    float(np.mean(nokey_over_nat_norm_ratio_real)) if nokey_over_nat_norm_ratio_real else None
                ),
                "no_key_over_native_realized_write_norm_ratio_median": (
                    float(np.median(nokey_over_nat_norm_ratio_real)) if nokey_over_nat_norm_ratio_real else None
                ),
                "no_key_max_write_energy_rel_diff_fp32": nokey_max_rel_diff_fp32,
                "no_key_max_realized_write_energy_rel_diff": nokey_max_rel_diff_real,
            },
            "attribution_capture_shares": {
                "native_pos_capture_mean": float(np.mean(nat_pos_capture_fracs)) if nat_pos_capture_fracs else None,
                "rot_q2pi_raw_pos_capture_mean": float(np.mean(rot_pos_capture_fracs)) if rot_pos_capture_fracs else None,
                "rot_q2pi_hidden_scaled_pos_capture_mean": (
                    float(np.mean(rot_hidden_scaled_capture_fracs)) if rot_hidden_scaled_capture_fracs else None
                ),
                "rot_q2pi_write_scaled_pos_capture_mean": (
                    float(np.mean(rot_write_scaled_capture_fracs)) if rot_write_scaled_capture_fracs else None
                ),
            },
            "modes": {
                mn: _summarize_binary_and_dlogp(y_modes[mn], y_top1[mn], dlogp_norm[mn], dlogp_sum[mn], failed_pairs)
                for mn in mode_names
            },
            "comparisons": comparisons,
        }

        for mn in mode_names:
            for cm in CLEAN_MODES:
                e4a_npz[f"exp4a_k{k_val}_{mn}_{cm}"] = y_modes[mn][cm]
            e4a_npz[f"exp4a_k{k_val}_{mn}_dlogp_norm"] = dlogp_norm[mn]
            e4a_npz[f"exp4a_k{k_val}_{mn}_dlogp_sum"] = dlogp_sum[mn]
        e4a_npz[f"exp4a_k{k_val}_write_norm_ratio_live"] = per_fail_write_ratio_live

    summary = {
        "applicable": True,
        "n_failed_swaps": n_fail,
        "synthetic_rescue_fallback": synthetic_fallback,
        "rescue_layers": list(rescue_layers),
        "k_grid": k_grid,
        "n_samples_saved": len(e4a_samples),
        "by_k": e4a_by_k,
    }
    return summary, e4a_npz, e4a_samples


# ---------------------------------------------------------------------------
# EXP-4b: Unconfounded Early/Mid-Window E1.3 (l_B+1 .. l_B+4) + cos_res(t_ans)
# ---------------------------------------------------------------------------


def _run_200seed_cv_models(
    y_bin: np.ndarray,
    features: Mapping[str, np.ndarray],
    relations: Sequence[str],
    *,
    n_seeds: int = 200,
    seed_prefix: str,
) -> dict[str, Any]:
    """Run identical-fold 200-seed 5-fold stratified CV comparing M0, M0_res_ans_mid, M1_neuron_ans_mid, M1_neuron_ans_full."""
    model_specs: dict[str, list[str]] = {
        "M0": ["d_res_subj"],
        "M0_res_ans_mid": ["d_res_subj", "cos_res_ans_mid", "d_res_ans_mid"],
        "M1_neuron_ans_mid": ["d_res_subj", "cos_res_ans_mid", "d_res_ans_mid", "cos_ans_mid", "wao_ans_mid"],
        "M1_neuron_ans_full": ["d_res_subj", "cos_ans_full", "wao_ans_full"],
        "M0_res_ans_full": ["d_res_subj", "cos_res_ans_full", "d_res_ans_full"],
        "M1_neuron_over_res_full": ["d_res_subj", "cos_res_ans_full", "d_res_ans_full", "cos_ans_full", "wao_ans_full"],
    }
    all_feat_names = sorted({fn for cols in model_specs.values() for fn in cols})
    valid_mask = np.ones(len(y_bin), dtype=bool)
    for fn in all_feat_names:
        valid_mask &= np.isfinite(np.asarray(features[fn], dtype=np.float64))

    y = np.asarray(y_bin, dtype=np.int64)[valid_mask]
    rel_sub = [relations[i] for i in range(len(relations)) if valid_mask[i]]
    feat_sub = {fn: np.asarray(features[fn], dtype=np.float64)[valid_mask] for fn in all_feat_names}
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        return {
            "status": "insufficient_class_balance",
            "n": int(y.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    design: dict[str, np.ndarray] = {}
    full_ll: dict[str, float] = {}
    full_df: dict[str, int] = {}
    for mname, fcols in model_specs.items():
        X_m, _ = _build_design_matrix(feat_sub, fcols, rel_sub)
        design[mname] = X_m
        _, ll_m = _fit_logistic_l2(X_m, y, l2_reg=1e-4)
        full_ll[mname] = ll_m
        full_df[mname] = int(X_m.shape[1])

    auroc_by_seed: dict[str, np.ndarray] = {m: np.empty(n_seeds, dtype=np.float64) for m in model_specs}
    oof_sum: dict[str, np.ndarray] = {m: np.zeros(y.size, dtype=np.float64) for m in model_specs}
    oof_seed0: dict[str, np.ndarray] = {}

    for s in range(n_seeds):
        folds, k_eff = _make_stratified_folds(y, n_splits=5, seed=f"{seed_prefix}_s{s}")
        for mname, X_m in design.items():
            oof = _oof_logistic_with_folds(X_m, y, folds, k_eff, l2_reg=1e-3)
            auroc_by_seed[mname][s] = auroc_score(y, oof)
            oof_sum[mname] += oof
            if s == 0:
                oof_seed0[mname] = oof

    oof_mean = {m: oof_sum[m] / float(n_seeds) for m in model_specs}

    contrast_pairs = (
        ("M0_res_ans_mid_vs_M0", "M0_res_ans_mid", "M0"),
        ("M1_neuron_ans_mid_vs_M0_res_ans_mid", "M1_neuron_ans_mid", "M0_res_ans_mid"),
        ("M1_neuron_ans_mid_vs_M0", "M1_neuron_ans_mid", "M0"),
        ("M1_neuron_ans_full_vs_M0", "M1_neuron_ans_full", "M0"),
        ("M1_neuron_over_res_full_vs_M0_res_ans_full", "M1_neuron_over_res_full", "M0_res_ans_full"),
    )

    contrasts: dict[str, Any] = {}
    for cname, ma, mb in contrast_pairs:
        deltas = auroc_by_seed[ma] - auroc_by_seed[mb]
        delong_pooled = delong_roc_test(y, oof_mean[ma], oof_mean[mb])
        delong_s0 = delong_roc_test(y, oof_seed0[ma], oof_seed0[mb])
        lr_stat = max(0.0, 2.0 * (full_ll[ma] - full_ll[mb]))
        df_diff = max(1, full_df[ma] - full_df[mb])
        contrasts[cname] = {
            "model_a": ma,
            "model_b": mb,
            "n_seeds": int(n_seeds),
            "delta_auroc_mean": float(deltas.mean()),
            "delta_auroc_sd": float(deltas.std(ddof=1)) if n_seeds > 1 else 0.0,
            "delta_auroc_median": float(np.median(deltas)),
            "delta_auroc_min": float(deltas.min()),
            "delta_auroc_max": float(deltas.max()),
            "frac_le_0": float((deltas <= 0.0).mean()),
            "n_le_0": int((deltas <= 0.0).sum()),
            "delong_pooled_oof": delong_pooled,
            "delong_seed0": delong_s0,
            "lr_stat": lr_stat,
            "lr_df": df_diff,
            "lr_p_value": float(chi2.sf(lr_stat, df=df_diff)),
        }

    models_summary = {
        mname: {
            "features": fcols,
            "auroc_mean": float(auroc_by_seed[mname].mean()),
            "auroc_sd": float(auroc_by_seed[mname].std(ddof=1)) if n_seeds > 1 else 0.0,
            "auroc_pooled_oof": auroc_score(y, oof_mean[mname]),
            "ll_full": full_ll[mname],
        }
        for mname, fcols in model_specs.items()
    }
    return {
        "status": "ok",
        "n": int(y.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_seeds": int(n_seeds),
        "models": models_summary,
        "contrasts": contrasts,
    }


def run_exp4b_unconfounded_e13(
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    test_pairs: Sequence[tuple[FactRecord, FactRecord]],
    z_hat_rot: torch.Tensor,
    z_b_tgt: torch.Tensor,
    mu_b_fit: torch.Tensor,
    y_rot_raw: np.ndarray,
    y_rot_clean_no_bcd: np.ndarray,
    dlogp_rot_norm: np.ndarray,
    *,
    l_B: int,
    mid_window: Sequence[int],
    full_window: Sequence[int],
    rescue_layers: Sequence[int],
    is_syn: bool,
    device: torch.device,
) -> tuple[
    dict[str, Any],
    dict[str, np.ndarray],
    dict[str, dict[int, torch.Tensor]],
    dict[int, dict[int, torch.Tensor]],
    dict[tuple[str, int], torch.Tensor],
]:
    """Capture a_mlp + h_out across mid_window & full_window, run 200-seed CV, and cache acts for EXP-4a."""
    n_pairs = len(test_pairs)
    unique_fids = sorted({h.fact_id for h, _ in test_pairs} | {t.fact_id for _, t in test_pairs})
    fact_by_id = {}
    for h, t in test_pairs:
        fact_by_id[h.fact_id] = h
        fact_by_id[t.fact_id] = t
    unique_facts = [fact_by_id[fid] for fid in unique_fids]

    ref_mlp_subj: dict[str, dict[int, torch.Tensor]] = {}
    ref_mlp_ans: dict[str, dict[int, torch.Tensor]] = {}
    ref_res_ans: dict[str, dict[int, torch.Tensor]] = {}

    rel_sum_mlp_s: dict[tuple[str, int], torch.Tensor] = {}
    rel_sum_mlp_a: dict[tuple[str, int], torch.Tensor] = {}
    rel_sum_res_a: dict[tuple[str, int], torch.Tensor] = {}
    rel_cnt: dict[str, int] = defaultdict(int)

    glob_sum_mlp_s: dict[int, torch.Tensor] = {}
    glob_sum_mlp_a: dict[int, torch.Tensor] = {}
    glob_sum_res_a: dict[int, torch.Tensor] = {}
    n_uniq = len(unique_facts)

    # Pass A: unswapped reference a_mlp + h_out at [t_subj, t_ans] over full_window
    with (
        RecipientAnatomyCaptureHook(adapter_B, layers=full_window, capture_moe_expert_acts=False, to_cpu=True) as cap_mlp,
        ResidualCaptureHook(adapter_B, layers=full_window, site="layer_output", to_cpu=True) as cap_res,
    ):
        with torch.no_grad():
            for f in unique_facts:
                prompt, span = f.get_prompt_and_span("T0")
                p_subj = locate_subject_last_token(tokenizer_B, prompt, f.subj, char_span=span)
                ids = list(tokenizer_B(prompt, add_special_tokens=True)["input_ids"])
                p_ans = len(ids) - 1
                inp = torch.tensor([ids], dtype=torch.long, device=device)

                cap_mlp.clear()
                cap_res.clear()
                cap_mlp.set_positions([[p_subj, p_ans]])
                cap_res.set_positions([[p_subj, p_ans]])
                _forward_no_cache(adapter_B.model, inp)

                rel_cnt[f.relation] += 1
                ref_mlp_subj[f.fact_id] = {}
                ref_mlp_ans[f.fact_id] = {}
                ref_res_ans[f.fact_id] = {}
                for l in full_window:
                    a_pair = cap_mlp.dense_acts[l][0]  # [2, d_act]
                    r_pair = cap_res.captured[l][0]  # [2, d_B]
                    ref_mlp_subj[f.fact_id][l] = a_pair[0]
                    ref_mlp_ans[f.fact_id][l] = a_pair[1]
                    ref_res_ans[f.fact_id][l] = r_pair[1]

                    rk = (f.relation, l)
                    if rk not in rel_sum_mlp_s:
                        rel_sum_mlp_s[rk] = a_pair[0].clone()
                        rel_sum_mlp_a[rk] = a_pair[1].clone()
                        rel_sum_res_a[rk] = r_pair[1].clone()
                    else:
                        rel_sum_mlp_s[rk].add_(a_pair[0])
                        rel_sum_mlp_a[rk].add_(a_pair[1])
                        rel_sum_res_a[rk].add_(r_pair[1])

                    if l not in glob_sum_mlp_s:
                        glob_sum_mlp_s[l] = a_pair[0].clone()
                        glob_sum_mlp_a[l] = a_pair[1].clone()
                        glob_sum_res_a[l] = r_pair[1].clone()
                    else:
                        glob_sum_mlp_s[l].add_(a_pair[0])
                        glob_sum_mlp_a[l].add_(a_pair[1])
                        glob_sum_res_a[l].add_(r_pair[1])

    glob_mean_mlp_s = {l: v / float(max(1, n_uniq)) for l, v in glob_sum_mlp_s.items()}
    glob_mean_mlp_a = {l: v / float(max(1, n_uniq)) for l, v in glob_sum_mlp_a.items()}
    glob_mean_res_a = {l: v / float(max(1, n_uniq)) for l, v in glob_sum_res_a.items()}

    rel_mean_mlp_s = {
        (rel, l): (vec / float(rel_cnt[rel]) if rel_cnt[rel] >= 2 else glob_mean_mlp_s[l])
        for (rel, l), vec in rel_sum_mlp_s.items()
    }
    rel_mean_mlp_a = {
        (rel, l): (vec / float(rel_cnt[rel]) if rel_cnt[rel] >= 2 else glob_mean_mlp_a[l])
        for (rel, l), vec in rel_sum_mlp_a.items()
    }
    rel_mean_res_a = {
        (rel, l): (vec / float(rel_cnt[rel]) if rel_cnt[rel] >= 2 else glob_mean_res_a[l])
        for (rel, l), vec in rel_sum_res_a.items()
    }

    # Pass B: swapped rot_full at l_B -> capture a_mlp + h_out at [t_subj, t_ans]
    d_res_subj = (
        torch.linalg.norm(z_hat_rot.cpu() - z_b_tgt.cpu(), dim=-1)
        / torch.linalg.norm(z_b_tgt.cpu() - mu_b_fit.cpu(), dim=-1).clamp_min(1e-8)
    ).numpy().astype(np.float32)

    feat_names = (
        "cos_res_ans_mid",
        "d_res_ans_mid",
        "cos_ans_mid",
        "wao_ans_mid",
        "cos_subj_mid",
        "wao_subj_mid",
        "cos_res_ans_full",
        "d_res_ans_full",
        "cos_ans_full",
        "wao_ans_full",
        "cos_subj_full",
        "wao_subj_full",
    )
    feats: dict[str, np.ndarray] = {fn: np.full(n_pairs, np.nan, dtype=np.float32) for fn in feat_names}
    feats["d_res_subj"] = d_res_subj
    swap_mlp_subj_rescue: dict[int, dict[int, torch.Tensor]] = {}
    rescue_set = set(rescue_layers)

    with (
        RecipientAnatomyCaptureHook(adapter_B, layers=full_window, capture_moe_expert_acts=False, to_cpu=True) as cap_mlp,
        ResidualCaptureHook(adapter_B, layers=full_window, site="layer_output", to_cpu=True) as cap_res,
    ):
        with torch.no_grad():
            for pi, (host_f, target_f) in enumerate(test_pairs):
                prompt, span = host_f.get_prompt_and_span("T0")
                p_subj = locate_subject_last_token(tokenizer_B, prompt, host_f.subj, char_span=span)
                ids = list(tokenizer_B(prompt, add_special_tokens=True)["input_ids"])
                p_ans = len(ids) - 1
                inp = torch.tensor([ids], dtype=torch.long, device=device)

                cap_mlp.clear()
                cap_res.clear()
                cap_mlp.set_positions([[p_subj, p_ans]])
                cap_res.set_positions([[p_subj, p_ans]])

                with ResidualKeySwapHook(
                    adapter_B,
                    layer_idx=l_B,
                    z_hat_B=z_hat_rot[pi].unsqueeze(0),
                    positions=[p_subj],
                    site="layer_output",
                    kv_cache_safe=False,
                ):
                    _forward_no_cache(adapter_B.model, inp)

                swap_mlp_subj_rescue[pi] = {
                    l: cap_mlp.dense_acts[l][0, 0].clone() for l in full_window if l in rescue_set
                }

                rel = target_f.relation
                tid = target_f.fact_id

                def _window_metrics(win: Sequence[int]) -> tuple[float, float, float, float, float, float]:
                    cr_a, dr_a, cm_a, wm_a, cm_s, wm_s = [], [], [], [], [], []
                    for l in win:
                        mu_ra = rel_mean_res_a[(rel, l)]
                        mu_ma = rel_mean_mlp_a[(rel, l)]
                        mu_ms = rel_mean_mlp_s[(rel, l)]

                        sw_ra = cap_res.captured[l][0, 1] - mu_ra
                        tg_ra = ref_res_ans[tid][l] - mu_ra
                        cr_a.append(compute_centered_cosine(sw_ra, tg_ra))
                        denom_r = float(torch.linalg.norm(tg_ra).clamp_min(1e-6).item())
                        dr_a.append(float(torch.linalg.norm(sw_ra - tg_ra).item()) / denom_r)

                        sw_ma = cap_mlp.dense_acts[l][0, 1] - mu_ma
                        tg_ma = ref_mlp_ans[tid][l] - mu_ma
                        cm_a.append(compute_centered_cosine(sw_ma, tg_ma))
                        wm_a.append(compute_wao(sw_ma, tg_ma))

                        sw_ms = cap_mlp.dense_acts[l][0, 0] - mu_ms
                        tg_ms = ref_mlp_subj[tid][l] - mu_ms
                        cm_s.append(compute_centered_cosine(sw_ms, tg_ms))
                        wm_s.append(compute_wao(sw_ms, tg_ms))
                    return (
                        float(np.mean(cr_a)),
                        float(np.mean(dr_a)),
                        float(np.mean(cm_a)),
                        float(np.mean(wm_a)),
                        float(np.mean(cm_s)),
                        float(np.mean(wm_s)),
                    )

                (
                    feats["cos_res_ans_mid"][pi],
                    feats["d_res_ans_mid"][pi],
                    feats["cos_ans_mid"][pi],
                    feats["wao_ans_mid"][pi],
                    feats["cos_subj_mid"][pi],
                    feats["wao_subj_mid"][pi],
                ) = _window_metrics(mid_window)
                (
                    feats["cos_res_ans_full"][pi],
                    feats["d_res_ans_full"][pi],
                    feats["cos_ans_full"][pi],
                    feats["wao_ans_full"][pi],
                    feats["cos_subj_full"][pi],
                    feats["wao_subj_full"][pi],
                ) = _window_metrics(full_window)

    relations = [t.relation for _, t in test_pairs]
    n_cv_seeds = 200
    cv_raw = _run_200seed_cv_models(y_rot_raw, feats, relations, n_seeds=n_cv_seeds, seed_prefix="exp4b_raw")
    cv_clean = _run_200seed_cv_models(
        y_rot_clean_no_bcd, feats, relations, n_seeds=n_cv_seeds, seed_prefix="exp4b_clean_no_bcd"
    )

    syn_smoke_cv: dict[str, Any] | None = None
    if is_syn and cv_raw.get("status") != "ok" and n_pairs >= 8:
        med = float(np.median(dlogp_rot_norm))
        y_syn_lbl = (dlogp_rot_norm > med).astype(np.int64)
        if int(y_syn_lbl.sum()) < 2 or int((1 - y_syn_lbl).sum()) < 2:
            y_syn_lbl = np.array([i % 2 for i in range(n_pairs)], dtype=np.int64)
        syn_smoke_cv = _run_200seed_cv_models(
            y_syn_lbl, feats, relations, n_seeds=40, seed_prefix="exp4b_syn_smoke"
        )

    feat_means = {k: float(np.nanmean(v)) for k, v in feats.items()}
    summary = {
        "applicable": True,
        "n_pairs": n_pairs,
        "mid_window": list(mid_window),
        "full_window": list(full_window),
        "feature_means": feat_means,
        "cv_200seed_raw": cv_raw,
        "cv_200seed_clean_no_bcd": cv_clean,
        "synthetic_label_smoke_cv": syn_smoke_cv,
    }
    npz_out = {f"exp4b_{k}": v for k, v in feats.items()}
    npz_out["exp4b_y_raw"] = y_rot_raw
    npz_out["exp4b_y_clean_no_bcd"] = y_rot_clean_no_bcd
    return summary, npz_out, ref_mlp_subj, swap_mlp_subj_rescue, rel_mean_mlp_s


# ---------------------------------------------------------------------------
# EXP-4d: Copy-Scissors Late-Layer Sweep (Dense Only)
# ---------------------------------------------------------------------------


def _interpolate_crossing_layer(layers: Sequence[int], diffs: np.ndarray) -> float | None:
    """Linearly interpolate the layer where diffs = ans_pos - last_subj crosses from <0 to >=0."""
    xs = [float(l) for l in layers]
    last_cross: float | None = None
    for i in range(len(xs) - 1):
        y0, y1 = float(diffs[i]), float(diffs[i + 1])
        if y0 < 0.0 and y1 >= 0.0:
            denom = y1 - y0
            frac = (-y0 / denom) if abs(denom) > 1e-12 else 0.5
            last_cross = xs[i] + frac * (xs[i + 1] - xs[i])
    return last_cross


def _bootstrap_crossing_layer(
    layers: Sequence[int],
    ans_mat: np.ndarray,
    subj_mat: np.ndarray,
    clusters: Sequence[str],
    strata: Sequence[str],
    *,
    n_boot: int,
    seed: Any,
) -> dict[str, Any]:
    """Cluster-bootstrap 95% CI for copy-scissors crossing layer l_copy (ans_pos crosses above last_subj)."""
    n_obs = ans_mat.shape[1]
    if n_obs < 2:
        return {"crossing_layer": None, "n": n_obs}
    diff_obs = ans_mat.mean(axis=1) - subj_mat.mean(axis=1)
    pt = _interpolate_crossing_layer(layers, diff_obs)

    sc_lists = _build_strata_cluster_lists(clusters, strata)
    rng = np.random.default_rng(sha256_seed("exp4d_cross", seed, n_obs))
    n_b = min(n_boot, 1000)
    boots: list[float] = []
    for _ in range(n_b):
        parts = []
        for c_arrays in sc_lists:
            g = len(c_arrays)
            for cid in rng.integers(0, g, size=g):
                parts.append(c_arrays[int(cid)])
        idx = np.concatenate(parts, axis=0)
        d_b = ans_mat[:, idx].mean(axis=1) - subj_mat[:, idx].mean(axis=1)
        c_b = _interpolate_crossing_layer(layers, d_b)
        if c_b is not None:
            boots.append(c_b)
    frac_crossed = float(len(boots) / float(max(1, n_b)))
    if pt is not None and frac_crossed >= 0.50 and len(boots) >= 20:
        arr = np.asarray(boots, dtype=np.float64)
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {
            "crossing_layer": pt,
            "ci_low": float(lo),
            "ci_high": float(hi),
            "se": float(arr.std(ddof=1)),
            "frac_boot_crossed": frac_crossed,
            "n": n_obs,
        }
    return {
        "crossing_layer": pt,
        "ci_low": None,
        "ci_high": None,
        "se": None,
        "frac_boot_crossed": frac_crossed,
        "n": n_obs,
    }


def run_exp4d_copy_scissors(
    recipient: nn.Module,
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    scissors_pairs: Sequence[tuple[FactRecord, FactRecord]],
    scissors_base_buf: Mapping[str, Any],
    donor_scissors_fit: Mapping[str, np.ndarray],
    donor_scissors_eval: Mapping[str, np.ndarray],
    recip_scissors_fit: Mapping[str, np.ndarray],
    recip_scissors_eval: Mapping[str, np.ndarray],
    donor_eval_idx_map: Mapping[str, int],
    recip_eval_idx_map: Mapping[str, int],
    scissors_layer_pairs: Sequence[tuple[int, int]],
    *,
    batch_size: int,
    device: torch.device,
    n_boot: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run EXP-4d: Late-layer copy-scissors sweep across scissors_layers x {last_subj, ans_pos} x 3 arms."""
    n_pairs = len(scissors_pairs)
    target_d_idxs = [donor_eval_idx_map[t.fact_id] for _, t in scissors_pairs]
    target_r_idxs = [recip_eval_idx_map[t.fact_id] for _, t in scissors_pairs]
    n_layers = len(scissors_layer_pairs)
    layers_b = [lb for _, lb in scissors_layer_pairs]

    arms = ("self_swap", "rot_donor_key", "shuffled_R")
    positions = ("last_subj", "ans_pos")

    # Store [n_layers, n_pairs] matrices for crossing-layer bootstrap
    mats: dict[tuple[str, str, str], np.ndarray] = {}
    for arm in arms:
        for pos in positions:
            for met in ("raw", "clean_no_bcd", "dlogp_norm"):
                mats[(arm, pos, met)] = np.zeros((n_layers, n_pairs), dtype=np.float64)

    by_layer_summary: dict[str, Any] = {}
    npz_out: dict[str, np.ndarray] = {
        "exp4d_layers_B": np.asarray(layers_b, dtype=np.int32),
        "exp4d_layers_A": np.asarray([la for la, _ in scissors_layer_pairs], dtype=np.int32),
        "exp4d_target_ids": np.asarray([t.fact_id for _, t in scissors_pairs], dtype=str),
        "exp4d_relations": np.asarray([t.relation for _, t in scissors_pairs], dtype=str),
        "exp4d_relation_types": np.asarray([t.relation_type for _, t in scissors_pairs], dtype=str),
    }
    samples_out: list[dict[str, Any]] = []

    linalg_dev = resolve_linalg_device(device)
    for li, (la, lb) in enumerate(scissors_layer_pairs):
        layer_entry: dict[str, Any] = {"l_A": int(la), "l_B": int(lb), "positions": {}}
        for pos_name, site_key, is_ans in (("last_subj", "h_out_subj", False), ("ans_pos", "h_out_ans", True)):
            za_fit = donor_scissors_fit[f"{site_key}_L{la}"]
            zb_fit = recip_scissors_fit[f"{site_key}_L{lb}"]
            pm = fit_procrustes(za_fit, zb_fit, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
            pm_shuf = fit_shuffled_procrustes(
                za_fit, zb_fit, seed=f"exp4d_shuf_{pos_name}_L{lb}", device=linalg_dev
            ).to("cpu")

            za_ev = torch.from_numpy(donor_scissors_eval[f"{site_key}_L{la}"][target_d_idxs])
            zb_ev = torch.from_numpy(recip_scissors_eval[f"{site_key}_L{lb}"][target_r_idxs])
            z_map = {
                "self_swap": zb_ev,
                "rot_donor_key": map_key(za_ev, pm, mode="pk"),
                "shuffled_R": map_key(za_ev, pm_shuf, mode="pk"),
            }
            pos_entry: dict[str, Any] = {}
            for arm in arms:
                res = evaluate_swap_with_dlogp_and_clean(
                    recipient,
                    adapter_B,
                    tokenizer_B,
                    scissors_pairs,
                    scissors_base_buf,
                    z_map[arm],
                    layer_B=lb,
                    condition_name=f"exp4d_L{lb}_{pos_name}_{arm}",
                    batch_size=batch_size,
                    device=device,
                    swap_at_ans_pos=is_ans,
                )
                pos_entry[arm] = res["summary"]
                mats[(arm, pos_name, "raw")][li] = res["y_by_mode"]["raw"].astype(np.float64)
                mats[(arm, pos_name, "clean_no_bcd")][li] = res["y_by_mode"]["clean_no_bcd"].astype(np.float64)
                mats[(arm, pos_name, "dlogp_norm")][li] = res["dlogp_norm"].astype(np.float64)

                for cm in CLEAN_MODES:
                    npz_out[f"exp4d_L{lb}_{pos_name}_{arm}_{cm}"] = res["y_by_mode"][cm]
                npz_out[f"exp4d_L{lb}_{pos_name}_{arm}_dlogp_norm"] = res["dlogp_norm"]
                npz_out[f"exp4d_L{lb}_{pos_name}_{arm}_dlogp_sum"] = res["dlogp_sum"]
                samples_out.extend(res["samples"][: min(24, len(res["samples"]))])
            layer_entry["positions"][pos_name] = pos_entry
        by_layer_summary[f"L{lb}"] = layer_entry

    # Compute interpolated crossing layer l_copy with cluster-bootstrap 95% CIs
    clusters = [t.obj_id for _, t in scissors_pairs]
    strata = [t.relation for _, t in scissors_pairs]
    t1_mask = np.array([t.relation_type == "Type-I" for _, t in scissors_pairs], dtype=bool)
    t2_mask = np.array([t.relation_type == "Type-II" for _, t in scissors_pairs], dtype=bool)
    group_masks = {"overall": np.ones(n_pairs, dtype=bool), "Type-I": t1_mask, "Type-II": t2_mask}

    crossings: dict[str, Any] = {}
    for arm in ("self_swap", "rot_donor_key"):
        crossings[arm] = {}
        for met in ("raw", "clean_no_bcd", "dlogp_norm"):
            crossings[arm][met] = {}
            for gname, gmask in group_masks.items():
                if int(gmask.sum()) < 2:
                    crossings[arm][met][gname] = {"crossing_layer": None, "n": int(gmask.sum())}
                    continue
                crossings[arm][met][gname] = _bootstrap_crossing_layer(
                    layers_b,
                    mats[(arm, "ans_pos", met)][:, gmask],
                    mats[(arm, "last_subj", met)][:, gmask],
                    [clusters[i] for i in range(n_pairs) if gmask[i]],
                    [strata[i] for i in range(n_pairs) if gmask[i]],
                    n_boot=n_boot,
                    seed=(arm, met, gname),
                )

    summary = {
        "applicable": True,
        "n_pairs": n_pairs,
        "n_type_I": int(t1_mask.sum()),
        "n_type_II": int(t2_mask.sum()),
        "n_fit_scissors": int(next(iter(donor_scissors_fit.values())).shape[0]),
        "scissors_layer_pairs": [{"l_A": int(la), "l_B": int(lb)} for la, lb in scissors_layer_pairs],
        "by_layer": by_layer_summary,
        "copy_scissors_crossings": crossings,
    }
    return summary, npz_out, samples_out


# ---------------------------------------------------------------------------
# Main Runner Pipeline (Strictly Sequential Single-Model VRAM Residency)
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KEYGRAFT v4 Verification Suite: EXP-3 (N_fit Scaling & Lemma 1 + EXP-4c Dark-Mem) & EXP-4 (E1.4/E1.3/Copy-Scissors)"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--recipient", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--l-a", type=int, default=None, help="Donor layer l_A (auto-chosen if omitted)")
    parser.add_argument("--l-b", type=int, default=None, help="Recipient layer l_B (auto-chosen if omitted)")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/v4_exp34")
    parser.add_argument("--n-fit-grid", type=str, default="250,500,1000,2500,5000")
    parser.add_argument("--e14-n-fit", type=int, default=500, help="N_fit used for EXP-4a/4b rot_full baseline")
    parser.add_argument("--max-eval-pairs", type=int, default=400)
    parser.add_argument("--max-dark", type=int, default=250)
    parser.add_argument("--max-rescue", type=int, default=200)
    parser.add_argument(
        "--scissors-layers",
        type=str,
        default=None,
        help="Comma-separated recipient layers for EXP-4d (auto-chosen from 50%%..L_B-1 if omitted)",
    )
    parser.add_argument(
        "--run-exp3",
        type=_str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Run EXP-3 (+ integrated EXP-4c dark-memory check)",
    )
    parser.add_argument("--no-run-exp3", action="store_false", dest="run_exp3", help="Skip EXP-3")
    parser.add_argument(
        "--run-exp4",
        type=_str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Run EXP-4a/4b/4d (auto-skipped if recipient is MoE)",
    )
    parser.add_argument("--no-run-exp4", action="store_false", dest="run_exp4", help="Skip EXP-4")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Fast synthetic end-to-end verification")
    parser.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    parser.add_argument("--synthetic-moe", action="store_true", help="Use synthetic MoE recipient in dryrun")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--max-facts", type=int, default=None)
    parser.add_argument("--max-per-relation", type=int, default=None)
    return parser.parse_args(argv)


def run_v4_exp34(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    if args.dryrun_synthetic and args.device == "auto":
        device = torch.device("cpu")
    linalg_dev = resolve_linalg_device(device)
    syn_dtype = torch.bfloat16 if str(getattr(args, "dryrun_dtype", "float32")) == "bfloat16" else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    is_syn = bool(args.dryrun_synthetic)
    is_syn_moe = bool(args.synthetic_moe)
    n_boot = min(int(args.n_boot), 200) if is_syn else int(args.n_boot)

    donor_name = "synthetic_donor_dense_d48" if is_syn else args.donor
    recip_name = (
        ("synthetic_recip_moe_d36" if is_syn_moe else "synthetic_recip_dense_d36")
        if is_syn
        else args.recipient
    )

    print(
        f"[v4 EXP-3/4] donor={donor_name} -> recipient={recip_name} | "
        f"device={device} | linalg_dev={linalg_dev} | "
        f"dryrun_dtype={getattr(args, 'dryrun_dtype', 'float32')} | out_dir={out_dir}"
    )

    # ------------------------------------------------------------------
    # Pass 0: Load BOTH tokenizers + Wave-1 filtered PopQA + peek L_B
    # ------------------------------------------------------------------
    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=1024)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=1024)
    else:
        tok_A = load_hf_tokenizer(donor_name)
        tok_B = load_hf_tokenizer(recip_name)

    L_B_cfg, recip_is_moe_hint = peek_recipient_config(
        recip_name, dryrun_synthetic=is_syn, synthetic_moe=is_syn_moe
    )
    want_exp4 = bool(args.run_exp4) and (not recip_is_moe_hint)

    facts, drop_report = load_popqa_filtered(
        tok_A,
        tok_B,
        dryrun_synthetic=is_syn,
        max_per_relation=args.max_per_relation,
        max_facts=args.max_facts,
    )
    ds_summary = summarize_dataset(facts)
    fit_facts_all = [f for f in facts if f.split == "POOL_FIT"]
    test_facts_all = [f for f in facts if f.split == "POOL_TEST"]

    # Strictly nested relation-stratified POOL_FIT permutation (up to max grid / 5000)
    if is_syn and args.n_fit_grid == "250,500,1000,2500,5000":
        raw_grid = [20, 40, 80]
    else:
        raw_grid = _parse_int_csv(args.n_fit_grid)
        if not raw_grid:
            raw_grid = [20, 40, 80] if is_syn else [250, 500, 1000, 2500, 5000]

    max_fit_needed = max(max(raw_grid), 5000 if not is_syn else 80)
    fit_perm = stratified_nested_permutation(fit_facts_all, seed="keygraft_v4_exp34_fit_perm")[:max_fit_needed]
    n_fit_avail = len(fit_perm)
    n_fit_grid = sorted({min(n, n_fit_avail) for n in raw_grid if n >= 4})
    if not n_fit_grid:
        n_fit_grid = [n_fit_avail]

    e14_n_fit = min(int(args.e14_n_fit), n_fit_avail)
    if is_syn and args.e14_n_fit == 500:
        e14_n_fit = n_fit_grid[min(1, len(n_fit_grid) - 1)]

    # Resolve scissors_layers from L_B_cfg so Donor A extracts matched layers in Pass 1
    if args.scissors_layers:
        scissors_layers_B = sorted({l for l in _parse_int_csv(args.scissors_layers) if 0 <= l < L_B_cfg})
    else:
        scissors_layers_B = auto_choose_scissors_layers(L_B_cfg)

    print(
        f"[v4 EXP-3/4] Dataset: total={ds_summary['total']} | POOL_FIT_perm={n_fit_avail} "
        f"| POOL_TEST={len(test_facts_all)} | n_fit_grid={n_fit_grid} | scissors_layers_B={scissors_layers_B}"
    )

    # ------------------------------------------------------------------
    # Pass 1: Load Donor A -> screen T0 + capture CPU fp32 h_out -> FREE DONOR A
    # ------------------------------------------------------------------
    print(f"[v4 EXP-3/4][Pass 1] Loading Donor A: {donor_name}")
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        donor = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=48,
            intermediate_size=128,
            num_layers=6,
            num_heads=4,
            is_moe=False,
            seed_tag="v4_exp34_donor_d48",
        ).to(device=device, dtype=syn_dtype)
    else:
        donor = load_hf_causal_lm(donor_name, device=device)

    donor_adapter = inspect_model(donor, warn_on_post_norm=False)
    L_A = donor_adapter.n_layers
    d_A = donor_adapter.d_model
    donor_arch = donor_adapter.arch

    l_A = (
        int(args.l_a)
        if args.l_a is not None
        else (1 if is_syn else max(1, min(L_A - 2, int(round(0.25 * L_A)))))
    )
    if not (0 <= l_A < L_A):
        raise ValueError(f"--l-a={l_A} out of bounds for donor L_A={L_A}")

    scissors_layer_pairs: list[tuple[int, int]] = [
        (map_donor_layer(lb, L_A, L_B_cfg), lb) for lb in scissors_layers_B
    ]
    scissors_layers_A = sorted({la for la, _ in scissors_layer_pairs})
    print(
        f"[v4 EXP-3/4][Pass 1] Donor arch={donor_arch} L_A={L_A} d_A={d_A} l_A={l_A} "
        f"| scissors_layers_A={scissors_layers_A}"
    )

    # Screen Donor A on fit_perm + test_facts_all (T0)
    donor_fit_grades = grade_answer_batch(
        donor,
        tok_A,
        fit_perm,
        template="T0",
        max_new_tokens=MAX_NEW_TOKENS_SPEC,
        batch_size=args.batch_size,
        device=device,
        compute_candidates=False,
    )
    donor_test_grades = grade_answer_batch(
        donor,
        tok_A,
        test_facts_all,
        template="T0",
        max_new_tokens=MAX_NEW_TOKENS_SPEC,
        batch_size=args.batch_size,
        device=device,
        compute_candidates=False,
    )
    donor_pass_fit = {g.fact_id: bool(g.acc_multi) for g in donor_fit_grades}
    donor_pass_test = {g.fact_id: bool(g.acc_multi) for g in donor_test_grades}

    # In synthetic mode, capture ALL test_facts_all so synthetic stratum fallback has donor vectors
    if is_syn and sum(donor_pass_test.values()) < 24:
        donor_eval_facts = list(test_facts_all)
    else:
        donor_eval_facts = [f for f in test_facts_all if donor_pass_test.get(f.fact_id, False)]

    donor_eval_idx_map = {f.fact_id: i for i, f in enumerate(donor_eval_facts)}
    n_fit_scissors = min(2000, n_fit_avail)

    # Capture Donor A h_out at l_A on fit_perm & donor_eval_facts (CPU fp32)
    donor_fit_main = capture_hout_batched(
        donor, tok_A, fit_perm, [l_A], template="T0", batch_size=args.batch_size, device=device
    )
    donor_eval_main = capture_hout_batched(
        donor, tok_A, donor_eval_facts, [l_A], template="T0", batch_size=args.batch_size, device=device
    )

    # Capture Donor A h_out for EXP-4d scissors layers on fit_perm[:2000] & donor_eval_facts
    donor_scissors_fit: dict[str, np.ndarray] = {}
    donor_scissors_eval: dict[str, np.ndarray] = {}
    if want_exp4 and scissors_layers_A:
        extra_la = [la for la in scissors_layers_A if la != l_A]
        if extra_la:
            donor_scissors_fit = capture_hout_batched(
                donor,
                tok_A,
                fit_perm[:n_fit_scissors],
                extra_la,
                template="T0",
                batch_size=args.batch_size,
                device=device,
            )
            donor_scissors_eval = capture_hout_batched(
                donor,
                tok_A,
                donor_eval_facts,
                extra_la,
                template="T0",
                batch_size=args.batch_size,
                device=device,
            )
        if l_A in scissors_layers_A:
            donor_scissors_fit[f"h_out_subj_L{l_A}"] = donor_fit_main[f"h_out_subj_L{l_A}"][:n_fit_scissors]
            donor_scissors_fit[f"h_out_ans_L{l_A}"] = donor_fit_main[f"h_out_ans_L{l_A}"][:n_fit_scissors]
            donor_scissors_eval[f"h_out_subj_L{l_A}"] = donor_eval_main[f"h_out_subj_L{l_A}"]
            donor_scissors_eval[f"h_out_ans_L{l_A}"] = donor_eval_main[f"h_out_ans_L{l_A}"]

    # FREE DONOR A COMPLETELY BEFORE LOADING RECIPIENT B!
    free_model_vram(donor)
    del donor_adapter
    del donor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("[v4 EXP-3/4][Pass 1] Donor A freed completely from VRAM & RAM.")

    # ------------------------------------------------------------------
    # Pass 2: Load Recipient B -> screen T0 + capture CPU fp32 h_out -> RUN EXP-3 & EXP-4
    # ------------------------------------------------------------------
    print(f"[v4 EXP-3/4][Pass 2] Loading Recipient B: {recip_name}")
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        recipient = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=36,
            intermediate_size=96,
            num_layers=6,
            num_heads=4,
            is_moe=is_syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=24,
            seed_tag="v4_exp34_recip_moe_d36" if is_syn_moe else "v4_exp34_recip_dense_d36",
        ).to(device=device, dtype=syn_dtype)
    else:
        recipient = load_hf_causal_lm(recip_name, device=device)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    L_B = adapter_B.n_layers
    d_B = adapter_B.d_model
    recip_arch = adapter_B.arch
    is_moe_B = bool(adapter_B.is_moe)

    l_B = (
        int(args.l_b)
        if args.l_b is not None
        else (1 if is_syn else max(1, min(L_B - 2, int(round(0.30 * L_B)))))
    )
    if not (0 <= l_B < L_B - 1):
        raise ValueError(f"--l-b={l_B} must satisfy 0 <= l_B <= L_B - 2 (L_B={L_B})")

    run_exp4_effective = bool(args.run_exp4) and (not is_moe_B)
    print(
        f"[v4 EXP-3/4][Pass 2] Recipient arch={recip_arch} L_B={L_B} d_B={d_B} l_B={l_B} "
        f"is_moe={is_moe_B} | run_exp3={args.run_exp3} run_exp4={run_exp4_effective}"
    )

    # Screen Recipient B on fit_perm + test_facts_all (T0)
    recip_fit_grades = grade_answer_batch(
        recipient,
        tok_B,
        fit_perm,
        template="T0",
        max_new_tokens=MAX_NEW_TOKENS_SPEC,
        batch_size=args.batch_size,
        device=device,
        compute_candidates=False,
    )
    recip_test_grades = grade_answer_batch(
        recipient,
        tok_B,
        test_facts_all,
        template="T0",
        max_new_tokens=MAX_NEW_TOKENS_SPEC,
        batch_size=args.batch_size,
        device=device,
        compute_candidates=False,
    )
    recip_pass_fit = {g.fact_id: bool(g.acc_multi) for g in recip_fit_grades}
    recip_pass_test = {g.fact_id: bool(g.acc_multi) for g in recip_test_grades}

    # Build TEST_BOTH_KNOWN & TEST_DARK_MEM (strictly Wave-1 T0 screening; synthetic fallback ONLY in dryrun)
    synthetic_stratum_override = False
    test_both_known = [
        f for f in test_facts_all if donor_pass_test.get(f.fact_id, False) and recip_pass_test.get(f.fact_id, False)
    ]
    test_dark_candidates = [
        f for f in test_facts_all if donor_pass_test.get(f.fact_id, False) and (not recip_pass_test.get(f.fact_id, False))
    ]
    if is_syn and (len(test_both_known) < 16 or len(test_dark_candidates) < 8):
        synthetic_stratum_override = True
        for f in fit_perm:
            donor_pass_fit[f.fact_id] = True
            recip_pass_fit[f.fact_id] = True
        test_both_known = [f for i, f in enumerate(test_facts_all) if i % 3 != 0]
        test_dark_candidates = [f for i, f in enumerate(test_facts_all) if i % 3 == 0]

    raw_pairs = build_swap_pairs(test_both_known, seed="keygraft_v4_exp34_pairs")
    eval_cap = min(int(args.max_eval_pairs), 24 if is_syn else int(args.max_eval_pairs))
    test_pairs = stratified_cap_pairs(raw_pairs, eval_cap, seed="keygraft_v4_exp34_pair_cap", balance_type=False)
    dark_cap = min(int(args.max_dark), 16 if is_syn else int(args.max_dark))
    dark_facts = select_balanced_dark_mem(test_dark_candidates, dark_cap, seed="keygraft_v4_exp34_dark_cap")

    print(
        f"[v4 EXP-3/4] Screening: TEST_BOTH_KNOWN={len(test_both_known)} -> test_pairs={len(test_pairs)} "
        f"| TEST_DARK_MEM_avail={len(test_dark_candidates)} -> dark_facts={len(dark_facts)} "
        f"(S1={sum(1 for f in dark_facts if spectral_class(f.relation)=='S1')}, "
        f"S2={sum(1 for f in dark_facts if spectral_class(f.relation)=='S2')})"
    )

    # Capture Recipient B h_out at l_B on fit_perm + union(test_pair targets, dark_facts)
    unique_eval_fids = sorted({t.fact_id for _, t in test_pairs} | {f.fact_id for f in dark_facts})
    fact_lookup = {f.fact_id: f for f in test_facts_all}
    recip_eval_facts = [fact_lookup[fid] for fid in unique_eval_fids]
    recip_eval_idx_map = {f.fact_id: i for i, f in enumerate(recip_eval_facts)}

    recip_fit_main = capture_hout_batched(
        recipient, tok_B, fit_perm, [l_B], template="T0", batch_size=args.batch_size, device=device
    )
    recip_eval_main = capture_hout_batched(
        recipient, tok_B, recip_eval_facts, [l_B], template="T0", batch_size=args.batch_size, device=device
    )

    # Precompute base unswapped teacher-forced gold logps for test_pairs & dark_facts
    test_base_buf = compute_base_pair_logps(
        recipient, tok_B, test_pairs, template="T0", batch_size=args.batch_size, device=device
    )
    dark_pairs_all = [(f, f) for f in dark_facts]
    dark_base_buf = compute_base_pair_logps(
        recipient, tok_B, dark_pairs_all, template="T0", batch_size=args.batch_size, device=device
    )

    Z_A_fit_all = donor_fit_main[f"h_out_subj_L{l_A}"]  # [n_fit_avail, d_A]
    Z_B_fit_all = recip_fit_main[f"h_out_subj_L{l_B}"]  # [n_fit_avail, d_B]

    pair_d_idxs = [donor_eval_idx_map[t.fact_id] for _, t in test_pairs]
    pair_r_idxs = [recip_eval_idx_map[t.fact_id] for _, t in test_pairs]
    Z_A_test_np = donor_eval_main[f"h_out_subj_L{l_A}"][pair_d_idxs]
    Z_B_test_np = recip_eval_main[f"h_out_subj_L{l_B}"][pair_r_idxs]
    z_a_test_t = torch.from_numpy(Z_A_test_np)
    z_b_test_t = torch.from_numpy(Z_B_test_np)

    dark_d_idxs = [donor_eval_idx_map[f.fact_id] for f in dark_facts]
    z_a_dark_t = (
        torch.from_numpy(donor_eval_main[f"h_out_subj_L{l_A}"][dark_d_idxs])
        if dark_facts
        else torch.zeros((0, d_A), dtype=torch.float32)
    )

    # Both-known fit mask over fit_perm
    fit_bk_mask = np.array(
        [donor_pass_fit.get(f.fact_id, False) and recip_pass_fit.get(f.fact_id, False) for f in fit_perm],
        dtype=bool,
    )
    n_fit_bk_total = int(fit_bk_mask.sum())
    pca_k_used = min(256, d_A // 2, d_B // 2) if min(d_A, d_B) < 512 else 256

    # Cached objects reused between EXP-3 and EXP-4a/4b so zero duplicate work!
    cached_self_res: dict[str, Any] | None = None
    cached_e14_map_full: ProcrustesMap | None = None
    cached_e14_rot_res: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # EXP-3: Within-Pair N_fit Scaling Collapse, Lemma 1 Check, & EXP-4c Dark-Mem
    # ------------------------------------------------------------------
    exp3_summary: dict[str, Any] = {"applicable": False, "reason": "skipped_by_cli"}
    exp3_npz: dict[str, np.ndarray] = {}
    exp3_samples: list[dict[str, Any]] = []
    exp3_dark_samples: list[dict[str, Any]] = []

    if args.run_exp3:
        print(f"[v4 EXP-3] Running within-pair N_fit scaling sweep: grid={n_fit_grid}, pca_k={pca_k_used}")
        pair_clusters = [t.obj_id for _, t in test_pairs]
        pair_strata = [t.relation for _, t in test_pairs]

        # 1. Fixed ceiling: self_swap (once)
        res_self = evaluate_swap_with_dlogp_and_clean(
            recipient,
            adapter_B,
            tok_B,
            test_pairs,
            test_base_buf,
            z_b_test_t,
            layer_B=l_B,
            condition_name="exp3_self_swap",
            batch_size=args.batch_size,
            device=device,
            swap_at_ans_pos=False,
        )
        cached_self_res = res_self
        exp3_samples.extend(res_self["samples"])

        # 2. Fixed null: shuffled_R (once, fit on max N_fit)
        n_max = n_fit_grid[-1]
        map_shuf_max = fit_shuffled_procrustes(
            Z_A_fit_all[:n_max], Z_B_fit_all[:n_max], seed="v4_exp3_shuf_fixed", device=linalg_dev
        ).to("cpu")
        res_shuf = evaluate_swap_with_dlogp_and_clean(
            recipient,
            adapter_B,
            tok_B,
            test_pairs,
            test_base_buf,
            map_key(z_a_test_t, map_shuf_max, mode="pk"),
            layer_B=l_B,
            condition_name="exp3_shuffled_R",
            batch_size=args.batch_size,
            device=device,
            swap_at_ans_pos=False,
        )
        exp3_samples.extend(res_shuf["samples"])

        exp3_npz["pair_host_ids"] = np.asarray([h.fact_id for h, _ in test_pairs], dtype=str)
        exp3_npz["pair_target_ids"] = np.asarray([t.fact_id for _, t in test_pairs], dtype=str)
        exp3_npz["pair_relations"] = np.asarray([t.relation for _, t in test_pairs], dtype=str)
        exp3_npz["pair_relation_types"] = np.asarray([t.relation_type for _, t in test_pairs], dtype=str)
        exp3_npz["pair_spectral_class"] = np.asarray([spectral_class(t.relation) for _, t in test_pairs], dtype=str)
        for cname, rc in (("self_swap", res_self), ("shuffled_R", res_shuf)):
            for cm in CLEAN_MODES:
                exp3_npz[f"exp3_{cname}_{cm}"] = rc["y_by_mode"][cm]
            exp3_npz[f"exp3_{cname}_dlogp_norm"] = rc["dlogp_norm"]
            exp3_npz[f"exp3_{cname}_dlogp_sum"] = rc["dlogp_sum"]

        # Choose dark-memory N_fit anchors: 500 (or closest in grid) and max(n_fit_grid)
        target_500 = 500 if not is_syn else n_fit_grid[len(n_fit_grid) // 2]
        closest_500 = min(n_fit_grid, key=lambda v: abs(v - target_500))
        dark_n_fits = sorted({closest_500, n_fit_grid[-1]})

        by_n_fit: dict[str, Any] = {}
        dark_mem_by_n: dict[str, Any] = {}

        for n_fit in n_fit_grid:
            za_sub = Z_A_fit_all[:n_fit]
            zb_sub = Z_B_fit_all[:n_fit]
            n_bk_in_prefix = int(fit_bk_mask[:n_fit].sum())

            map_full = fit_procrustes(za_sub, zb_sub, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
            map_trunc = fit_procrustes(za_sub, zb_sub, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
            map_shuf_n = fit_shuffled_procrustes(za_sub, zb_sub, seed=f"v4_exp3_shuf_N{n_fit}", device=linalg_dev).to("cpu")
            k_pca_eff = min(pca_k_used, n_fit - 1, d_A, d_B)
            map_pca = fit_pca_procrustes(za_sub, zb_sub, n_components=k_pca_eff, device=linalg_dev).to("cpu")

            geom = compute_lemma1_nullspace_metrics(
                za_sub, zb_sub, Z_A_test_np, Z_B_test_np, map_full, map_trunc, device=linalg_dev
            )
            r_band_end = min(int(geom["r_eff"]), int(geom["r_span"]))
            map_band, band_meta = fit_band_procrustes_map(
                za_sub, zb_sub, k_start=k_pca_eff, k_end=r_band_end, device=linalg_dev
            )

            res_full = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_full, mode="pk"),
                layer_B=l_B,
                condition_name=f"exp3_N{n_fit}_rot_full",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
            res_trunc = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_trunc, mode="pk"),
                layer_B=l_B,
                condition_name=f"exp3_N{n_fit}_rot_trunc",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
            res_pca = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_pca, mode="pk"),
                layer_B=l_B,
                condition_name=f"exp3_N{n_fit}_pca{k_pca_eff}",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
            res_shuf_n = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_shuf_n, mode="pk"),
                layer_B=l_B,
                condition_name=f"exp3_N{n_fit}_shuffled_R",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )

            if n_fit == e14_n_fit:
                cached_e14_map_full = map_full
                cached_e14_rot_res = res_full

            exp3_samples.extend(res_full["samples"])
            exp3_samples.extend(res_trunc["samples"])
            exp3_samples.extend(res_pca["samples"])
            exp3_samples.extend(res_shuf_n["samples"])

            arms_entry: dict[str, Any] = {
                "rot_full": res_full["summary"],
                "rot_trunc": res_trunc["summary"],
                "pca256": res_pca["summary"],
                "shuffled_R_matched_N": res_shuf_n["summary"],
            }
            for tag_a, ra in (
                ("rot_full", res_full),
                ("rot_trunc", res_trunc),
                ("pca256", res_pca),
                ("shuffled_R_matched_N", res_shuf_n),
            ):
                for cm in CLEAN_MODES:
                    exp3_npz[f"exp3_N{n_fit}_{tag_a}_{cm}"] = ra["y_by_mode"][cm]
                exp3_npz[f"exp3_N{n_fit}_{tag_a}_dlogp_norm"] = ra["dlogp_norm"]
                exp3_npz[f"exp3_N{n_fit}_{tag_a}_dlogp_sum"] = ra["dlogp_sum"]

            # Evaluate band_257_to_rspan (both exact unscaled pk & spread-matched push) when non-empty
            band_vs_shuf: dict[str, Any] = {"applicable": False}
            if map_band is not None:
                z_band_pk = map_key(z_a_test_t, map_band, mode="pk")
                z_band_push = map_key(z_a_test_t, map_band, mode="push")
                with torch.no_grad():
                    zb_te_c = z_b_test_t - map_band.mu_B.cpu()
                    za_te_c = z_a_test_t - map_band.mu_A.cpu()
                    band_cos_test = float(
                        F.cosine_similarity(za_te_c @ map_band.R.cpu().transpose(0, 1), zb_te_c, dim=-1).mean().item()
                    )
                band_meta["test_centered_cos"] = band_cos_test

                res_band_pk = evaluate_swap_with_dlogp_and_clean(
                    recipient,
                    adapter_B,
                    tok_B,
                    test_pairs,
                    test_base_buf,
                    z_band_pk,
                    layer_B=l_B,
                    condition_name=f"exp3_N{n_fit}_band_257_to_rspan",
                    batch_size=args.batch_size,
                    device=device,
                    swap_at_ans_pos=False,
                )
                res_band_push = evaluate_swap_with_dlogp_and_clean(
                    recipient,
                    adapter_B,
                    tok_B,
                    test_pairs,
                    test_base_buf,
                    z_band_push,
                    layer_B=l_B,
                    condition_name=f"exp3_N{n_fit}_band_257_to_rspan_norm_matched",
                    batch_size=args.batch_size,
                    device=device,
                    swap_at_ans_pos=False,
                )
                exp3_samples.extend(res_band_pk["samples"])
                arms_entry["band_257_to_rspan"] = {**band_meta, **res_band_pk["summary"]}
                arms_entry["band_257_to_rspan_norm_matched"] = {**band_meta, **res_band_push["summary"]}
                for tag_b, rb in (
                    ("band_257_to_rspan", res_band_pk),
                    ("band_257_to_rspan_norm_matched", res_band_push),
                ):
                    for cm in CLEAN_MODES:
                        exp3_npz[f"exp3_N{n_fit}_{tag_b}_{cm}"] = rb["y_by_mode"][cm]
                    exp3_npz[f"exp3_N{n_fit}_{tag_b}_dlogp_norm"] = rb["dlogp_norm"]
                    exp3_npz[f"exp3_N{n_fit}_{tag_b}_dlogp_sum"] = rb["dlogp_sum"]

                band_vs_shuf = {
                    "applicable": True,
                    "pk_vs_shuffled_matched_N_dlogp_ci": (
                        paired_bootstrap_ci(
                            res_band_pk["dlogp_norm"].astype(np.float64),
                            res_shuf_n["dlogp_norm"].astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp3_band_pk_matchedN", n_fit),
                            clusters=pair_clusters,
                            strata=pair_strata,
                        )
                        if len(test_pairs) >= 2
                        else None
                    ),
                    "norm_matched_vs_shuffled_matched_N_dlogp_ci": (
                        paired_bootstrap_ci(
                            res_band_push["dlogp_norm"].astype(np.float64),
                            res_shuf_n["dlogp_norm"].astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp3_band_push_matchedN", n_fit),
                            clusters=pair_clusters,
                            strata=pair_strata,
                        )
                        if len(test_pairs) >= 2
                        else None
                    ),
                    "pk_vs_shuffled_matched_N_raw_mcnemar": mcnemar_exact(
                        res_band_pk["y_by_mode"]["raw"], res_shuf_n["y_by_mode"]["raw"]
                    ),
                    "norm_matched_vs_shuffled_matched_N_raw_mcnemar": mcnemar_exact(
                        res_band_push["y_by_mode"]["raw"], res_shuf_n["y_by_mode"]["raw"]
                    ),
                    "pk_vs_shuffled_Nmax_dlogp_ci": (
                        paired_bootstrap_ci(
                            res_band_pk["dlogp_norm"].astype(np.float64),
                            res_shuf["dlogp_norm"].astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp3_band_pk", n_fit),
                            clusters=pair_clusters,
                            strata=pair_strata,
                        )
                        if len(test_pairs) >= 2
                        else None
                    ),
                    "norm_matched_vs_shuffled_Nmax_dlogp_ci": (
                        paired_bootstrap_ci(
                            res_band_push["dlogp_norm"].astype(np.float64),
                            res_shuf["dlogp_norm"].astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp3_band_push", n_fit),
                            clusters=pair_clusters,
                            strata=pair_strata,
                        )
                        if len(test_pairs) >= 2
                        else None
                    ),
                    "pk_vs_shuffled_Nmax_raw_mcnemar": mcnemar_exact(
                        res_band_pk["y_by_mode"]["raw"], res_shuf["y_by_mode"]["raw"]
                    ),
                    "norm_matched_vs_shuffled_Nmax_raw_mcnemar": mcnemar_exact(
                        res_band_push["y_by_mode"]["raw"], res_shuf["y_by_mode"]["raw"]
                    ),
                }
            else:
                arms_entry["band_257_to_rspan"] = band_meta

            # Paired rot_trunc vs rot_full tests (testing Lemma 1 nullspace removal directly!)
            trunc_vs_full: dict[str, Any] = {
                cm: {
                    "delta_acc": float(res_trunc["y_by_mode"][cm].mean() - res_full["y_by_mode"][cm].mean()),
                    "mcnemar": mcnemar_exact(res_trunc["y_by_mode"][cm], res_full["y_by_mode"][cm]),
                    "cluster_bootstrap": (
                        paired_bootstrap_ci(
                            res_trunc["y_by_mode"][cm].astype(np.float64),
                            res_full["y_by_mode"][cm].astype(np.float64),
                            n_boot=n_boot,
                            seed=("exp3_trunc_vs_full", n_fit, cm),
                            clusters=pair_clusters,
                            strata=pair_strata,
                        )
                        if len(test_pairs) >= 2
                        else None
                    ),
                }
                for cm in CLEAN_MODES
            }
            trunc_vs_full["dlogp_norm"] = (
                paired_bootstrap_ci(
                    res_trunc["dlogp_norm"].astype(np.float64),
                    res_full["dlogp_norm"].astype(np.float64),
                    n_boot=n_boot,
                    seed=("exp3_trunc_vs_full_dlogp", n_fit),
                    clusters=pair_clusters,
                    strata=pair_strata,
                )
                if len(test_pairs) >= 2
                else None
            )

            self_raw = float(res_self["summary"].get("acc_raw", 0.0))
            full_raw = float(res_full["summary"].get("acc_raw", 0.0))
            trunc_raw = float(res_trunc["summary"].get("acc_raw", 0.0))
            pca_raw = float(res_pca["summary"].get("acc_raw", 0.0))

            by_n_fit[str(n_fit)] = {
                "n_fit": int(n_fit),
                "n_both_known_in_prefix": n_bk_in_prefix,
                "pca_k_used": int(k_pca_eff),
                "geometry_lemma1": geom,
                "ratios": {
                    "rot_full_over_self_raw": (full_raw / self_raw) if self_raw > 0 else None,
                    "rot_trunc_over_self_raw": (trunc_raw / self_raw) if self_raw > 0 else None,
                    "pca256_over_self_raw": (pca_raw / self_raw) if self_raw > 0 else None,
                    "pca256_over_rot_full_raw": (pca_raw / full_raw) if full_raw > 0 else None,
                },
                "arms": arms_entry,
                "rot_trunc_vs_rot_full": trunc_vs_full,
                "band_vs_shuffled": band_vs_shuf,
            }

            print(
                f"[v4 EXP-3] N_fit={n_fit} (bk_in_prefix={n_bk_in_prefix}) | rho_span={geom['rho_span']:.4f} "
                f"| omega_A={geom['omega_A']:.3f} emp_leak={geom['emp_nullspace_leak']:.3f} "
                f"lemma1={geom['lemma1_pred_leak']:.3f} | raw full={full_raw:.3f} trunc={trunc_raw:.3f} "
                f"pca={pca_raw:.3f} (self={self_raw:.3f})"
            )

            # Integrated EXP-4c dark-memory check at N_fit in dark_n_fits (reusing matched-N map_shuf_n)
            if n_fit in dark_n_fits:
                dm_sum, dm_npz, dm_samp = _evaluate_dark_mem_block(
                    recipient,
                    adapter_B,
                    tok_B,
                    dark_facts,
                    dark_base_buf,
                    z_a_dark_t,
                    map_full,
                    map_trunc,
                    map_shuf_n,
                    l_B=l_B,
                    n_fit_tag=f"N{n_fit}",
                    batch_size=args.batch_size,
                    device=device,
                    n_boot=n_boot,
                )
                dark_mem_by_n[str(n_fit)] = dm_sum
                exp3_npz.update(dm_npz)
                exp3_dark_samples.extend(dm_samp)

        # Also record both_known-only Wave-1 anchor comparison (all both-known POOL_FIT facts)
        bk_only_summary: dict[str, Any] = {
            "n_fit_both_known_total": n_fit_bk_total,
            "n_fit_pool_total": n_fit_avail,
        }
        if n_fit_bk_total >= 4:
            za_bk = Z_A_fit_all[fit_bk_mask]
            zb_bk = Z_B_fit_all[fit_bk_mask]
            map_bk_full = fit_procrustes(za_bk, zb_bk, device=linalg_dev, truncate_to_sample_rank=False).to("cpu")
            map_bk_trunc = fit_procrustes(za_bk, zb_bk, device=linalg_dev, truncate_to_sample_rank=True).to("cpu")
            geom_bk = compute_lemma1_nullspace_metrics(
                za_bk, zb_bk, Z_A_test_np, Z_B_test_np, map_bk_full, map_bk_trunc, device=linalg_dev
            )
            res_bk_full = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_bk_full, mode="pk"),
                layer_B=l_B,
                condition_name="exp3_both_known_only_rot_full",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
            res_bk_trunc = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, map_bk_trunc, mode="pk"),
                layer_B=l_B,
                condition_name="exp3_both_known_only_rot_trunc",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
            bk_only_summary.update(
                {
                    "geometry_lemma1": geom_bk,
                    "rot_full": res_bk_full["summary"],
                    "rot_trunc": res_bk_trunc["summary"],
                }
            )
            for tag_bk, rbk in (("bk_only_rot_full", res_bk_full), ("bk_only_rot_trunc", res_bk_trunc)):
                for cm in CLEAN_MODES:
                    exp3_npz[f"exp3_{tag_bk}_{cm}"] = rbk["y_by_mode"][cm]
                exp3_npz[f"exp3_{tag_bk}_dlogp_norm"] = rbk["dlogp_norm"]

        if dark_facts:
            exp3_npz["dark_fact_ids"] = np.asarray([f.fact_id for f in dark_facts], dtype=str)
            exp3_npz["dark_relations"] = np.asarray([f.relation for f in dark_facts], dtype=str)
            exp3_npz["dark_spectral_class"] = np.asarray([spectral_class(f.relation) for f in dark_facts], dtype=str)

        exp3_summary = {
            "applicable": True,
            "l_A": l_A,
            "l_B": l_B,
            "d_A": d_A,
            "d_B": d_B,
            "n_eval_pairs": len(test_pairs),
            "n_fit_grid": n_fit_grid,
            "pca_k_used": int(pca_k_used),
            "self_swap": res_self["summary"],
            "shuffled_R": res_shuf["summary"],
            "by_n_fit": by_n_fit,
            "both_known_only_comparison": bk_only_summary,
            "exp4c_dark_mem": {
                "n_fit_evaluated": dark_n_fits,
                "n_dark_facts": len(dark_facts),
                "by_n_fit": dark_mem_by_n,
            },
        }
        atomic_save_npz(out_dir / "exp3_per_fact.npz", exp3_npz, compressed=True)
        atomic_write_jsonl(samples_dir / "exp3_swap_samples.jsonl", _sanitize_for_strict_json(exp3_samples))
        atomic_write_jsonl(samples_dir / "exp3_dark_mem_samples.jsonl", _sanitize_for_strict_json(exp3_dark_samples))

    # ------------------------------------------------------------------
    # EXP-4a, EXP-4b, EXP-4d (Dense Recipients Only; Auto-Skipped if MoE)
    # ------------------------------------------------------------------
    skip_reason = "moe_recipient_auto_skipped" if is_moe_B else "skipped_by_cli"
    exp4a_summary: dict[str, Any] = {"applicable": False, "reason": skip_reason}
    exp4b_summary: dict[str, Any] = {"applicable": False, "reason": skip_reason}
    exp4d_summary: dict[str, Any] = {"applicable": False, "reason": skip_reason}
    exp4_npz: dict[str, np.ndarray] = {}

    if run_exp4_effective:
        # Ensure we have self_swap + rot_full at e14_n_fit
        if cached_self_res is None:
            cached_self_res = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                z_b_test_t,
                layer_B=l_B,
                condition_name="exp4_self_swap",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )
        if cached_e14_map_full is None or cached_e14_rot_res is None:
            cached_e14_map_full = fit_procrustes(
                Z_A_fit_all[:e14_n_fit], Z_B_fit_all[:e14_n_fit], device=linalg_dev, truncate_to_sample_rank=False
            ).to("cpu")
            cached_e14_rot_res = evaluate_swap_with_dlogp_and_clean(
                recipient,
                adapter_B,
                tok_B,
                test_pairs,
                test_base_buf,
                map_key(z_a_test_t, cached_e14_map_full, mode="pk"),
                layer_B=l_B,
                condition_name=f"exp4_N{e14_n_fit}_rot_full",
                batch_size=args.batch_size,
                device=device,
                swap_at_ans_pos=False,
            )

        z_hat_e14 = map_key(z_a_test_t, cached_e14_map_full, mode="pk")
        mid_window = list(range(l_B + 1, min(L_B - 1, l_B + 5)))
        full_window = list(range(l_B + 1, L_B))
        rescue_layers = list(range(l_B + 1, min(L_B, l_B + 6)))
        if not mid_window or not full_window or not rescue_layers:
            raise ValueError(
                f"Invalid layer windows for l_B={l_B}, L_B={L_B}: "
                f"mid={mid_window}, full={full_window}, rescue={rescue_layers}"
            )
        if max(mid_window) > L_B - 2:
            raise AssertionError(f"mid_window {mid_window} must strictly exclude final layer L_B-1={L_B-1}")

        # Run EXP-4b FIRST so it captures ref_mlp_subj & swap_mlp_subj for EXP-4a in ONE pass!
        print(
            f"[v4 EXP-4b] Running unconfounded mid-window E1.3: mid={mid_window}, full={full_window}, N_fit={e14_n_fit}"
        )
        (
            exp4b_summary,
            e4b_npz,
            ref_mlp_subj,
            swap_mlp_subj_rescue,
            rel_mean_mlp_s,
        ) = run_exp4b_unconfounded_e13(
            adapter_B,
            tok_B,
            test_pairs,
            z_hat_e14,
            z_b_test_t,
            cached_e14_map_full.mu_B.cpu(),
            cached_e14_rot_res["y_by_mode"]["raw"],
            cached_e14_rot_res["y_by_mode"]["clean_no_bcd"],
            cached_e14_rot_res["dlogp_norm"],
            l_B=l_B,
            mid_window=mid_window,
            full_window=full_window,
            rescue_layers=rescue_layers,
            is_syn=is_syn,
            device=device,
        )
        exp4b_summary["e14_n_fit"] = int(e14_n_fit)
        exp4_npz.update(e4b_npz)

        # Run EXP-4a: Write-Space vs Hidden-Space Causal Rescue
        print(f"[v4 EXP-4a] Running write-space vs hidden-space E1.4 rescue: rescue_layers={rescue_layers}")
        rel_answers_all = build_candidate_pool_by_relation(facts)
        exp4a_summary, e4a_npz, e4a_samples = run_exp4a_write_space_rescue(
            adapter_B,
            tok_B,
            test_pairs,
            test_base_buf,
            z_hat_e14,
            cached_self_res["y_by_mode"]["raw"],
            cached_e14_rot_res["y_by_mode"]["raw"],
            ref_mlp_subj,
            swap_mlp_subj_rescue,
            rel_mean_mlp_s,
            rel_answers_all,
            l_B=l_B,
            rescue_layers=rescue_layers,
            max_rescue=int(args.max_rescue),
            is_syn=is_syn,
            device=device,
            n_boot=n_boot,
        )
        exp4a_summary["e14_n_fit"] = int(e14_n_fit)
        exp4_npz.update(e4a_npz)
        atomic_write_jsonl(samples_dir / "exp4a_e14_samples.jsonl", _sanitize_for_strict_json(e4a_samples))

        # Free intermediate MLP caches before EXP-4d
        del ref_mlp_subj, swap_mlp_subj_rescue, rel_mean_mlp_s
        gc.collect()

        # Run EXP-4d: Copy-Scissors Late-Layer Sweep
        if scissors_layers_B and donor_scissors_fit and donor_scissors_eval:
            scissors_cap = min(200, 16 if is_syn else 200)
            scissors_pairs = stratified_cap_pairs(
                test_pairs, scissors_cap, seed="keygraft_v4_exp4d_scissors", balance_type=True
            )
            scissors_base_buf = compute_base_pair_logps(
                recipient, tok_B, scissors_pairs, template="T0", batch_size=args.batch_size, device=device
            )
            # Capture Recipient B h_out at scissors_layers_B on fit_perm[:2000] + unique scissors targets
            sc_unique_fids = sorted({t.fact_id for _, t in scissors_pairs})
            sc_eval_facts = [fact_lookup[fid] for fid in sc_unique_fids]
            sc_recip_eval_idx_map = {f.fact_id: i for i, f in enumerate(sc_eval_facts)}
            print(
                f"[v4 EXP-4d] Running copy-scissors sweep: layers_B={scissors_layers_B}, "
                f"n_pairs={len(scissors_pairs)}, n_fit={n_fit_scissors}"
            )
            recip_scissors_fit = capture_hout_batched(
                recipient,
                tok_B,
                fit_perm[:n_fit_scissors],
                scissors_layers_B,
                template="T0",
                batch_size=args.batch_size,
                device=device,
            )
            recip_scissors_eval = capture_hout_batched(
                recipient,
                tok_B,
                sc_eval_facts,
                scissors_layers_B,
                template="T0",
                batch_size=args.batch_size,
                device=device,
            )
            exp4d_summary, e4d_npz, e4d_samples = run_exp4d_copy_scissors(
                recipient,
                adapter_B,
                tok_B,
                scissors_pairs,
                scissors_base_buf,
                donor_scissors_fit,
                donor_scissors_eval,
                recip_scissors_fit,
                recip_scissors_eval,
                donor_eval_idx_map,
                sc_recip_eval_idx_map,
                scissors_layer_pairs,
                batch_size=args.batch_size,
                device=device,
                n_boot=n_boot,
            )
            exp4_npz.update(e4d_npz)
            atomic_write_jsonl(samples_dir / "exp4d_scissors_samples.jsonl", _sanitize_for_strict_json(e4d_samples))

        if exp4_npz:
            atomic_save_npz(out_dir / "exp4_per_fact.npz", exp4_npz, compressed=True)

    # Free Recipient B completely
    free_model_vram(recipient)
    del adapter_B
    del recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t_start, 2)
    summary: dict[str, Any] = {
        "schema_version": "keygraft_v4_exp34_v1",
        "donor": donor_name,
        "recipient": recip_name,
        "donor_arch": donor_arch,
        "recipient_arch": recip_arch,
        "recipient_is_moe": is_moe_B,
        "L_A": L_A,
        "L_B": L_B,
        "d_A": d_A,
        "d_B": d_B,
        "l_A": l_A,
        "l_B": l_B,
        "dryrun_synthetic": is_syn,
        "dryrun_dtype": str(getattr(args, "dryrun_dtype", "float32")),
        "synthetic_moe": is_syn_moe,
        "synthetic_stratum_override": synthetic_stratum_override,
        "device": str(device),
        "linalg_device": str(linalg_dev),
        "elapsed_sec": elapsed,
        "dataset_summary": ds_summary,
        "drop_report": {
            "input_count": drop_report.get("input_count"),
            "kept_count": drop_report.get("kept_count"),
            "dropped_total": drop_report.get("dropped_total"),
        },
        "counts": {
            "pool_fit_perm": n_fit_avail,
            "pool_fit_both_known": n_fit_bk_total,
            "test_both_known": len(test_both_known),
            "test_eval_pairs": len(test_pairs),
            "test_dark_candidates": len(test_dark_candidates),
            "test_dark_eval": len(dark_facts),
        },
        "exp3_nfit_scaling": exp3_summary,
        "exp4a_write_space_rescue": exp4a_summary,
        "exp4b_unconfounded_e13_mid": exp4b_summary,
        "exp4d_copy_scissors": exp4d_summary,
    }
    atomic_write_json(out_dir / "v4_exp34_summary.json", _sanitize_for_strict_json(summary))
    print(f"[v4 EXP-3/4] DONE in {elapsed:.1f}s -> {out_dir / 'v4_exp34_summary.json'}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_v4_exp34(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
