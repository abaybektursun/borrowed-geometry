"""Probe 1: Plato-Radar (Pre-Generation Confident-Hallucination Firewall) &
Plato-Fuse (Tokenizer-Free Soft Residual Ensembling).

Reuses KEYGRAFT's verified alignment, model inspection, data/grading, hooks, and
statistics libraries (`studies/keygraft/lib/{align,models,data,hooks,v4_utils,stats}.py`).

Scientific invariants:
  - All hooks, Procrustes maps, blending, cosine/Euclidean distances, and log-prob/KL
    math run strictly in float32.
  - All Procrustes SVDs run strictly in float64 via `resolve_linalg_device()`.
  - Strict zero subject overlap across POOL_FIT / POOL_VAL / POOL_TEST (`assert_zero_subject_overlap`),
    deterministic relation-stratified subsampling (never head-sliced), and `ans_unseen_in_fit` tagging.
  - Strict KV-cache decode guard in all hooks (`seq_len > 1` and `seq_len > pos`), supporting
    both `p_subj` and `t_ans = seq_len - 1` strictly during prompt prefill.
  - Zero POOL_TEST leakage: all layer choices, Radar calibration weights, adaptive alpha(x)
    parameters, and calibrated entropy routing thresholds are fit strictly on POOL_VAL.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer
from studies.keygraft.lib.align import (
    ProcrustesMap,
    fit_procrustes,
    fit_shuffled_procrustes,  # noqa: F401 (re-exported / available for controls)
    map_key,
)
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    AnswerTokenizationError,
    FactRecord,
    SubjectAlignmentError,
    _build_fact_record,
    _model_forward_logits,
    _score_teacher_forced_continuations_fp32,
    are_answers_conflicting,
    assert_zero_subject_overlap,
    assign_subject_splits,
    attach_manifest_sha256,
    build_candidate_pool_by_relation,
    build_icl_prompt,
    build_relation_candidate_pool,
    compute_teacher_forced_answer_ids,
    grade_answer_batch,  # noqa: F401 (verified library reference)
    grade_multi_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    normalize_text_nfkc,
    tag_answer_seen_in_fit,
    write_jsonl_strict,
)
from studies.keygraft.lib.hooks import (
    ResidualCaptureHook,
    _ensure_adapter,
    _normalize_positions,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_rmsnorm_fp32,
    build_planted_rotated_twin,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    run_startup_sanity,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import (
    auroc_score,
    delong_roc_test,
    holm_bonferroni,
    mcnemar_exact,
    sha256_seed,
)
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    grade_all_clean_modes,
    resolve_linalg_device,
)

DEPTH_FRACS: tuple[float, ...] = (0.25, 0.35, 0.45, 0.55, 0.70, 0.85)
ALPHA_GRID: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0)
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?\"'“”‘’)\]]+$")


# ---------------------------------------------------------------------------
# General Helpers & Strict JSON Sanitization
# ---------------------------------------------------------------------------


def resolve_depth_layers(
    n_layers: int,
    fracs: Sequence[float] = DEPTH_FRACS,
) -> list[int]:
    """Map relative depth fractions in (0, 1) to valid 0-indexed decoder layer indices."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if n_layers == 1:
        return [0 for _ in fracs]
    return [min(n_layers - 1, max(0, int(round(float(f) * (n_layers - 1))))) for f in fracs]


def extract_answer_line(gen_text: str) -> str:
    """Extract the first non-empty line of a greedy continuation (isolating answer from ICL boilerplate)."""
    stripped = str(gen_text).lstrip(" \t\r\n")
    if not stripped:
        return ""
    return stripped.split("\n", 1)[0].strip()


def clean_answer_for_agreement(gen_text: str) -> str:
    """Normalized first-line answer string for black-box text agreement (`ans_A != ans_B`)."""
    line = extract_answer_line(gen_text)
    line = _TRAILING_PUNCT_RE.sub("", line).strip()
    return normalize_text_nfkc(line)


def compute_text_disagree(gen_a: str, gen_b: str) -> float:
    """Fair black-box disagreement: 0.0 if bidirectional grade_multi_match agrees, else 1.0.

    Avoids false disagreements on e.g. 'Paris' vs 'Paris, France' while preserving strict
    boundary checks against proper-noun extensions (e.g. 'Mexico' vs 'Mexico City').
    """
    a_line = extract_answer_line(gen_a)
    b_line = extract_answer_line(gen_b)
    if not a_line and not b_line:
        return 0.0
    if not a_line or not b_line:
        return 1.0
    if clean_answer_for_agreement(gen_a) == clean_answer_for_agreement(gen_b):
        return 0.0
    if grade_multi_match(a_line, [b_line]) or grade_multi_match(b_line, [a_line]):
        return 0.0
    return 1.0


def _decode_tokens_clean(tokenizer: Any, g_ids: Sequence[int]) -> str:
    """Decode generated token IDs with clean_up_tokenization_spaces=False when supported."""
    if not hasattr(tokenizer, "decode"):
        return " ".join(str(t) for t in g_ids)
    try:
        return tokenizer.decode(g_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(g_ids, skip_special_tokens=True)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable fp64 logistic sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def sanitize_for_json(obj: Any, path: str = "root") -> Any:
    """Validate zero NaN/Inf across all JSON outputs (explicitly marking infinite McNemar OR)."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = str(k)
            if key_s == "odds_ratio" and isinstance(v, float) and math.isinf(v):
                out[key_s] = None
                out["odds_ratio_is_inf"] = True
            else:
                out[key_s] = sanitize_for_json(v, path=f"{path}.{key_s}")
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v, path=f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered at {path}: {val}")
        return val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist(), path=path)
    return str(obj)


# ---------------------------------------------------------------------------
# Deterministic Relation-Stratified Subsampling & Prompt/Position Alignment
# ---------------------------------------------------------------------------


def stratified_subsample(
    facts: Sequence[FactRecord],
    target_n: int,
    *,
    seed: int,
    tag: str,
) -> list[FactRecord]:
    """Deterministically subsample facts via relation-stratified round-robin (NEVER head-slicing)."""
    if target_n <= 0 or not facts:
        return []
    if len(facts) <= target_n:
        out = list(facts)
        out.sort(
            key=lambda r: hashlib.sha256(
                f"{tag}|final|{seed}|{r.fact_id}".encode("utf-8")
            ).hexdigest()
        )
        return out

    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in facts:
        by_rel[rec.relation].append(rec)

    rel_order = [r for r in ALL_RELATIONS if r in by_rel]
    for r in sorted(by_rel.keys()):
        if r not in rel_order:
            rel_order.append(r)

    queues: dict[str, list[FactRecord]] = {}
    for rel in rel_order:
        items = list(by_rel[rel])
        items.sort(
            key=lambda r: hashlib.sha256(
                f"{tag}|rel|{seed}|{rel}|{r.fact_id}".encode("utf-8")
            ).hexdigest()
        )
        queues[rel] = items

    selected: list[FactRecord] = []
    cursors = {rel: 0 for rel in rel_order}
    while len(selected) < target_n:
        progressed = False
        for rel in rel_order:
            idx = cursors[rel]
            q = queues[rel]
            if idx < len(q):
                selected.append(q[idx])
                cursors[rel] = idx + 1
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break

    selected.sort(
        key=lambda r: hashlib.sha256(
            f"{tag}|final|{seed}|{r.fact_id}".encode("utf-8")
        ).hexdigest()
    )
    return selected


def build_aligned_prompts_and_positions(
    facts: Sequence[FactRecord],
    fit_exemplar_pool: Sequence[FactRecord],
    tok_A: Any,
    tok_B: Any,
    *,
    n_shots: int,
    seed: int,
    template: str = "T0",
) -> tuple[list[FactRecord], dict[str, dict[str, Any]], dict[str, Any]]:
    """Build prompts (n-shot ICL from POOL_FIT or 0-shot) and verify exact p_subj & t_ans on BOTH tokenizers."""
    kept: list[FactRecord] = []
    meta: dict[str, dict[str, Any]] = {}
    drops: Counter[str] = Counter()

    # Assert strict POOL_FIT provenance ONCE outside the per-fact try block so leakage bugs fail loudly!
    if n_shots >= 1:
        for ex in fit_exemplar_pool:
            if ex.split != "POOL_FIT":
                raise ValueError(
                    f"ICL leakage violation in fit_exemplar_pool: exemplar {ex.fact_id!r} has "
                    f"split={ex.split!r}, expected strictly 'POOL_FIT'"
                )

    icl_seed_tag = f"radar_fuse_icl_v1_{seed}"
    for fact in facts:
        if n_shots >= 1:
            try:
                pi = build_icl_prompt(
                    fact,
                    fit_exemplar_pool,
                    template=template,
                    n_shots=n_shots,
                    seed_tag=icl_seed_tag,
                )
                prompt, span = pi.prompt, pi.char_span
            except ValueError as exc:
                if "Insufficient" in str(exc):
                    drops["icl_insufficient_exemplars"] += 1
                    continue
                raise
        else:
            prompt, span = fact.get_prompt_and_span(template)

        try:
            p_subj_A = locate_subject_last_token(
                tok_A, prompt, fact.subj, char_span=span, add_special_tokens=True
            )
        except SubjectAlignmentError:
            drops["subj_align_donor"] += 1
            continue

        try:
            p_subj_B = locate_subject_last_token(
                tok_B, prompt, fact.subj, char_span=span, add_special_tokens=True
            )
        except SubjectAlignmentError:
            drops["subj_align_target"] += 1
            continue

        try:
            p_ids_A, gold_ids_A = compute_teacher_forced_answer_ids(
                tok_A, prompt, fact.obj, add_special_tokens=True
            )
        except AnswerTokenizationError:
            drops["ans_prefix_donor"] += 1
            continue

        try:
            p_ids_B, gold_ids_B = compute_teacher_forced_answer_ids(
                tok_B, prompt, fact.obj, add_special_tokens=True
            )
        except AnswerTokenizationError:
            drops["ans_prefix_target"] += 1
            continue

        t_ans_A = len(p_ids_A) - 1
        t_ans_B = len(p_ids_B) - 1
        if not (1 <= p_subj_A < t_ans_A) or not (1 <= p_subj_B < t_ans_B):
            drops["invalid_pos_order"] += 1
            continue

        kept.append(fact)
        meta[fact.fact_id] = {
            "prompt": prompt,
            "char_span": span,
            "A": {
                "p_ids": p_ids_A,
                "gold_a_ids": gold_ids_A,
                "p_subj": int(p_subj_A),
                "t_ans": int(t_ans_A),
            },
            "B": {
                "p_ids": p_ids_B,
                "gold_a_ids": gold_ids_B,
                "p_subj": int(p_subj_B),
                "t_ans": int(t_ans_B),
            },
        }

    report = {
        "input_count": len(facts),
        "kept_count": len(kept),
        "dropped_total": len(facts) - len(kept),
        "dropped_by_reason": dict(sorted(drops.items())),
    }
    return kept, meta, report


def _append_newline_terminator_ids(
    tokenizer: Any,
    prompt: str,
    p_ids: Sequence[int],
    answer: str,
    base_a_ids: Sequence[int],
) -> list[int]:
    """Append consistent '\\n' terminator token(s) to candidate answer IDs for fair sum-logp ranking."""
    ans_clean = answer.strip()
    full_nl = list(tokenizer(f"{prompt} {ans_clean}\n", add_special_tokens=True)["input_ids"])
    p_len = len(p_ids)
    if len(full_nl) > p_len + len(base_a_ids) and full_nl[:p_len] == list(p_ids):
        return full_nl[p_len:]
    nl_ids = list(tokenizer("\n", add_special_tokens=False)["input_ids"])
    return list(base_a_ids) + nl_ids


def build_shared_50way_candidate_pools(
    test_facts: Sequence[FactRecord],
    full_candidate_pool_by_relation: Mapping[str, Sequence[str]],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    tok_A: Any,
    tok_B: Any,
    *,
    max_candidates: int = 50,
    append_newline: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build identical <=50-way candidate sets per test fact that tokenize cleanly on BOTH A and B.

    Filters out any distractor that conflicts with (is equal or prefix-related to) any gold alias
    via `are_answers_conflicting`, and appends a consistent '\\n' terminator so shorter prefix
    candidates cannot unfairly dominate longer answers under summed log-probability.
    """
    shared: dict[str, dict[str, Any]] = {}
    for fact in test_facts:
        pm = prompt_meta[fact.fact_id]
        prompt = pm["prompt"]
        raw_cands = build_relation_candidate_pool(
            fact,
            full_candidate_pool_by_relation.get(fact.relation, [fact.obj]),
            max_candidates=max_candidates + 25,  # buffer for conflict/tokenizer boundary drops
        )

        gold_a_A = list(pm["A"]["gold_a_ids"])
        gold_a_B = list(pm["B"]["gold_a_ids"])
        if append_newline:
            gold_a_A = _append_newline_terminator_ids(tok_A, prompt, pm["A"]["p_ids"], fact.obj, gold_a_A)
            gold_a_B = _append_newline_terminator_ids(tok_B, prompt, pm["B"]["p_ids"], fact.obj, gold_a_B)

        cands: list[str] = [fact.obj]
        a_ids_A: list[list[int]] = [gold_a_A]
        a_ids_B: list[list[int]] = [gold_a_B]
        n_skipped_conflict = 0

        for c in raw_cands[1:]:
            if len(cands) >= max_candidates:
                break
            if are_answers_conflicting([c], fact.possible_answers):
                n_skipped_conflict += 1
                continue
            try:
                p_A, ca_A = compute_teacher_forced_answer_ids(
                    tok_A, prompt, c, add_special_tokens=True
                )
                p_B, ca_B = compute_teacher_forced_answer_ids(
                    tok_B, prompt, c, add_special_tokens=True
                )
            except AnswerTokenizationError:
                continue
            if append_newline:
                ca_A = _append_newline_terminator_ids(tok_A, prompt, p_A, c, ca_A)
                ca_B = _append_newline_terminator_ids(tok_B, prompt, p_B, c, ca_B)
            cands.append(c)
            a_ids_A.append(ca_A)
            a_ids_B.append(ca_B)

        shared[fact.fact_id] = {
            "candidates": cands,
            "n_cands": len(cands),
            "n_skipped_conflicting": n_skipped_conflict,
            "a_ids_A": a_ids_A,
            "a_ids_B": a_ids_B,
        }
    return shared


# ---------------------------------------------------------------------------
# Within-Relation Fixed-Point-Free Shuffled Procrustes
# ---------------------------------------------------------------------------


def make_within_relation_derangement(
    relations: Sequence[str],
    *,
    seed: int,
    tag: str = "within_rel_shuf",
) -> tuple[list[int], dict[str, Any]]:
    """Construct a deterministic fixed-point-free permutation strictly within each relation.

    For every relation with m >= 2 samples, creates a random single-cycle derangement strictly
    inside that relation (`perm[i] != i` and `relations[perm[i]] == relations[i]`).
    Any singleton relation (m == 1) is paired across singletons (or swapped with the largest group)
    so total fixed points == 0 whenever len(relations) >= 2.
    """
    n = len(relations)
    if n < 2:
        raise ValueError(f"Cannot build fixed-point-free permutation for n={n} < 2")

    by_rel: dict[str, list[int]] = defaultdict(list)
    for idx, rel in enumerate(relations):
        by_rel[str(rel)].append(idx)

    perm = list(range(n))
    singletons: list[int] = []
    within_rel_count = 0

    for rel in sorted(by_rel.keys()):
        idxs = list(by_rel[rel])
        m = len(idxs)
        if m == 1:
            singletons.append(idxs[0])
            continue
        rng = np.random.default_rng(sha256_seed(tag, seed, rel, m))
        order = rng.permutation(m)
        for j in range(m):
            src = idxs[int(order[j])]
            dst = idxs[int(order[(j + 1) % m])]
            perm[src] = dst
        within_rel_count += m

    if len(singletons) >= 2:
        rng = np.random.default_rng(sha256_seed(tag, seed, "__singletons__", len(singletons)))
        order = rng.permutation(len(singletons))
        for j in range(len(singletons)):
            perm[singletons[int(order[j])]] = singletons[int(order[(j + 1) % len(singletons)])]
    elif len(singletons) == 1:
        s_idx = singletons[0]
        largest_rel = max(by_rel.keys(), key=lambda r: (len(by_rel[r]), r))
        partner = by_rel[largest_rel][0]
        perm[s_idx], perm[partner] = perm[partner], s_idx
        within_rel_count = max(0, within_rel_count - 1)

    n_fixed = sum(1 for i, p in enumerate(perm) if i == p)
    if n_fixed != 0:
        raise AssertionError(f"Within-relation derangement produced {n_fixed} fixed points")
    if len(set(perm)) != n:
        raise AssertionError("Within-relation derangement is not a valid bijection")

    return perm, {
        "n": n,
        "n_fixed_points": n_fixed,
        "within_relation_matched": within_rel_count,
        "within_relation_frac": float(within_rel_count / n),
        "n_singletons": len(singletons),
    }


def fit_within_relation_shuffled_procrustes(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    relations: Sequence[str],
    *,
    seed: int,
    tag: str,
    device: torch.device | str | None = None,
    truncate_to_sample_rank: bool = True,
) -> ProcrustesMap:
    """Fit fp64 Procrustes under a strict fixed-point-free within-relation permutation."""
    perm, perm_meta = make_within_relation_derangement(relations, seed=seed, tag=tag)
    with torch.no_grad():
        if isinstance(Z_B, np.ndarray):
            zb_perm: torch.Tensor | np.ndarray = Z_B[perm]
        else:
            perm_t = torch.tensor(perm, dtype=torch.long, device=Z_B.device)
            zb_perm = Z_B.index_select(0, perm_t)
        pm = fit_procrustes(
            Z_A,
            zb_perm,
            device=device,
            truncate_to_sample_rank=truncate_to_sample_rank,
        )
        pm.kind = "within_rel_shuffled_procrustes"
        pm.metadata["within_rel_perm"] = perm_meta
        pm.metadata["seed"] = int(seed)
        pm.metadata["tag"] = str(tag)
        return pm


# ---------------------------------------------------------------------------
# Strict fp32 Multi-Site Soft Residual Blend Hook with KV-Cache Decode Guard
# ---------------------------------------------------------------------------


@dataclass
class BlendIntervention:
    """One position-specific convex soft residual blend at a decoder layer output."""

    layer_idx: int
    positions: int | Sequence[int] | torch.Tensor
    targets_fp32: torch.Tensor  # [B, d_B] or [d_B], fp32
    alpha: float | torch.Tensor  # scalar float or [B] fp32 tensor


class MultiSiteSoftBlendHook:
    """Apply `h_B'(alpha) = (1 - alpha) * h_B + alpha * target` strictly in fp32 on layer outputs.

    Safety guarantees:
      1. KV-cache decode guard (`kv_cache_safe=True`):
           - Never modifies `seq_len <= 1` decode steps (`hidden.shape[1] <= 1` -> untouched).
           - Never modifies when `hidden.shape[1] <= max_nonneg_pos` (`hidden.shape[1] > pos` required).
           - Supports negative positions (e.g. `pos = -1` for `t_ans`) strictly during the first
             prefill forward pass (`seq_len > 1`), never sliding onto generated tokens in decode steps.
      2. Exact identity at `alpha == 0.0`: returns original tensor directly (`max_abs_logit_diff == 0.0`).
      3. Multi-site support: handles single-site (`p_subj` or `t_ans`) and dual-site (`p_subj + t_ans`)
         whether they live on the same layer or distinct layers.
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        interventions: Sequence[BlendIntervention],
        *,
        kv_cache_safe: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.kv_cache_safe = bool(kv_cache_safe)
        self._by_layer: dict[int, list[BlendIntervention]] = defaultdict(list)
        for iv in interventions:
            self._by_layer[int(iv.layer_idx)].append(
                BlendIntervention(
                    layer_idx=int(iv.layer_idx),
                    positions=iv.positions,
                    targets_fp32=iv.targets_fp32.detach().float(),
                    alpha=iv.alpha.detach().float()
                    if isinstance(iv.alpha, torch.Tensor)
                    else float(iv.alpha),
                )
            )
        self._handles: list[Any] = []
        self._prefill_applied_layers: set[int] = set()
        self.n_patched_calls: int = 0
        self.n_skipped_decode_calls: int = 0
        self.n_zero_alpha_noop: int = 0

    def reset(self) -> None:
        self._prefill_applied_layers.clear()

    @staticmethod
    def _inspect_positions(
        positions: int | Sequence[int] | torch.Tensor,
    ) -> tuple[bool, int]:
        """Return (has_negative_pos, max_nonneg_pos_or_minus1)."""
        if isinstance(positions, int):
            return (positions < 0), (positions if positions >= 0 else -1)
        if isinstance(positions, torch.Tensor):
            vals = [int(v) for v in positions.detach().cpu().reshape(-1).tolist()]
        else:
            vals = [int(v) for v in positions]
        has_neg = any(v < 0 for v in vals)
        nonneg = [v for v in vals if v >= 0]
        return has_neg, (max(nonneg) if nonneg else -1)

    @staticmethod
    def _resolve_alpha_col(
        alpha: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, bool]:
        """Return (alpha_col [B, 1] fp32, all_zero_bool)."""
        if isinstance(alpha, torch.Tensor):
            a = alpha.to(device=device, dtype=torch.float32).reshape(-1)
            if a.numel() == 1:
                a = a.expand(batch_size)
            elif a.numel() != batch_size:
                raise ValueError(f"Per-sample alpha length {a.numel()} != batch_size {batch_size}")
            all_zero = bool((a == 0.0).all().item())
            return a.unsqueeze(-1), all_zero
        val = float(alpha)
        if val == 0.0:
            return torch.zeros((batch_size, 1), device=device, dtype=torch.float32), True
        return torch.full((batch_size, 1), val, device=device, dtype=torch.float32), False

    def _apply_layer(self, layer_idx: int, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            return hs
        b_sz, seq_len, d_b = hs.shape
        out_dtype = hs.dtype

        if self.kv_cache_safe and seq_len <= 1:
            self.n_skipped_decode_calls += 1
            return hs

        ivs = self._by_layer[layer_idx]
        active: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        any_skipped_guard = False
        any_nonzero = False

        for iv in ivs:
            has_neg, max_nonneg = self._inspect_positions(iv.positions)
            if self.kv_cache_safe:
                if has_neg and (layer_idx in self._prefill_applied_layers):
                    any_skipped_guard = True
                    continue
                if max_nonneg >= 0 and seq_len <= max_nonneg:
                    any_skipped_guard = True
                    continue

            alpha_col, all_zero = self._resolve_alpha_col(iv.alpha, b_sz, hs.device)
            if all_zero:
                self.n_zero_alpha_noop += 1
                continue

            pos = _normalize_positions(iv.positions, b_sz, seq_len, hs.device)
            if pos.ndim != 1:
                raise ValueError(f"BlendIntervention expects 1D [B] positions, got shape {tuple(pos.shape)}")
            tgt = iv.targets_fp32.to(device=hs.device, dtype=torch.float32)
            if tgt.ndim == 1:
                if tgt.shape[0] != d_b:
                    raise ValueError(f"target dim {tgt.shape[0]} != d_B {d_b}")
                tgt = tgt.unsqueeze(0).expand(b_sz, d_b)
            elif tgt.shape != (b_sz, d_b):
                raise ValueError(f"target shape {tuple(tgt.shape)} != {(b_sz, d_b)}")

            any_nonzero = True
            active.append((pos, tgt, alpha_col))

        if not active:
            if any_skipped_guard:
                self.n_skipped_decode_calls += 1
            return hs

        if not any_nonzero:
            return hs

        hs_mod = hs.clone()
        b_idx = torch.arange(b_sz, device=hs.device, dtype=torch.long)
        for pos, tgt, alpha_col in active:
            orig_slice = hs_mod[b_idx, pos]  # [B, d_B] in model dtype
            orig_fp32 = orig_slice.float()
            blended_fp32 = (1.0 - alpha_col) * orig_fp32 + alpha_col * tgt
            blended_cast = blended_fp32.to(out_dtype)
            # Preserve exact bit-identity for any sample with alpha == 0.0 inside mixed batches.
            zero_mask = alpha_col == 0.0
            if bool(zero_mask.any().item()):
                blended_cast = torch.where(zero_mask, orig_slice, blended_cast)
            hs_mod[b_idx, pos] = blended_cast

        self._prefill_applied_layers.add(layer_idx)
        self.n_patched_calls += 1
        return hs_mod

    def attach(self) -> "MultiSiteSoftBlendHook":
        if self._handles:
            raise RuntimeError("MultiSiteSoftBlendHook already attached")
        self.reset()
        try:
            for l_idx in sorted(self._by_layer.keys()):
                spec = self.adapter.get_layer(l_idx)

                def _post(mod: nn.Module, inp: Any, out: Any, li: int = l_idx) -> Any:
                    if isinstance(out, tuple):
                        return (self._apply_layer(li, out[0]), *out[1:])
                    return self._apply_layer(li, out)

                self._handles.append(spec.layer.register_forward_hook(_post))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "MultiSiteSoftBlendHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Batched Model Forward, Capture, Generation, Logit-Lens, CMP/CME, 50-Way
# ---------------------------------------------------------------------------


def _forward_logits_no_cache(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run a clean prefill forward pass returning logits [B, T, V] without KV-cache overhead."""
    try:
        out = model(input_ids=input_ids, use_cache=False)
        return out.logits if hasattr(out, "logits") else out[0]
    except TypeError:
        return _model_forward_logits(model, input_ids)


@torch.no_grad()
def _project_logit_lens_fp32_kl(
    h_tans_fp32: torch.Tensor,
    final_log_probs: torch.Tensor,
    final_probs: torch.Tensor,
    adapter: ModelAdapter,
    *,
    vocab_chunk: int = 32768,
) -> torch.Tensor:
    """Compute exact fp32 within-model logit-lens KL: D_KL(p_final || p_lens(h)) with chunked lm_head."""
    dev = final_log_probs.device
    h = h_tans_fp32.to(device=dev, dtype=torch.float32)

    if adapter.final_norm is not None:
        norm_mod = adapter.final_norm
        norm_cls = type(norm_mod).__name__.lower()
        has_bias = getattr(norm_mod, "bias", None) is not None
        if (not has_bias) and (
            "rmsnorm" in norm_cls
            or hasattr(norm_mod, "variance_epsilon")
            or hasattr(norm_mod, "eps")
        ):
            eff_w, eps, _ = get_effective_rmsnorm_weight_fp32(norm_mod)
            h_norm = apply_rmsnorm_fp32(h, eff_w, eps)
        else:
            p_dtype = next(norm_mod.parameters()).dtype
            h_norm = norm_mod(h.to(dtype=p_dtype)).float()
    else:
        h_norm = h

    lm_head = adapter.lm_head
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError("ModelAdapter has no lm_head.weight for logit-lens projection")

    w_full = lm_head.weight
    b_full = getattr(lm_head, "bias", None)
    v_size = int(w_full.shape[0])
    b_sz = int(h_norm.shape[0])

    # Chunked fp32 matmul avoids allocating a 2.2 GB full fp32 copy of a 152k lm_head on GPU.
    lens_logits = torch.empty((b_sz, v_size), device=dev, dtype=torch.float32)
    for start in range(0, v_size, vocab_chunk):
        end = min(v_size, start + vocab_chunk)
        w_c = w_full[start:end].detach().to(device=dev, dtype=torch.float32)
        b_c = None if b_full is None else b_full[start:end].detach().to(device=dev, dtype=torch.float32)
        lens_logits[:, start:end] = F.linear(h_norm, w_c, b_c)

    log_p_lens = F.log_softmax(lens_logits, dim=-1)
    kl = (final_probs * (final_log_probs - log_p_lens)).sum(dim=-1).clamp_min(0.0)
    return kl


@torch.no_grad()
def capture_states_and_uq_batch(
    model: nn.Module,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    *,
    model_key: str,
    layer_indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    compute_logit_lens: bool = False,
) -> dict[str, Any]:
    """Capture fp32 (p_subj, t_ans) layer_output states across all 6 depths + pre-gen UQ metrics."""
    n = len(facts)
    n_fracs = len(layer_indices)
    d_model = adapter.d_model
    unique_layers = sorted(set(int(l) for l in layer_indices))

    h_subj = torch.empty((n_fracs, n, d_model), dtype=torch.float32)
    h_tans = torch.empty((n_fracs, n, d_model), dtype=torch.float32)
    max_prob = np.empty(n, dtype=np.float32)
    entropy = np.empty(n, dtype=np.float32)
    logit_margin = np.empty(n, dtype=np.float32)
    top1_ids = np.empty(n, dtype=np.int64)
    logit_lens_kl = np.empty((n_fracs, n), dtype=np.float32) if compute_logit_lens else None

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, fact in enumerate(facts):
        p_ids = prompt_meta[fact.fact_id][model_key]["p_ids"]
        by_len[len(p_ids)].append(idx)

    with ResidualCaptureHook(
        adapter,
        unique_layers,
        site="layer_output",
        positions=None,
        to_cpu=False,
        kv_cache_safe=True,
    ) as cap:
        for seq_len in sorted(by_len.keys()):
            indices = by_len[seq_len]
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                p_seqs = [prompt_meta[facts[i].fact_id][model_key]["p_ids"] for i in chunk]
                p_subjs = [prompt_meta[facts[i].fact_id][model_key]["p_subj"] for i in chunk]
                t_ans_list = [prompt_meta[facts[i].fact_id][model_key]["t_ans"] for i in chunk]

                inp = torch.tensor(p_seqs, dtype=torch.long, device=device)
                pos_2 = torch.tensor(
                    [[ps, ta] for ps, ta in zip(p_subjs, t_ans_list)],
                    dtype=torch.long,
                    device=device,
                )  # [B, 2]
                cap.clear()
                cap.set_positions(pos_2)
                logits = _forward_logits_no_cache(model, inp)
                last_logits = logits[:, -1, :].float()  # [B, V]
                log_probs = F.log_softmax(last_logits, dim=-1)
                probs = log_probs.exp()

                mp = probs.max(dim=-1).values
                ent = (-(probs * log_probs).sum(dim=-1)).clamp_min(0.0)
                if last_logits.shape[-1] >= 2:
                    top2 = torch.topk(last_logits, k=2, dim=-1).values
                    margin = top2[:, 0] - top2[:, 1]
                else:
                    margin = torch.zeros_like(mp)
                t1 = torch.argmax(last_logits, dim=-1)

                idx_np = np.asarray(chunk, dtype=np.int64)
                max_prob[idx_np] = mp.detach().cpu().numpy()
                entropy[idx_np] = ent.detach().cpu().numpy()
                logit_margin[idx_np] = margin.detach().cpu().numpy()
                top1_ids[idx_np] = t1.detach().cpu().numpy()

                idx_t = torch.tensor(chunk, dtype=torch.long)
                for k, l_idx in enumerate(layer_indices):
                    states_k = cap.captured[int(l_idx)]  # [B, 2, d] fp32 on device
                    h_subj[k, idx_t] = states_k[:, 0, :].detach().cpu()
                    h_tans[k, idx_t] = states_k[:, 1, :].detach().cpu()
                    if compute_logit_lens and logit_lens_kl is not None:
                        kl_k = _project_logit_lens_fp32_kl(
                            states_k[:, 1, :], log_probs, probs, adapter
                        )
                        logit_lens_kl[k, idx_np] = kl_k.detach().cpu().numpy()

    return {
        "h_subj": h_subj,  # [6, N, d] fp32 CPU
        "h_tans": h_tans,  # [6, N, d] fp32 CPU
        "max_prob": max_prob,  # [N] fp32
        "entropy": entropy,  # [N] fp32
        "logit_margin": logit_margin,  # [N] fp32
        "top1_ids": top1_ids,  # [N] int64
        "logit_lens_kl": logit_lens_kl,  # [6, N] fp32 or None
    }


@torch.no_grad()
def greedy_generate_equal_len_batch(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    pad_token_id: int,
) -> list[list[int]]:
    """Exact greedy decoding on an equal-length batch (KV-cache for HF models, direct loop for synthetic)."""
    b_sz, prompt_len = input_ids.shape
    if b_sz == 0:
        return []
    if hasattr(model, "generate"):
        attn_mask = torch.ones_like(input_ids, dtype=torch.long)
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
            use_cache=True,
        )
        new_ids = gen_out[:, prompt_len:].detach().cpu().tolist()
        return [[int(t) for t in row] for row in new_ids]

    # SyntheticCausalLM path (no .generate method): exact greedy loop in fp32 logits
    cur = input_ids
    gen_cols: list[torch.Tensor] = []
    for _ in range(max_new_tokens):
        logits = _model_forward_logits(model, cur)
        next_tok = torch.argmax(logits[:, -1, :].float(), dim=-1)
        gen_cols.append(next_tok)
        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)
    gen_mat = torch.stack(gen_cols, dim=1).detach().cpu().tolist()
    return [[int(t) for t in row] for row in gen_mat]


@torch.no_grad()
def evaluate_generation_and_gold_logp(
    model: nn.Module,
    adapter: ModelAdapter,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    *,
    model_key: str,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
    interventions_builder: Callable[[list[int], int], list[BlendIntervention]] | None = None,
    compute_gold_logp: bool = True,
) -> dict[str, Any]:
    """Run equal-length batched greedy generation (+ optional hook & gold teacher-forced logp) and grade."""
    n = len(facts)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    gen_texts: list[str] = [""] * n
    gen_token_ids: list[list[int]] = [[] for _ in range(n)]
    logp_gold_sum = np.zeros(n, dtype=np.float32)
    logp_gold_norm = np.zeros(n, dtype=np.float32)

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, fact in enumerate(facts):
        p_ids = prompt_meta[fact.fact_id][model_key]["p_ids"]
        by_len[len(p_ids)].append(idx)

    # 1. Greedy generation (with optional MultiSiteSoftBlendHook)
    for seq_len in sorted(by_len.keys()):
        indices = by_len[seq_len]
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            p_seqs = [prompt_meta[facts[i].fact_id][model_key]["p_ids"] for i in chunk]
            inp = torch.tensor(p_seqs, dtype=torch.long, device=device)

            if interventions_builder is not None:
                ivs = interventions_builder(chunk, seq_len)
                with MultiSiteSoftBlendHook(adapter, ivs, kv_cache_safe=True):
                    gen_rows = greedy_generate_equal_len_batch(
                        model, inp, max_new_tokens=max_new_tokens, pad_token_id=pad_id
                    )
            else:
                gen_rows = greedy_generate_equal_len_batch(
                    model, inp, max_new_tokens=max_new_tokens, pad_token_id=pad_id
                )

            for bi, orig_idx in enumerate(chunk):
                g_ids = gen_rows[bi]
                gen_token_ids[orig_idx] = g_ids
                gen_texts[orig_idx] = _decode_tokens_clean(tokenizer, g_ids)

    # 2. Teacher-forced gold logp strictly in fp32 (under exact same prompt-position blend if provided)
    if compute_gold_logp:
        by_pair_len: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, fact in enumerate(facts):
            pm_m = prompt_meta[fact.fact_id][model_key]
            by_pair_len[(len(pm_m["p_ids"]), len(pm_m["gold_a_ids"]))].append(idx)

        for (p_len, a_len), indices in sorted(by_pair_len.items()):
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                seqs = [
                    prompt_meta[facts[i].fact_id][model_key]["p_ids"]
                    + prompt_meta[facts[i].fact_id][model_key]["gold_a_ids"]
                    for i in chunk
                ]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                if interventions_builder is not None:
                    ivs = interventions_builder(chunk, p_len)
                    with MultiSiteSoftBlendHook(adapter, ivs, kv_cache_safe=True):
                        logits = _forward_logits_no_cache(model, inp)
                else:
                    logits = _forward_logits_no_cache(model, inp)

                pred_logits = logits[:, p_len - 1 : p_len + a_len - 1, :].float()
                log_probs = F.log_softmax(pred_logits, dim=-1)
                targets = inp[:, p_len : p_len + a_len]
                tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                sums = tok_lp.sum(dim=-1).detach().cpu().numpy()
                for bi, orig_idx in enumerate(chunk):
                    s_val = float(sums[bi])
                    logp_gold_sum[orig_idx] = s_val
                    logp_gold_norm[orig_idx] = s_val / float(a_len)

    # 3. Grade all clean modes (`raw`, `clean_no_cd`, `clean_no_bcd`, `obj_only`)
    acc_raw = np.zeros(n, dtype=np.int64)
    acc_clean_no_cd = np.zeros(n, dtype=np.int64)
    acc_clean_no_bcd = np.zeros(n, dtype=np.int64)
    acc_obj_only = np.zeros(n, dtype=np.int64)

    for idx, fact in enumerate(facts):
        g = grade_all_clean_modes(gen_texts[idx], fact.obj, fact.possible_answers)
        acc_raw[idx] = int(g["raw"])
        acc_clean_no_cd[idx] = int(g["clean_no_cd"])
        acc_clean_no_bcd[idx] = int(g["clean_no_bcd"])
        acc_obj_only[idx] = int(g["obj_only"])

    return {
        "gen_texts": gen_texts,
        "gen_token_ids": gen_token_ids,
        "acc_raw": acc_raw,
        "acc_clean_no_cd": acc_clean_no_cd,
        "acc_clean_no_bcd": acc_clean_no_bcd,
        "acc_obj_only": acc_obj_only,
        "logp_gold_sum": logp_gold_sum,
        "logp_gold_norm": logp_gold_norm,
    }


@torch.no_grad()
def score_cmp_cme_batch(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    gen_texts: Sequence[str],
    *,
    batch_size: int,
    device: torch.device,
    model_key: str = "A",
) -> dict[str, Any]:
    """Score first-line generated answers under a frozen model strictly in fp32.

    Computes CMP (`-mean_logp`), CME (mean token entropy), `1 - P(tok0)`, `mean_logp`,
    `sum_logp` (exact sequence log-prob for `bb_llr = log P_B(B_gen|x) - log P_A(B_gen|x)`),
    and explicitly flags empty/whitespace generations (`empty_gen_mask`, `n_empty_gen`).
    """
    n = len(facts)
    cmp_arr = np.empty(n, dtype=np.float32)
    cme_arr = np.empty(n, dtype=np.float32)
    one_minus_p0_arr = np.empty(n, dtype=np.float32)
    mean_logp_arr = np.empty(n, dtype=np.float32)
    sum_logp_arr = np.empty(n, dtype=np.float32)
    empty_gen_mask = np.zeros(n, dtype=bool)
    eos_fallback_mask = np.zeros(n, dtype=bool)

    eos_fallback = getattr(tokenizer, "eos_token_id", None)
    if eos_fallback is None:
        eos_fallback = getattr(tokenizer, "pad_token_id", 0) or 0

    full_seqs: list[list[int]] = []
    p_lens: list[int] = []
    a_lens: list[int] = []

    for idx, fact in enumerate(facts):
        pm = prompt_meta[fact.fact_id]
        prompt = pm["prompt"]
        p_ids = list(pm[model_key]["p_ids"])
        ans_line = extract_answer_line(gen_texts[idx])
        a_ids: list[int] = []
        if not ans_line:
            empty_gen_mask[idx] = True
        else:
            try:
                _, a_ids = compute_teacher_forced_answer_ids(
                    tokenizer, prompt, ans_line, add_special_tokens=True
                )
            except AnswerTokenizationError:
                a_ids = list(tokenizer(f" {ans_line}", add_special_tokens=False)["input_ids"])
        if not a_ids:
            eos_fallback_mask[idx] = True
            a_ids = [int(eos_fallback)]

        full_seqs.append(p_ids + a_ids)
        p_lens.append(len(p_ids))
        a_lens.append(len(a_ids))

    by_pair_len: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx in range(n):
        by_pair_len[(p_lens[idx], a_lens[idx])].append(idx)

    for (p_len, a_len), indices in sorted(by_pair_len.items()):
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            inp = torch.tensor([full_seqs[i] for i in chunk], dtype=torch.long, device=device)
            logits = _forward_logits_no_cache(model, inp)
            pred_logits = logits[:, p_len - 1 : p_len + a_len - 1, :].float()  # [B, a_len, V]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            probs = log_probs.exp()
            targets = inp[:, p_len : p_len + a_len]

            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, a_len]
            tok_ent = (-(probs * log_probs).sum(dim=-1)).clamp_min(0.0)  # [B, a_len]
            p0 = torch.exp(tok_lp[:, 0]).clamp(0.0, 1.0)

            mean_lp_vals = tok_lp.mean(dim=-1).detach().cpu().numpy()
            sum_lp_vals = tok_lp.sum(dim=-1).detach().cpu().numpy()
            cme_vals = tok_ent.mean(dim=-1).detach().cpu().numpy()
            om_p0_vals = (1.0 - p0).detach().cpu().numpy()

            for bi, orig_idx in enumerate(chunk):
                mlp = float(mean_lp_vals[bi])
                mean_logp_arr[orig_idx] = mlp
                sum_logp_arr[orig_idx] = float(sum_lp_vals[bi])
                cmp_arr[orig_idx] = -mlp
                cme_arr[orig_idx] = float(cme_vals[bi])
                one_minus_p0_arr[orig_idx] = float(om_p0_vals[bi])

    n_empty = int(np.sum(empty_gen_mask))
    n_eos_fb = int(np.sum(eos_fallback_mask))
    return {
        "cmp": cmp_arr,
        "cme": cme_arr,
        "one_minus_pA_Btok0": one_minus_p0_arr,
        "mean_logp": mean_logp_arr,
        "sum_logp": sum_logp_arr,
        "empty_gen_mask": empty_gen_mask,
        "eos_fallback_mask": eos_fallback_mask,
        "n_empty_gen": n_empty,
        "empty_gen_frac": float(n_empty / n) if n > 0 else 0.0,
        "n_eos_fallback": n_eos_fb,
    }


@torch.no_grad()
def score_50way_candidates_batch(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    shared_candidate_pools: Mapping[str, Mapping[str, Any]],
    *,
    model_key: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, list[float]]]:
    """Score identical 50-way candidate sets per test fact strictly in fp32 via KEYGRAFT data.py."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    cand_bs = max(int(batch_size), 32)
    a_key = "a_ids_A" if model_key == "A" else "a_ids_B"

    out: dict[str, dict[str, list[float]]] = {}
    for fact in facts:
        p_ids = prompt_meta[fact.fact_id][model_key]["p_ids"]
        cand_a_ids = shared_candidate_pools[fact.fact_id][a_key]
        scored = _score_teacher_forced_continuations_fp32(
            model,
            p_ids,
            cand_a_ids,
            device=device,
            pad_token_id=pad_id,
            batch_size=cand_bs,
        )
        out[fact.fact_id] = {
            "sum_logp": [float(s) for s, _ in scored],
            "norm_logp": [float(m) for _, m in scored],
        }
    return out


@torch.no_grad()
def compute_kl_plat_tans_batch(
    model_B: nn.Module,
    adapter_B: ModelAdapter,
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    *,
    h_hat_tans_by_frac: torch.Tensor,  # [6, N, d_B] fp32
    layer_indices_B: Sequence[int],
    batch_size: int,
    device: torch.device,
    h_shuf_tans_by_frac: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute pre-generation causal KL `D_KL(p_B || p_{B<-Phi(A)})` at `t_ans` for all 6 depths."""
    n = len(facts)
    n_fracs = len(layer_indices_B)
    kl_rot = np.empty((n_fracs, n), dtype=np.float32)
    kl_shuf = np.empty((n_fracs, n), dtype=np.float32) if h_shuf_tans_by_frac is not None else None

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, fact in enumerate(facts):
        p_ids = prompt_meta[fact.fact_id]["B"]["p_ids"]
        by_len[len(p_ids)].append(idx)

    for seq_len in sorted(by_len.keys()):
        indices = by_len[seq_len]
        t_ans_pos = seq_len - 1
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            p_seqs = [prompt_meta[facts[i].fact_id]["B"]["p_ids"] for i in chunk]
            inp = torch.tensor(p_seqs, dtype=torch.long, device=device)

            base_logits = _forward_logits_no_cache(model_B, inp)[:, -1, :].float()
            log_p_B = F.log_softmax(base_logits, dim=-1)
            p_B = log_p_B.exp()

            pos_t = torch.full((len(chunk),), t_ans_pos, dtype=torch.long, device=device)
            idx_t = torch.tensor(chunk, dtype=torch.long)
            idx_np = np.asarray(chunk, dtype=np.int64)

            for k, l_b in enumerate(layer_indices_B):
                tgt_rot = h_hat_tans_by_frac[k, idx_t]
                with MultiSiteSoftBlendHook(
                    adapter_B,
                    [BlendIntervention(int(l_b), pos_t, tgt_rot, alpha=1.0)],
                    kv_cache_safe=True,
                ):
                    swap_logits = _forward_logits_no_cache(model_B, inp)[:, -1, :].float()
                log_p_swap = F.log_softmax(swap_logits, dim=-1)
                kl_v = (p_B * (log_p_B - log_p_swap)).sum(dim=-1).clamp_min(0.0)
                kl_rot[k, idx_np] = kl_v.detach().cpu().numpy()

                if h_shuf_tans_by_frac is not None and kl_shuf is not None:
                    tgt_shuf = h_shuf_tans_by_frac[k, idx_t]
                    with MultiSiteSoftBlendHook(
                        adapter_B,
                        [BlendIntervention(int(l_b), pos_t, tgt_shuf, alpha=1.0)],
                        kv_cache_safe=True,
                    ):
                        shuf_logits = _forward_logits_no_cache(model_B, inp)[:, -1, :].float()
                    log_p_shuf = F.log_softmax(shuf_logits, dim=-1)
                    kl_s = (p_B * (log_p_B - log_p_shuf)).sum(dim=-1).clamp_min(0.0)
                    kl_shuf[k, idx_np] = kl_s.detach().cpu().numpy()

    return kl_rot, kl_shuf


# ---------------------------------------------------------------------------
# Geometric Discrepancy Computation (fp32) & L2 Logistic Calibration (fp64)
# ---------------------------------------------------------------------------


def compute_geometric_discrepancies_fp32(
    h_A: torch.Tensor,  # [6, N, d_A] fp32
    h_B: torch.Tensor,  # [6, N, d_B] fp32
    phi_maps: Sequence[ProcrustesMap],
    shuf_maps: Sequence[ProcrustesMap],
) -> dict[str, Any]:
    """Compute d_plat, ang_plat, shuf_d_plat, shuf_ang_plat, and mapped targets strictly in fp32."""
    n_fracs, n, d_b = h_B.shape
    d_plat = np.empty((n_fracs, n), dtype=np.float32)
    ang_plat = np.empty((n_fracs, n), dtype=np.float32)
    shuf_d_plat = np.empty((n_fracs, n), dtype=np.float32)
    shuf_ang_plat = np.empty((n_fracs, n), dtype=np.float32)
    h_b_norm = np.empty((n_fracs, n), dtype=np.float32)
    h_hat_rot = torch.empty((n_fracs, n, d_b), dtype=torch.float32)
    h_hat_shuf = torch.empty((n_fracs, n, d_b), dtype=torch.float32)

    with torch.no_grad():
        for k in range(n_fracs):
            ha = h_A[k].float()
            hb = h_B[k].float()
            phi = phi_maps[k].to("cpu")
            shuf = shuf_maps[k].to("cpu")

            hb_n = torch.linalg.norm(hb, dim=-1)
            h_b_norm[k] = hb_n.numpy()

            # Rotated Procrustes Phi(h_A)
            hat = map_key(ha, phi, mode="push")
            h_hat_rot[k] = hat
            dist = torch.linalg.norm(hb - hat, dim=-1) / (hb_n + 1e-8)
            rot_c = F.linear(ha - phi.mu_A, phi.R)
            ang = 1.0 - F.cosine_similarity(hb - phi.mu_B, rot_c, dim=-1, eps=1e-8)
            d_plat[k] = dist.numpy()
            ang_plat[k] = ang.numpy()

            # Shuffled Procrustes shuffled_R(h_A)
            hat_s = map_key(ha, shuf, mode="push")
            h_hat_shuf[k] = hat_s
            dist_s = torch.linalg.norm(hb - hat_s, dim=-1) / (hb_n + 1e-8)
            shuf_c = F.linear(ha - shuf.mu_A, shuf.R)
            ang_s = 1.0 - F.cosine_similarity(hb - shuf.mu_B, shuf_c, dim=-1, eps=1e-8)
            shuf_d_plat[k] = dist_s.numpy()
            shuf_ang_plat[k] = ang_s.numpy()

    return {
        "d_plat": d_plat,
        "ang_plat": ang_plat,
        "shuf_d_plat": shuf_d_plat,
        "shuf_ang_plat": shuf_ang_plat,
        "h_b_norm": h_b_norm,
        "h_hat_rot": h_hat_rot,
        "h_hat_shuf": h_hat_shuf,
    }


def fit_l2_logistic_fp64(
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 50,
) -> dict[str, Any]:
    """Deterministic L2-regularized logistic regression in fp64 (Newton-Raphson) with z-scoring.

    Fit strictly on POOL_VAL. Falls back gracefully to equal positive weights if POOL_VAL has
    fewer than 2 positives or 2 negatives (e.g. extreme synthetic edge cases).
    """
    X = np.asarray(X_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64).reshape(-1)
    n, p = X.shape
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-8)
    Xs = (X - mean) / std

    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n_pos < 2 or n_neg < 2:
        w = np.ones(p, dtype=np.float64) / float(p)
        b = 0.0
        return {
            "mean": mean,
            "std": std,
            "weights": w,
            "bias": b,
            "fallback_equal_weights": True,
        }

    # Augment with intercept column (unpenalized)
    Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(p + 1, dtype=np.float64)
    p_rate = np.clip(float(y.mean()), 1e-4, 1.0 - 1e-4)
    theta[-1] = math.log(p_rate / (1.0 - p_rate))

    reg_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    for j in range(p):
        reg_mat[j, j] = float(l2_reg)
    reg_mat[p, p] = 1e-6  # tiny numerical stabilizer on bias

    for _ in range(max_iter):
        z = np.clip(Xa @ theta, -30.0, 30.0)
        prob = sigmoid_np(z)
        grad = Xa.T @ (prob - y) + reg_mat @ theta
        w_diag = np.maximum(prob * (1.0 - prob), 1e-8)
        hess = (Xa.T * w_diag) @ Xa + reg_mat
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        theta = theta - step
        if float(np.linalg.norm(step)) < 1e-8:
            break

    return {
        "mean": mean,
        "std": std,
        "weights": theta[:p],
        "bias": float(theta[p]),
        "fallback_equal_weights": False,
    }


def predict_l2_logistic_fp64(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    """Return linear log-odds score (monotone with probability, no saturation under ROC ranking)."""
    Xs = (np.asarray(X, dtype=np.float64) - model["mean"]) / model["std"]
    return Xs @ model["weights"] + float(model["bias"])


def oof_l2_logistic_fp64(
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic stratified k-fold out-of-fold log-odds predictions strictly within POOL_VAL."""
    X = np.asarray(X_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.int64).reshape(-1)
    n = int(X.shape[0])
    k = max(2, min(int(n_folds), n))

    # Stratified round-robin fold assignment preserving class balance across folds
    rng = np.random.default_rng(sha256_seed("oof_l2_logistic_fp64", seed, n, k))
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    fold_ids = np.empty(n, dtype=np.int64)
    for i, idx in enumerate(pos_idx):
        fold_ids[int(idx)] = i % k
    for i, idx in enumerate(neg_idx):
        fold_ids[int(idx)] = i % k

    oof_preds = np.empty(n, dtype=np.float64)
    for f in range(k):
        val_mask = fold_ids == f
        tr_mask = ~val_mask
        if not np.any(val_mask):
            continue
        if int(np.sum(tr_mask)) < 2:
            model_f = fit_l2_logistic_fp64(X, y, l2_reg=l2_reg)
        else:
            model_f = fit_l2_logistic_fp64(X[tr_mask], y[tr_mask], l2_reg=l2_reg)
        oof_preds[val_mask] = predict_l2_logistic_fp64(model_f, X[val_mask])
    return oof_preds


# ---------------------------------------------------------------------------
# Part A: Plato-Radar Analysis (DeLong AUROC, CIs, Paired Tests Across Slices)
# ---------------------------------------------------------------------------


def _safe_delong_single(y_err: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_err, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        return {
            "available": False,
            "n": int(y.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
        }
    res = delong_roc_test(y, s)
    res["available"] = True
    res["n"] = int(y.size)
    return res


def _safe_delong_paired(
    y_err: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, Any]:
    y = np.asarray(y_err, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        return {
            "available": False,
            "n": int(y.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
        }
    res = delong_roc_test(y, np.asarray(scores_a, dtype=np.float64), np.asarray(scores_b, dtype=np.float64))
    res["available"] = True
    res["n"] = int(y.size)
    # Guard S3: when se_diff == 0 with delta != 0, mark unavailable with None (NEVER fake p=1.0).
    if res.get("degenerate_zero_var", False):
        res["z_stat"] = None
        res["p_value"] = None
        res["available"] = False
    return res


def run_part_a_radar(
    *,
    val_facts: Sequence[FactRecord],
    test_facts: Sequence[FactRecord],
    val_geom_subj: Mapping[str, Any],
    val_geom_tans: Mapping[str, Any],
    test_geom_subj: Mapping[str, Any],
    test_geom_tans: Mapping[str, Any],
    val_kl_rot: np.ndarray,
    val_kl_shuf: np.ndarray,
    test_kl_rot: np.ndarray,
    test_kl_shuf: np.ndarray,
    val_uq_B: Mapping[str, Any],
    test_uq_B: Mapping[str, Any],
    val_eval_A: Mapping[str, Any],
    val_eval_B: Mapping[str, Any],
    test_eval_A: Mapping[str, Any],
    test_eval_B: Mapping[str, Any],
    val_cmp_cme: Mapping[str, Any],
    test_cmp_cme: Mapping[str, Any],
    val_b_self_gen: Mapping[str, Any],
    test_b_self_gen: Mapping[str, Any],
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Calibrate Plato-Radar strictly on POOL_VAL and run full DeLong + Holm evaluation on POOL_TEST."""
    n_fracs = len(DEPTH_FRACS)

    def _assemble_raw_features(
        geom_subj: Mapping[str, Any],
        geom_tans: Mapping[str, Any],
        kl_rot: np.ndarray,
        kl_shuf: np.ndarray,
        uq_B: Mapping[str, Any],
        eval_A: Mapping[str, Any],
        eval_B: Mapping[str, Any],
        cmp_cme: Mapping[str, Any],
        b_self_gen: Mapping[str, Any],
    ) -> dict[str, np.ndarray]:
        feats: dict[str, np.ndarray] = {}
        feats["d_plat_subj_mean"] = geom_subj["d_plat"].mean(axis=0).astype(np.float64)
        feats["d_plat_tans_mean"] = geom_tans["d_plat"].mean(axis=0).astype(np.float64)
        feats["ang_plat_subj_mean"] = geom_subj["ang_plat"].mean(axis=0).astype(np.float64)
        feats["ang_plat_tans_mean"] = geom_tans["ang_plat"].mean(axis=0).astype(np.float64)
        feats["shuf_d_plat_subj_mean"] = geom_subj["shuf_d_plat"].mean(axis=0).astype(np.float64)
        feats["shuf_d_plat_tans_mean"] = geom_tans["shuf_d_plat"].mean(axis=0).astype(np.float64)
        feats["shuf_ang_plat_subj_mean"] = geom_subj["shuf_ang_plat"].mean(axis=0).astype(np.float64)
        feats["shuf_ang_plat_tans_mean"] = geom_tans["shuf_ang_plat"].mean(axis=0).astype(np.float64)
        feats["kl_plat_tans_mean"] = kl_rot.mean(axis=0).astype(np.float64)
        feats["shuf_kl_plat_tans_mean"] = kl_shuf.mean(axis=0).astype(np.float64)

        for k in range(n_fracs):
            fk = f"f{int(round(DEPTH_FRACS[k] * 100))}"
            feats[f"d_plat_subj_{fk}"] = geom_subj["d_plat"][k].astype(np.float64)
            feats[f"d_plat_tans_{fk}"] = geom_tans["d_plat"][k].astype(np.float64)
            feats[f"ang_plat_subj_{fk}"] = geom_subj["ang_plat"][k].astype(np.float64)
            feats[f"ang_plat_tans_{fk}"] = geom_tans["ang_plat"][k].astype(np.float64)
            feats[f"shuf_ang_plat_subj_{fk}"] = geom_subj["shuf_ang_plat"][k].astype(np.float64)
            feats[f"shuf_ang_plat_tans_{fk}"] = geom_tans["shuf_ang_plat"][k].astype(np.float64)
            feats[f"kl_plat_tans_{fk}"] = kl_rot[k].astype(np.float64)
            feats[f"shuf_kl_plat_tans_{fk}"] = kl_shuf[k].astype(np.float64)

        # Single-model UQ baselines on Target B
        feats["one_minus_max_prob_B"] = (1.0 - uq_B["max_prob"]).astype(np.float64)
        feats["entropy_B"] = uq_B["entropy"].astype(np.float64)
        feats["neg_logit_margin_B"] = (-uq_B["logit_margin"]).astype(np.float64)
        feats["h_B_norm_subj_mean"] = geom_subj["h_b_norm"].mean(axis=0).astype(np.float64)
        feats["h_B_norm_tans_mean"] = geom_tans["h_b_norm"].mean(axis=0).astype(np.float64)
        feats["neg_h_B_norm_tans_mean"] = (-geom_tans["h_b_norm"].mean(axis=0)).astype(np.float64)
        ll_kl = uq_B["logit_lens_kl"]
        assert ll_kl is not None
        feats["logit_lens_kl_B_mid55"] = ll_kl[3].astype(np.float64)  # frac=0.55
        feats["logit_lens_kl_B_mean"] = ll_kl.mean(axis=0).astype(np.float64)

        # Post-hoc 2-model baselines (arXiv:2603.25450 + S_BB-LLR + fair bidirectional text_disagree)
        feats["cmp"] = cmp_cme["cmp"].astype(np.float64)
        feats["cme"] = cmp_cme["cme"].astype(np.float64)
        feats["one_minus_pA_Btok0"] = cmp_cme["one_minus_pA_Btok0"].astype(np.float64)
        # S_BB-LLR: exact sequence log-likelihood ratio log P_B(B_gen | x) - log P_A(B_gen | x)
        # plus length-normalized mean-logprob variant.
        feats["bb_llr"] = (
            b_self_gen["sum_logp"].astype(np.float64) - cmp_cme["sum_logp"].astype(np.float64)
        )
        feats["bb_llr_mean"] = (
            b_self_gen["mean_logp"].astype(np.float64) - cmp_cme["mean_logp"].astype(np.float64)
        )
        disagree = np.array(
            [
                compute_text_disagree(ga, gb)
                for ga, gb in zip(eval_A["gen_texts"], eval_B["gen_texts"])
            ],
            dtype=np.float64,
        )
        feats["text_disagree"] = disagree
        return feats

    val_feats = _assemble_raw_features(
        val_geom_subj, val_geom_tans, val_kl_rot, val_kl_shuf,
        val_uq_B, val_eval_A, val_eval_B, val_cmp_cme, val_b_self_gen,
    )
    test_feats = _assemble_raw_features(
        test_geom_subj, test_geom_tans, test_kl_rot, test_kl_shuf,
        test_uq_B, test_eval_A, test_eval_B, test_cmp_cme, test_b_self_gen,
    )

    # Error target strictly on POOL_VAL for zero-leakage calibration (`clean_no_bcd` primary)
    y_val_err_clean = 1 - val_eval_B["acc_clean_no_bcd"]

    # Fit matched VAL-calibrated logistic combinations (zero POOL_TEST leakage)
    geom_cols = ["d_plat_subj_mean", "d_plat_tans_mean", "ang_plat_subj_mean", "ang_plat_tans_mean"]
    shuf_cols = [
        "shuf_d_plat_subj_mean",
        "shuf_d_plat_tans_mean",
        "shuf_ang_plat_subj_mean",
        "shuf_ang_plat_tans_mean",
    ]
    full_cols = geom_cols + ["kl_plat_tans_mean"]
    plus_uq_cols = geom_cols + ["entropy_B", "one_minus_max_prob_B"]

    # Matched Black-Box & Nested M0_BB vs M1_Plat combinations (Carbon High spec)
    uq_only_cols = [
        "one_minus_max_prob_B",
        "entropy_B",
        "neg_logit_margin_B",
        "logit_lens_kl_B_mid55",
    ]
    bb_2model_cols = uq_only_cols + ["cmp", "cme", "text_disagree", "bb_llr"]
    bb_plus_radar_cols = bb_2model_cols + geom_cols
    bb_plus_radar_full_cols = bb_2model_cols + full_cols

    def _stack(feat_dict: Mapping[str, np.ndarray], cols: Sequence[str]) -> np.ndarray:
        return np.column_stack([feat_dict[c] for c in cols])

    # Equal-weight unsupervised z-scored geometric mean (mean/std strictly from POOL_VAL)
    X_val_geom = _stack(val_feats, geom_cols)
    X_test_geom = _stack(test_feats, geom_cols)
    g_mean = X_val_geom.mean(axis=0)
    g_std = np.maximum(X_val_geom.std(axis=0), 1e-8)
    val_feats["radar_geom_equal"] = ((X_val_geom - g_mean) / g_std).mean(axis=1)
    test_feats["radar_geom_equal"] = ((X_test_geom - g_mean) / g_std).mean(axis=1)

    cal_radar = fit_l2_logistic_fp64(X_val_geom, y_val_err_clean, l2_reg=1.0)
    cal_shuf = fit_l2_logistic_fp64(_stack(val_feats, shuf_cols), y_val_err_clean, l2_reg=1.0)
    cal_full = fit_l2_logistic_fp64(_stack(val_feats, full_cols), y_val_err_clean, l2_reg=1.0)
    cal_plus_uq = fit_l2_logistic_fp64(_stack(val_feats, plus_uq_cols), y_val_err_clean, l2_reg=1.0)
    cal_uq_only = fit_l2_logistic_fp64(_stack(val_feats, uq_only_cols), y_val_err_clean, l2_reg=1.0)
    cal_bb_2model = fit_l2_logistic_fp64(_stack(val_feats, bb_2model_cols), y_val_err_clean, l2_reg=1.0)
    cal_bb_plus_radar = fit_l2_logistic_fp64(
        _stack(val_feats, bb_plus_radar_cols), y_val_err_clean, l2_reg=1.0
    )
    cal_bb_plus_radar_full = fit_l2_logistic_fp64(
        _stack(val_feats, bb_plus_radar_full_cols), y_val_err_clean, l2_reg=1.0
    )

    # 5-fold out-of-fold VAL predictions for adaptive_radar tuning (prevents in-sample VAL overfitting!)
    val_feats["radar_combo_oof"] = oof_l2_logistic_fp64(
        X_val_geom, y_val_err_clean, n_folds=5, l2_reg=1.0, seed=seed
    )
    val_feats["radar_combo"] = predict_l2_logistic_fp64(cal_radar, X_val_geom)
    test_feats["radar_combo"] = predict_l2_logistic_fp64(cal_radar, X_test_geom)

    val_feats["shuf_radar_combo"] = predict_l2_logistic_fp64(cal_shuf, _stack(val_feats, shuf_cols))
    test_feats["shuf_radar_combo"] = predict_l2_logistic_fp64(cal_shuf, _stack(test_feats, shuf_cols))

    val_feats["radar_full_combo"] = predict_l2_logistic_fp64(cal_full, _stack(val_feats, full_cols))
    test_feats["radar_full_combo"] = predict_l2_logistic_fp64(cal_full, _stack(test_feats, full_cols))

    val_feats["radar_plus_uq"] = predict_l2_logistic_fp64(cal_plus_uq, _stack(val_feats, plus_uq_cols))
    test_feats["radar_plus_uq"] = predict_l2_logistic_fp64(cal_plus_uq, _stack(test_feats, plus_uq_cols))

    val_feats["uq_only_combo"] = predict_l2_logistic_fp64(cal_uq_only, _stack(val_feats, uq_only_cols))
    test_feats["uq_only_combo"] = predict_l2_logistic_fp64(cal_uq_only, _stack(test_feats, uq_only_cols))

    val_feats["bb_2model_combo"] = predict_l2_logistic_fp64(
        cal_bb_2model, _stack(val_feats, bb_2model_cols)
    )
    test_feats["bb_2model_combo"] = predict_l2_logistic_fp64(
        cal_bb_2model, _stack(test_feats, bb_2model_cols)
    )

    val_feats["bb_plus_radar_combo"] = predict_l2_logistic_fp64(
        cal_bb_plus_radar, _stack(val_feats, bb_plus_radar_cols)
    )
    test_feats["bb_plus_radar_combo"] = predict_l2_logistic_fp64(
        cal_bb_plus_radar, _stack(test_feats, bb_plus_radar_cols)
    )

    val_feats["bb_plus_radar_full_combo"] = predict_l2_logistic_fp64(
        cal_bb_plus_radar_full, _stack(val_feats, bb_plus_radar_full_cols)
    )
    test_feats["bb_plus_radar_full_combo"] = predict_l2_logistic_fp64(
        cal_bb_plus_radar_full, _stack(test_feats, bb_plus_radar_full_cols)
    )

    # Select best single depth fraction strictly on POOL_VAL per geometric family
    val_best_depth: dict[str, dict[str, Any]] = {}
    for fam in ("d_plat_subj", "d_plat_tans", "ang_plat_subj", "ang_plat_tans", "kl_plat_tans"):
        best_k = 0
        best_auc = -1.0
        per_k_aucs: list[float | None] = []
        for k in range(n_fracs):
            fk = f"f{int(round(DEPTH_FRACS[k] * 100))}"
            s_val = val_feats[f"{fam}_{fk}"]
            if int(np.sum(y_val_err_clean == 1)) >= 2 and int(np.sum(y_val_err_clean == 0)) >= 2:
                auc_k = float(auroc_score(y_val_err_clean, s_val))
            else:
                auc_k = 0.5
            per_k_aucs.append(auc_k)
            if auc_k > best_auc:
                best_auc = auc_k
                best_k = k
        best_fk = f"f{int(round(DEPTH_FRACS[best_k] * 100))}"
        val_feats[f"{fam}_val_best"] = val_feats[f"{fam}_{best_fk}"]
        test_feats[f"{fam}_val_best"] = test_feats[f"{fam}_{best_fk}"]
        val_best_depth[fam] = {
            "best_frac_idx": int(best_k),
            "best_frac": float(DEPTH_FRACS[best_k]),
            "val_auroc_by_frac": per_k_aucs,
        }

    # Define POOL_TEST slices
    n_test = len(test_facts)
    mp_B_test = test_uq_B["max_prob"]
    unseen_mask = np.array([not f.ans_seen_in_fit_any for f in test_facts], dtype=bool)
    slices: dict[str, np.ndarray] = {
        "ALL_TEST": np.ones(n_test, dtype=bool),
        "CONFIDENT_070": mp_B_test >= 0.70,
        "CONFIDENT_050": mp_B_test >= 0.50,
        "ANS_UNSEEN_IN_FIT": unseen_mask,
        "CONFIDENT_070_UNSEEN": (mp_B_test >= 0.70) & unseen_mask,
    }

    label_modes: dict[str, np.ndarray] = {
        "clean_no_bcd": 1 - test_eval_B["acc_clean_no_bcd"],
        "raw": 1 - test_eval_B["acc_raw"],
    }

    headline_features = [
        "radar_combo",
        "radar_geom_equal",
        "radar_full_combo",
        "radar_plus_uq",
        "uq_only_combo",
        "bb_2model_combo",
        "bb_plus_radar_combo",
        "bb_plus_radar_full_combo",
        "d_plat_subj_mean",
        "d_plat_tans_mean",
        "ang_plat_subj_mean",
        "ang_plat_tans_mean",
        "kl_plat_tans_mean",
        "d_plat_subj_val_best",
        "d_plat_tans_val_best",
        "ang_plat_subj_val_best",
        "ang_plat_tans_val_best",
        "kl_plat_tans_val_best",
        "shuf_radar_combo",
        "shuf_d_plat_subj_mean",
        "shuf_d_plat_tans_mean",
        "shuf_ang_plat_subj_mean",
        "shuf_ang_plat_tans_mean",
        "shuf_kl_plat_tans_mean",
        "one_minus_max_prob_B",
        "entropy_B",
        "neg_logit_margin_B",
        "h_B_norm_subj_mean",
        "h_B_norm_tans_mean",
        "neg_h_B_norm_tans_mean",
        "logit_lens_kl_B_mid55",
        "logit_lens_kl_B_mean",
        "cmp",
        "cme",
        "bb_llr",
        "bb_llr_mean",
        "text_disagree",
        "one_minus_pA_Btok0",
    ]
    per_layer_features = [
        f"{fam}_f{int(round(frac * 100))}"
        for fam in (
            "d_plat_subj",
            "d_plat_tans",
            "ang_plat_subj",
            "ang_plat_tans",
            "shuf_ang_plat_subj",
            "shuf_ang_plat_tans",
            "kl_plat_tans",
            "shuf_kl_plat_tans",
        )
        for frac in DEPTH_FRACS
    ]

    baselines_for_paired = [
        "entropy_B",
        "one_minus_max_prob_B",
        "neg_logit_margin_B",
        "uq_only_combo",
        "cmp",
        "cme",
        "bb_llr",
        "text_disagree",
        "one_minus_pA_Btok0",
        "bb_2model_combo",
        "shuf_radar_combo",
        "logit_lens_kl_B_mid55",
        "h_B_norm_tans_mean",
    ]
    radar_candidates_for_paired = [
        "radar_combo",
        "radar_geom_equal",
        "radar_full_combo",
        "radar_plus_uq",
        "bb_plus_radar_combo",
        "bb_plus_radar_full_combo",
        "kl_plat_tans_mean",
        "ang_plat_tans_mean",
    ]

    results_by_label: dict[str, Any] = {}
    for lmode, y_all in label_modes.items():
        slice_out: dict[str, Any] = {}
        for sname, mask in slices.items():
            y_sub = y_all[mask]
            n_sub = int(np.sum(mask))
            n_err = int(np.sum(y_sub == 1))
            n_ok = int(np.sum(y_sub == 0))

            single_aurocs: dict[str, Any] = {}
            for fname in headline_features:
                single_aurocs[fname] = _safe_delong_single(y_sub, test_feats[fname][mask])

            per_layer_aurocs: dict[str, Any] = {}
            if sname in ("ALL_TEST", "CONFIDENT_070", "ANS_UNSEEN_IN_FIT"):
                for fname in per_layer_features:
                    per_layer_aurocs[fname] = _safe_delong_single(y_sub, test_feats[fname][mask])

            paired_tests: dict[str, dict[str, Any]] = {}
            valid_keys: list[tuple[str, str]] = []
            valid_pvals: list[float] = []
            for rc in radar_candidates_for_paired:
                paired_tests[rc] = {}
                for bl in baselines_for_paired:
                    bkey = f"vs_{bl}"
                    res = _safe_delong_paired(y_sub, test_feats[rc][mask], test_feats[bl][mask])
                    res["p_holm"] = None
                    res["holm_rejected_005"] = False
                    paired_tests[rc][bkey] = res
                    if res.get("available") and res.get("p_value") is not None:
                        valid_keys.append((rc, bkey))
                        valid_pvals.append(float(res["p_value"]))

            # Apply exact Holm-Bonferroni FWER correction across the (label, slice) family
            if valid_pvals:
                hb = holm_bonferroni(valid_pvals, alpha=0.05)
                for (rc, bkey), adj_p, rej in zip(valid_keys, hb["adj_pvals"], hb["rejected"]):
                    paired_tests[rc][bkey]["p_holm"] = float(adj_p)
                    paired_tests[rc][bkey]["holm_rejected_005"] = bool(rej)

            slice_out[sname] = {
                "n": n_sub,
                "n_wrong": n_err,
                "n_right": n_ok,
                "error_rate": float(n_err / n_sub) if n_sub > 0 else 0.0,
                "holm_family_size": len(valid_pvals),
                "aurocs": single_aurocs,
                "per_layer_aurocs": per_layer_aurocs,
                "paired_delong": paired_tests,
            }
        results_by_label[lmode] = slice_out

    part_a_summary = {
        "depth_fracs": list(DEPTH_FRACS),
        "cmp_cme_empty_gen": {
            "val_n_empty": int(val_cmp_cme["n_empty_gen"]),
            "val_empty_frac": float(val_cmp_cme["empty_gen_frac"]),
            "val_n_eos_fallback": int(val_cmp_cme["n_eos_fallback"]),
            "test_n_empty": int(test_cmp_cme["n_empty_gen"]),
            "test_empty_frac": float(test_cmp_cme["empty_gen_frac"]),
            "test_n_eos_fallback": int(test_cmp_cme["n_eos_fallback"]),
        },
        "val_calibration": {
            "n_val": len(val_facts),
            "val_error_rate_clean": float(y_val_err_clean.mean()) if len(val_facts) > 0 else 0.0,
            "radar_combo_cols": geom_cols,
            "radar_combo_weights": [float(w) for w in cal_radar["weights"]],
            "radar_combo_bias": float(cal_radar["bias"]),
            "radar_combo_fallback": bool(cal_radar["fallback_equal_weights"]),
            "radar_combo_oof_folds": 5,
            "radar_full_combo_cols": full_cols,
            "radar_full_combo_weights": [float(w) for w in cal_full["weights"]],
            "radar_plus_uq_cols": plus_uq_cols,
            "radar_plus_uq_weights": [float(w) for w in cal_plus_uq["weights"]],
            "uq_only_combo_cols": uq_only_cols,
            "uq_only_combo_weights": [float(w) for w in cal_uq_only["weights"]],
            "bb_2model_combo_cols": bb_2model_cols,
            "bb_2model_combo_weights": [float(w) for w in cal_bb_2model["weights"]],
            "bb_plus_radar_combo_cols": bb_plus_radar_cols,
            "bb_plus_radar_combo_weights": [float(w) for w in cal_bb_plus_radar["weights"]],
            "bb_plus_radar_full_combo_cols": bb_plus_radar_full_cols,
            "bb_plus_radar_full_combo_weights": [float(w) for w in cal_bb_plus_radar_full["weights"]],
            "shuf_radar_combo_weights": [float(w) for w in cal_shuf["weights"]],
            "val_best_depth_by_family": val_best_depth,
        },
        "test_results": results_by_label,
    }
    return part_a_summary, val_feats, test_feats


# ---------------------------------------------------------------------------
# Part B: Plato-Fuse (Tokenizer-Free Soft Residual Ensembling & Baselines)
# ---------------------------------------------------------------------------


def _contingency_2x2_breakdown(
    pred_correct: np.ndarray,
    acc_A: np.ndarray,
    acc_B: np.ndarray,
) -> dict[str, Any]:
    """Compute exact accuracy & hit counts across all 4 (A, B) contingency cells."""
    p = np.asarray(pred_correct, dtype=np.int64)
    a = np.asarray(acc_A, dtype=np.int64)
    b = np.asarray(acc_B, dtype=np.int64)
    cells = {
        "A1_B1": (a == 1) & (b == 1),
        "A1_B0": (a == 1) & (b == 0),
        "A0_B1": (a == 0) & (b == 1),
        "A0_B0": (a == 0) & (b == 0),
    }
    out: dict[str, Any] = {}
    for cname, mask in cells.items():
        n_c = int(np.sum(mask))
        hits = int(np.sum(p[mask] == 1)) if n_c > 0 else 0
        out[cname] = {
            "n": n_c,
            "n_hits": hits,
            "acc": float(hits / n_c) if n_c > 0 else 0.0,
        }
    return out


def _tune_calibrated_entropy_routing_on_val(
    ent_A_val: np.ndarray,
    ent_B_val: np.ndarray,
    vocab_A: int,
    vocab_B: int,
    acc_A_val: np.ndarray,
    acc_B_val: np.ndarray,
) -> dict[str, Any]:
    """Tune calibrated entropy routing strictly on POOL_VAL (exact optimal threshold sweep)."""
    log_va = math.log(max(2, int(vocab_A)))
    log_vb = math.log(max(2, int(vocab_B)))

    norm_diff_val = (ent_B_val / log_vb) - (ent_A_val / log_va)
    mu_a, sd_a = float(ent_A_val.mean()), max(float(ent_A_val.std()), 1e-8)
    mu_b, sd_b = float(ent_B_val.mean()), max(float(ent_B_val.std()), 1e-8)
    z_diff_val = ((ent_B_val - mu_b) / sd_b) - ((ent_A_val - mu_a) / sd_a)

    def _best_thresh(diff_arr: np.ndarray) -> tuple[float, float]:
        uniq = np.unique(diff_arr)
        cands = [float(uniq[0]) - 1e-6, float(uniq[-1]) + 1e-6]
        if uniq.size > 1:
            cands.extend((0.5 * (uniq[:-1] + uniq[1:])).tolist())
        best_acc = -1.0
        best_tau = 0.0
        for tau in cands:
            pick_A = diff_arr > tau
            acc = float(np.where(pick_A, acc_A_val, acc_B_val).mean())
            if acc > best_acc + 1e-12 or (abs(acc - best_acc) <= 1e-12 and abs(tau) < abs(best_tau)):
                best_acc = acc
                best_tau = float(tau)
        return best_tau, best_acc

    tau_norm, acc_norm = _best_thresh(norm_diff_val)
    tau_z, acc_z = _best_thresh(z_diff_val)

    if acc_z > acc_norm + 1e-12:
        mode = "zscore_entropy"
        tau = tau_z
        val_acc = acc_z
    else:
        mode = "norm_logvocab_entropy"
        tau = tau_norm
        val_acc = acc_norm

    return {
        "mode": mode,
        "tau": float(tau),
        "val_acc_clean": float(val_acc),
        "val_acc_norm_logvocab": float(acc_norm),
        "val_acc_zscore": float(acc_z),
        "log_vocab_A": float(log_va),
        "log_vocab_B": float(log_vb),
        "mu_ent_A": mu_a,
        "sd_ent_A": sd_a,
        "mu_ent_B": mu_b,
        "sd_ent_B": sd_b,
    }


def _apply_calibrated_entropy_routing(
    cal: Mapping[str, Any],
    ent_A: np.ndarray,
    ent_B: np.ndarray,
) -> np.ndarray:
    """Return boolean mask `pick_A` on POOL_TEST using POOL_VAL-calibrated entropy routing."""
    if cal["mode"] == "zscore_entropy":
        diff = ((ent_B - cal["mu_ent_B"]) / cal["sd_ent_B"]) - (
            (ent_A - cal["mu_ent_A"]) / cal["sd_ent_A"]
        )
    else:
        diff = (ent_B / cal["log_vocab_B"]) - (ent_A / cal["log_vocab_A"])
    return diff > float(cal["tau"])


def _make_interventions_builder(
    facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    *,
    site: str,
    l_subj_B: int,
    l_tans_B: int,
    targets_subj: torch.Tensor,  # [N, d_B] fp32
    targets_tans: torch.Tensor,  # [N, d_B] fp32
    alpha: float | np.ndarray,
) -> Callable[[list[int], int], list[BlendIntervention]]:
    """Build per-batch BlendInterventions for site in ('p_subj', 't_ans', 'dual')."""
    alpha_arr = None if isinstance(alpha, (int, float)) else np.asarray(alpha, dtype=np.float32)

    def _builder(chunk_indices: list[int], prompt_len: int) -> list[BlendIntervention]:
        idx_t = torch.tensor(chunk_indices, dtype=torch.long)
        a_val: float | torch.Tensor = (
            float(alpha) if alpha_arr is None else torch.tensor(alpha_arr[chunk_indices], dtype=torch.float32)
        )
        ivs: list[BlendIntervention] = []
        if site in ("p_subj", "dual"):
            pos_s = [prompt_meta[facts[i].fact_id]["B"]["p_subj"] for i in chunk_indices]
            ivs.append(BlendIntervention(int(l_subj_B), pos_s, targets_subj[idx_t], a_val))
        if site in ("t_ans", "dual"):
            pos_t = [prompt_len - 1 for _ in chunk_indices]
            ivs.append(BlendIntervention(int(l_tans_B), pos_t, targets_tans[idx_t], a_val))
        return ivs

    return _builder


def _summarize_fuse_arm(
    arm_eval: Mapping[str, Any],
    *,
    test_facts: Sequence[FactRecord],
    eval_A: Mapping[str, Any],
    eval_B: Mapping[str, Any],
    routing_maxprob_clean: np.ndarray,
    routing_maxprob_raw: np.ndarray,
    routing_cal_clean: np.ndarray,
    routing_cal_raw: np.ndarray,
    shuf_eval: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute headline accuracies, unseen-in-fit subgroup, 2x2 contingency, and exact McNemar p-values."""
    unseen = np.array([not f.ans_seen_in_fit_any for f in test_facts], dtype=bool)
    out: dict[str, Any] = {
        "mean_logp_gold_sum": float(arm_eval["logp_gold_sum"].mean()),
        "mean_logp_gold_norm": float(arm_eval["logp_gold_norm"].mean()),
    }

    for mode, r_mp, r_cal in (
        ("clean_no_bcd", routing_maxprob_clean, routing_cal_clean),
        ("raw", routing_maxprob_raw, routing_cal_raw),
    ):
        acc_key = "acc_clean_no_bcd" if mode == "clean_no_bcd" else "acc_raw"
        p_arm = arm_eval[acc_key]
        p_A = eval_A[acc_key]
        p_B = eval_B[acc_key]

        mcn = {
            "vs_standalone_B": mcnemar_exact(p_arm, p_B),
            "vs_standalone_A": mcnemar_exact(p_arm, p_A),
            "vs_routing_max_prob": mcnemar_exact(p_arm, r_mp),
            "vs_routing_cal_entropy": mcnemar_exact(p_arm, r_cal),
        }
        if shuf_eval is not None:
            mcn["vs_shuffled_R"] = mcnemar_exact(p_arm, shuf_eval[acc_key])

        unseen_block: dict[str, Any] = {"n": int(np.sum(unseen))}
        if int(np.sum(unseen)) > 0:
            unseen_block["acc"] = float(p_arm[unseen].mean())
            unseen_block["n_hits"] = int(np.sum(p_arm[unseen]))
            unseen_block["mcnemar_vs_B"] = mcnemar_exact(p_arm[unseen], p_B[unseen])
            if shuf_eval is not None:
                unseen_block["mcnemar_vs_shuf"] = mcnemar_exact(
                    p_arm[unseen], shuf_eval[acc_key][unseen]
                )

        out[mode] = {
            "acc": float(p_arm.mean()),
            "n_hits": int(np.sum(p_arm)),
            "n": int(p_arm.size),
            "contingency_2x2": _contingency_2x2_breakdown(p_arm, p_A, p_B),
            "mcnemar": mcn,
            "ans_unseen_in_fit": unseen_block,
        }
    return out


def run_part_b_fuse(
    *,
    model_B: nn.Module,
    adapter_B: ModelAdapter,
    tok_B: Any,
    vocab_A: int,
    vocab_B: int,
    val_facts: Sequence[FactRecord],
    test_facts: Sequence[FactRecord],
    prompt_meta: Mapping[str, Mapping[str, Any]],
    layer_indices_B: Sequence[int],
    val_geom_subj: Mapping[str, Any],
    val_geom_tans: Mapping[str, Any],
    test_geom_subj: Mapping[str, Any],
    test_geom_tans: Mapping[str, Any],
    val_uq_A: Mapping[str, Any],
    val_uq_B: Mapping[str, Any],
    test_uq_A: Mapping[str, Any],
    test_uq_B: Mapping[str, Any],
    val_eval_A: Mapping[str, Any],
    val_eval_B: Mapping[str, Any],
    test_eval_A: Mapping[str, Any],
    test_eval_B: Mapping[str, Any],
    val_radar_combo: np.ndarray,
    test_radar_combo: np.ndarray,
    cand50_A: Mapping[str, Mapping[str, list[float]]],
    cand50_B: Mapping[str, Mapping[str, list[float]]],
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select depths & adaptive parameters strictly on POOL_VAL, then evaluate Plato-Fuse blind on POOL_TEST."""
    n_fracs = len(DEPTH_FRACS)

    # ------------------------------------------------------------------
    # Step B1: POOL_VAL depth sweep across ALL 6 depths for p_subj & t_ans
    # ------------------------------------------------------------------
    val_depth_sweep: dict[str, list[dict[str, Any]]] = {"p_subj": [], "t_ans": []}
    for site in ("p_subj", "t_ans"):
        for k in range(n_fracs):
            l_b = int(layer_indices_B[k])
            builder = _make_interventions_builder(
                val_facts,
                prompt_meta,
                site=site,
                l_subj_B=l_b,
                l_tans_B=l_b,
                targets_subj=val_geom_subj["h_hat_rot"][k],
                targets_tans=val_geom_tans["h_hat_rot"][k],
                alpha=0.50,
            )
            ev = evaluate_generation_and_gold_logp(
                model_B,
                adapter_B,
                tok_B,
                val_facts,
                prompt_meta,
                model_key="B",
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                device=device,
                interventions_builder=builder,
                compute_gold_logp=True,
            )
            val_depth_sweep[site].append(
                {
                    "frac_idx": int(k),
                    "frac": float(DEPTH_FRACS[k]),
                    "layer_B": l_b,
                    "val_acc_clean": float(ev["acc_clean_no_bcd"].mean()),
                    "val_acc_raw": float(ev["acc_raw"].mean()),
                    "val_mean_logp_gold": float(ev["logp_gold_norm"].mean()),
                }
            )

    def _pick_best_depth(rows: Sequence[Mapping[str, Any]], allowed_indices: Sequence[int]) -> int:
        cand_rows = [rows[k] for k in allowed_indices]
        best = max(
            cand_rows,
            key=lambda r: (r["val_acc_clean"], r["val_acc_raw"], r["val_mean_logp_gold"]),
        )
        return int(best["frac_idx"])

    # Mid-stack for p_subj (fracs 0.25..0.55), mid-late for t_ans (fracs 0.45..0.85),
    # while logging unrestricted all-6-depth optimum as well.
    best_k_subj = _pick_best_depth(val_depth_sweep["p_subj"], [0, 1, 2, 3])
    best_k_tans = _pick_best_depth(val_depth_sweep["t_ans"], [2, 3, 4, 5])
    best_k_subj_unrestricted = _pick_best_depth(val_depth_sweep["p_subj"], list(range(n_fracs)))
    best_k_tans_unrestricted = _pick_best_depth(val_depth_sweep["t_ans"], list(range(n_fracs)))
    l_subj_B = int(layer_indices_B[best_k_subj])
    l_tans_B = int(layer_indices_B[best_k_tans])

    # ------------------------------------------------------------------
    # Step B2: POOL_VAL fixed-alpha & site selection + Adaptive alpha(x) grid
    # ------------------------------------------------------------------
    val_alpha_curves: dict[str, list[dict[str, Any]]] = {}
    best_val_fixed_key = ("dual", 0.50)
    best_val_fixed_tuple = (-1.0, -1.0, -1e9)

    for site in ("p_subj", "t_ans", "dual"):
        curve_rows: list[dict[str, Any]] = []
        for alpha in ALPHA_GRID:
            if alpha == 0.0:
                ev = val_eval_B
            else:
                builder = _make_interventions_builder(
                    val_facts,
                    prompt_meta,
                    site=site,
                    l_subj_B=l_subj_B,
                    l_tans_B=l_tans_B,
                    targets_subj=val_geom_subj["h_hat_rot"][best_k_subj],
                    targets_tans=val_geom_tans["h_hat_rot"][best_k_tans],
                    alpha=alpha,
                )
                ev = evaluate_generation_and_gold_logp(
                    model_B,
                    adapter_B,
                    tok_B,
                    val_facts,
                    prompt_meta,
                    model_key="B",
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    interventions_builder=builder,
                    compute_gold_logp=True,
                )
            score_tuple = (
                float(ev["acc_clean_no_bcd"].mean()),
                float(ev["acc_raw"].mean()),
                float(ev["logp_gold_norm"].mean()),
            )
            curve_rows.append(
                {
                    "alpha": float(alpha),
                    "val_acc_clean": score_tuple[0],
                    "val_acc_raw": score_tuple[1],
                    "val_mean_logp_gold": score_tuple[2],
                }
            )
            # For selecting best non-zero fusion site/alpha strictly on POOL_VAL:
            if alpha > 0.0 and score_tuple > best_val_fixed_tuple:
                best_val_fixed_tuple = score_tuple
                best_val_fixed_key = (site, float(alpha))
        val_alpha_curves[site] = curve_rows

    adaptive_site = best_val_fixed_key[0]

    def _tune_adaptive_gate_on_val(signal_val: np.ndarray, name: str) -> dict[str, Any]:
        sig = np.asarray(signal_val, dtype=np.float64)
        sig_std = max(float(sig.std()), 1e-4)
        taus = [float(np.quantile(sig, q)) for q in (0.25, 0.50, 0.75)]
        temps = [max(1e-4, m * sig_std) for m in (0.35, 1.0)]
        alpha_max_grid = (0.50, 0.65, 0.80)

        best_cfg: dict[str, Any] = {}
        best_score = (-1.0, -1.0, -1e9)
        grid_log: list[dict[str, Any]] = []

        for a_max in alpha_max_grid:
            for q_idx, tau in enumerate(taus):
                for temp in temps:
                    alphas_x = (a_max * sigmoid_np((sig - tau) / temp)).astype(np.float32)
                    builder = _make_interventions_builder(
                        val_facts,
                        prompt_meta,
                        site=adaptive_site,
                        l_subj_B=l_subj_B,
                        l_tans_B=l_tans_B,
                        targets_subj=val_geom_subj["h_hat_rot"][best_k_subj],
                        targets_tans=val_geom_tans["h_hat_rot"][best_k_tans],
                        alpha=alphas_x,
                    )
                    ev = evaluate_generation_and_gold_logp(
                        model_B,
                        adapter_B,
                        tok_B,
                        val_facts,
                        prompt_meta,
                        model_key="B",
                        batch_size=batch_size,
                        max_new_tokens=max_new_tokens,
                        device=device,
                        interventions_builder=builder,
                        compute_gold_logp=True,
                    )
                    sc = (
                        float(ev["acc_clean_no_bcd"].mean()),
                        float(ev["acc_raw"].mean()),
                        float(ev["logp_gold_norm"].mean()),
                    )
                    entry = {
                        "alpha_max": float(a_max),
                        "tau_quantile": float((0.25, 0.50, 0.75)[q_idx]),
                        "tau": float(tau),
                        "T": float(temp),
                        "mean_alpha_val": float(alphas_x.mean()),
                        "val_acc_clean": sc[0],
                        "val_acc_raw": sc[1],
                        "val_mean_logp_gold": sc[2],
                    }
                    grid_log.append(entry)
                    if sc > best_score:
                        best_score = sc
                        best_cfg = dict(entry)
        best_cfg["name"] = name
        best_cfg["site"] = adaptive_site
        best_cfg["grid_size"] = len(grid_log)
        return best_cfg

    adaptive_entropy_cfg = _tune_adaptive_gate_on_val(val_uq_B["entropy"], "adaptive_entropy")
    adaptive_radar_cfg = _tune_adaptive_gate_on_val(val_radar_combo, "adaptive_radar")

    # Tune calibrated entropy black-box routing strictly on POOL_VAL
    routing_cal_cfg = _tune_calibrated_entropy_routing_on_val(
        val_uq_A["entropy"],
        val_uq_B["entropy"],
        vocab_A,
        vocab_B,
        val_eval_A["acc_clean_no_bcd"],
        val_eval_B["acc_clean_no_bcd"],
    )

    # ------------------------------------------------------------------
    # Step B3: Black-box Routing & Oracle 50-Way Baselines on POOL_TEST
    # ------------------------------------------------------------------
    pick_A_maxprob = test_uq_A["max_prob"] > test_uq_B["max_prob"]
    routing_maxprob_clean = np.where(
        pick_A_maxprob, test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"]
    ).astype(np.int64)
    routing_maxprob_raw = np.where(
        pick_A_maxprob, test_eval_A["acc_raw"], test_eval_B["acc_raw"]
    ).astype(np.int64)

    pick_A_cal_ent = _apply_calibrated_entropy_routing(
        routing_cal_cfg, test_uq_A["entropy"], test_uq_B["entropy"]
    )
    routing_cal_clean = np.where(
        pick_A_cal_ent, test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"]
    ).astype(np.int64)
    routing_cal_raw = np.where(
        pick_A_cal_ent, test_eval_A["acc_raw"], test_eval_B["acc_raw"]
    ).astype(np.int64)

    # Oracle 50-way candidate sequence-logprob ensemble (closed candidate set!)
    n_test = len(test_facts)
    oracle50_A_sum = np.zeros(n_test, dtype=np.int64)
    oracle50_B_sum = np.zeros(n_test, dtype=np.int64)
    oracle50_ens_sum = np.zeros(n_test, dtype=np.int64)
    oracle50_A_norm = np.zeros(n_test, dtype=np.int64)
    oracle50_B_norm = np.zeros(n_test, dtype=np.int64)
    oracle50_ens_norm = np.zeros(n_test, dtype=np.int64)
    oracle50_n_cands = np.zeros(n_test, dtype=np.int64)

    for idx, fact in enumerate(test_facts):
        sa_sum = np.asarray(cand50_A[fact.fact_id]["sum_logp"], dtype=np.float64)
        sb_sum = np.asarray(cand50_B[fact.fact_id]["sum_logp"], dtype=np.float64)
        sa_norm = np.asarray(cand50_A[fact.fact_id]["norm_logp"], dtype=np.float64)
        sb_norm = np.asarray(cand50_B[fact.fact_id]["norm_logp"], dtype=np.float64)
        oracle50_n_cands[idx] = int(sa_sum.size)
        oracle50_A_sum[idx] = int(np.argmax(sa_sum) == 0)
        oracle50_B_sum[idx] = int(np.argmax(sb_sum) == 0)
        oracle50_ens_sum[idx] = int(np.argmax(sa_sum + sb_sum) == 0)
        oracle50_A_norm[idx] = int(np.argmax(sa_norm) == 0)
        oracle50_B_norm[idx] = int(np.argmax(sb_norm) == 0)
        oracle50_ens_norm[idx] = int(np.argmax(sa_norm + sb_norm) == 0)

    # ------------------------------------------------------------------
    # Step B4: Full Alpha Grid on POOL_TEST (p_subj, t_ans, dual) x (rot, shuf)
    # ------------------------------------------------------------------
    test_grid_summary: dict[str, dict[str, Any]] = {}
    alpha0_identity_verified = True
    alpha0_max_abs_logp_diff = 0.0
    cached_best_rot_eval: dict[str, Any] | None = None
    cached_best_shuf_eval: dict[str, Any] | None = None

    for site in ("p_subj", "t_ans", "dual"):
        site_rot: dict[str, Any] = {}
        site_shuf: dict[str, Any] = {}
        for alpha in ALPHA_GRID:
            a_key = f"{alpha:.2f}"

            builder_rot = _make_interventions_builder(
                test_facts,
                prompt_meta,
                site=site,
                l_subj_B=l_subj_B,
                l_tans_B=l_tans_B,
                targets_subj=test_geom_subj["h_hat_rot"][best_k_subj],
                targets_tans=test_geom_tans["h_hat_rot"][best_k_tans],
                alpha=alpha,
            )
            ev_rot = evaluate_generation_and_gold_logp(
                model_B,
                adapter_B,
                tok_B,
                test_facts,
                prompt_meta,
                model_key="B",
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                device=device,
                interventions_builder=builder_rot,
                compute_gold_logp=True,
            )

            if alpha == 0.0:
                # Verify exact identity parity at alpha = 0.0 against unhooked Standalone_B
                lp_diff = float(
                    np.max(np.abs(ev_rot["logp_gold_sum"] - test_eval_B["logp_gold_sum"]))
                ) if len(test_facts) > 0 else 0.0
                alpha0_max_abs_logp_diff = max(alpha0_max_abs_logp_diff, lp_diff)
                if ev_rot["gen_texts"] != test_eval_B["gen_texts"] or lp_diff > 0.0:
                    alpha0_identity_verified = False
                    raise AssertionError(
                        f"alpha=0.0 identity parity failed on site={site}: "
                        f"max_abs_logp_diff={lp_diff:.3e}, "
                        f"gen_equal={ev_rot['gen_texts'] == test_eval_B['gen_texts']}"
                    )
                ev_shuf = ev_rot
            else:
                builder_shuf = _make_interventions_builder(
                    test_facts,
                    prompt_meta,
                    site=site,
                    l_subj_B=l_subj_B,
                    l_tans_B=l_tans_B,
                    targets_subj=test_geom_subj["h_hat_shuf"][best_k_subj],
                    targets_tans=test_geom_tans["h_hat_shuf"][best_k_tans],
                    alpha=alpha,
                )
                ev_shuf = evaluate_generation_and_gold_logp(
                    model_B,
                    adapter_B,
                    tok_B,
                    test_facts,
                    prompt_meta,
                    model_key="B",
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    interventions_builder=builder_shuf,
                    compute_gold_logp=True,
                )

            site_rot[a_key] = _summarize_fuse_arm(
                ev_rot,
                test_facts=test_facts,
                eval_A=test_eval_A,
                eval_B=test_eval_B,
                routing_maxprob_clean=routing_maxprob_clean,
                routing_maxprob_raw=routing_maxprob_raw,
                routing_cal_clean=routing_cal_clean,
                routing_cal_raw=routing_cal_raw,
                shuf_eval=ev_shuf,
            )
            site_shuf[a_key] = _summarize_fuse_arm(
                ev_shuf,
                test_facts=test_facts,
                eval_A=test_eval_A,
                eval_B=test_eval_B,
                routing_maxprob_clean=routing_maxprob_clean,
                routing_maxprob_raw=routing_maxprob_raw,
                routing_cal_clean=routing_cal_clean,
                routing_cal_raw=routing_cal_raw,
                shuf_eval=None,
            )

            if (site, float(alpha)) == best_val_fixed_key:
                cached_best_rot_eval = ev_rot
                cached_best_shuf_eval = ev_shuf

        test_grid_summary[site] = {"rot": site_rot, "shuffled_R": site_shuf}

    assert cached_best_rot_eval is not None and cached_best_shuf_eval is not None

    # ------------------------------------------------------------------
    # Step B5: Blind POOL_TEST Evaluation of Adaptive Plato-Fuse (Entropy & Radar)
    # ------------------------------------------------------------------
    alpha_test_ent = (
        adaptive_entropy_cfg["alpha_max"]
        * sigmoid_np((test_uq_B["entropy"].astype(np.float64) - adaptive_entropy_cfg["tau"]) / adaptive_entropy_cfg["T"])
    ).astype(np.float32)

    alpha_test_rad = (
        adaptive_radar_cfg["alpha_max"]
        * sigmoid_np((test_radar_combo.astype(np.float64) - adaptive_radar_cfg["tau"]) / adaptive_radar_cfg["T"])
    ).astype(np.float32)

    def _eval_adaptive_pair(alphas_vec: np.ndarray, site_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        b_rot = _make_interventions_builder(
            test_facts,
            prompt_meta,
            site=site_name,
            l_subj_B=l_subj_B,
            l_tans_B=l_tans_B,
            targets_subj=test_geom_subj["h_hat_rot"][best_k_subj],
            targets_tans=test_geom_tans["h_hat_rot"][best_k_tans],
            alpha=alphas_vec,
        )
        b_shuf = _make_interventions_builder(
            test_facts,
            prompt_meta,
            site=site_name,
            l_subj_B=l_subj_B,
            l_tans_B=l_tans_B,
            targets_subj=test_geom_subj["h_hat_shuf"][best_k_subj],
            targets_tans=test_geom_tans["h_hat_shuf"][best_k_tans],
            alpha=alphas_vec,
        )
        ev_r = evaluate_generation_and_gold_logp(
            model_B, adapter_B, tok_B, test_facts, prompt_meta,
            model_key="B", batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, interventions_builder=b_rot, compute_gold_logp=True,
        )
        ev_s = evaluate_generation_and_gold_logp(
            model_B, adapter_B, tok_B, test_facts, prompt_meta,
            model_key="B", batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, interventions_builder=b_shuf, compute_gold_logp=True,
        )
        return ev_r, ev_s

    ev_adap_ent, ev_adap_ent_shuf = _eval_adaptive_pair(alpha_test_ent, adaptive_entropy_cfg["site"])
    ev_adap_rad, ev_adap_rad_shuf = _eval_adaptive_pair(alpha_test_rad, adaptive_radar_cfg["site"])

    adap_ent_summary = _summarize_fuse_arm(
        ev_adap_ent,
        test_facts=test_facts,
        eval_A=test_eval_A,
        eval_B=test_eval_B,
        routing_maxprob_clean=routing_maxprob_clean,
        routing_maxprob_raw=routing_maxprob_raw,
        routing_cal_clean=routing_cal_clean,
        routing_cal_raw=routing_cal_raw,
        shuf_eval=ev_adap_ent_shuf,
    )
    adap_ent_summary["alpha_test_stats"] = {
        "mean": float(alpha_test_ent.mean()),
        "std": float(alpha_test_ent.std()),
        "min": float(alpha_test_ent.min()),
        "max": float(alpha_test_ent.max()),
    }
    adap_ent_summary["config"] = adaptive_entropy_cfg

    adap_rad_summary = _summarize_fuse_arm(
        ev_adap_rad,
        test_facts=test_facts,
        eval_A=test_eval_A,
        eval_B=test_eval_B,
        routing_maxprob_clean=routing_maxprob_clean,
        routing_maxprob_raw=routing_maxprob_raw,
        routing_cal_clean=routing_cal_clean,
        routing_cal_raw=routing_cal_raw,
        shuf_eval=ev_adap_rad_shuf,
    )
    adap_rad_summary["alpha_test_stats"] = {
        "mean": float(alpha_test_rad.mean()),
        "std": float(alpha_test_rad.std()),
        "min": float(alpha_test_rad.min()),
        "max": float(alpha_test_rad.max()),
    }
    adap_rad_summary["config"] = adaptive_radar_cfg

    # Standalone + Routing + Oracle 50-way Baselines Summary
    acc_A_clean = float(test_eval_A["acc_clean_no_bcd"].mean())
    acc_B_clean = float(test_eval_B["acc_clean_no_bcd"].mean())
    acc_A_raw = float(test_eval_A["acc_raw"].mean())
    acc_B_raw = float(test_eval_B["acc_raw"].mean())

    union_clean = np.maximum(test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"])
    union_raw = np.maximum(test_eval_A["acc_raw"], test_eval_B["acc_raw"])

    baselines_summary = {
        "standalone_A": {
            "clean_no_bcd": acc_A_clean,
            "raw": acc_A_raw,
            "n_hits_clean": int(test_eval_A["acc_clean_no_bcd"].sum()),
            "n_hits_raw": int(test_eval_A["acc_raw"].sum()),
            "mean_logp_gold_norm": float(test_eval_A["logp_gold_norm"].mean()),
        },
        "standalone_B": {
            "clean_no_bcd": acc_B_clean,
            "raw": acc_B_raw,
            "n_hits_clean": int(test_eval_B["acc_clean_no_bcd"].sum()),
            "n_hits_raw": int(test_eval_B["acc_raw"].sum()),
            "mean_logp_gold_norm": float(test_eval_B["logp_gold_norm"].mean()),
        },
        "max_A_B": {
            "clean_no_bcd": max(acc_A_clean, acc_B_clean),
            "raw": max(acc_A_raw, acc_B_raw),
        },
        "oracle_union_A_or_B": {
            "clean_no_bcd": float(union_clean.mean()),
            "raw": float(union_raw.mean()),
        },
        "routing_raw_max_prob": {
            "clean_no_bcd": float(routing_maxprob_clean.mean()),
            "raw": float(routing_maxprob_raw.mean()),
            "frac_picked_A": float(pick_A_maxprob.mean()),
            "contingency_2x2_clean": _contingency_2x2_breakdown(
                routing_maxprob_clean, test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"]
            ),
            "mcnemar_vs_B_clean": mcnemar_exact(routing_maxprob_clean, test_eval_B["acc_clean_no_bcd"]),
            "mcnemar_vs_A_clean": mcnemar_exact(routing_maxprob_clean, test_eval_A["acc_clean_no_bcd"]),
        },
        "routing_val_cal_entropy": {
            "clean_no_bcd": float(routing_cal_clean.mean()),
            "raw": float(routing_cal_raw.mean()),
            "frac_picked_A": float(pick_A_cal_ent.mean()),
            "val_calibration": routing_cal_cfg,
            "contingency_2x2_clean": _contingency_2x2_breakdown(
                routing_cal_clean, test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"]
            ),
            "mcnemar_vs_B_clean": mcnemar_exact(routing_cal_clean, test_eval_B["acc_clean_no_bcd"]),
            "mcnemar_vs_A_clean": mcnemar_exact(routing_cal_clean, test_eval_A["acc_clean_no_bcd"]),
        },
        "oracle_50way_closed_set": {
            "closed_candidate_set_oracle": True,
            "newline_terminated": True,
            "note": "Requires closed 50-way candidate set; Plato-Fuse is open-ended generation.",
            "min_n_cands": int(oracle50_n_cands.min()) if n_test > 0 else 0,
            "mean_n_cands": float(oracle50_n_cands.mean()) if n_test > 0 else 0.0,
            "max_n_cands": int(oracle50_n_cands.max()) if n_test > 0 else 0,
            "A_sum_acc": float(oracle50_A_sum.mean()),
            "B_sum_acc": float(oracle50_B_sum.mean()),
            "ensemble_sum_acc": float(oracle50_ens_sum.mean()),
            "A_norm_acc": float(oracle50_A_norm.mean()),
            "B_norm_acc": float(oracle50_B_norm.mean()),
            "ensemble_norm_acc": float(oracle50_ens_norm.mean()),
            "contingency_2x2_ens_sum_on_open_AB_clean": _contingency_2x2_breakdown(
                oracle50_ens_sum, test_eval_A["acc_clean_no_bcd"], test_eval_B["acc_clean_no_bcd"]
            ),
        },
    }

    part_b_summary = {
        "alpha_grid": list(ALPHA_GRID),
        "alpha0_identity_verified": bool(alpha0_identity_verified),
        "alpha0_max_abs_logp_diff": float(alpha0_max_abs_logp_diff),
        "val_depth_sweep": val_depth_sweep,
        "selected_layers_on_val": {
            "best_k_subj": int(best_k_subj),
            "best_frac_subj": float(DEPTH_FRACS[best_k_subj]),
            "l_subj_B": l_subj_B,
            "best_k_subj_unrestricted": int(best_k_subj_unrestricted),
            "best_k_tans": int(best_k_tans),
            "best_frac_tans": float(DEPTH_FRACS[best_k_tans]),
            "l_tans_B": l_tans_B,
            "best_k_tans_unrestricted": int(best_k_tans_unrestricted),
        },
        "val_alpha_curves": val_alpha_curves,
        "val_selected_fixed_arm": {
            "site": best_val_fixed_key[0],
            "alpha": float(best_val_fixed_key[1]),
            "test_metrics": test_grid_summary[best_val_fixed_key[0]]["rot"][f"{best_val_fixed_key[1]:.2f}"],
            "test_shuffled_R_metrics": test_grid_summary[best_val_fixed_key[0]]["shuffled_R"][
                f"{best_val_fixed_key[1]:.2f}"
            ],
        },
        "baselines": baselines_summary,
        "test_alpha_grid": test_grid_summary,
        "adaptive_entropy": adap_ent_summary,
        "adaptive_radar": adap_rad_summary,
    }

    per_fact_payload = {
        "best_fixed_site": best_val_fixed_key[0],
        "best_fixed_alpha": float(best_val_fixed_key[1]),
        "best_rot_eval": cached_best_rot_eval,
        "best_shuf_eval": cached_best_shuf_eval,
        "adap_ent_eval": ev_adap_ent,
        "adap_rad_eval": ev_adap_rad,
        "alpha_test_ent": alpha_test_ent,
        "alpha_test_rad": alpha_test_rad,
        "routing_maxprob_clean": routing_maxprob_clean,
        "routing_cal_clean": routing_cal_clean,
        "oracle50_ens_sum": oracle50_ens_sum,
        "oracle50_ens_norm": oracle50_ens_norm,
        "oracle50_n_cands": oracle50_n_cands,
    }
    return part_b_summary, per_fact_payload


# ---------------------------------------------------------------------------
# Synthetic Dryrun Fixture & Cross-Tokenizer/Cross-Dim Models
# ---------------------------------------------------------------------------


def make_synthetic_radar_fuse_setup(
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    n_per_relation: int = 28,
) -> dict[str, Any]:
    """Build cross-dim (d_A=20, d_B=16), cross-tokenizer (BOS vs no-BOS) synthetic models + facts.

    Produces realistic non-degenerate accuracy on both A and B, non-empty CONFIDENT_070 and
    ANS_UNSEEN_IN_FIT slices, and all four 2x2 contingency cells so `--dryrun-synthetic`
    exercises every single Radar and Fuse code path in < 10s on CPU or CUDA bf16.
    """
    # Lowercase synthetic answers so repeated greedy tokens on untrained tiny models
    # satisfy grade_multi_match's proper-noun boundary rule (Lesson 14).
    ans_shared = ("alpha", "beta", "gamma", "delta")
    ans_unseen = ("orion", "vega")
    subj_prefixes = ("New", "Old", "Saint", "Port", "Mount", "Lake", "North", "South")

    # Build initial records and assign deterministic subject-disjoint splits first
    records: list[FactRecord] = []
    for r_idx, rel in enumerate(ALL_RELATIONS):
        rel_slug = rel.replace(" ", "_")
        for i in range(n_per_relation):
            pre = subj_prefixes[i % len(subj_prefixes)]
            subj = f"{pre} SynR{r_idx}N{i}"
            obj = ans_shared[(r_idx + i) % len(ans_shared)]
            rec = _build_fact_record(
                fact_id=f"syn_{rel_slug}_{i:03d}",
                subj_id=f"SQ{r_idx:02d}{i:04d}",
                subj=subj,
                relation=rel,
                obj=obj,
                obj_id=f"SO{r_idx:02d}{i:04d}",
                possible_answers=[obj, f"{obj} alias"],
                s_pop=float(1000 - 10 * i),
                o_pop=float(500 - 5 * i),
                source="synthetic_radar_fuse",
            )
            records.append(rec)

    assign_subject_splits(records)

    # Give ~40% of POOL_VAL / POOL_TEST facts strictly unseen-in-fit answers from `ans_unseen`
    # (never used in POOL_FIT) so ANS_UNSEEN_IN_FIT has real right & wrong samples too!
    for idx, rec in enumerate(records):
        if rec.split != "POOL_FIT" and (idx % 5 in (0, 2)):
            u_obj = ans_unseen[idx % len(ans_unseen)]
            rec.obj = u_obj
            rec.obj_id = f"UO_{u_obj}"
            rec.possible_answers = [u_obj, f"{u_obj} alias"]

    tag_answer_seen_in_fit(records)
    attach_manifest_sha256(records)

    vocab_size = 512
    tok_A = SyntheticSpaceTokenizer(add_bos=True, supports_offsets=True, vocab_size=vocab_size)
    tok_B = SyntheticSpaceTokenizer(add_bos=False, supports_offsets=True, vocab_size=vocab_size)

    # Shift tok_A token IDs vs tok_B so their vocab layouts genuinely differ!
    for j in range(7):
        tok_A._intern(f"__donor_shift_{j}__")

    # Pre-intern all prompt & answer pieces into BOTH tokenizers so we can map embeddings cleanly
    all_ans_words = ans_shared + ans_unseen
    word_pairs: dict[int, int] = {}
    for rec in records:
        p0, _ = rec.get_prompt_and_span("T0")
        for piece, _, _ in tok_B._split_spans(f"{p0} {rec.obj}"):
            tid_a = tok_A._intern(piece)
            tid_b = tok_B._intern(piece)
            word_pairs[tid_a] = tid_b
    ans_ids_A: list[int] = []
    ans_ids_B: list[int] = []
    for word in all_ans_words:
        tid_a = tok_A._intern(f" {word}")
        tid_b = tok_B._intern(f" {word}")
        word_pairs[tid_a] = tid_b
        ans_ids_A.append(tid_a)
        ans_ids_B.append(tid_b)

    # Build Target B (d_B = 16, L = 6) and Donor A via rotated semi-orthogonal twin (d_A = 20, L = 6)
    d_B = 16
    pad_extra = 4
    d_A = d_B + pad_extra
    model_B = SyntheticCausalLM(
        vocab_size=vocab_size,
        hidden_size=d_B,
        intermediate_size=32,
        num_layers=6,
        num_heads=4,
        seed_tag=f"syn_radar_fuse_B_{seed}",
    )

    # Concentrate lm_head logits on the answer bank so untrained tiny models produce realistic
    # accuracy AND confident hallucinations (max_prob >= 0.70) across both seen and unseen slices.
    gen_head = torch.Generator(device="cpu").manual_seed(sha256_seed("syn_head", seed))
    with torch.no_grad():
        model_B.lm_head.weight.mul_(0.05)
        for tid_b in ans_ids_B:
            model_B.lm_head.weight[tid_b].copy_(
                torch.randn((d_B,), generator=gen_head, dtype=torch.float32) * 5.0
            )

    q_semi = sample_haar_orthogonal(d_A, d_B, seed=("syn_radar_fuse_Q", seed))
    model_A = build_planted_rotated_twin(model_B, q_semi, pad_extra_dim=pad_extra, keep_fp32=True)

    # Remap model_A's embed_tokens and lm_head from tok_B IDs -> tok_A IDs so cross-tokenizer
    # prompts share genuine rotated geometry, then add mild independent weight noise.
    with torch.no_grad():
        orig_emb_A = model_A.model.embed_tokens.weight.detach().clone()
        orig_lm_A = model_A.lm_head.weight.detach().clone()
        new_emb_A = orig_emb_A.clone()
        new_lm_A = orig_lm_A.clone() * 0.08
        for tid_a, tid_b in word_pairs.items():
            new_emb_A[tid_a] = orig_emb_A[tid_b]
        for tid_a, tid_b in zip(ans_ids_A, ans_ids_B):
            new_lm_A[tid_a] = orig_lm_A[tid_b]
        model_A.model.embed_tokens.weight.copy_(new_emb_A)
        model_A.lm_head.weight.copy_(new_lm_A)

        gen_noise = torch.Generator(device="cpu").manual_seed(sha256_seed("syn_donor_noise", seed))
        for name, param in model_A.named_parameters():
            if "layernorm" not in name and not name.endswith(".norm.weight"):
                scale = 0.08 * float(param.std().clamp_min(1e-3).item())
                param.add_(torch.randn(param.shape, generator=gen_noise, dtype=torch.float32) * scale)

    model_A = model_A.to(device=device, dtype=dtype).eval()
    model_B = model_B.to(device=device, dtype=dtype).eval()

    return {
        "records": records,
        "model_A": model_A,
        "tok_A": tok_A,
        "model_B": model_B,
        "tok_B": tok_B,
    }


# ---------------------------------------------------------------------------
# HF Model & Tokenizer Loading + Clean Memory Teardown
# ---------------------------------------------------------------------------


def load_hf_tokenizer(model_id: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_hf_model(model_id: str, *, device: torch.device, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device=device)
    model.eval()
    return model


def _free_model(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _should_use_sequential_models(args: argparse.Namespace, device: torch.device) -> bool:
    if args.dryrun_synthetic:
        return False
    if args.sequential_models:
        return True
    if device.type == "cuda" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)
        return vram_gb < 48.0
    return False


# ---------------------------------------------------------------------------
# End-to-End Pipeline
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Probe 1: Plato-Radar (Pre-Gen Hallucination Firewall) + Plato-Fuse (Soft Residual Ensembling)"
    )
    p.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B")
    p.add_argument("--out-dir", type=str, default="results/rapid_probes/radar_fuse")
    p.add_argument("--n-fit", type=int, default=4500)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-test", type=int, default=800)
    p.add_argument("--n-shots", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--dtype", type=str, choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", type=str, choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dryrun-synthetic", action="store_true")
    p.add_argument("--sequential-models", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    eff_threads = configure_blas_threads(8)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    linalg_dev = resolve_linalg_device("auto" if device.type == "cuda" else "cpu")
    sequential = _should_use_sequential_models(args, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[probe_radar_fuse] start | donor={args.donor} target={args.target} "
        f"device={device} dtype={args.dtype} linalg_dev={linalg_dev} "
        f"sequential={sequential} dryrun_synthetic={args.dryrun_synthetic} "
        f"blas_threads={eff_threads}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Load Data & Tokenizers, Verify Subject Disjointness & Stratify
    # ------------------------------------------------------------------
    syn_bundle: dict[str, Any] | None = None
    if args.dryrun_synthetic:
        syn_n_fit = min(int(args.n_fit), 80)
        syn_n_val = min(int(args.n_val), 32)
        syn_n_test = min(int(args.n_test), 64)
        eff_max_new_tokens = min(int(args.max_new_tokens), 3)
        syn_bundle = make_synthetic_radar_fuse_setup(
            seed=int(args.seed),
            device=device,
            dtype=torch_dtype,
            n_per_relation=28,
        )
        all_records = syn_bundle["records"]
        tok_A = syn_bundle["tok_A"]
        tok_B = syn_bundle["tok_B"]
        n_fit_req, n_val_req, n_test_req = syn_n_fit, syn_n_val, syn_n_test
    else:
        all_records = load_popqa_16_cloze()
        tok_A = load_hf_tokenizer(args.donor)
        tok_B = load_hf_tokenizer(args.target)
        n_fit_req, n_val_req, n_test_req = int(args.n_fit), int(args.n_val), int(args.n_test)
        eff_max_new_tokens = int(args.max_new_tokens)

    full_split_counts = assert_zero_subject_overlap(all_records)
    full_cand_pool_by_rel = build_candidate_pool_by_relation(all_records)

    raw_fit = [r for r in all_records if r.split == "POOL_FIT"]
    raw_val = [r for r in all_records if r.split == "POOL_VAL"]
    raw_test = [r for r in all_records if r.split == "POOL_TEST"]

    # Build aligned prompts (3-shot ICL strictly from POOL_FIT) and verify both tokenizers
    fit_aligned, pm_fit, drop_fit = build_aligned_prompts_and_positions(
        raw_fit, raw_fit, tok_A, tok_B, n_shots=int(args.n_shots), seed=int(args.seed)
    )
    val_aligned, pm_val, drop_val = build_aligned_prompts_and_positions(
        raw_val, raw_fit, tok_A, tok_B, n_shots=int(args.n_shots), seed=int(args.seed)
    )
    test_aligned, pm_test, drop_test = build_aligned_prompts_and_positions(
        raw_test, raw_fit, tok_A, tok_B, n_shots=int(args.n_shots), seed=int(args.seed)
    )

    # Deterministic relation-stratified subsampling (Lesson 25 — NEVER head-slice!)
    fit_facts = stratified_subsample(fit_aligned, n_fit_req, seed=int(args.seed), tag="pool_fit")
    val_facts = stratified_subsample(val_aligned, n_val_req, seed=int(args.seed), tag="pool_val")
    test_facts = stratified_subsample(test_aligned, n_test_req, seed=int(args.seed), tag="pool_test")

    selected_records = fit_facts + val_facts + test_facts
    sub_split_counts = assert_zero_subject_overlap(selected_records)
    # Re-tag answer overlap against FULL raw_fit (since ICL exemplars come from raw_fit) so
    # `ans_unseen_in_fit` is strictly unseen in BOTH Procrustes fit AND ICL exemplars!
    tag_answer_seen_in_fit(raw_fit + val_facts + test_facts)

    prompt_meta: dict[str, dict[str, Any]] = {}
    prompt_meta.update(pm_fit)
    prompt_meta.update(pm_val)
    prompt_meta.update(pm_test)

    shared_cand50 = build_shared_50way_candidate_pools(
        test_facts, full_cand_pool_by_rel, prompt_meta, tok_A, tok_B, max_candidates=50
    )

    print(
        f"[probe_radar_fuse] data ready | fit={len(fit_facts)} val={len(val_facts)} "
        f"test={len(test_facts)} test_unseen={sum(1 for f in test_facts if not f.ans_seen_in_fit_any)} "
        f"n_rels_test={len({f.relation for f in test_facts})}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Model Passes (Memory-Disciplined: Resident >=48GB or Sequential)
    # ------------------------------------------------------------------
    def _run_target_capture_and_standalone(model_B: nn.Module) -> dict[str, Any]:
        ad_B = inspect_model(model_B, warn_on_post_norm=False)
        layers_B = resolve_depth_layers(ad_B.n_layers, DEPTH_FRACS)
        sanity_B = (
            run_startup_sanity(model_B, tok_B, device=device)
            if not args.dryrun_synthetic
            else {"passed": True, "arch": ad_B.arch}
        )
        print(
            f"[probe_radar_fuse] Target B loaded | arch={ad_B.arch} L={ad_B.n_layers} "
            f"d={ad_B.d_model} V={ad_B.vocab_size} layers={layers_B}",
            flush=True,
        )
        fit_cap_B = capture_states_and_uq_batch(
            model_B, ad_B, fit_facts, prompt_meta,
            model_key="B", layer_indices=layers_B,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=False,
        )
        val_cap_B = capture_states_and_uq_batch(
            model_B, ad_B, val_facts, prompt_meta,
            model_key="B", layer_indices=layers_B,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=True,
        )
        test_cap_B = capture_states_and_uq_batch(
            model_B, ad_B, test_facts, prompt_meta,
            model_key="B", layer_indices=layers_B,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=True,
        )
        val_eval_B = evaluate_generation_and_gold_logp(
            model_B, ad_B, tok_B, val_facts, prompt_meta,
            model_key="B", batch_size=int(args.batch_size),
            max_new_tokens=eff_max_new_tokens, device=device, compute_gold_logp=True,
        )
        test_eval_B = evaluate_generation_and_gold_logp(
            model_B, ad_B, tok_B, test_facts, prompt_meta,
            model_key="B", batch_size=int(args.batch_size),
            max_new_tokens=eff_max_new_tokens, device=device, compute_gold_logp=True,
        )
        cand50_B = score_50way_candidates_batch(
            model_B, tok_B, test_facts, prompt_meta, shared_cand50,
            model_key="B", batch_size=int(args.batch_size), device=device,
        )
        # Score Target B's own generated first-line answers under Target B for exact S_BB-LLR
        val_b_self_gen = score_cmp_cme_batch(
            model_B, tok_B, val_facts, prompt_meta, val_eval_B["gen_texts"],
            batch_size=int(args.batch_size), device=device, model_key="B",
        )
        test_b_self_gen = score_cmp_cme_batch(
            model_B, tok_B, test_facts, prompt_meta, test_eval_B["gen_texts"],
            batch_size=int(args.batch_size), device=device, model_key="B",
        )
        return {
            "summary": ad_B.summary(),
            "sanity": sanity_B,
            "layers_B": layers_B,
            "vocab_B": ad_B.vocab_size,
            "fit_cap_B": fit_cap_B,
            "val_cap_B": val_cap_B,
            "test_cap_B": test_cap_B,
            "val_eval_B": val_eval_B,
            "test_eval_B": test_eval_B,
            "cand50_B": cand50_B,
            "val_b_self_gen": val_b_self_gen,
            "test_b_self_gen": test_b_self_gen,
        }

    def _run_donor_capture_standalone_and_cmp(
        model_A: nn.Module,
        val_gen_B: Sequence[str],
        test_gen_B: Sequence[str],
    ) -> dict[str, Any]:
        ad_A = inspect_model(model_A, warn_on_post_norm=False)
        layers_A = resolve_depth_layers(ad_A.n_layers, DEPTH_FRACS)
        sanity_A = (
            run_startup_sanity(model_A, tok_A, device=device)
            if not args.dryrun_synthetic
            else {"passed": True, "arch": ad_A.arch}
        )
        print(
            f"[probe_radar_fuse] Donor A loaded | arch={ad_A.arch} L={ad_A.n_layers} "
            f"d={ad_A.d_model} V={ad_A.vocab_size} layers={layers_A}",
            flush=True,
        )
        fit_cap_A = capture_states_and_uq_batch(
            model_A, ad_A, fit_facts, prompt_meta,
            model_key="A", layer_indices=layers_A,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=False,
        )
        val_cap_A = capture_states_and_uq_batch(
            model_A, ad_A, val_facts, prompt_meta,
            model_key="A", layer_indices=layers_A,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=False,
        )
        test_cap_A = capture_states_and_uq_batch(
            model_A, ad_A, test_facts, prompt_meta,
            model_key="A", layer_indices=layers_A,
            batch_size=int(args.batch_size), device=device, compute_logit_lens=False,
        )
        val_eval_A = evaluate_generation_and_gold_logp(
            model_A, ad_A, tok_A, val_facts, prompt_meta,
            model_key="A", batch_size=int(args.batch_size),
            max_new_tokens=eff_max_new_tokens, device=device, compute_gold_logp=True,
        )
        test_eval_A = evaluate_generation_and_gold_logp(
            model_A, ad_A, tok_A, test_facts, prompt_meta,
            model_key="A", batch_size=int(args.batch_size),
            max_new_tokens=eff_max_new_tokens, device=device, compute_gold_logp=True,
        )
        cand50_A = score_50way_candidates_batch(
            model_A, tok_A, test_facts, prompt_meta, shared_cand50,
            model_key="A", batch_size=int(args.batch_size), device=device,
        )
        val_cmp_cme = score_cmp_cme_batch(
            model_A, tok_A, val_facts, prompt_meta, val_gen_B,
            batch_size=int(args.batch_size), device=device,
        )
        test_cmp_cme = score_cmp_cme_batch(
            model_A, tok_A, test_facts, prompt_meta, test_gen_B,
            batch_size=int(args.batch_size), device=device,
        )
        return {
            "summary": ad_A.summary(),
            "sanity": sanity_A,
            "layers_A": layers_A,
            "vocab_A": ad_A.vocab_size,
            "fit_cap_A": fit_cap_A,
            "val_cap_A": val_cap_A,
            "test_cap_A": test_cap_A,
            "val_eval_A": val_eval_A,
            "test_eval_A": test_eval_A,
            "cand50_A": cand50_A,
            "val_cmp_cme": val_cmp_cme,
            "test_cmp_cme": test_cmp_cme,
        }

    model_B_live: nn.Module | None = None
    if sequential:
        # Peak VRAM = 1 model: Target B capture/eval -> free -> Donor A ONCE (+ CMP/CME) -> free -> reload B
        model_B_tmp = load_hf_model(args.target, device=device, dtype=torch_dtype)
        tgt_data = _run_target_capture_and_standalone(model_B_tmp)
        del model_B_tmp
        _free_model(device)

        model_A_tmp = load_hf_model(args.donor, device=device, dtype=torch_dtype)
        dnr_data = _run_donor_capture_standalone_and_cmp(
            model_A_tmp,
            tgt_data["val_eval_B"]["gen_texts"],
            tgt_data["test_eval_B"]["gen_texts"],
        )
        del model_A_tmp
        _free_model(device)
    else:
        # Resident path (>= 48 GB VRAM or synthetic): load Donor A first, then Target B, score CMP/CME, then free A!
        if args.dryrun_synthetic:
            assert syn_bundle is not None
            model_A_res = syn_bundle["model_A"]
            model_B_live = syn_bundle["model_B"]
        else:
            model_A_res = load_hf_model(args.donor, device=device, dtype=torch_dtype)
            model_B_live = load_hf_model(args.target, device=device, dtype=torch_dtype)

        tgt_data = _run_target_capture_and_standalone(model_B_live)
        dnr_data = _run_donor_capture_standalone_and_cmp(
            model_A_res,
            tgt_data["val_eval_B"]["gen_texts"],
            tgt_data["test_eval_B"]["gen_texts"],
        )
        # Donor A is never needed again; free it so Target B has maximum VRAM for Plato-Fuse!
        del model_A_res
        if syn_bundle is not None:
            syn_bundle["model_A"] = None
        _free_model(device)

    # ------------------------------------------------------------------
    # 3. Fit Exact fp64 Procrustes Phi_l & Within-Relation shuffled_R on POOL_FIT
    # ------------------------------------------------------------------
    fit_relations = [f.relation for f in fit_facts]
    phi_subj: list[ProcrustesMap] = []
    phi_tans: list[ProcrustesMap] = []
    shuf_subj: list[ProcrustesMap] = []
    shuf_tans: list[ProcrustesMap] = []
    procrustes_diagnostics: list[dict[str, Any]] = []

    print(f"[probe_radar_fuse] fitting 24 fp64 Procrustes maps on {linalg_dev}...", flush=True)
    for k, frac in enumerate(DEPTH_FRACS):
        za_s = dnr_data["fit_cap_A"]["h_subj"][k]
        zb_s = tgt_data["fit_cap_B"]["h_subj"][k]
        za_t = dnr_data["fit_cap_A"]["h_tans"][k]
        zb_t = tgt_data["fit_cap_B"]["h_tans"][k]

        pm_s = fit_procrustes(
            za_s, zb_s, device=linalg_dev, truncate_to_sample_rank=True
        ).to("cpu")
        pm_t = fit_procrustes(
            za_t, zb_t, device=linalg_dev, truncate_to_sample_rank=True
        ).to("cpu")
        sh_s = fit_within_relation_shuffled_procrustes(
            za_s,
            zb_s,
            fit_relations,
            seed=int(args.seed),
            tag=f"shuf_subj_k{k}",
            device=linalg_dev,
            truncate_to_sample_rank=True,
        ).to("cpu")
        sh_t = fit_within_relation_shuffled_procrustes(
            za_t,
            zb_t,
            fit_relations,
            seed=int(args.seed),
            tag=f"shuf_tans_k{k}",
            device=linalg_dev,
            truncate_to_sample_rank=True,
        ).to("cpu")

        phi_subj.append(pm_s)
        phi_tans.append(pm_t)
        shuf_subj.append(sh_s)
        shuf_tans.append(sh_t)

        procrustes_diagnostics.append(
            {
                "frac_idx": int(k),
                "frac": float(frac),
                "layer_A": int(dnr_data["layers_A"][k]),
                "layer_B": int(tgt_data["layers_B"][k]),
                "p_subj": {
                    "s_pk": float(pm_s.s_pk),
                    "s_push": float(pm_s.s_push),
                    "effective_rank": int(pm_s.rank),
                    "is_sample_rank_deficient": bool(pm_s.metadata["is_sample_rank_deficient"]),
                    "truncated_to_sample_rank": bool(pm_s.metadata["truncated_to_sample_rank"]),
                    "train_cos_mean": float(pm_s.metadata["train_cos_mean"]),
                    "train_rel_err_push": float(pm_s.metadata["train_rel_err_push"]),
                    "shuf_train_cos_mean": float(sh_s.metadata["train_cos_mean"]),
                    "shuf_within_rel_frac": float(sh_s.metadata["within_rel_perm"]["within_relation_frac"]),
                },
                "t_ans": {
                    "s_pk": float(pm_t.s_pk),
                    "s_push": float(pm_t.s_push),
                    "effective_rank": int(pm_t.rank),
                    "is_sample_rank_deficient": bool(pm_t.metadata["is_sample_rank_deficient"]),
                    "truncated_to_sample_rank": bool(pm_t.metadata["truncated_to_sample_rank"]),
                    "train_cos_mean": float(pm_t.metadata["train_cos_mean"]),
                    "train_rel_err_push": float(pm_t.metadata["train_rel_err_push"]),
                    "shuf_train_cos_mean": float(sh_t.metadata["train_cos_mean"]),
                    "shuf_within_rel_frac": float(sh_t.metadata["within_rel_perm"]["within_relation_frac"]),
                },
            }
        )

    # Compute fp32 geometric discrepancies on POOL_VAL and POOL_TEST
    val_geom_subj = compute_geometric_discrepancies_fp32(
        dnr_data["val_cap_A"]["h_subj"], tgt_data["val_cap_B"]["h_subj"], phi_subj, shuf_subj
    )
    val_geom_tans = compute_geometric_discrepancies_fp32(
        dnr_data["val_cap_A"]["h_tans"], tgt_data["val_cap_B"]["h_tans"], phi_tans, shuf_tans
    )
    test_geom_subj = compute_geometric_discrepancies_fp32(
        dnr_data["test_cap_A"]["h_subj"], tgt_data["test_cap_B"]["h_subj"], phi_subj, shuf_subj
    )
    test_geom_tans = compute_geometric_discrepancies_fp32(
        dnr_data["test_cap_A"]["h_tans"], tgt_data["test_cap_B"]["h_tans"], phi_tans, shuf_tans
    )

    # Free POOL_FIT raw activations now that Procrustes maps are fitted
    dnr_data["fit_cap_A"] = None
    tgt_data["fit_cap_B"] = None
    gc.collect()

    # Reload Target B if we ran in sequential mode
    if model_B_live is None:
        model_B_live = load_hf_model(args.target, device=device, dtype=torch_dtype)
    adapter_B_live = inspect_model(model_B_live, warn_on_post_norm=False)

    # ------------------------------------------------------------------
    # 4. Pre-Generation Causal KL at t_ans (Part A) & Full Radar Analysis
    # ------------------------------------------------------------------
    print("[probe_radar_fuse] computing pre-gen causal KL D_KL(p_B || p_{B<-Phi(A)})...", flush=True)
    val_kl_rot, val_kl_shuf = compute_kl_plat_tans_batch(
        model_B_live,
        adapter_B_live,
        val_facts,
        prompt_meta,
        h_hat_tans_by_frac=val_geom_tans["h_hat_rot"],
        layer_indices_B=tgt_data["layers_B"],
        batch_size=int(args.batch_size),
        device=device,
        h_shuf_tans_by_frac=val_geom_tans["h_hat_shuf"],
    )
    test_kl_rot, test_kl_shuf = compute_kl_plat_tans_batch(
        model_B_live,
        adapter_B_live,
        test_facts,
        prompt_meta,
        h_hat_tans_by_frac=test_geom_tans["h_hat_rot"],
        layer_indices_B=tgt_data["layers_B"],
        batch_size=int(args.batch_size),
        device=device,
        h_shuf_tans_by_frac=test_geom_tans["h_hat_shuf"],
    )
    assert val_kl_shuf is not None and test_kl_shuf is not None

    part_a_summary, val_radar_feats, test_radar_feats = run_part_a_radar(
        val_facts=val_facts,
        test_facts=test_facts,
        val_geom_subj=val_geom_subj,
        val_geom_tans=val_geom_tans,
        test_geom_subj=test_geom_subj,
        test_geom_tans=test_geom_tans,
        val_kl_rot=val_kl_rot,
        val_kl_shuf=val_kl_shuf,
        test_kl_rot=test_kl_rot,
        test_kl_shuf=test_kl_shuf,
        val_uq_B=tgt_data["val_cap_B"],
        test_uq_B=tgt_data["test_cap_B"],
        val_eval_A=dnr_data["val_eval_A"],
        val_eval_B=tgt_data["val_eval_B"],
        test_eval_A=dnr_data["test_eval_A"],
        test_eval_B=tgt_data["test_eval_B"],
        val_cmp_cme=dnr_data["val_cmp_cme"],
        test_cmp_cme=dnr_data["test_cmp_cme"],
        val_b_self_gen=tgt_data["val_b_self_gen"],
        test_b_self_gen=tgt_data["test_b_self_gen"],
        seed=int(args.seed),
    )

    # ------------------------------------------------------------------
    # 5. Part B: Plato-Fuse (Soft Residual Ensembling & Baselines)
    # ------------------------------------------------------------------
    print("[probe_radar_fuse] running Part B (Plato-Fuse val tuning + blind test)...", flush=True)
    part_b_summary, fuse_per_fact = run_part_b_fuse(
        model_B=model_B_live,
        adapter_B=adapter_B_live,
        tok_B=tok_B,
        vocab_A=int(dnr_data["vocab_A"]),
        vocab_B=int(tgt_data["vocab_B"]),
        val_facts=val_facts,
        test_facts=test_facts,
        prompt_meta=prompt_meta,
        layer_indices_B=tgt_data["layers_B"],
        val_geom_subj=val_geom_subj,
        val_geom_tans=val_geom_tans,
        test_geom_subj=test_geom_subj,
        test_geom_tans=test_geom_tans,
        val_uq_A=dnr_data["val_cap_A"],
        val_uq_B=tgt_data["val_cap_B"],
        test_uq_A=dnr_data["test_cap_A"],
        test_uq_B=tgt_data["test_cap_B"],
        val_eval_A=dnr_data["val_eval_A"],
        val_eval_B=tgt_data["val_eval_B"],
        test_eval_A=dnr_data["test_eval_A"],
        test_eval_B=tgt_data["test_eval_B"],
        # Use 5-fold out-of-fold VAL predictions for adaptive_radar tuning (zero in-sample optimism!)
        val_radar_combo=val_radar_feats["radar_combo_oof"],
        test_radar_combo=test_radar_feats["radar_combo"],
        cand50_A=dnr_data["cand50_A"],
        cand50_B=tgt_data["cand50_B"],
        batch_size=int(args.batch_size),
        max_new_tokens=eff_max_new_tokens,
        device=device,
    )

    # Cleanly release Target B
    del model_B_live
    if syn_bundle is not None:
        syn_bundle["model_B"] = None
    _free_model(device)

    # ------------------------------------------------------------------
    # 6. Persist Lightweight Summary JSON & Strict '\n' Per-Fact JSONL
    # ------------------------------------------------------------------
    per_fact_records: list[dict[str, Any]] = []
    for idx, fact in enumerate(test_facts):
        a_ok = int(dnr_data["test_eval_A"]["acc_clean_no_bcd"][idx])
        b_ok = int(tgt_data["test_eval_B"]["acc_clean_no_bcd"][idx])
        cell = f"A{a_ok}_B{b_ok}"
        row = {
            "fact_id": fact.fact_id,
            "subj_id": fact.subj_id,
            "subj": fact.subj,
            "relation": fact.relation,
            "relation_type": fact.relation_type,
            "gold": fact.obj,
            "possible_answers": list(fact.possible_answers),
            "ans_unseen_in_fit": bool(not fact.ans_seen_in_fit_any),
            "ans_seen_in_fit_any": bool(fact.ans_seen_in_fit_any),
            "contingency_cell_clean": cell,
            "gen_A": dnr_data["test_eval_A"]["gen_texts"][idx],
            "gen_B": tgt_data["test_eval_B"]["gen_texts"][idx],
            "gen_fuse_best": fuse_per_fact["best_rot_eval"]["gen_texts"][idx],
            "gen_shuf_best": fuse_per_fact["best_shuf_eval"]["gen_texts"][idx],
            "gen_adaptive_entropy": fuse_per_fact["adap_ent_eval"]["gen_texts"][idx],
            "gen_adaptive_radar": fuse_per_fact["adap_rad_eval"]["gen_texts"][idx],
            "acc_A_clean": a_ok,
            "acc_A_raw": int(dnr_data["test_eval_A"]["acc_raw"][idx]),
            "acc_B_clean": b_ok,
            "acc_B_raw": int(tgt_data["test_eval_B"]["acc_raw"][idx]),
            "acc_fuse_best_clean": int(fuse_per_fact["best_rot_eval"]["acc_clean_no_bcd"][idx]),
            "acc_fuse_best_raw": int(fuse_per_fact["best_rot_eval"]["acc_raw"][idx]),
            "acc_shuf_best_clean": int(fuse_per_fact["best_shuf_eval"]["acc_clean_no_bcd"][idx]),
            "acc_shuf_best_raw": int(fuse_per_fact["best_shuf_eval"]["acc_raw"][idx]),
            "acc_adaptive_entropy_clean": int(fuse_per_fact["adap_ent_eval"]["acc_clean_no_bcd"][idx]),
            "acc_adaptive_radar_clean": int(fuse_per_fact["adap_rad_eval"]["acc_clean_no_bcd"][idx]),
            "acc_routing_maxprob_clean": int(fuse_per_fact["routing_maxprob_clean"][idx]),
            "acc_routing_cal_entropy_clean": int(fuse_per_fact["routing_cal_clean"][idx]),
            "acc_oracle50_ens_sum": int(fuse_per_fact["oracle50_ens_sum"][idx]),
            "acc_oracle50_ens_norm": int(fuse_per_fact["oracle50_ens_norm"][idx]),
            "n_cands": int(fuse_per_fact["oracle50_n_cands"][idx]),
            "max_prob_A": float(dnr_data["test_cap_A"]["max_prob"][idx]),
            "entropy_A": float(dnr_data["test_cap_A"]["entropy"][idx]),
            "logit_margin_A": float(dnr_data["test_cap_A"]["logit_margin"][idx]),
            "logp_gold_A": float(dnr_data["test_eval_A"]["logp_gold_norm"][idx]),
            "max_prob_B": float(tgt_data["test_cap_B"]["max_prob"][idx]),
            "entropy_B": float(tgt_data["test_cap_B"]["entropy"][idx]),
            "logit_margin_B": float(tgt_data["test_cap_B"]["logit_margin"][idx]),
            "logp_gold_B": float(tgt_data["test_eval_B"]["logp_gold_norm"][idx]),
            "logit_lens_kl_B": float(test_radar_feats["logit_lens_kl_B_mid55"][idx]),
            "h_B_norm_subj": float(test_radar_feats["h_B_norm_subj_mean"][idx]),
            "h_B_norm_tans": float(test_radar_feats["h_B_norm_tans_mean"][idx]),
            "d_plat": float(test_radar_feats["d_plat_tans_mean"][idx]),
            "d_plat_subj_mean": float(test_radar_feats["d_plat_subj_mean"][idx]),
            "d_plat_tans_mean": float(test_radar_feats["d_plat_tans_mean"][idx]),
            "d_plat_subj_by_frac": [float(test_geom_subj["d_plat"][k, idx]) for k in range(len(DEPTH_FRACS))],
            "d_plat_tans_by_frac": [float(test_geom_tans["d_plat"][k, idx]) for k in range(len(DEPTH_FRACS))],
            "ang_plat": float(test_radar_feats["ang_plat_tans_mean"][idx]),
            "ang_plat_subj_mean": float(test_radar_feats["ang_plat_subj_mean"][idx]),
            "ang_plat_tans_mean": float(test_radar_feats["ang_plat_tans_mean"][idx]),
            "ang_plat_subj_by_frac": [float(test_geom_subj["ang_plat"][k, idx]) for k in range(len(DEPTH_FRACS))],
            "ang_plat_tans_by_frac": [float(test_geom_tans["ang_plat"][k, idx]) for k in range(len(DEPTH_FRACS))],
            "shuf_ang_plat_subj_mean": float(test_radar_feats["shuf_ang_plat_subj_mean"][idx]),
            "shuf_ang_plat_tans_mean": float(test_radar_feats["shuf_ang_plat_tans_mean"][idx]),
            "kl_plat_tans_mean": float(test_radar_feats["kl_plat_tans_mean"][idx]),
            "kl_plat_tans_by_frac": [float(test_kl_rot[k, idx]) for k in range(len(DEPTH_FRACS))],
            "radar_combo": float(test_radar_feats["radar_combo"][idx]),
            "radar_full_combo": float(test_radar_feats["radar_full_combo"][idx]),
            "uq_only_combo": float(test_radar_feats["uq_only_combo"][idx]),
            "bb_2model_combo": float(test_radar_feats["bb_2model_combo"][idx]),
            "bb_plus_radar_combo": float(test_radar_feats["bb_plus_radar_combo"][idx]),
            "shuf_radar_combo": float(test_radar_feats["shuf_radar_combo"][idx]),
            "cmp": float(test_radar_feats["cmp"][idx]),
            "cme": float(test_radar_feats["cme"][idx]),
            "bb_llr": float(test_radar_feats["bb_llr"][idx]),
            "bb_llr_mean": float(test_radar_feats["bb_llr_mean"][idx]),
            "b_gen_empty_for_cmp": bool(dnr_data["test_cmp_cme"]["empty_gen_mask"][idx]),
            "text_disagree": float(test_radar_feats["text_disagree"][idx]),
            "one_minus_pA_Btok0": float(test_radar_feats["one_minus_pA_Btok0"][idx]),
            "alpha_adaptive_entropy": float(fuse_per_fact["alpha_test_ent"][idx]),
            "alpha_adaptive_radar": float(fuse_per_fact["alpha_test_rad"][idx]),
        }
        per_fact_records.append(sanitize_for_json(row, path=f"per_fact[{idx}]"))

    elapsed_sec = float(time.perf_counter() - t_start)

    summary = sanitize_for_json(
        {
            "probe": "plato_radar_and_fuse_v1",
            "config": {
                "donor": args.donor if not args.dryrun_synthetic else "synthetic_donor_20d",
                "target": args.target if not args.dryrun_synthetic else "synthetic_target_16d",
                "out_dir": str(out_dir),
                "n_fit_req": n_fit_req,
                "n_val_req": n_val_req,
                "n_test_req": n_test_req,
                "n_shots": int(args.n_shots),
                "batch_size": int(args.batch_size),
                "max_new_tokens": int(eff_max_new_tokens),
                "dtype": str(args.dtype),
                "device": str(device),
                "linalg_device": str(linalg_dev),
                "sequential_models": bool(sequential),
                "dryrun_synthetic": bool(args.dryrun_synthetic),
                "seed": int(args.seed),
                "blas_threads": int(eff_threads),
            },
            "models": {
                "donor": dnr_data["summary"],
                "target": tgt_data["summary"],
                "depth_fracs": list(DEPTH_FRACS),
                "layers_A": list(dnr_data["layers_A"]),
                "layers_B": list(tgt_data["layers_B"]),
                "sanity_A": dnr_data["sanity"],
                "sanity_B": tgt_data["sanity"],
            },
            "dataset": {
                "full_split_counts": full_split_counts,
                "selected_split_counts": sub_split_counts,
                "zero_subject_overlap_verified": True,
                "alignment_drops": {"fit": drop_fit, "val": drop_val, "test": drop_test},
                "test_relation_counts": dict(sorted(Counter(f.relation for f in test_facts).items())),
                "fit_relation_counts": dict(sorted(Counter(f.relation for f in fit_facts).items())),
                "test_ans_unseen_in_fit": int(sum(1 for f in test_facts if not f.ans_seen_in_fit_any)),
                "test_ans_seen_in_fit": int(sum(1 for f in test_facts if f.ans_seen_in_fit_any)),
            },
            "procrustes": procrustes_diagnostics,
            "part_a_radar": part_a_summary,
            "part_b_fuse": part_b_summary,
            "elapsed_sec": elapsed_sec,
        },
        path="summary",
    )

    summary_path = out_dir / "radar_fuse_summary.json"
    per_fact_path = out_dir / "radar_fuse_per_fact.jsonl"
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    write_jsonl_strict(per_fact_path, per_fact_records)

    print(
        f"[probe_radar_fuse] DONE in {elapsed_sec:.2f}s | "
        f"summary={summary_path} per_fact={per_fact_path} ({len(per_fact_records)} rows)",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_probe(args)


if __name__ == "__main__":
    main()
