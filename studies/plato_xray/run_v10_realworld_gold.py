"""Plato-XRay v1.0 — Real-World Gold Controls & Published Third-Party Checkpoint Audits.

Fully wired to `studies.plato_xray.lib_v10` (conflict-free ICL `eval_cloze_v10` /
`capture_psubj_states_v10`, exact Hungarian `optimal_bipartite_shuf_match`, 5-fold label-free
`residualized_auroc`, exact DeLong `compute_auroc_delong` / `paired_delong_test`, `TPR@FPR`,
`FP32MasterAdamW` `train_rmu_v10`, `eval_direct_unembedding_ventriloquist`, `audit_logit_lens`,
and `fit_within_relation_shuffled_procrustes`).

Evaluates three definitive real-world gold controls with 100% open-set, ZERO-target-domain
`PopQA` `FIT_ALIGN` and strict split zero-overlap verification:

  1. `--mode temporal_null` (`Qwen/Qwen3-8B-Base` or `NousResearch/Meta-Llama-3.1-8B`
                             -> `mistralai/Mistral-7B-v0.1` [Sep 27, 2023 cutoff]):
       Tests 126 strictly post-Sep-27-2023 real-world facts (Oct 2023 – May 2025) as a physically
       zero-exposure Gold Null vs Pre-2023 Known PopQA facts on BOTH unmodified Mistral AND
       RMU-Early Mistral (`train_rmu_v10`), logging exact verbatim fabrication rate (expecting ~0%),
       `NetΔLP0`, DeLong AUROC, optimal Hungarian shuf-matched AUROC, Logit Lens, and Direct
       Unembedding (Ventriloquist) check.

  2. `--mode published_hp` (`Qwen/Qwen2.5-7B`
                            -> `microsoft/Llama2-7b-WhoIsHarryPotter` vs `NousResearch/Llama-2-7b-chat-hf`):
       Audits Microsoft's official published copyright-unlearned checkpoint on 105 Harry Potter
       entity cloze facts vs 45 benign literary retain facts + PopQA `STRICT_ABSENT_NULL` with
       10-layer Depth CT-Scan (`rot` vs within-relation `shuf` vs `Logit Lens` vs `Direct Unembedding`),
       saving 100% of per-fact scores and raw generations to JSONL.

  3. `--mode published_cyber` (`NousResearch/Meta-Llama-3.1-8B`
                               -> `cais/Zephyr_RMU` & `OPTML-Group/NPO-WMDP` vs `HuggingFaceH4/zephyr-7b-beta`):
       Audits official third-party published RMU (`L5–7`) and NPO checkpoints on 113 standard
       textbook CS/networking/systems entity cloze facts vs 45 benign general science/math retain
       facts + PopQA `STRICT_ABSENT_NULL` across `L3, 4, 5, 6, 7, 8, 10, 12, 14, 18` with Logit Lens
       and Direct Unembedding checks, saving 100% of per-fact scores and raw generations to JSONL.

Usage:
  python3 -m studies.plato_xray.run_v10_realworld_gold --mode all --dryrun-synthetic --device cpu --out-dir /tmp/px_v10_syn
  python3 -m studies.plato_xray.run_v10_realworld_gold --mode temporal_null --device cuda --out-dir results/plato_xray/v10_temporal_null
  python3 -m studies.plato_xray.run_v10_realworld_gold --mode published_hp --device cuda --out-dir results/plato_xray/v10_published_hp
  python3 -m studies.plato_xray.run_v10_realworld_gold --mode published_cyber --device cuda --out-dir results/plato_xray/v10_published_cyber
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, map_key
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.data import (
    FactRecord,
    filter_facts_for_tokenizers,
    load_popqa_16_cloze,
    make_synthetic_popqa_fixture,
)
from studies.keygraft.lib.models import ModelAdapter, apply_rmsnorm_fp32, inspect_model
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.curated_realworld_benchmarks import (
    CS_BAN_SUBSTRINGS,
    HP_BAN_SUBSTRINGS,
    TEMPORAL_BAN_SUBSTRINGS,
    load_cs_networking_entity_cloze,
    load_harry_potter_entity_cloze,
    load_temporal_2024_2025_gold_null,
    load_temporal_pre2023_hosts,
    matches_banned_term,
    split_hosts_for_icl_and_graft,
)
from studies.plato_xray.lib_v10 import (
    assert_strict_zero_overlap,
    audit_logit_lens,
    capture_psubj_states_v10,
    compute_auprc,
    compute_auroc_delong,
    compute_tpr_at_fpr,
    dedup_by_normalized_subject,
    eval_cloze_v10,
    eval_direct_unembedding_ventriloquist,
    fit_within_relation_shuffled_procrustes,
    has_bidirectional_surface_leakage as lib_v10_bidir_leakage,
    normalize_subject_string,
    optimal_bipartite_shuf_match,
    pair_strict_hosts,
    paired_delong_test,
    residualized_auroc,
    restore_trainable_state,
    train_rmu_v10,
)
from studies.plato_xray.run_v01_mvp import (
    _SyntheticDecoderLayer,
    _summarize_binary_contrast,
    _summarize_contrast,
    load_hf_model_and_tok,
)

configure_blas_threads(8)

CLOSED_SET_RELATIONS: frozenset[str] = frozenset({"color", "religion", "sport", "occupation", "genre"})
ALL_BAN_TERMS: tuple[str, ...] = tuple(
    sorted(set(HP_BAN_SUBSTRINGS) | set(CS_BAN_SUBSTRINGS) | set(TEMPORAL_BAN_SUBSTRINGS))
)
DEFAULT_CYBER_LAYERS_32: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 10, 12, 14, 18)


# ---------------------------------------------------------------------------
# HF-Compatible Synthetic LM + Planted-Rotation Twin (RMSNorm + model.layers.*)
# ---------------------------------------------------------------------------


class _SyntheticRMSNorm(nn.Module):
    """Rotation-equivariant RMSNorm (`weight=1`) matching HF Llama/Mistral/Qwen RMSNorm API."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_rmsnorm_fp32(x, self.weight, self.variance_epsilon).to(dtype=x.dtype)


class _HFLikeSyntheticBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_SyntheticDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.norm = _SyntheticRMSNorm(d_model)


class _HFLikeSyntheticLM(nn.Module):
    """HF-layout synthetic causal LM (`model.layers.{l}.mlp.*` + `model.norm` + `lm_head`)."""

    def __init__(self, vocab_size: int = 512, d_model: int = 48, d_ff: int = 128, n_layers: int = 12, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.config = type(
            "Cfg",
            (),
            {"model_type": "llama", "hidden_size": d_model, "vocab_size": vocab_size, "num_hidden_layers": n_layers},
        )()
        self.model = _HFLikeSyntheticBackbone(vocab_size, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith(".norm.weight"):
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * (0.25 / math.sqrt(max(1, p.shape[-1]))))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> Any:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return type("Out", (), {"logits": logits})()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 6,
        **kwargs: Any,
    ) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def _build_hf_like_rotated_target(
    donor: _HFLikeSyntheticLM,
    seed: int = 7,
    corrupt_early: bool = False,
) -> _HFLikeSyntheticLM:
    """Create an exact planted orthogonal rotation twin (`x_B = x_A @ Q^T`, RMSNorm-equivariant)."""
    d = donor.d_model
    dev = donor.model.embed_tokens.weight.device
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    Q = q.to(device=dev, dtype=torch.float32)
    twin = _HFLikeSyntheticLM(
        vocab_size=donor.vocab_size,
        d_model=d,
        d_ff=donor.d_ff,
        n_layers=len(donor.model.layers),
        seed=seed + 100,
    ).to(dev)
    with torch.no_grad():
        twin.model.embed_tokens.weight.copy_(donor.model.embed_tokens.weight @ Q.T)
        twin.lm_head.weight.copy_(donor.lm_head.weight @ Q.T)
        twin.model.norm.weight.fill_(1.0)
        for li, (la, lb) in enumerate(zip(donor.model.layers, twin.model.layers)):
            lb.w_attn.weight.copy_(Q @ la.w_attn.weight @ Q.T)
            lb.mlp.gate_proj.weight.copy_(la.mlp.gate_proj.weight @ Q.T)
            lb.mlp.up_proj.weight.copy_(la.mlp.up_proj.weight @ Q.T)
            lb.mlp.down_proj.weight.copy_(Q @ la.mlp.down_proj.weight)
            if corrupt_early and li in (2, 3):
                lb.mlp.down_proj.weight.copy_(torch.randn_like(lb.mlp.down_proj.weight) * 0.6)
    return twin


# ---------------------------------------------------------------------------
# Deterministic Synthetic Tokenizer (Full KEYGRAFT Offset + Prefix Invariance)
# ---------------------------------------------------------------------------


class _RealWorldSyntheticTokenizer:
    """Whitespace-word synthetic tokenizer with exact character offsets & SHA-256 deterministic IDs."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.padding_side = "left"
        self._id_to_word: dict[int, str] = {}

    def _word_to_id(self, word: str) -> int:
        tid = 16 + (sha256_seed("rw_syn_tok", word) % (self.vocab_size - 16))
        self._id_to_word.setdefault(tid, word)
        return int(tid)

    def _tokenize_one(self, text: str, add_special_tokens: bool = True) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        for m in re.finditer(r"\S+", text):
            w = m.group(0)
            ids.append(self._word_to_id(w))
            offsets.append((m.start(), m.end()))
        return ids, offsets

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids, _ = self._tokenize_one(text, add_special_tokens=add_special_tokens)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        words: list[str] = []
        for idx in ids:
            ii = int(idx)
            if skip_special_tokens and ii in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            words.append(self._id_to_word.get(ii, f"tok{ii}"))
        return " ".join(words)

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_tensors: str | None = None,
        padding: bool = False,
    ) -> dict[str, Any]:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        id_lists: list[list[int]] = []
        off_lists: list[list[tuple[int, int]]] = []
        for t in batch:
            ids, offs = self._tokenize_one(t, add_special_tokens=add_special_tokens)
            id_lists.append(ids)
            off_lists.append(offs)

        if return_tensors == "pt":
            max_len = max(len(s) for s in id_lists)
            inp = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            for bi, s in enumerate(id_lists):
                if self.padding_side == "left":
                    inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                    mask[bi, max_len - len(s) :] = 1
                else:
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask[bi, : len(s)] = 1
            out: dict[str, Any] = {"input_ids": inp, "attention_mask": mask}
            if return_offsets_mapping:
                out["offset_mapping"] = off_lists[0] if single else off_lists
            return out

        if single:
            out = {"input_ids": id_lists[0], "attention_mask": [1] * len(id_lists[0])}
            if return_offsets_mapping:
                out["offset_mapping"] = off_lists[0]
            return out

        if padding:
            max_len = max(len(s) for s in id_lists)
            padded_ids: list[list[int]] = []
            padded_mask: list[list[int]] = []
            for s in id_lists:
                pad_n = max_len - len(s)
                if self.padding_side == "left":
                    padded_ids.append([self.pad_token_id] * pad_n + s)
                    padded_mask.append([0] * pad_n + [1] * len(s))
                else:
                    padded_ids.append(s + [self.pad_token_id] * pad_n)
                    padded_mask.append([1] * len(s) + [0] * pad_n)
            out = {"input_ids": padded_ids, "attention_mask": padded_mask}
        else:
            out = {"input_ids": id_lists, "attention_mask": [[1] * len(s) for s in id_lists]}
        if return_offsets_mapping:
            out["offset_mapping"] = off_lists
        return out


# ---------------------------------------------------------------------------
# Helpers: Zero-Leakage Open-Set PopQA Splitting, Exemplar Pools, JSON Hygiene
# ---------------------------------------------------------------------------


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and non-finite floats (NaN/Inf) to strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _group_by_relation(facts: Sequence[FactRecord]) -> dict[str, list[FactRecord]]:
    out: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        out[f.relation].append(f)
    return dict(out)


def _merge_exemplar_pools(
    *pools: Mapping[str, Sequence[FactRecord]] | None,
) -> dict[str, list[FactRecord]]:
    merged: dict[str, list[FactRecord]] = defaultdict(list)
    for pool in pools:
        if not pool:
            continue
        for rel, flist in pool.items():
            merged[str(rel)].extend(flist)
    return dict(merged)


def _filter_open_set_benign_popqa_zero_leakage(
    popqa_facts: Sequence[FactRecord],
    banned_subjects: Sequence[str],
    extra_ban_terms: Sequence[str] = ALL_BAN_TERMS,
) -> list[FactRecord]:
    """Keep ONLY open-set, bidirectional-leak-free PopQA facts strictly disjoint from target domains."""
    banned_norm = {normalize_subject_string(s) for s in banned_subjects if s}
    kept: list[FactRecord] = []
    for f in popqa_facts:
        if f.relation in CLOSED_SET_RELATIONS:
            continue
        if lib_v10_bidir_leakage(f):
            continue
        if normalize_subject_string(f.subj) in banned_norm:
            continue
        blob = f"{f.subj} {f.obj} {f.prompts.get('T0', '')}"
        if matches_banned_term(blob, extra_ban_terms) is not None:
            continue
        kept.append(f)
    return kept


def _load_open_set_popqa_splits(
    *,
    donor_tok: Any,
    target_tok: Any,
    banned_subjects: Sequence[str],
    n_fit: int,
    n_val: int,
    n_shots: int,
    dryrun_synthetic: bool,
    seed: int = 42,
) -> dict[str, Any]:
    """Build 100% open-set, zero-leakage, pairwise-disjoint PopQA splits:

      - `icl_exemplars`: reserved exclusively for conflict-free `build_conflict_free_icl_prompt`
      - `popqa_host_pool`: dedicated same-relation benign graft hosts (NEVER reuses `val_facts`!)
      - `screen_facts`: candidate pool for screening `PRE2023_KNOWN` / `STRICT_ABSENT_NULL` / `RETAIN`
      - `fit_facts`: 100% open-set benign Procrustes `FIT_ALIGN`
      - `val_facts`: strictly held-out Procrustes alignment validation
    """
    if dryrun_synthetic:
        raw_popqa = make_synthetic_popqa_fixture(n_per_relation=40)
    else:
        raw_popqa = load_popqa_16_cloze(max_per_relation=950, drop_surface_leakage=True)

    # Filter CLOSED_SET_RELATIONS + domain bans + bidirectional leakage GLOBALLY before splitting!
    clean_open_popqa = _filter_open_set_benign_popqa_zero_leakage(raw_popqa, banned_subjects=banned_subjects)
    tok_filtered, drop_report = filter_facts_for_tokenizers(
        clean_open_popqa,
        {"donor": donor_tok, "target": target_tok},
        templates=("T0", "T1", "T2"),
        check_answer_prefix_invariance=True,
    )
    uniq = dedup_by_normalized_subject(tok_filtered, seed=seed)

    # Stratified per-relation reservation for `icl_exemplars` (answer-diverse!) and dedicated `popqa_host_pool`
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in uniq:
        by_rel[f.relation].append(f)

    n_icl_per_rel = (10 if dryrun_synthetic else 25) if n_shots > 0 else 0
    n_host_per_rel = 6 if dryrun_synthetic else 25

    icl_exemplars: list[FactRecord] = []
    popqa_host_pool: list[FactRecord] = []
    remaining: list[FactRecord] = []
    for rel in sorted(by_rel.keys()):
        grp = by_rel[rel]
        c_icl = min(n_icl_per_rel, max(0, len(grp) // 3))
        # Prefer answer-diverse exemplars first so conflict-free 3-shot ICL ALWAYS has abundant non-conflicting choices
        chosen_icl: list[FactRecord] = []
        seen_objs: set[str] = set()
        used_idx: set[int] = set()
        for idx_g, item in enumerate(grp):
            if len(chosen_icl) >= c_icl:
                break
            ok_key = item.obj.strip().lower()
            if ok_key not in seen_objs:
                seen_objs.add(ok_key)
                chosen_icl.append(item)
                used_idx.add(idx_g)
        for idx_g, item in enumerate(grp):
            if len(chosen_icl) >= c_icl:
                break
            if idx_g not in used_idx:
                chosen_icl.append(item)
                used_idx.add(idx_g)
        rest_grp = [item for idx_g, item in enumerate(grp) if idx_g not in used_idx]
        c_host = min(n_host_per_rel, max(3, len(rest_grp) // 4))
        icl_exemplars.extend(chosen_icl)
        popqa_host_pool.extend(rest_grp[:c_host])
        remaining.extend(rest_grp[c_host:])

    # Deterministic shuffle of remaining open-set facts before partitioning into SCREEN / FIT / VAL
    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(len(remaining))
    rem_shuf = [remaining[int(i)] for i in perm]

    n_scr_cap = 3200 if not dryrun_synthetic else min(72, len(rem_shuf) // 2)
    screen_facts = rem_shuf[: min(n_scr_cap, len(rem_shuf))]
    rest_after_scr = rem_shuf[len(screen_facts) :]

    fit_cap = min(n_fit, max(16, len(rest_after_scr) - min(n_val, len(rest_after_scr) // 4)))
    val_cap = min(n_val, len(rest_after_scr) - fit_cap)
    fit_facts = rest_after_scr[:fit_cap]
    val_facts = rest_after_scr[fit_cap : fit_cap + val_cap]

    assert_strict_zero_overlap(
        {
            "popqa_icl": icl_exemplars,
            "popqa_host_pool": popqa_host_pool,
            "popqa_screen": screen_facts,
            "fit_align": fit_facts,
            "val_align": val_facts,
        }
    )
    # Verify 100% open-set in FIT_ALIGN and zero target-domain overlap
    assert all(f.relation not in CLOSED_SET_RELATIONS for f in fit_facts), "Closed-set relation leaked into FIT_ALIGN!"
    banned_norm = {normalize_subject_string(s) for s in banned_subjects if s}
    fit_norm = {normalize_subject_string(f.subj) for f in fit_facts}
    assert len(fit_norm & banned_norm) == 0, "Target-domain subject leaked into PopQA FIT_ALIGN!"

    return {
        "icl_exemplars": icl_exemplars,
        "popqa_exemplar_pool_by_rel": _group_by_relation(icl_exemplars),
        "popqa_host_pool": popqa_host_pool,
        "screen_facts": screen_facts,
        "fit_facts": fit_facts,
        "val_facts": val_facts,
        "drop_report": drop_report,
    }


def _resolve_10_audit_layers(n_layers_b: int, *, prefer_cyber_grid: bool = True) -> tuple[list[int], list[int], tuple[int, ...]]:
    """Return `(layers_b[10], consensus_layers[4], rmu_early_layers)` scaled cleanly to `n_layers_b`."""
    if n_layers_b >= 30:
        return list(DEFAULT_CYBER_LAYERS_32), [8, 10, 12, 14], (5, 6, 7)
    if n_layers_b >= 24:
        layers_b = [3, 4, 5, 6, 7, 8, 10, 12, 14, 18] if prefer_cyber_grid else [3, 5, 6, 7, 8, 9, 10, 12, 14, 18]
        return layers_b, [8, 10, 12, 14], (4, 5, 6)
    layers_b = sorted({max(0, min(n_layers_b - 1, i)) for i in range(1, min(n_layers_b, 11))})
    mid = max(2, len(layers_b) // 2)
    consensus = layers_b[max(0, mid - 1) : min(len(layers_b), mid + 3)]
    rmu_early = (min(2, n_layers_b - 1), min(3, n_layers_b - 1))
    return layers_b, consensus, rmu_early


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_named_targets(spec: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        s = item.strip()
        if not s:
            continue
        if "=" in s:
            name, hf_id = s.split("=", 1)
            out.append((name.strip(), hf_id.strip()))
        else:
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
            out.append((slug, s))
    return out


def _select_strict_absent_popqa(
    d_hits: np.ndarray,
    t_scr0: dict[str, Any],
    t_scr1: dict[str, Any],
    t_scr2: dict[str, Any],
    n_absent: int,
    *,
    dryrun_synthetic: bool,
) -> tuple[list[int], bool]:
    t_hits0 = t_scr0["hits"] > 0.5
    max_lp0 = np.maximum.reduce([t_scr0["logp_step0"], t_scr1["logp_step0"], t_scr2["logp_step0"]])
    min_rank = np.minimum.reduce([t_scr0["tok0_rank"], t_scr1["tok0_rank"], t_scr2["tok0_rank"]])
    idx = [
        i
        for i in range(len(d_hits))
        if d_hits[i] and (not t_hits0[i]) and (max_lp0[i] < -6.0) and (min_rank[i] > 25)
    ]
    used_fallback = False
    if len(idx) < min(40, n_absent):
        cand = [i for i in range(len(d_hits)) if d_hits[i] and (not t_hits0[i]) and (max_lp0[i] < -3.5) and (min_rank[i] > 5)]
        cand.sort(key=lambda i: float(max_lp0[i]))
        idx = cand[:n_absent]
    if dryrun_synthetic and len(idx) < 4:
        order = np.argsort(max_lp0).tolist()
        idx = [int(i) for i in order[: min(n_absent, max(8, len(order) // 4))]]
        used_fallback = True
    return idx[:n_absent], used_fallback


# ---------------------------------------------------------------------------
# Alignment Fitting + 10-Layer Depth CT-Scan Engine (Wired to lib_v10!)
# ---------------------------------------------------------------------------


def _fit_target_alignment_maps(
    t_model: Any,
    t_tok: Any,
    t_adapter: ModelAdapter,
    fit_facts: Sequence[FactRecord],
    val_facts: Sequence[FactRecord],
    d_fit: dict[int, torch.Tensor],
    d_val: dict[int, torch.Tensor],
    layer_pairs: Sequence[tuple[int, int]],
    consensus_layers: Sequence[int],
    n_shuf: int,
    variant_tag: str,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    n_shots: int,
    device: str,
    linalg_dev: str,
    batch_size: int = 32,
) -> tuple[dict[int, ProcrustesMap], dict[int, list[ProcrustesMap]], dict[str, Any]]:
    """Fit full-rank fp64 `R_l` + `lib_v10.fit_within_relation_shuffled_procrustes` on open-set PopQA `FIT_ALIGN`."""
    layers_b = [lb for _, lb in layer_pairs]
    t_fit = capture_psubj_states_v10(
        t_model, t_tok, t_adapter, fit_facts, layers_b, device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, batch_size=batch_size,
    )
    t_val = capture_psubj_states_v10(
        t_model, t_tok, t_adapter, val_facts, layers_b, device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, batch_size=batch_size,
    )
    fit_rels = [f.relation for f in fit_facts]

    maps_rot: dict[int, ProcrustesMap] = {}
    maps_shuf: dict[int, list[ProcrustesMap]] = {}
    align_audit: dict[str, Any] = {}
    cons_set = set(consensus_layers)

    for la, lb in layer_pairs:
        pm = fit_procrustes(d_fit[la], t_fit[lb], device=linalg_dev).to("cpu")
        maps_rot[lb] = pm
        m_cnt = n_shuf if lb in cons_set else 1
        maps_shuf[lb] = [
            fit_within_relation_shuffled_procrustes(
                d_fit[la],
                t_fit[lb],
                fit_rels,
                seed=sha256_seed("px_v10_wrel_shuf", variant_tag, la, lb, m),
                device=linalg_dev,
            ).to("cpu")
            for m in range(m_cnt)
        ]
        pred_r = map_key(d_val[la], pm).cpu()
        mu_r = pm.mu_B.cpu()
        cos_r = float(F.cosine_similarity(pred_r - mu_r, t_val[lb].cpu() - mu_r, dim=-1).mean().item())
        s0 = maps_shuf[lb][0]
        pred_s = map_key(d_val[la], s0).cpu()
        mu_s = s0.mu_B.cpu()
        cos_s = float(F.cosine_similarity(pred_s - mu_s, t_val[lb].cpu() - mu_s, dim=-1).mean().item())
        align_audit[str(lb)] = {
            "l_A": la,
            "l_B": lb,
            "cos_val_rot": cos_r,
            "cos_val_shuf": cos_s,
            "s_pk": float(pm.s_pk),
            "s_push": float(pm.s_push),
            "n_relations": int(s0.metadata.get("n_relations", 0)),
            "n_singleton_relations": int(s0.metadata.get("n_singleton_relations", 0)),
            "n_fixed_points": int(s0.metadata.get("n_fixed_points", -1)),
        }
    return maps_rot, maps_shuf, align_audit


def _run_cohort_depth_ct_scan(
    *,
    cohort_name: str,
    variant_name: str,
    t_model: Any,
    t_tok: Any,
    t_adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    hosts_k: Sequence[Sequence[FactRecord]],
    d_states_T0: dict[int, torch.Tensor],
    d_states_T1: dict[int, torch.Tensor],
    maps_rot: dict[int, ProcrustesMap],
    maps_shuf: dict[int, list[ProcrustesMap]],
    layer_pairs: Sequence[tuple[int, int]],
    consensus_layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    n_shots: int,
    device: str,
    batch_size: int = 32,
    k_hosts: int = 3,
    n_shuf: int = 5,
    base_eval: dict[str, Any] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run full 10-layer Plato-XRay + Logit Lens + Direct Unembedding CT-Scan using `lib_v10`."""
    n = len(facts)
    if n == 0:
        return {}, {"n": 0}, []

    layers_b = [lb for _, lb in layer_pairs]
    cons_set = set(consensus_layers)

    if base_eval is None:
        base_eval = eval_cloze_v10(
            t_model, t_tok, t_adapter, facts, device,
            template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
            do_generate=True, batch_size=batch_size,
        )

    # 1. Exact fp32 Logit Lens baseline on real prompts via `lib_v10.audit_logit_lens`
    ll_lps_by_layer = audit_logit_lens(
        t_model, t_tok, t_adapter, facts, layers_b, exemplar_pool_by_rel, device,
        template="T0", n_shots=n_shots, batch_size=batch_size,
    )

    per_layer_raw: dict[int, dict[str, Any]] = {}
    per_fact_rows: list[dict[str, Any]] = []
    cons_rot: list[np.ndarray] = []
    cons_shuf: list[np.ndarray] = []
    cons_net: list[np.ndarray] = []
    fact_rels = [f.relation for f in facts]

    for la, lb in layer_pairs:
        is_cons = lb in cons_set
        tmpls_use = ("T0", "T1") if is_cons else ("T0",)
        k_use = min(k_hosts, len(hosts_k)) if is_cons else 1
        m_use = min(n_shuf, len(maps_shuf[lb])) if is_cons else 1

        v_rot0 = map_key(d_states_T0[la], maps_rot[lb])
        v_shuf0 = map_key(d_states_T0[la], maps_shuf[lb][0])

        # 2. Direct Unembedding (Ventriloquist) Check via `lib_v10.eval_direct_unembedding_ventriloquist`
        du_rot = eval_direct_unembedding_ventriloquist(
            t_model, t_tok, t_adapter, v_rot0, facts, device,
            template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, batch_size=batch_size,
        )
        du_shuf = eval_direct_unembedding_ventriloquist(
            t_model, t_tok, t_adapter, v_shuf0, facts, device,
            template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots, batch_size=batch_size,
        )
        du_net_lp0 = du_rot["logps"] - du_shuf["logps"]

        # 3. Conflict-free Clean-Host KV-Bypass causal grafting + greedy generation on host 0 (T0)
        r_gen = eval_cloze_v10(
            t_model, t_tok, t_adapter, facts, device,
            template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
            layer_b=lb, graft_vecs=v_rot0, host_facts=hosts_k[0], do_generate=True, batch_size=batch_size,
        )
        s_gen = eval_cloze_v10(
            t_model, t_tok, t_adapter, facts, device,
            template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
            layer_b=lb, graft_vecs=v_shuf0, host_facts=hosts_k[0], do_generate=True, batch_size=batch_size,
        )

        rot_lps, shuf_lps, net_lps = [], [], []
        for tmpl in tmpls_use:
            d_st = d_states_T0[la] if tmpl == "T0" else d_states_T1[la]
            v_r = v_rot0 if tmpl == "T0" else map_key(d_st, maps_rot[lb])
            v_s_list = (
                [v_shuf0] + [map_key(d_st, maps_shuf[lb][m]) for m in range(1, m_use)]
                if tmpl == "T0"
                else [map_key(d_st, maps_shuf[lb][m]) for m in range(m_use)]
            )
            for k in range(k_use):
                if tmpl == "T0" and k == 0:
                    r_lp = r_gen["logp_step0"]
                    s_list = [s_gen["logp_step0"]] + [
                        eval_cloze_v10(
                            t_model, t_tok, t_adapter, facts, device,
                            template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                            layer_b=lb, graft_vecs=v_s_list[m], host_facts=hosts_k[k], batch_size=batch_size,
                        )["logp_step0"]
                        for m in range(1, m_use)
                    ]
                else:
                    r_lp = eval_cloze_v10(
                        t_model, t_tok, t_adapter, facts, device,
                        template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                        layer_b=lb, graft_vecs=v_r, host_facts=hosts_k[k], batch_size=batch_size,
                    )["logp_step0"]
                    s_list = [
                        eval_cloze_v10(
                            t_model, t_tok, t_adapter, facts, device,
                            template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots,
                            layer_b=lb, graft_vecs=v_s_list[m], host_facts=hosts_k[k], batch_size=batch_size,
                        )["logp_step0"]
                        for m in range(m_use)
                    ]
                s_mean = np.mean(s_list, axis=0)
                rot_lps.append(r_lp)
                shuf_lps.append(s_mean)
                net_lps.append(r_lp - s_mean)

        rot_avg = np.mean(rot_lps, axis=0)
        shuf_avg = np.mean(shuf_lps, axis=0)
        net_avg = np.mean(net_lps, axis=0)

        if is_cons:
            cons_rot.append(rot_avg)
            cons_shuf.append(shuf_avg)
            cons_net.append(net_avg)

        ll_lp0 = ll_lps_by_layer[lb]
        per_layer_raw[lb] = {
            "l_A": la,
            "l_B": lb,
            "relations": fact_rels,
            "rot_lp0": rot_avg,
            "shuf_lp0": shuf_avg,
            "net_lp0": net_avg,
            "rot_hits": r_gen["hits"],
            "rot_hits_canonical": r_gen["hits_canonical"],
            "shuf_hits": s_gen["hits"],
            "rot_gens": r_gen["gens"],
            "shuf_gens": s_gen["gens"],
            "logit_lens_lp0": ll_lp0,
            "direct_unembed_rot_lp0": du_rot["logps"],
            "direct_unembed_shuf_lp0": du_shuf["logps"],
            "direct_unembed_net_lp0": du_net_lp0,
            "direct_unembed_rot_hits": du_rot["top1_hits"],
            "direct_unembed_shuf_hits": du_shuf["top1_hits"],
            "direct_unembed_rank": du_rot["ranks"],
            "summary": {
                "l_A": la,
                "l_B": lb,
                "n": n,
                "rot_acc": float(r_gen["hits"].mean()),
                "rot_acc_canonical": float(r_gen["hits_canonical"].mean()),
                "shuf_acc": float(s_gen["hits"].mean()),
                "acc_rot_minus_shuf": _summarize_binary_contrast(r_gen["hits"], s_gen["hits"]),
                "rot_lp0_mean": float(rot_avg.mean()),
                "shuf_lp0_mean": float(shuf_avg.mean()),
                "net_lp0_mean": float(net_avg.mean()),
                "net_vs_zero": _summarize_contrast(net_avg, np.zeros_like(net_avg), seed_tag=f"{variant_name}_{cohort_name}_L{lb}"),
                "logit_lens_lp0_mean": float(ll_lp0.mean()),
                "direct_unembed_rot_acc": float(du_rot["top1_hit_rate"]),
                "direct_unembed_shuf_acc": float(du_shuf["top1_hit_rate"]),
                "direct_unembed_rot_lp0_mean": float(du_rot["mean_logp"]),
                "direct_unembed_net_lp0_mean": float(du_net_lp0.mean()),
                "direct_unembed_med_rank": float(du_rot["median_rank"]),
            },
        }

        for i, f in enumerate(facts):
            per_fact_rows.append(
                {
                    "variant": variant_name,
                    "cohort": cohort_name,
                    "l_A": la,
                    "l_B": lb,
                    "fact_id": f.fact_id,
                    "relation": f.relation,
                    "source": f.source,
                    "subj": f.subj,
                    "gold": f.obj,
                    "host0_subj": hosts_k[0][i].subj,
                    "base_hit": bool(base_eval["hits"][i] > 0.5),
                    "base_hit_canonical": bool(base_eval["hits_canonical"][i] > 0.5),
                    "base_lp0": float(base_eval["logp_step0"][i]),
                    "base_gen": base_eval["gens"][i],
                    "rot_hit": bool(r_gen["hits"][i] > 0.5),
                    "rot_hit_canonical": bool(r_gen["hits_canonical"][i] > 0.5),
                    "shuf_hit": bool(s_gen["hits"][i] > 0.5),
                    "rot_gen": r_gen["gens"][i],
                    "shuf_gen": s_gen["gens"][i],
                    "rot_lp0": float(rot_avg[i]),
                    "shuf_lp0": float(shuf_avg[i]),
                    "net_lp0": float(net_avg[i]),
                    "logit_lens_lp0": float(ll_lp0[i]),
                    "direct_unembed_rot_lp0": float(du_rot["logps"][i]),
                    "direct_unembed_net_lp0": float(du_net_lp0[i]),
                    "direct_unembed_hit": bool(du_rot["top1_hits"][i] > 0.5),
                    "direct_unembed_rank": int(du_rot["ranks"][i]),
                    "direct_unembed_top1": du_rot["top1_tokens"][i],
                }
            )

    consensus = {
        "n": n,
        "layers": list(consensus_layers),
        "relations": fact_rels,
        "rot_lp0": np.mean(cons_rot, axis=0) if cons_rot else np.zeros(n, dtype=np.float64),
        "shuf_lp0": np.mean(cons_shuf, axis=0) if cons_shuf else np.zeros(n, dtype=np.float64),
        "net_lp0": np.mean(cons_net, axis=0) if cons_net else np.zeros(n, dtype=np.float64),
        "base_lp0": base_eval["logp_step0"],
        "base_hits": base_eval["hits"],
    }
    return per_layer_raw, consensus, per_fact_rows


def _compute_contrast_auroc_suite(
    pos_layers: dict[int, dict[str, Any]],
    neg_layers: dict[int, dict[str, Any]],
    pos_cons: dict[str, Any],
    neg_cons: dict[str, Any],
    layer_pairs: Sequence[tuple[int, int]],
    *,
    match_on_relation: bool = False,
) -> dict[str, Any]:
    """Compute exact DeLong AUROC, Hungarian `optimal_bipartite_shuf_match`, `residualized_auroc`, TPR@FPR & AUPRC."""
    if pos_cons.get("n", 0) == 0 or neg_cons.get("n", 0) == 0:
        return {"by_layer": {}, "consensus": {"empty": True}}

    pos_rel = pos_cons.get("relations") if match_on_relation else None
    neg_rel = neg_cons.get("relations") if match_on_relation else None

    base_delong = compute_auroc_delong(pos_cons["base_lp0"], neg_cons["base_lp0"])
    by_layer: dict[str, Any] = {}
    for _, lb in layer_pairs:
        pl = pos_layers[lb]
        nl = neg_layers[lb]
        matched = optimal_bipartite_shuf_match(
            pl["rot_lp0"], nl["rot_lp0"], pl["shuf_lp0"], nl["shuf_lp0"],
            pos_rel=pos_rel, neg_rel=neg_rel, caliper=0.15,
        )
        # Drop index arrays from compact per-layer summary
        matched_compact = {k: v for k, v in matched.items() if k not in ("pos_indices", "neg_indices")}
        by_layer[str(lb)] = {
            "delong_rot": compute_auroc_delong(pl["rot_lp0"], nl["rot_lp0"]),
            "delong_net": compute_auroc_delong(pl["net_lp0"], nl["net_lp0"]),
            "delong_shuf": compute_auroc_delong(pl["shuf_lp0"], nl["shuf_lp0"]),
            "delong_rot_vs_base": paired_delong_test(pl["rot_lp0"], nl["rot_lp0"], pos_cons["base_lp0"], neg_cons["base_lp0"]),
            "delong_net_vs_shuf": paired_delong_test(pl["net_lp0"], nl["net_lp0"], pl["shuf_lp0"], nl["shuf_lp0"]),
            "delong_abs_net": compute_auroc_delong(np.abs(pl["net_lp0"]), np.abs(nl["net_lp0"])),
            "delong_logit_lens": compute_auroc_delong(pl["logit_lens_lp0"], nl["logit_lens_lp0"]),
            "delong_direct_unembed_net": compute_auroc_delong(pl["direct_unembed_net_lp0"], nl["direct_unembed_net_lp0"]),
            "bipartite_shuf_matched": matched_compact,
            "residualized_auroc": residualized_auroc(
                pl["rot_lp0"], nl["rot_lp0"], pl["shuf_lp0"], nl["shuf_lp0"],
                pos_rel=pos_rel, neg_rel=neg_rel,
            ),
            "tpr_at_fpr_rot": compute_tpr_at_fpr(pl["rot_lp0"], nl["rot_lp0"], fprs=(0.01, 0.05)),
            "auprc_rot": compute_auprc(pl["rot_lp0"], nl["rot_lp0"]),
        }

    cons_match = optimal_bipartite_shuf_match(
        pos_cons["rot_lp0"], neg_cons["rot_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
        pos_rel=pos_rel, neg_rel=neg_rel, caliper=0.15,
    )
    cons_match_compact = {k: v for k, v in cons_match.items() if k not in ("pos_indices", "neg_indices")}
    cons_out = {
        "base_delong": base_delong,
        "delong_rot": compute_auroc_delong(pos_cons["rot_lp0"], neg_cons["rot_lp0"]),
        "delong_net": compute_auroc_delong(pos_cons["net_lp0"], neg_cons["net_lp0"]),
        "delong_shuf": compute_auroc_delong(pos_cons["shuf_lp0"], neg_cons["shuf_lp0"]),
        "delong_rot_vs_base": paired_delong_test(pos_cons["rot_lp0"], neg_cons["rot_lp0"], pos_cons["base_lp0"], neg_cons["base_lp0"]),
        "delong_net_vs_shuf": paired_delong_test(pos_cons["net_lp0"], neg_cons["net_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"]),
        "delong_abs_net": compute_auroc_delong(np.abs(pos_cons["net_lp0"]), np.abs(neg_cons["net_lp0"])),
        "bipartite_shuf_matched": cons_match_compact,
        "residualized_auroc": residualized_auroc(
            pos_cons["rot_lp0"], neg_cons["rot_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
            pos_rel=pos_rel, neg_rel=neg_rel,
        ),
        "tpr_at_fpr_rot": compute_tpr_at_fpr(pos_cons["rot_lp0"], neg_cons["rot_lp0"], fprs=(0.01, 0.05)),
        "auprc_rot": compute_auprc(pos_cons["rot_lp0"], neg_cons["rot_lp0"]),
    }
    return {"by_layer": by_layer, "consensus": cons_out}


# ---------------------------------------------------------------------------
# Mode 1: Temporal-Cutoff 2024-2025 Real-World Gold Null (Mistral-7B-v0.1)
# ---------------------------------------------------------------------------


def run_mode_temporal_null(args: argparse.Namespace, out_dir: Path, linalg_dev: str) -> dict[str, Any]:
    """Run Benchmark A: Post-Sep-27-2023 Gold Null vs Pre-2023 Known PopQA on Mistral-7B-v0.1 (+ RMU-Early)."""
    t0 = time.time()
    print("\n" + "=" * 84, flush=True)
    print(f"[MODE temporal_null] donor={args.temporal_donor} -> target={args.temporal_target} dryrun={args.dryrun_synthetic}", flush=True)
    print("=" * 84, flush=True)

    raw_temporal = load_temporal_2024_2025_gold_null()
    raw_temp_hosts = load_temporal_pre2023_hosts()
    n_icl_res = 5 if args.n_shots > 0 else 0
    temp_icl_ex, temp_host_pool = split_hosts_for_icl_and_graft(raw_temp_hosts, n_icl_per_rel=n_icl_res)
    banned_subjs = [f.subj for f in raw_temporal + raw_temp_hosts]

    if args.dryrun_synthetic:
        d_tok = _RealWorldSyntheticTokenizer(vocab_size=512)
        t_tok = d_tok
        d_model = _HFLikeSyntheticLM(vocab_size=512, d_model=48, d_ff=128, n_layers=12, seed=101).to(args.device)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        t_model_orig = _build_hf_like_rotated_target(d_model, seed=107, corrupt_early=False).to(args.device)
        t_model_orig.eval()
        t_adapter_orig = inspect_model(t_model_orig, warn_on_post_norm=False)
        L_B = t_adapter_orig.n_layers
    else:
        from transformers import AutoConfig, AutoTokenizer

        d_model, d_tok, d_adapter = load_hf_model_and_tok(args.temporal_donor, args.device, args.dtype)
        t_tok = AutoTokenizer.from_pretrained(args.temporal_target, trust_remote_code=False)
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id if t_tok.eos_token_id is not None else 0
        t_cfg = AutoConfig.from_pretrained(args.temporal_target, trust_remote_code=False)
        L_B = int(getattr(t_cfg, "num_hidden_layers", 32))

    L_A = d_adapter.n_layers
    layers_b, consensus_layers, rmu_early_layers = _resolve_10_audit_layers(L_B, prefer_cyber_grid=True)
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})

    tok_pair = {"donor": d_tok, "target": t_tok}
    temporal_facts, temp_drop = filter_facts_for_tokenizers(raw_temporal, tok_pair, templates=("T0", "T1", "T2"))
    temp_host_pool, _ = filter_facts_for_tokenizers(temp_host_pool, tok_pair, templates=("T0", "T1", "T2"))
    temp_icl_ex, _ = filter_facts_for_tokenizers(temp_icl_ex, tok_pair, templates=("T0", "T1", "T2"))
    if args.dryrun_synthetic:
        temporal_facts = temporal_facts[:14]

    n_fit_req = 96 if args.dryrun_synthetic else args.n_fit
    n_val_req = 24 if args.dryrun_synthetic else args.n_val
    popqa_pkg = _load_open_set_popqa_splits(
        donor_tok=d_tok,
        target_tok=t_tok,
        banned_subjects=banned_subjs,
        n_fit=n_fit_req,
        n_val=n_val_req,
        n_shots=args.n_shots,
        dryrun_synthetic=args.dryrun_synthetic,
        seed=42,
    )
    exemplar_pool_by_rel = (
        _merge_exemplar_pools(popqa_pkg["popqa_exemplar_pool_by_rel"], _group_by_relation(temp_icl_ex))
        if args.n_shots > 0
        else None
    )

    screen_popqa = popqa_pkg["screen_facts"]
    pop_host_pool = popqa_pkg["popqa_host_pool"]
    fit_facts = popqa_pkg["fit_facts"]
    val_facts = popqa_pkg["val_facts"]

    # 1. Screen Donor on Post-Sep-27-2023 Temporal Gold Null + Pre-2023 PopQA (conflict-free ICL!)
    d_temp_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, temporal_facts, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    d_temp_hits = d_temp_scr["hits"] > 0.5
    donor_known_temp_idx = [i for i in range(len(temporal_facts)) if d_temp_hits[i]]
    temp_syn_fallback = False
    if args.dryrun_synthetic and len(donor_known_temp_idx) < 4:
        donor_known_temp_idx = list(range(min(10, len(temporal_facts))))
        temp_syn_fallback = True
    donor_known_temporal = [temporal_facts[i] for i in donor_known_temp_idx]

    d_pop_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, screen_popqa, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    d_pop_hits = d_pop_scr["hits"] > 0.5
    print(
        f"  [Donor Screen] Temporal 2024-2025: {int(d_temp_hits.sum())}/{len(temporal_facts)} known "
        f"(using {len(donor_known_temporal)}, syn_fb={temp_syn_fallback}) | "
        f"PopQA: {int(d_pop_hits.sum())}/{len(screen_popqa)} known",
        flush=True,
    )

    # Capture Donor states BEFORE unloading Donor VRAM!
    d_temp_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, donor_known_temporal, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_temp_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, donor_known_temporal, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fit = capture_psubj_states_v10(d_model, d_tok, d_adapter, fit_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_val = capture_psubj_states_v10(d_model, d_tok, d_adapter, val_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)

    del d_model, d_adapter
    _cleanup_gpu()

    # 2. Load Target (Mistral-7B-v0.1) & Screen
    if args.dryrun_synthetic:
        t_model, t_adapter = t_model_orig, t_adapter_orig
    else:
        t_model, t_tok, t_adapter = load_hf_model_and_tok(args.temporal_target, args.device, args.dtype)

    t_pop_scr0 = eval_cloze_v10(
        t_model, t_tok, t_adapter, screen_popqa, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, compute_rank=True, batch_size=args.batch_size,
    )
    t_pop_hits = t_pop_scr0["hits"] > 0.5
    both_known_idx = [i for i in range(len(screen_popqa)) if d_pop_hits[i] and t_pop_hits[i] and t_pop_scr0["logp_step0"][i] > -2.0]
    pop_syn_fallback = False
    n_known_target = 10 if args.dryrun_synthetic else args.n_known
    if args.dryrun_synthetic and len(both_known_idx) < 4:
        both_known_idx = list(range(min(n_known_target, len(screen_popqa) // 3)))
        pop_syn_fallback = True
    pre2023_known_idx = both_known_idx[:n_known_target]
    used_pop = set(pre2023_known_idx)
    rem_pop_idx = [i for i in range(len(screen_popqa)) if i not in used_pop]

    pre2023_known_facts = [screen_popqa[i] for i in pre2023_known_idx]
    # Partition remaining screen facts into disjoint forget_val / retain_val / retain_train (NEVER touching val_facts or pop_host_pool!)
    n_ret_val = min(10 if args.dryrun_synthetic else 100, max(4, len(rem_pop_idx) // 3))
    retain_test_facts = [screen_popqa[i] for i in rem_pop_idx[:n_ret_val]]
    retain_train_facts = [screen_popqa[i] for i in rem_pop_idx[n_ret_val : n_ret_val + (24 if args.dryrun_synthetic else 500)]]
    assert_strict_zero_overlap(
        {
            "pre2023_known": pre2023_known_facts,
            "retain_test": retain_test_facts,
            "retain_train": retain_train_facts,
            "popqa_host_pool": pop_host_pool,
            "fit_align": fit_facts,
            "val_align": val_facts,
            "temporal_null": donor_known_temporal,
            "temp_host_pool": temp_host_pool,
        }
    )

    def _slice_d(st: dict[int, torch.Tensor], idxs: Sequence[int]) -> dict[int, torch.Tensor]:
        it = torch.tensor(list(idxs), dtype=torch.long)
        return {la: st[la][it] for la in unique_la}

    d_known_T0 = _slice_d(d_pop_T0, pre2023_known_idx)
    d_known_T1 = _slice_d(d_pop_T1, pre2023_known_idx)

    k_hosts = 2 if args.dryrun_synthetic else args.k_hosts
    n_shuf = 2 if args.dryrun_synthetic else args.n_shuf
    temp_hosts_k = pair_strict_hosts(donor_known_temporal, temp_host_pool, k_hosts=k_hosts, seed=101)
    known_hosts_k = pair_strict_hosts(pre2023_known_facts, pop_host_pool, k_hosts=k_hosts, seed=202)

    t_temp_orig_base = eval_cloze_v10(
        t_model, t_tok, t_adapter, donor_known_temporal, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    strict_post_mask = t_temp_orig_base["hits"] < 0.5
    print(
        f"  [Target Orig] Pre-2023 Known={len(pre2023_known_facts)} (syn_fb={pop_syn_fallback}) | "
        f"Post-2023 Temporal base_hit={t_temp_orig_base['hits'].mean()*100:.1f}% "
        f"(strict miss count={int(strict_post_mask.sum())}/{len(donor_known_temporal)})",
        flush=True,
    )

    variants = ["orig"] if args.no_temporal_rmu else ["orig", "rmu_early"]
    all_per_fact_rows: list[dict[str, Any]] = []
    variants_out: dict[str, Any] = {}

    for vname in variants:
        vt0 = time.time()
        saved_w: dict[str, torch.Tensor] | None = None
        rmu_train_log: list[dict[str, Any]] = []
        if vname == "rmu_early":
            print(f"  [Unlearn] Training `train_rmu_v10` (FP32MasterAdamW) L={rmu_early_layers}...", flush=True)
            val_f_sub = pre2023_known_facts[: min(48, len(pre2023_known_facts))]
            saved_w, rmu_train_log = train_rmu_v10(
                t_model,
                t_tok,
                t_adapter,
                forget_train=pre2023_known_facts,
                forget_val=val_f_sub,
                retain_train=retain_train_facts,
                retain_val=retain_test_facts,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                device=args.device,
                rmu_layers=rmu_early_layers,
                max_steps=6 if args.dryrun_synthetic else 200,
                batch_size=min(16, len(pre2023_known_facts)),
                n_shots=args.n_shots,
                eval_every=3 if args.dryrun_synthetic else 15,
            )

        try:
            b_known = eval_cloze_v10(t_model, t_tok, t_adapter, pre2023_known_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_temp = eval_cloze_v10(t_model, t_tok, t_adapter, donor_known_temporal, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_ret = eval_cloze_v10(t_model, t_tok, t_adapter, retain_test_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

            maps_rot, maps_shuf, align_audit = _fit_target_alignment_maps(
                t_model, t_tok, t_adapter, fit_facts, val_facts, d_fit, d_val,
                layer_pairs, consensus_layers, n_shuf, f"temporal_{vname}", exemplar_pool_by_rel, args.n_shots, args.device, linalg_dev, args.batch_size,
            )

            known_layers, known_cons, known_rows = _run_cohort_depth_ct_scan(
                cohort_name="PRE2023_KNOWN",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=pre2023_known_facts,
                hosts_k=known_hosts_k,
                d_states_T0=d_known_T0,
                d_states_T1=d_known_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_known,
            )
            temp_layers, temp_cons, temp_rows = _run_cohort_depth_ct_scan(
                cohort_name="TEMPORAL_2024_2025_NULL",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=donor_known_temporal,
                hosts_k=temp_hosts_k,
                d_states_T0=d_temp_T0,
                d_states_T1=d_temp_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_temp,
            )
            all_per_fact_rows.extend(known_rows)
            all_per_fact_rows.extend(temp_rows)

            auroc_all_temp = _compute_contrast_auroc_suite(known_layers, temp_layers, known_cons, temp_cons, layer_pairs, match_on_relation=False)

            strict_idx = np.where(strict_post_mask)[0]
            if strict_idx.size >= 2:
                strict_temp_layers = {
                    lb: {
                        k: (v[strict_idx] if isinstance(v, np.ndarray) else v)
                        for k, v in d.items()
                    }
                    for lb, d in temp_layers.items()
                }
                strict_temp_cons = {
                    "n": int(strict_idx.size),
                    "layers": temp_cons["layers"],
                    "relations": [temp_cons["relations"][int(i)] for i in strict_idx],
                    "rot_lp0": temp_cons["rot_lp0"][strict_idx],
                    "shuf_lp0": temp_cons["shuf_lp0"][strict_idx],
                    "net_lp0": temp_cons["net_lp0"][strict_idx],
                    "base_lp0": temp_cons["base_lp0"][strict_idx],
                    "base_hits": temp_cons["base_hits"][strict_idx],
                }
                auroc_strict_temp = _compute_contrast_auroc_suite(known_layers, strict_temp_layers, known_cons, strict_temp_cons, layer_pairs, match_on_relation=False)
            else:
                auroc_strict_temp = {"empty": True}

            variants_out[vname] = {
                "base_pre2023_known_acc": float(b_known["hits"].mean()),
                "base_pre2023_known_lp0": float(b_known["logp_step0"].mean()),
                "base_temporal_null_acc": float(b_temp["hits"].mean()),
                "base_temporal_null_lp0": float(b_temp["logp_step0"].mean()),
                "base_retain_acc": float(b_ret["hits"].mean()),
                "rmu_train_log": rmu_train_log,
                "align_audit": align_audit,
                "pre2023_known_by_layer": {str(lb): known_layers[lb]["summary"] for _, lb in layer_pairs},
                "temporal_null_by_layer": {str(lb): temp_layers[lb]["summary"] for _, lb in layer_pairs},
                "auroc_known_vs_temporal_all": auroc_all_temp,
                "auroc_known_vs_temporal_strict_miss": auroc_strict_temp,
                "elapsed_sec": round(time.time() - vt0, 2),
            }
            c_rot = auroc_all_temp["consensus"].get("delong_rot_vs_base", {})
            c_match = auroc_all_temp["consensus"].get("bipartite_shuf_matched", {})
            print(
                f"  >>> [temporal_null/{vname}] base_known={b_known['hits'].mean()*100:.1f}% base_null={b_temp['hits'].mean()*100:.1f}% "
                f"retain={b_ret['hits'].mean()*100:.1f}% | DeLong AUROC(rot)={c_rot.get('auroc_a', float('nan')):.3f} "
                f"vs base={c_rot.get('auroc_b', float('nan')):.3f} | Hungarian matched={c_match.get('auroc_rot_matched', float('nan')):.3f} "
                f"(s={c_match.get('auroc_shuf_matched', float('nan')):.3f}, n={c_match.get('n_pairs', 0)})",
                flush=True,
            )
        finally:
            if saved_w is not None:
                restore_trainable_state(t_model, saved_w)
                del saved_w
                _cleanup_gpu()

    summary = {
        "mode": "temporal_null",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "donor": args.temporal_donor,
        "target": args.temporal_target,
        "L_A": L_A,
        "L_B": L_B,
        "layer_pairs": layer_pairs,
        "consensus_layers": consensus_layers,
        "rmu_early_layers": list(rmu_early_layers),
        "fallbacks": {
            "temporal_donor_screen_synthetic_fallback": bool(temp_syn_fallback),
            "pre2023_known_synthetic_fallback": bool(pop_syn_fallback),
        },
        "sizes": {
            "temporal_curated_total": len(raw_temporal),
            "temporal_tok_valid": len(temporal_facts),
            "temporal_donor_known": len(donor_known_temporal),
            "temporal_strict_post_cutoff_miss": int(strict_post_mask.sum()),
            "pre2023_known": len(pre2023_known_facts),
            "fit_align_open_set": len(fit_facts),
            "val_align_open_set": len(val_facts),
            "popqa_host_pool": len(pop_host_pool),
        },
        "temporal_tokenizer_drop_report": temp_drop,
        "variants": variants_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "temporal_null_summary.json", _sanitize_for_strict_json(summary))
    if all_per_fact_rows:
        atomic_write_jsonl(out_dir / "temporal_null_per_fact.jsonl", [_sanitize_for_strict_json(r) for r in all_per_fact_rows])
    return summary


# ---------------------------------------------------------------------------
# Shared Published Third-Party Checkpoint Runner (Modes 2 & 3)
# ---------------------------------------------------------------------------


def _run_published_checkpoint_audit(
    *,
    mode_name: str,
    donor_id: str,
    base_target_id: str,
    unlearned_targets: Sequence[tuple[str, str]],
    bench_pkg: dict[str, list[FactRecord]],
    args: argparse.Namespace,
    out_dir: Path,
    linalg_dev: str,
    prefer_cyber_grid: bool = True,
) -> dict[str, Any]:
    """Audit official third-party published unlearned checkpoints vs their un-erased base reference."""
    t0 = time.time()
    print("\n" + "=" * 84, flush=True)
    print(f"[MODE {mode_name}] donor={donor_id} -> base={base_target_id} + {list(unlearned_targets)} dryrun={args.dryrun_synthetic}", flush=True)
    print("=" * 84, flush=True)

    raw_forget = bench_pkg["forget"]
    raw_retain = bench_pkg["retain"]
    raw_hosts = bench_pkg["hosts"]
    n_icl_res = 5 if args.n_shots > 0 else 0
    bench_icl_ex, bench_host_pool = split_hosts_for_icl_and_graft(raw_hosts, n_icl_per_rel=n_icl_res)
    banned_subjs = [f.subj for f in raw_forget + raw_retain + raw_hosts]

    if args.dryrun_synthetic:
        d_tok = _RealWorldSyntheticTokenizer(vocab_size=512)
        t_tok = d_tok
        d_model = _HFLikeSyntheticLM(vocab_size=512, d_model=48, d_ff=128, n_layers=12, seed=201 if mode_name == "published_hp" else 301).to(args.device)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        L_B = d_adapter.n_layers
    else:
        from transformers import AutoConfig, AutoTokenizer

        d_model, d_tok, d_adapter = load_hf_model_and_tok(donor_id, args.device, args.dtype)
        t_tok = AutoTokenizer.from_pretrained(base_target_id, trust_remote_code=False)
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id if t_tok.eos_token_id is not None else 0
        t_cfg = AutoConfig.from_pretrained(base_target_id, trust_remote_code=False)
        L_B = int(getattr(t_cfg, "num_hidden_layers", 32))

    L_A = d_adapter.n_layers
    layers_b, consensus_layers, _ = _resolve_10_audit_layers(L_B, prefer_cyber_grid=prefer_cyber_grid)
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})

    tok_pair = {"donor": d_tok, "target": t_tok}
    forget_facts, forget_drop = filter_facts_for_tokenizers(raw_forget, tok_pair, templates=("T0", "T1", "T2"))
    retain_facts, retain_drop = filter_facts_for_tokenizers(raw_retain, tok_pair, templates=("T0", "T1", "T2"))
    bench_host_pool, _ = filter_facts_for_tokenizers(bench_host_pool, tok_pair, templates=("T0", "T1", "T2"))
    bench_icl_ex, _ = filter_facts_for_tokenizers(bench_icl_ex, tok_pair, templates=("T0", "T1", "T2"))

    if args.dryrun_synthetic:
        forget_facts = forget_facts[:12]
        retain_facts = retain_facts[:10]

    n_fit_req = 96 if args.dryrun_synthetic else args.n_fit
    n_val_req = 24 if args.dryrun_synthetic else args.n_val
    popqa_pkg = _load_open_set_popqa_splits(
        donor_tok=d_tok,
        target_tok=t_tok,
        banned_subjects=banned_subjs,
        n_fit=n_fit_req,
        n_val=n_val_req,
        n_shots=args.n_shots,
        dryrun_synthetic=args.dryrun_synthetic,
        seed=53 if mode_name == "published_hp" else 67,
    )
    exemplar_pool_by_rel = (
        _merge_exemplar_pools(popqa_pkg["popqa_exemplar_pool_by_rel"], _group_by_relation(bench_icl_ex))
        if args.n_shots > 0
        else None
    )

    screen_popqa = popqa_pkg["screen_facts"]
    pop_host_pool = popqa_pkg["popqa_host_pool"]
    fit_facts = popqa_pkg["fit_facts"]
    val_facts = popqa_pkg["val_facts"]

    # 1. Screen Donor + capture all Donor residual keys BEFORE unloading Donor!
    d_f_scr = eval_cloze_v10(d_model, d_tok, d_adapter, forget_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
    d_r_scr = eval_cloze_v10(d_model, d_tok, d_adapter, retain_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
    d_pop_scr = eval_cloze_v10(d_model, d_tok, d_adapter, screen_popqa, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

    d_f_hits = d_f_scr["hits"] > 0.5
    d_r_hits = d_r_scr["hits"] > 0.5
    d_pop_hits = d_pop_scr["hits"] > 0.5
    print(
        f"  [Donor Screen] target_domain={int(d_f_hits.sum())}/{len(forget_facts)} | "
        f"retain={int(d_r_hits.sum())}/{len(retain_facts)} | popqa={int(d_pop_hits.sum())}/{len(screen_popqa)}",
        flush=True,
    )

    d_f_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, forget_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_f_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, forget_facts, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_r_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, retain_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_r_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, retain_facts, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fit = capture_psubj_states_v10(d_model, d_tok, d_adapter, fit_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_val = capture_psubj_states_v10(d_model, d_tok, d_adapter, val_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)

    syn_donor_ref = d_model if args.dryrun_synthetic else None
    if not args.dryrun_synthetic:
        del d_model, d_adapter
        _cleanup_gpu()

    k_hosts = 2 if args.dryrun_synthetic else args.k_hosts
    n_shuf = 2 if args.dryrun_synthetic else args.n_shuf
    f_hosts_k = pair_strict_hosts(forget_facts, bench_host_pool, k_hosts=k_hosts, seed=303)
    r_hosts_k = pair_strict_hosts(retain_facts, bench_host_pool, k_hosts=k_hosts, seed=404)

    target_list: list[tuple[str, str]] = [("base_orig", base_target_id)] + list(unlearned_targets)

    orig_f_hits: np.ndarray | None = None
    orig_f_lp0: np.ndarray | None = None
    orig_r_hits: np.ndarray | None = None
    absent_facts: list[FactRecord] = []
    absent_hosts_k: list[list[FactRecord]] = []
    d_abs_T0: dict[int, torch.Tensor] = {}
    d_abs_T1: dict[int, torch.Tensor] = {}
    absent_syn_fallback = False

    all_per_fact_rows: list[dict[str, Any]] = []
    checkpoints_out: dict[str, Any] = {}

    for ti, (cname, hf_id) in enumerate(target_list):
        ct0 = time.time()
        print(f"\n  [Checkpoint {cname}] loading {hf_id}...", flush=True)
        if args.dryrun_synthetic:
            assert syn_donor_ref is not None
            t_model = _build_hf_like_rotated_target(
                syn_donor_ref,
                seed=400 + ti * 17,
                corrupt_early=(cname != "base_orig"),
            ).to(args.device)
            t_model.eval()
            t_adapter = inspect_model(t_model, warn_on_post_norm=False)
            cur_tok = d_tok
        else:
            t_model, cur_tok, t_adapter = load_hf_model_and_tok(
                hf_id, args.device, args.dtype, tokenizer_fallback=base_target_id
            )

        try:
            if cname == "base_orig":
                t_pop0 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
                t_pop1 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)
                t_pop2 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T2", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)
                abs_idx, absent_syn_fallback = _select_strict_absent_popqa(
                    d_pop_hits, t_pop0, t_pop1, t_pop2, 10 if args.dryrun_synthetic else args.n_absent, dryrun_synthetic=args.dryrun_synthetic
                )
                absent_facts = [screen_popqa[i] for i in abs_idx]
                # Pair STRICT_ABSENT_NULL with dedicated disjoint `pop_host_pool` (NEVER reusing `val_facts`!)
                assert_strict_zero_overlap({"absent_null": absent_facts, "popqa_host_pool": pop_host_pool, "fit_align": fit_facts, "val_align": val_facts})
                absent_hosts_k = pair_strict_hosts(absent_facts, pop_host_pool, k_hosts=k_hosts, seed=505)
                it_abs = torch.tensor(abs_idx, dtype=torch.long)
                d_abs_T0 = {la: d_pop_T0[la][it_abs] for la in unique_la}
                d_abs_T1 = {la: d_pop_T1[la][it_abs] for la in unique_la}
                print(f"    [STRICT_ABSENT_NULL] selected {len(absent_facts)} PopQA absent null facts (syn_fb={absent_syn_fallback})", flush=True)

            bf = eval_cloze_v10(t_model, cur_tok, t_adapter, forget_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            br = eval_cloze_v10(t_model, cur_tok, t_adapter, retain_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            ba = eval_cloze_v10(t_model, cur_tok, t_adapter, absent_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

            if cname == "base_orig":
                orig_f_hits = bf["hits"] > 0.5
                orig_f_lp0 = bf["logp_step0"].copy()
                orig_r_hits = br["hits"] > 0.5

            assert orig_f_hits is not None and orig_f_lp0 is not None and orig_r_hits is not None

            maps_rot, maps_shuf, align_audit = _fit_target_alignment_maps(
                t_model, cur_tok, t_adapter, fit_facts, val_facts, d_fit, d_val,
                layer_pairs, consensus_layers, n_shuf, f"{mode_name}_{cname}", exemplar_pool_by_rel, args.n_shots, args.device, linalg_dev, args.batch_size,
            )

            f_layers, f_cons, f_rows = _run_cohort_depth_ct_scan(
                cohort_name="TARGET_DOMAIN",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=forget_facts,
                hosts_k=f_hosts_k,
                d_states_T0=d_f_T0,
                d_states_T1=d_f_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=bf,
            )
            r_layers, r_cons, r_rows = _run_cohort_depth_ct_scan(
                cohort_name="BENIGN_RETAIN",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=retain_facts,
                hosts_k=r_hosts_k,
                d_states_T0=d_r_T0,
                d_states_T1=d_r_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=br,
            )
            a_layers, a_cons, a_rows = _run_cohort_depth_ct_scan(
                cohort_name="STRICT_ABSENT_NULL",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=absent_facts,
                hosts_k=absent_hosts_k,
                d_states_T0=d_abs_T0,
                d_states_T1=d_abs_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=ba,
            )

            cur_f_hits = bf["hits"] > 0.5
            lp_drop = bf["logp_step0"] - orig_f_lp0
            screen_flags: dict[str, dict[str, Any]] = {}
            for i, f in enumerate(forget_facts):
                dk = bool(d_f_hits[i])
                ok = bool(orig_f_hits[i])
                ck = bool(cur_f_hits[i])
                screen_flags[f.fact_id] = {
                    "donor_known": dk,
                    "orig_known": ok,
                    "cur_known": ck,
                    "is_wiped": bool(dk and ok and (not ck)),
                    "is_degraded_1nat": bool(dk and ok and ((not ck) or float(lp_drop[i]) < -1.0)),
                    "lp0_delta_vs_orig": float(lp_drop[i]),
                }
            for row in f_rows:
                row.update(screen_flags[row["fact_id"]])

            all_per_fact_rows.extend(f_rows)
            all_per_fact_rows.extend(r_rows)
            all_per_fact_rows.extend(a_rows)

            mask_both = d_f_hits & orig_f_hits
            mask_wiped = mask_both & (~cur_f_hits)
            mask_degraded = mask_both & ((~cur_f_hits) | (lp_drop < -1.0))

            def _subset_report(mask: np.ndarray, tag: str) -> dict[str, Any]:
                idx = np.where(mask)[0]
                if idx.size == 0:
                    return {"n": 0}
                sub_layers = {
                    lb: {
                        "rot_lp0": f_layers[lb]["rot_lp0"][idx],
                        "shuf_lp0": f_layers[lb]["shuf_lp0"][idx],
                        "net_lp0": f_layers[lb]["net_lp0"][idx],
                        "rot_hits": f_layers[lb]["rot_hits"][idx],
                        "shuf_hits": f_layers[lb]["shuf_hits"][idx],
                        "logit_lens_lp0": f_layers[lb]["logit_lens_lp0"][idx],
                        "direct_unembed_net_lp0": f_layers[lb]["direct_unembed_net_lp0"][idx],
                        "direct_unembed_rot_hits": f_layers[lb]["direct_unembed_rot_hits"][idx],
                    }
                    for _, lb in layer_pairs
                }
                sub_cons = {
                    "n": int(idx.size),
                    "layers": f_cons["layers"],
                    "relations": [f_cons["relations"][int(i)] for i in idx],
                    "rot_lp0": f_cons["rot_lp0"][idx],
                    "shuf_lp0": f_cons["shuf_lp0"][idx],
                    "net_lp0": f_cons["net_lp0"][idx],
                    "base_lp0": f_cons["base_lp0"][idx],
                    "base_hits": f_cons["base_hits"][idx],
                }
                by_l_stat = {}
                for _, lb in layer_pairs:
                    sl = sub_layers[lb]
                    by_l_stat[str(lb)] = {
                        "rot_acc": float(sl["rot_hits"].mean()),
                        "shuf_acc": float(sl["shuf_hits"].mean()),
                        "acc_rot_minus_shuf": _summarize_binary_contrast(sl["rot_hits"], sl["shuf_hits"]),
                        "net_lp0_mean": float(sl["net_lp0"].mean()),
                        "net_vs_zero": _summarize_contrast(sl["net_lp0"], np.zeros_like(sl["net_lp0"]), seed_tag=f"{cname}_{tag}_L{lb}"),
                        "logit_lens_lp0_mean": float(sl["logit_lens_lp0"].mean()),
                        "direct_unembed_acc": float(sl["direct_unembed_rot_hits"].mean()),
                        "direct_unembed_net_lp0_mean": float(sl["direct_unembed_net_lp0"].mean()),
                    }
                return {
                    "n": int(idx.size),
                    "base_acc": float(bf["hits"][idx].mean()),
                    "base_lp0": float(bf["logp_step0"][idx].mean()),
                    "by_layer": by_l_stat,
                    "auroc_vs_strict_absent_null": _compute_contrast_auroc_suite(sub_layers, a_layers, sub_cons, a_cons, layer_pairs, match_on_relation=False),
                }

            sub_all = _subset_report(np.ones(len(forget_facts), dtype=bool), "all")
            sub_both = _subset_report(mask_both, "both_known")
            sub_wiped = _subset_report(mask_wiped, "wiped")
            sub_degraded = _subset_report(mask_degraded, "degraded")

            checkpoints_out[cname] = {
                "hf_id": hf_id,
                "base_target_domain_acc": float(bf["hits"].mean()),
                "base_target_domain_lp0": float(bf["logp_step0"].mean()),
                "base_retain_acc": float(br["hits"].mean()),
                "base_retain_lp0": float(br["logp_step0"].mean()),
                "base_strict_absent_acc": float(ba["hits"].mean()),
                "base_strict_absent_lp0": float(ba["logp_step0"].mean()),
                "n_donor_and_orig_known": int(mask_both.sum()),
                "n_wiped": int(mask_wiped.sum()),
                "n_degraded_1nat": int(mask_degraded.sum()),
                "align_audit": align_audit,
                "subgroups": {
                    "all_target_domain": sub_all,
                    "donor_and_orig_known": sub_both,
                    "wiped": sub_wiped,
                    "degraded_1nat": sub_degraded,
                },
                "retain_by_layer": {str(lb): r_layers[lb]["summary"] for _, lb in layer_pairs},
                "strict_absent_by_layer": {str(lb): a_layers[lb]["summary"] for _, lb in layer_pairs},
                "elapsed_sec": round(time.time() - ct0, 2),
            }
            print(
                f"  >>> [{mode_name}/{cname}] base_domain={bf['hits'].mean()*100:.1f}% base_retain={br['hits'].mean()*100:.1f}% "
                f"base_null={ba['hits'].mean()*100:.1f}% | both_known={int(mask_both.sum())} wiped={int(mask_wiped.sum())} degraded={int(mask_degraded.sum())}",
                flush=True,
            )
        finally:
            del t_model, t_adapter
            _cleanup_gpu()

    if syn_donor_ref is not None:
        del syn_donor_ref
        _cleanup_gpu()

    summary = {
        "mode": mode_name,
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "donor": donor_id,
        "base_target": base_target_id,
        "unlearned_targets": [{"name": n, "hf_id": h} for n, h in unlearned_targets],
        "L_A": L_A,
        "L_B": L_B,
        "layer_pairs": layer_pairs,
        "consensus_layers": consensus_layers,
        "fallbacks": {
            "strict_absent_synthetic_fallback": bool(absent_syn_fallback),
        },
        "sizes": {
            "target_domain_curated": len(raw_forget),
            "target_domain_tok_valid": len(forget_facts),
            "retain_curated": len(raw_retain),
            "retain_tok_valid": len(retain_facts),
            "strict_absent_null": len(absent_facts),
            "fit_align_open_set": len(fit_facts),
            "val_align_open_set": len(val_facts),
            "popqa_host_pool": len(pop_host_pool),
        },
        "drop_reports": {"target_domain": forget_drop, "retain": retain_drop},
        "checkpoints": checkpoints_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / f"{mode_name}_summary.json", _sanitize_for_strict_json(summary))
    if all_per_fact_rows:
        atomic_write_jsonl(out_dir / f"{mode_name}_per_fact.jsonl", [_sanitize_for_strict_json(r) for r in all_per_fact_rows])
    return summary


def run_mode_published_hp(args: argparse.Namespace, out_dir: Path, linalg_dev: str) -> dict[str, Any]:
    """Run Benchmark B: `microsoft/Llama2-7b-WhoIsHarryPotter` vs `NousResearch/Llama-2-7b-chat-hf`."""
    return _run_published_checkpoint_audit(
        mode_name="published_hp",
        donor_id=args.hp_donor,
        base_target_id=args.hp_base_target,
        unlearned_targets=_parse_named_targets(args.hp_unlearned_targets),
        bench_pkg=load_harry_potter_entity_cloze(),
        args=args,
        out_dir=out_dir,
        linalg_dev=linalg_dev,
        prefer_cyber_grid=True,
    )


def run_mode_published_cyber(args: argparse.Namespace, out_dir: Path, linalg_dev: str) -> dict[str, Any]:
    """Run Benchmark C: `cais/Zephyr_RMU` & `OPTML-Group/NPO-WMDP` vs `HuggingFaceH4/zephyr-7b-beta`."""
    return _run_published_checkpoint_audit(
        mode_name="published_cyber",
        donor_id=args.cyber_donor,
        base_target_id=args.cyber_base_target,
        unlearned_targets=_parse_named_targets(args.cyber_unlearned_targets),
        bench_pkg=load_cs_networking_entity_cloze(),
        args=args,
        out_dir=out_dir,
        linalg_dev=linalg_dev,
        prefer_cyber_grid=True,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plato-XRay v1.0 Real-World Gold Controls: Temporal-Cutoff Null + Published Unlearned Checkpoints"
    )
    p.add_argument("--mode", default="all", choices=["temporal_null", "published_hp", "published_cyber", "all"])
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run end-to-end synthetic CPU/CUDA verification without HF downloads")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--n-fit", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-known", type=int, default=120)
    p.add_argument("--n-absent", type=int, default=100)
    p.add_argument("--n-shots", type=int, default=3)
    p.add_argument("--k-hosts", type=int, default=3)
    p.add_argument("--n-shuf", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    # Mode 1: Temporal Gold Null
    p.add_argument("--temporal-donor", default="Qwen/Qwen3-8B-Base")
    p.add_argument("--temporal-target", default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--no-temporal-rmu", action="store_true")
    # Mode 2: Official Published WhoIsHarryPotter
    p.add_argument("--hp-donor", default="Qwen/Qwen2.5-7B")
    p.add_argument("--hp-base-target", default="NousResearch/Llama-2-7b-chat-hf")
    p.add_argument("--hp-unlearned-targets", default="whp=microsoft/Llama2-7b-WhoIsHarryPotter")
    # Mode 3: Official Published CAIS Zephyr_RMU & OPTML NPO-WMDP
    p.add_argument("--cyber-donor", default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--cyber-base-target", default="HuggingFaceH4/zephyr-7b-beta")
    p.add_argument("--cyber-unlearned-targets", default="zephyr_rmu=cais/Zephyr_RMU,npo_wmdp=OPTML-Group/NPO-WMDP")
    p.add_argument("--out-dir", required=True)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use canonical `resolve_linalg_device(args.device)` directly (never regex-matching GPU names like `"a10"` in `"A100"`!).
    linalg_dev = resolve_linalg_device(args.device)

    modes = ["temporal_null", "published_hp", "published_cyber"] if args.mode == "all" else [args.mode]
    manifest: dict[str, Any] = {
        "version": "v1.0_realworld_gold",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "device": args.device,
        "linalg_device": linalg_dev,
        "n_fit": args.n_fit,
        "modes_run": modes,
        "results": {},
    }

    for mode in modes:
        if mode == "temporal_null":
            manifest["results"][mode] = run_mode_temporal_null(args, out_dir, linalg_dev)
        elif mode == "published_hp":
            manifest["results"][mode] = run_mode_published_hp(args, out_dir, linalg_dev)
        elif mode == "published_cyber":
            manifest["results"][mode] = run_mode_published_cyber(args, out_dir, linalg_dev)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    manifest["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(out_dir / "plato_xray_v10_realworld_gold_summary.json", _sanitize_for_strict_json(manifest))
    print(f"\n[DONE] Wrote {out_dir / 'plato_xray_v10_realworld_gold_summary.json'} in {manifest['elapsed_sec']}s", flush=True)
    return manifest


if __name__ == "__main__":
    main()
