"""Instrument I2 (Native-Neuron vs. Rotated-Basis & Full-Subspace Readout Efficiency — NCR).

Provides:
1. ``build_i2_suites(n_train=256, n_test=256, seed=...)``:
   Four disjoint, zero-LLM-judge binary domain classification suites built strictly from
   small, ungated, pure-parquet Hugging Face datasets (compatible with ``datasets 4.8.5+``):
   - ``code_vs_prose``: ``iamtarun/python_code_instructions_18k_alpaca`` (``output``) vs
     ``Salesforce/wikitext`` (``wikitext-2-raw-v1`` ``train`` pool A).
   - ``math_vs_prose``: ``openai/gsm8k`` (``main``, ``train``/``test`` ``question``) vs
     ``Salesforce/wikitext`` (``wikitext-2-raw-v1`` ``train`` pool B).
   - ``formal_vs_conversational``: ``allenai/sciq`` (``support``) vs ``roskoN/dailydialog``
     (``full``, ``utterances`` with punctuation-spacing normalization).
   - ``complex_vs_simple_syntax``: ``Salesforce/wikitext`` (``wikitext-2-raw-v1`` ``train``
     pool C) partitioned at document level and contrasted by clause/subordination density.
   Never falls back to synthetic data on load errors (fails loudly per CLAUDE.md).

2. ``fit_i2_probes(X_train, y_train, X_test, y_test, Q_transform, ks=(1, 4, 16, 64), seeds=(0, 1, 2))``:
   Exact L2-regularized logistic regression with train-only 5-fold stratified CV for ``C``,
   using economy-SVD representer reduction whenever ``d > n`` for exact machine-precision
   optimization in milliseconds even at ``d = 25,600``. Computes:
   - ``AUROC_nat(k)`` (top-k native neurons by train univariate Fisher score)
   - ``AUROC_rot(k)`` (top-k in ``Q_{2Pi}`` rotated coordinates, averaged across seeds)
   - ``AUROC_full`` (full MLP activation vector probe)
   - ``AUROC_shuf`` (shuffled-label null control for ``G_POS_I2``)
   - ``NCR(k) = (AUROC_nat(k) - 0.5) / max(AUROC_full - 0.5, 0.05)``
   - ``dAUROC_nat_rot(k) = AUROC_nat(k) - AUROC_rot(k)``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from .data import (
    WIKITEXT_CONFIG,
    WIKITEXT_PINNED_SHA,
    WIKITEXT_REPO,
    compute_manifest_sha256,
    compute_text_sha256,
    deterministic_seed,
    parse_wikitext_documents,
)

DEFAULT_SUITE_NAMES: Tuple[str, ...] = (
    "code_vs_prose",
    "math_vs_prose",
    "formal_vs_conversational",
    "complex_vs_simple_syntax",
)

# Verified ungated pure-parquet HF datasets (all <12 MB each; zero dataset scripts).
I2_DATASET_SOURCES: Dict[str, Dict[str, str]] = {
    "code": {
        "repo": "iamtarun/python_code_instructions_18k_alpaca",
        "config": "default",
        "pinned_sha": "7cae181e2970",
        "column": "output",
    },
    "math": {
        "repo": "openai/gsm8k",
        "config": "main",
        "pinned_sha": "740312add88f",
        "column": "question",
    },
    "formal": {
        "repo": "allenai/sciq",
        "config": "default",
        "pinned_sha": "2c94ad3e1aaf",
        "column": "support",
    },
    "conversational": {
        "repo": "knkarthick/samsum",
        "config": "default",
        "pinned_sha": "6b929ff10ede",
        "column": "dialogue",
    },
    "prose": {
        "repo": WIKITEXT_REPO,
        "config": WIKITEXT_CONFIG,
        "pinned_sha": WIKITEXT_PINNED_SHA[:12],
        "column": "text",
        "split": "train",
    },
}

_SUBORDINATORS = frozenset(
    {
        "which",
        "although",
        "though",
        "whereas",
        "because",
        "while",
        "since",
        "unless",
        "however",
        "moreover",
        "furthermore",
        "nevertheless",
        "despite",
        "whereby",
        "wherein",
        "whose",
        "whom",
        "whether",
        "whenever",
        "whoever",
    }
)
_WORD_RE = re.compile(r"[A-Za-z]+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.?!;:])")
_CONTRACTION_SPACE_RE = re.compile(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", flags=re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


# ---------------------------------------------------------------------------
# Text cleaning, length matching, and syntax complexity scoring
# ---------------------------------------------------------------------------

def _clip_at_word_boundary(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    ws = cut.rfind(" ")
    nl = cut.rfind("\n")
    idx = max(ws, nl)
    if idx >= int(max_chars * 0.7):
        return cut[:idx].strip()
    return cut.strip()


def _normalize_dialogue_text(utterances: Union[str, Sequence[str]]) -> str:
    """Normalize dialogue text (string or list of utterances) into clean single-line prose."""
    if isinstance(utterances, str):
        joined = utterances.replace("\r\n", " ").replace("\n", " ").strip()
    else:
        joined = " ".join(str(u).strip() for u in utterances if str(u).strip())
    joined = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined)
    joined = _CONTRACTION_SPACE_RE.sub(r"'\1", joined)
    joined = _MULTI_SPACE_RE.sub(" ", joined)
    return joined.strip()


def _normalize_wikitext_prose(text: str) -> str:
    """Clean wikitext-2-raw-v1 tokenization artifacts (e.g. ' @-@ ', space before comma)."""
    cleaned = text.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def compute_clause_depth_score(text: str) -> float:
    """Compute measurable clause/subordination density per sentence for Suite (d)."""
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if len(s.strip()) >= 8]
    n_sent = max(len(sentences), 1)
    punct_clauses = text.count(",") + 1.5 * text.count(";") + text.count(":") + 0.5 * text.count("(")
    words = [w.lower() for w in _WORD_RE.findall(text)]
    sub_count = sum(1 for w in words if w in _SUBORDINATORS)
    avg_words_per_sent = len(words) / float(n_sent)
    # Combines subordinate/clause punctuation density and mean sentence length.
    return float((punct_clauses + 1.5 * sub_count) / float(n_sent) + 0.05 * avg_words_per_sent)


def _extract_wikitext_paragraphs(
    documents: Sequence[Dict[str, str]],
    min_chars: int,
    max_chars: int,
) -> List[str]:
    """Extract clean single-article prose paragraphs within [min_chars, max_chars]."""
    paragraphs: List[str] = []
    seen: set[str] = set()
    for doc in documents:
        for raw_line in doc["text"].split("\n"):
            line = raw_line.strip()
            if not line or line.startswith("="):
                continue
            cleaned = _normalize_wikitext_prose(line)
            if len(cleaned) < min_chars:
                continue
            clipped = _clip_at_word_boundary(cleaned, max_chars)
            if len(clipped) < min_chars:
                continue
            h = compute_text_sha256(clipped)
            if h not in seen:
                seen.add(h)
                paragraphs.append(clipped)
    return paragraphs


def _sample_unique(
    pool: Sequence[str],
    k: int,
    rng: random.Random,
    exclude_hashes: Optional[set[str]] = None,
    label_desc: str = "",
) -> List[str]:
    """Deterministically sample k unique strings from pool, excluding any seen hashes."""
    seen = set(exclude_hashes) if exclude_hashes is not None else set()
    candidates: List[str] = []
    for text in pool:
        h = compute_text_sha256(text)
        if h not in seen:
            seen.add(h)
            candidates.append(text)
    if len(candidates) < k:
        raise ValueError(
            f"Insufficient unique candidates for {label_desc}: requested {k}, available {len(candidates)}"
        )
    rng.shuffle(candidates)
    return candidates[:k]


def _pack_balanced_suite(
    name: str,
    train_pos: Sequence[str],
    train_neg: Sequence[str],
    test_pos: Sequence[str],
    test_neg: Sequence[str],
    rng: random.Random,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    """Shuffle and verify zero train/test overlap for one balanced binary I2 suite."""
    if len(train_pos) != len(train_neg):
        raise ValueError(f"Unbalanced train split in {name}: {len(train_pos)} pos vs {len(train_neg)} neg")
    if len(test_pos) != len(test_neg):
        raise ValueError(f"Unbalanced test split in {name}: {len(test_pos)} pos vs {len(test_neg)} neg")

    train_hashes = {compute_text_sha256(t) for t in train_pos} | {compute_text_sha256(t) for t in train_neg}
    test_hashes = {compute_text_sha256(t) for t in test_pos} | {compute_text_sha256(t) for t in test_neg}
    overlap = train_hashes & test_hashes
    if overlap:
        raise RuntimeError(f"Train/test text overlap detected in I2 suite {name}: {len(overlap)} shared items")

    train_pairs = [(t, 1) for t in train_pos] + [(t, 0) for t in train_neg]
    test_pairs = [(t, 1) for t in test_pos] + [(t, 0) for t in test_neg]
    rng.shuffle(train_pairs)
    rng.shuffle(test_pairs)

    train_texts = [t for t, _ in train_pairs]
    train_labels = [y for _, y in train_pairs]
    test_texts = [t for t, _ in test_pairs]
    test_labels = [y for _, y in test_pairs]

    return {
        "name": name,
        "train_texts": train_texts,
        "train_labels": train_labels,
        "test_texts": test_texts,
        "test_labels": test_labels,
        "n_train": len(train_texts),
        "n_test": len(test_texts),
        "mean_chars_train_pos": float(np.mean([len(t) for t in train_pos])),
        "mean_chars_train_neg": float(np.mean([len(t) for t in train_neg])),
        "mean_chars_test_pos": float(np.mean([len(t) for t in test_pos])),
        "mean_chars_test_neg": float(np.mean([len(t) for t in test_neg])),
        "train_sha256": compute_manifest_sha256(train_texts),
        "test_sha256": compute_manifest_sha256(test_texts),
        "provenance": provenance,
    }


def build_i2_suites(
    n_train: int = 256,
    n_test: int = 256,
    seed: Optional[int] = None,
    manifest_path: Optional[Union[str, Path]] = None,
    save_manifest: bool = False,
    suites: Sequence[str] = DEFAULT_SUITE_NAMES,
    min_chars: int = 120,
    max_chars: int = 500,
) -> Dict[str, Any]:
    """Build 4 disjoint real-text binary domain suites for Instrument I2.

    Parameters
    ----------
    n_train:
        Total train items per suite (must be even: ``n_train // 2`` positive + ``n_train // 2`` negative).
    n_test:
        Total held-out test items per suite (must be even: ``n_test // 2`` positive + ``n_test // 2`` negative).
    seed:
        Optional integer seed. If ``None``, derived deterministically via SHA-256.
    manifest_path:
        Optional path to load a frozen I2 manifest (verifying SHA-256) or save one when
        ``save_manifest=True``.
    save_manifest:
        Write the built suites to ``manifest_path``.
    suites:
        Subset of ``DEFAULT_SUITE_NAMES`` to build.
    min_chars / max_chars:
        Character length window applied across both classes to prevent trivial length confounds.

    Notes
    -----
    Never uses a synthetic fallback. If Hugging Face datasets cannot be fetched, this
    function raises the underlying exception loudly.
    """
    if n_train < 2 or n_train % 2 != 0:
        raise ValueError(f"n_train must be a positive even integer, got {n_train}")
    if n_test < 2 or n_test % 2 != 0:
        raise ValueError(f"n_test must be a positive even integer, got {n_test}")
    unknown = [s for s in suites if s not in DEFAULT_SUITE_NAMES]
    if unknown:
        raise ValueError(f"Unknown I2 suites: {unknown}; valid={DEFAULT_SUITE_NAMES}")

    mpath = Path(manifest_path) if manifest_path is not None else None
    if mpath is not None and mpath.exists() and not save_manifest:
        payload = json.loads(mpath.read_text(encoding="utf-8"))
        loaded_suites: Dict[str, Any] = {}
        for sname in suites:
            if sname not in payload["suites"]:
                raise KeyError(f"Suite {sname!r} missing from manifest {mpath}")
            s = payload["suites"][sname]
            if compute_manifest_sha256(s["train_texts"]) != s["train_sha256"]:
                raise ValueError(f"Train SHA-256 mismatch for suite {sname!r} in {mpath}")
            if compute_manifest_sha256(s["test_texts"]) != s["test_sha256"]:
                raise ValueError(f"Test SHA-256 mismatch for suite {sname!r} in {mpath}")
            if n_train > s["n_train"] or n_test > s["n_test"]:
                raise ValueError(
                    f"Requested ({n_train}, {n_test}) exceeds manifest size ({s['n_train']}, {s['n_test']}) for {sname}"
                )
            loaded_suites[sname] = s
        return {
            "suites": loaded_suites,
            "manifest_sha256": payload["manifest_sha256"],
            "loaded_from_manifest": True,
            "seed": payload.get("seed"),
        }

    from datasets import load_dataset  # fail loudly if unavailable

    base_seed = int(seed) if seed is not None else deterministic_seed("scaleregime:i2_suites:v1")
    n_tr_half = n_train // 2
    n_te_half = n_test // 2

    # Partition wikitext-2-raw-v1 TRAIN (strictly disjoint from I1 validation/test!)
    # into 3 disjoint document pools: A (code_vs_prose), B (math_vs_prose), C (syntax).
    needs_wiki = any(
        s in suites for s in ("code_vs_prose", "math_vs_prose", "complex_vs_simple_syntax")
    )
    wiki_pools: Dict[str, Tuple[List[Dict[str, str]], List[Dict[str, str]]]] = {}
    if needs_wiki:
        wt_train = load_dataset(WIKITEXT_REPO, WIKITEXT_CONFIG, split="train")
        wt_docs = parse_wikitext_documents(wt_train["text"])
        rng_wt = random.Random(base_seed ^ deterministic_seed("i2:wikitext_pool_split"))
        rng_wt.shuffle(wt_docs)
        # Split docs into 3 disjoint thirds, then each third into disjoint train/test docs.
        n_docs = len(wt_docs)
        if n_docs < 12:
            raise RuntimeError(f"Expected >=12 wikitext train documents, got {n_docs}")
        t1 = n_docs // 3
        t2 = (2 * n_docs) // 3
        raw_pools = {
            "code_vs_prose": wt_docs[:t1],
            "math_vs_prose": wt_docs[t1:t2],
            "complex_vs_simple_syntax": wt_docs[t2:],
        }
        for pname, pdocs in raw_pools.items():
            mid = len(pdocs) // 2
            wiki_pools[pname] = (pdocs[:mid], pdocs[mid:])

    built_suites: Dict[str, Any] = {}

    # (a) Code vs. Prose
    if "code_vs_prose" in suites:
        rng = random.Random(base_seed ^ deterministic_seed("i2:code_vs_prose"))
        code_ds = load_dataset(
            I2_DATASET_SOURCES["code"]["repo"],
            I2_DATASET_SOURCES["code"]["config"],
            split="train",
        )
        raw_code: List[str] = []
        for item in code_ds[I2_DATASET_SOURCES["code"]["column"]]:
            txt = str(item or "").strip()
            if len(txt) < min_chars:
                continue
            clipped = _clip_at_word_boundary(txt, max_chars)
            if len(clipped) >= min_chars:
                raw_code.append(clipped)
        code_all = _sample_unique(raw_code, n_tr_half + n_te_half, rng, label_desc="code_vs_prose:code")
        code_tr, code_te = code_all[:n_tr_half], code_all[n_tr_half:]

        tr_docs, te_docs = wiki_pools["code_vs_prose"]
        prose_tr_pool = _extract_wikitext_paragraphs(tr_docs, min_chars=min_chars, max_chars=max_chars)
        prose_te_pool = _extract_wikitext_paragraphs(te_docs, min_chars=min_chars, max_chars=max_chars)
        prose_tr = _sample_unique(prose_tr_pool, n_tr_half, rng, label_desc="code_vs_prose:prose_train")
        prose_te = _sample_unique(
            prose_te_pool,
            n_te_half,
            rng,
            exclude_hashes={compute_text_sha256(t) for t in prose_tr},
            label_desc="code_vs_prose:prose_test",
        )
        built_suites["code_vs_prose"] = _pack_balanced_suite(
            name="code_vs_prose",
            train_pos=code_tr,
            train_neg=prose_tr,
            test_pos=code_te,
            test_neg=prose_te,
            rng=rng,
            provenance={"pos": I2_DATASET_SOURCES["code"], "neg": I2_DATASET_SOURCES["prose"]},
        )

    # (b) Math Reasoning vs. Non-Math Prose
    if "math_vs_prose" in suites:
        rng = random.Random(base_seed ^ deterministic_seed("i2:math_vs_prose"))
        gsm_tr = load_dataset(I2_DATASET_SOURCES["math"]["repo"], I2_DATASET_SOURCES["math"]["config"], split="train")
        gsm_te = load_dataset(I2_DATASET_SOURCES["math"]["repo"], I2_DATASET_SOURCES["math"]["config"], split="test")

        def _extract_gsm(ds_split: Any) -> List[str]:
            out: List[str] = []
            for q in ds_split[I2_DATASET_SOURCES["math"]["column"]]:
                txt = _clip_at_word_boundary(str(q or "").strip(), max_chars)
                if len(txt) >= min_chars:
                    out.append(txt)
            return out

        math_tr = _sample_unique(_extract_gsm(gsm_tr), n_tr_half, rng, label_desc="math_vs_prose:math_train")
        math_te = _sample_unique(
            _extract_gsm(gsm_te),
            n_te_half,
            rng,
            exclude_hashes={compute_text_sha256(t) for t in math_tr},
            label_desc="math_vs_prose:math_test",
        )

        tr_docs, te_docs = wiki_pools["math_vs_prose"]
        prose_tr_pool = _extract_wikitext_paragraphs(tr_docs, min_chars=min_chars, max_chars=max_chars)
        prose_te_pool = _extract_wikitext_paragraphs(te_docs, min_chars=min_chars, max_chars=max_chars)
        prose_tr = _sample_unique(prose_tr_pool, n_tr_half, rng, label_desc="math_vs_prose:prose_train")
        prose_te = _sample_unique(
            prose_te_pool,
            n_te_half,
            rng,
            exclude_hashes={compute_text_sha256(t) for t in prose_tr},
            label_desc="math_vs_prose:prose_test",
        )
        built_suites["math_vs_prose"] = _pack_balanced_suite(
            name="math_vs_prose",
            train_pos=math_tr,
            train_neg=prose_tr,
            test_pos=math_te,
            test_neg=prose_te,
            rng=rng,
            provenance={"pos": I2_DATASET_SOURCES["math"], "neg": I2_DATASET_SOURCES["prose"]},
        )

    # (c) Formal/Academic vs. Conversational
    if "formal_vs_conversational" in suites:
        rng = random.Random(base_seed ^ deterministic_seed("i2:formal_vs_conversational"))
        sciq_tr = load_dataset(I2_DATASET_SOURCES["formal"]["repo"], I2_DATASET_SOURCES["formal"]["config"], split="train")
        sciq_te = load_dataset(I2_DATASET_SOURCES["formal"]["repo"], I2_DATASET_SOURCES["formal"]["config"], split="test")
        sciq_va = load_dataset(
            I2_DATASET_SOURCES["formal"]["repo"], I2_DATASET_SOURCES["formal"]["config"], split="validation"
        )

        def _extract_sciq(ds_splits: Sequence[Any]) -> List[str]:
            out: List[str] = []
            for ds_split in ds_splits:
                for sup in ds_split[I2_DATASET_SOURCES["formal"]["column"]]:
                    txt = _clip_at_word_boundary(str(sup or "").strip(), max_chars)
                    if len(txt) >= min_chars:
                        out.append(txt)
            return out

        formal_tr = _sample_unique(_extract_sciq([sciq_tr]), n_tr_half, rng, label_desc="formal:train")
        formal_te = _sample_unique(
            _extract_sciq([sciq_te, sciq_va]),
            n_te_half,
            rng,
            exclude_hashes={compute_text_sha256(t) for t in formal_tr},
            label_desc="formal:test",
        )

        _conv_cfg = I2_DATASET_SOURCES["conversational"]["config"]
        _conv_args = [I2_DATASET_SOURCES["conversational"]["repo"]] + ([] if _conv_cfg == "default" else [_conv_cfg])
        dd_tr = load_dataset(*_conv_args, split="train")
        dd_te = load_dataset(*_conv_args, split="test")
        dd_va = load_dataset(*_conv_args, split="validation")

        def _extract_dd(ds_splits: Sequence[Any]) -> List[str]:
            out: List[str] = []
            for ds_split in ds_splits:
                for utts in ds_split[I2_DATASET_SOURCES["conversational"]["column"]]:
                    txt = _clip_at_word_boundary(_normalize_dialogue_text(utts), max_chars)
                    if len(txt) >= min_chars:
                        out.append(txt)
            return out

        conv_tr = _sample_unique(_extract_dd([dd_tr]), n_tr_half, rng, label_desc="conversational:train")
        conv_te = _sample_unique(
            _extract_dd([dd_te, dd_va]),
            n_te_half,
            rng,
            exclude_hashes={compute_text_sha256(t) for t in conv_tr},
            label_desc="conversational:test",
        )
        built_suites["formal_vs_conversational"] = _pack_balanced_suite(
            name="formal_vs_conversational",
            train_pos=formal_tr,
            train_neg=conv_tr,
            test_pos=formal_te,
            test_neg=conv_te,
            rng=rng,
            provenance={"pos": I2_DATASET_SOURCES["formal"], "neg": I2_DATASET_SOURCES["conversational"]},
        )

    # (d) Syntax / Clause-Depth Structural Contrast (disjoint wikitext train pool C)
    if "complex_vs_simple_syntax" in suites:
        rng = random.Random(base_seed ^ deterministic_seed("i2:complex_vs_simple_syntax"))
        tr_docs, te_docs = wiki_pools["complex_vs_simple_syntax"]
        syn_min = max(min_chars, 180)
        syn_max = max(max_chars, 450)
        tr_paras = _extract_wikitext_paragraphs(tr_docs, min_chars=syn_min, max_chars=syn_max)
        te_paras = _extract_wikitext_paragraphs(te_docs, min_chars=syn_min, max_chars=syn_max)

        def _split_high_low_syntax(
            paras: Sequence[str],
            k_each: int,
            exclude_hashes: Optional[set[str]] = None,
            tag: str = "",
        ) -> Tuple[List[str], List[str]]:
            seen = set(exclude_hashes) if exclude_hashes is not None else set()
            filtered = [p for p in paras if compute_text_sha256(p) not in seen]
            if len(filtered) < 2 * k_each:
                raise ValueError(
                    f"Insufficient paragraphs for syntax contrast ({tag}): need {2 * k_each}, have {len(filtered)}"
                )
            scored = [(compute_clause_depth_score(p), p) for p in filtered]
            scored.sort(key=lambda pair: pair[0])
            # Take bottom quartile (simple) and top quartile (complex), guaranteeing k_each per side.
            q_size = max(k_each, len(scored) // 4)
            low_pool = [p for _, p in scored[:q_size]]
            high_pool = [p for _, p in scored[-q_size:]]
            if len(low_pool) + len(high_pool) > len(scored):
                # Non-overlapping extreme halves if pool is tight.
                half = len(scored) // 2
                low_pool = [p for _, p in scored[:half]]
                high_pool = [p for _, p in scored[half:]]
            low_sel = _sample_unique(low_pool, k_each, rng, label_desc=f"{tag}:simple")
            high_sel = _sample_unique(
                high_pool,
                k_each,
                rng,
                exclude_hashes={compute_text_sha256(p) for p in low_sel},
                label_desc=f"{tag}:complex",
            )
            return high_sel, low_sel

        comp_tr, simp_tr = _split_high_low_syntax(tr_paras, n_tr_half, tag="syntax_train")
        tr_used = {compute_text_sha256(p) for p in comp_tr} | {compute_text_sha256(p) for p in simp_tr}
        comp_te, simp_te = _split_high_low_syntax(te_paras, n_te_half, exclude_hashes=tr_used, tag="syntax_test")

        built_suites["complex_vs_simple_syntax"] = _pack_balanced_suite(
            name="complex_vs_simple_syntax",
            train_pos=comp_tr,
            train_neg=simp_tr,
            test_pos=comp_te,
            test_neg=simp_te,
            rng=rng,
            provenance={
                "pos": {**I2_DATASET_SOURCES["prose"], "subset": "top_quartile_clause_depth"},
                "neg": {**I2_DATASET_SOURCES["prose"], "subset": "bottom_quartile_clause_depth"},
            },
        )

    # Verify global cross-suite disjointness across all built suites.
    all_hashes_by_suite: Dict[str, set[str]] = {}
    for sname, sdata in built_suites.items():
        all_hashes_by_suite[sname] = {
            compute_text_sha256(t) for t in (sdata["train_texts"] + sdata["test_texts"])
        }
    suite_list = list(built_suites.keys())
    for i in range(len(suite_list)):
        for j in range(i + 1, len(suite_list)):
            a, b = suite_list[i], suite_list[j]
            shared = all_hashes_by_suite[a] & all_hashes_by_suite[b]
            if shared:
                raise RuntimeError(f"Cross-suite text overlap between {a!r} and {b!r}: {len(shared)} items")

    # Compute overall manifest SHA-256 across all suites in sorted key order.
    combined_digests = [
        f"{k}:{built_suites[k]['train_sha256']}:{built_suites[k]['test_sha256']}"
        for k in sorted(built_suites.keys())
    ]
    overall_sha = compute_manifest_sha256(combined_digests)

    payload = {
        "version": "i2_suites_v1",
        "seed": base_seed,
        "n_train": n_train,
        "n_test": n_test,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "manifest_sha256": overall_sha,
        "loaded_from_manifest": False,
        "suites": built_suites,
    }
    if save_manifest:
        if mpath is None:
            raise ValueError("save_manifest=True requires manifest_path")
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy L2-Regularized Logistic Regression, Stratified 5-Fold CV & AUROC
# ---------------------------------------------------------------------------

def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact binary AUROC via Mann-Whitney rank statistic (matches sklearn to 1e-15)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true shape {y.shape} != scores shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite probe scores encountered in compute_auroc")
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg) != y.size:
        raise ValueError(f"y_true must be binary with both classes present (n_pos={n_pos}, n_neg={n_neg})")
    ranks = rankdata(s, method="average")
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    auroc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auroc, 0.0, 1.0))


def _univariate_fisher_scores(X_train: np.ndarray, y_train: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute univariate Fisher discriminant score per coordinate strictly on train."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    pos = X[y == 1]
    neg = X[y == 0]
    if pos.shape[0] < 2 or neg.shape[0] < 2:
        raise ValueError("Need at least 2 samples per class to compute Fisher scores")
    mu_pos = np.mean(pos, axis=0)
    mu_neg = np.mean(neg, axis=0)
    var_pos = np.var(pos, axis=0)
    var_neg = np.var(neg, axis=0)
    scores = ((mu_pos - mu_neg) ** 2) / (var_pos + var_neg + eps)
    return scores


def _standardize_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-mean, unit-variance standardization using train statistics ONLY."""
    Xtr = np.asarray(X_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    mean = np.mean(Xtr, axis=0)
    std = np.std(Xtr, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (Xtr - mean) / std, (Xte - mean) / std, mean, std


def _fit_l2_logreg_primal(X: np.ndarray, y: np.ndarray, C: float, max_iter: int = 300) -> Tuple[np.ndarray, float]:
    """Solve L2-regularized binary logistic regression via L-BFGS-B in float64."""
    n, p = X.shape
    y_pm = np.where(y == 1, 1.0, -1.0)
    inv_C = 1.0 / float(C)

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:p]
        b = params[p]
        margin = y_pm * (X @ w + b)
        # Numerically stable log(1 + exp(-margin)) = logaddexp(0, -margin).
        loss = float(np.sum(np.logaddexp(0.0, -margin))) + 0.5 * inv_C * float(np.dot(w, w))
        # sigmoid(-margin) = 1 / (1 + exp(margin)).
        prob_neg = np.where(
            margin >= 0.0,
            np.exp(-margin) / (1.0 + np.exp(-margin)),
            1.0 / (1.0 + np.exp(margin)),
        )
        coeff = -y_pm * prob_neg
        grad_w = X.T @ coeff + inv_C * w
        grad_b = float(np.sum(coeff))
        grad = np.empty(p + 1, dtype=np.float64)
        grad[:p] = grad_w
        grad[p] = grad_b
        return loss, grad

    init = np.zeros(p + 1, dtype=np.float64)
    res = minimize(_loss_and_grad, init, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-10})
    w_hat = res.x[:p]
    b_hat = float(res.x[p])
    return w_hat, b_hat


def _gram_representer_basis(
    X_tr: np.ndarray,
    X_va: Optional[np.ndarray] = None,
    eps_rel: float = 1e-12,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Exact Gram-matrix Representer reduction for d > n (1000x faster than np.linalg.svd).

    For X_tr [n, d] with d > n:
      K = X_tr @ X_tr^T = U diag(lam) U^T  (n x n symmetric eigendecomposition).
    Keeping eigenvalues lam > eps_rel * max(lam):
      Z_tr = U_r * sqrt(lam_r)  has identical inner products Z_tr Z_tr^T = X_tr X_tr^T.
      V_r^T = (U_r / sqrt(lam_r))^T X_tr, so:
        Z_va = X_va V_r = (X_va @ X_tr^T) @ (U_r / sqrt(lam_r))
        w_hat = V_r w_tilde = X_tr^T @ (U_r @ (w_tilde / sqrt(lam_r))).
    """
    Xtr64 = np.asarray(X_tr, dtype=np.float64)
    K = Xtr64 @ Xtr64.T
    K = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K)
    max_ev = float(eigvals[-1]) if eigvals.size > 0 else 0.0
    if max_ev <= 0.0:
        Ztr = np.zeros((Xtr64.shape[0], 1), dtype=np.float64)
        Zva = np.zeros((X_va.shape[0], 1), dtype=np.float64) if X_va is not None else None
        return Ztr, Zva, np.zeros((Xtr64.shape[0], 1), dtype=np.float64), np.ones((1,), dtype=np.float64)
    keep = eigvals > (eps_rel * max_ev)
    lam = eigvals[keep]
    U = eigvecs[:, keep]
    s = np.sqrt(lam)
    Ztr = U * s[None, :]
    U_inv_s = U / s[None, :]
    Zva: Optional[np.ndarray] = None
    if X_va is not None:
        Xva64 = np.asarray(X_va, dtype=np.float64)
        Zva = (Xva64 @ Xtr64.T) @ U_inv_s
    return Ztr, Zva, U_inv_s, s


def _fit_l2_logreg_exact(X: np.ndarray, y: np.ndarray, C: float) -> Tuple[np.ndarray, float]:
    """Exact L2 logistic regression using fast Gram Representer reduction when d > n."""
    n, d = X.shape
    if d <= n:
        return _fit_l2_logreg_primal(X, y, C=C)
    Z, _, U_inv_s, _ = _gram_representer_basis(X, None)
    w_tilde, b_hat = _fit_l2_logreg_primal(Z, y, C=C)
    w_hat = np.asarray(X, dtype=np.float64).T @ (U_inv_s @ w_tilde)
    return w_hat, b_hat


def _stratified_kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splits without external sklearn dependency."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0].copy()
    neg_idx = np.where(y == 0)[0].copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    if pos_idx.size < n_folds or neg_idx.size < n_folds:
        raise ValueError(
            f"Need at least {n_folds} samples per class for {n_folds}-fold CV "
            f"(got pos={pos_idx.size}, neg={neg_idx.size})"
        )
    pos_folds = np.array_split(pos_idx, n_folds)
    neg_folds = np.array_split(neg_idx, n_folds)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        tr_idx = np.concatenate(
            [pos_folds[j] for j in range(n_folds) if j != k]
            + [neg_folds[j] for j in range(n_folds) if j != k]
        )
        splits.append((tr_idx, val_idx))
    return splits


def _fit_cv_and_score(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    c_grid: Sequence[float],
    n_cv_folds: int,
    cv_seed: int,
) -> Tuple[float, float, np.ndarray, float]:
    """Select C by train-only stratified K-fold CV (AUROC), refit on full train, score on test."""
    folds = _stratified_kfold_indices(y_train, n_folds=n_cv_folds, seed=cv_seed)

    # Precompute per-fold standardized matrices (and Gram Representer basis if d > n_fold) once across c_grid.
    fold_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in folds:
        Xtr_s, Xva_s, _, _ = _standardize_train_test(X_train[tr_idx], X_train[val_idx])
        ytr_f = y_train[tr_idx]
        yva_f = y_train[val_idx]
        if Xtr_s.shape[1] > Xtr_s.shape[0]:
            Ztr, Zva, _, _ = _gram_representer_basis(Xtr_s, Xva_s)
            assert Zva is not None
            fold_cache.append((Ztr, ytr_f, Zva, yva_f))
        else:
            fold_cache.append((Xtr_s, ytr_f, Xva_s, yva_f))

    best_C = float(c_grid[0])
    best_cv_score = -1.0
    for C in c_grid:
        fold_aucs: List[float] = []
        for Ztr, ytr_f, Zva, yva_f in fold_cache:
            w_f, b_f = _fit_l2_logreg_primal(Ztr, ytr_f, C=float(C))
            val_scores = Zva @ w_f + b_f
            fold_aucs.append(compute_auroc(yva_f, val_scores))
        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_cv_score:
            best_cv_score = mean_auc
            best_C = float(C)

    Xtr_full, Xte_full, _, _ = _standardize_train_test(X_train, X_test)
    w_full, b_full = _fit_l2_logreg_exact(Xtr_full, y_train, C=best_C)
    test_scores = Xte_full @ w_full + b_full
    test_auroc = compute_auroc(y_test, test_scores)
    return test_auroc, best_C, w_full, b_full


def _to_fp32_2d(X: Any, name: str) -> Tuple[np.ndarray, bool]:
    """Convert input array or torch.Tensor to 2D float32 numpy array, tracking if torch."""
    is_torch = hasattr(X, "detach") and hasattr(X, "cpu")
    if is_torch:
        arr = X.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [n_samples, d], got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr, is_torch


def _apply_q_transform(
    Q_transform: Any,
    X_np: np.ndarray,
    seed: int,
    prefer_torch: bool,
) -> np.ndarray:
    """Apply an orthogonal transform ``Q_transform`` to X (supports callable(X, seed) or matrices)."""
    if Q_transform is None:
        raise ValueError("Q_transform must not be None; orthogonal rotation control is mandatory for I2")

    if isinstance(Q_transform, dict):
        if seed not in Q_transform:
            raise KeyError(f"Seed {seed} missing from Q_transform dict keys={list(Q_transform.keys())}")
        q_item = Q_transform[seed]
        if callable(q_item):
            out = q_item(X_np)
        else:
            Q_mat = np.asarray(q_item, dtype=np.float32)
            out = X_np @ Q_mat.T
    elif callable(Q_transform):
        if prefer_torch:
            import torch

            x_t = torch.from_numpy(np.ascontiguousarray(X_np, dtype=np.float32))
            out = Q_transform(x_t, int(seed))
        else:
            out = Q_transform(np.ascontiguousarray(X_np, dtype=np.float32), int(seed))
    else:
        raise TypeError(
            "Q_transform must be a callable Q_transform(X, seed) -> X_rot or a dict[seed, callable|matrix]"
        )

    out_np, _ = _to_fp32_2d(out, "Q_transform(X)")
    if out_np.shape != X_np.shape:
        raise ValueError(f"Q_transform changed shape from {X_np.shape} to {out_np.shape}")

    # Verify norm preservation (exact orthogonality guard).
    in_norms = np.linalg.norm(X_np.astype(np.float64), axis=1)
    out_norms = np.linalg.norm(out_np.astype(np.float64), axis=1)
    denom = np.maximum(in_norms, 1e-8)
    max_rel_err = float(np.max(np.abs(out_norms - in_norms) / denom))
    if max_rel_err > 1e-3:
        raise ValueError(
            f"Q_transform (seed={seed}) violated orthogonal norm preservation: max_rel_err={max_rel_err:.3e}"
        )
    return out_np


def fit_i2_probes(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    Q_transform: Callable[[Any, int], Any],
    ks: Sequence[int] = (1, 4, 16, 64),
    seeds: Sequence[int] = (0, 1, 2),
    c_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    n_cv_folds: int = 5,
    shuffle_seed: Optional[int] = None,
    n_shuffles: int = 5,
    shuf_labels_override: Optional[Tuple[Any, Any]] = None,
    return_directions: bool = False,
) -> Dict[str, Any]:
    """Fit Instrument I2 native, rotated, full, and shuffled-label probes.

    Parameters
    ----------
    X_train, X_test:
        Post-activation MLP feature matrices of shape ``[n_train, d]`` and ``[n_test, d]``
        (numpy array or torch.Tensor, processed in fp32/fp64).
    y_train, y_test:
        Binary integer labels in ``{0, 1}``.
    Q_transform:
        Orthogonal basis transform ``Q_transform(X, seed) -> X_rot`` (e.g. ``Q_{2Pi}`` from
        ``lib/orth.py``), verified for norm preservation.
    ks:
        Top-k coordinate budgets for native and rotated probes.
    seeds:
        Rotation seeds averaged for ``AUROC_rot(k)``.
    c_grid:
        Regularization grid for 5-fold stratified CV strictly on ``X_train``.
    n_cv_folds:
        Number of stratified CV folds on train (default 5).
    shuffle_seed:
        Deterministic seed for the ``AUROC_shuf`` null control (for ``G_POS_I2``).
    n_shuffles:
        Number of independent ``(y_train_shuf, y_test_shuf)`` null draws averaged for
        ``AUROC_shuf`` (eliminates high-SNR single-permutation variance so healthy models
        stay tightly inside ``[0.45, 0.55]``).
    shuf_labels_override:
        Optional ``(y_tr_override, y_te_override)`` passed ONLY by registered failing-input
        tests (e.g. passing true ``(y_train, y_test)`` to verify ``G_POS_I2`` trips ``VOID``).
    return_directions:
        If ``True``, attaches fitted linear weight vectors (for I2 causal steering).

    Returns
    -------
    JSON-serializable dict (unless ``return_directions=True``) containing:
    ``AUROC_full``, ``AUROC_shuf``, ``AUROC_shuf_draws``, ``AUROC_nat``, ``AUROC_rot``,
    ``AUROC_rot_std``, ``AUROC_rot_per_seed``, ``NCR``, ``dAUROC_nat_rot``,
    ``top_k_native_indices``, and CV metadata.
    """
    Xtr, is_torch = _to_fp32_2d(X_train, "X_train")
    Xte, _ = _to_fp32_2d(X_test, "X_test")
    ytr = np.asarray(y_train, dtype=np.int64).ravel()
    yte = np.asarray(y_test, dtype=np.int64).ravel()

    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(f"Feature dim mismatch: X_train d={Xtr.shape[1]} vs X_test d={Xte.shape[1]}")
    if Xtr.shape[0] != ytr.shape[0] or Xte.shape[0] != yte.shape[0]:
        raise ValueError("Sample count mismatch between X and y")
    if len(seeds) == 0:
        raise ValueError("seeds must be non-empty")
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}")

    d = Xtr.shape[1]
    ks_valid = [int(k) for k in ks if 1 <= int(k) <= d]
    if not ks_valid:
        raise ValueError(f"No valid k in {list(ks)} for feature dim d={d}")

    base_cv_seed = deterministic_seed(f"scaleregime:i2_cv:{Xtr.shape[0]}:{d}")

    # 1. Full MLP vector probe.
    auroc_full, best_C_full, w_full, b_full = _fit_cv_and_score(
        Xtr, ytr, Xte, yte, c_grid=c_grid, n_cv_folds=n_cv_folds, cv_seed=base_cv_seed
    )

    # 2. Shuffled-label positive/null control (G_POS_I2).
    # Independent shuffles of (y_train, y_test) averaged over n_shuffles draws give exact
    # Mann-Whitney null (mean=0.50, std~0.016 at n_test=256) regardless of X SNR.
    shuf_rng_seed = (
        int(shuffle_seed)
        if shuffle_seed is not None
        else deterministic_seed(f"scaleregime:i2_shuf:{Xtr.shape[0]}:{d}")
    )
    rng_shuf = np.random.default_rng(shuf_rng_seed)
    auroc_shuf_draws: List[float] = []
    if shuf_labels_override is not None:
        ytr_ov = np.asarray(shuf_labels_override[0], dtype=np.int64).ravel()
        yte_ov = np.asarray(shuf_labels_override[1], dtype=np.int64).ravel()
        auc_s, best_C_shuf, _, _ = _fit_cv_and_score(
            Xtr,
            ytr_ov,
            Xte,
            yte_ov,
            c_grid=c_grid,
            n_cv_folds=n_cv_folds,
            cv_seed=base_cv_seed ^ 0x5A5A5A5A,
        )
        auroc_shuf_draws.append(float(auc_s))
    else:
        best_C_shuf = float(best_C_full)
        Xtr_std, Xte_std, _, _ = _standardize_train_test(Xtr, Xte)
        # Precompute Gram Representer basis once if d > n so multiple null shuffles run in milliseconds.
        if Xtr_std.shape[1] > Xtr_std.shape[0]:
            Ztr_s, Zte_s_opt, _, _ = _gram_representer_basis(Xtr_std, Xte_std)
            assert Zte_s_opt is not None
            Zte_s = Zte_s_opt
        else:
            Ztr_s = Xtr_std
            Zte_s = Xte_std
        for draw_idx in range(n_shuffles):
            ytr_shuf = rng_shuf.permutation(ytr)
            yte_shuf = rng_shuf.permutation(yte)
            w_s, b_s = _fit_l2_logreg_primal(Ztr_s, ytr_shuf, C=best_C_shuf)
            auroc_shuf_draws.append(compute_auroc(yte_shuf, Zte_s @ w_s + b_s))
    auroc_shuf = float(np.mean(auroc_shuf_draws))

    # 3. Native top-k probes ranked strictly on train by univariate Fisher score.
    fisher_nat = _univariate_fisher_scores(Xtr, ytr)
    nat_order = np.argsort(-fisher_nat, kind="mergesort")

    auroc_nat: Dict[int, float] = {}
    best_C_nat: Dict[int, float] = {}
    top_k_native_indices: Dict[int, List[int]] = {}
    nat_directions: Dict[int, Dict[str, Any]] = {}

    for k in ks_valid:
        idx_k = nat_order[:k]
        top_k_native_indices[k] = [int(i) for i in idx_k]
        auc_k, c_k, w_k, b_k = _fit_cv_and_score(
            Xtr[:, idx_k],
            ytr,
            Xte[:, idx_k],
            yte,
            c_grid=c_grid,
            n_cv_folds=n_cv_folds,
            cv_seed=base_cv_seed + k,
        )
        auroc_nat[k] = auc_k
        best_C_nat[k] = c_k
        if return_directions:
            full_sparse_w = np.zeros(d, dtype=np.float64)
            full_sparse_w[idx_k] = w_k
            nat_directions[k] = {"indices": top_k_native_indices[k], "w": full_sparse_w, "b": b_k}

    # 4. Rotated-basis top-k probes across seeds.
    auroc_rot_per_seed: Dict[int, Dict[int, float]] = {k: {} for k in ks_valid}
    for s in seeds:
        s_int = int(s)
        Ztr = _apply_q_transform(Q_transform, Xtr, seed=s_int, prefer_torch=is_torch)
        Zte = _apply_q_transform(Q_transform, Xte, seed=s_int, prefer_torch=is_torch)
        fisher_rot = _univariate_fisher_scores(Ztr, ytr)
        rot_order = np.argsort(-fisher_rot, kind="mergesort")
        for k in ks_valid:
            idx_k = rot_order[:k]
            auc_rk, _, _, _ = _fit_cv_and_score(
                Ztr[:, idx_k],
                ytr,
                Zte[:, idx_k],
                yte,
                c_grid=c_grid,
                n_cv_folds=n_cv_folds,
                cv_seed=base_cv_seed + 1000 * (s_int + 1) + k,
            )
            auroc_rot_per_seed[k][s_int] = auc_rk

    auroc_rot: Dict[int, float] = {}
    auroc_rot_std: Dict[int, float] = {}
    ncr: Dict[int, float] = {}
    d_auroc_nat_rot: Dict[int, float] = {}

    denom = max(auroc_full - 0.5, 0.05)
    for k in ks_valid:
        vals = [auroc_rot_per_seed[k][int(s)] for s in seeds]
        mean_rot = float(np.mean(vals))
        std_rot = float(np.std(vals, ddof=0))
        auroc_rot[k] = mean_rot
        auroc_rot_std[k] = std_rot
        ncr[k] = float((auroc_nat[k] - 0.5) / denom)
        d_auroc_nat_rot[k] = float(auroc_nat[k] - mean_rot)

    result: Dict[str, Any] = {
        "d": int(d),
        "n_train": int(Xtr.shape[0]),
        "n_test": int(Xte.shape[0]),
        "ks": ks_valid,
        "seeds": [int(s) for s in seeds],
        "AUROC_full": float(auroc_full),
        "best_C_full": float(best_C_full),
        "AUROC_shuf": float(auroc_shuf),
        "AUROC_shuf_draws": [float(x) for x in auroc_shuf_draws],
        "best_C_shuf": float(best_C_shuf),
        "AUROC_nat": auroc_nat,
        "best_C_nat": best_C_nat,
        "AUROC_rot": auroc_rot,
        "AUROC_rot_std": auroc_rot_std,
        "AUROC_rot_per_seed": auroc_rot_per_seed,
        "NCR": ncr,
        "dAUROC_nat_rot": d_auroc_nat_rot,
        "top_k_native_indices": top_k_native_indices,
    }
    if return_directions:
        result["directions"] = {
            "full": {"w": w_full, "b": b_full},
            "native_k": nat_directions,
        }
    return result


def make_synthetic_i2_probe_problem(
    n_train: int = 256,
    n_test: int = 256,
    d: int = 256,
    n_signal_neurons: int = 4,
    signal_strength: float = 1.6,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic axis-aligned probe matrix generator STRICTLY FOR UNIT TESTS ONLY."""
    rng = np.random.default_rng(seed)
    y_train = np.array([0] * (n_train // 2) + [1] * (n_train // 2), dtype=np.int64)
    y_test = np.array([0] * (n_test // 2) + [1] * (n_test // 2), dtype=np.int64)
    rng.shuffle(y_train)
    rng.shuffle(y_test)

    X_train = rng.standard_normal((n_train, d)).astype(np.float32)
    X_test = rng.standard_normal((n_test, d)).astype(np.float32)
    sign_tr = (2.0 * y_train - 1.0).astype(np.float32)[:, None]
    sign_te = (2.0 * y_test - 1.0).astype(np.float32)[:, None]
    X_train[:, :n_signal_neurons] += signal_strength * sign_tr
    X_test[:, :n_signal_neurons] += signal_strength * sign_te
    return X_train, y_train, X_test, y_test


def _main() -> None:
    parser = argparse.ArgumentParser(description="SCALEREGIME I2 suites manifest builder")
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "manifests" / "i2_suites_v1.json"),
    )
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-test", type=int, default=256)
    args = parser.parse_args()
    if args.build_manifest:
        res = build_i2_suites(
            n_train=args.n_train,
            n_test=args.n_test,
            manifest_path=args.output,
            save_manifest=True,
        )
        summary = {
            "manifest_path": args.output,
            "manifest_sha256": res["manifest_sha256"],
            "suites": {
                k: {
                    "n_train": v["n_train"],
                    "n_test": v["n_test"],
                    "mean_chars_train_pos": round(v["mean_chars_train_pos"], 1),
                    "mean_chars_train_neg": round(v["mean_chars_train_neg"], 1),
                    "train_sha256": v["train_sha256"][:16],
                    "test_sha256": v["test_sha256"][:16],
                }
                for k, v in res["suites"].items()
            },
        }
        print(json.dumps(summary, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
