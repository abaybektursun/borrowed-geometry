"""Dataset loading, deterministic splitting, cross-tokenizer alignment, and fair grading for KEYGRAFT.

Implements:
  - PopQA-16-Cloze loader (`akariasai/PopQA` via HF `datasets`), optional Hernandez-LRE loader,
    and zero-download offline synthetic fixture for CPU `dryrun.py`.
  - Exact 16-relation taxonomy split into Type-I (10 subject-enriched relations) and Type-II
    (6 creative-work / late-associative relations matching Anthropic Part 1 App. D).
  - 4 cloze templates (T0..T3) per relation with guaranteed non-empty prefixes/suffixes,
    exact `(c0, c1)` subject spans from template substitution (NEVER `str.find`),
    and 3-shot ICL prompt builder pulling exemplars strictly from `POOL_FIT`.
  - Deterministic subject-disjoint splits via `SHA256("keygraft_v1|" + str(subj_id))`
    (40% POOL_FIT / 15% POOL_VAL / 45% POOL_TEST) with `assert_zero_subject_overlap()` and
    `tag_answer_seen_in_fit()` for mandatory answer-disjoint subgroup reporting.
  - Cross-tokenizer exact last-subject-token locator verifying BOTH prefix-tokenization
    invariance (`tok(prompt).input_ids[:p+1] == tok(prompt[:c1]).input_ids`) AND character
    offset mapping agreement (with robust fallback for slow tokenizers), enforcing
    `p >= 1`, `len(ids) > p + 1`, and `prompt == prompt.rstrip()` across BOS and BOS-less
    tokenizers (Llama-3.1, Qwen2.5, Qwen3, Gemma-2, OLMo).
  - Fair cross-tokenizer answer grader (`grade_answer_batch`) computing:
      * `Acc_top1` (exact first-token match with optional leading space / case-insensitive norm),
      * `Acc_multi` (greedy continuation up to `max_new_tokens=6`, NFKC + casefold + strip,
        matching an answer alias followed by non-alphanumeric boundary or end-of-string),
      * `logp_target` (summed & length-normalized teacher-forced log-prob using exact
        prefix-concatenated answer tokens `tok(prompt + " " + answer)[len(tok(prompt)):]`),
      * 50-way within-relation candidate ranking (both length-normalized and summed log-prob).
  - Surface-leakage exclusion, swap-pair answer-conflict filtering, per-relation majority-answer
    baseline, and explicit 4-check stratum classifier (`TEST_BOTH_KNOWN`, `TEST_DARK_MEM`,
    `TEST_TRULY_ABSENT` with `high_purity_rank_gt_5`, and falsifier `TEST_NEITHER_KNOWN`).
  - Strict '\\n'-only JSONL I/O immune to Unicode U+2028/U+2029 line separators.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants: PopQA-16 Exact Relation Taxonomy & Cloze Templates
# ---------------------------------------------------------------------------
# PopQA (`akariasai/PopQA`) contains exactly these 16 Wikidata relation strings (`prop`),
# partitioned into:
#   - Type-I (10 subject-enriched early-mid relations):
#       capital, capital of, country, place of birth, occupation,
#       sport, religion, color, father, mother
#   - Type-II (6 creative-work / late-associative relations, Anthropic Part 1 App. D contrast):
#       author, director, composer, producer, screenwriter, genre
# Note: `capital` and `capital of` are inverse relations; `tag_answer_seen_in_fit()` checks
# BOTH POOL_FIT answers AND POOL_FIT subjects (`ans_seen_as_fit_ans`, `ans_seen_in_fit_any`)
# so inverse entities are never mis-tagged as unseen.

TYPE_I_RELATIONS: tuple[str, ...] = (
    "capital",
    "capital of",
    "country",
    "place of birth",
    "occupation",
    "sport",
    "religion",
    "color",
    "father",
    "mother",
)

TYPE_II_RELATIONS: tuple[str, ...] = (
    "author",
    "director",
    "composer",
    "producer",
    "screenwriter",
    "genre",
)

ALL_RELATIONS: tuple[str, ...] = TYPE_I_RELATIONS + TYPE_II_RELATIONS

RELATION_TO_TYPE: dict[str, str] = {
    **{r: "Type-I" for r in TYPE_I_RELATIONS},
    **{r: "Type-II" for r in TYPE_II_RELATIONS},
}

# Every template is stored as (prefix, suffix) such that:
#   prompt = prefix + subject + suffix
# Invariants satisfied by construction for all 64 templates:
#   1. prefix is non-empty and ends with " " -> guarantees p >= 1 even without BOS (Qwen2.5/Qwen3).
#   2. suffix starts with " " (never "'s") -> prevents BPE boundary merges across c1.
#   3. suffix is non-empty and stripped on the right -> guarantees prompt == prompt.rstrip()
#      and at least 1 token strictly after p (len(ids) > p + 1).
CLOZE_TEMPLATES: dict[str, dict[str, tuple[str, str]]] = {
    # --- Type-I (10 subject-enriched early-mid relations) ---
    "capital": {
        "T0": ("The capital city of ", " is"),
        "T1": ("The seat of government for ", " is the city of"),
        "T2": ("The administrative capital city of ", " is"),
        "T3": ("Geographically, the capital city of ", " is"),
    },
    "capital of": {
        "T0": ("The city of ", " is the capital of"),
        "T1": ("Historically, ", " is the capital city of"),
        "T2": ("Geographically, ", " serves as the capital of"),
        "T3": ("The metropolis of ", " is the capital of"),
    },
    "country": {
        "T0": ("The place ", " is located in the country of"),
        "T1": ("Geographically, ", " is located in the country of"),
        "T2": ("On the map, ", " is situated in the country of"),
        "T3": ("The location ", " belongs to the country of"),
    },
    "place of birth": {
        "T0": ("In biographical records, ", " was born in the city of"),
        "T1": ("The hometown and birth city of ", " is"),
        "T2": ("The city where ", " was born is"),
        "T3": ("Geographically, the birthplace city of ", " is"),
    },
    "occupation": {
        "T0": ("By profession, ", " is a"),
        "T1": ("Professionally, ", " works as a"),
        "T2": ("In biographies, ", " worked as a"),
        "T3": ("In career records, ", " is professionally a"),
    },
    "sport": {
        "T0": ("The athlete ", " plays the sport of"),
        "T1": ("In athletics, ", " is best known for the sport of"),
        "T2": ("Professionally, ", " competed in the sport of"),
        "T3": ("In sports history, ", " played the sport of"),
    },
    "religion": {
        "T0": ("By faith, ", " practices the religion of"),
        "T1": ("Religiously, ", " adheres to the religion of"),
        "T2": ("In terms of faith, ", " belongs to the religion of"),
        "T3": ("Historically, ", " followed the religion of"),
    },
    "color": {
        "T0": ("Visually, ", " has the color"),
        "T1": ("In appearance, ", " is characterized by the color"),
        "T2": ("Typically, ", " is known for the color"),
        "T3": ("The characteristic color of ", " is"),
    },
    "father": {
        "T0": ("The father of ", " is named"),
        "T1": ("In family records, ", " was fathered by"),
        "T2": ("Historically, the father of ", " was named"),
        "T3": ("The biological father of ", " is named"),
    },
    "mother": {
        "T0": ("The mother of ", " is named"),
        "T1": ("In family records, the mother of ", " is named"),
        "T2": ("Historically, the mother of ", " was named"),
        "T3": ("The biological mother of ", " is named"),
    },
    # --- Type-II (6 creative-work / late-associative relations) ---
    "author": {
        "T0": ("The book ", " was written by author"),
        "T1": ("The novel ", " was authored by"),
        "T2": ("The work ", " was written by"),
        "T3": ("In literature, ", " was written by"),
    },
    "director": {
        "T0": ("The film ", " was directed by"),
        "T1": ("The movie ", " was directed by filmmaker"),
        "T2": ("In cinema, ", " was directed by"),
        "T3": ("The motion picture ", " was directed by"),
    },
    "composer": {
        "T0": ("The music for ", " was composed by"),
        "T1": ("The score for ", " was composed by"),
        "T2": ("The musical work ", " was composed by"),
        "T3": ("The soundtrack for ", " was written by composer"),
    },
    "producer": {
        "T0": ("The film ", " was produced by"),
        "T1": ("The production ", " was produced by"),
        "T2": ("The movie ", " was produced by producer"),
        "T3": ("In cinema, ", " was produced by"),
    },
    "screenwriter": {
        "T0": ("The screenplay for ", " was written by"),
        "T1": ("The film ", " was scripted by"),
        "T2": ("The script for ", " was written by screenwriter"),
        "T3": ("The movie ", " had its screenplay written by"),
    },
    "genre": {
        "T0": ("The work ", " belongs to the genre of"),
        "T1": ("Stylistically, ", " is classified in the genre of"),
        "T2": ("In arts and media, ", " belongs to the genre of"),
        "T3": ("By style, ", " falls under the genre of"),
    },
}

TEMPLATE_KEYS: tuple[str, ...] = ("T0", "T1", "T2", "T3")
SPLIT_SALT: str = "keygraft_v1"
VALID_SPLITS: tuple[str, ...] = ("POOL_FIT", "POOL_VAL", "POOL_TEST")
VALID_STRATA: tuple[str, ...] = (
    "TEST_BOTH_KNOWN",
    "TEST_DARK_MEM",
    "TEST_TRULY_ABSENT",
    "TEST_NEITHER_KNOWN",
    "RECIP_ONLY",
    "DONOR_UNSTABLE",
)

# Verify template invariants at import time (explicit ValueError so `python -O` cannot strip).
for _rel in ALL_RELATIONS:
    if _rel not in CLOZE_TEMPLATES:
        raise ValueError(f"Missing templates for relation {_rel!r}")
    for _tk in TEMPLATE_KEYS:
        _pre, _suf = CLOZE_TEMPLATES[_rel][_tk]
        if not (len(_pre) > 0 and _pre.endswith(" ")):
            raise ValueError(f"Bad prefix for {_rel}/{_tk}: {_pre!r}")
        if not (len(_suf) > 1 and _suf.startswith(" ") and _suf == _suf.rstrip()):
            raise ValueError(f"Bad suffix for {_rel}/{_tk}: {_suf!r}")


# ---------------------------------------------------------------------------
# Exceptions & Data Structures
# ---------------------------------------------------------------------------


class SubjectAlignmentError(ValueError):
    """Raised when a subject's exact last-token position cannot be verified cleanly."""


class AnswerTokenizationError(ValueError):
    """Raised when prompt + answer tokenization breaks prefix invariance."""


@dataclass(frozen=True)
class PromptInstance:
    prompt: str
    subject: str
    char_span: tuple[int, int]
    template: str


@dataclass
class FactRecord:
    fact_id: str
    subj_id: str
    subj: str
    relation: str
    relation_type: str
    obj: str
    obj_id: str
    possible_answers: list[str]
    prompts: dict[str, str]
    subject_spans: dict[str, tuple[int, int]]
    split: str = ""
    ans_seen_in_fit: bool = False
    ans_seen_as_fit_ans: bool = False
    ans_seen_as_fit_subj: bool = False
    ans_seen_in_fit_any: bool = False
    ans_seen_in_fit_same_rel: bool = False
    manifest_sha256: str = ""
    s_pop: float | None = None
    o_pop: float | None = None
    source: str = "popqa"

    def get_prompt_and_span(self, template: str = "T0") -> tuple[str, tuple[int, int]]:
        if template not in self.prompts or template not in self.subject_spans:
            raise KeyError(f"Template {template!r} not found in FactRecord {self.fact_id!r}")
        return self.prompts[template], self.subject_spans[template]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["subject_spans"] = {k: list(v) for k, v in self.subject_spans.items()}
        return d


@dataclass
class GradeResult:
    fact_id: str
    relation: str
    relation_type: str
    template: str
    prompt: str
    subject: str
    gold_obj: str
    possible_answers: list[str]
    acc_top1: bool
    acc_multi: bool
    top1_token_id: int
    top1_token_str: str
    generated_text: str
    generated_token_ids: list[int]
    logp_target: float
    logp_target_norm: float
    n_target_tokens: int
    cand_rank: int | None = None
    cand_rank_sum: int | None = None
    cand_total: int = 0
    cand_rank_is_1: bool | None = None
    cand_rank_gt_5: bool | None = None
    cand_top1_answer: str | None = None
    cand_gold_logp_norm: float | None = None
    cand_gold_logp_sum: float | None = None
    cand_margin_norm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StratumResult:
    fact_id: str
    stratum: str
    high_purity_rank_gt_5: bool
    dark_triggers: list[str] = field(default_factory=list)
    strict_neither_absent: bool = False
    recip_cand_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Strict '\n'-only JSONL I/O (Immune to U+2028 / U+2029)
# ---------------------------------------------------------------------------


def write_jsonl_strict(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Write JSONL records separated strictly by '\\n' (UTF-8, ensure_ascii=False)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in records:
        encoded = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        if "\n" in encoded or "\r" in encoded:
            raise ValueError("Serialized JSON record unexpectedly contained raw CR/LF")
        lines.append(encoded)
    content = "\n".join(lines) + ("\n" if lines else "")
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    return target


def read_jsonl_strict(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL strictly split on '\\n' (NEVER .splitlines(), which splits U+2028/U+2029)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"JSONL file not found: {target}")
    with open(target, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    if raw == "":
        return []
    if raw.endswith("\n"):
        raw = raw[:-1]
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.split("\n"), start=1):
        if line == "":
            raise ValueError(f"Empty line inside JSONL at line {line_no} of {target}")
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no} of {target} is not a JSON object")
        records.append(obj)
    return records


# ---------------------------------------------------------------------------
# Normalization, Leakage Filtering & Swap-Pair Conflict Hygiene
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_PUNCT_RE = re.compile(r"^[\s\"'`“”‘’:;,.\-–—()\[\]]+")


def normalize_text_nfkc(text: str) -> str:
    """Deterministic NFKC + casefold + strip + collapsed internal whitespace."""
    norm = unicodedata.normalize("NFKC", str(text)).casefold().strip()
    return _WHITESPACE_RE.sub(" ", norm)


def strip_leading_article(norm_text: str) -> str:
    """Strip a single leading English article ('the ', 'a ', 'an ') if non-empty remainder."""
    for art in ("the ", "a ", "an "):
        if norm_text.startswith(art) and len(norm_text) > len(art):
            return norm_text[len(art) :].strip()
    return norm_text


def _dedupe_answers(obj: str, possible_answers: Sequence[str] | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    candidates = [obj] + (list(possible_answers) if possible_answers else [])
    for ans in candidates:
        if not isinstance(ans, str):
            continue
        cleaned = ans.strip()
        if not cleaned:
            continue
        key = normalize_text_nfkc(cleaned)
        if key and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _parse_possible_answers(raw: Any, fallback_obj: str) -> list[str]:
    parsed: list[str] = []
    if isinstance(raw, list):
        parsed = [str(x) for x in raw]
    elif isinstance(raw, str):
        s = raw.strip()
        if s:
            try:
                val = json.loads(s)
                if isinstance(val, list):
                    parsed = [str(x) for x in val]
                elif isinstance(val, str):
                    parsed = [val]
            except json.JSONDecodeError:
                try:
                    val = ast.literal_eval(s)
                    if isinstance(val, (list, tuple)):
                        parsed = [str(x) for x in val]
                    elif isinstance(val, str):
                        parsed = [val]
                except (ValueError, SyntaxError):
                    parsed = [s]
    return _dedupe_answers(fallback_obj, parsed)


def has_surface_leakage(
    prompt: str,
    possible_answers: Sequence[str],
    subject: str | None = None,
) -> bool:
    """Return True if any normalized answer alias leaks into the prompt (or subject).

    Uses word-boundary matching on the full prompt (preventing spurious drops such as
    'red' inside 'authored' or 'directed') plus direct substring matching inside `subject`
    for answers of length >= 4 (catching demonyms/derivatives such as 'Paris' in 'Parisian').
    """
    norm_prompt = normalize_text_nfkc(prompt)
    norm_subj = normalize_text_nfkc(subject) if subject is not None else ""
    for ans in possible_answers:
        norm_ans = normalize_text_nfkc(ans)
        if not norm_ans:
            continue
        if re.search(rf"(?<!\w){re.escape(norm_ans)}(?!\w)", norm_prompt):
            return True
        if norm_subj and len(norm_ans) >= 4 and norm_ans in norm_subj:
            return True
    return False


def are_answers_conflicting(
    answers_a: Sequence[str],
    answers_b: Sequence[str],
) -> bool:
    """Return True if any normalized alias pair is equal or prefix-related."""
    norms_a: set[str] = set()
    for a in answers_a:
        na = normalize_text_nfkc(a)
        if na:
            norms_a.add(na)
            norms_a.add(strip_leading_article(na))
    norms_b: set[str] = set()
    for b in answers_b:
        nb = normalize_text_nfkc(b)
        if nb:
            norms_b.add(nb)
            norms_b.add(strip_leading_article(nb))
    for na in norms_a:
        for nb in norms_b:
            if not na or not nb:
                continue
            if na == nb or na.startswith(nb) or nb.startswith(na):
                return True
    return False


def build_swap_pairs(
    facts: Sequence[FactRecord],
    *,
    seed: str = "keygraft_swap_v1",
) -> list[tuple[FactRecord, FactRecord]]:
    """Deterministically pair same-relation facts for activation/weight swaps.

    Strictly rejects any pair with:
      - identical subject (`subj_id` or normalized `subj`), OR
      - equal or prefix-related answers across `possible_answers`.
    Returns `(host_fact, donor_fact)` tuples.
    """
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation].append(f)

    pairs: list[tuple[FactRecord, FactRecord]] = []
    for rel in sorted(by_rel.keys()):
        group = sorted(
            by_rel[rel],
            key=lambda x: hashlib.sha256(f"{seed}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
        )
        n = len(group)
        if n < 2:
            continue
        for i, host in enumerate(group):
            host_subj_norm = normalize_text_nfkc(host.subj)
            chosen: FactRecord | None = None
            for offset in range(1, n):
                cand = group[(i + offset) % n]
                if cand.subj_id == host.subj_id:
                    continue
                if normalize_text_nfkc(cand.subj) == host_subj_norm:
                    continue
                if are_answers_conflicting(host.possible_answers, cand.possible_answers):
                    continue
                chosen = cand
                break
            if chosen is not None:
                pairs.append((host, chosen))
    return pairs


# ---------------------------------------------------------------------------
# Templates & 3-Shot ICL Prompt Builder
# ---------------------------------------------------------------------------


def render_template(relation: str, subject: str, template: str = "T0") -> PromptInstance:
    """Render a cloze prompt and return exact `[c0, c1)` subject character span.

    NEVER uses `str.find`: `[c0, c1)` is computed directly from `prefix + subject + suffix`.
    """
    if relation not in CLOZE_TEMPLATES:
        raise ValueError(f"Unknown relation {relation!r}; expected one of {ALL_RELATIONS}")
    if template not in CLOZE_TEMPLATES[relation]:
        raise ValueError(f"Unknown template {template!r}; expected one of {TEMPLATE_KEYS}")
    subj_clean = subject.strip()
    if not subj_clean:
        raise ValueError("Subject must be a non-empty string")
    prefix, suffix = CLOZE_TEMPLATES[relation][template]
    c0 = len(prefix)
    c1 = c0 + len(subj_clean)
    prompt = f"{prefix}{subj_clean}{suffix}"
    if prompt != prompt.rstrip():
        raise ValueError(f"Rendered prompt has trailing whitespace: {prompt!r}")
    if prompt[c0:c1] != subj_clean:
        raise AssertionError(f"Template span mismatch: {prompt[c0:c1]!r} != {subj_clean!r}")
    return PromptInstance(prompt=prompt, subject=subj_clean, char_span=(c0, c1), template=template)


def build_icl_prompt(
    query_fact: FactRecord,
    fit_pool: Sequence[FactRecord],
    *,
    template: str = "T0",
    n_shots: int = 3,
    seed_tag: str = "keygraft_icl_v1",
) -> PromptInstance:
    """Build a deterministic n-shot cloze ICL prompt pulling exemplars strictly from POOL_FIT.

    Fails loudly if:
      - any candidate exemplar in `fit_pool` is not from `POOL_FIT`,
      - fewer than `n_shots` subject-disjoint same-relation exemplars exist.
    Returns a `PromptInstance` whose `char_span` points directly to the query subject.
    """
    if n_shots < 1:
        raise ValueError(f"n_shots must be >= 1, got {n_shots}")
    for ex in fit_pool:
        if ex.split != "POOL_FIT":
            raise ValueError(
                f"ICL leakage violation: exemplar {ex.fact_id!r} has split={ex.split!r}, "
                f"expected strictly 'POOL_FIT'"
            )

    query_subj_norm = normalize_text_nfkc(query_fact.subj)
    eligible = [
        ex
        for ex in fit_pool
        if ex.relation == query_fact.relation
        and ex.subj_id != query_fact.subj_id
        and normalize_text_nfkc(ex.subj) != query_subj_norm
    ]
    if len(eligible) < n_shots:
        raise ValueError(
            f"Insufficient POOL_FIT exemplars for relation={query_fact.relation!r}: "
            f"need {n_shots}, found {len(eligible)}"
        )

    # Deterministic per-query ordering; prefer exemplars whose answers do not conflict with query or each other.
    ordered = sorted(
        eligible,
        key=lambda ex: hashlib.sha256(
            f"{seed_tag}|{query_fact.relation}|{query_fact.fact_id}|{ex.fact_id}".encode("utf-8")
        ).hexdigest(),
    )

    selected: list[FactRecord] = []
    # Pass 1: distinct non-conflicting answers from query and previously chosen exemplars.
    for ex in ordered:
        if are_answers_conflicting(ex.possible_answers, query_fact.possible_answers):
            continue
        if any(are_answers_conflicting(ex.possible_answers, prev.possible_answers) for prev in selected):
            continue
        selected.append(ex)
        if len(selected) == n_shots:
            break
    # Pass 2: relax inter-exemplar distinctness if relation has few unique answers (e.g., color/sport),
    # while STILL NEVER selecting an exemplar whose answer matches/conflicts with the query fact!
    if len(selected) < n_shots:
        chosen_ids = {ex.fact_id for ex in selected}
        for ex in ordered:
            if ex.fact_id in chosen_ids:
                continue
            if are_answers_conflicting(ex.possible_answers, query_fact.possible_answers):
                continue
            selected.append(ex)
            chosen_ids.add(ex.fact_id)
            if len(selected) == n_shots:
                break

    if len(selected) < n_shots:
        raise ValueError(
            f"Insufficient answer-disjoint POOL_FIT exemplars for relation={query_fact.relation!r} "
            f"(query={query_fact.fact_id!r}, obj={query_fact.obj!r}): "
            f"need {n_shots}, found {len(selected)}"
        )

    lines: list[str] = []
    for ex in selected:
        ex_prompt, _ = ex.get_prompt_and_span(template)
        lines.append(f"{ex_prompt} {ex.obj}")

    query_prompt, (qc0, qc1) = query_fact.get_prompt_and_span(template)
    prefix_block = "\n".join(lines) + "\n"
    full_prompt = prefix_block + query_prompt
    c0 = len(prefix_block) + qc0
    c1 = len(prefix_block) + qc1
    if full_prompt[c0:c1] != query_fact.subj:
        raise AssertionError(f"ICL span mismatch: {full_prompt[c0:c1]!r} != {query_fact.subj!r}")
    if full_prompt != full_prompt.rstrip():
        raise AssertionError(f"ICL prompt has trailing whitespace: {full_prompt!r}")
    return PromptInstance(
        prompt=full_prompt,
        subject=query_fact.subj,
        char_span=(c0, c1),
        template=f"ICL{n_shots}_{template}",
    )


# ---------------------------------------------------------------------------
# Deterministic Subject-Disjoint Splits & Answer-Seen-In-Fit Tagging
# ---------------------------------------------------------------------------


def sha256_unit_float(key: str) -> float:
    """Deterministic uniform float in [0, 1) derived from SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return val / float(1 << 64)


def assign_subject_splits(
    records: Sequence[FactRecord],
    *,
    fit_frac: float = 0.40,
    val_frac: float = 0.15,
    salt: str = SPLIT_SALT,
) -> list[FactRecord]:
    """Deterministically assign every FactRecord to POOL_FIT / POOL_VAL / POOL_TEST.

    Keyed strictly by canonical `subj_id` via `SHA256("keygraft_v1|" + str(subj_id))`.
    If multiple records share the exact same normalized subject surface string with
    different `subj_id`s (rare duplicate Wikidata QIDs), they are unified under their
    lexicographically smallest `subj_id` for split hashing so zero subject overlap holds
    simultaneously on BOTH `subj_id` AND normalized subject string.
    """
    if not (0.0 < fit_frac < 1.0 and 0.0 < val_frac < 1.0 and fit_frac + val_frac < 1.0):
        raise ValueError(f"Invalid split fractions: fit={fit_frac}, val={val_frac}")

    # Unify duplicate subject IDs that normalize to the identical subject string.
    norm_to_min_id: dict[str, str] = {}
    for rec in records:
        ns = normalize_text_nfkc(rec.subj)
        sid = str(rec.subj_id)
        if ns not in norm_to_min_id or sid < norm_to_min_id[ns]:
            norm_to_min_id[ns] = sid

    out: list[FactRecord] = []
    for rec in records:
        ns = normalize_text_nfkc(rec.subj)
        canon_sid = norm_to_min_id[ns]
        u = sha256_unit_float(f"{salt}|{canon_sid}")
        if u < fit_frac:
            split = "POOL_FIT"
        elif u < fit_frac + val_frac:
            split = "POOL_VAL"
        else:
            split = "POOL_TEST"
        rec.split = split
        out.append(rec)

    assert_zero_subject_overlap(out)
    return out


def assert_zero_subject_overlap(records: Sequence[FactRecord]) -> dict[str, int]:
    """Assert strict pairwise disjointness of subjects across POOL_FIT / POOL_VAL / POOL_TEST.

    Checks BOTH `subj_id` AND normalized `subj` strings. Raises AssertionError on any overlap.
    """
    split_ids: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    split_norms: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    counts: dict[str, int] = {s: 0 for s in VALID_SPLITS}

    for rec in records:
        if rec.split not in VALID_SPLITS:
            raise AssertionError(
                f"FactRecord {rec.fact_id!r} has invalid split {rec.split!r}; expected {VALID_SPLITS}"
            )
        split_ids[rec.split].add(str(rec.subj_id))
        split_norms[rec.split].add(normalize_text_nfkc(rec.subj))
        counts[rec.split] += 1

    split_list = list(VALID_SPLITS)
    for i in range(len(split_list)):
        for j in range(i + 1, len(split_list)):
            sa, sb = split_list[i], split_list[j]
            id_overlap = split_ids[sa] & split_ids[sb]
            if id_overlap:
                sample = sorted(id_overlap)[:5]
                raise AssertionError(
                    f"Subject ID overlap between {sa} and {sb}: {len(id_overlap)} shared IDs (e.g. {sample})"
                )
            norm_overlap = split_norms[sa] & split_norms[sb]
            if norm_overlap:
                sample = sorted(norm_overlap)[:5]
                raise AssertionError(
                    f"Normalized subject string overlap between {sa} and {sb}: "
                    f"{len(norm_overlap)} shared strings (e.g. {sample})"
                )

    return counts


def tag_answer_seen_in_fit(records: Sequence[FactRecord]) -> list[FactRecord]:
    """Tag every FactRecord for answer overlap with BOTH POOL_FIT answers AND POOL_FIT subjects.

    Sets:
      - `ans_seen_as_fit_ans`: True if any normalized answer/alias matches any POOL_FIT answer/alias.
      - `ans_seen_as_fit_subj`: True if any normalized answer/alias matches any POOL_FIT subject
        (catches inverse-relation leakage such as `France -> Paris` when `Paris` is a POOL_FIT subject!).
      - `ans_seen_in_fit_any`: `ans_seen_as_fit_ans or ans_seen_as_fit_subj` (strictest disjointness).
      - `ans_seen_in_fit`: alias for `ans_seen_in_fit_any` so `not rec.ans_seen_in_fit` is strictly unseen.
      - `ans_seen_in_fit_same_rel`: True if any normalized answer/alias matches a POOL_FIT answer in the same relation.
    """
    fit_answers_global: set[str] = set()
    fit_subjects_global: set[str] = set()
    fit_answers_by_rel: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        if rec.split != "POOL_FIT":
            continue
        ns = normalize_text_nfkc(rec.subj)
        if ns:
            fit_subjects_global.add(ns)
            fit_subjects_global.add(strip_leading_article(ns))
        for ans in rec.possible_answers:
            na = normalize_text_nfkc(ans)
            if not na:
                continue
            fit_answers_global.add(na)
            fit_answers_global.add(strip_leading_article(na))
            fit_answers_by_rel[rec.relation].add(na)
            fit_answers_by_rel[rec.relation].add(strip_leading_article(na))

    out: list[FactRecord] = []
    for rec in records:
        ans_keys: set[str] = set()
        for ans in rec.possible_answers:
            na = normalize_text_nfkc(ans)
            if na:
                ans_keys.add(na)
                ans_keys.add(strip_leading_article(na))
        seen_as_ans = bool(ans_keys & fit_answers_global)
        seen_as_subj = bool(ans_keys & fit_subjects_global)
        seen_any = seen_as_ans or seen_as_subj
        rec.ans_seen_as_fit_ans = seen_as_ans
        rec.ans_seen_as_fit_subj = seen_as_subj
        rec.ans_seen_in_fit_any = seen_any
        rec.ans_seen_in_fit = seen_any
        rec.ans_seen_in_fit_same_rel = bool(ans_keys & fit_answers_by_rel.get(rec.relation, set()))
        out.append(rec)
    return out


def compute_dataset_manifest_sha256(records: Sequence[FactRecord]) -> str:
    """Compute a deterministic SHA-256 manifest digest over the frozen dataset and splits."""
    hasher = hashlib.sha256()
    ordered = sorted(records, key=lambda r: (r.relation, r.fact_id, r.subj_id))
    for r in ordered:
        row = json.dumps(
            {
                "fact_id": r.fact_id,
                "subj_id": r.subj_id,
                "subj": r.subj,
                "relation": r.relation,
                "relation_type": r.relation_type,
                "obj": r.obj,
                "obj_id": r.obj_id,
                "possible_answers": r.possible_answers,
                "split": r.split,
                "ans_seen_as_fit_ans": r.ans_seen_as_fit_ans,
                "ans_seen_in_fit_any": r.ans_seen_in_fit_any,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        hasher.update(row.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def attach_manifest_sha256(records: Sequence[FactRecord]) -> str:
    """Compute and attach deterministic `manifest_sha256` onto every FactRecord in `records`."""
    digest = compute_dataset_manifest_sha256(records)
    for r in records:
        r.manifest_sha256 = digest
    return digest


# ---------------------------------------------------------------------------
# Cross-Tokenizer Exact Last-Subject-Token Locator & Prefix-Invariant Scoring
# ---------------------------------------------------------------------------


def _resolve_char_span(
    prompt: str,
    subject: str,
    char_span: tuple[int, int] | None,
) -> tuple[int, int]:
    """Resolve exact `[c0, c1)` subject span without ever falling back to naive `str.find`."""
    if not subject:
        raise SubjectAlignmentError("Subject string is empty")
    if prompt != prompt.rstrip():
        raise SubjectAlignmentError(f"Prompt has trailing whitespace: {prompt!r}")

    if char_span is not None:
        c0, c1 = int(char_span[0]), int(char_span[1])
        if c0 < 0 or c1 <= c0 or c1 > len(prompt):
            raise SubjectAlignmentError(
                f"Invalid char_span {(c0, c1)} for prompt of length {len(prompt)}"
            )
        if prompt[c0:c1] != subject:
            raise SubjectAlignmentError(
                f"char_span {(c0, c1)} slices {prompt[c0:c1]!r}, expected subject {subject!r}"
            )
        return c0, c1

    # Fallback ONLY when caller omitted char_span: strict unique word-boundary regex match
    # (NEVER naive str.find, which wrongly matches "Niger" inside "Nigeria").
    pattern = re.compile(rf"(?<!\w){re.escape(subject)}(?!\w)")
    matches = [(m.start(), m.end()) for m in pattern.finditer(prompt)]
    if len(matches) == 0:
        raise SubjectAlignmentError(
            f"Subject {subject!r} not found at word boundaries in prompt {prompt!r}; "
            f"pass explicit char_span from template substitution."
        )
    if len(matches) > 1:
        raise SubjectAlignmentError(
            f"Ambiguous subject {subject!r} appears {len(matches)} times in prompt {prompt!r}; "
            f"pass explicit char_span from template substitution."
        )
    return matches[0]


def _tokenize_with_optional_offsets(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool = True,
) -> tuple[list[int], list[tuple[int, int]] | None]:
    """Tokenize text, returning `(input_ids, offset_mapping_or_None)` across fast & slow tokenizers."""
    try:
        enc = tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
        ids = list(enc["input_ids"])
        raw_offsets = enc.get("offset_mapping", None)
        offsets = [(int(s), int(e)) for s, e in raw_offsets] if raw_offsets is not None else None
        return ids, offsets
    except (NotImplementedError, TypeError, ValueError):
        enc = tokenizer(text, add_special_tokens=add_special_tokens)
        ids = list(enc["input_ids"])
        return ids, None


def _reconstruct_slow_offsets(
    tokenizer: Any,
    prompt: str,
    input_ids: Sequence[int],
) -> list[tuple[int, int]] | None:
    """Best-effort monotonic character offset reconstruction for slow tokenizers."""
    if not hasattr(tokenizer, "decode"):
        return None
    offsets: list[tuple[int, int]] = []
    prev_decoded = ""
    cursor = 0
    for i in range(len(input_ids)):
        cur_decoded = tokenizer.decode(list(input_ids[: i + 1]), skip_special_tokens=True)
        if cur_decoded == prev_decoded:
            offsets.append((0, 0))
            continue
        if not cur_decoded.startswith(prev_decoded):
            return None
        piece = cur_decoded[len(prev_decoded) :]
        # Handle optional leading space inserted by some SentencePiece decoders.
        if cursor == 0 and piece.startswith(" ") and not prompt.startswith(" "):
            piece = piece[1:]
        if not piece:
            offsets.append((0, 0))
            prev_decoded = cur_decoded
            continue
        if prompt[cursor : cursor + len(piece)] == piece:
            offsets.append((cursor, cursor + len(piece)))
            cursor += len(piece)
        else:
            return None
        prev_decoded = cur_decoded
    return offsets if cursor == len(prompt) else None


def locate_subject_last_token(
    tokenizer: Any,
    prompt: str,
    subject: str,
    *,
    char_span: tuple[int, int] | None = None,
    add_special_tokens: bool = True,
) -> int:
    """Return the exact token index `p` covering the last character of `subject`.

    Enforces all cross-tokenizer safety invariants:
      1. `prompt == prompt.rstrip()` and exact `[c0, c1)` span (from template substitution
         when `char_span` is given; strict unique word-boundary match otherwise).
      2. Prefix-tokenization invariance:
           `p = len(tok(prompt[:c1]).input_ids) - 1`
           `tok(prompt).input_ids[:p + 1] == tok(prompt[:c1]).input_ids`
      3. BOS & position invariants:
           `p >= 1` (safe even on BOS-less Qwen2.5/Qwen3 where index 0 is a content token)
           `len(full_ids) > p + 1` (at least 1 token strictly after subject)
      4. Offset-mapping cross-check (via `return_offsets_mapping=True` when supported,
         falling back to incremental decode verification for slow tokenizers):
           exact unique non-empty span covering `c1 - 1` must equal `p`.

    Raises `SubjectAlignmentError` loudly on any violation so callers can cleanly drop
    problematic facts and log exact drop counts.
    """
    c0, c1 = _resolve_char_span(prompt, subject, char_span)
    last_char_idx = c1 - 1

    full_ids, offsets = _tokenize_with_optional_offsets(
        tokenizer, prompt, add_special_tokens=add_special_tokens
    )
    pref_ids, _ = _tokenize_with_optional_offsets(
        tokenizer, prompt[:c1], add_special_tokens=add_special_tokens
    )

    if len(pref_ids) == 0:
        raise SubjectAlignmentError(f"Empty tokenization for prefix {prompt[:c1]!r}")

    p = len(pref_ids) - 1

    # Invariant 1: Exact prefix-tokenization invariance.
    if len(full_ids) < p + 1 or full_ids[: p + 1] != pref_ids:
        raise SubjectAlignmentError(
            f"Prefix-tokenization mismatch at subject boundary c1={c1} for {subject!r} "
            f"in {prompt!r}: full[:p+1]={full_ids[: p + 1]} vs pref={pref_ids}"
        )

    # Invariant 2: BOS-less safety (p >= 1) and at least 1 token after subject.
    if p < 1:
        raise SubjectAlignmentError(
            f"Subject last token p={p} < 1 (violates BOS-less safety invariant) for {prompt!r}"
        )
    if len(full_ids) <= p + 1:
        raise SubjectAlignmentError(
            f"Insufficient suffix tokens after subject: len(ids)={len(full_ids)}, p={p} for {prompt!r}"
        )

    # Invariant 3: Cross-check character offset mapping (fast tokenizer or slow reconstruction).
    if offsets is None:
        offsets = _reconstruct_slow_offsets(tokenizer, prompt, full_ids)

    if offsets is not None:
        if len(offsets) != len(full_ids):
            raise SubjectAlignmentError(
                f"Offset mapping length {len(offsets)} != len(input_ids) {len(full_ids)}"
            )
        hits = [
            idx
            for idx, (s, e) in enumerate(offsets)
            if e > s and s <= last_char_idx < e
        ]
        if len(hits) != 1:
            raise SubjectAlignmentError(
                f"Offset mapping did not uniquely locate last_char_idx={last_char_idx} "
                f"for {subject!r} in {prompt!r}: hits={hits}, offsets={offsets}"
            )
        if hits[0] != p:
            raise SubjectAlignmentError(
                f"Offset mapping hit {hits[0]} != prefix-invariance index p={p} "
                f"for {subject!r} in {prompt!r}"
            )

    return p


def locate_subject_token_span(
    tokenizer: Any,
    prompt: str,
    subject: str,
    *,
    char_span: tuple[int, int] | None = None,
    add_special_tokens: bool = True,
) -> tuple[int, int]:
    """Return inclusive `(first_subj_tok_idx, last_subj_tok_idx)` covering `subject`."""
    c0, c1 = _resolve_char_span(prompt, subject, char_span)
    p_last = locate_subject_last_token(
        tokenizer,
        prompt,
        subject,
        char_span=(c0, c1),
        add_special_tokens=add_special_tokens,
    )
    full_ids, offsets = _tokenize_with_optional_offsets(
        tokenizer, prompt, add_special_tokens=add_special_tokens
    )
    if offsets is None:
        offsets = _reconstruct_slow_offsets(tokenizer, prompt, full_ids)
    if offsets is not None:
        first_hits = [idx for idx, (s, e) in enumerate(offsets) if e > s and s <= c0 < e]
        if len(first_hits) == 1 and first_hits[0] <= p_last:
            return first_hits[0], p_last
    # Fallback via prefix up to c0 (note leading space in BPE may merge with first token).
    pre_ids, _ = _tokenize_with_optional_offsets(
        tokenizer, prompt[:c0].rstrip(), add_special_tokens=add_special_tokens
    )
    p_first = min(len(pre_ids), p_last)
    return p_first, p_last


def compute_teacher_forced_answer_ids(
    tokenizer: Any,
    prompt: str,
    answer: str,
    *,
    add_special_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Compute `(prompt_ids, answer_ids)` via exact prompt+answer concatenation.

    NEVER tokenizes `" " + answer` standalone. Always asserts prefix invariance:
      `full_ids = tok(prompt + " " + answer).input_ids`
      `full_ids[:len(prompt_ids)] == prompt_ids`
      `answer_ids = full_ids[len(prompt_ids):]`
    """
    if prompt != prompt.rstrip():
        raise AnswerTokenizationError(f"Prompt has trailing whitespace: {prompt!r}")
    ans_clean = answer.strip()
    if not ans_clean:
        raise AnswerTokenizationError("Answer string is empty")

    p_ids = list(tokenizer(prompt, add_special_tokens=add_special_tokens)["input_ids"])
    full_ids = list(
        tokenizer(f"{prompt} {ans_clean}", add_special_tokens=add_special_tokens)["input_ids"]
    )
    if len(full_ids) <= len(p_ids) or full_ids[: len(p_ids)] != p_ids:
        raise AnswerTokenizationError(
            f"Answer prefix invariance failed for prompt={prompt!r}, answer={ans_clean!r}: "
            f"full[:len(p)]={full_ids[: len(p_ids)]} vs p_ids={p_ids}"
        )
    a_ids = full_ids[len(p_ids) :]
    if len(a_ids) == 0:
        raise AnswerTokenizationError(
            f"Answer {ans_clean!r} produced 0 continuation tokens after {prompt!r}"
        )
    return p_ids, a_ids


def adjust_positions_for_left_padding(
    positions: Sequence[int],
    seq_lengths: Sequence[int],
    max_len: int,
    attention_mask: torch.Tensor,
) -> list[int]:
    """Shift unpadded token positions for a left-padded batch and verify `attention_mask`."""
    if len(positions) != len(seq_lengths) or attention_mask.shape[0] != len(positions):
        raise ValueError("Batch size mismatch between positions, seq_lengths, and attention_mask")
    if attention_mask.shape[1] != max_len:
        raise ValueError(f"attention_mask width {attention_mask.shape[1]} != max_len {max_len}")

    shifted: list[int] = []
    for i, (p, slen) in enumerate(zip(positions, seq_lengths)):
        if p < 1 or p >= slen - 1:
            raise SubjectAlignmentError(
                f"Unpadded position p={p} out of valid bounds [1, {slen - 2}] for sample {i}"
            )
        pad_len = max_len - slen
        if pad_len < 0:
            raise ValueError(f"seq_len {slen} > max_len {max_len}")
        p_pad = p + pad_len
        # Verify left-padding layout strictly.
        if pad_len > 0 and int(attention_mask[i, :pad_len].sum().item()) != 0:
            raise ValueError(f"Sample {i} attention_mask does not have {pad_len} leading zeros")
        if int(attention_mask[i, p_pad].item()) != 1:
            raise SubjectAlignmentError(
                f"Shifted position p_pad={p_pad} points to masked token in sample {i}"
            )
        if int(attention_mask[i, p_pad + 1].item()) != 1:
            raise SubjectAlignmentError(
                f"Position after subject (p_pad+1={p_pad + 1}) is masked in sample {i}"
            )
        shifted.append(p_pad)
    return shifted


def filter_facts_for_tokenizers(
    facts: Sequence[FactRecord],
    tokenizers: Mapping[str, Any],
    *,
    templates: Sequence[str] = ("T0", "T1"),
    drop_surface_leakage: bool = True,
    check_answer_prefix_invariance: bool = True,
    add_special_tokens: bool = True,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Filter facts across one or more tokenizers, dropping misaligned/leaky facts cleanly.

    Returns `(kept_facts, drop_report)` with exact per-reason and per-tokenizer drop counts.
    """
    kept: list[FactRecord] = []
    dropped_counts: Counter[str] = Counter()
    dropped_examples: list[dict[str, str]] = []

    for fact in facts:
        drop_reason: str | None = None
        if drop_surface_leakage:
            for tk in templates:
                prompt, _ = fact.get_prompt_and_span(tk)
                if has_surface_leakage(prompt, fact.possible_answers, subject=fact.subj):
                    drop_reason = f"surface_leakage:{tk}"
                    break

        if drop_reason is None:
            for tok_name, tok in tokenizers.items():
                for tk in templates:
                    prompt, span = fact.get_prompt_and_span(tk)
                    try:
                        locate_subject_last_token(
                            tok,
                            prompt,
                            fact.subj,
                            char_span=span,
                            add_special_tokens=add_special_tokens,
                        )
                    except SubjectAlignmentError:
                        drop_reason = f"subject_alignment:{tok_name}:{tk}"
                        break
                    if check_answer_prefix_invariance:
                        try:
                            compute_teacher_forced_answer_ids(
                                tok,
                                prompt,
                                fact.obj,
                                add_special_tokens=add_special_tokens,
                            )
                        except AnswerTokenizationError:
                            drop_reason = f"answer_prefix_invariance:{tok_name}:{tk}"
                            break
                if drop_reason is not None:
                    break

        if drop_reason is None:
            kept.append(fact)
        else:
            dropped_counts[drop_reason] += 1
            if len(dropped_examples) < 20:
                dropped_examples.append(
                    {"fact_id": fact.fact_id, "subj": fact.subj, "obj": fact.obj, "reason": drop_reason}
                )

    report = {
        "input_count": len(facts),
        "kept_count": len(kept),
        "dropped_total": len(facts) - len(kept),
        "dropped_by_reason": dict(sorted(dropped_counts.items())),
        "dropped_examples": dropped_examples,
    }
    return kept, report


# ---------------------------------------------------------------------------
# Fair Cross-Tokenizer Answer Grader & 50-Way Candidate Ranking
# ---------------------------------------------------------------------------


_HORIZ_SPACE_RE = re.compile(r"[ \t]+")
_ACCEPT_BOUNDARY_CHARS = frozenset(".,;:!?\n\r()\"'“”‘’–—-/[]")


def _strip_leading_article_preserve_case(text: str) -> str:
    low = text.lower()
    for art in ("the ", "a ", "an "):
        if low.startswith(art) and len(text) > len(art):
            return text[len(art) :].lstrip(" \t")
    return text


def grade_multi_match(generated_text: str, possible_answers: Sequence[str]) -> bool:
    """Grade a decoded greedy continuation against `possible_answers`.

    Uses NFKC + case-insensitive alias matching while preserving casing and newlines in the
    continuation tail so multi-word proper-noun extensions NEVER falsely match their prefix:
      - Accepts end-of-string, punctuation/newline (`.`, `,`, `;`, `:`, `!`, `?`, `\\n`,
        `(`, `)`, `"`, `'`), OR horizontal whitespace followed by a lowercase continuation
        word (e.g. `" is"`, `" in"`, `" and"`, `" was"`).
      - Rejects horizontal whitespace followed by an uppercase word or digit (e.g.
        `"Mexico City"` or `"Georgia Tech"` MUST NOT match `"Mexico"` or `"Georgia"`, and
        `"Toy Story 2"` MUST NOT match `"Toy Story"`), as well as alphanumeric suffixes
        (`"Yorkshire"` MUST NOT match `"York"`).
    """
    raw_nfkc = unicodedata.normalize("NFKC", str(generated_text))
    raw_clean = _LEADING_PUNCT_RE.sub("", raw_nfkc)
    # Collapse horizontal spaces only — preserve '\n' and '\r' as sentence/line boundaries!
    raw_clean = _HORIZ_SPACE_RE.sub(" ", raw_clean).lstrip(" \t")
    if not raw_clean:
        return False

    gen_variants = [raw_clean]
    no_art = _strip_leading_article_preserve_case(raw_clean)
    if no_art != raw_clean:
        gen_variants.append(no_art)

    for ans in possible_answers:
        ans_clean = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", str(ans)).strip())
        if not ans_clean:
            continue
        ans_variants = [ans_clean]
        ans_no_art = _strip_leading_article_preserve_case(ans_clean)
        if ans_no_art != ans_clean:
            ans_variants.append(ans_no_art)

        for av in ans_variants:
            pat = re.compile(re.escape(av), flags=re.IGNORECASE)
            for gv in gen_variants:
                m = pat.match(gv)
                if m is None:
                    continue
                tail = gv[m.end() :]
                if tail == "":
                    return True
                ch0 = tail[0]
                if ch0 in _ACCEPT_BOUNDARY_CHARS:
                    return True
                if ch0 in (" ", "\t"):
                    rest = tail.lstrip(" \t")
                    if rest == "":
                        return True
                    r0 = rest[0]
                    if r0 in _ACCEPT_BOUNDARY_CHARS:
                        return True
                    # Accept lowercase continuation word (" is", " in", " and", " was").
                    # Reject uppercase proper-noun extension (" City", " Tech", " State", " Jr") or digit.
                    if r0.islower():
                        return True
                    continue
                # Any other alphanumeric or unexpected continuation character -> reject.
    return False


def grade_top1_match(
    tokenizer: Any,
    top1_token_id: int,
    prompt: str,
    possible_answers: Sequence[str],
    *,
    add_special_tokens: bool = True,
) -> bool:
    """Fair cross-tokenizer first-token check allowing optional leading space & case-insensitive form."""
    valid_ids: set[int] = set()
    valid_norm_full: set[str] = set()

    for ans in possible_answers:
        ans_clean = ans.strip()
        if not ans_clean:
            continue
        norm_ans = normalize_text_nfkc(ans_clean)
        if norm_ans:
            valid_norm_full.add(norm_ans)
        variants = {ans_clean, ans_clean.lower(), ans_clean.capitalize()}
        for v in variants:
            try:
                _, a_ids = compute_teacher_forced_answer_ids(
                    tokenizer, prompt, v, add_special_tokens=add_special_tokens
                )
                valid_ids.add(int(a_ids[0]))
            except AnswerTokenizationError:
                # Fallback when a particular case variant triggers a boundary merge.
                for prefix_sp in (" ", ""):
                    ids = tokenizer(f"{prefix_sp}{v}", add_special_tokens=False)["input_ids"]
                    if ids:
                        valid_ids.add(int(ids[0]))

    if int(top1_token_id) in valid_ids:
        return True

    if hasattr(tokenizer, "decode"):
        top1_str = tokenizer.decode([int(top1_token_id)], skip_special_tokens=True)
        norm_top1 = normalize_text_nfkc(top1_str)
        if norm_top1 and norm_top1 in valid_norm_full:
            return True

    return False


def build_candidate_pool_by_relation(records: Sequence[FactRecord]) -> dict[str, list[str]]:
    """Build a deterministic per-relation answer universe across the FULL dataset.

    Pass the returned dict as `candidate_pool_by_relation` to `grade_answer_batch()` so
    50-way within-relation candidate ranking NEVER depends on the size of a single batch.
    """
    per_rel_seen: dict[str, dict[str, str]] = defaultdict(dict)
    for rec in records:
        c = rec.obj.strip()
        nc = normalize_text_nfkc(c)
        if nc and nc not in per_rel_seen[rec.relation]:
            per_rel_seen[rec.relation][nc] = c
    return {
        rel: [per_rel_seen[rel][k] for k in sorted(per_rel_seen[rel].keys())]
        for rel in sorted(per_rel_seen.keys())
    }


def build_relation_candidate_pool(
    fact: FactRecord,
    relation_answers: Sequence[str],
    *,
    max_candidates: int = 50,
    seed_tag: str = "keygraft_v1|cand",
) -> list[str]:
    """Construct a deterministic <=50-way within-relation candidate list with gold at index 0.

    Excludes all aliases of `fact` from the distractor pool so no valid alias acts as a false
    distractor.
    """
    gold = fact.obj.strip()
    gold_norms = {normalize_text_nfkc(a) for a in fact.possible_answers if normalize_text_nfkc(a)}
    gold_norms |= {strip_leading_article(a) for a in gold_norms}

    unique_distractors: dict[str, str] = {}
    for cand in relation_answers:
        c = cand.strip()
        nc = normalize_text_nfkc(c)
        if not nc or nc in gold_norms or strip_leading_article(nc) in gold_norms:
            continue
        if nc not in unique_distractors:
            unique_distractors[nc] = c

    ordered = sorted(
        unique_distractors.values(),
        key=lambda c: hashlib.sha256(
            f"{seed_tag}|{fact.relation}|{fact.fact_id}|{c}".encode("utf-8")
        ).hexdigest(),
    )
    return [gold] + ordered[: max(0, max_candidates - 1)]


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output)}")


def _model_forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Call `model` cleanly whether it accepts `attention_mask` (HF) or only `input_ids` (synthetic)."""
    if attention_mask is not None:
        try:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            return _extract_logits(out)
        except TypeError:
            pass
    out = model(input_ids)
    return _extract_logits(out)


def _infer_device(model: nn.Module, device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@torch.no_grad()
def _score_teacher_forced_continuations_fp32(
    model: nn.Module,
    prompt_ids: list[int],
    answer_id_lists: Sequence[list[int]],
    *,
    device: torch.device,
    pad_token_id: int,
    batch_size: int = 32,
) -> list[tuple[float, float]]:
    """Compute `(sum_logp, mean_logp)` in strict fp32 for candidate continuations after `prompt_ids`.

    Groups equal-length sequences or uses explicit right-padding with exact indexing (safe for
    causal self-attention since right-padded positions never attend to earlier valid positions).
    """
    p_len = len(prompt_ids)
    results: list[tuple[float, float]] = [(float("-inf"), float("-inf"))] * len(answer_id_lists)
    if not answer_id_lists:
        return results

    # Group by answer length so micro-batches are equal-length (zero padding needed!).
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, a_ids in enumerate(answer_id_lists):
        by_len[len(a_ids)].append(idx)

    for a_len, indices in by_len.items():
        if a_len == 0:
            continue
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            seqs = [prompt_ids + answer_id_lists[i] for i in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device=device)
            logits = _model_forward_logits(model, inp)  # [B, p_len + a_len, V]
            # Logit at position t predicts token t+1; answer tokens live at [p_len .. p_len+a_len-1]
            # so they are predicted from logit indices [p_len-1 .. p_len+a_len-2].
            pred_logits = logits[:, p_len - 1 : p_len + a_len - 1, :].float()
            log_probs = F.log_softmax(pred_logits, dim=-1)
            targets = inp[:, p_len : p_len + a_len]
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, a_len]
            sums = tok_lp.sum(dim=-1).cpu().tolist()
            for bi, orig_idx in enumerate(chunk):
                s_val = float(sums[bi])
                results[orig_idx] = (s_val, s_val / float(a_len))
    return results


@torch.no_grad()
def _greedy_generate_equal_len_batch(
    model: nn.Module,
    prompt_id_lists: Sequence[list[int]],
    *,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], list[list[int]]]:
    """Exact greedy decoding on an equal-length batch (zero padding shift risk).

    Returns `(first_token_ids, generated_token_id_lists)`.
    """
    b = len(prompt_id_lists)
    if b == 0:
        return [], []
    lengths = {len(ids) for ids in prompt_id_lists}
    if len(lengths) != 1:
        raise ValueError(f"Expected equal-length batch for greedy decode, got lengths {lengths}")

    cur = torch.tensor(prompt_id_lists, dtype=torch.long, device=device)
    gen_cols: list[torch.Tensor] = []
    first_ids: list[int] = []

    for step in range(max_new_tokens):
        logits = _model_forward_logits(model, cur)
        next_logits = logits[:, -1, :].float()
        next_tok = torch.argmax(next_logits, dim=-1)  # [B]
        if step == 0:
            first_ids = [int(x) for x in next_tok.cpu().tolist()]
        gen_cols.append(next_tok)
        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)

    gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()  # [B, max_new_tokens]
    return first_ids, [[int(t) for t in row] for row in gen_mat]


@torch.no_grad()
def grade_answer_batch(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    *,
    template: str = "T0",
    max_new_tokens: int = 8,
    batch_size: int = 16,
    device: str | torch.device | None = None,
    candidate_pool_by_relation: Mapping[str, Sequence[str]] | None = None,
    candidate_pools: Mapping[str, Sequence[str]] | None = None,
    compute_cand_rank: bool | None = None,
    compute_candidates: bool = True,
    allow_small_pool: bool = False,
    max_candidates: int = 50,
    prompt_overrides: Mapping[str, str] | None = None,
    add_special_tokens: bool = True,
) -> list[GradeResult]:
    """Fair cross-tokenizer batch grader computing Acc_top1, Acc_multi, logp_target, and 50-way rank.

    Uses equal-length bucketing for greedy generation (`max_new_tokens=8` default per SPEC §2.3)
    and teacher-forced scoring so token positions never suffer silent padding shifts across BOS
    and BOS-less models. All logit / log-softmax computations are strictly `fp32`.

    For 50-way candidate ranking, pass `candidate_pool_by_relation` built across the FULL dataset
    (via `build_candidate_pool_by_relation(all_records)`). Raises `ValueError` if any fact has
    `cand_total < 5` when ranking is enabled unless `allow_small_pool=True` for tiny unit tests.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    do_cand_rank = compute_candidates if compute_cand_rank is None else bool(compute_cand_rank)
    dev = _infer_device(model, device)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    # Prepare prompts, prompt_ids, and canonical answer_ids (strict prefix invariance).
    prompts: list[str] = []
    prompt_id_lists: list[list[int]] = []
    gold_ans_id_lists: list[list[int]] = []
    for fact in facts:
        if prompt_overrides is not None and fact.fact_id in prompt_overrides:
            prompt = prompt_overrides[fact.fact_id]
        else:
            prompt, _ = fact.get_prompt_and_span(template)
        p_ids, a_ids = compute_teacher_forced_answer_ids(
            tokenizer, prompt, fact.obj, add_special_tokens=add_special_tokens
        )
        prompts.append(prompt)
        prompt_id_lists.append(p_ids)
        gold_ans_id_lists.append(a_ids)

    # 1. Greedy decode (equal-length micro-batches -> zero padding shift).
    top1_ids: list[int] = [0] * len(facts)
    gen_id_lists: list[list[int]] = [[] for _ in facts]
    by_prompt_len: dict[int, list[int]] = defaultdict(list)
    for idx, p_ids in enumerate(prompt_id_lists):
        by_prompt_len[len(p_ids)].append(idx)

    for _, indices in by_prompt_len.items():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            f_ids, g_lists = _greedy_generate_equal_len_batch(
                model,
                [prompt_id_lists[i] for i in chunk],
                max_new_tokens=max_new_tokens,
                device=dev,
            )
            for bi, orig_idx in enumerate(chunk):
                top1_ids[orig_idx] = f_ids[bi]
                gen_id_lists[orig_idx] = g_lists[bi]

    # Resolve within-relation answer universe: prefer explicit full-dataset candidate_pool_by_relation!
    rel_answers_universe: dict[str, list[str]] = defaultdict(list)
    if do_cand_rank:
        if candidate_pool_by_relation is not None:
            for rel, ans_list in candidate_pool_by_relation.items():
                rel_answers_universe[rel] = list(ans_list)
        elif candidate_pools is None:
            for f in facts:
                rel_answers_universe[f.relation].append(f.obj)

    # 2. Teacher-forced gold logp + optional 50-way within-relation candidate ranking.
    results: list[GradeResult] = []
    for idx, fact in enumerate(facts):
        prompt = prompts[idx]
        p_ids = prompt_id_lists[idx]
        gold_a_ids = gold_ans_id_lists[idx]

        # Build candidate list (always starts with canonical gold at index 0).
        if do_cand_rank:
            if candidate_pools is not None and fact.fact_id in candidate_pools:
                raw_cands = list(candidate_pools[fact.fact_id])
                if not raw_cands or normalize_text_nfkc(raw_cands[0]) != normalize_text_nfkc(fact.obj):
                    cands = [fact.obj] + [
                        c for c in raw_cands if normalize_text_nfkc(c) != normalize_text_nfkc(fact.obj)
                    ]
                else:
                    cands = raw_cands
                cands = cands[:max_candidates]
            else:
                cands = build_relation_candidate_pool(
                    fact,
                    rel_answers_universe.get(fact.relation, [fact.obj]),
                    max_candidates=max_candidates,
                )

            valid_cands: list[str] = [fact.obj]
            valid_cand_a_ids: list[list[int]] = [gold_a_ids]
            for c in cands[1:]:
                try:
                    _, ca_ids = compute_teacher_forced_answer_ids(
                        tokenizer, prompt, c, add_special_tokens=add_special_tokens
                    )
                    valid_cands.append(c)
                    valid_cand_a_ids.append(ca_ids)
                except AnswerTokenizationError:
                    # Skip malformed distractor cleanly without corrupting gold scoring.
                    continue

            min_cands = 2 if candidate_pool_by_relation is not None else 5
            if len(valid_cands) < min_cands and not allow_small_pool:
                raise ValueError(
                    f"Within-relation candidate pool for fact_id={fact.fact_id!r} "
                    f"(relation={fact.relation!r}) has only {len(valid_cands)} < {min_cands} valid candidates. "
                    f"Pass `candidate_pool_by_relation=build_candidate_pool_by_relation(full_dataset)` "
                    f"or set `allow_small_pool=True` for tiny unit tests."
                )

            scored = _score_teacher_forced_continuations_fp32(
                model,
                p_ids,
                valid_cand_a_ids,
                device=dev,
                pad_token_id=pad_id,
                batch_size=max(batch_size, 32),
            )
            gold_sum, gold_norm = scored[0]

            # 1-indexed rank by length-normalized log-prob (primary) and summed log-prob.
            rank_norm = 1 + sum(1 for s_sum, s_norm in scored[1:] if s_norm > gold_norm)
            rank_sum = 1 + sum(1 for s_sum, s_norm in scored[1:] if s_sum > gold_sum)
            best_i = max(range(len(scored)), key=lambda j: scored[j][1])
            cand_top1 = valid_cands[best_i]
            if len(scored) > 1:
                best_other_norm = max(s_norm for _, s_norm in scored[1:])
                margin_norm = gold_norm - best_other_norm
            else:
                margin_norm = 0.0
            cand_total = len(valid_cands)
            cand_rank_is_1 = rank_norm == 1
            cand_rank_gt_5 = rank_norm > 5
        else:
            scored = _score_teacher_forced_continuations_fp32(
                model,
                p_ids,
                [gold_a_ids],
                device=dev,
                pad_token_id=pad_id,
                batch_size=1,
            )
            gold_sum, gold_norm = scored[0]
            rank_norm = None
            rank_sum = None
            cand_total = 0
            cand_rank_is_1 = None
            cand_rank_gt_5 = None
            cand_top1 = None
            margin_norm = None

        top1_id = top1_ids[idx]
        gen_ids = gen_id_lists[idx]
        top1_str = (
            tokenizer.decode([top1_id], skip_special_tokens=True)
            if hasattr(tokenizer, "decode")
            else str(top1_id)
        )
        gen_text = (
            tokenizer.decode(gen_ids, skip_special_tokens=True)
            if hasattr(tokenizer, "decode")
            else " ".join(str(t) for t in gen_ids)
        )

        acc_top1 = grade_top1_match(
            tokenizer,
            top1_id,
            prompt,
            fact.possible_answers,
            add_special_tokens=add_special_tokens,
        )
        acc_multi = grade_multi_match(gen_text, fact.possible_answers)

        results.append(
            GradeResult(
                fact_id=fact.fact_id,
                relation=fact.relation,
                relation_type=fact.relation_type,
                template=template,
                prompt=prompt,
                subject=fact.subj,
                gold_obj=fact.obj,
                possible_answers=list(fact.possible_answers),
                acc_top1=acc_top1,
                acc_multi=acc_multi,
                top1_token_id=top1_id,
                top1_token_str=top1_str,
                generated_text=gen_text,
                generated_token_ids=gen_ids,
                logp_target=gold_sum,
                logp_target_norm=gold_norm,
                n_target_tokens=len(gold_a_ids),
                cand_rank=rank_norm,
                cand_rank_sum=rank_sum,
                cand_total=cand_total,
                cand_rank_is_1=cand_rank_is_1,
                cand_rank_gt_5=cand_rank_gt_5,
                cand_top1_answer=cand_top1,
                cand_gold_logp_norm=gold_norm if do_cand_rank else None,
                cand_gold_logp_sum=gold_sum if do_cand_rank else None,
                cand_margin_norm=margin_norm,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Dark-Memory, Truly-Absent, & Falsifier Stratum Classifier + Majority Baseline
# ---------------------------------------------------------------------------


def classify_fact_stratum(
    *,
    fact_id: str,
    donor_pass_t0: bool,
    donor_pass_t1: bool,
    recip_pass_t0: bool,
    recip_pass_icl: bool,
    recip_pass_t1: bool,
    recip_pass_t2: bool,
    recip_pass_t3: bool,
    recip_cand_rank: int | None,
) -> StratumResult:
    """Classify a `POOL_TEST` fact into KEYGRAFT's pre-registered strata.

    Strata:
      - `TEST_BOTH_KNOWN`: both donor and recipient pass direct `T0`.
      - `TEST_DARK_MEM`: donor passes `T0` & `T1`, recipient fails `T0`, but recipient
        passes >= 1 of the 3 dark-memory checks (3-shot ICL, any of `T1`/`T2`/`T3`, or
        50-way within-relation candidate rank == 1).
      - `TEST_TRULY_ABSENT`: donor passes `T0` & `T1`, recipient FAILS ALL 4 checks
        (direct `T0`, 3-shot ICL, all 3 paraphrases `T1`/`T2`/`T3`, and `cand_rank != 1`).
        Flags `high_purity_rank_gt_5 = (recip_cand_rank > 5)`.
      - `TEST_NEITHER_KNOWN`: falsifier stratum — neither donor nor recipient recalls `T0`
        (also logs `strict_neither_absent` when donor also fails `T1` and recipient fails all 4).
      - `RECIP_ONLY` / `DONOR_UNSTABLE`: auxiliary non-target outcomes.
    """
    if donor_pass_t0 and recip_pass_t0:
        return StratumResult(
            fact_id=fact_id,
            stratum="TEST_BOTH_KNOWN",
            high_purity_rank_gt_5=False,
            dark_triggers=[],
            strict_neither_absent=False,
            recip_cand_rank=recip_cand_rank,
        )

    if donor_pass_t0 and donor_pass_t1 and not recip_pass_t0:
        if recip_cand_rank is None or recip_cand_rank < 1:
            raise ValueError(
                f"recip_cand_rank must be an int >= 1 to classify dark-memory vs truly-absent "
                f"for fact_id={fact_id!r}, got {recip_cand_rank!r}"
            )
        triggers: list[str] = []
        if recip_pass_icl:
            triggers.append("icl_3shot")
        if recip_pass_t1:
            triggers.append("paraphrase_T1")
        if recip_pass_t2:
            triggers.append("paraphrase_T2")
        if recip_pass_t3:
            triggers.append("paraphrase_T3")
        if recip_cand_rank == 1:
            triggers.append("cand_rank_1")

        if triggers:
            return StratumResult(
                fact_id=fact_id,
                stratum="TEST_DARK_MEM",
                high_purity_rank_gt_5=False,
                dark_triggers=triggers,
                strict_neither_absent=False,
                recip_cand_rank=recip_cand_rank,
            )
        return StratumResult(
            fact_id=fact_id,
            stratum="TEST_TRULY_ABSENT",
            high_purity_rank_gt_5=bool(recip_cand_rank > 5),
            dark_triggers=[],
            strict_neither_absent=False,
            recip_cand_rank=recip_cand_rank,
        )

    if not donor_pass_t0 and not recip_pass_t0:
        strict_absent = (
            (not donor_pass_t1)
            and (not recip_pass_icl)
            and (not recip_pass_t1)
            and (not recip_pass_t2)
            and (not recip_pass_t3)
            and (recip_cand_rank is not None and recip_cand_rank != 1)
        )
        return StratumResult(
            fact_id=fact_id,
            stratum="TEST_NEITHER_KNOWN",
            high_purity_rank_gt_5=bool(recip_cand_rank is not None and recip_cand_rank > 5),
            dark_triggers=[],
            strict_neither_absent=strict_absent,
            recip_cand_rank=recip_cand_rank,
        )

    if not donor_pass_t0 and recip_pass_t0:
        return StratumResult(
            fact_id=fact_id,
            stratum="RECIP_ONLY",
            high_purity_rank_gt_5=False,
            dark_triggers=[],
            strict_neither_absent=False,
            recip_cand_rank=recip_cand_rank,
        )

    return StratumResult(
        fact_id=fact_id,
        stratum="DONOR_UNSTABLE",
        high_purity_rank_gt_5=False,
        dark_triggers=[],
        strict_neither_absent=False,
        recip_cand_rank=recip_cand_rank,
    )


def compute_majority_answer_baseline(
    fit_facts: Sequence[FactRecord],
    eval_facts: Sequence[FactRecord],
) -> dict[str, Any]:
    """Compute the per-relation majority-answer baseline fit strictly on `POOL_FIT`.

    Catches relation-prior / constant-answer collapse in Phase 1 and Phase 2 arms.
    """
    for f in fit_facts:
        if f.split != "POOL_FIT":
            raise ValueError(
                f"Majority baseline must fit strictly on POOL_FIT; got split={f.split!r} "
                f"for fact_id={f.fact_id!r}"
            )

    counts_by_rel: dict[str, Counter[str]] = defaultdict(Counter)
    canon_surface: dict[tuple[str, str], str] = {}
    for f in fit_facts:
        norm_obj = normalize_text_nfkc(f.obj)
        if not norm_obj:
            continue
        counts_by_rel[f.relation][norm_obj] += 1
        canon_surface.setdefault((f.relation, norm_obj), f.obj)

    majority_by_rel: dict[str, str] = {}
    for rel, ctr in counts_by_rel.items():
        # Deterministic tie-break: highest count, then lexicographical normalized key.
        best_norm = sorted(ctr.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        majority_by_rel[rel] = canon_surface[(rel, best_norm)]

    per_rel_hits: Counter[str] = Counter()
    per_rel_total: Counter[str] = Counter()
    total_hits = 0
    for f in eval_facts:
        per_rel_total[f.relation] += 1
        pred = majority_by_rel.get(f.relation, "")
        hit = bool(pred) and grade_multi_match(pred, f.possible_answers)
        if hit:
            per_rel_hits[f.relation] += 1
            total_hits += 1

    per_relation = {
        rel: {
            "majority_answer": majority_by_rel.get(rel, ""),
            "n_eval": per_rel_total[rel],
            "n_correct": per_rel_hits[rel],
            "acc": (per_rel_hits[rel] / per_rel_total[rel]) if per_rel_total[rel] > 0 else 0.0,
        }
        for rel in sorted(per_rel_total.keys())
    }
    return {
        "n_eval": len(eval_facts),
        "n_correct": total_hits,
        "overall_acc": (total_hits / len(eval_facts)) if eval_facts else 0.0,
        "per_relation": per_relation,
    }


# ---------------------------------------------------------------------------
# Dataset Loaders: PopQA-16-Cloze, Optional Hernandez-LRE, Offline Synthetic
# ---------------------------------------------------------------------------


def _build_fact_record(
    *,
    fact_id: str,
    subj_id: str,
    subj: str,
    relation: str,
    obj: str,
    obj_id: str,
    possible_answers: Sequence[str],
    s_pop: float | None = None,
    o_pop: float | None = None,
    source: str = "popqa",
) -> FactRecord:
    prompts: dict[str, str] = {}
    spans: dict[str, tuple[int, int]] = {}
    for tk in TEMPLATE_KEYS:
        pi = render_template(relation, subj, tk)
        prompts[tk] = pi.prompt
        spans[tk] = pi.char_span
    return FactRecord(
        fact_id=str(fact_id),
        subj_id=str(subj_id),
        subj=subj.strip(),
        relation=relation,
        relation_type=RELATION_TO_TYPE[relation],
        obj=obj.strip(),
        obj_id=str(obj_id),
        possible_answers=_dedupe_answers(obj, possible_answers),
        prompts=prompts,
        subject_spans=spans,
        s_pop=s_pop,
        o_pop=o_pop,
        source=source,
    )


def load_popqa_16_cloze(
    *,
    split_name: str = "test",
    max_per_relation: int | None = None,
    drop_surface_leakage: bool = True,
    cache_dir: str | None = None,
) -> list[FactRecord]:
    """Load `akariasai/PopQA` via HF `datasets`, build 16-relation cloze templates & splits.

    Enforces:
      - Exact 16-relation taxonomy (`TYPE_I_RELATIONS` + `TYPE_II_RELATIONS`),
      - Exact `[c0, c1)` subject spans from template substitution,
      - Optional surface-leakage exclusion (on by default),
      - Deterministic `SHA256("keygraft_v1|" + str(subj_id))` 40/15/45 split,
      - `assert_zero_subject_overlap()` + `tag_answer_seen_in_fit()`.
    """
    from datasets import load_dataset  # lazy import so CPU dryrun doesn't require network/datasets

    ds = load_dataset("akariasai/PopQA", split=split_name, cache_dir=cache_dir)
    records_by_rel: dict[str, list[FactRecord]] = defaultdict(list)

    for row in ds:
        rel = str(row.get("prop", "")).strip()
        if rel not in RELATION_TO_TYPE:
            continue
        subj = str(row.get("subj", "")).strip()
        obj = str(row.get("obj", "")).strip()
        if not subj or not obj:
            continue

        subj_id = str(row.get("subj_id", "")).strip() or f"subj_{normalize_text_nfkc(subj)}"
        obj_id = str(row.get("obj_id", "")).strip() or f"obj_{normalize_text_nfkc(obj)}"
        fact_id = f"popqa_{row.get('id', f'{rel}_{subj_id}')}"
        poss = _parse_possible_answers(row.get("possible_answers"), obj)
        if not poss:
            continue

        rec = _build_fact_record(
            fact_id=fact_id,
            subj_id=subj_id,
            subj=subj,
            relation=rel,
            obj=obj,
            obj_id=obj_id,
            possible_answers=poss,
            s_pop=float(row["s_pop"]) if row.get("s_pop") is not None else None,
            o_pop=float(row["o_pop"]) if row.get("o_pop") is not None else None,
            source="popqa",
        )
        if drop_surface_leakage and any(
            has_surface_leakage(rec.prompts[tk], rec.possible_answers, subject=rec.subj)
            for tk in TEMPLATE_KEYS
        ):
            continue
        records_by_rel[rel].append(rec)

    records: list[FactRecord] = []
    for rel in ALL_RELATIONS:
        rel_recs = sorted(records_by_rel.get(rel, []), key=lambda r: r.fact_id)
        if max_per_relation is not None:
            rel_recs = rel_recs[:max_per_relation]
        records.extend(rel_recs)

    assign_subject_splits(records)
    tag_answer_seen_in_fit(records)
    attach_manifest_sha256(records)
    return records


# Mapping from common Hernandez et al. LRE relation names to KEYGRAFT's 16-relation taxonomy.
_LRE_RELATION_MAP: dict[str, str] = {
    "country_capital_city": "capital",
    "city_in_country": "country",
    "person_occupation": "occupation",
    "person_plays_pro_sport": "sport",
    "person_father": "father",
    "person_mother": "mother",
    "object_superclass": "genre",
    "work_author": "author",
    "film_director": "director",
    "music_composer": "composer",
}


def load_hernandez_lre(
    data_dir_or_files: str | Path | Sequence[str | Path],
    *,
    relation_map: Mapping[str, str] | None = None,
    drop_surface_leakage: bool = True,
) -> list[FactRecord]:
    """Optional loader for Hernandez et al. LRE JSON relation files."""
    rmap = dict(_LRE_RELATION_MAP)
    if relation_map is not None:
        rmap.update(relation_map)

    if isinstance(data_dir_or_files, (str, Path)):
        p = Path(data_dir_or_files)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    else:
        files = [Path(x) for x in data_dir_or_files]

    records: list[FactRecord] = []
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        lre_name = str(payload.get("name", fpath.stem))
        rel = rmap.get(lre_name, lre_name)
        if rel not in RELATION_TO_TYPE:
            continue
        for idx, sample in enumerate(payload.get("samples", [])):
            subj = str(sample.get("subject", "")).strip()
            obj = str(sample.get("object", "")).strip()
            if not subj or not obj:
                continue
            subj_norm = normalize_text_nfkc(subj)
            subj_id = f"lre_{hashlib.sha256(subj_norm.encode('utf-8')).hexdigest()[:12]}"
            obj_id = f"lre_obj_{hashlib.sha256(normalize_text_nfkc(obj).encode('utf-8')).hexdigest()[:12]}"
            rec = _build_fact_record(
                fact_id=f"lre_{rel}_{idx}_{subj_id}",
                subj_id=subj_id,
                subj=subj,
                relation=rel,
                obj=obj,
                obj_id=obj_id,
                possible_answers=[obj],
                source="hernandez_lre",
            )
            if drop_surface_leakage and any(
                has_surface_leakage(rec.prompts[tk], rec.possible_answers, subject=rec.subj)
                for tk in TEMPLATE_KEYS
            ):
                continue
            records.append(rec)

    if records:
        assign_subject_splits(records)
        tag_answer_seen_in_fit(records)
        attach_manifest_sha256(records)
    return records


def make_synthetic_popqa_fixture(*, n_per_relation: int = 20) -> list[FactRecord]:
    """Build a zero-download deterministic offline mini-fixture covering all 16 relations.

    Includes multi-word subjects with internal spaces and distinct aliases so CPU `dryrun.py`
    exercises splits, alignment, 3-shot ICL, 50-way candidate pools, and grading end-to-end.
    """
    if n_per_relation < 8:
        raise ValueError(f"n_per_relation must be >= 8 for all splits + 3-shot ICL, got {n_per_relation}")

    subj_prefixes = ("New", "Old", "Saint", "Port", "Mount", "Lake", "North", "South", "East", "West")
    obj_bank = (
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
        "Epsilon",
        "Zeta",
        "Theta",
        "Kappa",
        "Lambda",
        "Sigma",
        "Omega",
        "Orion",
        "Vega",
        "Lyra",
        "Cygnus",
        "Draco",
        "Taurus",
        "Aries",
        "Cetus",
        "Hydra",
    )

    records: list[FactRecord] = []
    for r_idx, rel in enumerate(ALL_RELATIONS):
        rel_slug = rel.replace(" ", "_")
        for i in range(n_per_relation):
            pre = subj_prefixes[i % len(subj_prefixes)]
            # Distinct multi-word subject strings across every relation and item.
            subj = f"{pre} EntityR{r_idx}N{i}"
            # Mix shared and unique answers across facts so both ans_seen_in_fit and ans_unseen_in_fit occur.
            if i < n_per_relation // 2:
                obj = f"{obj_bank[i % 4]} Val{r_idx}"
            else:
                obj = f"{obj_bank[i % len(obj_bank)]} UniqR{r_idx}N{i}"
            alias = f"{obj} Alt"
            subj_id = f"Q{r_idx:02d}{i:04d}"
            obj_id = f"O{r_idx:02d}{i:04d}"
            rec = _build_fact_record(
                fact_id=f"syn_{rel_slug}_{i:03d}",
                subj_id=subj_id,
                subj=subj,
                relation=rel,
                obj=obj,
                obj_id=obj_id,
                possible_answers=[obj, alias],
                s_pop=float(1000 - 10 * i),
                o_pop=float(500 - 5 * i),
                source="synthetic_popqa",
            )
            records.append(rec)

    assign_subject_splits(records)
    tag_answer_seen_in_fit(records)
    attach_manifest_sha256(records)
    return records


def summarize_dataset(records: Sequence[FactRecord]) -> dict[str, Any]:
    """Return compact deterministic counts, answer-seen subgroups, and manifest SHA-256."""
    by_split = Counter(r.split for r in records)
    by_type = Counter(r.relation_type for r in records)
    by_rel = Counter(r.relation for r in records)
    test_recs = [r for r in records if r.split == "POOL_TEST"]
    ans_seen_as_ans = sum(1 for r in test_recs if r.ans_seen_as_fit_ans)
    ans_seen_any = sum(1 for r in test_recs if r.ans_seen_in_fit_any)
    manifest = compute_dataset_manifest_sha256(records)
    return {
        "total": len(records),
        "manifest_sha256": manifest,
        "by_split": dict(sorted(by_split.items())),
        "by_relation_type": dict(sorted(by_type.items())),
        "by_relation": dict(sorted(by_rel.items())),
        "test_ans_seen_as_fit_ans": ans_seen_as_ans,
        "test_ans_seen_in_fit_any": ans_seen_any,
        "test_ans_unseen_in_fit": len(test_recs) - ans_seen_any,
        "test_ans_seen_in_fit": ans_seen_any,
    }
