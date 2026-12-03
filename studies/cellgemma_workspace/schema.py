"""Frozen schema contracts and strict JSONL utilities for CellGemma Forced Workspace (`CW1`).

Every artifact emitted by Stage-0..3 runners adheres to these dataclasses so `report_cw.py`
and downstream audits read disk JSON without ad-hoc key guessing. Enforces `allow_nan=False`
so non-standard `NaN`/`Infinity` values fail loudly instead of corrupting saved JSON.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import pathlib
import tempfile
from typing import Any, Iterable

SCHEMA_VERSION = "cw1_v1.1"


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: str | pathlib.Path, text: str) -> pathlib.Path:
    """Atomically write UTF-8 text via temp file + `os.replace`."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return p


def atomic_write_json(path: str | pathlib.Path, payload: Any) -> pathlib.Path:
    if dataclasses.is_dataclass(payload):
        payload = dataclasses.asdict(payload)
    return atomic_write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
    )


def read_jsonl_strict(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Read JSONL strictly splitting on '\\n' (never `.splitlines()` — preserves U+2028/U+2029)."""
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for line in raw.split("\n"):
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl_strict(path: str | pathlib.Path, rows: Iterable[Any]) -> pathlib.Path:
    lines: list[str] = []
    for row in rows:
        obj = dataclasses.asdict(row) if dataclasses.is_dataclass(row) else row
        lines.append(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    return atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


@dataclasses.dataclass(frozen=True)
class GateResult:
    gate_id: str
    status: str  # "PASS" | "FAIL" | "VOID"
    metric_name: str
    measured: float
    lower_bound: float | None
    upper_bound: float | None
    detail: str


@dataclasses.dataclass(frozen=True)
class EulerVerificationRecord:
    ple_mode: str
    attn_mode: str
    dtype: str
    y_val: float
    residual_euler: float
    ple_euler: float
    total_euler: float
    abs_err: float
    rel_err: float
    fwd_max_diff: float
    ple_relevance_share_l1: float
    tol: float
    fwd_tol: float
    passed: bool


@dataclasses.dataclass(frozen=True)
class KVBoundaryLayerRecord:
    layer_idx: int
    layer_type: str
    is_kv_shared: bool
    cross_pos_jac_frob: float
    same_pos_jac_frob: float
    v_write_cross_pos_frob: float = 0.0


@dataclasses.dataclass(frozen=True)
class ShortcutCounterfactualRow:
    drug_name: str
    swapped_name: str
    dataset: str
    smiles: str
    top_k: int
    jaccard_smiles_only_vs_both: float
    jaccard_swapped_name_vs_both: float
    jaccard_neutral_id_vs_both: float
    jaccard_name_only_vs_both: float
    deg_flip_rate_swapped_name: float
    name_to_smiles_relp_ratio_value_only: float
    name_to_smiles_relp_ratio_full_line: float
    ple_relevance_share_l1: float
    top5_up_both: list[str]
    top5_up_smiles_only: list[str]
    top5_up_swapped_name: list[str]


@dataclasses.dataclass(frozen=True)
class ReadoutComparisonRecord:
    n_prompts: int
    sign_slot_top_tokens: list[dict[str, Any]]
    two_branch_l41_mean_spearman: float
    two_branch_l41_recall_at_50: float
    multilayer_global_mean_spearman: float
    multilayer_global_recall_at_50: float
    unconditioned_bare_target_recall_at_50: float
    two_branch_latency_ms: float
    stage1_autoregressive_latency_ms: float


@dataclasses.dataclass(frozen=True)
class Stage0Summary:
    schema_version: str
    created_utc: str
    model_id: str
    is_synthetic: bool
    device: str
    dtype: str
    num_layers: int
    num_global_layers: int
    kv_shared_start: int
    sliding_window: int
    prompt_token_len: int
    n_gene_vocab_tokens: int
    euler_ple_half_rule: EulerVerificationRecord
    euler_stock_relp_no_ple: EulerVerificationRecord
    kv_boundary_layers: list[KVBoundaryLayerRecord]
    global_funnel_metrics: dict[str, float]
    kv_shared_max_cross_pos_frob: float
    shortcut_summary: dict[str, float]
    readout_comparison: ReadoutComparisonRecord
    gates: list[GateResult]
    overall_verdict: str  # "PASS" | "FAIL" | "VOID"


@dataclasses.dataclass(frozen=True)
class CompoundDomainEntry:
    name: str
    category: str  # "parse_pbmc_in_domain" | "small_molecule_in_domain" | "zeroshot_smiles_candidate" | "ood_peptide_abstain" | "unclassified_other"
    datasets: list[str]
    smiles: str | None
    n_logged_doses: int
    latest_at: str | None
    rationale: str


@dataclasses.dataclass(frozen=True)
class PersonalProfileManifest:
    schema_version: str
    generated_utc: str
    fitness_repo_path: str
    immune_variants: list[dict[str, str]]
    latest_key_labs: dict[str, dict[str, Any]]
    mode_a_parse_ligands: dict[str, str]
    mode_b_in_domain_compounds: list[CompoundDomainEntry]
    mode_b_zeroshot_smiles: list[CompoundDomainEntry]
    mode_b_ood_abstentions: list[CompoundDomainEntry]
    unclassified_logged_compounds: list[CompoundDomainEntry]


__all__ = [
    "SCHEMA_VERSION",
    "CompoundDomainEntry",
    "EulerVerificationRecord",
    "GateResult",
    "KVBoundaryLayerRecord",
    "PersonalProfileManifest",
    "ReadoutComparisonRecord",
    "ShortcutCounterfactualRow",
    "Stage0Summary",
    "atomic_write_json",
    "atomic_write_text",
    "read_jsonl_strict",
    "utc_iso",
    "write_jsonl_strict",
]
