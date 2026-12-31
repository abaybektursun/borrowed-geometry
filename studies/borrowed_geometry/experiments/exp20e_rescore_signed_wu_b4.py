#!/usr/bin/env python3
"""Exp 20E — Cold-Metal Signed Wu et al. (`arXiv:2608.06564`) `B4` Decision-Margin Rescore.

Fast, exact WikiText-2 forward-only rescorer across all 263 saved zero-repair / quantized /
pruned checkpoints in:
  - `Exp 20B`   : `37` (AWS L40S) + `33` (Colab W30b) + `12` (Colab W32 KIVI-resid128) = `82`
  - `Exp 20C-1` : `45` (Production HuggingFace Quantization & Pruning Zoo, incl. 22 real HF repos)
  - `Exp 20C-2` : `104` (`52` AWS 4B–8B + `39` Colab W31 3B + `13` Colab W32 SmolLM3)
  - `Exp 20D-A` : `32` (`16` root 3B + `12` AWS 7B–8B + `4` Colab W34 Qwen3-4B)

Architecture-Grouped Single-Load Execution:
  1. Groups all 263 saved checkpoint records by their 9 unique parent HF repositories and
     deduplicates identical `(parent_repo, eval_kind, eval_arg)` signatures (`263 -> 240`
     unique WT2 passes; `136 -> 118` unique `_BypassLayer` pruning masks).
  2. Loads each parent model ONCE on GPU, caches its exact 16-chunk x 512-token (`8,176`-token)
     WikiText-2 validation reference logits on CPU RAM via `build_wt2_reference_cache` (~1.5–2.5s),
     evaluates `intact` + all `inplace_regime` perturbations + all `_BypassLayer` pruning masks
     while the parent BF16 weights are resident in VRAM (~2.5s per mask, skipping GSM8K/ARC/
     Passkey/RULER/M-CHI!).
  3. Frees parent BF16 VRAM (keeping `ref_cache` in CPU RAM), runs `bnb_quant` regimes from hot
     local disk cache, prunes the parent HF cache (`--prune-hf-cache`), and evaluates external
     published HF children (`compressed-tensors` / `auto-round` / FP8 / GPTQ / AWQ / Minitron /
     LaCo) one by one with immediate per-child cache pruning.
  4. Verifies `abs(new_token_kld - old_token_kld)` consistency and writes `signed_wu_b4_ledger.json`
     + `signed_wu_b4_summary.md` mapping every relative JSON path and `(collection, model_key,
     variant_or_method)` to both its legacy unsigned and exact signed `Wu B4` metrics:
       `margin_slope_c`, `margin_shrinkage_1_minus_c`, `margin_intercept_b`, `margin_r2`,
       and `pairwise_top2_flip_rate`.
  5. Includes idempotent non-destructive `--apply-patch` (and standalone `--patch-from-ledger`)
     storing `unsigned_legacy_margin_slope_c` / `unsigned_legacy_margin_shrinkage_1_minus_c`
     while updating the 5 signed `Wu B4` fields in place.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp19c_health_card_calibration import (
    compute_shortgpt_layer_order,
)
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    HELDOUT_MODELS,
    INPLACE_REGIMES,
    SEPARATE_LOAD_REGIMES,
    _cleanup,
    _load_separate_quant_model,
    apply_exp20b_regime,
    build_wt2_reference_cache,
    eval_wt2_diagnostic_suite,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    bypass_layers_ctx,
    make_dry_pruning_model,
)
from studies.borrowed_geometry.experiments.exp20c_production_zoo import (
    _make_dry_hf_child,
    prune_hf_repo_cache,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Constants & Canonical 263-Checkpoint Collection Registry
# ---------------------------------------------------------------------------

DEFAULT_RESULTS_ROOT: Path = _REPO_ROOT / "studies" / "borrowed_geometry" / "results"
DEFAULT_MANIFEST_PATH: Path = (
    Path(__file__).resolve().parent / "exp20e_rescore_manifest_263.json"
)

# (collection_key, experiment_group, relative_subdir_under_results, glob_pattern)
RESCORE_COLLECTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("exp20b_aws", "exp20b", "exp20b_track_b_sota_head_to_head", "ckpt_*.json"),
    (
        "exp20b_w30b",
        "exp20b",
        "exp20b_track_b_sota_head_to_head/colab_t4_3arch_w30b",
        "ckpt_*.json",
    ),
    (
        "exp20b_w32",
        "exp20b",
        "exp20b_track_b_sota_head_to_head/colab_t4_kivi_resid128_w32",
        "ckpt_*.json",
    ),
    ("exp20c1_zoo", "exp20c1", "exp20c_production_zoo", "ckpt_*.json"),
    ("exp20c2_aws", "exp20c2", "exp20c_circuit_pruning", "ckpt_*.json"),
    (
        "exp20c2_w31",
        "exp20c2",
        "exp20c_circuit_pruning/colab_t4_3arch_pruning_w31",
        "ckpt_*.json",
    ),
    (
        "exp20c2_w32",
        "exp20c2",
        "exp20c_circuit_pruning/colab_t4_smollm3_w32",
        "ckpt_*.json",
    ),
    (
        "exp20d_parta_root",
        "exp20d_parta",
        "exp20d_pruning_ablations_and_repair",
        "ckpt_parta_*.json",
    ),
    (
        "exp20d_parta_aws",
        "exp20d_parta",
        "exp20d_pruning_ablations_and_repair/aws_l40s_7b8b",
        "ckpt_parta_*.json",
    ),
    (
        "exp20d_parta_w34",
        "exp20d_parta",
        "exp20d_pruning_ablations_and_repair/colab_t4_w34_qwen3_4b",
        "ckpt_parta_*.json",
    ),
)

SIGNED_B4_PRIMARY_KEYS: tuple[str, ...] = (
    "margin_slope_c",
    "margin_shrinkage_1_minus_c",
    "margin_intercept_b",
    "margin_r2",
    "pairwise_top2_flip_rate",
)


def _slugify_repo(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(repo_id)).strip("_")


def _register_all_quant_backends() -> None:
    """Soft-import optional quantized HF backends (`compressed_tensors`, `auto_round`, `gptqmodel`, `awq`)."""
    for mod in ("compressed_tensors", "auto_round", "gptqmodel", "awq"):
        try:
            __import__(mod)
        except Exception:
            pass


def _load_external_hf_model_safe(child_repo: str, *, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    _register_all_quant_backends()
    return AutoModelForCausalLM.from_pretrained(
        str(child_repo),
        dtype="auto",
        low_cpu_mem_usage=True,
        device_map={"": device},
    ).eval()


def _load_wt2_only_corpus(tokenizer: Any, *, dry: bool) -> dict[str, Any]:
    """Load WikiText-2 validation text/tokens identically to `_load_exp20b_corpora` (skipping GSM8K/ARC)."""
    if dry:
        txt = (
            "The transformer architecture computes contextual token representations through "
            "multi-head self-attention layers and feed-forward projections. "
        ) * 160
        toks = tokenizer.encode(txt, add_special_tokens=False)
        return {
            "wt2_texts": [txt[:400]] * 6,
            "wt2_ids": toks,
        }

    from datasets import load_dataset

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_texts = [
        r["text"].strip()
        for r in wt2_ds
        if isinstance(r.get("text"), str) and len(r["text"].strip()) > 120
    ]
    joined_wt2 = "\n\n".join(wt2_texts[:240])
    wt2_ids = tokenizer.encode(joined_wt2, add_special_tokens=False)
    return {
        "wt2_texts": wt2_texts,
        "wt2_ids": wt2_ids,
    }


# ---------------------------------------------------------------------------
# Checkpoint Target Parsing, Discovery & Shipped Manifest Builder
# ---------------------------------------------------------------------------

def _extract_unsigned_legacy_metrics(raw: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract original unsigned legacy B4 + WT2 reference metrics (preserving prior backups if patched)."""
    if "unsigned_legacy_margin_shrinkage_1_minus_c" in raw:
        old_1mc: float | None = float(raw["unsigned_legacy_margin_shrinkage_1_minus_c"])
    elif raw.get("margin_shrinkage_1_minus_c") is not None:
        old_1mc = float(raw["margin_shrinkage_1_minus_c"])
    else:
        old_1mc = None

    if "unsigned_legacy_margin_slope_c" in raw:
        old_c: float | None = float(raw["unsigned_legacy_margin_slope_c"])
    elif raw.get("margin_slope_c") is not None:
        old_c = float(raw["margin_slope_c"])
    elif old_1mc is not None:
        old_c = float(1.0 - old_1mc)
    else:
        old_c = None

    if "unsigned_legacy_margin_intercept_b" in raw:
        old_b: float | None = float(raw["unsigned_legacy_margin_intercept_b"])
    elif raw.get("margin_intercept_b") is not None:
        old_b = float(raw["margin_intercept_b"])
    else:
        old_b = None

    if "unsigned_legacy_margin_r2" in raw:
        old_r2: float | None = float(raw["unsigned_legacy_margin_r2"])
    elif raw.get("margin_r2") is not None:
        old_r2 = float(raw["margin_r2"])
    else:
        old_r2 = None

    return {
        "margin_slope_c": old_c,
        "margin_shrinkage_1_minus_c": old_1mc,
        "margin_intercept_b": old_b,
        "margin_r2": old_r2,
        "token_kld": float(raw["token_kld"]) if raw.get("token_kld") is not None else None,
        "wt2_ppl": float(raw["wt2_ppl"]) if raw.get("wt2_ppl") is not None else None,
        "top1_flip_rate": float(raw["top1_flip_rate"]) if raw.get("top1_flip_rate") is not None else None,
    }


def parse_checkpoint_target(
    *,
    collection: str,
    experiment: str,
    rel_path: str,
    rel_to_results: str,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse a saved checkpoint JSON into a normalized parent-grouped rescore target spec."""
    unsigned_legacy = _extract_unsigned_legacy_metrics(raw)

    if experiment == "exp20b":
        model_key = str(raw["model_key"])
        mspec = HELDOUT_MODELS.get(model_key, {})
        parent_repo = str(mspec.get("repo_id") or raw["repo_id"])
        reg = str(raw["regime"])
        variant_or_method = reg
        if reg == "bf16_intact":
            eval_kind, eval_arg = "intact", ""
        elif reg in INPLACE_REGIMES:
            eval_kind, eval_arg = "inplace_regime", reg
        elif reg == "hf_fp8_official":
            fp8_repo = str(mspec.get("fp8_repo_id") or raw["repo_id"])
            eval_kind, eval_arg = "external_hf", fp8_repo
        elif reg in SEPARATE_LOAD_REGIMES:
            eval_kind, eval_arg = "bnb_quant", reg
        else:
            raise ValueError(f"Unknown Exp 20B regime {reg!r} in {rel_path}")

    elif experiment == "exp20c1":
        model_key = str(raw.get("family_key") or raw["model_key"])
        parent_repo = str(raw["parent_repo_id"])
        tag = str(raw["tag"])
        variant_or_method = tag
        src = str(raw["checkpoint_source"])
        if src == "parent_bf16":
            eval_kind, eval_arg = "intact", ""
        elif src == "inplace_synth":
            eval_kind, eval_arg = "inplace_regime", tag
        elif src == "bnb_quant":
            eval_kind, eval_arg = "bnb_quant", tag
        elif src == "hf_prod_child":
            eval_kind, eval_arg = "external_hf", str(raw["repo_id"])
        else:
            raise ValueError(f"Unknown Exp 20C-1 checkpoint_source {src!r} in {rel_path}")

    elif experiment in ("exp20c2", "exp20d_parta"):
        model_key = str(raw["model_key"])
        mspec = HELDOUT_MODELS.get(model_key, {})
        parent_repo = str(mspec.get("repo_id") or raw["repo_id"])
        meth = str(raw["method"])
        pct = int(raw["prune_pct"])
        variant_or_method = f"{meth}_{pct}pct"
        mask = sorted(int(x) for x in raw.get("pruned_layers_sorted", []))
        if not mask:
            eval_kind, eval_arg = "intact", ""
        else:
            eval_kind, eval_arg = "bypass_mask", mask
    else:
        raise ValueError(f"Unknown experiment group {experiment!r}")

    return {
        "rel_path": str(rel_path),
        "rel_to_results": str(rel_to_results),
        "collection": str(collection),
        "experiment": str(experiment),
        "parent_repo": str(parent_repo),
        "model_key": str(model_key),
        "variant_or_method": str(variant_or_method),
        "eval_kind": str(eval_kind),
        "eval_arg": eval_arg,
        "unsigned_legacy": unsigned_legacy,
    }


def discover_targets_from_results_root(
    results_root: Path,
    *,
    repo_root: Path = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Scan `results_root` across all 10 canonical collections (263 saved checkpoint JSONs)."""
    targets: list[dict[str, Any]] = []
    if not results_root.exists():
        return targets

    for collection, experiment, subdir, pattern in RESCORE_COLLECTIONS:
        cdir = results_root / subdir
        if not cdir.exists():
            continue
        for fp in sorted(cdir.glob(pattern)):
            raw = json.loads(fp.read_text())
            if raw.get("error"):
                continue
            rel_to_results = fp.relative_to(results_root).as_posix()
            try:
                rel_path = fp.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel_path = f"studies/borrowed_geometry/results/{rel_to_results}"
            targets.append(
                parse_checkpoint_target(
                    collection=collection,
                    experiment=experiment,
                    rel_path=rel_path,
                    rel_to_results=rel_to_results,
                    raw=raw,
                )
            )
    return targets


def build_manifest_from_results_root(
    results_root: Path = DEFAULT_RESULTS_ROOT,
    manifest_out: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Build compact shipped JSON manifest of all 263 checkpoints so AWS EC2 runs need no results/ tarball."""
    targets = discover_targets_from_results_root(results_root)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "description": "Shipped metadata manifest of all 263 Exp 20B / 20C-1 / 20C-2 / 20D-PartA checkpoints for cold-metal signed Wu B4 rescoring on AWS EC2.",
        "n_targets": len(targets),
        "targets": targets,
    }
    atomic_write_json(manifest_out, strip_non_json(doc))
    return doc


def resolve_rescore_targets(
    *,
    results_root: Path | None,
    manifest_path: Path | None,
    collections_filter: Sequence[str] | None = None,
    parent_repos_filter: Sequence[str] | None = None,
    dry: bool = False,
    custom_results_root_supplied: bool = False,
) -> list[dict[str, Any]]:
    """Resolve target checkpoints from live `results_root` + fallback shipped `manifest_path`."""
    if dry and not custom_results_root_supplied:
        return _build_synthetic_dry_targets()

    by_rel_path: dict[str, dict[str, Any]] = {}

    # 1. Load live files from `results_root` first when available
    if results_root is not None and results_root.exists():
        for t in discover_targets_from_results_root(results_root):
            by_rel_path[t["rel_path"]] = t

    # 2. Fill in any missing targets from shipped manifest (critical on AWS EC2 `--no-weights`!)
    if not custom_results_root_supplied and manifest_path is not None and manifest_path.exists():
        mdoc = json.loads(manifest_path.read_text())
        for t in mdoc.get("targets", []):
            if t["rel_path"] not in by_rel_path:
                by_rel_path[t["rel_path"]] = dict(t)

    targets = [by_rel_path[k] for k in sorted(by_rel_path)]
    if collections_filter:
        cset = set(collections_filter)
        targets = [t for t in targets if t["collection"] in cset]
    if parent_repos_filter:
        pset = set(parent_repos_filter)
        targets = [t for t in targets if t["parent_repo"] in pset]
    return targets


def _build_synthetic_dry_targets() -> list[dict[str, Any]]:
    """Build a multi-collection synthetic dry target list exercising all 5 `eval_kind`s on CPU."""
    base_legacy = {
        "margin_slope_c": 0.85,
        "margin_shrinkage_1_minus_c": 0.15,
        "margin_intercept_b": 0.05,
        "margin_r2": 0.90,
        "token_kld": 0.05,
        "wt2_ppl": 250.0,
        "top1_flip_rate": 0.10,
    }
    intact_legacy = {
        "margin_slope_c": 1.0,
        "margin_shrinkage_1_minus_c": 0.0,
        "margin_intercept_b": 0.0,
        "margin_r2": 1.0,
        "token_kld": 0.0,
        "wt2_ppl": 256.0,
        "top1_flip_rate": 0.0,
    }
    return [
        {
            "rel_path": "studies/borrowed_geometry/results/exp20b_track_b_sota_head_to_head/ckpt_dry_a__bf16_intact.json",
            "rel_to_results": "exp20b_track_b_sota_head_to_head/ckpt_dry_a__bf16_intact.json",
            "collection": "exp20b_aws",
            "experiment": "exp20b",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a",
            "variant_or_method": "bf16_intact",
            "eval_kind": "intact",
            "eval_arg": "",
            "unsigned_legacy": dict(intact_legacy),
        },
        {
            "rel_path": "studies/borrowed_geometry/results/exp20b_track_b_sota_head_to_head/ckpt_dry_a__kivi_kv_q2.json",
            "rel_to_results": "exp20b_track_b_sota_head_to_head/ckpt_dry_a__kivi_kv_q2.json",
            "collection": "exp20b_aws",
            "experiment": "exp20b",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a",
            "variant_or_method": "kivi_kv_q2",
            "eval_kind": "inplace_regime",
            "eval_arg": "kivi_kv_q2",
            "unsigned_legacy": dict(base_legacy),
        },
        {
            "rel_path": "studies/borrowed_geometry/results/exp20b_track_b_sota_head_to_head/ckpt_dry_a__shortgpt_25.json",
            "rel_to_results": "exp20b_track_b_sota_head_to_head/ckpt_dry_a__shortgpt_25.json",
            "collection": "exp20b_aws",
            "experiment": "exp20b",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a",
            "variant_or_method": "shortgpt_25",
            "eval_kind": "inplace_regime",
            "eval_arg": "shortgpt_25",
            "unsigned_legacy": dict(base_legacy),
        },
        {
            "rel_path": "studies/borrowed_geometry/results/exp20c_production_zoo/ckpt_dry_a_prod__dry_hf_w4.json",
            "rel_to_results": "exp20c_production_zoo/ckpt_dry_a_prod__dry_hf_w4.json",
            "collection": "exp20c1_zoo",
            "experiment": "exp20c1",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a_prod",
            "variant_or_method": "dry_hf_w4",
            "eval_kind": "external_hf",
            "eval_arg": "dry://child_a_w4",
            "unsigned_legacy": dict(base_legacy),
        },
        {
            "rel_path": "studies/borrowed_geometry/results/exp20c_circuit_pruning/ckpt_dry_a__shortgpt_bi_25pct.json",
            "rel_to_results": "exp20c_circuit_pruning/ckpt_dry_a__shortgpt_bi_25pct.json",
            "collection": "exp20c2_aws",
            "experiment": "exp20c2",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a",
            "variant_or_method": "shortgpt_bi_25pct",
            "eval_kind": "bypass_mask",
            "eval_arg": [2, 5],
            "unsigned_legacy": dict(base_legacy),
        },
        {
            "rel_path": "studies/borrowed_geometry/results/exp20d_pruning_ablations_and_repair/ckpt_parta_dry_a__iter_bi_greedy_25pct.json",
            "rel_to_results": "exp20d_pruning_ablations_and_repair/ckpt_parta_dry_a__iter_bi_greedy_25pct.json",
            "collection": "exp20d_parta_root",
            "experiment": "exp20d_parta",
            "parent_repo": "dry://parent_a",
            "model_key": "dry_a",
            "variant_or_method": "iter_bi_greedy_25pct",
            "eval_kind": "bypass_mask",
            "eval_arg": [2, 5],  # exact mask duplicate -> verifies mask deduplication!
            "unsigned_legacy": dict(base_legacy),
        },
    ]


def _signature_key(eval_kind: str, eval_arg: Any) -> tuple[str, Any]:
    if eval_kind == "bypass_mask":
        return (eval_kind, tuple(int(x) for x in eval_arg))
    return (str(eval_kind), str(eval_arg))


def _serialize_sig_key(sig: tuple[str, Any]) -> str:
    kind, arg = sig
    if isinstance(arg, tuple):
        return f"{kind}:{','.join(str(x) for x in arg)}"
    return f"{kind}:{arg}"


# ---------------------------------------------------------------------------
# Non-Destructive Idempotent JSON Patcher (`--apply-patch` / `--patch-from-ledger`)
# ---------------------------------------------------------------------------

def apply_signed_wu_b4_patch(
    ledger: Mapping[str, Any],
    *,
    repo_root: Path = _REPO_ROOT,
    results_root: Path | None = None,
) -> dict[str, Any]:
    """Idempotently patch saved checkpoint JSONs with signed Wu B4 metrics while preserving `unsigned_legacy_*`."""
    patched_files: list[str] = []
    missing_files: list[str] = []
    skipped_errors: list[str] = []

    for entry in ledger.get("entries", []):
        rel_path = str(entry["rel_path"])
        if entry.get("error"):
            skipped_errors.append(rel_path)
            continue

        cand_path = repo_root / rel_path
        if not cand_path.exists() and results_root is not None and entry.get("rel_to_results"):
            alt_path = results_root / str(entry["rel_to_results"])
            if alt_path.exists():
                cand_path = alt_path

        if not cand_path.exists():
            missing_files.append(rel_path)
            continue

        rec = json.loads(cand_path.read_text())

        # Preserve original unsigned legacy fields strictly ONCE (idempotent across repeated runs!)
        if "unsigned_legacy_margin_shrinkage_1_minus_c" not in rec:
            old_1mc = rec.get(
                "margin_shrinkage_1_minus_c",
                entry.get("unsigned_legacy", {}).get("margin_shrinkage_1_minus_c"),
            )
            if old_1mc is not None:
                rec["unsigned_legacy_margin_shrinkage_1_minus_c"] = float(old_1mc)

        if "unsigned_legacy_margin_slope_c" not in rec:
            old_c = rec.get(
                "margin_slope_c",
                entry.get("unsigned_legacy", {}).get("margin_slope_c"),
            )
            if old_c is None and "unsigned_legacy_margin_shrinkage_1_minus_c" in rec:
                old_c = 1.0 - float(rec["unsigned_legacy_margin_shrinkage_1_minus_c"])
            if old_c is not None:
                rec["unsigned_legacy_margin_slope_c"] = float(old_c)

        if "margin_intercept_b" in rec and "unsigned_legacy_margin_intercept_b" not in rec:
            rec["unsigned_legacy_margin_intercept_b"] = float(rec["margin_intercept_b"])
        if "margin_r2" in rec and "unsigned_legacy_margin_r2" not in rec:
            rec["unsigned_legacy_margin_r2"] = float(rec["margin_r2"])
        if "mean_margin_cand" in rec and "unsigned_legacy_mean_margin_cand" not in rec:
            rec["unsigned_legacy_mean_margin_cand"] = float(rec["mean_margin_cand"])
        if "mean_margin_drop" in rec and "unsigned_legacy_mean_margin_drop" not in rec:
            rec["unsigned_legacy_mean_margin_drop"] = float(rec["mean_margin_drop"])

        sw = entry["signed_wu_b4"]
        rec["margin_slope_c"] = float(sw["margin_slope_c"])
        rec["margin_shrinkage_1_minus_c"] = float(sw["margin_shrinkage_1_minus_c"])
        rec["margin_intercept_b"] = float(sw["margin_intercept_b"])
        rec["margin_r2"] = float(sw["margin_r2"])
        rec["pairwise_top2_flip_rate"] = float(sw["pairwise_top2_flip_rate"])
        if "mean_margin_ref" in rec and "mean_margin_ref" in sw:
            rec["mean_margin_ref"] = float(sw["mean_margin_ref"])
        if "mean_margin_cand" in rec and "mean_margin_cand" in sw:
            rec["mean_margin_cand"] = float(sw["mean_margin_cand"])
        if "mean_margin_drop" in rec and "mean_margin_drop" in sw:
            rec["mean_margin_drop"] = float(sw["mean_margin_drop"])

        atomic_write_json(cand_path, strip_non_json(rec))
        patched_files.append(rel_path)

    return {
        "n_patched": len(patched_files),
        "n_missing": len(missing_files),
        "n_skipped_errors": len(skipped_errors),
        "patched_files": patched_files,
        "missing_files": missing_files,
        "skipped_errors": skipped_errors,
    }


# ---------------------------------------------------------------------------
# Core Cold-Metal WT2 Signed-B4 Rescore Runner
# ---------------------------------------------------------------------------

def render_rescore_summary_markdown(ledger: Mapping[str, Any]) -> str:
    st = ledger["summary_stats"]
    lines = [
        "# Exp 20E — Cold-Metal Signed Wu `B4` (`arXiv:2608.06564`) Rescore Ledger",
        f"- Total checkpoints rescored: `{st['n_total_entries']}` (`valid={st['n_valid_entries']}`, `errors={st['n_error_entries']}`)",
        f"- Unique WT2 forward passes executed: `{st['n_unique_evaluations']}` across `{st['n_parent_repos']}` parent architectures",
        f"- Token-KLD consistency (`|new_kld - old_kld|`): median=`{st['median_abs_token_kld_diff']:.6f}`, p95=`{st['p95_abs_token_kld_diff']:.6f}`, max=`{st['max_abs_token_kld_diff']:.6f}` (`within_tol={st['n_kld_consistent']}/{st['n_valid_entries']}`)",
        f"- Checkpoints with negative signed slope `c < 0` (`1 - c > 1.0`): `{st['n_negative_slope_c']}`",
        f"- Checkpoints with `pairwise_top2_flip_rate > 0.50`: `{st['n_majority_top2_flip']}`",
        "",
        "## Per-Collection Breakdown",
        "| Collection | N | Valid | Neg Slope (`c < 0`) | Mean Legacy `1-c` | Mean Signed `1-c` | Mean Top-2 Flip | Max `|ΔKLD|` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, cinfo in st["by_collection"].items():
        lines.append(
            f"| `{cname}` | `{cinfo['n_total']}` | `{cinfo['n_valid']}` | `{cinfo['n_negative_slope_c']}` | "
            f"`{cinfo['mean_unsigned_1_minus_c']:+.4f}` | `{cinfo['mean_signed_1_minus_c']:+.4f}` | "
            f"`{100.0 * cinfo['mean_pairwise_top2_flip_rate']:5.1f}%` | `{cinfo['max_abs_token_kld_diff']:.5f}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_exp20e_rescore_signed_wu_b4(
    out_dir: Path,
    *,
    results_root: Path | None = DEFAULT_RESULTS_ROOT,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    collections_filter: Sequence[str] | None = None,
    parent_repos_filter: Sequence[str] | None = None,
    device: torch.device,
    compute_dtype: torch.dtype,
    kld_tol: float = 0.05,
    prune_hf_cache: bool = True,
    apply_patch: bool = False,
    resume: bool = False,
    s3_sync_prefix: str | None = None,
    dry: bool = False,
    custom_results_root_supplied: bool = False,
    parent_loader: Callable[[str, torch.device, torch.dtype], tuple[nn.Module, Any]] | None = None,
    external_hf_loader: Callable[[str, torch.device], nn.Module] | None = None,
    bnb_loader: Callable[[str, str, torch.device, torch.dtype], nn.Module] | None = None,
) -> dict[str, Any]:
    t0_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = resolve_rescore_targets(
        results_root=results_root,
        manifest_path=manifest_path,
        collections_filter=collections_filter,
        parent_repos_filter=parent_repos_filter,
        dry=dry,
        custom_results_root_supplied=custom_results_root_supplied,
    )
    if not targets:
        raise ValueError("No checkpoint targets found to rescore (check --results-root / --manifest-path)")

    # Group targets by parent_repo in deterministic order
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for t in targets:
        by_parent.setdefault(str(t["parent_repo"]), []).append(t)

    eval_results_by_parent_sig: dict[tuple[str, str], dict[str, Any]] = {}
    n_unique_evals_total = 0

    for p_idx, (parent_repo, p_targets) in enumerate(by_parent.items()):
        parent_slug = _slugify_repo(parent_repo)
        parent_cache_path = out_dir / f"rescore_parent_{parent_slug}.json"

        # Enumerate unique evaluation signatures required for this parent
        unique_sigs: list[tuple[str, Any]] = []
        seen_sigs: set[tuple[str, Any]] = set()
        for t in p_targets:
            sk = _signature_key(t["eval_kind"], t["eval_arg"])
            if sk not in seen_sigs:
                seen_sigs.add(sk)
                unique_sigs.append(sk)
        n_unique_evals_total += len(unique_sigs)

        # Check per-parent --resume cache
        cached_sig_map: dict[str, dict[str, Any]] = {}
        if resume and parent_cache_path.exists():
            try:
                pdoc = json.loads(parent_cache_path.read_text())
                cached_sig_map = dict(pdoc.get("evaluations", {}))
            except Exception:
                cached_sig_map = {}

        required_sig_strs = [_serialize_sig_key(sk) for sk in unique_sigs]
        if resume and all(ss in cached_sig_map and not cached_sig_map[ss].get("error") for ss in required_sig_strs):
            for ss in required_sig_strs:
                eval_results_by_parent_sig[(parent_repo, ss)] = cached_sig_map[ss]
            print(
                f"[RESUME | {parent_repo}] Loaded all {len(required_sig_strs)} unique WT2 evaluations from {parent_cache_path.name}",
                flush=True,
            )
            continue

        print(
            f"\n================ [Exp 20E Rescore] Parent {p_idx+1}/{len(by_parent)}: {parent_repo} "
            f"({len(p_targets)} files -> {len(unique_sigs)} unique WT2 passes) ================",
            flush=True,
        )

        is_dry_repo = dry or parent_repo.startswith("dry://")

        # 1. Load parent model + parent tokenizer ONCE
        if parent_loader is not None:
            parent_model, tok = parent_loader(parent_repo, device, compute_dtype)
        elif is_dry_repo:
            parent_model, tok = make_dry_pruning_model(device, num_layers=8, seed=20501 + p_idx * 23)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(parent_repo)
            parent_model = AutoModelForCausalLM.from_pretrained(
                parent_repo,
                dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map={"": device},
            ).eval()

        # 2. Build exact 16-chunk x 512-token (8,176-token) WT2 reference cache ONCE
        wt2_corpus = _load_wt2_only_corpus(tok, dry=is_dry_repo)
        ref_cache = build_wt2_reference_cache(
            parent_model,
            wt2_corpus["wt2_ids"],
            device=device,
            chunk_len=32 if is_dry_repo else 512,
            n_chunks=2 if is_dry_repo else 16,
        )
        print(
            f"  [Ref Cache] ref_ppl={ref_cache['ref_ppl']:.3f} ({ref_cache['n_tokens']} toks, {ref_cache['cache_build_sec']}s)",
            flush=True,
        )

        # Partition signatures into Phase A (resident parent: intact + inplace_regime + bypass_mask),
        # Phase B (bnb_quant from parent_repo), and Phase C (external_hf child repos)
        resident_sigs = [sk for sk in unique_sigs if sk[0] in ("intact", "inplace_regime", "bypass_mask")]
        bnb_sigs = [sk for sk in unique_sigs if sk[0] == "bnb_quant"]
        ext_hf_sigs = [sk for sk in unique_sigs if sk[0] == "external_hf"]

        need_shortgpt = any(
            sk[0] == "inplace_regime" and str(sk[1]).startswith("shortgpt_")
            and (_serialize_sig_key(sk) not in cached_sig_map or cached_sig_map[_serialize_sig_key(sk)].get("error"))
            for sk in resident_sigs
        )
        shortgpt_order = (
            compute_shortgpt_layer_order(parent_model, tok, wt2_corpus["wt2_texts"], device=device)
            if need_shortgpt
            else None
        )

        parent_eval_map: dict[str, dict[str, Any]] = dict(cached_sig_map)

        # --- Phase A: Resident Parent Passes (0 reloads!) ---
        for sk in resident_sigs:
            skey = _serialize_sig_key(sk)
            if resume and skey in parent_eval_map and not parent_eval_map[skey].get("error"):
                continue
            kind, arg = sk
            try:
                if kind == "intact":
                    wt2_out = eval_wt2_diagnostic_suite(parent_model, ref_cache, device=device)
                elif kind == "inplace_regime":
                    with apply_exp20b_regime(parent_model, str(arg), shortgpt_order=shortgpt_order):
                        wt2_out = eval_wt2_diagnostic_suite(parent_model, ref_cache, device=device)
                elif kind == "bypass_mask":
                    with bypass_layers_ctx(parent_model, list(arg)):
                        wt2_out = eval_wt2_diagnostic_suite(parent_model, ref_cache, device=device)
                else:
                    raise ValueError(f"Unexpected resident eval_kind {kind!r}")
                parent_eval_map[skey] = strip_non_json(wt2_out)
                print(
                    f"  [Resident | {skey:36s}] c={wt2_out['margin_slope_c']:+.4f} "
                    f"1-c={wt2_out['margin_shrinkage_1_minus_c']:+.4f} "
                    f"flip2={100*wt2_out['pairwise_top2_flip_rate']:5.1f}% "
                    f"KLD={wt2_out['token_kld']:.4f} [{wt2_out['elapsed_sec']:.1f}s]",
                    flush=True,
                )
            except Exception as exc:
                parent_eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  [Resident | {skey:36s}] ERROR: {type(exc).__name__}: {exc}", flush=True)

        # Keep a tiny dry template only if dry external/bnb sims need it; else free parent BF16 VRAM now!
        dry_template = copy.deepcopy(parent_model) if (is_dry_repo and (bnb_sigs or ext_hf_sigs)) else None
        del parent_model
        _cleanup()

        # Persist incremental checkpoint after resident phase
        atomic_write_json(
            parent_cache_path,
            strip_non_json({"parent_repo": parent_repo, "evaluations": parent_eval_map}),
        )
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        # --- Phase B: Separate-Load BitsAndBytes Quantized Regimes (parent weights still hot on disk!) ---
        for b_idx, sk in enumerate(bnb_sigs):
            skey = _serialize_sig_key(sk)
            if resume and skey in parent_eval_map and not parent_eval_map[skey].get("error"):
                continue
            _, reg = sk
            qmodel: nn.Module | None = None
            try:
                if bnb_loader is not None:
                    qmodel = bnb_loader(parent_repo, str(reg), device, compute_dtype)
                elif is_dry_repo:
                    assert dry_template is not None
                    qmodel = _make_dry_hf_child(dry_template, tag="dry_hf_w4", seed=20601 + b_idx * 11)
                else:
                    qmodel = _load_separate_quant_model(
                        {"repo_id": parent_repo, "fp8_repo_id": None},
                        str(reg),
                        device=device,
                        compute_dtype=compute_dtype,
                    )
                wt2_out = eval_wt2_diagnostic_suite(qmodel, ref_cache, device=device)
                parent_eval_map[skey] = strip_non_json(wt2_out)
                print(
                    f"  [BnB      | {skey:36s}] c={wt2_out['margin_slope_c']:+.4f} "
                    f"1-c={wt2_out['margin_shrinkage_1_minus_c']:+.4f} "
                    f"flip2={100*wt2_out['pairwise_top2_flip_rate']:5.1f}% "
                    f"KLD={wt2_out['token_kld']:.4f} [{wt2_out['elapsed_sec']:.1f}s]",
                    flush=True,
                )
            except Exception as exc:
                parent_eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  [BnB      | {skey:36s}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            finally:
                if qmodel is not None:
                    del qmodel
                _cleanup()

        # Prune parent repo from HF disk cache once resident + BnB passes complete
        if prune_hf_cache and not is_dry_repo:
            pinfo = prune_hf_repo_cache(parent_repo)
            if pinfo["removed"]:
                print(f"  [Cache Prune] Freed parent {parent_repo} ({pinfo['freed_mb']:.1f} MB)", flush=True)

        # --- Phase C: External Published HuggingFace Child Repos ---
        for c_idx, sk in enumerate(ext_hf_sigs):
            skey = _serialize_sig_key(sk)
            if resume and skey in parent_eval_map and not parent_eval_map[skey].get("error"):
                continue
            _, child_repo = sk
            qmodel = None
            try:
                if external_hf_loader is not None:
                    qmodel = external_hf_loader(str(child_repo), device)
                elif is_dry_repo or str(child_repo).startswith("dry://"):
                    assert dry_template is not None
                    qmodel = _make_dry_hf_child(
                        dry_template,
                        tag="dry_hf_w4" if "w4" in str(child_repo) else "dry_hf_w2",
                        seed=20701 + c_idx * 17,
                    )
                else:
                    qmodel = _load_external_hf_model_safe(str(child_repo), device=device)

                wt2_out = eval_wt2_diagnostic_suite(qmodel, ref_cache, device=device)
                parent_eval_map[skey] = strip_non_json(wt2_out)
                print(
                    f"  [ExtHF    | {str(child_repo):36s}] c={wt2_out['margin_slope_c']:+.4f} "
                    f"1-c={wt2_out['margin_shrinkage_1_minus_c']:+.4f} "
                    f"flip2={100*wt2_out['pairwise_top2_flip_rate']:5.1f}% "
                    f"KLD={wt2_out['token_kld']:.4f} [{wt2_out['elapsed_sec']:.1f}s]",
                    flush=True,
                )
            except Exception as exc:
                parent_eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  [ExtHF    | {str(child_repo):36s}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            finally:
                if qmodel is not None:
                    del qmodel
                _cleanup()
                if prune_hf_cache and not is_dry_repo and str(child_repo) != parent_repo:
                    cinfo = prune_hf_repo_cache(str(child_repo))
                    if cinfo["removed"]:
                        print(
                            f"  [Cache Prune] Freed child {child_repo} ({cinfo['freed_mb']:.1f} MB)",
                            flush=True,
                        )

        if dry_template is not None:
            del dry_template
        del ref_cache
        _cleanup()
        if prune_hf_cache and not is_dry_repo:
            prune_hf_repo_cache(parent_repo, also_prune_xet=True)

        atomic_write_json(
            parent_cache_path,
            strip_non_json({"parent_repo": parent_repo, "evaluations": parent_eval_map}),
        )
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        for ss, res_d in parent_eval_map.items():
            eval_results_by_parent_sig[(parent_repo, ss)] = res_d

    # -----------------------------------------------------------------------
    # Assemble Complete 263-Checkpoint Ledger (`by_rel_path` + `by_tuple_key`)
    # -----------------------------------------------------------------------
    entries: list[dict[str, Any]] = []
    by_rel_path_map: dict[str, dict[str, Any]] = {}
    by_tuple_key_map: dict[str, dict[str, Any]] = {}

    kld_diffs: list[float] = []
    n_kld_consistent = 0
    n_neg_c = 0
    n_maj_flip = 0
    n_errors = 0

    for t in targets:
        skey = _serialize_sig_key(_signature_key(t["eval_kind"], t["eval_arg"]))
        ev = eval_results_by_parent_sig.get((t["parent_repo"], skey), {"error": "Missing evaluation"})
        tuple_key_str = f"{t['collection']}::{t['model_key']}::{t['variant_or_method']}"

        if ev.get("error"):
            n_errors += 1
            entry: dict[str, Any] = {
                **t,
                "tuple_key": tuple_key_str,
                "eval_signature": skey,
                "error": str(ev["error"]),
            }
        else:
            old_leg = t["unsigned_legacy"]
            old_kld = old_leg.get("token_kld")
            new_kld = float(ev["token_kld"])
            abs_kld_diff = abs(new_kld - float(old_kld)) if old_kld is not None else 0.0
            kld_ok = bool(abs_kld_diff <= float(kld_tol))
            kld_diffs.append(abs_kld_diff)
            if kld_ok:
                n_kld_consistent += 1

            signed_c = float(ev["margin_slope_c"])
            signed_1mc = float(ev["margin_shrinkage_1_minus_c"])
            flip2 = float(ev["pairwise_top2_flip_rate"])
            if signed_c < 0.0:
                n_neg_c += 1
            if flip2 > 0.5:
                n_maj_flip += 1

            old_c = old_leg.get("margin_slope_c")
            slope_delta = (signed_c - float(old_c)) if old_c is not None else None

            signed_b4 = {
                "margin_slope_c": signed_c,
                "margin_shrinkage_1_minus_c": signed_1mc,
                "margin_intercept_b": float(ev["margin_intercept_b"]),
                "margin_r2": float(ev["margin_r2"]),
                "pairwise_top2_flip_rate": flip2,
                "mean_margin_ref": float(ev["mean_margin_ref"]),
                "mean_margin_cand": float(ev["mean_margin_cand"]),
                "mean_margin_drop": float(ev["mean_margin_drop"]),
            }
            verification = {
                "old_token_kld": old_kld,
                "new_token_kld": new_kld,
                "abs_token_kld_diff": float(abs_kld_diff),
                "kld_consistent": kld_ok,
                "old_wt2_ppl": old_leg.get("wt2_ppl"),
                "new_wt2_ppl": float(ev["wt2_ppl"]),
                "old_top1_flip_rate": old_leg.get("top1_flip_rate"),
                "new_top1_flip_rate": float(ev["top1_flip_rate"]),
                "slope_c_delta_signed_minus_unsigned": slope_delta,
            }
            entry = {
                **t,
                "tuple_key": tuple_key_str,
                "eval_signature": skey,
                "signed_wu_b4": signed_b4,
                "verification": verification,
            }

        entries.append(entry)
        by_rel_path_map[t["rel_path"]] = entry
        by_tuple_key_map[tuple_key_str] = entry

    # Aggregate per-collection stats
    by_coll_stats: dict[str, Any] = {}
    for cname in dict.fromkeys(t["collection"] for t in targets):
        c_rows = [e for e in entries if e["collection"] == cname]
        c_val = [e for e in c_rows if not e.get("error")]
        u_1mc = [
            float(e["unsigned_legacy"]["margin_shrinkage_1_minus_c"])
            for e in c_val
            if e["unsigned_legacy"].get("margin_shrinkage_1_minus_c") is not None
        ]
        s_1mc = [float(e["signed_wu_b4"]["margin_shrinkage_1_minus_c"]) for e in c_val]
        flips = [float(e["signed_wu_b4"]["pairwise_top2_flip_rate"]) for e in c_val]
        kdiffs = [float(e["verification"]["abs_token_kld_diff"]) for e in c_val]
        by_coll_stats[cname] = {
            "n_total": len(c_rows),
            "n_valid": len(c_val),
            "n_negative_slope_c": sum(1 for e in c_val if float(e["signed_wu_b4"]["margin_slope_c"]) < 0.0),
            "mean_unsigned_1_minus_c": float(np.mean(u_1mc)) if u_1mc else 0.0,
            "mean_signed_1_minus_c": float(np.mean(s_1mc)) if s_1mc else 0.0,
            "mean_pairwise_top2_flip_rate": float(np.mean(flips)) if flips else 0.0,
            "max_abs_token_kld_diff": float(np.max(kdiffs)) if kdiffs else 0.0,
        }

    n_valid = len(entries) - n_errors
    summary_stats = {
        "n_total_entries": len(entries),
        "n_valid_entries": n_valid,
        "n_error_entries": n_errors,
        "n_parent_repos": len(by_parent),
        "n_unique_evaluations": int(n_unique_evals_total),
        "kld_tol": float(kld_tol),
        "n_kld_consistent": int(n_kld_consistent),
        "median_abs_token_kld_diff": float(np.median(kld_diffs)) if kld_diffs else 0.0,
        "p95_abs_token_kld_diff": float(np.quantile(kld_diffs, 0.95)) if kld_diffs else 0.0,
        "max_abs_token_kld_diff": float(np.max(kld_diffs)) if kld_diffs else 0.0,
        "n_negative_slope_c": int(n_neg_c),
        "n_majority_top2_flip": int(n_maj_flip),
        "by_collection": by_coll_stats,
        "elapsed_sec": round(time.time() - t0_all, 2),
    }

    ledger: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20e_rescore_signed_wu_b4",
        "dry": bool(dry),
        "compute_dtype": str(compute_dtype),
        "summary_stats": summary_stats,
        "entries": entries,
        "by_rel_path": by_rel_path_map,
        "by_collection_model_variant": by_tuple_key_map,
    }

    if apply_patch:
        patch_report = apply_signed_wu_b4_patch(
            ledger,
            repo_root=_REPO_ROOT,
            results_root=results_root,
        )
        ledger["patch_report"] = patch_report
        print(
            f"[Exp 20E Patch] Patched {patch_report['n_patched']} JSONs "
            f"(missing={patch_report['n_missing']}, errors={patch_report['n_skipped_errors']})",
            flush=True,
        )

    ledger_path = out_dir / "signed_wu_b4_ledger.json"
    summary_md_path = out_dir / "signed_wu_b4_summary.md"
    atomic_write_json(ledger_path, strip_non_json(ledger))
    summary_md_path.write_text(render_rescore_summary_markdown(ledger))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(
        f"\n[Exp 20E DONE] Saved {ledger_path.name} ({n_valid}/{len(entries)} valid, "
        f"{n_unique_evals_total} unique passes, {summary_stats['elapsed_sec']}s)",
        flush=True,
    )
    return ledger


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip() or raw.strip().lower() == "none":
        return None
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 20E — Cold-Metal Signed Wu B4 (arXiv:2608.06564) Fast WT2 Rescorer & Non-Destructive JSON Patcher"
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--write-manifest", action="store_true", help="Regenerate shipped 263-checkpoint manifest and exit.")
    ap.add_argument("--collections", type=str, default=None)
    ap.add_argument("--parent-repos", type=str, default=None)
    ap.add_argument("--kld-tol", type=float, default=0.05)
    ap.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune each HF repo cache right after WT2 rescore (default: True; no-op in --dry).",
    )
    ap.add_argument(
        "--apply-patch",
        action="store_true",
        help="Non-destructively patch saved checkpoint JSONs with signed Wu B4 fields while preserving unsigned_legacy_*.",
    )
    ap.add_argument(
        "--patch-from-ledger",
        type=Path,
        default=None,
        help="Apply --apply-patch directly from an existing signed_wu_b4_ledger.json without running GPU forward passes.",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", "--dry-run", dest="dry", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eff_results_root = args.results_root if args.results_root is not None else DEFAULT_RESULTS_ROOT

    if args.write_manifest:
        doc = build_manifest_from_results_root(eff_results_root, args.manifest_path)
        print(f"[Exp 20E Manifest] Wrote {doc['n_targets']} targets to {args.manifest_path}", flush=True)
        return 0

    if args.patch_from_ledger is not None:
        ledger_doc = json.loads(args.patch_from_ledger.read_text())
        rep = apply_signed_wu_b4_patch(
            ledger_doc,
            repo_root=_REPO_ROOT,
            results_root=eff_results_root,
        )
        print(
            f"[Exp 20E Patch-From-Ledger] Patched {rep['n_patched']} files "
            f"(missing={rep['n_missing']}, skipped_errors={rep['n_skipped_errors']})",
            flush=True,
        )
        return 0

    if args.out_dir is None:
        raise ValueError("--out-dir is required unless --write-manifest or --patch-from-ledger is used")

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))

    run_exp20e_rescore_signed_wu_b4(
        args.out_dir,
        results_root=eff_results_root,
        manifest_path=args.manifest_path,
        collections_filter=_parse_csv(args.collections),
        parent_repos_filter=_parse_csv(args.parent_repos),
        device=device,
        compute_dtype=compute_dtype,
        kld_tol=float(args.kld_tol),
        prune_hf_cache=bool(args.prune_hf_cache),
        apply_patch=bool(args.apply_patch),
        resume=bool(args.resume),
        s3_sync_prefix=args.s3_sync_prefix,
        dry=bool(args.dry),
        custom_results_root_supplied=(args.results_root is not None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
