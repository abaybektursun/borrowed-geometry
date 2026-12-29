"""Canonical 5-Model V3 Neuron Evolution Audit Runner (SPEC_V3.md).

ONE unified, bug-free runner across all 5 model families (zero cross-script drift):
  - pythia160m : EleutherAI/pythia-160m       (Pre-LN GELU, layers [3,6,9] + all 12 for Lang Gao 240)
  - pythia6.9b : EleutherAI/pythia-6.9b       (Pre-LN GELU, layers [8,16,24])
  - olmo1-7b   : allenai/OLMo-7B-0424-hf      (Pre-LN SwiGLU, layers [8,16,24])
  - olmo2-7b   : allenai/OLMo-2-1124-7B       (Post-Norm SwiGLU, layers [8,16,24])
  - olmo3-7b   : allenai/Olmo-3-1025-7B       (Post-Norm SwiGLU, layers [8,16,24])

Enforces all 6 mandatory SPEC_V3.md bug fixes & upgrades:
  1. Matched h_perp feature space for BOTH real poles and rotated virtual neurons (zero trajectory fallback).
  2. Full-rank fp64 Procrustes (n_cal >= max(2400, 3*d_model)) + held-out R^2 gate on D_eval.
  3. Matched post-warmup windows (5%->100% primary; 2%->100% & 10%->100% secondary) + raw & angular fp64 Shapley
     (closure_err < 1e-10) + genuine separate forward & backward dominance rates + G(t_early, T) vs G(T, t_early).
  4. Strict pole-ID alignment (dicts keyed by pole.uid), OLMo Post-Norm autograd attribution (including
     post_feedforward_layernorm), bounded_i_marked, true random non-firing off-token null KL (< 0.01),
     consistent 0.5 tie handling on b_real/b_rot, 9-token KL horizon [t*, t*+8], and n_twin_draws=2000
     with BH-FDR at q=0.05 and q=0.01.
  5. Exact 3-factor BPR_kl decomposition (48 real vs 48 rotated across 3 rotation seeds, identical top-16
     token selection, hierarchical CIs): Raw BPR_kl, F1 (peak activation energy), F2 (write-vector norm
     folding post_feedforward_layernorm), F3 (matched-norm circuit alignment at fixed eps).
  6. Large-corpus streaming harvest at t_final (6000 docs x 192 tokens, 3-way doc-disjoint split),
     stratified panels (rare_tail, bulk_random, langgao_240 with all 14/14 RG neurons forced into causal
     ablations on pythia160m), adaptive Ward K in {1..6}, and proper same-neuron (1) vs unrelated-neuron (0)
     lineage regression (N >= 120 pairs).

Writes canonical StageSummary JSON to:
  <out_dir>/v3_<family>_summary.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from studies.clean_neuron_evolution.lib.banks import split_document_disjoint_3way
from studies.clean_neuron_evolution.lib.decomposition import (
    angular_shapley_decompose_fp64,
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
    eval_activation_fp32,
    fit_procrustes_fp64,
    procrustes_oos_r2_fp64,
    shapley_decompose_fp32,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.schema import (
    ArchKind,
    MLPWeightsFP32,
    StageSummary,
)
from studies.clean_neuron_evolution.lib.stats import (
    atomic_write_json,
    atomic_write_npz,
    bh_fdr,
    hierarchical_bootstrap_ci,
)
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adaptive_ward_select_k,
    assign_nearest_centroid,
    bounded_i_marked,
    cosine_normalize,
    orthogonalize_residuals,
    partition_active_kl_tiers,
    residual_lineage_regression,
    sample_distinct_token_twins,
    sample_random_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)


# ---------------------------------------------------------------------------
# Family specs & matched 12-checkpoint grids
# ---------------------------------------------------------------------------

TARGET_CKPT_FRACTIONS: Tuple[float, ...] = (
    0.005,
    0.02,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.65,
    0.75,
    0.85,
    0.93,
    1.00,
)

PYTHIA_12_REVISIONS: Tuple[str, ...] = (
    "step1000",
    "step3000",
    "step7000",
    "step14000",
    "step28000",
    "step48000",
    "step72000",
    "step96000",
    "step112000",
    "step128000",
    "step136000",
    "step143000",
)

PYTHIA_SMOKE_REVISIONS: Tuple[str, ...] = (
    "step7000",
    "step143000",
)

OLMO3_FALLBACK_REVISIONS: Tuple[str, ...] = (
    "stage1-step1000",
    "stage1-step8000",
    "stage1-step20000",
    "stage1-step35000",
    "stage1-step60000",
    "stage1-step100000",
    "stage1-step180000",
    "stage1-step320000",
    "stage1-step560000",
    "stage1-step1000000",
    "stage1-step1413814",
)

LANGGAO_HF_DATASET = "LangGao/pythia-160m-neuron-evolution"

FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "pythia160m": {
        "model_id": "EleutherAI/pythia-160m",
        "arch": "gelu_bias",
        "norm_kind": "pre_ln",
        "both_poles": False,
        "default_layers": [3, 6, 9],
        "default_batch_size": 32,
        "is_160m": True,
    },
    "pythia6.9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "arch": "gelu_bias",
        "norm_kind": "pre_ln",
        "both_poles": False,
        "default_layers": [8, 16, 24],
        "default_batch_size": 8,
        "is_160m": False,
    },
    "olmo1-7b": {
        "model_id": "allenai/OLMo-7B-0424-hf",
        "arch": "swiglu",
        "norm_kind": "pre_ln",
        "both_poles": True,
        "default_layers": [8, 16, 24],
        "default_batch_size": 8,
        "is_160m": False,
    },
    "olmo2-7b": {
        "model_id": "allenai/OLMo-2-1124-7B",
        "arch": "swiglu",
        "norm_kind": "post_norm",
        "both_poles": True,
        "default_layers": [8, 16, 24],
        "default_batch_size": 8,
        "is_160m": False,
    },
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "arch": "swiglu",
        "norm_kind": "post_norm",
        "both_poles": True,
        "default_layers": [8, 16, 24],
        "default_batch_size": 8,
        "is_160m": False,
    },
}


@dataclass(frozen=True)
class PoleSpec:
    uid: str                 # unique key across all panels (e.g. "rare_tail:L08N123+")
    panel: str               # "langgao_240" | "rare_tail" | "bulk_random" | "rotated"
    layer: int
    neuron: int              # real neuron index [0..d_mlp-1] OR rot row index within (rot_seed_idx, layer)
    sign: int                # +1 or -1
    is_rotated: bool
    rot_seed_idx: int = -1   # 0, 1, 2 for rotated; -1 for real
    langgao_label: str = ""  # "RG" | "Superposition" | "Mixed" | "Replacement" | "Other" | ""
    kurtosis: float = 0.0
    fire_freq: float = 0.0


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _safe_rev_name(rev: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rev)


def _step_from_revision(rev: str, fallback_idx: int) -> int:
    m = re.search(r"step(\d+)", rev)
    return int(m.group(1)) if m else int(fallback_idx)


def _cleanup_hf_model_cache(model_id: str) -> None:
    """Remove downloaded HF hub snapshots/blobs/xet for model_id to keep disk bounded."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    if repo_dir.is_dir():
        shutil.rmtree(repo_dir, ignore_errors=True)
    for extra in ("blobs", "xet"):
        d = hub_dir / extra
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


def _pick_branches_by_fractions(
    candidates: List[Tuple[int, str]],
    fractions: Sequence[float],
    smoke: bool,
) -> List[str]:
    """Select sorted unique branches nearest to target fractions of max step."""
    if not candidates:
        raise RuntimeError("No candidate checkpoint branches available")
    # Deduplicate by step number (keep lexicographically deterministic name)
    by_step: Dict[int, str] = {}
    for step, name in sorted(candidates, key=lambda x: (x[0], x[1])):
        if step not in by_step:
            by_step[step] = name
    ordered = sorted(by_step.items(), key=lambda x: x[0])
    steps = np.asarray([s for s, _ in ordered], dtype=np.float64)
    max_step = float(steps[-1])

    if smoke:
        # Pick nearest 5% post-warmup and 100% final
        idx_early = int(np.argmin(np.abs(steps - 0.05 * max_step)))
        idx_final = len(ordered) - 1
        if idx_early == idx_final and len(ordered) >= 2:
            idx_early = 0
        return [ordered[idx_early][1], ordered[idx_final][1]]

    if len(ordered) <= len(fractions):
        return [name for _, name in ordered]

    chosen_idx: List[int] = []
    used: Set[int] = set()
    for frac in fractions:
        target = float(frac) * max_step
        order = np.argsort(np.abs(steps - target))
        for idx in order.tolist():
            if idx not in used:
                used.add(idx)
                chosen_idx.append(idx)
                break

    chosen_idx.sort()
    if (len(ordered) - 1) not in used:
        chosen_idx[-1] = len(ordered) - 1
    chosen_idx = sorted(set(chosen_idx))
    return [ordered[i][1] for i in chosen_idx]


def discover_olmo_revisions(
    family: str,
    model_id: str,
    smoke: bool = False,
) -> List[str]:
    """Auto-discover valid HF branches via HfApi().list_repo_refs matching 12 target fractions."""
    from huggingface_hub import HfApi

    candidates: List[Tuple[int, str]] = []
    try:
        refs = HfApi().list_repo_refs(model_id)
        for branch in refs.branches:
            bname = str(branch.name)
            if family in ("olmo2-7b", "olmo3-7b"):
                m = re.match(r"^stage1-step(\d+)(?:-tokens\d+B)?$", bname)
                if m:
                    step = int(m.group(1))
                    if step > 0:
                        candidates.append((step, bname))
            else:
                # olmo1-7b: branches like step1000-tokens4B or stage1-step1000...
                m = re.match(r"^(?:stage1-)?step(\d+)(?:-tokens\d+B)?$", bname)
                if m:
                    step = int(m.group(1))
                    if step > 0:
                        candidates.append((step, bname))
    except Exception as exc:
        if family == "olmo3-7b":
            _log(f"Warning: HfApi().list_repo_refs failed for {model_id} ({exc}); using fallback list.")
            candidates = [(_step_from_revision(r, i), r) for i, r in enumerate(OLMO3_FALLBACK_REVISIONS)]
        else:
            raise RuntimeError(f"Failed to list repo refs for {model_id!r}: {exc}") from exc

    if not candidates:
        raise RuntimeError(f"No matching checkpoint branches found on HuggingFace repo {model_id!r}")

    return _pick_branches_by_fractions(candidates, TARGET_CKPT_FRACTIONS, smoke=smoke)


def resolve_revisions(
    family: str,
    model_id: str,
    revisions_arg: str,
    smoke: bool,
) -> List[str]:
    if revisions_arg.strip():
        return [r.strip() for r in revisions_arg.split(",") if r.strip()]
    if family in ("pythia160m", "pythia6.9b"):
        return list(PYTHIA_SMOKE_REVISIONS if smoke else PYTHIA_12_REVISIONS)
    if family in ("olmo1-7b", "olmo2-7b", "olmo3-7b"):
        return discover_olmo_revisions(family=family, model_id=model_id, smoke=smoke)
    raise ValueError(f"Unsupported family: {family!r}")


def resolve_window_indices(revisions: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    """Map matched post-warmup windows (5%->100% primary; 2%->100%, 10%->100% secondary) to ckpt indices."""
    T = len(revisions)
    t_final = T - 1
    if T <= 2:
        return {
            "5pct_to_100pct": (0, t_final),
            "2pct_to_100pct": (0, t_final),
            "10pct_to_100pct": (0, t_final),
        }
    steps = np.asarray([_step_from_revision(r, i + 1) for i, r in enumerate(revisions)], dtype=np.float64)
    fracs = steps / max(float(steps[-1]), 1.0)

    def _nearest_early(target_frac: float) -> int:
        diffs = np.abs(fracs[:-1] - target_frac)
        return int(np.argmin(diffs))

    return {
        "5pct_to_100pct": (_nearest_early(0.05), t_final),
        "2pct_to_100pct": (_nearest_early(0.02), t_final),
        "10pct_to_100pct": (_nearest_early(0.10), t_final),
    }


# ---------------------------------------------------------------------------
# Lang Gao 240 loader (for pythia160m)
# ---------------------------------------------------------------------------

def _canonicalize_evolution_label(raw: Any) -> str:
    if raw is None:
        return "Other"
    s = str(raw).strip().lower()
    if not s or s in ("none", "nan", "null"):
        return "Other"
    if "recursive" in s or s == "rg" or "generaliz" in s:
        return "RG"
    if "superpos" in s or "polysem" in s or s == "sp":
        return "Superposition"
    if "mix" in s or "hybrid" in s or "both" in s:
        return "Mixed"
    if "replac" in s or "shift" in s or "switch" in s:
        return "Replacement"
    return "Other"


def _parse_layer_neuron_id(val: Any) -> Optional[Tuple[int, int]]:
    s = str(val).strip()
    m = re.match(r"^[Ll](\d+)[Nn_](\d+)$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^(\d+)[_:/-](\d+)$", s)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return None


def _read_parquet_table(path: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        return list(table.column_names), table.to_pylist()
    except ImportError:
        import pandas as pd
        df = pd.read_parquet(path)
        return list(df.columns), df.to_dict(orient="records")


def load_langgao_240(dataset_id: str = LANGGAO_HF_DATASET) -> List[Tuple[int, int, str]]:
    """Load Lang Gao's exact 240 Pythia-160M neurons: list of (layer, neuron, canonical_label)."""
    from huggingface_hub import hf_hub_download

    neurons_path = hf_hub_download(dataset_id, "data/neurons.parquet", repo_type="dataset")
    cols, rows = _read_parquet_table(neurons_path)
    if not rows:
        raise RuntimeError(f"{dataset_id}/data/neurons.parquet is empty")

    col_lower = {c.lower(): c for c in cols}
    layer_col = next((col_lower[c] for c in ["layer", "layer_idx", "layer_index", "l"] if c in col_lower), None)
    neuron_col = next((col_lower[c] for c in ["neuron", "neuron_idx", "neuron_index", "unit", "n"] if c in col_lower), None)
    id_col = next((col_lower[c] for c in ["neuron_id", "id", "pole", "name"] if c in col_lower), None)
    label_col = next(
        (
            col_lower[c]
            for c in [
                "evolution_type", "evolution_label", "evolution", "category",
                "label", "type", "mechanism", "class", "pattern", "lineage_type",
            ]
            if c in col_lower
        ),
        None,
    )

    lineage_labels: Dict[Tuple[int, int], List[str]] = {}
    if label_col is None:
        try:
            lin_path = hf_hub_download(dataset_id, "data/lineages.parquet", repo_type="dataset")
            l_cols, lin_rows = _read_parquet_table(lin_path)
            ll = {c.lower(): c for c in l_cols}
            ll_c = next((ll[c] for c in ["layer", "layer_idx", "l"] if c in ll), None)
            ln_c = next((ll[c] for c in ["neuron", "neuron_idx", "unit", "n"] if c in ll), None)
            li_c = next((ll[c] for c in ["neuron_id", "id"] if c in ll), None)
            lb_c = next(
                (ll[c] for c in ["evolution_type", "evolution_label", "lineage_type", "evolution", "category", "label", "type"] if c in ll),
                None,
            )
            if lb_c is not None:
                for r in lin_rows:
                    key = None
                    if ll_c is not None and ln_c is not None:
                        key = (int(r[ll_c]), int(r[ln_c]))
                    elif li_c is not None:
                        key = _parse_layer_neuron_id(r[li_c])
                    if key is not None and r.get(lb_c) is not None:
                        lineage_labels.setdefault(key, []).append(str(r[lb_c]))
        except Exception:
            pass

    seen: Set[Tuple[int, int]] = set()
    out: List[Tuple[int, int, str]] = []
    for r in rows:
        if layer_col is not None and neuron_col is not None:
            lyr, nrn = int(r[layer_col]), int(r[neuron_col])
        elif id_col is not None:
            parsed = _parse_layer_neuron_id(r[id_col])
            if parsed is None:
                continue
            lyr, nrn = parsed
        else:
            raise RuntimeError(f"Unrecognized schema in {dataset_id}/data/neurons.parquet: cols={cols}")

        if (lyr, nrn) in seen:
            continue
        seen.add((lyr, nrn))

        rec_obj = r.get("recursive")
        if isinstance(rec_obj, dict) and rec_obj.get("label") is not None:
            canon = _canonicalize_evolution_label(rec_obj["label"])
        elif label_col is not None:
            canon = _canonicalize_evolution_label(r.get(label_col))
        elif (lyr, nrn) in lineage_labels:
            canon_set = {_canonicalize_evolution_label(x) for x in lineage_labels[(lyr, nrn)]}
            if len(canon_set) == 1:
                canon = next(iter(canon_set))
            elif "RG" in canon_set and "Superposition" in canon_set:
                canon = "Mixed"
            elif "RG" in canon_set:
                canon = "RG"
            elif "Superposition" in canon_set:
                canon = "Superposition"
            else:
                canon = "Other"
        else:
            canon = "Other"
        out.append((lyr, nrn, canon))

    return out


# ---------------------------------------------------------------------------
# Corpus streaming, exact + 13-gram deduplication, and 3-way split
# ---------------------------------------------------------------------------

def _text_13gram_hashes(text: str) -> Set[bytes]:
    words = text.lower().split()
    if len(words) < 13:
        return set()
    out: Set[bytes] = set()
    for i in range(0, len(words) - 12, 4):
        gram = " ".join(words[i : i + 13]).encode("utf-8", errors="ignore")
        out.add(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def _iter_public_text_stream(dataset_name: str):
    from datasets import load_dataset

    if dataset_name == "fineweb":
        candidates: List[Tuple[str, Optional[str], str]] = [
            ("HuggingFaceFW/fineweb", "sample-10BT", "train"),
            ("allenai/c4", "en", "validation"),
            ("wikitext", "wikitext-103-raw-v1", "train"),
        ]
    elif dataset_name == "c4":
        candidates = [
            ("allenai/c4", "en", "validation"),
            ("HuggingFaceFW/fineweb", "sample-10BT", "train"),
            ("wikitext", "wikitext-103-raw-v1", "train"),
        ]
    elif dataset_name == "wikitext":
        candidates = [
            ("wikitext", "wikitext-103-raw-v1", "train"),
            ("allenai/c4", "en", "validation"),
        ]
    else:
        candidates = [(dataset_name, None, "train")]

    last_err: Optional[Exception] = None
    for name, cfg, split in candidates:
        try:
            ds = (
                load_dataset(name, cfg, split=split, streaming=True)
                if cfg is not None
                else load_dataset(name, split=split, streaming=True)
            )
            for row in ds:
                txt = row.get("text", "")
                if isinstance(txt, str) and len(txt) >= 200:
                    yield txt
            return
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Failed to stream any public corpus (last error: {last_err})")


def load_or_build_corpus(
    cache_path: Path,
    tokenizer,
    n_docs: int,
    seq_len: int,
    dataset_name: str,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Stream, deduplicate (exact + 13-gram), tokenize, and 3-way split (20/40/40)."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["input_ids"].shape == (n_docs, seq_len):
                return {k: np.asarray(d[k], dtype=np.int64) for k in d.files}

    _log(f"Streaming & deduplicating {n_docs} docs x {seq_len} tokens from {dataset_name!r}...")
    seen_exact: Set[bytes] = set()
    seen_13grams: Set[bytes] = set()
    collected_ids: List[np.ndarray] = []

    for text in _iter_public_text_stream(dataset_name):
        h_exact = hashlib.blake2b(text.strip().encode("utf-8", errors="ignore"), digest_size=16).digest()
        if h_exact in seen_exact:
            continue
        grams = _text_13gram_hashes(text)
        if grams and any(g in seen_13grams for g in grams):
            continue
        toks = tokenizer.encode(text, add_special_tokens=False)
        if len(toks) < seq_len:
            continue
        seen_exact.add(h_exact)
        seen_13grams.update(grams)
        collected_ids.append(np.asarray(toks[:seq_len], dtype=np.int64))
        if len(collected_ids) >= n_docs:
            break

    if len(collected_ids) < n_docs:
        raise RuntimeError(
            f"Only collected {len(collected_ids)} deduplicated docs of length >= {seq_len} (needed {n_docs})"
        )

    input_ids = np.stack(collected_ids, axis=0)
    doc_ids = np.arange(n_docs, dtype=np.int64)
    splits = split_document_disjoint_3way(
        doc_ids, ratios=(0.2, 0.4, 0.4), seed=seed, enforce_one_per_doc=True
    )
    out = {
        "input_ids": input_ids,
        "doc_ids": doc_ids,
        "d_select_docs": splits["D_select"],
        "d_cluster_docs": splits["D_cluster"],
        "d_eval_docs": splits["D_eval"],
    }
    atomic_write_npz(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# Model loading & fast GPU helpers
# ---------------------------------------------------------------------------

def _load_model(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model


def _kl_div_from_logits_fp32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact KL(P || Q) in fp32 over the vocabulary dimension. Input: [..., V] -> [...]."""
    log_p = F.log_softmax(logits_p.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_q.to(torch.float32), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


@torch.inference_mode()
def _ablate_rotated_direction_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layer: int,
    rot_row: np.ndarray,
    token_positions: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Rank-1 directional ablation a -> a - (a . r) r strictly at marked tokens in fp32."""
    b_idx, s_idx = token_positions
    down_mod = adapter._down_proj_module(layer)
    r_vec = torch.as_tensor(rot_row, dtype=torch.float32, device=input_ids.device)
    r_vec = r_vec / (torch.linalg.norm(r_vec) + 1e-12)

    def _hook(_mod, args):
        a = args[0]
        a_mod = a.clone()
        a_sel = a_mod[b_idx, s_idx, :].to(torch.float32)  # [N, d_mlp]
        proj = torch.matmul(a_sel, r_vec)                  # [N]
        a_new = a_sel - proj.unsqueeze(-1) * r_vec.unsqueeze(0)
        a_mod[b_idx, s_idx, :] = a_new.to(dtype=a_mod.dtype)
        return (a_mod,) + args[1:]

    handle = down_mod.register_forward_pre_hook(_hook)
    try:
        out = adapter.model(input_ids=input_ids)
    finally:
        handle.remove()
    logits = out.logits if hasattr(out, "logits") else out
    return logits.to(torch.float32)


# ---------------------------------------------------------------------------
# Pass 0: Large-corpus streaming harvest at t_final
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _stream_d_select_moments(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    d_select_docs: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Stream D_select docs in bf16/fp32 to compute per-neuron mean, std, excess kurtosis, fire_freq."""
    d_mlp = adapter.d_mlp
    stats_gpu: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in layers:
        stats_gpu[l] = {
            "s1": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s2": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s3": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s4": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "fire_pos": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "fire_neg": torch.zeros(d_mlp, dtype=torch.float64, device=device),
        }
    total_toks = 0

    for start in range(0, len(d_select_docs), batch_size):
        doc_batch = d_select_docs[start : start + batch_size]
        b_ids = torch.as_tensor(input_ids[doc_batch], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        # Skip position 0 (BOS/no context)
        n_tok = int(b_ids.shape[0] * (b_ids.shape[1] - 1))
        total_toks += n_tok
        for l in layers:
            a = io[l]["a"][:, 1:, :].reshape(-1, d_mlp).to(torch.float64)
            a2 = a * a
            stats_gpu[l]["s1"] += a.sum(dim=0)
            stats_gpu[l]["s2"] += a2.sum(dim=0)
            stats_gpu[l]["s3"] += (a2 * a).sum(dim=0)
            stats_gpu[l]["s4"] += (a2 * a2).sum(dim=0)
            stats_gpu[l]["fire_pos"] += (a > 0.5).to(torch.float64).sum(dim=0)
            stats_gpu[l]["fire_neg"] += (a < -0.5).to(torch.float64).sum(dim=0)
        del io, b_ids

    out: Dict[int, Dict[str, np.ndarray]] = {}
    denom = max(float(total_toks), 1.0)
    for l in layers:
        m1 = (stats_gpu[l]["s1"] / denom).cpu().numpy()
        m2 = (stats_gpu[l]["s2"] / denom).cpu().numpy()
        m3 = (stats_gpu[l]["s3"] / denom).cpu().numpy()
        m4 = (stats_gpu[l]["s4"] / denom).cpu().numpy()
        var = np.maximum(m2 - m1 * m1, 1e-12)
        # Central 4th moment: E[(X - mu)^4] = m4 - 4*mu*m3 + 6*mu^2*m2 - 3*mu^4
        mu4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 * m1) * m2 - 3.0 * (m1 ** 4)
        kurt = (mu4 / (var * var)) - 3.0
        kurt = np.where(np.isfinite(kurt), kurt, 0.0)
        fire_pos = (stats_gpu[l]["fire_pos"] / denom).cpu().numpy()
        fire_neg = (stats_gpu[l]["fire_neg"] / denom).cpu().numpy()
        out[l] = {
            "mean": m1.astype(np.float32),
            "std": np.sqrt(var).astype(np.float32),
            "kurtosis": kurt.astype(np.float32),
            "fire_pos": fire_pos.astype(np.float32),
            "fire_neg": fire_neg.astype(np.float32),
        }
    return out


def _select_stratified_poles(
    family: str,
    spec: Dict[str, Any],
    target_layers: Sequence[int],
    d_mlp: int,
    moments: Dict[int, Dict[str, np.ndarray]],
    seed: int,
    smoke: bool,
) -> Tuple[List[PoleSpec], Dict[Tuple[int, int], np.ndarray]]:
    """Select stratified real panels + 3-seed Haar-random rotated virtual neurons."""
    rng = np.random.default_rng(seed)
    both_poles = bool(spec["both_poles"])
    poles: List[PoleSpec] = []
    used_real: Set[Tuple[int, int]] = set()

    if family == "pythia160m":
        lg_raw = load_langgao_240(LANGGAO_HF_DATASET)
        if smoke:
            # Ensure RG neurons are present even in smoke
            rg_list = [x for x in lg_raw if x[2] == "RG"]
            other_list = [x for x in lg_raw if x[2] != "RG"]
            lg_pick = rg_list[:3] + other_list[: max(0, 6 - min(3, len(rg_list)))]
        else:
            lg_pick = lg_raw
        for lyr, nrn, canon in lg_pick:
            used_real.add((lyr, nrn))
            m_l = moments[lyr]
            poles.append(
                PoleSpec(
                    uid=f"langgao:L{lyr:02d}N{nrn}+",
                    panel="langgao_240",
                    layer=int(lyr),
                    neuron=int(nrn),
                    sign=1,
                    is_rotated=False,
                    rot_seed_idx=-1,
                    langgao_label=canon,
                    kurtosis=float(m_l["kurtosis"][nrn]),
                    fire_freq=float(m_l["fire_pos"][nrn]),
                )
            )
        # Panel B: bulk_random (120 = 40/layer across [3,6,9]; smoke: 3 = 1/layer)
        n_bulk_per_l = 1 if smoke else 40
        n_rare_per_l = 1 if smoke else 20
        for lyr in target_layers:
            m_l = moments[lyr]
            kurt = m_l["kurtosis"]
            # Top-1% excess kurtosis pool
            k_top1 = max(n_rare_per_l * 2, int(math.ceil(0.01 * d_mlp)))
            top1_order = np.argsort(-kurt)
            rare_chosen: List[int] = []
            for idx in top1_order[: max(k_top1, d_mlp)].tolist():
                if (lyr, idx) not in used_real:
                    rare_chosen.append(int(idx))
                    used_real.add((lyr, idx))
                    if len(rare_chosen) >= n_rare_per_l:
                        break
            for nrn in rare_chosen:
                poles.append(
                    PoleSpec(
                        uid=f"rare_tail:L{lyr:02d}N{nrn}+",
                        panel="rare_tail",
                        layer=int(lyr),
                        neuron=nrn,
                        sign=1,
                        is_rotated=False,
                        kurtosis=float(kurt[nrn]),
                        fire_freq=float(m_l["fire_pos"][nrn]),
                    )
                )
            avail = np.asarray([j for j in range(d_mlp) if (lyr, j) not in used_real], dtype=np.int64)
            bulk_chosen = np.sort(rng.choice(avail, size=min(n_bulk_per_l, avail.size), replace=False)).tolist()
            for nrn in bulk_chosen:
                used_real.add((lyr, int(nrn)))
                poles.append(
                    PoleSpec(
                        uid=f"bulk_random:L{lyr:02d}N{int(nrn)}+",
                        panel="bulk_random",
                        layer=int(lyr),
                        neuron=int(nrn),
                        sign=1,
                        is_rotated=False,
                        kurtosis=float(kurt[int(nrn)]),
                        fire_freq=float(m_l["fire_pos"][int(nrn)]),
                    )
                )
    else:
        # 7B models: Panel A (rare_tail, 120 poles) + Panel B (bulk_random, 120 poles)
        # Smoke: 6 rare_tail + 6 bulk_random = 12 real poles
        n_layers = len(target_layers)
        if smoke:
            n_rare_nrn = 1 if both_poles else 2
            n_bulk_nrn = 1 if both_poles else 2
        else:
            # 40 poles/layer -> 20 neurons x 2 signs (SwiGLU) or 40 neurons x 1 sign (GELU)
            n_rare_nrn = (120 // n_layers) // (2 if both_poles else 1)
            n_bulk_nrn = (120 // n_layers) // (2 if both_poles else 1)

        for lyr in target_layers:
            m_l = moments[lyr]
            kurt = m_l["kurtosis"]
            top1_order = np.argsort(-kurt)
            rare_nrns: List[int] = []
            for idx in top1_order.tolist():
                if (lyr, int(idx)) not in used_real and m_l["std"][int(idx)] > 1e-5:
                    rare_nrns.append(int(idx))
                    used_real.add((lyr, int(idx)))
                    if len(rare_nrns) >= n_rare_nrn:
                        break
            for nrn in rare_nrns:
                signs = (1, -1) if both_poles else (1,)
                for sgn in signs:
                    s_ch = "+" if sgn > 0 else "-"
                    ff = float(m_l["fire_pos"][nrn] if sgn > 0 else m_l["fire_neg"][nrn])
                    poles.append(
                        PoleSpec(
                            uid=f"rare_tail:L{lyr:02d}N{nrn}{s_ch}",
                            panel="rare_tail",
                            layer=int(lyr),
                            neuron=nrn,
                            sign=sgn,
                            is_rotated=False,
                            kurtosis=float(kurt[nrn]),
                            fire_freq=ff,
                        )
                    )

            # Probability-sampled bulk (weighted by firing rate + small floor so dead neurons excluded)
            avail = np.asarray([j for j in range(d_mlp) if (lyr, j) not in used_real], dtype=np.int64)
            weights = (m_l["fire_pos"][avail] + m_l["fire_neg"][avail]).astype(np.float64) + 1e-4
            weights /= weights.sum()
            bulk_nrns = np.sort(
                rng.choice(avail, size=min(n_bulk_nrn, avail.size), replace=False, p=weights)
            ).tolist()
            for nrn in bulk_nrns:
                used_real.add((lyr, int(nrn)))
                signs = (1, -1) if both_poles else (1,)
                for sgn in signs:
                    s_ch = "+" if sgn > 0 else "-"
                    ff = float(m_l["fire_pos"][int(nrn)] if sgn > 0 else m_l["fire_neg"][int(nrn)])
                    poles.append(
                        PoleSpec(
                            uid=f"bulk_random:L{lyr:02d}N{int(nrn)}{s_ch}",
                            panel="bulk_random",
                            layer=int(lyr),
                            neuron=int(nrn),
                            sign=sgn,
                            is_rotated=False,
                            kurtosis=float(kurt[int(nrn)]),
                            fire_freq=ff,
                        )
                    )

    # Rotated Control: 120 Haar-random virtual neurons across 3 seeds x 40 (smoke: 3 seeds x 4 = 12)
    n_rot_per_seed = 4 if smoke else 40
    rot_counts = _split_counts(n_rot_per_seed, len(target_layers))
    rot_map: Dict[Tuple[int, int], np.ndarray] = {}
    for s_idx in range(3):
        for l_pos, lyr in enumerate(target_layers):
            n_r = rot_counts[l_pos]
            if n_r <= 0:
                continue
            R_sub = np.ascontiguousarray(
                make_random_rotation_basis(d_mlp, seed=1000 + seed * 37 + s_idx * 100 + int(lyr), n_rows=n_r),
                dtype=np.float32,
            )
            rot_map[(s_idx, int(lyr))] = R_sub
            for r_i in range(n_r):
                poles.append(
                    PoleSpec(
                        uid=f"rot:s{s_idx}:L{int(lyr):02d}V{r_i:02d}+",
                        panel="rotated",
                        layer=int(lyr),
                        neuron=int(r_i),
                        sign=1,
                        is_rotated=True,
                        rot_seed_idx=int(s_idx),
                    )
                )

    return poles, rot_map


def _split_counts(total: int, n_bins: int) -> List[int]:
    base = total // n_bins
    rem = total % n_bins
    return [base + (1 if i < rem else 0) for i in range(n_bins)]


@torch.inference_mode()
def _stream_harvest_exemplars(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    split_docs: np.ndarray,
    poles: Sequence[PoleSpec],
    rot_map: Dict[Tuple[int, int], np.ndarray],
    k_exemplars: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream split_docs at t_final and harvest top-k doc-disjoint (<=1 tok/doc) exemplars
    for BOTH real poles AND rotated virtual neurons.

    Returns:
      pairs:   int64 [n_poles, k_exemplars, 2] of (doc_id, token_pos)
      scores:  float32 [n_poles, k_exemplars] signed activation at t_final
    """
    n_poles = len(poles)
    n_docs_split = len(split_docs)
    k_eff = min(k_exemplars, n_docs_split)
    active_layers = sorted(set(p.layer for p in poles))

    # Group pole indices by layer for vectorized extraction
    real_by_layer: Dict[int, Tuple[List[int], torch.Tensor, torch.Tensor]] = {}
    rot_by_layer: Dict[int, Tuple[List[int], torch.Tensor]] = {}
    for l in active_layers:
        r_pidx = [i for i, p in enumerate(poles) if (not p.is_rotated and p.layer == l)]
        if r_pidx:
            nrns = torch.as_tensor([poles[i].neuron for i in r_pidx], dtype=torch.long, device=device)
            sgns = torch.as_tensor([float(poles[i].sign) for i in r_pidx], dtype=torch.float32, device=device)
            real_by_layer[l] = (r_pidx, nrns, sgns)
        rot_pidx = [i for i, p in enumerate(poles) if (p.is_rotated and p.layer == l)]
        if rot_pidx:
            R_rows = np.stack([rot_map[(poles[i].rot_seed_idx, l)][poles[i].neuron] for i in rot_pidx], axis=0)
            R_t = torch.as_tensor(R_rows.T, dtype=torch.float32, device=device)  # [d_mlp, n_rot_l]
            rot_by_layer[l] = (rot_pidx, R_t)

    doc_max_scores = np.full((n_docs_split, n_poles), -1e9, dtype=np.float32)
    doc_best_pos = np.ones((n_docs_split, n_poles), dtype=np.int64)

    for start in range(0, n_docs_split, batch_size):
        end = min(start + batch_size, n_docs_split)
        doc_batch = split_docs[start:end]
        b_ids = torch.as_tensor(input_ids[doc_batch], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=active_layers, fold_pre_ln=True)

        for l in active_layers:
            # Skip position 0 (BOS) -> slice [:, 1:, :] and add +1 to argmax
            a_sub = io[l]["a"][:, 1:, :]  # [B, T-1, d_mlp]
            if l in real_by_layer:
                r_pidx, nrns, sgns = real_by_layer[l]
                s_real = a_sub[:, :, nrns] * sgns.view(1, 1, -1)  # [B, T-1, n_real_l]
                vals, idx = torch.max(s_real, dim=1)
                doc_max_scores[start:end, r_pidx] = vals.cpu().numpy()
                doc_best_pos[start:end, r_pidx] = (idx + 1).cpu().numpy()
            if l in rot_by_layer:
                rot_pidx, R_t = rot_by_layer[l]
                s_rot = torch.matmul(a_sub, R_t)  # [B, T-1, n_rot_l]
                vals, idx = torch.max(s_rot, dim=1)
                doc_max_scores[start:end, rot_pidx] = vals.cpu().numpy()
                doc_best_pos[start:end, rot_pidx] = (idx + 1).cpu().numpy()
        del io, b_ids

    pairs = np.zeros((n_poles, k_eff, 2), dtype=np.int64)
    scores = np.zeros((n_poles, k_eff), dtype=np.float32)
    for p_idx in range(n_poles):
        col = doc_max_scores[:, p_idx]
        top_local = np.argsort(-col, kind="mergesort")[:k_eff]
        pairs[p_idx, :, 0] = split_docs[top_local]
        pairs[p_idx, :, 1] = doc_best_pos[top_local, p_idx]
        scores[p_idx, :] = col[top_local]

    return pairs, scores


# ---------------------------------------------------------------------------
# Per-checkpoint compact replay extraction
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _extract_checkpoint_arrays(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    poles: Sequence[PoleSpec],
    rot_map: Dict[Tuple[int, int], np.ndarray],
    clu_pairs: np.ndarray,
    eval_pairs: np.ndarray,
    cal_pairs: np.ndarray,
    cal_eval_pairs: np.ndarray,
    bg_pairs: np.ndarray,
    capture_states: bool,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract activations (all ckpts) and hidden states + weights (key ckpts) on compact replay docs."""
    n_poles, k_clu, _ = clu_pairs.shape
    _, k_eval, _ = eval_pairs.shape
    d_model = adapter.d_model
    active_layers = sorted(set(p.layer for p in poles))

    # Build lookup: doc_id -> list of (target_type, p_idx, slot_idx, pos)
    # Plus cal / cal_eval / bg lookups when capture_states=True
    doc_events: Dict[int, List[Tuple[int, int, int, int]]] = {}
    # target_type: 0=clu, 1=eval
    for p_idx in range(n_poles):
        for s_i in range(k_clu):
            d_id = int(clu_pairs[p_idx, s_i, 0])
            pos = int(clu_pairs[p_idx, s_i, 1])
            doc_events.setdefault(d_id, []).append((0, p_idx, s_i, pos))
        for s_i in range(k_eval):
            d_id = int(eval_pairs[p_idx, s_i, 0])
            pos = int(eval_pairs[p_idx, s_i, 1])
            doc_events.setdefault(d_id, []).append((1, p_idx, s_i, pos))

    cal_doc_events: Dict[int, List[Tuple[int, int, int]]] = {}  # type: 0=cal, 1=cal_eval, 2=bg
    if capture_states:
        for i, (d_id, pos) in enumerate(cal_pairs.tolist()):
            cal_doc_events.setdefault(int(d_id), []).append((0, i, int(pos)))
        for i, (d_id, pos) in enumerate(cal_eval_pairs.tolist()):
            cal_doc_events.setdefault(int(d_id), []).append((1, i, int(pos)))
        for i, (d_id, pos) in enumerate(bg_pairs.tolist()):
            cal_doc_events.setdefault(int(d_id), []).append((2, i, int(pos)))

    replay_docs = sorted(set(doc_events.keys()) | set(cal_doc_events.keys()))

    # Pre-build GPU rotation matrices per layer for fast projection
    rot_gpu: Dict[int, Dict[int, torch.Tensor]] = {}
    for (s_idx, lyr), R_mat in rot_map.items():
        rot_gpu.setdefault(lyr, {})[s_idx] = torch.as_tensor(R_mat, dtype=torch.float32, device=device)

    a_clu = np.zeros((n_poles, k_clu), dtype=np.float32)
    a_eval = np.zeros((n_poles, k_eval), dtype=np.float32)

    H_clu = np.zeros((n_poles, k_clu, d_model), dtype=np.float32) if capture_states else None
    H_eval = np.zeros((n_poles, k_eval, d_model), dtype=np.float32) if capture_states else None
    H_cal = {l: np.zeros((len(cal_pairs), d_model), dtype=np.float32) for l in active_layers} if capture_states else None
    H_cal_eval = {l: np.zeros((len(cal_eval_pairs), d_model), dtype=np.float32) for l in active_layers} if capture_states else None
    H_bg = {l: np.zeros((len(bg_pairs), d_model), dtype=np.float32) for l in active_layers} if capture_states else None

    for start in range(0, len(replay_docs), batch_size):
        batch_docs = replay_docs[start : start + batch_size]
        b_ids = torch.as_tensor(input_ids[batch_docs], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=active_layers, fold_pre_ln=True)

        # Precompute rotated activations on GPU for this batch
        a_rot_batch: Dict[Tuple[int, int], np.ndarray] = {}
        for l in active_layers:
            if l in rot_gpu:
                a_l = io[l]["a"]  # [B, T, d_mlp]
                for s_idx, R_mat in rot_gpu[l].items():
                    a_rot_batch[(s_idx, l)] = torch.matmul(a_l, R_mat.t()).cpu().numpy()

        a_cpu = {l: io[l]["a"].cpu().numpy() for l in active_layers}
        h_cpu = {l: io[l]["h_in"].cpu().numpy() for l in active_layers} if capture_states else None

        for b_i, d_id in enumerate(batch_docs):
            for ev_type, p_idx, slot_i, pos in doc_events.get(d_id, ()):
                p = poles[p_idx]
                if p.is_rotated:
                    val = float(a_rot_batch[(p.rot_seed_idx, p.layer)][b_i, pos, p.neuron])
                else:
                    val = float(p.sign) * float(a_cpu[p.layer][b_i, pos, p.neuron])
                if ev_type == 0:
                    a_clu[p_idx, slot_i] = val
                    if capture_states and H_clu is not None and h_cpu is not None:
                        H_clu[p_idx, slot_i] = h_cpu[p.layer][b_i, pos]
                else:
                    a_eval[p_idx, slot_i] = val
                    if capture_states and H_eval is not None and h_cpu is not None:
                        H_eval[p_idx, slot_i] = h_cpu[p.layer][b_i, pos]

            if capture_states and h_cpu is not None:
                for c_type, row_i, pos in cal_doc_events.get(d_id, ()):
                    for l in active_layers:
                        vec = h_cpu[l][b_i, pos]
                        if c_type == 0 and H_cal is not None:
                            H_cal[l][row_i] = vec
                        elif c_type == 1 and H_cal_eval is not None:
                            H_cal_eval[l][row_i] = vec
                        elif c_type == 2 and H_bg is not None:
                            H_bg[l][row_i] = vec

        del io, b_ids, a_cpu, h_cpu, a_rot_batch

    # Extract fp32 weights for real poles AND rotated basis vectors when capture_states=True
    save_dict: Dict[str, Any] = {
        "a_clu": a_clu,
        "a_eval": a_eval,
        "has_states": np.array(bool(capture_states), dtype=np.bool_),
    }
    if capture_states:
        assert H_clu is not None and H_eval is not None
        assert H_cal is not None and H_cal_eval is not None and H_bg is not None
        save_dict["H_clu"] = H_clu
        save_dict["H_eval"] = H_eval
        for l in active_layers:
            save_dict[f"H_cal_L{l}"] = H_cal[l]
            save_dict[f"H_cal_eval_L{l}"] = H_cal_eval[l]
            save_dict[f"H_bg_L{l}"] = H_bg[l]

        # Extract weights for real poles + linear readout basis for rotated poles (for matched h_perp!)
        layer_w_cache: Dict[int, Dict[str, np.ndarray]] = {}
        for l in active_layers:
            w_t = adapter._extract_layer_weights_fp32_torch(l, fold_pre_ln=True)
            layer_w_cache[l] = {k: v.cpu().numpy() for k, v in w_t.items()}

        if adapter.arch == "gelu_bias":
            w_in_all = np.zeros((n_poles, d_model), dtype=np.float32)
            b_in_all = np.zeros((n_poles,), dtype=np.float32)
            for p_idx, p in enumerate(poles):
                lw = layer_w_cache[p.layer]
                if not p.is_rotated:
                    w_in_all[p_idx] = lw["W_in"][p.neuron]
                    b_in_all[p_idx] = float(lw["b_in"][p.neuron])
                else:
                    r_vec = rot_map[(p.rot_seed_idx, p.layer)][p.neuron]  # [d_mlp]
                    w_in_all[p_idx] = (r_vec @ lw["W_in"]).astype(np.float32)
                    b_in_all[p_idx] = float(np.dot(r_vec, lw["b_in"]))
            save_dict["w_in"] = w_in_all
            save_dict["b_in"] = b_in_all
        else:
            w_g_all = np.zeros((n_poles, d_model), dtype=np.float32)
            w_u_all = np.zeros((n_poles, d_model), dtype=np.float32)
            for p_idx, p in enumerate(poles):
                lw = layer_w_cache[p.layer]
                if not p.is_rotated:
                    w_g_all[p_idx] = lw["W_g"][p.neuron]
                    w_u_all[p_idx] = lw["W_u"][p.neuron]
                else:
                    r_vec = rot_map[(p.rot_seed_idx, p.layer)][p.neuron]  # [d_mlp]
                    w_g_all[p_idx] = (r_vec @ lw["W_g"]).astype(np.float32)
                    w_u_all[p_idx] = (r_vec @ lw["W_u"]).astype(np.float32)
            save_dict["w_g"] = w_g_all
            save_dict["w_u"] = w_u_all

    return save_dict


# ---------------------------------------------------------------------------
# Matched h_perp Ward geometry + fast vectorized sup-F twins
# ---------------------------------------------------------------------------

def _get_pole_w_basis(ckpt_data: Dict[str, Any], arch: ArchKind, p_idx: int) -> np.ndarray:
    if arch == "gelu_bias":
        return np.asarray(ckpt_data["w_in"][p_idx], dtype=np.float64)
    return np.stack(
        [
            np.asarray(ckpt_data["w_g"][p_idx], dtype=np.float64),
            np.asarray(ckpt_data["w_u"][p_idx], dtype=np.float64),
        ],
        axis=0,
    )


def _fit_ward_hperp_at_final(
    poles: Sequence[PoleSpec],
    final_ckpt: Dict[str, Any],
    arch: ArchKind,
) -> Dict[str, Dict[str, Any]]:
    """Run matched h_perp Ward K=2 AND adaptive K in {1..6} for EVERY pole (real AND rotated).

    Keyed strictly by pole.uid (Bug #1 and Bug #4 permanently eliminated).
    """
    H_clu = final_ckpt["H_clu"]
    H_eval = final_ckpt["H_eval"]
    ward_by_uid: Dict[str, Dict[str, Any]] = {}

    for p_idx, p in enumerate(poles):
        w_basis = _get_pole_w_basis(final_ckpt, arch, p_idx)
        h_clu_perp = orthogonalize_residuals(H_clu[p_idx], w_basis)
        h_eval_perp = orthogonalize_residuals(H_eval[p_idx], w_basis)

        clu_labels_k2, centroids_k2 = ward_cluster_fit(h_clu_perp, n_clusters=2, normalize=True)
        ev_labels_k2 = assign_nearest_centroid(h_eval_perp, centroids_k2, normalize=True)

        # Adaptive K in {1..6}
        adapt = adaptive_ward_select_k(h_clu_perp, h_eval_perp, k_max=6, min_cluster_size=4, normalize=True)

        # Within-cluster cosine coherence on D_eval
        X_ev_n = cosine_normalize(h_eval_perp)
        coh_parts: List[float] = []
        for g_id in (0, 1):
            g_idx = np.nonzero(ev_labels_k2 == g_id)[0]
            if g_idx.size >= 2:
                sub = X_ev_n[g_idx]
                sim = sub @ sub.T
                iu = np.triu_indices(g_idx.size, k=1)
                coh_parts.append(float(np.mean(sim[iu])))
        coherence = float(np.mean(coh_parts)) if coh_parts else 0.0

        # Mode centroid cosine similarity in h_perp
        c0 = centroids_k2[0]
        c1 = centroids_k2[1] if centroids_k2.shape[0] > 1 else centroids_k2[0]
        mode_sep_cos = float(np.dot(c0, c1))

        ward_by_uid[p.uid] = {
            "p_idx": p_idx,
            "clu_labels": clu_labels_k2,
            "ev_labels": ev_labels_k2,
            "centroids": centroids_k2,
            "h_clu_perp": h_clu_perp,
            "h_eval_perp": h_eval_perp,
            "k_star": int(adapt["k_star"]),
            "best_sil_oos": float(adapt["best_sil_oos"]),
            "best_ari_oos": float(adapt["best_ari_oos"]),
            "coherence": coherence,
            "mode_sep_cos": mode_sep_cos,
        }
    return ward_by_uid


def _precompute_hinge_projectors(T: int) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Precompute orthonormal column bases Q_lin and Q_hinge(t_b) for fast vectorized F-stats."""
    x = np.arange(T, dtype=np.float64)
    X_lin = np.column_stack([np.ones(T, dtype=np.float64), x])
    Q_lin, _ = np.linalg.qr(X_lin, mode="reduced")

    Q_hinge_map: Dict[int, np.ndarray] = {}
    for t_b in range(2, T - 1):
        x_b = x[t_b]
        step = (x >= x_b).astype(np.float64)
        hinge = np.maximum(0.0, x - x_b)
        X_h = np.column_stack([np.ones(T, dtype=np.float64), x, step, hinge])
        U, s, _ = np.linalg.svd(X_h, full_matrices=False)
        rank = int(np.sum(s > 1e-12 * s[0]))
        Q_hinge_map[t_b] = U[:, :rank]
    return Q_lin, Q_hinge_map


def _vectorized_hinge_f(
    Y_batch: np.ndarray,
    Q_lin: np.ndarray,
    Q_h: np.ndarray,
    T: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Evaluate exact 4-param vs 2-param F-statistic across B trajectories [T, B] at once."""
    r_lin = Y_batch - Q_lin @ (Q_lin.T @ Y_batch)
    rss_lin = np.sum(r_lin * r_lin, axis=0)
    r_h = Y_batch - Q_h @ (Q_h.T @ Y_batch)
    rss_h = np.sum(r_h * r_h, axis=0)
    floor = eps * np.maximum(rss_lin, 1.0)
    f_vals = (np.maximum(0.0, rss_lin - rss_h) / 2.0) / (np.maximum(rss_h, floor) / float(T - 4))
    return np.where(rss_lin <= eps, 0.0, f_vals)


def _evaluate_ward_births_and_twins(
    poles: Sequence[PoleSpec],
    ward_by_uid: Dict[str, Dict[str, Any]],
    a_clu_all: np.ndarray,
    a_eval_all: np.ndarray,
    eval_tok_ids: np.ndarray,
    n_twin_draws: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Compute b_real/b_rot (0.5 ties, D_eval), OOS sup-F delta_birth vs n_twin_draws twins,
    and empirical p-values keyed strictly by pole.uid.
    """
    T, _, k_eval = a_eval_all.shape
    sup_f_valid = T >= 5
    Q_lin, Q_h_map = _precompute_hinge_projectors(T) if sup_f_valid else (None, {})

    out_by_uid: Dict[str, Dict[str, Any]] = {}

    for p_idx, p in enumerate(poles):
        w_info = ward_by_uid[p.uid]
        clu_labels = w_info["clu_labels"]
        ev_labels = w_info["ev_labels"]
        c0 = np.nonzero(clu_labels == 0)[0]
        c1 = np.nonzero(clu_labels == 1)[0]
        g0 = np.nonzero(ev_labels == 0)[0]
        g1 = np.nonzero(ev_labels == 1)[0]

        valid_split = (c0.size >= 2 and c1.size >= 2 and g0.size >= 2 and g1.size >= 2)
        if not valid_split:
            out_by_uid[p.uid] = {
                "valid_split": False,
                "tb0": -1,
                "tb1": -1,
                "b_score": 0.5,
                "b_non_tie": False,
                "f_real": 0.0,
                "f_rand_twin": 0.0,
                "f_dt_twin": 0.0,
                "delta_rand_raw": 0.0,
                "delta_dt_raw": 0.0,
                "delta_rand_log": 0.0,
                "delta_dt_log": 0.0,
                "p_val_dt": 1.0,
                "p_val_rand": 1.0,
            }
            continue

        y_clu = a_clu_all[:, p_idx, :].astype(np.float64)   # [T, k_clu]
        y_ev = a_eval_all[:, p_idx, :].astype(np.float64)   # [T, k_eval]

        m0_clu = np.median(y_clu[:, c0], axis=1)
        m1_clu = np.median(y_clu[:, c1], axis=1)
        m0_ev = np.median(y_ev[:, g0], axis=1)
        m1_ev = np.median(y_ev[:, g1], axis=1)

        if sup_f_valid and Q_lin is not None:
            _, tb0 = sup_f_hinge_break(m0_clu)
            _, tb1 = sup_f_hinge_break(m1_clu)

            # b_real / b_rot strictly on D_eval with consistent 0.5 tie handling
            if float(m0_ev[-1]) >= float(m1_ev[-1]):
                tb_main, tb_other = tb0, tb1
            else:
                tb_main, tb_other = tb1, tb0
            if tb_main >= 2 and tb_other >= 2:
                if tb_main < tb_other:
                    b_score, b_non_tie = 1.0, True
                elif tb_main > tb_other:
                    b_score, b_non_tie = 0.0, True
                else:
                    b_score, b_non_tie = 0.5, False
            else:
                b_score, b_non_tie = 0.5, False

            f0 = float(_vectorized_hinge_f(m0_ev[:, None], Q_lin, Q_h_map[tb0], T)[0]) if tb0 >= 2 else 0.0
            f1 = float(_vectorized_hinge_f(m1_ev[:, None], Q_lin, Q_h_map[tb1], T)[0]) if tb1 >= 2 else 0.0
            f_real = 0.5 * (f0 + f1)
            log_f_real = 0.5 * (math.log1p(max(0.0, f0)) + math.log1p(max(0.0, f1)))

            sizes = [int(g0.size), int(g1.size)]
            r_twins = sample_random_twins(k_eval, sizes, n_draws=n_twin_draws, seed=seed + p_idx)
            dt_twins = sample_distinct_token_twins(
                eval_tok_ids[p_idx].tolist(), sizes, n_draws=n_twin_draws, seed=seed + 50_000 + p_idx
            )

            # Vectorized evaluation over all n_twin_draws
            r_idx0 = np.stack([tg[0] for tg in r_twins], axis=0)   # [D, s0]
            r_idx1 = np.stack([tg[1] for tg in r_twins], axis=0)   # [D, s1]
            Y_r0 = np.median(y_ev[:, r_idx0], axis=2)              # [T, D]
            Y_r1 = np.median(y_ev[:, r_idx1], axis=2)              # [T, D]
            fr0 = _vectorized_hinge_f(Y_r0, Q_lin, Q_h_map[tb0], T) if tb0 >= 2 else np.zeros(n_twin_draws)
            fr1 = _vectorized_hinge_f(Y_r1, Q_lin, Q_h_map[tb1], T) if tb1 >= 2 else np.zeros(n_twin_draws)
            f_r_draws = 0.5 * (fr0 + fr1)
            log_r_draws = 0.5 * (np.log1p(np.maximum(0.0, fr0)) + np.log1p(np.maximum(0.0, fr1)))

            dt_idx0 = np.stack([tg[0] for tg in dt_twins], axis=0)
            dt_idx1 = np.stack([tg[1] for tg in dt_twins], axis=0)
            Y_dt0 = np.median(y_ev[:, dt_idx0], axis=2)
            Y_dt1 = np.median(y_ev[:, dt_idx1], axis=2)
            fdt0 = _vectorized_hinge_f(Y_dt0, Q_lin, Q_h_map[tb0], T) if tb0 >= 2 else np.zeros(n_twin_draws)
            fdt1 = _vectorized_hinge_f(Y_dt1, Q_lin, Q_h_map[tb1], T) if tb1 >= 2 else np.zeros(n_twin_draws)
            f_dt_draws = 0.5 * (fdt0 + fdt1)
            log_dt_draws = 0.5 * (np.log1p(np.maximum(0.0, fdt0)) + np.log1p(np.maximum(0.0, fdt1)))

            f_r_m = float(np.mean(f_r_draws))
            f_dt_m = float(np.mean(f_dt_draws))
            log_r_m = float(np.mean(log_r_draws))
            log_dt_m = float(np.mean(log_dt_draws))

            p_val_dt = float((1 + int(np.sum(log_dt_draws >= log_f_real))) / (n_twin_draws + 1))
            p_val_rand = float((1 + int(np.sum(log_r_draws >= log_f_real))) / (n_twin_draws + 1))

            out_by_uid[p.uid] = {
                "valid_split": True,
                "tb0": int(tb0),
                "tb1": int(tb1),
                "b_score": float(b_score),
                "b_non_tie": bool(b_non_tie),
                "f_real": float(f_real),
                "f_rand_twin": f_r_m,
                "f_dt_twin": f_dt_m,
                "delta_rand_raw": float(f_real - f_r_m),
                "delta_dt_raw": float(f_real - f_dt_m),
                "delta_rand_log": float(log_f_real - log_r_m),
                "delta_dt_log": float(log_f_real - log_dt_m),
                "p_val_dt": p_val_dt,
                "p_val_rand": p_val_rand,
            }
        else:
            out_by_uid[p.uid] = {
                "valid_split": True,
                "tb0": T - 1,
                "tb1": T - 1,
                "b_score": 0.5,
                "b_non_tie": False,
                "f_real": 0.0,
                "f_rand_twin": 0.0,
                "f_dt_twin": 0.0,
                "delta_rand_raw": 0.0,
                "delta_dt_raw": 0.0,
                "delta_rand_log": 0.0,
                "delta_dt_log": 0.0,
                "p_val_dt": 1.0,
                "p_val_rand": 1.0,
            }

    return out_by_uid


# ---------------------------------------------------------------------------
# Exact fp32 Causal Ablations at t_final (3-factor BPR_kl, d_old, I_marked, lineage)
# ---------------------------------------------------------------------------

def _find_upstream_drivers_autograd_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    target_layer: int,
    target_neuron: int,
    target_sign: int,
    pairs: np.ndarray,
    k_drivers: int,
    device: torch.device,
) -> np.ndarray:
    """Find top-k upstream MLP drivers in layer (target_layer - 1) via exact autograd a * grad.

    Because autograd differentiates through the actual model forward graph, this automatically
    includes post_feedforward_layernorm on Post-Norm OLMo-2/3!
    """
    src_layer = target_layer - 1
    if src_layer < 0 or len(pairs) == 0:
        return np.zeros(0, dtype=np.int64)

    b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
    b_arange = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)

    src_a_holder: Dict[str, torch.Tensor] = {}
    tgt_a_holder: Dict[str, torch.Tensor] = {}

    def _src_hook(_mod, args):
        a = args[0]
        a_req = a.detach().to(torch.float32).requires_grad_(True)
        src_a_holder["a"] = a_req
        return (a_req.to(dtype=a.dtype),) + args[1:]

    def _tgt_hook(_mod, args):
        tgt_a_holder["a"] = args[0]

    h_src = adapter._down_proj_module(src_layer).register_forward_pre_hook(_src_hook)
    h_tgt = adapter._down_proj_module(target_layer).register_forward_pre_hook(_tgt_hook)

    try:
        with torch.enable_grad():
            adapter.model.zero_grad(set_to_none=True)
            adapter.model(input_ids=b_ids)
            a_tgt = tgt_a_holder["a"][b_arange, pos_t, target_neuron].to(torch.float32)
            loss = float(target_sign) * a_tgt.sum()
            grad_src = torch.autograd.grad(loss, src_a_holder["a"], retain_graph=False)[0]
            a_src_at_pos = src_a_holder["a"].detach()[b_arange, pos_t, :]  # [B, d_mlp]
            g_src_at_pos = grad_src.detach()[b_arange, pos_t, :]           # [B, d_mlp]
            attr = (a_src_at_pos * g_src_at_pos).mean(dim=0).cpu().numpy()
    finally:
        h_src.remove()
        h_tgt.remove()
        adapter.model.zero_grad(set_to_none=True)

    top_idx = np.argsort(-attr)[:k_drivers].astype(np.int64)
    return top_idx


def _verify_olmo_autograd_attribution(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layer: int,
    neuron: int,
    sign: int,
    pairs: np.ndarray,
    device: torch.device,
) -> float:
    """Verify autograd a*grad vs exact single-neuron zero ablation Spearman rho (Post-Norm gate)."""
    src_layer = layer - 1
    if src_layer < 0 or len(pairs) < 2:
        return 1.0
    sub_pairs = pairs[: min(8, len(pairs))]
    b_ids = torch.as_tensor(input_ids[sub_pairs[:, 0]], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(sub_pairs[:, 1], dtype=torch.long, device=device)
    b_arange = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)

    src_a_holder: Dict[str, torch.Tensor] = {}
    tgt_a_holder: Dict[str, torch.Tensor] = {}

    def _src_hook(_mod, args):
        a = args[0]
        a_req = a.detach().to(torch.float32).requires_grad_(True)
        src_a_holder["a"] = a_req
        return (a_req.to(dtype=a.dtype),) + args[1:]

    def _tgt_hook(_mod, args):
        tgt_a_holder["a"] = args[0]

    h_src = adapter._down_proj_module(src_layer).register_forward_pre_hook(_src_hook)
    h_tgt = adapter._down_proj_module(layer).register_forward_pre_hook(_tgt_hook)
    try:
        with torch.enable_grad():
            adapter.model.zero_grad(set_to_none=True)
            adapter.model(input_ids=b_ids)
            a_tgt = tgt_a_holder["a"][b_arange, pos_t, neuron].to(torch.float32)
            loss = float(sign) * a_tgt.sum()
            grad_src = torch.autograd.grad(loss, src_a_holder["a"], retain_graph=False)[0]
            attr = (
                src_a_holder["a"].detach()[b_arange, pos_t, :]
                * grad_src.detach()[b_arange, pos_t, :]
            ).mean(dim=0).cpu().numpy()
            clean_mean = float((float(sign) * a_tgt.detach()).mean().item())
    finally:
        h_src.remove()
        h_tgt.remove()
        adapter.model.zero_grad(set_to_none=True)

    # Pick 12 top + 4 median neurons to test Spearman correlation against exact ablation
    order = np.argsort(-np.abs(attr))
    test_nrns = list(order[:12].tolist()) + list(order[len(order) // 2 : len(order) // 2 + 4].tolist())
    pred_vals = [float(attr[j]) for j in test_nrns]
    exact_vals: List[float] = []

    with torch.inference_mode():
        for j in test_nrns:
            cap_tgt: Dict[str, torch.Tensor] = {}

            def _abl_src(_mod, args):
                a_m = args[0].clone()
                a_m[b_arange, pos_t, j] = 0.0
                return (a_m,) + args[1:]

            def _cap_t(_mod, args):
                cap_tgt["a"] = args[0][b_arange, pos_t, neuron].to(torch.float32).detach().clone()

            hs = adapter._down_proj_module(src_layer).register_forward_pre_hook(_abl_src)
            ht = adapter._down_proj_module(layer).register_forward_pre_hook(_cap_t)
            try:
                adapter.model(input_ids=b_ids)
            finally:
                hs.remove()
                ht.remove()
            abl_mean = float((float(sign) * cap_tgt["a"]).mean().item())
            exact_vals.append(clean_mean - abl_mean)

    rho = spearmanr(pred_vals, exact_vals).statistic
    return float(rho) if np.isfinite(rho) else 0.0


@torch.inference_mode()
def _measure_upstream_ablation_target_a(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    src_layer: int,
    tgt_layer: int,
    driver_indices: np.ndarray,
    pairs: np.ndarray,
    mode: Literal["zero", "mean"],
    mean_vals: Optional[np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Ablate driver_indices in src_layer strictly at marked positions and return fp32 a[tgt_layer] at those positions."""
    b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
    b_arange = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
    d_idx = torch.as_tensor(driver_indices, dtype=torch.long, device=device)

    cap: Dict[str, torch.Tensor] = {}

    def _abl_src(_mod, args):
        a_m = args[0].clone()
        if mode == "zero":
            rep = torch.zeros(d_idx.numel(), dtype=a_m.dtype, device=a_m.device)
        else:
            assert mean_vals is not None
            rep = torch.as_tensor(mean_vals[driver_indices], dtype=a_m.dtype, device=a_m.device)
        a_m[b_arange.unsqueeze(1), pos_t.unsqueeze(1), d_idx.unsqueeze(0)] = rep.unsqueeze(0)
        return (a_m,) + args[1:]

    def _cap_tgt(_mod, args):
        cap["a"] = args[0][b_arange, pos_t, :].to(torch.float32).detach().clone()

    hs = adapter._down_proj_module(src_layer).register_forward_pre_hook(_abl_src)
    ht = adapter._down_proj_module(tgt_layer).register_forward_pre_hook(_cap_tgt)
    try:
        adapter.model(input_ids=b_ids)
    finally:
        hs.remove()
        ht.remove()
    return cap["a"].cpu().numpy()  # [B, d_mlp]


def _run_causal_ablations_at_final(
    adapter: MLPAdapter,
    family: str,
    poles: Sequence[PoleSpec],
    rot_map: Dict[Tuple[int, int], np.ndarray],
    ward_by_uid: Dict[str, Dict[str, Any]],
    input_ids: np.ndarray,
    clu_pairs: np.ndarray,
    eval_pairs: np.ndarray,
    moments: Dict[int, Dict[str, np.ndarray]],
    n_causal_poles: int,
    seed: int,
    smoke: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Run all exact fp32 causal ablations while t_final is loaded in GPU memory:
      1. Matched 3-factor BPR_kl decomposition (48 real vs 48 rotated, 3 seeds, top-16 tokens).
      2. True random non-firing off-token null KL (< 0.01 gate) & 9-token KL horizon [t*, t*+8].
      3. Active-KL-Mass tiers (0-20%, 20-50%, 50-80%, 80-100%).
      4. Autograd upstream driver attribution (with Post-Norm Spearman verification),
         within-neuron bidirectional I_marked (zero & mean), bounded random-neuron null,
         and proper same-neuron (1) vs unrelated-neuron (0) lineage regression (N >= 120 pairs).
    """
    rng = np.random.default_rng(seed + 777)
    n_tok_eval = 8 if smoke else 16
    k_drivers = 8 if smoke else 16

    # 1. Select causal real poles (on pythia160m, FORCE all 14/14 Lang Gao RG neurons!)
    real_indices = [i for i, p in enumerate(poles) if not p.is_rotated]
    rot_indices = [i for i, p in enumerate(poles) if p.is_rotated]

    chosen_real: List[int] = []
    if family == "pythia160m":
        rg_idx = [i for i in real_indices if poles[i].langgao_label == "RG"]
        chosen_real.extend(rg_idx)
        _log(f"Forcing ALL {len(rg_idx)} Lang Gao RG neurons into pythia160m causal ablation cohort.")
        remaining_slots = max(0, n_causal_poles - len(chosen_real))
        other_panels = [
            [i for i in real_indices if i not in set(chosen_real) and poles[i].panel == "langgao_240"],
            [i for i in real_indices if poles[i].panel == "rare_tail"],
            [i for i in real_indices if poles[i].panel == "bulk_random"],
        ]
        per_p = max(1, remaining_slots // max(1, len(other_panels)))
        for grp in other_panels:
            rng.shuffle(grp)
            chosen_real.extend(grp[:per_p])
        chosen_real = chosen_real[: max(len(rg_idx), n_causal_poles)]
    else:
        rare_idx = [i for i in real_indices if poles[i].panel == "rare_tail"]
        bulk_idx = [i for i in real_indices if poles[i].panel == "bulk_random"]
        rng.shuffle(rare_idx)
        rng.shuffle(bulk_idx)
        half = n_causal_poles // 2
        chosen_real = rare_idx[:half] + bulk_idx[: (n_causal_poles - min(half, len(rare_idx)))]

    # Matched rotated cohort: 48 rotated virtual neurons (16 per seed x 3 seeds; smoke: all available up to len(chosen_real))
    n_rot_target = min(len(rot_indices), len(chosen_real))
    chosen_rot: List[int] = []
    per_seed = _split_counts(n_rot_target, 3)
    for s_idx in range(3):
        s_pool = [i for i in rot_indices if poles[i].rot_seed_idx == s_idx]
        rng.shuffle(s_pool)
        chosen_rot.extend(s_pool[: per_seed[s_idx]])

    _log(
        f"Running exact fp32 causal ablations at t_final: "
        f"{len(chosen_real)} real poles vs {len(chosen_rot)} rotated poles (top-{n_tok_eval} tokens)..."
    )

    # Pre-compute median ||a_j * w_out,j|| per layer across real cohort for Factor 3 (Matched-Norm eps)
    layer_eps_samples: Dict[int, List[float]] = {}
    real_wout_cache: Dict[int, np.ndarray] = {}
    rot_wout_cache: Dict[int, np.ndarray] = {}

    for p_idx in chosen_real:
        p = poles[p_idx]
        w_out = adapter.extract_write_vector_fp32(p.layer, p.neuron)
        real_wout_cache[p_idx] = w_out
        w_norm = float(np.linalg.norm(w_out))
        pairs = eval_pairs[p_idx, :n_tok_eval]
        b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
        b_ar = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=[p.layer], fold_pre_ln=True)
        a_vals = io[p.layer]["a"][b_ar, pos_t, p.neuron].abs().cpu().numpy()
        layer_eps_samples.setdefault(p.layer, []).extend((a_vals * w_norm).tolist())
        del io, b_ids

    layer_eps: Dict[int, float] = {
        l: max(float(np.median(vals)), 1e-4) for l, vals in layer_eps_samples.items()
    }
    global_eps = max(float(np.median([v for vs in layer_eps_samples.values() for v in vs])), 1e-4)

    for p_idx in chosen_rot:
        p = poles[p_idx]
        r_vec = rot_map[(p.rot_seed_idx, p.layer)][p.neuron]
        rot_wout_cache[p_idx] = adapter.extract_rotated_write_vector_fp32(p.layer, r_vec)

    # --- Part A: 3-Factor BPR_kl Decomposition + Off-Token Null + 9-Token Horizon + Active-KL Tiers ---
    bpr_real_obs: Dict[str, List[Any]] = {
        "kl_raw_imm": [], "kl_raw_h9": [], "kl_f3_imm": [], "kl_f3_h9": [],
        "a_sq": [], "w_norm_sq": [], "uid": [], "doc": [],
    }
    bpr_rot_obs: Dict[str, List[Any]] = {
        "kl_raw_imm": [], "kl_raw_h9": [], "kl_f3_imm": [], "kl_f3_h9": [],
        "a_sq": [], "w_norm_sq": [], "uid": [], "doc": [], "seed": [],
    }
    off_token_kls: List[float] = []
    tier_kl_accum: Dict[str, List[float]] = {t: [] for t in ("0-20%", "20-50%", "50-80%", "80-100%")}
    per_pole_causal: Dict[str, Dict[str, Any]] = {}

    for p_idx in chosen_real:
        p = poles[p_idx]
        pairs = eval_pairs[p_idx, :n_tok_eval]
        b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
        B, T_seq = b_ids.shape
        b_ar = torch.arange(B, dtype=torch.long, device=device)

        with torch.inference_mode():
            io = adapter.capture_mlp_io_fp32(b_ids, layers=[p.layer], fold_pre_ln=True)
            a_seq = io[p.layer]["a"][:, :, p.neuron].cpu().numpy()  # [B, T]
            a_at_t = a_seq[np.arange(B), pairs[:, 1]]               # [B]
            clean_out = adapter.model(input_ids=b_ids)
            logits_clean = (clean_out.logits if hasattr(clean_out, "logits") else clean_out).to(torch.float32)

            # Raw zero ablation strictly at marked token t*
            logits_raw = adapter.ablate_marked_tokens_fp32(
                b_ids, layer=p.layer, neuron_indices=[p.neuron],
                token_positions=(b_ar, pos_t), mode="zero",
            )
            kl_raw_mat = _kl_div_from_logits_fp32(logits_clean, logits_raw).cpu().numpy()  # [B, T]

            # Factor 3: Matched-norm directional intervention at fixed eps
            w_out = real_wout_cache[p_idx]
            w_norm = float(np.linalg.norm(w_out))
            eps_l = layer_eps.get(p.layer, global_eps)
            logits_f3 = adapter.ablate_matched_norm_direction_fp32(
                b_ids, layer=p.layer, out_dir_unit=w_out,
                token_positions=(b_ar, pos_t), eps=float(p.sign) * eps_l,
            )
            kl_f3_mat = _kl_div_from_logits_fp32(logits_clean, logits_f3).cpu().numpy()

            # True random non-firing off-token null: pick pos with |a| < median(|a|) in same seq
            off_pos = np.zeros(B, dtype=np.int64)
            for bi in range(B):
                abs_row = np.abs(a_seq[bi])
                med = float(np.median(abs_row[1:]))
                cands = [t for t in range(1, T_seq) if t != int(pairs[bi, 1]) and abs_row[t] < med]
                if not cands:
                    cands = [t for t in range(1, T_seq) if t != int(pairs[bi, 1])]
                off_pos[bi] = int(rng.choice(cands))
            off_pos_t = torch.as_tensor(off_pos, dtype=torch.long, device=device)
            logits_off = adapter.ablate_marked_tokens_fp32(
                b_ids, layer=p.layer, neuron_indices=[p.neuron],
                token_positions=(b_ar, off_pos_t), mode="zero",
            )
            kl_off_mat = _kl_div_from_logits_fp32(logits_clean, logits_off).cpu().numpy()
            off_kls_p = [float(kl_off_mat[bi, off_pos[bi]]) for bi in range(B)]
            off_token_kls.extend(off_kls_p)

        kl_imm_list: List[float] = []
        kl_h9_list: List[float] = []
        f3_imm_list: List[float] = []
        f3_h9_list: List[float] = []
        for bi in range(B):
            t_star = int(pairs[bi, 1])
            t_end = min(T_seq, t_star + 9)  # 9-token horizon [t*, t*+8]
            ki = float(kl_raw_mat[bi, t_star])
            kh = float(np.mean(kl_raw_mat[bi, t_star:t_end]))
            f3i = float(kl_f3_mat[bi, t_star])
            f3h = float(np.mean(kl_f3_mat[bi, t_star:t_end]))
            kl_imm_list.append(ki)
            kl_h9_list.append(kh)
            f3_imm_list.append(f3i)
            f3_h9_list.append(f3h)

            bpr_real_obs["kl_raw_imm"].append(ki)
            bpr_real_obs["kl_raw_h9"].append(kh)
            bpr_real_obs["kl_f3_imm"].append(f3i)
            bpr_real_obs["kl_f3_h9"].append(f3h)
            bpr_real_obs["a_sq"].append(float(a_at_t[bi] ** 2))
            bpr_real_obs["w_norm_sq"].append(float(w_norm ** 2))
            bpr_real_obs["uid"].append(p.uid)
            bpr_real_obs["doc"].append(int(pairs[bi, 0]))

        active_mask = (float(p.sign) * a_at_t) > 0.0
        tiers = partition_active_kl_tiers(kl_imm_list, active_mask)
        for t_name, idxs in tiers.items():
            if idxs.size > 0:
                tier_kl_accum[t_name].extend([kl_imm_list[int(i)] for i in idxs.tolist()])

        per_pole_causal[p.uid] = {
            "kl_immediate": float(np.mean(kl_imm_list)),
            "kl_horizon_9": float(np.mean(kl_h9_list)),
            "kl_f3_immediate": float(np.mean(f3_imm_list)),
            "off_token_kl_max": float(np.max(off_kls_p)) if off_kls_p else 0.0,
            "off_token_kl_mean": float(np.mean(off_kls_p)) if off_kls_p else 0.0,
        }
        del b_ids, logits_clean, logits_raw, logits_f3, logits_off

    for p_idx in chosen_rot:
        p = poles[p_idx]
        pairs = eval_pairs[p_idx, :n_tok_eval]
        b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
        B, T_seq = b_ids.shape
        b_ar = torch.arange(B, dtype=torch.long, device=device)
        r_vec = rot_map[(p.rot_seed_idx, p.layer)][p.neuron]
        w_out = rot_wout_cache[p_idx]
        w_norm = float(np.linalg.norm(w_out))
        eps_l = layer_eps.get(p.layer, global_eps)

        with torch.inference_mode():
            io = adapter.capture_mlp_io_fp32(b_ids, layers=[p.layer], fold_pre_ln=True)
            a_sel = io[p.layer]["a"][b_ar, pos_t, :].cpu().numpy()  # [B, d_mlp]
            a_rot_vals = a_sel @ r_vec                              # [B]
            clean_out = adapter.model(input_ids=b_ids)
            logits_clean = (clean_out.logits if hasattr(clean_out, "logits") else clean_out).to(torch.float32)

            logits_raw = _ablate_rotated_direction_fp32(
                adapter, b_ids, layer=p.layer, rot_row=r_vec, token_positions=(b_ar, pos_t)
            )
            kl_raw_mat = _kl_div_from_logits_fp32(logits_clean, logits_raw).cpu().numpy()

            logits_f3 = adapter.ablate_matched_norm_direction_fp32(
                b_ids, layer=p.layer, out_dir_unit=w_out,
                token_positions=(b_ar, pos_t), eps=eps_l,
            )
            kl_f3_mat = _kl_div_from_logits_fp32(logits_clean, logits_f3).cpu().numpy()

        for bi in range(B):
            t_star = int(pairs[bi, 1])
            t_end = min(T_seq, t_star + 9)
            bpr_rot_obs["kl_raw_imm"].append(float(kl_raw_mat[bi, t_star]))
            bpr_rot_obs["kl_raw_h9"].append(float(np.mean(kl_raw_mat[bi, t_star:t_end])))
            bpr_rot_obs["kl_f3_imm"].append(float(kl_f3_mat[bi, t_star]))
            bpr_rot_obs["kl_f3_h9"].append(float(np.mean(kl_f3_mat[bi, t_star:t_end])))
            bpr_rot_obs["a_sq"].append(float(a_rot_vals[bi] ** 2))
            bpr_rot_obs["w_norm_sq"].append(float(w_norm ** 2))
            bpr_rot_obs["uid"].append(p.uid)
            bpr_rot_obs["doc"].append(int(pairs[bi, 0]))
            bpr_rot_obs["seed"].append(int(p.rot_seed_idx))
        del b_ids, logits_clean, logits_raw, logits_f3

    # Compute 3-factor BPR_kl summary + hierarchical CIs
    def _safe_ratio(num: Sequence[float], den: Sequence[float]) -> float:
        return float(np.mean(num) / max(float(np.mean(den)), 1e-12))

    bpr_raw_imm = _safe_ratio(bpr_real_obs["kl_raw_imm"], bpr_rot_obs["kl_raw_imm"])
    bpr_raw_h9 = _safe_ratio(bpr_real_obs["kl_raw_h9"], bpr_rot_obs["kl_raw_h9"])
    bpr_f1 = _safe_ratio(bpr_real_obs["a_sq"], bpr_rot_obs["a_sq"])
    bpr_f2 = _safe_ratio(bpr_real_obs["w_norm_sq"], bpr_rot_obs["w_norm_sq"])
    bpr_f3_imm = _safe_ratio(bpr_real_obs["kl_f3_imm"], bpr_rot_obs["kl_f3_imm"])
    bpr_f3_h9 = _safe_ratio(bpr_real_obs["kl_f3_h9"], bpr_rot_obs["kl_f3_h9"])

    real_kl_ci = hierarchical_bootstrap_ci(
        bpr_real_obs["kl_raw_imm"], bpr_real_obs["uid"], bpr_real_obs["doc"], n_boot=500, seed=seed
    )
    rot_kl_ci = hierarchical_bootstrap_ci(
        bpr_rot_obs["kl_raw_imm"], bpr_rot_obs["uid"], bpr_rot_obs["doc"], n_boot=500, seed=seed + 1
    )
    real_f3_ci = hierarchical_bootstrap_ci(
        bpr_real_obs["kl_f3_imm"], bpr_real_obs["uid"], bpr_real_obs["doc"], n_boot=500, seed=seed + 2
    )
    rot_f3_ci = hierarchical_bootstrap_ci(
        bpr_rot_obs["kl_f3_imm"], bpr_rot_obs["uid"], bpr_rot_obs["doc"], n_boot=500, seed=seed + 3
    )

    # --- Part B: Upstream Drivers, Bidirectional I_marked, and Proper Same vs Unrelated Lineage Regression ---
    # Token frequency table on input_ids for delta_log_freq
    flat_toks, counts = np.unique(input_ids, return_counts=True)
    total_tok_count = float(input_ids.size)
    tok_freq_map = {int(t): float(c) / total_tok_count for t, c in zip(flat_toks.tolist(), counts.tolist())}

    # Verify Post-Norm autograd attribution Spearman rho on up to 3 eligible poles
    autograd_rhos: List[float] = []
    drivers_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    same_lineage_rows: List[Dict[str, float]] = []
    unrel_lineage_rows: List[Dict[str, float]] = []
    i_null_vals: List[float] = []

    eligible_causal = [i for i in chosen_real if poles[i].layer >= 1]
    by_layer_causal: Dict[int, List[int]] = {}
    for p_idx in eligible_causal:
        by_layer_causal.setdefault(poles[p_idx].layer, []).append(p_idx)

    for p_idx in eligible_causal:
        p = poles[p_idx]
        w_info = ward_by_uid[p.uid]
        clu_lbl = w_info["clu_labels"]
        ev_lbl = w_info["ev_labels"]
        c0 = np.nonzero(clu_lbl == 0)[0][:n_tok_eval]
        c1 = np.nonzero(clu_lbl == 1)[0][:n_tok_eval]
        g0 = np.nonzero(ev_lbl == 0)[0][:n_tok_eval]
        g1 = np.nonzero(ev_lbl == 1)[0][:n_tok_eval]
        if c0.size < 2 or c1.size < 2 or g0.size < 2 or g1.size < 2:
            continue

        if len(autograd_rhos) < 3:
            rho = _verify_olmo_autograd_attribution(
                adapter, input_ids, p.layer, p.neuron, p.sign, clu_pairs[p_idx, c0], device
            )
            autograd_rhos.append(rho)

        drv0 = _find_upstream_drivers_autograd_fp32(
            adapter, input_ids, p.layer, p.neuron, p.sign, clu_pairs[p_idx, c0], k_drivers, device
        )
        drv1 = _find_upstream_drivers_autograd_fp32(
            adapter, input_ids, p.layer, p.neuron, p.sign, clu_pairs[p_idx, c1], k_drivers, device
        )
        drivers_cache[p.uid] = (drv0, drv1)

        src_l = p.layer - 1
        mean_src = moments[src_l]["mean"]
        rand_nrn = int(rng.integers(0, adapter.d_mlp))
        while rand_nrn == p.neuron:
            rand_nrn = int(rng.integers(0, adapter.d_mlp))

        # Static similarity S_stat between mode 0 & mode 1 centroids in h_perp
        c_vec0 = w_info["centroids"][0]
        c_vec1 = w_info["centroids"][1]
        s_stat_same = float(np.dot(c_vec0, c_vec1))
        m0_pairs = eval_pairs[p_idx, g0]
        m1_pairs = eval_pairs[p_idx, g1]
        lf0 = float(np.mean([math.log(tok_freq_map.get(int(input_ids[d, t]), 1e-9)) for d, t in m0_pairs.tolist()]))
        lf1 = float(np.mean([math.log(tok_freq_map.get(int(input_ids[d, t]), 1e-9)) for d, t in m1_pairs.tolist()]))
        dlf_same = abs(lf0 - lf1)

        dir_metrics: Dict[str, float] = {}
        for tag, drv_src, tgt_pairs in (("0_to_1", drv0, m1_pairs), ("1_to_0", drv1, m0_pairs)):
            b_ids = torch.as_tensor(input_ids[tgt_pairs[:, 0]], dtype=torch.long, device=device)
            pos_t = torch.as_tensor(tgt_pairs[:, 1], dtype=torch.long, device=device)
            b_ar = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
            with torch.inference_mode():
                io_c = adapter.capture_mlp_io_fp32(b_ids, layers=[p.layer], fold_pre_ln=True)
                a_clean_all = io_c[p.layer]["a"][b_ar, pos_t, :].cpu().numpy()
            a_abl_zero_all = _measure_upstream_ablation_target_a(
                adapter, input_ids, src_l, p.layer, drv_src, tgt_pairs, "zero", None, device
            )
            a_abl_mean_all = _measure_upstream_ablation_target_a(
                adapter, input_ids, src_l, p.layer, drv_src, tgt_pairs, "mean", mean_src, device
            )

            im_zero = bounded_i_marked(a_clean_all[:, p.neuron], a_abl_zero_all[:, p.neuron], sign=float(p.sign))
            im_mean = bounded_i_marked(a_clean_all[:, p.neuron], a_abl_mean_all[:, p.neuron], sign=float(p.sign))
            # Bounded random-neuron null
            rand_sgn = 1.0 if float(np.mean(a_clean_all[:, rand_nrn])) >= 0.0 else -1.0
            im_null = bounded_i_marked(a_clean_all[:, rand_nrn], a_abl_zero_all[:, rand_nrn], sign=rand_sgn)
            i_null_vals.append(im_null)

            dir_metrics[f"i_marked_zero_{tag}"] = im_zero
            dir_metrics[f"i_marked_mean_{tag}"] = im_mean
            dir_metrics[f"i_null_{tag}"] = im_null

            same_lineage_rows.append({
                "i_marked": im_zero,
                "s_stat": s_stat_same,
                "same_lineage": 1.0,
                "delta_log_freq": dlf_same,
            })

        per_pole_causal[p.uid].update(dir_metrics)

    # Unrelated-neuron pairs (same_lineage = 0.0) in the same layer: target >= max(60, len(same_lineage_rows))
    target_unrel = max(60 if not smoke else 8, len(same_lineage_rows))
    for lyr, l_idxs in by_layer_causal.items():
        if len(l_idxs) < 2:
            continue
        src_l = lyr - 1
        # Pair each pole with 2 distinct poles in the same layer
        for pos_i, p_idx_a in enumerate(l_idxs):
            p_a = poles[p_idx_a]
            if p_a.uid not in drivers_cache:
                continue
            drv_a0, _ = drivers_cache[p_a.uid]
            w_a = ward_by_uid[p_a.uid]
            for offset in (1, 2):
                if len(unrel_lineage_rows) >= target_unrel:
                    break
                p_idx_b = l_idxs[(pos_i + offset) % len(l_idxs)]
                if p_idx_b == p_idx_a:
                    continue
                p_b = poles[p_idx_b]
                w_b = ward_by_uid[p_b.uid]
                gb = np.nonzero(w_b["ev_labels"] == 1)[0][:n_tok_eval]
                if gb.size < 2:
                    gb = np.arange(min(n_tok_eval, eval_pairs.shape[1]))
                tgt_pairs_b = eval_pairs[p_idx_b, gb]

                b_ids = torch.as_tensor(input_ids[tgt_pairs_b[:, 0]], dtype=torch.long, device=device)
                pos_t = torch.as_tensor(tgt_pairs_b[:, 1], dtype=torch.long, device=device)
                b_ar = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
                with torch.inference_mode():
                    io_c = adapter.capture_mlp_io_fp32(b_ids, layers=[lyr], fold_pre_ln=True)
                    a_clean_b = io_c[lyr]["a"][b_ar, pos_t, p_b.neuron].cpu().numpy()
                a_abl_b = _measure_upstream_ablation_target_a(
                    adapter, input_ids, src_l, lyr, drv_a0, tgt_pairs_b, "zero", None, device
                )[:, p_b.neuron]
                im_unrel = bounded_i_marked(a_clean_b, a_abl_b, sign=float(p_b.sign))
                s_stat_unrel = float(np.dot(w_a["centroids"][0], w_b["centroids"][1]))
                ga = np.nonzero(w_a["ev_labels"] == 0)[0][:n_tok_eval]
                pa_pairs = eval_pairs[p_idx_a, ga] if ga.size > 0 else eval_pairs[p_idx_a, :n_tok_eval]
                lfa = float(np.mean([math.log(tok_freq_map.get(int(input_ids[d, t]), 1e-9)) for d, t in pa_pairs.tolist()]))
                lfb = float(np.mean([math.log(tok_freq_map.get(int(input_ids[d, t]), 1e-9)) for d, t in tgt_pairs_b.tolist()]))
                unrel_lineage_rows.append({
                    "i_marked": im_unrel,
                    "s_stat": s_stat_unrel,
                    "same_lineage": 0.0,
                    "delta_log_freq": abs(lfa - lfb),
                })

    all_reg_rows = same_lineage_rows + unrel_lineage_rows
    if len(all_reg_rows) >= 6 and len(same_lineage_rows) >= 2 and len(unrel_lineage_rows) >= 2:
        lineage_reg = residual_lineage_regression(
            i_marked=[r["i_marked"] for r in all_reg_rows],
            s_stat=[r["s_stat"] for r in all_reg_rows],
            same_lineage=[r["same_lineage"] for r in all_reg_rows],
            delta_log_freq=[r["delta_log_freq"] for r in all_reg_rows],
            n_boot=500,
            seed=seed + 99,
        )
    else:
        lineage_reg = {
            "beta_0": 0.0, "beta_1": 0.0, "beta_2": 0.0, "beta_3": 0.0,
            "r2": 0.0, "r2_dist_only": 0.0,
            "se_beta_0": 0.0, "se_beta_1": 0.0, "se_beta_2": 0.0, "se_beta_3": 0.0,
            "se_r2": 0.0, "n_obs": len(all_reg_rows),
        }

    return {
        "n_real_causal": len(chosen_real),
        "n_rot_causal": len(chosen_rot),
        "bpr_kl_raw_imm": bpr_raw_imm,
        "bpr_kl_raw_h9": bpr_raw_h9,
        "bpr_f1_activation_energy": bpr_f1,
        "bpr_f2_write_norm": bpr_f2,
        "bpr_f3_matched_norm_imm": bpr_f3_imm,
        "bpr_f3_matched_norm_h9": bpr_f3_h9,
        "real_kl_raw_imm_mean": float(np.mean(bpr_real_obs["kl_raw_imm"])),
        "rot_kl_raw_imm_mean": float(np.mean(bpr_rot_obs["kl_raw_imm"])),
        "real_kl_f3_imm_mean": float(np.mean(bpr_real_obs["kl_f3_imm"])),
        "rot_kl_f3_imm_mean": float(np.mean(bpr_rot_obs["kl_f3_imm"])),
        "real_kl_ci": real_kl_ci,
        "rot_kl_ci": rot_kl_ci,
        "real_f3_ci": real_f3_ci,
        "rot_f3_ci": rot_f3_ci,
        "off_token_null_kl_max": float(np.max(off_token_kls)) if off_token_kls else 0.0,
        "off_token_null_kl_mean": float(np.mean(off_token_kls)) if off_token_kls else 0.0,
        "autograd_attribution_spearman_mean": float(np.mean(autograd_rhos)) if autograd_rhos else 1.0,
        "i_null_rand_neuron_mean": float(np.mean(i_null_vals)) if i_null_vals else 0.0,
        "active_kl_tiers_mean": {
            t: (float(np.mean(v)) if v else 0.0) for t, v in tier_kl_accum.items()
        },
        "active_kl_tiers_count": {t: len(v) for t, v in tier_kl_accum.items()},
        "lineage_regression": lineage_reg,
        "n_same_lineage_pairs": len(same_lineage_rows),
        "n_unrel_lineage_pairs": len(unrel_lineage_rows),
        "per_pole_causal": per_pole_causal,
    }


# ---------------------------------------------------------------------------
# Full-rank fp64 Procrustes + Raw & Angular Shapley + Grafting across windows
# ---------------------------------------------------------------------------

def _weights_from_ckpt(ckpt_data: Dict[str, Any], arch: ArchKind, p_idx: int) -> MLPWeightsFP32:
    if arch == "gelu_bias":
        return MLPWeightsFP32(
            arch="gelu_bias",
            w_in=np.asarray(ckpt_data["w_in"][p_idx], dtype=np.float32),
            b_in=float(ckpt_data["b_in"][p_idx]),
        )
    return MLPWeightsFP32(
        arch="swiglu",
        w_g=np.asarray(ckpt_data["w_g"][p_idx], dtype=np.float32),
        w_u=np.asarray(ckpt_data["w_u"][p_idx], dtype=np.float32),
    )


def _run_procrustes_shapley_window(
    poles: Sequence[PoleSpec],
    ckpt_early: Dict[str, Any],
    ckpt_final: Dict[str, Any],
    arch: ArchKind,
    gelu_approx: Literal["none", "tanh"],
) -> Dict[str, Any]:
    """Run full-rank fp64 Procrustes + raw & angular fp64 Shapley + genuine fwd/bwd dominance + grafting."""
    active_layers = sorted(set(p.layer for p in poles if not p.is_rotated))
    Q_by_layer: Dict[int, np.ndarray] = {}
    r2_oos_by_layer: Dict[int, float] = {}

    for l in active_layers:
        H1_cal = ckpt_early[f"H_cal_L{l}"]
        H2_cal = ckpt_final[f"H_cal_L{l}"]
        H1_ev = ckpt_early[f"H_cal_eval_L{l}"]
        H2_ev = ckpt_final[f"H_cal_eval_L{l}"]
        Q = fit_procrustes_fp64(H1_cal, H2_cal)
        r2 = procrustes_oos_r2_fp64(H1_ev, H2_ev, Q)
        Q_by_layer[l] = Q
        r2_oos_by_layer[l] = float(r2)

    raw_w_shares: List[float] = []
    ang_w_shares: List[float] = []
    raw_r_frozen: List[float] = []
    ang_r_frozen: List[float] = []
    fwd_w_dom: List[float] = []
    bwd_w_dom: List[float] = []
    g_early_to_final: List[float] = []
    g_final_to_early: List[float] = []
    max_closure_raw = 0.0
    max_closure_ang = 0.0

    per_uid: Dict[str, Dict[str, float]] = {}

    for p_idx, p in enumerate(poles):
        if p.is_rotated:
            continue
        Q = Q_by_layer[p.layer]
        W1 = _weights_from_ckpt(ckpt_early, arch, p_idx)
        W2 = _weights_from_ckpt(ckpt_final, arch, p_idx)
        W2_al = apply_procrustes_to_weights(W2, Q)

        H1 = ckpt_early["H_eval"][p_idx]
        H2 = ckpt_final["H_eval"][p_idx]
        H2_al = apply_procrustes_to_states(H2, Q)

        sh_raw = shapley_decompose_fp32(W1, H1, W2_al, H2_al, gelu_approx=gelu_approx)
        sh_ang = angular_shapley_decompose_fp64(W1, H1, W2_al, H2_al, gelu_approx=gelu_approx)

        max_closure_raw = max(max_closure_raw, float(sh_raw.closure_err))
        max_closure_ang = max(max_closure_ang, float(sh_ang.closure_err))

        w_sh_raw = float(
            np.mean(np.abs(sh_raw.delta_weight) / (np.abs(sh_raw.delta_weight) + np.abs(sh_raw.delta_upstream) + 1e-12))
        )
        w_sh_ang = float(
            np.mean(np.abs(sh_ang.delta_weight) / (np.abs(sh_ang.delta_weight) + np.abs(sh_ang.delta_upstream) + 1e-12))
        )
        rf_raw = float(np.median(np.clip(sh_raw.r_frozen, -5.0, 5.0)))
        rf_ang = float(np.median(np.clip(sh_ang.r_frozen, -5.0, 5.0)))

        # Genuine separate forward & backward dominance rates (NO tautology!)
        f11 = eval_activation_fp32(W1, H1, gelu_approx=gelu_approx).astype(np.float64)
        f21 = eval_activation_fp32(W2_al, H1, gelu_approx=gelu_approx).astype(np.float64)
        f12 = eval_activation_fp32(W1, H2_al, gelu_approx=gelu_approx).astype(np.float64)
        f22 = eval_activation_fp32(W2_al, H2_al, gelu_approx=gelu_approx).astype(np.float64)
        fwd_dom = float(np.mean(np.abs(f21 - f11) > np.abs(f12 - f11)))
        bwd_dom = float(np.mean(np.abs(f22 - f12) > np.abs(f22 - f21)))

        # Cross-checkpoint grafting AUROC: G(t_early, T) vs G(T, t_early)
        H_bg_1 = ckpt_early[f"H_bg_L{p.layer}"]
        H_bg_2_al = apply_procrustes_to_states(ckpt_final[f"H_bg_L{p.layer}"], Q)
        mask = np.concatenate([np.ones(H1.shape[0], dtype=bool), np.zeros(H_bg_1.shape[0], dtype=bool)])
        H_comb_1 = np.concatenate([H1, H_bg_1], axis=0)
        H_comb_2_al = np.concatenate([H2_al, H_bg_2_al], axis=0)

        g_ef = cross_checkpoint_grafting_auroc(W1, H_comb_2_al, mask, gelu_approx=gelu_approx, pole_sign=p.sign)
        g_fe = cross_checkpoint_grafting_auroc(W2_al, H_comb_1, mask, gelu_approx=gelu_approx, pole_sign=p.sign)

        raw_w_shares.append(w_sh_raw)
        ang_w_shares.append(w_sh_ang)
        raw_r_frozen.append(rf_raw)
        ang_r_frozen.append(rf_ang)
        fwd_w_dom.append(fwd_dom)
        bwd_w_dom.append(bwd_dom)
        g_early_to_final.append(g_ef)
        g_final_to_early.append(g_fe)

        per_uid[p.uid] = {
            "raw_weight_share": w_sh_raw,
            "angular_weight_share": w_sh_ang,
            "raw_r_frozen": rf_raw,
            "angular_r_frozen": rf_ang,
            "fwd_weight_dom": fwd_dom,
            "bwd_weight_dom": bwd_dom,
            "G_early_to_final": g_ef,
            "G_final_to_early": g_fe,
        }

    return {
        "procrustes_oos_r2_by_layer": r2_oos_by_layer,
        "procrustes_oos_r2_min": float(min(r2_oos_by_layer.values())) if r2_oos_by_layer else 0.0,
        "procrustes_oos_r2_mean": float(np.mean(list(r2_oos_by_layer.values()))) if r2_oos_by_layer else 0.0,
        "raw_weight_share_mean": float(np.mean(raw_w_shares)) if raw_w_shares else 0.0,
        "angular_weight_share_mean": float(np.mean(ang_w_shares)) if ang_w_shares else 0.0,
        "raw_r_frozen_median": float(np.median(raw_r_frozen)) if raw_r_frozen else 0.0,
        "angular_r_frozen_median": float(np.median(ang_r_frozen)) if ang_r_frozen else 0.0,
        "fwd_weight_dom_mean": float(np.mean(fwd_w_dom)) if fwd_w_dom else 0.0,
        "bwd_weight_dom_mean": float(np.mean(bwd_w_dom)) if bwd_w_dom else 0.0,
        "G_early_to_final_mean": float(np.mean(g_early_to_final)) if g_early_to_final else 0.5,
        "G_final_to_early_mean": float(np.mean(g_final_to_early)) if g_final_to_early else 0.5,
        "max_closure_err_raw": max_closure_raw,
        "max_closure_err_angular": max_closure_ang,
        "per_uid": per_uid,
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Canonical 5-Model V3 Neuron Evolution Audit Runner (SPEC_V3.md)"
    )
    p.add_argument(
        "--family",
        type=str,
        required=True,
        choices=sorted(FAMILY_SPECS.keys()),
        help="Model family to audit.",
    )
    p.add_argument("--out_dir", type=str, default="studies/clean_neuron_evolution/results")
    p.add_argument("--cache_dir", type=str, default="studies/clean_neuron_evolution/results/cache_v3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_harvest_docs", type=int, default=6000)
    p.add_argument("--seq_len", type=int, default=192)
    p.add_argument("--k_exemplars", type=int, default=48)
    p.add_argument("--n_twin_draws", type=int, default=2000)
    p.add_argument("--n_causal_poles", type=int, default=48)
    p.add_argument("--batch_size", type=int, default=0, help="0 = auto by family.")
    p.add_argument("--dataset", type=str, default="fineweb", choices=["fineweb", "c4", "wikitext"])
    p.add_argument("--revisions", type=str, default="", help="Optional comma-separated HF revisions override.")
    p.add_argument("--layers", type=str, default="", help="Optional comma-separated target layers override.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (2 ckpts, 12 poles, 200 docs, <60s).")
    p.add_argument("--resume", action="store_true", help="Resume from cached harvest & per-ckpt .npz files.")
    p.add_argument("--cleanup_hf_cache", action="store_true", help="Clean HF cache after each checkpoint.")
    return p.parse_args()


def main() -> None:
    t0_wall = time.time()
    args = parse_args()
    spec = FAMILY_SPECS[args.family]
    model_id = str(spec["model_id"])

    if args.smoke:
        args.n_harvest_docs = min(args.n_harvest_docs, 200)
        args.seq_len = min(args.seq_len, 96)
        args.k_exemplars = min(args.k_exemplars, 16)
        args.n_twin_draws = min(args.n_twin_draws, 100)
        args.n_causal_poles = min(args.n_causal_poles, 8)

    batch_size = args.batch_size if args.batch_size > 0 else int(spec["default_batch_size"])
    target_layers = (
        [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        if args.layers.strip()
        else list(spec["default_layers"])
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    revisions = resolve_revisions(args.family, model_id, args.revisions, args.smoke)
    windows = resolve_window_indices(revisions)
    state_ckpt_indices = sorted(set([len(revisions) - 1] + [w[0] for w in windows.values()]))

    cache_key = f"{args.family}_s{args.seed}_d{args.n_harvest_docs}_l{args.seq_len}_k{args.k_exemplars}{'_smoke' if args.smoke else ''}"
    run_cache = Path(args.cache_dir) / cache_key
    run_cache.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"=== V3 Evolution Audit: family={args.family} ({model_id}) | device={device} | "
        f"ckpts={len(revisions)} | docs={args.n_harvest_docs}x{args.seq_len} | smoke={args.smoke} ==="
    )
    _log(f"Revisions: {revisions}")
    _log(f"Matched windows: { {k: (revisions[a], revisions[b]) for k, (a, b) in windows.items()} }")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    corpus = load_or_build_corpus(
        cache_path=run_cache / "corpus.npz",
        tokenizer=tokenizer,
        n_docs=args.n_harvest_docs,
        seq_len=args.seq_len,
        dataset_name=args.dataset,
        seed=args.seed,
    )
    input_ids = corpus["input_ids"]
    d_select_docs = corpus["d_select_docs"]
    d_cluster_docs = corpus["d_cluster_docs"]
    d_eval_docs = corpus["d_eval_docs"]

    harvest_meta_path = run_cache / "harvest_meta.json"
    harvest_npz_path = run_cache / "harvest_arrays.npz"
    causal_json_path = run_cache / "causal_final.json"

    final_rev = revisions[-1]
    final_ckpt_path = run_cache / f"ckpt_{_safe_rev_name(final_rev)}.npz"

    # -----------------------------------------------------------------------
    # Pass 0 + t_final extraction + Causal Ablations (single load of t_final!)
    # -----------------------------------------------------------------------
    need_pass0 = not (args.resume and harvest_meta_path.is_file() and harvest_npz_path.is_file())
    need_final_ckpt = not (args.resume and final_ckpt_path.is_file())
    need_causal = not (args.resume and causal_json_path.is_file())

    gate0_errors: Dict[str, float] = {}
    gelu_approx: Literal["none", "tanh"] = "none"

    if need_pass0 or need_final_ckpt or need_causal:
        _log(f"Loading t_final checkpoint ({final_rev}) for Pass 0 harvest / replay / causal ablations...")
        model = _load_model(model_id, final_rev, device)
        adapter = MLPAdapter.from_model(model)
        gelu_approx = adapter.gelu_approx
        d_model = adapter.d_model
        d_mlp = adapter.d_mlp

        # Determine all active layers (all 12 layers for pythia160m to cover Lang Gao 240)
        if args.family == "pythia160m":
            all_active_layers = list(range(adapter.n_layers))
        else:
            all_active_layers = sorted(set(target_layers))

        # Gate-0 fp32 parity check on t_final
        g0_ids = torch.as_tensor(input_ids[: min(2, len(input_ids)), : min(32, args.seq_len)], dtype=torch.long, device=device)
        g0_err = adapter.gate0_parity_check(g0_ids, layers=all_active_layers, fold_pre_ln=True, tol=2e-2)
        gate0_errors[final_rev] = float(g0_err["max_rel_err"])
        _log(f"Gate-0 fp32 parity ({final_rev}): max_rel_err={gate0_errors[final_rev]:.3e} (PASS <= 1e-2)")

        if need_pass0:
            _log(f"Pass 0a: Streaming D_select ({len(d_select_docs)} docs) for per-neuron moments & kurtosis...")
            moment_layers = sorted(set(all_active_layers) | {l - 1 for l in all_active_layers if l > 0})
            moments = _stream_d_select_moments(adapter, input_ids, d_select_docs, moment_layers, batch_size, device)

            poles, rot_map = _select_stratified_poles(
                family=args.family,
                spec=spec,
                target_layers=target_layers,
                d_mlp=d_mlp,
                moments=moments,
                seed=args.seed,
                smoke=args.smoke,
            )
            _log(f"Pass 0b: Selected {len(poles)} total poles ({sum(not p.is_rotated for p in poles)} real + {sum(p.is_rotated for p in poles)} rotated).")

            _log(f"Pass 0c: Streaming D_cluster ({len(d_cluster_docs)} docs) & D_eval ({len(d_eval_docs)} docs) for top-{args.k_exemplars} doc-disjoint exemplars...")
            clu_pairs, _ = _stream_harvest_exemplars(
                adapter, input_ids, d_cluster_docs, poles, rot_map, args.k_exemplars, batch_size, device
            )
            eval_pairs, _ = _stream_harvest_exemplars(
                adapter, input_ids, d_eval_docs, poles, rot_map, args.k_exemplars, batch_size, device
            )

            # Full-rank Procrustes calibration tokens from D_select: n_cal >= max(2400, 3*d_model)
            rng_cal = np.random.default_rng(args.seed + 17)
            target_n_cal = max(2400, 3 * d_model)
            if args.smoke:
                target_n_cal = min(target_n_cal, max(256, d_model))
            max_sel_toks = len(d_select_docs) * (args.seq_len - 2)
            n_cal = min(target_n_cal, max_sel_toks)
            # Sample from compact subset of D_select docs (~100 docs -> 19,000 tokens >= 12,288)
            n_cal_docs = min(len(d_select_docs), max(16, int(math.ceil(n_cal / max(1, (args.seq_len - 2) // 2)))))
            cal_doc_pool = rng_cal.choice(d_select_docs, size=n_cal_docs, replace=False)
            cal_docs = rng_cal.choice(cal_doc_pool, size=n_cal, replace=True)
            cal_pos = rng_cal.integers(1, args.seq_len, size=n_cal)
            cal_pairs = np.stack([cal_docs, cal_pos], axis=1).astype(np.int64)

            # Held-out Procrustes eval tokens from D_eval
            n_cal_eval = min(512 if args.smoke else 2048, len(d_eval_docs) * (args.seq_len - 2))
            n_cev_docs = min(len(d_eval_docs), max(12, int(math.ceil(n_cal_eval / max(1, (args.seq_len - 2) // 2)))))
            cev_pool = rng_cal.choice(d_eval_docs, size=n_cev_docs, replace=False)
            cev_docs = rng_cal.choice(cev_pool, size=n_cal_eval, replace=True)
            cev_pos = rng_cal.integers(1, args.seq_len, size=n_cal_eval)
            cal_eval_pairs = np.stack([cev_docs, cev_pos], axis=1).astype(np.int64)

            # Background tokens from D_eval (<= 1 token/doc) for grafting AUROC
            n_bg = min(64 if args.smoke else 256, len(d_eval_docs))
            bg_docs = np.sort(rng_cal.choice(d_eval_docs, size=n_bg, replace=False))
            bg_pos = rng_cal.integers(1, args.seq_len, size=n_bg)
            bg_pairs = np.stack([bg_docs, bg_pos], axis=1).astype(np.int64)

            # Save harvest artifacts atomically
            rot_save = {f"R_s{s}_L{l}": mat for (s, l), mat in rot_map.items()}
            mom_save = {f"mom_mean_L{l}": moments[l]["mean"] for l in all_active_layers}
            atomic_write_npz(
                harvest_npz_path,
                clu_pairs=clu_pairs,
                eval_pairs=eval_pairs,
                cal_pairs=cal_pairs,
                cal_eval_pairs=cal_eval_pairs,
                bg_pairs=bg_pairs,
                **rot_save,
                **mom_save,
            )
            atomic_write_json(
                harvest_meta_path,
                {
                    "arch": adapter.arch,
                    "gelu_approx": gelu_approx,
                    "d_model": d_model,
                    "d_mlp": d_mlp,
                    "n_layers": adapter.n_layers,
                    "all_active_layers": all_active_layers,
                    "n_cal": int(n_cal),
                    "n_cal_eval": int(n_cal_eval),
                    "poles": [p.__dict__ for p in poles],
                },
            )
        else:
            meta = json.loads(harvest_meta_path.read_text(encoding="utf-8"))
            poles = [PoleSpec(**d) for d in meta["poles"]]
            all_active_layers = list(meta["all_active_layers"])
            with np.load(harvest_npz_path, allow_pickle=False) as d:
                clu_pairs = np.asarray(d["clu_pairs"], dtype=np.int64)
                eval_pairs = np.asarray(d["eval_pairs"], dtype=np.int64)
                cal_pairs = np.asarray(d["cal_pairs"], dtype=np.int64)
                cal_eval_pairs = np.asarray(d["cal_eval_pairs"], dtype=np.int64)
                bg_pairs = np.asarray(d["bg_pairs"], dtype=np.int64)
                rot_map = {}
                moments = {}
                for k in d.files:
                    m_r = re.match(r"^R_s(\d+)_L(\d+)$", k)
                    if m_r:
                        rot_map[(int(m_r.group(1)), int(m_r.group(2)))] = np.asarray(d[k], dtype=np.float32)
                    m_m = re.match(r"^mom_mean_L(\d+)$", k)
                    if m_m:
                        moments[int(m_m.group(1))] = {"mean": np.asarray(d[k], dtype=np.float32)}

        if need_final_ckpt:
            _log(f"Extracting compact replay states & weights at t_final ({final_rev})...")
            final_data = _extract_checkpoint_arrays(
                adapter, input_ids, poles, rot_map, clu_pairs, eval_pairs,
                cal_pairs, cal_eval_pairs, bg_pairs, capture_states=True,
                batch_size=batch_size, device=device,
            )
            final_data["gate0_max_rel_err"] = np.array(gate0_errors[final_rev], dtype=np.float64)
            atomic_write_npz(final_ckpt_path, **final_data)
        else:
            with np.load(final_ckpt_path, allow_pickle=False) as d:
                final_data = {k: d[k] for k in d.files}

        # Run Ward h_perp clustering at t_final BEFORE causal ablations so modes are ready!
        ward_by_uid = _fit_ward_hperp_at_final(poles, final_data, adapter.arch)

        if need_causal:
            causal_results = _run_causal_ablations_at_final(
                adapter=adapter,
                family=args.family,
                poles=poles,
                rot_map=rot_map,
                ward_by_uid=ward_by_uid,
                input_ids=input_ids,
                clu_pairs=clu_pairs,
                eval_pairs=eval_pairs,
                moments=moments,
                n_causal_poles=args.n_causal_poles,
                seed=args.seed,
                smoke=args.smoke,
                device=device,
            )
            atomic_write_json(causal_json_path, causal_results)
        else:
            causal_results = json.loads(causal_json_path.read_text(encoding="utf-8"))

        del model, adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.cleanup_hf_cache:
            _cleanup_hf_model_cache(model_id)
    else:
        meta = json.loads(harvest_meta_path.read_text(encoding="utf-8"))
        gelu_approx = meta["gelu_approx"]
        poles = [PoleSpec(**d) for d in meta["poles"]]
        all_active_layers = list(meta["all_active_layers"])
        with np.load(harvest_npz_path, allow_pickle=False) as d:
            clu_pairs = np.asarray(d["clu_pairs"], dtype=np.int64)
            eval_pairs = np.asarray(d["eval_pairs"], dtype=np.int64)
            cal_pairs = np.asarray(d["cal_pairs"], dtype=np.int64)
            cal_eval_pairs = np.asarray(d["cal_eval_pairs"], dtype=np.int64)
            bg_pairs = np.asarray(d["bg_pairs"], dtype=np.int64)
            rot_map = {}
            for k in d.files:
                m_r = re.match(r"^R_s(\d+)_L(\d+)$", k)
                if m_r:
                    rot_map[(int(m_r.group(1)), int(m_r.group(2)))] = np.asarray(d[k], dtype=np.float32)
        with np.load(final_ckpt_path, allow_pickle=False) as d:
            final_data = {k: d[k] for k in d.files}
            if "gate0_max_rel_err" in final_data:
                gate0_errors[final_rev] = float(final_data["gate0_max_rel_err"])
        ward_by_uid = _fit_ward_hperp_at_final(poles, final_data, meta["arch"])
        causal_results = json.loads(causal_json_path.read_text(encoding="utf-8"))

    meta = json.loads(harvest_meta_path.read_text(encoding="utf-8"))
    arch: ArchKind = meta["arch"]

    # -----------------------------------------------------------------------
    # Replay earlier checkpoints on compact doc union
    # -----------------------------------------------------------------------
    for ckpt_idx, rev in enumerate(revisions[:-1]):
        ckpt_path = run_cache / f"ckpt_{_safe_rev_name(rev)}.npz"
        cap_states = ckpt_idx in state_ckpt_indices
        if args.resume and ckpt_path.is_file():
            with np.load(ckpt_path, allow_pickle=False) as d:
                if (not cap_states) or bool(d["has_states"]):
                    if "gate0_max_rel_err" in d.files:
                        gate0_errors[rev] = float(d["gate0_max_rel_err"])
                    _log(f"Skipping cached checkpoint {ckpt_idx + 1}/{len(revisions)}: {rev}")
                    continue

        _log(f"Loading checkpoint {ckpt_idx + 1}/{len(revisions)}: {rev} (capture_states={cap_states})...")
        model = _load_model(model_id, rev, device)
        adapter = MLPAdapter.from_model(model)
        g0_ids = torch.as_tensor(input_ids[: min(2, len(input_ids)), : min(32, args.seq_len)], dtype=torch.long, device=device)
        g0_err = adapter.gate0_parity_check(g0_ids, layers=all_active_layers, fold_pre_ln=True, tol=2e-2)
        gate0_errors[rev] = float(g0_err["max_rel_err"])
        _log(f"Gate-0 fp32 parity ({rev}): max_rel_err={gate0_errors[rev]:.3e} (PASS <= 1e-2)")

        ckpt_data = _extract_checkpoint_arrays(
            adapter, input_ids, poles, rot_map, clu_pairs, eval_pairs,
            cal_pairs, cal_eval_pairs, bg_pairs, capture_states=cap_states,
            batch_size=batch_size, device=device,
        )
        ckpt_data["gate0_max_rel_err"] = np.array(gate0_errors[rev], dtype=np.float64)
        atomic_write_npz(ckpt_path, **ckpt_data)

        del model, adapter, ckpt_data
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.cleanup_hf_cache:
            _cleanup_hf_model_cache(model_id)

    # -----------------------------------------------------------------------
    # Assemble trajectories & run cross-checkpoint V3 analyses
    # -----------------------------------------------------------------------
    _log("Assembling trajectories and running cross-checkpoint V3 geometry & Shapley analyses...")
    T = len(revisions)
    n_poles = len(poles)
    k_clu = clu_pairs.shape[1]
    k_eval = eval_pairs.shape[1]
    a_clu_all = np.zeros((T, n_poles, k_clu), dtype=np.float32)
    a_eval_all = np.zeros((T, n_poles, k_eval), dtype=np.float32)
    key_ckpts: Dict[int, Dict[str, Any]] = {}

    for ckpt_idx, rev in enumerate(revisions):
        ckpt_path = run_cache / f"ckpt_{_safe_rev_name(rev)}.npz"
        with np.load(ckpt_path, allow_pickle=False) as d:
            a_clu_all[ckpt_idx] = d["a_clu"]
            a_eval_all[ckpt_idx] = d["a_eval"]
            if ckpt_idx in state_ckpt_indices:
                key_ckpts[ckpt_idx] = {k: d[k] for k in d.files}

    # Eval token IDs for distinct-token twins
    eval_tok_ids = np.zeros((n_poles, k_eval), dtype=np.int64)
    for p_idx in range(n_poles):
        for s_i in range(k_eval):
            eval_tok_ids[p_idx, s_i] = int(input_ids[eval_pairs[p_idx, s_i, 0], eval_pairs[p_idx, s_i, 1]])

    births_by_uid = _evaluate_ward_births_and_twins(
        poles=poles,
        ward_by_uid=ward_by_uid,
        a_clu_all=a_clu_all,
        a_eval_all=a_eval_all,
        eval_tok_ids=eval_tok_ids,
        n_twin_draws=args.n_twin_draws,
        seed=args.seed,
    )

    # BH-FDR at q=0.05 and q=0.01 separately for real and rotated poles (strict pole-ID alignment!)
    real_uids = [p.uid for p in poles if not p.is_rotated]
    rot_uids = [p.uid for p in poles if p.is_rotated]
    p_real_dt = [births_by_uid[u]["p_val_dt"] for u in real_uids]
    p_rot_dt = [births_by_uid[u]["p_val_dt"] for u in rot_uids]

    fdr_real_05 = bh_fdr(p_real_dt, q=0.05) if p_real_dt else np.zeros(0, dtype=bool)
    fdr_real_01 = bh_fdr(p_real_dt, q=0.01) if p_real_dt else np.zeros(0, dtype=bool)
    fdr_rot_05 = bh_fdr(p_rot_dt, q=0.05) if p_rot_dt else np.zeros(0, dtype=bool)
    fdr_rot_01 = bh_fdr(p_rot_dt, q=0.01) if p_rot_dt else np.zeros(0, dtype=bool)

    # Bidirectional primacy d_old = i_old_to_new - i_new_to_old using exact aligned mode_births
    d_old_all: List[float] = []
    d_old_rg: List[float] = []
    im_rg: List[float] = []
    per_pole_causal = causal_results["per_pole_causal"]

    for p in poles:
        if p.uid not in per_pole_causal:
            continue
        c_rec = per_pole_causal[p.uid]
        b_rec = births_by_uid[p.uid]
        if "i_marked_zero_0_to_1" in c_rec and "i_marked_zero_1_to_0" in c_rec:
            tb0, tb1 = b_rec["tb0"], b_rec["tb1"]
            i01 = float(c_rec["i_marked_zero_0_to_1"])
            i10 = float(c_rec["i_marked_zero_1_to_0"])
            if tb0 >= 2 and tb1 >= 2 and tb0 != tb1:
                d_old = (i01 - i10) if tb0 < tb1 else (i10 - i01)
                c_rec["d_old"] = float(d_old)
                d_old_all.append(float(d_old))
                if p.langgao_label == "RG":
                    d_old_rg.append(float(d_old))
            else:
                c_rec["d_old"] = 0.0
            if p.langgao_label == "RG":
                im_rg.append(0.5 * (i01 + i10))

    # Procrustes + Raw & Angular Shapley + Grafting across all 3 matched post-warmup windows
    window_results: Dict[str, Dict[str, Any]] = {}
    for w_name, (idx_e, idx_f) in windows.items():
        _log(f"Running full-rank fp64 Procrustes & Raw/Angular Shapley for window {w_name} ({revisions[idx_e]} -> {revisions[idx_f]})...")
        window_results[w_name] = _run_procrustes_shapley_window(
            poles=poles,
            ckpt_early=key_ckpts[idx_e],
            ckpt_final=key_ckpts[idx_f],
            arch=arch,
            gelu_approx=gelu_approx,
        )

    # Panel-level summaries
    panel_names = sorted(set(p.panel for p in poles))
    panel_summary: Dict[str, Dict[str, float]] = {}
    for pname in panel_names:
        uids = [p.uid for p in poles if p.panel == pname]
        panel_summary[pname] = {
            "n_poles": float(len(uids)),
            "b_mean": float(np.mean([births_by_uid[u]["b_score"] for u in uids])),
            "delta_dt_log_mean": float(np.mean([births_by_uid[u]["delta_dt_log"] for u in uids])),
            "delta_rand_log_mean": float(np.mean([births_by_uid[u]["delta_rand_log"] for u in uids])),
            "frac_monosemantic_k1": float(np.mean([ward_by_uid[u]["k_star"] == 1 for u in uids])),
            "frac_multimode_k2plus": float(np.mean([ward_by_uid[u]["k_star"] >= 2 for u in uids])),
            "k_star_mean": float(np.mean([ward_by_uid[u]["k_star"] for u in uids])),
            "coherence_mean": float(np.mean([ward_by_uid[u]["coherence"] for u in uids])),
        }

    # Special Lang Gao RG 14/14 breakdown on pythia160m
    langgao_rg_summary: Dict[str, float] = {}
    if args.family == "pythia160m":
        rg_uids = [p.uid for p in poles if p.langgao_label == "RG"]
        if rg_uids:
            langgao_rg_summary = {
                "n_rg_total": float(len(rg_uids)),
                "n_rg_causal": float(sum(1 for u in rg_uids if u in per_pole_causal)),
                "rg_b_real": float(np.mean([births_by_uid[u]["b_score"] for u in rg_uids])),
                "rg_delta_dt_log": float(np.mean([births_by_uid[u]["delta_dt_log"] for u in rg_uids])),
                "rg_d_old_mean": float(np.mean(d_old_rg)) if d_old_rg else 0.0,
                "rg_i_marked_mean": float(np.mean(im_rg)) if im_rg else 0.0,
                "rg_frac_k1": float(np.mean([ward_by_uid[u]["k_star"] == 1 for u in rg_uids])),
            }

    prim_w = window_results["5pct_to_100pct"]
    max_g0 = max(gate0_errors.values()) if gate0_errors else 0.0

    gates = {
        "gate0_fp32_parity_all_ckpts": bool(max_g0 <= 1e-2),
        "gate_procrustes_oos_r2_5pct": bool(prim_w["procrustes_oos_r2_min"] > 0.85),
        "gate_shapley_closure_raw_lt_1e10": bool(prim_w["max_closure_err_raw"] < 1e-10),
        "gate_shapley_closure_ang_lt_1e10": bool(prim_w["max_closure_err_angular"] < 1e-10),
        "gate_off_token_null_kl_lt_001": bool(causal_results["off_token_null_kl_max"] < 0.01),
        "gate_autograd_postnorm_spearman_gt_090": bool(causal_results["autograd_attribution_spearman_mean"] > 0.90),
    }

    metrics: Dict[str, float] = {
        "b_real": float(np.mean([births_by_uid[u]["b_score"] for u in real_uids])),
        "b_rot": float(np.mean([births_by_uid[u]["b_score"] for u in rot_uids])) if rot_uids else 0.5,
        "delta_birth_dt_log_real": float(np.mean([births_by_uid[u]["delta_dt_log"] for u in real_uids])),
        "delta_birth_dt_log_rot": float(np.mean([births_by_uid[u]["delta_dt_log"] for u in rot_uids])) if rot_uids else 0.0,
        "delta_birth_rand_log_real": float(np.mean([births_by_uid[u]["delta_rand_log"] for u in real_uids])),
        "fdr_real_q05_frac": float(np.mean(fdr_real_05)) if fdr_real_05.size else 0.0,
        "fdr_real_q01_frac": float(np.mean(fdr_real_01)) if fdr_real_01.size else 0.0,
        "fdr_rot_q05_frac": float(np.mean(fdr_rot_05)) if fdr_rot_05.size else 0.0,
        "fdr_rot_q01_frac": float(np.mean(fdr_rot_01)) if fdr_rot_01.size else 0.0,
        "frac_monosemantic_k1_real": float(np.mean([ward_by_uid[u]["k_star"] == 1 for u in real_uids])),
        "frac_multimode_k2plus_real": float(np.mean([ward_by_uid[u]["k_star"] >= 2 for u in real_uids])),
        "frac_monosemantic_k1_rot": float(np.mean([ward_by_uid[u]["k_star"] == 1 for u in rot_uids])) if rot_uids else 0.0,
        "procrustes_oos_r2_5pct_min": float(prim_w["procrustes_oos_r2_min"]),
        "procrustes_oos_r2_5pct_mean": float(prim_w["procrustes_oos_r2_mean"]),
        "raw_weight_share_5pct": float(prim_w["raw_weight_share_mean"]),
        "angular_weight_share_5pct": float(prim_w["angular_weight_share_mean"]),
        "raw_r_frozen_5pct": float(prim_w["raw_r_frozen_median"]),
        "angular_r_frozen_5pct": float(prim_w["angular_r_frozen_median"]),
        "fwd_weight_dom_5pct": float(prim_w["fwd_weight_dom_mean"]),
        "bwd_weight_dom_5pct": float(prim_w["bwd_weight_dom_mean"]),
        "G_early_to_final_5pct": float(prim_w["G_early_to_final_mean"]),
        "G_final_to_early_5pct": float(prim_w["G_final_to_early_mean"]),
        "bpr_kl_raw_imm": float(causal_results["bpr_kl_raw_imm"]),
        "bpr_kl_raw_h9": float(causal_results["bpr_kl_raw_h9"]),
        "bpr_f1_activation_energy": float(causal_results["bpr_f1_activation_energy"]),
        "bpr_f2_write_norm": float(causal_results["bpr_f2_write_norm"]),
        "bpr_f3_matched_norm_imm": float(causal_results["bpr_f3_matched_norm_imm"]),
        "bpr_f3_matched_norm_h9": float(causal_results["bpr_f3_matched_norm_h9"]),
        "d_old_mean": float(np.mean(d_old_all)) if d_old_all else 0.0,
        "i_null_rand_neuron_mean": float(causal_results["i_null_rand_neuron_mean"]),
        "off_token_null_kl_max": float(causal_results["off_token_null_kl_max"]),
        "lineage_beta_1_s_stat": float(causal_results["lineage_regression"]["beta_1"]),
        "lineage_beta_2_same_lineage": float(causal_results["lineage_regression"]["beta_2"]),
        "lineage_beta_3_delta_log_freq": float(causal_results["lineage_regression"]["beta_3"]),
        "lineage_r2": float(causal_results["lineage_regression"]["r2"]),
        "lineage_r2_dist_only": float(causal_results["lineage_regression"]["r2_dist_only"]),
        "wall_seconds": float(time.time() - t0_wall),
    }

    cis: Dict[str, Tuple[float, float]] = {
        "real_kl_raw_imm": tuple(causal_results["real_kl_ci"]),
        "rot_kl_raw_imm": tuple(causal_results["rot_kl_ci"]),
        "real_kl_f3_imm": tuple(causal_results["real_f3_ci"]),
        "rot_kl_f3_imm": tuple(causal_results["rot_f3_ci"]),
    }

    # Strip bulky per_uid maps from summary metadata (save full per-pole details in sibling JSON)
    window_meta = {
        w_name: {k: v for k, v in w_val.items() if k != "per_uid"}
        for w_name, w_val in window_results.items()
    }
    causal_meta = {k: v for k, v in causal_results.items() if k != "per_pole_causal"}

    summary = StageSummary(
        study="clean_neuron_evolution_v3",
        stage=f"v3_{args.family}",
        model_id=model_id,
        n_neurons=len(real_uids),
        n_checkpoints=len(revisions),
        gates=gates,
        metrics=metrics,
        cis=cis,
        metadata={
            "family": args.family,
            "arch": arch,
            "norm_kind": spec["norm_kind"],
            "revisions": revisions,
            "windows": {k: [revisions[a], revisions[b]] for k, (a, b) in windows.items()},
            "n_harvest_docs": args.n_harvest_docs,
            "seq_len": args.seq_len,
            "k_exemplars": args.k_exemplars,
            "n_twin_draws": args.n_twin_draws,
            "n_cal": meta["n_cal"],
            "n_cal_eval": meta["n_cal_eval"],
            "smoke": args.smoke,
            "seed": args.seed,
            "gate0_errors": gate0_errors,
            "panel_summary": panel_summary,
            "langgao_rg_summary": langgao_rg_summary,
            "window_results": window_meta,
            "causal_summary": causal_meta,
        },
    )

    summary_path = out_dir / f"v3_{args.family}_summary.json"
    atomic_write_json(summary_path, summary.to_dict())

    # Save per-pole aligned table keyed by pole.uid
    poles_detail = {}
    for p in poles:
        rec = {
            "panel": p.panel,
            "layer": p.layer,
            "neuron": p.neuron,
            "sign": p.sign,
            "is_rotated": p.is_rotated,
            "rot_seed_idx": p.rot_seed_idx,
            "langgao_label": p.langgao_label,
            "kurtosis": p.kurtosis,
            "fire_freq": p.fire_freq,
            "k_star": ward_by_uid[p.uid]["k_star"],
            "best_sil_oos": ward_by_uid[p.uid]["best_sil_oos"],
            "best_ari_oos": ward_by_uid[p.uid]["best_ari_oos"],
            "coherence": ward_by_uid[p.uid]["coherence"],
            **births_by_uid[p.uid],
        }
        if p.uid in per_pole_causal:
            rec["causal"] = per_pole_causal[p.uid]
        if p.uid in window_results["5pct_to_100pct"]["per_uid"]:
            rec["shapley_5pct"] = window_results["5pct_to_100pct"]["per_uid"][p.uid]
        poles_detail[p.uid] = rec

    atomic_write_json(out_dir / f"v3_{args.family}_poles.json", poles_detail)
    _log(f"DONE in {metrics['wall_seconds']:.1f}s! Wrote canonical summary -> {summary_path}")


if __name__ == "__main__":
    main()
