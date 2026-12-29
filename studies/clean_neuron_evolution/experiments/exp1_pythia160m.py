"""Stage 1: Direct Causal Audit of Pythia-160M Neuron Evolution (SPEC_V2 Exp 1).

Tests Lang Gao's exact 240 Pythia-160M neurons (`LangGao/pythia-160m-neuron-evolution`)
side-by-side against 240 layer-matched random Pythia-160M neurons AND 120 random-rotation
virtual MLP neurons across checkpoints (resumable per-checkpoint `.npz` cache).

All residual-stream hooks, LayerNorm folds, Shapley counterfactuals, causal ablations,
and KL divergences run strictly in fp32; Procrustes SVDs, Ward clustering, and QR bases
run strictly in fp64.

Outputs:
  - <out_dir>/exp1_pythia160m_summary.json  (canonical StageSummary schema)
  - <out_dir>/exp1_pythia160m_neurons.json  (per-neuron breakdown)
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from studies.clean_neuron_evolution.lib.decomposition import (
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
    eval_activation_fp32,
    fit_procrustes_fp64,
    shapley_decompose_fp32,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.schema import (
    CausalAblationResult,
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
    adjusted_rand_index,
    assign_nearest_centroid,
    evaluate_hinge_break_at,
    orthogonalize_residuals,
    sample_distinct_token_twins,
    sample_random_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)

DEFAULT_MODEL_ID = "EleutherAI/pythia-160m"
DEFAULT_HF_DATASET = "LangGao/pythia-160m-neuron-evolution"
DEFAULT_CKPTS = [
    "step1000",
    "step2000",
    "step4000",
    "step8000",
    "step12000",
    "step16000",
    "step24000",
    "step32000",
    "step40000",
    "step48000",
    "step56000",
    "step64000",
    "step72000",
    "step80000",
    "step96000",
    "step112000",
    "step128000",
    "step143000",
]
SMOKE_CKPTS = ["step4000", "step143000"]


@dataclass
class SubjectNeuron:
    uid: str                 # e.g. "langgao:L03N1234", "random:L03N567", "rot:L03V00"
    group: str               # "langgao_240" | "random_240" | "rotated_120"
    layer: int
    neuron: int              # real neuron index [0..d_mlp-1] or virtual basis index [0..n_rot_l-1]
    is_rotated: bool
    raw_label: str           # raw evolution label from LangGao or "random"/"rotated"
    canonical_label: str     # "RG" | "Superposition" | "Mixed" | "Replacement" | "Other" | "random" | "rotated"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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
        cols = list(table.column_names)
        rows = table.to_pylist()
        return cols, rows
    except ImportError:
        import pandas as pd
        df = pd.read_parquet(path)
        return list(df.columns), df.to_dict(orient="records")


def _detect_model_id_from_hf(dataset_id: str, requested_model_id: str) -> str:
    if requested_model_id != "auto":
        return requested_model_id
    try:
        from huggingface_hub import hf_hub_download
        readme_path = hf_hub_download(dataset_id, "README.md", repo_type="dataset")
        text = Path(readme_path).read_text(encoding="utf-8", errors="ignore").lower()
        if "pythia-160m-deduped" in text:
            return "EleutherAI/pythia-160m-deduped"
    except Exception:
        pass
    return DEFAULT_MODEL_ID


def load_langgao_neurons(
    dataset_id: str = DEFAULT_HF_DATASET,
    max_neurons: Optional[int] = None,
) -> Tuple[List[SubjectNeuron], Dict[str, Any]]:
    """Load Lang Gao's 240 Pythia-160M neurons and evolution labels from Hugging Face.

    Downloads `data/neurons.parquet` (and `data/lineages.parquet` if needed for labels)
    directly via `huggingface_hub.hf_hub_download`. Fails loudly with actual columns and
    sample rows if unreachable or schema is unrecognized.
    """
    from huggingface_hub import HfApi, hf_hub_download

    try:
        neurons_path = hf_hub_download(dataset_id, "data/neurons.parquet", repo_type="dataset")
    except Exception as exc:
        files = []
        try:
            files = HfApi().list_repo_files(dataset_id, repo_type="dataset")
        except Exception as list_exc:
            raise RuntimeError(
                f"Failed to download data/neurons.parquet from {dataset_id!r} ({exc}) "
                f"and failed to list repo files ({list_exc})."
            ) from exc
        raise RuntimeError(
            f"Failed to download data/neurons.parquet from {dataset_id!r}: {exc}. "
            f"Actual repo files: {files}"
        ) from exc

    cols, rows = _read_parquet_table(neurons_path)
    if not rows:
        raise RuntimeError(f"{dataset_id}/data/neurons.parquet is empty (columns={cols})")

    col_lower = {c.lower(): c for c in cols}

    def _find_col(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            if cand in col_lower:
                return col_lower[cand]
        return None

    layer_col = _find_col(["layer", "layer_idx", "layer_index", "l"])
    neuron_col = _find_col(["neuron", "neuron_idx", "neuron_index", "unit", "unit_idx", "n"])
    id_col = _find_col(["neuron_id", "id", "pole", "name"])
    label_col = _find_col([
        "evolution_type",
        "evolution_label",
        "evolution",
        "category",
        "label",
        "type",
        "mechanism",
        "class",
        "pattern",
        "lineage_type",
    ])

    if (layer_col is None or neuron_col is None) and id_col is None:
        raise RuntimeError(
            f"Unrecognized schema in {dataset_id}/data/neurons.parquet. "
            f"Columns={cols}. Sample rows={rows[:3]}"
        )

    # Optionally load data/lineages.parquet to enrich labels if neurons.parquet has no label col
    lineage_labels: Dict[Tuple[int, int], List[str]] = {}
    lineage_cols: List[str] = []
    if label_col is None:
        try:
            lin_path = hf_hub_download(dataset_id, "data/lineages.parquet", repo_type="dataset")
            lineage_cols, lin_rows = _read_parquet_table(lin_path)
            lin_lower = {c.lower(): c for c in lineage_cols}
            l_layer_col = next((lin_lower[c] for c in ["layer", "layer_idx", "l"] if c in lin_lower), None)
            l_neuron_col = next((lin_lower[c] for c in ["neuron", "neuron_idx", "unit", "n"] if c in lin_lower), None)
            l_id_col = next((lin_lower[c] for c in ["neuron_id", "id"] if c in lin_lower), None)
            l_lbl_col = next(
                (
                    lin_lower[c]
                    for c in [
                        "evolution_type",
                        "evolution_label",
                        "lineage_type",
                        "evolution",
                        "category",
                        "label",
                        "type",
                        "mechanism",
                        "pattern",
                    ]
                    if c in lin_lower
                ),
                None,
            )
            if l_lbl_col is not None:
                for r in lin_rows:
                    key = None
                    if l_layer_col is not None and l_neuron_col is not None:
                        key = (int(r[l_layer_col]), int(r[l_neuron_col]))
                    elif l_id_col is not None:
                        key = _parse_layer_neuron_id(r[l_id_col])
                    if key is not None and r.get(l_lbl_col) is not None:
                        lineage_labels.setdefault(key, []).append(str(r[l_lbl_col]))
        except Exception as exc:
            _log(f"Warning: could not read data/lineages.parquet for label enrichment: {exc}")

    seen: set[Tuple[int, int]] = set()
    subjects: List[SubjectNeuron] = []
    for r in rows:
        if layer_col is not None and neuron_col is not None:
            lyr = int(r[layer_col])
            nrn = int(r[neuron_col])
        else:
            parsed = _parse_layer_neuron_id(r[id_col])
            if parsed is None:
                raise RuntimeError(
                    f"Could not parse (layer, neuron) from column {id_col!r} value={r[id_col]!r}. "
                    f"Columns={cols}. Sample rows={rows[:3]}"
                )
            lyr, nrn = parsed

        if (lyr, nrn) in seen:
            continue
        seen.add((lyr, nrn))

        rec_obj = r.get("recursive")
        if isinstance(rec_obj, dict) and rec_obj.get("label") is not None:
            raw_lbl = str(rec_obj["label"])
            canon_lbl = _canonicalize_evolution_label(raw_lbl)
        elif label_col is not None:
            raw_lbl = str(r.get(label_col, "Other"))
            canon_lbl = _canonicalize_evolution_label(raw_lbl)
        elif (lyr, nrn) in lineage_labels:
            lbls = lineage_labels[(lyr, nrn)]
            canon_set = {_canonicalize_evolution_label(x) for x in lbls}
            raw_lbl = "|".join(sorted(set(lbls)))
            if len(canon_set) == 1:
                canon_lbl = next(iter(canon_set))
            elif "RG" in canon_set and "Superposition" in canon_set:
                canon_lbl = "Mixed"
            else:
                canon_lbl = sorted(canon_set)[0]
        else:
            raw_lbl = "unlabeled"
            canon_lbl = "Other"

        subjects.append(
            SubjectNeuron(
                uid=f"langgao:L{lyr:02d}N{nrn}",
                group="langgao_240",
                layer=lyr,
                neuron=nrn,
                is_rotated=False,
                raw_label=raw_lbl,
                canonical_label=canon_lbl,
            )
        )

    if not subjects:
        raise RuntimeError(
            f"Parsed 0 neurons from {dataset_id}/data/neurons.parquet. "
            f"Columns={cols}. Sample rows={rows[:3]}"
        )

    if max_neurons is not None and len(subjects) > max_neurons:
        # Stratified deterministic subsample across layers
        by_layer: Dict[int, List[SubjectNeuron]] = {}
        for s in subjects:
            by_layer.setdefault(s.layer, []).append(s)
        chosen: List[SubjectNeuron] = []
        layers_sorted = sorted(by_layer.keys())
        # Prefer non-layer-0 neurons in smoke mode so causal ablation has upstream layers
        nonzero_layers = [l for l in layers_sorted if l >= 1]
        pick_layers = nonzero_layers if nonzero_layers else layers_sorted
        idx_per_layer = {l: 0 for l in pick_layers}
        while len(chosen) < max_neurons:
            added = False
            for l in pick_layers:
                if idx_per_layer[l] < len(by_layer[l]) and len(chosen) < max_neurons:
                    chosen.append(by_layer[l][idx_per_layer[l]])
                    idx_per_layer[l] += 1
                    added = True
            if not added:
                break
        subjects = chosen

    meta = {
        "dataset_id": dataset_id,
        "neurons_columns": cols,
        "lineages_columns": lineage_cols,
        "label_source": label_col if label_col is not None else ("lineages.parquet" if lineage_labels else "none"),
        "n_loaded": len(subjects),
        "label_counts": {
            lbl: sum(1 for s in subjects if s.canonical_label == lbl)
            for lbl in sorted({s.canonical_label for s in subjects})
        },
    }
    return subjects, meta


def sample_random_matched_neurons(
    group_a: Sequence[SubjectNeuron],
    d_mlp: int,
    seed: int = 42,
) -> List[SubjectNeuron]:
    """Sample layer-matched random neurons strictly disjoint from Group A."""
    rng = np.random.default_rng(seed)
    used_by_layer: Dict[int, set[int]] = {}
    count_by_layer: Dict[int, int] = {}
    for s in group_a:
        used_by_layer.setdefault(s.layer, set()).add(s.neuron)
        count_by_layer[s.layer] = count_by_layer.get(s.layer, 0) + 1

    group_b: List[SubjectNeuron] = []
    for lyr in sorted(count_by_layer.keys()):
        needed = count_by_layer[lyr]
        used = used_by_layer[lyr]
        avail = np.array([n for n in range(d_mlp) if n not in used], dtype=np.int64)
        if avail.size < needed:
            raise ValueError(f"Layer {lyr} has only {avail.size} available neurons, need {needed}")
        picked = np.sort(rng.choice(avail, size=needed, replace=False))
        for nrn in picked.tolist():
            group_b.append(
                SubjectNeuron(
                    uid=f"random:L{lyr:02d}N{nrn}",
                    group="random_240",
                    layer=lyr,
                    neuron=int(nrn),
                    is_rotated=False,
                    raw_label="random",
                    canonical_label="random",
                )
            )
    return group_b


def build_rotated_controls(
    active_layers: Sequence[int],
    d_mlp: int,
    n_total_rotated: int = 120,
) -> Tuple[List[SubjectNeuron], Dict[int, np.ndarray]]:
    """Build Haar-random orthogonal MLP rotation controls R_l in O(d_mlp) per layer.

    Returns:
      - List of SubjectNeuron for virtual rotated neurons
      - Dict[layer -> R_sub [d_mlp, n_rot_l] in fp32] (columns of fp64 QR basis)
    """
    layers = sorted(set(int(l) for l in active_layers))
    n_layers = len(layers)
    base_per_layer = n_total_rotated // n_layers
    rem = n_total_rotated % n_layers

    subjects: List[SubjectNeuron] = []
    rot_sub_by_layer: Dict[int, np.ndarray] = {}

    for i, lyr in enumerate(layers):
        k = base_per_layer + (1 if i < rem else 0)
        if k <= 0:
            continue
        R_full = make_random_rotation_basis(d_mlp, seed=100 + lyr)  # fp64 [d_mlp, d_mlp]
        R_sub = np.ascontiguousarray(R_full[:, :k], dtype=np.float32)  # [d_mlp, k]
        rot_sub_by_layer[lyr] = R_sub
        for v in range(k):
            subjects.append(
                SubjectNeuron(
                    uid=f"rot:L{lyr:02d}V{v:02d}",
                    group="rotated_120",
                    layer=lyr,
                    neuron=v,
                    is_rotated=True,
                    raw_label="rotated",
                    canonical_label="rotated",
                )
            )
    return subjects, rot_sub_by_layer


def _doc_13grams(text: str) -> List[bytes]:
    words = text.lower().split()
    if len(words) < 13:
        return []
    return [
        hashlib.blake2b(" ".join(words[i : i + 13]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(words) - 12)
    ]


def load_corpus_and_split(
    tokenizer: Any,
    corpus_name: str,
    n_docs: int,
    seq_len: int,
    seed: int,
    work_dir: Path,
) -> Dict[str, Any]:
    """Load deduplicated public text corpus and perform strict 3-way document-disjoint split.

    Caches to `<work_dir>/corpus_split.npz` so resumed runs use the exact same documents.
    Split: D_select (20%), D_cluster (40%), D_eval (40%).
    """
    cache_path = work_dir / "corpus_split.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if (
            int(data["token_ids"].shape[0]) == n_docs
            and int(data["token_ids"].shape[1]) == seq_len
        ):
            _log(f"Loaded cached corpus split from {cache_path}")
            return {
                "token_ids": data["token_ids"].astype(np.int64),
                "select_docs": data["select_docs"].astype(np.int64),
                "cluster_docs": data["cluster_docs"].astype(np.int64),
                "eval_docs": data["eval_docs"].astype(np.int64),
                "corpus_used": str(data["corpus_used"].item()),
            }

    from datasets import load_dataset

    def _iter_texts(name: str):
        if name == "fineweb":
            ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
            for row in ds:
                yield str(row.get("text", ""))
        elif name == "c4":
            ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
            for row in ds:
                yield str(row.get("text", ""))
        elif name == "wikitext":
            ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
            buf: List[str] = []
            for row in ds:
                line = str(row.get("text", "")).strip()
                if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
                    if buf:
                        yield "\n".join(buf)
                        buf = []
                elif line:
                    buf.append(line)
            if buf:
                yield "\n".join(buf)
        else:
            raise ValueError(f"Unsupported corpus: {name!r}")

    candidates = [corpus_name]
    for fb in ("wikitext", "c4"):
        if fb not in candidates:
            candidates.append(fb)

    accepted_ids: List[List[int]] = []
    corpus_used = corpus_name
    seen_exact: set[bytes] = set()
    seen_13grams: set[bytes] = set()

    for cname in candidates:
        try:
            _log(f"Streaming/loading corpus {cname!r} (target={n_docs} docs x {seq_len} tokens)...")
            accepted_ids = []
            seen_exact.clear()
            seen_13grams.clear()
            for text in _iter_texts(cname):
                text = text.strip()
                if len(text) < seq_len * 3:
                    continue
                h_exact = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                if h_exact in seen_exact:
                    continue
                grams = _doc_13grams(text)
                if grams:
                    overlap = sum(1 for g in grams if g in seen_13grams) / float(len(grams))
                    if overlap > 0.20:
                        continue
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) < seq_len:
                    continue
                accepted_ids.append(ids[:seq_len])
                seen_exact.add(h_exact)
                seen_13grams.update(grams)
                if len(accepted_ids) >= n_docs:
                    break
            if len(accepted_ids) >= n_docs:
                corpus_used = cname
                break
            _log(f"Corpus {cname!r} yielded only {len(accepted_ids)}/{n_docs} docs; trying fallback...")
        except Exception as exc:
            _log(f"Corpus {cname!r} failed ({exc}); trying fallback...")

    if len(accepted_ids) < n_docs:
        raise RuntimeError(f"Could not collect {n_docs} deduplicated documents of length {seq_len}")

    token_ids = np.asarray(accepted_ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_docs)
    n_select = max(4, int(round(0.20 * n_docs)))
    n_cluster = max(4, int(round(0.40 * n_docs)))
    n_eval = n_docs - n_select - n_cluster
    if n_eval < 4:
        raise ValueError(f"n_docs={n_docs} too small for 3-way split")

    select_docs = np.sort(perm[:n_select]).astype(np.int64)
    cluster_docs = np.sort(perm[n_select : n_select + n_cluster]).astype(np.int64)
    eval_docs = np.sort(perm[n_select + n_cluster :]).astype(np.int64)

    # Assert strict 3-way disjointness
    assert len(set(select_docs.tolist()) & set(cluster_docs.tolist())) == 0
    assert len(set(select_docs.tolist()) & set(eval_docs.tolist())) == 0
    assert len(set(cluster_docs.tolist()) & set(eval_docs.tolist())) == 0

    atomic_write_npz(
        cache_path,
        token_ids=token_ids,
        select_docs=select_docs,
        cluster_docs=cluster_docs,
        eval_docs=eval_docs,
        corpus_used=np.array(corpus_used),
    )
    _log(
        f"Prepared corpus={corpus_used!r}: {n_docs} docs x {seq_len} toks "
        f"(D_select={len(select_docs)}, D_cluster={len(cluster_docs)}, D_eval={len(eval_docs)})"
    )
    return {
        "token_ids": token_ids,
        "select_docs": select_docs,
        "cluster_docs": cluster_docs,
        "eval_docs": eval_docs,
        "corpus_used": corpus_used,
    }


def _load_pythia_fp32(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
    )
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _cleanup_hf_revision_cache(model_id: str, revision: str) -> None:
    """Remove only the HF snapshot directory for a specific revision to keep disk lean."""
    try:
        from huggingface_hub import snapshot_download
        snap_dir = snapshot_download(model_id, revision=revision, local_files_only=True)
        if snap_dir and os.path.isdir(snap_dir):
            shutil.rmtree(snap_dir, ignore_errors=True)
    except Exception:
        pass


def run_final_discovery_pass(
    model_id: str,
    final_rev: str,
    subjects: Sequence[SubjectNeuron],
    rot_sub_by_layer: Dict[int, np.ndarray],
    corpus: Dict[str, Any],
    active_layers: Sequence[int],
    k_exemplars: int,
    k_bg: int,
    n_cal: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    work_dir: Path,
) -> Dict[str, Any]:
    """Pass 0 at step143000: Gate-0 parity, corpus mean_a on D_select, and max-1-per-doc
    top-K exemplar selection on D_cluster and D_eval for all real & rotated subjects.
    """
    manifest_path = work_dir / "tracking_manifest.npz"
    meta_path = work_dir / "tracking_manifest_meta.json"
    if manifest_path.exists() and meta_path.exists():
        _log(f"Loaded cached tracking manifest from {manifest_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrs = np.load(manifest_path, allow_pickle=False)
        return {"meta": meta, "arrays": {k: arrs[k] for k in arrs.files}}

    _log(f"Running Pass 0 (discovery + Gate-0 parity) on {model_id}@{final_rev}...")
    model = _load_pythia_fp32(model_id, final_rev, device)
    adapter = MLPAdapter.from_model(model)

    token_ids = corpus["token_ids"]
    select_docs = corpus["select_docs"]
    cluster_docs = corpus["cluster_docs"]
    eval_docs = corpus["eval_docs"]
    n_docs, seq_len = token_ids.shape

    # Gate-0 parity check at step143000 (strictly fp32, tol=1e-2)
    probe_ids = torch.as_tensor(token_ids[select_docs[:4]], dtype=torch.long, device=device)
    gate0_final = adapter.gate0_parity_check(
        input_ids=probe_ids,
        layers=active_layers,
        fold_pre_ln=True,
        tol=1e-2,
    )
    _log(f"Gate-0 parity @ {final_rev}: max_rel_err={gate0_final['max_rel_err']:.3e} (PASS)")

    # Group subjects by layer
    real_by_layer: Dict[int, List[SubjectNeuron]] = {l: [] for l in active_layers}
    rot_by_layer: Dict[int, List[SubjectNeuron]] = {l: [] for l in active_layers}
    for s in subjects:
        if s.is_rotated:
            rot_by_layer[s.layer].append(s)
        else:
            real_by_layer[s.layer].append(s)

    real_idx_t = {
        l: torch.as_tensor([s.neuron for s in real_by_layer[l]], dtype=torch.long, device=device)
        for l in active_layers
    }
    rot_mat_t = {
        l: torch.as_tensor(rot_sub_by_layer[l], dtype=torch.float32, device=device)
        for l in active_layers
        if l in rot_sub_by_layer
    }

    # Accumulators:
    # 1. D_select mean activation per layer (all d_mlp neurons, for exact mean ablation)
    mean_a_sum = {l: np.zeros(adapter.d_mlp, dtype=np.float64) for l in range(adapter.n_layers)}
    mean_a_count = 0

    # 2. Per-doc max activation & argmax token position for D_cluster and D_eval
    # Shapes: [n_split_docs, n_subj_l]
    doc_split_map = np.full(n_docs, -1, dtype=np.int64)
    doc_local_idx = np.full(n_docs, -1, dtype=np.int64)
    for i, d in enumerate(select_docs.tolist()):
        doc_split_map[d] = 0
        doc_local_idx[d] = i
    for i, d in enumerate(cluster_docs.tolist()):
        doc_split_map[d] = 1
        doc_local_idx[d] = i
    for i, d in enumerate(eval_docs.tolist()):
        doc_split_map[d] = 2
        doc_local_idx[d] = i

    n_cl = len(cluster_docs)
    n_ev = len(eval_docs)
    cl_max_real = {l: np.full((n_cl, len(real_by_layer[l])), -1e30, dtype=np.float32) for l in active_layers}
    cl_pos_real = {l: np.zeros((n_cl, len(real_by_layer[l])), dtype=np.int32) for l in active_layers}
    ev_max_real = {l: np.full((n_ev, len(real_by_layer[l])), -1e30, dtype=np.float32) for l in active_layers}
    ev_pos_real = {l: np.zeros((n_ev, len(real_by_layer[l])), dtype=np.int32) for l in active_layers}

    cl_max_rot = {l: np.full((n_cl, len(rot_by_layer[l])), -1e30, dtype=np.float32) for l in active_layers}
    cl_pos_rot = {l: np.zeros((n_cl, len(rot_by_layer[l])), dtype=np.int32) for l in active_layers}
    ev_max_rot = {l: np.full((n_ev, len(rot_by_layer[l])), -1e30, dtype=np.float32) for l in active_layers}
    ev_pos_rot = {l: np.zeros((n_ev, len(rot_by_layer[l])), dtype=np.int32) for l in active_layers}

    all_layers = list(range(adapter.n_layers))

    for start in range(0, n_docs, batch_size):
        end = min(n_docs, start + batch_size)
        b_ids = torch.as_tensor(token_ids[start:end], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=all_layers, fold_pre_ln=True)

        b_docs = np.arange(start, end)
        sel_mask = doc_split_map[b_docs] == 0
        cl_mask = doc_split_map[b_docs] == 1
        ev_mask = doc_split_map[b_docs] == 2

        if np.any(sel_mask):
            sel_b = torch.as_tensor(np.nonzero(sel_mask)[0], dtype=torch.long, device=device)
            mean_a_count += int(sel_b.numel()) * seq_len
            for l in all_layers:
                a_sel = io[l]["a"][sel_b]  # [B_sel, T, d_mlp]
                mean_a_sum[l] += a_sel.sum(dim=(0, 1)).to(torch.float64).cpu().numpy()

        for l in active_layers:
            a_l = io[l]["a"]  # [B, T, d_mlp]
            if real_by_layer[l]:
                a_real = a_l[:, :, real_idx_t[l]]  # [B, T, n_r]
                mx, argmx = a_real.max(dim=1)      # [B, n_r]
                mx_np = mx.cpu().numpy()
                pos_np = argmx.cpu().numpy().astype(np.int32)
                if np.any(cl_mask):
                    loc = doc_local_idx[b_docs[cl_mask]]
                    cl_max_real[l][loc] = mx_np[cl_mask]
                    cl_pos_real[l][loc] = pos_np[cl_mask]
                if np.any(ev_mask):
                    loc = doc_local_idx[b_docs[ev_mask]]
                    ev_max_real[l][loc] = mx_np[ev_mask]
                    ev_pos_real[l][loc] = pos_np[ev_mask]

            if rot_by_layer[l]:
                a_rot = torch.matmul(a_l, rot_mat_t[l])  # [B, T, n_v]
                mx, argmx = a_rot.max(dim=1)
                mx_np = mx.cpu().numpy()
                pos_np = argmx.cpu().numpy().astype(np.int32)
                if np.any(cl_mask):
                    loc = doc_local_idx[b_docs[cl_mask]]
                    cl_max_rot[l][loc] = mx_np[cl_mask]
                    cl_pos_rot[l][loc] = pos_np[cl_mask]
                if np.any(ev_mask):
                    loc = doc_local_idx[b_docs[ev_mask]]
                    ev_max_rot[l][loc] = mx_np[ev_mask]
                    ev_pos_rot[l][loc] = pos_np[ev_mask]

    mean_a_all = np.stack(
        [(mean_a_sum[l] / max(mean_a_count, 1)).astype(np.float32) for l in all_layers],
        axis=0,
    )  # [n_layers, d_mlp]

    # Fixed Procrustes calibration positions strictly on D_select
    rng = np.random.default_rng(seed + 777)
    n_cal_actual = min(n_cal, len(select_docs) * 4)
    cal_pos_list: List[Tuple[int, int]] = []
    cal_doc_choices = rng.choice(select_docs, size=n_cal_actual, replace=True)
    cal_tok_choices = rng.integers(1, seq_len, size=n_cal_actual)
    for d, p in zip(cal_doc_choices.tolist(), cal_tok_choices.tolist()):
        cal_pos_list.append((int(d), int(p)))
    cal_positions = np.asarray(cal_pos_list, dtype=np.int32)  # [N_cal, 2]

    # Fixed background positions strictly on D_eval (<= 1 token per doc)
    k_bg_actual = min(k_bg, len(eval_docs))
    bg_docs = np.sort(rng.choice(eval_docs, size=k_bg_actual, replace=False))
    bg_toks = rng.integers(1, seq_len, size=k_bg_actual)
    bg_positions = np.stack([bg_docs, bg_toks], axis=1).astype(np.int32)  # [K_bg, 2]

    # Build per-layer deduplicated tracked position tables and per-neuron exemplar indices
    k_cl_actual = min(k_exemplars, n_cl)
    k_ev_actual = min(k_exemplars, n_ev)

    npz_dict: Dict[str, Any] = {
        "mean_a_all": mean_a_all,
        "cal_positions": cal_positions,
        "bg_positions": bg_positions,
    }

    for l in active_layers:
        pos_to_id: Dict[Tuple[int, int], int] = {}
        pos_list: List[Tuple[int, int]] = []

        def _intern(doc_i: int, tok_p: int) -> int:
            key = (int(doc_i), int(tok_p))
            if key not in pos_to_id:
                pos_to_id[key] = len(pos_list)
                pos_list.append(key)
            return pos_to_id[key]

        bg_track_idx = np.array([_intern(d, p) for d, p in bg_positions.tolist()], dtype=np.int32)

        n_r = len(real_by_layer[l])
        cl_idx_real = np.zeros((n_r, k_cl_actual), dtype=np.int32)
        ev_idx_real = np.zeros((n_r, k_ev_actual), dtype=np.int32)
        for j in range(n_r):
            top_cl = np.argsort(-cl_max_real[l][:, j], kind="mergesort")[:k_cl_actual]
            for r_i, loc in enumerate(top_cl.tolist()):
                cl_idx_real[j, r_i] = _intern(int(cluster_docs[loc]), int(cl_pos_real[l][loc, j]))
            top_ev = np.argsort(-ev_max_real[l][:, j], kind="mergesort")[:k_ev_actual]
            for r_i, loc in enumerate(top_ev.tolist()):
                ev_idx_real[j, r_i] = _intern(int(eval_docs[loc]), int(ev_pos_real[l][loc, j]))

        n_v = len(rot_by_layer[l])
        cl_idx_rot = np.zeros((n_v, k_cl_actual), dtype=np.int32)
        ev_idx_rot = np.zeros((n_v, k_ev_actual), dtype=np.int32)
        for v in range(n_v):
            top_cl = np.argsort(-cl_max_rot[l][:, v], kind="mergesort")[:k_cl_actual]
            for r_i, loc in enumerate(top_cl.tolist()):
                cl_idx_rot[v, r_i] = _intern(int(cluster_docs[loc]), int(cl_pos_rot[l][loc, v]))
            top_ev = np.argsort(-ev_max_rot[l][:, v], kind="mergesort")[:k_ev_actual]
            for r_i, loc in enumerate(top_ev.tolist()):
                ev_idx_rot[v, r_i] = _intern(int(eval_docs[loc]), int(ev_pos_rot[l][loc, v]))

        npz_dict[f"tracked_pos_l{l}"] = np.asarray(pos_list, dtype=np.int32)
        npz_dict[f"bg_idx_l{l}"] = bg_track_idx
        npz_dict[f"cl_idx_real_l{l}"] = cl_idx_real
        npz_dict[f"ev_idx_real_l{l}"] = ev_idx_real
        npz_dict[f"cl_idx_rot_l{l}"] = cl_idx_rot
        npz_dict[f"ev_idx_rot_l{l}"] = ev_idx_rot

    meta = {
        "gate0_final": gate0_final,
        "gelu_approx": adapter.gelu_approx,
        "d_model": adapter.d_model,
        "d_mlp": adapter.d_mlp,
        "n_layers": adapter.n_layers,
        "k_cl_actual": k_cl_actual,
        "k_ev_actual": k_ev_actual,
        "k_bg_actual": k_bg_actual,
        "n_cal_actual": n_cal_actual,
    }

    atomic_write_npz(manifest_path, **npz_dict)
    atomic_write_json(meta_path, meta)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"meta": meta, "arrays": npz_dict}


def extract_checkpoint_npz(
    model_id: str,
    revision: str,
    run_gate0: bool,
    subjects: Sequence[SubjectNeuron],
    rot_sub_by_layer: Dict[int, np.ndarray],
    corpus: Dict[str, Any],
    manifest: Dict[str, Any],
    active_layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    work_dir: Path,
    cleanup_hf_cache: bool,
    keep_cached: bool,
) -> Tuple[Path, Optional[Dict[str, float]]]:
    """Extract and atomically cache compact fp32 arrays for one Pythia checkpoint."""
    ckpt_path = work_dir / f"ckpt_{revision}.npz"
    gate0_path = work_dir / f"gate0_{revision}.json"
    if ckpt_path.exists():
        g0 = json.loads(gate0_path.read_text(encoding="utf-8")) if gate0_path.exists() else None
        _log(f"Checkpoint {revision}: found cached {ckpt_path.name}, skipping.")
        return ckpt_path, g0

    t0 = time.time()
    _log(f"Extracting checkpoint {revision}...")
    model = _load_pythia_fp32(model_id, revision, device)
    adapter = MLPAdapter.from_model(model)

    token_ids = corpus["token_ids"]
    select_docs = corpus["select_docs"]
    n_docs = token_ids.shape[0]

    gate0_res: Optional[Dict[str, float]] = None
    if run_gate0:
        probe_ids = torch.as_tensor(token_ids[select_docs[:4]], dtype=torch.long, device=device)
        gate0_res = adapter.gate0_parity_check(
            input_ids=probe_ids,
            layers=active_layers,
            fold_pre_ln=True,
            tol=1e-2,
        )
        atomic_write_json(gate0_path, gate0_res)
        _log(f"Gate-0 parity @ {revision}: max_rel_err={gate0_res['max_rel_err']:.3e} (PASS)")

    arrs = manifest["arrays"]
    cal_positions = arrs["cal_positions"]  # [N_cal, 2]
    n_cal = cal_positions.shape[0]
    d_model = adapter.d_model

    # Build doc -> list of (global_idx, tok_pos) lookup for calibration and per-layer tracked pos
    cal_by_doc: Dict[int, List[Tuple[int, int]]] = {}
    for g_i, (d, p) in enumerate(cal_positions.tolist()):
        cal_by_doc.setdefault(int(d), []).append((g_i, int(p)))

    real_by_layer: Dict[int, List[int]] = {l: [] for l in active_layers}
    for s in subjects:
        if not s.is_rotated:
            real_by_layer[s.layer].append(s.neuron)

    real_idx_t = {
        l: torch.as_tensor(real_by_layer[l], dtype=torch.long, device=device)
        for l in active_layers
    }
    rot_mat_t = {
        l: torch.as_tensor(rot_sub_by_layer[l], dtype=torch.float32, device=device)
        for l in active_layers
        if l in rot_sub_by_layer
    }

    tracked_by_layer_doc: Dict[int, Dict[int, List[Tuple[int, int]]]] = {}
    h_in_out: Dict[int, np.ndarray] = {}
    a_real_out: Dict[int, np.ndarray] = {}
    a_rot_out: Dict[int, np.ndarray] = {}
    h_cal_out = {l: np.zeros((n_cal, d_model), dtype=np.float32) for l in active_layers}

    for l in active_layers:
        tpos = arrs[f"tracked_pos_l{l}"]
        m_l = tpos.shape[0]
        h_in_out[l] = np.zeros((m_l, d_model), dtype=np.float32)
        a_real_out[l] = np.zeros((m_l, len(real_by_layer[l])), dtype=np.float32)
        n_v = rot_sub_by_layer[l].shape[1] if l in rot_sub_by_layer else 0
        a_rot_out[l] = np.zeros((m_l, n_v), dtype=np.float32)
        dmap: Dict[int, List[Tuple[int, int]]] = {}
        for g_i, (d, p) in enumerate(tpos.tolist()):
            dmap.setdefault(int(d), []).append((g_i, int(p)))
        tracked_by_layer_doc[l] = dmap

    # Identify docs actually needed (union of cal_by_doc and tracked_by_layer_doc)
    needed_docs_set: set[int] = set(cal_by_doc.keys())
    for l in active_layers:
        needed_docs_set.update(tracked_by_layer_doc[l].keys())
    needed_docs = sorted(needed_docs_set)

    for start in range(0, len(needed_docs), batch_size):
        b_doc_ids = needed_docs[start : start + batch_size]
        b_ids = torch.as_tensor(token_ids[b_doc_ids], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=active_layers, fold_pre_ln=True)

        # Calibration captures
        cal_b, cal_p, cal_g = [], [], []
        for local_b, doc_id in enumerate(b_doc_ids):
            if doc_id in cal_by_doc:
                for g_i, tok_p in cal_by_doc[doc_id]:
                    cal_b.append(local_b)
                    cal_p.append(tok_p)
                    cal_g.append(g_i)

        if cal_g:
            cb_t = torch.as_tensor(cal_b, dtype=torch.long, device=device)
            cp_t = torch.as_tensor(cal_p, dtype=torch.long, device=device)
            cg_np = np.asarray(cal_g, dtype=np.int64)
            for l in active_layers:
                h_cal_out[l][cg_np] = io[l]["h_in"][cb_t, cp_t].cpu().numpy()

        # Tracked exemplar captures per layer
        for l in active_layers:
            tb, tp, tg = [], [], []
            dmap = tracked_by_layer_doc[l]
            for local_b, doc_id in enumerate(b_doc_ids):
                if doc_id in dmap:
                    for g_i, tok_p in dmap[doc_id]:
                        tb.append(local_b)
                        tp.append(tok_p)
                        tg.append(g_i)
            if not tg:
                continue
            tb_t = torch.as_tensor(tb, dtype=torch.long, device=device)
            tp_t = torch.as_tensor(tp, dtype=torch.long, device=device)
            tg_np = np.asarray(tg, dtype=np.int64)

            h_in_out[l][tg_np] = io[l]["h_in"][tb_t, tp_t].cpu().numpy()
            a_sel = io[l]["a"][tb_t, tp_t]  # [N_pts, d_mlp]
            if real_by_layer[l]:
                a_real_out[l][tg_np] = a_sel[:, real_idx_t[l]].cpu().numpy()
            if l in rot_mat_t:
                a_rot_out[l][tg_np] = torch.matmul(a_sel, rot_mat_t[l]).cpu().numpy()

    # Extract full-layer folded Pre-LN weights in fp32
    out_npz: Dict[str, Any] = {}
    for l in active_layers:
        wdict = adapter._extract_layer_weights_fp32_torch(l, fold_pre_ln=True)
        out_npz[f"W_in_l{l}"] = wdict["W_in"].cpu().numpy().astype(np.float32)
        out_npz[f"b_in_l{l}"] = wdict["b_in"].cpu().numpy().astype(np.float32)
        out_npz[f"h_cal_l{l}"] = h_cal_out[l]
        out_npz[f"h_in_l{l}"] = h_in_out[l]
        out_npz[f"a_real_l{l}"] = a_real_out[l]
        out_npz[f"a_rot_l{l}"] = a_rot_out[l]

    atomic_write_npz(ckpt_path, **out_npz)
    _log(f"Saved {ckpt_path.name} in {time.time() - t0:.1f}s")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if cleanup_hf_cache and not keep_cached:
        _cleanup_hf_revision_cache(model_id, revision)

    return ckpt_path, gate0_res


def _gelu_np_fp32(z: np.ndarray, approx: str) -> np.ndarray:
    from scipy.special import erf
    z32 = np.asarray(z, dtype=np.float32)
    if approx == "none":
        return (np.float32(0.5) * z32 * (np.float32(1.0) + erf(z32 / np.float32(math.sqrt(2.0))))).astype(np.float32)
    c = np.float32(0.044715)
    s = np.float32(math.sqrt(2.0 / math.pi))
    return (np.float32(0.5) * z32 * (np.float32(1.0) + np.tanh(s * (z32 + c * z32 * z32 * z32)))).astype(np.float32)


def _shapley_rotated_fp32(
    W1_full: np.ndarray,
    b1_full: np.ndarray,
    h1: np.ndarray,
    W2_full: np.ndarray,
    b2_full: np.ndarray,
    h2: np.ndarray,
    r_vec: np.ndarray,
    gelu_approx: str,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Exact 2-player Shapley decomposition for a rotated virtual neuron r_v^T GELU(h W^T + b)."""
    def _eval(W: np.ndarray, b: np.ndarray, h: np.ndarray) -> np.ndarray:
        z = np.matmul(h.astype(np.float32), W.T.astype(np.float32)) + b.astype(np.float32)
        a_full = _gelu_np_fp32(z, gelu_approx)
        return np.matmul(a_full, r_vec.astype(np.float32)).astype(np.float32)

    f11 = _eval(W1_full, b1_full, h1)
    f22 = _eval(W2_full, b2_full, h2)
    f21 = _eval(W2_full, b2_full, h1)
    f12 = _eval(W1_full, b1_full, h2)

    delta_a = (f22 - f11).astype(np.float32)
    delta_wt = (np.float32(0.5) * ((f21 - f11) + (f22 - f12))).astype(np.float32)
    delta_up = (np.float32(0.5) * ((f12 - f11) + (f22 - f21))).astype(np.float32)
    inter = (f22 - f21 - f12 + f11).astype(np.float32)
    closure = float(np.max(np.abs((delta_wt + delta_up) - delta_a)))
    eps32 = np.float32(eps)
    denom = delta_a + np.where(delta_a >= 0, eps32, -eps32)
    r_frozen = ((f12 - f11) / denom).astype(np.float32)
    return {
        "delta_a": float(np.mean(delta_a)),
        "delta_weight": float(np.mean(delta_wt)),
        "delta_upstream": float(np.mean(delta_up)),
        "interaction": float(np.mean(inter)),
        "closure_err": closure,
        "r_frozen": float(np.median(np.clip(r_frozen, -5.0, 5.0))),
    }


def _detect_birth_step(y_traj: np.ndarray) -> Tuple[int, float]:
    """Detect birth checkpoint on D_cluster trajectory [T].

    Returns (t_birth, sup_f). For birth ordering, also prefers the earliest checkpoint
    where >= 2 consecutive steps exceed 25% of final activation if sup-F is flat.
    """
    T = y_traj.shape[0]
    if T < 5:
        return -1, 0.0
    sup_f, tb = sup_f_hinge_break(y_traj)
    return int(tb), float(sup_f)


def _threshold_birth_step(y_traj: np.ndarray, frac: float = 0.25) -> int:
    """First step t where y_traj[t] and y_traj[t+1] both exceed frac * y_traj[-1]."""
    T = y_traj.shape[0]
    y_final = float(y_traj[-1])
    if y_final <= 1e-6 or T < 2:
        return T - 1
    tau = frac * y_final
    for t in range(T - 1):
        if y_traj[t] >= tau and y_traj[t + 1] >= tau:
            return t
    return T - 1


def _sup_f_with_log1p_twins(
    Y_eval: np.ndarray,
    group_indices: Sequence[np.ndarray],
    token_ids_eval: Sequence[int],
    fixed_t_breaks: Sequence[int],
    n_draws: int,
    seed: int,
) -> Dict[str, Any]:
    """Compute exact out-of-sample hinge-break F and log1p(F) vs random & distinct-token twins."""
    n_items = Y_eval.shape[1]
    sizes = [int(len(g)) for g in group_indices]

    f_real = []
    for g_i, idx in enumerate(group_indices):
        y_g = np.median(Y_eval[:, idx], axis=1)
        tb = int(fixed_t_breaks[g_i])
        if 2 <= tb <= Y_eval.shape[0] - 2:
            f_val = evaluate_hinge_break_at(y_g, tb)
        else:
            f_val, _ = sup_f_hinge_break(y_g)
        f_real.append(float(f_val))

    log_f_real = [float(math.log1p(max(0.0, f))) for f in f_real]

    def _eval_twins(twins: List[List[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        f_arr = np.zeros((len(twins), len(sizes)), dtype=np.float64)
        for d_i, tg in enumerate(twins):
            for g_i, idx in enumerate(tg):
                y_g = np.median(Y_eval[:, idx], axis=1)
                tb = int(fixed_t_breaks[g_i])
                if 2 <= tb <= Y_eval.shape[0] - 2:
                    f_arr[d_i, g_i] = evaluate_hinge_break_at(y_g, tb)
                else:
                    f_arr[d_i, g_i], _ = sup_f_hinge_break(y_g)
        return f_arr, np.log1p(np.maximum(0.0, f_arr))

    rand_twins = sample_random_twins(n_items, sizes, n_draws=n_draws, seed=seed)
    dt_twins = sample_distinct_token_twins(token_ids_eval, sizes, n_draws=n_draws, seed=seed + 10_000)

    f_rand, log_f_rand = _eval_twins(rand_twins)
    f_dt, log_f_dt = _eval_twins(dt_twins)

    # Birth-order indicator on twins: fraction of draws where cluster 0 (main) is older
    b_rand_draws = []
    for tg in rand_twins:
        t0 = _threshold_birth_step(np.median(Y_eval[:, tg[0]], axis=1))
        t1 = _threshold_birth_step(np.median(Y_eval[:, tg[1]], axis=1))
        b_rand_draws.append(1.0 if t0 <= t1 else 0.0)
    b_dt_draws = []
    for tg in dt_twins:
        t0 = _threshold_birth_step(np.median(Y_eval[:, tg[0]], axis=1))
        t1 = _threshold_birth_step(np.median(Y_eval[:, tg[1]], axis=1))
        b_dt_draws.append(1.0 if t0 <= t1 else 0.0)

    return {
        "f_real": f_real,
        "f_rand_mean": f_rand.mean(axis=0).tolist(),
        "f_rand_median": np.median(f_rand, axis=0).tolist(),
        "f_dt_mean": f_dt.mean(axis=0).tolist(),
        "f_dt_median": np.median(f_dt, axis=0).tolist(),
        "log1p_f_real": log_f_real,
        "log1p_f_rand_mean": log_f_rand.mean(axis=0).tolist(),
        "log1p_f_rand_median": np.median(log_f_rand, axis=0).tolist(),
        "log1p_f_dt_mean": log_f_dt.mean(axis=0).tolist(),
        "log1p_f_dt_median": np.median(log_f_dt, axis=0).tolist(),
        "b_rand_twin": float(np.mean(b_rand_draws)),
        "b_dt_twin": float(np.mean(b_dt_draws)),
    }


def run_trajectory_and_shapley_analysis(
    ckpts: Sequence[str],
    subjects: Sequence[SubjectNeuron],
    rot_sub_by_layer: Dict[int, np.ndarray],
    corpus: Dict[str, Any],
    manifest: Dict[str, Any],
    active_layers: Sequence[int],
    n_twin_draws: int,
    seed: int,
    work_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run Ward geometry, birth-order & sup-F twins, and exact 2-player Shapley + Procrustes."""
    T = len(ckpts)
    gelu_approx = str(manifest["meta"]["gelu_approx"])
    arrs = manifest["arrays"]
    token_ids = corpus["token_ids"]

    # Pick t_early = step4000 if present, else index 0
    t_early_idx = ckpts.index("step4000") if "step4000" in ckpts else 0
    t_final_idx = T - 1

    # Load all checkpoint npz files (lazy memory-mapped)
    ckpt_data = [np.load(work_dir / f"ckpt_{rev}.npz", allow_pickle=False) for rev in ckpts]

    # Cache Procrustes orthogonal matrices Q[(layer, t1, t2)] fit strictly on D_select
    procrustes_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_Q(layer: int, t1: int, t2: int) -> np.ndarray:
        key = (layer, t1, t2)
        if key not in procrustes_cache:
            H1 = ckpt_data[t1][f"h_cal_l{layer}"]
            H2 = ckpt_data[t2][f"h_cal_l{layer}"]
            procrustes_cache[key] = fit_procrustes_fp64(H1, H2)
        return procrustes_cache[key]

    # Map subjects by layer and local index
    real_by_layer: Dict[int, List[SubjectNeuron]] = {l: [] for l in active_layers}
    rot_by_layer: Dict[int, List[SubjectNeuron]] = {l: [] for l in active_layers}
    for s in subjects:
        if s.is_rotated:
            rot_by_layer[s.layer].append(s)
        else:
            real_by_layer[s.layer].append(s)

    neuron_records: List[Dict[str, Any]] = []
    max_closure_err = 0.0

    # First pass: Ward geometry + birth detection + (t_early -> t_final) Shapley & Grafting
    for l in active_layers:
        tpos_l = arrs[f"tracked_pos_l{l}"]          # [M_l, 2]
        bg_idx_l = arrs[f"bg_idx_l{l}"]             # [K_bg]
        W_early_full = ckpt_data[t_early_idx][f"W_in_l{l}"]
        b_early_full = ckpt_data[t_early_idx][f"b_in_l{l}"]
        W_final_full = ckpt_data[t_final_idx][f"W_in_l{l}"]
        b_final_full = ckpt_data[t_final_idx][f"b_in_l{l}"]
        Q_ef = _get_Q(l, t_early_idx, t_final_idx)

        h_early_l = ckpt_data[t_early_idx][f"h_in_l{l}"]
        h_final_l = ckpt_data[t_final_idx][f"h_in_l{l}"]

        # Stack activation trajectories [T, M_l, n_subj_l]
        a_real_traj = np.stack([cd[f"a_real_l{l}"] for cd in ckpt_data], axis=0)  # [T, M_l, n_r]
        a_rot_traj = np.stack([cd[f"a_rot_l{l}"] for cd in ckpt_data], axis=0)    # [T, M_l, n_v]

        # ---- Real neurons (Group A + Group B) ----
        cl_idx_real_l = arrs[f"cl_idx_real_l{l}"]
        ev_idx_real_l = arrs[f"ev_idx_real_l{l}"]

        for j, subj in enumerate(real_by_layer[l]):
            cl_pts = cl_idx_real_l[j]
            ev_pts = ev_idx_real_l[j]

            w_final_j = W_final_full[subj.neuron]
            b_final_j = float(b_final_full[subj.neuron])
            w_early_j = W_early_full[subj.neuron]
            b_early_j = float(b_early_full[subj.neuron])

            W_e = MLPWeightsFP32(arch="gelu_bias", w_in=w_early_j, b_in=b_early_j)
            W_f = MLPWeightsFP32(arch="gelu_bias", w_in=w_final_j, b_in=b_final_j)
            W_f_proc = apply_procrustes_to_weights(W_f, Q_ef)

            # 1. Clusterer-free Ward geometry in orthogonalized h_perp space
            h_cl_perp = orthogonalize_residuals(h_final_l[cl_pts], w_final_j)
            h_ev_perp = orthogonalize_residuals(h_final_l[ev_pts], w_final_j)

            labels_cl, centroids = ward_cluster_fit(h_cl_perp, n_clusters=2, normalize=True)
            labels_ev = assign_nearest_centroid(h_ev_perp, centroids, normalize=True)
            labels_ev_indep, _ = ward_cluster_fit(h_ev_perp, n_clusters=2, normalize=True)
            oos_ari = adjusted_rand_index(labels_ev, labels_ev_indep)
            centroid_sep = float(1.0 - np.dot(centroids[0], centroids[1]))

            # Trajectories [T, K]
            Y_cl = a_real_traj[:, cl_pts, j]
            Y_ev = a_real_traj[:, ev_pts, j]

            cl_g0 = np.nonzero(labels_cl == 0)[0]
            cl_g1 = np.nonzero(labels_cl == 1)[0]
            ev_g0 = np.nonzero(labels_ev == 0)[0]
            ev_g1 = np.nonzero(labels_ev == 1)[0]
            is_multimode = bool(cl_g0.size >= 2 and cl_g1.size >= 2 and ev_g0.size >= 2 and ev_g1.size >= 2)

            # Birth detection on D_cluster
            tb0_supf, _ = _detect_birth_step(np.median(Y_cl[:, cl_g0], axis=1)) if cl_g0.size >= 1 else (-1, 0.0)
            tb1_supf, _ = _detect_birth_step(np.median(Y_cl[:, cl_g1], axis=1)) if cl_g1.size >= 1 else (-1, 0.0)
            tb0_thr = _threshold_birth_step(np.median(Y_cl[:, cl_g0], axis=1)) if cl_g0.size >= 1 else T - 1
            tb1_thr = _threshold_birth_step(np.median(Y_cl[:, cl_g1], axis=1)) if cl_g1.size >= 1 else T - 1

            # Older mode = Mode A (earlier birth), Younger mode = Mode B
            if tb0_thr <= tb1_thr:
                older_cluster = 0
                younger_cluster = 1
            else:
                older_cluster = 1
                younger_cluster = 0
            b_real = 1.0 if tb0_thr <= tb1_thr else 0.0  # cluster 0 is main (larger) cluster

            # Sup-F hinge-break on D_eval vs 200 random & 200 distinct-token twins
            birth_dict: Optional[Dict[str, Any]] = None
            if T >= 5 and is_multimode:
                ev_tok_ids = [
                    int(token_ids[int(tpos_l[pt, 0]), int(tpos_l[pt, 1])])
                    for pt in ev_pts.tolist()
                ]
                birth_dict = _sup_f_with_log1p_twins(
                    Y_eval=Y_ev,
                    group_indices=[ev_g0, ev_g1],
                    token_ids_eval=ev_tok_ids,
                    fixed_t_breaks=[tb0_supf, tb1_supf],
                    n_draws=n_twin_draws,
                    seed=seed + l * 10000 + subj.neuron,
                )

            # 2. Exact 2-player Shapley + Procrustes across (t_early -> t_final) on D_eval
            h_e_ev = h_early_l[ev_pts]
            h_f_ev = h_final_l[ev_pts]
            h_f_ev_proc = apply_procrustes_to_states(h_f_ev, Q_ef)

            sh_raw = shapley_decompose_fp32(W_e, h_e_ev, W_f, h_f_ev, gelu_approx=gelu_approx)
            sh_proc = shapley_decompose_fp32(W_e, h_e_ev, W_f_proc, h_f_ev_proc, gelu_approx=gelu_approx)
            max_closure_err = max(max_closure_err, sh_raw.closure_err, sh_proc.closure_err)
            if sh_raw.closure_err >= 1e-5 or sh_proc.closure_err >= 1e-5:
                raise AssertionError(
                    f"Shapley closure violated for {subj.uid}: raw={sh_raw.closure_err:.3e}, proc={sh_proc.closure_err:.3e}"
                )

            # Forward vs backward counterfactual sign check (Procrustes-aligned)
            f11 = eval_activation_fp32(W_e, h_e_ev, gelu_approx=gelu_approx)
            f22 = eval_activation_fp32(W_f_proc, h_f_ev_proc, gelu_approx=gelu_approx)
            f21 = eval_activation_fp32(W_f_proc, h_e_ev, gelu_approx=gelu_approx)
            f12 = eval_activation_fp32(W_e, h_f_ev_proc, gelu_approx=gelu_approx)
            fwd_up_wins = float(np.mean(f12 - f11)) > float(np.mean(f21 - f11))
            bwd_up_wins = float(np.mean(f22 - f21)) > float(np.mean(f22 - f12))
            fwd_bwd_agree = bool(fwd_up_wins == bwd_up_wins)

            # 3. Cross-checkpoint grafting AUROC G(t_w, t_h) on D_eval (top-K vs bg)
            h_e_both = np.concatenate([h_e_ev, h_early_l[bg_idx_l]], axis=0)
            h_f_both = np.concatenate([h_f_ev, h_final_l[bg_idx_l]], axis=0)
            h_f_both_proc = apply_procrustes_to_states(h_f_both, Q_ef)
            pos_mask = np.zeros(h_e_both.shape[0], dtype=bool)
            pos_mask[: ev_pts.shape[0]] = True

            g_ee = cross_checkpoint_grafting_auroc(W_e, h_e_both, pos_mask, gelu_approx=gelu_approx)
            g_ff = cross_checkpoint_grafting_auroc(W_f, h_f_both, pos_mask, gelu_approx=gelu_approx)
            g_ef_raw = cross_checkpoint_grafting_auroc(W_e, h_f_both, pos_mask, gelu_approx=gelu_approx)
            g_fe_raw = cross_checkpoint_grafting_auroc(W_f, h_e_both, pos_mask, gelu_approx=gelu_approx)
            g_ef_proc = cross_checkpoint_grafting_auroc(W_e, h_f_both_proc, pos_mask, gelu_approx=gelu_approx)
            g_fe_proc = cross_checkpoint_grafting_auroc(W_f_proc, h_e_both, pos_mask, gelu_approx=gelu_approx)

            # Primary doc ID for hierarchical neuron x doc bootstrap
            primary_doc_id = int(tpos_l[ev_pts[0], 0])

            neuron_records.append({
                "uid": subj.uid,
                "group": subj.group,
                "layer": subj.layer,
                "neuron": subj.neuron,
                "local_idx": j,
                "is_rotated": False,
                "raw_label": subj.raw_label,
                "canonical_label": subj.canonical_label,
                "primary_doc_id": primary_doc_id,
                "is_multimode": is_multimode,
                "oos_ari": float(oos_ari),
                "centroid_sep": float(centroid_sep),
                "b_real": float(b_real),
                "older_cluster": int(older_cluster),
                "younger_cluster": int(younger_cluster),
                "tb_supf": [int(tb0_supf), int(tb1_supf)],
                "tb_thr": [int(tb0_thr), int(tb1_thr)],
                "birth": birth_dict,
                "shapley_ef_raw": {
                    "delta_a": float(np.mean(sh_raw.delta_a)),
                    "delta_weight": float(np.mean(sh_raw.delta_weight)),
                    "delta_upstream": float(np.mean(sh_raw.delta_upstream)),
                    "interaction": float(np.mean(sh_raw.interaction)),
                    "closure_err": float(sh_raw.closure_err),
                    "r_frozen": float(np.median(np.clip(sh_raw.r_frozen, -5.0, 5.0))),
                    "delta_cos": float(np.mean(sh_raw.delta_cos)),
                    "delta_scale": float(np.mean(sh_raw.delta_scale)),
                },
                "shapley_ef_proc": {
                    "delta_a": float(np.mean(sh_proc.delta_a)),
                    "delta_weight": float(np.mean(sh_proc.delta_weight)),
                    "delta_upstream": float(np.mean(sh_proc.delta_upstream)),
                    "interaction": float(np.mean(sh_proc.interaction)),
                    "closure_err": float(sh_proc.closure_err),
                    "r_frozen": float(np.median(np.clip(sh_proc.r_frozen, -5.0, 5.0))),
                    "delta_cos": float(np.mean(sh_proc.delta_cos)),
                    "delta_scale": float(np.mean(sh_proc.delta_scale)),
                    "fwd_bwd_agree": fwd_bwd_agree,
                },
                "grafting_ef": {
                    "G_early_early": float(g_ee),
                    "G_final_final": float(g_ff),
                    "G_early_final_raw": float(g_ef_raw),
                    "G_final_early_raw": float(g_fe_raw),
                    "G_early_final_proc": float(g_ef_proc),
                    "G_final_early_proc": float(g_fe_proc),
                },
                "shapley_birth_raw": None,
                "shapley_birth_proc": None,
                "shapley_birth_ctrl_diff_proc": None,
                # Keep cluster membership indices for causal ablation (stripped before JSON dump)
                "_cl_pts_mode_a": cl_pts[cl_g0 if older_cluster == 0 else cl_g1].tolist(),
                "_cl_pts_mode_b": cl_pts[cl_g1 if older_cluster == 0 else cl_g0].tolist(),
                "_ev_pts_mode_a": ev_pts[ev_g0 if older_cluster == 0 else ev_g1].tolist(),
                "_ev_pts_mode_b": ev_pts[ev_g1 if older_cluster == 0 else ev_g0].tolist(),
            })

        # ---- Rotated virtual neurons (Random-Rotation MLP Basis Control) ----
        if l in rot_sub_by_layer and rot_by_layer[l]:
            R_sub = rot_sub_by_layer[l]  # [d_mlp, n_v]
            cl_idx_rot_l = arrs[f"cl_idx_rot_l{l}"]
            ev_idx_rot_l = arrs[f"ev_idx_rot_l{l}"]
            W_final_full_proc = (W_final_full.astype(np.float64) @ Q_ef.T).astype(np.float32)

            for v, subj in enumerate(rot_by_layer[l]):
                r_vec = R_sub[:, v]
                cl_pts = cl_idx_rot_l[v]
                ev_pts = ev_idx_rot_l[v]

                w_eff = (W_final_full.T.astype(np.float64) @ r_vec.astype(np.float64)).astype(np.float32)
                h_cl_perp = orthogonalize_residuals(h_final_l[cl_pts], w_eff)
                h_ev_perp = orthogonalize_residuals(h_final_l[ev_pts], w_eff)

                labels_cl, centroids = ward_cluster_fit(h_cl_perp, n_clusters=2, normalize=True)
                labels_ev = assign_nearest_centroid(h_ev_perp, centroids, normalize=True)
                labels_ev_indep, _ = ward_cluster_fit(h_ev_perp, n_clusters=2, normalize=True)
                oos_ari = adjusted_rand_index(labels_ev, labels_ev_indep)
                centroid_sep = float(1.0 - np.dot(centroids[0], centroids[1]))

                Y_cl = a_rot_traj[:, cl_pts, v]
                Y_ev = a_rot_traj[:, ev_pts, v]
                cl_g0 = np.nonzero(labels_cl == 0)[0]
                cl_g1 = np.nonzero(labels_cl == 1)[0]
                ev_g0 = np.nonzero(labels_ev == 0)[0]
                ev_g1 = np.nonzero(labels_ev == 1)[0]
                is_multimode = bool(cl_g0.size >= 2 and cl_g1.size >= 2 and ev_g0.size >= 2 and ev_g1.size >= 2)

                tb0_supf, _ = _detect_birth_step(np.median(Y_cl[:, cl_g0], axis=1)) if cl_g0.size >= 1 else (-1, 0.0)
                tb1_supf, _ = _detect_birth_step(np.median(Y_cl[:, cl_g1], axis=1)) if cl_g1.size >= 1 else (-1, 0.0)
                tb0_thr = _threshold_birth_step(np.median(Y_cl[:, cl_g0], axis=1)) if cl_g0.size >= 1 else T - 1
                tb1_thr = _threshold_birth_step(np.median(Y_cl[:, cl_g1], axis=1)) if cl_g1.size >= 1 else T - 1
                b_real = 1.0 if tb0_thr <= tb1_thr else 0.0

                birth_dict = None
                if T >= 5 and is_multimode:
                    ev_tok_ids = [
                        int(token_ids[int(tpos_l[pt, 0]), int(tpos_l[pt, 1])])
                        for pt in ev_pts.tolist()
                    ]
                    birth_dict = _sup_f_with_log1p_twins(
                        Y_eval=Y_ev,
                        group_indices=[ev_g0, ev_g1],
                        token_ids_eval=ev_tok_ids,
                        fixed_t_breaks=[tb0_supf, tb1_supf],
                        n_draws=n_twin_draws,
                        seed=seed + 500_000 + l * 1000 + v,
                    )

                h_e_ev = h_early_l[ev_pts]
                h_f_ev = h_final_l[ev_pts]
                h_f_ev_proc = apply_procrustes_to_states(h_f_ev, Q_ef)

                sh_raw = _shapley_rotated_fp32(
                    W_early_full, b_early_full, h_e_ev,
                    W_final_full, b_final_full, h_f_ev,
                    r_vec, gelu_approx=gelu_approx,
                )
                sh_proc = _shapley_rotated_fp32(
                    W_early_full, b_early_full, h_e_ev,
                    W_final_full_proc, b_final_full, h_f_ev_proc,
                    r_vec, gelu_approx=gelu_approx,
                )
                max_closure_err = max(max_closure_err, sh_raw["closure_err"], sh_proc["closure_err"])

                neuron_records.append({
                    "uid": subj.uid,
                    "group": subj.group,
                    "layer": subj.layer,
                    "neuron": subj.neuron,
                    "local_idx": v,
                    "is_rotated": True,
                    "raw_label": subj.raw_label,
                    "canonical_label": subj.canonical_label,
                    "primary_doc_id": int(tpos_l[ev_pts[0], 0]),
                    "is_multimode": is_multimode,
                    "oos_ari": float(oos_ari),
                    "centroid_sep": float(centroid_sep),
                    "b_real": float(b_real),
                    "older_cluster": 0 if tb0_thr <= tb1_thr else 1,
                    "younger_cluster": 1 if tb0_thr <= tb1_thr else 0,
                    "tb_supf": [int(tb0_supf), int(tb1_supf)],
                    "tb_thr": [int(tb0_thr), int(tb1_thr)],
                    "birth": birth_dict,
                    "shapley_ef_raw": sh_raw,
                    "shapley_ef_proc": sh_proc,
                    "grafting_ef": None,
                    "shapley_birth_raw": None,
                    "shapley_birth_proc": None,
                    "shapley_birth_ctrl_diff_proc": None,
                })

    # Second pass: Birth-window (t_birth - 1 -> t_birth) Shapley + Matched-Layer Non-Birth Control Subtraction
    if T >= 5:
        real_records = [r for r in neuron_records if not r["is_rotated"]]
        real_by_layer_rec: Dict[int, List[Dict[str, Any]]] = {}
        for r in real_records:
            real_by_layer_rec.setdefault(r["layer"], []).append(r)

        for r in real_records:
            if not r["is_multimode"]:
                continue
            l = r["layer"]
            yc = r["younger_cluster"]
            tb = int(r["tb_supf"][yc])
            if not (1 <= tb < T):
                continue
            t1, t2 = tb - 1, tb
            Q_b = _get_Q(l, t1, t2)

            ev_pts_b = np.asarray(r["_ev_pts_mode_b"], dtype=np.int64)
            W1 = MLPWeightsFP32(
                arch="gelu_bias",
                w_in=ckpt_data[t1][f"W_in_l{l}"][r["neuron"]],
                b_in=float(ckpt_data[t1][f"b_in_l{l}"][r["neuron"]]),
            )
            W2 = MLPWeightsFP32(
                arch="gelu_bias",
                w_in=ckpt_data[t2][f"W_in_l{l}"][r["neuron"]],
                b_in=float(ckpt_data[t2][f"b_in_l{l}"][r["neuron"]]),
            )
            W2_p = apply_procrustes_to_weights(W2, Q_b)
            h1 = ckpt_data[t1][f"h_in_l{l}"][ev_pts_b]
            h2 = ckpt_data[t2][f"h_in_l{l}"][ev_pts_b]
            h2_p = apply_procrustes_to_states(h2, Q_b)

            sh_b_raw = shapley_decompose_fp32(W1, h1, W2, h2, gelu_approx=gelu_approx)
            sh_b_proc = shapley_decompose_fp32(W1, h1, W2_p, h2_p, gelu_approx=gelu_approx)
            max_closure_err = max(max_closure_err, sh_b_raw.closure_err, sh_b_proc.closure_err)

            r["shapley_birth_raw"] = {
                "t1": t1,
                "t2": t2,
                "delta_a": float(np.mean(sh_b_raw.delta_a)),
                "delta_weight": float(np.mean(sh_b_raw.delta_weight)),
                "delta_upstream": float(np.mean(sh_b_raw.delta_upstream)),
                "interaction": float(np.mean(sh_b_raw.interaction)),
                "r_frozen": float(np.median(np.clip(sh_b_raw.r_frozen, -5.0, 5.0))),
            }
            r["shapley_birth_proc"] = {
                "t1": t1,
                "t2": t2,
                "delta_a": float(np.mean(sh_b_proc.delta_a)),
                "delta_weight": float(np.mean(sh_b_proc.delta_weight)),
                "delta_upstream": float(np.mean(sh_b_proc.delta_upstream)),
                "interaction": float(np.mean(sh_b_proc.interaction)),
                "r_frozen": float(np.median(np.clip(sh_b_proc.r_frozen, -5.0, 5.0))),
            }

            # Matched-layer non-birth control neurons (same layer, no birth at tb)
            ctrls = [
                c for c in real_by_layer_rec[l]
                if c["uid"] != r["uid"] and int(c["tb_supf"][c["younger_cluster"]]) != tb
            ]
            if ctrls:
                ctrl_wt, ctrl_up, ctrl_rf = [], [], []
                ev_idx_real_l = arrs[f"ev_idx_real_l{l}"]
                for c in ctrls[:10]:
                    c_pts = ev_idx_real_l[c["local_idx"]]
                    Wc1 = MLPWeightsFP32(
                        arch="gelu_bias",
                        w_in=ckpt_data[t1][f"W_in_l{l}"][c["neuron"]],
                        b_in=float(ckpt_data[t1][f"b_in_l{l}"][c["neuron"]]),
                    )
                    Wc2 = apply_procrustes_to_weights(
                        MLPWeightsFP32(
                            arch="gelu_bias",
                            w_in=ckpt_data[t2][f"W_in_l{l}"][c["neuron"]],
                            b_in=float(ckpt_data[t2][f"b_in_l{l}"][c["neuron"]]),
                        ),
                        Q_b,
                    )
                    hc1 = ckpt_data[t1][f"h_in_l{l}"][c_pts]
                    hc2_p = apply_procrustes_to_states(ckpt_data[t2][f"h_in_l{l}"][c_pts], Q_b)
                    sh_c = shapley_decompose_fp32(Wc1, hc1, Wc2, hc2_p, gelu_approx=gelu_approx)
                    ctrl_wt.append(float(np.mean(sh_c.delta_weight)))
                    ctrl_up.append(float(np.mean(sh_c.delta_upstream)))
                    ctrl_rf.append(float(np.median(np.clip(sh_c.r_frozen, -5.0, 5.0))))
                r["shapley_birth_ctrl_diff_proc"] = {
                    "delta_weight_excess": float(r["shapley_birth_proc"]["delta_weight"] - np.mean(ctrl_wt)),
                    "delta_upstream_excess": float(r["shapley_birth_proc"]["delta_upstream"] - np.mean(ctrl_up)),
                    "r_frozen_excess": float(r["shapley_birth_proc"]["r_frozen"] - np.mean(ctrl_rf)),
                }

    for cd in ckpt_data:
        cd.close()

    return neuron_records, {
        "max_closure_err": float(max_closure_err),
        "t_early_rev": ckpts[t_early_idx],
        "t_final_rev": ckpts[t_final_idx],
    }


def _kl_div_fp32(logits_clean: torch.Tensor, logits_abl: torch.Tensor) -> torch.Tensor:
    """KL(P_clean || P_abl) strictly in fp32 over the vocabulary dimension."""
    log_p = F.log_softmax(logits_clean.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_abl.to(torch.float32), dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)


def _compute_upstream_drivers_agrad(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    tok_positions: torch.Tensor,
    target_layer: int,
    target_neuron: int,
    batch_size: int = 8,
) -> np.ndarray:
    """Compute exact fp32 a * grad attribution of target neuron w.r.t. all upstream MLP neurons.

    Returns array of shape [target_layer, d_mlp] with mean(a * grad) across exemplars.
    """
    n_ex = input_ids.shape[0]
    device = input_ids.device
    scores = np.zeros((target_layer, adapter.d_mlp), dtype=np.float64)
    if target_layer <= 0 or n_ex == 0:
        return scores

    for start in range(0, n_ex, batch_size):
        end = min(n_ex, start + batch_size)
        b_ids = input_ids[start:end]
        b_pos = tok_positions[start:end]
        b_idx = torch.arange(end - start, dtype=torch.long, device=device)

        upstream_a: Dict[int, torch.Tensor] = {}
        target_a_holder: List[torch.Tensor] = []
        handles = []

        # Enable autograd graph starting at layer 0 input without touching parameter requires_grad
        def _layer0_pre(_mod, args):
            x = args[0].detach().requires_grad_(True)
            return (x,) + args[1:]

        handles.append(adapter.layers[0].register_forward_pre_hook(_layer0_pre))

        for l in range(target_layer):
            def _make_up_hook(lyr: int):
                def _hook(_mod, args):
                    upstream_a[lyr] = args[0]
                return _hook
            handles.append(adapter._down_proj_module(l).register_forward_pre_hook(_make_up_hook(l)))

        def _tgt_hook(_mod, args):
            a_t = args[0][b_idx, b_pos, target_neuron]
            target_a_holder.append(a_t)

        handles.append(adapter._down_proj_module(target_layer).register_forward_pre_hook(_tgt_hook))

        try:
            with torch.enable_grad():
                adapter.model(input_ids=b_ids)
                tgt_sum = target_a_holder[0].to(torch.float32).sum()
                up_tensors = [upstream_a[l] for l in range(target_layer)]
                grads = torch.autograd.grad(tgt_sum, up_tensors, retain_graph=False, allow_unused=True)
                for l, (a_t, g_t) in enumerate(zip(up_tensors, grads)):
                    if g_t is None:
                        continue
                    a_mk = a_t[b_idx, b_pos].detach().to(torch.float32)
                    g_mk = g_t[b_idx, b_pos].detach().to(torch.float32)
                    scores[l] += (a_mk * g_mk).sum(dim=0).to(torch.float64).cpu().numpy()
        finally:
            for h in handles:
                h.remove()

    return scores / float(max(n_ex, 1))


@torch.inference_mode()
def _multi_layer_marked_ablation_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    tok_positions: torch.Tensor,
    drivers: Sequence[Tuple[int, int]],
    target_layer: int,
    target_neuron: int,
    mode: str,
    mean_a_all: np.ndarray,
    batch_size: int = 8,
) -> Dict[str, float]:
    """Exact fp32 marked-token-only ablation of upstream drivers across layers < target_layer.

    Returns clean/ablated target activations, fractional drop I_marked, kl_immediate, kl_horizon_8.
    """
    n_ex, seq_len = input_ids.shape
    device = input_ids.device

    by_layer: Dict[int, List[int]] = {}
    for l, n in drivers:
        if 0 <= l < target_layer:
            by_layer.setdefault(int(l), []).append(int(n))

    clean_a_vals: List[float] = []
    abl_a_vals: List[float] = []
    kl_imm_vals: List[float] = []
    kl_hor_vals: List[float] = []

    for start in range(0, n_ex, batch_size):
        end = min(n_ex, start + batch_size)
        b_ids = input_ids[start:end]
        b_pos = tok_positions[start:end]
        b_idx = torch.arange(end - start, dtype=torch.long, device=device)

        # Clean pass
        clean_a_box: List[torch.Tensor] = []

        def _clean_tgt_hook(_mod, args):
            clean_a_box.append(args[0][b_idx, b_pos, target_neuron].detach().to(torch.float32))

        h_c = adapter._down_proj_module(target_layer).register_forward_pre_hook(_clean_tgt_hook)
        try:
            logits_clean = adapter.model(input_ids=b_ids).logits.to(torch.float32)
        finally:
            h_c.remove()

        # Ablated pass
        abl_a_box: List[torch.Tensor] = []
        handles = []
        for l, n_list in by_layer.items():
            n_idx_t = torch.as_tensor(n_list, dtype=torch.long, device=device)
            if mode == "zero":
                repl_t = torch.zeros(len(n_list), dtype=torch.float32, device=device)
            else:
                repl_t = torch.as_tensor(mean_a_all[l, n_list], dtype=torch.float32, device=device)

            def _make_abl_hook(n_t: torch.Tensor, r_t: torch.Tensor):
                def _hook(_mod, args):
                    a_mod = args[0].clone()
                    a_mod[b_idx.unsqueeze(1), b_pos.unsqueeze(1), n_t.unsqueeze(0)] = r_t.to(a_mod.dtype).unsqueeze(0)
                    return (a_mod,) + args[1:]
                return _hook

            handles.append(adapter._down_proj_module(l).register_forward_pre_hook(_make_abl_hook(n_idx_t, repl_t)))

        def _abl_tgt_hook(_mod, args):
            abl_a_box.append(args[0][b_idx, b_pos, target_neuron].detach().to(torch.float32))

        handles.append(adapter._down_proj_module(target_layer).register_forward_pre_hook(_abl_tgt_hook))
        try:
            logits_abl = adapter.model(input_ids=b_ids).logits.to(torch.float32)
        finally:
            for h in handles:
                h.remove()

        clean_a_vals.extend(clean_a_box[0].cpu().tolist())
        abl_a_vals.extend(abl_a_box[0].cpu().tolist())

        kl_all = _kl_div_fp32(logits_clean, logits_abl)  # [B, T]
        for i_b in range(end - start):
            p = int(b_pos[i_b].item())
            kl_imm_vals.append(float(kl_all[i_b, p].item()))
            p_end = min(seq_len, p + 9)  # [t*, t*+8] inclusive
            kl_hor_vals.append(float(kl_all[i_b, p:p_end].mean().item()))

    e_clean = float(np.mean(clean_a_vals)) if clean_a_vals else 0.0
    e_abl = float(np.mean(abl_a_vals)) if abl_a_vals else 0.0
    denom = e_clean + (1e-6 if e_clean >= 0 else -1e-6)
    i_marked = float(1.0 - (e_abl / denom))
    return {
        "e_clean": e_clean,
        "e_abl": e_abl,
        "i_marked": i_marked,
        "kl_immediate": float(np.mean(kl_imm_vals)) if kl_imm_vals else 0.0,
        "kl_horizon_8": float(np.mean(kl_hor_vals)) if kl_hor_vals else 0.0,
    }


def _classify_lineage_tier(
    tok_ids_a: Sequence[int],
    tok_ids_b: Sequence[int],
    tokenizer: Any,
    embed_norm: np.ndarray,
) -> str:
    """Classify (Mode A, Mode B) into L1 (surface/morph), L2 (embedding neighbor), L3 (non-lineage)."""
    strs_a = {tokenizer.decode([t]).strip().lower() for t in tok_ids_a if t is not None}
    strs_b = {tokenizer.decode([t]).strip().lower() for t in tok_ids_b if t is not None}
    strs_a.discard("")
    strs_b.discard("")
    if strs_a and strs_b:
        exact_ov = len(strs_a & strs_b) / float(min(len(strs_a), len(strs_b)))
        pref_a = {s[:4] for s in strs_a if len(s) >= 3}
        pref_b = {s[:4] for s in strs_b if len(s) >= 3}
        pref_ov = (len(pref_a & pref_b) / float(min(len(pref_a), len(pref_b)))) if (pref_a and pref_b) else 0.0
        if exact_ov >= 0.30 or pref_ov >= 0.40:
            return "L1"

    va = embed_norm[np.asarray(tok_ids_a, dtype=np.int64)]
    vb = embed_norm[np.asarray(tok_ids_b, dtype=np.int64)]
    mean_cos = float(np.mean(va @ vb.T)) if (va.size > 0 and vb.size > 0) else 0.0
    if mean_cos >= 0.25:
        return "L2"
    return "L3"


def run_causal_ablation_audit(
    model_id: str,
    final_rev: str,
    tokenizer: Any,
    neuron_records: List[Dict[str, Any]],
    corpus: Dict[str, Any],
    manifest: Dict[str, Any],
    target_n_causal: int,
    n_screening_verify: int,
    top_k_drivers: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact fp32 marked-token-only causal driver sharing I_marked, bidirectional primacy d_old,
    screening Spearman rho verification, and off-token null KL gate (< 0.01) at step143000.
    """
    _log(f"Running exact fp32 causal ablation audit @ {final_rev} (target N={target_n_causal})...")
    model = _load_pythia_fp32(model_id, final_rev, device)
    adapter = MLPAdapter.from_model(model)

    token_ids = corpus["token_ids"]
    seq_len = token_ids.shape[1]
    arrs = manifest["arrays"]
    mean_a_all = arrs["mean_a_all"]

    # Normalized token embeddings for L1/L2/L3 classification
    emb_w = model.get_input_embeddings().weight.detach().to(torch.float32).cpu().numpy()
    emb_norms = np.linalg.norm(emb_w, axis=1, keepdims=True)
    embed_norm = emb_w / np.maximum(emb_norms, 1e-8)

    # Select stratified subset across layers [3, 6, 9] (25%, 50%, 75% depth), half LangGao / half Random
    preferred_layers = [3, 6, 9]
    candidates = [
        r for r in neuron_records
        if (not r["is_rotated"]) and r["is_multimode"] and r["layer"] >= 1
    ]
    by_group_layer: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in candidates:
        by_group_layer.setdefault((r["group"], r["layer"]), []).append(r)

    rng = np.random.default_rng(seed + 999)
    selected: List[Dict[str, Any]] = []
    half = target_n_causal // 2
    per_layer_per_group = max(1, half // len(preferred_layers))

    for grp in ("langgao_240", "random_240"):
        grp_picked: List[Dict[str, Any]] = []
        for l in preferred_layers:
            pool = list(by_group_layer.get((grp, l), []))
            if pool:
                rng.shuffle(pool)
                grp_picked.extend(pool[:per_layer_per_group])
        # Top up from other layers >= 1 if preferred layers had fewer
        if len(grp_picked) < half:
            picked_uids = {r["uid"] for r in grp_picked}
            rem_pool = [r for r in candidates if r["group"] == grp and r["uid"] not in picked_uids]
            rng.shuffle(rem_pool)
            grp_picked.extend(rem_pool[: half - len(grp_picked)])
        selected.extend(grp_picked[:half])

    # Lookup for matched-layer random null neuron j'
    random_pool_by_layer: Dict[int, List[Dict[str, Any]]] = {}
    for r in neuron_records:
        if r["group"] == "random_240" and r["is_multimode"]:
            random_pool_by_layer.setdefault(r["layer"], []).append(r)

    def _pts_to_tensors(layer: int, pt_indices: Sequence[int], max_ex: int = 16) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        tpos = arrs[f"tracked_pos_l{layer}"]
        pts = list(pt_indices)[:max_ex]
        doc_ids = [int(tpos[p, 0]) for p in pts]
        tok_pos = [int(tpos[p, 1]) for p in pts]
        tok_vals = [int(token_ids[d, p]) for d, p in zip(doc_ids, tok_pos)]
        ids_t = torch.as_tensor(token_ids[doc_ids], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(tok_pos, dtype=torch.long, device=device)
        return ids_t, pos_t, tok_vals

    screening_rhos: List[float] = []
    causal_results: List[Dict[str, Any]] = []
    off_token_kls: List[float] = []

    for idx_s, rec in enumerate(selected):
        l = rec["layer"]
        nrn = rec["neuron"]

        ids_cl_a, pos_cl_a, _ = _pts_to_tensors(l, rec["_cl_pts_mode_a"], max_ex=16)
        ids_cl_b, pos_cl_b, _ = _pts_to_tensors(l, rec["_cl_pts_mode_b"], max_ex=16)
        ids_ev_a, pos_ev_a, toks_ev_a = _pts_to_tensors(l, rec["_ev_pts_mode_a"], max_ex=16)
        ids_ev_b, pos_ev_b, toks_ev_b = _pts_to_tensors(l, rec["_ev_pts_mode_b"], max_ex=16)

        # 1. Upstream driver screening on D_cluster (strictly fp32 a * grad)
        scores_a = _compute_upstream_drivers_agrad(adapter, ids_cl_a, pos_cl_a, l, nrn, batch_size=batch_size)
        scores_b = _compute_upstream_drivers_agrad(adapter, ids_cl_b, pos_cl_b, l, nrn, batch_size=batch_size)

        flat_a = scores_a.ravel()
        top_a_flat = np.argsort(-flat_a)[:top_k_drivers]
        U_A = [(int(idx // adapter.d_mlp), int(idx % adapter.d_mlp)) for idx in top_a_flat.tolist()]

        flat_b = scores_b.ravel()
        top_b_flat = np.argsort(-flat_b)[:top_k_drivers]
        U_B = [(int(idx // adapter.d_mlp), int(idx % adapter.d_mlp)) for idx in top_b_flat.tolist()]

        # 2. Screening Spearman rho verification on first n_screening_verify neurons
        if idx_s < n_screening_verify:
            # Test top-15 + 10 mid/random candidates against exact single-driver zero ablation on D_cluster
            mid_idx = np.linspace(top_k_drivers, flat_a.size - 1, num=10, dtype=np.int64)
            check_flat = np.concatenate([top_a_flat[:15], mid_idx])
            pred_scores = []
            exact_drops = []
            for f_i in check_flat.tolist():
                ul, un = int(f_i // adapter.d_mlp), int(f_i % adapter.d_mlp)
                pred_scores.append(float(flat_a[f_i]))
                res_1 = _multi_layer_marked_ablation_fp32(
                    adapter, ids_cl_a[:8], pos_cl_a[:8], [(ul, un)], l, nrn, "zero", mean_a_all, batch_size=8
                )
                exact_drops.append(float(res_1["e_clean"] - res_1["e_abl"]))
            rho_val = float(spearmanr(pred_scores, exact_drops).statistic)
            if math.isfinite(rho_val):
                screening_rhos.append(rho_val)

        # 3. Exact fp32 marked-token-only ablation on D_eval: A -> B and B -> A (zero & mean)
        ab_zero = _multi_layer_marked_ablation_fp32(
            adapter, ids_ev_b, pos_ev_b, U_A, l, nrn, "zero", mean_a_all, batch_size=batch_size
        )
        ab_mean = _multi_layer_marked_ablation_fp32(
            adapter, ids_ev_b, pos_ev_b, U_A, l, nrn, "mean", mean_a_all, batch_size=batch_size
        )
        ba_zero = _multi_layer_marked_ablation_fp32(
            adapter, ids_ev_a, pos_ev_a, U_B, l, nrn, "zero", mean_a_all, batch_size=batch_size
        )
        ba_mean = _multi_layer_marked_ablation_fp32(
            adapter, ids_ev_a, pos_ev_a, U_B, l, nrn, "mean", mean_a_all, batch_size=batch_size
        )

        # 4. Unrelated-neuron null I_null: same U_A on matched-layer random neuron j'
        null_candidates = [c for c in random_pool_by_layer.get(l, []) if c["uid"] != rec["uid"]]
        if null_candidates:
            null_rec = null_candidates[idx_s % len(null_candidates)]
            ids_ev_null, pos_ev_null, _ = _pts_to_tensors(l, null_rec["_ev_pts_mode_b"], max_ex=16)
            null_res = _multi_layer_marked_ablation_fp32(
                adapter, ids_ev_null, pos_ev_null, U_A, l, null_rec["neuron"], "zero", mean_a_all, batch_size=batch_size
            )
            i_null_rand = float(null_res["i_marked"])
        else:
            i_null_rand = 0.0

        # 5. Off-token null KL gate (< 0.01): ablate target neuron (l, nrn) strictly at non-firing t_rand
        with torch.inference_mode():
            sub_ids = ids_ev_b[:8]
            sub_pos = pos_ev_b[:8]
            io_sub = adapter.capture_mlp_io_fp32(sub_ids, layers=[l], fold_pre_ln=True)
            a_sub = io_sub[l]["a"][:, :, nrn].abs()  # [B, T]
            # Mask out window [t*-8, t*+8] so t_rand is strictly far from t*
            t_rand_list = []
            for i_b in range(sub_ids.shape[0]):
                p_star = int(sub_pos[i_b].item())
                scores_t = a_sub[i_b].clone()
                lo = max(0, p_star - 8)
                hi = min(seq_len, p_star + 9)
                scores_t[lo:hi] = 1e9
                t_rand_list.append(int(torch.argmin(scores_t).item()))
            b_idx_sub = torch.arange(sub_ids.shape[0], dtype=torch.long, device=device)
            t_rand_t = torch.as_tensor(t_rand_list, dtype=torch.long, device=device)

            logits_clean_sub = adapter.model(input_ids=sub_ids).logits.to(torch.float32)
            logits_off_sub = adapter.ablate_marked_tokens_fp32(
                input_ids=sub_ids,
                layer=l,
                neuron_indices=[nrn],
                token_positions=(b_idx_sub, t_rand_t),
                mode="zero",
            )
            kl_off = _kl_div_fp32(logits_clean_sub, logits_off_sub)
            off_kl_val = float(kl_off[b_idx_sub, t_rand_t].mean().item())
            off_token_kls.append(off_kl_val)

        tier = _classify_lineage_tier(toks_ev_a, toks_ev_b, tokenizer, embed_norm)

        res_obj = CausalAblationResult(
            pole=rec["uid"],
            mode_src=rec["older_cluster"],
            mode_tgt=rec["younger_cluster"],
            i_marked_zero=float(ab_zero["i_marked"]),
            i_marked_mean=float(ab_mean["i_marked"]),
            i_null_rand_neuron=float(i_null_rand),
            i_null_off_token_kl=float(off_kl_val),
            kl_immediate=float(ab_zero["kl_immediate"]),
            kl_horizon_8=float(ab_zero["kl_horizon_8"]),
            lineage_tier=tier,
        )
        entry = {
            "uid": rec["uid"],
            "group": rec["group"],
            "canonical_label": rec["canonical_label"],
            "layer": l,
            "neuron": nrn,
            "primary_doc_id": rec["primary_doc_id"],
            "i_marked_zero_ab": res_obj.i_marked_zero,
            "i_marked_mean_ab": res_obj.i_marked_mean,
            "i_marked_zero_ba": float(ba_zero["i_marked"]),
            "i_marked_mean_ba": float(ba_mean["i_marked"]),
            "d_old_zero": float(ab_zero["i_marked"] - ba_zero["i_marked"]),
            "d_old_mean": float(ab_mean["i_marked"] - ba_mean["i_marked"]),
            "i_null_rand_neuron": res_obj.i_null_rand_neuron,
            "i_null_off_token_kl": res_obj.i_null_off_token_kl,
            "kl_immediate": res_obj.kl_immediate,
            "kl_horizon_8": res_obj.kl_horizon_8,
            "lineage_tier": res_obj.lineage_tier,
        }
        causal_results.append(entry)
        rec["causal_ablation"] = entry

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_audited": len(causal_results),
        "screening_rhos": screening_rhos,
        "screening_rho_median": float(np.median(screening_rhos)) if screening_rhos else 0.0,
        "max_off_token_kl": float(np.max(off_token_kls)) if off_token_kls else 0.0,
        "mean_off_token_kl": float(np.mean(off_token_kls)) if off_token_kls else 0.0,
        "results": causal_results,
    }


def _safe_ci(
    vals: Sequence[float],
    n_ids: Sequence[Any],
    d_ids: Sequence[Any],
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        m = float(np.mean(arr)) if arr.size > 0 and np.all(np.isfinite(arr)) else 0.0
        return (m, m)
    return hierarchical_bootstrap_ci(arr, n_ids, d_ids, n_boot=n_boot, alpha=0.05, seed=seed)


def aggregate_stage_summary(
    model_id: str,
    ckpts: Sequence[str],
    neuron_records: List[Dict[str, Any]],
    traj_meta: Dict[str, Any],
    causal_out: Dict[str, Any],
    gate0_final: Dict[str, float],
    gate0_early: Optional[Dict[str, float]],
    langgao_meta: Dict[str, Any],
    corpus_used: str,
    n_boot: int,
    seed: int,
) -> StageSummary:
    """Aggregate all group metrics, 95% hierarchical CIs, basis-privilege ratios, and gates."""
    metrics: Dict[str, float] = {}
    cis: Dict[str, Tuple[float, float]] = {}

    groups = {
        "langgao": [r for r in neuron_records if r["group"] == "langgao_240"],
        "random": [r for r in neuron_records if r["group"] == "random_240"],
        "real": [r for r in neuron_records if not r["is_rotated"]],
        "rotated": [r for r in neuron_records if r["is_rotated"]],
    }
    # Subgroups by Lang Gao evolution label
    for lbl in ("RG", "Superposition", "Mixed", "Replacement"):
        sub = [r for r in groups["langgao"] if r["canonical_label"] == lbl]
        if sub:
            groups[f"langgao_{lbl.lower()}"] = sub

    def _add_metric_ci(name: str, recs: Sequence[Dict[str, Any]], vals: Sequence[float], s_off: int) -> float:
        if not vals:
            return 0.0
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        metrics[name] = mean_v
        metrics[f"{name}_median"] = float(np.median(arr))
        n_ids = [r["uid"] for r in recs]
        d_ids = [r["primary_doc_id"] for r in recs]
        cis[name] = _safe_ci(arr, n_ids, d_ids, n_boot=n_boot, seed=seed + s_off)
        return mean_v

    for g_idx, (gname, recs) in enumerate(groups.items()):
        if not recs:
            continue
        base_s = g_idx * 100
        _add_metric_ci(f"{gname}_oos_ari", recs, [r["oos_ari"] for r in recs], base_s + 1)
        _add_metric_ci(f"{gname}_centroid_sep", recs, [r["centroid_sep"] for r in recs], base_s + 2)
        _add_metric_ci(f"{gname}_b_real", recs, [r["b_real"] for r in recs], base_s + 3)

        # Shapley (t_early -> t_final)
        _add_metric_ci(f"{gname}_ef_delta_wt_raw", recs, [r["shapley_ef_raw"]["delta_weight"] for r in recs], base_s + 10)
        _add_metric_ci(f"{gname}_ef_delta_up_raw", recs, [r["shapley_ef_raw"]["delta_upstream"] for r in recs], base_s + 11)
        _add_metric_ci(f"{gname}_ef_r_frozen_raw", recs, [r["shapley_ef_raw"]["r_frozen"] for r in recs], base_s + 12)
        _add_metric_ci(f"{gname}_ef_delta_wt_proc", recs, [r["shapley_ef_proc"]["delta_weight"] for r in recs], base_s + 13)
        _add_metric_ci(f"{gname}_ef_delta_up_proc", recs, [r["shapley_ef_proc"]["delta_upstream"] for r in recs], base_s + 14)
        _add_metric_ci(f"{gname}_ef_r_frozen_proc", recs, [r["shapley_ef_proc"]["r_frozen"] for r in recs], base_s + 15)

        # Grafting AUROC (real neurons)
        g_recs = [r for r in recs if r.get("grafting_ef") is not None]
        if g_recs:
            _add_metric_ci(f"{gname}_G_early_final_raw", g_recs, [r["grafting_ef"]["G_early_final_raw"] for r in g_recs], base_s + 20)
            _add_metric_ci(f"{gname}_G_final_early_raw", g_recs, [r["grafting_ef"]["G_final_early_raw"] for r in g_recs], base_s + 21)
            _add_metric_ci(f"{gname}_G_early_final_proc", g_recs, [r["grafting_ef"]["G_early_final_proc"] for r in g_recs], base_s + 22)
            _add_metric_ci(f"{gname}_G_final_early_proc", g_recs, [r["grafting_ef"]["G_final_early_proc"] for r in g_recs], base_s + 23)
            agree_vals = [1.0 if r["shapley_ef_proc"].get("fwd_bwd_agree", False) else 0.0 for r in g_recs]
            metrics[f"{gname}_ef_fwd_bwd_agree"] = float(np.mean(agree_vals))

        # Birth sup-F vs twins (when T >= 5)
        b_recs = [r for r in recs if r.get("birth") is not None]
        if b_recs:
            f_real = [float(np.mean(r["birth"]["f_real"])) for r in b_recs]
            f_rand = [float(np.mean(r["birth"]["f_rand_mean"])) for r in b_recs]
            f_dt = [float(np.mean(r["birth"]["f_dt_mean"])) for r in b_recs]
            lf_real = [float(np.mean(r["birth"]["log1p_f_real"])) for r in b_recs]
            lf_rand = [float(np.mean(r["birth"]["log1p_f_rand_mean"])) for r in b_recs]
            lf_dt = [float(np.mean(r["birth"]["log1p_f_dt_mean"])) for r in b_recs]

            _add_metric_ci(f"{gname}_f_break_real", b_recs, f_real, base_s + 30)
            _add_metric_ci(f"{gname}_delta_birth_rand", b_recs, [a - b for a, b in zip(f_real, f_rand)], base_s + 31)
            _add_metric_ci(f"{gname}_delta_birth_dt", b_recs, [a - b for a, b in zip(f_real, f_dt)], base_s + 32)
            _add_metric_ci(f"{gname}_log1p_f_real", b_recs, lf_real, base_s + 33)
            _add_metric_ci(f"{gname}_log1p_delta_birth_rand", b_recs, [a - b for a, b in zip(lf_real, lf_rand)], base_s + 34)
            _add_metric_ci(f"{gname}_log1p_delta_birth_dt", b_recs, [a - b for a, b in zip(lf_real, lf_dt)], base_s + 35)
            metrics[f"{gname}_b_rand_twin"] = float(np.mean([r["birth"]["b_rand_twin"] for r in b_recs]))
            metrics[f"{gname}_b_dt_twin"] = float(np.mean([r["birth"]["b_dt_twin"] for r in b_recs]))

        # Birth-window Shapley (t_birth-1 -> t_birth)
        sb_recs = [r for r in recs if r.get("shapley_birth_proc") is not None]
        if sb_recs:
            _add_metric_ci(f"{gname}_birth_delta_wt_proc", sb_recs, [r["shapley_birth_proc"]["delta_weight"] for r in sb_recs], base_s + 40)
            _add_metric_ci(f"{gname}_birth_delta_up_proc", sb_recs, [r["shapley_birth_proc"]["delta_upstream"] for r in sb_recs], base_s + 41)
            _add_metric_ci(f"{gname}_birth_r_frozen_proc", sb_recs, [r["shapley_birth_proc"]["r_frozen"] for r in sb_recs], base_s + 42)
        sbc_recs = [r for r in recs if r.get("shapley_birth_ctrl_diff_proc") is not None]
        if sbc_recs:
            _add_metric_ci(f"{gname}_birth_delta_wt_excess", sbc_recs, [r["shapley_birth_ctrl_diff_proc"]["delta_weight_excess"] for r in sbc_recs], base_s + 43)
            _add_metric_ci(f"{gname}_birth_delta_up_excess", sbc_recs, [r["shapley_birth_ctrl_diff_proc"]["delta_upstream_excess"] for r in sbc_recs], base_s + 44)

    # Basis-Privilege Ratios (real / rotated)
    def _ratio(num_key: str, den_key: str, out_key: str) -> None:
        if num_key in metrics and den_key in metrics:
            den = metrics[den_key]
            metrics[out_key] = float(metrics[num_key] / (den if abs(den) > 1e-6 else (1e-6 if den >= 0 else -1e-6)))

    _ratio("real_oos_ari", "rotated_oos_ari", "bpr_oos_ari")
    _ratio("real_b_real", "rotated_b_real", "bpr_b_real")
    _ratio("real_centroid_sep", "rotated_centroid_sep", "bpr_centroid_sep")
    _ratio("real_log1p_delta_birth_dt", "rotated_log1p_delta_birth_dt", "bpr_log1p_delta_birth_dt")
    _ratio("real_ef_r_frozen_proc", "rotated_ef_r_frozen_proc", "bpr_r_frozen_proc")

    # Causal Ablation Metrics
    c_res = causal_out["results"]
    if c_res:
        for cg_name, sub in [
            ("all", c_res),
            ("langgao", [x for x in c_res if x["group"] == "langgao_240"]),
            ("random", [x for x in c_res if x["group"] == "random_240"]),
            ("L3", [x for x in c_res if x["lineage_tier"] == "L3"]),
        ]:
            if not sub:
                continue
            n_ids = [x["uid"] for x in sub]
            d_ids = [x["primary_doc_id"] for x in sub]
            for field, offset in [
                ("i_marked_zero_ab", 801),
                ("i_marked_mean_ab", 802),
                ("d_old_zero", 803),
                ("d_old_mean", 804),
                ("i_null_rand_neuron", 805),
                ("kl_immediate", 806),
                ("kl_horizon_8", 807),
            ]:
                vals = [float(x[field]) for x in sub]
                key = f"causal_{cg_name}_{field}"
                metrics[key] = float(np.mean(vals))
                cis[key] = _safe_ci(vals, n_ids, d_ids, n_boot=n_boot, seed=seed + offset)

    metrics["gate0_final_max_rel_err"] = float(gate0_final["max_rel_err"])
    metrics["gate0_early_max_rel_err"] = float(gate0_early["max_rel_err"]) if gate0_early else 0.0
    metrics["shapley_max_closure_err"] = float(traj_meta["max_closure_err"])
    metrics["causal_screening_rho_median"] = float(causal_out["screening_rho_median"])
    metrics["causal_max_off_token_kl"] = float(causal_out["max_off_token_kl"])
    metrics["causal_mean_off_token_kl"] = float(causal_out["mean_off_token_kl"])

    gates = {
        "gate0_parity_final": bool(gate0_final["max_rel_err"] <= 1e-2),
        "gate0_parity_early": bool((gate0_early["max_rel_err"] <= 1e-2) if gate0_early else True),
        "shapley_closure_lt_1e5": bool(traj_meta["max_closure_err"] < 1e-5),
        "off_token_null_kl_lt_001": bool(causal_out["max_off_token_kl"] < 0.01),
        "screening_rho_gt_090": bool(causal_out["screening_rho_median"] > 0.90) if causal_out["screening_rhos"] else False,
    }

    return StageSummary(
        study="clean_neuron_evolution",
        stage="stage1_exp1_pythia160m",
        model_id=model_id,
        n_neurons=len([r for r in neuron_records if not r["is_rotated"]]),
        n_checkpoints=len(ckpts),
        gates=gates,
        metrics=metrics,
        cis=cis,
        metadata={
            "ckpts": list(ckpts),
            "t_early_rev": traj_meta["t_early_rev"],
            "t_final_rev": traj_meta["t_final_rev"],
            "corpus_used": corpus_used,
            "langgao_meta": langgao_meta,
            "n_rotated_controls": len([r for r in neuron_records if r["is_rotated"]]),
            "n_causal_audited": causal_out["n_audited"],
            "causal_tier_counts": {
                t: sum(1 for x in c_res if x["lineage_tier"] == t) for t in ("L1", "L2", "L3")
            },
            "hinge_break_skipped_insufficient_ckpts": bool(len(ckpts) < 5),
        },
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Exp 1: Pythia-160M Causal Audit (SPEC_V2)")
    p.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="HF model ID or 'auto'")
    p.add_argument("--dataset_id", type=str, default=DEFAULT_HF_DATASET, help="Lang Gao HF dataset ID")
    p.add_argument("--corpus", type=str, default="fineweb", choices=["fineweb", "wikitext", "c4"])
    p.add_argument("--n_docs", type=int, default=800, help="Total deduplicated documents")
    p.add_argument("--seq_len", type=int, default=192, help="Tokens per document")
    p.add_argument("--k_exemplars", type=int, default=40, help="Top-K doc-disjoint exemplars per split")
    p.add_argument("--k_bg", type=int, default=80, help="Background D_eval tokens for grafting AUROC")
    p.add_argument("--n_cal", type=int, default=512, help="D_select calibration points for fp64 Procrustes")
    p.add_argument("--n_ckpts", type=int, default=18, help="Number of checkpoints from default grid")
    p.add_argument("--ckpts", type=str, default="", help="Optional comma-separated HF revisions override")
    p.add_argument("--n_rotated", type=int, default=120, help="Total random-rotation virtual neurons")
    p.add_argument("--n_twin_draws", type=int, default=200, help="Random & distinct-token twin draws")
    p.add_argument("--n_causal", type=int, default=60, help="Stratified multi-mode neurons for exact causal ablation")
    p.add_argument("--n_screening_verify", type=int, default=10, help="Neurons for a*grad vs exact ablation Spearman rho")
    p.add_argument("--top_k_drivers", type=int, default=30, help="Top-K upstream MLP drivers U_A / U_B")
    p.add_argument("--n_boot", type=int, default=1000, help="Hierarchical bootstrap replicates")
    p.add_argument("--batch_size", type=int, default=16, help="Forward pass batch size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--work_dir", type=str, default="/tmp/exp1_pythia160m_work")
    p.add_argument("--out_dir", type=str, default="studies/clean_neuron_evolution/results")
    p.add_argument("--cleanup_hf_cache", action="store_true", default=True)
    p.add_argument("--no_cleanup_hf_cache", dest="cleanup_hf_cache", action="store_false")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test: 2 ckpts, 8 neurons, 60 docs (<60s)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t_start = time.time()

    if args.smoke:
        _log("=== SMOKE MODE ENABLED (2 ckpts, 8 real neurons, 60 docs) ===")
        ckpts = list(SMOKE_CKPTS)
        n_docs = 60
        seq_len = 128
        k_exemplars = 12
        k_bg = 20
        n_cal = 48
        max_langgao = 4
        n_rotated = 4
        n_twin_draws = 20
        n_causal = 4
        n_screening_verify = 2
        n_boot = 200
    else:
        if args.ckpts.strip():
            ckpts = [c.strip() for c in args.ckpts.split(",") if c.strip()]
        else:
            if args.n_ckpts >= len(DEFAULT_CKPTS):
                ckpts = list(DEFAULT_CKPTS)
            else:
                idx = np.linspace(0, len(DEFAULT_CKPTS) - 1, num=args.n_ckpts, dtype=int)
                ckpts = [DEFAULT_CKPTS[int(i)] for i in sorted(set(idx.tolist()))]
        n_docs = args.n_docs
        seq_len = args.seq_len
        k_exemplars = args.k_exemplars
        k_bg = args.k_bg
        n_cal = args.n_cal
        max_langgao = None
        n_rotated = args.n_rotated
        n_twin_draws = args.n_twin_draws
        n_causal = args.n_causal
        n_screening_verify = args.n_screening_verify
        n_boot = args.n_boot

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Device: {device} | PyTorch: {torch.__version__}")

    model_id = _detect_model_id_from_hf(args.dataset_id, args.model_id)
    _log(f"Model ID: {model_id} | Checkpoints ({len(ckpts)}): {ckpts}")

    # 1. Load neuron subjects (Group A: LangGao, Group B: Random layer-matched, Control: Rotated)
    group_a, langgao_meta = load_langgao_neurons(args.dataset_id, max_neurons=max_langgao)
    _log(f"Loaded Group A (LangGao): {len(group_a)} neurons | labels={langgao_meta['label_counts']}")

    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(model_id)
    d_mlp = int(getattr(cfg, "intermediate_size", 4 * int(cfg.hidden_size)))
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    group_b = sample_random_matched_neurons(group_a, d_mlp=d_mlp, seed=args.seed)
    active_layers = sorted({s.layer for s in group_a})
    group_rot, rot_sub_by_layer = build_rotated_controls(active_layers, d_mlp=d_mlp, n_total_rotated=n_rotated)
    subjects = group_a + group_b + group_rot
    _log(
        f"Subjects ready: Group A={len(group_a)}, Group B={len(group_b)}, "
        f"Rotated={len(group_rot)} across layers {active_layers}"
    )

    # 2. Load corpus & strict 3-way document-disjoint split
    corpus = load_corpus_and_split(
        tokenizer=tokenizer,
        corpus_name=args.corpus,
        n_docs=n_docs,
        seq_len=seq_len,
        seed=args.seed,
        work_dir=work_dir,
    )

    # 3. Pass 0 at final checkpoint (Gate-0 parity + top-K doc-disjoint exemplar discovery)
    final_rev = ckpts[-1]
    manifest = run_final_discovery_pass(
        model_id=model_id,
        final_rev=final_rev,
        subjects=subjects,
        rot_sub_by_layer=rot_sub_by_layer,
        corpus=corpus,
        active_layers=active_layers,
        k_exemplars=k_exemplars,
        k_bg=k_bg,
        n_cal=n_cal,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
        work_dir=work_dir,
    )
    gate0_final = manifest["meta"]["gate0_final"]

    # 4. Resumable per-checkpoint extraction sweep
    gate0_early: Optional[Dict[str, float]] = None
    for i, rev in enumerate(ckpts):
        _, g0 = extract_checkpoint_npz(
            model_id=model_id,
            revision=rev,
            run_gate0=(i == 0 and rev != final_rev),
            subjects=subjects,
            rot_sub_by_layer=rot_sub_by_layer,
            corpus=corpus,
            manifest=manifest,
            active_layers=active_layers,
            batch_size=args.batch_size,
            device=device,
            work_dir=work_dir,
            cleanup_hf_cache=args.cleanup_hf_cache,
            keep_cached=(rev == final_rev),
        )
        if i == 0 and g0 is not None:
            gate0_early = g0

    # 5. Ward geometry, birth-order & sup-F twins, Shapley + fp64 Procrustes + Grafting
    _log("Running Ward geometry, birth-order twins, and exact Shapley + fp64 Procrustes analysis...")
    neuron_records, traj_meta = run_trajectory_and_shapley_analysis(
        ckpts=ckpts,
        subjects=subjects,
        rot_sub_by_layer=rot_sub_by_layer,
        corpus=corpus,
        manifest=manifest,
        active_layers=active_layers,
        n_twin_draws=n_twin_draws,
        seed=args.seed,
        work_dir=work_dir,
    )

    # 6. Exact fp32 marked-token-only causal ablation audit at final checkpoint
    causal_out = run_causal_ablation_audit(
        model_id=model_id,
        final_rev=final_rev,
        tokenizer=tokenizer,
        neuron_records=neuron_records,
        corpus=corpus,
        manifest=manifest,
        target_n_causal=n_causal,
        n_screening_verify=n_screening_verify,
        top_k_drivers=args.top_k_drivers,
        batch_size=min(args.batch_size, 8),
        seed=args.seed,
        device=device,
    )

    # 7. Aggregate StageSummary and write atomic JSON outputs
    summary = aggregate_stage_summary(
        model_id=model_id,
        ckpts=ckpts,
        neuron_records=neuron_records,
        traj_meta=traj_meta,
        causal_out=causal_out,
        gate0_final=gate0_final,
        gate0_early=gate0_early,
        langgao_meta=langgao_meta,
        corpus_used=corpus["corpus_used"],
        n_boot=n_boot,
        seed=args.seed,
    )

    # Strip internal index arrays before serializing per-neuron breakdown
    clean_records = []
    for r in neuron_records:
        clean_records.append({k: v for k, v in r.items() if not k.startswith("_")})

    summary_path = out_dir / "exp1_pythia160m_summary.json"
    neurons_path = out_dir / "exp1_pythia160m_neurons.json"
    atomic_write_json(summary_path, summary.to_dict())
    atomic_write_json(neurons_path, clean_records)

    elapsed = time.time() - t_start
    _log(f"DONE in {elapsed:.1f}s!")
    _log(f"Summary written to: {summary_path}")
    _log(f"Neurons written to: {neurons_path}")
    _log(f"Gates: {summary.gates}")


if __name__ == "__main__":
    main()
