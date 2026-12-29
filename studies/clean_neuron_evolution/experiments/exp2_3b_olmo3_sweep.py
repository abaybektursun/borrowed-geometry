"""Stage 2 Combined Exp 2 + Exp 3B Sweep on allenai/Olmo-3-1025-7B (16 Stage-1 Ckpts).

Single-pass, resumable, zero-double-dipping confirmatory sweep that pays the
16 x 14.6 GB HuggingFace checkpoint download ONCE:

1. Fresh Confirmatory Poles + Both SwiGLU Poles (+ and -):
   - 240 fresh held-out poles (120 neurons = 40/layer x 2 signs) across layers
     8, 16, 24 (25%, 50%, 75% depth), strictly disjoint from exploratory
     BANK/neurons/w3/o7/draw/S.json (300 neurons).
   - 120 Random-Rotation MLP Basis Control virtual neurons (40/layer) via
     make_random_rotation_basis(11008, seed=200 + layer).

2. Corpus & Strict 3-Way Document-Disjoint Split:
   - 600-1,000 deduplicated (exact + 13-gram) public documents x 128-256 tokens,
     split 20% D_select / 40% D_cluster / 40% D_eval with <= 1 token/doc.

3. Single-Pass Sequential Checkpoint Extraction (t_final FIRST, then t_0..t_{T-2}):
   - Loads each checkpoint in bf16 for fast forward passes, immediately casts
     captured h_in, a, W_g, W_u to fp32 (Measurement Law c), asserts Gate-0
     parity <= 1e-2, caches H_cal [512, 4096] fp32 per layer for fp64 Procrustes,
     writes compact atomic ckpt_<rev>.npz (--resume skips existing), and
     optionally deletes the HF cache snapshot (--cleanup_hf_cache).
   - At t_final, immediately runs exact fp32 marked-token causal ablations (zero
     & mean, bidirectional 0->1 and 1->0, random neuron null, off-token null
     gate < 0.01, immediate & [t*, t*+8] KL, active-KL-mass tiers, and
     rotated-basis directional ablation) so t_final is never downloaded twice.

4. Exp 2 — Exact SwiGLU Shapley + 4-Way Bilinear + Procrustes Grafting:
   - Across (t_early -> t_final) and (t_birth-1 -> t_birth) on disjoint D_eval:
     2-player Shapley, 4-way SwiGLU bilinear midpoint, cosine-angle vs scale,
     raw & fp64 Procrustes-aligned swaps, cross-checkpoint grafting G(t1, t2)
     vs G(t2, t1), minus matched-layer non-birth control neurons.

5. Exp 3B — Clusterer-Free Ward Geometry + Active-KL-Mass Tiers + Causal Ablation:
   - Ward bipartition in orthogonalized h_perp space on D_cluster (<= 1 tok/doc),
     frozen centroids assigned out-of-sample on D_eval, evaluated against 200
     random twins + 200 distinct-token twins (b_real, delta_birth in raw F &
     log1p(F)), Basis-Privilege Ratio (real vs rotated), bidirectional primacy
     d_old, active-KL-mass tiers (0-20%, 20-50%, 50-80%), and residual lineage
     regression.

Writes canonical StageSummary JSON to:
  studies/clean_neuron_evolution/results/exp2_3b_olmo3_summary.json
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.banks import (
    DEFAULT_BANKS_ROOT,
    parse_pole_label,
    split_document_disjoint_3way,
)
from studies.clean_neuron_evolution.lib.decomposition import (
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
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
    NeuronPole,
    StageSummary,
)
from studies.clean_neuron_evolution.lib.stats import (
    atomic_write_json,
    atomic_write_npz,
    bh_fdr,
    hierarchical_bootstrap_ci,
)
from studies.clean_neuron_evolution.lib.ward_geometry import (
    assign_nearest_centroid,
    cosine_normalize,
    evaluate_hinge_break_at,
    orthogonalize_residuals,
    partition_active_kl_tiers,
    residual_lineage_regression,
    sample_distinct_token_twins,
    sample_random_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)


DEFAULT_MODEL_ID = "allenai/Olmo-3-1025-7B"
DEFAULT_LAYERS = (8, 16, 24)
OLMO3_D_MLP = 11008
OLMO3_D_MODEL = 4096

# Exact 16 valid Stage-1 HF branches verified from 00_ASSETS.md & BANK/neurons/w3/grid/
DEFAULT_OLMO3_REVISIONS: Tuple[str, ...] = (
    "stage1-step0",
    "stage1-step1000",
    "stage1-step2000",
    "stage1-step3000",
    "stage1-step5000",
    "stage1-step8000",
    "stage1-step12000",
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

SMOKE_OLMO3_REVISIONS: Tuple[str, ...] = (
    "stage1-step0",
    "stage1-step1413814",
)

# Embedded exploratory neurons from BANK/neurons/w3/o7/draw/S.json for layers 8, 16, 24
# so confirmatory disjointness holds even on remote GPU hosts without BANK/ mounted.
EMBEDDED_EXPLORATORY_NEURONS: Dict[int, Set[int]] = {
    8: {179, 3846, 5063, 6643, 6822, 8341, 9190, 10397, 10948},
    16: {864, 1206, 2846, 3013, 5767, 6982, 7180, 7733, 10389, 10459},
    24: {269, 1234, 2862, 3498, 3927, 5066, 5586, 7411, 7822, 8193},
}

DEFAULT_S_JSON_PATH = DEFAULT_BANKS_ROOT / "w3" / "o7" / "draw" / "S.json"


# ---------------------------------------------------------------------------
# Helpers: revision sanitization, HF cache cleanup, pole sampling
# ---------------------------------------------------------------------------

def _safe_rev_name(rev: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rev)


def _step_from_revision(rev: str, fallback_idx: int) -> int:
    m = re.search(r"step(\d+)", rev)
    return int(m.group(1)) if m else int(fallback_idx)


def _cleanup_hf_model_cache(model_id: str) -> None:
    """Remove downloaded HF hub snapshots/blobs for model_id to keep disk small."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    if repo_dir.is_dir():
        shutil.rmtree(repo_dir, ignore_errors=True)
    # huggingface_hub >= 1.x stores large safetensor blobs in shared hub/blobs & hub/xet
    for extra in ("blobs", "xet"):
        d = hub_dir / extra
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


def load_excluded_neurons(exclude_json: Optional[Path]) -> Dict[int, Set[int]]:
    """Load exploratory neuron IDs to exclude (embedded + optional S.json)."""
    excluded: Dict[int, Set[int]] = {
        layer: set(ns) for layer, ns in EMBEDDED_EXPLORATORY_NEURONS.items()
    }
    candidates = []
    if exclude_json is not None:
        candidates.append(Path(exclude_json))
    elif DEFAULT_S_JSON_PATH.is_file():
        candidates.append(DEFAULT_S_JSON_PATH)

    for path in candidates:
        if not path.is_file():
            continue
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for label in raw:
            p = parse_pole_label(str(label))
            excluded.setdefault(p.layer, set()).add(p.neuron)
    return excluded


def sample_confirmatory_poles(
    layers: Sequence[int],
    n_neurons_per_layer: int,
    d_mlp: int,
    excluded: Dict[int, Set[int]],
    seed: int,
) -> Tuple[List[NeuronPole], Dict[int, np.ndarray]]:
    """Sample fresh confirmatory neurons (both + and - SwiGLU poles), disjoint from S.json."""
    rng = np.random.default_rng(seed)
    poles: List[NeuronPole] = []
    layer_neurons: Dict[int, np.ndarray] = {}

    for layer in layers:
        excl = excluded.get(int(layer), set())
        avail = np.array([n for n in range(d_mlp) if n not in excl], dtype=np.int64)
        if avail.size < n_neurons_per_layer:
            raise ValueError(
                f"Layer {layer} has only {avail.size} available neurons < {n_neurons_per_layer}"
            )
        chosen = np.sort(rng.choice(avail, size=n_neurons_per_layer, replace=False))
        layer_neurons[int(layer)] = chosen
        for n in chosen.tolist():
            poles.append(NeuronPole(layer=int(layer), neuron=int(n), sign=1))
            poles.append(NeuronPole(layer=int(layer), neuron=int(n), sign=-1))

    return poles, layer_neurons


def load_or_build_rotation_subspace(
    cache_path: Path,
    layers: Sequence[int],
    n_rot_per_layer: int,
    d_mlp: int,
) -> Dict[int, np.ndarray]:
    """Build (or load cached) top n_rot_per_layer rows of Haar-random O(d_mlp) per layer.

    Uses make_random_rotation_basis(d_mlp, seed=200 + layer) per SPEC_V2.
    Stores only the [n_rot_per_layer, d_mlp] fp32 rows on disk to keep cache small.
    """
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            ok = all(
                f"R_L{l}" in d.files and d[f"R_L{l}"].shape == (n_rot_per_layer, d_mlp)
                for l in layers
            )
            if ok:
                return {int(l): np.asarray(d[f"R_L{l}"], dtype=np.float32) for l in layers}

    rot_map: Dict[int, np.ndarray] = {}
    save_dict: Dict[str, np.ndarray] = {}
    for l in layers:
        R_sub = np.ascontiguousarray(
            make_random_rotation_basis(d_mlp, seed=200 + int(l), n_rows=n_rot_per_layer),
            dtype=np.float32,
        )
        rot_map[int(l)] = R_sub
        save_dict[f"R_L{l}"] = R_sub

    atomic_write_npz(cache_path, **save_dict)
    return rot_map


# ---------------------------------------------------------------------------
# Corpus loading, 13-gram deduplication, and 3-way document-disjoint split
# ---------------------------------------------------------------------------

def _text_13gram_hashes(text: str) -> Set[bytes]:
    words = text.lower().split()
    if len(words) < 13:
        return set()
    # Sample every 4th 13-gram for fast streaming dedup while catching near-duplicates
    out: Set[bytes] = set()
    for i in range(0, len(words) - 12, 4):
        gram = " ".join(words[i : i + 13]).encode("utf-8", errors="ignore")
        out.add(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def _iter_public_text_stream(dataset_name: str):
    """Stream public text documents with clean fallbacks."""
    from datasets import load_dataset

    candidates: List[Tuple[str, Optional[str], str]] = []
    if dataset_name == "fineweb":
        candidates = [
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
) -> Dict[str, Any]:
    """Build or reload deduplicated tokenized corpus with strict 3-way doc split."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["input_ids"].shape == (n_docs, seq_len):
                return {
                    "input_ids": np.asarray(d["input_ids"], dtype=np.int64),
                    "doc_ids": np.asarray(d["doc_ids"], dtype=np.int64),
                    "d_select_docs": np.asarray(d["d_select_docs"], dtype=np.int64),
                    "d_cluster_docs": np.asarray(d["d_cluster_docs"], dtype=np.int64),
                    "d_eval_docs": np.asarray(d["d_eval_docs"], dtype=np.int64),
                    "cal_pairs": np.asarray(d["cal_pairs"], dtype=np.int64),
                    "bg_pairs": np.asarray(d["bg_pairs"], dtype=np.int64),
                }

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

    input_ids = np.stack(collected_ids, axis=0)  # [n_docs, seq_len]
    doc_ids = np.arange(n_docs, dtype=np.int64)
    splits = split_document_disjoint_3way(
        doc_ids, ratios=(0.2, 0.4, 0.4), seed=seed, enforce_one_per_doc=True
    )
    d_sel = splits["D_select"]
    d_clu = splits["D_cluster"]
    d_ev = splits["D_eval"]

    # Deterministic calibration pairs from D_select ([512, 2] of (doc_idx, pos))
    rng = np.random.default_rng(seed + 17)
    n_cal = min(512, max(64, d_sel.size * (seq_len - 2)))
    cal_docs = rng.choice(d_sel, size=n_cal, replace=(n_cal > d_sel.size))
    cal_pos = rng.integers(1, seq_len, size=n_cal)
    cal_pairs = np.stack([cal_docs, cal_pos], axis=1).astype(np.int64)

    # Deterministic background pairs from D_eval (<= 1 token/doc for grafting AUROC)
    n_bg = min(256, d_ev.size)
    bg_docs = np.sort(rng.choice(d_ev, size=n_bg, replace=False))
    bg_pos = rng.integers(1, seq_len, size=n_bg)
    bg_pairs = np.stack([bg_docs, bg_pos], axis=1).astype(np.int64)

    atomic_write_npz(
        cache_path,
        input_ids=input_ids,
        doc_ids=doc_ids,
        d_select_docs=d_sel,
        d_cluster_docs=d_clu,
        d_eval_docs=d_ev,
        cal_pairs=cal_pairs,
        bg_pairs=bg_pairs,
    )
    return {
        "input_ids": input_ids,
        "doc_ids": doc_ids,
        "d_select_docs": d_sel,
        "d_cluster_docs": d_clu,
        "d_eval_docs": d_ev,
        "cal_pairs": cal_pairs,
        "bg_pairs": bg_pairs,
    }


# ---------------------------------------------------------------------------
# Checkpoint extraction helpers
# ---------------------------------------------------------------------------

def _load_model_bf16(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to(device)
    return model


def _extract_weights_for_layers(
    adapter: MLPAdapter,
    layers: Sequence[int],
    layer_neurons: Dict[int, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract [n_layers, n_neurons_per_layer, d_model] fp32 W_g and W_u."""
    n_l = len(layers)
    n_n = len(layer_neurons[int(layers[0])])
    W_g = np.zeros((n_l, n_n, adapter.d_model), dtype=np.float32)
    W_u = np.zeros((n_l, n_n, adapter.d_model), dtype=np.float32)
    for li, l in enumerate(layers):
        for ni, n_idx in enumerate(layer_neurons[int(l)].tolist()):
            w = adapter.extract_neuron_weights_fp32(int(l), int(n_idx), fold_pre_ln=True)
            assert w.w_g is not None and w.w_u is not None
            W_g[li, ni] = w.w_g
            W_u[li, ni] = w.w_u
    return W_g, W_u


@torch.inference_mode()
def discover_tfinal_exemplars(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layers: Sequence[int],
    layer_neurons: Dict[int, np.ndarray],
    rot_subspace: Dict[int, np.ndarray],
    d_select_docs: np.ndarray,
    d_cluster_docs: np.ndarray,
    d_eval_docs: np.ndarray,
    k_cluster: int,
    k_eval: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Single full-corpus pass at t_final to select <=1 token/doc exemplars per pole.

    Selection strictly respects the 3-way document-disjoint split:
      - D_select: computes per-neuron activation mean & q99 (for mean ablation & tiering)
      - D_cluster: selects top-k_cluster (doc, pos) exemplars per pole (<= 1 tok/doc)
      - D_eval: selects top-k_eval (doc, pos) exemplars per pole (<= 1 tok/doc)
    """
    n_docs, seq_len = input_ids.shape
    n_l = len(layers)
    n_n = len(layer_neurons[int(layers[0])])
    n_r = rot_subspace[int(layers[0])].shape[0]
    n_real_poles = n_l * n_n * 2
    n_rot_poles = n_l * n_r

    # Per-doc max pole-signed activation and argmax position (pos >= 1)
    doc_max_real = np.full((n_real_poles, n_docs), -np.inf, dtype=np.float32)
    doc_pos_real = np.ones((n_real_poles, n_docs), dtype=np.int64)
    doc_max_rot = np.full((n_rot_poles, n_docs), -np.inf, dtype=np.float32)
    doc_pos_rot = np.ones((n_rot_poles, n_docs), dtype=np.int64)

    # Track D_select mean activation for upstream layers (L - 1) for mean-ablation
    upstream_layers = sorted(set(int(l) - 1 for l in layers if int(l) > 0))
    all_capture_layers = sorted(set(list(layers) + upstream_layers))
    d_sel_set = set(d_select_docs.tolist())
    up_sum = {ul: np.zeros(adapter.d_mlp, dtype=np.float64) for ul in upstream_layers}
    up_count = {ul: 0 for ul in upstream_layers}

    rot_tensors = {
        int(l): torch.as_tensor(rot_subspace[int(l)], dtype=torch.float32, device=device)
        for l in layers
    }
    neuron_tensors = {
        int(l): torch.as_tensor(layer_neurons[int(l)], dtype=torch.long, device=device)
        for l in layers
    }

    for start in range(0, n_docs, batch_size):
        end = min(n_docs, start + batch_size)
        b_ids = torch.as_tensor(input_ids[start:end], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=all_capture_layers, fold_pre_ln=True)

        # Accumulate upstream mean activations strictly on D_select docs
        sel_mask = [i for i, d_idx in enumerate(range(start, end)) if d_idx in d_sel_set]
        if sel_mask:
            sel_t = torch.as_tensor(sel_mask, dtype=torch.long, device=device)
            for ul in upstream_layers:
                a_ul = io[ul]["a"][sel_t, 1:, :]  # [B_sel, T-1, d_mlp] fp32
                up_sum[ul] += a_ul.sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                up_count[ul] += int(a_ul.shape[0] * a_ul.shape[1])

        for li, l in enumerate(layers):
            a_full = io[int(l)]["a"][:, 1:, :]  # exclude pos 0 -> [B, T-1, d_mlp] fp32
            a_sel = a_full[:, :, neuron_tensors[int(l)]]  # [B, T-1, n_n]

            # Real + and - poles
            max_pos_vals, max_pos_idx = a_sel.max(dim=1)  # [B, n_n]
            max_neg_vals, max_neg_idx = (-a_sel).max(dim=1)  # [B, n_n]

            mp_v = max_pos_vals.cpu().numpy()
            mp_i = max_pos_idx.cpu().numpy() + 1
            mn_v = max_neg_vals.cpu().numpy()
            mn_i = max_neg_idx.cpu().numpy() + 1

            for ni in range(n_n):
                p_plus = (li * n_n + ni) * 2
                p_minus = p_plus + 1
                doc_max_real[p_plus, start:end] = mp_v[:, ni]
                doc_pos_real[p_plus, start:end] = mp_i[:, ni]
                doc_max_real[p_minus, start:end] = mn_v[:, ni]
                doc_pos_real[p_minus, start:end] = mn_i[:, ni]

            # Rotated virtual neurons (+ pole)
            a_rot = torch.matmul(a_full, rot_tensors[int(l)].t())  # [B, T-1, n_r]
            rm_v, rm_i = a_rot.max(dim=1)
            rm_v_np = rm_v.cpu().numpy()
            rm_i_np = rm_i.cpu().numpy() + 1
            for ri in range(n_r):
                pr = li * n_r + ri
                doc_max_rot[pr, start:end] = rm_v_np[:, ri]
                doc_pos_rot[pr, start:end] = rm_i_np[:, ri]

    upstream_means = {
        ul: (up_sum[ul] / max(up_count[ul], 1)).astype(np.float32)
        for ul in upstream_layers
    }

    def _select_top_pairs(
        doc_max: np.ndarray, doc_pos: np.ndarray, split_docs: np.ndarray, k: int
    ) -> np.ndarray:
        k_eff = min(k, split_docs.size)
        n_p = doc_max.shape[0]
        pairs = np.zeros((n_p, k_eff, 2), dtype=np.int64)
        sub_vals = doc_max[:, split_docs]  # [n_p, n_split]
        for p in range(n_p):
            order = np.argsort(-sub_vals[p], kind="mergesort")[:k_eff]
            chosen_docs = split_docs[order]
            chosen_pos = doc_pos[p, chosen_docs]
            pairs[p, :, 0] = chosen_docs
            pairs[p, :, 1] = chosen_pos
        return pairs

    real_clu_pairs = _select_top_pairs(doc_max_real, doc_pos_real, d_cluster_docs, k_cluster)
    real_eval_pairs = _select_top_pairs(doc_max_real, doc_pos_real, d_eval_docs, k_eval)
    rot_clu_pairs = _select_top_pairs(doc_max_rot, doc_pos_rot, d_cluster_docs, k_cluster)
    rot_eval_pairs = _select_top_pairs(doc_max_rot, doc_pos_rot, d_eval_docs, k_eval)

    # Also compute q99 on D_select per pole for threshold reference
    real_q99_sel = np.quantile(doc_max_real[:, d_select_docs], 0.90, axis=1).astype(np.float32)
    rot_q99_sel = np.quantile(doc_max_rot[:, d_select_docs], 0.90, axis=1).astype(np.float32)

    return {
        "real_clu_pairs": real_clu_pairs,    # [n_real_poles, k_clu, 2]
        "real_eval_pairs": real_eval_pairs,  # [n_real_poles, k_eval, 2]
        "rot_clu_pairs": rot_clu_pairs,      # [n_rot_poles, k_clu, 2]
        "rot_eval_pairs": rot_eval_pairs,    # [n_rot_poles, k_eval, 2]
        "real_q99_sel": real_q99_sel,
        "rot_q99_sel": rot_q99_sel,
        "upstream_means": upstream_means,
    }


def _build_unique_pair_index(
    pairs_list: Sequence[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Deduplicate (doc, pos) pairs across poles into a compact unique array + index maps."""
    pair_to_uid: Dict[Tuple[int, int], int] = {}
    unique_pairs: List[Tuple[int, int]] = []
    index_maps: List[np.ndarray] = []

    for arr in pairs_list:
        orig_shape = arr.shape[:-1]
        flat = arr.reshape(-1, 2)
        idx_map = np.empty(flat.shape[0], dtype=np.int64)
        for i in range(flat.shape[0]):
            key = (int(flat[i, 0]), int(flat[i, 1]))
            uid = pair_to_uid.get(key)
            if uid is None:
                uid = len(unique_pairs)
                pair_to_uid[key] = uid
                unique_pairs.append(key)
            idx_map[i] = uid
        index_maps.append(idx_map.reshape(orig_shape))

    return np.asarray(unique_pairs, dtype=np.int64), index_maps


@torch.inference_mode()
def extract_checkpoint_compact(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layers: Sequence[int],
    layer_neurons: Dict[int, np.ndarray],
    rot_subspace: Dict[int, np.ndarray],
    exemplars: Dict[str, Any],
    cal_pairs: np.ndarray,
    bg_pairs: np.ndarray,
    batch_size: int,
    device: torch.device,
    save_cluster_h: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract compact fp32 checkpoint features (weights, H_cal, h_eval, activations)."""
    n_docs = input_ids.shape[0]
    n_l = len(layers)
    n_n = len(layer_neurons[int(layers[0])])
    n_r = rot_subspace[int(layers[0])].shape[0]

    W_g, W_u = _extract_weights_for_layers(adapter, layers, layer_neurons)

    # Build per-layer unique (doc, pos) queries
    real_clu = exemplars["real_clu_pairs"]   # [n_l * n_n * 2, k_clu, 2]
    real_eval = exemplars["real_eval_pairs"] # [n_l * n_n * 2, k_eval, 2]
    rot_clu = exemplars["rot_clu_pairs"]     # [n_l * n_r, k_clu, 2]
    rot_eval = exemplars["rot_eval_pairs"]   # [n_l * n_r, k_eval, 2]

    k_clu = real_clu.shape[1]
    k_eval = real_eval.shape[1]
    n_cal = cal_pairs.shape[0]
    n_bg = bg_pairs.shape[0]

    # Collect unique (doc, pos) for h_in saving on D_eval (+ optional D_cluster at t_final)
    eval_unique_pairs, eval_maps = _build_unique_pair_index([real_eval, bg_pairs])
    real_eval_uid = eval_maps[0]  # [n_real_poles, k_eval]
    bg_uid = eval_maps[1]         # [n_bg]

    clu_unique_pairs = None
    real_clu_uid = None
    if save_cluster_h:
        clu_unique_pairs, clu_maps = _build_unique_pair_index([real_clu, rot_clu])
        real_clu_uid = clu_maps[0]
        rot_clu_uid = clu_maps[1]
    else:
        rot_clu_uid = None

    # Map doc_idx -> list of (target_array_id, slot_idx, pos)
    # To stay vectorized and fast, index directly per batch!
    doc_to_eval_u: Dict[int, List[Tuple[int, int]]] = {}
    for u_i, (d_i, p_i) in enumerate(eval_unique_pairs.tolist()):
        doc_to_eval_u.setdefault(d_i, []).append((u_i, p_i))

    doc_to_cal: Dict[int, List[Tuple[int, int]]] = {}
    for c_i, (d_i, p_i) in enumerate(cal_pairs.tolist()):
        doc_to_cal.setdefault(d_i, []).append((c_i, p_i))

    doc_to_clu_u: Dict[int, List[Tuple[int, int]]] = {}
    if save_cluster_h and clu_unique_pairs is not None:
        for u_i, (d_i, p_i) in enumerate(clu_unique_pairs.tolist()):
            doc_to_clu_u.setdefault(d_i, []).append((u_i, p_i))

    # Also collect all (doc, pos) needed for activations (real_clu, rot_clu, real_eval, rot_eval, bg)
    all_act_pairs, act_maps = _build_unique_pair_index(
        [real_clu, real_eval, rot_clu, rot_eval, bg_pairs]
    )
    act_real_clu_uid, act_real_eval_uid, act_rot_clu_uid, act_rot_eval_uid, act_bg_uid = act_maps
    doc_to_act_u: Dict[int, List[Tuple[int, int]]] = {}
    for u_i, (d_i, p_i) in enumerate(all_act_pairs.tolist()):
        doc_to_act_u.setdefault(d_i, []).append((u_i, p_i))

    H_cal = np.zeros((n_l, n_cal, adapter.d_model), dtype=np.float32)
    H_eval_u = np.zeros((n_l, eval_unique_pairs.shape[0], adapter.d_model), dtype=np.float32)
    H_clu_u = (
        np.zeros((n_l, clu_unique_pairs.shape[0], adapter.d_model), dtype=np.float32)
        if save_cluster_h and clu_unique_pairs is not None
        else None
    )

    n_act_u = all_act_pairs.shape[0]
    A_real_u = np.zeros((n_l, n_act_u, n_n), dtype=np.float32)
    A_rot_u = np.zeros((n_l, n_act_u, n_r), dtype=np.float32)

    rot_tensors = {
        int(l): torch.as_tensor(rot_subspace[int(l)], dtype=torch.float32, device=device)
        for l in layers
    }
    neuron_tensors = {
        int(l): torch.as_tensor(layer_neurons[int(l)], dtype=torch.long, device=device)
        for l in layers
    }

    # Only run forward passes on docs that appear in any query set
    needed_docs = sorted(
        set(doc_to_eval_u.keys())
        | set(doc_to_cal.keys())
        | set(doc_to_act_u.keys())
        | set(doc_to_clu_u.keys())
    )

    for start in range(0, len(needed_docs), batch_size):
        batch_docs = needed_docs[start : start + batch_size]
        b_ids = torch.as_tensor(input_ids[batch_docs], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)

        # Gather batch-local coordinates
        cal_b, cal_p, cal_slot = [], [], []
        ev_b, ev_p, ev_slot = [], [], []
        cl_b, cl_p, cl_slot = [], [], []
        ac_b, ac_p, ac_slot = [], [], []

        for bi, d_i in enumerate(batch_docs):
            for slot, p_i in doc_to_cal.get(d_i, ()):
                cal_b.append(bi); cal_p.append(p_i); cal_slot.append(slot)
            for slot, p_i in doc_to_eval_u.get(d_i, ()):
                ev_b.append(bi); ev_p.append(p_i); ev_slot.append(slot)
            for slot, p_i in doc_to_clu_u.get(d_i, ()):
                cl_b.append(bi); cl_p.append(p_i); cl_slot.append(slot)
            for slot, p_i in doc_to_act_u.get(d_i, ()):
                ac_b.append(bi); ac_p.append(p_i); ac_slot.append(slot)

        for li, l in enumerate(layers):
            h_in = io[int(l)]["h_in"]  # [B, T, d_model] fp32
            a_full = io[int(l)]["a"]   # [B, T, d_mlp] fp32

            if cal_slot:
                H_cal[li, cal_slot] = h_in[cal_b, cal_p].cpu().numpy()
            if ev_slot:
                H_eval_u[li, ev_slot] = h_in[ev_b, ev_p].cpu().numpy()
            if cl_slot and H_clu_u is not None:
                H_clu_u[li, cl_slot] = h_in[cl_b, cl_p].cpu().numpy()
            if ac_slot:
                a_sub = a_full[ac_b, ac_p]  # [M, d_mlp]
                A_real_u[li, ac_slot] = a_sub[:, neuron_tensors[int(l)]].cpu().numpy()
                A_rot_u[li, ac_slot] = torch.matmul(a_sub, rot_tensors[int(l)].t()).cpu().numpy()

    # Slice pole-indexed activation matrices (signed by pole sign!)
    n_real_poles = n_l * n_n * 2
    n_rot_poles = n_l * n_r
    a_real_clu = np.zeros((n_real_poles, k_clu), dtype=np.float32)
    a_real_eval = np.zeros((n_real_poles, k_eval), dtype=np.float32)
    a_real_bg = np.zeros((n_real_poles, n_bg), dtype=np.float32)

    for li in range(n_l):
        for ni in range(n_n):
            p_plus = (li * n_n + ni) * 2
            p_minus = p_plus + 1
            a_real_clu[p_plus] = A_real_u[li, act_real_clu_uid[p_plus], ni]
            a_real_clu[p_minus] = -A_real_u[li, act_real_clu_uid[p_minus], ni]
            a_real_eval[p_plus] = A_real_u[li, act_real_eval_uid[p_plus], ni]
            a_real_eval[p_minus] = -A_real_u[li, act_real_eval_uid[p_minus], ni]
            a_real_bg[p_plus] = A_real_u[li, act_bg_uid, ni]
            a_real_bg[p_minus] = -A_real_u[li, act_bg_uid, ni]

    a_rot_clu = np.zeros((n_rot_poles, k_clu), dtype=np.float32)
    a_rot_eval = np.zeros((n_rot_poles, k_eval), dtype=np.float32)
    for li in range(n_l):
        for ri in range(n_r):
            pr = li * n_r + ri
            a_rot_clu[pr] = A_rot_u[li, act_rot_clu_uid[pr], ri]
            a_rot_eval[pr] = A_rot_u[li, act_rot_eval_uid[pr], ri]

    out: Dict[str, np.ndarray] = {
        "W_g": W_g,
        "W_u": W_u,
        "H_cal": H_cal,
        "H_eval_u": H_eval_u,
        "real_eval_uid": real_eval_uid,
        "bg_uid": bg_uid,
        "a_real_clu": a_real_clu,
        "a_real_eval": a_real_eval,
        "a_real_bg": a_real_bg,
        "a_rot_clu": a_rot_clu,
        "a_rot_eval": a_rot_eval,
    }
    if save_cluster_h and H_clu_u is not None and real_clu_uid is not None and rot_clu_uid is not None:
        out["H_clu_u"] = H_clu_u
        out["real_clu_uid"] = real_clu_uid
        out["rot_clu_uid"] = rot_clu_uid
    return out


# ---------------------------------------------------------------------------
# Exp 3B t_final exact fp32 marked-token causal ablation & KL-mass tiering
# ---------------------------------------------------------------------------

def _kl_div_from_logits_fp32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact fp32 KL(softmax(p) || softmax(q)) per position: returns [...] fp32."""
    log_p = F.log_softmax(logits_p.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_q.to(torch.float32), dim=-1)
    p = log_p.exp()
    return torch.clamp((p * (log_p - log_q)).sum(dim=-1), min=0.0)


@torch.inference_mode()
def _find_upstream_drivers_for_mode(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layer: int,
    neuron: int,
    sign: int,
    mode_pairs: np.ndarray,
    k_drivers: int,
    device: torch.device,
) -> np.ndarray:
    """Identify top-k_drivers upstream MLP neurons in layer-1 via exact first-order attribution on D_cluster."""
    up_layer = layer - 1
    if up_layer < 0 or mode_pairs.shape[0] == 0:
        return np.arange(min(k_drivers, adapter.d_mlp), dtype=np.int64)

    w = adapter.extract_neuron_weights_fp32(layer, neuron, fold_pre_ln=True)
    assert w.w_g is not None and w.w_u is not None
    w_g = torch.as_tensor(w.w_g, dtype=torch.float32, device=device)
    w_u = torch.as_tensor(w.w_u, dtype=torch.float32, device=device)
    W_down_up = adapter._down_proj_module(up_layer).weight.detach().to(torch.float32)  # [d_model, d_mlp]

    b_docs = mode_pairs[:, 0]
    b_pos = mode_pairs[:, 1]
    b_ids = torch.as_tensor(input_ids[b_docs], dtype=torch.long, device=device)
    batch_idx = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
    pos_idx = torch.as_tensor(b_pos, dtype=torch.long, device=device)

    io = adapter.capture_mlp_io_fp32(
        b_ids,
        layers=[up_layer, layer],
        token_positions=(batch_idx, pos_idx),
        fold_pre_ln=True,
    )
    a_up = io[up_layer]["a"]    # [M, d_mlp] fp32
    h_l = io[layer]["h_in"]     # [M, d_model] fp32

    # Exact SwiGLU gradient da_j / dh_L at each mode token
    g = torch.matmul(h_l, w_g)
    u = torch.matmul(h_l, w_u)
    sig_g = torch.sigmoid(g)
    silu_g = g * sig_g
    dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
    # v_j[m] = sign * (dsilu_g * u * w_g + silu_g * w_u)  [M, d_model]
    v_j = float(sign) * (
        (dsilu_g * u).unsqueeze(1) * w_g.unsqueeze(0)
        + silu_g.unsqueeze(1) * w_u.unsqueeze(0)
    )
    # Projection onto upstream down_proj columns: [M, d_mlp]
    proj = torch.matmul(v_j, W_down_up)
    contrib = (a_up * proj).mean(dim=0)  # [d_mlp]
    topk = torch.topk(contrib, k=min(k_drivers, adapter.d_mlp)).indices
    return topk.cpu().numpy().astype(np.int64)


@torch.inference_mode()
def _ablate_upstream_and_measure_target_fp32(
    adapter: MLPAdapter,
    input_ids_batch: torch.Tensor,
    pos_idx: torch.Tensor,
    up_layer: int,
    tgt_layer: int,
    driver_indices: np.ndarray,
    tgt_neuron: int,
    rand_neuron: int,
    mode: str,
    mean_vals: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Ablate driver_indices in up_layer strictly at (b, pos_idx[b]) and return fp32 target activations."""
    device = input_ids_batch.device
    B = input_ids_batch.shape[0]
    b_idx = torch.arange(B, dtype=torch.long, device=device)
    d_idx = torch.as_tensor(driver_indices, dtype=torch.long, device=device)

    captured: Dict[str, torch.Tensor] = {}
    up_down = adapter._down_proj_module(up_layer)
    tgt_down = adapter._down_proj_module(tgt_layer)

    def _up_hook(_mod, args):
        a = args[0]
        a_mod = a.clone()
        if mode == "zero":
            repl = torch.zeros(d_idx.numel(), dtype=a_mod.dtype, device=a_mod.device)
        else:
            assert mean_vals is not None
            repl = torch.as_tensor(mean_vals, dtype=a_mod.dtype, device=a_mod.device)
        a_mod[b_idx.unsqueeze(1), pos_idx.unsqueeze(1), d_idx.unsqueeze(0)] = repl.unsqueeze(0)
        return (a_mod,) + args[1:]

    def _tgt_hook(_mod, args):
        a = args[0]
        captured["a_tgt"] = a[b_idx, pos_idx, tgt_neuron].to(torch.float32).detach().clone()
        captured["a_rand"] = a[b_idx, pos_idx, rand_neuron].to(torch.float32).detach().clone()

    h1 = up_down.register_forward_pre_hook(_up_hook)
    h2 = tgt_down.register_forward_pre_hook(_tgt_hook)
    try:
        adapter.model(input_ids=input_ids_batch)
    finally:
        h1.remove()
        h2.remove()

    return captured["a_tgt"].cpu().numpy(), captured["a_rand"].cpu().numpy()


@torch.inference_mode()
def _ablate_rotated_direction_fp32(
    adapter: MLPAdapter,
    input_ids_batch: torch.Tensor,
    pos_idx: torch.Tensor,
    layer: int,
    direction_vec: np.ndarray,
) -> torch.Tensor:
    """Directional ablation a <- a - (a . r) r strictly at marked tokens, returning fp32 logits."""
    device = input_ids_batch.device
    B = input_ids_batch.shape[0]
    b_idx = torch.arange(B, dtype=torch.long, device=device)
    r_vec = torch.as_tensor(direction_vec, dtype=torch.float32, device=device)
    r_vec = r_vec / (r_vec.norm() + 1e-12)
    down_mod = adapter._down_proj_module(layer)

    def _rot_hook(_mod, args):
        a = args[0]
        a_mod = a.clone()
        a_sel = a_mod[b_idx, pos_idx, :].to(torch.float32)  # [B, d_mlp]
        proj = torch.matmul(a_sel, r_vec).unsqueeze(1) * r_vec.unsqueeze(0)
        a_mod[b_idx, pos_idx, :] = (a_sel - proj).to(dtype=a_mod.dtype)
        return (a_mod,) + args[1:]

    h = down_mod.register_forward_pre_hook(_rot_hook)
    try:
        out = adapter.model(input_ids=input_ids_batch)
    finally:
        h.remove()
    logits = out.logits if hasattr(out, "logits") else out
    return logits.to(torch.float32)


@torch.inference_mode()
def run_tfinal_causal_ablations(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    layers: Sequence[int],
    poles: Sequence[NeuronPole],
    tfinal_ckpt: Dict[str, np.ndarray],
    exemplars: Dict[str, Any],
    rot_subspace: Dict[int, np.ndarray],
    n_ablate_poles: int,
    k_drivers: int,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    """Run exact fp32 marked-token causal ablations at t_final on stratified multi-mode poles.

    Evaluates:
      - Bidirectional driver sharing I_marked (0->1 and 1->0) in zero & mean modes
      - Random-neuron null I_null_rand_neuron
      - Immediate KL at t*, horizon [t*, t*+8] KL, and off-token null KL (< 0.01 gate)
      - Active-KL-mass tiers (0-20%, 20-50%, 50-80%, 80-100%) on active firing tokens only
      - Random-Rotation directional ablation KL for Basis-Privilege Ratio
      - Token embedding cosine & surface overlap for L1/L2/L3 lineage stratification
    """
    rng = np.random.default_rng(seed + 99)
    n_l = len(layers)
    n_n = len(poles) // (2 * n_l)
    layer_to_li = {int(l): li for li, l in enumerate(layers)}

    W_g = tfinal_ckpt["W_g"]
    W_u = tfinal_ckpt["W_u"]
    H_clu_u = tfinal_ckpt["H_clu_u"]
    H_eval_u = tfinal_ckpt["H_eval_u"]
    real_clu_uid = tfinal_ckpt["real_clu_uid"]
    real_eval_uid = tfinal_ckpt["real_eval_uid"]
    real_clu_pairs = exemplars["real_clu_pairs"]
    real_eval_pairs = exemplars["real_eval_pairs"]
    upstream_means = exemplars["upstream_means"]

    # Token embedding matrix (for L1/L2/L3 distributional similarity S_stat)
    emb_weight = adapter.model.get_input_embeddings().weight.detach().to(torch.float32).cpu().numpy()
    emb_norm = cosine_normalize(emb_weight)

    # Corpus token frequency table (for delta_log_freq in residual lineage regression)
    tok_vals, tok_counts = np.unique(input_ids, return_counts=True)
    tok_freq = {int(t): float(c) / float(input_ids.size) for t, c in zip(tok_vals.tolist(), tok_counts.tolist())}

    # 1. Fit Ward bipartition in orthogonalized h_perp space on D_cluster for all real poles,
    #    assign D_eval out-of-sample, and select stratified N=n_ablate_poles multi-mode poles
    #    balanced across layers AND both + and - SwiGLU signs!
    ward_cache: Dict[int, Dict[str, Any]] = {}
    candidates_by_stratum: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}

    for p_idx, pole in enumerate(poles):
        li = layer_to_li[pole.layer]
        ni = (p_idx // 2) % n_n
        W_basis = np.stack([W_g[li, ni], W_u[li, ni]], axis=0)  # [2, d_model]

        h_clu = H_clu_u[li, real_clu_uid[p_idx]]   # [k_clu, d_model]
        h_ev = H_eval_u[li, real_eval_uid[p_idx]]  # [k_eval, d_model]
        h_clu_perp = orthogonalize_residuals(h_clu, W_basis)
        h_ev_perp = orthogonalize_residuals(h_ev, W_basis)

        clu_labels, centroids = ward_cluster_fit(h_clu_perp, n_clusters=2, normalize=True)
        ev_labels = assign_nearest_centroid(h_ev_perp, centroids, normalize=True)

        n_c0 = int(np.sum(clu_labels == 0))
        n_c1 = int(np.sum(clu_labels == 1))
        n_e0 = int(np.sum(ev_labels == 0))
        n_e1 = int(np.sum(ev_labels == 1))
        # Multi-mode separation score: 1 - cos(c0, c1) weighted by balance
        sep = float(1.0 - np.dot(centroids[0], centroids[1])) if centroids.shape[0] == 2 else 0.0
        ward_cache[p_idx] = {
            "clu_labels": clu_labels,
            "ev_labels": ev_labels,
            "h_ev_perp": h_ev_perp,
            "sep": sep,
        }
        if min(n_c0, n_c1) >= 4 and min(n_e0, n_e1) >= 4:
            candidates_by_stratum.setdefault((pole.layer, pole.sign), []).append((sep, p_idx))

    per_stratum = max(1, n_ablate_poles // (n_l * 2))
    selected_poles: List[int] = []
    for l in layers:
        for s in (1, -1):
            cands = sorted(candidates_by_stratum.get((int(l), s), []), reverse=True)
            selected_poles.extend([p_idx for _, p_idx in cands[:per_stratum]])

    # If any stratum was short, top up from remaining multi-mode poles
    if len(selected_poles) < n_ablate_poles:
        chosen_set = set(selected_poles)
        rest = [
            (sep, p_idx)
            for lst in candidates_by_stratum.values()
            for sep, p_idx in lst
            if p_idx not in chosen_set
        ]
        rest.sort(reverse=True)
        for _, p_idx in rest[: n_ablate_poles - len(selected_poles)]:
            selected_poles.append(p_idx)

    # 2. Run exact fp32 marked-token ablations on selected_poles
    pole_records: List[Dict[str, Any]] = []
    tier_stats_accum: Dict[str, Dict[str, List[float]]] = {
        t: {"i_marked": [], "kl": [], "coherence": []}
        for t in ("0-20%", "20-50%", "50-80%", "80-100%")
    }

    max_eval_per_mode = 16  # fast & well-powered per mode on D_eval
    eps = 1e-8

    for p_idx in selected_poles:
        pole = poles[p_idx]
        w_info = ward_cache[p_idx]
        clu_labels = w_info["clu_labels"]
        ev_labels = w_info["ev_labels"]
        h_ev_perp = w_info["h_ev_perp"]

        clu_pairs_p = real_clu_pairs[p_idx]  # [k_clu, 2]
        ev_pairs_p = real_eval_pairs[p_idx]  # [k_eval, 2]

        # Upstream drivers from D_cluster for mode 0 and mode 1
        drv_0 = _find_upstream_drivers_for_mode(
            adapter, input_ids, pole.layer, pole.neuron, pole.sign,
            clu_pairs_p[clu_labels == 0][:max_eval_per_mode], k_drivers, device
        )
        drv_1 = _find_upstream_drivers_for_mode(
            adapter, input_ids, pole.layer, pole.neuron, pole.sign,
            clu_pairs_p[clu_labels == 1][:max_eval_per_mode], k_drivers, device
        )

        # Pick a random control neuron j' != j in the same layer
        rand_neuron = int(rng.integers(0, adapter.d_mlp))
        while rand_neuron == pole.neuron:
            rand_neuron = int(rng.integers(0, adapter.d_mlp))

        # Lineage features between mode 0 and mode 1 on D_eval
        m0_idx = np.nonzero(ev_labels == 0)[0][:max_eval_per_mode]
        m1_idx = np.nonzero(ev_labels == 1)[0][:max_eval_per_mode]
        m0_pairs = ev_pairs_p[m0_idx]
        m1_pairs = ev_pairs_p[m1_idx]
        toks_0 = [int(input_ids[d, p]) for d, p in m0_pairs.tolist()]
        toks_1 = [int(input_ids[d, p]) for d, p in m1_pairs.tolist()]
        overlap_frac = len(set(toks_0) & set(toks_1)) / max(1, len(set(toks_0) | set(toks_1)))
        c_emb0 = emb_norm[toks_0].mean(axis=0)
        c_emb1 = emb_norm[toks_1].mean(axis=0)
        s_stat = float(
            np.dot(c_emb0, c_emb1) / (np.linalg.norm(c_emb0) * np.linalg.norm(c_emb1) + 1e-12)
        )
        if overlap_frac > 0.05:
            lineage_tier = "L1"
        elif s_stat >= 0.25:
            lineage_tier = "L2"
        else:
            lineage_tier = "L3"

        logf_0 = float(np.mean([math.log(tok_freq.get(t, 1e-9) + 1e-9) for t in toks_0]))
        logf_1 = float(np.mean([math.log(tok_freq.get(t, 1e-9) + 1e-9) for t in toks_1]))
        delta_log_freq = abs(logf_0 - logf_1)

        # Evaluate both directions (0 -> 1 and 1 -> 0) + direct neuron KL & off-token null
        dir_results: Dict[str, Dict[str, Any]] = {}
        all_active_kl: List[float] = []
        all_active_imarked: List[float] = []
        all_active_hperp: List[np.ndarray] = []

        for src_m, tgt_m, drv_src, tgt_idx_arr, tgt_pairs in (
            (0, 1, drv_0, m1_idx, m1_pairs),
            (1, 0, drv_1, m0_idx, m0_pairs),
        ):
            b_ids = torch.as_tensor(input_ids[tgt_pairs[:, 0]], dtype=torch.long, device=device)
            pos_t = torch.as_tensor(tgt_pairs[:, 1], dtype=torch.long, device=device)
            B, T_seq = b_ids.shape
            b_arange = torch.arange(B, dtype=torch.long, device=device)

            # Clean forward pass (fp32 logits + clean target activations)
            clean_io = adapter.capture_mlp_io_fp32(b_ids, layers=[pole.layer], fold_pre_ln=True)
            a_clean_all = clean_io[pole.layer]["a"]  # [B, T, d_mlp] fp32
            a_clean_tgt = (float(pole.sign) * a_clean_all[b_arange, pos_t, pole.neuron]).cpu().numpy()
            a_clean_rand = a_clean_all[b_arange, pos_t, rand_neuron].cpu().numpy()
            rand_sign = 1.0 if float(np.mean(a_clean_rand)) >= 0.0 else -1.0
            a_clean_rand_s = rand_sign * a_clean_rand

            clean_out = adapter.model(input_ids=b_ids)
            logits_clean = (clean_out.logits if hasattr(clean_out, "logits") else clean_out).to(torch.float32)

            # Direct marked-token neuron ablation (zero) -> immediate KL & [t*, t*+8] KL
            logits_abl = adapter.ablate_marked_tokens_fp32(
                b_ids,
                layer=pole.layer,
                neuron_indices=[pole.neuron],
                token_positions=(b_arange, pos_t),
                mode="zero",
            )
            kl_all = _kl_div_from_logits_fp32(logits_clean, logits_abl)  # [B, T]
            kl_imm_vec = kl_all[b_arange, pos_t].cpu().numpy()
            kl_hor_list = []
            for bi in range(B):
                p0 = int(pos_t[bi].item())
                p1 = min(T_seq, p0 + 8)
                kl_hor_list.append(float(kl_all[bi, p0:p1].mean().item()))
            kl_hor_mean = float(np.mean(kl_hor_list))

            # Off-token null gate: ablate neuron at least-active non-firing position t_rand != t*
            abs_a_neuron = a_clean_all[:, :, pole.neuron].abs()  # [B, T]
            abs_a_neuron[b_arange, pos_t] = float("inf")
            abs_a_neuron[:, 0] = float("inf")
            pos_off = abs_a_neuron.argmin(dim=1)  # [B]
            logits_off = adapter.ablate_marked_tokens_fp32(
                b_ids,
                layer=pole.layer,
                neuron_indices=[pole.neuron],
                token_positions=(b_arange, pos_off),
                mode="zero",
            )
            kl_off_all = _kl_div_from_logits_fp32(logits_clean, logits_off)
            kl_off_null = float(kl_off_all[b_arange, pos_off].mean().item())

            # Upstream driver ablation (zero & mean) -> I_marked & I_null_rand_neuron
            up_layer = pole.layer - 1
            a_abl_zero, a_rand_zero = _ablate_upstream_and_measure_target_fp32(
                adapter, b_ids, pos_t, up_layer, pole.layer, drv_src,
                pole.neuron, rand_neuron, mode="zero", mean_vals=None
            )
            a_abl_mean, _ = _ablate_upstream_and_measure_target_fp32(
                adapter, b_ids, pos_t, up_layer, pole.layer, drv_src,
                pole.neuron, rand_neuron, mode="mean",
                mean_vals=upstream_means[up_layer][drv_src],
            )

            a_z_s = float(pole.sign) * a_abl_zero
            a_m_s = float(pole.sign) * a_abl_mean
            a_rz_s = rand_sign * a_rand_zero

            denom_tgt = float(np.mean(a_clean_tgt))
            denom_rand = float(np.mean(a_clean_rand_s))
            i_marked_zero = float(1.0 - float(np.mean(a_z_s)) / (denom_tgt + (eps if denom_tgt >= 0 else -eps)))
            i_marked_mean = float(1.0 - float(np.mean(a_m_s)) / (denom_tgt + (eps if denom_tgt >= 0 else -eps)))
            i_null_rand = float(1.0 - float(np.mean(a_rz_s)) / (denom_rand + (eps if denom_rand >= 0 else -eps)))

            # Per-token active firing values for Active-KL-Mass Tiering (NEVER over dead zeros!)
            active_tok_mask = a_clean_tgt > 0.0
            for k_i in range(B):
                if active_tok_mask[k_i]:
                    tok_im = float(1.0 - a_z_s[k_i] / (a_clean_tgt[k_i] + eps))
                    all_active_kl.append(float(kl_imm_vec[k_i]))
                    all_active_imarked.append(tok_im)
                    all_active_hperp.append(h_ev_perp[tgt_idx_arr[k_i]])

            dir_results[f"{src_m}->{tgt_m}"] = {
                "i_marked_zero": i_marked_zero,
                "i_marked_mean": i_marked_mean,
                "i_null_rand_neuron": i_null_rand,
                "i_null_off_token_kl": kl_off_null,
                "kl_immediate": float(np.mean(kl_imm_vec)),
                "kl_horizon_8": kl_hor_mean,
            }

        # Active-KL-mass tiering for this pole (strictly over active firing tokens!)
        if len(all_active_kl) >= 4:
            kl_arr = np.asarray(all_active_kl, dtype=np.float64)
            im_arr = np.asarray(all_active_imarked, dtype=np.float64)
            hp_arr = cosine_normalize(np.stack(all_active_hperp, axis=0))
            tiers = partition_active_kl_tiers(kl_arr, np.ones(kl_arr.size, dtype=bool))
            for t_name, t_idx in tiers.items():
                if t_idx.size > 0:
                    tier_stats_accum[t_name]["i_marked"].append(float(np.mean(im_arr[t_idx])))
                    tier_stats_accum[t_name]["kl"].append(float(np.mean(kl_arr[t_idx])))
                    if t_idx.size >= 2:
                        sub_hp = hp_arr[t_idx]
                        sim = sub_hp @ sub_hp.T
                        iu = np.triu_indices(t_idx.size, k=1)
                        tier_stats_accum[t_name]["coherence"].append(float(np.mean(sim[iu])))

        pole_records.append({
            "pole_idx": int(p_idx),
            "pole": pole.label,
            "layer": int(pole.layer),
            "neuron": int(pole.neuron),
            "sign": int(pole.sign),
            "lineage_tier": lineage_tier,
            "s_stat": s_stat,
            "overlap_frac": float(overlap_frac),
            "delta_log_freq": float(delta_log_freq),
            "doc_id_anchor": int(ev_pairs_p[0, 0]),
            "dir_0_to_1": dir_results["0->1"],
            "dir_1_to_0": dir_results["1->0"],
        })

    # 3. Random-Rotation directional ablation KL (for Basis-Privilege Ratio on causal KL)
    rot_eval_pairs = exemplars["rot_eval_pairs"]
    n_r = rot_subspace[int(layers[0])].shape[0]
    n_rot_ablate_per_layer = min(4, n_r)
    rot_kl_vals: List[float] = []
    for li, l in enumerate(layers):
        for ri in range(n_rot_ablate_per_layer):
            pr = li * n_r + ri
            pairs = rot_eval_pairs[pr][:8]
            b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
            pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
            b_arange = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
            clean_out = adapter.model(input_ids=b_ids)
            logits_clean = (clean_out.logits if hasattr(clean_out, "logits") else clean_out).to(torch.float32)
            logits_rot = _ablate_rotated_direction_fp32(
                adapter, b_ids, pos_t, int(l), rot_subspace[int(l)][ri]
            )
            kl_rot = _kl_div_from_logits_fp32(logits_clean, logits_rot)
            rot_kl_vals.append(float(kl_rot[b_arange, pos_t].mean().item()))

    tier_summary = {}
    for t_name, d in tier_stats_accum.items():
        tier_summary[t_name] = {
            "n_poles": len(d["i_marked"]),
            "mean_i_marked": float(np.mean(d["i_marked"])) if d["i_marked"] else 0.0,
            "mean_kl": float(np.mean(d["kl"])) if d["kl"] else 0.0,
            "mean_coherence": float(np.mean(d["coherence"])) if d["coherence"] else 0.0,
        }

    return {
        "pole_records": pole_records,
        "tier_summary": tier_summary,
        "rot_kl_immediate_mean": float(np.mean(rot_kl_vals)) if rot_kl_vals else 0.0,
        "rot_kl_immediate_vals": rot_kl_vals,
    }


# ---------------------------------------------------------------------------
# Offline analysis across all T checkpoints: Exp 3B Ward + Exp 2 Shapley
# ---------------------------------------------------------------------------

def _eval_ward_birth_population(
    a_clu_all: np.ndarray,
    a_eval_all: np.ndarray,
    h_clu_u: Optional[np.ndarray],
    clu_uid: Optional[np.ndarray],
    h_eval_u: Optional[np.ndarray],
    eval_uid: Optional[np.ndarray],
    W_g: Optional[np.ndarray],
    W_u: Optional[np.ndarray],
    eval_tok_ids: np.ndarray,
    n_layers: int,
    n_per_layer: int,
    is_real: bool,
    n_twin_draws: int,
    seed: int,
) -> Dict[str, Any]:
    """Run clusterer-free Ward geometry + structured twins on D_cluster -> D_eval.

    For real poles: fits Ward in orthogonalized h_perp space on D_cluster and
    assigns D_eval out-of-sample.
    For rotated virtual poles: fits Ward in h_in space on D_cluster (or trajectory
    space if h_eval_u is absent) and assigns D_eval out-of-sample.
    """
    T, n_poles, k_eval = a_eval_all.shape
    sup_f_valid = T >= 5

    b_scores: List[float] = []
    b_non_ties: List[bool] = []
    f_real_raw: List[float] = []
    f_rand_raw: List[float] = []
    f_dt_raw: List[float] = []
    delta_rand_raw: List[float] = []
    delta_dt_raw: List[float] = []
    delta_rand_log: List[float] = []
    delta_dt_log: List[float] = []
    p_vals_dt: List[float] = []
    coherence_vals: List[float] = []
    mode_births: List[Tuple[int, int]] = []
    ev_labels_all: List[np.ndarray] = []

    for p_idx in range(n_poles):
        li = (p_idx // (2 * n_per_layer)) if is_real else (p_idx // n_per_layer)
        ni = ((p_idx // 2) % n_per_layer) if is_real else (p_idx % n_per_layer)

        # Build feature matrix for Ward bipartition
        if is_real and h_clu_u is not None and clu_uid is not None and h_eval_u is not None and eval_uid is not None:
            assert W_g is not None and W_u is not None
            W_basis = np.stack([W_g[li, ni], W_u[li, ni]], axis=0)
            X_clu = orthogonalize_residuals(h_clu_u[li, clu_uid[p_idx]], W_basis)
            X_ev = orthogonalize_residuals(h_eval_u[li, eval_uid[p_idx]], W_basis)
        elif h_clu_u is not None and clu_uid is not None and h_eval_u is not None and eval_uid is not None:
            X_clu = h_clu_u[li, clu_uid[p_idx]]
            X_ev = h_eval_u[li, eval_uid[p_idx]]
        else:
            # Trajectory-space fallback (for rotated poles when h_eval_u only stores real poles)
            X_clu = a_clu_all[:, p_idx, :].T  # [k_clu, T]
            X_ev = a_eval_all[:, p_idx, :].T  # [k_eval, T]

        clu_labels, centroids = ward_cluster_fit(X_clu, n_clusters=2, normalize=True)
        ev_labels = assign_nearest_centroid(X_ev, centroids, normalize=True)
        ev_labels_all.append(ev_labels)

        g0 = np.nonzero(ev_labels == 0)[0]
        g1 = np.nonzero(ev_labels == 1)[0]
        if g0.size < 2 or g1.size < 2:
            mode_births.append((-1, -1))
            continue

        # Coherence within modes on D_eval
        X_ev_n = cosine_normalize(X_ev)
        coh_parts = []
        for g in (g0, g1):
            sub = X_ev_n[g]
            sim = sub @ sub.T
            iu = np.triu_indices(g.size, k=1)
            coh_parts.append(float(np.mean(sim[iu])))
        coherence_vals.append(float(np.mean(coh_parts)))

        y_clu = a_clu_all[:, p_idx, :]   # [T, k_clu]
        y_ev = a_eval_all[:, p_idx, :]   # [T, k_eval]

        c0 = np.nonzero(clu_labels == 0)[0]
        c1 = np.nonzero(clu_labels == 1)[0]
        m0_clu = np.median(y_clu[:, c0], axis=1)
        m1_clu = np.median(y_clu[:, c1], axis=1)
        m0_ev = np.median(y_ev[:, g0], axis=1)
        m1_ev = np.median(y_ev[:, g1], axis=1)

        if sup_f_valid:
            _, tb0 = sup_f_hinge_break(m0_clu)
            _, tb1 = sup_f_hinge_break(m1_clu)
            mode_births.append((int(tb0), int(tb1)))

            # Birth-order statistic b_real (main = higher t_final median)
            if float(m0_ev[-1]) >= float(m1_ev[-1]):
                tb_main, tb_other = tb0, tb1
            else:
                tb_main, tb_other = tb1, tb0
            if tb_main >= 2 and tb_other >= 2:
                if tb_main < tb_other:
                    b_scores.append(1.0); b_non_ties.append(True)
                elif tb_main > tb_other:
                    b_scores.append(0.0); b_non_ties.append(True)
                else:
                    b_scores.append(0.5); b_non_ties.append(False)

            # Out-of-sample hinge-break F at frozen D_cluster t_b
            f0 = evaluate_hinge_break_at(m0_ev, tb0) if tb0 >= 2 else 0.0
            f1 = evaluate_hinge_break_at(m1_ev, tb1) if tb1 >= 2 else 0.0
            f_real = 0.5 * (f0 + f1)
            log_f_real = 0.5 * (math.log1p(max(0.0, f0)) + math.log1p(max(0.0, f1)))

            sizes = [int(g0.size), int(g1.size)]
            r_twins = sample_random_twins(k_eval, sizes, n_draws=n_twin_draws, seed=seed + p_idx)
            dt_twins = sample_distinct_token_twins(
                eval_tok_ids[p_idx].tolist(), sizes, n_draws=n_twin_draws, seed=seed + 50_000 + p_idx
            )

            f_r_draws, log_r_draws = [], []
            for tg in r_twins:
                tr0 = evaluate_hinge_break_at(np.median(y_ev[:, tg[0]], axis=1), tb0) if tb0 >= 2 else 0.0
                tr1 = evaluate_hinge_break_at(np.median(y_ev[:, tg[1]], axis=1), tb1) if tb1 >= 2 else 0.0
                f_r_draws.append(0.5 * (tr0 + tr1))
                log_r_draws.append(0.5 * (math.log1p(max(0.0, tr0)) + math.log1p(max(0.0, tr1))))

            f_dt_draws, log_dt_draws = [], []
            for tg in dt_twins:
                td0 = evaluate_hinge_break_at(np.median(y_ev[:, tg[0]], axis=1), tb0) if tb0 >= 2 else 0.0
                td1 = evaluate_hinge_break_at(np.median(y_ev[:, tg[1]], axis=1), tb1) if tb1 >= 2 else 0.0
                f_dt_draws.append(0.5 * (td0 + td1))
                log_dt_draws.append(0.5 * (math.log1p(max(0.0, td0)) + math.log1p(max(0.0, td1))))

            f_r_m = float(np.mean(f_r_draws))
            f_dt_m = float(np.mean(f_dt_draws))
            log_r_m = float(np.mean(log_r_draws))
            log_dt_m = float(np.mean(log_dt_draws))

            f_real_raw.append(f_real)
            f_rand_raw.append(f_r_m)
            f_dt_raw.append(f_dt_m)
            delta_rand_raw.append(f_real - f_r_m)
            delta_dt_raw.append(f_real - f_dt_m)
            delta_rand_log.append(log_f_real - log_r_m)
            delta_dt_log.append(log_f_real - log_dt_m)
            # Empirical one-sided p-value against distinct-token twins
            p_emp = float((1 + sum(1 for x in log_dt_draws if x >= log_f_real)) / (len(log_dt_draws) + 1))
            p_vals_dt.append(p_emp)
        else:
            # Smoke mode (T < 5): simple endpoint jump fallback
            mode_births.append((T - 1, T - 1))
            j_real = float(0.5 * ((m0_ev[-1] - m0_ev[0]) + (m1_ev[-1] - m1_ev[0])))
            f_real_raw.append(j_real)
            f_rand_raw.append(j_real)
            f_dt_raw.append(j_real)
            delta_rand_raw.append(0.0)
            delta_dt_raw.append(0.0)
            delta_rand_log.append(0.0)
            delta_dt_log.append(0.0)
            p_vals_dt.append(1.0)

    n_fdr_sig = int(np.sum(bh_fdr(p_vals_dt, q=0.01))) if p_vals_dt else 0
    return {
        "sup_f_valid": sup_f_valid,
        "b_scores": b_scores,
        "b_real": float(np.mean(b_scores)) if b_scores else 0.5,
        "b_non_tie_frac": float(np.mean(b_non_ties)) if b_non_ties else 0.0,
        "f_real_raw": f_real_raw,
        "f_rand_raw": f_rand_raw,
        "f_dt_raw": f_dt_raw,
        "delta_rand_raw": delta_rand_raw,
        "delta_dt_raw": delta_dt_raw,
        "delta_rand_log": delta_rand_log,
        "delta_dt_log": delta_dt_log,
        "p_vals_dt": p_vals_dt,
        "n_fdr_sig": n_fdr_sig,
        "coherence_vals": coherence_vals,
        "mean_coherence": float(np.mean(coherence_vals)) if coherence_vals else 0.0,
        "mode_births": mode_births,
        "ev_labels_all": ev_labels_all,
    }


def run_exp2_shapley_and_grafting(
    ckpts: List[Dict[str, np.ndarray]],
    poles: Sequence[NeuronPole],
    layers: Sequence[int],
    mode_births: List[Tuple[int, int]],
    delta_dt_log: List[float],
    eval_doc_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Run Exp 2 exact SwiGLU Shapley + 4-way bilinear + fp64 Procrustes grafting on D_eval."""
    T = len(ckpts)
    n_l = len(layers)
    n_n = len(poles) // (2 * n_l)
    layer_to_li = {int(l): li for li, l in enumerate(layers)}
    t_early = 1 if T > 2 else 0
    t_final = T - 1

    # Cache fp64 Procrustes Q* per (li, t1, t2)
    q_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_Q(li: int, t1: int, t2: int) -> np.ndarray:
        key = (li, t1, t2)
        if key not in q_cache:
            q_cache[key] = fit_procrustes_fp64(ckpts[t1]["H_cal"][li], ckpts[t2]["H_cal"][li])
        return q_cache[key]

    def _eval_pole_pair(p_idx: int, pole: NeuronPole, t1: int, t2: int) -> Dict[str, float]:
        li = layer_to_li[pole.layer]
        ni = (p_idx // 2) % n_n
        s = float(pole.sign)

        W1 = MLPWeightsFP32(arch="swiglu", w_g=ckpts[t1]["W_g"][li, ni], w_u=ckpts[t1]["W_u"][li, ni])
        W2 = MLPWeightsFP32(arch="swiglu", w_g=ckpts[t2]["W_g"][li, ni], w_u=ckpts[t2]["W_u"][li, ni])

        ev_uid = ckpts[t1]["real_eval_uid"][p_idx]
        bg_uid = ckpts[t1]["bg_uid"]
        h1_ev = ckpts[t1]["H_eval_u"][li, ev_uid]
        h2_ev = ckpts[t2]["H_eval_u"][li, ev_uid]
        h1_bg = ckpts[t1]["H_eval_u"][li, bg_uid]
        h2_bg = ckpts[t2]["H_eval_u"][li, bg_uid]

        # Raw Shapley
        dec_raw = shapley_decompose_fp32(W1, h1_ev, W2, h2_ev)

        # Procrustes-aligned Shapley
        Q = _get_Q(li, t1, t2)
        W2_al = apply_procrustes_to_weights(W2, Q)
        h2_ev_al = apply_procrustes_to_states(h2_ev, Q)
        h2_bg_al = apply_procrustes_to_states(h2_bg, Q)
        dec_proc = shapley_decompose_fp32(W1, h1_ev, W2_al, h2_ev_al)

        # Cross-checkpoint grafting AUROC (mode vs background on D_eval)
        mask = np.concatenate([
            np.ones(h1_ev.shape[0], dtype=bool),
            np.zeros(h1_bg.shape[0], dtype=bool),
        ])
        h1_all = np.concatenate([h1_ev, h1_bg], axis=0)
        h2_all = np.concatenate([h2_ev, h2_bg], axis=0)
        h2_all_al = np.concatenate([h2_ev_al, h2_bg_al], axis=0)

        g_12_raw = cross_checkpoint_grafting_auroc(W1, h2_all, mask, pole_sign=pole.sign)
        g_21_raw = cross_checkpoint_grafting_auroc(W2, h1_all, mask, pole_sign=pole.sign)
        g_12_proc = cross_checkpoint_grafting_auroc(W1, h2_all_al, mask, pole_sign=pole.sign)
        g_21_proc = cross_checkpoint_grafting_auroc(W2_al, h1_all, mask, pole_sign=pole.sign)
        g_22 = cross_checkpoint_grafting_auroc(W2, h2_all, mask, pole_sign=pole.sign)

        assert dec_proc.delta_wt_g is not None and dec_proc.delta_wt_u is not None
        assert dec_proc.delta_up_g is not None and dec_proc.delta_up_u is not None
        assert dec_proc.delta_cos is not None and dec_proc.delta_scale is not None

        return {
            "delta_a": float(np.mean(s * dec_raw.delta_a)),
            "raw_delta_weight": float(np.mean(s * dec_raw.delta_weight)),
            "raw_delta_upstream": float(np.mean(s * dec_raw.delta_upstream)),
            "raw_interaction": float(np.mean(s * dec_raw.interaction)),
            "raw_closure_err": float(dec_raw.closure_err),
            "raw_r_frozen": float(np.median(dec_raw.r_frozen)),
            "proc_delta_weight": float(np.mean(s * dec_proc.delta_weight)),
            "proc_delta_upstream": float(np.mean(s * dec_proc.delta_upstream)),
            "proc_interaction": float(np.mean(s * dec_proc.interaction)),
            "proc_closure_err": float(dec_proc.closure_err),
            "proc_r_frozen": float(np.median(dec_proc.r_frozen)),
            "proc_delta_wt_g": float(np.mean(s * dec_proc.delta_wt_g)),
            "proc_delta_wt_u": float(np.mean(s * dec_proc.delta_wt_u)),
            "proc_delta_up_g": float(np.mean(s * dec_proc.delta_up_g)),
            "proc_delta_up_u": float(np.mean(s * dec_proc.delta_up_u)),
            "proc_delta_cos": float(np.mean(s * dec_proc.delta_cos)),
            "proc_delta_scale": float(np.mean(s * dec_proc.delta_scale)),
            "graft_12_raw": float(g_12_raw),
            "graft_21_raw": float(g_21_raw),
            "graft_12_proc": float(g_12_proc),
            "graft_21_proc": float(g_21_proc),
            "graft_22": float(g_22),
        }

    # 1. Global transition (t_early -> t_final) for all poles
    global_rows: List[Dict[str, float]] = []
    for p_idx, pole in enumerate(poles):
        global_rows.append(_eval_pole_pair(p_idx, pole, t_early, t_final))

    # 2. Birth-step transition (t_birth - 1 -> t_birth) minus matched-layer non-birth controls
    # Classify non-birth controls as poles with delta_dt_log <= median(delta_dt_log) in each layer
    birth_excess_wt: List[float] = []
    birth_excess_up: List[float] = []
    birth_excess_wt_g: List[float] = []
    birth_excess_wt_u: List[float] = []
    birth_excess_graft_diff: List[float] = []
    birth_n_ids: List[int] = []
    birth_d_ids: List[int] = []

    ctrl_by_layer: Dict[int, List[int]] = {int(l): [] for l in layers}
    birth_by_layer: Dict[int, List[Tuple[int, int]]] = {int(l): [] for l in layers}
    med_dt = float(np.median(delta_dt_log)) if delta_dt_log else 0.0

    for p_idx, pole in enumerate(poles):
        tb0, tb1 = mode_births[p_idx] if p_idx < len(mode_births) else (-1, -1)
        valid_tbs = [tb for tb in (tb0, tb1) if 1 <= tb < T]
        dt_val = delta_dt_log[p_idx] if p_idx < len(delta_dt_log) else 0.0
        if valid_tbs and dt_val > med_dt:
            birth_by_layer[pole.layer].append((p_idx, int(max(valid_tbs))))
        else:
            ctrl_by_layer[pole.layer].append(p_idx)

    # Cache control evaluations at (layer, t_b)
    ctrl_cache: Dict[Tuple[int, int], Dict[str, float]] = {}
    for l in layers:
        ctrls = ctrl_by_layer[int(l)]
        if not ctrls:
            continue
        for p_idx, tb in birth_by_layer[int(l)]:
            pole = poles[p_idx]
            b_res = _eval_pole_pair(p_idx, pole, tb - 1, tb)
            ckey = (int(l), tb)
            if ckey not in ctrl_cache:
                c_evals = [_eval_pole_pair(ci, poles[ci], tb - 1, tb) for ci in ctrls[:12]]
                ctrl_cache[ckey] = {
                    k: float(np.mean([r[k] for r in c_evals])) for k in c_evals[0]
                }
            c_res = ctrl_cache[ckey]
            birth_excess_wt.append(b_res["proc_delta_weight"] - c_res["proc_delta_weight"])
            birth_excess_up.append(b_res["proc_delta_upstream"] - c_res["proc_delta_upstream"])
            birth_excess_wt_g.append(b_res["proc_delta_wt_g"] - c_res["proc_delta_wt_g"])
            birth_excess_wt_u.append(b_res["proc_delta_wt_u"] - c_res["proc_delta_wt_u"])
            birth_excess_graft_diff.append(
                (b_res["graft_12_proc"] - b_res["graft_21_proc"])
                - (c_res["graft_12_proc"] - c_res["graft_21_proc"])
            )
            birth_n_ids.append(p_idx)
            birth_d_ids.append(int(eval_doc_ids[p_idx, 0]))

    # Aggregate global metrics + hierarchical bootstrap CIs
    def _mean(key: str) -> float:
        return float(np.mean([r[key] for r in global_rows]))

    max_closure_err = float(
        max(max(r["raw_closure_err"], r["proc_closure_err"]) for r in global_rows)
    )
    n_ids_all = list(range(len(poles)))
    d_ids_all = [int(eval_doc_ids[i, 0]) for i in range(len(poles))]

    ci_proc_wt = hierarchical_bootstrap_ci(
        [r["proc_delta_weight"] for r in global_rows], n_ids_all, d_ids_all, n_boot=n_boot, seed=seed + 1
    )
    ci_proc_up = hierarchical_bootstrap_ci(
        [r["proc_delta_upstream"] for r in global_rows], n_ids_all, d_ids_all, n_boot=n_boot, seed=seed + 2
    )
    ci_graft_diff = hierarchical_bootstrap_ci(
        [r["graft_12_proc"] - r["graft_21_proc"] for r in global_rows], n_ids_all, d_ids_all, n_boot=n_boot, seed=seed + 3
    )

    return {
        "t_early": int(t_early),
        "t_final": int(t_final),
        "max_closure_err": max_closure_err,
        "global_means": {
            "delta_a": _mean("delta_a"),
            "raw_delta_weight": _mean("raw_delta_weight"),
            "raw_delta_upstream": _mean("raw_delta_upstream"),
            "raw_interaction": _mean("raw_interaction"),
            "raw_r_frozen": _mean("raw_r_frozen"),
            "proc_delta_weight": _mean("proc_delta_weight"),
            "proc_delta_upstream": _mean("proc_delta_upstream"),
            "proc_interaction": _mean("proc_interaction"),
            "proc_r_frozen": _mean("proc_r_frozen"),
            "proc_delta_wt_g": _mean("proc_delta_wt_g"),
            "proc_delta_wt_u": _mean("proc_delta_wt_u"),
            "proc_delta_up_g": _mean("proc_delta_up_g"),
            "proc_delta_up_u": _mean("proc_delta_up_u"),
            "proc_delta_cos": _mean("proc_delta_cos"),
            "proc_delta_scale": _mean("proc_delta_scale"),
            "graft_12_raw": _mean("graft_12_raw"),
            "graft_21_raw": _mean("graft_21_raw"),
            "graft_12_proc": _mean("graft_12_proc"),
            "graft_21_proc": _mean("graft_21_proc"),
            "graft_22": _mean("graft_22"),
        },
        "birth_minus_ctrl": {
            "n_birth_poles": len(birth_excess_wt),
            "proc_delta_weight_excess": float(np.mean(birth_excess_wt)) if birth_excess_wt else 0.0,
            "proc_delta_upstream_excess": float(np.mean(birth_excess_up)) if birth_excess_up else 0.0,
            "proc_delta_wt_g_excess": float(np.mean(birth_excess_wt_g)) if birth_excess_wt_g else 0.0,
            "proc_delta_wt_u_excess": float(np.mean(birth_excess_wt_u)) if birth_excess_wt_u else 0.0,
            "graft_diff_excess": float(np.mean(birth_excess_graft_diff)) if birth_excess_graft_diff else 0.0,
        },
        "cis": {
            "exp2_proc_delta_weight": ci_proc_wt,
            "exp2_proc_delta_upstream": ci_proc_up,
            "exp2_graft_12_minus_21_proc": ci_graft_diff,
        },
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_exp2_3b_olmo3_sweep(args: argparse.Namespace) -> StageSummary:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache_olmo3"
    cache_dir.mkdir(parents=True, exist_ok=True)

    layers = [int(x) for x in args.layers.split(",")]
    if args.revisions:
        revisions = [r.strip() for r in args.revisions.split(",") if r.strip()]
    else:
        revisions = list(SMOKE_OLMO3_REVISIONS if args.smoke else DEFAULT_OLMO3_REVISIONS)

    n_neurons_per_layer = 2 if args.smoke else args.neurons_per_layer
    n_rot_per_layer = 2 if args.smoke else args.rot_per_layer
    n_docs = 60 if args.smoke else args.n_docs
    seq_len = 128 if args.smoke else args.seq_len
    k_cluster = 16 if args.smoke else args.k_cluster
    k_eval = 16 if args.smoke else args.k_eval
    n_ablate = 6 if args.smoke else args.n_ablate
    n_twin_draws = 20 if args.smoke else args.n_twin_draws
    n_boot = 100 if args.smoke else args.n_boot

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Sample fresh confirmatory poles (disjoint from exploratory S.json)
    excluded = load_excluded_neurons(Path(args.exclude_json) if args.exclude_json else None)
    poles, layer_neurons = sample_confirmatory_poles(
        layers=layers,
        n_neurons_per_layer=n_neurons_per_layer,
        d_mlp=OLMO3_D_MLP,
        excluded=excluded,
        seed=args.seed,
    )

    # 2. Load or build Random-Rotation MLP Basis Control subspaces
    rot_subspace = load_or_build_rotation_subspace(
        cache_path=cache_dir / "rotation_basis.npz",
        layers=layers,
        n_rot_per_layer=n_rot_per_layer,
        d_mlp=OLMO3_D_MLP,
    )

    # 3. Load tokenizer & build/reload 3-way document-disjoint corpus
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revisions[-1])
    corpus = load_or_build_corpus(
        cache_path=cache_dir / f"corpus_n{n_docs}_L{seq_len}_s{args.seed}.npz",
        tokenizer=tokenizer,
        n_docs=n_docs,
        seq_len=seq_len,
        dataset_name=args.dataset,
        seed=args.seed,
    )
    input_ids = corpus["input_ids"]

    # 4. Single-pass sequential extraction: t_final FIRST so exemplars & causal ablations
    #    run in one shot without ever downloading t_final twice!
    tfinal_rev = revisions[-1]
    exemplar_cache = cache_dir / "exemplar_index.npz"
    causal_cache = cache_dir / "tfinal_causal_ablation.json"
    tfinal_ckpt_path = cache_dir / f"ckpt_{_safe_rev_name(tfinal_rev)}.npz"

    gate0_errors: Dict[str, float] = {}

    need_tfinal_model = (
        not args.resume
        or not exemplar_cache.is_file()
        or not tfinal_ckpt_path.is_file()
        or not causal_cache.is_file()
    )

    if need_tfinal_model:
        print(f"[Stage 2] Loading t_final checkpoint {tfinal_rev} ...")
        model = _load_model_bf16(args.model_id, tfinal_rev, device)
        adapter = MLPAdapter.from_model(model)

        # Gate-0 parity check
        sample_ids = torch.as_tensor(input_ids[:2, :32], dtype=torch.long, device=device)
        g0 = adapter.gate0_parity_check(sample_ids, layers=layers, fold_pre_ln=True, tol=1e-2)
        gate0_errors[tfinal_rev] = float(g0["max_rel_err"])
        print(f"[Gate-0] {tfinal_rev}: max_rel_err={g0['max_rel_err']:.6e}")

        # Discover t_final <=1 tok/doc exemplars across D_select / D_cluster / D_eval
        exemplars = discover_tfinal_exemplars(
            adapter=adapter,
            input_ids=input_ids,
            layers=layers,
            layer_neurons=layer_neurons,
            rot_subspace=rot_subspace,
            d_select_docs=corpus["d_select_docs"],
            d_cluster_docs=corpus["d_cluster_docs"],
            d_eval_docs=corpus["d_eval_docs"],
            k_cluster=k_cluster,
            k_eval=k_eval,
            batch_size=args.batch_size,
            device=device,
        )
        ex_save = {
            k: v for k, v in exemplars.items() if k != "upstream_means"
        }
        for ul, arr in exemplars["upstream_means"].items():
            ex_save[f"up_mean_L{ul}"] = arr
        atomic_write_npz(exemplar_cache, **ex_save)

        # Extract compact t_final checkpoint (including H_clu_u for Ward h_perp clustering)
        tfinal_ckpt = extract_checkpoint_compact(
            adapter=adapter,
            input_ids=input_ids,
            layers=layers,
            layer_neurons=layer_neurons,
            rot_subspace=rot_subspace,
            exemplars=exemplars,
            cal_pairs=corpus["cal_pairs"],
            bg_pairs=corpus["bg_pairs"],
            batch_size=args.batch_size,
            device=device,
            save_cluster_h=True,
        )
        tfinal_ckpt["gate0_max_rel_err"] = np.asarray([g0["max_rel_err"]], dtype=np.float64)
        atomic_write_npz(tfinal_ckpt_path, **tfinal_ckpt)

        # Cast to strict fp32 for exact marked-token causal ablations (Zero bf16 ablations!)
        if args.ablation_dtype == "fp32":
            model.to(torch.float32)
            torch.cuda.empty_cache()

        causal_res = run_tfinal_causal_ablations(
            adapter=adapter,
            input_ids=input_ids,
            layers=layers,
            poles=poles,
            tfinal_ckpt=tfinal_ckpt,
            exemplars=exemplars,
            rot_subspace=rot_subspace,
            n_ablate_poles=n_ablate,
            k_drivers=args.k_drivers,
            device=device,
            seed=args.seed,
        )
        atomic_write_json(causal_cache, causal_res)

        del model, adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.cleanup_hf_cache:
            _cleanup_hf_model_cache(args.model_id)
    else:
        with np.load(exemplar_cache, allow_pickle=False) as d:
            exemplars = {
                "real_clu_pairs": np.asarray(d["real_clu_pairs"], dtype=np.int64),
                "real_eval_pairs": np.asarray(d["real_eval_pairs"], dtype=np.int64),
                "rot_clu_pairs": np.asarray(d["rot_clu_pairs"], dtype=np.int64),
                "rot_eval_pairs": np.asarray(d["rot_eval_pairs"], dtype=np.int64),
                "real_q99_sel": np.asarray(d["real_q99_sel"], dtype=np.float32),
                "rot_q99_sel": np.asarray(d["rot_q99_sel"], dtype=np.float32),
                "upstream_means": {
                    int(k.replace("up_mean_L", "")): np.asarray(d[k], dtype=np.float32)
                    for k in d.files
                    if k.startswith("up_mean_L")
                },
            }
        with open(causal_cache, "r", encoding="utf-8") as f:
            causal_res = json.load(f)

    # 5. Extract remaining checkpoints t_0 .. t_{T-2} sequentially
    for rev in revisions[:-1]:
        ckpt_path = cache_dir / f"ckpt_{_safe_rev_name(rev)}.npz"
        if args.resume and ckpt_path.is_file():
            print(f"[Stage 2] Resuming — skipping cached {rev}")
            continue

        print(f"[Stage 2] Loading checkpoint {rev} ...")
        model = _load_model_bf16(args.model_id, rev, device)
        adapter = MLPAdapter.from_model(model)

        sample_ids = torch.as_tensor(input_ids[:2, :32], dtype=torch.long, device=device)
        g0 = adapter.gate0_parity_check(sample_ids, layers=layers, fold_pre_ln=True, tol=1e-2)
        gate0_errors[rev] = float(g0["max_rel_err"])
        print(f"[Gate-0] {rev}: max_rel_err={g0['max_rel_err']:.6e}")

        ckpt_data = extract_checkpoint_compact(
            adapter=adapter,
            input_ids=input_ids,
            layers=layers,
            layer_neurons=layer_neurons,
            rot_subspace=rot_subspace,
            exemplars=exemplars,
            cal_pairs=corpus["cal_pairs"],
            bg_pairs=corpus["bg_pairs"],
            batch_size=args.batch_size,
            device=device,
            save_cluster_h=False,
        )
        ckpt_data["gate0_max_rel_err"] = np.asarray([g0["max_rel_err"]], dtype=np.float64)
        atomic_write_npz(ckpt_path, **ckpt_data)

        del model, adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.cleanup_hf_cache:
            _cleanup_hf_model_cache(args.model_id)

    # 6. Load all T compact checkpoints in chronological order for Exp 3B + Exp 2 analysis
    ckpts: List[Dict[str, np.ndarray]] = []
    for rev in revisions:
        ckpt_path = cache_dir / f"ckpt_{_safe_rev_name(rev)}.npz"
        with np.load(ckpt_path, allow_pickle=False) as d:
            c = {k: np.asarray(d[k]) for k in d.files}
            ckpts.append(c)
            if "gate0_max_rel_err" in c and rev not in gate0_errors:
                gate0_errors[rev] = float(c["gate0_max_rel_err"].reshape(-1)[0])

    a_real_clu = np.stack([c["a_real_clu"] for c in ckpts], axis=0)   # [T, P_real, k_clu]
    a_real_eval = np.stack([c["a_real_eval"] for c in ckpts], axis=0) # [T, P_real, k_eval]
    a_rot_clu = np.stack([c["a_rot_clu"] for c in ckpts], axis=0)     # [T, P_rot, k_clu]
    a_rot_eval = np.stack([c["a_rot_eval"] for c in ckpts], axis=0)   # [T, P_rot, k_eval]

    # Surface token IDs for distinct-token twins on D_eval
    real_eval_pairs = exemplars["real_eval_pairs"]
    rot_eval_pairs = exemplars["rot_eval_pairs"]
    real_eval_toks = input_ids[real_eval_pairs[:, :, 0], real_eval_pairs[:, :, 1]]
    rot_eval_toks = input_ids[rot_eval_pairs[:, :, 0], rot_eval_pairs[:, :, 1]]

    # 7. Exp 3B — Ward geometry (real poles vs rotated virtual basis control)
    tfinal_c = ckpts[-1]
    ward_real = _eval_ward_birth_population(
        a_clu_all=a_real_clu,
        a_eval_all=a_real_eval,
        h_clu_u=tfinal_c["H_clu_u"],
        clu_uid=tfinal_c["real_clu_uid"],
        h_eval_u=tfinal_c["H_eval_u"],
        eval_uid=tfinal_c["real_eval_uid"],
        W_g=tfinal_c["W_g"],
        W_u=tfinal_c["W_u"],
        eval_tok_ids=real_eval_toks,
        n_layers=len(layers),
        n_per_layer=n_neurons_per_layer,
        is_real=True,
        n_twin_draws=n_twin_draws,
        seed=args.seed + 1000,
    )
    ward_rot = _eval_ward_birth_population(
        a_clu_all=a_rot_clu,
        a_eval_all=a_rot_eval,
        h_clu_u=None,
        clu_uid=None,
        h_eval_u=None,
        eval_uid=None,
        W_g=None,
        W_u=None,
        eval_tok_ids=rot_eval_toks,
        n_layers=len(layers),
        n_per_layer=n_rot_per_layer,
        is_real=False,
        n_twin_draws=n_twin_draws,
        seed=args.seed + 2000,
    )

    # 8. Combine t_final causal ablations with 16-ckpt birth order -> bidirectional primacy d_old
    d_old_zero_vals: List[float] = []
    d_old_mean_vals: List[float] = []
    i_marked_zero_vals: List[float] = []
    i_marked_mean_vals: List[float] = []
    i_null_rand_vals: List[float] = []
    off_token_kl_vals: List[float] = []
    kl_imm_vals: List[float] = []
    kl_hor_vals: List[float] = []

    reg_im: List[float] = []
    reg_sstat: List[float] = []
    reg_lineage: List[float] = []
    reg_dlogf: List[float] = []
    causal_n_ids: List[int] = []
    causal_d_ids: List[int] = []

    for rec in causal_res["pole_records"]:
        p_idx = int(rec["pole_idx"])
        tb0, tb1 = ward_real["mode_births"][p_idx]
        d01 = rec["dir_0_to_1"]
        d10 = rec["dir_1_to_0"]

        i_marked_zero_vals.extend([d01["i_marked_zero"], d10["i_marked_zero"]])
        i_marked_mean_vals.extend([d01["i_marked_mean"], d10["i_marked_mean"]])
        i_null_rand_vals.extend([d01["i_null_rand_neuron"], d10["i_null_rand_neuron"]])
        off_token_kl_vals.extend([d01["i_null_off_token_kl"], d10["i_null_off_token_kl"]])
        kl_imm_vals.extend([d01["kl_immediate"], d10["kl_immediate"]])
        kl_hor_vals.extend([d01["kl_horizon_8"], d10["kl_horizon_8"]])

        # Bidirectional primacy d_old = I(old -> young) - I(young -> old)
        if tb0 >= 2 and tb1 >= 2 and tb0 != tb1:
            if tb0 < tb1:
                d_old_zero_vals.append(d01["i_marked_zero"] - d10["i_marked_zero"])
                d_old_mean_vals.append(d01["i_marked_mean"] - d10["i_marked_mean"])
            else:
                d_old_zero_vals.append(d10["i_marked_zero"] - d01["i_marked_zero"])
                d_old_mean_vals.append(d10["i_marked_mean"] - d01["i_marked_mean"])

        reg_im.append(0.5 * (d01["i_marked_zero"] + d10["i_marked_zero"]))
        reg_sstat.append(float(rec["s_stat"]))
        reg_lineage.append(1.0 if rec["lineage_tier"] == "L1" else 0.0)
        reg_dlogf.append(float(rec["delta_log_freq"]))
        causal_n_ids.append(p_idx)
        causal_d_ids.append(int(rec["doc_id_anchor"]))

    lineage_reg = (
        residual_lineage_regression(
            reg_im, reg_sstat, reg_lineage, reg_dlogf, n_boot=n_boot, seed=args.seed + 3000
        )
        if len(reg_im) >= 5
        else {"n_obs": len(reg_im), "beta_1": 0.0, "beta_2": 0.0, "r2": 0.0}
    )

    # 9. Exp 2 — Exact SwiGLU Shapley + 4-way bilinear + Procrustes grafting
    exp2_res = run_exp2_shapley_and_grafting(
        ckpts=ckpts,
        poles=poles,
        layers=layers,
        mode_births=ward_real["mode_births"],
        delta_dt_log=ward_real["delta_dt_log"],
        eval_doc_ids=real_eval_pairs[:, :, 0],
        n_boot=n_boot,
        seed=args.seed + 4000,
    )

    # 10. Basis-Privilege Ratios & Gate checks
    mean_kl_real = float(np.mean(kl_imm_vals)) if kl_imm_vals else 0.0
    mean_kl_rot = float(causal_res["rot_kl_immediate_mean"])
    bpr_kl = float(mean_kl_real / (mean_kl_rot + 1e-8))
    bpr_coherence = float(ward_real["mean_coherence"] / (ward_rot["mean_coherence"] + 1e-8))
    mean_dt_log_real = float(np.mean(ward_real["delta_dt_log"])) if ward_real["delta_dt_log"] else 0.0
    mean_dt_log_rot = float(np.mean(ward_rot["delta_dt_log"])) if ward_rot["delta_dt_log"] else 0.0
    bpr_birth = float(mean_dt_log_real / (abs(mean_dt_log_rot) + 1e-6))

    max_off_token_kl = float(max(off_token_kl_vals)) if off_token_kl_vals else 0.0
    mean_off_token_kl = float(np.mean(off_token_kl_vals)) if off_token_kl_vals else 0.0
    max_gate0_err = float(max(gate0_errors.values())) if gate0_errors else 0.0

    gates = {
        "gate0_parity_pass": bool(max_gate0_err <= 1e-2),
        "shapley_closure_pass": bool(exp2_res["max_closure_err"] < 1e-5),
        "off_token_null_kl_pass": bool(mean_off_token_kl < 0.01),
    }

    # Hierarchical bootstrap CIs for Exp 3B headline metrics
    cis: Dict[str, Tuple[float, float]] = dict(exp2_res["cis"])
    if ward_real["delta_dt_log"]:
        n_w = len(ward_real["delta_dt_log"])
        cis["exp3b_delta_birth_dt_log1p"] = hierarchical_bootstrap_ci(
            ward_real["delta_dt_log"],
            list(range(n_w)),
            [int(real_eval_pairs[i, 0, 0]) for i in range(n_w)],
            n_boot=n_boot,
            seed=args.seed + 5001,
        )
    if reg_im:
        cis["exp3b_i_marked_zero"] = hierarchical_bootstrap_ci(
            reg_im, causal_n_ids, causal_d_ids, n_boot=n_boot, seed=args.seed + 5002
        )

    metrics: Dict[str, float] = {
        # Exp 2
        "exp2_max_closure_err": exp2_res["max_closure_err"],
        "exp2_raw_delta_weight": exp2_res["global_means"]["raw_delta_weight"],
        "exp2_raw_delta_upstream": exp2_res["global_means"]["raw_delta_upstream"],
        "exp2_proc_delta_weight": exp2_res["global_means"]["proc_delta_weight"],
        "exp2_proc_delta_upstream": exp2_res["global_means"]["proc_delta_upstream"],
        "exp2_proc_delta_wt_g": exp2_res["global_means"]["proc_delta_wt_g"],
        "exp2_proc_delta_wt_u": exp2_res["global_means"]["proc_delta_wt_u"],
        "exp2_proc_delta_up_g": exp2_res["global_means"]["proc_delta_up_g"],
        "exp2_proc_delta_up_u": exp2_res["global_means"]["proc_delta_up_u"],
        "exp2_proc_delta_cos": exp2_res["global_means"]["proc_delta_cos"],
        "exp2_proc_delta_scale": exp2_res["global_means"]["proc_delta_scale"],
        "exp2_proc_r_frozen": exp2_res["global_means"]["proc_r_frozen"],
        "exp2_graft_12_raw": exp2_res["global_means"]["graft_12_raw"],
        "exp2_graft_21_raw": exp2_res["global_means"]["graft_21_raw"],
        "exp2_graft_12_proc": exp2_res["global_means"]["graft_12_proc"],
        "exp2_graft_21_proc": exp2_res["global_means"]["graft_21_proc"],
        "exp2_birth_ctrl_delta_weight_excess": exp2_res["birth_minus_ctrl"]["proc_delta_weight_excess"],
        "exp2_birth_ctrl_delta_upstream_excess": exp2_res["birth_minus_ctrl"]["proc_delta_upstream_excess"],
        # Exp 3B
        "exp3b_b_real": ward_real["b_real"],
        "exp3b_b_rot": ward_rot["b_real"],
        "exp3b_delta_birth_rand_raw": float(np.mean(ward_real["delta_rand_raw"])) if ward_real["delta_rand_raw"] else 0.0,
        "exp3b_delta_birth_dt_raw": float(np.mean(ward_real["delta_dt_raw"])) if ward_real["delta_dt_raw"] else 0.0,
        "exp3b_delta_birth_rand_log1p": float(np.mean(ward_real["delta_rand_log"])) if ward_real["delta_rand_log"] else 0.0,
        "exp3b_delta_birth_dt_log1p": mean_dt_log_real,
        "exp3b_rot_delta_birth_dt_log1p": mean_dt_log_rot,
        "exp3b_fdr_sig_frac": float(ward_real["n_fdr_sig"] / max(1, len(ward_real["p_vals_dt"]))),
        "exp3b_i_marked_zero": float(np.mean(i_marked_zero_vals)) if i_marked_zero_vals else 0.0,
        "exp3b_i_marked_mean": float(np.mean(i_marked_mean_vals)) if i_marked_mean_vals else 0.0,
        "exp3b_i_null_rand_neuron": float(np.mean(i_null_rand_vals)) if i_null_rand_vals else 0.0,
        "exp3b_d_old_zero": float(np.mean(d_old_zero_vals)) if d_old_zero_vals else 0.0,
        "exp3b_d_old_mean": float(np.mean(d_old_mean_vals)) if d_old_mean_vals else 0.0,
        "exp3b_kl_immediate": mean_kl_real,
        "exp3b_kl_horizon_8": float(np.mean(kl_hor_vals)) if kl_hor_vals else 0.0,
        "exp3b_off_token_null_kl_mean": mean_off_token_kl,
        "exp3b_off_token_null_kl_max": max_off_token_kl,
        "exp3b_rot_kl_immediate": mean_kl_rot,
        "exp3b_basis_privilege_ratio_kl": bpr_kl,
        "exp3b_basis_privilege_ratio_coherence": bpr_coherence,
        "exp3b_basis_privilege_ratio_birth": bpr_birth,
        "exp3b_lineage_reg_beta1_sstat": float(lineage_reg.get("beta_1", 0.0)),
        "exp3b_lineage_reg_beta2_lineage": float(lineage_reg.get("beta_2", 0.0)),
        "exp3b_lineage_reg_r2": float(lineage_reg.get("r2", 0.0)),
    }

    summary = StageSummary(
        study="clean_neuron_evolution",
        stage="stage2_exp2_3b_olmo3",
        model_id=args.model_id,
        n_neurons=len(poles) // 2,
        n_checkpoints=len(revisions),
        gates=gates,
        metrics=metrics,
        cis=cis,
        metadata={
            "smoke": bool(args.smoke),
            "revisions": revisions,
            "steps": [_step_from_revision(r, i) for i, r in enumerate(revisions)],
            "layers": layers,
            "n_real_poles": len(poles),
            "n_rot_virtual_poles": len(layers) * n_rot_per_layer,
            "n_ablate_poles": len(causal_res["pole_records"]),
            "n_docs": n_docs,
            "seq_len": seq_len,
            "dataset": args.dataset,
            "ablation_dtype": args.ablation_dtype,
            "sup_f_valid": bool(ward_real["sup_f_valid"]),
            "gate0_errors": gate0_errors,
            "active_kl_tiers": causal_res["tier_summary"],
            "lineage_regression": lineage_reg,
            "exp2_birth_minus_ctrl": exp2_res["birth_minus_ctrl"],
            "elapsed_sec": float(time.time() - t0),
        },
    )

    summary_path = out_dir / "exp2_3b_olmo3_summary.json"
    atomic_write_json(summary_path, summary.to_dict())
    print(f"[Stage 2] Done in {time.time() - t0:.1f}s. Summary written to {summary_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 2 Combined Exp 2 + Exp 3B 16-Checkpoint Sweep on OLMo-3-1025-7B"
    )
    p.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument(
        "--revisions",
        type=str,
        default="",
        help="Comma-separated HF revisions (defaults to 16 Stage-1 OLMo-3 checkpoints, or 2 in --smoke)",
    )
    p.add_argument("--layers", type=str, default="8,16,24")
    p.add_argument("--neurons_per_layer", type=int, default=40, help="40/layer x 3 layers x 2 signs = 240 poles")
    p.add_argument("--rot_per_layer", type=int, default=40, help="40/layer x 3 layers = 120 rotated virtual neurons")
    p.add_argument("--n_docs", type=int, default=800, help="Deduplicated documents (split 20/40/40)")
    p.add_argument("--seq_len", type=int, default=192, help="Tokens per document")
    p.add_argument("--k_cluster", type=int, default=64, help="Top exemplars/pole in D_cluster (<=1 tok/doc)")
    p.add_argument("--k_eval", type=int, default=64, help="Top exemplars/pole in D_eval (<=1 tok/doc)")
    p.add_argument("--n_ablate", type=int, default=48, help="Stratified multi-mode poles for exact fp32 ablation")
    p.add_argument("--k_drivers", type=int, default=16, help="Top upstream driver neurons in layer L-1")
    p.add_argument("--n_twin_draws", type=int, default=200, help="Random & distinct-token twin draws")
    p.add_argument("--n_boot", type=int, default=1000, help="Hierarchical bootstrap replicates")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--dataset", type=str, default="fineweb", choices=["fineweb", "c4", "wikitext"])
    p.add_argument("--ablation_dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--exclude_json", type=str, default="", help="Optional path to exploratory S.json")
    p.add_argument("--out_dir", type=str, default="studies/clean_neuron_evolution/results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Skip already-extracted cached checkpoints")
    p.add_argument("--cleanup_hf_cache", action="store_true", help="Delete HF model cache after each checkpoint")
    p.add_argument("--smoke", action="store_true", help="Fast 2-ckpt, 12-pole, 60-doc smoke test")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_exp2_3b_olmo3_sweep(args)


if __name__ == "__main__":
    main()
