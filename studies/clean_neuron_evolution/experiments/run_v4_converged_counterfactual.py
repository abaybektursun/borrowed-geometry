"""V4 P4: Converged Real-LLM Continued-Pretraining Counterfactual on Pythia-160M.

Replaces the under-converged scratch 25M exp5 Part B with a converged real-LLM
continued-pretraining counterfactual starting from `EleutherAI/pythia-160m` at
`step7000` (5% pretraining, already fluent) on a deterministic doc-disjoint split
of `Salesforce/wikitext` (`wikitext-103-raw-v1`).

3 Arms from the EXACT SAME `step7000` checkpoint and identical deterministic batch order:
  - Arm 1 (`control`): normal continued pretraining on full stream.
  - Arm 2 (`remove_ancestor_A`): mask out Mode-A token IDs `T_A` from both input context
    (replaced with neutral space token) and loss (`labels[mask] = -100`), affecting <2.5%
    of stream tokens.
  - Arm 3 (`remove_matched_ctrl`): apply the exact same masking/replacement procedure to a
    frequency-matched, disjoint unrelated token set `T_ctrl` (matched total occurrence count
    within +/-5%).

Saves compact JSON to `<out_dir>/v4_converged_counterfactual_pythia160m.json`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adaptive_ward_select_k,
    orthogonalize_residuals,
)

DEFAULT_MODEL_ID = "EleutherAI/pythia-160m"
DEFAULT_LANGGAO_DATASET = "LangGao/pythia-160m-neuron-evolution"
DEFAULT_LAYERS = [4, 6, 8, 10]


@dataclass
class TargetNeuronSpec:
    layer: int
    neuron: int
    source: str  # "langgao_rg" | "scan"
    k_star: int
    t_a_ids: List[int]
    t_b_ids: List[int]
    t_ctrl_ids: List[int]
    disc_auroc_a_7k: float
    disc_auroc_b_7k: float
    disc_auroc_b_143k: float
    disc_delta_auroc_b: float


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_auroc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC in fp64 using average tie ranks."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(pos_mask, dtype=bool)
    if s.ndim != 1 or y.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch: scores {s.shape} vs pos_mask {y.shape}")
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    u_stat = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return float(u_stat / (n_pos * n_neg))


def compute_token_set_metrics(
    activations: np.ndarray,
    token_ids: np.ndarray,
    target_token_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute AUROC, peak z-score (95th pct), and mean z-score for a token set."""
    a = np.asarray(activations, dtype=np.float64)
    toks = np.asarray(token_ids, dtype=np.int64)
    if a.shape != toks.shape or a.ndim != 1:
        raise ValueError(f"activations {a.shape} and token_ids {toks.shape} must be matching 1D arrays")

    tset = np.asarray(sorted(set(int(t) for t in target_token_ids)), dtype=np.int64)
    mask = np.isin(toks, tset) if tset.size > 0 else np.zeros(toks.shape[0], dtype=bool)
    n_pos = int(np.sum(mask))

    mu = float(np.mean(a))
    sd = float(np.std(a))
    z = (a - mu) / (sd + 1e-8)

    auroc = compute_auroc(a, mask) if n_pos > 0 and n_pos < a.size else 0.5
    if n_pos > 0:
        z_pos = z[mask]
        peak_z = float(np.quantile(z_pos, 0.95)) if n_pos >= 5 else float(np.max(z_pos))
        mean_z = float(np.mean(z_pos))
    else:
        peak_z = 0.0
        mean_z = 0.0

    return {
        "auroc": float(auroc),
        "peak_z": float(peak_z),
        "mean_z": float(mean_z),
        "n_pos": int(n_pos),
    }


def select_frequency_matched_control_tokens(
    token_counts: Counter,
    t_a_ids: Sequence[int],
    excluded_ids: Iterable[int],
    tol_rel: float = 0.05,
    seed: int = 42,
) -> List[int]:
    """Select disjoint unrelated token IDs matching total training-stream count of t_a_ids within tol_rel.

    Uses deterministic 1-to-1 nearest-frequency greedy matching so both total frequency
    and token-count cardinality closely match `t_a_ids`.
    """
    t_a_unique = sorted(set(int(t) for t in t_a_ids))
    if not t_a_unique:
        raise ValueError("t_a_ids must be non-empty")

    target_total = sum(int(token_counts.get(t, 0)) for t in t_a_unique)
    if target_total <= 0:
        raise ValueError("t_a_ids has zero total occurrences in token_counts")

    excl: Set[int] = set(int(x) for x in excluded_ids) | set(t_a_unique)
    rng = np.random.default_rng(seed)

    # Candidate pool: tokens with positive count not in excluded set
    candidates = [(int(tid), int(cnt)) for tid, cnt in token_counts.items() if cnt > 0 and int(tid) not in excl]
    if len(candidates) < len(t_a_unique):
        raise ValueError(
            f"Not enough candidate tokens ({len(candidates)}) to match {len(t_a_unique)} T_A tokens"
        )

    # Deterministic tie-breaking shuffle before sorting by count
    perm = rng.permutation(len(candidates))
    candidates = [candidates[int(i)] for i in perm]
    candidates.sort(key=lambda x: x[1])
    cand_counts = np.array([c[1] for c in candidates], dtype=np.int64)
    used = np.zeros(len(candidates), dtype=bool)

    # Match largest-frequency T_A tokens first for tightest total-count error
    t_a_sorted = sorted(t_a_unique, key=lambda t: int(token_counts.get(t, 0)), reverse=True)
    selected: List[int] = []
    running_diff = 0  # sum(ctrl) - sum(t_a) so far

    for tid in t_a_sorted:
        want = max(1, int(token_counts.get(tid, 0)) - running_diff)
        pos = int(np.searchsorted(cand_counts, want))
        best_idx = -1
        best_err = math.inf
        # Search outward from pos until we find the closest unused candidate
        left, right = pos - 1, pos
        while left >= 0 or right < len(candidates):
            found_better = False
            if left >= 0:
                if not used[left]:
                    err = abs(int(cand_counts[left]) - want)
                    if err < best_err:
                        best_err = err
                        best_idx = left
                        found_better = True
                left -= 1
            if right < len(candidates):
                if not used[right]:
                    err = abs(int(cand_counts[right]) - want)
                    if err < best_err:
                        best_err = err
                        best_idx = right
                        found_better = True
                right += 1
            if best_idx != -1 and not found_better:
                # Once both sides are further away than best_err, stop
                l_dist = abs(int(cand_counts[left]) - want) if left >= 0 else math.inf
                r_dist = abs(int(cand_counts[right]) - want) if right < len(candidates) else math.inf
                if min(l_dist, r_dist) >= best_err:
                    break

        if best_idx == -1:
            raise RuntimeError("Failed to find an unused control token candidate")
        used[best_idx] = True
        ctrl_tid, ctrl_cnt = candidates[best_idx]
        selected.append(ctrl_tid)
        running_diff += ctrl_cnt - int(token_counts.get(tid, 0))

    ctrl_total = sum(int(token_counts.get(t, 0)) for t in selected)
    rel_err = abs(ctrl_total - target_total) / float(target_total)
    if rel_err > tol_rel:
        raise RuntimeError(
            f"Control token frequency match failed: ctrl_total={ctrl_total}, "
            f"target_total={target_total}, rel_err={rel_err:.4f} > tol_rel={tol_rel:.4f}"
        )
    return sorted(selected)


def apply_token_mask_for_arm(
    input_ids: torch.Tensor,
    masked_token_ids: Optional[torch.Tensor],
    replacement_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Build (masked_input_ids, labels, masked_fraction) for one counterfactual arm.

    - If masked_token_ids is None or empty (Arm 1 control): returns clones with 0.0 fraction.
    - Otherwise (Arm 2 / Arm 3): replaces every occurrence of masked_token_ids in input_ids
      with `replacement_token_id` AND sets `labels[mask] = -100` so masked tokens cannot
      appear in context or contribute to cross-entropy loss, preserving exact [B, T] shape.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, T], got shape {tuple(input_ids.shape)}")
    if masked_token_ids is None or masked_token_ids.numel() == 0:
        return input_ids.clone(), input_ids.clone(), 0.0

    ids_dev = masked_token_ids.to(device=input_ids.device, dtype=input_ids.dtype)
    mask = torch.isin(input_ids, ids_dev)
    masked_inputs = input_ids.clone()
    masked_inputs[mask] = int(replacement_token_id)
    labels = input_ids.clone()
    labels[mask] = -100
    frac = float(mask.to(torch.float32).mean().item())
    return masked_inputs, labels, frac


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Deterministic percentile bootstrap 95% CI over per-neuron paired deltas."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "n": int(arr.size),
    }


def _try_load_langgao_rg_neurons(
    layers: Sequence[int],
    dataset_id: str = DEFAULT_LANGGAO_DATASET,
) -> List[Tuple[int, int]]:
    """Best-effort loader for Lang Gao RG neurons in target layers (non-fatal if offline)."""
    try:
        from studies.clean_neuron_evolution.experiments.exp1_pythia160m import load_langgao_neurons

        subjects, _ = load_langgao_neurons(dataset_id=dataset_id)
        layer_set = set(int(l) for l in layers)
        rg = [(s.layer, s.neuron) for s in subjects if s.layer in layer_set and s.canonical_label == "RG"]
        _log(f"Loaded {len(rg)} Lang Gao RG candidate neurons in layers {sorted(layer_set)}")
        return rg
    except Exception as exc:
        _log(f"Note: could not load Lang Gao RG list ({exc}); proceeding with layer scan.")
        return []


def _get_neutral_replacement_token_id(tokenizer: Any) -> int:
    """Pick a neutral single-token space ID (falling back to eos_token_id)."""
    space_ids = tokenizer.encode(" ", add_special_tokens=False)
    if len(space_ids) == 1:
        return int(space_ids[0])
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def build_doc_disjoint_wikitext_streams(
    tokenizer: Any,
    seq_len: int,
    n_train_seqs: int,
    n_disc_seqs: int,
    n_eval_seqs: int,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Load Salesforce/wikitext (wikitext-103-raw-v1) into strictly doc-disjoint streams.

    - `train_seqs`: [n_train_seqs, seq_len] from HF `train` split (docs >= disc_cutoff).
    - `disc_seqs`:  [n_disc_seqs, seq_len] from HF `train` split (docs < disc_cutoff,
      disjoint from eval).
    - `eval_seqs`:  [n_eval_seqs, seq_len] from HF `validation` split (strictly doc-disjoint
      from `train`, verified by normalized-doc hash exclusion).
    """
    from datasets import load_dataset

    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    _log("Loading Salesforce/wikitext (wikitext-103-raw-v1)...")
    ds_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")

    def _collect_chunks(
        dataset_split: Any,
        target_tokens: int,
        exclude_hashes: Optional[Set[str]] = None,
        start_row: int = 0,
    ) -> Tuple[np.ndarray, Set[str], int]:
        toks: List[int] = []
        seen_hashes: Set[str] = set()
        row_idx = start_row
        n_rows = len(dataset_split)
        while len(toks) < target_tokens and row_idx < n_rows:
            txt = dataset_split[row_idx]["text"].strip()
            row_idx += 1
            if len(txt) < 40 or txt.startswith("="):
                continue
            h = str(hash(txt[:256]))
            if exclude_hashes is not None and h in exclude_hashes:
                continue
            seen_hashes.add(h)
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if ids:
                toks.extend(ids)
                toks.append(eos)
        n_seqs = len(toks) // seq_len
        arr = np.asarray(toks[: n_seqs * seq_len], dtype=np.int64).reshape(n_seqs, seq_len)
        return arr, seen_hashes, row_idx

    eval_seqs, eval_hashes, _ = _collect_chunks(ds_val, target_tokens=(n_eval_seqs + 2) * seq_len)
    eval_seqs = eval_seqs[:n_eval_seqs]

    disc_seqs, disc_hashes, next_row = _collect_chunks(
        ds_train, target_tokens=(n_disc_seqs + 2) * seq_len, exclude_hashes=eval_hashes, start_row=0
    )
    disc_seqs = disc_seqs[:n_disc_seqs]

    train_seqs, _, _ = _collect_chunks(
        ds_train,
        target_tokens=(n_train_seqs + 2) * seq_len,
        exclude_hashes=eval_hashes | disc_hashes,
        start_row=next_row if not smoke else next_row,
    )
    train_seqs = train_seqs[:n_train_seqs]

    assert train_seqs.shape[0] >= 1 and disc_seqs.shape[0] >= 1 and eval_seqs.shape[0] >= 1, (
        f"Insufficient sequences: train={train_seqs.shape}, disc={disc_seqs.shape}, eval={eval_seqs.shape}"
    )

    return {
        "train_seqs": train_seqs,
        "disc_seqs": disc_seqs,
        "eval_seqs": eval_seqs,
        "train_counts": Counter(train_seqs.reshape(-1).tolist()),
    }


@torch.inference_mode()
def capture_activations_over_seqs(
    model: nn.Module,
    seqs: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    capture_h_in: bool = False,
) -> Dict[str, Any]:
    """Capture fp32 MLP activations (and optionally h_in) over a [N_seq, T] token array."""
    model.eval()
    adapter = MLPAdapter.from_model(model)
    n_seq, seq_len = seqs.shape
    n_tok = n_seq * seq_len

    acts: Dict[int, np.ndarray] = {
        int(l): np.empty((n_tok, adapter.d_mlp), dtype=np.float32) for l in layers
    }
    h_ins: Optional[Dict[int, np.ndarray]] = (
        {int(l): np.empty((n_tok, adapter.d_model), dtype=np.float32) for l in layers}
        if capture_h_in
        else None
    )

    offset = 0
    for start in range(0, n_seq, batch_size):
        batch = torch.as_tensor(seqs[start : start + batch_size], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(batch, layers=layers, fold_pre_ln=True)
        bt = batch.shape[0] * seq_len
        for l in layers:
            acts[int(l)][offset : offset + bt] = io[int(l)]["a"].reshape(bt, -1).cpu().numpy()
            if h_ins is not None:
                h_ins[int(l)][offset : offset + bt] = io[int(l)]["h_in"].reshape(bt, -1).cpu().numpy()
        offset += bt

    return {"acts": acts, "h_in": h_ins, "adapter": adapter}


def discover_multimode_neurons(
    model_7k: nn.Module,
    model_143k: nn.Module,
    disc_seqs: np.ndarray,
    train_counts: Counter,
    total_train_tokens: int,
    layers: Sequence[int],
    n_target: int,
    langgao_rg: Sequence[Tuple[int, int]],
    replacement_token_id: int,
    eos_token_id: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    max_total_ta_frac: float = 0.025,
    smoke: bool = False,
) -> List[TargetNeuronSpec]:
    """Identify `n_target` multi-mode (K* >= 2) neurons with active Mode A at 7k and growing Mode B at 143k."""
    _log(f"Capturing discovery activations on {disc_seqs.shape[0]} seqs ({disc_seqs.size} tokens)...")
    cap_7k = capture_activations_over_seqs(model_7k, disc_seqs, layers, batch_size, device, capture_h_in=False)
    cap_143k = capture_activations_over_seqs(model_143k, disc_seqs, layers, batch_size, device, capture_h_in=True)

    disc_toks = disc_seqs.reshape(-1)
    disc_counts = Counter(disc_toks.tolist())
    adapter_143k = cap_143k["adapter"]
    d_mlp = adapter_143k.d_mlp

    # Eligible surface tokens: non-special, present in train & disc, individual freq <= 0.15%
    special_ids = {int(replacement_token_id), int(eos_token_id)}
    min_train_cnt = 2 if smoke else 10
    min_disc_cnt = 2 if smoke else 3
    max_tok_cnt = max(int(0.0015 * total_train_tokens), 5)
    eligible_tokens: Set[int] = {
        int(tid)
        for tid, cnt in train_counts.items()
        if int(tid) not in special_ids
        and min_train_cnt <= cnt <= max_tok_cnt
        and disc_counts.get(int(tid), 0) >= min_disc_cnt
    }
    _log(f"Eligible non-stopword token types for Mode A/B: {len(eligible_tokens)}")

    # Candidate ordering: Lang Gao RG neurons first, then high-variance scan neurons across layers
    rg_set = set((int(l), int(n)) for l, n in langgao_rg)
    candidates: List[Tuple[int, int, str]] = []
    for l, n in langgao_rg:
        if int(l) in layers and 0 <= int(n) < d_mlp:
            candidates.append((int(l), int(n), "langgao_rg"))

    rng = np.random.default_rng(seed)
    scan_per_layer = 40 if smoke else 160
    for l in layers:
        a143 = cap_143k["acts"][int(l)]
        # Prefer neurons with strong activation variance at 143k
        stds = np.std(a143, axis=0)
        top_idx = np.argsort(-stds)[: min(scan_per_layer * 2, d_mlp)]
        rng.shuffle(top_idx)
        added = 0
        for n in top_idx.tolist():
            if (int(l), int(n)) not in rg_set:
                candidates.append((int(l), int(n), "scan"))
                added += 1
                if added >= scan_per_layer:
                    break

    # Interleave layers for balanced selection
    by_layer: Dict[int, List[Tuple[int, int, str]]] = {int(l): [] for l in layers}
    for c in candidates:
        by_layer[c[0]].append(c)
    ordered_cands: List[Tuple[int, int, str]] = []
    max_len = max((len(v) for v in by_layer.values()), default=0)
    for i in range(max_len):
        for l in layers:
            if i < len(by_layer[int(l)]):
                ordered_cands.append(by_layer[int(l)][i])

    # Evaluate candidates
    raw_matches: List[Dict[str, Any]] = []
    top_m = 64 if smoke else 128
    auroc_a_thresh = 0.65 if smoke else 0.75
    min_delta_b = 0.005 if smoke else 0.02

    for l, n, src in ordered_cands:
        a7 = cap_7k["acts"][l][:, n]
        a143 = cap_143k["acts"][l][:, n]
        h143 = cap_143k["h_in"][l]

        # Top-M firing positions at step143000
        if a143.size < top_m:
            continue
        top_pos = np.argpartition(-a143, top_m - 1)[:top_m]
        top_pos = top_pos[np.argsort(-a143[top_pos])]

        # Orthogonalize against w_in and run adaptive Ward K* selection
        w_n = adapter_143k.extract_neuron_weights_fp32(l, n, fold_pre_ln=True)
        h_perp = orthogonalize_residuals(h143[top_pos], w_n.w_in)
        X_clu = h_perp[0::2]
        X_ev = h_perp[1::2]
        ward_res = adaptive_ward_select_k(
            X_clu,
            X_ev,
            k_max=4,
            min_cluster_size=4,
            min_ari=0.20 if smoke else 0.30,
            min_sil=0.08 if smoke else 0.12,
        )
        k_star = int(ward_res["k_star"])
        if k_star < 2:
            continue

        # Reconstruct cluster labels on top_pos
        labels = np.empty(top_m, dtype=np.int64)
        labels[0::2] = ward_res["labels_clu"]
        labels[1::2] = ward_res["labels_ev"]

        # Extract enriched eligible token sets per cluster
        cluster_tokens: Dict[int, List[int]] = {}
        for c_id in range(k_star):
            c_pos = top_pos[labels == c_id]
            c_toks = [int(disc_toks[p]) for p in c_pos if int(disc_toks[p]) in eligible_tokens]
            if not c_toks:
                continue
            cnts = Counter(c_toks)
            # Pick top 2-4 distinct tokens in this cluster
            top_t = [t for t, _ in cnts.most_common(4)]
            if top_t:
                cluster_tokens[c_id] = top_t

        if len(cluster_tokens) < 2:
            continue

        # Score each cluster pair (A, B) with disjoint token sets
        best_pair: Optional[Dict[str, Any]] = None
        for ca, toks_a in cluster_tokens.items():
            set_a = set(toks_a)
            m_a_7 = compute_token_set_metrics(a7, disc_toks, toks_a)
            if m_a_7["auroc"] < auroc_a_thresh:
                continue
            for cb, toks_b in cluster_tokens.items():
                if cb == ca:
                    continue
                toks_b_disj = [t for t in toks_b if t not in set_a]
                if not toks_b_disj:
                    continue
                m_b_7 = compute_token_set_metrics(a7, disc_toks, toks_b_disj)
                m_b_143 = compute_token_set_metrics(a143, disc_toks, toks_b_disj)
                delta_b = m_b_143["auroc"] - m_b_7["auroc"]
                if delta_b <= min_delta_b:
                    continue
                score = delta_b + (0.25 if src == "langgao_rg" else 0.0)
                if best_pair is None or score > best_pair["score"]:
                    best_pair = {
                        "layer": l,
                        "neuron": n,
                        "source": src,
                        "k_star": k_star,
                        "t_a_ids": sorted(toks_a[:3]),
                        "t_b_ids": sorted(toks_b_disj[:3]),
                        "auroc_a_7k": m_a_7["auroc"],
                        "auroc_b_7k": m_b_7["auroc"],
                        "auroc_b_143k": m_b_143["auroc"],
                        "delta_b": delta_b,
                        "score": score,
                    }

        if best_pair is not None:
            raw_matches.append(best_pair)
            if len(raw_matches) >= n_target * 4:
                break

    # Sort matches: Lang Gao RG first, then largest delta_b
    raw_matches.sort(key=lambda r: (0 if r["source"] == "langgao_rg" else 1, -r["delta_b"]))

    # Greedily select n_target neurons ensuring global_T_A ∩ global_T_B = ∅ and total T_A < 2.5%
    selected_raw: List[Dict[str, Any]] = []
    global_ta: Set[int] = set()
    global_tb: Set[int] = set()
    layer_counts: Dict[int, int] = {int(l): 0 for l in layers}
    per_layer_cap = max(1, (n_target + len(layers) - 1) // len(layers) + 1)

    for pass_idx in range(2):
        for m in raw_matches:
            if len(selected_raw) >= n_target:
                break
            if any(s["layer"] == m["layer"] and s["neuron"] == m["neuron"] for s in selected_raw):
                continue
            if pass_idx == 0 and layer_counts[m["layer"]] >= per_layer_cap:
                continue
            ta_cand = [t for t in m["t_a_ids"] if t not in global_tb]
            tb_cand = [t for t in m["t_b_ids"] if t not in global_ta and t not in ta_cand]
            if not ta_cand or not tb_cand:
                continue
            new_ta = global_ta | set(ta_cand)
            new_ta_cnt = sum(int(train_counts.get(t, 0)) for t in new_ta)
            if new_ta_cnt / float(total_train_tokens) >= max_total_ta_frac:
                continue
            m_copy = dict(m)
            m_copy["t_a_ids"] = sorted(ta_cand)
            m_copy["t_b_ids"] = sorted(tb_cand)
            selected_raw.append(m_copy)
            global_ta = new_ta
            global_tb |= set(tb_cand)
            layer_counts[m["layer"]] += 1

    if len(selected_raw) < n_target:
        raise RuntimeError(
            f"Only found {len(selected_raw)}/{n_target} eligible multi-mode neurons across layers {layers}. "
            f"(raw_matches={len(raw_matches)}, eligible_tokens={len(eligible_tokens)})"
        )

    # Match every unique token in global_ta 1-to-1 to a unique disjoint control token
    # so both per-neuron and global token frequencies match within +/- 5%.
    global_ta_sorted = sorted(global_ta)
    excluded_global = global_ta | global_tb | special_ids
    global_ctrl_matched = select_frequency_matched_control_tokens(
        train_counts,
        t_a_ids=global_ta_sorted,
        excluded_ids=excluded_global,
        tol_rel=0.05,
        seed=seed,
    )
    ta_to_ctrl = dict(zip(global_ta_sorted, global_ctrl_matched))
    used_ctrl: Set[int] = set(global_ctrl_matched)
    specs: List[TargetNeuronSpec] = []
    for m in selected_raw:
        t_ctrl = sorted(ta_to_ctrl[t] for t in m["t_a_ids"])
        specs.append(
            TargetNeuronSpec(
                layer=int(m["layer"]),
                neuron=int(m["neuron"]),
                source=str(m["source"]),
                k_star=int(m["k_star"]),
                t_a_ids=list(m["t_a_ids"]),
                t_b_ids=list(m["t_b_ids"]),
                t_ctrl_ids=t_ctrl,
                disc_auroc_a_7k=float(m["auroc_a_7k"]),
                disc_auroc_b_7k=float(m["auroc_b_7k"]),
                disc_auroc_b_143k=float(m["auroc_b_143k"]),
                disc_delta_auroc_b=float(m["delta_b"]),
            )
        )

    # Verify global frequency match within +/- 5%
    global_ta_cnt = sum(int(train_counts.get(t, 0)) for t in global_ta)
    global_ctrl_cnt = sum(int(train_counts.get(t, 0)) for t in used_ctrl)
    rel_diff = abs(global_ctrl_cnt - global_ta_cnt) / max(float(global_ta_cnt), 1.0)
    assert rel_diff <= 0.05, f"Global T_ctrl count mismatch: {global_ctrl_cnt} vs {global_ta_cnt} ({rel_diff:.4f})"
    assert global_ta_cnt / float(total_train_tokens) < max_total_ta_frac

    _log(
        f"Selected {len(specs)} target neurons (RG={sum(s.source == 'langgao_rg' for s in specs)}): "
        f"|T_A|={len(global_ta)} ({100.0 * global_ta_cnt / total_train_tokens:.3f}% of stream), "
        f"|T_ctrl|={len(used_ctrl)} ({100.0 * global_ctrl_cnt / total_train_tokens:.3f}% of stream, "
        f"rel_diff={100.0 * rel_diff:.2f}%)"
    )
    return specs


@torch.inference_mode()
def evaluate_model_on_heldout(
    model: nn.Module,
    eval_seqs: np.ndarray,
    specs: Sequence[TargetNeuronSpec],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate held-out fp32 val_loss and per-neuron AUROC / peak-z for T_A, T_B, T_ctrl."""
    model.eval()
    n_seq, seq_len = eval_seqs.shape
    layers = sorted(set(s.layer for s in specs))
    adapter = MLPAdapter.from_model(model)

    total_nll = 0.0
    total_pred_tokens = 0
    acts_by_layer: Dict[int, np.ndarray] = {
        l: np.empty((n_seq * seq_len, adapter.d_mlp), dtype=np.float32) for l in layers
    }

    offset = 0
    for start in range(0, n_seq, batch_size):
        batch = torch.as_tensor(eval_seqs[start : start + batch_size], dtype=torch.long, device=device)
        # Compute exact fp32 cross-entropy loss
        out = model(input_ids=batch)
        logits = out.logits.to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_pred_tokens += int(shift_labels.numel())

        # Capture exact fp32 MLP post-nonlinearity activations
        io = adapter.capture_mlp_io_fp32(batch, layers=layers, fold_pre_ln=True)
        bt = batch.shape[0] * seq_len
        for l in layers:
            acts_by_layer[l][offset : offset + bt] = io[l]["a"].reshape(bt, -1).cpu().numpy()
        offset += bt

    val_loss = float(total_nll / max(total_pred_tokens, 1))
    eval_toks = eval_seqs.reshape(-1)

    per_neuron: List[Dict[str, Any]] = []
    for s in specs:
        a_n = acts_by_layer[s.layer][:, s.neuron]
        m_a = compute_token_set_metrics(a_n, eval_toks, s.t_a_ids)
        m_b = compute_token_set_metrics(a_n, eval_toks, s.t_b_ids)
        m_c = compute_token_set_metrics(a_n, eval_toks, s.t_ctrl_ids)
        per_neuron.append(
            {
                "layer": s.layer,
                "neuron": s.neuron,
                "source": s.source,
                "auroc_A": m_a["auroc"],
                "auroc_B": m_b["auroc"],
                "auroc_ctrl": m_c["auroc"],
                "peak_z_A": m_a["peak_z"],
                "peak_z_B": m_b["peak_z"],
                "peak_z_ctrl": m_c["peak_z"],
                "mean_z_A": m_a["mean_z"],
                "mean_z_B": m_b["mean_z"],
                "mean_z_ctrl": m_c["mean_z"],
                "n_pos_A": m_a["n_pos"],
                "n_pos_B": m_b["n_pos"],
                "n_pos_ctrl": m_c["n_pos"],
            }
        )

    return {
        "val_loss": val_loss,
        "mean_auroc_A": float(np.mean([r["auroc_A"] for r in per_neuron])),
        "mean_auroc_B": float(np.mean([r["auroc_B"] for r in per_neuron])),
        "mean_auroc_ctrl": float(np.mean([r["auroc_ctrl"] for r in per_neuron])),
        "mean_peak_z_A": float(np.mean([r["peak_z_A"] for r in per_neuron])),
        "mean_peak_z_B": float(np.mean([r["peak_z_B"] for r in per_neuron])),
        "mean_peak_z_ctrl": float(np.mean([r["peak_z_ctrl"] for r in per_neuron])),
        "per_neuron": per_neuron,
    }


def run_continued_pretraining_arm(
    model: nn.Module,
    base_state_dict: Dict[str, torch.Tensor],
    train_seqs: np.ndarray,
    batch_order: np.ndarray,
    masked_token_ids: Optional[Sequence[int]],
    replacement_token_id: int,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    arm_name: str,
) -> Dict[str, Any]:
    """Continue-pretrain `model` from exact `base_state_dict` for `steps` optimizer steps."""
    # Restore exact identical fp32 starting weights
    model.load_state_dict(base_state_dict, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    masked_tensor = (
        torch.as_tensor(sorted(set(int(t) for t in masked_token_ids)), dtype=torch.long, device=device)
        if masked_token_ids
        else None
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32
    n_seqs = train_seqs.shape[0]
    cursor = 0
    loss_trace: List[float] = []
    masked_fracs: List[float] = []
    total_tokens_seen = 0

    t0 = time.time()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            idx = batch_order[cursor : cursor + batch_size]
            if idx.size < batch_size:
                cursor = 0
                idx = batch_order[cursor : cursor + batch_size]
            cursor = (cursor + batch_size) % n_seqs

            raw_batch = torch.as_tensor(train_seqs[idx], dtype=torch.long, device=device)
            in_ids, labels, m_frac = apply_token_mask_for_arm(
                raw_batch, masked_tensor, replacement_token_id
            )
            masked_fracs.append(m_frac)
            total_tokens_seen += int(raw_batch.numel())

            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_bf16):
                out = model(input_ids=in_ids)
                logits = out.logits.to(torch.float32)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                ) / float(grad_accum)

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_trace.append(step_loss)

        if (step + 1) % max(1, steps // 5) == 0 or step == 0:
            _log(
                f"  [{arm_name}] step {step + 1}/{steps} train_loss={step_loss:.4f} "
                f"masked_frac={100.0 * float(np.mean(masked_fracs)):.3f}%"
            )

    return {
        "arm_name": arm_name,
        "steps": int(steps),
        "tokens_seen": int(total_tokens_seen),
        "mean_masked_fraction": float(np.mean(masked_fracs)) if masked_fracs else 0.0,
        "initial_train_loss": float(loss_trace[0]),
        "final_train_loss": float(loss_trace[-1]),
        "elapsed_sec": float(time.time() - t0),
    }


def summarize_counterfactual_deltas(
    eval_arm1: Dict[str, Any],
    eval_arm2: Dict[str, Any],
    eval_arm3: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired deltas and bootstrap 95% CIs across target neurons."""
    n1 = eval_arm1["per_neuron"]
    n2 = eval_arm2["per_neuron"]
    n3 = eval_arm3["per_neuron"]
    assert len(n1) == len(n2) == len(n3)

    d_auroc_b_2v1 = [r2["auroc_B"] - r1["auroc_B"] for r1, r2 in zip(n1, n2)]
    d_auroc_b_3v1 = [r3["auroc_B"] - r1["auroc_B"] for r1, r3 in zip(n1, n3)]
    d_auroc_b_2v3 = [r2["auroc_B"] - r3["auroc_B"] for r2, r3 in zip(n2, n3)]
    d_auroc_a_2v1 = [r2["auroc_A"] - r1["auroc_A"] for r1, r2 in zip(n1, n2)]
    d_auroc_a_3v1 = [r3["auroc_A"] - r1["auroc_A"] for r1, r3 in zip(n1, n3)]
    d_peakz_b_2v1 = [r2["peak_z_B"] - r1["peak_z_B"] for r1, r2 in zip(n1, n2)]
    d_peakz_b_3v1 = [r3["peak_z_B"] - r1["peak_z_B"] for r1, r3 in zip(n1, n3)]
    d_peakz_a_2v1 = [r2["peak_z_A"] - r1["peak_z_A"] for r1, r2 in zip(n1, n2)]

    val_loss_diff_2v1 = abs(eval_arm2["val_loss"] - eval_arm1["val_loss"])
    val_loss_diff_3v1 = abs(eval_arm3["val_loss"] - eval_arm1["val_loss"])

    return {
        "val_loss_diff_arm2_vs_arm1": float(val_loss_diff_2v1),
        "val_loss_diff_arm3_vs_arm1": float(val_loss_diff_3v1),
        "no_collapse_pass": bool(val_loss_diff_2v1 < 0.10 and val_loss_diff_3v1 < 0.10),
        "delta_auroc_B_arm2_minus_arm1": bootstrap_mean_ci(d_auroc_b_2v1, seed=seed),
        "delta_auroc_B_arm3_minus_arm1": bootstrap_mean_ci(d_auroc_b_3v1, seed=seed + 1),
        "delta_auroc_B_arm2_minus_arm3": bootstrap_mean_ci(d_auroc_b_2v3, seed=seed + 2),
        "delta_auroc_A_arm2_minus_arm1": bootstrap_mean_ci(d_auroc_a_2v1, seed=seed + 3),
        "delta_auroc_A_arm3_minus_arm1": bootstrap_mean_ci(d_auroc_a_3v1, seed=seed + 4),
        "delta_peak_z_B_arm2_minus_arm1": bootstrap_mean_ci(d_peakz_b_2v1, seed=seed + 5),
        "delta_peak_z_B_arm3_minus_arm1": bootstrap_mean_ci(d_peakz_b_3v1, seed=seed + 6),
        "delta_peak_z_A_arm2_minus_arm1": bootstrap_mean_ci(d_peakz_a_2v1, seed=seed + 7),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V4 P4: Converged continued-pretraining counterfactual on Pythia-160M."
    )
    parser.add_argument("--out_dir", type=str, default="results/v4")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--smoke", action="store_true", help="Run 20 steps on tiny data.")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--start_rev", type=str, default="step7000")
    parser.add_argument("--end_rev", type=str, default="step143000")
    parser.add_argument("--n_neurons", type=int, default=12)
    parser.add_argument("--layers", type=str, default="4,6,8,10")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    steps = 20 if args.smoke else int(args.steps)
    n_neurons = 4 if args.smoke else int(args.n_neurons)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_train_seqs = (steps * args.batch_size * args.grad_accum) + 64
    n_disc_seqs = 32 if args.smoke else 160
    n_eval_seqs = 24 if args.smoke else 128

    _log(f"Device={device}, model={args.model_id}, start={args.start_rev}, end={args.end_rev}, steps={steps}, smoke={args.smoke}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    replacement_token_id = _get_neutral_replacement_token_id(tokenizer)
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    streams = build_doc_disjoint_wikitext_streams(
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        n_train_seqs=n_train_seqs,
        n_disc_seqs=n_disc_seqs,
        n_eval_seqs=n_eval_seqs,
        smoke=args.smoke,
    )
    train_seqs = streams["train_seqs"]
    disc_seqs = streams["disc_seqs"]
    eval_seqs = streams["eval_seqs"]
    train_counts = streams["train_counts"]
    total_train_tokens = int(train_seqs.size)

    langgao_rg = _try_load_langgao_rg_neurons(layers)

    _log(f"Loading {args.model_id}@{args.start_rev} and {args.end_rev}...")
    model_7k = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.start_rev, torch_dtype=torch.float32
    ).to(device)
    model_143k = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.end_rev, torch_dtype=torch.float32
    ).to(device)

    specs = discover_multimode_neurons(
        model_7k=model_7k,
        model_143k=model_143k,
        disc_seqs=disc_seqs,
        train_counts=train_counts,
        total_train_tokens=total_train_tokens,
        layers=layers,
        n_target=n_neurons,
        langgao_rg=langgao_rg,
        replacement_token_id=replacement_token_id,
        eos_token_id=eos_token_id,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
        smoke=args.smoke,
    )

    # Free step143000 model before training arms
    del model_143k
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Snapshot exact fp32 step7000 weights on CPU
    base_state_dict = {k: v.detach().cpu().clone() for k, v in model_7k.state_dict().items()}

    _log("Evaluating baseline step7000 on held-out eval split...")
    eval_base = evaluate_model_on_heldout(model_7k, eval_seqs, specs, args.batch_size, device)
    _log(
        f"  [baseline {args.start_rev}] val_loss={eval_base['val_loss']:.4f} "
        f"AUROC_A={eval_base['mean_auroc_A']:.4f} AUROC_B={eval_base['mean_auroc_B']:.4f} "
        f"AUROC_ctrl={eval_base['mean_auroc_ctrl']:.4f}"
    )

    # Deterministic identical batch order shared across all 3 arms
    rng = np.random.default_rng(args.seed)
    n_microbatches = steps * args.grad_accum
    n_needed_seqs = n_microbatches * args.batch_size
    repeats = (n_needed_seqs + train_seqs.shape[0] - 1) // train_seqs.shape[0]
    batch_order = np.concatenate([rng.permutation(train_seqs.shape[0]) for _ in range(repeats)])[:n_needed_seqs]

    global_t_a = sorted({t for s in specs for t in s.t_a_ids})
    global_t_ctrl = sorted({t for s in specs for t in s.t_ctrl_ids})

    arms_cfg = [
        ("arm1_control", None),
        ("arm2_remove_ancestor_A", global_t_a),
        ("arm3_remove_matched_ctrl", global_t_ctrl),
    ]
    arm_train_logs: Dict[str, Any] = {}
    arm_evals: Dict[str, Any] = {}

    for arm_name, masked_ids in arms_cfg:
        _log(f"Starting {arm_name} ({steps} steps)...")
        train_log = run_continued_pretraining_arm(
            model=model_7k,
            base_state_dict=base_state_dict,
            train_seqs=train_seqs,
            batch_order=batch_order,
            masked_token_ids=masked_ids,
            replacement_token_id=replacement_token_id,
            steps=steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            device=device,
            arm_name=arm_name,
        )
        ev = evaluate_model_on_heldout(model_7k, eval_seqs, specs, args.batch_size, device)
        arm_train_logs[arm_name] = train_log
        arm_evals[arm_name] = ev
        _log(
            f"  [{arm_name} eval] val_loss={ev['val_loss']:.4f} "
            f"AUROC_A={ev['mean_auroc_A']:.4f} AUROC_B={ev['mean_auroc_B']:.4f} "
            f"AUROC_ctrl={ev['mean_auroc_ctrl']:.4f}"
        )

    deltas = summarize_counterfactual_deltas(
        arm_evals["arm1_control"],
        arm_evals["arm2_remove_ancestor_A"],
        arm_evals["arm3_remove_matched_ctrl"],
        seed=args.seed,
    )

    payload = {
        "config": {
            "model_id": args.model_id,
            "start_rev": args.start_rev,
            "end_rev": args.end_rev,
            "steps": steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "layers": layers,
            "n_neurons": len(specs),
            "smoke": bool(args.smoke),
            "seed": args.seed,
            "replacement_token_id": replacement_token_id,
            "n_train_seqs": int(train_seqs.shape[0]),
            "n_disc_seqs": int(disc_seqs.shape[0]),
            "n_eval_seqs": int(eval_seqs.shape[0]),
            "global_t_a_count": len(global_t_a),
            "global_t_ctrl_count": len(global_t_ctrl),
        },
        "target_neurons": [
            {
                "layer": s.layer,
                "neuron": s.neuron,
                "source": s.source,
                "k_star": s.k_star,
                "t_a_ids": s.t_a_ids,
                "t_b_ids": s.t_b_ids,
                "t_ctrl_ids": s.t_ctrl_ids,
                "disc_auroc_a_7k": s.disc_auroc_a_7k,
                "disc_auroc_b_7k": s.disc_auroc_b_7k,
                "disc_auroc_b_143k": s.disc_auroc_b_143k,
                "disc_delta_auroc_b": s.disc_delta_auroc_b,
            }
            for s in specs
        ],
        "baseline_step7000": eval_base,
        "arms_train": arm_train_logs,
        "arms_eval": arm_evals,
        "deltas": deltas,
    }

    out_path = Path(args.out_dir) / "v4_converged_counterfactual_pythia160m.json"
    atomic_write_json(out_path, payload)
    _log(f"Saved counterfactual results to {out_path}")
    _log(
        f"Summary: no_collapse={deltas['no_collapse_pass']} "
        f"ΔAUROC_B(Arm2-Arm1)={deltas['delta_auroc_B_arm2_minus_arm1']['mean']:+.4f} "
        f"ΔAUROC_B(Arm3-Arm1)={deltas['delta_auroc_B_arm3_minus_arm1']['mean']:+.4f} "
        f"ΔAUROC_A(Arm2-Arm1)={deltas['delta_auroc_A_arm2_minus_arm1']['mean']:+.4f}"
    )


if __name__ == "__main__":
    main()
