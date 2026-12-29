"""Read-only bank loaders & 3-way document-disjoint split helper.

Supports:
- Recount2 bank: /Users/abaybektursun/projects/interp_research_banks/neurons/next/recount2/
- W3 grid bank:  /Users/abaybektursun/projects/interp_research_banks/neurons/w3/grid/
- 3-way document-disjoint split (D_select, D_cluster, D_eval) enforcing <= 1 token/doc.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from .schema import NeuronPole


DEFAULT_BANKS_ROOT = Path(
    os.environ.get(
        "INTERP_BANKS_DIR",
        "/Users/abaybektursun/projects/interp_research_banks/neurons",
    )
)
DEFAULT_RECOUNT2_DIR = DEFAULT_BANKS_ROOT / "next" / "recount2"
DEFAULT_W3_GRID_DIR = DEFAULT_BANKS_ROOT / "w3" / "grid"

_POLE_RE = re.compile(r"^L(\d+)N(\d+)([+-])$")
_CKPT_RE = re.compile(r"^t(\d+)_step(\d+)$")


def parse_pole_label(label: str) -> NeuronPole:
    """Parse canonical pole label like 'L00N181+' into a NeuronPole."""
    m = _POLE_RE.match(label.strip())
    if not m:
        raise ValueError(f"Invalid pole label: {label!r}")
    layer = int(m.group(1))
    neuron = int(m.group(2))
    sign = 1 if m.group(3) == "+" else -1
    return NeuronPole(layer=layer, neuron=neuron, sign=sign)


def load_recount2_arrays(
    recount2_dir: Union[str, Path] = DEFAULT_RECOUNT2_DIR,
) -> Dict[str, Any]:
    """Load recount2/arrays.npz read-only in strict fp32 (with pole-signed activations).

    Returns dict with keys:
      - a:        float32 [T, P, K] raw activations
      - a_signed: float32 [T, P, K] pole-signed activations (sign * a, positive at t=15)
      - q999:     float32 [T, P]    99.9th percentile activation magnitudes
      - max_abs:  float32 [T, P]    max absolute activation per pole/ckpt
      - signs:    float32 [P]       +1.0 or -1.0 per pole
      - poles:    List[str]         pole labels (length P)
      - tok15:    int64   [P, K]    corpus token indices at final checkpoint
      - steps:    int64   [T]       training step numbers
    """
    npz_path = Path(recount2_dir) / "arrays.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Recount2 arrays.npz not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as d:
        a = np.asarray(d["a"], dtype=np.float32)
        q999 = np.asarray(d["q999"], dtype=np.float32)
        max_abs = np.asarray(d["max_abs"], dtype=np.float32)
        poles = [str(p) for p in d["poles"].tolist()]
        tok15 = np.asarray(d["tok15"], dtype=np.int64)
        steps = np.asarray(d["steps"], dtype=np.int64)

    signs = np.array(
        [1.0 if p.endswith("+") else -1.0 for p in poles], dtype=np.float32
    )
    a_signed = a * signs[None, :, None]

    return {
        "a": a,
        "a_signed": a_signed,
        "q999": q999,
        "max_abs": max_abs,
        "signs": signs,
        "poles": poles,
        "tok15": tok15,
        "steps": steps,
    }


def load_recount2_births(
    recount2_dir: Union[str, Path] = DEFAULT_RECOUNT2_DIR,
) -> List[Dict[str, Any]]:
    """Load recount2/births.jsonl read-only into a list of dicts."""
    jsonl_path = Path(recount2_dir) / "births.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Recount2 births.jsonl not found: {jsonl_path}")

    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def list_w3_grid_checkpoints(
    grid_dir: Union[str, Path] = DEFAULT_W3_GRID_DIR,
) -> List[Tuple[int, int, Path]]:
    """List all W3 grid checkpoints across subdirs (1/out, 1b/out), sorted by ckpt index.

    Returns list of (ckpt_idx, step, ckpt_path).
    """
    root = Path(grid_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"W3 grid directory not found: {root}")

    found: Dict[int, Tuple[int, int, Path]] = {}
    for sub in sorted(root.iterdir()):
        out_dir = sub / "out"
        if not out_dir.is_dir():
            continue
        for entry in sorted(out_dir.iterdir()):
            if not entry.is_dir():
                continue
            m = _CKPT_RE.match(entry.name)
            if m:
                t_idx = int(m.group(1))
                step = int(m.group(2))
                found[t_idx] = (t_idx, step, entry)

    return [found[k] for k in sorted(found)]


def load_w3_grid_checkpoint(
    ckpt_dir: Union[str, Path],
    load_contexts: bool = True,
) -> Dict[str, Any]:
    """Load a single W3 grid checkpoint directory read-only."""
    cdir = Path(ckpt_dir)
    metrics_path = cdir / "metrics.json"
    npz_path = cdir / "poles" / "exemplar_a.npz"
    ctx_path = cdir / "samples" / "contexts.jsonl"

    if not metrics_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"Incomplete W3 checkpoint directory: {cdir}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    with np.load(npz_path, allow_pickle=False) as d:
        exemplar_a = {
            k: np.asarray(d[k], dtype=np.float32) for k in d.files
        }

    result: Dict[str, Any] = {
        "metrics": metrics,
        "exemplar_a": exemplar_a,
    }

    if load_contexts:
        if not ctx_path.is_file():
            raise FileNotFoundError(f"Missing contexts.jsonl: {ctx_path}")
        contexts: List[Dict[str, Any]] = []
        with open(ctx_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    contexts.append(json.loads(line))
        result["contexts"] = contexts

    return result


def load_t15_exemplar_metadata(
    grid_dir: Union[str, Path] = DEFAULT_W3_GRID_DIR,
) -> Dict[str, Any]:
    """Load final-checkpoint (t15) exemplar tokens, doc IDs, and positions.

    Returns dict with keys:
      - poles:   List[str]    [P]
      - doc_ids: int64 [P, K]
      - tok_ids: int64 [P, K]
      - pos:     int64 [P, K]
      - tokens:  object [P, K] surface token strings
    """
    ckpts = list_w3_grid_checkpoints(grid_dir)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {grid_dir}")
    _, _, t15_dir = ckpts[-1]
    ctx_path = t15_dir / "samples" / "contexts.jsonl"
    if not ctx_path.is_file():
        raise FileNotFoundError(f"Missing final contexts.jsonl: {ctx_path}")

    poles: List[str] = []
    doc_rows: List[List[int]] = []
    tok_rows: List[List[int]] = []
    pos_rows: List[List[int]] = []
    str_rows: List[List[str]] = []

    with open(ctx_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            poles.append(str(obj["pole"]))
            topk = obj["topk"]
            doc_rows.append([int(x["doc"]) for x in topk])
            tok_rows.append([int(x["tok"]) for x in topk])
            pos_rows.append([int(x["pos"]) for x in topk])
            str_rows.append([str(x["token"]) for x in topk])

    return {
        "poles": poles,
        "doc_ids": np.asarray(doc_rows, dtype=np.int64),
        "tok_ids": np.asarray(tok_rows, dtype=np.int64),
        "pos": np.asarray(pos_rows, dtype=np.int64),
        "tokens": np.asarray(str_rows, dtype=object),
    }


def split_document_disjoint_3way(
    doc_ids: Sequence[Any],
    ratios: Tuple[float, float, float] = (0.2, 0.4, 0.4),
    seed: int = 0,
    enforce_one_per_doc: bool = True,
) -> Dict[str, np.ndarray]:
    """3-way document-disjoint split (D_select, D_cluster, D_eval).

    Enforces zero document overlap across splits, and when enforce_one_per_doc=True
    (default per SPEC_V2), keeps <= 1 token per document in every split.

    Args:
        doc_ids: 1D sequence of document IDs of length N.
        ratios: (r_select, r_cluster, r_eval) positive weights summing to 1.0.
        seed: Deterministic RNG seed.
        enforce_one_per_doc: If True, randomly sample exactly 1 token per unique doc.

    Returns:
        Dict with keys 'D_select', 'D_cluster', 'D_eval', each a sorted int64 array
        of indices into doc_ids.
    """
    d_arr = np.asarray(doc_ids)
    if d_arr.ndim != 1:
        raise ValueError("doc_ids must be 1D")
    if len(ratios) != 3 or any(r < 0.0 for r in ratios):
        raise ValueError("ratios must be a 3-tuple of non-negative floats")
    total_r = sum(ratios)
    if not np.isclose(total_r, 1.0, atol=1e-6):
        raise ValueError(f"ratios must sum to 1.0, got {total_r}")

    rng = np.random.default_rng(seed)

    # Group token indices by unique document ID
    doc_to_indices: Dict[Any, List[int]] = {}
    for idx, doc in enumerate(d_arr.tolist()):
        doc_to_indices.setdefault(doc, []).append(idx)

    unique_docs = list(doc_to_indices.keys())
    n_docs = len(unique_docs)
    perm = rng.permutation(n_docs)

    n_sel = int(round(ratios[0] * n_docs))
    n_clu = int(round(ratios[1] * n_docs))
    n_sel = min(n_sel, n_docs)
    n_clu = min(n_clu, n_docs - n_sel)

    sel_docs = [unique_docs[i] for i in perm[:n_sel]]
    clu_docs = [unique_docs[i] for i in perm[n_sel : n_sel + n_clu]]
    eval_docs = [unique_docs[i] for i in perm[n_sel + n_clu :]]

    def _collect(docs: List[Any]) -> np.ndarray:
        chosen: List[int] = []
        for doc in docs:
            idxs = doc_to_indices[doc]
            if enforce_one_per_doc:
                pick = int(idxs[int(rng.integers(0, len(idxs)))])
                chosen.append(pick)
            else:
                chosen.extend(idxs)
        chosen.sort()
        return np.asarray(chosen, dtype=np.int64)

    return {
        "D_select": _collect(sel_docs),
        "D_cluster": _collect(clu_docs),
        "D_eval": _collect(eval_docs),
    }
