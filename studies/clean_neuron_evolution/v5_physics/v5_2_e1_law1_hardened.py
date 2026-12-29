"""V5.2 E1 — Hardened Law 1: Pure fp32 Single-Layer Multi-Rotation (K=5) + Energy-Matched Control + Pythia Replication.

Implements ALL Audit Gate 0 invariants from V5_2_MASTER_PLAN.md (Sections 0 and 1):
  - Pure fp32 forward passes (`allow_tf32 = False`, every model loaded in `torch.float32`).
  - 4 models, 17 checkpoints:
      * olmo3-7b   (`allenai/Olmo-3-1025-7B`, L=[4, 12, 20, 28], 4 checkpoints)
      * olmo2-1b   (`allenai/OLMo-2-0425-1B`, L=[3, 7, 11, 14], 3 checkpoints)
      * pythia-160m (`EleutherAI/pythia-160m`, L=[2, 5, 8, 10], 5 checkpoints)
      * pythia-6.9b (`EleutherAI/pythia-6.9b`, L=[4, 12, 20, 28], 5 checkpoints)
  - Article-grouped disjoint WikiText-103-raw-v1 (`test`) split:
      * Complete top-level Wikipedia articles delimited by `^= [^=].* =$` (excluding subheadings `= = ... = =`).
      * Deterministic shuffle (`seed=42`), 50/50 article split into `cal_articles` vs `eval_articles`
        (`assert article_overlap == 0`).
      * Independent per-article packing with `eos_token_id` into `seq_len=192` blocks tagged with `article_id`
        (64 cal + 64 eval, `assert pad_count == 0`, logs unique article counts and SHA-256 of both tensors).
  - Haar rotations in fp64 (Mezzadri 2007 sign correction), streamed strictly 1 matrix at a time on GPU:
      * Deterministic seed from `(model_key, layer, rot_k, seed)`.
      * Hard `assert ||R^T R - I||_F / sqrt(d) < 1e-12` in fp64 and `< 1e-5` in fp32.
  - Exact rank-matched masking (`q = 0.922`) on `eval_ids` with deterministic tie-breaking
    (`assert |actual_frac_nat - actual_frac_rot| < 1e-4`), conditional bulk means fit strictly on `cal_ids`
    (empty-bulk fallback `0.0`), plus non-asserted held-out `cal_tau` fraction drift diagnostic.
  - Energy-matched rotated control (`rot_energy_matched`) for BOTH `zero` and `cond_mean` ablations.
  - Single-layer identity control `(a @ R^T) @ R` on `down_proj` / `dense_4h_to_h` pre-input
    (preserving Pythia `dense_4h_to_h.bias` natively), hard `assert kl_identity_control < 1e-7`.
  - Exact per-block KL vectors (`kl_per_seq`), `article_id` array, exact `F1_global_removed_energy_zero`,
    `F1_global_removed_energy_cond`, `rho_mean`, secondary `F1_per_neuron`, final-checkpoint per-token
    Spearman(`kl_cond_mean - kl_zero`, `||a_t||_2`) diagnostic, and article-cluster paired bootstrap
    (`B = 10,000`) with peak checkpoint reselected inside every bootstrap draw.
  - Strict provenance & shard caching (`shards_e1/{model}_{safe_ckpt}_{config_hash}.json`,
    hard `assert shard["config_hash"] == expected_hash` on load, HF cache eviction default True).

CLI:
  python studies/clean_neuron_evolution/v5_physics/v5_2_e1_law1_hardened.py \
      --out_dir studies/clean_neuron_evolution/results/v5_2 [--models ...] [--smoke]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    evict_hf_repo_cache,
    get_hf_hub_cache_dir,
)


# ---------------------------------------------------------------------------
# Constants, Model Specifications, and Hard Mechanical Gates
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "v5_2_e1_r1"
DEFAULT_Q: float = 0.922
DEFAULT_K_ROTATIONS: int = 5
DEFAULT_N_CAL: int = 64
DEFAULT_N_EVAL: int = 64
DEFAULT_SEQ_LEN: int = 192
DEFAULT_N_BOOT: int = 10_000

EXACT_FRAC_DIFF_GATE: float = 1e-4
IDENTITY_KL_GATE: float = 1e-7
ORTHO_FP64_GATE: float = 1e-12
ORTHO_FP32_GATE: float = 1e-5

E1_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "checkpoints": [
            "stage1-step0",
            "stage1-step4000",
            "stage1-step28000",
            "stage1-step1413814",
        ],
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
    },
    "olmo2-1b": {
        "model_id": "allenai/OLMo-2-0425-1B",
        "checkpoints": [
            "stage1-step0-tokens0B",
            "stage1-step10000-tokens21B",
            "main",
        ],
        "layers": [3, 7, 11, 14],
        "batch_size": 16,
    },
    "pythia-160m": {
        "model_id": "EleutherAI/pythia-160m",
        "checkpoints": [
            "step0",
            "step512",
            "step2000",
            "step7000",
            "step143000",
        ],
        "layers": [2, 5, 8, 10],
        "batch_size": 32,
    },
    "pythia-6.9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "checkpoints": [
            "step0",
            "step512",
            "step2000",
            "step7000",
            "step143000",
        ],
        "layers": [4, 12, 20, 28],
        "batch_size": 8,
    },
}

FINAL_DIAG_CHECKPOINTS: frozenset[Tuple[str, str]] = frozenset({
    ("olmo3-7b", "stage1-step1413814"),
    ("pythia-6.9b", "step143000"),
})

_TOP_LEVEL_HEADING_RE = re.compile(r"^= [^=].* =$")


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E1] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure fp32 Enforcement & Strict Provenance / Shard Caching Utilities
# ---------------------------------------------------------------------------

def enforce_pure_fp32_env() -> Dict[str, Any]:
    """Disable TF32 globally so CUDA fp32 matmuls run strictly in IEEE-754 fp32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False, "Failed to disable matmul TF32"
    assert torch.backends.cudnn.allow_tf32 is False, "Failed to disable cudnn TF32"
    return {
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def compute_tensor_sha256(tensor: torch.Tensor) -> str:
    """Compute exact SHA-256 hex digest of an integer tensor's int64 bytes + shape."""
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.int64))
    h = hashlib.sha256()
    h.update(f"shape={arr.shape}|dtype=int64|".encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Return deterministic 16-hex SHA-256 config hash from canonical JSON."""
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def build_shard_filename(model_key: str, ckpt: str, config_hash: str) -> str:
    """Canonical E1 shard filename embedding the 16-hex config_hash."""
    safe_ckpt = ckpt.replace("/", "_")
    return f"{model_key}_{safe_ckpt}_{config_hash}.json"


def load_and_verify_shard(shard_path: Path, expected_config_hash: str) -> Dict[str, Any]:
    """Load cached shard JSON and hard-assert exact config_hash provenance match."""
    with Path(shard_path).open("r", encoding="utf-8") as f:
        shard = json.load(f)
    actual_hash = shard.get("config_hash")
    assert actual_hash == expected_config_hash, (
        f"Shard config_hash mismatch for {shard_path}: "
        f"expected {expected_config_hash!r}, got {actual_hash!r}"
    )
    return shard


def get_git_commit() -> Optional[str]:
    """Return current repository git HEAD commit SHA, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def get_runtime_provenance(device: torch.device) -> Dict[str, Any]:
    """Collect runtime software/hardware provenance fields."""
    tf_ver: Optional[str] = None
    try:
        import transformers

        tf_ver = str(transformers.__version__)
    except Exception:
        tf_ver = None

    gpu_model = "cpu"
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        gpu_model = str(torch.cuda.get_device_name(idx))

    return {
        "schema_version": SCHEMA_VERSION,
        "torch_version": str(torch.__version__),
        "transformers_version": tf_ver,
        "gpu_model": gpu_model,
        "device": str(device),
        "git_commit": get_git_commit(),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def resolve_hf_commit_sha(model_id: str, revision: str) -> Optional[str]:
    """Resolve the exact HF Hub commit SHA via `huggingface_hub.model_info(repo, revision=rev).sha`.

    Returns the immutable commit SHA string when resolvable, or None safely in offline/mock
    environments so callers can fall back to the raw `revision` string.
    """
    try:
        import huggingface_hub

        info = huggingface_hub.model_info(model_id, revision=revision)
        sha = getattr(info, "sha", None)
        if sha:
            return str(sha)
    except Exception as exc:
        _log(
            f"Could not resolve HF commit SHA for {model_id}@{revision} "
            f"(falling back safely to revision={revision!r}): {exc}"
        )
    return None


def build_shard_config(
    *,
    model_key: str,
    model_id: str,
    ckpt: str,
    resolved_commit_sha: Optional[str],
    layers: Sequence[int],
    q: float,
    k_rotations: int,
    n_cal: int,
    n_eval: int,
    seq_len: int,
    batch_size: int,
    seed: int,
    cal_ids_sha256: str,
    eval_ids_sha256: str,
    smoke: bool,
) -> Dict[str, Any]:
    """Construct canonical provenance config dict hashed into E1 shard filenames."""
    return {
        "script": "v5_2_e1_law1_hardened",
        "schema_version": SCHEMA_VERSION,
        "model_key": str(model_key),
        "model_id": str(model_id),
        "ckpt": str(ckpt),
        "resolved_commit_sha": str(resolved_commit_sha) if resolved_commit_sha else None,
        "layers": [int(l) for l in layers],
        "q": float(q),
        "k_rotations": int(k_rotations),
        "n_cal": int(n_cal),
        "n_eval": int(n_eval),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "dtype": "torch.float32",
        "allow_tf32": False,
        "cal_ids_sha256": str(cal_ids_sha256),
        "eval_ids_sha256": str(eval_ids_sha256),
        "smoke": bool(smoke),
    }


def inspect_hf_checkpoint_provenance(
    model_id: str,
    revision: str,
    resolved_commit_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect resolved commit SHA and native HF shard dtype(s) before cache eviction."""
    prov: Dict[str, Any] = {
        "model_id": model_id,
        "revision": revision,
        "resolved_commit_sha": str(resolved_commit_sha) if resolved_commit_sha else None,
        "config_torch_dtype": None,
        "native_shard_dtypes": [],
    }

    if prov["resolved_commit_sha"] is None:
        try:
            import huggingface_hub

            info = huggingface_hub.model_info(model_id, revision=revision)
            if getattr(info, "sha", None):
                prov["resolved_commit_sha"] = str(info.sha)
        except Exception as exc:
            prov["hf_api_error"] = str(exc)

    effective_revision = prov["resolved_commit_sha"] or revision

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id, revision=effective_revision)
        cfg_dtype = getattr(cfg, "torch_dtype", None)
        if cfg_dtype is None:
            cfg_dtype = getattr(cfg, "dtype", None)
        if cfg_dtype is not None:
            prov["config_torch_dtype"] = str(cfg_dtype)
    except Exception as exc:
        prov["config_inspect_error"] = str(exc)

    # Inspect local cached safetensors headers (reads JSON header only, zero weight loading)
    try:
        cache_dir = get_hf_hub_cache_dir()
        repo_dir = cache_dir / ("models--" + model_id.replace("/", "--"))
        snapshots_dir = repo_dir / "snapshots"
        snap_dir: Optional[Path] = None
        if prov["resolved_commit_sha"] and (snapshots_dir / prov["resolved_commit_sha"]).is_dir():
            snap_dir = snapshots_dir / prov["resolved_commit_sha"]
        elif snapshots_dir.is_dir():
            cands = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if cands:
                snap_dir = cands[0]
                if prov["resolved_commit_sha"] is None:
                    prov["resolved_commit_sha"] = snap_dir.name

        if snap_dir is not None and snap_dir.is_dir():
            st_files = sorted(snap_dir.glob("*.safetensors"))
            dtypes_found: set[str] = set()
            if st_files:
                for st_path in st_files:
                    with st_path.open("rb") as f:
                        header_len = int.from_bytes(f.read(8), byteorder="little", signed=False)
                        header = json.loads(f.read(header_len).decode("utf-8"))
                    for k, meta in header.items():
                        if k == "__metadata__" or not isinstance(meta, dict):
                            continue
                        dt = meta.get("dtype")
                        if dt is not None:
                            dtypes_found.add(str(dt))
                prov["native_shard_dtypes"] = sorted(dtypes_found)
                prov["native_weight_format"] = "safetensors"
            else:
                bin_files = sorted(snap_dir.glob("*.bin"))
                if bin_files:
                    prov["native_weight_format"] = "pytorch_bin"
                    if prov["config_torch_dtype"]:
                        prov["native_shard_dtypes"] = [str(prov["config_torch_dtype"])]
    except Exception as exc:
        prov["shard_dtype_inspect_error"] = str(exc)

    return prov


# ---------------------------------------------------------------------------
# Article-Grouped Disjoint WikiText-103 Split (Zero Paragraph Leakage)
# ---------------------------------------------------------------------------

def is_top_level_wikitext_heading(line: str) -> bool:
    """Return True iff line is a top-level Wikipedia article heading `^= [^=].* =$`.

    Strictly rejects subheadings like `= = Career = =` or `= = = Early life = = =`.
    """
    if not isinstance(line, str):
        return False
    stripped = line.strip()
    if not stripped:
        return False
    return bool(_TOP_LEVEL_HEADING_RE.match(stripped))


def parse_wikitext_articles(lines: Sequence[str]) -> List[Dict[str, Any]]:
    """Parse raw WikiText lines into complete top-level Wikipedia articles.

    Each returned article dict contains:
      - `article_id`: contiguous integer 0..M-1 in corpus order
      - `title`: stripped top-level heading text
      - `text`: full joined article text (heading + all subheadings + body lines)
    """
    articles: List[Dict[str, Any]] = []
    cur_title: Optional[str] = None
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_title, cur_lines
        if cur_title is not None and cur_lines:
            joined = "\n".join(cur_lines).strip()
            if joined:
                articles.append({
                    "article_id": len(articles),
                    "title": cur_title,
                    "text": joined,
                })
        cur_title = None
        cur_lines = []

    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        if is_top_level_wikitext_heading(raw_line):
            _flush()
            cur_title = raw_line.strip()
            cur_lines = [raw_line.strip()]
        elif cur_title is not None:
            stripped = raw_line.strip()
            if stripped:
                cur_lines.append(stripped)

    _flush()
    return articles


def pack_articles_to_blocks(
    articles: Sequence[Dict[str, Any]],
    tokenizer: Any,
    n_blocks: int,
    seq_len: int,
) -> Tuple[torch.Tensor, List[int], int]:
    """Independently pack each article (with eos_token_id) into seq_len blocks and round-robin select n_blocks.

    Every emitted block belongs strictly to a single `article_id` (zero cross-article
    concatenation, zero padding). Round-robin selection across the provided (shuffled)
    article list maximizes `n_unique_articles` for high-power article-cluster bootstrapping.

    Returns:
        (tokens_2d [n_blocks, seq_len], block_article_ids [n_blocks], pad_count)
    """
    if n_blocks <= 0 or seq_len <= 1:
        raise ValueError(f"n_blocks must be > 0 and seq_len > 1, got ({n_blocks}, {seq_len})")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_int = int(pad_id) if pad_id is not None else None
    eos_int = int(eos_id) if eos_id is not None else None
    use_eos_sep = eos_int is not None and (pad_int is None or eos_int != pad_int)

    per_article_blocks: List[Tuple[int, List[List[int]]]] = []
    for art in articles:
        art_id = int(art["article_id"])
        text = str(art["text"])
        raw_ids = tokenizer.encode(text, add_special_tokens=False)
        if pad_int is not None:
            ids = [int(t) for t in raw_ids if int(t) != pad_int]
        else:
            ids = [int(t) for t in raw_ids]
        if not ids:
            continue
        if use_eos_sep and eos_int is not None:
            ids.append(eos_int)
        n_full = len(ids) // seq_len
        if n_full <= 0:
            continue
        blocks = [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_full)]
        per_article_blocks.append((art_id, blocks))

    total_available = sum(len(blks) for _, blks in per_article_blocks)
    if total_available < n_blocks:
        raise RuntimeError(
            f"Insufficient article-packed blocks: available {total_available} < requested {n_blocks} "
            f"(seq_len={seq_len}, n_articles_with_blocks={len(per_article_blocks)})"
        )

    selected_blocks: List[List[int]] = []
    selected_article_ids: List[int] = []
    round_idx = 0
    while len(selected_blocks) < n_blocks:
        progressed = False
        for art_id, blks in per_article_blocks:
            if round_idx < len(blks):
                selected_blocks.append(blks[round_idx])
                selected_article_ids.append(art_id)
                progressed = True
                if len(selected_blocks) >= n_blocks:
                    break
        if not progressed:
            break
        round_idx += 1

    if len(selected_blocks) != n_blocks:
        raise RuntimeError(f"Expected {n_blocks} packed blocks, got {len(selected_blocks)}")

    tokens = torch.tensor(selected_blocks, dtype=torch.long)
    pad_count = int((tokens == pad_int).sum().item()) if pad_int is not None else 0
    assert pad_count == 0, f"Hard gate failed: found {pad_count} pad_token_id ({pad_int}) tokens in packed blocks!"
    return tokens, selected_article_ids, pad_count


def build_disjoint_wikitext_splits_from_lines(
    lines: Sequence[str],
    tokenizer: Any,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
) -> Dict[str, Any]:
    """Parse WikiText lines into articles, deterministically split 50/50, and pack disjoint cal/eval tensors."""
    articles = parse_wikitext_articles(lines)
    if len(articles) < 2:
        raise RuntimeError(f"Parsed only {len(articles)} top-level articles; need at least 2 for disjoint split")

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(articles))
    shuffled = [articles[int(i)] for i in order]

    mid = len(shuffled) // 2
    cal_articles = shuffled[:mid]
    eval_articles = shuffled[mid:]

    cal_pool_ids = {int(a["article_id"]) for a in cal_articles}
    eval_pool_ids = {int(a["article_id"]) for a in eval_articles}
    assert len(cal_pool_ids & eval_pool_ids) == 0, "Article pool overlap detected between cal and eval!"

    cal_ids, cal_block_article_ids, cal_pad_count = pack_articles_to_blocks(
        cal_articles, tokenizer=tokenizer, n_blocks=n_cal, seq_len=seq_len
    )
    eval_ids, eval_block_article_ids, eval_pad_count = pack_articles_to_blocks(
        eval_articles, tokenizer=tokenizer, n_blocks=n_eval, seq_len=seq_len
    )

    assert len(set(cal_block_article_ids) & set(eval_block_article_ids)) == 0, (
        "Disjoint article gate failed: cal and eval blocks share an article_id!"
    )
    assert cal_pad_count == 0 and eval_pad_count == 0, (
        f"Pad-zero gate failed: cal_pad={cal_pad_count}, eval_pad={eval_pad_count}"
    )

    cal_sha = compute_tensor_sha256(cal_ids)
    eval_sha = compute_tensor_sha256(eval_ids)
    return {
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cal_article_ids": cal_block_article_ids,
        "eval_article_ids": eval_block_article_ids,
        "meta": {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-103-raw-v1",
            "split": "test",
            "seed": int(seed),
            "n_total_articles": len(articles),
            "n_cal_articles_pool": len(cal_articles),
            "n_eval_articles_pool": len(eval_articles),
            "n_cal_blocks": int(cal_ids.shape[0]),
            "n_eval_blocks": int(eval_ids.shape[0]),
            "seq_len": int(seq_len),
            "n_unique_cal_articles": len(set(cal_block_article_ids)),
            "n_unique_eval_articles": len(set(eval_block_article_ids)),
            "article_overlap": len(set(cal_block_article_ids) & set(eval_block_article_ids)),
            "cal_pad_count": int(cal_pad_count),
            "eval_pad_count": int(eval_pad_count),
            "cal_ids_sha256": cal_sha,
            "eval_ids_sha256": eval_sha,
            "cal_article_ids": cal_block_article_ids,
            "eval_article_ids": eval_block_article_ids,
        },
    }


def load_disjoint_wikitext_splits(
    tokenizer: Any,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load Salesforce/wikitext (wikitext-103-raw-v1, test) and build disjoint article-grouped splits."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    lines = [row["text"] for row in ds if isinstance(row.get("text"), str)]
    splits = build_disjoint_wikitext_splits_from_lines(
        lines=lines,
        tokenizer=tokenizer,
        n_cal=n_cal,
        n_eval=n_eval,
        seq_len=seq_len,
        seed=seed,
    )
    meta = splits["meta"]
    _log(
        f"WikiText-103 disjoint article split ready: total_articles={meta['n_total_articles']}, "
        f"cal={meta['n_cal_blocks']}x{meta['seq_len']} ({meta['n_unique_cal_articles']} unique articles, "
        f"sha256={meta['cal_ids_sha256'][:12]}), "
        f"eval={meta['n_eval_blocks']}x{meta['seq_len']} ({meta['n_unique_eval_articles']} unique articles, "
        f"sha256={meta['eval_ids_sha256'][:12]}), overlap={meta['article_overlap']}, pad=0"
    )
    return splits


# ---------------------------------------------------------------------------
# Haar-Orthogonal Matrix Generation in fp64 (Mezzadri 2007, Streamed)
# ---------------------------------------------------------------------------

def derive_rotation_seed(model_key: str, layer: int, rot_k: int, seed: int) -> int:
    """Derive a deterministic 63-bit integer seed from (model_key, layer, rot_k, seed)."""
    payload = f"v5_2_e1_haar|{model_key}|L{int(layer)}|K{int(rot_k)}|S{int(seed)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & ((1 << 63) - 1)


def derive_tie_seed(tag: str, model_key: str, layer: int, rot_k: int, seed: int) -> int:
    """Derive a deterministic 63-bit tie-breaking seed for exact-rank or energy-matched masks."""
    payload = f"v5_2_e1_tie|{tag}|{model_key}|L{int(layer)}|K{int(rot_k)}|S{int(seed)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & ((1 << 63) - 1)


def generate_haar_orthogonal_fp64_to_fp32(
    d: int,
    rot_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, float, float]:
    """Generate a single Haar-orthogonal R in O(d) via fp64 QR + Mezzadri (2007) sign correction.

    Generates the Gaussian source matrix deterministically on CPU (platform-independent
    across CPU/CUDA), performs QR + sign correction + orthogonality check in fp64 on `device`,
    asserts `||R^T R - I||_F / sqrt(d) < 1e-12` in fp64 and `< 1e-5` after casting to fp32,
    and returns `(R32_on_device, ortho_err_fp64, ortho_err_fp32)`.
    """
    if d <= 0:
        raise ValueError(f"Dimension d must be positive, got {d}")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(rot_seed))
    Z = torch.randn((d, d), generator=gen, device="cpu", dtype=torch.float64)
    if device.type != "cpu":
        Z = Z.to(device=device)

    Q, R_upper = torch.linalg.qr(Z, mode="reduced")
    del Z

    # Mezzadri (2007): multiply column j of Q by sign(R_jj) so diag(R) >= 0 uniquely
    diag = torch.diagonal(R_upper)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    Q = Q * signs.unsqueeze(0)
    del R_upper, diag, signs

    gram64 = torch.matmul(Q.t(), Q)
    gram64.diagonal().sub_(1.0)
    ortho_err_fp64 = float((torch.linalg.norm(gram64) / math.sqrt(float(d))).item())
    del gram64
    assert ortho_err_fp64 < ORTHO_FP64_GATE, (
        f"fp64 Haar QR orthogonality gate failed: ||R^T R - I||_F / sqrt({d}) = {ortho_err_fp64:.3e} >= {ORTHO_FP64_GATE:.1e}"
    )

    R32 = Q.to(dtype=torch.float32).contiguous()
    del Q

    gram32 = torch.matmul(R32.t(), R32)
    gram32.diagonal().sub_(1.0)
    ortho_err_fp32 = float((torch.linalg.norm(gram32) / math.sqrt(float(d))).item())
    del gram32
    assert ortho_err_fp32 < ORTHO_FP32_GATE, (
        f"fp32 Haar cast orthogonality gate failed: ||R^T R - I||_F / sqrt({d}) = {ortho_err_fp32:.3e} >= {ORTHO_FP32_GATE:.1e}"
    )

    return R32, ortho_err_fp64, ortho_err_fp32


# ---------------------------------------------------------------------------
# Exact fp64-Accumulated KL, Exact-Rank Masking, Energy-Matched Control, & F1
# ---------------------------------------------------------------------------

def kl_div_from_logits_exact_fp64(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Compute exact non-negative KL(P || Q) from fp32 logits using chunked fp64 Bregman accumulation.

    Avoids the ~1e-7 fp32 log_softmax cancellation floor on 100k-vocab models while
    keeping temporary GPU VRAM tiny (< 250 MB for V=100,278, chunk_tokens=256).
    Returns fp64 tensor with shape `logits_p.shape[:-1]`.
    """
    if logits_p.shape != logits_q.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(logits_p.shape)} vs {tuple(logits_q.shape)}")
    orig_shape = logits_p.shape[:-1]
    vocab = int(logits_p.shape[-1])
    p_flat = logits_p.reshape(-1, vocab)
    q_flat = logits_q.reshape(-1, vocab)
    n_tok = int(p_flat.shape[0])
    out = torch.empty(n_tok, dtype=torch.float64, device=logits_p.device)

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        zp = p_flat[start:end].to(torch.float64)
        zq = q_flat[start:end].to(torch.float64)
        log_p = F.log_softmax(zp, dim=-1)
        log_q = F.log_softmax(zq, dim=-1)
        prob_p = torch.exp(log_p)
        prob_q = torch.exp(log_q)
        # Pointwise non-negative Bregman form: p*(log_p - log_q) + q - p >= 0
        kl_chunk = torch.sum(prob_p * (log_p - log_q) + prob_q - prob_p, dim=-1)
        out[start:end] = torch.clamp(kl_chunk, min=0.0)

    return out.view(orig_shape)


def _select_exact_k_from_threshold(
    values_flat: torch.Tensor,
    tau_tensor: torch.Tensor,
    k_select: int,
    tie_seed: int,
) -> Tuple[torch.Tensor, int]:
    """Select strictly `values < tau` plus deterministic uniform boundary ties so count == k_select."""
    n_total = int(values_flat.numel())
    if k_select <= 0:
        return torch.zeros(n_total, dtype=torch.bool, device=values_flat.device), 0
    if k_select >= n_total:
        return torch.ones(n_total, dtype=torch.bool, device=values_flat.device), 0

    mask_flat = values_flat < tau_tensor
    n_lt = int(mask_flat.sum().item())
    rem = int(k_select - n_lt)
    n_eq = 0
    if rem > 0:
        eq_idx = torch.nonzero(values_flat == tau_tensor, as_tuple=False).squeeze(-1)
        n_eq = int(eq_idx.numel())
        assert n_eq >= rem, (
            f"Boundary tie selection invariant failed: need rem={rem}, found n_eq={n_eq} at tau={float(tau_tensor.item())}"
        )
        if rem == n_eq:
            mask_flat[eq_idx] = True
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(tie_seed))
            perm = torch.randperm(n_eq, generator=gen)[:rem]
            if eq_idx.device.type != "cpu":
                perm = perm.to(device=eq_idx.device)
            mask_flat[eq_idx[perm]] = True

    actual_k = int(mask_flat.sum().item())
    assert actual_k == k_select, f"Exact rank mask count mismatch: got {actual_k}, expected {k_select}"
    return mask_flat, n_eq


def build_exact_rank_mask(
    abs_tensor: torch.Tensor,
    q: float,
    tie_seed: int,
) -> Tuple[torch.Tensor, float, float, int]:
    """Build exact rank-matched mask selecting k_mask = int(round(q * N)) smallest elements.

    Uses exact `torch.kthvalue` with deterministic uniform boundary tie-breaking so
    `mask.sum() == k_mask` identically even under massive ties (e.g., exact zeros).

    Returns:
        (mask_bool, tau_scalar, actual_frac, n_boundary_ties)
    """
    if not (0.0 <= float(q) <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    flat = abs_tensor.reshape(-1)
    n_total = int(flat.numel())
    if n_total == 0:
        raise ValueError("abs_tensor must be non-empty")
    assert bool(torch.isfinite(flat).all().item()), "abs_tensor contains non-finite values"

    k_mask = int(round(float(q) * n_total))
    if k_mask <= 0:
        return torch.zeros_like(abs_tensor, dtype=torch.bool), 0.0, 0.0, 0
    if k_mask >= n_total:
        return torch.ones_like(abs_tensor, dtype=torch.bool), float(flat.max().item()), 1.0, 0

    tau_t = torch.kthvalue(flat, k_mask).values
    mask_flat, n_eq = _select_exact_k_from_threshold(flat, tau_t, k_mask, tie_seed=tie_seed)
    return mask_flat.view_as(abs_tensor), float(tau_t.item()), float(k_mask) / float(n_total), int(n_eq)


def build_energy_matched_mask(
    energy_tensor: torch.Tensor,
    target_energy: float,
    tie_seed: int,
    sort_key_tensor: Optional[torch.Tensor] = None,
    chunk_size: int = 4_000_000,
) -> Tuple[torch.Tensor, int, float, float, float]:
    """Select smallest-magnitude prefix k_energy whose cumulative removed energy best matches target_energy.

    When `sort_key_tensor` is provided (e.g., `|z|` for both `zero` and `cond_mean` ablations),
    elements are ALWAYS sorted ascending by `sort_key_tensor` (matching count-matched ablation
    and E2's rule), and non-negative elementwise energies in `energy_tensor` (e.g., `z^2` or
    `(z - mu_cond)^2`) are cumulatively summed in fp64 in that ascending `sort_key_tensor` order
    to locate the exact optimal prefix length `k_energy` minimizing
    `|sum_{m<=k} e_(m) - target_energy|`. When `sort_key_tensor` is None, elements are sorted
    ascending by `energy_tensor` itself (monotonically equivalent to `|z|` for `z^2`).

    Builds the exact mask over `sort_key_tensor` (or `energy_tensor` when None) with deterministic
    uniform boundary tie-breaking.

    Returns:
        (mask_bool, k_energy, actual_frac, achieved_energy, energy_rel_err)
    """
    flat_e = energy_tensor.reshape(-1)
    n_total = int(flat_e.numel())
    if n_total == 0:
        raise ValueError("energy_tensor must be non-empty")
    assert bool(torch.isfinite(flat_e).all().item()), "energy_tensor contains non-finite values"
    assert bool((flat_e >= 0).all().item()), "energy_tensor must be non-negative"

    if sort_key_tensor is not None:
        if sort_key_tensor.shape != energy_tensor.shape:
            raise ValueError(
                f"sort_key_tensor shape {tuple(sort_key_tensor.shape)} != "
                f"energy_tensor shape {tuple(energy_tensor.shape)}"
            )
        flat_key = sort_key_tensor.reshape(-1)
        assert bool(torch.isfinite(flat_key).all().item()), "sort_key_tensor contains non-finite values"
    else:
        flat_key = flat_e

    target = float(target_energy)
    if target <= 0.0:
        return torch.zeros_like(energy_tensor, dtype=torch.bool), 0, 0.0, 0.0, 0.0

    order: Optional[torch.Tensor] = None
    if sort_key_tensor is None:
        sorted_key = torch.msort(flat_e)
    else:
        sorted_key, order = torch.sort(flat_key, stable=True)

    running_sum = 0.0
    k_energy = n_total

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        if order is None:
            chunk_e = sorted_key[start:end].to(torch.float64)
        else:
            chunk_e = flat_e[order[start:end]].to(torch.float64)
        chunk_sum = float(chunk_e.sum().item())
        if running_sum + chunk_sum < target:
            running_sum += chunk_sum
            continue

        cs = running_sum + torch.cumsum(chunk_e, dim=0)
        idx = int(torch.searchsorted(cs, torch.tensor(target, dtype=torch.float64, device=cs.device)).item())
        idx = min(idx, int(chunk_e.numel()) - 1)
        e_hi = float(cs[idx].item())
        k_hi = start + idx + 1
        e_lo = float(cs[idx - 1].item()) if idx > 0 else running_sum
        k_lo = start + idx
        k_energy = k_lo if abs(e_lo - target) <= abs(e_hi - target) else k_hi
        break

    if k_energy <= 0:
        del sorted_key
        if order is not None:
            del order
        return torch.zeros_like(energy_tensor, dtype=torch.bool), 0, 0.0, 0.0, 1.0
    if k_energy >= n_total:
        del sorted_key
        if order is not None:
            del order
        mask = torch.ones_like(energy_tensor, dtype=torch.bool)
        achieved = 0.0
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            achieved += float(flat_e[start:end].to(torch.float64).sum().item())
        rel_err = float(abs(achieved - target) / max(target, 1e-12))
        return mask, n_total, 1.0, achieved, rel_err

    tau_key = sorted_key[k_energy - 1].clone()
    del sorted_key
    if order is not None:
        del order

    mask_flat, _ = _select_exact_k_from_threshold(flat_key, tau_key, k_energy, tie_seed=tie_seed)
    achieved = 0.0
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        m_c = mask_flat[start:end]
        if bool(m_c.any().item()):
            achieved += float(flat_e[start:end][m_c].to(torch.float64).sum().item())
    rel_err = float(abs(achieved - target) / max(target, 1e-12))
    actual_frac = float(k_energy) / float(n_total)
    return mask_flat.view_as(energy_tensor), int(k_energy), actual_frac, achieved, rel_err


def compute_cond_bulk_mean_fp32(
    act: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Compute per-neuron conditional bulk mean E[a_j | mask_j] in fp64 -> fp32.

    Uses exact empty-bulk fallback = 0.0 for any neuron with zero masked positions.
    Returns `(mu_fp32 [d_mlp], n_empty_bulk_neurons)`.
    """
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    m_2d = mask.reshape(-1, d_mlp)
    counts = m_2d.sum(dim=0, dtype=torch.int64)
    # Chunk along columns to bound fp64 peak RAM while keeping exact fp64 summation
    sums = torch.zeros(d_mlp, dtype=torch.float64, device=act.device)
    col_chunk = 2048
    for c0 in range(0, d_mlp, col_chunk):
        c1 = min(c0 + col_chunk, d_mlp)
        a_c = a_2d[:, c0:c1].to(torch.float64)
        m_c = m_2d[:, c0:c1].to(torch.float64)
        sums[c0:c1] = (a_c * m_c).sum(dim=0)

    n_empty = int((counts == 0).sum().item())
    mu64 = torch.where(
        counts > 0,
        sums / counts.clamp_min(1).to(torch.float64),
        torch.zeros_like(sums),
    )
    return mu64.to(torch.float32), n_empty


def compute_masked_energy_fp64(
    act: torch.Tensor,
    mask: torch.Tensor,
    center: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """Compute exact fp64 sum and unconditional mean E[M * (a - center)^2] with bounded memory."""
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    m_2d = mask.reshape(-1, d_mlp)
    n_total = int(a_2d.numel())
    total_sum = 0.0
    col_chunk = 2048
    for c0 in range(0, d_mlp, col_chunk):
        c1 = min(c0 + col_chunk, d_mlp)
        diff = a_2d[:, c0:c1].to(torch.float64)
        if center is not None:
            diff = diff - center[c0:c1].to(device=act.device, dtype=torch.float64).unsqueeze(0)
        masked_sq = torch.where(m_2d[:, c0:c1], diff * diff, torch.zeros_like(diff))
        total_sum += float(masked_sq.sum().item())
    return float(total_sum), float(total_sum / max(n_total, 1))


def compute_rho_mean_from_mask_fp64(
    act: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    """Compute Law 2 mean-floor energy ratio rho_mean = ||mu_bulk||^2 / E[||a_bulk - mu_bulk||^2] in fp64.

    Uses the exact masked bulk vector `a_bulk = a * mask` matching the ablation mask identically.
    """
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    m_2d = mask.reshape(-1, d_mlp)
    n_tok = int(a_2d.shape[0])
    if n_tok == 0:
        raise ValueError("act must contain at least one token")

    mean_energy = 0.0
    var_energy = 0.0
    col_chunk = 2048
    for c0 in range(0, d_mlp, col_chunk):
        c1 = min(c0 + col_chunk, d_mlp)
        bulk = torch.where(
            m_2d[:, c0:c1],
            a_2d[:, c0:c1].to(torch.float64),
            torch.zeros((n_tok, c1 - c0), dtype=torch.float64, device=act.device),
        )
        mu_c = bulk.mean(dim=0)  # [c1 - c0]
        centered = bulk - mu_c.unsqueeze(0)
        mean_energy += float(torch.sum(mu_c * mu_c).item())
        var_energy += float((centered * centered).sum().item() / float(n_tok))

    rho_mean = float(mean_energy / max(var_energy, 1e-12))
    return {
        "rho_mean": rho_mean,
        "mean_bulk_sq_norm": float(mean_energy),
        "centered_bulk_var": float(var_energy),
    }


def compute_per_neuron_bot_q_energy_fp64(act: torch.Tensor, q: float) -> float:
    """Compute per-neuron bottom-q mean squared activation energy in fp64 (secondary F1_per_neuron).

    Matches `quantile_mean_sq_energy_fp32` (`hi = ceil(q * n_tok)` per column) with bounded memory.
    """
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    n_tok = int(a_2d.shape[0])
    hi = max(1, min(int(math.ceil(float(q) * n_tok)), n_tok))
    total_sq = 0.0
    col_chunk = 2048
    for c0 in range(0, d_mlp, col_chunk):
        c1 = min(c0 + col_chunk, d_mlp)
        abs_sorted = torch.sort(a_2d[:, c0:c1].abs(), dim=0).values[:hi]
        total_sq += float(abs_sorted.to(torch.float64).pow(2).sum().item())
    return float(total_sq / float(hi * d_mlp))


def compute_token_norm_spearman_diag(
    kl_cond_tok: np.ndarray,
    kl_zero_tok: np.ndarray,
    act_norm_tok: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-token Spearman correlation between (kl_cond_mean - kl_zero) and ||a_t||_2."""
    diff = np.asarray(kl_cond_tok, dtype=np.float64).reshape(-1) - np.asarray(kl_zero_tok, dtype=np.float64).reshape(-1)
    norms = np.asarray(act_norm_tok, dtype=np.float64).reshape(-1)
    if diff.shape != norms.shape or diff.size == 0:
        raise ValueError(f"Mismatched/empty diagnostic arrays: diff={diff.shape}, norms={norms.shape}")

    if np.all(diff == diff[0]) or np.all(norms == norms[0]):
        rho, pval = 0.0, 1.0
    else:
        res = spearmanr(diff, norms)
        rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    return {
        "spearman_r": rho,
        "spearman_p": pval,
        "n_tokens": int(diff.size),
        "mean_kl_cond_minus_zero": float(np.mean(diff)),
        "median_kl_cond_minus_zero": float(np.median(diff)),
        "frac_cond_gt_zero": float(np.mean(diff > 0.0)),
        "mean_act_l2_norm": float(np.mean(norms)),
    }


# ---------------------------------------------------------------------------
# Single-Checkpoint Pure-fp32 Evaluation (Streamed 1 Rotation at a Time)
# ---------------------------------------------------------------------------

def _summarize_over_rotations(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("vals must be non-empty")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_rotation": [float(x) for x in arr.tolist()],
    }


def summarize_checkpoint_e1(
    per_layer_results: Dict[str, Dict[str, Any]],
    val_loss: float,
    baseline_nll_per_seq: Sequence[float],
) -> Dict[str, Any]:
    """Aggregate per-layer and per-rotation E1 results into a checkpoint summary with across-rotation dispersion."""
    sorted_keys = sorted(per_layer_results.keys(), key=lambda x: int(x))
    rows = [per_layer_results[k] for k in sorted_keys]
    if not rows:
        raise ValueError("per_layer_results must be non-empty")
    k_rot = len(rows[0]["rotations"])

    mean_kl_nat_zero = float(np.mean([r["nat_zero"]["kl_mean"] for r in rows]))
    mean_kl_nat_cond = float(np.mean([r["nat_cond_mean"]["kl_mean"] for r in rows]))

    # Compute checkpoint-level metrics per rotation k to capture exact across-rotation SD & [min, max]
    per_k_kl_rot_zero: List[float] = []
    per_k_kl_rot_cond: List[float] = []
    per_k_kl_em_zero: List[float] = []
    per_k_kl_em_cond: List[float] = []

    per_k_mean_ron_zero: List[float] = []
    per_k_rom_zero: List[float] = []
    per_k_mean_ron_cond: List[float] = []
    per_k_rom_cond: List[float] = []
    per_k_mean_ron_em_zero: List[float] = []
    per_k_rom_em_zero: List[float] = []
    per_k_mean_ron_em_cond: List[float] = []
    per_k_rom_em_cond: List[float] = []

    per_k_f1_zero: List[float] = []
    per_k_f1_cond: List[float] = []
    per_k_f1_per_neuron: List[float] = []
    per_k_em_frac_zero: List[float] = []
    per_k_em_frac_cond: List[float] = []

    max_abs_frac_diff = 0.0
    max_identity_kl = 0.0
    max_ortho_err_fp64 = 0.0
    max_ortho_err_fp32 = 0.0
    max_em_rel_err_zero = 0.0
    max_em_rel_err_cond = 0.0

    for k in range(k_rot):
        rks = [r["rotations"][k] for r in rows]
        m_rot_z = float(np.mean([rk["rot_zero"]["kl_mean"] for rk in rks]))
        m_rot_c = float(np.mean([rk["rot_cond_mean"]["kl_mean"] for rk in rks]))
        m_em_z = float(np.mean([rk["rot_energy_matched_zero"]["kl_rot_energy_matched"] for rk in rks]))
        m_em_c = float(np.mean([rk["rot_energy_matched_cond_mean"]["kl_rot_energy_matched"] for rk in rks]))

        per_k_kl_rot_zero.append(m_rot_z)
        per_k_kl_rot_cond.append(m_rot_c)
        per_k_kl_em_zero.append(m_em_z)
        per_k_kl_em_cond.append(m_em_c)

        per_k_mean_ron_zero.append(float(np.mean([rk["rot_over_nat_zero"] for rk in rks])))
        per_k_rom_zero.append(float(m_rot_z / max(mean_kl_nat_zero, 1e-12)))

        per_k_mean_ron_cond.append(float(np.mean([rk["rot_over_nat_cond_mean"] for rk in rks])))
        per_k_rom_cond.append(float(m_rot_c / max(mean_kl_nat_cond, 1e-12)))

        per_k_mean_ron_em_zero.append(float(np.mean([rk["rot_energy_matched_zero"]["rot_over_nat_energy_matched"] for rk in rks])))
        per_k_rom_em_zero.append(float(m_em_z / max(mean_kl_nat_zero, 1e-12)))

        per_k_mean_ron_em_cond.append(float(np.mean([rk["rot_energy_matched_cond_mean"]["rot_over_nat_energy_matched"] for rk in rks])))
        per_k_rom_em_cond.append(float(m_em_c / max(mean_kl_nat_cond, 1e-12)))

        per_k_f1_zero.append(float(np.mean([rk["F1_global_removed_energy_zero"] for rk in rks])))
        per_k_f1_cond.append(float(np.mean([rk["F1_global_removed_energy_cond"] for rk in rks])))
        per_k_f1_per_neuron.append(float(np.mean([rk["F1_per_neuron"] for rk in rks])))
        per_k_em_frac_zero.append(float(np.mean([rk["rot_energy_matched_zero"]["actual_frac_rot_energy_matched"] for rk in rks])))
        per_k_em_frac_cond.append(float(np.mean([rk["rot_energy_matched_cond_mean"]["actual_frac_rot_energy_matched"] for rk in rks])))

        for rk in rks:
            max_abs_frac_diff = max(
                max_abs_frac_diff,
                abs(float(rk["frac_diff_zero"])),
                abs(float(rk["frac_diff_cond_mean"])),
            )
            max_identity_kl = max(max_identity_kl, float(rk["identity_control"]["kl_identity_control"]))
            max_ortho_err_fp64 = max(max_ortho_err_fp64, float(rk["identity_control"]["ortho_err_fp64"]))
            max_ortho_err_fp32 = max(max_ortho_err_fp32, float(rk["identity_control"]["ortho_err_fp32"]))
            max_em_rel_err_zero = max(max_em_rel_err_zero, float(rk["rot_energy_matched_zero"]["energy_rel_err"]))
            max_em_rel_err_cond = max(max_em_rel_err_cond, float(rk["rot_energy_matched_cond_mean"]["energy_rel_err"]))

    return {
        "val_loss": float(val_loss),
        "baseline_nll_per_seq": [float(x) for x in baseline_nll_per_seq],
        "n_layers": len(rows),
        "k_rotations": int(k_rot),
        "mean_kl_nat_zero": mean_kl_nat_zero,
        "mean_kl_nat_cond_mean": mean_kl_nat_cond,
        "mean_kl_rot_zero": _summarize_over_rotations(per_k_kl_rot_zero),
        "mean_kl_rot_cond_mean": _summarize_over_rotations(per_k_kl_rot_cond),
        "mean_kl_rot_energy_matched_zero": _summarize_over_rotations(per_k_kl_em_zero),
        "mean_kl_rot_energy_matched_cond_mean": _summarize_over_rotations(per_k_kl_em_cond),
        "mean_rot_over_nat_zero": _summarize_over_rotations(per_k_mean_ron_zero),
        "ratio_of_means_zero": _summarize_over_rotations(per_k_rom_zero),
        "mean_rot_over_nat_cond_mean": _summarize_over_rotations(per_k_mean_ron_cond),
        "ratio_of_means_cond_mean": _summarize_over_rotations(per_k_rom_cond),
        "mean_rot_over_nat_energy_matched_zero": _summarize_over_rotations(per_k_mean_ron_em_zero),
        "ratio_of_means_energy_matched_zero": _summarize_over_rotations(per_k_rom_em_zero),
        "mean_rot_over_nat_energy_matched_cond_mean": _summarize_over_rotations(per_k_mean_ron_em_cond),
        "ratio_of_means_energy_matched_cond_mean": _summarize_over_rotations(per_k_rom_em_cond),
        "F1_global_removed_energy_zero": _summarize_over_rotations(per_k_f1_zero),
        "F1_global_removed_energy_cond": _summarize_over_rotations(per_k_f1_cond),
        "F1_per_neuron": _summarize_over_rotations(per_k_f1_per_neuron),
        "actual_frac_rot_energy_matched_zero": _summarize_over_rotations(per_k_em_frac_zero),
        "actual_frac_rot_energy_matched_cond_mean": _summarize_over_rotations(per_k_em_frac_cond),
        "mean_rho_mean_nat": float(np.mean([r["rho_mean_nat"]["rho_mean"] for r in rows])),
        "gates": {
            "max_abs_frac_diff": float(max_abs_frac_diff),
            "frac_diff_gate_pass": bool(max_abs_frac_diff < EXACT_FRAC_DIFF_GATE),
            "max_identity_kl": float(max_identity_kl),
            "identity_kl_gate_pass": bool(max_identity_kl < IDENTITY_KL_GATE),
            "max_ortho_err_fp64": float(max_ortho_err_fp64),
            "max_ortho_err_fp32": float(max_ortho_err_fp32),
            "max_energy_matched_rel_err_zero": float(max_em_rel_err_zero),
            "max_energy_matched_rel_err_cond_mean": float(max_em_rel_err_cond),
        },
    }


@torch.inference_mode()
def evaluate_checkpoint_e1(
    adapter: MLPAdapter,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    eval_article_ids: Sequence[int],
    layers: Sequence[int],
    model_key: str,
    q: float = DEFAULT_Q,
    k_rotations: int = DEFAULT_K_ROTATIONS,
    batch_size: int = 8,
    seed: int = 42,
    device: Optional[torch.device] = None,
    compute_token_norm_diag: bool = False,
    identity_kl_gate: float = IDENTITY_KL_GATE,
) -> Dict[str, Any]:
    """Run hardened single-layer pure-fp32 Law 1 evaluation with K streamed fp64 Haar rotations.

    Pass 1a: unablated pass on `cal_ids` capturing exact fp32 activations `a_cal[l]`.
    Pass 1b: unablated pass on `eval_ids` capturing `a_eval[l]`, baseline logits, and baseline NLL.
    Pass 2: strictly ONE layer at a time, ONE rotation matrix `R_{l,k}` on GPU at a time:
      - Native exact-rank `zero` and `cond_mean` (fit on `cal_ids`, empty-bulk fallback 0.0).
      - For each `rot_k in 0..K-1`:
          1. Identity control `(a @ R^T) @ R` (hard assert `< identity_kl_gate`).
          2. Exact-rank `rot_zero` & `rot_cond_mean` (hard assert `|frac_nat - frac_rot| < 1e-4`).
          3. Exact energy-matched `rot_energy_matched_zero` & `rot_energy_matched_cond_mean`.
    """
    enforce_pure_fp32_env()

    if device is None:
        device = next(adapter.model.parameters()).device

    # Hard verify every floating-point model parameter is strictly fp32
    loaded_param_dtypes = sorted({
        str(p.dtype) for p in adapter.model.parameters() if p.is_floating_point()
    })
    assert loaded_param_dtypes == ["torch.float32"], (
        f"Pure fp32 gate failed: found parameter dtypes {loaded_param_dtypes}, expected ['torch.float32']"
    )

    cal_t = torch.as_tensor(cal_ids, dtype=torch.long)
    eval_t = torch.as_tensor(eval_ids, dtype=torch.long)
    if cal_t.ndim != 2 or cal_t.shape[1] < 2:
        raise ValueError(f"cal_ids must be 2D [N_cal, T>=2], got {tuple(cal_t.shape)}")
    if eval_t.ndim != 2 or eval_t.shape[1] < 2:
        raise ValueError(f"eval_ids must be 2D [N_eval, T>=2], got {tuple(eval_t.shape)}")
    if len(eval_article_ids) != int(eval_t.shape[0]):
        raise ValueError(
            f"eval_article_ids length ({len(eval_article_ids)}) != eval_ids batch ({int(eval_t.shape[0])})"
        )

    n_cal, seq_len_cal = int(cal_t.shape[0]), int(cal_t.shape[1])
    n_eval, seq_len_eval = int(eval_t.shape[0]), int(eval_t.shape[1])
    d_mlp = int(adapter.d_mlp)
    layers_list = [int(l) for l in layers]
    eval_art_list = [int(x) for x in eval_article_ids]

    # Disable KV cache on HuggingFace CausalLMs during pure scoring passes to save VRAM & time
    _fwd_params = inspect.signature(adapter.model.forward).parameters
    _fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in _fwd_params else {}

    # Pass 1a: Capture exact unablated fp32 activations on cal_ids
    a_cal_by_layer_cpu: Dict[int, torch.Tensor] = {}
    cal_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_list}
    for start in range(0, n_cal, batch_size):
        b_ids = cal_t[start : start + batch_size].to(device)
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for lyr in layers_list:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured[l_key] = args[0].detach().to(dtype=torch.float32, device="cpu")
                return _hook
            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_cap(lyr)))
        try:
            adapter.model(input_ids=b_ids, **_fwd_kwargs)
        finally:
            for h in handles:
                h.remove()
        for lyr in layers_list:
            cal_chunks[lyr].append(captured[lyr])
        del captured

    for lyr in layers_list:
        a_cal_by_layer_cpu[lyr] = torch.cat(cal_chunks[lyr], dim=0).contiguous()
        cal_chunks[lyr].clear()

    # Pass 1b: Capture exact unablated fp32 activations + baseline logits + per-seq NLL on eval_ids
    a_eval_by_layer_cpu: Dict[int, torch.Tensor] = {}
    eval_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_list}
    baseline_logits_cpu: List[torch.Tensor] = []
    baseline_nll_per_seq: List[float] = []
    baseline_nll_sum = 0.0
    total_pred_tokens = 0

    for start in range(0, n_eval, batch_size):
        b_ids = eval_t[start : start + batch_size].to(device)
        captured = {}
        handles = []
        for lyr in layers_list:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured[l_key] = args[0].detach().to(dtype=torch.float32, device="cpu")
                return _hook
            handles.append(adapter._down_proj_module(lyr).register_forward_pre_hook(_make_cap(lyr)))
        try:
            out = adapter.model(input_ids=b_ids, **_fwd_kwargs)
        finally:
            for h in handles:
                h.remove()

        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = b_ids[:, 1:].contiguous()
        nll_tok = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.shape)
        baseline_nll_per_seq.extend(nll_tok.to(torch.float64).mean(dim=1).cpu().tolist())
        baseline_nll_sum += float(nll_tok.to(torch.float64).sum().item())
        total_pred_tokens += int(shift_labels.numel())
        baseline_logits_cpu.append(shift_logits.cpu())

        for lyr in layers_list:
            eval_chunks[lyr].append(captured[lyr])
        del captured, out, logits, shift_logits, nll_tok

    for lyr in layers_list:
        a_eval_by_layer_cpu[lyr] = torch.cat(eval_chunks[lyr], dim=0).contiguous()
        eval_chunks[lyr].clear()

    val_loss = float(baseline_nll_sum / max(total_pred_tokens, 1))

    # Helper to run ONE single-layer hooked pass over eval_ids
    def _run_eval_pass(
        down_mod: torch.nn.Module,
        hook_fn_builder,
        return_per_tok_kl: bool = False,
    ) -> Dict[str, Any]:
        kl_per_seq_list: List[float] = []
        nll_per_seq_list: List[float] = []
        kl_tok_batches: List[np.ndarray] = []
        kl_sum = 0.0
        kl_max_tok = 0.0
        nll_sum = 0.0

        for b_i, start in enumerate(range(0, n_eval, batch_size)):
            end = min(start + batch_size, n_eval)
            b_ids = eval_t[start:end].to(device)
            hook_fn = hook_fn_builder(start, end)
            handle = down_mod.register_forward_pre_hook(hook_fn)
            try:
                out = adapter.model(input_ids=b_ids, **_fwd_kwargs)
            finally:
                handle.remove()

            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = b_ids[:, 1:].contiguous()

            nll_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.shape)
            nll_per_seq_list.extend(nll_tok.to(torch.float64).mean(dim=1).cpu().tolist())
            nll_sum += float(nll_tok.to(torch.float64).sum().item())

            base_l = baseline_logits_cpu[b_i].to(device=device)
            kl_tok = kl_div_from_logits_exact_fp64(base_l, shift_logits)
            kl_per_seq_list.extend(kl_tok.mean(dim=1).cpu().tolist())
            kl_sum += float(kl_tok.sum().item())
            batch_max = float(kl_tok.max().item())
            if batch_max > kl_max_tok:
                kl_max_tok = batch_max
            if return_per_tok_kl:
                kl_tok_batches.append(kl_tok.cpu().numpy())

            del out, logits, shift_logits, base_l, kl_tok, nll_tok

        abl_nll = float(nll_sum / max(total_pred_tokens, 1))
        delta_pct_nll = float(100.0 * (abl_nll - val_loss) / max(val_loss, 1e-12))
        kl_mean = float(kl_sum / max(total_pred_tokens, 1))
        res: Dict[str, Any] = {
            "kl_mean": kl_mean,
            "kl_max_tok": float(kl_max_tok),
            "kl_per_seq": kl_per_seq_list,
            "abl_nll": abl_nll,
            "nll_per_seq": nll_per_seq_list,
            "delta_pct_nll": delta_pct_nll,
        }
        if return_per_tok_kl:
            res["_kl_per_tok"] = np.concatenate(kl_tok_batches, axis=0)
        return res

    # Pass 2: Evaluate strictly ONE layer at a time, ONE rotation matrix on GPU at a time
    per_layer_results: Dict[str, Dict[str, Any]] = {}
    pooled_diag_cond: List[np.ndarray] = []
    pooled_diag_zero: List[np.ndarray] = []
    pooled_diag_norm: List[np.ndarray] = []

    for lyr in layers_list:
        down_mod = adapter._down_proj_module(lyr)
        a_cal_cpu = a_cal_by_layer_cpu[lyr]
        a_eval_cpu = a_eval_by_layer_cpu[lyr]

        # 1. Native calibration on cal_ids -> mu_nat_cond (empty-bulk fallback 0.0) & tau_cal_nat
        a_cal_dev = a_cal_cpu.to(device=device, dtype=torch.float32)
        mask_cal_nat, tau_cal_nat, frac_cal_nat, _ = build_exact_rank_mask(
            a_cal_dev.abs(),
            q=float(q),
            tie_seed=derive_tie_seed("cal_nat", model_key, lyr, -1, seed),
        )
        mu_nat_dev, n_empty_nat_cal = compute_cond_bulk_mean_fp32(a_cal_dev, mask_cal_nat)
        del a_cal_dev, mask_cal_nat

        # 2. Native exact-rank mask on eval_ids + energies + rho_mean + per-neuron F1 numerator
        a_eval_dev = a_eval_cpu.to(device=device, dtype=torch.float32)
        cal_tau_eval_frac_nat = float((a_eval_dev.abs() < tau_cal_nat).to(torch.float32).mean().item())
        cal_tau_drift_nat = float(cal_tau_eval_frac_nat - float(q))

        mask_eval_nat_dev, tau_eval_nat, frac_eval_nat, ties_eval_nat = build_exact_rank_mask(
            a_eval_dev.abs(),
            q=float(q),
            tie_seed=derive_tie_seed("eval_nat", model_key, lyr, -1, seed),
        )
        e_nat_zero_sum, e_nat_zero_mean = compute_masked_energy_fp64(a_eval_dev, mask_eval_nat_dev, center=None)
        e_nat_cond_sum, e_nat_cond_mean = compute_masked_energy_fp64(a_eval_dev, mask_eval_nat_dev, center=mu_nat_dev)
        rho_mean_nat = compute_rho_mean_from_mask_fp64(a_eval_dev, mask_eval_nat_dev)
        e_nat_per_neuron = compute_per_neuron_bot_q_energy_fp64(a_eval_dev, q=float(q))

        act_norm_tok_np: Optional[np.ndarray] = None
        if compute_token_norm_diag:
            act_norm_tok_np = (
                torch.linalg.norm(a_eval_dev[:, :-1, :].to(torch.float64), dim=-1).cpu().numpy()
            )

        mask_eval_nat_cpu = mask_eval_nat_dev.cpu()
        del a_eval_dev, mask_eval_nat_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Run Native Zero and Native Cond-Mean forward passes
        def _nat_zero_builder(s: int, e: int):
            m_b = mask_eval_nat_cpu[s:e].to(device=device)
            def _hook(_mod, args):
                a = args[0]
                a32 = a.to(torch.float32)
                a_new = torch.where(m_b, torch.zeros_like(a32), a32)
                return (a_new.to(dtype=a.dtype),) + args[1:]
            return _hook

        def _nat_cond_builder(s: int, e: int):
            m_b = mask_eval_nat_cpu[s:e].to(device=device)
            mu_b = mu_nat_dev.view(1, 1, -1)
            def _hook(_mod, args):
                a = args[0]
                a32 = a.to(torch.float32)
                a_new = torch.where(m_b, mu_b.expand_as(a32), a32)
                return (a_new.to(dtype=a.dtype),) + args[1:]
            return _hook

        nat_zero_res = _run_eval_pass(down_mod, _nat_zero_builder, return_per_tok_kl=compute_token_norm_diag)
        nat_cond_res = _run_eval_pass(down_mod, _nat_cond_builder, return_per_tok_kl=compute_token_norm_diag)

        layer_token_norm_diag: Optional[Dict[str, Any]] = None
        if compute_token_norm_diag and act_norm_tok_np is not None:
            kl_zero_tok = nat_zero_res.pop("_kl_per_tok")
            kl_cond_tok = nat_cond_res.pop("_kl_per_tok")
            layer_token_norm_diag = compute_token_norm_spearman_diag(
                kl_cond_tok=kl_cond_tok,
                kl_zero_tok=kl_zero_tok,
                act_norm_tok=act_norm_tok_np,
            )
            pooled_diag_cond.append(kl_cond_tok.reshape(-1))
            pooled_diag_zero.append(kl_zero_tok.reshape(-1))
            pooled_diag_norm.append(act_norm_tok_np.reshape(-1))

        del mask_eval_nat_cpu, mu_nat_dev

        kl_nat_zero = float(nat_zero_res["kl_mean"])
        kl_nat_cond = float(nat_cond_res["kl_mean"])

        # 4. Stream K Haar rotations strictly ONE matrix at a time
        rot_entries: List[Dict[str, Any]] = []
        for rot_k in range(int(k_rotations)):
            rot_seed = derive_rotation_seed(model_key, lyr, rot_k, seed)
            R_dev, ortho_err_fp64, ortho_err_fp32 = generate_haar_orthogonal_fp64_to_fp32(
                d=d_mlp, rot_seed=rot_seed, device=device
            )

            # 4a. Identity control: (a @ R^T) @ R, 0 elements ablated
            def _identity_builder(_s: int, _e: int):
                def _hook(_mod, args):
                    a = args[0]
                    a32 = a.to(torch.float32)
                    a_rt = torch.matmul(torch.matmul(a32, R_dev.t()), R_dev)
                    return (a_rt.to(dtype=a.dtype),) + args[1:]
                return _hook

            id_res = _run_eval_pass(down_mod, _identity_builder, return_per_tok_kl=False)
            kl_identity = float(id_res["kl_mean"])
            assert kl_identity < float(identity_kl_gate), (
                f"Identity control gate FAILED for {model_key} L={lyr} rot_k={rot_k}: "
                f"kl_identity_control={kl_identity:.3e} >= {identity_kl_gate:.1e} "
                f"(ortho_fp64={ortho_err_fp64:.3e}, ortho_fp32={ortho_err_fp32:.3e})"
            )

            # 4b. Fit conditional bulk mean mu_rot_k strictly on cal_ids
            a_cal_dev = a_cal_cpu.to(device=device, dtype=torch.float32)
            z_cal_dev = torch.matmul(a_cal_dev, R_dev.t())
            del a_cal_dev
            mask_cal_rot, tau_cal_rot, frac_cal_rot, _ = build_exact_rank_mask(
                z_cal_dev.abs(),
                q=float(q),
                tie_seed=derive_tie_seed("cal_rot", model_key, lyr, rot_k, seed),
            )
            mu_rot_dev, n_empty_rot_cal = compute_cond_bulk_mean_fp32(z_cal_dev, mask_cal_rot)
            del z_cal_dev, mask_cal_rot

            # 4c. Exact-rank mask + energy-matched masks + F1 + rho_mean on eval_ids
            a_eval_dev = a_eval_cpu.to(device=device, dtype=torch.float32)
            z_eval_dev = torch.matmul(a_eval_dev, R_dev.t())
            del a_eval_dev

            cal_tau_eval_frac_rot = float((z_eval_dev.abs() < tau_cal_rot).to(torch.float32).mean().item())
            cal_tau_drift_rot = float(cal_tau_eval_frac_rot - float(q))

            mask_rot_eval_dev, tau_rot_eval, frac_rot_eval, ties_rot_eval = build_exact_rank_mask(
                z_eval_dev.abs(),
                q=float(q),
                tie_seed=derive_tie_seed("eval_rot", model_key, lyr, rot_k, seed),
            )
            assert abs(frac_eval_nat - frac_rot_eval) < EXACT_FRAC_DIFF_GATE, (
                f"Exact rank-matched frac gate FAILED at L={lyr} rot_k={rot_k}: "
                f"nat={frac_eval_nat:.8f}, rot={frac_rot_eval:.8f}, diff={abs(frac_eval_nat - frac_rot_eval):.3e}"
            )

            e_rot_zero_sum, e_rot_zero_mean = compute_masked_energy_fp64(z_eval_dev, mask_rot_eval_dev, center=None)
            e_rot_cond_sum, e_rot_cond_mean = compute_masked_energy_fp64(z_eval_dev, mask_rot_eval_dev, center=mu_rot_dev)
            f1_glob_zero = float(e_nat_zero_mean / max(e_rot_zero_mean, 1e-12))
            f1_glob_cond = float(e_nat_cond_mean / max(e_rot_cond_mean, 1e-12))
            e_rot_per_neuron = compute_per_neuron_bot_q_energy_fp64(z_eval_dev, q=float(q))
            f1_per_neuron = float(e_nat_per_neuron / max(e_rot_per_neuron, 1e-12))
            rho_mean_rot = compute_rho_mean_from_mask_fp64(z_eval_dev, mask_rot_eval_dev)

            mask_rot_eval_cpu = mask_rot_eval_dev.cpu()
            del mask_rot_eval_dev

            # Energy-matched rotated masks for zero and cond_mean (verified in exact fp64).
            # BOTH zero and cond_mean ALWAYS sort ascending by |z| (matching count-matched
            # ablation and E2), summing z^2 or (z - mu_rot)^2 in that ascending |z| order.
            z_abs_dev = z_eval_dev.abs()
            e_elem_zero = z_eval_dev.pow(2)
            mask_em_zero_dev, k_em_zero, frac_em_zero, _, _ = build_energy_matched_mask(
                e_elem_zero,
                target_energy=e_nat_zero_sum,
                tie_seed=derive_tie_seed("em_zero", model_key, lyr, rot_k, seed),
                sort_key_tensor=z_abs_dev,
            )
            ach_em_zero, _ = compute_masked_energy_fp64(z_eval_dev, mask_em_zero_dev, center=None)
            rel_err_em_zero = float(abs(ach_em_zero - e_nat_zero_sum) / max(e_nat_zero_sum, 1e-12))
            mask_em_zero_cpu = mask_em_zero_dev.cpu()
            del e_elem_zero, mask_em_zero_dev

            e_elem_cond = (z_eval_dev - mu_rot_dev.view(1, 1, -1)).pow(2)
            mask_em_cond_dev, k_em_cond, frac_em_cond, _, _ = build_energy_matched_mask(
                e_elem_cond,
                target_energy=e_nat_cond_sum,
                tie_seed=derive_tie_seed("em_cond", model_key, lyr, rot_k, seed),
                sort_key_tensor=z_abs_dev,
            )
            ach_em_cond, _ = compute_masked_energy_fp64(z_eval_dev, mask_em_cond_dev, center=mu_rot_dev)
            rel_err_em_cond = float(abs(ach_em_cond - e_nat_cond_sum) / max(e_nat_cond_sum, 1e-12))
            mask_em_cond_cpu = mask_em_cond_dev.cpu()
            del e_elem_cond, mask_em_cond_dev, z_abs_dev, z_eval_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # 4d. Forward passes for rotated zero, cond_mean, energy-matched zero, energy-matched cond_mean
            def _make_rot_hook_builder(mask_cpu: torch.Tensor, mode: Literal["zero", "cond_mean"]):
                def _builder(s: int, e: int):
                    m_b = mask_cpu[s:e].to(device=device)
                    mu_b = mu_rot_dev.view(1, 1, -1) if mode == "cond_mean" else None
                    def _hook(_mod, args):
                        a = args[0]
                        a32 = a.to(torch.float32)
                        z = torch.matmul(a32, R_dev.t())
                        if mode == "zero":
                            z_new = torch.where(m_b, torch.zeros_like(z), z)
                        else:
                            assert mu_b is not None
                            z_new = torch.where(m_b, mu_b.expand_as(z), z)
                        a_back = torch.matmul(z_new, R_dev)
                        return (a_back.to(dtype=a.dtype),) + args[1:]
                    return _hook
                return _builder

            rot_zero_res = _run_eval_pass(down_mod, _make_rot_hook_builder(mask_rot_eval_cpu, "zero"))
            rot_cond_res = _run_eval_pass(down_mod, _make_rot_hook_builder(mask_rot_eval_cpu, "cond_mean"))
            em_zero_res = _run_eval_pass(down_mod, _make_rot_hook_builder(mask_em_zero_cpu, "zero"))
            em_cond_res = _run_eval_pass(down_mod, _make_rot_hook_builder(mask_em_cond_cpu, "cond_mean"))

            del R_dev, mu_rot_dev, mask_rot_eval_cpu, mask_em_zero_cpu, mask_em_cond_cpu
            if device.type == "cuda":
                torch.cuda.empty_cache()

            kl_rot_zero = float(rot_zero_res["kl_mean"])
            kl_rot_cond = float(rot_cond_res["kl_mean"])
            kl_em_zero = float(em_zero_res["kl_mean"])
            kl_em_cond = float(em_cond_res["kl_mean"])

            rot_entries.append({
                "rot_k": int(rot_k),
                "rot_seed": int(rot_seed),
                "identity_control": {
                    "kl_identity_control": kl_identity,
                    "kl_identity_control_max_tok": float(id_res["kl_max_tok"]),
                    "ortho_err_fp64": float(ortho_err_fp64),
                    "ortho_err_fp32": float(ortho_err_fp32),
                    "gate_pass": bool(kl_identity < float(identity_kl_gate)),
                },
                "cal_tau_diag": {
                    "tau_cal_rot": float(tau_cal_rot),
                    "frac_cal_rot": float(frac_cal_rot),
                    "cal_tau_eval_frac_rot": float(cal_tau_eval_frac_rot),
                    "cal_tau_drift_rot": float(cal_tau_drift_rot),
                    "cal_tau_nat_minus_rot_drift": float(cal_tau_eval_frac_nat - cal_tau_eval_frac_rot),
                    "n_empty_bulk_neurons_cal": int(n_empty_rot_cal),
                },
                "rot_zero": {
                    **rot_zero_res,
                    "actual_frac": float(frac_rot_eval),
                    "tau_eval": float(tau_rot_eval),
                    "n_boundary_ties": int(ties_rot_eval),
                    "removed_energy_sum": float(e_rot_zero_sum),
                    "removed_energy_mean": float(e_rot_zero_mean),
                },
                "rot_cond_mean": {
                    **rot_cond_res,
                    "actual_frac": float(frac_rot_eval),
                    "tau_eval": float(tau_rot_eval),
                    "n_boundary_ties": int(ties_rot_eval),
                    "removed_energy_sum": float(e_rot_cond_sum),
                    "removed_energy_mean": float(e_rot_cond_mean),
                    "n_empty_bulk_neurons_cal": int(n_empty_rot_cal),
                },
                "rot_energy_matched_zero": {
                    "kl_rot_energy_matched": kl_em_zero,
                    "kl_max_tok": float(em_zero_res["kl_max_tok"]),
                    "kl_per_seq": em_zero_res["kl_per_seq"],
                    "abl_nll": float(em_zero_res["abl_nll"]),
                    "nll_per_seq": em_zero_res["nll_per_seq"],
                    "delta_pct_nll": float(em_zero_res["delta_pct_nll"]),
                    "k_energy": int(k_em_zero),
                    "actual_frac_rot_energy_matched": float(frac_em_zero),
                    "target_energy": float(e_nat_zero_sum),
                    "achieved_energy": float(ach_em_zero),
                    "energy_rel_err": float(rel_err_em_zero),
                    "rot_over_nat_energy_matched": float(kl_em_zero / max(kl_nat_zero, 1e-12)),
                },
                "rot_energy_matched_cond_mean": {
                    "kl_rot_energy_matched": kl_em_cond,
                    "kl_max_tok": float(em_cond_res["kl_max_tok"]),
                    "kl_per_seq": em_cond_res["kl_per_seq"],
                    "abl_nll": float(em_cond_res["abl_nll"]),
                    "nll_per_seq": em_cond_res["nll_per_seq"],
                    "delta_pct_nll": float(em_cond_res["delta_pct_nll"]),
                    "k_energy": int(k_em_cond),
                    "actual_frac_rot_energy_matched": float(frac_em_cond),
                    "target_energy": float(e_nat_cond_sum),
                    "achieved_energy": float(ach_em_cond),
                    "energy_rel_err": float(rel_err_em_cond),
                    "rot_over_nat_energy_matched": float(kl_em_cond / max(kl_nat_cond, 1e-12)),
                },
                "frac_diff_zero": float(frac_eval_nat - frac_rot_eval),
                "frac_diff_cond_mean": float(frac_eval_nat - frac_rot_eval),
                "rot_over_nat_zero": float(kl_rot_zero / max(kl_nat_zero, 1e-12)),
                "rot_over_nat_cond_mean": float(kl_rot_cond / max(kl_nat_cond, 1e-12)),
                "F1_global_removed_energy_zero": f1_glob_zero,
                "F1_global_removed_energy_cond": f1_glob_cond,
                "F1_per_neuron": f1_per_neuron,
                "rho_mean_rot": rho_mean_rot,
            })

        # Free layer activations on CPU as soon as layer completes
        del a_cal_by_layer_cpu[lyr], a_eval_by_layer_cpu[lyr]

        layer_summary = {
            "rot_over_nat_zero": _summarize_over_rotations([r["rot_over_nat_zero"] for r in rot_entries]),
            "rot_over_nat_cond_mean": _summarize_over_rotations([r["rot_over_nat_cond_mean"] for r in rot_entries]),
            "rot_over_nat_energy_matched_zero": _summarize_over_rotations(
                [r["rot_energy_matched_zero"]["rot_over_nat_energy_matched"] for r in rot_entries]
            ),
            "rot_over_nat_energy_matched_cond_mean": _summarize_over_rotations(
                [r["rot_energy_matched_cond_mean"]["rot_over_nat_energy_matched"] for r in rot_entries]
            ),
            "F1_global_removed_energy_zero": _summarize_over_rotations(
                [r["F1_global_removed_energy_zero"] for r in rot_entries]
            ),
            "F1_global_removed_energy_cond": _summarize_over_rotations(
                [r["F1_global_removed_energy_cond"] for r in rot_entries]
            ),
            "F1_per_neuron": _summarize_over_rotations([r["F1_per_neuron"] for r in rot_entries]),
            "actual_frac_rot_energy_matched_zero": _summarize_over_rotations(
                [r["rot_energy_matched_zero"]["actual_frac_rot_energy_matched"] for r in rot_entries]
            ),
            "actual_frac_rot_energy_matched_cond_mean": _summarize_over_rotations(
                [r["rot_energy_matched_cond_mean"]["actual_frac_rot_energy_matched"] for r in rot_entries]
            ),
        }

        per_layer_results[str(lyr)] = {
            "layer": int(lyr),
            "q_target": float(q),
            "val_loss": val_loss,
            "cal_tau_diag": {
                "tau_cal_nat": float(tau_cal_nat),
                "frac_cal_nat": float(frac_cal_nat),
                "cal_tau_eval_frac_nat": float(cal_tau_eval_frac_nat),
                "cal_tau_drift_nat": float(cal_tau_drift_nat),
                "n_empty_bulk_neurons_cal": int(n_empty_nat_cal),
            },
            "nat_zero": {
                **nat_zero_res,
                "actual_frac": float(frac_eval_nat),
                "tau_eval": float(tau_eval_nat),
                "n_boundary_ties": int(ties_eval_nat),
                "removed_energy_sum": float(e_nat_zero_sum),
                "removed_energy_mean": float(e_nat_zero_mean),
            },
            "nat_cond_mean": {
                **nat_cond_res,
                "actual_frac": float(frac_eval_nat),
                "tau_eval": float(tau_eval_nat),
                "n_boundary_ties": int(ties_eval_nat),
                "removed_energy_sum": float(e_nat_cond_sum),
                "removed_energy_mean": float(e_nat_cond_mean),
                "n_empty_bulk_neurons_cal": int(n_empty_nat_cal),
            },
            "rho_mean_nat": rho_mean_nat,
            "e_nat_per_neuron_bot_q": float(e_nat_per_neuron),
            "rotations": rot_entries,
            "layer_summary": layer_summary,
            "token_norm_spearman_diag": layer_token_norm_diag,
        }

    del baseline_logits_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    checkpoint_summary = summarize_checkpoint_e1(
        per_layer_results=per_layer_results,
        val_loss=val_loss,
        baseline_nll_per_seq=baseline_nll_per_seq,
    )

    pooled_token_norm_diag: Optional[Dict[str, Any]] = None
    if compute_token_norm_diag and pooled_diag_cond:
        pooled_token_norm_diag = compute_token_norm_spearman_diag(
            kl_cond_tok=np.concatenate(pooled_diag_cond, axis=0),
            kl_zero_tok=np.concatenate(pooled_diag_zero, axis=0),
            act_norm_tok=np.concatenate(pooled_diag_norm, axis=0),
        )

    return {
        "q": float(q),
        "k_rotations": int(k_rotations),
        "n_cal": n_cal,
        "n_eval": n_eval,
        "seq_len_cal": seq_len_cal,
        "seq_len_eval": seq_len_eval,
        "eval_article_ids": eval_art_list,
        "loaded_param_dtypes": loaded_param_dtypes,
        "val_loss": val_loss,
        "layers": per_layer_results,
        "checkpoint_mean": checkpoint_summary,
        "pooled_token_norm_spearman_diag": pooled_token_norm_diag,
    }


# ---------------------------------------------------------------------------
# Article-Cluster Paired Bootstrap (B = 10,000) with Peak Reselection
# ---------------------------------------------------------------------------

def _summarize_boot_samples(
    samples: np.ndarray,
    point: float,
    alpha: float,
) -> Dict[str, float]:
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return {
        "point": float(point),
        "ci_low": lo,
        "ci_high": hi,
        "boot_mean": float(np.mean(samples)),
        "boot_median": float(np.median(samples)),
        "boot_sd": float(np.std(samples, ddof=1)) if samples.size > 1 else 0.0,
    }


def article_cluster_paired_bootstrap(
    checkpoints: Sequence[str],
    eval_article_ids: Sequence[int],
    ckpt_shards: Dict[str, Dict[str, Any]],
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired article-cluster bootstrap (B=10,000) across checkpoints with peak reselection inside every draw.

    Every bootstrap draw resamples the unique Wikipedia articles with replacement using a
    SINGLE shared multinomial cluster weight vector across all checkpoints, layers, rotations,
    and native-vs-rotated conditions. For `peak/step0` and `peak/final`, the peak checkpoint
    is reselected via `argmax_c` INSIDE every bootstrap draw (preventing selection-bias inflation).
    """
    ckpts = list(checkpoints)
    if not ckpts:
        raise ValueError("checkpoints must be non-empty")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    art_ids = np.asarray(eval_article_ids, dtype=np.int64)
    if art_ids.ndim != 1 or art_ids.size == 0:
        raise ValueError("eval_article_ids must be a non-empty 1D sequence")
    n_blocks = int(art_ids.size)

    unique_articles, inv = np.unique(art_ids, return_inverse=True)
    n_clusters = int(unique_articles.size)
    cluster_sizes = np.bincount(inv, minlength=n_clusters).astype(np.float64)  # [G]

    def _cluster_sum(vec: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float64)
        if arr.shape != (n_blocks,):
            raise ValueError(f"Expected per-block vector of length {n_blocks}, got {arr.shape}")
        return np.bincount(inv, weights=arr, minlength=n_clusters).astype(np.float64)

    # Extract per-checkpoint, per-layer cluster sums [C, L, G] for all 6 KL families + val_loss [C, G]
    first_layers = sorted(ckpt_shards[ckpts[0]]["layers"].keys(), key=lambda x: int(x))
    n_ckpts = len(ckpts)
    n_layers = len(first_layers)

    nat_zero_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    nat_cond_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    rot_zero_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    rot_cond_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    em_zero_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    em_cond_cs = np.zeros((n_ckpts, n_layers, n_clusters), dtype=np.float64)
    nll_base_cs = np.zeros((n_ckpts, n_clusters), dtype=np.float64)

    for c_i, ckpt in enumerate(ckpts):
        shard = ckpt_shards[ckpt]
        if "eval_article_ids" in shard:
            assert list(shard["eval_article_ids"]) == art_ids.tolist(), (
                f"Article ID alignment mismatch in shard {ckpt}"
            )
        nll_vec = shard["checkpoint_mean"]["baseline_nll_per_seq"]
        nll_base_cs[c_i] = _cluster_sum(nll_vec)
        for l_i, l_key in enumerate(first_layers):
            lyr_d = shard["layers"][l_key]
            nat_zero_cs[c_i, l_i] = _cluster_sum(lyr_d["nat_zero"]["kl_per_seq"])
            nat_cond_cs[c_i, l_i] = _cluster_sum(lyr_d["nat_cond_mean"]["kl_per_seq"])

            rots = lyr_d["rotations"]
            rot_z_mean_k = np.mean([r["rot_zero"]["kl_per_seq"] for r in rots], axis=0)
            rot_c_mean_k = np.mean([r["rot_cond_mean"]["kl_per_seq"] for r in rots], axis=0)
            em_z_mean_k = np.mean([r["rot_energy_matched_zero"]["kl_per_seq"] for r in rots], axis=0)
            em_c_mean_k = np.mean([r["rot_energy_matched_cond_mean"]["kl_per_seq"] for r in rots], axis=0)

            rot_zero_cs[c_i, l_i] = _cluster_sum(rot_z_mean_k)
            rot_cond_cs[c_i, l_i] = _cluster_sum(rot_c_mean_k)
            em_zero_cs[c_i, l_i] = _cluster_sum(em_z_mean_k)
            em_cond_cs[c_i, l_i] = _cluster_sum(em_c_mean_k)

    # Observed point estimates using unit cluster weights (exact corpus mean)
    ones_g = np.ones(n_clusters, dtype=np.float64)
    denom_obs = float(np.dot(ones_g, cluster_sizes))

    def _eval_ratios_from_weights(
        W: np.ndarray,  # [B, G]
        num_cs: np.ndarray,  # [C, L, G]
        den_cs: np.ndarray,  # [C, L, G]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean_layer_ron [B, C], ratio_of_means [B, C], mean_num_kl [B, C], mean_den_kl [B, C])."""
        denom_b = W @ cluster_sizes  # [B]
        # einsum: [B, G] x [C, L, G] -> [B, C, L]
        num_sum = np.einsum("bg,clg->bcl", W, num_cs, optimize=True)
        den_sum = np.einsum("bg,clg->bcl", W, den_cs, optimize=True)
        layer_ratios = num_sum / np.maximum(den_sum, 1e-12 * denom_b[:, None, None])
        mean_layer_ron = np.mean(layer_ratios, axis=2)  # [B, C]

        mean_num_kl = np.mean(num_sum, axis=2) / denom_b[:, None]  # [B, C]
        mean_den_kl = np.mean(den_sum, axis=2) / denom_b[:, None]  # [B, C]
        ratio_of_means = mean_num_kl / np.maximum(mean_den_kl, 1e-12)  # [B, C]
        return mean_layer_ron, ratio_of_means, mean_num_kl, mean_den_kl

    # Generate all B paired article-cluster weight vectors in one deterministic draw
    rng = np.random.default_rng(int(seed))
    p_cluster = np.full(n_clusters, 1.0 / float(n_clusters), dtype=np.float64)
    W_all = rng.multinomial(n_clusters, p_cluster, size=int(n_boot)).astype(np.float64)  # [B, G]

    # Val loss bootstrap CIs per checkpoint
    denom_all = W_all @ cluster_sizes  # [B]
    val_loss_boot = (W_all @ nll_base_cs.T) / denom_all[:, None]  # [B, C]
    val_loss_obs = (ones_g @ nll_base_cs.T) / denom_obs  # [C]
    val_loss_cis = {
        ckpts[c_i]: _summarize_boot_samples(val_loss_boot[:, c_i], float(val_loss_obs[c_i]), alpha=alpha)
        for c_i in range(n_ckpts)
    }

    families = {
        "zero": (rot_zero_cs, nat_zero_cs),
        "cond_mean": (rot_cond_cs, nat_cond_cs),
        "energy_matched_zero": (em_zero_cs, nat_zero_cs),
        "energy_matched_cond_mean": (em_cond_cs, nat_cond_cs),
    }

    def _build_curve_bootstrap(
        boot_mat: np.ndarray,  # [B, C]
        obs_vec: np.ndarray,  # [C]
    ) -> Dict[str, Any]:
        by_ckpt = {
            ckpts[c_i]: _summarize_boot_samples(boot_mat[:, c_i], float(obs_vec[c_i]), alpha=alpha)
            for c_i in range(n_ckpts)
        }
        obs_peak_idx = int(np.argmax(obs_vec))
        obs_peak_val = float(obs_vec[obs_peak_idx])
        obs_step0_val = float(obs_vec[0])
        obs_final_val = float(obs_vec[-1])

        obs_peak_over_step0 = float(obs_peak_val / max(obs_step0_val, 1e-12))
        obs_peak_over_final = float(obs_peak_val / max(obs_final_val, 1e-12))
        obs_peak_minus_step0 = float(obs_peak_val - obs_step0_val)
        obs_peak_minus_final = float(obs_peak_val - obs_final_val)

        # Reselect peak checkpoint INSIDE every bootstrap draw b
        boot_peak_idx = np.argmax(boot_mat, axis=1)  # [B]
        boot_peak_val = boot_mat[np.arange(n_boot), boot_peak_idx]  # [B]
        boot_step0_val = boot_mat[:, 0]
        boot_final_val = boot_mat[:, -1]

        reselected_p_over_s0 = boot_peak_val / np.maximum(boot_step0_val, 1e-12)
        reselected_p_over_fin = boot_peak_val / np.maximum(boot_final_val, 1e-12)
        reselected_p_minus_s0 = boot_peak_val - boot_step0_val
        reselected_p_minus_fin = boot_peak_val - boot_final_val

        # Fixed-observed-peak companion (diagnostic without max() >= 1 floor)
        fixed_peak_val = boot_mat[:, obs_peak_idx]
        fixed_p_over_s0 = fixed_peak_val / np.maximum(boot_step0_val, 1e-12)
        fixed_p_over_fin = fixed_peak_val / np.maximum(boot_final_val, 1e-12)

        peak_freq = {
            ckpts[c_i]: float(np.mean(boot_peak_idx == c_i))
            for c_i in range(n_ckpts)
        }

        return {
            "by_checkpoint": by_ckpt,
            "step0_ckpt": ckpts[0],
            "final_ckpt": ckpts[-1],
            "observed_peak_ckpt": ckpts[obs_peak_idx],
            "observed_peak_val": obs_peak_val,
            "peak_ckpt_boot_freq": peak_freq,
            "reselected_peak_over_step0": _summarize_boot_samples(
                reselected_p_over_s0, obs_peak_over_step0, alpha=alpha
            ),
            "reselected_peak_over_final": _summarize_boot_samples(
                reselected_p_over_fin, obs_peak_over_final, alpha=alpha
            ),
            "reselected_peak_minus_step0": _summarize_boot_samples(
                reselected_p_minus_s0, obs_peak_minus_step0, alpha=alpha
            ),
            "reselected_peak_minus_final": _summarize_boot_samples(
                reselected_p_minus_fin, obs_peak_minus_final, alpha=alpha
            ),
            "fixed_observed_peak_over_step0": {
                **_summarize_boot_samples(fixed_p_over_s0, obs_peak_over_step0, alpha=alpha),
                "prob_gt_1": float(np.mean(fixed_p_over_s0 > 1.0)),
            },
            "fixed_observed_peak_over_final": {
                **_summarize_boot_samples(fixed_p_over_fin, obs_peak_over_final, alpha=alpha),
                "prob_gt_1": float(np.mean(fixed_p_over_fin > 1.0)),
            },
        }

    family_outputs: Dict[str, Any] = {}
    for fam_name, (num_cs, den_cs) in families.items():
        obs_ron, obs_rom, obs_num, obs_den = _eval_ratios_from_weights(ones_g[None, :], num_cs, den_cs)
        boot_ron, boot_rom, boot_num, boot_den = _eval_ratios_from_weights(W_all, num_cs, den_cs)

        family_outputs[fam_name] = {
            "mean_rot_over_nat": _build_curve_bootstrap(boot_ron, obs_ron[0]),
            "ratio_of_means": _build_curve_bootstrap(boot_rom, obs_rom[0]),
            "mean_kl_rot_by_checkpoint": {
                ckpts[c_i]: _summarize_boot_samples(boot_num[:, c_i], float(obs_num[0, c_i]), alpha=alpha)
                for c_i in range(n_ckpts)
            },
            "mean_kl_nat_by_checkpoint": {
                ckpts[c_i]: _summarize_boot_samples(boot_den[:, c_i], float(obs_den[0, c_i]), alpha=alpha)
                for c_i in range(n_ckpts)
            },
        }

    return {
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "seed": int(seed),
        "n_blocks": n_blocks,
        "n_unique_eval_articles": n_clusters,
        "checkpoints": ckpts,
        "val_loss_by_checkpoint": val_loss_cis,
        "families": family_outputs,
    }


# ---------------------------------------------------------------------------
# HuggingFace Pure-fp32 Model Loader & Full E1 Suite Runner
# ---------------------------------------------------------------------------

def _clear_torch_memory() -> None:
    """Run GC and empty CUDA cache AFTER caller has dropped all strong model references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_hf_model_fp32(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    enforce_pure_fp32_env()
    _log(f"Loading {model_id} @ {revision} strictly in torch.float32 on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device=device, dtype=torch.float32)
    model.eval()
    loaded_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
    assert loaded_dtypes == ["torch.float32"], (
        f"Expected strictly torch.float32 weights for {model_id}@{revision}, got {loaded_dtypes}"
    )
    return model


def _run_and_release_checkpoint_e1(
    *,
    model_key: str,
    model_id: str,
    ckpt: str,
    load_revision: str,
    resolved_commit_sha: Optional[str],
    layers: Sequence[int],
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    eval_article_ids: Sequence[int],
    split_meta: Dict[str, Any],
    shard_cfg: Dict[str, Any],
    config_hash: str,
    runtime_prov: Dict[str, Any],
    q: float,
    k_rotations: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    model_loader: Any = None,
    provenance_inspector: Any = None,
    identity_kl_gate: float = IDENTITY_KL_GATE,
) -> Dict[str, Any]:
    """Load, evaluate, and release a single checkpoint strictly within an isolated function scope.

    Explicitly deletes `adapter` and `model` (`del adapter; del model`) BEFORE `gc.collect()`
    and `torch.cuda.empty_cache()` in a `finally:` block so zero GPU weights leak across checkpoints.
    """
    t0 = time.time()
    loader = _load_hf_model_fp32 if model_loader is None else model_loader
    inspector = inspect_hf_checkpoint_provenance if provenance_inspector is None else provenance_inspector
    model: Any = None
    adapter: Optional[MLPAdapter] = None
    try:
        model = loader(model_id, load_revision, device=device)
        hf_prov = inspector(
            model_id,
            ckpt,
            resolved_commit_sha=resolved_commit_sha,
        )
        vocab_size = int(getattr(model.config, "vocab_size", 0))
        if vocab_size > 0:
            assert int(cal_ids.max().item()) < vocab_size and int(eval_ids.max().item()) < vocab_size, (
                f"Token ID out of model vocab_size={vocab_size} for {model_key}@{ckpt}"
            )

        adapter = MLPAdapter.from_model(model)
        arch = str(adapter.arch)
        d_model = int(adapter.d_model)
        d_mlp = int(adapter.d_mlp)
        run_diag = (model_key, ckpt) in FINAL_DIAG_CHECKPOINTS
        eval_res = evaluate_checkpoint_e1(
            adapter=adapter,
            cal_ids=cal_ids,
            eval_ids=eval_ids,
            eval_article_ids=eval_article_ids,
            layers=layers,
            model_key=model_key,
            q=float(q),
            k_rotations=int(k_rotations),
            batch_size=int(batch_size),
            seed=int(seed),
            device=device,
            compute_token_norm_diag=run_diag,
            identity_kl_gate=float(identity_kl_gate),
        )
        elapsed = time.time() - t0
        return {
            "config_hash": config_hash,
            "shard_config": shard_cfg,
            "runtime_provenance": runtime_prov,
            "hf_provenance": hf_prov,
            "split_meta": {
                "n_unique_cal_articles": split_meta["n_unique_cal_articles"],
                "n_unique_eval_articles": split_meta["n_unique_eval_articles"],
                "cal_ids_sha256": split_meta["cal_ids_sha256"],
                "eval_ids_sha256": split_meta["eval_ids_sha256"],
                "cal_pad_count": split_meta["cal_pad_count"],
                "eval_pad_count": split_meta["eval_pad_count"],
            },
            "model_key": model_key,
            "model_id": model_id,
            "ckpt": ckpt,
            "resolved_commit_sha": resolved_commit_sha,
            "load_revision": load_revision,
            "arch": arch,
            "d_model": d_model,
            "d_mlp": d_mlp,
            "elapsed_sec": float(elapsed),
            **eval_res,
        }
    finally:
        del adapter
        del model
        _clear_torch_memory()


def run_e1_suite(
    out_dir: Path,
    model_keys: Sequence[str],
    q: float = DEFAULT_Q,
    k_rotations: Optional[int] = None,
    n_cal: Optional[int] = None,
    n_eval: Optional[int] = None,
    seq_len: Optional[int] = None,
    n_boot: Optional[int] = None,
    smoke: bool = False,
    seed: int = 42,
    batch_size_override: Optional[int] = None,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute hardened V5.2 E1 across requested models & checkpoints with strict provenance."""
    from transformers import AutoTokenizer

    enforce_pure_fp32_env()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards_e1"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_k_rot = int(k_rotations if k_rotations is not None else (2 if smoke else DEFAULT_K_ROTATIONS))
    eff_n_cal = int(n_cal if n_cal is not None else (16 if smoke else DEFAULT_N_CAL))
    eff_n_eval = int(n_eval if n_eval is not None else (16 if smoke else DEFAULT_N_EVAL))
    eff_seq_len = int(seq_len if seq_len is not None else DEFAULT_SEQ_LEN)
    eff_n_boot = int(n_boot if n_boot is not None else (500 if smoke else DEFAULT_N_BOOT))

    runtime_prov = get_runtime_provenance(device)
    results: Dict[str, Any] = {
        "experiment": "V5.2_E1_law1_hardened",
        "provenance": runtime_prov,
        "config": {
            "q": float(q),
            "k_rotations": eff_k_rot,
            "n_cal": eff_n_cal,
            "n_eval": eff_n_eval,
            "seq_len": eff_seq_len,
            "n_boot": eff_n_boot,
            "smoke": bool(smoke),
            "seed": int(seed),
            "evict_cache": bool(evict_cache),
            "dtype": "torch.float32",
            "allow_tf32": False,
        },
        "models": {},
    }

    for model_key in model_keys:
        if model_key not in E1_MODEL_SPECS:
            raise ValueError(f"Unknown model key {model_key!r}; expected one of {list(E1_MODEL_SPECS)}")
        spec = E1_MODEL_SPECS[model_key]
        model_id = str(spec["model_id"])
        checkpoints: List[str] = list(spec["checkpoints"])
        layers: List[int] = [int(l) for l in spec["layers"]]
        batch_size = int(batch_size_override or spec["batch_size"])

        _log(
            f"=== Model {model_key} ({model_id}) | ckpts={checkpoints} | layers={layers} "
            f"| K={eff_k_rot} | cal={eff_n_cal}x{eff_seq_len} | eval={eff_n_eval}x{eff_seq_len} ==="
        )
        # Keep tokenizer in RAM before any checkpoint cache eviction; never alias pad_token=eos_token
        tok = AutoTokenizer.from_pretrained(model_id, revision=checkpoints[-1])
        splits = load_disjoint_wikitext_splits(
            tokenizer=tok,
            n_cal=eff_n_cal,
            n_eval=eff_n_eval,
            seq_len=eff_seq_len,
            seed=seed,
        )
        cal_ids = splits["cal_ids"]
        eval_ids = splits["eval_ids"]
        eval_article_ids = splits["eval_article_ids"]
        split_meta = splits["meta"]

        ckpt_results: Dict[str, Any] = {}
        inverted_u_curve: List[Dict[str, Any]] = []

        for ckpt in checkpoints:
            resolved_commit_sha = resolve_hf_commit_sha(model_id, ckpt)
            load_revision = resolved_commit_sha if resolved_commit_sha else ckpt
            shard_cfg = build_shard_config(
                model_key=model_key,
                model_id=model_id,
                ckpt=ckpt,
                resolved_commit_sha=resolved_commit_sha,
                layers=layers,
                q=float(q),
                k_rotations=eff_k_rot,
                n_cal=eff_n_cal,
                n_eval=eff_n_eval,
                seq_len=eff_seq_len,
                batch_size=batch_size,
                seed=int(seed),
                cal_ids_sha256=split_meta["cal_ids_sha256"],
                eval_ids_sha256=split_meta["eval_ids_sha256"],
                smoke=bool(smoke),
            )
            config_hash = compute_config_hash(shard_cfg)
            shard_path = shards_dir / build_shard_filename(model_key, ckpt, config_hash)

            if shard_path.is_file() and not force:
                _log(f"Loaded verified cached shard: {shard_path}")
                shard = load_and_verify_shard(shard_path, expected_config_hash=config_hash)
            else:
                shard = _run_and_release_checkpoint_e1(
                    model_key=model_key,
                    model_id=model_id,
                    ckpt=ckpt,
                    load_revision=load_revision,
                    resolved_commit_sha=resolved_commit_sha,
                    layers=layers,
                    cal_ids=cal_ids,
                    eval_ids=eval_ids,
                    eval_article_ids=eval_article_ids,
                    split_meta=split_meta,
                    shard_cfg=shard_cfg,
                    config_hash=config_hash,
                    runtime_prov=runtime_prov,
                    q=float(q),
                    k_rotations=eff_k_rot,
                    batch_size=batch_size,
                    seed=seed,
                    device=device,
                )
                atomic_write_json(shard_path, shard)

                cm = shard["checkpoint_mean"]
                gates = cm["gates"]
                elapsed = float(shard["elapsed_sec"])
                _log(
                    f"[{model_key} @ {ckpt}] val_loss={cm['val_loss']:.4f} | "
                    f"rot/nat_zero={cm['mean_rot_over_nat_zero']['mean']:.3f}±{cm['mean_rot_over_nat_zero']['sd']:.3f} | "
                    f"rot/nat_cond={cm['mean_rot_over_nat_cond_mean']['mean']:.3f}±{cm['mean_rot_over_nat_cond_mean']['sd']:.3f} | "
                    f"rot/nat_em_zero={cm['mean_rot_over_nat_energy_matched_zero']['mean']:.3f} | "
                    f"F1_zero={cm['F1_global_removed_energy_zero']['mean']:.3f} | "
                    f"id_kl={gates['max_identity_kl']:.2e} | max|df|={gates['max_abs_frac_diff']:.2e} [{elapsed:.1f}s]"
                )

                if evict_cache:
                    evict_hf_repo_cache(model_id)

            ckpt_results[ckpt] = shard
            cm = shard["checkpoint_mean"]
            inverted_u_curve.append({
                "ckpt": ckpt,
                "val_loss": cm["val_loss"],
                "mean_rot_over_nat_zero": cm["mean_rot_over_nat_zero"],
                "ratio_of_means_zero": cm["ratio_of_means_zero"],
                "mean_rot_over_nat_cond_mean": cm["mean_rot_over_nat_cond_mean"],
                "ratio_of_means_cond_mean": cm["ratio_of_means_cond_mean"],
                "mean_rot_over_nat_energy_matched_zero": cm["mean_rot_over_nat_energy_matched_zero"],
                "ratio_of_means_energy_matched_zero": cm["ratio_of_means_energy_matched_zero"],
                "mean_rot_over_nat_energy_matched_cond_mean": cm["mean_rot_over_nat_energy_matched_cond_mean"],
                "ratio_of_means_energy_matched_cond_mean": cm["ratio_of_means_energy_matched_cond_mean"],
                "F1_global_removed_energy_zero": cm["F1_global_removed_energy_zero"],
                "F1_global_removed_energy_cond": cm["F1_global_removed_energy_cond"],
                "F1_per_neuron": cm["F1_per_neuron"],
                "mean_rho_mean_nat": cm["mean_rho_mean_nat"],
                "gates": cm["gates"],
            })

        bootstrap_summary = article_cluster_paired_bootstrap(
            checkpoints=checkpoints,
            eval_article_ids=eval_article_ids,
            ckpt_shards=ckpt_results,
            n_boot=eff_n_boot,
            alpha=0.05,
            seed=seed,
        )

        results["models"][model_key] = {
            "model_id": model_id,
            "layers": layers,
            "checkpoints": checkpoints,
            "split_meta": split_meta,
            "by_checkpoint": ckpt_results,
            "inverted_u_curve": inverted_u_curve,
            "bootstrap": bootstrap_summary,
        }

        out_path = out_dir / "v5_2_e1_law1_hardened.json"
        atomic_write_json(out_path, results)
        _log(f"Saved aggregate E1 results -> {out_path}")

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5.2 E1: Hardened Pure-fp32 Single-Layer Law 1 + Energy-Matched Control + Pythia Replication"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2"),
        help="Output directory for shards_e1/ and v5_2_e1_law1_hardened.json",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=list(E1_MODEL_SPECS.keys()),
        choices=list(E1_MODEL_SPECS.keys()),
        help="Models to evaluate (default: all 4 models)",
    )
    p.add_argument("--q", type=float, default=DEFAULT_Q, help="Target ablation fraction (default: 0.922)")
    p.add_argument("--k_rotations", type=int, default=None, help="Haar rotations per layer (default: 5, smoke: 2)")
    p.add_argument("--n_cal", type=int, default=None, help="Calibration blocks (default: 64, smoke: 16)")
    p.add_argument("--n_eval", type=int, default=None, help="Evaluation blocks (default: 64, smoke: 16)")
    p.add_argument("--seq_len", type=int, default=None, help="Block sequence length (default: 192)")
    p.add_argument("--n_boot", type=int, default=None, help="Bootstrap draws (default: 10000, smoke: 500)")
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (16 cal/eval blocks, K=2, B=500)")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--batch_size", type=int, default=None, help="Optional batch size override")
    p.add_argument(
        "--evict_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict HF repo cache after each checkpoint (default: True)",
    )
    p.add_argument("--force", action="store_true", help="Re-run even if verified shard JSON exists")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_e1_suite(
        out_dir=args.out_dir,
        model_keys=args.models,
        q=float(args.q),
        k_rotations=args.k_rotations,
        n_cal=args.n_cal,
        n_eval=args.n_eval,
        seq_len=args.seq_len,
        n_boot=args.n_boot,
        smoke=bool(args.smoke),
        seed=int(args.seed),
        batch_size_override=args.batch_size,
        evict_cache=bool(args.evict_cache),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
