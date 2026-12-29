"""V5.2 E2: Hardened Single-Layer 3-Domain Check (K=3, Pure fp32) + 2x2 Padding-Only Bridge.

Audit Gate 0 Compliant Implementation:
  - Pure fp32 forward passes (`allow_tf32=False`, models loaded in `torch.float32`,
    strictly one 7B model loaded at a time to stay ~34 GB VRAM).
  - Haar-orthogonal rotations generated in `fp64` via QR with Mezzadri (2007) sign
    correction (`||R^T R - I||_F / sqrt(d) < 1e-12` in fp64, `< 1e-5` in fp32),
    streamed onto GPU one rotation matrix at a time.
  - Probe layers `[4, 12, 20, 28]` evaluated strictly ONE layer at a time (matching E1),
    plus an explicit 4-layer simultaneous arm in Part B to reproduce V5's ~1.00x reading.
  - Pinned-tokenizer census BEFORE loading any model weights: builds strictly disjoint
    `64 cal` + `64 eval` x `seq_len=192` corpora (`assert pad_count == 0`,
    `assert cluster_overlap == 0`) with preserved cluster IDs and SHA-256 digests:
      1. D_pre : Salesforce/wikitext (wikitext-103-raw-v1, test) grouped by top-level
                 `= Title =` Wikipedia article headings, split 50/50 by article.
      2. D_math: openai/gsm8k (main, test) shuffled problem indices (seed=42), split
                 50/50 into disjoint cal vs eval problems (`Question: ...\nAnswer: ...`).
      3. D_code: google-research-datasets/mbpp (full): `train + validation` -> cal,
                 `test` -> eval (`# {text}\n{code}`).
  - Part A (3-Domain Single-Layer, K=3):
      * Exact rank-matched `q = 0.922` with deterministic tie handling
        (`assert abs(actual_frac_nat - actual_frac_rot) < 1e-4` on ALL 48/48 layer cells
        and ALL 12/12 model x domain x mode means).
      * Conditional bulk mean `mu_cond` fitted strictly on `cal_ids` (empty-bulk fallback 0.0).
      * Energy-matched rotated control (`rot_energy_matched`, zero & cond_mean) matching
        native's exact removed squared energy / centered squared energy.
      * Held-out `cal_tau` fraction drift diagnostic (non-asserted).
      * Single-layer `identity_control` (`assert kl_identity_control < 1e-7`).
      * 64-element per-block KL and signed Delta%NLL vectors with `cluster_id`, cluster-level
        paired bootstrap 95% CIs (B=10,000), and across-rotation SD & [min, max].
  - Part B (2x2 Padding Factorial Bridge, exact V5 settings: seq_len=192, per-neuron
    thresholds, same 64 cal + 64 eval GSM8K problems, single layers & K=3):
      * Unpacked 64 cal + 64 eval GSM8K problems (1 problem/row, truncated at 192,
        right-padded with `pad_token_id=100277` to 192).
      * Masking Equivalence Check:
          - `arm0_unpadded_clean` (variable-length B=1, real tokens only) vs
            `arm1_rightpad_masked` (right-padded to 192 with `attention_mask=0` on pads,
            cal=real, score=real): logs `max_abs_real_logit_diff` and asserts
            `abs(kl_nat_arm1 - kl_nat_arm0) < 1e-4` and relative `rot/nat` diff `< 0.01`.
          - `arm1_rightpad_masked` vs `arm1b_rightpad_unmasked_calreal_scorereal`
            (`attention_mask=None`, cal=real, score=real): directly verifies causal
            right-padding cannot alter preceding real tokens.
      * Full 2x2 Factorial under BOTH `attention_mask=None` (`factorial_2x2`, exact V5 path)
        and `attention_mask=True` (`factorial_2x2_masked`, pad keys masked out), using
        per-neuron thresholds and `mu_cond` fitted on the same calibration support as `tau`:
          1. `f_cal_real_score_real` (unmasked == arm1b; masked == arm1)
          2. `f_cal_all_score_real`
          3. `f_cal_real_score_all`
          4. `f_cal_all_score_all` (+ `f_cal_all_score_all_4layer_simultaneous` under mask=None).
  - Exact chunked `fp64` Bregman KL (`kl_div_from_logits_exact_fp64`) avoiding the ~1e-7
    `fp32` `log_softmax` cancellation floor on 100k-vocab models.
  - Strict shard provenance: 16-hex SHA-256 `config_hash` embedded in `shards_e2/` filenames
    and asserted on load; loads weights & tokenizers using `resolved_commit_sha` (when
    available), isolates per-model evaluation to drop all references before GC/CUDA cache
    clearing, and logs `resolved_commit_sha`, `native_hf_dtype`, and corpus SHA-256s.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    evict_hf_repo_cache,
)

# ---------------------------------------------------------------------------
# Constants & Verified Model Specifications
# ---------------------------------------------------------------------------

SCRIPT_VERSION: str = "v5_2_e2_rev3"

MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "base": {
        "repo_id": "allenai/Olmo-3-1025-7B",
        "revision": "main",
        "label": "OLMo-3-7B Base",
    },
    "rl_zero_math": {
        "repo_id": "allenai/Olmo-3.1-7B-RL-Zero-Math",
        "revision": "main",
        "label": "OLMo-3.1-7B RL-Zero-Math",
    },
}

DOMAINS: Tuple[str, ...] = ("D_pre", "D_math", "D_code")
PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
Q_ABLATE: float = 0.922
DEFAULT_K_ROT: int = 3
DEFAULT_N_DOCS: int = 64
DEFAULT_SEQ_LEN: int = 192
DEFAULT_N_BOOT: int = 10_000
DEFAULT_BATCH_SIZE: int = 8
EXPECTED_OLMO3_PAD_ID: int = 100277

# Hard mechanical gates (Audit Gate 0)
ORTH_FP64_GATE: float = 1e-12
ORTH_FP32_GATE: float = 1e-5
IDENTITY_KL_GATE: float = 1e-7
FRAC_DIFF_GATE: float = 1e-4
ARM_KL_ABS_GATE: float = 1e-4
ARM_RATIO_REL_GATE: float = 0.01

# Top-level Wikipedia article heading: single `=` on both sides, rejecting `= =` and `==`
_WT_TOP_HEADING_RE = re.compile(r"^\s*=\s+(?!=)(.+?)(?<!=)\s+=\s*$")


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E2] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure fp32 Enforcement, Provenance, Hashing & Strict Shard Caching
# ---------------------------------------------------------------------------

def enforce_pure_fp32_env() -> Dict[str, Any]:
    """Disable TF32 globally for matmul and cuDNN and verify settings."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        assert torch.backends.cuda.matmul.allow_tf32 is False, "TF32 matmul must be False"
        assert torch.backends.cudnn.allow_tf32 is False, "TF32 cudnn must be False"
    return {
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def _git_rev_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_runtime_provenance(device: torch.device) -> Dict[str, Any]:
    try:
        import transformers

        transformers_version = str(transformers.__version__)
    except ImportError:
        transformers_version = "not_installed"

    gpu_model = None
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            gpu_model = torch.cuda.get_device_name(device)
        except Exception:
            gpu_model = "cuda_unknown"
    return {
        "script_version": SCRIPT_VERSION,
        "torch_version": str(torch.__version__),
        "transformers_version": transformers_version,
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "device": str(device),
        "gpu_model": gpu_model,
        "runtime_dtype": "torch.float32",
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "git_rev_head": _git_rev_head(),
    }


def select_pinned_revision(requested_revision: str, resolved_commit_sha: Optional[str]) -> str:
    """Return the resolved immutable commit SHA when available, else fall back to requested revision."""
    if resolved_commit_sha is not None:
        sha_clean = str(resolved_commit_sha).strip()
        if sha_clean and sha_clean.lower() not in ("unresolved", "unknown", "none"):
            return sha_clean
    return str(requested_revision)


def resolve_hf_provenance(repo_id: str, revision: str) -> Dict[str, Any]:
    """Resolve exact HF commit SHA and native config dtype without loading weights."""
    resolved_sha = "unresolved"
    native_dtype = "unknown"
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, revision=revision)
        if getattr(info, "sha", None):
            resolved_sha = str(info.sha)
    except Exception as e:
        _log(f"Warning: could not query HfApi model_info for {repo_id}@{revision}: {e}")

    pinned_rev = select_pinned_revision(revision, resolved_sha)

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(repo_id, revision=pinned_rev)
        td = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
        if td is not None:
            native_dtype = str(td)
    except Exception as e:
        _log(f"Warning: could not query AutoConfig dtype for {repo_id}@{pinned_rev}: {e}")

    return {
        "repo_id": repo_id,
        "revision": revision,
        "resolved_commit_sha": resolved_sha,
        "pinned_revision": pinned_rev,
        "native_hf_dtype": native_dtype,
    }


def hash_corpus_payload(
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    cal_cluster_ids: Sequence[str],
    eval_cluster_ids: Sequence[str],
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Compute full 64-hex SHA-256 digest of tokenized corpus + cluster assignments."""
    h = hashlib.sha256()
    h.update(cal_ids.detach().cpu().to(torch.int64).contiguous().numpy().tobytes())
    h.update(b"|EVAL|")
    h.update(eval_ids.detach().cpu().to(torch.int64).contiguous().numpy().tobytes())
    h.update(b"|CAL_CLUSTERS|")
    h.update(json.dumps(list(cal_cluster_ids), separators=(",", ":")).encode("utf-8"))
    h.update(b"|EVAL_CLUSTERS|")
    h.update(json.dumps(list(eval_cluster_ids), separators=(",", ":")).encode("utf-8"))
    if extra is not None:
        h.update(b"|EXTRA|")
        h.update(json.dumps(extra, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute deterministic 16-hex SHA-256 config_hash from canonical JSON."""
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def shard_filename(prefix: str, config_hash: str) -> str:
    return f"{prefix}_{config_hash}.json"


def save_shard_with_hash(path: Path, payload: Dict[str, Any], expected_hash: str) -> Path:
    out = dict(payload)
    out["config_hash"] = str(expected_hash)
    return atomic_write_json(path, out)


def load_verified_shard(path: Path, expected_hash: str) -> Optional[Dict[str, Any]]:
    """Load an existing shard and strictly assert exact config_hash equality."""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    actual_hash = data.get("config_hash")
    if actual_hash != expected_hash:
        raise ValueError(
            f"Shard config_hash mismatch at {path}: expected {expected_hash!r}, found {actual_hash!r}. "
            f"Refusing stale or mismatched cache reuse."
        )
    assert data["config_hash"] == expected_hash
    return data


# ---------------------------------------------------------------------------
# Haar-Orthogonal Matrix Generation in fp64 (Mezzadri 2007)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_haar_orthogonal_fp64_to_fp32(
    d: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Generate Haar-uniform orthogonal R in O(d) via fp64 QR + Mezzadri (2007) sign correction.

    Gaussian entries are generated on CPU for cross-device determinism; QR runs in fp64
    on `device` (fast fp64 tensor cores on A100/H100). Returns `(R_fp32_cpu, diag_dict)`.
    """
    if d <= 0:
        raise ValueError(f"d must be positive, got {d}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    z_cpu = torch.randn((d, d), generator=gen, dtype=torch.float64)
    z = z_cpu.to(device=device, dtype=torch.float64)
    del z_cpu

    q_mat, r_mat = torch.linalg.qr(z, mode="reduced")
    del z
    diag = torch.diagonal(r_mat)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q_mat = q_mat * signs.unsqueeze(0)
    del r_mat, diag, signs

    eye64 = torch.eye(d, dtype=torch.float64, device=device)
    orth_err_fp64 = float(
        (torch.linalg.norm(q_mat.t() @ q_mat - eye64, ord="fro") / math.sqrt(float(d))).item()
    )
    del eye64
    assert orth_err_fp64 < ORTH_FP64_GATE, (
        f"Haar fp64 orthogonality gate failed: {orth_err_fp64:.3e} >= {ORTH_FP64_GATE:.1e}"
    )

    q_fp32 = q_mat.to(torch.float32)
    del q_mat
    eye32 = torch.eye(d, dtype=torch.float32, device=device)
    orth_err_fp32 = float(
        (torch.linalg.norm(q_fp32.t() @ q_fp32 - eye32, ord="fro") / math.sqrt(float(d))).item()
    )
    del eye32
    assert orth_err_fp32 < ORTH_FP32_GATE, (
        f"Haar fp32 orthogonality gate failed: {orth_err_fp32:.3e} >= {ORTH_FP32_GATE:.1e}"
    )

    q_cpu = q_fp32.detach().cpu().contiguous()
    del q_fp32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return q_cpu, {
        "seed": int(seed),
        "orth_err_fp64": orth_err_fp64,
        "orth_err_fp32": orth_err_fp32,
    }


def make_rotation_seed(base_seed: int, layer: int, rot_idx: int) -> int:
    return int(base_seed) * 1_000_003 + int(layer) * 10_007 + int(rot_idx) * 97 + 5003


# ---------------------------------------------------------------------------
# Pure Corpus Splitting, Unpadded Packing & Right-Padded GSM8K Construction
# ---------------------------------------------------------------------------

def parse_wikitext_articles(lines: Sequence[str]) -> List[Tuple[str, str]]:
    """Group WikiText-103 raw lines into complete articles delimited by top-level `= Title =`."""
    articles: List[Tuple[str, str]] = []
    cur_title: Optional[str] = None
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_title, cur_lines
        text = "".join(cur_lines).strip()
        if text:
            idx = len(articles)
            title_slug = cur_title if cur_title is not None else "preamble"
            articles.append((f"wt_art_{idx:04d}_{title_slug[:40]}", text))
        cur_title = None
        cur_lines = []

    for raw_line in lines:
        if not isinstance(raw_line, str):
            continue
        m = _WT_TOP_HEADING_RE.match(raw_line)
        if m is not None:
            _flush()
            cur_title = re.sub(r"\s+", "_", m.group(1).strip())
            cur_lines = [raw_line if raw_line.endswith("\n") else raw_line + "\n"]
        else:
            if cur_title is not None or raw_line.strip():
                cur_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    _flush()
    return articles


def _encode_strip_pad(tokenizer: Any, text: str) -> List[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        pad_int = int(pad_id)
        return [int(t) for t in ids if int(t) != pad_int]
    return [int(t) for t in ids]


def pack_article_grouped_disjoint(
    articles: Sequence[Tuple[str, str]],
    tokenizer: Any,
    n_docs: int,
    seq_len: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Split complete articles 50/50 and pack each article independently into `seq_len` blocks.

    Guarantees:
      - Zero cross-article mixing inside any block (each block has exact 1 article `cluster_id`).
      - Zero article overlap between `cal` and `eval` (`assert cluster_overlap == 0`).
      - Zero `pad_token_id` tokens anywhere (`assert pad_count == 0`).
      - Round-robin block draw across shuffled articles maximizes cluster diversity.
    """
    if n_docs <= 0 or seq_len < 2:
        raise ValueError(f"Expected n_docs > 0 and seq_len >= 2, got ({n_docs}, {seq_len})")

    pad_id = getattr(tokenizer, "pad_token_id", None)
    tokenized_articles: List[Tuple[str, List[int]]] = []
    all_lengths: List[int] = []
    for art_id, art_text in articles:
        toks = _encode_strip_pad(tokenizer, art_text)
        all_lengths.append(len(toks))
        if len(toks) >= seq_len:
            tokenized_articles.append((art_id, toks))

    if len(tokenized_articles) < 2:
        raise RuntimeError(
            f"Need >= 2 articles with >= {seq_len} tokens for 50/50 split; found {len(tokenized_articles)}"
        )

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(tokenized_articles))
    mid = len(tokenized_articles) // 2
    cal_arts = [tokenized_articles[int(i)] for i in perm[:mid]]
    eval_arts = [tokenized_articles[int(i)] for i in perm[mid:]]

    cal_art_ids_all = {a[0] for a in cal_arts}
    eval_art_ids_all = {a[0] for a in eval_arts}
    assert cal_art_ids_all.isdisjoint(eval_art_ids_all), "Article split overlap detected!"

    def _draw_round_robin(split_arts: List[Tuple[str, List[int]]], split_name: str) -> Tuple[torch.Tensor, List[str], int]:
        per_art_blocks: List[Tuple[str, List[List[int]]]] = []
        total_avail = 0
        for aid, toks in split_arts:
            n_blk = len(toks) // seq_len
            blks = [toks[b * seq_len : (b + 1) * seq_len] for b in range(n_blk)]
            if blks:
                per_art_blocks.append((aid, blks))
                total_avail += len(blks)

        if total_avail < n_docs:
            raise RuntimeError(
                f"D_pre ({split_name}) insufficient article-grouped blocks: "
                f"available={total_avail} < requested={n_docs} (seq_len={seq_len})"
            )

        selected_blocks: List[List[int]] = []
        selected_cids: List[str] = []
        round_idx = 0
        while len(selected_blocks) < n_docs:
            progressed = False
            for aid, blks in per_art_blocks:
                if round_idx < len(blks):
                    selected_blocks.append(blks[round_idx])
                    selected_cids.append(aid)
                    progressed = True
                    if len(selected_blocks) >= n_docs:
                        break
            if not progressed:
                break
            round_idx += 1

        tok_tensor = torch.tensor(selected_blocks, dtype=torch.long)
        pad_count = int((tok_tensor == int(pad_id)).sum().item()) if pad_id is not None else 0
        assert pad_count == 0, f"D_pre ({split_name}) pad_count={pad_count} != 0!"
        return tok_tensor, selected_cids, total_avail

    cal_ids, cal_cids, cal_avail_blocks = _draw_round_robin(cal_arts, "cal")
    eval_ids, eval_cids, eval_avail_blocks = _draw_round_robin(eval_arts, "eval")

    cluster_overlap = len(set(cal_cids) & set(eval_cids))
    assert cluster_overlap == 0, f"D_pre cal/eval cluster overlap = {cluster_overlap}"

    census = {
        "n_raw_articles": len(articles),
        "n_eligible_articles_ge_seq_len": len(tokenized_articles),
        "n_cal_articles_pool": len(cal_arts),
        "n_eval_articles_pool": len(eval_arts),
        "n_cal_unique_clusters_used": len(set(cal_cids)),
        "n_eval_unique_clusters_used": len(set(eval_cids)),
        "cal_available_blocks": int(cal_avail_blocks),
        "eval_available_blocks": int(eval_avail_blocks),
        "cal_total_tokens_pool": int(sum(len(t) for _, t in cal_arts)),
        "eval_total_tokens_pool": int(sum(len(t) for _, t in eval_arts)),
        "raw_article_token_len_min": int(min(all_lengths)) if all_lengths else 0,
        "raw_article_token_len_median": float(np.median(all_lengths)) if all_lengths else 0.0,
        "raw_article_token_len_max": int(max(all_lengths)) if all_lengths else 0,
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "cal_pad_count": 0,
        "eval_pad_count": 0,
        "cluster_overlap": int(cluster_overlap),
    }

    digest = hash_corpus_payload(cal_ids, eval_ids, cal_cids, eval_cids)
    return {
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cal_cluster_ids": cal_cids,
        "eval_cluster_ids": eval_cids,
        "census": census,
        "sha256": digest,
    }


def pack_problem_grouped_disjoint(
    cal_items: Sequence[Tuple[str, str]],
    eval_items: Sequence[Tuple[str, str]],
    tokenizer: Any,
    n_docs: int,
    seq_len: int,
    seed: int = 42,
    domain_tag: str = "domain",
) -> Dict[str, Any]:
    """Pack disjoint cal vs eval problem lists into unpadded `[n_docs, seq_len]` blocks.

    To preserve strict cluster independence across blocks (zero problem straddling between
    blocks), once accumulated tokens reach `>= seq_len`, the block emits `buf[:seq_len]`
    and flushes any trailing remainder of the final problem before starting the next block.
    Thus every block has a pairwise-disjoint set of source problems and a unique `cluster_id`.
    """
    if n_docs <= 0 or seq_len < 2:
        raise ValueError(f"Expected n_docs > 0 and seq_len >= 2, got ({n_docs}, {seq_len})")

    cal_raw_ids = {pid for pid, _ in cal_items}
    eval_raw_ids = {pid for pid, _ in eval_items}
    assert len(cal_raw_ids) == len(cal_items), f"{domain_tag}: duplicate problem IDs in cal_items"
    assert len(eval_raw_ids) == len(eval_items), f"{domain_tag}: duplicate problem IDs in eval_items"
    raw_overlap = len(cal_raw_ids & eval_raw_ids)
    assert raw_overlap == 0, f"{domain_tag}: raw cal/eval problem overlap = {raw_overlap}!"

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    use_eos_sep = eos_id is not None and (pad_id is None or int(eos_id) != int(pad_id))

    def _pack_split(
        items: Sequence[Tuple[str, str]],
        split_name: str,
        split_seed: int,
    ) -> Tuple[torch.Tensor, List[str], List[List[str]], Dict[str, Any]]:
        rng = np.random.default_rng(int(split_seed))
        order = rng.permutation(len(items))

        tokenized: List[Tuple[str, List[int]]] = []
        lengths: List[int] = []
        for idx in order:
            pid, text = items[int(idx)]
            toks = _encode_strip_pad(tokenizer, text)
            if toks:
                tokenized.append((pid, toks))
                lengths.append(len(toks))

        blocks: List[List[int]] = []
        cluster_ids: List[str] = []
        block_members: List[List[str]] = []
        seen_members: set[str] = set()

        buf: List[int] = []
        cur_members: List[str] = []
        for pid, toks in tokenized:
            if buf and use_eos_sep:
                buf.append(int(eos_id))
            buf.extend(toks)
            cur_members.append(pid)
            if len(buf) >= seq_len:
                blocks.append(buf[:seq_len])
                cid = f"{domain_tag}_{split_name}_blk_{len(blocks) - 1:03d}"
                cluster_ids.append(cid)
                block_members.append(list(cur_members))
                for m in cur_members:
                    assert m not in seen_members, f"Problem {m} appeared in multiple blocks!"
                    seen_members.add(m)
                buf = []
                cur_members = []
                if len(blocks) >= n_docs:
                    break

        if len(blocks) < n_docs:
            raise RuntimeError(
                f"{domain_tag} ({split_name}) insufficient disjoint problem-group blocks: "
                f"produced {len(blocks)} < requested {n_docs} (seq_len={seq_len}, "
                f"n_items={len(tokenized)}, total_tokens={sum(lengths)})"
            )

        tok_tensor = torch.tensor(blocks, dtype=torch.long)
        pad_count = int((tok_tensor == int(pad_id)).sum().item()) if pad_id is not None else 0
        assert pad_count == 0, f"{domain_tag} ({split_name}) pad_count={pad_count} != 0!"

        stats = {
            f"{split_name}_pool_items": len(tokenized),
            f"{split_name}_pool_tokens": int(sum(lengths)),
            f"{split_name}_item_len_min": int(min(lengths)) if lengths else 0,
            f"{split_name}_item_len_median": float(np.median(lengths)) if lengths else 0.0,
            f"{split_name}_item_len_max": int(max(lengths)) if lengths else 0,
            f"{split_name}_problems_consumed": len(seen_members),
            f"{split_name}_unique_clusters_used": len(set(cluster_ids)),
            f"{split_name}_pad_count": 0,
        }
        return tok_tensor, cluster_ids, block_members, stats

    cal_ids, cal_cids, cal_members, cal_stats = _pack_split(cal_items, "cal", seed)
    eval_ids, eval_cids, eval_members, eval_stats = _pack_split(eval_items, "eval", seed + 1)

    cal_used_probs = {p for grp in cal_members for p in grp}
    eval_used_probs = {p for grp in eval_members for p in grp}
    prob_overlap = len(cal_used_probs & eval_used_probs)
    cluster_overlap = len(set(cal_cids) & set(eval_cids))
    assert prob_overlap == 0, f"{domain_tag}: cal/eval used problem overlap = {prob_overlap}"
    assert cluster_overlap == 0, f"{domain_tag}: cal/eval cluster overlap = {cluster_overlap}"

    census = {
        **cal_stats,
        **eval_stats,
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "problem_overlap": int(prob_overlap),
        "cluster_overlap": int(cluster_overlap),
    }
    digest = hash_corpus_payload(
        cal_ids,
        eval_ids,
        cal_cids,
        eval_cids,
        extra={"cal_members": cal_members, "eval_members": eval_members},
    )
    return {
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cal_cluster_ids": cal_cids,
        "eval_cluster_ids": eval_cids,
        "cal_block_problem_ids": cal_members,
        "eval_block_problem_ids": eval_members,
        "census": census,
        "sha256": digest,
    }


def build_unpacked_rightpad_gsm8k(
    cal_items: Sequence[Tuple[str, str]],
    eval_items: Sequence[Tuple[str, str]],
    tokenizer: Any,
    n_docs: int,
    seq_len: int,
    expected_pad_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Build Part B unpacked GSM8K: 1 problem/row, truncated at `seq_len`, right-padded to `seq_len`.

    Returns BOTH exact variable-length real-only token lists (for Arm 0) and right-padded
    `[n_docs, seq_len]` tensors with `real_mask` (for Arm 1 & 2x2 factorial).
    """
    if len(cal_items) < n_docs or len(eval_items) < n_docs:
        raise RuntimeError(
            f"Need >= {n_docs} cal and eval GSM8K problems; got ({len(cal_items)}, {len(eval_items)})"
        )

    pad_id_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_id_raw is None:
        raise RuntimeError("Tokenizer must define pad_token_id for Part B right-padding bridge")
    pad_id = int(pad_id_raw)
    if expected_pad_id is not None:
        assert pad_id == int(expected_pad_id), (
            f"Expected OLMo-3 pad_token_id={expected_pad_id}, got {pad_id}"
        )

    cal_sel = list(cal_items[:n_docs])
    eval_sel = list(eval_items[:n_docs])
    overlap = len({p for p, _ in cal_sel} & {p for p, _ in eval_sel})
    assert overlap == 0, f"Part B GSM8K cal/eval overlap = {overlap}"

    def _encode_split(sel: Sequence[Tuple[str, str]], split_name: str) -> Dict[str, Any]:
        padded = torch.full((len(sel), seq_len), pad_id, dtype=torch.long)
        real_mask = torch.zeros((len(sel), seq_len), dtype=torch.bool)
        unpadded_list: List[torch.Tensor] = []
        cluster_ids: List[str] = []
        lengths: List[int] = []
        n_truncated = 0

        for i, (pid, text) in enumerate(sel):
            raw_ids = _encode_strip_pad(tokenizer, text)
            if len(raw_ids) < 2:
                raise RuntimeError(f"GSM8K {split_name} problem {pid} tokenized to < 2 tokens ({len(raw_ids)})")
            if len(raw_ids) > seq_len:
                n_truncated += 1
            trunc_ids = raw_ids[:seq_len]
            L = len(trunc_ids)
            t = torch.tensor(trunc_ids, dtype=torch.long)
            unpadded_list.append(t)
            padded[i, :L] = t
            real_mask[i, :L] = True
            cluster_ids.append(pid)
            lengths.append(L)

        total_pos = len(sel) * seq_len
        n_real = int(real_mask.sum().item())
        n_pad = total_pos - n_real
        pad_frac = float(n_pad) / max(1, total_pos)
        return {
            "padded_ids": padded,
            "real_mask": real_mask,
            "unpadded_list": unpadded_list,
            "cluster_ids": cluster_ids,
            "lengths": lengths,
            "n_truncated": int(n_truncated),
            "n_real_tokens": int(n_real),
            "n_pad_tokens": int(n_pad),
            "pad_frac": pad_frac,
            "len_min": int(min(lengths)),
            "len_median": float(np.median(lengths)),
            "len_max": int(max(lengths)),
        }

    cal_data = _encode_split(cal_sel, "cal")
    eval_data = _encode_split(eval_sel, "eval")

    digest = hash_corpus_payload(
        cal_data["padded_ids"],
        eval_data["padded_ids"],
        cal_data["cluster_ids"],
        eval_data["cluster_ids"],
        extra={"pad_token_id": pad_id, "seq_len": int(seq_len)},
    )
    return {
        "pad_token_id": int(pad_id),
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "cal": cal_data,
        "eval": eval_data,
        "cluster_overlap": 0,
        "sha256": digest,
        "census": {
            "pad_token_id": int(pad_id),
            "n_docs": int(n_docs),
            "seq_len": int(seq_len),
            "cal_pad_frac": float(cal_data["pad_frac"]),
            "eval_pad_frac": float(eval_data["pad_frac"]),
            "cal_n_truncated": int(cal_data["n_truncated"]),
            "eval_n_truncated": int(eval_data["n_truncated"]),
            "cal_n_real_tokens": int(cal_data["n_real_tokens"]),
            "eval_n_real_tokens": int(eval_data["n_real_tokens"]),
            "cal_len_min": int(cal_data["len_min"]),
            "cal_len_median": float(cal_data["len_median"]),
            "cal_len_max": int(cal_data["len_max"]),
            "eval_len_min": int(eval_data["len_min"]),
            "eval_len_median": float(eval_data["len_median"]),
            "eval_len_max": int(eval_data["len_max"]),
            "cluster_overlap": 0,
        },
    }


def load_and_census_all_e2_corpora(
    tokenizer: Any,
    n_docs: int = DEFAULT_N_DOCS,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
    expected_pad_id: Optional[int] = EXPECTED_OLMO3_PAD_ID,
) -> Dict[str, Any]:
    """Run pinned-tokenizer census and construct all Part A & Part B corpora BEFORE loading models."""
    from datasets import load_dataset

    _log(f"Running pinned-tokenizer corpus census (n_docs={n_docs}, seq_len={seq_len}, seed={seed})...")

    # 1. D_pre: WikiText-103 test grouped by top-level `= Title =` article headings
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_lines = [row["text"] for row in ds_wt if isinstance(row.get("text"), str)]
    wt_articles = parse_wikitext_articles(wt_lines)
    d_pre = pack_article_grouped_disjoint(
        wt_articles, tokenizer=tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed
    )
    d_pre["source"] = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "test",
        "grouping": "top_level_article_heading",
    }

    # 2. D_math: GSM8K test shuffled (seed=42), split 50/50 into disjoint cal vs eval problems
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    n_gsm = len(ds_gsm)
    rng_gsm = np.random.default_rng(int(seed))
    gsm_perm = rng_gsm.permutation(n_gsm)
    gsm_mid = n_gsm // 2
    gsm_cal_items: List[Tuple[str, str]] = []
    gsm_eval_items: List[Tuple[str, str]] = []
    for idx in gsm_perm[:gsm_mid]:
        row = ds_gsm[int(idx)]
        q_str = str(row["question"]).strip()
        a_str = str(row["answer"]).strip()
        gsm_cal_items.append((f"gsm8k_test_{int(idx):04d}", f"Question: {q_str}\nAnswer: {a_str}"))
    for idx in gsm_perm[gsm_mid:]:
        row = ds_gsm[int(idx)]
        q_str = str(row["question"]).strip()
        a_str = str(row["answer"]).strip()
        gsm_eval_items.append((f"gsm8k_test_{int(idx):04d}", f"Question: {q_str}\nAnswer: {a_str}"))

    d_math = pack_problem_grouped_disjoint(
        gsm_cal_items,
        gsm_eval_items,
        tokenizer=tokenizer,
        n_docs=n_docs,
        seq_len=seq_len,
        seed=seed + 10,
        domain_tag="D_math",
    )
    d_math["source"] = {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test (50/50 shuffled problem split, seed=42)",
        "grouping": "disjoint_problem_blocks",
    }

    # Part B: Same 64 cal + 64 eval GSM8K problems, unpacked 1 problem/row right-padded to 192
    part_b_gsm8k = build_unpacked_rightpad_gsm8k(
        gsm_cal_items,
        gsm_eval_items,
        tokenizer=tokenizer,
        n_docs=n_docs,
        seq_len=seq_len,
        expected_pad_id=expected_pad_id,
    )

    # 3. D_code: MBPP full: train + validation -> cal, test -> eval (`# {text}\n{code}`)
    ds_mbpp_train = load_dataset("google-research-datasets/mbpp", "full", split="train")
    ds_mbpp_val = load_dataset("google-research-datasets/mbpp", "full", split="validation")
    ds_mbpp_test = load_dataset("google-research-datasets/mbpp", "full", split="test")

    def _mbpp_items(ds_split, split_label: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for idx, row in enumerate(ds_split):
            tid = row.get("task_id", f"{split_label}_{idx}")
            text_str = str(row.get("text") or "").strip()
            code_str = str(row.get("code") or "").strip()
            if text_str or code_str:
                out.append((f"mbpp_{tid}", f"# {text_str}\n{code_str}"))
        return out

    mbpp_cal_items = _mbpp_items(ds_mbpp_train, "train") + _mbpp_items(ds_mbpp_val, "validation")
    mbpp_eval_items = _mbpp_items(ds_mbpp_test, "test")

    d_code = pack_problem_grouped_disjoint(
        mbpp_cal_items,
        mbpp_eval_items,
        tokenizer=tokenizer,
        n_docs=n_docs,
        seq_len=seq_len,
        seed=seed + 20,
        domain_tag="D_code",
    )
    d_code["source"] = {
        "dataset": "google-research-datasets/mbpp",
        "config": "full",
        "split": "train+validation -> cal, test -> eval",
        "grouping": "disjoint_problem_blocks",
    }

    _log(
        f"Census PASS | D_pre: {d_pre['census']['n_eval_unique_clusters_used']} eval articles "
        f"(pad=0, overlap=0) | D_math: {d_math['census']['eval_problems_consumed']} eval probs "
        f"(pad=0, overlap=0) | D_code: {d_code['census']['eval_problems_consumed']} eval probs "
        f"(pad=0, overlap=0) | Part B GSM8K rightpad frac: "
        f"cal={part_b_gsm8k['census']['cal_pad_frac']:.3f}, "
        f"eval={part_b_gsm8k['census']['eval_pad_frac']:.3f}"
    )

    return {
        "part_a": {
            "D_pre": d_pre,
            "D_math": d_math,
            "D_code": d_code,
        },
        "part_b_gsm8k": part_b_gsm8k,
        "corpus_sha256": {
            "D_pre": d_pre["sha256"],
            "D_math": d_math["sha256"],
            "D_code": d_code["sha256"],
            "part_b_gsm8k": part_b_gsm8k["sha256"],
        },
    }


# ---------------------------------------------------------------------------
# Exact fp64 Bregman KL / NLL Math, Cluster Paired Bootstrap & Summaries
# ---------------------------------------------------------------------------

def kl_div_from_logits_exact_fp64(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Compute exact non-negative KL(P || Q) from logits using chunked fp64 Bregman accumulation.

    Matches `v5_2_e1_law1_hardened.kl_div_from_logits_exact_fp64`: computes `log_softmax`
    and `exp` in `fp64` and sums the pointwise non-negative Bregman form
    `p * (log_p - log_q) + q - p` across vocabulary in `fp64` without clamping individual
    terms, avoiding the ~1e-7 `fp32` `log_softmax` cancellation floor on 100k-vocab models.
    Returns an `fp64` tensor of shape `logits_p.shape[:-1]`.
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
        del zp, zq
        prob_p = torch.exp(log_p)
        prob_q = torch.exp(log_q)
        # Pointwise non-negative Bregman form: p*(log_p - log_q) + q - p >= 0
        kl_chunk = torch.sum(prob_p * (log_p - log_q) + prob_q - prob_p, dim=-1)
        out[start:end] = torch.clamp(kl_chunk, min=0.0)
        del log_p, log_q, prob_p, prob_q, kl_chunk

    return out.view(orig_shape)


def nll_from_logits_exact_fp64(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Compute exact per-token NLL in fp64 using chunked fp64 log_softmax."""
    orig_shape = logits.shape[:-1]
    if tuple(targets.shape) != tuple(orig_shape):
        raise ValueError(f"Target shape mismatch: {tuple(targets.shape)} vs {tuple(orig_shape)}")
    vocab = int(logits.shape[-1])
    z_flat = logits.reshape(-1, vocab)
    t_flat = targets.reshape(-1)
    n_tok = int(z_flat.shape[0])
    out = torch.empty(n_tok, dtype=torch.float64, device=logits.device)

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        z = z_flat[start:end].to(torch.float64)
        log_p = F.log_softmax(z, dim=-1)
        del z
        out[start:end] = -log_p.gather(dim=-1, index=t_flat[start:end].unsqueeze(-1)).squeeze(-1)
        del log_p

    return out.view(orig_shape)


def _kl_and_nll_from_logits_exact_fp64(
    base_logits: torch.Tensor,
    abl_logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact token-level fp64 Bregman KL(P_base || P_abl) and ablated NLL in one chunked pass."""
    if base_logits.shape != abl_logits.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(base_logits.shape)} vs {tuple(abl_logits.shape)}")
    orig_shape = base_logits.shape[:-1]
    if tuple(targets.shape) != tuple(orig_shape):
        raise ValueError(f"Target shape mismatch: {tuple(targets.shape)} vs {tuple(orig_shape)}")
    vocab = int(base_logits.shape[-1])
    p_flat = base_logits.reshape(-1, vocab)
    q_flat = abl_logits.reshape(-1, vocab)
    t_flat = targets.reshape(-1)
    n_tok = int(p_flat.shape[0])
    kl_out = torch.empty(n_tok, dtype=torch.float64, device=base_logits.device)
    nll_out = torch.empty(n_tok, dtype=torch.float64, device=base_logits.device)

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        zp = p_flat[start:end].to(torch.float64)
        zq = q_flat[start:end].to(torch.float64)
        log_p = F.log_softmax(zp, dim=-1)
        log_q = F.log_softmax(zq, dim=-1)
        del zp, zq
        prob_p = torch.exp(log_p)
        prob_q = torch.exp(log_q)
        kl_chunk = torch.sum(prob_p * (log_p - log_q) + prob_q - prob_p, dim=-1)
        kl_out[start:end] = torch.clamp(kl_chunk, min=0.0)
        nll_out[start:end] = -log_q.gather(dim=-1, index=t_flat[start:end].unsqueeze(-1)).squeeze(-1)
        del log_p, log_q, prob_p, prob_q, kl_chunk

    return kl_out.view(orig_shape), nll_out.view(orig_shape)


def summarize_across_rotations(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "values": [float(v) for v in arr.tolist()],
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "min_max": [float(np.min(arr)), float(np.max(arr))],
    }


def _safe_delta_pct_nll(nll_abl: float, nll_clean: float) -> float:
    return float(100.0 * (float(nll_abl) - float(nll_clean)) / max(float(nll_clean), 1e-12))


def _safe_ratio(num: float, den: float, eps: float = 1e-12) -> Optional[float]:
    if abs(den) <= eps:
        return None
    val = float(num) / float(den)
    return val if math.isfinite(val) else None


def paired_cluster_bootstrap_metrics(
    kl_nat_per_block: Sequence[float],
    kl_rot_per_block: Sequence[float],
    nll_clean_per_block: Sequence[float],
    nll_nat_per_block: Sequence[float],
    nll_rot_per_block: Sequence[float],
    cluster_ids: Sequence[str],
    token_weights: Optional[Sequence[float]] = None,
    kl_rot_energy_per_block: Optional[Sequence[float]] = None,
    nll_rot_energy_per_block: Optional[Sequence[float]] = None,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-level paired bootstrap 95% CIs for BOTH KL and signed Delta%NLL.

    Resamples unique clusters with replacement using identical multinomial draws across
    native, rotated, energy-matched rotated, and clean NLL so all ratios and differences
    are strictly paired. Explicitly tracks negative-Delta%NLL draws (MBPP inversion).
    """
    kl_nat = np.asarray(kl_nat_per_block, dtype=np.float64)
    kl_rot = np.asarray(kl_rot_per_block, dtype=np.float64)
    nll_c = np.asarray(nll_clean_per_block, dtype=np.float64)
    nll_n = np.asarray(nll_nat_per_block, dtype=np.float64)
    nll_r = np.asarray(nll_rot_per_block, dtype=np.float64)
    n = kl_nat.shape[0]
    if not (kl_rot.shape == (n,) and nll_c.shape == (n,) and nll_n.shape == (n,) and nll_r.shape == (n,)):
        raise ValueError("All per-block vectors must be 1D of identical length")
    if len(cluster_ids) != n:
        raise ValueError("cluster_ids length must match per-block vectors")

    w = np.ones(n, dtype=np.float64) if token_weights is None else np.asarray(token_weights, dtype=np.float64)
    has_energy = kl_rot_energy_per_block is not None and nll_rot_energy_per_block is not None
    kl_re = np.asarray(kl_rot_energy_per_block, dtype=np.float64) if has_energy else None
    nll_re = np.asarray(nll_rot_energy_per_block, dtype=np.float64) if has_energy else None

    _, inv = np.unique(np.asarray(cluster_ids, dtype=object), return_inverse=True)
    n_clusters = int(inv.max()) + 1

    # Pre-aggregate weighted sums per cluster
    w_u = np.bincount(inv, weights=w, minlength=n_clusters).astype(np.float64)
    kl_nat_u = np.bincount(inv, weights=w * kl_nat, minlength=n_clusters).astype(np.float64)
    kl_rot_u = np.bincount(inv, weights=w * kl_rot, minlength=n_clusters).astype(np.float64)
    nll_c_u = np.bincount(inv, weights=w * nll_c, minlength=n_clusters).astype(np.float64)
    nll_n_u = np.bincount(inv, weights=w * nll_n, minlength=n_clusters).astype(np.float64)
    nll_r_u = np.bincount(inv, weights=w * nll_r, minlength=n_clusters).astype(np.float64)
    kl_re_u = np.bincount(inv, weights=w * kl_re, minlength=n_clusters).astype(np.float64) if kl_re is not None else None
    nll_re_u = np.bincount(inv, weights=w * nll_re, minlength=n_clusters).astype(np.float64) if nll_re is not None else None

    rng = np.random.default_rng(int(seed))
    probs = np.full(n_clusters, 1.0 / n_clusters, dtype=np.float64)

    b_kl_nat = np.empty(n_boot, dtype=np.float64)
    b_kl_rot = np.empty(n_boot, dtype=np.float64)
    b_kl_ratio = np.empty(n_boot, dtype=np.float64)
    b_dp_nat = np.empty(n_boot, dtype=np.float64)
    b_dp_rot = np.empty(n_boot, dtype=np.float64)
    b_dp_diff = np.empty(n_boot, dtype=np.float64)
    b_kl_re = np.empty(n_boot, dtype=np.float64) if has_energy else None
    b_kl_re_ratio = np.empty(n_boot, dtype=np.float64) if has_energy else None
    b_dp_re = np.empty(n_boot, dtype=np.float64) if has_energy else None

    chunk = 2000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        m = rng.multinomial(n_clusters, probs, size=(end - start)).astype(np.float64)
        denom = np.maximum(m @ w_u, 1e-30)

        kn = (m @ kl_nat_u) / denom
        kr = (m @ kl_rot_u) / denom
        nc_raw = (m @ nll_c_u) / denom
        nc_den = np.maximum(nc_raw, 1e-12)
        nn_v = (m @ nll_n_u) / denom
        nr_v = (m @ nll_r_u) / denom

        dp_n = 100.0 * (nn_v - nc_raw) / nc_den
        dp_r = 100.0 * (nr_v - nc_raw) / nc_den

        b_kl_nat[start:end] = kn
        b_kl_rot[start:end] = kr
        b_kl_ratio[start:end] = kr / np.maximum(kn, 1e-30)
        b_dp_nat[start:end] = dp_n
        b_dp_rot[start:end] = dp_r
        b_dp_diff[start:end] = dp_r - dp_n

        if has_energy and kl_re_u is not None and nll_re_u is not None:
            assert b_kl_re is not None and b_kl_re_ratio is not None and b_dp_re is not None
            kre = (m @ kl_re_u) / denom
            nre = (m @ nll_re_u) / denom
            b_kl_re[start:end] = kre
            b_kl_re_ratio[start:end] = kre / np.maximum(kn, 1e-30)
            b_dp_re[start:end] = 100.0 * (nre - nc_raw) / nc_den

    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0

    def _ci(arr: np.ndarray) -> List[float]:
        return [float(np.quantile(arr, lo_q)), float(np.quantile(arr, hi_q))]

    # Ratio of Delta%NLL is only well-defined if denominator does not cross zero across draws
    n_neg_nat_nll = int(np.sum(b_dp_nat < 0.0))
    n_pos_nat_nll = int(np.sum(b_dp_nat > 0.0))
    dp_ratio_ci: Optional[List[float]] = None
    if np.all(np.abs(b_dp_nat) > 1e-6) and (n_neg_nat_nll == 0 or n_pos_nat_nll == 0):
        dp_ratio_ci = _ci(b_dp_rot / b_dp_nat)

    out: Dict[str, Any] = {
        "n_boot": int(n_boot),
        "n_clusters": int(n_clusters),
        "alpha": float(alpha),
        "kl_nat_ci95": _ci(b_kl_nat),
        "kl_rot_ci95": _ci(b_kl_rot),
        "rot_over_nat_kl_ci95": _ci(b_kl_ratio),
        "delta_pct_nll_nat_ci95": _ci(b_dp_nat),
        "delta_pct_nll_rot_ci95": _ci(b_dp_rot),
        "delta_pct_nll_diff_rot_minus_nat_ci95": _ci(b_dp_diff),
        "rot_over_nat_delta_pct_nll_ci95": dp_ratio_ci,
        "n_boot_nat_nll_negative": n_neg_nat_nll,
        "frac_boot_nat_nll_negative": float(n_neg_nat_nll) / float(n_boot),
    }
    if has_energy and b_kl_re is not None and b_kl_re_ratio is not None and b_dp_re is not None:
        out["kl_rot_energy_ci95"] = _ci(b_kl_re)
        out["rot_energy_over_nat_kl_ci95"] = _ci(b_kl_re_ratio)
        out["delta_pct_nll_rot_energy_ci95"] = _ci(b_dp_re)
    return out


# ---------------------------------------------------------------------------
# Part A: Exact Global Rank Thresholding, Energy-Matched Control & Hooks
# ---------------------------------------------------------------------------

@dataclass
class ExactRankSpec:
    tau: torch.Tensor        # Scalar fp32 tensor preserving exact bit value
    target_count: int        # Exact number of elements to ablate globally
    n_lt: int                # Count of elements strictly < tau
    n_eq_needed: int         # Exact number of elements == tau to include
    total_elems: int         # Total elements across eval corpus
    target_frac: float       # target_count / total_elems


def compute_exact_rank_spec_from_sorted(
    sorted_abs: torch.Tensor,
    target_count: int,
) -> ExactRankSpec:
    """Build exact deterministic rank spec from an ascending 1D `sorted_abs` tensor."""
    total = int(sorted_abs.numel())
    k = max(1, min(total, int(target_count)))
    tau = sorted_abs[k - 1].detach().clone().to(torch.float32)
    n_lt = int(torch.searchsorted(sorted_abs, tau, right=False).item())
    n_eq_needed = int(k - n_lt)
    assert n_eq_needed >= 1, f"Expected n_eq_needed >= 1, got {n_eq_needed} (k={k}, n_lt={n_lt})"
    assert n_lt + n_eq_needed == k
    return ExactRankSpec(
        tau=tau.cpu(),
        target_count=k,
        n_lt=n_lt,
        n_eq_needed=n_eq_needed,
        total_elems=total,
        target_frac=float(k) / float(total),
    )


def compute_cal_global_threshold_and_mu_cond(
    z_cal: torch.Tensor,
    q: float,
) -> Tuple[float, torch.Tensor, Dict[str, Any]]:
    """Compute exact global rank threshold `cal_tau` and per-neuron `mu_cond` strictly on `cal`.

    Empty-bulk fallback is strictly `0.0` (Audit Gate 0 / Master Plan Section 1).
    """
    z32 = z_cal.to(torch.float32)
    if z32.ndim != 2:
        z32 = z32.reshape(-1, z32.shape[-1])
    n_tok, d_mlp = int(z32.shape[0]), int(z32.shape[1])
    total = n_tok * d_mlp
    k_cal = max(1, min(total - 1, int(round(float(q) * total))))

    flat_abs = z32.abs().reshape(-1)
    sorted_abs, order = torch.sort(flat_abs, stable=True)
    spec = compute_exact_rank_spec_from_sorted(sorted_abs, k_cal)
    del sorted_abs

    bulk_flat = torch.zeros(total, dtype=torch.bool, device=z32.device)
    bulk_flat[order[:k_cal]] = True
    del order
    bulk_mask = bulk_flat.view(n_tok, d_mlp)

    counts = bulk_mask.sum(dim=0)  # [d_mlp]
    sums = torch.where(bulk_mask, z32, torch.zeros_like(z32)).sum(dim=0, dtype=torch.float64)
    mu_cond = torch.where(
        counts > 0,
        sums / counts.clamp_min(1).to(torch.float64),
        torch.zeros_like(sums),
    ).to(torch.float32)

    n_empty = int((counts == 0).sum().item())
    return float(spec.tau.item()), mu_cond.detach().cpu(), {
        "cal_tau": float(spec.tau.item()),
        "cal_target_count": int(k_cal),
        "cal_total_elems": int(total),
        "cal_bulk_frac": float(k_cal) / float(total),
        "n_empty_bulk_neurons": n_empty,
    }


def compute_native_eval_specs(
    a_eval: torch.Tensor,
    mu_cond_nat: torch.Tensor,
    cal_tau_nat: float,
    q: float,
) -> Dict[str, Any]:
    """Compute exact rank-matched native spec, removed energies (zero & cond_mean), and cal_tau drift."""
    a32 = a_eval.to(torch.float32)
    if a32.ndim != 2:
        a32 = a32.reshape(-1, a32.shape[-1])
    n_tok, d_mlp = int(a32.shape[0]), int(a32.shape[1])
    total = n_tok * d_mlp
    k_q = max(1, min(total - 1, int(round(float(q) * total))))

    flat_a = a32.reshape(-1)
    flat_abs = flat_a.abs()
    heldout_cal_tau_frac_nat = float((flat_abs <= float(cal_tau_nat)).to(torch.float64).mean().item())

    sorted_abs, order = torch.sort(flat_abs, stable=True)
    count_spec = compute_exact_rank_spec_from_sorted(sorted_abs, k_q)

    # Exact removed energy over the exact k_q selected elements in fp64
    e_zero_sum = float(sorted_abs[:k_q].to(torch.float64).pow(2).sum().item())
    total_energy_zero = float(sorted_abs.to(torch.float64).pow(2).sum().item())
    del sorted_abs

    mu_dev = mu_cond_nat.to(device=a32.device, dtype=torch.float32)
    sel_order = order[:k_q]
    sel_vals = flat_a[sel_order]
    sel_mu = mu_dev[sel_order % d_mlp]
    e_cm_sum = float((sel_vals - sel_mu).to(torch.float64).pow(2).sum().item())
    del sel_order, sel_vals, sel_mu, order

    return {
        "count_spec": count_spec,
        "removed_energy_zero_sum": e_zero_sum,
        "removed_energy_zero_mean": e_zero_sum / float(total),
        "total_energy_zero_sum": total_energy_zero,
        "removed_energy_cond_mean_sum": e_cm_sum,
        "removed_energy_cond_mean_mean": e_cm_sum / float(total),
        "heldout_cal_tau_frac_nat": heldout_cal_tau_frac_nat,
    }


def _pick_closest_cumulative_rank(cum_energy: torch.Tensor, target_sum: float) -> Tuple[int, float]:
    """Pick exact 1-indexed rank k in [1, M] whose cumulative energy is closest to target_sum."""
    m = int(cum_energy.numel())
    t = torch.tensor(float(target_sum), dtype=torch.float64, device=cum_energy.device)
    idx = int(torch.searchsorted(cum_energy, t, right=False).item())
    if idx <= 0:
        k = 1
    elif idx >= m:
        k = m
    else:
        err_hi = abs(float(cum_energy[idx].item()) - float(target_sum))
        err_lo = abs(float(cum_energy[idx - 1].item()) - float(target_sum))
        k = idx + 1 if err_hi <= err_lo else idx
    achieved = float(cum_energy[k - 1].item())
    return k, achieved


def compute_rotated_eval_specs(
    z_eval: torch.Tensor,
    mu_cond_rot: torch.Tensor,
    cal_tau_rot: float,
    q: float,
    target_energy_zero_sum: float,
    target_energy_cond_mean_sum: float,
) -> Dict[str, Any]:
    """Compute count-matched AND energy-matched rotated specs (zero & cond_mean) from one sort."""
    z32 = z_eval.to(torch.float32)
    if z32.ndim != 2:
        z32 = z32.reshape(-1, z32.shape[-1])
    n_tok, d_mlp = int(z32.shape[0]), int(z32.shape[1])
    total = n_tok * d_mlp
    k_q = max(1, min(total - 1, int(round(float(q) * total))))

    flat_z = z32.reshape(-1)
    flat_abs = flat_z.abs()
    heldout_cal_tau_frac_rot = float((flat_abs <= float(cal_tau_rot)).to(torch.float64).mean().item())

    sorted_abs, order = torch.sort(flat_abs, stable=True)
    count_spec = compute_exact_rank_spec_from_sorted(sorted_abs, k_q)

    # Cumulative squared energy in ascending |z| order (fp64)
    cum_zero = torch.cumsum(sorted_abs.to(torch.float64).pow(2), dim=0)
    rot_count_e_zero_sum = float(cum_zero[k_q - 1].item())
    k_e_zero, e_zero_achieved = _pick_closest_cumulative_rank(cum_zero, target_energy_zero_sum)
    energy_zero_spec = compute_exact_rank_spec_from_sorted(sorted_abs, k_e_zero)
    del cum_zero

    # Cumulative centered squared energy (z - mu_cond_rot)^2 in ascending |z| order (fp64)
    mu_dev = mu_cond_rot.to(device=z32.device, dtype=torch.float32)
    centered_sorted = (flat_z[order] - mu_dev[order % d_mlp]).to(torch.float64)
    centered_sorted.pow_(2)
    cum_cm = torch.cumsum(centered_sorted, dim=0)
    del centered_sorted, order
    rot_count_e_cm_sum = float(cum_cm[k_q - 1].item())
    k_e_cm, e_cm_achieved = _pick_closest_cumulative_rank(cum_cm, target_energy_cond_mean_sum)
    energy_cm_spec = compute_exact_rank_spec_from_sorted(sorted_abs, k_e_cm)
    del cum_cm, sorted_abs

    f1_zero = float(target_energy_zero_sum / max(rot_count_e_zero_sum, 1e-30))
    f1_cm = float(target_energy_cond_mean_sum / max(rot_count_e_cm_sum, 1e-30))
    err_zero = abs(e_zero_achieved - float(target_energy_zero_sum)) / max(float(target_energy_zero_sum), 1e-30)
    err_cm = abs(e_cm_achieved - float(target_energy_cond_mean_sum)) / max(float(target_energy_cond_mean_sum), 1e-30)

    return {
        "count_spec": count_spec,
        "energy_zero_spec": energy_zero_spec,
        "energy_cond_mean_spec": energy_cm_spec,
        "removed_energy_rot_count_zero_sum": rot_count_e_zero_sum,
        "removed_energy_rot_count_zero_mean": rot_count_e_zero_sum / float(total),
        "removed_energy_rot_count_cond_mean_sum": rot_count_e_cm_sum,
        "removed_energy_rot_count_cond_mean_mean": rot_count_e_cm_sum / float(total),
        "removed_energy_rot_energy_zero_sum": e_zero_achieved,
        "removed_energy_rot_energy_zero_mean": e_zero_achieved / float(total),
        "removed_energy_rot_energy_cond_mean_sum": e_cm_achieved,
        "removed_energy_rot_energy_cond_mean_mean": e_cm_achieved / float(total),
        "F1_global_removed_energy_zero": f1_zero,
        "F1_global_removed_energy_cond_mean": f1_cm,
        "energy_match_rel_err_zero": float(err_zero),
        "energy_match_rel_err_cond_mean": float(err_cm),
        "heldout_cal_tau_frac_rot": heldout_cal_tau_frac_rot,
    }


class ExactRankAblationTracker:
    """Deterministic cross-batch tracker enforcing exact global ablated element count."""

    def __init__(self, spec: ExactRankSpec) -> None:
        self.spec = spec
        self.eq_budget_remaining: int = int(spec.n_eq_needed)
        self.ablated_count: int = 0
        self.total_count: int = 0
        self.removed_energy_sum: float = 0.0

    def apply_mask_and_ablate(
        self,
        z32: torch.Tensor,
        mode: Literal["zero", "cond_mean"],
        mu_dev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tau_dev = self.spec.tau.to(device=z32.device, dtype=torch.float32)
        abs_z = z32.abs()
        lt_mask = abs_z < tau_dev

        if self.eq_budget_remaining > 0:
            eq_mask = abs_z == tau_dev
            n_eq_batch = int(eq_mask.sum().item())
            if n_eq_batch > 0:
                if n_eq_batch <= self.eq_budget_remaining:
                    weak_mask = lt_mask | eq_mask
                    self.eq_budget_remaining -= n_eq_batch
                else:
                    eq_flat_idx = torch.nonzero(eq_mask.reshape(-1), as_tuple=False).squeeze(-1)
                    chosen = eq_flat_idx[: self.eq_budget_remaining]
                    eq_take = torch.zeros(abs_z.numel(), dtype=torch.bool, device=z32.device)
                    eq_take[chosen] = True
                    weak_mask = lt_mask | eq_take.view_as(abs_z)
                    self.eq_budget_remaining = 0
            else:
                weak_mask = lt_mask
        else:
            weak_mask = lt_mask

        self.ablated_count += int(weak_mask.sum().item())
        self.total_count += int(weak_mask.numel())

        if mode == "zero":
            removed = torch.where(weak_mask, z32, torch.zeros_like(z32))
            self.removed_energy_sum += float(removed.to(torch.float64).pow(2).sum().item())
            return torch.where(weak_mask, torch.zeros_like(z32), z32)
        else:
            assert mu_dev is not None
            mu_exp = mu_dev.expand_as(z32)
            diff = torch.where(weak_mask, z32 - mu_exp, torch.zeros_like(z32))
            self.removed_energy_sum += float(diff.to(torch.float64).pow(2).sum().item())
            return torch.where(weak_mask, mu_exp, z32)

    @property
    def actual_frac(self) -> float:
        return float(self.ablated_count) / max(1, self.total_count)


@torch.inference_mode()
def capture_down_proj_inputs_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    attention_mask: Optional[torch.Tensor] = None,
) -> Dict[int, torch.Tensor]:
    """Capture `down_proj` pre-inputs [N, T, d_mlp] in fp32 on CPU across batches."""
    layers_list = [int(l) for l in layers]
    buffers: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_list}
    n = int(input_ids.shape[0])

    for start in range(0, n, batch_size):
        b_ids = input_ids[start : start + batch_size].to(device)
        b_mask = attention_mask[start : start + batch_size].to(device) if attention_mask is not None else None
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for l in layers_list:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured[l_key] = args[0].detach().to(device="cpu", dtype=torch.float32)
                return _hook
            handles.append(adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))
        try:
            if b_mask is not None:
                _ = model(input_ids=b_ids, attention_mask=b_mask)
            else:
                _ = model(input_ids=b_ids)
        finally:
            for h in handles:
                h.remove()

        for l in layers_list:
            buffers[l].append(captured[l])

    return {l: torch.cat(buffers[l], dim=0) for l in layers_list}


def _reduce_per_block_kl_and_nll(
    kl_tok: torch.Tensor,
    nll_tok: torch.Tensor,
    score_mask: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce token-level fp64 KL and NLL tensors to `(kl_sum, nll_sum, count)` per row."""
    if score_mask is not None:
        m = score_mask.to(device=kl_tok.device, dtype=torch.float64)
        kl_row = (kl_tok * m).sum(dim=1)
        nll_row = (nll_tok * m).sum(dim=1)
        cnt_row = m.sum(dim=1)
    else:
        kl_row = kl_tok.sum(dim=1)
        nll_row = nll_tok.sum(dim=1)
        cnt_row = torch.full((kl_tok.shape[0],), float(kl_tok.shape[1]), dtype=torch.float64, device=kl_tok.device)

    return (
        kl_row.detach().cpu().numpy(),
        nll_row.detach().cpu().numpy(),
        cnt_row.detach().cpu().numpy(),
    )


def _per_block_kl_and_nll(
    base_logits: torch.Tensor,
    abl_logits: torch.Tensor,
    targets: torch.Tensor,
    score_mask: Optional[torch.Tensor] = None,
    chunk_tokens: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(kl_sum_per_row, nll_sum_per_row, count_per_row)` using exact chunked fp64 Bregman KL."""
    kl_tok, nll_tok = _kl_and_nll_from_logits_exact_fp64(
        base_logits, abl_logits, targets, chunk_tokens=chunk_tokens
    )
    return _reduce_per_block_kl_and_nll(kl_tok, nll_tok, score_mask=score_mask)


def _aggregate_block_means(
    kl_sums: np.ndarray,
    nll_sums: np.ndarray,
    counts: np.ndarray,
    nll_clean_per_block: np.ndarray,
) -> Dict[str, Any]:
    """Convert per-block sums to exact token-weighted corpus means and per-block vectors."""
    safe_counts = np.maximum(counts, 1.0)
    kl_blk = kl_sums / safe_counts
    nll_blk = nll_sums / safe_counts
    dp_nll_blk = 100.0 * (nll_blk - nll_clean_per_block) / np.maximum(nll_clean_per_block, 1e-12)

    tot_tok = float(np.sum(counts))
    kl_mean = float(np.sum(kl_sums) / max(tot_tok, 1.0))
    nll_mean = float(np.sum(nll_sums) / max(tot_tok, 1.0))
    nll_clean_mean = float(np.sum(nll_clean_per_block * counts) / max(tot_tok, 1.0))
    dp_nll_corpus = _safe_delta_pct_nll(nll_mean, nll_clean_mean)

    return {
        "kl_mean": kl_mean,
        "nll_mean": nll_mean,
        "nll_clean_mean": nll_clean_mean,
        "delta_pct_nll": dp_nll_corpus,
        "nll_inversion": bool(dp_nll_corpus < 0.0),
        "kl_per_block": kl_blk,
        "nll_per_block": nll_blk,
        "delta_pct_nll_per_block": dp_nll_blk,
    }


@torch.inference_mode()
def evaluate_part_a_domain_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    domain_corpus: Dict[str, Any],
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    rot_orth_meta: Dict[Tuple[int, int], Dict[str, float]],
    k_rot: int = DEFAULT_K_ROT,
    q: float = Q_ABLATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run Part A single-layer matched-fraction + energy-matched evaluation in pure fp32."""
    if device is None:
        device = next(model.parameters()).device

    cal_ids: torch.Tensor = domain_corpus["cal_ids"]
    eval_ids: torch.Tensor = domain_corpus["eval_ids"]
    eval_cluster_ids: List[str] = list(domain_corpus["eval_cluster_ids"])
    cal_cluster_ids: List[str] = list(domain_corpus["cal_cluster_ids"])
    assert set(cal_cluster_ids).isdisjoint(set(eval_cluster_ids)), "Part A cal/eval clusters overlap!"
    assert int(domain_corpus["census"]["cal_pad_count"]) == 0
    assert int(domain_corpus["census"]["eval_pad_count"]) == 0

    layers_list = [int(l) for l in layers]
    n_eval, seq_len = int(eval_ids.shape[0]), int(eval_ids.shape[1])

    # Pass 1a & 1b: capture unablated cal & eval activations at all probe layers
    a_cal_by_l = capture_down_proj_inputs_fp32(model, adapter, cal_ids, layers_list, batch_size, device)
    a_eval_by_l = capture_down_proj_inputs_fp32(model, adapter, eval_ids, layers_list, batch_size, device)

    # Precompute exact thresholds, conditional bulk means (on cal), and energy-matched specs
    # Stream strictly ONE rotation matrix onto GPU at a time!
    layer_prep: Dict[int, Dict[str, Any]] = {}
    for l in layers_list:
        a_cal_flat = a_cal_by_l[l].reshape(-1, adapter.d_mlp).to(device=device, dtype=torch.float32)
        a_eval_flat = a_eval_by_l[l].reshape(-1, adapter.d_mlp).to(device=device, dtype=torch.float32)

        cal_tau_nat, mu_cond_nat, cal_nat_meta = compute_cal_global_threshold_and_mu_cond(a_cal_flat, q)
        nat_eval_spec = compute_native_eval_specs(a_eval_flat, mu_cond_nat, cal_tau_nat, q)

        rot_specs_k: Dict[int, Dict[str, Any]] = {}
        for k in range(k_rot):
            r_dev = rot_bank_cpu[(l, k)].to(device=device, dtype=torch.float32)
            # Compute rotated activations with exact same batch chunking as Pass 2 for bitwise parity
            z_cal_chunks = []
            for s in range(0, int(cal_ids.shape[0]), batch_size):
                ac_b = a_cal_by_l[l][s : s + batch_size].to(device=device, dtype=torch.float32)
                z_cal_chunks.append(torch.matmul(ac_b, r_dev.t()).reshape(-1, adapter.d_mlp))
            z_cal_flat = torch.cat(z_cal_chunks, dim=0)
            del z_cal_chunks

            cal_tau_rot, mu_cond_rot, cal_rot_meta = compute_cal_global_threshold_and_mu_cond(z_cal_flat, q)
            del z_cal_flat

            z_eval_chunks = []
            for s in range(0, n_eval, batch_size):
                ae_b = a_eval_by_l[l][s : s + batch_size].to(device=device, dtype=torch.float32)
                z_eval_chunks.append(torch.matmul(ae_b, r_dev.t()).reshape(-1, adapter.d_mlp))
            z_eval_flat = torch.cat(z_eval_chunks, dim=0)
            del z_eval_chunks, r_dev

            rot_eval_spec = compute_rotated_eval_specs(
                z_eval=z_eval_flat,
                mu_cond_rot=mu_cond_rot,
                cal_tau_rot=cal_tau_rot,
                q=q,
                target_energy_zero_sum=nat_eval_spec["removed_energy_zero_sum"],
                target_energy_cond_mean_sum=nat_eval_spec["removed_energy_cond_mean_sum"],
            )
            del z_eval_flat

            rot_specs_k[k] = {
                "cal_meta": cal_rot_meta,
                "mu_cond_rot": mu_cond_rot,
                "eval_spec": rot_eval_spec,
            }

        del a_cal_flat, a_eval_flat
        # Free raw CPU activations for layer l immediately
        del a_cal_by_l[l], a_eval_by_l[l]
        if device.type == "cuda":
            torch.cuda.empty_cache()

        layer_prep[l] = {
            "cal_nat_meta": cal_nat_meta,
            "mu_cond_nat": mu_cond_nat,
            "nat_eval_spec": nat_eval_spec,
            "rot_specs": rot_specs_k,
        }

    del a_cal_by_l, a_eval_by_l
    gc.collect()

    # Allocate trackers and per-block accumulators for Pass 2 (batch-major: single baseline pass!)
    nll_clean_sums = np.zeros(n_eval, dtype=np.float64)
    tok_counts = np.zeros(n_eval, dtype=np.float64)

    nat_trackers: Dict[Tuple[int, str], ExactRankAblationTracker] = {}
    nat_kl_sums: Dict[Tuple[int, str], np.ndarray] = {}
    nat_nll_sums: Dict[Tuple[int, str], np.ndarray] = {}

    rot_trackers: Dict[Tuple[int, int, str], ExactRankAblationTracker] = {}
    rot_kl_sums: Dict[Tuple[int, int, str], np.ndarray] = {}
    rot_nll_sums: Dict[Tuple[int, int, str], np.ndarray] = {}
    id_kl_sums: Dict[Tuple[int, int], np.ndarray] = {}
    id_max_tok_kl: Dict[Tuple[int, int], float] = {}

    for l in layers_list:
        nat_spec = layer_prep[l]["nat_eval_spec"]["count_spec"]
        for mode in ("zero", "cond_mean"):
            nat_trackers[(l, mode)] = ExactRankAblationTracker(nat_spec)
            nat_kl_sums[(l, mode)] = np.zeros(n_eval, dtype=np.float64)
            nat_nll_sums[(l, mode)] = np.zeros(n_eval, dtype=np.float64)
        for k in range(k_rot):
            r_eval = layer_prep[l]["rot_specs"][k]["eval_spec"]
            id_kl_sums[(l, k)] = np.zeros(n_eval, dtype=np.float64)
            id_max_tok_kl[(l, k)] = 0.0
            for cond_key, sp in (
                ("rot_zero", r_eval["count_spec"]),
                ("rot_cond_mean", r_eval["count_spec"]),
                ("rot_energy_zero", r_eval["energy_zero_spec"]),
                ("rot_energy_cond_mean", r_eval["energy_cond_mean_spec"]),
            ):
                rot_trackers[(l, k, cond_key)] = ExactRankAblationTracker(sp)
                rot_kl_sums[(l, k, cond_key)] = np.zeros(n_eval, dtype=np.float64)
                rot_nll_sums[(l, k, cond_key)] = np.zeros(n_eval, dtype=np.float64)

    # Pass 2: Batch-major single-layer evaluation (only 1 unablated pass, 1 R_{l,k} on GPU at a time)
    for start in range(0, n_eval, batch_size):
        end = min(n_eval, start + batch_size)
        b_ids = eval_ids[start:end].to(device)
        targets = b_ids[:, 1:]

        out_base = model(input_ids=b_ids)
        base_logits = out_base.logits[:, :-1, :].to(torch.float32)
        del out_base
        base_nll_tok = nll_from_logits_exact_fp64(base_logits, targets)
        nll_clean_sums[start:end] = base_nll_tok.sum(dim=1).detach().cpu().numpy()
        tok_counts[start:end] = float(targets.shape[1])
        del base_nll_tok

        for l in layers_list:
            down_mod = adapter._down_proj_module(l)
            mu_nat_dev = layer_prep[l]["mu_cond_nat"].to(device=device, dtype=torch.float32)

            # Native zero & cond_mean (single layer l only)
            for mode in ("zero", "cond_mean"):
                tracker = nat_trackers[(l, mode)]

                def _make_nat_hook(m_mode: Literal["zero", "cond_mean"], tr: ExactRankAblationTracker):
                    def _hook(_mod, args):
                        a = args[0]
                        a_mod = tr.apply_mask_and_ablate(
                            a.to(torch.float32),
                            mode=m_mode,
                            mu_dev=mu_nat_dev if m_mode == "cond_mean" else None,
                        )
                        return (a_mod.to(a.dtype),) + args[1:]
                    return _hook

                h = down_mod.register_forward_pre_hook(_make_nat_hook(mode, tracker))
                try:
                    abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                finally:
                    h.remove()
                kl_r, nll_r, _ = _per_block_kl_and_nll(base_logits, abl_logits, targets)
                nat_kl_sums[(l, mode)][start:end] = kl_r
                nat_nll_sums[(l, mode)][start:end] = nll_r
                del abl_logits

            del mu_nat_dev

            # Rotated conditions (stream strictly ONE R_{l,k} to GPU at a time)
            for k in range(k_rot):
                r_dev = rot_bank_cpu[(l, k)].to(device=device, dtype=torch.float32)
                mu_rot_dev = layer_prep[l]["rot_specs"][k]["mu_cond_rot"].to(device=device, dtype=torch.float32)

                # 1. Single-layer identity control: (a @ R^T) @ R with 0 elements ablated
                def _id_hook(_mod, args):
                    a = args[0]
                    a_rt = torch.matmul(torch.matmul(a.to(torch.float32), r_dev.t()), r_dev)
                    return (a_rt.to(a.dtype),) + args[1:]

                h_id = down_mod.register_forward_pre_hook(_id_hook)
                try:
                    id_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                finally:
                    h_id.remove()
                id_kl_tok = kl_div_from_logits_exact_fp64(base_logits, id_logits)
                id_kl_sums[(l, k)][start:end] = id_kl_tok.sum(dim=1).detach().cpu().numpy()
                id_max_tok_kl[(l, k)] = max(id_max_tok_kl[(l, k)], float(id_kl_tok.max().item()))
                del id_logits, id_kl_tok

                # 2. Count-matched & Energy-matched rotated zero & cond_mean
                for cond_key, m_mode in (
                    ("rot_zero", "zero"),
                    ("rot_cond_mean", "cond_mean"),
                    ("rot_energy_zero", "zero"),
                    ("rot_energy_cond_mean", "cond_mean"),
                ):
                    tracker = rot_trackers[(l, k, cond_key)]

                    def _make_rot_hook(mm: Literal["zero", "cond_mean"], tr: ExactRankAblationTracker):
                        def _hook(_mod, args):
                            a = args[0]
                            z = torch.matmul(a.to(torch.float32), r_dev.t())
                            z_mod = tr.apply_mask_and_ablate(
                                z,
                                mode=mm,
                                mu_dev=mu_rot_dev if mm == "cond_mean" else None,
                            )
                            a_out = torch.matmul(z_mod, r_dev)
                            return (a_out.to(a.dtype),) + args[1:]
                        return _hook

                    h_r = down_mod.register_forward_pre_hook(_make_rot_hook(m_mode, tracker))
                    try:
                        abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                    finally:
                        h_r.remove()
                    kl_r, nll_r, _ = _per_block_kl_and_nll(base_logits, abl_logits, targets)
                    rot_kl_sums[(l, k, cond_key)][start:end] = kl_r
                    rot_nll_sums[(l, k, cond_key)][start:end] = nll_r
                    del abl_logits

                del r_dev, mu_rot_dev

        del base_logits, b_ids, targets

    nll_clean_blk = nll_clean_sums / np.maximum(tok_counts, 1.0)
    nll_clean_corpus = float(np.sum(nll_clean_sums) / max(float(np.sum(tok_counts)), 1.0))

    # Assemble per-layer summaries, hard-assert mechanical gates, and run cluster bootstrap
    per_layer_out: Dict[str, Any] = {}
    all_frac_diffs: List[float] = []
    max_identity_kl = 0.0

    # For 4-layer mean summaries (per mode)
    layer_nat_kl_blks: Dict[str, List[np.ndarray]] = {"zero": [], "cond_mean": []}
    layer_nat_nll_blks: Dict[str, List[np.ndarray]] = {"zero": [], "cond_mean": []}
    layer_rot_kl_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }
    layer_rot_nll_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }
    layer_rote_kl_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }
    layer_rote_nll_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }
    layer_nat_fracs: Dict[str, List[float]] = {"zero": [], "cond_mean": []}
    layer_rot_fracs_by_k: Dict[str, List[List[float]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }

    for l in layers_list:
        nat_prep = layer_prep[l]["nat_eval_spec"]
        id_kls_k: List[float] = []
        id_max_tok_k: List[float] = []
        orth_fp64_k: List[float] = []
        orth_fp32_k: List[float] = []
        for k in range(k_rot):
            id_kl_mean = float(np.sum(id_kl_sums[(l, k)]) / max(float(np.sum(tok_counts)), 1.0))
            assert id_kl_mean < IDENTITY_KL_GATE, (
                f"Single-layer identity control failed at layer {l} rot {k}: "
                f"kl={id_kl_mean:.3e} >= {IDENTITY_KL_GATE:.1e}"
            )
            max_identity_kl = max(max_identity_kl, id_kl_mean)
            id_kls_k.append(id_kl_mean)
            id_max_tok_k.append(float(id_max_tok_kl[(l, k)]))
            orth_fp64_k.append(float(rot_orth_meta[(l, k)]["orth_err_fp64"]))
            orth_fp32_k.append(float(rot_orth_meta[(l, k)]["orth_err_fp32"]))

        mode_results: Dict[str, Any] = {}
        for mode in ("zero", "cond_mean"):
            rot_key = "rot_zero" if mode == "zero" else "rot_cond_mean"
            rote_key = "rot_energy_zero" if mode == "zero" else "rot_energy_cond_mean"

            nat_agg = _aggregate_block_means(
                nat_kl_sums[(l, mode)], nat_nll_sums[(l, mode)], tok_counts, nll_clean_blk
            )
            nat_tr = nat_trackers[(l, mode)]
            frac_nat = nat_tr.actual_frac

            layer_nat_kl_blks[mode].append(nat_agg["kl_per_block"])
            layer_nat_nll_blks[mode].append(nat_agg["nll_per_block"])
            layer_nat_fracs[mode].append(frac_nat)

            rot_aggs_k = []
            rote_aggs_k = []
            frac_rot_k = []
            frac_rote_k = []
            frac_diff_k = []
            rot_over_nat_kl_k = []
            rote_over_nat_kl_k = []
            f1_energy_k = []
            energy_match_err_k = []
            heldout_cal_tau_rot_k = []
            heldout_cal_tau_diff_k = []

            for k in range(k_rot):
                r_agg = _aggregate_block_means(
                    rot_kl_sums[(l, k, rot_key)], rot_nll_sums[(l, k, rot_key)], tok_counts, nll_clean_blk
                )
                re_agg = _aggregate_block_means(
                    rot_kl_sums[(l, k, rote_key)], rot_nll_sums[(l, k, rote_key)], tok_counts, nll_clean_blk
                )
                rot_aggs_k.append(r_agg)
                rote_aggs_k.append(re_agg)

                layer_rot_kl_blks_by_k[mode][k].append(r_agg["kl_per_block"])
                layer_rot_nll_blks_by_k[mode][k].append(r_agg["nll_per_block"])
                layer_rote_kl_blks_by_k[mode][k].append(re_agg["kl_per_block"])
                layer_rote_nll_blks_by_k[mode][k].append(re_agg["nll_per_block"])

                f_r = rot_trackers[(l, k, rot_key)].actual_frac
                f_re = rot_trackers[(l, k, rote_key)].actual_frac
                f_diff = abs(frac_nat - f_r)
                assert f_diff < FRAC_DIFF_GATE, (
                    f"Exact fraction gate failed at layer {l} mode={mode} rot={k}: "
                    f"frac_nat={frac_nat:.6f}, frac_rot={f_r:.6f}, diff={f_diff:.3e} >= {FRAC_DIFF_GATE:.1e}"
                )
                all_frac_diffs.append(f_diff)
                frac_rot_k.append(f_r)
                frac_rote_k.append(f_re)
                frac_diff_k.append(frac_nat - f_r)
                layer_rot_fracs_by_k[mode][k].append(f_r)

                rot_over_nat_kl_k.append(float(r_agg["kl_mean"] / max(nat_agg["kl_mean"], 1e-30)))
                rote_over_nat_kl_k.append(float(re_agg["kl_mean"] / max(nat_agg["kl_mean"], 1e-30)))

                r_es = layer_prep[l]["rot_specs"][k]["eval_spec"]
                f1_energy_k.append(
                    float(
                        r_es["F1_global_removed_energy_zero"]
                        if mode == "zero"
                        else r_es["F1_global_removed_energy_cond_mean"]
                    )
                )
                energy_match_err_k.append(
                    float(
                        r_es["energy_match_rel_err_zero"]
                        if mode == "zero"
                        else r_es["energy_match_rel_err_cond_mean"]
                    )
                )
                heldout_cal_tau_rot_k.append(float(r_es["heldout_cal_tau_frac_rot"]))
                heldout_cal_tau_diff_k.append(
                    float(nat_prep["heldout_cal_tau_frac_nat"] - r_es["heldout_cal_tau_frac_rot"])
                )

            # Mean across K rotations per block for cluster paired bootstrap
            rot_kl_blk_mean = np.mean([a["kl_per_block"] for a in rot_aggs_k], axis=0)
            rot_nll_blk_mean = np.mean([a["nll_per_block"] for a in rot_aggs_k], axis=0)
            rot_dp_nll_blk_mean = np.mean([a["delta_pct_nll_per_block"] for a in rot_aggs_k], axis=0)
            rote_kl_blk_mean = np.mean([a["kl_per_block"] for a in rote_aggs_k], axis=0)
            rote_nll_blk_mean = np.mean([a["nll_per_block"] for a in rote_aggs_k], axis=0)
            rote_dp_nll_blk_mean = np.mean([a["delta_pct_nll_per_block"] for a in rote_aggs_k], axis=0)

            boot_layer = paired_cluster_bootstrap_metrics(
                kl_nat_per_block=nat_agg["kl_per_block"],
                kl_rot_per_block=rot_kl_blk_mean,
                nll_clean_per_block=nll_clean_blk,
                nll_nat_per_block=nat_agg["nll_per_block"],
                nll_rot_per_block=rot_nll_blk_mean,
                cluster_ids=eval_cluster_ids,
                token_weights=tok_counts,
                kl_rot_energy_per_block=rote_kl_blk_mean,
                nll_rot_energy_per_block=rote_nll_blk_mean,
                n_boot=n_boot,
                seed=seed + l * 131 + (0 if mode == "zero" else 7),
            )

            mean_kl_rot = float(np.mean([a["kl_mean"] for a in rot_aggs_k]))
            mean_kl_rote = float(np.mean([a["kl_mean"] for a in rote_aggs_k]))
            mean_dp_rot = float(np.mean([a["delta_pct_nll"] for a in rot_aggs_k]))
            mean_dp_rote = float(np.mean([a["delta_pct_nll"] for a in rote_aggs_k]))

            mode_results[mode] = {
                "kl_nat": float(nat_agg["kl_mean"]),
                "kl_rot": summarize_across_rotations([a["kl_mean"] for a in rot_aggs_k]),
                "rot_over_nat_kl": summarize_across_rotations(rot_over_nat_kl_k),
                "kl_rot_energy_matched": summarize_across_rotations([a["kl_mean"] for a in rote_aggs_k]),
                "rot_energy_over_nat_kl": summarize_across_rotations(rote_over_nat_kl_k),
                "nll_clean": float(nll_clean_corpus),
                "nll_nat": float(nat_agg["nll_mean"]),
                "nll_rot": summarize_across_rotations([a["nll_mean"] for a in rot_aggs_k]),
                "delta_pct_nll_nat": float(nat_agg["delta_pct_nll"]),
                "delta_pct_nll_rot": summarize_across_rotations([a["delta_pct_nll"] for a in rot_aggs_k]),
                "delta_pct_nll_rot_energy_matched": summarize_across_rotations(
                    [a["delta_pct_nll"] for a in rote_aggs_k]
                ),
                "delta_pct_nll_diff_rot_minus_nat": float(mean_dp_rot - nat_agg["delta_pct_nll"]),
                "rot_over_nat_delta_pct_nll": _safe_ratio(mean_dp_rot, nat_agg["delta_pct_nll"]),
                "nll_inversion_nat": bool(nat_agg["nll_inversion"]),
                "nll_inversion_rot_any": bool(any(a["nll_inversion"] for a in rot_aggs_k)),
                "actual_frac_nat": float(frac_nat),
                "actual_frac_rot": summarize_across_rotations(frac_rot_k),
                "actual_frac_rot_energy_matched": summarize_across_rotations(frac_rote_k),
                "max_abs_frac_diff": float(max(abs(d) for d in frac_diff_k)),
                "gate_frac_pass": bool(all(abs(d) < FRAC_DIFF_GATE for d in frac_diff_k)),
                "removed_energy_nat_mean": float(
                    nat_prep["removed_energy_zero_mean"]
                    if mode == "zero"
                    else nat_prep["removed_energy_cond_mean_mean"]
                ),
                "realized_hook_removed_energy_nat_mean": float(
                    nat_tr.removed_energy_sum / max(1, nat_tr.total_count)
                ),
                "realized_hook_removed_energy_rot_count_mean": summarize_across_rotations([
                    float(rot_trackers[(l, k, rot_key)].removed_energy_sum / max(1, rot_trackers[(l, k, rot_key)].total_count))
                    for k in range(k_rot)
                ]),
                "realized_hook_removed_energy_rot_energy_mean": summarize_across_rotations([
                    float(rot_trackers[(l, k, rote_key)].removed_energy_sum / max(1, rot_trackers[(l, k, rote_key)].total_count))
                    for k in range(k_rot)
                ]),
                "F1_global_removed_energy": summarize_across_rotations(f1_energy_k),
                "energy_match_rel_err": summarize_across_rotations(energy_match_err_k),
                "heldout_cal_tau_frac_nat": float(nat_prep["heldout_cal_tau_frac_nat"]),
                "heldout_cal_tau_frac_rot": summarize_across_rotations(heldout_cal_tau_rot_k),
                "heldout_cal_tau_frac_diff": summarize_across_rotations(heldout_cal_tau_diff_k),
                "cluster_bootstrap": boot_layer,
                "per_block": {
                    "cluster_ids": eval_cluster_ids,
                    "n_scored_tokens": [int(c) for c in tok_counts.tolist()],
                    "nll_clean": [float(x) for x in nll_clean_blk.tolist()],
                    "kl_nat": [float(x) for x in nat_agg["kl_per_block"].tolist()],
                    "kl_rot_mean_over_k": [float(x) for x in rot_kl_blk_mean.tolist()],
                    "kl_rot_energy_mean_over_k": [float(x) for x in rote_kl_blk_mean.tolist()],
                    "delta_pct_nll_nat": [float(x) for x in nat_agg["delta_pct_nll_per_block"].tolist()],
                    "delta_pct_nll_rot_mean_over_k": [float(x) for x in rot_dp_nll_blk_mean.tolist()],
                    "delta_pct_nll_rot_energy_mean_over_k": [float(x) for x in rote_dp_nll_blk_mean.tolist()],
                },
                "ratio_of_means_rot_over_nat_kl": float(mean_kl_rot / max(nat_agg["kl_mean"], 1e-30)),
                "ratio_of_means_rot_energy_over_nat_kl": float(mean_kl_rote / max(nat_agg["kl_mean"], 1e-30)),
                "delta_pct_nll_rot_energy_minus_nat": float(mean_dp_rote - nat_agg["delta_pct_nll"]),
            }

        per_layer_out[str(l)] = {
            "layer": int(l),
            "q_target": float(q),
            "tau_nat_eval": float(nat_prep["count_spec"].tau.item()),
            "cal_nat_meta": layer_prep[l]["cal_nat_meta"],
            "identity_control": {
                "kl": summarize_across_rotations(id_kls_k),
                "max_token_kl": summarize_across_rotations(id_max_tok_k),
                "orth_err_fp64": summarize_across_rotations(orth_fp64_k),
                "orth_err_fp32": summarize_across_rotations(orth_fp32_k),
                "gate_pass": bool(all(v < IDENTITY_KL_GATE for v in id_kls_k)),
            },
            "modes": mode_results,
        }

    # 4-layer mean summaries per mode (with hard fraction gate + cluster paired bootstrap)
    four_layer_summary: Dict[str, Any] = {}
    for mode in ("zero", "cond_mean"):
        nat_kl_blk_4l = np.mean(layer_nat_kl_blks[mode], axis=0)
        nat_nll_blk_4l = np.mean(layer_nat_nll_blks[mode], axis=0)
        rot_kl_blk_4l_by_k = [np.mean(layer_rot_kl_blks_by_k[mode][k], axis=0) for k in range(k_rot)]
        rot_nll_blk_4l_by_k = [np.mean(layer_rot_nll_blks_by_k[mode][k], axis=0) for k in range(k_rot)]
        rote_kl_blk_4l_by_k = [np.mean(layer_rote_kl_blks_by_k[mode][k], axis=0) for k in range(k_rot)]
        rote_nll_blk_4l_by_k = [np.mean(layer_rote_nll_blks_by_k[mode][k], axis=0) for k in range(k_rot)]

        mean_frac_nat = float(np.mean(layer_nat_fracs[mode]))
        mean_frac_rot_by_k = [float(np.mean(layer_rot_fracs_by_k[mode][k])) for k in range(k_rot)]
        mean_frac_rot = float(np.mean(mean_frac_rot_by_k))
        mean_frac_diff = abs(mean_frac_nat - mean_frac_rot)
        assert mean_frac_diff < FRAC_DIFF_GATE, (
            f"4-layer mean fraction gate failed for mode={mode}: "
            f"nat={mean_frac_nat:.6f}, rot={mean_frac_rot:.6f}, diff={mean_frac_diff:.3e}"
        )

        w_norm = tok_counts / max(float(np.sum(tok_counts)), 1.0)
        kl_nat_4l = float(np.sum(w_norm * nat_kl_blk_4l))
        nll_nat_4l = float(np.sum(w_norm * nat_nll_blk_4l))
        dp_nat_4l = _safe_delta_pct_nll(nll_nat_4l, nll_clean_corpus)

        kl_rot_4l_k = [float(np.sum(w_norm * arr)) for arr in rot_kl_blk_4l_by_k]
        kl_rote_4l_k = [float(np.sum(w_norm * arr)) for arr in rote_kl_blk_4l_by_k]
        ratio_of_means_k = [v / max(kl_nat_4l, 1e-30) for v in kl_rot_4l_k]
        ratio_of_means_e_k = [v / max(kl_nat_4l, 1e-30) for v in kl_rote_4l_k]
        mean_of_layer_ratios_k = [
            float(
                np.mean([
                    per_layer_out[str(l)]["modes"][mode]["rot_over_nat_kl"]["values"][k]
                    for l in layers_list
                ])
            )
            for k in range(k_rot)
        ]
        mean_of_layer_ratios_e_k = [
            float(
                np.mean([
                    per_layer_out[str(l)]["modes"][mode]["rot_energy_over_nat_kl"]["values"][k]
                    for l in layers_list
                ])
            )
            for k in range(k_rot)
        ]

        dp_rot_4l_k = [_safe_delta_pct_nll(float(np.sum(w_norm * arr)), nll_clean_corpus) for arr in rot_nll_blk_4l_by_k]
        dp_rote_4l_k = [
            _safe_delta_pct_nll(float(np.sum(w_norm * arr)), nll_clean_corpus) for arr in rote_nll_blk_4l_by_k
        ]

        boot_4l = paired_cluster_bootstrap_metrics(
            kl_nat_per_block=nat_kl_blk_4l,
            kl_rot_per_block=np.mean(rot_kl_blk_4l_by_k, axis=0),
            nll_clean_per_block=nll_clean_blk,
            nll_nat_per_block=nat_nll_blk_4l,
            nll_rot_per_block=np.mean(rot_nll_blk_4l_by_k, axis=0),
            cluster_ids=eval_cluster_ids,
            token_weights=tok_counts,
            kl_rot_energy_per_block=np.mean(rote_kl_blk_4l_by_k, axis=0),
            nll_rot_energy_per_block=np.mean(rote_nll_blk_4l_by_k, axis=0),
            n_boot=n_boot,
            seed=seed + 9991 + (0 if mode == "zero" else 17),
        )

        four_layer_summary[mode] = {
            "kl_nat": kl_nat_4l,
            "kl_rot": summarize_across_rotations(kl_rot_4l_k),
            "ratio_of_means_rot_over_nat_kl": summarize_across_rotations(ratio_of_means_k),
            "mean_of_layer_rot_over_nat_kl": summarize_across_rotations(mean_of_layer_ratios_k),
            "kl_rot_energy_matched": summarize_across_rotations(kl_rote_4l_k),
            "ratio_of_means_rot_energy_over_nat_kl": summarize_across_rotations(ratio_of_means_e_k),
            "mean_of_layer_rot_energy_over_nat_kl": summarize_across_rotations(mean_of_layer_ratios_e_k),
            "nll_clean": nll_clean_corpus,
            "delta_pct_nll_nat": dp_nat_4l,
            "delta_pct_nll_rot": summarize_across_rotations(dp_rot_4l_k),
            "delta_pct_nll_rot_energy_matched": summarize_across_rotations(dp_rote_4l_k),
            "delta_pct_nll_diff_rot_minus_nat": float(np.mean(dp_rot_4l_k) - dp_nat_4l),
            "rot_over_nat_delta_pct_nll": _safe_ratio(float(np.mean(dp_rot_4l_k)), dp_nat_4l),
            "nll_inversion_nat": bool(dp_nat_4l < 0.0),
            "mean_actual_frac_nat": mean_frac_nat,
            "mean_actual_frac_rot": summarize_across_rotations(mean_frac_rot_by_k),
            "abs_mean_frac_diff": float(mean_frac_diff),
            "gate_frac_pass": bool(mean_frac_diff < FRAC_DIFF_GATE),
            "cluster_bootstrap": boot_4l,
        }

    return {
        "q": float(q),
        "k_rot": int(k_rot),
        "layers": layers_list,
        "n_docs": int(n_eval),
        "seq_len": int(seq_len),
        "nll_clean": float(nll_clean_corpus),
        "corpus_sha256": domain_corpus["sha256"],
        "census": domain_corpus["census"],
        "gates": {
            "pad_zero_pass": True,
            "cluster_disjoint_pass": True,
            "max_abs_frac_diff_all_cells": float(max(all_frac_diffs)) if all_frac_diffs else 0.0,
            "all_cells_frac_gate_pass": bool(all(d < FRAC_DIFF_GATE for d in all_frac_diffs)),
            "max_identity_kl": float(max_identity_kl),
            "all_identity_gate_pass": bool(max_identity_kl < IDENTITY_KL_GATE),
        },
        "layers_detail": per_layer_out,
        "four_layer_mean": four_layer_summary,
    }


# ---------------------------------------------------------------------------
# Part B: Proper 2x2 Padding Factorial Bridge + Arm 0/Arm 1/Arm 1b Equivalence
# ---------------------------------------------------------------------------

def calibrate_per_neuron_v5_thresholds_and_mu_cond(
    z_cal_2d: torch.Tensor,
    q: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact V5 per-neuron threshold `kthvalue(dim=0)` + `mu_cond` on the SAME support.

    Also returns `mu_uncond` (strictly for optional V5 4-layer uncond_mean diagnostic).
    Empty-bulk fallback for `mu_cond` is strictly `0.0`.
    """
    z32 = z_cal_2d.to(torch.float32)
    if z32.ndim != 2:
        raise ValueError(f"Expected 2D [N_tok, d_mlp], got {tuple(z32.shape)}")
    n_tok = int(z32.shape[0])
    if n_tok < 1:
        raise ValueError("Calibration support must have >= 1 token")
    k = max(1, min(n_tok, int(math.floor(float(q) * n_tok))))
    abs_z = z32.abs()
    tau = torch.kthvalue(abs_z, k=k, dim=0).values  # [d_mlp] fp32
    bulk_mask = abs_z <= tau
    counts = bulk_mask.sum(dim=0)
    sums = torch.where(bulk_mask, z32, torch.zeros_like(z32)).sum(dim=0, dtype=torch.float64)
    mu_cond = torch.where(
        counts > 0,
        sums / counts.clamp_min(1).to(torch.float64),
        torch.zeros_like(sums),
    ).to(torch.float32)
    mu_uncond = z32.to(torch.float64).mean(dim=0).to(torch.float32)
    return tau.detach().cpu(), mu_cond.detach().cpu(), mu_uncond.detach().cpu()


@torch.inference_mode()
def verify_rightpad_unablated_logit_parity_fp32(
    model: nn.Module,
    unpadded_eval_list: Sequence[torch.Tensor],
    padded_eval_ids: torch.Tensor,
    eval_real_mask: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Compare unablated real-token logits across Arm 0 (B=1), Arm 1 (rightpad+mask), Arm 1b (rightpad, mask=None)."""
    n_eval = len(unpadded_eval_list)
    max_diff_0_1 = 0.0
    max_diff_1_1b = 0.0
    max_diff_0_1b = 0.0
    sum_diff_0_1 = 0.0
    sum_diff_1_1b = 0.0
    total_elems = 0

    attn_mask_full = eval_real_mask.to(dtype=torch.long)

    for start in range(0, n_eval, batch_size):
        end = min(n_eval, start + batch_size)
        b_pad = padded_eval_ids[start:end].to(device)
        b_mask = attn_mask_full[start:end].to(device)

        logits_arm1 = model(input_ids=b_pad, attention_mask=b_mask).logits.to(torch.float32)
        logits_arm1b = model(input_ids=b_pad).logits.to(torch.float32)

        for local_i, global_i in enumerate(range(start, end)):
            seq_i = unpadded_eval_list[global_i].unsqueeze(0).to(device)
            L_i = int(seq_i.shape[1])
            logits_arm0 = model(input_ids=seq_i).logits[0].to(torch.float32)  # [L_i, V]
            l1_real = logits_arm1[local_i, :L_i, :]
            l1b_real = logits_arm1b[local_i, :L_i, :]

            d01 = (logits_arm0 - l1_real).abs()
            d11b = (l1_real - l1b_real).abs()
            d01b = (logits_arm0 - l1b_real).abs()

            max_diff_0_1 = max(max_diff_0_1, float(d01.max().item()))
            max_diff_1_1b = max(max_diff_1_1b, float(d11b.max().item()))
            max_diff_0_1b = max(max_diff_0_1b, float(d01b.max().item()))
            sum_diff_0_1 += float(d01.sum(dtype=torch.float64).item())
            sum_diff_1_1b += float(d11b.sum(dtype=torch.float64).item())
            total_elems += int(d01.numel())
            del seq_i, logits_arm0, d01, d11b, d01b

        del b_pad, b_mask, logits_arm1, logits_arm1b

    return {
        "max_abs_real_logit_diff_arm0_vs_arm1": max_diff_0_1,
        "mean_abs_real_logit_diff_arm0_vs_arm1": sum_diff_0_1 / max(1, total_elems),
        "max_abs_real_logit_diff_arm1_vs_arm1b": max_diff_1_1b,
        "mean_abs_real_logit_diff_arm1_vs_arm1b": sum_diff_1_1b / max(1, total_elems),
        "max_abs_real_logit_diff_arm0_vs_arm1b": max_diff_0_1b,
    }


def _build_per_neuron_calib_dict(
    a_cal_by_l: Dict[int, torch.Tensor],
    cal_mask: Optional[torch.Tensor],
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    k_rot: int,
    q: float,
    device: torch.device,
) -> Dict[int, Dict[str, Any]]:
    """Build per-neuron `(tau, mu_cond, mu_uncond)` on specified support (`cal_mask` or all)."""
    calib: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        li = int(l)
        a_l = a_cal_by_l[li]  # [N, T, d_mlp] or already [N_tok, d_mlp]
        if cal_mask is not None:
            a_2d = a_l[cal_mask].to(device=device, dtype=torch.float32)
        else:
            a_2d = a_l.reshape(-1, a_l.shape[-1]).to(device=device, dtype=torch.float32)

        tau_nat, mu_nat, mu_uncond_nat = calibrate_per_neuron_v5_thresholds_and_mu_cond(a_2d, q)
        rot_calib: Dict[int, Dict[str, torch.Tensor]] = {}
        for k in range(k_rot):
            r_dev = rot_bank_cpu[(li, k)].to(device=device, dtype=torch.float32)
            z_2d = torch.matmul(a_2d, r_dev.t())
            del r_dev
            tau_r, mu_r, mu_uncond_r = calibrate_per_neuron_v5_thresholds_and_mu_cond(z_2d, q)
            del z_2d
            rot_calib[k] = {
                "tau": tau_r,
                "mu_cond": mu_r,
                "mu_uncond": mu_uncond_r,
            }
        n_cal_tok = int(a_2d.shape[0])
        del a_2d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        calib[li] = {
            "n_cal_tokens": n_cal_tok,
            "tau_nat": tau_nat,
            "mu_cond_nat": mu_nat,
            "mu_uncond_nat": mu_uncond_nat,
            "rot": rot_calib,
        }
    return calib


def _summarize_part_b_single_layer_arm(
    layers: Sequence[int],
    k_rot: int,
    nll_clean_sums: np.ndarray,
    tok_counts: np.ndarray,
    nat_kl_sums: Dict[Tuple[int, str], np.ndarray],
    nat_nll_sums: Dict[Tuple[int, str], np.ndarray],
    rot_kl_sums: Dict[Tuple[int, int, str], np.ndarray],
    rot_nll_sums: Dict[Tuple[int, int, str], np.ndarray],
    nat_frac_real: Dict[Tuple[int, str], Tuple[int, int]],
    nat_frac_all: Dict[Tuple[int, str], Tuple[int, int]],
    rot_frac_real: Dict[Tuple[int, int, str], Tuple[int, int]],
    rot_frac_all: Dict[Tuple[int, int, str], Tuple[int, int]],
    eval_cluster_ids: Sequence[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Aggregate a single-layer Part B arm into per-layer and 4-layer mean results + CIs."""
    layers_list = [int(l) for l in layers]
    nll_clean_blk = nll_clean_sums / np.maximum(tok_counts, 1.0)
    nll_clean_corpus = float(np.sum(nll_clean_sums) / max(float(np.sum(tok_counts)), 1.0))

    per_layer_out: Dict[str, Any] = {}
    layer_nat_kl_blks: Dict[str, List[np.ndarray]] = {"zero": [], "cond_mean": []}
    layer_nat_nll_blks: Dict[str, List[np.ndarray]] = {"zero": [], "cond_mean": []}
    layer_rot_kl_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }
    layer_rot_nll_blks_by_k: Dict[str, List[List[np.ndarray]]] = {
        "zero": [[] for _ in range(k_rot)],
        "cond_mean": [[] for _ in range(k_rot)],
    }

    for l in layers_list:
        modes_out: Dict[str, Any] = {}
        for mode in ("zero", "cond_mean"):
            nat_agg = _aggregate_block_means(
                nat_kl_sums[(l, mode)], nat_nll_sums[(l, mode)], tok_counts, nll_clean_blk
            )
            layer_nat_kl_blks[mode].append(nat_agg["kl_per_block"])
            layer_nat_nll_blks[mode].append(nat_agg["nll_per_block"])

            nr_a, nr_t = nat_frac_real[(l, mode)]
            na_a, na_t = nat_frac_all[(l, mode)]
            f_nat_real = float(nr_a) / max(1, nr_t)
            f_nat_all = float(na_a) / max(1, na_t)

            rot_aggs_k = []
            ratio_k = []
            f_rot_real_k = []
            f_rot_all_k = []
            for k in range(k_rot):
                r_agg = _aggregate_block_means(
                    rot_kl_sums[(l, k, mode)], rot_nll_sums[(l, k, mode)], tok_counts, nll_clean_blk
                )
                rot_aggs_k.append(r_agg)
                ratio_k.append(float(r_agg["kl_mean"] / max(nat_agg["kl_mean"], 1e-30)))
                layer_rot_kl_blks_by_k[mode][k].append(r_agg["kl_per_block"])
                layer_rot_nll_blks_by_k[mode][k].append(r_agg["nll_per_block"])

                rr_a, rr_t = rot_frac_real[(l, k, mode)]
                ra_a, ra_t = rot_frac_all[(l, k, mode)]
                f_rot_real_k.append(float(rr_a) / max(1, rr_t))
                f_rot_all_k.append(float(ra_a) / max(1, ra_t))

            rot_kl_blk_mean = np.mean([a["kl_per_block"] for a in rot_aggs_k], axis=0)
            rot_nll_blk_mean = np.mean([a["nll_per_block"] for a in rot_aggs_k], axis=0)
            rot_dp_blk_mean = np.mean([a["delta_pct_nll_per_block"] for a in rot_aggs_k], axis=0)

            boot_l = paired_cluster_bootstrap_metrics(
                kl_nat_per_block=nat_agg["kl_per_block"],
                kl_rot_per_block=rot_kl_blk_mean,
                nll_clean_per_block=nll_clean_blk,
                nll_nat_per_block=nat_agg["nll_per_block"],
                nll_rot_per_block=rot_nll_blk_mean,
                cluster_ids=eval_cluster_ids,
                token_weights=tok_counts,
                n_boot=n_boot,
                seed=seed + l * 73 + (0 if mode == "zero" else 11),
            )

            modes_out[mode] = {
                "kl_nat": float(nat_agg["kl_mean"]),
                "kl_rot": summarize_across_rotations([a["kl_mean"] for a in rot_aggs_k]),
                "rot_over_nat_kl": summarize_across_rotations(ratio_k),
                "nll_clean": nll_clean_corpus,
                "delta_pct_nll_nat": float(nat_agg["delta_pct_nll"]),
                "delta_pct_nll_rot": summarize_across_rotations([a["delta_pct_nll"] for a in rot_aggs_k]),
                "actual_frac_nat_real": f_nat_real,
                "actual_frac_rot_real": summarize_across_rotations(f_rot_real_k),
                "actual_frac_nat_all": f_nat_all,
                "actual_frac_rot_all": summarize_across_rotations(f_rot_all_k),
                "cluster_bootstrap": boot_l,
                "per_block": {
                    "cluster_ids": list(eval_cluster_ids),
                    "n_scored_tokens": [int(c) for c in tok_counts.tolist()],
                    "nll_clean": [float(x) for x in nll_clean_blk.tolist()],
                    "kl_nat": [float(x) for x in nat_agg["kl_per_block"].tolist()],
                    "kl_rot_mean_over_k": [float(x) for x in rot_kl_blk_mean.tolist()],
                    "delta_pct_nll_nat": [float(x) for x in nat_agg["delta_pct_nll_per_block"].tolist()],
                    "delta_pct_nll_rot_mean_over_k": [float(x) for x in rot_dp_blk_mean.tolist()],
                },
            }
        per_layer_out[str(l)] = {"layer": int(l), "modes": modes_out}

    four_layer_out: Dict[str, Any] = {}
    w_norm = tok_counts / max(float(np.sum(tok_counts)), 1.0)
    for mode in ("zero", "cond_mean"):
        nat_kl_4l_blk = np.mean(layer_nat_kl_blks[mode], axis=0)
        nat_nll_4l_blk = np.mean(layer_nat_nll_blks[mode], axis=0)
        rot_kl_4l_by_k = [np.mean(layer_rot_kl_blks_by_k[mode][k], axis=0) for k in range(k_rot)]
        rot_nll_4l_by_k = [np.mean(layer_rot_nll_blks_by_k[mode][k], axis=0) for k in range(k_rot)]

        kl_nat_4l = float(np.sum(w_norm * nat_kl_4l_blk))
        kl_rot_4l_k = [float(np.sum(w_norm * arr)) for arr in rot_kl_4l_by_k]
        ratio_of_means_k = [v / max(kl_nat_4l, 1e-30) for v in kl_rot_4l_k]
        mean_of_layer_ratios_k = [
            float(
                np.mean([
                    per_layer_out[str(l)]["modes"][mode]["rot_over_nat_kl"]["values"][k]
                    for l in layers_list
                ])
            )
            for k in range(k_rot)
        ]
        dp_nat_4l = _safe_delta_pct_nll(float(np.sum(w_norm * nat_nll_4l_blk)), nll_clean_corpus)
        dp_rot_4l_k = [_safe_delta_pct_nll(float(np.sum(w_norm * arr)), nll_clean_corpus) for arr in rot_nll_4l_by_k]

        mean_f_nat_real = float(
            np.mean([per_layer_out[str(l)]["modes"][mode]["actual_frac_nat_real"] for l in layers_list])
        )
        mean_f_rot_real_k = [
            float(
                np.mean([per_layer_out[str(l)]["modes"][mode]["actual_frac_rot_real"]["values"][k] for l in layers_list])
            )
            for k in range(k_rot)
        ]
        mean_f_nat_all = float(
            np.mean([per_layer_out[str(l)]["modes"][mode]["actual_frac_nat_all"] for l in layers_list])
        )
        mean_f_rot_all_k = [
            float(
                np.mean([per_layer_out[str(l)]["modes"][mode]["actual_frac_rot_all"]["values"][k] for l in layers_list])
            )
            for k in range(k_rot)
        ]

        boot_4l = paired_cluster_bootstrap_metrics(
            kl_nat_per_block=nat_kl_4l_blk,
            kl_rot_per_block=np.mean(rot_kl_4l_by_k, axis=0),
            nll_clean_per_block=nll_clean_blk,
            nll_nat_per_block=nat_nll_4l_blk,
            nll_rot_per_block=np.mean(rot_nll_4l_by_k, axis=0),
            cluster_ids=eval_cluster_ids,
            token_weights=tok_counts,
            n_boot=n_boot,
            seed=seed + 5501 + (0 if mode == "zero" else 13),
        )

        four_layer_out[mode] = {
            "kl_nat": kl_nat_4l,
            "kl_rot": summarize_across_rotations(kl_rot_4l_k),
            "ratio_of_means_rot_over_nat_kl": summarize_across_rotations(ratio_of_means_k),
            "mean_of_layer_rot_over_nat_kl": summarize_across_rotations(mean_of_layer_ratios_k),
            "nll_clean": nll_clean_corpus,
            "delta_pct_nll_nat": dp_nat_4l,
            "delta_pct_nll_rot": summarize_across_rotations(dp_rot_4l_k),
            "mean_actual_frac_nat_real": mean_f_nat_real,
            "mean_actual_frac_rot_real": summarize_across_rotations(mean_f_rot_real_k),
            "mean_actual_frac_nat_all": mean_f_nat_all,
            "mean_actual_frac_rot_all": summarize_across_rotations(mean_f_rot_all_k),
            "cluster_bootstrap": boot_4l,
        }

    return {
        "n_scored_tokens_total": int(np.sum(tok_counts)),
        "nll_clean": nll_clean_corpus,
        "layers_detail": per_layer_out,
        "four_layer_mean": four_layer_out,
    }


@torch.inference_mode()
def _run_arm0_unpadded_clean_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    unpadded_cal_list: Sequence[torch.Tensor],
    unpadded_eval_list: Sequence[torch.Tensor],
    eval_cluster_ids: Sequence[str],
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    k_rot: int,
    q: float,
    n_boot: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Arm 0: exact variable-length B=1 forward passes with zero pad tokens anywhere."""
    layers_list = [int(l) for l in layers]
    n_eval = len(unpadded_eval_list)

    # 1. Capture cal activations (B=1, real tokens only)
    cal_bufs: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_list}
    for seq in unpadded_cal_list:
        b_ids = seq.unsqueeze(0).to(device)
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for l in layers_list:
            def _make_cap(l_key: int):
                def _hook(_mod, args):
                    captured[l_key] = args[0][0].detach().to(device="cpu", dtype=torch.float32)
                return _hook
            handles.append(adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))
        try:
            _ = model(input_ids=b_ids)
        finally:
            for h in handles:
                h.remove()
        for l in layers_list:
            cal_bufs[l].append(captured[l])

    a_cal_2d = {l: torch.cat(cal_bufs[l], dim=0) for l in layers_list}
    del cal_bufs
    calib = _build_per_neuron_calib_dict(a_cal_2d, None, layers_list, rot_bank_cpu, k_rot, q, device)
    del a_cal_2d

    # 2. Evaluate single-layer ablations problem-by-problem (B=1)
    nll_clean_sums = np.zeros(n_eval, dtype=np.float64)
    tok_counts = np.zeros(n_eval, dtype=np.float64)
    nat_kl_sums = {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")}
    nat_nll_sums = {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")}
    rot_kl_sums = {
        (l, k, m): np.zeros(n_eval, dtype=np.float64)
        for l in layers_list
        for k in range(k_rot)
        for m in ("zero", "cond_mean")
    }
    rot_nll_sums = {
        (l, k, m): np.zeros(n_eval, dtype=np.float64)
        for l in layers_list
        for k in range(k_rot)
        for m in ("zero", "cond_mean")
    }
    nat_frac_real: Dict[Tuple[int, str], List[int]] = {(l, m): [0, 0] for l in layers_list for m in ("zero", "cond_mean")}
    rot_frac_real: Dict[Tuple[int, int, str], List[int]] = {
        (l, k, m): [0, 0] for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
    }

    # Pre-cache unablated per-problem baseline logits in small chunks of 8 problems on GPU (~380 MB)
    # so each R_{l,k} is transferred only once per chunk rather than per problem.
    chunk_sz = 8
    for c_start in range(0, n_eval, chunk_sz):
        c_end = min(n_eval, c_start + chunk_sz)
        # Precompute unablated fp32 logits for this small chunk of problems on GPU (~380 MB total)
        chunk_base: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for idx in range(c_start, c_end):
            b_ids = unpadded_eval_list[idx].unsqueeze(0).to(device)
            targets = b_ids[:, 1:]
            base_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
            base_nll_tok = nll_from_logits_exact_fp64(base_logits, targets)
            nll_clean_sums[idx] = float(base_nll_tok.sum().item())
            tok_counts[idx] = float(targets.shape[1])
            chunk_base.append((b_ids, targets, base_logits))
            del base_nll_tok

        for l in layers_list:
            down_mod = adapter._down_proj_module(l)
            tau_nat_dev = calib[l]["tau_nat"].to(device=device, dtype=torch.float32)
            mu_nat_dev = calib[l]["mu_cond_nat"].to(device=device, dtype=torch.float32)

            for mode in ("zero", "cond_mean"):
                cnts = nat_frac_real[(l, mode)]

                def _make_nat_hook(mm: str):
                    def _hook(_mod, args):
                        a = args[0]
                        a32 = a.to(torch.float32)
                        weak = a32.abs() <= tau_nat_dev
                        cnts[0] += int(weak.sum().item())
                        cnts[1] += int(weak.numel())
                        if mm == "zero":
                            a_mod = torch.where(weak, torch.zeros_like(a32), a32)
                        else:
                            a_mod = torch.where(weak, mu_nat_dev.expand_as(a32), a32)
                        return (a_mod.to(a.dtype),) + args[1:]
                    return _hook

                h = down_mod.register_forward_pre_hook(_make_nat_hook(mode))
                try:
                    for offset, (b_ids, targets, base_logits) in enumerate(chunk_base):
                        idx = c_start + offset
                        abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                        kl_r, nll_r, _ = _per_block_kl_and_nll(base_logits, abl_logits, targets)
                        nat_kl_sums[(l, mode)][idx] = kl_r[0]
                        nat_nll_sums[(l, mode)][idx] = nll_r[0]
                        del abl_logits
                finally:
                    h.remove()

            del tau_nat_dev, mu_nat_dev

            for k in range(k_rot):
                r_dev = rot_bank_cpu[(l, k)].to(device=device, dtype=torch.float32)
                tau_r_dev = calib[l]["rot"][k]["tau"].to(device=device, dtype=torch.float32)
                mu_r_dev = calib[l]["rot"][k]["mu_cond"].to(device=device, dtype=torch.float32)

                for mode in ("zero", "cond_mean"):
                    cnts = rot_frac_real[(l, k, mode)]

                    def _make_rot_hook(mm: str):
                        def _hook(_mod, args):
                            a = args[0]
                            z = torch.matmul(a.to(torch.float32), r_dev.t())
                            weak = z.abs() <= tau_r_dev
                            cnts[0] += int(weak.sum().item())
                            cnts[1] += int(weak.numel())
                            if mm == "zero":
                                z_mod = torch.where(weak, torch.zeros_like(z), z)
                            else:
                                z_mod = torch.where(weak, mu_r_dev.expand_as(z), z)
                            a_out = torch.matmul(z_mod, r_dev)
                            return (a_out.to(a.dtype),) + args[1:]
                        return _hook

                    h = down_mod.register_forward_pre_hook(_make_rot_hook(mode))
                    try:
                        for offset, (b_ids, targets, base_logits) in enumerate(chunk_base):
                            idx = c_start + offset
                            abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                            kl_r, nll_r, _ = _per_block_kl_and_nll(base_logits, abl_logits, targets)
                            rot_kl_sums[(l, k, mode)][idx] = kl_r[0]
                            rot_nll_sums[(l, k, mode)][idx] = nll_r[0]
                            del abl_logits
                    finally:
                        h.remove()

                del r_dev, tau_r_dev, mu_r_dev

        del chunk_base

    nat_frac_tuples = {k: (v[0], v[1]) for k, v in nat_frac_real.items()}
    rot_frac_tuples = {k: (v[0], v[1]) for k, v in rot_frac_real.items()}
    res = _summarize_part_b_single_layer_arm(
        layers=layers_list,
        k_rot=k_rot,
        nll_clean_sums=nll_clean_sums,
        tok_counts=tok_counts,
        nat_kl_sums=nat_kl_sums,
        nat_nll_sums=nat_nll_sums,
        rot_kl_sums=rot_kl_sums,
        rot_nll_sums=rot_nll_sums,
        nat_frac_real=nat_frac_tuples,
        nat_frac_all=nat_frac_tuples,
        rot_frac_real=rot_frac_tuples,
        rot_frac_all=rot_frac_tuples,
        eval_cluster_ids=eval_cluster_ids,
        n_boot=n_boot,
        seed=seed + 1001,
    )
    res["arm"] = "arm0_unpadded_clean"
    res["attention_mask_used"] = False
    res["cal_support"] = "real_unpadded"
    res["score_support"] = "real_unpadded"
    res["n_cal_tokens_per_layer"] = {str(l): int(calib[l]["n_cal_tokens"]) for l in layers_list}
    return res


@torch.inference_mode()
def _run_rightpad_single_layer_arms_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    padded_eval_ids: torch.Tensor,
    eval_real_mask: torch.Tensor,
    eval_cluster_ids: Sequence[str],
    calib_by_name: Dict[str, Dict[int, Dict[str, Any]]],
    use_attention_mask: bool,
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    k_rot: int,
    batch_size: int,
    n_boot: int,
    seed: int,
    device: torch.device,
    include_4layer_simultaneous_calib: Optional[str] = None,
) -> Dict[str, Any]:
    """Batch-major right-padded evaluation scoring BOTH `score=real` and `score=all` in one pass."""
    layers_list = [int(l) for l in layers]
    n_eval = int(padded_eval_ids.shape[0])
    real_next_mask = eval_real_mask[:, 1:]  # [N, T-1] exact real next-token predictions
    attn_mask_full = eval_real_mask.to(dtype=torch.long) if use_attention_mask else None

    nll_clean_real_sums = np.zeros(n_eval, dtype=np.float64)
    nll_clean_all_sums = np.zeros(n_eval, dtype=np.float64)
    tok_counts_real = np.zeros(n_eval, dtype=np.float64)
    tok_counts_all = np.zeros(n_eval, dtype=np.float64)

    # Accumulators per calibration regime (`cal_name`) and score support (`real`, `all`)
    acc: Dict[str, Dict[str, Any]] = {}
    for cal_name in calib_by_name:
        acc[cal_name] = {
            "nat_kl_real": {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")},
            "nat_nll_real": {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")},
            "nat_kl_all": {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")},
            "nat_nll_all": {(l, m): np.zeros(n_eval, dtype=np.float64) for l in layers_list for m in ("zero", "cond_mean")},
            "rot_kl_real": {
                (l, k, m): np.zeros(n_eval, dtype=np.float64)
                for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
            "rot_nll_real": {
                (l, k, m): np.zeros(n_eval, dtype=np.float64)
                for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
            "rot_kl_all": {
                (l, k, m): np.zeros(n_eval, dtype=np.float64)
                for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
            "rot_nll_all": {
                (l, k, m): np.zeros(n_eval, dtype=np.float64)
                for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
            "nat_frac_real": {(l, m): [0, 0] for l in layers_list for m in ("zero", "cond_mean")},
            "nat_frac_all": {(l, m): [0, 0] for l in layers_list for m in ("zero", "cond_mean")},
            "rot_frac_real": {
                (l, k, m): [0, 0] for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
            "rot_frac_all": {
                (l, k, m): [0, 0] for l in layers_list for k in range(k_rot) for m in ("zero", "cond_mean")
            },
        }

    # Optional 4-layer simultaneous reproduction accumulators
    sim4_modes = ("zero", "cond_mean", "uncond_mean_v5_diag")
    sim4: Optional[Dict[str, Any]] = None
    if include_4layer_simultaneous_calib is not None:
        sim4 = {
            "nat_kl_all": {m: np.zeros(n_eval, dtype=np.float64) for m in sim4_modes},
            "nat_nll_all": {m: np.zeros(n_eval, dtype=np.float64) for m in sim4_modes},
            "nat_kl_real": {m: np.zeros(n_eval, dtype=np.float64) for m in sim4_modes},
            "nat_nll_real": {m: np.zeros(n_eval, dtype=np.float64) for m in sim4_modes},
            "rot_kl_all": {(k, m): np.zeros(n_eval, dtype=np.float64) for k in range(k_rot) for m in sim4_modes},
            "rot_nll_all": {(k, m): np.zeros(n_eval, dtype=np.float64) for k in range(k_rot) for m in sim4_modes},
            "rot_kl_real": {(k, m): np.zeros(n_eval, dtype=np.float64) for k in range(k_rot) for m in sim4_modes},
            "rot_nll_real": {(k, m): np.zeros(n_eval, dtype=np.float64) for k in range(k_rot) for m in sim4_modes},
            "nat_frac_all": {(l, m): [0, 0] for l in layers_list for m in sim4_modes},
            "rot_frac_all": {(l, k, m): [0, 0] for l in layers_list for k in range(k_rot) for m in sim4_modes},
        }

    for start in range(0, n_eval, batch_size):
        end = min(n_eval, start + batch_size)
        b_ids = padded_eval_ids[start:end].to(device)
        b_real_tok = eval_real_mask[start:end].to(device)            # [B, T]
        b_real_next = real_next_mask[start:end].to(device)           # [B, T-1]
        b_attn = attn_mask_full[start:end].to(device) if attn_mask_full is not None else None
        targets = b_ids[:, 1:]

        out_base = model(input_ids=b_ids, attention_mask=b_attn) if b_attn is not None else model(input_ids=b_ids)
        base_logits = out_base.logits[:, :-1, :].to(torch.float32)
        del out_base
        base_nll_tok = nll_from_logits_exact_fp64(base_logits, targets)

        m_real_f = b_real_next.to(torch.float64)
        nll_clean_real_sums[start:end] = (base_nll_tok * m_real_f).sum(dim=1).detach().cpu().numpy()
        tok_counts_real[start:end] = m_real_f.sum(dim=1).detach().cpu().numpy()
        nll_clean_all_sums[start:end] = base_nll_tok.sum(dim=1).detach().cpu().numpy()
        tok_counts_all[start:end] = float(targets.shape[1])
        del base_nll_tok, m_real_f

        b_real_3d = b_real_tok.unsqueeze(-1)  # [B, T, 1]

        # Single-layer passes across each calibration regime
        for cal_name, calib in calib_by_name.items():
            c_acc = acc[cal_name]
            for l in layers_list:
                down_mod = adapter._down_proj_module(l)
                tau_nat_dev = calib[l]["tau_nat"].to(device=device, dtype=torch.float32)
                mu_nat_dev = calib[l]["mu_cond_nat"].to(device=device, dtype=torch.float32)

                for mode in ("zero", "cond_mean"):
                    cnt_real = c_acc["nat_frac_real"][(l, mode)]
                    cnt_all = c_acc["nat_frac_all"][(l, mode)]

                    def _make_nat_hook(mm: str):
                        def _hook(_mod, args):
                            a = args[0]
                            a32 = a.to(torch.float32)
                            weak = a32.abs() <= tau_nat_dev
                            cnt_all[0] += int(weak.sum().item())
                            cnt_all[1] += int(weak.numel())
                            weak_real = weak & b_real_3d
                            cnt_real[0] += int(weak_real.sum().item())
                            cnt_real[1] += int(b_real_tok.sum().item()) * int(a32.shape[-1])
                            if mm == "zero":
                                a_mod = torch.where(weak, torch.zeros_like(a32), a32)
                            else:
                                a_mod = torch.where(weak, mu_nat_dev.expand_as(a32), a32)
                            return (a_mod.to(a.dtype),) + args[1:]
                        return _hook

                    h = down_mod.register_forward_pre_hook(_make_nat_hook(mode))
                    try:
                        out_abl = (
                            model(input_ids=b_ids, attention_mask=b_attn)
                            if b_attn is not None
                            else model(input_ids=b_ids)
                        )
                        abl_logits = out_abl.logits[:, :-1, :].to(torch.float32)
                    finally:
                        h.remove()

                    kl_tok, nll_tok = _kl_and_nll_from_logits_exact_fp64(base_logits, abl_logits, targets)
                    kl_r, nll_r, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, b_real_next)
                    kl_a, nll_a, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, None)
                    c_acc["nat_kl_real"][(l, mode)][start:end] = kl_r
                    c_acc["nat_nll_real"][(l, mode)][start:end] = nll_r
                    c_acc["nat_kl_all"][(l, mode)][start:end] = kl_a
                    c_acc["nat_nll_all"][(l, mode)][start:end] = nll_a
                    del abl_logits, out_abl, kl_tok, nll_tok

                del tau_nat_dev, mu_nat_dev

                for k in range(k_rot):
                    r_dev = rot_bank_cpu[(l, k)].to(device=device, dtype=torch.float32)
                    tau_r_dev = calib[l]["rot"][k]["tau"].to(device=device, dtype=torch.float32)
                    mu_r_dev = calib[l]["rot"][k]["mu_cond"].to(device=device, dtype=torch.float32)

                    for mode in ("zero", "cond_mean"):
                        cnt_real = c_acc["rot_frac_real"][(l, k, mode)]
                        cnt_all = c_acc["rot_frac_all"][(l, k, mode)]

                        def _make_rot_hook(mm: str):
                            def _hook(_mod, args):
                                a = args[0]
                                z = torch.matmul(a.to(torch.float32), r_dev.t())
                                weak = z.abs() <= tau_r_dev
                                cnt_all[0] += int(weak.sum().item())
                                cnt_all[1] += int(weak.numel())
                                weak_real = weak & b_real_3d
                                cnt_real[0] += int(weak_real.sum().item())
                                cnt_real[1] += int(b_real_tok.sum().item()) * int(z.shape[-1])
                                if mm == "zero":
                                    z_mod = torch.where(weak, torch.zeros_like(z), z)
                                else:
                                    z_mod = torch.where(weak, mu_r_dev.expand_as(z), z)
                                a_out = torch.matmul(z_mod, r_dev)
                                return (a_out.to(a.dtype),) + args[1:]
                            return _hook

                        h = down_mod.register_forward_pre_hook(_make_rot_hook(mode))
                        try:
                            out_abl = (
                                model(input_ids=b_ids, attention_mask=b_attn)
                                if b_attn is not None
                                else model(input_ids=b_ids)
                            )
                            abl_logits = out_abl.logits[:, :-1, :].to(torch.float32)
                        finally:
                            h.remove()

                        kl_tok, nll_tok = _kl_and_nll_from_logits_exact_fp64(base_logits, abl_logits, targets)
                        kl_r, nll_r, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, b_real_next)
                        kl_a, nll_a, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, None)
                        c_acc["rot_kl_real"][(l, k, mode)][start:end] = kl_r
                        c_acc["rot_nll_real"][(l, k, mode)][start:end] = nll_r
                        c_acc["rot_kl_all"][(l, k, mode)][start:end] = kl_a
                        c_acc["rot_nll_all"][(l, k, mode)][start:end] = nll_a
                        del abl_logits, out_abl, kl_tok, nll_tok

                    del r_dev, tau_r_dev, mu_r_dev

        # Optional 4-layer simultaneous exact V5 reproduction (hooks all probe layers at once)
        if sim4 is not None and include_4layer_simultaneous_calib is not None:
            calib_sim = calib_by_name[include_4layer_simultaneous_calib]
            for mode in sim4_modes:
                # Native 4-layer simultaneous
                handles = []
                temp_devs: List[torch.Tensor] = []
                try:
                    for l in layers_list:
                        tau_d = calib_sim[l]["tau_nat"].to(device=device, dtype=torch.float32)
                        mu_key = "mu_cond_nat" if mode == "cond_mean" else "mu_uncond_nat"
                        mu_d = calib_sim[l][mu_key].to(device=device, dtype=torch.float32) if mode != "zero" else None
                        temp_devs.append(tau_d)
                        if mu_d is not None:
                            temp_devs.append(mu_d)
                        cnt_all = sim4["nat_frac_all"][(l, mode)]

                        def _make_sim_nat(td: torch.Tensor, md: Optional[torch.Tensor], ca: List[int]):
                            def _hook(_mod, args):
                                a = args[0]
                                a32 = a.to(torch.float32)
                                weak = a32.abs() <= td
                                ca[0] += int(weak.sum().item())
                                ca[1] += int(weak.numel())
                                if md is None:
                                    a_mod = torch.where(weak, torch.zeros_like(a32), a32)
                                else:
                                    a_mod = torch.where(weak, md.expand_as(a32), a32)
                                return (a_mod.to(a.dtype),) + args[1:]
                            return _hook

                        handles.append(
                            adapter._down_proj_module(l).register_forward_pre_hook(_make_sim_nat(tau_d, mu_d, cnt_all))
                        )
                    abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                finally:
                    for h in handles:
                        h.remove()
                    temp_devs.clear()

                kl_tok, nll_tok = _kl_and_nll_from_logits_exact_fp64(base_logits, abl_logits, targets)
                kl_a, nll_a, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, None)
                kl_r, nll_r, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, b_real_next)
                sim4["nat_kl_all"][mode][start:end] = kl_a
                sim4["nat_nll_all"][mode][start:end] = nll_a
                sim4["nat_kl_real"][mode][start:end] = kl_r
                sim4["nat_nll_real"][mode][start:end] = nll_r
                del abl_logits, kl_tok, nll_tok

                # Rotated 4-layer simultaneous (for each k)
                for k in range(k_rot):
                    handles = []
                    temp_devs = []
                    try:
                        for l in layers_list:
                            r_d = rot_bank_cpu[(l, k)].to(device=device, dtype=torch.float32)
                            tau_d = calib_sim[l]["rot"][k]["tau"].to(device=device, dtype=torch.float32)
                            mu_key = "mu_cond" if mode == "cond_mean" else "mu_uncond"
                            mu_d = calib_sim[l]["rot"][k][mu_key].to(device=device, dtype=torch.float32) if mode != "zero" else None
                            temp_devs.extend([r_d, tau_d])
                            if mu_d is not None:
                                temp_devs.append(mu_d)
                            cnt_all = sim4["rot_frac_all"][(l, k, mode)]

                            def _make_sim_rot(rd: torch.Tensor, td: torch.Tensor, md: Optional[torch.Tensor], ca: List[int]):
                                def _hook(_mod, args):
                                    a = args[0]
                                    z = torch.matmul(a.to(torch.float32), rd.t())
                                    weak = z.abs() <= td
                                    ca[0] += int(weak.sum().item())
                                    ca[1] += int(weak.numel())
                                    if md is None:
                                        z_mod = torch.where(weak, torch.zeros_like(z), z)
                                    else:
                                        z_mod = torch.where(weak, md.expand_as(z), z)
                                    a_out = torch.matmul(z_mod, rd)
                                    return (a_out.to(a.dtype),) + args[1:]
                                return _hook

                            handles.append(
                                adapter._down_proj_module(l).register_forward_pre_hook(
                                    _make_sim_rot(r_d, tau_d, mu_d, cnt_all)
                                )
                            )
                        abl_logits = model(input_ids=b_ids).logits[:, :-1, :].to(torch.float32)
                    finally:
                        for h in handles:
                            h.remove()
                        temp_devs.clear()

                    kl_tok, nll_tok = _kl_and_nll_from_logits_exact_fp64(base_logits, abl_logits, targets)
                    kl_a, nll_a, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, None)
                    kl_r, nll_r, _ = _reduce_per_block_kl_and_nll(kl_tok, nll_tok, b_real_next)
                    sim4["rot_kl_all"][(k, mode)][start:end] = kl_a
                    sim4["rot_nll_all"][(k, mode)][start:end] = nll_a
                    sim4["rot_kl_real"][(k, mode)][start:end] = kl_r
                    sim4["rot_nll_real"][(k, mode)][start:end] = nll_r
                    del abl_logits, kl_tok, nll_tok

        del base_logits, b_ids, b_real_tok, b_real_next, targets
        if b_attn is not None:
            del b_attn

    # Summarize every (cal_name, score_support) combination
    out: Dict[str, Any] = {}
    for cal_idx, (cal_name, calib) in enumerate(calib_by_name.items()):
        c_acc = acc[cal_name]
        nat_fr_r = {k: (v[0], v[1]) for k, v in c_acc["nat_frac_real"].items()}
        nat_fr_a = {k: (v[0], v[1]) for k, v in c_acc["nat_frac_all"].items()}
        rot_fr_r = {k: (v[0], v[1]) for k, v in c_acc["rot_frac_real"].items()}
        rot_fr_a = {k: (v[0], v[1]) for k, v in c_acc["rot_frac_all"].items()}

        res_real = _summarize_part_b_single_layer_arm(
            layers=layers_list,
            k_rot=k_rot,
            nll_clean_sums=nll_clean_real_sums,
            tok_counts=tok_counts_real,
            nat_kl_sums=c_acc["nat_kl_real"],
            nat_nll_sums=c_acc["nat_nll_real"],
            rot_kl_sums=c_acc["rot_kl_real"],
            rot_nll_sums=c_acc["rot_nll_real"],
            nat_frac_real=nat_fr_r,
            nat_frac_all=nat_fr_a,
            rot_frac_real=rot_fr_r,
            rot_frac_all=rot_fr_a,
            eval_cluster_ids=eval_cluster_ids,
            n_boot=n_boot,
            seed=seed + 2000 + cal_idx * 100,
        )
        res_real["cal_support"] = cal_name
        res_real["score_support"] = "real"
        res_real["attention_mask_used"] = bool(use_attention_mask)
        res_real["n_cal_tokens_per_layer"] = {str(l): int(calib[l]["n_cal_tokens"]) for l in layers_list}

        res_all = _summarize_part_b_single_layer_arm(
            layers=layers_list,
            k_rot=k_rot,
            nll_clean_sums=nll_clean_all_sums,
            tok_counts=tok_counts_all,
            nat_kl_sums=c_acc["nat_kl_all"],
            nat_nll_sums=c_acc["nat_nll_all"],
            rot_kl_sums=c_acc["rot_kl_all"],
            rot_nll_sums=c_acc["rot_nll_all"],
            nat_frac_real=nat_fr_r,
            nat_frac_all=nat_fr_a,
            rot_frac_real=rot_fr_r,
            rot_frac_all=rot_fr_a,
            eval_cluster_ids=eval_cluster_ids,
            n_boot=n_boot,
            seed=seed + 2050 + cal_idx * 100,
        )
        res_all["cal_support"] = cal_name
        res_all["score_support"] = "all"
        res_all["attention_mask_used"] = bool(use_attention_mask)
        res_all["n_cal_tokens_per_layer"] = {str(l): int(calib[l]["n_cal_tokens"]) for l in layers_list}

        out[f"{cal_name}_score_real"] = res_real
        out[f"{cal_name}_score_all"] = res_all

    # Summarize 4-layer simultaneous exact V5 reproduction
    if sim4 is not None:
        nll_clean_all_blk = nll_clean_all_sums / np.maximum(tok_counts_all, 1.0)
        nll_clean_real_blk = nll_clean_real_sums / np.maximum(tok_counts_real, 1.0)
        sim4_out: Dict[str, Any] = {
            "layers": layers_list,
            "cal_support": str(include_4layer_simultaneous_calib),
            "score_support": "all",
            "attention_mask_used": False,
            "modes": {},
        }
        for m_idx, mode in enumerate(sim4_modes):
            nat_all = _aggregate_block_means(
                sim4["nat_kl_all"][mode], sim4["nat_nll_all"][mode], tok_counts_all, nll_clean_all_blk
            )
            nat_real = _aggregate_block_means(
                sim4["nat_kl_real"][mode], sim4["nat_nll_real"][mode], tok_counts_real, nll_clean_real_blk
            )
            rot_all_k = [
                _aggregate_block_means(
                    sim4["rot_kl_all"][(k, mode)], sim4["rot_nll_all"][(k, mode)], tok_counts_all, nll_clean_all_blk
                )
                for k in range(k_rot)
            ]
            rot_real_k = [
                _aggregate_block_means(
                    sim4["rot_kl_real"][(k, mode)], sim4["rot_nll_real"][(k, mode)], tok_counts_real, nll_clean_real_blk
                )
                for k in range(k_rot)
            ]
            ratio_all_k = [float(a["kl_mean"] / max(nat_all["kl_mean"], 1e-30)) for a in rot_all_k]
            ratio_real_k = [float(a["kl_mean"] / max(nat_real["kl_mean"], 1e-30)) for a in rot_real_k]

            per_layer_frac_nat = {
                str(l): float(sim4["nat_frac_all"][(l, mode)][0]) / max(1, sim4["nat_frac_all"][(l, mode)][1])
                for l in layers_list
            }
            per_layer_frac_rot = {
                str(l): summarize_across_rotations([
                    float(sim4["rot_frac_all"][(l, k, mode)][0]) / max(1, sim4["rot_frac_all"][(l, k, mode)][1])
                    for k in range(k_rot)
                ])
                for l in layers_list
            }
            mean_f_nat = float(np.mean(list(per_layer_frac_nat.values())))
            mean_f_rot_k = [
                float(np.mean([per_layer_frac_rot[str(l)]["values"][k] for l in layers_list]))
                for k in range(k_rot)
            ]

            boot_sim4 = paired_cluster_bootstrap_metrics(
                kl_nat_per_block=nat_all["kl_per_block"],
                kl_rot_per_block=np.mean([a["kl_per_block"] for a in rot_all_k], axis=0),
                nll_clean_per_block=nll_clean_all_blk,
                nll_nat_per_block=nat_all["nll_per_block"],
                nll_rot_per_block=np.mean([a["nll_per_block"] for a in rot_all_k], axis=0),
                cluster_ids=eval_cluster_ids,
                token_weights=tok_counts_all,
                n_boot=n_boot,
                seed=seed + 7700 + m_idx * 19,
            )

            sim4_out["modes"][mode] = {
                "kl_nat": float(nat_all["kl_mean"]),
                "kl_rot": summarize_across_rotations([a["kl_mean"] for a in rot_all_k]),
                "rot_over_nat_kl": summarize_across_rotations(ratio_all_k),
                "delta_pct_nll_nat": float(nat_all["delta_pct_nll"]),
                "delta_pct_nll_rot": summarize_across_rotations([a["delta_pct_nll"] for a in rot_all_k]),
                "score_real_diagnostic": {
                    "kl_nat": float(nat_real["kl_mean"]),
                    "kl_rot": summarize_across_rotations([a["kl_mean"] for a in rot_real_k]),
                    "rot_over_nat_kl": summarize_across_rotations(ratio_real_k),
                },
                "mean_actual_frac_nat_all": mean_f_nat,
                "mean_actual_frac_rot_all": summarize_across_rotations(mean_f_rot_k),
                "per_layer_actual_frac_nat_all": per_layer_frac_nat,
                "per_layer_actual_frac_rot_all": per_layer_frac_rot,
                "cluster_bootstrap": boot_sim4,
            }
        out["f_cal_all_score_all_4layer_simultaneous"] = sim4_out

    return out


def _assert_arm_equivalence(
    arm_ref: Dict[str, Any],
    arm_cmp: Dict[str, Any],
    ref_name: str,
    cmp_name: str,
    layers: Sequence[int],
    kl_abs_gate: float = ARM_KL_ABS_GATE,
    ratio_rel_gate: float = ARM_RATIO_REL_GATE,
) -> Dict[str, Any]:
    """Verify KL & rot/nat equivalence between two Part B arms (both 4-layer mean and per-layer)."""
    checks: Dict[str, Any] = {"pair": f"{ref_name}_vs_{cmp_name}", "by_mode": {}}
    for mode in ("zero", "cond_mean"):
        m_ref = arm_ref["four_layer_mean"][mode]
        m_cmp = arm_cmp["four_layer_mean"][mode]

        kl_nat_ref = float(m_ref["kl_nat"])
        kl_nat_cmp = float(m_cmp["kl_nat"])
        kl_nat_abs_diff = abs(kl_nat_cmp - kl_nat_ref)

        r_ref = float(m_ref["ratio_of_means_rot_over_nat_kl"]["mean"])
        r_cmp = float(m_cmp["ratio_of_means_rot_over_nat_kl"]["mean"])
        r_rel_diff = abs(r_cmp - r_ref) / max(abs(r_ref), 1e-12)

        assert kl_nat_abs_diff < kl_abs_gate, (
            f"Equivalence failed ({ref_name} vs {cmp_name}, mode={mode}, 4-layer mean): "
            f"|kl_nat_cmp - kl_nat_ref| = {kl_nat_abs_diff:.3e} >= {kl_abs_gate:.1e} "
            f"(ref={kl_nat_ref:.6f}, cmp={kl_nat_cmp:.6f})"
        )
        if kl_nat_ref > 1e-8:
            assert r_rel_diff < ratio_rel_gate, (
                f"Equivalence failed ({ref_name} vs {cmp_name}, mode={mode}, 4-layer mean): "
                f"rel_diff(rot/nat) = {r_rel_diff:.4e} >= {ratio_rel_gate:.2e} "
                f"(ref={r_ref:.6f}, cmp={r_cmp:.6f})"
            )

        per_layer_kl_diffs: Dict[str, float] = {}
        per_layer_ratio_rel_diffs: Dict[str, float] = {}
        for l in layers:
            lr = arm_ref["layers_detail"][str(l)]["modes"][mode]
            lc = arm_cmp["layers_detail"][str(l)]["modes"][mode]
            ld_kl = abs(float(lc["kl_nat"]) - float(lr["kl_nat"]))
            lr_ref = float(lr["rot_over_nat_kl"]["mean"])
            lr_cmp = float(lc["rot_over_nat_kl"]["mean"])
            ld_rat = abs(lr_cmp - lr_ref) / max(abs(lr_ref), 1e-12)
            assert ld_kl < kl_abs_gate, (
                f"Equivalence failed ({ref_name} vs {cmp_name}, mode={mode}, layer={l}): "
                f"|kl_nat_diff| = {ld_kl:.3e} >= {kl_abs_gate:.1e}"
            )
            if float(lr["kl_nat"]) > 1e-8:
                assert ld_rat < ratio_rel_gate, (
                    f"Equivalence failed ({ref_name} vs {cmp_name}, mode={mode}, layer={l}): "
                    f"rel_diff(rot/nat) = {ld_rat:.4e} >= {ratio_rel_gate:.2e}"
                )
            per_layer_kl_diffs[str(l)] = ld_kl
            per_layer_ratio_rel_diffs[str(l)] = ld_rat

        checks["by_mode"][mode] = {
            "kl_nat_ref": kl_nat_ref,
            "kl_nat_cmp": kl_nat_cmp,
            "kl_nat_abs_diff": kl_nat_abs_diff,
            "rot_over_nat_ref": r_ref,
            "rot_over_nat_cmp": r_cmp,
            "rot_over_nat_rel_diff": r_rel_diff,
            "per_layer_kl_nat_abs_diff": per_layer_kl_diffs,
            "per_layer_rot_over_nat_rel_diff": per_layer_ratio_rel_diffs,
            "gate_pass": True,
        }
    return checks


@torch.inference_mode()
def evaluate_part_b_padding_bridge_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    part_b_gsm8k: Dict[str, Any],
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    k_rot: int = DEFAULT_K_ROT,
    q: float = Q_ABLATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run Part B: Arm 0/Arm 1/Arm 1b masking equivalence + full 2x2 padding factorial + 4-layer V5 repro."""
    if device is None:
        device = next(model.parameters()).device

    layers_list = [int(l) for l in layers]
    cal = part_b_gsm8k["cal"]
    ev = part_b_gsm8k["eval"]
    assert part_b_gsm8k["cluster_overlap"] == 0

    # Step 1: Unablated real-token logit parity across Arm 0, Arm 1, Arm 1b
    logit_parity = verify_rightpad_unablated_logit_parity_fp32(
        model=model,
        unpadded_eval_list=ev["unpadded_list"],
        padded_eval_ids=ev["padded_ids"],
        eval_real_mask=ev["real_mask"],
        batch_size=batch_size,
        device=device,
    )
    _log(
        f"[Part B] Logit parity (fp32): "
        f"max|arm0-arm1|={logit_parity['max_abs_real_logit_diff_arm0_vs_arm1']:.3e}, "
        f"max|arm1-arm1b|={logit_parity['max_abs_real_logit_diff_arm1_vs_arm1b']:.3e}"
    )

    # Step 2: Arm 0 (`arm0_unpadded_clean`, exact variable-length B=1)
    arm0 = _run_arm0_unpadded_clean_fp32(
        model=model,
        adapter=adapter,
        unpadded_cal_list=cal["unpadded_list"],
        unpadded_eval_list=ev["unpadded_list"],
        eval_cluster_ids=ev["cluster_ids"],
        layers=layers_list,
        rot_bank_cpu=rot_bank_cpu,
        k_rot=k_rot,
        q=q,
        n_boot=n_boot,
        seed=seed,
        device=device,
    )

    # Step 3: Complete Masked 2x2 Factorial (`attention_mask=0` on pads, cal in {real, all} x score in {real, all})
    # `cal_real_score_real` IS `arm1_rightpad_masked`.
    a_cal_masked = capture_down_proj_inputs_fp32(
        model=model,
        adapter=adapter,
        input_ids=cal["padded_ids"],
        layers=layers_list,
        batch_size=batch_size,
        device=device,
        attention_mask=cal["real_mask"].to(dtype=torch.long),
    )
    calib_masked_cal_real = _build_per_neuron_calib_dict(
        a_cal_masked, cal["real_mask"], layers_list, rot_bank_cpu, k_rot, q, device
    )
    calib_masked_cal_all = _build_per_neuron_calib_dict(
        a_cal_masked, None, layers_list, rot_bank_cpu, k_rot, q, device
    )
    del a_cal_masked
    arm1_bundle = _run_rightpad_single_layer_arms_fp32(
        model=model,
        adapter=adapter,
        padded_eval_ids=ev["padded_ids"],
        eval_real_mask=ev["real_mask"],
        eval_cluster_ids=ev["cluster_ids"],
        calib_by_name={"cal_real": calib_masked_cal_real, "cal_all": calib_masked_cal_all},
        use_attention_mask=True,
        layers=layers_list,
        rot_bank_cpu=rot_bank_cpu,
        k_rot=k_rot,
        batch_size=batch_size,
        n_boot=n_boot,
        seed=seed + 100,
        device=device,
        include_4layer_simultaneous_calib=None,
    )
    del calib_masked_cal_real, calib_masked_cal_all

    m_cal_real_score_real = dict(arm1_bundle["cal_real_score_real"])
    m_cal_real_score_real["arm"] = "f_masked_cal_real_score_real"
    m_cal_real_score_all = arm1_bundle["cal_real_score_all"]
    m_cal_real_score_all["arm"] = "f_masked_cal_real_score_all"
    m_cal_all_score_real = arm1_bundle["cal_all_score_real"]
    m_cal_all_score_real["arm"] = "f_masked_cal_all_score_real"
    m_cal_all_score_all = arm1_bundle["cal_all_score_all"]
    m_cal_all_score_all["arm"] = "f_masked_cal_all_score_all"

    arm1 = dict(arm1_bundle["cal_real_score_real"])
    arm1["arm"] = "arm1_rightpad_masked"
    del arm1_bundle

    # Step 4: Full Unmasked 2x2 Factorial (`rightpad`, `attention_mask=None`) + 4-layer simultaneous V5 repro
    a_cal_unmasked = capture_down_proj_inputs_fp32(
        model=model,
        adapter=adapter,
        input_ids=cal["padded_ids"],
        layers=layers_list,
        batch_size=batch_size,
        device=device,
        attention_mask=None,
    )
    calib_cal_real = _build_per_neuron_calib_dict(
        a_cal_unmasked, cal["real_mask"], layers_list, rot_bank_cpu, k_rot, q, device
    )
    calib_cal_all = _build_per_neuron_calib_dict(
        a_cal_unmasked, None, layers_list, rot_bank_cpu, k_rot, q, device
    )
    del a_cal_unmasked

    factorial_bundle = _run_rightpad_single_layer_arms_fp32(
        model=model,
        adapter=adapter,
        padded_eval_ids=ev["padded_ids"],
        eval_real_mask=ev["real_mask"],
        eval_cluster_ids=ev["cluster_ids"],
        calib_by_name={"cal_real": calib_cal_real, "cal_all": calib_cal_all},
        use_attention_mask=False,
        layers=layers_list,
        rot_bank_cpu=rot_bank_cpu,
        k_rot=k_rot,
        batch_size=batch_size,
        n_boot=n_boot,
        seed=seed + 200,
        device=device,
        include_4layer_simultaneous_calib="cal_all",
    )
    del calib_cal_real, calib_cal_all

    f_cal_real_score_real = factorial_bundle["cal_real_score_real"]
    f_cal_real_score_real["arm"] = "f_cal_real_score_real"
    f_cal_real_score_all = factorial_bundle["cal_real_score_all"]
    f_cal_real_score_all["arm"] = "f_cal_real_score_all"
    f_cal_all_score_real = factorial_bundle["cal_all_score_real"]
    f_cal_all_score_real["arm"] = "f_cal_all_score_real"
    f_cal_all_score_all = factorial_bundle["cal_all_score_all"]
    f_cal_all_score_all["arm"] = "f_cal_all_score_all"
    f_sim4 = factorial_bundle["f_cal_all_score_all_4layer_simultaneous"]

    # Step 5: Hard-assert Masking Equivalence (`arm0 vs arm1` AND `arm1 vs arm1b`)
    eq_0_1 = _assert_arm_equivalence(arm0, arm1, "arm0_unpadded_clean", "arm1_rightpad_masked", layers_list)
    eq_1_1b = _assert_arm_equivalence(
        arm1, f_cal_real_score_real, "arm1_rightpad_masked", "arm1b_rightpad_unmasked_calreal_scorereal", layers_list
    )

    return {
        "q": float(q),
        "k_rot": int(k_rot),
        "layers": layers_list,
        "threshold_type": "per_neuron_v5_kthvalue",
        "corpus_sha256": part_b_gsm8k["sha256"],
        "census": part_b_gsm8k["census"],
        "masking_equivalence": {
            "logit_parity": logit_parity,
            "arm0_vs_arm1": eq_0_1,
            "arm1_vs_arm1b": eq_1_1b,
            "note": (
                "arm1_rightpad_masked is identical to factorial_2x2_masked.f_cal_real_score_real "
                "(attention_mask=True, cal=real, score=real); arm1b_rightpad_unmasked_calreal_scorereal "
                "is identical to factorial_2x2.f_cal_real_score_real (attention_mask=None, cal=real, score=real)."
            ),
            "all_equivalence_gates_pass": True,
        },
        "arms": {
            "arm0_unpadded_clean": arm0,
            "arm1_rightpad_masked": arm1,
            "arm1b_rightpad_unmasked_calreal_scorereal_ref": "factorial_2x2.f_cal_real_score_real",
        },
        "factorial_2x2": {
            "attention_mask_used": False,
            "f_cal_real_score_real": f_cal_real_score_real,
            "f_cal_all_score_real": f_cal_all_score_real,
            "f_cal_real_score_all": f_cal_real_score_all,
            "f_cal_all_score_all": f_cal_all_score_all,
            "f_cal_all_score_all_4layer_simultaneous": f_sim4,
        },
        "factorial_2x2_masked": {
            "attention_mask_used": True,
            "f_cal_real_score_real": m_cal_real_score_real,
            "f_cal_all_score_real": m_cal_all_score_real,
            "f_cal_real_score_all": m_cal_real_score_all,
            "f_cal_all_score_all": m_cal_all_score_all,
        },
    }


# ---------------------------------------------------------------------------
# End-to-End Model Loading (Pure fp32) & Suite Orchestrator
# ---------------------------------------------------------------------------

def load_model_pure_fp32(
    repo_id: str,
    revision: str,
    device: torch.device,
) -> nn.Module:
    from transformers import AutoModelForCausalLM

    _log(f"Loading {repo_id} @ {revision} strictly in torch.float32 on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to(device=device, dtype=torch.float32)
    model.eval()
    for name, p in model.named_parameters():
        if p.dtype != torch.float32:
            raise AssertionError(f"Parameter {name} has dtype {p.dtype}, expected torch.float32!")
    return model


def _build_global_part_a_gate_summary(
    part_a_results: Dict[str, Dict[str, Any]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Verify exact fraction matching across ALL model x domain x layer x mode cells & means."""
    n_layer_cells = 0
    n_layer_cells_pass = 0
    n_means = 0
    n_means_pass = 0
    worst_cell_diff = 0.0
    worst_mean_diff = 0.0
    worst_id_kl = 0.0

    for m_key, dom_map in part_a_results.items():
        for dom_name, dom_res in dom_map.items():
            worst_id_kl = max(worst_id_kl, float(dom_res["gates"]["max_identity_kl"]))
            for mode in ("zero", "cond_mean"):
                n_means += 1
                md = float(dom_res["four_layer_mean"][mode]["abs_mean_frac_diff"])
                worst_mean_diff = max(worst_mean_diff, md)
                assert md < FRAC_DIFF_GATE, (
                    f"Global Part A mean frac gate failed on ({m_key}, {dom_name}, {mode}): diff={md:.3e}"
                )
                n_means_pass += 1

                for l in layers:
                    n_layer_cells += 1
                    cd = float(dom_res["layers_detail"][str(l)]["modes"][mode]["max_abs_frac_diff"])
                    worst_cell_diff = max(worst_cell_diff, cd)
                    assert cd < FRAC_DIFF_GATE, (
                        f"Global Part A layer cell frac gate failed on ({m_key}, {dom_name}, L{l}, {mode}): "
                        f"diff={cd:.3e}"
                    )
                    n_layer_cells_pass += 1

    return {
        "n_layer_cells_checked": n_layer_cells,
        "n_layer_cells_pass": n_layer_cells_pass,
        "n_model_domain_mode_means_checked": n_means,
        "n_model_domain_mode_means_pass": n_means_pass,
        "worst_cell_abs_frac_diff": worst_cell_diff,
        "worst_mean_abs_frac_diff": worst_mean_diff,
        "worst_identity_kl": worst_id_kl,
        "all_pass": bool(
            n_layer_cells == n_layer_cells_pass
            and n_means == n_means_pass
            and worst_id_kl < IDENTITY_KL_GATE
        ),
    }


def _evaluate_single_model_e2(
    *,
    mk: str,
    spec: Dict[str, str],
    prov: Dict[str, Any],
    missing_domains: Sequence[str],
    need_part_b: bool,
    part_b_shard_path: Path,
    shards_dir: Path,
    config_hash: str,
    corpora: Dict[str, Any],
    layers: Sequence[int],
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor],
    rot_orth_meta: Dict[Tuple[int, int], Dict[str, float]],
    ensure_rot_bank: Any,
    k_rot: int,
    q: float,
    batch_size: int,
    n_boot: int,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Load, evaluate, shard, and completely release a single 7B fp32 model in an isolated frame.

    Isolating per-model evaluation in this helper ensures that `del adapter; del model` drops
    the ONLY strong references before `gc.collect()` and `torch.cuda.empty_cache()`, preventing
    two 7B fp32 models from ever coexisting in GPU VRAM.
    """
    t_model = time.time()
    load_revision = select_pinned_revision(spec["revision"], prov.get("resolved_commit_sha"))
    prov_with_loaded = dict(prov)
    prov_with_loaded["loaded_revision"] = load_revision

    part_a_out: Dict[str, Any] = {}
    part_b_out: Optional[Dict[str, Any]] = None
    model: Optional[nn.Module] = None
    adapter: Optional[MLPAdapter] = None

    try:
        model = load_model_pure_fp32(spec["repo_id"], load_revision, device=device)
        adapter = MLPAdapter.from_model(model)
        ensure_rot_bank(adapter.d_mlp)

        for dom in missing_domains:
            t0 = time.time()
            _log(
                f"[{mk}@{load_revision[:12]}] Part A | domain={dom} | "
                f"layers={list(layers)} | K={k_rot} (pure fp32)..."
            )
            res_dom = evaluate_part_a_domain_fp32(
                model=model,
                adapter=adapter,
                domain_corpus=corpora["part_a"][dom],
                layers=layers,
                rot_bank_cpu=rot_bank_cpu,
                rot_orth_meta=rot_orth_meta,
                k_rot=k_rot,
                q=q,
                batch_size=batch_size,
                n_boot=n_boot,
                seed=seed,
                device=device,
            )
            elapsed = time.time() - t0
            sp = shards_dir / shard_filename(f"e2_partA_{mk}_{dom}", config_hash)
            save_shard_with_hash(
                sp,
                {
                    "part": "A",
                    "model_key": mk,
                    "domain": dom,
                    "model_provenance": prov_with_loaded,
                    "runtime_provenance": get_runtime_provenance(device),
                    "elapsed_sec": float(elapsed),
                    "result": res_dom,
                },
                expected_hash=config_hash,
            )
            part_a_out[dom] = res_dom
            cm_z = res_dom["four_layer_mean"]["zero"]
            cm_m = res_dom["four_layer_mean"]["cond_mean"]
            _log(
                f"[{mk} | {dom}] DONE ({elapsed:.1f}s) | "
                f"zero rot/nat={cm_z['ratio_of_means_rot_over_nat_kl']['mean']:.3f} "
                f"(energy={cm_z['ratio_of_means_rot_energy_over_nat_kl']['mean']:.3f}, "
                f"dNLL_nat={cm_z['delta_pct_nll_nat']:+.2f}%) | "
                f"cond_mean rot/nat={cm_m['ratio_of_means_rot_over_nat_kl']['mean']:.3f} "
                f"(energy={cm_m['ratio_of_means_rot_energy_over_nat_kl']['mean']:.3f}) | "
                f"max|frac_diff|={res_dom['gates']['max_abs_frac_diff_all_cells']:.2e} | "
                f"max_id_kl={res_dom['gates']['max_identity_kl']:.2e}"
            )

        if need_part_b:
            t0 = time.time()
            _log(f"[{mk}@{load_revision[:12]}] Part B | 2x2 Padding Bridge + Masking Equivalence (pure fp32)...")
            res_b = evaluate_part_b_padding_bridge_fp32(
                model=model,
                adapter=adapter,
                part_b_gsm8k=corpora["part_b_gsm8k"],
                layers=layers,
                rot_bank_cpu=rot_bank_cpu,
                k_rot=k_rot,
                q=q,
                batch_size=batch_size,
                n_boot=n_boot,
                seed=seed,
                device=device,
            )
            elapsed = time.time() - t0
            save_shard_with_hash(
                part_b_shard_path,
                {
                    "part": "B",
                    "model_key": mk,
                    "model_provenance": prov_with_loaded,
                    "runtime_provenance": get_runtime_provenance(device),
                    "elapsed_sec": float(elapsed),
                    "result": res_b,
                },
                expected_hash=config_hash,
            )
            part_b_out = res_b
            fac = res_b["factorial_2x2"]
            fac_m = res_b["factorial_2x2_masked"]
            _log(
                f"[{mk} | Part B] DONE ({elapsed:.1f}s) | zero rot/nat: "
                f"arm0={res_b['arms']['arm0_unpadded_clean']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f} | "
                f"unmasked[calR_scR={fac['f_cal_real_score_real']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"calA_scR={fac['f_cal_all_score_real']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"calR_scA={fac['f_cal_real_score_all']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"calA_scA={fac['f_cal_all_score_all']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"4L_sim={fac['f_cal_all_score_all_4layer_simultaneous']['modes']['zero']['rot_over_nat_kl']['mean']:.3f}] | "
                f"masked[calA_scR={fac_m['f_cal_all_score_real']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"calR_scA={fac_m['f_cal_real_score_all']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}, "
                f"calA_scA={fac_m['f_cal_all_score_all']['four_layer_mean']['zero']['ratio_of_means_rot_over_nat_kl']['mean']:.3f}]"
            )
    finally:
        # Drop ALL local strong references BEFORE GC & CUDA cache release
        adapter = None
        model = None
        del adapter, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log(f"[{mk}] Released model & cleared VRAM ({time.time() - t_model:.1f}s total for model)")

    return part_a_out, part_b_out


def run_e2_suite(
    out_dir: Path,
    model_keys: Sequence[str] = tuple(MODEL_SPECS.keys()),
    domains: Sequence[str] = DOMAINS,
    layers: Sequence[int] = PROBE_LAYERS,
    k_rot: int = DEFAULT_K_ROT,
    q: float = Q_ABLATE,
    n_docs: int = DEFAULT_N_DOCS,
    seq_len: int = DEFAULT_SEQ_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 42,
    smoke: bool = False,
    run_part_a: bool = True,
    run_part_b: bool = True,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run full V5.2 E2 suite with pinned-tokenizer census, pure fp32, and config_hash shards."""
    from transformers import AutoTokenizer

    enforce_pure_fp32_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        n_docs = min(n_docs, 16)
        n_boot = min(n_boot, 500)
        k_rot = min(k_rot, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards_e2"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Resolve HF provenance (commit SHAs & native dtypes) BEFORE loading model weights
    model_provenance: Dict[str, Dict[str, Any]] = {}
    for mk in model_keys:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {mk!r}; expected one of {list(MODEL_SPECS)}")
        spec = MODEL_SPECS[mk]
        model_provenance[mk] = resolve_hf_provenance(spec["repo_id"], spec["revision"])

    # Load pinned tokenizer FIRST (using resolved commit SHA when available) and run full corpus census
    base_spec = MODEL_SPECS["base"]
    base_tok_prov = (
        model_provenance["base"]
        if "base" in model_provenance
        else resolve_hf_provenance(base_spec["repo_id"], base_spec["revision"])
    )
    base_tok_rev = select_pinned_revision(base_spec["revision"], base_tok_prov.get("resolved_commit_sha"))
    tokenizer = AutoTokenizer.from_pretrained(base_spec["repo_id"], revision=base_tok_rev)
    rl_tok_match: Optional[bool] = None
    if "rl_zero_math" in model_keys:
        rl_spec = MODEL_SPECS["rl_zero_math"]
        rl_tok_rev = select_pinned_revision(
            rl_spec["revision"], model_provenance["rl_zero_math"].get("resolved_commit_sha")
        )
        rl_tok = AutoTokenizer.from_pretrained(rl_spec["repo_id"], revision=rl_tok_rev)
        rl_tok_match = bool(
            rl_tok.pad_token_id == tokenizer.pad_token_id
            and rl_tok.eos_token_id == tokenizer.eos_token_id
            and len(rl_tok) == len(tokenizer)
        )
        _log(
            f"Tokenizer check: base@{base_tok_rev[:12]}(pad={tokenizer.pad_token_id}, "
            f"eos={tokenizer.eos_token_id}, len={len(tokenizer)}) | rl_match={rl_tok_match}"
        )
        del rl_tok

    corpora = load_and_census_all_e2_corpora(
        tokenizer=tokenizer,
        n_docs=n_docs,
        seq_len=seq_len,
        seed=seed,
        expected_pad_id=EXPECTED_OLMO3_PAD_ID,
    )

    config_payload = {
        "script_version": SCRIPT_VERSION,
        "models": {mk: model_provenance[mk]["resolved_commit_sha"] for mk in model_keys},
        "layers": [int(l) for l in layers],
        "k_rot": int(k_rot),
        "q": float(q),
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "smoke": bool(smoke),
        "runtime_dtype": "torch.float32",
        "corpus_sha256": corpora["corpus_sha256"],
    }
    config_hash = compute_config_hash(config_payload)
    _log(f"Computed strict E2 config_hash = {config_hash}")

    # Deterministic Haar rotation bank generated on demand once we know d_mlp
    rot_bank_cpu: Dict[Tuple[int, int], torch.Tensor] = {}
    rot_orth_meta: Dict[Tuple[int, int], Dict[str, float]] = {}

    def _ensure_rot_bank(d_mlp: int) -> None:
        if rot_bank_cpu:
            return
        _log(f"Generating {len(layers) * k_rot} Haar orthogonal matrices (d={d_mlp}) in fp64...")
        t0 = time.time()
        for l in layers:
            for k in range(k_rot):
                r_cpu, diag = generate_haar_orthogonal_fp64_to_fp32(
                    d=d_mlp,
                    seed=make_rotation_seed(seed, int(l), int(k)),
                    device=device,
                )
                rot_bank_cpu[(int(l), int(k))] = r_cpu
                rot_orth_meta[(int(l), int(k))] = diag
        _log(f"Generated Haar bank in {time.time() - t0:.1f}s (all fp64 < 1e-12 & fp32 < 1e-5 verified)")

    part_a_results: Dict[str, Dict[str, Any]] = {}
    part_b_results: Dict[str, Any] = {}

    for mk in model_keys:
        spec = MODEL_SPECS[mk]
        prov = model_provenance[mk]
        part_a_results[mk] = {}

        # Determine which shards are missing for this model before loading weights!
        missing_domains: List[str] = []
        if run_part_a:
            for dom in domains:
                sp = shards_dir / shard_filename(f"e2_partA_{mk}_{dom}", config_hash)
                cached = None if force else load_verified_shard(sp, config_hash)
                if cached is not None:
                    _log(f"Loaded verified Part A shard: {sp.name}")
                    part_a_results[mk][dom] = cached["result"]
                else:
                    missing_domains.append(dom)

        part_b_shard_path = shards_dir / shard_filename(f"e2_partB_{mk}", config_hash)
        need_part_b = False
        if run_part_b:
            cached_b = None if force else load_verified_shard(part_b_shard_path, config_hash)
            if cached_b is not None:
                _log(f"Loaded verified Part B shard: {part_b_shard_path.name}")
                part_b_results[mk] = cached_b["result"]
            else:
                need_part_b = True

        if not missing_domains and not need_part_b:
            _log(f"[{mk}] All requested shards cached and config_hash-verified; skipping model load.")
            continue

        new_part_a, new_part_b = _evaluate_single_model_e2(
            mk=mk,
            spec=spec,
            prov=prov,
            missing_domains=missing_domains,
            need_part_b=need_part_b,
            part_b_shard_path=part_b_shard_path,
            shards_dir=shards_dir,
            config_hash=config_hash,
            corpora=corpora,
            layers=layers,
            rot_bank_cpu=rot_bank_cpu,
            rot_orth_meta=rot_orth_meta,
            ensure_rot_bank=_ensure_rot_bank,
            k_rot=k_rot,
            q=q,
            batch_size=batch_size,
            n_boot=n_boot,
            seed=seed,
            device=device,
        )
        part_a_results[mk].update(new_part_a)
        if new_part_b is not None:
            part_b_results[mk] = new_part_b

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if evict_cache:
            evict_hf_repo_cache(spec["repo_id"])

    global_part_a_gates = (
        _build_global_part_a_gate_summary(part_a_results, layers)
        if run_part_a
        else None
    )

    final_payload: Dict[str, Any] = {
        "experiment": "V5.2_E2_domain_and_padding_bridge",
        "config_hash": config_hash,
        "config": config_payload,
        "runtime_provenance": get_runtime_provenance(device),
        "model_provenance": model_provenance,
        "tokenizer_provenance": {
            "base_repo": base_spec["repo_id"],
            "revision_loaded": base_tok_rev,
            "pad_token_id": int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None,
            "eos_token_id": int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None,
            "vocab_len": int(len(tokenizer)),
            "rl_tokenizer_matches_base": rl_tok_match,
        },
        "corpus_census": {
            "part_a": {d: corpora["part_a"][d]["census"] for d in DOMAINS},
            "part_b_gsm8k": corpora["part_b_gsm8k"]["census"],
            "corpus_sha256": corpora["corpus_sha256"],
        },
        "global_part_a_gates": global_part_a_gates,
        "part_a_three_domain_single_layer": part_a_results if run_part_a else None,
        "part_b_padding_factorial_bridge": part_b_results if run_part_b else None,
    }

    out_path = out_dir / "v5_2_e2_domain_and_padding_bridge.json"
    atomic_write_json(out_path, final_payload)
    _log(f"Wrote final merged E2 results -> {out_path}")
    return final_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5.2 E2: Hardened Single-Layer 3-Domain Check (K=3, Pure fp32) + 2x2 Padding Bridge"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2"),
        help="Output directory for shards_e2/ and v5_2_e2_domain_and_padding_bridge.json",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        choices=list(MODEL_SPECS.keys()),
        help="Models to evaluate (default: base rl_zero_math)",
    )
    p.add_argument(
        "--domains",
        nargs="+",
        default=list(DOMAINS),
        choices=list(DOMAINS),
        help="Part A domains (default: D_pre D_math D_code)",
    )
    p.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=list(PROBE_LAYERS),
        help="Probe layers (default: 4 12 20 28)",
    )
    p.add_argument("--k_rot", type=int, default=DEFAULT_K_ROT, help="Number of Haar rotations (default: 3)")
    p.add_argument("--q", type=float, default=Q_ABLATE, help="Ablation quantile (default: 0.922)")
    p.add_argument("--n_docs", type=int, default=DEFAULT_N_DOCS, help="Cal/eval blocks per domain (default: 64)")
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN, help="Sequence length (default: 192)")
    p.add_argument("--n_boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap replicates (default: 10000)")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (default: 8)")
    p.add_argument("--seed", type=int, default=42, help="Global RNG seed")
    p.add_argument("--smoke", action="store_true", help="Fast smoke mode (n_docs=16, k_rot=2, n_boot=500)")
    p.add_argument("--skip_part_a", action="store_true", help="Skip Part A")
    p.add_argument("--skip_part_b", action="store_true", help="Skip Part B")
    p.add_argument("--no_evict_cache", action="store_true", help="Do not evict HF cache between models")
    p.add_argument("--force", action="store_true", help="Ignore existing verified shards and recompute")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_e2_suite(
        out_dir=args.out_dir,
        model_keys=args.models,
        domains=args.domains,
        layers=args.layers,
        k_rot=int(args.k_rot),
        q=float(args.q),
        n_docs=int(args.n_docs),
        seq_len=int(args.seq_len),
        n_boot=int(args.n_boot),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        smoke=bool(args.smoke),
        run_part_a=not bool(args.skip_part_a),
        run_part_b=not bool(args.skip_part_b),
        evict_cache=not bool(args.no_evict_cache),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
