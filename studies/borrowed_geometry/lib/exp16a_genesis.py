"""Experiment 16A: Three Alien Universes, One Architecture, Live Genesis (0 -> 1B Tokens).

Trains three matched 88.1M-parameter RoPE + RMSNorm + SwiGLU transformers
(``GENESIS_88M_CONFIG``, identical ``init_seed=42``, ``V=4096``, ``T=512``) from
scratch to 1.0B tokens on three maximally alien discrete universes:
  - **Universe A (`integers`):** Pure discrete syntax (40% Associative Recall +
    Register Overwrite + Noisy Majority, 35% Span Copy + Random Permutation
    Tracking, 25% Nested Dyck-64 depth <= 8), tokens in ``0..4094``, ``EOS=4095``.
  - **Universe B (`proteins`):** Real UniRef50 FASTA stream (``V=4096`` BPE
    trained on first 50 MB of sequences), packed into ``uint16`` memmaps.
  - **Universe C (`english`):** Real FineWeb-Edu ``sample-10BT`` shards 0 & 1
    (``V=4096`` byte-level BPE trained on first 50 MB of text), packed into
    ``uint16`` memmaps.

Saves exact log-spaced ``bf16`` archival checkpoints at
``[0, 1M, 3M, 10M, 30M, 100M, 300M, 600M, 1000M]`` tokens (steps
``[0, 15, 46, 153, 458, 1526, 4578, 9155, 15259]`` at ``65,536 tok/step``)
with optional per-checkpoint S3 upload and rolling ``latest_resume.pt``.

Then runs the 4-phase Genesis Evaluation Suite on 100% MLP-stripped
(``zero_mlp=True``) attention-only slices:
  1. ``transfer``: ``C1a, C2, P2 (pool=4096), KS-PDE (pool=2048)`` across all 27
     checkpoints + ``RowShuffle(Attn-Only)`` nulls at ``0M`` & ``1000M`` +
     ``L2..9`` (``split=4``) at ``1000M``.
  2. ``order_params``: Schur ``S_V -> O(d)`` head isotropy, Chen Path Signature
     ``S^(3)`` stitching on ``{c1a, p2}``, and Top-2 Induction-Head Causal
     Knockout ``z``-scores on ``{c1a, p2}``.
  3. ``procrustes_traj``: Across all 9 checkpoints on ``{c1a, p2}``, pairwise
     bidirectional Orthogonal Procrustes vs Ridge (``n_perm=10``) between
     ``Integers <-> Proteins``, ``Integers <-> English``, ``Proteins <-> English``,
     and each universe ``<-> Feynman v2``.
  4. ``pentagram``: At ``1000M`` on ``{c1a, c2, p2}``, all 10 unordered
     bidirectional pairs of the 5-Node Pentagram
     ``{Integers, Proteins, English, Feynman v2, Qwen3-30B-A3B L16..23 Attn-Only}``.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import itertools
import json
import math
import os
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import FrozenHFSlice, ScalarRMSMatcher
from .exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM, sample_dyck
from .exp10_compiler import (
    _as_generator,
    _atomic_torch_save,
    _cast_state_dict,
    _rand_int,
    _sample_assoc_recall_episodes,
    _sample_register_overwrite_episodes,
    sample_uniform_span_copy,
)
from .exp11_compiler import (
    _sample_noisy_majority_episodes,
    probe_per_head_circuit_scores,
    run_causal_head_knockout_on_task,
)
from .exp12_platonic_ops import (
    compute_head_isotropy_metrics,
    stitch_path_signature_to_slice,
)
from .exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
    evaluate_procrustes_vs_ridge_stitch,
)
from .exp15b_coprocessor import KuramotoSivashinskyPDETask
from .physics_tasks import HaarLorenz63Task
from .tasks import TaskBatch, derive_seed
from .transfer import LinearTransferModel, TrainConfig, evaluate_lengths, train_transfer

# ---------------------------------------------------------------------------
# Constants & Matched 88.1M Architecture Config
# ---------------------------------------------------------------------------

GENESIS_88M_CONFIG = CompilerConfig(
    n_layers=12,
    hidden_size=768,
    n_heads=12,
    head_dim=64,
    ffn_size=2048,
    vocab_size=4096,
    max_seq_len=512,
    rope_theta=10000.0,
    rms_norm_eps=1e-6,
    init_std=0.02,
    tie_word_embeddings=True,
)

GENESIS_INIT_SEED: int = 42
EOS_TOKEN_ID: int = 4095
UNIVERSES: tuple[str, ...] = ("integers", "proteins", "english")

GENESIS_CKPT_TOKENS_M: tuple[int, ...] = (0, 1, 3, 10, 30, 100, 300, 600, 1000)
GENESIS_CKPT_STEPS: dict[int, int] = {
    0: 0,
    1: 15,
    3: 46,
    10: 153,
    30: 458,
    100: 1526,
    300: 4578,
    600: 9155,
    1000: 15259,
}

DEFAULT_S3_CKPT_PREFIX: str = "s3://pg-lineage-769063704696/exp16a/checkpoints"
UNIREF50_FASTA_GZ_URL: str = (
    "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"
)
FINEWEB_EDU_PARQUET_URLS: tuple[str, ...] = (
    "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/parquet/sample-10BT/train/0.parquet",
    "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/parquet/sample-10BT/train/1.parquet",
)

ALL_EVAL_PHASES: tuple[str, ...] = ("transfer", "order_params", "procrustes_traj", "pentagram")
TRANSFER_TASKS: tuple[str, ...] = ("c1a", "c2", "p2", "ks_pde")
ORDER_PARAM_TASKS: tuple[str, ...] = ("c1a", "p2")
PROCRUSTES_TRAJ_TASKS: tuple[str, ...] = ("c1a", "p2")
PENTAGRAM_TASKS: tuple[str, ...] = ("c1a", "c2", "p2")


def build_genesis_model(
    cfg: CompilerConfig | None = None,
    init_seed: int = GENESIS_INIT_SEED,
) -> TinyCompilerLM:
    """Instantiate a matched Genesis ``TinyCompilerLM`` with deterministic seed."""
    use_cfg = GENESIS_88M_CONFIG if cfg is None else cfg
    return TinyCompilerLM(use_cfg, init_seed=int(init_seed))


def count_unique_params(model: nn.Module) -> int:
    """Count unique parameters (respecting weight tying between embed_tokens & lm_head)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = p.data_ptr()
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return int(total)


def ckpt_filename(universe: str, tokens_m: int) -> str:
    return f"{universe}_{int(tokens_m)}M.pt"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "r", encoding="utf-8") as fh:
            json.load(fh)
        return True
    except Exception:
        return False


def _strip_tensors(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _strip_tensors(v) for k, v in obj.items() if not isinstance(v, (Tensor, nn.Module))}
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Universe A: Pure Discrete Syntax ("integers", 0..4094, EOS=4095)
# ---------------------------------------------------------------------------

def _sample_permutation_tracking_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    *,
    min_slots: int = 6,
    max_slots: int = 12,
) -> Tensor:
    """Pure discrete random permutation tracking in ``[0, v_eff)``.

    Each episode samples fresh disjoint slot symbols ``S[0..K-1]`` and initial
    value symbols ``V[0..K-1]``, emits the initial binding ``[s_0, v_0, ..., s_{K-1}, v_{K-1}]``,
    applies random 2-slot transpositions ``[swap_marker, s_i, s_j]`` (updating the
    latent bijection ``state``), and queries ``[query_marker, s_q, state[s_q]]``.
    All markers and symbols are freshly drawn per episode so the circuit must be
    purely symbolic and permutation-invariant.
    """
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)
    if seq_len < 12:
        raise ValueError(f"seq_len must be >= 12 for permutation_tracking, got {seq_len}")
    if v_eff < 16:
        raise ValueError(f"v_eff ({v_eff}) too small for permutation_tracking")

    max_k = max(3, min(int(max_slots), (v_eff - 4) // 2, max(3, seq_len // 12)))
    min_k = min(int(min_slots), max_k)
    rows: list[list[int]] = []

    for _ in range(n_seqs):
        K = _rand_int(gen, min_k, max_k)
        perm = torch.randperm(v_eff, generator=gen)[: 2 * K + 2].tolist()
        swap_tok = perm[0]
        query_tok = perm[1]
        slots = perm[2 : 2 + K]
        vals = perm[2 + K : 2 + 2 * K]
        state = list(vals)

        seq: list[int] = []
        # Initial bindings
        for i in range(K):
            seq.append(slots[i])
            seq.append(state[i])

        # Alternate bursts of random swaps and state queries until seq_len
        while len(seq) + 3 <= seq_len:
            rem_triples = (seq_len - len(seq)) // 3
            # Interleave swaps (65%) and queries (35%), ending with queries
            do_query = rem_triples <= max(2, K // 2) or (
                int(torch.randint(0, 100, (1,), generator=gen).item()) < 35
            )
            if do_query:
                qi = _rand_int(gen, 0, K - 1)
                seq.append(query_tok)
                seq.append(slots[qi])
                seq.append(state[qi])
            else:
                i = _rand_int(gen, 0, K - 1)
                j = _rand_int(gen, 0, K - 2)
                if j >= i:
                    j += 1
                state[i], state[j] = state[j], state[i]
                seq.append(swap_tok)
                seq.append(slots[i])
                seq.append(slots[j])

        # Pad remaining 0..2 tokens with fresh valid tokens in [0, v_eff)
        while len(seq) < seq_len:
            seq.append(slots[_rand_int(gen, 0, K - 1)])

        rows.append(seq[:seq_len])

    return torch.tensor(rows, dtype=torch.long)


def _sample_symbolic_dyck64(
    n_seqs: int,
    seq_len: int,
    vocab_size: int,
    gen: torch.Generator,
    *,
    n_types: int = 64,
    max_depth: int = 8,
) -> Tensor:
    """Nested Dyck-64 (``depth <= 8``) with per-episode random token relabeling in ``0..V-2``."""
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)
    v_eff = vocab_size - 1
    k_types = min(int(n_types), max(1, v_eff // 2))
    dyck_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
    raw = sample_dyck(
        n_seqs,
        seq_len,
        vocab_size=vocab_size,
        seed=dyck_seed,
        n_types=k_types,
        max_depth=max_depth,
    )
    # Relabel the 2*k_types bracket IDs into random distinct tokens in [0, v_eff) per episode
    # so the model learns symbolic stack-tracking over the full V=4096 vocabulary.
    out = torch.empty_like(raw)
    n_syms = 2 * k_types
    for b in range(n_seqs):
        sym_map = torch.randperm(v_eff, generator=gen)[:n_syms]
        out[b] = sym_map[raw[b]]
    return out


def sample_universe_a_integers(
    batch_size: int,
    seq_len: int = 512,
    vocab_size: int = 4096,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """Universe A (``integers``) pure-syntax generator (tokens in ``0..vocab_size-1``, ``EOS=vocab_size-1``).

    Exact mixture:
      - 40% Associative Recall + Register Overwrite + Noisy Majority
      - 35% Span Copy + Random Permutation Tracking
      - 25% Nested Dyck-64 (``depth <= 8``)
    """
    if batch_size < 1 or seq_len < 16:
        raise ValueError(f"Expected batch_size>=1, seq_len>=16, got ({batch_size}, {seq_len})")
    if vocab_size < 32:
        raise ValueError(f"vocab_size must be >= 32, got {vocab_size}")

    v_eff = vocab_size - 1  # 0..4094 content tokens; 4095 = EOS
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    # 40% group 1: split evenly across AR, Overwrite, Noisy Majority
    n_ar = int((u < 0.1334).sum().item())
    n_ow = int(((u >= 0.1334) & (u < 0.2667)).sum().item())
    n_nm = int(((u >= 0.2667) & (u < 0.4000)).sum().item())
    # 35% group 2: split evenly across Span Copy & Random Permutation Tracking
    n_sc = int(((u >= 0.4000) & (u < 0.5750)).sum().item())
    n_pt = int(((u >= 0.5750) & (u < 0.7500)).sum().item())
    # 25% group 3: Nested Dyck-64 (depth <= 8)
    n_dy = batch_size - (n_ar + n_ow + n_nm + n_sc + n_pt)

    parts: list[Tensor] = []
    if n_ar > 0:
        parts.append(_sample_assoc_recall_episodes(n_ar, seq_len, v_eff, gen))
    if n_ow > 0:
        parts.append(_sample_register_overwrite_episodes(n_ow, seq_len, v_eff, gen))
    if n_nm > 0:
        parts.append(_sample_noisy_majority_episodes(n_nm, seq_len, v_eff, gen))
    if n_sc > 0:
        parts.append(sample_uniform_span_copy(n_sc, seq_len, vocab_size=vocab_size, rng=gen))
    if n_pt > 0:
        parts.append(_sample_permutation_tracking_episodes(n_pt, seq_len, v_eff, gen))
    if n_dy > 0:
        parts.append(_sample_symbolic_dyck64(n_dy, seq_len, vocab_size=vocab_size, gen=gen))

    out = torch.cat(parts, dim=0)
    # Terminate each episode with EOS_TOKEN_ID (vocab_size - 1) at final position
    out[:, -1] = vocab_size - 1
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


# ---------------------------------------------------------------------------
# Network Helpers (Retry / Backoff / Redirects / S3 Sync)
# ---------------------------------------------------------------------------

def _open_url_with_retry(
    url: str,
    *,
    max_attempts: int = 4,
    timeout: int = 120,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    headers = {"User-Agent": "Mozilla/5.0 (Exp16A-Genesis/1.0)"}
    if extra_headers:
        headers.update(extra_headers)
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                sleep_s = 2.0 ** attempt
                print(
                    f"[Exp16A] URL open failed ({attempt}/{max_attempts}) for {url}: {exc}; "
                    f"retrying in {sleep_s:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to open {url} after {max_attempts} attempts: {last_err}") from last_err


def _download_file_with_retry(
    url: str,
    dst: Path,
    *,
    max_attempts: int = 4,
    timeout: int = 120,
    chunk_bytes: int = 1 << 20,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with _open_url_with_retry(url, max_attempts=1, timeout=timeout) as resp:
                with open(tmp, "wb") as out_f:
                    while True:
                        chunk = resp.read(chunk_bytes)
                        if not chunk:
                            break
                        out_f.write(chunk)
            os.replace(tmp, dst)
            return dst
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt < max_attempts:
                sleep_s = 2.0 ** attempt
                print(
                    f"[Exp16A] Download failed ({attempt}/{max_attempts}) for {url}: {exc}; "
                    f"retrying in {sleep_s:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts: {last_err}") from last_err


def _s3_cp(src: str, dst: str, *, max_attempts: int = 3) -> None:
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            subprocess.run(
                ["aws", "s3", "cp", src, dst, "--only-show-errors"],
                check=True,
            )
            return
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(2.0 ** attempt)
    raise RuntimeError(f"aws s3 cp {src} -> {dst} failed after {max_attempts} attempts: {last_err}") from last_err


# ---------------------------------------------------------------------------
# Universe B (Proteins — Real UniRef50, V=4096 BPE) & Universe C (English — FineWeb-Edu, V=4096 BPE)
# ---------------------------------------------------------------------------

def _iter_uniref50_fasta_sequences(
    url: str = UNIREF50_FASTA_GZ_URL,
    *,
    max_attempts: int = 4,
    max_read_retries: int = 6,
    chunk_bytes: int = 1 << 18,
) -> Iterator[str]:
    """Stream UniRef50 FASTA sequences via ``urllib`` + ``zlib.decompressobj(16 + zlib.MAX_WBITS)``.

    Tracks ``compressed_offset`` across reads and resumes mid-stream drops using
    HTTP ``Range: bytes={compressed_offset}-`` into the same ``zlib`` decompressor.
    """
    resp = _open_url_with_retry(url, max_attempts=max_attempts, timeout=120)
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    compressed_offset = 0
    read_retries = 0
    leftover = ""
    cur_seq: list[str] = []
    try:
        while True:
            try:
                raw = resp.read(chunk_bytes)
            except (urllib.error.URLError, http.client.IncompleteRead, OSError, TimeoutError) as exc:
                try:
                    resp.close()
                except Exception:
                    pass
                read_retries += 1
                if read_retries > max_read_retries:
                    raise RuntimeError(
                        f"[Exp16A proteins] Mid-stream read failed at compressed_offset={compressed_offset} "
                        f"after {max_read_retries} retries: {exc}"
                    ) from exc
                sleep_s = min(60.0, 2.0 ** read_retries)
                print(
                    f"[Exp16A proteins] Mid-stream read drop ({read_retries}/{max_read_retries}) "
                    f"at byte {compressed_offset}: {exc}; resuming via Range in {sleep_s:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
                hdrs = {"Range": f"bytes={compressed_offset}-"} if compressed_offset > 0 else None
                resp = _open_url_with_retry(url, max_attempts=max_attempts, timeout=120, extra_headers=hdrs)
                if compressed_offset > 0 and getattr(resp, "status", None) not in (206, None):
                    raise RuntimeError(
                        f"[Exp16A proteins] Server ignored Range header (HTTP {resp.status}) "
                        f"when resuming at byte {compressed_offset}"
                    )
                continue

            if not raw:
                break
            compressed_offset += len(raw)
            read_retries = 0
            text = leftover + decomp.decompress(raw).decode("ascii", errors="ignore")
            lines = text.splitlines(keepends=True)
            if lines and not lines[-1].endswith(("\n", "\r")):
                leftover = lines.pop()
            else:
                leftover = ""
            for line in lines:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if cur_seq:
                        yield "".join(cur_seq)
                        cur_seq.clear()
                else:
                    cur_seq.append(s)
        tail = leftover + decomp.flush().decode("ascii", errors="ignore")
        for line in tail.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_seq:
                    yield "".join(cur_seq)
                    cur_seq.clear()
            else:
                cur_seq.append(s)
        if cur_seq:
            yield "".join(cur_seq)
    finally:
        resp.close()


def _iter_synthetic_protein_sequences(seed: int = 42) -> Iterator[str]:
    """Deterministic synthetic amino-acid sequences (ONLY for ``dry=True, synthetic_fallback=True``)."""
    aa = "ACDEFGHIKLMNPQRSTVWY"
    motifs = [
        "GXGXXG", "VAVK", "DFG", "HRD", "KDEL", "DEAD", "PWWP", "CCHH",
        "MVHLTPEEK", "GLSDGEWQL", "KVLGAFSDG", "LSELHCDKL", "HVDPENFRL",
    ]
    rng = np.random.default_rng(int(seed))
    aa_arr = np.array(list(aa))
    while True:
        length = int(rng.integers(120, 420))
        chars = aa_arr[rng.integers(0, len(aa), size=length)].tolist()
        # Inject recurring motifs so BPE learns realistic k-mers
        for _ in range(int(rng.integers(2, 6))):
            m = motifs[int(rng.integers(0, len(motifs)))]
            pos = int(rng.integers(0, max(1, length - len(m))))
            chars[pos : pos + len(m)] = list(m)
        yield "".join(chars)


def _iter_synthetic_english_docs(seed: int = 42) -> Iterator[str]:
    """Deterministic synthetic English paragraphs (ONLY for ``dry=True, synthetic_fallback=True``)."""
    vocab = [
        "The", "theory", "of", "differential", "geometry", "connects", "curvature",
        "parallel", "transport", "and", "harmonic", "analysis", "across", "manifolds",
        "while", "statistical", "mechanics", "describes", "phase", "transitions",
        "entropy", "equilibrium", "scaling", "laws", "in", "complex", "systems",
        "molecular", "biology", "explains", "how", "folding", "catalysis", "binding",
        "emerges", "from", "sequence", "structure", "dynamics", "computation",
        "algorithms", "information", "networks", "symmetry", "invariance", "conservation",
        "energy", "momentum", "spectral", "operators", "linear", "algebra", "matrices",
        "convergence", "optimization", "gradients", "representations", "manifolds.",
    ]
    rng = np.random.default_rng(int(seed))
    n_v = len(vocab)
    while True:
        n_words = int(rng.integers(80, 220))
        idx = rng.integers(0, n_v, size=n_words)
        words = [vocab[int(i)] for i in idx]
        yield " ".join(words) + "\n"


def _train_bpe_tokenizer(
    sample_path: Path,
    tok_path: Path,
    *,
    vocab_size: int = 4096,
    byte_level: bool = False,
) -> Any:
    """Train a deterministic BPE tokenizer of size ``vocab_size - 1`` (reserving ``vocab_size - 1`` for EOS)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    bpe_vocab = int(vocab_size) - 1
    if bpe_vocab < 64:
        raise ValueError(f"vocab_size ({vocab_size}) too small for BPE")

    tok = Tokenizer(models.BPE(unk_token=None if byte_level else "<unk>"))
    if byte_level:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=bpe_vocab,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
    else:
        trainer = trainers.BpeTrainer(
            vocab_size=bpe_vocab,
            min_frequency=2,
            special_tokens=["<unk>"],
            show_progress=False,
        )

    tok.train([str(sample_path)], trainer=trainer)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))
    return tok


def _pack_stream_to_memmaps(
    doc_iter: Iterator[str],
    tokenizer: Any,
    *,
    train_path: Path,
    val_path: Path,
    target_train_tokens: int,
    target_val_tokens: int,
    eos_id: int,
    encode_batch_size: int = 1024,
    log_prefix: str = "[Exp16A]",
) -> dict[str, int]:
    """Encode documents into ``val.bin`` then ``train.bin`` as contiguous ``np.uint16`` arrays."""
    if eos_id >= 65536:
        raise ValueError(f"eos_id ({eos_id}) exceeds uint16 range")

    val_tmp = val_path.with_suffix(".bin.tmp")
    train_tmp = train_path.with_suffix(".bin.tmp")
    val_written = 0
    train_written = 0
    docs_encoded = 0
    t0 = time.time()
    next_log = 50_000_000

    with open(val_tmp, "wb") as fv, open(train_tmp, "wb") as ft:
        batch_docs: list[str] = []

        def _flush_batch(docs: list[str]) -> bool:
            nonlocal val_written, train_written, docs_encoded, next_log
            if not docs:
                return False
            encs = tokenizer.encode_batch(docs)
            docs_encoded += len(docs)
            flat: list[int] = []
            for enc in encs:
                ids = enc.ids
                if ids:
                    flat.extend(ids)
                    flat.append(eos_id)
            if not flat:
                return False
            arr = np.asarray(flat, dtype=np.uint16)
            offset = 0
            if val_written < target_val_tokens:
                need_v = target_val_tokens - val_written
                take_v = min(need_v, arr.size)
                fv.write(arr[:take_v].tobytes())
                val_written += take_v
                offset = take_v
            if offset < arr.size and train_written < target_train_tokens:
                need_t = target_train_tokens - train_written
                take_t = min(need_t, arr.size - offset)
                ft.write(arr[offset : offset + take_t].tobytes())
                train_written += take_t

            if train_written >= next_log:
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"{log_prefix} packed {train_written / 1e6:.1f}M / {target_train_tokens / 1e6:.1f}M "
                    f"train tokens ({docs_encoded:,} docs, {train_written / dt / 1e6:.2f}M tok/s)",
                    flush=True,
                )
                next_log += 50_000_000
            return val_written >= target_val_tokens and train_written >= target_train_tokens

        for doc in doc_iter:
            if not doc:
                continue
            batch_docs.append(doc)
            if len(batch_docs) >= encode_batch_size:
                done = _flush_batch(batch_docs)
                batch_docs.clear()
                if done:
                    break
        if batch_docs and not (val_written >= target_val_tokens and train_written >= target_train_tokens):
            _flush_batch(batch_docs)

    if val_written < target_val_tokens or train_written < target_train_tokens:
        for p in (val_tmp, train_tmp):
            if p.exists():
                p.unlink()
        raise RuntimeError(
            f"{log_prefix} stream exhausted early: got val={val_written}/{target_val_tokens}, "
            f"train={train_written}/{target_train_tokens}"
        )

    os.replace(val_tmp, val_path)
    os.replace(train_tmp, train_path)
    return {
        "train_tokens": int(train_written),
        "val_tokens": int(val_written),
        "docs_encoded": int(docs_encoded),
    }


def prepare_proteins_memmap(
    data_dir: Path | str,
    *,
    target_train_tokens: int = 1_050_000_000,
    target_val_tokens: int = 10_000_000,
    vocab_size: int = 4096,
    bpe_sample_bytes: int = 50_000_000,
    dry: bool = False,
    synthetic_fallback: bool = False,
    seed: int = 42,
    url: str = UNIREF50_FASTA_GZ_URL,
) -> dict[str, Any]:
    """Prepare Universe B (``proteins``) ``V=4096`` BPE + ``train.bin`` / ``val.bin`` uint16 memmaps."""
    if synthetic_fallback and not dry:
        raise ValueError("synthetic_fallback=True is ONLY permitted when dry=True")

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    tok_path = out_dir / "tokenizer.json"
    meta_path = out_dir / "meta.json"

    if (
        _is_valid_json(meta_path)
        and train_path.is_file()
        and val_path.is_file()
        and tok_path.is_file()
    ):
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if (
            int(meta.get("train_tokens", 0)) >= target_train_tokens
            and int(meta.get("val_tokens", 0)) >= target_val_tokens
            and int(meta.get("vocab_size", 0)) == vocab_size
        ):
            return meta

    eos_id = int(vocab_size) - 1
    sample_path = out_dir / "bpe_sample.txt"
    eff_sample_bytes = min(int(bpe_sample_bytes), 512_000) if dry else int(bpe_sample_bytes)

    use_synth = bool(dry and synthetic_fallback)
    sample_iter = (
        _iter_synthetic_protein_sequences(seed=seed)
        if use_synth
        else _iter_uniref50_fasta_sequences(url=url, max_attempts=4)
    )

    sample_count = 0
    collected_bytes = 0
    try:
        with open(sample_path, "w", encoding="utf-8") as sf:
            for seq in sample_iter:
                sf.write(seq + "\n")
                sample_count += 1
                collected_bytes += len(seq) + 1
                if collected_bytes >= eff_sample_bytes:
                    break
    finally:
        close_fn = getattr(sample_iter, "close", None)
        if callable(close_fn):
            close_fn()

    if collected_bytes == 0:
        raise RuntimeError("[Exp16A proteins] Collected 0 bytes from sequence stream")

    print(
        f"[Exp16A proteins] Training V={vocab_size} BPE on {collected_bytes / 1e6:.2f} MB "
        f"({sample_count:,} sequences)...",
        flush=True,
    )
    tok = _train_bpe_tokenizer(sample_path, tok_path, vocab_size=vocab_size, byte_level=False)

    # Open a fresh stream for memmap packing so the HTTP socket is never left idle during BPE training
    pack_iter = (
        _iter_synthetic_protein_sequences(seed=seed)
        if use_synth
        else _iter_uniref50_fasta_sequences(url=url, max_attempts=4)
    )
    try:
        stats = _pack_stream_to_memmaps(
            pack_iter,
            tok,
            train_path=train_path,
            val_path=val_path,
            target_train_tokens=target_train_tokens,
            target_val_tokens=target_val_tokens,
            eos_id=eos_id,
            encode_batch_size=512 if dry else 2048,
            log_prefix="[Exp16A proteins]",
        )
    finally:
        close_fn = getattr(pack_iter, "close", None)
        if callable(close_fn):
            close_fn()
    if sample_path.exists():
        sample_path.unlink()

    meta = {
        "universe": "proteins",
        "source": "synthetic_dry" if use_synth else url,
        "vocab_size": int(vocab_size),
        "eos_token_id": eos_id,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "tokenizer_path": str(tok_path),
        **stats,
    }
    _atomic_write_json(meta_path, meta)
    return meta


def prepare_english_memmap(
    data_dir: Path | str,
    *,
    target_train_tokens: int = 1_050_000_000,
    target_val_tokens: int = 10_000_000,
    vocab_size: int = 4096,
    bpe_sample_bytes: int = 50_000_000,
    dry: bool = False,
    synthetic_fallback: bool = False,
    seed: int = 42,
    parquet_urls: Sequence[str] = FINEWEB_EDU_PARQUET_URLS,
) -> dict[str, Any]:
    """Prepare Universe C (``english``) ``V=4096`` byte-level BPE + ``train.bin`` / ``val.bin`` uint16 memmaps."""
    if synthetic_fallback and not dry:
        raise ValueError("synthetic_fallback=True is ONLY permitted when dry=True")

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    tok_path = out_dir / "tokenizer.json"
    meta_path = out_dir / "meta.json"

    if (
        _is_valid_json(meta_path)
        and train_path.is_file()
        and val_path.is_file()
        and tok_path.is_file()
    ):
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if (
            int(meta.get("train_tokens", 0)) >= target_train_tokens
            and int(meta.get("val_tokens", 0)) >= target_val_tokens
            and int(meta.get("vocab_size", 0)) == vocab_size
        ):
            return meta

    eos_id = int(vocab_size) - 1
    sample_path = out_dir / "bpe_sample.txt"
    eff_sample_bytes = min(int(bpe_sample_bytes), 512_000) if dry else int(bpe_sample_bytes)
    use_synth = bool(dry and synthetic_fallback)

    if use_synth:
        def _doc_stream() -> Iterator[str]:
            yield from _iter_synthetic_english_docs(seed=seed)
    else:
        import pyarrow.parquet as pq

        shard_paths: list[Path] = []
        for si, url in enumerate(parquet_urls):
            dst = out_dir / f"shard_{si:04d}.parquet"
            print(f"[Exp16A english] Downloading shard {si}: {url} -> {dst}", flush=True)
            _download_file_with_retry(url, dst, max_attempts=4, timeout=180)
            shard_paths.append(dst)

        def _doc_stream() -> Iterator[str]:
            for sp in shard_paths:
                pf = pq.ParquetFile(str(sp))
                for rb in pf.iter_batches(batch_size=1024, columns=["text"]):
                    col = rb.column(0)
                    for item in col.to_pylist():
                        if isinstance(item, str) and item:
                            yield item

    stream_it = _doc_stream()
    buffered_docs: list[str] = []
    collected_bytes = 0
    with open(sample_path, "w", encoding="utf-8") as sf:
        for doc in stream_it:
            sf.write(doc + "\n")
            buffered_docs.append(doc)
            collected_bytes += len(doc.encode("utf-8", errors="ignore")) + 1
            if collected_bytes >= eff_sample_bytes:
                break

    if collected_bytes == 0:
        raise RuntimeError("[Exp16A english] Collected 0 bytes from document stream")

    print(
        f"[Exp16A english] Training V={vocab_size} byte-level BPE on {collected_bytes / 1e6:.2f} MB "
        f"({len(buffered_docs):,} docs)...",
        flush=True,
    )
    tok = _train_bpe_tokenizer(sample_path, tok_path, vocab_size=vocab_size, byte_level=True)

    def _combined_iter() -> Iterator[str]:
        yield from buffered_docs
        yield from stream_it

    stats = _pack_stream_to_memmaps(
        _combined_iter(),
        tok,
        train_path=train_path,
        val_path=val_path,
        target_train_tokens=target_train_tokens,
        target_val_tokens=target_val_tokens,
        eos_id=eos_id,
        encode_batch_size=512 if dry else 2048,
        log_prefix="[Exp16A english]",
    )
    if sample_path.exists():
        sample_path.unlink()

    meta = {
        "universe": "english",
        "source": "synthetic_dry" if use_synth else list(parquet_urls),
        "vocab_size": int(vocab_size),
        "eos_token_id": eos_id,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "tokenizer_path": str(tok_path),
        **stats,
    }
    _atomic_write_json(meta_path, meta)
    return meta


# ---------------------------------------------------------------------------
# Fast Deterministic Batch Loaders (Memmap + Integers Stream)
# ---------------------------------------------------------------------------

class MemmapBatchSampler:
    """Deterministic contiguous/random window sampler over a ``uint16`` token memmap."""

    def __init__(self, bin_path: Path | str, seq_len: int, seed: int = 42):
        self.bin_path = Path(bin_path)
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.n_tokens = int(self.data.shape[0])
        if self.n_tokens < self.seq_len + 1:
            raise ValueError(
                f"Memmap {self.bin_path} has {self.n_tokens} tokens, need >= {self.seq_len + 1}"
            )
        self.max_start = self.n_tokens - self.seq_len - 1
        self.seed = int(seed)

    def sample_batch(self, batch_size: int, step_idx: int) -> tuple[Tensor, Tensor]:
        rng = np.random.default_rng(self.seed + int(step_idx) * 1000003)
        starts = rng.integers(0, self.max_start + 1, size=batch_size, dtype=np.int64)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        idx = starts[:, None] + offsets
        chunk = np.asarray(self.data[idx], dtype=np.int64)
        x = torch.from_numpy(chunk[:, :-1])
        y = torch.from_numpy(chunk[:, 1:])
        return x, y


# ---------------------------------------------------------------------------
# Live Genesis Trainer (0 -> 1B Tokens, Log-Spaced Checkpoints, Resume + S3)
# ---------------------------------------------------------------------------

def _lr_at_step(
    step: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    if step <= 0:
        return peak_lr / max(warmup_steps, 1)
    if step <= warmup_steps:
        return peak_lr * (float(step) / float(max(warmup_steps, 1)))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


@torch.no_grad()
def _eval_lm_val_loss(
    model: nn.Module,
    universe: str,
    val_sampler: MemmapBatchSampler | None,
    *,
    cfg: CompilerConfig,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    n_batches: int = 8,
    seed: int = 99991,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext()
    )
    try:
        for bi in range(n_batches):
            if universe == "integers":
                toks = sample_universe_a_integers(
                    batch_size, seq_len=cfg.max_seq_len + 1, vocab_size=cfg.vocab_size, rng=seed + bi * 997
                )
                x = toks[:, :-1].to(device=device, non_blocking=True)
                y = toks[:, 1:].to(device=device, non_blocking=True)
            else:
                assert val_sampler is not None
                x_cpu, y_cpu = val_sampler.sample_batch(batch_size, step_idx=seed + bi)
                x = x_cpu.to(device=device, non_blocking=True)
                y = y_cpu.to(device=device, non_blocking=True)

            with amp_ctx:
                logits = model(x, mode="causal")
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
            total_loss += float(loss.item())
    finally:
        if was_training:
            model.train()
    return float(total_loss / max(n_batches, 1))


def train_genesis_universe(
    universe: str,
    out_dir: Path | str,
    *,
    data_dir: Path | str | None = None,
    cfg: CompilerConfig | None = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 64,
    grad_accum: int = 2,
    lr: float = 6e-4,
    min_lr: float = 6e-5,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    grad_clip: float = 1.0,
    warmup_steps: int = 150,
    total_steps: int = 15259,
    ckpt_steps: dict[int, int] | None = None,
    resume_every: int = 1000,
    seed: int = GENESIS_INIT_SEED,
    compile_model: bool = True,
    s3_ckpt_prefix: str | None = None,
    dry: bool = False,
    resume: bool = True,
    max_minutes: float = 360.0,
    verbose: bool = True,
    target_train_tokens: int | None = None,
) -> dict[str, Any]:
    """Train one Genesis universe (``integers``, ``proteins``, or ``english``) from 0 to 1B tokens."""
    if universe not in UNIVERSES:
        raise ValueError(f"Unknown universe {universe!r}; expected one of {UNIVERSES}")

    use_cfg = GENESIS_88M_CONFIG if cfg is None else cfg
    dev = torch.device(device)
    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints" / universe
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_path / f"{universe}_latest_resume.pt"
    summary_path = out_path / f"{universe}_train_summary.json"

    schedule_map: dict[int, int] = (
        dict(GENESIS_CKPT_STEPS) if ckpt_steps is None else {int(k): int(v) for k, v in ckpt_steps.items()}
    )
    step_to_tokens_m: dict[int, int] = {int(st): int(tm) for tm, st in schedule_map.items()}
    tokens_per_step = int(batch_size) * int(grad_accum) * int(use_cfg.max_seq_len)

    # 1. Prepare data samplers
    train_sampler: MemmapBatchSampler | None = None
    val_sampler: MemmapBatchSampler | None = None
    data_meta: dict[str, Any] = {"universe": universe}

    if universe in ("proteins", "english"):
        d_dir = Path(data_dir) if data_dir is not None else (out_path / "data" / universe)
        if dry:
            target_train = max(tokens_per_step * (total_steps + 4), 20_000)
        elif target_train_tokens is not None:
            target_train = int(target_train_tokens)
        else:
            target_train = 1_050_000_000
        target_val = max(use_cfg.max_seq_len * 32, 8_192) if dry else (2_000_000 if target_train_tokens is not None else 10_000_000)
        if universe == "proteins":
            data_meta = prepare_proteins_memmap(
                d_dir,
                target_train_tokens=target_train,
                target_val_tokens=target_val,
                vocab_size=use_cfg.vocab_size,
                dry=dry,
                synthetic_fallback=dry,
                seed=seed,
            )
        else:
            data_meta = prepare_english_memmap(
                d_dir,
                target_train_tokens=target_train,
                target_val_tokens=target_val,
                vocab_size=use_cfg.vocab_size,
                dry=dry,
                synthetic_fallback=dry,
                seed=seed,
            )
        train_sampler = MemmapBatchSampler(data_meta["train_path"], use_cfg.max_seq_len, seed=seed + 101)
        val_sampler = MemmapBatchSampler(data_meta["val_path"], use_cfg.max_seq_len, seed=seed + 202)

    # 2. Build model & optimizer
    raw_model = build_genesis_model(use_cfg, init_seed=seed).to(device=dev)
    decay_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = dev.type == "cuda"
    try:
        optimizer = torch.optim.AdamW(
            param_groups, lr=float(lr), betas=betas, fused=use_fused
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(
            param_groups, lr=float(lr), betas=betas
        )

    start_step = 0
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    saved_ckpts: dict[str, str] = {}

    if resume and resume_path.is_file():
        if verbose:
            print(f"[Exp16A {universe}] Resuming from {resume_path}", flush=True)
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_step = int(state.get("step", 0))
        tokens_seen = int(state.get("tokens_seen", start_step * tokens_per_step))
        history = list(state.get("history", []))
        saved_ckpts = dict(state.get("saved_ckpts", {}))

    model: nn.Module = raw_model
    compiled_ok = False
    if compile_model and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model, mode="default")
            compiled_ok = True
        except Exception as exc:
            if verbose:
                print(f"[Exp16A {universe}] torch.compile fallback ({exc})", flush=True)
            model = raw_model

    def _save_archival_ckpt(step_now: int, tokens_m: int, train_loss: float | None) -> Path:
        val_loss = _eval_lm_val_loss(
            raw_model,
            universe,
            val_sampler,
            cfg=use_cfg,
            device=dev,
            dtype=dtype,
            batch_size=min(batch_size, 16),
            n_batches=2 if dry else 8,
            seed=99991,
        )
        fname = ckpt_filename(universe, tokens_m)
        fpath = ckpt_dir / fname
        payload = {
            "universe": universe,
            "tokens_m": int(tokens_m),
            "step": int(step_now),
            "tokens_seen": int(tokens_seen),
            "train_loss": None if train_loss is None else float(train_loss),
            "val_loss": float(val_loss),
            "init_seed": int(seed),
            "config": asdict(use_cfg),
            "state_dict": _cast_state_dict(raw_model.state_dict(), torch.bfloat16),
        }
        _atomic_torch_save(payload, fpath)
        saved_ckpts[f"{tokens_m}M"] = str(fpath)
        if verbose:
            tl_str = "n/a" if train_loss is None else f"{train_loss:.4f}"
            print(
                f"[Exp16A {universe}] Saved archival ckpt {fname} "
                f"(step={step_now}, tok={tokens_seen/1e6:.2f}M, train={tl_str}, val={val_loss:.4f})",
                flush=True,
            )
        if s3_ckpt_prefix:
            s3_dst = f"{s3_ckpt_prefix.rstrip('/')}/{universe}/{fname}"
            _s3_cp(str(fpath), s3_dst)
            if verbose:
                print(f"[Exp16A {universe}] Uploaded -> {s3_dst}", flush=True)
        history.append(
            {
                "step": int(step_now),
                "tokens_m": int(tokens_m),
                "tokens_seen": int(tokens_seen),
                "train_loss": None if train_loss is None else float(train_loss),
                "val_loss": float(val_loss),
            }
        )
        return fpath

    def _save_resume_ckpt(step_now: int) -> None:
        payload = {
            "universe": universe,
            "step": int(step_now),
            "tokens_seen": int(tokens_seen),
            "config": asdict(use_cfg),
            "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "saved_ckpts": saved_ckpts,
        }
        _atomic_torch_save(payload, resume_path)

    # 3. Save step-0 (0M) checkpoint if not yet saved
    if start_step == 0 and 0 in step_to_tokens_m:
        tm0 = step_to_tokens_m[0]
        if f"{tm0}M" not in saved_ckpts or not (ckpt_dir / ckpt_filename(universe, tm0)).is_file():
            _save_archival_ckpt(0, tm0, train_loss=None)

    amp_ctx_factory = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=dtype))
        if dev.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext
    )
    use_fp16_scaler = bool(dev.type == "cuda" and dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    t_start = time.time()
    last_train_loss: float | None = None
    stopped_early = False

    model.train()
    for step in range(start_step + 1, int(total_steps) + 1):
        elapsed_min = (time.time() - t_start) / 60.0
        if elapsed_min >= float(max_minutes) - 2.0:
            if verbose:
                print(
                    f"[Exp16A {universe}] Watchdog limit reached at step {step - 1} ({elapsed_min:.1f}m); "
                    "saving latest_resume.pt and exiting cleanly.",
                    flush=True,
                )
            _save_resume_ckpt(step - 1)
            stopped_early = True
            break

        cur_lr = _lr_at_step(
            step,
            peak_lr=float(lr),
            min_lr=float(min_lr),
            warmup_steps=int(warmup_steps),
            total_steps=int(total_steps),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro in range(int(grad_accum)):
            micro_idx = (step - 1) * int(grad_accum) + micro
            if universe == "integers":
                toks = sample_universe_a_integers(
                    batch_size,
                    seq_len=use_cfg.max_seq_len + 1,
                    vocab_size=use_cfg.vocab_size,
                    rng=seed + 7919 + micro_idx * 104729,
                )
                x = toks[:, :-1].to(device=dev, non_blocking=True)
                y = toks[:, 1:].to(device=dev, non_blocking=True)
            else:
                assert train_sampler is not None
                x_cpu, y_cpu = train_sampler.sample_batch(batch_size, step_idx=micro_idx)
                x = x_cpu.to(device=dev, non_blocking=True)
                y = y_cpu.to(device=dev, non_blocking=True)

            with amp_ctx_factory():
                logits = model(x, mode="causal")
            loss = F.cross_entropy(logits.float().reshape(-1, use_cfg.vocab_size), y.reshape(-1))
            if use_fp16_scaler:
                scaler.scale(loss / float(grad_accum)).backward()
            else:
                (loss / float(grad_accum)).backward()
            accum_loss += float(loss.item()) / float(grad_accum)

        if use_fp16_scaler:
            scaler.unscale_(optimizer)
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(grad_clip))
            optimizer.step()

        tokens_seen += tokens_per_step
        last_train_loss = accum_loss

        if step in step_to_tokens_m:
            _save_archival_ckpt(step, step_to_tokens_m[step], train_loss=accum_loss)
            model.train()

        if resume_every > 0 and (step % int(resume_every) == 0):
            _save_resume_ckpt(step)

        if verbose and (step == 1 or step % 200 == 0 or step == total_steps):
            dt = max(time.time() - t_start, 1e-6)
            tps = ((step - start_step) * tokens_per_step) / dt
            print(
                f"[Exp16A {universe}] step {step}/{total_steps} "
                f"tok={tokens_seen/1e6:.2f}M loss={accum_loss:.4f} lr={cur_lr:.2e} ({tps/1e3:.1f}k tok/s)",
                flush=True,
            )

    if not stopped_early:
        _save_resume_ckpt(int(total_steps))

    summary = {
        "universe": universe,
        "config": asdict(use_cfg),
        "total_params": count_unique_params(raw_model),
        "non_embedding_params": raw_model.non_embedding_param_count(),
        "compiled": compiled_ok,
        "total_steps": int(total_steps),
        "tokens_seen": int(tokens_seen),
        "last_train_loss": last_train_loss,
        "stopped_early": stopped_early,
        "saved_ckpts": saved_ckpts,
        "history": history,
        "data_meta": data_meta,
    }
    _atomic_write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Checkpoint Loading & Genesis Evaluation Suite (4 Phases)
# ---------------------------------------------------------------------------

def ensure_checkpoint_local(
    ckpt_root: Path,
    universe: str,
    tokens_m: int,
    *,
    s3_ckpt_prefix: str | None = None,
) -> Path:
    """Locate ``{universe}_{tokens_m}M.pt`` locally or pull it from S3."""
    fname = ckpt_filename(universe, tokens_m)
    candidates = [
        ckpt_root / universe / fname,
        ckpt_root / "checkpoints" / universe / fname,
        ckpt_root / fname,
    ]
    for p in candidates:
        if p.is_file():
            return p
    if s3_ckpt_prefix:
        dst = ckpt_root / universe / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = f"{s3_ckpt_prefix.rstrip('/')}/{universe}/{fname}"
        _s3_cp(src, str(dst))
        return dst
    raise FileNotFoundError(
        f"Checkpoint {fname} not found under {ckpt_root} and no s3_ckpt_prefix provided"
    )


def load_genesis_lm(
    ckpt_path: Path | str,
    *,
    device: torch.device | str = "cpu",
) -> tuple[TinyCompilerLM, dict[str, Any]]:
    """Load an archival Genesis checkpoint back into a ``TinyCompilerLM``."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = CompilerConfig(**payload["config"])
    lm = TinyCompilerLM(cfg, init_seed=int(payload.get("init_seed", GENESIS_INIT_SEED)))
    lm.load_state_dict(payload["state_dict"], strict=True)
    lm.to(device=device).eval()
    return lm, payload


def make_genesis_attn_slice(
    lm: TinyCompilerLM,
    *,
    start: int = 0,
    end: int | None = None,
    mode: str = "pretrained",
    shuffle_seed: int = 42,
    compute_dtype: torch.dtype = torch.float32,
) -> FrozenCompilerSlice:
    """Build a 100% MLP-stripped (``zero_mlp=True``) frozen attention slice."""
    use_end = len(lm.layers) if end is None else int(end)
    return FrozenCompilerSlice(
        lm,
        start=int(start),
        end=use_end,
        mode=mode,
        shuffle_seed=int(shuffle_seed),
        compute_dtype=compute_dtype,
        bidirectional=False,
        zero_mlp=True,
    )


_EVAL_TASK_POOL_CACHE: dict[str, Any] = {}


def _make_eval_task(task_key: str, *, dry: bool, for_train: bool) -> Any:
    from studies.borrowed_geometry.experiments.exp9_compiler_robotics import _make_task as _make_base_task

    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _EVAL_TASK_POOL_CACHE:
                _EVAL_TASK_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _EVAL_TASK_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "ks_pde":
        if dry:
            return KuramotoSivashinskyPDETask(
                pool_size=16 if for_train else 0,
                pool_length=32,
                n_burnin=12,
                pool_seed=16201,
            )
        if for_train:
            if "ks_pde" not in _EVAL_TASK_POOL_CACHE:
                _EVAL_TASK_POOL_CACHE["ks_pde"] = KuramotoSivashinskyPDETask(
                    pool_size=2048,
                    pool_length=64,
                    n_burnin=120,
                    pool_seed=16201,
                )
            return _EVAL_TASK_POOL_CACHE["ks_pde"]
        return KuramotoSivashinskyPDETask(pool_size=0, n_burnin=120)
    return _make_base_task(task_key, dry=dry, for_train=for_train)


def _eval_task_loss_kind(task_key: str) -> str:
    if task_key in ("c1a", "c2", "p2", "ks_pde"):
        return "mse"
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _train_or_load_adapter(
    backbone: nn.Module,
    task_key: str,
    adapter_path: Path,
    *,
    device: torch.device,
    dry: bool,
    resume: bool,
    pre_readout_rmsnorm: bool = False,
    calib_rms: float | None = None,
    seed: int = 16042,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    train_task = _make_eval_task(task_key, dry=dry, for_train=True)
    eval_task = _make_eval_task(task_key, dry=dry, for_train=False)
    loss_kind = _eval_task_loss_kind(task_key)
    stats_matcher = ScalarRMSMatcher(float(calib_rms)) if calib_rms is not None else None

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=train_task.input_dim,
        output_dim=train_task.output_dim,
        stats_matcher=stats_matcher,
        init_seed=int(seed),
        loss_kind=loss_kind,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
    ).to(device)

    eval_lengths = (16, 32) if dry else (16, 32, 64)
    eval_samples = 16 if dry else 256
    eval_bs = 8 if dry else 32

    if resume and adapter_path.is_file():
        ck = torch.load(adapter_path, map_location="cpu", weights_only=False)
        trainable_sd = ck["trainable_state_dict"]
        model.load_state_dict(trainable_sd, strict=False)
        metrics = ck.get("metrics")
        if metrics is None:
            metrics = evaluate_lengths(
                model,
                eval_task,
                lengths=eval_lengths,
                batch_size=eval_bs,
                samples_per_length=eval_samples,
                device=device,
            )
        return model.eval(), metrics

    train_cfg = TrainConfig(
        seed=int(seed),
        total_steps=6 if dry else 1200,
        batch_size=8 if dry else 32,
        lr=1e-2 if task_key in ("c1a", "c2") else 3e-3,
        warmup_steps=2 if dry else 60,
        weight_decay=1e-4,
        train_min_len=16,
        train_max_len=16,
        eval_lengths=eval_lengths,
        eval_every=6 if dry else 1200,
        eval_samples_per_length=eval_samples,
        eval_batch_size=eval_bs,
        log_every=6 if dry else 400,
        loss_kind=loss_kind,
    )
    res = train_transfer(model, train_task, train_cfg, device=device, verbose=False, eval_task=eval_task)
    metrics = res.get("final_eval", res)
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_sd = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if any(k == n for n, p in model.named_parameters() if p.requires_grad)
    }
    _atomic_torch_save(
        {
            "trainable_state_dict": trainable_sd,
            "metrics": _strip_tensors(metrics),
        },
        adapter_path,
    )
    return model.eval(), metrics


def _make_feynman_v2_eval(compute_dtype: torch.dtype, dry: bool, device: torch.device) -> FeynmanV2Operator:
    if dry:
        op = build_feynman_v2_operator(
            d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=compute_dtype, seed=42
        )
    else:
        op = build_feynman_v2_operator(
            d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=compute_dtype, seed=42
        )
    return op.to(device).eval()


def _load_qwen3_30b_eval(compute_dtype: torch.dtype, dry: bool, device: torch.device) -> nn.Module:
    if dry:
        cfg = CompilerConfig(
            n_layers=4,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=64,
            max_seq_len=64,
        )
        lm = TinyCompilerLM(cfg, init_seed=16301)
        return make_genesis_attn_slice(lm, compute_dtype=compute_dtype).to(device).eval()

    return FrozenHFSlice.from_pretrained_selective(
        "Qwen/Qwen3-30B-A3B",
        start=16,
        end=23,
        compute_dtype=compute_dtype,
        mode="pretrained",
        grad_checkpointing=False,
        device=device,
        zero_mlp=True,
    )


def evaluate_genesis_suite(
    ckpt_dir: Path | str,
    out_dir: Path | str,
    *,
    phases: Sequence[str] = ALL_EVAL_PHASES,
    universes: Sequence[str] = UNIVERSES,
    ckpt_tokens_m: Sequence[int] = GENESIS_CKPT_TOKENS_M,
    s3_ckpt_prefix: str | None = None,
    device: torch.device | str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    dry: bool = False,
    resume: bool = True,
    max_minutes: float = 360.0,
    verbose: bool = True,
    target_train_tokens: int | None = None,
) -> dict[str, Any]:
    """Run all 4 Genesis Evaluation Suite phases (``transfer``, ``order_params``,
    ``procrustes_traj``, ``pentagram``) on 100% MLP-stripped (``zero_mlp=True``) slices.
    """
    dev = torch.device(device)
    ckpt_root = Path(ckpt_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_root / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    n_perm = 2 if dry else 10
    cal_len = 16
    test_len = 32 if dry else 64
    n_cal = 16 if dry else 256
    n_test = 16 if dry else 256
    eval_bs = 8 if dry else 32

    def _check_time(label: str) -> None:
        if (time.time() - t_start) / 60.0 >= float(max_minutes) - 2.0:
            raise TimeoutError(f"Watchdog expired during {label}")

    final_m = int(ckpt_tokens_m[-1])
    first_m = int(ckpt_tokens_m[0])

    results: dict[str, Any] = {
        "universes": list(universes),
        "ckpt_tokens_m": [int(m) for m in ckpt_tokens_m],
        "phases_requested": list(phases),
        "dry": bool(dry),
    }

    # ------------------------------------------------------------------
    # Phase 1: transfer
    # ------------------------------------------------------------------
    if "transfer" in phases:
        p1_path = out_root / "phase_transfer.json"
        p1_data: dict[str, Any] = {}
        if resume and _is_valid_json(p1_path):
            with open(p1_path, "r", encoding="utf-8") as fh:
                p1_data = json.load(fh)
        p1_data.setdefault("full_attn_only", {})
        p1_data.setdefault("row_shuffle_nulls", {})
        p1_data.setdefault("l2_9_final", {})

        for u in universes:
            p1_data["full_attn_only"].setdefault(u, {})
            for tm in ckpt_tokens_m:
                tm_key = f"{int(tm)}M"
                p1_data["full_attn_only"][u].setdefault(tm_key, {})
                need_full = any(tk not in p1_data["full_attn_only"][u][tm_key] for tk in TRANSFER_TASKS)
                need_shuf = (int(tm) in (first_m, final_m)) and any(
                    tk not in p1_data["row_shuffle_nulls"].get(u, {}).get(tm_key, {})
                    for tk in TRANSFER_TASKS
                )
                need_l29 = (int(tm) == final_m) and any(
                    tk not in p1_data["l2_9_final"].get(u, {})
                    for tk in TRANSFER_TASKS
                )
                if not (need_full or need_shuf or need_l29):
                    continue

                _check_time(f"transfer:{u}:{tm_key}")
                ck_path = ensure_checkpoint_local(ckpt_root, u, int(tm), s3_ckpt_prefix=s3_ckpt_prefix)
                lm, _ = load_genesis_lm(ck_path, device="cpu")

                if need_full:
                    sl = make_genesis_attn_slice(lm, compute_dtype=compute_dtype).to(dev).eval()
                    for tk in TRANSFER_TASKS:
                        if tk in p1_data["full_attn_only"][u][tm_key]:
                            continue
                        ap = adapter_dir / f"{u}_{tm_key}_full_{tk}.pt"
                        _, m = _train_or_load_adapter(sl, tk, ap, device=dev, dry=dry, resume=resume)
                        p1_data["full_attn_only"][u][tm_key][tk] = _strip_tensors(m)
                    del sl

                if need_shuf:
                    p1_data["row_shuffle_nulls"].setdefault(u, {}).setdefault(tm_key, {})
                    sl_sh = make_genesis_attn_slice(
                        lm, mode="row_shuffle", shuffle_seed=42, compute_dtype=compute_dtype
                    ).to(dev).eval()
                    for tk in TRANSFER_TASKS:
                        if tk in p1_data["row_shuffle_nulls"][u][tm_key]:
                            continue
                        ap = adapter_dir / f"{u}_{tm_key}_rowshuf_{tk}.pt"
                        _, m = _train_or_load_adapter(sl_sh, tk, ap, device=dev, dry=dry, resume=resume)
                        p1_data["row_shuffle_nulls"][u][tm_key][tk] = _strip_tensors(m)
                    del sl_sh

                if need_l29 and len(lm.layers) >= 10:
                    p1_data["l2_9_final"].setdefault(u, {})
                    sl_mid = make_genesis_attn_slice(
                        lm, start=2, end=10, compute_dtype=compute_dtype
                    ).to(dev).eval()
                    for tk in TRANSFER_TASKS:
                        if tk in p1_data["l2_9_final"][u]:
                            continue
                        ap = adapter_dir / f"{u}_{tm_key}_l2_9_{tk}.pt"
                        _, m = _train_or_load_adapter(sl_mid, tk, ap, device=dev, dry=dry, resume=resume)
                        p1_data["l2_9_final"][u][tk] = _strip_tensors(m)
                    del sl_mid

                del lm
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                _atomic_write_json(p1_path, p1_data)

        results["transfer"] = p1_data

    # ------------------------------------------------------------------
    # Phase 2: order_params (Schur isotropy, Chen S^(3), Top-2 Knockout z)
    # ------------------------------------------------------------------
    if "order_params" in phases:
        p2_path = out_root / "phase_order_params.json"
        p2_data: dict[str, Any] = {}
        if resume and _is_valid_json(p2_path):
            with open(p2_path, "r", encoding="utf-8") as fh:
                p2_data = json.load(fh)

        for u in universes:
            p2_data.setdefault(u, {})
            for tm in ckpt_tokens_m:
                tm_key = f"{int(tm)}M"
                if tm_key in p2_data[u] and all(
                    k in p2_data[u][tm_key] for k in ("schur_isotropy", "path_sig", "head_knockout")
                ):
                    continue

                _check_time(f"order_params:{u}:{tm_key}")
                ck_path = ensure_checkpoint_local(ckpt_root, u, int(tm), s3_ckpt_prefix=s3_ckpt_prefix)
                lm, _ = load_genesis_lm(ck_path, device=dev)
                sl = make_genesis_attn_slice(lm, compute_dtype=compute_dtype).to(dev).eval()
                split_full = max(1, sl.n_layers // 2)

                # 2a. Schur S_V -> O(d) isotropy
                schur = compute_head_isotropy_metrics(sl)
                schur_summary = _strip_tensors(schur["summary"])

                # 2b. Per-head induction scores
                max_p = min(47, (lm.cfg.max_seq_len // 2) - 1, lm.cfg.vocab_size - 2)
                rep_lens = (7, 11) if dry or max_p < 47 else (17, 31, 47)
                head_scores_all = probe_per_head_circuit_scores(
                    lm,
                    device=dev,
                    batch_size=4 if dry else 16,
                    repeat_lens=rep_lens,
                    mode="causal",
                )
                ind_scores = head_scores_all["induction"]

                path_sig_res: dict[str, Any] = {}
                knockout_res: dict[str, Any] = {}
                for tk in ORDER_PARAM_TASKS:
                    ap = adapter_dir / f"{u}_{tm_key}_full_{tk}.pt"
                    t_model, _ = _train_or_load_adapter(sl, tk, ap, device=dev, dry=dry, resume=resume)
                    eval_task = _make_eval_task(tk, dry=dry, for_train=False)

                    # Chen Path Signature S^(3)
                    ps = stitch_path_signature_to_slice(
                        t_model,
                        eval_task,
                        split_layer=split_full,
                        cal_length=cal_len,
                        test_length=test_len,
                        n_cal=n_cal,
                        n_test=n_test,
                        batch_size=eval_bs,
                        device=dev,
                        level=3,
                    )
                    path_sig_res[tk] = _strip_tensors(ps)

                    # Top-2 Induction-Head Causal Knockout z-score
                    ko_batches = [
                        eval_task.sample(
                            batch_size=eval_bs,
                            length=test_len,
                            seed=derive_seed(f"exp16a_ko::{tk}::{bi}"),
                        )
                        for bi in range(2 if dry else 6)
                    ]
                    ko = run_causal_head_knockout_on_task(
                        t_model,
                        ko_batches,
                        head_scores=ind_scores,
                        top_ks=(2,),
                        n_random_draws=3 if dry else 5,
                        seed=16142,
                    )
                    knockout_res[tk] = _strip_tensors(ko)

                p2_data[u][tm_key] = {
                    "schur_isotropy": schur_summary,
                    "max_induction_score": float(max(max(r) for r in ind_scores)),
                    "path_sig": path_sig_res,
                    "head_knockout": knockout_res,
                }
                del sl, lm
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                _atomic_write_json(p2_path, p2_data)

        results["order_params"] = p2_data

    # ------------------------------------------------------------------
    # Phase 3: procrustes_traj (across all 9 checkpoints on {c1a, p2})
    # ------------------------------------------------------------------
    if "procrustes_traj" in phases:
        p3_path = out_root / "phase_procrustes_traj.json"
        p3_data: dict[str, Any] = {}
        if resume and _is_valid_json(p3_path):
            with open(p3_path, "r", encoding="utf-8") as fh:
                p3_data = json.load(fh)

        feynman_op = _make_feynman_v2_eval(compute_dtype, dry=dry, device=dev)
        feynman_split = max(1, len(feynman_op.layers) // 2)
        feynman_models: dict[str, LinearTransferModel] = {}
        for tk in PROCRUSTES_TRAJ_TASKS:
            ap = adapter_dir / f"feynman_v2_{tk}.pt"
            feynman_models[tk], _ = _train_or_load_adapter(
                feynman_op, tk, ap, device=dev, dry=dry, resume=resume
            )

        pair_specs: list[tuple[str, str]] = [
            ("integers", "proteins"),
            ("integers", "english"),
            ("proteins", "english"),
            ("integers", "feynman_v2"),
            ("proteins", "feynman_v2"),
            ("english", "feynman_v2"),
        ]

        for tm in ckpt_tokens_m:
            tm_key = f"{int(tm)}M"
            p3_data.setdefault(tm_key, {})

            # Check if all pairs for this checkpoint are already done
            all_done = True
            for a, b in pair_specs:
                if a != "feynman_v2" and a not in universes:
                    continue
                if b != "feynman_v2" and b not in universes:
                    continue
                pkey = f"{a}_vs_{b}"
                if pkey not in p3_data[tm_key] or any(
                    tk not in p3_data[tm_key][pkey] for tk in PROCRUSTES_TRAJ_TASKS
                ):
                    all_done = False
                    break
            if all_done:
                continue

            _check_time(f"procrustes_traj:{tm_key}")
            # Load the 3 universe slices & adapters for this checkpoint
            u_models: dict[str, dict[str, LinearTransferModel]] = {}
            u_splits: dict[str, int] = {}
            for u in universes:
                ck_path = ensure_checkpoint_local(ckpt_root, u, int(tm), s3_ckpt_prefix=s3_ckpt_prefix)
                lm, _ = load_genesis_lm(ck_path, device="cpu")
                sl = make_genesis_attn_slice(lm, compute_dtype=compute_dtype).to(dev).eval()
                u_splits[u] = max(1, sl.n_layers // 2)
                u_models[u] = {}
                for tk in PROCRUSTES_TRAJ_TASKS:
                    ap = adapter_dir / f"{u}_{tm_key}_full_{tk}.pt"
                    u_models[u][tk], _ = _train_or_load_adapter(
                        sl, tk, ap, device=dev, dry=dry, resume=resume
                    )
                del lm

            for a, b in pair_specs:
                if a != "feynman_v2" and a not in universes:
                    continue
                if b != "feynman_v2" and b not in universes:
                    continue
                pkey = f"{a}_vs_{b}"
                p3_data[tm_key].setdefault(pkey, {})
                for tk in PROCRUSTES_TRAJ_TASKS:
                    if tk in p3_data[tm_key][pkey]:
                        continue
                    ma = feynman_models[tk] if a == "feynman_v2" else u_models[a][tk]
                    mb = feynman_models[tk] if b == "feynman_v2" else u_models[b][tk]
                    sa = feynman_split if a == "feynman_v2" else u_splits[a]
                    sb = feynman_split if b == "feynman_v2" else u_splits[b]
                    eval_task = _make_eval_task(tk, dry=dry, for_train=False)
                    st = evaluate_procrustes_vs_ridge_stitch(
                        ma,
                        mb,
                        eval_task,
                        split_a=sa,
                        split_b=sb,
                        cal_length=cal_len,
                        test_length=test_len,
                        n_cal=n_cal,
                        n_test=n_test,
                        n_perm=n_perm,
                        batch_size=eval_bs,
                        device=dev,
                    )
                    p3_data[tm_key][pkey][tk] = _strip_tensors(st)
                _atomic_write_json(p3_path, p3_data)

            del u_models
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        del feynman_models, feynman_op
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        results["procrustes_traj"] = p3_data

    # ------------------------------------------------------------------
    # Phase 4: pentagram (5-Node Pentagram at 1000M on {c1a, c2, p2})
    # ------------------------------------------------------------------
    if "pentagram" in phases:
        p4_path = out_root / "phase_pentagram.json"
        p4_data: dict[str, Any] = {}
        if resume and _is_valid_json(p4_path):
            with open(p4_path, "r", encoding="utf-8") as fh:
                p4_data = json.load(fh)

        tm_key = f"{final_m}M"
        nodes: list[str] = list(universes) + ["feynman_v2", "qwen3_30b"]
        all_pairs = list(itertools.combinations(nodes, 2))

        need_any = any(
            (f"{a}_vs_{b}" not in p4_data)
            or any(tk not in p4_data[f"{a}_vs_{b}"] for tk in PENTAGRAM_TASKS)
            for a, b in all_pairs
        )
        if need_any:
            _check_time("pentagram")
            node_models: dict[str, dict[str, LinearTransferModel]] = {}
            node_splits: dict[str, int] = {}

            for u in universes:
                ck_path = ensure_checkpoint_local(ckpt_root, u, final_m, s3_ckpt_prefix=s3_ckpt_prefix)
                lm, _ = load_genesis_lm(ck_path, device="cpu")
                sl = make_genesis_attn_slice(lm, compute_dtype=compute_dtype).to(dev).eval()
                node_splits[u] = max(1, sl.n_layers // 2)
                node_models[u] = {}
                for tk in PENTAGRAM_TASKS:
                    ap = adapter_dir / f"{u}_{tm_key}_full_{tk}.pt"
                    node_models[u][tk], _ = _train_or_load_adapter(
                        sl, tk, ap, device=dev, dry=dry, resume=resume
                    )
                del lm

            feynman_op = _make_feynman_v2_eval(compute_dtype, dry=dry, device=dev)
            node_splits["feynman_v2"] = max(1, len(feynman_op.layers) // 2)
            node_models["feynman_v2"] = {}
            for tk in PENTAGRAM_TASKS:
                ap = adapter_dir / f"feynman_v2_{tk}.pt"
                node_models["feynman_v2"][tk], _ = _train_or_load_adapter(
                    feynman_op, tk, ap, device=dev, dry=dry, resume=resume
                )

            qwen_sl = _load_qwen3_30b_eval(compute_dtype, dry=dry, device=dev)
            node_splits["qwen3_30b"] = 4 if len(qwen_sl.layers) >= 8 else max(1, len(qwen_sl.layers) // 2)
            node_models["qwen3_30b"] = {}
            for tk in PENTAGRAM_TASKS:
                ap = adapter_dir / f"qwen3_30b_{tk}.pt"
                node_models["qwen3_30b"][tk], _ = _train_or_load_adapter(
                    qwen_sl,
                    tk,
                    ap,
                    device=dev,
                    dry=dry,
                    resume=resume,
                    pre_readout_rmsnorm=(not dry),
                    calib_rms=(1.0 if not dry else None),
                )

            for a, b in all_pairs:
                pkey = f"{a}_vs_{b}"
                p4_data.setdefault(pkey, {})
                for tk in PENTAGRAM_TASKS:
                    if tk in p4_data[pkey]:
                        continue
                    eval_task = _make_eval_task(tk, dry=dry, for_train=False)
                    st = evaluate_procrustes_vs_ridge_stitch(
                        node_models[a][tk],
                        node_models[b][tk],
                        eval_task,
                        split_a=node_splits[a],
                        split_b=node_splits[b],
                        cal_length=cal_len,
                        test_length=test_len,
                        n_cal=n_cal,
                        n_test=n_test,
                        n_perm=n_perm,
                        batch_size=eval_bs,
                        device=dev,
                    )
                    p4_data[pkey][tk] = _strip_tensors(st)
                _atomic_write_json(p4_path, p4_data)

            del node_models, feynman_op, qwen_sl
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        results["pentagram"] = p4_data

    summary_path = out_root / "exp16a_genesis_summary.json"
    _atomic_write_json(summary_path, _strip_tensors(results))
    if verbose:
        print(f"[Exp16A Eval] Completed phases {list(phases)} -> {summary_path}", flush=True)
    return results
