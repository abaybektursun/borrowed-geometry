"""Deterministic, tokenizer-invariant corpus loader and sample serializer for SCALEREGIME.

Covers Instrument I1 (Dynamic Magnitude Masking & BPR) and Instrument I4 (Effective Rank):
- Loads raw UTF-8 document chunks from ``Salesforce/wikitext`` (``wikitext-2-raw-v1``):
  ``validation`` split for ``calib`` and ``test`` split for ``confirm`` (strictly disjoint).
- Guarantees identical raw UTF-8 strings across all model families (Qwen3, Gemma 4, OLMoE)
  via SHA-256 content manifests.
- Computes exact ``n_scored_tokens`` (excluding position 0 / BOS) and exact ``n_utf8_bytes``
  of the scored text span so both nats/token and bits/UTF-8 byte (``bpb``) are exact.
- Extracts real per-arm token samples (low-loss/correct and high-loss/wrong) and serializes
  strictly with ``json.dumps(..., ensure_ascii=True, allow_nan=False) + "\\n"`` so Unicode
  line separators (U+2028/U+2029) can never corrupt JSONL files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_EXT_CONFIG = "wikitext-103-raw-v1"
WIKITEXT_PINNED_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"

SPLIT_TO_HF = {
    "calib": "validation",
    "confirm": "test",
}

DEFAULT_CHAR_LEN = 1100
DEFAULT_MIN_CHARS = 800
_ARTICLE_HEADER_RE = re.compile(r"^\s*=\s+[^=].*?[^=]\s+=\s*$")


def deterministic_seed(tag: str) -> int:
    """Derive a collision-resistant 32-bit unsigned seed from a tag via SHA-256."""
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def compute_text_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of a single UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_manifest_sha256(windows: Sequence[str]) -> str:
    """Compute deterministic SHA-256 hex digest of an ordered sequence of raw UTF-8 windows."""
    canonical = json.dumps(list(windows), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_bpb(total_nll_nats: float, total_utf8_bytes: int) -> float:
    """Convert total cross-entropy NLL (in nats) and scored UTF-8 bytes into bits per byte."""
    if total_utf8_bytes <= 0:
        raise ValueError(f"total_utf8_bytes must be positive, got {total_utf8_bytes}")
    nll = float(total_nll_nats)
    if not math.isfinite(nll):
        raise ValueError(f"total_nll_nats must be finite, got {total_nll_nats}")
    return nll / (float(total_utf8_bytes) * math.log(2.0))


def parse_wikitext_documents(lines: Sequence[str]) -> List[Dict[str, str]]:
    """Group raw wikitext lines into article-level documents preserving raw UTF-8 text."""
    documents: List[Dict[str, str]] = []
    current_title = "__preamble__"
    current_lines: List[str] = []

    for raw_line in lines:
        line = str(raw_line)
        if _ARTICLE_HEADER_RE.match(line):
            text = "".join(current_lines).strip()
            if text:
                documents.append({"title": current_title, "text": text})
            current_title = line.strip()
            current_lines = [line]
        else:
            if line.strip():
                current_lines.append(line)

    tail = "".join(current_lines).strip()
    if tail:
        documents.append({"title": current_title, "text": tail})
    return documents


def chunk_documents_fixed_chars(
    documents: Sequence[Dict[str, str]],
    char_len: int = DEFAULT_CHAR_LEN,
    min_chars: int = DEFAULT_MIN_CHARS,
    boundary_slack: int = 50,
    seed_tag: str = "wikitext2:chunks:v1",
) -> List[Dict[str, Any]]:
    """Slice documents into non-overlapping raw UTF-8 chunks of ~``char_len`` characters.

    Each chunk stays strictly inside a single document so document boundaries are never
    crossed and splits remain document-disjoint. Chunk ends snap cleanly to nearby
    whitespace within ``[char_len - boundary_slack, char_len + boundary_slack]`` when
    possible so words are not sliced mid-token.
    """
    if char_len < 100:
        raise ValueError(f"char_len must be >= 100, got {char_len}")
    if min_chars <= 0 or min_chars > char_len:
        raise ValueError(f"min_chars must be in (0, char_len], got {min_chars} vs {char_len}")

    doc_list = list(documents)
    rng = random.Random(deterministic_seed(seed_tag))
    rng.shuffle(doc_list)

    chunks: List[Dict[str, Any]] = []
    for doc_idx, doc in enumerate(doc_list):
        text = doc["text"]
        title = doc.get("title", f"doc_{doc_idx}")
        n = len(text)
        pos = 0
        chunk_in_doc = 0
        while pos < n:
            while pos < n and text[pos].isspace():
                pos += 1
            if n - pos < min_chars:
                break
            target_end = min(pos + char_len, n)
            if target_end < n:
                lo = max(pos + min_chars, target_end - boundary_slack)
                hi = min(n, target_end + boundary_slack)
                # Prefer a whitespace boundary closest to target_end.
                best_end: Optional[int] = None
                best_dist = boundary_slack + 1
                for idx in range(lo, hi):
                    if text[idx].isspace():
                        dist = abs(idx - target_end)
                        if dist < best_dist:
                            best_dist = dist
                            best_end = idx
                end = best_end if best_end is not None else target_end
            else:
                end = target_end

            snippet = text[pos:end].strip()
            if len(snippet) >= min_chars:
                chunks.append(
                    {
                        "text": snippet,
                        "doc_title": title,
                        "chunk_in_doc": chunk_in_doc,
                        "char_len": len(snippet),
                        "utf8_bytes": len(snippet.encode("utf-8")),
                        "sha256": compute_text_sha256(snippet),
                    }
                )
                chunk_in_doc += 1
            pos = end
    return chunks


def _load_hf_wikitext_lines(config: str, hf_split: str) -> List[str]:
    """Load raw lines from Salesforce/wikitext on HF. Fails loudly if unavailable."""
    from datasets import load_dataset  # local import keeps module lightweight

    ds = load_dataset(WIKITEXT_REPO, config, split=hf_split)
    if "text" not in ds.column_names:
        raise ValueError(f"Expected 'text' column in {WIKITEXT_REPO}/{config}/{hf_split}, got {ds.column_names}")
    return [row for row in ds["text"]]


def _tokenize_window_exact(
    text: str,
    tokenizer: Any,
    seq_len: int,
) -> Dict[str, Any]:
    """Tokenize one raw UTF-8 chunk and compute exact scored tokens and scored UTF-8 bytes."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")

    bos_id = getattr(tokenizer, "bos_token_id", None)
    add_bos = bos_id is not None

    # Attempt offset_mapping for exact character-to-byte alignment on fast HF tokenizers.
    content_ids: List[int]
    offsets: Optional[List[Tuple[int, int]]] = None
    is_fast = bool(getattr(tokenizer, "is_fast", False))
    if is_fast and callable(tokenizer):
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        content_ids = [int(t) for t in encoded["input_ids"]]
        raw_offsets = encoded.get("offset_mapping")
        if raw_offsets is not None and len(raw_offsets) == len(content_ids):
            offsets = [(int(a), int(b)) for a, b in raw_offsets]
    else:
        content_ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]

    if add_bos:
        max_content = seq_len - 1
        trimmed_content = content_ids[:max_content]
        if len(trimmed_content) < 1:
            raise ValueError(f"Window tokenized to 0 content tokens (text prefix={text[:60]!r})")
        input_ids = [int(bos_id)] + trimmed_content
        scored_ids = trimmed_content
        scored_offset_start = 0
        scored_offset_end = len(trimmed_content) - 1
    else:
        trimmed_content = content_ids[:seq_len]
        if len(trimmed_content) < 2:
            raise ValueError(
                f"Window without BOS tokenized to <2 tokens ({len(trimmed_content)}); cannot score next-token NLL."
            )
        input_ids = trimmed_content
        scored_ids = trimmed_content[1:]
        scored_offset_start = 1
        scored_offset_end = len(trimmed_content) - 1

    if offsets is not None and len(offsets) > scored_offset_end:
        start_char = offsets[scored_offset_start][0]
        end_char = offsets[scored_offset_end][1]
        scored_text = text[start_char:end_char]
    else:
        scored_text = tokenizer.decode(
            scored_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    n_scored_tokens = len(scored_ids)
    n_utf8_bytes = len(scored_text.encode("utf-8"))
    if n_utf8_bytes <= 0:
        raise ValueError(
            f"Scored span has 0 UTF-8 bytes (n_scored_tokens={n_scored_tokens}, text prefix={text[:60]!r})"
        )

    return {
        "input_ids": input_ids,
        "has_bos": add_bos,
        "n_tokens": len(input_ids),
        "n_scored_tokens": n_scored_tokens,
        "n_utf8_bytes": n_utf8_bytes,
        "scored_text": scored_text,
    }


def _load_windows_from_manifest(
    manifest_path: Path,
    split: str,
    n_windows: int,
) -> Tuple[List[Dict[str, Any]], str]:
    """Load raw UTF-8 windows from a frozen JSON manifest and verify its SHA-256."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = data.get("splits", {})
    if split not in splits:
        raise KeyError(f"Split {split!r} not found in manifest {manifest_path}; available={list(splits.keys())}")
    entry = splits[split]
    items = entry["windows"]
    expected_sha = entry["manifest_sha256"]
    actual_sha = compute_manifest_sha256([w["text"] for w in items])
    if actual_sha != expected_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch in {manifest_path} split={split!r}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    if n_windows > len(items):
        raise ValueError(
            f"Requested n_windows={n_windows} exceeds manifest split={split!r} size={len(items)}"
        )
    selected = items[:n_windows]
    selected_sha = compute_manifest_sha256([w["text"] for w in selected])
    return selected, selected_sha


def load_lm_windows(
    split: str = "calib",
    n_windows: int = 64,
    seq_len: int = 256,
    tokenizer: Any = None,
    source: str = "wikitext2",
    char_len: int = DEFAULT_CHAR_LEN,
    min_chars: int = DEFAULT_MIN_CHARS,
    manifest_path: Optional[Union[str, Path]] = None,
    save_manifest: bool = False,
    allow_extension: bool = False,
    raw_lines: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load deterministic, tokenizer-invariant LM evaluation windows for I1/I4.

    Parameters
    ----------
    split:
        ``"calib"`` (wikitext-2-raw-v1 ``validation``) or ``"confirm"`` (``test``).
    n_windows:
        Number of non-overlapping raw UTF-8 chunks to return (64 for calib, 128 for confirm).
    seq_len:
        Maximum token length per window when ``tokenizer`` is provided.
    tokenizer:
        Optional HuggingFace-compatible tokenizer. If ``None``, returns raw UTF-8 chunks
        and manifest metadata without tokenization.
    source:
        ``"wikitext2"`` (default, real HF dataset) or ``"inmemory"`` (explicitly requires
        ``raw_lines``; intended solely for unit tests, never used as a fallback).
    char_len:
        Target fixed character length per raw UTF-8 chunk (~1,100 chars).
    min_chars:
        Minimum character length for an accepted chunk.
    manifest_path:
        If provided and existing (and ``save_manifest=False``), loads and verifies raw UTF-8
        windows directly from this manifest file.
    save_manifest:
        If ``True`` and ``manifest_path`` is provided, writes/updates the manifest JSON.
    allow_extension:
        If ``True`` and ``n_windows`` exceeds the number of chunks in ``wikitext-2-raw-v1``,
        appends disjoint chunks from ``wikitext-103-raw-v1`` (deduplicated by title & SHA-256).
    raw_lines:
        Raw wikitext-formatted lines, ONLY permitted when ``source == "inmemory"``.
    """
    if split not in SPLIT_TO_HF:
        raise ValueError(f"split must be one of {sorted(SPLIT_TO_HF.keys())}, got {split!r}")
    if n_windows <= 0:
        raise ValueError(f"n_windows must be positive, got {n_windows}")

    mpath = Path(manifest_path) if manifest_path is not None else None
    used_manifest = False

    if mpath is not None and mpath.exists() and not save_manifest:
        selected_chunks, manifest_sha256 = _load_windows_from_manifest(mpath, split, n_windows)
        used_manifest = True
    else:
        if source == "inmemory":
            if raw_lines is None:
                raise ValueError("source='inmemory' requires explicit raw_lines")
            lines = list(raw_lines)
        elif source == "wikitext2":
            if raw_lines is not None:
                raise ValueError("raw_lines is only allowed when source='inmemory'")
            lines = _load_hf_wikitext_lines(WIKITEXT_CONFIG, SPLIT_TO_HF[split])
        else:
            raise ValueError(f"Unsupported source={source!r}; expected 'wikitext2' or 'inmemory'")

        docs = parse_wikitext_documents(lines)
        chunks = chunk_documents_fixed_chars(
            docs,
            char_len=char_len,
            min_chars=min_chars,
            seed_tag=f"scaleregime:{source}:{split}:char{char_len}:v1",
        )

        if len(chunks) < n_windows:
            if allow_extension and source == "wikitext2":
                seen_titles = {d["title"] for d in docs}
                seen_hashes = {c["sha256"] for c in chunks}
                ext_lines = _load_hf_wikitext_lines(WIKITEXT_EXT_CONFIG, SPLIT_TO_HF[split])
                ext_docs = [d for d in parse_wikitext_documents(ext_lines) if d["title"] not in seen_titles]
                ext_chunks = chunk_documents_fixed_chars(
                    ext_docs,
                    char_len=char_len,
                    min_chars=min_chars,
                    seed_tag=f"scaleregime:{WIKITEXT_EXT_CONFIG}:{split}:char{char_len}:v1",
                )
                for c in ext_chunks:
                    if c["sha256"] not in seen_hashes:
                        c["source_config"] = WIKITEXT_EXT_CONFIG
                        chunks.append(c)
                        seen_hashes.add(c["sha256"])
                        if len(chunks) >= n_windows:
                            break
            if len(chunks) < n_windows:
                raise ValueError(
                    f"Insufficient chunks for split={split!r} (source={source!r}): "
                    f"requested {n_windows}, produced {len(chunks)}"
                )

        selected_chunks = []
        for idx, ch in enumerate(chunks[:n_windows]):
            rec = dict(ch)
            rec["window_id"] = idx
            rec.setdefault("source_config", WIKITEXT_CONFIG if source == "wikitext2" else source)
            selected_chunks.append(rec)

        manifest_sha256 = compute_manifest_sha256([c["text"] for c in selected_chunks])

        if save_manifest:
            if mpath is None:
                raise ValueError("save_manifest=True requires manifest_path")
            _upsert_manifest_split(
                mpath=mpath,
                split=split,
                source=source,
                char_len=char_len,
                min_chars=min_chars,
                windows=selected_chunks,
                manifest_sha256=manifest_sha256,
            )

    windows_out: List[Dict[str, Any]] = []
    total_scored_tokens = 0
    total_utf8_bytes = 0

    for idx, ch in enumerate(selected_chunks):
        rec: Dict[str, Any] = {
            "window_id": int(ch.get("window_id", idx)),
            "raw_text": ch["text"],
            "doc_title": ch.get("doc_title", ""),
            "char_len": len(ch["text"]),
            "raw_utf8_bytes": len(ch["text"].encode("utf-8")),
            "raw_sha256": ch.get("sha256", compute_text_sha256(ch["text"])),
        }
        if tokenizer is not None:
            tok_info = _tokenize_window_exact(ch["text"], tokenizer=tokenizer, seq_len=seq_len)
            rec.update(tok_info)
            total_scored_tokens += tok_info["n_scored_tokens"]
            total_utf8_bytes += tok_info["n_utf8_bytes"]
        windows_out.append(rec)

    result: Dict[str, Any] = {
        "split": split,
        "hf_split": SPLIT_TO_HF[split],
        "source": source,
        "repo": WIKITEXT_REPO if source == "wikitext2" else source,
        "config": WIKITEXT_CONFIG if source == "wikitext2" else source,
        "n_windows": len(windows_out),
        "seq_len": int(seq_len),
        "char_len": int(char_len),
        "manifest_sha256": manifest_sha256,
        "loaded_from_manifest": used_manifest,
        "windows": windows_out,
    }
    if tokenizer is not None:
        result["total_scored_tokens"] = total_scored_tokens
        result["total_utf8_bytes"] = total_utf8_bytes
        result["mean_bytes_per_token"] = total_utf8_bytes / float(total_scored_tokens)
    return result


def _upsert_manifest_split(
    mpath: Path,
    split: str,
    source: str,
    char_len: int,
    min_chars: int,
    windows: List[Dict[str, Any]],
    manifest_sha256: str,
) -> None:
    mpath.parent.mkdir(parents=True, exist_ok=True)
    if mpath.exists():
        payload = json.loads(mpath.read_text(encoding="utf-8"))
    else:
        payload = {
            "version": "lm_windows_v1",
            "repo": WIKITEXT_REPO,
            "config": WIKITEXT_CONFIG,
            "pinned_sha": WIKITEXT_PINNED_SHA,
            "splits": {},
        }
    payload["splits"][split] = {
        "hf_split": SPLIT_TO_HF[split],
        "source": source,
        "n_windows": len(windows),
        "char_len": char_len,
        "min_chars": min_chars,
        "manifest_sha256": manifest_sha256,
        "windows": windows,
    }
    mpath.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Real sample extraction & strict JSONL serialization (G_SAMPLES)
# ---------------------------------------------------------------------------

def _to_numpy_fp32(arr: Any) -> np.ndarray:
    """Convert numpy array or torch.Tensor to contiguous float32 numpy array."""
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return arr.detach().to(dtype=arr.dtype).cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(arr, dtype=np.float32)


def _to_numpy_int64(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return arr.detach().cpu().numpy().astype(np.int64, copy=False)
    return np.asarray(arr, dtype=np.int64)


def _decode_single_token(tokenizer: Any, token_id: int) -> str:
    if hasattr(tokenizer, "decode"):
        return str(tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False))
    if callable(tokenizer):
        return str(tokenizer([int(token_id)]))
    raise TypeError("tokenizer must provide .decode(ids) or be callable")


def _decode_prefix(tokenizer: Any, token_ids: Sequence[int]) -> str:
    ids = [int(t) for t in token_ids]
    if hasattr(tokenizer, "decode"):
        return str(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
    if callable(tokenizer):
        return str(tokenizer(ids))
    raise TypeError("tokenizer must provide .decode(ids) or be callable")


def _single_token_id_for_literal(tokenizer: Any, literal: str) -> Optional[int]:
    """Return the exact token ID if ``literal`` encodes to a single token, else None."""
    if not hasattr(tokenizer, "encode"):
        return None
    ids = tokenizer.encode(literal, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    return None


def _row_log_softmax_fp32(row_logits: np.ndarray) -> np.ndarray:
    row = np.asarray(row_logits, dtype=np.float32)
    if not np.all(np.isfinite(row)):
        raise ValueError("Non-finite logits encountered in sample_record_from_logits")
    m = np.max(row)
    shifted = row - m
    lse = float(m) + float(np.log(np.sum(np.exp(shifted, dtype=np.float64))))
    return (row.astype(np.float64) - lse).astype(np.float64)


def serialize_jsonl_record(record: Dict[str, Any]) -> str:
    """Serialize one dict strictly as ASCII JSON + '\\n' (escapes U+2028/U+2029, rejects NaN)."""
    line = json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    if "\n" in line or "\r" in line:
        raise ValueError("Serialized JSONL line unexpectedly contained raw newline")
    return line + "\n"


def write_samples_jsonl(
    path: Union[str, Path],
    records: Sequence[Dict[str, Any]],
    append: bool = False,
) -> Path:
    """Write sample records to JSONL using strict ASCII serialization and '\\n' delimiters."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(serialize_jsonl_record(rec))
    return out_path


def read_samples_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read a JSONL file splitting strictly on '\\n' (never str.splitlines())."""
    raw = Path(path).read_text(encoding="utf-8")
    if "\u2028" in raw or "\u2029" in raw:
        raise ValueError(f"Unescaped U+2028/U+2029 line separator found in {path}")
    records: List[Dict[str, Any]] = []
    for idx, line in enumerate(raw.split("\n")):
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {idx + 1} of {path}: {exc}") from exc
    return records


def sample_record_from_logits(
    logits: Any,
    input_ids: Any,
    tokenizer: Any,
    arm: str,
    window_ids: Optional[Sequence[int]] = None,
    attention_mask: Optional[Any] = None,
    prompt_max_chars: int = 240,
    include_choice_probs: bool = True,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Extract 2 exact real token samples per arm: 1 low-loss/correct and 1 high-loss/wrong.

    Parameters
    ----------
    logits:
        Model logits of shape ``[seq_len, vocab_size]`` or ``[batch, seq_len, vocab_size]``.
        Arithmetic is performed in fp32/fp64; NaN/Inf logits fail loudly.
    input_ids:
        Token IDs matching ``logits`` without the vocab dimension.
    tokenizer:
        Tokenizer with ``.decode(...)`` (and optionally ``.encode(...)`` for ``' A'``/``'A'``).
    arm:
        Arm identifier (e.g. ``"baseline"``, ``"nat_p0.90"``, ``"rot_p0.90_s0"``).
    window_ids:
        Optional list of window IDs per batch item (defaults to ``range(batch)``).
    attention_mask:
        Optional mask (1 for valid token, 0 for padding) matching ``input_ids``.
    prompt_max_chars:
        Maximum trailing characters of the real prefix prompt to save.
    include_choice_probs:
        When ``True``, logs ``p(' A')`` and ``p('A')`` alongside exact token IDs if the
        tokenizer encodes them as single tokens (per CLAUDE.md Machine & Money #4).
    extra_fields:
        Optional metadata merged into every returned sample dict.

    Returns
    -------
    List of 2 JSON-serializable sample dicts: ``[low_loss_correct, high_loss_wrong]``.
    """
    logits_np = _to_numpy_fp32(logits)
    ids_np = _to_numpy_int64(input_ids)

    if logits_np.ndim == 2:
        logits_np = logits_np[None, :, :]
        ids_np = ids_np[None, :]
    elif logits_np.ndim != 3:
        raise ValueError(f"logits must be 2D or 3D, got shape {logits_np.shape}")

    batch, seq_len, vocab = logits_np.shape
    if ids_np.shape != (batch, seq_len):
        raise ValueError(f"input_ids shape {ids_np.shape} does not match logits {(batch, seq_len)}")
    if seq_len < 2:
        raise ValueError(f"Need seq_len >= 2 to score next-token predictions, got {seq_len}")

    if attention_mask is not None:
        mask_np = _to_numpy_int64(attention_mask)
        if mask_np.ndim == 1:
            mask_np = mask_np[None, :]
        if mask_np.shape != (batch, seq_len):
            raise ValueError(f"attention_mask shape {mask_np.shape} != {(batch, seq_len)}")
    else:
        mask_np = np.ones((batch, seq_len), dtype=np.int64)

    if window_ids is None:
        win_ids = list(range(batch))
    else:
        win_ids = [int(w) for w in window_ids]
        if len(win_ids) != batch:
            raise ValueError(f"len(window_ids)={len(win_ids)} != batch={batch}")

    # Score every valid next-token prediction position (b, t) -> gold = ids[b, t+1].
    tok_space_A = _single_token_id_for_literal(tokenizer, " A") if include_choice_probs else None
    tok_A = _single_token_id_for_literal(tokenizer, "A") if include_choice_probs else None

    best_correct: Optional[Tuple[float, int, int]] = None  # (nll, b, t) -> min nll
    best_any_low: Optional[Tuple[float, int, int]] = None
    worst_wrong: Optional[Tuple[float, int, int]] = None  # (nll, b, t) -> max nll
    worst_any_high: Optional[Tuple[float, int, int]] = None

    for b in range(batch):
        for t in range(seq_len - 1):
            if mask_np[b, t] == 0 or mask_np[b, t + 1] == 0:
                continue
            gold_id = int(ids_np[b, t + 1])
            if gold_id < 0 or gold_id >= vocab:
                raise ValueError(f"gold token id {gold_id} out of vocab range [0, {vocab})")
            row = logits_np[b, t]
            log_probs = _row_log_softmax_fp32(row)
            nll = float(-log_probs[gold_id])
            top_id = int(np.argmax(row))
            is_correct = top_id == gold_id

            if best_any_low is None or nll < best_any_low[0]:
                best_any_low = (nll, b, t)
            if worst_any_high is None or nll > worst_any_high[0]:
                worst_any_high = (nll, b, t)
            if is_correct:
                if best_correct is None or nll < best_correct[0]:
                    best_correct = (nll, b, t)
            else:
                if worst_wrong is None or nll > worst_wrong[0]:
                    worst_wrong = (nll, b, t)

    if best_any_low is None or worst_any_high is None:
        raise ValueError("No valid scored token positions found (check attention_mask)")

    chosen_low = best_correct if best_correct is not None else best_any_low
    chosen_high = worst_wrong if worst_wrong is not None else worst_any_high

    def _build_record(sample_type: str, picked: Tuple[float, int, int]) -> Dict[str, Any]:
        _, b, t = picked
        row = logits_np[b, t]
        log_probs = _row_log_softmax_fp32(row)
        gold_id = int(ids_np[b, t + 1])
        top_id = int(np.argmax(row))
        nll = float(-log_probs[gold_id])
        gold_prob = float(math.exp(float(log_probs[gold_id])))
        top_prob = float(math.exp(float(log_probs[top_id])))

        prefix_text = _decode_prefix(tokenizer, ids_np[b, : t + 1])
        if len(prefix_text) > prompt_max_chars:
            prefix_text = prefix_text[-prompt_max_chars:]

        rec: Dict[str, Any] = {
            "arm": str(arm),
            "sample_type": sample_type,
            "window_id": int(win_ids[b]),
            "position": int(t),
            "prompt_text": prefix_text,
            "gold_token_id": gold_id,
            "gold_token_str": _decode_single_token(tokenizer, gold_id),
            "top_token_id": top_id,
            "top_token_str": _decode_single_token(tokenizer, top_id),
            "is_correct": bool(top_id == gold_id),
            "gold_prob": gold_prob,
            "top_prob": top_prob,
            "nll_nats": nll,
        }
        if include_choice_probs:
            rec["token_id_space_A"] = tok_space_A
            rec["p_space_A"] = (
                float(math.exp(float(log_probs[tok_space_A])))
                if (tok_space_A is not None and 0 <= tok_space_A < vocab)
                else None
            )
            rec["token_id_A"] = tok_A
            rec["p_A"] = (
                float(math.exp(float(log_probs[tok_A])))
                if (tok_A is not None and 0 <= tok_A < vocab)
                else None
            )
        if extra_fields:
            rec.update(extra_fields)
        # Validate strict JSON serializability immediately.
        serialize_jsonl_record(rec)
        return rec

    return [
        _build_record("low_loss_correct", chosen_low),
        _build_record("high_loss_wrong", chosen_high),
    ]


def build_lm_manifest(
    output_path: Union[str, Path],
    calib_windows: int = 64,
    confirm_windows: int = 128,
    char_len: int = DEFAULT_CHAR_LEN,
) -> Dict[str, Any]:
    """Build and save the frozen raw UTF-8 LM manifest for both calib and confirm splits."""
    out = Path(output_path)
    calib = load_lm_windows(
        split="calib",
        n_windows=calib_windows,
        tokenizer=None,
        source="wikitext2",
        char_len=char_len,
        manifest_path=out,
        save_manifest=True,
    )
    confirm = load_lm_windows(
        split="confirm",
        n_windows=confirm_windows,
        tokenizer=None,
        source="wikitext2",
        char_len=char_len,
        manifest_path=out,
        save_manifest=True,
    )
    # Verify strict zero overlap between calib and confirm windows.
    calib_hashes = {w["raw_sha256"] for w in calib["windows"]}
    confirm_hashes = {w["raw_sha256"] for w in confirm["windows"]}
    overlap = calib_hashes & confirm_hashes
    if overlap:
        raise RuntimeError(f"Document/window overlap detected between calib and confirm: {len(overlap)} shared hashes")
    return {
        "manifest_path": str(out),
        "calib_n_windows": calib["n_windows"],
        "calib_sha256": calib["manifest_sha256"],
        "confirm_n_windows": confirm["n_windows"],
        "confirm_sha256": confirm["manifest_sha256"],
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="SCALEREGIME LM corpus manifest builder")
    parser.add_argument(
        "--build-manifest",
        action="store_true",
        help="Build and save studies/scaleregime/manifests/lm_windows_v1.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "manifests" / "lm_windows_v1.json"),
        help="Manifest output path",
    )
    parser.add_argument("--calib-windows", type=int, default=64)
    parser.add_argument("--confirm-windows", type=int, default=128)
    parser.add_argument("--char-len", type=int, default=DEFAULT_CHAR_LEN)
    args = parser.parse_args()

    if args.build_manifest:
        summary = build_lm_manifest(
            output_path=args.output,
            calib_windows=args.calib_windows,
            confirm_windows=args.confirm_windows,
            char_len=args.char_len,
        )
        print(json.dumps(summary, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
