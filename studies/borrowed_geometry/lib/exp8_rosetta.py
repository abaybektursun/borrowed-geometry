"""Experiment 8 — English Rosetta Stone Alignment & Zero-Shot Model Teleportation Library.

Implements:
  1. Clean ASCII prose normalization, bundled WikiText-2 corpus loading, and
     character-level repeated-passage construction for induction-head probing.
  2. Strict word-end character-offset alignment across arbitrary fast tokenizers
     with zero off-by-one errors and runtime invariant assertions.
  3. Prefix English hidden-state extraction (``embed_tokens + layers[0..layer_out]``)
     via streaming ``_SafetensorsCheckpoint`` or an in-memory ``nn.Module``, with
     exact ``FrozenHFSlice``-compatible ``row_shuffle_slice_seed`` support.
  4. GPU/CPU fp64 SVD PCA basis (``compute_english_pca_basis``) and strictly
     passage-disjoint 5-fold CV fp64 SVD Ridge (``fit_rosetta_ridge_cv``), plus
     spectrum-matched Haar-orthogonal (``make_spectrum_matched_random_orthogonal_map``)
     and word-permuted (``fit_word_permuted_rosetta_ridge``) controls.
  5. ``MeanAnchoredEnglishPCAModel`` (zero-leakage Wikipedia English PCA subspace
     adapter with exact mean anchoring) and ``compute_english_subspace_overlap``.
  6. ``evaluate_rosetta_modes_and_controls``: Mode 1a/1b, Mode 2 across
     ``{affine, linear} x {none, per_token_eng_rms}``, bypass/random/word-permuted/
     RowShuffle(B) controls, and GQA-safe fp32 ``o_proj`` causal head knockout
     (``zero`` & ``mean`` ablation) inside the untrained target Model B.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    FrozenHFSlice,
    _SafetensorsCheckpoint,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_base_backbone,
    _get_layer_attention,
    _get_layers_from_base,
    _get_rotary_emb,
    _is_ssm_layer,
    _load_embed_tokens,
    _load_single_layer,
    _resolve_text_model_classes,
)
from .geometry import (
    _batch_task_error,
    _check_finite,
    _split_backbone_halves,
    _svd_ridge_fit,
)
from .mechanistic import (
    _attn_head_spec,
    _sample_layer_entropy_matched,
)
from .tasks import TaskBatch, derive_seed
from .transfer import _compute_loss_and_metric, _rms_norm_paramfree


# ---------------------------------------------------------------------------
# 1. ASCII Prose Normalization & Corpus Helpers
# ---------------------------------------------------------------------------

_UNICODE_PUNCT_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u2032": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2033": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
})

_DISALLOWED_PROSE_CHARS = frozenset("|{}\\_^~<>=")


def normalize_ascii_prose(text: str) -> str | None:
    """Normalize raw WikiText paragraph to clean printable ASCII prose or return ``None``.

    Rejects headings (``= ... =``), tables/equations, non-ASCII text, and low-alpha
    fragments. Collapses all whitespace to single ASCII spaces.
    """
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw:
        return None
    # Filter WikiText headings such as "= History =" or "= = Early life = ="
    if raw.startswith("=") and raw.endswith("="):
        return None

    s = unicodedata.normalize("NFKC", raw).translate(_UNICODE_PUNCT_TRANS)
    # Clean WikiText tokenization artifacts like " @-@ ", " @.@ ", " @,@ "
    s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    if "@" in s:
        return None

    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None

    # Strictly printable ASCII (0x20 .. 0x7E)
    if not s.isascii():
        return None
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in s):
        return None

    # Reject tables, markup, and equations
    if any(ch in _DISALLOWED_PROSE_CHARS for ch in s):
        return None

    # Require natural prose (mostly alphabetic characters)
    n_alpha = sum(1 for ch in s if ch.isalpha())
    if n_alpha / max(len(s), 1) < 0.65:
        return None

    return s


def load_rosetta_passages(
    path: str | Path,
    n_passages: int | None = 320,
) -> list[dict[str, Any]]:
    """Load bundled Rosetta WikiText JSONL passages ``[{"id": int, "text": str}, ...]``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Rosetta corpus file not found: {p}")
    passages: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" not in row or not isinstance(row["text"], str):
                raise ValueError(f"Malformed JSONL row at {p}:{line_no}: missing 'text'")
            pid = int(row.get("id", len(passages)))
            passages.append({"id": pid, "text": row["text"]})
            if n_passages is not None and len(passages) >= n_passages:
                break
    if n_passages is not None and len(passages) < n_passages:
        raise ValueError(
            f"Requested n_passages={n_passages} from {p}, but only found {len(passages)}"
        )
    return passages


def make_repeated_passages(
    passages: Sequence[dict[str, Any]],
    words: int = 60,
) -> list[dict[str, Any]]:
    """Create character-level repeated passages ``span + ' ' + span`` with ``split_char_idx``.

    ``split_char_idx`` is the exact character index where the second copy begins,
    enabling exact tokenizer-agnostic ``repeat_half`` masking via ``char_end >= split_char_idx``.
    """
    if words < 1:
        raise ValueError(f"words must be >= 1, got {words}")
    out: list[dict[str, Any]] = []
    for p in passages:
        toks = p["text"].split()
        if len(toks) < words:
            raise ValueError(
                f"Passage id={p.get('id')} has only {len(toks)} words, need >= {words}"
            )
        span = " ".join(toks[:words])
        repeated = span + " " + span
        split_char_idx = len(span) + 1
        assert repeated[split_char_idx:] == span
        out.append({
            "id": int(p["id"]),
            "text": repeated,
            "split_char_idx": int(split_char_idx),
            "span_words": int(words),
        })
    return out


# ---------------------------------------------------------------------------
# 2. Strict Word-Boundary Cross-Tokenizer Alignment
# ---------------------------------------------------------------------------

def _word_end_char_positions(text: str) -> set[int]:
    """Return exact 1-indexed exclusive character ends ``e`` of every whitespace-delimited word."""
    n = len(text)
    return {
        e
        for e in range(1, n + 1)
        if text[e - 1] != " " and (e == n or text[e] == " ")
    }


def build_word_end_map(
    tok: Any,
    text: str,
    warmup_tokens: int = 16,
    max_len: int = 256,
) -> dict[int, int]:
    """Map exact word-end character offsets ``char_end -> token_idx`` for a fast tokenizer.

    Enforces:
      - ``tok.is_fast`` is ``True``
      - Native ``add_special_tokens=True``, ``return_offsets_mapping=True``,
        ``return_special_tokens_mask=True``
      - Strict ``e in B`` (word-end boundary set) and ``text[e - 1] != ' '``
      - Span-completion: if token ``i + 1`` is a non-special non-empty token,
        ``offsets[i + 1][0] >= e``
      - Skips ``i < warmup_tokens`` and ``special_tokens_mask[i] == 1``.
    """
    if not getattr(tok, "is_fast", False):
        raise ValueError(f"Tokenizer {type(tok).__name__} must be a fast tokenizer (tok.is_fast=True)")
    if warmup_tokens < 0:
        raise ValueError(f"warmup_tokens must be >= 0, got {warmup_tokens}")
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")

    enc = tok(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=True,
        max_length=max_len,
    )
    offsets = enc["offset_mapping"]
    spec_mask = enc["special_tokens_mask"]
    word_ends = _word_end_char_positions(text)

    n_tok = len(offsets)
    mapping: dict[int, int] = {}
    for i in range(n_tok):
        if i < warmup_tokens:
            continue
        if int(spec_mask[i]) == 1:
            continue
        s, e = int(offsets[i][0]), int(offsets[i][1])
        if e <= s or e > len(text):
            continue
        if e not in word_ends:
            continue
        if text[e - 1] == " ":
            continue
        # Span-completion invariant: next real token must not start before e.
        if i + 1 < n_tok and int(spec_mask[i + 1]) == 0:
            s_next, e_next = int(offsets[i + 1][0]), int(offsets[i + 1][1])
            if e_next > s_next and s_next < e:
                continue
        mapping[e] = i

    return mapping


def align_passages_across_tokenizers(
    tok_a: Any,
    tok_b: Any,
    passages: Sequence[dict[str, Any]],
    warmup_tokens: int = 16,
    max_len: int = 256,
    min_char_end: int | str | Callable[[dict[str, Any]], int] | None = None,
    min_aligned_per_passage: int = 20,
) -> tuple[list[list[int]], list[list[int]], Tensor]:
    """Align word-end token indices across two fast tokenizers for all passages.

    Returns ``(idx_a, idx_b, passage_ids)`` where:
      - ``idx_a[p]`` and ``idx_b[p]`` are equal-length lists of token indices in passage ``p``
      - ``passage_ids`` is a 1D ``torch.long`` tensor of length ``sum(len(x) for x in idx_a)``
        storing ``p["id"]`` for each aligned token pair once concatenated.

    Asserts ``offsets_a[i][1] == offsets_b[j][1]`` for every aligned pair and
    ``len(idx_a[p]) >= min_aligned_per_passage`` for every passage.
    """
    if not getattr(tok_a, "is_fast", False) or not getattr(tok_b, "is_fast", False):
        raise ValueError("Both tok_a and tok_b must be fast tokenizers (is_fast=True)")
    if not passages:
        raise ValueError("passages must be non-empty")

    idx_a_all: list[list[int]] = []
    idx_b_all: list[list[int]] = []
    pids_flat: list[int] = []

    for p_ord, p in enumerate(passages):
        text = p["text"]
        pid = int(p.get("id", p_ord))

        map_a = build_word_end_map(tok_a, text, warmup_tokens=warmup_tokens, max_len=max_len)
        map_b = build_word_end_map(tok_b, text, warmup_tokens=warmup_tokens, max_len=max_len)

        enc_a = tok_a(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_len,
        )
        enc_b = tok_b(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_len,
        )
        off_a = enc_a["offset_mapping"]
        off_b = enc_b["offset_mapping"]

        common_ends = sorted(set(map_a.keys()) & set(map_b.keys()))
        if min_char_end is not None:
            if isinstance(min_char_end, int):
                cutoff = min_char_end
            elif isinstance(min_char_end, str):
                cutoff = int(p[min_char_end])
            elif callable(min_char_end):
                cutoff = int(min_char_end(p))
            else:
                raise TypeError(f"Unsupported min_char_end type: {type(min_char_end).__name__}")
            common_ends = [e for e in common_ends if e >= cutoff]

        if len(common_ends) < min_aligned_per_passage:
            raise RuntimeError(
                f"Passage id={pid} yielded only {len(common_ends)} aligned word ends "
                f"(required >= {min_aligned_per_passage})"
            )

        ia_list: list[int] = []
        ib_list: list[int] = []
        for e in common_ends:
            ia = map_a[e]
            ib = map_b[e]
            ea = int(off_a[ia][1])
            eb = int(off_b[ib][1])
            if ea != eb or ea != e:
                raise AssertionError(
                    f"Offset alignment invariant violated on passage id={pid}: "
                    f"offsets_a[{ia}][1]={ea}, offsets_b[{ib}][1]={eb}, expected {e}"
                )
            ia_list.append(ia)
            ib_list.append(ib)
            pids_flat.append(pid)

        idx_a_all.append(ia_list)
        idx_b_all.append(ib_list)

    return idx_a_all, idx_b_all, torch.tensor(pids_flat, dtype=torch.long)


def gather_aligned_states(
    per_passage_states: Sequence[Tensor],
    idx_per_passage: Sequence[Sequence[int]],
) -> Tensor:
    """Gather aligned token rows across passages into a single ``[N_aligned, H]`` fp32 tensor."""
    if len(per_passage_states) != len(idx_per_passage):
        raise ValueError(
            f"Passage count mismatch: {len(per_passage_states)} states vs {len(idx_per_passage)} index lists"
        )
    chunks: list[Tensor] = []
    for h_p, idxs in zip(per_passage_states, idx_per_passage):
        idx_t = torch.tensor(idxs, dtype=torch.long, device=h_p.device)
        chunks.append(h_p.index_select(0, idx_t).float())
    return torch.cat(chunks, dim=0).contiguous()


# ---------------------------------------------------------------------------
# 3. Prefix English Hidden-State Extraction
# ---------------------------------------------------------------------------

def _row_shuffle_single_layer(layer: nn.Module, local_idx: int, seed: int) -> None:
    """Apply exact ``FrozenHFSlice._apply_row_shuffle`` permutation to a single layer at ``local_idx``."""
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
    except ImportError:
        _HFConv1D = ()  # type: ignore[assignment]

    shuffled = 0
    with torch.no_grad():
        for sub_qname, mod in layer.named_modules():
            is_linear = isinstance(mod, nn.Linear)
            is_conv1d = bool(_HFConv1D) and isinstance(mod, _HFConv1D)
            if not (is_linear or is_conv1d):
                continue
            qname = f"{local_idx}.{sub_qname}" if sub_qname else str(local_idx)
            digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
            mod_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
            gen = torch.Generator(device="cpu").manual_seed(mod_seed)
            if is_linear:
                perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[perm].contiguous()
            else:
                perm = torch.randperm(mod.weight.shape[1], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[:, perm].contiguous()
            if mod.bias is not None:
                mod.bias.data = mod.bias.data[perm].contiguous()
            shuffled += 1
    if shuffled == 0:
        raise RuntimeError(
            f"_row_shuffle_single_layer shuffled 0 projections on {type(layer).__name__}"
        )


def _run_layer_on_batches(
    layer: nn.Module,
    hidden_list: list[Tensor],
    lengths: list[int],
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    rotary_emb: nn.Module | None,
    rotary_has_layer_type: bool,
    layer_type: str | None,
    sliding_window: int | None,
    attn_impl: str | None,
) -> list[Tensor]:
    """Run one causal decoder layer across variable-length passages using right-padded batches.

    Right-padding with causal attention guarantees exact parity with unbatched execution
    at every real token position ``0 .. T_p - 1``.
    """
    n_seq = len(hidden_list)
    is_ssm = _is_ssm_layer(layer, layer_type)
    attn = _get_layer_attention(layer)
    if not is_ssm and attn is not None and getattr(attn, "is_causal", True) is False:
        raise ValueError("Non-causal attention layer (is_causal=False) is not supported")

    pset = frozenset(inspect.signature(layer.forward).parameters.keys())
    use_none_for_full = attn_impl in ("sdpa", "flash_attention_2")
    use_bool_mask = attn_impl == "sdpa"
    attn_is_causal = True if is_ssm else bool(getattr(attn, "is_causal", True))

    out_list: list[Tensor] = [torch.empty(0)] * n_seq
    for start in range(0, n_seq, batch_size):
        end = min(start + batch_size, n_seq)
        B = end - start
        max_T = max(lengths[start:end])
        H = int(hidden_list[start].shape[-1])

        h_pad = torch.zeros((B, max_T, H), dtype=compute_dtype, device=device)
        for bi, si in enumerate(range(start, end)):
            t_i = lengths[si]
            h_pad[bi, :t_i, :] = hidden_list[si].to(device=device, dtype=compute_dtype)

        position_ids = torch.arange(max_T, device=device).unsqueeze(0).expand(B, -1)
        cache_position = torch.arange(max_T, device=device)

        if is_ssm:
            attn_mask = None
        elif (
            layer_type in ("sliding_attention", None)
            and sliding_window is not None
            and max_T > sliding_window
        ):
            attn_mask = _build_4d_causal_mask(
                B, max_T, compute_dtype, device, sliding_window=sliding_window, boolean=use_bool_mask
            )
        elif use_none_for_full and attn_is_causal:
            attn_mask = None
        else:
            attn_mask = _build_4d_causal_mask(
                B, max_T, compute_dtype, device, sliding_window=None, boolean=use_bool_mask
            )

        kwargs: dict[str, Any] = {}
        if "attention_mask" in pset:
            kwargs["attention_mask"] = attn_mask
        if "position_ids" in pset:
            kwargs["position_ids"] = position_ids
        if "past_key_values" in pset:
            kwargs["past_key_values"] = None
        elif "past_key_value" in pset:
            kwargs["past_key_value"] = None
        if "layer_past" in pset:
            kwargs["layer_past"] = None
        if "cache_params" in pset:
            kwargs["cache_params"] = None
        if "use_cache" in pset:
            kwargs["use_cache"] = False
        if "cache_position" in pset:
            kwargs["cache_position"] = cache_position
        if "position_embeddings" in pset and rotary_emb is not None:
            if rotary_has_layer_type and layer_type is not None:
                kwargs["position_embeddings"] = rotary_emb(h_pad, position_ids, layer_type=layer_type)
            else:
                kwargs["position_embeddings"] = rotary_emb(h_pad, position_ids)
        if "shared_kv_states" in pset:
            kwargs["shared_kv_states"] = {}

        out = layer(h_pad, **kwargs)
        h_out = out[0] if isinstance(out, tuple) else out
        h_out_cpu = h_out.detach().cpu()
        for bi, si in enumerate(range(start, end)):
            out_list[si] = h_out_cpu[bi, : lengths[si], :].contiguous()

    return out_list


@torch.no_grad()
def extract_prefix_english_states(
    model_or_repo: nn.Module | str | Path,
    layer_in: int,
    layer_mid: int,
    layer_out: int,
    passages: Sequence[dict[str, Any]],
    tok: Any,
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    row_shuffle_slice_seed: int | None = None,
    max_len: int = 256,
    revision: str | None = None,
) -> dict[str, Any]:
    """Extract per-passage fp32 English hidden states at ``(in, mid, out)``.

    Definitions:
      - ``"in"``: hidden state **entering** ``layers[layer_in]`` (output of
        ``embed_tokens`` if ``layer_in == 0``, else output of ``layers[layer_in - 1]``).
      - ``"mid"``: hidden state **exiting** ``layers[layer_mid]`` (entering ``layers[layer_mid + 1]``).
      - ``"out"``: hidden state **exiting** ``layers[layer_out]``.

    When ``row_shuffle_slice_seed`` is set, keeps ``L0 .. layer_in - 1`` intact and
    applies exact ``FrozenHFSlice._apply_row_shuffle`` ONLY to ``layers[layer_in .. layer_out]``.
    Supports both a repo/dir path (streamed via ``_SafetensorsCheckpoint``) and an
    already-loaded ``nn.Module`` (never mutating it).
    """
    if not (0 <= layer_in <= layer_mid <= layer_out):
        raise ValueError(
            f"Expected 0 <= layer_in <= layer_mid <= layer_out, got ({layer_in}, {layer_mid}, {layer_out})"
        )
    if not passages:
        raise ValueError("passages must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device)
    ids_list: list[Tensor] = []
    lengths: list[int] = []
    for p in passages:
        enc = tok(
            p["text"],
            add_special_tokens=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        ids = enc["input_ids"][0].to(dtype=torch.long)
        ids_list.append(ids)
        lengths.append(int(ids.shape[0]))

    states_in: list[Tensor] | None = None
    states_mid: list[Tensor] | None = None
    states_out: list[Tensor] | None = None

    if isinstance(model_or_repo, (str, Path)):
        needed_layers = list(range(layer_out + 1))
        with _SafetensorsCheckpoint(
            model_or_repo,
            revision=revision,
            needed_layer_indices=needed_layers,
            include_embeddings=True,
        ) as ckpt:
            assert ckpt.snapshot_dir is not None
            text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = (
                _resolve_text_model_classes(ckpt.snapshot_dir)
            )
            num_layers = int(text_cfg.num_hidden_layers)
            if layer_out >= num_layers:
                raise ValueError(f"layer_out={layer_out} >= num_hidden_layers={num_layers}")

            embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(dev)
            embed.eval()
            hidden_list = [embed(ids.unsqueeze(0).to(dev))[0].detach().cpu() for ids in ids_list]
            del embed
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            rotary_emb = rotary_cls(text_cfg).to(device=dev) if rotary_cls is not None else None
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )
            hidden_dim, layer_types, sliding_window, _ = _extract_slice_config_meta(
                text_cfg, needed_layers
            )

            if layer_in == 0:
                states_in = [h.float().clone() for h in hidden_list]

            for L in range(layer_out + 1):
                layer = _load_single_layer(ckpt, text_cfg, layer_cls, L, compute_dtype).to(dev)
                layer.eval()
                if row_shuffle_slice_seed is not None and L >= layer_in:
                    _row_shuffle_single_layer(layer, local_idx=L - layer_in, seed=row_shuffle_slice_seed)
                try:
                    hidden_list = _run_layer_on_batches(
                        layer=layer,
                        hidden_list=hidden_list,
                        lengths=lengths,
                        batch_size=batch_size,
                        device=dev,
                        compute_dtype=compute_dtype,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=layer_types[L],
                        sliding_window=sliding_window,
                        attn_impl=resolved_attn_impl,
                    )
                finally:
                    del layer
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                if L + 1 == layer_in:
                    states_in = [h.float().clone() for h in hidden_list]
                if L == layer_mid:
                    states_mid = [h.float().clone() for h in hidden_list]
                if L == layer_out:
                    states_out = [h.float().clone() for h in hidden_list]

            del rotary_emb
    else:
        hf_model = model_or_repo
        was_training = hf_model.training
        hf_model.eval()
        try:
            base = _get_base_backbone(hf_model)
            all_layers = _get_layers_from_base(base)
            if layer_out >= len(all_layers):
                raise ValueError(f"layer_out={layer_out} >= {len(all_layers)} layers")

            cfg = getattr(base, "config", getattr(hf_model, "config", None))
            indices = list(range(layer_out + 1))
            hidden_dim, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(
                cfg, indices
            )

            embed = (
                hf_model.get_input_embeddings()
                if hasattr(hf_model, "get_input_embeddings")
                else getattr(base, "embed_tokens")
            )
            embed_dev = next(embed.parameters()).device
            hidden_list = [
                embed(ids.unsqueeze(0).to(embed_dev))[0].detach().to(dtype=compute_dtype).cpu()
                for ids in ids_list
            ]

            rotary_src = _get_rotary_emb(hf_model, base)
            rotary_emb = copy.deepcopy(rotary_src).to(device=dev) if rotary_src is not None else None
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )

            if layer_in == 0:
                states_in = [h.float().clone() for h in hidden_list]

            for L in range(layer_out + 1):
                if row_shuffle_slice_seed is not None and L >= layer_in:
                    layer = copy.deepcopy(all_layers[L]).to(device=dev, dtype=compute_dtype)
                    _row_shuffle_single_layer(layer, local_idx=L - layer_in, seed=row_shuffle_slice_seed)
                    cleanup_layer = True
                else:
                    layer = copy.deepcopy(all_layers[L]).to(device=dev, dtype=compute_dtype)
                    cleanup_layer = True
                layer.eval()
                try:
                    hidden_list = _run_layer_on_batches(
                        layer=layer,
                        hidden_list=hidden_list,
                        lengths=lengths,
                        batch_size=batch_size,
                        device=dev,
                        compute_dtype=compute_dtype,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=layer_types[L],
                        sliding_window=sliding_window,
                        attn_impl=attn_impl,
                    )
                finally:
                    if cleanup_layer:
                        del layer

                if L + 1 == layer_in:
                    states_in = [h.float().clone() for h in hidden_list]
                if L == layer_mid:
                    states_mid = [h.float().clone() for h in hidden_list]
                if L == layer_out:
                    states_out = [h.float().clone() for h in hidden_list]
        finally:
            if was_training:
                hf_model.train()

    assert states_in is not None and states_mid is not None and states_out is not None
    return {
        "in": states_in,
        "mid": states_mid,
        "out": states_out,
        "token_lengths": lengths,
        "layer_in": int(layer_in),
        "layer_mid": int(layer_mid),
        "layer_out": int(layer_out),
        "hidden_dim": int(hidden_dim),
    }


# ---------------------------------------------------------------------------
# 4. English PCA Basis & Passage-Disjoint fp64 SVD Ridge + Controls
# ---------------------------------------------------------------------------

def compute_english_pca_basis(
    H: Tensor,
    rank: int = 512,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor, float]:
    """Compute top-``rank`` English PCA basis ``(U_r [D, r], mean [D], rms_eng)`` via fp64 SVD.

    ``U_r`` has orthonormal columns (``U_r.T @ U_r == I_r``) in fp32 on CPU.
    ``rms_eng`` is the mean per-token RMS norm of ``H`` in fp64.
    """
    if H.ndim != 2 or H.shape[0] < 2 or H.shape[1] < 1:
        raise ValueError(f"Expected 2D tensor [N>=2, D>=1], got {tuple(H.shape)}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    dev = torch.device(device) if device is not None else H.device
    Hd = H.detach().to(device=dev, dtype=torch.float64)
    _check_finite(Hd, "H")

    mean = Hd.mean(dim=0)
    rms_eng = float(Hd.pow(2).mean(dim=-1).sqrt().mean().item())
    Hc = Hd - mean
    _, _, Vh = torch.linalg.svd(Hc, full_matrices=False)
    r = min(int(rank), int(Vh.shape[0]))
    U_r = Vh[:r].T.to(dtype=torch.float32, device="cpu").contiguous()
    mean_cpu = mean.to(dtype=torch.float32, device="cpu").contiguous()
    return U_r, mean_cpu, rms_eng


def _passage_disjoint_fold_ids(passage_ids: Tensor, max_folds: int = 5) -> tuple[Tensor, int]:
    """Assign each row to a deterministic passage-disjoint fold in ``0 .. n_folds - 1``."""
    pids = passage_ids.detach().cpu().long()
    unique_pids = torch.unique(pids, sorted=True)
    n_unique = int(unique_pids.numel())
    if n_unique < 2:
        raise ValueError(f"Need at least 2 unique passages for CV, got {n_unique}")
    n_folds = min(max_folds, n_unique)
    pid_to_fold = {int(pid.item()): idx % n_folds for idx, pid in enumerate(unique_pids)}
    fold_ids = torch.tensor([pid_to_fold[int(pid.item())] for pid in pids], dtype=torch.long)
    return fold_ids, n_folds


def fit_rosetta_ridge_cv(
    X_src: Tensor,
    Y_dst: Tensor,
    passage_ids: Tensor,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Fit scale-invariant fp64 SVD Ridge ``Y_dst ~= X_src @ S.T + b`` with passage-disjoint 5-fold CV.

    Returns ``{"S": [H_dst, H_src], "b": [H_dst], "mx": [H_src], "my": [H_dst],
    "best_alpha": float, "cv_r2": float}`` (tensors in fp32 on CPU).
    """
    if X_src.ndim != 2 or Y_dst.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors [N, H_src] and [N, H_dst], got {tuple(X_src.shape)}, {tuple(Y_dst.shape)}"
        )
    if X_src.shape[0] != Y_dst.shape[0]:
        raise ValueError(f"Row mismatch: X_src={X_src.shape[0]} vs Y_dst={Y_dst.shape[0]}")
    if passage_ids.ndim != 1 or passage_ids.shape[0] != X_src.shape[0]:
        raise ValueError(
            f"passage_ids must be 1D of length {X_src.shape[0]}, got {tuple(passage_ids.shape)}"
        )
    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid alphas: {alphas}")

    dev = torch.device(device) if device is not None else X_src.device
    Xd = X_src.detach().to(device=dev, dtype=torch.float64)
    Yd = Y_dst.detach().to(device=dev, dtype=torch.float64)
    _check_finite(Xd, "X_src")
    _check_finite(Yd, "Y_dst")

    fold_ids_cpu, n_folds = _passage_disjoint_fold_ids(passage_ids, max_folds=5)
    fold_ids = fold_ids_cpu.to(device=dev)

    cv_sse = {a: 0.0 for a in alpha_tuple}
    sst_total = float(((Yd - Yd.mean(dim=0, keepdim=True)) ** 2).sum().item())
    if sst_total <= 0.0 or not math.isfinite(sst_total):
        raise ValueError("Degenerate zero-variance Y_dst in fit_rosetta_ridge_cv")

    for f in range(n_folds):
        va_mask = fold_ids == f
        tr_mask = ~va_mask
        X_tr, Y_tr = Xd[tr_mask], Yd[tr_mask]
        X_va, Y_va = Xd[va_mask], Yd[va_mask]

        mx_f = X_tr.mean(dim=0)
        my_f = Y_tr.mean(dim=0)
        U, S_svd, Vh = torch.linalg.svd(X_tr - mx_f, full_matrices=False)
        eig_scale = float((S_svd * S_svd).mean().item())
        if eig_scale <= 0.0 or not math.isfinite(eig_scale):
            raise ValueError(f"Degenerate zero-variance X_src in CV fold {f}")

        UtY = U.T @ (Y_tr - my_f)
        XvV = (X_va - mx_f) @ Vh.T
        Yv_c = Y_va - my_f
        for a in alpha_tuple:
            lam = a * eig_scale
            filt = S_svd / (S_svd * S_svd + lam)
            pred_c = (XvV * filt.unsqueeze(0)) @ UtY
            cv_sse[a] += float(((Yv_c - pred_c) ** 2).sum().item())

    best_alpha = min(alpha_tuple, key=lambda a: cv_sse[a])
    cv_r2 = 1.0 - cv_sse[best_alpha] / sst_total

    W_full, b_full, mx_full, my_full = _svd_ridge_fit(Xd, Yd, alpha=best_alpha)
    return {
        "S": W_full.T.to(dtype=torch.float32, device="cpu").contiguous(),
        "b": b_full.to(dtype=torch.float32, device="cpu").contiguous(),
        "mx": mx_full.to(dtype=torch.float32, device="cpu").contiguous(),
        "my": my_full.to(dtype=torch.float32, device="cpu").contiguous(),
        "best_alpha": float(best_alpha),
        "cv_r2": float(cv_r2),
    }


def _mezzadri_orthonormal_fp64(rows: int, cols: int, seed: int) -> Tensor:
    """Haar-uniform orthonormal columns ``[rows, cols]`` (``rows >= cols``) in fp64."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((rows, cols), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag_r = torch.diagonal(r)
    sign = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
    return (q * sign.unsqueeze(0)).contiguous()


def make_spectrum_matched_random_orthogonal_map(
    S: Tensor,
    mx: Tensor,
    my: Tensor,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Replace ``U, V`` of ``S`` with independent Mezzadri Haar-orthogonal matrices.

    Preserves the exact singular values of ``S`` and anchors ``mx -> my`` via
    ``b_rand = my - S_rand @ mx``.
    """
    if S.ndim != 2:
        raise ValueError(f"Expected 2D S [H_dst, H_src], got {tuple(S.shape)}")
    H_dst, H_src = int(S.shape[0]), int(S.shape[1])
    if mx.shape != (H_src,) or my.shape != (H_dst,):
        raise ValueError(
            f"Expected mx shape ({H_src},) and my shape ({H_dst},), got {tuple(mx.shape)}, {tuple(my.shape)}"
        )

    Sd = S.detach().to(device="cpu", dtype=torch.float64)
    mxd = mx.detach().to(device="cpu", dtype=torch.float64)
    myd = my.detach().to(device="cpu", dtype=torch.float64)
    _check_finite(Sd, "S")

    _, sigma, _ = torch.linalg.svd(Sd, full_matrices=False)
    r = int(sigma.shape[0])
    Q_u = _mezzadri_orthonormal_fp64(H_dst, r, derive_seed(f"rosetta_rand_u::{seed}::{H_dst}::{r}"))
    Q_v = _mezzadri_orthonormal_fp64(H_src, r, derive_seed(f"rosetta_rand_v::{seed}::{H_src}::{r}"))
    S_rand = (Q_u * sigma.unsqueeze(0)) @ Q_v.T
    b_rand = myd - S_rand @ mxd
    return {
        "S": S_rand.to(dtype=torch.float32).contiguous(),
        "b": b_rand.to(dtype=torch.float32).contiguous(),
        "mx": mxd.to(dtype=torch.float32).contiguous(),
        "my": myd.to(dtype=torch.float32).contiguous(),
    }


def fit_word_permuted_rosetta_ridge(
    X_src: Tensor,
    Y_dst: Tensor,
    passage_ids: Tensor,
    alpha: float,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Randomly permute row pairing between ``X_src`` and ``Y_dst`` before fitting SVD Ridge."""
    if X_src.ndim != 2 or Y_dst.ndim != 2 or X_src.shape[0] != Y_dst.shape[0]:
        raise ValueError(f"Invalid shapes: X_src={tuple(X_src.shape)}, Y_dst={tuple(Y_dst.shape)}")
    n = int(X_src.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen).to(device=X_src.device)
    X_perm = X_src.index_select(0, perm)
    res = fit_rosetta_ridge_cv(
        X_perm,
        Y_dst,
        passage_ids=passage_ids,
        alphas=(float(alpha),),
        device=device,
    )
    return {
        "S": res["S"],
        "b": res["b"],
        "mx": res["mx"],
        "my": res["my"],
        "alpha": float(alpha),
        "cv_r2": float(res["cv_r2"]),
    }


# ---------------------------------------------------------------------------
# 5. Mean-Anchored English PCA Adapter Model & Subspace Overlap
# ---------------------------------------------------------------------------

class MeanAnchoredEnglishPCAModel(nn.Module):
    """Frozen-backbone transfer model restricted strictly to Model A's English PCA subspace.

    Forward:
      - ``h_in = mx_in + input_enc(x) @ U_in.T``  (cancels ``-mx_in`` identically!)
      - ``h_out = backbone(h_in)``
      - ``preds = decoder((h_out - mx_out) @ U_out)``

    ``U_in``, ``mx_in``, ``U_out``, ``mx_out`` are frozen buffers derived exclusively
    from Model A's Wikipedia English activations (zero task leakage).
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        U_in: Tensor,
        mx_in: Tensor,
        U_out: Tensor,
        mx_out: Tensor,
        stats_matcher: nn.Module | None = None,
        init_seed: int | None = None,
        loss_kind: str = "bce",
        pre_readout_rmsnorm: bool = False,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}")
        H = int(backbone.hidden_dim)
        if U_in.ndim != 2 or U_in.shape[0] != H:
            raise ValueError(f"Expected U_in [{H}, r_in], got {tuple(U_in.shape)}")
        if U_out.ndim != 2 or U_out.shape[0] != H:
            raise ValueError(f"Expected U_out [{H}, r_out], got {tuple(U_out.shape)}")
        if mx_in.shape != (H,) or mx_out.shape != (H,):
            raise ValueError(
                f"Expected mx_in, mx_out shape ({H},), got {tuple(mx_in.shape)}, {tuple(mx_out.shape)}"
            )

        self.backbone = backbone
        self.hidden_dim = H
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.rank_in = int(U_in.shape[1])
        self.rank_out = int(U_out.shape[1])
        self.stats_matcher = stats_matcher
        self.loss_kind = loss_kind
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)

        self.register_buffer("U_in", U_in.detach().clone().float().contiguous())
        self.register_buffer("mx_in", mx_in.detach().clone().float().contiguous())
        self.register_buffer("U_out", U_out.detach().clone().float().contiguous())
        self.register_buffer("mx_out", mx_out.detach().clone().float().contiguous())

        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.input_enc = nn.Linear(self.input_dim, self.rank_in)
        self.decoder = nn.Linear(self.rank_out, self.output_dim)

    def encode_to_backbone_in(self, x: Tensor) -> Tensor:
        c_in = self.input_enc(x.float()).float()
        h = self.mx_in + c_in @ self.U_in.T
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        return h.float()

    def decode_from_backbone_out(self, h_out: Tensor) -> Tensor:
        c_out = (h_out.float() - self.mx_out) @ self.U_out
        if self.pre_readout_rmsnorm:
            c_out = _rms_norm_paramfree(c_out)
        return self.decoder(c_out).float()

    def effective_W_in(self) -> Tensor:
        """Return effective ambient input matrix ``U_in @ C_in`` of shape ``[H, input_dim]``."""
        return (self.U_in @ self.input_enc.weight).detach()

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        h_in = self.encode_to_backbone_in(batch.inputs)
        h_out = self.backbone(h_in, position_ids=position_ids).float()
        preds = self.decode_from_backbone_out(h_out)
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)


def compute_english_subspace_overlap(
    W_in_weight: Tensor,
    U_in: Tensor,
    ranks: Sequence[int] = (64, 128, 256, 512),
) -> dict[str, dict[str, float]]:
    """Measure Frobenius energy fraction of ``W_in_weight`` ``[H, d_in]`` inside top-k English PCs."""
    if W_in_weight.ndim != 2 or U_in.ndim != 2:
        raise ValueError(
            f"Expected 2D W_in_weight [H, d_in] and U_in [H, R], got {tuple(W_in_weight.shape)}, {tuple(U_in.shape)}"
        )
    if W_in_weight.shape[0] != U_in.shape[0]:
        raise ValueError(
            f"Ambient dim mismatch: W_in_weight={W_in_weight.shape[0]} vs U_in={U_in.shape[0]}"
        )
    W = W_in_weight.detach().to(device="cpu", dtype=torch.float64)
    U = U_in.detach().to(device="cpu", dtype=torch.float64)
    _check_finite(W, "W_in_weight")
    _check_finite(U, "U_in")

    H = int(W.shape[0])
    total_energy = float((W * W).sum().item())
    if total_energy <= 0.0:
        raise ValueError("Zero-norm W_in_weight in compute_english_subspace_overlap")

    out: dict[str, dict[str, float]] = {}
    max_r = int(U.shape[1])
    for r_req in ranks:
        k = min(int(r_req), max_r)
        if k < 1:
            continue
        proj = U[:, :k].T @ W
        frac = float((proj * proj).sum().item() / total_energy)
        rand_base = float(k) / float(H)
        out[str(int(r_req))] = {
            "rank": float(k),
            "energy_frac": frac,
            "random_baseline": rand_base,
            "enrichment": float(frac / rand_base) if rand_base > 0.0 else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# 6. Teleportation Modes, Controls, & Causal Head Knockout Inside Target B
# ---------------------------------------------------------------------------

def _encode_model_in(model: nn.Module, x: Tensor) -> Tensor:
    if hasattr(model, "encode_to_backbone_in"):
        return model.encode_to_backbone_in(x)
    h = model.input_enc(x.float()).float()
    if getattr(model, "proj_in", None) is not None:
        h = h @ model.proj_in.float()
    if getattr(model, "stats_matcher", None) is not None:
        h = model.stats_matcher(h)
    return h.float()


def _decode_model_out(model: nn.Module, h_out: Tensor) -> Tensor:
    if hasattr(model, "decode_from_backbone_out"):
        return model.decode_from_backbone_out(h_out)
    h = h_out.float()
    if getattr(model, "proj_out", None) is not None:
        h = h @ model.proj_out.float()
    if getattr(model, "pre_readout_rmsnorm", False):
        h = _rms_norm_paramfree(h)
    return model.decoder(h).float()


def _apply_rosetta_map(
    h: Tensor,
    map_dict: dict[str, Any],
    device: torch.device,
    use_bias: bool = True,
) -> Tensor:
    S = map_dict["S"].to(device=device, dtype=torch.float32)
    b = map_dict["b"].to(device=device, dtype=torch.float32) if use_bias else None
    return F.linear(h.float(), S, b)


def _apply_per_token_rms(h: Tensor, target_rms: float, eps: float = 1e-6) -> Tensor:
    xf = h.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * float(target_rms)


@torch.no_grad()
def _run_teleported_head_knockout(
    model_a: nn.Module,
    slice_b: nn.Module,
    S_in_map: dict[str, Any],
    S_out_map: dict[str, Any],
    english_probe_b: dict[str, Any],
    eval_batches_by_len: dict[int, list[TaskBatch]],
    task: Any,
    loss_kind: str,
    device: torch.device,
    use_bias: bool = True,
    rms_eng_b_in: float | None = None,
    ks: Sequence[int] = (1, 4, 8),
    n_rand_draws: int = 10,
    ablation_modes: Sequence[str] = ("zero", "mean"),
    seed: int = 42,
) -> dict[str, Any]:
    """Causal GQA-safe fp32 ``o_proj`` head knockout inside untrained target ``slice_b``
    driven exclusively by Model A's adapter via English Rosetta Stone maps ``S_in, S_out``.
    """
    n_layers = len(slice_b.layers)
    layer_specs = [_attn_head_spec(lyr.self_attn) for lyr in slice_b.layers]
    n_heads = layer_specs[0][0]
    for loc, (nh, _) in enumerate(layer_specs[1:], start=1):
        if nh != n_heads:
            raise ValueError(f"Heterogeneous n_heads in slice_b: {nh} vs {n_heads} at local {loc}")
    head_dims = [hd for _, hd in layer_specs]

    layer_indices_b = getattr(slice_b, "layer_indices", list(range(n_layers)))
    local_of_global = {int(g): loc for loc, g in enumerate(layer_indices_b)}
    slice_heads = [h for h in english_probe_b["heads"] if int(h["layer"]) in local_of_global]
    if len(slice_heads) != n_layers * n_heads:
        raise ValueError(
            f"Expected {n_layers * n_heads} heads in english_probe_b for slice_b, got {len(slice_heads)}"
        )
    valid_ks = [int(k) for k in ks if 1 <= int(k) <= len(slice_heads)]
    if not valid_ks:
        raise ValueError(f"No valid k in ks={ks} for {len(slice_heads)} heads")

    def _eval_pipeline() -> dict[str, float]:
        out: dict[str, float] = {}
        for L, batches in eval_batches_by_len.items():
            err_sum, n_sum = 0.0, 0
            for raw in batches:
                x_dev = raw.inputs.to(device)
                h_a_in = _encode_model_in(model_a, x_dev)
                h_b_in = _apply_rosetta_map(h_a_in, S_in_map, device=device, use_bias=use_bias)
                if rms_eng_b_in is not None:
                    h_b_in = _apply_per_token_rms(h_b_in, rms_eng_b_in)
                h_b_out = slice_b(h_b_in).float()
                h_a_out = _apply_rosetta_map(h_b_out, S_out_map, device=device, use_bias=use_bias)
                preds = _decode_model_out(model_a, h_a_out)
                es, ns = _batch_task_error(preds, raw, loss_kind, task)
                err_sum += es
                n_sum += ns
            out[str(L)] = float(err_sum / max(n_sum, 1))
        return out

    # Cache mean pre-o_proj activations on the teleported forward pass for mean ablation
    mean_sums = [torch.zeros(n_heads, head_dims[loc], dtype=torch.float64) for loc in range(n_layers)]
    mean_counts = [0] * n_layers
    cache_handles: list[Any] = []
    if "mean" in ablation_modes:
        for loc, lyr in enumerate(slice_b.layers):
            hd_loc = head_dims[loc]

            def _cache_pre(_m, args, _loc=loc, _hd=hd_loc):
                x = args[0]
                B, T, _ = x.shape
                mean_sums[_loc] += (
                    x.detach().float().reshape(B, T, n_heads, _hd).sum(dim=(0, 1)).double().cpu()
                )
                mean_counts[_loc] += B * T

            cache_handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(_cache_pre))
    try:
        baseline = _eval_pipeline()
    finally:
        for h in cache_handles:
            h.remove()

    mean_acts = [
        (mean_sums[loc] / max(mean_counts[loc], 1)).float().to(device) if "mean" in ablation_modes else None
        for loc in range(n_layers)
    ]

    def _eval_ablate(head_list: list[dict[str, Any]], mode: str) -> dict[str, float]:
        by_loc: dict[int, list[int]] = {}
        for h in head_list:
            by_loc.setdefault(local_of_global[int(h["layer"])], []).append(int(h["head"]))
        handles: list[Any] = []
        try:
            for loc, h_idxs in by_loc.items():
                idx_t = torch.tensor(sorted(set(h_idxs)), dtype=torch.long, device=device)
                mvec = mean_acts[loc]
                hd_loc = head_dims[loc]

                def _ablate_pre(_m, args, _idx=idx_t, _mv=mvec, _hd=hd_loc, _mode=mode):
                    x = args[0]
                    B, T, D = x.shape
                    xf = x.float().reshape(B, T, n_heads, _hd).clone()
                    xf[:, :, _idx, :] = 0.0 if _mode == "zero" else _mv[_idx].view(1, 1, -1, _hd)
                    return (xf.reshape(B, T, D).to(x.dtype),) + args[1:]

                handles.append(slice_b.layers[loc].self_attn.o_proj.register_forward_pre_hook(_ablate_pre))
            return _eval_pipeline()
        finally:
            for h in handles:
                h.remove()

    ind_desc = sorted(slice_heads, key=lambda h: (-h["induction"], h["layer"], h["head"]))
    prev_desc = sorted(slice_heads, key=lambda h: (-h["prev_token"], h["layer"], h["head"]))

    ablations_res: dict[str, dict[str, Any]] = {}
    all_heads_res: dict[str, dict[str, float]] = {}
    for mode in ablation_modes:
        if mode not in ("zero", "mean"):
            raise ValueError(f"Unsupported ablation mode: {mode!r}")
        all_heads_res[mode] = _eval_ablate(slice_heads, mode)
        ablations_res[mode] = {}
        for k in valid_ks:
            top_ind = ind_desc[:k]
            top_prev = prev_desc[:k]
            # Combined top English PrevToken + Induction heads (interleaved/half-half without duplicates)
            picked = list(ind_desc[: (k + 1) // 2])
            seen = {(h["layer"], h["head"]) for h in picked}
            for h in prev_desc:
                if len(picked) >= k:
                    break
                if (h["layer"], h["head"]) not in seen:
                    picked.append(h)
                    seen.add((h["layer"], h["head"]))
            # If k==1, top_ind_plus_prev uses top combined score (induction + prev_token)
            if k == 1:
                comb_best = max(
                    slice_heads,
                    key=lambda h: (h["induction"] + h["prev_token"], -h["layer"], -h["head"]),
                )
                picked = [comb_best]

            groups = {
                "top_ind_plus_prev": picked,
                "top_induction": top_ind,
                "top_prev_token": top_prev,
            }
            k_out: dict[str, Any] = {
                gname: {
                    "per_length": _eval_ablate(glist, mode),
                    "heads": [[int(h["layer"]), int(h["head"])] for h in glist],
                }
                for gname, glist in groups.items()
            }

            excl = {(int(h["layer"]), int(h["head"])) for h in picked} | {
                (int(h["layer"]), int(h["head"])) for h in ind_desc[: max(8, k)]
            }
            draws: list[dict[str, float]] = []
            for d in range(n_rand_draws):
                rng = random.Random(derive_seed(f"exp8_ko::{seed}::{mode}::{k}::{d}"))
                rh = _sample_layer_entropy_matched(picked, slice_heads, excl, rng)
                draws.append(_eval_ablate(rh, mode))

            mean_d, std_d = {}, {}
            for L in eval_batches_by_len:
                lk = str(L)
                vals = [dr[lk] for dr in draws]
                mu = sum(vals) / len(vals)
                var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
                mean_d[lk] = float(mu)
                std_d[lk] = float(math.sqrt(var))

            k_out["random_draws"] = {
                "mean": mean_d,
                "std": std_d,
                "draws": draws,
            }
            ablations_res[mode][str(k)] = k_out

    return {
        "baseline": baseline,
        "all_heads": all_heads_res,
        "ablations": ablations_res,
        "ks": valid_ks,
        "n_rand_draws": int(n_rand_draws),
    }


@torch.no_grad()
def evaluate_rosetta_modes_and_controls(
    model_a: nn.Module,
    slice_b: nn.Module,
    split_a: int,
    split_b: int,
    rosetta_maps: dict[str, dict[str, Any]],
    task: Any,
    eval_lengths: Sequence[int],
    device: torch.device | str,
    model_b: nn.Module | None = None,
    rms_eng_b_in: float | None = None,
    slice_b_row_shuffle: nn.Module | None = None,
    english_probe_b: dict[str, Any] | None = None,
    n_eval: int = 256,
    batch_size: int = 32,
    eval_tag: str = "exp8_rosetta",
    knockout_ks: Sequence[int] = (1, 4, 8),
    knockout_rand_draws: int = 10,
    knockout_use_rms: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate zero-shot English Rosetta Stone teleportation modes, controls, and causal knockout.

    Expected keys in ``rosetta_maps``:
      - Required: ``"S_in"``, ``"S_mid"``, ``"S_out"`` (dicts with ``"S"``, ``"b"``, ``"mx"``, ``"my"``)
      - Optional controls:
        - ``"S_in_rand"``, ``"S_mid_rand"``, ``"S_out_rand"`` (auto-generated if omitted)
        - ``"S_in_perm"``, ``"S_mid_perm"``, ``"S_out_perm"`` (word-permuted Ridge maps)
        - ``"S_out_rs"`` (and optionally ``"S_mid_rs"``) for ``RowShuffle(B)``
    """
    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "bce")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    for req_key in ("S_in", "S_mid", "S_out"):
        if req_key not in rosetta_maps:
            raise KeyError(f"rosetta_maps missing required key {req_key!r}")

    S_in = rosetta_maps["S_in"]
    S_mid = rosetta_maps["S_mid"]
    S_out = rosetta_maps["S_out"]

    # Auto-build spectrum-matched random orthogonal maps if not explicitly passed
    S_in_rand = rosetta_maps.get("S_in_rand") or make_spectrum_matched_random_orthogonal_map(
        S_in["S"], S_in["mx"], S_in["my"], seed=derive_seed(f"rand_in::{seed}")
    )
    S_mid_rand = rosetta_maps.get("S_mid_rand") or make_spectrum_matched_random_orthogonal_map(
        S_mid["S"], S_mid["mx"], S_mid["my"], seed=derive_seed(f"rand_mid::{seed}")
    )
    S_out_rand = rosetta_maps.get("S_out_rand") or make_spectrum_matched_random_orthogonal_map(
        S_out["S"], S_out["mx"], S_out["my"], seed=derive_seed(f"rand_out::{seed}")
    )

    has_perm = all(k in rosetta_maps for k in ("S_in_perm", "S_mid_perm", "S_out_perm"))
    has_rs = slice_b_row_shuffle is not None and "S_out_rs" in rosetta_maps

    a_pre, _ = _split_backbone_halves(model_a.backbone, split_a)
    _, b_post = _split_backbone_halves(slice_b, split_b)
    b_post_rs = None
    if has_rs and "S_mid_rs" in rosetta_maps:
        _, b_post_rs = _split_backbone_halves(slice_b_row_shuffle, split_b)

    was_train_a = model_a.training
    model_a.eval()
    was_train_b = model_b.training if model_b is not None else False
    if model_b is not None:
        model_b.eval()

    # Pre-sample deterministic held-out batches per length
    eval_batches_by_len: dict[int, list[TaskBatch]] = {}
    for L in eval_lengths:
        L_int = int(L)
        n_b = max(1, math.ceil(n_eval / batch_size))
        eval_batches_by_len[L_int] = [
            task.sample(
                batch_size=min(batch_size, n_eval - bi * batch_size),
                length=L_int,
                seed=derive_seed(f"{eval_tag}::{task_id}::{L_int}::{bi}"),
            )
            for bi in range(n_b)
            if n_eval - bi * batch_size > 0
        ]

    modes_out: dict[str, dict[str, float]] = {}

    def _record(mode_name: str, L_int: int, val: float) -> None:
        modes_out.setdefault(mode_name, {})[str(L_int)] = float(val)

    try:
        for L_int, batches in eval_batches_by_len.items():
            sums: dict[str, float] = {}
            total_n = 0

            def _acc(name: str, preds: Tensor, raw_batch: TaskBatch) -> None:
                es, _ = _batch_task_error(preds, raw_batch, loss_kind, task)
                sums[name] = sums.get(name, 0.0) + es

            for raw in batches:
                bs = int(raw.inputs.shape[0])
                x_dev = raw.inputs.to(dev)

                # Encode once with Model A
                h_a_in = _encode_model_in(model_a, x_dev)
                h_a_mid = a_pre(h_a_in).float()
                h_a_out_intact = model_a.backbone(h_a_in).float()

                # Intact A
                _acc("intact_A", _decode_model_out(model_a, h_a_out_intact), raw)

                # Intact B (optional)
                if model_b is not None:
                    h_b_in_native = _encode_model_in(model_b, x_dev)
                    h_b_out_native = model_b.backbone(h_b_in_native).float()
                    _acc("intact_B", _decode_model_out(model_b, h_b_out_native), raw)

                # Mode 1a: A_pre -> S_mid(Eng) -> B_post -> S_out(Eng) -> W_out^A
                h_b_mid_1 = _apply_rosetta_map(h_a_mid, S_mid, dev, use_bias=True)
                h_b_out_1 = b_post(h_b_mid_1).float()
                h_a_out_1 = _apply_rosetta_map(h_b_out_1, S_out, dev, use_bias=True)
                _acc("mode1a", _decode_model_out(model_a, h_a_out_1), raw)

                # Mode 1b: A_pre -> S_mid(Eng) -> B_post -> W_out^B (optional)
                if model_b is not None:
                    _acc("mode1b", _decode_model_out(model_b, h_b_out_1), raw)

                # Mode 2 across {affine, linear} x {none, per_token_eng_rms}
                for map_kind, use_bias in (("affine", True), ("linear", False)):
                    h_b_in_2 = _apply_rosetta_map(h_a_in, S_in, dev, use_bias=use_bias)
                    # rms = none
                    h_b_out_2 = slice_b(h_b_in_2).float()
                    h_a_out_2 = _apply_rosetta_map(h_b_out_2, S_out, dev, use_bias=use_bias)
                    _acc(f"mode2_{map_kind}_none", _decode_model_out(model_a, h_a_out_2), raw)

                    # rms = per_token_eng_rms (if rms_eng_b_in provided)
                    if rms_eng_b_in is not None:
                        h_b_in_2_rms = _apply_per_token_rms(h_b_in_2, rms_eng_b_in)
                        h_b_out_2_rms = slice_b(h_b_in_2_rms).float()
                        h_a_out_2_rms = _apply_rosetta_map(h_b_out_2_rms, S_out, dev, use_bias=use_bias)
                        _acc(f"mode2_{map_kind}_rms", _decode_model_out(model_a, h_a_out_2_rms), raw)

                # Bypass controls
                # bypass_B: W_in^A -> S_in -> S_out -> W_out^A (no Slice_B)
                h_byp_b = _apply_rosetta_map(
                    _apply_rosetta_map(h_a_in, S_in, dev, use_bias=True), S_out, dev, use_bias=True
                )
                _acc("bypass_B", _decode_model_out(model_a, h_byp_b), raw)

                # bypass_A_pre: W_in^A -> S_mid -> B_post -> S_out -> W_out^A (no A_pre)
                h_byp_apre = _apply_rosetta_map(
                    b_post(_apply_rosetta_map(h_a_in, S_mid, dev, use_bias=True)).float(),
                    S_out,
                    dev,
                    use_bias=True,
                )
                _acc("bypass_A_pre", _decode_model_out(model_a, h_byp_apre), raw)

                # bypass_B_post: A_pre -> S_mid -> S_out -> W_out^A (no B_post)
                h_byp_bpost = _apply_rosetta_map(
                    _apply_rosetta_map(h_a_mid, S_mid, dev, use_bias=True), S_out, dev, use_bias=True
                )
                _acc("bypass_B_post", _decode_model_out(model_a, h_byp_bpost), raw)

                # Spectrum-matched random orthogonal S_rand controls
                h_1a_rand = _apply_rosetta_map(
                    b_post(_apply_rosetta_map(h_a_mid, S_mid_rand, dev, use_bias=True)).float(),
                    S_out_rand,
                    dev,
                    use_bias=True,
                )
                _acc("mode1a_S_rand", _decode_model_out(model_a, h_1a_rand), raw)

                h_2_rand = _apply_rosetta_map(
                    slice_b(_apply_rosetta_map(h_a_in, S_in_rand, dev, use_bias=True)).float(),
                    S_out_rand,
                    dev,
                    use_bias=True,
                )
                _acc("mode2_S_rand", _decode_model_out(model_a, h_2_rand), raw)

                # Word-permuted S controls
                if has_perm:
                    h_1a_perm = _apply_rosetta_map(
                        b_post(
                            _apply_rosetta_map(h_a_mid, rosetta_maps["S_mid_perm"], dev, use_bias=True)
                        ).float(),
                        rosetta_maps["S_out_perm"],
                        dev,
                        use_bias=True,
                    )
                    _acc("mode1a_word_perm", _decode_model_out(model_a, h_1a_perm), raw)

                    h_2_perm = _apply_rosetta_map(
                        slice_b(
                            _apply_rosetta_map(h_a_in, rosetta_maps["S_in_perm"], dev, use_bias=True)
                        ).float(),
                        rosetta_maps["S_out_perm"],
                        dev,
                        use_bias=True,
                    )
                    _acc("mode2_word_perm", _decode_model_out(model_a, h_2_perm), raw)

                # RowShuffle(B) control with refitted S_out_rs (and optional S_mid_rs)
                if has_rs:
                    assert slice_b_row_shuffle is not None
                    h_b_in_rs = _apply_rosetta_map(h_a_in, S_in, dev, use_bias=True)
                    h_b_out_rs = slice_b_row_shuffle(h_b_in_rs).float()
                    h_a_out_rs = _apply_rosetta_map(
                        h_b_out_rs, rosetta_maps["S_out_rs"], dev, use_bias=True
                    )
                    _acc("mode2_row_shuffle_B", _decode_model_out(model_a, h_a_out_rs), raw)

                    if b_post_rs is not None:
                        h_1a_rs = _apply_rosetta_map(
                            b_post_rs(
                                _apply_rosetta_map(h_a_mid, rosetta_maps["S_mid_rs"], dev, use_bias=True)
                            ).float(),
                            rosetta_maps["S_out_rs"],
                            dev,
                            use_bias=True,
                        )
                        _acc("mode1a_row_shuffle_B", _decode_model_out(model_a, h_1a_rs), raw)

                total_n += bs

            for mname, s_val in sums.items():
                _record(mname, L_int, s_val / max(total_n, 1))

        # Causal head knockout inside untrained target Model B
        head_knockout: dict[str, Any] | None = None
        if english_probe_b is not None:
            head_knockout = _run_teleported_head_knockout(
                model_a=model_a,
                slice_b=slice_b,
                S_in_map=S_in,
                S_out_map=S_out,
                english_probe_b=english_probe_b,
                eval_batches_by_len=eval_batches_by_len,
                task=task,
                loss_kind=loss_kind,
                device=dev,
                use_bias=True,
                rms_eng_b_in=rms_eng_b_in if knockout_use_rms else None,
                ks=knockout_ks,
                n_rand_draws=knockout_rand_draws,
                ablation_modes=("zero", "mean"),
                seed=seed,
            )
    finally:
        if was_train_a:
            model_a.train()
        if model_b is not None and was_train_b:
            model_b.train()

    return {
        "eval_lengths": [int(L) for L in eval_lengths],
        "n_eval": int(n_eval),
        "loss_kind": loss_kind,
        "modes": modes_out,
        "head_knockout_in_B": head_knockout,
    }
