"""Probe 2: Compositional Late -> Mid Plato-Relay.

Single-Vector Cross-Family Private Multi-Hop Context Teleport +
Same-First-Token Multi-Token Disambiguation +
Cross-Lingual Plato-Babel.

Mechanism:
  1. Donor model A reads a distractor-bearing private memo naming entity `e_1` among
     two same-relation distractors (`d_1, d_2`) without ever mentioning the 2nd-hop
     answer `e_2`. Donor emits a SINGLE late-layer residual state `h_A^(l_late)(t_ans)`
     at the final prompt token (ZERO tokens decoded!).
  2. A closed-form `fp64`-SVD Procrustes map `R_{late -> mid}` — fitted strictly on
     entity-disjoint `POOL_FIT` entities (verified with an explicit assertion against
     ALL entities and aliases in Benchmarks 1, 2, 3 and `POOL_VAL`) — maps `h_A^(l_late)(t_ans)`
     directly into frozen Recipient B's mid-stack entity-key space at layer `l_mid`.
  3. Injecting this single vector into frozen Recipient B running a benign same-relation
     2nd-hop host prompt causes Recipient B to output `e_2` in ONE forward pass — even on:
       - Benchmark 1 (`bench1_popqa_memo`): Distractor-heavy multi-sentence PopQA memos
         (including `recip_only_2hop_slice` where Donor DOES NOT KNOW `e_1 -> e_2`!),
       - Benchmark 2 (`bench2_same_first_token`): Multi-token entities sharing the EXACT
         SAME first word / Donor first token ID (crushing the 1-token `W_U` handoff ceiling!),
       - Benchmark 3 (`bench3_plato_babel`): Foreign-language memos (`fr`, `es`, `de`, `ru`, `ja`,
         including Cyrillic and Kanji/Katakana) mapped via the EXACT SAME English-fitted
         `R_{late -> mid}` into English 2nd-hop answers!

Baselines & Controls:
  - `plato_relay`            : `R_{late -> mid}` at VAL-selected `(l_late*, l_mid*)`
  - `late_to_l0_single_slot` : single-slot global Procrustes `R_{late -> L0}` into `embed_tokens`
                               (L0 embedding baseline distinct from multi-token whitened-prefix StateBridge)
  - `shuffled_l0`            : matched within-relation derangement null at `L0` (for `late_to_l0_single_slot` NetΔLP0)
  - `mid_doc_swap`           : `R_{mid_doc -> mid}` (oracle-located in-document mention at 0.35 depth)
  - `pca256`                 : top-256 PC truncation of `R_{late -> mid}`
  - `shuffled_r`             : within-relation entity derangement control (ZERO fixed points!)
  - `wu_1tok_handoff`        : 1-token `W_U` logit/text handoff baseline (`tok0_A` spliced into host slot)
  - `text_relay_5tok`        : 5-token decoded text handoff reference arm (Donor's first 5 tokens spliced into host slot)
  - `self_swap_ceiling`      : Recipient's own mid-layer `h_B^(l_mid*)(e_1)` injected into host

Supports Dense (`Qwen2.5-7B`, `Mistral-7B-v0.1`, `Meta-Llama-3.1-8B`) AND MoE
(`Qwen/Qwen3-30B-A3B`, `allenai/OLMoE-1B-7B-0924`) recipients via `inspect_model()`,
with `--sequential-models` for large 30B MoE single-GPU residency.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    grade_all_clean_modes,
    resolve_linalg_device,
)

# Cap BLAS/OpenMP/PyTorch CPU threads at startup to prevent high-vCPU futex thrashing.
configure_blas_threads(8)

from studies.keygraft.lib.align import (  # noqa: E402
    ProcrustesMap,
    fit_pca_procrustes,
    fit_procrustes,
    map_key,
)
from studies.keygraft.lib.cache import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
)
from studies.keygraft.lib.data import (  # noqa: E402
    AnswerTokenizationError,
    FactRecord,
    SubjectAlignmentError,
    are_answers_conflicting,
    assert_zero_subject_overlap,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    grade_top1_match,
    load_popqa_16_cloze,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
    render_template,
)
from studies.keygraft.lib.hooks import (  # noqa: E402
    ResidualCaptureHook,
    ResidualKeySwapHook,
    _ensure_adapter,
    _normalize_positions,
)
from studies.keygraft.lib.models import (  # noqa: E402
    ModelAdapter,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    run_startup_sanity,
)
from studies.keygraft.lib.stats import (  # noqa: E402
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.rapid_probes.curated_relay_benchmarks import (  # noqa: E402
    MEMO_ANCHOR_ENTITIES,
    RELAY_FIT_RELATIONS,
    RelayItem,
    assert_zero_relay_overlap,
    assign_benign_hosts,
    build_benchmark2_same_first_token,
    build_benchmark3_plato_babel,
    build_fit_memo_prompt,
    build_popqa_relay_items,
    select_disjoint_fit_records,
    tag_relay_ans_seen_in_fit,
)


# ---------------------------------------------------------------------------
# Constants: Depth Fractions & Decoding Budget
# ---------------------------------------------------------------------------

DONOR_LATE_FRACS: tuple[float, ...] = (0.50, 0.625, 0.75, 0.875, 0.9375)
DONOR_MID_DOC_FRAC: float = 0.35
RECIP_MID_FRACS: tuple[float, ...] = (0.25, 0.32, 0.39, 0.46, 0.54)
EVAL_MAX_NEW_TOKENS: int = 8


# ---------------------------------------------------------------------------
# Depth Resolution, Device & Model Loading Helpers
# ---------------------------------------------------------------------------


def resolve_depth_layers(
    n_layers: int,
    fracs: Sequence[float],
    *,
    max_layer_exclusive: int | None = None,
) -> list[int]:
    """Map depth fractions to unique sorted valid layer indices."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    hi = (n_layers - 1) if max_layer_exclusive is None else min(n_layers - 1, max_layer_exclusive - 1)
    hi = max(0, hi)
    layers: list[int] = []
    for f in fracs:
        idx = min(hi, max(0, int(round(float(f) * float(n_layers)))))
        if idx not in layers:
            layers.append(idx)
    return sorted(layers)


def resolve_compute_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return dev


def resolve_model_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_arg!r}; expected 'bfloat16' or 'float32'")


def _get_input_device(adapter: ModelAdapter) -> torch.device:
    if adapter.embed_tokens is not None and hasattr(adapter.embed_tokens, "weight"):
        return adapter.embed_tokens.weight.device
    try:
        return next(adapter.model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _model_accepts_kwarg(model: nn.Module, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == kwarg_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _free_model_memory(model: Any) -> None:
    """Release GPU VRAM and CPU RAM cleanly between sequential donor/recipient passes."""
    if isinstance(model, nn.Module) and not hasattr(model, "hf_device_map"):
        model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_hf_tokenizer_clean(model_id: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    if getattr(tok, "pad_token_id", None) is None:
        eos_id = getattr(tok, "eos_token_id", None)
        tok.pad_token_id = int(eos_id) if eos_id is not None else 0
    return tok


def load_hf_causal_lm_clean(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Load HF CausalLM supporting Dense (Llama/Qwen2.5/Mistral) and MoE (Qwen3-30B-A3B/OLMoE)."""
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    has_accelerate = importlib.util.find_spec("accelerate") is not None

    if device.type == "cuda":
        n_gpus = torch.cuda.device_count()
        dev_idx = device.index if device.index is not None else 0
        total_vram_gb = float(torch.cuda.get_device_properties(dev_idx).total_memory) / (1024.0 ** 3)
        use_auto_shard = n_gpus > 1 and total_vram_gb < 70.0
        if use_auto_shard and has_accelerate:
            print(
                f"  [loader] Loading {model_id} with device_map='auto' "
                f"(n_gpus={n_gpus}, gpu0_vram={total_vram_gb:.1f}GB, dtype={dtype})"
            )
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", **load_kwargs)
            model.eval()
            return model
        if has_accelerate:
            print(
                f"  [loader] Loading {model_id} onto {device} "
                f"(vram={total_vram_gb:.1f}GB, dtype={dtype})"
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map={"": str(device)}, **load_kwargs
            )
            model.eval()
            return model

    print(f"  [loader] Loading {model_id} onto {device} (dtype={dtype})")
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.to(device)
    model.eval()
    return model


def build_synthetic_models_and_tokenizers(
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> tuple[nn.Module, Any, nn.Module, Any]:
    """Build tiny CPU-fast synthetic Donor (Dense, d=32, L=16, BOS) & Recipient (MoE, d=40, L=16, BOS-less)."""
    from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer

    class _RelaySyntheticTokenizer(SyntheticSpaceTokenizer):
        def __init__(self, *, add_bos: bool, vocab_size: int = 2048) -> None:
            super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
            self.bos_token = "<bos>" if add_bos else None
            if not add_bos:
                self.bos_token_id = None  # type: ignore[assignment]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    donor_tok = _RelaySyntheticTokenizer(add_bos=True, vocab_size=2048)
    recip_tok = _RelaySyntheticTokenizer(add_bos=False, vocab_size=2048)

    donor_model = SyntheticCausalLM(
        vocab_size=2048,
        hidden_size=32,
        intermediate_size=64,
        num_layers=16,
        num_heads=4,
        is_moe=False,
        seed_tag=f"plato_relay_donor_s{seed}",
    ).to(device=device, dtype=dtype)
    recip_model = SyntheticCausalLM(
        vocab_size=2048,
        hidden_size=40,
        intermediate_size=80,
        num_layers=16,
        num_heads=4,
        is_moe=True,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag=f"plato_relay_recip_s{seed}",
    ).to(device=device, dtype=dtype)
    donor_model.eval()
    recip_model.eval()
    return donor_model, donor_tok, recip_model, recip_tok


# ---------------------------------------------------------------------------
# Strictly KV-Cache-Guarded fp32 Hooks (Mid-Layer & L0 Single-Slot)
# ---------------------------------------------------------------------------


class GuardedResidualKeySwapHook(ResidualKeySwapHook):
    """ResidualKeySwapHook with explicit `hidden.shape[1] > pos` KV-cache guard & telemetry.

    Guarantees patches fire ONLY on prompt prefill (`seq_len > max_pos` and never on
    `seq_len == 1` autoregressive decode steps). All injection math runs strictly in `fp32`.
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        z_hat_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
        *,
        site: str = "layer_output",
    ) -> None:
        super().__init__(
            model=model,
            layer_idx=layer_idx,
            z_hat_B=z_hat_B,
            positions=positions,
            all_pos=False,
            site=site,
            kv_cache_safe=True,
        )
        self.n_prefill_patches: int = 0
        self.n_decode_skips: int = 0

    def reset(self) -> None:
        super().reset()
        self.n_prefill_patches = 0
        self.n_decode_skips = 0

    def _apply_swap(self, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states [B, T, d], got shape {tuple(hs.shape)}")
        seq_len = int(hs.shape[1])
        max_p = self._max_nonneg_pos()
        # Strict KV-cache decode guard: NEVER touch seq_len == 1 decode or seq_len <= pos.
        if (seq_len == 1 and self._prefill_applied) or (max_p >= 0 and seq_len <= max_p):
            self.n_decode_skips += 1
            return hs
        out = super()._apply_swap(hs)
        self.n_prefill_patches += 1
        return out


class L0EmbeddingCaptureHook:
    """Capture fp32 `embed_tokens` output at selected token positions (for `late_to_l0_single_slot`)."""

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        *,
        to_cpu: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        if self.adapter.embed_tokens is None:
            raise ValueError(f"Model {self.adapter.arch} has no embed_tokens module for L0 capture")
        self.positions = positions
        self.to_cpu = bool(to_cpu)
        self.captured: torch.Tensor | None = None
        self._prefill_seen: bool = False
        self._handle: Any = None

    def set_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        self.positions = positions

    def clear(self) -> None:
        self.captured = None
        self._prefill_seen = False

    def attach(self) -> "L0EmbeddingCaptureHook":
        if self._handle is not None:
            raise RuntimeError("L0EmbeddingCaptureHook already attached")
        assert self.adapter.embed_tokens is not None

        def _post(mod: nn.Module, inp: Any, out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                return
            seq_len = int(hs.shape[1])
            if seq_len == 1 and self._prefill_seen:
                return
            self._prefill_seen = True
            x = hs.detach().float()
            if self.positions is not None:
                b_sz = int(x.shape[0])
                pos = _normalize_positions(self.positions, b_sz, seq_len, x.device)
                b_idx = torch.arange(b_sz, device=x.device)
                x = x[b_idx, pos]
            self.captured = x.cpu() if self.to_cpu else x

        self._handle = self.adapter.embed_tokens.register_forward_hook(_post)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "L0EmbeddingCaptureHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class L0EmbeddingSwapHook:
    """Single-slot L0 `embed_tokens` injection hook with strict KV-cache guard.

    Replaces `embed_tokens` output at `[b, pos[b]]` with `z_hat_B[b]` strictly in `fp32`
    and casts cleanly back to `out.dtype`. Never fires on `seq_len == 1` decode or `seq_len <= pos`.
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        z_hat_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        if self.adapter.embed_tokens is None:
            raise ValueError(f"Model {self.adapter.arch} has no embed_tokens module for L0 embedding swap")
        self.z_hat_B = z_hat_B.detach().float()
        self.positions = positions
        self._prefill_applied: bool = False
        self.n_prefill_patches: int = 0
        self.n_decode_skips: int = 0
        self._handle: Any = None

    def reset(self) -> None:
        self._prefill_applied = False
        self.n_prefill_patches = 0
        self.n_decode_skips = 0

    def _max_nonneg_pos(self) -> int:
        if isinstance(self.positions, int):
            return self.positions if self.positions >= 0 else -1
        if isinstance(self.positions, torch.Tensor):
            vals = self.positions.detach().cpu().reshape(-1).tolist()
        else:
            vals = [int(p) for p in self.positions]
        nonneg = [v for v in vals if v >= 0]
        return max(nonneg) if nonneg else -1

    def _apply_swap(self, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            raise ValueError(f"Expected 3D embeddings [B, T, d], got shape {tuple(hs.shape)}")
        b_sz, seq_len, d_b = hs.shape
        max_p = self._max_nonneg_pos()
        if (seq_len == 1 and self._prefill_applied) or (max_p >= 0 and seq_len <= max_p):
            self.n_decode_skips += 1
            return hs

        out_dtype = hs.dtype
        pos = _normalize_positions(self.positions, b_sz, seq_len, hs.device)
        z = self.z_hat_B.to(device=hs.device, dtype=torch.float32)
        if z.ndim == 1:
            if z.shape[0] != d_b:
                raise ValueError(f"L0 z_hat_B dim {z.shape[0]} != d_B {d_b}")
            z_ins = z.unsqueeze(0).expand(b_sz, d_b)
        elif z.ndim == 2 and z.shape == (b_sz, d_b):
            z_ins = z
        else:
            raise ValueError(f"L0 z_hat_B shape {tuple(z.shape)} incompatible with [B={b_sz}, d_B={d_b}]")

        hs_mod = hs.float().clone()
        b_idx = torch.arange(b_sz, device=hs.device)
        hs_mod[b_idx, pos] = z_ins
        self._prefill_applied = True
        self.n_prefill_patches += 1
        return hs_mod.to(out_dtype)

    def attach(self) -> "L0EmbeddingSwapHook":
        if self._handle is not None:
            raise RuntimeError("L0EmbeddingSwapHook already attached")
        assert self.adapter.embed_tokens is not None
        self.reset()

        def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                return (self._apply_swap(out[0]), *out[1:])
            return self._apply_swap(out)

        self._handle = self.adapter.embed_tokens.register_forward_hook(_post)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "L0EmbeddingSwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Within-Relation Zero-Fixed-Point Shuffled Procrustes Control
# ---------------------------------------------------------------------------


def build_within_relation_derangement(
    relations: Sequence[str],
    *,
    seed: int | str = 42,
) -> list[int]:
    """Deterministic within-relation permutation with ZERO fixed points (`perm[i] != i`).

    Uses Sattolo's single-cycle algorithm inside every relation block of size >= 2.
    """
    n = len(relations)
    if n < 2:
        raise ValueError(f"Need at least 2 rows for derangement, got {n}")
    rng = np.random.default_rng(sha256_seed("within_rel_derangement", seed, n))
    by_rel: dict[str, list[int]] = defaultdict(list)
    for idx, rel in enumerate(relations):
        by_rel[str(rel)].append(idx)

    perm = list(range(n))
    singletons: list[int] = []
    for rel in sorted(by_rel.keys()):
        idxs = list(by_rel[rel])
        if len(idxs) == 1:
            singletons.append(idxs[0])
            continue
        # Sattolo's algorithm: guaranteed single cycle -> zero fixed points.
        cyc = list(idxs)
        for i in range(len(cyc) - 1, 0, -1):
            j = int(rng.integers(0, i))
            cyc[i], cyc[j] = cyc[j], cyc[i]
        for orig_i, mapped_i in zip(idxs, cyc):
            perm[orig_i] = mapped_i

    if len(singletons) >= 2:
        cyc = list(singletons)
        for i in range(len(cyc) - 1, 0, -1):
            j = int(rng.integers(0, i))
            cyc[i], cyc[j] = cyc[j], cyc[i]
        for orig_i, mapped_i in zip(singletons, cyc):
            perm[orig_i] = mapped_i
    elif len(singletons) == 1:
        s0 = singletons[0]
        other = 0 if s0 != 0 else 1
        perm[s0], perm[other] = perm[other], s0

    # Strict explicit invariant checks (never stripped by python -O).
    if sorted(perm) != list(range(n)):
        raise AssertionError("Derangement is not a valid bijection")
    n_fixed = sum(1 for i, p in enumerate(perm) if i == p)
    if n_fixed != 0:
        raise AssertionError(f"Within-relation derangement has {n_fixed} fixed points (expected 0)")
    return perm


def fit_within_relation_shuffled_procrustes(
    Z_A: torch.Tensor,
    Z_B: torch.Tensor,
    relations: Sequence[str],
    *,
    seed: int | str = 42,
    device: str | torch.device | None = None,
) -> ProcrustesMap:
    """Fit `fp64`-SVD Procrustes after within-relation zero-fixed-point entity permutation."""
    perm = build_within_relation_derangement(relations, seed=seed)
    n_same_rel = sum(1 for i, p in enumerate(perm) if relations[i] == relations[p])
    idx_t = torch.tensor(perm, dtype=torch.long, device=Z_B.device)
    m = fit_procrustes(
        Z_A,
        Z_B.index_select(0, idx_t),
        device=device,
        truncate_to_sample_rank=True,
    ).to("cpu")
    m.kind = "shuffled_within_rel_derangement"
    m.metadata["seed"] = seed
    m.metadata["n_fixed_points"] = 0
    m.metadata["within_relation_frac"] = float(n_same_rel / max(1, len(relations)))
    return m


# ---------------------------------------------------------------------------
# Recipient 3-Shot Cloze Prompt Builder (Zero Answer Leakage)
# ---------------------------------------------------------------------------


def build_3shot_cloze_prompt_for_entity(
    relation: str,
    subject: str,
    fit_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    *,
    forbidden_answers: Sequence[str] = (),
    soft_forbidden_answers: Sequence[str] = (),
    forbidden_subjects: Sequence[str] = (),
    template: str = "T0",
    n_shots: int = 3,
    seed_tag: str = "plato_relay_icl_v1",
) -> tuple[str, tuple[int, int]]:
    """Build a deterministic 3-shot cloze prompt for `subject` using strictly `POOL_FIT` exemplars.

    Returns `(prompt, (c0, c1))` pointing directly to the query `subject` on the final line.
    Guarantees NO exemplar shares a subject with `subject`/`forbidden_subjects` or conflicts
    with `forbidden_answers`, and also excludes `soft_forbidden_answers` (e.g., distractor e2s)
    whenever >= `n_shots` exemplars remain.
    """
    pool = list(fit_pool_by_rel.get(relation, ()))
    if len(pool) < n_shots:
        raise ValueError(
            f"Insufficient POOL_FIT exemplars for relation={relation!r}: need {n_shots}, have {len(pool)}"
        )

    forb_subj_norms = {normalize_text_nfkc(subject)} | {normalize_text_nfkc(s) for s in forbidden_subjects}
    ordered = sorted(
        pool,
        key=lambda ex: hashlib.sha256(f"{seed_tag}|{relation}|{ex.fact_id}".encode("utf-8")).hexdigest(),
    )

    all_forb_pass1 = list(forbidden_answers) + list(soft_forbidden_answers)
    selected: list[FactRecord] = []
    # Pass 1: distinct answers non-conflicting with forbidden_answers + soft_forbidden_answers.
    for ex in ordered:
        if ex.split != "POOL_FIT":
            raise AssertionError(f"Non-POOL_FIT exemplar in ICL pool: {ex.fact_id!r}")
        if normalize_text_nfkc(ex.subj) in forb_subj_norms:
            continue
        if all_forb_pass1 and are_answers_conflicting(ex.possible_answers, all_forb_pass1):
            continue
        if any(are_answers_conflicting(ex.possible_answers, prev.possible_answers) for prev in selected):
            continue
        selected.append(ex)
        if len(selected) == n_shots:
            break

    # Pass 2: relax inter-exemplar distinctness while still forbidding both hard & soft answers.
    if len(selected) < n_shots:
        chosen_ids = {ex.fact_id for ex in selected}
        for ex in ordered:
            if ex.fact_id in chosen_ids or normalize_text_nfkc(ex.subj) in forb_subj_norms:
                continue
            if all_forb_pass1 and are_answers_conflicting(ex.possible_answers, all_forb_pass1):
                continue
            selected.append(ex)
            chosen_ids.add(ex.fact_id)
            if len(selected) == n_shots:
                break

    # Pass 3: relax soft_forbidden_answers ONLY if low-cardinality pool ran out (NEVER relax forbidden_answers).
    if len(selected) < n_shots and soft_forbidden_answers:
        chosen_ids = {ex.fact_id for ex in selected}
        for ex in ordered:
            if ex.fact_id in chosen_ids or normalize_text_nfkc(ex.subj) in forb_subj_norms:
                continue
            if forbidden_answers and are_answers_conflicting(ex.possible_answers, forbidden_answers):
                continue
            selected.append(ex)
            chosen_ids.add(ex.fact_id)
            if len(selected) == n_shots:
                break

    if len(selected) < n_shots:
        raise ValueError(
            f"Could not select {n_shots} non-conflicting POOL_FIT exemplars for "
            f"relation={relation!r}, subject={subject!r} (found {len(selected)})"
        )

    lines = [f"{ex.get_prompt_and_span(template)[0]} {ex.obj}" for ex in selected]
    pi = render_template(relation, subject, template)
    prefix_block = "\n".join(lines) + "\n"
    full_prompt = prefix_block + pi.prompt
    c0 = len(prefix_block) + pi.char_span[0]
    c1 = len(prefix_block) + pi.char_span[1]
    if full_prompt[c0:c1] != pi.subject:
        raise AssertionError(f"3-shot cloze span mismatch: {full_prompt[c0:c1]!r} != {pi.subject!r}")
    if full_prompt != full_prompt.rstrip():
        raise AssertionError(f"3-shot cloze prompt has trailing whitespace: {full_prompt!r}")
    return full_prompt, (c0, c1)


# ---------------------------------------------------------------------------
# Batched Extraction, Direct Unembedding Audit & Hooked Evaluation
# ---------------------------------------------------------------------------


def _extract_logits_from_output(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported model output type: {type(out)}")


def _forward_with_optional_kwargs(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    use_cache: bool = False,
    past_key_values: Any = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if attention_mask is not None and _model_accepts_kwarg(model, "attention_mask"):
        kwargs["attention_mask"] = attention_mask
    if past_key_values is not None and _model_accepts_kwarg(model, "past_key_values"):
        kwargs["past_key_values"] = past_key_values
    if _model_accepts_kwarg(model, "use_cache"):
        kwargs["use_cache"] = use_cache
    if kwargs:
        return model(input_ids=input_ids, **kwargs)
    return model(input_ids)


@torch.no_grad()
def extract_donor_memo_states(
    donor_model: nn.Module,
    donor_tok: Any,
    prompts: Sequence[str],
    p_in_doc_positions: Sequence[int],
    *,
    late_layers: Sequence[int],
    mid_doc_layer: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single-pass fp32 extraction of Donor `h_A^(l_late)(t_ans)`, `h_A^(l_mid_doc)(p_in_doc)`, and `tok0_A`."""
    adapter = _ensure_adapter(donor_model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(donor_tok, "pad_token_id", 0) or 0)

    n = len(prompts)
    if n == 0:
        raise ValueError("extract_donor_memo_states received empty prompts")
    if len(p_in_doc_positions) != n:
        raise ValueError("prompts and p_in_doc_positions length mismatch")

    encoded: list[list[int]] = [
        list(donor_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts
    ]

    late_chunks: dict[int, list[torch.Tensor]] = {int(l): [] for l in late_layers}
    mid_doc_chunks: list[torch.Tensor] = []
    tok0_ids: list[int] = []
    tok0_strs: list[str] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_ids = encoded[start:end]
        b_sz = len(batch_ids)
        orig_lens = [len(ids) for ids in batch_ids]
        max_len = max(orig_lens)

        # Right-padding with explicit attention_mask: positions 0..orig_len-1 are causally invariant.
        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        t_ans_pos = [ln - 1 for ln in orig_lens]
        in_doc_pos = [int(p_in_doc_positions[start + bi]) for bi in range(b_sz)]

        cap_late = ResidualCaptureHook(
            adapter, layers=late_layers, site="layer_output", positions=t_ans_pos, to_cpu=True
        )
        cap_mid = ResidualCaptureHook(
            adapter, layers=[mid_doc_layer], site="layer_output", positions=in_doc_pos, to_cpu=True
        )
        with cap_late, cap_mid:
            out = _forward_with_optional_kwargs(donor_model, inp, attention_mask=attn, use_cache=False)
            logits = _extract_logits_from_output(out)

        b_idx = torch.arange(b_sz, device=logits.device)
        pos_t = torch.tensor(t_ans_pos, dtype=torch.long, device=logits.device)
        last_logits = logits[b_idx, pos_t, :].float()
        top1 = torch.argmax(last_logits, dim=-1).cpu().tolist()
        for tid in top1:
            t_int = int(tid)
            tok0_ids.append(t_int)
            tok0_strs.append(
                donor_tok.decode([t_int], skip_special_tokens=True) if hasattr(donor_tok, "decode") else str(t_int)
            )

        for l_idx in late_layers:
            late_chunks[int(l_idx)].append(cap_late.captured[int(l_idx)].float().cpu())
        mid_doc_chunks.append(cap_mid.captured[int(mid_doc_layer)].float().cpu())

    h_late = {int(l): torch.cat(chunks, dim=0) for l, chunks in late_chunks.items()}
    h_mid_doc = torch.cat(mid_doc_chunks, dim=0)
    return {
        "h_late": h_late,
        "h_mid_doc": h_mid_doc,
        "tok0_ids": tok0_ids,
        "tok0_strs": tok0_strs,
    }


@torch.no_grad()
def extract_recipient_subj_states(
    recip_model: nn.Module,
    recip_tok: Any,
    prompts: Sequence[str],
    p_subj_positions: Sequence[int],
    *,
    mid_layers: Sequence[int],
    capture_l0: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single-pass fp32 extraction of Recipient `h_B^(l_mid)(p_subj)` and optional `L0` embedding state."""
    adapter = _ensure_adapter(recip_model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(recip_tok, "pad_token_id", 0) or 0)

    n = len(prompts)
    if n == 0:
        raise ValueError("extract_recipient_subj_states received empty prompts")
    if len(p_subj_positions) != n:
        raise ValueError("prompts and p_subj_positions length mismatch")

    encoded: list[list[int]] = [
        list(recip_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts
    ]

    mid_chunks: dict[int, list[torch.Tensor]] = {int(l): [] for l in mid_layers}
    l0_chunks: list[torch.Tensor] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_ids = encoded[start:end]
        b_sz = len(batch_ids)
        orig_lens = [len(ids) for ids in batch_ids]
        max_len = max(orig_lens)

        inp = torch.full((b_sz, max_len), pad_id, dtype=torch.long, device=in_dev)
        attn = torch.zeros((b_sz, max_len), dtype=torch.long, device=in_dev)
        for bi, ids in enumerate(batch_ids):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            attn[bi, : len(ids)] = 1

        pos_chunk = [int(p_subj_positions[start + bi]) for bi in range(b_sz)]
        cap_mid = ResidualCaptureHook(
            adapter, layers=mid_layers, site="layer_output", positions=pos_chunk, to_cpu=True
        )
        if capture_l0:
            cap_l0 = L0EmbeddingCaptureHook(adapter, positions=pos_chunk, to_cpu=True)
            with cap_mid, cap_l0:
                _forward_with_optional_kwargs(recip_model, inp, attention_mask=attn, use_cache=False)
            assert cap_l0.captured is not None
            l0_chunks.append(cap_l0.captured.float().cpu())
        else:
            with cap_mid:
                _forward_with_optional_kwargs(recip_model, inp, attention_mask=attn, use_cache=False)

        for l_idx in mid_layers:
            mid_chunks[int(l_idx)].append(cap_mid.captured[int(l_idx)].float().cpu())

    out: dict[str, Any] = {
        "h_mid": {int(l): torch.cat(chunks, dim=0) for l, chunks in mid_chunks.items()},
    }
    if capture_l0:
        out["h_l0"] = torch.cat(l0_chunks, dim=0)
    return out


def _first_token_ids_for_aliases(
    tokenizer: Any,
    aliases: Sequence[str],
    *,
    prompt: str | None = None,
) -> list[int]:
    """Collect valid first-token IDs for an entity/answer alias set across leading-space & case forms."""
    ids_set: set[int] = set()
    for ans in aliases:
        a = str(ans).strip()
        if not a:
            continue
        variants = {a, a.lower(), a.capitalize()}
        for v in variants:
            if prompt is not None:
                try:
                    _, a_ids = compute_teacher_forced_answer_ids(tokenizer, prompt, v, add_special_tokens=True)
                    ids_set.add(int(a_ids[0]))
                except AnswerTokenizationError:
                    pass
            for pre in (" ", ""):
                toks = tokenizer(f"{pre}{v}", add_special_tokens=False)["input_ids"]
                if toks:
                    ids_set.add(int(toks[0]))
    return sorted(ids_set)


@torch.no_grad()
def compute_direct_unembedding_audit(
    model: nn.Module,
    tokenizer: Any,
    vectors: torch.Tensor,
    e1_alias_lists: Sequence[Sequence[str]],
    e2_alias_lists: Sequence[Sequence[str]],
    *,
    prompts: Sequence[str] | None = None,
    batch_size: int = 32,
) -> dict[str, list[float | int]]:
    """Project vectors directly through `final_norm` + `lm_head` in fp32 to audit e_1 vs e_2 leakage."""
    adapter = _ensure_adapter(model)
    if adapter.lm_head is None or not hasattr(adapter.lm_head, "weight"):
        raise ValueError(f"Model {adapter.arch} has no lm_head for direct unembedding audit")

    n = int(vectors.shape[0])
    if len(e1_alias_lists) != n or len(e2_alias_lists) != n:
        raise ValueError("Vector count mismatch in compute_direct_unembedding_audit")

    w_u = adapter.lm_head.weight.detach()
    b_u = adapter.lm_head.bias.detach() if getattr(adapter.lm_head, "bias", None) is not None else None
    lm_dev = w_u.device
    vocab_size = int(w_u.shape[0])

    if adapter.final_norm is not None:
        gamma_f, eps_f, _ = get_effective_rmsnorm_weight_fp32(adapter.final_norm)
        gamma_f = gamma_f.to(device=lm_dev, dtype=torch.float32)
    else:
        gamma_f = torch.ones(int(w_u.shape[1]), device=lm_dev, dtype=torch.float32)
        eps_f = 1e-6

    q_e1: list[float] = []
    q_e2: list[float] = []
    r_e1: list[int] = []
    r_e2: list[int] = []
    vocab_chunk = 32768

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        z_chunk = vectors[start:end].to(device=lm_dev, dtype=torch.float32)
        z_norm = apply_rmsnorm_fp32(z_chunk, gamma_f, eps_f)
        # Vocab-chunked fp32 projection keeps peak extra VRAM <512MB even on 152K-vocab 30B MoE models.
        logit_parts: list[torch.Tensor] = []
        for v0 in range(0, vocab_size, vocab_chunk):
            v1 = min(vocab_size, v0 + vocab_chunk)
            w_slice = w_u[v0:v1].float()
            b_slice = b_u[v0:v1].float() if b_u is not None else None
            logit_parts.append(F.linear(z_norm, w_slice, b_slice))
        logits = torch.cat(logit_parts, dim=-1)  # [B, V] fp32
        probs = F.softmax(logits, dim=-1)

        for bi in range(end - start):
            gi = start + bi
            p_str = prompts[gi] if prompts is not None else None
            row_logits = logits[bi]
            row_probs = probs[bi]

            ids1 = [t for t in _first_token_ids_for_aliases(tokenizer, e1_alias_lists[gi], prompt=p_str) if 0 <= t < vocab_size]
            ids2 = [t for t in _first_token_ids_for_aliases(tokenizer, e2_alias_lists[gi], prompt=p_str) if 0 <= t < vocab_size]

            if ids1:
                idx1 = torch.tensor(ids1, dtype=torch.long, device=lm_dev)
                p1 = float(min(1.0, row_probs[idx1].sum().item()))
                best_logit1 = float(row_logits[idx1].max().item())
                rk1 = int((row_logits > best_logit1).sum().item()) + 1
            else:
                p1, rk1 = 0.0, vocab_size

            if ids2:
                idx2 = torch.tensor(ids2, dtype=torch.long, device=lm_dev)
                p2 = float(min(1.0, row_probs[idx2].sum().item()))
                best_logit2 = float(row_logits[idx2].max().item())
                rk2 = int((row_logits > best_logit2).sum().item()) + 1
            else:
                p2, rk2 = 0.0, vocab_size

            q_e1.append(p1)
            q_e2.append(p2)
            r_e1.append(rk1)
            r_e2.append(rk2)

    return {
        "q_direct_e1": q_e1,
        "q_direct_e2": q_e2,
        "rank_direct_e1": r_e1,
        "rank_direct_e2": r_e2,
    }


@torch.no_grad()
def greedy_decode_unhooked_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Equal-length bucketed KV-cached greedy decoding (zero padding shifts, fp32 argmax)."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    use_kv = _model_accepts_kwarg(model, "use_cache") and _model_accepts_kwarg(model, "past_key_values")

    n = len(prompts)
    prompt_id_lists = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, ids in enumerate(prompt_id_lists):
        by_len[len(ids)].append(idx)

    results: list[dict[str, Any]] = [{} for _ in range(n)]
    for _, indices in by_len.items():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            cur = torch.tensor([prompt_id_lists[i] for i in chunk], dtype=torch.long, device=in_dev)
            gen_cols: list[torch.Tensor] = []
            past_kv = None

            for step in range(max_new_tokens):
                if use_kv and past_kv is not None:
                    out = _forward_with_optional_kwargs(
                        model, cur[:, -1:], use_cache=True, past_key_values=past_kv
                    )
                else:
                    out = _forward_with_optional_kwargs(model, cur, use_cache=use_kv)
                logits = _extract_logits_from_output(out)
                past_kv = getattr(out, "past_key_values", None) if use_kv else None
                next_tok = torch.argmax(logits[:, -1, :].float(), dim=-1)
                gen_cols.append(next_tok.cpu())
                cur = torch.cat([cur, next_tok.to(cur.device).unsqueeze(-1)], dim=-1)

            gen_mat = torch.stack(gen_cols, dim=1).tolist()
            for bi, orig_idx in enumerate(chunk):
                g_ids = [int(t) for t in gen_mat[bi]]
                g_text = (
                    tokenizer.decode(g_ids, skip_special_tokens=True)
                    if hasattr(tokenizer, "decode")
                    else " ".join(str(t) for t in g_ids)
                )
                t0 = g_ids[0]
                t0_str = tokenizer.decode([t0], skip_special_tokens=True) if hasattr(tokenizer, "decode") else str(t0)
                results[orig_idx] = {
                    "top1_id": t0,
                    "top1_str": t0_str,
                    "gen_ids": g_ids,
                    "gen_text": g_text,
                }
    return results


@torch.no_grad()
def evaluate_recipient_arm(
    recip_model: nn.Module,
    recip_tok: Any,
    prompts: Sequence[str],
    p_subj_positions: Sequence[int] | None,
    gold_answers: Sequence[str],
    gold_alias_lists: Sequence[Sequence[str]],
    *,
    hook_factory: Callable[[list[int], list[int]], Any] | None = None,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    batch_size: int = 16,
    compute_full_logp: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate one Recipient arm (unhooked, mid-layer swap, or L0 single-slot swap) in fp32.

    Uses equal-length bucketing (zero padding shift!) with KV-cached greedy decoding when
    supported (hooks are strictly guarded against `seq_len == 1` decode steps and explicitly
    asserted to fire on prefill!).
    """
    adapter = _ensure_adapter(recip_model)
    in_dev = _get_input_device(adapter)
    use_kv = _model_accepts_kwarg(recip_model, "use_cache") and _model_accepts_kwarg(recip_model, "past_key_values")

    n = len(prompts)
    if n == 0:
        return []
    prompt_id_lists: list[list[int]] = []
    gold_ans_id_lists: list[list[int]] = []
    for p, ans in zip(prompts, gold_answers):
        try:
            p_ids, a_ids = compute_teacher_forced_answer_ids(recip_tok, p, ans, add_special_tokens=True)
        except AnswerTokenizationError:
            p_ids = list(recip_tok(p, add_special_tokens=True)["input_ids"])
            a_ids = list(recip_tok(f" {ans.strip()}", add_special_tokens=False)["input_ids"])
            if not a_ids:
                a_ids = list(recip_tok(ans.strip(), add_special_tokens=False)["input_ids"])
            if not a_ids:
                raise AnswerTokenizationError(
                    f"Answer {ans!r} tokenized to 0 tokens for prompt {p!r}"
                )
        prompt_id_lists.append(p_ids)
        gold_ans_id_lists.append(a_ids)

    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, p_ids in enumerate(prompt_id_lists):
        by_len[len(p_ids)].append(idx)

    out_rows: list[dict[str, Any]] = [{} for _ in range(n)]

    for _, indices in by_len.items():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            cur = torch.tensor([prompt_id_lists[i] for i in chunk], dtype=torch.long, device=in_dev)
            pos_chunk = [int(p_subj_positions[i]) for i in chunk] if p_subj_positions is not None else []
            hook = hook_factory(chunk, pos_chunk) if hook_factory is not None else None

            gen_cols: list[torch.Tensor] = []
            lp0_vals: list[float] = []
            past_kv = None

            if hook is not None:
                hook.attach()
            try:
                for step in range(max_new_tokens):
                    if use_kv and past_kv is not None:
                        out = _forward_with_optional_kwargs(
                            recip_model, cur[:, -1:], use_cache=True, past_key_values=past_kv
                        )
                    else:
                        out = _forward_with_optional_kwargs(recip_model, cur, use_cache=use_kv)
                    logits = _extract_logits_from_output(out)
                    past_kv = getattr(out, "past_key_values", None) if use_kv else None
                    next_logits = logits[:, -1, :].float()
                    if step == 0:
                        log_probs_0 = F.log_softmax(next_logits, dim=-1)
                        for bi, orig_idx in enumerate(chunk):
                            tok_t = int(gold_ans_id_lists[orig_idx][0])
                            lp0_vals.append(float(log_probs_0[bi, tok_t].item()))
                    next_tok = torch.argmax(next_logits, dim=-1)
                    gen_cols.append(next_tok.cpu())
                    cur = torch.cat([cur, next_tok.to(cur.device).unsqueeze(-1)], dim=-1)
            finally:
                if hook is not None:
                    hook.remove()

            if hook is not None and getattr(hook, "n_prefill_patches", 0) <= 0:
                raise RuntimeError(
                    f"Silent hook failure: {type(hook).__name__} recorded n_prefill_patches=0 "
                    f"on chunk of size {len(chunk)} (positions={pos_chunk})"
                )

            gen_mat = torch.stack(gen_cols, dim=1).tolist()

            # Teacher-forced full multi-token answer log-prob (only needs extra pass if len(a_ids) > 1).
            lp_full_sums: list[float] = list(lp0_vals)
            lp_full_norms: list[float] = list(lp0_vals)
            if compute_full_logp:
                multi_by_alen: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for bi, orig_idx in enumerate(chunk):
                    if len(gold_ans_id_lists[orig_idx]) > 1:
                        multi_by_alen[len(gold_ans_id_lists[orig_idx])].append((bi, orig_idx))
                for a_len, pairs in multi_by_alen.items():
                    sub_orig = [p[1] for p in pairs]
                    sub_pos = [int(p_subj_positions[oi]) for oi in sub_orig] if p_subj_positions is not None else []
                    seqs = [prompt_id_lists[oi] + gold_ans_id_lists[oi] for oi in sub_orig]
                    p_len = len(prompt_id_lists[sub_orig[0]])
                    inp_tf = torch.tensor(seqs, dtype=torch.long, device=in_dev)
                    sub_hook = hook_factory(sub_orig, sub_pos) if hook_factory is not None else None
                    if sub_hook is not None:
                        sub_hook.attach()
                    try:
                        out_tf = _forward_with_optional_kwargs(recip_model, inp_tf, use_cache=False)
                        logits_tf = _extract_logits_from_output(out_tf)
                    finally:
                        if sub_hook is not None:
                            sub_hook.remove()
                    if sub_hook is not None and getattr(sub_hook, "n_prefill_patches", 0) <= 0:
                        raise RuntimeError(
                            f"Silent hook failure in teacher-forced pass: {type(sub_hook).__name__} "
                            f"recorded n_prefill_patches=0 (positions={sub_pos})"
                        )
                    pred_logits = logits_tf[:, p_len - 1 : p_len + a_len - 1, :].float()
                    lp_tf = F.log_softmax(pred_logits, dim=-1)
                    targets = inp_tf[:, p_len : p_len + a_len].to(lp_tf.device)
                    tok_lp = lp_tf.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1).cpu().tolist()
                    for (bi, _), s_val in zip(pairs, tok_lp):
                        lp_full_sums[bi] = float(s_val)
                        lp_full_norms[bi] = float(s_val) / float(a_len)

            for bi, orig_idx in enumerate(chunk):
                g_ids = [int(t) for t in gen_mat[bi]]
                t0 = g_ids[0]
                g_text = (
                    recip_tok.decode(g_ids, skip_special_tokens=True)
                    if hasattr(recip_tok, "decode")
                    else " ".join(str(t) for t in g_ids)
                )
                t0_str = recip_tok.decode([t0], skip_special_tokens=True) if hasattr(recip_tok, "decode") else str(t0)
                modes = grade_all_clean_modes(g_text, gold_answers[orig_idx], gold_alias_lists[orig_idx])
                acc_top1 = grade_top1_match(
                    recip_tok,
                    t0,
                    prompts[orig_idx],
                    gold_alias_lists[orig_idx],
                    add_special_tokens=True,
                )
                out_rows[orig_idx] = {
                    "top1_id": t0,
                    "top1_str": t0_str,
                    "gen_ids": g_ids,
                    "gen_text": g_text,
                    "acc_top1": bool(acc_top1),
                    "acc_modes": modes,
                    "acc_hop2": bool(modes["clean_no_bcd"]),
                    "lp0": float(lp0_vals[bi]),
                    "lp_full_sum": float(lp_full_sums[bi]),
                    "lp_full_norm": float(lp_full_norms[bi]),
                    "n_ans_tokens": len(gold_ans_id_lists[orig_idx]),
                }
    return out_rows


# ---------------------------------------------------------------------------
# Summary Metrics, Statistical Tests & Strict JSON Finiteness Audit
# ---------------------------------------------------------------------------


def grade_donor_entity_match(gen_text: str, aliases: Sequence[str], *, language: str = "en") -> bool:
    """Grade Donor's hop-1 extracted entity cleanly across Latin, Cyrillic, and Japanese scripts."""
    if grade_multi_match(gen_text, aliases):
        return True
    if language == "ja":
        # Normalize CJK sentence-ending punctuation & copula boundaries for Japanese generations.
        cleaned = (
            str(gen_text)
            .replace("。", ".")
            .replace("、", ",")
            .replace("！", "!")
            .replace("？", "?")
            .replace("「", "")
            .replace("」", "")
        )
        if grade_multi_match(cleaned, aliases):
            return True
        stripped = cleaned.strip()
        for a in aliases:
            a_c = str(a).strip()
            if a_c and stripped.startswith(a_c):
                tail = stripped[len(a_c) :]
                if tail == "" or tail.startswith(("です", ".", ",", "!", "?", ":", ";", "\n", "\r", " ", "\t")):
                    return True
    return False


def _safe_mean(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite float detected in _safe_mean")
    return float(arr.mean())


def _safe_median(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite float detected in _safe_median")
    return float(np.median(arr))


def _safe_mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    if len(a) == 0:
        return {"available": False, "n": 0}
    res = mcnemar_exact([int(bool(x)) for x in a], [int(bool(x)) for x in b])
    # Guard inf odds_ratio for strict JSON (allow_nan=False).
    or_val = res["odds_ratio"]
    if isinstance(or_val, float) and not math.isfinite(or_val):
        res["odds_ratio"] = None
        res["odds_ratio_is_inf"] = True
    else:
        res["odds_ratio_is_inf"] = False
    res["available"] = True
    return res


def _safe_bootstrap(
    x: Sequence[float],
    y: Sequence[float] | None = None,
    *,
    clusters: Sequence[Any] | None = None,
    strata: Sequence[Any] | None = None,
    n_boot: int = 2000,
    seed: Any = "plato_relay_boot",
) -> dict[str, Any]:
    if len(x) < 2:
        return {"available": False, "n": len(x)}
    eff_strata = strata
    if strata is not None:
        # Avoid zero-variance singleton strata on tiny sub-slices (e.g. per-template / per-lang).
        by_s: dict[Any, set[Any]] = defaultdict(set)
        for i, s_val in enumerate(strata):
            c_val = clusters[i] if clusters is not None else i
            by_s[s_val].add(c_val)
        if any(len(cset) < 2 for cset in by_s.values()):
            eff_strata = None
    eff_clusters = clusters
    if eff_clusters is not None and len(set(eff_clusters)) < 2:
        eff_clusters = None
    res = paired_bootstrap_ci(
        x=x,
        y=y,
        n_boot=n_boot,
        seed=seed,
        clusters=eff_clusters,
        strata=eff_strata,
    )
    res["available"] = True
    res["stratified"] = eff_strata is not None
    return res


def assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Inf floats anywhere in output payload."""
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise AssertionError(f"Non-finite float {obj!r} found at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nan_inf(v, f"{path}[{i}]")


def summarize_benchmark_slice(
    rows: Sequence[Mapping[str, Any]],
    arm_names: Sequence[str],
    *,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute complete arm metrics, distractor confusion, and paired significance on a row slice."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "arms": {}, "comparisons": {}}

    clusters = [normalize_text_nfkc(str(r["answer_e2"])) for r in rows]
    strata = [str(r["relation"]) for r in rows]

    arm_stats: dict[str, Any] = {}
    for arm in arm_names:
        arm_recs = [r["arms"][arm] for r in rows]
        acc_clean = [1.0 if a["acc_hop2"] else 0.0 for a in arm_recs]
        acc_raw = [1.0 if a["acc_modes"]["raw"] else 0.0 for a in arm_recs]
        acc_obj = [1.0 if a["acc_modes"]["obj_only"] else 0.0 for a in arm_recs]
        acc_top1 = [1.0 if a["acc_top1"] else 0.0 for a in arm_recs]
        lp0s = [float(a["lp0"]) for a in arm_recs]
        dlp0s = [float(a["dlp0"]) for a in arm_recs]
        raw_net_dlp0s = [a.get("net_dlp0") for a in arm_recs]
        net_dlp0s = [float(v) for v in raw_net_dlp0s if v is not None]
        lp_full_norms = [float(a["lp_full_norm"]) for a in arm_recs]
        dist_hits = [1.0 if a["distractor_hit"] else 0.0 for a in arm_recs]
        host_ret = [1.0 if a["host_retained"] else 0.0 for a in arm_recs]

        arm_stats[arm] = {
            "n": n,
            "acc_hop2": _safe_mean(acc_clean),
            "acc_hop2_raw": _safe_mean(acc_raw),
            "acc_hop2_obj_only": _safe_mean(acc_obj),
            "acc_top1": _safe_mean(acc_top1),
            "mean_lp0": _safe_mean(lp0s),
            "mean_dlp0": _safe_mean(dlp0s),
            "mean_net_dlp0": _safe_mean(net_dlp0s) if len(net_dlp0s) == n else None,
            "mean_lp_full_norm": _safe_mean(lp_full_norms),
            "distractor_confusion_rate": _safe_mean(dist_hits),
            "host_retained_rate": _safe_mean(host_ret),
        }

    comparisons: dict[str, Any] = {}
    if "plato_relay" in arm_names:
        pr_acc = [bool(r["arms"]["plato_relay"]["acc_hop2"]) for r in rows]
        pr_lp0 = [float(r["arms"]["plato_relay"]["lp0"]) for r in rows]
        for ctrl in (
            "shuffled_r",
            "late_to_l0_single_slot",
            "wu_1tok_handoff",
            "text_relay_5tok",
            "pca256",
            "mid_doc_swap",
        ):
            if ctrl not in arm_names:
                continue
            ct_acc = [bool(r["arms"][ctrl]["acc_hop2"]) for r in rows]
            ct_lp0 = [float(r["arms"][ctrl]["lp0"]) for r in rows]
            comparisons[f"plato_relay_vs_{ctrl}"] = {
                "mcnemar_acc_hop2": _safe_mcnemar(pr_acc, ct_acc),
                "bootstrap_delta_lp0": _safe_bootstrap(
                    pr_lp0,
                    ct_lp0,
                    clusters=clusters,
                    strata=strata,
                    n_boot=n_boot,
                    seed=("boot_lp0", seed, ctrl, n),
                ),
            }

    return {
        "n": n,
        "n_ans_seen_in_fit": int(sum(1 for r in rows if r.get("ans_seen_in_fit", False))),
        "n_ans_unseen_in_fit": int(sum(1 for r in rows if not r.get("ans_seen_in_fit", False))),
        "donor_hop1_acc": _safe_mean([1.0 if r["donor_hop1_acc"] else 0.0 for r in rows]),
        "donor_hop2_acc": _safe_mean([1.0 if r["donor_hop2_acc"] else 0.0 for r in rows]),
        "recip_hop2_oracle_acc": _safe_mean([1.0 if r["recip_hop2_oracle_acc"] else 0.0 for r in rows]),
        "recip_host_base_acc_e2": _safe_mean([1.0 if r["recip_host_base_acc_e2"] else 0.0 for r in rows]),
        "direct_unembedding_audit": {
            "donor_q_direct_e1_mean": _safe_mean([float(r["donor_q_direct_e1"]) for r in rows]),
            "donor_q_direct_e2_mean": _safe_mean([float(r["donor_q_direct_e2"]) for r in rows]),
            "donor_rank_direct_e1_median": _safe_median([float(r["donor_rank_direct_e1"]) for r in rows]),
            "donor_rank_direct_e2_median": _safe_median([float(r["donor_rank_direct_e2"]) for r in rows]),
            "recip_q_direct_e1_mean": _safe_mean([float(r["recip_q_direct_e1"]) for r in rows]),
            "recip_q_direct_e2_mean": _safe_mean([float(r["recip_q_direct_e2"]) for r in rows]),
            "recip_rank_direct_e1_median": _safe_median([float(r["recip_rank_direct_e1"]) for r in rows]),
            "recip_rank_direct_e2_median": _safe_median([float(r["recip_rank_direct_e2"]) for r in rows]),
        },
        "arms": arm_stats,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Alignment Filtering Helper
# ---------------------------------------------------------------------------


def _filter_relay_items_aligned(
    items: Sequence[RelayItem],
    donor_tok: Any,
    recip_tok: Any,
    fit_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    *,
    seed: int = 42,
) -> tuple[list[RelayItem], dict[str, dict[str, Any]], int]:
    """Verify exact `p_in_doc` (Donor) AND `p_subj` (Recipient host & oracle) alignment for every RelayItem."""
    kept: list[RelayItem] = []
    meta: dict[str, dict[str, Any]] = {}
    n_dropped = 0

    for it in items:
        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        host_prompt, host_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.host_subject,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + list(it.host_answer_aliases),
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en, it.host_subject],
            seed_tag=f"recip_host|{seed}",
        )
        oracle_prompt, oracle_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases),
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en],
            seed_tag=f"recip_oracle|{seed}",
        )
        donor_hop2_prompt, _ = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases),
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en],
            seed_tag=f"donor_hop2|{seed}",
        )
        try:
            p_in_doc = locate_subject_last_token(
                donor_tok,
                it.donor_memo_prompt,
                it.entity_e1,
                char_span=it.donor_e1_char_span,
                add_special_tokens=True,
            )
            p_host_subj = locate_subject_last_token(
                recip_tok,
                host_prompt,
                it.host_subject,
                char_span=host_span,
                add_special_tokens=True,
            )
            p_oracle_subj = locate_subject_last_token(
                recip_tok,
                oracle_prompt,
                it.entity_e1_en,
                char_span=oracle_span,
                add_special_tokens=True,
            )
        except SubjectAlignmentError:
            n_dropped += 1
            continue

        # Record Donor gold first token of entity_e1 after donor_memo_prompt (for Bench 2 verification).
        try:
            _, gold_e1_ids = compute_teacher_forced_answer_ids(
                donor_tok, it.donor_memo_prompt, it.entity_e1, add_special_tokens=True
            )
            gold_e1_first_tok = int(gold_e1_ids[0])
        except AnswerTokenizationError:
            toks = donor_tok(f" {it.entity_e1}", add_special_tokens=False)["input_ids"]
            gold_e1_first_tok = int(toks[0]) if toks else -1

        kept.append(it)
        meta[it.item_id] = {
            "p_in_doc": int(p_in_doc),
            "host_prompt": host_prompt,
            "p_host_subj": int(p_host_subj),
            "oracle_prompt": oracle_prompt,
            "p_oracle_subj": int(p_oracle_subj),
            "donor_hop2_prompt": donor_hop2_prompt,
            "donor_gold_e1_first_tok_id": gold_e1_first_tok,
        }
    return kept, meta, n_dropped


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------


def run_plato_relay_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Probe 2 (Compositional Late -> Mid Plato-Relay) pipeline."""
    t_start = time.perf_counter()
    configure_blas_threads(8)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_compute_device(args.device)
    dtype = resolve_model_dtype(args.dtype, device)
    linalg_dev = resolve_linalg_device("auto" if device.type == "cuda" else "cpu")
    seed = int(args.seed)
    n_boot = 500 if args.dryrun_synthetic else 2000

    print(
        f"[Plato-Relay] Starting Probe 2 | donor={args.donor} | target={args.target} | "
        f"device={device} | dtype={dtype} | linalg_dev={linalg_dev} | "
        f"sequential_models={bool(args.sequential_models)} | dryrun={bool(args.dryrun_synthetic)}"
    )

    # -----------------------------------------------------------------------
    # Stage 0: Load Tokenizers, Datasets & Enforce 100% Entity Disjointness
    # -----------------------------------------------------------------------
    donor_model: nn.Module | None = None
    recip_model: nn.Module | None = None
    if args.dryrun_synthetic:
        donor_model, donor_tok, recip_model, recip_tok = build_synthetic_models_and_tokenizers(
            device=device, dtype=dtype, seed=seed
        )
        all_records = make_synthetic_popqa_fixture(n_per_relation=30)
        n_fit_eff = min(int(args.n_fit), 80)
        n_val_eff = min(int(args.n_val), 24)
        n_test_eff = min(int(args.n_test), 24)
    else:
        donor_tok = load_hf_tokenizer_clean(args.donor)
        recip_tok = load_hf_tokenizer_clean(args.target)
        all_records = load_popqa_16_cloze(drop_surface_leakage=True)
        n_fit_eff = int(args.n_fit)
        n_val_eff = int(args.n_val)
        n_test_eff = int(args.n_test)

    assert_zero_subject_overlap(all_records)

    # Curated Benchmarks 2 & 3 first so their full entity/alias sets are excluded from POOL_FIT!
    bench2_raw = build_benchmark2_same_first_token()
    bench3_raw = build_benchmark3_plato_babel()

    curated_e1_norms: set[str] = set()
    for it in bench2_raw + bench3_raw:
        curated_e1_norms.add(normalize_text_nfkc(it.entity_e1))
        curated_e1_norms.add(normalize_text_nfkc(it.entity_e1_en))
        for a in it.e1_aliases:
            curated_e1_norms.add(normalize_text_nfkc(a))
    for anc in MEMO_ANCHOR_ENTITIES:
        curated_e1_norms.add(normalize_text_nfkc(anc))

    val_pool_facts = [r for r in all_records if r.split == "POOL_VAL"]
    test_pool_facts = [r for r in all_records if r.split == "POOL_TEST"]

    val_raw = build_popqa_relay_items(
        val_pool_facts,
        benchmark="pool_val",
        n_target=n_val_eff,
        relations=RELAY_FIT_RELATIONS,
        seed=seed,
        diverse_templates=True,
        forbidden_e1_norms=curated_e1_norms,
    )
    bench1_raw = build_popqa_relay_items(
        test_pool_facts,
        benchmark="bench1_popqa_memo",
        n_target=n_test_eff,
        relations=RELAY_FIT_RELATIONS,
        seed=seed,
        diverse_templates=True,
        forbidden_e1_norms=curated_e1_norms,
    )

    # Strictly entity-disjoint POOL_FIT records!
    fit_records_raw, overlap_audit = select_disjoint_fit_records(
        all_records,
        val_items=val_raw,
        bench1_items=bench1_raw,
        bench2_items=bench2_raw,
        bench3_items=bench3_raw,
        n_fit=n_fit_eff,
        relations=RELAY_FIT_RELATIONS,
        seed=seed,
    )

    # Group POOL_FIT by relation for 3-shot ICL & benign hosts.
    fit_by_rel_all: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records_raw:
        fit_by_rel_all[rec.relation].append(rec)

    # Build aligned POOL_FIT prompts (Donor memo + Recipient 3-shot cloze).
    fit_records: list[FactRecord] = []
    fit_donor_prompts: list[str] = []
    fit_p_in_doc: list[int] = []
    fit_recip_prompts: list[str] = []
    fit_p_subj: list[int] = []
    fit_dropped = 0

    for rec in fit_records_raw:
        rel_pool = fit_by_rel_all[rec.relation]
        if len(rel_pool) < 4:
            fit_dropped += 1
            continue
        # Pick 2 deterministic same-relation non-conflicting distractors from POOL_FIT.
        cands = [
            f
            for f in rel_pool
            if f.subj_id != rec.subj_id
            and normalize_text_nfkc(f.subj) != normalize_text_nfkc(rec.subj)
            and not are_answers_conflicting(f.possible_answers, rec.possible_answers)
        ]
        if len(cands) < 2:
            fit_dropped += 1
            continue
        ordered_d = sorted(
            cands,
            key=lambda f: hashlib.sha256(f"fit_dist|{seed}|{rec.fact_id}|{f.fact_id}".encode("utf-8")).hexdigest(),
        )
        d1_subj, d2_subj = ordered_d[0].subj, ordered_d[1].subj
        d_prompt, d_span = build_fit_memo_prompt(rec.subj, d1_subj, d2_subj)
        r_prompt, r_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            fit_by_rel_all,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"fit_icl|{seed}",
        )
        try:
            p_doc = locate_subject_last_token(
                donor_tok, d_prompt, rec.subj, char_span=d_span, add_special_tokens=True
            )
            p_sub = locate_subject_last_token(
                recip_tok, r_prompt, rec.subj, char_span=r_span, add_special_tokens=True
            )
        except SubjectAlignmentError:
            fit_dropped += 1
            continue

        fit_records.append(rec)
        fit_donor_prompts.append(d_prompt)
        fit_p_in_doc.append(int(p_doc))
        fit_recip_prompts.append(r_prompt)
        fit_p_subj.append(int(p_sub))

    if len(fit_records) < 8:
        raise RuntimeError(f"Too few aligned POOL_FIT records: {len(fit_records)}")

    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel[rec.relation].append(rec)

    # Assign diverse benign same-relation hosts (preferring 1-token subjects) & verify alignment.
    host_stats = {
        "val": assign_benign_hosts(val_raw, fit_by_rel, recip_tok, seed=seed),
        "bench1": assign_benign_hosts(bench1_raw, fit_by_rel, recip_tok, seed=seed),
        "bench2": assign_benign_hosts(bench2_raw, fit_by_rel, recip_tok, seed=seed),
        "bench3": assign_benign_hosts(bench3_raw, fit_by_rel, recip_tok, seed=seed),
    }

    val_items, val_meta, val_dropped = _filter_relay_items_aligned(
        val_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )
    bench1_items, b1_meta, b1_dropped = _filter_relay_items_aligned(
        bench1_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )
    bench2_items, b2_meta, b2_dropped = _filter_relay_items_aligned(
        bench2_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )
    bench3_items, b3_meta, b3_dropped = _filter_relay_items_aligned(
        bench3_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )

    # Tag ans_seen_in_fit on every eval item (against POOL_FIT answers & subjects).
    ans_seen_stats = {
        "val": tag_relay_ans_seen_in_fit(val_items, fit_records),
        "bench1": tag_relay_ans_seen_in_fit(bench1_items, fit_records),
        "bench2": tag_relay_ans_seen_in_fit(bench2_items, fit_records),
        "bench3": tag_relay_ans_seen_in_fit(bench3_items, fit_records),
    }

    # Final post-filter explicit zero-overlap assertion (immune to python -O).
    overlap_audit_final = assert_zero_relay_overlap(
        fit_records, val_items, bench1_items, bench2_items, bench3_items
    )
    overlap_audit_final["n_fit_excluded_for_benchmark_overlap"] = overlap_audit[
        "n_fit_excluded_for_benchmark_overlap"
    ]
    overlap_audit_final["n_dropped_alignment"] = {
        "fit": fit_dropped,
        "val": val_dropped,
        "bench1": b1_dropped,
        "bench2": b2_dropped,
        "bench3": b3_dropped,
    }
    overlap_audit_final["fit_per_relation"] = dict(sorted(Counter(r.relation for r in fit_records).items()))
    overlap_audit_final["host_diversity"] = host_stats
    overlap_audit_final["ans_seen_in_fit"] = ans_seen_stats

    print(
        f"  [data] Zero-overlap verified! fit={len(fit_records)} (excluded={overlap_audit['n_fit_excluded_for_benchmark_overlap']}) | "
        f"val={len(val_items)} | bench1={len(bench1_items)} | bench2={len(bench2_items)} | bench3={len(bench3_items)}"
    )

    # Combine all test benchmark items for batched Stage 1 & Stage 2 execution.
    all_test_items: list[RelayItem] = bench1_items + bench2_items + bench3_items
    all_test_meta: dict[str, dict[str, Any]] = {**b1_meta, **b2_meta, **b3_meta}

    # Verify Benchmark 2 same-first-token grouping programmatically under Donor's tokenizer!
    b2_groups_tok: dict[str, list[int]] = defaultdict(list)
    for it in bench2_items:
        b2_groups_tok[str(it.group_id)].append(int(b2_meta[it.item_id]["donor_gold_e1_first_tok_id"]))
    b2_group_verified: dict[str, bool] = {}
    for gid, tids in b2_groups_tok.items():
        b2_group_verified[gid] = len(tids) >= 2 and len(set(tids)) == 1 and tids[0] >= 0

    # -----------------------------------------------------------------------
    # Stage 1: Donor Model Pass (Keep All Donor States on CPU, Optional Free)
    # -----------------------------------------------------------------------
    t_donor = time.perf_counter()
    if donor_model is None:
        donor_model = load_hf_causal_lm_clean(args.donor, device=device, dtype=dtype)
    donor_adapter = inspect_model(donor_model, warn_on_post_norm=False)
    donor_sanity = run_startup_sanity(donor_model, donor_tok, device=_get_input_device(donor_adapter))

    donor_late_layers = resolve_depth_layers(donor_adapter.n_layers, DONOR_LATE_FRACS)
    donor_mid_doc_layer = resolve_depth_layers(donor_adapter.n_layers, [DONOR_MID_DOC_FRAC])[0]
    print(
        f"  [donor] {donor_adapter.arch} (L={donor_adapter.n_layers}, d={donor_adapter.d_model}, "
        f"is_moe={donor_adapter.is_moe}) | late_layers={donor_late_layers} | mid_doc_layer={donor_mid_doc_layer}"
    )

    # 1a. Extract Donor states on POOL_FIT.
    donor_fit = extract_donor_memo_states(
        donor_model,
        donor_tok,
        fit_donor_prompts,
        fit_p_in_doc,
        late_layers=donor_late_layers,
        mid_doc_layer=donor_mid_doc_layer,
        batch_size=int(args.batch_size),
    )

    # 1b. Extract Donor states on POOL_VAL.
    donor_val = extract_donor_memo_states(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in val_items],
        [val_meta[it.item_id]["p_in_doc"] for it in val_items],
        late_layers=donor_late_layers,
        mid_doc_layer=donor_mid_doc_layer,
        batch_size=int(args.batch_size),
    )

    # 1c. Extract Donor states + hop-1 extraction + native hop-2 check on ALL test benchmarks.
    donor_test = extract_donor_memo_states(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in all_test_items],
        [all_test_meta[it.item_id]["p_in_doc"] for it in all_test_items],
        late_layers=donor_late_layers,
        mid_doc_layer=donor_mid_doc_layer,
        batch_size=int(args.batch_size),
    )
    # Compute hop-1 decode budget >= max(10, max_alias_tok_len + 2) so long titles are never truncated.
    max_alias_tok_len = 0
    for it in all_test_items:
        for alias in [it.entity_e1] + list(it.e1_aliases):
            tlen = len(donor_tok(f" {alias.strip()}", add_special_tokens=False)["input_ids"])
            if tlen > max_alias_tok_len:
                max_alias_tok_len = tlen
    hop1_max_new_tokens = max(10, max_alias_tok_len + 2)

    donor_test_hop1_gen = greedy_decode_unhooked_batch(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in all_test_items],
        max_new_tokens=hop1_max_new_tokens,
        batch_size=int(args.batch_size),
    )
    donor_test_hop2_gen = greedy_decode_unhooked_batch(
        donor_model,
        donor_tok,
        [all_test_meta[it.item_id]["donor_hop2_prompt"] for it in all_test_items],
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
        batch_size=int(args.batch_size),
    )

    # Pre-compute Donor direct unembedding audit at EVERY candidate late layer on test items
    # (so after freeing Donor under --sequential-models, we already have exact audit for l_late*!).
    donor_direct_audit_by_layer: dict[int, dict[str, list[float | int]]] = {}
    test_e1_aliases = [it.e1_aliases for it in all_test_items]
    test_e2_aliases = [it.e2_aliases for it in all_test_items]
    test_memo_prompts = [it.donor_memo_prompt for it in all_test_items]
    for l_a in donor_late_layers:
        donor_direct_audit_by_layer[l_a] = compute_direct_unembedding_audit(
            donor_model,
            donor_tok,
            donor_test["h_late"][l_a],
            test_e1_aliases,
            test_e2_aliases,
            prompts=test_memo_prompts,
            batch_size=max(16, int(args.batch_size)),
        )

    donor_adapter_summary = donor_adapter.summary()
    donor_elapsed = time.perf_counter() - t_donor
    print(f"  [donor] Completed Stage 1 in {donor_elapsed:.1f}s (hop1_max_new_tokens={hop1_max_new_tokens})")

    if args.sequential_models or not args.dryrun_synthetic:
        # Delete BOTH donor_adapter (which holds live module/layer refs!) and donor_model before GC!
        del donor_adapter
        _free_model_memory(donor_model)
        del donor_model
        donor_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  [memory] Freed Donor model & adapter before loading Recipient")

    # -----------------------------------------------------------------------
    # Stage 2: Recipient Model Pass, Procrustes Fits, VAL Selection & Test Eval
    # -----------------------------------------------------------------------
    t_recip = time.perf_counter()
    if recip_model is None:
        recip_model = load_hf_causal_lm_clean(args.target, device=device, dtype=dtype)
    recip_adapter = inspect_model(recip_model, warn_on_post_norm=False)
    recip_sanity = run_startup_sanity(recip_model, recip_tok, device=_get_input_device(recip_adapter))

    recip_mid_layers = resolve_depth_layers(
        recip_adapter.n_layers, RECIP_MID_FRACS, max_layer_exclusive=recip_adapter.n_layers - 1
    )
    print(
        f"  [recip] {recip_adapter.arch} (L={recip_adapter.n_layers}, d={recip_adapter.d_model}, "
        f"is_moe={recip_adapter.is_moe}) | mid_layers={recip_mid_layers}"
    )

    # 2a. Extract Recipient POOL_FIT mid-stack states + L0 post-embedding states.
    recip_fit = extract_recipient_subj_states(
        recip_model,
        recip_tok,
        fit_recip_prompts,
        fit_p_subj,
        mid_layers=recip_mid_layers,
        capture_l0=True,
        batch_size=int(args.batch_size),
    )

    # 2b. Fit ALL 25 closed-form fp64 Procrustes maps R_{late -> mid} + 5 R_{late -> L0} maps.
    t_svd = time.perf_counter()
    fit_relations = [r.relation for r in fit_records]
    maps_late_mid: dict[tuple[int, int], ProcrustesMap] = {}
    for l_a in donor_late_layers:
        z_a = donor_fit["h_late"][l_a]
        for l_b in recip_mid_layers:
            z_b = recip_fit["h_mid"][l_b]
            maps_late_mid[(l_a, l_b)] = fit_procrustes(
                z_a, z_b, device=linalg_dev, truncate_to_sample_rank=True
            ).to("cpu")

    maps_late_l0: dict[int, ProcrustesMap] = {}
    for l_a in donor_late_layers:
        maps_late_l0[l_a] = fit_procrustes(
            donor_fit["h_late"][l_a], recip_fit["h_l0"], device=linalg_dev, truncate_to_sample_rank=True
        ).to("cpu")
    print(
        f"  [align] Fitted {len(maps_late_mid)} (late->mid) + {len(maps_late_l0)} (late->L0) "
        f"fp64 Procrustes maps on {linalg_dev} in {time.perf_counter() - t_svd:.1f}s"
    )

    # 2c. POOL_VAL Sweep: Full 5 x 5 (l_late, l_mid) heatmap + 5 (l_late -> L0) sweep!
    val_host_prompts = [val_meta[it.item_id]["host_prompt"] for it in val_items]
    val_host_pos = [val_meta[it.item_id]["p_host_subj"] for it in val_items]
    val_gold_e2 = [it.answer_e2 for it in val_items]
    val_e2_aliases = [it.e2_aliases for it in val_items]

    val_base_rows = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        val_host_prompts,
        val_host_pos,
        val_gold_e2,
        val_e2_aliases,
        hook_factory=None,
        batch_size=int(args.batch_size),
        compute_full_logp=False,
    )
    val_base_lp0 = [r["lp0"] for r in val_base_rows]

    # Within-relation derangement baseline per recipient l_mid (using middle donor late layer) for VAL NetΔLP0.
    mid_donor_l = donor_late_layers[len(donor_late_layers) // 2]
    val_shuf_lp0_by_lb: dict[int, list[float]] = {}
    for l_b in recip_mid_layers:
        m_shuf_val = fit_within_relation_shuffled_procrustes(
            donor_fit["h_late"][mid_donor_l],
            recip_fit["h_mid"][l_b],
            fit_relations,
            seed=(seed, "val_shuf", mid_donor_l, l_b),
            device=linalg_dev,
        )
        z_val_shuf = map_key(donor_val["h_late"][mid_donor_l], m_shuf_val, mode="push")
        shuf_rows = evaluate_recipient_arm(
            recip_model,
            recip_tok,
            val_host_prompts,
            val_host_pos,
            val_gold_e2,
            val_e2_aliases,
            hook_factory=lambda chunk, pos, zv=z_val_shuf, lb=l_b: GuardedResidualKeySwapHook(
                recip_adapter, lb, zv[chunk], pos, site="layer_output"
            ),
            batch_size=int(args.batch_size),
            compute_full_logp=False,
        )
        val_shuf_lp0_by_lb[l_b] = [r["lp0"] for r in shuf_rows]

    # Also compute shuffled_R for L0 VAL NetΔLP0.
    m_shuf_l0_val = fit_within_relation_shuffled_procrustes(
        donor_fit["h_late"][mid_donor_l],
        recip_fit["h_l0"],
        fit_relations,
        seed=(seed, "val_shuf_l0", mid_donor_l),
        device=linalg_dev,
    )
    z_val_shuf_l0 = map_key(donor_val["h_late"][mid_donor_l], m_shuf_l0_val, mode="push")
    val_shuf_l0_rows = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        val_host_prompts,
        val_host_pos,
        val_gold_e2,
        val_e2_aliases,
        hook_factory=lambda chunk, pos, zv=z_val_shuf_l0: L0EmbeddingSwapHook(recip_adapter, zv[chunk], pos),
        batch_size=int(args.batch_size),
        compute_full_logp=False,
    )
    val_shuf_l0_lp0 = [r["lp0"] for r in val_shuf_l0_rows]

    val_heatmap: list[dict[str, Any]] = []
    best_pair = (donor_late_layers[0], recip_mid_layers[0])
    best_pair_key = (-1.0, float("-inf"))

    for l_a in donor_late_layers:
        for l_b in recip_mid_layers:
            mp = maps_late_mid[(l_a, l_b)]
            z_val_hat = map_key(donor_val["h_late"][l_a], mp, mode="push")
            rows_v = evaluate_recipient_arm(
                recip_model,
                recip_tok,
                val_host_prompts,
                val_host_pos,
                val_gold_e2,
                val_e2_aliases,
                hook_factory=lambda chunk, pos, zv=z_val_hat, lb=l_b: GuardedResidualKeySwapHook(
                    recip_adapter, lb, zv[chunk], pos, site="layer_output"
                ),
                batch_size=int(args.batch_size),
                compute_full_logp=False,
            )
            acc_v = float(np.mean([1.0 if r["acc_hop2"] else 0.0 for r in rows_v]))
            acc_raw_v = float(np.mean([1.0 if r["acc_modes"]["raw"] else 0.0 for r in rows_v]))
            acc_top1_v = float(np.mean([1.0 if r["acc_top1"] else 0.0 for r in rows_v]))
            dlp0_v = float(np.mean([r["lp0"] - b0 for r, b0 in zip(rows_v, val_base_lp0)]))
            net_dlp0_v = float(np.mean([r["lp0"] - s0 for r, s0 in zip(rows_v, val_shuf_lp0_by_lb[l_b])]))

            val_heatmap.append(
                {
                    "l_late": int(l_a),
                    "l_mid": int(l_b),
                    "donor_depth_frac": round(float(l_a) / float(donor_adapter_summary["n_layers"]), 4),
                    "recip_depth_frac": round(float(l_b) / float(recip_adapter.n_layers), 4),
                    "val_acc_hop2": acc_v,
                    "val_acc_hop2_raw": acc_raw_v,
                    "val_acc_top1": acc_top1_v,
                    "val_dlp0": dlp0_v,
                    "val_net_dlp0": net_dlp0_v,
                    "fit_train_cos_mean": float(mp.metadata.get("train_cos_mean", 0.0)),
                    "fit_s_push": float(mp.s_push),
                }
            )
            score_key = (acc_v, net_dlp0_v)
            if score_key > best_pair_key:
                best_pair_key = score_key
                best_pair = (int(l_a), int(l_b))

    best_l_late, best_l_mid = best_pair

    # Sweep all 5 Donor late layers -> Recipient L0 strictly on POOL_VAL for fair L0 single-slot baseline!
    val_l0_sweep: list[dict[str, Any]] = []
    best_l_late_l0 = donor_late_layers[0]
    best_l0_key = (-1.0, float("-inf"))
    for l_a in donor_late_layers:
        mp_l0 = maps_late_l0[l_a]
        z_val_l0 = map_key(donor_val["h_late"][l_a], mp_l0, mode="push")
        rows_l0 = evaluate_recipient_arm(
            recip_model,
            recip_tok,
            val_host_prompts,
            val_host_pos,
            val_gold_e2,
            val_e2_aliases,
            hook_factory=lambda chunk, pos, zv=z_val_l0: L0EmbeddingSwapHook(recip_adapter, zv[chunk], pos),
            batch_size=int(args.batch_size),
            compute_full_logp=False,
        )
        acc_v = float(np.mean([1.0 if r["acc_hop2"] else 0.0 for r in rows_l0]))
        dlp0_v = float(np.mean([r["lp0"] - b0 for r, b0 in zip(rows_l0, val_base_lp0)]))
        net_dlp0_v = float(np.mean([r["lp0"] - s0 for r, s0 in zip(rows_l0, val_shuf_l0_lp0)]))
        val_l0_sweep.append(
            {
                "l_late": int(l_a),
                "target_site": "L0_embed_tokens",
                "val_acc_hop2": acc_v,
                "val_dlp0": dlp0_v,
                "val_net_dlp0": net_dlp0_v,
                "fit_train_cos_mean": float(mp_l0.metadata.get("train_cos_mean", 0.0)),
            }
        )
        key_l0 = (acc_v, net_dlp0_v)
        if key_l0 > best_l0_key:
            best_l0_key = key_l0
            best_l_late_l0 = int(l_a)

    print(
        f"  [val] Selected best R_{{late->mid}}: (l_late*={best_l_late}, l_mid*={best_l_mid}) "
        f"[val_acc={best_pair_key[0]:.3f}, val_net_dlp0={best_pair_key[1]:+.3f}] | "
        f"Late->L0 single-slot best l_late_L0*={best_l_late_l0} [val_acc={best_l0_key[0]:.3f}]"
    )

    # 2d. Fit remaining maps at selected (best_l_late, best_l_mid) strictly on POOL_FIT (fp64 SVD).
    map_plato_relay = maps_late_mid[(best_l_late, best_l_mid)]
    map_late_to_l0 = maps_late_l0[best_l_late_l0]
    map_mid_doc = fit_procrustes(
        donor_fit["h_mid_doc"],
        recip_fit["h_mid"][best_l_mid],
        device=linalg_dev,
        truncate_to_sample_rank=True,
    ).to("cpu")
    map_pca256 = fit_pca_procrustes(
        donor_fit["h_late"][best_l_late],
        recip_fit["h_mid"][best_l_mid],
        n_components=256,
        device=linalg_dev,
    ).to("cpu")
    map_shuffled_r = fit_within_relation_shuffled_procrustes(
        donor_fit["h_late"][best_l_late],
        recip_fit["h_mid"][best_l_mid],
        fit_relations,
        seed=(seed, "test_shuffled_r", best_l_late, best_l_mid),
        device=linalg_dev,
    )
    map_shuffled_l0 = fit_within_relation_shuffled_procrustes(
        donor_fit["h_late"][best_l_late_l0],
        recip_fit["h_l0"],
        fit_relations,
        seed=(seed, "test_shuffled_l0", best_l_late_l0),
        device=linalg_dev,
    )

    # -----------------------------------------------------------------------
    # Stage 3: Full Evaluation Across Benchmarks 1, 2, 3
    # -----------------------------------------------------------------------
    test_host_prompts = [all_test_meta[it.item_id]["host_prompt"] for it in all_test_items]
    test_host_pos = [all_test_meta[it.item_id]["p_host_subj"] for it in all_test_items]
    test_oracle_prompts = [all_test_meta[it.item_id]["oracle_prompt"] for it in all_test_items]
    test_oracle_pos = [all_test_meta[it.item_id]["p_oracle_subj"] for it in all_test_items]
    test_gold_e2 = [it.answer_e2 for it in all_test_items]

    # 3a. Recipient native baselines: unpatched host, plaintext oracle, and self-swap ceiling!
    recip_host_base = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        test_host_prompts,
        test_host_pos,
        test_gold_e2,
        test_e2_aliases,
        hook_factory=None,
        batch_size=int(args.batch_size),
        compute_full_logp=True,
    )
    recip_oracle = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        test_oracle_prompts,
        test_oracle_pos,
        test_gold_e2,
        test_e2_aliases,
        hook_factory=None,
        batch_size=int(args.batch_size),
        compute_full_logp=True,
    )
    recip_oracle_states = extract_recipient_subj_states(
        recip_model,
        recip_tok,
        test_oracle_prompts,
        test_oracle_pos,
        mid_layers=[best_l_mid],
        capture_l0=False,
        batch_size=int(args.batch_size),
    )
    z_self_swap = recip_oracle_states["h_mid"][best_l_mid]

    # 3b. Text-handoff baselines:
    #   - `wu_1tok_handoff`: Donor's argmax 1st token decoded & spliced into Recipient's 2nd-hop slot.
    #     On Bench 2, forbid the UNION of the group's e2 aliases so all members of a same-first-token
    #     group share the exact same Recipient 3-shot prompt (preserving the exact 1/group_size ceiling!).
    #   - `text_relay_5tok`: Donor's first 5 greedy hop-1 tokens decoded & spliced into Recipient's slot
    #     (crisp plaintext-relay reference arm).
    b2_group_e2_union: dict[str, list[str]] = defaultdict(list)
    b2_group_e1_union: dict[str, list[str]] = defaultdict(list)
    for it in bench2_items:
        gid = str(it.group_id)
        b2_group_e2_union[gid].extend(it.e2_aliases)
        b2_group_e1_union[gid].extend([it.entity_e1, it.entity_e1_en])

    wu_1tok_prompts: list[str] = []
    wu_1tok_slots: list[str] = []
    text_relay_5tok_prompts: list[str] = []
    text_relay_5tok_slots: list[str] = []

    for i, it in enumerate(all_test_items):
        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        raw_t0 = " ".join(str(donor_test["tok0_strs"][i]).split()).strip()
        slot_1tok = raw_t0 if raw_t0 else "Entity"
        wu_1tok_slots.append(slot_1tok)

        if it.benchmark == "bench2_same_first_token":
            gid = str(it.group_id)
            forb_ans_1tok = list(b2_group_e2_union[gid])
            soft_forb_1tok: list[str] = []
            forb_subj_1tok = list(b2_group_e1_union[gid]) + [slot_1tok]
        else:
            forb_ans_1tok = list(it.e2_aliases)
            soft_forb_1tok = flat_dist_e2
            forb_subj_1tok = [it.entity_e1, it.entity_e1_en, slot_1tok]

        p_1tok, _ = build_3shot_cloze_prompt_for_entity(
            it.relation,
            slot_1tok,
            fit_by_rel,
            forbidden_answers=forb_ans_1tok,
            soft_forbidden_answers=soft_forb_1tok,
            forbidden_subjects=forb_subj_1tok,
            seed_tag=f"recip_host|{seed}",
        )
        wu_1tok_prompts.append(p_1tok)

        # 5-token decoded text relay slot from Donor's hop-1 greedy continuation.
        tok5_ids = donor_test_hop1_gen[i]["gen_ids"][:5]
        raw_5tok = (
            donor_tok.decode(tok5_ids, skip_special_tokens=True)
            if hasattr(donor_tok, "decode")
            else " ".join(str(t) for t in tok5_ids)
        )
        first_line = next((ln.strip() for ln in str(raw_5tok).splitlines() if ln.strip()), "")
        slot_5tok = " ".join(first_line.split()).strip(" \t.,!?;:。、\"'()[]{}")
        slot_5tok = slot_5tok if slot_5tok else "Entity"
        text_relay_5tok_slots.append(slot_5tok)
        p_5tok, _ = build_3shot_cloze_prompt_for_entity(
            it.relation,
            slot_5tok,
            fit_by_rel,
            forbidden_answers=list(it.e2_aliases),
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en, slot_5tok],
            seed_tag=f"recip_host|{seed}",
        )
        text_relay_5tok_prompts.append(p_5tok)

    arm_results: dict[str, list[dict[str, Any]]] = {}
    arm_results["wu_1tok_handoff"] = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        wu_1tok_prompts,
        None,
        test_gold_e2,
        test_e2_aliases,
        hook_factory=None,
        batch_size=int(args.batch_size),
        compute_full_logp=True,
    )
    arm_results["text_relay_5tok"] = evaluate_recipient_arm(
        recip_model,
        recip_tok,
        text_relay_5tok_prompts,
        None,
        test_gold_e2,
        test_e2_aliases,
        hook_factory=None,
        batch_size=int(args.batch_size),
        compute_full_logp=True,
    )

    # 3c. Compute mapped vectors in fp32 for all vector-injection arms.
    z_plato_relay = map_key(donor_test["h_late"][best_l_late], map_plato_relay, mode="push")
    z_late_to_l0 = map_key(donor_test["h_late"][best_l_late_l0], map_late_to_l0, mode="push")
    z_shuffled_l0 = map_key(donor_test["h_late"][best_l_late_l0], map_shuffled_l0, mode="push")
    z_mid_doc = map_key(donor_test["h_mid_doc"], map_mid_doc, mode="push")
    z_pca256 = map_key(donor_test["h_late"][best_l_late], map_pca256, mode="push")
    z_shuffled_r = map_key(donor_test["h_late"][best_l_late], map_shuffled_r, mode="push")

    # Direct unembedding leakage audit of Recipient's injected vector z_plato_relay!
    recip_direct_audit = compute_direct_unembedding_audit(
        recip_model,
        recip_tok,
        z_plato_relay,
        test_e1_aliases,
        test_e2_aliases,
        prompts=test_host_prompts,
        batch_size=max(16, int(args.batch_size)),
    )

    # 3d. Evaluate every vector-injection arm on frozen Recipient running benign host prompt!
    mid_arm_vectors: dict[str, torch.Tensor] = {
        "plato_relay": z_plato_relay,
        "mid_doc_swap": z_mid_doc,
        "pca256": z_pca256,
        "shuffled_r": z_shuffled_r,
        "self_swap_ceiling": z_self_swap,
    }
    for arm_name, z_vec in mid_arm_vectors.items():
        arm_results[arm_name] = evaluate_recipient_arm(
            recip_model,
            recip_tok,
            test_host_prompts,
            test_host_pos,
            test_gold_e2,
            test_e2_aliases,
            hook_factory=lambda chunk, pos, zv=z_vec: GuardedResidualKeySwapHook(
                recip_adapter, best_l_mid, zv[chunk], pos, site="layer_output"
            ),
            batch_size=int(args.batch_size),
            compute_full_logp=True,
        )

    for l0_arm_name, z_l0_vec in (
        ("late_to_l0_single_slot", z_late_to_l0),
        ("shuffled_l0", z_shuffled_l0),
    ):
        arm_results[l0_arm_name] = evaluate_recipient_arm(
            recip_model,
            recip_tok,
            test_host_prompts,
            test_host_pos,
            test_gold_e2,
            test_e2_aliases,
            hook_factory=lambda chunk, pos, zv=z_l0_vec: L0EmbeddingSwapHook(
                recip_adapter, zv[chunk], pos
            ),
            batch_size=int(args.batch_size),
            compute_full_logp=True,
        )

    arm_order = [
        "plato_relay",
        "late_to_l0_single_slot",
        "shuffled_l0",
        "mid_doc_swap",
        "pca256",
        "shuffled_r",
        "wu_1tok_handoff",
        "text_relay_5tok",
        "self_swap_ceiling",
    ]
    donor_direct_best = donor_direct_audit_by_layer[best_l_late]

    # Track Benchmark 2 live donor_tok0 verification alongside gold tokenization verification!
    b2_groups_donor_tok0: dict[str, list[int]] = defaultdict(list)
    b2_groups_donor_matches_gold: dict[str, list[bool]] = defaultdict(list)
    for idx, it in enumerate(all_test_items):
        if it.benchmark == "bench2_same_first_token":
            gid = str(it.group_id)
            t0_live = int(donor_test["tok0_ids"][idx])
            t0_gold = int(all_test_meta[it.item_id]["donor_gold_e1_first_tok_id"])
            b2_groups_donor_tok0[gid].append(t0_live)
            b2_groups_donor_matches_gold[gid].append(t0_live == t0_gold and t0_gold >= 0)
    b2_group_verified_with_donor_tok0: dict[str, bool] = {
        gid: bool(b2_group_verified.get(gid, False) and all(matches) and len(matches) >= 2)
        for gid, matches in b2_groups_donor_matches_gold.items()
    }

    # -----------------------------------------------------------------------
    # Stage 4: Assemble Per-Fact Records & Comprehensive Benchmark Summaries
    # -----------------------------------------------------------------------
    per_fact_records: list[dict[str, Any]] = []
    for idx, it in enumerate(all_test_items):
        m = all_test_meta[it.item_id]
        # Primary grading mode: PopQA Bench 1 uses strict `clean_no_bcd`;
        # hand-curated Benchmarks 2 & 3 use `raw` so curated aliases (USA, Cape Town, Calcutta) stay valid!
        primary_grade_key = (
            "raw" if it.benchmark in ("bench2_same_first_token", "bench3_plato_babel") else "clean_no_bcd"
        )

        d_h1_gen = donor_test_hop1_gen[idx]["gen_text"]
        d_h1_acc = grade_donor_entity_match(d_h1_gen, it.e1_aliases, language=it.language)
        d_h1_acc_native = grade_donor_entity_match(d_h1_gen, [it.entity_e1], language=it.language)

        d_h2_gen = donor_test_hop2_gen[idx]["gen_text"]
        d_h2_modes = grade_all_clean_modes(d_h2_gen, it.answer_e2, it.e2_aliases)
        d_h2_acc = bool(d_h2_modes[primary_grade_key])

        r_base = recip_host_base[idx]
        r_orac = recip_oracle[idx]
        r_base_acc_primary = bool(r_base["acc_modes"][primary_grade_key])
        r_orac_acc_primary = bool(r_orac["acc_modes"][primary_grade_key])
        shuf_mid_lp0 = float(arm_results["shuffled_r"][idx]["lp0"])
        shuf_l0_lp0 = float(arm_results["shuffled_l0"][idx]["lp0"])
        base_lp0 = float(r_base["lp0"])

        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        arms_payload: dict[str, Any] = {}
        for arm in arm_order:
            ar = arm_results[arm][idx]
            gen_txt = str(ar["gen_text"])
            dist_hit = (not bool(ar["acc_modes"]["raw"])) and bool(
                flat_dist_e2 and grade_multi_match(gen_txt, flat_dist_e2)
            )
            host_ret = (not bool(ar["acc_modes"]["raw"])) and bool(
                it.host_answer_aliases and grade_multi_match(gen_txt, it.host_answer_aliases)
            )
            # Matched null NetΔLP0: mid-layer Procrustes arms vs shuffled_r; L0 arms vs shuffled_l0;
            # omit (None) for non-Procrustes text handoff & oracle self-swap ceiling.
            if arm in ("plato_relay", "mid_doc_swap", "pca256", "shuffled_r"):
                net_dlp0_val: float | None = float(ar["lp0"]) - shuf_mid_lp0
            elif arm in ("late_to_l0_single_slot", "shuffled_l0"):
                net_dlp0_val = float(ar["lp0"]) - shuf_l0_lp0
            else:
                net_dlp0_val = None

            arms_payload[arm] = {
                "gen_text": gen_txt,
                "top1_str": str(ar["top1_str"]),
                "acc_top1": bool(ar["acc_top1"]),
                "acc_hop2": bool(ar["acc_modes"][primary_grade_key]),
                "acc_modes": dict(ar["acc_modes"]),
                "lp0": float(ar["lp0"]),
                "lp_full_sum": float(ar["lp_full_sum"]),
                "lp_full_norm": float(ar["lp_full_norm"]),
                "dlp0": float(ar["lp0"]) - base_lp0,
                "net_dlp0": net_dlp0_val,
                "distractor_hit": dist_hit,
                "host_retained": host_ret,
            }

        row: dict[str, Any] = {
            "item_id": it.item_id,
            "benchmark": it.benchmark,
            "relation": it.relation,
            "language": it.language,
            "primary_grade_mode": primary_grade_key,
            "ans_seen_in_fit": bool(it.metadata.get("ans_seen_in_fit", False)),
            "ans_seen_as_fit_ans": bool(it.metadata.get("ans_seen_as_fit_ans", False)),
            "ans_seen_as_fit_subj": bool(it.metadata.get("ans_seen_as_fit_subj", False)),
            "host_conflicts_distractor_e2": bool(it.metadata.get("host_conflicts_distractor_e2", False)),
            "group_id": it.group_id,
            "shared_prefix": it.shared_prefix,
            "group_same_first_tok_verified": (
                bool(b2_group_verified.get(str(it.group_id), False))
                if it.benchmark == "bench2_same_first_token"
                else None
            ),
            "group_verified_with_donor_tok0": (
                bool(b2_group_verified_with_donor_tok0.get(str(it.group_id), False))
                if it.benchmark == "bench2_same_first_token"
                else None
            ),
            "entity_e1": it.entity_e1,
            "entity_e1_en": it.entity_e1_en,
            "answer_e2": it.answer_e2,
            "distractors_e1": list(it.distractors_e1),
            "host_subject": it.host_subject,
            "host_answer_e2": it.host_answer_e2,
            "donor_memo_template": it.donor_memo_template,
            "donor_gold_e1_first_tok_id": int(m["donor_gold_e1_first_tok_id"]),
            "donor_tok0_id": int(donor_test["tok0_ids"][idx]),
            "donor_tok0_str": str(donor_test["tok0_strs"][idx]),
            "wu_1tok_slot": wu_1tok_slots[idx],
            "text_relay_5tok_slot": text_relay_5tok_slots[idx],
            "donor_hop1_gen": d_h1_gen,
            "donor_hop1_acc": d_h1_acc,
            "donor_hop1_acc_native": d_h1_acc_native,
            "donor_hop2_gen": d_h2_gen,
            "donor_hop2_acc": d_h2_acc,
            "donor_hop2_acc_modes": d_h2_modes,
            "recip_host_base_gen": str(r_base["gen_text"]),
            "recip_host_base_acc_e2": r_base_acc_primary,
            "recip_host_base_lp0_e2": base_lp0,
            "recip_hop2_oracle_gen": str(r_orac["gen_text"]),
            "recip_hop2_oracle_acc": r_orac_acc_primary,
            "recip_hop2_oracle_acc_modes": dict(r_orac["acc_modes"]),
            "recip_hop2_oracle_lp0_e2": float(r_orac["lp0"]),
            "is_recip_only_2hop": (not bool(d_h2_modes["raw"])) and r_orac_acc_primary,
            "is_both_ready_2hop": d_h1_acc and r_orac_acc_primary,
            "donor_q_direct_e1": float(donor_direct_best["q_direct_e1"][idx]),
            "donor_q_direct_e2": float(donor_direct_best["q_direct_e2"][idx]),
            "donor_rank_direct_e1": int(donor_direct_best["rank_direct_e1"][idx]),
            "donor_rank_direct_e2": int(donor_direct_best["rank_direct_e2"][idx]),
            "recip_q_direct_e1": float(recip_direct_audit["q_direct_e1"][idx]),
            "recip_q_direct_e2": float(recip_direct_audit["q_direct_e2"][idx]),
            "recip_rank_direct_e1": int(recip_direct_audit["rank_direct_e1"][idx]),
            "recip_rank_direct_e2": int(recip_direct_audit["rank_direct_e2"][idx]),
            "arms": arms_payload,
        }
        per_fact_records.append(row)

    rows_b1 = [r for r in per_fact_records if r["benchmark"] == "bench1_popqa_memo"]
    rows_b2 = [r for r in per_fact_records if r["benchmark"] == "bench2_same_first_token"]
    rows_b3 = [r for r in per_fact_records if r["benchmark"] == "bench3_plato_babel"]

    # Benchmark 1 slices
    b1_summary = summarize_benchmark_slice(rows_b1, arm_order, seed=seed, n_boot=n_boot)
    b1_recip_only = [r for r in rows_b1 if r["is_recip_only_2hop"]]
    b1_both_ready = [r for r in rows_b1 if r["is_both_ready_2hop"]]
    b1_summary["recip_only_2hop_slice"] = summarize_benchmark_slice(
        b1_recip_only, arm_order, seed=seed + 1, n_boot=n_boot
    )
    b1_summary["both_ready_2hop_slice"] = summarize_benchmark_slice(
        b1_both_ready, arm_order, seed=seed + 2, n_boot=n_boot
    )
    b1_by_tmpl: dict[str, Any] = {}
    for tmpl in sorted({str(r["donor_memo_template"]) for r in rows_b1}):
        sub = [r for r in rows_b1 if r["donor_memo_template"] == tmpl]
        b1_by_tmpl[tmpl] = summarize_benchmark_slice(sub, arm_order, seed=seed + 3, n_boot=min(500, n_boot))
    b1_summary["by_memo_template"] = b1_by_tmpl

    # Benchmark 2 summaries (overall + verified exact-same-first-token groups + live donor_tok0 verified + per-group)
    b2_summary = summarize_benchmark_slice(rows_b2, arm_order, seed=seed + 10, n_boot=n_boot)
    rows_b2_verified = [r for r in rows_b2 if r["group_same_first_tok_verified"]]
    rows_b2_verified_donor_tok0 = [r for r in rows_b2 if r["group_verified_with_donor_tok0"]]
    n_b2_groups = len(b2_groups_tok)
    n_b2_groups_verified = sum(1 for v in b2_group_verified.values() if v)
    n_b2_groups_verified_donor_tok0 = sum(1 for v in b2_group_verified_with_donor_tok0.values() if v)
    b2_summary["same_first_token_verification"] = {
        "n_groups_total": n_b2_groups,
        "n_groups_exact_same_donor_first_tok": n_b2_groups_verified,
        "n_groups_verified_with_donor_tok0": n_b2_groups_verified_donor_tok0,
        "n_items_total": len(rows_b2),
        "n_items_in_verified_groups": len(rows_b2_verified),
        "n_items_in_donor_tok0_verified_groups": len(rows_b2_verified_donor_tok0),
        "theoretical_1tok_ceiling_all": float(n_b2_groups / len(rows_b2)) if rows_b2 else None,
        "theoretical_1tok_ceiling_verified": (
            float(n_b2_groups_verified / len(rows_b2_verified)) if rows_b2_verified else None
        ),
        "per_group_first_token_ids": {gid: tids for gid, tids in sorted(b2_groups_tok.items())},
        "per_group_donor_tok0_ids": {gid: tids for gid, tids in sorted(b2_groups_donor_tok0.items())},
        "per_group_verified": dict(sorted(b2_group_verified.items())),
        "per_group_verified_with_donor_tok0": dict(sorted(b2_group_verified_with_donor_tok0.items())),
    }
    b2_summary["verified_same_first_token_slice"] = summarize_benchmark_slice(
        rows_b2_verified, arm_order, seed=seed + 11, n_boot=n_boot
    )
    b2_summary["verified_with_donor_tok0_slice"] = summarize_benchmark_slice(
        rows_b2_verified_donor_tok0, arm_order, seed=seed + 12, n_boot=n_boot
    )
    b2_by_group: dict[str, Any] = {}
    for gid in sorted(b2_groups_tok.keys()):
        sub = [r for r in rows_b2 if r["group_id"] == gid]
        b2_by_group[gid] = {
            "n": len(sub),
            "shared_prefix": sub[0]["shared_prefix"] if sub else None,
            "verified_same_first_tok": bool(b2_group_verified.get(gid, False)),
            "verified_with_donor_tok0": bool(b2_group_verified_with_donor_tok0.get(gid, False)),
            "plato_relay_acc": _safe_mean([1.0 if r["arms"]["plato_relay"]["acc_hop2"] else 0.0 for r in sub]),
            "wu_1tok_handoff_acc": _safe_mean([1.0 if r["arms"]["wu_1tok_handoff"]["acc_hop2"] else 0.0 for r in sub]),
            "text_relay_5tok_acc": _safe_mean([1.0 if r["arms"]["text_relay_5tok"]["acc_hop2"] else 0.0 for r in sub]),
            "late_to_l0_single_slot_acc": _safe_mean(
                [1.0 if r["arms"]["late_to_l0_single_slot"]["acc_hop2"] else 0.0 for r in sub]
            ),
            "shuffled_r_acc": _safe_mean([1.0 if r["arms"]["shuffled_r"]["acc_hop2"] else 0.0 for r in sub]),
        }
    b2_summary["by_group"] = b2_by_group

    # Benchmark 3 summaries (overall + per-language + latin vs non-latin scripts)
    b3_summary = summarize_benchmark_slice(rows_b3, arm_order, seed=seed + 20, n_boot=n_boot)
    b3_by_lang: dict[str, Any] = {}
    for lang in ("fr", "es", "de", "ru", "ja"):
        sub = [r for r in rows_b3 if r["language"] == lang]
        b3_by_lang[lang] = summarize_benchmark_slice(sub, arm_order, seed=seed + 21, n_boot=min(500, n_boot))
        b3_by_lang[lang]["donor_hop1_acc_native"] = _safe_mean(
            [1.0 if r["donor_hop1_acc_native"] else 0.0 for r in sub]
        )
    b3_summary["by_language"] = b3_by_lang
    b3_summary["by_script_family"] = {
        "latin_exonyms_fr_es_de": summarize_benchmark_slice(
            [r for r in rows_b3 if r["language"] in ("fr", "es", "de")],
            arm_order,
            seed=seed + 22,
            n_boot=min(1000, n_boot),
        ),
        "non_latin_ru_ja": summarize_benchmark_slice(
            [r for r in rows_b3 if r["language"] in ("ru", "ja")],
            arm_order,
            seed=seed + 23,
            n_boot=min(1000, n_boot),
        ),
    }

    summary: dict[str, Any] = {
        "probe": "probe2_plato_relay",
        "config": {
            "donor": args.donor,
            "target": args.target,
            "device": str(device),
            "dtype": str(dtype),
            "linalg_device": str(linalg_dev),
            "n_fit_requested": int(args.n_fit),
            "n_val_requested": int(args.n_val),
            "n_test_requested": int(args.n_test),
            "batch_size": int(args.batch_size),
            "sequential_models": bool(args.sequential_models),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "seed": seed,
            "donor_late_fracs": list(DONOR_LATE_FRACS),
            "donor_mid_doc_frac": DONOR_MID_DOC_FRAC,
            "recip_mid_fracs": list(RECIP_MID_FRACS),
            "donor_late_layers": donor_late_layers,
            "donor_mid_doc_layer": int(donor_mid_doc_layer),
            "recip_mid_layers": recip_mid_layers,
        },
        "models": {
            "donor": donor_adapter_summary,
            "donor_startup_sanity_passed": bool(donor_sanity["passed"]),
            "recipient": recip_adapter.summary(),
            "recipient_startup_sanity_passed": bool(recip_sanity["passed"]),
        },
        "overlap_audit": overlap_audit_final,
        "selected_layers": {
            "best_l_late": int(best_l_late),
            "best_l_mid": int(best_l_mid),
            "best_l_late_l0_single_slot": int(best_l_late_l0),
            "donor_mid_doc_layer": int(donor_mid_doc_layer),
        },
        "maps_metadata": {
            "plato_relay": {
                "kind": map_plato_relay.kind,
                "d_A": map_plato_relay.d_A,
                "d_B": map_plato_relay.d_B,
                "n_train": map_plato_relay.n_train,
                "effective_rank": int(map_plato_relay.metadata.get("effective_rank", map_plato_relay.rank)),
                "truncated_to_sample_rank": bool(map_plato_relay.metadata.get("truncated_to_sample_rank", False)),
                "s_pk": float(map_plato_relay.s_pk),
                "s_push": float(map_plato_relay.s_push),
                "train_cos_mean": float(map_plato_relay.metadata.get("train_cos_mean", 0.0)),
                "svd_dtype": map_plato_relay.metadata.get("svd_dtype"),
            },
            "late_to_l0_single_slot": {
                "kind": map_late_to_l0.kind,
                "n_train": map_late_to_l0.n_train,
                "truncated_to_sample_rank": bool(map_late_to_l0.metadata.get("truncated_to_sample_rank", False)),
                "s_push": float(map_late_to_l0.s_push),
                "train_cos_mean": float(map_late_to_l0.metadata.get("train_cos_mean", 0.0)),
            },
            "shuffled_l0": {
                "kind": map_shuffled_l0.kind,
                "n_fixed_points": int(map_shuffled_l0.metadata.get("n_fixed_points", -1)),
                "within_relation_frac": float(map_shuffled_l0.metadata.get("within_relation_frac", 0.0)),
                "train_cos_mean": float(map_shuffled_l0.metadata.get("train_cos_mean", 0.0)),
            },
            "mid_doc_swap": {
                "kind": map_mid_doc.kind,
                "n_train": map_mid_doc.n_train,
                "truncated_to_sample_rank": bool(map_mid_doc.metadata.get("truncated_to_sample_rank", False)),
                "s_push": float(map_mid_doc.s_push),
                "train_cos_mean": float(map_mid_doc.metadata.get("train_cos_mean", 0.0)),
            },
            "pca256": {
                "kind": map_pca256.kind,
                "rank": int(map_pca256.rank),
                "var_explained_A": float(map_pca256.metadata.get("var_explained_A", 0.0)),
                "var_explained_B": float(map_pca256.metadata.get("var_explained_B", 0.0)),
            },
            "shuffled_r": {
                "kind": map_shuffled_r.kind,
                "n_fixed_points": int(map_shuffled_r.metadata.get("n_fixed_points", -1)),
                "within_relation_frac": float(map_shuffled_r.metadata.get("within_relation_frac", 0.0)),
                "truncated_to_sample_rank": bool(map_shuffled_r.metadata.get("truncated_to_sample_rank", False)),
                "train_cos_mean": float(map_shuffled_r.metadata.get("train_cos_mean", 0.0)),
            },
        },
        "validation_heatmap_5x5": val_heatmap,
        "validation_l0_sweep": val_l0_sweep,
        "benchmarks": {
            "bench1_popqa_memo": b1_summary,
            "bench2_same_first_token": b2_summary,
            "bench3_plato_babel": b3_summary,
        },
        "timing_sec": {
            "donor_stage": round(donor_elapsed, 2),
            "recip_and_eval_stage": round(time.perf_counter() - t_recip, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }

    # Verify zero NaN/Inf anywhere before atomic persistence.
    assert_no_nan_inf(summary, "summary")
    assert_no_nan_inf(per_fact_records, "per_fact")

    summary_path = atomic_write_json(out_dir / "plato_relay_summary.json", summary)
    per_fact_path = atomic_write_jsonl(out_dir / "plato_relay_per_fact.jsonl", per_fact_records)

    print(f"[Plato-Relay] Wrote summary -> {summary_path}")
    print(f"[Plato-Relay] Wrote per-fact -> {per_fact_path} ({len(per_fact_records)} rows)")
    for bname, bres in (
        ("Bench1 (PopQA Memo)", b1_summary),
        ("Bench2 (Same-First-Tok)", b2_summary),
        ("Bench3 (Plato-Babel)", b3_summary),
    ):
        if bres["n"] > 0:
            pr = bres["arms"]["plato_relay"]
            l0 = bres["arms"]["late_to_l0_single_slot"]
            wu = bres["arms"]["wu_1tok_handoff"]
            t5 = bres["arms"]["text_relay_5tok"]
            sh = bres["arms"]["shuffled_r"]
            print(
                f"  {bname:24s} (n={bres['n']:3d}) | "
                f"Plato-Relay={pr['acc_hop2']:.3f} (NetΔLP0={pr['mean_net_dlp0']:+.2f}) | "
                f"1-Tok W_U={wu['acc_hop2']:.3f} | "
                f"5-Tok Text={t5['acc_hop2']:.3f} | "
                f"Late->L0={l0['acc_hop2']:.3f} (NetΔLP0={l0['mean_net_dlp0']:+.2f}) | "
                f"Shuffled_R={sh['acc_hop2']:.3f}"
            )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe 2: Compositional Late -> Mid Plato-Relay (Cross-Family Multi-Hop Context Teleport)"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--out-dir", type=str, default="results/rapid_probes/plato_relay")
    parser.add_argument("--n-fit", type=int, default=4200)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", type=str, choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument(
        "--device",
        type=str,
        choices=("cuda", "cpu", "auto"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--sequential-models",
        action="store_true",
        help="Run Donor first, keep Donor states on CPU, free Donor VRAM, then load Recipient (for 30B MoE).",
    )
    parser.add_argument(
        "--dryrun-synthetic",
        action="store_true",
        help="Run weight-free synthetic end-to-end verification on tiny Dense->MoE models.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_plato_relay_probe(args)


if __name__ == "__main__":
    main()
