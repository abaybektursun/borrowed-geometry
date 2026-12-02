"""Multi-Layer Simultaneous Circuit Patching, Attribution & MIB Evaluation Engine (U1 Stage-1B).

Implements the exact Stage-1B multi-layer circuit discovery & circularity benchmark suite
across 5-layer MLP bands (e.g., Llama-3.1-8B `[10, 12, 14, 16, 18]` and Gemma-2-2B
`[4, 6, 8, 10, 12]`) on standard contrastive circuit benchmarks (`SVA` and `MIB IOI`):

  1. Contrastive Pair Loading & Standard MIB/SVA Filtering (`prepare_contrastive_pairs`):
     - Strict single-token target verification (`len(good_ids) == 1`, `len(bad_ids) == 1`).
     - Base-model filtering requiring `logit(good) > logit(bad)` on clean prompts AND
       `logit(bad) > logit(good)` on corrupt prompts, failing loudly if `< 60%` pass.
     - Stratified balancing across SVA constructions (`simple`, `nounpp`, `rc_attractor`).
  2. Multi-Layer Simultaneous Patching Engine (`MultiLayerCircuitEvaluator`):
     - Step 1: Single-pass clean & corrupt state capture `(x_resid, m_raw, m_post, ln2_norm,
       ln2_unit_rms, mlp_acts)` across all 5 layers simultaneously, exact fp32 full-vocab KL
       `KL(p_M || p_∅)` & logit-diff margins `m(M), m(∅)`, plus the 5-layer simultaneous
       ceiling `C_all5` (`do(m_out[L] = m_clean[L])` across all 5 layers).
     - Step 2: Simultaneous 5-layer gradient extraction in fp32 (micro-batched):
       - `AtP`: 1 backward of `m = z[good] - z[bad]` at corrupt input -> all 5 layers.
       - `RelP (no-AH)` & `RelP (AH)`: 1 backward under `relp_context` (with exact hook
         ordering on Gemma-2 `post_feedforward_layernorm` + `apply_softcap_relp`) -> all 5 layers.
       - `IG-10`: 10-point Gauss-Legendre joint 5-layer path integral along
         `m_corrupt[L] + alpha_q * (m_clean[L] - m_corrupt[L])` with exact completeness
         `sum_L <g_ig10[L], m_clean[L] - m_corrupt[L]> == m(C_all5) - m(∅)`.
       - `Unsup J_top16`: centered top-16 logit Jacobian across all 5 layers.
     - Step 3: Simultaneous 5-layer sparse circuit evaluation (`+dx` and paired `-dx`) with
       exact `F_LD`, `F_LD_band`, `F_KL`, Rademacher `odd_m`/`even_m`/`odd_z_tilde_good`,
       and MIB `CPR`/`CMD` trapezoidal AUC across normalized log-budget `K_total`.
  3. Pooled Multi-Layer Selector & Null Engine (`MultiLayerBasisContext`,
     `compute_multilayer_selector_arms`):
     - Pooled global top-`K_total` selection across all 5 layers simultaneously.
     - Covers all 3 aggregation regimes (12 selectors):
       - Label-free per-item cures: `blind`, `unsup_jlens`
       - Circular per-item selectors: `atp_signed`, `atp_unsigned`, `relp_1bwd_no_ah`,
         `relp_1bwd_ah`, `ig_10`
       - Dataset-level in-sample vs strictly held-out 2-fold CV (`S_K^global(train) -> test`):
         `atp_insample`, `atp_prompt_split`, `relp_insample`, `relp_prompt_split`,
         `ig10_prompt_split`
     - Evaluates all 6 variants per `(basis, selector, K_total)`:
       `native`, `q2pi_D_raw`, `q2pi_D_norm_matched`, `q_resid_d_norm_matched`,
       `pure_noise_raw`, `pure_noise_norm_matched`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.data import (
    AnswerTokenizationError,
    compute_teacher_forced_answer_ids,
)
from studies.keygraft.lib.fork_engine import (
    PrefixForkCache,
    _apply_lm_head,
    _select_readout_tensor,
    capture_prefix_inputs,
    resolve_decoder_stack,
)
from studies.keygraft.lib.hooks import (
    FastOrthogonalTransform,
    _ensure_adapter,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import (
    LayerSpec,
    ModelAdapter,
    get_rmsnorm_eps,
)
from studies.rapid_probes.probe_plato_relay import (
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _get_input_device,
)

from .basis_algebra import (
    LinearizedPostFFNBasis,
    _matmul_c_by_WT_chunked,
    _matmul_g_by_W_chunked,
    materialize_orthogonal_matrix,
    sample_matched_pure_noise_delta_c,
)
from .benchmarks import (
    ContrastivePairItem,
    load_mib_ioi_dataset,
    load_sva_dataset,
)
from .relp_autograd import apply_softcap_relp, relp_context
from .schema import compute_mean_centered_logits, paired_odd_even
from .suffix_engine import _slice_prefix_cache

STAGE1B_SCHEMA_VERSION: str = "u1_stage1b.0"

STAGE1B_SELECTORS: tuple[str, ...] = (
    # Per-item label-free cures
    "blind",
    "unsup_jlens",
    # Per-item circular selectors
    "atp_signed",
    "atp_unsigned",
    "relp_1bwd_no_ah",
    "relp_1bwd_ah",
    "ig_10",
    # Dataset-level in-sample vs strictly held-out 2-fold prompt-split
    "atp_insample",
    "atp_prompt_split",
    "relp_insample",
    "relp_prompt_split",
    "ig10_prompt_split",
)

STAGE1B_VARIANTS: tuple[str, ...] = (
    "native",
    "q2pi_D_raw",
    "q2pi_D_norm_matched",
    "q_resid_d_norm_matched",
    "pure_noise_raw",
    "pure_noise_norm_matched",
)

SIGNED_OR_DATASET_SELECTORS: frozenset[str] = frozenset(
    {
        "atp_signed",
        "relp_1bwd_no_ah",
        "relp_1bwd_ah",
        "ig_10",
        "atp_insample",
        "atp_prompt_split",
        "relp_insample",
        "relp_prompt_split",
        "ig10_prompt_split",
    }
)

DATASET_INSAMPLE_GRAD_MAP: dict[str, str] = {
    "atp_insample": "atp",
    "relp_insample": "relp_ah",
}

DATASET_SPLIT_GRAD_MAP: dict[str, str] = {
    "atp_prompt_split": "atp",
    "relp_prompt_split": "relp_ah",
    "ig10_prompt_split": "ig10",
}


# ===========================================================================
# 1. Core Dataclasses & Helpers
# ===========================================================================


@dataclass
class ContrastiveCircuitItem:
    """Verified single-token contrastive pair `(clean, corrupt)` for multi-layer circuit eval."""

    item_id: str
    benchmark: str  # "sva" | "mib_ioi"
    p_clean: str
    p_corrupt: str
    gold_answer: str
    corrupt_answer: str
    good_tid: int
    bad_tid: int
    clean_ids: list[int]
    corrupt_ids: list[int]
    pos_clean: int
    pos_corrupt: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.good_tid = int(self.good_tid)
        self.bad_tid = int(self.bad_tid)
        self.pos_clean = int(self.pos_clean)
        self.pos_corrupt = int(self.pos_corrupt)
        if self.good_tid < 0 or self.bad_tid < 0 or self.good_tid == self.bad_tid:
            raise ValueError(
                f"Invalid target token IDs for {self.item_id}: good={self.good_tid}, bad={self.bad_tid}"
            )
        if not self.clean_ids or not self.corrupt_ids:
            raise ValueError(f"Empty token sequence for {self.item_id}")
        if not (0 <= self.pos_clean < len(self.clean_ids)):
            raise ValueError(f"pos_clean={self.pos_clean} out of range for len={len(self.clean_ids)}")
        if not (0 <= self.pos_corrupt < len(self.corrupt_ids)):
            raise ValueError(
                f"pos_corrupt={self.pos_corrupt} out of range for len={len(self.corrupt_ids)}"
            )


@dataclass
class LayerCapturedStates:
    """Clean and corrupt fp32 activations captured at the final decision token of one layer."""

    layer: int
    clean_x_resid: torch.Tensor  # [N, d] fp32 CPU
    corrupt_x_resid: torch.Tensor  # [N, d] fp32 CPU
    clean_m_raw: torch.Tensor  # [N, d] fp32 CPU
    corrupt_m_raw: torch.Tensor  # [N, d] fp32 CPU
    clean_m_post: torch.Tensor  # [N, d] fp32 CPU
    corrupt_m_post: torch.Tensor  # [N, d] fp32 CPU
    clean_ln2_norm: torch.Tensor  # [N, d] fp32 CPU
    corrupt_ln2_norm: torch.Tensor  # [N, d] fp32 CPU
    clean_ln2_unit_rms: torch.Tensor  # [N, d] fp32 CPU
    corrupt_ln2_unit_rms: torch.Tensor  # [N, d] fp32 CPU
    clean_mlp_acts: torch.Tensor | None  # [N, D_mlp] fp32 CPU
    corrupt_mlp_acts: torch.Tensor | None  # [N, D_mlp] fp32 CPU


@dataclass
class MultiLayerAttributionSignals:
    """Per-layer fp32 attribution gradients and unsupervised top-M Jacobians across all band layers."""

    layers: tuple[int, ...]
    grad_atp: dict[int, torch.Tensor]  # L -> [N, d] fp32 CPU
    grad_relp_no_ah: dict[int, torch.Tensor]  # L -> [N, d] fp32 CPU
    grad_relp_ah: dict[int, torch.Tensor]  # L -> [N, d] fp32 CPU
    grad_ig10: dict[int, torch.Tensor]  # L -> [N, d] fp32 CPU
    jac_topm: dict[int, torch.Tensor]  # L -> [N, M, d] fp32 CPU
    fold_ids: torch.Tensor  # [N] long in {0, 1}


@dataclass
class _CorruptChunk:
    """Length-grouped right-padded corrupt prompt chunk with cached PrefixForkCache."""

    orig_indices: list[int]
    input_ids: torch.Tensor  # [B, T] long on in_dev
    attention_mask: torch.Tensor  # [B, T] long on in_dev
    readout_positions: list[int]  # final decision token pos per item in chunk
    prefix_cache: PrefixForkCache
    p_M: torch.Tensor  # [B, V] fp32 on in_dev (or CPU if vocab huge? 24*256k*4=24MB -> fits easily)
    log_p_M: torch.Tensor  # [B, V] fp32 on in_dev
    good_tids: list[int]
    bad_tids: list[int]


def _mean_se(arr: np.ndarray) -> tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(finite))
    se = float(np.std(finite, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _mlp_out_module(spec: LayerSpec) -> nn.Module:
    """Canonical MLP output module entering the residual stream (`post_ffn_norm` on Gemma-2, else `mlp_block`)."""
    if spec.has_post_ffn_norm and spec.post_ffn_norm is not None:
        return spec.post_ffn_norm
    return spec.mlp_block


def _resolve_pad_id(tokenizer: Any) -> int:
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            return int(val)
    return 0


def _right_pad_batch(
    seq_list: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Right-pad variable-length token ID sequences -> `(input_ids, attention_mask, last_positions)`."""
    b_sz = len(seq_list)
    max_len = max(len(s) for s in seq_list)
    inp = torch.full((b_sz, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((b_sz, max_len), dtype=torch.long, device=device)
    last_pos: list[int] = []
    for i, s in enumerate(seq_list):
        L = len(s)
        inp[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :L] = 1
        last_pos.append(L - 1)
    return inp, mask, last_pos


def make_balanced_fold_ids(items: Sequence[ContrastiveCircuitItem]) -> torch.Tensor:
    """Create deterministic 50/50 2-fold assignment `[N]` in `{0, 1}`, stratified by construction if SVA."""
    n = len(items)
    if n < 2:
        raise ValueError(f"2-fold prompt_split requires >= 2 items, got {n}")
    fold_ids = torch.zeros((n,), dtype=torch.long)
    # Stratify by construction (SVA) or single group (MIB-IOI) with deterministic interleaving
    buckets: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        key = str(it.metadata.get("construction", "default"))
        buckets.setdefault(key, []).append(i)
    counter = 0
    for key in sorted(buckets.keys()):
        for idx in buckets[key]:
            fold_ids[idx] = counter % 2
            counter += 1
    return fold_ids


# ===========================================================================
# 2. Contrastive Benchmark Loading & Standard MIB/SVA Filtering
# ===========================================================================


def _verify_single_token_pair(
    raw: ContrastivePairItem,
    tokenizer: Any,
) -> ContrastiveCircuitItem | None:
    """Verify strict single-token answers on BOTH clean and corrupt prompts."""
    try:
        clean_ids, g_ids = compute_teacher_forced_answer_ids(
            tokenizer, raw.p_clean, raw.gold_answer, add_special_tokens=True
        )
        corrupt_ids, b_ids = compute_teacher_forced_answer_ids(
            tokenizer, raw.p_corrupt, raw.corrupt_answer, add_special_tokens=True
        )
    except AnswerTokenizationError:
        return None
    if len(g_ids) != 1 or len(b_ids) != 1:
        return None
    good_tid, bad_tid = int(g_ids[0]), int(b_ids[0])
    if good_tid == bad_tid or good_tid < 0 or bad_tid < 0:
        return None
    return ContrastiveCircuitItem(
        item_id=raw.item_id,
        benchmark=raw.benchmark,
        p_clean=raw.p_clean,
        p_corrupt=raw.p_corrupt,
        gold_answer=raw.gold_answer,
        corrupt_answer=raw.corrupt_answer,
        good_tid=good_tid,
        bad_tid=bad_tid,
        clean_ids=[int(x) for x in clean_ids],
        corrupt_ids=[int(x) for x in corrupt_ids],
        pos_clean=len(clean_ids) - 1,
        pos_corrupt=len(corrupt_ids) - 1,
        metadata=dict(raw.metadata),
    )


@torch.no_grad()
def _score_candidate_margins(
    model: nn.Module,
    tokenizer: Any,
    candidates: Sequence[ContrastiveCircuitItem],
    *,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched forward passes on clean & corrupt prompts and return `(m_clean, m_corrupt)` in fp64."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    pad_id = _resolve_pad_id(tokenizer)
    n = len(candidates)
    m_clean = np.empty(n, dtype=np.float64)
    m_corrupt = np.empty(n, dtype=np.float64)
    bs = max(1, int(batch_size))

    for is_corrupt, out_arr in ((False, m_clean), (True, m_corrupt)):
        seq_all = [c.corrupt_ids if is_corrupt else c.clean_ids for c in candidates]
        order = sorted(range(n), key=lambda i: len(seq_all[i]))
        for s0 in range(0, n, bs):
            idxs = order[s0 : min(n, s0 + bs)]
            inp, mask, last_pos = _right_pad_batch([seq_all[i] for i in idxs], pad_id, in_dev)
            out = _forward_with_optional_kwargs(model, inp, attention_mask=mask)
            logits = _extract_logits_from_output(out)
            b_idx = torch.arange(len(idxs), device=logits.device, dtype=torch.long)
            pos_t = torch.tensor(last_pos, device=logits.device, dtype=torch.long)
            last_logits = logits[b_idx, pos_t].float()  # [B, V] fp32
            for bi, oi in enumerate(idxs):
                g_t = candidates[oi].good_tid
                b_t = candidates[oi].bad_tid
                out_arr[oi] = float((last_logits[bi, g_t] - last_logits[bi, b_t]).item())

    return m_clean, m_corrupt


def prepare_contrastive_pairs(
    model: nn.Module,
    tokenizer: Any,
    benchmark: str,
    *,
    n_eval: int = 100,
    synthetic: bool = False,
    seed: int = 42,
    batch_size: int = 24,
    min_pass_rate: float = 0.60,
    max_candidates: int | None = None,
) -> tuple[list[ContrastiveCircuitItem], dict[str, Any]]:
    """Load, single-token verify, and MIB/SVA base-model filter contrastive pairs.

    Filters strictly for:
      - `logit(good) > logit(bad)` on clean prompt (`m_clean > 0`), AND
      - `logit(bad) > logit(good)` on corrupt prompt (`m_corrupt < 0`).
    Fails loudly if `< min_pass_rate` (`0.60`) pass or if fewer than `n_eval` pass!
    Balances SVA across `simple`, `nounpp`, `rc_attractor`.
    """
    bench = str(benchmark).strip().lower()
    if bench not in ("sva", "mib_ioi"):
        raise ValueError(f"Unsupported benchmark={benchmark!r}; expected 'sva' or 'mib_ioi'")

    n_req = int(n_eval)
    n_pool = int(max_candidates) if max_candidates is not None else max(250, n_req * 3)

    if bench == "sva":
        raw_items = load_sva_dataset(
            n_eval=n_pool,
            construction="mixed",
            tokenizer=None,
            synthetic=synthetic,
            seed=seed,
        )
    else:
        raw_items = load_mib_ioi_dataset(
            n_eval=n_pool,
            split="dev",
            counterfactual_key="s2_io_flip_counterfactual",
            tokenizer=None,
            synthetic=synthetic,
            seed=seed,
        )
        # Top up from train/test splits if dev has fewer raw items than requested pool
        if (not synthetic) and len(raw_items) < max(n_req * 2, 160):
            seen_clean = {it.p_clean for it in raw_items}
            for extra_split in ("test", "train"):
                if len(raw_items) >= n_pool:
                    break
                try:
                    extra = load_mib_ioi_dataset(
                        n_eval=n_pool,
                        split=extra_split,
                        counterfactual_key="s2_io_flip_counterfactual",
                        tokenizer=None,
                        synthetic=False,
                        seed=seed + 17,
                    )
                    for it in extra:
                        if it.p_clean not in seen_clean:
                            seen_clean.add(it.p_clean)
                            raw_items.append(it)
                            if len(raw_items) >= n_pool:
                                break
                except Exception:
                    continue

    # Deduplicate by (p_clean, p_corrupt, gold_answer, corrupt_answer) and enforce strict single-token verification
    single_tok: list[ContrastiveCircuitItem] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()
    for r in raw_items:
        key = (r.p_clean, r.p_corrupt, r.gold_answer, r.corrupt_answer)
        if key in seen_pairs:
            continue
        verified = _verify_single_token_pair(r, tokenizer)
        if verified is not None:
            seen_pairs.add(key)
            single_tok.append(verified)
            if len(single_tok) >= n_pool:
                break

    if len(single_tok) < n_req:
        raise RuntimeError(
            f"[{bench}] Only {len(single_tok)} single-token contrastive pairs found "
            f"(requested n_eval={n_req} from {len(raw_items)} raw candidates)."
        )

    m_clean, m_corrupt = _score_candidate_margins(model, tokenizer, single_tok, batch_size=batch_size)
    clean_ok = m_clean > 0.0
    corrupt_ok = m_corrupt < 0.0
    both_ok = clean_ok & corrupt_ok

    n_cand = len(single_tok)
    n_passed = int(both_ok.sum())
    pass_rate = float(n_passed / max(1, n_cand))
    clean_pass_rate = float(clean_ok.sum() / max(1, n_cand))
    corrupt_pass_rate = float(corrupt_ok.sum() / max(1, n_cand))

    if pass_rate < float(min_pass_rate):
        raise RuntimeError(
            f"[{bench}] Base-model MIB/SVA filter pass rate FAILED: "
            f"{n_passed}/{n_cand} ({pass_rate:.1%}) < required {min_pass_rate:.1%} "
            f"(clean_ok={clean_pass_rate:.1%}, corrupt_ok={corrupt_pass_rate:.1%})."
        )
    if n_passed < n_req:
        raise RuntimeError(
            f"[{bench}] Only {n_passed}/{n_cand} candidates passed MIB/SVA filter, "
            f"fewer than requested n_eval={n_req}."
        )

    passed_indices = [i for i in range(n_cand) if bool(both_ok[i])]

    # For SVA, balance evenly across ("simple", "nounpp", "rc_attractor") round-robin!
    if bench == "sva":
        buckets: dict[str, list[int]] = {"simple": [], "nounpp": [], "rc_attractor": []}
        other: list[int] = []
        for idx in passed_indices:
            c_type = str(single_tok[idx].metadata.get("construction", ""))
            if c_type in buckets:
                buckets[c_type].append(idx)
            else:
                other.append(idx)
        chosen: list[int] = []
        cursors = {k: 0 for k in buckets}
        order_keys = ("simple", "nounpp", "rc_attractor")
        while len(chosen) < n_req:
            added_any = False
            for k in order_keys:
                if len(chosen) >= n_req:
                    break
                if cursors[k] < len(buckets[k]):
                    chosen.append(buckets[k][cursors[k]])
                    cursors[k] += 1
                    added_any = True
            if not added_any:
                break
        if len(chosen) < n_req:
            for idx in other:
                chosen.append(idx)
                if len(chosen) >= n_req:
                    break
        selected = [single_tok[i] for i in chosen[:n_req]]
        sel_m_clean = m_clean[chosen[:n_req]]
        sel_m_corrupt = m_corrupt[chosen[:n_req]]
    else:
        chosen = passed_indices[:n_req]
        selected = [single_tok[i] for i in chosen]
        sel_m_clean = m_clean[chosen]
        sel_m_corrupt = m_corrupt[chosen]

    const_counts: dict[str, int] = {}
    for it in selected:
        ct = str(it.metadata.get("construction", bench))
        const_counts[ct] = const_counts.get(ct, 0) + 1

    stats: dict[str, Any] = {
        "benchmark": bench,
        "n_raw_candidates": len(raw_items),
        "n_single_token_candidates": n_cand,
        "n_passed": n_passed,
        "pass_rate": pass_rate,
        "clean_pass_rate": clean_pass_rate,
        "corrupt_pass_rate": corrupt_pass_rate,
        "min_pass_rate": float(min_pass_rate),
        "n_selected": len(selected),
        "selected_mean_m_clean": float(np.mean(sel_m_clean)),
        "selected_mean_m_corrupt": float(np.mean(sel_m_corrupt)),
        "selected_min_m_clean": float(np.min(sel_m_clean)),
        "selected_max_m_corrupt": float(np.max(sel_m_corrupt)),
        "construction_counts": const_counts,
    }
    return selected, stats


# ===========================================================================
# 3. Multi-Layer Simultaneous Patching & Attribution Engine
# ===========================================================================


class MultiLayerCircuitEvaluator:
    """Simultaneous 5-layer MLP patching, paired Rademacher grading, and 1-pass multi-layer
    attribution engine (`AtP`, `RelP no-AH`, `RelP AH`, `IG-10`, `Unsup J_top16`).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        layers: Sequence[int],
        items: Sequence[ContrastiveCircuitItem],
        *,
        batch_size: int = 24,
        grad_batch_size: int = 8,
        patch_mode: str = "replace",  # "replace" (Pearl do: m_corrupt + dx) | "add" (m_live + dx)
    ) -> None:
        if not layers:
            raise ValueError("layers must be non-empty")
        if patch_mode not in ("replace", "add"):
            raise ValueError(f"Unsupported patch_mode={patch_mode!r}; expected 'replace' or 'add'")
        if len(items) == 0:
            raise ValueError("items must be non-empty")

        self.model = model
        self.tokenizer = tokenizer
        self.adapter: ModelAdapter = _ensure_adapter(model)
        self.stack = resolve_decoder_stack(model)
        self.in_dev = _get_input_device(self.adapter)
        self.pad_id = _resolve_pad_id(tokenizer)
        self.layers: tuple[int, ...] = tuple(sorted({int(l) for l in layers}))
        self.start_layer: int = self.layers[0]
        self.items: list[ContrastiveCircuitItem] = list(items)
        self.n_items: int = len(self.items)
        self.batch_size: int = max(1, int(batch_size))
        self.grad_batch_size: int = max(1, int(grad_batch_size))
        self.patch_mode: str = str(patch_mode)
        self.good_tids: list[int] = [int(it.good_tid) for it in self.items]
        self.bad_tids: list[int] = [int(it.bad_tid) for it in self.items]

        for l_idx in self.layers:
            if not (0 <= l_idx < self.adapter.n_layers):
                raise ValueError(f"Layer {l_idx} out of range [0, {self.adapter.n_layers})")

        self.layer_specs: dict[int, LayerSpec] = {l: self.adapter.get_layer(l) for l in self.layers}
        self.has_post_ffn_norm: bool = any(s.has_post_ffn_norm for s in self.layer_specs.values())

        # Step 1: Capture clean & corrupt states across ALL layers in single forward passes!
        clean_cap, z_M = self._capture_all_layers_pass(is_corrupt=False)
        corrupt_cap, z_empty = self._capture_all_layers_pass(is_corrupt=True)

        self.layer_states: dict[int, LayerCapturedStates] = {}
        for l_idx in self.layers:
            self.layer_states[l_idx] = LayerCapturedStates(
                layer=l_idx,
                clean_x_resid=clean_cap[l_idx]["x_resid"],
                corrupt_x_resid=corrupt_cap[l_idx]["x_resid"],
                clean_m_raw=clean_cap[l_idx]["m_raw"],
                corrupt_m_raw=corrupt_cap[l_idx]["m_raw"],
                clean_m_post=clean_cap[l_idx]["m_post"],
                corrupt_m_post=corrupt_cap[l_idx]["m_post"],
                clean_ln2_norm=clean_cap[l_idx]["ln2_norm"],
                corrupt_ln2_norm=corrupt_cap[l_idx]["ln2_norm"],
                clean_ln2_unit_rms=clean_cap[l_idx]["ln2_unit_rms"],
                corrupt_ln2_unit_rms=corrupt_cap[l_idx]["ln2_unit_rms"],
                clean_mlp_acts=clean_cap[l_idx]["mlp_acts"],
                corrupt_mlp_acts=corrupt_cap[l_idx]["mlp_acts"],
            )

        # Clean & corrupt reference logit statistics (fp32 -> fp64)
        self.log_p_M_cpu: torch.Tensor = F.log_softmax(z_M, dim=-1).cpu()  # [N, V] fp32
        self.p_M_cpu: torch.Tensor = self.log_p_M_cpu.exp()  # [N, V] fp32
        log_p_empty = F.log_softmax(z_empty, dim=-1)
        zt_M = compute_mean_centered_logits(z_M)
        zt_empty = compute_mean_centered_logits(z_empty)

        idx_n = torch.arange(self.n_items, dtype=torch.long)
        g_t = torch.tensor(self.good_tids, dtype=torch.long)
        b_t = torch.tensor(self.bad_tids, dtype=torch.long)

        self.m_M: np.ndarray = (z_M[idx_n, g_t] - z_M[idx_n, b_t]).double().cpu().numpy()
        self.m_empty: np.ndarray = (z_empty[idx_n, g_t] - z_empty[idx_n, b_t]).double().cpu().numpy()
        self.ztg_M: np.ndarray = zt_M[idx_n, g_t].double().cpu().numpy()
        self.ztg_empty: np.ndarray = zt_empty[idx_n, g_t].double().cpu().numpy()
        self.kl_M_empty: np.ndarray = (
            (self.p_M_cpu * (self.log_p_M_cpu - log_p_empty.cpu()))
            .sum(dim=-1)
            .clamp_min(0.0)
            .double()
            .numpy()
        )
        del z_M, z_empty, log_p_empty, zt_M, zt_empty

        # Build length-sorted corrupt chunks with PrefixForkCache at `start_layer = min(layers)`!
        self._chunks: list[_CorruptChunk] = self._build_corrupt_chunks()

        # Full clean-minus-corrupt MLP delta per layer
        self.full_clean_deltas: dict[int, torch.Tensor] = {
            l: (self.layer_states[l].clean_m_post - self.layer_states[l].corrupt_m_post).contiguous()
            for l in self.layers
        }

        # Evaluate 5-layer simultaneous ceiling C_all5!
        ceil_raw = self.eval_deltas_raw(self.full_clean_deltas)
        self.m_all5: np.ndarray = ceil_raw["m"]
        self.ztg_all5: np.ndarray = ceil_raw["z_tilde_good"]
        self.kl_M_all5: np.ndarray = ceil_raw["kl_M_C"]
        self.acc_all5: np.ndarray = ceil_raw["acc_clean_pred"]

        # Exact dataset-level denominators for MIB F_LD, F_LD_band, F_KL
        self.denom_m: float = float(np.mean(self.m_M - self.m_empty))
        self.denom_m_all5: float = float(np.mean(self.m_all5 - self.m_empty))
        self.denom_kl: float = float(np.mean(self.kl_M_empty))
        self.F_LD_all5: float = (
            float(self.denom_m_all5 / self.denom_m) if abs(self.denom_m) > 1e-12 else float("nan")
        )
        self.F_KL_all5: float = (
            float(1.0 - float(np.mean(self.kl_M_all5)) / self.denom_kl)
            if self.denom_kl > 1e-12
            else float("nan")
        )

    @property
    def d_model(self) -> int:
        return int(self.adapter.d_model)

    @property
    def vocab_size(self) -> int:
        return int(self.adapter.vocab_size)

    def reference_summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary of clean, corrupt, and 5-layer ceiling reference metrics."""
        m_M_m, m_M_se = _mean_se(self.m_M)
        m_0_m, m_0_se = _mean_se(self.m_empty)
        m_5_m, m_5_se = _mean_se(self.m_all5)
        kl_0_m, kl_0_se = _mean_se(self.kl_M_empty)
        kl_5_m, kl_5_se = _mean_se(self.kl_M_all5)
        return {
            "n_items": self.n_items,
            "layers": list(self.layers),
            "patch_mode": self.patch_mode,
            "m_M_mean": _opt_float(m_M_m),
            "m_M_se": _opt_float(m_M_se),
            "m_empty_mean": _opt_float(m_0_m),
            "m_empty_se": _opt_float(m_0_se),
            "m_all5_mean": _opt_float(m_5_m),
            "m_all5_se": _opt_float(m_5_se),
            "denom_m": _opt_float(self.denom_m),
            "denom_m_all5": _opt_float(self.denom_m_all5),
            "kl_M_empty_mean": _opt_float(kl_0_m),
            "kl_M_empty_se": _opt_float(kl_0_se),
            "kl_M_all5_mean": _opt_float(kl_5_m),
            "kl_M_all5_se": _opt_float(kl_5_se),
            "F_LD_all5": _opt_float(self.F_LD_all5),
            "F_KL_all5": _opt_float(self.F_KL_all5),
            "acc_all5": _opt_float(float(np.mean(self.acc_all5))),
        }

    # -----------------------------------------------------------------------
    # Step 1 Helpers: Single-Pass Multi-Layer Capture & PrefixForkCache Build
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _capture_all_layers_pass(
        self,
        *,
        is_corrupt: bool,
    ) -> tuple[dict[int, dict[str, torch.Tensor | None]], torch.Tensor]:
        """Capture `(x_resid, m_raw, m_post, ln2_norm, ln2_unit_rms, mlp_acts)` across ALL band
        layers AND final decision-token logits `[N, V]` (fp32 CPU) in a single batched pass!
        """
        d_m = self.d_model
        out_caps: dict[int, dict[str, torch.Tensor | None]] = {}
        for l_idx in self.layers:
            spec = self.layer_specs[l_idx]
            d_mlp = int(spec.dense_mlp.down_proj.in_features) if spec.dense_mlp is not None else None
            out_caps[l_idx] = {
                "x_resid": torch.empty((self.n_items, d_m), dtype=torch.float32),
                "m_raw": torch.empty((self.n_items, d_m), dtype=torch.float32),
                "m_post": torch.empty((self.n_items, d_m), dtype=torch.float32),
                "ln2_norm": torch.empty((self.n_items, d_m), dtype=torch.float32),
                "ln2_unit_rms": torch.empty((self.n_items, d_m), dtype=torch.float32),
                "mlp_acts": (
                    torch.empty((self.n_items, d_mlp), dtype=torch.float32)
                    if d_mlp is not None
                    else None
                ),
            }
        logits_all = torch.empty((self.n_items, self.vocab_size), dtype=torch.float32)

        seq_all = [it.corrupt_ids if is_corrupt else it.clean_ids for it in self.items]
        order = sorted(range(self.n_items), key=lambda i: len(seq_all[i]))

        # Shared mutable batch state read by hooks
        cur_b_idx: list[torch.Tensor] = []
        cur_pos_t: list[torch.Tensor] = []
        cur_orig: list[list[int]] = []

        handles: list[Any] = []

        def _extract_last(tensor: torch.Tensor) -> torch.Tensor:
            b_t = cur_b_idx[0].to(device=tensor.device)
            p_t = cur_pos_t[0].to(device=tensor.device)
            return tensor[b_t, p_t].detach().float().cpu()

        for l_idx in self.layers:
            spec = self.layer_specs[l_idx]
            has_post = bool(spec.has_post_ffn_norm and spec.post_ffn_norm is not None)
            eps_pre = get_rmsnorm_eps(spec.pre_mlp_norm) if spec.pre_mlp_norm is not None else 1e-6

            def _make_layer_hook(li: int):
                def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    vals = _extract_last(h)
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["x_resid"][oi] = vals[bi]  # type: ignore[index]
                return _hk

            def _make_mlp_hook(li: int, _has_post: bool):
                def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    m = out[0] if isinstance(out, tuple) else out
                    vals = _extract_last(m)
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["m_raw"][oi] = vals[bi]  # type: ignore[index]
                        if not _has_post:
                            out_caps[li]["m_post"][oi] = vals[bi]  # type: ignore[index]
                return _hk

            def _make_post_hook(li: int):
                def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    m = out[0] if isinstance(out, tuple) else out
                    vals = _extract_last(m)
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["m_post"][oi] = vals[bi]  # type: ignore[index]
                return _hk

            def _make_pre_mlp_norm_hook(li: int, _eps: float):
                def _hk(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    x_in = _extract_last(inp[0])
                    x_out = _extract_last(out[0] if isinstance(out, tuple) else out)
                    inv_rms = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + float(_eps))
                    x_unit = x_in * inv_rms
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["ln2_norm"][oi] = x_out[bi]  # type: ignore[index]
                        out_caps[li]["ln2_unit_rms"][oi] = x_unit[bi]  # type: ignore[index]
                return _hk

            def _make_mlp_in_fallback_hook(li: int):
                def _hk(mod: nn.Module, inp: tuple[Any, ...]) -> None:
                    x_in = _extract_last(inp[0])
                    inv_rms = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    x_unit = x_in * inv_rms
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["ln2_norm"][oi] = x_in[bi]  # type: ignore[index]
                        out_caps[li]["ln2_unit_rms"][oi] = x_unit[bi]  # type: ignore[index]
                return _hk

            def _make_down_pre_hook(li: int):
                def _hk(mod: nn.Module, inp: tuple[Any, ...]) -> None:
                    acts = _extract_last(inp[0])
                    for bi, oi in enumerate(cur_orig[0]):
                        out_caps[li]["mlp_acts"][oi] = acts[bi]  # type: ignore[index]
                return _hk

            handles.append(spec.layer.register_forward_hook(_make_layer_hook(l_idx)))
            handles.append(spec.mlp_block.register_forward_hook(_make_mlp_hook(l_idx, has_post)))
            if has_post:
                assert spec.post_ffn_norm is not None
                handles.append(spec.post_ffn_norm.register_forward_hook(_make_post_hook(l_idx)))
            if spec.pre_mlp_norm is not None:
                handles.append(
                    spec.pre_mlp_norm.register_forward_hook(_make_pre_mlp_norm_hook(l_idx, eps_pre))
                )
            else:
                handles.append(spec.mlp_block.register_forward_pre_hook(_make_mlp_in_fallback_hook(l_idx)))
            if spec.dense_mlp is not None:
                handles.append(
                    spec.dense_mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx))
                )

        try:
            for s0 in range(0, self.n_items, self.batch_size):
                idxs = order[s0 : min(self.n_items, s0 + self.batch_size)]
                inp, mask, last_pos = _right_pad_batch([seq_all[i] for i in idxs], self.pad_id, self.in_dev)
                b_t = torch.arange(len(idxs), device=self.in_dev, dtype=torch.long)
                p_t = torch.tensor(last_pos, device=self.in_dev, dtype=torch.long)
                cur_b_idx[:] = [b_t]
                cur_pos_t[:] = [p_t]
                cur_orig[:] = [idxs]

                out = _forward_with_optional_kwargs(self.model, inp, attention_mask=mask)
                logits = _extract_logits_from_output(out)
                b_l = b_t.to(device=logits.device)
                p_l = p_t.to(device=logits.device)
                last_logits = logits[b_l, p_l].detach().float().cpu()
                for bi, oi in enumerate(idxs):
                    logits_all[oi] = last_logits[bi]
        finally:
            for h in reversed(handles):
                h.remove()

        return out_caps, logits_all

    @torch.no_grad()
    def _build_corrupt_chunks(self) -> list[_CorruptChunk]:
        """Pre-capture `PrefixForkCache` at `start_layer = min(layers)` for length-grouped corrupt batches."""
        order = sorted(range(self.n_items), key=lambda i: len(self.items[i].corrupt_ids))
        chunks: list[_CorruptChunk] = []
        for s0 in range(0, self.n_items, self.batch_size):
            idxs = order[s0 : min(self.n_items, s0 + self.batch_size)]
            inp, mask, last_pos = _right_pad_batch(
                [self.items[i].corrupt_ids for i in idxs], self.pad_id, self.in_dev
            )
            pcache = capture_prefix_inputs(
                self.model,
                inp,
                checkpoint_layers=self.start_layer,
                attention_mask=mask,
                stop_after_max_layer=False,
                capture_base_logits=True,
                readout_positions=last_pos,
            )
            idx_t = torch.tensor(idxs, dtype=torch.long)
            chunks.append(
                _CorruptChunk(
                    orig_indices=idxs,
                    input_ids=inp,
                    attention_mask=mask,
                    readout_positions=last_pos,
                    prefix_cache=pcache,
                    p_M=self.p_M_cpu.index_select(0, idx_t).to(device=self.in_dev, dtype=torch.float32),
                    log_p_M=self.log_p_M_cpu.index_select(0, idx_t).to(device=self.in_dev, dtype=torch.float32),
                    good_tids=[self.good_tids[i] for i in idxs],
                    bad_tids=[self.bad_tids[i] for i in idxs],
                )
            )
        return chunks

    # -----------------------------------------------------------------------
    # Internal Replay Helper (`layers[start_layer:]` + `final_norm` + `lm_head`)
    # -----------------------------------------------------------------------

    def _run_from_start_layer(
        self,
        sub_cache: PrefixForkCache,
        readout_positions: Sequence[int],
        *,
        enable_grad: bool,
        use_relp_softcap: bool = False,
    ) -> torch.Tensor:
        """Replay `layers[start_layer:]` + `final_norm` + `lm_head` (+ RelP softcap if requested) -> `[B, V]` fp32."""
        h = sub_cache.hidden_states_in[self.start_layer]
        softcap = self.stack.final_logit_softcapping
        has_softcap = softcap is not None and float(softcap) > 0.0

        grad_ctx = torch.enable_grad() if enable_grad else torch.no_grad()
        with grad_ctx:
            for l_idx in range(self.start_layer, sub_cache.num_layers):
                extra_args, kw = sub_cache.get_layer_kwargs(l_idx)
                out = self.stack.layers[l_idx](h, *extra_args, **kw)
                h = out[0] if isinstance(out, tuple) else out
            h_sel = _select_readout_tensor(h, logits_to_keep=None, readout_positions=readout_positions)
            if use_relp_softcap and has_softcap:
                h_normed = self.stack.final_norm(h_sel) if self.stack.final_norm is not None else h_sel
                logits_raw = self.stack.lm_head(h_normed)
                logits = apply_softcap_relp(logits_raw, float(softcap), act_rule=True).float()
            else:
                logits = _apply_lm_head(self.stack, h_sel, cast_logits_fp32=True)
            return logits[:, 0, :]

    def _freeze_model_params(self) -> tuple[bool, list[tuple[nn.Parameter, bool]]]:
        was_training = self.model.training
        saved = [(p, p.requires_grad) for p in self.model.parameters()]
        for p, _ in saved:
            p.requires_grad_(False)
        self.model.eval()
        return was_training, saved

    def _restore_model_params(
        self, was_training: bool, saved: list[tuple[nn.Parameter, bool]]
    ) -> None:
        for p, req in saved:
            p.requires_grad_(req)
        if was_training:
            self.model.train()

    def _register_patch_hooks(
        self,
        dx_chunk_by_layer: Mapping[int, torch.Tensor],
        orig_indices: Sequence[int],
        readout_positions: Sequence[int],
    ) -> list[Any]:
        """Register simultaneous forward hooks on `mlp_out_module(L)` for all 5 layers (no_grad eval)."""
        handles: list[Any] = []
        mb = len(orig_indices)
        idx_orig_cpu = torch.tensor(orig_indices, dtype=torch.long)

        for l_idx in self.layers:
            dx_l = dx_chunk_by_layer.get(l_idx)
            if dx_l is None and self.patch_mode == "add":
                continue
            m_corr_l = self.layer_states[l_idx].corrupt_m_post.index_select(0, idx_orig_cpu)  # [mb, d] fp32 CPU
            mod = _mlp_out_module(self.layer_specs[l_idx])

            def _make_hook(
                _dx: torch.Tensor | None,
                _m_corr: torch.Tensor,
                _pos_list: list[int],
                _mb: int,
                _mode: str,
            ):
                def _hk(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    dev = t.device
                    b_t = torch.arange(_mb, device=dev, dtype=torch.long)
                    p_t = torch.tensor(_pos_list, device=dev, dtype=torch.long)
                    t_mod = t.clone()
                    if _mode == "replace":
                        base = _m_corr.to(device=dev, dtype=torch.float32)
                        val = base if _dx is None else (base + _dx.to(device=dev, dtype=torch.float32))
                        t_mod[b_t, p_t] = val.to(dtype=t.dtype)
                    else:
                        assert _dx is not None
                        val = t[b_t, p_t].float() + _dx.to(device=dev, dtype=torch.float32)
                        t_mod[b_t, p_t] = val.to(dtype=t.dtype)
                    return (t_mod, *out[1:]) if is_tup else t_mod

                return _hk

            handles.append(
                mod.register_forward_hook(
                    _make_hook(dx_l, m_corr_l, list(readout_positions), mb, self.patch_mode)
                )
            )
        return handles

    # -----------------------------------------------------------------------
    # Step 2: Simultaneous 5-Layer Attribution Gradients (AtP, RelP, IG-10, J_top16)
    # -----------------------------------------------------------------------

    def _register_zero_leaf_hooks(
        self,
        mb: int,
        readout_positions: Sequence[int],
        device: torch.device,
    ) -> tuple[dict[int, torch.Tensor], list[Any]]:
        """Register out-of-place zero-leaf additive hooks on `mlp_out_module(L)` across all 5 layers.

        IMPORTANT: Always call this INSIDE `with relp_context(...):` when running RelP so these
        hooks fire AFTER `relp_context`'s `_rmsnorm_hook` on Gemma-2 `post_feedforward_layernorm`!
        """
        leaves: dict[int, torch.Tensor] = {}
        handles: list[Any] = []
        pos_list = list(readout_positions)

        for l_idx in self.layers:
            mod = _mlp_out_module(self.layer_specs[l_idx])
            # Match parameter device of target module (supports device_map="auto" multi-GPU)
            mod_dev = device
            for p in mod.parameters():
                mod_dev = p.device
                break
            leaf = torch.zeros((mb, self.d_model), device=mod_dev, dtype=torch.float32, requires_grad=True)
            leaves[l_idx] = leaf

            def _make_hk(_leaf: torch.Tensor, _pos: list[int], _mb: int):
                def _hk(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    dev = t.device
                    b_t = torch.arange(_mb, device=dev, dtype=torch.long)
                    p_t = torch.tensor(_pos, device=dev, dtype=torch.long)
                    delta_full = torch.zeros(t.shape, device=dev, dtype=torch.float32)
                    delta_full = delta_full.index_put((b_t, p_t), _leaf.to(device=dev))
                    t_mod = (t.float() + delta_full).to(dtype=t.dtype)
                    return (t_mod, *out[1:]) if is_tup else t_mod

                return _hk

            handles.append(mod.register_forward_hook(_make_hk(leaf, pos_list, mb)))

        return leaves, handles

    def _register_interpolated_leaf_hooks(
        self,
        orig_indices: Sequence[int],
        readout_positions: Sequence[int],
        alpha_q: float,
        device: torch.device,
    ) -> tuple[dict[int, torch.Tensor], list[Any]]:
        """Register out-of-place `torch.where` leaf hooks for joint 5-layer IG path interpolation.

        At `patch_mode="replace"`, sets `m_out[L][b, pos] = m_corrupt[L] + alpha_q * (m_clean[L] - m_corrupt[L])`.
        At `patch_mode="add"`, sets `m_out[L][b, pos] = m_live[L] + alpha_q * (m_clean[L] - m_corrupt[L])`.
        """
        leaves: dict[int, torch.Tensor] = {}
        handles: list[Any] = []
        mb = len(orig_indices)
        idx_orig_cpu = torch.tensor(orig_indices, dtype=torch.long)
        pos_list = list(readout_positions)

        for l_idx in self.layers:
            mod = _mlp_out_module(self.layer_specs[l_idx])
            mod_dev = device
            for p in mod.parameters():
                mod_dev = p.device
                break
            m_corr = self.layer_states[l_idx].corrupt_m_post.index_select(0, idx_orig_cpu)
            delta_full_l = self.full_clean_deltas[l_idx].index_select(0, idx_orig_cpu)
            if self.patch_mode == "replace":
                init_val = (m_corr + float(alpha_q) * delta_full_l).to(device=mod_dev, dtype=torch.float32)
            else:
                init_val = (float(alpha_q) * delta_full_l).to(device=mod_dev, dtype=torch.float32)
            leaf = init_val.detach().clone().requires_grad_(True)
            leaves[l_idx] = leaf

            def _make_hk(_leaf: torch.Tensor, _pos: list[int], _mb: int, _mode: str):
                def _hk(module: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    is_tup = isinstance(out, tuple)
                    t = out[0] if is_tup else out
                    dev = t.device
                    b_t = torch.arange(_mb, device=dev, dtype=torch.long)
                    p_t = torch.tensor(_pos, device=dev, dtype=torch.long)
                    u_full = torch.zeros(t.shape, device=dev, dtype=torch.float32)
                    u_full = u_full.index_put((b_t, p_t), _leaf.to(device=dev))
                    if _mode == "replace":
                        mask = torch.zeros((t.shape[0], t.shape[1], 1), device=dev, dtype=torch.bool)
                        mask[b_t, p_t, 0] = True
                        t_mod = torch.where(mask, u_full.to(dtype=t.dtype), t)
                    else:
                        t_mod = (t.float() + u_full).to(dtype=t.dtype)
                    return (t_mod, *out[1:]) if is_tup else t_mod

                return _hk

            handles.append(mod.register_forward_hook(_make_hk(leaf, pos_list, mb, self.patch_mode)))

        return leaves, handles

    def _margin_sum(self, logits_fp32: torch.Tensor, orig_indices: Sequence[int]) -> torch.Tensor:
        mb = len(orig_indices)
        b_idx = torch.arange(mb, device=logits_fp32.device, dtype=torch.long)
        g_idx = torch.tensor([self.good_tids[oi] for oi in orig_indices], device=logits_fp32.device, dtype=torch.long)
        bad_idx = torch.tensor([self.bad_tids[oi] for oi in orig_indices], device=logits_fp32.device, dtype=torch.long)
        return (logits_fp32[b_idx, g_idx] - logits_fp32[b_idx, bad_idx]).sum()

    def compute_atp_and_topm_jacobian(
        self,
        *,
        top_m: int = 16,
        grad_batch_size: int | None = None,
    ) -> dict[str, dict[int, torch.Tensor]]:
        """Compute `AtP` (1 backward) AND centered `Unsup J_topM` across ALL 5 layers simultaneously!"""
        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        m_eff = min(max(0, int(top_m)), self.vocab_size)
        d_m = self.d_model

        grad_atp = {l: torch.empty((self.n_items, d_m), dtype=torch.float32) for l in self.layers}
        jac_topm = {l: torch.empty((self.n_items, m_eff, d_m), dtype=torch.float32) for l in self.layers}

        was_training, saved_req = self._freeze_model_params()
        try:
            for ch in self._chunks:
                ch_len = len(ch.orig_indices)
                for s0 in range(0, ch_len, gb):
                    s1 = min(ch_len, s0 + gb)
                    mb = s1 - s0
                    sub_orig = ch.orig_indices[s0:s1]
                    sub_pos = ch.readout_positions[s0:s1]
                    sub_cache = _slice_prefix_cache(ch.prefix_cache, s0, s1)

                    leaves, handles = self._register_zero_leaf_hooks(mb, sub_pos, self.in_dev)
                    leaf_list = [leaves[l] for l in self.layers]
                    try:
                        with torch.enable_grad():
                            logits_ans = self._run_from_start_layer(
                                sub_cache, sub_pos, enable_grad=True, use_relp_softcap=False
                            )
                            loss_m = self._margin_sum(logits_ans, sub_orig)
                            grads_m = torch.autograd.grad(
                                loss_m, leaf_list, retain_graph=(m_eff > 0), allow_unused=False
                            )
                            for l_idx, g_l in zip(self.layers, grads_m):
                                g_cpu = g_l.detach().float().cpu()
                                for bi, oi in enumerate(sub_orig):
                                    grad_atp[l_idx][oi] = g_cpu[bi]

                            if m_eff > 0:
                                top_vals, _ = torch.topk(logits_ans, k=m_eff, dim=-1, largest=True)
                                jac_mb = {
                                    l: torch.empty((mb, m_eff, d_m), dtype=torch.float32) for l in self.layers
                                }
                                for m_i in range(m_eff):
                                    loss_mi = top_vals[:, m_i].sum()
                                    j_grads = torch.autograd.grad(
                                        loss_mi,
                                        leaf_list,
                                        retain_graph=(m_i < m_eff - 1),
                                        allow_unused=False,
                                    )
                                    for l_idx, j_l in zip(self.layers, j_grads):
                                        jac_mb[l_idx][:, m_i, :] = j_l.detach().float().cpu()
                                for l_idx in self.layers:
                                    j_cent = jac_mb[l_idx] - jac_mb[l_idx].mean(dim=1, keepdim=True)
                                    for bi, oi in enumerate(sub_orig):
                                        jac_topm[l_idx][oi] = j_cent[bi]
                    finally:
                        for h in reversed(handles):
                            h.remove()

                    del leaves, leaf_list
                    if self.in_dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            self._restore_model_params(was_training, saved_req)

        return {"grad_atp": grad_atp, "jac_topm": jac_topm}

    def compute_relp(
        self,
        *,
        attn_mode: str = "none",
        grad_batch_size: int | None = None,
    ) -> dict[int, torch.Tensor]:
        """Compute 1-backward `RelP` (`attn_mode='none'|'freeze_qk'`) across ALL 5 layers simultaneously!"""
        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        d_m = self.d_model
        grad_relp = {l: torch.empty((self.n_items, d_m), dtype=torch.float32) for l in self.layers}

        was_training, saved_req = self._freeze_model_params()
        try:
            # CRITICAL: Enter `relp_context` OUTER, register leaf hooks INNER so Gemma-2
            # `post_feedforward_layernorm` executes `_rmsnorm_hook` BEFORE zero-leaf addition!
            with relp_context(
                self.model, attn_mode=attn_mode, half_rule=True, norm_rule=True, act_rule=True
            ):
                for ch in self._chunks:
                    ch_len = len(ch.orig_indices)
                    for s0 in range(0, ch_len, gb):
                        s1 = min(ch_len, s0 + gb)
                        mb = s1 - s0
                        sub_orig = ch.orig_indices[s0:s1]
                        sub_pos = ch.readout_positions[s0:s1]
                        sub_cache = _slice_prefix_cache(ch.prefix_cache, s0, s1)

                        leaves, handles = self._register_zero_leaf_hooks(mb, sub_pos, self.in_dev)
                        leaf_list = [leaves[l] for l in self.layers]
                        try:
                            with torch.enable_grad():
                                logits_ans = self._run_from_start_layer(
                                    sub_cache, sub_pos, enable_grad=True, use_relp_softcap=True
                                )
                                loss_m = self._margin_sum(logits_ans, sub_orig)
                                grads_m = torch.autograd.grad(
                                    loss_m, leaf_list, retain_graph=False, allow_unused=False
                                )
                                for l_idx, g_l in zip(self.layers, grads_m):
                                    g_cpu = g_l.detach().float().cpu()
                                    for bi, oi in enumerate(sub_orig):
                                        grad_relp[l_idx][oi] = g_cpu[bi]
                        finally:
                            for h in reversed(handles):
                                h.remove()

                        del leaves, leaf_list
                        if self.in_dev.type == "cuda":
                            torch.cuda.empty_cache()
        finally:
            self._restore_model_params(was_training, saved_req)

        return grad_relp

    def compute_ig10(
        self,
        *,
        n_steps: int = 10,
        quadrature: str = "gauss_legendre",
        grad_batch_size: int | None = None,
    ) -> dict[int, torch.Tensor]:
        """Compute 10-point Gauss-Legendre joint 5-layer path integral across all band layers!"""
        n_q = int(n_steps)
        if n_q < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        if quadrature == "gauss_legendre":
            xi, wi = np.polynomial.legendre.leggauss(n_q)
            alphas = 0.5 * (xi + 1.0)
            weights = 0.5 * wi
        elif quadrature == "midpoint":
            alphas = (np.arange(n_q, dtype=np.float64) + 0.5) / float(n_q)
            weights = np.full(n_q, 1.0 / float(n_q), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported quadrature={quadrature!r}")

        gb = max(1, int(grad_batch_size if grad_batch_size is not None else self.grad_batch_size))
        d_m = self.d_model
        grad_ig = {l: torch.zeros((self.n_items, d_m), dtype=torch.float32) for l in self.layers}

        was_training, saved_req = self._freeze_model_params()
        try:
            for ch in self._chunks:
                ch_len = len(ch.orig_indices)
                for s0 in range(0, ch_len, gb):
                    s1 = min(ch_len, s0 + gb)
                    mb = s1 - s0
                    sub_orig = ch.orig_indices[s0:s1]
                    sub_pos = ch.readout_positions[s0:s1]
                    sub_cache = _slice_prefix_cache(ch.prefix_cache, s0, s1)
                    acc_mb = {l: torch.zeros((mb, d_m), dtype=torch.float32) for l in self.layers}

                    for alpha_q, weight_q in zip(alphas, weights):
                        leaves, handles = self._register_interpolated_leaf_hooks(
                            sub_orig, sub_pos, float(alpha_q), self.in_dev
                        )
                        leaf_list = [leaves[l] for l in self.layers]
                        try:
                            with torch.enable_grad():
                                logits_ans = self._run_from_start_layer(
                                    sub_cache, sub_pos, enable_grad=True, use_relp_softcap=False
                                )
                                loss_m = self._margin_sum(logits_ans, sub_orig)
                                grads_m = torch.autograd.grad(
                                    loss_m, leaf_list, retain_graph=False, allow_unused=False
                                )
                                for l_idx, g_l in zip(self.layers, grads_m):
                                    acc_mb[l_idx].add_(g_l.detach().float().cpu(), alpha=float(weight_q))
                        finally:
                            for h in reversed(handles):
                                h.remove()

                        del leaves, leaf_list
                        if self.in_dev.type == "cuda":
                            torch.cuda.empty_cache()

                    for l_idx in self.layers:
                        for bi, oi in enumerate(sub_orig):
                            grad_ig[l_idx][oi] = acc_mb[l_idx][bi]
        finally:
            self._restore_model_params(was_training, saved_req)

        return grad_ig

    def compute_ig10_completeness_stats(
        self, grad_ig10: Mapping[int, torch.Tensor]
    ) -> dict[str, Any]:
        """Verify `sum_L <g_ig10[L], m_clean[L] - m_corrupt[L]> == m(C_all5) - m(∅)`."""
        ig_sum = np.zeros(self.n_items, dtype=np.float64)
        for l_idx in self.layers:
            g_l = grad_ig10[l_idx].detach().double().cpu().numpy()
            d_l = self.full_clean_deltas[l_idx].detach().double().cpu().numpy()
            ig_sum += np.sum(g_l * d_l, axis=-1)
        exact_diff = self.m_all5 - self.m_empty
        abs_err = np.abs(ig_sum - exact_diff)
        rel_err = abs_err / np.maximum(np.abs(exact_diff), 1e-6)
        mean_abs_diff = abs(float(np.mean(ig_sum)) - float(np.mean(exact_diff)))
        mean_rel_diff = mean_abs_diff / max(abs(float(np.mean(exact_diff))), 1e-6)
        model_dtype = next(self.model.parameters()).dtype
        tol = 1e-4 if model_dtype == torch.float32 else 5e-2
        return {
            "mean_ig_sum": float(np.mean(ig_sum)),
            "mean_exact_all5_diff": float(np.mean(exact_diff)),
            "max_item_abs_err": float(np.max(abs_err)),
            "max_item_rel_err": float(np.max(rel_err)),
            "mean_abs_diff": float(mean_abs_diff),
            "mean_abs_err": float(np.mean(abs_err)),
            "mean_rel_diff": float(mean_rel_diff),
            "tol": float(tol),
            "passed": bool(
                math.isfinite(float(np.max(rel_err)))
                and (
                    float(np.max(rel_err)) < tol
                    if model_dtype == torch.float32
                    else (
                        mean_rel_diff < tol
                        or (mean_abs_diff < 2e-2 and float(np.mean(abs_err)) < 1e-1)
                    )
                )
            ),
        }

    def compute_all_attribution_signals(
        self,
        *,
        top_m: int = 16,
        ig_steps: int = 10,
        grad_batch_size: int | None = None,
    ) -> tuple[MultiLayerAttributionSignals, dict[str, Any]]:
        """Compute all Stage-1B attribution signals (`AtP`, `RelP no-AH/AH`, `IG-10`, `J_top16`)."""
        atp_j = self.compute_atp_and_topm_jacobian(top_m=top_m, grad_batch_size=grad_batch_size)
        g_relp_no_ah = self.compute_relp(attn_mode="none", grad_batch_size=grad_batch_size)
        g_relp_ah = self.compute_relp(attn_mode="freeze_qk", grad_batch_size=grad_batch_size)
        g_ig10 = self.compute_ig10(n_steps=ig_steps, quadrature="gauss_legendre", grad_batch_size=grad_batch_size)
        ig_comp = self.compute_ig10_completeness_stats(g_ig10)
        fold_ids = make_balanced_fold_ids(self.items)

        signals = MultiLayerAttributionSignals(
            layers=self.layers,
            grad_atp=atp_j["grad_atp"],
            grad_relp_no_ah=g_relp_no_ah,
            grad_relp_ah=g_relp_ah,
            grad_ig10=g_ig10,
            jac_topm=atp_j["jac_topm"],
            fold_ids=fold_ids,
        )

        # Pairwise cosine diagnostics across layers (pooled vector cosine)
        def _pooled_cos(a: Mapping[int, torch.Tensor], b: Mapping[int, torch.Tensor]) -> float:
            va = torch.cat([a[l].float() for l in self.layers], dim=-1)
            vb = torch.cat([b[l].float() for l in self.layers], dim=-1)
            return float(F.cosine_similarity(va, vb, dim=-1).mean().item())

        diag = {
            "ig10_completeness": ig_comp,
            "cos_atp_vs_relp_no_ah": _pooled_cos(atp_j["grad_atp"], g_relp_no_ah),
            "cos_atp_vs_relp_ah": _pooled_cos(atp_j["grad_atp"], g_relp_ah),
            "cos_atp_vs_ig10": _pooled_cos(atp_j["grad_atp"], g_ig10),
            "cos_relp_ah_vs_ig10": _pooled_cos(g_relp_ah, g_ig10),
            "fold_counts": {
                "fold0": int((fold_ids == 0).sum().item()),
                "fold1": int((fold_ids == 1).sum().item()),
            },
        }
        return signals, diag

    # -----------------------------------------------------------------------
    # Step 3: Simultaneous 5-Layer Sparse Circuit Evaluation (+dx and -dx)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def eval_deltas_raw(
        self,
        dx_by_layer: Mapping[int, torch.Tensor] | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate per-layer sparse deltas `{L: dx_L [N, d]}` simultaneously in one pass (`no_grad`)."""
        m_all = np.empty(self.n_items, dtype=np.float64)
        ztg_all = np.empty(self.n_items, dtype=np.float64)
        kl_all = np.empty(self.n_items, dtype=np.float64)
        acc_all = np.empty(self.n_items, dtype=np.float64)

        dx_norm: dict[int, torch.Tensor] | None = None
        if dx_by_layer is not None:
            dx_norm = {}
            for l_idx in self.layers:
                if l_idx in dx_by_layer:
                    t = dx_by_layer[l_idx].detach().float()
                    if tuple(t.shape) != (self.n_items, self.d_model):
                        raise ValueError(
                            f"Layer {l_idx} dx shape {tuple(t.shape)} != {(self.n_items, self.d_model)}"
                        )
                    dx_norm[l_idx] = t

        for ch in self._chunks:
            mb = len(ch.orig_indices)
            if dx_norm is None:
                assert ch.prefix_cache.base_logits is not None
                logits_fp32 = ch.prefix_cache.base_logits[:, 0, :].to(device=self.in_dev, dtype=torch.float32)
            else:
                idx_orig = torch.tensor(ch.orig_indices, dtype=torch.long)
                dx_ch = {
                    l: dx_norm[l].index_select(0, idx_orig.to(dx_norm[l].device))
                    for l in dx_norm
                }
                handles = self._register_patch_hooks(dx_ch, ch.orig_indices, ch.readout_positions)
                try:
                    logits_fp32 = self._run_from_start_layer(
                        ch.prefix_cache, ch.readout_positions, enable_grad=False, use_relp_softcap=False
                    )
                finally:
                    for h in reversed(handles):
                        h.remove()

            # Compute exact fp32 margin, mean-centered logit, and full-vocab KL(p_M || p_C)
            dev = logits_fp32.device
            b_idx = torch.arange(mb, device=dev, dtype=torch.long)
            g_t = torch.tensor(ch.good_tids, device=dev, dtype=torch.long)
            bad_t = torch.tensor(ch.bad_tids, device=dev, dtype=torch.long)

            m_ch = (logits_fp32[b_idx, g_t] - logits_fp32[b_idx, bad_t]).double().cpu().numpy()
            zt_ch = compute_mean_centered_logits(logits_fp32)[b_idx, g_t].double().cpu().numpy()
            log_p_C = F.log_softmax(logits_fp32, dim=-1)
            p_M = ch.p_M.to(device=dev)
            log_p_M = ch.log_p_M.to(device=dev)
            kl_ch = (p_M * (log_p_M - log_p_C)).sum(dim=-1).clamp_min(0.0).double().cpu().numpy()

            for bi, oi in enumerate(ch.orig_indices):
                m_all[oi] = m_ch[bi]
                ztg_all[oi] = zt_ch[bi]
                kl_all[oi] = kl_ch[bi]
                acc_all[oi] = 1.0 if m_ch[bi] > 0.0 else 0.0

        return {
            "m": m_all,
            "z_tilde_good": ztg_all,
            "kl_M_C": kl_all,
            "acc_clean_pred": acc_all,
        }

    @torch.no_grad()
    def eval_deltas_paired(
        self,
        dx_by_layer: Mapping[int, torch.Tensor],
        *,
        eval_minus: bool = True,
    ) -> dict[str, Any]:
        """Evaluate `+dx` and paired `-dx` simultaneously across all 5 layers with full MIB & Rademacher stats."""
        plus = self.eval_deltas_raw(dx_by_layer)
        minus = (
            self.eval_deltas_raw({l: -t for l, t in dx_by_layer.items()})
            if eval_minus
            else None
        )

        m_p = plus["m"]
        m_0 = self.m_empty
        ztg_p = plus["z_tilde_good"]
        ztg_0 = self.ztg_empty
        kl_p = plus["kl_M_C"]
        acc_p = plus["acc_clean_pred"]

        delta_m = m_p - m_0
        denom_m = self.denom_m
        denom_band = self.denom_m_all5
        denom_kl = self.denom_kl

        # Dataset-normalized per-item contributions (mean == exact MIB ratio-of-means faithfulness!)
        f_ld = delta_m / denom_m if abs(denom_m) > 1e-12 else np.full(self.n_items, np.nan)
        f_ld_itemwise = delta_m / np.maximum(self.m_M - m_0, 1e-6)
        f_ld_band = delta_m / denom_band if abs(denom_band) > 1e-12 else np.full(self.n_items, np.nan)
        f_kl = 1.0 - (kl_p / denom_kl) if denom_kl > 1e-12 else np.full(self.n_items, np.nan)

        per_item: dict[str, np.ndarray] = {
            "m_plus": m_p,
            "m_empty": m_0,
            "delta_m": delta_m,
            "ztg_plus": ztg_p,
            "ztg_empty": ztg_0,
            "dz_tilde_good": ztg_p - ztg_0,
            "F_LD": f_ld,
            "F_LD_itemwise": f_ld_itemwise,
            "F_LD_band": f_ld_band,
            "kl_M_C": kl_p,
            "F_KL": f_kl,
            "acc_clean_pred": acc_p,
        }

        if minus is not None:
            m_m = minus["m"]
            ztg_m = minus["z_tilde_good"]
            kl_m = minus["kl_M_C"]
            acc_m = minus["acc_clean_pred"]

            p_m = paired_odd_even(m_p, m_m, m_0)
            p_z = paired_odd_even(ztg_p, ztg_m, ztg_0)
            odd_f_ld = p_m["odd"] / denom_m if abs(denom_m) > 1e-12 else np.full(self.n_items, np.nan)
            even_f_ld = p_m["even"] / denom_m if abs(denom_m) > 1e-12 else np.full(self.n_items, np.nan)
            f_kl_minus = 1.0 - (kl_m / denom_kl) if denom_kl > 1e-12 else np.full(self.n_items, np.nan)

            per_item.update(
                {
                    "m_minus": m_m,
                    "delta_m_minus": p_m["delta_minus"],
                    "odd_m": p_m["odd"],
                    "even_m": p_m["even"],
                    "ztg_minus": ztg_m,
                    "odd_z_tilde_good": p_z["odd"],
                    "even_z_tilde_good": p_z["even"],
                    "odd_F_LD": odd_f_ld,
                    "even_F_LD": even_f_ld,
                    "kl_M_C_minus": kl_m,
                    "F_KL_minus": f_kl_minus,
                    "acc_clean_pred_minus": acc_m,
                }
            )

        summary: dict[str, Any] = {"n_items": self.n_items, "paired": bool(minus is not None)}
        metric_keys = [
            "delta_m",
            "dz_tilde_good",
            "F_LD",
            "F_LD_itemwise",
            "F_LD_band",
            "kl_M_C",
            "F_KL",
            "acc_clean_pred",
        ]
        if minus is not None:
            metric_keys.extend(
                [
                    "delta_m_minus",
                    "odd_m",
                    "even_m",
                    "odd_z_tilde_good",
                    "even_z_tilde_good",
                    "odd_F_LD",
                    "even_F_LD",
                    "kl_M_C_minus",
                    "F_KL_minus",
                    "acc_clean_pred_minus",
                ]
            )
        for mk in metric_keys:
            mean_v, se_v = _mean_se(per_item[mk])
            summary[mk] = _opt_float(mean_v)
            summary[f"{mk}_se"] = _opt_float(se_v)

        return {
            "plus": plus,
            "minus": minus,
            "per_item": per_item,
            "summary": summary,
        }

    # -----------------------------------------------------------------------
    # Verification Helpers (Prefix-Cache Parity & Exact 5-Layer Clean Identity)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def verify_prefix_cache_parity(
        self,
        dx_by_layer: Mapping[int, torch.Tensor],
        *,
        max_items: int = 4,
    ) -> dict[str, Any]:
        """Verify `PrefixForkCache` multi-layer replay matches full uncached `model(input_ids)`."""
        ch = self._chunks[0]
        # Prefer matching the exact chunk batch size (when <= 32) so cuBLAS bf16 GEMM
        # tiling is identical between cached prefix capture and uncached full forward.
        chunk_n = len(ch.orig_indices)
        sub_n = chunk_n if chunk_n <= 32 else min(int(max_items), chunk_n)
        orig_sub = ch.orig_indices[:sub_n]
        pos_sub = ch.readout_positions[:sub_n]
        idx_t = torch.tensor(orig_sub, dtype=torch.long)

        dx_sub = {
            l: dx_by_layer[l].detach().float().index_select(0, idx_t.to(dx_by_layer[l].device))
            for l in self.layers
            if l in dx_by_layer
        }

        # 1. Cached replay
        sub_cache = _slice_prefix_cache(ch.prefix_cache, 0, sub_n)
        handles_c = self._register_patch_hooks(dx_sub, orig_sub, pos_sub)
        try:
            logits_cached = self._run_from_start_layer(sub_cache, pos_sub, enable_grad=False)
        finally:
            for h in reversed(handles_c):
                h.remove()

        # 2. Full uncached model forward with identical hooks
        inp_sub = ch.input_ids[:sub_n]
        mask_sub = ch.attention_mask[:sub_n]
        handles_f = self._register_patch_hooks(dx_sub, orig_sub, pos_sub)
        try:
            out_full = _forward_with_optional_kwargs(self.model, inp_sub, attention_mask=mask_sub)
            raw_full = _extract_logits_from_output(out_full)
            b_idx = torch.arange(sub_n, device=raw_full.device, dtype=torch.long)
            p_t = torch.tensor(pos_sub, device=raw_full.device, dtype=torch.long)
            logits_full = raw_full[b_idx, p_t].detach().float()
        finally:
            for h in reversed(handles_f):
                h.remove()

        max_logit_diff = float((logits_full - logits_cached.to(logits_full.device)).abs().max().item())
        b_idx = torch.arange(sub_n, device=logits_full.device, dtype=torch.long)
        g_t = torch.tensor([self.good_tids[oi] for oi in orig_sub], device=logits_full.device, dtype=torch.long)
        bad_t = torch.tensor([self.bad_tids[oi] for oi in orig_sub], device=logits_full.device, dtype=torch.long)
        m_full = logits_full[b_idx, g_t] - logits_full[b_idx, bad_t]
        m_cached = logits_cached.to(logits_full.device)[b_idx, g_t] - logits_cached.to(logits_full.device)[b_idx, bad_t]
        max_m_diff = float((m_full - m_cached).abs().max().item())

        model_dtype = next(self.model.parameters()).dtype
        tol = 1e-4 if model_dtype == torch.float32 else 1.5e-1
        ok = bool(math.isfinite(max_m_diff) and max_m_diff <= tol)
        return {
            "n_checked": int(sub_n),
            "max_abs_logit_diff": max_logit_diff,
            "max_abs_margin_diff": max_m_diff,
            "tol": float(tol),
            "passed": ok,
        }

    @torch.no_grad()
    def verify_clean_trajectory_identity(self, *, max_items: int = 4) -> dict[str, Any]:
        """Verify patching full 5-layer clean deltas sets every band layer's MLP output to exact `m_clean[L]`."""
        n_chk = min(int(max_items), self.n_items)
        ch = self._chunks[0]
        sub_n = min(n_chk, len(ch.orig_indices))
        orig_sub = ch.orig_indices[:sub_n]
        pos_sub = ch.readout_positions[:sub_n]
        idx_t = torch.tensor(orig_sub, dtype=torch.long)
        dx_sub = {l: self.full_clean_deltas[l].index_select(0, idx_t) for l in self.layers}

        captured_after: dict[int, torch.Tensor] = {}
        patch_handles = self._register_patch_hooks(dx_sub, orig_sub, pos_sub)
        obs_handles: list[Any] = []
        for l_idx in self.layers:
            mod = _mlp_out_module(self.layer_specs[l_idx])

            def _make_obs(li: int, _pos: list[int], _mb: int):
                def _hk(module: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    b_t = torch.arange(_mb, device=t.device, dtype=torch.long)
                    p_t = torch.tensor(_pos, device=t.device, dtype=torch.long)
                    captured_after[li] = t[b_t, p_t].detach().float().cpu()

                return _hk

            obs_handles.append(mod.register_forward_hook(_make_obs(l_idx, pos_sub, sub_n)))

        try:
            sub_cache = _slice_prefix_cache(ch.prefix_cache, 0, sub_n)
            _ = self._run_from_start_layer(sub_cache, pos_sub, enable_grad=False)
        finally:
            for h in reversed(obs_handles):
                h.remove()
            for h in reversed(patch_handles):
                h.remove()

        per_layer_err: dict[int, float] = {}
        for l_idx in self.layers:
            target = self.layer_states[l_idx].clean_m_post.index_select(0, idx_t)
            per_layer_err[l_idx] = float((captured_after[l_idx] - target).abs().max().item())

        max_err = max(per_layer_err.values()) if per_layer_err else 0.0
        model_dtype = next(self.model.parameters()).dtype
        tol = 1e-5 if model_dtype == torch.float32 else 2e-2
        return {
            "n_checked": int(sub_n),
            "per_layer_max_abs_err": {str(k): v for k, v in per_layer_err.items()},
            "max_abs_err": float(max_err),
            "tol": float(tol),
            "passed": bool(math.isfinite(max_err) and max_err <= tol),
        }


# ===========================================================================
# 4. MIB CPR & CMD Trapezoidal AUC Metrics
# ===========================================================================


def compute_mib_cpr_cmd(
    k_values: Sequence[int],
    f_values: Sequence[float | None],
) -> dict[str, float | None]:
    """Compute MIB `CPR` and `CMD` trapezoidal AUC vs normalized log-budget `u in [0, 1]`.

    For sorted budgets `K_1 < K_2 < ... < K_m`:
        u_r = (log(K_r) - log(K_1)) / (log(K_m) - log(K_1))
        CPR = int_0^1 F(u) du
        CMD = int_0^1 |1 - F(u)| du
    """
    pairs = [
        (int(k), float(f))
        for k, f in zip(k_values, f_values)
        if f is not None and math.isfinite(float(f)) and int(k) > 0
    ]
    if not pairs:
        return {"cpr": None, "cmd": None, "n_points": 0}
    pairs.sort(key=lambda kv: kv[0])
    ks = np.asarray([p[0] for p in pairs], dtype=np.float64)
    fs = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if len(pairs) == 1 or ks[-1] <= ks[0]:
        return {
            "cpr": float(fs[0]),
            "cmd": float(abs(1.0 - fs[0])),
            "n_points": len(pairs),
        }
    log_k = np.log(ks)
    u = (log_k - log_k[0]) / (log_k[-1] - log_k[0])
    cpr = float(np.trapezoid(fs, u)) if hasattr(np, "trapezoid") else float(np.trapz(fs, u))
    cmd = (
        float(np.trapezoid(np.abs(1.0 - fs), u))
        if hasattr(np, "trapezoid")
        else float(np.trapz(np.abs(1.0 - fs), u))
    )
    return {
        "cpr": _opt_float(cpr),
        "cmd": _opt_float(cmd),
        "n_points": len(pairs),
    }


# ===========================================================================
# 5. Pooled 5-Layer Basis Context & 12-Selector × 6-Variant Engine
# ===========================================================================


@dataclass
class LayerBasisSpec:
    """Per-layer dictionary / linearized basis + exact orthogonal null transforms."""

    layer: int
    W_unit: torch.Tensor | None  # [d, D_L] fp32 (None iff lin_post_basis set)
    delta_c: torch.Tensor  # [N, D_L] fp32 CPU
    delta_c_qresid: torch.Tensor  # [N, D_L] fp32 CPU
    Q_2pi_transform: FastOrthogonalTransform
    Q_resid_mat: torch.Tensor  # [d, d] fp32
    q_resid_orth_err: float
    lin_post_basis: LinearizedPostFFNBasis | None = None
    dict_chunk_size: int = 32768

    @property
    def d_model(self) -> int:
        if self.lin_post_basis is not None:
            return self.lin_post_basis.d_model
        assert self.W_unit is not None
        return int(self.W_unit.shape[0])

    @property
    def d_basis(self) -> int:
        if self.lin_post_basis is not None:
            return self.lin_post_basis.d_basis
        assert self.W_unit is not None
        return int(self.W_unit.shape[1])

    @property
    def n_items(self) -> int:
        return int(self.delta_c.shape[0])

    @torch.no_grad()
    def project_grad(self, g: torch.Tensor, dev: torch.device) -> torch.Tensor:
        g_f = g.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            return self.lin_post_basis.project_grad(g_f).to(device=dev)
        assert self.W_unit is not None
        return _matmul_g_by_W_chunked(g_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)

    @torch.no_grad()
    def project_jacobian(
        self,
        jac: torch.Tensor,
        dev: torch.device,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        j_f = jac.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            return self.lin_post_basis.project_jacobian(j_f, item_indices=item_indices).to(device=dev)
        assert self.W_unit is not None
        return _matmul_g_by_W_chunked(j_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)

    @torch.no_grad()
    def decode_dense(
        self,
        c: torch.Tensor,
        dev: torch.device,
        *,
        apply_qresid_out: bool = False,
    ) -> torch.Tensor:
        c_f = c.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            dx = self.lin_post_basis.decode_coords(c_f).to(device=dev)
        else:
            assert self.W_unit is not None
            dx = _matmul_c_by_WT_chunked(c_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)
        if apply_qresid_out:
            q_r = self.Q_resid_mat.to(device=dev, dtype=torch.float32)
            dx = dx @ q_r.transpose(0, 1)
        return dx

    @torch.no_grad()
    def decode_sparse_selected(
        self,
        row_idx: torch.Tensor,  # [M] item indices in [0, N)
        col_idx: torch.Tensor,  # [M] local atom indices in [0, D_L)
        vals: torch.Tensor,  # [M] fp32 values
        n_items: int,
        dev: torch.device,
        *,
        apply_qresid_out: bool = False,
    ) -> torch.Tensor:
        """Ultra-fast sparse scatter-decode across all selected atoms in layer `L`."""
        dx = torch.zeros((n_items, self.d_model), device=dev, dtype=torch.float32)
        if row_idx.numel() == 0:
            return dx
        if self.lin_post_basis is not None:
            # Build sparse dense matrix [N, D_L] (D_L <= 16k on Gemma-2-2B -> fast)
            c_sp = torch.zeros((n_items, self.d_basis), device=dev, dtype=torch.float32)
            c_sp.index_put_(
                (row_idx.to(dev), col_idx.to(dev)),
                vals.to(device=dev, dtype=torch.float32),
                accumulate=True,
            )
            return self.decode_dense(c_sp, dev, apply_qresid_out=apply_qresid_out)

        assert self.W_unit is not None
        r_d = row_idx.to(device=dev, dtype=torch.long)
        v_d = vals.to(device=dev, dtype=torch.float32)
        if self.W_unit.device == dev:
            w_sel = self.W_unit.float().index_select(1, col_idx.to(device=dev, dtype=torch.long))  # [d, M]
        else:
            w_sel = self.W_unit.index_select(1, col_idx.cpu().long()).to(device=dev, dtype=torch.float32)
        contrib = w_sel.transpose(0, 1) * v_d.unsqueeze(-1)  # [M, d]
        dx.index_add_(0, r_d, contrib)
        if apply_qresid_out:
            q_r = self.Q_resid_mat.to(device=dev, dtype=torch.float32)
            dx = dx @ q_r.transpose(0, 1)
        return dx


class MultiLayerBasisContext:
    """Pooled 5-layer basis container with cached projections for fast 12-selector × 3-K sweeps."""

    def __init__(
        self,
        name: str,
        layer_bases: Mapping[int, LayerBasisSpec],
        *,
        compute_device: torch.device | str = "cpu",
        pure_noise_seed_parts: Sequence[Any] = ("u1_stage1b_noise",),
    ) -> None:
        if not layer_bases:
            raise ValueError("layer_bases must be non-empty")
        self.name = str(name)
        self.layers: tuple[int, ...] = tuple(sorted(int(l) for l in layer_bases.keys()))
        self.layer_bases: dict[int, LayerBasisSpec] = {int(l): layer_bases[l] for l in self.layers}
        self.device = torch.device(compute_device)

        first = self.layer_bases[self.layers[0]]
        self.d_model: int = first.d_model
        self.n_items: int = first.n_items
        for l_idx in self.layers:
            lb = self.layer_bases[l_idx]
            if lb.d_model != self.d_model or lb.n_items != self.n_items:
                raise ValueError(
                    f"Layer {l_idx} mismatch: d_model={lb.d_model} vs {self.d_model}, "
                    f"n_items={lb.n_items} vs {self.n_items}"
                )

        # Build global pooled index offsets
        self.layer_offsets: dict[int, tuple[int, int]] = {}
        cur = 0
        for l_idx in self.layers:
            d_b = self.layer_bases[l_idx].d_basis
            self.layer_offsets[l_idx] = (cur, cur + d_b)
            cur += d_b
        self.d_total: int = cur

        # Precompute pooled coordinate tensors on CPU fp32 (N=100, D_total<=164k -> <=65 MB each!)
        nat_parts: list[torch.Tensor] = []
        q2pi_parts: list[torch.Tensor] = []
        qres_parts: list[torch.Tensor] = []
        noise_parts: list[torch.Tensor] = []
        with torch.no_grad():
            for l_idx in self.layers:
                lb = self.layer_bases[l_idx]
                dc_n = lb.delta_c.detach().float().cpu()
                dc_qr = lb.delta_c_qresid.detach().float().cpu()
                lb.Q_2pi_transform.to(self.device)
                dc_q2 = lb.Q_2pi_transform.forward(dc_n.to(self.device)).cpu()
                eps_l = sample_matched_pure_noise_delta_c(
                    dc_n, seed_parts=(*pure_noise_seed_parts, self.name, f"L{l_idx}")
                ).cpu()
                nat_parts.append(dc_n)
                q2pi_parts.append(dc_q2)
                qres_parts.append(dc_qr)
                noise_parts.append(eps_l)

        self.dc_nat_pooled: torch.Tensor = torch.cat(nat_parts, dim=-1)  # [N, D_total] CPU fp32
        self.dc_q2pi_pooled: torch.Tensor = torch.cat(q2pi_parts, dim=-1)  # [N, D_total] CPU fp32
        self.dc_qresid_pooled: torch.Tensor = torch.cat(qres_parts, dim=-1)  # [N, D_total] CPU fp32
        self.dc_noise_pooled: torch.Tensor = torch.cat(noise_parts, dim=-1)  # [N, D_total] CPU fp32

        # Lazy caches for projected gradients & Jacobian norms keyed by (signal_key, mode)
        self._proj_cache: dict[tuple[str, str], torch.Tensor] = {}

    @property
    def max_q_resid_orth_err(self) -> float:
        return max(float(lb.q_resid_orth_err) for lb in self.layer_bases.values())

    @torch.no_grad()
    def get_projected_grad(
        self,
        signals: MultiLayerAttributionSignals,
        grad_key: str,  # "atp" | "relp_no_ah" | "relp_ah" | "ig10"
        mode: str,  # "native" | "q2pi_D" | "q_resid_d"
    ) -> torch.Tensor:
        """Return cached pooled gradient projection `u [N, D_total]` (fp32 CPU) in active frame."""
        ck = (grad_key, mode)
        if ck in self._proj_cache:
            return self._proj_cache[ck]

        g_map = {
            "atp": signals.grad_atp,
            "relp_no_ah": signals.grad_relp_no_ah,
            "relp_ah": signals.grad_relp_ah,
            "ig10": signals.grad_ig10,
        }[grad_key]

        parts: list[torch.Tensor] = []
        for l_idx in self.layers:
            lb = self.layer_bases[l_idx]
            g_l = g_map[l_idx].to(device=self.device, dtype=torch.float32)
            if mode == "q_resid_d":
                q_r = lb.Q_resid_mat.to(device=self.device, dtype=torch.float32)
                u_l = lb.project_grad(g_l @ q_r, self.device)
            else:
                u_l = lb.project_grad(g_l, self.device)
                if mode == "q2pi_D":
                    lb.Q_2pi_transform.to(self.device)
                    u_l = lb.Q_2pi_transform.forward(u_l)
            parts.append(u_l.cpu())

        pooled = torch.cat(parts, dim=-1)
        self._proj_cache[ck] = pooled
        return pooled

    @torch.no_grad()
    def get_projected_jlens_norm(
        self,
        signals: MultiLayerAttributionSignals,
        mode: str,  # "native" | "q2pi_D" | "q_resid_d"
    ) -> torch.Tensor:
        """Return cached pooled `||J_topM w_j||_2` `[N, D_total]` (fp32 CPU) in active frame."""
        ck = ("jlens_norm", mode)
        if ck in self._proj_cache:
            return self._proj_cache[ck]

        parts: list[torch.Tensor] = []
        chunk_b = 16
        for l_idx in self.layers:
            lb = self.layer_bases[l_idx]
            jac_l = signals.jac_topm[l_idx]  # [N, M, d] CPU
            norms_l = torch.empty((self.n_items, lb.d_basis), dtype=torch.float32)
            q_r = lb.Q_resid_mat.to(device=self.device, dtype=torch.float32)
            if mode == "q2pi_D":
                lb.Q_2pi_transform.to(self.device)
            for s0 in range(0, self.n_items, chunk_b):
                s1 = min(self.n_items, s0 + chunk_b)
                idx_chunk = torch.arange(s0, s1, dtype=torch.long)
                j_c = jac_l[s0:s1].to(device=self.device, dtype=torch.float32)
                if mode == "q_resid_d":
                    m_c = lb.project_jacobian(
                        torch.matmul(j_c, q_r), self.device, item_indices=idx_chunk
                    )
                else:
                    m_c = lb.project_jacobian(j_c, self.device, item_indices=idx_chunk)
                    if mode == "q2pi_D":
                        m_c = lb.Q_2pi_transform.forward(m_c)
                norms_l[s0:s1] = torch.linalg.norm(m_c, dim=1).cpu()
            parts.append(norms_l)

        pooled = torch.cat(parts, dim=-1)
        self._proj_cache[ck] = pooled
        return pooled

    @torch.no_grad()
    def decode_pooled_topk(
        self,
        idx_k: torch.Tensor,  # [N, k_eff] global indices in [0, D_total)
        sel_vals: torch.Tensor,  # [N, k_eff] fp32 selected coordinate values
        *,
        mode: str,  # "native" | "q2pi_D" | "q_resid_d"
    ) -> tuple[dict[int, torch.Tensor], dict[int, float]]:
        """Decode pooled top-K indices/values back into per-layer deltas `{L: dx_L [N, d]}` (fp32 CPU)."""
        idx_cpu = idx_k.detach().cpu().long()
        vals_cpu = sel_vals.detach().cpu().float()
        n_items, k_eff = int(idx_cpu.shape[0]), int(idx_cpu.shape[1])
        rows_grid = torch.arange(n_items, dtype=torch.long).unsqueeze(1).expand(n_items, k_eff)

        dx_by_layer: dict[int, torch.Tensor] = {}
        mean_k_per_layer: dict[int, float] = {}

        for l_idx in self.layers:
            lb = self.layer_bases[l_idx]
            lo, hi = self.layer_offsets[l_idx]
            mask = (idx_cpu >= lo) & (idx_cpu < hi)
            r_sel = rows_grid[mask]
            c_sel = idx_cpu[mask] - lo
            v_sel = vals_cpu[mask]
            active_mask = v_sel.abs() > 1e-12
            mean_k_per_layer[l_idx] = float(active_mask.float().sum().item() / max(1, n_items))

            if mode == "q2pi_D":
                c_sp = torch.zeros((n_items, lb.d_basis), device=self.device, dtype=torch.float32)
                if r_sel.numel() > 0:
                    c_sp.index_put_(
                        (r_sel.to(self.device), c_sel.to(self.device)),
                        v_sel.to(self.device),
                        accumulate=True,
                    )
                lb.Q_2pi_transform.to(self.device)
                c_dec = lb.Q_2pi_transform.inverse(c_sp)
                dx_l = lb.decode_dense(c_dec, self.device, apply_qresid_out=False).cpu()
            else:
                dx_l = lb.decode_sparse_selected(
                    r_sel,
                    c_sel,
                    v_sel,
                    n_items=n_items,
                    dev=self.device,
                    apply_qresid_out=(mode == "q_resid_d"),
                ).cpu()
            dx_by_layer[l_idx] = dx_l

        return dx_by_layer, mean_k_per_layer


@torch.no_grad()
def _compute_pooled_scores(
    basis: MultiLayerBasisContext,
    vals_pooled: torch.Tensor,  # [N, D_total] CPU fp32
    signals: MultiLayerAttributionSignals,
    selector: str,
    *,
    mode: str,  # "native" | "q2pi_D" | "q_resid_d"
) -> torch.Tensor:
    """Compute `[N, D_total]` selection scores for any of the 12 Stage-1B selectors (strict zero-leakage CV!)."""
    if selector == "blind":
        return vals_pooled.abs()

    if selector == "unsup_jlens":
        j_norm = basis.get_projected_jlens_norm(signals, mode=mode)
        return j_norm * vals_pooled.abs()

    if selector in ("atp_signed", "atp_unsigned"):
        u = basis.get_projected_grad(signals, "atp", mode=mode)
        prod = u * vals_pooled
        return prod.abs() if selector == "atp_unsigned" else prod

    if selector == "relp_1bwd_no_ah":
        u = basis.get_projected_grad(signals, "relp_no_ah", mode=mode)
        return u * vals_pooled

    if selector == "relp_1bwd_ah":
        u = basis.get_projected_grad(signals, "relp_ah", mode=mode)
        return u * vals_pooled

    if selector == "ig_10":
        u = basis.get_projected_grad(signals, "ig10", mode=mode)
        return u * vals_pooled

    if selector in DATASET_INSAMPLE_GRAD_MAP:
        gkey = DATASET_INSAMPLE_GRAD_MAP[selector]
        u = basis.get_projected_grad(signals, gkey, mode=mode)
        prod = u * vals_pooled
        mean_all = prod.double().mean(dim=0).float()  # [D_total]
        return mean_all.unsqueeze(0).expand_as(vals_pooled)

    if selector in DATASET_SPLIT_GRAD_MAP:
        gkey = DATASET_SPLIT_GRAD_MAP[selector]
        u = basis.get_projected_grad(signals, gkey, mode=mode)
        prod = u * vals_pooled
        fold_ids = signals.fold_ids.detach().cpu().long()
        m0 = fold_ids == 0
        m1 = fold_ids == 1
        if not bool(m0.any().item()) or not bool(m1.any().item()):
            raise RuntimeError(f"Empty fold in prompt_split: fold0={int(m0.sum())}, fold1={int(m1.sum())}")
        # Strictly held-out: Fold 0 items score with Fold 1 mean; Fold 1 items score with Fold 0 mean!
        mean_f0 = prod[m0].double().mean(dim=0).float()  # [D_total]
        mean_f1 = prod[m1].double().mean(dim=0).float()  # [D_total]
        return torch.where(
            m0.unsqueeze(-1),
            mean_f1.unsqueeze(0).expand_as(vals_pooled),
            mean_f0.unsqueeze(0).expand_as(vals_pooled),
        )

    raise ValueError(f"Unsupported selector={selector!r}; expected one of {STAGE1B_SELECTORS}")


@torch.no_grad()
def _joint_l2_norms(dx_by_layer: Mapping[int, torch.Tensor], layers: Sequence[int]) -> torch.Tensor:
    """Return per-item joint 5-layer write norm `sqrt(sum_L ||dx_L[i]||_2^2)` `[N]` fp32 CPU."""
    sq = torch.zeros((dx_by_layer[layers[0]].shape[0],), dtype=torch.float64)
    for l_idx in layers:
        sq += dx_by_layer[l_idx].detach().double().cpu().pow(2).sum(dim=-1)
    return torch.sqrt(sq).float()


@torch.no_grad()
def _match_joint_write_energy(
    dx_by_layer: Mapping[int, torch.Tensor],
    layers: Sequence[int],
    target_joint_norm: torch.Tensor,  # [N] fp32 CPU
) -> tuple[dict[int, torch.Tensor], dict[str, float]]:
    """Scale all 5 layers per item by a single scalar `s_i = ||v_target[i]|| / ||v_raw[i]||`."""
    raw_norm = _joint_l2_norms(dx_by_layer, layers)  # [N]
    tgt = target_joint_norm.detach().float().cpu()
    valid = (raw_norm > 1e-8) & (tgt > 1e-8)
    scale = torch.where(valid, tgt / raw_norm.clamp_min(1e-12), torch.zeros_like(raw_norm))
    scaled = {
        l_idx: (dx_by_layer[l_idx].detach().float().cpu() * scale.unsqueeze(-1))
        for l_idx in layers
    }
    matched_norm = _joint_l2_norms(scaled, layers)
    max_mm = (
        float((matched_norm[valid] - tgt[valid]).abs().max().item())
        if bool(valid.any().item())
        else 0.0
    )
    return scaled, {
        "mean_raw_norm": float(raw_norm.mean().item()),
        "mean_matched_norm": float(matched_norm.mean().item()),
        "mean_scale": float(scale[valid].mean().item()) if bool(valid.any().item()) else 0.0,
        "max_norm_mismatch": max_mm,
        "n_zero_write_items": int((raw_norm <= 1e-8).sum().item()),
    }


@torch.no_grad()
def _pooled_grad_cos_dot(
    dx_by_layer: Mapping[int, torch.Tensor],
    grad_by_layer: Mapping[int, torch.Tensor] | None,
    layers: Sequence[int],
) -> tuple[float | None, float | None]:
    if grad_by_layer is None:
        return None, None
    dx_cat = torch.cat([dx_by_layer[l].detach().float().cpu() for l in layers], dim=-1)
    g_cat = torch.cat([grad_by_layer[l].detach().float().cpu() for l in layers], dim=-1)
    dots = (dx_cat * g_cat).sum(dim=-1)
    dn = torch.linalg.norm(dx_cat, dim=-1)
    gn = torch.linalg.norm(g_cat, dim=-1)
    valid = (dn > 1e-12) & (gn > 1e-12)
    cos = torch.where(valid, dots / (dn * gn).clamp_min(1e-30), torch.zeros_like(dots))
    return float(cos.mean().item()), float(dots.mean().item())


def _resolve_method_grad_map(
    signals: MultiLayerAttributionSignals, selector: str
) -> Mapping[int, torch.Tensor] | None:
    if selector in ("atp_signed", "atp_unsigned", "atp_insample", "atp_prompt_split"):
        return signals.grad_atp
    if selector == "relp_1bwd_no_ah":
        return signals.grad_relp_no_ah
    if selector in ("relp_1bwd_ah", "relp_insample", "relp_prompt_split"):
        return signals.grad_relp_ah
    if selector in ("ig_10", "ig10_prompt_split"):
        return signals.grad_ig10
    return None


@torch.no_grad()
def _select_and_decode_arm(
    basis: MultiLayerBasisContext,
    vals_pooled: torch.Tensor,
    signals: MultiLayerAttributionSignals,
    selector: str,
    k_total: int,
    *,
    mode: str,
    per_item_k_cap: torch.Tensor | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    k_eff = max(1, min(int(k_total), basis.d_total))
    scores = _compute_pooled_scores(basis, vals_pooled, signals, selector, mode=mode)
    # Run topk on compute device for speed on large D_total!
    sc_dev = scores.to(device=basis.device, dtype=torch.float32)
    _, idx_k = torch.topk(
        sc_dev,
        k=k_eff,
        dim=-1,
        largest=True,
        sorted=(per_item_k_cap is not None),
    )
    idx_cpu = idx_k.cpu()
    sel_vals = vals_pooled.gather(-1, idx_cpu)
    if per_item_k_cap is not None:
        cap = per_item_k_cap.detach().cpu().long().unsqueeze(-1)
        ranks = torch.arange(k_eff, dtype=torch.long).unsqueeze(0)
        sel_vals = torch.where(ranks < cap, sel_vals, torch.zeros_like(sel_vals))

    eff_nnz = (sel_vals.abs() > 1e-12).float().sum(dim=-1)
    tot_nnz = (vals_pooled.abs() > 1e-12).float().sum(dim=-1)
    dx_by_layer, mean_k_per_layer = basis.decode_pooled_topk(idx_cpu, sel_vals, mode=mode)

    raw_norm = _joint_l2_norms(dx_by_layer, basis.layers)
    norm_per_layer = {
        str(l): float(torch.linalg.norm(dx_by_layer[l], dim=-1).mean().item()) for l in basis.layers
    }
    meta = {
        "k_eff": int(k_eff),
        "eff_nnz_tensor": eff_nnz,
        "mean_effective_nonzero_delta_c": float(eff_nnz.mean().item()),
        "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
        "frac_items_k_saturated": float((float(k_eff) >= tot_nnz).float().mean().item()),
        "mean_k_per_layer": {str(k): v for k, v in mean_k_per_layer.items()},
        "mean_norm_per_layer": norm_per_layer,
        "joint_norm_tensor": raw_norm,
    }
    return dx_by_layer, meta


@torch.no_grad()
def compute_multilayer_selector_arms(
    basis: MultiLayerBasisContext,
    signals: MultiLayerAttributionSignals,
    selector: str,
    k_total: int,
    *,
    match_qresid_k_eff: bool = True,
) -> dict[str, tuple[dict[int, torch.Tensor], dict[str, Any]]]:
    """Compute all 6 Stage-1B variants for `(basis, selector, k_total)` across all 5 layers:
      `native`, `q2pi_D_raw`, `q2pi_D_norm_matched`, `q_resid_d_norm_matched`,
      `pure_noise_raw`, `pure_noise_norm_matched`.
    """
    if selector not in STAGE1B_SELECTORS:
        raise ValueError(f"Unsupported selector={selector!r}; expected one of {STAGE1B_SELECTORS}")

    g_method = _resolve_method_grad_map(signals, selector)
    g_atp = signals.grad_atp

    def _finalize(
        dx_map: dict[int, torch.Tensor],
        base_meta: dict[str, Any],
        *,
        norm_stats: dict[str, float] | None,
        k_eff_matched: bool = False,
    ) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
        cos_atp, dot_atp = _pooled_grad_cos_dot(dx_map, g_atp, basis.layers)
        cos_m, dot_m = _pooled_grad_cos_dot(dx_map, g_method, basis.layers)
        raw_n = base_meta["joint_norm_tensor"]
        if norm_stats is None:
            ns = {
                "mean_raw_norm": float(raw_n.mean().item()),
                "mean_matched_norm": float(raw_n.mean().item()),
                "mean_scale": 1.0,
                "max_norm_mismatch": 0.0,
                "n_zero_write_items": int((raw_n <= 1e-8).sum().item()),
            }
        else:
            ns = norm_stats
        stats = {
            "k_eff": int(base_meta["k_eff"]),
            "mean_raw_norm": float(ns["mean_raw_norm"]),
            "mean_matched_norm": float(ns["mean_matched_norm"]),
            "mean_scale": float(ns["mean_scale"]),
            "max_norm_mismatch": float(ns["max_norm_mismatch"]),
            "n_zero_write_items": int(ns["n_zero_write_items"]),
            "mean_effective_nonzero_delta_c": float(base_meta["mean_effective_nonzero_delta_c"]),
            "mean_total_nonzero_delta_c": float(base_meta["mean_total_nonzero_delta_c"]),
            "frac_items_k_saturated": float(base_meta["frac_items_k_saturated"]),
            "k_eff_matched_to_native": bool(k_eff_matched),
            "mean_k_per_layer": dict(base_meta["mean_k_per_layer"]),
            "mean_norm_per_layer": dict(base_meta["mean_norm_per_layer"]),
            "mean_cos_with_grad_atp": cos_atp,
            "mean_g_atp_dot_dx": dot_atp,
            "mean_cos_with_g_method": cos_m,
            "mean_g_method_dot_dx": dot_m,
        }
        return dx_map, stats

    out: dict[str, tuple[dict[int, torch.Tensor], dict[str, Any]]] = {}

    # 1. native
    dx_nat, meta_nat = _select_and_decode_arm(
        basis, basis.dc_nat_pooled, signals, selector, k_total, mode="native"
    )
    nat_joint_norm = meta_nat["joint_norm_tensor"]
    nat_eff_nnz = meta_nat["eff_nnz_tensor"]
    out["native"] = _finalize(dx_nat, meta_nat, norm_stats=None)

    # 2. q2pi_D_raw & q2pi_D_norm_matched
    dx_q2, meta_q2 = _select_and_decode_arm(
        basis, basis.dc_q2pi_pooled, signals, selector, k_total, mode="q2pi_D"
    )
    out["q2pi_D_raw"] = _finalize(dx_q2, meta_q2, norm_stats=None)
    dx_q2_nm, ns_q2 = _match_joint_write_energy(dx_q2, basis.layers, nat_joint_norm)
    out["q2pi_D_norm_matched"] = _finalize(dx_q2_nm, meta_q2, norm_stats=ns_q2)

    # 3. q_resid_d_norm_matched
    do_cap = bool(match_qresid_k_eff and selector in SIGNED_OR_DATASET_SELECTORS)
    cap_t = nat_eff_nnz.long().clamp(min=0, max=meta_nat["k_eff"]) if do_cap else None
    dx_qr, meta_qr = _select_and_decode_arm(
        basis,
        basis.dc_qresid_pooled,
        signals,
        selector,
        k_total,
        mode="q_resid_d",
        per_item_k_cap=cap_t,
    )
    dx_qr_nm, ns_qr = _match_joint_write_energy(dx_qr, basis.layers, nat_joint_norm)
    out["q_resid_d_norm_matched"] = _finalize(
        dx_qr_nm, meta_qr, norm_stats=ns_qr, k_eff_matched=do_cap
    )

    # 4. pure_noise_raw & pure_noise_norm_matched
    dx_pn, meta_pn = _select_and_decode_arm(
        basis, basis.dc_noise_pooled, signals, selector, k_total, mode="native"
    )
    out["pure_noise_raw"] = _finalize(dx_pn, meta_pn, norm_stats=None)
    dx_pn_nm, ns_pn = _match_joint_write_energy(dx_pn, basis.layers, nat_joint_norm)
    out["pure_noise_norm_matched"] = _finalize(dx_pn_nm, meta_pn, norm_stats=ns_pn)

    return out


__all__ = [
    "STAGE1B_SCHEMA_VERSION",
    "STAGE1B_SELECTORS",
    "STAGE1B_VARIANTS",
    "ContrastiveCircuitItem",
    "LayerCapturedStates",
    "MultiLayerAttributionSignals",
    "MultiLayerCircuitEvaluator",
    "LayerBasisSpec",
    "MultiLayerBasisContext",
    "make_balanced_fold_ids",
    "prepare_contrastive_pairs",
    "compute_mib_cpr_cmd",
    "compute_multilayer_selector_arms",
]
