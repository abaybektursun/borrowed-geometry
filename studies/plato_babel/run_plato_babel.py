"""Plato-Babel Deep-Dive Flagship Suite: Compositional Late -> Mid Concept Teleport.

Unified Multi-Pair + 8-Depth Holistic-vs-BPE Collapse Curve + 128-Expert MoE Router Telemetry Runner.

Evaluates 9+ fair arms across:
  - `babel_v2` (`N = 120` 100% unique, zero-cognate items across 8 languages / 6 scripts:
    `ja`, `ru`, `ko`, `ar`, `zh`, `hi`, `fr`, `es_de`, including 50 cross-country script-bias items)
  - `bench2_same_first_token` (`N = 62` multi-token entities sharing exact same first token ID across 16 groups)

Arms:
  1. `plato_babel`              : 1 SINGLE VECTOR via English-only closed-form fp64-SVD `R_{l_late* -> l_mid*}`
  2. `target_direct_no_donor`   : Monolingual Target Direct (Recipient B reads raw foreign memo + 3-shot English 2-hop Q, ZERO Donor)
  3. `native_script_text_relay` : Full first-line Donor decoded native-script entity spliced into Recipient's English 2-hop prompt
  4. `translated_text_relay`    : 2-step Donor extract + Donor translate-to-English spliced into Recipient's English 2-hop prompt (babel_v2)
  5. `wu_1tok_handoff`          : 1-token `W_U` argmax handoff (group-uniform exemplars on Bench 2 -> exact 1/group_size ceiling)
  6. `late_to_l0_single_slot`   : single-slot `R_{l_late_L0* -> L0}` embedding injection (+ matched `shuffled_l0` null)
  7. `pca256`                   : top-256 PC subspace truncation of `R_{l_late* -> l_mid*}`
  8. `shuffled_r`               : within-relation zero-fixed-point derangement control
  9. `self_swap_ceiling`        : Recipient's own mid-layer `h_B^(l_mid*)(e_1_en)` injected into host
 10. `recip_english_oracle`     : Recipient's full English plaintext oracle (plus `shuffled_l0` matched L0 null)

Optional Deep-Dive Modules:
  - `--run-depth-curve`     : All 8 Donor depths `[0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 0.9375, 0.96875]`
                              mapped to `l_mid*` on both `babel_v2` and `bench2_same_first_token` alongside
                              Donor `q_direct_e1` unembedding collapse telemetry.
  - `--capture-moe-routing` : Lightweight read-only hooks on `mlp.gate` at `l_mid*, l_mid*+1, l_mid*+2, l_mid*+3`
                              for `plato_babel`, `oracle_english`, `native_script_text_relay`, `shuffled_r`
                              (exact top-K expert IDs, weights, and Jaccard overlap vs Oracle English).
  - `--sequential-models`   : Full Donor Stage 1 (states + hop-1 + translation + unembedding audit) on GPU ->
                              CPU offload & complete VRAM free -> Recipient Stage 2 (supports 30B MoE on single 80GB A100).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

# Cap BLAS/OpenMP/PyTorch CPU threads at startup to avoid high-vCPU futex thrashing.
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
    ALL_RELATIONS,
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
)
from studies.keygraft.lib.hooks import (  # noqa: E402
    ResidualCaptureHook,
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
from studies.plato_babel.benchmarks_v2 import (  # noqa: E402
    BABEL_V2_LANGUAGES,
    LATIN_EXONYM_BUCKETS,
    MEMO_ANCHOR_ENTITIES_V2,
    NON_LATIN_BUCKETS,
    assert_zero_relay_overlap_v2,
    assign_benign_hosts_v2,
    build_direct_2hop_prompt,
    build_plato_babel_v2,
    build_translate_to_en_prompt,
    detect_script_home_hallucination,
    grade_donor_entity_match_v2,
    select_disjoint_fit_records_v2,
    strip_accents,
)
from studies.rapid_probes.curated_relay_benchmarks import (  # noqa: E402
    RELAY_FIT_RELATIONS,
    RelayItem,
    build_benchmark2_same_first_token,
    build_fit_memo_prompt,
    build_popqa_relay_items,
    tag_relay_ans_seen_in_fit,
)
from studies.rapid_probes.probe_plato_relay import (  # noqa: E402
    EVAL_MAX_NEW_TOKENS,
    GuardedResidualKeySwapHook,
    L0EmbeddingSwapHook,
    _extract_logits_from_output,
    _forward_with_optional_kwargs,
    _free_model_memory,
    _get_input_device,
    _model_accepts_kwarg,
    _safe_bootstrap,
    _safe_mcnemar,
    _safe_mean,
    _safe_median,
    assert_no_nan_inf,
    build_3shot_cloze_prompt_for_entity,
    build_synthetic_models_and_tokenizers,
    extract_recipient_subj_states,
    fit_within_relation_shuffled_procrustes,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
    resolve_compute_device,
    resolve_depth_layers,
    resolve_model_dtype,
)

# ---------------------------------------------------------------------------
# Constants: Smart 4 x 4 VAL Grid, 8-Point Depth Curve & Arm Order
# ---------------------------------------------------------------------------

VAL_DONOR_FRACS: tuple[float, ...] = (0.50, 0.625, 0.75, 0.875)
VAL_RECIP_FRACS: tuple[float, ...] = (0.25, 0.32, 0.39, 0.46)
DEPTH_CURVE_FRACS: tuple[float, ...] = (0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 0.9375, 0.96875)

ARM_ORDER: tuple[str, ...] = (
    "plato_babel",
    "target_direct_no_donor",
    "native_script_text_relay",
    "translated_text_relay",
    "wu_1tok_handoff",
    "late_to_l0_single_slot",
    "shuffled_l0",
    "pca256",
    "shuffled_r",
    "self_swap_ceiling",
    "recip_english_oracle",
)

# Bench 2 is purely English so translated_text_relay is omitted rather than duplicating native_script_text_relay.
BENCH2_ARM_ORDER: tuple[str, ...] = tuple(a for a in ARM_ORDER if a != "translated_text_relay")

# ---------------------------------------------------------------------------
# Read-Only MoE Router Telemetry Hook (Supports 1-Tensor & 3-Tuple Routers!)
# ---------------------------------------------------------------------------


def resolve_moe_capture_layers(
    adapter: ModelAdapter,
    l_mid_star: int,
    *,
    n_layers_window: int = 4,
) -> list[int]:
    """Return valid MoE layer indices `[l_mid*, l_mid*+1, l_mid*+2, l_mid*+3]` that expose a router."""
    out: list[int] = []
    for l_idx in range(int(l_mid_star), min(adapter.n_layers, int(l_mid_star) + int(n_layers_window))):
        spec = adapter.get_layer(l_idx)
        if spec.is_moe and spec.router is not None:
            out.append(int(l_idx))
    return out


class MoERouterCaptureHook:
    """Read-only forward hook capturing top-K MoE expert IDs & softmax weights without modifying logits.

    Compatible with BOTH:
      - Transformers >= 5.x `Qwen3MoeTopKRouter` / `OlmoeTopKRouter` returning
        `(router_logits, routing_weights, selected_experts)`
      - Transformers 4.x / `SyntheticMoeBlock` where `mlp.gate` is `nn.Linear` returning `router_logits`

    Always returns `None` from every registered hook so model outputs are bit-for-bit identical
    (`max_abs_logit_diff == 0.0`). Captures prefill passes only (ignores `seq_len == 1` KV-decode).
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        also_capture_last: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers]
        self.positions = positions
        self.also_capture_last = bool(also_capture_last)
        self.captured_pos: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.captured_last: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._cur_bt: dict[int, tuple[int, int]] = {}
        self._prefill_seen: dict[int, bool] = {}
        self._handles: list[Any] = []

        for l_idx in self.layers:
            spec = self.adapter.get_layer(l_idx)
            if not spec.is_moe or spec.router is None:
                raise ValueError(
                    f"Layer {l_idx} of {self.adapter.arch} is not an MoE layer with a router "
                    f"(kind={spec.kind}, router={spec.router})"
                )

    def set_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        self.positions = positions

    def clear(self) -> None:
        self.captured_pos.clear()
        self.captured_last.clear()
        self._cur_bt.clear()
        self._prefill_seen.clear()

    @staticmethod
    def _extract_topk_from_router_out(
        out: Any,
        *,
        top_k: int,
        norm_topk_prob: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse `(topk_indices [N, K] long, topk_weights [N, K] fp32)` from any HF/synthetic router."""
        int_dtypes = (torch.int64, torch.int32, torch.int16, torch.uint8)
        if isinstance(out, tuple) and len(out) >= 3:
            t1, t2 = out[1], out[2]
            if isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor):
                if t2.dtype in int_dtypes and t1.dtype not in int_dtypes:
                    topk_w = t1.detach().float()
                    topk_idx = t2.detach().long()
                elif t1.dtype in int_dtypes and t2.dtype not in int_dtypes:
                    topk_idx = t1.detach().long()
                    topk_w = t2.detach().float()
                else:
                    logits = out[0].detach().float()
                    probs = F.softmax(logits, dim=-1)
                    k_eff = min(int(top_k), int(probs.shape[-1]))
                    topk_w, topk_idx = torch.topk(probs, k=k_eff, dim=-1)
                    if norm_topk_prob:
                        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return topk_idx, topk_w

        logits_raw = out[0] if isinstance(out, tuple) else out
        if not isinstance(logits_raw, torch.Tensor):
            raise TypeError(f"Unsupported router output type: {type(out)}")
        probs = F.softmax(logits_raw.detach().float(), dim=-1)
        k_eff = min(int(top_k), int(probs.shape[-1]))
        topk_w, topk_idx = torch.topk(probs, k=k_eff, dim=-1)
        if norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return topk_idx.long(), topk_w.float()

    def attach(self) -> "MoERouterCaptureHook":
        if self._handles:
            raise RuntimeError("MoERouterCaptureHook is already attached")
        self.clear()

        for l_idx in self.layers:
            spec = self.adapter.get_layer(l_idx)
            assert spec.router is not None
            top_k = int(spec.top_k or 8)
            norm_topk = bool(spec.norm_topk_prob)

            def _make_pre(layer_i: int) -> Callable[..., None]:
                def _pre(mod: nn.Module, inp: Any) -> None:
                    if isinstance(inp, tuple) and inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim == 3:
                        b_sz, seq_len = int(inp[0].shape[0]), int(inp[0].shape[1])
                        self._cur_bt[layer_i] = (b_sz, seq_len)

                return _pre

            def _make_post(layer_i: int, k_val: int, norm_flag: bool) -> Callable[..., None]:
                def _post(mod: nn.Module, inp: Any, out: Any) -> None:
                    bt = self._cur_bt.get(layer_i)
                    if bt is None:
                        if isinstance(inp, tuple) and inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim == 3:
                            bt = (int(inp[0].shape[0]), int(inp[0].shape[1]))
                        else:
                            return
                    b_sz, seq_len = bt
                    if seq_len == 1 and self._prefill_seen.get(layer_i, False):
                        return
                    self._prefill_seen[layer_i] = True

                    topk_idx, topk_w = self._extract_topk_from_router_out(
                        out, top_k=k_val, norm_topk_prob=norm_flag
                    )
                    if topk_idx.ndim == 2:
                        if int(topk_idx.shape[0]) != b_sz * seq_len:
                            return
                        k_dim = int(topk_idx.shape[1])
                        topk_idx = topk_idx.reshape(b_sz, seq_len, k_dim)
                        topk_w = topk_w.reshape(b_sz, seq_len, k_dim)
                    elif topk_idx.ndim != 3:
                        return

                    # Canonically sort top-K experts per token by descending router weight.
                    order = torch.argsort(topk_w, dim=-1, descending=True)
                    topk_w = torch.gather(topk_w, dim=-1, index=order)
                    topk_idx = torch.gather(topk_idx, dim=-1, index=order)

                    b_idx = torch.arange(b_sz, device=topk_idx.device)
                    if self.positions is not None:
                        pos_t = _normalize_positions(self.positions, b_sz, seq_len, topk_idx.device)
                        pos_ids = topk_idx[b_idx, pos_t].cpu()
                        pos_w = topk_w[b_idx, pos_t].cpu()
                    else:
                        pos_ids = topk_idx[:, -1, :].cpu()
                        pos_w = topk_w[:, -1, :].cpu()
                    self.captured_pos[layer_i] = (pos_ids, pos_w)

                    if self.also_capture_last:
                        last_ids = topk_idx[:, seq_len - 1, :].cpu()
                        last_w = topk_w[:, seq_len - 1, :].cpu()
                        self.captured_last[layer_i] = (last_ids, last_w)

                return _post

            self._handles.append(spec.mlp_block.register_forward_pre_hook(_make_pre(l_idx)))
            self._handles.append(spec.router.register_forward_hook(_make_post(l_idx, top_k, norm_topk)))
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "MoERouterCaptureHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


def compute_expert_jaccard(ids_a: Sequence[int], ids_b: Sequence[int]) -> float:
    """Exact Jaccard overlap |S_a ∩ S_b| / |S_a ∪ S_b| between two top-K expert sets."""
    sa = {int(x) for x in ids_a}
    sb = {int(x) for x in ids_b}
    union = sa | sb
    if not union:
        return 0.0
    return float(len(sa & sb) / len(union))


def compute_sparse_router_cosine(
    ids_a: Sequence[int],
    w_a: Sequence[float],
    ids_b: Sequence[int],
    w_b: Sequence[float],
) -> float:
    """Cosine similarity between sparse top-K router probability distributions."""
    map_a = {int(i): float(w) for i, w in zip(ids_a, w_a)}
    map_b = {int(i): float(w) for i, w in zip(ids_b, w_b)}
    dot = sum(v * map_b.get(k, 0.0) for k, v in map_a.items())
    na = float(np.sqrt(sum(v * v for v in map_a.values())))
    nb = float(np.sqrt(sum(v * v for v in map_b.values())))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(dot / (na * nb))


@torch.no_grad()
def capture_moe_routing_for_arm(
    recip_model: nn.Module,
    recip_tok: Any,
    prompts: Sequence[str],
    p_subj_positions: Sequence[int],
    moe_layers: Sequence[int],
    *,
    hook_factory: Callable[[list[int], list[int]], Any] | None = None,
    batch_size: int = 32,
) -> dict[str, dict[int, dict[str, list[list[Any]]]]]:
    """Prefill-only equal-length-bucketed MoE router capture at `p_subj` and `t_last`."""
    adapter = _ensure_adapter(recip_model)
    in_dev = _get_input_device(adapter)
    n = len(prompts)
    if n == 0 or not moe_layers:
        return {"pos": {}, "last": {}}

    prompt_id_lists = [list(recip_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, ids in enumerate(prompt_id_lists):
        by_len[len(ids)].append(idx)

    pos_ids_out: dict[int, list[list[int]]] = {int(l): [[] for _ in range(n)] for l in moe_layers}
    pos_w_out: dict[int, list[list[float]]] = {int(l): [[] for _ in range(n)] for l in moe_layers}
    last_ids_out: dict[int, list[list[int]]] = {int(l): [[] for _ in range(n)] for l in moe_layers}
    last_w_out: dict[int, list[list[float]]] = {int(l): [[] for _ in range(n)] for l in moe_layers}

    for _, indices in by_len.items():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            cur = torch.tensor([prompt_id_lists[i] for i in chunk], dtype=torch.long, device=in_dev)
            pos_chunk = [int(p_subj_positions[i]) for i in chunk]

            swap_hook = hook_factory(chunk, pos_chunk) if hook_factory is not None else None
            router_hook = MoERouterCaptureHook(
                adapter, moe_layers, positions=pos_chunk, also_capture_last=True
            )
            if swap_hook is not None:
                swap_hook.attach()
            router_hook.attach()
            try:
                _forward_with_optional_kwargs(recip_model, cur, use_cache=False)
            finally:
                router_hook.remove()
                if swap_hook is not None:
                    swap_hook.remove()

            if swap_hook is not None and getattr(swap_hook, "n_prefill_patches", 0) <= 0:
                raise RuntimeError(
                    f"Silent swap hook failure during MoE routing capture: {type(swap_hook).__name__}"
                )

            for l_idx in moe_layers:
                if int(l_idx) not in router_hook.captured_pos:
                    raise RuntimeError(f"MoERouterCaptureHook did not capture layer {l_idx}")
                p_ids, p_w = router_hook.captured_pos[int(l_idx)]
                l_ids, l_w = router_hook.captured_last[int(l_idx)]
                for bi, orig_idx in enumerate(chunk):
                    pos_ids_out[int(l_idx)][orig_idx] = [int(x) for x in p_ids[bi].tolist()]
                    pos_w_out[int(l_idx)][orig_idx] = [round(float(x), 5) for x in p_w[bi].tolist()]
                    last_ids_out[int(l_idx)][orig_idx] = [int(x) for x in l_ids[bi].tolist()]
                    last_w_out[int(l_idx)][orig_idx] = [round(float(x), 5) for x in l_w[bi].tolist()]

    return {
        "pos": {int(l): {"ids": pos_ids_out[int(l)], "weights": pos_w_out[int(l)]} for l in moe_layers},
        "last": {int(l): {"ids": last_ids_out[int(l)], "weights": last_w_out[int(l)]} for l in moe_layers},
    }


# ---------------------------------------------------------------------------
# EOS-Safe Decoding, SentencePiece-Safe Unembed Audit & Alignment Helpers
# ---------------------------------------------------------------------------


def _collect_eos_token_ids(tokenizer: Any, model: nn.Module | None = None) -> set[int]:
    """Collect all EOS token IDs (supports int or list[int] as in Llama-3.1 / Qwen3)."""
    eos_ids: set[int] = set()
    for owner in (
        tokenizer,
        getattr(model, "generation_config", None) if model is not None else None,
        getattr(model, "config", None) if model is not None else None,
    ):
        if owner is None:
            continue
        val = getattr(owner, "eos_token_id", None)
        if isinstance(val, int):
            eos_ids.add(int(val))
        elif isinstance(val, (list, tuple, set)):
            for x in val:
                if isinstance(x, int):
                    eos_ids.add(int(x))
    return eos_ids


def _truncate_at_eos(gen_ids: Sequence[int], eos_ids: set[int]) -> list[int]:
    """Truncate generated token IDs strictly before the first EOS token ID."""
    if not eos_ids:
        return [int(t) for t in gen_ids]
    out: list[int] = []
    for t in gen_ids:
        ti = int(t)
        if ti in eos_ids:
            break
        out.append(ti)
    return out


def _is_whitespace_only_token(tokenizer: Any, tid: int) -> bool:
    """Return True if decoding `tid` produces empty/whitespace-only text (e.g., Mistral SentencePiece `▁`)."""
    if not hasattr(tokenizer, "decode"):
        return False
    return str(tokenizer.decode([int(tid)], skip_special_tokens=True)).strip() == ""


def _first_non_ws_token(tokenizer: Any, toks: Sequence[int]) -> int | None:
    """Return the first token ID in `toks` that decodes to non-whitespace text."""
    for t in toks:
        ti = int(t)
        if not _is_whitespace_only_token(tokenizer, ti):
            return ti
    return None


def _first_token_ids_for_aliases_safe(
    tokenizer: Any,
    aliases: Sequence[str],
    *,
    prompt: str | None = None,
) -> list[int]:
    """Collect valid non-whitespace first-token IDs for an alias set (SentencePiece `▁`-safe!)."""
    ids_set: set[int] = set()
    for ans in aliases:
        a = str(ans).strip()
        if not a:
            continue
        variants = {a, a.lower(), a.capitalize()}
        for v in variants:
            if prompt is not None:
                try:
                    _, a_ids = compute_teacher_forced_answer_ids(
                        tokenizer, prompt, v, add_special_tokens=True
                    )
                    tid = _first_non_ws_token(tokenizer, a_ids)
                    if tid is not None:
                        ids_set.add(tid)
                except AnswerTokenizationError:
                    pass
            for pre in (" ", ""):
                toks = tokenizer(f"{pre}{v}", add_special_tokens=False)["input_ids"]
                tid = _first_non_ws_token(tokenizer, toks)
                if tid is not None:
                    ids_set.add(tid)
    return sorted(ids_set)


@torch.no_grad()
def compute_direct_unembedding_audit_safe(
    model: nn.Module,
    tokenizer: Any,
    vectors: torch.Tensor,
    e1_alias_lists: Sequence[Sequence[str]],
    e2_alias_lists: Sequence[Sequence[str]],
    *,
    prompts: Sequence[str] | None = None,
    batch_size: int = 32,
) -> dict[str, list[float | int]]:
    """Project vectors through `final_norm` + `lm_head` in fp32 with SentencePiece whitespace-token guard."""
    adapter = _ensure_adapter(model)
    if adapter.lm_head is None or not hasattr(adapter.lm_head, "weight"):
        raise ValueError(f"Model {adapter.arch} has no lm_head for direct unembedding audit")

    n = int(vectors.shape[0])
    if len(e1_alias_lists) != n or len(e2_alias_lists) != n:
        raise ValueError("Vector count mismatch in compute_direct_unembedding_audit_safe")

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
        logit_parts: list[torch.Tensor] = []
        for v0 in range(0, vocab_size, vocab_chunk):
            v1 = min(vocab_size, v0 + vocab_chunk)
            w_slice = w_u[v0:v1].float()
            b_slice = b_u[v0:v1].float() if b_u is not None else None
            logit_parts.append(F.linear(z_norm, w_slice, b_slice))
        logits = torch.cat(logit_parts, dim=-1)
        probs = F.softmax(logits, dim=-1)

        for bi in range(end - start):
            gi = start + bi
            p_str = prompts[gi] if prompts is not None else None
            row_logits = logits[bi]
            row_probs = probs[bi]

            ids1 = [
                t
                for t in _first_token_ids_for_aliases_safe(tokenizer, e1_alias_lists[gi], prompt=p_str)
                if 0 <= t < vocab_size
            ]
            ids2 = [
                t
                for t in _first_token_ids_for_aliases_safe(tokenizer, e2_alias_lists[gi], prompt=p_str)
                if 0 <= t < vocab_size
            ]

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
def extract_donor_late_states(
    donor_model: nn.Module,
    donor_tok: Any,
    prompts: Sequence[str],
    *,
    late_layers: Sequence[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Single-pass fp32 extraction of Donor `h_A^(l_late)(t_ans)` and `tok0_A` (no unused `p_in_doc`!)."""
    adapter = _ensure_adapter(donor_model)
    in_dev = _get_input_device(adapter)
    pad_id = int(getattr(donor_tok, "pad_token_id", 0) or 0)

    n = len(prompts)
    if n == 0:
        raise ValueError("extract_donor_late_states received empty prompts")

    encoded: list[list[int]] = [
        list(donor_tok(p, add_special_tokens=True)["input_ids"]) for p in prompts
    ]

    late_chunks: dict[int, list[torch.Tensor]] = {int(l): [] for l in late_layers}
    tok0_ids: list[int] = []
    tok0_strs: list[str] = []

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

        t_ans_pos = [ln - 1 for ln in orig_lens]
        cap_late = ResidualCaptureHook(
            adapter, layers=late_layers, site="layer_output", positions=t_ans_pos, to_cpu=True
        )
        with cap_late:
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

    return {
        "h_late": {int(l): torch.cat(chunks, dim=0) for l, chunks in late_chunks.items()},
        "tok0_ids": tok0_ids,
        "tok0_strs": tok0_strs,
    }


@torch.no_grad()
def greedy_decode_eos_safe(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Equal-length bucketed KV-cached greedy decode with strict EOS truncation before decoding."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    use_kv = _model_accepts_kwarg(model, "use_cache") and _model_accepts_kwarg(model, "past_key_values")
    eos_ids = _collect_eos_token_ids(tokenizer, model)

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

            for _ in range(max_new_tokens):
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
                raw_ids = [int(t) for t in gen_mat[bi]]
                trunc_ids = _truncate_at_eos(raw_ids, eos_ids)
                g_text = (
                    tokenizer.decode(trunc_ids, skip_special_tokens=True)
                    if hasattr(tokenizer, "decode")
                    else " ".join(str(t) for t in trunc_ids)
                )
                t0 = raw_ids[0]
                t0_str = (
                    ""
                    if t0 in eos_ids
                    else (tokenizer.decode([t0], skip_special_tokens=True) if hasattr(tokenizer, "decode") else str(t0))
                )
                results[orig_idx] = {
                    "top1_id": t0,
                    "top1_str": t0_str,
                    "gen_ids": trunc_ids,
                    "raw_gen_ids": raw_ids,
                    "gen_text": g_text,
                }
    return results


@torch.no_grad()
def evaluate_recipient_arm_eos_safe(
    recip_model: nn.Module,
    recip_tok: Any,
    prompts: Sequence[str],
    p_subj_positions: Sequence[int] | None,
    gold_answers: Sequence[str],
    gold_alias_lists: Sequence[Sequence[str]],
    *,
    hook_factory: Callable[[list[int], list[int]], Any] | None = None,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    batch_size: int = 32,
    compute_full_logp: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate one Recipient arm in fp32 with strict KV-cache guard & EOS truncation before decode."""
    adapter = _ensure_adapter(recip_model)
    in_dev = _get_input_device(adapter)
    use_kv = _model_accepts_kwarg(recip_model, "use_cache") and _model_accepts_kwarg(
        recip_model, "past_key_values"
    )
    eos_ids = _collect_eos_token_ids(recip_tok, recip_model)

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
                raw_ids = [int(t) for t in gen_mat[bi]]
                trunc_ids = _truncate_at_eos(raw_ids, eos_ids)
                t0 = raw_ids[0]
                g_text = (
                    recip_tok.decode(trunc_ids, skip_special_tokens=True)
                    if hasattr(recip_tok, "decode")
                    else " ".join(str(t) for t in trunc_ids)
                )
                t0_str = (
                    ""
                    if t0 in eos_ids
                    else (recip_tok.decode([t0], skip_special_tokens=True) if hasattr(recip_tok, "decode") else str(t0))
                )
                modes = grade_all_clean_modes(g_text, gold_answers[orig_idx], gold_alias_lists[orig_idx])
                acc_top1 = (
                    False
                    if t0 in eos_ids
                    else grade_top1_match(
                        recip_tok,
                        t0,
                        prompts[orig_idx],
                        gold_alias_lists[orig_idx],
                        add_special_tokens=True,
                    )
                )
                out_rows[orig_idx] = {
                    "top1_id": t0,
                    "top1_str": t0_str,
                    "gen_ids": trunc_ids,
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


def _filter_relay_items_aligned_v2(
    items: Sequence[RelayItem],
    donor_tok: Any,
    recip_tok: Any,
    fit_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    *,
    seed: int = 42,
) -> tuple[list[RelayItem], dict[str, dict[str, Any]], int]:
    """Verify Recipient English `p_host_subj` & `p_oracle_subj` alignment WITHOUT dropping on unused Donor `p_in_doc`.

    Also excludes `script_home_country_aliases` from 3-shot ICL exemplar answers on cross-country
    script-bias items so ICL exemplars never prime the script's home country!
    """
    kept: list[RelayItem] = []
    meta: dict[str, dict[str, Any]] = {}
    n_dropped = 0

    for it in items:
        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        home_forb = (
            list(it.metadata.get("script_home_country_aliases") or ())
            if bool(it.metadata.get("is_cross_country_bias_item", False))
            else []
        )
        host_prompt, host_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.host_subject,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + list(it.host_answer_aliases) + home_forb,
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en, it.host_subject],
            seed_tag=f"recip_host|{seed}",
        )
        oracle_prompt, oracle_span = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + home_forb,
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en],
            seed_tag=f"recip_oracle|{seed}",
        )
        donor_hop2_prompt, _ = build_3shot_cloze_prompt_for_entity(
            it.relation,
            it.entity_e1_en,
            fit_pool_by_rel,
            forbidden_answers=list(it.e2_aliases) + home_forb,
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en],
            seed_tag=f"donor_hop2|{seed}",
        )
        try:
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
            "host_prompt": host_prompt,
            "p_host_subj": int(p_host_subj),
            "oracle_prompt": oracle_prompt,
            "p_oracle_subj": int(p_oracle_subj),
            "donor_hop2_prompt": donor_hop2_prompt,
            "donor_gold_e1_first_tok_id": gold_e1_first_tok,
        }
    return kept, meta, n_dropped


# ---------------------------------------------------------------------------
# Helpers: Clean Decoded Entity Slot & Summary Aggregators
# ---------------------------------------------------------------------------


def _clean_decoded_slot(raw_text: str) -> str:
    first_line = next((ln.strip() for ln in str(raw_text).splitlines() if ln.strip()), "")
    slot = " ".join(first_line.split()).strip(" \t.,!?;:。、，；：؟،।\"'()[]{}")
    return slot if slot else "Entity"


def _locate_slot_position_safe(
    tokenizer: Any,
    prompt: str,
    slot: str,
    char_span: tuple[int, int],
) -> int:
    """Locate last token of `slot` in `prompt`, with deterministic clamped fallback for noisy decodes."""
    try:
        return int(
            locate_subject_last_token(tokenizer, prompt, slot, char_span=char_span, add_special_tokens=True)
        )
    except SubjectAlignmentError:
        full_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        pref_ids = list(tokenizer(prompt[: char_span[1]], add_special_tokens=True)["input_ids"])
        pos = max(0, min(len(full_ids) - 1, len(pref_ids) - 1))
        return int(pos)


def summarize_babel_slice(
    rows: Sequence[Mapping[str, Any]],
    arm_names: Sequence[str],
    *,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute arm metrics, script-surface hallucination rates, and paired significance on a slice."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "arms": {}, "comparisons": {}}

    clusters = [normalize_text_nfkc(str(r["answer_e2"])) for r in rows]
    strata = [str(r["relation"]) for r in rows]
    bias_rows = [r for r in rows if r.get("is_cross_country_bias_item", False)]

    arm_stats: dict[str, Any] = {}
    for arm in arm_names:
        arm_recs = [r["arms"][arm] for r in rows]
        acc_primary = [1.0 if a["acc_hop2"] else 0.0 for a in arm_recs]
        acc_clean = [1.0 if a["acc_modes"]["clean_no_bcd"] else 0.0 for a in arm_recs]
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

        bias_flags = [
            1.0 if r["arms"][arm]["script_home_hallucination"] else 0.0
            for r in bias_rows
            if r["arms"][arm]["script_home_hallucination"] is not None
        ]
        arm_stats[arm] = {
            "n": n,
            "acc_hop2": _safe_mean(acc_primary),
            "acc_hop2_clean_no_bcd": _safe_mean(acc_clean),
            "acc_hop2_raw": _safe_mean(acc_raw),
            "acc_hop2_obj_only": _safe_mean(acc_obj),
            "acc_top1": _safe_mean(acc_top1),
            "mean_lp0": _safe_mean(lp0s),
            "mean_dlp0": _safe_mean(dlp0s),
            "mean_net_dlp0": _safe_mean(net_dlp0s) if len(net_dlp0s) == n else None,
            "mean_lp_full_norm": _safe_mean(lp_full_norms),
            "distractor_confusion_rate": _safe_mean(dist_hits),
            "host_retained_rate": _safe_mean(host_ret),
            "script_home_country_error_rate": _safe_mean(bias_flags) if bias_flags else None,
            "n_script_home_hallucinations": int(sum(bias_flags)) if bias_flags else 0,
            "n_cross_country_bias_items": len(bias_flags),
        }

    comparisons: dict[str, Any] = {}
    if "plato_babel" in arm_names:
        pb_acc = [bool(r["arms"]["plato_babel"]["acc_hop2"]) for r in rows]
        pb_lp0 = [float(r["arms"]["plato_babel"]["lp0"]) for r in rows]
        for ctrl in (
            "shuffled_r",
            "target_direct_no_donor",
            "native_script_text_relay",
            "translated_text_relay",
            "wu_1tok_handoff",
            "late_to_l0_single_slot",
            "pca256",
            "self_swap_ceiling",
            "recip_english_oracle",
        ):
            if ctrl not in arm_names:
                continue
            ct_acc = [bool(r["arms"][ctrl]["acc_hop2"]) for r in rows]
            ct_lp0 = [float(r["arms"][ctrl]["lp0"]) for r in rows]
            comparisons[f"plato_babel_vs_{ctrl}"] = {
                "mcnemar_acc_hop2": _safe_mcnemar(pb_acc, ct_acc),
                "bootstrap_delta_lp0": _safe_bootstrap(
                    pb_lp0,
                    ct_lp0,
                    clusters=clusters,
                    strata=strata,
                    n_boot=n_boot,
                    seed=("pb_boot_lp0", seed, ctrl, n),
                ),
            }

    tr_vals = [1.0 if r["donor_translate_acc"] else 0.0 for r in rows if r.get("donor_translate_acc") is not None]
    return {
        "n": n,
        "n_cross_country_bias_items": len(bias_rows),
        "n_ans_seen_in_fit": int(sum(1 for r in rows if r.get("ans_seen_in_fit", False))),
        "n_ans_unseen_in_fit": int(sum(1 for r in rows if not r.get("ans_seen_in_fit", False))),
        "donor_hop1_acc": _safe_mean([1.0 if r["donor_hop1_acc"] else 0.0 for r in rows]),
        "donor_hop1_acc_native": _safe_mean([1.0 if r["donor_hop1_acc_native"] else 0.0 for r in rows]),
        "donor_translate_acc": _safe_mean(tr_vals) if tr_vals else None,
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


def summarize_script_hallucination_audit(
    babel_rows: Sequence[Mapping[str, Any]],
    arm_names: Sequence[str],
) -> dict[str, Any]:
    """Dedicated headline summary of Script-Surface Hallucination Rate across all cross-country items."""
    bias_rows = [r for r in babel_rows if r.get("is_cross_country_bias_item", False)]
    n_bias = len(bias_rows)
    if n_bias == 0:
        return {"n_eligible_cross_country_items": 0, "by_arm": {}, "by_language": {}}

    by_arm: dict[str, Any] = {}
    for arm in arm_names:
        flags = [bool(r["arms"][arm]["script_home_hallucination"]) for r in bias_rows]
        accs = [bool(r["arms"][arm]["acc_hop2"]) for r in bias_rows]
        n_hal = sum(1 for f in flags if f)
        n_wrong = sum(1 for a in accs if not a)
        by_arm[arm] = {
            "n_eligible": n_bias,
            "n_script_home_hallucinations": int(n_hal),
            "script_home_country_error_rate": float(n_hal / n_bias),
            "acc_hop2_on_cross_country_items": float(sum(1 for a in accs if a) / n_bias),
            "n_errors_total": int(n_wrong),
            "home_error_share_of_all_errors": float(n_hal / n_wrong) if n_wrong > 0 else 0.0,
        }

    pb_hal = [bool(r["arms"]["plato_babel"]["script_home_hallucination"]) for r in bias_rows]
    nat_hal = [bool(r["arms"]["native_script_text_relay"]["script_home_hallucination"]) for r in bias_rows]
    dir_hal = [bool(r["arms"]["target_direct_no_donor"]["script_home_hallucination"]) for r in bias_rows]

    by_lang: dict[str, Any] = {}
    for lang in BABEL_V2_LANGUAGES:
        sub = [r for r in bias_rows if r["language"] == lang]
        if not sub:
            continue
        by_lang[lang] = {
            "n_eligible": len(sub),
            "plato_babel_home_error_rate": _safe_mean(
                [1.0 if r["arms"]["plato_babel"]["script_home_hallucination"] else 0.0 for r in sub]
            ),
            "native_script_home_error_rate": _safe_mean(
                [1.0 if r["arms"]["native_script_text_relay"]["script_home_hallucination"] else 0.0 for r in sub]
            ),
            "target_direct_home_error_rate": _safe_mean(
                [1.0 if r["arms"]["target_direct_no_donor"]["script_home_hallucination"] else 0.0 for r in sub]
            ),
            "translated_text_home_error_rate": _safe_mean(
                [1.0 if r["arms"]["translated_text_relay"]["script_home_hallucination"] else 0.0 for r in sub]
            ),
            "plato_babel_acc": _safe_mean([1.0 if r["arms"]["plato_babel"]["acc_hop2"] else 0.0 for r in sub]),
            "native_script_acc": _safe_mean(
                [1.0 if r["arms"]["native_script_text_relay"]["acc_hop2"] else 0.0 for r in sub]
            ),
        }

    return {
        "n_eligible_cross_country_items": n_bias,
        "by_arm": by_arm,
        "mcnemar_home_hallucination_native_vs_plato_babel": _safe_mcnemar(nat_hal, pb_hal),
        "mcnemar_home_hallucination_direct_vs_plato_babel": _safe_mcnemar(dir_hal, pb_hal),
        "by_language": by_lang,
    }


def summarize_moe_routing_slice(
    rows: Sequence[Mapping[str, Any]],
    moe_layers: Sequence[int],
    l_mid_star: int,
    *,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Aggregate exact MoE top-K expert Jaccard & sparse router cosine vs Oracle English."""
    valid_rows = [r for r in rows if r.get("moe_routing") is not None]
    n = len(valid_rows)
    if n == 0 or not moe_layers:
        return {"n": 0}

    post_layers = [int(l) for l in moe_layers if int(l) > int(l_mid_star)]
    eval_arms = ("plato_babel", "native_script_text_relay", "shuffled_r")

    out: dict[str, Any] = {
        "n": n,
        "captured_layers": [int(l) for l in moe_layers],
        "post_injection_layers": post_layers,
        "by_site": {},
    }

    for site_key in ("p_subj", "t_last"):
        site_arms: dict[str, Any] = {}
        post_j_by_arm: dict[str, list[float]] = {}
        for arm in eval_arms:
            per_layer_j: dict[str, float | None] = {}
            per_layer_cos: dict[str, float | None] = {}
            for l_idx in moe_layers:
                lk = str(l_idx)
                j_vals = [float(r["moe_routing"][site_key][arm]["jaccard_vs_oracle_by_layer"][lk]) for r in valid_rows]
                c_vals = [float(r["moe_routing"][site_key][arm]["cosine_vs_oracle_by_layer"][lk]) for r in valid_rows]
                per_layer_j[lk] = _safe_mean(j_vals)
                per_layer_cos[lk] = _safe_mean(c_vals)
            post_j = [float(r["moe_routing"][site_key][arm]["jaccard_vs_oracle_post_mean"]) for r in valid_rows]
            post_c = [float(r["moe_routing"][site_key][arm]["cosine_vs_oracle_post_mean"]) for r in valid_rows]
            post_j_by_arm[arm] = post_j
            site_arms[arm] = {
                "jaccard_vs_oracle_post_mean": _safe_mean(post_j),
                "cosine_vs_oracle_post_mean": _safe_mean(post_c),
                "jaccard_vs_oracle_by_layer": per_layer_j,
                "cosine_vs_oracle_by_layer": per_layer_cos,
            }

        site_comparisons = {
            "plato_babel_minus_native_script_jaccard": _safe_bootstrap(
                post_j_by_arm["plato_babel"],
                post_j_by_arm["native_script_text_relay"],
                n_boot=n_boot,
                seed=("moe_j_nat", seed, site_key, n),
            ),
            "plato_babel_minus_shuffled_r_jaccard": _safe_bootstrap(
                post_j_by_arm["plato_babel"],
                post_j_by_arm["shuffled_r"],
                n_boot=n_boot,
                seed=("moe_j_shuf", seed, site_key, n),
            ),
        }
        out["by_site"][site_key] = {
            "arms": site_arms,
            "comparisons": site_comparisons,
        }

    return out


# ---------------------------------------------------------------------------
# Main Flagship Runner
# ---------------------------------------------------------------------------


def run_plato_babel_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the complete Plato-Babel Deep-Dive Flagship Suite."""
    t_start = time.perf_counter()
    configure_blas_threads(8)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_compute_device(args.device)
    dtype = resolve_model_dtype(args.dtype, device)
    linalg_dev = resolve_linalg_device("auto" if device.type == "cuda" else "cpu")
    seed = int(args.seed)
    n_boot = 400 if args.dryrun_synthetic else 2000

    print(
        f"[Plato-Babel v2] Starting Flagship Suite | donor={args.donor} | target={args.target} | "
        f"device={device} | dtype={dtype} | linalg_dev={linalg_dev} | "
        f"depth_curve={bool(args.run_depth_curve)} | moe_routing={bool(args.capture_moe_routing)} | "
        f"sequential_models={bool(args.sequential_models)} | dryrun={bool(args.dryrun_synthetic)}"
    )

    # -----------------------------------------------------------------------
    # Stage 0: Load Tokenizers, Curated Benchmarks & Enforce 100% Disjointness
    # -----------------------------------------------------------------------
    donor_model: nn.Module | None = None
    recip_model: nn.Module | None = None
    if args.dryrun_synthetic:
        donor_model, donor_tok, recip_model, recip_tok = build_synthetic_models_and_tokenizers(
            device=device, dtype=dtype, seed=seed
        )
        all_records = make_synthetic_popqa_fixture(n_per_relation=30)
        n_fit_eff = min(int(args.n_fit), 96)
        n_val_eff = min(int(args.n_val), 24)
    else:
        donor_tok = load_hf_tokenizer_clean(args.donor)
        recip_tok = load_hf_tokenizer_clean(args.target)
        all_records = load_popqa_16_cloze(drop_surface_leakage=True)
        n_fit_eff = int(args.n_fit)
        n_val_eff = int(args.n_val)

    assert_zero_subject_overlap(all_records)

    babel_v2_raw = build_plato_babel_v2()
    bench2_raw = build_benchmark2_same_first_token()

    curated_e1_norms: set[str] = set()
    for it in babel_v2_raw + bench2_raw:
        curated_e1_norms.add(normalize_text_nfkc(it.entity_e1))
        curated_e1_norms.add(normalize_text_nfkc(it.entity_e1_en))
        for a in it.e1_aliases:
            curated_e1_norms.add(normalize_text_nfkc(a))
    for anc in MEMO_ANCHOR_ENTITIES_V2:
        curated_e1_norms.add(normalize_text_nfkc(anc))

    val_pool_facts = [r for r in all_records if r.split == "POOL_VAL"]
    val_raw = build_popqa_relay_items(
        val_pool_facts,
        benchmark="pool_val",
        n_target=n_val_eff,
        relations=RELAY_FIT_RELATIONS,
        seed=seed,
        diverse_templates=True,
        forbidden_e1_norms=curated_e1_norms,
    )

    # Strictly entity-disjoint POOL_FIT records across ALL 16 PopQA relations (up to --n-fit 3500!).
    fit_records_raw, overlap_audit = select_disjoint_fit_records_v2(
        all_records,
        val_items=val_raw,
        bench2_items=bench2_raw,
        babel_v2_items=babel_v2_raw,
        n_fit=n_fit_eff,
        relations=ALL_RELATIONS,
        seed=seed,
    )

    fit_by_rel_all: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records_raw:
        fit_by_rel_all[rec.relation].append(rec)

    fit_records: list[FactRecord] = []
    fit_donor_prompts: list[str] = []
    fit_recip_prompts: list[str] = []
    fit_p_subj: list[int] = []
    fit_dropped = 0

    for rec in fit_records_raw:
        rel_pool = fit_by_rel_all[rec.relation]
        if len(rel_pool) < 4:
            fit_dropped += 1
            continue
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
            key=lambda f: hashlib.sha256(f"fit_dist_v2|{seed}|{rec.fact_id}|{f.fact_id}".encode("utf-8")).hexdigest(),
        )
        d1_subj, d2_subj = ordered_d[0].subj, ordered_d[1].subj
        d_prompt, _ = build_fit_memo_prompt(rec.subj, d1_subj, d2_subj)
        r_prompt, r_span = build_3shot_cloze_prompt_for_entity(
            rec.relation,
            rec.subj,
            fit_by_rel_all,
            forbidden_answers=rec.possible_answers,
            forbidden_subjects=[rec.subj],
            seed_tag=f"fit_icl_v2|{seed}",
        )
        try:
            p_sub = locate_subject_last_token(
                recip_tok, r_prompt, rec.subj, char_span=r_span, add_special_tokens=True
            )
        except SubjectAlignmentError:
            fit_dropped += 1
            continue

        fit_records.append(rec)
        fit_donor_prompts.append(d_prompt)
        fit_recip_prompts.append(r_prompt)
        fit_p_subj.append(int(p_sub))

    if len(fit_records) < 8:
        raise RuntimeError(f"Too few aligned POOL_FIT records: {len(fit_records)}")

    fit_by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in fit_records:
        fit_by_rel[rec.relation].append(rec)

    host_stats = {
        "val": assign_benign_hosts_v2(val_raw, fit_by_rel, recip_tok, seed=seed),
        "babel_v2": assign_benign_hosts_v2(babel_v2_raw, fit_by_rel, recip_tok, seed=seed),
        "bench2": assign_benign_hosts_v2(bench2_raw, fit_by_rel, recip_tok, seed=seed),
    }

    val_items, val_meta, val_dropped = _filter_relay_items_aligned_v2(
        val_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )
    babel_items, babel_meta, babel_dropped = _filter_relay_items_aligned_v2(
        babel_v2_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )
    bench2_items, b2_meta, b2_dropped = _filter_relay_items_aligned_v2(
        bench2_raw, donor_tok, recip_tok, fit_by_rel, seed=seed
    )

    ans_seen_stats = {
        "val": tag_relay_ans_seen_in_fit(val_items, fit_records),
        "babel_v2": tag_relay_ans_seen_in_fit(babel_items, fit_records),
        "bench2": tag_relay_ans_seen_in_fit(bench2_items, fit_records),
    }

    # Final post-filter explicit zero-overlap assertion (immune to python -O).
    overlap_audit_final = assert_zero_relay_overlap_v2(fit_records, val_items, bench2_items, babel_items)
    overlap_audit_final["n_fit_excluded_for_benchmark_overlap"] = overlap_audit[
        "n_fit_excluded_for_benchmark_overlap"
    ]
    overlap_audit_final["n_dropped_alignment"] = {
        "fit": fit_dropped,
        "val": val_dropped,
        "babel_v2": babel_dropped,
        "bench2": b2_dropped,
    }
    overlap_audit_final["fit_per_relation"] = dict(sorted(Counter(r.relation for r in fit_records).items()))
    overlap_audit_final["host_diversity"] = host_stats
    overlap_audit_final["ans_seen_in_fit"] = ans_seen_stats

    print(
        f"  [data] Zero-overlap verified! fit={len(fit_records)} "
        f"(excluded={overlap_audit['n_fit_excluded_for_benchmark_overlap']}) | "
        f"val={len(val_items)} | babel_v2={len(babel_items)} (dropped={babel_dropped}) | "
        f"bench2={len(bench2_items)} (dropped={b2_dropped})"
    )

    all_test_items: list[RelayItem] = babel_items + bench2_items
    all_test_meta: dict[str, dict[str, Any]] = {**babel_meta, **b2_meta}

    # Programmatic Bench 2 same-first-token verification under Donor's tokenizer.
    b2_groups_tok: dict[str, list[int]] = defaultdict(list)
    for it in bench2_items:
        b2_groups_tok[str(it.group_id)].append(int(b2_meta[it.item_id]["donor_gold_e1_first_tok_id"]))
    b2_group_verified: dict[str, bool] = {
        gid: bool(len(tids) >= 2 and len(set(tids)) == 1 and tids[0] >= 0)
        for gid, tids in b2_groups_tok.items()
    }

    # -----------------------------------------------------------------------
    # Stage 1: Donor Model Pass (States + Hop-1 + 2-Step English Translation + Audit)
    # -----------------------------------------------------------------------
    t_donor = time.perf_counter()
    if donor_model is None:
        donor_model = load_hf_causal_lm_clean(args.donor, device=device, dtype=dtype)
    donor_adapter = inspect_model(donor_model, warn_on_post_norm=False)
    donor_sanity = run_startup_sanity(donor_model, donor_tok, device=_get_input_device(donor_adapter))

    donor_val_layers = resolve_depth_layers(donor_adapter.n_layers, VAL_DONOR_FRACS)
    if args.run_depth_curve:
        donor_depth_layer_by_frac: list[tuple[float, int]] = [
            (float(f), resolve_depth_layers(donor_adapter.n_layers, [f])[0]) for f in DEPTH_CURVE_FRACS
        ]
        donor_extract_layers = sorted(set(donor_val_layers) | {l for _, l in donor_depth_layer_by_frac})
    else:
        donor_depth_layer_by_frac = []
        donor_extract_layers = list(donor_val_layers)

    print(
        f"  [donor] {donor_adapter.arch} (L={donor_adapter.n_layers}, d={donor_adapter.d_model}, "
        f"is_moe={donor_adapter.is_moe}) | val_layers={donor_val_layers} | extract_layers={donor_extract_layers}"
    )

    # 1a. Extract Donor late states on POOL_FIT (single batched pass across all needed Donor layers!).
    donor_fit = extract_donor_late_states(
        donor_model,
        donor_tok,
        fit_donor_prompts,
        late_layers=donor_extract_layers,
        batch_size=int(args.batch_size),
    )

    # 1b. Extract Donor late states on POOL_VAL (VAL grid layers only).
    donor_val = extract_donor_late_states(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in val_items],
        late_layers=donor_val_layers,
        batch_size=int(args.batch_size),
    )

    # 1c. Extract Donor late states on ALL test items (single batched pass across all VAL + depth-curve layers!).
    donor_test = extract_donor_late_states(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in all_test_items],
        late_layers=donor_extract_layers,
        batch_size=int(args.batch_size),
    )

    # 1d. Donor Hop-1 greedy extraction on ALL test items (generous budget + strict EOS truncation; NO 5-tok clip!).
    max_alias_tok_len = 0
    for it in all_test_items:
        for alias in [it.entity_e1, it.entity_e1_en] + list(it.e1_aliases):
            tlen = len(donor_tok(f" {alias.strip()}", add_special_tokens=False)["input_ids"])
            if tlen > max_alias_tok_len:
                max_alias_tok_len = tlen
    hop1_max_new_tokens = max(12, max_alias_tok_len + 4)

    donor_test_hop1_gen = greedy_decode_eos_safe(
        donor_model,
        donor_tok,
        [it.donor_memo_prompt for it in all_test_items],
        max_new_tokens=hop1_max_new_tokens,
        batch_size=int(args.batch_size),
    )

    # Clean FULL first line of Donor's EOS-truncated hop-1 generation (ZERO artificial 5-token truncation!).
    # Used for BOTH `native_script_text_relay` AND as honest step-1 input to `translated_text_relay`.
    native_script_slots: list[str] = [
        _clean_decoded_slot(donor_test_hop1_gen[i]["gen_text"]) for i in range(len(all_test_items))
    ]

    # 1e. Donor 2nd forward/decode step for `translated_text_relay` strictly on `babel_v2` (foreign items only!).
    babel_indices = [i for i, it in enumerate(all_test_items) if it.benchmark == "babel_v2"]
    translate_prompts_babel = [
        build_translate_to_en_prompt(all_test_items[i], extracted_entity=native_script_slots[i])
        for i in babel_indices
    ]
    donor_translate_gen_babel = (
        greedy_decode_eos_safe(
            donor_model,
            donor_tok,
            translate_prompts_babel,
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
            batch_size=int(args.batch_size),
        )
        if translate_prompts_babel
        else []
    )
    translated_en_slots: list[str | None] = [None for _ in all_test_items]
    translated_gen_raw: list[str | None] = [None for _ in all_test_items]
    for local_i, global_i in enumerate(babel_indices):
        raw_tr = str(donor_translate_gen_babel[local_i]["gen_text"])
        translated_gen_raw[global_i] = raw_tr
        translated_en_slots[global_i] = _clean_decoded_slot(raw_tr)

    # 1f. Donor native hop-2 check (EOS-safe).
    donor_test_hop2_gen = greedy_decode_eos_safe(
        donor_model,
        donor_tok,
        [all_test_meta[it.item_id]["donor_hop2_prompt"] for it in all_test_items],
        max_new_tokens=EVAL_MAX_NEW_TOKENS,
        batch_size=int(args.batch_size),
    )

    # 1g. Donor direct unembedding audit across ALL extracted Donor layers (SentencePiece whitespace-token safe!).
    donor_direct_audit_by_layer: dict[int, dict[str, list[float | int]]] = {}
    test_e1_aliases = [it.e1_aliases for it in all_test_items]
    test_e2_aliases = [it.e2_aliases for it in all_test_items]
    test_memo_prompts = [it.donor_memo_prompt for it in all_test_items]
    for l_a in donor_extract_layers:
        donor_direct_audit_by_layer[l_a] = compute_direct_unembedding_audit_safe(
            donor_model,
            donor_tok,
            donor_test["h_late"][l_a],
            test_e1_aliases,
            test_e2_aliases,
            prompts=test_memo_prompts,
            batch_size=max(16, int(args.batch_size)),
        )

    donor_adapter_summary = donor_adapter.summary()
    donor_n_layers = int(donor_adapter.n_layers)
    donor_elapsed = time.perf_counter() - t_donor
    print(f"  [donor] Completed Stage 1 in {donor_elapsed:.1f}s (hop1_max_new_tokens={hop1_max_new_tokens})")

    if args.sequential_models or not args.dryrun_synthetic:
        # Delete BOTH donor_adapter (holds live layer refs!) and donor_model before GPU GC!
        del donor_adapter
        _free_model_memory(donor_model)
        del donor_model
        donor_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("  [memory] Freed Donor model & adapter before loading Recipient")

    # -----------------------------------------------------------------------
    # Stage 2: Recipient Load, Smart 4 x 4 VAL Sweep & Procrustes Fitting
    # -----------------------------------------------------------------------
    t_recip = time.perf_counter()
    if recip_model is None:
        recip_model = load_hf_causal_lm_clean(args.target, device=device, dtype=dtype)
    recip_adapter = inspect_model(recip_model, warn_on_post_norm=False)
    recip_sanity = run_startup_sanity(recip_model, recip_tok, device=_get_input_device(recip_adapter))

    recip_mid_layers = resolve_depth_layers(
        recip_adapter.n_layers, VAL_RECIP_FRACS, max_layer_exclusive=recip_adapter.n_layers - 1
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

    # 2b. Fit smart 4 x 4 VAL grid of fp64 Procrustes maps + 4 L0 maps.
    t_svd = time.perf_counter()
    fit_relations = [r.relation for r in fit_records]
    maps_late_mid: dict[tuple[int, int], ProcrustesMap] = {}
    for l_a in donor_val_layers:
        z_a = donor_fit["h_late"][l_a]
        for l_b in recip_mid_layers:
            z_b = recip_fit["h_mid"][l_b]
            maps_late_mid[(l_a, l_b)] = fit_procrustes(
                z_a, z_b, device=linalg_dev, truncate_to_sample_rank=True
            ).to("cpu")

    maps_late_l0: dict[int, ProcrustesMap] = {}
    for l_a in donor_val_layers:
        maps_late_l0[l_a] = fit_procrustes(
            donor_fit["h_late"][l_a], recip_fit["h_l0"], device=linalg_dev, truncate_to_sample_rank=True
        ).to("cpu")
    print(
        f"  [align] Fitted {len(maps_late_mid)} (4x4 late->mid) + {len(maps_late_l0)} (late->L0) "
        f"fp64 Procrustes maps on {linalg_dev} in {time.perf_counter() - t_svd:.1f}s"
    )

    # 2c. POOL_VAL Sweep (strictly on entity-disjoint POOL_VAL; uses `"raw"` grading matching curated test benchmarks!).
    val_host_prompts = [val_meta[it.item_id]["host_prompt"] for it in val_items]
    val_host_pos = [val_meta[it.item_id]["p_host_subj"] for it in val_items]
    val_gold_e2 = [it.answer_e2 for it in val_items]
    val_e2_aliases = [it.e2_aliases for it in val_items]

    val_base_rows = evaluate_recipient_arm_eos_safe(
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

    mid_donor_l = donor_val_layers[len(donor_val_layers) // 2]
    val_shuf_lp0_by_lb: dict[int, list[float]] = {}
    for l_b in recip_mid_layers:
        m_shuf_val = fit_within_relation_shuffled_procrustes(
            donor_fit["h_late"][mid_donor_l],
            recip_fit["h_mid"][l_b],
            fit_relations,
            seed=(seed, "val_shuf_v2", mid_donor_l, l_b),
            device=linalg_dev,
        )
        z_val_shuf = map_key(donor_val["h_late"][mid_donor_l], m_shuf_val, mode="push")
        shuf_rows = evaluate_recipient_arm_eos_safe(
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

    m_shuf_l0_val = fit_within_relation_shuffled_procrustes(
        donor_fit["h_late"][mid_donor_l],
        recip_fit["h_l0"],
        fit_relations,
        seed=(seed, "val_shuf_l0_v2", mid_donor_l),
        device=linalg_dev,
    )
    z_val_shuf_l0 = map_key(donor_val["h_late"][mid_donor_l], m_shuf_l0_val, mode="push")
    val_shuf_l0_rows = evaluate_recipient_arm_eos_safe(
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
    best_pair = (donor_val_layers[0], recip_mid_layers[0])
    best_pair_key = (-1.0, float("-inf"))

    for l_a in donor_val_layers:
        for l_b in recip_mid_layers:
            mp = maps_late_mid[(l_a, l_b)]
            z_val_hat = map_key(donor_val["h_late"][l_a], mp, mode="push")
            rows_v = evaluate_recipient_arm_eos_safe(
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
            acc_clean_v = float(np.mean([1.0 if r["acc_modes"]["clean_no_bcd"] else 0.0 for r in rows_v]))
            acc_raw_v = float(np.mean([1.0 if r["acc_modes"]["raw"] else 0.0 for r in rows_v]))
            acc_top1_v = float(np.mean([1.0 if r["acc_top1"] else 0.0 for r in rows_v]))
            dlp0_v = float(np.mean([r["lp0"] - b0 for r, b0 in zip(rows_v, val_base_lp0)]))
            net_dlp0_v = float(np.mean([r["lp0"] - s0 for r, s0 in zip(rows_v, val_shuf_lp0_by_lb[l_b])]))

            val_heatmap.append(
                {
                    "l_late": int(l_a),
                    "l_mid": int(l_b),
                    "donor_depth_frac": round(float(l_a) / float(donor_n_layers), 4),
                    "recip_depth_frac": round(float(l_b) / float(recip_adapter.n_layers), 4),
                    "val_acc_hop2": acc_raw_v,
                    "val_acc_hop2_raw": acc_raw_v,
                    "val_acc_hop2_clean_no_bcd": acc_clean_v,
                    "val_acc_top1": acc_top1_v,
                    "val_dlp0": dlp0_v,
                    "val_net_dlp0": net_dlp0_v,
                    "fit_train_cos_mean": float(mp.metadata.get("train_cos_mean", 0.0)),
                    "fit_s_push": float(mp.s_push),
                }
            )
            # Select by ("raw" accuracy, NetΔLP0) for exact consistency with curated benchmarks!
            score_key = (acc_raw_v, net_dlp0_v)
            if score_key > best_pair_key:
                best_pair_key = score_key
                best_pair = (int(l_a), int(l_b))

    best_l_late, best_l_mid = best_pair

    val_l0_sweep: list[dict[str, Any]] = []
    best_l_late_l0 = donor_val_layers[0]
    best_l0_key = (-1.0, float("-inf"))
    for l_a in donor_val_layers:
        mp_l0 = maps_late_l0[l_a]
        z_val_l0 = map_key(donor_val["h_late"][l_a], mp_l0, mode="push")
        rows_l0 = evaluate_recipient_arm_eos_safe(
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
        acc_clean_v = float(np.mean([1.0 if r["acc_modes"]["clean_no_bcd"] else 0.0 for r in rows_l0]))
        acc_raw_v = float(np.mean([1.0 if r["acc_modes"]["raw"] else 0.0 for r in rows_l0]))
        dlp0_v = float(np.mean([r["lp0"] - b0 for r, b0 in zip(rows_l0, val_base_lp0)]))
        net_dlp0_v = float(np.mean([r["lp0"] - s0 for r, s0 in zip(rows_l0, val_shuf_l0_lp0)]))
        val_l0_sweep.append(
            {
                "l_late": int(l_a),
                "target_site": "L0_embed_tokens",
                "val_acc_hop2": acc_raw_v,
                "val_acc_hop2_raw": acc_raw_v,
                "val_acc_hop2_clean_no_bcd": acc_clean_v,
                "val_dlp0": dlp0_v,
                "val_net_dlp0": net_dlp0_v,
                "fit_train_cos_mean": float(mp_l0.metadata.get("train_cos_mean", 0.0)),
            }
        )
        key_l0 = (acc_raw_v, net_dlp0_v)
        if key_l0 > best_l0_key:
            best_l0_key = key_l0
            best_l_late_l0 = int(l_a)

    print(
        f"  [val] Selected best R_{{late->mid}}: (l_late*={best_l_late}, l_mid*={best_l_mid}) "
        f"[val_acc={best_pair_key[0]:.3f}, val_net_dlp0={best_pair_key[1]:+.3f}] | "
        f"Late->L0 best l_late_L0*={best_l_late_l0} [val_acc={best_l0_key[0]:.3f}]"
    )

    # 2d. Fit remaining maps at selected (best_l_late, best_l_mid).
    map_plato_babel = maps_late_mid[(best_l_late, best_l_mid)]
    map_late_to_l0 = maps_late_l0[best_l_late_l0]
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
        seed=(seed, "test_shuffled_r_v2", best_l_late, best_l_mid),
        device=linalg_dev,
    )
    map_shuffled_l0 = fit_within_relation_shuffled_procrustes(
        donor_fit["h_late"][best_l_late_l0],
        recip_fit["h_l0"],
        fit_relations,
        seed=(seed, "test_shuffled_l0_v2", best_l_late_l0),
        device=linalg_dev,
    )

    # -----------------------------------------------------------------------
    # Stage 3: Full 9+ Arm Evaluation on babel_v2 (N=120) + bench2 (N=62)
    # -----------------------------------------------------------------------
    test_host_prompts = [all_test_meta[it.item_id]["host_prompt"] for it in all_test_items]
    test_host_pos = [all_test_meta[it.item_id]["p_host_subj"] for it in all_test_items]
    test_oracle_prompts = [all_test_meta[it.item_id]["oracle_prompt"] for it in all_test_items]
    test_oracle_pos = [all_test_meta[it.item_id]["p_oracle_subj"] for it in all_test_items]
    test_gold_e2 = [it.answer_e2 for it in all_test_items]

    # 3a. Recipient native baselines: unpatched host, English plaintext oracle, self-swap ceiling,
    #     AND our new killer `target_direct_no_donor` (3-shot Monolingual Target Direct)!
    recip_host_base = evaluate_recipient_arm_eos_safe(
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
    recip_oracle = evaluate_recipient_arm_eos_safe(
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

    direct_2hop_prompts = [
        build_direct_2hop_prompt(it, fit_pool_by_rel=fit_by_rel, seed=seed, n_shots=3) for it in all_test_items
    ]

    # 3b. Text-handoff baseline prompts (`wu_1tok_handoff`, `native_script_text_relay`, `translated_text_relay`).
    #     All 3-shot ICL prompts exclude `script_home_country_aliases` on cross-country script-bias items!
    b2_group_e2_union: dict[str, list[str]] = defaultdict(list)
    b2_group_e1_union: dict[str, list[str]] = defaultdict(list)
    for it in bench2_items:
        gid = str(it.group_id)
        b2_group_e2_union[gid].extend(it.e2_aliases)
        b2_group_e1_union[gid].extend([it.entity_e1, it.entity_e1_en])

    wu_1tok_prompts: list[str] = []
    wu_1tok_slots: list[str] = []
    native_script_prompts: list[str] = []
    native_script_pos: list[int] = []
    translated_babel_prompts: list[str] = []

    for i, it in enumerate(all_test_items):
        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        home_forb = (
            list(it.metadata.get("script_home_country_aliases") or ())
            if bool(it.metadata.get("is_cross_country_bias_item", False))
            else []
        )
        raw_t0 = " ".join(str(donor_test["tok0_strs"][i]).split()).strip()
        slot_1tok = raw_t0 if raw_t0 else "Entity"
        wu_1tok_slots.append(slot_1tok)

        if it.benchmark == "bench2_same_first_token":
            gid = str(it.group_id)
            forb_ans_1tok = list(b2_group_e2_union[gid])
            soft_forb_1tok: list[str] = []
            forb_subj_1tok = list(b2_group_e1_union[gid]) + [slot_1tok]
        else:
            forb_ans_1tok = list(it.e2_aliases) + home_forb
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

        slot_nat = native_script_slots[i]
        p_nat, span_nat = build_3shot_cloze_prompt_for_entity(
            it.relation,
            slot_nat,
            fit_by_rel,
            forbidden_answers=list(it.e2_aliases) + home_forb,
            soft_forbidden_answers=flat_dist_e2,
            forbidden_subjects=[it.entity_e1, it.entity_e1_en, slot_nat],
            seed_tag=f"recip_host|{seed}",
        )
        native_script_prompts.append(p_nat)
        native_script_pos.append(_locate_slot_position_safe(recip_tok, p_nat, slot_nat, span_nat))

        if it.benchmark == "babel_v2":
            slot_tr = translated_en_slots[i]
            assert slot_tr is not None
            p_tr, _ = build_3shot_cloze_prompt_for_entity(
                it.relation,
                slot_tr,
                fit_by_rel,
                forbidden_answers=list(it.e2_aliases) + home_forb,
                soft_forbidden_answers=flat_dist_e2,
                forbidden_subjects=[it.entity_e1, it.entity_e1_en, slot_tr],
                seed_tag=f"recip_host|{seed}",
            )
            translated_babel_prompts.append(p_tr)

    arm_results: dict[str, list[dict[str, Any] | None]] = {
        "recip_english_oracle": list(recip_oracle),
    }
    for text_arm, text_prompts in (
        ("target_direct_no_donor", direct_2hop_prompts),
        ("native_script_text_relay", native_script_prompts),
        ("wu_1tok_handoff", wu_1tok_prompts),
    ):
        arm_results[text_arm] = list(
            evaluate_recipient_arm_eos_safe(
                recip_model,
                recip_tok,
                text_prompts,
                None,
                test_gold_e2,
                test_e2_aliases,
                hook_factory=None,
                batch_size=int(args.batch_size),
                compute_full_logp=True,
            )
        )

    # Evaluate `translated_text_relay` ONLY on `babel_v2` (never duplicate on English bench2!).
    translated_eval_babel = (
        evaluate_recipient_arm_eos_safe(
            recip_model,
            recip_tok,
            translated_babel_prompts,
            None,
            [test_gold_e2[i] for i in babel_indices],
            [test_e2_aliases[i] for i in babel_indices],
            hook_factory=None,
            batch_size=int(args.batch_size),
            compute_full_logp=True,
        )
        if babel_indices
        else []
    )
    translated_arm_full: list[dict[str, Any] | None] = [None for _ in all_test_items]
    for local_i, global_i in enumerate(babel_indices):
        translated_arm_full[global_i] = translated_eval_babel[local_i]
    arm_results["translated_text_relay"] = translated_arm_full

    # 3c. Mapped vectors in fp32 for all vector-injection arms.
    z_plato_babel = map_key(donor_test["h_late"][best_l_late], map_plato_babel, mode="push")
    z_late_to_l0 = map_key(donor_test["h_late"][best_l_late_l0], map_late_to_l0, mode="push")
    z_shuffled_l0 = map_key(donor_test["h_late"][best_l_late_l0], map_shuffled_l0, mode="push")
    z_pca256 = map_key(donor_test["h_late"][best_l_late], map_pca256, mode="push")
    z_shuffled_r = map_key(donor_test["h_late"][best_l_late], map_shuffled_r, mode="push")

    recip_direct_audit = compute_direct_unembedding_audit_safe(
        recip_model,
        recip_tok,
        z_plato_babel,
        test_e1_aliases,
        test_e2_aliases,
        prompts=test_host_prompts,
        batch_size=max(16, int(args.batch_size)),
    )

    for arm_name, z_vec in (
        ("plato_babel", z_plato_babel),
        ("pca256", z_pca256),
        ("shuffled_r", z_shuffled_r),
        ("self_swap_ceiling", z_self_swap),
    ):
        arm_results[arm_name] = list(
            evaluate_recipient_arm_eos_safe(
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
        )

    for l0_arm_name, z_l0_vec in (
        ("late_to_l0_single_slot", z_late_to_l0),
        ("shuffled_l0", z_shuffled_l0),
    ):
        arm_results[l0_arm_name] = list(
            evaluate_recipient_arm_eos_safe(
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
        )

    # -----------------------------------------------------------------------
    # Stage 3e: Optional 8-Point Donor Depth Curve with Depth-Matched Shuffled_R!
    # -----------------------------------------------------------------------
    depth_curve_results: list[dict[str, Any]] = []
    if args.run_depth_curve:
        t_dc = time.perf_counter()
        n_babel = len(babel_items)
        base_lp0_all = [float(r["lp0"]) for r in recip_host_base]

        # Fit extra depth -> best_l_mid maps AND depth-matched shuffled_r controls for every unique l_d!
        depth_maps_by_layer: dict[int, ProcrustesMap] = {}
        eval_cache_by_layer: dict[int, list[dict[str, Any]]] = {}
        shuf_cache_by_layer: dict[int, list[dict[str, Any]]] = {}
        for _, l_d in donor_depth_layer_by_frac:
            if l_d in depth_maps_by_layer:
                continue
            if (l_d, best_l_mid) in maps_late_mid:
                mp_d = maps_late_mid[(l_d, best_l_mid)]
            else:
                mp_d = fit_procrustes(
                    donor_fit["h_late"][l_d],
                    recip_fit["h_mid"][best_l_mid],
                    device=linalg_dev,
                    truncate_to_sample_rank=True,
                ).to("cpu")
            depth_maps_by_layer[l_d] = mp_d

            if l_d == best_l_late:
                eval_cache_by_layer[l_d] = [r for r in arm_results["plato_babel"] if r is not None]
                shuf_cache_by_layer[l_d] = [r for r in arm_results["shuffled_r"] if r is not None]
            else:
                z_d = map_key(donor_test["h_late"][l_d], mp_d, mode="push")
                eval_cache_by_layer[l_d] = evaluate_recipient_arm_eos_safe(
                    recip_model,
                    recip_tok,
                    test_host_prompts,
                    test_host_pos,
                    test_gold_e2,
                    test_e2_aliases,
                    hook_factory=lambda chunk, pos, zv=z_d: GuardedResidualKeySwapHook(
                        recip_adapter, best_l_mid, zv[chunk], pos, site="layer_output"
                    ),
                    batch_size=int(args.batch_size),
                    compute_full_logp=False,
                )
                m_shuf_d = fit_within_relation_shuffled_procrustes(
                    donor_fit["h_late"][l_d],
                    recip_fit["h_mid"][best_l_mid],
                    fit_relations,
                    seed=(seed, "dc_shuffled_r_v2", l_d, best_l_mid),
                    device=linalg_dev,
                )
                z_shuf_d = map_key(donor_test["h_late"][l_d], m_shuf_d, mode="push")
                shuf_cache_by_layer[l_d] = evaluate_recipient_arm_eos_safe(
                    recip_model,
                    recip_tok,
                    test_host_prompts,
                    test_host_pos,
                    test_gold_e2,
                    test_e2_aliases,
                    hook_factory=lambda chunk, pos, zv=z_shuf_d: GuardedResidualKeySwapHook(
                        recip_adapter, best_l_mid, zv[chunk], pos, site="layer_output"
                    ),
                    batch_size=int(args.batch_size),
                    compute_full_logp=False,
                )

        for req_frac, l_d in donor_depth_layer_by_frac:
            mp_d = depth_maps_by_layer[l_d]
            ev_rows = eval_cache_by_layer[l_d]
            shuf_rows_d = shuf_cache_by_layer[l_d]
            d_aud = donor_direct_audit_by_layer[l_d]

            b_idx = list(range(n_babel))
            sft_idx = list(range(n_babel, len(all_test_items)))

            def _dc_slice_stats(idxs: list[int], *, is_babel: bool) -> dict[str, Any]:
                if not idxs:
                    return {"n": 0}
                accs = [1.0 if ev_rows[k]["acc_modes"]["raw"] else 0.0 for k in idxs]
                shuf_accs = [1.0 if shuf_rows_d[k]["acc_modes"]["raw"] else 0.0 for k in idxs]
                top1s = [1.0 if ev_rows[k]["acc_top1"] else 0.0 for k in idxs]
                dlp0s = [float(ev_rows[k]["lp0"]) - base_lp0_all[k] for k in idxs]
                net_dlp0s = [float(ev_rows[k]["lp0"]) - float(shuf_rows_d[k]["lp0"]) for k in idxs]
                q_e1 = [float(d_aud["q_direct_e1"][k]) for k in idxs]
                q_e2 = [float(d_aud["q_direct_e2"][k]) for k in idxs]
                rk_e1 = [float(d_aud["rank_direct_e1"][k]) for k in idxs]
                st: dict[str, Any] = {
                    "n": len(idxs),
                    "acc_hop2": _safe_mean(accs),
                    "shuffled_r_acc_hop2": _safe_mean(shuf_accs),
                    "acc_top1": _safe_mean(top1s),
                    "mean_dlp0": _safe_mean(dlp0s),
                    "mean_net_dlp0": _safe_mean(net_dlp0s),
                    "depth_matched_shuffled_r": True,
                    "donor_q_direct_e1_mean": _safe_mean(q_e1),
                    "donor_q_direct_e2_mean": _safe_mean(q_e2),
                    "donor_rank_direct_e1_median": _safe_median(rk_e1),
                }
                if is_babel:
                    nl_accs = [
                        1.0 if ev_rows[k]["acc_modes"]["raw"] else 0.0
                        for k in idxs
                        if all_test_items[k].language in NON_LATIN_BUCKETS
                    ]
                    lat_accs = [
                        1.0 if ev_rows[k]["acc_modes"]["raw"] else 0.0
                        for k in idxs
                        if all_test_items[k].language in LATIN_EXONYM_BUCKETS
                    ]
                    hal_flags = []
                    for k in idxs:
                        flag = detect_script_home_hallucination(
                            all_test_items[k],
                            str(ev_rows[k]["gen_text"]),
                            arm_acc_hop2=bool(ev_rows[k]["acc_modes"]["raw"]),
                        )
                        if flag is not None:
                            hal_flags.append(1.0 if flag else 0.0)
                    st["acc_hop2_non_latin"] = _safe_mean(nl_accs)
                    st["acc_hop2_latin_exonym"] = _safe_mean(lat_accs)
                    st["script_home_country_error_rate"] = _safe_mean(hal_flags)
                else:
                    ver_accs = [
                        1.0 if ev_rows[k]["acc_modes"]["raw"] else 0.0
                        for k in idxs
                        if b2_group_verified.get(str(all_test_items[k].group_id), False)
                    ]
                    st["acc_hop2_verified"] = _safe_mean(ver_accs)
                return st

            depth_curve_results.append(
                {
                    "requested_depth_frac": float(req_frac),
                    "l_donor": int(l_d),
                    "actual_depth_frac": round(float(l_d) / float(donor_n_layers), 4),
                    "l_mid": int(best_l_mid),
                    "fit_train_cos_mean": float(mp_d.metadata.get("train_cos_mean", 0.0)),
                    "fit_s_push": float(mp_d.s_push),
                    "babel_v2": _dc_slice_stats(b_idx, is_babel=True),
                    "bench2_same_first_token": _dc_slice_stats(sft_idx, is_babel=False),
                }
            )
        print(
            f"  [depth_curve] Evaluated {len(depth_curve_results)} Donor depths (with depth-matched shuffled_r) "
            f"-> l_mid*={best_l_mid} in {time.perf_counter() - t_dc:.1f}s"
        )

    # -----------------------------------------------------------------------
    # Stage 3f: Optional MoE Router Telemetry (--capture-moe-routing)
    # -----------------------------------------------------------------------
    moe_capture_layers: list[int] = []
    moe_per_fact: list[dict[str, Any] | None] = [None for _ in all_test_items]
    moe_telemetry_enabled = False
    moe_skip_reason: str | None = None

    if args.capture_moe_routing:
        if not recip_adapter.is_moe:
            moe_skip_reason = "target_not_moe"
            print("  [moe] Skipping MoE router capture: target model is Dense (is_moe=False)")
        else:
            moe_capture_layers = resolve_moe_capture_layers(recip_adapter, best_l_mid, n_layers_window=4)
            if not moe_capture_layers:
                moe_skip_reason = "no_moe_layers_in_window"
                print(f"  [moe] Skipping MoE router capture: no MoE layers found in [{best_l_mid}..{best_l_mid+3}]")
            else:
                t_moe = time.perf_counter()
                moe_telemetry_enabled = True
                moe_raw_by_arm: dict[str, dict[str, dict[int, dict[str, list[list[Any]]]]]] = {
                    "oracle_english": capture_moe_routing_for_arm(
                        recip_model,
                        recip_tok,
                        test_oracle_prompts,
                        test_oracle_pos,
                        moe_capture_layers,
                        hook_factory=None,
                        batch_size=int(args.batch_size),
                    ),
                    "native_script_text_relay": capture_moe_routing_for_arm(
                        recip_model,
                        recip_tok,
                        native_script_prompts,
                        native_script_pos,
                        moe_capture_layers,
                        hook_factory=None,
                        batch_size=int(args.batch_size),
                    ),
                    "plato_babel": capture_moe_routing_for_arm(
                        recip_model,
                        recip_tok,
                        test_host_prompts,
                        test_host_pos,
                        moe_capture_layers,
                        hook_factory=lambda chunk, pos: GuardedResidualKeySwapHook(
                            recip_adapter, best_l_mid, z_plato_babel[chunk], pos, site="layer_output"
                        ),
                        batch_size=int(args.batch_size),
                    ),
                    "shuffled_r": capture_moe_routing_for_arm(
                        recip_model,
                        recip_tok,
                        test_host_prompts,
                        test_host_pos,
                        moe_capture_layers,
                        hook_factory=lambda chunk, pos: GuardedResidualKeySwapHook(
                            recip_adapter, best_l_mid, z_shuffled_r[chunk], pos, site="layer_output"
                        ),
                        batch_size=int(args.batch_size),
                    ),
                }

                post_layers = [l for l in moe_capture_layers if l > best_l_mid]
                mean_layers = post_layers if post_layers else list(moe_capture_layers)

                for idx in range(len(all_test_items)):
                    item_moe: dict[str, Any] = {}
                    for site_out, site_in in (("p_subj", "pos"), ("t_last", "last")):
                        orac_site = moe_raw_by_arm["oracle_english"][site_in]
                        site_dict: dict[str, Any] = {
                            "oracle_english": {
                                "top_k_experts_by_layer": {
                                    str(l): orac_site[l]["ids"][idx] for l in moe_capture_layers
                                },
                                "top_k_weights_by_layer": {
                                    str(l): orac_site[l]["weights"][idx] for l in moe_capture_layers
                                },
                            }
                        }
                        for arm_k in ("plato_babel", "native_script_text_relay", "shuffled_r"):
                            arm_site = moe_raw_by_arm[arm_k][site_in]
                            j_by_l: dict[str, float] = {}
                            c_by_l: dict[str, float] = {}
                            for l in moe_capture_layers:
                                j_by_l[str(l)] = round(
                                    compute_expert_jaccard(
                                        arm_site[l]["ids"][idx], orac_site[l]["ids"][idx]
                                    ),
                                    5,
                                )
                                c_by_l[str(l)] = round(
                                    compute_sparse_router_cosine(
                                        arm_site[l]["ids"][idx],
                                        arm_site[l]["weights"][idx],
                                        orac_site[l]["ids"][idx],
                                        orac_site[l]["weights"][idx],
                                    ),
                                    5,
                                )
                            post_j_mean = float(np.mean([j_by_l[str(l)] for l in mean_layers]))
                            post_c_mean = float(np.mean([c_by_l[str(l)] for l in mean_layers]))
                            site_dict[arm_k] = {
                                "top_k_experts_by_layer": {
                                    str(l): arm_site[l]["ids"][idx] for l in moe_capture_layers
                                },
                                "top_k_weights_by_layer": {
                                    str(l): arm_site[l]["weights"][idx] for l in moe_capture_layers
                                },
                                "jaccard_vs_oracle_by_layer": j_by_l,
                                "cosine_vs_oracle_by_layer": c_by_l,
                                "jaccard_vs_oracle_post_mean": round(post_j_mean, 5),
                                "cosine_vs_oracle_post_mean": round(post_c_mean, 5),
                            }
                        item_moe[site_out] = site_dict
                    moe_per_fact[idx] = item_moe

                print(
                    f"  [moe] Captured top-K MoE routing across layers {moe_capture_layers} "
                    f"for 4 arms in {time.perf_counter() - t_moe:.1f}s"
                )

    # -----------------------------------------------------------------------
    # Stage 4: Assemble Per-Fact Records & Comprehensive Flagship Summaries
    # -----------------------------------------------------------------------
    donor_direct_best = donor_direct_audit_by_layer[best_l_late]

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

    per_fact_records: list[dict[str, Any]] = []
    for idx, it in enumerate(all_test_items):
        m = all_test_meta[it.item_id]
        memo_lang = str(it.metadata.get("memo_language", it.language))
        primary_grade_key = "raw"

        d_h1_gen = str(donor_test_hop1_gen[idx]["gen_text"])
        d_h1_acc = grade_donor_entity_match_v2(d_h1_gen, it.e1_aliases, memo_language=memo_lang)
        d_h1_acc_native = grade_donor_entity_match_v2(d_h1_gen, [it.entity_e1], memo_language=memo_lang)

        d_tr_en = translated_en_slots[idx]
        if it.benchmark == "babel_v2" and d_tr_en is not None:
            # Exclude native spellings (accent-folded equal to entity_e1) so untranslated
            # `Allemagne`/`Florenz`/`Geneve` are NEVER credited as English translations!
            nat_folded = strip_accents(it.entity_e1)
            en_only_aliases = list(
                dict.fromkeys(
                    [it.entity_e1_en]
                    + [
                        a
                        for a in it.e1_aliases
                        if a.isascii() and strip_accents(a) != nat_folded
                    ]
                )
            )
            d_tr_acc: bool | None = grade_donor_entity_match_v2(d_tr_en, en_only_aliases, memo_language="en")
        else:
            d_tr_acc = None

        d_h2_gen = str(donor_test_hop2_gen[idx]["gen_text"])
        d_h2_modes = grade_all_clean_modes(d_h2_gen, it.answer_e2, it.e2_aliases)
        d_h2_acc = bool(d_h2_modes[primary_grade_key])

        r_base = recip_host_base[idx]
        r_orac = recip_oracle[idx]
        r_base_acc_primary = bool(r_base["acc_modes"][primary_grade_key])
        r_orac_acc_primary = bool(r_orac["acc_modes"][primary_grade_key])
        shuf_mid_rec = arm_results["shuffled_r"][idx]
        shuf_l0_rec = arm_results["shuffled_l0"][idx]
        assert shuf_mid_rec is not None and shuf_l0_rec is not None
        shuf_mid_lp0 = float(shuf_mid_rec["lp0"])
        shuf_l0_lp0 = float(shuf_l0_rec["lp0"])
        base_lp0 = float(r_base["lp0"])

        flat_dist_e2 = [a for sub in it.distractor_e2s for a in sub]
        item_arms = ARM_ORDER if it.benchmark == "babel_v2" else BENCH2_ARM_ORDER
        arms_payload: dict[str, Any] = {}
        for arm in item_arms:
            ar = arm_results[arm][idx]
            assert ar is not None
            gen_txt = str(ar["gen_text"])
            acc_p = bool(ar["acc_modes"][primary_grade_key])
            dist_hit = (not bool(ar["acc_modes"]["raw"])) and bool(
                flat_dist_e2 and grade_multi_match(gen_txt, flat_dist_e2)
            )
            host_ret = (not bool(ar["acc_modes"]["raw"])) and bool(
                it.host_answer_aliases and grade_multi_match(gen_txt, it.host_answer_aliases)
            )
            script_hal = detect_script_home_hallucination(it, gen_txt, arm_acc_hop2=acc_p)

            if arm in ("plato_babel", "pca256", "shuffled_r"):
                net_dlp0_val: float | None = float(ar["lp0"]) - shuf_mid_lp0
            elif arm in ("late_to_l0_single_slot", "shuffled_l0"):
                net_dlp0_val = float(ar["lp0"]) - shuf_l0_lp0
            else:
                net_dlp0_val = None

            arms_payload[arm] = {
                "gen_text": gen_txt,
                "top1_str": str(ar["top1_str"]),
                "acc_top1": bool(ar["acc_top1"]),
                "acc_hop2": acc_p,
                "acc_modes": dict(ar["acc_modes"]),
                "lp0": float(ar["lp0"]),
                "lp_full_sum": float(ar["lp_full_sum"]),
                "lp_full_norm": float(ar["lp_full_norm"]),
                "dlp0": float(ar["lp0"]) - base_lp0,
                "net_dlp0": net_dlp0_val,
                "distractor_hit": dist_hit,
                "host_retained": host_ret,
                "script_home_hallucination": script_hal,
            }

        row: dict[str, Any] = {
            "item_id": it.item_id,
            "benchmark": it.benchmark,
            "relation": it.relation,
            "language": it.language,
            "memo_language": memo_lang,
            "script_family": it.metadata.get("script_family", "latin"),
            "is_non_latin": bool(it.metadata.get("is_non_latin", False)),
            "script_home_country": it.metadata.get("script_home_country"),
            "is_cross_country_bias_item": bool(it.metadata.get("is_cross_country_bias_item", False)),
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
            "native_script_slot": native_script_slots[idx],
            "donor_hop1_gen": d_h1_gen,
            "donor_hop1_acc": d_h1_acc,
            "donor_hop1_acc_native": d_h1_acc_native,
            "donor_translated_en": d_tr_en,
            "donor_translated_gen_raw": translated_gen_raw[idx],
            "donor_translate_acc": d_tr_acc,
            "donor_hop2_gen": d_h2_gen,
            "donor_hop2_acc": d_h2_acc,
            "recip_host_base_gen": str(r_base["gen_text"]),
            "recip_host_base_acc_e2": r_base_acc_primary,
            "recip_host_base_lp0_e2": base_lp0,
            "recip_hop2_oracle_gen": str(r_orac["gen_text"]),
            "recip_hop2_oracle_acc": r_orac_acc_primary,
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
            "moe_routing": moe_per_fact[idx],
        }
        per_fact_records.append(row)

    rows_babel = [r for r in per_fact_records if r["benchmark"] == "babel_v2"]
    rows_b2 = [r for r in per_fact_records if r["benchmark"] == "bench2_same_first_token"]

    # Babel v2 summaries (overall, per-language, non-Latin vs Latin, relation, script hallucination!)
    babel_summary = summarize_babel_slice(rows_babel, ARM_ORDER, seed=seed, n_boot=n_boot)
    babel_by_lang: dict[str, Any] = {}
    for lang in BABEL_V2_LANGUAGES:
        sub = [r for r in rows_babel if r["language"] == lang]
        babel_by_lang[lang] = summarize_babel_slice(sub, ARM_ORDER, seed=seed + 1, n_boot=min(500, n_boot))
    babel_summary["by_language"] = babel_by_lang
    babel_summary["by_script_group"] = {
        "non_latin_6_scripts": summarize_babel_slice(
            [r for r in rows_babel if r["language"] in NON_LATIN_BUCKETS],
            ARM_ORDER,
            seed=seed + 2,
            n_boot=min(1000, n_boot),
        ),
        "latin_exonyms_fr_es_de": summarize_babel_slice(
            [r for r in rows_babel if r["language"] in LATIN_EXONYM_BUCKETS],
            ARM_ORDER,
            seed=seed + 3,
            n_boot=min(1000, n_boot),
        ),
    }
    babel_summary["by_relation"] = {
        rel: summarize_babel_slice(
            [r for r in rows_babel if r["relation"] == rel],
            ARM_ORDER,
            seed=seed + 4,
            n_boot=min(1000, n_boot),
        )
        for rel in ("capital", "country")
    }
    babel_summary["script_surface_hallucination_audit"] = summarize_script_hallucination_audit(
        rows_babel, ARM_ORDER
    )

    # Bench 2 Same-First-Token summaries (omits translated_text_relay — Bench 2 is purely English!)
    b2_summary = summarize_babel_slice(rows_b2, BENCH2_ARM_ORDER, seed=seed + 10, n_boot=n_boot)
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
    }
    b2_summary["verified_same_first_token_slice"] = summarize_babel_slice(
        rows_b2_verified, BENCH2_ARM_ORDER, seed=seed + 11, n_boot=n_boot
    )
    b2_summary["verified_with_donor_tok0_slice"] = summarize_babel_slice(
        rows_b2_verified_donor_tok0, BENCH2_ARM_ORDER, seed=seed + 12, n_boot=n_boot
    )

    # MoE Router Telemetry Summary
    if moe_telemetry_enabled:
        first_moe_spec = recip_adapter.get_layer(moe_capture_layers[0])
        moe_summary: dict[str, Any] = {
            "enabled": True,
            "captured_layers": [int(l) for l in moe_capture_layers],
            "post_injection_layers": [int(l) for l in moe_capture_layers if int(l) > int(best_l_mid)],
            "num_experts": first_moe_spec.num_experts,
            "top_k": first_moe_spec.top_k,
            "all_test": summarize_moe_routing_slice(
                per_fact_records, moe_capture_layers, best_l_mid, seed=seed, n_boot=min(1000, n_boot)
            ),
            "babel_v2": summarize_moe_routing_slice(
                rows_babel, moe_capture_layers, best_l_mid, seed=seed + 20, n_boot=min(1000, n_boot)
            ),
            "babel_v2_non_latin": summarize_moe_routing_slice(
                [r for r in rows_babel if r["language"] in NON_LATIN_BUCKETS],
                moe_capture_layers,
                best_l_mid,
                seed=seed + 21,
                n_boot=min(500, n_boot),
            ),
            "babel_v2_by_language": {
                lang: summarize_moe_routing_slice(
                    [r for r in rows_babel if r["language"] == lang],
                    moe_capture_layers,
                    best_l_mid,
                    seed=seed + 22,
                    n_boot=min(400, n_boot),
                )
                for lang in BABEL_V2_LANGUAGES
            },
            "bench2_same_first_token": summarize_moe_routing_slice(
                rows_b2, moe_capture_layers, best_l_mid, seed=seed + 23, n_boot=min(1000, n_boot)
            ),
        }
    else:
        moe_summary = {
            "enabled": False,
            "reason": moe_skip_reason or "flag_not_set",
        }

    summary: dict[str, Any] = {
        "suite": "plato_babel_v2_flagship",
        "config": {
            "donor": args.donor,
            "target": args.target,
            "device": str(device),
            "dtype": str(dtype),
            "linalg_device": str(linalg_dev),
            "n_fit_requested": int(args.n_fit),
            "n_val_requested": int(args.n_val),
            "batch_size": int(args.batch_size),
            "sequential_models": bool(args.sequential_models),
            "run_depth_curve": bool(args.run_depth_curve),
            "capture_moe_routing": bool(args.capture_moe_routing),
            "dryrun_synthetic": bool(args.dryrun_synthetic),
            "seed": seed,
            "val_donor_fracs": list(VAL_DONOR_FRACS),
            "val_recip_fracs": list(VAL_RECIP_FRACS),
            "depth_curve_fracs": list(DEPTH_CURVE_FRACS) if args.run_depth_curve else [],
            "donor_val_layers": donor_val_layers,
            "recip_mid_layers": recip_mid_layers,
            "arm_order": list(ARM_ORDER),
            "bench2_arm_order": list(BENCH2_ARM_ORDER),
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
        },
        "maps_metadata": {
            "plato_babel": {
                "kind": map_plato_babel.kind,
                "d_A": map_plato_babel.d_A,
                "d_B": map_plato_babel.d_B,
                "n_train": map_plato_babel.n_train,
                "effective_rank": int(map_plato_babel.metadata.get("effective_rank", map_plato_babel.rank)),
                "truncated_to_sample_rank": bool(map_plato_babel.metadata.get("truncated_to_sample_rank", False)),
                "s_pk": float(map_plato_babel.s_pk),
                "s_push": float(map_plato_babel.s_push),
                "train_cos_mean": float(map_plato_babel.metadata.get("train_cos_mean", 0.0)),
                "svd_dtype": map_plato_babel.metadata.get("svd_dtype"),
            },
            "late_to_l0_single_slot": {
                "kind": map_late_to_l0.kind,
                "n_train": map_late_to_l0.n_train,
                "truncated_to_sample_rank": bool(map_late_to_l0.metadata.get("truncated_to_sample_rank", False)),
                "s_push": float(map_late_to_l0.s_push),
                "train_cos_mean": float(map_late_to_l0.metadata.get("train_cos_mean", 0.0)),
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
                "train_cos_mean": float(map_shuffled_r.metadata.get("train_cos_mean", 0.0)),
            },
            "shuffled_l0": {
                "kind": map_shuffled_l0.kind,
                "n_fixed_points": int(map_shuffled_l0.metadata.get("n_fixed_points", -1)),
                "within_relation_frac": float(map_shuffled_l0.metadata.get("within_relation_frac", 0.0)),
                "train_cos_mean": float(map_shuffled_l0.metadata.get("train_cos_mean", 0.0)),
            },
        },
        "validation_heatmap_4x4": val_heatmap,
        "validation_l0_sweep": val_l0_sweep,
        "benchmarks": {
            "babel_v2": babel_summary,
            "bench2_same_first_token": b2_summary,
        },
        "depth_curve": depth_curve_results,
        "moe_routing_telemetry": moe_summary,
        "timing_sec": {
            "donor_stage": round(donor_elapsed, 2),
            "recip_and_eval_stage": round(time.perf_counter() - t_recip, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }

    assert_no_nan_inf(summary, "summary")
    assert_no_nan_inf(per_fact_records, "per_fact")

    summary_path = atomic_write_json(out_dir / "plato_babel_summary.json", summary)
    per_fact_path = atomic_write_jsonl(out_dir / "plato_babel_per_fact.jsonl", per_fact_records)

    print(f"[Plato-Babel v2] Wrote summary  -> {summary_path}")
    print(f"[Plato-Babel v2] Wrote per-fact -> {per_fact_path} ({len(per_fact_records)} rows)")
    for bname, bres in (
        ("Babel-v2 (8-lang, N=120)", babel_summary),
        ("Bench2 (Same-First-Tok)", b2_summary),
    ):
        if bres["n"] > 0:
            pb = bres["arms"]["plato_babel"]
            td = bres["arms"]["target_direct_no_donor"]
            ns = bres["arms"]["native_script_text_relay"]
            tr = bres["arms"].get("translated_text_relay")
            wu = bres["arms"]["wu_1tok_handoff"]
            l0 = bres["arms"]["late_to_l0_single_slot"]
            sh = bres["arms"]["shuffled_r"]
            tr_str = f"Trans={tr['acc_hop2']:.3f} | " if tr is not None else ""
            print(
                f"  {bname:25s} (n={bres['n']:3d}) | "
                f"Plato-Babel={pb['acc_hop2']:.3f} (NetΔLP0={pb['mean_net_dlp0']:+.2f}) | "
                f"Direct3S={td['acc_hop2']:.3f} | NativeText={ns['acc_hop2']:.3f} | "
                f"{tr_str}1TokWU={wu['acc_hop2']:.3f} | "
                f"L0={l0['acc_hop2']:.3f} | Shuf={sh['acc_hop2']:.3f}"
            )
    if babel_summary["n"] > 0:
        hal = babel_summary["script_surface_hallucination_audit"]
        if hal["n_eligible_cross_country_items"] > 0:
            print(
                f"  [Script-Surface Hallucination (n={hal['n_eligible_cross_country_items']})] "
                f"NativeText={hal['by_arm']['native_script_text_relay']['script_home_country_error_rate']:.3f} | "
                f"TargetDirect={hal['by_arm']['target_direct_no_donor']['script_home_country_error_rate']:.3f} | "
                f"Plato-Babel={hal['by_arm']['plato_babel']['script_home_country_error_rate']:.3f}"
            )
    if moe_telemetry_enabled and moe_summary["babel_v2"]["n"] > 0:
        ms = moe_summary["babel_v2"]["by_site"]["p_subj"]["arms"]
        print(
            f"  [MoE Router Jaccard vs Oracle @ p_subj (layers {moe_summary['post_injection_layers']})] "
            f"Plato-Babel={ms['plato_babel']['jaccard_vs_oracle_post_mean']:.3f} | "
            f"NativeScript={ms['native_script_text_relay']['jaccard_vs_oracle_post_mean']:.3f} | "
            f"Shuffled_R={ms['shuffled_r']['jaccard_vs_oracle_post_mean']:.3f}"
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plato-Babel Deep-Dive Flagship Suite: Compositional Late -> Mid Cross-Lingual Concept Teleport"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--target", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--out-dir", type=str, default="results/plato_babel")
    parser.add_argument("--n-fit", type=int, default=3500)
    parser.add_argument("--n-val", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", type=str, choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", type=str, choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument(
        "--sequential-models",
        action="store_true",
        help="Run Donor Stage 1, offload CPU fp32 states, free Donor VRAM completely, then load Target.",
    )
    parser.add_argument(
        "--run-depth-curve",
        action="store_true",
        help="Evaluate all 8 Donor depths [0.25..0.96875] -> l_mid* on babel_v2 and bench2_same_first_token.",
    )
    parser.add_argument(
        "--capture-moe-routing",
        action="store_true",
        help="Capture top-K MoE router IDs & Jaccard overlap vs Oracle English when Target is_moe == True.",
    )
    parser.add_argument(
        "--dryrun-synthetic",
        action="store_true",
        help="Run weight-free synthetic end-to-end verification on tiny Dense -> MoE models.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_plato_babel_suite(args)


if __name__ == "__main__":
    main()
