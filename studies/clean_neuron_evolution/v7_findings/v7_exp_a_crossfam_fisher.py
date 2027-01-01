"""V7 Kill-Test A-CrossFamily: Pure-FP32 `fwAD` Directional Curvature & Diagonal Fisher
Across Qwen2.5-7B (`ORZ-7B`, `SimpleRL-Zoo`, `Instruct`) and Llama-3.1-Tulu-3-8B (`DPO->RLVR`,
optional `SFT->DPO`).

Audit-Gate-0 & Gate-1 hardened implementation (`V7_IRREFUTABLE_FINDINGS_PLAN.md` Suite 3 / A.1):
  - **Fully Parameterized Cross-Family Registry (`FamilyTransitionSpec`):**
      No OLMo EOS IDs (`[100257, 100265]`) are EVER unioned onto Qwen or Llama (hard-asserted
      at runtime). EOS IDs are bounded against full tokenizer length `max(len(tok), vocab_size,
      model_vocab_size)` so added special tokens (`151643/151645` on Qwen, `128001/128009` on
      Llama) are preserved. Per-anchor prompt templates (`tulu3_chat` via `apply_chat_template`
      on Tulu-3; clean `base_math_qa` on Qwen2.5-7B Base), BOS symmetry across math AND WikiText,
      probe layers, native dtypes, and `MLPAdapter._pre_mlp_norm` folding are validated at startup.
  - **Fresh Disjoint Held-Out GSM8K Eval Set (`n=64`) + Frozen Single Scoring Support:**
      Strictly disjoint from V6's 128 GSM8K indices (`v5_2_e3_clean_cot_rollouts.json`), with
      ONE frozen scoring support per anchor (`math_anchor_gen`, `math_human_gold`,
      `wikitext_matched`, `wikitext_fisher_m1024`) enforcing `min_scored_len >= 4`.
  - **Native `F32` Preservation on `SimpleRL-Zoo` (`BF16->F32`) + Separate `bf16`-Cast Sensitivity:**
      Primary analysis runs on exact native `float32` `DeltaW = W_target_f32 - W_anchor_bf16.float()`
      with continuous nulls (`A_global_cont`, `A_mat_cont`, `B_neuron_cont`, `C1_rademacher`,
      `C2_neuron_perm`, `Model D continuous` — NO unconditional BF16 rounding!). A separate
      `sensitivity_bf16_cast` branch runs side-by-side without overwriting or constraining primary.
  - **High-Reliability WikiText Diagonal Fisher (`M=1,024` tokens, `512/512` split-half) + Per-Metric Gating:**
      Computes dual split-half Spearman-Brown reliability per estimator (`F_exact_tok`,
      `F_true_sampled_tok`) using immediate 1D per-neuron `fp64` reduction (`~11 MB` total).
      `R_off(math)` & domain curvature selectivity gate strictly on Stage 1C; `delta_rho_math`
      gates on `math_r_SB >= 0.75`; WikiText `r_SB` gates ONLY WikiText diagonal Fisher and
      domain partials (never vetoing primary replication!). Mixed `Qwen2.5-7B-Instruct` contrast
      is reported as a clean secondary sub-verdict (`vs_mixed_instruct_comparator`).
  - **Memory-Streamed GPU (`<= 60 GiB`) & Host RAM (`<= 65 GiB`) + Atomic Per-Draw Resume:**
      In-place FP64 tangent normalization, immediate freeing of `v_real`/`v_d` before null draws,
      hook-streamed Stage 1C reverse autograd (`~39 GB` peak), one-target-at-a-time streaming,
      and per-draw / per-(corpus, estimator) atomic resume shards with `--smoke` isolation.
  - **Zero `scipy` dependency**, pure `fp32`/`fp64` (`allow_tf32=False`), startup `B=4` vs `B=1`
      JVP parity gate, and `MLPAdapter.gate0_parity_check`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import platform
import re
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    atomic_write_json,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    kl_div_from_logits_fp64,
    load_verified_cache,
    sha256_json_obj,
)

THIS_SCRIPT_PATH = Path(__file__).resolve()

# ---------------------------------------------------------------------------
# 1. Constants, V6 Excluded GSM8K Indices & Cross-Family Spec Registry
# ---------------------------------------------------------------------------

PROJECTIONS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
FORBIDDEN_OLMO_EOS_IDS: Tuple[int, ...] = (100257, 100265)

DEFAULT_LM_HEAD_CHUNK: int = 128
DEFAULT_MAX_SEQ_LEN: int = 512
DEFAULT_MIN_SCORED_LEN: int = 4
DEFAULT_WIKITEXT_STRIDE: int = 1024
DEFAULT_N_PROBLEMS: int = 64
DEFAULT_WIKITEXT_FISHER_TOKENS: int = 1024
DEFAULT_MATH_FISHER_TOKENS: int = 512
DEFAULT_BISECT_STEPS: int = 25
DEFAULT_R_SB_THRESHOLD: float = 0.75
DEFAULT_SECANT_SMALL_EPS: float = 0.05
DEFAULT_FD_EPS_GRID: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3)
DEFAULT_FD_EPS_GRID_LAYER: Tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)
DEFAULT_GSM8K_TEST_SIZE: int = 1319
DEFAULT_FRESH_GSM8K_SEED: int = 202707

# Exact V6 `n=64` (first 64 rollouts of `v5_2_e3_clean_cot_rollouts.json`) and full `n=128` indices.
# V7 fresh `n=64` GSM8K eval indices are strictly disjoint from ALL 128 V6 indices!
V6_GSM8K_64_INDICES: Tuple[int, ...] = (
    20, 23, 30, 48, 60, 80, 82, 127, 130, 131, 138, 180, 184, 230, 231, 233,
    237, 368, 387, 429, 455, 457, 473, 511, 553, 556, 582, 595, 615, 618, 631, 632,
    671, 705, 751, 754, 777, 790, 797, 831, 892, 913, 917, 936, 945, 953, 954, 958,
    967, 993, 1010, 1029, 1045, 1057, 1059, 1139, 1163, 1165, 1181, 1220, 1269, 1272, 1276, 1284,
)

V6_GSM8K_128_INDICES: Tuple[int, ...] = (
    14, 20, 23, 30, 45, 47, 48, 53, 60, 69, 80, 82, 83, 86, 111, 125,
    127, 129, 130, 131, 134, 138, 140, 142, 150, 180, 184, 220, 223, 230, 231, 233,
    237, 306, 350, 354, 356, 368, 381, 387, 427, 429, 448, 455, 457, 473, 509, 510,
    511, 553, 556, 567, 582, 595, 614, 615, 618, 619, 627, 631, 632, 636, 640, 671,
    692, 698, 701, 705, 719, 742, 751, 754, 756, 777, 790, 792, 795, 797, 831, 892,
    911, 913, 917, 929, 932, 934, 936, 945, 946, 953, 954, 958, 967, 985, 993, 1004,
    1010, 1016, 1029, 1045, 1057, 1059, 1066, 1085, 1092, 1104, 1120, 1122, 1124, 1139, 1141, 1145,
    1153, 1163, 1165, 1180, 1181, 1189, 1210, 1220, 1245, 1248, 1269, 1272, 1276, 1278, 1284, 1306,
)

GSM8K_BASE_PROMPT_TEMPLATE: str = (
    "Solve the following problem step by step. The last line of your response should be "
    "the answer to the problem in form Answer: $Answer (without quotes) where $Answer is "
    "the answer to the problem.\n\nQuestion: {question}\nAnswer:"
)

GSM8K_TULU_USER_TEMPLATE: str = (
    "Solve the following problem step by step. The last line of your response should be "
    "the answer to the problem in form Answer: $Answer (without quotes) where $Answer is "
    "the answer to the problem.\n\n{question}"
)

GSM8K_PROMPT_TEMPLATE: str = GSM8K_BASE_PROMPT_TEMPLATE


@dataclass(frozen=True)
class CheckpointSpec:
    family: str
    stage: str
    repo_id: str
    revision: str
    pinned_sha: str
    native_dtype: Literal["bfloat16", "float32"]


@dataclass(frozen=True)
class FamilyTransitionSpec:
    key: str
    family: str
    model_type: Literal["qwen2", "llama"]
    n_layers: int
    probe_layers: Tuple[int, ...]
    eos_token_ids: Tuple[int, ...]
    bos_policy: Literal["none_or_tokenizer", "tokenizer_bos"]
    prompt_format: Literal["base_math_qa", "tulu3_chat"]
    anchor: CheckpointSpec
    target: CheckpointSpec
    native_dtype_pair: str  # e.g. "BF16->BF16" or "BF16->F32"
    transition_kind: str
    is_pure_sft: bool
    has_same_anchor_sft: bool
    has_same_anchor_mixed_comparator: bool
    norm_matched_comparator_included: bool
    comparator_scope: str
    model_d_reference_key: Optional[str] = None
    norm_match_targets: Tuple[str, ...] = ()
    default_enabled: bool = True

    @property
    def anchor_native_dtype(self) -> Literal["bfloat16", "float32"]:
        return self.anchor.native_dtype

    @property
    def target_native_dtype(self) -> Literal["bfloat16", "float32"]:
        return self.target.native_dtype

    @property
    def is_bf16_to_f32(self) -> bool:
        return self.anchor.native_dtype == "bfloat16" and self.target.native_dtype == "float32"

    @property
    def is_bf16_to_bf16(self) -> bool:
        return self.anchor.native_dtype == "bfloat16" and self.target.native_dtype == "bfloat16"

    def scoping_metadata(self) -> Dict[str, Any]:
        return {
            "transition_key": self.key,
            "family": self.family,
            "model_type": self.model_type,
            "transition_kind": self.transition_kind,
            "has_same_anchor_sft": bool(self.has_same_anchor_sft),
            "has_same_anchor_mixed_comparator": bool(self.has_same_anchor_mixed_comparator),
            "is_pure_sft": bool(self.is_pure_sft),
            "native_dtype_pair": self.native_dtype_pair,
            "anchor_native_dtype": self.anchor_native_dtype,
            "target_native_dtype": self.target_native_dtype,
            "norm_matched_comparator_included": bool(self.norm_matched_comparator_included),
            "comparator_scope": self.comparator_scope,
            "probe_layers": list(self.probe_layers),
            "eos_token_ids": list(self.eos_token_ids),
            "bos_policy": self.bos_policy,
            "prompt_format": self.prompt_format,
            "anchor_repo": self.anchor.repo_id,
            "anchor_sha": self.anchor.pinned_sha,
            "target_repo": self.target.repo_id,
            "target_sha": self.target.pinned_sha,
        }


# Pinned Checkpoints (exact verified 40-char commit SHAs)
_QWEN25_BASE = CheckpointSpec(
    family="qwen25_7b",
    stage="base",
    repo_id="Qwen/Qwen2.5-7B",
    revision="main",
    pinned_sha="d149729398750b98c0af14eb82c78cfe92750796",
    native_dtype="bfloat16",
)
_QWEN25_ORZ = CheckpointSpec(
    family="qwen25_7b",
    stage="orz",
    repo_id="Open-Reasoner-Zero/Open-Reasoner-Zero-7B",
    revision="main",
    pinned_sha="0e38a598946c6fa65ec48f99b2b6a8a5107c7ee1",
    native_dtype="bfloat16",
)
_QWEN25_SIMPLERL = CheckpointSpec(
    family="qwen25_7b",
    stage="simplerl",
    repo_id="hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo",
    revision="main",
    pinned_sha="d630142f26acc8adf8051298cba8023232169d56",
    native_dtype="float32",
)
_QWEN25_INSTRUCT = CheckpointSpec(
    family="qwen25_7b",
    stage="instruct",
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    revision="main",
    pinned_sha="a09a35458c702b33eeacc393d103063234e8bc28",
    native_dtype="bfloat16",
)

_TULU3_SFT = CheckpointSpec(
    family="llama31_tulu3_8b",
    stage="sft",
    repo_id="allenai/Llama-3.1-Tulu-3-8B-SFT",
    revision="main",
    pinned_sha="f2a0b46b0cfda21003c6141b1ff837b7e165524d",
    native_dtype="bfloat16",
)
_TULU3_DPO = CheckpointSpec(
    family="llama31_tulu3_8b",
    stage="dpo",
    repo_id="allenai/Llama-3.1-Tulu-3-8B-DPO",
    revision="main",
    pinned_sha="a7beb67e33ffd01cc87ac3b46cadc1000985b8db",
    native_dtype="bfloat16",
)
_TULU3_RLVR = CheckpointSpec(
    family="llama31_tulu3_8b",
    stage="rlvr",
    repo_id="allenai/Llama-3.1-Tulu-3-8B",
    revision="main",
    pinned_sha="666943798adbde0b1aff34626007e26986a3c107",
    native_dtype="bfloat16",
)


FAMILY_TRANSITION_REGISTRY: Dict[str, Tuple[FamilyTransitionSpec, ...]] = {
    "qwen25_7b": (
        FamilyTransitionSpec(
            key="qwen25_base_to_orz",
            family="qwen25_7b",
            model_type="qwen2",
            n_layers=28,
            probe_layers=(3, 10, 17, 24),
            eos_token_ids=(151643, 151645),
            bos_policy="none_or_tokenizer",
            prompt_format="base_math_qa",
            anchor=_QWEN25_BASE,
            target=_QWEN25_ORZ,
            native_dtype_pair="BF16->BF16",
            transition_kind="rl_zero_ppo",
            is_pure_sft=False,
            has_same_anchor_sft=False,
            has_same_anchor_mixed_comparator=True,
            norm_matched_comparator_included=True,
            comparator_scope="same_anchor_mixed_posttraining_comparator_not_pure_sft",
            model_d_reference_key="qwen25_base_to_instruct",
            default_enabled=True,
        ),
        FamilyTransitionSpec(
            key="qwen25_base_to_simplerl",
            family="qwen25_7b",
            model_type="qwen2",
            n_layers=28,
            probe_layers=(3, 10, 17, 24),
            eos_token_ids=(151643, 151645),
            bos_policy="none_or_tokenizer",
            prompt_format="base_math_qa",
            anchor=_QWEN25_BASE,
            target=_QWEN25_SIMPLERL,
            native_dtype_pair="BF16->F32",
            transition_kind="rl_zero_grpo",
            is_pure_sft=False,
            has_same_anchor_sft=False,
            has_same_anchor_mixed_comparator=True,
            norm_matched_comparator_included=True,
            comparator_scope="same_anchor_mixed_posttraining_comparator_not_pure_sft",
            model_d_reference_key="qwen25_base_to_instruct",
            default_enabled=True,
        ),
        FamilyTransitionSpec(
            key="qwen25_base_to_instruct",
            family="qwen25_7b",
            model_type="qwen2",
            n_layers=28,
            probe_layers=(3, 10, 17, 24),
            eos_token_ids=(151643, 151645),
            bos_policy="none_or_tokenizer",
            prompt_format="base_math_qa",
            anchor=_QWEN25_BASE,
            target=_QWEN25_INSTRUCT,
            native_dtype_pair="BF16->BF16",
            transition_kind="mixed_posttraining_comparator",
            is_pure_sft=False,
            has_same_anchor_sft=False,
            has_same_anchor_mixed_comparator=True,
            norm_matched_comparator_included=True,
            comparator_scope="mixed_posttraining_comparator_with_norm_scaled_controls",
            model_d_reference_key="qwen25_base_to_instruct",
            norm_match_targets=("qwen25_base_to_orz", "qwen25_base_to_simplerl"),
            default_enabled=True,
        ),
    ),
    "llama31_tulu3_8b": (
        FamilyTransitionSpec(
            key="tulu3_dpo_to_rlvr",
            family="llama31_tulu3_8b",
            model_type="llama",
            n_layers=32,
            probe_layers=(4, 12, 20, 28),
            eos_token_ids=(128001, 128009),
            bos_policy="tokenizer_bos",
            prompt_format="tulu3_chat",
            anchor=_TULU3_DPO,
            target=_TULU3_RLVR,
            native_dtype_pair="BF16->BF16",
            transition_kind="dpo_to_rlvr",
            is_pure_sft=False,
            has_same_anchor_sft=False,
            has_same_anchor_mixed_comparator=False,
            norm_matched_comparator_included=False,
            comparator_scope="dpo_to_rlvr_replicates_olmo2_no_same_anchor_sft",
            model_d_reference_key=None,
            default_enabled=True,
        ),
        FamilyTransitionSpec(
            key="tulu3_sft_to_dpo",
            family="llama31_tulu3_8b",
            model_type="llama",
            n_layers=32,
            probe_layers=(4, 12, 20, 28),
            eos_token_ids=(128001, 128009),
            bos_policy="tokenizer_bos",
            prompt_format="tulu3_chat",
            anchor=_TULU3_SFT,
            target=_TULU3_DPO,
            native_dtype_pair="BF16->BF16",
            transition_kind="sft_to_dpo",
            is_pure_sft=False,
            has_same_anchor_sft=False,
            has_same_anchor_mixed_comparator=False,
            norm_matched_comparator_included=False,
            comparator_scope="optional_sft_to_dpo_context_distinct_anchor",
            model_d_reference_key=None,
            default_enabled=False,
        ),
    ),
}


def get_active_transitions_for_family(
    family: str,
    include_tulu_sft_dpo: bool = False,
) -> Tuple[FamilyTransitionSpec, ...]:
    if family not in FAMILY_TRANSITION_REGISTRY:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(FAMILY_TRANSITION_REGISTRY)}")
    specs = FAMILY_TRANSITION_REGISTRY[family]
    return tuple(
        s for s in specs if s.default_enabled or (include_tulu_sft_dpo and s.key == "tulu3_sft_to_dpo")
    )


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V7-ExpA-CrossFam] {msg}", flush=True)


def _empty_cuda_cache(device: Optional[torch.device]) -> None:
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def compute_tokenizer_sha256(tokenizer: Any) -> str:
    """Compute a deterministic hash of tokenizer identity, vocab length, special tokens & chat template."""
    try:
        tok_len = int(len(tokenizer))
    except Exception:
        tok_len = None
    added_vocab = None
    if hasattr(tokenizer, "get_added_vocab"):
        try:
            added_vocab = sorted((str(k), int(v)) for k, v in tokenizer.get_added_vocab().items())
        except Exception:
            added_vocab = None
    payload = {
        "class": type(tokenizer).__name__,
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "len": tok_len,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "add_bos_token": bool(getattr(tokenizer, "add_bos_token", False)),
        "chat_template": getattr(tokenizer, "chat_template", None),
        "added_vocab": added_vocab,
    }
    return sha256_json_obj(payload)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and convert numpy/Path objects."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# 2. Hard Porting Validators (EOS, BOS, Probe Layers, Adapter Pre-MLP Norm)
# ---------------------------------------------------------------------------

def resolve_family_eos_token_ids(
    tokenizer: Any,
    spec: FamilyTransitionSpec,
    model_vocab_size: Optional[int] = None,
) -> List[int]:
    """Resolve EOS token IDs strictly for `spec` — NEVER unioning OLMo EOS IDs!

    Bounds candidate EOS IDs against `max(len(tokenizer), vocab_size, model_vocab_size)`
    so added special tokens (e.g. Qwen `151643/151645 >= base vocab 151643` and Llama-3
    `128001/128009 >= base vocab 128000`) are NEVER dropped. Hard-asserts that OLMo EOS
    IDs `(100257, 100265)` are NOT present in the resolved EOS list for `qwen2` or `llama`.
    """
    bounds: List[int] = []
    try:
        tok_len = int(len(tokenizer))
        if tok_len > 0:
            bounds.append(tok_len)
    except Exception:
        pass
    tok_vocab = getattr(tokenizer, "vocab_size", None)
    if tok_vocab is not None and int(tok_vocab) > 0:
        bounds.append(int(tok_vocab))
    if model_vocab_size is not None and int(model_vocab_size) > 0:
        bounds.append(int(model_vocab_size))
    upper_vocab: Optional[int] = max(bounds) if bounds else None

    cands: List[int] = [int(x) for x in spec.eos_token_ids]
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        if isinstance(tok_eos, (list, tuple)):
            cands.extend(int(x) for x in tok_eos)
        else:
            cands.append(int(tok_eos))

    if upper_vocab is not None and upper_vocab > 0:
        eos_ids = sorted({int(x) for x in cands if 0 <= int(x) < upper_vocab})
    else:
        eos_ids = sorted({int(x) for x in cands if int(x) >= 0})

    if not eos_ids:
        raise ValueError(
            f"Resolved empty EOS token ID list for family={spec.family!r} "
            f"(spec.eos_token_ids={spec.eos_token_ids}, tokenizer.eos_token_id={tok_eos!r}, "
            f"upper_vocab={upper_vocab}, tokenizer.vocab_size={tok_vocab})"
        )

    if model_vocab_size is not None and int(model_vocab_size) > 0:
        oob = [x for x in eos_ids if not (0 <= x < int(model_vocab_size))]
        if oob:
            raise ValueError(
                f"Resolved EOS token IDs {oob} exceed model_vocab_size={int(model_vocab_size)} "
                f"for family={spec.family!r}"
            )

    if spec.model_type in ("qwen2", "llama"):
        leaked = [x for x in FORBIDDEN_OLMO_EOS_IDS if x in eos_ids]
        if leaked:
            raise AssertionError(
                f"Gate 0 EOS violation: OLMo EOS IDs {leaked} leaked into {spec.family} ({spec.model_type}) "
                f"resolved EOS set {eos_ids}!"
            )

    return eos_ids


def format_anchor_math_prompt(
    question: str,
    tokenizer: Any,
    spec: FamilyTransitionSpec,
) -> str:
    """Format a raw GSM8K question using the anchor's native prompt template.

    - `tulu3_chat` (`Llama-3.1-Tulu-3-8B-DPO/SFT`): applies `tokenizer.apply_chat_template`
      (with verified `<|user|>\\n{problem}\\n<|assistant|>\\n` fallback when a mock tokenizer
      lacks `chat_template`) and asserts `<|user|>` and `<|assistant|>` markers are present.
    - `base_math_qa` (`Qwen/Qwen2.5-7B` Base): clean base math Q/A prompt.
    """
    q_clean = str(question).strip()
    if spec.prompt_format == "tulu3_chat":
        problem = GSM8K_TULU_USER_TEMPLATE.format(question=q_clean)
        if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
            formatted = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": problem}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            formatted = f"<|user|>\n{problem}\n<|assistant|>\n"
        if ("<|user|>" not in formatted) or ("<|assistant|>" not in formatted):
            raise AssertionError(
                f"Tulu-3 chat prompt missing required '<|user|>' / '<|assistant|>' markers: {formatted!r}"
            )
        return formatted
    if spec.prompt_format == "base_math_qa":
        return GSM8K_BASE_PROMPT_TEMPLATE.format(question=q_clean)
    raise ValueError(f"Unsupported prompt_format={spec.prompt_format!r} for {spec.key}")


def trim_generated_completion(
    comp: Sequence[int],
    eos_ids: Sequence[int],
    pad_id: int,
) -> List[int]:
    """Trim generated completion stopping at EOS or PAD.

    CRITICAL: checks `tok in eos_set` BEFORE `tok == pad_id` because on Qwen2.5-7B
    `pad_token_id == eos_token_id == 151643` (`<|endoftext|>`)! Checking EOS first
    preserves `151643` identically to `151645` (`<|im_end|>`).
    """
    eos_set = {int(x) for x in eos_ids}
    p_id = int(pad_id)
    trimmed: List[int] = []
    for tok_raw in comp:
        tok = int(tok_raw)
        if tok in eos_set:
            trimmed.append(tok)
            break
        if tok == p_id:
            break
        trimmed.append(tok)
    if not trimmed:
        trimmed = [int(eos_ids[0])]
    return trimmed


def encode_prompt_with_bos_policy(
    tokenizer: Any,
    prompt_text: str,
    bos_policy: Literal["none_or_tokenizer", "tokenizer_bos"],
) -> List[int]:
    """Deterministically encode prompt honoring the family's BOS policy."""
    ids = [int(t) for t in tokenizer.encode(prompt_text, add_special_tokens=False)]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_policy == "tokenizer_bos":
        if bos_id is not None:
            b_int = int(bos_id)
            if not ids or ids[0] != b_int:
                ids = [b_int] + ids
    elif bos_policy == "none_or_tokenizer":
        if bool(getattr(tokenizer, "add_bos_token", False)) and bos_id is not None:
            b_int = int(bos_id)
            if not ids or ids[0] != b_int:
                ids = [b_int] + ids
    else:
        raise ValueError(f"Unsupported bos_policy={bos_policy!r}")
    if not ids:
        raise ValueError(f"Prompt encoded to empty token sequence under bos_policy={bos_policy!r}")
    return ids


def validate_family_model_and_probe_layers(
    model: nn.Module,
    adapter: MLPAdapter,
    spec: FamilyTransitionSpec,
    probe_layers_override: Optional[Sequence[int]] = None,
    allow_tiny_layer_count: bool = False,
) -> List[int]:
    """Hard-validate model_type, layer count, Pre-LN `_pre_mlp_norm`, and probe layer bounds."""
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Model is missing `.config`")
    num_hidden_layers = int(getattr(config, "num_hidden_layers", adapter.n_layers))
    if adapter.n_layers != num_hidden_layers:
        raise ValueError(
            f"Adapter layer count ({adapter.n_layers}) != config.num_hidden_layers ({num_hidden_layers})"
        )
    if adapter.model_family != spec.model_type:
        raise ValueError(
            f"Model family mismatch: adapter detected {adapter.model_family!r}, spec requires {spec.model_type!r}"
        )
    if (not allow_tiny_layer_count) and (num_hidden_layers != spec.n_layers):
        raise ValueError(
            f"Layer count mismatch for {spec.family}: model has {num_hidden_layers}, spec expects {spec.n_layers}"
        )

    # Verify Pre-LN _pre_mlp_norm is cleanly resolved for every layer on Qwen2 & Llama
    if spec.model_type in ("qwen2", "llama"):
        for l_idx in range(num_hidden_layers):
            pn = adapter._pre_mlp_norm(l_idx)
            if pn is None:
                raise AssertionError(
                    f"Gate 0 _pre_mlp_norm violation: adapter._pre_mlp_norm({l_idx}) returned None "
                    f"on Pre-LN {spec.model_type}!"
                )

    probe_layers = (
        [int(l) for l in probe_layers_override]
        if probe_layers_override is not None
        else [int(l) for l in spec.probe_layers]
    )
    if not probe_layers:
        raise ValueError("probe_layers must be non-empty")
    out_of_range = [l for l in probe_layers if l < 0 or l >= num_hidden_layers]
    if out_of_range:
        raise ValueError(
            f"Out-of-range probe_layers {out_of_range} for {spec.family} "
            f"(num_hidden_layers={num_hidden_layers}, valid=[0, {num_hidden_layers - 1}])"
        )
    if len(set(probe_layers)) != len(probe_layers):
        raise ValueError(f"Duplicate entries in probe_layers: {probe_layers}")
    if (probe_layers_override is None) and (tuple(probe_layers) != tuple(spec.probe_layers)):
        raise ValueError(f"probe_layers {probe_layers} != spec.probe_layers {list(spec.probe_layers)}")
    return probe_layers


# ---------------------------------------------------------------------------
# 3. Pure-NumPy / Pure-Python Statistics (ZERO scipy Dependency!)
# ---------------------------------------------------------------------------

def rankdata_avg_fp64(x: np.ndarray) -> np.ndarray:
    """Exact 1-based tie-averaged mid-ranks in FP64."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    a = a + 0.0
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    obs = np.empty(n, dtype=np.bool_)
    obs[0] = True
    if n > 1:
        obs[1:] = sa[1:] != sa[:-1]
    starts = np.nonzero(obs)[0]
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks_sorted = np.repeat(avg_ranks, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _two_sided_t_pvalue(t_abs: float, df: int) -> float:
    """Pure-Python exact two-sided Student-t p-value (zero scipy dependency)."""
    if df <= 0 or not math.isfinite(t_abs):
        return 1.0
    if t_abs == 0.0:
        return 1.0
    if df >= 500:
        z = t_abs * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (t_abs * t_abs) / (2.0 * df))
        return float(math.erfc(z / math.sqrt(2.0)))
    x = float(df) / (float(df) + t_abs * t_abs)
    return float(max(0.0, min(1.0, _betainc_reg(0.5 * float(df), 0.5, x))))


def spearman_fp64(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Exact tie-averaged Spearman rank correlation strictly in FP64 (zero scipy)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Length mismatch: {xa.size} vs {ya.size}")
    valid = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[valid], ya[valid]
    n = int(xa.size)
    if n < 2 or np.max(xa) == np.min(xa) or np.max(ya) == np.min(ya):
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    rx = rankdata_avg_fp64(xa)
    ry = rankdata_avg_fp64(ya)
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    vx = float(np.dot(dx, dx))
    vy = float(np.dot(dy, dy))
    if vx <= 0.0 or vy <= 0.0:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    rho = max(-1.0, min(1.0, float(np.dot(dx, dy) / math.sqrt(vx * vy))))
    if n <= 2:
        pval = 1.0
    elif abs(rho) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(rho) * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-30))
        pval = _two_sided_t_pvalue(t_stat, df=n - 2)
    return {"rho": float(rho), "pval": float(pval), "n_valid": n}


def partial_spearman_ols_fp64(
    x: Sequence[float],
    y: Sequence[float],
    controls: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Exact partial Spearman `rho(x, y | Z)` via OLS rank residualization in FP64."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Length mismatch: {xa.size} vs {ya.size}")
    z_cols = [np.asarray(c, dtype=np.float64).reshape(-1) for c in controls]
    for zc in z_cols:
        if zc.size != xa.size:
            raise ValueError(f"Control length mismatch: {zc.size} vs {xa.size}")
    valid = np.isfinite(xa) & np.isfinite(ya)
    for zc in z_cols:
        valid &= np.isfinite(zc)
    xa, ya = xa[valid], ya[valid]
    z_cols = [zc[valid] for zc in z_cols]
    n = int(xa.size)
    p_ctrl = len(z_cols)
    if n < p_ctrl + 3:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n, "n_controls": p_ctrl}
    if p_ctrl == 0:
        out = spearman_fp64(xa, ya)
        out["n_controls"] = 0
        return out
    rx = rankdata_avg_fp64(xa)
    ry = rankdata_avg_fp64(ya)
    design = np.column_stack([np.ones(n, dtype=np.float64)] + [rankdata_avg_fp64(zc) for zc in z_cols])
    for j in range(1, design.shape[1]):
        col = design[:, j] - np.mean(design[:, j])
        sd = float(np.std(col))
        design[:, j] = col / sd if sd > 1e-15 else 0.0
    beta_x, _, rank_z, _ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ beta_x
    ey = ry - design @ beta_y
    vx = float(np.dot(ex, ex))
    vy = float(np.dot(ey, ey))
    if vx <= 1e-24 or vy <= 1e-24:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n, "n_controls": p_ctrl}
    rho = max(-1.0, min(1.0, float(np.dot(ex, ey) / math.sqrt(vx * vy))))
    df = max(1, n - int(rank_z) - 1)
    if abs(rho) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(rho) * math.sqrt(float(df) / max(1.0 - rho * rho, 1e-30))
        pval = _two_sided_t_pvalue(t_stat, df=df)
    return {"rho": float(rho), "pval": float(pval), "n_valid": n, "n_controls": p_ctrl}


def spearman_brown(r_half: Optional[float]) -> Optional[float]:
    """Spearman-Brown prophecy reliability `r_SB = 2 * r_half / (1 + r_half)`."""
    if r_half is None or not math.isfinite(float(r_half)):
        return None
    r = float(r_half)
    if 1.0 + r <= 1e-12:
        return None
    return float((2.0 * r) / (1.0 + r))


def split_half_spearman_brown_reliability(
    half_a_by_layer: Mapping[int, np.ndarray],
    half_b_by_layer: Mapping[int, np.ndarray],
    r_sb_threshold: float = DEFAULT_R_SB_THRESHOLD,
) -> Dict[str, Any]:
    """Estimator-specific dual split-half Spearman-Brown reliability gate.

    Computes BOTH `SB_of_mean_layer_r_half` and `mean_of_layer_r_SB`.
    Stamps `reliability_status = "valid"` iff `SB_of_mean_layer_r_half >= r_sb_threshold`,
    otherwise stamps `reliability_status = "inconclusive_low_r_sb"`.
    """
    layers = sorted(set(int(l) for l in half_a_by_layer.keys()) & set(int(l) for l in half_b_by_layer.keys()))
    if not layers:
        raise ValueError("No overlapping layers between half_A and half_B")
    r_halfs: List[float] = []
    r_sbs: List[float] = []
    by_layer: Dict[str, Any] = {}
    for l in layers:
        rh = float(spearman_fp64(half_a_by_layer[l], half_b_by_layer[l])["rho"])
        rsb = spearman_brown(rh)
        r_halfs.append(rh)
        if rsb is not None:
            r_sbs.append(float(rsb))
        by_layer[f"L{l}"] = {"r_half": rh, "r_SB": rsb}
    mean_rh = float(np.mean(r_halfs))
    sb_of_mean = spearman_brown(mean_rh)
    mean_of_sb = float(np.mean(r_sbs)) if r_sbs else None
    passed = (
        sb_of_mean is not None
        and math.isfinite(sb_of_mean)
        and (sb_of_mean >= float(r_sb_threshold))
    )
    return {
        "mean_layer_r_half": mean_rh,
        "SB_of_mean_layer_r_half": sb_of_mean,
        "mean_of_layer_r_SB": mean_of_sb,
        "r_sb_threshold": float(r_sb_threshold),
        "validity_gate_passed": bool(passed),
        "reliability_status": "valid" if passed else "inconclusive_low_r_sb",
        "by_layer": by_layer,
    }


def summarize_k_draws(values: Sequence[Optional[float]], include_draws: bool = True) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        out: Dict[str, Any] = {"k": 0, "mean": None, "sd": None, "min": None, "max": None}
        if include_draws:
            out["draws"] = []
        return out
    arr = np.asarray(clean, dtype=np.float64)
    out = {
        "k": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if include_draws:
        out["draws"] = [float(x) for x in arr]
    return out


def joint_bootstrap_ratio(
    num_per_problem: Sequence[float],
    den_per_seed_problem: np.ndarray,
    weights: Optional[Sequence[float]] = None,
    n_boot: int = 4000,
    seed: int = 42,
    eps: float = 1e-30,
) -> Dict[str, Any]:
    """Joint problem x null-draw bootstrap uncertainty for `R = mean(num) / mean(den)`."""
    num = np.asarray(num_per_problem, dtype=np.float64).reshape(-1)
    den = np.asarray(den_per_seed_problem, dtype=np.float64)
    if den.ndim == 1:
        den = den[None, :]
    if den.ndim != 2 or den.shape[1] != num.size or num.size == 0:
        raise ValueError(f"Incompatible shapes: num={num.shape}, den={den.shape}")
    k_seeds, n_prob = den.shape
    w = np.ones(n_prob, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    w_sum = float(np.sum(w))
    num_pt = float(np.dot(w, num) / w_sum)
    den_per_seed_pt = (den @ w) / w_sum
    den_pt = float(np.mean(den_per_seed_pt))
    point = float(num_pt / max(den_pt, eps)) if den_pt > eps else None

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx_p = rng.integers(0, n_prob, size=n_prob)
        idx_k = rng.integers(0, k_seeds, size=k_seeds) if k_seeds > 1 else np.zeros(1, dtype=np.int64)
        wb = w[idx_p]
        ws = float(np.sum(wb))
        nb = float(np.dot(wb, num[idx_p]) / ws)
        db = float(np.mean((den[idx_k][:, idx_p] @ wb) / ws))
        boot[b] = nb / max(db, eps)

    return {
        "point": point,
        "num_mean": num_pt,
        "den_mean": den_pt,
        "den_seed_sd": float(np.std(den_per_seed_pt, ddof=1)) if k_seeds > 1 else 0.0,
        "n_problems": int(n_prob),
        "k_seeds": int(k_seeds),
        "boot_se": float(np.std(boot, ddof=1)),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
    }


def joint_bootstrap_ratio_of_ratios(
    num_a: Sequence[float],
    den_a: np.ndarray,
    num_b: Sequence[float],
    den_b: np.ndarray,
    weights_a: Optional[Sequence[float]] = None,
    weights_b: Optional[Sequence[float]] = None,
    n_boot: int = 4000,
    seed: int = 42,
    eps: float = 1e-30,
    paired_null_seeds: bool = True,
) -> Dict[str, Any]:
    """Paired-problem x null-seed bootstrap for `(num_a/den_a) / (num_b/den_b)`."""
    na = np.asarray(num_a, dtype=np.float64).reshape(-1)
    nb = np.asarray(num_b, dtype=np.float64).reshape(-1)
    da = np.asarray(den_a, dtype=np.float64)
    db = np.asarray(den_b, dtype=np.float64)
    if da.ndim == 1:
        da = da[None, :]
    if db.ndim == 1:
        db = db[None, :]
    if na.size != nb.size or da.shape[1] != na.size or db.shape[1] != nb.size or na.size == 0:
        raise ValueError("Shape mismatch in joint_bootstrap_ratio_of_ratios")
    n_prob = na.size
    ka, kb = da.shape[0], db.shape[0]
    if paired_null_seeds and ka != kb:
        raise ValueError(f"paired_null_seeds=True requires equal K, got ka={ka}, kb={kb}")
    wa = np.ones(n_prob, dtype=np.float64) if weights_a is None else np.asarray(weights_a, dtype=np.float64).reshape(-1)
    wb = np.ones(n_prob, dtype=np.float64) if weights_b is None else np.asarray(weights_b, dtype=np.float64).reshape(-1)

    ra_pt = float((np.dot(wa, na) / np.sum(wa)) / max(float(np.mean((da @ wa) / np.sum(wa))), eps))
    rb_pt = float((np.dot(wb, nb) / np.sum(wb)) / max(float(np.mean((db @ wb) / np.sum(wb))), eps))
    point = float(ra_pt / max(rb_pt, eps))

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx_p = rng.integers(0, n_prob, size=n_prob)
        if paired_null_seeds:
            idx_k = rng.integers(0, ka, size=ka) if ka > 1 else np.zeros(1, dtype=np.int64)
            idx_ka = idx_kb = idx_k
        else:
            idx_ka = rng.integers(0, ka, size=ka) if ka > 1 else np.zeros(1, dtype=np.int64)
            idx_kb = rng.integers(0, kb, size=kb) if kb > 1 else np.zeros(1, dtype=np.int64)
        wa_b, wb_b = wa[idx_p], wb[idx_p]
        ra_b = float((np.dot(wa_b, na[idx_p]) / np.sum(wa_b)) / max(float(np.mean((da[idx_ka][:, idx_p] @ wa_b) / np.sum(wa_b))), eps))
        rb_b = float((np.dot(wb_b, nb[idx_p]) / np.sum(wb_b)) / max(float(np.mean((db[idx_kb][:, idx_p] @ wb_b) / np.sum(wb_b))), eps))
        boot[b] = ra_b / max(rb_b, eps)

    return {
        "point": point,
        "ratio_a": ra_pt,
        "ratio_b": rb_pt,
        "n_problems": int(n_prob),
        "k_seeds_a": int(ka),
        "k_seeds_b": int(kb),
        "paired_null_seeds": bool(paired_null_seeds),
        "boot_se": float(np.std(boot, ddof=1)),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
    }


# ---------------------------------------------------------------------------
# 4. Fresh Disjoint GSM8K Selection & Frozen Single Scoring Support
# ---------------------------------------------------------------------------

def clean_gsm8k_gold_text(gold_text: str) -> str:
    """Strip GSM8K `<<...>>` calculator tags and normalize `#### <ans>` -> `\nAnswer: <ans>`."""
    s = re.sub(r"<<[^>]*>>", "", str(gold_text))
    s = re.sub(r"\n?\s*####\s*([^\n]+)\s*$", lambda m: f"\nAnswer: {m.group(1).strip()}", s)
    return s.strip()


def select_fresh_disjoint_gsm8k_indices(
    total_size: int = DEFAULT_GSM8K_TEST_SIZE,
    n_select: int = DEFAULT_N_PROBLEMS,
    seed: int = DEFAULT_FRESH_GSM8K_SEED,
    excluded_indices: Sequence[int] = V6_GSM8K_128_INDICES,
) -> List[int]:
    """Deterministically pick `n_select` fresh GSM8K test indices strictly disjoint from V6."""
    excl = set(int(i) for i in excluded_indices) | set(V6_GSM8K_64_INDICES)
    avail = [i for i in range(int(total_size)) if i not in excl]
    if len(avail) < int(n_select):
        raise ValueError(f"Only {len(avail)} eligible GSM8K indices remain after exclusions, need {n_select}")
    rng = np.random.default_rng(int(seed))
    chosen = sorted(int(x) for x in rng.choice(avail, size=int(n_select), replace=False))
    # Hard assertions verifying strict disjointness
    assert len(chosen) == int(n_select)
    assert set(chosen).isdisjoint(V6_GSM8K_64_INDICES), "Selected indices overlap V6 n=64 set!"
    assert set(chosen).isdisjoint(excl), "Selected indices overlap excluded V6 set!"
    return chosen


@dataclass(frozen=True)
class FrozenCorpusSequence:
    """Single frozen evaluation sequence sharing ONE immutable scoring support across sibling arms."""
    problem_id: str
    token_ids: Tuple[int, ...]  # exact length == prompt_len + scored_len
    prompt_len: int             # p_i >= 1; predictors [p_i - 1 .. p_i + scored_len - 2]
    scored_len: int             # L_i >= 1; targets [p_i .. p_i + scored_len - 1]


def build_frozen_anchor_corpora(
    problem_ids: Sequence[str],
    prompt_ids_list: Sequence[Sequence[int]],
    anchor_gen_ids_list: Sequence[Sequence[int]],
    gold_ids_list: Sequence[Sequence[int]],
    wikitext_stream: Sequence[int],
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    min_scored_len: int = DEFAULT_MIN_SCORED_LEN,
    wikitext_problem_stride: int = DEFAULT_WIKITEXT_STRIDE,
    wikitext_fisher_n_seqs: int = 128,
    wikitext_fisher_prompt_len: int = 32,
    wikitext_fisher_scored_len: int = 96,
    bos_token_id: Optional[int] = None,
) -> Tuple[Dict[str, List[FrozenCorpusSequence]], Dict[str, Any]]:
    """Build ONE frozen scoring support per anchor (independent of all target arms!).

    Crucial Gate 0 & Gate 1 guarantees:
      - `L_i_frozen = min(len(anchor_gen_i), len(gold_i), max(1, max_seq_len - p_i))`
        NEVER depends on target-arm rollouts and enforces `L_i_frozen >= min_scored_len`
        (default `4`, preventing 1-token immediate-EOS problems!).
      - Under `bos_token_id is not None` (e.g. Llama-3.1 `bos_policy="tokenizer_bos"`),
        prepends `bos_token_id` at position 0 of EVERY `wikitext_matched` AND
        `wikitext_fisher_m1024` sequence while keeping exact `prompt_len == p_i` and
        `scored_len == l_i`, eliminating position-0 attention-sink asymmetry!
      - Every transition sharing this anchor is evaluated on bit-identical token prefixes:
          * `math_anchor_gen` (primary anchor-generated math CoT corpus)
          * `math_human_gold` (cleaned gold math solutions)
          * `wikitext_matched` (length-matched unpadded WikiText-103 for JVP curvature contrast)
          * `wikitext_fisher_m1024` (dedicated 128-window unpadded WikiText-103 for M=1,024
            stratified tokens, 512/512 split-half diagonal Fisher reliability!)
    """
    n = len(problem_ids)
    if not (len(prompt_ids_list) == len(anchor_gen_ids_list) == len(gold_ids_list) == n):
        raise ValueError("Mismatched problem counts across prompt/anchor_gen/gold")
    wt_len = len(wikitext_stream)
    min_sl = max(1, int(min_scored_len))
    bos_int: Optional[int] = int(bos_token_id) if bos_token_id is not None else None

    math_anchor: List[FrozenCorpusSequence] = []
    math_gold: List[FrozenCorpusSequence] = []
    wiki_matched: List[FrozenCorpusSequence] = []
    l_list: List[int] = []
    p_list: List[int] = []

    for i in range(n):
        pid = str(problem_ids[i])
        p_ids = [int(t) for t in prompt_ids_list[i]]
        a_ids = [int(t) for t in anchor_gen_ids_list[i]]
        g_ids = [int(t) for t in gold_ids_list[i]]
        p_i = len(p_ids)
        if p_i < 1:
            raise ValueError(f"Empty prompt on {pid}")
        if bos_int is not None and p_ids[0] != bos_int:
            raise ValueError(
                f"BOS symmetry violation on {pid}: expected math prompt[0]=={bos_int}, got {p_ids[0]}"
            )
        room = int(max_seq_len) - p_i
        l_i = min(len(a_ids), len(g_ids), room)
        if l_i < min_sl:
            raise ValueError(
                f"Frozen scoring length {l_i} < min_scored_len={min_sl} on {pid} "
                f"(anchor_gen={len(a_ids)}, gold={len(g_ids)}, room={room})"
            )
        need_wt = p_i + l_i
        if need_wt > int(wikitext_problem_stride):
            raise ValueError(f"Need {need_wt} WikiText tokens > stride {wikitext_problem_stride}")
        wt_start = i * int(wikitext_problem_stride)
        wt_body_len = (need_wt - 1) if bos_int is not None else need_wt
        if wt_start + wt_body_len > wt_len:
            raise RuntimeError(
                f"WikiText stream exhausted at matched problem {i}: need {wt_start + wt_body_len}, have {wt_len}"
            )
        if bos_int is not None:
            wt_slice = (bos_int,) + tuple(int(t) for t in wikitext_stream[wt_start : wt_start + wt_body_len])
        else:
            wt_slice = tuple(int(t) for t in wikitext_stream[wt_start : wt_start + wt_body_len])
        assert len(wt_slice) == need_wt

        math_anchor.append(FrozenCorpusSequence(pid, tuple(p_ids + a_ids[:l_i]), p_i, l_i))
        math_gold.append(FrozenCorpusSequence(pid, tuple(p_ids + g_ids[:l_i]), p_i, l_i))
        wiki_matched.append(FrozenCorpusSequence(pid, wt_slice, p_i, l_i))
        l_list.append(l_i)
        p_list.append(p_i)

    # Dedicated unpadded WikiText-103 windows for M=1,024 diagonal Fisher (disjoint tail of stream!)
    wf_base_offset = n * int(wikitext_problem_stride)
    wf_win_len = int(wikitext_fisher_prompt_len) + int(wikitext_fisher_scored_len)
    wf_body_len = (wf_win_len - 1) if bos_int is not None else wf_win_len
    wiki_fisher: List[FrozenCorpusSequence] = []
    for j in range(int(wikitext_fisher_n_seqs)):
        s0 = wf_base_offset + j * wf_body_len
        s1 = s0 + wf_body_len
        if s1 > wt_len:
            # Wrap cleanly into unused gap inside earlier strides only if stream is tiny (synthetic CPU tests)
            s0 = (j * wf_body_len) % max(1, wt_len - wf_body_len)
            s1 = s0 + wf_body_len
            if s1 > wt_len:
                raise RuntimeError(f"WikiText stream too short ({wt_len}) for window body length {wf_body_len}")
        if bos_int is not None:
            wf_toks = (bos_int,) + tuple(int(t) for t in wikitext_stream[s0:s1])
        else:
            wf_toks = tuple(int(t) for t in wikitext_stream[s0:s1])
        assert len(wf_toks) == wf_win_len
        wiki_fisher.append(
            FrozenCorpusSequence(
                problem_id=f"wiki_fisher_{j:03d}",
                token_ids=wf_toks,
                prompt_len=int(wikitext_fisher_prompt_len),
                scored_len=int(wikitext_fisher_scored_len),
            )
        )

    corpora = {
        "math_anchor_gen": math_anchor,
        "math_human_gold": math_gold,
        "wikitext_matched": wiki_matched,
        "wikitext_fisher_m1024": wiki_fisher,
    }
    meta = {
        "n_problems": int(n),
        "max_seq_len": int(max_seq_len),
        "min_scored_len_enforced": int(min_sl),
        "min_scored_len": int(min(l_list)),
        "median_scored_len": float(np.median(l_list)),
        "total_math_scored_tokens": int(sum(l_list)),
        "mean_prompt_len": float(np.mean(p_list)),
        "bos_token_id": bos_int,
        "wikitext_bos_prepended": bool(bos_int is not None),
        "wikitext_fisher_corpus_key": "wikitext_fisher_m1024",
        "wikitext_fisher_n_seqs": int(len(wiki_fisher)),
        "wikitext_fisher_window_scored_len": int(wikitext_fisher_scored_len),
        "frozen_support_sha256": compute_frozen_support_sha256(corpora),
    }
    return corpora, meta


def compute_frozen_support_sha256(corpora: Mapping[str, Sequence[FrozenCorpusSequence]]) -> str:
    payload = {
        cname: [
            {
                "problem_id": s.problem_id,
                "prompt_len": int(s.prompt_len),
                "scored_len": int(s.scored_len),
                "token_ids": list(s.token_ids),
            }
            for s in seqs
        ]
        for cname, seqs in sorted(corpora.items())
    }
    return sha256_json_obj(payload)


def assert_frozen_scoring_support_invariance(
    corpora_a: Mapping[str, Sequence[FrozenCorpusSequence]],
    corpora_b: Mapping[str, Sequence[FrozenCorpusSequence]],
    label: str = "frozen_scoring_support",
) -> None:
    """Hard-assert bit-identical frozen scoring support across sibling arms sharing an anchor."""
    if set(corpora_a.keys()) != set(corpora_b.keys()):
        raise AssertionError(f"[{label}] Corpus keys differ: {set(corpora_a.keys())} vs {set(corpora_b.keys())}")
    for cn in sorted(corpora_a.keys()):
        la, lb = corpora_a[cn], corpora_b[cn]
        if len(la) != len(lb):
            raise AssertionError(f"[{label}] Corpus {cn!r} count mismatch: {len(la)} vs {len(lb)}")
        for i, (sa, sb) in enumerate(zip(la, lb)):
            if sa != sb:
                raise AssertionError(
                    f"[{label}] Corpus {cn!r}[{i}] differs: ({sa.problem_id}, p={sa.prompt_len}, L={sa.scored_len}) "
                    f"vs ({sb.problem_id}, p={sb.prompt_len}, L={sb.scored_len})"
                )


def load_unpadded_wikitext103_stream(
    tokenizer: Any,
    min_tokens: int,
    seed: int = 42,
) -> Tuple[List[int], int]:
    """Load shuffled WikiText-103 test token stream with `pad_count == 0` hard assertion."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    texts = [row["text"] for row in ds if row.get("text") and len(row["text"].strip()) > 60]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    use_eos = eos_id is not None and (pad_id is None or int(eos_id) != int(pad_id))

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(texts))
    stream: List[int] = []
    for idx in order:
        ids = [int(t) for t in tokenizer.encode(texts[int(idx)], add_special_tokens=False)]
        if pad_id is not None:
            p_int = int(pad_id)
            ids = [t for t in ids if t != p_int]
        if not ids:
            continue
        stream.extend(ids)
        if use_eos:
            stream.append(int(eos_id))
        if len(stream) >= int(min_tokens):
            break
    if len(stream) < int(min_tokens):
        raise RuntimeError(f"WikiText-103 stream length {len(stream)} < required {min_tokens}")
    pad_count = int(sum(1 for t in stream if pad_id is not None and int(t) == int(pad_id)))
    assert pad_count == 0, f"Hard gate failed: found {pad_count} pad tokens in WikiText-103 stream!"
    return stream, pad_count


# ---------------------------------------------------------------------------
# 5. Exact Null Builders (Continuous + BF16-Rounded + Fixed Model D)
# ---------------------------------------------------------------------------

def unit_normalize_tangent_dict_fp64(
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: Optional[torch.device] = None,
    in_place: bool = False,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], float]:
    """Unit-normalize a tangent dict strictly in `fp64`, returning `(v_hat_fp32, norm_fp64)`.

    When `in_place=True`, scales tensors in-place (or pops/moves one matrix at a time) so
    we NEVER simultaneously hold two full 21.25 GiB FP32 copies on GPU!
    """
    norm_sq = 0.0
    for v in tangent_dict.values():
        v64 = v.detach().to(dtype=torch.float64)
        norm_sq += float(torch.sum(v64 * v64).item())
        del v64
    norm64 = math.sqrt(norm_sq)
    if not (math.isfinite(norm64) and norm64 > 0.0):
        raise ValueError(f"Cannot unit-normalize zero/non-finite tangent dict (norm={norm64})")
    inv_norm = 1.0 / norm64
    tgt_dev_opt = torch.device(device) if device is not None else None

    if in_place and isinstance(tangent_dict, dict):
        for k in list(tangent_dict.keys()):
            v = tangent_dict[k]
            tgt_dev = tgt_dev_opt if tgt_dev_opt is not None else v.device
            scaled = (v.detach().to(dtype=torch.float64) * inv_norm).to(device=tgt_dev, dtype=torch.float32)
            if v.device == tgt_dev and v.dtype == torch.float32 and not v.requires_grad:
                v.copy_(scaled)
                del scaled
            else:
                tangent_dict[k] = scaled
                del v
        return tangent_dict, float(norm64)

    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for k, v in tangent_dict.items():
        tgt_dev = tgt_dev_opt if tgt_dev_opt is not None else v.device
        out[k] = (v.detach().to(dtype=torch.float64) * inv_norm).to(device=tgt_dev, dtype=torch.float32)
    return out, float(norm64)


def compute_delta_frob_norm_fp64(delta_dict: Mapping[Tuple[int, str], torch.Tensor]) -> float:
    nsq = sum(float(v.detach().to(torch.float64).pow(2).sum().item()) for v in delta_dict.values())
    return float(math.sqrt(max(nsq, 0.0)))


def scale_delta_to_target_norm_continuous(
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    target_frob: float,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    """Exact continuous global Frobenius-norm rescaling (NO BF16 rounding!)."""
    cur_norm = compute_delta_frob_norm_fp64(delta_dict)
    tgt = float(target_frob)
    if cur_norm <= 1e-30 or tgt <= 0.0:
        out = {
            k: torch.zeros_like(v, dtype=torch.float32, device=(device if device is not None else v.device))
            for k, v in delta_dict.items()
        }
        return out, {"alpha": 0.0, "orig_frob": cur_norm, "target_frob": tgt, "achieved_frob": 0.0}
    alpha = tgt / cur_norm
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for k, v in delta_dict.items():
        tgt_dev = device if device is not None else v.device
        out[k] = (v.detach().to(torch.float64) * alpha).to(device=tgt_dev, dtype=torch.float32)
    ach = compute_delta_frob_norm_fp64(out)
    return out, {
        "alpha": float(alpha),
        "orig_frob": float(cur_norm),
        "target_frob": float(tgt),
        "achieved_frob": float(ach),
        "rel_frob_err": float(abs(ach - tgt) / max(tgt, 1e-30)),
    }


def fit_model_a_global_bf16_null(
    w_a: torch.Tensor,
    target_frob: float,
    z: torch.Tensor,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Model A (bf16): Per-matrix Frobenius-matched bf16-rounded isotropic Gaussian."""
    wa = w_a.detach().to(torch.float32)
    z32 = z.detach().to(device=wa.device, dtype=torch.float32)
    target = float(target_frob)
    if target <= 0.0:
        return torch.zeros_like(wa), {
            "sigma_star": 0.0, "target_frob": 0.0, "achieved_frob": 0.0, "achieved_rel_frob_err": 0.0,
        }

    def _eval(sig: float) -> float:
        wb_q = (wa + sig * z32).to(torch.bfloat16).to(torch.float32)
        return float(torch.linalg.norm((wb_q - wa).to(torch.float64)).item())

    z_norm = float(torch.linalg.norm(z32.to(torch.float64)).item())
    lo, hi = 0.0, max(target / max(z_norm, 1e-12), 1e-8)
    val_lo, val_hi = 0.0, _eval(hi)
    for _ in range(40):
        if val_hi >= target:
            break
        lo, val_lo = hi, val_hi
        hi *= 2.0
        val_hi = _eval(hi)
    best_s, best_v = (lo, val_lo) if abs(val_lo - target) <= abs(val_hi - target) else (hi, val_hi)
    best_e = abs(best_v - target)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        vm = _eval(mid)
        em = abs(vm - target)
        if em < best_e:
            best_s, best_v, best_e = mid, vm, em
        if vm < target:
            lo = mid
        else:
            hi = mid
    dw_null = (wa + best_s * z32).to(torch.bfloat16).to(torch.float32) - wa
    ach = float(torch.linalg.norm(dw_null.to(torch.float64)).item())
    return dw_null, {
        "sigma_star": float(best_s),
        "target_frob": target,
        "achieved_frob": ach,
        "achieved_rel_frob_err": float(abs(ach - target) / max(target, 1e-30)),
    }


def fit_model_b_per_neuron_bf16_null(
    w_a: torch.Tensor,
    target_norms: torch.Tensor,
    z: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Model B (bf16): Vectorized per-neuron post-rounding norm-matched bf16 isotropic Gaussian."""
    wa_orig = w_a.detach().to(torch.float32)
    z_orig = z.detach().to(device=wa_orig.device, dtype=torch.float32)
    transposed = (neuron_axis == 1)
    wa = wa_orig.t().contiguous() if transposed else wa_orig
    z32 = z_orig.t().contiguous() if transposed else z_orig
    n_neurons = wa.shape[0]
    t = target_norms.detach().to(device=wa.device, dtype=torch.float32).reshape(-1)
    mask_pos = t > 0.0
    z_rn = torch.linalg.norm(z32, dim=-1).clamp_min(1e-12)
    lo = torch.zeros(n_neurons, dtype=torch.float32, device=wa.device)
    hi = torch.where(mask_pos, (t / z_rn).clamp_min(1e-8), torch.zeros_like(t))

    def _rn(sig: torch.Tensor) -> torch.Tensor:
        wb_q = (wa + sig.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32)
        return torch.linalg.norm(wb_q - wa, dim=-1)

    val_lo = torch.zeros_like(t)
    val_hi = _rn(hi)
    for _ in range(35):
        need = mask_pos & (val_hi < t)
        if not bool(need.any().item()):
            break
        lo = torch.where(need, hi, lo)
        val_lo = torch.where(need, val_hi, val_lo)
        hi = torch.where(need, (hi * 2.0).clamp_min(1e-8), hi)
        idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
        wb_sub = (wa[idx] + hi[idx].unsqueeze(1) * z32[idx]).to(torch.bfloat16).to(torch.float32)
        val_hi[idx] = torch.linalg.norm(wb_sub - wa[idx], dim=-1)

    use_hi = (val_hi - t).abs() < (val_lo - t).abs()
    best_s = torch.where(use_hi, hi, lo)
    best_e = torch.where(use_hi, (val_hi - t).abs(), (val_lo - t).abs())
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        vm = _rn(mid)
        em = (vm - t).abs()
        better = em < best_e
        best_s = torch.where(better, mid, best_s)
        best_e = torch.where(better, em, best_e)
        go_r = vm < t
        lo = torch.where(go_r, mid, lo)
        hi = torch.where(go_r, hi, mid)

    best_s = torch.where(mask_pos, best_s, torch.zeros_like(best_s))
    dw_null = (wa + best_s.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32) - wa
    ach = torch.linalg.norm(dw_null, dim=-1)
    n_pos = int(mask_pos.sum().item())
    if n_pos > 0:
        rel = ((ach[mask_pos] - t[mask_pos]).abs() / t[mask_pos]).detach().cpu().numpy().astype(np.float64)
        med_rel, p95_rel = float(np.median(rel)), float(np.quantile(rel, 0.95))
    else:
        med_rel = p95_rel = 0.0
    dw_out = dw_null.t().contiguous() if transposed else dw_null
    return dw_out, {
        "n_neurons": int(n_neurons),
        "n_pos_target_neurons": n_pos,
        "median_achieved_rel_err": med_rel,
        "p95_achieved_rel_err": p95_rel,
    }


def fit_model_d_scaled_continuous(
    s_ref_delta: torch.Tensor,
    target_frob: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Gate 0 Fix (Codex P0 #5, Claude P1 #5): Model D continuous (NO BF16 rounding!).

    Used as PRIMARY Model D for `BF16->F32` transitions (`SimpleRL-Zoo`) and as a
    continuous diagnostic alongside `fit_model_d_scaled_bf16` on `BF16->BF16` transitions.
    """
    s64 = s_ref_delta.detach().to(torch.float64)
    target = float(target_frob)
    s_norm = float(torch.linalg.norm(s64).item())
    if target <= 0.0 or s_norm <= 1e-30:
        return torch.zeros_like(s_ref_delta, dtype=torch.float32), {
            "mode": "continuous_no_bf16_rounding",
            "bf16_rounded": False,
            "alpha_star": 0.0,
            "target_frob": target,
            "achieved_frob": 0.0,
            "achieved_rel_frob_err": 0.0 if target <= 0.0 else 1.0,
        }
    alpha = target / s_norm
    dw_c = (s64 * alpha).to(dtype=torch.float32)
    ach = float(torch.linalg.norm(dw_c.to(torch.float64)).item())
    return dw_c, {
        "mode": "continuous_no_bf16_rounding",
        "bf16_rounded": False,
        "alpha_star": float(alpha),
        "target_frob": target,
        "achieved_frob": ach,
        "achieved_rel_frob_err": float(abs(ach - target) / max(target, 1e-30)),
    }


def fit_model_d_scaled_bf16(
    w_pre: torch.Tensor,
    s_ref_delta: torch.Tensor,
    target_frob: float,
    n_steps: int = DEFAULT_BISECT_STEPS,
    is_identity_check: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Model D (bf16-rounded): `Q_BF16(W_pre + alpha * S) - W_pre` matched to `target_frob`."""
    wa = w_pre.detach().to(torch.float32)
    s32 = s_ref_delta.detach().to(device=wa.device, dtype=torch.float32)
    target = float(target_frob)
    s_norm = float(torch.linalg.norm(s32.to(torch.float64)).item())

    if target <= 0.0 or s_norm <= 1e-30:
        return torch.zeros_like(wa), {
            "mode": "bf16_rounded",
            "bf16_rounded": True,
            "alpha_star": 0.0,
            "target_frob": target,
            "achieved_frob": 0.0,
            "achieved_rel_frob_err": 0.0 if target <= 0.0 else 1.0,
            "is_identity_check": bool(is_identity_check),
        }

    def _eval(alpha: float) -> float:
        wb_q = (wa + float(alpha) * s32).to(torch.bfloat16).to(torch.float32)
        return float(torch.linalg.norm((wb_q - wa).to(torch.float64)).item())

    if is_identity_check:
        dw_id = (wa + s32).to(torch.bfloat16).to(torch.float32) - wa
        ach_id = float(torch.linalg.norm(dw_id.to(torch.float64)).item())
        return dw_id, {
            "mode": "bf16_rounded",
            "bf16_rounded": True,
            "alpha_star": 1.0,
            "target_frob": target,
            "achieved_frob": ach_id,
            "achieved_rel_frob_err": float(abs(ach_id - target) / max(target, 1e-30)),
            "is_identity_check": True,
        }

    val_0, val_1 = _eval(0.0), _eval(1.0)
    lo, hi = 0.0, max(target / max(s_norm, 1e-12), 1e-8)
    val_lo, val_hi = val_0, _eval(hi)
    for _ in range(40):
        if val_hi >= target:
            break
        lo, val_lo = hi, val_hi
        hi *= 2.0
        val_hi = _eval(hi)

    best_a, best_v = min([(lo, val_lo), (hi, val_hi), (1.0, val_1)], key=lambda p: abs(p[1] - target))
    best_e = abs(best_v - target)
    if best_e > 1e-12 * max(target, 1.0):
        for _ in range(int(n_steps)):
            mid = 0.5 * (lo + hi)
            vm = _eval(mid)
            em = abs(vm - target)
            if em < best_e:
                best_a, best_v, best_e = mid, vm, em
            if vm < target:
                lo = mid
            else:
                hi = mid

    dw_d = (wa + best_a * s32).to(torch.bfloat16).to(torch.float32) - wa
    ach = float(torch.linalg.norm(dw_d.to(torch.float64)).item())
    return dw_d, {
        "mode": "bf16_rounded",
        "bf16_rounded": True,
        "alpha_star": float(best_a),
        "target_frob": target,
        "achieved_frob": ach,
        "achieved_rel_frob_err": float(abs(ach - target) / max(target, 1e-30)),
        "is_identity_check": False,
    }


def build_model_d_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    s_ref_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    use_bf16_rounding: bool,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    is_identity_check: bool = False,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Build Model D tangent (BOTH unit-normalized `v_hat` AND raw matched `dw_d_dict`).

    When `use_bf16_rounding=False` (PRIMARY for `BF16->F32` `SimpleRL-Zoo`!), fits exact
    continuous Frobenius-matched `D_cont` per matrix with ZERO BF16 quantization!
    """
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    alphas: List[float] = []
    rel_errs: List[float] = []
    for key, dw in sorted(dw_dict.items()):
        s_mat = s_ref_dict[key].detach().to(device=compute_device, dtype=torch.float32)
        tgt_frob = float(torch.linalg.norm(dw.detach().to(device=compute_device, dtype=torch.float64)).item())
        if use_bf16_rounding:
            wa = w_pre_dict[key].detach().to(device=compute_device, dtype=torch.float32)
            dw_d, info = fit_model_d_scaled_bf16(
                wa, s_mat, tgt_frob, n_steps=bisect_steps, is_identity_check=is_identity_check
            )
            del wa
        else:
            dw_d, info = fit_model_d_scaled_continuous(s_mat, tgt_frob)
        alphas.append(float(info["alpha_star"]))
        rel_errs.append(float(info["achieved_rel_frob_err"]))
        raw[key] = dw_d.detach().to("cpu")
        del s_mat, dw_d

    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=out_device)
    meta = {
        "mode": "bf16_rounded" if use_bf16_rounding else "continuous_no_bf16_rounding",
        "bf16_rounded": bool(use_bf16_rounding),
        "norm_frob": float(norm64),
        "is_identity_check": bool(is_identity_check),
        "alpha_star_mean": float(np.mean(alphas)) if alphas else 0.0,
        "alpha_star_median": float(np.median(alphas)) if alphas else 0.0,
        "mean_rel_frob_err": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "max_rel_frob_err": float(np.max(rel_errs)) if rel_errs else 0.0,
    }
    return v_hat, raw, meta


def build_global_cont_null_tangent(
    shapes: Mapping[Tuple[int, str], Tuple[int, int]],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, shape) in enumerate(sorted(shapes.items())):
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 10007 * (idx + 1))
        raw[key] = torch.randn(shape, generator=gen, dtype=torch.float32, device=dev)
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev, in_place=True)
    return v_hat


def build_mat_cont_null_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        tgt_frob = float(torch.linalg.norm(dw.detach().to(device=dev, dtype=torch.float64)).item())
        if tgt_frob <= 0.0:
            raw[key] = torch.zeros(dw.shape, dtype=torch.float32, device=dev)
            continue
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 20011 * (idx + 1))
        z = torch.randn(dw.shape, generator=gen, dtype=torch.float32, device=dev).to(torch.float64)
        z_norm = float(torch.linalg.norm(z).item())
        raw[key] = (z * (tgt_frob / max(z_norm, 1e-30))).to(torch.float32)
        del z
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev, in_place=True)
    return v_hat


def build_neuron_cont_null_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, ((li, proj), dw) in enumerate(sorted(dw_dict.items())):
        norm_dim = 1 if proj in ("gate_proj", "up_proj") else 0
        t_norms = torch.linalg.norm(dw.detach().to(device=dev, dtype=torch.float64), dim=norm_dim)
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 30011 * (idx + 1))
        z = torch.randn(dw.shape, generator=gen, dtype=torch.float32, device=dev).to(torch.float64)
        z_norms = torch.linalg.norm(z, dim=norm_dim).clamp_min(1e-30)
        scale = torch.where(t_norms > 0.0, t_norms / z_norms, torch.zeros_like(t_norms))
        raw[(li, proj)] = (z * scale.unsqueeze(norm_dim)).to(torch.float32)
        del z, t_norms, z_norms, scale
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev, in_place=True)
    return v_hat


def build_rademacher_c1_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null C1: Exact scalar-parameter Rademacher sign-flip `s_ij * dW_ij` (NO rerounding!).

    In expectation over `s_ij ~ Unif{-1, +1}`, `E[v_tilde^T F v_tilde] = v^T diag(F) v`,
    defining the exact diagonal-Fisher denominator of `R_off` (`coordinate_coherence_vs_diag_fisher`).
    """
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 40009 * (idx + 1))
        bits = torch.randint(0, 2, dw.shape, generator=gen, dtype=torch.int8, device=dev)
        signs = (bits.to(torch.float32) * 2.0) - 1.0
        raw[key] = dw.detach().to(device=dev, dtype=torch.float32) * signs
        del bits, signs
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev, in_place=True)
    return v_hat


def build_neuron_perm_c2_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null C2: Coherent neuron permutation `j -> pi_L(j)` identical across `(gate, up, down)`."""
    dev = torch.device(device)
    layers = sorted({li for (li, _) in dw_dict.keys()})
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for l_ord, li in enumerate(layers):
        d_mlp: Optional[int] = None
        for p in PROJECTIONS:
            if (li, p) in dw_dict:
                t = dw_dict[(li, p)]
                d_mlp = int(t.shape[0] if p != "down_proj" else t.shape[1])
                break
        assert d_mlp is not None
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 50021 * (l_ord + 1))
        perm = torch.randperm(d_mlp, generator=gen)
        for p in PROJECTIONS:
            if (li, p) not in dw_dict:
                continue
            mat = dw_dict[(li, p)].detach().to(device="cpu", dtype=torch.float32)
            permed = mat[perm, :].contiguous() if p in ("gate_proj", "up_proj") else mat[:, perm].contiguous()
            raw[(li, p)] = permed.to(device=dev)
            del mat, permed
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev, in_place=True)
    return v_hat


def build_model_a_bf16_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    cdev, odev = torch.device(compute_device), torch.device(out_device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    rel_errs: List[float] = []
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        wa = w_pre_dict[key].detach().to(device=cdev, dtype=torch.float32)
        tgt_frob = float(torch.linalg.norm(dw.detach().to(device=cdev, dtype=torch.float64)).item())
        gen = torch.Generator(device=cdev).manual_seed(int(seed) + 60013 * (idx + 1))
        z = torch.randn(wa.shape, generator=gen, dtype=torch.float32, device=cdev)
        dw_a, info = fit_model_a_global_bf16_null(wa, tgt_frob, z, n_steps=bisect_steps)
        rel_errs.append(float(info["achieved_rel_frob_err"]))
        raw[key] = dw_a.detach().to(odev)
        del wa, z, dw_a
    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=odev, in_place=True)
    return v_hat, {
        "norm_frob": norm64,
        "mean_rel_frob_err": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "max_rel_frob_err": float(np.max(rel_errs)) if rel_errs else 0.0,
    }


def build_model_b_bf16_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    cdev, odev = torch.device(compute_device), torch.device(out_device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    med_errs, p95_errs = [], []
    for idx, ((li, proj), dw) in enumerate(sorted(dw_dict.items())):
        wa = w_pre_dict[(li, proj)].detach().to(device=cdev, dtype=torch.float32)
        n_axis: Literal[0, 1] = 1 if proj == "down_proj" else 0
        norm_dim = 1 if n_axis == 0 else 0
        t_norms = torch.linalg.norm(dw.detach().to(device=cdev, dtype=torch.float64), dim=norm_dim).to(torch.float32)
        gen = torch.Generator(device=cdev).manual_seed(int(seed) + 70009 * (idx + 1))
        z = torch.randn(wa.shape, generator=gen, dtype=torch.float32, device=cdev)
        dw_b, info = fit_model_b_per_neuron_bf16_null(wa, t_norms, z, neuron_axis=n_axis, n_steps=bisect_steps)
        med_errs.append(float(info["median_achieved_rel_err"]))
        p95_errs.append(float(info["p95_achieved_rel_err"]))
        raw[(li, proj)] = dw_b.detach().to(odev)
        del wa, t_norms, z, dw_b
    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=odev, in_place=True)
    return v_hat, {
        "norm_frob": norm64,
        "mean_median_rel_err": float(np.mean(med_errs)) if med_errs else 0.0,
        "max_p95_rel_err": float(np.max(p95_errs)) if p95_errs else 0.0,
    }


def build_bf16_cast_delta(
    w_anchor_bf16_fp32: Mapping[Tuple[int, str], torch.Tensor],
    w_target_f32: Mapping[Tuple[int, str], torch.Tensor],
    pop_target: bool = False,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    """Build explicit `bf16`-cast sensitivity delta `Q_BF16(W_target_f32) - W_anchor_bf16`.

    When `pop_target=True` and `w_target_f32` is a mutable dict, pops each matrix as it is
    processed so Host RAM never simultaneously holds both `w_target_f32` and `delta_cast`.
    """
    delta_cast: Dict[Tuple[int, str], torch.Tensor] = {}
    native_nsq = 0.0
    cast_nsq = 0.0
    diff_nsq = 0.0
    can_pop = bool(pop_target and isinstance(w_target_f32, dict))
    for k in sorted(w_anchor_bf16_fp32.keys()):
        wa = w_anchor_bf16_fp32[k].detach().to(torch.float32)
        wt_raw = w_target_f32.pop(k) if can_pop else w_target_f32[k]
        wt = wt_raw.detach().to(torch.float32)
        wt_q = wt.to(torch.bfloat16).to(torch.float32)
        dw_nat = wt - wa
        dw_q = wt_q - wa
        delta_cast[k] = dw_q
        native_nsq += float(dw_nat.to(torch.float64).pow(2).sum().item())
        cast_nsq += float(dw_q.to(torch.float64).pow(2).sum().item())
        diff_nsq += float((dw_nat - dw_q).to(torch.float64).pow(2).sum().item())
        del wa, wt_raw, wt, wt_q, dw_nat
    return delta_cast, {
        "native_f32_delta_frob": float(math.sqrt(native_nsq)),
        "bf16_cast_delta_frob": float(math.sqrt(cast_nsq)),
        "quantization_residual_frob": float(math.sqrt(diff_nsq)),
        "quantization_residual_over_native_ratio": float(math.sqrt(diff_nsq) / max(math.sqrt(native_nsq), 1e-30)),
    }


# ---------------------------------------------------------------------------
# 6. Pure-FP32 `fwAD` JVP Directional Curvature & Secant/Full-Step KL Engine
# ---------------------------------------------------------------------------

def _get_model_tower_and_lm_head(model: nn.Module) -> Tuple[nn.Module, nn.Module, nn.Module]:
    tower = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if tower is None or lm_head is None:
        raise AttributeError("Expected CausalLM with `.model` and `.lm_head`")
    final_norm = getattr(tower, "norm", None)
    if final_norm is None:
        raise AttributeError("Expected `model.model.norm` final RMSNorm")
    return tower, final_norm, lm_head


def _model_accepts_kwarg(mod: nn.Module, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(mod.forward)
        return kwarg_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _register_zero_copy_jvp_hooks(
    adapter: MLPAdapter,
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
) -> List[Any]:
    handles: List[Any] = []
    for (li, proj), v_mat in tangent_dict.items():
        mod = getattr(adapter.layers[int(li)].mlp, str(proj))

        def _make_hook(v_ref: torch.Tensor):
            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                x_p, _ = fwAD.unpack_dual(inp[0])
                o_p, o_t = fwAD.unpack_dual(out)
                add_t = F.linear(x_p, v_ref)
                return fwAD.make_dual(o_p, add_t if o_t is None else o_t + add_t)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(v_mat)))
    return handles


def _register_finite_step_delta_hooks(
    adapter: MLPAdapter,
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    scale: float = 1.0,
) -> List[Any]:
    handles: List[Any] = []
    s = float(scale)
    for (li, proj), dw_mat in delta_dict.items():
        mod = getattr(adapter.layers[int(li)].mlp, str(proj))

        def _make_hook(dw_ref: torch.Tensor, alpha: float):
            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                return out + alpha * F.linear(inp[0], dw_ref)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(dw_mat, s)))
    return handles


def _collate_right_padded_batch(
    sequences: Sequence[FrozenCorpusSequence],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    bsz = len(sequences)
    lengths = [len(s.token_ids) for s in sequences]
    max_len = max(lengths)
    ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=device)
    need_mask = any(l < max_len for l in lengths)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device) if need_mask else None
    for i, seq in enumerate(sequences):
        l = len(seq.token_ids)
        ids[i, :l] = torch.tensor(seq.token_ids, dtype=torch.long, device=device)
        if mask is not None:
            mask[i, :l] = 1
    return ids, mask


def evaluate_tangent_jvp_corpus(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    return_raw_logits_dz: bool = False,
) -> Dict[str, Any]:
    """Evaluate exact pure-FP32 `fwAD` JVP curvature `v^T F v` on a frozen corpus.

    NEVER uses `torch.inference_mode()` — strictly `with torch.no_grad(), fwAD.dual_level():`.
    Projects `lm_head` only on scored predictor positions `[p_i - 1 .. p_i + L_i - 2]`
    and accumulates `kappa_true`, `kappa_emp_tok`, `dl_seq`, and `nll` in `fp64`.
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")
    accepts_am = _model_accepts_kwarg(tower, "attention_mask")

    n = len(sequences)
    bs = max(1, int(max_batch_size))
    order = sorted(range(n), key=lambda i: len(sequences[i].token_ids))
    records: List[Optional[Dict[str, float]]] = [None] * n
    raw_z_by_orig: List[Optional[torch.Tensor]] = [None] * n if return_raw_logits_dz else []
    raw_dz_by_orig: List[Optional[torch.Tensor]] = [None] * n if return_raw_logits_dz else []

    tan_dev = {
        k: (v if (v.device == device and v.dtype == torch.float32) else v.to(device=device, dtype=torch.float32))
        for k, v in tangent_dict.items()
    }
    handles = _register_zero_copy_jvp_hooks(adapter, tan_dev)
    try:
        with torch.no_grad(), fwAD.dual_level():
            for start in range(0, n, bs):
                batch_orig = order[start : start + bs]
                batch_seqs = [sequences[i] for i in batch_orig]
                ids, mask = _collate_right_padded_batch(batch_seqs, pad_token_id=pad_token_id, device=device)
                kw: Dict[str, Any] = {}
                if accepts_uc:
                    kw["use_cache"] = False
                if accepts_am and mask is not None:
                    kw["attention_mask"] = mask
                base_out = tower(input_ids=ids, **kw)
                h_dual = base_out.last_hidden_state if hasattr(base_out, "last_hidden_state") else base_out[0]
                h_p, h_t = fwAD.unpack_dual(h_dual)

                b_idx, pos_idx, y_ids = [], [], []
                spans: List[Tuple[int, int, int]] = []
                off = 0
                for j, orig_i in enumerate(batch_orig):
                    seq = batch_seqs[j]
                    p_i, l_i = int(seq.prompt_len), int(seq.scored_len)
                    for k in range(l_i):
                        b_idx.append(j)
                        pos_idx.append(p_i - 1 + k)
                        y_ids.append(int(seq.token_ids[p_i + k]))
                    spans.append((orig_i, off, l_i))
                    off += l_i

                b_t = torch.tensor(b_idx, dtype=torch.long, device=device)
                pos_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
                y_t = torch.tensor(y_ids, dtype=torch.long, device=device)
                hp_sel = h_p[b_t, pos_t, :]
                ht_sel = h_t[b_t, pos_t, :] if h_t is not None else torch.zeros_like(hp_sel)

                n_tot = len(b_idx)
                kt_arr = torch.empty(n_tot, dtype=torch.float64, device=device)
                dl_arr = torch.empty(n_tot, dtype=torch.float64, device=device)
                nll_arr = torch.empty(n_tot, dtype=torch.float64, device=device)
                z_chunks: List[torch.Tensor] = []
                dz_chunks: List[torch.Tensor] = []
                step = max(1, int(lm_head_chunk))
                for s0 in range(0, n_tot, step):
                    e0 = min(n_tot, s0 + step)
                    z_dual = lm_head(fwAD.make_dual(hp_sel[s0:e0], ht_sel[s0:e0]))
                    z_p, z_t = fwAD.unpack_dual(z_dual)
                    z64 = z_p.to(torch.float64)
                    dz64 = z_t.to(torch.float64) if z_t is not None else torch.zeros_like(z64)
                    if return_raw_logits_dz:
                        z_chunks.append(z_p.detach().to("cpu", dtype=torch.float32))
                        dz_chunks.append(
                            z_t.detach().to("cpu", dtype=torch.float32)
                            if z_t is not None
                            else torch.zeros_like(z_p, device="cpu", dtype=torch.float32)
                        )
                    log_p = F.log_softmax(z64, dim=-1)
                    p = torch.exp(log_p)
                    mu = (p * dz64).sum(dim=-1)
                    kt = (p * (dz64 - mu.unsqueeze(-1)).pow(2)).sum(dim=-1)
                    yc = y_t[s0:e0].unsqueeze(-1)
                    dz_y = dz64.gather(-1, yc).squeeze(-1)
                    kt_arr[s0:e0] = kt
                    dl_arr[s0:e0] = mu - dz_y
                    nll_arr[s0:e0] = -log_p.gather(-1, yc).squeeze(-1)

                kt_np = kt_arr.cpu().numpy()
                dl_np = dl_arr.cpu().numpy()
                ke_np = dl_np * dl_np
                nll_np = nll_arr.cpu().numpy()
                z_batch_cat = torch.cat(z_chunks, dim=0) if return_raw_logits_dz else None
                dz_batch_cat = torch.cat(dz_chunks, dim=0) if return_raw_logits_dz else None
                for orig_i, o0, l_i in spans:
                    dl_m = float(np.mean(dl_np[o0 : o0 + l_i]))
                    records[orig_i] = {
                        "n_tokens": int(l_i),
                        "kappa_true": float(np.mean(kt_np[o0 : o0 + l_i])),
                        "kappa_emp_tok": float(np.mean(ke_np[o0 : o0 + l_i])),
                        "dl_seq": dl_m,
                        "kappa_emp_seq": float(dl_m * dl_m),
                        "nll": float(np.mean(nll_np[o0 : o0 + l_i])),
                    }
                    if return_raw_logits_dz and z_batch_cat is not None and dz_batch_cat is not None:
                        raw_z_by_orig[orig_i] = z_batch_cat[o0 : o0 + l_i]
                        raw_dz_by_orig[orig_i] = dz_batch_cat[o0 : o0 + l_i]
    finally:
        for h in handles:
            h.remove()
        del tan_dev

    clean_recs = [r for r in records if r is not None]
    n_tok = np.array([int(r["n_tokens"]) for r in clean_recs], dtype=np.int64)
    kt = np.array([float(r["kappa_true"]) for r in clean_recs], dtype=np.float64)
    ke = np.array([float(r["kappa_emp_tok"]) for r in clean_recs], dtype=np.float64)
    dl = np.array([float(r["dl_seq"]) for r in clean_recs], dtype=np.float64)
    nll = np.array([float(r["nll"]) for r in clean_recs], dtype=np.float64)
    w = n_tok.astype(np.float64)
    ws = max(float(np.sum(w)), 1.0)
    out: Dict[str, Any] = {
        "n_problems": int(len(clean_recs)),
        "total_scored_tokens": int(np.sum(n_tok)),
        "kappa_true_tok_weighted": float(np.dot(w, kt) / ws),
        "kappa_true_problem_macro": float(np.mean(kt)),
        "kappa_emp_tok_weighted": float(np.dot(w, ke) / ws),
        "dl_seq_tok_weighted": float(np.dot(w, dl) / ws),
        "dl_seq_problem_macro": float(np.mean(dl)),
        "mean_nll_tok_weighted": float(np.dot(w, nll) / ws),
        "per_problem": {
            "n_tokens": n_tok.tolist(),
            "kappa_true": kt.tolist(),
            "kappa_emp_tok": ke.tolist(),
            "dl_seq": dl.tolist(),
            "nll": nll.tolist(),
        },
    }
    if return_raw_logits_dz:
        out["_raw_z"] = torch.cat([t for t in raw_z_by_orig if t is not None], dim=0)
        out["_raw_dz"] = torch.cat([t for t in raw_dz_by_orig if t is not None], dim=0)
    return out


def check_jvp_batching_parity_gate(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    rel_tol: float = 1e-3,
) -> Tuple[int, Dict[str, Any]]:
    """Startup hard parity gate verifying `B <= max_batch_size` right-padded `fwAD` JVP vs `B = 1`.

    Selects sequences spanning distinct lengths (when available) so right-padding and
    `attention_mask` are genuinely exercised. Checks `max_rel_kappa_diff < rel_tol` (`1e-3`),
    `rms_logit_diff < 1e-4`, `rms_dz_diff < 1e-4`, and finiteness. Falls back loudly to `B=1`
    if any threshold is exceeded!
    """
    bs = int(max_batch_size)
    if bs <= 1 or len(sequences) <= 1:
        return 1, {"tested": False, "effective_bs": 1, "passed": True, "fallback_to_bs1": False}

    # Prefer a subset containing distinct sequence lengths so right-padding is exercised
    by_len = sorted(range(len(sequences)), key=lambda i: len(sequences[i].token_ids))
    k_pick = min(len(sequences), max(2, bs))
    if len(by_len) > k_pick:
        pick_idx = np.linspace(0, len(by_len) - 1, k_pick, dtype=np.int64).tolist()
        subset = [sequences[by_len[p]] for p in pick_idx]
    else:
        subset = [sequences[i] for i in by_len[:k_pick]]

    r1 = evaluate_tangent_jvp_corpus(
        model, adapter, subset, tangent_dict, device=device, pad_token_id=pad_token_id,
        max_batch_size=1, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
    )
    rb = evaluate_tangent_jvp_corpus(
        model, adapter, subset, tangent_dict, device=device, pad_token_id=pad_token_id,
        max_batch_size=bs, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
    )
    k1 = np.array(r1["per_problem"]["kappa_true"], dtype=np.float64)
    kb = np.array(rb["per_problem"]["kappa_true"], dtype=np.float64)
    finite_ok = bool(
        np.all(np.isfinite(k1))
        and np.all(np.isfinite(kb))
        and torch.isfinite(r1["_raw_z"]).all().item()
        and torch.isfinite(rb["_raw_z"]).all().item()
        and torch.isfinite(r1["_raw_dz"]).all().item()
        and torch.isfinite(rb["_raw_dz"]).all().item()
    )
    abs_k_diff = np.abs(k1 - kb)
    rel_k_diff = abs_k_diff / np.maximum(np.abs(k1), 1e-12)
    max_abs_k = float(np.max(abs_k_diff)) if abs_k_diff.size else 0.0
    max_rel_k = float(np.max(rel_k_diff)) if rel_k_diff.size else 0.0

    z_diff = r1["_raw_z"].to(torch.float64) - rb["_raw_z"].to(torch.float64)
    dz_diff = r1["_raw_dz"].to(torch.float64) - rb["_raw_dz"].to(torch.float64)
    rms_z = float(torch.sqrt(torch.mean(z_diff * z_diff)).item())
    max_z = float(torch.max(torch.abs(z_diff)).item())
    rms_dz = float(torch.sqrt(torch.mean(dz_diff * dz_diff)).item())
    max_dz = float(torch.max(torch.abs(dz_diff)).item())

    passed = bool(
        finite_ok
        and math.isfinite(max_rel_k)
        and (max_rel_k < float(rel_tol))
        and math.isfinite(rms_z)
        and (rms_z < 1e-4)
        and math.isfinite(rms_dz)
        and (rms_dz < 1e-4)
    )
    gate_rep: Dict[str, Any] = {
        "tested": True,
        "requested_bs": bs,
        "n_sequences": int(len(subset)),
        "seq_lengths": [len(s.token_ids) for s in subset],
        "has_padding": bool(len({len(s.token_ids) for s in subset}) > 1),
        "finite_ok": finite_ok,
        "max_abs_kappa_diff": max_abs_k,
        "max_rel_kappa_diff": max_rel_k,
        "rel_tol": float(rel_tol),
        "rms_logit_diff": rms_z,
        "max_abs_logit_diff": max_z,
        "rms_dz_diff": rms_dz,
        "max_abs_dz_diff": max_dz,
        "passed": passed,
        "effective_bs": bs if passed else 1,
        "fallback_to_bs1": not passed,
    }
    if not passed:
        _log(
            f"WARNING: Startup JVP batching parity gate FAILED (B={bs} vs B=1); "
            f"falling back loudly to B=1! {json.dumps(sanitize_json(gate_rep))}"
        )
        return 1, gate_rep
    return bs, gate_rep


def compute_finite_step_secant_kl(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact `fp64` `KL(p_0 || p_{scale*Delta})`, reverse KL, and secant curvature `2*KL / ||scale*Delta||_F^2`."""
    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")
    accepts_am = _model_accepts_kwarg(tower, "attention_mask")

    d_dev = {
        k: (v if (v.device == device and v.dtype == torch.float32) else v.to(device=device, dtype=torch.float32))
        for k, v in delta_dict.items()
    }
    norm_sq = sum(float(v.to(torch.float64).pow(2).sum().item()) for v in d_dev.values()) * (float(scale) ** 2)

    n = len(sequences)
    bs = max(1, int(max_batch_size))
    order = sorted(range(n), key=lambda i: len(sequences[i].token_ids))
    fwd = np.zeros(n, dtype=np.float64)
    rev = np.zeros(n, dtype=np.float64)
    ntok = np.zeros(n, dtype=np.int64)

    def _run_hidden(ids: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        kw: Dict[str, Any] = {}
        if accepts_uc:
            kw["use_cache"] = False
        if accepts_am and mask is not None:
            kw["attention_mask"] = mask
        out = tower(input_ids=ids, **kw)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    for start in range(0, n, bs):
        batch_orig = order[start : start + bs]
        batch_seqs = [sequences[i] for i in batch_orig]
        ids, mask = _collate_right_padded_batch(batch_seqs, pad_token_id=pad_token_id, device=device)
        with torch.no_grad():
            h0 = _run_hidden(ids, mask)
            handles = _register_finite_step_delta_hooks(adapter, d_dev, scale=scale)
            try:
                h1 = _run_hidden(ids, mask)
            finally:
                for h in handles:
                    h.remove()

            b_idx, pos_idx = [], []
            spans: List[Tuple[int, int, int]] = []
            off = 0
            for j, orig_i in enumerate(batch_orig):
                seq = batch_seqs[j]
                p_i, l_i = int(seq.prompt_len), int(seq.scored_len)
                for k in range(l_i):
                    b_idx.append(j)
                    pos_idx.append(p_i - 1 + k)
                spans.append((orig_i, off, l_i))
                off += l_i
            b_t = torch.tensor(b_idx, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
            h0_sel, h1_sel = h0[b_t, pos_t, :], h1[b_t, pos_t, :]
            n_tot = h0_sel.shape[0]
            kf_all = torch.empty(n_tot, dtype=torch.float64, device=device)
            kr_all = torch.empty(n_tot, dtype=torch.float64, device=device)
            step = max(1, int(lm_head_chunk))
            for s0 in range(0, n_tot, step):
                e0 = min(n_tot, s0 + step)
                z0 = lm_head(h0_sel[s0:e0])
                z1 = lm_head(h1_sel[s0:e0])
                kf_all[s0:e0] = kl_div_from_logits_fp64(z0, z1, chunk_size=step)
                kr_all[s0:e0] = kl_div_from_logits_fp64(z1, z0, chunk_size=step)
            kf_np, kr_np = kf_all.cpu().numpy(), kr_all.cpu().numpy()
            for orig_i, o0, l_i in spans:
                ntok[orig_i] = l_i
                fwd[orig_i] = float(np.mean(kf_np[o0 : o0 + l_i]))
                rev[orig_i] = float(np.mean(kr_np[o0 : o0 + l_i]))

    del d_dev
    w = ntok.astype(np.float64)
    ws = max(float(np.sum(w)), 1.0)
    kf_tw = float(np.dot(w, fwd) / ws)
    kr_tw = float(np.dot(w, rev) / ws)
    kf_pm = float(np.mean(fwd))
    kr_pm = float(np.mean(rev))
    denom = max(norm_sq, 1e-30)
    return {
        "scale": float(scale),
        "delta_norm_frob": float(math.sqrt(norm_sq)),
        "delta_norm_sq": float(norm_sq),
        "KL_fwd_tok_weighted": kf_tw,
        "KL_rev_tok_weighted": kr_tw,
        "KL_fwd_problem_macro": kf_pm,
        "KL_rev_problem_macro": kr_pm,
        "kappa_secant_tok_weighted": float(2.0 * kf_tw / denom),
        "kappa_secant_problem_macro": float(2.0 * kf_pm / denom),
        "per_problem_KL_fwd": fwd.tolist(),
        "per_problem_KL_rev": rev.tolist(),
    }


# ---------------------------------------------------------------------------
# 7. Mandatory Stage 1C Precision Gates (Central FD-KL + Reverse Autograd)
# ---------------------------------------------------------------------------

def run_crossfam_stage1c_precision_gates(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    test_tangents: Mapping[str, Mapping[Tuple[int, str], torch.Tensor]],
    device: torch.device,
    pad_token_id: int = 0,
    eps_grid: Union[Sequence[float], Mapping[str, Sequence[float]]] = DEFAULT_FD_EPS_GRID,
    fd_rel_tol: float = 1e-3,
    plateau_tol: float = 0.01,
    check_plateau: bool = True,
    autograd_rel_tol: float = 1e-3,
    diag_rel_tol: float = 1e-4,
    n_autograd_prefixes: int = 12,
    probe_layers: Optional[Sequence[int]] = None,
    n_diag_tokens: int = 4,
    abort_on_fail: bool = True,
) -> Dict[str, Any]:
    """Mandatory per-anchor Stage 1C precision gates (aborts loudly on failure!):
      1. Central FD-KL `(KL(p0||p+e) + KL(p0||p-e)) / e^2` vs `fwAD` exact `kappa_true`
         across all provided test directions (`rel_err < fd_rel_tol` AND `< 1%` adjacent-eps
         plateau check!).
      2. Hook-streamed reverse-mode autograd `grad · v_hat` vs `fwAD` `dl_seq` on exact
         single-token prefixes (`v_primary` kept on CPU, `param.grad = None` inside
         `register_post_accumulate_grad_hook` -> `~39 GB` peak GPU VRAM!), PLUS a
         corrupted-tangent negative check that MUST fail parity (proving non-vacuousness!).
      3. Exact reverse-mode autograd diagonal Fisher accumulator parity: compares standalone
         reverse-autograd per-neuron `mean(sum_c g_i^2)` on a mini-batch directly against our
         Stage 2 `compute_f_exact_tok_fp32` accumulator (`rel_err < diag_rel_tol = 1e-4`).
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    val_seqs = list(sequences[: min(len(sequences), 4)])
    if not val_seqs or not test_tangents:
        raise ValueError("Need non-empty sequences and test_tangents for Stage 1C precision gates")

    # Gate 1: Central FD-KL vs fwAD + <1% adjacent-eps plateau check across every test direction
    fd_reports: Dict[str, Any] = {}
    all_fd_passed = True
    for name, tan_raw in test_tangents.items():
        v_hat, _ = unit_normalize_tangent_dict_fp64(tan_raw, device=device, in_place=False)
        jvp_ref = evaluate_tangent_jvp_corpus(
            model, adapter, val_seqs, v_hat, device=device, pad_token_id=pad_token_id, max_batch_size=1
        )
        k_jvp = float(jvp_ref["kappa_true_tok_weighted"])
        eps_seq = list(eps_grid[name]) if isinstance(eps_grid, Mapping) else list(eps_grid)
        grid_rows: List[Dict[str, float]] = []
        k_fds: List[float] = []
        for eps_v in eps_seq:
            sp = compute_finite_step_secant_kl(
                model, adapter, val_seqs, v_hat, device=device, pad_token_id=pad_token_id, max_batch_size=1, scale=+float(eps_v)
            )
            sm = compute_finite_step_secant_kl(
                model, adapter, val_seqs, v_hat, device=device, pad_token_id=pad_token_id, max_batch_size=1, scale=-float(eps_v)
            )
            k_fd = (float(sp["KL_fwd_tok_weighted"]) + float(sm["KL_fwd_tok_weighted"])) / (float(eps_v) ** 2)
            rel_err = abs(k_fd - k_jvp) / max(abs(k_jvp), 1e-12)
            k_fds.append(k_fd)
            grid_rows.append({
                "eps": float(eps_v),
                "kl_pos": float(sp["KL_fwd_tok_weighted"]),
                "kl_neg": float(sm["KL_fwd_tok_weighted"]),
                "kappa_fd": float(k_fd),
                "rel_err": float(rel_err),
            })
        del v_hat
        _empty_cuda_cache(device)

        min_rel = float(min(r["rel_err"] for r in grid_rows))
        adj_diffs: List[float] = []
        for idx in range(len(k_fds) - 1):
            denom = max(abs(k_fds[idx]), abs(k_fds[idx + 1]), 1e-12)
            adj_diffs.append(float(abs(k_fds[idx] - k_fds[idx + 1]) / denom))
        min_adj_diff = float(min(adj_diffs)) if adj_diffs else 0.0
        plateau_ok = (min_adj_diff < float(plateau_tol)) if (check_plateau and len(k_fds) >= 2) else True
        passed_dir = (
            math.isfinite(k_jvp)
            and (k_jvp > 0.0)
            and math.isfinite(min_rel)
            and (min_rel < float(fd_rel_tol))
            and plateau_ok
        )
        all_fd_passed = all_fd_passed and passed_dir
        fd_reports[name] = {
            "kappa_jvp": k_jvp,
            "min_rel_err": min_rel,
            "fd_rel_tol": float(fd_rel_tol),
            "min_adjacent_eps_rel_diff": min_adj_diff,
            "plateau_tol": float(plateau_tol),
            "plateau_passed": bool(plateau_ok),
            "passed": bool(passed_dir),
            "grid": grid_rows,
        }

    # Gate 2: Hook-streamed reverse-mode autograd directional parity vs fwAD (v_primary on CPU!)
    primary_name = next(iter(test_tangents.keys()))
    v_primary_cpu, _ = unit_normalize_tangent_dict_fp64(
        test_tangents[primary_name], device=torch.device("cpu"), in_place=False
    )

    single_tok_cases: List[Tuple[Tuple[int, ...], int]] = []
    for seq in sequences:
        p_i = int(seq.prompt_len)
        for off in range(int(seq.scored_len)):
            s_pos = p_i + off
            single_tok_cases.append((seq.token_ids[:s_pos], int(seq.token_ids[s_pos])))
            if len(single_tok_cases) >= int(n_autograd_prefixes):
                break
        if len(single_tok_cases) >= int(n_autograd_prefixes):
            break

    # Precompute fwAD JVP on all single-token prefixes ONCE, then free GPU tangent BEFORE backward!
    sp_list = [
        FrozenCorpusSequence(f"ag_{idx}", pref_ids + (tgt_id,), prompt_len=len(pref_ids), scored_len=1)
        for idx, (pref_ids, tgt_id) in enumerate(single_tok_cases)
    ]
    v_primary_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in v_primary_cpu.items()}
    jvp_all = evaluate_tangent_jvp_corpus(
        model, adapter, sp_list, v_primary_gpu, device=device, pad_token_id=pad_token_id,
        max_batch_size=1, lm_head_chunk=1,
    )
    dl_jvp_list = [float(x) for x in jvp_all["per_problem"]["dl_seq"]]
    ke_jvp_list = [float(x) for x in jvp_all["per_problem"]["kappa_emp_tok"]]
    del v_primary_gpu
    _empty_cuda_cache(device)

    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    active_params: Dict[Tuple[int, str], nn.Parameter] = {}
    for (li, proj) in v_primary_cpu.keys():
        param = getattr(adapter.layers[int(li)].mlp, str(proj)).weight
        param.requires_grad_(True)
        active_params[(int(li), str(proj))] = param

    hook_state: Dict[str, Any] = {"dl_ag": 0.0, "grad_norm_sq": 0.0, "seen": 0}
    grad_handles: List[Any] = []
    for k_key, param in active_params.items():
        def _make_post_acc_hook(key_ref: Tuple[int, str]):
            def _hook(p_ref: nn.Parameter) -> None:
                if p_ref.grad is None:
                    return
                with torch.no_grad():
                    g64 = p_ref.grad.detach().to(torch.float64)
                    v64 = v_primary_cpu[key_ref].to(device=g64.device, dtype=torch.float64)
                    hook_state["dl_ag"] += float(torch.sum(g64 * v64).item())
                    hook_state["grad_norm_sq"] += float(torch.sum(g64 * g64).item())
                    hook_state["seen"] += 1
                    p_ref.grad = None
            return _hook

        grad_handles.append(param.register_post_accumulate_grad_hook(_make_post_acc_hook(k_key)))

    max_ag_rel_err = 0.0
    max_emp_fisher_rel_err = 0.0
    max_abs_dl_ag = 0.0
    best_sig_idx = 0
    ag_samples: List[Dict[str, float]] = []
    try:
        for idx, (pref_ids, tgt_id) in enumerate(single_tok_cases):
            dl_jvp = dl_jvp_list[idx]
            ke_jvp = ke_jvp_list[idx]
            hook_state["dl_ag"] = 0.0
            hook_state["grad_norm_sq"] = 0.0
            hook_state["seen"] = 0
            for param in active_params.values():
                param.grad = None

            pref_t = torch.tensor([pref_ids], dtype=torch.long, device=device)
            tgt_t = torch.tensor([tgt_id], dtype=torch.long, device=device)
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=pref_t, **kw)
                h_t = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits64 = lm_head(h_t[:, -1, :]).to(torch.float64)
                loss = F.cross_entropy(logits64, tgt_t, reduction="sum")
                loss.backward()

            assert hook_state["seen"] == len(active_params), (
                f"Post-accumulate grad hook saw {hook_state['seen']}/{len(active_params)} params!"
            )
            dl_ag = float(hook_state["dl_ag"])
            grad_norm_sq = float(hook_state["grad_norm_sq"])
            grad_norm = math.sqrt(max(grad_norm_sq, 0.0))
            if abs(dl_ag) > max_abs_dl_ag:
                max_abs_dl_ag = abs(dl_ag)
                best_sig_idx = idx

            eff_denom = max(abs(dl_ag), 1e-6, 1e-3 * grad_norm)
            rel_err = abs(dl_jvp - dl_ag) / eff_denom
            raw_rel_err = abs(dl_jvp - dl_ag) / max(abs(dl_ag), 1e-12)
            ke_ag = dl_ag * dl_ag
            ke_denom = max(abs(ke_ag), 1e-10, 1e-6 * grad_norm_sq)
            ke_rel_err = abs(ke_jvp - ke_ag) / ke_denom
            max_ag_rel_err = max(max_ag_rel_err, rel_err)
            max_emp_fisher_rel_err = max(max_emp_fisher_rel_err, ke_rel_err)
            ag_samples.append({
                "prefix_len": int(len(pref_ids)),
                "dl_jvp": dl_jvp,
                "dl_autograd": dl_ag,
                "grad_norm": grad_norm,
                "raw_rel_err": float(raw_rel_err),
                "rel_err": float(rel_err),
                "ke_jvp": ke_jvp,
                "ke_autograd": ke_ag,
                "ke_rel_err": float(ke_rel_err),
            })
    finally:
        for h in grad_handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        _empty_cuda_cache(device)

    # Corrupted-tangent negative check: negate v_primary on highest-signal prefix -> MUST fail parity!
    best_sample = ag_samples[best_sig_idx]
    v_corrupt_gpu = {k: (-v).to(device=device, dtype=torch.float32) for k, v in v_primary_cpu.items()}
    jvp_corrupt = evaluate_tangent_jvp_corpus(
        model, adapter, [sp_list[best_sig_idx]], v_corrupt_gpu, device=device,
        pad_token_id=pad_token_id, max_batch_size=1, lm_head_chunk=1,
    )
    del v_corrupt_gpu
    _empty_cuda_cache(device)
    dl_corrupt = float(jvp_corrupt["dl_seq_problem_macro"])
    dl_ag_best = float(best_sample["dl_autograd"])
    corrupt_denom = max(abs(dl_ag_best), 1e-6, 1e-3 * float(best_sample["grad_norm"]))
    corrupt_rel_err = abs(dl_corrupt - dl_ag_best) / corrupt_denom
    corrupt_detected = bool(
        math.isfinite(corrupt_rel_err)
        and (max_abs_dl_ag > 0.0)
        and (corrupt_rel_err > max(10.0 * float(autograd_rel_tol), 0.1))
    )

    ag_passed = (
        (max_abs_dl_ag > 0.0)
        and math.isfinite(max_ag_rel_err)
        and math.isfinite(max_emp_fisher_rel_err)
        and (max_ag_rel_err < float(autograd_rel_tol))
        and (max_emp_fisher_rel_err < float(autograd_rel_tol))
        and corrupt_detected
    )

    # Gate 3: Exact Reverse-Autograd Diagonal Fisher Accumulator Parity (Codex P1!)
    # Compare standalone reverse-autograd per-neuron sum(g_i^2) directly against compute_f_exact_tok_fp32!
    if probe_layers is not None:
        diag_layers = sorted(set(int(l) for l in probe_layers))
    else:
        avail_layers = sorted({int(k[0]) for k in v_primary_cpu.keys()})
        diag_layers = avail_layers[: min(len(avail_layers), 2)]

    diag_positions: List[Tuple[int, int]] = []
    for s_idx, seq in enumerate(val_seqs):
        p_i = int(seq.prompt_len)
        for off in range(int(seq.scored_len)):
            diag_positions.append((s_idx, p_i + off))
            if len(diag_positions) >= max(2, int(n_diag_tokens)):
                break
        if len(diag_positions) >= max(2, int(n_diag_tokens)):
            break

    # Standalone vanilla reverse-autograd reference (independent of Stage 2 hook accumulator)
    ref_diag: Dict[int, Dict[str, np.ndarray]] = {}
    for l in diag_layers:
        d_mlp_l = int(getattr(adapter.layers[l].mlp, "gate_proj").weight.shape[0])
        ref_diag[l] = {p: np.zeros(d_mlp_l, dtype=np.float64) for p in PROJECTIONS}

    ref_params = _enable_probe_mlp_grads_only(model, adapter, diag_layers)
    try:
        for s_idx, target_pos in diag_positions:
            seq = val_seqs[s_idx]
            pref_t = torch.tensor([seq.token_ids[:target_pos]], dtype=torch.long, device=device)
            tgt_t = torch.tensor([seq.token_ids[target_pos]], dtype=torch.long, device=device)
            for l in diag_layers:
                for param in ref_params[l].values():
                    param.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=pref_t, **kw)
                h_t = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits64 = lm_head(h_t[:, -1, :]).to(torch.float64)
                loss = F.cross_entropy(logits64, tgt_t, reduction="sum")
                loss.backward()
            with torch.no_grad():
                for l in diag_layers:
                    for pn, param in ref_params[l].items():
                        assert param.grad is not None
                        g64 = param.grad.detach().to(torch.float64)
                        rdim = 1 if pn in ("gate_proj", "up_proj") else 0
                        ref_diag[l][pn] += g64.pow(2).sum(dim=rdim).cpu().numpy()
                        param.grad = None
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        _empty_cuda_cache(device)

    n_dp = float(max(len(diag_positions), 1))
    for l in diag_layers:
        for pn in PROJECTIONS:
            ref_diag[l][pn] /= n_dp
        ref_diag[l]["total"] = ref_diag[l]["gate_proj"] + ref_diag[l]["up_proj"] + ref_diag[l]["down_proj"]

    # Run our Stage 2 diagonal Fisher accumulator on the EXACT same positions!
    s2_est, _ = compute_f_exact_tok_fp32(
        model, adapter, val_seqs, diag_layers, device=device,
        target_tokens=len(diag_positions), seed=0, explicit_positions=diag_positions,
    )
    s2_neuron = param_fisher_to_neuron_fisher(s2_est["full"])
    max_diag_rel_err = 0.0
    max_diag_ref_val = 0.0
    all_diag_finite = True
    diag_by_layer: Dict[str, Dict[str, float]] = {}
    for l in diag_layers:
        diag_by_layer[f"L{l}"] = {}
        for scope in PROJECTIONS + ("total",):
            ref_v = ref_diag[l][scope]
            got_v = s2_neuron[l][scope]
            if (not np.all(np.isfinite(ref_v))) or (not np.all(np.isfinite(got_v))):
                all_diag_finite = False
                diag_by_layer[f"L{l}"][scope] = float("nan")
                max_diag_rel_err = float("nan")
                continue
            ref_max = float(np.max(np.abs(ref_v))) if ref_v.size else 0.0
            max_diag_ref_val = max(max_diag_ref_val, ref_max)
            rel = float(np.max(np.abs(got_v - ref_v)) / max(ref_max, 1e-12)) if ref_v.size else 0.0
            if not math.isfinite(rel):
                all_diag_finite = False
                max_diag_rel_err = float("nan")
            elif math.isfinite(max_diag_rel_err):
                max_diag_rel_err = max(max_diag_rel_err, rel)
            diag_by_layer[f"L{l}"][scope] = rel

    diag_passed = (
        all_diag_finite
        and math.isfinite(max_diag_rel_err)
        and (max_diag_ref_val > 0.0)
        and (max_diag_rel_err < float(diag_rel_tol))
    )

    all_passed = bool(all_fd_passed and ag_passed and diag_passed)
    report = {
        "all_passed": all_passed,
        "central_fd_kl_vs_fwad": {
            "all_directions_passed": bool(all_fd_passed),
            "fd_rel_tol": float(fd_rel_tol),
            "plateau_tol": float(plateau_tol),
            "by_direction": fd_reports,
        },
        "reverse_autograd_vs_fwad": {
            "direction_checked": primary_name,
            "n_prefixes": int(len(single_tok_cases)),
            "max_abs_dl_autograd": float(max_abs_dl_ag),
            "max_dl_rel_err": float(max_ag_rel_err),
            "max_emp_fisher_rel_err": float(max_emp_fisher_rel_err),
            "autograd_rel_tol": float(autograd_rel_tol),
            "corrupted_tangent_negative_check": {
                "prefix_idx": int(best_sig_idx),
                "dl_autograd": float(dl_ag_best),
                "dl_corrupted_jvp": float(dl_corrupt),
                "corrupted_rel_err": float(corrupt_rel_err),
                "corruption_detected": bool(corrupt_detected),
            },
            "passed": bool(ag_passed),
            "samples": ag_samples,
        },
        "diagonal_fisher_accumulator_parity": {
            "checked_layers": diag_layers,
            "n_tokens": int(len(diag_positions)),
            "max_ref_val": float(max_diag_ref_val),
            "max_rel_err": float(max_diag_rel_err),
            "diag_rel_tol": float(diag_rel_tol),
            "by_layer": diag_by_layer,
            "passed": bool(diag_passed),
        },
    }
    if abort_on_fail and not all_passed:
        raise AssertionError(
            f"Stage 1C Precision Gate FAILED — ABORTING!\n{json.dumps(sanitize_json(report), indent=2)}"
        )
    return report


# ---------------------------------------------------------------------------
# 8. Pure-FP32 Diagonal Fisher Engine (`M=512` WikiText + Per-Projection `rho_diag`)
# ---------------------------------------------------------------------------

def select_stratified_target_positions(
    sequences: Sequence[FrozenCorpusSequence],
    total_target_tokens: int,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Deterministically select ~`total_target_tokens` stratified target positions `(seq_idx, target_pos)`."""
    n_seqs = len(sequences)
    if n_seqs == 0:
        raise ValueError("Cannot select target positions from empty sequence list")
    per_seq = max(1, int(math.ceil(float(total_target_tokens) / float(n_seqs))))
    rng = np.random.default_rng(int(seed))
    selected: List[Tuple[int, int]] = []
    for seq_idx, seq in enumerate(sequences):
        s0 = int(seq.prompt_len)
        s1 = int(seq.prompt_len) + int(seq.scored_len)
        n_valid = s1 - s0
        if n_valid <= 0:
            raise ValueError(f"Sequence {seq.problem_id} has zero valid target tokens")
        k = min(per_seq, n_valid)
        edges = np.linspace(s0, s1, k + 1, dtype=np.int64)
        chosen: List[int] = []
        for i in range(k):
            lo = int(edges[i])
            hi = max(lo + 1, int(edges[i + 1]))
            chosen.append(int(rng.integers(lo, hi)))
        for pos in sorted(set(chosen)):
            selected.append((seq_idx, pos))
    return selected


def _enable_probe_mlp_grads_only(
    model: nn.Module,
    adapter: MLPAdapter,
    probe_layers: Sequence[int],
) -> Dict[int, Dict[str, nn.Parameter]]:
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    probe_params: Dict[int, Dict[str, nn.Parameter]] = {}
    for l in probe_layers:
        li = int(l)
        mlp = adapter.layers[li].mlp
        probe_params[li] = {}
        for p_name in PROJECTIONS:
            param = getattr(mlp, p_name).weight
            param.requires_grad_(True)
            probe_params[li][p_name] = param
    return probe_params


def _init_neuron_half_accum(
    probe_params: Mapping[int, Mapping[str, nn.Parameter]],
    device: torch.device,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
    """Allocate 1D per-neuron `fp64` Fisher accumulators (`~11 MB` total vs `58.7 GB` 2D!)."""
    ha: Dict[int, Dict[str, torch.Tensor]] = {}
    hb: Dict[int, Dict[str, torch.Tensor]] = {}
    for l, pd in probe_params.items():
        d_mlp = int(pd["gate_proj"].shape[0])
        ha[l] = {p: torch.zeros(d_mlp, dtype=torch.float64, device=device) for p in PROJECTIONS}
        hb[l] = {p: torch.zeros(d_mlp, dtype=torch.float64, device=device) for p in PROJECTIONS}
    return ha, hb


def _finalize_neuron_half_accum(
    ha: Mapping[int, Mapping[str, torch.Tensor]],
    hb: Mapping[int, Mapping[str, torch.Tensor]],
    ca: float,
    cb: float,
) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """Finalize 1D per-neuron `fp64` Fisher arrays across `full`, `half_A`, and `half_B`."""
    da, db, dall = max(float(ca), 1.0), max(float(cb), 1.0), max(float(ca + cb), 1.0)
    full_o: Dict[int, Dict[str, np.ndarray]] = {}
    a_o: Dict[int, Dict[str, np.ndarray]] = {}
    b_o: Dict[int, Dict[str, np.ndarray]] = {}
    for l in sorted(ha.keys()):
        li = int(l)
        full_o[li], a_o[li], b_o[li] = {}, {}, {}
        for p in PROJECTIONS:
            sa = ha[l][p].detach().to(device="cpu", dtype=torch.float64).numpy()
            sb = hb[l][p].detach().to(device="cpu", dtype=torch.float64).numpy()
            a_o[li][p] = (sa / da).astype(np.float64, copy=True)
            b_o[li][p] = (sb / db).astype(np.float64, copy=True)
            full_o[li][p] = ((sa + sb) / dall).astype(np.float64, copy=True)
        for d_out in (a_o[li], b_o[li], full_o[li]):
            d_out["total"] = d_out["gate_proj"] + d_out["up_proj"] + d_out["down_proj"]
    return {"full": full_o, "half_A": a_o, "half_B": b_o}


def param_fisher_to_neuron_fisher(
    param_fisher: Mapping[int, Mapping[str, Any]],
) -> Dict[int, Dict[str, np.ndarray]]:
    """Convert EITHER already-reduced 1D per-neuron Fisher OR legacy 2D param Fisher to 1D `fp64` arrays."""
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for l in sorted(param_fisher.keys()):
        li = int(l)
        entry = param_fisher[l]
        g_raw = entry["gate_proj"]
        if isinstance(g_raw, np.ndarray) and g_raw.ndim == 1:
            fg = np.asarray(entry["gate_proj"], dtype=np.float64).copy()
            fu = np.asarray(entry["up_proj"], dtype=np.float64).copy()
            fd = np.asarray(entry["down_proj"], dtype=np.float64).copy()
        elif isinstance(g_raw, torch.Tensor) and g_raw.ndim == 1:
            fg = entry["gate_proj"].detach().to(torch.float64).cpu().numpy().copy()
            fu = entry["up_proj"].detach().to(torch.float64).cpu().numpy().copy()
            fd = entry["down_proj"].detach().to(torch.float64).cpu().numpy().copy()
        else:
            fg = entry["gate_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
            fu = entry["up_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
            fd = entry["down_proj"].detach().to(torch.float64).sum(dim=0).cpu().numpy()
        out[li] = {
            "gate_proj": fg,
            "up_proj": fu,
            "down_proj": fd,
            "total": fg + fu + fd,
        }
    return out


def compute_neuron_sq_norms(tensors_by_proj: Mapping[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    g2 = tensors_by_proj["gate_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    u2 = tensors_by_proj["up_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    d2 = tensors_by_proj["down_proj"].detach().to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
    return {"gate_proj": g2, "up_proj": u2, "down_proj": d2, "total": g2 + u2 + d2}


def compute_f_exact_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    probe_layers: Sequence[int],
    device: torch.device,
    target_tokens: int = DEFAULT_WIKITEXT_FISHER_TOKENS,
    seed: int = 42,
    explicit_positions: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Dict[str, Dict[int, Dict[str, np.ndarray]]], Dict[str, Any]]:
    """Exact prefix-sliced `B=1` single-token empirical diagonal Fisher (`F_exact_tok`).

    Streams `g^2` directly into 1D per-neuron `fp64` vectors via `register_post_accumulate_grad_hook`
    and clears `param.grad = None` per weight (`~37 GB` peak GPU VRAM, `~2 MB` RAM/disk per shard!).
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    layers = [int(l) for l in probe_layers]
    probe_params = _enable_probe_mlp_grads_only(model, adapter, layers)
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    positions = (
        [(int(si), int(tp)) for si, tp in explicit_positions]
        if explicit_positions is not None
        else select_stratified_target_positions(sequences, total_target_tokens=target_tokens, seed=seed)
    )
    ha, hb = _init_neuron_half_accum(probe_params, device)
    active_acc: Dict[str, Any] = {"target": ha}
    grad_handles: List[Any] = []
    for l in layers:
        for pn, param in probe_params[l].items():
            rdim = 1 if pn in ("gate_proj", "up_proj") else 0

            def _make_hook(l_ref: int, p_name: str, red_dim: int):
                def _hook(p_ref: nn.Parameter) -> None:
                    if p_ref.grad is None:
                        return
                    with torch.no_grad():
                        g64 = p_ref.grad.detach().to(torch.float64)
                        active_acc["target"][l_ref][p_name].add_(g64.pow(2).sum(dim=red_dim))
                        p_ref.grad = None
                return _hook

            grad_handles.append(param.register_post_accumulate_grad_hook(_make_hook(l, pn, rdim)))

    ca = cb = 0
    nll_sum = 0.0
    try:
        for seq_idx, target_pos in positions:
            seq = sequences[int(seq_idx)]
            s = int(target_pos)
            prefix = torch.tensor([seq.token_ids[:s]], dtype=torch.long, device=device)
            target = torch.tensor([seq.token_ids[s]], dtype=torch.long, device=device)
            if int(seq_idx) % 2 == 0:
                active_acc["target"] = ha
                ca += 1
            else:
                active_acc["target"] = hb
                cb += 1
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=prefix, **kw)
                h = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits_s = lm_head(h[:, -1, :]).to(torch.float64)
                loss = F.cross_entropy(logits_s, target, reduction="sum")
                loss.backward()
            nll_sum += float(loss.detach().item())
    finally:
        for h in grad_handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    est = _finalize_neuron_half_accum(ha, hb, ca, cb)
    del ha, hb
    _empty_cuda_cache(device)
    return est, {
        "estimator": "F_exact_tok",
        "representation": "1d_per_neuron_fp64",
        "requested_tokens": int(target_tokens),
        "n_tokens_total": int(ca + cb),
        "n_tokens_half_A": int(ca),
        "n_tokens_half_B": int(cb),
        "mean_nll": float(nll_sum / max(ca + cb, 1)),
    }


def compute_f_true_sampled_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[FrozenCorpusSequence],
    probe_layers: Sequence[int],
    device: torch.device,
    target_tokens: int = DEFAULT_WIKITEXT_FISHER_TOKENS,
    seed: int = 43,
    explicit_positions: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Dict[str, Dict[int, Dict[str, np.ndarray]]], Dict[str, Any]]:
    """Exact prefix-sliced `B=1` single-token model-sampled diagonal Fisher (`F_true_sampled_tok`).

    Streams `g^2` directly into 1D per-neuron `fp64` vectors via `register_post_accumulate_grad_hook`
    and clears `param.grad = None` per weight.
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    layers = [int(l) for l in probe_layers]
    probe_params = _enable_probe_mlp_grads_only(model, adapter, layers)
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    positions = (
        [(int(si), int(tp)) for si, tp in explicit_positions]
        if explicit_positions is not None
        else select_stratified_target_positions(sequences, total_target_tokens=target_tokens, seed=seed)
    )
    ha, hb = _init_neuron_half_accum(probe_params, device)
    active_acc: Dict[str, Any] = {"target": ha}
    grad_handles: List[Any] = []
    for l in layers:
        for pn, param in probe_params[l].items():
            rdim = 1 if pn in ("gate_proj", "up_proj") else 0

            def _make_hook(l_ref: int, p_name: str, red_dim: int):
                def _hook(p_ref: nn.Parameter) -> None:
                    if p_ref.grad is None:
                        return
                    with torch.no_grad():
                        g64 = p_ref.grad.detach().to(torch.float64)
                        active_acc["target"][l_ref][p_name].add_(g64.pow(2).sum(dim=red_dim))
                        p_ref.grad = None
                return _hook

            grad_handles.append(param.register_post_accumulate_grad_hook(_make_hook(l, pn, rdim)))

    ca = cb = 0
    nll_sum = 0.0
    try:
        for seq_idx, target_pos in positions:
            seq = sequences[int(seq_idx)]
            s = int(target_pos)
            prefix = torch.tensor([seq.token_ids[:s]], dtype=torch.long, device=device)
            if int(seq_idx) % 2 == 0:
                active_acc["target"] = ha
                ca += 1
            else:
                active_acc["target"] = hb
                cb += 1
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=prefix, **kw)
                h = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits_s = lm_head(h[:, -1, :]).to(torch.float64)
                probs_cpu = F.softmax(logits_s.detach().to(device="cpu", dtype=torch.float64), dim=-1).clamp_min(0.0)
                probs_cpu = (probs_cpu / probs_cpu.sum(dim=-1, keepdim=True)).to(torch.float32)
                gen = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(seq_idx) + 31 * s)
                y_tilde = torch.tensor([int(torch.multinomial(probs_cpu, num_samples=1, generator=gen).item())], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits_s, y_tilde, reduction="sum")
                loss.backward()
            nll_sum += float(loss.detach().item())
    finally:
        for h in grad_handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    est = _finalize_neuron_half_accum(ha, hb, ca, cb)
    del ha, hb
    _empty_cuda_cache(device)
    return est, {
        "estimator": "F_true_sampled_tok",
        "representation": "1d_per_neuron_fp64",
        "requested_tokens": int(target_tokens),
        "n_tokens_total": int(ca + cb),
        "n_tokens_half_A": int(ca),
        "n_tokens_half_B": int(cb),
        "mean_sampled_nll": float(nll_sum / max(ca + cb, 1)),
    }


def evaluate_diagonal_fisher_alignment(
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]]],
    w_pre_probe: Mapping[int, Mapping[str, torch.Tensor]],
    dw_probe: Mapping[int, Mapping[str, torch.Tensor]],
    probe_layers: Sequence[int],
    use_bf16_nulls: bool,
    k_null: int = 10,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    r_sb_threshold: float = DEFAULT_R_SB_THRESHOLD,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Compute diagonal Fisher reliability (`r_SB >= 0.75`) AND alignment `rho_diag` + `delta_rho`.

    Reports globally (`total`) AND per-projection (`gate_proj`, `up_proj`, `down_proj`):
      - `rho_diag` = `Spearman(F_diag_neuron, ||DeltaW_neuron||^2)`
      - `rho_diag_null_A`, `rho_diag_null_B` (using BF16-rounded nulls when `use_bf16_nulls=True`
        or continuous nulls when `use_bf16_nulls=False`, e.g., primary native-F32 `SimpleRL-Zoo`!)
      - Explicit null-subtracted `delta_rho = rho_diag - rho_diag_null_A_mean` (and vs Model B)
      - Base-norm-controlled partial Spearman `rho_diag_given_W`
      - Domain-specific partial Spearman `rho(F_math, dW^2 | F_wiki, ||W_pre||^2)`
    """
    layers = [int(l) for l in probe_layers]
    w_norms = {l: compute_neuron_sq_norms(w_pre_probe[l]) for l in layers}
    dw_norms = {l: compute_neuron_sq_norms(dw_probe[l]) for l in layers}

    # Build K null draws per layer & projection
    null_a_by_l: Dict[int, Dict[str, np.ndarray]] = {}
    null_b_by_l: Dict[int, Dict[str, np.ndarray]] = {}
    for l_idx, l in enumerate(layers):
        d_mlp = int(w_pre_probe[l]["gate_proj"].shape[0])
        null_a_by_l[l] = {p: np.zeros((k_null, d_mlp), dtype=np.float64) for p in PROJECTIONS + ("total",)}
        null_b_by_l[l] = {p: np.zeros((k_null, d_mlp), dtype=np.float64) for p in PROJECTIONS + ("total",)}
        for p_idx, p_name in enumerate(PROJECTIONS):
            wa_d = w_pre_probe[l][p_name].to(device=device, dtype=torch.float32)
            dw_d = dw_probe[l][p_name].to(device=device, dtype=torch.float32)
            n_axis: Literal[0, 1] = 1 if p_name == "down_proj" else 0
            norm_dim = 1 if n_axis == 0 else 0
            tgt_frob = float(torch.linalg.norm(dw_d.to(torch.float64)).item())
            tgt_nn = torch.linalg.norm(dw_d.to(torch.float64), dim=norm_dim).to(torch.float32)
            for k in range(k_null):
                ga = torch.Generator(device="cpu").manual_seed(seed + 101003 + 997 * l_idx + 73 * p_idx + 13 * k)
                za = torch.randn(wa_d.shape, generator=ga, dtype=torch.float32).to(device)
                if use_bf16_nulls:
                    dwa, _ = fit_model_a_global_bf16_null(wa_d, tgt_frob, za, n_steps=bisect_steps)
                else:
                    zn = float(torch.linalg.norm(za.to(torch.float64)).item())
                    dwa = za * (tgt_frob / max(zn, 1e-30))
                sq_a = dwa.to(torch.float64).pow(2).sum(dim=norm_dim).cpu().numpy()
                null_a_by_l[l][p_name][k] = sq_a
                null_a_by_l[l]["total"][k] += sq_a

                gb = torch.Generator(device="cpu").manual_seed(seed + 202001 + 997 * l_idx + 73 * p_idx + 17 * k)
                zb = torch.randn(wa_d.shape, generator=gb, dtype=torch.float32).to(device)
                if use_bf16_nulls:
                    dwb, _ = fit_model_b_per_neuron_bf16_null(wa_d, tgt_nn, zb, neuron_axis=n_axis, n_steps=bisect_steps)
                else:
                    zrn = torch.linalg.norm(zb.to(torch.float64), dim=norm_dim).clamp_min(1e-30)
                    sc = torch.where(tgt_nn.to(torch.float64) > 0.0, tgt_nn.to(torch.float64) / zrn, torch.zeros_like(zrn))
                    dwb = (zb.to(torch.float64) * sc.unsqueeze(norm_dim)).to(torch.float32)
                sq_b = dwb.to(torch.float64).pow(2).sum(dim=norm_dim).cpu().numpy()
                null_b_by_l[l][p_name][k] = sq_b
                null_b_by_l[l]["total"][k] += sq_b

    corpora_names = list(fisher_by_corpus.keys())
    est_names = list(fisher_by_corpus[corpora_names[0]].keys())

    neuron_maps: Dict[str, Dict[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]]] = {}
    reliability_out: Dict[str, Dict[str, Any]] = {}
    for cn in corpora_names:
        neuron_maps[cn] = {}
        reliability_out[cn] = {}
        for en in est_names:
            nf = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["full"])
            na = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["half_A"])
            nb = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["half_B"])
            neuron_maps[cn][en] = {"full": nf, "half_A": na, "half_B": nb}
            reliability_out[cn][en] = split_half_spearman_brown_reliability(
                {l: na[l]["total"] for l in layers},
                {l: nb[l]["total"] for l in layers},
                r_sb_threshold=r_sb_threshold,
            )

    wiki_key = (
        "wikitext_fisher_m1024"
        if "wikitext_fisher_m1024" in corpora_names
        else (
            "wikitext_fisher_m512"
            if "wikitext_fisher_m512" in corpora_names
            else ("wikitext_matched" if "wikitext_matched" in corpora_names else None)
        )
    )

    by_estimator: Dict[str, Any] = {}
    for en in est_names:
        per_corpus: Dict[str, Any] = {}
        for cn in corpora_names:
            by_scope: Dict[str, Any] = {}
            for scope in ("total",) + PROJECTIONS:
                obs_raw, obs_pnorm = [], []
                ma_raw_k = [[] for _ in range(k_null)]
                mb_raw_k = [[] for _ in range(k_null)]
                ma_pnorm_k = [[] for _ in range(k_null)]
                for l in layers:
                    fv = neuron_maps[cn][en]["full"][l][scope]
                    wv = w_norms[l][scope]
                    dv = dw_norms[l][scope]
                    obs_raw.append(float(spearman_fp64(fv, dv)["rho"]))
                    obs_pnorm.append(float(partial_spearman_ols_fp64(fv, dv, [wv])["rho"]))
                    for k in range(k_null):
                        ma_raw_k[k].append(float(spearman_fp64(fv, null_a_by_l[l][scope][k])["rho"]))
                        mb_raw_k[k].append(float(spearman_fp64(fv, null_b_by_l[l][scope][k])["rho"]))
                        ma_pnorm_k[k].append(float(partial_spearman_ols_fp64(fv, null_a_by_l[l][scope][k], [wv])["rho"]))
                rho_obs = float(np.mean(obs_raw))
                rho_pnorm = float(np.mean(obs_pnorm))
                ma_sum = summarize_k_draws([float(np.mean(x)) for x in ma_raw_k])
                mb_sum = summarize_k_draws([float(np.mean(x)) for x in mb_raw_k])
                ma_pn_sum = summarize_k_draws([float(np.mean(x)) for x in ma_pnorm_k])
                null_a_mean = float(ma_sum["mean"]) if ma_sum["mean"] is not None else 0.0
                null_b_mean = float(mb_sum["mean"]) if mb_sum["mean"] is not None else 0.0
                null_a_pn = float(ma_pn_sum["mean"]) if ma_pn_sum["mean"] is not None else 0.0
                by_scope[scope] = {
                    "rho_diag": rho_obs,
                    "rho_diag_null_A": ma_sum,
                    "rho_diag_null_B": mb_sum,
                    "delta_rho_vs_null_A": float(rho_obs - null_a_mean),
                    "delta_rho_vs_null_B": float(rho_obs - null_b_mean),
                    "rho_diag_given_W": rho_pnorm,
                    "rho_diag_given_W_null_A": ma_pn_sum,
                    "delta_rho_given_W_vs_null_A": float(rho_pnorm - null_a_pn),
                }
            per_corpus[cn] = {
                "reliability_status": reliability_out[cn][en]["reliability_status"],
                "r_SB": reliability_out[cn][en]["SB_of_mean_layer_r_half"],
                "global": by_scope["total"],
                "per_projection": {p: by_scope[p] for p in PROJECTIONS},
            }

        domain_partial: Dict[str, Any] = {}
        if wiki_key is not None:
            for m_corp in ("math_anchor_gen", "math_human_gold"):
                if m_corp not in corpora_names:
                    continue
                obs_m_gw, obs_w_gm = [], []
                ma_m_k = [[] for _ in range(k_null)]
                for l in layers:
                    fm = neuron_maps[m_corp][en]["full"][l]["total"]
                    fw = neuron_maps[wiki_key][en]["full"][l]["total"]
                    w2 = w_norms[l]["total"]
                    d2 = dw_norms[l]["total"]
                    obs_m_gw.append(float(partial_spearman_ols_fp64(fm, d2, [fw, w2])["rho"]))
                    obs_w_gm.append(float(partial_spearman_ols_fp64(fw, d2, [fm, w2])["rho"]))
                    for k in range(k_null):
                        ma_m_k[k].append(float(partial_spearman_ols_fp64(fm, null_a_by_l[l]["total"][k], [fw, w2])["rho"]))
                rho_mgw = float(np.mean(obs_m_gw))
                ma_mgw = summarize_k_draws([float(np.mean(x)) for x in ma_m_k])
                domain_partial[m_corp] = {
                    "rho_math_given_wiki_and_W": rho_mgw,
                    "rho_wiki_given_math_and_W": float(np.mean(obs_w_gm)),
                    "null_A_rho_math_given_wiki_and_W": ma_mgw,
                    "delta_rho_math_given_wiki_and_W": float(rho_mgw - float(ma_mgw["mean"] or 0.0)),
                }

        by_estimator[en] = {
            "per_corpus": per_corpus,
            "domain_specific_partial_spearman": domain_partial,
        }

    return {
        "null_mode": "bf16_rounded" if use_bf16_nulls else "continuous_no_bf16_rounding",
        "split_half_reliability": reliability_out,
        "by_estimator": by_estimator,
    }


# ---------------------------------------------------------------------------
# 9. Curvature Summary, Coordinate Coherence (`R_off`), & Verdict Classifier
# ---------------------------------------------------------------------------

def summarize_curvature_vs_nulls(
    real_by_corpus: Mapping[str, Mapping[str, Any]],
    nulls_by_corpus: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    model_d_by_corpus: Optional[Mapping[str, Mapping[str, Any]]] = None,
    model_d_c1_by_corpus: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    secant_small_eps_by_corpus: Optional[Mapping[str, Mapping[str, Any]]] = None,
    full_step_kl_by_corpus: Optional[Mapping[str, Mapping[str, Any]]] = None,
    n_boot: int = 4000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assemble exact curvature summaries with unambiguous terminology (Gate 0 Codex #2 & Claude A5).

    Explicitly separates:
      - `kappa_true`: absolute directional Fisher curvature `v_hat^T F v_hat`
      - `R_off` (`coordinate_coherence_vs_diag_fisher`): `(Delta^T F Delta) / (Delta^T diag(F) Delta)`
      - `math_over_wiki_kappa_ratio`: `kappa_true(math) / kappa_true(wiki)`
      - `math_over_wiki_R_off_ratio`: `R_off(math) / R_off(wiki)`
    """
    corpora_out: Dict[str, Any] = {}
    for cn, real_r in real_by_corpus.items():
        real_kt = np.array(real_r["per_problem"]["kappa_true"], dtype=np.float64)
        w_tok = np.array(real_r["per_problem"]["n_tokens"], dtype=np.float64)
        packed_nulls: Dict[str, Any] = {}
        ratios: Dict[str, Any] = {}
        for nk, draws in nulls_by_corpus[cn].items():
            mat = np.array([d["per_problem"]["kappa_true"] for d in draws], dtype=np.float64)
            tw_vals = [float(d["kappa_true_tok_weighted"]) for d in draws]
            packed_nulls[nk] = {
                "k_seeds": int(len(draws)),
                "kappa_true_tok_weighted": summarize_k_draws(tw_vals, include_draws=True),
                "per_seed_problem_kappa_true": mat.tolist(),
            }
            ratios[f"R_{nk}"] = {
                "tok_weighted": joint_bootstrap_ratio(real_kt, mat, weights=w_tok, n_boot=n_boot, seed=seed + 11),
                "problem_macro": joint_bootstrap_ratio(real_kt, mat, weights=None, n_boot=n_boot, seed=seed + 13),
            }

        # Explicit canonical `R_off` alias named `coordinate_coherence_vs_diag_fisher`
        r_off_block = ratios["R_C1_rademacher"]
        entry: Dict[str, Any] = {
            "real": real_r,
            "nulls": packed_nulls,
            "ratios": ratios,
            "R_off": r_off_block,
            "coordinate_coherence_vs_diag_fisher": r_off_block,
            "terminology_note": (
                "R_off = (Delta^T F Delta) / (Delta^T diag(F) Delta) measures coordinate coherence "
                "relative to diagonal Fisher (via exact Rademacher sign-flip null C1), NOT top-eigenspace confinement."
            ),
        }
        if model_d_by_corpus is not None and cn in model_d_by_corpus:
            d_r = model_d_by_corpus[cn]
            d_kt = np.array(d_r["per_problem"]["kappa_true"], dtype=np.float64)
            entry["model_D"] = d_r
            entry["R_over_model_D"] = {
                "tok_weighted": joint_bootstrap_ratio(real_kt, d_kt, weights=w_tok, n_boot=n_boot, seed=seed + 17),
                "problem_macro": joint_bootstrap_ratio(real_kt, d_kt, weights=None, n_boot=n_boot, seed=seed + 19),
            }
            if model_d_c1_by_corpus is not None and cn in model_d_c1_by_corpus:
                d_c1_mat = np.array([d["per_problem"]["kappa_true"] for d in model_d_c1_by_corpus[cn]], dtype=np.float64)
                r_c1_mat = np.array(packed_nulls["C1_rademacher"]["per_seed_problem_kappa_true"], dtype=np.float64)
                entry["model_D_R_off"] = {
                    "tok_weighted": joint_bootstrap_ratio(d_kt, d_c1_mat, weights=w_tok, n_boot=n_boot, seed=seed + 23),
                }
                entry["R_off_over_model_D_R_off"] = {
                    "tok_weighted": joint_bootstrap_ratio_of_ratios(
                        real_kt, r_c1_mat, d_kt, d_c1_mat,
                        weights_a=w_tok, weights_b=w_tok, n_boot=n_boot, seed=seed + 29,
                        paired_null_seeds=False,
                    ),
                }
        if secant_small_eps_by_corpus is not None and cn in secant_small_eps_by_corpus:
            entry["secant_small_eps"] = secant_small_eps_by_corpus[cn]
        if full_step_kl_by_corpus is not None and cn in full_step_kl_by_corpus:
            entry["full_step_kl"] = full_step_kl_by_corpus[cn]
        corpora_out[cn] = entry

    # Explicit BOTH domain-selectivity ratios: `math_over_wiki_kappa_ratio` AND `math_over_wiki_R_off_ratio`
    domain_selectivity: Dict[str, Any] = {}
    if "wikitext_matched" in corpora_out:
        w_real = np.array(corpora_out["wikitext_matched"]["real"]["per_problem"]["kappa_true"], dtype=np.float64)
        w_c1 = np.array(corpora_out["wikitext_matched"]["nulls"]["C1_rademacher"]["per_seed_problem_kappa_true"], dtype=np.float64)
        w_w = np.array(corpora_out["wikitext_matched"]["real"]["per_problem"]["n_tokens"], dtype=np.float64)
        for m_corp in ("math_anchor_gen", "math_human_gold"):
            if m_corp not in corpora_out:
                continue
            m_real = np.array(corpora_out[m_corp]["real"]["per_problem"]["kappa_true"], dtype=np.float64)
            m_c1 = np.array(corpora_out[m_corp]["nulls"]["C1_rademacher"]["per_seed_problem_kappa_true"], dtype=np.float64)
            m_w = np.array(corpora_out[m_corp]["real"]["per_problem"]["n_tokens"], dtype=np.float64)
            domain_selectivity[f"{m_corp}_over_wiki"] = {
                "math_over_wiki_kappa_ratio": {
                    "tok_weighted": joint_bootstrap_ratio(m_real, w_real, weights=m_w, n_boot=n_boot, seed=seed + 61),
                    "problem_macro": joint_bootstrap_ratio(m_real, w_real, weights=None, n_boot=n_boot, seed=seed + 63),
                },
                "math_over_wiki_R_off_ratio": {
                    "tok_weighted": joint_bootstrap_ratio_of_ratios(
                        m_real, m_c1, w_real, w_c1,
                        weights_a=m_w, weights_b=w_w, n_boot=n_boot, seed=seed + 71,
                        paired_null_seeds=True,
                    ),
                    "problem_macro": joint_bootstrap_ratio_of_ratios(
                        m_real, m_c1, w_real, w_c1,
                        n_boot=n_boot, seed=seed + 73, paired_null_seeds=True,
                    ),
                },
            }

    return {
        "corpora": corpora_out,
        "domain_selectivity": domain_selectivity,
    }


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def classify_crossfam_verdict(
    family: str,
    stage1c_passed: bool,
    rl_transition_key: str,
    rl_curvature: Mapping[str, Any],
    rl_fisher_eval: Mapping[str, Any],
    comparator_curvature: Optional[Mapping[str, Any]] = None,
    comparator_fisher_eval: Optional[Mapping[str, Any]] = None,
    primary_math_corpus: str = "math_anchor_gen",
    primary_fisher_estimator: str = "F_exact_tok",
) -> Dict[str, Any]:
    """Pre-registered gap-free verdict classifier with clean per-metric reliability gating.

    Per-metric gating (NO cross-metric veto traps!):
      - `R_off(math)` and `math/wiki` directional `fwAD` curvature selectivity gate strictly on
        `stage1c_passed`.
      - `delta_rho_math` gates strictly on `math_rel_ok` (`r_SB_math >= 0.75`).
      - WikiText diagonal Fisher `r_SB` (`wiki_rel_ok`) gates ONLY `rho_diag(wiki)` and
        `rho(math | wiki, W)` domain partials — it NEVER vetoes primary replication!
      - Mixed post-training comparator (`Qwen2.5-7B-Instruct`, which already includes SFT+DPO+RLVR)
        is reported as its own clean secondary sub-verdict `vs_mixed_instruct_comparator`
        (`STRONGER_THAN_MIXED_INSTRUCT` / `COMPARABLE_TO_MIXED_INSTRUCT`) and NEVER vetoes
        primary `REPLICATED` on `Open-Reasoner-Zero-7B` or `SimpleRL-Zoo`!

    Primary outcomes:
      - `"INCONCLUSIVE_LOW_RELIABILITY"`: `stage1c_passed` is False OR `math_rel_ok` is False
        OR required primary curvature/Fisher point estimates are non-finite.
      - `"REPLICATED"`: All 3 core RL-Zero Fisher-geometry signatures hold:
          1. High coordinate coherence: `R_off(math) > 10.0` with `CI95_lo > 2.0`,
          2. Strong domain selectivity: `math_over_wiki_R_off_ratio > 5.0` or `math_over_wiki_kappa_ratio > 5.0`,
          3. Positive null-subtracted diagonal Fisher alignment: `delta_rho_math > 0.03`.
      - `"FALSIFIED"`: Valid reliability, but core RL Fisher-geometry signatures fail cleanly
        (`R_off(math) <= 2.0` AND `delta_rho_math <= 0.0`).
      - `"PARTIAL_OR_MIXED"`: Valid reliability, some signatures replicate while others do not.
    """
    rel_map = rl_fisher_eval["split_half_reliability"]
    wiki_rel_key = (
        "wikitext_fisher_m1024"
        if "wikitext_fisher_m1024" in rel_map
        else ("wikitext_fisher_m512" if "wikitext_fisher_m512" in rel_map else "wikitext_matched")
    )
    math_rel = rel_map[primary_math_corpus][primary_fisher_estimator]
    wiki_rel = rel_map.get(wiki_rel_key, {}).get(primary_fisher_estimator, {})
    math_rel_ok = bool(math_rel.get("validity_gate_passed", False))
    wiki_rel_ok = bool(wiki_rel.get("validity_gate_passed", False))
    wiki_diag_reliability_status = "valid" if wiki_rel_ok else "inconclusive_low_r_sb"

    r_off_block = rl_curvature["corpora"][primary_math_corpus]["coordinate_coherence_vs_diag_fisher"]["tok_weighted"]
    r_off_math = _safe_float(r_off_block.get("point"))
    ci95_raw = r_off_block.get("ci95") or [None, None]
    r_off_math_ci95_lo = _safe_float(ci95_raw[0] if len(ci95_raw) > 0 else None)

    ds_block = rl_curvature["domain_selectivity"][f"{primary_math_corpus}_over_wiki"]
    mw_kappa = _safe_float(ds_block["math_over_wiki_kappa_ratio"]["tok_weighted"].get("point"))
    mw_r_off = _safe_float(ds_block["math_over_wiki_R_off_ratio"]["tok_weighted"].get("point"))

    est_block = rl_fisher_eval["by_estimator"][primary_fisher_estimator]["per_corpus"][primary_math_corpus]["global"]
    rho_diag_math = _safe_float(est_block.get("rho_diag"))
    delta_rho_math = _safe_float(est_block.get("delta_rho_vs_null_A"))

    comp_metrics: Optional[Dict[str, Any]] = None
    vs_mixed_subverdict: Optional[str] = None
    if comparator_curvature is not None and comparator_fisher_eval is not None:
        comp_r_off = _safe_float(
            comparator_curvature["corpora"][primary_math_corpus]["coordinate_coherence_vs_diag_fisher"]["tok_weighted"].get("point")
        )
        comp_est = comparator_fisher_eval["by_estimator"][primary_fisher_estimator]["per_corpus"][primary_math_corpus]["global"]
        comp_delta_rho = _safe_float(comp_est.get("delta_rho_vs_null_A"))
        if (
            r_off_math is not None
            and comp_r_off is not None
            and delta_rho_math is not None
            and comp_delta_rho is not None
        ):
            r_off_ratio_vs_comp = float(r_off_math / max(comp_r_off, 1e-30))
            delta_rho_gap = float(delta_rho_math - comp_delta_rho)
            stronger = (r_off_ratio_vs_comp > 5.0) and (delta_rho_math > comp_delta_rho)
            vs_mixed_subverdict = (
                "STRONGER_THAN_MIXED_INSTRUCT" if stronger else "COMPARABLE_TO_MIXED_INSTRUCT"
            )
        else:
            r_off_ratio_vs_comp = None
            delta_rho_gap = None
            stronger = False
            vs_mixed_subverdict = "UNRESOLVED_NON_FINITE"
        comp_metrics = {
            "vs_mixed_instruct_comparator": vs_mixed_subverdict,
            "comparator_R_off_math": comp_r_off,
            "RL_over_comparator_R_off_ratio": r_off_ratio_vs_comp,
            "comparator_delta_rho_math": comp_delta_rho,
            "delta_rho_gap_RL_minus_comparator": delta_rho_gap,
            "stronger_than_mixed_instruct": bool(stronger),
            "comparator_scope": "secondary_mixed_posttraining_comparator_non_vetoing",
        }

    primary_metrics_finite = all(
        v is not None for v in (r_off_math, r_off_math_ci95_lo, mw_kappa, mw_r_off, delta_rho_math)
    )
    high_r_off = bool(
        stage1c_passed
        and r_off_math is not None
        and r_off_math_ci95_lo is not None
        and (r_off_math > 10.0)
        and (r_off_math_ci95_lo > 2.0)
    )
    domain_selective = bool(
        stage1c_passed
        and (
            (mw_r_off is not None and mw_r_off > 5.0)
            or (mw_kappa is not None and mw_kappa > 5.0)
        )
    )
    positive_delta_rho = bool(
        math_rel_ok and delta_rho_math is not None and (delta_rho_math > 0.03)
    )

    checks = {
        "stage1c_precision_gate": bool(stage1c_passed),
        "math_fisher_r_SB_valid": math_rel_ok,
        "wiki_fisher_r_SB_valid": wiki_rel_ok,
        "high_R_off_math": high_r_off,
        "positive_delta_rho_math": positive_delta_rho,
        "domain_selective_math_over_wiki": domain_selective,
    }

    metric_gate_status = {
        "directional_curvature_R_off_and_domain_selectivity": (
            "valid" if stage1c_passed else "gated_stage1c_failed"
        ),
        "math_diagonal_fisher_delta_rho": (
            "valid" if math_rel_ok else "inconclusive_low_r_sb"
        ),
        "wiki_diagonal_fisher_and_domain_partials": wiki_diag_reliability_status,
    }

    if (not stage1c_passed) or (not math_rel_ok) or (not primary_metrics_finite):
        verdict = "INCONCLUSIVE_LOW_RELIABILITY"
    elif high_r_off and positive_delta_rho and domain_selective:
        verdict = "REPLICATED"
    elif (r_off_math is not None and r_off_math <= 2.0) and (
        delta_rho_math is not None and delta_rho_math <= 0.0
    ):
        verdict = "FALSIFIED"
    else:
        verdict = "PARTIAL_OR_MIXED"

    return {
        "family": family,
        "rl_transition_key": rl_transition_key,
        "verdict": verdict,
        "vs_mixed_instruct_comparator": vs_mixed_subverdict,
        "wiki_diag_reliability_status": wiki_diag_reliability_status,
        "metric_gate_status": metric_gate_status,
        "primary_math_corpus": primary_math_corpus,
        "primary_fisher_estimator": primary_fisher_estimator,
        "checks": checks,
        "metrics": {
            "R_off_math_coordinate_coherence": r_off_math,
            "R_off_math_ci95_lo": r_off_math_ci95_lo,
            "math_over_wiki_kappa_ratio": mw_kappa,
            "math_over_wiki_R_off_ratio": mw_r_off,
            "rho_diag_math": rho_diag_math,
            "delta_rho_math_vs_null_A": delta_rho_math,
            "math_r_SB": _safe_float(math_rel.get("SB_of_mean_layer_r_half")),
            "wiki_r_SB": _safe_float(wiki_rel.get("SB_of_mean_layer_r_half")),
            "comparator": comp_metrics,
        },
    }


# ---------------------------------------------------------------------------
# 10. HF Weight Extraction, Rollout Generation & End-to-End Family Runner
# ---------------------------------------------------------------------------

def _evict_hf_repo_cache(repo_id: str) -> None:
    """Evict downloaded HF revisions for `repo_id` (fail loud on unexpected errors)."""
    from huggingface_hub import scan_cache_dir

    try:
        cache_info = scan_cache_dir()
    except FileNotFoundError:
        return
    hashes = [
        rev.commit_hash
        for repo in cache_info.repos
        if repo.repo_id == repo_id
        for rev in repo.revisions
    ]
    if hashes:
        cache_info.delete_revisions(*hashes).execute()


def _inspect_safetensors_header_dtypes(path: Path, keys: Sequence[str]) -> Dict[str, str]:
    with path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return {k: str(header[k]["dtype"]).upper() for k in keys if k in header and isinstance(header[k], dict)}


def _assert_expected_safetensors_dtype(observed: str, expected_spec: str, repo_id: str) -> None:
    expected_map = {"bfloat16": "BF16", "float32": "F32"}
    exp_tag = expected_map.get(str(expected_spec).lower(), str(expected_spec).upper())
    if str(observed).upper() != exp_tag:
        raise AssertionError(
            f"Safetensors native dtype mismatch for {repo_id!r}: observed={observed!r}, "
            f"expected={exp_tag!r} (spec.native_dtype={expected_spec!r})"
        )


def extract_mlp_weights_hf(
    spec: CheckpointSpec,
    layers: Sequence[int],
    shard_dir: Path,
    evict_cache: bool = True,
    force: bool = False,
    as_float32: bool = True,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Extract MLP weights at pinned SHA preserving & asserting native dtype (`BF16` or `F32`)."""
    layer_list = sorted(int(l) for l in layers)
    tag = f"L{len(layer_list)}_{layer_list[0]}_{layer_list[-1]}"
    cache_pt = shard_dir / f"mlp_w_{spec.family}_{spec.stage}_{spec.pinned_sha[:10]}_{tag}.pt"
    if (not force) and cache_pt.exists():
        loaded = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if loaded.get("pinned_sha") == spec.pinned_sha and loaded.get("layers") == layer_list:
            meta = loaded["meta"]
            _assert_expected_safetensors_dtype(meta["native_dtype"], spec.native_dtype, spec.repo_id)
            weights = loaded["weights"]
            if as_float32:
                return {k: v.to(torch.float32) for k, v in weights.items()}, meta
            return weights, meta

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.model_info(repo_id=spec.repo_id, revision=spec.pinned_sha)
    siblings = {s.rfilename for s in (info.siblings or [])}
    key_specs = [(li, p, f"model.layers.{li}.mlp.{p}.weight") for li in layer_list for p in PROJECTIONS]
    wanted = [k for _, _, k in key_specs]

    per_dtypes: Dict[str, str] = {}
    raw_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    source = "unknown"

    if "model.safetensors.index.json" in siblings:
        from safetensors import safe_open

        idx_p = Path(hf_hub_download(repo_id=spec.repo_id, filename="model.safetensors.index.json", revision=spec.pinned_sha))
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        if all(k in wmap for k in wanted):
            by_shard: Dict[str, List[Tuple[int, str, str]]] = {}
            for li, p, k in key_specs:
                by_shard.setdefault(wmap[k], []).append((li, p, k))
            for sf_name, specs_sf in sorted(by_shard.items()):
                sf_p = Path(hf_hub_download(repo_id=spec.repo_id, filename=sf_name, revision=spec.pinned_sha))
                per_dtypes.update(_inspect_safetensors_header_dtypes(sf_p, [k for _, _, k in specs_sf]))
                with safe_open(str(sf_p), framework="pt", device="cpu") as sf:
                    for li, p, k in specs_sf:
                        raw_weights[(li, p)] = sf.get_tensor(k).clone()
            source = "safetensors_sharded"

    if source == "unknown":
        from transformers import AutoModelForCausalLM

        m = AutoModelForCausalLM.from_pretrained(spec.repo_id, revision=spec.pinned_sha, torch_dtype="auto", device_map="cpu")
        ad = MLPAdapter.from_model(m)
        for li, p, k in key_specs:
            t = getattr(ad.layers[li].mlp, p).weight.detach().cpu().clone()
            per_dtypes[k] = "BF16" if t.dtype == torch.bfloat16 else ("F32" if t.dtype == torch.float32 else str(t.dtype))
            raw_weights[(li, p)] = t
        del m
        gc.collect()
        source = "transformers_auto"

    if evict_cache:
        _evict_hf_repo_cache(spec.repo_id)

    uniq_d = sorted(set(per_dtypes.values()))
    native_dtype = uniq_d[0] if len(uniq_d) == 1 else "MIXED(" + ",".join(uniq_d) + ")"
    _assert_expected_safetensors_dtype(native_dtype, spec.native_dtype, spec.repo_id)
    meta = {
        "repo_id": spec.repo_id,
        "pinned_sha": spec.pinned_sha,
        "native_dtype": native_dtype,
        "expected_native_dtype": spec.native_dtype,
        "extraction_source": source,
        "n_layers": len(layer_list),
    }
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = cache_pt.with_suffix(".pt.tmp")
    torch.save({"pinned_sha": spec.pinned_sha, "layers": layer_list, "weights": raw_weights, "meta": meta}, tmp_pt)
    os.replace(tmp_pt, cache_pt)
    if as_float32:
        out_f32: Dict[Tuple[int, str], torch.Tensor] = {}
        for k in list(raw_weights.keys()):
            out_f32[k] = raw_weights.pop(k).to(torch.float32)
        return out_f32, meta
    return raw_weights, meta


def generate_anchor_rollouts_bf16(
    spec: FamilyTransitionSpec,
    prompt_texts: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = DEFAULT_MAX_SEQ_LEN,
    min_new_tokens: int = DEFAULT_MIN_SCORED_LEN,
    evict_cache: bool = False,
    tokenizer: Optional[Any] = None,
) -> Tuple[List[List[int]], List[List[int]], Dict[str, Any]]:
    """Generate deterministic greedy anchor rollouts using family-specific EOS, BOS & prompt template."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    anchor = spec.anchor
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(anchor.repo_id, revision=anchor.pinned_sha)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    prompt_ids_all = [encode_prompt_with_bos_policy(tokenizer, pt, spec.bos_policy) for pt in prompt_texts]
    _log(
        f"Generating anchor greedy bf16 rollouts for {spec.family}:{anchor.stage} "
        f"({anchor.repo_id}@{anchor.pinned_sha[:10]}, n={len(prompt_ids_all)}, prompt_format={spec.prompt_format})..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        anchor.repo_id,
        revision=anchor.pinned_sha,
        torch_dtype=torch.bfloat16,
        device_map=None,
    )
    model_vocab_size = int(getattr(model.config, "vocab_size", 0) or 0) or None
    eos_ids = resolve_family_eos_token_ids(tokenizer, spec, model_vocab_size=model_vocab_size)
    model.config.use_cache = True
    model.to(device)
    model.eval()

    gen_ids_all: List[List[int]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompt_ids_all), int(batch_size)):
                batch_p = prompt_ids_all[start : start + int(batch_size)]
                max_p = max(len(p) for p in batch_p)
                input_ids = torch.full((len(batch_p), max_p), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(batch_p), max_p), dtype=torch.long, device=device)
                for j, p_ids in enumerate(batch_p):
                    lp = len(p_ids)
                    input_ids[j, max_p - lp :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_mask[j, max_p - lp :] = 1
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    min_new_tokens=max(1, int(min_new_tokens)),
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                for j in range(len(batch_p)):
                    comp = [int(t) for t in out_ids[j, max_p:].tolist()]
                    gen_ids_all.append(trim_generated_completion(comp, eos_ids=eos_ids, pad_id=pad_id))
    finally:
        del model
        gc.collect()
        _empty_cuda_cache(device)
        if evict_cache:
            _evict_hf_repo_cache(anchor.repo_id)

    meta = {
        "repo_id": anchor.repo_id,
        "pinned_sha": anchor.pinned_sha,
        "eos_token_ids": eos_ids,
        "pad_token_id": pad_id,
        "bos_policy": spec.bos_policy,
        "prompt_format": spec.prompt_format,
        "min_new_tokens": int(min_new_tokens),
        "mean_gen_len": float(np.mean([len(g) for g in gen_ids_all])),
        "min_gen_len": int(min(len(g) for g in gen_ids_all)),
    }
    return prompt_ids_all, gen_ids_all, meta


def _load_or_compute_sub_shard(
    resume_dir: Optional[Path],
    part_name: str,
    resume_fp: Optional[str],
    force: bool,
    compute_fn: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    if resume_dir is not None and resume_fp is not None:
        part_path = resume_dir / f"{part_name}.json"
        cached = load_verified_cache(part_path, resume_fp, force=force)
        if cached is not None and "payload" in cached:
            return cached["payload"]
        payload = compute_fn()
        atomic_write_json(part_path, sanitize_json({"run_fingerprint": resume_fp, "payload": payload}))
        return payload
    return compute_fn()


def evaluate_transition_curvature_bundle(
    model: nn.Module,
    adapter: MLPAdapter,
    corpora: Mapping[str, Sequence[FrozenCorpusSequence]],
    w_anchor_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    use_bf16_nulls: bool,
    device: torch.device,
    pad_token_id: int = 0,
    s_ref_dict: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
    is_model_d_identity: bool = False,
    k_cont: int = 3,
    k_discrete: int = 5,
    k_c1: int = 5,
    k_c2: int = 3,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    n_boot: int = 4000,
    max_batch_size: int = 4,
    secant_small_eps: float = DEFAULT_SECANT_SMALL_EPS,
    seed: int = 42,
    resume_dir: Optional[Path] = None,
    resume_fp: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluate ONE delta dictionary (`native` OR `bf16_cast` sensitivity) on the frozen corpora.

    Memory-streamed for `<= 60 GiB` peak GPU VRAM on 7B/8B models:
      - Frees `v_real` BEFORE `full_kl` and null draws.
      - Copies `dw_dict` to GPU ONCE across all 3 corpora for `full_kl`, then frees it.
      - All null builders normalize IN-PLACE (max 1 tangent dict on GPU at any time!).
      - Skips redundant `Model D` & `Model D C1` when `is_model_d_identity=True`.
      - Keeps `raw_d` on CPU and frees `v_d` BEFORE running `Model D C1` draws.
      - Supports atomic per-draw resume checkpointing when `resume_dir` & `resume_fp` are supplied.
    """
    eval_corpora = [cn for cn in ("math_anchor_gen", "math_human_gold", "wikitext_matched") if cn in corpora]
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)

    # Part 1: Real JVP + small-eps secant KL (v_real freed BEFORE full_kl and nulls!)
    def _compute_real_and_kl() -> Dict[str, Any]:
        v_real, dfrob = unit_normalize_tangent_dict_fp64(dw_dict, device=device, in_place=False)
        r_by_c: Dict[str, Any] = {}
        ss_by_c: Dict[str, Any] = {}
        for cn in eval_corpora:
            seqs = corpora[cn]
            r_by_c[cn] = evaluate_tangent_jvp_corpus(
                model, adapter, seqs, v_real, device=device, pad_token_id=pad_token_id, max_batch_size=max_batch_size
            )
            ss_by_c[cn] = compute_finite_step_secant_kl(
                model, adapter, seqs, v_real, device=device, pad_token_id=pad_token_id,
                max_batch_size=max_batch_size, scale=float(secant_small_eps),
            )
        del v_real
        _empty_cuda_cache(device)

        dw_gpu = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in dw_dict.items()}
        fk_by_c: Dict[str, Any] = {}
        for cn in eval_corpora:
            fk_by_c[cn] = compute_finite_step_secant_kl(
                model, adapter, corpora[cn], dw_gpu, device=device, pad_token_id=pad_token_id,
                max_batch_size=max_batch_size, scale=1.0,
            )
        del dw_gpu
        _empty_cuda_cache(device)
        return {
            "delta_frob": float(dfrob),
            "real_by_c": r_by_c,
            "secant_small_by_c": ss_by_c,
            "full_kl_by_c": fk_by_c,
        }

    p_real = _load_or_compute_sub_shard(resume_dir, "part_real_secant_kl", resume_fp, force, _compute_real_and_kl)
    delta_frob = float(p_real["delta_frob"])
    real_by_c = p_real["real_by_c"]
    secant_small_by_c = p_real["secant_small_by_c"]
    full_kl_by_c = p_real["full_kl_by_c"]

    nulls_by_c: Dict[str, Dict[str, List[Dict[str, Any]]]] = {cn: {} for cn in eval_corpora}
    shapes = {k: tuple(v.shape) for k, v in dw_dict.items()}
    null_builders: List[Tuple[str, int, Callable[[int], Dict[Tuple[int, str], torch.Tensor]]]] = [
        ("A_global_cont", k_cont, lambda k: build_global_cont_null_tangent(shapes, seed=seed + 1001 + 97 * k, device=device)),
        ("A_mat_cont", k_cont, lambda k: build_mat_cont_null_tangent(dw_dict, seed=seed + 2003 + 97 * k, device=device)),
    ]
    if use_bf16_nulls:
        null_builders.append((
            "A_bf16",
            k_discrete,
            lambda k: build_model_a_bf16_tangent(
                w_anchor_dict, dw_dict, seed=seed + 3001 + 97 * k,
                bisect_steps=bisect_steps, compute_device=device, out_device=device,
            )[0],
        ))
        null_builders.append((
            "B_neuron_cont",
            k_cont,
            lambda k: build_neuron_cont_null_tangent(dw_dict, seed=seed + 3503 + 97 * k, device=device),
        ))
        null_builders.append((
            "B_bf16",
            k_discrete,
            lambda k: build_model_b_bf16_tangent(
                w_anchor_dict, dw_dict, seed=seed + 4001 + 97 * k,
                bisect_steps=bisect_steps, compute_device=device, out_device=device,
            )[0],
        ))
    else:
        null_builders.append((
            "B_neuron_cont",
            k_discrete,
            lambda k: build_neuron_cont_null_tangent(dw_dict, seed=seed + 4001 + 97 * k, device=device),
        ))
    null_builders.append((
        "C1_rademacher",
        k_c1,
        lambda k: build_rademacher_c1_tangent(dw_dict, seed=seed + 5003 + 97 * k, device=device),
    ))
    null_builders.append((
        "C2_neuron_perm",
        k_c2,
        lambda k: build_neuron_perm_c2_tangent(dw_dict, seed=seed + 6007 + 97 * k, device=device),
    ))

    for nk, k_cnt, builder in null_builders:
        for cn in eval_corpora:
            nulls_by_c[cn][nk] = []
        for k in range(k_cnt):
            def _compute_null_draw(k_idx: int = k, b_fn: Callable[[int], Dict[Tuple[int, str], torch.Tensor]] = builder) -> Dict[str, Any]:
                v_null = b_fn(k_idx)
                try:
                    return {
                        cn: evaluate_tangent_jvp_corpus(
                            model, adapter, corpora[cn], v_null, device=device,
                            pad_token_id=pad_token_id, max_batch_size=max_batch_size,
                        )
                        for cn in eval_corpora
                    }
                finally:
                    del v_null
                    _empty_cuda_cache(device)

            draw_res = _load_or_compute_sub_shard(
                resume_dir, f"part_null_{nk}_k{k}", resume_fp, force, _compute_null_draw
            )
            for cn in eval_corpora:
                nulls_by_c[cn][nk].append(draw_res[cn])

    model_d_by_c: Optional[Dict[str, Any]] = None
    model_d_c1_by_c: Optional[Dict[str, List[Dict[str, Any]]]] = None
    model_d_meta: Optional[Dict[str, Any]] = None
    model_d_continuous_diag: Optional[Dict[str, Any]] = None
    model_d_skipped_reason: Optional[str] = None

    if s_ref_dict is not None and is_model_d_identity:
        model_d_skipped_reason = "target_is_model_d_identity_mixed_posttraining_comparator"
    elif s_ref_dict is not None:
        # Check if all Model D parts are already cached before constructing raw_d!
        need_d_compute = (
            resume_dir is None
            or resume_fp is None
            or force
            or (not (resume_dir / "part_model_d.json").exists())
            or any(not (resume_dir / f"part_model_d_c1_k{k}.json").exists() for k in range(k_c1))
        )
        raw_d_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
        v_d_gpu: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
        built_d_meta: Optional[Dict[str, Any]] = None
        if need_d_compute:
            v_d_gpu, raw_d_cpu, built_d_meta = build_model_d_tangent(
                w_anchor_dict,
                s_ref_dict,
                dw_dict,
                use_bf16_rounding=use_bf16_nulls,
                bisect_steps=bisect_steps,
                is_identity_check=False,
                compute_device=device,
                out_device=device,
            )

        def _compute_model_d() -> Dict[str, Any]:
            assert v_d_gpu is not None and built_d_meta is not None
            return {
                "fit_meta": built_d_meta,
                "by_corpus": {
                    cn: evaluate_tangent_jvp_corpus(
                        model, adapter, corpora[cn], v_d_gpu, device=device,
                        pad_token_id=pad_token_id, max_batch_size=max_batch_size,
                    )
                    for cn in eval_corpora
                },
            }

        p_md = _load_or_compute_sub_shard(resume_dir, "part_model_d", resume_fp, force, _compute_model_d)
        model_d_meta = p_md["fit_meta"]
        model_d_by_c = p_md["by_corpus"]

        # CRITICAL GPU VRAM FIX: free v_d BEFORE building any Model D C1 tangent!
        if v_d_gpu is not None:
            del v_d_gpu
            v_d_gpu = None
            _empty_cuda_cache(device)

        model_d_c1_by_c = {cn: [] for cn in eval_corpora}
        for k in range(k_c1):
            def _compute_dc1(k_idx: int = k) -> Dict[str, Any]:
                assert raw_d_cpu is not None
                v_dc1 = build_rademacher_c1_tangent(raw_d_cpu, seed=seed + 7001 + 97 * k_idx, device=device)
                try:
                    return {
                        cn: evaluate_tangent_jvp_corpus(
                            model, adapter, corpora[cn], v_dc1, device=device,
                            pad_token_id=pad_token_id, max_batch_size=max_batch_size,
                        )
                        for cn in eval_corpora
                    }
                finally:
                    del v_dc1
                    _empty_cuda_cache(device)

            dc1_res = _load_or_compute_sub_shard(
                resume_dir, f"part_model_d_c1_k{k}", resume_fp, force, _compute_dc1
            )
            for cn in eval_corpora:
                model_d_c1_by_c[cn].append(dc1_res[cn])

        if raw_d_cpu is not None:
            del raw_d_cpu
            gc.collect()

        # On BF16->BF16 transitions, ALSO log continuous Model D diagnostic side-by-side!
        if use_bf16_nulls:
            def _compute_md_cont() -> Dict[str, Any]:
                v_dc, raw_dc, mdc_meta = build_model_d_tangent(
                    w_anchor_dict, s_ref_dict, dw_dict, use_bf16_rounding=False,
                    bisect_steps=bisect_steps, is_identity_check=False,
                    compute_device=device, out_device=device,
                )
                del raw_dc
                try:
                    return {
                        "fit_meta": mdc_meta,
                        "by_corpus": {
                            cn: evaluate_tangent_jvp_corpus(
                                model, adapter, corpora[cn], v_dc, device=device,
                                pad_token_id=pad_token_id, max_batch_size=max_batch_size,
                            )
                            for cn in eval_corpora
                        },
                    }
                finally:
                    del v_dc
                    _empty_cuda_cache(device)

            model_d_continuous_diag = _load_or_compute_sub_shard(
                resume_dir, "part_model_d_cont_diag", resume_fp, force, _compute_md_cont
            )

    summary = summarize_curvature_vs_nulls(
        real_by_c,
        nulls_by_c,
        model_d_by_corpus=model_d_by_c,
        model_d_c1_by_corpus=model_d_c1_by_c,
        secant_small_eps_by_corpus=secant_small_by_c,
        full_step_kl_by_corpus=full_kl_by_c,
        n_boot=n_boot,
        seed=seed,
    )
    summary["delta_mlp_frob_norm"] = float(delta_frob)
    summary["null_mode"] = "bf16_rounded" if use_bf16_nulls else "continuous_no_bf16_rounding"
    summary["model_D_fit_meta"] = model_d_meta
    summary["model_D_continuous_diagnostic"] = model_d_continuous_diag
    if model_d_skipped_reason is not None:
        summary["model_D_skipped_reason"] = model_d_skipped_reason
    return summary


def evaluate_bf16_to_f32_transition_primary_and_cast_sensitivity(
    model: nn.Module,
    adapter: MLPAdapter,
    corpora: Mapping[str, Sequence[FrozenCorpusSequence]],
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, Any]]]]],
    w_anchor_all: Mapping[Tuple[int, str], torch.Tensor],
    w_target_f32: Optional[Mapping[Tuple[int, str], torch.Tensor]],
    probe_layers: Sequence[int],
    device: torch.device,
    pad_token_id: int = 0,
    s_ref_dict: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
    k_cont: int = 3,
    k_discrete: int = 5,
    k_c1: int = 5,
    k_c2: int = 3,
    k_fisher_null: int = 10,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    n_boot: int = 4000,
    max_batch_size: int = 4,
    seed: int = 42,
    resume_dir: Optional[Path] = None,
    resume_fp: Optional[str] = None,
    force: bool = False,
    w_target_f32_loader: Optional[Callable[[], Dict[Tuple[int, str], torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Explicit BF16->F32 (`SimpleRL-Zoo`) evaluator with Host-RAM streaming & per-sub-stage resume:
      - `primary`: exact native `float32` delta with continuous nulls + continuous Model D (NO BF16 rounding!)
      - When `w_target_f32_loader` is supplied, streams keys via pop so Host RAM never holds BOTH
        `w_target_f32` and `dw_native`/`dw_cast` simultaneously (`<= 61 GB` peak Host RAM!).
      - Frees `dw_native` completely BEFORE allocating `dw_cast`!
      - `sensitivity_bf16_cast`: separate side-by-side `Q_BF16(W_target_f32) - W_anchor_bf16` with
        BF16-rounded nulls + BF16-rounded Model D (NEVER overwrites primary!).
    """
    if w_target_f32 is None and w_target_f32_loader is None:
        raise ValueError("Must supply either w_target_f32 or w_target_f32_loader")
    w_anchor_probe = {
        int(l): {p: w_anchor_all[(int(l), p)].detach().to(torch.float32) for p in PROJECTIONS}
        for l in probe_layers
    }

    def _run_primary() -> Dict[str, Any]:
        if w_target_f32_loader is not None:
            wt_loaded = w_target_f32_loader()
            dw_native = _compute_delta_pop_from_target(wt_loaded, w_anchor_all)
            del wt_loaded
            gc.collect()
        else:
            assert w_target_f32 is not None
            dw_native = {
                k: (w_target_f32[k].detach().to(torch.float32) - w_anchor_all[k].detach().to(torch.float32))
                for k in w_anchor_all
            }
        dw_native_probe = {int(l): {p: dw_native[(int(l), p)] for p in PROJECTIONS} for l in probe_layers}
        try:
            curv_p = evaluate_transition_curvature_bundle(
                model, adapter, corpora, w_anchor_all, dw_native,
                use_bf16_nulls=False, device=device, pad_token_id=pad_token_id,
                s_ref_dict=s_ref_dict, is_model_d_identity=False,
                k_cont=k_cont, k_discrete=k_discrete, k_c1=k_c1, k_c2=k_c2,
                bisect_steps=bisect_steps, n_boot=n_boot, max_batch_size=max_batch_size, seed=seed,
                resume_dir=(resume_dir / "primary") if resume_dir is not None else None,
                resume_fp=resume_fp,
                force=force,
            )
            fisher_p = evaluate_diagonal_fisher_alignment(
                fisher_by_corpus, w_anchor_probe, dw_native_probe, probe_layers,
                use_bf16_nulls=False, k_null=k_fisher_null, bisect_steps=bisect_steps, seed=seed, device=device,
            )
            return {"curvature": curv_p, "diagonal_fisher": fisher_p}
        finally:
            del dw_native, dw_native_probe
            gc.collect()
            _empty_cuda_cache(device)

    primary_res = _load_or_compute_sub_shard(
        resume_dir, "part_primary_complete", resume_fp, force, _run_primary
    )

    def _run_bf16_cast() -> Dict[str, Any]:
        if w_target_f32_loader is not None:
            wt_loaded = w_target_f32_loader()
            dw_cast, cast_meta = build_bf16_cast_delta(w_anchor_all, wt_loaded, pop_target=True)
            del wt_loaded
            gc.collect()
        else:
            assert w_target_f32 is not None
            dw_cast, cast_meta = build_bf16_cast_delta(w_anchor_all, w_target_f32, pop_target=False)
        dw_cast_probe = {int(l): {p: dw_cast[(int(l), p)] for p in PROJECTIONS} for l in probe_layers}
        try:
            curv_c = evaluate_transition_curvature_bundle(
                model, adapter, corpora, w_anchor_all, dw_cast,
                use_bf16_nulls=True, device=device, pad_token_id=pad_token_id,
                s_ref_dict=s_ref_dict, is_model_d_identity=False,
                k_cont=k_cont, k_discrete=k_discrete, k_c1=k_c1, k_c2=k_c2,
                bisect_steps=bisect_steps, n_boot=n_boot, max_batch_size=max_batch_size, seed=seed + 5000,
                resume_dir=(resume_dir / "bf16_cast") if resume_dir is not None else None,
                resume_fp=resume_fp,
                force=force,
            )
            fisher_c = evaluate_diagonal_fisher_alignment(
                fisher_by_corpus, w_anchor_probe, dw_cast_probe, probe_layers,
                use_bf16_nulls=True, k_null=k_fisher_null, bisect_steps=bisect_steps, seed=seed + 5000, device=device,
            )
            return {
                "note": (
                    "Separate BF16-cast sensitivity analysis (`Q_BF16(W_target_f32) - W_anchor_bf16`). "
                    "Primary results remain exact native float32 with continuous nulls."
                ),
                "cast_norm_audit": cast_meta,
                "curvature": curv_c,
                "diagonal_fisher": fisher_c,
            }
        finally:
            del dw_cast, dw_cast_probe
            gc.collect()
            _empty_cuda_cache(device)

    cast_res = _load_or_compute_sub_shard(
        resume_dir, "part_bf16_cast_complete", resume_fp, force, _run_bf16_cast
    )
    return {
        "primary": primary_res,
        "sensitivity_bf16_cast": cast_res,
    }


def _compute_delta_pop_from_target(
    w_tgt_mut: Dict[Tuple[int, str], torch.Tensor],
    w_anchor_cpu: Mapping[Tuple[int, str], torch.Tensor],
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Compute `w_tgt - w_anchor` in fp32 while popping keys from `w_tgt_mut` (no 2x RAM spike!)."""
    dw: Dict[Tuple[int, str], torch.Tensor] = {}
    for k in list(w_anchor_cpu.keys()):
        wt = w_tgt_mut.pop(k).detach().to(torch.float32)
        wa = w_anchor_cpu[k].detach().to(torch.float32)
        dw[k] = wt - wa
        del wt, wa
    return dw


def run_family_crossfam(
    family: str,
    out_dir: Path,
    device: torch.device,
    include_tulu_sft_dpo: bool = False,
    smoke: bool = False,
    force: bool = False,
    seed: int = 42,
    wikitext_fisher_tokens: int = DEFAULT_WIKITEXT_FISHER_TOKENS,
    evict_cache: bool = True,
) -> Dict[str, Any]:
    """Run full Kill-Test A-CrossFamily suite for ONE family with streaming memory & atomic resume."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    backend_info = enforce_pure_fp32_no_tf32()
    t0 = time.time()
    effective_out_dir = (out_dir / "smoke") if (smoke and out_dir.name != "smoke") else out_dir
    effective_out_dir.mkdir(parents=True, exist_ok=True)

    specs = get_active_transitions_for_family(family, include_tulu_sft_dpo=include_tulu_sft_dpo)
    shard_dir = effective_out_dir / "_crossfam_shards" / family
    shard_dir.mkdir(parents=True, exist_ok=True)
    dep_files = get_core_scientific_helper_paths([THIS_SCRIPT_PATH])

    n_probs = 8 if smoke else DEFAULT_N_PROBLEMS
    wt_f_toks = 32 if smoke else int(wikitext_fisher_tokens)
    math_f_toks = 32 if smoke else DEFAULT_MATH_FISHER_TOKENS
    k_cont = 1 if smoke else 3
    k_disc = 1 if smoke else 5
    k_c1 = 2 if smoke else 5
    k_c2 = 1 if smoke else 3
    k_fisher_null = 2 if smoke else 10
    n_boot = 400 if smoke else 4000
    bisect_steps = 12 if smoke else DEFAULT_BISECT_STEPS
    max_new = 96 if smoke else DEFAULT_MAX_SEQ_LEN
    wf_n_seqs = 16 if smoke else 128

    # Group transitions by anchor checkpoint so each anchor model is loaded ONCE
    by_anchor: Dict[str, List[FamilyTransitionSpec]] = {}
    anchor_order: List[str] = []
    for sp in specs:
        ak = f"{sp.anchor.repo_id}@{sp.anchor.pinned_sha}"
        if ak not in by_anchor:
            anchor_order.append(ak)
            by_anchor[ak] = []
        by_anchor[ak].append(sp)

    # Load tokenizers upfront to compute exact tokenizer_sha256 for fingerprints
    anchor_tokenizers: Dict[str, Any] = {}
    anchor_tok_shas: Dict[str, str] = {}
    for ak in anchor_order:
        lead = by_anchor[ak][0]
        tok = AutoTokenizer.from_pretrained(lead.anchor.repo_id, revision=lead.anchor.pinned_sha)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        anchor_tokenizers[ak] = tok
        anchor_tok_shas[ak] = compute_tokenizer_sha256(tok)

    cfg = {
        "suite": "v7_exp_a_crossfam_fisher",
        "family": family,
        "transitions": [s.key for s in specs],
        "prompt_formats": {s.key: s.prompt_format for s in specs},
        "n_probs": int(n_probs),
        "min_scored_len": int(DEFAULT_MIN_SCORED_LEN),
        "wikitext_fisher_tokens": int(wt_f_toks),
        "wikitext_fisher_n_seqs": int(wf_n_seqs),
        "math_fisher_tokens": int(math_f_toks),
        "smoke": bool(smoke),
        "seed": int(seed),
        "backend_info": backend_info,
        "tokenizer_sha256_by_anchor": anchor_tok_shas,
    }
    fp_info = compute_dependency_fingerprint(cfg, dependency_files=dep_files)
    fp = fp_info["run_fingerprint"]
    fp_full = fp_info["run_fingerprint_full"]
    fam_final_path = effective_out_dir / f"v7_exp_a_crossfam_{family}_{fp}.json"
    fam_canonical_path = effective_out_dir / f"v7_exp_a_crossfam_{family}.json"
    cached_final = load_verified_cache(fam_final_path, fp, fp_full, force=force)
    if cached_final is not None:
        _log(f"[{family}] Loaded verified final cache: {fam_final_path}")
        return cached_final

    # Fresh disjoint GSM8K test indices (strictly disjoint from V6's 128 indices!)
    ds_gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    fresh_indices = select_fresh_disjoint_gsm8k_indices(
        total_size=len(ds_gsm8k),
        n_select=n_probs,
        seed=DEFAULT_FRESH_GSM8K_SEED,
        excluded_indices=V6_GSM8K_128_INDICES,
    )
    problem_ids = [f"gsm8k_test_{i:04d}" for i in fresh_indices]
    raw_questions = [str(ds_gsm8k[i]["question"]).strip() for i in fresh_indices]
    clean_golds = [clean_gsm8k_gold_text(str(ds_gsm8k[i]["answer"])) for i in fresh_indices]

    transitions_out: Dict[str, Any] = {}
    stage1c_by_anchor: Dict[str, Any] = {}
    startup_gates_by_anchor: Dict[str, Any] = {}

    for ak in anchor_order:
        group = by_anchor[ak]
        lead = group[0]
        anchor_slug = f"{lead.family}_{lead.anchor.stage}"
        tok = anchor_tokenizers[ak]
        tok_sha = anchor_tok_shas[ak]

        # Anchor-specific fingerprint (independent of optional sibling transitions!)
        anchor_cfg = {
            "suite": "v7_exp_a_crossfam_anchor",
            "family": lead.family,
            "anchor_repo": lead.anchor.repo_id,
            "anchor_sha": lead.anchor.pinned_sha,
            "lead_target_repo": lead.target.repo_id,
            "lead_target_sha": lead.target.pinned_sha,
            "prompt_format": lead.prompt_format,
            "bos_policy": lead.bos_policy,
            "n_probs": int(n_probs),
            "min_scored_len": int(DEFAULT_MIN_SCORED_LEN),
            "wikitext_fisher_tokens": int(wt_f_toks),
            "wikitext_fisher_n_seqs": int(wf_n_seqs),
            "math_fisher_tokens": int(math_f_toks),
            "smoke": bool(smoke),
            "seed": int(seed),
            "backend_info": backend_info,
            "tokenizer_sha256": tok_sha,
        }
        afp_info = compute_dependency_fingerprint(anchor_cfg, dependency_files=dep_files)
        afp = afp_info["run_fingerprint"]
        afp_full = afp_info["run_fingerprint_full"]

        # Stage 0: Frozen single scoring support for this anchor (per-anchor formatted prompt!)
        s0_path = shard_dir / f"stage0_frozen_{anchor_slug}_{afp}.json"
        s0_cached = load_verified_cache(s0_path, afp, afp_full, force=force)
        if s0_cached is not None:
            corpora = {
                cn: [
                    FrozenCorpusSequence(e["problem_id"], tuple(int(t) for t in e["token_ids"]), int(e["prompt_len"]), int(e["scored_len"]))
                    for e in entries
                ]
                for cn, entries in s0_cached["corpora"].items()
            }
            s0_meta = s0_cached["meta"]
            pad_id = int(s0_cached["pad_token_id"])
            eos_ids = [int(x) for x in s0_cached["eos_token_ids"]]
            _log(f"[{anchor_slug}] Resumed Stage 0 frozen corpora cache")
        else:
            eos_ids = resolve_family_eos_token_ids(tok, lead)
            pad_id = int(tok.pad_token_id)
            prompt_texts = [format_anchor_math_prompt(q, tok, lead) for q in raw_questions]
            # CRITICAL: evict_cache=False so we NEVER evict & re-download 15 GB anchor before Stage 1!
            p_ids, a_gen_ids, gen_meta = generate_anchor_rollouts_bf16(
                lead, prompt_texts, device=device, batch_size=8,
                max_new_tokens=max_new, min_new_tokens=DEFAULT_MIN_SCORED_LEN,
                evict_cache=False, tokenizer=tok,
            )
            gold_ids = [[int(t) for t in tok.encode(gt, add_special_tokens=False)] for gt in clean_golds]
            wt_need = n_probs * DEFAULT_WIKITEXT_STRIDE + wf_n_seqs * 128 + 2048
            wt_stream, wt_pad = load_unpadded_wikitext103_stream(tok, min_tokens=wt_need, seed=seed)
            use_wt_bos = (lead.bos_policy == "tokenizer_bos") or bool(getattr(tok, "add_bos_token", False))
            wt_bos_id = int(tok.bos_token_id) if (use_wt_bos and getattr(tok, "bos_token_id", None) is not None) else None
            corpora, s0_meta = build_frozen_anchor_corpora(
                problem_ids=problem_ids,
                prompt_ids_list=p_ids,
                anchor_gen_ids_list=a_gen_ids,
                gold_ids_list=gold_ids,
                wikitext_stream=wt_stream,
                max_seq_len=DEFAULT_MAX_SEQ_LEN,
                min_scored_len=DEFAULT_MIN_SCORED_LEN,
                wikitext_problem_stride=DEFAULT_WIKITEXT_STRIDE,
                wikitext_fisher_n_seqs=wf_n_seqs,
                wikitext_fisher_prompt_len=16 if smoke else 32,
                wikitext_fisher_scored_len=32 if smoke else 96,
                bos_token_id=wt_bos_id,
            )
            s0_meta["wikitext_pad_count"] = int(wt_pad)
            s0_meta["wikitext_fisher_tokens"] = int(wt_f_toks)
            s0_meta["prompt_format"] = lead.prompt_format
            s0_meta["tokenizer_sha256"] = tok_sha
            s0_meta["anchor_rollout_meta"] = gen_meta
            s0_meta["fresh_gsm8k_indices"] = fresh_indices
            s0_payload = {
                "run_fingerprint": afp,
                "run_fingerprint_full": afp_full,
                "pad_token_id": pad_id,
                "eos_token_ids": eos_ids,
                "meta": s0_meta,
                "corpora": {
                    cn: [asdict(s) for s in seqs]
                    for cn, seqs in corpora.items()
                },
            }
            atomic_write_json(s0_path, sanitize_json(s0_payload))

        # Load anchor model ONCE in strict pure FP32 eager mode
        _log(f"[{anchor_slug}] Loading pure-FP32 eager anchor {lead.anchor.repo_id}@{lead.anchor.pinned_sha[:10]}...")
        model = AutoModelForCausalLM.from_pretrained(
            lead.anchor.repo_id,
            revision=lead.anchor.pinned_sha,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            device_map=None,
        )
        model.config.use_cache = False
        model.to(device)
        model.eval()
        adapter = MLPAdapter.from_model(model)
        probe_layers = validate_family_model_and_probe_layers(model, adapter, lead)
        all_layers = list(range(adapter.n_layers))

        try:
            # Startup Gate 0: Verify MLPAdapter._pre_mlp_norm folding at the metal on real FP32 weights!
            sample_seq = corpora["math_anchor_gen"][0]
            sample_ids = torch.tensor([sample_seq.token_ids[: min(len(sample_seq.token_ids), 64)]], dtype=torch.long, device=device)
            gate0_errs = adapter.gate0_parity_check(sample_ids, layers=probe_layers, fold_pre_ln=True, tol=1e-4)
            _log(f"[{anchor_slug}] Startup MLPAdapter.gate0_parity_check PASSED (max_rel_err={gate0_errs['max_rel_err']:.2e})")

            # Store anchor MLP weights on CPU in native dtype (BF16 = 11.4 GB vs 22.8 GB FP32!)
            anchor_store_dtype = torch.bfloat16 if lead.anchor.native_dtype == "bfloat16" else torch.float32
            w_anchor_cpu: Dict[Tuple[int, str], torch.Tensor] = {
                (li, p): getattr(adapter.layers[li].mlp, p).weight.detach().cpu().to(anchor_store_dtype).clone()
                for li in all_layers
                for p in PROJECTIONS
            }
            w_anchor_probe: Dict[int, Dict[str, torch.Tensor]] = {
                l: {p: w_anchor_cpu[(l, p)].to(torch.float32) for p in PROJECTIONS}
                for l in probe_layers
            }

            # Extract lead real transition delta BEFORE Stage 1C so Stage 1C & B=4 parity run on REAL delta!
            w_lead_raw, _ = extract_mlp_weights_hf(
                lead.target, all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force, as_float32=False
            )
            dw_lead_tmp = _compute_delta_pop_from_target(w_lead_raw, w_anchor_cpu)
            del w_lead_raw
            v_real_full_cpu, lead_delta_frob = unit_normalize_tangent_dict_fp64(
                dw_lead_tmp, device=torch.device("cpu"), in_place=True
            )
            del dw_lead_tmp
            l_chk = probe_layers[min(1, len(probe_layers) - 1)]
            v_real_layer_cpu, _ = unit_normalize_tangent_dict_fp64(
                {k: v.clone() for k, v in v_real_full_cpu.items() if k[0] == l_chk},
                device=torch.device("cpu"),
                in_place=True,
            )

            # Startup B=4 vs B=1 right-padded fwAD batching parity gate!
            v_bs_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in v_real_full_cpu.items()}
            effective_bs, bs_parity_rep = check_jvp_batching_parity_gate(
                model, adapter, corpora["math_anchor_gen"], v_bs_gpu,
                device=device, pad_token_id=pad_id, max_batch_size=4, rel_tol=1e-3,
            )
            del v_bs_gpu
            _empty_cuda_cache(device)
            _log(
                f"[{anchor_slug}] Startup JVP batching parity gate: passed={bs_parity_rep['passed']} "
                f"(effective_bs={effective_bs}, max_rel_kappa_diff={bs_parity_rep.get('max_rel_kappa_diff')})"
            )
            startup_gates_by_anchor[anchor_slug] = {
                "adapter_gate0_parity": gate0_errs,
                "jvp_batching_parity": bs_parity_rep,
            }

            # Stage 1C: Mandatory precision gates on REAL lead transition delta + diagonal Fisher parity!
            s1c_path = shard_dir / f"stage1c_gates_{anchor_slug}_{afp}.json"
            s1c_cached = load_verified_cache(s1c_path, afp, afp_full, force=force)
            if s1c_cached is not None and bool(s1c_cached.get("all_passed", False)):
                stage1c_rep = s1c_cached
                _log(f"[{anchor_slug}] Resumed passed Stage 1C precision gates")
            else:
                stage1c_rep = run_crossfam_stage1c_precision_gates(
                    model, adapter, corpora["math_anchor_gen"],
                    test_tangents={
                        f"lead_real_full_{lead.key}": v_real_full_cpu,
                        f"lead_real_L{l_chk}": v_real_layer_cpu,
                    },
                    device=device,
                    pad_token_id=pad_id,
                    eps_grid={
                        f"lead_real_full_{lead.key}": DEFAULT_FD_EPS_GRID,
                        f"lead_real_L{l_chk}": DEFAULT_FD_EPS_GRID_LAYER,
                    },
                    fd_rel_tol=1e-3,
                    plateau_tol=0.01,
                    check_plateau=True,
                    autograd_rel_tol=1e-3,
                    diag_rel_tol=1e-4,
                    probe_layers=probe_layers,
                    abort_on_fail=True,
                )
                stage1c_rep["run_fingerprint"] = afp
                stage1c_rep["run_fingerprint_full"] = afp_full
                stage1c_rep["lead_delta_frob_norm"] = float(lead_delta_frob)
                atomic_write_json(s1c_path, sanitize_json(stage1c_rep))
            stage1c_by_anchor[anchor_slug] = stage1c_rep
            del v_real_full_cpu, v_real_layer_cpu
            gc.collect()
            _empty_cuda_cache(device)

            # Stage 2 (Anchor Diagonal Fisher — 1D per-neuron fp64 ~11 MB total, per-(corpus, estimator) atomic shards!)
            fisher_by_corpus: Dict[str, Dict[str, Any]] = {}
            fisher_meta: Dict[str, Any] = {}
            stage2_plan = [
                ("math_anchor_gen", math_f_toks),
                ("math_human_gold", math_f_toks),
                ("wikitext_fisher_m1024", wt_f_toks),
            ]
            for c_idx, (cn, tgt_toks) in enumerate(stage2_plan):
                fisher_by_corpus[cn] = {}
                fisher_meta[cn] = {}
                for e_idx, (en, fn_est) in enumerate([
                    ("F_exact_tok", compute_f_exact_tok_fp32),
                    ("F_true_sampled_tok", compute_f_true_sampled_tok_fp32),
                ]):
                    ce_path = shard_dir / f"stage2_fisher_{anchor_slug}_{cn}_{en}_{afp}.pt"
                    loaded_ce = None
                    if (not force) and ce_path.exists():
                        cand = torch.load(ce_path, map_location="cpu", weights_only=False)
                        if cand.get("run_fingerprint") == afp and cand.get("run_fingerprint_full") == afp_full:
                            loaded_ce = cand
                    if loaded_ce is not None:
                        fisher_by_corpus[cn][en] = loaded_ce["fisher"]
                        fisher_meta[cn][en] = loaded_ce["meta"]
                        _log(f"[{anchor_slug}] Resumed Stage 2 Fisher shard: {cn} / {en}")
                    else:
                        _log(f"[{anchor_slug}] Stage 2 Diagonal Fisher on {cn} / {en} (target_tokens={tgt_toks})...")
                        f_est, m_est = fn_est(
                            model, adapter, corpora[cn], probe_layers, device=device,
                            target_tokens=tgt_toks, seed=seed + 100 * c_idx + (e_idx + 1),
                        )
                        tmp_ce = ce_path.with_suffix(".pt.tmp")
                        torch.save(
                            {
                                "run_fingerprint": afp,
                                "run_fingerprint_full": afp_full,
                                "corpus": cn,
                                "estimator": en,
                                "fisher": f_est,
                                "meta": m_est,
                            },
                            tmp_ce,
                        )
                        os.replace(tmp_ce, ce_path)
                        fisher_by_corpus[cn][en] = f_est
                        fisher_meta[cn][en] = m_est

            # Stream ONE target transition at a time (peak Host RAM <= 65 GB!)
            specs_by_key = {sp.key: sp for sp in group}
            target_frob_norms: Dict[str, float] = {lead.key: float(lead_delta_frob)}
            s_ref_cache_key: Optional[str] = None
            s_ref_delta_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]] = None

            for tr_idx, sp in enumerate(group):
                tr_cfg = {
                    "anchor_fp_full": afp_full,
                    "transition_key": sp.key,
                    "target_repo": sp.target.repo_id,
                    "target_sha": sp.target.pinned_sha,
                    "model_d_reference_key": sp.model_d_reference_key,
                    "norm_match_targets": list(sp.norm_match_targets),
                    "seed": int(seed + 1000 * (tr_idx + 1)),
                }
                tr_fp_info = compute_dependency_fingerprint(tr_cfg, dependency_files=dep_files)
                tr_fp = tr_fp_info["run_fingerprint"]
                tr_fp_full = tr_fp_info["run_fingerprint_full"]
                tr_shard = shard_dir / f"transition_{sp.key}_{tr_fp}.json"
                tr_cached = load_verified_cache(tr_shard, tr_fp, tr_fp_full, force=force)
                if tr_cached is not None:
                    transitions_out[sp.key] = tr_cached
                    frob_c = tr_cached.get("primary", {}).get("curvature", {}).get("delta_mlp_frob_norm")
                    if frob_c is not None:
                        target_frob_norms[sp.key] = float(frob_c)
                    _log(f"[{sp.key}] Resumed verified transition shard")
                    continue

                is_d_id = bool(sp.model_d_reference_key == sp.key)
                # Load/free Model D reference lazily; never duplicate it when running Instruct itself!
                if sp.model_d_reference_key and (not is_d_id):
                    if s_ref_cache_key != sp.model_d_reference_key:
                        if s_ref_delta_cpu is not None:
                            del s_ref_delta_cpu
                            s_ref_delta_cpu = None
                            gc.collect()
                        ref_spec = specs_by_key[sp.model_d_reference_key]
                        w_ref_raw, _ = extract_mlp_weights_hf(
                            ref_spec.target, all_layers, shard_dir=shard_dir,
                            evict_cache=evict_cache, force=force, as_float32=False,
                        )
                        s_ref_delta_cpu = _compute_delta_pop_from_target(w_ref_raw, w_anchor_cpu)
                        del w_ref_raw
                        s_ref_cache_key = sp.model_d_reference_key
                else:
                    if s_ref_delta_cpu is not None:
                        del s_ref_delta_cpu
                        s_ref_delta_cpu = None
                        s_ref_cache_key = None
                        gc.collect()

                _log(f"[{sp.key}] Streaming target weights & evaluating curvature/Fisher (dtype={sp.native_dtype_pair})...")
                tr_sub_dir = shard_dir / f"_sub_{sp.key}_{tr_fp}"

                if sp.is_bf16_to_f32:
                    # Prime local .pt shard once & capture metadata, then stream via loader so RAM <= 61 GB!
                    _w_prime, w_meta = extract_mlp_weights_hf(
                        sp.target, all_layers, shard_dir=shard_dir,
                        evict_cache=evict_cache, force=force, as_float32=True,
                    )
                    del _w_prime
                    gc.collect()

                    def _load_f32_target(target_spec: CheckpointSpec = sp.target) -> Dict[Tuple[int, str], torch.Tensor]:
                        w_out, _ = extract_mlp_weights_hf(
                            target_spec, all_layers, shard_dir=shard_dir,
                            evict_cache=False, force=False, as_float32=True,
                        )
                        return w_out

                    _log(f"[{sp.key}] Running BF16->F32 native primary + SEPARATE sensitivity_bf16_cast (streamed)...")
                    bf16_f32_res = evaluate_bf16_to_f32_transition_primary_and_cast_sensitivity(
                        model, adapter, corpora, fisher_by_corpus, w_anchor_cpu, None,
                        probe_layers, device=device, pad_token_id=pad_id, s_ref_dict=s_ref_delta_cpu,
                        k_cont=k_cont, k_discrete=k_disc, k_c1=k_c1, k_c2=k_c2,
                        k_fisher_null=k_fisher_null, bisect_steps=bisect_steps, n_boot=n_boot,
                        max_batch_size=effective_bs, seed=seed + 1000 * (tr_idx + 1),
                        resume_dir=tr_sub_dir, resume_fp=tr_fp, force=force,
                        w_target_f32_loader=_load_f32_target,
                    )
                    curv_primary = bf16_f32_res["primary"]["curvature"]
                    fisher_primary = bf16_f32_res["primary"]["diagonal_fisher"]
                    sensitivity_bf16_cast = bf16_f32_res["sensitivity_bf16_cast"]
                    target_frob_norms[sp.key] = float(curv_primary["delta_mlp_frob_norm"])
                    norm_matched_controls: Dict[str, Any] = {}
                else:
                    w_tgt_raw, w_meta = extract_mlp_weights_hf(
                        sp.target, all_layers, shard_dir=shard_dir,
                        evict_cache=evict_cache, force=force, as_float32=False,
                    )
                    dw_primary = _compute_delta_pop_from_target(w_tgt_raw, w_anchor_cpu)
                    del w_tgt_raw
                    gc.collect()
                    try:
                        curv_primary = evaluate_transition_curvature_bundle(
                            model, adapter, corpora, w_anchor_cpu, dw_primary,
                            use_bf16_nulls=True, device=device, pad_token_id=pad_id,
                            s_ref_dict=(None if is_d_id else s_ref_delta_cpu),
                            is_model_d_identity=is_d_id,
                            k_cont=k_cont, k_discrete=k_disc, k_c1=k_c1, k_c2=k_c2,
                            bisect_steps=bisect_steps, n_boot=n_boot,
                            max_batch_size=effective_bs, seed=seed + 1000 * (tr_idx + 1),
                            resume_dir=tr_sub_dir, resume_fp=tr_fp, force=force,
                        )
                        dw_probe = {l: {p: dw_primary[(l, p)] for p in PROJECTIONS} for l in probe_layers}
                        fisher_primary = evaluate_diagonal_fisher_alignment(
                            fisher_by_corpus, w_anchor_probe, dw_probe, probe_layers,
                            use_bf16_nulls=True, k_null=k_fisher_null,
                            bisect_steps=bisect_steps, seed=seed + 1000 * (tr_idx + 1), device=device,
                        )
                        del dw_probe
                        sensitivity_bf16_cast = None
                        target_frob_norms[sp.key] = float(curv_primary["delta_mlp_frob_norm"])

                        # Norm-scaled controls for mixed comparator (`qwen25_base_to_instruct`) using scalar norms!
                        norm_matched_controls = {}
                        for tgt_key in sp.norm_match_targets:
                            if tgt_key not in target_frob_norms:
                                # Compute scalar norm cleanly from disk-cached weights if target was somehow skipped
                                if tgt_key in specs_by_key:
                                    wt_nm, _ = extract_mlp_weights_hf(
                                        specs_by_key[tgt_key].target, all_layers, shard_dir=shard_dir,
                                        evict_cache=evict_cache, force=force, as_float32=False,
                                    )
                                    dw_nm = _compute_delta_pop_from_target(wt_nm, w_anchor_cpu)
                                    target_frob_norms[tgt_key] = compute_delta_frob_norm_fp64(dw_nm)
                                    del wt_nm, dw_nm
                                    gc.collect()
                                else:
                                    continue
                            tgt_frob = float(target_frob_norms[tgt_key])
                            dw_scaled, scale_meta = scale_delta_to_target_norm_continuous(dw_primary, tgt_frob)
                            dw_scaled_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in dw_scaled.items()}
                            kl_scaled = {
                                cn: compute_finite_step_secant_kl(
                                    model, adapter, corpora[cn], dw_scaled_gpu, device=device,
                                    pad_token_id=pad_id, max_batch_size=effective_bs, scale=1.0,
                                )
                                for cn in ("math_anchor_gen", "math_human_gold", "wikitext_matched")
                            }
                            del dw_scaled_gpu
                            _empty_cuda_cache(device)
                            dw_scaled_probe = {l: {p: dw_scaled[(l, p)] for p in PROJECTIONS} for l in probe_layers}
                            fisher_scaled = evaluate_diagonal_fisher_alignment(
                                fisher_by_corpus, w_anchor_probe, dw_scaled_probe, probe_layers,
                                use_bf16_nulls=False, k_null=k_fisher_null,
                                bisect_steps=bisect_steps, seed=seed + 9000 + tr_idx, device=device,
                            )
                            norm_matched_controls[f"scaled_to_{tgt_key}"] = {
                                "matched_target_key": tgt_key,
                                "scale_meta": scale_meta,
                                "full_step_kl_at_matched_norm": kl_scaled,
                                "diagonal_fisher_continuous_null": fisher_scaled,
                            }
                            del dw_scaled, dw_scaled_probe
                            gc.collect()
                    finally:
                        del dw_primary
                        gc.collect()
                        _empty_cuda_cache(device)

                tr_payload = {
                    "run_fingerprint": tr_fp,
                    "run_fingerprint_full": tr_fp_full,
                    "scoping": sp.scoping_metadata(),
                    "target_weight_extraction_meta": w_meta,
                    "frozen_support_sha256": s0_meta["frozen_support_sha256"],
                    "primary": {
                        "curvature": curv_primary,
                        "diagonal_fisher": fisher_primary,
                        "fisher_estimator_meta": fisher_meta,
                    },
                    "sensitivity_bf16_cast": sensitivity_bf16_cast,
                    "norm_matched_controls": norm_matched_controls if norm_matched_controls else None,
                }
                atomic_write_json(tr_shard, sanitize_json(tr_payload))
                transitions_out[sp.key] = tr_payload

            if s_ref_delta_cpu is not None:
                del s_ref_delta_cpu
                gc.collect()
        finally:
            del model, adapter
            gc.collect()
            _empty_cuda_cache(device)
            if evict_cache:
                _evict_hf_repo_cache(lead.anchor.repo_id)

    # Compute pre-registered verdicts per RL transition in this family
    verdicts: Dict[str, Any] = {}
    if family == "qwen25_7b":
        comp_tr = transitions_out.get("qwen25_base_to_instruct")
        s1c_ok = bool(stage1c_by_anchor.get("qwen25_7b_base", {}).get("all_passed", False))
        for rl_key in ("qwen25_base_to_orz", "qwen25_base_to_simplerl"):
            if rl_key in transitions_out:
                verdicts[rl_key] = classify_crossfam_verdict(
                    family=family,
                    stage1c_passed=s1c_ok,
                    rl_transition_key=rl_key,
                    rl_curvature=transitions_out[rl_key]["primary"]["curvature"],
                    rl_fisher_eval=transitions_out[rl_key]["primary"]["diagonal_fisher"],
                    comparator_curvature=comp_tr["primary"]["curvature"] if comp_tr else None,
                    comparator_fisher_eval=comp_tr["primary"]["diagonal_fisher"] if comp_tr else None,
                )
    elif family == "llama31_tulu3_8b":
        s1c_ok = bool(stage1c_by_anchor.get("llama31_tulu3_8b_dpo", {}).get("all_passed", False))
        if "tulu3_dpo_to_rlvr" in transitions_out:
            verdicts["tulu3_dpo_to_rlvr"] = classify_crossfam_verdict(
                family=family,
                stage1c_passed=s1c_ok,
                rl_transition_key="tulu3_dpo_to_rlvr",
                rl_curvature=transitions_out["tulu3_dpo_to_rlvr"]["primary"]["curvature"],
                rl_fisher_eval=transitions_out["tulu3_dpo_to_rlvr"]["primary"]["diagonal_fisher"],
                comparator_curvature=None,
                comparator_fisher_eval=None,
            )

    final_payload = {
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_full,
        "provenance": {
            **backend_info,
            **get_git_provenance(),
            "numpy_version": str(np.__version__),
            "python_version": platform.python_version(),
        },
        "config": cfg,
        "startup_gates": startup_gates_by_anchor,
        "stage1c_precision_gates": stage1c_by_anchor,
        "transitions": transitions_out,
        "verdicts": verdicts,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(fam_final_path, sanitize_json(final_payload))
    atomic_write_json(fam_canonical_path, sanitize_json(final_payload))
    _log(f"[{family}] Saved final results -> {fam_final_path} ({final_payload['elapsed_sec']:.1f}s)")
    return final_payload


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V7 Kill-Test A-CrossFamily: Qwen2.5-7B & Llama-3.1-Tulu-3-8B")
    p.add_argument(
        "--families",
        type=str,
        default="qwen25_7b,llama31_tulu3_8b",
        help="Comma-separated families to run (qwen25_7b, llama31_tulu3_8b).",
    )
    p.add_argument(
        "--include-tulu-sft-dpo",
        action="store_true",
        help="Also evaluate optional tulu3_sft_to_dpo transition on llama31_tulu3_8b.",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v7_exp_a_crossfam",
        help="Output directory for atomic shards and final JSON summaries (smoke auto-isolated to <out-dir>/smoke).",
    )
    p.add_argument("--smoke", action="store_true", help="Fast smoke run with reduced sample sizes (auto-isolated to <out-dir>/smoke).")
    p.add_argument("--force", action="store_true", help="Ignore cached shards and recompute.")
    p.add_argument("--device", type=str, default="auto", help="Torch device ('auto', 'cuda', 'cpu').")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed.")
    p.add_argument(
        "--wikitext-fisher-tokens",
        type=int,
        default=DEFAULT_WIKITEXT_FISHER_TOKENS,
        help="Target stratified token budget for WikiText diagonal Fisher (default 1024).",
    )
    p.add_argument("--no-evict-cache", action="store_true", help="Keep downloaded HF weights on disk.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    enforce_pure_fp32_no_tf32()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    base_out = Path(args.out_dir)
    out_dir = (base_out / "smoke") if (bool(args.smoke) and base_out.name != "smoke") else base_out
    out_dir.mkdir(parents=True, exist_ok=True)
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    summary: Dict[str, Any] = {}
    for fam in families:
        res = run_family_crossfam(
            family=fam,
            out_dir=out_dir,
            device=device,
            include_tulu_sft_dpo=bool(args.include_tulu_sft_dpo),
            smoke=bool(args.smoke),
            force=bool(args.force),
            seed=int(args.seed),
            wikitext_fisher_tokens=int(args.wikitext_fisher_tokens),
            evict_cache=not bool(args.no_evict_cache),
        )
        summary[fam] = res["verdicts"]

    atomic_write_json(out_dir / "v7_exp_a_crossfam_summary.json", sanitize_json(summary))
    _log(f"All requested families finished. Verdicts: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
