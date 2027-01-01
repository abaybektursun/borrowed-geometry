"""V7 Kill-Test A-Controlled: Same-Harness Controlled Training on `allenai/Olmo-3-1025-7B`
to Disentangle Why RL vs. SFT Fisher Geometry Diverges (`R_off` & Diagonal Fisher Sign Flip).

Gate-1 hardened implementation (`V7_IRREFUTABLE_FINDINGS_PLAN.md` Suite 3 / A.1,
all Codex & Neon Gate-1 P0/P1 blockers resolved):
  - **Single Shared Anchor (`allenai/Olmo-3-1025-7B`, 32L, `probe_layers=(4, 12, 20, 28)`,
    `eos=(100257, 100265)`):** Every controlled arm starts from the EXACT same Base weights,
    stored ONCE on CPU in native `bf16` (`13.6 GiB`), keeping peak host RAM `<= 125–138 GiB`
    and peak GPU VRAM `< 50 GiB` with active gradient checkpointing (`model.train()`, 0 dropout)
    and true CPU `fp32` gradient accumulation across micro-batches.
  - **Disjoint Math Prompt Pool (`>= 16,384` problems, 1 epoch, 0 repeats):**
      Built from `openai/gsm8k` train (`7,473`) + `meta-math/MetaMathQA` train (deduplicated
      against `gsm8k_train` & `gsm8k_test` BEFORE capping, with `MATH-lighteval` fallback),
      strictly numeric-only (rejecting symbolic LaTeX like `\\sqrt{2}`, `2^3`) and raising
      `ValueError` if the non-smoke pool falls below `16,384`.
  - **All Hypotheses Cleanly Isolated Inside ONE Training Harness:**
      * Arm 0 — `score_noise_null`: Unfiltered ancestral `T=1.0, top_p=1.0, top_k=0` Base
        rollouts with CONSTANT per-sequence denominator (`N_seq_in_step * CONST_TOKEN_SCALE`)
        so `E[grad L_null(theta_0)] == 0` identically even on variable-length EOS sequences!
      * Arm 1 — `off_policy_pos`: Off-policy gold solutions (NEVER truncated mid-solution!)
        length-matched (`0.5 <= len_gold / len_on <= 2.0`) on the EXACT same ordered prompt
        list as Arm 2, with seamless 1-epoch continuation past `fixed_budget` to reach
        `3.34`, `15.0`, and `50.0`.
      * Arm 2 — `on_policy_pos_reweighted`: Verified-correct Base rollouts on the EXACT same
        ordered prompt list, keeping every prompt's `n_correct` group intact with exact
        combined-step weight normalization (`1 / n_correct(prompt)` summing to `1.0` per prompt).
      * Arm 3 — `samebuf_grpo`: Signed centered group advantage `A_i = (r_i - r_bar)/(sigma_r + eps)`
        with intact 8-rollout groups, fail-loud `old_log_probs`, active PPO clipping metric
        (`surr2 < surr1`), and exact zero-advantage step skipping (zero optimizer/WD/moment mutation).
      * Arm 4 — `live_grpo` vs. Arm 5 — `live_rft`: Live-refreshed rollouts every `K=16` steps
        on the EXACT SAME prompt stream as `samebuf_grpo`, exact token-budget stopping, and
        graceful advancement past zero-correct refresh chunks in `live_rft`.
      * H4 4-Way Optimizer Contrast (on `off_policy_pos`, up to radius `50.0` AND fixed budget):
        `opt_adamw_wd01` (`wd=0.1`), `opt_adamw_wd00` (`wd=0.0`), `opt_sgd_mom09` (`mom=0.9, wd=0`),
        `opt_sgd_mom00` (`mom=0.0, wd=0`), with 1D RMSNorm weights excluded from weight decay,
        deterministic 3-step SGD LR calibration so ALL 4 optimizers cleanly cross `3.34 / 15 / 50`,
        and exact `tau*`-interpolated H4 attribution (`DeltaW_interp == DeltaW_grad + DeltaW_wd`).
  - **End-to-End Parity Gate + Inline Pure-FP32 Eval (`0 GiB` temp delta disk) + Full Fingerprinting:**
      Tests `FP32MasterOptimizer` itself (no bypass), REAL multi-microbatch (`grad_accum=2`)
      true-`fp32` grad accumulation, per-step grad cosine (`> 0.99`, rel norm `< 0.05`) and
      3-step update cosine (`> 0.985` AdamW, `> 0.995` SGD). Evaluates checkpoints inline on
      pure-`fp32` Base weights with precomputed Base `h0` for secant KL, fixed `domain_selectivity`
      key (`f"{m_corp}_over_wiki"`), optional `--include-v6-bridge`, full dependency/hyperparam
      fingerprints on every cache & shard, and resumable step state via `--resume-state`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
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
    sha256_json_obj,
)
from studies.clean_neuron_evolution.v7_findings import v7_exp_a_crossfam_fisher as cf

THIS_SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_VERSION: str = "v7_exp_a_controlled_v3_gate1_r2"

# ---------------------------------------------------------------------------
# 1. Constants, Anchor Spec & Controlled Arm Registry
# ---------------------------------------------------------------------------

PROJECTIONS: Tuple[str, ...] = cf.PROJECTIONS
OLMO3_REPO_ID: str = "allenai/Olmo-3-1025-7B"
OLMO3_PINNED_SHA: str = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
OLMO3_N_LAYERS: int = 32
OLMO3_PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
OLMO3_EOS_TOKEN_IDS: Tuple[int, ...] = (100257, 100265)
BASE_ROLLOUT_STOP_STRINGS: Tuple[str, ...] = ("\n\nQuestion:", "\nQuestion:")

DEFAULT_PILOT_SEEDS: Tuple[int, ...] = (101,)
DEFAULT_CONFIRM_SEEDS: Tuple[int, ...] = (101, 102, 103)
DEFAULT_PRIMARY_ADAM_LR: float = 5e-5
DEFAULT_CONFIRM_ADAM_LRS: Tuple[float, ...] = (5e-5, 2e-5)
DEFAULT_PRIMARY_SGD_LR: Optional[float] = None  # Calibrated automatically against AdamW step norm!
DEFAULT_CONFIRM_SGD_LRS: Tuple[Optional[float], ...] = (None,)

DEFAULT_RADII_DATA_RL: Tuple[float, ...] = (3.34, 15.0)
DEFAULT_RADII_OPT_H1: Tuple[float, ...] = (3.34, 15.0, 50.0)
DEFAULT_RADII_CONFIRM: Tuple[float, ...] = (3.34,)

DEFAULT_MAX_PROMPT_POOL: int = 16384
DEFAULT_PILOT_STATIC_PROMPTS: int = 2048
DEFAULT_PILOT_TOKEN_BUDGET: int = 262144
DEFAULT_PROMPTS_PER_STEP: int = 4
DEFAULT_REFRESH_INTERVAL: int = 16
DEFAULT_GROUP_SIZE: int = 8
DEFAULT_GRPO_CLIP_EPS: float = 0.2
DEFAULT_GRAD_CLIP_NORM: float = 1.0
DEFAULT_SGD_GRAD_CLIP_NORM: float = 100.0
DEFAULT_WARMUP_STEPS: int = 8
DEFAULT_MAX_SEQ_LEN: int = 768
DEFAULT_MAX_GEN_TOKENS: int = 384
DEFAULT_SCORE_NOISE_TOKEN_SCALE: float = 128.0
DEFAULT_MATH_FISHER_TOKENS: int = 512
DEFAULT_WIKI_FISHER_TOKENS: int = 1024
DEFAULT_K_NULL: int = 10
DEFAULT_MAX_STEPS_PER_ARM: int = 1200
DEFAULT_MAX_LIVE_REFRESHES: int = 48
DEFAULT_MIN_FREE_DISK_GB: float = 40.0
DEFAULT_OUT_DIR: str = "studies/clean_neuron_evolution/results/v7/exp_a_controlled"


@dataclass(frozen=True)
class AnchorSpec:
    repo_id: str = OLMO3_REPO_ID
    revision: str = "main"
    pinned_sha: str = OLMO3_PINNED_SHA
    model_type: str = "olmo3"
    native_dtype: Literal["bfloat16", "float32"] = "bfloat16"
    n_layers: int = OLMO3_N_LAYERS
    probe_layers: Tuple[int, ...] = OLMO3_PROBE_LAYERS
    eos_token_ids: Tuple[int, ...] = OLMO3_EOS_TOKEN_IDS


@dataclass(frozen=True)
class ArmSpec:
    name: str
    hypothesis_axis: str
    data_source: Literal[
        "score_noise_unfiltered",
        "off_policy_gold",
        "on_policy_pos_reweighted",
        "samebuf_grpo",
        "live_grpo",
        "live_rft",
    ]
    objective: Literal["nll", "score_noise_nll", "weighted_nll", "grpo_clip"]
    optimizer_kind: Literal["adamw", "sgd"]
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    momentum: float = 0.0
    live_refresh: bool = False
    default_radii_pilot: Tuple[float, ...] = DEFAULT_RADII_DATA_RL
    default_radii_confirm: Tuple[float, ...] = DEFAULT_RADII_CONFIRM
    description: str = ""


ARM_SPECS: Dict[str, ArmSpec] = {
    "score_noise_null": ArmSpec(
        name="score_noise_null",
        hypothesis_axis="null_score_noise",
        data_source="score_noise_unfiltered",
        objective="score_noise_nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_DATA_RL,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description=(
            "Unfiltered ancestral T=1.0, top_p=1.0, top_k=0 Base rollouts with constant "
            "per-sequence denominator (exact E[grad log p] == 0 even on variable-length EOS!)."
        ),
    ),
    "off_policy_pos": ArmSpec(
        name="off_policy_pos",
        hypothesis_axis="H2_off_policy",
        data_source="off_policy_gold",
        objective="nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_OPT_H1,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="Off-policy gold correct solutions on exact same ordered eligible prompt list, length-matched, 1 epoch.",
    ),
    "on_policy_pos_reweighted": ArmSpec(
        name="on_policy_pos_reweighted",
        hypothesis_axis="H2_on_policy",
        data_source="on_policy_pos_reweighted",
        objective="weighted_nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_DATA_RL,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="Verified-correct Base rollouts reweighted by 1/n_correct(prompt) with exact combined-step denominator.",
    ),
    "samebuf_grpo": ArmSpec(
        name="samebuf_grpo",
        hypothesis_axis="H3_samebuf_grpo",
        data_source="samebuf_grpo",
        objective="grpo_clip",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_DATA_RL,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="Signed centered group advantage GRPO (clip=0.2, beta=0, intact groups, zero-adv step skip) on exact static buffer.",
    ),
    "live_grpo": ArmSpec(
        name="live_grpo",
        hypothesis_axis="H3_live_grpo",
        data_source="live_grpo",
        objective="grpo_clip",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=True,
        default_radii_pilot=DEFAULT_RADII_DATA_RL,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="Live-refreshed GRPO every K steps on exact shared prompt stream (clip=0.2, beta=0).",
    ),
    "live_rft": ArmSpec(
        name="live_rft",
        hypothesis_axis="H3_live_rft",
        data_source="live_rft",
        objective="weighted_nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=True,
        default_radii_pilot=DEFAULT_RADII_DATA_RL,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="Live-refreshed prompt-reweighted correct-only NLL every K steps on exact shared prompt stream.",
    ),
    "opt_adamw_wd01": ArmSpec(
        name="opt_adamw_wd01",
        hypothesis_axis="H4_optimizer",
        data_source="off_policy_gold",
        objective="nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_OPT_H1,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="H4 optimizer contrast: AdamW (beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1) on off_policy_pos.",
    ),
    "opt_adamw_wd00": ArmSpec(
        name="opt_adamw_wd00",
        hypothesis_axis="H4_optimizer",
        data_source="off_policy_gold",
        objective="nll",
        optimizer_kind="adamw",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.0,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_OPT_H1,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="H4 optimizer contrast: AdamW (beta1=0.9, beta2=0.95, eps=1e-8, wd=0.0) isolating weight decay.",
    ),
    "opt_sgd_mom09": ArmSpec(
        name="opt_sgd_mom09",
        hypothesis_axis="H4_optimizer",
        data_source="off_policy_gold",
        objective="nll",
        optimizer_kind="sgd",
        momentum=0.9,
        weight_decay=0.0,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_OPT_H1,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="H4 optimizer contrast: calibrated SGD (momentum=0.9, wd=0.0) isolating 2nd-moment whitening.",
    ),
    "opt_sgd_mom00": ArmSpec(
        name="opt_sgd_mom00",
        hypothesis_axis="H4_optimizer",
        data_source="off_policy_gold",
        objective="nll",
        optimizer_kind="sgd",
        momentum=0.0,
        weight_decay=0.0,
        live_refresh=False,
        default_radii_pilot=DEFAULT_RADII_OPT_H1,
        default_radii_confirm=DEFAULT_RADII_CONFIRM,
        description="H4 optimizer contrast: calibrated plain SGD (momentum=0.0, wd=0.0) isolating 1st-moment averaging.",
    ),
}

PILOT_DEFAULT_ARMS: Tuple[str, ...] = (
    "score_noise_null",
    "off_policy_pos",
    "on_policy_pos_reweighted",
    "samebuf_grpo",
    "live_grpo",
    "live_rft",
    "opt_adamw_wd00",
    "opt_sgd_mom09",
    "opt_sgd_mom00",
)

CONFIRM_DEFAULT_ARMS: Tuple[str, ...] = (
    "score_noise_null",
    "off_policy_pos",
    "on_policy_pos_reweighted",
    "samebuf_grpo",
    "live_grpo",
    "live_rft",
    "opt_adamw_wd00",
    "opt_sgd_mom09",
    "opt_sgd_mom00",
)

ALL_ARMS: Tuple[str, ...] = tuple(ARM_SPECS.keys())


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V7-ExpA-Controlled] {msg}", flush=True)


def _empty_cuda_cache(device: Optional[torch.device]) -> None:
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def _format_radius_tag(radius: float) -> str:
    return f"r{float(radius):.2f}".replace(".", "p")


def _format_lr_tag(lr: float) -> str:
    return f"{float(lr):.2e}".replace("+", "").replace("-", "m").replace(".", "p")


def _get_code_dependency_paths() -> List[Path]:
    return get_core_scientific_helper_paths([THIS_SCRIPT_PATH, Path(cf.__file__).resolve()])


def compute_artifact_fingerprint(config: Mapping[str, Any]) -> str:
    """Compute dependency-hashed full SHA-256 fingerprint across code + config + script version."""
    payload = {"script_version": SCRIPT_VERSION, **dict(config)}
    fp_info = compute_dependency_fingerprint(
        config=payload,
        dependency_files=_get_code_dependency_paths(),
        include_v6_common=True,
    )
    return str(fp_info["run_fingerprint_full"])


def check_free_disk_space(path: Path, min_free_gb: float = DEFAULT_MIN_FREE_DISK_GB) -> Dict[str, float]:
    """Fail loudly at startup if container disk lacks sufficient free space."""
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    free_gb = float(usage.free) / float(1024 ** 3)
    total_gb = float(usage.total) / float(1024 ** 3)
    if free_gb < float(min_free_gb):
        raise RuntimeError(
            f"Insufficient free disk space at {path}: {free_gb:.1f} GiB free < required {min_free_gb:.1f} GiB "
            f"(total={total_gb:.1f} GiB)."
        )
    return {"free_gib": free_gb, "total_gib": total_gb, "min_required_gib": float(min_free_gb)}


def assert_zero_active_dropout(model: nn.Module) -> None:
    """Assert zero active dropout modules so `model.train()` is deterministic while enabling grad checkpointing."""
    cfg = getattr(model, "config", None)
    for attr in ("attention_dropout", "hidden_dropout", "resid_pdrop", "embd_pdrop", "attn_pdrop", "dropout"):
        val = getattr(cfg, attr, None)
        if val is not None and float(val) != 0.0:
            raise AssertionError(f"Model config has nonzero {attr}={val}; cannot use model.train() deterministically!")
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout) and float(getattr(mod, "p", 0.0)) != 0.0:
            raise AssertionError(f"Model module {name} has nonzero Dropout(p={mod.p})!")


@contextlib.contextmanager
def _temporary_attn_implementation(model: nn.Module, attn_impl: Optional[str]) -> Iterator[None]:
    """Temporarily switch HF attention implementation (e.g., `sdpa` during bf16 generation, restoring `eager`)."""
    cfg = getattr(model, "config", None)
    if cfg is None or attn_impl is None or not hasattr(cfg, "_attn_implementation"):
        yield
        return
    prev = getattr(cfg, "_attn_implementation", None)
    if prev == attn_impl:
        yield
        return
    try:
        cfg._attn_implementation = attn_impl
        yield
    finally:
        cfg._attn_implementation = prev


def get_base_param_fp32(
    base_params_cpu: Mapping[str, torch.Tensor],
    name: str,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Reconstruct `W_base_fp32` on the fly from the single CPU base parameter snapshot (bf16 on 7B!)."""
    t = base_params_cpu[name]
    if device is None:
        return t.to(dtype=torch.float32)
    return t.to(device=device, dtype=torch.float32)


def extract_base_mlp_probe_fp32(
    base_params_cpu: Mapping[str, torch.Tensor],
    mlp_name_to_key: Mapping[str, Tuple[int, str]],
    probe_layers: Sequence[int],
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract ONLY the probe layers' base MLP weights in `fp32` (4/32 layers = 2.0 GiB on 7B!)."""
    probe_set = {int(l) for l in probe_layers}
    out: Dict[int, Dict[str, torch.Tensor]] = {int(l): {} for l in probe_layers}
    for name, (li, proj) in mlp_name_to_key.items():
        if li in probe_set:
            out[li][proj] = get_base_param_fp32(base_params_cpu, name)
    return out


# ---------------------------------------------------------------------------
# 2. Disjoint Math Prompt Pool & Strict Numeric Answer Verifier
# ---------------------------------------------------------------------------

_SYMBOLIC_REJECT_RE = re.compile(
    r"\\sqrt|\\pi|\\infty|\\pm|\\sin|\\cos|\\tan|\\log|\\ln|\\cdot|\\times|\^|±|√|π|∞"
)
_COMPOUND_ARITH_OR_CONJ_RE = re.compile(
    r"(?:\d\s*(?:\+|\*|\=|−|–|—|\b(?:or|and|to|vs|versus)\b)\s*[-+]?\$?\d)"
    r"|(?:\d\s+-\s+\$?\d)"
    r"|(?:\d-\d)"
    r"|(?:\d\s+\$?\d)",
    flags=re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_\^\\])[-+]?\$?\d[\d,]*(?:\.\d+)?%?(?:/\d[\d,]*)?(?![A-Za-z0-9_\^])"
)
# Trailing units MUST be alphabetic words ONLY — NEVER digits, arithmetic operators, or conjunctions with numbers!
_LEADING_NUMERIC_WITH_UNITS_RE = re.compile(
    r"^\s*"
    r"([-+]?\$?\d[\d,]*(?:\.\d+)?%?(?:/\d[\d,]*)?|[-+]?\\(?:d|t)?frac\{[^}]+\}\{[^}]+\})"
    r"(?:\s+[A-Za-z][A-Za-z\s\(\)\%\$]*)?"
    r"[\.\,\;\:\!\?\s]*$"
)


def normalize_prompt_text(text: str) -> str:
    """Canonical normalization for strict train/test prompt deduplication."""
    s = str(text).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s\d\+\-\*\/\=\.\,\?\!\(\)]", "", s)
    return s.strip()


def truncate_at_stop_strings(
    text: str,
    stop_strings: Sequence[str] = BASE_ROLLOUT_STOP_STRINGS,
) -> str:
    """Truncate Base model completions at the earliest stop string (e.g. `\\nQuestion:`)."""
    s = str(text)
    cut = len(s)
    for st in stop_strings:
        idx = s.find(st)
        if 0 <= idx < cut:
            cut = idx
    return s[:cut]


def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _is_symbolic_candidate(cand: str) -> bool:
    """Return True if candidate contains symbolic math or compound arithmetic/conjunctive expressions
    (`\\sqrt{2}`, `2^3`, `2 + 3`, `2 - 3`, `2 * 3`, `2 or 3`, `2 and 3`) that must NOT be coerced to float."""
    s = str(cand).strip()
    if not s:
        return True
    if _SYMBOLIC_REJECT_RE.search(s):
        return True
    # Reject algebraic/compound arithmetic expressions containing operators other than leading sign or simple a/b fraction
    s_no_frac = re.sub(r"\\(?:d|t)?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    body = s_no_frac[1:] if s_no_frac.startswith(("+", "-")) else s_no_frac
    if re.search(r"[+\*=−–—]", body):
        return True
    # Reject binary subtraction (e.g. `2 - 3`, `5-2`) or compound/conjunctive multi-number expressions (`2 or 3`, `2 and 3`, `2 3`)
    if _COMPOUND_ARITH_OR_CONJ_RE.search(s_no_frac):
        return True
    # Reject chained fractions (`2/3/4`) or spaced division with extra operators
    if s_no_frac.count("/") > 1:
        return True
    # Reject more than one numeric literal in candidate (e.g. `2, 3`, `2 or 3`, `2 and 3`)
    if len(_NUM_TOKEN_RE.findall(s_no_frac)) > 1:
        return True
    # Reject variables attached to digits (e.g. `2x`, `x/2`, `3a`)
    if re.search(r"\d[A-Za-z]|[A-Za-z]\d|[A-Za-z]\s*/\s*\d|\d\s*/\s*[A-Za-z]", s_no_frac):
        return True
    return False


def _extract_clean_numeric_from_candidate(cand: str) -> Optional[str]:
    """Parse exact numeric candidate or `<numeric> <plain alphabetic trailing units>`, rejecting symbolic/compound expressions."""
    s = str(cand).strip().rstrip(".,;:!?")
    if not s:
        return None
    if _is_symbolic_candidate(s):
        return None
    if parse_numeric_value(s) is not None:
        return s
    m = _LEADING_NUMERIC_WITH_UNITS_RE.match(s)
    if m:
        num_part = m.group(1).strip()
        trailing = s[len(m.group(1)) :].strip()
        # Reject trailing text containing digits, arithmetic ops, or standalone `or`/`and`
        if trailing and (re.search(r"[\d+\*=/\-]", trailing) or re.search(r"\b(?:or|and)\b", trailing, flags=re.IGNORECASE)):
            return None
        if parse_numeric_value(num_part) is not None:
            return num_part
    return None


def extract_numeric_answer(
    text: str,
    stop_strings: Sequence[str] = BASE_ROLLOUT_STOP_STRINGS,
) -> Optional[str]:
    """Extract canonical numeric final answer token, truncating Base multi-question continuations
    and strictly rejecting symbolic or compound expressions (`\\sqrt{2}`, `2^3`, `2 + 3`, `2 or 3`, `2 and 3`, `2 * 3`)."""
    if text is None:
        return None
    s = truncate_at_stop_strings(str(text), stop_strings=stop_strings).strip()
    if not s:
        return None

    # 1. Explicit `#### <ans>` (GSM8K gold) — never fall through if symbolic/compound!
    m_hash = list(re.finditer(r"####\s*([^\n]+)", s))
    if m_hash:
        cand = m_hash[-1].group(1).strip()
        return _extract_clean_numeric_from_candidate(cand)

    # 2. Explicit `Answer: <ans>`, `The answer is: <ans>`, or `The answer is <ans>` — never fall through if symbolic/compound!
    m_ans = list(
        re.finditer(
            r"(?:final\s+)?(?:the\s+)?answer\s*(?:(?:is)?\s*[:=]|is\s+)\s*([^\n]+)",
            s,
            flags=re.IGNORECASE,
        )
    )
    if m_ans:
        cand = m_ans[-1].group(1).strip()
        # Strip any inline sentence continuation after a period followed by space
        cand = re.split(r"\.\s+", cand, maxsplit=1)[0].strip()
        return _extract_clean_numeric_from_candidate(cand)

    # 3. Last `\boxed{...}` (MATH-lighteval) — never fall through if symbolic/compound!
    boxed = _extract_last_boxed(s)
    if boxed is not None:
        return _extract_clean_numeric_from_candidate(boxed)

    # 4. Fallback: last standalone signed numeric/fraction token in final non-empty line
    # Reject if final line (or RHS after last `=`) contains symbolic or compound arithmetic/conjunctive expressions!
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = lines[-1] if lines else s
    if _SYMBOLIC_REJECT_RE.search(tail):
        return None
    # If the final line contains an equation `... = <rhs>`, validate strictly on `<rhs>`
    eval_segment = tail.rsplit("=", 1)[-1].strip() if "=" in tail else tail
    if _COMPOUND_ARITH_OR_CONJ_RE.search(eval_segment):
        return None
    nums = _NUM_TOKEN_RE.findall(eval_segment)
    if len(nums) == 1:
        cand = nums[0].strip()
        if parse_numeric_value(cand) is not None:
            return cand
    elif len(nums) > 1:
        # Reject ambiguous multi-number segments unless the segment ends cleanly with a single numeric token
        # and has NO compound arithmetic/conjunctive operators between numbers!
        if re.search(r"[\+\*−–—]|\b(?:or|and|to|vs|versus)\b", eval_segment, flags=re.IGNORECASE):
            return None
        cand = nums[-1].strip()
        if parse_numeric_value(cand) is not None:
            return cand
    return None


def parse_numeric_value(ans_str: Optional[str]) -> Optional[float]:
    """Parse a strictly numeric answer string into a finite float (rejecting symbolic/compound expressions)."""
    if ans_str is None:
        return None
    raw = str(ans_str).strip()
    if not raw:
        return None
    if _SYMBOLIC_REJECT_RE.search(raw) or _COMPOUND_ARITH_OR_CONJ_RE.search(raw):
        return None
    # Reject internal spaces between digits (`"2 3"`) or internal arithmetic operators (`"2 + 3"`, `"2 * 3"`, `"2 - 3"`)
    raw_body = raw[1:] if raw.startswith(("+", "-")) else raw
    if re.search(r"[+\*=−–—]", raw_body) or re.search(r"\d\s+[-+]?\$?\d", raw):
        return None
    s = raw.replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".,;:!?")
    if s.endswith("%"):
        s = s[:-1]
    if not s:
        return None
    # Handle LaTeX `\frac{a}{b}` strictly when a and b are pure numbers
    m_frac = re.fullmatch(r"([-+]?)\\(?:d|t)?frac\{([^}]+)\}\{([^}]+)\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        num = parse_numeric_value(m_frac.group(2))
        den = parse_numeric_value(m_frac.group(3))
        if num is not None and den is not None and abs(den) > 1e-18:
            val = sign * (num / den)
            return val if math.isfinite(val) else None
        return None
    # Reject any remaining backslash or alphabetic characters (symbolic variables/functions)
    if "\\" in s or re.search(r"[A-Za-z]", s):
        return None
    # Handle simple `a/b` fraction
    if "/" in s:
        if s.count("/") != 1:
            return None
        a_s, b_s = s.split("/", 1)
        try:
            a_v = Decimal(a_s)
            b_v = Decimal(b_s)
            if b_v != 0:
                val = float(a_v / b_v)
                return val if math.isfinite(val) else None
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
        return None
    try:
        val = float(Decimal(s))
        return val if math.isfinite(val) else None
    except (InvalidOperation, ValueError):
        return None


def verify_math_answer(pred_text: str, gold_answer: str, tol: float = 1e-6) -> bool:
    """Strict numeric equivalence verifier between predicted completion and gold answer."""
    gold_val = parse_numeric_value(gold_answer)
    if gold_val is None:
        return False
    pred_ans = extract_numeric_answer(pred_text)
    pred_val = parse_numeric_value(pred_ans)
    if pred_val is None:
        return False
    scale = max(1.0, abs(gold_val))
    return abs(pred_val - gold_val) <= float(tol) * scale


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    source: str
    question: str
    gold_solution_clean: str
    gold_answer: str
    normalized_question: str


def assert_prompt_pool_disjoint_from_eval(
    pool: Sequence[MathProblem],
    eval_questions: Sequence[str],
    extra_excluded_questions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Hard assertion: zero normalized overlap between training pool and eval set, and zero duplicates."""
    eval_norm = {normalize_prompt_text(q) for q in eval_questions if str(q).strip()}
    if extra_excluded_questions:
        eval_norm |= {normalize_prompt_text(q) for q in extra_excluded_questions if str(q).strip()}
    seen: set = set()
    dup_ids: List[str] = []
    leak_ids: List[str] = []
    for prob in pool:
        nq = normalize_prompt_text(prob.question)
        if nq != prob.normalized_question:
            raise AssertionError(f"Problem {prob.problem_id} normalized_question mismatch")
        if nq in seen:
            dup_ids.append(prob.problem_id)
        seen.add(nq)
        if nq in eval_norm:
            leak_ids.append(prob.problem_id)
    if leak_ids:
        raise AssertionError(
            f"DATA LEAKAGE: {len(leak_ids)} training prompts overlap GSM8K eval set! First 5: {leak_ids[:5]}"
        )
    if dup_ids:
        raise AssertionError(
            f"DUPLICATE PROMPTS: {len(dup_ids)} duplicate prompts inside training pool! First 5: {dup_ids[:5]}"
        )
    return {
        "n_pool": int(len(pool)),
        "n_eval_excluded": int(len(eval_norm)),
        "n_overlaps": 0,
        "n_duplicates": 0,
        "passed": True,
    }


def _clean_gold_solution_at_answer(raw_sol: str, gold_ans: str) -> str:
    """Clean gold solution ending strictly at `Answer: <gold_ans>` without ever truncating mid-solution."""
    s = str(raw_sol).strip()
    if "####" in s:
        s = cf.clean_gsm8k_gold_text(s)
    # Trim anything trailing after an explicit final answer marker
    m_the = re.search(r"The answer is:\s*([^\n]+)", s, flags=re.IGNORECASE)
    if m_the:
        s = s[: m_the.start()].rstrip() + f"\nAnswer: {gold_ans}"
    elif re.search(r"Answer:\s*[^\n]+", s):
        m_a = list(re.finditer(r"Answer:\s*([^\n]+)", s))[-1]
        s = s[: m_a.start()].rstrip() + f"\nAnswer: {gold_ans}"
    else:
        s = f"{s}\nAnswer: {gold_ans}".strip()
    return s.strip()


def build_disjoint_math_prompt_pool_from_records(
    train_records: Sequence[Mapping[str, Any]],
    eval_questions: Sequence[str],
    max_pool_size: int = DEFAULT_MAX_PROMPT_POOL,
    min_pool_size: Optional[int] = None,
    seed: int = 101,
) -> Tuple[List[MathProblem], Dict[str, Any]]:
    """Build deterministic deduplicated numeric prompt pool strictly disjoint from `eval_questions`.

    Raises `ValueError` loudly if `min_pool_size` is provided and `len(pool) < min_pool_size`.
    """
    eval_norm = {normalize_prompt_text(q) for q in eval_questions if str(q).strip()}
    seen: set = set()
    pool: List[MathProblem] = []
    n_skipped_leak = 0
    n_skipped_dup = 0
    n_skipped_no_ans = 0
    by_source: Dict[str, int] = {}

    for idx, rec in enumerate(train_records):
        q = str(rec.get("question") or rec.get("query") or rec.get("problem") or "").strip()
        if not q:
            continue
        nq = normalize_prompt_text(q)
        orig_q = str(rec.get("original_question") or "").strip()
        n_orig = normalize_prompt_text(orig_q) if orig_q else ""

        if nq in eval_norm or (n_orig and n_orig in eval_norm):
            n_skipped_leak += 1
            continue
        if nq in seen:
            n_skipped_dup += 1
            continue

        raw_sol = str(rec.get("solution") or rec.get("response") or rec.get("answer_text") or "").strip()
        raw_ans = rec.get("gold_answer") or rec.get("answer")
        if raw_ans is not None and str(raw_ans).strip():
            gold_ans = _extract_clean_numeric_from_candidate(str(raw_ans).strip())
        else:
            gold_ans = extract_numeric_answer(raw_sol)
        if gold_ans is None or parse_numeric_value(gold_ans) is None:
            n_skipped_no_ans += 1
            continue

        clean_sol = _clean_gold_solution_at_answer(raw_sol, gold_ans)
        src = str(rec.get("source") or "unknown")
        pid = str(rec.get("problem_id") or f"{src}_{idx:06d}")
        seen.add(nq)
        pool.append(
            MathProblem(
                problem_id=pid,
                source=src,
                question=q,
                gold_solution_clean=clean_sol,
                gold_answer=str(gold_ans),
                normalized_question=nq,
            )
        )
        by_source[src] = by_source.get(src, 0) + 1

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(pool)).tolist()
    pool = [pool[i] for i in order[: int(max_pool_size)]]

    if min_pool_size is not None and len(pool) < int(min_pool_size):
        raise ValueError(
            f"Undersized disjoint math prompt pool: got {len(pool)} unique numeric prompts "
            f"< required minimum {int(min_pool_size)}!"
        )

    audit = assert_prompt_pool_disjoint_from_eval(pool, eval_questions)
    meta = {
        **audit,
        "requested_max_pool_size": int(max_pool_size),
        "min_pool_size_enforced": int(min_pool_size) if min_pool_size is not None else None,
        "n_skipped_eval_overlap": int(n_skipped_leak),
        "n_skipped_duplicate": int(n_skipped_dup),
        "n_skipped_non_numeric": int(n_skipped_no_ans),
        "by_source_before_slice": by_source,
        "by_source_final": _count_sources(pool),
        "seed": int(seed),
    }
    return pool, meta


def _count_sources(pool: Sequence[MathProblem]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for p in pool:
        counts[p.source] = counts.get(p.source, 0) + 1
    return counts


def select_deduped_metamath_candidates(
    metamath_rows: Iterable[Mapping[str, Any]],
    existing_norm_queries: Iterable[str],
    eval_norm_queries: Iterable[str],
    target_unique_needed: int,
) -> List[Dict[str, Any]]:
    """Deduplicate `MetaMathQA` against `gsm8k_train` & `gsm8k_test` BEFORE capping!

    Fixes the P0 bug where `GSM_AnsAug` (~110k duplicates of GSM8K train) exhausted the
    scan cap before any genuinely unique rewrites (`GSM_FOBAR`, `GSM_Rephrased`, etc.) were reached.
    """
    seen_norm = set(existing_norm_queries)
    eval_norm = set(eval_norm_queries)
    gsm_unique: List[Dict[str, Any]] = []
    math_unique: List[Dict[str, Any]] = []
    cap_gsm = max(int(target_unique_needed) * 2, 32768)
    cap_math = max(int(target_unique_needed), 16384)

    for idx, row in enumerate(metamath_rows):
        q = str(row.get("query") or row.get("question") or "").strip()
        if not q:
            continue
        nq = normalize_prompt_text(q)
        if nq in seen_norm or nq in eval_norm:
            continue
        orig_q = str(row.get("original_question") or "").strip()
        if orig_q and normalize_prompt_text(orig_q) in eval_norm:
            continue
        resp = str(row.get("response") or row.get("solution") or "").strip()
        ans = extract_numeric_answer(resp)
        if ans is None or parse_numeric_value(ans) is None:
            continue

        seen_norm.add(nq)
        rtype = str(row.get("type", ""))
        rec = {
            "problem_id": f"metamath_{idx:06d}",
            "source": f"metamath_{rtype or 'other'}",
            "question": q,
            "solution": resp,
            "gold_answer": ans,
            "original_question": orig_q,
        }
        if rtype.startswith("GSM"):
            gsm_unique.append(rec)
            if len(gsm_unique) >= cap_gsm:
                break
        else:
            if len(math_unique) < cap_math:
                math_unique.append(rec)

    if len(gsm_unique) >= int(target_unique_needed):
        return gsm_unique
    return gsm_unique + math_unique


def load_hf_disjoint_math_prompt_pool(
    max_pool_size: int = DEFAULT_MAX_PROMPT_POOL,
    min_pool_size: Optional[int] = None,
    seed: int = 101,
) -> Tuple[List[MathProblem], List[Dict[str, Any]], Dict[str, Any]]:
    """Load public ungated HF math pool (`>= 16,384` unique numeric problems) strictly disjoint from GSM8K test."""
    from datasets import load_dataset

    gsm_test_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_test_rows = [{"question": str(r["question"]), "answer": str(r["answer"])} for r in gsm_test_ds]
    eval_questions = [r["question"] for r in gsm_test_rows]
    eval_norm = {normalize_prompt_text(q) for q in eval_questions if str(q).strip()}

    train_records: List[Dict[str, Any]] = []
    existing_norm: set = set()
    gsm_train_ds = load_dataset("openai/gsm8k", "main", split="train")
    for idx, row in enumerate(gsm_train_ds):
        q = str(row["question"])
        nq = normalize_prompt_text(q)
        existing_norm.add(nq)
        train_records.append({
            "problem_id": f"gsm8k_train_{idx:05d}",
            "source": "gsm8k_train",
            "question": q,
            "solution": str(row["answer"]),
        })

    needed_extra = max(0, int(max_pool_size) - len(train_records) + 2048)
    if needed_extra > 0:
        try:
            mm_ds = load_dataset("meta-math/MetaMathQA", split="train")
            mm_selected = select_deduped_metamath_candidates(
                metamath_rows=mm_ds,
                existing_norm_queries=existing_norm,
                eval_norm_queries=eval_norm,
                target_unique_needed=needed_extra,
            )
            train_records.extend(mm_selected)
        except Exception as exc:
            _log(f"WARNING: MetaMathQA load failed ({exc}); falling back to MATH-lighteval train.")
            math_configs = (
                "algebra", "counting_and_probability", "geometry",
                "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
            )
            for cfg_name in math_configs:
                mds = load_dataset("DigitalLearningGmbH/MATH-lighteval", cfg_name, split="train")
                for idx, row in enumerate(mds):
                    train_records.append({
                        "problem_id": f"math_{cfg_name}_{idx:05d}",
                        "source": f"math_lighteval_{cfg_name}",
                        "question": str(row["problem"]),
                        "solution": str(row["solution"]),
                        "gold_answer": str(row.get("answer", "")),
                    })

    enforced_min = min(int(max_pool_size), 16384) if min_pool_size is None else int(min_pool_size)
    pool, meta = build_disjoint_math_prompt_pool_from_records(
        train_records=train_records,
        eval_questions=eval_questions,
        max_pool_size=max_pool_size,
        min_pool_size=enforced_min,
        seed=seed,
    )
    return pool, gsm_test_rows, meta


# ---------------------------------------------------------------------------
# 3. PromptUnits, Rollout Buffer, Exact Prompt Matching, GRPO & Loss Functions
# ---------------------------------------------------------------------------

@dataclass
class RolloutSample:
    problem_id: str
    prompt_ids: Tuple[int, ...]
    response_ids: Tuple[int, ...]
    reward: float = 0.0
    weight: float = 1.0
    advantage: float = 0.0
    old_log_probs: Optional[Tuple[float, ...]] = None
    rollout_idx: int = 0

    @property
    def n_response_tokens(self) -> int:
        return len(self.response_ids)


@dataclass(frozen=True)
class PromptUnit:
    """Prompt-level container preserving exact prompt matching & intact rollout groups across H2/H3."""
    problem_id: str
    off_policy_sample: Optional[RolloutSample]
    on_policy_pos_samples: Tuple[RolloutSample, ...]
    grpo_group_samples: Tuple[RolloutSample, ...]
    gold_response_len: int
    on_policy_median_len: float
    length_ratio_gold_over_on: float


def compute_on_policy_reweighted_samples(
    grouped_rollouts: Mapping[str, Sequence[RolloutSample]],
    prompt_order: Optional[Sequence[str]] = None,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """Filter to verified-correct rollouts and assign `w = 1 / n_correct(prompt)` preserving prompt order."""
    out: List[RolloutSample] = []
    pids = list(prompt_order) if prompt_order is not None else sorted(grouped_rollouts.keys())
    n_prompts_total = len(pids)
    n_prompts_eligible = 0
    n_correct_hist: Dict[int, int] = {}
    weight_sum_max_err = 0.0

    for pid in pids:
        if pid not in grouped_rollouts:
            continue
        group = grouped_rollouts[pid]
        correct = [s for s in group if float(s.reward) > 0.5]
        nc = len(correct)
        n_correct_hist[nc] = n_correct_hist.get(nc, 0) + 1
        if nc == 0:
            continue
        n_prompts_eligible += 1
        w_each = 1.0 / float(nc)
        w_sum = 0.0
        for s in correct:
            out.append(
                RolloutSample(
                    problem_id=s.problem_id,
                    prompt_ids=s.prompt_ids,
                    response_ids=s.response_ids,
                    reward=1.0,
                    weight=w_each,
                    advantage=1.0,
                    old_log_probs=s.old_log_probs,
                    rollout_idx=s.rollout_idx,
                )
            )
            w_sum += w_each
        err = abs(w_sum - 1.0)
        if err > 1e-12:
            raise AssertionError(f"Prompt {pid} reweight sum {w_sum} != 1.0 (n_correct={nc})")
        weight_sum_max_err = max(weight_sum_max_err, err)

    return out, {
        "n_prompts_total": int(n_prompts_total),
        "n_prompts_eligible": int(n_prompts_eligible),
        "n_samples_correct": int(len(out)),
        "eligible_prompt_frac": float(n_prompts_eligible / max(n_prompts_total, 1)),
        "n_correct_histogram": {str(k): int(v) for k, v in sorted(n_correct_hist.items())},
        "max_prompt_weight_sum_err": float(weight_sum_max_err),
    }


def compute_grpo_group_advantages(
    grouped_rollouts: Mapping[str, Sequence[RolloutSample]],
    eps: float = 1e-8,
    prompt_order: Optional[Sequence[str]] = None,
) -> Tuple[List[RolloutSample], Dict[str, Any]]:
    """Compute exact centered group advantages `A_i = (r_i - r_bar) / (sigma_r + eps)` keeping groups intact."""
    out: List[RolloutSample] = []
    pids = list(prompt_order) if prompt_order is not None else sorted(grouped_rollouts.keys())
    n_all_correct = 0
    n_all_wrong = 0
    n_mixed = 0
    max_group_adv_sum_abs = 0.0

    for pid in pids:
        if pid not in grouped_rollouts:
            continue
        group = list(grouped_rollouts[pid])
        if not group:
            continue
        rewards = np.array([float(s.reward) for s in group], dtype=np.float64)
        mean_r = float(np.mean(rewards))
        std_r = float(np.std(rewards, ddof=0))
        if std_r < 1e-8:
            if mean_r > 0.5:
                n_all_correct += 1
            else:
                n_all_wrong += 1
            advs = [0.0 for _ in group]
        else:
            n_mixed += 1
            advs = [float((float(r) - mean_r) / (std_r + float(eps))) for r in rewards]
        max_group_adv_sum_abs = max(max_group_adv_sum_abs, abs(sum(advs)))
        for s, a in zip(group, advs):
            out.append(
                RolloutSample(
                    problem_id=s.problem_id,
                    prompt_ids=s.prompt_ids,
                    response_ids=s.response_ids,
                    reward=float(s.reward),
                    weight=1.0,
                    advantage=float(a),
                    old_log_probs=s.old_log_probs,
                    rollout_idx=s.rollout_idx,
                )
            )

    n_groups = max(n_all_correct + n_all_wrong + n_mixed, 1)
    return out, {
        "n_groups": int(n_all_correct + n_all_wrong + n_mixed),
        "n_all_correct_zero_adv": int(n_all_correct),
        "n_all_wrong_zero_adv": int(n_all_wrong),
        "n_mixed_nonzero_adv": int(n_mixed),
        "zero_adv_group_frac": float((n_all_correct + n_all_wrong) / n_groups),
        "max_abs_group_adv_sum": float(max_group_adv_sum_abs),
        "n_samples_total": int(len(out)),
    }


def build_off_policy_gold_sample(
    prob: MathProblem,
    prompt_ids: Sequence[int],
    encode_fn: Callable[[str], List[int]],
    eos_token_id: int,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> Optional[RolloutSample]:
    """Encode a gold solution WITHOUT EVER truncating mid-solution!

    Returns `None` if `len(prompt_ids) + len(sol_ids) + 1 > max_seq_len` so no corrupted
    mid-solution truncated sample can ever enter training.
    """
    p_ids = tuple(int(t) for t in prompt_ids)
    sol_ids = [int(t) for t in encode_fn(prob.gold_solution_clean)]
    if not sol_ids:
        return None
    if sol_ids[-1] != int(eos_token_id):
        sol_ids = sol_ids + [int(eos_token_id)]
    if len(p_ids) + len(sol_ids) > int(max_seq_len):
        return None
    return RolloutSample(
        problem_id=prob.problem_id,
        prompt_ids=p_ids,
        response_ids=tuple(sol_ids),
        reward=1.0,
        weight=1.0,
        advantage=1.0,
        old_log_probs=None,
        rollout_idx=0,
    )


def group_contiguous_samples_by_prompt(
    samples: Sequence[RolloutSample],
) -> List[Tuple[str, List[RolloutSample]]]:
    """Group contiguous `RolloutSample`s sharing the same `problem_id` into intact prompt units."""
    groups: List[Tuple[str, List[RolloutSample]]] = []
    for s in samples:
        if groups and groups[-1][0] == s.problem_id:
            groups[-1][1].append(s)
        else:
            groups.append((s.problem_id, [s]))
    return groups


def compute_matched_fixed_budget_prompt_limit(
    matched_units_or_samples: Sequence[RolloutSample],
    token_budget: int,
) -> Tuple[int, int]:
    """Compute exact prompt-unit boundary (count of intact prompts) whose cumulative unique
    response tokens reaches/crosses `token_budget` with ZERO mid-sequence truncation.

    Returns `(n_prompts, cumulative_tokens)`.
    """
    groups = group_contiguous_samples_by_prompt(matched_units_or_samples)
    if not groups or int(token_budget) <= 0:
        return 0, 0
    cum_tok = 0
    n_prompts = 0
    for _, grp in groups:
        grp_tok = sum(s.n_response_tokens for s in grp)
        cum_tok += grp_tok
        n_prompts += 1
        if cum_tok >= int(token_budget):
            break
    return int(n_prompts), int(cum_tok)


def compute_arm_shard_fingerprint(
    *,
    anchor_sha: str,
    mode: str,
    arm_name: str,
    arm_spec: ArmSpec,
    seed: int,
    lr: float,
    max_grad_norm: Optional[float],
    radii: Sequence[float],
    token_budget: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    prompts_per_step: int,
    refresh_interval: int,
    group_size: int,
    max_steps: int,
    max_live_refreshes: int,
    k_null: int,
    max_new_tokens: int,
    max_seq_len: int,
    include_v6_bridge: bool,
    buf_fp: str,
    corpora_sha: str,
    gold_solutions_sha256: str,
    continuation_stream_sha256: str,
    fixed_budget_prompt_limit: Optional[int] = None,
    smoke: bool = False,
) -> str:
    """Complete arm shard fingerprint covering horizon (`max_steps`, `max_live_refreshes`),
    prompt-unit batching, gold solution contents, and continuation stream identity."""
    return compute_artifact_fingerprint({
        "artifact": "controlled_arm_shard",
        "smoke": bool(smoke),
        "anchor_sha": str(anchor_sha),
        "mode": str(mode),
        "arm": str(arm_name),
        "arm_spec": asdict(arm_spec),
        "seed": int(seed),
        "lr": float(lr),
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "radii": [float(r) for r in radii],
        "token_budget": int(token_budget),
        "micro_batch_size": int(micro_batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "prompts_per_step": int(prompts_per_step),
        "fixed_budget_prompt_limit": int(fixed_budget_prompt_limit) if fixed_budget_prompt_limit is not None else None,
        "refresh_interval": int(refresh_interval),
        "group_size": int(group_size),
        "max_steps": int(max_steps),
        "max_live_refreshes": int(max_live_refreshes),
        "k_null": int(k_null),
        "max_new_tokens": int(max_new_tokens),
        "max_seq_len": int(max_seq_len),
        "include_v6_bridge": bool(include_v6_bridge),
        "buf_fp": str(buf_fp),
        "corpora_sha": str(corpora_sha),
        "gold_solutions_sha256": str(gold_solutions_sha256),
        "continuation_stream_sha256": str(continuation_stream_sha256),
    })


def build_prompt_matched_static_streams(
    problems_by_id: Mapping[str, MathProblem],
    grouped_static: Mapping[str, Sequence[RolloutSample]],
    encode_fn: Callable[[str], List[int]],
    eos_token_id: int,
    seed: int = 101,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    min_len_ratio: float = 0.5,
    max_len_ratio: float = 2.0,
    min_matched_prompts: int = 1,
    continuation_problems: Optional[Sequence[MathProblem]] = None,
    smoke: bool = False,
) -> Tuple[Dict[str, List[RolloutSample]], List[str], Dict[str, Any]]:
    """Build prompt-level matched static streams BEFORE ordering, preserving exact prompt overlap,
    intact 8-rollout GRPO groups, intact `1/n_correct` groups, and strict production length matching!

    Key invariants:
      - `score_noise_null` (`score_noise_unfiltered`) is kept strictly in **unconditioned original
        prompt order** (`list(grouped_static.keys())`), completely independent of realized rewards or lengths!
      - Length-ratio fallback is restricted STRICTLY to `smoke=True` (`if smoke and len(matched_units) == 0:`);
        in production (`smoke=False`), `[min_len_ratio, max_len_ratio]` (`[0.5, 2.0]`) is enforced strictly.
      - Zero-repeat continuation gold samples (from `continuation_problems`) are placed ONLY AFTER
        the matched eligible prefix so `off_policy_pos` stays locked to `on_policy_pos_reweighted`
        through `fixed_budget` and only consumes continuation gold afterward for H1/H4 radii.
    """
    # Preserve unconditioned original prompt order for `score_noise_null` (independent of rewards/lengths!)
    unconditioned_prompt_order = list(grouped_static.keys())
    all_pids = sorted(grouped_static.keys())
    on_all_map: Dict[str, List[RolloutSample]] = {}
    grpo_all_map: Dict[str, List[RolloutSample]] = {}

    for pid in all_pids:
        grp = list(grouped_static[pid])
        if not grp:
            continue
        on_s, _ = compute_on_policy_reweighted_samples({pid: grp}, prompt_order=[pid])
        grpo_s, _ = compute_grpo_group_advantages({pid: grp}, prompt_order=[pid])
        on_all_map[pid] = on_s
        grpo_all_map[pid] = grpo_s

    matched_units: List[PromptUnit] = []
    unmatched_eligible_units: List[PromptUnit] = []
    n_dropped_gold_too_long = 0
    n_dropped_len_ratio = 0

    for pid in all_pids:
        on_s = on_all_map.get(pid, [])
        if not on_s:
            continue
        prob = problems_by_id.get(pid)
        if prob is None:
            continue
        p_ids = grouped_static[pid][0].prompt_ids
        gold_s = build_off_policy_gold_sample(
            prob=prob,
            prompt_ids=p_ids,
            encode_fn=encode_fn,
            eos_token_id=eos_token_id,
            max_seq_len=max_seq_len,
        )
        if gold_s is None:
            n_dropped_gold_too_long += 1
            continue
        on_med = float(np.median([s.n_response_tokens for s in on_s]))
        ratio = float(gold_s.n_response_tokens) / max(on_med, 1.0)
        unit = PromptUnit(
            problem_id=pid,
            off_policy_sample=gold_s,
            on_policy_pos_samples=tuple(on_s),
            grpo_group_samples=tuple(grpo_all_map.get(pid, [])),
            gold_response_len=gold_s.n_response_tokens,
            on_policy_median_len=on_med,
            length_ratio_gold_over_on=ratio,
        )
        if float(min_len_ratio) <= ratio <= float(max_len_ratio):
            matched_units.append(unit)
        else:
            n_dropped_len_ratio += 1
            unmatched_eligible_units.append(unit)

    len_filter_relaxed = False
    if smoke and len(matched_units) == 0 and unmatched_eligible_units:
        # Strictly smoke-only fallback when tiny random synthetic lengths miss [0.5, 2.0]
        len_filter_relaxed = True
        matched_units.extend(unmatched_eligible_units)

    # Single deterministic prompt-level shuffle shared across matched H2/H3 arms!
    rng = np.random.default_rng(int(seed))
    if len(matched_units) > 1:
        perm = rng.permutation(len(matched_units)).tolist()
        matched_units = [matched_units[i] for i in perm]

    ordered_matched_pids = [u.problem_id for u in matched_units]
    matched_pid_set = set(ordered_matched_pids)

    # Remaining static prompts (non-eligible or outside len ratio) in deterministic order for GRPO tail
    other_pids = [pid for pid in all_pids if pid not in matched_pid_set]
    if len(other_pids) > 1:
        other_perm = rng.permutation(len(other_pids)).tolist()
        other_pids = [other_pids[i] for i in other_perm]
    full_static_prompt_order = ordered_matched_pids + other_pids

    # Build aligned streams:
    # - `off_policy_gold`, `on_policy_pos_reweighted`, `samebuf_grpo` share exact `ordered_matched_pids` prefix!
    # - `score_noise_unfiltered` uses strictly UNCONDITIONED original prompt order (NEVER conditioned on rewards/lengths)!
    off_policy_stream: List[RolloutSample] = [u.off_policy_sample for u in matched_units if u.off_policy_sample is not None]
    on_policy_stream: List[RolloutSample] = [s for u in matched_units for s in u.on_policy_pos_samples]
    samebuf_grpo_stream: List[RolloutSample] = [
        s for pid in full_static_prompt_order for s in grpo_all_map.get(pid, [])
    ]
    score_noise_stream: List[RolloutSample] = [
        s for pid in unconditioned_prompt_order for s in grouped_static[pid]
    ]

    # Append 1-epoch zero-repeat continuation gold samples AFTER matched prefix so H1/H4 reach 15.0 & 50.0!
    n_continuation_gold = 0
    continuation_entries_for_hash: List[Tuple[str, str, str]] = []
    if continuation_problems:
        seen_off_pids = set(ordered_matched_pids)
        for prob in continuation_problems:
            if prob.problem_id in seen_off_pids:
                continue
            prompt_text = cf.GSM8K_BASE_PROMPT_TEMPLATE.format(question=prob.question)
            p_ids = [int(t) for t in encode_fn(prompt_text)]
            if not p_ids:
                continue
            gold_s = build_off_policy_gold_sample(
                prob=prob,
                prompt_ids=p_ids,
                encode_fn=encode_fn,
                eos_token_id=eos_token_id,
                max_seq_len=max_seq_len,
            )
            if gold_s is not None:
                off_policy_stream.append(gold_s)
                seen_off_pids.add(prob.problem_id)
                continuation_entries_for_hash.append(
                    (prob.problem_id, prob.question, prob.gold_solution_clean, prob.gold_answer)
                )
                n_continuation_gold += 1

    gold_solutions_sha256 = sha256_json_obj([
        (
            pid,
            problems_by_id[pid].question if pid in problems_by_id else "",
            problems_by_id[pid].gold_solution_clean if pid in problems_by_id else "",
            problems_by_id[pid].gold_answer if pid in problems_by_id else "",
        )
        for pid in ordered_matched_pids
    ])
    continuation_stream_sha256 = sha256_json_obj(continuation_entries_for_hash)

    gold_lens = [u.gold_response_len for u in matched_units]
    on_lens = [u.on_policy_median_len for u in matched_units]
    ratios = [u.length_ratio_gold_over_on for u in matched_units]

    meta = {
        "n_static_prompts_total": int(len(all_pids)),
        "n_matched_eligible_prompts": int(len(ordered_matched_pids)),
        "n_dropped_gold_exceeds_max_seq_len": int(n_dropped_gold_too_long),
        "n_dropped_length_ratio": int(n_dropped_len_ratio),
        "length_filter_relaxed": bool(len_filter_relaxed),
        "smoke_mode": bool(smoke),
        "length_ratio_bounds": [float(min_len_ratio), float(max_len_ratio)],
        "matched_gold_median_len": float(np.median(gold_lens)) if gold_lens else 0.0,
        "matched_gold_mean_len": float(np.mean(gold_lens)) if gold_lens else 0.0,
        "matched_on_policy_median_len": float(np.median(on_lens)) if on_lens else 0.0,
        "matched_on_policy_mean_len": float(np.mean(on_lens)) if on_lens else 0.0,
        "matched_len_ratio_median": float(np.median(ratios)) if ratios else 0.0,
        "n_off_policy_matched_prefix": int(len(matched_units)),
        "n_off_policy_continuation_gold": int(n_continuation_gold),
        "n_off_policy_total_stream": int(len(off_policy_stream)),
        "n_on_policy_total_stream": int(len(on_policy_stream)),
        "n_samebuf_grpo_total_stream": int(len(samebuf_grpo_stream)),
        "n_score_noise_total_stream": int(len(score_noise_stream)),
        "ordered_matched_pids_sha": sha256_json_obj(ordered_matched_pids),
        "score_noise_prompt_order_mode": "unconditioned_original_order",
        "score_noise_pids_sha": sha256_json_obj(unconditioned_prompt_order),
        "gold_solutions_sha256": gold_solutions_sha256,
        "continuation_stream_sha256": continuation_stream_sha256,
    }

    streams = {
        "score_noise_unfiltered": score_noise_stream,
        "off_policy_gold": off_policy_stream,
        "on_policy_pos_reweighted": on_policy_stream,
        "samebuf_grpo": samebuf_grpo_stream,
        "live_grpo": [],
        "live_rft": [],
    }
    return streams, full_static_prompt_order, meta


def compute_sequence_log_probs_fp32(
    model: nn.Module,
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """Compute exact per-response-token `log p(y_t | x, y_{<t})` in `fp32` for one sequence."""
    res = compute_old_logprobs_batched(
        model=model,
        prompt_response_pairs=[(prompt_ids, response_ids)],
        pad_token_id=0,
        device=device,
        batch_size=1,
    )
    return res[0]


def compute_old_logprobs_batched(
    model: nn.Module,
    prompt_response_pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> List[torch.Tensor]:
    """Batched exact per-response-token `log p(y_t | x, y_{<t})` in `fp32` (30x faster than bs=1!)."""
    if not prompt_response_pairs:
        return []
    n = len(prompt_response_pairs)
    results: List[Optional[torch.Tensor]] = [None] * n
    # Sort by total length for minimal padding waste
    order = sorted(range(n), key=lambda i: len(prompt_response_pairs[i][0]) + len(prompt_response_pairs[i][1]))
    bs = max(1, int(batch_size))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, n, bs):
                idxs = order[start : start + bs]
                seqs = [list(prompt_response_pairs[i][0]) + list(prompt_response_pairs[i][1]) for i in idxs]
                max_len = max(len(x) for x in seqs)
                ids = torch.full((len(idxs), max_len), int(pad_token_id), dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(idxs), max_len), dtype=torch.long, device=device)
                for j, seq in enumerate(seqs):
                    ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_mask[j, : len(seq)] = 1

                out = model(input_ids=ids, attention_mask=attn_mask, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]

                for j, orig_i in enumerate(idxs):
                    p_ids, r_ids = prompt_response_pairs[orig_i]
                    p_len = len(p_ids)
                    r_len = len(r_ids)
                    if p_len < 1 or r_len < 1:
                        raise ValueError(f"Invalid lengths: prompt={p_len}, response={r_len}")
                    pred_logits = logits[j, p_len - 1 : p_len + r_len - 1, :].to(torch.float32)
                    log_probs = F.log_softmax(pred_logits, dim=-1)
                    targets = torch.tensor(list(r_ids), dtype=torch.long, device=device)
                    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    results[orig_i] = tok_lp.detach().cpu()
    finally:
        if was_training:
            model.train()

    return [t for t in results if t is not None]


def compute_step_loss_denominator(
    step_samples: Sequence[RolloutSample],
    objective: Literal["nll", "score_noise_nll", "weighted_nll", "grpo_clip"],
    score_noise_token_scale: float = DEFAULT_SCORE_NOISE_TOKEN_SCALE,
) -> float:
    """Compute exact COMBINED-STEP denominator BEFORE micro-batch backwards!

    Guarantees:
      - `score_noise_nll`: CONSTANT `N_seq_in_step * score_noise_token_scale` independent of random EOS length
        so `E[grad L_null(theta_0)] == 0` identically!
      - `weighted_nll`: exact `sum_s w_s * len_s` across the full optimizer step (never cancels `1/n_correct`!).
      - `nll` / `grpo_clip`: exact combined token count `sum_s len_s` across the full optimizer step!
    """
    if objective == "score_noise_nll":
        n_valid = sum(1 for s in step_samples if s.n_response_tokens > 0)
        return max(float(n_valid) * float(score_noise_token_scale), 1.0)
    if objective == "weighted_nll":
        return max(float(sum(float(s.weight) * float(s.n_response_tokens) for s in step_samples if s.n_response_tokens > 0)), 1e-12)
    if objective in ("nll", "grpo_clip"):
        return max(float(sum(int(s.n_response_tokens) for s in step_samples if s.n_response_tokens > 0)), 1.0)
    raise ValueError(f"Unsupported objective: {objective!r}")


def compute_batch_loss_fp32(
    model: nn.Module,
    batch_samples: Sequence[RolloutSample],
    objective: Literal["nll", "score_noise_nll", "weighted_nll", "grpo_clip"],
    pad_token_id: int,
    device: torch.device,
    grpo_clip_eps: float = DEFAULT_GRPO_CLIP_EPS,
    denom_override: Optional[float] = None,
    score_noise_token_scale: float = DEFAULT_SCORE_NOISE_TOKEN_SCALE,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact `fp32` loss strictly over response tokens across all controlled arms.

    When `denom_override` is passed (the combined optimizer-step denominator), summing
    `loss_mb.backward()` over micro-batches is mathematically identical to a single full-step pass!
    """
    if not batch_samples:
        raise ValueError("Empty batch_samples")
    bsz = len(batch_samples)
    seqs = [list(s.prompt_ids) + list(s.response_ids) for s in batch_samples]
    max_len = max(len(x) for x in seqs)
    ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(seqs):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, : len(seq)] = 1

    out = model(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out[0]

    total_weighted_loss = torch.zeros((), dtype=torch.float32, device=device)
    local_weight_tok = 0.0
    total_raw_tok = 0
    total_nll_val = 0.0
    n_active_clipped = 0
    n_nonzero_adv_tok = 0
    n_valid_seqs = 0

    for i, s in enumerate(batch_samples):
        p_len = len(s.prompt_ids)
        r_len = len(s.response_ids)
        if r_len <= 0:
            continue
        n_valid_seqs += 1
        pred_logits = logits[i, p_len - 1 : p_len + r_len - 1, :].to(torch.float32)
        log_probs = F.log_softmax(pred_logits, dim=-1)
        targets = torch.tensor(s.response_ids, dtype=torch.long, device=device)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        total_raw_tok += r_len
        total_nll_val += float((-tok_lp).detach().sum().item())

        if objective == "nll":
            total_weighted_loss = total_weighted_loss + (-tok_lp).sum()
            local_weight_tok += float(r_len)
        elif objective == "score_noise_nll":
            # Exact constant-denominator sequence score NLL: sum_t (-log p_t) / (N_seq * CONST_SCALE)
            total_weighted_loss = total_weighted_loss + (-tok_lp).sum()
            local_weight_tok += float(score_noise_token_scale)
        elif objective == "weighted_nll":
            w_i = float(s.weight)
            total_weighted_loss = total_weighted_loss + (w_i * (-tok_lp).sum())
            local_weight_tok += w_i * float(r_len)
        elif objective == "grpo_clip":
            adv = float(s.advantage)
            if abs(adv) <= 1e-12:
                local_weight_tok += float(r_len)
                continue
            if s.old_log_probs is None or len(s.old_log_probs) != r_len:
                raise ValueError(
                    f"GRPO sample {s.problem_id} (rollout {s.rollout_idx}) missing valid old_log_probs "
                    f"(got {None if s.old_log_probs is None else len(s.old_log_probs)}, expected {r_len})!"
                )
            n_nonzero_adv_tok += r_len
            old_lp = torch.tensor(s.old_log_probs, dtype=torch.float32, device=device)
            log_ratio = (tok_lp - old_lp).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - float(grpo_clip_eps), 1.0 + float(grpo_clip_eps))
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            per_tok_loss = -torch.minimum(surr1, surr2)
            # Active PPO/GRPO clipping: clipped surrogate strictly tighter than unclipped (`surr2 < surr1`)!
            n_active_clipped += int((surr2 < (surr1 - 1e-12)).sum().item())
            total_weighted_loss = total_weighted_loss + per_tok_loss.sum()
            local_weight_tok += float(r_len)
        else:
            raise ValueError(f"Unsupported objective: {objective!r}")

    if denom_override is not None:
        denom = max(float(denom_override), 1e-12)
    else:
        denom = max(local_weight_tok, 1.0 if objective != "weighted_nll" else 1e-12)

    loss = total_weighted_loss / denom
    stats = {
        "loss": float(loss.detach().item()),
        "mean_nll": float(total_nll_val / max(total_raw_tok, 1)),
        "n_response_tokens": int(total_raw_tok),
        "n_valid_seqs": int(n_valid_seqs),
        "weighted_token_denom": float(denom),
        "local_weight_tok": float(local_weight_tok),
        "n_active_clipped": int(n_active_clipped),
        "n_nonzero_adv_tok": int(n_nonzero_adv_tok),
        "grpo_clip_frac": float(n_active_clipped / max(n_nonzero_adv_tok, 1)) if objective == "grpo_clip" else 0.0,
        "grpo_nonzero_adv_tok_frac": float(n_nonzero_adv_tok / max(total_raw_tok, 1)) if objective == "grpo_clip" else 1.0,
    }
    return loss, stats


def generate_bf16_rollouts_greedy(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids_list: Sequence[Sequence[int]],
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    max_new_tokens: int = DEFAULT_MAX_GEN_TOKENS,
    min_new_tokens: int = 4,
    batch_size: int = 32,
    stop_strings: Sequence[str] = BASE_ROLLOUT_STOP_STRINGS,
    use_sdpa: bool = True,
) -> List[List[int]]:
    """Fast batched greedy `bf16` rollout generator operating on the already-loaded model (SDPA during gen!)."""
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    eos_list = [int(x) for x in eos_token_ids]
    gen_ids_all: List[List[int]] = []
    bs = max(1, int(batch_size))
    attn_target = "sdpa" if (use_sdpa and device.type == "cuda") else None

    was_training = model.training
    model.eval()
    try:
        with _temporary_attn_implementation(model, attn_target), torch.no_grad():
            for start in range(0, len(prompt_ids_list), bs):
                batch_p = [list(x) for x in prompt_ids_list[start : start + bs]]
                max_p = max(len(p) for p in batch_p)
                input_ids = torch.full((len(batch_p), max_p), int(pad_token_id), dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(batch_p), max_p), dtype=torch.long, device=device)
                for j, p_ids in enumerate(batch_p):
                    lp = len(p_ids)
                    input_ids[j, max_p - lp :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_mask[j, max_p - lp :] = 1
                gen_kw: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "min_new_tokens": max(1, int(min_new_tokens)),
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "eos_token_id": eos_list,
                    "pad_token_id": int(pad_token_id),
                    "use_cache": True,
                }
                if stop_strings and hasattr(tokenizer, "get_vocab"):
                    gen_kw["stop_strings"] = list(stop_strings)
                    gen_kw["tokenizer"] = tokenizer
                try:
                    out_ids = model.generate(**gen_kw)
                except TypeError:
                    gen_kw.pop("stop_strings", None)
                    gen_kw.pop("tokenizer", None)
                    out_ids = model.generate(**gen_kw)
                for j in range(len(batch_p)):
                    comp = [int(t) for t in out_ids[j, max_p:].tolist()]
                    trimmed = cf.trim_generated_completion(comp, eos_ids=eos_list, pad_id=pad_token_id)
                    if stop_strings:
                        txt = tokenizer.decode(trimmed, skip_special_tokens=False)
                        cut_txt = truncate_at_stop_strings(txt, stop_strings=stop_strings)
                        if len(cut_txt) < len(txt):
                            re_enc = [int(t) for t in tokenizer.encode(cut_txt, add_special_tokens=False)]
                            if re_enc:
                                trimmed = re_enc
                    gen_ids_all.append(trimmed)
    finally:
        tokenizer.padding_side = prev_padding_side
        if was_training:
            model.train()
    return gen_ids_all


def generate_ancestral_rollouts(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[MathProblem],
    group_size: int,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    seed: int = 101,
    batch_size: int = 64,
    logprob_batch_size: int = 32,
    compute_old_logprobs: bool = True,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    stop_strings: Sequence[str] = BASE_ROLLOUT_STOP_STRINGS,
    use_sdpa: bool = True,
) -> Tuple[Dict[str, List[RolloutSample]], Dict[str, Any]]:
    """Generate batched ancestral rollouts (`T=1.0, top_p=1.0, top_k=0`) with SDPA & batched `fp32` logprobs.

    Stop strings (`\\nQuestion:`) act as an adapted stopping time (preserving `E[grad log p] == 0`
    by Optional Stopping!) AND prevent Base models from hallucinating extra questions.
    """
    was_training = model.training
    model.eval()
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    eos_list = [int(x) for x in eos_token_ids]
    grouped: Dict[str, List[RolloutSample]] = {p.problem_id: [] for p in problems}
    n_correct_total = 0
    n_total = 0
    gen_lengths: List[int] = []
    attn_target = "sdpa" if (use_sdpa and device.type == "cuda") else None

    try:
        expanded: List[Tuple[MathProblem, int, List[int]]] = []
        max_prompt_len = max(16, int(max_seq_len) - int(max_new_tokens))
        for prob in problems:
            prompt_text = cf.GSM8K_BASE_PROMPT_TEMPLATE.format(question=prob.question)
            p_ids = [int(t) for t in tokenizer.encode(prompt_text, add_special_tokens=False)]
            if not p_ids:
                p_ids = [int(eos_list[0])]
            if len(p_ids) > max_prompt_len:
                continue
            for g in range(int(group_size)):
                expanded.append((prob, g, p_ids))

        bs = max(1, int(batch_size))
        raw_items: List[Tuple[MathProblem, int, List[int], List[int], float]] = []

        with _temporary_attn_implementation(model, attn_target), torch.no_grad():
            for start in range(0, len(expanded), bs):
                chunk = expanded[start : start + bs]
                max_p = max(len(x[2]) for x in chunk)
                input_ids = torch.full((len(chunk), max_p), int(pad_token_id), dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
                for i, (_, _, p_ids) in enumerate(chunk):
                    input_ids[i, max_p - len(p_ids) :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_mask[i, max_p - len(p_ids) :] = 1

                torch.manual_seed(int(seed) + 1009 * start)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed) + 1009 * start)
                gen_kw: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": True,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "eos_token_id": eos_list,
                    "pad_token_id": int(pad_token_id),
                    "use_cache": True,
                }
                if stop_strings and hasattr(tokenizer, "get_vocab"):
                    gen_kw["stop_strings"] = list(stop_strings)
                    gen_kw["tokenizer"] = tokenizer
                try:
                    gen_out = model.generate(**gen_kw)
                except TypeError:
                    gen_kw.pop("stop_strings", None)
                    gen_kw.pop("tokenizer", None)
                    gen_out = model.generate(**gen_kw)

                for i, (prob, g_idx, p_ids) in enumerate(chunk):
                    raw_comp = gen_out[i, max_p:].tolist()
                    trimmed = cf.trim_generated_completion(raw_comp, eos_ids=eos_list, pad_id=pad_token_id)
                    comp_text = tokenizer.decode(trimmed, skip_special_tokens=True)
                    rew = 1.0 if verify_math_answer(comp_text, prob.gold_answer) else 0.0
                    raw_items.append((prob, g_idx, p_ids, trimmed, rew))

        # Batched fp32 old_log_probs (30x faster than bs=1!)
        old_lps: Optional[List[torch.Tensor]] = None
        if compute_old_logprobs and raw_items:
            with _temporary_attn_implementation(model, attn_target):
                old_lps = compute_old_logprobs_batched(
                    model=model,
                    prompt_response_pairs=[(p_ids, trimmed) for (_, _, p_ids, trimmed, _) in raw_items],
                    pad_token_id=pad_token_id,
                    device=device,
                    batch_size=logprob_batch_size,
                )

        for idx_item, (prob, g_idx, p_ids, trimmed, rew) in enumerate(raw_items):
            lp_tuple = tuple(float(v) for v in old_lps[idx_item].tolist()) if old_lps is not None else None
            grouped[prob.problem_id].append(
                RolloutSample(
                    problem_id=prob.problem_id,
                    prompt_ids=tuple(p_ids),
                    response_ids=tuple(trimmed),
                    reward=rew,
                    weight=1.0,
                    advantage=0.0,
                    old_log_probs=lp_tuple,
                    rollout_idx=g_idx,
                )
            )
            n_correct_total += int(rew > 0.5)
            n_total += 1
            gen_lengths.append(len(trimmed))
    finally:
        tokenizer.padding_side = prev_padding_side
        if was_training:
            model.train()

    return grouped, {
        "n_prompts": int(len(problems)),
        "group_size": int(group_size),
        "n_rollouts_total": int(n_total),
        "pass_at_1_mean": float(n_correct_total / max(n_total, 1)),
        "pass_at_G_any": float(
            sum(1 for g in grouped.values() if any(s.reward > 0.5 for s in g)) / max(len(grouped), 1)
        ),
        "median_gen_len": float(np.median(gen_lengths)) if gen_lengths else 0.0,
        "mean_gen_len": float(np.mean(gen_lengths)) if gen_lengths else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Exact FP32 Master Weights + True FP32 Grad Accum + Low-RAM H4 Tracker
# ---------------------------------------------------------------------------

def _map_mlp_param_names(model: nn.Module, adapter: MLPAdapter) -> Dict[str, Tuple[int, str]]:
    """Map exact `named_parameters()` keys -> `(layer_idx, proj_name)` for all MLP weights."""
    id_to_key: Dict[int, Tuple[int, str]] = {}
    for li in range(adapter.n_layers):
        mlp = adapter.layers[li].mlp
        for proj in PROJECTIONS:
            p = getattr(mlp, proj).weight
            id_to_key[id(p)] = (li, proj)
    mapping: Dict[str, Tuple[int, str]] = {}
    for name, param in model.named_parameters():
        if id(param) in id_to_key:
            mapping[name] = id_to_key[id(param)]
    if len(mapping) != adapter.n_layers * len(PROJECTIONS):
        raise RuntimeError(
            f"Expected {adapter.n_layers * len(PROJECTIONS)} MLP weight parameters, mapped {len(mapping)}"
        )
    return mapping


def extract_all_mlp_weights_fp32(adapter: MLPAdapter, to_cpu: bool = True) -> Dict[Tuple[int, str], torch.Tensor]:
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for li in range(adapter.n_layers):
        mlp = adapter.layers[li].mlp
        for proj in PROJECTIONS:
            t = getattr(mlp, proj).weight.detach().to(torch.float32)
            out[(li, proj)] = t.cpu().clone() if to_cpu else t.clone()
    return out


class FP32MasterOptimizer:
    """Full-parameter `fp32` master-weight optimizer with true CPU `fp32` gradient accumulation,
    zero redundant base copies, 1D RMSNorm WD exclusion, and exact `tau*`-interpolated H4 tracking.

    Memory footprint on 7B (`7.30B` params, `4.33B` MLP):
      - Base snapshot (shared read-only `bf16` on CPU): `13.6 GiB` (ZERO copies inside optimizer!)
      - `master_params` (`fp32`): `27.2 GiB`
      - AdamW `exp_avg` + `exp_avg_sq` (`fp32`): `54.4 GiB` (`0 GiB` for SGD `mom=0`, `27.2 GiB` for `mom=0.9`)
      - `accum_grad_fp32` (`fp32`, freed param-by-param during `clip_and_step`): `27.2 GiB` peak
      - `cum_wd_mlp` (`fp32`, ONLY allocated when `weight_decay != 0` & `track_h4=True`): `16.1 GiB`
      - Eliminates `cum_grad_mlp` (`16.1 GiB`), `base_mlp_params` (`16.1 GiB`), `base_non_mlp_params` (`11.1 GiB`),
        and `grads_fp32` duplicate (`27.2 GiB`)!
    """

    def __init__(
        self,
        model: nn.Module,
        adapter: MLPAdapter,
        optimizer_kind: Literal["adamw", "sgd"] = "adamw",
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        momentum: float = 0.0,
        exclude_1d_from_wd: bool = True,
        offload_states_to_cpu: bool = True,
        base_master_params: Optional[Mapping[str, torch.Tensor]] = None,
        track_h4: bool = True,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.optimizer_kind = optimizer_kind
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.momentum = float(momentum)
        self.exclude_1d_from_wd = bool(exclude_1d_from_wd)
        self.offload_states_to_cpu = bool(offload_states_to_cpu)
        self.track_h4 = bool(track_h4)

        first_p = next(model.parameters())
        self.model_device = first_p.device
        self.state_device = torch.device("cpu") if self.offload_states_to_cpu else self.model_device

        self.mlp_name_to_key: Dict[str, Tuple[int, str]] = _map_mlp_param_names(model, adapter)
        self.key_to_mlp_name: Dict[Tuple[int, str], str] = {v: k for k, v in self.mlp_name_to_key.items()}

        self.param_refs: Dict[str, nn.Parameter] = {}
        self.master_params: Dict[str, torch.Tensor] = {}
        # Shared read-only reference to single CPU base snapshot (NEVER cloned into base_mlp/non_mlp!)
        self._base_params_ref: Dict[str, torch.Tensor] = {}
        self._owns_base_ref = base_master_params is None

        # Only allocate `cum_wd_mlp` when `weight_decay != 0` & `track_h4=True`!
        # `cum_grad_mlp` is NEVER stored (reconstructed as `(master - base) - cum_wd_mlp`)!
        self.cum_wd_mlp: Dict[Tuple[int, str], torch.Tensor] = {}
        self.accum_grad_fp32: Dict[str, torch.Tensor] = {}

        # Optimizer states strictly in fp32 on `state_device`
        self.exp_avg: Dict[str, torch.Tensor] = {}
        self.exp_avg_sq: Dict[str, torch.Tensor] = {}
        self.momentum_buf: Dict[str, torch.Tensor] = {}
        self.momentum_buf_wd: Dict[str, torch.Tensor] = {}
        self.step_count: int = 0

        for name, p in model.named_parameters():
            self.param_refs[name] = p
            if base_master_params is not None and name in base_master_params:
                base_ref = base_master_params[name]
                self._base_params_ref[name] = base_ref
                m_init = base_ref.detach().to(device=self.state_device, dtype=torch.float32).clone()
                with torch.no_grad():
                    p.copy_(m_init.to(device=p.device, dtype=p.dtype))
            else:
                m_init = p.detach().to(device=self.state_device, dtype=torch.float32).clone()
                self._base_params_ref[name] = m_init.clone()
            self.master_params[name] = m_init

            if name in self.mlp_name_to_key and self.track_h4 and self.weight_decay != 0.0:
                key = self.mlp_name_to_key[name]
                self.cum_wd_mlp[key] = torch.zeros_like(m_init)

            if self.optimizer_kind == "adamw":
                self.exp_avg[name] = torch.zeros_like(m_init)
                self.exp_avg_sq[name] = torch.zeros_like(m_init)
            elif self.optimizer_kind == "sgd":
                if self.momentum != 0.0:
                    self.momentum_buf[name] = torch.zeros_like(m_init)
                    if name in self.mlp_name_to_key and self.track_h4 and self.weight_decay != 0.0:
                        self.momentum_buf_wd[name] = torch.zeros_like(m_init)
            else:
                raise ValueError(f"Unsupported optimizer_kind: {self.optimizer_kind!r}")

    def _base_fp32(self, name: str) -> torch.Tensor:
        return self._base_params_ref[name].to(device=self.state_device, dtype=torch.float32)

    def _effective_wd(self, w: torch.Tensor) -> float:
        if self.weight_decay == 0.0:
            return 0.0
        if self.exclude_1d_from_wd and w.ndim < 2:
            return 0.0
        return self.weight_decay

    def zero_grad(self) -> None:
        self.accum_grad_fp32.clear()
        for p in self.param_refs.values():
            p.grad = None

    @torch.no_grad()
    def accumulate_microbatch_grads_fp32(self) -> bool:
        """Accumulate current GPU `.grad` into TRUE `fp32` on `state_device` & free GPU `.grad` immediately!

        Fixes BOTH BF16 grad-accumulation drift AND GPU `.grad` VRAM retention (`< 50 GB` peak VRAM!).
        Returns True if any parameter had a non-None gradient.
        """
        any_grad = False
        for name, p in self.param_refs.items():
            if p.grad is None:
                continue
            any_grad = True
            g32 = p.grad.detach().to(device=self.state_device, dtype=torch.float32)
            p.grad = None
            if name in self.accum_grad_fp32:
                self.accum_grad_fp32[name].add_(g32)
            else:
                self.accum_grad_fp32[name] = g32.clone() if g32.data_ptr() == 0 else g32
        return any_grad

    def get_current_mlp_delta_fp32(self) -> Dict[Tuple[int, str], torch.Tensor]:
        return {
            key: (self.master_params[name] - self._base_fp32(name)).detach().to(device="cpu", dtype=torch.float32)
            for name, key in self.mlp_name_to_key.items()
        }

    def compute_current_mlp_frob_fp64(self) -> float:
        nsq = 0.0
        for name in self.mlp_name_to_key.keys():
            d = (self.master_params[name] - self._base_fp32(name)).to(torch.float64)
            nsq += float(torch.sum(d * d).item())
        return float(math.sqrt(max(nsq, 0.0)))

    def compute_current_non_mlp_frob_fp64(self) -> float:
        nsq = 0.0
        for name in self.param_refs.keys():
            if name in self.mlp_name_to_key:
                continue
            d = (self.master_params[name] - self._base_fp32(name)).to(torch.float64)
            nsq += float(torch.sum(d * d).item())
        return float(math.sqrt(max(nsq, 0.0)))

    def sync_master_to_model(self) -> None:
        with torch.no_grad():
            for name, p in self.param_refs.items():
                p.copy_(self.master_params[name].to(device=p.device, dtype=p.dtype))

    def state_dict_cpu(self) -> Dict[str, Any]:
        """Serialize optimizer state on CPU for resumable step checkpointing (`--resume-state`)."""
        return {
            "step_count": int(self.step_count),
            "master_params": {k: v.detach().cpu() for k, v in self.master_params.items()},
            "exp_avg": {k: v.detach().cpu() for k, v in self.exp_avg.items()},
            "exp_avg_sq": {k: v.detach().cpu() for k, v in self.exp_avg_sq.items()},
            "momentum_buf": {k: v.detach().cpu() for k, v in self.momentum_buf.items()},
            "momentum_buf_wd": {k: v.detach().cpu() for k, v in self.momentum_buf_wd.items()},
            "cum_wd_mlp": {k: v.detach().cpu() for k, v in self.cum_wd_mlp.items()},
        }

    def load_state_dict_cpu(self, state: Mapping[str, Any]) -> None:
        self.step_count = int(state["step_count"])
        for name in self.master_params.keys():
            self.master_params[name].copy_(state["master_params"][name].to(device=self.state_device, dtype=torch.float32))
        for k, v in state.get("exp_avg", {}).items():
            if k in self.exp_avg:
                self.exp_avg[k].copy_(v.to(device=self.state_device, dtype=torch.float32))
        for k, v in state.get("exp_avg_sq", {}).items():
            if k in self.exp_avg_sq:
                self.exp_avg_sq[k].copy_(v.to(device=self.state_device, dtype=torch.float32))
        for k, v in state.get("momentum_buf", {}).items():
            if k in self.momentum_buf:
                self.momentum_buf[k].copy_(v.to(device=self.state_device, dtype=torch.float32))
        for k, v in state.get("momentum_buf_wd", {}).items():
            if k in self.momentum_buf_wd:
                self.momentum_buf_wd[k].copy_(v.to(device=self.state_device, dtype=torch.float32))
        for k, v in state.get("cum_wd_mlp", {}).items():
            if k in self.cum_wd_mlp:
                self.cum_wd_mlp[k].copy_(v.to(device=self.state_device, dtype=torch.float32))
        self.sync_master_to_model()

    @torch.no_grad()
    def clip_and_step(
        self,
        lr: float,
        max_grad_norm: Optional[float] = DEFAULT_GRAD_CLIP_NORM,
        explicit_grads: Optional[Mapping[str, torch.Tensor]] = None,
        capture_radius_targets: Optional[Sequence[float]] = None,
        probe_layers: Optional[Sequence[int]] = None,
        fisher_neuron_map: Optional[Mapping[int, Mapping[str, np.ndarray]]] = None,
    ) -> Tuple[Dict[str, Any], Dict[float, Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any], Dict[str, Any]]]]:
        """Execute one exact `fp32` clipped optimizer step, streaming `accum_grad_fp32` so peak RAM stays minimal!

        If `explicit_grads` is not passed, consumes `self.accum_grad_fp32` (populated by
        `accumulate_microbatch_grads_fp32()`) or any residual `p.grad` on parameters.
        Returns `(step_info, captured)` where each `captured[r_tgt]` is `(interp_delta, interp_meta, h4_interp)`.
        """
        lr_f = float(lr)
        # Ensure any direct `p.grad` (e.g. single-backward callers/tests) is folded into `accum_grad_fp32`
        if explicit_grads is None:
            self.accumulate_microbatch_grads_fp32()

        # 1. Compute exact global L2 grad norm in fp64 WITHOUT duplicating grad dicts
        grad_sq_sum = 0.0
        mlp_grad_sum = 0.0
        mlp_grad_sq_sum = 0.0
        mlp_grad_count = 0

        for name in self.param_refs.keys():
            g_src = (
                explicit_grads[name].detach().to(device=self.state_device, dtype=torch.float32)
                if (explicit_grads is not None and name in explicit_grads)
                else self.accum_grad_fp32.get(name, None)
            )
            if g_src is None:
                continue
            if not torch.isfinite(g_src).all():
                raise FloatingPointError(f"Non-finite gradient detected on parameter {name} at step {self.step_count + 1}")
            g64 = g_src.to(torch.float64)
            gsq = float(torch.sum(g64 * g64).item())
            grad_sq_sum += gsq
            if name in self.mlp_name_to_key:
                mlp_grad_sum += float(torch.sum(g64).item())
                mlp_grad_sq_sum += gsq
                mlp_grad_count += int(g_src.numel())

        raw_grad_norm = math.sqrt(max(grad_sq_sum, 0.0))
        clip_coef = 1.0
        if max_grad_norm is not None and float(max_grad_norm) > 0.0 and raw_grad_norm > float(max_grad_norm):
            clip_coef = float(max_grad_norm) / (raw_grad_norm + 1e-12)

        self.step_count += 1
        t = self.step_count
        targets = sorted(float(r) for r in (capture_radius_targets or ()))

        r_prev_sq = 0.0
        r_curr_sq = 0.0
        step_mlp_sq = 0.0
        dot_prev_step = 0.0
        dot_step_neg_grad = 0.0
        clipped_mlp_grad_sq = 0.0
        # Popping `accum_grad_fp32` as we grow `step_mlp_deltas` keeps peak RAM minimal!
        # NEVER allocate `step_wd_mlp_deltas` (`16.1 GiB`) — reconstruct exact `dw_step` on the fly!
        step_mlp_deltas: Optional[Dict[Tuple[int, str], torch.Tensor]] = {} if targets else None

        bc1 = 1.0 - (self.beta1 ** t)
        bc2 = 1.0 - (self.beta2 ** t)
        sqrt_bc2 = math.sqrt(bc2)

        for name, p in self.param_refs.items():
            w = self.master_params[name]
            if explicit_grads is not None:
                g = explicit_grads[name].detach().to(device=self.state_device, dtype=torch.float32) if name in explicit_grads else None
            else:
                g = self.accum_grad_fp32.pop(name, None)
            if g is not None and clip_coef < 1.0:
                g = g * clip_coef

            eff_wd = self._effective_wd(w)
            is_mlp = name in self.mlp_name_to_key
            if is_mlp:
                key = self.mlp_name_to_key[name]
                base_w32 = self._base_fp32(name)
                prev_delta = (w - base_w32).to(torch.float64)
                r_prev_sq += float(torch.sum(prev_delta * prev_delta).item())
                w_before_step = w.clone()

            delta_wd: Optional[torch.Tensor] = None
            if g is None:
                if self.optimizer_kind == "adamw" and eff_wd != 0.0:
                    w.add_(w, alpha=-lr_f * eff_wd)
                    if is_mlp:
                        delta_wd = w - w_before_step
                        delta_total_step = delta_wd
                else:
                    if is_mlp:
                        delta_total_step = torch.zeros_like(w)
            elif self.optimizer_kind == "adamw":
                if eff_wd != 0.0:
                    w.add_(w, alpha=-lr_f * eff_wd)
                    if is_mlp:
                        delta_wd = w - w_before_step
                m = self.exp_avg[name]
                v = self.exp_avg_sq[name]
                m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                denom = (v.sqrt() / sqrt_bc2).add_(self.eps)
                step_size = lr_f / bc1
                w.addcdiv_(m, denom, value=-step_size)
                if is_mlp:
                    delta_total_step = w - w_before_step
            else:
                if eff_wd != 0.0:
                    wd_term = eff_wd * w
                    d_p = g + wd_term
                else:
                    wd_term = None
                    d_p = g
                if self.momentum != 0.0:
                    buf = self.momentum_buf[name]
                    if t == 1:
                        buf.copy_(d_p)
                    else:
                        buf.mul_(self.momentum).add_(d_p)
                    w.add_(buf, alpha=-lr_f)
                    if is_mlp:
                        delta_total_step = w - w_before_step
                        if wd_term is not None and self.track_h4:
                            buf_wd = self.momentum_buf_wd[name]
                            if t == 1:
                                buf_wd.copy_(wd_term)
                            else:
                                buf_wd.mul_(self.momentum).add_(wd_term)
                            delta_wd = (-lr_f) * buf_wd
                else:
                    if wd_term is not None:
                        w.add_(wd_term, alpha=-lr_f)
                        if is_mlp:
                            delta_wd = w - w_before_step
                    w.add_(g, alpha=-lr_f)
                    if is_mlp:
                        delta_total_step = w - w_before_step

            # Sync updated fp32 master weight back into live model parameter
            p.copy_(w.to(device=p.device, dtype=p.dtype))

            if is_mlp:
                key = self.mlp_name_to_key[name]
                if delta_wd is not None and key in self.cum_wd_mlp:
                    self.cum_wd_mlp[key].add_(delta_wd)
                curr_delta = (w - base_w32).to(torch.float64)
                step64 = delta_total_step.to(torch.float64)
                r_curr_sq += float(torch.sum(curr_delta * curr_delta).item())
                step_mlp_sq += float(torch.sum(step64 * step64).item())
                dot_prev_step += float(torch.sum(prev_delta * step64).item())
                if g is not None:
                    g64 = g.to(torch.float64)
                    dot_step_neg_grad += float(torch.sum(step64 * (-g64)).item())
                    clipped_mlp_grad_sq += float(torch.sum(g64 * g64).item())
                if step_mlp_deltas is not None:
                    step_mlp_deltas[key] = delta_total_step.detach().to(device="cpu", dtype=torch.float32)
                del w_before_step, base_w32, prev_delta, curr_delta, step64
            del g

        self.accum_grad_fp32.clear()

        r_prev = math.sqrt(max(r_prev_sq, 0.0))
        r_curr = math.sqrt(max(r_curr_sq, 0.0))
        step_norm = math.sqrt(max(step_mlp_sq, 0.0))
        mlp_grad_norm = math.sqrt(max(clipped_mlp_grad_sq, 0.0))
        cos_step_neg_grad = (
            float(dot_step_neg_grad / (step_norm * mlp_grad_norm))
            if (step_norm > 1e-18 and mlp_grad_norm > 1e-18)
            else 0.0
        )

        # Capture any crossed target radii via exact quadratic root + exact tau*-interpolated H4 attribution
        # WITHOUT holding 3 x 16.1 GiB MLP dicts simultaneously:
        # 1) Stream `h4_interp` tensor-by-tensor directly from `step_mlp_deltas` (0 extra dict!).
        # 2) Reuse `step_mlp_deltas` IN-PLACE as `interp_delta` on the single/last crossing (peak 1 x 16.1 GiB!).
        captured: Dict[float, Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any], Dict[str, Any]]] = {}
        if targets and step_mlp_deltas is not None:
            crossed_targets = [r_tgt for r_tgt in targets if r_prev < r_tgt <= r_curr]
            for ci, r_tgt in enumerate(crossed_targets):
                is_last_crossing = (ci == len(crossed_targets) - 1)
                tau, interp_meta = _solve_quadratic_tau_from_scalars(
                    r_prev_sq=r_prev_sq,
                    r_curr_sq=r_curr_sq,
                    step_sq=step_mlp_sq,
                    dot_prev_step=dot_prev_step,
                    target_radius=r_tgt,
                )
                one_minus_tau = 1.0 - tau

                # Compute exact tau*-interpolated H4 stats BEFORE overwriting `step_mlp_deltas` in-place!
                h4_interp = (
                    self.get_h4_decomposition_stats(
                        probe_layers=probe_layers or (),
                        fisher_neuron_map=fisher_neuron_map,
                        tau_for_wd_interp=tau,
                        step_mlp_deltas=step_mlp_deltas,
                        step_lr_for_wd_interp=lr_f,
                    )
                    if self.track_h4
                    else {}
                )

                if is_last_crossing:
                    # Transform `step_mlp_deltas` IN-PLACE -> 0 extra 16.1 GiB allocation!
                    interp_delta = step_mlp_deltas
                    step_mlp_deltas = None
                else:
                    interp_delta = {}

                ach_sq = 0.0
                for name, key in self.mlp_name_to_key.items():
                    d_curr = (self.master_params[name] - self._base_fp32(name)).detach().to(device="cpu", dtype=torch.float64)
                    d_step = (interp_delta[key] if is_last_crossing else step_mlp_deltas[key]).to(torch.float64)  # type: ignore[index]
                    d_interp64 = d_curr - one_minus_tau * d_step
                    d_interp32 = d_interp64.to(torch.float32)
                    ach_sq += float(torch.sum(d_interp32.to(torch.float64) * d_interp32.to(torch.float64)).item())
                    interp_delta[key] = d_interp32
                    del d_curr, d_step, d_interp64
                ach = math.sqrt(max(ach_sq, 0.0))
                interp_meta["achieved_frob"] = float(ach)
                interp_meta["rel_err"] = float(abs(ach - r_tgt) / max(r_tgt, 1e-30))
                interp_meta["crossed_at_step"] = int(t)

                captured[r_tgt] = (interp_delta, interp_meta, h4_interp)
        if step_mlp_deltas is not None:
            step_mlp_deltas.clear()
            del step_mlp_deltas

        mlp_grad_mean = mlp_grad_sum / max(mlp_grad_count, 1)
        mlp_grad_var = max(0.0, (mlp_grad_sq_sum / max(mlp_grad_count, 1)) - mlp_grad_mean * mlp_grad_mean)
        step_info = {
            "step": int(t),
            "lr": float(lr_f),
            "raw_grad_norm": float(raw_grad_norm),
            "clip_coef": float(clip_coef),
            "mlp_grad_norm_clipped": float(mlp_grad_norm),
            "mlp_grad_mean_raw": float(mlp_grad_mean),
            "mlp_grad_std_raw": float(math.sqrt(mlp_grad_var)),
            "mlp_step_frob": float(step_norm),
            "cos_step_neg_grad": float(cos_step_neg_grad),
            "mlp_delta_frob_before": float(r_prev),
            "mlp_delta_frob_after": float(r_curr),
        }
        return step_info, captured

    @torch.no_grad()
    def get_h4_decomposition_stats(
        self,
        probe_layers: Sequence[int],
        fisher_neuron_map: Optional[Mapping[int, Mapping[str, np.ndarray]]] = None,
        override_delta_mlp: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
        tau_for_wd_interp: Optional[float] = None,
        step_wd_mlp_deltas: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
        step_mlp_deltas: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
        step_lr_for_wd_interp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute exact H4 weight-decay vs gradient displacement decomposition (reconstructing
        `DeltaW_grad = DeltaW_total - DeltaW_wd` and `DeltaW_wd_step` on the fly — saving 32.2 GiB RAM!)
        + Adam `(m, v)` vs `F_diag`.
        """
        tot_sq = 0.0
        grad_sq = 0.0
        wd_sq = 0.0
        dot_grad_wd = 0.0
        dot_tot_wd = 0.0
        dot_tot_grad = 0.0
        resid_sq = 0.0
        is_interp = (tau_for_wd_interp is not None) and (override_delta_mlp is not None or step_mlp_deltas is not None)
        one_minus_tau = (1.0 - float(tau_for_wd_interp)) if is_interp else 0.0

        def _get_dt_dw_dg(name: str, key: Tuple[int, str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            d_step64: Optional[torch.Tensor] = None
            if override_delta_mlp is not None:
                dt = override_delta_mlp[key].detach().to(device="cpu", dtype=torch.float64)
            elif is_interp and step_mlp_deltas is not None and key in step_mlp_deltas:
                d_curr = (self.master_params[name] - self._base_fp32(name)).detach().to(device="cpu", dtype=torch.float64)
                d_step64 = step_mlp_deltas[key].detach().to(device="cpu", dtype=torch.float64)
                dt = d_curr - one_minus_tau * d_step64
            else:
                dt = (self.master_params[name] - self._base_fp32(name)).detach().to(device="cpu", dtype=torch.float64)

            if key in self.cum_wd_mlp:
                dw = self.cum_wd_mlp[key].detach().to(device="cpu", dtype=torch.float64)
                if is_interp:
                    if step_wd_mlp_deltas is not None and key in step_wd_mlp_deltas:
                        dw = dw - one_minus_tau * step_wd_mlp_deltas[key].detach().to(device="cpu", dtype=torch.float64)
                    elif step_lr_for_wd_interp is not None:
                        lr_v = float(step_lr_for_wd_interp)
                        if self.optimizer_kind == "sgd" and self.momentum != 0.0 and name in self.momentum_buf_wd:
                            dw_step = (-lr_v) * self.momentum_buf_wd[name].detach().to(device="cpu", dtype=torch.float64)
                        else:
                            if d_step64 is None and step_mlp_deltas is not None and key in step_mlp_deltas:
                                d_step64 = step_mlp_deltas[key].detach().to(device="cpu", dtype=torch.float64)
                            w_after64 = self.master_params[name].detach().to(device="cpu", dtype=torch.float64)
                            w_before64 = (w_after64 - d_step64) if d_step64 is not None else w_after64
                            eff_wd = self._effective_wd(self.master_params[name])
                            dw_step = (-lr_v * eff_wd) * w_before64
                        dw = dw - one_minus_tau * dw_step
            else:
                dw = torch.zeros_like(dt)
            dg = dt - dw
            return dt, dw, dg

        for name, key in self.mlp_name_to_key.items():
            dt, dw, dg = _get_dt_dw_dg(name, key)
            res = dt - (dg + dw)
            tot_sq += float(torch.sum(dt * dt).item())
            grad_sq += float(torch.sum(dg * dg).item())
            wd_sq += float(torch.sum(dw * dw).item())
            dot_grad_wd += float(torch.sum(dg * dw).item())
            dot_tot_wd += float(torch.sum(dt * dw).item())
            dot_tot_grad += float(torch.sum(dt * dg).item())
            resid_sq += float(torch.sum(res * res).item())

        tot_n = math.sqrt(max(tot_sq, 0.0))
        grad_n = math.sqrt(max(grad_sq, 0.0))
        wd_n = math.sqrt(max(wd_sq, 0.0))
        res_n = math.sqrt(max(resid_sq, 0.0))

        decomp: Dict[str, Any] = {
            "attribution_mode": "exact_tau_interpolated" if is_interp else "endpoint",
            "tau_interpolated": float(tau_for_wd_interp) if is_interp else None,
            "optimizer_kind": self.optimizer_kind,
            "weight_decay": float(self.weight_decay),
            "exclude_1d_from_wd": bool(self.exclude_1d_from_wd),
            "momentum": float(self.momentum),
            "step_count": int(self.step_count),
            "delta_total_frob": float(tot_n),
            "delta_grad_frob": float(grad_n),
            "delta_wd_frob": float(wd_n),
            "non_mlp_delta_frob": float(self.compute_current_non_mlp_frob_fp64()),
            "cross_term_2_dot_grad_wd": float(2.0 * dot_grad_wd),
            "identity_residual_frob": float(res_n),
            "identity_rel_err": float(res_n / max(tot_n, 1e-12)),
            "cos_total_wd": float(dot_tot_wd / (tot_n * wd_n)) if (tot_n > 1e-18 and wd_n > 1e-18) else 0.0,
            "cos_total_grad": float(dot_tot_grad / (tot_n * grad_n)) if (tot_n > 1e-18 and grad_n > 1e-18) else 0.0,
            "cos_grad_wd": float(dot_grad_wd / (grad_n * wd_n)) if (grad_n > 1e-18 and wd_n > 1e-18) else 0.0,
            "wd_over_total_norm_ratio": float(wd_n / max(tot_n, 1e-18)) if tot_n > 1e-18 else 0.0,
        }

        state_vs_fisher: Dict[str, Any] = {}
        if fisher_neuron_map is not None:
            rhos_cg: List[float] = []
            rhos_cwd: List[float] = []
            rhos_m: List[float] = []
            rhos_v: List[float] = []
            rhos_white: List[float] = []

            for l in [int(x) for x in probe_layers]:
                if l not in fisher_neuron_map:
                    continue
                f_tot = np.asarray(fisher_neuron_map[l]["total"], dtype=np.float64)
                cg_by_p: Dict[str, torch.Tensor] = {}
                cwd_by_p: Dict[str, torch.Tensor] = {}
                for p_name in PROJECTIONS:
                    _, dw_p, dg_p = _get_dt_dw_dg(self.key_to_mlp_name[(l, p_name)], (l, p_name))
                    cg_by_p[p_name] = dg_p
                    cwd_by_p[p_name] = dw_p
                rhos_cg.append(float(cf.spearman_fp64(f_tot, cf.compute_neuron_sq_norms(cg_by_p)["total"])["rho"]))
                rhos_cwd.append(float(cf.spearman_fp64(f_tot, cf.compute_neuron_sq_norms(cwd_by_p)["total"])["rho"]))

                if self.optimizer_kind == "adamw":
                    m_by_p = {p: self.exp_avg[self.key_to_mlp_name[(l, p)]] for p in PROJECTIONS}
                    v_by_p = {p: self.exp_avg_sq[self.key_to_mlp_name[(l, p)]] for p in PROJECTIONS}
                    w_by_p = {
                        p: m_by_p[p].to(torch.float64) / (v_by_p[p].to(torch.float64).sqrt() + self.eps)
                        for p in PROJECTIONS
                    }
                    v_neuron = (
                        v_by_p["gate_proj"].to(torch.float64).sum(dim=1).cpu().numpy()
                        + v_by_p["up_proj"].to(torch.float64).sum(dim=1).cpu().numpy()
                        + v_by_p["down_proj"].to(torch.float64).sum(dim=0).cpu().numpy()
                    )
                    rhos_m.append(float(cf.spearman_fp64(f_tot, cf.compute_neuron_sq_norms(m_by_p)["total"])["rho"]))
                    rhos_v.append(float(cf.spearman_fp64(f_tot, v_neuron)["rho"]))
                    rhos_white.append(float(cf.spearman_fp64(f_tot, cf.compute_neuron_sq_norms(w_by_p)["total"])["rho"]))

            state_vs_fisher = {
                "rho_cum_grad_sq_vs_F_diag": float(np.mean(rhos_cg)) if rhos_cg else None,
                "rho_cum_wd_sq_vs_F_diag": float(np.mean(rhos_cwd)) if rhos_cwd else None,
                "rho_adam_m_sq_vs_F_diag": float(np.mean(rhos_m)) if rhos_m else None,
                "rho_adam_v_sum_vs_F_diag": float(np.mean(rhos_v)) if rhos_v else None,
                "rho_adam_whitened_step_sq_vs_F_diag": float(np.mean(rhos_white)) if rhos_white else None,
            }

        decomp["state_vs_fisher_probe"] = state_vs_fisher
        return decomp


# ---------------------------------------------------------------------------
# 5. Exact Matched-Radius Interpolation, BF16 Shadow & SGD LR Calibration
# ---------------------------------------------------------------------------

def _solve_quadratic_tau_from_scalars(
    r_prev_sq: float,
    r_curr_sq: float,
    step_sq: float,
    dot_prev_step: float,
    target_radius: float,
) -> Tuple[float, Dict[str, Any]]:
    """Solve `||DeltaW_prev + tau * d||_F^2 = target_radius^2` for unique root `tau in [0, 1]`."""
    r_tgt = float(target_radius)
    r_tgt_sq = r_tgt * r_tgt
    a = float(step_sq)
    b = 2.0 * float(dot_prev_step)
    c = float(r_prev_sq) - r_tgt_sq
    if a <= 1e-30:
        raise ValueError(f"Zero step norm while interpolating to radius {r_tgt}")
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        if disc > -1e-10 * max(1.0, b * b):
            disc = 0.0
        else:
            raise ValueError(f"Negative discriminant {disc} solving radius interpolation")
    tau = (-b + math.sqrt(disc)) / (2.0 * a)
    tau = max(0.0, min(1.0, float(tau)))
    return tau, {
        "tau": float(tau),
        "target_radius": float(r_tgt),
        "r_prev": float(math.sqrt(max(r_prev_sq, 0.0))),
        "r_curr": float(math.sqrt(max(r_curr_sq, 0.0))),
        "step_frob": float(math.sqrt(max(a, 0.0))),
        "method": "exact_quadratic_fp64",
    }


def interpolate_mlp_delta_to_target_radius(
    delta_prev: Mapping[Tuple[int, str], torch.Tensor],
    delta_curr: Mapping[Tuple[int, str], torch.Tensor],
    target_radius: float,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Pure-function exact `fp64` interpolation hitting `||DeltaW(tau*)||_F == target_radius`."""
    r_prev_sq = 0.0
    r_curr_sq = 0.0
    step_sq = 0.0
    dot_ps = 0.0
    for k in delta_prev.keys():
        dp = delta_prev[k].detach().to(torch.float64)
        dc = delta_curr[k].detach().to(torch.float64)
        ds = dc - dp
        r_prev_sq += float(torch.sum(dp * dp).item())
        r_curr_sq += float(torch.sum(dc * dc).item())
        step_sq += float(torch.sum(ds * ds).item())
        dot_ps += float(torch.sum(dp * ds).item())

    r_prev = math.sqrt(max(r_prev_sq, 0.0))
    r_curr = math.sqrt(max(r_curr_sq, 0.0))
    r_tgt = float(target_radius)
    if not (r_prev <= r_tgt <= r_curr + 1e-12):
        raise ValueError(f"Target radius {r_tgt} not bracketed by [{r_prev}, {r_curr}]")

    tau, meta = _solve_quadratic_tau_from_scalars(r_prev_sq, r_curr_sq, step_sq, dot_ps, r_tgt)
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for k in delta_prev.keys():
        dp = delta_prev[k].detach().to(torch.float64)
        dc = delta_curr[k].detach().to(torch.float64)
        out[k] = (dp + tau * (dc - dp)).to(torch.float32)
    ach = cf.compute_delta_frob_norm_fp64(out)
    meta["achieved_frob"] = float(ach)
    meta["rel_err"] = float(abs(ach - r_tgt) / max(r_tgt, 1e-30))
    return out, meta


def evaluate_bf16_shadow_attainability(
    base_params_cpu: Mapping[str, torch.Tensor],
    mlp_name_to_key: Mapping[str, Tuple[int, str]],
    delta_fp32: Mapping[Tuple[int, str], torch.Tensor],
    target_radius: Optional[float] = None,
    rel_tol: float = 0.02,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Evaluate exact BF16-cast shadow `Q_BF16(W_base_bf16 + DeltaW) - W_base_bf16` on the fly
    directly from the single CPU base snapshot (no duplicate `base_mlp_fp32` copy!).
    """
    delta_bf16: Dict[Tuple[int, str], torch.Tensor] = {}
    native_nsq = 0.0
    cast_nsq = 0.0
    diff_nsq = 0.0
    nz = 0
    tot = 0

    key_to_name = {v: k for k, v in mlp_name_to_key.items()}
    for k in sorted(delta_fp32.keys()):
        wb_q = base_params_cpu[key_to_name[k]].detach().to(device="cpu", dtype=torch.bfloat16).to(torch.float32)
        dw_nat = delta_fp32[k].detach().to(device="cpu", dtype=torch.float32)
        wt_q = (wb_q + dw_nat).to(torch.bfloat16).to(torch.float32)
        dw_q = wt_q - wb_q
        delta_bf16[k] = dw_q
        native_nsq += float(dw_nat.to(torch.float64).pow(2).sum().item())
        cast_nsq += float(dw_q.to(torch.float64).pow(2).sum().item())
        diff_nsq += float((dw_nat - dw_q).to(torch.float64).pow(2).sum().item())
        nz += int((dw_q != 0.0).sum().item())
        tot += int(dw_q.numel())

    fp32_frob = float(math.sqrt(max(native_nsq, 0.0)))
    bf16_frob = float(math.sqrt(max(cast_nsq, 0.0)))
    qres_frob = float(math.sqrt(max(diff_nsq, 0.0)))
    nz_frac = float(nz / max(tot, 1))

    bf16_rel_err: Optional[float] = None
    if bf16_frob <= 1e-12:
        status = "bf16_zero_underflow"
        if target_radius is not None:
            bf16_rel_err = 1.0
    elif target_radius is not None:
        bf16_rel_err = float(abs(bf16_frob - float(target_radius)) / max(float(target_radius), 1e-30))
        status = "attained_within_tol" if bf16_rel_err <= float(rel_tol) else "bf16_staircase_mismatch"
    else:
        status = "fixed_budget_nonzero"

    meta = {
        "native_f32_delta_frob": fp32_frob,
        "bf16_cast_delta_frob": bf16_frob,
        "quantization_residual_frob": qres_frob,
        "quantization_residual_over_native_ratio": float(qres_frob / max(fp32_frob, 1e-30)) if fp32_frob > 1e-30 else 0.0,
        "fp32_frob": fp32_frob,
        "bf16_frob": bf16_frob,
        "bf16_over_fp32_frob_ratio": float(bf16_frob / max(fp32_frob, 1e-30)) if fp32_frob > 1e-30 else 0.0,
        "bf16_nonzero_entry_frac": nz_frac,
        "target_radius": float(target_radius) if target_radius is not None else None,
        "bf16_rel_radius_err": bf16_rel_err,
        "bf16_target_status": status,
    }
    return delta_bf16, meta


def calibrate_sgd_lr_for_target_step_norm(
    model: nn.Module,
    adapter: MLPAdapter,
    base_params_cpu: Mapping[str, torch.Tensor],
    probe_samples: Sequence[RolloutSample],
    pad_token_id: int,
    device: torch.device,
    adam_lr: float,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    n_probe_steps: int = 3,
    offload_states_to_cpu: bool = True,
) -> Dict[str, Any]:
    """Deterministic 3-step initial gradient-norm calibration matching `||DeltaW_step(SGD)||_F`
    to `||DeltaW_step(AdamW)||_F` so ALL 4 H4 optimizers smoothly cross `3.34`, `15.0`, and `50.0`!
    """
    assert_zero_active_dropout(model)
    mbs = max(1, int(micro_batch_size))
    gacc = max(1, int(grad_accum_steps))
    sps = mbs * gacc
    steps = min(int(n_probe_steps), max(1, len(probe_samples) // max(1, sps)))
    if not probe_samples:
        raise ValueError("Need non-empty probe_samples for SGD LR calibration")

    def _run_probe(opt_kind: Literal["adamw", "sgd"], lr_val: float, mom: float, clip: Optional[float]) -> Tuple[float, float]:
        for p in model.parameters():
            p.requires_grad_(True)
            p.grad = None
        model.train()
        opt = FP32MasterOptimizer(
            model=model,
            adapter=adapter,
            optimizer_kind=opt_kind,
            weight_decay=0.0,
            momentum=mom,
            offload_states_to_cpu=offload_states_to_cpu,
            base_master_params=base_params_cpu,
            track_h4=False,
        )
        step_norms: List[float] = []
        grad_norms: List[float] = []
        for s_i in range(steps):
            batch = list(probe_samples[s_i * sps : (s_i + 1) * sps]) or list(probe_samples[:sps])
            step_denom = compute_step_loss_denominator(batch, "nll")
            opt.zero_grad()
            n_mb = int(math.ceil(len(batch) / float(mbs)))
            for mb_i in range(n_mb):
                mb = batch[mb_i * mbs : (mb_i + 1) * mbs]
                if not mb:
                    continue
                loss_mb, _ = compute_batch_loss_fp32(
                    model=model,
                    batch_samples=mb,
                    objective="nll",
                    pad_token_id=pad_token_id,
                    device=device,
                    denom_override=step_denom,
                )
                loss_mb.backward()
                opt.accumulate_microbatch_grads_fp32()
            info, _ = opt.clip_and_step(lr=lr_val, max_grad_norm=clip)
            step_norms.append(float(info["mlp_step_frob"]))
            grad_norms.append(float(info["mlp_grad_norm_clipped"]))
        del opt
        gc.collect()
        _empty_cuda_cache(device)
        return float(np.mean(step_norms)), float(np.mean(grad_norms))

    adam_step_norm, adam_grad_norm = _run_probe("adamw", lr_val=float(adam_lr), mom=0.0, clip=DEFAULT_GRAD_CLIP_NORM)
    # Unit-LR SGD probes (tiny lr=1e-4 to keep weights near base!) measure exact step-norm per unit LR
    unit_lr = 1e-4
    sgd00_unit_step, sgd00_grad_norm = _run_probe("sgd", lr_val=unit_lr, mom=0.0, clip=DEFAULT_SGD_GRAD_CLIP_NORM)
    sgd09_unit_step, _ = _run_probe("sgd", lr_val=unit_lr, mom=0.9, clip=DEFAULT_SGD_GRAD_CLIP_NORM)

    # Restore model weights from base snapshot
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(base_params_cpu[name].to(device=p.device, dtype=p.dtype))
            p.grad = None

    # Scale LRs so steady-state per-step displacement matches AdamW (account for mom=0.9 long-horizon amplification ~3.0x over 3-step probe)
    ratio_00 = adam_step_norm / max(sgd00_unit_step, 1e-12)
    lr_sgd_mom00 = float(min(max(unit_lr * ratio_00, 1e-4), 5.0))
    ratio_09 = adam_step_norm / max(sgd09_unit_step * 2.0, 1e-12)
    lr_sgd_mom09 = float(min(max(unit_lr * ratio_09, 1e-4), 2.0))

    return {
        "adam_lr": float(adam_lr),
        "n_probe_steps": int(steps),
        "adam_mean_step_frob": float(adam_step_norm),
        "adam_mean_mlp_grad_norm": float(adam_grad_norm),
        "sgd00_mean_mlp_grad_norm": float(sgd00_grad_norm),
        "calibrated_sgd_mom00_lr": lr_sgd_mom00,
        "calibrated_sgd_mom09_lr": lr_sgd_mom09,
        "sgd_max_grad_norm": float(DEFAULT_SGD_GRAD_CLIP_NORM),
    }


# ---------------------------------------------------------------------------
# 6. End-to-End Mixed-Precision vs. Pure-FP32 Multi-Step Parity Gate (<=125 GB RAM)
# ---------------------------------------------------------------------------

class _Layer0MLPParityShim(nn.Module):
    """Lightweight 1-layer clone wrapping layer-0 MLP + 1D RMSNorm to test `FP32MasterOptimizer` itself at 7B."""

    def __init__(self, gate_w: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor, norm_w: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(gate_w.shape[1], gate_w.shape[0], bias=False)
        self.mlp.up_proj = nn.Linear(up_w.shape[1], up_w.shape[0], bias=False)
        self.mlp.down_proj = nn.Linear(down_w.shape[1], down_w.shape[0], bias=False)
        with torch.no_grad():
            self.mlp.gate_proj.weight.copy_(gate_w)
            self.mlp.up_proj.weight.copy_(up_w)
            self.mlp.down_proj.weight.copy_(down_w)
        if norm_w is not None:
            self.norm_weight = nn.Parameter(norm_w.clone())


class _ShimAdapter:
    def __init__(self, layer_mod: _Layer0MLPParityShim) -> None:
        self.n_layers = 1
        self.layers = [layer_mod]


def run_mixed_vs_fp32_parity_gate(
    model_fp32: nn.Module,
    adapter: MLPAdapter,
    pilot_batches: Sequence[Sequence[RolloutSample]],
    pad_token_id: int,
    device: torch.device,
    base_params_cpu: Optional[Mapping[str, torch.Tensor]] = None,
    lr: float = 1e-4,
    weight_decay: float = 0.1,
    n_steps: int = 3,
    grad_accum_steps: int = 2,
    opt_rel_tol: float = 1e-6,
    step_grad_cos_min: float = 0.99,
    step_grad_rel_norm_tol: float = 0.05,
    update_cos_min: float = 0.985,
    sgd_update_cos_min: float = 0.995,
    update_rel_norm_tol: float = 0.05,
    optimizer_kind: Literal["adamw", "sgd"] = "adamw",
    offload_states_to_cpu: bool = True,
    min_free_disk_gb: float = DEFAULT_MIN_FREE_DISK_GB,
    temp_dir_root: Optional[Path] = None,
    force_disk_streaming: bool = False,
    abort_on_fail: bool = True,
) -> Dict[str, Any]:
    """Mandatory Gate-1 hardened dual parity verification on the actual loaded model architecture:
      1. Tests `FP32MasterOptimizer` ITSELF (never bypassing it!) against `torch.optim.AdamW`
         (with 1D norm WD exclusion) and `torch.optim.SGD(mom=0.9)` (`max_rel_err < 1e-6`).
      2. Tests REAL multi-microbatch (`grad_accum_steps=2`) true-`fp32` gradient accumulation
         end-to-end (`bf16`-fwd/bwd + `model.train()` active grad ckpt + CPU `fp32` accum + `fp32` master)
         vs pure-`fp32`, interleaving pure & mixed step-by-step so at most ONE step's temp gradient
         `.pt` file (`<= 16.5 GiB`, never `64.5 GiB`!) exists on disk and is deleted immediately after
         step `t` finishes (with `>= 40 GiB` temp-dir free disk check and ZERO `pure_delta.pt`!).
      3. Gates BOTH per-step gradient cosine (`>= 0.99`) & rel norm error (`<= 0.05`) AND final
         3-step update cosine (`>= 0.985` AdamW / `>= 0.995` SGD) & rel norm error (`<= 0.05`).
    Restores `model_fp32` bit-identically from `base_params_cpu` before returning!
    """
    enforce_pure_fp32_no_tf32()
    assert_zero_active_dropout(model_fp32)
    steps_to_run = min(int(n_steps), len(pilot_batches))
    if steps_to_run < 1:
        raise ValueError("Need at least 1 pilot batch for parity gate")

    # Use provided single CPU base snapshot (NO extra 29.2 GB clone on 7B!)
    if base_params_cpu is None:
        base_ref = {k: p.detach().to(device="cpu", dtype=torch.float32).clone() for k, p in model_fp32.named_parameters()}
    else:
        base_ref = base_params_cpu

    mlp_map = _map_mlp_param_names(model_fp32, adapter)
    total_params = sum(int(t.numel()) for t in base_ref.values())
    use_disk_streaming = bool(force_disk_streaming or (total_params > 5_000_000))

    # --- Part 1: Optimizer-step parity using FP32MasterOptimizer ITSELF ---
    opt_parity: Dict[str, Any] = {}
    if total_params <= 5_000_000:
        test_mod: nn.Module = model_fp32
        test_ad: Any = adapter
        test_base = base_ref
    else:
        # Build lightweight layer-0 MLP + 1D RMSNorm clone to test FP32MasterOptimizer directly in <1s!
        l0_names = {proj: n for n, (li, proj) in mlp_map.items() if li == 0}
        norm_1d_name = next((n for n, t in base_ref.items() if t.ndim == 1), None)
        shim = _Layer0MLPParityShim(
            gate_w=get_base_param_fp32(base_ref, l0_names["gate_proj"]),
            up_w=get_base_param_fp32(base_ref, l0_names["up_proj"]),
            down_w=get_base_param_fp32(base_ref, l0_names["down_proj"]),
            norm_w=get_base_param_fp32(base_ref, norm_1d_name) if norm_1d_name is not None else None,
        )
        test_mod = shim
        test_ad = _ShimAdapter(shim)
        test_base = {n: p.detach().clone() for n, p in shim.named_parameters()}

    for opt_k, wd_val, mom_val in (("adamw", weight_decay, 0.0), ("sgd", 0.0, 0.9)):
        custom_opt = FP32MasterOptimizer(
            test_mod,
            test_ad,
            optimizer_kind=opt_k,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=wd_val,
            momentum=mom_val,
            exclude_1d_from_wd=True,
            offload_states_to_cpu=True,
            base_master_params=test_base,
            track_h4=False,
        )
        names_ord = list(custom_opt.param_refs.keys())
        ref_params_map = {n: nn.Parameter(get_base_param_fp32(test_base, n).clone()) for n in names_ord}
        decay_ps = [ref_params_map[n] for n in names_ord if ref_params_map[n].ndim >= 2]
        nodecay_ps = [ref_params_map[n] for n in names_ord if ref_params_map[n].ndim < 2]
        param_groups = [{"params": decay_ps, "weight_decay": wd_val}]
        if nodecay_ps:
            param_groups.append({"params": nodecay_ps, "weight_decay": 0.0})
        if opt_k == "adamw":
            ref_opt: torch.optim.Optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
        else:
            ref_opt = torch.optim.SGD(param_groups, lr=lr, momentum=mom_val)

        for s_idx in range(steps_to_run):
            gen = torch.Generator(device="cpu").manual_seed(9001 + s_idx * 17)
            syn_grads = {n: torch.randn(ref_params_map[n].shape, generator=gen, dtype=torch.float32) * 0.01 for n in names_ord}
            custom_opt.clip_and_step(lr=lr, max_grad_norm=0.0, explicit_grads=syn_grads)
            ref_opt.zero_grad()
            for n in names_ord:
                ref_params_map[n].grad = syn_grads[n].clone()
            ref_opt.step()

        max_rel = 0.0
        for n in names_ord:
            rp = ref_params_map[n]
            diff = custom_opt.master_params[n].cpu().to(torch.float64) - rp.detach().to(torch.float64)
            denom = max(float(torch.linalg.norm(rp.detach().to(torch.float64)).item()), 1e-12)
            max_rel = max(max_rel, float(torch.linalg.norm(diff).item()) / denom)
        opt_parity[opt_k] = {"max_rel_err": float(max_rel), "tol": float(opt_rel_tol), "passed": bool(max_rel < opt_rel_tol)}
        del custom_opt, ref_opt, ref_params_map
    if total_params > 5_000_000:
        del test_mod, test_ad, test_base
    gc.collect()

    # Helper: split each pilot step batch into `grad_accum_steps` micro-batches to test REAL multi-microbatch accum!
    def _split_microbatches(step_batch: Sequence[RolloutSample]) -> List[List[RolloutSample]]:
        n_b = len(step_batch)
        g_eff = min(max(1, int(grad_accum_steps)), n_b)
        if g_eff == 1:
            return [list(step_batch)]
        mbs: List[List[RolloutSample]] = []
        for i in range(g_eff):
            s0 = (i * n_b) // g_eff
            s1 = ((i + 1) * n_b) // g_eff
            if s1 > s0:
                mbs.append(list(step_batch[s0:s1]))
        return mbs

    # --- Part 2: Interleaved Step-by-Step Multi-Microbatch Mixed vs Pure-FP32 Parity ---
    # Peak temp disk <= 16.5 GiB (1 step grad file, immediately compared & deleted after step t; ZERO pure_delta.pt!).
    tmp_dir_parent = str(temp_dir_root) if temp_dir_root is not None else None
    if temp_dir_root is not None:
        temp_dir_root.mkdir(parents=True, exist_ok=True)
    tmp_dir_ctx = (
        tempfile.TemporaryDirectory(prefix="v7_parity_", dir=tmp_dir_parent)
        if use_disk_streaming
        else contextlib.nullcontext(None)
    )
    max_simultaneous_temp_files = 0
    temp_disk_check: Optional[Dict[str, float]] = None

    with tmp_dir_ctx as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str) if tmp_dir_str is not None else None
        if tmp_dir is not None:
            temp_disk_check = check_free_disk_space(tmp_dir, min_free_gb=float(min_free_disk_gb))

        for p in model_fp32.parameters():
            p.requires_grad_(True)
            p.grad = None

        opt_pure = FP32MasterOptimizer(
            model_fp32,
            adapter,
            optimizer_kind=optimizer_kind,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=weight_decay if optimizer_kind == "adamw" else 0.0,
            momentum=0.9 if optimizer_kind == "sgd" else 0.0,
            offload_states_to_cpu=offload_states_to_cpu,
            base_master_params=base_ref,
            track_h4=False,
        )
        opt_mixed = FP32MasterOptimizer(
            model_fp32,
            adapter,
            optimizer_kind=optimizer_kind,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=weight_decay if optimizer_kind == "adamw" else 0.0,
            momentum=0.9 if optimizer_kind == "sgd" else 0.0,
            offload_states_to_cpu=offload_states_to_cpu,
            base_master_params=base_ref,
            track_h4=False,
        )

        step_grad_metrics: List[Dict[str, float]] = []
        for s_idx in range(steps_to_run):
            step_batch = pilot_batches[s_idx]
            step_denom = compute_step_loss_denominator(step_batch, "nll")
            mbs = _split_microbatches(step_batch)

            # 2A(t): Pure-FP32 step `s_idx`
            model_fp32.to(device=device, dtype=torch.float32)
            opt_pure.sync_master_to_model()
            model_fp32.train()
            opt_pure.zero_grad()
            for mb in mbs:
                loss_p, _ = compute_batch_loss_fp32(
                    model_fp32, mb, "nll", pad_token_id, device, denom_override=step_denom
                )
                loss_p.backward()
                opt_pure.accumulate_microbatch_grads_fp32()

            mlp_g_snap = {
                key: opt_pure.accum_grad_fp32[name].detach().to(device="cpu", dtype=torch.float32).clone()
                for name, key in mlp_map.items()
                if name in opt_pure.accum_grad_fp32
            }
            gp_path: Optional[Path] = None
            if tmp_dir is not None:
                gp_path = tmp_dir / f"pure_grad_s{s_idx}.pt"
                torch.save(mlp_g_snap, gp_path)
                del mlp_g_snap
                gp_mem: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
                max_simultaneous_temp_files = max(max_simultaneous_temp_files, len(list(tmp_dir.glob("*.pt"))))
            else:
                gp_mem = mlp_g_snap

            opt_pure.clip_and_step(lr=lr, max_grad_norm=DEFAULT_GRAD_CLIP_NORM)
            _empty_cuda_cache(device)

            # 2B(t): Mixed-Precision (`bf16` fwd/bwd + `fp32` loss + CPU `fp32` grad accum + `fp32` master) step `s_idx`
            model_fp32.to(device=device, dtype=torch.bfloat16)
            opt_mixed.sync_master_to_model()
            model_fp32.train()
            opt_mixed.zero_grad()
            for mb in mbs:
                loss_m, _ = compute_batch_loss_fp32(
                    model_fp32, mb, "nll", pad_token_id, device, denom_override=step_denom
                )
                loss_m.backward()
                opt_mixed.accumulate_microbatch_grads_fp32()

            # Compare against step `s_idx`'s pure-FP32 grad snapshot & IMMEDIATELY DELETE the temp `.pt` file!
            if gp_path is not None:
                gp_dict = torch.load(gp_path, map_location="cpu", weights_only=False)
                gp_path.unlink(missing_ok=True)
            else:
                assert gp_mem is not None
                gp_dict = gp_mem
                gp_mem = None

            dot_g = 0.0
            np_sq = 0.0
            nm_sq = 0.0
            diff_sq = 0.0
            for name, key in mlp_map.items():
                gp = gp_dict[key].to(torch.float64)
                gm = opt_mixed.accum_grad_fp32[name].detach().to(device="cpu", dtype=torch.float64)
                dot_g += float(torch.sum(gp * gm).item())
                np_sq += float(torch.sum(gp * gp).item())
                nm_sq += float(torch.sum(gm * gm).item())
                diff_sq += float(torch.sum((gm - gp).pow(2)).item())
            del gp_dict
            norm_p = math.sqrt(max(np_sq, 0.0))
            norm_m = math.sqrt(max(nm_sq, 0.0))
            g_cos = float(dot_g / max(norm_p * norm_m, 1e-30))
            g_rel_diff = float(math.sqrt(max(diff_sq, 0.0)) / max(norm_p, 1e-30))
            g_rel_norm_err = float(abs(norm_m - norm_p) / max(norm_p, 1e-30))
            step_grad_metrics.append({
                "step": int(s_idx + 1),
                "grad_cos": g_cos,
                "grad_rel_diff": g_rel_diff,
                "grad_rel_norm_err": g_rel_norm_err,
            })
            opt_mixed.clip_and_step(lr=lr, max_grad_norm=DEFAULT_GRAD_CLIP_NORM)
            _empty_cuda_cache(device)

        # Stream final 3-step MLP update comparison directly tensor-by-tensor (ZERO pure_delta.pt & ZERO extra dicts!)
        dot_u = 0.0
        up_sq = 0.0
        um_sq = 0.0
        udiff_sq = 0.0
        for name in mlp_map.keys():
            b32 = get_base_param_fp32(base_ref, name)
            dp = (opt_pure.master_params[name].detach().cpu() - b32).to(torch.float64)
            dm = (opt_mixed.master_params[name].detach().cpu() - b32).to(torch.float64)
            dot_u += float(torch.sum(dp * dm).item())
            up_sq += float(torch.sum(dp * dp).item())
            um_sq += float(torch.sum(dm * dm).item())
            udiff_sq += float(torch.sum((dm - dp).pow(2)).item())
            del b32, dp, dm

        del opt_pure, opt_mixed
        gc.collect()
        _empty_cuda_cache(device)

    # Restore exact initial fp32 model weights!
    model_fp32.to(device=device, dtype=torch.float32)
    model_fp32.eval()
    with torch.no_grad():
        for name, p in model_fp32.named_parameters():
            p.copy_(get_base_param_fp32(base_ref, name, device=device))
            p.requires_grad_(False)
            p.grad = None

    total_cos = float(dot_u / max(math.sqrt(up_sq * um_sq), 1e-30))
    total_rel_err = float(math.sqrt(max(udiff_sq, 0.0)) / max(math.sqrt(up_sq), 1e-30))
    norm_rel_err = float(abs(math.sqrt(um_sq) - math.sqrt(up_sq)) / max(math.sqrt(up_sq), 1e-30))

    min_step_g_cos = min(m["grad_cos"] for m in step_grad_metrics)
    max_step_g_norm_err = max(m["grad_rel_norm_err"] for m in step_grad_metrics)
    eff_update_cos_min = float(sgd_update_cos_min if optimizer_kind == "sgd" else update_cos_min)

    opt_all_ok = all(v["passed"] for v in opt_parity.values())
    step_grads_ok = bool(
        math.isfinite(min_step_g_cos)
        and (min_step_g_cos >= float(step_grad_cos_min))
        and math.isfinite(max_step_g_norm_err)
        and (max_step_g_norm_err <= float(step_grad_rel_norm_tol))
    )
    update_ok = bool(
        math.isfinite(total_cos)
        and (total_cos >= eff_update_cos_min)
        and math.isfinite(norm_rel_err)
        and (norm_rel_err <= float(update_rel_norm_tol))
    )
    e2e_ok = bool(step_grads_ok and update_ok)
    all_passed = bool(opt_all_ok and e2e_ok)
    report = {
        "all_passed": all_passed,
        "n_steps": int(steps_to_run),
        "grad_accum_steps": int(grad_accum_steps),
        "optimizer_kind": optimizer_kind,
        "use_disk_streaming": bool(use_disk_streaming),
        "max_simultaneous_temp_files": int(max_simultaneous_temp_files),
        "temp_disk_check": temp_disk_check,
        "optimizer_identical_grad_parity": opt_parity,
        "end_to_end_mixed_vs_fp32": {
            "step_grad_metrics": step_grad_metrics,
            "min_step_grad_cos": float(min_step_g_cos),
            "max_step_grad_rel_norm_err": float(max_step_g_norm_err),
            "step_grad_cos_min": float(step_grad_cos_min),
            "step_grad_rel_norm_tol": float(step_grad_rel_norm_tol),
            "step_grads_passed": step_grads_ok,
            "pure_fp32_update_frob": float(math.sqrt(up_sq)),
            "mixed_update_frob": float(math.sqrt(um_sq)),
            "total_update_cos": total_cos,
            "total_update_rel_diff": total_rel_err,
            "total_update_rel_norm_err": norm_rel_err,
            "update_cos_min": eff_update_cos_min,
            "update_rel_norm_tol": float(update_rel_norm_tol),
            "update_passed": update_ok,
            "passed": e2e_ok,
        },
    }
    if abort_on_fail and not all_passed:
        raise AssertionError(
            f"Mixed-vs-FP32 Parity Gate FAILED — ABORTING!\n{json.dumps(cf.sanitize_json(report), indent=2)}"
        )
    return report


# ---------------------------------------------------------------------------
# 7. Checkpoint Pure-FP32 Geometry Evaluation (`fp32_primary` + `bf16_shadow`)
# ---------------------------------------------------------------------------

def precompute_base_hidden_states_fp32(
    base_model_fp32: nn.Module,
    corpora: Mapping[str, Sequence[cf.FrozenCorpusSequence]],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """Precompute constant Base `h0` at scored token positions ONCE on CPU (cuts secant KL time in half!)."""
    enforce_pure_fp32_no_tf32()
    base_model_fp32.eval()
    tower, _, _ = cf._get_model_tower_and_lm_head(base_model_fp32)
    accepts_uc = cf._model_accepts_kwarg(tower, "use_cache")
    accepts_am = cf._model_accepts_kwarg(tower, "attention_mask")
    bs = max(1, int(max_batch_size))
    cache: Dict[str, Dict[int, torch.Tensor]] = {}

    for cn, seqs in corpora.items():
        if cn == "wikitext_fisher_m1024":
            continue
        n = len(seqs)
        order = sorted(range(n), key=lambda i: len(seqs[i].token_ids))
        per_seq: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for start in range(0, n, bs):
                batch_orig = order[start : start + bs]
                batch_seqs = [seqs[i] for i in batch_orig]
                ids, mask = cf._collate_right_padded_batch(batch_seqs, pad_token_id=pad_token_id, device=device)
                kw: Dict[str, Any] = {}
                if accepts_uc:
                    kw["use_cache"] = False
                if accepts_am and mask is not None:
                    kw["attention_mask"] = mask
                out = tower(input_ids=ids, **kw)
                h0 = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                for j, orig_i in enumerate(batch_orig):
                    seq = batch_seqs[j]
                    p_i, l_i = int(seq.prompt_len), int(seq.scored_len)
                    per_seq[orig_i] = h0[j, p_i - 1 : p_i - 1 + l_i, :].detach().to(device="cpu", dtype=torch.float32)
        cache[cn] = per_seq
    return cache


def compute_finite_step_secant_kl_cached_h0(
    model: nn.Module,
    adapter: MLPAdapter,
    sequences: Sequence[cf.FrozenCorpusSequence],
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = cf.DEFAULT_LM_HEAD_CHUNK,
    scale: float = 1.0,
    cached_h0: Optional[Mapping[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Exact bit-equivalent secant KL reusing precomputed Base `h0` (avoiding 372 redundant Base passes!)."""
    if cached_h0 is None:
        return cf.compute_finite_step_secant_kl(
            model, adapter, sequences, delta_dict, device=device,
            pad_token_id=pad_token_id, max_batch_size=max_batch_size,
            lm_head_chunk=lm_head_chunk, scale=scale,
        )

    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, lm_head = cf._get_model_tower_and_lm_head(model)
    accepts_uc = cf._model_accepts_kwarg(tower, "use_cache")
    accepts_am = cf._model_accepts_kwarg(tower, "attention_mask")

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

    handles = cf._register_finite_step_delta_hooks(adapter, d_dev, scale=scale)
    try:
        with torch.no_grad():
            for start in range(0, n, bs):
                batch_orig = order[start : start + bs]
                batch_seqs = [sequences[i] for i in batch_orig]
                ids, mask = cf._collate_right_padded_batch(batch_seqs, pad_token_id=pad_token_id, device=device)
                kw: Dict[str, Any] = {}
                if accepts_uc:
                    kw["use_cache"] = False
                if accepts_am and mask is not None:
                    kw["attention_mask"] = mask
                out = tower(input_ids=ids, **kw)
                h1 = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

                h0_parts: List[torch.Tensor] = []
                h1_parts: List[torch.Tensor] = []
                spans: List[Tuple[int, int, int]] = []
                off = 0
                for j, orig_i in enumerate(batch_orig):
                    seq = batch_seqs[j]
                    p_i, l_i = int(seq.prompt_len), int(seq.scored_len)
                    h0_parts.append(cached_h0[orig_i].to(device=device, dtype=torch.float32))
                    h1_parts.append(h1[j, p_i - 1 : p_i - 1 + l_i, :])
                    spans.append((orig_i, off, l_i))
                    off += l_i
                h0_sel = torch.cat(h0_parts, dim=0)
                h1_sel = torch.cat(h1_parts, dim=0)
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
    finally:
        for h in handles:
            h.remove()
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
        "scaled_delta_frob_sq": float(norm_sq),
        "KL_fwd_tok_weighted": kf_tw,
        "KL_rev_tok_weighted": kr_tw,
        "KL_fwd_problem_macro": kf_pm,
        "KL_rev_problem_macro": kr_pm,
        "kappa_secant_tok_weighted": float(2.0 * kf_tw / denom),
        "kappa_secant_problem_macro": float(2.0 * kf_pm / denom),
        "per_problem": {
            "KL_fwd": fwd.tolist(),
            "KL_rev": rev.tolist(),
            "n_tokens": ntok.tolist(),
        },
    }


def _evaluate_single_precision_view(
    base_model_fp32: nn.Module,
    adapter: MLPAdapter,
    corpora: Mapping[str, Sequence[cf.FrozenCorpusSequence]],
    base_mlp_probe_fp32: Mapping[int, Mapping[str, torch.Tensor]],
    delta_mlp: Mapping[Tuple[int, str], torch.Tensor],
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]]],
    probe_layers: Sequence[int],
    use_bf16_nulls: bool,
    device: torch.device,
    pad_token_id: int,
    eval_corpora_names: Optional[Sequence[str]] = None,
    base_h0_cache: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
    max_batch_size: int = 4,
    k_null: int = DEFAULT_K_NULL,
    secant_eps: float = 0.05,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate exact `fwAD` `R_off`, `kappa_true`, `math/wiki` selectivity, secant/full KL, & `rho_diag`/`delta_rho`."""
    delta_frob = cf.compute_delta_frob_norm_fp64(delta_mlp)
    if delta_frob <= 1e-12:
        return {
            "status": "zero_delta",
            "delta_frob": float(delta_frob),
            "use_bf16_nulls": bool(use_bf16_nulls),
        }

    if eval_corpora_names is not None:
        eval_corpora = [c for c in eval_corpora_names if c in corpora]
    else:
        eval_corpora = [c for c in ("math_anchor_gen", "math_human_gold", "wikitext_matched") if c in corpora]

    real_by_corp: Dict[str, Any] = {}
    nulls_by_corp: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: {"C1_rademacher": []} for c in eval_corpora}
    secant_small_by_corp: Dict[str, Any] = {}
    full_kl_by_corp: Dict[str, Any] = {}

    # 1. Real tangent JVP passes first, then FREE `v_hat` BEFORE secant KL (avoids 17.3 GiB VRAM overlap!)
    v_hat, _ = cf.unit_normalize_tangent_dict_fp64(delta_mlp, device=device, in_place=False)
    for cn in eval_corpora:
        real_by_corp[cn] = cf.evaluate_tangent_jvp_corpus(
            base_model_fp32, adapter, corpora[cn], v_hat, device=device,
            pad_token_id=pad_token_id, max_batch_size=max_batch_size,
        )
    del v_hat
    _empty_cuda_cache(device)

    # 2. Secant small-eps & full-step KL (reusing cached Base h0 when available!)
    for cn in eval_corpora:
        seqs = corpora[cn]
        h0_c = base_h0_cache.get(cn) if base_h0_cache is not None else None
        secant_small_by_corp[cn] = compute_finite_step_secant_kl_cached_h0(
            base_model_fp32, adapter, seqs, delta_mlp, device=device, pad_token_id=pad_token_id,
            max_batch_size=max_batch_size, scale=float(secant_eps), cached_h0=h0_c,
        )
        full_kl_by_corp[cn] = compute_finite_step_secant_kl_cached_h0(
            base_model_fp32, adapter, seqs, delta_mlp, device=device, pad_token_id=pad_token_id,
            max_batch_size=max_batch_size, scale=1.0, cached_h0=h0_c,
        )
    _empty_cuda_cache(device)

    # 3. C1 Rademacher null JVP draws (explicitly deleting BOTH `c1_raw` AND `c1_hat`!)
    for k in range(int(k_null)):
        c1_raw = cf.build_rademacher_c1_tangent(delta_mlp, seed=int(seed) + 7919 * k, device=device)
        c1_hat, _ = cf.unit_normalize_tangent_dict_fp64(c1_raw, device=device, in_place=True)
        del c1_raw
        for cn in eval_corpora:
            nulls_by_corp[cn]["C1_rademacher"].append(
                cf.evaluate_tangent_jvp_corpus(
                    base_model_fp32, adapter, corpora[cn], c1_hat, device=device,
                    pad_token_id=pad_token_id, max_batch_size=max_batch_size,
                )
            )
        del c1_hat
        _empty_cuda_cache(device)

    curv_summary = cf.summarize_curvature_vs_nulls(
        real_by_corpus=real_by_corp,
        nulls_by_corpus=nulls_by_corp,
        secant_small_eps_by_corpus=secant_small_by_corp,
        full_step_kl_by_corpus=full_kl_by_corp,
        n_boot=n_boot,
        seed=seed,
    )

    # Diagonal Fisher alignment (global + per-projection gate/up/down)
    dw_probe = {int(l): {p: delta_mlp[(int(l), p)] for p in PROJECTIONS} for l in probe_layers}
    diag_summary = cf.evaluate_diagonal_fisher_alignment(
        fisher_by_corpus=fisher_by_corpus,
        w_pre_probe=base_mlp_probe_fp32,
        dw_probe=dw_probe,
        probe_layers=probe_layers,
        use_bf16_nulls=use_bf16_nulls,
        k_null=k_null,
        seed=seed,
        device=device,
    )

    # Headline scalar roll-up (FIXED `domain_selectivity` key: `f"{math_corp}_over_wiki"`!)
    math_corp = "math_anchor_gen" if "math_anchor_gen" in curv_summary["corpora"] else eval_corpora[0]
    m_curv = curv_summary["corpora"][math_corp]
    w_curv = curv_summary["corpora"].get("wikitext_matched")
    dom_sel = curv_summary.get("domain_selectivity", {}).get(f"{math_corp}_over_wiki", {})
    diag_est = diag_summary["by_estimator"].get("F_exact_tok", next(iter(diag_summary["by_estimator"].values())))
    diag_math = diag_est["per_corpus"].get(math_corp, {})

    headline = {
        "delta_frob": float(delta_frob),
        "R_off_math": m_curv["coordinate_coherence_vs_diag_fisher"]["tok_weighted"]["point"],
        "R_off_math_ci95": m_curv["coordinate_coherence_vs_diag_fisher"]["tok_weighted"]["ci95"],
        "kappa_true_math": m_curv["real"]["kappa_true_tok_weighted"],
        "kappa_true_wiki": w_curv["real"]["kappa_true_tok_weighted"] if w_curv else None,
        "R_off_wiki": w_curv["coordinate_coherence_vs_diag_fisher"]["tok_weighted"]["point"] if w_curv else None,
        "math_over_wiki_kappa_ratio": dom_sel.get("math_over_wiki_kappa_ratio", {}).get("tok_weighted", {}).get("point"),
        "math_over_wiki_R_off_ratio": dom_sel.get("math_over_wiki_R_off_ratio", {}).get("tok_weighted", {}).get("point"),
        "secant_kl_math_eps": secant_small_by_corp[math_corp]["KL_fwd_tok_weighted"],
        "kappa_secant_math_eps": secant_small_by_corp[math_corp]["kappa_secant_tok_weighted"],
        "full_step_kl_math": full_kl_by_corp[math_corp]["KL_fwd_tok_weighted"],
        "rho_diag_math": diag_math.get("global", {}).get("rho_diag"),
        "delta_rho_math": diag_math.get("global", {}).get("delta_rho_vs_null_A"),
        "rho_diag_math_given_W": diag_math.get("global", {}).get("rho_diag_given_W"),
        "math_r_SB": diag_math.get("r_SB"),
        "per_projection_delta_rho_math": {
            p: diag_math.get("per_projection", {}).get(p, {}).get("delta_rho_vs_null_A")
            for p in PROJECTIONS
        },
    }
    return {
        "status": "ok",
        "delta_frob": float(delta_frob),
        "use_bf16_nulls": bool(use_bf16_nulls),
        "eval_corpora": eval_corpora,
        "headline": headline,
        "curvature": curv_summary,
        "diagonal_fisher": diag_summary,
    }


def evaluate_checkpoint_geometry(
    base_model_fp32: nn.Module,
    adapter: MLPAdapter,
    corpora: Mapping[str, Sequence[cf.FrozenCorpusSequence]],
    base_params_cpu: Mapping[str, torch.Tensor],
    mlp_name_to_key: Mapping[str, Tuple[int, str]],
    delta_mlp_fp32: Mapping[Tuple[int, str], torch.Tensor],
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]]],
    probe_layers: Sequence[int],
    device: torch.device,
    pad_token_id: int,
    checkpoint_label: str,
    target_radius: Optional[float] = None,
    h4_diagnostics: Optional[Dict[str, Any]] = None,
    step_meta: Optional[Dict[str, Any]] = None,
    eval_corpora_names: Optional[Sequence[str]] = None,
    base_h0_cache: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
    v6_bridge_corpora: Optional[Mapping[str, Sequence[cf.FrozenCorpusSequence]]] = None,
    v6_bridge_h0_cache: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
    max_batch_size: int = 4,
    k_null: int = DEFAULT_K_NULL,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate BOTH `fp32_primary` AND `bf16_shadow` geometry (+ optional `v6_bridge`) on one checkpoint."""
    base_mlp_probe_fp32 = extract_base_mlp_probe_fp32(base_params_cpu, mlp_name_to_key, probe_layers)

    fp32_view = _evaluate_single_precision_view(
        base_model_fp32=base_model_fp32,
        adapter=adapter,
        corpora=corpora,
        base_mlp_probe_fp32=base_mlp_probe_fp32,
        delta_mlp=delta_mlp_fp32,
        fisher_by_corpus=fisher_by_corpus,
        probe_layers=probe_layers,
        use_bf16_nulls=False,
        device=device,
        pad_token_id=pad_token_id,
        eval_corpora_names=eval_corpora_names,
        base_h0_cache=base_h0_cache,
        max_batch_size=max_batch_size,
        k_null=k_null,
        n_boot=n_boot,
        seed=seed,
    )

    delta_bf16, bf16_cast_meta = evaluate_bf16_shadow_attainability(
        base_params_cpu=base_params_cpu,
        mlp_name_to_key=mlp_name_to_key,
        delta_fp32=delta_mlp_fp32,
        target_radius=target_radius,
    )
    if bf16_cast_meta["bf16_target_status"] == "bf16_zero_underflow":
        bf16_view: Dict[str, Any] = {
            "status": "bf16_zero_underflow",
            "delta_frob": 0.0,
            "use_bf16_nulls": True,
            "cast_meta": bf16_cast_meta,
        }
    else:
        bf16_view = _evaluate_single_precision_view(
            base_model_fp32=base_model_fp32,
            adapter=adapter,
            corpora=corpora,
            base_mlp_probe_fp32=base_mlp_probe_fp32,
            delta_mlp=delta_bf16,
            fisher_by_corpus=fisher_by_corpus,
            probe_layers=probe_layers,
            use_bf16_nulls=True,
            device=device,
            pad_token_id=pad_token_id,
            eval_corpora_names=eval_corpora_names,
            base_h0_cache=base_h0_cache,
            max_batch_size=max_batch_size,
            k_null=k_null,
            n_boot=n_boot,
            seed=seed + 503,
        )
        bf16_view["cast_meta"] = bf16_cast_meta
    del delta_bf16

    out: Dict[str, Any] = {
        "checkpoint_label": str(checkpoint_label),
        "target_radius": float(target_radius) if target_radius is not None else None,
        "step_meta": step_meta or {},
        "h4_diagnostics": h4_diagnostics or {},
        "fp32_primary": fp32_view,
        "bf16_shadow": bf16_view,
    }

    # Optional V6 n=64 GSM8K bridge diagnostic (strictly separate from fresh disjoint n=64 eval!)
    if v6_bridge_corpora is not None and "math_anchor_gen" in v6_bridge_corpora:
        out["v6_bridge"] = _evaluate_single_precision_view(
            base_model_fp32=base_model_fp32,
            adapter=adapter,
            corpora=v6_bridge_corpora,
            base_mlp_probe_fp32=base_mlp_probe_fp32,
            delta_mlp=delta_mlp_fp32,
            fisher_by_corpus=fisher_by_corpus,
            probe_layers=probe_layers,
            use_bf16_nulls=False,
            device=device,
            pad_token_id=pad_token_id,
            eval_corpora_names=[c for c in ("math_anchor_gen", "wikitext_matched") if c in v6_bridge_corpora],
            base_h0_cache=v6_bridge_h0_cache,
            max_batch_size=max_batch_size,
            k_null=min(int(k_null), 5),
            n_boot=min(int(n_boot), 1000),
            seed=seed + 997,
        )

    return out


# ---------------------------------------------------------------------------
# 8. Zero-Sabotage Causal Verdict Classifier (Affirmative Matched-Radius Only!)
# ---------------------------------------------------------------------------

def _get_ckpt_metric(arm_res: Optional[Mapping[str, Any]], ckpt_label: str, field: str, view: str = "fp32_primary") -> Optional[float]:
    if not arm_res:
        return None
    ckpt = arm_res.get("checkpoints", {}).get(ckpt_label)
    if not ckpt:
        return None
    v = ckpt.get(view, {})
    if v.get("status") != "ok":
        return None
    val = v.get("headline", {}).get(field)
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _safe_ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or abs(den) <= 1e-12:
        return None
    r = float(num) / float(den)
    return r if math.isfinite(r) else None


def classify_controlled_causal_verdicts(
    arm_results: Mapping[str, Mapping[str, Any]],
    stage1c_passed: bool,
    parity_gate_passed: bool,
    math_r_sb: Optional[float] = None,
    wiki_r_sb: Optional[float] = None,
    primary_radius_tag: str = "r3p34",
    r_off_sep_ratio: float = 3.0,
    delta_rho_sep_abs: float = 0.08,
    r_sb_threshold: float = 0.75,
) -> Dict[str, Any]:
    """Classify non-overlapping causal verdicts across H1, H2, H3, H4 with ZERO sabotage traps
    AND ZERO unmatched-radius / missing-arm false-null verdicts!

    Strict rules:
      - NEVER fall back to unmatched `fixed_budget` in H4 matched-radius comparisons!
      - NEVER emit `OPTIMIZER_INVARIANT` or `NO_RL_OBJECTIVE_EFFECT` when comparator arms are
        missing at the matched radius -> emit `UNRESOLVED` with explicit `missing_arms`!
      - WikiText diagonal-Fisher `r_SB` NEVER vetoes primary math/curvature verdicts!
    """
    math_rel_ok = True if math_r_sb is None else (float(math_r_sb) >= float(r_sb_threshold))
    wiki_rel_ok = True if wiki_r_sb is None else (float(wiki_r_sb) >= float(r_sb_threshold))

    if (not stage1c_passed) or (not parity_gate_passed):
        return {
            "overall_primary_mechanism": "INVALID_PRECISION_OR_PARITY_GATE_FAILED",
            "gating": {
                "stage1c_passed": bool(stage1c_passed),
                "parity_gate_passed": bool(parity_gate_passed),
                "math_r_sb": math_r_sb,
                "math_rel_ok": bool(math_rel_ok),
                "wiki_r_sb": wiki_r_sb,
                "wiki_rel_ok": bool(wiki_rel_ok),
                "wiki_vetoes_primary": False,
            },
            "hypotheses": {},
        }

    adamw01_res = arm_results.get("opt_adamw_wd01") or arm_results.get("off_policy_pos")
    off_res = arm_results.get("off_policy_pos") or arm_results.get("opt_adamw_wd01")
    on_res = arm_results.get("on_policy_pos_reweighted")
    null_res = arm_results.get("score_noise_null")
    samebuf_grpo = arm_results.get("samebuf_grpo")
    live_grpo = arm_results.get("live_grpo")
    live_rft = arm_results.get("live_rft")
    adamw00_res = arm_results.get("opt_adamw_wd00")
    sgd09_res = arm_results.get("opt_sgd_mom09")
    sgd00_res = arm_results.get("opt_sgd_mom00")

    # --- H1: Step-Size / Radius Trajectory (`3.34 -> 15.0 -> 50.0` on `off_policy_pos`/`opt_adamw_wd01`) ---
    r_tags = [t for t in (primary_radius_tag, "r15p00", "r50p00") if _get_ckpt_metric(adamw01_res, t, "R_off_math") is not None]
    h1_r_off_traj = {t: _get_ckpt_metric(adamw01_res, t, "R_off_math") for t in r_tags}
    h1_drho_traj = {t: _get_ckpt_metric(adamw01_res, t, "delta_rho_math") for t in r_tags}
    h1_missing: List[str] = []
    if len(r_tags) < 2:
        h1_missing.append(f"need >=2 matched radii on off_policy_pos/opt_adamw_wd01, got {r_tags}")
        decay_ratio = None
        h1_verdict = "UNRESOLVED"
    else:
        r_lo, r_hi = h1_r_off_traj[r_tags[0]], h1_r_off_traj[r_tags[-1]]
        dr_lo, dr_hi = h1_drho_traj[r_tags[0]], h1_drho_traj[r_tags[-1]]
        decay_ratio = _safe_ratio(r_lo, r_hi)
        r_off_decays = (decay_ratio is not None) and (decay_ratio >= r_off_sep_ratio)
        sign_flips = bool(
            math_rel_ok
            and (dr_lo is not None)
            and (dr_hi is not None)
            and (dr_lo > 0.02)
            and (dr_hi < -0.02)
            and ((dr_lo - dr_hi) >= delta_rho_sep_abs)
        )
        if r_off_decays and sign_flips:
            h1_verdict = "RADIUS_DRIVEN_DECAY_AND_SIGN_FLIP"
        elif r_off_decays:
            h1_verdict = "RADIUS_DRIVEN_DECAY"
        elif sign_flips:
            h1_verdict = "RADIUS_DRIVEN_SIGN_FLIP"
        else:
            h1_verdict = "RADIUS_INVARIANT_IN_TESTED_RANGE"

    h1_block = {
        "verdict": h1_verdict,
        "missing_arms": h1_missing,
        "radii_evaluated": r_tags,
        "R_off_math_trajectory": h1_r_off_traj,
        "delta_rho_math_trajectory": h1_drho_traj,
        "R_off_small_over_large_ratio": decay_ratio,
        "note": "Tested up to max captured radius; invariance up to 50 does not exclude larger-radius equilibrium.",
    }

    # --- H2: On-Policy vs Off-Policy (strictly at matched radius, anchored by score_noise_null) ---
    r_on_m = _get_ckpt_metric(on_res, primary_radius_tag, "R_off_math")
    r_off_m = _get_ckpt_metric(off_res, primary_radius_tag, "R_off_math")
    r_null_m = _get_ckpt_metric(null_res, primary_radius_tag, "R_off_math")
    dr_on_m = _get_ckpt_metric(on_res, primary_radius_tag, "delta_rho_math")
    dr_off_m = _get_ckpt_metric(off_res, primary_radius_tag, "delta_rho_math")

    r_on_b = _get_ckpt_metric(on_res, "fixed_budget", "R_off_math")
    r_off_b = _get_ckpt_metric(off_res, "fixed_budget", "R_off_math")

    h2_ratio_m = _safe_ratio(r_on_m, r_off_m)
    h2_ratio_b = _safe_ratio(r_on_b, r_off_b)
    h2_vs_null = _safe_ratio(r_on_m, r_null_m)
    h2_drho_diff = (dr_on_m - dr_off_m) if (dr_on_m is not None and dr_off_m is not None) else None
    h2_missing: List[str] = []
    if r_on_m is None:
        h2_missing.append(f"on_policy_pos_reweighted@{primary_radius_tag}")
    if r_off_m is None:
        h2_missing.append(f"off_policy_pos@{primary_radius_tag}")
    if r_null_m is None:
        h2_missing.append(f"score_noise_null@{primary_radius_tag}")

    if h2_missing:
        h2_verdict = "UNRESOLVED"
    else:
        sep_r_off = (h2_ratio_m is not None) and (h2_ratio_m >= r_off_sep_ratio)
        sep_drho = bool(math_rel_ok and (h2_drho_diff is not None) and (h2_drho_diff >= delta_rho_sep_abs))
        exceeds_null = bool(h2_vs_null is not None and h2_vs_null >= 1.5)
        if (sep_r_off or sep_drho) and exceeds_null:
            h2_verdict = "ON_POLICY_DOMINANT"
        elif (sep_r_off or sep_drho) and (not exceeds_null):
            h2_verdict = "SCORE_NOISE_BOUNDED"
        elif (h2_ratio_m is not None) and (h2_ratio_m <= 1.0 / r_off_sep_ratio):
            h2_verdict = "OFF_POLICY_HIGHER_R_OFF"
        else:
            h2_verdict = "NO_ON_POLICY_SEPARATION"

    h2_block = {
        "verdict": h2_verdict,
        "missing_arms": h2_missing,
        "matched_radius": {
            "R_off_on_policy": r_on_m,
            "R_off_off_policy": r_off_m,
            "R_off_score_noise_null": r_null_m,
            "R_off_on_over_off": h2_ratio_m,
            "R_off_on_over_null": h2_vs_null,
            "delta_rho_on_minus_off": h2_drho_diff,
        },
        "fixed_budget": {
            "R_off_on_policy": r_on_b,
            "R_off_off_policy": r_off_b,
            "R_off_on_over_off": h2_ratio_b,
        },
    }

    # --- H3: Signed Advantage & Live Refresh (STRICT affirmative matched-radius checks!) ---
    r_sb_grpo = _get_ckpt_metric(samebuf_grpo, primary_radius_tag, "R_off_math")
    r_lv_grpo = _get_ckpt_metric(live_grpo, primary_radius_tag, "R_off_math")
    r_lv_rft = _get_ckpt_metric(live_rft, primary_radius_tag, "R_off_math")
    dr_sb_grpo = _get_ckpt_metric(samebuf_grpo, primary_radius_tag, "delta_rho_math")
    dr_lv_grpo = _get_ckpt_metric(live_grpo, primary_radius_tag, "delta_rho_math")

    adv_ratio = _safe_ratio(r_sb_grpo, r_on_m)
    refresh_grpo_ratio = _safe_ratio(r_lv_grpo, r_sb_grpo)
    refresh_rft_ratio = _safe_ratio(r_lv_rft, r_on_m)
    adv_drho_diff = (dr_sb_grpo - dr_on_m) if (dr_sb_grpo is not None and dr_on_m is not None) else None
    ref_drho_diff = (dr_lv_grpo - dr_sb_grpo) if (dr_lv_grpo is not None and dr_sb_grpo is not None) else None

    h3_missing: List[str] = []
    for arm_lbl, val in (
        ("on_policy_pos_reweighted", r_on_m),
        ("samebuf_grpo", r_sb_grpo),
        ("live_grpo", r_lv_grpo),
        ("live_rft", r_lv_rft),
    ):
        if val is None:
            h3_missing.append(f"{arm_lbl}@{primary_radius_tag}")

    adv_strong = bool(
        ((adv_ratio is not None) and (adv_ratio >= r_off_sep_ratio or adv_ratio <= 1.0 / r_off_sep_ratio))
        or (math_rel_ok and (adv_drho_diff is not None) and (abs(adv_drho_diff) >= delta_rho_sep_abs))
    )
    refresh_strong = bool(
        ((refresh_grpo_ratio is not None) and (refresh_grpo_ratio >= r_off_sep_ratio or refresh_grpo_ratio <= 1.0 / r_off_sep_ratio))
        or ((refresh_rft_ratio is not None) and (refresh_rft_ratio >= r_off_sep_ratio or refresh_rft_ratio <= 1.0 / r_off_sep_ratio))
        or (math_rel_ok and (ref_drho_diff is not None) and (abs(ref_drho_diff) >= delta_rho_sep_abs))
    )
    if adv_strong and refresh_strong:
        h3_verdict = "JOINT_ADVANTAGE_AND_REFRESH"
    elif adv_strong:
        h3_verdict = "SIGNED_ADVANTAGE_DOMINANT"
    elif refresh_strong:
        h3_verdict = "LIVE_REFRESH_DOMINANT"
    elif h3_missing:
        # NEVER claim NO_RL_OBJECTIVE_EFFECT when required RL/refresh comparator arms are missing!
        h3_verdict = "UNRESOLVED"
    else:
        h3_verdict = "NO_RL_OBJECTIVE_EFFECT"

    h3_block = {
        "verdict": h3_verdict,
        "missing_arms": h3_missing,
        "R_off_samebuf_grpo": r_sb_grpo,
        "R_off_live_grpo": r_lv_grpo,
        "R_off_live_rft": r_lv_rft,
        "advantage_R_off_ratio_samebuf_over_onpos": adv_ratio,
        "refresh_R_off_ratio_live_over_samebuf_grpo": refresh_grpo_ratio,
        "refresh_R_off_ratio_live_rft_over_onpos": refresh_rft_ratio,
        "advantage_delta_rho_diff": adv_drho_diff,
        "refresh_delta_rho_diff": ref_drho_diff,
    }

    # --- H4: Optimizer Preconditioning & Weight Decay (STRICT matched-radius ONLY — NEVER fixed_budget!) ---
    h4_eval_tag: Optional[str] = None
    # Prefer largest matched radius where ALL 4 H4 optimizers are present, else largest where >=3 are present
    for req_count in (4, 3, 2):
        for cand_tag in ("r50p00", "r15p00", primary_radius_tag):
            n_present = sum(
                1 for a_res in (adamw01_res, adamw00_res, sgd09_res, sgd00_res)
                if _get_ckpt_metric(a_res, cand_tag, "R_off_math") is not None
            )
            if n_present >= req_count:
                h4_eval_tag = cand_tag
                break
        if h4_eval_tag is not None:
            break

    r_aw01 = _get_ckpt_metric(adamw01_res, h4_eval_tag, "R_off_math") if h4_eval_tag else None
    r_aw00 = _get_ckpt_metric(adamw00_res, h4_eval_tag, "R_off_math") if h4_eval_tag else None
    r_sg09 = _get_ckpt_metric(sgd09_res, h4_eval_tag, "R_off_math") if h4_eval_tag else None
    r_sg00 = _get_ckpt_metric(sgd00_res, h4_eval_tag, "R_off_math") if h4_eval_tag else None

    dr_aw01 = _get_ckpt_metric(adamw01_res, h4_eval_tag, "delta_rho_math") if h4_eval_tag else None
    dr_aw00 = _get_ckpt_metric(adamw00_res, h4_eval_tag, "delta_rho_math") if h4_eval_tag else None
    dr_sg09 = _get_ckpt_metric(sgd09_res, h4_eval_tag, "delta_rho_math") if h4_eval_tag else None
    dr_sg00 = _get_ckpt_metric(sgd00_res, h4_eval_tag, "delta_rho_math") if h4_eval_tag else None

    h4_missing: List[str] = []
    chk_tag = h4_eval_tag or primary_radius_tag
    for arm_lbl, val in (
        ("opt_adamw_wd01/off_policy_pos", r_aw01),
        ("opt_adamw_wd00", r_aw00),
        ("opt_sgd_mom09", r_sg09),
        ("opt_sgd_mom00", r_sg00),
    ):
        if val is None:
            h4_missing.append(f"{arm_lbl}@{chk_tag}")

    wd_ratio = _safe_ratio(r_aw00, r_aw01)
    v2_ratio = _safe_ratio(r_sg09, r_aw00)
    m1_ratio = _safe_ratio(r_sg00, r_sg09)

    wd_drho = (dr_aw00 - dr_aw01) if (dr_aw00 is not None and dr_aw01 is not None) else None
    v2_drho = (dr_sg09 - dr_aw00) if (dr_sg09 is not None and dr_aw00 is not None) else None
    m1_drho = (dr_sg00 - dr_sg09) if (dr_sg00 is not None and dr_sg09 is not None) else None

    def _is_sep(ratio: Optional[float], d_rho: Optional[float]) -> bool:
        r_flag = (ratio is not None) and (ratio >= r_off_sep_ratio or ratio <= 1.0 / r_off_sep_ratio)
        d_flag = bool(math_rel_ok and (d_rho is not None) and (abs(d_rho) >= delta_rho_sep_abs))
        return r_flag or d_flag

    wd_sep = _is_sep(wd_ratio, wd_drho)
    v2_sep = _is_sep(v2_ratio, v2_drho)
    m1_sep = _is_sep(m1_ratio, m1_drho)
    n_h4_seps = int(wd_sep) + int(v2_sep) + int(m1_sep)

    if h4_eval_tag is None:
        h4_verdict = "UNRESOLVED"
    elif n_h4_seps >= 2:
        h4_verdict = "MIXED_INTERACTION"
    elif wd_sep:
        h4_verdict = "WEIGHT_DECAY_DOMINANT"
    elif v2_sep:
        h4_verdict = "SECOND_MOMENT_WHITENING_DOMINANT"
    elif m1_sep:
        h4_verdict = "FIRST_MOMENT_DOMINANT"
    elif h4_missing:
        # NEVER emit OPTIMIZER_INVARIANT when ANY of the 4 H4 optimizers failed to reach the matched radius!
        h4_verdict = "UNRESOLVED"
    else:
        h4_verdict = "OPTIMIZER_INVARIANT"

    h4_block = {
        "verdict": h4_verdict,
        "missing_arms": h4_missing,
        "eval_checkpoint": h4_eval_tag,
        "R_off_math": {
            "opt_adamw_wd01": r_aw01,
            "opt_adamw_wd00": r_aw00,
            "opt_sgd_mom09": r_sg09,
            "opt_sgd_mom00": r_sg00,
        },
        "delta_rho_math": {
            "opt_adamw_wd01": dr_aw01,
            "opt_adamw_wd00": dr_aw00,
            "opt_sgd_mom09": dr_sg09,
            "opt_sgd_mom00": dr_sg00,
        },
        "contrasts": {
            "weight_decay_R_off_wd00_over_wd01": wd_ratio,
            "second_moment_R_off_sgd09_over_adamw00": v2_ratio,
            "first_moment_R_off_sgd00_over_sgd09": m1_ratio,
            "weight_decay_delta_rho_diff": wd_drho,
            "second_moment_delta_rho_diff": v2_drho,
            "first_moment_delta_rho_diff": m1_drho,
        },
    }

    # --- Synthesize Overall Primary Mechanism ---
    active_causes: List[str] = []
    if h1_verdict in ("RADIUS_DRIVEN_DECAY", "RADIUS_DRIVEN_SIGN_FLIP", "RADIUS_DRIVEN_DECAY_AND_SIGN_FLIP"):
        active_causes.append("H1_RADIUS")
    if h2_verdict == "ON_POLICY_DOMINANT":
        active_causes.append("H2_ON_POLICY")
    if h3_verdict in ("SIGNED_ADVANTAGE_DOMINANT", "LIVE_REFRESH_DOMINANT", "JOINT_ADVANTAGE_AND_REFRESH"):
        active_causes.append("H3_ADVANTAGE_OR_REFRESH")
    if h4_verdict in ("WEIGHT_DECAY_DOMINANT", "SECOND_MOMENT_WHITENING_DOMINANT", "FIRST_MOMENT_DOMINANT", "MIXED_INTERACTION"):
        active_causes.append("H4_OPTIMIZER")

    n_unresolved = sum(1 for v in (h1_verdict, h2_verdict, h3_verdict, h4_verdict) if v == "UNRESOLVED")
    if len(active_causes) >= 2:
        overall = "MIXED_INTERACTION"
    elif len(active_causes) == 1:
        overall = active_causes[0]
    elif n_unresolved == 0:
        overall = "NO_EFFECT_IN_TESTED_AXES"
    else:
        overall = "UNRESOLVED"

    # BF16 shadow agreement diagnostic across all arms at primary checkpoint
    bf16_agreements: Dict[str, Any] = {}
    for arm_name, ares in arm_results.items():
        ckpt = ares.get("checkpoints", {}).get(primary_radius_tag) or ares.get("checkpoints", {}).get("fixed_budget")
        if not ckpt:
            continue
        r_f32 = _get_ckpt_metric(ares, ckpt["checkpoint_label"], "R_off_math", view="fp32_primary")
        r_b16 = _get_ckpt_metric(ares, ckpt["checkpoint_label"], "R_off_math", view="bf16_shadow")
        bf16_status = ckpt.get("bf16_shadow", {}).get("cast_meta", {}).get("bf16_target_status") or ckpt.get("bf16_shadow", {}).get("status")
        bf16_agreements[arm_name] = {
            "checkpoint": ckpt["checkpoint_label"],
            "fp32_R_off_math": r_f32,
            "bf16_R_off_math": r_b16,
            "bf16_over_fp32_R_off": _safe_ratio(r_b16, r_f32),
            "bf16_target_status": bf16_status,
        }

    return {
        "overall_primary_mechanism": overall,
        "active_causal_axes": active_causes,
        "gating": {
            "stage1c_passed": bool(stage1c_passed),
            "parity_gate_passed": bool(parity_gate_passed),
            "math_r_sb": math_r_sb,
            "math_rel_ok": bool(math_rel_ok),
            "wiki_r_sb": wiki_r_sb,
            "wiki_rel_ok": bool(wiki_rel_ok),
            "wiki_vetoes_primary": False,
        },
        "hypotheses": {
            "H1_step_size_and_radius": h1_block,
            "H2_on_policy_vs_off_policy": h2_block,
            "H3_signed_advantage_and_refresh": h3_block,
            "H4_optimizer_preconditioning_and_wd": h4_block,
        },
        "bf16_shadow_agreement": bf16_agreements,
    }


# ---------------------------------------------------------------------------
# 9. Controlled Arm Training Loop with Inline Eval, Exact Budget & True Resume
# ---------------------------------------------------------------------------

def compute_scheduled_lr(
    base_lr: float,
    step_idx: int,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
) -> float:
    """Frozen constant-step linear warmup -> constant LR schedule (IDENTICAL across all arms!)."""
    w = max(1, int(warmup_steps))
    if step_idx < w:
        return float(base_lr) * float(step_idx + 1) / float(w)
    return float(base_lr)


def _checkpoint_shard_path(arm_dir: Path, ckpt_label: str) -> Path:
    return arm_dir / f"ckpt_{ckpt_label}.json"


def _arm_summary_path(arm_dir: Path) -> Path:
    return arm_dir / "arm_summary.json"


def _resume_state_path(arm_dir: Path) -> Path:
    return arm_dir / "resume_state.pt"


def _load_valid_shard(path: Path, expected_fingerprint: str, force: bool) -> Optional[Dict[str, Any]]:
    if force or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("config_fingerprint") == expected_fingerprint:
            return data
    except Exception:
        return None
    return None


def _select_prompt_units_for_budget(
    prompt_units: Sequence[Tuple[str, List[RolloutSample]]],
    remaining_budget: int,
) -> Tuple[List[Tuple[str, List[RolloutSample]]], int, int, bool]:
    """Select intact prompt units up to the exact prompt-unit boundary whose cumulative response
    tokens reaches/crosses `remaining_budget`, NEVER truncating any response mid-sequence and
    NEVER splitting any prompt's rollout group!

    Returns `(selected_units, tokens_used, n_units_consumed, reached_or_crossed_budget)`.
    """
    rem = int(remaining_budget)
    if rem <= 0 or not prompt_units:
        return [], 0, 0, False
    selected: List[Tuple[str, List[RolloutSample]]] = []
    used = 0
    consumed = 0
    crossed = False
    for pid, grp in prompt_units:
        unit_tok = sum(s.n_response_tokens for s in grp)
        selected.append((pid, grp))
        used += unit_tok
        consumed += 1
        if used >= rem:
            crossed = True
            break
    return selected, used, consumed, crossed


def run_single_arm_controlled_train(
    arm_spec: ArmSpec,
    train_model: nn.Module,
    train_adapter: MLPAdapter,
    eval_model_fp32: nn.Module,
    eval_adapter: MLPAdapter,
    base_params_cpu: Mapping[str, torch.Tensor],
    arm_samples: Sequence[RolloutSample],
    corpora: Mapping[str, Sequence[cf.FrozenCorpusSequence]],
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]]],
    probe_layers: Sequence[int],
    arm_dir: Path,
    config_fingerprint: str,
    lr: float,
    target_radii: Sequence[float],
    token_budget: int,
    pad_token_id: int,
    train_device: torch.device,
    eval_device: torch.device,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 4,
    prompts_per_step: int = DEFAULT_PROMPTS_PER_STEP,
    fixed_budget_prompt_limit: Optional[int] = None,
    matched_prefix_prompt_count: Optional[int] = None,
    max_grad_norm: Optional[float] = DEFAULT_GRAD_CLIP_NORM,
    grpo_clip_eps: float = DEFAULT_GRPO_CLIP_EPS,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    refresh_interval: int = DEFAULT_REFRESH_INTERVAL,
    max_steps: int = DEFAULT_MAX_STEPS_PER_ARM,
    max_live_refreshes: int = DEFAULT_MAX_LIVE_REFRESHES,
    live_refresh_fn: Optional[Callable[[nn.Module, int], Tuple[List[RolloutSample], bool]]] = None,
    live_state_dict: Optional[Dict[str, Any]] = None,
    offload_states_to_cpu: bool = True,
    k_null: int = DEFAULT_K_NULL,
    n_boot: int = 2000,
    eval_batch_size: int = 4,
    base_h0_cache: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
    eval_corpora_primary: Optional[Sequence[str]] = None,
    eval_corpora_secondary: Optional[Sequence[str]] = None,
    v6_bridge_corpora: Optional[Mapping[str, Sequence[cf.FrozenCorpusSequence]]] = None,
    v6_bridge_h0_cache: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
    score_noise_token_scale: float = DEFAULT_SCORE_NOISE_TOKEN_SCALE,
    resume_state: bool = False,
    resume_save_every: int = 25,
    seed: int = 101,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one controlled arm end-to-end with:
      - Matched prompt-unit batching (`prompts_per_step` intact prompts per step, ZERO group splitting,
        ZERO mid-sequence truncation, exact prompt-aligned `fixed_budget`!).
      - Synchronized `live_grpo` / `live_rft` prompt-chunk slots (1 step per prompt-unit group).
      - Inline pure-FP32 checkpoint eval (0 GiB temp delta disk) + true CPU `fp32` grad accum.
      - Consistent atomic resume pairing (`saved_at_step` in checkpoint JSONs paired with
        `resume_state.pt["step"]`, immediately freeing `st_blob` via `del st_blob; gc.collect()`!).
    """
    arm_dir.mkdir(parents=True, exist_ok=True)
    # Clean up any leftover orphan temp files from prior interrupted versions
    for orphan in arm_dir.glob(".tmp_delta_*.pt*"):
        try:
            orphan.unlink(missing_ok=True)
        except OSError:
            pass

    summary_file = _arm_summary_path(arm_dir)
    cached_summary = _load_valid_shard(summary_file, expected_fingerprint=config_fingerprint, force=force)
    if cached_summary is not None:
        _log(f"Resumed cached arm summary for {arm_spec.name} from {summary_file}")
        return cached_summary

    assert_zero_active_dropout(train_model)
    sorted_targets = sorted(float(r) for r in target_radii)
    primary_radius_tag = _format_radius_tag(sorted_targets[0]) if sorted_targets else "fixed_budget"

    train_dtype = next(train_model.parameters()).dtype
    mlp_map = _map_mlp_param_names(train_model, train_adapter)

    # Restore initial weights via FP32MasterOptimizer
    for p in train_model.parameters():
        p.requires_grad_(True)
        p.grad = None
    opt = FP32MasterOptimizer(
        model=train_model,
        adapter=train_adapter,
        optimizer_kind=arm_spec.optimizer_kind,
        beta1=arm_spec.beta1,
        beta2=arm_spec.beta2,
        eps=arm_spec.eps,
        weight_decay=arm_spec.weight_decay,
        momentum=arm_spec.momentum,
        exclude_1d_from_wd=True,
        offload_states_to_cpu=offload_states_to_cpu,
        base_master_params=base_params_cpu,
        track_h4=True,
    )

    math_corp_key = "math_anchor_gen" if "math_anchor_gen" in fisher_by_corpus else next(iter(fisher_by_corpus.keys()))
    primary_f_map = fisher_by_corpus[math_corp_key]["F_exact_tok"]["full"]

    mbs = max(1, int(micro_batch_size))
    pps = max(1, int(prompts_per_step))

    active_samples: List[RolloutSample] = list(arm_samples)
    active_prompt_units: List[Tuple[str, List[RolloutSample]]] = group_contiguous_samples_by_prompt(active_samples)
    prompt_cursor = 0
    live_chunk_slots: List[List[str]] = []
    live_slot_cursor = 0
    step_trajectory: List[Dict[str, Any]] = []
    tokens_consumed = 0
    tokens_seen_including_skipped = 0
    prompts_consumed = 0
    consumed_prompt_ids: List[str] = []
    fixed_budget_prompt_ids: List[str] = []
    step_prompt_ids: List[List[str]] = []
    refresh_count = 0
    step_idx = 0
    n_zero_adv_skipped_steps = 0
    n_empty_live_slots_skipped = 0
    diverged_at_step: Optional[int] = None
    init_loss_ref: Optional[float] = None
    eval_counter = 0

    # --- Consistent Atomic Resume State Restore (`--resume-state`) ---
    # Load `resume_state.pt` FIRST (and immediately `del st_blob; gc.collect()`!) so any
    # checkpoint JSON written at `saved_at_step > resume_state["step"]` is cleanly ignored/overwritten!
    r_state_file = _resume_state_path(arm_dir)
    restored_from_resume = False
    resume_step_cap: Optional[int] = None
    resume_prompts_cap: Optional[int] = None
    st_fixed_budget_captured = False
    st_remaining_targets: Optional[List[float]] = None

    if resume_state and (not force) and r_state_file.exists():
        st_blob: Optional[Dict[str, Any]] = None
        try:
            st_blob = torch.load(r_state_file, map_location="cpu", weights_only=False)
            if isinstance(st_blob, dict) and st_blob.get("config_fingerprint") == config_fingerprint:
                opt.load_state_dict_cpu(st_blob["opt_state"])
                step_idx = int(st_blob.get("step", st_blob.get("step_idx", 0)))
                resume_step_cap = int(step_idx)
                restored_from_resume = True
                if "prompt_cursor" in st_blob:
                    prompt_cursor = int(st_blob["prompt_cursor"])
                elif "sample_cursor" in st_blob:
                    # Backwards-compatible mapping from sample_cursor -> prompt_cursor
                    sc = int(st_blob["sample_cursor"])
                    acc_s = 0
                    pc = 0
                    for _, grp in active_prompt_units:
                        if acc_s >= sc:
                            break
                        acc_s += len(grp)
                        pc += 1
                    prompt_cursor = pc
                tokens_consumed = int(st_blob.get("tokens_consumed", 0))
                tokens_seen_including_skipped = int(st_blob.get("tokens_seen_including_skipped", tokens_consumed))
                prompts_consumed = int(st_blob.get("prompts_consumed", prompt_cursor))
                resume_prompts_cap = int(prompts_consumed)
                consumed_prompt_ids = list(st_blob.get("consumed_prompt_ids", []))
                fixed_budget_prompt_ids = list(st_blob.get("fixed_budget_prompt_ids", []))
                step_prompt_ids = [list(x) for x in st_blob.get("step_prompt_ids", [])]
                refresh_count = int(st_blob.get("refresh_count", 0))
                n_zero_adv_skipped_steps = int(st_blob.get("n_zero_adv_skipped_steps", 0))
                n_empty_live_slots_skipped = int(st_blob.get("n_empty_live_slots_skipped", 0))
                st_fixed_budget_captured = bool(st_blob.get("fixed_budget_captured", False))
                st_remaining_targets = list(st_blob.get("remaining_targets", sorted_targets))
                step_trajectory = list(st_blob.get("step_trajectory", []))
                init_loss_ref = st_blob.get("init_loss_ref")
                live_chunk_slots = [list(sl) for sl in st_blob.get("live_chunk_slots", [])]
                live_slot_cursor = int(st_blob.get("live_slot_cursor", 0))
                if live_state_dict is not None and st_blob.get("live_state_dict") is not None:
                    live_state_dict.update(st_blob["live_state_dict"])
                if st_blob.get("active_samples") is not None and arm_spec.live_refresh:
                    active_samples = [
                        RolloutSample(
                            problem_id=d["problem_id"],
                            prompt_ids=tuple(d["prompt_ids"]),
                            response_ids=tuple(d["response_ids"]),
                            reward=float(d["reward"]),
                            weight=float(d["weight"]),
                            advantage=float(d["advantage"]),
                            old_log_probs=tuple(d["old_log_probs"]) if d.get("old_log_probs") is not None else None,
                            rollout_idx=int(d["rollout_idx"]),
                        )
                        for d in st_blob["active_samples"]
                    ]
                    active_prompt_units = group_contiguous_samples_by_prompt(active_samples)
                _log(f"Restored mid-arm resume_state for {arm_spec.name} at step {step_idx} (tokens={tokens_consumed})")
        except Exception as exc:
            _log(f"WARNING: Could not restore {r_state_file} ({exc}); starting fresh.")
        finally:
            # Immediately free 97.7 GiB resume blob before any training/eval allocations!
            del st_blob
            gc.collect()

    # Discover already-evaluated valid checkpoint shards on disk, strictly rejecting any shard
    # with `(saved_at_step, saved_at_prompts_consumed)` ahead of `(resume_step_cap, resume_prompts_cap)`
    # (catches both normal and zero-advantage GRPO cursor drift after an interrupted write!).
    def _ckpt_consistent_with_resume(
        shard: Dict[str, Any],
        cap_step: Optional[int],
        cap_prompts: Optional[int] = None,
    ) -> bool:
        if cap_step is None and cap_prompts is None:
            return True
        saved_step = shard.get("saved_at_step")
        if saved_step is None:
            return False
        if cap_step is not None and int(saved_step) > int(cap_step):
            return False
        if cap_prompts is not None:
            saved_prompts = shard.get("saved_at_prompts_consumed")
            if saved_prompts is None:
                return False
            if int(saved_prompts) > int(cap_prompts):
                return False
        return True

    raw_ckpts_on_disk: Dict[str, Dict[str, Any]] = {}
    for r_tgt in sorted_targets:
        tag = _format_radius_tag(r_tgt)
        c_cached = _load_valid_shard(_checkpoint_shard_path(arm_dir, tag), expected_fingerprint=config_fingerprint, force=force)
        if c_cached is not None:
            raw_ckpts_on_disk[tag] = c_cached
    raw_fb_on_disk = _load_valid_shard(_checkpoint_shard_path(arm_dir, "fixed_budget"), expected_fingerprint=config_fingerprint, force=force)
    if raw_fb_on_disk is not None:
        raw_ckpts_on_disk["fixed_budget"] = raw_fb_on_disk

    all_required_tags = [_format_radius_tag(r) for r in sorted_targets] + ["fixed_budget"]
    all_raw_complete = all(t in raw_ckpts_on_disk for t in all_required_tags)

    # If `resume_state=True`, NO `resume_state.pt` exists, and NOT all checkpoints are complete,
    # an interruption happened before the first `resume_state.pt` write -> cap at (step=0, prompts=0) so
    # step-0 optimizer state is NEVER mixed with a partial checkpoint written at step > 0 or cursor > 0!
    if resume_state and (not restored_from_resume) and (not all_raw_complete):
        resume_step_cap = 0
        resume_prompts_cap = 0

    checkpoints_out: Dict[str, Any] = {}
    remaining_targets: List[float] = []
    for r_tgt in sorted_targets:
        tag = _format_radius_tag(r_tgt)
        c_cached = raw_ckpts_on_disk.get(tag)
        if c_cached is not None and _ckpt_consistent_with_resume(c_cached, resume_step_cap, resume_prompts_cap):
            checkpoints_out[tag] = c_cached
        else:
            if c_cached is not None and (resume_step_cap is not None or resume_prompts_cap is not None):
                _log(
                    f"Ignoring inconsistent checkpoint {tag} (saved_at_step={c_cached.get('saved_at_step')}, "
                    f"saved_at_prompts={c_cached.get('saved_at_prompts_consumed')} > resume ({resume_step_cap}, {resume_prompts_cap})); "
                    f"will recompute & overwrite cleanly."
                )
            remaining_targets.append(r_tgt)

    fb_cached = raw_ckpts_on_disk.get("fixed_budget")
    if fb_cached is not None and _ckpt_consistent_with_resume(fb_cached, resume_step_cap, resume_prompts_cap):
        checkpoints_out["fixed_budget"] = fb_cached
        fixed_budget_captured = True
    else:
        if fb_cached is not None and (resume_step_cap is not None or resume_prompts_cap is not None):
            _log(
                f"Ignoring inconsistent checkpoint fixed_budget (saved_at_step={fb_cached.get('saved_at_step')}, "
                f"saved_at_prompts={fb_cached.get('saved_at_prompts_consumed')} > resume ({resume_step_cap}, {resume_prompts_cap})); "
                f"will recompute & overwrite cleanly."
            )
        fixed_budget_captured = False

    if restored_from_resume and st_remaining_targets is not None:
        # Ensure any target already validly captured in `checkpoints_out` is excluded,
        # while any target missing from `checkpoints_out` stays in `remaining_targets`!
        remaining_targets = [r for r in sorted_targets if _format_radius_tag(r) not in checkpoints_out]
        if not st_fixed_budget_captured and "fixed_budget" not in checkpoints_out:
            fixed_budget_captured = False

    def _save_resume_checkpoint() -> None:
        if not resume_state:
            return
        tmp_rs = r_state_file.with_suffix(".pt.tmp")
        payload = {
            "config_fingerprint": config_fingerprint,
            "step": int(step_idx),
            "step_idx": int(step_idx),
            "prompt_cursor": int(prompt_cursor),
            "sample_cursor": int(sum(len(grp) for _, grp in active_prompt_units[:prompt_cursor])),
            "tokens_consumed": int(tokens_consumed),
            "tokens_seen_including_skipped": int(tokens_seen_including_skipped),
            "prompts_consumed": int(prompts_consumed),
            "consumed_prompt_ids": list(consumed_prompt_ids),
            "fixed_budget_prompt_ids": list(fixed_budget_prompt_ids),
            "step_prompt_ids": [list(x) for x in step_prompt_ids],
            "refresh_count": int(refresh_count),
            "n_zero_adv_skipped_steps": int(n_zero_adv_skipped_steps),
            "n_empty_live_slots_skipped": int(n_empty_live_slots_skipped),
            "fixed_budget_captured": bool(fixed_budget_captured),
            "remaining_targets": list(remaining_targets),
            "step_trajectory": step_trajectory,
            "init_loss_ref": init_loss_ref,
            "live_chunk_slots": [list(sl) for sl in live_chunk_slots],
            "live_slot_cursor": int(live_slot_cursor),
            "live_state_dict": dict(live_state_dict) if live_state_dict is not None else None,
            "active_samples": [asdict(s) for s in active_samples] if arm_spec.live_refresh else None,
            "opt_state": opt.state_dict_cpu(),
        }
        torch.save(payload, tmp_rs)
        os.replace(tmp_rs, r_state_file)

    def _eval_and_save_ckpt_inline(
        ckpt_label: str,
        delta_fp32: Dict[Tuple[int, str], torch.Tensor],
        tgt_r: Optional[float],
        h4_diag: Dict[str, Any],
        step_meta_dict: Dict[str, Any],
        resume_training_after: bool,
        saved_at_step: int,
    ) -> None:
        nonlocal eval_counter
        if ckpt_label in checkpoints_out:
            return
        c_path = _checkpoint_shard_path(arm_dir, ckpt_label)

        eval_counter += 1
        is_primary_ckpt = ckpt_label in (primary_radius_tag, "fixed_budget")
        corp_names = eval_corpora_primary if is_primary_ckpt else (eval_corpora_secondary or eval_corpora_primary)
        bridge_c = v6_bridge_corpora if is_primary_ckpt else None
        bridge_h0 = v6_bridge_h0_cache if is_primary_ckpt else None

        # Switch eval model to exact pure-FP32 Base weights
        if hasattr(eval_model_fp32, "gradient_checkpointing_disable"):
            eval_model_fp32.gradient_checkpointing_disable()
        eval_model_fp32.to(device=eval_device, dtype=torch.float32)
        eval_model_fp32.eval()
        with torch.no_grad():
            for n, p in eval_model_fp32.named_parameters():
                p.copy_(get_base_param_fp32(base_params_cpu, n, device=eval_device))
                p.requires_grad_(False)
                p.grad = None
        _empty_cuda_cache(eval_device)

        ckpt_res = evaluate_checkpoint_geometry(
            base_model_fp32=eval_model_fp32,
            adapter=eval_adapter,
            corpora=corpora,
            base_params_cpu=base_params_cpu,
            mlp_name_to_key=mlp_map,
            delta_mlp_fp32=delta_fp32,
            fisher_by_corpus=fisher_by_corpus,
            probe_layers=probe_layers,
            device=eval_device,
            pad_token_id=pad_token_id,
            checkpoint_label=ckpt_label,
            target_radius=tgt_r,
            h4_diagnostics=h4_diag,
            step_meta=step_meta_dict,
            eval_corpora_names=corp_names,
            base_h0_cache=base_h0_cache,
            v6_bridge_corpora=bridge_c,
            v6_bridge_h0_cache=bridge_h0,
            max_batch_size=eval_batch_size,
            k_null=k_null,
            n_boot=n_boot,
            seed=seed + 31 * eval_counter,
        )
        ckpt_res["config_fingerprint"] = config_fingerprint
        ckpt_res["saved_at_step"] = int(saved_at_step)
        ckpt_res["saved_at_prompts_consumed"] = int(prompts_consumed)
        ckpt_res["saved_at_tokens_seen"] = int(tokens_seen_including_skipped)
        atomic_write_json(c_path, cf.sanitize_json(ckpt_res))
        checkpoints_out[ckpt_label] = ckpt_res
        _empty_cuda_cache(eval_device)

        # If continuing training on the SAME model instance, restore master weights + train mode + grad ckpt!
        if resume_training_after and (eval_model_fp32 is train_model):
            train_model.to(device=train_device, dtype=train_dtype)
            opt.sync_master_to_model()
            for p in train_model.parameters():
                p.requires_grad_(True)
                p.grad = None
            if hasattr(train_model, "gradient_checkpointing_enable") and train_device.type == "cuda":
                train_model.gradient_checkpointing_enable()
            train_model.train()

    # If ALL target checkpoints AND fixed_budget were already cached on disk (and consistent!), skip training!
    all_already_done = fixed_budget_captured and (not remaining_targets)
    if not all_already_done:
        # Use model.train() with use_cache=False (asserted 0 dropout!) so HF gradient checkpointing is ACTIVE!
        train_model.train()
        while step_idx < int(max_steps):
            if fixed_budget_captured and (not remaining_targets):
                break

            step_units: List[Tuple[str, List[RolloutSample]]] = []
            hit_exact_budget_this_step = False

            if arm_spec.live_refresh and live_refresh_fn is not None:
                # Synchronized live prompt-chunk schedule: each refresh generates rollouts on the EXACT
                # same next `R = prompts_per_step * refresh_interval` prompts for BOTH `live_grpo` & `live_rft`,
                # taking 1 step per `prompts_per_step` prompt-unit slot!
                if live_slot_cursor >= len(live_chunk_slots):
                    if refresh_count >= int(max_live_refreshes):
                        break
                    refreshed_ok = False
                    while refresh_count < int(max_live_refreshes):
                        if live_state_dict is not None:
                            live_state_dict.pop("last_chunk_prompt_ids", None)
                        new_batch, pool_has_more = live_refresh_fn(train_model, refresh_count)
                        refresh_count += 1
                        chunk_pids = (
                            list(live_state_dict.get("last_chunk_prompt_ids") or [])
                            if live_state_dict is not None
                            else []
                        )
                        if chunk_pids:
                            active_samples = list(new_batch)
                            active_prompt_units = group_contiguous_samples_by_prompt(active_samples)
                            live_chunk_slots = [chunk_pids[i : i + pps] for i in range(0, len(chunk_pids), pps)]
                            live_slot_cursor = 0
                            refreshed_ok = True
                            break
                        if new_batch:
                            active_samples = list(new_batch)
                            active_prompt_units = group_contiguous_samples_by_prompt(active_samples)
                            ordered_pids = [pid for pid, _ in active_prompt_units]
                            live_chunk_slots = [ordered_pids[i : i + pps] for i in range(0, len(ordered_pids), pps)]
                            live_slot_cursor = 0
                            refreshed_ok = True
                            break
                        if not pool_has_more:
                            break
                    if not refreshed_ok:
                        break
                    train_model.train()

                if live_slot_cursor >= len(live_chunk_slots):
                    break

                slot_pids = list(live_chunk_slots[live_slot_cursor])
                live_slot_cursor += 1
                units_by_pid: Dict[str, List[RolloutSample]] = {pid: grp for pid, grp in active_prompt_units}
                raw_slot_units = [(pid, units_by_pid[pid]) for pid in slot_pids if pid in units_by_pid and units_by_pid[pid]]

                if not raw_slot_units:
                    # Empty `live_rft` slot (0 correct rollouts in this prompt-unit group):
                    # skip optimizer step cleanly while staying locked to `live_grpo`'s prompt-chunk schedule!
                    n_empty_live_slots_skipped += 1
                    consumed_prompt_ids.extend(slot_pids)
                    prompts_consumed += len(slot_pids)
                    continue

                if not fixed_budget_captured:
                    rem_budget = int(token_budget) - tokens_consumed
                    sel_units, _, n_used, crossed = _select_prompt_units_for_budget(raw_slot_units, remaining_budget=rem_budget)
                    step_units = sel_units
                    hit_exact_budget_this_step = crossed
                    # If budget hit mid-slot, retain remaining intact units in a follow-up slot for radius continuation
                    if n_used < len(raw_slot_units):
                        leftover_pids = [pid for pid, _ in raw_slot_units[n_used:]]
                        live_chunk_slots.insert(live_slot_cursor, leftover_pids)
                else:
                    step_units = raw_slot_units
            else:
                # Static arms: matched prompt-unit batching (`prompts_per_step` intact prompts per step)!
                # Before `fixed_budget`, NEVER exceed `matched_prefix_prompt_count` or `fixed_budget_prompt_limit`!
                if not fixed_budget_captured:
                    avail_end = len(active_prompt_units)
                    if matched_prefix_prompt_count is not None:
                        avail_end = min(avail_end, int(matched_prefix_prompt_count))
                    if fixed_budget_prompt_limit is not None:
                        avail_end = min(avail_end, int(fixed_budget_prompt_limit))

                    if prompt_cursor >= avail_end:
                        if step_idx > 0:
                            delta_now = opt.get_current_mlp_delta_fp32()
                            h4_now = opt.get_h4_decomposition_stats(probe_layers=probe_layers, fisher_neuron_map=primary_f_map)
                            fixed_budget_captured = True
                            fixed_budget_prompt_ids = list(consumed_prompt_ids)
                            need_more = bool(remaining_targets) and (prompt_cursor < len(active_prompt_units))
                            _eval_and_save_ckpt_inline(
                                ckpt_label="fixed_budget",
                                delta_fp32=delta_now,
                                tgt_r=None,
                                h4_diag=h4_now,
                                step_meta_dict={
                                    **(step_trajectory[-1] if step_trajectory else {"step": step_idx}),
                                    "fixed_budget_tokens": int(token_budget),
                                    "realized_tokens": int(tokens_consumed),
                                    "realized_prompts": int(prompts_consumed),
                                    "fixed_budget_prompt_count": int(len(fixed_budget_prompt_ids)),
                                },
                                resume_training_after=need_more,
                                saved_at_step=step_idx,
                            )
                            del delta_now
                            _save_resume_checkpoint()
                            if not need_more:
                                break
                            continue
                        break

                    raw_units = active_prompt_units[prompt_cursor : min(prompt_cursor + pps, avail_end)]
                    if fixed_budget_prompt_limit is not None:
                        step_units = raw_units
                        prompt_cursor += len(raw_units)
                        hit_exact_budget_this_step = (prompt_cursor >= avail_end)
                    else:
                        rem_budget = int(token_budget) - tokens_consumed
                        sel_units, _, n_used, crossed = _select_prompt_units_for_budget(raw_units, remaining_budget=rem_budget)
                        step_units = sel_units
                        prompt_cursor += n_used
                        hit_exact_budget_this_step = crossed or (prompt_cursor >= avail_end and matched_prefix_prompt_count is not None)
                else:
                    if prompt_cursor >= len(active_prompt_units):
                        break
                    step_units = active_prompt_units[prompt_cursor : prompt_cursor + pps]
                    prompt_cursor += len(step_units)

            if not step_units:
                break

            step_pids = [pid for pid, _ in step_units]
            step_samples: List[RolloutSample] = [s for _, grp in step_units for s in grp]

            # Precompute EXACT combined-step denominator BEFORE micro-batch backwards!
            step_denom = compute_step_loss_denominator(
                step_samples,
                objective=arm_spec.objective,
                score_noise_token_scale=score_noise_token_scale,
            )

            opt.zero_grad()
            n_micro = int(math.ceil(len(step_samples) / float(mbs)))
            step_loss_val = 0.0
            step_nll_sum = 0.0
            step_resp_tokens = 0
            step_active_clipped = 0
            step_nz_adv_tok = 0
            step_has_grad = False

            for mb_i in range(n_micro):
                mb = step_samples[mb_i * mbs : (mb_i + 1) * mbs]
                if not mb:
                    continue
                loss_mb, st_mb = compute_batch_loss_fp32(
                    model=train_model,
                    batch_samples=mb,
                    objective=arm_spec.objective,
                    pad_token_id=pad_token_id,
                    device=train_device,
                    grpo_clip_eps=grpo_clip_eps,
                    denom_override=step_denom,
                    score_noise_token_scale=score_noise_token_scale,
                )
                if loss_mb.requires_grad:
                    # NO `/ n_micro`! `denom_override=step_denom` already applies exact combined-step scaling!
                    loss_mb.backward()
                    if opt.accumulate_microbatch_grads_fp32():
                        step_has_grad = True
                step_loss_val += float(st_mb["loss"])
                step_nll_sum += float(st_mb["mean_nll"]) * float(st_mb["n_response_tokens"])
                step_resp_tokens += int(st_mb["n_response_tokens"])
                step_active_clipped += int(st_mb["n_active_clipped"])
                step_nz_adv_tok += int(st_mb["n_nonzero_adv_tok"])

            tokens_seen_including_skipped += step_resp_tokens

            # Zero-advantage GRPO step: SKIP optimizer step completely (NO step_count bump, NO WD, NO m/v mutation!)
            if arm_spec.objective == "grpo_clip" and (not step_has_grad):
                opt.zero_grad()
                n_zero_adv_skipped_steps += 1
                tokens_consumed += step_resp_tokens
                prompts_consumed += len(step_pids)
                consumed_prompt_ids.extend(step_pids)
                step_prompt_ids.append(step_pids)
                if (not fixed_budget_captured) and (
                    hit_exact_budget_this_step
                    or (fixed_budget_prompt_limit is None and tokens_consumed >= int(token_budget))
                ):
                    delta_now = opt.get_current_mlp_delta_fp32()
                    h4_now = opt.get_h4_decomposition_stats(probe_layers=probe_layers, fisher_neuron_map=primary_f_map)
                    fixed_budget_captured = True
                    fixed_budget_prompt_ids = list(consumed_prompt_ids)
                    need_more = bool(remaining_targets)
                    _eval_and_save_ckpt_inline(
                        ckpt_label="fixed_budget",
                        delta_fp32=delta_now,
                        tgt_r=None,
                        h4_diag=h4_now,
                        step_meta_dict={
                            **(step_trajectory[-1] if step_trajectory else {"step": step_idx}),
                            "fixed_budget_tokens": int(token_budget),
                            "realized_tokens": int(tokens_consumed),
                            "realized_prompts": int(prompts_consumed),
                            "fixed_budget_prompt_count": int(len(fixed_budget_prompt_ids)),
                            "tokens_consumed": int(tokens_consumed),
                            "n_zero_adv_skipped_steps": int(n_zero_adv_skipped_steps),
                        },
                        resume_training_after=need_more,
                        saved_at_step=step_idx,
                    )
                    del delta_now
                    _save_resume_checkpoint()
                continue

            # Loss divergence guard (prevents silent NaN / exploded SGD garbage!)
            step_mean_nll = float(step_nll_sum / max(step_resp_tokens, 1))
            if not math.isfinite(step_loss_val) or not math.isfinite(step_mean_nll):
                diverged_at_step = int(step_idx + 1)
                _log(f"WARNING: Non-finite loss on {arm_spec.name} at step {diverged_at_step}; stopping arm cleanly.")
                opt.zero_grad()
                break
            if init_loss_ref is None and arm_spec.objective != "grpo_clip":
                init_loss_ref = max(step_mean_nll, 1.0)
            elif (
                init_loss_ref is not None
                and arm_spec.objective != "grpo_clip"
                and step_idx >= 5
                and step_mean_nll > 10.0 * init_loss_ref
            ):
                diverged_at_step = int(step_idx + 1)
                _log(
                    f"WARNING: Loss diverged on {arm_spec.name} at step {diverged_at_step} "
                    f"(mean_nll={step_mean_nll:.3f} > 10x init {init_loss_ref:.3f}); stopping arm cleanly."
                )
                opt.zero_grad()
                break

            step_lr = compute_scheduled_lr(lr, step_idx=step_idx, warmup_steps=warmup_steps)
            step_info, crossed_deltas = opt.clip_and_step(
                lr=step_lr,
                max_grad_norm=max_grad_norm,
                capture_radius_targets=remaining_targets,
                probe_layers=probe_layers,
                fisher_neuron_map=primary_f_map,
            )
            tokens_consumed += step_resp_tokens
            prompts_consumed += len(step_pids)
            consumed_prompt_ids.extend(step_pids)
            step_prompt_ids.append(step_pids)
            step_idx += 1

            traj_row = {
                **step_info,
                "loss": float(step_loss_val),
                "mean_nll": float(step_mean_nll),
                "step_response_tokens": int(step_resp_tokens),
                "cum_response_tokens": int(tokens_consumed),
                "step_prompts": int(len(step_pids)),
                "cum_prompts": int(prompts_consumed),
                "grpo_clip_frac": float(step_active_clipped / max(step_nz_adv_tok, 1)) if arm_spec.objective == "grpo_clip" else 0.0,
                "grpo_nonzero_adv_tok_frac": float(step_nz_adv_tok / max(step_resp_tokens, 1)) if arm_spec.objective == "grpo_clip" else 1.0,
                "refresh_count": int(refresh_count),
                "n_zero_adv_skipped_steps": int(n_zero_adv_skipped_steps),
                "n_empty_live_slots_skipped": int(n_empty_live_slots_skipped),
            }
            step_trajectory.append(traj_row)

            # Evaluate & atomically save any crossed target-radius checkpoints INLINE (0 GiB temp disk!)
            will_capture_fb_now = (not fixed_budget_captured) and (
                hit_exact_budget_this_step
                or (fixed_budget_prompt_limit is None and tokens_consumed >= int(token_budget))
            )
            crossed_sorted = sorted(crossed_deltas.keys())
            for ci, r_tgt in enumerate(crossed_sorted):
                interp_delta, interp_meta, h4_interp = crossed_deltas[r_tgt]
                tag = _format_radius_tag(r_tgt)
                if r_tgt in remaining_targets:
                    remaining_targets.remove(r_tgt)
                more_after = bool(remaining_targets) or (not fixed_budget_captured and not will_capture_fb_now) or (ci < len(crossed_sorted) - 1) or will_capture_fb_now
                _eval_and_save_ckpt_inline(
                    ckpt_label=tag,
                    delta_fp32=interp_delta,
                    tgt_r=r_tgt,
                    h4_diag=h4_interp,
                    step_meta_dict={**traj_row, "interpolation": interp_meta},
                    resume_training_after=more_after and (ci == len(crossed_sorted) - 1) and (not will_capture_fb_now),
                    saved_at_step=step_idx,
                )
                del interp_delta
            crossed_deltas.clear()

            # Capture fixed-token-budget checkpoint cleanly (paired atomically with `resume_state.pt`!)
            if will_capture_fb_now:
                delta_now = opt.get_current_mlp_delta_fp32()
                h4_now = opt.get_h4_decomposition_stats(probe_layers=probe_layers, fisher_neuron_map=primary_f_map)
                fixed_budget_captured = True
                fixed_budget_prompt_ids = list(consumed_prompt_ids)
                need_more = bool(remaining_targets) and (step_idx < int(max_steps))
                _eval_and_save_ckpt_inline(
                    ckpt_label="fixed_budget",
                    delta_fp32=delta_now,
                    tgt_r=None,
                    h4_diag=h4_now,
                    step_meta_dict={
                        **traj_row,
                        "fixed_budget_tokens": int(token_budget),
                        "realized_tokens": int(tokens_consumed),
                        "realized_prompts": int(prompts_consumed),
                        "fixed_budget_prompt_count": int(len(fixed_budget_prompt_ids)),
                    },
                    resume_training_after=need_more,
                    saved_at_step=step_idx,
                )
                del delta_now
                _save_resume_checkpoint()
                if not remaining_targets:
                    break
            elif crossed_sorted:
                _save_resume_checkpoint()
            elif resume_state and (step_idx % max(1, int(resume_save_every)) == 0):
                _save_resume_checkpoint()

    # If stream ended before reaching `token_budget`, capture final state as `fixed_budget` cleanly!
    if (not fixed_budget_captured) and (step_idx > 0):
        delta_final = opt.get_current_mlp_delta_fp32()
        h4_final = opt.get_h4_decomposition_stats(probe_layers=probe_layers, fisher_neuron_map=primary_f_map)
        fixed_budget_prompt_ids = list(consumed_prompt_ids)
        _eval_and_save_ckpt_inline(
            ckpt_label="fixed_budget",
            delta_fp32=delta_final,
            tgt_r=None,
            h4_diag=h4_final,
            step_meta_dict={
                **(step_trajectory[-1] if step_trajectory else {"step": step_idx}),
                "fixed_budget_tokens": int(token_budget),
                "realized_tokens": int(tokens_consumed),
                "realized_prompts": int(prompts_consumed),
                "fixed_budget_prompt_count": int(len(fixed_budget_prompt_ids)),
                "stream_exhausted_before_budget": bool(tokens_consumed < int(token_budget)),
            },
            resume_training_after=False,
            saved_at_step=step_idx,
        )
        del delta_final

    final_h4 = opt.get_h4_decomposition_stats(probe_layers=probe_layers, fisher_neuron_map=primary_f_map)
    final_mlp_frob = float(opt.compute_current_mlp_frob_fp64())

    opt.zero_grad()
    del opt
    gc.collect()
    _empty_cuda_cache(train_device)

    # Clean up resume_state once arm completes cleanly
    if r_state_file.exists():
        try:
            r_state_file.unlink(missing_ok=True)
        except OSError:
            pass

    arm_summary: Dict[str, Any] = {
        "arm": arm_spec.name,
        "arm_spec": asdict(arm_spec),
        "config_fingerprint": config_fingerprint,
        "seed": int(seed),
        "lr": float(lr),
        "max_grad_norm": float(max_grad_norm) if max_grad_norm is not None else None,
        "prompts_per_step": int(pps),
        "token_budget_requested": int(token_budget),
        "fixed_budget_prompt_limit": int(fixed_budget_prompt_limit) if fixed_budget_prompt_limit is not None else None,
        "realized_tokens": int(tokens_consumed),
        "tokens_consumed": int(tokens_consumed),
        "tokens_seen_including_skipped": int(tokens_seen_including_skipped),
        "prompts_consumed": int(prompts_consumed),
        "fixed_budget_prompt_count": int(len(fixed_budget_prompt_ids)),
        "fixed_budget_prompt_ids": list(fixed_budget_prompt_ids),
        "step_prompt_ids": [list(x) for x in step_prompt_ids],
        "n_steps_completed": int(step_idx),
        "n_zero_adv_skipped_steps": int(n_zero_adv_skipped_steps),
        "n_empty_live_slots_skipped": int(n_empty_live_slots_skipped),
        "diverged_at_step": diverged_at_step,
        "refresh_count": int(refresh_count),
        "target_radii_requested": sorted_targets,
        "target_radii_captured": [r for r in sorted_targets if _format_radius_tag(r) in checkpoints_out],
        "target_radii_unreached": list(remaining_targets),
        "final_mlp_frob": final_mlp_frob,
        "final_h4_diagnostics": final_h4,
        "step_trajectory": step_trajectory,
        "checkpoints": checkpoints_out,
    }
    atomic_write_json(summary_file, cf.sanitize_json(arm_summary))
    return arm_summary


# ---------------------------------------------------------------------------
# 10. Top-Level Smoke & Full Orchestrator + CLI
# ---------------------------------------------------------------------------

def _resolve_arm_list(arms_arg: str, mode: Literal["pilot", "confirm"]) -> List[str]:
    raw = str(arms_arg).strip().lower()
    if raw in ("", "default"):
        return list(PILOT_DEFAULT_ARMS if mode == "pilot" else CONFIRM_DEFAULT_ARMS)
    if raw == "all":
        return list(ALL_ARMS)
    chosen = [x.strip() for x in str(arms_arg).split(",") if x.strip()]
    unknown = [x for x in chosen if x not in ARM_SPECS]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Valid arms: {list(ARM_SPECS.keys())}")
    return chosen


def _load_or_compute_base_fisher_cache(
    cache_path: Path,
    expected_fp: str,
    model_fp32: nn.Module,
    adapter_fp32: MLPAdapter,
    corpora: Mapping[str, Sequence[cf.FrozenCorpusSequence]],
    probe_layers: Sequence[int],
    device: torch.device,
    force: bool = False,
) -> Dict[str, Any]:
    """Load `base_diagonal_fisher_cache.pt` ONLY if its dependency fingerprint matches strictly."""
    if (not force) and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict) and loaded.get("config_fingerprint") == expected_fp and "fisher_by_corpus" in loaded:
            _log(f"Loaded verified Base diagonal Fisher cache from {cache_path}")
            return loaded["fisher_by_corpus"]
        _log(f"Stale or unfingerprinted Fisher cache at {cache_path}; recomputing cleanly.")

    fisher_by_corpus: Dict[str, Any] = {}
    for cn, m_tok in (
        ("math_anchor_gen", DEFAULT_MATH_FISHER_TOKENS),
        ("math_human_gold", DEFAULT_MATH_FISHER_TOKENS),
        ("wikitext_fisher_m1024", DEFAULT_WIKI_FISHER_TOKENS),
    ):
        if cn not in corpora:
            continue
        f_ex, _ = cf.compute_f_exact_tok_fp32(
            model_fp32, adapter_fp32, corpora[cn], probe_layers, device=device, target_tokens=m_tok, seed=42
        )
        f_sm, _ = cf.compute_f_true_sampled_tok_fp32(
            model_fp32, adapter_fp32, corpora[cn], probe_layers, device=device, target_tokens=m_tok, seed=43
        )
        fisher_by_corpus[cn] = {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}

    tmp_f = cache_path.with_suffix(".pt.tmp")
    torch.save({"config_fingerprint": expected_fp, "fisher_by_corpus": fisher_by_corpus}, tmp_f)
    os.replace(tmp_f, cache_path)
    return fisher_by_corpus


def _load_or_generate_static_buffer_cache(
    cache_path: Path,
    expected_fp: str,
    model: nn.Module,
    tokenizer: Any,
    static_problems: Sequence[MathProblem],
    group_size: int,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    seed: int,
    gen_batch_size: int,
    force: bool = False,
) -> Tuple[Dict[str, List[RolloutSample]], Dict[str, Any]]:
    """Compact `.pt` static rollout buffer cache with strict code+prompt+gen fingerprint validation."""
    if (not force) and cache_path.exists():
        try:
            loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and loaded.get("config_fingerprint") == expected_fp:
                _log(f"Loaded verified static rollout buffer from {cache_path}")
                grouped = {
                    pid: [
                        RolloutSample(
                            problem_id=s["problem_id"],
                            prompt_ids=tuple(s["prompt_ids"]),
                            response_ids=tuple(s["response_ids"]),
                            reward=float(s["reward"]),
                            weight=float(s["weight"]),
                            advantage=float(s["advantage"]),
                            old_log_probs=tuple(s["old_log_probs"]) if s.get("old_log_probs") is not None else None,
                            rollout_idx=int(s["rollout_idx"]),
                        )
                        for s in grp
                    ]
                    for pid, grp in loaded["grouped_static"].items()
                }
                return grouped, loaded["static_rollout_meta"]
            _log(f"Stale static buffer cache at {cache_path}; regenerating cleanly.")
        except Exception as exc:
            _log(f"Could not read static buffer cache {cache_path} ({exc}); regenerating cleanly.")

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.to(device=device, dtype=torch.bfloat16)
    grouped_static, static_rollout_meta = generate_ancestral_rollouts(
        model=model,
        tokenizer=tokenizer,
        problems=static_problems,
        group_size=int(group_size),
        max_new_tokens=int(max_new_tokens),
        eos_token_ids=eos_token_ids,
        pad_token_id=pad_token_id,
        device=device,
        seed=seed,
        batch_size=gen_batch_size,
        logprob_batch_size=32,
        compute_old_logprobs=True,
        max_seq_len=DEFAULT_MAX_SEQ_LEN,
        stop_strings=BASE_ROLLOUT_STOP_STRINGS,
        use_sdpa=True,
    )
    tmp_p = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "config_fingerprint": expected_fp,
            "static_rollout_meta": static_rollout_meta,
            "grouped_static": {
                pid: [asdict(s) for s in grp]
                for pid, grp in grouped_static.items()
            },
        },
        tmp_p,
    )
    os.replace(tmp_p, cache_path)
    return grouped_static, static_rollout_meta


def _build_synthetic_smoke_bundle(
    out_dir: Path,
    arms: Sequence[str],
    seed: int = 101,
    token_budget: int = 128,
    target_radii: Sequence[float] = (0.04, 0.08),
    include_v6_bridge: bool = False,
    resume_state: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Self-contained tiny CPU Olmo3 end-to-end smoke execution (ZERO network downloads!)."""
    from transformers import Olmo3Config, Olmo3ForCausalLM

    enforce_pure_fp32_no_tf32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = Olmo3Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=36,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        layer_types=["full_attention"] * 4,
        eos_token_id=2,
        pad_token_id=0,
        attn_implementation="eager",
    )
    model = Olmo3ForCausalLM(cfg).to(torch.float32)
    model.config.use_cache = False
    adapter = MLPAdapter.from_model(model)
    probe_layers = (0, 2)
    device = torch.device("cpu")
    pad_id = 0

    adapter.gate0_parity_check(torch.randint(3, 60, (1, 12), device=device), layers=probe_layers)

    rng = np.random.default_rng(seed + 7)
    n_eval = 6
    pids = [f"eval_{i:02d}" for i in range(n_eval)]
    prompts = [rng.integers(3, 60, size=6).tolist() for _ in range(n_eval)]
    anchor_gens = [rng.integers(3, 60, size=8).tolist() for _ in range(n_eval)]
    golds = [rng.integers(3, 60, size=7).tolist() for _ in range(n_eval)]
    wt_stream = rng.integers(3, 60, size=4096).tolist()
    corpora, corpora_meta = cf.build_frozen_anchor_corpora(
        problem_ids=pids,
        prompt_ids_list=prompts,
        anchor_gen_ids_list=anchor_gens,
        gold_ids_list=golds,
        wikitext_stream=wt_stream,
        max_seq_len=64,
        wikitext_problem_stride=64,
        wikitext_fisher_n_seqs=8,
        wikitext_fisher_prompt_len=4,
        wikitext_fisher_scored_len=12,
    )
    base_h0_cache = precompute_base_hidden_states_fp32(model, corpora, device=device, pad_token_id=pad_id, max_batch_size=2)
    v6_bridge_corpora = corpora if include_v6_bridge else None
    v6_bridge_h0 = base_h0_cache if include_v6_bridge else None

    n_pool = 16
    train_records = [
        {
            "problem_id": f"train_{i:03d}",
            "source": "synthetic_smoke",
            "question": f"Compute {i + 2} + {i + 3}.",
            "solution": f"Step: {i + 2} + {i + 3} = {2 * i + 5}.\n#### {2 * i + 5}",
        }
        for i in range(n_pool)
    ]
    eval_questions = [f"Eval problem {i}: compute {100 + i} * 2." for i in range(n_eval)]
    pool, pool_meta = build_disjoint_math_prompt_pool_from_records(
        train_records=train_records, eval_questions=eval_questions, max_pool_size=n_pool, seed=seed
    )
    problems_by_id = {p.problem_id: p for p in pool}

    base_params_cpu = {n: p.detach().to(device="cpu", dtype=torch.float32).clone() for n, p in model.named_parameters()}
    mlp_map = _map_mlp_param_names(model, adapter)

    pilot_samples = [
        RolloutSample(
            problem_id=f"pilot_{i}",
            prompt_ids=tuple(rng.integers(3, 60, size=5).tolist()),
            response_ids=tuple(rng.integers(3, 60, size=6).tolist()),
            reward=1.0,
            weight=1.0,
        )
        for i in range(12)
    ]
    parity_rep = run_mixed_vs_fp32_parity_gate(
        model_fp32=model,
        adapter=adapter,
        pilot_batches=[pilot_samples[0:4], pilot_samples[4:8], pilot_samples[8:12]],
        pad_token_id=pad_id,
        device=device,
        base_params_cpu=base_params_cpu,
        lr=1e-3,
        n_steps=3,
        grad_accum_steps=2,
        step_grad_cos_min=0.99,
        step_grad_rel_norm_tol=0.05,
        update_cos_min=0.985,
        update_rel_norm_tol=0.05,
        offload_states_to_cpu=True,
        abort_on_fail=True,
    )

    test_tan = {
        key: torch.randn_like(base_params_cpu[name]) * 0.01
        for name, key in mlp_map.items()
    }
    stage1c_rep = cf.run_crossfam_stage1c_precision_gates(
        model=model,
        adapter=adapter,
        sequences=corpora["math_anchor_gen"],
        test_tangents={"real": test_tan},
        device=device,
        pad_token_id=pad_id,
        probe_layers=probe_layers,
        n_autograd_prefixes=4,
        n_diag_tokens=2,
        abort_on_fail=True,
    )

    fisher_by_corpus: Dict[str, Dict[str, Any]] = {}
    for cn, m_tok in (("math_anchor_gen", 16), ("wikitext_fisher_m1024", 16)):
        f_ex, _ = cf.compute_f_exact_tok_fp32(
            model, adapter, corpora[cn], probe_layers, device=device, target_tokens=m_tok, seed=seed
        )
        f_sm, _ = cf.compute_f_true_sampled_tok_fp32(
            model, adapter, corpora[cn], probe_layers, device=device, target_tokens=m_tok, seed=seed + 1
        )
        fisher_by_corpus[cn] = {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}

    grouped_static: Dict[str, List[RolloutSample]] = {}
    for idx, prob in enumerate(pool):
        p_ids = tuple(rng.integers(3, 60, size=5).tolist())
        grp: List[RolloutSample] = []
        n_corr = (idx % 4) + (0 if idx % 5 == 0 else 1)
        n_corr = min(4, n_corr)
        for g in range(4):
            r_ids = tuple(rng.integers(3, 60, size=6).tolist())
            lp = compute_sequence_log_probs_fp32(model, p_ids, r_ids, device=device)
            grp.append(
                RolloutSample(
                    problem_id=prob.problem_id,
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    reward=1.0 if g < n_corr else 0.0,
                    weight=1.0,
                    advantage=0.0,
                    old_log_probs=tuple(float(x) for x in lp.tolist()),
                    rollout_idx=g,
                )
            )
        grouped_static[prob.problem_id] = grp

    arm_streams, static_prompt_order, static_stream_meta = build_prompt_matched_static_streams(
        problems_by_id=problems_by_id,
        grouped_static=grouped_static,
        encode_fn=lambda txt: [3 + (ord(c) % 50) for c in txt[:6]],
        eos_token_id=2,
        seed=seed,
        max_seq_len=64,
        min_len_ratio=0.5,
        max_len_ratio=2.0,
        min_matched_prompts=4,
        smoke=True,
    )
    _, on_pos_meta = compute_on_policy_reweighted_samples(grouped_static, prompt_order=static_prompt_order)
    _, grpo_meta = compute_grpo_group_advantages(grouped_static, prompt_order=static_prompt_order)

    smoke_pps = 2
    smoke_refresh_interval = 2
    matched_fb_prompt_limit, _ = compute_matched_fixed_budget_prompt_limit(
        arm_streams["on_policy_pos_reweighted"], token_budget=int(token_budget)
    )
    live_chunk_size = smoke_pps * smoke_refresh_interval
    # Group static prompts for synchronized live chunk refresh
    live_grpo_by_pid = {pid: grp for pid, grp in group_contiguous_samples_by_prompt(arm_streams["samebuf_grpo"])}
    live_rft_by_pid = {pid: grp for pid, grp in group_contiguous_samples_by_prompt(arm_streams["on_policy_pos_reweighted"])}
    live_pids_cycle = list(static_prompt_order)

    def _make_smoke_live_refresh(is_grpo: bool, lstate: Dict[str, Any]):
        def _fn(cur_model: nn.Module, r_idx: int) -> Tuple[List[RolloutSample], bool]:
            c0 = int(lstate.get("cursor", 0))
            chunk_pids = [live_pids_cycle[(c0 + k) % len(live_pids_cycle)] for k in range(live_chunk_size)]
            lstate["cursor"] = c0 + len(chunk_pids)
            lstate["last_chunk_prompt_ids"] = list(chunk_pids)
            src_map = live_grpo_by_pid if is_grpo else live_rft_by_pid
            base_src = [s for pid in chunk_pids for s in src_map.get(pid, [])]
            if not base_src:
                return [], (r_idx < 5)
            lps = compute_old_logprobs_batched(
                cur_model, [(s.prompt_ids, s.response_ids) for s in base_src], pad_token_id=pad_id, device=device, batch_size=8
            )
            out_list = [
                RolloutSample(
                    problem_id=s.problem_id,
                    prompt_ids=s.prompt_ids,
                    response_ids=s.response_ids,
                    reward=s.reward,
                    weight=s.weight,
                    advantage=s.advantage,
                    old_log_probs=tuple(float(x) for x in lps[i].tolist()),
                    rollout_idx=s.rollout_idx + 100 * (r_idx + 1),
                )
                for i, s in enumerate(base_src)
            ]
            return out_list, (r_idx < 5)
        return _fn

    arm_results: Dict[str, Any] = {}
    smoke_root = out_dir / "smoke"
    matched_static_arms = {"off_policy_pos", "on_policy_pos_reweighted", "samebuf_grpo", "opt_adamw_wd01", "opt_adamw_wd00", "opt_sgd_mom09", "opt_sgd_mom00"}
    for arm_name in arms:
        spec = ARM_SPECS[arm_name]
        arm_lr = 3e-3 if spec.optimizer_kind == "adamw" else (1.5e-2 if spec.momentum > 0 else 4e-2)
        arm_clip = DEFAULT_GRAD_CLIP_NORM if spec.optimizer_kind == "adamw" else DEFAULT_SGD_GRAD_CLIP_NORM
        fb_limit = matched_fb_prompt_limit if (arm_name in matched_static_arms and matched_fb_prompt_limit > 0) else None
        mp_count = int(static_stream_meta["n_off_policy_matched_prefix"]) if spec.data_source == "off_policy_gold" else None
        fp = compute_arm_shard_fingerprint(
            anchor_sha="tiny_synthetic_olmo3",
            mode="smoke",
            arm_name=arm_name,
            arm_spec=spec,
            seed=seed,
            lr=arm_lr,
            max_grad_norm=arm_clip,
            radii=target_radii,
            token_budget=int(token_budget),
            micro_batch_size=2,
            grad_accum_steps=2,
            prompts_per_step=smoke_pps,
            fixed_budget_prompt_limit=fb_limit,
            refresh_interval=smoke_refresh_interval,
            group_size=4,
            max_steps=40,
            max_live_refreshes=6,
            k_null=3,
            max_new_tokens=6,
            max_seq_len=64,
            include_v6_bridge=bool(include_v6_bridge),
            buf_fp="smoke_static_buf",
            corpora_sha=corpora_meta["frozen_support_sha256"],
            gold_solutions_sha256=static_stream_meta["gold_solutions_sha256"],
            continuation_stream_sha256=static_stream_meta["continuation_stream_sha256"],
            smoke=True,
        )
        lstate: Dict[str, Any] = {"cursor": 0}
        live_fn = _make_smoke_live_refresh(spec.objective == "grpo_clip", lstate) if spec.live_refresh else None
        arm_results[arm_name] = run_single_arm_controlled_train(
            arm_spec=spec,
            train_model=model,
            train_adapter=adapter,
            eval_model_fp32=model,
            eval_adapter=adapter,
            base_params_cpu=base_params_cpu,
            arm_samples=arm_streams[spec.data_source],
            corpora=corpora,
            fisher_by_corpus=fisher_by_corpus,
            probe_layers=probe_layers,
            arm_dir=smoke_root / f"seed{seed}" / arm_name,
            config_fingerprint=fp,
            lr=arm_lr,
            target_radii=target_radii,
            token_budget=token_budget,
            pad_token_id=pad_id,
            train_device=device,
            eval_device=device,
            micro_batch_size=2,
            grad_accum_steps=2,
            prompts_per_step=smoke_pps,
            fixed_budget_prompt_limit=fb_limit,
            matched_prefix_prompt_count=mp_count,
            max_grad_norm=arm_clip,
            warmup_steps=2,
            refresh_interval=smoke_refresh_interval,
            max_steps=40,
            max_live_refreshes=6,
            live_refresh_fn=live_fn,
            live_state_dict=lstate if spec.live_refresh else None,
            offload_states_to_cpu=True,
            k_null=3,
            n_boot=200,
            eval_batch_size=2,
            base_h0_cache=base_h0_cache,
            v6_bridge_corpora=v6_bridge_corpora,
            v6_bridge_h0_cache=v6_bridge_h0,
            score_noise_token_scale=6.0,
            resume_state=resume_state,
            resume_save_every=2,
            seed=seed,
            force=force,
        )

    # Assert exact matched prompt count & prefix across H2/H3 static trio when present!
    present_trio = [a for a in ("off_policy_pos", "on_policy_pos_reweighted", "samebuf_grpo") if a in arm_results]
    if len(present_trio) >= 2:
        ref_pids = arm_results[present_trio[0]]["fixed_budget_prompt_ids"]
        for other_a in present_trio[1:]:
            if arm_results[other_a]["fixed_budget_prompt_ids"] != ref_pids:
                raise AssertionError(
                    f"Matched fixed_budget prompt mismatch: {present_trio[0]}={ref_pids} vs "
                    f"{other_a}={arm_results[other_a]['fixed_budget_prompt_ids']}"
                )

    primary_tag = _format_radius_tag(target_radii[0]) if target_radii else "fixed_budget"
    verdicts = classify_controlled_causal_verdicts(
        arm_results=arm_results,
        stage1c_passed=bool(stage1c_rep["all_passed"]),
        parity_gate_passed=bool(parity_rep["all_passed"]),
        math_r_sb=None,
        wiki_r_sb=None,
        primary_radius_tag=primary_tag,
    )
    final_bundle = {
        "mode": "smoke",
        "script_version": SCRIPT_VERSION,
        "seed": int(seed),
        "anchor": "tiny_synthetic_olmo3",
        "prompt_pool_meta": pool_meta,
        "corpora_meta": corpora_meta,
        "buffer_meta": {
            "static_streams": static_stream_meta,
            "on_policy_pos": on_pos_meta,
            "samebuf_grpo": grpo_meta,
        },
        "gates": {"mixed_vs_fp32_parity": parity_rep, "stage1c_precision": stage1c_rep},
        "arm_results": arm_results,
        "causal_verdicts": verdicts,
    }
    atomic_write_json(smoke_root / "v7_exp_a_controlled_smoke_summary.json", cf.sanitize_json(final_bundle))
    return final_bundle


def run_controlled_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    """Full GPU orchestrator for `allenai/Olmo-3-1025-7B` (`pilot` or `confirm` mode) or CPU `--smoke`."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = _resolve_arm_list(args.arms, mode=args.mode)

    if args.smoke:
        return _build_synthetic_smoke_bundle(
            out_dir=out_dir,
            arms=arms,
            seed=int(args.seeds.split(",")[0]) if args.seeds else 101,
            token_budget=min(int(args.token_budget), 128),
            include_v6_bridge=bool(args.include_v6_bridge),
            resume_state=bool(args.resume_state),
            force=bool(args.force),
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    disk_info = check_free_disk_space(out_dir, min_free_gb=float(args.min_free_disk_gb))
    _log(f"Disk space check passed: {disk_info['free_gib']:.1f} GiB free at {out_dir}")

    enforce_pure_fp32_no_tf32()
    anchor = AnchorSpec()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if args.seeds
        else list(DEFAULT_PILOT_SEEDS if args.mode == "pilot" else DEFAULT_CONFIRM_SEEDS)
    )
    adam_lrs = (
        [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
        if args.lrs
        else ([DEFAULT_PRIMARY_ADAM_LR] if args.mode == "pilot" else list(DEFAULT_CONFIRM_ADAM_LRS))
    )

    _log(f"Starting V7 Kill-Test A-Controlled | mode={args.mode} | arms={arms} | seeds={seeds} | device={device}")

    # 1. Load tokenizer & disjoint math prompt pool (`>= 16,384` enforced loudly!) + fresh n=64 GSM8K eval
    tokenizer = AutoTokenizer.from_pretrained(anchor.repo_id, revision=anchor.pinned_sha)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = int(anchor.eos_token_ids[0])
    pad_id = int(tokenizer.pad_token_id)

    pool, gsm_test_rows, pool_meta = load_hf_disjoint_math_prompt_pool(
        max_pool_size=int(args.max_prompt_pool),
        min_pool_size=min(int(args.max_prompt_pool), 16384),
        seed=seeds[0],
    )
    fresh_idx = cf.select_fresh_disjoint_gsm8k_indices(total_size=len(gsm_test_rows), n_select=64)
    fresh_eval_rows = [gsm_test_rows[i] for i in fresh_idx]

    # 2. Load Base anchor in pure FP32 & snapshot ONCE on CPU in native BF16 (`13.6 GiB`!)
    _log(f"Loading Base anchor {anchor.repo_id}@{anchor.pinned_sha[:8]} in fp32 (eager attention)...")
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        anchor.repo_id,
        revision=anchor.pinned_sha,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    model_fp32.config.use_cache = False
    model_fp32.eval()
    assert_zero_active_dropout(model_fp32)
    adapter_fp32 = MLPAdapter.from_model(model_fp32)
    adapter_fp32.gate0_parity_check(
        torch.randint(10, 500, (1, 16), device=device),
        layers=anchor.probe_layers,
    )

    # Single shared CPU base parameter snapshot in native `bf16` (`13.6 GiB` on 7B -> saves 75.7 GiB!)
    base_store_dtype = torch.bfloat16 if anchor.native_dtype == "bfloat16" else torch.float32
    base_params_cpu = {
        n: p.detach().to(device="cpu", dtype=base_store_dtype).clone()
        for n, p in model_fp32.named_parameters()
    }
    mlp_map = _map_mlp_param_names(model_fp32, adapter_fp32)

    # 3. Generate frozen anchor greedy rollouts directly on the loaded model (temporarily bf16 + sdpa!)
    eval_prompts = [cf.GSM8K_BASE_PROMPT_TEMPLATE.format(question=r["question"]) for r in fresh_eval_rows]
    eval_prompt_ids = [[int(t) for t in tokenizer.encode(p, add_special_tokens=False)] for p in eval_prompts]
    eval_gold_ids = [
        [int(t) for t in tokenizer.encode(cf.clean_gsm8k_gold_text(r["answer"]), add_special_tokens=False)]
        for r in fresh_eval_rows
    ]

    v6_bridge_prompt_ids: Optional[List[List[int]]] = None
    v6_bridge_gold_ids: Optional[List[List[int]]] = None
    v6_bridge_anchor_gens: Optional[List[List[int]]] = None
    if args.include_v6_bridge:
        v6_rows = [gsm_test_rows[i] for i in cf.V6_GSM8K_64_INDICES]
        v6_bridge_prompt_ids = [
            [int(t) for t in tokenizer.encode(cf.GSM8K_BASE_PROMPT_TEMPLATE.format(question=r["question"]), add_special_tokens=False)]
            for r in v6_rows
        ]
        v6_bridge_gold_ids = [
            [int(t) for t in tokenizer.encode(cf.clean_gsm8k_gold_text(r["answer"]), add_special_tokens=False)]
            for r in v6_rows
        ]

    model_fp32.to(device=device, dtype=torch.bfloat16)
    eval_anchor_gens = generate_bf16_rollouts_greedy(
        model=model_fp32,
        tokenizer=tokenizer,
        prompt_ids_list=eval_prompt_ids,
        eos_token_ids=anchor.eos_token_ids,
        pad_token_id=pad_id,
        device=device,
        max_new_tokens=DEFAULT_MAX_GEN_TOKENS,
        min_new_tokens=4,
        batch_size=32 if device.type == "cuda" else 8,
        stop_strings=BASE_ROLLOUT_STOP_STRINGS,
        use_sdpa=True,
    )
    if args.include_v6_bridge and v6_bridge_prompt_ids is not None:
        v6_bridge_anchor_gens = generate_bf16_rollouts_greedy(
            model=model_fp32,
            tokenizer=tokenizer,
            prompt_ids_list=v6_bridge_prompt_ids,
            eos_token_ids=anchor.eos_token_ids,
            pad_token_id=pad_id,
            device=device,
            max_new_tokens=DEFAULT_MAX_GEN_TOKENS,
            min_new_tokens=4,
            batch_size=32 if device.type == "cuda" else 8,
            stop_strings=BASE_ROLLOUT_STOP_STRINGS,
            use_sdpa=True,
        )

    # Restore exact pure-FP32 Base weights on GPU for frozen eval & gates
    model_fp32.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for n, p in model_fp32.named_parameters():
            p.copy_(get_base_param_fp32(base_params_cpu, n, device=device))
            p.requires_grad_(False)
            p.grad = None
    _empty_cuda_cache(device)

    wt_stream, _ = cf.load_unpadded_wikitext103_stream(tokenizer, min_tokens=200_000, seed=42)
    corpora, corpora_meta = cf.build_frozen_anchor_corpora(
        problem_ids=[f"gsm8k_fresh_{i:04d}" for i in fresh_idx],
        prompt_ids_list=eval_prompt_ids,
        anchor_gen_ids_list=eval_anchor_gens,
        gold_ids_list=eval_gold_ids,
        wikitext_stream=wt_stream,
        max_seq_len=512,
        wikitext_fisher_n_seqs=128,
        wikitext_fisher_prompt_len=32,
        wikitext_fisher_scored_len=96,
    )

    v6_bridge_corpora: Optional[Dict[str, Any]] = None
    v6_bridge_meta: Optional[Dict[str, Any]] = None
    if args.include_v6_bridge and v6_bridge_prompt_ids is not None and v6_bridge_anchor_gens is not None and v6_bridge_gold_ids is not None:
        v6_bridge_corpora, v6_bridge_meta = cf.build_frozen_anchor_corpora(
            problem_ids=[f"gsm8k_v6bridge_{i:04d}" for i in cf.V6_GSM8K_64_INDICES],
            prompt_ids_list=v6_bridge_prompt_ids,
            anchor_gen_ids_list=v6_bridge_anchor_gens,
            gold_ids_list=v6_bridge_gold_ids,
            wikitext_stream=wt_stream,
            max_seq_len=512,
            wikitext_fisher_n_seqs=32,
            wikitext_fisher_prompt_len=32,
            wikitext_fisher_scored_len=96,
        )

    # 4. Startup gates: JVP batching parity, Stage 1C precision, Base h0 precompute, Base Fisher cache, & 3-step parity gate
    smoke_tan = {
        key: torch.randn(base_params_cpu[name].shape, dtype=torch.float32) * 1e-3
        for name, key in mlp_map.items()
    }
    eff_bs, jvp_batch_gate = cf.check_jvp_batching_parity_gate(
        model_fp32, adapter_fp32, corpora["math_anchor_gen"], smoke_tan, device=device, pad_token_id=pad_id, max_batch_size=4
    )
    stage1c_rep = cf.run_crossfam_stage1c_precision_gates(
        model_fp32, adapter_fp32, corpora["math_anchor_gen"], {"probe": smoke_tan},
        device=device, pad_token_id=pad_id, probe_layers=anchor.probe_layers, abort_on_fail=True,
    )
    del smoke_tan
    _empty_cuda_cache(device)

    # Precompute constant Base `h0` ONCE on CPU (saves 372 Base forward passes during eval!)
    base_h0_cache = precompute_base_hidden_states_fp32(
        model_fp32, corpora, device=device, pad_token_id=pad_id, max_batch_size=eff_bs
    )
    v6_bridge_h0_cache = (
        precompute_base_hidden_states_fp32(
            model_fp32, v6_bridge_corpora, device=device, pad_token_id=pad_id, max_batch_size=eff_bs
        )
        if v6_bridge_corpora is not None
        else None
    )

    fisher_fp = compute_artifact_fingerprint({
        "artifact": "base_diagonal_fisher_cache",
        "anchor_sha": anchor.pinned_sha,
        "probe_layers": list(anchor.probe_layers),
        "corpora_sha": corpora_meta["frozen_support_sha256"],
        "math_fisher_tokens": DEFAULT_MATH_FISHER_TOKENS,
        "wiki_fisher_tokens": DEFAULT_WIKI_FISHER_TOKENS,
    })
    fisher_by_corpus = _load_or_compute_base_fisher_cache(
        cache_path=out_dir / "base_diagonal_fisher_cache.pt",
        expected_fp=fisher_fp,
        model_fp32=model_fp32,
        adapter_fp32=adapter_fp32,
        corpora=corpora,
        probe_layers=anchor.probe_layers,
        device=device,
        force=bool(args.force),
    )

    # 3-step multi-microbatch (`grad_accum=2`) mixed-vs-fp32 parity gate (`<= 125 GiB` Host RAM!)
    pilot_batches = [
        [
            RolloutSample(
                problem_id=s.problem_id,
                prompt_ids=s.token_ids[: s.prompt_len],
                response_ids=s.token_ids[s.prompt_len : s.prompt_len + min(s.scored_len, 32)],
            )
            for s in corpora["math_anchor_gen"][b : b + 4]
        ]
        for b in (0, 4, 8)
    ]
    if hasattr(model_fp32, "gradient_checkpointing_enable") and device.type == "cuda":
        model_fp32.gradient_checkpointing_enable()
    parity_rep = run_mixed_vs_fp32_parity_gate(
        model_fp32=model_fp32,
        adapter=adapter_fp32,
        pilot_batches=pilot_batches,
        pad_token_id=pad_id,
        device=device,
        base_params_cpu=base_params_cpu,
        lr=adam_lrs[0],
        n_steps=3,
        grad_accum_steps=2,
        step_grad_cos_min=0.99,
        step_grad_rel_norm_tol=0.05,
        update_cos_min=0.985,
        update_rel_norm_tol=0.05,
        offload_states_to_cpu=not bool(args.no_cpu_offload),
        min_free_disk_gb=float(args.min_free_disk_gb),
        abort_on_fail=True,
    )

    # 5. Generate & compactly cache shared static Base rollout buffer (`2,048 x 8` in pilot -> ~4 min on H200!)
    n_static_prompts = min(len(pool), int(args.static_prompts))
    static_problems = pool[:n_static_prompts]
    buf_fp = compute_artifact_fingerprint({
        "artifact": "static_rollout_buffer_cache",
        "anchor_sha": anchor.pinned_sha,
        "seed": int(seeds[0]),
        "n_static_prompts": int(n_static_prompts),
        "group_size": int(args.group_size),
        "max_new_tokens": int(DEFAULT_MAX_GEN_TOKENS),
        "max_seq_len": int(DEFAULT_MAX_SEQ_LEN),
        "eos_token_ids": list(anchor.eos_token_ids),
        "stop_strings": list(BASE_ROLLOUT_STOP_STRINGS),
        "prompts_content_sha": sha256_json_obj([(p.problem_id, p.question, p.gold_answer) for p in static_problems]),
    })
    grouped_static, static_rollout_meta = _load_or_generate_static_buffer_cache(
        cache_path=out_dir / "static_rollout_buffer_cache.pt",
        expected_fp=buf_fp,
        model=model_fp32,
        tokenizer=tokenizer,
        static_problems=static_problems,
        group_size=int(args.group_size),
        max_new_tokens=DEFAULT_MAX_GEN_TOKENS,
        eos_token_ids=anchor.eos_token_ids,
        pad_token_id=pad_id,
        device=device,
        seed=seeds[0],
        gen_batch_size=64 if device.type == "cuda" else 16,
        force=bool(args.force),
    )

    problems_by_id = {p.problem_id: p for p in pool}
    continuation_problems = pool[n_static_prompts:]

    def _extract_r_sb(corp_key: str) -> Optional[float]:
        if corp_key not in fisher_by_corpus:
            return None
        est = fisher_by_corpus[corp_key]["F_exact_tok"]
        rel = cf.split_half_spearman_brown_reliability(
            {l: est["half_A"][l]["total"] for l in anchor.probe_layers},
            {l: est["half_B"][l]["total"] for l in anchor.probe_layers},
        )
        return rel.get("SB_of_mean_layer_r_half")

    math_r_sb = _extract_r_sb("math_anchor_gen")
    wiki_r_sb = _extract_r_sb("wikitext_fisher_m1024")

    # Eval scoping: 2 primary corpora on all ckpts + `math_human_gold` on primary `r3p34` & `fixed_budget`!
    eval_corpora_primary = ["math_anchor_gen", "math_human_gold", "wikitext_matched"]
    eval_corpora_secondary = ["math_anchor_gen", "wikitext_matched"]

    all_runs: Dict[str, Any] = {}
    sgd_calibrations: Dict[str, Any] = {}
    static_stream_meta_by_seed: Dict[str, Any] = {}

    for seed in seeds:
        # Build prompt-matched, STRICT production length-matched ([0.5, 2.0]), NON-pre-truncated static streams!
        arm_streams, full_static_prompt_order, stream_meta = build_prompt_matched_static_streams(
            problems_by_id=problems_by_id,
            grouped_static=grouped_static,
            encode_fn=lambda txt: [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)],
            eos_token_id=anchor.eos_token_ids[0],
            seed=seed,
            max_seq_len=DEFAULT_MAX_SEQ_LEN,
            min_len_ratio=0.5,
            max_len_ratio=2.0,
            min_matched_prompts=64,
            continuation_problems=continuation_problems,
            smoke=False,
        )
        if int(stream_meta["n_matched_eligible_prompts"]) < 1:
            raise ValueError("No matched eligible prompts survived strict production [0.5, 2.0] length filter!")
        matched_fb_prompt_limit, matched_fb_on_tokens = compute_matched_fixed_budget_prompt_limit(
            arm_streams["on_policy_pos_reweighted"], token_budget=int(args.token_budget)
        )
        stream_meta["fixed_budget_prompt_limit"] = int(matched_fb_prompt_limit)
        stream_meta["fixed_budget_on_policy_tokens_at_limit"] = int(matched_fb_on_tokens)
        static_stream_meta_by_seed[str(seed)] = stream_meta

        # Shared prompt stream for `live_grpo` and `live_rft`: EXACT SAME ordered prompts as `samebuf_grpo`!
        live_prompt_pool: List[MathProblem] = [
            problems_by_id[pid] for pid in full_static_prompt_order if pid in problems_by_id
        ] + list(continuation_problems)

        # Deterministic 3-step SGD LR calibration matching AdamW step norm (when --sgd-lr not manually overridden)
        sgd_cal_key = f"seed{seed}_adam{adam_lrs[0]}"
        if args.sgd_lr is None and any(ARM_SPECS[a].optimizer_kind == "sgd" for a in arms):
            model_fp32.to(device=device, dtype=torch.bfloat16)
            if hasattr(model_fp32, "gradient_checkpointing_enable") and device.type == "cuda":
                model_fp32.gradient_checkpointing_enable()
            cal = calibrate_sgd_lr_for_target_step_norm(
                model=model_fp32,
                adapter=adapter_fp32,
                base_params_cpu=base_params_cpu,
                probe_samples=arm_streams["off_policy_gold"],
                pad_token_id=pad_id,
                device=device,
                adam_lr=adam_lrs[0],
                micro_batch_size=int(args.micro_batch_size),
                grad_accum_steps=int(args.grad_accum_steps),
                n_probe_steps=3,
                offload_states_to_cpu=not bool(args.no_cpu_offload),
            )
            sgd_calibrations[sgd_cal_key] = cal
            _log(
                f"Calibrated SGD LRs (matching AdamW step_frob={cal['adam_mean_step_frob']:.4f}): "
                f"sgd_mom09={cal['calibrated_sgd_mom09_lr']:.5f}, sgd_mom00={cal['calibrated_sgd_mom00_lr']:.5f}"
            )
        else:
            cal = None

        matched_static_arms = {
            "off_policy_pos",
            "on_policy_pos_reweighted",
            "samebuf_grpo",
            "opt_adamw_wd01",
            "opt_adamw_wd00",
            "opt_sgd_mom09",
            "opt_sgd_mom00",
        }
        eff_pps = max(1, int(args.prompts_per_step))

        for arm_name in arms:
            spec = ARM_SPECS[arm_name]
            if spec.optimizer_kind == "adamw":
                lr_list = list(adam_lrs)
                arm_clip = DEFAULT_GRAD_CLIP_NORM
            else:
                arm_clip = DEFAULT_SGD_GRAD_CLIP_NORM
                if args.sgd_lr is not None:
                    lr_list = [float(args.sgd_lr)]
                elif cal is not None:
                    lr_list = [cal["calibrated_sgd_mom09_lr"] if spec.momentum > 0.0 else cal["calibrated_sgd_mom00_lr"]]
                else:
                    lr_list = [1e-2 if spec.momentum > 0.0 else 5e-2]

            radii_for_arm = (
                [float(x) for x in args.radii.split(",") if x.strip()]
                if args.radii
                else list(spec.default_radii_pilot if args.mode == "pilot" else spec.default_radii_confirm)
            )
            fb_limit = matched_fb_prompt_limit if (arm_name in matched_static_arms and matched_fb_prompt_limit > 0) else None
            mp_count = int(stream_meta["n_off_policy_matched_prefix"]) if spec.data_source == "off_policy_gold" else None

            for lr_idx, lr_val in enumerate(lr_list):
                run_key = f"seed{seed}_lridx{lr_idx}"
                arm_dir = out_dir / "shards" / args.mode / run_key / f"{arm_name}_lr{_format_lr_tag(lr_val)}"
                fp = compute_arm_shard_fingerprint(
                    anchor_sha=anchor.pinned_sha,
                    mode=args.mode,
                    arm_name=arm_name,
                    arm_spec=spec,
                    seed=int(seed),
                    lr=float(lr_val),
                    max_grad_norm=float(arm_clip),
                    radii=radii_for_arm,
                    token_budget=int(args.token_budget),
                    micro_batch_size=int(args.micro_batch_size),
                    grad_accum_steps=int(args.grad_accum_steps),
                    prompts_per_step=eff_pps,
                    fixed_budget_prompt_limit=fb_limit,
                    refresh_interval=int(args.refresh_interval),
                    group_size=int(args.group_size),
                    max_steps=int(args.max_steps),
                    max_live_refreshes=int(args.max_live_refreshes),
                    k_null=int(args.k_null),
                    max_new_tokens=int(DEFAULT_MAX_GEN_TOKENS),
                    max_seq_len=int(DEFAULT_MAX_SEQ_LEN),
                    include_v6_bridge=bool(args.include_v6_bridge),
                    buf_fp=buf_fp,
                    corpora_sha=corpora_meta["frozen_support_sha256"],
                    gold_solutions_sha256=stream_meta["gold_solutions_sha256"],
                    continuation_stream_sha256=stream_meta["continuation_stream_sha256"],
                    smoke=False,
                )

                # Synchronized `live_grpo` & `live_rft`: EXACT same next `R = prompts_per_step * refresh_interval`
                # prompts on every refresh, taking 1 step per `prompts_per_step` prompt-unit slot!
                live_state: Dict[str, Any] = {"cursor": 0}
                live_chunk_size = eff_pps * max(1, int(args.refresh_interval))

                def _make_live_fn(is_grpo: bool, lstate: Dict[str, Any]):
                    def _fn(cur_model: nn.Module, r_idx: int) -> Tuple[List[RolloutSample], bool]:
                        c0 = int(lstate["cursor"])
                        chunk_probs = live_prompt_pool[c0 : c0 + live_chunk_size]
                        lstate["cursor"] = c0 + len(chunk_probs)
                        has_more = int(lstate["cursor"]) < len(live_prompt_pool)
                        chunk_order = [p.problem_id for p in chunk_probs]
                        lstate["last_chunk_prompt_ids"] = list(chunk_order)
                        if not chunk_probs:
                            return [], False
                        if hasattr(cur_model, "gradient_checkpointing_disable"):
                            cur_model.gradient_checkpointing_disable()
                        grp, _ = generate_ancestral_rollouts(
                            model=cur_model,
                            tokenizer=tokenizer,
                            problems=chunk_probs,
                            group_size=int(args.group_size),
                            max_new_tokens=DEFAULT_MAX_GEN_TOKENS,
                            eos_token_ids=anchor.eos_token_ids,
                            pad_token_id=pad_id,
                            device=device,
                            seed=seed + 7919 * (r_idx + 1),
                            batch_size=64 if device.type == "cuda" else 16,
                            logprob_batch_size=32,
                            compute_old_logprobs=is_grpo,
                            max_seq_len=DEFAULT_MAX_SEQ_LEN,
                            stop_strings=BASE_ROLLOUT_STOP_STRINGS,
                            use_sdpa=True,
                        )
                        if hasattr(cur_model, "gradient_checkpointing_enable") and device.type == "cuda":
                            cur_model.gradient_checkpointing_enable()
                        if is_grpo:
                            return compute_grpo_group_advantages(grp, prompt_order=chunk_order)[0], has_more
                        return compute_on_policy_reweighted_samples(grp, prompt_order=chunk_order)[0], has_more
                    return _fn

                model_fp32.to(device=device, dtype=torch.bfloat16)
                if hasattr(model_fp32, "gradient_checkpointing_enable") and device.type == "cuda":
                    model_fp32.gradient_checkpointing_enable()

                res = run_single_arm_controlled_train(
                    arm_spec=spec,
                    train_model=model_fp32,
                    train_adapter=adapter_fp32,
                    eval_model_fp32=model_fp32,
                    eval_adapter=adapter_fp32,
                    base_params_cpu=base_params_cpu,
                    arm_samples=arm_streams[spec.data_source],
                    corpora=corpora,
                    fisher_by_corpus=fisher_by_corpus,
                    probe_layers=anchor.probe_layers,
                    arm_dir=arm_dir,
                    config_fingerprint=fp,
                    lr=lr_val,
                    target_radii=radii_for_arm,
                    token_budget=int(args.token_budget),
                    pad_token_id=pad_id,
                    train_device=device,
                    eval_device=device,
                    micro_batch_size=int(args.micro_batch_size),
                    grad_accum_steps=int(args.grad_accum_steps),
                    prompts_per_step=eff_pps,
                    fixed_budget_prompt_limit=fb_limit,
                    matched_prefix_prompt_count=mp_count,
                    max_grad_norm=arm_clip,
                    warmup_steps=DEFAULT_WARMUP_STEPS,
                    refresh_interval=int(args.refresh_interval),
                    max_steps=int(args.max_steps),
                    max_live_refreshes=int(args.max_live_refreshes),
                    live_refresh_fn=_make_live_fn(spec.objective == "grpo_clip", live_state) if spec.live_refresh else None,
                    live_state_dict=live_state if spec.live_refresh else None,
                    offload_states_to_cpu=not bool(args.no_cpu_offload),
                    k_null=int(args.k_null),
                    eval_batch_size=eff_bs,
                    base_h0_cache=base_h0_cache,
                    eval_corpora_primary=eval_corpora_primary,
                    eval_corpora_secondary=eval_corpora_secondary,
                    v6_bridge_corpora=v6_bridge_corpora,
                    v6_bridge_h0_cache=v6_bridge_h0_cache,
                    resume_state=bool(args.resume_state),
                    seed=seed,
                    force=bool(args.force),
                )
                _empty_cuda_cache(device)
                all_runs.setdefault(run_key, {})[arm_name] = res

    # Assert exact matched prompt counts across H2/H3 static trio in every run cell!
    for run_key, cell_arms in all_runs.items():
        present_trio = [a for a in ("off_policy_pos", "on_policy_pos_reweighted", "samebuf_grpo") if a in cell_arms]
        if len(present_trio) >= 2:
            ref_count = cell_arms[present_trio[0]].get("fixed_budget_prompt_count")
            ref_pids = cell_arms[present_trio[0]].get("fixed_budget_prompt_ids")
            for other_a in present_trio[1:]:
                if cell_arms[other_a].get("fixed_budget_prompt_count") != ref_count or cell_arms[other_a].get("fixed_budget_prompt_ids") != ref_pids:
                    raise AssertionError(
                        f"Run {run_key}: matched fixed_budget prompt mismatch between {present_trio[0]} "
                        f"(n={ref_count}) and {other_a} (n={cell_arms[other_a].get('fixed_budget_prompt_count')})!"
                    )

    verdicts_by_run: Dict[str, Any] = {}
    for run_key, cell_arms in all_runs.items():
        verdicts_by_run[run_key] = classify_controlled_causal_verdicts(
            arm_results=cell_arms,
            stage1c_passed=bool(stage1c_rep["all_passed"]),
            parity_gate_passed=bool(parity_rep["all_passed"]),
            math_r_sb=math_r_sb,
            wiki_r_sb=wiki_r_sb,
            primary_radius_tag="r3p34",
        )
    primary_key = f"seed{seeds[0]}_lridx0"
    verdicts = verdicts_by_run.get(primary_key, {})

    final_out = {
        "experiment": "v7_exp_a_controlled_train",
        "script_version": SCRIPT_VERSION,
        "mode": args.mode,
        "git_provenance": get_git_provenance(),
        "disk_check": disk_info,
        "anchor": asdict(anchor),
        "prompt_pool_meta": pool_meta,
        "corpora_meta": corpora_meta,
        "v6_bridge_meta": v6_bridge_meta,
        "static_buffer_meta": {
            "buf_fp": buf_fp,
            "rollouts": static_rollout_meta,
            "streams_by_seed": static_stream_meta_by_seed,
        },
        "sgd_calibrations": sgd_calibrations,
        "gates": {
            "jvp_batching_parity": jvp_batch_gate,
            "stage1c_precision": stage1c_rep,
            "mixed_vs_fp32_parity": parity_rep,
        },
        "runs": all_runs,
        "causal_verdicts_primary": verdicts,
        "causal_verdicts_by_run": verdicts_by_run,
    }
    atomic_write_json(out_dir / f"v7_exp_a_controlled_{args.mode}_summary.json", cf.sanitize_json(final_out))
    return final_out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V7 Kill-Test A-Controlled: Same-Harness OLMo-3-7B Training & Fisher Geometry")
    p.add_argument("--mode", choices=("pilot", "confirm"), default="pilot")
    p.add_argument("--arms", type=str, default="default", help="Comma-separated arm names, 'default', or 'all'")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--max-prompt-pool", type=int, default=DEFAULT_MAX_PROMPT_POOL)
    p.add_argument("--static-prompts", type=int, default=DEFAULT_PILOT_STATIC_PROMPTS)
    p.add_argument("--token-budget", type=int, default=DEFAULT_PILOT_TOKEN_BUDGET)
    p.add_argument("--seeds", type=str, default="", help="Optional comma-separated seeds override")
    p.add_argument("--lrs", type=str, default="", help="Optional comma-separated AdamW LRs override")
    p.add_argument("--sgd-lr", type=float, default=None, help="Optional explicit SGD LR override (default: calibrated!)")
    p.add_argument("--radii", type=str, default="", help="Optional comma-separated matched MLP radii override")
    p.add_argument("--refresh-interval", type=int, default=DEFAULT_REFRESH_INTERVAL)
    p.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--prompts-per-step", type=int, default=DEFAULT_PROMPTS_PER_STEP)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS_PER_ARM)
    p.add_argument("--max-live-refreshes", type=int, default=DEFAULT_MAX_LIVE_REFRESHES)
    p.add_argument("--k-null", type=int, default=DEFAULT_K_NULL)
    p.add_argument("--min-free-disk-gb", type=float, default=DEFAULT_MIN_FREE_DISK_GB)
    p.add_argument("--include-v6-bridge", action="store_true", help="Also evaluate V6 n=64 GSM8K bridge set")
    p.add_argument("--resume-state", action="store_true", help="Persist mid-arm resumable step state for spot preemption")
    p.add_argument("--no-cpu-offload", action="store_true")
    p.add_argument("--device", type=str, default="")
    p.add_argument("--smoke", action="store_true", help="Fast tiny CPU Olmo3 synthetic end-to-end smoke test")
    p.add_argument("--force", action="store_true", help="Ignore cached atomic shards and recompute")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_controlled_experiment(args)


if __name__ == "__main__":
    main()
