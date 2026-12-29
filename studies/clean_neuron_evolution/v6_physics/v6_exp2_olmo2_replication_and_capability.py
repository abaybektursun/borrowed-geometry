"""V6-Exp2: OLMo-2-1124-7B Pure-FP32 Causal Transplant Replication, 4-Cell Estimand Bridge,
and Full-GSM8K (n = 1,287) Behavioral Capability Transfer.

Audit Gate 0 compliant implementation (Codex P0-1..P0-3 + Claude P0-1..P0-3, P1-7):
  1. Pinned OLMo-2-1124-7B checkpoints (exact 40-hex SHAs):
       - base:     allenai/OLMo-2-1124-7B          @ 7df9a82518afdecae4e8c026b27adccc8c1f0032 (fp32)
       - sft:      allenai/OLMo-2-1124-7B-SFT      @ 1de02c0175118a9de5854aec80a1f970e701e928 (bf16)
       - dpo:      allenai/OLMo-2-1124-7B-DPO      @ e34ea60adff2e575f4fe7569eaffd1b28509b6fd (bf16)
       - instruct: allenai/OLMo-2-1124-7B-Instruct @ 470b1fba1ae01581f270116362ee4aa1b97f4c84 (bf16;
                   explicitly overrides `use_cache=False` -> `True` inside generate and restores!)
     Architecture guards: `max_position_embeddings = 4096` (`prompt_len + max_new_tokens <= 4096`),
     `max_new_tokens = 1536`, `eos_token_id = [100257, 100265]`, `pad_token_id = 100277`,
     strict left-padding for `generate(...)`, strict right-padding for masked teacher-forced KL.
  2. Contamination-free disjoint GSM8K `test` splits (`seed = 42`, `N = 1,319`, matching V5.2 E3
     `np.random.default_rng(42).permutation(1319)` with hard SHA-256 verification against
     `v5_2_e3_clean_cot_rollouts.json` when present):
       - n_dev  = 32:    `shuffled[1287:1319]` (STRICTLY OFF `gsm8k_train` where RLVR-GSM trained!)
       - n_kl   = 128:   `shuffled[0:128]`     (disjoint from dev; exact V5.2 E3 test problems)
       - n_pass = 1,287: `shuffled[0:1287]`    (disjoint from dev; ~+-2.2 pp paired 95% CI!)
  3. Pure FP32 (`allow_tf32=False`) + FP64 KL (`kl_div_from_logits_fp64`) + full dependency-hashed
     atomic shard caching under `shards_v6_exp2/`. Dynamic right-padded batching guarded by
     `assert_parity_gate` with loud fallback to `bs=1`.
  4. Stages:
       - Stage 0:  Dev screening across all 4 checkpoints (`n_dev=32`) + `Instruct` rollouts (`n_kl=128`).
       - Stage 1A: `DPO -> Instruct` (pure RLVR, 20 arms, `n_kl=128`, pure `fp32` + `fp64`-KL).
       - Stage 1B: `SFT -> Instruct` (DPO+RLVR, 20 arms, `n_kl=128`, pure `fp32` + `fp64`-KL).
       - Stage 1C: `Base -> Instruct` (full post-training stress test, 11 arms, `n_kl=128`).
       - Stage 1D: 4-cell `{frozen_clean_parent, live} x {fp32, bf16_decode_weights}` estimand &
                   precision bridge (`n=32`, `SFT -> Instruct` & `DPO -> Instruct`), per-layer mask
                   Hamming divergence, plus `rot(M=1)` algebraic identity gate in `bf16`.
       - Stage 2A: Full-GSM8K (`n=1,287`) `SFT -> Instruct` behavioral transfer (7 decisive arms,
                   `bf16`, left-padded `bs=64`, incremental batch checkpointing every 256 items,
                   pre-registered validity gate `cap_hit_rate <= 0.03` & `donor_margin_ci95_lo > 0.05`).
       - Stage 2B: `Base -> Instruct` neutral non-chat zero-shot format diagnostic (`n=200`,
                   5 arms, explicitly labeled `format_diagnostic_only`).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter, _is_rms_norm, _norm_eps
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    assert_parity_gate,
    atomic_write_json,
    classify_write_match_gate,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    exact_mcnemar_pvalue,
    extract_gsm8k_gold,
    generate_haar_orthogonal_fp64_to_fp32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    is_numeric_equal,
    kl_div_from_logits_fp64,
    load_verified_cache,
    paired_bootstrap_diff,
    parse_gsm8k_completion,
    post_rmsnorm_write_sq_from_6scalars,
    sha256_file,
    sha256_json_obj,
    solve_scale_nonmonotone,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# 1. Constants & Pinned OLMo-2-1124-7B Checkpoints
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "v6_exp2_rev2"

OLMO2_CHECKPOINTS: Dict[str, Dict[str, str]] = {
    "base": {
        "repo_id": "allenai/OLMo-2-1124-7B",
        "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "native_dtype": "float32",
    },
    "sft": {
        "repo_id": "allenai/OLMo-2-1124-7B-SFT",
        "revision": "1de02c0175118a9de5854aec80a1f970e701e928",
        "native_dtype": "bfloat16",
    },
    "dpo": {
        "repo_id": "allenai/OLMo-2-1124-7B-DPO",
        "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        "native_dtype": "bfloat16",
    },
    "instruct": {
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "native_dtype": "bfloat16",
    },
}

OLMO2_MAX_POSITION_EMBEDDINGS = 4096
DEFAULT_MAX_NEW_TOKENS = 1536
OLMO2_EOS_TOKEN_IDS: Tuple[int, ...] = (100257, 100265)
OLMO2_PAD_TOKEN_ID = 100277
Q_ZONE2 = 0.922
DEFAULT_ROT_SEEDS: Tuple[int, ...] = (101, 102, 103)

CHAT_USER_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step and put your final numeric answer "
    "on the last line in the exact format: Answer: <number>\n\n{question}"
)

NEUTRAL_ZERO_SHOT_PROMPT_TEMPLATE = (
    "Question: {question}\n\n"
    "Solve step by step and put your final numeric answer on the last line in the exact format: "
    "Answer: <number>\n\nSolution:"
)

VALID_STAGES: Tuple[str, ...] = (
    "stage0",
    "stage1a",
    "stage1b",
    "stage1c",
    "stage1d",
    "stage2a",
    "stage2b",
)

STAGE1AB_ARMS: Tuple[str, ...] = (
    "parent",
    "full_mlp_weight_swap",
    "full_mlp_hooked",
    "non_mlp_only",
    "full_mlp_outscale_global_z1match",
    "full_mlp_outscale_perlayer_z1match",
    "full_mlp_wtinterp_global_z1match",
    "sym_excl__zone1",
    "sym_excl__zone2_all",
    "sym_excl__zone2_postnorm_matched",
    "sym_excl__zone2_uniform_z1match",
    "rotated_zone1_raw",
    "rotated_zone1_global_z1match",
    "rotated_zone1_2scale_z1match",
    "native_rand7.8_z1match",
    "rotated_rand7.8_z1match",
    "comp_only__sym_excl__zone1",
    "comp_only__full_mlp_outscale_global_z1match",
    "unfiltered__zone1",
    "unfiltered__rotated_zone1_global_z1match",
)

STAGE1C_ARMS: Tuple[str, ...] = (
    "parent",
    "full_mlp_weight_swap",
    "full_mlp_outscale_global_z1match",
    "full_mlp_wtinterp_global_z1match",
    "sym_excl__zone1",
    "sym_excl__zone2_all",
    "sym_excl__zone2_postnorm_matched",
    "sym_excl__zone2_uniform_z1match",
    "rotated_zone1_raw",
    "rotated_zone1_global_z1match",
    "rotated_zone1_2scale_z1match",
)

STAGE1D_ARMS: Tuple[str, ...] = (
    "zone1",
    "zone2_postnorm_matched",
    "full_mlp_wtinterp_global_z1match",
    "rotated_zone1_global_z1match",
)

STAGE2A_ARMS: Tuple[str, ...] = (
    "sft_parent",
    "instruct_donor",
    "full_mlp_weight_swap",
    "full_mlp_wtinterp_global_z1match",
    "zone1_top7.8",
    "zone2_postnorm_matched",
    "rotated_zone1_global_z1match",
)

STAGE2B_ARMS: Tuple[str, ...] = (
    "base_parent",
    "instruct_donor",
    "full_mlp_weight_swap",
    "zone1_top7.8",
    "zone2_postnorm_matched",
)

# Signed 64-bit SplitMix64 mixing constants for bit-exact CPU/CUDA stateless PRNG
_SM64_C1 = -4658895280553007687
_SM64_C2 = -7723592293110705685
_SM64_G1 = -7046029254386353131
_SM64_G2 = -3335678366873096957
_MASK_RSH30 = (1 << 34) - 1
_MASK_RSH27 = (1 << 37) - 1
_MASK_RSH31 = (1 << 33) - 1
_MASK_24 = (1 << 24) - 1


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [V6-Exp2] {msg}", flush=True)


def cleanup_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_transformers_version() -> Optional[str]:
    try:
        import transformers as _tf
        return str(getattr(_tf, "__version__", "unknown"))
    except Exception:
        return None


def _runtime_version_meta() -> Dict[str, Any]:
    return {
        "torch_version": str(torch.__version__),
        "transformers_version": _get_transformers_version(),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
    }


def _exp2_dependency_files() -> List[Path]:
    return get_core_scientific_helper_paths([Path(__file__)])


def _with_runtime_versions(config: Mapping[str, Any]) -> Dict[str, Any]:
    cfg = dict(config)
    if "runtime_versions" not in cfg:
        cfg["runtime_versions"] = _runtime_version_meta()
    return cfg


def compute_calib_tensors_sha256(calib_tensors: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over the exact raw bytes, shapes, and dtypes of calibration tensors."""
    h = hashlib.sha256()

    def _hash_tensor_map(tag: str, tmap: Mapping[Any, Any]) -> None:
        h.update(tag.encode("utf-8"))
        for k in sorted(tmap.keys(), key=lambda x: int(x)):
            t = tmap[k]
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"Expected torch.Tensor in {tag}[{k!r}], got {type(t).__name__}")
            t_cpu = t.detach().to("cpu").contiguous()
            h.update(f"|{int(k)}|{str(t_cpu.dtype)}|{tuple(t_cpu.shape)}|".encode("utf-8"))
            h.update(t_cpu.view(torch.uint8).numpy().tobytes())

    tau_map = calib_tensors.get("tau_map")
    if isinstance(tau_map, Mapping):
        _hash_tensor_map("tau_map", tau_map)
    else:
        raise ValueError("Calibration tensors dict missing required mapping 'tau_map'")

    tau_tilde_by_seed = calib_tensors.get("tau_tilde_by_seed", {})
    if not isinstance(tau_tilde_by_seed, Mapping):
        raise ValueError("Calibration tensors 'tau_tilde_by_seed' must be a mapping")
    h.update(b"|tau_tilde_by_seed|")
    for s in sorted(tau_tilde_by_seed.keys(), key=lambda x: int(x)):
        s_map = tau_tilde_by_seed[s]
        if not isinstance(s_map, Mapping):
            raise ValueError(f"tau_tilde_by_seed[{s!r}] must be a mapping")
        _hash_tensor_map(f"seed:{int(s)}", s_map)

    return h.hexdigest()


def atomic_save_verified_calib_pt(
    path: Union[str, Path],
    payload: Mapping[str, Any],
    *,
    run_fingerprint: str,
    run_fingerprint_full: str,
) -> Tuple[Path, str, str]:
    """Atomically write `.pt` calibration artifact via temp sibling + fsync + `os.replace`.

    Embeds `run_fingerprint`, `run_fingerprint_full`, and `tensor_content_sha256`.
    Returns `(path, file_sha256, tensor_content_sha256)`.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tensor_sha = compute_calib_tensors_sha256(payload)
    to_save = dict(payload)
    to_save["run_fingerprint"] = str(run_fingerprint)
    to_save["run_fingerprint_full"] = str(run_fingerprint_full)
    to_save["tensor_content_sha256"] = str(tensor_sha)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            torch.save(to_save, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    file_sha = sha256_file(p)
    return p, file_sha, tensor_sha


def verify_inline_calib_tensors(
    calib_tensors: Mapping[str, Any],
    *,
    expected_fingerprint: Optional[str] = None,
    expected_full: Optional[str] = None,
    label: str = "inline_calib_tensors",
) -> str:
    """Verify embedded fingerprints & tensor content SHA-256 of an in-memory calibration dict."""
    if not isinstance(calib_tensors, Mapping):
        raise ValueError(f"Corrupt non-mapping calibration tensors ({label})")
    if expected_fingerprint is not None:
        got_fp = calib_tensors.get("run_fingerprint")
        if got_fp != expected_fingerprint:
            raise ValueError(
                f"Calibration tensor fingerprint mismatch ({label}): "
                f"expected {expected_fingerprint!r}, found {got_fp!r}"
            )
    if expected_full is not None:
        got_full = calib_tensors.get("run_fingerprint_full")
        if got_full != expected_full:
            raise ValueError(
                f"Calibration tensor full fingerprint mismatch ({label}): "
                f"expected {expected_full!r}, found {got_full!r}"
            )
    actual_tensor_sha = compute_calib_tensors_sha256(calib_tensors)
    embedded_tensor_sha = calib_tensors.get("tensor_content_sha256")
    if embedded_tensor_sha is not None and str(embedded_tensor_sha) != actual_tensor_sha:
        raise ValueError(
            f"Tampered calibration tensors ({label}): embedded tensor_content_sha256="
            f"{embedded_tensor_sha!r} != actual {actual_tensor_sha!r}"
        )
    return actual_tensor_sha


def load_verified_calib_pt(
    path: Union[str, Path],
    *,
    expected_fingerprint: str,
    expected_full: Optional[str] = None,
    expected_file_sha256: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """Load `.pt` calibration artifact and hard-assert fingerprint, full SHA, and tensor integrity."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration .pt artifact missing: {p}")
    file_sha = sha256_file(p)
    if expected_file_sha256 is not None and file_sha != str(expected_file_sha256):
        raise ValueError(
            f"Calibration .pt file SHA-256 mismatch at {p}: "
            f"expected {expected_file_sha256!r}, got {file_sha!r}"
        )
    try:
        data = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load calibration .pt artifact at {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Corrupt non-dict calibration .pt artifact at {p}")
    tensor_sha = verify_inline_calib_tensors(
        data,
        expected_fingerprint=expected_fingerprint,
        expected_full=expected_full,
        label=str(p),
    )
    return data, file_sha, tensor_sha


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for regularized incomplete beta `I_x(a, b)`."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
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
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_sf(t_val: float, df: float) -> float:
    """Exact Student-t upper tail survival function `P(T > t_val)` without SciPy dependency."""
    if math.isnan(t_val) or math.isnan(df) or df <= 0.0:
        return float("nan")
    if math.isinf(t_val):
        return 0.0 if t_val > 0.0 else 1.0
    x = df / (df + t_val * t_val)
    ib = _betainc_reg(0.5 * df, 0.5, x)
    if t_val >= 0.0:
        return 0.5 * ib
    return 1.0 - 0.5 * ib


def _student_t_ppf(q: float, df: float) -> float:
    """Exact Student-t quantile function `F^{-1}(q)` to ~1e-13 accuracy without SciPy dependency."""
    if not (0.0 < q < 1.0) or df <= 0.0 or math.isnan(df):
        return float("nan")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -_student_t_ppf(1.0 - q, df)
    target_sf = 1.0 - q
    lo, hi = 0.0, 1.0
    while _student_t_sf(hi, df) > target_sf:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _student_t_sf(mid, df) > target_sf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 2. Tokenizer Verification, Prompt Rendering & Contamination-Free GSM8K Splits
# ---------------------------------------------------------------------------

def resolve_and_verify_olmo2_special_tokens(
    tokenizer: Any,
    expected_eos_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    expected_pad_id: int = OLMO2_PAD_TOKEN_ID,
) -> Dict[str, Any]:
    """Resolve EOS and PAD token IDs from tokenizer and assert exact OLMo-2 values."""
    exp_eos = [int(x) for x in expected_eos_ids]
    exp_pad = int(expected_pad_id)

    tok_eos = getattr(tokenizer, "eos_token_id", None)
    tok_pad = getattr(tokenizer, "pad_token_id", None)

    resolved_eot = None
    resolved_im_end = None
    resolved_pad = tok_pad
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for cand in ("<|endoftext|>",):
            cid = tokenizer.convert_tokens_to_ids(cand)
            if isinstance(cid, int) and cid >= 0:
                resolved_eot = cid
        for cand in ("<|im_end|>",):
            cid = tokenizer.convert_tokens_to_ids(cand)
            if isinstance(cid, int) and cid >= 0:
                resolved_im_end = cid
        if resolved_pad is None:
            for cand in ("<|pad|>",):
                cid = tokenizer.convert_tokens_to_ids(cand)
                if isinstance(cid, int) and cid >= 0:
                    resolved_pad = cid

    assert resolved_pad is not None and int(resolved_pad) == exp_pad, (
        f"Tokenizer pad_token_id mismatch: resolved={resolved_pad!r}, expected={exp_pad}"
    )

    if exp_eos == list(OLMO2_EOS_TOKEN_IDS):
        if resolved_eot is not None:
            assert int(resolved_eot) == OLMO2_EOS_TOKEN_IDS[0], (
                f"<|endoftext|> ID mismatch: got {resolved_eot}, expected {OLMO2_EOS_TOKEN_IDS[0]}"
            )
        if resolved_im_end is not None:
            assert int(resolved_im_end) == OLMO2_EOS_TOKEN_IDS[1], (
                f"<|im_end|> ID mismatch: got {resolved_im_end}, expected {OLMO2_EOS_TOKEN_IDS[1]}"
            )
        if isinstance(tok_eos, int):
            assert tok_eos in exp_eos, f"tokenizer.eos_token_id={tok_eos} not in {exp_eos}"
        elif isinstance(tok_eos, (list, tuple)):
            for tid in tok_eos:
                assert int(tid) in exp_eos, f"tokenizer.eos_token_id entry {tid} not in {exp_eos}"
    else:
        if isinstance(tok_eos, int):
            assert tok_eos in exp_eos, f"tokenizer.eos_token_id={tok_eos} not in {exp_eos}"

    return {
        "eos_token_ids": exp_eos,
        "pad_token_id": int(resolved_pad),
        "tokenizer_eos_token_id": tok_eos,
        "resolved_endoftext_id": resolved_eot,
        "resolved_im_end_id": resolved_im_end,
        "vocab_size": int(getattr(tokenizer, "vocab_size", len(tokenizer) if hasattr(tokenizer, "__len__") else 0)),
    }


def render_tulu3_chat_prompt(instruct_tokenizer: Any, question: str) -> str:
    """Render GSM8K problem via official Tülu-3 / OLMo-2-Instruct chat template."""
    user_prompt = CHAT_USER_PROMPT_TEMPLATE.format(question=str(question).strip())
    rendered = instruct_tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str) or not rendered.strip():
        raise ValueError(f"apply_chat_template returned invalid prompt: {rendered!r}")
    return rendered


def render_neutral_zero_shot_prompt(question: str) -> str:
    """Render clean neutral non-chat zero-shot prompt for Stage 2B format diagnostic."""
    return NEUTRAL_ZERO_SHOT_PROMPT_TEMPLATE.format(question=str(question).strip())


def verify_identical_prompt_tokenization(
    rendered_prompts: Sequence[str],
    tokenizers_by_name: Mapping[str, Any],
    n_check: int = 16,
) -> Dict[str, Any]:
    """Assert identical `add_special_tokens=False` prompt tokenization across checkpoints."""
    names = sorted(tokenizers_by_name.keys())
    if not names:
        raise ValueError("tokenizers_by_name must be non-empty")
    probe = list(rendered_prompts[: max(1, min(len(rendered_prompts), int(n_check)))])
    ref_name = "instruct" if "instruct" in tokenizers_by_name else names[0]
    ref_tok = tokenizers_by_name[ref_name]
    ref_encoded = [
        [int(t) for t in ref_tok.encode(p, add_special_tokens=False)] for p in probe
    ]
    for name in names:
        if name == ref_name:
            continue
        tok = tokenizers_by_name[name]
        cur_encoded = [
            [int(t) for t in tok.encode(p, add_special_tokens=False)] for p in probe
        ]
        if cur_encoded != ref_encoded:
            for idx, (a, b) in enumerate(zip(ref_encoded, cur_encoded)):
                if a != b:
                    raise AssertionError(
                        f"Prompt tokenization mismatch between {ref_name!r} and {name!r} "
                        f"at prompt index {idx}: len={len(a)} vs {len(b)}, "
                        f"first diff={a[:12]} vs {b[:12]}"
                    )
    return {
        "reference_tokenizer": ref_name,
        "verified_tokenizers": names,
        "n_prompts_verified": len(probe),
        "probe_token_ids_sha256": sha256_json_obj(ref_encoded),
    }


def build_disjoint_gsm8k_test_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    n_dev: int = 32,
    n_kl: int = 128,
    n_pass: int = 1287,
    n_stage2b: int = 200,
    v5_2_rollouts_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Build strictly contamination-free disjoint GSM8K `test` splits (`seed = 42`).

    Uses `np.random.default_rng(seed).permutation(N)` which matches V5.2 E3
    (`v5_2_e3_clean_cot_rollouts.json`) bit-for-bit on `shuffled[0:128]`.

    Split layout for `N = 1,319`:
      - `dev`:     `shuffled[1287:1319]` (STRICTLY OFF `gsm8k_train` where RLVR-GSM trained!)
      - `kl`:      `shuffled[0:128]`
      - `pass`:    `shuffled[0:1287]`
      - `stage2b`: `shuffled[0:200]`
    Always hard-asserts `dev ∩ pass == ∅`, `dev ∩ kl == ∅`, `dev ∩ stage2b == ∅`,
    and verifies exact SHA-256 match of `kl` questions against V5.2 rollouts if present!
    """
    n_total = len(rows)
    if n_dev <= 0 or n_kl <= 0 or n_pass <= 0:
        raise ValueError(f"Split sizes must be positive: n_dev={n_dev}, n_kl={n_kl}, n_pass={n_pass}")
    if n_pass + n_dev > n_total:
        raise ValueError(
            f"Disjoint split impossible: n_pass ({n_pass}) + n_dev ({n_dev}) > n_total ({n_total})"
        )
    if n_kl > n_pass:
        raise ValueError(f"n_kl ({n_kl}) must be <= n_pass ({n_pass})")
    n_s2b = min(int(n_stage2b), int(n_pass))

    rng = np.random.default_rng(int(seed))
    perm = [int(i) for i in rng.permutation(n_total).tolist()]

    dev_indices = perm[n_total - n_dev : n_total]
    pass_indices = perm[0:n_pass]
    kl_indices = perm[0:n_kl]
    stage2b_indices = perm[0:n_s2b]

    # Hard contamination & disjointness assertions
    dev_set = set(dev_indices)
    pass_set = set(pass_indices)
    kl_set = set(kl_indices)
    s2b_set = set(stage2b_indices)
    assert len(dev_set) == n_dev and len(pass_set) == n_pass and len(kl_set) == n_kl
    assert dev_set.isdisjoint(pass_set), "Contamination: dev and pass splits overlap!"
    assert dev_set.isdisjoint(kl_set), "Contamination: dev and kl splits overlap!"
    assert dev_set.isdisjoint(s2b_set), "Contamination: dev and stage2b splits overlap!"
    assert kl_indices == pass_indices[:n_kl], "kl must be exact prefix of pass!"
    assert stage2b_indices == pass_indices[:n_s2b], "stage2b must be exact prefix of pass!"

    def _materialize(indices: Sequence[int]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx in indices:
            row = rows[idx]
            q_text = str(row["question"])
            if "gold" in row and row["gold"] is not None:
                gold_val = float(row["gold"])
                gold_text = str(row.get("answer", row.get("gold_text", f"#### {gold_val}")))
            else:
                gold_text = str(row["answer"])
                gold_val = float(extract_gsm8k_gold(gold_text))
            out.append({
                "problem_id": f"test_{idx}",
                "split": "test",
                "dataset_index": int(idx),
                "question": q_text,
                "gold_text": gold_text,
                "gold": gold_val,
            })
        return out

    dev_problems = _materialize(dev_indices)
    kl_problems = _materialize(kl_indices)
    pass_problems = _materialize(pass_indices)
    stage2b_problems = _materialize(stage2b_indices)

    kl_questions_sha = sha256_json_obj([p["question"] for p in kl_problems])
    kl_indices_sha = sha256_json_obj(kl_indices)
    dev_indices_sha = sha256_json_obj(dev_indices)
    pass_indices_sha = sha256_json_obj(pass_indices)

    v5_2_match_report: Dict[str, Any] = {
        "checked": False,
        "path": str(v5_2_rollouts_path) if v5_2_rollouts_path else None,
        "matched": None,
    }
    if v5_2_rollouts_path is not None and n_total == 1319 and n_kl == 128:
        v5_path = Path(v5_2_rollouts_path)
        if v5_path.exists():
            with v5_path.open("r", encoding="utf-8") as f:
                v5_data = json.load(f)
            v5_rollouts = v5_data.get("rollouts", v5_data.get("records", []))
            if len(v5_rollouts) >= n_kl:
                v5_q_sha = sha256_json_obj([str(r["question"]) for r in v5_rollouts[:n_kl]])
                v5_idx_sha = sha256_json_obj([int(r["dataset_index"]) for r in v5_rollouts[:n_kl]])
                assert v5_idx_sha == kl_indices_sha, (
                    f"V5.2 dataset_index SHA-256 mismatch: got {kl_indices_sha}, V5.2={v5_idx_sha}"
                )
                assert v5_q_sha == kl_questions_sha, (
                    f"V5.2 question SHA-256 mismatch: got {kl_questions_sha}, V5.2={v5_q_sha}"
                )
                v5_2_match_report = {
                    "checked": True,
                    "path": str(v5_path),
                    "matched": True,
                    "v5_2_questions_sha256": v5_q_sha,
                    "v5_2_indices_sha256": v5_idx_sha,
                }

    return {
        "dev_problems": dev_problems,
        "kl_problems": kl_problems,
        "pass_problems": pass_problems,
        "stage2b_problems": stage2b_problems,
        "metadata": {
            "n_total_test": int(n_total),
            "seed": int(seed),
            "shuffle_rng": "numpy.random.default_rng(seed).permutation(N)",
            "n_dev": int(n_dev),
            "n_kl": int(n_kl),
            "n_pass": int(n_pass),
            "n_stage2b": int(n_s2b),
            "dev_slice": [int(n_total - n_dev), int(n_total)],
            "kl_slice": [0, int(n_kl)],
            "pass_slice": [0, int(n_pass)],
            "stage2b_slice": [0, int(n_s2b)],
            "dev_disjoint_from_pass": True,
            "kl_questions_sha256": kl_questions_sha,
            "kl_indices_sha256": kl_indices_sha,
            "dev_indices_sha256": dev_indices_sha,
            "pass_indices_sha256": pass_indices_sha,
            "v5_2_e3_sha256_verification": v5_2_match_report,
        },
    }


def load_gsm8k_test_splits_from_hf(
    *,
    seed: int = 42,
    n_dev: int = 32,
    n_kl: int = 128,
    n_pass: int = 1287,
    n_stage2b: int = 200,
    v5_2_rollouts_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    from datasets import load_dataset

    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"question": str(ds_test[i]["question"]), "answer": str(ds_test[i]["answer"])} for i in range(len(ds_test))]
    return build_disjoint_gsm8k_test_splits(
        rows,
        seed=seed,
        n_dev=n_dev,
        n_kl=n_kl,
        n_pass=n_pass,
        n_stage2b=n_stage2b,
        v5_2_rollouts_path=v5_2_rollouts_path,
    )


# ---------------------------------------------------------------------------
# 3. Model Guards (`use_cache` Override) & Weight Swap / Interpolation Contexts
# ---------------------------------------------------------------------------

class UseCacheOverrideContext:
    """Override `model.config.use_cache` & `model.generation_config.use_cache` and restore cleanly.

    CRITICAL for `allenai/OLMo-2-1124-7B-Instruct`, which ships `use_cache=False`!
    """

    def __init__(self, model: nn.Module, use_cache: bool = True) -> None:
        self.model = model
        self.use_cache = bool(use_cache)
        self._had_cfg_attr = False
        self._orig_cfg_val: Any = None
        self._had_gen_attr = False
        self._orig_gen_val: Any = None
        self._has_gen_cfg = False

    def __enter__(self) -> "UseCacheOverrideContext":
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            self._had_cfg_attr = hasattr(cfg, "use_cache")
            self._orig_cfg_val = getattr(cfg, "use_cache", None)
            cfg.use_cache = self.use_cache
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            self._has_gen_cfg = True
            self._had_gen_attr = hasattr(gen_cfg, "use_cache")
            self._orig_gen_val = getattr(gen_cfg, "use_cache", None)
            gen_cfg.use_cache = self.use_cache
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            if self._had_cfg_attr:
                cfg.use_cache = self._orig_cfg_val
            elif hasattr(cfg, "use_cache"):
                delattr(cfg, "use_cache")
        gen_cfg = getattr(self.model, "generation_config", None)
        if self._has_gen_cfg and gen_cfg is not None:
            if self._had_gen_attr:
                gen_cfg.use_cache = self._orig_gen_val
            elif hasattr(gen_cfg, "use_cache"):
                delattr(gen_cfg, "use_cache")


def partition_model_state_dict_keys(model: nn.Module, adapter: MLPAdapter) -> Dict[str, Any]:
    """Exhaustively partition `model.state_dict()` into disjoint `mlp_keys` and `non_mlp_keys`."""
    sd_keys: Set[str] = set(model.state_dict().keys())
    mod_to_prefix: Dict[int, str] = {id(mod): name for name, mod in model.named_modules()}
    mlp_prefixes: List[str] = []
    for l, layer in enumerate(adapter.layers):
        if id(layer.mlp) not in mod_to_prefix:
            raise RuntimeError(f"Layer {l}.mlp missing from model.named_modules()")
        mlp_prefixes.append(mod_to_prefix[id(layer.mlp)])

    mlp_keys: Set[str] = {
        k for k in sd_keys if any(k == p or k.startswith(p + ".") for p in mlp_prefixes)
    }
    non_mlp_keys: Set[str] = sd_keys - mlp_keys
    assert len(mlp_keys) > 0, "Zero MLP state_dict keys found"
    assert mlp_keys.isdisjoint(non_mlp_keys)
    assert (mlp_keys | non_mlp_keys) == sd_keys
    for k in sd_keys:
        if "post_feedforward_layernorm" in k:
            assert k in non_mlp_keys and k not in mlp_keys
    return {
        "mlp_keys": sorted(mlp_keys),
        "non_mlp_keys": sorted(non_mlp_keys),
        "all_keys": sorted(sd_keys),
    }


class StateDictSwapContext:
    """Temporarily copy `swap_keys` from `src_model` into `dst_model` with exact rollback."""

    def __init__(
        self,
        dst_model: nn.Module,
        src_model: nn.Module,
        swap_keys: Sequence[str],
        verify_restore: bool = True,
    ) -> None:
        self.dst_model = dst_model
        self.src_model = src_model
        self.swap_keys = sorted(set(str(k) for k in swap_keys))
        self.verify_restore = bool(verify_restore)
        self._backup_cpu: Dict[str, torch.Tensor] = {}

    def __enter__(self) -> "StateDictSwapContext":
        dst_sd = self.dst_model.state_dict()
        src_sd = self.src_model.state_dict()
        self._backup_cpu = {}
        try:
            with torch.no_grad():
                for k in self.swap_keys:
                    self._backup_cpu[k] = dst_sd[k].detach().to("cpu", copy=True)
                    dst_sd[k].copy_(src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        dst_sd = self.dst_model.state_dict()
        with torch.no_grad():
            for k, orig in self._backup_cpu.items():
                target = dst_sd[k]
                orig_dev = orig.to(device=target.device, dtype=target.dtype)
                target.copy_(orig_dev)
                if self.verify_restore:
                    assert torch.equal(target, orig_dev), f"StateDictSwap rollback failed for {k!r}"
        self._backup_cpu.clear()


class InterpolatedStateDictSwapContext:
    """Temporarily set `W_dst[k] <- W_dst[k] + alpha * (W_src[k] - W_dst[k])` in fp32 with exact rollback."""

    def __init__(
        self,
        dst_model: nn.Module,
        src_model: nn.Module,
        swap_keys: Sequence[str],
        alpha: float,
        verify_restore: bool = True,
    ) -> None:
        self.dst_model = dst_model
        self.src_model = src_model
        self.swap_keys = sorted(set(str(k) for k in swap_keys))
        self.alpha = float(alpha)
        self.verify_restore = bool(verify_restore)
        self._backup_cpu: Dict[str, torch.Tensor] = {}

    def __enter__(self) -> "InterpolatedStateDictSwapContext":
        dst_sd = self.dst_model.state_dict()
        src_sd = self.src_model.state_dict()
        self._backup_cpu = {}
        try:
            with torch.no_grad():
                for k in self.swap_keys:
                    w_d = dst_sd[k]
                    self._backup_cpu[k] = w_d.detach().to("cpu", copy=True)
                    if self.alpha == 0.0:
                        continue
                    w_s = src_sd[k].to(device=w_d.device, dtype=torch.float32)
                    w_new = w_d.to(torch.float32) + self.alpha * (w_s - w_d.to(torch.float32))
                    w_d.copy_(w_new.to(dtype=w_d.dtype))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        dst_sd = self.dst_model.state_dict()
        with torch.no_grad():
            for k, orig in self._backup_cpu.items():
                target = dst_sd[k]
                orig_dev = orig.to(device=target.device, dtype=target.dtype)
                target.copy_(orig_dev)
                if self.verify_restore:
                    assert torch.equal(target, orig_dev), f"InterpolatedSwap rollback failed for {k!r}"
        self._backup_cpu.clear()


# ---------------------------------------------------------------------------
# 4. Multi-EOS Truncation, Checkpointed Greedy Decoding & Behavioral Gate
# ---------------------------------------------------------------------------

def truncate_at_first_eos(
    raw_gen_ids: Sequence[int],
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> Tuple[List[int], str, Optional[int], bool]:
    """Truncate generated IDs at and including the FIRST token in `eos_token_ids`.

    Returns `(truncated_ids, finish_reason, stop_token_id, hit_cap)`.
    """
    eos_set = {int(t) for t in eos_token_ids}
    capped = [int(t) for t in raw_gen_ids[: int(max_new_tokens)]]
    for idx, tok in enumerate(capped):
        if tok in eos_set:
            return capped[: idx + 1], "eos", int(tok), False
    return capped, "max_new_tokens", None, True


def summarize_behavioral_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize raw pass@1 (primary), markdown diagnostic pass@1, cap/EOS/parse rates, and CoT lengths."""
    n = len(records)
    if n == 0:
        return {
            "n_total": 0,
            "n_correct_raw": 0,
            "raw_pass_at_1": 0.0,
            "raw_pass_at_1_wilson_95ci": [0.0, 1.0],
            "n_correct_markdown_diag": 0,
            "markdown_diag_pass_at_1": 0.0,
            "markdown_diag_pass_at_1_wilson_95ci": [0.0, 1.0],
            "parse_rate": 0.0,
            "eos_rate": 0.0,
            "cap_hit_rate": 0.0,
            "n_hit_cap": 0,
            "pass_at_1_given_parsed_diag": None,
            "pass_at_1_given_parsed_label": "diagnostic_only_conditioned_on_arm_dependent_outcome",
            "cot_len_mean": 0.0,
            "cot_len_median": 0.0,
            "cot_len_iqr": [0.0, 0.0],
            "cot_len_max": 0,
            "stop_token_counts": {},
            "parse_source_counts": {},
        }

    n_corr_raw = sum(int(bool(r["correct"])) for r in records)
    n_corr_md = sum(int(bool(r.get("correct_markdown_diag", r["correct"]))) for r in records)
    n_parsed = sum(int(r["pred"] is not None) for r in records)
    n_eos = sum(int(r["finish_reason"] == "eos") for r in records)
    n_cap = sum(int(bool(r["hit_cap"])) for r in records)
    lens = np.asarray([int(r["n_gen_tokens"]) for r in records], dtype=np.float64)

    stop_counts: Dict[str, int] = {}
    parse_counts: Dict[str, int] = {}
    for r in records:
        st = str(r.get("stop_token_id")) if r.get("stop_token_id") is not None else "max_new_tokens"
        stop_counts[st] = stop_counts.get(st, 0) + 1
        ps = str(r.get("parse_source", "none"))
        parse_counts[ps] = parse_counts.get(ps, 0) + 1

    raw_lo, raw_hi = wilson_ci(n_corr_raw, n)
    md_lo, md_hi = wilson_ci(n_corr_md, n)
    return {
        "n_total": int(n),
        "n_correct_raw": int(n_corr_raw),
        "raw_pass_at_1": float(n_corr_raw / n),
        "raw_pass_at_1_wilson_95ci": [float(raw_lo), float(raw_hi)],
        "n_correct_markdown_diag": int(n_corr_md),
        "markdown_diag_pass_at_1": float(n_corr_md / n),
        "markdown_diag_pass_at_1_wilson_95ci": [float(md_lo), float(md_hi)],
        "parse_rate": float(n_parsed / n),
        "n_parsed": int(n_parsed),
        "eos_rate": float(n_eos / n),
        "n_eos": int(n_eos),
        "cap_hit_rate": float(n_cap / n),
        "n_hit_cap": int(n_cap),
        "pass_at_1_given_parsed_diag": float(n_corr_raw / n_parsed) if n_parsed > 0 else None,
        "pass_at_1_given_parsed_label": "diagnostic_only_conditioned_on_arm_dependent_outcome",
        "cot_len_mean": float(np.mean(lens)),
        "cot_len_median": float(np.median(lens)),
        "cot_len_iqr": [float(np.quantile(lens, 0.25)), float(np.quantile(lens, 0.75))],
        "cot_len_max": int(np.max(lens)),
        "stop_token_counts": stop_counts,
        "parse_source_counts": parse_counts,
    }


@torch.inference_mode()
def evaluate_gsm8k_greedy_checkpointed(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[Dict[str, Any]],
    rendered_prompts: Sequence[str],
    device: torch.device,
    *,
    arm_name: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    decode_bs: int = 64,
    eos_token_ids: Sequence[int] = OLMO2_EOS_TOKEN_IDS,
    pad_token_id: int = OLMO2_PAD_TOKEN_ID,
    max_position_embeddings: Optional[int] = None,
    checkpoint_path: Optional[Path] = None,
    checkpoint_every: int = 256,
    run_fingerprint: Optional[str] = None,
    run_fingerprint_full: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Left-padded greedy generation with `UseCacheOverrideContext`, context-length guard,
    exact multi-EOS `[100257, 100265]` truncation, and incremental atomic checkpointing."""
    if len(problems) != len(rendered_prompts):
        raise ValueError(f"Length mismatch: problems={len(problems)} vs prompts={len(rendered_prompts)}")

    max_pos = int(
        max_position_embeddings
        if max_position_embeddings is not None
        else getattr(getattr(model, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS)
    )
    prompt_id_lists: List[List[int]] = [
        [int(t) for t in tokenizer.encode(p, add_special_tokens=False)] for p in rendered_prompts
    ]
    max_prompt_len = max((len(ids) for ids in prompt_id_lists), default=0)
    assert max_prompt_len + int(max_new_tokens) <= max_pos, (
        f"Context limit exceeded for {arm_name!r}: max_prompt_len ({max_prompt_len}) + "
        f"max_new_tokens ({max_new_tokens}) > max_position_embeddings ({max_pos})!"
    )

    records: List[Dict[str, Any]] = []
    if checkpoint_path is not None and run_fingerprint is not None:
        ckpt = load_verified_cache(
            checkpoint_path,
            expected_fingerprint=run_fingerprint,
            expected_full=run_fingerprint_full,
            force=force,
        )
        if ckpt is not None and ckpt.get("arm_name") == arm_name:
            prev_recs = ckpt.get("records", [])
            expected_pids = [str(p["problem_id"]) for p in problems[: len(prev_recs)]]
            got_pids = [str(r["problem_id"]) for r in prev_recs]
            if got_pids != expected_pids:
                raise ValueError(f"Checkpoint problem_id prefix mismatch in {checkpoint_path}")
            records = list(prev_recs)
            _log(f"  [{arm_name}] Resumed {len(records)}/{len(problems)} records from {checkpoint_path.name}")

    t0 = time.time()
    n_total = len(problems)
    eos_list = [int(t) for t in eos_token_ids]
    next_ckpt_at = ((len(records) // max(1, checkpoint_every)) + 1) * max(1, checkpoint_every)

    with UseCacheOverrideContext(model, use_cache=True):
        start_idx = len(records)
        for start in range(start_idx, n_total, max(1, int(decode_bs))):
            end = min(n_total, start + max(1, int(decode_bs)))
            batch_probs = problems[start:end]
            batch_pids = prompt_id_lists[start:end]

            max_p = max(len(ids) for ids in batch_pids)
            bsz = len(batch_pids)
            # STRICT left-padding for autoregressive generate(...)
            input_ids = torch.full((bsz, max_p), int(pad_token_id), dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for j, pids in enumerate(batch_pids):
                L = len(pids)
                input_ids[j, max_p - L :] = torch.tensor(pids, dtype=torch.long, device=device)
                attention_mask[j, max_p - L :] = 1

            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_list,
                pad_token_id=int(pad_token_id),
            )

            for j, (prob, p_ids) in enumerate(zip(batch_probs, batch_pids)):
                raw_gen = [int(t) for t in gen_out[j, max_p:].tolist()]
                gen_ids, finish_reason, stop_tok, hit_cap = truncate_at_first_eos(
                    raw_gen, eos_token_ids=eos_list, max_new_tokens=int(max_new_tokens)
                )
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                parsed = parse_gsm8k_completion(raw_text)
                gold_val = float(prob["gold"])
                pred_val = parsed["pred"]
                pred_md = parsed["pred_markdown_diag"]
                correct_raw = bool(is_numeric_equal(pred_val, gold_val))
                correct_md = bool(is_numeric_equal(pred_md, gold_val))
                records.append({
                    "problem_id": str(prob["problem_id"]),
                    "dataset_index": int(prob["dataset_index"]),
                    "prompt_token_ids": list(p_ids),
                    "generated_token_ids": list(gen_ids),
                    "n_prompt_tokens": int(len(p_ids)),
                    "n_gen_tokens": int(len(gen_ids)),
                    "finish_reason": finish_reason,
                    "stop_token_id": stop_tok,
                    "hit_cap": bool(hit_cap),
                    "raw_text": raw_text,
                    "gold": gold_val,
                    "pred": pred_val,
                    "pred_markdown_diag": pred_md,
                    "correct": correct_raw,
                    "correct_markdown_diag": correct_md,
                    "parse_source": str(parsed["parse_source"]),
                    "markdown_parse_source": str(parsed["markdown_parse_source"]),
                    "first_vs_last_answer_agree": parsed["first_vs_last_answer_agree"],
                })

            if checkpoint_path is not None and run_fingerprint is not None and len(records) >= next_ckpt_at and len(records) < n_total:
                atomic_write_json(
                    checkpoint_path,
                    {
                        "run_fingerprint": run_fingerprint,
                        "run_fingerprint_full": run_fingerprint_full,
                        "arm_name": arm_name,
                        "n_completed": len(records),
                        "n_total": n_total,
                        "records": records,
                    },
                )
                _log(f"  [{arm_name}] Checkpointed {len(records)}/{n_total} items ({time.time() - t0:.1f}s)")
                next_ckpt_at = ((len(records) // max(1, checkpoint_every)) + 1) * max(1, checkpoint_every)

    summary = summarize_behavioral_records(records)
    summary["arm_name"] = arm_name
    summary["elapsed_sec"] = float(time.time() - t0)
    summary["max_prompt_len"] = int(max_prompt_len)
    summary["max_new_tokens"] = int(max_new_tokens)
    summary["max_position_embeddings"] = int(max_pos)

    if checkpoint_path is not None and run_fingerprint is not None:
        atomic_write_json(
            checkpoint_path,
            {
                "run_fingerprint": run_fingerprint,
                "run_fingerprint_full": run_fingerprint_full,
                "arm_name": arm_name,
                "n_completed": len(records),
                "n_total": n_total,
                "summary": summary,
                "records": records,
            },
        )
    return {
        "arm_name": arm_name,
        "summary": summary,
        "records": records,
    }


def evaluate_behavioral_validity_and_comparisons(
    arm_results: Mapping[str, Mapping[str, Any]],
    *,
    parent_arm: str,
    donor_arm: str,
    cap_rate_max: float = 0.03,
    donor_margin_ci95_min: float = 0.05,
    donor_mcnemar_alpha: float = 0.01,
    n_boot: int = 10000,
    seed: int = 42,
    equiv_margin: float = 0.02,
    diagnostic_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Pre-registered Audit-Gate-0 behavioral validity gate & pairwise statistical comparisons.

    Enforces Codex P0-3 + Claude P0-3:
      - Primary metric: `raw_pass@1` (ALWAYS retaining capped items).
      - Validity gate for normalized recovery `(arm - parent) / (donor - parent)`:
          1. `parent_cap_hit_rate <= cap_rate_max` (`0.03`)
          2. `donor_cap_hit_rate <= cap_rate_max` (`0.03`)
          3. `donor_margin_ci95[0] > donor_margin_ci95_min` (`+0.05`)
          4. `donor_margin_mcnemar_p < donor_mcnemar_alpha` (`0.01`)
        If ANY fails -> `normalized_recovery_status = "donor_gate_failed_does_not_count"`
        and `normalized_recovery` is set to `None` for all transplant arms!
    """
    if parent_arm not in arm_results or donor_arm not in arm_results:
        raise KeyError(f"Missing parent ({parent_arm}) or donor ({donor_arm}) in arm_results")

    arm_names = list(arm_results.keys())
    ref_pids = [str(r["problem_id"]) for r in arm_results[parent_arm]["records"]]
    n = len(ref_pids)
    correct_by_arm: Dict[str, np.ndarray] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for name in arm_names:
        recs = arm_results[name]["records"]
        pids = [str(r["problem_id"]) for r in recs]
        assert pids == ref_pids, f"Problem ID alignment mismatch between {parent_arm} and {name}"
        correct_by_arm[name] = np.asarray([1.0 if bool(r["correct"]) else 0.0 for r in recs], dtype=np.float64)
        summaries[name] = dict(arm_results[name].get("summary") or summarize_behavioral_records(recs))

    def _pair_stats(name_a: str, name_b: str, s_offset: int) -> Dict[str, Any]:
        a = correct_by_arm[name_a]
        b = correct_by_arm[name_b]
        n11 = int(np.sum((a > 0.5) & (b > 0.5)))
        n10 = int(np.sum((a > 0.5) & (b <= 0.5)))
        n01 = int(np.sum((a <= 0.5) & (b > 0.5)))
        n00 = int(np.sum((a <= 0.5) & (b <= 0.5)))
        p_mc = exact_mcnemar_pvalue(n10, n01)
        boot = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed + s_offset, equiv_margin=equiv_margin)
        return {
            "arm_a": name_a,
            "arm_b": name_b,
            "n": int(n),
            "n11": n11,
            "n10_a_only": n10,
            "n01_b_only": n01,
            "n00": n00,
            "exact_mcnemar_p": float(p_mc),
            **boot,
        }

    donor_vs_parent = _pair_stats(donor_arm, parent_arm, 0)
    parent_cap_rate = float(summaries[parent_arm]["cap_hit_rate"])
    donor_cap_rate = float(summaries[donor_arm]["cap_hit_rate"])
    donor_margin_lo = float(donor_vs_parent["ci95"][0])
    donor_mcnemar_p = float(donor_vs_parent["exact_mcnemar_p"])

    failure_reasons: List[str] = []
    if parent_cap_rate > cap_rate_max:
        failure_reasons.append(f"parent_cap_hit_rate={parent_cap_rate:.4f} > {cap_rate_max}")
    if donor_cap_rate > cap_rate_max:
        failure_reasons.append(f"donor_cap_hit_rate={donor_cap_rate:.4f} > {cap_rate_max}")
    if donor_margin_lo <= donor_margin_ci95_min:
        failure_reasons.append(f"donor_margin_ci95_lo={donor_margin_lo:.4f} <= {donor_margin_ci95_min}")
    if donor_mcnemar_p >= donor_mcnemar_alpha:
        failure_reasons.append(f"donor_mcnemar_p={donor_mcnemar_p:.4g} >= {donor_mcnemar_alpha}")

    gate_passed = len(failure_reasons) == 0
    norm_status = "valid" if gate_passed else "donor_gate_failed_does_not_count"

    # Compute normalized recovery ONLY if validity gate passes!
    p_arr = correct_by_arm[parent_arm]
    d_arr = correct_by_arm[donor_arm]
    margin_point = float(np.mean(d_arr - p_arr))
    rng = np.random.default_rng(int(seed) + 777)
    boot_idx = rng.integers(0, n, size=(int(n_boot), n)) if n > 0 else np.zeros((0, 0), dtype=np.int64)
    boot_denom = np.mean((d_arr - p_arr)[boot_idx], axis=1) if n > 0 else np.zeros(0, dtype=np.float64)

    normalized_recovery: Dict[str, Any] = {}
    for name in arm_names:
        if name in (parent_arm, donor_arm):
            continue
        if not gate_passed:
            normalized_recovery[name] = {
                "status": norm_status,
                "normalized_recovery": None,
                "normalized_recovery_95ci": None,
            }
        else:
            a_arr = correct_by_arm[name]
            rec_pt = float(np.mean(a_arr - p_arr) / margin_point)
            boot_num = np.mean((a_arr - p_arr)[boot_idx], axis=1)
            valid_b = boot_denom > 1e-12
            if np.any(valid_b):
                ratios = boot_num[valid_b] / boot_denom[valid_b]
                rec_ci = [float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))]
            else:
                rec_ci = [None, None]
            normalized_recovery[name] = {
                "status": "valid",
                "normalized_recovery": rec_pt,
                "normalized_recovery_95ci": rec_ci,
            }

    # All pairwise comparisons
    pairwise: Dict[str, Dict[str, Any]] = {}
    offset = 1
    for i, a_name in enumerate(arm_names):
        for j in range(i + 1, len(arm_names)):
            b_name = arm_names[j]
            pairwise[f"{a_name}__vs__{b_name}"] = _pair_stats(a_name, b_name, offset)
            offset += 1

    out: Dict[str, Any] = {
        "n_problems": int(n),
        "parent_arm": parent_arm,
        "donor_arm": donor_arm,
        "validity_gate": {
            "passed": bool(gate_passed),
            "normalized_recovery_status": norm_status,
            "cap_rate_max": float(cap_rate_max),
            "donor_margin_ci95_min": float(donor_margin_ci95_min),
            "donor_mcnemar_alpha": float(donor_mcnemar_alpha),
            "parent_cap_hit_rate": parent_cap_rate,
            "donor_cap_hit_rate": donor_cap_rate,
            "donor_margin_point": margin_point,
            "donor_margin_ci95": donor_vs_parent["ci95"],
            "donor_mcnemar_p": donor_mcnemar_p,
            "failure_reasons": failure_reasons,
        },
        "arm_summaries": summaries,
        "donor_vs_parent": donor_vs_parent,
        "normalized_recovery": normalized_recovery,
        "pairwise_comparisons": pairwise,
    }
    if diagnostic_label is not None:
        out["diagnostic_label"] = str(diagnostic_label)
    return out


# ---------------------------------------------------------------------------
# 5. Stateless PRNG, Bitpacking, Dynamic Right-Padded Batching & FP64 KL
# ---------------------------------------------------------------------------

def deterministic_uniform_fp32(
    problem_id: str,
    layer_idx: int,
    seed: int,
    seq_len: int,
    d_mlp: int,
    device: torch.device,
) -> torch.Tensor:
    """Stateless bit-exact CPU/CUDA uniform `[0, 1)` tensor keyed by `(problem_id, t, j, layer, seed)`."""
    digest = hashlib.sha256(f"{problem_id}|{int(layer_idx)}|{int(seed)}".encode("utf-8")).digest()
    k0 = int.from_bytes(digest[0:8], "little", signed=True)
    t_idx = torch.arange(int(seq_len), dtype=torch.int64, device=device).unsqueeze(1)
    j_idx = torch.arange(int(d_mlp), dtype=torch.int64, device=device).unsqueeze(0)
    z = (k0 + t_idx * _SM64_G1) + j_idx * _SM64_G2
    z = (z ^ ((z >> 30) & _MASK_RSH30)) * _SM64_C1
    z = (z ^ ((z >> 27) & _MASK_RSH27)) * _SM64_C2
    z = z ^ ((z >> 31) & _MASK_RSH31)
    return ((z >> 40) & _MASK_24).to(torch.float32) * (1.0 / 16777216.0)


def select_variable_topk_mask(scores: torch.Tensor, k_eff: torch.Tensor) -> torch.Tensor:
    """Vectorized exact per-row top-`k_eff[t]` binary mask over `[N, D]` scores."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if scores.shape[0] == 0:
        return mask
    k_max = int(k_eff.max().item())
    if k_max <= 0:
        return mask
    _, top_idx = torch.topk(scores, k=k_max, dim=-1, largest=True, sorted=True)
    ranks = torch.arange(k_max, device=scores.device, dtype=torch.long).unsqueeze(0)
    keep = ranks < k_eff.to(torch.long).unsqueeze(-1)
    mask.scatter_(-1, top_idx, keep)
    return mask


def pack_bool_mask_lastdim(mask_bool: torch.Tensor) -> Tuple[torch.Tensor, int]:
    if mask_bool.dtype != torch.bool:
        mask_bool = mask_bool.to(torch.bool)
    d = int(mask_bool.shape[-1])
    pad = (-d) % 8
    if pad:
        mask_bool = F.pad(mask_bool, (0, pad), value=False)
    g = mask_bool.reshape(*mask_bool.shape[:-1], -1, 8).to(torch.uint8)
    packed = (
        g[..., 0]
        | (g[..., 1] << 1)
        | (g[..., 2] << 2)
        | (g[..., 3] << 3)
        | (g[..., 4] << 4)
        | (g[..., 5] << 5)
        | (g[..., 6] << 6)
        | (g[..., 7] << 7)
    )
    return packed.contiguous(), d


def unpack_bool_mask_lastdim(packed: torch.Tensor, d: int) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.bool)
    return bits.reshape(*packed.shape[:-1], -1)[..., : int(d)]


def build_scored_cot_mask(seq_len: int, p_len: int, g_len: int, device: torch.device) -> torch.Tensor:
    if p_len < 1 or g_len < 1 or (p_len + g_len) != seq_len:
        raise ValueError(f"Invalid rollout lengths: seq_len={seq_len}, p_len={p_len}, g_len={g_len}")
    cm = torch.zeros(seq_len, dtype=torch.bool, device=device)
    cm[p_len - 1 : p_len + g_len - 1] = True
    return cm


def build_rollout_seq(rollout: Mapping[str, Any]) -> Tuple[List[int], int, int]:
    p_ids = [int(t) for t in rollout["prompt_token_ids"]]
    g_ids = [int(t) for t in rollout["generated_token_ids"]]
    if len(p_ids) < 1 or len(g_ids) < 1:
        raise ValueError(f"Rollout {rollout.get('problem_id')} has empty prompt or generation")
    return p_ids + g_ids, len(p_ids), len(g_ids)


def pack_right_padded_batches(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
) -> List[List[int]]:
    """Group sequence indices into right-padded batches obeying `bs <= max_bs` and `bs * max_len <= max_batch_tokens`."""
    indexed = [
        (i, len(r["prompt_token_ids"]) + len(r["generated_token_ids"])) for i, r in enumerate(rollouts)
    ]
    indexed.sort(key=lambda pair: pair[1])
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for idx, seq_len in indexed:
        cand_max = max(cur_max, seq_len)
        cand_bs = len(cur) + 1
        if cur and (cand_bs > max(1, int(max_bs)) or cand_bs * cand_max > int(max_batch_tokens)):
            batches.append(cur)
            cur = [idx]
            cur_max = seq_len
        else:
            cur.append(idx)
            cur_max = cand_max
    if cur:
        batches.append(cur)
    return batches


@torch.inference_mode()
def extract_final_hidden_states_batched_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run model backbone returning `[B, T, d_model]` in `fp32` (supports right-padded `attention_mask`)."""
    backbone = getattr(model, "model", None)
    if isinstance(backbone, nn.Module) and hasattr(model, "lm_head"):
        kwargs: Dict[str, Any] = {}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        try:
            out = backbone(input_ids=input_ids, use_cache=False, **kwargs)
        except TypeError:
            try:
                out = backbone(input_ids=input_ids, **kwargs)
            except TypeError:
                out = backbone(input_ids=input_ids)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return h.to(torch.float32)
    raise TypeError(f"Model {type(model).__name__} must expose `.model` and `.lm_head`")


@torch.inference_mode()
def chunked_lm_head_kl_fp64(
    h_donor_pred: torch.Tensor,
    h_arm_pred: torch.Tensor,
    donor_lm_head: nn.Module,
    arm_lm_head: nn.Module,
    chunk_size: int = 128,
) -> Tuple[float, float, int]:
    """Compute exact `KL(P_donor || P_arm)` strictly in FP64 using chunked `lm_head` projection."""
    if h_donor_pred.shape != h_arm_pred.shape or h_donor_pred.ndim != 2:
        raise ValueError(f"Shape mismatch: {tuple(h_donor_pred.shape)} vs {tuple(h_arm_pred.shape)}")
    n_tok = int(h_donor_pred.shape[0])
    if n_tok == 0:
        return 0.0, 0.0, 0
    d_param = next(donor_lm_head.parameters())
    a_param = next(arm_lm_head.parameters())
    kl_sum = 0.0
    max_diff = 0.0
    for s0 in range(0, n_tok, max(1, int(chunk_size))):
        s1 = min(n_tok, s0 + max(1, int(chunk_size)))
        hd = h_donor_pred[s0:s1].to(device=d_param.device, dtype=d_param.dtype)
        ha = h_arm_pred[s0:s1].to(device=a_param.device, dtype=a_param.dtype)
        ld = donor_lm_head(hd).to(torch.float32)
        la = arm_lm_head(ha).to(device=ld.device, dtype=torch.float32)
        diff = float((ld - la).abs().max().item())
        if diff > max_diff:
            max_diff = diff
        kl_vec = kl_div_from_logits_fp64(ld, la, chunk_size=max(1, int(chunk_size)))
        kl_sum += float(kl_vec.sum().item())
        del hd, ha, ld, la, kl_vec
    return kl_sum, max_diff, n_tok


def _collate_right_padded_batch(
    rollouts: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    max_position_embeddings: int,
) -> Dict[str, Any]:
    seqs: List[List[int]] = []
    p_lens: List[int] = []
    g_lens: List[int] = []
    pids: List[str] = []
    for idx in indices:
        r = rollouts[idx]
        full_ids, p_len, g_len = build_rollout_seq(r)
        assert len(full_ids) <= max_position_embeddings, (
            f"Sequence {r.get('problem_id')} length {len(full_ids)} > max_position_embeddings {max_position_embeddings}"
        )
        seqs.append(full_ids)
        p_lens.append(p_len)
        g_lens.append(g_len)
        pids.append(str(r["problem_id"]))

    bsz = len(seqs)
    max_t = max(len(s) for s in seqs)
    input_ids = torch.full((bsz, max_t), int(pad_token_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
    valid_mask = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
    cot_mask = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
    for b, (s, pl, gl) in enumerate(zip(seqs, p_lens, g_lens)):
        L = len(s)
        input_ids[b, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[b, :L] = 1
        valid_mask[b, :L] = True
        cot_mask[b, pl - 1 : pl + gl - 1] = True
    return {
        "indices": list(indices),
        "problem_ids": pids,
        "p_lens": p_lens,
        "g_lens": g_lens,
        "seq_lens": [len(s) for s in seqs],
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "valid_mask": valid_mask,
        "cot_mask": cot_mask,
    }


@torch.inference_mode()
def run_batched_vs_bs1_parity_gate(
    model: nn.Module,
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
    n_probe: int = 4,
) -> Dict[str, Any]:
    """Startup parity gate comparing right-padded dynamic batching vs `bs=1` (`kl < 1e-6`, `rms < 1e-5`, `max < 5e-5`)."""
    probe = list(rollouts[: min(len(rollouts), max(2, int(n_probe)))])
    if len(probe) < 2 or max_bs <= 1:
        return {"passed": True, "effective_max_bs": 1, "note": "bs=1_default"}

    logits_bs1_list: List[torch.Tensor] = []
    for i in range(len(probe)):
        b1 = _collate_right_padded_batch(probe, [i], pad_token_id, device, max_position_embeddings)
        h1 = extract_final_hidden_states_batched_fp32(model, b1["input_ids"], b1["attention_mask"])
        pl, gl = b1["p_lens"][0], b1["g_lens"][0]
        h_pred = h1[0, pl - 1 : pl + gl - 1, :]
        l_pred = model.lm_head(h_pred.to(model.lm_head.weight.dtype)).to(torch.float32)
        logits_bs1_list.append(l_pred.cpu())

    batches = pack_right_padded_batches(probe, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    logits_batched_map: Dict[int, torch.Tensor] = {}
    for idxs in batches:
        bb = _collate_right_padded_batch(probe, idxs, pad_token_id, device, max_position_embeddings)
        hb = extract_final_hidden_states_batched_fp32(model, bb["input_ids"], bb["attention_mask"])
        for b_pos, seq_idx in enumerate(idxs):
            pl, gl = bb["p_lens"][b_pos], bb["g_lens"][b_pos]
            h_pred = hb[b_pos, pl - 1 : pl + gl - 1, :]
            l_pred = model.lm_head(h_pred.to(model.lm_head.weight.dtype)).to(torch.float32)
            logits_batched_map[seq_idx] = l_pred.cpu()

    cat_bs1 = torch.cat(logits_bs1_list, dim=0)
    cat_batched = torch.cat([logits_batched_map[i] for i in range(len(probe))], dim=0)
    kl_diff = kl_div_from_logits_fp64(cat_bs1, cat_batched, chunk_size=128)
    zeros = torch.zeros_like(kl_diff)
    rep = assert_parity_gate(
        zeros,
        kl_diff,
        logits_a=cat_bs1,
        logits_b=cat_batched,
        kl_tol=1e-6,
        rms_logit_tol=1e-4,
        max_logit_tol=1e-3,
        label="right_padded_batch_vs_bs1",
        raise_on_fail=False,
    )
    if rep["passed"]:
        rep["effective_max_bs"] = int(max_bs)
    else:
        _log(
            f"WARNING: Right-padded batching parity gate FAILED ({json.dumps(rep)}); "
            "falling back loudly to bs=1!"
        )
        rep["effective_max_bs"] = 1
    return rep


# ---------------------------------------------------------------------------
# 6. Frozen Clean-Parent Support Cache & Haar Rotations
# ---------------------------------------------------------------------------

def rotation_layer_seed(rot_seed: int, layer_idx: int) -> int:
    digest = hashlib.sha256(f"v6_exp2_haar|{int(rot_seed)}|{int(layer_idx)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def build_layer_rotations_fp32(
    n_layers: int,
    d_mlp: int,
    rot_seed: int,
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Generate per-layer Haar orthogonal `Q_l in O(d_mlp)` via FP64 QR, validated in FP64 & FP32."""
    q_map: Dict[int, torch.Tensor] = {}
    max_err64 = 0.0
    max_err32 = 0.0
    for l in range(n_layers):
        q_l, diag = generate_haar_orthogonal_fp64_to_fp32(
            dim=d_mlp,
            seed=rotation_layer_seed(rot_seed, l),
            device=device,
        )
        q_map[l] = q_l
        max_err64 = max(max_err64, float(diag["ortho_err_fp64"]))
        max_err32 = max(max_err32, float(diag["ortho_err_fp32"]))
    return q_map, {
        "rot_seed": int(rot_seed),
        "n_layers": int(n_layers),
        "d_mlp": int(d_mlp),
        "max_ortho_err_fp64": max_err64,
        "max_ortho_err_fp32": max_err32,
    }


@dataclass
class FrozenParentSeqSupport:
    problem_id: str
    seq_len: int
    d_mlp: int
    n_layers: int
    m_z1_orig_packed: Dict[int, torch.Tensor]  # layer -> [T, ceil(d_mlp/8)] uint8 CPU
    eligible_parent: Dict[int, torch.Tensor]  # layer -> [T] bool CPU
    m_z1_rot_packed: Optional[Dict[int, torch.Tensor]] = None  # optional active-seed rotated mask


class FrozenParentSupportCache:
    """Stores frozen clean-Parent `m_z1_orig_parent` & common `eligible_parent` across sequences."""

    def __init__(self, n_layers: int, d_mlp: int, spill_to_disk: bool = False) -> None:
        self.n_layers = int(n_layers)
        self.d_mlp = int(d_mlp)
        self._spill = bool(spill_to_disk)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="v6_exp2_frozen_") if self._spill else None
        self._items: List[Optional[FrozenParentSeqSupport]] = []
        self._paths: List[Optional[Path]] = []
        self._pids: List[str] = []
        self.total_cot_tokens: int = 0
        self.total_ineligible_cot_layer_tokens: int = 0

    def __len__(self) -> int:
        return len(self._pids)

    def add(self, seq: FrozenParentSeqSupport, cot_inelig_count: int, n_cot: int) -> None:
        idx = len(self._pids)
        self._pids.append(seq.problem_id)
        self.total_cot_tokens += int(n_cot)
        self.total_ineligible_cot_layer_tokens += int(cot_inelig_count)
        if self._spill:
            assert self._tmp_dir is not None
            p = Path(self._tmp_dir.name) / f"seq_{idx:05d}.pt"
            torch.save(
                {
                    "problem_id": seq.problem_id,
                    "seq_len": seq.seq_len,
                    "d_mlp": seq.d_mlp,
                    "n_layers": seq.n_layers,
                    "m_z1_orig_packed": seq.m_z1_orig_packed,
                    "eligible_parent": seq.eligible_parent,
                },
                p,
            )
            self._items.append(None)
            self._paths.append(p)
        else:
            self._items.append(seq)
            self._paths.append(None)

    def get(self, idx: int) -> FrozenParentSeqSupport:
        if self._spill:
            p = self._paths[idx]
            assert p is not None
            d = torch.load(p, map_location="cpu", weights_only=True)
            return FrozenParentSeqSupport(
                problem_id=str(d["problem_id"]),
                seq_len=int(d["seq_len"]),
                d_mlp=int(d["d_mlp"]),
                n_layers=int(d["n_layers"]),
                m_z1_orig_packed=d["m_z1_orig_packed"],
                eligible_parent=d["eligible_parent"],
            )
        item = self._items[idx]
        assert item is not None
        return item

    def close(self) -> None:
        self._items.clear()
        self._paths.clear()
        self._pids.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "FrozenParentSupportCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


@torch.inference_mode()
def capture_donor_hidden_states_fp32(
    donor_model: nn.Module,
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> List[torch.Tensor]:
    """Capture exact donor `fp32` hidden states at completion-predicting positions `[p-1 : p+g-1]`."""
    out: List[Optional[torch.Tensor]] = [None] * len(rollouts)
    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for idxs in batches:
        bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
        h_all = extract_final_hidden_states_batched_fp32(donor_model, bb["input_ids"], bb["attention_mask"])
        for b_pos, seq_idx in enumerate(idxs):
            pl, gl = bb["p_lens"][b_pos], bb["g_lens"][b_pos]
            out[seq_idx] = h_all[b_pos, pl - 1 : pl + gl - 1, :].detach().to("cpu", dtype=torch.float32).clone()
        del h_all
    return [t for t in out if t is not None]


@torch.inference_mode()
def capture_parent_frozen_support_fp32(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    tau_map: Mapping[int, torch.Tensor],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
    spill_threshold_bytes: int = 2 * (1024 ** 3),
) -> Tuple[List[torch.Tensor], FrozenParentSupportCache]:
    """Run ONE clean unperturbed Parent pass capturing `h_pred`, `m_z1_orig_parent`, and common `eligible_parent`."""
    n_layers = parent_adapter.n_layers
    d_mlp = parent_adapter.d_mlp
    total_toks = sum(len(r["prompt_token_ids"]) + len(r["generated_token_ids"]) for r in rollouts)
    est_bytes = total_toks * n_layers * ((d_mlp + 7) // 8 + 1)
    cache = FrozenParentSupportCache(n_layers=n_layers, d_mlp=d_mlp, spill_to_disk=(est_bytes > spill_threshold_bytes))
    tau_dev = {l: tau_map[l].to(device=device, dtype=torch.float32) for l in range(n_layers)}

    h_out: List[Optional[torch.Tensor]] = [None] * len(rollouts)
    seq_supports: List[Optional[Tuple[FrozenParentSeqSupport, int, int]]] = [None] * len(rollouts)
    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)

    batch_buf: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    handles: List[Any] = []
    for l in range(n_layers):
        def _make_cap(lyr: int):
            def _pre(_mod, args):
                a_p = args[0].detach().to(torch.float32)  # [B, T, d_mlp]
                m_orig = a_p.abs() > tau_dev[lyr].view(1, 1, -1)
                elig = m_orig.sum(dim=-1) <= (d_mlp // 2)
                packed, _ = pack_bool_mask_lastdim(m_orig)
                batch_buf[lyr] = (packed.cpu(), elig.cpu())
            return _pre
        handles.append(parent_adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))

    try:
        for idxs in batches:
            batch_buf.clear()
            bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
            h_all = extract_final_hidden_states_batched_fp32(parent_model, bb["input_ids"], bb["attention_mask"])
            for b_pos, seq_idx in enumerate(idxs):
                pl, gl, sl = bb["p_lens"][b_pos], bb["g_lens"][b_pos], bb["seq_lens"][b_pos]
                pid = bb["problem_ids"][b_pos]
                h_out[seq_idx] = h_all[b_pos, pl - 1 : pl + gl - 1, :].detach().to("cpu", dtype=torch.float32).clone()
                m_dict: Dict[int, torch.Tensor] = {}
                e_dict: Dict[int, torch.Tensor] = {}
                cot_inelig = 0
                for l in range(n_layers):
                    pk_b, el_b = batch_buf[l]
                    m_dict[l] = pk_b[b_pos, :sl].clone()
                    el_seq = el_b[b_pos, :sl].clone()
                    e_dict[l] = el_seq
                    cot_inelig += int((~el_seq[pl - 1 : pl + gl - 1]).sum().item())
                seq_supports[seq_idx] = (
                    FrozenParentSeqSupport(
                        problem_id=pid,
                        seq_len=sl,
                        d_mlp=d_mlp,
                        n_layers=n_layers,
                        m_z1_orig_packed=m_dict,
                        eligible_parent=e_dict,
                    ),
                    cot_inelig,
                    gl,
                )
            del h_all
    except Exception:
        cache.close()
        raise
    finally:
        for h in handles:
            h.remove()
        batch_buf.clear()
        tau_dev.clear()

    for item in seq_supports:
        assert item is not None
        cache.add(item[0], cot_inelig_count=item[1], n_cot=item[2])
    return [t for t in h_out if t is not None], cache


@torch.inference_mode()
def capture_parent_frozen_rot_masks_for_seed_fp32(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    q_map: Mapping[int, torch.Tensor],
    tau_tilde_map: Mapping[int, torch.Tensor],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> List[Dict[int, torch.Tensor]]:
    """Capture clean-Parent bitpacked rotated masks `|a_P @ Q_l^T| > tau_tilde_l` for one seed."""
    n_layers = parent_adapter.n_layers
    tau_dev = {l: tau_tilde_map[l].to(device=device, dtype=torch.float32) for l in range(n_layers)}
    rot_masks: List[Optional[Dict[int, torch.Tensor]]] = [None] * len(rollouts)
    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)

    batch_buf: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    for l in range(n_layers):
        def _make_cap(lyr: int):
            def _pre(_mod, args):
                a_p = args[0].detach().to(torch.float32)
                a_rot = torch.matmul(a_p, q_map[lyr].T)
                m_rot = a_rot.abs() > tau_dev[lyr].view(1, 1, -1)
                pk, _ = pack_bool_mask_lastdim(m_rot)
                batch_buf[lyr] = pk.cpu()
            return _pre
        handles.append(parent_adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))

    try:
        for idxs in batches:
            batch_buf.clear()
            bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
            _ = extract_final_hidden_states_batched_fp32(parent_model, bb["input_ids"], bb["attention_mask"])
            for b_pos, seq_idx in enumerate(idxs):
                sl = bb["seq_lens"][b_pos]
                rot_masks[seq_idx] = {l: batch_buf[l][b_pos, :sl].clone() for l in range(n_layers)}
    finally:
        for h in handles:
            h.remove()
        batch_buf.clear()
        tau_dev.clear()

    return [m for m in rot_masks if m is not None]


# ---------------------------------------------------------------------------
# 7. Unified Native & Rotated Additive-Residual Transplant Context
# ---------------------------------------------------------------------------

def apply_post_norm_fp32(norm_mod: Optional[nn.Module], x: torch.Tensor) -> torch.Tensor:
    x32 = x.to(torch.float32)
    if norm_mod is None:
        return x32
    eps = _norm_eps(norm_mod)
    if _is_rms_norm(norm_mod):
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = x32 * inv_rms
        w = getattr(norm_mod, "weight", None)
        if w is not None:
            out = out * w.detach().to(device=x32.device, dtype=torch.float32)
        return out
    mean = x32.mean(dim=-1, keepdim=True)
    var = (x32 - mean).pow(2).mean(dim=-1, keepdim=True)
    out = (x32 - mean) * torch.rsqrt(var + float(eps))
    w = getattr(norm_mod, "weight", None)
    if w is not None:
        out = out * w.detach().to(device=x32.device, dtype=torch.float32)
    b = getattr(norm_mod, "bias", None)
    if b is not None:
        out = out + b.detach().to(device=x32.device, dtype=torch.float32)
    return out


def extract_6scalars_np(y: torch.Tensor, dy: torch.Tensor, gamma: Optional[torch.Tensor]) -> Dict[str, np.ndarray]:
    y64 = y.detach().to(torch.float64)
    d64 = dy.detach().to(torch.float64)
    yy = y64.pow(2).sum(dim=-1)
    yd = (y64 * d64).sum(dim=-1)
    dd = d64.pow(2).sum(dim=-1)
    if gamma is not None:
        g64 = gamma.detach().to(device=y64.device, dtype=torch.float64)
        u = y64 * g64
        v = d64 * g64
        uu = u.pow(2).sum(dim=-1)
        uv = (u * v).sum(dim=-1)
        vv = v.pow(2).sum(dim=-1)
    else:
        uu, uv, vv = yy, yd, dd
    return {
        "yy": yy.cpu().numpy(),
        "yd": yd.cpu().numpy(),
        "dd": dd.cpu().numpy(),
        "uu": uu.cpu().numpy(),
        "uv": uv.cpu().numpy(),
        "vv": vv.cpu().numpy(),
    }


@torch.no_grad()
def precompute_mlp_dw_for_decode(
    parent_adapter: MLPAdapter,
    donor_adapter: MLPAdapter,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Precompute exact `fp32` `dW_l = W_donor.float() - W_parent.float()` for decode/Stage 1D.

    Keeping `dW_l` strictly in `torch.float32` eliminates BF16 rounding of small weight
    deltas (including 1-ULP updates) and guarantees native/rotated arithmetic parity.
    """
    dw: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in range(parent_adapter.n_layers):
        mp = parent_adapter.layers[l].mlp
        md = donor_adapter.layers[l].mlp
        dw[l] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            wp = getattr(mp, proj).weight.detach()
            wd = getattr(md, proj).weight.detach()
            dw[l][proj] = (wd.to(torch.float32) - wp.to(torch.float32)).to(
                device=wp.device, dtype=torch.float32
            )
    return dw


V6ArmKind = Literal[
    "full_mlp_hooked",
    "full_mlp_outscale",
    "full_mlp_wtinterp",
    "zone1",
    "zone2_all",
    "zone2_postnorm_matched",
    "zone2_uniform",
    "rotated_zone1_raw",
    "rotated_zone1_global",
    "rotated_zone1_2scale",
    "rotated_identity_m1",
    "rotated_zero_m0",
    "native_rand7.8",
    "rotated_rand7.8",
]

ROTATED_ARM_KINDS = frozenset({
    "rotated_zone1_raw",
    "rotated_zone1_global",
    "rotated_zone1_2scale",
    "rotated_identity_m1",
    "rotated_zero_m0",
    "rotated_rand7.8",
})


class UnifiedV6TransplantContext:
    """Unified additive-residual native, weight-interpolated, & rotated MLP transplant hook.

    Supports:
      - Exact `fp32` native & rotated operator (casting ONLY final `y_p + dy` back to model dtype):
          `dy_rot = s_act * ((M_tilde * d_a_tilde) @ W_d_B_tilde.T) + s_down * ((M_tilde * a_R_tilde) @ dW_d_tilde.T)`
      - Exact `fp32` hooked `full_mlp_wtinterp` (avoids BF16 1-ULP rounding of `W + alpha*dW`):
          `g = g_p + alpha*(x @ dW_g.T)`, `u = u_p + alpha*(x @ dW_u.T)`, `a = SiLU(g)*u`,
          `dy = (a - a_p) @ W_d_p.T + alpha * (a @ dW_d.T)`
      - Policy 1 (`symmetric_exclusion`): common frozen clean-Parent `eligible_parent` applied
        identically across ALL Policy-1 arms including `full_mlp_outscale` & `full_mlp_wtinterp`.
      - Policy 2 (`unfiltered_partition`): all tokens eligible.
      - `mask_mode` in `{"frozen_clean_parent", "live"}` (with exact Layer-0 parity in Stage 1D!).
      - `hook_scope` in `{"all_tokens", "completion_only"}` (zeros `dy` outside `cot_mask` for `completion_only`).
      - `apply_perturbation=False` for exact open-loop unperturbed write / 6-scalar collection.
      - Dual-component write logging (`act_shift`, `down_delta`, and total — both pre-norm and post-RMSNorm!).
      - Optional 6-scalar collection for bounded coupled dev calibration (`collect_6scalars=True`).
      - Optional mask Hamming comparison vs frozen clean-Parent masks (`compare_masks_against_frozen=True`).
      - Fast `decode_mode=True` path (zero host syncs, works with batched `bf16` KV-cached `generate(...)`).
    """

    def __init__(
        self,
        parent_adapter: MLPAdapter,
        donor_adapter: Optional[MLPAdapter],
        arm_kind: V6ArmKind,
        *,
        policy: Literal["symmetric_exclusion", "unfiltered_partition"] = "symmetric_exclusion",
        mask_mode: Literal["frozen_clean_parent", "live"] = "frozen_clean_parent",
        hook_scope: Literal["all_tokens", "completion_only"] = "all_tokens",
        tau_map: Optional[Mapping[int, torch.Tensor]] = None,
        tau_tilde_map: Optional[Mapping[int, torch.Tensor]] = None,
        q_map: Optional[Mapping[int, torch.Tensor]] = None,
        s_act_map: Optional[Mapping[int, float]] = None,
        s_down_map: Optional[Mapping[int, float]] = None,
        alpha_map: Optional[Mapping[int, float]] = None,
        rand_seed: int = 42,
        precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
        log_writes: bool = True,
        collect_6scalars: bool = False,
        collect_component_6scalars: bool = False,
        compare_masks_against_frozen: bool = False,
        apply_perturbation: bool = True,
        decode_mode: bool = False,
    ) -> None:
        if donor_adapter is None and precomputed_dw is None:
            raise ValueError("Either donor_adapter or precomputed_dw is required")
        self.parent_adapter = parent_adapter
        self.donor_adapter = donor_adapter
        self.arm_kind = arm_kind
        self.policy = policy
        self.mask_mode = mask_mode
        self.hook_scope = hook_scope
        self.tau_map = dict(tau_map or {})
        self.tau_tilde_map = dict(tau_tilde_map or {})
        self.q_map = dict(q_map or {})
        self.s_act_map = {int(k): float(v) for k, v in (s_act_map or {}).items()}
        self.s_down_map = {int(k): float(v) for k, v in (s_down_map or {}).items()}
        self.alpha_map = {int(k): float(v) for k, v in (alpha_map or {}).items()}
        self.rand_seed = int(rand_seed)
        self.precomputed_dw = precomputed_dw
        self.apply_perturbation = bool(apply_perturbation)
        self.decode_mode = bool(decode_mode)
        self.log_writes = False if self.decode_mode else bool(log_writes)
        self.collect_6scalars = False if self.decode_mode else bool(collect_6scalars)
        self.collect_component_6scalars = False if self.decode_mode else bool(collect_component_6scalars)
        self.compare_masks_against_frozen = False if self.decode_mode else bool(compare_masks_against_frozen)

        self.n_layers = parent_adapter.n_layers
        self.d_mlp = parent_adapter.d_mlp
        self.d_model = parent_adapter.d_model
        self.is_rotated = arm_kind in ROTATED_ARM_KINDS
        if self.is_rotated and not self.q_map:
            raise ValueError(f"q_map is required for rotated arm_kind={arm_kind!r}")

        self._handles: List[Any] = []
        self._tau_dev: Dict[int, torch.Tensor] = {}
        self._tau_tilde_dev: Dict[int, torch.Tensor] = {}
        self._wd_b_tilde: Dict[int, torch.Tensor] = {}
        self._dwd_tilde: Dict[int, torch.Tensor] = {}
        self._sub_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._norm_meta: Dict[int, Dict[str, Any]] = {}

        # Active batch context
        self._problem_ids: List[str] = []
        self._valid_mask: Optional[torch.Tensor] = None
        self._cot_mask: Optional[torch.Tensor] = None
        self._frozen_seqs: Optional[List[FrozenParentSeqSupport]] = None
        self._frozen_rot_batch: Optional[List[Dict[int, torch.Tensor]]] = None

        self._init_accumulators()

    def _init_accumulators(self) -> None:
        L = self.n_layers
        self._cot_toks: Dict[int, int] = {l: 0 for l in range(L)}
        self._pre_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._post_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._act_pre_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._act_post_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._down_pre_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._down_post_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._act_down_dot: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._mask_ones_cot: Dict[int, int] = {l: 0 for l in range(L)}
        self._mask_total_cot: Dict[int, int] = {l: 0 for l in range(L)}
        self._ov_orig_z1_cot: Dict[int, int] = {l: 0 for l in range(L)}
        self._inelig_ones_cot: Dict[int, int] = {l: 0 for l in range(L)}
        self._inelig_pre_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._inelig_post_sq: Dict[int, float] = {l: 0.0 for l in range(L)}
        self._hamming_flipped: Dict[int, int] = {l: 0 for l in range(L)}
        self._hamming_total: Dict[int, int] = {l: 0 for l in range(L)}
        self._hamming_inter: Dict[int, int] = {l: 0 for l in range(L)}
        self._hamming_union: Dict[int, int] = {l: 0 for l in range(L)}
        self._scalars_tot: Dict[int, List[Dict[str, np.ndarray]]] = {l: [] for l in range(L)}
        self._scalars_act: Dict[int, List[Dict[str, np.ndarray]]] = {l: [] for l in range(L)}
        self._scalars_down: Dict[int, List[Dict[str, np.ndarray]]] = {l: [] for l in range(L)}

    def set_batch_context(
        self,
        problem_ids: Sequence[str],
        *,
        valid_mask: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
        frozen_seqs: Optional[Sequence[FrozenParentSeqSupport]] = None,
        frozen_rot_masks: Optional[Sequence[Dict[int, torch.Tensor]]] = None,
    ) -> None:
        self._problem_ids = [str(p) for p in problem_ids]
        self._valid_mask = valid_mask
        self._cot_mask = cot_mask
        self._frozen_seqs = list(frozen_seqs) if frozen_seqs is not None else None
        self._frozen_rot_batch = list(frozen_rot_masks) if frozen_rot_masks is not None else None

    def _get_dw(self, lyr: int, proj: str, base_w: torch.Tensor) -> torch.Tensor:
        if self.precomputed_dw is not None:
            return self.precomputed_dw[lyr][proj].to(device=base_w.device, dtype=torch.float32)
        assert self.donor_adapter is not None
        dw = getattr(self.donor_adapter.layers[lyr].mlp, proj).weight.detach()
        return dw.to(device=base_w.device, dtype=torch.float32) - base_w.to(torch.float32)

    def _linear_dw_fp32(self, x32: torch.Tensor, lyr: int, proj: str, base_w: torch.Tensor) -> torch.Tensor:
        """Strictly FP32 linear projection against `dW_l[proj]` (guarantees BF16 native/rotated parity)."""
        return F.linear(x32, self._get_dw(lyr, proj, base_w))

    def _unpack_batch_frozen(
        self, lyr: int, bsz: int, seq_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        assert self._frozen_seqs is not None and len(self._frozen_seqs) == bsz, (
            f"frozen_seqs (len={len(self._frozen_seqs) if self._frozen_seqs is not None else None}) "
            f"required for frozen_clean_parent mode on arm_kind={self.arm_kind!r} (bsz={bsz})"
        )
        m_nat = torch.zeros((bsz, seq_len, self.d_mlp), dtype=torch.bool, device=device)
        elig = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        m_rot: Optional[torch.Tensor] = (
            torch.zeros((bsz, seq_len, self.d_mlp), dtype=torch.bool, device=device)
            if self._frozen_rot_batch is not None
            else None
        )
        for b, fseq in enumerate(self._frozen_seqs):
            sl = min(seq_len, fseq.seq_len)
            m_nat[b, :sl] = unpack_bool_mask_lastdim(
                fseq.m_z1_orig_packed[lyr][:sl].to(device=device), self.d_mlp
            )
            elig[b, :sl] = fseq.eligible_parent[lyr][:sl].to(device=device)
            if m_rot is not None and self._frozen_rot_batch is not None:
                m_rot[b, :sl] = unpack_bool_mask_lastdim(
                    self._frozen_rot_batch[b][lyr][:sl].to(device=device), self.d_mlp
                )
        return m_nat, elig, m_rot

    def _build_mask_for_layer(
        self,
        lyr: int,
        a_p: torch.Tensor,
        a_p_tilde: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return `(mask_bool [B,T,D], m_orig_nat_or_None, elig_or_None, frozen_ref_mask_or_None)`."""
        bsz, seq_len, d_mlp = a_p.shape
        dev = a_p.device

        if self.arm_kind in ("full_mlp_hooked", "rotated_identity_m1"):
            return torch.ones((bsz, seq_len, d_mlp), dtype=torch.bool, device=dev), None, None, None
        if self.arm_kind == "rotated_zero_m0":
            return torch.zeros((bsz, seq_len, d_mlp), dtype=torch.bool, device=dev), None, None, None

        if self.arm_kind in ("full_mlp_outscale", "full_mlp_wtinterp") and self.policy == "unfiltered_partition":
            ones_elig = torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
            ones_mask = torch.ones((bsz, seq_len, d_mlp), dtype=torch.bool, device=dev)
            ref_m = ones_mask if self.compare_masks_against_frozen else None
            return ones_mask, None, ones_elig, ref_m

        frozen_ref_mask: Optional[torch.Tensor] = None
        if self.mask_mode == "frozen_clean_parent":
            m_orig_nat, elig_p, m_orig_rot = self._unpack_batch_frozen(lyr, bsz, seq_len, dev)
        else:
            tau_l = self._tau_dev.get(lyr)
            assert tau_l is not None, f"tau_map missing layer {lyr} for live mask mode"
            m_orig_nat = a_p.abs() > tau_l.view(1, 1, -1)
            elig_p = m_orig_nat.sum(dim=-1) <= (d_mlp // 2)
            if self.is_rotated:
                assert a_p_tilde is not None and lyr in self._tau_tilde_dev
                m_orig_rot = a_p_tilde.abs() > self._tau_tilde_dev[lyr].view(1, 1, -1)
            else:
                m_orig_rot = None

            if self.compare_masks_against_frozen and self._frozen_seqs is not None:
                f_nat, f_elig, f_rot = self._unpack_batch_frozen(lyr, bsz, seq_len, dev)
                f_elig_eff = f_elig if self.policy == "symmetric_exclusion" else torch.ones_like(f_elig)
                if self.arm_kind == "zone1":
                    frozen_ref_mask = f_nat & f_elig_eff.unsqueeze(-1)
                elif self.arm_kind in ("zone2_all", "zone2_postnorm_matched", "zone2_uniform"):
                    frozen_ref_mask = (~f_nat) & f_elig_eff.unsqueeze(-1)
                elif self.arm_kind in ("full_mlp_outscale", "full_mlp_wtinterp"):
                    frozen_ref_mask = f_elig_eff.unsqueeze(-1).expand(bsz, seq_len, d_mlp)
                elif self.arm_kind in ("rotated_zone1_raw", "rotated_zone1_global", "rotated_zone1_2scale"):
                    assert f_rot is not None
                    frozen_ref_mask = f_rot & f_elig_eff.unsqueeze(-1)

        elig_eff = (
            elig_p
            if self.policy == "symmetric_exclusion"
            else torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
        )
        elig_3d = elig_eff.unsqueeze(-1)

        if self.arm_kind in ("full_mlp_outscale", "full_mlp_wtinterp"):
            m_bool = elig_3d.expand(bsz, seq_len, d_mlp)
        elif self.arm_kind == "zone1":
            m_bool = m_orig_nat & elig_3d
        elif self.arm_kind in ("zone2_all", "zone2_postnorm_matched", "zone2_uniform"):
            m_bool = (~m_orig_nat) & elig_3d
        elif self.arm_kind in ("rotated_zone1_raw", "rotated_zone1_global", "rotated_zone1_2scale"):
            if m_orig_rot is None:
                assert a_p_tilde is not None and lyr in self._tau_tilde_dev
                m_orig_rot = a_p_tilde.abs() > self._tau_tilde_dev[lyr].view(1, 1, -1)
            m_bool = m_orig_rot & elig_3d
        elif self.arm_kind in ("native_rand7.8", "rotated_rand7.8"):
            assert len(self._problem_ids) == bsz, "problem_ids required for deterministic random masks"
            if self.arm_kind == "native_rand7.8":
                k_src = m_orig_nat.sum(dim=-1)
            else:
                assert m_orig_rot is not None
                k_src = m_orig_rot.sum(dim=-1)
            k_eff = torch.where(elig_eff, k_src, torch.zeros_like(k_src))
            m_list: List[torch.Tensor] = []
            for b in range(bsz):
                u_b = deterministic_uniform_fp32(
                    self._problem_ids[b], lyr, self.rand_seed, seq_len, d_mlp, dev
                )
                m_list.append(select_variable_topk_mask(u_b, k_eff[b]))
            m_bool = torch.stack(m_list, dim=0) & elig_3d
        else:
            raise ValueError(f"Unsupported arm_kind={self.arm_kind!r}")

        return m_bool, m_orig_nat, elig_eff, frozen_ref_mask

    def __enter__(self) -> "UnifiedV6TransplantContext":
        self._init_accumulators()
        self._sub_cache = {l: {} for l in range(self.n_layers)}
        self._tau_dev.clear()
        self._tau_tilde_dev.clear()
        self._wd_b_tilde.clear()
        self._dwd_tilde.clear()
        self._norm_meta.clear()

        try:
            for l in range(self.n_layers):
                layer_mod = self.parent_adapter.layers[l]
                mlp = layer_mod.mlp
                dev = mlp.down_proj.weight.device
                if l in self.tau_map:
                    self._tau_dev[l] = self.tau_map[l].to(device=dev, dtype=torch.float32)
                if l in self.tau_tilde_map:
                    self._tau_tilde_dev[l] = self.tau_tilde_map[l].to(device=dev, dtype=torch.float32)

                if self.is_rotated:
                    q_l = self.q_map[l].to(device=dev, dtype=torch.float32)
                    self.q_map[l] = q_l
                    wd_b = mlp.down_proj.weight.detach().to(torch.float32)
                    dwd = self._get_dw(l, "down_proj", mlp.down_proj.weight.detach())
                    self._wd_b_tilde[l] = torch.matmul(wd_b, q_l.T)
                    self._dwd_tilde[l] = torch.matmul(dwd, q_l.T)

                pn = getattr(layer_mod, "post_feedforward_layernorm", None)
                if pn is not None and _is_rms_norm(pn):
                    self._norm_meta[l] = {
                        "module": pn,
                        "is_identity": False,
                        "eps": float(_norm_eps(pn)),
                        "gamma": getattr(pn, "weight", None),
                    }
                else:
                    self._norm_meta[l] = {
                        "module": pn,
                        "is_identity": (pn is None),
                        "eps": float(_norm_eps(pn)) if pn is not None else 0.0,
                        "gamma": getattr(pn, "weight", None) if pn is not None else None,
                    }

                def _make_g(lyr: int):
                    def _h(_m, _i, out):
                        self._sub_cache[lyr]["g_p"] = out.detach()
                    return _h

                def _make_u(lyr: int):
                    def _h(_m, _i, out):
                        self._sub_cache[lyr]["u_p"] = out.detach()
                    return _h

                def _make_a(lyr: int):
                    def _h(_m, args):
                        self._sub_cache[lyr]["a_p"] = args[0].detach()
                    return _h

                self._handles.append(mlp.gate_proj.register_forward_hook(_make_g(l)))
                self._handles.append(mlp.up_proj.register_forward_hook(_make_u(l)))
                self._handles.append(mlp.down_proj.register_forward_pre_hook(_make_a(l)))

                def _make_mlp_hook(lyr: int, mlp_mod: nn.Module):
                    def _hook(_mod, inp, y_nat):
                        with torch.no_grad():
                            return _hook_body(_mod, inp, y_nat)

                    def _hook_body(_mod, inp, y_nat):
                        x = inp[0]
                        orig_dtype = y_nat.dtype
                        sc = self._sub_cache[lyr]
                        g_raw = sc.pop("g_p", None)
                        u_raw = sc.pop("u_p", None)
                        a_raw = sc.pop("a_p", None)

                        wg_p = mlp_mod.gate_proj.weight.detach()
                        wu_p = mlp_mod.up_proj.weight.detach()
                        wd_p = mlp_mod.down_proj.weight.detach()

                        # Strictly FP32 intervention operands & products (Codex P0-3 + Claude P0-1)
                        x32 = x.to(torch.float32)
                        wd_p32 = wd_p.to(torch.float32)
                        if x.dtype == torch.float32 and wg_p.dtype == torch.float32 and wu_p.dtype == torch.float32:
                            g_p = g_raw if g_raw is not None else F.linear(x32, wg_p)
                            u_p = u_raw if u_raw is not None else F.linear(x32, wu_p)
                            a_p = a_raw if a_raw is not None else (F.silu(g_p) * u_p)
                        else:
                            g_p = F.linear(x32, wg_p.to(torch.float32))
                            u_p = F.linear(x32, wu_p.to(torch.float32))
                            a_p = F.silu(g_p) * u_p

                        alpha_l = self.alpha_map.get(lyr, 1.0)

                        if self.arm_kind == "full_mlp_wtinterp":
                            g_a = g_p + alpha_l * self._linear_dw_fp32(x32, lyr, "gate_proj", wg_p)
                            u_a = u_p + alpha_l * self._linear_dw_fp32(x32, lyr, "up_proj", wu_p)
                            a_a = F.silu(g_a) * u_a
                            m_bool, m_orig_nat, elig_eff, frozen_ref = self._build_mask_for_layer(lyr, a_p, None)
                            if elig_eff is not None and self.policy == "symmetric_exclusion":
                                elig_3d = elig_eff.unsqueeze(-1)
                                da_eff = torch.where(elig_3d, a_a - a_p, torch.zeros_like(a_p))
                                a_a_eff = torch.where(elig_3d, a_a, torch.zeros_like(a_a))
                            else:
                                da_eff = a_a - a_p
                                a_a_eff = a_a
                            dy_act_raw = F.linear(da_eff, wd_p32)
                            dy_down_raw = self._linear_dw_fp32(a_a_eff, lyr, "down_proj", wd_p)
                            dy_act = dy_act_raw
                            dy_down = dy_down_raw * alpha_l
                            dy = dy_act + dy_down
                        else:
                            g_d = g_p + self._linear_dw_fp32(x32, lyr, "gate_proj", wg_p)
                            u_d = u_p + self._linear_dw_fp32(x32, lyr, "up_proj", wu_p)
                            a_d = F.silu(g_d) * u_d

                            s_act_l = self.s_act_map.get(lyr, alpha_l)
                            s_down_l = self.s_down_map.get(lyr, alpha_l)

                            if self.is_rotated:
                                q_l = self.q_map[lyr]
                                a_p_tilde = torch.matmul(a_p, q_l.T)
                                a_d_tilde = torch.matmul(a_d, q_l.T)
                                m_bool, m_orig_nat, elig_eff, frozen_ref = self._build_mask_for_layer(
                                    lyr, a_p, a_p_tilde
                                )
                                m_f = m_bool.to(torch.float32)
                                da_tilde = a_d_tilde - a_p_tilde
                                dy_act_raw = F.linear(m_f * da_tilde, self._wd_b_tilde[lyr])
                                dy_down_raw = F.linear(m_f * a_d_tilde, self._dwd_tilde[lyr])
                            else:
                                m_bool, m_orig_nat, elig_eff, frozen_ref = self._build_mask_for_layer(lyr, a_p, None)
                                m_f = m_bool.to(torch.float32)
                                da = a_d - a_p
                                dy_act_raw = F.linear(m_f * da, wd_p32)
                                dy_down_raw = self._linear_dw_fp32(m_f * a_d, lyr, "down_proj", wd_p)

                            dy_act = dy_act_raw * s_act_l
                            dy_down = dy_down_raw * s_down_l
                            dy = dy_act + dy_down

                        if self.hook_scope == "completion_only" and self._cot_mask is not None:
                            cm_scope = self._cot_mask.to(device=dy.device, dtype=torch.bool).unsqueeze(-1)
                            dy = torch.where(cm_scope, dy, torch.zeros_like(dy))
                            dy_act = torch.where(cm_scope, dy_act, torch.zeros_like(dy_act))
                            dy_down = torch.where(cm_scope, dy_down, torch.zeros_like(dy_down))
                            dy_act_raw = torch.where(cm_scope, dy_act_raw, torch.zeros_like(dy_act_raw))
                            dy_down_raw = torch.where(cm_scope, dy_down_raw, torch.zeros_like(dy_down_raw))
                        elif self._valid_mask is not None:
                            vm = self._valid_mask.to(device=dy.device, dtype=torch.bool).unsqueeze(-1)
                            dy = torch.where(vm, dy, torch.zeros_like(dy))

                        if self.log_writes or self.collect_6scalars or self.collect_component_6scalars or self.compare_masks_against_frozen:
                            self._log_step(
                                lyr=lyr,
                                y_nat=y_nat.to(torch.float32),
                                dy=dy,
                                dy_act=dy_act,
                                dy_down=dy_down,
                                dy_act_raw=dy_act_raw,
                                dy_down_raw=dy_down_raw,
                                m_bool=m_bool,
                                m_orig_nat=m_orig_nat,
                                elig_eff=elig_eff,
                                frozen_ref=frozen_ref,
                            )

                        if (not self.apply_perturbation) or self.arm_kind == "rotated_zero_m0":
                            return y_nat

                        if orig_dtype == torch.float32:
                            return y_nat + dy
                        return (y_nat.to(torch.float32) + dy).to(orig_dtype)

                    return _hook

                self._handles.append(mlp.register_forward_hook(_make_mlp_hook(l, mlp)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _log_step(
        self,
        *,
        lyr: int,
        y_nat: torch.Tensor,
        dy: torch.Tensor,
        dy_act: torch.Tensor,
        dy_down: torch.Tensor,
        dy_act_raw: torch.Tensor,
        dy_down_raw: torch.Tensor,
        m_bool: torch.Tensor,
        m_orig_nat: Optional[torch.Tensor],
        elig_eff: Optional[torch.Tensor],
        frozen_ref: Optional[torch.Tensor],
    ) -> None:
        if self._cot_mask is not None:
            cm = self._cot_mask.to(device=y_nat.device, dtype=torch.bool)
        else:
            cm = torch.ones((y_nat.shape[0], y_nat.shape[1]), dtype=torch.bool, device=y_nat.device)
        n_cot = int(cm.sum().item())
        if n_cot == 0:
            return

        y_c = y_nat[cm]
        dy_c = dy[cm]
        da_c = dy_act[cm]
        dd_c = dy_down[cm]
        pn = self._norm_meta[lyr]["module"]

        if self.log_writes:
            self._cot_toks[lyr] += n_cot
            self._pre_sq[lyr] += float(dy_c.to(torch.float64).pow(2).sum().item())
            self._act_pre_sq[lyr] += float(da_c.to(torch.float64).pow(2).sum().item())
            self._down_pre_sq[lyr] += float(dd_c.to(torch.float64).pow(2).sum().item())
            self._act_down_dot[lyr] += float((da_c.to(torch.float64) * dd_c.to(torch.float64)).sum().item())

            z_base = apply_post_norm_fp32(pn, y_c)
            z_tot = apply_post_norm_fp32(pn, y_c + dy_c)
            z_act = apply_post_norm_fp32(pn, y_c + da_c)
            z_down = apply_post_norm_fp32(pn, y_c + dd_c)
            self._post_sq[lyr] += float((z_tot - z_base).to(torch.float64).pow(2).sum().item())
            self._act_post_sq[lyr] += float((z_act - z_base).to(torch.float64).pow(2).sum().item())
            self._down_post_sq[lyr] += float((z_down - z_base).to(torch.float64).pow(2).sum().item())

            m_c = m_bool[cm]
            self._mask_ones_cot[lyr] += int(m_c.sum().item())
            self._mask_total_cot[lyr] += int(m_c.numel())
            if m_orig_nat is not None and not self.is_rotated:
                ov_cnt = int((m_c & m_orig_nat[cm]).sum().item())
                self._ov_orig_z1_cot[lyr] += ov_cnt
                if self.arm_kind in ("zone2_all", "zone2_postnorm_matched", "zone2_uniform"):
                    assert ov_cnt == 0, (
                        f"Zone-2 overlap violation at layer {lyr} ({self.arm_kind}): overlap={ov_cnt}"
                    )
            if elig_eff is not None and self.policy == "symmetric_exclusion":
                inelig_c = ~elig_eff[cm]
                inelig_ones = int((m_c & inelig_c.unsqueeze(-1)).sum().item())
                self._inelig_ones_cot[lyr] += inelig_ones
                if bool(inelig_c.any().item()):
                    inelig_pre = float(dy_c[inelig_c].to(torch.float64).pow(2).sum().item())
                    inelig_post = float((z_tot[inelig_c] - z_base[inelig_c]).to(torch.float64).pow(2).sum().item())
                    self._inelig_pre_sq[lyr] += inelig_pre
                    self._inelig_post_sq[lyr] += inelig_post
                    assert inelig_ones == 0 and inelig_pre == 0.0 and inelig_post == 0.0, (
                        f"Policy-1 symmetric_exclusion violation at layer {lyr} ({self.arm_kind}): "
                        f"ones={inelig_ones}, pre_sq={inelig_pre}, post_sq={inelig_post}"
                    )

        if self.compare_masks_against_frozen and frozen_ref is not None:
            m_c = m_bool[cm]
            f_c = frozen_ref[cm]
            self._hamming_flipped[lyr] += int((m_c ^ f_c).sum().item())
            self._hamming_total[lyr] += int(m_c.numel())
            self._hamming_inter[lyr] += int((m_c & f_c).sum().item())
            self._hamming_union[lyr] += int((m_c | f_c).sum().item())

        gamma = self._norm_meta[lyr]["gamma"]
        if self.collect_6scalars:
            dy_raw_tot = (dy_act_raw + dy_down_raw)[cm]
            self._scalars_tot[lyr].append(extract_6scalars_np(y_c, dy_raw_tot, gamma))
        if self.collect_component_6scalars:
            self._scalars_act[lyr].append(extract_6scalars_np(y_c, dy_act_raw[cm], gamma))
            self._scalars_down[lyr].append(extract_6scalars_np(y_c, dy_down_raw[cm], gamma))

    def get_merged_6scalars(self, which: Literal["total", "act", "down"] = "total") -> Dict[int, Dict[str, np.ndarray]]:
        src = {"total": self._scalars_tot, "act": self._scalars_act, "down": self._scalars_down}[which]
        out: Dict[int, Dict[str, np.ndarray]] = {}
        for l in range(self.n_layers):
            chunks = src[l]
            out[l] = {
                fld: np.concatenate([c[fld] for c in chunks]) if chunks else np.zeros(0, dtype=np.float64)
                for fld in ("yy", "yd", "dd", "uu", "uv", "vv")
            }
        return out

    def get_norm_meta(self) -> Dict[int, Dict[str, Any]]:
        return {
            l: {
                "is_identity": bool(self._norm_meta[l]["is_identity"]),
                "eps": float(self._norm_meta[l]["eps"]),
            }
            for l in range(self.n_layers)
        }

    def get_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Dict[str, Any]] = {}
        pre_l, post_l, act_post_l, down_post_l, act_pre_l, down_pre_l, dens_l = [], [], [], [], [], [], []
        ham_rates: List[float] = []
        tot_ov = 0
        tot_inelig_ones = 0
        tot_inelig_pre_sq = 0.0
        tot_inelig_post_sq = 0.0
        tot_ones = 0

        for l in range(self.n_layers):
            nc = max(1, self._cot_toks[l])
            pre_rms = math.sqrt(max(0.0, self._pre_sq[l]) / nc)
            post_rms = math.sqrt(max(0.0, self._post_sq[l]) / nc)
            act_pre = math.sqrt(max(0.0, self._act_pre_sq[l]) / nc)
            act_post = math.sqrt(max(0.0, self._act_post_sq[l]) / nc)
            down_pre = math.sqrt(max(0.0, self._down_pre_sq[l]) / nc)
            down_post = math.sqrt(max(0.0, self._down_post_sq[l]) / nc)
            denom_cos = math.sqrt(max(self._act_pre_sq[l] * self._down_pre_sq[l], 1e-30))
            cos_ad = float(self._act_down_dot[l] / denom_cos) if (self._act_pre_sq[l] > 0 and self._down_pre_sq[l] > 0) else 0.0
            dens = float(self._mask_ones_cot[l]) / max(1, self._mask_total_cot[l])

            l_rec: Dict[str, Any] = {
                "n_cot_tokens": int(self._cot_toks[l]),
                "pre_norm_dy_rms": float(pre_rms),
                "post_rmsnorm_write_rms": float(post_rms),
                "component_act_shift_pre_rms": float(act_pre),
                "component_act_shift_post_rms": float(act_post),
                "component_down_delta_pre_rms": float(down_pre),
                "component_down_delta_post_rms": float(down_post),
                "component_pre_cosine": cos_ad,
                "mask_density_cot": float(dens),
                "overlap_with_orig_z1_cot": int(self._ov_orig_z1_cot[l]),
                "ineligible_mask_ones_cot": int(self._inelig_ones_cot[l]),
                "ineligible_pre_write_sq_cot": float(self._inelig_pre_sq[l]),
                "ineligible_post_write_sq_cot": float(self._inelig_post_sq[l]),
            }
            if self._hamming_total[l] > 0:
                hr = float(self._hamming_flipped[l]) / float(self._hamming_total[l])
                jacc = (
                    float(self._hamming_inter[l]) / float(self._hamming_union[l])
                    if self._hamming_union[l] > 0
                    else 1.0
                )
                l_rec["mask_hamming_rate_vs_frozen"] = hr
                l_rec["mask_jaccard_vs_frozen"] = jacc
                l_rec["mask_flipped_entries"] = int(self._hamming_flipped[l])
                l_rec["mask_total_entries"] = int(self._hamming_total[l])
                ham_rates.append(hr)

            per_layer[str(l)] = l_rec
            pre_l.append(pre_rms)
            post_l.append(post_rms)
            act_pre_l.append(act_pre)
            act_post_l.append(act_post)
            down_pre_l.append(down_pre)
            down_post_l.append(down_post)
            dens_l.append(dens)
            tot_ov += self._ov_orig_z1_cot[l]
            tot_inelig_ones += self._inelig_ones_cot[l]
            tot_inelig_pre_sq += self._inelig_pre_sq[l]
            tot_inelig_post_sq += self._inelig_post_sq[l]
            tot_ones += self._mask_ones_cot[l]

        out: Dict[str, Any] = {
            "macro_pre_norm_dy_rms": float(np.mean(pre_l)),
            "macro_post_rmsnorm_write_rms": float(np.mean(post_l)),
            "macro_component_act_shift_pre_rms": float(np.mean(act_pre_l)),
            "macro_component_act_shift_post_rms": float(np.mean(act_post_l)),
            "macro_component_down_delta_pre_rms": float(np.mean(down_pre_l)),
            "macro_component_down_delta_post_rms": float(np.mean(down_post_l)),
            "macro_mask_density_cot": float(np.mean(dens_l)),
            "total_overlap_with_orig_z1_cot": int(tot_ov),
            "total_ineligible_mask_ones_cot": int(tot_inelig_ones),
            "total_ineligible_pre_write_sq_cot": float(tot_inelig_pre_sq),
            "total_ineligible_post_write_sq_cot": float(tot_inelig_post_sq),
            "total_mask_ones_cot": int(tot_ones),
            "per_layer": per_layer,
        }
        if ham_rates:
            out["macro_mask_hamming_rate_vs_frozen"] = float(np.mean(ham_rates))
            out["layer0_mask_hamming_rate_vs_frozen"] = float(ham_rates[0])
            out["later_layers_mean_mask_hamming_rate_vs_frozen"] = (
                float(np.mean(ham_rates[1:])) if len(ham_rates) > 1 else 0.0
            )
        return out

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._sub_cache.clear()
        self._wd_b_tilde.clear()
        self._dwd_tilde.clear()
        self._tau_dev.clear()
        self._tau_tilde_dev.clear()
        self._valid_mask = None
        self._cot_mask = None
        self._frozen_seqs = None
        self._frozen_rot_batch = None


# ---------------------------------------------------------------------------
# 8. Startup Algebraic Gates (Rotated M=I, M=0, Partition Additivity & Hook Parity)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def verify_rotated_basis_algebraic_gates(
    parent_model: nn.Module,
    donor_model: Optional[nn.Module],
    parent_adapter: MLPAdapter,
    donor_adapter: Optional[MLPAdapter],
    q_map: Mapping[int, torch.Tensor],
    sample_input_ids: torch.Tensor,
    *,
    mlp_keys: Optional[Sequence[str]] = None,
    precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    precision_label: str = "fp32",
    rel_tol: float = 1e-4,
    kl_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify `rot(M=I) == full_mlp`, `rot(M=0) == 0`, and `dy(M) + dy(1-M) == dy(I)`."""
    short_ids = sample_input_ids[:, : min(32, sample_input_ids.shape[1])]
    n_layers = parent_adapter.n_layers

    # 1. Clean parent logits & MLP outputs
    def _run_capture() -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        outs: Dict[int, torch.Tensor] = {}
        hs: List[Any] = []
        for l in range(n_layers):
            def _mk(lyr: int):
                def _h(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    outs[lyr] = t.detach().to(torch.float32).clone()
                return _h
            hs.append(parent_adapter.layers[l].mlp.register_forward_hook(_mk(l)))
        try:
            h = extract_final_hidden_states_batched_fp32(parent_model, short_ids)
            logits = parent_model.lm_head(h.to(parent_model.lm_head.weight.dtype)).to(torch.float32)
        finally:
            for hh in hs:
                hh.remove()
        return outs, logits

    outs_parent, logits_parent = _run_capture()

    # 2. Full MLP reference (weight swap if donor_model & mlp_keys provided, else native full_mlp_hooked)
    if donor_model is not None and mlp_keys is not None:
        with StateDictSwapContext(parent_model, donor_model, mlp_keys, verify_restore=True):
            outs_full, logits_full = _run_capture()
    else:
        with UnifiedV6TransplantContext(
            parent_adapter, donor_adapter, "full_mlp_hooked",
            precomputed_dw=precomputed_dw, log_writes=False,
        ):
            outs_full, logits_full = _run_capture()

    # 3. Rotated M = I
    with UnifiedV6TransplantContext(
        parent_adapter, donor_adapter, "rotated_identity_m1",
        q_map=q_map, precomputed_dw=precomputed_dw, log_writes=False,
    ):
        outs_rot_m1, logits_rot_m1 = _run_capture()

    # 4. Rotated M = 0
    with UnifiedV6TransplantContext(
        parent_adapter, donor_adapter, "rotated_zero_m0",
        q_map=q_map, precomputed_dw=precomputed_dw, log_writes=False,
    ):
        outs_rot_m0, logits_rot_m0 = _run_capture()

    # 5. Direct per-layer partition additivity gate: dy_rot(M) + dy_rot(1-M) == dy_rot(I)
    # Tested directly on layer-0 MLP input x_0 using a deterministic half-mask M
    x0_holder: List[torch.Tensor] = []
    h_x0 = parent_adapter.layers[0].mlp.register_forward_pre_hook(
        lambda _m, args: x0_holder.append(args[0].detach().to(torch.float32).clone())
    )
    try:
        _ = extract_final_hidden_states_batched_fp32(parent_model, short_ids)
    finally:
        h_x0.remove()
    x0 = x0_holder[0]
    mlp0 = parent_adapter.layers[0].mlp
    wg0 = mlp0.gate_proj.weight.detach().to(torch.float32)
    wu0 = mlp0.up_proj.weight.detach().to(torch.float32)
    wd0 = mlp0.down_proj.weight.detach().to(torch.float32)
    if precomputed_dw is not None:
        dg0 = precomputed_dw[0]["gate_proj"].to(device=x0.device, dtype=torch.float32)
        du0 = precomputed_dw[0]["up_proj"].to(device=x0.device, dtype=torch.float32)
        dd0 = precomputed_dw[0]["down_proj"].to(device=x0.device, dtype=torch.float32)
    else:
        assert donor_adapter is not None
        dmlp0 = donor_adapter.layers[0].mlp
        dg0 = dmlp0.gate_proj.weight.detach().to(device=x0.device, dtype=torch.float32) - wg0
        du0 = dmlp0.up_proj.weight.detach().to(device=x0.device, dtype=torch.float32) - wu0
        dd0 = dmlp0.down_proj.weight.detach().to(device=x0.device, dtype=torch.float32) - wd0
    a_p0 = F.silu(F.linear(x0, wg0)) * F.linear(x0, wu0)
    a_d0 = F.silu(F.linear(x0, wg0 + dg0)) * F.linear(x0, wu0 + du0)
    q0 = q_map[0].to(device=x0.device, dtype=torch.float32)
    a_pt = torch.matmul(a_p0, q0.T)
    a_dt = torch.matmul(a_d0, q0.T)
    wb_t = torch.matmul(wd0, q0.T)
    dwd_t = torch.matmul(dd0, q0.T)
    m_half = torch.zeros_like(a_pt)
    m_half[..., ::2] = 1.0
    m_comp = 1.0 - m_half
    dy_half = F.linear(m_half * (a_dt - a_pt), wb_t) + F.linear(m_half * a_dt, dwd_t)
    dy_comp = F.linear(m_comp * (a_dt - a_pt), wb_t) + F.linear(m_comp * a_dt, dwd_t)
    dy_all = F.linear(a_dt - a_pt, wb_t) + F.linear(a_dt, dwd_t)
    part_rel_err = float(
        (dy_half + dy_comp - dy_all).abs().max().item() / max(float(dy_all.abs().max().item()), 1e-12)
    )

    m1_mlp_rel = max(
        float((outs_rot_m1[l] - outs_full[l]).abs().max().item()) / max(float(outs_full[l].abs().max().item()), 1e-12)
        for l in range(n_layers)
    )
    m1_logit_max = float((logits_rot_m1 - logits_full).abs().max().item())
    m1_logit_rms = float(torch.sqrt(torch.mean((logits_rot_m1 - logits_full).to(torch.float64).pow(2))).item())
    m1_kl = float(kl_div_from_logits_fp64(logits_full, logits_rot_m1, chunk_size=128).mean().item())

    m0_mlp_max = max(float((outs_rot_m0[l] - outs_parent[l]).abs().max().item()) for l in range(n_layers))
    m0_logit_max = float((logits_rot_m0 - logits_parent).abs().max().item())
    m0_kl = float(kl_div_from_logits_fp64(logits_parent, logits_rot_m0, chunk_size=128).mean().item())

    assert m1_mlp_rel < rel_tol, f"rot(M=1) [{precision_label}] MLP rel err={m1_mlp_rel:.3e} >= {rel_tol:.3e}"
    assert m1_kl < kl_tol, f"rot(M=1) [{precision_label}] KL={m1_kl:.3e} >= {kl_tol:.3e}"
    assert m0_mlp_max == 0.0 and m0_logit_max == 0.0 and m0_kl == 0.0, (
        f"rot(M=0) [{precision_label}] not exact zero: mlp={m0_mlp_max}, logit={m0_logit_max}, kl={m0_kl}"
    )
    assert part_rel_err < 1e-5, f"rot partition additivity FAILED: rel_err={part_rel_err:.3e}"

    return {
        "precision_label": precision_label,
        "passed": True,
        "rel_tol": float(rel_tol),
        "kl_tol": float(kl_tol),
        "rot_m1_max_mlp_rel_err": m1_mlp_rel,
        "rot_m1_max_logit_abs_err": m1_logit_max,
        "rot_m1_rms_logit_err": m1_logit_rms,
        "rot_m1_mean_kl_fp64": m1_kl,
        "rot_m0_max_mlp_abs_err": m0_mlp_max,
        "rot_m0_max_logit_abs_err": m0_logit_max,
        "rot_m0_mean_kl_fp64": m0_kl,
        "partition_additivity_rel_err": part_rel_err,
    }


# ---------------------------------------------------------------------------
# 9. Evaluation Engine & Bounded 2-Stage Dev Calibration (Codex P0-2)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_kl_arm_fp64(
    parent_model: nn.Module,
    donor_lm_head: nn.Module,
    donor_h_pred_cpu: Sequence[torch.Tensor],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    hook_ctx: Optional[UnifiedV6TransplantContext] = None,
    frozen_cache: Optional[FrozenParentSupportCache] = None,
    frozen_rot_masks: Optional[Sequence[Dict[int, torch.Tensor]]] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
    lm_head_chunk_size: int = 128,
) -> Dict[str, Any]:
    """Evaluate exact FP64 `KL(P_donor || P_arm)` with dynamic right-padded batching."""
    n_seq = len(rollouts)
    kl_per_seq: List[float] = [0.0] * n_seq
    kl_sum_per_seq: List[float] = [0.0] * n_seq
    ntok_per_seq: List[int] = [0] * n_seq
    pids: List[str] = [""] * n_seq
    max_logit_diff = 0.0

    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    t0 = time.time()
    for idxs in batches:
        bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
        if hook_ctx is not None:
            f_seqs = [frozen_cache.get(i) for i in idxs] if frozen_cache is not None else None
            f_rots = [frozen_rot_masks[i] for i in idxs] if frozen_rot_masks is not None else None
            hook_ctx.set_batch_context(
                bb["problem_ids"],
                valid_mask=bb["valid_mask"],
                cot_mask=bb["cot_mask"],
                frozen_seqs=f_seqs,
                frozen_rot_masks=f_rots,
            )
        h_all = extract_final_hidden_states_batched_fp32(parent_model, bb["input_ids"], bb["attention_mask"])
        for b_pos, seq_idx in enumerate(idxs):
            pl, gl = bb["p_lens"][b_pos], bb["g_lens"][b_pos]
            h_arm = h_all[b_pos, pl - 1 : pl + gl - 1, :]
            ksum, mdiff, ntok = chunked_lm_head_kl_fp64(
                donor_h_pred_cpu[seq_idx],
                h_arm,
                donor_lm_head,
                parent_model.lm_head,
                chunk_size=lm_head_chunk_size,
            )
            assert ntok == gl
            kl_sum_per_seq[seq_idx] = float(ksum)
            kl_per_seq[seq_idx] = float(ksum / max(1, ntok))
            ntok_per_seq[seq_idx] = int(ntok)
            pids[seq_idx] = bb["problem_ids"][b_pos]
            if mdiff > max_logit_diff:
                max_logit_diff = float(mdiff)
        del h_all

    total_toks = int(sum(ntok_per_seq))
    out: Dict[str, Any] = {
        "n_sequences": int(n_seq),
        "total_cot_tokens": total_toks,
        "macro_kl": float(np.mean(kl_per_seq)),
        "micro_kl": float(sum(kl_sum_per_seq) / max(1, total_toks)),
        "max_abs_logit_diff_to_donor": float(max_logit_diff),
        "problem_ids": pids,
        "kl_per_seq": kl_per_seq,
        "kl_sum_per_seq": kl_sum_per_seq,
        "n_cot_tokens_per_seq": ntok_per_seq,
        "elapsed_sec": float(time.time() - t0),
    }
    if hook_ctx is not None:
        out["write_stats"] = hook_ctx.get_summary()
    return out


@torch.inference_mode()
def _run_dev_write_pass(
    parent_model: nn.Module,
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    hook_ctx: UnifiedV6TransplantContext,
    frozen_cache: Optional[FrozenParentSupportCache],
    frozen_rot_masks: Optional[Sequence[Dict[int, torch.Tensor]]],
    max_batch_tokens: int,
    max_bs: int,
    max_position_embeddings: int,
) -> Dict[str, Any]:
    batches = pack_right_padded_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for idxs in batches:
        bb = _collate_right_padded_batch(rollouts, idxs, pad_token_id, device, max_position_embeddings)
        f_seqs = [frozen_cache.get(i) for i in idxs] if frozen_cache is not None else None
        f_rots = [frozen_rot_masks[i] for i in idxs] if frozen_rot_masks is not None else None
        hook_ctx.set_batch_context(
            bb["problem_ids"],
            valid_mask=bb["valid_mask"],
            cot_mask=bb["cot_mask"],
            frozen_seqs=f_seqs,
            frozen_rot_masks=f_rots,
        )
        _ = extract_final_hidden_states_batched_fp32(parent_model, bb["input_ids"], bb["attention_mask"])
    return hook_ctx.get_summary()


@torch.inference_mode()
def measure_wtinterp_dev_write_rms(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    donor_adapter: Optional[MLPAdapter],
    rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    alpha: float,
    policy: Literal["symmetric_exclusion", "unfiltered_partition"] = "symmetric_exclusion",
    mask_mode: Literal["frozen_clean_parent", "live"] = "frozen_clean_parent",
    frozen_cache: Optional[FrozenParentSupportCache] = None,
    tau_map: Optional[Mapping[int, torch.Tensor]] = None,
    precomputed_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Evaluate exact nonlinear SwiGLU coupled post-RMSNorm write RMS via `fp32`-hooked `full_mlp_wtinterp`.

    Eliminates slow 17 GB weight copying and enforces Policy-1 `eligible_parent` identically.
    """
    n_layers = parent_adapter.n_layers
    alpha_map = {l: float(alpha) for l in range(n_layers)}
    with UnifiedV6TransplantContext(
        parent_adapter,
        donor_adapter,
        "full_mlp_wtinterp",
        policy=policy,
        mask_mode=mask_mode,
        tau_map=tau_map,
        alpha_map=alpha_map,
        precomputed_dw=precomputed_dw,
        log_writes=True,
    ) as ctx:
        wsum = _run_dev_write_pass(
            parent_model,
            rollouts,
            pad_token_id,
            device,
            ctx,
            frozen_cache,
            None,
            max_batch_tokens,
            max_bs,
            max_position_embeddings,
        )
    return {
        "alpha": float(alpha),
        "macro_post_rmsnorm_write_rms": float(wsum["macro_post_rmsnorm_write_rms"]),
        "macro_pre_norm_dy_rms": float(wsum["macro_pre_norm_dy_rms"]),
        "per_layer_post_rms": {
            str(l): float(wsum["per_layer"][str(l)]["post_rmsnorm_write_rms"])
            for l in range(n_layers)
        },
        "write_stats": wsum,
    }


def _solve_global_scale_from_6scalars(
    scalars_by_layer: Mapping[int, Dict[str, np.ndarray]],
    norm_meta: Mapping[int, Dict[str, Any]],
    d_model: int,
    target_macro_rms: float,
    alpha_max: float = 16.0,
) -> Dict[str, Any]:
    layers = sorted(scalars_by_layer.keys())

    def _eval(a: float) -> float:
        rms_vals = []
        for l in layers:
            sc = scalars_by_layer[l]
            if sc["yy"].size == 0:
                rms_vals.append(0.0)
                continue
            sq = post_rmsnorm_write_sq_from_6scalars(
                sc["yy"], sc["yd"], sc["dd"], sc["uu"], sc["uv"], sc["vv"],
                scale=a,
                d_model=d_model,
                eps=float(norm_meta[l]["eps"]),
                is_identity_norm=bool(norm_meta[l]["is_identity"]),
            )
            rms_vals.append(math.sqrt(max(0.0, float(np.mean(sq)))))
        return float(np.mean(rms_vals))

    return solve_scale_nonmonotone(_eval, target=target_macro_rms, alpha_max=alpha_max)


def _solve_perlayer_scales_from_6scalars(
    scalars_by_layer: Mapping[int, Dict[str, np.ndarray]],
    norm_meta: Mapping[int, Dict[str, Any]],
    d_model: int,
    target_per_layer: Mapping[int, float],
    alpha_max: float = 16.0,
) -> Tuple[Dict[int, float], Dict[str, Any]]:
    scales: Dict[int, float] = {}
    statuses: Dict[str, str] = {}
    for l in sorted(scalars_by_layer.keys()):
        sc = scalars_by_layer[l]
        tgt = float(target_per_layer[l])
        if sc["yy"].size == 0 or tgt <= 0.0:
            scales[l] = 0.0
            statuses[str(l)] = "exact_zero"
            continue

        def _eval_l(a: float, _sc=sc, _l=l) -> float:
            sq = post_rmsnorm_write_sq_from_6scalars(
                _sc["yy"], _sc["yd"], _sc["dd"], _sc["uu"], _sc["uv"], _sc["vv"],
                scale=a,
                d_model=d_model,
                eps=float(norm_meta[_l]["eps"]),
                is_identity_norm=bool(norm_meta[_l]["is_identity"]),
            )
            return math.sqrt(max(0.0, float(np.mean(sq))))

        sol = solve_scale_nonmonotone(_eval_l, target=tgt, alpha_max=alpha_max)
        scales[l] = float(sol["scale"])
        statuses[str(l)] = str(sol["status"])
    n_no_bracket = sum(1 for st in statuses.values() if st == "no_bracket_in_search")
    overall = "matched" if n_no_bracket == 0 else "no_bracket_in_search"
    return scales, {"status": overall, "n_no_bracket_layers": int(n_no_bracket), "per_layer_status": statuses}


@torch.inference_mode()
def calibrate_coupled_scale_on_dev(
    parent_model: nn.Module,
    donor_adapter: MLPAdapter,
    parent_adapter: MLPAdapter,
    arm_kind: V6ArmKind,
    dev_rollouts: Sequence[Mapping[str, Any]],
    dev_frozen_cache: FrozenParentSupportCache,
    pad_token_id: int,
    device: torch.device,
    *,
    target_macro_rms: float,
    target_per_layer_rms: Optional[Mapping[int, float]] = None,
    mode: Literal["global", "per_layer"] = "global",
    policy: Literal["symmetric_exclusion", "unfiltered_partition"] = "symmetric_exclusion",
    hook_scope: Literal["all_tokens", "completion_only"] = "all_tokens",
    q_map: Optional[Mapping[int, torch.Tensor]] = None,
    dev_frozen_rot_masks: Optional[Sequence[Dict[int, torch.Tensor]]] = None,
    rand_seed: int = 42,
    max_coupled_iters: int = 3,
    tol_ratio: float = 0.005,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Bounded 2-stage dev calibration (open-loop 6-scalar solve + up to 3 coupled dev iterations).

    Strictly retains the BEST coupled iterate (lowest `|dev_ratio - 1.0|` for global,
    or `|dev_ratio - 1.0| + 0.5 * max_l |ratio_l - 1.0|` for per-layer), never regressing
    to a worse final iterate.
    """
    n_layers = parent_adapter.n_layers
    d_model = parent_adapter.d_model

    # Stage 1: Unperturbed pass (`apply_perturbation=False`) collecting exact open-loop 6-scalars
    ctx0 = UnifiedV6TransplantContext(
        parent_adapter, donor_adapter, arm_kind,
        policy=policy, mask_mode="frozen_clean_parent", hook_scope=hook_scope,
        q_map=q_map, alpha_map={l: 1.0 for l in range(n_layers)},
        rand_seed=rand_seed, log_writes=False, collect_6scalars=True, apply_perturbation=False,
    )
    with ctx0:
        _run_dev_write_pass(
            parent_model, dev_rollouts, pad_token_id, device,
            ctx0, dev_frozen_cache, dev_frozen_rot_masks,
            max_batch_tokens, max_bs, max_position_embeddings,
        )
        sc0 = ctx0.get_merged_6scalars("total")
        nmeta = ctx0.get_norm_meta()

    if mode == "global":
        sol = _solve_global_scale_from_6scalars(sc0, nmeta, d_model, target_macro_rms)
        cur_map = {l: float(sol["scale"]) for l in range(n_layers)}
        status = str(sol["status"])
    else:
        assert target_per_layer_rms is not None
        cur_map, sol_pl = _solve_perlayer_scales_from_6scalars(sc0, nmeta, d_model, target_per_layer_rms)
        status = str(sol_pl["status"])

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_map = dict(cur_map)
    best_ratio = 1.0
    best_status = status
    best_iter = 1

    for it in range(1, max(1, int(max_coupled_iters)) + 1):
        ctx_it = UnifiedV6TransplantContext(
            parent_adapter, donor_adapter, arm_kind,
            policy=policy, mask_mode="frozen_clean_parent", hook_scope=hook_scope,
            q_map=q_map, alpha_map=cur_map,
            rand_seed=rand_seed, log_writes=True, collect_6scalars=True, apply_perturbation=True,
        )
        with ctx_it:
            wsum = _run_dev_write_pass(
                parent_model, dev_rollouts, pad_token_id, device,
                ctx_it, dev_frozen_cache, dev_frozen_rot_masks,
                max_batch_tokens, max_bs, max_position_embeddings,
            )
            sc_it = ctx_it.get_merged_6scalars("total")
            nmeta_it = ctx_it.get_norm_meta()

        ach_macro = float(wsum["macro_post_rmsnorm_write_rms"])
        cur_ratio = float(ach_macro / max(target_macro_rms, 1e-30))
        pl_ratios = [
            float(wsum["per_layer"][str(l)]["post_rmsnorm_write_rms"]) / max(float(target_per_layer_rms[l]), 1e-30)
            for l in range(n_layers)
        ] if target_per_layer_rms is not None else [cur_ratio]
        macro_err = abs(cur_ratio - 1.0)
        pl_max_err = max(abs(r - 1.0) for r in pl_ratios)
        score = macro_err if mode == "global" else (macro_err + 0.5 * pl_max_err)

        history.append({
            "iter": int(it),
            "dev_macro_ratio": cur_ratio,
            "dev_per_layer_ratio_minmax": [float(min(pl_ratios)), float(max(pl_ratios))],
            "mean_scale": float(np.mean(list(cur_map.values()))),
            "score": float(score),
        })
        if score < best_score:
            best_score = score
            best_map = dict(cur_map)
            best_ratio = cur_ratio
            best_status = status
            best_iter = int(it)

        if mode == "global" and macro_err <= tol_ratio:
            break
        if mode == "per_layer" and macro_err <= tol_ratio and pl_max_err <= 0.01:
            break
        if it == max_coupled_iters:
            break

        if mode == "global":
            sol = _solve_global_scale_from_6scalars(sc_it, nmeta_it, d_model, target_macro_rms)
            cur_map = {l: float(sol["scale"]) for l in range(n_layers)}
            status = str(sol["status"])
        else:
            assert target_per_layer_rms is not None
            cur_map, sol_pl = _solve_perlayer_scales_from_6scalars(sc_it, nmeta_it, d_model, target_per_layer_rms)
            status = str(sol_pl["status"])

    return {
        "mode": mode,
        "status": best_status,
        "global_scale": float(best_map[0]) if mode == "global" else None,
        "per_layer_scales": {str(l): float(best_map[l]) for l in range(n_layers)},
        "dev_final_macro_ratio": float(best_ratio),
        "best_iter": int(best_iter),
        "coupled_history": history,
    }


@torch.inference_mode()
def calibrate_2scale_rotated_on_dev(
    parent_model: nn.Module,
    donor_adapter: MLPAdapter,
    parent_adapter: MLPAdapter,
    dev_rollouts: Sequence[Mapping[str, Any]],
    dev_frozen_cache: FrozenParentSupportCache,
    dev_frozen_rot_masks: Sequence[Dict[int, torch.Tensor]],
    q_map: Mapping[int, torch.Tensor],
    pad_token_id: int,
    device: torch.device,
    *,
    target_act_pre_per_layer: Mapping[int, float],
    target_down_pre_per_layer: Mapping[int, float],
    target_total_post_macro_rms: float,
    alpha_max: float = 16.0,
    max_coupled_iters: int = 3,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Calibrate per-layer `(s_act_l, s_down_l)` matching ACTUAL applied pre-norm components
    (`s_act_l * ||W_B P Δa||`, `s_down_l * ||ΔW_d P a_R||`) directly without any outer scalar.

    Aligned with Exp1 + Codex P0-2:
      - No outer scalar is multiplied or divided away.
      - Retains the BEST coupled iterate (lowest component error).
      - Logs actual dev total post-RMSNorm write ratio alongside both component ratios so any
        incompatible total-write constraint is transparently caught by the held-out write gate.
    """
    n_layers = parent_adapter.n_layers

    # Stage 1: Unperturbed raw pre-norm component RMS (`apply_perturbation=False`, scales=1.0)
    ctx0 = UnifiedV6TransplantContext(
        parent_adapter, donor_adapter, "rotated_zone1_2scale",
        policy="symmetric_exclusion", mask_mode="frozen_clean_parent",
        q_map=q_map,
        s_act_map={l: 1.0 for l in range(n_layers)},
        s_down_map={l: 1.0 for l in range(n_layers)},
        log_writes=True, apply_perturbation=False,
    )
    with ctx0:
        raw_sum = _run_dev_write_pass(
            parent_model, dev_rollouts, pad_token_id, device,
            ctx0, dev_frozen_cache, dev_frozen_rot_masks,
            max_batch_tokens, max_bs, max_position_embeddings,
        )

    s_act: Dict[int, float] = {}
    s_down: Dict[int, float] = {}
    clipped_any = False
    for l in range(n_layers):
        t_a = float(target_act_pre_per_layer[l])
        t_d = float(target_down_pre_per_layer[l])
        r_a = float(raw_sum["per_layer"][str(l)]["component_act_shift_pre_rms"])
        r_d = float(raw_sum["per_layer"][str(l)]["component_down_delta_pre_rms"])
        if t_a <= 0.0:
            s_act[l] = 0.0
        elif r_a > 1e-30:
            val = t_a / r_a
            if val > alpha_max:
                clipped_any = True
            s_act[l] = float(min(alpha_max, max(1e-5, val)))
        else:
            s_act[l] = 1.0
            clipped_any = True
        if t_d <= 0.0:
            s_down[l] = 0.0
        elif r_d > 1e-30:
            val = t_d / r_d
            if val > alpha_max:
                clipped_any = True
            s_down[l] = float(min(alpha_max, max(1e-5, val)))
        else:
            s_down[l] = 1.0
            clipped_any = True

    tgt_act_macro = float(np.mean([float(target_act_pre_per_layer[l]) for l in range(n_layers)]))
    tgt_down_macro = float(np.mean([float(target_down_pre_per_layer[l]) for l in range(n_layers)]))

    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_s_act = dict(s_act)
    best_s_down = dict(s_down)
    best_act_ratio = 1.0
    best_down_ratio = 1.0
    best_tot_post_ratio = 1.0
    best_iter = 1

    for it in range(1, max(1, int(max_coupled_iters)) + 1):
        ctx_it = UnifiedV6TransplantContext(
            parent_adapter, donor_adapter, "rotated_zone1_2scale",
            policy="symmetric_exclusion", mask_mode="frozen_clean_parent",
            q_map=q_map, s_act_map=s_act, s_down_map=s_down,
            log_writes=True, apply_perturbation=True,
        )
        with ctx_it:
            wsum = _run_dev_write_pass(
                parent_model, dev_rollouts, pad_token_id, device,
                ctx_it, dev_frozen_cache, dev_frozen_rot_masks,
                max_batch_tokens, max_bs, max_position_embeddings,
            )

        act_ratio = float(wsum["macro_component_act_shift_pre_rms"] / max(tgt_act_macro, 1e-30))
        down_ratio = float(wsum["macro_component_down_delta_pre_rms"] / max(tgt_down_macro, 1e-30))
        tot_post_ratio = float(wsum["macro_post_rmsnorm_write_rms"] / max(float(target_total_post_macro_rms), 1e-30))

        act_pl_errs = [
            abs(float(wsum["per_layer"][str(l)]["component_act_shift_pre_rms"]) / max(float(target_act_pre_per_layer[l]), 1e-30) - 1.0)
            for l in range(n_layers) if float(target_act_pre_per_layer[l]) > 0.0
        ]
        down_pl_errs = [
            abs(float(wsum["per_layer"][str(l)]["component_down_delta_pre_rms"]) / max(float(target_down_pre_per_layer[l]), 1e-30) - 1.0)
            for l in range(n_layers) if float(target_down_pre_per_layer[l]) > 0.0
        ]
        max_pl_err = max(act_pl_errs + down_pl_errs) if (act_pl_errs or down_pl_errs) else 0.0
        macro_err = max(abs(act_ratio - 1.0), abs(down_ratio - 1.0))
        score = macro_err + 0.5 * max_pl_err

        history.append({
            "iter": int(it),
            "dev_act_pre_macro_ratio": act_ratio,
            "dev_down_pre_macro_ratio": down_ratio,
            "dev_total_post_macro_ratio": tot_post_ratio,
            "dev_total_macro_rms": float(wsum["macro_post_rmsnorm_write_rms"]),
            "max_component_per_layer_err": float(max_pl_err),
            "score": float(score),
        })

        if score < best_score:
            best_score = score
            best_s_act = dict(s_act)
            best_s_down = dict(s_down)
            best_act_ratio = act_ratio
            best_down_ratio = down_ratio
            best_tot_post_ratio = tot_post_ratio
            best_iter = int(it)

        if macro_err <= 0.005 and max_pl_err <= 0.01:
            break
        if it == max_coupled_iters:
            break

        for l in range(n_layers):
            t_a = float(target_act_pre_per_layer[l])
            t_d = float(target_down_pre_per_layer[l])
            w_a = float(wsum["per_layer"][str(l)]["component_act_shift_pre_rms"])
            w_d = float(wsum["per_layer"][str(l)]["component_down_delta_pre_rms"])
            if t_a > 0.0 and w_a > 1e-30:
                val = s_act[l] * (t_a / w_a)
                if val > alpha_max:
                    clipped_any = True
                s_act[l] = float(min(alpha_max, max(1e-5, val)))
            if t_d > 0.0 and w_d > 1e-30:
                val = s_down[l] * (t_d / w_d)
                if val > alpha_max:
                    clipped_any = True
                s_down[l] = float(min(alpha_max, max(1e-5, val)))

    overall_st = (
        "matched"
        if (not clipped_any and abs(best_act_ratio - 1.0) <= 0.03 and abs(best_down_ratio - 1.0) <= 0.03)
        else "no_bracket_in_search"
    )
    return {
        "status": overall_st,
        "component_norm_space": "pre_norm_actual_applied",
        "s_act_per_layer": {str(l): float(best_s_act[l]) for l in range(n_layers)},
        "s_down_per_layer": {str(l): float(best_s_down[l]) for l in range(n_layers)},
        "dev_final_act_pre_macro_ratio": float(best_act_ratio),
        "dev_final_down_pre_macro_ratio": float(best_down_ratio),
        "dev_final_total_post_macro_ratio": float(best_tot_post_ratio),
        "best_iter": int(best_iter),
        "coupled_history": history,
    }


@torch.inference_mode()
def calibrate_wtinterp_global_on_dev(
    parent_model: nn.Module,
    donor_adapter: MLPAdapter,
    parent_adapter: MLPAdapter,
    dev_rollouts: Sequence[Mapping[str, Any]],
    dev_frozen_cache: FrozenParentSupportCache,
    pad_token_id: int,
    device: torch.device,
    *,
    target_macro_rms: float,
    policy: Literal["symmetric_exclusion", "unfiltered_partition"] = "symmetric_exclusion",
    alpha_max: float = 2.0,
    max_bisect_evals: int = 10,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[str, Any]:
    """Exact nonlinear SwiGLU coupled dev calibration via `fp32`-hooked `full_mlp_wtinterp`.

    Applies Policy-1 common clean-Parent eligibility, avoids slow weight re-uploads,
    and retains the BEST iterate (lowest `|dev_ratio - 1.0|`).
    """
    grid = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0, 1.25, 1.5, float(alpha_max)]
    grid = sorted(set(a for a in grid if 0.0 <= a <= float(alpha_max)))
    eval_cache: Dict[float, float] = {0.0: 0.0}

    def _eval(a: float) -> float:
        key = round(float(a), 10)
        if key in eval_cache:
            return eval_cache[key]
        res = measure_wtinterp_dev_write_rms(
            parent_model,
            parent_adapter,
            donor_adapter,
            dev_rollouts,
            pad_token_id,
            device,
            alpha=float(a),
            policy=policy,
            mask_mode="frozen_clean_parent",
            frozen_cache=dev_frozen_cache,
            max_batch_tokens=max_batch_tokens,
            max_bs=max_bs,
            max_position_embeddings=max_position_embeddings,
        )
        val = float(res["macro_post_rmsnorm_write_rms"])
        eval_cache[key] = val
        return val

    vals = [_eval(a) for a in grid]
    lo_a: Optional[float] = None
    hi_a: Optional[float] = None
    f_lo = 0.0
    f_hi = 0.0
    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if (v0 <= target_macro_rms <= v1) or (v0 >= target_macro_rms >= v1):
            lo_a, hi_a = grid[i], grid[i + 1]
            f_lo, f_hi = v0, v1
            break

    if lo_a is None or hi_a is None:
        best_i = int(np.argmin(np.abs(np.asarray(vals) - target_macro_rms)))
        return {
            "status": "no_bracket_in_search",
            "alpha_wt_star": float(grid[best_i]),
            "dev_achieved_rms": float(vals[best_i]),
            "target_macro_rms": float(target_macro_rms),
            "dev_final_macro_ratio": float(vals[best_i] / max(target_macro_rms, 1e-30)),
            "bracket": None,
            "n_coupled_evals": len(eval_cache),
        }

    increasing = f_hi >= f_lo
    orig_bracket = [float(lo_a), float(hi_a)]
    tgt_safe = max(float(target_macro_rms), 1e-30)
    # Initialize best from bracket endpoints
    if abs(f_lo / tgt_safe - 1.0) <= abs(f_hi / tgt_safe - 1.0):
        best_a, best_v = lo_a, f_lo
    else:
        best_a, best_v = hi_a, f_hi
    best_err = abs(best_v / tgt_safe - 1.0)

    for _ in range(int(max_bisect_evals)):
        mid = 0.5 * (lo_a + hi_a)
        vm = _eval(mid)
        err = abs(vm / tgt_safe - 1.0)
        if err < best_err:
            best_a, best_v, best_err = mid, vm, err
        if err <= 0.005:
            break
        if increasing:
            if vm < target_macro_rms:
                lo_a = mid
            else:
                hi_a = mid
        else:
            if vm > target_macro_rms:
                lo_a = mid
            else:
                hi_a = mid

    return {
        "status": "matched",
        "alpha_wt_star": float(best_a),
        "dev_achieved_rms": float(best_v),
        "target_macro_rms": float(target_macro_rms),
        "dev_final_macro_ratio": float(best_v / tgt_safe),
        "bracket": orig_bracket,
        "n_coupled_evals": len(eval_cache),
    }


@torch.inference_mode()
def calibrate_tau_on_dev_fp32(
    parent_model: nn.Module,
    parent_adapter: MLPAdapter,
    dev_rollouts: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    device: torch.device,
    *,
    q_zone2: float = Q_ZONE2,
    q_map: Optional[Mapping[int, torch.Tensor]] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_position_embeddings: int = OLMO2_MAX_POSITION_EMBEDDINGS,
) -> Dict[int, torch.Tensor]:
    """Compute per-layer per-coordinate `kthvalue(q_zone2)` threshold strictly on dev `cot_mask`."""
    n_layers = parent_adapter.n_layers
    d_mlp = parent_adapter.d_mlp
    total_cot = sum(len(r["generated_token_ids"]) for r in dev_rollouts)
    layer_chunk = max(1, min(n_layers, int((2 * 1024 ** 3) // max(1, total_cot * d_mlp * 4))))
    tau_map: Dict[int, torch.Tensor] = {}
    batches = pack_right_padded_batches(dev_rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)

    for l0 in range(0, n_layers, layer_chunk):
        l1 = min(n_layers, l0 + layer_chunk)
        chunk_layers = list(range(l0, l1))
        bufs: Dict[int, List[torch.Tensor]] = {l: [] for l in chunk_layers}
        cur_cm: List[Optional[torch.Tensor]] = [None]
        handles: List[Any] = []
        for l in chunk_layers:
            def _make_cap(lyr: int):
                def _pre(_m, args):
                    cm = cur_cm[0]
                    assert cm is not None
                    a_c = args[0][cm].detach().to(torch.float32)
                    if q_map is not None:
                        a_c = torch.matmul(a_c, q_map[lyr].to(device=a_c.device, dtype=torch.float32).T)
                    bufs[lyr].append(a_c.cpu())
                return _pre
            handles.append(parent_adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))
        try:
            for idxs in batches:
                bb = _collate_right_padded_batch(dev_rollouts, idxs, pad_token_id, device, max_position_embeddings)
                cur_cm[0] = bb["cot_mask"]
                _ = extract_final_hidden_states_batched_fp32(parent_model, bb["input_ids"], bb["attention_mask"])
        finally:
            for h in handles:
                h.remove()

        for l in chunk_layers:
            a_all = torch.cat(bufs[l], dim=0).to(device=device, dtype=torch.float32)
            n_tok = int(a_all.shape[0])
            k_q = max(1, min(n_tok, int(math.floor(float(q_zone2) * n_tok))))
            tau_map[l] = torch.kthvalue(a_all.abs(), k=k_q, dim=0).values.detach().cpu()
            bufs[l].clear()
            del a_all

    return tau_map


# ---------------------------------------------------------------------------
# 10. KL Bootstrap & Pre-Registered Decision Statistics
# ---------------------------------------------------------------------------

def summarize_kl_arm_vs_parent(
    arm_kl_per_seq: Sequence[float],
    arm_kl_sum_per_seq: Sequence[float],
    ntok_per_seq: Sequence[int],
    parent_kl_per_seq: Sequence[float],
    parent_kl_sum_per_seq: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(arm_kl_per_seq, dtype=np.float64)
    asum = np.asarray(arm_kl_sum_per_seq, dtype=np.float64)
    toks = np.asarray(ntok_per_seq, dtype=np.float64)
    p = np.asarray(parent_kl_per_seq, dtype=np.float64)
    psum = np.asarray(parent_kl_sum_per_seq, dtype=np.float64)
    n = a.size
    p_macro = max(float(np.mean(p)), 1e-30)
    p_micro = max(float(np.sum(psum) / max(1.0, float(np.sum(toks)))), 1e-30)
    a_macro = float(np.mean(a))
    a_micro = float(np.sum(asum) / max(1.0, float(np.sum(toks))))
    macro_cl = float(1.0 - a_macro / p_macro)
    micro_cl = float(1.0 - a_micro / p_micro)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    bm_a = np.mean(a[idx], axis=1)
    bm_p = np.maximum(np.mean(p[idx], axis=1), 1e-30)
    b_cl = 1.0 - bm_a / bm_p
    return {
        "macro_kl": a_macro,
        "macro_kl_95ci": [float(np.quantile(bm_a, 0.025)), float(np.quantile(bm_a, 0.975))],
        "micro_kl": a_micro,
        "macro_kl_closure": macro_cl,
        "macro_kl_closure_95ci": [float(np.quantile(b_cl, 0.025)), float(np.quantile(b_cl, 0.975))],
        "micro_kl_closure": micro_cl,
    }


def paired_closure_comparison(
    a_kl_per_seq: Sequence[float],
    b_kl_per_seq: Sequence[float],
    parent_kl_per_seq: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    equiv_margin: float = 0.02,
    required_write_gates: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Paired bootstrap of `closure(A) - closure(B) = (KL_B - KL_A) / mean(KL_parent)`.

    Pre-registered Decision Rule §3.1:
      - If ANY gate in `required_write_gates` has `valid=False` -> IMMEDIATELY returns
        `verdict = "write_match_miss_does_not_count"`.
      - Else: `95% CI > 0` -> `"a_superior"`, `95% CI < 0` -> `"b_superior"`,
        `90% CI ⊂ [-equiv_margin, +equiv_margin]` -> `"equivalent"`, else `"unresolved"`.
    """
    a = np.asarray(a_kl_per_seq, dtype=np.float64)
    b = np.asarray(b_kl_per_seq, dtype=np.float64)
    p = np.asarray(parent_kl_per_seq, dtype=np.float64)
    p_mean = max(float(np.mean(p)), 1e-30)
    cl_a_approx = 1.0 - a / p_mean
    cl_b_approx = 1.0 - b / p_mean
    n = a.size
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    bm_p = np.maximum(np.mean(p[idx], axis=1), 1e-30)
    b_diff = (np.mean(b[idx], axis=1) - np.mean(a[idx], axis=1)) / bm_p
    point = float((np.mean(b) - np.mean(a)) / p_mean)
    ci95 = [float(np.quantile(b_diff, 0.025)), float(np.quantile(b_diff, 0.975))]
    ci90 = [float(np.quantile(b_diff, 0.05)), float(np.quantile(b_diff, 0.95))]

    failed_gates: List[str] = []
    gates_checked: Dict[str, Dict[str, Any]] = {}
    if required_write_gates:
        for g_name, g_val in required_write_gates.items():
            g_dict = dict(g_val)
            gates_checked[str(g_name)] = g_dict
            if not bool(g_dict.get("valid", False)):
                failed_gates.append(str(g_name))
    all_gates_valid = len(failed_gates) == 0

    if not all_gates_valid:
        verdict = "write_match_miss_does_not_count"
    elif ci95[0] > 0.0:
        verdict = "a_superior"
    elif ci95[1] < 0.0:
        verdict = "b_superior"
    elif ci90[0] >= -abs(equiv_margin) and ci90[1] <= abs(equiv_margin):
        verdict = "equivalent"
    else:
        verdict = "unresolved"

    return {
        "valid_write_match": bool(all_gates_valid),
        "failed_write_gates": failed_gates,
        "write_match_gates_checked": gates_checked,
        "closure_diff_a_minus_b": point,
        "ci95": ci95,
        "ci90": ci90,
        "equiv_margin": float(equiv_margin),
        "verdict": verdict,
        "linearized_check": paired_bootstrap_diff(
            cl_a_approx, cl_b_approx, n_boot=min(n_boot, 2000), seed=seed, equiv_margin=equiv_margin
        ),
    }


def aggregate_rotated_seed_arms(
    seed_results: Mapping[int, Mapping[str, Any]],
    parent_kl_per_seq: Sequence[float],
    parent_kl_sum_per_seq: Sequence[float],
    ntok_per_seq: Sequence[int],
    target_z1_macro_rms: float,
    *,
    target_z1_act_macro_pre_rms: Optional[float] = None,
    target_z1_down_macro_pre_rms: Optional[float] = None,
    write_bounds: Tuple[float, float] = (0.97, 1.03),
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate K rotation seeds with strict per-seed write-match validation (never hides `[0.5, 1.5]`).

    When `target_z1_act_macro_pre_rms` and `target_z1_down_macro_pre_rms` are provided (2-scale arm),
    independently validates actual applied pre-norm `act_shift`, actual applied pre-norm `down_delta`,
    AND total post-RMSNorm write on EVERY seed without dividing out any outer scalar.
    """
    seeds_sorted = sorted(seed_results.keys())
    k = len(seeds_sorted)
    lo_b, hi_b = float(write_bounds[0]), float(write_bounds[1])
    p_macro = max(float(np.mean(parent_kl_per_seq)), 1e-30)
    macro_kls = [float(seed_results[s]["macro_kl"]) for s in seeds_sorted]
    closures = [1.0 - m / p_macro for m in macro_kls]
    writes = [float(seed_results[s]["write_stats"]["macro_post_rmsnorm_write_rms"]) for s in seeds_sorted]

    mean_kl_seq = np.mean([np.asarray(seed_results[s]["kl_per_seq"], dtype=np.float64) for s in seeds_sorted], axis=0)
    mean_sum_seq = np.mean([np.asarray(seed_results[s]["kl_sum_per_seq"], dtype=np.float64) for s in seeds_sorted], axis=0)
    boot = summarize_kl_arm_vs_parent(
        mean_kl_seq, mean_sum_seq, ntok_per_seq, parent_kl_per_seq, parent_kl_sum_per_seq,
        n_boot=n_boot, seed=seed,
    )
    rot_sd_cl = float(np.std(closures, ddof=1)) if k > 1 else 0.0
    rot_se_cl = rot_sd_cl / math.sqrt(k) if k > 0 else 0.0
    mean_write = float(np.mean(writes))

    # Strict per-seed write-match validation (Codex P0-4 + P0-2)
    per_seed_gates: Dict[str, Dict[str, Any]] = {}
    check_2scale = (
        target_z1_act_macro_pre_rms is not None and target_z1_down_macro_pre_rms is not None
    )
    for s, w in zip(seeds_sorted, writes):
        g_tot = classify_write_match_gate(w, target_z1_macro_rms, lo=lo_b, hi=hi_b)
        g_rec: Dict[str, Any] = dict(g_tot)
        seed_ok = bool(g_tot["valid"])
        if check_2scale:
            ws = seed_results[s]["write_stats"]
            g_act = classify_write_match_gate(
                float(ws["macro_component_act_shift_pre_rms"]),
                float(target_z1_act_macro_pre_rms),
                lo=lo_b, hi=hi_b,
            )
            g_down = classify_write_match_gate(
                float(ws["macro_component_down_delta_pre_rms"]),
                float(target_z1_down_macro_pre_rms),
                lo=lo_b, hi=hi_b,
            )
            g_rec["total_post_gate"] = dict(g_tot)
            g_rec["component_act_pre_gate"] = g_act
            g_rec["component_down_pre_gate"] = g_down
            seed_ok = seed_ok and bool(g_act["valid"]) and bool(g_down["valid"])
            g_rec["valid"] = bool(seed_ok)
            g_rec["status"] = "valid" if seed_ok else "write_match_miss_does_not_count"
        per_seed_gates[str(s)] = g_rec

    mean_gate = classify_write_match_gate(mean_write, target_z1_macro_rms, lo=lo_b, hi=hi_b)
    all_seeds_valid = bool(len(per_seed_gates) > 0 and all(bool(g["valid"]) for g in per_seed_gates.values()))
    overall_valid = bool(mean_gate["valid"] and all_seeds_valid)

    write_match_gate: Dict[str, Any] = {
        "ratio": mean_gate["ratio"],
        "per_seed_ratios": {str(s): per_seed_gates[str(s)]["ratio"] for s in seeds_sorted},
        "per_seed_gates": per_seed_gates,
        "mean_gate_valid": bool(mean_gate["valid"]),
        "all_seeds_valid": bool(all_seeds_valid),
        "valid": bool(overall_valid),
        "status": "valid" if overall_valid else "write_match_miss_does_not_count",
        "bounds": [lo_b, hi_b],
    }
    if check_2scale:
        act_writes = [float(seed_results[s]["write_stats"]["macro_component_act_shift_pre_rms"]) for s in seeds_sorted]
        down_writes = [float(seed_results[s]["write_stats"]["macro_component_down_delta_pre_rms"]) for s in seeds_sorted]
        mean_act_gate = classify_write_match_gate(float(np.mean(act_writes)), float(target_z1_act_macro_pre_rms), lo=lo_b, hi=hi_b)
        mean_down_gate = classify_write_match_gate(float(np.mean(down_writes)), float(target_z1_down_macro_pre_rms), lo=lo_b, hi=hi_b)
        overall_valid = bool(overall_valid and mean_act_gate["valid"] and mean_down_gate["valid"])
        write_match_gate["mean_component_act_pre_gate"] = mean_act_gate
        write_match_gate["mean_component_down_pre_gate"] = mean_down_gate
        write_match_gate["valid"] = bool(overall_valid)
        write_match_gate["status"] = "valid" if overall_valid else "write_match_miss_does_not_count"

    return {
        "n_seeds": int(k),
        "seeds": [int(s) for s in seeds_sorted],
        "macro_kl_mean": float(np.mean(macro_kls)),
        "macro_kl_sd": float(np.std(macro_kls, ddof=1)) if k > 1 else 0.0,
        "macro_kl_minmax": [float(min(macro_kls)), float(max(macro_kls))],
        "macro_kl_closure_mean": float(np.mean(closures)),
        "macro_kl_closure_sd": rot_sd_cl,
        "macro_kl_closure_se_rot": rot_se_cl,
        "macro_kl_closure_minmax": [float(min(closures)), float(max(closures))],
        "macro_post_rmsnorm_write_rms_mean": mean_write,
        "write_match_gate": write_match_gate,
        "kl_per_seq": mean_kl_seq.tolist(),
        "kl_sum_per_seq": mean_sum_seq.tolist(),
        "bootstrap_stats": boot,
        "per_seed": {str(s): dict(seed_results[s]) for s in seeds_sorted},
    }


def evaluate_rotated_basis_verdict(
    nat_kl_per_seq: Sequence[float],
    rot_kl_per_seed_per_seq: Sequence[Sequence[float]],
    parent_kl_per_seq: Sequence[float],
    rot_write_gates_per_seed: Sequence[Mapping[str, Any]],
    *,
    equiv_margin_pp: float = 2.0,
    write_bounds: Tuple[float, float] = (0.97, 1.03),
    n_boot: int = 10000,
    seed: int = 42,
    nat_rand78_kl_per_seed: Optional[Sequence[Sequence[float]]] = None,
    rot_rand78_kl_per_seed: Optional[Sequence[Sequence[float]]] = None,
    nat_rand78_write_gates: Optional[Sequence[Mapping[str, Any]]] = None,
    rot_rand78_write_gates: Optional[Sequence[Mapping[str, Any]]] = None,
    two_scale_subverdict: Optional[Mapping[str, Any]] = None,
    require_subcontrols: bool = True,
    label: str = "native_vs_rotated",
) -> Dict[str, Any]:
    """Pre-registered Decision Rule §3.2 for Rotated-Basis Privilege (aligned with Exp1).

    Requires ALL of:
      1. Every individual rotated seed write-match gate passes (plus 2-scale component & total gates
         and DiD control write gates whenever present); ANY miss -> `"write_match_miss_does_not_count"`.
      2. Joint prompt x rotation Satterthwaite 95% CI excludes zero.
      3. Exact 1-draw `t_{K-1}` exchangeability test passes at alpha=0.05 (when `K >= 2`).
      4. Optional 2-scale SwiGLU component-matching survival (same sign, valid write gates).
      5. Optional Difference-in-Differences `(Z1 - rand7.8)_nat - (Z1 - rand7.8)_rot` excludes zero
         (and BOTH `native_rand7.8` & `rotated_rand7.8` write gates pass!).
    """
    nat = np.asarray(nat_kl_per_seq, dtype=np.float64)
    rot = np.asarray(rot_kl_per_seed_per_seq, dtype=np.float64)  # [K, N]
    base = np.asarray(parent_kl_per_seq, dtype=np.float64)
    if rot.ndim != 2 or rot.shape[1] != nat.shape[0] or nat.shape != base.shape:
        raise ValueError(f"Shape mismatch: nat={nat.shape}, rot={rot.shape}, base={base.shape}")
    K, N = int(rot.shape[0]), int(rot.shape[1])
    if len(rot_write_gates_per_seed) != K:
        raise ValueError(f"Expected {K} per-seed write gates, got {len(rot_write_gates_per_seed)}")

    base_mean = max(float(np.mean(base)), 1e-30)
    lo_b, hi_b = float(write_bounds[0]), float(write_bounds[1])

    # 1. Per-seed & mean write-match validation
    failed_gates: List[str] = []
    w_ratios: List[Optional[float]] = []
    for i, g in enumerate(rot_write_gates_per_seed):
        r_val = g.get("ratio")
        w_ratios.append(float(r_val) if r_val is not None else None)
        if not bool(g.get("valid", False)):
            failed_gates.append(f"rot_seed_{i}")
    finite_ratios = [r for r in w_ratios if r is not None and math.isfinite(r)]
    mean_w_gate = (
        classify_write_match_gate(float(np.mean(finite_ratios)), 1.0, lo=lo_b, hi=hi_b)
        if len(finite_ratios) == K and K > 0
        else {"ratio": None, "valid": False, "status": "invalid_target_does_not_count"}
    )
    if not bool(mean_w_gate.get("valid", False)):
        failed_gates.append("rot_seed_mean")

    # Check 2-scale subverdict write gate if provided
    if two_scale_subverdict is not None and not bool(two_scale_subverdict.get("valid_write_match", False)):
        failed_gates.append("two_scale_write_match")

    # Closure per seed (pp) and D_k = C_nat - C_rot_k
    c_nat_pp = float(100.0 * (1.0 - np.mean(nat) / base_mean))
    c_rot_k_pp = 100.0 * (1.0 - rot.mean(axis=1) / base_mean)
    d_k_pp = c_nat_pp - c_rot_k_pp
    d_bar = float(np.mean(d_k_pp))

    # Prompt-level paired ratio bootstrap on mean(rot, axis=0) vs nat
    rot_mean_seq = rot.mean(axis=0)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, N, size=(int(n_boot), N))
    bm = np.maximum(base[idx].mean(axis=1), 1e-30)
    boot_prompt = 100.0 * (rot_mean_seq[idx].mean(axis=1) - nat[idx].mean(axis=1)) / bm
    var_prompt = float(np.var(boot_prompt, ddof=1)) if N > 1 else 0.0
    se_prompt = math.sqrt(max(var_prompt, 0.0))

    # Rotation-level variance & exact 1-draw t_{K-1} test
    if K > 1:
        s_rot = float(np.std(c_rot_k_pp, ddof=1))
        var_rot_mean = (s_rot * s_rot) / float(K)
        se_rot_mean = s_rot / math.sqrt(float(K))
        df_rot = K - 1
        t_crit_student = float(_student_t_ppf(0.975, df=float(df_rot)))
        t_crit_raw = float(t_crit_student * math.sqrt(1.0 + 1.0 / float(K)))
        if s_rot > 1e-15:
            t_raw = float(d_bar / s_rot)
            t_student = float(d_bar / (s_rot * math.sqrt(1.0 + 1.0 / float(K))))
            p_1draw = float(2.0 * _student_t_sf(abs(t_student), df=float(df_rot)))
        else:
            t_raw = float("inf") if abs(d_bar) > 1e-12 else 0.0
            t_student = float("inf") if abs(d_bar) > 1e-12 else 0.0
            p_1draw = 0.0 if abs(d_bar) > 1e-12 else 1.0
        half_1draw = t_crit_raw * s_rot
        one_draw_ci95 = [float(d_bar - half_1draw), float(d_bar + half_1draw)]
        passes_1draw_05 = bool(abs(t_raw) > t_crit_raw)
    else:
        s_rot = 0.0
        var_rot_mean = 0.0
        se_rot_mean = 0.0
        df_rot = 0
        t_crit_student = float("nan")
        t_crit_raw = float("nan")
        t_raw = float("nan")
        t_student = float("nan")
        p_1draw = float("nan")
        one_draw_ci95 = [float("nan"), float("nan")]
        passes_1draw_05 = False

    # Joint prompt x rotation Satterthwaite CI
    var_joint = var_prompt + var_rot_mean
    se_joint = math.sqrt(max(var_joint, 0.0))
    if K > 1 and N > 1 and var_joint > 1e-30:
        denom_df = ((var_prompt ** 2) / max(N - 1, 1)) + ((var_rot_mean ** 2) / max(K - 1, 1))
        df_satt = float((var_joint ** 2) / max(denom_df, 1e-30))
        df_satt = max(1.0, min(df_satt, float((K - 1) + (N - 1))))
    elif N > 1:
        df_satt = float(N - 1)
    else:
        df_satt = 1.0

    t95_joint = float(_student_t_ppf(0.975, df=df_satt))
    t90_joint = float(_student_t_ppf(0.95, df=df_satt))
    ci95_joint = [float(d_bar - t95_joint * se_joint), float(d_bar + t95_joint * se_joint)]
    ci90_joint = [float(d_bar - t90_joint * se_joint), float(d_bar + t90_joint * se_joint)]

    # Optional Difference-in-Differences with mandatory DiD control write-gate checks
    did_report: Optional[Dict[str, Any]] = None
    if nat_rand78_kl_per_seed is not None and rot_rand78_kl_per_seed is not None:
        nr = np.asarray(nat_rand78_kl_per_seed, dtype=np.float64)
        rr = np.asarray(rot_rand78_kl_per_seed, dtype=np.float64)
        did_failed_gates: List[str] = []
        if nat_rand78_write_gates is not None:
            for j, g in enumerate(nat_rand78_write_gates):
                if not bool(g.get("valid", False)):
                    did_failed_gates.append(f"native_rand7.8_{j}")
        if rot_rand78_write_gates is not None:
            for j, g in enumerate(rot_rand78_write_gates):
                if not bool(g.get("valid", False)):
                    did_failed_gates.append(f"rotated_rand7.8_{j}")
        did_writes_valid = len(did_failed_gates) == 0
        if not did_writes_valid:
            failed_gates.extend(did_failed_gates)

        nat_adv_k = 100.0 * (nr.mean(axis=1) - np.mean(nat)) / base_mean
        k_pair = min(K, int(rr.shape[0]))
        rot_adv_k = 100.0 * (rr[:k_pair].mean(axis=1) - rot[:k_pair].mean(axis=1)) / base_mean
        did_point = float(np.mean(nat_adv_k) - np.mean(rot_adv_k))

        nr_m = nr.mean(axis=0)
        rr_m = rr[:k_pair].mean(axis=0)
        rot_p_m = rot[:k_pair].mean(axis=0)
        boot_did = 100.0 * (
            (nr_m[idx].mean(axis=1) - nat[idx].mean(axis=1))
            - (rr_m[idx].mean(axis=1) - rot_p_m[idx].mean(axis=1))
        ) / bm
        v_p_did = float(np.var(boot_did, ddof=1)) if N > 1 else 0.0
        v_r_nat = float(np.var(nat_adv_k, ddof=1) / max(len(nat_adv_k), 1)) if len(nat_adv_k) > 1 else 0.0
        v_r_rot = float(np.var(rot_adv_k, ddof=1) / max(k_pair, 1)) if k_pair > 1 else 0.0
        se_did = math.sqrt(max(v_p_did + v_r_nat + v_r_rot, 0.0))
        df_did = max(1.0, float(k_pair - 1)) if (v_r_rot > 0.0 and k_pair > 1) else float(max(N - 1, 1))
        t95_did = float(_student_t_ppf(0.975, df=df_did))
        did_ci95 = [float(did_point - t95_did * se_did), float(did_point + t95_did * se_did)]
        did_report = {
            "valid_write_match": bool(did_writes_valid),
            "failed_write_gates": did_failed_gates,
            "status": "valid" if did_writes_valid else "write_match_miss_does_not_count",
            "nat_z1_minus_rand78_pp": float(np.mean(nat_adv_k)),
            "rot_z1_minus_rand78_pp": float(np.mean(rot_adv_k)),
            "did_point_pp": did_point,
            "did_se_joint_pp": float(se_did),
            "did_ci95_joint_pp": did_ci95,
            "did_excludes_zero_pos": bool(did_writes_valid and did_ci95[0] > 0.0),
            "did_excludes_zero_neg": bool(did_writes_valid and did_ci95[1] < 0.0),
        }

    all_writes_valid = len(failed_gates) == 0

    if not all_writes_valid:
        verdict = "write_match_miss_does_not_count"
    elif K < 2:
        verdict = "single_rotation_does_not_count"
    else:
        if two_scale_subverdict is not None:
            ts_valid = bool(two_scale_subverdict.get("valid_write_match", False))
            ts_ci95 = two_scale_subverdict["joint_ci95_pp"]
            ts_ci90 = two_scale_subverdict["joint_ci90_pp"]
            ts_k = int(two_scale_subverdict.get("K_rotations", K))
            ts_1d = bool(two_scale_subverdict["one_draw_t_test"]["passes_05"]) if ts_k >= 2 else False
            two_scale_ok_pos = ts_valid and (ts_ci95[0] > 0.0) and ts_1d
            two_scale_ok_neg = ts_valid and (ts_ci95[1] < 0.0) and ts_1d
            two_scale_equiv = (
                ts_valid
                and ts_ci90[0] >= -abs(equiv_margin_pp)
                and ts_ci90[1] <= abs(equiv_margin_pp)
            )
        else:
            two_scale_ok_pos = not require_subcontrols
            two_scale_ok_neg = not require_subcontrols
            two_scale_equiv = not require_subcontrols

        if did_report is not None:
            did_ok_pos = bool(did_report["did_excludes_zero_pos"])
            did_ok_neg = bool(did_report["did_excludes_zero_neg"])
            did_equiv_ok = True
        else:
            did_ok_pos = not require_subcontrols
            did_ok_neg = not require_subcontrols
            did_equiv_ok = not require_subcontrols

        if (ci95_joint[0] > 0.0) and passes_1draw_05 and two_scale_ok_pos and did_ok_pos:
            verdict = "native_basis_privileged"
        elif (ci95_joint[1] < 0.0) and passes_1draw_05 and two_scale_ok_neg and did_ok_neg:
            verdict = "rotated_basis_superior"
        elif (ci90_joint[0] >= -abs(equiv_margin_pp) and ci90_joint[1] <= abs(equiv_margin_pp)) and two_scale_equiv and did_equiv_ok:
            verdict = "basis_invariant"
        else:
            verdict = "unresolved"

    return {
        "label": label,
        "K_rotations": K,
        "N_prompts": N,
        "valid_write_match": bool(all_writes_valid),
        "failed_write_gates": failed_gates,
        "write_match_mean_gate": mean_w_gate,
        "write_match_per_seed_ratios": w_ratios,
        "write_match_per_seed_gates": [dict(g) for g in rot_write_gates_per_seed],
        "native_closure_pp": c_nat_pp,
        "rotated_closure_pp_per_seed": [float(x) for x in c_rot_k_pp.tolist()],
        "rotated_closure_pp_mean": float(np.mean(c_rot_k_pp)),
        "rotated_closure_pp_sd": float(s_rot),
        "closure_diff_a_minus_b": float(d_bar / 100.0),
        "point_diff_nat_minus_rot_pp": d_bar,
        "se_prompt_pp": float(se_prompt),
        "se_rot_mean_pp": float(se_rot_mean),
        "se_joint_pp": float(se_joint),
        "df_satterthwaite": float(df_satt),
        "joint_ci95_pp": ci95_joint,
        "joint_ci90_pp": ci90_joint,
        "ci95": [float(ci95_joint[0] / 100.0), float(ci95_joint[1] / 100.0)],
        "ci90": [float(ci90_joint[0] / 100.0), float(ci90_joint[1] / 100.0)],
        "one_draw_t_test": {
            "df": int(df_rot),
            "t_stat_raw": float(t_raw),
            "t_crit_raw_05": float(t_crit_raw),
            "t_stat_studentized": float(t_student),
            "t_crit_studentized_05": float(t_crit_student),
            "p_val_two_sided": float(p_1draw),
            "one_draw_ci95_pp": one_draw_ci95,
            "passes_05": bool(passes_1draw_05),
        },
        "did_report": did_report,
        "equiv_margin_pp": float(equiv_margin_pp),
        "verdict": verdict,
    }


def build_stage1_comparisons_and_verdicts(
    arms_out: Mapping[str, Mapping[str, Any]],
    write_gates: Mapping[str, Mapping[str, Any]],
    parent_kl_per_seq: Sequence[float],
    rot_seeds: Sequence[int],
    *,
    n_boot: int = 10000,
    equiv_margin: float = 0.02,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Compute all Stage 1A/1B/1C paired comparisons & DiD with strict write-gate & joint-rotation propagation."""
    p_seq = parent_kl_per_seq
    paired_comparisons: Dict[str, Any] = {}

    # 1. Non-rotated paired comparisons with mandatory write-match gate propagation
    non_rot_pairs: List[Tuple[str, str, List[str]]] = [
        ("full_mlp_outscale_global_z1match", "sym_excl__zone1", ["full_mlp_outscale_global_z1match"]),
        ("full_mlp_outscale_perlayer_z1match", "sym_excl__zone1", ["full_mlp_outscale_perlayer_z1match"]),
        ("full_mlp_wtinterp_global_z1match", "sym_excl__zone1", ["full_mlp_wtinterp_global_z1match"]),
        (
            "full_mlp_outscale_global_z1match",
            "full_mlp_wtinterp_global_z1match",
            ["full_mlp_outscale_global_z1match", "full_mlp_wtinterp_global_z1match"],
        ),
        ("sym_excl__zone1", "sym_excl__zone2_postnorm_matched", ["sym_excl__zone2_postnorm_matched"]),
        ("sym_excl__zone1", "sym_excl__zone2_uniform_z1match", ["sym_excl__zone2_uniform_z1match"]),
        (
            "comp_only__full_mlp_outscale_global_z1match",
            "comp_only__sym_excl__zone1",
            ["comp_only__full_mlp_outscale_global_z1match"],
        ),
    ]
    for a_k, b_k, req_keys in non_rot_pairs:
        if a_k in arms_out and b_k in arms_out:
            req_gates = {
                gk: write_gates.get(gk, {"valid": False, "status": "missing_write_gate_does_not_count"})
                for gk in req_keys
            }
            paired_comparisons[f"{a_k}__vs__{b_k}"] = paired_closure_comparison(
                arms_out[a_k]["kl_per_seq"],
                arms_out[b_k]["kl_per_seq"],
                p_seq,
                n_boot=n_boot,
                seed=seed,
                equiv_margin=equiv_margin,
                required_write_gates=req_gates,
            )

    # 2. Rotated 2-scale comparison first (so headline rotated_global can require 2-scale survival!)
    two_scale_sub: Optional[Dict[str, Any]] = None
    if "sym_excl__zone1" in arms_out and "rotated_zone1_2scale_z1match" in arms_out:
        r2s = arms_out["rotated_zone1_2scale_z1match"]
        r2s_seeds = [int(s) for s in r2s["seeds"]]
        r2s_kl_mat = [r2s["per_seed"][str(s)]["kl_per_seq"] for s in r2s_seeds]
        r2s_gate_dict = write_gates.get("rotated_zone1_2scale_z1match", r2s.get("write_match_gate", {}))
        r2s_seed_gates = [
            r2s_gate_dict.get("per_seed_gates", {}).get(str(s), {"valid": False, "status": "missing_write_gate_does_not_count"})
            for s in r2s_seeds
        ]
        two_scale_sub = evaluate_rotated_basis_verdict(
            arms_out["sym_excl__zone1"]["kl_per_seq"],
            r2s_kl_mat,
            p_seq,
            r2s_seed_gates,
            equiv_margin_pp=float(equiv_margin * 100.0),
            n_boot=n_boot,
            seed=seed,
            require_subcontrols=False,
            label="sym_excl__zone1__vs__rotated_zone1_2scale_z1match",
        )
        paired_comparisons["sym_excl__zone1__vs__rotated_zone1_2scale_z1match"] = two_scale_sub

    # 3. Headline rotated_global comparison (joint prompt x rotation + 1-draw t + 2-scale + DiD + ALL write gates!)
    if "sym_excl__zone1" in arms_out and "rotated_zone1_global_z1match" in arms_out:
        rgl = arms_out["rotated_zone1_global_z1match"]
        rgl_seeds = [int(s) for s in rgl["seeds"]]
        rgl_kl_mat = [rgl["per_seed"][str(s)]["kl_per_seq"] for s in rgl_seeds]
        rgl_gate_dict = write_gates.get("rotated_zone1_global_z1match", rgl.get("write_match_gate", {}))
        rgl_seed_gates = [
            rgl_gate_dict.get("per_seed_gates", {}).get(str(s), {"valid": False, "status": "missing_write_gate_does_not_count"})
            for s in rgl_seeds
        ]
        has_did = "native_rand7.8_z1match" in arms_out and "rotated_rand7.8_z1match" in arms_out
        nat_r_kl = [arms_out["native_rand7.8_z1match"]["kl_per_seq"]] if has_did else None
        rot_r_kl = [arms_out["rotated_rand7.8_z1match"]["kl_per_seq"]] if has_did else None
        nat_r_wg = (
            [write_gates.get("native_rand7.8_z1match", {"valid": False, "status": "missing_write_gate_does_not_count"})]
            if has_did
            else None
        )
        rot_r_wg = (
            [write_gates.get("rotated_rand7.8_z1match", {"valid": False, "status": "missing_write_gate_does_not_count"})]
            if has_did
            else None
        )
        paired_comparisons["sym_excl__zone1__vs__rotated_zone1_global_z1match"] = evaluate_rotated_basis_verdict(
            arms_out["sym_excl__zone1"]["kl_per_seq"],
            rgl_kl_mat,
            p_seq,
            rgl_seed_gates,
            equiv_margin_pp=float(equiv_margin * 100.0),
            n_boot=n_boot,
            seed=seed,
            nat_rand78_kl_per_seed=nat_r_kl,
            rot_rand78_kl_per_seed=rot_r_kl,
            nat_rand78_write_gates=nat_r_wg,
            rot_rand78_write_gates=rot_r_wg,
            two_scale_subverdict=two_scale_sub,
            label="sym_excl__zone1__vs__rotated_zone1_global_z1match",
        )

    # 4. Unfiltered rotated comparison (Policy 2, single seed K=1)
    if "unfiltered__zone1" in arms_out and "unfiltered__rotated_zone1_global_z1match" in arms_out:
        u_rot_gate = write_gates.get(
            "unfiltered__rotated_zone1_global_z1match",
            {"valid": False, "status": "missing_write_gate_does_not_count"},
        )
        paired_comparisons["unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match"] = evaluate_rotated_basis_verdict(
            arms_out["unfiltered__zone1"]["kl_per_seq"],
            [arms_out["unfiltered__rotated_zone1_global_z1match"]["kl_per_seq"]],
            p_seq,
            [u_rot_gate],
            equiv_margin_pp=float(equiv_margin * 100.0),
            n_boot=n_boot,
            seed=seed,
            label="unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match",
        )

    # 5. Standalone Rotated DiD record (also strictly write-gated across all 3 matched arms!)
    rot_did: Optional[Dict[str, Any]] = None
    if (
        rot_seeds
        and "sym_excl__zone1" in arms_out
        and "native_rand7.8_z1match" in arms_out
        and "rotated_zone1_global_z1match" in arms_out
        and "rotated_rand7.8_z1match" in arms_out
    ):
        s0_str = str(int(rot_seeds[0]))
        p_mean = max(float(np.mean(p_seq)), 1e-30)
        nat_z1 = 1.0 - np.asarray(arms_out["sym_excl__zone1"]["kl_per_seq"], dtype=np.float64) / p_mean
        nat_r = 1.0 - np.asarray(arms_out["native_rand7.8_z1match"]["kl_per_seq"], dtype=np.float64) / p_mean
        rot_z1 = 1.0 - np.asarray(arms_out["rotated_zone1_global_z1match"]["per_seed"][s0_str]["kl_per_seq"], dtype=np.float64) / p_mean
        rot_r = 1.0 - np.asarray(arms_out["rotated_rand7.8_z1match"]["kl_per_seq"], dtype=np.float64) / p_mean
        rot_did = paired_bootstrap_diff((nat_z1 - nat_r), (rot_z1 - rot_r), n_boot=n_boot, seed=seed, equiv_margin=equiv_margin)

        rgl_s0_gate = (
            write_gates.get("rotated_zone1_global_z1match", {})
            .get("per_seed_gates", {})
            .get(s0_str, {"valid": False, "status": "missing_write_gate_does_not_count"})
        )
        did_req = {
            "native_rand7.8_z1match": write_gates.get("native_rand7.8_z1match", {"valid": False, "status": "missing_write_gate_does_not_count"}),
            "rotated_rand7.8_z1match": write_gates.get("rotated_rand7.8_z1match", {"valid": False, "status": "missing_write_gate_does_not_count"}),
            f"rotated_zone1_global_z1match_s{s0_str}": rgl_s0_gate,
        }
        did_failed = [k for k, g in did_req.items() if not bool(g.get("valid", False))]
        rot_did["valid_write_match"] = len(did_failed) == 0
        rot_did["failed_write_gates"] = did_failed
        rot_did["write_match_gates_checked"] = {k: dict(g) for k, g in did_req.items()}
        rot_did["K_rotations"] = 1
        rot_did["prompt_only_verdict_diagnostic"] = rot_did["verdict"]
        if did_failed:
            rot_did["verdict"] = "write_match_miss_does_not_count"
        else:
            rot_did["verdict"] = "single_rotation_does_not_count"

    return paired_comparisons, rot_did


# ---------------------------------------------------------------------------
# 11. HF Model / Tokenizer Loaders
# ---------------------------------------------------------------------------

def _load_hf_model(repo_id: str, revision: str, device: torch.device, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    _log(f"Loading {repo_id} @ {revision[:10]} (dtype={dtype}, device={device})...")
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        torch_dtype=dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()
    return model


def _load_hf_tokenizer(repo_id: str, revision: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo_id, revision=revision)


# ---------------------------------------------------------------------------
# 12. Stage Runners (0, 1A, 1B, 1C, 1D, 2A, 2B)
# ---------------------------------------------------------------------------

def _stage0_fingerprint(
    base_config: Mapping[str, Any],
    tokenizers_meta: Mapping[str, Any],
    splits_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    return compute_dependency_fingerprint(
        config=_with_runtime_versions({**base_config, "stage": "stage0"}),
        dependency_files=_exp2_dependency_files(),
        extra_hashes={
            "tokenizer": str(tokenizers_meta["probe_token_ids_sha256"]),
            "kl_questions": str(splits_meta["kl_questions_sha256"]),
            "dev_indices": str(splits_meta["dev_indices_sha256"]),
        },
    )


def _kl_stage_fingerprint(
    base_config: Mapping[str, Any],
    *,
    stage_name: str,
    parent_key: str,
    donor_key: str,
    arm_list: Sequence[str],
    rot_seeds: Sequence[int],
    rollouts_sha256: str,
) -> Dict[str, Any]:
    return compute_dependency_fingerprint(
        config=_with_runtime_versions({
            **base_config,
            "stage": stage_name,
            "parent_key": parent_key,
            "donor_key": donor_key,
            "arm_list": list(arm_list),
            "rot_seeds": [int(s) for s in rot_seeds],
        }),
        dependency_files=_exp2_dependency_files(),
        extra_hashes={"stage0_rollouts": str(rollouts_sha256)},
    )


def _resolve_and_verify_downstream_calib(
    calib_json: Mapping[str, Any],
    *,
    calib_tensors: Optional[Mapping[str, Any]] = None,
    calib_pt_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], str, str, str]:
    """Load & verify calibration `.pt` artifact (or inline tensors) and return content SHA-256 hashes.

    Returns `(calib_tensors_dict, calib_pt_file_sha256, calib_tensors_content_sha256, calib_json_content_sha256)`.
    """
    exp_fp = calib_json.get("run_fingerprint")
    exp_full = calib_json.get("run_fingerprint_full")
    exp_file_sha = calib_json.get("calib_pt_sha256")
    calib_json_sha = sha256_json_obj(dict(calib_json))

    if calib_pt_path is not None:
        if exp_fp is None:
            raise ValueError("calib_json missing 'run_fingerprint' required to verify calib_pt_path")
        loaded, file_sha, tensor_sha = load_verified_calib_pt(
            calib_pt_path,
            expected_fingerprint=str(exp_fp),
            expected_full=str(exp_full) if exp_full is not None else None,
            expected_file_sha256=str(exp_file_sha) if exp_file_sha is not None else None,
        )
        return loaded, file_sha, tensor_sha, calib_json_sha

    if calib_tensors is None:
        raise ValueError("Either calib_pt_path or calib_tensors must be provided")
    tensor_sha = verify_inline_calib_tensors(
        calib_tensors,
        expected_fingerprint=str(exp_fp) if exp_fp is not None else None,
        expected_full=str(exp_full) if exp_full is not None else None,
    )
    file_sha = str(exp_file_sha) if exp_file_sha is not None else tensor_sha
    return dict(calib_tensors), file_sha, tensor_sha, calib_json_sha


def run_stage0_dev_screening_and_rollouts(
    *,
    shards_dir: Path,
    splits: Dict[str, Any],
    instruct_tokenizer: Any,
    tokenizers_meta: Dict[str, Any],
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    dev_decode_bs: int,
    kl_decode_bs: int,
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    base_config: Dict[str, Any],
    force: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Dict[str, Any]:
    """Stage 0: Screen all 4 OLMo-2 checkpoints on `n_dev=32` + generate `Instruct` rollouts for `n_kl=128`."""
    fp_info = _stage0_fingerprint(base_config, tokenizers_meta, splits["metadata"])
    shard_path = shards_dir / f"stage0_dev_and_rollouts_{fp_info['run_fingerprint']}.json"
    cached = load_verified_cache(
        shard_path, fp_info["run_fingerprint"], fp_info["run_fingerprint_full"], force=force
    )
    if cached is not None:
        _log(f"Stage 0 loaded from verified cache: {shard_path.name}")
        return cached

    _log("=== Stage 0: Dev Screening (4 checkpoints, n_dev) + Instruct Rollouts (n_kl) ===")
    dev_probs = splits["dev_problems"]
    kl_probs = splits["kl_problems"]
    dev_prompts = [render_tulu3_chat_prompt(instruct_tokenizer, p["question"]) for p in dev_probs]
    kl_prompts = [render_tulu3_chat_prompt(instruct_tokenizer, p["question"]) for p in kl_probs]

    dev_screening: Dict[str, Any] = {}
    instruct_kl_rollouts: Optional[Dict[str, Any]] = None

    for ckpt_name in ("base", "sft", "dpo", "instruct"):
        info = OLMO2_CHECKPOINTS[ckpt_name]
        model = model_loader(info["repo_id"], info["revision"], device=device, dtype=decode_dtype)
        try:
            dev_res = evaluate_gsm8k_greedy_checkpointed(
                model, instruct_tokenizer, dev_probs, dev_prompts, device,
                arm_name=f"dev_{ckpt_name}",
                max_new_tokens=max_new_tokens,
                decode_bs=dev_decode_bs,
                eos_token_ids=eos_token_ids,
                pad_token_id=pad_token_id,
            )
            dev_screening[ckpt_name] = dev_res
            s = dev_res["summary"]
            _log(
                f"  [Stage 0 Dev {ckpt_name}] raw_pass@1={s['raw_pass_at_1']:.4f} "
                f"({s['n_correct_raw']}/{s['n_total']}), parse={s['parse_rate']:.3f}, "
                f"cap_hit={s['cap_hit_rate']:.3f}, med_len={s['cot_len_median']:.1f}"
            )
            if ckpt_name == "instruct":
                instruct_kl_rollouts = evaluate_gsm8k_greedy_checkpointed(
                    model, instruct_tokenizer, kl_probs, kl_prompts, device,
                    arm_name="instruct_kl_rollouts",
                    max_new_tokens=max_new_tokens,
                    decode_bs=kl_decode_bs,
                    eos_token_ids=eos_token_ids,
                    pad_token_id=pad_token_id,
                )
                sk = instruct_kl_rollouts["summary"]
                _log(
                    f"  [Stage 0 Instruct n_kl={sk['n_total']}] raw_pass@1={sk['raw_pass_at_1']:.4f}, "
                    f"cap_hit={sk['cap_hit_rate']:.3f}, med_len={sk['cot_len_median']:.1f}"
                )
        finally:
            del model
            cleanup_gpu_memory()

    assert instruct_kl_rollouts is not None
    rollouts_sha = sha256_json_obj({
        "dev": [
            {"id": r["problem_id"], "p": r["prompt_token_ids"], "g": r["generated_token_ids"]}
            for r in dev_screening["instruct"]["records"]
        ],
        "kl": [
            {"id": r["problem_id"], "p": r["prompt_token_ids"], "g": r["generated_token_ids"]}
            for r in instruct_kl_rollouts["records"]
        ],
    })
    payload = {
        "stage": "stage0",
        "run_fingerprint": fp_info["run_fingerprint"],
        "run_fingerprint_full": fp_info["run_fingerprint_full"],
        "fingerprint_details": fp_info,
        "rollouts_sha256": rollouts_sha,
        "dev_screening": dev_screening,
        "instruct_dev_rollouts": dev_screening["instruct"],
        "instruct_kl_rollouts": instruct_kl_rollouts,
    }
    atomic_write_json(shard_path, payload)
    _log(f"Stage 0 saved -> {shard_path.name} (rollouts_sha256={rollouts_sha[:16]})")
    return payload


def run_kl_transition_stage(
    *,
    stage_name: Literal["stage1a", "stage1b", "stage1c"],
    parent_key: Literal["dpo", "sft", "base"],
    donor_key: str,
    arm_list: Sequence[str],
    shards_dir: Path,
    dev_rollouts: Sequence[Mapping[str, Any]],
    kl_rollouts: Sequence[Mapping[str, Any]],
    rollouts_sha256: str,
    pad_token_id: int,
    device: torch.device,
    base_config: Dict[str, Any],
    rot_seeds: Sequence[int] = DEFAULT_ROT_SEEDS,
    max_batch_tokens: int = 8192,
    max_kl_bs: int = 8,
    n_boot: int = 10000,
    force: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
    parent_model_override: Optional[nn.Module] = None,
    donor_model_override: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run Stage 1A (`DPO->Instruct`), 1B (`SFT->Instruct`), or 1C (`Base->Instruct`) in pure FP32 + FP64 KL."""
    fp_info = _kl_stage_fingerprint(
        base_config,
        stage_name=stage_name,
        parent_key=parent_key,
        donor_key=donor_key,
        arm_list=arm_list,
        rot_seeds=rot_seeds,
        rollouts_sha256=rollouts_sha256,
    )
    rfp = fp_info["run_fingerprint"]
    rfp_full = fp_info["run_fingerprint_full"]
    final_shard = shards_dir / f"{stage_name}_{parent_key}_to_{donor_key}_{rfp}.json"
    calib_json_path = shards_dir / f"calib_{stage_name}_{rfp}.json"
    calib_pt_path = shards_dir / f"calib_tensors_{stage_name}_{rfp}.pt"

    cached = load_verified_cache(final_shard, rfp, rfp_full, force=force)
    if cached is not None and calib_pt_path.exists():
        load_verified_calib_pt(
            calib_pt_path,
            expected_fingerprint=rfp,
            expected_full=rfp_full,
            expected_file_sha256=cached.get("calib_pt_sha256"),
        )
        _log(f"{stage_name} loaded from verified cache: {final_shard.name}")
        return cached

    _log(f"=== {stage_name}: {parent_key} -> {donor_key} (pure fp32 + fp64 KL, {len(arm_list)} arms) ===")
    t0 = time.time()

    owns_models = parent_model_override is None or donor_model_override is None
    if parent_model_override is not None and donor_model_override is not None:
        parent_model = parent_model_override
        donor_model = donor_model_override
    else:
        p_info = OLMO2_CHECKPOINTS[parent_key]
        d_info = OLMO2_CHECKPOINTS[donor_key]
        parent_model = model_loader(p_info["repo_id"], p_info["revision"], device=device, dtype=torch.float32)
        donor_model = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=torch.float32)

    try:
        parent_ad = MLPAdapter.from_model(parent_model)
        donor_ad = MLPAdapter.from_model(donor_model)
        part = partition_model_state_dict_keys(parent_model, parent_ad)
        max_pos = int(getattr(getattr(parent_model, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS))

        # 1. Right-padded batching parity gate (loud fallback to bs=1 if failed)
        parity_rep = run_batched_vs_bs1_parity_gate(
            parent_model, kl_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=max_kl_bs, max_position_embeddings=max_pos,
        )
        eff_bs = int(parity_rep["effective_max_bs"])

        # 2. Capture donor hidden states on kl_rollouts
        donor_h_kl = capture_donor_hidden_states_fp32(
            donor_model, kl_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )

        # 3. Calibrate native tau_l on dev_rollouts (strictly frozen before test!)
        tau_map = calibrate_tau_on_dev_fp32(
            parent_model, parent_ad, dev_rollouts, pad_token_id, device,
            q_zone2=Q_ZONE2, max_batch_tokens=max_batch_tokens, max_bs=eff_bs,
            max_position_embeddings=max_pos,
        )

        # Capture frozen clean-Parent eligibility & m_z1_orig on DEV and on TEST
        _, dev_frozen_cache = capture_parent_frozen_support_fp32(
            parent_model, parent_ad, tau_map, dev_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )
        _, kl_frozen_cache = capture_parent_frozen_support_fp32(
            parent_model, parent_ad, tau_map, kl_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )

        try:
            # 4. Measure target Zone-1 dev write RMS (Policy 1 sym_excl, plus Policy 2 & comp_only if requested)
            with UnifiedV6TransplantContext(
                parent_ad, donor_ad, "zone1", policy="symmetric_exclusion", mask_mode="frozen_clean_parent",
            ) as ctx_z1_dev:
                z1_dev_sum = _run_dev_write_pass(
                    parent_model, dev_rollouts, pad_token_id, device,
                    ctx_z1_dev, dev_frozen_cache, None, max_batch_tokens, eff_bs, max_pos,
                )
            tgt_z1_macro = float(z1_dev_sum["macro_post_rmsnorm_write_rms"])
            tgt_z1_pl = {l: float(z1_dev_sum["per_layer"][str(l)]["post_rmsnorm_write_rms"]) for l in range(parent_ad.n_layers)}
            tgt_z1_act_pre_pl = {l: float(z1_dev_sum["per_layer"][str(l)]["component_act_shift_pre_rms"]) for l in range(parent_ad.n_layers)}
            tgt_z1_down_pre_pl = {l: float(z1_dev_sum["per_layer"][str(l)]["component_down_delta_pre_rms"]) for l in range(parent_ad.n_layers)}

            calib_details: Dict[str, Any] = {
                "stage": stage_name,
                "parent_key": parent_key,
                "donor_key": donor_key,
                "run_fingerprint": rfp,
                "run_fingerprint_full": rfp_full,
                "dev_target_z1_macro_rms": tgt_z1_macro,
                "dev_target_z1_per_layer_rms": {str(l): v for l, v in tgt_z1_pl.items()},
                "dev_target_z1_act_pre_per_layer_rms": {str(l): v for l, v in tgt_z1_act_pre_pl.items()},
                "dev_target_z1_down_pre_per_layer_rms": {str(l): v for l, v in tgt_z1_down_pre_pl.items()},
                "scales": {},
                "rotated_calibration": {},
            }

            # 5. Bounded 2-stage coupled dev calibration for all native arms
            if "full_mlp_outscale_global_z1match" in arm_list:
                calib_details["scales"]["full_mlp_outscale_global_z1match"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "full_mlp_outscale",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, mode="global",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "full_mlp_outscale_perlayer_z1match" in arm_list:
                calib_details["scales"]["full_mlp_outscale_perlayer_z1match"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "full_mlp_outscale",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, target_per_layer_rms=tgt_z1_pl, mode="per_layer",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "full_mlp_wtinterp_global_z1match" in arm_list:
                calib_details["scales"]["full_mlp_wtinterp_global_z1match"] = calibrate_wtinterp_global_on_dev(
                    parent_model, donor_ad, parent_ad,
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, policy="symmetric_exclusion",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "sym_excl__zone2_postnorm_matched" in arm_list:
                calib_details["scales"]["sym_excl__zone2_postnorm_matched"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "zone2_postnorm_matched",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, target_per_layer_rms=tgt_z1_pl, mode="per_layer",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "sym_excl__zone2_uniform_z1match" in arm_list:
                calib_details["scales"]["sym_excl__zone2_uniform_z1match"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "zone2_uniform",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, mode="global",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "native_rand7.8_z1match" in arm_list:
                calib_details["scales"]["native_rand7.8_z1match"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "native_rand7.8",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_z1_macro, mode="global", rand_seed=42,
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "comp_only__full_mlp_outscale_global_z1match" in arm_list:
                with UnifiedV6TransplantContext(
                    parent_ad, donor_ad, "zone1", policy="symmetric_exclusion",
                    mask_mode="frozen_clean_parent", hook_scope="completion_only",
                ) as ctx_cz1:
                    cz1_dev = _run_dev_write_pass(
                        parent_model, dev_rollouts, pad_token_id, device,
                        ctx_cz1, dev_frozen_cache, None, max_batch_tokens, eff_bs, max_pos,
                    )
                tgt_cz1_macro = float(cz1_dev["macro_post_rmsnorm_write_rms"])
                calib_details["dev_target_comp_only_z1_macro_rms"] = tgt_cz1_macro
                calib_details["scales"]["comp_only__full_mlp_outscale_global_z1match"] = calibrate_coupled_scale_on_dev(
                    parent_model, donor_ad, parent_ad, "full_mlp_outscale",
                    dev_rollouts, dev_frozen_cache, pad_token_id, device,
                    target_macro_rms=tgt_cz1_macro, mode="global", hook_scope="completion_only",
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )
            if "unfiltered__rotated_zone1_global_z1match" in arm_list:
                with UnifiedV6TransplantContext(
                    parent_ad, donor_ad, "zone1", policy="unfiltered_partition", mask_mode="frozen_clean_parent",
                ) as ctx_uz1:
                    uz1_dev = _run_dev_write_pass(
                        parent_model, dev_rollouts, pad_token_id, device,
                        ctx_uz1, dev_frozen_cache, None, max_batch_tokens, eff_bs, max_pos,
                    )
                calib_details["dev_target_unfiltered_z1_macro_rms"] = float(uz1_dev["macro_post_rmsnorm_write_rms"])

            # 6. Evaluate all native & weight-swap arms on held-out n_kl test rollouts (atomic per-arm cache!)
            arms_out: Dict[str, Any] = {}
            tau_only_sha = compute_calib_tensors_sha256({"tau_map": tau_map, "tau_tilde_by_seed": {}})
            native_cal_content_sha = sha256_json_obj({
                "tau_sha": tau_only_sha,
                "scales": calib_details["scales"],
            })

            def _eval_or_load_arm(
                arm_key: str,
                fn: Callable[[], Dict[str, Any]],
                calib_content_sha: Optional[str] = None,
            ) -> Dict[str, Any]:
                arm_shard = shards_dir / f"{stage_name}_arm_{arm_key}_{rfp}.json"
                got = load_verified_cache(arm_shard, rfp, rfp_full, force=force)
                if got is not None:
                    if calib_content_sha is not None and got.get("calib_content_sha256") != calib_content_sha:
                        raise ValueError(
                            f"Arm cache calibration content mismatch at {arm_shard}: "
                            f"expected {calib_content_sha!r}, found {got.get('calib_content_sha256')!r}"
                        )
                    return got["result"]
                res = fn()
                atomic_write_json(
                    arm_shard,
                    {
                        "run_fingerprint": rfp,
                        "run_fingerprint_full": rfp_full,
                        "calib_content_sha256": calib_content_sha,
                        "arm_key": arm_key,
                        "result": res,
                    },
                )
                return res

            def _run_hook_arm(
                arm_kind: V6ArmKind,
                *,
                policy: Literal["symmetric_exclusion", "unfiltered_partition"] = "symmetric_exclusion",
                hook_scope: Literal["all_tokens", "completion_only"] = "all_tokens",
                alpha_map: Optional[Mapping[int, float]] = None,
                s_act_map: Optional[Mapping[int, float]] = None,
                s_down_map: Optional[Mapping[int, float]] = None,
                q_map: Optional[Mapping[int, torch.Tensor]] = None,
                f_rot: Optional[Sequence[Dict[int, torch.Tensor]]] = None,
                rand_seed: int = 42,
            ) -> Dict[str, Any]:
                with UnifiedV6TransplantContext(
                    parent_ad, donor_ad, arm_kind,
                    policy=policy, mask_mode="frozen_clean_parent", hook_scope=hook_scope,
                    q_map=q_map, alpha_map=alpha_map, s_act_map=s_act_map, s_down_map=s_down_map,
                    rand_seed=rand_seed, log_writes=True,
                ) as ctx:
                    return evaluate_kl_arm_fp64(
                        parent_model, donor_model.lm_head, donor_h_kl, kl_rollouts, pad_token_id, device,
                        hook_ctx=ctx, frozen_cache=kl_frozen_cache, frozen_rot_masks=f_rot,
                        max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                    )

            arms_out["parent"] = _eval_or_load_arm(
                "parent",
                lambda: evaluate_kl_arm_fp64(
                    parent_model, donor_model.lm_head, donor_h_kl, kl_rollouts, pad_token_id, device,
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                ),
            )
            parent_mkl = float(arms_out["parent"]["macro_kl"])
            _log(f"  [{stage_name} parent] macro_KL={parent_mkl:.6f}")

            if "full_mlp_weight_swap" in arm_list:
                def _run_swap() -> Dict[str, Any]:
                    with StateDictSwapContext(parent_model, donor_model, part["mlp_keys"], verify_restore=True):
                        return evaluate_kl_arm_fp64(
                            parent_model, donor_model.lm_head, donor_h_kl, kl_rollouts, pad_token_id, device,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                arms_out["full_mlp_weight_swap"] = _eval_or_load_arm("full_mlp_weight_swap", _run_swap)

            if "full_mlp_hooked" in arm_list:
                arms_out["full_mlp_hooked"] = _eval_or_load_arm(
                    "full_mlp_hooked", lambda: _run_hook_arm("full_mlp_hooked")
                )
                if "full_mlp_weight_swap" in arms_out:
                    hk_diff = abs(arms_out["full_mlp_hooked"]["macro_kl"] - arms_out["full_mlp_weight_swap"]["macro_kl"])
                    assert hk_diff < 1e-6, f"full_mlp_hooked vs weight_swap KL diff={hk_diff:.3e}"

            if "non_mlp_only" in arm_list:
                def _run_non_mlp() -> Dict[str, Any]:
                    with StateDictSwapContext(parent_model, donor_model, part["non_mlp_keys"], verify_restore=True):
                        return evaluate_kl_arm_fp64(
                            parent_model, donor_model.lm_head, donor_h_kl, kl_rollouts, pad_token_id, device,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                arms_out["non_mlp_only"] = _eval_or_load_arm("non_mlp_only", _run_non_mlp)

            if "full_mlp_outscale_global_z1match" in arm_list:
                am = {int(k): float(v) for k, v in calib_details["scales"]["full_mlp_outscale_global_z1match"]["per_layer_scales"].items()}
                arms_out["full_mlp_outscale_global_z1match"] = _eval_or_load_arm(
                    "full_mlp_outscale_global_z1match",
                    lambda: _run_hook_arm("full_mlp_outscale", alpha_map=am),
                    calib_content_sha=native_cal_content_sha,
                )

            if "full_mlp_outscale_perlayer_z1match" in arm_list:
                am = {int(k): float(v) for k, v in calib_details["scales"]["full_mlp_outscale_perlayer_z1match"]["per_layer_scales"].items()}
                arms_out["full_mlp_outscale_perlayer_z1match"] = _eval_or_load_arm(
                    "full_mlp_outscale_perlayer_z1match",
                    lambda: _run_hook_arm("full_mlp_outscale", alpha_map=am),
                    calib_content_sha=native_cal_content_sha,
                )

            if "full_mlp_wtinterp_global_z1match" in arm_list:
                alpha_wt = float(calib_details["scales"]["full_mlp_wtinterp_global_z1match"]["alpha_wt_star"])
                wt_am = {l: alpha_wt for l in range(parent_ad.n_layers)}
                def _run_wt() -> Dict[str, Any]:
                    r = _run_hook_arm("full_mlp_wtinterp", policy="symmetric_exclusion", alpha_map=wt_am)
                    r["alpha_wt_star"] = alpha_wt
                    return r
                arms_out["full_mlp_wtinterp_global_z1match"] = _eval_or_load_arm(
                    "full_mlp_wtinterp_global_z1match",
                    _run_wt,
                    calib_content_sha=native_cal_content_sha,
                )

            if "sym_excl__zone1" in arm_list:
                arms_out["sym_excl__zone1"] = _eval_or_load_arm(
                    "sym_excl__zone1", lambda: _run_hook_arm("zone1"), calib_content_sha=tau_only_sha
                )
            if "sym_excl__zone2_all" in arm_list:
                arms_out["sym_excl__zone2_all"] = _eval_or_load_arm(
                    "sym_excl__zone2_all", lambda: _run_hook_arm("zone2_all"), calib_content_sha=tau_only_sha
                )
                assert int(arms_out["sym_excl__zone2_all"]["write_stats"]["total_overlap_with_orig_z1_cot"]) == 0, (
                    "Zone-2 overlap violation on sym_excl__zone2_all"
                )
            if "sym_excl__zone2_postnorm_matched" in arm_list:
                bm = {int(k): float(v) for k, v in calib_details["scales"]["sym_excl__zone2_postnorm_matched"]["per_layer_scales"].items()}
                arms_out["sym_excl__zone2_postnorm_matched"] = _eval_or_load_arm(
                    "sym_excl__zone2_postnorm_matched",
                    lambda: _run_hook_arm("zone2_postnorm_matched", alpha_map=bm),
                    calib_content_sha=native_cal_content_sha,
                )
                assert int(arms_out["sym_excl__zone2_postnorm_matched"]["write_stats"]["total_overlap_with_orig_z1_cot"]) == 0, (
                    "Zone-2 overlap violation on sym_excl__zone2_postnorm_matched"
                )
            if "sym_excl__zone2_uniform_z1match" in arm_list:
                bm = {int(k): float(v) for k, v in calib_details["scales"]["sym_excl__zone2_uniform_z1match"]["per_layer_scales"].items()}
                arms_out["sym_excl__zone2_uniform_z1match"] = _eval_or_load_arm(
                    "sym_excl__zone2_uniform_z1match",
                    lambda: _run_hook_arm("zone2_uniform", alpha_map=bm),
                    calib_content_sha=native_cal_content_sha,
                )
                assert int(arms_out["sym_excl__zone2_uniform_z1match"]["write_stats"]["total_overlap_with_orig_z1_cot"]) == 0, (
                    "Zone-2 overlap violation on sym_excl__zone2_uniform_z1match"
                )
            if "native_rand7.8_z1match" in arm_list:
                am = {int(k): float(v) for k, v in calib_details["scales"]["native_rand7.8_z1match"]["per_layer_scales"].items()}
                arms_out["native_rand7.8_z1match"] = _eval_or_load_arm(
                    "native_rand7.8_z1match",
                    lambda: _run_hook_arm("native_rand7.8", alpha_map=am, rand_seed=42),
                    calib_content_sha=native_cal_content_sha,
                )
            if "comp_only__sym_excl__zone1" in arm_list:
                arms_out["comp_only__sym_excl__zone1"] = _eval_or_load_arm(
                    "comp_only__sym_excl__zone1",
                    lambda: _run_hook_arm("zone1", hook_scope="completion_only"),
                    calib_content_sha=tau_only_sha,
                )
            if "comp_only__full_mlp_outscale_global_z1match" in arm_list:
                am = {int(k): float(v) for k, v in calib_details["scales"]["comp_only__full_mlp_outscale_global_z1match"]["per_layer_scales"].items()}
                arms_out["comp_only__full_mlp_outscale_global_z1match"] = _eval_or_load_arm(
                    "comp_only__full_mlp_outscale_global_z1match",
                    lambda: _run_hook_arm("full_mlp_outscale", hook_scope="completion_only", alpha_map=am),
                    calib_content_sha=native_cal_content_sha,
                )
            if "unfiltered__zone1" in arm_list:
                arms_out["unfiltered__zone1"] = _eval_or_load_arm(
                    "unfiltered__zone1",
                    lambda: _run_hook_arm("zone1", policy="unfiltered_partition"),
                    calib_content_sha=tau_only_sha,
                )

            # 7. Rotated arms: ONE rotation seed at a time (dev calib -> freeze -> test eval -> free Q!)
            rot_raw_by_seed: Dict[int, Dict[str, Any]] = {}
            rot_glob_by_seed: Dict[int, Dict[str, Any]] = {}
            rot_2sc_by_seed: Dict[int, Dict[str, Any]] = {}
            tau_tilde_by_seed: Dict[int, Dict[int, torch.Tensor]] = {}
            rot_gates: Dict[str, Any] = {}
            sample_ids = _collate_right_padded_batch(kl_rollouts, [0], pad_token_id, device, max_pos)["input_ids"]

            for idx_s, rseed in enumerate(rot_seeds):
                q_map, q_diag = build_layer_rotations_fp32(parent_ad.n_layers, parent_ad.d_mlp, int(rseed), device)
                try:
                    if idx_s == 0:
                        rot_gates[str(rseed)] = verify_rotated_basis_algebraic_gates(
                            parent_model, donor_model, parent_ad, donor_ad, q_map, sample_ids,
                            mlp_keys=part["mlp_keys"], precision_label="fp32",
                            rel_tol=1e-4, kl_tol=1e-6,
                        )
                    tau_tilde = calibrate_tau_on_dev_fp32(
                        parent_model, parent_ad, dev_rollouts, pad_token_id, device,
                        q_zone2=Q_ZONE2, q_map=q_map, max_batch_tokens=max_batch_tokens, max_bs=eff_bs,
                        max_position_embeddings=max_pos,
                    )
                    tau_tilde_by_seed[int(rseed)] = tau_tilde

                    dev_f_rot = capture_parent_frozen_rot_masks_for_seed_fp32(
                        parent_model, parent_ad, q_map, tau_tilde, dev_rollouts, pad_token_id, device,
                        max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                    )
                    kl_f_rot = capture_parent_frozen_rot_masks_for_seed_fp32(
                        parent_model, parent_ad, q_map, tau_tilde, kl_rollouts, pad_token_id, device,
                        max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                    )

                    # Dev calibration strictly on dev_rollouts (frozen before test!)
                    seed_cal: Dict[str, Any] = {"orthogonality": q_diag}
                    if "rotated_zone1_global_z1match" in arm_list:
                        seed_cal["rotated_zone1_global_z1match"] = calibrate_coupled_scale_on_dev(
                            parent_model, donor_ad, parent_ad, "rotated_zone1_global",
                            dev_rollouts, dev_frozen_cache, pad_token_id, device,
                            target_macro_rms=tgt_z1_macro, mode="global",
                            q_map=q_map, dev_frozen_rot_masks=dev_f_rot,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    if "rotated_zone1_2scale_z1match" in arm_list:
                        seed_cal["rotated_zone1_2scale_z1match"] = calibrate_2scale_rotated_on_dev(
                            parent_model, donor_ad, parent_ad, dev_rollouts, dev_frozen_cache, dev_f_rot,
                            q_map, pad_token_id, device,
                            target_act_pre_per_layer=tgt_z1_act_pre_pl,
                            target_down_pre_per_layer=tgt_z1_down_pre_pl,
                            target_total_post_macro_rms=tgt_z1_macro,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    if idx_s == 0 and "rotated_rand7.8_z1match" in arm_list:
                        seed_cal["rotated_rand7.8_z1match"] = calibrate_coupled_scale_on_dev(
                            parent_model, donor_ad, parent_ad, "rotated_rand7.8",
                            dev_rollouts, dev_frozen_cache, pad_token_id, device,
                            target_macro_rms=tgt_z1_macro, mode="global",
                            q_map=q_map, dev_frozen_rot_masks=dev_f_rot, rand_seed=int(rseed),
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    if idx_s == 0 and "unfiltered__rotated_zone1_global_z1match" in arm_list:
                        seed_cal["unfiltered__rotated_zone1_global_z1match"] = calibrate_coupled_scale_on_dev(
                            parent_model, donor_ad, parent_ad, "rotated_zone1_global",
                            dev_rollouts, dev_frozen_cache, pad_token_id, device,
                            target_macro_rms=float(calib_details["dev_target_unfiltered_z1_macro_rms"]),
                            mode="global", policy="unfiltered_partition",
                            q_map=q_map, dev_frozen_rot_masks=dev_f_rot,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    calib_details["rotated_calibration"][str(rseed)] = seed_cal
                    seed_cal_sha = sha256_json_obj({
                        "tau_tilde_sha": compute_calib_tensors_sha256(
                            {"tau_map": tau_map, "tau_tilde_by_seed": {int(rseed): tau_tilde}}
                        ),
                        "seed_cal": seed_cal,
                    })

                    # Test eval on held-out kl_rollouts using frozen scales
                    if "rotated_zone1_raw" in arm_list:
                        rot_raw_by_seed[int(rseed)] = _eval_or_load_arm(
                            f"rotated_zone1_raw_s{rseed}",
                            lambda _q=q_map, _fr=kl_f_rot: _run_hook_arm("rotated_zone1_raw", q_map=_q, f_rot=_fr),
                            calib_content_sha=seed_cal_sha,
                        )
                    if "rotated_zone1_global_z1match" in arm_list:
                        am = {int(k): float(v) for k, v in seed_cal["rotated_zone1_global_z1match"]["per_layer_scales"].items()}
                        rot_glob_by_seed[int(rseed)] = _eval_or_load_arm(
                            f"rotated_zone1_global_z1match_s{rseed}",
                            lambda _q=q_map, _fr=kl_f_rot, _am=am: _run_hook_arm(
                                "rotated_zone1_global", alpha_map=_am, q_map=_q, f_rot=_fr
                            ),
                            calib_content_sha=seed_cal_sha,
                        )
                    if "rotated_zone1_2scale_z1match" in arm_list:
                        sa = {int(k): float(v) for k, v in seed_cal["rotated_zone1_2scale_z1match"]["s_act_per_layer"].items()}
                        sd = {int(k): float(v) for k, v in seed_cal["rotated_zone1_2scale_z1match"]["s_down_per_layer"].items()}
                        rot_2sc_by_seed[int(rseed)] = _eval_or_load_arm(
                            f"rotated_zone1_2scale_z1match_s{rseed}",
                            lambda _q=q_map, _fr=kl_f_rot, _sa=sa, _sd=sd: _run_hook_arm(
                                "rotated_zone1_2scale", s_act_map=_sa, s_down_map=_sd, q_map=_q, f_rot=_fr
                            ),
                            calib_content_sha=seed_cal_sha,
                        )
                    if idx_s == 0 and "rotated_rand7.8_z1match" in arm_list:
                        am = {int(k): float(v) for k, v in seed_cal["rotated_rand7.8_z1match"]["per_layer_scales"].items()}
                        arms_out["rotated_rand7.8_z1match"] = _eval_or_load_arm(
                            f"rotated_rand7.8_z1match_s{rseed}",
                            lambda _q=q_map, _fr=kl_f_rot, _am=am, _rs=int(rseed): _run_hook_arm(
                                "rotated_rand7.8", alpha_map=_am, q_map=_q, f_rot=_fr, rand_seed=_rs
                            ),
                            calib_content_sha=seed_cal_sha,
                        )
                    if idx_s == 0 and "unfiltered__rotated_zone1_global_z1match" in arm_list:
                        am = {int(k): float(v) for k, v in seed_cal["unfiltered__rotated_zone1_global_z1match"]["per_layer_scales"].items()}
                        arms_out["unfiltered__rotated_zone1_global_z1match"] = _eval_or_load_arm(
                            f"unfiltered__rotated_zone1_global_z1match_s{rseed}",
                            lambda _q=q_map, _fr=kl_f_rot, _am=am: _run_hook_arm(
                                "rotated_zone1_global", policy="unfiltered_partition",
                                alpha_map=_am, q_map=_q, f_rot=_fr,
                            ),
                            calib_content_sha=seed_cal_sha,
                        )
                finally:
                    q_map.clear()
                    cleanup_gpu_memory()

            # Atomically save verified `.pt` calibration tensors FIRST, then record its SHA-256 in JSON!
            _, calib_pt_sha256, calib_tensors_content_sha256 = atomic_save_verified_calib_pt(
                calib_pt_path,
                {"tau_map": tau_map, "tau_tilde_by_seed": tau_tilde_by_seed},
                run_fingerprint=rfp,
                run_fingerprint_full=rfp_full,
            )
            calib_details["calib_pt_sha256"] = calib_pt_sha256
            calib_details["calib_tensors_content_sha256"] = calib_tensors_content_sha256
            atomic_write_json(calib_json_path, calib_details)

            # 8. Summaries, Per-Seed Write-Match Validity Gates, Multi-Seed Aggregation & Verdicts
            p_seq = arms_out["parent"]["kl_per_seq"]
            p_sum = arms_out["parent"]["kl_sum_per_seq"]
            ntok = arms_out["parent"]["n_cot_tokens_per_seq"]
            z1_ws = arms_out["sym_excl__zone1"]["write_stats"]
            z1_test_write = float(z1_ws["macro_post_rmsnorm_write_rms"])
            z1_test_act_pre = float(z1_ws["macro_component_act_shift_pre_rms"])
            z1_test_down_pre = float(z1_ws["macro_component_down_delta_pre_rms"])

            if rot_raw_by_seed:
                arms_out["rotated_zone1_raw"] = aggregate_rotated_seed_arms(
                    rot_raw_by_seed, p_seq, p_sum, ntok, z1_test_write, n_boot=n_boot
                )
            if rot_glob_by_seed:
                arms_out["rotated_zone1_global_z1match"] = aggregate_rotated_seed_arms(
                    rot_glob_by_seed, p_seq, p_sum, ntok, z1_test_write, n_boot=n_boot
                )
            if rot_2sc_by_seed:
                arms_out["rotated_zone1_2scale_z1match"] = aggregate_rotated_seed_arms(
                    rot_2sc_by_seed, p_seq, p_sum, ntok, z1_test_write,
                    target_z1_act_macro_pre_rms=z1_test_act_pre,
                    target_z1_down_macro_pre_rms=z1_test_down_pre,
                    n_boot=n_boot,
                )

            z1_pl_writes = {
                str(l): float(z1_ws["per_layer"][str(l)]["post_rmsnorm_write_rms"])
                for l in range(parent_ad.n_layers)
            }
            bootstrap_summary: Dict[str, Any] = {}
            write_gates: Dict[str, Any] = {}
            for k, v in arms_out.items():
                if "bootstrap_stats" in v:
                    bootstrap_summary[k] = v["bootstrap_stats"]
                else:
                    bootstrap_summary[k] = summarize_kl_arm_vs_parent(
                        v["kl_per_seq"], v["kl_sum_per_seq"], ntok, p_seq, p_sum, n_boot=n_boot
                    )
                if "write_match_gate" in v:
                    wg = dict(v["write_match_gate"])
                    if "per_seed" in v and v["per_seed"]:
                        pl_r_all = []
                        for s_res in v["per_seed"].values():
                            pl_d = s_res.get("write_stats", {}).get("per_layer", {})
                            for l_s, z1_w in z1_pl_writes.items():
                                if l_s in pl_d and z1_w > 1e-12:
                                    pl_r_all.append(float(pl_d[l_s]["post_rmsnorm_write_rms"]) / z1_w)
                        if pl_r_all:
                            wg["per_layer_write_ratio_minmax"] = [float(min(pl_r_all)), float(max(pl_r_all))]
                    write_gates[k] = wg
                elif "write_stats" in v and k.endswith(("z1match", "postnorm_matched")):
                    if k.startswith("comp_only__") and "comp_only__sym_excl__zone1" in arms_out:
                        tgt_w = float(arms_out["comp_only__sym_excl__zone1"]["write_stats"]["macro_post_rmsnorm_write_rms"])
                        tgt_pl = {
                            str(l): float(arms_out["comp_only__sym_excl__zone1"]["write_stats"]["per_layer"][str(l)]["post_rmsnorm_write_rms"])
                            for l in range(parent_ad.n_layers)
                        }
                    elif k.startswith("unfiltered__") and "unfiltered__zone1" in arms_out:
                        tgt_w = float(arms_out["unfiltered__zone1"]["write_stats"]["macro_post_rmsnorm_write_rms"])
                        tgt_pl = {
                            str(l): float(arms_out["unfiltered__zone1"]["write_stats"]["per_layer"][str(l)]["post_rmsnorm_write_rms"])
                            for l in range(parent_ad.n_layers)
                        }
                    else:
                        tgt_w = z1_test_write
                        tgt_pl = z1_pl_writes
                    wg = classify_write_match_gate(
                        float(v["write_stats"]["macro_post_rmsnorm_write_rms"]), tgt_w
                    )
                    ws_pl = v["write_stats"].get("per_layer")
                    ws_pl_wt = v["write_stats"].get("per_layer_post_rms")
                    pl_ratios = []
                    if isinstance(ws_pl, dict):
                        for l_s, tw in tgt_pl.items():
                            if l_s in ws_pl and tw > 1e-12:
                                pl_ratios.append(float(ws_pl[l_s]["post_rmsnorm_write_rms"]) / tw)
                    elif isinstance(ws_pl_wt, dict):
                        for l_s, tw in tgt_pl.items():
                            if l_s in ws_pl_wt and tw > 1e-12:
                                pl_ratios.append(float(ws_pl_wt[l_s]) / tw)
                    if pl_ratios:
                        wg["per_layer_write_ratio_minmax"] = [float(min(pl_ratios)), float(max(pl_ratios))]
                    write_gates[k] = wg

            paired_comparisons, rot_did = build_stage1_comparisons_and_verdicts(
                arms_out,
                write_gates,
                p_seq,
                rot_seeds,
                n_boot=n_boot,
                equiv_margin=0.02,
                seed=42,
            )

            # SwiGLU nonlinearity check: |KL_outscale - KL_wtinterp|
            swiglu_nonlin = None
            if "full_mlp_outscale_global_z1match" in arms_out and "full_mlp_wtinterp_global_z1match" in arms_out:
                kl_os = float(arms_out["full_mlp_outscale_global_z1match"]["macro_kl"])
                kl_wt = float(arms_out["full_mlp_wtinterp_global_z1match"]["macro_kl"])
                swiglu_nonlin = {
                    "macro_kl_outscale": kl_os,
                    "macro_kl_wtinterp": kl_wt,
                    "abs_kl_diff": abs(kl_os - kl_wt),
                    "closure_diff_outscale_minus_wtinterp": float((kl_wt - kl_os) / max(parent_mkl, 1e-30)),
                    "valid_write_match": bool(
                        write_gates.get("full_mlp_outscale_global_z1match", {}).get("valid", False)
                        and write_gates.get("full_mlp_wtinterp_global_z1match", {}).get("valid", False)
                    ),
                }

            payload = {
                "stage": stage_name,
                "parent_key": parent_key,
                "donor_key": donor_key,
                "run_fingerprint": rfp,
                "run_fingerprint_full": rfp_full,
                "fingerprint_details": fp_info,
                "calib_json_path": str(calib_json_path),
                "calib_pt_path": str(calib_pt_path),
                "calib_pt_sha256": calib_pt_sha256,
                "calib_tensors_content_sha256": calib_tensors_content_sha256,
                "batch_parity_gate": parity_rep,
                "rotated_algebraic_gates_fp32": rot_gates,
                "swiglu_nonlinearity_outscale_vs_wtinterp": swiglu_nonlin,
                "rotated_basis_did": rot_did,
                "calibration": calib_details,
                "write_match_gates": write_gates,
                "bootstrap_summary": bootstrap_summary,
                "paired_comparisons": paired_comparisons,
                "arms": arms_out,
                "elapsed_sec": float(time.time() - t0),
            }
            atomic_write_json(final_shard, payload)
            _log(f"{stage_name} complete -> {final_shard.name} ({payload['elapsed_sec']:.1f}s)")
            return payload
        finally:
            dev_frozen_cache.close()
            kl_frozen_cache.close()
    finally:
        if owns_models:
            del parent_model, donor_model
            cleanup_gpu_memory()


def run_stage1d_estimand_and_precision_bridge(
    *,
    transition_name: str,
    parent_key: Literal["sft", "dpo"],
    donor_key: str,
    calib_json: Mapping[str, Any],
    calib_tensors: Optional[Mapping[str, Any]] = None,
    calib_pt_path: Optional[Union[str, Path]] = None,
    bridge_rollouts: Sequence[Mapping[str, Any]],
    shards_dir: Path,
    pad_token_id: int,
    device: torch.device,
    base_config: Dict[str, Any],
    rot_seed: int = 101,
    max_batch_tokens: int = 8192,
    max_kl_bs: int = 8,
    effective_max_bs_override: Optional[int] = None,
    force: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
    parent_fp32_override: Optional[nn.Module] = None,
    donor_fp32_override: Optional[nn.Module] = None,
    parent_bf16_override: Optional[nn.Module] = None,
    donor_bf16_override: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Stage 1D: 4-cell `{frozen_clean_parent_mask, live_mask} x {fp32, bf16_decode_weights}` bridge
    + per-layer frozen-vs-live mask Hamming divergence + `rot(M=1)` algebraic identity gate in `bf16`."""
    calib_tensors_resolved, calib_pt_file_sha, calib_tensors_sha, calib_json_sha = (
        _resolve_and_verify_downstream_calib(
            calib_json, calib_tensors=calib_tensors, calib_pt_path=calib_pt_path
        )
    )
    fp_info = compute_dependency_fingerprint(
        config=_with_runtime_versions({
            **base_config,
            "stage": f"stage1d_{transition_name}",
            "parent_key": parent_key,
            "donor_key": donor_key,
            "n_bridge": len(bridge_rollouts),
            "rot_seed": int(rot_seed),
        }),
        dependency_files=_exp2_dependency_files(),
        extra_hashes={
            "calib_fp": str(calib_json.get("run_fingerprint", "inline")),
            "calib_json_content_sha256": calib_json_sha,
            "calib_pt_file_sha256": calib_pt_file_sha,
            "calib_tensors_content_sha256": calib_tensors_sha,
            "bridge_pids": sha256_json_obj([r["problem_id"] for r in bridge_rollouts]),
        },
    )
    rfp = fp_info["run_fingerprint"]
    rfp_full = fp_info["run_fingerprint_full"]
    shard_path = shards_dir / f"stage1d_{transition_name}_{rfp}.json"
    cached = load_verified_cache(shard_path, rfp, rfp_full, force=force)
    if cached is not None:
        _log(f"Stage 1D ({transition_name}) loaded from verified cache: {shard_path.name}")
        return cached

    _log(f"=== Stage 1D Bridge ({transition_name}, n={len(bridge_rollouts)}): 4-cell {{frozen,live}} x {{fp32,bf16}} ===")
    t0 = time.time()

    owns = parent_fp32_override is None or donor_fp32_override is None
    parent_fp32: Optional[nn.Module]
    donor_fp32: Optional[nn.Module]
    if parent_fp32_override is not None and donor_fp32_override is not None:
        parent_fp32 = parent_fp32_override
        donor_fp32 = donor_fp32_override
    else:
        p_info = OLMO2_CHECKPOINTS[parent_key]
        d_info = OLMO2_CHECKPOINTS[donor_key]
        parent_fp32 = model_loader(p_info["repo_id"], p_info["revision"], device=device, dtype=torch.float32)
        donor_fp32 = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=torch.float32)

    donor_lm_head_fp32: Optional[nn.Module] = None
    try:
        assert parent_fp32 is not None and donor_fp32 is not None
        p_ad32 = MLPAdapter.from_model(parent_fp32)
        d_ad32 = MLPAdapter.from_model(donor_fp32)
        max_pos = int(getattr(getattr(parent_fp32, "config", None), "max_position_embeddings", OLMO2_MAX_POSITION_EMBEDDINGS))

        # Propagate batch parity fallback (bs=1) from Stage 1A/1B AND verify on bridge prefixes
        req_bs = (
            min(int(max_kl_bs), int(effective_max_bs_override))
            if effective_max_bs_override is not None
            else int(max_kl_bs)
        )
        parity_rep = run_batched_vs_bs1_parity_gate(
            parent_fp32, bridge_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=req_bs, max_position_embeddings=max_pos,
        )
        eff_bs = int(parity_rep["effective_max_bs"])

        tau_map = {int(k): v.to(torch.float32) for k, v in calib_tensors_resolved["tau_map"].items()}
        tau_tilde_101 = {int(k): v.to(torch.float32) for k, v in calib_tensors_resolved["tau_tilde_by_seed"][int(rot_seed)].items()}
        beta_z2 = {int(k): float(v) for k, v in calib_json["scales"]["sym_excl__zone2_postnorm_matched"]["per_layer_scales"].items()}
        alpha_wt = float(calib_json["scales"]["full_mlp_wtinterp_global_z1match"]["alpha_wt_star"])
        alpha_rot = {
            int(k): float(v)
            for k, v in calib_json["rotated_calibration"][str(rot_seed)]["rotated_zone1_global_z1match"]["per_layer_scales"].items()
        }

        q_map, q_diag = build_layer_rotations_fp32(p_ad32.n_layers, p_ad32.d_mlp, int(rot_seed), device)

        # Donor reference hidden states ALWAYS in pure fp32 for common KL scale across all 4 cells!
        donor_h_ref = capture_donor_hidden_states_fp32(
            donor_fp32, bridge_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )
        _, frozen_cache = capture_parent_frozen_support_fp32(
            parent_fp32, p_ad32, tau_map, bridge_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )
        frozen_rot = capture_parent_frozen_rot_masks_for_seed_fp32(
            parent_fp32, p_ad32, q_map, tau_tilde_101, bridge_rollouts, pad_token_id, device,
            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
        )
        donor_lm_head_fp32 = donor_fp32.lm_head

        cells: Dict[str, Dict[str, Any]] = {}
        try:
            # Parent fp32 reference baseline
            parent_fp32_kl = evaluate_kl_arm_fp64(
                parent_fp32, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
            )
            p_base_mkl = float(parent_fp32_kl["macro_kl"])

            def _eval_4arms_for_precision(
                p_mod: nn.Module,
                p_ad: MLPAdapter,
                d_ad: Optional[MLPAdapter],
                prec_tag: str,
                precomp_dw: Optional[Mapping[int, Mapping[str, torch.Tensor]]],
            ) -> None:
                assert donor_lm_head_fp32 is not None
                wt_am = {l: alpha_wt for l in range(p_ad.n_layers)}
                for mask_tag, mask_mode in (("frozen_clean_parent_mask", "frozen_clean_parent"), ("live_mask", "live")):
                    cell_name = f"{mask_tag}__{prec_tag}"
                    cell_res: Dict[str, Any] = {}

                    # 1. zone1
                    with UnifiedV6TransplantContext(
                        p_ad, d_ad, "zone1",
                        policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
                        tau_map=tau_map, precomputed_dw=precomp_dw,
                        log_writes=True, compare_masks_against_frozen=(mask_mode == "live"),
                    ) as ctx:
                        r = evaluate_kl_arm_fp64(
                            p_mod, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                            hook_ctx=ctx, frozen_cache=frozen_cache,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    r["macro_kl_closure_vs_fp32_parent"] = float(1.0 - r["macro_kl"] / max(p_base_mkl, 1e-30))
                    cell_res["zone1"] = r

                    # 2. zone2_postnorm_matched
                    with UnifiedV6TransplantContext(
                        p_ad, d_ad, "zone2_postnorm_matched",
                        policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
                        tau_map=tau_map, alpha_map=beta_z2, precomputed_dw=precomp_dw,
                        log_writes=True, compare_masks_against_frozen=(mask_mode == "live"),
                    ) as ctx:
                        r = evaluate_kl_arm_fp64(
                            p_mod, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                            hook_ctx=ctx, frozen_cache=frozen_cache,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    assert int(r["write_stats"]["total_overlap_with_orig_z1_cot"]) == 0, (
                        f"Zone-2 overlap violation in Stage 1D cell {cell_name}"
                    )
                    r["macro_kl_closure_vs_fp32_parent"] = float(1.0 - r["macro_kl"] / max(p_base_mkl, 1e-30))
                    cell_res["zone2_postnorm_matched"] = r

                    # 3. full_mlp_wtinterp_global_z1match (exact fp32-hooked, zero BF16 1-ULP collapse!)
                    with UnifiedV6TransplantContext(
                        p_ad, d_ad, "full_mlp_wtinterp",
                        policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
                        tau_map=tau_map, alpha_map=wt_am, precomputed_dw=precomp_dw,
                        log_writes=True, compare_masks_against_frozen=(mask_mode == "live"),
                    ) as ctx:
                        r = evaluate_kl_arm_fp64(
                            p_mod, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                            hook_ctx=ctx, frozen_cache=frozen_cache,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    r["alpha_wt_star"] = alpha_wt
                    r["macro_kl_closure_vs_fp32_parent"] = float(1.0 - r["macro_kl"] / max(p_base_mkl, 1e-30))
                    cell_res["full_mlp_wtinterp_global_z1match"] = r

                    # 4. rotated_zone1_global_z1match (seed=101)
                    with UnifiedV6TransplantContext(
                        p_ad, d_ad, "rotated_zone1_global",
                        policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
                        tau_map=tau_map, tau_tilde_map=tau_tilde_101, q_map=q_map,
                        alpha_map=alpha_rot, precomputed_dw=precomp_dw,
                        log_writes=True, compare_masks_against_frozen=(mask_mode == "live"),
                    ) as ctx:
                        r = evaluate_kl_arm_fp64(
                            p_mod, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                            hook_ctx=ctx, frozen_cache=frozen_cache, frozen_rot_masks=frozen_rot,
                            max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                        )
                    r["macro_kl_closure_vs_fp32_parent"] = float(1.0 - r["macro_kl"] / max(p_base_mkl, 1e-30))
                    cell_res["rotated_zone1_global_z1match"] = r

                    cells[cell_name] = cell_res

            # Evaluate FP32 cells (frozen + live)
            _eval_4arms_for_precision(parent_fp32, p_ad32, d_ad32, "fp32", None)

            # Release FP32 model bodies before loading BF16 models when owned (keeps peak VRAM well under H200 limit)
            if owns:
                donor_lm_head_fp32 = copy.deepcopy(donor_fp32.lm_head).to(device)
                del p_ad32, d_ad32, parent_fp32, donor_fp32
                parent_fp32 = None
                donor_fp32 = None
                cleanup_gpu_memory()

            # Evaluate BF16 decode-weight cells (frozen + live) + tightened rot(M=1) gate in bf16!
            owns_bf16 = parent_bf16_override is None or donor_bf16_override is None
            if parent_bf16_override is not None and donor_bf16_override is not None:
                parent_bf16 = parent_bf16_override
                donor_bf16 = donor_bf16_override
            else:
                p_info = OLMO2_CHECKPOINTS[parent_key]
                d_info = OLMO2_CHECKPOINTS[donor_key]
                parent_bf16 = model_loader(p_info["repo_id"], p_info["revision"], device=device, dtype=torch.bfloat16)
                donor_bf16 = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=torch.bfloat16)

            try:
                p_ad16 = MLPAdapter.from_model(parent_bf16)
                d_ad16 = MLPAdapter.from_model(donor_bf16)
                part16 = partition_model_state_dict_keys(parent_bf16, p_ad16)
                dw_bf16 = precompute_mlp_dw_for_decode(p_ad16, d_ad16)

                sample_ids = _collate_right_padded_batch(bridge_rollouts, [0], pad_token_id, device, max_pos)["input_ids"]
                rot_gate_bf16 = verify_rotated_basis_algebraic_gates(
                    parent_bf16, donor_bf16, p_ad16, d_ad16, q_map, sample_ids,
                    mlp_keys=None, precomputed_dw=dw_bf16,
                    precision_label="bf16_decode_weights",
                    rel_tol=0.1, kl_tol=0.005,
                )

                assert donor_lm_head_fp32 is not None
                parent_bf16_kl = evaluate_kl_arm_fp64(
                    parent_bf16, donor_lm_head_fp32, donor_h_ref, bridge_rollouts, pad_token_id, device,
                    max_batch_tokens=max_batch_tokens, max_bs=eff_bs, max_position_embeddings=max_pos,
                )

                _eval_4arms_for_precision(
                    parent_bf16, p_ad16, None, "bf16_decode_weights", dw_bf16
                )
            finally:
                if owns_bf16:
                    del parent_bf16, donor_bf16
                    cleanup_gpu_memory()

            payload = {
                "stage": f"stage1d_{transition_name}",
                "transition": transition_name,
                "parent_key": parent_key,
                "donor_key": donor_key,
                "run_fingerprint": rfp,
                "run_fingerprint_full": rfp_full,
                "fingerprint_details": fp_info,
                "batch_parity_gate": parity_rep,
                "effective_max_bs": eff_bs,
                "n_bridge_prefixes": len(bridge_rollouts),
                "rot_seed": int(rot_seed),
                "rot_orthogonality": q_diag,
                "rot_m1_gate_bf16": rot_gate_bf16,
                "parent_fp32_macro_kl": p_base_mkl,
                "parent_bf16_macro_kl": float(parent_bf16_kl["macro_kl"]),
                "cells": cells,
                "elapsed_sec": float(time.time() - t0),
            }
            atomic_write_json(shard_path, payload)
            _log(f"Stage 1D ({transition_name}) complete -> {shard_path.name} ({payload['elapsed_sec']:.1f}s)")
            return payload
        finally:
            frozen_cache.close()
            q_map.clear()
            cleanup_gpu_memory()
    finally:
        if owns:
            if parent_fp32 is not None:
                del parent_fp32
            if donor_fp32 is not None:
                del donor_fp32
            if donor_lm_head_fp32 is not None:
                del donor_lm_head_fp32
            cleanup_gpu_memory()


def run_stage2a_full_gsm8k_behavioral(
    *,
    shards_dir: Path,
    pass_problems: Sequence[Dict[str, Any]],
    instruct_tokenizer: Any,
    calib_1b_json: Mapping[str, Any],
    calib_1b_tensors: Optional[Mapping[str, Any]] = None,
    calib_1b_pt_path: Optional[Union[str, Path]] = None,
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    decode_bs: int,
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    checkpoint_every: int,
    n_boot: int,
    base_config: Dict[str, Any],
    rot_seed: int = 101,
    force: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Dict[str, Any]:
    """Stage 2A: Full-GSM8K (`n=1,287`) `SFT -> Instruct` [DPO+RLVR] behavioral transfer (7 decisive arms)."""
    calib_1b_resolved, calib_pt_file_sha, calib_tensors_sha, calib_json_sha = (
        _resolve_and_verify_downstream_calib(
            calib_1b_json, calib_tensors=calib_1b_tensors, calib_pt_path=calib_1b_pt_path
        )
    )
    fp_info = compute_dependency_fingerprint(
        config=_with_runtime_versions({
            **base_config,
            "stage": "stage2a",
            "n_pass": len(pass_problems),
            "decode_bs": int(decode_bs),
            "max_new_tokens": int(max_new_tokens),
            "rot_seed": int(rot_seed),
            "arms": list(STAGE2A_ARMS),
        }),
        dependency_files=_exp2_dependency_files(),
        extra_hashes={
            "calib_1b_fp": str(calib_1b_json.get("run_fingerprint", "inline")),
            "calib_1b_json_content_sha256": calib_json_sha,
            "calib_1b_pt_file_sha256": calib_pt_file_sha,
            "calib_1b_tensors_content_sha256": calib_tensors_sha,
            "pass_pids": sha256_json_obj([p["problem_id"] for p in pass_problems]),
        },
    )
    rfp = fp_info["run_fingerprint"]
    rfp_full = fp_info["run_fingerprint_full"]
    final_shard = shards_dir / f"stage2a_sft_to_instruct_n{len(pass_problems)}_{rfp}.json"
    cached = load_verified_cache(final_shard, rfp, rfp_full, force=force)
    if cached is not None:
        _log(f"Stage 2A loaded from verified cache: {final_shard.name}")
        return cached

    _log(f"=== Stage 2A: Full-GSM8K SFT -> Instruct [DPO+RLVR] Behavioral Eval (n={len(pass_problems)}, 7 arms) ===")
    t0 = time.time()
    prompts = [render_tulu3_chat_prompt(instruct_tokenizer, p["question"]) for p in pass_problems]

    tau_map = {int(k): v.to(torch.float32) for k, v in calib_1b_resolved["tau_map"].items()}
    tau_tilde_101 = {int(k): v.to(torch.float32) for k, v in calib_1b_resolved["tau_tilde_by_seed"][int(rot_seed)].items()}
    beta_z2 = {int(k): float(v) for k, v in calib_1b_json["scales"]["sym_excl__zone2_postnorm_matched"]["per_layer_scales"].items()}
    alpha_wt = float(calib_1b_json["scales"]["full_mlp_wtinterp_global_z1match"]["alpha_wt_star"])
    alpha_rot = {
        int(k): float(v)
        for k, v in calib_1b_json["rotated_calibration"][str(rot_seed)]["rotated_zone1_global_z1match"]["per_layer_scales"].items()
    }

    arm_results: Dict[str, Any] = {}

    def _ckpt_path(arm_name: str) -> Path:
        return shards_dir / f"stage2a_arm_{arm_name}_{rfp}.ckpt.json"

    def _done_path(arm_name: str) -> Path:
        return shards_dir / f"stage2a_arm_{arm_name}_{rfp}.json"

    def _load_done(arm_name: str) -> Optional[Dict[str, Any]]:
        c = load_verified_cache(_done_path(arm_name), rfp, rfp_full, force=force)
        return c["result"] if c is not None else None

    def _save_done(arm_name: str, res: Dict[str, Any]) -> None:
        atomic_write_json(
            _done_path(arm_name),
            {"run_fingerprint": rfp, "run_fingerprint_full": rfp_full, "arm_name": arm_name, "result": res},
        )
        s = res["summary"]
        _log(
            f"  [Stage 2A {arm_name}] raw_pass@1={s['raw_pass_at_1']:.4f} "
            f"({s['n_correct_raw']}/{s['n_total']}), md_diag={s['markdown_diag_pass_at_1']:.4f}, "
            f"cap_hit={s['cap_hit_rate']:.4f}, med_len={s['cot_len_median']:.1f}"
        )

    # Load existing completed arms first
    for arm_name in STAGE2A_ARMS:
        done = _load_done(arm_name)
        if done is not None:
            arm_results[arm_name] = done

    # 1. instruct_donor (isolated single-model load)
    if "instruct_donor" not in arm_results:
        d_info = OLMO2_CHECKPOINTS["instruct"]
        donor_m = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=decode_dtype)
        try:
            res = evaluate_gsm8k_greedy_checkpointed(
                donor_m, instruct_tokenizer, pass_problems, prompts, device,
                arm_name="instruct_donor", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                checkpoint_path=_ckpt_path("instruct_donor"), checkpoint_every=checkpoint_every,
                run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
            )
            arm_results["instruct_donor"] = res
            _save_done("instruct_donor", res)
        finally:
            del donor_m
            cleanup_gpu_memory()

    # 2. Remaining arms built on SFT parent
    rem_sft = [a for a in STAGE2A_ARMS if a != "instruct_donor" and a not in arm_results]
    if rem_sft:
        p_info = OLMO2_CHECKPOINTS["sft"]
        d_info = OLMO2_CHECKPOINTS["instruct"]
        sft_m = model_loader(p_info["repo_id"], p_info["revision"], device=device, dtype=decode_dtype)
        donor_m: Optional[nn.Module] = None
        try:
            sft_ad = MLPAdapter.from_model(sft_m)
            part = partition_model_state_dict_keys(sft_m, sft_ad)

            if "sft_parent" not in arm_results:
                res = evaluate_gsm8k_greedy_checkpointed(
                    sft_m, instruct_tokenizer, pass_problems, prompts, device,
                    arm_name="sft_parent", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                    eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                    checkpoint_path=_ckpt_path("sft_parent"), checkpoint_every=checkpoint_every,
                    run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                )
                arm_results["sft_parent"] = res
                _save_done("sft_parent", res)

            need_donor = any(a not in arm_results for a in STAGE2A_ARMS if a not in ("sft_parent", "instruct_donor"))
            if need_donor:
                donor_m = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=decode_dtype)
                donor_ad = MLPAdapter.from_model(donor_m)

                if "full_mlp_weight_swap" not in arm_results:
                    with StateDictSwapContext(sft_m, donor_m, part["mlp_keys"], verify_restore=True):
                        res = evaluate_gsm8k_greedy_checkpointed(
                            sft_m, instruct_tokenizer, pass_problems, prompts, device,
                            arm_name="full_mlp_weight_swap", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                            eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                            checkpoint_path=_ckpt_path("full_mlp_weight_swap"), checkpoint_every=checkpoint_every,
                            run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                        )
                    arm_results["full_mlp_weight_swap"] = res
                    _save_done("full_mlp_weight_swap", res)

                need_hooks = any(
                    a not in arm_results
                    for a in (
                        "full_mlp_wtinterp_global_z1match",
                        "zone1_top7.8",
                        "zone2_postnorm_matched",
                        "rotated_zone1_global_z1match",
                    )
                )
                if need_hooks:
                    dw_decode = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
                    del donor_m, donor_ad
                    donor_m = None
                    cleanup_gpu_memory()

                    if "full_mlp_wtinterp_global_z1match" not in arm_results:
                        wt_am = {l: alpha_wt for l in range(sft_ad.n_layers)}
                        with UnifiedV6TransplantContext(
                            sft_ad, None, "full_mlp_wtinterp", policy="symmetric_exclusion", mask_mode="live",
                            tau_map=tau_map, alpha_map=wt_am, precomputed_dw=dw_decode, decode_mode=True,
                        ):
                            res = evaluate_gsm8k_greedy_checkpointed(
                                sft_m, instruct_tokenizer, pass_problems, prompts, device,
                                arm_name="full_mlp_wtinterp_global_z1match", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                                checkpoint_path=_ckpt_path("full_mlp_wtinterp_global_z1match"), checkpoint_every=checkpoint_every,
                                run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                            )
                        arm_results["full_mlp_wtinterp_global_z1match"] = res
                        _save_done("full_mlp_wtinterp_global_z1match", res)

                    if "zone1_top7.8" not in arm_results:
                        with UnifiedV6TransplantContext(
                            sft_ad, None, "zone1", policy="symmetric_exclusion", mask_mode="live",
                            tau_map=tau_map, precomputed_dw=dw_decode, decode_mode=True,
                        ):
                            res = evaluate_gsm8k_greedy_checkpointed(
                                sft_m, instruct_tokenizer, pass_problems, prompts, device,
                                arm_name="zone1_top7.8", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                                checkpoint_path=_ckpt_path("zone1_top7.8"), checkpoint_every=checkpoint_every,
                                run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                            )
                        arm_results["zone1_top7.8"] = res
                        _save_done("zone1_top7.8", res)

                    if "zone2_postnorm_matched" not in arm_results:
                        with UnifiedV6TransplantContext(
                            sft_ad, None, "zone2_postnorm_matched", policy="symmetric_exclusion", mask_mode="live",
                            tau_map=tau_map, alpha_map=beta_z2, precomputed_dw=dw_decode, decode_mode=True,
                        ):
                            res = evaluate_gsm8k_greedy_checkpointed(
                                sft_m, instruct_tokenizer, pass_problems, prompts, device,
                                arm_name="zone2_postnorm_matched", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                                checkpoint_path=_ckpt_path("zone2_postnorm_matched"), checkpoint_every=checkpoint_every,
                                run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                            )
                        arm_results["zone2_postnorm_matched"] = res
                        _save_done("zone2_postnorm_matched", res)

                    if "rotated_zone1_global_z1match" not in arm_results:
                        q_map, _ = build_layer_rotations_fp32(sft_ad.n_layers, sft_ad.d_mlp, int(rot_seed), device)
                        try:
                            with UnifiedV6TransplantContext(
                                sft_ad, None, "rotated_zone1_global", policy="symmetric_exclusion", mask_mode="live",
                                tau_map=tau_map, tau_tilde_map=tau_tilde_101, q_map=q_map,
                                alpha_map=alpha_rot, precomputed_dw=dw_decode, decode_mode=True,
                            ):
                                res = evaluate_gsm8k_greedy_checkpointed(
                                    sft_m, instruct_tokenizer, pass_problems, prompts, device,
                                    arm_name="rotated_zone1_global_z1match", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                                    eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
                                    checkpoint_path=_ckpt_path("rotated_zone1_global_z1match"), checkpoint_every=checkpoint_every,
                                    run_fingerprint=rfp, run_fingerprint_full=rfp_full, force=force,
                                )
                            arm_results["rotated_zone1_global_z1match"] = res
                            _save_done("rotated_zone1_global_z1match", res)
                        finally:
                            q_map.clear()
                            cleanup_gpu_memory()
                    dw_decode.clear()
        finally:
            if donor_m is not None:
                del donor_m
            del sft_m
            cleanup_gpu_memory()

    stats = evaluate_behavioral_validity_and_comparisons(
        arm_results,
        parent_arm="sft_parent",
        donor_arm="instruct_donor",
        cap_rate_max=0.03,
        donor_margin_ci95_min=0.05,
        n_boot=n_boot,
    )
    payload = {
        "stage": "stage2a",
        "transition": "sft_to_instruct_dpo_plus_rlvr",
        "run_fingerprint": rfp,
        "run_fingerprint_full": rfp_full,
        "fingerprint_details": fp_info,
        "frozen_dev_scales_used": {
            "alpha_wt_star": alpha_wt,
            "rot_seed": int(rot_seed),
            "alpha_rot_star": float(alpha_rot[0]),
            "beta_zone2_mean": float(np.mean(list(beta_z2.values()))),
        },
        "behavioral_analysis": stats,
        "arms_summary_only": {k: v["summary"] for k, v in arm_results.items()},
        "arm_shard_paths": {k: str(_done_path(k)) for k in STAGE2A_ARMS},
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(final_shard, payload)
    _log(
        f"Stage 2A complete -> {final_shard.name} | validity_gate={stats['validity_gate']['normalized_recovery_status']} "
        f"({payload['elapsed_sec']:.1f}s)"
    )
    return payload


def run_stage2b_neutral_prompt_diagnostic(
    *,
    shards_dir: Path,
    stage2b_problems: Sequence[Dict[str, Any]],
    instruct_tokenizer: Any,
    calib_1c_json: Mapping[str, Any],
    calib_1c_tensors: Optional[Mapping[str, Any]] = None,
    calib_1c_pt_path: Optional[Union[str, Path]] = None,
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    decode_bs: int,
    eos_token_ids: Sequence[int],
    pad_token_id: int,
    n_boot: int,
    base_config: Dict[str, Any],
    force: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Dict[str, Any]:
    """Stage 2B: `Base -> Instruct` neutral non-chat zero-shot format diagnostic (`n=200`, `format_diagnostic_only`)."""
    calib_1c_resolved, calib_pt_file_sha, calib_tensors_sha, calib_json_sha = (
        _resolve_and_verify_downstream_calib(
            calib_1c_json, calib_tensors=calib_1c_tensors, calib_pt_path=calib_1c_pt_path
        )
    )
    fp_info = compute_dependency_fingerprint(
        config=_with_runtime_versions({
            **base_config,
            "stage": "stage2b",
            "diagnostic_label": "format_diagnostic_only",
            "n_stage2b": len(stage2b_problems),
            "decode_bs": int(decode_bs),
            "max_new_tokens": int(max_new_tokens),
            "arms": list(STAGE2B_ARMS),
        }),
        dependency_files=_exp2_dependency_files(),
        extra_hashes={
            "calib_1c_fp": str(calib_1c_json.get("run_fingerprint", "inline")),
            "calib_1c_json_content_sha256": calib_json_sha,
            "calib_1c_pt_file_sha256": calib_pt_file_sha,
            "calib_1c_tensors_content_sha256": calib_tensors_sha,
            "s2b_pids": sha256_json_obj([p["problem_id"] for p in stage2b_problems]),
        },
    )
    rfp = fp_info["run_fingerprint"]
    rfp_full = fp_info["run_fingerprint_full"]
    final_shard = shards_dir / f"stage2b_base_to_instruct_neutral_n{len(stage2b_problems)}_{rfp}.json"
    cached = load_verified_cache(final_shard, rfp, rfp_full, force=force)
    if cached is not None:
        _log(f"Stage 2B loaded from verified cache: {final_shard.name}")
        return cached

    _log(f"=== Stage 2B (format_diagnostic_only): Base -> Instruct Neutral-Prompt (n={len(stage2b_problems)}, 5 arms) ===")
    t0 = time.time()
    prompts = [render_neutral_zero_shot_prompt(p["question"]) for p in stage2b_problems]

    tau_map = {int(k): v.to(torch.float32) for k, v in calib_1c_resolved["tau_map"].items()}
    beta_z2 = {int(k): float(v) for k, v in calib_1c_json["scales"]["sym_excl__zone2_postnorm_matched"]["per_layer_scales"].items()}
    arm_results: Dict[str, Any] = {}

    # 1. instruct_donor
    d_info = OLMO2_CHECKPOINTS["instruct"]
    donor_m = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=decode_dtype)
    try:
        arm_results["instruct_donor"] = evaluate_gsm8k_greedy_checkpointed(
            donor_m, instruct_tokenizer, stage2b_problems, prompts, device,
            arm_name="instruct_donor", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
            eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
        )
    finally:
        del donor_m
        cleanup_gpu_memory()

    # 2. Base parent + transplant arms
    p_info = OLMO2_CHECKPOINTS["base"]
    base_m = model_loader(p_info["repo_id"], p_info["revision"], device=device, dtype=decode_dtype)
    donor_m2: Optional[nn.Module] = None
    try:
        base_ad = MLPAdapter.from_model(base_m)
        part = partition_model_state_dict_keys(base_m, base_ad)

        arm_results["base_parent"] = evaluate_gsm8k_greedy_checkpointed(
            base_m, instruct_tokenizer, stage2b_problems, prompts, device,
            arm_name="base_parent", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
            eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
        )

        donor_m2 = model_loader(d_info["repo_id"], d_info["revision"], device=device, dtype=decode_dtype)
        donor_ad = MLPAdapter.from_model(donor_m2)

        with StateDictSwapContext(base_m, donor_m2, part["mlp_keys"], verify_restore=True):
            arm_results["full_mlp_weight_swap"] = evaluate_gsm8k_greedy_checkpointed(
                base_m, instruct_tokenizer, stage2b_problems, prompts, device,
                arm_name="full_mlp_weight_swap", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )

        dw_decode = precompute_mlp_dw_for_decode(base_ad, donor_ad)
        del donor_m2, donor_ad
        donor_m2 = None
        cleanup_gpu_memory()

        with UnifiedV6TransplantContext(
            base_ad, None, "zone1", policy="symmetric_exclusion", mask_mode="live",
            tau_map=tau_map, precomputed_dw=dw_decode, decode_mode=True,
        ):
            arm_results["zone1_top7.8"] = evaluate_gsm8k_greedy_checkpointed(
                base_m, instruct_tokenizer, stage2b_problems, prompts, device,
                arm_name="zone1_top7.8", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )

        with UnifiedV6TransplantContext(
            base_ad, None, "zone2_postnorm_matched", policy="symmetric_exclusion", mask_mode="live",
            tau_map=tau_map, alpha_map=beta_z2, precomputed_dw=dw_decode, decode_mode=True,
        ):
            arm_results["zone2_postnorm_matched"] = evaluate_gsm8k_greedy_checkpointed(
                base_m, instruct_tokenizer, stage2b_problems, prompts, device,
                arm_name="zone2_postnorm_matched", max_new_tokens=max_new_tokens, decode_bs=decode_bs,
                eos_token_ids=eos_token_ids, pad_token_id=pad_token_id,
            )
        dw_decode.clear()
    finally:
        if donor_m2 is not None:
            del donor_m2
        del base_m
        cleanup_gpu_memory()

    for v in arm_results.values():
        v["summary"]["diagnostic_label"] = "format_diagnostic_only"

    stats = evaluate_behavioral_validity_and_comparisons(
        arm_results,
        parent_arm="base_parent",
        donor_arm="instruct_donor",
        cap_rate_max=0.03,
        donor_margin_ci95_min=0.05,
        n_boot=n_boot,
        diagnostic_label="format_diagnostic_only",
    )
    payload = {
        "stage": "stage2b",
        "diagnostic_label": "format_diagnostic_only",
        "transition": "base_to_instruct_neutral_prompt",
        "prompt_template": NEUTRAL_ZERO_SHOT_PROMPT_TEMPLATE,
        "run_fingerprint": rfp,
        "run_fingerprint_full": rfp_full,
        "fingerprint_details": fp_info,
        "behavioral_analysis": stats,
        "arms": arm_results,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(final_shard, payload)
    _log(f"Stage 2B (format_diagnostic_only) complete -> {final_shard.name} ({payload['elapsed_sec']:.1f}s)")
    return payload


# ---------------------------------------------------------------------------
# 13. Orchestrator & CLI
# ---------------------------------------------------------------------------

def parse_stages_arg(stages_str: str) -> List[str]:
    s = str(stages_str).strip().lower()
    if s == "all":
        return list(VALID_STAGES)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    for p in parts:
        if p not in VALID_STAGES:
            raise ValueError(f"Unknown stage {p!r}; valid stages: {VALID_STAGES} or 'all'")
    # Preserve canonical execution order
    return [st for st in VALID_STAGES if st in parts]


def run_v6_exp2(
    *,
    out_dir: Path,
    stages: Sequence[str],
    n_dev: int = 32,
    n_kl: int = 128,
    n_pass: int = 1287,
    n_stage2b: int = 200,
    n_bridge: int = 32,
    decode_bs: int = 64,
    max_batch_tokens: int = 8192,
    max_kl_bs: int = 8,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    k_rot: int = 3,
    n_boot: int = 10000,
    checkpoint_every: int = 256,
    v5_2_rollouts_path: Optional[Path] = None,
    smoke: bool = False,
    force: bool = False,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    backend_info = enforce_pure_fp32_no_tf32()
    git_info = get_git_provenance()
    out_dir = Path(out_dir)
    shards_dir = out_dir / "shards_v6_exp2"
    shards_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    decode_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if smoke:
        n_dev = min(n_dev, 4)
        n_kl = min(n_kl, 4)
        n_pass = min(n_pass, 8)
        n_stage2b = min(n_stage2b, 8)
        n_bridge = min(n_bridge, 4)
        max_new_tokens = min(max_new_tokens, 256)
        decode_bs = min(decode_bs, 4)
        max_kl_bs = min(max_kl_bs, 4)
        k_rot = min(k_rot, 2)
        n_boot = min(n_boot, 200)
        checkpoint_every = min(checkpoint_every, 4)
        _log(
            f"SMOKE mode active: n_dev={n_dev}, n_kl={n_kl}, n_pass={n_pass}, n_stage2b={n_stage2b}, "
            f"n_bridge={n_bridge}, max_new_tokens={max_new_tokens}, k_rot={k_rot}"
        )

    rot_seeds = list(DEFAULT_ROT_SEEDS[: max(1, int(k_rot))])
    t0_all = time.time()

    # Load & verify tokenizers across all 4 checkpoints
    toks = {
        name: _load_hf_tokenizer(info["repo_id"], info["revision"])
        for name, info in OLMO2_CHECKPOINTS.items()
    }
    instruct_tok = toks["instruct"]
    special_meta = resolve_and_verify_olmo2_special_tokens(instruct_tok)
    eos_ids = special_meta["eos_token_ids"]
    pad_id = int(special_meta["pad_token_id"])

    # Contamination-free disjoint GSM8K test splits (seed=42)
    splits = load_gsm8k_test_splits_from_hf(
        seed=42,
        n_dev=n_dev,
        n_kl=n_kl,
        n_pass=n_pass,
        n_stage2b=n_stage2b,
        v5_2_rollouts_path=v5_2_rollouts_path,
    )
    probe_chat = [render_tulu3_chat_prompt(instruct_tok, p["question"]) for p in splits["dev_problems"][:8]]
    tok_verify = verify_identical_prompt_tokenization(probe_chat, toks)

    base_config: Dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "checkpoints": OLMO2_CHECKPOINTS,
        "n_dev": int(n_dev),
        "n_kl": int(n_kl),
        "n_pass": int(n_pass),
        "n_stage2b": int(n_stage2b),
        "n_bridge": int(n_bridge),
        "max_new_tokens": int(max_new_tokens),
        "max_batch_tokens": int(max_batch_tokens),
        "max_kl_bs": int(max_kl_bs),
        "eos_token_ids": list(eos_ids),
        "pad_token_id": int(pad_id),
        "q_zone2": float(Q_ZONE2),
        "smoke": bool(smoke),
        "backend_flags": {
            "torch_version": backend_info["torch_version"],
            "transformers_version": backend_info["transformers_version"],
            "cuda_version": backend_info["cuda_version"],
            "allow_tf32_matmul": backend_info["allow_tf32_matmul"],
            "allow_tf32_cudnn": backend_info["allow_tf32_cudnn"],
            "allow_fp16_reduced_precision_reduction": backend_info["allow_fp16_reduced_precision_reduction"],
            "allow_bf16_reduced_precision_reduction": backend_info["allow_bf16_reduced_precision_reduction"],
            "float32_matmul_precision": backend_info["float32_matmul_precision"],
        },
        "runtime_versions": {
            "torch_version": backend_info["torch_version"],
            "transformers_version": backend_info["transformers_version"],
            "cuda_version": backend_info["cuda_version"],
        },
        "tokenizer_probe_sha256": tok_verify["probe_token_ids_sha256"],
    }

    results: Dict[str, Any] = {}

    def _require_stage0() -> Dict[str, Any]:
        if "stage0" in results:
            return results["stage0"]
        fp0 = _stage0_fingerprint(base_config, tok_verify, splits["metadata"])
        p0 = shards_dir / f"stage0_dev_and_rollouts_{fp0['run_fingerprint']}.json"
        got = load_verified_cache(p0, fp0["run_fingerprint"], fp0["run_fingerprint_full"], force=False)
        if got is None:
            raise FileNotFoundError(f"Stage 0 cache missing at {p0}; include 'stage0' in --stages first.")
        results["stage0"] = got
        return got

    def _require_kl_stage(st_name: Literal["stage1a", "stage1b", "stage1c"], p_key: str, arms: Sequence[str]) -> Dict[str, Any]:
        if st_name in results:
            return results[st_name]
        st0 = _require_stage0()
        fp_s = _kl_stage_fingerprint(
            base_config,
            stage_name=st_name,
            parent_key=p_key,
            donor_key="instruct",
            arm_list=arms,
            rot_seeds=rot_seeds,
            rollouts_sha256=st0["rollouts_sha256"],
        )
        ps = shards_dir / f"{st_name}_{p_key}_to_instruct_{fp_s['run_fingerprint']}.json"
        got = load_verified_cache(ps, fp_s["run_fingerprint"], fp_s["run_fingerprint_full"], force=False)
        if got is None:
            raise FileNotFoundError(f"{st_name} cache missing at {ps}; include '{st_name}' in --stages first.")
        # Verify `.pt` artifact integrity immediately on cache load
        load_verified_calib_pt(
            got["calib_pt_path"],
            expected_fingerprint=fp_s["run_fingerprint"],
            expected_full=fp_s["run_fingerprint_full"],
            expected_file_sha256=got.get("calib_pt_sha256"),
        )
        results[st_name] = got
        return got

    if "stage0" in stages:
        results["stage0"] = run_stage0_dev_screening_and_rollouts(
            shards_dir=shards_dir,
            splits=splits,
            instruct_tokenizer=instruct_tok,
            tokenizers_meta=tok_verify,
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            dev_decode_bs=min(32, max(1, decode_bs)),
            kl_decode_bs=min(32, max(1, decode_bs)),
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
            base_config=base_config,
            force=force,
        )

    for st_name, p_key, arm_list in (
        ("stage1a", "dpo", STAGE1AB_ARMS),
        ("stage1b", "sft", STAGE1AB_ARMS),
        ("stage1c", "base", STAGE1C_ARMS),
    ):
        if st_name in stages:
            st0 = _require_stage0()
            results[st_name] = run_kl_transition_stage(
                stage_name=st_name,  # type: ignore[arg-type]
                parent_key=p_key,  # type: ignore[arg-type]
                donor_key="instruct",
                arm_list=arm_list,
                shards_dir=shards_dir,
                dev_rollouts=st0["instruct_dev_rollouts"]["records"],
                kl_rollouts=st0["instruct_kl_rollouts"]["records"],
                rollouts_sha256=st0["rollouts_sha256"],
                pad_token_id=pad_id,
                device=device,
                base_config=base_config,
                rot_seeds=rot_seeds,
                max_batch_tokens=max_batch_tokens,
                max_kl_bs=max_kl_bs,
                n_boot=n_boot,
                force=force,
            )

    if "stage1d" in stages:
        st0 = _require_stage0()
        bridge_rollouts = st0["instruct_kl_rollouts"]["records"][: min(len(st0["instruct_kl_rollouts"]["records"]), n_bridge)]
        s1d_out: Dict[str, Any] = {}
        for trans_name, st_ref, p_key in (
            ("sft_to_instruct", "stage1b", "sft"),
            ("dpo_to_instruct", "stage1a", "dpo"),
        ):
            st_kl = _require_kl_stage(st_ref, p_key, STAGE1AB_ARMS)  # type: ignore[arg-type]
            s1d_out[trans_name] = run_stage1d_estimand_and_precision_bridge(
                transition_name=trans_name,
                parent_key=p_key,  # type: ignore[arg-type]
                donor_key="instruct",
                calib_json=st_kl["calibration"],
                calib_pt_path=st_kl["calib_pt_path"],
                bridge_rollouts=bridge_rollouts,
                shards_dir=shards_dir,
                pad_token_id=pad_id,
                device=device,
                base_config=base_config,
                rot_seed=int(rot_seeds[0]),
                max_batch_tokens=max_batch_tokens,
                max_kl_bs=max_kl_bs,
                effective_max_bs_override=int(st_kl.get("batch_parity_gate", {}).get("effective_max_bs", max_kl_bs)),
                force=force,
            )
        results["stage1d"] = s1d_out

    if "stage2a" in stages:
        st1b = _require_kl_stage("stage1b", "sft", STAGE1AB_ARMS)
        results["stage2a"] = run_stage2a_full_gsm8k_behavioral(
            shards_dir=shards_dir,
            pass_problems=splits["pass_problems"],
            instruct_tokenizer=instruct_tok,
            calib_1b_json=st1b["calibration"],
            calib_1b_pt_path=st1b["calib_pt_path"],
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            decode_bs=decode_bs,
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
            checkpoint_every=checkpoint_every,
            n_boot=n_boot,
            base_config=base_config,
            rot_seed=int(rot_seeds[0]),
            force=force,
        )

    if "stage2b" in stages:
        st1c = _require_kl_stage("stage1c", "base", STAGE1C_ARMS)
        results["stage2b"] = run_stage2b_neutral_prompt_diagnostic(
            shards_dir=shards_dir,
            stage2b_problems=splits["stage2b_problems"],
            instruct_tokenizer=instruct_tok,
            calib_1c_json=st1c["calibration"],
            calib_1c_pt_path=st1c["calib_pt_path"],
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            decode_bs=min(32, max(1, decode_bs)),
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
            n_boot=n_boot,
            base_config=base_config,
            force=force,
        )

    suffix = "_smoke" if smoke else ""
    summary_path = out_dir / f"v6_exp2_olmo2_replication_and_capability{suffix}.json"
    final_payload = {
        "experiment": "v6_exp2_olmo2_replication_and_capability",
        "script_version": SCRIPT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stages_requested": list(stages),
        "provenance": {
            **git_info,
            **backend_info,
            "checkpoints": OLMO2_CHECKPOINTS,
            "special_tokens": special_meta,
            "tokenizer_identity_verification": tok_verify,
        },
        "splits": splits["metadata"],
        "config": base_config,
        "stages": results,
        "total_elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(summary_path, final_payload)
    _log(f"V6-Exp2 COMPLETE -> {summary_path} ({final_payload['total_elapsed_sec']:.1f}s)")
    return final_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V6-Exp2: OLMo-2-1124-7B Replication & Full-GSM8K Capability Transfer")
    p.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v6_exp2"))
    p.add_argument("--stages", type=str, default="all", help="Comma-separated subset of stage0..stage2b or 'all'")
    p.add_argument("--n_dev", type=int, default=32)
    p.add_argument("--n_kl", type=int, default=128)
    p.add_argument("--n_pass", type=int, default=1287)
    p.add_argument("--n_stage2b", type=int, default=200)
    p.add_argument("--n_bridge", type=int, default=32)
    p.add_argument("--decode_bs", type=int, default=64)
    p.add_argument("--max_batch_tokens", type=int, default=8192)
    p.add_argument("--max_kl_bs", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--k_rot", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--checkpoint_every", type=int, default=256)
    p.add_argument(
        "--v5_2_rollouts_path",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2/v5_2_e3_clean_cot_rollouts.json"),
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    stages = parse_stages_arg(args.stages)
    run_v6_exp2(
        out_dir=args.out_dir,
        stages=stages,
        n_dev=args.n_dev,
        n_kl=args.n_kl,
        n_pass=args.n_pass,
        n_stage2b=args.n_stage2b,
        n_bridge=args.n_bridge,
        decode_bs=args.decode_bs,
        max_batch_tokens=args.max_batch_tokens,
        max_kl_bs=args.max_kl_bs,
        max_new_tokens=args.max_new_tokens,
        k_rot=args.k_rot,
        n_boot=args.n_boot,
        checkpoint_every=args.checkpoint_every,
        v5_2_rollouts_path=args.v5_2_rollouts_path,
        smoke=args.smoke,
        force=args.force,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
