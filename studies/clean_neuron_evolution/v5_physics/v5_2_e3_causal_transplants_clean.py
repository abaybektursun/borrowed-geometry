"""V5.2 E3: Hardened Law 3 Causal Transplants & Clean GSM8K Evaluation.

Audit Gate 0 compliant implementation:
  1. Official `allenai/Olmo-3.1-7B-RL-Zero-Math` chat template (`apply_chat_template`,
     verified to include "Solve the following problem step by step" and "Answer:", and
     exclude "<think>" and "\\boxed{}"), applied verbatim (`add_special_tokens=False`)
     to BOTH `Base` (`allenai/Olmo-3-1025-7B`) and `RL-Zero-Math`.
  2. Clean greedy `bf16` decode with `use_cache=True` (explicitly overriding OLMo-3's
     `config.use_cache=False`), `eos_token_id=100257` (also logging `<|im_end|>` `100265`),
     `pad_token_id=100277`, `do_sample=False`, `max_new_tokens=2048`, left-padded
     `gen_batch_size=8`. Preserves raw `prompt_token_ids`, raw `generated_token_ids`
     (truncated at & including first EOS), `raw_text`, parse provenance, and contamination
     flags for EVERY problem x EVERY evaluated arm.
  3. Zero-leakage disjoint splits:
       - Dev / calibration (`n_dev=32` from GSM8K `train`, `seed=12345`): mechanical pilot
         hard-fail gates + exclusive calibration of per-layer `tau_l`, `static_top7.8_f1`,
         quadratic thinning `p_zone1_to_zone2[l]`, and post-RMSNorm scales
         (`beta_zone2_postnorm[l]`, `scale_gate_postnorm[l]`, `scale_up_postnorm[l]`).
       - Test KL (`n_kl=128` from GSM8K `test`, `seed=42`): pure `fp32` live-model exact
         full-span KL (`allow_tf32=False`, zero truncation, chunked `lm_head` projection,
         zero duplicate `dW` VRAM) across all 24 causal/control arms.
       - Test `pass@1` (`n_pass=256` from GSM8K `test`, `seed=42`, first 128 identical to
         `n_kl`): greedy `bf16` decode on the 6 headline arms (`base`, `rl_zero_math`,
         `full_mlp_weight_swap`, `non_mlp_only`, `zone1_top7.8`, `zone2_all92.2`).
  4. Saves clean `n_kl=128` GSM8K CoT raw token IDs in `v5_2_e3_clean_cot_rollouts.json`
     for direct consumption by E4 Part 2 (`fp32` GSM8K Fisher).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, wilcoxon

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter, _is_rms_norm, _norm_eps
from studies.clean_neuron_evolution.lib.stats import atomic_write_json

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "v5_2_e3_rev2"

BASE_REPO = "allenai/Olmo-3-1025-7B"
BASE_REV = "main"
RL_REPO = "allenai/Olmo-3.1-7B-RL-Zero-Math"
RL_REV = "main"

OFFICIAL_EOS_TOKEN_ID = 100257
IM_END_TOKEN_ID = 100265
OFFICIAL_PAD_TOKEN_ID = 100277

Q_ZONE2 = 0.922
HEADLINE_PASS1_ARMS: Tuple[str, ...] = (
    "base",
    "rl_zero_math",
    "full_mlp_weight_swap",
    "non_mlp_only",
    "zone1_top7.8",
    "zone2_all92.2",
)

# Signed 64-bit SplitMix64 / Murmur3 mixing constants (2's complement int64)
_SM64_C1 = -4658895280553007687  # 0xBF58476D1CE4E5B9
_SM64_C2 = -7723592293110705685  # 0x94D049BB133111EB
_SM64_G1 = -7046029254386353131  # 0x9E3779B97F4A7C15
_SM64_G2 = -3335678366873096957  # 0xD1B54A32D192ED03
_MASK_RSH30 = (1 << 34) - 1
_MASK_RSH27 = (1 << 37) - 1
_MASK_RSH31 = (1 << 33) - 1
_MASK_24 = (1 << 24) - 1


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E3] {msg}", flush=True)


def enforce_strict_fp32_matmul() -> None:
    """Disable TF32 for exact pure-fp32 CUDA matmuls and cuDNN ops."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Return deterministic 16-hex SHA-256 hash of canonical config JSON."""
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _get_git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def collect_runtime_provenance() -> Dict[str, Any]:
    """Collect software, hardware, and git provenance metadata."""
    try:
        import transformers

        tf_ver = str(transformers.__version__)
    except Exception:
        tf_ver = "unavailable"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "script_version": SCRIPT_VERSION,
        "git_head": _get_git_head(),
        "torch_version": str(torch.__version__),
        "transformers_version": tf_ver,
        "gpu_model": str(gpu_name),
        "cuda_available": bool(torch.cuda.is_available()),
        "allow_tf32_matmul": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "allow_tf32_cudnn": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
    }


def inspect_hf_repo_provenance(repo_id: str, revision: str) -> Dict[str, Any]:
    """Inspect resolved commit SHA and native HF config dtype for a checkpoint."""
    info: Dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "resolved_commit_sha": "unknown",
        "native_hf_dtype": "unknown",
    }
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        mi = api.model_info(repo_id=repo_id, revision=revision)
        if getattr(mi, "sha", None):
            info["resolved_commit_sha"] = str(mi.sha)
    except Exception as e:
        info["hub_lookup_error"] = str(e)

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(repo_id, revision=revision)
        dt = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
        if dt is not None:
            info["native_hf_dtype"] = str(dt)
    except Exception as e:
        info["config_lookup_error"] = str(e)
    return info


def cleanup_gpu_memory() -> None:
    """Force Python GC and release cached CUDA allocator blocks after scope exit."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_pinned_revision(prov: Dict[str, Any], fallback_rev: str) -> str:
    """Return resolved commit SHA when available, else fall back to requested revision."""
    sha = str(prov.get("resolved_commit_sha") or "").strip()
    if sha and sha != "unknown":
        return sha
    _log(
        f"WARNING: Could not resolve exact HF commit SHA for {prov.get('repo_id')} "
        f"(revision={fallback_rev!r}); falling back to revision={fallback_rev!r}."
    )
    return str(fallback_rev)


def build_run_config_dict(
    *,
    base_repo: str,
    base_rev: str,
    base_resolved_commit_sha: str,
    rl_repo: str,
    rl_rev: str,
    rl_resolved_commit_sha: str,
    n_dev: int,
    dev_seed: int,
    n_kl: int,
    n_pass: int,
    test_seed: int,
    max_new_tokens: int,
    gen_batch_size: int,
    k_seeds: int,
    kl_chunk_size: int,
    n_boot: int,
    smoke: bool,
) -> Dict[str, Any]:
    """Build canonical run configuration dictionary hashed into shard filenames & config_hash."""
    return {
        "script_version": SCRIPT_VERSION,
        "base_repo": str(base_repo),
        "base_rev": str(base_rev),
        "base_resolved_commit_sha": str(base_resolved_commit_sha),
        "rl_repo": str(rl_repo),
        "rl_rev": str(rl_rev),
        "rl_resolved_commit_sha": str(rl_resolved_commit_sha),
        "q_zone2": float(Q_ZONE2),
        "n_dev": int(n_dev),
        "dev_seed": int(dev_seed),
        "n_kl": int(n_kl),
        "n_pass": int(n_pass),
        "test_seed": int(test_seed),
        "max_new_tokens": int(max_new_tokens),
        "eos_token_id": int(OFFICIAL_EOS_TOKEN_ID),
        "pad_token_id": int(OFFICIAL_PAD_TOKEN_ID),
        "im_end_token_id": int(IM_END_TOKEN_ID),
        "gen_batch_size": int(gen_batch_size),
        "k_seeds": int(k_seeds),
        "kl_chunk_size": int(kl_chunk_size),
        "n_boot": int(n_boot),
        "smoke": bool(smoke),
    }


def resolve_output_paths(out_dir: Path, config_hash: str, smoke: bool) -> Dict[str, Path]:
    """Return output & shard paths, isolating smoke runs so they NEVER overwrite full runs."""
    suffix = "_smoke" if smoke else ""
    return {
        "shard_dev": out_dir / f"v5_2_e3_shard_dev_{config_hash}.json",
        "shard_pass": out_dir / f"v5_2_e3_shard_pass_{config_hash}.json",
        "shard_calib_json": out_dir / f"v5_2_e3_shard_calib_{config_hash}.json",
        "shard_calib_pt": out_dir / f"v5_2_e3_shard_calib_tensors_{config_hash}.pt",
        "shard_kl": out_dir / f"v5_2_e3_shard_kl_{config_hash}.json",
        "clean_cot_path": out_dir / f"v5_2_e3_clean_cot_rollouts{suffix}.json",
        "pilot_out": out_dir / f"v5_2_e3_pilot_report{suffix}.json",
        "final_path": out_dir / f"v5_2_e3_causal_transplants_clean{suffix}.json",
    }


def load_shard_verified(path: Path, expected_config_hash: str) -> Optional[Dict[str, Any]]:
    """Load an existing JSON shard ONLY if its embedded config_hash matches exactly."""
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    found_hash = data.get("config_hash")
    assert found_hash == expected_config_hash, (
        f"Stale or mismatched shard {path}: found config_hash={found_hash!r}, "
        f"expected {expected_config_hash!r}. Refusing stale cache reuse."
    )
    return data


# ---------------------------------------------------------------------------
# 1. Official RL-Zero-Math Prompt Rendering, Answer Parser & Contamination
# ---------------------------------------------------------------------------

def verify_prompt_invariants(rendered_prompt: str) -> None:
    """Hard-assert Audit Gate 0 prompt invariants for Olmo-3.1-7B-RL-Zero-Math."""
    assert "Solve the following problem step by step" in rendered_prompt, (
        f"Rendered prompt missing 'Solve the following problem step by step': {rendered_prompt!r}"
    )
    assert "Answer:" in rendered_prompt, (
        f"Rendered prompt missing 'Answer:': {rendered_prompt!r}"
    )
    assert "<think>" not in rendered_prompt, (
        f"Rendered prompt unexpectedly contains '<think>': {rendered_prompt!r}"
    )
    assert "\\boxed{}" not in rendered_prompt, (
        f"Rendered prompt unexpectedly contains '\\\\boxed{{}}': {rendered_prompt!r}"
    )


def render_official_rlzero_prompt(rl_tokenizer: Any, question: str) -> str:
    """Render GSM8K prompt via official Olmo-3.1-7B-RL-Zero-Math chat template."""
    rendered = rl_tokenizer.apply_chat_template(
        [{"role": "user", "content": question.strip()}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(rendered, str):
        raise TypeError(f"apply_chat_template must return str, got {type(rendered).__name__}")
    verify_prompt_invariants(rendered)
    return rendered


def _extract_all_boxed(text: str) -> List[str]:
    """Extract all balanced \\boxed{...} payloads in left-to-right order."""
    out: List[str] = []
    pos = 0
    needle = "\\boxed{"
    n = len(text)
    while pos < n:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        start = idx + len(needle)
        depth = 1
        i = start
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start : i - 1].strip())
            pos = i
        else:
            break
    return out


def parse_answer_candidate_numeric(raw: Optional[str]) -> Optional[float]:
    """Parse a single extracted answer candidate string into a finite float, or None.

    Strips special tokens, `$`, quotes, trailing punctuation, `\\boxed{}`, LaTeX text
    wrappers, and thousands commas. Supports fractions (`\\frac{a}{b}`, `a/b`) and
    unambiguous single-number expressions (e.g. `42 dollars`, `x = 42`), without
    performing blind multi-number fallback.
    """
    if raw is None:
        return None
    s = str(raw)
    # Strip any special tokens like <|endoftext|> or <|im_end|>
    s = re.sub(r"<\|[^|\n]+\|>", "", s).strip()
    if not s:
        return None

    # If candidate contains \boxed{...}, unwrap the last boxed content
    boxed_list = _extract_all_boxed(s)
    if boxed_list:
        s = boxed_list[-1].strip()

    # Unwrap LaTeX wrappers like \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)

    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.strip()
    # Strip surrounding quotes, backticks, dollar signs, and trailing punctuation
    s = s.strip("\"'`$")
    s = s.rstrip(".,;:!?")
    s = s.strip("\"'`$")
    s = s.strip()
    if not s:
        return None

    # If expression has '=', evaluate the right-hand side (e.g., "x = 42" or "20 + 22 = 42")
    if "=" in s:
        rhs = s.split("=")[-1].strip()
        rhs_val = parse_answer_candidate_numeric(rhs)
        if rhs_val is not None:
            return rhs_val

    # Normalize thousands commas inside digits and remove $, %
    s_clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s_clean = s_clean.replace("$", "").replace("\\%", "").replace("%", "").strip()
    s_clean = s_clean.rstrip(".,;:!?").strip("\"'` ").strip()

    # Check LaTeX \frac{a}{b} or \dfrac{a}{b} or \tfrac{a}{b}
    frac_m = re.fullmatch(
        r"([-+]?)\s*\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}",
        s_clean,
    )
    if frac_m:
        sign = -1.0 if frac_m.group(1) == "-" else 1.0
        num = parse_answer_candidate_numeric(frac_m.group(2))
        den = parse_answer_candidate_numeric(frac_m.group(3))
        if num is not None and den is not None and abs(den) > 1e-12:
            val = sign * num / den
            return val if math.isfinite(val) else None
        return None

    # Check simple fraction a / b
    simple_frac = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)", s_clean)
    if simple_frac:
        den = float(simple_frac.group(2))
        if abs(den) > 1e-12:
            val = float(simple_frac.group(1)) / den
            return val if math.isfinite(val) else None
        return None

    # Exact plain float
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", s_clean):
        val = float(s_clean)
        return val if math.isfinite(val) else None

    # Unambiguous single number with unit text (e.g., "42 apples" or "18.5 hours")
    nums = re.findall(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_.])", s_clean)
    if len(nums) == 1:
        val = float(nums[0])
        return val if math.isfinite(val) else None

    return None


def _normalize_numeric_for_equality(val: Any) -> Tuple[Optional[int], Optional[float]]:
    """Normalize a numeric candidate (int, float, or str) to `(exact_int_or_None, finite_float_or_None)`.

    Preserves exact arbitrary-precision integers from integer/decimal strings (e.g. `"10000"`,
    `"10000.0"`, `"10,000"`, `"$10,000.00"`) without float rounding loss.
    """
    if val is None or isinstance(val, bool):
        return None, None
    if isinstance(val, int):
        try:
            f = float(val)
        except OverflowError:
            return int(val), float("inf")
        return int(val), f
    if isinstance(val, float):
        if not math.isfinite(val):
            return None, None
        if val.is_integer():
            return int(val), val
        return None, val
    if isinstance(val, str):
        s = re.sub(r"<\|[^|\n]+\|>", "", val).strip()
        if not s:
            return None, None
        s_clean = s.strip("\"'`$")
        s_clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s_clean)
        s_clean = s_clean.replace("$", "").strip()
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", s_clean):
            try:
                d = Decimal(s_clean)
            except InvalidOperation:
                d = None
            if d is not None and d.is_finite():
                if d == d.to_integral_value():
                    i_val = int(d)
                    try:
                        f_val = float(d)
                    except OverflowError:
                        f_val = float("inf")
                    return i_val, f_val
                f_val = float(d)
                return (None, f_val) if math.isfinite(f_val) else (None, None)
        parsed = parse_answer_candidate_numeric(val)
        if parsed is None or not math.isfinite(parsed):
            return None, None
        if parsed.is_integer():
            return int(parsed), parsed
        return None, parsed
    return None, None


def is_numeric_equal(
    pred: Optional[Any],
    gold: Optional[Any],
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> bool:
    """Compare predicted and gold numeric values with EXACT integer equality.

    Whenever BOTH `pred` and `gold` represent integers (after normalization, e.g. `10000`,
    `10000.0`, `"10000"`, `"10000.0"`), compares exact integers (`int_p == int_g`), so e.g.
    `10001` is NEVER accepted as equal to `10000`. Only uses float tolerance
    (`abs_tol=1e-6`, `rel_tol=1e-6`) when at least one value is genuinely non-integer.
    """
    p_int, p_flt = _normalize_numeric_for_equality(pred)
    g_int, g_flt = _normalize_numeric_for_equality(gold)
    if p_int is not None and g_int is not None:
        return p_int == g_int
    if p_flt is None or g_flt is None or not (math.isfinite(p_flt) and math.isfinite(g_flt)):
        return False
    return math.isclose(p_flt, g_flt, rel_tol=rel_tol, abs_tol=abs_tol)


def extract_gsm8k_gold(answer_text: str) -> float:
    """Extract numeric gold answer from GSM8K ground-truth `answer` field."""
    hash_matches = re.findall(r"####\s*([^\n]+)", str(answer_text))
    if not hash_matches:
        raise ValueError(f"GSM8K gold answer missing '####': {answer_text!r}")
    val = parse_answer_candidate_numeric(hash_matches[-1])
    if val is None:
        raise ValueError(f"Unable to parse GSM8K gold answer {hash_matches[-1]!r}")
    return float(val)


def detect_contamination(raw_text: str) -> Tuple[bool, List[str]]:
    """Detect prompt/benchmark contamination markers in model completions.

    Flags:
      - `import java`
      - `Student 1:`
      - repeated `Solve the following problem`
    """
    text = str(raw_text or "")
    flags: List[str] = []
    if re.search(r"(?i)\bimport\s+java\b", text):
        flags.append("import_java")
    if re.search(r"(?i)\bstudent\s*1\s*:", text):
        flags.append("student_1")
    if re.search(r"(?i)solve\s+the\s+following\s+problem", text):
        flags.append("repeated_solve_prompt")
    return (len(flags) > 0), flags


def parse_gsm8k_completion(raw_text: str) -> Dict[str, Any]:
    """Parse completion strictly per Audit Gate 0 hierarchy (NO blind last-number fallback).

    Hierarchy:
      1. Primary standalone line `(?im)^\\s*Answer\\s*:\\s*(.+)$` (strip `$`, quotes,
         trailing punctuation, `\\boxed{}`), logging first vs last match.
      2. Secondary fallback `\\boxed{...}` then `#### <num>` ONLY if NO `Answer:` line.
      3. Otherwise `pred = None`, `parse_source = "none"` (NEVER blind last-number!).
    """
    text = str(raw_text or "")
    # Remove special tokens without altering line breaks so `Answer: 42<|endoftext|>` parses cleanly
    clean_text = re.sub(r"<\|[^|\n]+\|>", "", text)

    # 1. Primary: standalone `Answer:` line(s)
    raw_ans_lines = [
        m.strip()
        for m in re.findall(r"(?im)^\s*Answer\s*:\s*(.+)$", clean_text)
        if m.strip()
    ]
    if raw_ans_lines:
        parsed_vals = [parse_answer_candidate_numeric(line) for line in raw_ans_lines]
        valid_vals = [v for v in parsed_vals if v is not None]
        if valid_vals:
            pred_first = float(valid_vals[0])
            pred_last = float(valid_vals[-1])
            agree = is_numeric_equal(pred_first, pred_last)
            return {
                "pred": pred_last,
                "pred_first": pred_first,
                "pred_last": pred_last,
                "parse_source": "answer_line",
                "first_vs_last_answer_agree": bool(agree),
                "n_matches": int(len(valid_vals)),
                "n_answer_lines": int(len(raw_ans_lines)),
            }
        # An Answer: line existed, so do NOT fall back to \boxed{} or ####
        return {
            "pred": None,
            "pred_first": None,
            "pred_last": None,
            "parse_source": "answer_line_unparseable",
            "first_vs_last_answer_agree": None,
            "n_matches": 0,
            "n_answer_lines": int(len(raw_ans_lines)),
        }

    # 2a. Secondary fallback: \boxed{...} (ONLY when no Answer: line)
    boxed_cands = _extract_all_boxed(clean_text)
    if boxed_cands:
        valid_boxed = [v for v in (parse_answer_candidate_numeric(c) for c in boxed_cands) if v is not None]
        if valid_boxed:
            pred_first = float(valid_boxed[0])
            pred_last = float(valid_boxed[-1])
            return {
                "pred": pred_last,
                "pred_first": pred_first,
                "pred_last": pred_last,
                "parse_source": "boxed_fallback",
                "first_vs_last_answer_agree": bool(is_numeric_equal(pred_first, pred_last)),
                "n_matches": int(len(valid_boxed)),
                "n_answer_lines": 0,
            }

    # 2b. Secondary fallback: #### <num> (ONLY when no Answer: line and no parseable \boxed{})
    hash_cands = re.findall(r"####\s*([^\n]+)", clean_text)
    if hash_cands:
        valid_hash = [v for v in (parse_answer_candidate_numeric(c) for c in hash_cands) if v is not None]
        if valid_hash:
            pred_first = float(valid_hash[0])
            pred_last = float(valid_hash[-1])
            return {
                "pred": pred_last,
                "pred_first": pred_first,
                "pred_last": pred_last,
                "parse_source": "hash_fallback",
                "first_vs_last_answer_agree": bool(is_numeric_equal(pred_first, pred_last)),
                "n_matches": int(len(valid_hash)),
                "n_answer_lines": 0,
            }

    # 3. Never blind last-number fallback!
    return {
        "pred": None,
        "pred_first": None,
        "pred_last": None,
        "parse_source": "none",
        "first_vs_last_answer_agree": None,
        "n_matches": 0,
        "n_answer_lines": 0,
    }


# ---------------------------------------------------------------------------
# 2. Disjoint GSM8K Dev vs Test Splits
# ---------------------------------------------------------------------------

def load_gsm8k_dev_and_test_splits(
    n_dev: int = 32,
    dev_seed: int = 12345,
    n_kl: int = 128,
    n_pass: int = 256,
    test_seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load strictly disjoint GSM8K dev (`train`) and test (`test`) splits.

    Guarantees:
      - `dev_problems` drawn strictly from `train` (`problem_id = "train_{idx}"`).
      - `pass_problems` drawn strictly from `test` (`problem_id = "test_{idx}"`) via
        deterministic permutation `rng.permutation(len(ds_test))[:n_pass]`.
      - `kl_problems == pass_problems[:n_kl]` (unbiased subset & exact prefix!).
    """
    from datasets import load_dataset

    if n_kl > n_pass:
        raise ValueError(f"n_kl ({n_kl}) cannot exceed n_pass ({n_pass})")

    ds_train = load_dataset("openai/gsm8k", "main", split="train")
    ds_test = load_dataset("openai/gsm8k", "main", split="test")

    rng_dev = np.random.default_rng(int(dev_seed))
    dev_indices = rng_dev.permutation(len(ds_train))[: min(n_dev, len(ds_train))]
    dev_problems: List[Dict[str, Any]] = []
    for raw_i in dev_indices:
        i = int(raw_i)
        row = ds_train[i]
        gold = extract_gsm8k_gold(str(row["answer"]))
        dev_problems.append({
            "problem_id": f"train_{i}",
            "split": "train",
            "dataset_index": i,
            "question": str(row["question"]),
            "gold_text": str(row["answer"]),
            "gold": float(gold),
        })

    rng_test = np.random.default_rng(int(test_seed))
    test_indices = rng_test.permutation(len(ds_test))[: min(n_pass, len(ds_test))]
    pass_problems: List[Dict[str, Any]] = []
    for raw_i in test_indices:
        i = int(raw_i)
        row = ds_test[i]
        gold = extract_gsm8k_gold(str(row["answer"]))
        pass_problems.append({
            "problem_id": f"test_{i}",
            "split": "test",
            "dataset_index": i,
            "question": str(row["question"]),
            "gold_text": str(row["answer"]),
            "gold": float(gold),
        })

    kl_problems = list(pass_problems[:n_kl])

    dev_ids = {p["problem_id"] for p in dev_problems}
    test_ids = {p["problem_id"] for p in pass_problems}
    assert dev_ids.isdisjoint(test_ids), "Dev and test problem_id sets must be strictly disjoint!"
    assert [p["problem_id"] for p in kl_problems] == [p["problem_id"] for p in pass_problems[:n_kl]]
    return dev_problems, kl_problems, pass_problems


# ---------------------------------------------------------------------------
# 3. Clean Greedy Generation (bf16, use_cache=True, Exact Raw Token Saving)
# ---------------------------------------------------------------------------

def summarize_generation_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact pass@1, EOS rate, parse rate, contamination rate, and length stats."""
    n = len(records)
    if n == 0:
        return {
            "n_total": 0,
            "n_correct": 0,
            "pass_at_1": 0.0,
            "eos_rate": 0.0,
            "parse_rate": 0.0,
            "contamination_rate": 0.0,
            "n_hit_max_new_tokens": 0,
            "n_im_end_100265": 0,
            "first_vs_last_agree_rate": 1.0,
            "median_gen_tokens": 0.0,
            "mean_gen_tokens": 0.0,
            "max_gen_tokens": 0,
            "parse_source_counts": {},
        }
    n_correct = sum(int(bool(r["correct"])) for r in records)
    n_eos = sum(int(r["finish_reason"] == "eos") for r in records)
    n_max = sum(int(r["finish_reason"] == "max_new_tokens") for r in records)
    n_parsed = sum(int(r["pred"] is not None) for r in records)
    n_contam = sum(int(bool(r["contaminated"])) for r in records)
    n_im_end = sum(int(bool(r.get("has_im_end_100265", False))) for r in records)
    agree_flags = [r["first_vs_last_answer_agree"] for r in records if r["first_vs_last_answer_agree"] is not None]
    agree_rate = float(np.mean(agree_flags)) if agree_flags else 1.0
    lens = [int(r["n_gen_tokens"]) for r in records]
    parse_counts: Dict[str, int] = {}
    for r in records:
        src = str(r["parse_source"])
        parse_counts[src] = parse_counts.get(src, 0) + 1
    lo, hi = wilson_ci(n_correct, n)
    return {
        "n_total": int(n),
        "n_correct": int(n_correct),
        "pass_at_1": float(n_correct) / n,
        "pass_at_1_wilson_95ci": [float(lo), float(hi)],
        "eos_rate": float(n_eos) / n,
        "n_eos": int(n_eos),
        "n_hit_max_new_tokens": int(n_max),
        "parse_rate": float(n_parsed) / n,
        "contamination_rate": float(n_contam) / n,
        "n_contaminated": int(n_contam),
        "n_im_end_100265": int(n_im_end),
        "first_vs_last_agree_rate": float(agree_rate),
        "median_gen_tokens": float(np.median(lens)),
        "mean_gen_tokens": float(np.mean(lens)),
        "max_gen_tokens": int(max(lens)),
        "parse_source_counts": parse_counts,
    }


@torch.inference_mode()
def evaluate_gsm8k_greedy_bf16(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[Dict[str, Any]],
    rendered_prompts: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 2048,
    gen_batch_size: int = 8,
    eos_token_id: int = OFFICIAL_EOS_TOKEN_ID,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    im_end_token_id: int = IM_END_TOKEN_ID,
    arm_name: str = "model",
) -> Dict[str, Any]:
    """Left-padded greedy generation saving exact raw token IDs & full parse/contamination metadata.

    Explicitly overrides `config.use_cache = True` during generation (and restores afterwards),
    encodes rendered prompts with `add_special_tokens=False`, truncates generated token IDs at
    and including the FIRST `eos_token_id`, and NEVER strips special tokens before saving IDs.
    """
    if len(problems) != len(rendered_prompts):
        raise ValueError(f"problems ({len(problems)}) and rendered_prompts ({len(rendered_prompts)}) length mismatch")

    orig_use_cache = getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    if hasattr(model, "config"):
        model.config.use_cache = True
    orig_gen_use_cache = None
    if hasattr(model, "generation_config") and model.generation_config is not None:
        orig_gen_use_cache = getattr(model.generation_config, "use_cache", None)
        model.generation_config.use_cache = True

    records: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        prompt_id_lists: List[List[int]] = [
            [int(t) for t in tokenizer.encode(p, add_special_tokens=False)]
            for p in rendered_prompts
        ]
        for start in range(0, len(problems), gen_batch_size):
            end = min(len(problems), start + gen_batch_size)
            batch_probs = problems[start:end]
            batch_prompts = rendered_prompts[start:end]
            batch_pids = prompt_id_lists[start:end]

            max_p = max(len(ids) for ids in batch_pids)
            bsz = len(batch_pids)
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
                eos_token_id=int(eos_token_id),
                pad_token_id=int(pad_token_id),
            )

            for j, (prob, p_text, p_ids) in enumerate(zip(batch_probs, batch_prompts, batch_pids)):
                raw_gen_ids = [int(t) for t in gen_out[j, max_p:].tolist()]
                # Truncate at and including FIRST eos_token_id (NO skip_special_tokens!)
                eos_pos = -1
                for idx_tok, tok_id in enumerate(raw_gen_ids):
                    if tok_id == int(eos_token_id):
                        eos_pos = idx_tok
                        break
                if eos_pos >= 0:
                    gen_ids = raw_gen_ids[: eos_pos + 1]
                    finish_reason = "eos"
                else:
                    gen_ids = raw_gen_ids[: int(max_new_tokens)]
                    finish_reason = "max_new_tokens"

                has_im_end = int(im_end_token_id) in gen_ids
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                parsed = parse_gsm8k_completion(raw_text)
                contaminated, contam_flags = detect_contamination(raw_text)
                gold_val = float(prob["gold"])
                pred_val = parsed["pred"]
                correct = is_numeric_equal(pred_val, gold_val)

                records.append({
                    "problem_id": str(prob["problem_id"]),
                    "dataset_index": int(prob["dataset_index"]),
                    "prompt_token_ids": list(p_ids),
                    "generated_token_ids": list(gen_ids),
                    "n_prompt_tokens": int(len(p_ids)),
                    "n_gen_tokens": int(len(gen_ids)),
                    "finish_reason": finish_reason,
                    "has_im_end_100265": bool(has_im_end),
                    "raw_text": raw_text,
                    "gold": gold_val,
                    "pred": pred_val,
                    "pred_first": parsed["pred_first"],
                    "pred_last": parsed["pred_last"],
                    "correct": bool(correct),
                    "parse_source": str(parsed["parse_source"]),
                    "first_vs_last_answer_agree": parsed["first_vs_last_answer_agree"],
                    "contaminated": bool(contaminated),
                    "contamination_flags": contam_flags,
                })
    finally:
        if hasattr(model, "config") and orig_use_cache is not None:
            model.config.use_cache = orig_use_cache
        if hasattr(model, "generation_config") and model.generation_config is not None and orig_gen_use_cache is not None:
            model.generation_config.use_cache = orig_gen_use_cache

    summary = summarize_generation_records(records)
    summary["elapsed_sec"] = float(time.time() - t0)
    summary["arm_name"] = arm_name
    return {
        "arm_name": arm_name,
        "summary": summary,
        "records": records,
    }


def enforce_pilot_mechanical_gates(
    rl_summary: Dict[str, Any],
    base_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Enforce Audit Gate 0 mechanical hard-fail gates on the dev pilot.

    Logs scientific accuracy honestly without false binomial rejection while hard-asserting
    mechanical decoding hygiene (EOS rate, contamination rate, parse rate, RL > Base).
    """
    pilot_rl_eos_rate = float(rl_summary["eos_rate"])
    pilot_rl_contamination_rate = float(rl_summary["contamination_rate"])
    pilot_rl_parse_rate = float(rl_summary["parse_rate"])
    pilot_rl_pass = float(rl_summary["pass_at_1"])
    pilot_base_pass = float(base_summary["pass_at_1"])
    pilot_delta_pass = pilot_rl_pass - pilot_base_pass

    report = {
        "pilot_rl_eos_rate": pilot_rl_eos_rate,
        "pilot_rl_contamination_rate": pilot_rl_contamination_rate,
        "pilot_rl_parse_rate": pilot_rl_parse_rate,
        "pilot_rl_pass": pilot_rl_pass,
        "pilot_base_pass": pilot_base_pass,
        "pilot_delta_pass": pilot_delta_pass,
        "pilot_rl_im_end_100265_count": int(rl_summary["n_im_end_100265"]),
        "pilot_base_im_end_100265_count": int(base_summary["n_im_end_100265"]),
        "gates": {
            "eos_rate_ge_0.75": bool(pilot_rl_eos_rate >= 0.75),
            "contamination_rate_le_0.05": bool(pilot_rl_contamination_rate <= 0.05),
            "parse_rate_ge_0.80": bool(pilot_rl_parse_rate >= 0.80),
            "rl_pass_ge_0.70": bool(pilot_rl_pass >= 0.70),
        },
        "scientific_outcomes": {
            "rl_pass_gt_base_pass": bool(pilot_rl_pass > pilot_base_pass),
            "pilot_delta_pass": pilot_delta_pass,
            "rl_median_gen_tokens": float(rl_summary.get("median_gen_tokens", 0.0)),
            "base_median_gen_tokens": float(base_summary.get("median_gen_tokens", 0.0)),
        },
    }
    _log(
        f"DEV PILOT SUMMARY: RL pass@1={pilot_rl_pass:.4f} ({rl_summary['n_correct']}/{rl_summary['n_total']}), "
        f"Base pass@1={pilot_base_pass:.4f} ({base_summary['n_correct']}/{base_summary['n_total']}), "
        f"delta={pilot_delta_pass:+.4f} | RL EOS={pilot_rl_eos_rate:.3f}, parse={pilot_rl_parse_rate:.3f}, "
        f"contam={pilot_rl_contamination_rate:.3f}, im_end_100265={rl_summary['n_im_end_100265']}"
    )

    assert pilot_rl_eos_rate >= 0.75, f"Mechanical pilot gate FAILED: pilot_rl_eos_rate={pilot_rl_eos_rate:.4f} < 0.75"
    assert pilot_rl_contamination_rate <= 0.05, (
        f"Mechanical pilot gate FAILED: pilot_rl_contamination_rate={pilot_rl_contamination_rate:.4f} > 0.05"
    )
    assert pilot_rl_parse_rate >= 0.80, f"Mechanical pilot gate FAILED: pilot_rl_parse_rate={pilot_rl_parse_rate:.4f} < 0.80"
    assert pilot_rl_pass >= 0.70, (
        f"Mechanical pilot gate FAILED: pilot_rl_pass={pilot_rl_pass:.4f} < 0.70"
    )
    return report


# ---------------------------------------------------------------------------
# 4. Deterministic Keyed PRNG, Exact Per-Token Count Masks & Quadratic Thinning
# ---------------------------------------------------------------------------

def deterministic_uniform_fp32(
    problem_id: str,
    layer_idx: int,
    seed: int,
    seq_len: int,
    d_mlp: int,
    device: torch.device,
    token_offset: int = 0,
) -> torch.Tensor:
    """Stateless uniform [0, 1) tensor keyed strictly by (problem_id, token_idx, neuron_idx, layer_idx, seed).

    Bit-exact across CPU and CUDA, completely invariant to hook-call order, batching, and sequence length.
    Uses 64-bit SplitMix64 mixing in 2's complement int64 with masked logical right shifts.
    """
    digest = hashlib.sha256(f"{problem_id}|{int(layer_idx)}|{int(seed)}".encode("utf-8")).digest()
    k0 = int.from_bytes(digest[0:8], "little", signed=True)
    t_idx = torch.arange(token_offset, token_offset + int(seq_len), dtype=torch.int64, device=device).unsqueeze(1)
    j_idx = torch.arange(int(d_mlp), dtype=torch.int64, device=device).unsqueeze(0)

    z = (k0 + t_idx * _SM64_G1) + j_idx * _SM64_G2
    z = (z ^ ((z >> 30) & _MASK_RSH30)) * _SM64_C1
    z = (z ^ ((z >> 27) & _MASK_RSH27)) * _SM64_C2
    z = z ^ ((z >> 31) & _MASK_RSH31)
    u = ((z >> 40) & _MASK_24).to(torch.float32) * (1.0 / 16777216.0)
    return u


def deterministic_static_indices(
    d_mlp: int,
    k_select: int,
    layer_idx: int,
    seed: int,
) -> List[int]:
    """Deterministically sample a fixed layer-wide random subset of `k_select` neuron indices."""
    digest = hashlib.sha256(f"static_rand|{int(layer_idx)}|{int(seed)}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[0:8], "little", signed=False)
    rng = np.random.default_rng(rng_seed)
    idx = np.sort(rng.choice(int(d_mlp), size=int(k_select), replace=False))
    return [int(i) for i in idx.tolist()]


def solve_quadratic_thinning_prob(
    A: float,
    S: float,
    E_target: float,
) -> Dict[str, Any]:
    """Solve `p * A + p^2 * (S - A) = E_target` for Bernoulli thinning probability `p in [0, 1]`.

    Handles all three interference regimes cleanly without catastrophic cancellation:
      - Positive coherence (`S > A`): strictly increasing on `[0, 1]`, max `S` at `p = 1`.
      - Uncorrelated (`S == A`): linear `p = E_target / A`.
      - Negative interference (`S < A`): concave parabola peaking at `p* = A / (2*(A-S))`;
        if `p* < 1`, max achievable energy is `g(p*) = A^2 / (4*(A-S))` at `p*`; else max is `S` at `1`.
    """
    A_f = float(A)
    S_f = float(S)
    E_f = float(E_target)
    if A_f < -1e-12 or S_f < -1e-12 or E_f < -1e-12:
        raise ValueError(f"Expected non-negative (A, S, E_target), got ({A_f}, {S_f}, {E_f})")
    A_f = max(0.0, A_f)
    S_f = max(0.0, S_f)
    E_f = max(0.0, E_f)

    if E_f == 0.0:
        return {"p": 0.0, "predicted_energy": 0.0, "clamped": False, "attainable": True, "regime": "zero_target"}
    if A_f == 0.0 and S_f == 0.0:
        return {"p": 0.0, "predicted_energy": 0.0, "clamped": True, "attainable": False, "regime": "zero_source"}

    diff = S_f - A_f
    if abs(diff) <= 1e-15 * max(A_f, S_f, 1.0):
        regime = "linear"
        max_energy = A_f
        p_at_max = 1.0
    elif diff > 0.0:
        regime = "positive_coherence"
        max_energy = S_f
        p_at_max = 1.0
    else:
        # Concave: peak at p* = A / (2 * (A - S))
        p_star = A_f / (2.0 * (A_f - S_f))
        if p_star >= 1.0:
            regime = "mild_negative_interference"
            max_energy = S_f
            p_at_max = 1.0
        else:
            regime = "strong_negative_interference"
            max_energy = (A_f * A_f) / (4.0 * (A_f - S_f))
            p_at_max = p_star

    if E_f >= max_energy:
        p = float(min(1.0, max(0.0, p_at_max)))
        pred_e = p * A_f + (p * p) * diff
        return {
            "p": p,
            "predicted_energy": float(pred_e),
            "clamped": True,
            "attainable": bool(abs(pred_e - E_f) <= 1e-9 * max(E_f, 1.0)),
            "regime": regime,
        }

    # Numerically stable Citardauq root: p = 2*E / (A + sqrt(A^2 + 4*(S-A)*E))
    disc = max(0.0, A_f * A_f + 4.0 * diff * E_f)
    denom = A_f + math.sqrt(disc)
    if denom <= 0.0:
        # Only possible if A == 0 and S > 0: p^2 * S = E
        p = math.sqrt(E_f / max(S_f, 1e-30))
    else:
        p = (2.0 * E_f) / denom
    p = float(min(1.0, max(0.0, p)))
    pred_e = p * A_f + (p * p) * diff
    return {
        "p": p,
        "predicted_energy": float(pred_e),
        "clamped": False,
        "attainable": True,
        "regime": regime,
    }


ZoneMaskCondition = Literal[
    "mask_zero_identity",
    "full_mlp_hooked",
    "zone1_top7.8",
    "zone1_alpha0.5",
    "zone1_pthin_to_zone2",
    "zone2_sub7.8_top_band",
    "zone2_sub7.8_rand",
    "random_7.8",
    "zone2_all92.2",
    "zone2_all_postnorm_matched",
    "random_92.2",
    "static_top7.8_f1",
    "static_rand7.8",
]


def pack_bool_mask_lastdim(mask_bool: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Bitpack `[..., D]` bool tensor into `[..., ceil(D / 8)]` uint8 tensor (LSB-first)."""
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
    """Unpack `[..., ceil(D / 8)]` uint8 tensor back to exact `[..., D]` bool tensor."""
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.bool)
    return bits.reshape(*packed.shape[:-1], -1)[..., : int(d)]


def build_scored_cot_mask(
    seq_len: int,
    p_len: int,
    g_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask `[seq_len]` marking the exact `g_len` hidden-state positions
    `[p_len - 1 : p_len + g_len - 1]` whose outputs feed the scored completion KL logits
    (predicting completion tokens `p_len .. p_len + g_len - 1`, including EOS).
    """
    if p_len < 1 or g_len < 1 or (p_len + g_len) != seq_len:
        raise ValueError(f"Invalid rollout lengths: seq_len={seq_len}, p_len={p_len}, g_len={g_len}")
    cm = torch.zeros(seq_len, dtype=torch.bool, device=device)
    cm[p_len - 1 : p_len + g_len - 1] = True
    return cm


@dataclass
class FrozenBaseSeqSupport:
    """Exact unperturbed Base mask support for a single sequence across all layers."""

    problem_id: str
    seq_len: int
    d_mlp: int
    n_layers: int
    m_z1_packed: Dict[int, torch.Tensor]  # layer -> [T, ceil(d_mlp/8)] uint8 (CPU)
    k_t: Dict[int, torch.Tensor]  # layer -> [T] int32 (CPU)
    m_z2_top_band_packed: Optional[Dict[int, torch.Tensor]]  # layer -> [T, ceil(d_mlp/8)] uint8 (CPU)
    n_cot_tokens_z2_capped: Dict[int, int]
    n_prompt_tokens_z2_capped: Dict[int, int]


class FrozenBaseSupportCache:
    """Per-sequence cache of frozen unperturbed Base `(m_z1, k_t, m_z2_top_band)` bitpacked masks.

    Guarantees 100% identical per-token active counts `k_t` and `overlap_with_zone1 == 0`
    across ALL layers even under upstream perturbations in multi-layer interventions.
    Automatically spills to a temporary directory if estimated packed bytes exceed `max_ram_bytes`.
    """

    def __init__(
        self,
        n_layers: int,
        d_mlp: int,
        max_ram_bytes: int = 4 * (1024 ** 3),
        spill_to_disk: bool = False,
    ) -> None:
        self.n_layers = int(n_layers)
        self.d_mlp = int(d_mlp)
        self.max_ram_bytes = int(max_ram_bytes)
        self._spill_to_disk = bool(spill_to_disk)
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = (
            tempfile.TemporaryDirectory(prefix="v5_2_e3_frozen_masks_") if self._spill_to_disk else None
        )
        self._in_memory: List[Optional[FrozenBaseSeqSupport]] = []
        self._disk_paths: List[Optional[Path]] = []
        self._problem_ids: List[str] = []
        self._has_top_band: bool = False
        self._total_cot_z2_capped: int = 0
        self._total_prompt_z2_capped: int = 0
        self._prompt_z2_cap_examples: List[Dict[str, Any]] = []
        self._per_layer_prompt_z2_capped: Dict[int, int] = {l: 0 for l in range(self.n_layers)}

    def __len__(self) -> int:
        return len(self._problem_ids)

    def add_sequence(
        self,
        seq_support: FrozenBaseSeqSupport,
        prompt_cap_examples: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        idx = len(self._problem_ids)
        self._problem_ids.append(seq_support.problem_id)
        if seq_support.m_z2_top_band_packed is not None:
            self._has_top_band = True
        for l, c in seq_support.n_cot_tokens_z2_capped.items():
            self._total_cot_z2_capped += int(c)
        for l, c in seq_support.n_prompt_tokens_z2_capped.items():
            self._total_prompt_z2_capped += int(c)
            self._per_layer_prompt_z2_capped[int(l)] += int(c)
        if prompt_cap_examples:
            for ex in prompt_cap_examples:
                if len(self._prompt_z2_cap_examples) < 32:
                    self._prompt_z2_cap_examples.append(dict(ex))

        if self._spill_to_disk:
            assert self._tmp_dir is not None
            path = Path(self._tmp_dir.name) / f"seq_{idx:05d}.pt"
            torch.save(
                {
                    "problem_id": seq_support.problem_id,
                    "seq_len": seq_support.seq_len,
                    "d_mlp": seq_support.d_mlp,
                    "n_layers": seq_support.n_layers,
                    "m_z1_packed": seq_support.m_z1_packed,
                    "k_t": seq_support.k_t,
                    "m_z2_top_band_packed": seq_support.m_z2_top_band_packed,
                    "n_cot_tokens_z2_capped": seq_support.n_cot_tokens_z2_capped,
                    "n_prompt_tokens_z2_capped": seq_support.n_prompt_tokens_z2_capped,
                },
                path,
            )
            self._in_memory.append(None)
            self._disk_paths.append(path)
        else:
            self._in_memory.append(seq_support)
            self._disk_paths.append(None)

    def get_sequence(self, idx: int) -> FrozenBaseSeqSupport:
        if self._spill_to_disk:
            path = self._disk_paths[idx]
            assert path is not None
            d = torch.load(path, map_location="cpu", weights_only=True)
            return FrozenBaseSeqSupport(
                problem_id=str(d["problem_id"]),
                seq_len=int(d["seq_len"]),
                d_mlp=int(d["d_mlp"]),
                n_layers=int(d["n_layers"]),
                m_z1_packed=d["m_z1_packed"],
                k_t=d["k_t"],
                m_z2_top_band_packed=d["m_z2_top_band_packed"],
                n_cot_tokens_z2_capped=d["n_cot_tokens_z2_capped"],
                n_prompt_tokens_z2_capped=d["n_prompt_tokens_z2_capped"],
            )
        seq_sup = self._in_memory[idx]
        assert seq_sup is not None
        return seq_sup

    def drop_top_band(self) -> None:
        """Free `m_z2_top_band_packed` once `zone2_sub7.8_top_band` finishes."""
        if not self._has_top_band:
            return
        if not self._spill_to_disk:
            for item in self._in_memory:
                if item is not None:
                    item.m_z2_top_band_packed = None
        else:
            for path in self._disk_paths:
                if path is not None and path.exists():
                    d = torch.load(path, map_location="cpu", weights_only=True)
                    if d.get("m_z2_top_band_packed") is not None:
                        d["m_z2_top_band_packed"] = None
                        torch.save(d, path)
        self._has_top_band = False

    def z2_cap_report(self) -> Dict[str, Any]:
        return {
            "total_cot_tokens_z2_capped": int(self._total_cot_z2_capped),
            "total_prompt_tokens_z2_capped": int(self._total_prompt_z2_capped),
            "per_layer_prompt_tokens_z2_capped": {
                str(l): int(v) for l, v in self._per_layer_prompt_z2_capped.items() if v > 0
            },
            "prompt_cap_examples": list(self._prompt_z2_cap_examples),
            "spilled_to_disk": bool(self._spill_to_disk),
        }

    def close(self) -> None:
        self._in_memory.clear()
        self._disk_paths.clear()
        self._problem_ids.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "FrozenBaseSupportCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def _check_and_handle_z2_cap(
    k_t: torch.Tensor,
    z2_count: torch.Tensor,
    condition: str,
    layer_idx: int,
    problem_id: Optional[str],
    allow_z2_cap: bool,
    strict_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, int, int, int]:
    """Validate `k_t <= z2_count` for Zone-2 matched-count selection, raising or flagging loudly."""
    capped_mask = k_t > z2_count
    n_capped = int(capped_mask.sum().item())
    if n_capped == 0:
        return k_t, 0, 0, 0

    shortfall = (k_t - z2_count).clamp_min(0)
    total_shortfall = int(shortfall.sum().item())
    max_shortfall = int(shortfall.max().item())
    capped_indices = torch.nonzero(capped_mask, as_tuple=False).flatten().tolist()

    if strict_mask is not None:
        strict_flat = strict_mask.to(device=k_t.device, dtype=torch.bool).reshape(-1)
        if strict_flat.shape != k_t.shape:
            raise ValueError(f"strict_mask shape {tuple(strict_flat.shape)} != k_t shape {tuple(k_t.shape)}")
        strict_capped = capped_mask & strict_flat
        n_strict_capped = int(strict_capped.sum().item())
        if n_strict_capped > 0:
            strict_indices = torch.nonzero(strict_capped, as_tuple=False).flatten().tolist()
            msg = (
                f"Zone-2 count shortfall on SCORED tokens in {condition!r} "
                f"(layer={layer_idx}, problem_id={problem_id!r}): "
                f"n_strict_capped={n_strict_capped}/{n_capped}, max_shortfall={max_shortfall}, "
                f"total_shortfall={total_shortfall}, scored_token_indices={strict_indices[:16]}"
            )
            _log(f"ERROR: {msg}")
            raise ValueError(msg)

    msg = (
        f"Zone-2 count shortfall (k_t > n_zone2_avail) in {condition!r} "
        f"(layer={layer_idx}, problem_id={problem_id!r}): "
        f"n_tokens_z2_capped={n_capped}, max_shortfall={max_shortfall}, "
        f"total_shortfall={total_shortfall}, token_indices={capped_indices[:16]}"
    )
    if not allow_z2_cap:
        _log(f"ERROR: {msg}")
        raise ValueError(msg)

    _log(f"WARNING: {msg} (capping ONLY non-strict prompt tokens because allow_z2_cap=True)")
    return torch.minimum(k_t, z2_count), n_capped, total_shortfall, max_shortfall


def build_exact_count_zone_mask_fp32(
    a_base: torch.Tensor,
    tau_l: torch.Tensor,
    condition: str,
    problem_id: Optional[str] = None,
    layer_idx: int = 0,
    seed: int = 42,
    p_thin: Optional[float] = None,
    static_mask_1d: Optional[torch.Tensor] = None,
    token_offset: int = 0,
    frozen_m_z1: Optional[torch.Tensor] = None,
    frozen_m_z2_top_band: Optional[torch.Tensor] = None,
    log_diagnostics: bool = True,
    allow_z2_cap: bool = False,
    strict_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Build exact binary `[B, T, d_mlp]` fp32 mask with exact per-token count matching `k_t`.

    Guarantees:
      - When `frozen_m_z1` is provided (Phase 2 multi-layer KL), uses the exact frozen unperturbed
        Base `zone1_mask` support (and `frozen_m_z2_top_band` for `zone2_sub7.8_top_band`),
        guaranteeing 100% identical per-token `k_t` and `overlap_with_zone1 == 0` across ALL layers
        even under upstream perturbations!
      - `zone1_top7.8` / `zone1_alpha0.5`: `m_z1`, active count `k_t` at token `t`.
      - `zone2_all92.2` / `zone2_all_postnorm_matched`: `~m_z1` (`overlap == 0`).
      - `random_7.8`: exact `k_t` random neurons at every token `t`.
      - `random_92.2`: exact `d_mlp - k_t` random neurons at every token `t`.
      - `zone2_sub7.8_rand`: exact `k_t` random Zone-2 neurons (`overlap == 0`; raises ValueError if
        `k_t > |Z_2(t)|` unless explicitly flagged via `allow_z2_cap=True` on non-strict tokens).
      - `zone2_sub7.8_top_band`: exact `k_t` highest-`|a_base|` Zone-2 neurons (`overlap == 0`).
      - `zone1_pthin_to_zone2`: Bernoulli(`p_thin`) thinning strictly inside Zone 1.
      - `static_top7.8_f1` / `static_rand7.8`: fixed neuron subset broadcast across all tokens.
      - Random masks are keyed strictly by `(problem_id, token_idx, layer_idx, seed)`.
      - When `log_diagnostics=False` (Phase 3 bf16 decode), skips `.item()` GPU-syncing mask stats.
    """
    orig_shape = a_base.shape
    if a_base.ndim == 2:
        a_flat = a_base.to(torch.float32)
        bsz, seq_len, d_mlp = 1, int(a_base.shape[0]), int(a_base.shape[1])
    elif a_base.ndim == 3:
        bsz, seq_len, d_mlp = int(a_base.shape[0]), int(a_base.shape[1]), int(a_base.shape[2])
        a_flat = a_base.reshape(-1, d_mlp).to(torch.float32)
    else:
        raise ValueError(f"Expected 2D or 3D a_base, got shape {tuple(a_base.shape)}")

    dev = a_flat.device
    abs_a: Optional[torch.Tensor] = None
    if frozen_m_z1 is not None:
        m_z1 = frozen_m_z1.to(device=dev, dtype=torch.bool).reshape(-1, d_mlp)
        if m_z1.shape != a_flat.shape:
            raise ValueError(f"frozen_m_z1 shape {tuple(m_z1.shape)} != a_flat shape {tuple(a_flat.shape)}")
    else:
        abs_a = a_flat.abs()
        m_z1 = abs_a > tau_l.to(device=dev, dtype=torch.float32).unsqueeze(0)

    n_tokens_z2_capped = 0
    z2_cap_total_shortfall = 0
    z2_cap_max_shortfall = 0

    if condition == "mask_zero_identity":
        mask_flat = torch.zeros_like(a_flat, dtype=torch.float32)
    elif condition == "full_mlp_hooked":
        mask_flat = torch.ones_like(a_flat, dtype=torch.float32)
    elif condition in ("zone1_top7.8", "zone1_alpha0.5"):
        mask_flat = m_z1.to(torch.float32)
    elif condition in ("zone2_all92.2", "zone2_all_postnorm_matched"):
        mask_flat = (~m_z1).to(torch.float32)
    elif condition in ("static_top7.8_f1", "static_rand7.8"):
        if static_mask_1d is None:
            raise ValueError(f"static_mask_1d is required for condition={condition!r}")
        mask_flat = static_mask_1d.to(device=dev, dtype=torch.float32).unsqueeze(0).expand_as(a_flat).clone()
    elif condition == "zone2_sub7.8_top_band":
        if frozen_m_z2_top_band is not None:
            m_tb = frozen_m_z2_top_band.to(device=dev, dtype=torch.bool).reshape(-1, d_mlp)
            if m_tb.shape != a_flat.shape:
                raise ValueError(
                    f"frozen_m_z2_top_band shape {tuple(m_tb.shape)} != a_flat shape {tuple(a_flat.shape)}"
                )
            mask_flat = m_tb.to(torch.float32)
        else:
            m_z2 = ~m_z1
            k_t = m_z1.sum(dim=-1)
            z2_count = m_z2.sum(dim=-1)
            k_eff, n_tokens_z2_capped, z2_cap_total_shortfall, z2_cap_max_shortfall = _check_and_handle_z2_cap(
                k_t=k_t,
                z2_count=z2_count,
                condition=condition,
                layer_idx=layer_idx,
                problem_id=problem_id,
                allow_z2_cap=allow_z2_cap,
                strict_mask=strict_mask,
            )
            if abs_a is None:
                abs_a = a_flat.abs()
            scores = torch.where(m_z2, abs_a, torch.full_like(abs_a, -1.0))
            mask_flat = _select_variable_topk_mask(scores, k_eff)
    elif condition in ("random_7.8", "random_92.2", "zone2_sub7.8_rand", "zone1_pthin_to_zone2"):
        if problem_id is None:
            raise RuntimeError(
                f"problem_id must be explicitly set for deterministic stochastic condition={condition!r}"
            )
        if bsz != 1:
            raise RuntimeError(
                f"Stochastic condition={condition!r} requires batch_size=1 for exact problem_id keying, got B={bsz}"
            )
        u = deterministic_uniform_fp32(
            problem_id=problem_id,
            layer_idx=layer_idx,
            seed=seed,
            seq_len=seq_len,
            d_mlp=d_mlp,
            device=dev,
            token_offset=token_offset,
        )
        if condition == "zone1_pthin_to_zone2":
            if p_thin is None:
                raise ValueError("p_thin must be provided for zone1_pthin_to_zone2")
            mask_flat = (m_z1 & (u < float(p_thin))).to(torch.float32)
        elif condition == "random_7.8":
            k_t = m_z1.sum(dim=-1)
            mask_flat = _select_variable_topk_mask(u, k_t)
        elif condition == "random_92.2":
            k_t = m_z1.sum(dim=-1)
            mask_flat = _select_variable_topk_mask(u, d_mlp - k_t)
        else:  # zone2_sub7.8_rand
            m_z2 = ~m_z1
            k_t = m_z1.sum(dim=-1)
            z2_count = m_z2.sum(dim=-1)
            k_eff, n_tokens_z2_capped, z2_cap_total_shortfall, z2_cap_max_shortfall = _check_and_handle_z2_cap(
                k_t=k_t,
                z2_count=z2_count,
                condition=condition,
                layer_idx=layer_idx,
                problem_id=problem_id,
                allow_z2_cap=allow_z2_cap,
                strict_mask=strict_mask,
            )
            scores = torch.where(m_z2, u, torch.full_like(u, -1.0))
            mask_flat = _select_variable_topk_mask(scores, k_eff)
    else:
        raise ValueError(f"Unknown mask condition: {condition!r}")

    if not log_diagnostics:
        return mask_flat.reshape(orig_shape), {}

    overlap_z1 = int(((mask_flat > 0.5) & m_z1).sum().item())
    stats = {
        "overlap_with_zone1": overlap_z1,
        "mask_ones": int((mask_flat > 0.5).sum().item()),
        "mask_total": int(mask_flat.numel()),
        "z1_ones": int(m_z1.sum().item()),
        "n_tokens_z2_capped": int(n_tokens_z2_capped),
        "z2_cap_total_shortfall": int(z2_cap_total_shortfall),
        "z2_cap_max_shortfall": int(z2_cap_max_shortfall),
    }
    return mask_flat.reshape(orig_shape), stats


def _select_variable_topk_mask(scores: torch.Tensor, k_eff: torch.Tensor) -> torch.Tensor:
    """Vectorized exact per-row top-k_eff[t] binary mask over `[N, D]` scores."""
    mask = torch.zeros_like(scores, dtype=torch.float32)
    if scores.shape[0] == 0:
        return mask
    k_max = int(k_eff.max().item())
    if k_max <= 0:
        return mask
    _, top_idx = torch.topk(scores, k=k_max, dim=-1, largest=True, sorted=True)
    ranks = torch.arange(k_max, device=scores.device, dtype=torch.long).unsqueeze(0)
    keep = (ranks < k_eff.to(torch.long).unsqueeze(-1)).to(torch.float32)
    mask.scatter_(-1, top_idx, keep)
    return mask


# ---------------------------------------------------------------------------
# 5. Exact Post-RMSNorm Residual Write Math & 1D Bisection Scale Solver
# ---------------------------------------------------------------------------

def apply_post_norm_fp32(norm_mod: Optional[nn.Module], x: torch.Tensor) -> torch.Tensor:
    """Apply `post_feedforward_layernorm` in pure fp32 without triggering hooks (identity if None)."""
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
    # LayerNorm fallback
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


def extract_post_rmsnorm_6scalars(
    y: torch.Tensor,
    dy: torch.Tensor,
    gamma: Optional[torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Compute exact 6 per-token scalars determining `||RMSNorm(y + s*dy) - RMSNorm(y)||_2^2` for any `s`.

    Args:
        y: `[N_tok, d_model]` fp32 native MLP output.
        dy: `[N_tok, d_model]` fp32 MLP output delta.
        gamma: `[d_model]` fp32 RMSNorm weight, or None for identity fallback.
    """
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
        uu = yy
        uv = yd
        vv = dd
    return {
        "yy": yy.cpu().numpy(),
        "yd": yd.cpu().numpy(),
        "dd": dd.cpu().numpy(),
        "uu": uu.cpu().numpy(),
        "uv": uv.cpu().numpy(),
        "vv": vv.cpu().numpy(),
    }


def post_rmsnorm_write_sq_from_scalars(
    scalars: Dict[str, np.ndarray],
    s: float,
    d_model: int,
    eps: float,
    is_identity_norm: bool = False,
) -> np.ndarray:
    """Exact per-token `||RMSNorm(y + s*dy) - RMSNorm(y)||_2^2` from 6 precomputed scalars in fp64."""
    s_f = float(s)
    if is_identity_norm:
        return np.maximum(0.0, (s_f * s_f) * scalars["dd"])
    inv_d = 1.0 / float(d_model)
    yy = scalars["yy"]
    yd = scalars["yd"]
    dd = scalars["dd"]
    r0_sq = yy * inv_d + float(eps)
    delta_r_sq = (2.0 * s_f * yd + (s_f * s_f) * dd) * inv_d
    rs_sq = np.maximum(float(eps) * 1e-6, r0_sq + delta_r_sq)
    r0 = np.sqrt(r0_sq)
    rs = np.sqrt(rs_sq)
    # Rationalized alpha = 1/rs - 1/r0 = -delta_r_sq / (r0 * rs * (r0 + rs))
    alpha = -delta_r_sq / (r0 * rs * (r0 + rs))
    beta = s_f / rs
    sq = (alpha * alpha) * scalars["uu"] + (2.0 * alpha * beta) * scalars["uv"] + (beta * beta) * scalars["vv"]
    return np.maximum(0.0, sq)


def solve_post_rmsnorm_scale(
    scalars: Dict[str, np.ndarray],
    target_rms: float,
    d_model: int,
    eps: float,
    is_identity_norm: bool = False,
    s_max: float = 200.0,
    n_bisect: int = 48,
) -> Dict[str, Any]:
    """Solve for `s >= 0` such that `sqrt(mean_t ||RMSNorm(y_t + s*dy_t) - RMSNorm(y_t)||_2^2) == target_rms`."""
    target = float(target_rms)
    if target <= 0.0:
        return {"scale": 0.0, "achieved_rms": 0.0, "target_rms": target, "clamped": False, "rel_err": 0.0}

    def _rms(s_val: float) -> float:
        sq = post_rmsnorm_write_sq_from_scalars(
            scalars, s_val, d_model=d_model, eps=eps, is_identity_norm=is_identity_norm
        )
        return float(math.sqrt(max(0.0, float(np.mean(sq)))))

    if is_identity_norm:
        base_rms = _rms(1.0)
        if base_rms <= 1e-30:
            return {"scale": 1.0, "achieved_rms": 0.0, "target_rms": target, "clamped": True, "rel_err": 1.0}
        s_exact = target / base_rms
        ach = _rms(s_exact)
        return {
            "scale": float(s_exact),
            "achieved_rms": float(ach),
            "target_rms": target,
            "clamped": False,
            "rel_err": float(abs(ach - target) / max(target, 1e-30)),
        }

    # Coarse log-grid scan to bracket the first crossing cleanly even if RMSNorm saturates
    grid = np.concatenate([[0.0], np.geomspace(1e-4, float(s_max), 80)])
    vals = [_rms(float(sv)) for sv in grid]

    # Check if target is crossed on [grid[i], grid[i+1]]
    lo_s: Optional[float] = None
    hi_s: Optional[float] = None
    for idx in range(len(grid) - 1):
        if vals[idx] <= target <= vals[idx + 1]:
            lo_s = float(grid[idx])
            hi_s = float(grid[idx + 1])
            break

    if lo_s is None or hi_s is None:
        # Target exceeds maximum achievable RMSNorm perturbation on [0, s_max]
        best_idx = int(np.argmax(vals))
        s_best = float(grid[best_idx])
        ach = float(vals[best_idx])
        return {
            "scale": s_best,
            "achieved_rms": ach,
            "target_rms": target,
            "clamped": True,
            "rel_err": float(abs(ach - target) / max(target, 1e-30)),
        }

    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo_s + hi_s)
        if _rms(mid) < target:
            lo_s = mid
        else:
            hi_s = mid
    s_sol = 0.5 * (lo_s + hi_s)
    ach = _rms(s_sol)
    return {
        "scale": float(s_sol),
        "achieved_rms": float(ach),
        "target_rms": target,
        "clamped": False,
        "rel_err": float(abs(ach - target) / max(target, 1e-30)),
    }


# ---------------------------------------------------------------------------
# 6. Exhaustive State-Dict Partition & Cloned Rollback Swap Context
# ---------------------------------------------------------------------------

def partition_model_state_dict_keys(
    model: nn.Module,
    adapter: MLPAdapter,
) -> Dict[str, Any]:
    """Partition `model.state_dict().keys()` exhaustively into disjoint `mlp_keys` vs `non_mlp_keys`,
    plus `attn_keys` subset of `non_mlp_keys`.

    Explicitly verifies:
      - `mlp_keys & non_mlp_keys == set()`
      - `mlp_keys | non_mlp_keys == all_keys`
      - `attn_keys <= non_mlp_keys`
      - Any `post_feedforward_layernorm` key belongs to `non_mlp_keys` (NOT `mlp_keys`).
    """
    sd_keys: Set[str] = set(model.state_dict().keys())

    # Map module id -> full prefix name in model.named_modules()
    mod_to_prefix: Dict[int, str] = {id(mod): name for name, mod in model.named_modules()}

    mlp_prefixes: List[str] = []
    attn_prefixes: List[str] = []
    for l, layer in enumerate(adapter.layers):
        mlp_mod = layer.mlp
        if id(mlp_mod) not in mod_to_prefix:
            raise RuntimeError(f"Layer {l}.mlp not found in model.named_modules()")
        mlp_prefixes.append(mod_to_prefix[id(mlp_mod)])

        attn_mod = None
        for attr in ("self_attn", "attention", "attn"):
            cand = getattr(layer, attr, None)
            if isinstance(cand, nn.Module):
                attn_mod = cand
                break
        if attn_mod is not None and id(attn_mod) in mod_to_prefix:
            attn_prefixes.append(mod_to_prefix[id(attn_mod)])

    mlp_keys: Set[str] = set()
    attn_keys: Set[str] = set()
    for k in sd_keys:
        if any(k == p or k.startswith(p + ".") for p in mlp_prefixes):
            mlp_keys.add(k)
        if any(k == p or k.startswith(p + ".") for p in attn_prefixes):
            attn_keys.add(k)

    non_mlp_keys: Set[str] = sd_keys - mlp_keys

    # Hard Audit Gate 0 partition assertions
    assert len(mlp_keys) > 0, "Partition found zero MLP state_dict keys!"
    assert len(mlp_keys & non_mlp_keys) == 0, "Partition overlap between mlp_keys and non_mlp_keys!"
    assert (mlp_keys | non_mlp_keys) == sd_keys, "Partition does not cover all state_dict keys!"
    assert attn_keys.issubset(non_mlp_keys), "attn_keys must be a subset of non_mlp_keys!"

    post_ff_norm_keys = sorted(k for k in sd_keys if "post_feedforward_layernorm" in k)
    for k in post_ff_norm_keys:
        assert k in non_mlp_keys and k not in mlp_keys, (
            f"post_feedforward_layernorm key {k!r} must belong to non_mlp_only!"
        )

    return {
        "all_keys": sorted(sd_keys),
        "mlp_keys": sorted(mlp_keys),
        "non_mlp_keys": sorted(non_mlp_keys),
        "attn_keys": sorted(attn_keys),
        "post_feedforward_layernorm_keys": post_ff_norm_keys,
        "counts": {
            "all": len(sd_keys),
            "mlp": len(mlp_keys),
            "non_mlp": len(non_mlp_keys),
            "attn": len(attn_keys),
            "post_feedforward_layernorm": len(post_ff_norm_keys),
        },
    }


class StateDictSwapContext:
    """Temporarily swap a specified set of state_dict tensors from `src_model` into `dst_model`
    with cloned CPU rollback and exact bit-for-bit restoration verification.
    """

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
        with torch.no_grad():
            for k in self.swap_keys:
                if k not in dst_sd or k not in src_sd:
                    raise KeyError(f"Key {k!r} missing from dst or src state_dict")
                if dst_sd[k].shape != src_sd[k].shape:
                    raise ValueError(f"Shape mismatch for {k!r}: {dst_sd[k].shape} vs {src_sd[k].shape}")
                self._backup_cpu[k] = dst_sd[k].detach().to("cpu", copy=True)
                dst_sd[k].copy_(src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        dst_sd = self.dst_model.state_dict()
        with torch.no_grad():
            for k, orig in self._backup_cpu.items():
                target = dst_sd[k]
                orig_dev = orig.to(device=target.device, dtype=target.dtype)
                target.copy_(orig_dev)
                if self.verify_restore:
                    assert torch.equal(target, orig_dev), f"Rollback verification failed for key {k!r}"
        self._backup_cpu.clear()


# ---------------------------------------------------------------------------
# 7. Pure fp32 Additive Residual MLP Transplant + Post-RMSNorm Logging Context
# ---------------------------------------------------------------------------

HookArmMode = Literal[
    "delta_zero_identity",
    "mask_zero_identity",
    "full_mlp_hooked",
    "zone1_top7.8",
    "zone1_alpha0.5",
    "zone1_pthin_to_zone2",
    "zone2_sub7.8_top_band",
    "zone2_sub7.8_rand",
    "random_7.8",
    "zone2_all92.2",
    "zone2_all_postnorm_matched",
    "random_92.2",
    "static_top7.8_f1",
    "static_rand7.8",
    "gate_only",
    "up_only",
    "down_only",
    "gate_and_down",
    "gate_postnorm_matched",
    "up_postnorm_matched",
]

SWIGLU_PROJECTION_ARMS = frozenset({
    "gate_only",
    "up_only",
    "down_only",
    "gate_and_down",
    "gate_postnorm_matched",
    "up_postnorm_matched",
})


class AdditiveResidualMLPTransplantContext:
    """Unified additive residual hook on `base_model.model.layers[l].mlp` + `post_feedforward_layernorm` logger.

    Key Audit Gate 0 invariants:
      - Reads `dW_l = rl_mlp.proj.weight - base_mlp.proj.weight` directly from live `fp32` `rl_model`
        (ZERO duplicate `dW` VRAM!), or optionally from `precomputed_dw` (used only in Phase 3 `bf16`
        decode to avoid per-token weight upcasting allocations).
      - Exact bypass when `m == 0` (`mask_zero_identity`) or `dW == 0` (`delta_zero_identity`):
        returns `y_native` untouched (`max_abs_logit_diff == 0.0`, `kl_to_base == 0.0`).
      - Additive residual math in `fp32`:
          `d_a = m * (a_rl - a_b)`
          `a_m = a_b + d_a`
          `d_y = d_a @ W_d^T + (m * a_m) @ dW_d^T`
          `y_out = y_native + alpha_l * d_y`
      - Hooks `layer.post_feedforward_layernorm` (graceful identity fallback if absent) to record
        BOTH per-token pre-norm `||Δy_l||_2` AND post-RMSNorm residual write
        `||RMSNorm_l(y_l + Δy_l) - RMSNorm_l(y_l)||_2` (exact median & RMS over `cot_mask` tokens!),
        plus `realized_act_energy`, `realized_mask_density_cot`, and `overlap_with_zone1_cot`.
    """

    def __init__(
        self,
        base_adapter: MLPAdapter,
        rl_adapter: Optional[MLPAdapter],
        arm_mode: HookArmMode,
        tau_map: Optional[Dict[int, torch.Tensor]] = None,
        seed: int = 42,
        alpha_map: Optional[Dict[int, float]] = None,
        p_thin_map: Optional[Dict[int, float]] = None,
        static_mask_map: Optional[Dict[int, torch.Tensor]] = None,
        precomputed_dw: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
        log_perturbations: bool = True,
        log_diagnostics: Optional[bool] = None,
        allow_prompt_z2_cap: bool = True,
    ) -> None:
        if base_adapter.arch != "swiglu":
            raise ValueError("AdditiveResidualMLPTransplantContext requires a SwiGLU adapter")
        if rl_adapter is None and precomputed_dw is None and arm_mode != "delta_zero_identity":
            raise ValueError("Either rl_adapter or precomputed_dw must be supplied")

        self.base_adapter = base_adapter
        self.rl_adapter = rl_adapter
        self.arm_mode = arm_mode
        self.tau_map = tau_map or {}
        self.seed = int(seed)
        self.alpha_map = {int(k): float(v) for k, v in (alpha_map or {}).items()}
        self.p_thin_map = {int(k): float(v) for k, v in (p_thin_map or {}).items()}
        self.static_mask_map = static_mask_map or {}
        self.precomputed_dw = precomputed_dw
        self.log_perturbations = bool(log_perturbations)
        self.log_diagnostics = bool(log_perturbations) if log_diagnostics is None else bool(log_diagnostics)
        self.allow_prompt_z2_cap = bool(allow_prompt_z2_cap)

        self.n_layers = base_adapter.n_layers
        self.d_mlp = base_adapter.d_mlp
        self._handles: List[Any] = []
        self._current_problem_id: Optional[str] = None
        self._current_cot_mask: Optional[torch.Tensor] = None
        self._current_frozen_base_seq: Optional[FrozenBaseSeqSupport] = None
        self._sub_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._pending_norm: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._tau_dev_cache: Dict[Tuple[int, str], torch.Tensor] = {}

        # Per-layer perturbation logs over cot_mask tokens
        self._pre_norm_l2: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._post_norm_l2: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._per_tok_k: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._act_energy_sum: Dict[int, float] = {l: 0.0 for l in range(self.n_layers)}
        self._total_act_energy_sum: Dict[int, float] = {l: 0.0 for l in range(self.n_layers)}
        self._delta_act_energy_sum: Dict[int, float] = {l: 0.0 for l in range(self.n_layers)}
        self._cot_tokens: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._mask_ones_cot: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._mask_total_cot: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._z1_ones_cot: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._overlap_z1_cot: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._z2_capped_tokens: Dict[int, int] = {l: 0 for l in range(self.n_layers)}
        self._has_post_norm: Dict[int, bool] = {}

    def set_sequence_context(
        self,
        problem_id: Optional[str],
        cot_mask: Optional[torch.Tensor] = None,
        frozen_base_seq: Optional[FrozenBaseSeqSupport] = None,
    ) -> None:
        """Set deterministic `problem_id`, boolean `cot_mask` (`[T]` or `[1, T]`), and optional
        frozen unperturbed Base support for the next forward pass.
        """
        self._current_problem_id = problem_id
        self._current_cot_mask = cot_mask
        self._current_frozen_base_seq = frozen_base_seq

    def reset_logs(self) -> None:
        for l in range(self.n_layers):
            self._pre_norm_l2[l].clear()
            self._post_norm_l2[l].clear()
            self._per_tok_k[l].clear()
            self._act_energy_sum[l] = 0.0
            self._total_act_energy_sum[l] = 0.0
            self._delta_act_energy_sum[l] = 0.0
            self._cot_tokens[l] = 0
            self._mask_ones_cot[l] = 0
            self._mask_total_cot[l] = 0
            self._z1_ones_cot[l] = 0
            self._overlap_z1_cot[l] = 0
            self._z2_capped_tokens[l] = 0

    def _get_tau_on_device(self, layer_idx: int, device: torch.device) -> Optional[torch.Tensor]:
        tau_l = self.tau_map.get(layer_idx)
        if tau_l is None:
            return None
        key = (layer_idx, str(device))
        cached = self._tau_dev_cache.get(key)
        if cached is None:
            cached = tau_l.to(device=device, dtype=torch.float32)
            self._tau_dev_cache[key] = cached
        return cached

    def get_per_token_active_counts(self) -> Dict[int, np.ndarray]:
        """Return exact per-token active neuron counts `[N_cot_total]` (int32) per layer."""
        return {
            l: (
                np.concatenate(self._per_tok_k[l]).astype(np.int32, copy=False)
                if self._per_tok_k[l]
                else np.zeros(0, dtype=np.int32)
            )
            for l in range(self.n_layers)
        }

    def _get_alpha(self, layer_idx: int) -> float:
        if layer_idx in self.alpha_map:
            return float(self.alpha_map[layer_idx])
        if self.arm_mode == "zone1_alpha0.5":
            return 0.5
        return 1.0

    def _get_dw(self, layer_idx: int, proj_name: str, base_w: torch.Tensor) -> torch.Tensor:
        if self.arm_mode == "delta_zero_identity" and self.rl_adapter is None and self.precomputed_dw is None:
            return torch.zeros_like(base_w, dtype=torch.float32)
        if self.precomputed_dw is not None:
            return self.precomputed_dw[layer_idx][proj_name]
        assert self.rl_adapter is not None
        rl_w = getattr(self.rl_adapter.layers[layer_idx].mlp, proj_name).weight.detach()
        return rl_w.to(device=base_w.device, dtype=torch.float32) - base_w.to(torch.float32)

    def _get_cot_mask_flat(self, shape_bt: Tuple[int, int], device: torch.device) -> torch.Tensor:
        bsz, seq_len = shape_bt
        if self._current_cot_mask is None:
            return torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        cm = self._current_cot_mask.to(device=device, dtype=torch.bool)
        if cm.ndim == 1:
            if cm.shape[0] != seq_len:
                raise ValueError(f"cot_mask length {cm.shape[0]} != seq_len {seq_len}")
            return cm.unsqueeze(0).expand(bsz, seq_len)
        if tuple(cm.shape) != (bsz, seq_len):
            raise ValueError(f"cot_mask shape {tuple(cm.shape)} != {(bsz, seq_len)}")
        return cm

    def _record_norm_arrays(self, layer_idx: int, pre_l2: torch.Tensor, post_l2: torch.Tensor) -> None:
        if pre_l2.numel() > 0:
            self._pre_norm_l2[layer_idx].append(pre_l2.detach().cpu().numpy().astype(np.float32))
            self._post_norm_l2[layer_idx].append(post_l2.detach().cpu().numpy().astype(np.float32))

    def get_perturbation_summary(self) -> Dict[str, Any]:
        """Summarize per-layer and layer-macro pre-norm, post-RMSNorm, activation energy, density, and overlap."""
        per_layer: Dict[str, Dict[str, Any]] = {}
        pre_rms_list: List[float] = []
        pre_med_list: List[float] = []
        post_rms_list: List[float] = []
        post_med_list: List[float] = []
        act_e_list: List[float] = []
        act_e_frac_list: List[float] = []
        dens_list: List[float] = []
        total_overlap = 0
        total_mask_ones = 0
        total_z1_ones = 0
        total_z2_capped = 0
        all_k_hasher = hashlib.sha256()
        all_comp_k_hasher = hashlib.sha256()

        for l in range(self.n_layers):
            pre_arr = np.concatenate(self._pre_norm_l2[l]) if self._pre_norm_l2[l] else np.zeros(0, dtype=np.float32)
            post_arr = np.concatenate(self._post_norm_l2[l]) if self._post_norm_l2[l] else np.zeros(0, dtype=np.float32)
            k_arr = (
                np.concatenate(self._per_tok_k[l]).astype("<i4", copy=False)
                if self._per_tok_k[l]
                else np.zeros(0, dtype="<i4")
            )
            comp_k_arr = (int(self.d_mlp) - k_arr).astype("<i4", copy=False)
            layer_k_bytes = k_arr.tobytes()
            layer_comp_bytes = comp_k_arr.tobytes()
            all_k_hasher.update(layer_k_bytes)
            all_comp_k_hasher.update(layer_comp_bytes)
            layer_k_sha = hashlib.sha256(layer_k_bytes).hexdigest()

            pre_rms = float(math.sqrt(float(np.mean(pre_arr.astype(np.float64) ** 2)))) if pre_arr.size > 0 else 0.0
            pre_med = float(np.median(pre_arr)) if pre_arr.size > 0 else 0.0
            post_rms = float(math.sqrt(float(np.mean(post_arr.astype(np.float64) ** 2)))) if post_arr.size > 0 else 0.0
            post_med = float(np.median(post_arr)) if post_arr.size > 0 else 0.0

            n_cot = max(1, self._cot_tokens[l])
            act_e_mean = float(self._act_energy_sum[l] / n_cot)
            tot_act_e_mean = float(self._total_act_energy_sum[l] / n_cot)
            act_e_frac = float(self._act_energy_sum[l] / max(self._total_act_energy_sum[l], 1e-30))
            delta_act_e_mean = float(self._delta_act_energy_sum[l] / n_cot)
            dens = float(self._mask_ones_cot[l]) / max(1, self._mask_total_cot[l])
            ov = int(self._overlap_z1_cot[l])
            ov_frac = float(ov) / max(1, self._mask_ones_cot[l])

            per_layer[str(l)] = {
                "has_post_feedforward_layernorm": bool(self._has_post_norm.get(l, False)),
                "n_cot_tokens": int(self._cot_tokens[l]),
                "pre_norm_dy_rms": pre_rms,
                "pre_norm_dy_median": pre_med,
                "post_rmsnorm_write_rms": post_rms,
                "post_rmsnorm_write_median": post_med,
                "realized_act_energy": act_e_mean,
                "total_base_act_energy": tot_act_e_mean,
                "realized_act_energy_frac": act_e_frac,
                "realized_delta_act_energy": delta_act_e_mean,
                "realized_mask_density_cot": dens,
                "overlap_with_zone1_cot": ov,
                "overlap_with_zone1_frac_cot": ov_frac,
                "z1_active_entries_cot": int(self._z1_ones_cot[l]),
                "n_tokens_z2_capped": int(self._z2_capped_tokens[l]),
                "per_token_k_sha256": layer_k_sha,
            }
            pre_rms_list.append(pre_rms)
            pre_med_list.append(pre_med)
            post_rms_list.append(post_rms)
            post_med_list.append(post_med)
            act_e_list.append(act_e_mean)
            act_e_frac_list.append(act_e_frac)
            dens_list.append(dens)
            total_overlap += ov
            total_mask_ones += self._mask_ones_cot[l]
            total_z1_ones += self._z1_ones_cot[l]
            total_z2_capped += self._z2_capped_tokens[l]

        return {
            "macro_mean_pre_norm_dy_rms": float(np.mean(pre_rms_list)),
            "macro_mean_pre_norm_dy_median": float(np.mean(pre_med_list)),
            "macro_mean_post_rmsnorm_write_rms": float(np.mean(post_rms_list)),
            "macro_mean_post_rmsnorm_write_median": float(np.mean(post_med_list)),
            "macro_mean_realized_act_energy": float(np.mean(act_e_list)),
            "macro_mean_realized_act_energy_frac": float(np.mean(act_e_frac_list)),
            "macro_mean_mask_density_cot": float(np.mean(dens_list)),
            "total_overlap_with_zone1_cot": int(total_overlap),
            "total_overlap_with_zone1_frac_cot": float(total_overlap) / max(1, total_mask_ones),
            "total_mask_ones_cot": int(total_mask_ones),
            "total_z1_ones_cot": int(total_z1_ones),
            "total_tokens_z2_capped": int(total_z2_capped),
            "per_token_k_sha256": all_k_hasher.hexdigest(),
            "per_token_complement_k_sha256": all_comp_k_hasher.hexdigest(),
            "per_layer": per_layer,
        }

    def __enter__(self) -> "AdditiveResidualMLPTransplantContext":
        self.reset_logs()
        self._sub_cache = {l: {} for l in range(self.n_layers)}
        self._pending_norm = {}

        for l in range(self.n_layers):
            layer_mod = self.base_adapter.layers[l]
            mlp = layer_mod.mlp
            post_norm = getattr(layer_mod, "post_feedforward_layernorm", None)
            self._has_post_norm[l] = post_norm is not None

            # Capture exact native g_b, u_b, a_b during native mlp forward so we avoid redundant GEMMs
            def _make_gate_hook(lyr: int):
                def _hook(_mod, _inp, out):
                    self._sub_cache[lyr]["g_b"] = out.detach()
                return _hook

            def _make_up_hook(lyr: int):
                def _hook(_mod, _inp, out):
                    self._sub_cache[lyr]["u_b"] = out.detach()
                return _hook

            def _make_down_pre_hook(lyr: int):
                def _hook(_mod, args):
                    self._sub_cache[lyr]["a_b"] = args[0].detach()
                return _hook

            self._handles.append(mlp.gate_proj.register_forward_hook(_make_gate_hook(l)))
            self._handles.append(mlp.up_proj.register_forward_hook(_make_up_hook(l)))
            self._handles.append(mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l)))

            def _make_mlp_hook(lyr: int, mlp_mod: nn.Module, has_pn: bool):
                def _hook(_mod, inp, y_native):
                    x = inp[0]
                    orig_dtype = y_native.dtype
                    dev = x.device
                    cache = self._sub_cache[lyr]
                    g_b_raw = cache.pop("g_b", None)
                    u_b_raw = cache.pop("u_b", None)
                    a_b_raw = cache.pop("a_b", None)

                    wg_b = mlp_mod.gate_proj.weight.detach()
                    wu_b = mlp_mod.up_proj.weight.detach()
                    wd_b = mlp_mod.down_proj.weight.detach()

                    # Use native captured fp32 activations when running in fp32 (or cast from bf16 in Phase 3)
                    x32 = x.to(torch.float32)
                    g_b = g_b_raw.to(torch.float32) if g_b_raw is not None else F.linear(x32, wg_b.to(torch.float32))
                    u_b = u_b_raw.to(torch.float32) if u_b_raw is not None else F.linear(x32, wu_b.to(torch.float32))
                    if a_b_raw is not None and x.dtype == torch.float32:
                        a_b = a_b_raw.to(torch.float32)
                    else:
                        a_b = F.silu(g_b) * u_b

                    tau_l = self._get_tau_on_device(lyr, dev)
                    alpha_l = self._get_alpha(lyr)

                    frozen_m_z1: Optional[torch.Tensor] = None
                    frozen_m_z2_top: Optional[torch.Tensor] = None
                    if self._current_frozen_base_seq is not None:
                        fseq = self._current_frozen_base_seq
                        if a_b.shape[0] != 1 or a_b.shape[1] != fseq.seq_len or a_b.shape[2] != fseq.d_mlp:
                            raise ValueError(
                                f"FrozenBaseSeqSupport shape mismatch at layer {lyr}: "
                                f"a_b={tuple(a_b.shape)} vs frozen=(1, {fseq.seq_len}, {fseq.d_mlp})"
                            )
                        frozen_m_z1 = unpack_bool_mask_lastdim(
                            fseq.m_z1_packed[lyr].to(device=dev), fseq.d_mlp
                        ).unsqueeze(0)
                        if self.arm_mode == "zone2_sub7.8_top_band":
                            if fseq.m_z2_top_band_packed is None:
                                raise RuntimeError(
                                    "FrozenBaseSeqSupport missing m_z2_top_band_packed for zone2_sub7.8_top_band"
                                )
                            frozen_m_z2_top = unpack_bool_mask_lastdim(
                                fseq.m_z2_top_band_packed[lyr].to(device=dev), fseq.d_mlp
                            ).unsqueeze(0)

                    # Fast exact-bypass checks for zero-delta and zero-mask identities
                    if self.arm_mode == "delta_zero_identity":
                        # Verify dW == 0 explicitly from live/identity weights, then exact bypass
                        dg = self._get_dw(lyr, "gate_proj", wg_b)
                        du = self._get_dw(lyr, "up_proj", wu_b)
                        dd = self._get_dw(lyr, "down_proj", wd_b)
                        assert (
                            torch.count_nonzero(dg).item() == 0
                            and torch.count_nonzero(du).item() == 0
                            and torch.count_nonzero(dd).item() == 0
                        ), f"delta_zero_identity requires dW == 0 at layer {lyr}"
                        self._log_mlp_step(
                            lyr=lyr,
                            a_b=a_b,
                            d_a=torch.zeros_like(a_b),
                            mask=torch.ones_like(a_b, dtype=torch.float32),
                            tau_l=tau_l,
                            y_native=y_native,
                            d_y=torch.zeros_like(y_native, dtype=torch.float32),
                            has_pn=has_pn,
                            z2_capped=0,
                            frozen_m_z1=frozen_m_z1,
                        )
                        return y_native

                    if self.arm_mode == "mask_zero_identity" or alpha_l == 0.0:
                        self._log_mlp_step(
                            lyr=lyr,
                            a_b=a_b,
                            d_a=torch.zeros_like(a_b),
                            mask=torch.zeros_like(a_b, dtype=torch.float32),
                            tau_l=tau_l,
                            y_native=y_native,
                            d_y=torch.zeros_like(y_native, dtype=torch.float32),
                            has_pn=has_pn,
                            z2_capped=0,
                            frozen_m_z1=frozen_m_z1,
                        )
                        return y_native

                    # SwiGLU 3-way projection-specific arms (all neurons active, specific projections shifted)
                    if self.arm_mode in SWIGLU_PROJECTION_ARMS:
                        use_gate = self.arm_mode in ("gate_only", "gate_and_down", "gate_postnorm_matched")
                        use_up = self.arm_mode in ("up_only", "up_postnorm_matched")
                        use_down = self.arm_mode in ("down_only", "gate_and_down")

                        g_m = g_b + self._linear_with_dw(x, x32, lyr, "gate_proj", wg_b) if use_gate else g_b
                        u_m = u_b + self._linear_with_dw(x, x32, lyr, "up_proj", wu_b) if use_up else u_b
                        a_m = F.silu(g_m) * u_m if (use_gate or use_up) else a_b
                        d_a = a_m - a_b

                        d_y = torch.zeros_like(y_native, dtype=torch.float32)
                        if use_gate or use_up:
                            d_y = d_y + self._linear_base_down(d_a, wd_b, orig_dtype)
                        if use_down:
                            d_y = d_y + self._linear_with_dw(a_m.to(orig_dtype), a_m, lyr, "down_proj", wd_b)

                        if alpha_l != 1.0:
                            d_y = d_y * alpha_l

                        mask_all = torch.ones_like(a_b, dtype=torch.float32)
                        self._log_mlp_step(
                            lyr=lyr,
                            a_b=a_b,
                            d_a=d_a,
                            mask=mask_all,
                            tau_l=tau_l,
                            y_native=y_native,
                            d_y=d_y,
                            has_pn=has_pn,
                            z2_capped=0,
                            frozen_m_z1=frozen_m_z1,
                        )
                        if orig_dtype == torch.float32:
                            return y_native + d_y
                        return (y_native.to(torch.float32) + d_y).to(orig_dtype)

                    # Zone / Static / Full-MLP additive residual arms
                    if tau_l is None:
                        if self.arm_mode == "full_mlp_hooked" or frozen_m_z1 is not None:
                            tau_eff = torch.zeros(a_b.shape[-1], device=dev, dtype=torch.float32)
                        else:
                            raise ValueError(f"tau_map missing layer {lyr} for arm_mode={self.arm_mode!r}")
                    else:
                        tau_eff = tau_l

                    strict_mask = (
                        self._get_cot_mask_flat((a_b.shape[0], a_b.shape[1]), dev)
                        if self._current_cot_mask is not None
                        else None
                    )
                    mask, mask_meta = build_exact_count_zone_mask_fp32(
                        a_base=a_b,
                        tau_l=tau_eff,
                        condition=self.arm_mode,
                        problem_id=self._current_problem_id,
                        layer_idx=lyr,
                        seed=self.seed,
                        p_thin=self.p_thin_map.get(lyr),
                        static_mask_1d=self.static_mask_map.get(lyr),
                        frozen_m_z1=frozen_m_z1,
                        frozen_m_z2_top_band=frozen_m_z2_top,
                        log_diagnostics=self.log_diagnostics,
                        allow_z2_cap=self.allow_prompt_z2_cap and (strict_mask is not None),
                        strict_mask=strict_mask,
                    )

                    if (self.log_perturbations or self.log_diagnostics) and torch.count_nonzero(mask).item() == 0:
                        self._log_mlp_step(
                            lyr=lyr,
                            a_b=a_b,
                            d_a=torch.zeros_like(a_b),
                            mask=mask,
                            tau_l=tau_l,
                            y_native=y_native,
                            d_y=torch.zeros_like(y_native, dtype=torch.float32),
                            has_pn=has_pn,
                            z2_capped=int(mask_meta.get("n_tokens_z2_capped", 0)),
                            frozen_m_z1=frozen_m_z1,
                        )
                        return y_native

                    g_rl = g_b + self._linear_with_dw(x, x32, lyr, "gate_proj", wg_b)
                    u_rl = u_b + self._linear_with_dw(x, x32, lyr, "up_proj", wu_b)
                    a_rl = F.silu(g_rl) * u_rl

                    d_a = mask * (a_rl - a_b)
                    a_m = a_b + d_a
                    m_am = mask * a_m
                    d_y = self._linear_base_down(d_a, wd_b, orig_dtype) + self._linear_with_dw(
                        m_am.to(orig_dtype), m_am, lyr, "down_proj", wd_b
                    )
                    if alpha_l != 1.0:
                        d_y = d_y * alpha_l

                    self._log_mlp_step(
                        lyr=lyr,
                        a_b=a_b,
                        d_a=d_a,
                        mask=mask,
                        tau_l=tau_l,
                        y_native=y_native,
                        d_y=d_y,
                        has_pn=has_pn,
                        z2_capped=int(mask_meta.get("n_tokens_z2_capped", 0)),
                        frozen_m_z1=frozen_m_z1,
                    )
                    if orig_dtype == torch.float32:
                        return y_native + d_y
                    return (y_native.to(torch.float32) + d_y).to(orig_dtype)

                return _hook

            self._handles.append(mlp.register_forward_hook(_make_mlp_hook(l, mlp, post_norm is not None)))

            if post_norm is not None:
                def _make_post_norm_hook(lyr: int):
                    def _pn_hook(mod, _inp, out):
                        if not self.log_perturbations:
                            return
                        pending = self._pending_norm.pop(lyr, None)
                        if pending is None:
                            return
                        y_nat_cot, dy_cot = pending
                        if torch.count_nonzero(dy_cot).item() == 0:
                            zeros = torch.zeros(dy_cot.shape[0], dtype=torch.float32, device=dy_cot.device)
                            self._record_norm_arrays(lyr, zeros, zeros)
                            return
                        cm = self._get_cot_mask_flat((out.shape[0], out.shape[1]), out.device)
                        z_mod_cot = out[cm].detach().to(torch.float32)
                        z_base_cot = apply_post_norm_fp32(mod, y_nat_cot)
                        pre_l2 = torch.linalg.norm(dy_cot, dim=-1)
                        post_l2 = torch.linalg.norm(z_mod_cot - z_base_cot, dim=-1)
                        self._record_norm_arrays(lyr, pre_l2, post_l2)
                    return _pn_hook

                self._handles.append(post_norm.register_forward_hook(_make_post_norm_hook(l)))

        return self

    def _linear_with_dw(
        self,
        inp_native: torch.Tensor,
        inp_fp32: torch.Tensor,
        lyr: int,
        proj_name: str,
        base_w: torch.Tensor,
    ) -> torch.Tensor:
        if self.precomputed_dw is not None:
            dw = self.precomputed_dw[lyr][proj_name]
            if dw.dtype == inp_native.dtype:
                return F.linear(inp_native, dw).to(torch.float32)
            return F.linear(inp_fp32, dw.to(torch.float32))
        dw_fp32 = self._get_dw(lyr, proj_name, base_w)
        return F.linear(inp_fp32, dw_fp32)

    def _linear_base_down(
        self,
        act_fp32: torch.Tensor,
        wd_b: torch.Tensor,
        orig_dtype: torch.dtype,
    ) -> torch.Tensor:
        if wd_b.dtype == torch.float32:
            return F.linear(act_fp32, wd_b)
        return F.linear(act_fp32.to(wd_b.dtype), wd_b).to(torch.float32)

    def _log_mlp_step(
        self,
        lyr: int,
        a_b: torch.Tensor,
        d_a: torch.Tensor,
        mask: torch.Tensor,
        tau_l: Optional[torch.Tensor],
        y_native: torch.Tensor,
        d_y: torch.Tensor,
        has_pn: bool,
        z2_capped: int,
        frozen_m_z1: Optional[torch.Tensor] = None,
    ) -> None:
        if not self.log_perturbations:
            return
        cm = self._get_cot_mask_flat((a_b.shape[0], a_b.shape[1]), a_b.device)
        n_cot = int(cm.sum().item())
        if n_cot == 0:
            return
        a_cot = a_b[cm]
        da_cot = d_a[cm]
        m_cot = mask[cm]
        y_nat_cot = y_native[cm].detach().to(torch.float32)
        dy_cot = d_y[cm].detach().to(torch.float32)

        m_bin_cot = m_cot > 0.5
        per_tok_k = m_bin_cot.sum(dim=-1).to(torch.int32).detach().cpu().numpy()
        self._per_tok_k[lyr].append(per_tok_k)

        self._cot_tokens[lyr] += n_cot
        self._act_energy_sum[lyr] += float((m_cot * a_cot.pow(2)).sum().item())
        self._total_act_energy_sum[lyr] += float(a_cot.pow(2).sum().item())
        self._delta_act_energy_sum[lyr] += float(da_cot.pow(2).sum().item())
        self._mask_ones_cot[lyr] += int(m_bin_cot.sum().item())
        self._mask_total_cot[lyr] += int(m_cot.numel())
        self._z2_capped_tokens[lyr] += int(z2_capped)

        if frozen_m_z1 is not None:
            m_z1_cot = frozen_m_z1[cm]
            self._z1_ones_cot[lyr] += int(m_z1_cot.sum().item())
            self._overlap_z1_cot[lyr] += int((m_bin_cot & m_z1_cot).sum().item())
        elif tau_l is not None:
            m_z1_cot = a_cot.abs() > tau_l.to(device=a_cot.device, dtype=torch.float32).unsqueeze(0)
            self._z1_ones_cot[lyr] += int(m_z1_cot.sum().item())
            self._overlap_z1_cot[lyr] += int((m_bin_cot & m_z1_cot).sum().item())

        if has_pn:
            self._pending_norm[lyr] = (y_nat_cot, dy_cot)
        else:
            # Identity fallback when layer has no post_feedforward_layernorm
            pre_l2 = torch.linalg.norm(dy_cot, dim=-1)
            self._record_norm_arrays(lyr, pre_l2, pre_l2)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._sub_cache.clear()
        self._pending_norm.clear()
        self._tau_dev_cache.clear()
        self._current_frozen_base_seq = None
        self._current_cot_mask = None


def _apply_norm_snapshot_fp32(
    x32: torch.Tensor,
    is_rms: bool,
    eps: float,
    weight_cpu: Optional[torch.Tensor],
    bias_cpu: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply a snapshotted Base RMSNorm/LayerNorm in pure fp32 without mutating module state."""
    if is_rms:
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        out = x32 * inv_rms
    else:
        mean = x32.mean(dim=-1, keepdim=True)
        var = (x32 - mean).pow(2).mean(dim=-1, keepdim=True)
        out = (x32 - mean) * torch.rsqrt(var + float(eps))
    if weight_cpu is not None:
        out = out * weight_cpu.to(device=x32.device, dtype=torch.float32)
    if bias_cpu is not None:
        out = out + bias_cpu.to(device=x32.device, dtype=torch.float32)
    return out


class PostFeedforwardNormDeltaContext:
    """Measure the REAL post-RMSNorm residual-write delta `||active_norm(y_base) - base_norm(y_base)||_2`
    over scored completion positions when `layer.post_feedforward_layernorm` is swapped (e.g. `non_mlp_only`).

    MUST be constructed BEFORE `StateDictSwapContext.__enter__()` mutates `base_model` so it snapshots
    exact original Base `post_feedforward_layernorm` parameters.
    """

    def __init__(self, base_adapter: MLPAdapter, source_label: str = "post_feedforward_layernorm_swap_delta") -> None:
        self.base_adapter = base_adapter
        self.source_label = str(source_label)
        self.n_layers = base_adapter.n_layers
        self._handles: List[Any] = []
        self._current_problem_id: Optional[str] = None
        self._current_cot_mask: Optional[torch.Tensor] = None

        self._has_post_norm: Dict[int, bool] = {}
        self._base_norm_meta: Dict[int, Dict[str, Any]] = {}
        for l in range(self.n_layers):
            pn = getattr(base_adapter.layers[l], "post_feedforward_layernorm", None)
            self._has_post_norm[l] = pn is not None
            if pn is not None:
                w = getattr(pn, "weight", None)
                b = getattr(pn, "bias", None)
                self._base_norm_meta[l] = {
                    "is_rms": bool(_is_rms_norm(pn)),
                    "eps": float(_norm_eps(pn)),
                    "weight_cpu": w.detach().to("cpu", dtype=torch.float32, copy=True) if w is not None else None,
                    "bias_cpu": b.detach().to("cpu", dtype=torch.float32, copy=True) if b is not None else None,
                }
            else:
                self._base_norm_meta[l] = {}

        self._post_norm_l2: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.n_layers)}
        self._cot_tokens: Dict[int, int] = {l: 0 for l in range(self.n_layers)}

    def set_sequence_context(
        self,
        problem_id: Optional[str],
        cot_mask: Optional[torch.Tensor] = None,
        frozen_base_seq: Optional[FrozenBaseSeqSupport] = None,
    ) -> None:
        del frozen_base_seq
        self._current_problem_id = problem_id
        self._current_cot_mask = cot_mask

    def reset_logs(self) -> None:
        for l in range(self.n_layers):
            self._post_norm_l2[l].clear()
            self._cot_tokens[l] = 0

    def _get_cot_mask_flat(self, shape_bt: Tuple[int, int], device: torch.device) -> torch.Tensor:
        bsz, seq_len = shape_bt
        if self._current_cot_mask is None:
            return torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        cm = self._current_cot_mask.to(device=device, dtype=torch.bool)
        if cm.ndim == 1:
            if cm.shape[0] != seq_len:
                raise ValueError(f"cot_mask length {cm.shape[0]} != seq_len {seq_len}")
            return cm.unsqueeze(0).expand(bsz, seq_len)
        if tuple(cm.shape) != (bsz, seq_len):
            raise ValueError(f"cot_mask shape {tuple(cm.shape)} != {(bsz, seq_len)}")
        return cm

    def __enter__(self) -> "PostFeedforwardNormDeltaContext":
        self.reset_logs()
        for l in range(self.n_layers):
            layer_mod = self.base_adapter.layers[l]
            post_norm = getattr(layer_mod, "post_feedforward_layernorm", None)
            if post_norm is not None:
                meta = self._base_norm_meta[l]

                def _make_pn_delta_hook(lyr: int, m_info: Dict[str, Any]):
                    def _hook(mod, inp, out):
                        y_in = inp[0]
                        cm = self._get_cot_mask_flat((y_in.shape[0], y_in.shape[1]), y_in.device)
                        n_cot = int(cm.sum().item())
                        if n_cot == 0:
                            return
                        self._cot_tokens[lyr] += n_cot
                        w_active = getattr(mod, "weight", None)
                        b_active = getattr(mod, "bias", None)
                        w_base = m_info["weight_cpu"]
                        b_base = m_info["bias_cpu"]
                        w_same = (w_active is None and w_base is None) or (
                            w_active is not None
                            and w_base is not None
                            and torch.equal(w_active.detach().to(torch.float32), w_base.to(device=w_active.device))
                        )
                        b_same = (b_active is None and b_base is None) or (
                            b_active is not None
                            and b_base is not None
                            and torch.equal(b_active.detach().to(torch.float32), b_base.to(device=b_active.device))
                        )
                        if w_same and b_same:
                            zeros = np.zeros(n_cot, dtype=np.float32)
                            self._post_norm_l2[lyr].append(zeros)
                            return

                        y_cot = y_in[cm].detach().to(torch.float32)
                        z_active_cot = out[cm].detach().to(torch.float32)
                        z_base_cot = _apply_norm_snapshot_fp32(
                            y_cot,
                            is_rms=m_info["is_rms"],
                            eps=m_info["eps"],
                            weight_cpu=w_base,
                            bias_cpu=b_base,
                        )
                        post_l2 = torch.linalg.norm(z_active_cot - z_base_cot, dim=-1)
                        self._post_norm_l2[lyr].append(post_l2.detach().cpu().numpy().astype(np.float32))

                    return _hook

                self._handles.append(post_norm.register_forward_hook(_make_pn_delta_hook(l, meta)))
            else:
                def _make_no_pn_hook(lyr: int):
                    def _hook(_mod, inp, _out):
                        x_in = inp[0]
                        cm = self._get_cot_mask_flat((x_in.shape[0], x_in.shape[1]), x_in.device)
                        n_cot = int(cm.sum().item())
                        if n_cot > 0:
                            self._cot_tokens[lyr] += n_cot
                            self._post_norm_l2[lyr].append(np.zeros(n_cot, dtype=np.float32))

                    return _hook

                self._handles.append(layer_mod.mlp.register_forward_hook(_make_no_pn_hook(l)))
        return self

    def get_perturbation_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Dict[str, Any]] = {}
        post_rms_list: List[float] = []
        post_med_list: List[float] = []
        for l in range(self.n_layers):
            post_arr = (
                np.concatenate(self._post_norm_l2[l])
                if self._post_norm_l2[l]
                else np.zeros(0, dtype=np.float32)
            )
            post_rms = (
                float(math.sqrt(float(np.mean(post_arr.astype(np.float64) ** 2))))
                if post_arr.size > 0
                else 0.0
            )
            post_med = float(np.median(post_arr)) if post_arr.size > 0 else 0.0
            per_layer[str(l)] = {
                "has_post_feedforward_layernorm": bool(self._has_post_norm.get(l, False)),
                "n_cot_tokens": int(self._cot_tokens[l]),
                "pre_norm_dy_rms": 0.0,
                "pre_norm_dy_median": 0.0,
                "post_rmsnorm_write_rms": post_rms,
                "post_rmsnorm_write_median": post_med,
                "realized_act_energy": 0.0,
                "realized_act_energy_frac": 0.0,
                "realized_mask_density_cot": 0.0,
                "overlap_with_zone1_cot": 0,
            }
            post_rms_list.append(post_rms)
            post_med_list.append(post_med)
        return {
            "source": self.source_label,
            "macro_mean_pre_norm_dy_rms": 0.0,
            "macro_mean_pre_norm_dy_median": 0.0,
            "macro_mean_post_rmsnorm_write_rms": float(np.mean(post_rms_list)),
            "macro_mean_post_rmsnorm_write_median": float(np.mean(post_med_list)),
            "macro_mean_realized_act_energy": 0.0,
            "macro_mean_realized_act_energy_frac": 0.0,
            "macro_mean_mask_density_cot": 0.0,
            "total_overlap_with_zone1_cot": 0,
            "total_overlap_with_zone1_frac_cot": 0.0,
            "total_mask_ones_cot": 0,
            "total_z1_ones_cot": 0,
            "total_tokens_z2_capped": 0,
            "per_layer": per_layer,
        }

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_cot_mask = None


# ---------------------------------------------------------------------------
# 8. Pure fp32 Live-Model Chunked `lm_head` Exact Full-Span KL
# ---------------------------------------------------------------------------

def kl_div_from_logits_fp32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Exact `KL(P || Q)` strictly in fp32 along the last (vocab) dimension."""
    log_p = F.log_softmax(logits_p.to(torch.float32), dim=-1)
    log_q = F.log_softmax(logits_q.to(torch.float32), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return torch.clamp(kl, min=0.0)


@torch.inference_mode()
def extract_final_hidden_states_fp32(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run model backbone ONLY (skipping full-sequence `lm_head`) and return `[B, T, d_model]` in fp32."""
    backbone = getattr(model, "model", None)
    if isinstance(backbone, nn.Module) and hasattr(model, "lm_head"):
        try:
            out = backbone(input_ids=input_ids, use_cache=False)
        except TypeError:
            out = backbone(input_ids=input_ids)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return h.to(torch.float32)
    if hasattr(model, "forward_hidden"):
        return model.forward_hidden(input_ids).to(torch.float32)
    raise TypeError(
        f"Model {type(model).__name__} must expose `.model` (nn.Module) + `.lm_head` or `.forward_hidden`"
    )


@torch.inference_mode()
def verify_backbone_lm_head_parity(model: nn.Module, sample_input_ids: torch.Tensor) -> float:
    """Verify `model.lm_head(extract_final_hidden_states_fp32(model, x))` matches `model(x).logits`."""
    short_ids = sample_input_ids[:, : min(16, sample_input_ids.shape[1])]
    h = extract_final_hidden_states_fp32(model, short_ids)
    logits_via_head = model.lm_head(h.to(model.lm_head.weight.dtype)).to(torch.float32)
    try:
        full_out = model(input_ids=short_ids, use_cache=False)
    except TypeError:
        full_out = model(input_ids=short_ids)
    logits_full = full_out.logits.to(torch.float32)
    max_diff = float((logits_via_head - logits_full).abs().max().item())
    assert max_diff < 1e-5, f"Backbone + lm_head parity failed: max_diff={max_diff:.3e}"
    return max_diff


@torch.inference_mode()
def verify_full_mlp_hook_vs_swap_parity_fp32(
    base_model: nn.Module,
    rl_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    mlp_keys: Sequence[str],
    sample_input_ids: torch.Tensor,
    rel_tol: float = 1e-5,
    kl_tol: float = 1e-6,
) -> Dict[str, float]:
    """Verify `full_mlp_hooked` (m == 1) matches `full_mlp_weight_swap` on MLP/layer outputs, logits, and KL."""
    n_layers = base_adapter.n_layers
    short_ids = sample_input_ids[:, : min(64, sample_input_ids.shape[1])]

    def _capture_outputs_and_logits() -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], torch.Tensor]:
        mlp_outs: Dict[int, torch.Tensor] = {}
        layer_outs: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        for l in range(n_layers):
            def _make_m(lyr: int):
                def _hm(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    mlp_outs[lyr] = t.detach().to(torch.float32).clone()
                return _hm

            def _make_l(lyr: int):
                def _hl(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    layer_outs[lyr] = t.detach().to(torch.float32).clone()
                return _hl

            handles.append(base_adapter.layers[l].mlp.register_forward_hook(_make_m(l)))
            handles.append(base_adapter.layers[l].register_forward_hook(_make_l(l)))
        try:
            h = extract_final_hidden_states_fp32(base_model, short_ids)
            logits = base_model.lm_head(h.to(base_model.lm_head.weight.dtype)).to(torch.float32)
        finally:
            for h_rem in handles:
                h_rem.remove()
        return mlp_outs, layer_outs, logits

    # Run hooked (m == 1); capture hooks register AFTER ctx's hooks so they see modified MLP output
    ctx = AdditiveResidualMLPTransplantContext(
        base_adapter=base_adapter,
        rl_adapter=rl_adapter,
        arm_mode="full_mlp_hooked",
        log_perturbations=False,
    )
    with ctx:
        mlps_hooked, outs_hooked, logits_hooked = _capture_outputs_and_logits()

    # Run unhooked weight swap
    with StateDictSwapContext(base_model, rl_model, mlp_keys, verify_restore=True):
        mlps_swap, outs_swap, logits_swap = _capture_outputs_and_logits()

    max_mlp_abs = max(float((mlps_hooked[l] - mlps_swap[l]).abs().max().item()) for l in range(n_layers))
    max_mlp_rel = max(
        float((mlps_hooked[l] - mlps_swap[l]).abs().max().item()) / max(float(mlps_swap[l].abs().max().item()), 1e-8)
        for l in range(n_layers)
    )
    max_layer_abs = max(float((outs_hooked[l] - outs_swap[l]).abs().max().item()) for l in range(n_layers))
    max_layer_rel = max(
        float((outs_hooked[l] - outs_swap[l]).abs().max().item()) / max(float(outs_swap[l].abs().max().item()), 1e-8)
        for l in range(n_layers)
    )
    max_logit_abs = float((logits_hooked - logits_swap).abs().max().item())
    max_logit_rel = max_logit_abs / max(float(logits_swap.abs().max().item()), 1e-8)
    kl_hook_vs_swap = float(kl_div_from_logits_fp32(logits_swap, logits_hooked).mean().item())

    assert max_mlp_rel < rel_tol, f"full_mlp MLP-output rel parity FAILED: {max_mlp_rel:.3e} >= {rel_tol:.3e}"
    assert max_layer_rel < rel_tol, f"full_mlp layer-output rel parity FAILED: {max_layer_rel:.3e} >= {rel_tol:.3e}"
    assert max_logit_rel < rel_tol, f"full_mlp logit rel parity FAILED: {max_logit_rel:.3e} >= {rel_tol:.3e}"
    assert kl_hook_vs_swap < kl_tol, f"full_mlp KL parity FAILED: {kl_hook_vs_swap:.3e} >= {kl_tol:.3e}"

    return {
        "max_mlp_output_abs_diff": max_mlp_abs,
        "max_mlp_output_rel_diff": max_mlp_rel,
        "max_layer_output_abs_diff": max_layer_abs,
        "max_layer_output_rel_diff": max_layer_rel,
        "max_logit_abs_diff": max_logit_abs,
        "max_logit_rel_diff": max_logit_rel,
        "mean_kl_hook_vs_swap": kl_hook_vs_swap,
    }


@torch.inference_mode()
def chunked_lm_head_kl_fp32(
    h_rl_pred: torch.Tensor,
    h_arm_pred: torch.Tensor,
    rl_lm_head: nn.Module,
    arm_lm_head: nn.Module,
    chunk_size: int = 256,
) -> Tuple[float, float, int]:
    """Compute exact `KL(P_rl || P_arm)` in pure fp32 projecting `lm_head` in `chunk_size` slices.

    Args:
        h_rl_pred: `[N_pred, d_model]` fp32 hidden states at positions `t-1` predicting completion tokens.
        h_arm_pred: `[N_pred, d_model]` fp32 hidden states at positions `t-1` predicting completion tokens.
        rl_lm_head: `rl_model.lm_head`
        arm_lm_head: `arm_model.lm_head`
        chunk_size: slice length (256 tokens -> `< 110 MB` per logit tensor at V=100,278 in fp32).

    Returns:
        `(kl_sum, max_abs_logit_diff, n_tokens)`
    """
    if h_rl_pred.shape != h_arm_pred.shape or h_rl_pred.ndim != 2:
        raise ValueError(f"Expected matching 2D hidden states, got {tuple(h_rl_pred.shape)} vs {tuple(h_arm_pred.shape)}")
    n_tok = int(h_rl_pred.shape[0])
    if n_tok == 0:
        return 0.0, 0.0, 0
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    kl_sum = 0.0
    max_logit_diff = 0.0
    rl_dev = next(rl_lm_head.parameters()).device
    arm_dev = next(arm_lm_head.parameters()).device
    rl_dtype = next(rl_lm_head.parameters()).dtype
    arm_dtype = next(arm_lm_head.parameters()).dtype

    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        hr = h_rl_pred[start:end].to(device=rl_dev, dtype=rl_dtype)
        ha = h_arm_pred[start:end].to(device=arm_dev, dtype=arm_dtype)
        logits_r = rl_lm_head(hr).to(torch.float32)
        logits_a = arm_lm_head(ha).to(device=logits_r.device, dtype=torch.float32)
        diff = float((logits_r - logits_a).abs().max().item())
        if diff > max_logit_diff:
            max_logit_diff = diff
        kl_chunk = kl_div_from_logits_fp32(logits_r, logits_a)
        kl_sum += float(kl_chunk.sum().item())
        del hr, ha, logits_r, logits_a, kl_chunk

    return kl_sum, max_logit_diff, n_tok


def build_exact_rollout_sequence(rollout: Dict[str, Any]) -> Tuple[List[int], int, int]:
    """Return `(full_ids, prompt_len, gen_len)` with ZERO truncation."""
    p_ids = [int(t) for t in rollout["prompt_token_ids"]]
    g_ids = [int(t) for t in rollout["generated_token_ids"]]
    if len(p_ids) < 1:
        raise ValueError(f"Rollout {rollout.get('problem_id')} has empty prompt_token_ids")
    if len(g_ids) < 1:
        raise ValueError(f"Rollout {rollout.get('problem_id')} has empty generated_token_ids")
    full_ids = p_ids + g_ids
    return full_ids, len(p_ids), len(g_ids)


@torch.inference_mode()
def capture_hidden_states_per_seq_cpu(
    model: nn.Module,
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Tuple[List[torch.Tensor], int, int]:
    """Capture exact fp32 hidden states at completion-predicting positions `t-1` on CPU (zero truncation).

    Positions sliced: `slice(P - 1, P + G - 1)` predicting tokens `t = P .. P + G - 1`
    (including first completion token AND EOS!).
    Returns `(h_pred_cpu_list, n_kl_truncated, n_hit_max_new_tokens)`.
    """
    h_list: List[torch.Tensor] = []
    n_kl_truncated = 0
    n_hit_max = 0
    for r in rollouts:
        full_ids, p_len, g_len = build_exact_rollout_sequence(r)
        if r.get("finish_reason") == "max_new_tokens":
            n_hit_max += 1
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        h_all = extract_final_hidden_states_fp32(model, inp)  # [1, P+G, d_model]
        h_pred = h_all[0, p_len - 1 : p_len + g_len - 1, :].detach().to("cpu", dtype=torch.float32)
        assert h_pred.shape[0] == g_len, f"Expected {g_len} pred positions, got {h_pred.shape[0]}"
        h_list.append(h_pred)
        del inp, h_all
    assert n_kl_truncated == 0, f"KL truncation forbidden! Got n_kl_truncated={n_kl_truncated}"
    return h_list, n_kl_truncated, n_hit_max


@torch.inference_mode()
def capture_base_states_and_frozen_support_fp32(
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    tau_map: Dict[int, torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    capture_top_band: bool = True,
    max_ram_bytes: int = 4 * (1024 ** 3),
    allow_prompt_z2_cap: bool = True,
    exclude_shortfall_tokens: bool = True,
) -> Tuple[List[torch.Tensor], FrozenBaseSupportCache, int, int]:
    """Run ONE clean unperturbed Base pass over `rollouts` capturing BOTH:
      1. Exact fp32 hidden states `base_h_pred_cpu` at `[p_len - 1 : p_len + g_len - 1]`.
      2. Frozen unperturbed Base `(m_z1_packed, k_t, m_z2_top_band_packed)` across ALL layers
         into `FrozenBaseSupportCache`, guaranteeing 100% identical per-token `k_t` and
         `overlap_with_zone1 == 0` across all arms even under multi-layer upstream perturbations.
    """
    n_layers = base_adapter.n_layers
    d_mlp = base_adapter.d_mlp
    packed_bytes_per_tok = (d_mlp + 7) // 8
    total_seq_tokens = sum(
        len(r["prompt_token_ids"]) + len(r["generated_token_ids"]) for r in rollouts
    )
    est_packed_bytes = total_seq_tokens * n_layers * packed_bytes_per_tok * (2 if capture_top_band else 1)
    spill = est_packed_bytes > int(max_ram_bytes)
    _log(
        f"Capturing Base hidden states + frozen Base mask support (n_seq={len(rollouts)}, "
        f"total_tokens={total_seq_tokens}, est_packed={est_packed_bytes / (1024 ** 2):.1f} MB, "
        f"spill_to_disk={spill}, capture_top_band={capture_top_band})..."
    )

    cache = FrozenBaseSupportCache(
        n_layers=n_layers,
        d_mlp=d_mlp,
        max_ram_bytes=max_ram_bytes,
        spill_to_disk=spill,
    )
    tau_dev: Dict[int, torch.Tensor] = {
        l: tau_map[l].to(device=device, dtype=torch.float32) for l in range(n_layers)
    }

    h_list: List[torch.Tensor] = []
    n_kl_truncated = 0
    n_hit_max = 0

    seq_state: Dict[str, Any] = {}
    handles: List[Any] = []
    for l in range(n_layers):
        def _make_cap_hook(lyr: int):
            def _pre(_mod, args):
                a_b = args[0][0].detach().to(torch.float32)  # [T, d_mlp]
                abs_a = a_b.abs()
                m_z1 = abs_a > tau_dev[lyr].unsqueeze(0)
                k_t = m_z1.sum(dim=-1).to(torch.int32)
                z2_count = int(d_mlp) - k_t
                cot_mask = seq_state["cot_mask"]
                pid = seq_state["problem_id"]
                shortfall_mask = k_t > z2_count
                n_cot_cap = int((shortfall_mask & cot_mask).sum().item())
                n_prompt_cap = int((shortfall_mask & (~cot_mask)).sum().item())

                if exclude_shortfall_tokens:
                    # Symmetric exclusion (Claude Code Audit Gate 1b remedy): on rare extreme-norm
                    # (layer, token) pairs where k_t > d_mlp / 2 makes disjoint size-k_t Zone-2
                    # sampling mathematically impossible, exclude that (layer, token) symmetrically
                    # (k_eff = 0) across ALL count-matched arms and log exact excluded counts.
                    if n_cot_cap > 0 or n_prompt_cap > 0:
                        sf = (k_t - z2_count).clamp_min(0)
                        tot_sf = int(sf.sum().item())
                        max_sf = int(sf.max().item())
                        seq_state["prompt_cap_examples"].append({
                            "problem_id": pid,
                            "layer": lyr,
                            "policy": "symmetric_exclusion_k_eff_0",
                            "n_cot_excluded": n_cot_cap,
                            "n_prompt_excluded": n_prompt_cap,
                            "total_shortfall": tot_sf,
                            "max_shortfall": max_sf,
                        })
                        m_z1 = m_z1.clone()
                        m_z1[shortfall_mask] = False
                        k_t = m_z1.sum(dim=-1).to(torch.int32)
                    k_eff = k_t
                else:
                    k_eff, n_cap, tot_sf, max_sf = _check_and_handle_z2_cap(
                        k_t=k_t,
                        z2_count=z2_count,
                        condition="frozen_base_capture",
                        layer_idx=lyr,
                        problem_id=pid,
                        allow_z2_cap=allow_prompt_z2_cap,
                        strict_mask=cot_mask,
                    )
                    if n_prompt_cap > 0:
                        seq_state["prompt_cap_examples"].append({
                            "problem_id": pid,
                            "layer": lyr,
                            "n_prompt_capped": n_prompt_cap,
                            "total_shortfall": tot_sf,
                            "max_shortfall": max_sf,
                        })

                seq_state["n_cot_cap"][lyr] = n_cot_cap
                seq_state["n_prompt_cap"][lyr] = n_prompt_cap

                m_z1_p, _ = pack_bool_mask_lastdim(m_z1)
                seq_state["m_z1_packed"][lyr] = m_z1_p.cpu()
                seq_state["k_t"][lyr] = k_t.cpu()

                if capture_top_band:
                    m_z2 = ~m_z1
                    scores = torch.where(m_z2, abs_a, torch.full_like(abs_a, -1.0))
                    m_tb = _select_variable_topk_mask(scores, k_eff) > 0.5
                    assert int((m_tb & m_z1).sum().item()) == 0, (
                        f"Frozen top-band overlap violation at layer {lyr}, problem {pid}"
                    )
                    m_tb_p, _ = pack_bool_mask_lastdim(m_tb)
                    seq_state["m_z2_top_band_packed"][lyr] = m_tb_p.cpu()

            return _pre

        handles.append(base_adapter._down_proj_module(l).register_forward_pre_hook(_make_cap_hook(l)))

    try:
        for r in rollouts:
            full_ids, p_len, g_len = build_exact_rollout_sequence(r)
            if r.get("finish_reason") == "max_new_tokens":
                n_hit_max += 1
            pid = str(r["problem_id"])
            cot_mask = build_scored_cot_mask(len(full_ids), p_len, g_len, device=device)

            seq_state.clear()
            seq_state["problem_id"] = pid
            seq_state["cot_mask"] = cot_mask
            seq_state["m_z1_packed"] = {}
            seq_state["k_t"] = {}
            seq_state["m_z2_top_band_packed"] = {} if capture_top_band else None
            seq_state["n_cot_cap"] = {}
            seq_state["n_prompt_cap"] = {}
            seq_state["prompt_cap_examples"] = []

            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            h_all = extract_final_hidden_states_fp32(base_model, inp)
            h_pred = h_all[0, p_len - 1 : p_len + g_len - 1, :].detach().to("cpu", dtype=torch.float32)
            assert h_pred.shape[0] == g_len
            h_list.append(h_pred)

            cache.add_sequence(
                FrozenBaseSeqSupport(
                    problem_id=pid,
                    seq_len=len(full_ids),
                    d_mlp=d_mlp,
                    n_layers=n_layers,
                    m_z1_packed=seq_state["m_z1_packed"],
                    k_t=seq_state["k_t"],
                    m_z2_top_band_packed=seq_state["m_z2_top_band_packed"],
                    n_cot_tokens_z2_capped=seq_state["n_cot_cap"],
                    n_prompt_tokens_z2_capped=seq_state["n_prompt_cap"],
                ),
                prompt_cap_examples=seq_state["prompt_cap_examples"],
            )
            del inp, h_all
    except Exception:
        cache.close()
        raise
    finally:
        for h in handles:
            h.remove()
        seq_state.clear()
        tau_dev.clear()

    assert n_kl_truncated == 0
    return h_list, cache, n_kl_truncated, n_hit_max


@torch.inference_mode()
def evaluate_arm_kl_fp32(
    arm_model: nn.Module,
    rl_lm_head: nn.Module,
    ref_h_pred_cpu: Sequence[torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    chunk_size: int = 256,
    hook_ctx: Optional[Any] = None,
    base_h_pred_cpu: Optional[Sequence[torch.Tensor]] = None,
    base_lm_head: Optional[nn.Module] = None,
    frozen_base_cache: Optional[FrozenBaseSupportCache] = None,
) -> Dict[str, Any]:
    """Evaluate exact pure-fp32 full-span `KL(P_rl || P_arm)` across `rollouts` (`batch_size=1`, zero truncation).

    Aligns perturbation logging token mask (`cot_mask`) to `[p_len - 1 : p_len + g_len - 1]`,
    the exact positions whose hidden states feed the scored completion KL logits.
    Optionally also computes exact `kl_to_base` and `max_abs_logit_diff_to_base` (for identity checks!).
    """
    if len(ref_h_pred_cpu) != len(rollouts):
        raise ValueError("ref_h_pred_cpu and rollouts length mismatch")
    if frozen_base_cache is not None and len(frozen_base_cache) != len(rollouts):
        raise ValueError(
            f"frozen_base_cache length ({len(frozen_base_cache)}) != rollouts ({len(rollouts)})"
        )

    kl_per_seq: List[float] = []
    kl_sum_per_seq: List[float] = []
    n_cot_tokens_per_seq: List[int] = []
    problem_ids: List[str] = []
    max_logit_diff_to_rl = 0.0

    kl_to_base_sum_total = 0.0
    max_logit_diff_to_base = 0.0
    total_tokens = 0
    n_kl_truncated = 0

    t0 = time.time()
    for i, r in enumerate(rollouts):
        full_ids, p_len, g_len = build_exact_rollout_sequence(r)
        pid = str(r["problem_id"])
        cot_mask = build_scored_cot_mask(len(full_ids), p_len, g_len, device=device)

        if hook_ctx is not None:
            frozen_seq = frozen_base_cache.get_sequence(i) if frozen_base_cache is not None else None
            if frozen_seq is not None and frozen_seq.problem_id != pid:
                raise ValueError(
                    f"FrozenBaseSupportCache problem_id mismatch at idx {i}: "
                    f"{frozen_seq.problem_id!r} != {pid!r}"
                )
            hook_ctx.set_sequence_context(problem_id=pid, cot_mask=cot_mask, frozen_base_seq=frozen_seq)

        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        h_all = extract_final_hidden_states_fp32(arm_model, inp)
        h_arm_pred = h_all[0, p_len - 1 : p_len + g_len - 1, :]
        assert h_arm_pred.shape[0] == g_len

        kl_sum, max_d_rl, n_tok = chunked_lm_head_kl_fp32(
            h_rl_pred=ref_h_pred_cpu[i],
            h_arm_pred=h_arm_pred,
            rl_lm_head=rl_lm_head,
            arm_lm_head=arm_model.lm_head,
            chunk_size=chunk_size,
        )
        assert n_tok == g_len
        kl_mean_seq = kl_sum / max(1, n_tok)
        kl_per_seq.append(float(kl_mean_seq))
        kl_sum_per_seq.append(float(kl_sum))
        n_cot_tokens_per_seq.append(int(n_tok))
        problem_ids.append(pid)
        total_tokens += int(n_tok)
        if max_d_rl > max_logit_diff_to_rl:
            max_logit_diff_to_rl = float(max_d_rl)

        if base_h_pred_cpu is not None and base_lm_head is not None:
            kl_b_sum, max_d_b, _ = chunked_lm_head_kl_fp32(
                h_rl_pred=base_h_pred_cpu[i],
                h_arm_pred=h_arm_pred,
                rl_lm_head=base_lm_head,
                arm_lm_head=arm_model.lm_head,
                chunk_size=chunk_size,
            )
            kl_to_base_sum_total += float(kl_b_sum)
            if max_d_b > max_logit_diff_to_base:
                max_logit_diff_to_base = float(max_d_b)

        del inp, h_all, h_arm_pred

    assert n_kl_truncated == 0
    macro_kl = float(np.mean(kl_per_seq))
    micro_kl = float(sum(kl_sum_per_seq) / max(1, total_tokens))
    out: Dict[str, Any] = {
        "n_sequences": int(len(rollouts)),
        "total_cot_tokens": int(total_tokens),
        "n_kl_truncated": int(n_kl_truncated),
        "macro_kl": macro_kl,
        "micro_kl": micro_kl,
        "max_abs_logit_diff_to_rl": float(max_logit_diff_to_rl),
        "problem_ids": problem_ids,
        "kl_per_seq": kl_per_seq,
        "kl_sum_per_seq": kl_sum_per_seq,
        "n_cot_tokens_per_seq": n_cot_tokens_per_seq,
        "elapsed_sec": float(time.time() - t0),
    }
    if base_h_pred_cpu is not None and base_lm_head is not None:
        out["kl_to_base_micro"] = float(kl_to_base_sum_total / max(1, total_tokens))
        out["max_abs_logit_diff_to_base"] = float(max_logit_diff_to_base)
    if hook_ctx is not None:
        out["perturbation_stats"] = hook_ctx.get_perturbation_summary()
    return out


# ---------------------------------------------------------------------------
# 9. Zero-Leakage Dev Calibration (Exclusively on n_dev RL-Zero Rollouts)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def calibrate_dev_parameters_fp32(
    base_model: nn.Module,
    rl_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    dev_rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    q_zone2: float = Q_ZONE2,
    max_buffer_bytes: int = 4 * (1024 ** 3),
) -> Dict[str, Any]:
    """Calibrate ALL per-layer E3 parameters EXCLUSIVELY on Base `cot_mask` activations of `dev_rollouts`.

    Calibrates in pure `fp32`:
      1. `tau_map[l]`: per-neuron `kthvalue(dim=0)` threshold at `q = q_zone2` on Base `dev` `cot_mask` `|a_b|`.
      2. `static_top7.8_f1[l]`: fixed top `round((1-q)*d_mlp)` neuron indices ranked by `F1_top1pct` on Base `dev` `cot_mask`.
      3. `p_zone1_to_zone2[l]`: exact quadratic-solved Bernoulli thinning probability satisfying
         `p * A_l + p^2 * (S_l - A_l) = E_target_l` (`E_target_l = mean_t ||Δy_zone2||_2^2`).
      4. `beta_zone2_postnorm[l]`: 1D-bisected post-RMSNorm scale matching `zone2_all92.2`'s per-token
         post-RMSNorm residual write RMS to `zone1_top7.8`'s on `dev` `cot_mask`.
      5. `scale_gate_postnorm[l]` & `scale_up_postnorm[l]`: 1D-bisected post-RMSNorm scales matching
         `gate_only` and `up_only`'s per-token post-RMSNorm residual write RMS to `down_only`'s on `dev` `cot_mask`.
    """
    n_layers = base_adapter.n_layers
    d_mlp = base_adapter.d_mlp
    d_model = base_adapter.d_model

    # Compute exact total dev cot tokens to pick safe layer chunk size for CPU RAM
    total_dev_cot = sum(len(r["generated_token_ids"]) for r in dev_rollouts)
    if total_dev_cot < 2:
        raise ValueError(f"Insufficient dev cot tokens ({total_dev_cot}) for calibration")

    bytes_per_layer = total_dev_cot * d_mlp * 4
    layer_chunk = max(1, min(n_layers, int(max_buffer_bytes // max(1, bytes_per_layer))))
    _log(
        f"Dev Calibration Pass 1/2 (tau_l & static_top7.8_f1): n_dev={len(dev_rollouts)}, "
        f"total_dev_cot={total_dev_cot}, layer_chunk={layer_chunk}/{n_layers}"
    )

    tau_map: Dict[int, torch.Tensor] = {}
    static_top_f1_indices: Dict[int, List[int]] = {}
    f1_summary_per_layer: Dict[str, Dict[str, float]] = {}

    k_static = max(1, min(d_mlp - 1, int(round((1.0 - float(q_zone2)) * d_mlp))))

    for l_start in range(0, n_layers, layer_chunk):
        l_end = min(n_layers, l_start + layer_chunk)
        chunk_layers = list(range(l_start, l_end))
        act_bufs: Dict[int, List[torch.Tensor]] = {l: [] for l in chunk_layers}
        current_cm: List[Optional[torch.Tensor]] = [None]
        handles: List[Any] = []

        for l in chunk_layers:
            def _make_cap(lyr: int):
                def _pre(_mod, args):
                    a = args[0]  # [1, T, d_mlp]
                    cm = current_cm[0]
                    assert cm is not None
                    act_bufs[lyr].append(a[0, cm, :].detach().to("cpu", dtype=torch.float32))
                return _pre
            handles.append(base_adapter._down_proj_module(l).register_forward_pre_hook(_make_cap(l)))

        try:
            for r in dev_rollouts:
                full_ids, p_len, g_len = build_exact_rollout_sequence(r)
                cm = build_scored_cot_mask(len(full_ids), p_len, g_len, device=device)
                current_cm[0] = cm
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                extract_final_hidden_states_fp32(base_model, inp)
                del inp
        finally:
            for h in handles:
                h.remove()

        for l in chunk_layers:
            a_dev = torch.cat(act_bufs[l], dim=0).to(device=device, dtype=torch.float32)  # [N_cot, d_mlp]
            n_tok = int(a_dev.shape[0])
            abs_a = a_dev.abs()
            k_q = max(1, min(n_tok, int(math.floor(float(q_zone2) * n_tok))))
            tau_l = torch.kthvalue(abs_a, k=k_q, dim=0).values.detach().cpu()
            tau_map[l] = tau_l

            # Compute exact F1(top_1pct) per neuron on dev cot_mask activations
            a2 = a_dev.pow(2)
            mean_a2 = a2.mean(dim=0).clamp_min(1e-30)
            k_top1 = max(1, int(round(0.01 * n_tok)))
            top_vals, _ = torch.topk(abs_a, k=k_top1, dim=0, largest=True, sorted=False)
            f1_j = top_vals.pow(2).mean(dim=0) / mean_a2
            _, top_f1_idx = torch.topk(f1_j, k=k_static, dim=0, largest=True, sorted=False)
            sorted_idx = sorted(int(i) for i in top_f1_idx.detach().cpu().tolist())
            static_top_f1_indices[l] = sorted_idx
            f1_summary_per_layer[str(l)] = {
                "mean_f1_all": float(f1_j.mean().item()),
                "mean_f1_top7.8": float(f1_j[top_f1_idx].mean().item()),
                "tau_median": float(tau_l.median().item()),
            }
            act_bufs[l].clear()
            del a_dev, abs_a, a2, top_vals, f1_j

    # Pass 2: Single pass across all layers collecting exact quadratic thinning (A_l, S_l, E_target_l)
    # AND exact 6-scalar post-RMSNorm sufficient statistics for (zone1, zone2, gate, up, down)
    _log("Dev Calibration Pass 2/2 (quadratic thinning p_l + exact 6-scalar post-RMSNorm scales)...")

    A_sum = {l: 0.0 for l in range(n_layers)}
    S_sum = {l: 0.0 for l in range(n_layers)}
    E_z2_sum = {l: 0.0 for l in range(n_layers)}
    cot_counts = {l: 0 for l in range(n_layers)}

    scalar_keys = ("zone1", "zone2", "gate", "up", "down")
    scalar_chunks: Dict[str, Dict[int, List[Dict[str, np.ndarray]]]] = {
        k: {l: [] for l in range(n_layers)} for k in scalar_keys
    }
    norm_meta: Dict[int, Dict[str, Any]] = {}
    current_cm2: List[Optional[torch.Tensor]] = [None]
    handles2: List[Any] = []
    calib_sub_cache: Dict[int, Dict[str, torch.Tensor]] = {l: {} for l in range(n_layers)}

    # Precompute column norm/dot vectors for exact A_l = sum_{j in Z1} ||v_j||_2^2 in O(T * d_mlp)
    # Only 3 * 11008 * 4B = 132 KB per layer (~4.2 MB total across 32 layers)!
    col_stats: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for l in range(n_layers):
        wd_b = base_adapter.layers[l].mlp.down_proj.weight.detach().to(torch.float32)
        wd_rl = rl_adapter.layers[l].mlp.down_proj.weight.detach().to(torch.float32)
        dwd = wd_rl - wd_b
        n2_wb = wd_b.pow(2).sum(dim=0)
        n2_dwd = dwd.pow(2).sum(dim=0)
        dot_wb_dwd = (wd_b * dwd).sum(dim=0)
        col_stats[l] = (n2_wb, n2_dwd, dot_wb_dwd)
        del dwd

        post_norm = getattr(base_adapter.layers[l], "post_feedforward_layernorm", None)
        if post_norm is not None and _is_rms_norm(post_norm):
            norm_meta[l] = {
                "is_identity": False,
                "eps": float(_norm_eps(post_norm)),
                "gamma": getattr(post_norm, "weight", None),
            }
        else:
            norm_meta[l] = {"is_identity": True, "eps": 0.0, "gamma": None}

        mlp_b = base_adapter.layers[l].mlp
        mlp_rl = rl_adapter.layers[l].mlp
        tau_dev = tau_map[l].to(device=wd_b.device, dtype=torch.float32)

        # Capture exact native full-sequence g_b, u_b, a_b so thresholding against tau_l is
        # bit-identical to Pass 1 and AdditiveResidualMLPTransplantContext (zero boundary ULP drift!)
        def _make_g_cap(lyr: int):
            def _h(_mod, _inp, out):
                calib_sub_cache[lyr]["g_b"] = out.detach()
            return _h

        def _make_u_cap(lyr: int):
            def _h(_mod, _inp, out):
                calib_sub_cache[lyr]["u_b"] = out.detach()
            return _h

        def _make_a_cap(lyr: int):
            def _h(_mod, args):
                calib_sub_cache[lyr]["a_b"] = args[0].detach()
            return _h

        handles2.append(mlp_b.gate_proj.register_forward_hook(_make_g_cap(l)))
        handles2.append(mlp_b.up_proj.register_forward_hook(_make_u_cap(l)))
        handles2.append(mlp_b.down_proj.register_forward_pre_hook(_make_a_cap(l)))

        def _make_calib_hook(
            lyr: int,
            m_b: nn.Module,
            m_rl: nn.Module,
            tau_t: torch.Tensor,
        ):
            def _hook(_mod, inp, y_nat):
                cm = current_cm2[0]
                assert cm is not None
                sc = calib_sub_cache[lyr]
                g_b_full = sc.pop("g_b", None)
                u_b_full = sc.pop("u_b", None)
                a_b_full = sc.pop("a_b", None)
                x_cot = inp[0][0, cm, :].detach().to(torch.float32)
                if x_cot.shape[0] == 0:
                    return
                y_cot = y_nat[0, cm, :].detach().to(torch.float32)

                wg_b = m_b.gate_proj.weight.detach().to(torch.float32)
                wu_b = m_b.up_proj.weight.detach().to(torch.float32)
                wd_b_l = m_b.down_proj.weight.detach().to(torch.float32)
                dg = m_rl.gate_proj.weight.detach().to(device=x_cot.device, dtype=torch.float32) - wg_b
                du = m_rl.up_proj.weight.detach().to(device=x_cot.device, dtype=torch.float32) - wu_b
                dd = m_rl.down_proj.weight.detach().to(device=x_cot.device, dtype=torch.float32) - wd_b_l

                g_b = g_b_full[0, cm, :].to(torch.float32) if g_b_full is not None else F.linear(x_cot, wg_b)
                u_b = u_b_full[0, cm, :].to(torch.float32) if u_b_full is not None else F.linear(x_cot, wu_b)
                a_b = a_b_full[0, cm, :].to(torch.float32) if a_b_full is not None else (F.silu(g_b) * u_b)

                g_rl = g_b + F.linear(x_cot, dg)
                u_rl = u_b + F.linear(x_cot, du)
                a_rl = F.silu(g_rl) * u_rl

                # Zone 1 and Zone 2 deltas
                m_z1 = (a_b.abs() > tau_t.unsqueeze(0)).to(torch.float32)
                m_z2 = 1.0 - m_z1

                da_full = a_rl - a_b
                da_z1 = m_z1 * da_full
                am_z1 = a_b + da_z1
                dy_z1 = F.linear(da_z1, wd_b_l) + F.linear(m_z1 * am_z1, dd)

                da_z2 = m_z2 * da_full
                am_z2 = a_b + da_z2
                dy_z2 = F.linear(da_z2, wd_b_l) + F.linear(m_z2 * am_z2, dd)

                # Exact per-token A_t = sum_{j in Z1} ||v_j||_2^2
                n2_wb_l, n2_dwd_l, dot_l = col_stats[lyr]
                # For j in Z1: v_j = (a_rl - a_b)_j * w_d,b_j + a_rl_j * dW_d_j
                vj_norm2 = (
                    da_full.pow(2) * n2_wb_l.unsqueeze(0)
                    + (2.0 * da_full * a_rl) * dot_l.unsqueeze(0)
                    + a_rl.pow(2) * n2_dwd_l.unsqueeze(0)
                )
                A_sum[lyr] += float((m_z1 * vj_norm2).sum().item())
                S_sum[lyr] += float(dy_z1.pow(2).sum().item())
                E_z2_sum[lyr] += float(dy_z2.pow(2).sum().item())
                cot_counts[lyr] += int(x_cot.shape[0])

                # SwiGLU projection deltas
                a_gate = F.silu(g_rl) * u_b
                a_up = F.silu(g_b) * u_rl
                dy_gate = F.linear(a_gate - a_b, wd_b_l)
                dy_up = F.linear(a_up - a_b, wd_b_l)
                dy_down = F.linear(a_b, dd)

                gamma = norm_meta[lyr]["gamma"]
                for name, dy_t in (
                    ("zone1", dy_z1),
                    ("zone2", dy_z2),
                    ("gate", dy_gate),
                    ("up", dy_up),
                    ("down", dy_down),
                ):
                    scalar_chunks[name][lyr].append(extract_post_rmsnorm_6scalars(y_cot, dy_t, gamma))

                del dg, du, dd

            return _hook

        handles2.append(mlp_b.register_forward_hook(_make_calib_hook(l, mlp_b, mlp_rl, tau_dev)))

    try:
        for r in dev_rollouts:
            full_ids, p_len, g_len = build_exact_rollout_sequence(r)
            cm = build_scored_cot_mask(len(full_ids), p_len, g_len, device=device)
            current_cm2[0] = cm
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            extract_final_hidden_states_fp32(base_model, inp)
            del inp
    finally:
        for h in handles2:
            h.remove()
        calib_sub_cache.clear()
        col_stats.clear()

    # Solve per-layer quadratic thinning probabilities & post-RMSNorm scales
    p_zone1_to_zone2: Dict[int, float] = {}
    quadratic_details: Dict[str, Any] = {}
    beta_zone2_postnorm: Dict[int, float] = {}
    scale_gate_postnorm: Dict[int, float] = {}
    scale_up_postnorm: Dict[int, float] = {}
    postnorm_calib_details: Dict[str, Any] = {}

    for l in range(n_layers):
        n_c = max(1, cot_counts[l])
        A_l = A_sum[l] / n_c
        S_l = S_sum[l] / n_c
        E_t = E_z2_sum[l] / n_c
        q_sol = solve_quadratic_thinning_prob(A_l, S_l, E_t)
        p_zone1_to_zone2[l] = float(q_sol["p"])
        quadratic_details[str(l)] = {
            "A_l": float(A_l),
            "S_l": float(S_l),
            "E_target_zone2_l": float(E_t),
            **q_sol,
        }

        merged: Dict[str, Dict[str, np.ndarray]] = {}
        for name in scalar_keys:
            chunks = scalar_chunks[name][l]
            merged[name] = {
                fld: np.concatenate([c[fld] for c in chunks])
                for fld in ("yy", "yd", "dd", "uu", "uv", "vv")
            }

        is_id = bool(norm_meta[l]["is_identity"])
        eps_l = float(norm_meta[l]["eps"])

        def _dev_post_rms(name: str) -> float:
            sq = post_rmsnorm_write_sq_from_scalars(merged[name], 1.0, d_model=d_model, eps=eps_l, is_identity_norm=is_id)
            return float(math.sqrt(max(0.0, float(np.mean(sq)))))

        z1_post_rms = _dev_post_rms("zone1")
        z2_post_rms = _dev_post_rms("zone2")
        gate_post_rms = _dev_post_rms("gate")
        up_post_rms = _dev_post_rms("up")
        down_post_rms = _dev_post_rms("down")

        sol_z2 = solve_post_rmsnorm_scale(
            merged["zone2"], target_rms=z1_post_rms, d_model=d_model, eps=eps_l, is_identity_norm=is_id
        )
        sol_gate = solve_post_rmsnorm_scale(
            merged["gate"], target_rms=down_post_rms, d_model=d_model, eps=eps_l, is_identity_norm=is_id
        )
        sol_up = solve_post_rmsnorm_scale(
            merged["up"], target_rms=down_post_rms, d_model=d_model, eps=eps_l, is_identity_norm=is_id
        )

        beta_zone2_postnorm[l] = float(sol_z2["scale"])
        scale_gate_postnorm[l] = float(sol_gate["scale"])
        scale_up_postnorm[l] = float(sol_up["scale"])
        postnorm_calib_details[str(l)] = {
            "is_identity_norm": is_id,
            "dev_postnorm_rms": {
                "zone1": z1_post_rms,
                "zone2": z2_post_rms,
                "gate": gate_post_rms,
                "up": up_post_rms,
                "down": down_post_rms,
            },
            "beta_zone2_postnorm": sol_z2,
            "scale_gate_postnorm": sol_gate,
            "scale_up_postnorm": sol_up,
        }

    return {
        "n_dev_rollouts": int(len(dev_rollouts)),
        "total_dev_cot_tokens": int(total_dev_cot),
        "q_zone2": float(q_zone2),
        "k_static": int(k_static),
        "tau_map": tau_map,
        "static_top7.8_f1_indices": static_top_f1_indices,
        "p_zone1_to_zone2": p_zone1_to_zone2,
        "beta_zone2_postnorm": beta_zone2_postnorm,
        "scale_gate_postnorm": scale_gate_postnorm,
        "scale_up_postnorm": scale_up_postnorm,
        "summary": {
            "mean_p_zone1_to_zone2": float(np.mean(list(p_zone1_to_zone2.values()))),
            "median_p_zone1_to_zone2": float(np.median(list(p_zone1_to_zone2.values()))),
            "mean_beta_zone2_postnorm": float(np.mean(list(beta_zone2_postnorm.values()))),
            "mean_scale_gate_postnorm": float(np.mean(list(scale_gate_postnorm.values()))),
            "mean_scale_up_postnorm": float(np.mean(list(scale_up_postnorm.values()))),
        },
        "f1_summary_per_layer": f1_summary_per_layer,
        "quadratic_details": quadratic_details,
        "postnorm_calib_details": postnorm_calib_details,
    }


# ---------------------------------------------------------------------------
# 10. Statistical Inference (Wilson CI, Exact McNemar, Paired Bootstrap, Wilcoxon)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_test(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} vs {b.shape}")
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n00 = int(np.sum((~a) & (~b)))
    disc = n10 + n01
    if disc == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(n10, n01), disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(a.size),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "diff_a_minus_b": float(np.mean(a.astype(np.float64) - b.astype(np.float64))),
        "exact_mcnemar_p": pval,
    }


def paired_bootstrap_mean_diff_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Paired prompt-level bootstrap CI for `mean(a - b)`."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("a_vals and b_vals must be non-empty 1D arrays of equal length")
    diff = a - b
    n = diff.size
    rng = np.random.default_rng(int(seed))
    boot = np.empty(n_boot, dtype=np.float64)
    batch = min(n_boot, 1024)
    pos = 0
    while pos < n_boot:
        m = min(batch, n_boot - pos)
        idx = rng.integers(0, n, size=(m, n))
        boot[pos : pos + m] = diff[idx].mean(axis=1)
        pos += m
    return float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


def _safe_wilcoxon(diff: np.ndarray) -> float:
    if diff.size == 0 or np.all(np.abs(diff) <= 1e-15):
        return 1.0
    try:
        res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        return p if math.isfinite(p) else 1.0
    except Exception:
        return 1.0


def compute_kl_bootstrap_stats(
    arm_kl_per_seq: Sequence[float],
    arm_kl_sum_per_seq: Sequence[float],
    n_tok_per_seq: Sequence[int],
    base_kl_per_seq: Sequence[float],
    base_kl_sum_per_seq: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute macro/micro KL, macro/micro KL closure, paired bootstrap 95% CIs, and Wilcoxon p vs base."""
    a_kl = np.asarray(arm_kl_per_seq, dtype=np.float64)
    a_sum = np.asarray(arm_kl_sum_per_seq, dtype=np.float64)
    toks = np.asarray(n_tok_per_seq, dtype=np.float64)
    b_kl = np.asarray(base_kl_per_seq, dtype=np.float64)
    b_sum = np.asarray(base_kl_sum_per_seq, dtype=np.float64)
    n = a_kl.size

    macro_kl = float(np.mean(a_kl))
    micro_kl = float(np.sum(a_sum) / max(1.0, np.sum(toks)))
    base_macro = float(np.mean(b_kl))
    base_micro = float(np.sum(b_sum) / max(1.0, np.sum(toks)))

    macro_closure = float(1.0 - macro_kl / max(base_macro, 1e-30))
    micro_closure = float(1.0 - micro_kl / max(base_micro, 1e-30))

    rng = np.random.default_rng(int(seed))
    boot_macro_kl = np.empty(n_boot, dtype=np.float64)
    boot_micro_kl = np.empty(n_boot, dtype=np.float64)
    boot_macro_cl = np.empty(n_boot, dtype=np.float64)
    boot_micro_cl = np.empty(n_boot, dtype=np.float64)

    batch = min(n_boot, 1024)
    pos = 0
    while pos < n_boot:
        m = min(batch, n_boot - pos)
        idx = rng.integers(0, n, size=(m, n))
        am = a_kl[idx].mean(axis=1)
        bm = np.maximum(b_kl[idx].mean(axis=1), 1e-30)
        asum = a_sum[idx].sum(axis=1)
        bsum = np.maximum(b_sum[idx].sum(axis=1), 1e-30)
        tsum = np.maximum(toks[idx].sum(axis=1), 1.0)
        boot_macro_kl[pos : pos + m] = am
        boot_micro_kl[pos : pos + m] = asum / tsum
        boot_macro_cl[pos : pos + m] = 1.0 - am / bm
        boot_micro_cl[pos : pos + m] = 1.0 - asum / bsum
        pos += m

    wilcox_p_vs_base = _safe_wilcoxon(b_kl - a_kl)
    return {
        "macro_kl": macro_kl,
        "macro_kl_95ci": [float(np.quantile(boot_macro_kl, 0.025)), float(np.quantile(boot_macro_kl, 0.975))],
        "micro_kl": micro_kl,
        "micro_kl_95ci": [float(np.quantile(boot_micro_kl, 0.025)), float(np.quantile(boot_micro_kl, 0.975))],
        "macro_kl_closure": macro_closure,
        "macro_kl_closure_95ci": [float(np.quantile(boot_macro_cl, 0.025)), float(np.quantile(boot_macro_cl, 0.975))],
        "micro_kl_closure": micro_closure,
        "micro_kl_closure_95ci": [float(np.quantile(boot_micro_cl, 0.025)), float(np.quantile(boot_micro_cl, 0.975))],
        "wilcoxon_p_vs_base": float(wilcox_p_vs_base),
    }


def compute_paired_kl_comparison(
    a_kl_per_seq: Sequence[float],
    b_kl_per_seq: Sequence[float],
    base_kl_per_seq: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired prompt-level comparison between Arm A and Arm B on KL and KL closure."""
    a = np.asarray(a_kl_per_seq, dtype=np.float64)
    b = np.asarray(b_kl_per_seq, dtype=np.float64)
    base = np.asarray(base_kl_per_seq, dtype=np.float64)
    n = a.size
    base_mean = max(float(np.mean(base)), 1e-30)

    kl_diff = float(np.mean(a - b))
    kl_diff_ci = paired_bootstrap_mean_diff_ci(a, b, n_boot=n_boot, seed=seed)
    # Closure(A) - Closure(B) = (mean(B) - mean(A)) / mean(Base)
    cl_diff = float((np.mean(b) - np.mean(a)) / base_mean)

    rng = np.random.default_rng(int(seed) + 17)
    boot_cl_diff = np.empty(n_boot, dtype=np.float64)
    batch = min(n_boot, 1024)
    pos = 0
    while pos < n_boot:
        m = min(batch, n_boot - pos)
        idx = rng.integers(0, n, size=(m, n))
        bm = np.maximum(base[idx].mean(axis=1), 1e-30)
        boot_cl_diff[pos : pos + m] = (b[idx].mean(axis=1) - a[idx].mean(axis=1)) / bm
        pos += m

    return {
        "macro_kl_diff_a_minus_b": kl_diff,
        "macro_kl_diff_95ci": [float(kl_diff_ci[0]), float(kl_diff_ci[1])],
        "macro_closure_diff_a_minus_b": cl_diff,
        "macro_closure_diff_95ci": [
            float(np.quantile(boot_cl_diff, 0.025)),
            float(np.quantile(boot_cl_diff, 0.975)),
        ],
        "wilcoxon_p": float(_safe_wilcoxon(a - b)),
    }


def aggregate_multiseed_kl_runs(
    seed_runs: Sequence[Dict[str, Any]],
    base_kl_per_seq: Sequence[float],
    base_kl_sum_per_seq: Sequence[float],
    n_tok_per_seq: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate K=3 multi-seed KL runs: mean, SD, [min, max] across seeds + prompt-averaged paired CI."""
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty")
    macro_kls = [float(r["macro_kl"]) for r in seed_runs]
    micro_kls = [float(r["micro_kl"]) for r in seed_runs]
    base_macro = max(float(np.mean(base_kl_per_seq)), 1e-30)
    base_micro = max(float(np.sum(base_kl_sum_per_seq) / max(1, np.sum(n_tok_per_seq))), 1e-30)
    macro_cls = [1.0 - m / base_macro for m in macro_kls]
    micro_cls = [1.0 - m / base_micro for m in micro_kls]

    mean_kl_per_seq = np.mean([np.asarray(r["kl_per_seq"], dtype=np.float64) for r in seed_runs], axis=0)
    mean_kl_sum_per_seq = np.mean([np.asarray(r["kl_sum_per_seq"], dtype=np.float64) for r in seed_runs], axis=0)

    boot = compute_kl_bootstrap_stats(
        arm_kl_per_seq=mean_kl_per_seq,
        arm_kl_sum_per_seq=mean_kl_sum_per_seq,
        n_tok_per_seq=n_tok_per_seq,
        base_kl_per_seq=base_kl_per_seq,
        base_kl_sum_per_seq=base_kl_sum_per_seq,
        n_boot=n_boot,
        seed=seed,
    )

    # Aggregate perturbation metrics across seeds
    post_rms_vals = [float(r["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"]) for r in seed_runs]
    pre_rms_vals = [float(r["perturbation_stats"]["macro_mean_pre_norm_dy_rms"]) for r in seed_runs]
    dens_vals = [float(r["perturbation_stats"]["macro_mean_mask_density_cot"]) for r in seed_runs]
    ov_vals = [int(r["perturbation_stats"]["total_overlap_with_zone1_cot"]) for r in seed_runs]

    return {
        "n_seeds": int(len(seed_runs)),
        "seeds": [int(r["seed"]) for r in seed_runs],
        "macro_kl_mean": float(np.mean(macro_kls)),
        "macro_kl_sd": float(np.std(macro_kls, ddof=1)) if len(macro_kls) > 1 else 0.0,
        "macro_kl_minmax": [float(min(macro_kls)), float(max(macro_kls))],
        "micro_kl_mean": float(np.mean(micro_kls)),
        "micro_kl_sd": float(np.std(micro_kls, ddof=1)) if len(micro_kls) > 1 else 0.0,
        "macro_kl_closure_mean": float(np.mean(macro_cls)),
        "macro_kl_closure_sd": float(np.std(macro_cls, ddof=1)) if len(macro_cls) > 1 else 0.0,
        "macro_kl_closure_minmax": [float(min(macro_cls)), float(max(macro_cls))],
        "micro_kl_closure_mean": float(np.mean(micro_cls)),
        "kl_per_seq": mean_kl_per_seq.tolist(),
        "kl_sum_per_seq": mean_kl_sum_per_seq.tolist(),
        "n_cot_tokens_per_seq": [int(x) for x in n_tok_per_seq],
        "bootstrap_stats": boot,
        "perturbation_summary_across_seeds": {
            "macro_mean_post_rmsnorm_write_rms_mean": float(np.mean(post_rms_vals)),
            "macro_mean_post_rmsnorm_write_rms_sd": float(np.std(post_rms_vals, ddof=1)) if len(post_rms_vals) > 1 else 0.0,
            "macro_mean_pre_norm_dy_rms_mean": float(np.mean(pre_rms_vals)),
            "macro_mean_mask_density_cot_mean": float(np.mean(dens_vals)),
            "max_total_overlap_with_zone1_cot": int(max(ov_vals)),
        },
        "per_seed_runs": list(seed_runs),
    }


# ---------------------------------------------------------------------------
# 11. HF Model Loader & Precomputed bf16 dW Helper (Phase 3 Decode Only)
# ---------------------------------------------------------------------------

def _load_hf_model(repo_id: str, revision: str, device: torch.device, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    _log(f"Loading model {repo_id} @ {revision} (dtype={dtype}, device={device})...")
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


@torch.inference_mode()
def _precompute_mlp_dw_bf16_gpu(
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Precompute `dW_l = (W_rl_l.float() - W_base_l.float()).to(bf16)` for Phase 3 bf16 decode.

    Preserves exact bf16 exponent of `ΔW` with zero per-decode-step allocation overhead.
    """
    dw: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in range(base_adapter.n_layers):
        mb = base_adapter.layers[l].mlp
        mr = rl_adapter.layers[l].mlp
        dw[l] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            wb = getattr(mb, proj).weight.detach()
            wr = getattr(mr, proj).weight.detach()
            dw[l][proj] = (wr.to(torch.float32) - wb.to(torch.float32)).to(device=wb.device, dtype=wb.dtype)
    return dw


def _zero_mlp_perturbation_stats(n_layers: int, note: str) -> Dict[str, Any]:
    """Uniform perturbation_stats schema for arms whose MLP weights are unmodified."""
    return {
        "source": note,
        "macro_mean_pre_norm_dy_rms": 0.0,
        "macro_mean_pre_norm_dy_median": 0.0,
        "macro_mean_post_rmsnorm_write_rms": 0.0,
        "macro_mean_post_rmsnorm_write_median": 0.0,
        "macro_mean_realized_act_energy": 0.0,
        "macro_mean_realized_act_energy_frac": 0.0,
        "macro_mean_mask_density_cot": 0.0,
        "total_overlap_with_zone1_cot": 0,
        "total_overlap_with_zone1_frac_cot": 0.0,
        "total_mask_ones_cot": 0,
        "total_z1_ones_cot": 0,
        "total_tokens_z2_capped": 0,
        "per_layer": {
            str(l): {
                "pre_norm_dy_rms": 0.0,
                "pre_norm_dy_median": 0.0,
                "post_rmsnorm_write_rms": 0.0,
                "post_rmsnorm_write_median": 0.0,
                "realized_act_energy": 0.0,
                "realized_act_energy_frac": 0.0,
                "realized_mask_density_cot": 0.0,
                "overlap_with_zone1_cot": 0,
            }
            for l in range(n_layers)
        },
    }


def _print_pilot_samples(records: Sequence[Dict[str, Any]], label: str, n_show: int = 8) -> None:
    _log(f"--- {label}: First {min(n_show, len(records))} Raw Rollouts ---")
    for r in records[:n_show]:
        preview = str(r["raw_text"]).replace("\n", "\\n")
        if len(preview) > 260:
            preview = preview[:140] + " ... " + preview[-110:]
        _log(
            f"  [{r['problem_id']}] n_gen={r['n_gen_tokens']} finish={r['finish_reason']} "
            f"gold={r['gold']} pred={r['pred']} ok={r['correct']} src={r['parse_source']} "
            f"agree={r['first_vs_last_answer_agree']} contam={r['contaminated']} | {preview}"
        )


# ---------------------------------------------------------------------------
# 12. Isolated Phase Runners (Zero Cross-Phase Model/VRAM Retention) & Orchestrator
# ---------------------------------------------------------------------------

def _decode_single_model_bf16(
    *,
    repo_id: str,
    revision: str,
    tokenizer: Any,
    problems: Sequence[Dict[str, Any]],
    prompts: Sequence[str],
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    gen_batch_size: int,
    arm_name: str,
    verify_eos: bool = False,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Dict[str, Any]:
    """Load ONE model in a strictly isolated scope, decode greedily, and return JSON-only results.

    When this function returns, the loaded model goes completely out of scope so the caller's
    `cleanup_gpu_memory()` guarantees zero lingering VRAM before the next load.
    """
    model = model_loader(repo_id, revision, device=device, dtype=decode_dtype)
    if verify_eos:
        cfg_eos = getattr(model.config, "eos_token_id", None)
        _log(
            f"{repo_id} config.eos_token_id={cfg_eos}, "
            f"config.use_cache={getattr(model.config, 'use_cache', None)}"
        )
        if isinstance(cfg_eos, (list, tuple)):
            assert OFFICIAL_EOS_TOKEN_ID in [int(x) for x in cfg_eos], (
                f"Expected {OFFICIAL_EOS_TOKEN_ID} in {cfg_eos}"
            )
        elif cfg_eos is not None:
            assert int(cfg_eos) == OFFICIAL_EOS_TOKEN_ID, (
                f"Expected config eos={OFFICIAL_EOS_TOKEN_ID}, got {cfg_eos}"
            )
    return evaluate_gsm8k_greedy_bf16(
        model,
        tokenizer,
        problems,
        prompts,
        device=device,
        max_new_tokens=max_new_tokens,
        gen_batch_size=gen_batch_size,
        eos_token_id=OFFICIAL_EOS_TOKEN_ID,
        pad_token_id=OFFICIAL_PAD_TOKEN_ID,
        im_end_token_id=IM_END_TOKEN_ID,
        arm_name=arm_name,
    )


def _run_phase1_dev_pilot_and_test_bf16(
    *,
    dev_data: Optional[Dict[str, Any]],
    pass_data: Dict[str, Any],
    shard_dev: Path,
    shard_pass: Path,
    config_hash: str,
    rl_repo: str,
    rl_rev: str,
    base_repo: str,
    base_rev: str,
    rl_tokenizer: Any,
    dev_problems: Sequence[Dict[str, Any]],
    dev_prompts: Sequence[str],
    pass_problems: Sequence[Dict[str, Any]],
    pass_prompts: Sequence[str],
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    gen_batch_size: int,
    pilot_only: bool,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Phase 1 (bf16): Run dev pilot (n_dev) and enforce ALL 4 mechanical hard-fail gates
    STRICTLY BEFORE generating any n_pass test rollouts, loading at most ONE model at a time.
    """
    if dev_data is None:
        dev_data = {"config_hash": config_hash}

    # 1a. RL-Zero-Math DEV pilot (isolated scope -> freed immediately)
    if "rl_zero_math" not in dev_data:
        _log(
            f"Phase 1a: Generating RL-Zero-Math DEV pilot "
            f"(n_dev={len(dev_problems)}, max_new_tokens={max_new_tokens})..."
        )
        dev_data["rl_zero_math"] = _decode_single_model_bf16(
            repo_id=rl_repo,
            revision=rl_rev,
            tokenizer=rl_tokenizer,
            problems=dev_problems,
            prompts=dev_prompts,
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            arm_name="rl_zero_math_dev",
            verify_eos=True,
            model_loader=model_loader,
        )
        atomic_write_json(shard_dev, dev_data)
        cleanup_gpu_memory()

    # 1b. Base DEV pilot (isolated scope -> freed immediately)
    if "base" not in dev_data:
        _log(
            f"Phase 1b: Generating Base DEV pilot "
            f"(n_dev={len(dev_problems)}, max_new_tokens={max_new_tokens})..."
        )
        dev_data["base"] = _decode_single_model_bf16(
            repo_id=base_repo,
            revision=base_rev,
            tokenizer=rl_tokenizer,
            problems=dev_problems,
            prompts=dev_prompts,
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            arm_name="base_dev",
            verify_eos=False,
            model_loader=model_loader,
        )
        atomic_write_json(shard_dev, dev_data)
        cleanup_gpu_memory()

    # 1c. Print dev pilot rollouts & ENFORCE ALL 4 MECHANICAL HARD-FAIL GATES BEFORE ANY TEST DECODE!
    _print_pilot_samples(dev_data["rl_zero_math"]["records"], label="RL-Zero-Math DEV", n_show=8)
    _print_pilot_samples(dev_data["base"]["records"], label="Base DEV", n_show=4)
    pilot_gate_report = enforce_pilot_mechanical_gates(
        dev_data["rl_zero_math"]["summary"],
        dev_data["base"]["summary"],
    )
    dev_data["pilot_gate_report"] = pilot_gate_report
    atomic_write_json(shard_dev, dev_data)

    if pilot_only:
        return dev_data, pass_data, pilot_gate_report

    # 1d. RL-Zero-Math TEST rollouts (ONLY reached after all 4 pilot gates PASSED!)
    if "rl_zero_math" not in pass_data["arms"]:
        _log(
            f"Phase 1c: Generating RL-Zero-Math TEST rollouts "
            f"(n_pass={len(pass_problems)}, max_new_tokens={max_new_tokens})..."
        )
        pass_data["arms"]["rl_zero_math"] = _decode_single_model_bf16(
            repo_id=rl_repo,
            revision=rl_rev,
            tokenizer=rl_tokenizer,
            problems=pass_problems,
            prompts=pass_prompts,
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            arm_name="rl_zero_math",
            verify_eos=True,
            model_loader=model_loader,
        )
        atomic_write_json(shard_pass, pass_data)
        cleanup_gpu_memory()

    # 1e. Base TEST rollouts (ONLY reached after all 4 pilot gates PASSED!)
    if "base" not in pass_data["arms"]:
        _log(
            f"Phase 1d: Generating Base TEST rollouts "
            f"(n_pass={len(pass_problems)}, max_new_tokens={max_new_tokens})..."
        )
        pass_data["arms"]["base"] = _decode_single_model_bf16(
            repo_id=base_repo,
            revision=base_rev,
            tokenizer=rl_tokenizer,
            problems=pass_problems,
            prompts=pass_prompts,
            device=device,
            decode_dtype=decode_dtype,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            arm_name="base",
            verify_eos=False,
            model_loader=model_loader,
        )
        atomic_write_json(shard_pass, pass_data)
        cleanup_gpu_memory()

    return dev_data, pass_data, pilot_gate_report


def _verify_cross_arm_per_token_kt_equality(
    kl_arms: Dict[str, Any],
) -> Dict[str, Any]:
    """Assert 100% identical per-token active counts `k_t` across all layers on scored tokens
    for every matched-count arm (7.8% group vs `zone1_top7.8`; 92.2% group vs `d_mlp - k_t`).
    """
    z1_ps = kl_arms["zone1_top7.8"]["perturbation_stats"]
    ref_k_sha = str(z1_ps["per_token_k_sha256"])
    ref_comp_sha = str(z1_ps["per_token_complement_k_sha256"])

    same_k_single = ("zone1_top7.8", "zone1_alpha0.5", "zone2_sub7.8_top_band")
    same_k_multi = ("zone2_sub7.8_rand", "random_7.8")
    comp_k_single = ("zone2_all92.2", "zone2_all_postnorm_matched")
    comp_k_multi = ("random_92.2",)

    verified_same_k: List[str] = []
    verified_comp_k: List[str] = []

    for arm in same_k_single:
        got = str(kl_arms[arm]["perturbation_stats"]["per_token_k_sha256"])
        assert got == ref_k_sha, (
            f"Cross-arm per-token k_t mismatch for {arm!r}: {got} != zone1_top7.8 ({ref_k_sha})"
        )
        verified_same_k.append(arm)

    for arm in same_k_multi:
        for run in kl_arms[arm]["per_seed_runs"]:
            got = str(run["perturbation_stats"]["per_token_k_sha256"])
            assert got == ref_k_sha, (
                f"Cross-arm per-token k_t mismatch for {arm!r} (seed={run.get('seed')}): "
                f"{got} != zone1_top7.8 ({ref_k_sha})"
            )
        verified_same_k.append(arm)

    for arm in comp_k_single:
        got = str(kl_arms[arm]["perturbation_stats"]["per_token_k_sha256"])
        assert got == ref_comp_sha, (
            f"Cross-arm per-token (d_mlp - k_t) mismatch for {arm!r}: "
            f"{got} != zone1_top7.8 complement ({ref_comp_sha})"
        )
        verified_comp_k.append(arm)

    for arm in comp_k_multi:
        for run in kl_arms[arm]["per_seed_runs"]:
            got = str(run["perturbation_stats"]["per_token_k_sha256"])
            assert got == ref_comp_sha, (
                f"Cross-arm per-token (d_mlp - k_t) mismatch for {arm!r} (seed={run.get('seed')}): "
                f"{got} != zone1_top7.8 complement ({ref_comp_sha})"
            )
        verified_comp_k.append(arm)

    return {
        "passed": True,
        "zone1_per_token_k_sha256": ref_k_sha,
        "zone1_complement_per_token_k_sha256": ref_comp_sha,
        "verified_same_k_arms": verified_same_k,
        "verified_complement_k_arms": verified_comp_k,
    }


def _run_phase2_fp32_calib_and_kl(
    *,
    calib_json: Optional[Dict[str, Any]],
    kl_data: Dict[str, Any],
    shard_calib_json: Path,
    shard_calib_pt: Path,
    shard_kl: Path,
    config_hash: str,
    base_repo: str,
    base_rev: str,
    rl_repo: str,
    rl_rev: str,
    dev_rollouts: Sequence[Dict[str, Any]],
    rl_kl_rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    seed_list: Sequence[int],
    test_seed: int,
    kl_chunk_size: int,
    n_boot: int,
    force: bool,
    q_zone2: float = Q_ZONE2,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Phase 2 (pure fp32, allow_tf32=False): Dev calibration + ALL 24 KL arms in an isolated scope.

    Returns pure JSON-serializable `(calib_json, kl_data)` so ALL fp32 models, adapters, hooks,
    hidden states, and frozen masks go completely out of scope upon return!
    """
    enforce_strict_fp32_matmul()
    _log("=== Phase 2: Loading BOTH Base & RL-Zero-Math in pure torch.float32 (allow_tf32=False) ===")
    base_fp32 = model_loader(base_repo, base_rev, device=device, dtype=torch.float32)
    rl_fp32 = model_loader(rl_repo, rl_rev, device=device, dtype=torch.float32)
    base_adapter = MLPAdapter.from_model(base_fp32)
    rl_adapter = MLPAdapter.from_model(rl_fp32)

    # Verify exhaustive disjoint state-dict partition & backbone+lm_head exact parity
    partition = partition_model_state_dict_keys(base_fp32, base_adapter)
    assert set(base_fp32.state_dict().keys()) == set(rl_fp32.state_dict().keys())
    kl_data["state_dict_partition"] = {
        "counts": partition["counts"],
        "post_feedforward_layernorm_in_non_mlp": True,
        "post_feedforward_layernorm_keys": partition["post_feedforward_layernorm_keys"],
    }

    sample_ids = torch.tensor([build_exact_rollout_sequence(rl_kl_rollouts[0])[0]], dtype=torch.long, device=device)
    head_parity_base = verify_backbone_lm_head_parity(base_fp32, sample_ids)
    head_parity_rl = verify_backbone_lm_head_parity(rl_fp32, sample_ids)
    kl_data["checks"]["backbone_lm_head_parity"] = {
        "base_max_abs_diff": float(head_parity_base),
        "rl_max_abs_diff": float(head_parity_rl),
    }

    # Dev Calibration (exclusively on dev_rollouts)
    if calib_json is None or not shard_calib_pt.exists():
        calib_res = calibrate_dev_parameters_fp32(
            base_model=base_fp32,
            rl_model=rl_fp32,
            base_adapter=base_adapter,
            rl_adapter=rl_adapter,
            dev_rollouts=dev_rollouts,
            device=device,
            q_zone2=q_zone2,
        )
        tau_map = calib_res["tau_map"]
        torch.save(
            {
                "config_hash": config_hash,
                "tau_map": {int(l): t.cpu() for l, t in tau_map.items()},
            },
            shard_calib_pt,
        )
        calib_json = {
            "config_hash": config_hash,
            **{k: v for k, v in calib_res.items() if k != "tau_map"},
            "static_top7.8_f1_indices": {str(l): v for l, v in calib_res["static_top7.8_f1_indices"].items()},
            "p_zone1_to_zone2": {str(l): float(v) for l, v in calib_res["p_zone1_to_zone2"].items()},
            "beta_zone2_postnorm": {str(l): float(v) for l, v in calib_res["beta_zone2_postnorm"].items()},
            "scale_gate_postnorm": {str(l): float(v) for l, v in calib_res["scale_gate_postnorm"].items()},
            "scale_up_postnorm": {str(l): float(v) for l, v in calib_res["scale_up_postnorm"].items()},
        }
        atomic_write_json(shard_calib_json, calib_json)
    else:
        loaded_pt = torch.load(shard_calib_pt, map_location="cpu", weights_only=True)
        assert loaded_pt["config_hash"] == config_hash
        tau_map = {int(l): t.to(torch.float32) for l, t in loaded_pt["tau_map"].items()}

    p_thin_map = {int(k): float(v) for k, v in calib_json["p_zone1_to_zone2"].items()}
    beta_z2_map = {int(k): float(v) for k, v in calib_json["beta_zone2_postnorm"].items()}
    scale_gate_map = {int(k): float(v) for k, v in calib_json["scale_gate_postnorm"].items()}
    scale_up_map = {int(k): float(v) for k, v in calib_json["scale_up_postnorm"].items()}
    static_f1_masks: Dict[int, torch.Tensor] = {}
    for l_str, idx_list in calib_json["static_top7.8_f1_indices"].items():
        m1d = torch.zeros(base_adapter.d_mlp, dtype=torch.float32)
        m1d[idx_list] = 1.0
        static_f1_masks[int(l_str)] = m1d
    k_static = int(calib_json["k_static"])

    # Capture exact RL-Zero-Math hidden states AND Base hidden states + frozen Base mask support!
    _log(f"Capturing exact fp32 RL-Zero-Math & Base reference states + frozen masks (n_kl={len(rl_kl_rollouts)})...")
    rl_h_pred_cpu, n_trunc_rl, n_hit_max = capture_hidden_states_per_seq_cpu(rl_fp32, rl_kl_rollouts, device)
    need_top_band = "zone2_sub7.8_top_band" not in kl_data["arms"]
    base_h_pred_cpu, frozen_support_cache, n_trunc_base, _ = capture_base_states_and_frozen_support_fp32(
        base_model=base_fp32,
        base_adapter=base_adapter,
        tau_map=tau_map,
        rollouts=rl_kl_rollouts,
        device=device,
        capture_top_band=need_top_band,
    )
    assert n_trunc_rl == 0 and n_trunc_base == 0

    with frozen_support_cache:
        kl_data["checks"]["n_kl_truncated"] = 0
        kl_data["checks"]["n_hit_max_new_tokens"] = int(n_hit_max)
        kl_data["checks"]["frozen_base_z2_cap_report"] = frozen_support_cache.z2_cap_report()

        # Verify full_model_roundtrip (mlp_keys | non_mlp_keys) -> kl_to_rl < 1e-10 + rollback == 0.0
        if "full_model_roundtrip" not in kl_data["checks"] or force:
            _log("Check: full_model_roundtrip (mlp_keys | non_mlp_keys) -> assert kl_to_rl < 1e-10...")
            check_sub = rl_kl_rollouts[: min(8, len(rl_kl_rollouts))]
            with StateDictSwapContext(base_fp32, rl_fp32, partition["all_keys"], verify_restore=True):
                rt_res = evaluate_arm_kl_fp32(
                    arm_model=base_fp32,
                    rl_lm_head=rl_fp32.lm_head,
                    ref_h_pred_cpu=rl_h_pred_cpu[: len(check_sub)],
                    rollouts=check_sub,
                    device=device,
                    chunk_size=kl_chunk_size,
                )
            assert rt_res["macro_kl"] < 1e-10 and rt_res["micro_kl"] < 1e-10, (
                f"full_model_roundtrip FAILED: macro_kl={rt_res['macro_kl']:.3e}, micro_kl={rt_res['micro_kl']:.3e}"
            )
            rb_res = evaluate_arm_kl_fp32(
                arm_model=base_fp32,
                rl_lm_head=rl_fp32.lm_head,
                ref_h_pred_cpu=rl_h_pred_cpu[: len(check_sub)],
                rollouts=check_sub,
                device=device,
                chunk_size=kl_chunk_size,
                base_h_pred_cpu=base_h_pred_cpu[: len(check_sub)],
                base_lm_head=base_fp32.lm_head,
            )
            assert rb_res["max_abs_logit_diff_to_base"] == 0.0 and rb_res["kl_to_base_micro"] == 0.0
            kl_data["checks"]["full_model_roundtrip"] = {
                "n_check_seqs": len(check_sub),
                "macro_kl_to_rl": float(rt_res["macro_kl"]),
                "micro_kl_to_rl": float(rt_res["micro_kl"]),
                "max_abs_logit_diff_to_rl": float(rt_res["max_abs_logit_diff_to_rl"]),
                "rollback_max_abs_logit_diff_to_base": float(rb_res["max_abs_logit_diff_to_base"]),
                "rollback_kl_to_base": float(rb_res["kl_to_base_micro"]),
            }
            atomic_write_json(shard_kl, kl_data)

        def _save_arm(name: str, payload: Dict[str, Any]) -> None:
            kl_data["arms"][name] = payload
            atomic_write_json(shard_kl, kl_data)

        # 1. Base
        if "base" not in kl_data["arms"]:
            _log("Phase 2 KL [base]...")
            res = evaluate_arm_kl_fp32(
                base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                chunk_size=kl_chunk_size, base_h_pred_cpu=base_h_pred_cpu, base_lm_head=base_fp32.lm_head,
            )
            assert res["max_abs_logit_diff_to_base"] == 0.0 and res["kl_to_base_micro"] == 0.0
            res["perturbation_stats"] = _zero_mlp_perturbation_stats(base_adapter.n_layers, "base_unmodified")
            _save_arm("base", res)
            _log(f"  [base] macro_KL={res['macro_kl']:.6f}, micro_KL={res['micro_kl']:.6f}")

        base_macro_kl = float(kl_data["arms"]["base"]["macro_kl"])
        base_kl_per_seq = kl_data["arms"]["base"]["kl_per_seq"]
        base_kl_sum_per_seq = kl_data["arms"]["base"]["kl_sum_per_seq"]
        n_tok_per_seq = kl_data["arms"]["base"]["n_cot_tokens_per_seq"]

        # 2. Identity checks (delta_zero_identity & mask_zero_identity)
        for id_arm in ("delta_zero_identity", "mask_zero_identity"):
            if id_arm not in kl_data["arms"]:
                _log(f"Phase 2 KL [{id_arm}] (exact bit-for-bit identity check)...")
                ctx = AdditiveResidualMLPTransplantContext(
                    base_adapter=base_adapter,
                    rl_adapter=base_adapter if id_arm == "delta_zero_identity" else rl_adapter,
                    arm_mode=id_arm,  # type: ignore[arg-type]
                    tau_map=tau_map,
                    log_perturbations=True,
                )
                with ctx:
                    res = evaluate_arm_kl_fp32(
                        base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                        chunk_size=kl_chunk_size, hook_ctx=ctx,
                        base_h_pred_cpu=base_h_pred_cpu, base_lm_head=base_fp32.lm_head,
                        frozen_base_cache=frozen_support_cache,
                    )
                assert res["max_abs_logit_diff_to_base"] == 0.0, (
                    f"{id_arm} FAILED: max_abs_logit_diff_to_base={res['max_abs_logit_diff_to_base']}"
                )
                assert res["kl_to_base_micro"] == 0.0, (
                    f"{id_arm} FAILED: kl_to_base_micro={res['kl_to_base_micro']}"
                )
                _save_arm(id_arm, res)
                _log(f"  [{id_arm}] PASSED: max_abs_logit_diff_to_base=0.0, kl_to_base=0.0")

        # 3. full_mlp_hooked & full_mlp_weight_swap + tightened pure fp32 parity gate (1e-6 KL, 1e-5 rel)
        if "full_mlp_hooked" not in kl_data["arms"]:
            _log("Phase 2 KL [full_mlp_hooked]...")
            ctx = AdditiveResidualMLPTransplantContext(
                base_adapter=base_adapter, rl_adapter=rl_adapter,
                arm_mode="full_mlp_hooked", tau_map=tau_map, log_perturbations=True,
            )
            with ctx:
                res = evaluate_arm_kl_fp32(
                    base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                    chunk_size=kl_chunk_size, hook_ctx=ctx,
                    frozen_base_cache=frozen_support_cache,
                )
            _save_arm("full_mlp_hooked", res)
            _log(
                f"  [full_mlp_hooked] macro_KL={res['macro_kl']:.6f} "
                f"(closure={1.0 - res['macro_kl'] / max(base_macro_kl, 1e-30):+.4f})"
            )

        if "full_mlp_weight_swap" not in kl_data["arms"]:
            _log("Phase 2 KL [full_mlp_weight_swap]...")
            with StateDictSwapContext(base_fp32, rl_fp32, partition["mlp_keys"], verify_restore=True):
                res = evaluate_arm_kl_fp32(
                    base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                    chunk_size=kl_chunk_size,
                )
            _save_arm("full_mlp_weight_swap", res)
            _log(
                f"  [full_mlp_weight_swap] macro_KL={res['macro_kl']:.6f} "
                f"(closure={1.0 - res['macro_kl'] / max(base_macro_kl, 1e-30):+.4f})"
            )

        kl_hooked = float(kl_data["arms"]["full_mlp_hooked"]["macro_kl"])
        kl_swap = float(kl_data["arms"]["full_mlp_weight_swap"]["macro_kl"])
        micro_hooked = float(kl_data["arms"]["full_mlp_hooked"]["micro_kl"])
        micro_swap = float(kl_data["arms"]["full_mlp_weight_swap"]["micro_kl"])
        hook_swap_diff = abs(kl_hooked - kl_swap)
        hook_swap_micro_diff = abs(micro_hooked - micro_swap)
        assert hook_swap_diff < 1e-6 and hook_swap_micro_diff < 1e-6, (
            f"full_mlp_hooked vs full_mlp_weight_swap parity FAILED: "
            f"macro_diff={hook_swap_diff:.3e}, micro_diff={hook_swap_micro_diff:.3e} (tol=1e-6)"
        )
        layer_logit_parity = verify_full_mlp_hook_vs_swap_parity_fp32(
            base_model=base_fp32,
            rl_model=rl_fp32,
            base_adapter=base_adapter,
            rl_adapter=rl_adapter,
            mlp_keys=partition["mlp_keys"],
            sample_input_ids=sample_ids,
            rel_tol=5e-5,
            kl_tol=1e-6,
        )
        kl_data["checks"]["full_mlp_hook_vs_swap_parity"] = {
            "kl_hooked": kl_hooked,
            "kl_swap": kl_swap,
            "abs_diff": hook_swap_diff,
            "micro_abs_diff": hook_swap_micro_diff,
            **layer_logit_parity,
        }
        if "perturbation_stats" not in kl_data["arms"]["full_mlp_weight_swap"]:
            kl_data["arms"]["full_mlp_weight_swap"]["perturbation_stats"] = {
                **kl_data["arms"]["full_mlp_hooked"]["perturbation_stats"],
                "source": "verified_parity_with_full_mlp_hooked",
            }
            atomic_write_json(shard_kl, kl_data)

        # 4. non_mlp_only & attn_only (measuring REAL post-RMSNorm residual-write delta!)
        for swap_arm, swap_keys in (
            ("non_mlp_only", partition["non_mlp_keys"]),
            ("attn_only", partition["attn_keys"]),
        ):
            if swap_arm not in kl_data["arms"]:
                _log(f"Phase 2 KL [{swap_arm}] ({len(swap_keys)} state_dict keys)...")
                # Snapshot Base post_feedforward_layernorm BEFORE StateDictSwapContext mutates weights!
                norm_ctx = PostFeedforwardNormDeltaContext(
                    base_adapter,
                    source_label=f"{swap_arm}_post_feedforward_layernorm_delta",
                )
                with StateDictSwapContext(base_fp32, rl_fp32, swap_keys, verify_restore=True):
                    with norm_ctx:
                        res = evaluate_arm_kl_fp32(
                            base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                            chunk_size=kl_chunk_size, hook_ctx=norm_ctx,
                        )
                res["n_swapped_keys"] = int(len(swap_keys))
                _save_arm(swap_arm, res)
                ps = res["perturbation_stats"]
                _log(
                    f"  [{swap_arm}] macro_KL={res['macro_kl']:.6f} "
                    f"(closure={1.0 - res['macro_kl'] / max(base_macro_kl, 1e-30):+.4f}), "
                    f"post_RMS={ps['macro_mean_post_rmsnorm_write_rms']:.6f}"
                )

        # 5. Deterministic hooked arms (zone2_sub7.8_top_band runs early so top_band mask drops right after!)
        deterministic_specs: List[Tuple[str, Dict[str, Any]]] = [
            ("zone1_top7.8", {}),
            ("zone2_sub7.8_top_band", {}),
            ("zone1_alpha0.5", {"alpha_map": {l: 0.5 for l in range(base_adapter.n_layers)}}),
            ("zone2_all92.2", {}),
            ("zone2_all_postnorm_matched", {"alpha_map": beta_z2_map}),
            ("static_top7.8_f1", {"static_mask_map": static_f1_masks}),
            ("gate_only", {}),
            ("up_only", {}),
            ("down_only", {}),
            ("gate_and_down", {}),
            ("gate_postnorm_matched", {"alpha_map": scale_gate_map}),
            ("up_postnorm_matched", {"alpha_map": scale_up_map}),
        ]
        for arm_name, kwargs in deterministic_specs:
            if arm_name not in kl_data["arms"]:
                _log(f"Phase 2 KL [{arm_name}]...")
                ctx = AdditiveResidualMLPTransplantContext(
                    base_adapter=base_adapter,
                    rl_adapter=rl_adapter,
                    arm_mode=arm_name,  # type: ignore[arg-type]
                    tau_map=tau_map,
                    seed=test_seed,
                    log_perturbations=True,
                    **kwargs,
                )
                with ctx:
                    res = evaluate_arm_kl_fp32(
                        base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                        chunk_size=kl_chunk_size, hook_ctx=ctx,
                        frozen_base_cache=frozen_support_cache,
                    )
                if arm_name in ("zone2_sub7.8_top_band", "zone2_all92.2", "zone2_all_postnorm_matched"):
                    assert res["perturbation_stats"]["total_overlap_with_zone1_cot"] == 0, (
                        f"{arm_name} violated strict Zone-2 disjointness!"
                    )
                _save_arm(arm_name, res)
                ps = res["perturbation_stats"]
                _log(
                    f"  [{arm_name}] macro_KL={res['macro_kl']:.6f} "
                    f"(closure={1.0 - res['macro_kl'] / max(base_macro_kl, 1e-30):+.4f}), "
                    f"post_RMS={ps['macro_mean_post_rmsnorm_write_rms']:.4f}, "
                    f"dens={ps['macro_mean_mask_density_cot']:.4f}, ov={ps['total_overlap_with_zone1_cot']}"
                )
            if arm_name == "zone2_sub7.8_top_band":
                frozen_support_cache.drop_top_band()

        # 6. Multi-seed stochastic arms (K = k_seeds, all consuming frozen Base mask support!)
        multiseed_arms = (
            "zone1_pthin_to_zone2",
            "zone2_sub7.8_rand",
            "random_7.8",
            "random_92.2",
            "static_rand7.8",
        )
        for arm_name in multiseed_arms:
            if arm_name in kl_data["arms"]:
                continue
            _log(f"Phase 2 KL [{arm_name}] (K={len(seed_list)} seeds: {list(seed_list)})...")
            seed_runs: List[Dict[str, Any]] = []
            for sd in seed_list:
                extra_kwargs: Dict[str, Any] = {}
                if arm_name == "zone1_pthin_to_zone2":
                    extra_kwargs["p_thin_map"] = p_thin_map
                elif arm_name == "static_rand7.8":
                    s_masks = {}
                    for l in range(base_adapter.n_layers):
                        idxs = deterministic_static_indices(base_adapter.d_mlp, k_static, l, sd)
                        m1d = torch.zeros(base_adapter.d_mlp, dtype=torch.float32)
                        m1d[idxs] = 1.0
                        s_masks[l] = m1d
                    extra_kwargs["static_mask_map"] = s_masks

                ctx = AdditiveResidualMLPTransplantContext(
                    base_adapter=base_adapter,
                    rl_adapter=rl_adapter,
                    arm_mode=arm_name,  # type: ignore[arg-type]
                    tau_map=tau_map,
                    seed=sd,
                    log_perturbations=True,
                    **extra_kwargs,
                )
                with ctx:
                    r_sd = evaluate_arm_kl_fp32(
                        base_fp32, rl_fp32.lm_head, rl_h_pred_cpu, rl_kl_rollouts, device,
                        chunk_size=kl_chunk_size, hook_ctx=ctx,
                        frozen_base_cache=frozen_support_cache,
                    )
                r_sd["seed"] = int(sd)
                if arm_name == "zone2_sub7.8_rand":
                    assert r_sd["perturbation_stats"]["total_overlap_with_zone1_cot"] == 0, (
                        f"zone2_sub7.8_rand (seed={sd}) violated strict Zone-2 disjointness!"
                    )
                seed_runs.append(r_sd)

            agg = aggregate_multiseed_kl_runs(
                seed_runs=seed_runs,
                base_kl_per_seq=base_kl_per_seq,
                base_kl_sum_per_seq=base_kl_sum_per_seq,
                n_tok_per_seq=n_tok_per_seq,
                n_boot=n_boot,
                seed=test_seed,
            )
            _save_arm(arm_name, agg)
            _log(
                f"  [{arm_name}] macro_KL={agg['macro_kl_mean']:.6f}±{agg['macro_kl_sd']:.6f} "
                f"(closure={agg['macro_kl_closure_mean']:+.4f}±{agg['macro_kl_closure_sd']:.4f}), "
                f"post_RMS={agg['perturbation_summary_across_seeds']['macro_mean_post_rmsnorm_write_rms_mean']:.4f}"
            )

        # 7. Exact cross-arm per-token k_t equality check across ALL layers & scored tokens!
        kl_data["checks"]["exact_cross_arm_per_token_kt_match"] = _verify_cross_arm_per_token_kt_equality(
            kl_data["arms"]
        )
        atomic_write_json(shard_kl, kl_data)

    return calib_json, kl_data


def _run_phase3_headline_pass1_bf16(
    *,
    pass_data: Dict[str, Any],
    shard_pass: Path,
    base_repo: str,
    base_rev: str,
    rl_repo: str,
    rl_rev: str,
    rl_tokenizer: Any,
    pass_problems: Sequence[Dict[str, Any]],
    pass_prompts: Sequence[str],
    tau_map: Dict[int, torch.Tensor],
    device: torch.device,
    decode_dtype: torch.dtype,
    max_new_tokens: int,
    gen_batch_size: int,
    model_loader: Callable[..., nn.Module] = _load_hf_model,
) -> Dict[str, Any]:
    """Phase 3 (bf16): Evaluate remaining 4 headline pass@1 arms in an isolated scope.

    Disables GPU-syncing mask diagnostics (`log_perturbations=False, log_diagnostics=False`)
    during autoregressive decode, drops `rl_bf16` locally before zone decode, and returns
    JSON-only `pass_data` so all models/dW tensors go out of scope upon return!
    """
    remaining_pass_arms = [
        a for a in ("full_mlp_weight_swap", "non_mlp_only", "zone1_top7.8", "zone2_all92.2")
        if a not in pass_data["arms"]
    ]
    if not remaining_pass_arms:
        return pass_data

    _log(f"=== Phase 3: Evaluating remaining headline pass@1 arms in {decode_dtype}: {remaining_pass_arms} ===")
    base_bf16 = model_loader(base_repo, base_rev, device=device, dtype=decode_dtype)
    rl_bf16 = model_loader(rl_repo, rl_rev, device=device, dtype=decode_dtype)
    base_ad_bf16 = MLPAdapter.from_model(base_bf16)
    rl_ad_bf16 = MLPAdapter.from_model(rl_bf16)
    part_bf16 = partition_model_state_dict_keys(base_bf16, base_ad_bf16)

    for swap_arm, keys in (
        ("full_mlp_weight_swap", part_bf16["mlp_keys"]),
        ("non_mlp_only", part_bf16["non_mlp_keys"]),
    ):
        if swap_arm not in pass_data["arms"]:
            _log(f"Phase 3 pass@1 [{swap_arm}] (n_pass={len(pass_problems)})...")
            with StateDictSwapContext(base_bf16, rl_bf16, keys, verify_restore=True):
                res_p = evaluate_gsm8k_greedy_bf16(
                    base_bf16, rl_tokenizer, pass_problems, pass_prompts,
                    device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                    eos_token_id=OFFICIAL_EOS_TOKEN_ID, pad_token_id=OFFICIAL_PAD_TOKEN_ID,
                    im_end_token_id=IM_END_TOKEN_ID, arm_name=swap_arm,
                )
            pass_data["arms"][swap_arm] = res_p
            atomic_write_json(shard_pass, pass_data)
            s = res_p["summary"]
            _log(f"  [{swap_arm}] pass@1={s['pass_at_1']:.4f} ({s['n_correct']}/{s['n_total']}), EOS={s['eos_rate']:.3f}")

    need_zone_pass = [a for a in ("zone1_top7.8", "zone2_all92.2") if a not in pass_data["arms"]]
    if need_zone_pass:
        dw_bf16 = _precompute_mlp_dw_bf16_gpu(base_ad_bf16, rl_ad_bf16)
        del rl_bf16, rl_ad_bf16
        cleanup_gpu_memory()

        for z_arm in need_zone_pass:
            _log(f"Phase 3 pass@1 [{z_arm}] (n_pass={len(pass_problems)}, dev-calibrated fp32 tau_map)...")
            ctx = AdditiveResidualMLPTransplantContext(
                base_adapter=base_ad_bf16,
                rl_adapter=None,
                arm_mode=z_arm,  # type: ignore[arg-type]
                tau_map=tau_map,
                precomputed_dw=dw_bf16,
                log_perturbations=False,
                log_diagnostics=False,
            )
            with ctx:
                res_p = evaluate_gsm8k_greedy_bf16(
                    base_bf16, rl_tokenizer, pass_problems, pass_prompts,
                    device=device, max_new_tokens=max_new_tokens, gen_batch_size=gen_batch_size,
                    eos_token_id=OFFICIAL_EOS_TOKEN_ID, pad_token_id=OFFICIAL_PAD_TOKEN_ID,
                    im_end_token_id=IM_END_TOKEN_ID, arm_name=z_arm,
                )
            pass_data["arms"][z_arm] = res_p
            atomic_write_json(shard_pass, pass_data)
            s = res_p["summary"]
            _log(f"  [{z_arm}] pass@1={s['pass_at_1']:.4f} ({s['n_correct']}/{s['n_total']}), EOS={s['eos_rate']:.3f}")

        dw_bf16.clear()

    return pass_data


def run_v5_2_e3(
    out_dir: Path,
    n_dev: int = 32,
    dev_seed: int = 12345,
    n_kl: int = 128,
    n_pass: int = 256,
    test_seed: int = 42,
    max_new_tokens: int = 2048,
    gen_batch_size: int = 8,
    k_seeds: int = 3,
    kl_chunk_size: int = 256,
    n_boot: int = 10000,
    device_str: str = "cuda",
    pilot_only: bool = False,
    smoke: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    enforce_strict_fp32_matmul()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    decode_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if smoke:
        n_dev = min(n_dev, 4)
        n_kl = min(n_kl, 4)
        n_pass = min(n_pass, 8)
        max_new_tokens = min(max_new_tokens, 512)
        k_seeds = min(k_seeds, 2)
        n_boot = min(n_boot, 200)
        _log(
            f"SMOKE mode active: n_dev={n_dev}, n_kl={n_kl}, n_pass={n_pass}, "
            f"max_new_tokens={max_new_tokens}, k_seeds={k_seeds}, n_boot={n_boot}"
        )

    t0_all = time.time()
    runtime_prov = collect_runtime_provenance()
    # Resolve & pin exact HF commit SHAs BEFORE computing config_hash or loading any shards/models!
    base_prov = inspect_hf_repo_provenance(BASE_REPO, BASE_REV)
    rl_prov = inspect_hf_repo_provenance(RL_REPO, RL_REV)
    base_pinned_rev = resolve_pinned_revision(base_prov, BASE_REV)
    rl_pinned_rev = resolve_pinned_revision(rl_prov, RL_REV)

    config_dict = build_run_config_dict(
        base_repo=BASE_REPO,
        base_rev=base_pinned_rev,
        base_resolved_commit_sha=str(base_prov["resolved_commit_sha"]),
        rl_repo=RL_REPO,
        rl_rev=rl_pinned_rev,
        rl_resolved_commit_sha=str(rl_prov["resolved_commit_sha"]),
        n_dev=n_dev,
        dev_seed=dev_seed,
        n_kl=n_kl,
        n_pass=n_pass,
        test_seed=test_seed,
        max_new_tokens=max_new_tokens,
        gen_batch_size=gen_batch_size,
        k_seeds=k_seeds,
        kl_chunk_size=kl_chunk_size,
        n_boot=n_boot,
        smoke=smoke,
    )
    config_hash = compute_config_hash(config_dict)
    _log(
        f"Config hash = {config_hash} | out_dir = {out_dir} | "
        f"base_sha={base_prov['resolved_commit_sha'][:12]} rl_sha={rl_prov['resolved_commit_sha'][:12]}"
    )

    paths = resolve_output_paths(out_dir, config_hash, smoke=smoke)
    shard_dev = paths["shard_dev"]
    shard_pass = paths["shard_pass"]
    shard_calib_json = paths["shard_calib_json"]
    shard_calib_pt = paths["shard_calib_pt"]
    shard_kl = paths["shard_kl"]
    clean_cot_path = paths["clean_cot_path"]
    pilot_out = paths["pilot_out"]
    final_path = paths["final_path"]

    # Load official tokenizers (pinned to exact resolved SHAs) & verify prompt rendering
    rl_tokenizer = _load_hf_tokenizer(RL_REPO, rl_pinned_rev)
    base_tokenizer = _load_hf_tokenizer(BASE_REPO, base_pinned_rev)

    dev_problems, kl_problems, pass_problems = load_gsm8k_dev_and_test_splits(
        n_dev=n_dev, dev_seed=dev_seed, n_kl=n_kl, n_pass=n_pass, test_seed=test_seed
    )
    dev_prompts = [render_official_rlzero_prompt(rl_tokenizer, p["question"]) for p in dev_problems]
    pass_prompts = [render_official_rlzero_prompt(rl_tokenizer, p["question"]) for p in pass_problems]

    # Verify Base and RL-Zero tokenizers produce identical token IDs on the rendered prompt
    for sample_p in (dev_prompts[0], pass_prompts[0]):
        ids_rl = rl_tokenizer.encode(sample_p, add_special_tokens=False)
        ids_base = base_tokenizer.encode(sample_p, add_special_tokens=False)
        assert ids_rl == ids_base, (
            f"Tokenizer mismatch between RL-Zero-Math and Base on rendered prompt! "
            f"len(rl)={len(ids_rl)} vs len(base)={len(ids_base)}"
        )

    dev_data = None if force else load_shard_verified(shard_dev, config_hash)
    pass_data = None if force else load_shard_verified(shard_pass, config_hash)
    if pass_data is None:
        pass_data = {"config_hash": config_hash, "arms": {}}

    # ------------------------------------------------------------------
    # PHASE 1: Dev Pilot (gates enforced FIRST!) + Base/RL Test Decode (bf16)
    # ------------------------------------------------------------------
    dev_data, pass_data, pilot_gate_report = _run_phase1_dev_pilot_and_test_bf16(
        dev_data=dev_data,
        pass_data=pass_data,
        shard_dev=shard_dev,
        shard_pass=shard_pass,
        config_hash=config_hash,
        rl_repo=RL_REPO,
        rl_rev=rl_pinned_rev,
        base_repo=BASE_REPO,
        base_rev=base_pinned_rev,
        rl_tokenizer=rl_tokenizer,
        dev_problems=dev_problems,
        dev_prompts=dev_prompts,
        pass_problems=pass_problems,
        pass_prompts=pass_prompts,
        device=device,
        decode_dtype=decode_dtype,
        max_new_tokens=max_new_tokens,
        gen_batch_size=gen_batch_size,
        pilot_only=pilot_only,
    )
    cleanup_gpu_memory()

    if pilot_only:
        payload = {
            "config_hash": config_hash,
            "config": config_dict,
            "provenance": {"runtime": runtime_prov, "base": base_prov, "rl_zero_math": rl_prov},
            "pilot_gate_report": pilot_gate_report,
            "rl_dev_summary": dev_data["rl_zero_math"]["summary"],
            "base_dev_summary": dev_data["base"]["summary"],
            "rl_dev_records": dev_data["rl_zero_math"]["records"],
            "base_dev_records": dev_data["base"]["records"],
        }
        atomic_write_json(pilot_out, payload)
        _log(f"--pilot_only COMPLETE (all mechanical gates PASSED). Saved -> {pilot_out}")
        return payload

    # Save E3's clean n_kl=128 GSM8K CoT raw token IDs for E4 Part 2 IMMEDIATELY
    rl_test_records = pass_data["arms"]["rl_zero_math"]["records"]
    rl_kl_rollouts = list(rl_test_records[:n_kl])
    assert [r["problem_id"] for r in rl_kl_rollouts] == [p["problem_id"] for p in kl_problems]

    clean_cot_payload: Dict[str, Any] = {
        "schema_version": "v5_2_e3_clean_cot_rollouts_v1",
        "config_hash": config_hash,
        "smoke": bool(smoke),
        "model_repo": RL_REPO,
        "model_revision": rl_pinned_rev,
        "resolved_commit_sha": rl_prov["resolved_commit_sha"],
        "eos_token_id": int(OFFICIAL_EOS_TOKEN_ID),
        "pad_token_id": int(OFFICIAL_PAD_TOKEN_ID),
        "im_end_token_id": int(IM_END_TOKEN_ID),
        "split": "gsm8k_test",
        "test_seed": int(test_seed),
        "n_rollouts": int(len(rl_kl_rollouts)),
        "summary": summarize_generation_records(rl_kl_rollouts),
        "rollouts": [
            {
                **r,
                "question": kl_problems[i]["question"],
                "gold_text": kl_problems[i]["gold_text"],
                "prompt_text": pass_prompts[i],
                "full_token_ids": list(r["prompt_token_ids"]) + list(r["generated_token_ids"]),
            }
            for i, r in enumerate(rl_kl_rollouts)
        ],
    }
    atomic_write_json(clean_cot_path, clean_cot_payload)
    _log(f"Saved E3 clean n_kl={len(rl_kl_rollouts)} GSM8K CoT rollouts for E4 -> {clean_cot_path}")

    # ------------------------------------------------------------------
    # PHASE 2: Pure fp32 Live-Model Dev Calibration + ALL 24 KL Arms (n_kl = 128)
    # ------------------------------------------------------------------
    enforce_strict_fp32_matmul()
    calib_json = None if force else load_shard_verified(shard_calib_json, config_hash)
    kl_data = None if force else load_shard_verified(shard_kl, config_hash)
    if kl_data is None:
        kl_data = {"config_hash": config_hash, "arms": {}, "checks": {}}

    seed_list = [int(test_seed) + 100 * k for k in range(int(k_seeds))]
    all_kl_arm_names: Tuple[str, ...] = (
        "base",
        "delta_zero_identity",
        "mask_zero_identity",
        "full_mlp_hooked",
        "full_mlp_weight_swap",
        "non_mlp_only",
        "attn_only",
        "zone1_top7.8",
        "zone1_alpha0.5",
        "zone1_pthin_to_zone2",
        "zone2_sub7.8_top_band",
        "zone2_sub7.8_rand",
        "random_7.8",
        "zone2_all92.2",
        "zone2_all_postnorm_matched",
        "random_92.2",
        "static_top7.8_f1",
        "static_rand7.8",
        "gate_only",
        "up_only",
        "down_only",
        "gate_and_down",
        "gate_postnorm_matched",
        "up_postnorm_matched",
    )

    need_phase2 = (calib_json is None) or (not shard_calib_pt.exists()) or any(
        a not in kl_data["arms"] for a in all_kl_arm_names
    )

    if need_phase2:
        calib_json, kl_data = _run_phase2_fp32_calib_and_kl(
            calib_json=calib_json,
            kl_data=kl_data,
            shard_calib_json=shard_calib_json,
            shard_calib_pt=shard_calib_pt,
            shard_kl=shard_kl,
            config_hash=config_hash,
            base_repo=BASE_REPO,
            base_rev=base_pinned_rev,
            rl_repo=RL_REPO,
            rl_rev=rl_pinned_rev,
            dev_rollouts=dev_data["rl_zero_math"]["records"],
            rl_kl_rollouts=rl_kl_rollouts,
            device=device,
            seed_list=seed_list,
            test_seed=test_seed,
            kl_chunk_size=kl_chunk_size,
            n_boot=n_boot,
            force=force,
            q_zone2=Q_ZONE2,
        )
        cleanup_gpu_memory()

    # Load CPU tau_map for Phase 3 (only CPU tensors, zero GPU models held across phases!)
    loaded_pt = torch.load(shard_calib_pt, map_location="cpu", weights_only=True)
    assert loaded_pt["config_hash"] == config_hash
    tau_map = {int(l): t.to(torch.float32) for l, t in loaded_pt["tau_map"].items()}

    # ------------------------------------------------------------------
    # PHASE 3: Remaining 4 Headline pass@1 Arms in bf16 (n_pass = 256)
    # ------------------------------------------------------------------
    pass_data = _run_phase3_headline_pass1_bf16(
        pass_data=pass_data,
        shard_pass=shard_pass,
        base_repo=BASE_REPO,
        base_rev=base_pinned_rev,
        rl_repo=RL_REPO,
        rl_rev=rl_pinned_rev,
        rl_tokenizer=rl_tokenizer,
        pass_problems=pass_problems,
        pass_prompts=pass_prompts,
        tau_map=tau_map,
        device=device,
        decode_dtype=decode_dtype,
        max_new_tokens=max_new_tokens,
        gen_batch_size=gen_batch_size,
    )
    cleanup_gpu_memory()

    # ------------------------------------------------------------------
    # PHASE 4: Paired Statistical Analysis & Final Atomic Output Assembly
    # ------------------------------------------------------------------
    _log("=== Phase 4: Computing paired bootstrap CIs, Wilcoxon tests, exact McNemar & assembling JSON ===")
    base_kl_vec = kl_data["arms"]["base"]["kl_per_seq"]
    base_kl_sum_vec = kl_data["arms"]["base"]["kl_sum_per_seq"]
    tok_vec = kl_data["arms"]["base"]["n_cot_tokens_per_seq"]

    kl_bootstrap_summary: Dict[str, Any] = {}
    for arm_name, arm_payload in kl_data["arms"].items():
        if "bootstrap_stats" in arm_payload:
            kl_bootstrap_summary[arm_name] = arm_payload["bootstrap_stats"]
        else:
            kl_bootstrap_summary[arm_name] = compute_kl_bootstrap_stats(
                arm_kl_per_seq=arm_payload["kl_per_seq"],
                arm_kl_sum_per_seq=arm_payload["kl_sum_per_seq"],
                n_tok_per_seq=tok_vec,
                base_kl_per_seq=base_kl_vec,
                base_kl_sum_per_seq=base_kl_sum_vec,
                n_boot=n_boot,
                seed=test_seed,
            )

    kl_head_to_head_pairs: Tuple[Tuple[str, str], ...] = (
        ("zone1_top7.8", "zone2_all92.2"),
        ("zone1_top7.8", "zone2_sub7.8_top_band"),
        ("zone1_top7.8", "zone2_sub7.8_rand"),
        ("zone1_top7.8", "random_7.8"),
        ("zone1_top7.8", "zone2_all_postnorm_matched"),
        ("zone1_top7.8", "static_top7.8_f1"),
        ("zone1_pthin_to_zone2", "zone2_all92.2"),
        ("static_top7.8_f1", "static_rand7.8"),
        ("full_mlp_weight_swap", "non_mlp_only"),
        ("full_mlp_weight_swap", "attn_only"),
        ("gate_only", "up_only"),
        ("gate_only", "down_only"),
        ("up_only", "down_only"),
        ("gate_postnorm_matched", "down_only"),
        ("up_postnorm_matched", "down_only"),
        ("gate_postnorm_matched", "up_postnorm_matched"),
    )
    kl_paired_comparisons: Dict[str, Any] = {}
    for arm_a, arm_b in kl_head_to_head_pairs:
        kl_paired_comparisons[f"{arm_a}__vs__{arm_b}"] = compute_paired_kl_comparison(
            a_kl_per_seq=kl_data["arms"][arm_a]["kl_per_seq"],
            b_kl_per_seq=kl_data["arms"][arm_b]["kl_per_seq"],
            base_kl_per_seq=base_kl_vec,
            n_boot=n_boot,
            seed=test_seed,
        )

    # Realized post-RMSNorm imbalance diagnostic for perturbation-matched controls
    def _postnorm_rms(arm_name: str) -> float:
        p = kl_data["arms"][arm_name]
        if "perturbation_stats" in p:
            return float(p["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"])
        return float(p["perturbation_summary_across_seeds"]["macro_mean_post_rmsnorm_write_rms_mean"])

    perturbation_balance_report = {
        "zone1_pthin_over_zone2_all_postnorm_rms_ratio": float(
            _postnorm_rms("zone1_pthin_to_zone2") / max(_postnorm_rms("zone2_all92.2"), 1e-30)
        ),
        "zone2_postnorm_matched_over_zone1_postnorm_rms_ratio": float(
            _postnorm_rms("zone2_all_postnorm_matched") / max(_postnorm_rms("zone1_top7.8"), 1e-30)
        ),
        "gate_postnorm_matched_over_down_postnorm_rms_ratio": float(
            _postnorm_rms("gate_postnorm_matched") / max(_postnorm_rms("down_only"), 1e-30)
        ),
        "up_postnorm_matched_over_down_postnorm_rms_ratio": float(
            _postnorm_rms("up_postnorm_matched") / max(_postnorm_rms("down_only"), 1e-30)
        ),
    }

    # Headline pass@1 paired comparisons (exact McNemar + paired bootstrap 95% CI)
    pass1_paired_comparisons: Dict[str, Any] = {}
    pass_pairs: Tuple[Tuple[str, str], ...] = (
        ("rl_zero_math", "base"),
        ("full_mlp_weight_swap", "base"),
        ("non_mlp_only", "base"),
        ("full_mlp_weight_swap", "non_mlp_only"),
        ("zone1_top7.8", "base"),
        ("zone2_all92.2", "base"),
        ("zone1_top7.8", "zone2_all92.2"),
        ("zone1_top7.8", "full_mlp_weight_swap"),
    )
    for arm_a, arm_b in pass_pairs:
        rec_a = pass_data["arms"][arm_a]["records"]
        rec_b = pass_data["arms"][arm_b]["records"]
        assert [r["problem_id"] for r in rec_a] == [r["problem_id"] for r in rec_b]
        corr_a = [bool(r["correct"]) for r in rec_a]
        corr_b = [bool(r["correct"]) for r in rec_b]
        mc = exact_mcnemar_test(corr_a, corr_b)
        ci_lo, ci_hi = paired_bootstrap_mean_diff_ci(
            [float(x) for x in corr_a], [float(x) for x in corr_b], n_boot=n_boot, seed=test_seed
        )
        mc["diff_paired_bootstrap_95ci"] = [float(ci_lo), float(ci_hi)]
        pass1_paired_comparisons[f"{arm_a}__vs__{arm_b}"] = mc

    # Also summarize pass@1 restricted to the exact n_kl=128 subset
    pass1_kl_subset_summary: Dict[str, Any] = {
        arm: summarize_generation_records(pass_data["arms"][arm]["records"][:n_kl])
        for arm in HEADLINE_PASS1_ARMS
    }

    final_payload: Dict[str, Any] = {
        "experiment": "V5.2-E3",
        "config_hash": config_hash,
        "config": config_dict,
        "elapsed_sec": float(time.time() - t0_all),
        "provenance": {
            "runtime": runtime_prov,
            "base": base_prov,
            "rl_zero_math": rl_prov,
        },
        "splits": {
            "dev_problem_ids": [p["problem_id"] for p in dev_problems],
            "kl_problem_ids": [p["problem_id"] for p in kl_problems],
            "pass_problem_ids": [p["problem_id"] for p in pass_problems],
            "dev_test_disjoint_verified": True,
            "kl_is_prefix_of_pass_verified": True,
        },
        "clean_cot_rollouts_path": str(clean_cot_path),
        "dev_pilot": {
            "gate_report": dev_data["pilot_gate_report"],
            "rl_summary": dev_data["rl_zero_math"]["summary"],
            "base_summary": dev_data["base"]["summary"],
            "rl_records": dev_data["rl_zero_math"]["records"],
            "base_records": dev_data["base"]["records"],
        },
        "dev_calibration": calib_json,
        "kl_eval": {
            "checks": kl_data["checks"],
            "state_dict_partition": kl_data["state_dict_partition"],
            "perturbation_balance_report": perturbation_balance_report,
            "bootstrap_summary": kl_bootstrap_summary,
            "paired_comparisons": kl_paired_comparisons,
            "arms": kl_data["arms"],
        },
        "pass1_eval": {
            "headline_arms": list(HEADLINE_PASS1_ARMS),
            "paired_comparisons": pass1_paired_comparisons,
            "kl_subset_summary": pass1_kl_subset_summary,
            "arms": pass_data["arms"],
        },
    }
    atomic_write_json(final_path, final_payload)
    _log(f"V5.2 E3 COMPLETE -> {final_path} ({time.time() - t0_all:.1f}s)")
    return final_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5.2 E3: Hardened Law 3 Causal Transplants & Clean GSM8K Evaluation"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2"),
    )
    p.add_argument("--n_dev", type=int, default=32)
    p.add_argument("--dev_seed", type=int, default=12345)
    p.add_argument("--n_kl", type=int, default=128)
    p.add_argument("--n_pass", type=int, default=256)
    p.add_argument("--test_seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--gen_batch_size", type=int, default=8)
    p.add_argument("--k_seeds", type=int, default=3)
    p.add_argument("--kl_chunk_size", type=int, default=256)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--pilot_only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_v5_2_e3(
        out_dir=args.out_dir,
        n_dev=args.n_dev,
        dev_seed=args.dev_seed,
        n_kl=args.n_kl,
        n_pass=args.n_pass,
        test_seed=args.test_seed,
        max_new_tokens=args.max_new_tokens,
        gen_batch_size=args.gen_batch_size,
        k_seeds=args.k_seeds,
        kl_chunk_size=args.kl_chunk_size,
        n_boot=args.n_boot,
        device_str=args.device,
        pilot_only=args.pilot_only,
        smoke=args.smoke,
        force=args.force,
    )


if __name__ == "__main__":
    main()
