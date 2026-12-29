"""V5.2 E4: Hardened C3 (Native Dtype Audit, Fast Gram SVD, & K=10 bf16-Rounded Nulls)
         + Hardened C4 (Pure fp32 4-Estimator Exact Single-Token Fisher on WikiText & GSM8K CoT).

Audit Gate 0 compliant implementation covering both E4 components:

  Part 1 (`C3-Hardened` — `--run_part1`):
    - Covers all 9 post-training transitions across L=[4, 12, 20, 28] x {gate_proj, up_proj, down_proj}:
        * OLMo-2-1124-7B (5 transitions):
            stage1->base, base->sft, sft->dpo, dpo->rlvr, base->rlvr
        * OLMo-3-7B (4 transitions):
            base->sft (Olmo-3-1025-7B -> Olmo-3-7B-Think-SFT),
            sft->dpo  (Olmo-3-7B-Think-SFT -> Olmo-3-7B-Think-DPO),
            dpo->rlvr (Olmo-3-7B-Think-DPO -> Olmo-3-7B-Think),
            base->rl_zero_math (Olmo-3-1025-7B -> Olmo-3.1-7B-RL-Zero-Math)
    - Inspects raw safetensors / checkpoint parameter dtype BEFORE casting (`F32` vs `BF16`).
      Skips bf16 ULP/rounding nulls on `F32->F32`; explicitly flags `F32->BF16` casts;
      runs full bf16 ULP forensics + Models A/B/C on all `BF16->BF16` transitions.
    - Exact fp64 BOTH geodesic (`2 * arcsin(chord / 2)`) and chordal angles on every transition.
    - Fast Gram-matrix spectral decomposition (`eigh` on 4096x4096 strictly in `torch.float64`
      with cutoff `s_k > max(1e-10, 1e-6 * s_max)`) recovering exact singular values & top-16
      neuron-axis singular vectors without fp32 roundoff modes.
    - Four null checks (K=10 draws each; reports mean, SD, [min, max] — never 95% MC percentiles):
        0. Continuous per-neuron norm-matched isotropic null (K=10: kinematics + fp64 Gram spectra)
        1. Model A — Global isotropic bf16-rounded null (25-step adaptive bisection, K=10)
        2. Model B — Per-neuron norm-matched bf16-rounded null (vectorized 25-step bisection, K=10)
        3. Model C — Low-rank bf16 rank-inflation check (r in {16, 64, round(PR_obs)})
    - Transparent kurtosis reporting: `median_of_matrix_median_kurtosis`,
      `mean_of_matrix_median_kurtosis`, `mean_of_matrix_mean_kurtosis`,
      `n_matrices_median_kurt_lt_3` (/12), and all 12 `(layer, proj)` entries.

  Part 2 (`C4-Hardened` — `--run_part2`):
    - Pure `torch.float32` (`allow_tf32=False`) on `allenai/Olmo-3-1025-7B` (`main`) with
      non-reentrant activation checkpointing (`use_reentrant=False`) and `requires_grad=True`
      ONLY on probe MLPs `L=[4, 12, 20, 28]`.
    - Dual corpora: (a) WikiText-103 (`128 x 192` unpadded, `assert pad_count == 0`), and
      (b) E3 clean GSM8K CoT (`64` sequences from `--cot_rollouts_path`, scoring completion
      tokens ONLY, capping individual sequences at `max_cot_len=1024` and logging `n_capped_seqs`).
    - All 4 cleanly named estimators (strict `B=1`, sequence-parity disjoint split halves):
        1. `F_exact_tok` (PRIMARY): prefix-sliced `B=1` single-token NLL backward projecting
           `lm_head` only at final hidden state (`M=256` WikiText / `M=128` GSM8K CoT).
        2. `F_true_sampled_tok`: identical prefix-sliced `B=1` backward with model-sampled
           target y_tilde ~ Categorical(softmax(logits)) (`M=128` WikiText / `M=64` GSM8K CoT).
        3. `F_pos_local_diag` (Diagnostic): full-sequence `B=1` `reduction="sum"` single-GEMM
           `(G_y^2)^T @ (X^2)` via checkpoint-safe hooks + cross-estimator Spearman vs `F_exact_tok`.
        4. `F_seq_mean` (V5.1 Reconciliation): full-sequence `B=1` `reduction="mean"` squared grad.
    - Split-half reliability (`r_half`, Spearman-Brown `r_SB`), within-layer `layer_macro_means`,
      `pooled` (44,032 neurons), and parameterwise `Spearman(F_ij, DeltaW_ij^2)` overall AND
      stratified by `|W_A|` bf16 exponent bin (`2^e <= |W_A| < 2^(e+1)`) vs `Model A` bf16 null!

Outputs atomically to `<out_dir>/v5_2_e4_bf16_null_and_fp32_fisher.json` with strict 16-hex
SHA-256 `config_hash` shard provenance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from scipy.stats import t as student_t

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    StageSpec,
    compute_etok_stratification,
    compute_fisher_valley_metrics,
    compute_neuron_f1_and_quantiles,
    evict_hf_repo_cache,
    extract_mlp_weights_cpu,
    release_model,
)
from studies.clean_neuron_evolution.v5_physics.v5_1_empirical_fisher_check import (
    compute_activation_stats_fp32,
    compute_log_log_fit,
    compute_per_neuron_dw2_fp32,
    compute_pi_loc,
    compute_spearman_safe,
    compute_top_frac_jaccard,
    enable_probe_mlp_grads_only,
)

# ---------------------------------------------------------------------------
# Global Constants & Verified Lineage Specifications
# ---------------------------------------------------------------------------

PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
PROJECTIONS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
PHI_INV_075: float = 0.6744897501960817
DEFAULT_SEQ_LEN: int = 192
DEFAULT_TOP_K_SV: int = 16
DEFAULT_K_NULL: int = 10
DEFAULT_BISECT_STEPS: int = 25
DEFAULT_MAX_COT_LEN: int = 1024
DEFAULT_TOP_FRAC_PI_LOC: float = 0.08
KURTOSIS_THRESHOLD_NOTE: str = (
    "Gaussian excess kurtosis is 0.0; <3 is a mild-heavy-tail threshold, NOT Gaussianity."
)

OLMO2_STAGES: Tuple[StageSpec, ...] = (
    StageSpec("stage1", "allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B", parent=None),
    StageSpec("base", "allenai/OLMo-2-1124-7B", "main", parent="stage1"),
    StageSpec("sft", "allenai/OLMo-2-1124-7B-SFT", "main", parent="base"),
    StageSpec("dpo", "allenai/OLMo-2-1124-7B-DPO", "main", parent="sft"),
    StageSpec("rlvr", "allenai/OLMo-2-1124-7B-Instruct", "main", parent="dpo"),
)

OLMO2_TRANSITIONS: Tuple[Tuple[str, str], ...] = (
    ("stage1", "base"),
    ("base", "sft"),
    ("sft", "dpo"),
    ("dpo", "rlvr"),
    ("base", "rlvr"),
)

OLMO3_STAGES: Tuple[StageSpec, ...] = (
    StageSpec("base", "allenai/Olmo-3-1025-7B", "main", parent=None),
    StageSpec("sft", "allenai/Olmo-3-7B-Think-SFT", "main", parent="base"),
    StageSpec("dpo", "allenai/Olmo-3-7B-Think-DPO", "main", parent="sft"),
    StageSpec("rlvr", "allenai/Olmo-3-7B-Think", "main", parent="dpo"),
    StageSpec("rl_zero_math", "allenai/Olmo-3.1-7B-RL-Zero-Math", "main", parent="base"),
)

OLMO3_TRANSITIONS: Tuple[Tuple[str, str], ...] = (
    ("base", "sft"),
    ("sft", "dpo"),
    ("dpo", "rlvr"),
    ("base", "rl_zero_math"),
)

LINEAGE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "olmo2": {
        "display_name": "OLMo-2-1124-7B",
        "stages": OLMO2_STAGES,
        "transitions": OLMO2_TRANSITIONS,
        "anchor_stage": "stage1",
    },
    "olmo3": {
        "display_name": "OLMo-3-7B",
        "stages": OLMO3_STAGES,
        "transitions": OLMO3_TRANSITIONS,
        "anchor_stage": "base",
    },
}


@dataclass(frozen=True)
class SeqSpec:
    """Single unpadded sequence for strict B=1 Fisher estimation.

    Valid target token indices are `s in range(completion_start, len(token_ids))`.
    Token `token_ids[s]` is predicted from prefix `token_ids[:s]` via logits at `s - 1`.
    """
    seq_id: int
    token_ids: Tuple[int, ...]
    completion_start: int  # 1 for WikiText (all next-token targets); len(prompt_ids) for CoT


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E4] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Global Precision, Provenance, Config-Hash Sharding, & Safe Serialization
# ---------------------------------------------------------------------------

def enforce_fp32_precision() -> None:
    """Disable TF32 globally and enforce full IEEE fp32 matmul precision."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Deterministic 16-hex SHA-256 hash of a canonicalized config dict."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_file_sha256(path: Path) -> str:
    """Compute exact 64-hex SHA-256 content digest of a file's raw bytes."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found for SHA-256 hashing: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_hf_commit_sha(repo_id: str, revision: str) -> str:
    """Resolve a HuggingFace branch/tag/revision to an immutable commit SHA."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(repo_id=repo_id, revision=revision)
    sha = str(getattr(info, "sha", "") or "")
    if not sha:
        raise RuntimeError(f"Failed to resolve HF commit SHA for {repo_id}@{revision}")
    return sha


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None and numpy/Path types to JSON-native."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    return obj


def _get_git_head() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return None


def collect_provenance() -> Dict[str, Any]:
    """Collect runtime & repo provenance per V5.2 Section 0."""
    try:
        import transformers
        tf_ver: Optional[str] = str(transformers.__version__)
    except Exception:
        tf_ver = None
    try:
        import safetensors
        st_ver: Optional[str] = str(safetensors.__version__)
    except Exception:
        st_ver = None

    gpu_name = "cpu"
    cuda_ver: Optional[str] = None
    if torch.cuda.is_available():
        try:
            gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            gpu_name = "cuda"
        cuda_ver = str(torch.version.cuda)

    return {
        "git_commit": _get_git_head(),
        "torch_version": str(torch.__version__),
        "transformers_version": tf_ver,
        "safetensors_version": st_ver,
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "gpu_model": gpu_name,
        "cuda_version": cuda_ver,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def save_verified_json_shard(path: Path, payload: Dict[str, Any], config_hash: str) -> Path:
    wrapped = dict(payload)
    wrapped["config_hash"] = str(config_hash)
    return atomic_write_json(path, sanitize_for_strict_json(wrapped))


def load_verified_json_shard(path: Path, expected_config_hash: str) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    got = data.get("config_hash")
    if got != expected_config_hash:
        raise ValueError(
            f"Config-hash mismatch on JSON shard {path}: expected {expected_config_hash!r}, got {got!r}"
        )
    return data


def save_verified_pt_shard(path: Path, payload: Dict[str, Any], config_hash: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = dict(payload)
    wrapped["config_hash"] = str(config_hash)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(wrapped, tmp_path)
    os.replace(tmp_path, path)
    return path


def load_verified_pt_shard(path: Path, expected_config_hash: str) -> Dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    got = data.get("config_hash") if isinstance(data, dict) else None
    if got != expected_config_hash:
        raise ValueError(
            f"Config-hash mismatch on PT shard {path}: expected {expected_config_hash!r}, got {got!r}"
        )
    return data


def summarize_k_draws(
    values: Sequence[Optional[float]],
    include_draws: bool = False,
) -> Dict[str, Any]:
    """Summarize K null draws with mean, sample SD, [min, max] (NEVER 95% MC percentiles from K=10)."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        out: Dict[str, Any] = {"k": 0, "mean": None, "sd": None, "min": None, "max": None}
        if include_draws:
            out["draws"] = []
        return out
    arr = np.asarray(clean, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    out = {
        "k": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if include_draws:
        out["draws"] = [float(x) for x in arr]
    return out


# ---------------------------------------------------------------------------
# Native Safetensors Header Dtype Inspection & Dtype Transition Classification
# ---------------------------------------------------------------------------

_TORCH_DTYPE_TO_ST: Dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float64: "F64",
}


def inspect_safetensors_header_dtypes(
    path: Path,
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Read raw safetensors JSON header bytes directly and extract native parameter dtypes BEFORE casting.

    Safetensors binary format:
      [0:8]   little-endian uint64 header_len
      [8:8+header_len] UTF-8 JSON mapping tensor_name -> {"dtype": "F32"|"BF16"|..., "shape": ..., ...}
    """
    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(header_bytes.decode("utf-8"))

    if keys is None:
        return {
            k: str(v["dtype"]).upper()
            for k, v in header.items()
            if k != "__metadata__" and isinstance(v, dict) and "dtype" in v
        }
    out: Dict[str, str] = {}
    for k in keys:
        if k in header and isinstance(header[k], dict) and "dtype" in header[k]:
            out[k] = str(header[k]["dtype"]).upper()
    return out


def canonicalize_stage_dtype(per_tensor_dtypes: Mapping[str, str]) -> str:
    uniq = sorted({str(v).upper() for v in per_tensor_dtypes.values()})
    if not uniq:
        return "UNKNOWN"
    if len(uniq) == 1:
        return uniq[0]
    return "MIXED(" + ",".join(uniq) + ")"


def classify_dtype_transition(native_dtype_a: str, native_dtype_b: str) -> Dict[str, Any]:
    """Classify a transition's native checkpoint dtype pair and determine bf16 forensics policy."""
    da = str(native_dtype_a).upper()
    db = str(native_dtype_b).upper()
    label = f"{da}->{db}"
    is_bf16_to_bf16 = (da == "BF16" and db == "BF16")
    is_f32_to_f32 = (da == "F32" and db == "F32")
    is_f32_to_bf16 = (da == "F32" and db == "BF16")
    is_dtype_cast = (da != db)

    if is_bf16_to_bf16:
        skip_reason = None
        note = "BF16->BF16 transition: full bf16 ULP forensics and bf16-rounded nulls enabled."
    elif is_f32_to_f32:
        skip_reason = "F32->F32 transition: weights are native float32, not bf16-quantized."
        note = skip_reason
    elif is_f32_to_bf16:
        skip_reason = (
            "F32->BF16 dtype-cast transition: W_A is native float32 while W_B is native bfloat16; "
            "Delta W mixes optimization updates with F32->BF16 cast quantization, so BF16->BF16 ULP "
            "step forensics and bf16-lattice nulls are skipped and cast residual is logged explicitly."
        )
        note = skip_reason
    else:
        skip_reason = f"Non-BF16->BF16 transition ({label}): bf16 ULP/rounding nulls skipped."
        note = skip_reason

    return {
        "native_dtype_a": da,
        "native_dtype_b": db,
        "native_dtype_transition": label,
        "is_bf16_to_bf16": is_bf16_to_bf16,
        "is_f32_to_f32": is_f32_to_f32,
        "is_f32_to_bf16_cast": is_f32_to_bf16,
        "is_dtype_cast_transition": is_dtype_cast,
        "bf16_forensics_applicable": is_bf16_to_bf16,
        "bf16_forensics_skip_reason": skip_reason,
        "dtype_policy_note": note,
    }


def _probe_tensor_keys(probe_layers: Sequence[int]) -> List[Tuple[int, str, str]]:
    keys: List[Tuple[int, str, str]] = []
    for l in probe_layers:
        li = int(l)
        for p in PROJECTIONS:
            keys.append((li, p, f"model.layers.{li}.mlp.{p}.weight"))
    return keys


def inspect_and_extract_probe_weights_hf(
    repo_id: str,
    revision: str,
    probe_layers: Sequence[int],
    resolved_sha: Optional[str] = None,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
    """Inspect exact native safetensors/checkpoint dtypes BEFORE casting and extract probe MLP weights in fp32.

    Uses targeted safetensors shard downloads whenever available (fast + inspects raw file headers),
    falling back to `AutoModelForCausalLM.from_pretrained(..., torch_dtype="auto")` if needed.
    When `resolved_sha` is provided, pins all metadata queries and weight downloads strictly to that SHA.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    query_rev = str(resolved_sha) if resolved_sha is not None else str(revision)
    info = api.model_info(repo_id=repo_id, revision=query_rev)
    pinned_sha = str(resolved_sha) if resolved_sha is not None else str(info.sha)
    if not pinned_sha:
        raise RuntimeError(f"Failed to pin HF commit SHA for {repo_id}@{revision}")
    sibling_files = {s.rfilename for s in (info.siblings or [])}
    key_specs = _probe_tensor_keys(probe_layers)
    wanted_keys = [k for _, _, k in key_specs]

    per_tensor_dtypes: Dict[str, str] = {}
    weights_cpu: Dict[int, Dict[str, torch.Tensor]] = {int(l): {} for l in probe_layers}
    extraction_source = "unknown"

    # Fast path 1: Sharded safetensors via model.safetensors.index.json
    if "model.safetensors.index.json" in sibling_files:
        from safetensors import safe_open

        index_path = Path(
            hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", revision=pinned_sha)
        )
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index_data.get("weight_map", {})
        if all(k in weight_map for k in wanted_keys):
            shard_to_specs: Dict[str, List[Tuple[int, str, str]]] = {}
            for li, p, k in key_specs:
                shard_to_specs.setdefault(weight_map[k], []).append((li, p, k))

            for shard_file, specs in sorted(shard_to_specs.items()):
                shard_path = Path(
                    hf_hub_download(repo_id=repo_id, filename=shard_file, revision=pinned_sha)
                )
                shard_keys = [k for _, _, k in specs]
                hdr_dtypes = inspect_safetensors_header_dtypes(shard_path, keys=shard_keys)
                per_tensor_dtypes.update(hdr_dtypes)
                with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                    for li, p, k in specs:
                        raw_t = sf.get_tensor(k)
                        if k not in per_tensor_dtypes:
                            per_tensor_dtypes[k] = _TORCH_DTYPE_TO_ST.get(raw_t.dtype, str(raw_t.dtype))
                        weights_cpu[li][p] = raw_t.to(dtype=torch.float32).clone()
            extraction_source = "safetensors_sharded_index"

    # Fast path 2: Single model.safetensors
    if extraction_source == "unknown" and "model.safetensors" in sibling_files:
        from safetensors import safe_open

        st_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors", revision=pinned_sha))
        hdr_dtypes = inspect_safetensors_header_dtypes(st_path, keys=wanted_keys)
        if all(k in hdr_dtypes for k in wanted_keys):
            per_tensor_dtypes.update(hdr_dtypes)
            with safe_open(str(st_path), framework="pt", device="cpu") as sf:
                for li, p, k in key_specs:
                    weights_cpu[li][p] = sf.get_tensor(k).to(dtype=torch.float32).clone()
            extraction_source = "safetensors_single"

    # Fallback: AutoModelForCausalLM with torch_dtype="auto" on CPU to read native dtype before fp32 cast
    if extraction_source == "unknown":
        from transformers import AutoModelForCausalLM

        _log(f"Fallback full CPU load (torch_dtype='auto') for {repo_id} @ {pinned_sha}...")
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            revision=pinned_sha,
            torch_dtype="auto",
            device_map="cpu",
        )
        adapter = MLPAdapter.from_model(model)
        for li, p, k in key_specs:
            raw_param = getattr(adapter.layers[li].mlp, p).weight.detach()
            per_tensor_dtypes[k] = _TORCH_DTYPE_TO_ST.get(raw_param.dtype, str(raw_param.dtype))
            weights_cpu[li][p] = raw_param.to(device="cpu", dtype=torch.float32).clone()
        release_model(model)
        extraction_source = "transformers_auto_fallback"

    meta = {
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit_sha": pinned_sha,
        "native_dtype": canonicalize_stage_dtype(per_tensor_dtypes),
        "per_tensor_native_dtypes": per_tensor_dtypes,
        "extraction_source": extraction_source,
    }
    return weights_cpu, meta


# ---------------------------------------------------------------------------
# Part 1 Pure Math: Exact Spearman, bf16 ULP Forensics, Kinematics, Gram SVD, Nulls
# ---------------------------------------------------------------------------

def _double_mid_ranks_int64(v: torch.Tensor) -> torch.Tensor:
    """Exact 2 * mid_rank in int64 via double stable argsort (immune to fp32 2^24 limit).

    For a tie group of size m occupying ascending 1-based positions [r, r+m-1],
    stable argsort(-v) places the same elements in the same left-to-right order at
    descending 1-based positions [N-(r+m-1)+1 .. N-r+1], so (N+1) - pos_desc yields
    [r+m-1 .. r]. Sum of ascending + reversed-descending == 2*r + m - 1 = 2 * mid_rank.
    """
    n = int(v.numel())
    dev = v.device
    arange = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
    order_asc = torch.argsort(v, stable=True)
    order_desc = torch.argsort(-v, stable=True)
    r_sum = torch.empty(n, dtype=torch.int64, device=dev)
    r_sum.scatter_(0, order_asc, arange)
    r_desc = torch.empty(n, dtype=torch.int64, device=dev)
    r_desc.scatter_(0, order_desc, (n + 1) - arange)
    r_sum.add_(r_desc)
    del order_asc, order_desc, r_desc, arange
    return r_sum


def _spearman_from_centered_ranks(
    dx: torch.Tensor,
    var_x: float,
    dy: torch.Tensor,
    var_y: float,
    n: int,
) -> Dict[str, Any]:
    if n < 2 or var_x <= 0.0 or var_y <= 0.0:
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(n)}
    cov_xy = float(torch.dot(dx, dy).item())
    rho = max(-1.0, min(1.0, cov_xy / math.sqrt(var_x * var_y)))
    if n <= 2:
        pval = 1.0
    elif abs(rho) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(rho) * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-30))
        pval = float(2.0 * student_t.sf(t_stat, df=n - 2))
        if not math.isfinite(pval):
            pval = 0.0
    return {"rho": float(rho), "pval": float(pval), "n_valid": int(n)}


@dataclass
class PrecomputedSpearmanRanks:
    """Cached exact tie-averaged centered ranks (`2 * mid_rank - (n + 1)`) in fp64."""
    n: int
    dx: Optional[torch.Tensor]
    var_x: float
    is_constant: bool
    all_finite: bool
    raw_flat: torch.Tensor


def precompute_spearman_ranks_torch(x: torch.Tensor) -> PrecomputedSpearmanRanks:
    """Precompute exact centered mid-ranks for an invariant tensor `x` outside null-draw loops."""
    xf = x.detach().reshape(-1)
    if xf.dtype not in (torch.float32, torch.float64):
        xf = xf.to(torch.float32)
    xf = xf + 0.0  # normalize -0.0 -> +0.0
    n = int(xf.numel())
    all_finite = bool(torch.isfinite(xf).all().item())
    if (not all_finite) or n < 2:
        return PrecomputedSpearmanRanks(
            n=n, dx=None, var_x=0.0, is_constant=True, all_finite=all_finite, raw_flat=xf
        )
    if bool((xf.max() == xf.min()).item()):
        return PrecomputedSpearmanRanks(
            n=n, dx=None, var_x=0.0, is_constant=True, all_finite=True, raw_flat=xf
        )
    rx2 = _double_mid_ranks_int64(xf)
    dx = rx2.to(torch.float64) - float(n + 1)
    del rx2
    var_x = float(torch.dot(dx, dx).item())
    if var_x <= 0.0:
        return PrecomputedSpearmanRanks(
            n=n, dx=None, var_x=0.0, is_constant=True, all_finite=True, raw_flat=xf
        )
    return PrecomputedSpearmanRanks(
        n=n, dx=dx, var_x=var_x, is_constant=False, all_finite=True, raw_flat=xf
    )


def compute_spearman_with_precomputed_x(
    x_cache: PrecomputedSpearmanRanks,
    y: torch.Tensor,
) -> Dict[str, Any]:
    """Exact tie-averaged Spearman reusing precomputed ranks for invariant `x`."""
    yf = y.detach().reshape(-1)
    if yf.numel() != x_cache.n:
        raise ValueError(f"Length mismatch: {x_cache.n} vs {yf.numel()}")
    if (not x_cache.all_finite) or (not bool(torch.isfinite(yf).all().item())):
        return compute_spearman_exact_torch(x_cache.raw_flat, yf)
    if x_cache.is_constant or x_cache.dx is None or x_cache.n < 2:
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(x_cache.n)}
    if yf.dtype not in (torch.float32, torch.float64):
        yf = yf.to(torch.float32)
    yf = yf + 0.0
    if bool((yf.max() == yf.min()).item()):
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(x_cache.n)}
    ry2 = _double_mid_ranks_int64(yf)
    dy = ry2.to(torch.float64) - float(x_cache.n + 1)
    del ry2
    var_y = float(torch.dot(dy, dy).item())
    return _spearman_from_centered_ranks(x_cache.dx, x_cache.var_x, dy, var_y, x_cache.n)


def compute_spearman_exact_torch(
    x: torch.Tensor,
    y: torch.Tensor,
) -> Dict[str, Any]:
    """Exact tie-averaged Spearman rank correlation on CPU or GPU.

    Uses double stable argsort (forward + backward) accumulated in `int64` (`2 * mid_rank`,
    immune to the fp32 2^24 integer limit on 45M-element matrices!) and `fp64` covariance,
    matching `scipy.stats.spearmanr` to ~1e-12 while running ~200x faster on GPU.
    """
    xf = x.detach().reshape(-1)
    yf = y.detach().reshape(-1)
    if xf.numel() != yf.numel():
        raise ValueError(f"Length mismatch: {xf.numel()} vs {yf.numel()}")

    valid = torch.isfinite(xf) & torch.isfinite(yf)
    if not bool(valid.all().item()):
        xf = xf[valid]
        yf = yf[valid]

    n = int(xf.numel())
    if n < 2:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}

    # Normalize -0.0 -> +0.0 and stay in fp32/fp64 for sorting
    if xf.dtype not in (torch.float32, torch.float64):
        xf = xf.to(torch.float32)
    if yf.dtype not in (torch.float32, torch.float64):
        yf = yf.to(torch.float32)
    xf = xf + 0.0
    yf = yf + 0.0

    # Constant-vector check
    if bool((xf.max() == xf.min()).item()) or bool((yf.max() == yf.min()).item()):
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}

    rx2 = _double_mid_ranks_int64(xf)
    ry2 = _double_mid_ranks_int64(yf)

    # Exact mean of 2 * mid_rank is strictly (n + 1)
    mean2 = float(n + 1)
    dx = rx2.to(torch.float64) - mean2
    dy = ry2.to(torch.float64) - mean2
    del rx2, ry2

    var_x = float(torch.dot(dx, dx).item())
    var_y = float(torch.dot(dy, dy).item())
    return _spearman_from_centered_ranks(dx, var_x, dy, var_y, n)


@dataclass
class PrecomputedF1ValleyCache:
    """Cached F1 sort partition & centered ranks for fast repeated Pi_loc / Spearman across K null draws."""
    n: int
    k_top: int
    top_idx: np.ndarray
    bot_idx: np.ndarray
    f1_ranks_centered: Optional[np.ndarray]
    f1_rank_var: float
    is_constant: bool


def precompute_f1_valley_cache(
    base_f1: np.ndarray,
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
) -> PrecomputedF1ValleyCache:
    """Precompute invariant F1 top/bottom indices and mid-ranks ONCE outside null-draw loops."""
    f1 = np.asarray(base_f1, dtype=np.float64).reshape(-1)
    if f1.size < 2:
        raise ValueError(f"Expected 1D F1 array of length >= 2, got {f1.shape}")
    if not (0.0 < top_frac < 1.0):
        raise ValueError(f"top_frac must be in (0, 1), got {top_frac}")

    n = int(f1.size)
    k_top = max(1, min(n - 1, int(round(top_frac * n))))
    order = np.argsort(f1)
    bot_idx = order[: n - k_top]
    top_idx = order[n - k_top :]

    if np.std(f1) < 1e-15:
        return PrecomputedF1ValleyCache(
            n=n, k_top=k_top, top_idx=top_idx, bot_idx=bot_idx,
            f1_ranks_centered=None, f1_rank_var=0.0, is_constant=True,
        )
    r_f1 = rankdata(f1, method="average").astype(np.float64)
    r_f1_c = r_f1 - float(np.mean(r_f1))
    var_f1 = float(np.dot(r_f1_c, r_f1_c))
    return PrecomputedF1ValleyCache(
        n=n, k_top=k_top, top_idx=top_idx, bot_idx=bot_idx,
        f1_ranks_centered=r_f1_c, f1_rank_var=var_f1, is_constant=(var_f1 <= 0.0),
    )


def compute_fisher_valley_metrics_cached(
    f1_cache: PrecomputedF1ValleyCache,
    delta_w_sq_norms: np.ndarray,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Compute Pi_loc and Spearman(F1, ||Delta w_j||^2) reusing cached F1 order and ranks."""
    dw2 = np.asarray(delta_w_sq_norms, dtype=np.float64).reshape(-1)
    if dw2.size != f1_cache.n:
        raise ValueError(f"Length mismatch: dw2={dw2.size} vs f1_cache={f1_cache.n}")

    mean_top = float(np.mean(dw2[f1_cache.top_idx]))
    mean_bot = float(np.mean(dw2[f1_cache.bot_idx]))
    med_top = float(np.median(dw2[f1_cache.top_idx]))
    med_bot = float(np.median(dw2[f1_cache.bot_idx]))

    pi_loc = float(mean_top / max(mean_bot, eps))
    pi_loc_median = float(med_top / max(med_bot, eps))

    if f1_cache.is_constant or f1_cache.f1_ranks_centered is None or np.std(dw2) < 1e-15:
        rho, pval = 0.0, 1.0
    else:
        r_dw = rankdata(dw2, method="average").astype(np.float64)
        r_dw_c = r_dw - float(np.mean(r_dw))
        var_dw = float(np.dot(r_dw_c, r_dw_c))
        if var_dw <= 0.0:
            rho, pval = 0.0, 1.0
        else:
            cov = float(np.dot(f1_cache.f1_ranks_centered, r_dw_c))
            rho = max(-1.0, min(1.0, cov / math.sqrt(f1_cache.f1_rank_var * var_dw)))
            if f1_cache.n <= 2:
                pval = 1.0
            elif abs(rho) >= 1.0 - 1e-15:
                pval = 0.0
            else:
                t_stat = abs(rho) * math.sqrt((f1_cache.n - 2.0) / max(1.0 - rho * rho, 1e-30))
                pval = float(2.0 * student_t.sf(t_stat, df=f1_cache.n - 2))
                if not math.isfinite(pval):
                    pval = 0.0

    return {
        "pi_loc": pi_loc,
        "pi_loc_median": pi_loc_median,
        "mean_dw2_top8": mean_top,
        "mean_dw2_bot92": mean_bot,
        "spearman_f1_dw2": float(rho),
        "spearman_pval": float(pval),
        "n_neurons": int(f1_cache.n),
        "n_top": int(f1_cache.k_top),
    }


def bf16_ordered_int(w: torch.Tensor) -> torch.Tensor:
    """Bijective monotonic mapping from finite bfloat16 bit patterns to signed int32 order.

    +0.0 and -0.0 both map to 0; adjacent representable bf16 values differ by exactly 1,
    including across powers of two and across zero (subnormals).
    """
    w_bf16 = w.detach().to(torch.bfloat16)
    bits = w_bf16.view(torch.int16).to(torch.int32) & 0xFFFF
    is_neg = (bits & 0x8000) != 0
    mag = bits & 0x7FFF
    return torch.where(is_neg, -mag, mag)


def bf16_ulp_magnitude_fp32(w: torch.Tensor) -> torch.Tensor:
    """Exact fp32 magnitude of 1 bf16 ULP at |w| (spacing to next representable bf16 away from 0).

    For normal bf16 numbers in [2^e, 2^(e+1)), ULP = 2^(e-7).
    For subnormals and 0.0, ULP = 2^(-133) (smallest positive bf16 subnormal).
    """
    w_abs = w.detach().to(torch.bfloat16).abs()
    pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16, device=w_abs.device)
    nxt = torch.nextafter(w_abs, pos_inf)
    return (nxt.to(torch.float32) - w_abs.to(torch.float32)).clamp_min(2.0 ** -133)


def compute_bf16_ulp_forensics(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
) -> Dict[str, Any]:
    """Exact bit-level bf16 ULP forensics for a BF16->BF16 weight transition."""
    wa32 = w_a.detach().to(torch.float32)
    wb32 = w_b.detach().to(torch.float32)
    if wa32.shape != wb32.shape:
        raise ValueError(f"Shape mismatch: {tuple(wa32.shape)} vs {tuple(wb32.shape)}")

    wa_rt = wa32.to(torch.bfloat16).to(torch.float32)
    wb_rt = wb32.to(torch.bfloat16).to(torch.float32)
    rt_err_a = float((wa32 - wa_rt).abs().max().item())
    rt_err_b = float((wb32 - wb_rt).abs().max().item())

    ord_a = bf16_ordered_int(wa32)
    ord_b = bf16_ordered_int(wb32)
    ulp_steps = (ord_b - ord_a).abs()  # exact integer ULP steps

    n_total = int(ulp_steps.numel())
    changed_mask = ulp_steps > 0
    n_changed = int(changed_mask.sum().item())

    frac_changed = float(n_changed / max(n_total, 1))
    frac_1_ulp = float((ulp_steps == 1).sum().item() / max(n_total, 1))
    frac_2_ulp = float((ulp_steps == 2).sum().item() / max(n_total, 1))
    frac_ge3_ulp = float((ulp_steps >= 3).sum().item() / max(n_total, 1))

    if n_changed > 0:
        changed_steps = ulp_steps[changed_mask]
        frac_1_changed = float((changed_steps == 1).sum().item() / n_changed)
        frac_2_changed = float((changed_steps == 2).sum().item() / n_changed)
        frac_ge3_changed = float((changed_steps >= 3).sum().item() / n_changed)
        mean_ulp_changed = float(changed_steps.to(torch.float64).mean().item())
    else:
        frac_1_changed = 0.0
        frac_2_changed = 0.0
        frac_ge3_changed = 0.0
        mean_ulp_changed = 0.0

    abs_dw = (wb_rt - wa_rt).abs()
    ulp_mag = bf16_ulp_magnitude_fp32(wa_rt)
    ratio = (abs_dw / ulp_mag).reshape(-1)
    med_all = float(torch.median(ratio).item())
    med_changed = float(torch.median(ratio[changed_mask.reshape(-1)]).item()) if n_changed > 0 else 0.0

    return {
        "n_params": n_total,
        "n_changed": n_changed,
        "frac_changed": frac_changed,
        "frac_1_ulp": frac_1_ulp,
        "frac_2_ulp": frac_2_ulp,
        "frac_ge3_ulp": frac_ge3_ulp,
        "frac_1_ulp_among_changed": frac_1_changed,
        "frac_2_ulp_among_changed": frac_2_changed,
        "frac_ge3_ulp_among_changed": frac_ge3_changed,
        "median_abs_dw_over_ulp": med_all,
        "median_abs_dw_over_ulp_changed": med_changed,
        "mean_ulp_steps_changed": mean_ulp_changed,
        "max_abs_bf16_roundtrip_err_a": rt_err_a,
        "max_abs_bf16_roundtrip_err_b": rt_err_b,
    }


def compute_angular_radial_stats_fp64(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    eps: float = 1e-15,
) -> Dict[str, Any]:
    """Exact fp64 geodesic (`2 * arcsin(chord/2)`) & chordal angles, d_rad, and R_ang/rad."""
    wa64 = w_a.detach().to(device="cpu", dtype=torch.float64)
    wb64 = w_b.detach().to(device="cpu", dtype=torch.float64)
    if wa64.shape != wb64.shape or wa64.ndim != 2:
        raise ValueError(f"Expected matching 2D weight shapes, got {tuple(wa64.shape)} vs {tuple(wb64.shape)}")

    ra = torch.linalg.norm(wa64, dim=-1).clamp_min(eps)
    rb = torch.linalg.norm(wb64, dim=-1).clamp_min(eps)
    wa_hat = wa64 / ra.unsqueeze(-1)
    wb_hat = wb64 / rb.unsqueeze(-1)

    d_ang_chordal = torch.linalg.norm(wb_hat - wa_hat, dim=-1)
    d_ang_geodesic = 2.0 * torch.arcsin((0.5 * d_ang_chordal).clamp(0.0, 1.0))
    d_rad = torch.abs(torch.log(rb) - torch.log(ra))

    dc = d_ang_chordal.numpy()
    dg = d_ang_geodesic.numpy()
    dr = d_rad.numpy()

    mean_dc = float(np.mean(dc))
    med_dc = float(np.median(dc))
    mean_dg = float(np.mean(dg))
    med_dg = float(np.median(dg))
    mean_dr = float(np.mean(dr))
    med_dr = float(np.median(dr))

    rel_eps = (torch.linalg.norm(wb64 - wa64, dim=-1) / ra).numpy()

    return {
        "n_neurons": int(wa64.shape[0]),
        "dim": int(wa64.shape[1]),
        "rel_step_eps_mean": float(np.mean(rel_eps)),
        "rel_step_eps_median": float(np.median(rel_eps)),
        "d_ang_chordal_mean": mean_dc,
        "d_ang_chordal_median": med_dc,
        "d_ang_geodesic_mean": mean_dg,
        "d_ang_geodesic_median": med_dg,
        "d_ang_geodesic_mean_deg": float(math.degrees(mean_dg)),
        "d_ang_geodesic_median_deg": float(math.degrees(med_dg)),
        "d_rad_mean": mean_dr,
        "d_rad_median": med_dr,
        "R_ang_rad_obs_ratio_of_medians": float(med_dc / max(med_dr, eps)),
        "R_ang_rad_obs_ratio_of_means": float(mean_dc / max(mean_dr, eps)),
        "R_ang_rad_geodesic_obs_ratio_of_medians": float(med_dg / max(med_dr, eps)),
        "R_ang_rad_geodesic_obs_ratio_of_means": float(mean_dg / max(mean_dr, eps)),
    }


def compute_continuous_isotropic_null_k_draws(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    k_draws: int = DEFAULT_K_NULL,
    seed: int = 42,
    eps: float = 1e-15,
    compute_spectrum: bool = False,
    neuron_axis: Literal[0, 1] = 0,
    top_k_sv: int = DEFAULT_TOP_K_SV,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """K-draw continuous per-neuron norm-matched isotropic null (exact fp64 per-draw R_null & R_obs/R_null).

    When `compute_spectrum=True`, also computes exact fp64 Gram singular spectra (`PR`, entropy,
    and top-`top_k_sv` neuron-axis excess kurtosis) on each continuous null draw.
    """
    if k_draws < 1:
        raise ValueError(f"k_draws must be >= 1, got {k_draws}")

    obs = compute_angular_radial_stats_fp64(w_a, w_b, eps=eps)
    wa64 = w_a.detach().to(device="cpu", dtype=torch.float64)
    wb64 = w_b.detach().to(device="cpu", dtype=torch.float64)
    n_neurons, dim = wa64.shape
    ra = torch.linalg.norm(wa64, dim=-1).clamp_min(eps)
    wa_hat = wa64 / ra.unsqueeze(-1)
    dw_norm = torch.linalg.norm(wb64 - wa64, dim=-1)

    r_null_med_draws: List[float] = []
    r_null_mean_draws: List[float] = []
    r_null_geo_med_draws: List[float] = []
    r_null_geo_mean_draws: List[float] = []
    ratio_med_draws: List[float] = []
    ratio_mean_draws: List[float] = []
    ratio_geo_med_draws: List[float] = []
    ratio_geo_mean_draws: List[float] = []

    pr_draws: List[float] = []
    ent_draws: List[float] = []
    med_kurt_draws: List[float] = []
    mean_kurt_draws: List[float] = []
    ipr_draws: List[float] = []

    spec_dev = device if device is not None else torch.device("cpu")
    gen = torch.Generator(device="cpu")
    for k in range(k_draws):
        gen.manual_seed(int(seed) + k * 10007)
        z = torch.randn((n_neurons, dim), generator=gen, dtype=torch.float32).to(torch.float64)
        z_norm = torch.linalg.norm(z, dim=-1).clamp_min(eps)
        dw_rand = z * (dw_norm / z_norm).unsqueeze(-1)
        wb_rand = wa64 + dw_rand

        rb_rand = torch.linalg.norm(wb_rand, dim=-1).clamp_min(eps)
        wb_rand_hat = wb_rand / rb_rand.unsqueeze(-1)
        dc = torch.linalg.norm(wb_rand_hat - wa_hat, dim=-1).numpy()
        dg = (2.0 * torch.arcsin((0.5 * torch.from_numpy(dc)).clamp(0.0, 1.0))).numpy()
        dr = torch.abs(torch.log(rb_rand) - torch.log(ra)).numpy()

        med_dc, mean_dc = float(np.median(dc)), float(np.mean(dc))
        med_dg, mean_dg = float(np.median(dg)), float(np.mean(dg))
        med_dr, mean_dr = float(np.median(dr)), float(np.mean(dr))

        rn_med = float(med_dc / max(med_dr, eps))
        rn_mean = float(mean_dc / max(mean_dr, eps))
        rn_gmed = float(med_dg / max(med_dr, eps))
        rn_gmean = float(mean_dg / max(mean_dr, eps))

        r_null_med_draws.append(rn_med)
        r_null_mean_draws.append(rn_mean)
        r_null_geo_med_draws.append(rn_gmed)
        r_null_geo_mean_draws.append(rn_gmean)

        ratio_med_draws.append(float(obs["R_ang_rad_obs_ratio_of_medians"] / max(rn_med, eps)))
        ratio_mean_draws.append(float(obs["R_ang_rad_obs_ratio_of_means"] / max(rn_mean, eps)))
        ratio_geo_med_draws.append(float(obs["R_ang_rad_geodesic_obs_ratio_of_medians"] / max(rn_gmed, eps)))
        ratio_geo_mean_draws.append(float(obs["R_ang_rad_geodesic_obs_ratio_of_means"] / max(rn_gmean, eps)))

        if compute_spectrum:
            spec = analyze_delta_w_spectrum_gram(
                dw_rand.to(spec_dev), neuron_axis=neuron_axis, top_k_sv=top_k_sv
            )
            pr_draws.append(float(spec["eff_rank_pr"]))
            ent_draws.append(float(spec["eff_rank_entropy"]))
            med_kurt_draws.append(float(spec["median_excess_kurtosis"]))
            mean_kurt_draws.append(float(spec["mean_excess_kurtosis"]))
            ipr_draws.append(float(spec["mean_ipr"]))

    out: Dict[str, Any] = {
        "observed": obs,
        "k_draws": int(k_draws),
        "R_null_ratio_of_medians": summarize_k_draws(r_null_med_draws, include_draws=True),
        "R_null_ratio_of_means": summarize_k_draws(r_null_mean_draws, include_draws=True),
        "R_null_geodesic_ratio_of_medians": summarize_k_draws(r_null_geo_med_draws, include_draws=True),
        "R_null_geodesic_ratio_of_means": summarize_k_draws(r_null_geo_mean_draws, include_draws=True),
        "R_obs_over_R_null_ratio_of_medians": summarize_k_draws(ratio_med_draws, include_draws=True),
        "R_obs_over_R_null_ratio_of_means": summarize_k_draws(ratio_mean_draws, include_draws=True),
        "R_obs_over_R_null_geodesic_ratio_of_medians": summarize_k_draws(ratio_geo_med_draws, include_draws=True),
        "R_obs_over_R_null_geodesic_ratio_of_means": summarize_k_draws(ratio_geo_mean_draws, include_draws=True),
        "asymptote_small_eps_sqrt_D_over_06745": float(math.sqrt(dim) / PHI_INV_075),
    }
    if compute_spectrum:
        out["spectral"] = {
            "k_draws": int(k_draws),
            "eff_rank_pr": summarize_k_draws(pr_draws, include_draws=True),
            "eff_rank_entropy": summarize_k_draws(ent_draws, include_draws=True),
            "median_excess_kurtosis": summarize_k_draws(med_kurt_draws, include_draws=True),
            "mean_excess_kurtosis": summarize_k_draws(mean_kurt_draws, include_draws=True),
            "mean_ipr": summarize_k_draws(ipr_draws, include_draws=True),
        }
    return out


def compute_continuous_isotropic_null_spectrum_k_draws(
    dw_obs: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    k_draws: int = DEFAULT_K_NULL,
    top_k_sv: int = DEFAULT_TOP_K_SV,
    seed: int = 42,
    device: Optional[torch.device] = None,
    eps: float = 1e-15,
) -> Dict[str, Any]:
    """K-draw continuous per-neuron norm-matched isotropic null spectral baseline in fp64.

    Rescales deterministic isotropic Gaussian directions along `neuron_axis` to match exact
    observed per-neuron ||Delta w_j||_2 (leaving zero-norm neurons at 0) and computes exact
    singular spectra (`PR`, entropy, and top-`top_k_sv` neuron-axis excess kurtosis) using the
    fast `fp64` Gram solver.
    """
    if k_draws < 1:
        raise ValueError(f"k_draws must be >= 1, got {k_draws}")
    compute_dev = device if device is not None else dw_obs.device
    dw64 = dw_obs.detach().to(device=compute_dev, dtype=torch.float64)
    if dw64.ndim != 2:
        raise ValueError(f"dw_obs must be 2D, got shape {tuple(dw64.shape)}")

    norm_dim = 1 if neuron_axis == 0 else 0
    target_norms = torch.linalg.norm(dw64, dim=norm_dim)
    pos_mask = target_norms > 0.0

    pr_draws: List[float] = []
    ent_draws: List[float] = []
    med_kurt_draws: List[float] = []
    mean_kurt_draws: List[float] = []
    ipr_draws: List[float] = []

    for k in range(int(k_draws)):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + k * 10007)
        z = torch.randn(dw64.shape, generator=gen, dtype=torch.float32).to(
            device=compute_dev, dtype=torch.float64
        )
        z_norms = torch.linalg.norm(z, dim=norm_dim).clamp_min(eps)
        scale = torch.where(pos_mask, target_norms / z_norms, torch.zeros_like(target_norms))
        dw_null = z * scale.unsqueeze(norm_dim)
        del z

        spec = analyze_delta_w_spectrum_gram(
            dw_null, neuron_axis=neuron_axis, top_k_sv=top_k_sv
        )
        pr_draws.append(float(spec["eff_rank_pr"]))
        ent_draws.append(float(spec["eff_rank_entropy"]))
        med_kurt_draws.append(float(spec["median_excess_kurtosis"]))
        mean_kurt_draws.append(float(spec["mean_excess_kurtosis"]))
        ipr_draws.append(float(spec["mean_ipr"]))
        del dw_null

    return {
        "k_draws": int(k_draws),
        "eff_rank_pr": summarize_k_draws(pr_draws, include_draws=True),
        "eff_rank_entropy": summarize_k_draws(ent_draws, include_draws=True),
        "median_excess_kurtosis": summarize_k_draws(med_kurt_draws, include_draws=True),
        "mean_excess_kurtosis": summarize_k_draws(mean_kurt_draws, include_draws=True),
        "mean_ipr": summarize_k_draws(ipr_draws, include_draws=True),
    }


def analyze_delta_w_spectrum_gram(
    delta_w: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    top_k_sv: int = DEFAULT_TOP_K_SV,
    return_gram_evecs: bool = False,
) -> Dict[str, Any]:
    """Fast exact Gram-matrix spectral decomposition strictly in `torch.float64`.

    Forms the smaller `min(m,n) x min(m,n)` Gram matrix (`DeltaW^T DeltaW` for gate/up,
    `DeltaW DeltaW^T` for down) in `fp64` after normalizing by `||DeltaW||_F` to prevent
    underflow on tiny DPO/RLVR updates, runs `torch.linalg.eigh` in `fp64`, and recovers
    exact singular values & top-k neuron-axis singular vectors (`u_k = (DeltaW @ v_k) / s_k`
    or `v_k = (DeltaW^T @ u_k) / s_k`) strictly in `fp64` with relative cutoff
    `s_k > max(1e-10, 1e-6 * s_max)` (eliminating fp32 Gram roundoff modes on low-rank deltas).
    """
    enforce_fp32_precision()
    dw64 = delta_w.detach().to(torch.float64)
    if dw64.ndim != 2:
        raise ValueError(f"delta_w must be 2D, got shape {tuple(dw64.shape)}")

    m, n = dw64.shape
    frob_norm = float(torch.linalg.norm(dw64).item())
    if frob_norm < 1e-30:
        out: Dict[str, Any] = {
            "shape": [int(m), int(n)],
            "neuron_axis": int(neuron_axis),
            "frob_norm": 0.0,
            "eff_rank_pr": 0.0,
            "eff_rank_entropy": 0.0,
            "top_singular_values": [],
            "n_valid_top_sv": 0,
            "mean_excess_kurtosis": 0.0,
            "median_excess_kurtosis": 0.0,
            "per_sv_excess_kurtosis": [],
            "mean_ipr": 0.0,
        }
        if return_gram_evecs:
            out["_gram_evecs"] = None
            out["_gram_side"] = "right" if m >= n else "left"
        return out

    # Scale-normalize to unit Frobenius norm in fp64 so trace(G) == 1.0 even when ||DeltaW||_F ~ 1e-6
    dw_s = dw64 / frob_norm

    if m >= n:
        gram_side = "right"
        gram = dw_s.t() @ dw_s  # [n, n] fp64
    else:
        gram_side = "left"
        gram = dw_s @ dw_s.t()  # [m, m] fp64

    gram = 0.5 * (gram + gram.t())
    evals, evecs = torch.linalg.eigh(gram)  # fp64
    # Reverse to descending order
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])

    s_scaled = torch.sqrt(evals)
    s64 = (s_scaled.detach().cpu().numpy().astype(np.float64)) * frob_norm
    s2 = evals.detach().cpu().numpy().astype(np.float64)
    s2_sum = float(np.sum(s2))
    s4_sum = float(np.sum(s2 ** 2))
    eff_rank_pr = float((s2_sum ** 2) / max(s4_sum, 1e-30))
    p = s2 / max(s2_sum, 1e-30)
    p_nz = p[p > 1e-30]
    eff_rank_entropy = float(np.exp(-np.sum(p_nz * np.log(p_nz))))

    k_req = min(int(top_k_sv), int(s64.size))
    s_max = float(s_scaled[0].item())
    sv_cutoff = max(1e-10, 1e-6 * s_max)
    valid_mask = s_scaled[:k_req] > sv_cutoff
    k_eff = max(1, int(valid_mask.sum().item()))

    e_k = evecs[:, :k_eff]  # [min(m,n), k_eff] fp64
    s_k = s_scaled[:k_eff].clamp_min(1e-15)

    if gram_side == "right":
        if neuron_axis == 0:
            # u_k = (DeltaW @ v_k) / s_k strictly in fp64
            u_k = (dw_s @ e_k) / s_k.unsqueeze(0)
            u_k = u_k / torch.linalg.norm(u_k, dim=0, keepdim=True).clamp_min(1e-15)
            vecs = u_k.t().detach().cpu().numpy().astype(np.float64)  # [k_eff, m]
        else:
            vecs = e_k.t().detach().cpu().numpy().astype(np.float64)  # [k_eff, n]
    else:
        if neuron_axis == 1:
            # v_k = (DeltaW^T @ u_k) / s_k strictly in fp64
            v_k = (dw_s.t() @ e_k) / s_k.unsqueeze(0)
            v_k = v_k / torch.linalg.norm(v_k, dim=0, keepdim=True).clamp_min(1e-15)
            vecs = v_k.t().detach().cpu().numpy().astype(np.float64)  # [k_eff, n]
        else:
            vecs = e_k.t().detach().cpu().numpy().astype(np.float64)  # [k_eff, m]

    d_n = vecs.shape[1]
    kurts: List[float] = []
    iprs: List[float] = []
    for i in range(k_eff):
        v = vecs[i]
        vc = v - np.mean(v)
        var = float(np.mean(vc ** 2))
        if var < 1e-30:
            kurts.append(0.0)
        else:
            kurts.append(float(np.mean(vc ** 4) / (var ** 2) - 3.0))
        iprs.append(float(d_n * np.sum(v ** 4)))

    res: Dict[str, Any] = {
        "shape": [int(m), int(n)],
        "neuron_axis": int(neuron_axis),
        "frob_norm": frob_norm,
        "eff_rank_pr": eff_rank_pr,
        "eff_rank_entropy": eff_rank_entropy,
        "top_singular_values": [float(x) for x in s64[:k_req]],
        "n_valid_top_sv": int(k_eff),
        "mean_excess_kurtosis": float(np.mean(kurts)),
        "median_excess_kurtosis": float(np.median(kurts)),
        "per_sv_excess_kurtosis": kurts,
        "mean_ipr": float(np.mean(iprs)),
    }
    if return_gram_evecs:
        res["_gram_evecs"] = evecs
        res["_gram_side"] = gram_side
    return res


def summarize_kurtosis_transparent(
    matrix_records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Transparent kurtosis summary across all 12 (layer, proj) matrices."""
    meds = [float(r["median_excess_kurtosis"]) for r in matrix_records]
    means = [float(r["mean_excess_kurtosis"]) for r in matrix_records]
    prs = [float(r["eff_rank_pr"]) for r in matrix_records]
    entropies = [float(r["eff_rank_entropy"]) for r in matrix_records]
    frobs = [float(r["frob_norm"]) for r in matrix_records]
    n_lt_3 = int(sum(1 for k in meds if k < 3.0))
    return {
        "n_matrices_total": int(len(matrix_records)),
        "mean_frob_norm": float(np.mean(frobs)) if frobs else 0.0,
        "mean_eff_rank_pr": float(np.mean(prs)) if prs else 0.0,
        "min_eff_rank_pr": float(np.min(prs)) if prs else 0.0,
        "max_eff_rank_pr": float(np.max(prs)) if prs else 0.0,
        "mean_eff_rank_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "median_of_matrix_median_kurtosis": float(np.median(meds)) if meds else 0.0,
        "mean_of_matrix_median_kurtosis": float(np.mean(meds)) if meds else 0.0,
        "mean_of_matrix_mean_kurtosis": float(np.mean(means)) if means else 0.0,
        "n_matrices_median_kurt_lt_3": n_lt_3,
        "kurtosis_threshold_note": KURTOSIS_THRESHOLD_NOTE,
    }


def fit_model_a_global_bf16_null(
    w_a: torch.Tensor,
    target_frob: float,
    z: torch.Tensor,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Model A — Global isotropic bf16-rounded null via adaptive 25-step bisection.

    Finds sigma* minimizing | ||fp32(bf16(W_A + sigma* Z)) - W_A||_F - target_frob |
    and returns `(dw_null, fit_meta)` with nearest attainable quantized norm.
    """
    wa = w_a.detach().to(torch.float32)
    z32 = z.detach().to(device=wa.device, dtype=torch.float32)
    if wa.shape != z32.shape:
        raise ValueError(f"Shape mismatch: w_a={tuple(wa.shape)} vs z={tuple(z32.shape)}")
    target = float(target_frob)
    if target <= 0.0:
        return torch.zeros_like(wa), {
            "sigma_star": 0.0,
            "target_frob": 0.0,
            "achieved_frob": 0.0,
            "achieved_rel_frob_err": 0.0,
            "n_bisect_steps": 0,
        }

    def _eval_sigma(sig: float) -> float:
        wb_q = (wa + sig * z32).to(torch.bfloat16).to(torch.float32)
        return float(torch.linalg.norm(wb_q - wa).item())

    z_norm = float(torch.linalg.norm(z32).item())
    sigma_init = max(target / max(z_norm, 1e-12), 1e-8)

    lo = 0.0
    hi = sigma_init
    val_lo = 0.0
    val_hi = _eval_sigma(hi)

    # Expand bracket until f(hi) >= target
    for _ in range(40):
        if val_hi >= target:
            break
        lo = hi
        val_lo = val_hi
        hi *= 2.0
        val_hi = _eval_sigma(hi)

    best_sigma = lo if abs(val_lo - target) <= abs(val_hi - target) else hi
    best_val = val_lo if best_sigma == lo else val_hi
    best_err = abs(best_val - target)

    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        val_mid = _eval_sigma(mid)
        err_mid = abs(val_mid - target)
        if err_mid < best_err:
            best_sigma = mid
            best_val = val_mid
            best_err = err_mid
        if val_mid < target:
            lo = mid
        else:
            hi = mid

    dw_null = (wa + best_sigma * z32).to(torch.bfloat16).to(torch.float32) - wa
    achieved = float(torch.linalg.norm(dw_null).item())
    meta = {
        "sigma_star": float(best_sigma),
        "target_frob": target,
        "achieved_frob": achieved,
        "achieved_rel_frob_err": float(abs(achieved - target) / max(target, 1e-30)),
        "n_bisect_steps": int(n_steps),
    }
    return dw_null, meta


def fit_model_b_per_neuron_bf16_null(
    w_a: torch.Tensor,
    target_norms: torch.Tensor,
    z: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Model B — Vectorized 25-step per-neuron adaptive bisection bf16-rounded null.

    Matches post-rounding per-neuron ||Delta w_j||_2 to target_norms[j], returning the
    nearest attainable quantized norm per neuron and logging median/p95/max relative error
    (NO unrealistic worst-neuron assert).
    """
    wa_orig = w_a.detach().to(torch.float32)
    z_orig = z.detach().to(device=wa_orig.device, dtype=torch.float32)
    if wa_orig.shape != z_orig.shape or wa_orig.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {tuple(wa_orig.shape)} vs {tuple(z_orig.shape)}")

    # Orient so neuron axis is dim 0: [N, D]
    transposed = (neuron_axis == 1)
    wa = wa_orig.t().contiguous() if transposed else wa_orig
    z32 = z_orig.t().contiguous() if transposed else z_orig
    n_neurons, dim = wa.shape

    t = target_norms.detach().to(device=wa.device, dtype=torch.float32).reshape(-1)
    if t.shape != (n_neurons,):
        raise ValueError(f"target_norms shape {tuple(t.shape)} != ({n_neurons},)")

    mask_pos = t > 0.0
    z_row_norms = torch.linalg.norm(z32, dim=-1).clamp_min(1e-12)

    lo = torch.zeros(n_neurons, dtype=torch.float32, device=wa.device)
    hi = torch.where(mask_pos, (t / z_row_norms).clamp_min(1e-8), torch.zeros_like(t))

    def _row_norms(sig: torch.Tensor) -> torch.Tensor:
        wb_q = (wa + sig.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32)
        return torch.linalg.norm(wb_q - wa, dim=-1)

    val_lo = torch.zeros_like(t)
    val_hi = _row_norms(hi)

    # Vectorized adaptive bracket expansion
    for _ in range(35):
        need = mask_pos & (val_hi < t)
        if not bool(need.any().item()):
            break
        lo = torch.where(need, hi, lo)
        val_lo = torch.where(need, val_hi, val_lo)
        hi = torch.where(need, (hi * 2.0).clamp_min(1e-8), hi)
        # Recompute only rows that needed expansion
        idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
        wb_sub = (wa[idx] + hi[idx].unsqueeze(1) * z32[idx]).to(torch.bfloat16).to(torch.float32)
        val_hi[idx] = torch.linalg.norm(wb_sub - wa[idx], dim=-1)

    err_lo = (val_lo - t).abs()
    err_hi = (val_hi - t).abs()
    use_hi = err_hi < err_lo
    best_sigma = torch.where(use_hi, hi, lo)
    best_val = torch.where(use_hi, val_hi, val_lo)
    best_err = torch.where(use_hi, err_hi, err_lo)

    # Vectorized 25-step bisection
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        val_mid = _row_norms(mid)
        err_mid = (val_mid - t).abs()
        better = err_mid < best_err
        best_sigma = torch.where(better, mid, best_sigma)
        best_val = torch.where(better, val_mid, best_val)
        best_err = torch.where(better, err_mid, best_err)

        go_right = val_mid < t
        lo = torch.where(go_right, mid, lo)
        hi = torch.where(go_right, hi, mid)

    best_sigma = torch.where(mask_pos, best_sigma, torch.zeros_like(best_sigma))
    dw_null = (wa + best_sigma.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32) - wa
    achieved = torch.linalg.norm(dw_null, dim=-1)

    n_pos = int(mask_pos.sum().item())
    n_zero = int(n_neurons - n_pos)
    if n_pos > 0:
        rel_errs = ((achieved[mask_pos] - t[mask_pos]).abs() / t[mask_pos]).detach().cpu().numpy().astype(np.float64)
        med_rel = float(np.median(rel_errs))
        p95_rel = float(np.quantile(rel_errs, 0.95))
        max_rel = float(np.max(rel_errs))
    else:
        med_rel = 0.0
        p95_rel = 0.0
        max_rel = 0.0

    dw_out = dw_null.t().contiguous() if transposed else dw_null
    meta = {
        "n_neurons": int(n_neurons),
        "n_pos_target_neurons": n_pos,
        "n_zero_target_neurons": n_zero,
        "median_achieved_rel_err": med_rel,
        "p95_achieved_rel_err": p95_rel,
        "max_achieved_rel_err": max_rel,
        "n_bisect_steps": int(n_steps),
    }
    return dw_out, meta


def evaluate_model_c_lowrank_bf16_inflation(
    w_a: torch.Tensor,
    dw_obs: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    fixed_ranks: Sequence[int] = (16, 64),
    top_k_sv: int = DEFAULT_TOP_K_SV,
    obs_spec_with_evecs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model C — Low-rank bf16 rank-inflation check for r in {16, 64, round(PR_obs)}.

    Uses exact Gram eigenvectors to project `dw_obs` to exact rank-r (`(dw @ V_r) @ V_r^T`
    or `U_r @ (U_r^T @ dw)` with zero division), rounds `bf16(W_A + DeltaW_r) - W_A`,
    and measures `PR_after_bf16_round` and kurtosis before vs after rounding.
    """
    enforce_fp32_precision()
    wa = w_a.detach().to(torch.float32)
    dw = dw_obs.detach().to(device=wa.device, dtype=torch.float32)
    m, n = dw.shape
    max_rank = min(m, n)

    if obs_spec_with_evecs is None or obs_spec_with_evecs.get("_gram_evecs") is None:
        obs_spec = analyze_delta_w_spectrum_gram(
            dw, neuron_axis=neuron_axis, top_k_sv=top_k_sv, return_gram_evecs=True
        )
    else:
        obs_spec = obs_spec_with_evecs

    evecs = obs_spec.get("_gram_evecs")
    gram_side = obs_spec.get("_gram_side", "right" if m >= n else "left")
    pr_obs = float(obs_spec["eff_rank_pr"])

    rank_targets: List[Tuple[str, int]] = []
    for r_fixed in fixed_ranks:
        r_clamped = max(1, min(int(r_fixed), max_rank))
        rank_targets.append((f"r{int(r_fixed)}", r_clamped))
    r_pr = max(1, min(int(round(pr_obs)), max_rank)) if pr_obs >= 1.0 else 1
    rank_targets.append(("r_pr_obs", r_pr))

    out: Dict[str, Any] = {"pr_obs": pr_obs, "r_pr_obs_int": r_pr, "ranks": {}}
    computed_by_r: Dict[int, Dict[str, Any]] = {}

    for label, r in rank_targets:
        if r in computed_by_r:
            out["ranks"][label] = dict(computed_by_r[r])
            continue

        if evecs is None or obs_spec["frob_norm"] < 1e-30:
            entry = {
                "rank": int(r),
                "frob_before": 0.0,
                "frob_after": 0.0,
                "PR_before_bf16_round": 0.0,
                "PR_after_bf16_round": 0.0,
                "rank_inflation_ratio": 1.0,
                "median_kurtosis_before": 0.0,
                "median_kurtosis_after": 0.0,
                "frac_changed_after": 0.0,
            }
        else:
            e_r = evecs[:, :r].to(device=wa.device, dtype=torch.float64)
            dw64 = dw.to(torch.float64)
            if gram_side == "right":
                dw_r64 = (dw64 @ e_r) @ e_r.t()
            else:
                dw_r64 = e_r @ (e_r.t() @ dw64)
            dw_r_q = (wa.to(torch.float64) + dw_r64).to(torch.bfloat16).to(torch.float32) - wa

            spec_before = analyze_delta_w_spectrum_gram(dw_r64, neuron_axis=neuron_axis, top_k_sv=top_k_sv)
            spec_after = analyze_delta_w_spectrum_gram(dw_r_q, neuron_axis=neuron_axis, top_k_sv=top_k_sv)
            ulp_after = compute_bf16_ulp_forensics(wa, wa + dw_r_q)

            pr_b = float(spec_before["eff_rank_pr"])
            pr_a = float(spec_after["eff_rank_pr"])
            entry = {
                "rank": int(r),
                "frob_before": float(spec_before["frob_norm"]),
                "frob_after": float(spec_after["frob_norm"]),
                "PR_before_bf16_round": pr_b,
                "PR_after_bf16_round": pr_a,
                "rank_inflation_ratio": float(pr_a / max(pr_b, 1e-12)) if pr_b > 0 else None,
                "median_kurtosis_before": float(spec_before["median_excess_kurtosis"]),
                "median_kurtosis_after": float(spec_after["median_excess_kurtosis"]),
                "mean_kurtosis_before": float(spec_before["mean_excess_kurtosis"]),
                "mean_kurtosis_after": float(spec_after["mean_excess_kurtosis"]),
                "frac_changed_after": float(ulp_after["frac_changed"]),
            }
        computed_by_r[r] = entry
        out["ranks"][label] = dict(entry)

    return out


# ---------------------------------------------------------------------------
# Part 1 Transition Analyzer (All 9 Transitions, Dtype-Aware, K=10 Nulls)
# ---------------------------------------------------------------------------

def _mean_nonnull(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def analyze_transition_v5_2(
    w_a_probe: Mapping[int, Mapping[str, torch.Tensor]],
    w_b_probe: Mapping[int, Mapping[str, torch.Tensor]],
    native_dtype_a: str,
    native_dtype_b: str,
    anchor_f1_by_layer: Mapping[int, np.ndarray],
    anchor_etok_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    probe_layers: Sequence[int] = PROBE_LAYERS,
    top_k_sv: int = DEFAULT_TOP_K_SV,
    k_null: int = DEFAULT_K_NULL,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Full V5.2 Part 1 transition analysis (native dtype audit, fp64 kinematics,
    continuous K-draw null, fast Gram SVD, transparent kurtosis, and for BF16->BF16:
    bf16 ULP forensics + K-draw Model A + K-draw Model B + Model C)."""
    enforce_fp32_precision()
    compute_dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    layers = [int(l) for l in probe_layers]
    dtype_audit = classify_dtype_transition(native_dtype_a, native_dtype_b)
    run_bf16_suite = bool(dtype_audit["bf16_forensics_applicable"])

    layers_out: Dict[str, Any] = {}
    all_matrix_records: List[Dict[str, Any]] = []
    by_proj_records: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PROJECTIONS}

    # For F32->BF16 cast transitions, measure exact cast-quantization residual ratio
    cast_residual_ratios: List[float] = []

    # Per-draw accumulators across layers/matrices for clean K-draw summary statistics
    cont_null_r_med_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_null_r_mean_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_null_ratio_med_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_null_ratio_mean_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_pr_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_ent_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_med_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_mean_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    cont_pr_by_proj_draw: Dict[str, List[List[float]]] = {
        p: [[] for _ in range(k_null)] for p in PROJECTIONS
    }
    cont_med_kurt_by_proj_draw: Dict[str, List[List[float]]] = {
        p: [[] for _ in range(k_null)] for p in PROJECTIONS
    }
    cont_mean_kurt_by_proj_draw: Dict[str, List[List[float]]] = {
        p: [[] for _ in range(k_null)] for p in PROJECTIONS
    }

    # Model A per-draw accumulators
    ma_pr_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_med_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_mean_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_frac_changed_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_rel_frob_err_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_param_rho_w_dw2_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_pi_loc_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    ma_sp_f1_by_draw: List[List[float]] = [[] for _ in range(k_null)]

    # Model B per-draw accumulators
    mb_pr_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_med_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_mean_kurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_r_med_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_r_mean_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_med_rel_err_by_draw: List[List[float]] = [[] for _ in range(k_null)]
    mb_p95_rel_err_by_draw: List[List[float]] = [[] for _ in range(k_null)]

    # Model C accumulators across matrices
    mc_by_rank_label: Dict[str, List[Dict[str, Any]]] = {"r16": [], "r64": [], "r_pr_obs": []}

    for l_idx, l in enumerate(layers):
        wa_g = w_a_probe[l]["gate_proj"].detach().to(device="cpu", dtype=torch.float32)
        wa_u = w_a_probe[l]["up_proj"].detach().to(device="cpu", dtype=torch.float32)
        wa_d = w_a_probe[l]["down_proj"].detach().to(device="cpu", dtype=torch.float32)

        wb_g = w_b_probe[l]["gate_proj"].detach().to(device="cpu", dtype=torch.float32)
        wb_u = w_b_probe[l]["up_proj"].detach().to(device="cpu", dtype=torch.float32)
        wb_d = w_b_probe[l]["down_proj"].detach().to(device="cpu", dtype=torch.float32)

        wa_cat = torch.cat([wa_g, wa_u, wa_d.t()], dim=1)
        wb_cat = torch.cat([wb_g, wb_u, wb_d.t()], dim=1)

        # 1. Exact fp64 kinematics + K-draw continuous per-neuron norm-matched isotropic null
        kin_null = compute_continuous_isotropic_null_k_draws(
            wa_cat, wb_cat, k_draws=k_null, seed=seed + l_idx * 1009
        )
        for k in range(k_null):
            cont_null_r_med_by_draw[k].append(kin_null["R_null_ratio_of_medians"]["draws"][k])
            cont_null_r_mean_by_draw[k].append(kin_null["R_null_ratio_of_means"]["draws"][k])
            cont_null_ratio_med_by_draw[k].append(kin_null["R_obs_over_R_null_ratio_of_medians"]["draws"][k])
            cont_null_ratio_mean_by_draw[k].append(kin_null["R_obs_over_R_null_ratio_of_means"]["draws"][k])

        # 2. Observed Fisher-valley metrics (Pi_loc & Spearman(F1, ||Delta w_j||^2))
        dw_sq_obs = (wb_cat - wa_cat).to(torch.float64).pow(2).sum(dim=1).numpy()
        f1_ref = np.asarray(anchor_f1_by_layer[l], dtype=np.float64)
        f1_cache = precompute_f1_valley_cache(f1_ref, top_frac=DEFAULT_TOP_FRAC_PI_LOC)
        fv_all = compute_fisher_valley_metrics_cached(f1_cache, dw_sq_obs)

        fv_lex = None
        fv_ctx = None
        n_lex = 0
        n_ctx = 0
        if anchor_etok_by_layer is not None and l in anchor_etok_by_layer:
            etok_ref = np.asarray(anchor_etok_by_layer[l], dtype=np.float64)
            lex_mask = etok_ref > 0.85
            ctx_mask = etok_ref < 0.70
            n_lex = int(lex_mask.sum())
            n_ctx = int(ctx_mask.sum())
            if n_lex >= 10:
                fv_lex = compute_fisher_valley_metrics(f1_ref[lex_mask], dw_sq_obs[lex_mask], top_frac=DEFAULT_TOP_FRAC_PI_LOC)
            if n_ctx >= 10:
                fv_ctx = compute_fisher_valley_metrics(f1_ref[ctx_mask], dw_sq_obs[ctx_mask], top_frac=DEFAULT_TOP_FRAC_PI_LOC)

        # 3. Per-projection Gram SVD, continuous-null spectra, observed Spearman(|W_A|, DeltaW^2), ULP, Model C
        proj_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, Literal[0, 1]]] = {
            "gate_proj": (wa_g, wb_g, 0),
            "up_proj": (wa_u, wb_u, 0),
            "down_proj": (wa_d, wb_d, 1),
        }

        proj_results: Dict[str, Any] = {}
        wa_dev_cache: Dict[str, torch.Tensor] = {}
        wa_abs_rank_cache: Dict[str, PrecomputedSpearmanRanks] = {}
        dw_dev_cache: Dict[str, torch.Tensor] = {}
        obs_frob_cache: Dict[str, float] = {}
        obs_neuron_norms_cache: Dict[str, torch.Tensor] = {}
        l_cont_pr_by_draw: List[List[float]] = [[] for _ in range(k_null)]
        l_cont_ent_by_draw: List[List[float]] = [[] for _ in range(k_null)]
        l_cont_mkurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]
        l_cont_meankurt_by_draw: List[List[float]] = [[] for _ in range(k_null)]

        for p_idx, (p_name, (wa_p, wb_p, n_axis)) in enumerate(proj_map.items()):
            wa_d_t = wa_p.to(compute_dev)
            wb_d_t = wb_p.to(compute_dev)
            dw_d_t = wb_d_t - wa_d_t

            spec_raw = analyze_delta_w_spectrum_gram(
                dw_d_t, neuron_axis=n_axis, top_k_sv=top_k_sv, return_gram_evecs=run_bf16_suite
            )
            # Cache invariant |W_A| ranks once per (layer, proj) for observed + all K Model A draws
            wa_abs_ranks = precompute_spearman_ranks_torch(wa_d_t.abs())
            obs_param_sp = compute_spearman_with_precomputed_x(wa_abs_ranks, dw_d_t.pow(2))

            # Continuous per-neuron norm-matched isotropic null spectral baseline (ALL transitions!)
            cont_spec_full = compute_continuous_isotropic_null_spectrum_k_draws(
                dw_d_t,
                neuron_axis=n_axis,
                k_draws=k_null,
                top_k_sv=top_k_sv,
                seed=int(seed) + 300007 * (l_idx + 1) + 7919 * (p_idx + 1),
                device=compute_dev,
            )
            for k in range(k_null):
                pr_k = cont_spec_full["eff_rank_pr"]["draws"][k]
                ent_k = cont_spec_full["eff_rank_entropy"]["draws"][k]
                mk_k = cont_spec_full["median_excess_kurtosis"]["draws"][k]
                meank_k = cont_spec_full["mean_excess_kurtosis"]["draws"][k]
                cont_pr_by_draw[k].append(pr_k)
                cont_ent_by_draw[k].append(ent_k)
                cont_med_kurt_by_draw[k].append(mk_k)
                cont_mean_kurt_by_draw[k].append(meank_k)
                cont_pr_by_proj_draw[p_name][k].append(pr_k)
                cont_med_kurt_by_proj_draw[p_name][k].append(mk_k)
                cont_mean_kurt_by_proj_draw[p_name][k].append(meank_k)
                l_cont_pr_by_draw[k].append(pr_k)
                l_cont_ent_by_draw[k].append(ent_k)
                l_cont_mkurt_by_draw[k].append(mk_k)
                l_cont_meankurt_by_draw[k].append(meank_k)

            cont_spec_compact = {
                "k_draws": int(k_null),
                "eff_rank_pr": {k2: v2 for k2, v2 in cont_spec_full["eff_rank_pr"].items() if k2 != "draws"},
                "eff_rank_entropy": {k2: v2 for k2, v2 in cont_spec_full["eff_rank_entropy"].items() if k2 != "draws"},
                "median_excess_kurtosis": {k2: v2 for k2, v2 in cont_spec_full["median_excess_kurtosis"].items() if k2 != "draws"},
                "mean_excess_kurtosis": {k2: v2 for k2, v2 in cont_spec_full["mean_excess_kurtosis"].items() if k2 != "draws"},
                "mean_ipr": {k2: v2 for k2, v2 in cont_spec_full["mean_ipr"].items() if k2 != "draws"},
            }

            ulp_obs = None
            model_c_res = None
            cast_res_ratio = None
            if dtype_audit["is_f32_to_bf16_cast"]:
                cast_noise = (wa_d_t.to(torch.bfloat16).to(torch.float32) - wa_d_t)
                cast_res_ratio = float(
                    torch.linalg.norm(cast_noise).item() / max(float(spec_raw["frob_norm"]), 1e-30)
                )
                cast_residual_ratios.append(cast_res_ratio)

            if run_bf16_suite:
                ulp_obs = compute_bf16_ulp_forensics(wa_d_t, wb_d_t)
                model_c_res = evaluate_model_c_lowrank_bf16_inflation(
                    wa_d_t,
                    dw_d_t,
                    neuron_axis=n_axis,
                    fixed_ranks=(16, 64),
                    top_k_sv=top_k_sv,
                    obs_spec_with_evecs=spec_raw,
                )
                for r_lbl, r_entry in model_c_res["ranks"].items():
                    if r_lbl in mc_by_rank_label:
                        mc_by_rank_label[r_lbl].append(r_entry)

            # Strip internal GPU tensor references before storing JSON dict
            spec_clean = {k: v for k, v in spec_raw.items() if not k.startswith("_")}
            rec = {
                "layer": l,
                "projection": p_name,
                **spec_clean,
                "continuous_isotropic_null_spectral": cont_spec_compact,
                "param_spearman_abs_w_vs_dw2": obs_param_sp,
                "bf16_ulp_forensics": ulp_obs,
                "f32_to_bf16_cast_residual_frob_ratio": cast_res_ratio,
                "model_c_lowrank_bf16": model_c_res,
            }
            proj_results[p_name] = rec
            all_matrix_records.append(rec)
            by_proj_records[p_name].append(rec)

            if run_bf16_suite:
                wa_dev_cache[p_name] = wa_d_t
                wa_abs_rank_cache[p_name] = wa_abs_ranks
                dw_dev_cache[p_name] = dw_d_t
                obs_frob_cache[p_name] = float(spec_clean["frob_norm"])
                norm_dim = 1 if n_axis == 0 else 0
                obs_neuron_norms_cache[p_name] = torch.linalg.norm(dw_d_t, dim=norm_dim)
            else:
                del wa_d_t, wb_d_t, dw_d_t, wa_abs_ranks

        layer_cont_spectral_summary = {
            "k_draws": int(k_null),
            "eff_rank_pr": summarize_k_draws([float(np.mean(x)) for x in l_cont_pr_by_draw]),
            "eff_rank_entropy": summarize_k_draws([float(np.mean(x)) for x in l_cont_ent_by_draw]),
            "median_excess_kurtosis": summarize_k_draws([float(np.mean(x)) for x in l_cont_mkurt_by_draw]),
            "mean_excess_kurtosis": summarize_k_draws([float(np.mean(x)) for x in l_cont_meankurt_by_draw]),
        }

        # 4. Models A & B (K draws) on BF16->BF16 transitions
        layer_model_a_summary: Optional[Dict[str, Any]] = None
        layer_model_b_summary: Optional[Dict[str, Any]] = None
        if run_bf16_suite:
            l_ma_pi: List[float] = []
            l_ma_sp_f1: List[float] = []
            l_ma_pr: List[float] = []
            l_ma_mkurt: List[float] = []
            l_ma_fc: List[float] = []
            l_ma_err: List[float] = []
            l_ma_param_rho: List[float] = []

            l_mb_r_med: List[float] = []
            l_mb_r_mean: List[float] = []
            l_mb_pr: List[float] = []
            l_mb_mkurt: List[float] = []
            l_mb_med_err: List[float] = []
            l_mb_p95_err: List[float] = []

            for k in range(k_null):
                ma_dw2_neuron = np.zeros(f1_ref.shape[0], dtype=np.float64)
                mb_dw_parts: Dict[str, torch.Tensor] = {}

                draw_ma_prs: List[float] = []
                draw_ma_mkurts: List[float] = []
                draw_ma_fcs: List[float] = []
                draw_ma_errs: List[float] = []
                draw_ma_prhos: List[float] = []

                draw_mb_prs: List[float] = []
                draw_mb_mkurts: List[float] = []
                draw_mb_med_errs: List[float] = []
                draw_mb_p95_errs: List[float] = []

                for p_idx, p_name in enumerate(PROJECTIONS):
                    n_axis: Literal[0, 1] = 1 if p_name == "down_proj" else 0
                    wa_d_t = wa_dev_cache[p_name]

                    # Deterministic noise on CPU for exact cross-hardware reproducibility, then move to device
                    g_a = torch.Generator(device="cpu").manual_seed(
                        int(seed) + 100003 * (l_idx + 1) + 7919 * (p_idx + 1) + 997 * k
                    )
                    z_a = torch.randn(wa_d_t.shape, generator=g_a, dtype=torch.float32).to(compute_dev)

                    # Model A: global isotropic bf16-rounded null
                    dw_a_null, fit_a = fit_model_a_global_bf16_null(
                        wa_d_t, target_frob=obs_frob_cache[p_name], z=z_a, n_steps=bisect_steps
                    )
                    spec_a = analyze_delta_w_spectrum_gram(dw_a_null, neuron_axis=n_axis, top_k_sv=top_k_sv)
                    ulp_a = compute_bf16_ulp_forensics(wa_d_t, wa_d_t + dw_a_null)
                    sp_w_a = compute_spearman_with_precomputed_x(wa_abs_rank_cache[p_name], dw_a_null.pow(2))

                    sum_dim = 1 if n_axis == 0 else 0
                    ma_dw2_neuron += dw_a_null.pow(2).sum(dim=sum_dim).detach().cpu().numpy().astype(np.float64)

                    ma_pr_by_draw[k].append(float(spec_a["eff_rank_pr"]))
                    ma_med_kurt_by_draw[k].append(float(spec_a["median_excess_kurtosis"]))
                    ma_mean_kurt_by_draw[k].append(float(spec_a["mean_excess_kurtosis"]))
                    ma_frac_changed_by_draw[k].append(float(ulp_a["frac_changed"]))
                    ma_rel_frob_err_by_draw[k].append(float(fit_a["achieved_rel_frob_err"]))
                    ma_param_rho_w_dw2_by_draw[k].append(float(sp_w_a["rho"]))

                    draw_ma_prs.append(float(spec_a["eff_rank_pr"]))
                    draw_ma_mkurts.append(float(spec_a["median_excess_kurtosis"]))
                    draw_ma_fcs.append(float(ulp_a["frac_changed"]))
                    draw_ma_errs.append(float(fit_a["achieved_rel_frob_err"]))
                    draw_ma_prhos.append(float(sp_w_a["rho"]))
                    del dw_a_null

                    # Model B: per-neuron norm-matched bf16-rounded null (independent seed from Model A)
                    g_b = torch.Generator(device="cpu").manual_seed(
                        int(seed) + 200003 * (l_idx + 1) + 7919 * (p_idx + 1) + 997 * k
                    )
                    z_b = torch.randn(wa_d_t.shape, generator=g_b, dtype=torch.float32).to(compute_dev)
                    dw_b_null, fit_b = fit_model_b_per_neuron_bf16_null(
                        wa_d_t,
                        target_norms=obs_neuron_norms_cache[p_name],
                        z=z_b,
                        neuron_axis=n_axis,
                        n_steps=bisect_steps,
                    )
                    spec_b = analyze_delta_w_spectrum_gram(dw_b_null, neuron_axis=n_axis, top_k_sv=top_k_sv)

                    mb_pr_by_draw[k].append(float(spec_b["eff_rank_pr"]))
                    mb_med_kurt_by_draw[k].append(float(spec_b["median_excess_kurtosis"]))
                    mb_mean_kurt_by_draw[k].append(float(spec_b["mean_excess_kurtosis"]))
                    mb_med_rel_err_by_draw[k].append(float(fit_b["median_achieved_rel_err"]))
                    mb_p95_rel_err_by_draw[k].append(float(fit_b["p95_achieved_rel_err"]))

                    draw_mb_prs.append(float(spec_b["eff_rank_pr"]))
                    draw_mb_mkurts.append(float(spec_b["median_excess_kurtosis"]))
                    draw_mb_med_errs.append(float(fit_b["median_achieved_rel_err"]))
                    draw_mb_p95_errs.append(float(fit_b["p95_achieved_rel_err"]))

                    mb_dw_parts[p_name] = dw_b_null.detach().cpu()
                    del z_a, z_b, dw_b_null

                # Layer-level Model A Pi_loc & Spearman(F1, ||dw_null_A||^2) reusing cached F1 ranks
                fv_ma = compute_fisher_valley_metrics_cached(f1_cache, ma_dw2_neuron)
                ma_pi_loc_by_draw[k].append(float(fv_ma["pi_loc"]))
                ma_sp_f1_by_draw[k].append(float(fv_ma["spearman_f1_dw2"]))
                l_ma_pi.append(float(fv_ma["pi_loc"]))
                l_ma_sp_f1.append(float(fv_ma["spearman_f1_dw2"]))
                l_ma_pr.append(float(np.mean(draw_ma_prs)))
                l_ma_mkurt.append(float(np.mean(draw_ma_mkurts)))
                l_ma_fc.append(float(np.mean(draw_ma_fcs)))
                l_ma_err.append(float(np.mean(draw_ma_errs)))
                l_ma_param_rho.append(float(np.mean(draw_ma_prhos)))

                # Layer-level Model B R_ang/rad on concatenated [gate, up, down^T]
                dw_b_cat = torch.cat(
                    [mb_dw_parts["gate_proj"], mb_dw_parts["up_proj"], mb_dw_parts["down_proj"].t()],
                    dim=1,
                )
                kin_mb = compute_angular_radial_stats_fp64(wa_cat, wa_cat + dw_b_cat)
                mb_r_med_by_draw[k].append(float(kin_mb["R_ang_rad_obs_ratio_of_medians"]))
                mb_r_mean_by_draw[k].append(float(kin_mb["R_ang_rad_obs_ratio_of_means"]))
                l_mb_r_med.append(float(kin_mb["R_ang_rad_obs_ratio_of_medians"]))
                l_mb_r_mean.append(float(kin_mb["R_ang_rad_obs_ratio_of_means"]))
                l_mb_pr.append(float(np.mean(draw_mb_prs)))
                l_mb_mkurt.append(float(np.mean(draw_mb_mkurts)))
                l_mb_med_err.append(float(np.mean(draw_mb_med_errs)))
                l_mb_p95_err.append(float(np.mean(draw_mb_p95_errs)))
                mb_dw_parts.clear()

            layer_model_a_summary = {
                "k_draws": int(k_null),
                "eff_rank_pr": summarize_k_draws(l_ma_pr),
                "median_excess_kurtosis": summarize_k_draws(l_ma_mkurt),
                "frac_changed": summarize_k_draws(l_ma_fc),
                "achieved_rel_frob_err": summarize_k_draws(l_ma_err),
                "pi_loc": summarize_k_draws(l_ma_pi),
                "spearman_f1_dw2": summarize_k_draws(l_ma_sp_f1),
                "param_spearman_abs_w_vs_dw2": summarize_k_draws(l_ma_param_rho),
            }
            layer_model_b_summary = {
                "k_draws": int(k_null),
                "R_ang_rad_ratio_of_medians": summarize_k_draws(l_mb_r_med),
                "R_ang_rad_ratio_of_means": summarize_k_draws(l_mb_r_mean),
                "eff_rank_pr": summarize_k_draws(l_mb_pr),
                "median_excess_kurtosis": summarize_k_draws(l_mb_mkurt),
                "median_achieved_rel_err": summarize_k_draws(l_mb_med_err),
                "p95_achieved_rel_err": summarize_k_draws(l_mb_p95_err),
            }

        wa_dev_cache.clear()
        wa_abs_rank_cache.clear()
        dw_dev_cache.clear()
        obs_neuron_norms_cache.clear()
        if compute_dev.type == "cuda":
            torch.cuda.empty_cache()

        frob_g = proj_results["gate_proj"]["frob_norm"]
        frob_u = proj_results["up_proj"]["frob_norm"]
        frob_d = proj_results["down_proj"]["frob_norm"]
        layers_out[f"L{l}"] = {
            "layer": l,
            "kinematics_and_continuous_null": kin_null,
            "continuous_isotropic_null_spectral": layer_cont_spectral_summary,
            "frobenius_norms": {
                "gate_proj": frob_g,
                "up_proj": frob_u,
                "down_proj": frob_d,
                "mlp_total": float(math.sqrt(frob_g ** 2 + frob_u ** 2 + frob_d ** 2)),
            },
            "fisher_valley": {
                "all": fv_all,
                "lexical": fv_lex,
                "contextual": fv_ctx,
                "n_lexical": n_lex,
                "n_contextual": n_ctx,
            },
            "projections": proj_results,
            "model_a_bf16_null": layer_model_a_summary,
            "model_b_bf16_null": layer_model_b_summary,
        }

    # --- Transition-Level Aggregations ---
    spectral_overall = summarize_kurtosis_transparent(all_matrix_records)
    spectral_by_projection = {
        p_name: summarize_kurtosis_transparent(by_proj_records[p_name])
        for p_name in PROJECTIONS
    }

    layer_vals = list(layers_out.values())
    obs_kin_list = [v["kinematics_and_continuous_null"]["observed"] for v in layer_vals]

    # Per-draw across-layer averages for continuous null (kinematics + fp64 Gram spectra)
    cont_null_summary = {
        "k_draws": int(k_null),
        "R_null_ratio_of_medians": summarize_k_draws([float(np.mean(x)) for x in cont_null_r_med_by_draw]),
        "R_null_ratio_of_means": summarize_k_draws([float(np.mean(x)) for x in cont_null_r_mean_by_draw]),
        "R_obs_over_R_null_ratio_of_medians": summarize_k_draws(
            [float(np.mean(x)) for x in cont_null_ratio_med_by_draw]
        ),
        "R_obs_over_R_null_ratio_of_means": summarize_k_draws(
            [float(np.mean(x)) for x in cont_null_ratio_mean_by_draw]
        ),
        "mean_eff_rank_pr": summarize_k_draws([float(np.mean(x)) for x in cont_pr_by_draw]),
        "mean_eff_rank_entropy": summarize_k_draws([float(np.mean(x)) for x in cont_ent_by_draw]),
        "median_of_matrix_median_kurtosis": summarize_k_draws([float(np.median(x)) for x in cont_med_kurt_by_draw]),
        "mean_of_matrix_median_kurtosis": summarize_k_draws([float(np.mean(x)) for x in cont_med_kurt_by_draw]),
        "mean_of_matrix_mean_kurtosis": summarize_k_draws([float(np.mean(x)) for x in cont_mean_kurt_by_draw]),
        "by_projection": {
            p_name: {
                "eff_rank_pr": summarize_k_draws([float(np.mean(x)) for x in cont_pr_by_proj_draw[p_name]]),
                "median_excess_kurtosis": summarize_k_draws(
                    [float(np.mean(x)) for x in cont_med_kurt_by_proj_draw[p_name]]
                ),
                "mean_excess_kurtosis": summarize_k_draws(
                    [float(np.mean(x)) for x in cont_mean_kurt_by_proj_draw[p_name]]
                ),
            }
            for p_name in PROJECTIONS
        },
    }

    obs_ulp_summary: Optional[Dict[str, Any]] = None
    model_a_overall: Optional[Dict[str, Any]] = None
    model_b_overall: Optional[Dict[str, Any]] = None
    model_c_overall: Optional[Dict[str, Any]] = None

    if run_bf16_suite:
        ulp_recs = [r["bf16_ulp_forensics"] for r in all_matrix_records if r["bf16_ulp_forensics"] is not None]
        obs_ulp_summary = {
            "n_matrices": len(ulp_recs),
            "frac_changed": float(np.mean([u["frac_changed"] for u in ulp_recs])),
            "frac_1_ulp": float(np.mean([u["frac_1_ulp"] for u in ulp_recs])),
            "frac_2_ulp": float(np.mean([u["frac_2_ulp"] for u in ulp_recs])),
            "frac_ge3_ulp": float(np.mean([u["frac_ge3_ulp"] for u in ulp_recs])),
            "frac_1_ulp_among_changed": float(np.mean([u["frac_1_ulp_among_changed"] for u in ulp_recs])),
            "frac_2_ulp_among_changed": float(np.mean([u["frac_2_ulp_among_changed"] for u in ulp_recs])),
            "frac_ge3_ulp_among_changed": float(np.mean([u["frac_ge3_ulp_among_changed"] for u in ulp_recs])),
            "median_abs_dw_over_ulp": float(np.median([u["median_abs_dw_over_ulp"] for u in ulp_recs])),
            "median_abs_dw_over_ulp_changed": float(np.median([u["median_abs_dw_over_ulp_changed"] for u in ulp_recs])),
            "max_abs_bf16_roundtrip_err_a": float(np.max([u["max_abs_bf16_roundtrip_err_a"] for u in ulp_recs])),
            "max_abs_bf16_roundtrip_err_b": float(np.max([u["max_abs_bf16_roundtrip_err_b"] for u in ulp_recs])),
        }

        model_a_overall = {
            "k_draws": int(k_null),
            "mean_eff_rank_pr": summarize_k_draws([float(np.mean(x)) for x in ma_pr_by_draw]),
            "median_of_matrix_median_kurtosis": summarize_k_draws([float(np.median(x)) for x in ma_med_kurt_by_draw]),
            "mean_of_matrix_median_kurtosis": summarize_k_draws([float(np.mean(x)) for x in ma_med_kurt_by_draw]),
            "mean_of_matrix_mean_kurtosis": summarize_k_draws([float(np.mean(x)) for x in ma_mean_kurt_by_draw]),
            "frac_changed": summarize_k_draws([float(np.mean(x)) for x in ma_frac_changed_by_draw]),
            "achieved_rel_frob_err": summarize_k_draws([float(np.mean(x)) for x in ma_rel_frob_err_by_draw]),
            "pi_loc": summarize_k_draws([float(np.mean(x)) for x in ma_pi_loc_by_draw]),
            "spearman_f1_dw2": summarize_k_draws([float(np.mean(x)) for x in ma_sp_f1_by_draw]),
            "param_spearman_abs_w_vs_dw2": summarize_k_draws([float(np.mean(x)) for x in ma_param_rho_w_dw2_by_draw]),
        }

        r_obs_med_mean = float(np.mean([o["R_ang_rad_obs_ratio_of_medians"] for o in obs_kin_list]))
        r_obs_mean_mean = float(np.mean([o["R_ang_rad_obs_ratio_of_means"] for o in obs_kin_list]))
        mb_r_med_draws = [float(np.mean(x)) for x in mb_r_med_by_draw]
        mb_r_mean_draws = [float(np.mean(x)) for x in mb_r_mean_by_draw]
        model_b_overall = {
            "k_draws": int(k_null),
            "R_ang_rad_ratio_of_medians": summarize_k_draws(mb_r_med_draws),
            "R_ang_rad_ratio_of_means": summarize_k_draws(mb_r_mean_draws),
            "R_obs_over_R_model_b_ratio_of_medians": summarize_k_draws(
                [r_obs_med_mean / max(v, 1e-15) for v in mb_r_med_draws]
            ),
            "R_obs_over_R_model_b_ratio_of_means": summarize_k_draws(
                [r_obs_mean_mean / max(v, 1e-15) for v in mb_r_mean_draws]
            ),
            "mean_eff_rank_pr": summarize_k_draws([float(np.mean(x)) for x in mb_pr_by_draw]),
            "median_of_matrix_median_kurtosis": summarize_k_draws([float(np.median(x)) for x in mb_med_kurt_by_draw]),
            "mean_of_matrix_median_kurtosis": summarize_k_draws([float(np.mean(x)) for x in mb_med_kurt_by_draw]),
            "mean_of_matrix_mean_kurtosis": summarize_k_draws([float(np.mean(x)) for x in mb_mean_kurt_by_draw]),
            "median_achieved_rel_err": summarize_k_draws([float(np.mean(x)) for x in mb_med_rel_err_by_draw]),
            "p95_achieved_rel_err": summarize_k_draws([float(np.mean(x)) for x in mb_p95_rel_err_by_draw]),
        }

        model_c_overall = {}
        for r_lbl, entries in mc_by_rank_label.items():
            if not entries:
                continue
            model_c_overall[r_lbl] = {
                "n_matrices": len(entries),
                "mean_rank": float(np.mean([e["rank"] for e in entries])),
                "mean_PR_before_bf16_round": float(np.mean([e["PR_before_bf16_round"] for e in entries])),
                "mean_PR_after_bf16_round": float(np.mean([e["PR_after_bf16_round"] for e in entries])),
                "mean_rank_inflation_ratio": _mean_nonnull([e["rank_inflation_ratio"] for e in entries]),
                "mean_median_kurtosis_before": float(np.mean([e["median_kurtosis_before"] for e in entries])),
                "mean_median_kurtosis_after": float(np.mean([e["median_kurtosis_after"] for e in entries])),
                "mean_frac_changed_after": float(np.mean([e["frac_changed_after"] for e in entries])),
            }

    summary_across_layers = {
        "d_ang_geodesic_mean": float(np.mean([o["d_ang_geodesic_mean"] for o in obs_kin_list])),
        "d_ang_geodesic_mean_deg": float(np.mean([o["d_ang_geodesic_mean_deg"] for o in obs_kin_list])),
        "d_ang_chordal_mean": float(np.mean([o["d_ang_chordal_mean"] for o in obs_kin_list])),
        "d_rad_mean": float(np.mean([o["d_rad_mean"] for o in obs_kin_list])),
        "R_ang_rad_obs_ratio_of_medians": float(np.mean([o["R_ang_rad_obs_ratio_of_medians"] for o in obs_kin_list])),
        "R_ang_rad_obs_ratio_of_means": float(np.mean([o["R_ang_rad_obs_ratio_of_means"] for o in obs_kin_list])),
        "R_ang_rad_geodesic_obs_ratio_of_medians": float(
            np.mean([o["R_ang_rad_geodesic_obs_ratio_of_medians"] for o in obs_kin_list])
        ),
        "R_ang_rad_geodesic_obs_ratio_of_means": float(
            np.mean([o["R_ang_rad_geodesic_obs_ratio_of_means"] for o in obs_kin_list])
        ),
        "frobenius_norms_mean": {
            "gate_proj": float(np.mean([v["frobenius_norms"]["gate_proj"] for v in layer_vals])),
            "up_proj": float(np.mean([v["frobenius_norms"]["up_proj"] for v in layer_vals])),
            "down_proj": float(np.mean([v["frobenius_norms"]["down_proj"] for v in layer_vals])),
            "mlp_total": float(np.mean([v["frobenius_norms"]["mlp_total"] for v in layer_vals])),
        },
        "pi_loc_all": float(np.mean([v["fisher_valley"]["all"]["pi_loc"] for v in layer_vals])),
        "pi_loc_lexical": _mean_nonnull([
            v["fisher_valley"]["lexical"]["pi_loc"] if v["fisher_valley"]["lexical"] is not None else None
            for v in layer_vals
        ]),
        "pi_loc_contextual": _mean_nonnull([
            v["fisher_valley"]["contextual"]["pi_loc"] if v["fisher_valley"]["contextual"] is not None else None
            for v in layer_vals
        ]),
        "spearman_f1_dw2_all": float(np.mean([v["fisher_valley"]["all"]["spearman_f1_dw2"] for v in layer_vals])),
        "spearman_f1_dw2_lexical": _mean_nonnull([
            v["fisher_valley"]["lexical"]["spearman_f1_dw2"] if v["fisher_valley"]["lexical"] is not None else None
            for v in layer_vals
        ]),
        "spearman_f1_dw2_contextual": _mean_nonnull([
            v["fisher_valley"]["contextual"]["spearman_f1_dw2"] if v["fisher_valley"]["contextual"] is not None else None
            for v in layer_vals
        ]),
        "obs_param_spearman_abs_w_vs_dw2_mean": float(
            np.mean([r["param_spearman_abs_w_vs_dw2"]["rho"] for r in all_matrix_records])
        ),
        "f32_to_bf16_cast_residual_frob_ratio_mean": (
            float(np.mean(cast_residual_ratios)) if cast_residual_ratios else None
        ),
    }

    return {
        "dtype_audit": dtype_audit,
        "summary_across_layers": summary_across_layers,
        "continuous_isotropic_null": cont_null_summary,
        "spectral_overall": spectral_overall,
        "spectral_by_projection": spectral_by_projection,
        "all_12_matrices": all_matrix_records,
        "bf16_ulp_forensics_overall": obs_ulp_summary,
        "model_a_global_bf16_null": model_a_overall,
        "model_b_per_neuron_bf16_null": model_b_overall,
        "model_c_lowrank_bf16_inflation": model_c_overall,
        "layers": layers_out,
    }


# ---------------------------------------------------------------------------
# Part 2 Pure Math & Helpers: Split-Half, Exponent Stratification, Rollouts
# ---------------------------------------------------------------------------

def spearman_brown(r_half: Optional[float]) -> Optional[float]:
    """Spearman-Brown prophecy reliability r_SB = 2 * r_half / (1 + r_half)."""
    if r_half is None or not math.isfinite(float(r_half)):
        return None
    r = float(r_half)
    denom = 1.0 + r
    if denom <= 1e-12:
        return None
    return float((2.0 * r) / denom)


def compute_bf16_exponent_bins(w_a: torch.Tensor) -> torch.Tensor:
    """Exact binary exponent bin e = floor(log2(|w|)) so 2^e <= |w| < 2^(e+1).

    Extracts IEEE-754 float32 biased exponent directly (zero float rounding ambiguity).
    Exact zeros are tagged with sentinel bin `-999`; subnormals with `-127`.
    """
    w32 = w_a.detach().to(torch.float32).abs()
    bits = w32.view(torch.int32)
    exp_biased = (bits >> 23) & 0xFF
    is_zero = (bits & 0x7FFFFFFF) == 0
    # Normal: e = exp_biased - 127; Subnormal (exp_biased == 0 & !is_zero): -127
    exp_bin = exp_biased - 127
    exp_bin = torch.where(is_zero, torch.full_like(exp_bin, -999), exp_bin)
    return exp_bin


@dataclass
class StratifiedParamSpearmanCache:
    """Invariant per-(layer, projection) cache of |W_A| bf16 exponent bins & F_ij ranks."""
    n_params: int
    min_bin_count: int
    f_ranks_overall: PrecomputedSpearmanRanks
    w_abs_ranks_overall: PrecomputedSpearmanRanks
    overall_spearman_abs_w_vs_F: Dict[str, Any]
    # List of (label, exponent_or_None, bin_indices_1d, n_bin, f_bin_ranks)
    qualifying_bins: List[Tuple[str, Optional[int], torch.Tensor, int, PrecomputedSpearmanRanks]]


def precompute_stratified_param_spearman_cache(
    f_mat: torch.Tensor,
    w_a_mat: torch.Tensor,
    min_bin_count: int = 1000,
) -> StratifiedParamSpearmanCache:
    """Precompute invariant |W_A| bf16 exponent bins and F_ij ranks ONCE outside transition/null loops."""
    dev = f_mat.device
    f_flat = f_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    w_flat = w_a_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    if f_flat.numel() != w_flat.numel():
        raise ValueError("f_mat and w_a_mat must have identical element counts")

    n_params = int(f_flat.numel())
    f_ranks_overall = precompute_spearman_ranks_torch(f_flat)
    w_abs_ranks_overall = precompute_spearman_ranks_torch(w_flat.abs())

    if (
        w_abs_ranks_overall.all_finite
        and f_ranks_overall.all_finite
        and (not w_abs_ranks_overall.is_constant)
        and (not f_ranks_overall.is_constant)
        and w_abs_ranks_overall.dx is not None
        and f_ranks_overall.dx is not None
    ):
        overall_w_f = _spearman_from_centered_ranks(
            w_abs_ranks_overall.dx,
            w_abs_ranks_overall.var_x,
            f_ranks_overall.dx,
            f_ranks_overall.var_x,
            n_params,
        )
    else:
        overall_w_f = compute_spearman_exact_torch(w_flat.abs(), f_flat)

    exp_bins = compute_bf16_exponent_bins(w_flat)
    uniq_bins = torch.unique(exp_bins, sorted=True).detach().cpu().tolist()

    qualifying_bins: List[Tuple[str, Optional[int], torch.Tensor, int, PrecomputedSpearmanRanks]] = []
    for b in uniq_bins:
        b_int = int(b)
        idx = torch.nonzero(exp_bins == b_int, as_tuple=False).squeeze(-1)
        n_bin = int(idx.numel())
        if n_bin < int(min_bin_count):
            continue
        label = "zero" if b_int == -999 else f"exp_{b_int}"
        exp_val = None if b_int == -999 else b_int
        f_bin_ranks = precompute_spearman_ranks_torch(f_flat[idx])
        qualifying_bins.append((label, exp_val, idx, n_bin, f_bin_ranks))

    return StratifiedParamSpearmanCache(
        n_params=n_params,
        min_bin_count=int(min_bin_count),
        f_ranks_overall=f_ranks_overall,
        w_abs_ranks_overall=w_abs_ranks_overall,
        overall_spearman_abs_w_vs_F=overall_w_f,
        qualifying_bins=qualifying_bins,
    )


def compute_stratified_param_spearman_from_cache(
    cache: StratifiedParamSpearmanCache,
    dw2_mat: torch.Tensor,
    include_w_dw2: bool = True,
) -> Dict[str, Any]:
    """Compute overall + |W_A|-exponent-stratified Spearman(F_ij, DeltaW_ij^2) reusing cached bins & F_ij ranks."""
    dev = cache.f_ranks_overall.raw_flat.device
    d_flat = dw2_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    if d_flat.numel() != cache.n_params:
        raise ValueError(f"dw2_mat element count {d_flat.numel()} != cached {cache.n_params}")

    d_ranks_overall = precompute_spearman_ranks_torch(d_flat)
    if (
        cache.f_ranks_overall.all_finite
        and d_ranks_overall.all_finite
        and (not cache.f_ranks_overall.is_constant)
        and (not d_ranks_overall.is_constant)
        and cache.f_ranks_overall.dx is not None
        and d_ranks_overall.dx is not None
    ):
        overall_f_dw2 = _spearman_from_centered_ranks(
            cache.f_ranks_overall.dx,
            cache.f_ranks_overall.var_x,
            d_ranks_overall.dx,
            d_ranks_overall.var_x,
            cache.n_params,
        )
    else:
        overall_f_dw2 = compute_spearman_exact_torch(cache.f_ranks_overall.raw_flat, d_flat)

    overall_w_dw2: Optional[Dict[str, Any]] = None
    if include_w_dw2:
        if (
            cache.w_abs_ranks_overall.all_finite
            and d_ranks_overall.all_finite
            and (not cache.w_abs_ranks_overall.is_constant)
            and (not d_ranks_overall.is_constant)
            and cache.w_abs_ranks_overall.dx is not None
            and d_ranks_overall.dx is not None
        ):
            overall_w_dw2 = _spearman_from_centered_ranks(
                cache.w_abs_ranks_overall.dx,
                cache.w_abs_ranks_overall.var_x,
                d_ranks_overall.dx,
                d_ranks_overall.var_x,
                cache.n_params,
            )
        else:
            overall_w_dw2 = compute_spearman_exact_torch(cache.w_abs_ranks_overall.raw_flat, d_flat)
    del d_ranks_overall

    by_bin: Dict[str, Any] = {}
    weighted_sum = 0.0
    weighted_count = 0
    unweighted_rhos: List[float] = []

    for label, exp_val, idx, n_bin, f_bin_ranks in cache.qualifying_bins:
        sp_b = compute_spearman_with_precomputed_x(f_bin_ranks, d_flat[idx])
        by_bin[label] = {
            "exponent": exp_val,
            "n_params": n_bin,
            "frac_params": float(n_bin / max(cache.n_params, 1)),
            "spearman_F_vs_dw2": sp_b,
        }
        if exp_val is not None:
            weighted_sum += sp_b["rho"] * n_bin
            weighted_count += n_bin
            unweighted_rhos.append(sp_b["rho"])

    return {
        "n_params": int(cache.n_params),
        "min_bin_count": int(cache.min_bin_count),
        "overall_spearman_F_vs_dw2": overall_f_dw2,
        "overall_spearman_abs_w_vs_dw2": overall_w_dw2,
        "overall_spearman_abs_w_vs_F": cache.overall_spearman_abs_w_vs_F,
        "within_bin_weighted_mean_rho": (
            float(weighted_sum / weighted_count) if weighted_count > 0 else None
        ),
        "within_bin_unweighted_mean_rho": (
            float(np.mean(unweighted_rhos)) if unweighted_rhos else None
        ),
        "n_qualifying_nonzero_bins": int(len(unweighted_rhos)),
        "by_exponent_bin": by_bin,
    }


def compute_stratified_param_spearman(
    f_mat: torch.Tensor,
    dw2_mat: torch.Tensor,
    w_a_mat: torch.Tensor,
    min_bin_count: int = 1000,
) -> Dict[str, Any]:
    """Parameterwise Spearman(F_ij, DeltaW_ij^2) overall AND stratified by |W_A| bf16 exponent bin.

    Within each bin `2^e <= |W_A| < 2^(e+1)`, the bf16 ULP step size `2^(e-7)` is strictly
    constant, removing |W_A|-scale quantization confounding.
    """
    cache = precompute_stratified_param_spearman_cache(f_mat, w_a_mat, min_bin_count=min_bin_count)
    return compute_stratified_param_spearman_from_cache(cache, dw2_mat, include_w_dw2=True)


def select_stratified_target_positions(
    seq_specs: Sequence[SeqSpec],
    positions_per_seq: int,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Deterministically select `positions_per_seq` stratified target indices `(seq_idx, target_pos)` per seq.

    For each sequence with valid target range `[completion_start, seq_len)`, partitions
    the valid range into `positions_per_seq` contiguous strata and draws one position uniformly
    per stratum. Guarantees distinct positions whenever `n_valid >= positions_per_seq`.
    """
    if positions_per_seq < 1:
        raise ValueError(f"positions_per_seq must be >= 1, got {positions_per_seq}")
    rng = np.random.default_rng(int(seed))
    selected: List[Tuple[int, int]] = []

    for seq_idx, spec in enumerate(seq_specs):
        start_s = int(spec.completion_start)
        end_s = len(spec.token_ids)
        n_valid = end_s - start_s
        if n_valid <= 0:
            raise ValueError(
                f"SeqSpec {spec.seq_id} has zero valid target tokens (completion_start={start_s}, len={end_s})"
            )
        k = min(int(positions_per_seq), n_valid)
        # Partition [start_s, end_s) into k non-empty contiguous strata
        edges = np.linspace(start_s, end_s, k + 1, dtype=np.int64)
        chosen: List[int] = []
        for s_i in range(k):
            lo = int(edges[s_i])
            hi = int(edges[s_i + 1])
            if hi <= lo:
                hi = lo + 1
            pos = int(rng.integers(lo, hi))
            chosen.append(pos)
        # Deduplicate while preserving order (only possible in degenerate edge cases)
        for pos in sorted(set(chosen)):
            selected.append((seq_idx, pos))
    return selected


def build_wikitext_seq_specs(token_matrix: torch.Tensor) -> List[SeqSpec]:
    """Convert `[N, T]` unpadded WikiText token tensor into `SeqSpec` list (completion_start=1)."""
    if token_matrix.ndim != 2 or token_matrix.shape[1] < 2:
        raise ValueError(f"Expected 2D [N, T>=2] token_matrix, got {tuple(token_matrix.shape)}")
    specs: List[SeqSpec] = []
    arr = token_matrix.detach().cpu().tolist()
    for i, row in enumerate(arr):
        specs.append(SeqSpec(seq_id=i, token_ids=tuple(int(x) for x in row), completion_start=1))
    return specs


def _extract_rollout_list(raw_obj: Any) -> List[Dict[str, Any]]:
    """Extract list of rollout dicts from E3's `v5_2_e3_clean_cot_rollouts.json` or merged E3 JSON."""
    if isinstance(raw_obj, list):
        return [r for r in raw_obj if isinstance(r, dict)]
    if isinstance(raw_obj, dict):
        for key in ("rollouts", "rl_rollouts", "clean_cot_rollouts", "kl_rollouts", "samples", "test_rollouts"):
            val = raw_obj.get(key)
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
            if isinstance(val, dict):
                for sub_key in ("rollouts", "samples", "rl_zero_math"):
                    sub = val.get(sub_key)
                    if isinstance(sub, list) and sub and isinstance(sub[0], dict):
                        return sub
        if "rl_zero_math" in raw_obj:
            sub = raw_obj["rl_zero_math"]
            if isinstance(sub, list):
                return sub
            if isinstance(sub, dict):
                return _extract_rollout_list(sub)
    raise ValueError("Could not locate rollout list in CoT rollouts JSON")


def _extract_rollouts_smoke_flag(raw_obj: Any) -> Optional[bool]:
    """Extract explicit boolean `smoke` flag from CoT rollouts JSON if present."""
    if isinstance(raw_obj, dict):
        if "smoke" in raw_obj:
            val = raw_obj["smoke"]
            return val if isinstance(val, bool) else None
        cfg = raw_obj.get("config")
        if isinstance(cfg, dict) and "smoke" in cfg:
            val = cfg["smoke"]
            return val if isinstance(val, bool) else None
    return None


def validate_and_hash_cot_rollouts_file(
    cot_rollouts_path: Optional[Path],
    n_cot_seqs: int,
    smoke: bool,
) -> Dict[str, Any]:
    """Strict pre-shard validation & exact content SHA-256 hashing of `--cot_rollouts_path`.

    In full (non-smoke) Part 2 runs:
      - Requires `--cot_rollouts_path` (fails loudly instead of silently skipping GSM8K).
      - Reads the rollout JSON and verifies explicit `smoke == False`.
      - Hard-asserts `len(rollouts) >= n_cot_seqs` (and usable token-ID rollout count >= `n_cot_seqs`
        when saved token IDs are present).
      - Returns exact 64-hex raw-byte file content SHA-256 to embed in `part2_cfg` / `config_hash`.
    In smoke runs:
      - Allows `cot_rollouts_path is None`; when provided, validates existence and embeds content SHA-256.
    """
    if cot_rollouts_path is None:
        if not smoke:
            raise ValueError(
                "--cot_rollouts_path is required for full (non-smoke) Part 2 runs; "
                "refusing to silently skip GSM8K CoT Fisher."
            )
        return {
            "cot_rollouts_path": None,
            "cot_rollouts_sha256": None,
            "cot_rollouts_smoke_flag": None,
            "cot_rollouts_n_raw": 0,
        }

    path = Path(cot_rollouts_path)
    if not path.exists():
        raise FileNotFoundError(f"CoT rollouts file not found: {path}")

    content_sha256 = compute_file_sha256(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    rollouts = _extract_rollout_list(raw)
    rollout_smoke = _extract_rollouts_smoke_flag(raw)

    if not smoke:
        if rollout_smoke is not False:
            raise ValueError(
                f"Full (non-smoke) Part 2 requires CoT rollouts with explicit smoke == False "
                f"in {path}, got smoke={rollout_smoke!r}."
            )
        if len(rollouts) < int(n_cot_seqs):
            raise ValueError(
                f"Full (non-smoke) Part 2 requires len(rollouts) >= {int(n_cot_seqs)} "
                f"in {path}, found only {len(rollouts)}."
            )
        if all("prompt_token_ids" in r and "generated_token_ids" in r for r in rollouts):
            n_usable = sum(
                1 for r in rollouts
                if len(r["prompt_token_ids"]) >= 1 and len(r["generated_token_ids"]) >= 2
            )
            if n_usable < int(n_cot_seqs):
                raise ValueError(
                    f"Full (non-smoke) Part 2 requires at least {int(n_cot_seqs)} usable non-short "
                    f"CoT rollouts in {path}, found only {n_usable} (raw={len(rollouts)})."
                )
    else:
        if not rollouts:
            raise ValueError(f"No rollout entries found in {path}")

    return {
        "cot_rollouts_path": str(path.resolve()),
        "cot_rollouts_sha256": content_sha256,
        "cot_rollouts_smoke_flag": rollout_smoke,
        "cot_rollouts_n_raw": int(len(rollouts)),
    }


def load_e3_cot_rollouts(
    path: Path,
    tokenizer: Optional[Any] = None,
    n_seqs: int = 64,
    max_cot_len: int = DEFAULT_MAX_COT_LEN,
    require_full_count: bool = False,
    require_non_smoke: bool = False,
) -> Tuple[List[SeqSpec], Dict[str, Any]]:
    """Load E3's clean GSM8K CoT rollouts, scoring completion tokens ONLY and capping at `max_cot_len`.

    Prefers exact saved `prompt_token_ids` + `generated_token_ids` (zero re-tokenization drift).
    Logs exact `n_capped_seqs`, content SHA-256, length distribution, and total scored completion tokens.
    """
    if not path.exists():
        raise FileNotFoundError(f"CoT rollouts file not found: {path}")
    content_sha256 = compute_file_sha256(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    rollout_smoke = _extract_rollouts_smoke_flag(raw)
    if require_non_smoke and rollout_smoke is not False:
        raise ValueError(
            f"Expected non-smoke CoT rollouts (smoke == False) in {path}, got smoke={rollout_smoke!r}"
        )
    rollouts = _extract_rollout_list(raw)
    if not rollouts:
        raise RuntimeError(f"No rollout entries found in {path}")
    if require_full_count and len(rollouts) < int(n_seqs):
        raise ValueError(
            f"Expected at least {int(n_seqs)} CoT rollouts in {path}, found only {len(rollouts)}"
        )

    specs: List[SeqSpec] = []
    n_capped = 0
    n_skipped_short = 0
    used_token_ids_directly = 0
    used_text_fallback = 0
    seq_lens: List[int] = []
    comp_lens: List[int] = []

    for idx, r in enumerate(rollouts):
        if len(specs) >= int(n_seqs):
            break

        if "prompt_token_ids" in r and "generated_token_ids" in r:
            p_ids = [int(x) for x in r["prompt_token_ids"]]
            g_ids = [int(x) for x in r["generated_token_ids"]]
            used_token_ids_directly += 1
        elif tokenizer is not None and ("prompt" in r and ("completion" in r or "raw_text" in r)):
            p_ids = [int(x) for x in tokenizer.encode(str(r["prompt"]), add_special_tokens=False)]
            comp_text = str(r.get("completion") if r.get("completion") is not None else r.get("raw_text", ""))
            g_ids = [int(x) for x in tokenizer.encode(comp_text, add_special_tokens=False)]
            used_text_fallback += 1
        else:
            raise ValueError(
                f"Rollout {idx} missing prompt_token_ids/generated_token_ids (and no tokenizer/text fallback)"
            )

        if len(p_ids) < 1 or len(g_ids) < 2:
            n_skipped_short += 1
            continue

        full_ids = p_ids + g_ids
        if len(full_ids) > int(max_cot_len):
            if len(p_ids) >= int(max_cot_len) - 1:
                raise ValueError(
                    f"Rollout {idx} prompt length {len(p_ids)} exceeds max_cot_len={max_cot_len}"
                )
            full_ids = full_ids[: int(max_cot_len)]
            n_capped += 1

        comp_start = len(p_ids)
        n_comp = len(full_ids) - comp_start
        if n_comp < 2:
            n_skipped_short += 1
            continue

        specs.append(SeqSpec(seq_id=len(specs), token_ids=tuple(full_ids), completion_start=comp_start))
        seq_lens.append(len(full_ids))
        comp_lens.append(n_comp)

    if len(specs) < int(n_seqs):
        if require_full_count:
            raise ValueError(
                f"Full run required {int(n_seqs)} valid GSM8K CoT sequences from {path}, "
                f"but loaded only {len(specs)} (skipped_short={n_skipped_short})"
            )
        _log(
            f"WARNING: Requested {n_seqs} GSM8K CoT sequences from {path}, loaded {len(specs)} "
            f"(skipped_short={n_skipped_short})"
        )
    if not specs:
        raise RuntimeError(f"Zero valid GSM8K CoT sequences loaded from {path}")

    meta = {
        "cot_rollouts_path": str(path),
        "cot_rollouts_sha256": content_sha256,
        "cot_source_smoke": rollout_smoke,
        "cot_source_schema_version": raw.get("schema_version") if isinstance(raw, dict) else None,
        "cot_source_config_hash": raw.get("config_hash") if isinstance(raw, dict) else None,
        "n_seqs_requested": int(n_seqs),
        "n_seqs_loaded": int(len(specs)),
        "n_skipped_short": int(n_skipped_short),
        "max_cot_len": int(max_cot_len),
        "n_capped_seqs": int(n_capped),
        "used_saved_token_ids_count": int(used_token_ids_directly),
        "used_text_fallback_count": int(used_text_fallback),
        "min_seq_len": int(min(seq_lens)),
        "median_seq_len": float(np.median(seq_lens)),
        "max_seq_len": int(max(seq_lens)),
        "min_completion_tokens": int(min(comp_lens)),
        "median_completion_tokens": float(np.median(comp_lens)),
        "total_completion_tokens": int(sum(comp_lens)),
    }
    return specs, meta


# ---------------------------------------------------------------------------
# Part 2 Model Forward & All 4 Pure-fp32 Diagonal Fisher Estimators
# ---------------------------------------------------------------------------

def _model_accepts_kwarg(model: nn.Module, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return kwarg_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _promote_min_fp32(t: torch.Tensor) -> torch.Tensor:
    """Promote tensors below fp32 to fp32 while preserving fp64 when explicitly running in fp64."""
    return t if t.dtype == torch.float64 else t.to(torch.float32)


def _forward_last_token_logits_fp32(
    model: nn.Module,
    prefix_ids: torch.Tensor,
    accepts_use_cache: bool,
    accepts_logits_to_keep: bool,
) -> torch.Tensor:
    """Compute exact fp32 (or fp64 if model is fp64) next-token logits `[B, V]` ONLY at the last prefix position.

    Avoids materializing `[B, T, V]` lm_head output over the prefix (massive VRAM & compute win).
    """
    if accepts_logits_to_keep:
        kwargs: Dict[str, Any] = {"logits_to_keep": 1}
        if accepts_use_cache:
            kwargs["use_cache"] = False
        out = model(input_ids=prefix_ids, **kwargs)
        return _promote_min_fp32(out.logits[:, -1, :])

    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if isinstance(base_model, nn.Module) and isinstance(lm_head, nn.Module):
        base_kwargs: Dict[str, Any] = {}
        if _model_accepts_kwarg(base_model, "use_cache"):
            base_kwargs["use_cache"] = False
        base_out = base_model(input_ids=prefix_ids, **base_kwargs)
        h = base_out.last_hidden_state if hasattr(base_out, "last_hidden_state") else base_out[0]
        return _promote_min_fp32(lm_head(h[:, -1, :]))

    kwargs2: Dict[str, Any] = {"use_cache": False} if accepts_use_cache else {}
    out = model(input_ids=prefix_ids, **kwargs2)
    return _promote_min_fp32(out.logits[:, -1, :])


def _forward_scored_slice_logits_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    start_logit_idx: int,
    end_logit_idx: int,
    accepts_use_cache: bool,
) -> torch.Tensor:
    """Compute exact fp32 (or fp64 if model is fp64) logits ONLY for positions `[start_logit_idx : end_logit_idx]`.

    Saves lm_head VRAM on long CoT sequences by skipping prompt-position projection!
    """
    base_model = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if isinstance(base_model, nn.Module) and isinstance(lm_head, nn.Module):
        base_kwargs: Dict[str, Any] = {}
        if _model_accepts_kwarg(base_model, "use_cache"):
            base_kwargs["use_cache"] = False
        base_out = base_model(input_ids=input_ids, **base_kwargs)
        h = base_out.last_hidden_state if hasattr(base_out, "last_hidden_state") else base_out[0]
        return _promote_min_fp32(lm_head(h[:, start_logit_idx:end_logit_idx, :]))

    kwargs: Dict[str, Any] = {"use_cache": False} if accepts_use_cache else {}
    out = model(input_ids=input_ids, **kwargs)
    return _promote_min_fp32(out.logits[:, start_logit_idx:end_logit_idx, :])


def _init_param_half_accumulators(
    probe_params: Mapping[int, Mapping[str, nn.Parameter]],
    device: torch.device,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
    """Allocate split-half squared-gradient accumulators in strict `torch.float64` (zero summation drift)."""
    half_a: Dict[int, Dict[str, torch.Tensor]] = {}
    half_b: Dict[int, Dict[str, torch.Tensor]] = {}
    for l, p_dict in probe_params.items():
        half_a[l] = {p: torch.zeros_like(param, dtype=torch.float64, device=device) for p, param in p_dict.items()}
        half_b[l] = {p: torch.zeros_like(param, dtype=torch.float64, device=device) for p, param in p_dict.items()}
    return half_a, half_b


def _infer_fisher_out_dtype(
    probe_params: Mapping[int, Mapping[str, nn.Parameter]],
) -> torch.dtype:
    for p_dict in probe_params.values():
        for param in p_dict.values():
            return torch.float64 if param.dtype == torch.float64 else torch.float32
    return torch.float32


def _finalize_half_accumulators(
    half_a: Mapping[int, Mapping[str, torch.Tensor]],
    half_b: Mapping[int, Mapping[str, torch.Tensor]],
    count_a: float,
    count_b: float,
    out_dtype: torch.dtype = torch.float32,
) -> Dict[str, Dict[int, Dict[str, torch.Tensor]]]:
    """Normalize fp64 split-half and combined parameterwise Fisher matrices on CPU."""
    denom_a = max(float(count_a), 1.0)
    denom_b = max(float(count_b), 1.0)
    denom_all = max(float(count_a + count_b), 1.0)

    out_full: Dict[int, Dict[str, torch.Tensor]] = {}
    out_a: Dict[int, Dict[str, torch.Tensor]] = {}
    out_b: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in sorted(half_a.keys()):
        out_full[l] = {}
        out_a[l] = {}
        out_b[l] = {}
        for p in PROJECTIONS:
            sa = half_a[l][p].detach().to(device="cpu", dtype=torch.float64)
            sb = half_b[l][p].detach().to(device="cpu", dtype=torch.float64)
            out_a[l][p] = (sa / denom_a).to(dtype=out_dtype)
            out_b[l][p] = (sb / denom_b).to(dtype=out_dtype)
            out_full[l][p] = ((sa + sb) / denom_all).to(dtype=out_dtype)
    return {"full": out_full, "half_A": out_a, "half_B": out_b}


def param_fisher_to_neuron_fisher(
    param_fisher: Mapping[int, Mapping[str, torch.Tensor]],
) -> Dict[int, Dict[str, np.ndarray]]:
    """Aggregate parameterwise diagonal Fisher matrices into per-neuron F_jj vectors."""
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for l in sorted(param_fisher.keys()):
        fg = param_fisher[l]["gate_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
        fu = param_fisher[l]["up_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
        fd = param_fisher[l]["down_proj"].detach().to(torch.float64).sum(dim=0).cpu().numpy()
        out[int(l)] = {
            "F_jj_gate": fg,
            "F_jj_up": fu,
            "F_jj_down": fd,
            "F_jj_total": fg + fu + fd,
        }
    return out


def configure_checkpointed_eval_mode(model: nn.Module, adapter: MLPAdapter) -> bool:
    """Keep all dropout/attention/norm children strictly in deterministic eval mode while
    preserving active non-reentrant gradient checkpointing on decoder layers.

    HuggingFace's `GradientCheckpointingLayer` activates checkpointing iff
    `self.gradient_checkpointing and self.training and torch.is_grad_enabled()`. Calling
    `model.eval()` globally would silently disable checkpointing and risk OOM on T=1024 fp32
    sequences. Setting `.training = True` ONLY on checkpoint-enabled decoder layers (leaving
    every child module — including `self_attn` and any `nn.Dropout` — in `.eval()`) keeps
    100% deterministic eval behavior while guaranteeing checkpointing is genuinely active.
    """
    model.eval()
    any_ckpt = False
    for layer in adapter.layers:
        if bool(getattr(layer, "gradient_checkpointing", False)):
            layer.training = True
            any_ckpt = True
    return any_ckpt


def compute_f_exact_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
    positions_per_seq: int = 2,
    seed: int = 42,
    selected_positions: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Estimator 1 (PRIMARY): Literal exact causal per-token empirical diagonal Fisher (`F_exact_tok`).

    Strict B=1 prefix slicing `ids[seq_i, :s]` + last-token `lm_head` projection + exact scalar
    NLL backward. Split-half accumulators (`half_A`, `half_B`) are assigned by sequence parity
    (`seq_i % 2`) for zero within-sequence correlation leakage.
    """
    enforce_fp32_precision()
    layers = [int(l) for l in probe_layers]
    configure_checkpointed_eval_mode(model, adapter)
    probe_params = enable_probe_mlp_grads_only(model, adapter, layers)

    positions = (
        list(selected_positions)
        if selected_positions is not None
        else select_stratified_target_positions(seq_specs, positions_per_seq=positions_per_seq, seed=seed)
    )
    if not positions:
        raise ValueError("No target positions selected for F_exact_tok")

    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    accepts_ltk = _model_accepts_kwarg(model, "logits_to_keep")
    half_a, half_b = _init_param_half_accumulators(probe_params, device=device)

    count_a = 0
    count_b = 0
    nll_sum = 0.0
    prefix_lens: List[int] = []

    try:
        for step_idx, (seq_idx, target_pos) in enumerate(positions):
            spec = seq_specs[int(seq_idx)]
            s = int(target_pos)
            if not (spec.completion_start <= s < len(spec.token_ids)):
                raise ValueError(
                    f"Target pos {s} out of valid range [{spec.completion_start}, {len(spec.token_ids)})"
                )
            prefix = torch.tensor([spec.token_ids[:s]], dtype=torch.long, device=device)  # [1, s]
            target = torch.tensor([spec.token_ids[s]], dtype=torch.long, device=device)   # [1]
            prefix_lens.append(s)

            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None

            with torch.enable_grad():
                logits_s = _forward_last_token_logits_fp32(
                    model, prefix, accepts_use_cache=accepts_use_cache, accepts_logits_to_keep=accepts_ltk
                )
                ell_s = F.cross_entropy(logits_s, target, reduction="sum")
                ell_s.backward()

            nll_sum += float(ell_s.detach().item())
            acc_target = half_a if (int(seq_idx) % 2 == 0) else half_b
            if int(seq_idx) % 2 == 0:
                count_a += 1
            else:
                count_b += 1

            with torch.no_grad():
                for l in layers:
                    for p_name, param in probe_params[l].items():
                        if param.grad is None:
                            raise RuntimeError(f"Missing grad in F_exact_tok at L{l}.{p_name}")
                        g64 = param.grad.detach().to(torch.float64)
                        acc_target[l][p_name].addcmul_(g64, g64)
                        param.grad = None

            if (step_idx + 1) % 32 == 0 or (step_idx + 1) == len(positions):
                _log(
                    f"F_exact_tok progress: {step_idx + 1}/{len(positions)} tokens "
                    f"(mean NLL={nll_sum / (step_idx + 1):.4f})"
                )
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    out_dtype = _infer_fisher_out_dtype(probe_params)
    est = _finalize_half_accumulators(half_a, half_b, count_a=count_a, count_b=count_b, out_dtype=out_dtype)
    del half_a, half_b
    meta = {
        "estimator": "F_exact_tok",
        "estimator_role": "primary_exact_causal_per_token_empirical_diagonal_fisher",
        "batch_size": 1,
        "n_tokens_total": int(count_a + count_b),
        "n_tokens_half_A": int(count_a),
        "n_tokens_half_B": int(count_b),
        "positions_per_seq": int(positions_per_seq),
        "mean_nll": float(nll_sum / max(count_a + count_b, 1)),
        "mean_prefix_len": float(np.mean(prefix_lens)),
        "max_prefix_len": int(max(prefix_lens)),
    }
    return est, meta


def compute_f_true_sampled_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
    positions_per_seq: int = 1,
    seed: int = 43,
    selected_positions: Optional[Sequence[Tuple[int, int]]] = None,
    fixed_sampled_targets: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Estimator 2: Literal exact model-sampled conditional Fisher (`F_true_sampled_tok`).

    Identical strict B=1 prefix-sliced single-token backward, sampling
    y_tilde ~ Categorical(softmax(logits_{s-1})) instead of the observed target token.
    """
    enforce_fp32_precision()
    layers = [int(l) for l in probe_layers]
    configure_checkpointed_eval_mode(model, adapter)
    probe_params = enable_probe_mlp_grads_only(model, adapter, layers)

    positions = (
        list(selected_positions)
        if selected_positions is not None
        else select_stratified_target_positions(seq_specs, positions_per_seq=positions_per_seq, seed=seed)
    )
    if not positions:
        raise ValueError("No target positions selected for F_true_sampled_tok")
    if fixed_sampled_targets is not None and len(fixed_sampled_targets) != len(positions):
        raise ValueError("fixed_sampled_targets must match len(positions)")

    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    accepts_ltk = _model_accepts_kwarg(model, "logits_to_keep")
    half_a, half_b = _init_param_half_accumulators(probe_params, device=device)

    count_a = 0
    count_b = 0
    nll_sum = 0.0
    sampled_ids_log: List[int] = []

    try:
        for step_idx, (seq_idx, target_pos) in enumerate(positions):
            spec = seq_specs[int(seq_idx)]
            s = int(target_pos)
            prefix = torch.tensor([spec.token_ids[:s]], dtype=torch.long, device=device)

            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None

            with torch.enable_grad():
                logits_s = _forward_last_token_logits_fp32(
                    model, prefix, accepts_use_cache=accepts_use_cache, accepts_logits_to_keep=accepts_ltk
                )
                if fixed_sampled_targets is not None:
                    y_tilde_int = int(fixed_sampled_targets[step_idx])
                else:
                    probs_cpu = F.softmax(logits_s.detach().to(device="cpu", dtype=torch.float64), dim=-1)
                    probs_cpu = probs_cpu.clamp_min(0.0)
                    probs_cpu = (probs_cpu / probs_cpu.sum(dim=-1, keepdim=True)).to(torch.float32)
                    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(seq_idx) + 31 * s)
                    y_tilde_int = int(torch.multinomial(probs_cpu, num_samples=1, generator=gen).item())
                sampled_ids_log.append(y_tilde_int)
                y_tilde = torch.tensor([y_tilde_int], dtype=torch.long, device=device)
                ell_tilde = F.cross_entropy(logits_s, y_tilde, reduction="sum")
                ell_tilde.backward()

            nll_sum += float(ell_tilde.detach().item())
            acc_target = half_a if (int(seq_idx) % 2 == 0) else half_b
            if int(seq_idx) % 2 == 0:
                count_a += 1
            else:
                count_b += 1

            with torch.no_grad():
                for l in layers:
                    for p_name, param in probe_params[l].items():
                        if param.grad is None:
                            raise RuntimeError(f"Missing grad in F_true_sampled_tok at L{l}.{p_name}")
                        g64 = param.grad.detach().to(torch.float64)
                        acc_target[l][p_name].addcmul_(g64, g64)
                        param.grad = None

            if (step_idx + 1) % 32 == 0 or (step_idx + 1) == len(positions):
                _log(
                    f"F_true_sampled_tok progress: {step_idx + 1}/{len(positions)} tokens "
                    f"(mean sampled NLL={nll_sum / (step_idx + 1):.4f})"
                )
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    out_dtype = _infer_fisher_out_dtype(probe_params)
    est = _finalize_half_accumulators(half_a, half_b, count_a=count_a, count_b=count_b, out_dtype=out_dtype)
    del half_a, half_b
    meta = {
        "estimator": "F_true_sampled_tok",
        "estimator_role": "exact_model_sampled_conditional_per_token_diagonal_fisher",
        "batch_size": 1,
        "n_tokens_total": int(count_a + count_b),
        "n_tokens_half_A": int(count_a),
        "n_tokens_half_B": int(count_b),
        "positions_per_seq": int(positions_per_seq),
        "mean_sampled_nll": float(nll_sum / max(count_a + count_b, 1)),
    }
    return est, meta


def compute_f_pos_local_diag_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Estimator 3 (Diagnostic): Single-GEMM position-local outer product `(G_y^2)^T @ (X^2) / N_tok`.

    Full-sequence B=1 forward/backward with `reduction="sum"` over scored target tokens.
    Checkpoint-safe (`use_reentrant=False`): forward pre-hook overwrites a single per-module
    input slot so recomputation during backward refreshes `X` cleanly before `register_full_backward_pre_hook`
    executes the single GEMM `(G_y^2)^T @ (X^2)`.

    Explicitly labeled a position-local DIAGNOSTIC (contains cross-target terms inside `G_y`
    and drops cross-position cross terms); NOT equivalent to `F_exact_tok`.
    """
    enforce_fp32_precision()
    layers = [int(l) for l in probe_layers]
    configure_checkpointed_eval_mode(model, adapter)
    probe_params = enable_probe_mlp_grads_only(model, adapter, layers)

    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    half_a, half_b = _init_param_half_accumulators(probe_params, device=device)

    saved_x: Dict[Tuple[int, str], torch.Tensor] = {}
    current_half_ref: List[Dict[int, Dict[str, torch.Tensor]]] = [half_a]
    handles: List[Any] = []

    for l in layers:
        mlp = adapter.layers[l].mlp
        for p_name in PROJECTIONS:
            mod = getattr(mlp, p_name)

            def _make_fwd_pre(layer_idx: int, proj: str):
                def _pre(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
                    # Single-slot overwrite makes this 100% safe under use_reentrant=False checkpointing!
                    saved_x[(layer_idx, proj)] = args[0].detach()

                return _pre

            def _make_bwd_pre(layer_idx: int, proj: str):
                def _bwd_pre(
                    _m: nn.Module,
                    grad_output: Tuple[Optional[torch.Tensor], ...],
                ) -> None:
                    g_y = grad_output[0]
                    if g_y is None:
                        raise RuntimeError(f"Missing grad_output in F_pos_local_diag at L{layer_idx}.{proj}")
                    x = saved_x.pop((layer_idx, proj))
                    x2 = x.reshape(-1, x.shape[-1]).to(torch.float64).pow(2)                 # [T, in_dim] fp64
                    g2 = g_y.detach().to(torch.float64).reshape(-1, g_y.shape[-1]).pow(2)    # [T, out_dim] fp64
                    # Single GEMM in fp64: [out_dim, T] @ [T, in_dim] = [out_dim, in_dim]
                    current_half_ref[0][layer_idx][proj].addmm_(g2.t(), x2)

                return _bwd_pre

            handles.append(mod.register_forward_pre_hook(_make_fwd_pre(l, p_name)))
            handles.append(mod.register_full_backward_pre_hook(_make_bwd_pre(l, p_name)))

    tok_count_a = 0
    tok_count_b = 0
    loss_sum = 0.0

    try:
        for seq_idx, spec in enumerate(seq_specs):
            ids = torch.tensor([spec.token_ids], dtype=torch.long, device=device)  # [1, T]
            seq_len = len(spec.token_ids)
            start_logit = int(spec.completion_start) - 1
            end_logit = seq_len - 1
            targets = ids[:, int(spec.completion_start) : seq_len]
            n_scored = int(targets.numel())
            if n_scored < 1:
                raise ValueError(f"SeqSpec {spec.seq_id} has zero scored targets")

            current_half_ref[0] = half_a if (seq_idx % 2 == 0) else half_b
            saved_x.clear()
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None

            with torch.enable_grad():
                logits_scored = _forward_scored_slice_logits_fp32(
                    model,
                    ids,
                    start_logit_idx=start_logit,
                    end_logit_idx=end_logit,
                    accepts_use_cache=accepts_use_cache,
                )
                loss = F.cross_entropy(
                    logits_scored.reshape(-1, logits_scored.shape[-1]),
                    targets.reshape(-1),
                    reduction="sum",
                )
                loss.backward()

            loss_sum += float(loss.detach().item())
            if seq_idx % 2 == 0:
                tok_count_a += n_scored
            else:
                tok_count_b += n_scored

            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            saved_x.clear()

            if (seq_idx + 1) % 16 == 0 or (seq_idx + 1) == len(seq_specs):
                _log(
                    f"F_pos_local_diag progress: {seq_idx + 1}/{len(seq_specs)} seqs "
                    f"(mean NLL={loss_sum / max(tok_count_a + tok_count_b, 1):.4f})"
                )
    finally:
        for h in handles:
            h.remove()
        saved_x.clear()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    out_dtype = _infer_fisher_out_dtype(probe_params)
    est = _finalize_half_accumulators(half_a, half_b, count_a=tok_count_a, count_b=tok_count_b, out_dtype=out_dtype)
    del half_a, half_b
    meta = {
        "estimator": "F_pos_local_diag",
        "estimator_role": "position_local_diagnostic_NOT_exact_per_token_fisher",
        "diagnostic_caveat": (
            "Single-GEMM (G_y^2)^T @ (X^2) / N_tok from reduction='sum' backward; includes "
            "cross-target terms inside G_y and omits cross-position gradient cross terms. "
            "Reported strictly as a diagnostic alongside primary F_exact_tok."
        ),
        "batch_size": 1,
        "n_seqs": int(len(seq_specs)),
        "total_scored_tokens": int(tok_count_a + tok_count_b),
        "scored_tokens_half_A": int(tok_count_a),
        "scored_tokens_half_B": int(tok_count_b),
        "mean_nll": float(loss_sum / max(tok_count_a + tok_count_b, 1)),
    }
    return est, meta


def compute_f_seq_mean_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
    capture_act_stats: bool = True,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Optional[Dict[int, Dict[str, np.ndarray]]], Dict[str, Any]]:
    """Estimator 4 (V5.1 Reconciliation): Full-sequence B=1 `reduction="mean"` squared gradient.

    Optionally captures MLP activations on the exact scored positions (`completion_start-1 : T-1`)
    during the same pass to compute clean `F1`, `mean_a2`, and `kurtosis` with zero extra forward passes.
    """
    enforce_fp32_precision()
    layers = [int(l) for l in probe_layers]
    configure_checkpointed_eval_mode(model, adapter)
    probe_params = enable_probe_mlp_grads_only(model, adapter, layers)

    accepts_use_cache = _model_accepts_kwarg(model, "use_cache")
    half_a, half_b = _init_param_half_accumulators(probe_params, device=device)

    captured_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    act_handles: List[Any] = []
    # Track current sequence's scored activation slice [start_logit, end_logit) and prevent double-capture on ckpt recompute
    seq_slice_state: Dict[str, Any] = {"start": 0, "end": 0, "captured_this_seq": set()}

    if capture_act_stats:
        for l in layers:
            down_mod = adapter._down_proj_module(l)

            def _make_act_hook(layer_idx: int):
                def _hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
                    if layer_idx in seq_slice_state["captured_this_seq"]:
                        return
                    seq_slice_state["captured_this_seq"].add(layer_idx)
                    s0 = int(seq_slice_state["start"])
                    s1 = int(seq_slice_state["end"])
                    a_slice = args[0][:, s0:s1, :].detach().to(device="cpu", dtype=torch.float32)
                    captured_acts[layer_idx].append(a_slice.reshape(-1, adapter.d_mlp))

                return _hook

            act_handles.append(down_mod.register_forward_pre_hook(_make_act_hook(l)))

    count_a = 0
    count_b = 0
    nll_tok_sum = 0.0
    total_scored_tokens = 0

    try:
        for seq_idx, spec in enumerate(seq_specs):
            ids = torch.tensor([spec.token_ids], dtype=torch.long, device=device)
            seq_len = len(spec.token_ids)
            start_logit = int(spec.completion_start) - 1
            end_logit = seq_len - 1
            targets = ids[:, int(spec.completion_start) : seq_len]
            n_scored = int(targets.numel())
            if n_scored < 1:
                raise ValueError(f"SeqSpec {spec.seq_id} has zero scored targets")

            seq_slice_state["start"] = start_logit
            seq_slice_state["end"] = end_logit
            seq_slice_state["captured_this_seq"] = set()

            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None

            with torch.enable_grad():
                logits_scored = _forward_scored_slice_logits_fp32(
                    model,
                    ids,
                    start_logit_idx=start_logit,
                    end_logit_idx=end_logit,
                    accepts_use_cache=accepts_use_cache,
                )
                loss = F.cross_entropy(
                    logits_scored.reshape(-1, logits_scored.shape[-1]),
                    targets.reshape(-1),
                    reduction="mean",
                )
                loss.backward()

            nll_tok_sum += float(loss.detach().item()) * n_scored
            total_scored_tokens += n_scored
            acc_target = half_a if (seq_idx % 2 == 0) else half_b
            if seq_idx % 2 == 0:
                count_a += 1
            else:
                count_b += 1

            with torch.no_grad():
                for l in layers:
                    for p_name, param in probe_params[l].items():
                        if param.grad is None:
                            raise RuntimeError(f"Missing grad in F_seq_mean at L{l}.{p_name}")
                        g64 = param.grad.detach().to(torch.float64)
                        acc_target[l][p_name].addcmul_(g64, g64)
                        param.grad = None

            if (seq_idx + 1) % 16 == 0 or (seq_idx + 1) == len(seq_specs):
                _log(
                    f"F_seq_mean progress: {seq_idx + 1}/{len(seq_specs)} seqs "
                    f"(mean NLL={nll_tok_sum / max(total_scored_tokens, 1):.4f})"
                )
    finally:
        for h in act_handles:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    out_dtype = _infer_fisher_out_dtype(probe_params)
    est = _finalize_half_accumulators(half_a, half_b, count_a=count_a, count_b=count_b, out_dtype=out_dtype)
    del half_a, half_b

    act_stats_by_layer: Optional[Dict[int, Dict[str, np.ndarray]]] = None
    if capture_act_stats:
        act_stats_by_layer = {}
        for l in layers:
            act_flat = torch.cat(captured_acts[l], dim=0)
            act_stats_by_layer[l] = compute_activation_stats_fp32(act_flat, top_frac=0.01)
            captured_acts[l].clear()

    meta = {
        "estimator": "F_seq_mean",
        "estimator_role": "v5_1_reconciliation_per_sequence_mean_loss_grad_sq",
        "batch_size": 1,
        "n_seqs_total": int(count_a + count_b),
        "n_seqs_half_A": int(count_a),
        "n_seqs_half_B": int(count_b),
        "total_scored_tokens": int(total_scored_tokens),
        "mean_nll": float(nll_tok_sum / max(total_scored_tokens, 1)),
    }
    return est, act_stats_by_layer, meta


# ---------------------------------------------------------------------------
# Part 2 Evaluation: Split-Half Reliability, Cross-Estimator, & Stratified Correlations
# ---------------------------------------------------------------------------

def evaluate_fisher_estimator_full(
    est_name: str,
    est_halves: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    est_meta: Mapping[str, Any],
    act_stats_by_layer: Mapping[int, Mapping[str, np.ndarray]],
    w_base: Mapping[int, Mapping[str, torch.Tensor]],
    dw_by_transition: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    model_a_null_dw_by_transition: Optional[Mapping[str, Mapping[int, Mapping[str, List[torch.Tensor]]]]] = None,
    reference_f_exact: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    min_bin_count: int = 1000,
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evaluate one Fisher estimator: split-half r_half & r_SB, cross-estimator vs F_exact_tok,
    within-layer macro means, pooled (44,032 neurons), and parameterwise |W_A|-exponent-stratified
    Spearman(F_ij, DeltaW_ij^2) vs observed transitions & Model A bf16 null."""
    compute_dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    layers = sorted(int(l) for l in est_halves["full"].keys())

    neuron_full = param_fisher_to_neuron_fisher(est_halves["full"])
    neuron_a = param_fisher_to_neuron_fisher(est_halves["half_A"])
    neuron_b = param_fisher_to_neuron_fisher(est_halves["half_B"])
    ref_neuron = param_fisher_to_neuron_fisher(reference_f_exact) if reference_f_exact is not None else None

    # Precompute per-neuron dw2 for each transition
    dw2_neuron_by_trans: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for t_name, dw_layers in dw_by_transition.items():
        dw2_neuron_by_trans[t_name] = {}
        for l in layers:
            dg2 = dw_layers[l]["gate_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
            du2 = dw_layers[l]["up_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
            dd2 = dw_layers[l]["down_proj"].detach().to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
            dw2_neuron_by_trans[t_name][l] = {
                "dw2_gate": dg2,
                "dw2_up": du2,
                "dw2_down": dd2,
                "dw2_total": dg2 + du2 + dd2,
            }

    # 1. Split-half reliability (neuron-level AND parameterwise, per layer & macro mean)
    split_half_by_layer: Dict[str, Any] = {}
    neuron_r_half_list: List[float] = []
    param_r_half_list: List[float] = []

    cross_vs_exact_by_layer: Dict[str, Any] = {}
    cross_neuron_rhos: List[float] = []
    cross_param_rhos: List[float] = []

    per_layer_out: Dict[str, Any] = {}

    for l in layers:
        sp_n = compute_spearman_safe(neuron_a[l]["F_jj_total"], neuron_b[l]["F_jj_total"])
        neuron_r_half_list.append(sp_n["rho"])

        proj_sh: Dict[str, Any] = {}
        proj_cross: Dict[str, Any] = {}
        for p_name in PROJECTIONS:
            fa_t = est_halves["half_A"][l][p_name].to(compute_dev)
            fb_t = est_halves["half_B"][l][p_name].to(compute_dev)
            sp_p = compute_spearman_exact_torch(fa_t, fb_t)
            proj_sh[p_name] = {
                "r_half": sp_p["rho"],
                "r_SB": spearman_brown(sp_p["rho"]),
                "pval": sp_p["pval"],
            }
            param_r_half_list.append(sp_p["rho"])
            del fa_t, fb_t

            if reference_f_exact is not None:
                f_cur = est_halves["full"][l][p_name].to(compute_dev)
                f_ref = reference_f_exact[l][p_name].to(compute_dev)
                sp_c = compute_spearman_exact_torch(f_cur, f_ref)
                proj_cross[p_name] = sp_c
                cross_param_rhos.append(sp_c["rho"])
                del f_cur, f_ref

        split_half_by_layer[f"L{l}"] = {
            "neuron_F_jj_total": {
                "r_half": sp_n["rho"],
                "r_SB": spearman_brown(sp_n["rho"]),
                "pval": sp_n["pval"],
            },
            "param_by_projection": proj_sh,
            "param_mean_r_half": float(np.mean([proj_sh[p]["r_half"] for p in PROJECTIONS])),
            "param_mean_r_SB": spearman_brown(float(np.mean([proj_sh[p]["r_half"] for p in PROJECTIONS]))),
        }

        if ref_neuron is not None:
            sp_cn = compute_spearman_safe(neuron_full[l]["F_jj_total"], ref_neuron[l]["F_jj_total"])
            cross_neuron_rhos.append(sp_cn["rho"])
            cross_vs_exact_by_layer[f"L{l}"] = {
                "neuron_spearman_vs_F_exact_tok": sp_cn,
                "param_spearman_vs_F_exact_tok": proj_cross,
                "param_mean_rho_vs_F_exact_tok": float(np.mean([proj_cross[p]["rho"] for p in PROJECTIONS])),
            }

        # Neuron-level Fisher vs activations & transitions for layer l
        f_tot = neuron_full[l]["F_jj_total"]
        f1 = np.asarray(act_stats_by_layer[l]["f1_top1pct"], dtype=np.float64)
        mean_a2 = np.asarray(act_stats_by_layer[l]["mean_a2"], dtype=np.float64)
        kurt = np.asarray(act_stats_by_layer[l]["kurtosis"], dtype=np.float64)

        # Parameterwise overall + |W_A| exponent-stratified Spearman per projection:
        # Build invariant |W_A| exponent bins & F_ij ranks ONCE per (layer, proj) outside BOTH
        # the transition loop AND the Model A null-draw loop!
        param_by_trans_proj: Dict[str, Dict[str, Any]] = {t_name: {} for t_name in dw_by_transition}
        model_a_by_trans_proj: Dict[str, Dict[str, Any]] = {t_name: {} for t_name in dw_by_transition}
        for p_name in PROJECTIONS:
            f_dev = est_halves["full"][l][p_name].to(compute_dev)
            wa_dev = w_base[l][p_name].to(compute_dev)
            strat_cache = precompute_stratified_param_spearman_cache(
                f_dev, wa_dev, min_bin_count=min_bin_count
            )
            del f_dev, wa_dev

            for t_name, dw_layers in dw_by_transition.items():
                dw2_dev = dw_layers[l][p_name].to(compute_dev).pow(2)
                param_by_trans_proj[t_name][p_name] = compute_stratified_param_spearman_from_cache(
                    strat_cache, dw2_dev, include_w_dw2=True
                )
                del dw2_dev

                # Model A bf16-rounded null comparison (reuses identical cached bins & F_ij ranks!)
                if (
                    model_a_null_dw_by_transition is not None
                    and t_name in model_a_null_dw_by_transition
                    and l in model_a_null_dw_by_transition[t_name]
                    and p_name in model_a_null_dw_by_transition[t_name][l]
                ):
                    null_draws = model_a_null_dw_by_transition[t_name][l][p_name]
                    null_overall_rhos: List[float] = []
                    null_within_w_rhos: List[Optional[float]] = []
                    null_by_bin_accum: Dict[str, List[float]] = {}
                    for dw_null_k in null_draws:
                        dw2_nk = dw_null_k.to(compute_dev).pow(2)
                        res_nk = compute_stratified_param_spearman_from_cache(
                            strat_cache, dw2_nk, include_w_dw2=False
                        )
                        null_overall_rhos.append(res_nk["overall_spearman_F_vs_dw2"]["rho"])
                        null_within_w_rhos.append(res_nk["within_bin_weighted_mean_rho"])
                        for b_lbl, b_val in res_nk["by_exponent_bin"].items():
                            null_by_bin_accum.setdefault(b_lbl, []).append(b_val["spearman_F_vs_dw2"]["rho"])
                        del dw2_nk
                    model_a_by_trans_proj[t_name][p_name] = {
                        "k_draws": len(null_draws),
                        "overall_spearman_F_vs_dw2": summarize_k_draws(null_overall_rhos),
                        "within_bin_weighted_mean_rho": summarize_k_draws(null_within_w_rhos),
                        "by_exponent_bin": {
                            b_lbl: summarize_k_draws(vals) for b_lbl, vals in null_by_bin_accum.items()
                        },
                    }
            del strat_cache

        layer_trans_out: Dict[str, Any] = {}
        for t_name in dw_by_transition:
            dw2_tot = dw2_neuron_by_trans[t_name][l]["dw2_total"]
            pi_f = compute_pi_loc(f_tot, dw2_tot, top_frac=top_frac)
            pi_f1 = compute_pi_loc(f1, dw2_tot, top_frac=top_frac)
            param_by_proj = param_by_trans_proj[t_name]
            model_a_param_by_proj = model_a_by_trans_proj[t_name]

            layer_trans_out[t_name] = {
                "neuron_spearman_F_vs_dw2": compute_spearman_safe(f_tot, dw2_tot),
                "neuron_loglog_dw2_vs_F": compute_log_log_fit(f_tot, dw2_tot),
                "neuron_pi_loc_fisher": pi_f["pi_loc"],
                "neuron_pi_loc_f1": pi_f1["pi_loc"],
                "neuron_spearman_F1_vs_dw2": compute_spearman_safe(f1, dw2_tot),
                "param_stratified_by_projection": param_by_proj,
                "param_overall_mean_rho": float(
                    np.mean([param_by_proj[p]["overall_spearman_F_vs_dw2"]["rho"] for p in PROJECTIONS])
                ),
                "param_within_bin_weighted_mean_rho": _mean_nonnull(
                    [param_by_proj[p]["within_bin_weighted_mean_rho"] for p in PROJECTIONS]
                ),
                "model_a_null_param_by_projection": model_a_param_by_proj if model_a_param_by_proj else None,
                "model_a_null_overall_mean_rho": (
                    _mean_nonnull([model_a_param_by_proj[p]["overall_spearman_F_vs_dw2"]["mean"] for p in PROJECTIONS])
                    if model_a_param_by_proj
                    else None
                ),
                "model_a_null_within_bin_weighted_mean_rho": (
                    _mean_nonnull([model_a_param_by_proj[p]["within_bin_weighted_mean_rho"]["mean"] for p in PROJECTIONS])
                    if model_a_param_by_proj
                    else None
                ),
            }

        per_layer_out[f"L{l}"] = {
            "layer": l,
            "fisher_vs_activations": {
                "spearman_F_vs_F1": compute_spearman_safe(f_tot, f1),
                "spearman_F_vs_mean_a2": compute_spearman_safe(f_tot, mean_a2),
                "spearman_F_vs_kurtosis": compute_spearman_safe(f_tot, kurt),
                "loglog_F_vs_F1": compute_log_log_fit(f1, f_tot),
                "loglog_F_vs_mean_a2": compute_log_log_fit(mean_a2, f_tot),
                "top8_fisher_vs_f1_jaccard": compute_top_frac_jaccard(f_tot, f1, top_frac=top_frac),
            },
            "transitions": layer_trans_out,
        }

    # 2. Pooled across all 44,032 neurons
    pooled_f = np.concatenate([neuron_full[l]["F_jj_total"] for l in layers], axis=0)
    pooled_f1 = np.concatenate([np.asarray(act_stats_by_layer[l]["f1_top1pct"], dtype=np.float64) for l in layers], axis=0)
    pooled_a2 = np.concatenate([np.asarray(act_stats_by_layer[l]["mean_a2"], dtype=np.float64) for l in layers], axis=0)
    pooled_kurt = np.concatenate([np.asarray(act_stats_by_layer[l]["kurtosis"], dtype=np.float64) for l in layers], axis=0)

    pooled_transitions: Dict[str, Any] = {}
    macro_transitions: Dict[str, Any] = {}
    for t_name in dw_by_transition:
        pooled_dw2 = np.concatenate([dw2_neuron_by_trans[t_name][l]["dw2_total"] for l in layers], axis=0)
        pi_pool_f = compute_pi_loc(pooled_f, pooled_dw2, top_frac=top_frac)
        pi_pool_f1 = compute_pi_loc(pooled_f1, pooled_dw2, top_frac=top_frac)
        pooled_transitions[t_name] = {
            "n_neurons": int(pooled_f.size),
            "spearman_F_vs_dw2": compute_spearman_safe(pooled_f, pooled_dw2),
            "loglog_dw2_vs_F": compute_log_log_fit(pooled_f, pooled_dw2),
            "pi_loc_fisher": pi_pool_f["pi_loc"],
            "pi_loc_f1": pi_pool_f1["pi_loc"],
            "spearman_F1_vs_dw2": compute_spearman_safe(pooled_f1, pooled_dw2),
        }

        macro_transitions[t_name] = {
            "mean_neuron_spearman_F_vs_dw2": float(
                np.mean([per_layer_out[f"L{l}"]["transitions"][t_name]["neuron_spearman_F_vs_dw2"]["rho"] for l in layers])
            ),
            "mean_neuron_pi_loc_fisher": float(
                np.mean([per_layer_out[f"L{l}"]["transitions"][t_name]["neuron_pi_loc_fisher"] for l in layers])
            ),
            "mean_neuron_pi_loc_f1": float(
                np.mean([per_layer_out[f"L{l}"]["transitions"][t_name]["neuron_pi_loc_f1"] for l in layers])
            ),
            "mean_param_overall_spearman_F_vs_dw2": float(
                np.mean([per_layer_out[f"L{l}"]["transitions"][t_name]["param_overall_mean_rho"] for l in layers])
            ),
            "mean_param_within_bin_weighted_spearman_F_vs_dw2": _mean_nonnull(
                [per_layer_out[f"L{l}"]["transitions"][t_name]["param_within_bin_weighted_mean_rho"] for l in layers]
            ),
            "mean_model_a_null_param_overall_spearman_F_vs_dw2": _mean_nonnull(
                [per_layer_out[f"L{l}"]["transitions"][t_name]["model_a_null_overall_mean_rho"] for l in layers]
            ),
            "mean_model_a_null_param_within_bin_weighted_spearman_F_vs_dw2": _mean_nonnull(
                [per_layer_out[f"L{l}"]["transitions"][t_name]["model_a_null_within_bin_weighted_mean_rho"] for l in layers]
            ),
        }

    mean_n_rhalf = float(np.mean(neuron_r_half_list))
    mean_p_rhalf = float(np.mean(param_r_half_list))
    split_half_summary = {
        "mean_neuron_r_half": mean_n_rhalf,
        "mean_neuron_r_SB": spearman_brown(mean_n_rhalf),
        "mean_param_r_half": mean_p_rhalf,
        "mean_param_r_SB": spearman_brown(mean_p_rhalf),
        "by_layer": split_half_by_layer,
    }

    cross_summary = None
    if reference_f_exact is not None:
        cross_summary = {
            "mean_neuron_spearman_vs_F_exact_tok": float(np.mean(cross_neuron_rhos)),
            "mean_param_spearman_vs_F_exact_tok": float(np.mean(cross_param_rhos)),
            "by_layer": cross_vs_exact_by_layer,
        }

    layer_macro_means = {
        "mean_spearman_F_vs_F1": float(
            np.mean([per_layer_out[f"L{l}"]["fisher_vs_activations"]["spearman_F_vs_F1"]["rho"] for l in layers])
        ),
        "mean_spearman_F_vs_mean_a2": float(
            np.mean([per_layer_out[f"L{l}"]["fisher_vs_activations"]["spearman_F_vs_mean_a2"]["rho"] for l in layers])
        ),
        "mean_spearman_F_vs_kurtosis": float(
            np.mean([per_layer_out[f"L{l}"]["fisher_vs_activations"]["spearman_F_vs_kurtosis"]["rho"] for l in layers])
        ),
        "transitions": macro_transitions,
    }

    pooled_out = {
        "n_neurons": int(pooled_f.size),
        "fisher_vs_activations": {
            "spearman_F_vs_F1": compute_spearman_safe(pooled_f, pooled_f1),
            "spearman_F_vs_mean_a2": compute_spearman_safe(pooled_f, pooled_a2),
            "spearman_F_vs_kurtosis": compute_spearman_safe(pooled_f, pooled_kurt),
        },
        "transitions": pooled_transitions,
    }

    return {
        "estimator": est_name,
        "meta": dict(est_meta),
        "split_half_reliability": split_half_summary,
        "cross_estimator_vs_F_exact_tok": cross_summary,
        "layer_macro_means": layer_macro_means,
        "pooled": pooled_out,
        "per_layer": per_layer_out,
    }


# ---------------------------------------------------------------------------
# Unpadded WikiText-103 Loader (Zero Padding Hard Gate)
# ---------------------------------------------------------------------------

def load_unpadded_wikitext103_tokens(
    tokenizer: Any,
    n_docs: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
) -> Tuple[torch.Tensor, int]:
    """Pack WikiText-103 test documents into exact `[n_docs, seq_len]` blocks with ZERO pad tokens."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    texts = [row["text"] for row in ds if row.get("text") and len(row["text"].strip()) > 60]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    use_eos = eos_id is not None and (pad_id is None or int(eos_id) != int(pad_id))

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(texts))

    chunks: List[List[int]] = []
    buf: List[int] = []
    for idx in order:
        ids = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
        if pad_id is not None:
            p_int = int(pad_id)
            ids = [int(t) for t in ids if int(t) != p_int]
        else:
            ids = [int(t) for t in ids]
        if not ids:
            continue
        buf.extend(ids)
        if use_eos:
            buf.append(int(eos_id))
        while len(buf) >= seq_len and len(chunks) < n_docs:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= n_docs:
            break

    if len(chunks) < n_docs:
        raise RuntimeError(f"WikiText-103 produced only {len(chunks)} chunks < requested {n_docs}")

    tokens = torch.tensor(chunks, dtype=torch.long)
    pad_count = int((tokens == int(pad_id)).sum().item()) if pad_id is not None else 0
    assert pad_count == 0, f"Hard gate failed: found {pad_count} pad tokens in WikiText-103 corpus!"
    return tokens, pad_count


# ---------------------------------------------------------------------------
# End-to-End GPU Runners: Part 1 (C3-Hardened) & Part 2 (C4-Hardened)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def capture_activations_corpus_fp32(
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Capture post-nonlinearity MLP activations `a` `[N, T, d_mlp]` strictly in fp32 (zero fp16 rounding)."""
    enforce_fp32_precision()
    layer_list = [int(l) for l in layers]
    buffers: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_list}
    handles: List[Any] = []
    accepts_use_cache = _model_accepts_kwarg(adapter.model, "use_cache")

    for l in layer_list:
        down_mod = adapter._down_proj_module(l)

        def _make_hook(layer_idx: int):
            def _hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
                buffers[layer_idx].append(args[0].detach().to(device="cpu", dtype=torch.float32).clone())

            return _hook

        handles.append(down_mod.register_forward_pre_hook(_make_hook(l)))

    try:
        n = int(input_ids.shape[0])
        for i in range(0, n, int(batch_size)):
            batch = input_ids[i : i + int(batch_size)].to(device)
            kwargs: Dict[str, Any] = {"use_cache": False} if accepts_use_cache else {}
            _ = adapter.model(input_ids=batch, **kwargs)
    finally:
        for h in handles:
            h.remove()

    return {l: torch.cat(chunks, dim=0) for l, chunks in buffers.items()}


def _capture_anchor_f1_etok_fp32(
    stage: StageSpec,
    probe_layers: Sequence[int],
    n_docs: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    resolved_sha: Optional[str] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[str, Any]]:
    """Load anchor stage in pure fp32 (`allow_tf32=False`) at pinned commit SHA to capture WikiText-103 F1 & E_tok."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    enforce_fp32_precision()
    pinned_sha = str(resolved_sha) if resolved_sha is not None else resolve_hf_commit_sha(stage.repo_id, stage.revision)
    _log(f"Loading anchor model {stage.repo_id} @ {pinned_sha} (req={stage.revision}) in pure fp32 for F1/E_tok...")
    tok = AutoTokenizer.from_pretrained(stage.repo_id, revision=pinned_sha)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    wiki_ids, pad_count = load_unpadded_wikitext103_tokens(tok, n_docs=n_docs, seq_len=seq_len, seed=seed)

    model = AutoModelForCausalLM.from_pretrained(
        stage.repo_id,
        revision=pinned_sha,
        torch_dtype=torch.float32,
        device_map=None,
    )
    model.to(device)
    model.eval()
    adapter = MLPAdapter.from_model(model)

    acts = capture_activations_corpus_fp32(adapter, wiki_ids, probe_layers, batch_size=4, device=device)
    f1_by_layer: Dict[int, np.ndarray] = {}
    etok_by_layer: Dict[int, np.ndarray] = {}
    for l in probe_layers:
        li = int(l)
        a_3d = acts[li]
        assert a_3d.dtype == torch.float32, f"Expected pure fp32 anchor activations, got {a_3d.dtype}"
        a_flat = a_3d[:, 1:, :].reshape(-1, adapter.d_mlp)
        q_stats = compute_neuron_f1_and_quantiles(a_flat, top_frac=0.01, q_bulk=0.922)
        f1_by_layer[li] = q_stats["f1_top1pct"]
        etok_by_layer[li] = compute_etok_stratification(a_3d.to(device), wiki_ids.to(device), top_frac=0.01)

    release_model(model)
    meta = {
        "anchor_stage": stage.name,
        "repo_id": stage.repo_id,
        "requested_revision": stage.revision,
        "resolved_commit_sha": pinned_sha,
        "activation_capture_dtype": "float32",
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "pad_count": int(pad_count),
    }
    return f1_by_layer, etok_by_layer, meta


def resolve_part1_stage_commit_shas() -> Dict[Tuple[str, str], str]:
    """Resolve & pin exact immutable HF commit SHAs for all Part 1 stages BEFORE config hashing."""
    resolved: Dict[Tuple[str, str], str] = {}
    for lin_spec in LINEAGE_REGISTRY.values():
        for st in lin_spec["stages"]:
            key = (st.repo_id, st.revision)
            if key not in resolved:
                resolved[key] = resolve_hf_commit_sha(st.repo_id, st.revision)
    return resolved


def build_part1_config(
    probe_layers: Sequence[int],
    k_null: int,
    bisect_steps: int,
    n_docs_anchor: int,
    seed: int,
    smoke: bool,
    resolved_shas: Mapping[Tuple[str, str], str],
) -> Dict[str, Any]:
    """Construct canonical Part 1 config embedding exact pinned HF commit SHAs."""
    return {
        "part": "v5_2_e4_part1_c3_hardened",
        "probe_layers": [int(l) for l in probe_layers],
        "k_null": int(k_null),
        "bisect_steps": int(bisect_steps),
        "top_k_sv": DEFAULT_TOP_K_SV,
        "gram_precision": "fp64",
        "sv_cutoff": "max(1e-10, 1e-6*s_max)",
        "continuous_null_spectral": True,
        "anchor_activation_dtype": "fp32",
        "n_docs_anchor": int(n_docs_anchor),
        "seq_len": DEFAULT_SEQ_LEN,
        "seed": int(seed),
        "smoke": bool(smoke),
        "lineages": {
            lin: [
                (s.name, s.repo_id, s.revision, str(resolved_shas[(s.repo_id, s.revision)]))
                for s in spec["stages"]
            ]
            for lin, spec in LINEAGE_REGISTRY.items()
        },
    }


def run_part1_c3_hardened(
    out_dir: Path,
    probe_layers: Sequence[int] = PROBE_LAYERS,
    k_null: int = DEFAULT_K_NULL,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    smoke: bool = False,
    seed: int = 42,
    device: Optional[torch.device] = None,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Part 1 (C3-Hardened) across all 9 transitions of OLMo-2-1124-7B & OLMo-3-7B."""
    t0 = time.time()
    enforce_fp32_precision()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "_e4_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    compute_dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    layers = [int(l) for l in probe_layers]
    n_docs_anchor = 16 if smoke else 128
    k_eff = min(int(k_null), 2) if smoke else int(k_null)

    # Pin exact HF commit SHAs BEFORE computing config_hash or checking shards
    resolved_shas = resolve_part1_stage_commit_shas()
    part1_cfg = build_part1_config(
        probe_layers=layers,
        k_null=k_eff,
        bisect_steps=bisect_steps,
        n_docs_anchor=n_docs_anchor,
        seed=seed,
        smoke=smoke,
        resolved_shas=resolved_shas,
    )
    cfg_hash = compute_config_hash(part1_cfg)
    part1_shard_path = shard_dir / f"part1_c3_{cfg_hash}.json"
    if (not force) and part1_shard_path.exists():
        _log(f"Loading verified Part 1 shard {part1_shard_path}")
        return load_verified_json_shard(part1_shard_path, cfg_hash)

    _log(
        f"Starting Part 1 (C3-Hardened) | config_hash={cfg_hash} | smoke={smoke} | "
        f"k_null={k_eff} | layers={layers} | device={compute_dev}"
    )

    stages_provenance: Dict[str, Any] = {}
    transitions_out: Dict[str, Any] = {}
    anchor_meta_out: Dict[str, Any] = {}

    for lin_key, lin_spec in LINEAGE_REGISTRY.items():
        stages: Tuple[StageSpec, ...] = lin_spec["stages"]
        transitions: Tuple[Tuple[str, str], ...] = lin_spec["transitions"]
        anchor_name: str = lin_spec["anchor_stage"]

        # 1. Extract probe weights & inspect native shard dtypes for stages needed by uncached transitions
        missing_transitions = [
            (src, dst) for (src, dst) in transitions
            if force or not (shard_dir / f"trans_{lin_key}_{src}_to_{dst}_{cfg_hash}.json").exists()
        ]
        needed_stages = set()
        for src, dst in missing_transitions:
            needed_stages.add(src)
            needed_stages.add(dst)
        if missing_transitions:
            needed_stages.add(anchor_name)

        stage_meta_map: Dict[str, Dict[str, Any]] = {}
        anchor_ref_path = shard_dir / f"anchor_ref_{lin_key}_{cfg_hash}.pt"

        for st in stages:
            pinned_sha = resolved_shas[(st.repo_id, st.revision)]
            w_shard = shard_dir / f"weights_{lin_key}_{st.name}_{cfg_hash}.pt"
            if (not force) and (st.name not in needed_stages):
                stage_meta_map[st.name] = {
                    "repo_id": st.repo_id,
                    "requested_revision": st.revision,
                    "resolved_commit_sha": pinned_sha,
                    "skipped_all_transitions_cached": True,
                }
                _log(f"Skipping {lin_key}:{st.name} download (all transitions using it are cached & verified)")
                continue
            if (not force) and w_shard.exists() and (st.name != anchor_name or anchor_ref_path.exists()):
                loaded = load_verified_pt_shard(w_shard, cfg_hash)
                stage_meta_map[st.name] = loaded["meta"]
                _log(f"Loaded cached {lin_key}:{st.name} (native_dtype={loaded['meta']['native_dtype']})")
                continue

            _log(
                f"Inspecting native dtypes & extracting probe weights for {lin_key}:{st.name} "
                f"({st.repo_id}@{pinned_sha[:10]}, req={st.revision})..."
            )
            w_probe, st_meta = inspect_and_extract_probe_weights_hf(
                st.repo_id, st.revision, layers, resolved_sha=pinned_sha
            )
            save_verified_pt_shard(w_shard, {"weights": w_probe, "meta": st_meta}, cfg_hash)
            stage_meta_map[st.name] = st_meta
            _log(
                f"  -> {lin_key}:{st.name} native_dtype={st_meta['native_dtype']} "
                f"sha={st_meta['resolved_commit_sha'][:10]} ({st_meta['extraction_source']})"
            )

            if st.name == anchor_name:
                f1_map, etok_map, a_meta = _capture_anchor_f1_etok_fp32(
                    st,
                    layers,
                    n_docs=n_docs_anchor,
                    seq_len=DEFAULT_SEQ_LEN,
                    seed=seed,
                    device=compute_dev,
                    resolved_sha=pinned_sha,
                )
                save_verified_pt_shard(
                    anchor_ref_path,
                    {"f1": f1_map, "etok": etok_map, "meta": a_meta},
                    cfg_hash,
                )

            if evict_cache:
                evict_hf_repo_cache(st.repo_id)

        stages_provenance[lin_key] = stage_meta_map
        if missing_transitions:
            anchor_ref = load_verified_pt_shard(anchor_ref_path, cfg_hash)
            anchor_meta_out[lin_key] = anchor_ref["meta"]
        else:
            anchor_ref = None
            anchor_meta_out[lin_key] = {"anchor_stage": anchor_name, "resumed_from_verified_shards": True}

        # 2. Analyze every transition in this lineage (with per-transition config-hashed shards)
        for t_idx, (src, dst) in enumerate(transitions):
            t_key = f"{lin_key}:{src}->{dst}"
            t_shard = shard_dir / f"trans_{lin_key}_{src}_to_{dst}_{cfg_hash}.json"
            if (not force) and t_shard.exists():
                _log(f"Resuming verified transition shard {t_key}")
                transitions_out[t_key] = load_verified_json_shard(t_shard, cfg_hash)
                continue

            _log(
                f"Analyzing {t_key} ({stage_meta_map[src]['native_dtype']}->"
                f"{stage_meta_map[dst]['native_dtype']}, k_null={k_eff})..."
            )
            w_src = load_verified_pt_shard(shard_dir / f"weights_{lin_key}_{src}_{cfg_hash}.pt", cfg_hash)["weights"]
            w_dst = load_verified_pt_shard(shard_dir / f"weights_{lin_key}_{dst}_{cfg_hash}.pt", cfg_hash)["weights"]

            t_res = analyze_transition_v5_2(
                w_a_probe=w_src,
                w_b_probe=w_dst,
                native_dtype_a=stage_meta_map[src]["native_dtype"],
                native_dtype_b=stage_meta_map[dst]["native_dtype"],
                anchor_f1_by_layer=anchor_ref["f1"],
                anchor_etok_by_layer=anchor_ref["etok"],
                probe_layers=layers,
                top_k_sv=DEFAULT_TOP_K_SV,
                k_null=k_eff,
                bisect_steps=bisect_steps,
                seed=seed + t_idx * 10007 + (0 if lin_key == "olmo2" else 500000),
                device=compute_dev,
            )
            t_res["lineage"] = lin_key
            t_res["src_stage"] = src
            t_res["dst_stage"] = dst
            t_res["src_commit_sha"] = stage_meta_map[src]["resolved_commit_sha"]
            t_res["dst_commit_sha"] = stage_meta_map[dst]["resolved_commit_sha"]
            save_verified_json_shard(t_shard, t_res, cfg_hash)
            transitions_out[t_key] = t_res

            s = t_res["summary_across_layers"]
            sp = t_res["spectral_overall"]
            da = t_res["dtype_audit"]
            _log(
                f"  {t_key:24s} | {da['native_dtype_transition']:10s} | "
                f"d_geo={s['d_ang_geodesic_mean']:.5f} ({s['d_ang_geodesic_mean_deg']:.3f} deg) | "
                f"d_ch={s['d_ang_chordal_mean']:.5f} | R_obs={s['R_ang_rad_obs_ratio_of_medians']:.1f} | "
                f"PR={sp['mean_eff_rank_pr']:.1f} | med_kurt={sp['median_of_matrix_median_kurtosis']:.3f} "
                f"({sp['n_matrices_median_kurt_lt_3']}/12 < 3)"
            )
            del w_src, w_dst

    payload = {
        "config_hash": cfg_hash,
        "config": part1_cfg,
        "provenance": collect_provenance(),
        "stages_provenance": stages_provenance,
        "anchor_meta": anchor_meta_out,
        "n_transitions": len(transitions_out),
        "transitions": transitions_out,
        "elapsed_sec": float(time.time() - t0),
    }
    save_verified_json_shard(part1_shard_path, payload, cfg_hash)
    _log(f"Part 1 (C3-Hardened) complete in {payload['elapsed_sec']:.1f}s -> {part1_shard_path}")
    return payload


PART2_MODEL_SPECS: Dict[str, Tuple[str, str]] = {
    "base": ("allenai/Olmo-3-1025-7B", "main"),
    "sft": ("allenai/Olmo-3-7B-Think-SFT", "main"),
    "rl_zero": ("allenai/Olmo-3.1-7B-RL-Zero-Math", "main"),
}


def resolve_part2_commit_shas() -> Dict[str, str]:
    """Resolve & pin exact immutable HF commit SHAs for Part 2 models BEFORE config hashing."""
    return {
        key: resolve_hf_commit_sha(repo_id, rev)
        for key, (repo_id, rev) in PART2_MODEL_SPECS.items()
    }


def build_part2_config(
    probe_layers: Sequence[int],
    n_wt_seqs: int,
    n_cot_seqs: int,
    max_cot_len: int,
    cot_validation: Mapping[str, Any],
    k_null_model_a: int,
    bisect_steps: int,
    min_bin_count: int,
    seed: int,
    smoke: bool,
    resolved_shas: Mapping[str, str],
) -> Dict[str, Any]:
    """Construct canonical Part 2 config embedding exact CoT content SHA-256 & pinned HF commit SHAs."""
    return {
        "part": "v5_2_e4_part2_c4_hardened",
        "base_repo": PART2_MODEL_SPECS["base"][0],
        "base_rev": PART2_MODEL_SPECS["base"][1],
        "base_commit_sha": str(resolved_shas["base"]),
        "sft_repo": PART2_MODEL_SPECS["sft"][0],
        "sft_rev": PART2_MODEL_SPECS["sft"][1],
        "sft_commit_sha": str(resolved_shas["sft"]),
        "rl_zero_repo": PART2_MODEL_SPECS["rl_zero"][0],
        "rl_zero_rev": PART2_MODEL_SPECS["rl_zero"][1],
        "rl_zero_commit_sha": str(resolved_shas["rl_zero"]),
        "probe_layers": [int(l) for l in probe_layers],
        "n_wt_seqs": int(n_wt_seqs),
        "wt_seq_len": DEFAULT_SEQ_LEN,
        "n_cot_seqs": int(n_cot_seqs),
        "max_cot_len": int(max_cot_len),
        "cot_rollouts_path": cot_validation["cot_rollouts_path"],
        "cot_rollouts_sha256": cot_validation["cot_rollouts_sha256"],
        "k_null_model_a": int(k_null_model_a),
        "bisect_steps": int(bisect_steps),
        "min_bin_count": int(min_bin_count),
        "seed": int(seed),
        "smoke": bool(smoke),
        "precision": "fp32_no_tf32_fp64_accum",
        "grad_checkpointing": "use_reentrant=False",
    }


def build_part2_model_a_bf16_nulls(
    w_base: Mapping[int, Mapping[str, torch.Tensor]],
    dw_by_transition: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    base_native_dtype: str,
    dst_native_dtypes: Mapping[str, str],
    probe_layers: Sequence[int],
    k_null_model_a: int,
    bisect_steps: int,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Dict[int, Dict[str, List[torch.Tensor]]]], Dict[str, Dict[str, Any]]]:
    """Dtype-gated Model A bf16-rounded null builder for Part 2.

    Checks native checkpoint dtypes (`classify_dtype_transition(base_native_dtype, dst_native_dtype)`)
    BEFORE constructing Model A bf16-rounded null deltas. Only generates bf16 nulls on verified
    `BF16->BF16` transitions; skips non-`BF16->BF16` transitions with explicit audit metadata.
    """
    layers = [int(l) for l in probe_layers]
    model_a_null_dw: Dict[str, Dict[int, Dict[str, List[torch.Tensor]]]] = {}
    transition_dtype_audits: Dict[str, Dict[str, Any]] = {}

    for t_idx, (t_name, dw_layers) in enumerate(dw_by_transition.items()):
        dst_dtype = str(dst_native_dtypes.get(t_name, "UNKNOWN"))
        dtype_audit = classify_dtype_transition(base_native_dtype, dst_dtype)
        transition_dtype_audits[t_name] = dtype_audit

        if not dtype_audit["bf16_forensics_applicable"]:
            _log(
                f"Skipping Part 2 Model A bf16 null for {t_name}: "
                f"{dtype_audit['bf16_forensics_skip_reason']}"
            )
            continue

        _log(
            f"Generating Part 2 Model A bf16-rounded null deltas for {t_name} "
            f"({dtype_audit['native_dtype_transition']}, K={k_null_model_a})..."
        )
        model_a_null_dw[t_name] = {}
        for l_idx, l in enumerate(layers):
            model_a_null_dw[t_name][l] = {}
            for p_idx, p_name in enumerate(PROJECTIONS):
                wa_d = w_base[l][p_name].to(device)
                target_frob = float(torch.linalg.norm(dw_layers[l][p_name]).item())
                draws_list: List[torch.Tensor] = []
                for k in range(int(k_null_model_a)):
                    gen = torch.Generator(device="cpu").manual_seed(
                        int(seed) + 700001 * (t_idx + 1) + 10007 * (l_idx + 1) + 997 * (p_idx + 1) + 37 * k
                    )
                    z = torch.randn(wa_d.shape, generator=gen, dtype=torch.float32).to(device)
                    dw_nk, _ = fit_model_a_global_bf16_null(
                        wa_d, target_frob=target_frob, z=z, n_steps=bisect_steps
                    )
                    draws_list.append(dw_nk.detach().cpu())
                    del z, dw_nk
                model_a_null_dw[t_name][l][p_name] = draws_list
                del wa_d
    return model_a_null_dw, transition_dtype_audits


def run_part2_c4_hardened(
    out_dir: Path,
    cot_rollouts_path: Optional[Path] = None,
    probe_layers: Sequence[int] = PROBE_LAYERS,
    max_cot_len: int = DEFAULT_MAX_COT_LEN,
    k_null_model_a: int = 5,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    smoke: bool = False,
    seed: int = 42,
    device: Optional[torch.device] = None,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Part 2 (C4-Hardened): pure fp32 4-estimator exact single-token Fisher on WikiText & GSM8K CoT."""
    t0 = time.time()
    enforce_fp32_precision()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "_e4_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    compute_dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    layers = [int(l) for l in probe_layers]

    n_wt_seqs = 16 if smoke else 128
    n_cot_seqs = 8 if smoke else 64
    k_ma = min(int(k_null_model_a), 2) if smoke else int(k_null_model_a)
    min_bin_count = 100 if smoke else 1000

    # STRICT PRE-SHARD GATE (P0-4): Validate --cot_rollouts_path & compute exact content SHA-256
    # BEFORE any HF network call or Part 2 shard lookup!
    cot_validation = validate_and_hash_cot_rollouts_file(
        cot_rollouts_path=cot_rollouts_path,
        n_cot_seqs=n_cot_seqs,
        smoke=smoke,
    )

    # PIN EXACT HF COMMIT SHAs (P1-d) BEFORE computing config_hash or checking shards!
    resolved_shas = resolve_part2_commit_shas()
    part2_cfg = build_part2_config(
        probe_layers=layers,
        n_wt_seqs=n_wt_seqs,
        n_cot_seqs=n_cot_seqs,
        max_cot_len=max_cot_len,
        cot_validation=cot_validation,
        k_null_model_a=k_ma,
        bisect_steps=bisect_steps,
        min_bin_count=min_bin_count,
        seed=seed,
        smoke=smoke,
        resolved_shas=resolved_shas,
    )
    cfg_hash = compute_config_hash(part2_cfg)
    part2_shard_path = shard_dir / f"part2_c4_{cfg_hash}.json"
    if (not force) and part2_shard_path.exists():
        _log(f"Loading verified Part 2 shard {part2_shard_path}")
        return load_verified_json_shard(part2_shard_path, cfg_hash)

    _log(
        f"Starting Part 2 (C4-Hardened) | config_hash={cfg_hash} | smoke={smoke} | "
        f"WT={n_wt_seqs}x{DEFAULT_SEQ_LEN} | CoT={n_cot_seqs} "
        f"(path={cot_validation['cot_rollouts_path']}, sha256={(cot_validation['cot_rollouts_sha256'] or 'none')[:12]}) | "
        f"device={compute_dev}"
    )

    # 1. Extract target post-training deltas (Base -> Think-SFT, Base -> RL-Zero-Math) & native dtypes at pinned SHAs
    w_base_shard = shard_dir / f"p2_w_base_{cfg_hash}.pt"
    w_sft_shard = shard_dir / f"p2_w_sft_{cfg_hash}.pt"
    w_rl_shard = shard_dir / f"p2_w_rl_{cfg_hash}.pt"

    def _get_or_extract(
        shard_p: Path,
        repo_id: str,
        rev: str,
        pinned_sha: str,
        evict_now: bool,
    ) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
        if (not force) and shard_p.exists():
            d = load_verified_pt_shard(shard_p, cfg_hash)
            return d["weights"], d["meta"]
        w, m = inspect_and_extract_probe_weights_hf(repo_id, rev, layers, resolved_sha=pinned_sha)
        save_verified_pt_shard(shard_p, {"weights": w, "meta": m}, cfg_hash)
        if evict_now and evict_cache:
            evict_hf_repo_cache(repo_id)
        return w, m

    w_base, meta_base = _get_or_extract(
        w_base_shard, PART2_MODEL_SPECS["base"][0], PART2_MODEL_SPECS["base"][1], resolved_shas["base"], evict_now=False
    )
    w_sft, meta_sft = _get_or_extract(
        w_sft_shard, PART2_MODEL_SPECS["sft"][0], PART2_MODEL_SPECS["sft"][1], resolved_shas["sft"], evict_now=True
    )
    w_rl, meta_rl = _get_or_extract(
        w_rl_shard, PART2_MODEL_SPECS["rl_zero"][0], PART2_MODEL_SPECS["rl_zero"][1], resolved_shas["rl_zero"], evict_now=True
    )

    dw_by_transition: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {
        "base_to_think_sft": {
            l: {p: w_sft[l][p] - w_base[l][p] for p in PROJECTIONS} for l in layers
        },
        "base_to_rl_zero_math": {
            l: {p: w_rl[l][p] - w_base[l][p] for p in PROJECTIONS} for l in layers
        },
    }
    del w_sft, w_rl

    # Check Base & destination native dtypes BEFORE generating Model A bf16-rounded null deltas (P1-c)
    model_a_null_dw, transition_dtype_audits = build_part2_model_a_bf16_nulls(
        w_base=w_base,
        dw_by_transition=dw_by_transition,
        base_native_dtype=meta_base["native_dtype"],
        dst_native_dtypes={
            "base_to_think_sft": meta_sft["native_dtype"],
            "base_to_rl_zero_math": meta_rl["native_dtype"],
        },
        probe_layers=layers,
        k_null_model_a=k_ma,
        bisect_steps=bisect_steps,
        seed=seed,
        device=compute_dev,
    )
    if compute_dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Load tokenizer & prepare corpora BEFORE loading 29.2 GB fp32 model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PART2_MODEL_SPECS["base"][0], revision=resolved_shas["base"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    wt_tokens, wt_pad = load_unpadded_wikitext103_tokens(
        tokenizer, n_docs=n_wt_seqs, seq_len=DEFAULT_SEQ_LEN, seed=seed
    )
    wt_specs = build_wikitext_seq_specs(wt_tokens)

    corpora_queue: List[Tuple[str, List[SeqSpec], Dict[str, Any]]] = [
        (
            "wikitext",
            wt_specs,
            {
                "dataset": "Salesforce/wikitext:wikitext-103-raw-v1:test",
                "n_seqs": int(len(wt_specs)),
                "seq_len": int(DEFAULT_SEQ_LEN),
                "pad_count": int(wt_pad),
                "gate_pad_zero": bool(wt_pad == 0),
                "total_scored_tokens": int(n_wt_seqs * (DEFAULT_SEQ_LEN - 1)),
            },
        )
    ]

    if cot_rollouts_path is not None:
        cot_specs, cot_meta = load_e3_cot_rollouts(
            cot_rollouts_path,
            tokenizer=tokenizer,
            n_seqs=n_cot_seqs,
            max_cot_len=max_cot_len,
            require_full_count=not smoke,
            require_non_smoke=not smoke,
        )
        corpora_queue.append(("gsm8k_cot", cot_specs, cot_meta))
    else:
        _log("NOTE: --cot_rollouts_path not provided in smoke mode; running Part 2 smoke on WikiText-103 only.")

    # 3. Load Olmo-3-1025-7B in PURE torch.float32 at exact pinned SHA with non-reentrant activation checkpointing
    _log(
        f"Loading {PART2_MODEL_SPECS['base'][0]} @ {resolved_shas['base'][:10]} in PURE torch.float32 "
        f"with gradient checkpointing (use_reentrant=False)..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        PART2_MODEL_SPECS["base"][0],
        revision=resolved_shas["base"],
        torch_dtype=torch.float32,
        device_map=None,
    )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(compute_dev)
    adapter = MLPAdapter.from_model(model)
    ckpt_active = configure_checkpointed_eval_mode(model, adapter)
    _log(f"Loaded Olmo-3-1025-7B in pure fp32 | gradient_checkpointing_active={ckpt_active}")

    null_arg = model_a_null_dw if model_a_null_dw else None
    corpora_results: Dict[str, Any] = {}
    try:
        for c_idx, (corpus_name, seq_specs, corpus_meta) in enumerate(corpora_queue):
            c_shard = shard_dir / f"p2_corpus_{corpus_name}_{cfg_hash}.json"
            if (not force) and c_shard.exists():
                _log(f"Resuming verified Part 2 corpus shard '{corpus_name}' from {c_shard}")
                corpora_results[corpus_name] = load_verified_json_shard(c_shard, cfg_hash)
                continue

            _log(f"=== Part 2 Corpus: {corpus_name} ({len(seq_specs)} seqs) ===")
            c_seed = seed + c_idx * 10000

            # Estimator 4 first (also captures exact activation stats F1/mean_a2/kurtosis in 1 pass!)
            est_seq_mean, act_stats, meta_seq_mean = compute_f_seq_mean_fp32(
                model, adapter, seq_specs, layers, device=compute_dev, capture_act_stats=True
            )
            assert act_stats is not None

            # Estimator 1 (PRIMARY): F_exact_tok (M=256 WikiText / M=128 GSM8K CoT -> 2 pos/seq)
            est_exact, meta_exact = compute_f_exact_tok_fp32(
                model, adapter, seq_specs, layers, device=compute_dev, positions_per_seq=2, seed=c_seed + 1
            )
            ref_exact_full = est_exact["full"]

            eval_exact = evaluate_fisher_estimator_full(
                est_name="F_exact_tok",
                est_halves=est_exact,
                est_meta=meta_exact,
                act_stats_by_layer=act_stats,
                w_base=w_base,
                dw_by_transition=dw_by_transition,
                model_a_null_dw_by_transition=null_arg,
                reference_f_exact=None,
                min_bin_count=min_bin_count,
                device=compute_dev,
            )
            # Keep only ref_exact_full on CPU; free half_A/half_B
            del est_exact["half_A"], est_exact["half_B"]

            # Evaluate F_seq_mean now that ref_exact_full is available
            eval_seq_mean = evaluate_fisher_estimator_full(
                est_name="F_seq_mean",
                est_halves=est_seq_mean,
                est_meta=meta_seq_mean,
                act_stats_by_layer=act_stats,
                w_base=w_base,
                dw_by_transition=dw_by_transition,
                model_a_null_dw_by_transition=null_arg,
                reference_f_exact=ref_exact_full,
                min_bin_count=min_bin_count,
                device=compute_dev,
            )
            del est_seq_mean
            gc.collect()

            # Estimator 2: F_true_sampled_tok (M=128 WikiText / M=64 GSM8K CoT -> 1 pos/seq)
            est_sampled, meta_sampled = compute_f_true_sampled_tok_fp32(
                model, adapter, seq_specs, layers, device=compute_dev, positions_per_seq=1, seed=c_seed + 2
            )
            eval_sampled = evaluate_fisher_estimator_full(
                est_name="F_true_sampled_tok",
                est_halves=est_sampled,
                est_meta=meta_sampled,
                act_stats_by_layer=act_stats,
                w_base=w_base,
                dw_by_transition=dw_by_transition,
                model_a_null_dw_by_transition=null_arg,
                reference_f_exact=ref_exact_full,
                min_bin_count=min_bin_count,
                device=compute_dev,
            )
            del est_sampled
            gc.collect()

            # Estimator 3 (Diagnostic): F_pos_local_diag
            est_pos_local, meta_pos_local = compute_f_pos_local_diag_fp32(
                model, adapter, seq_specs, layers, device=compute_dev
            )
            eval_pos_local = evaluate_fisher_estimator_full(
                est_name="F_pos_local_diag",
                est_halves=est_pos_local,
                est_meta=meta_pos_local,
                act_stats_by_layer=act_stats,
                w_base=w_base,
                dw_by_transition=dw_by_transition,
                model_a_null_dw_by_transition=null_arg,
                reference_f_exact=ref_exact_full,
                min_bin_count=min_bin_count,
                device=compute_dev,
            )
            del est_pos_local, ref_exact_full
            gc.collect()
            if compute_dev.type == "cuda":
                torch.cuda.empty_cache()

            corpus_payload = {
                "corpus": corpus_name,
                "corpus_meta": corpus_meta,
                "estimators": {
                    "F_exact_tok": eval_exact,
                    "F_true_sampled_tok": eval_sampled,
                    "F_pos_local_diag": eval_pos_local,
                    "F_seq_mean": eval_seq_mean,
                },
            }
            save_verified_json_shard(c_shard, corpus_payload, cfg_hash)
            corpora_results[corpus_name] = corpus_payload

            for e_name, e_data in corpus_payload["estimators"].items():
                sh = e_data["split_half_reliability"]
                mm = e_data["layer_macro_means"]
                sft_m = mm["transitions"]["base_to_think_sft"]
                rl_m = mm["transitions"]["base_to_rl_zero_math"]
                _log(
                    f"  [{corpus_name}] {e_name:18s} | r_SB(neuron)={sh['mean_neuron_r_SB']} | "
                    f"SFT rho_n={sft_m['mean_neuron_spearman_F_vs_dw2']:+.4f} "
                    f"rho_p_bin={sft_m['mean_param_within_bin_weighted_spearman_F_vs_dw2']} "
                    f"(nullA={sft_m['mean_model_a_null_param_within_bin_weighted_spearman_F_vs_dw2']}) | "
                    f"RL rho_n={rl_m['mean_neuron_spearman_F_vs_dw2']:+.4f} "
                    f"rho_p_bin={rl_m['mean_param_within_bin_weighted_spearman_F_vs_dw2']}"
                )
    finally:
        release_model(model)
        if evict_cache:
            evict_hf_repo_cache(PART2_MODEL_SPECS["base"][0])

    payload = {
        "config_hash": cfg_hash,
        "config": part2_cfg,
        "provenance": collect_provenance(),
        "models_provenance": {
            "base": meta_base,
            "think_sft": meta_sft,
            "rl_zero_math": meta_rl,
        },
        "transition_dtype_audits": transition_dtype_audits,
        "corpora": corpora_results,
        "elapsed_sec": float(time.time() - t0),
    }
    save_verified_json_shard(part2_shard_path, payload, cfg_hash)
    _log(f"Part 2 (C4-Hardened) complete in {payload['elapsed_sec']:.1f}s -> {part2_shard_path}")
    return payload


# ---------------------------------------------------------------------------
# CLI & Merged Canonical Output
# ---------------------------------------------------------------------------

def _str2bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {v!r}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "V5.2 E4: Hardened C3 (Native Dtype Audit, Gram SVD, K=10 bf16-Rounded Nulls) "
            "+ Hardened C4 (Pure fp32 4-Estimator Exact Single-Token Fisher)"
        )
    )
    p.add_argument("--run_part1", action="store_true", help="Run Part 1 (C3-Hardened bf16 nulls & Gram SVD)")
    p.add_argument("--run_part2", action="store_true", help="Run Part 2 (C4-Hardened pure fp32 4-estimator Fisher)")
    p.add_argument(
        "--cot_rollouts_path",
        type=Path,
        default=None,
        help="Path to E3's v5_2_e3_clean_cot_rollouts.json for GSM8K CoT Fisher",
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2"),
        help="Output directory for v5_2_e4_bf16_null_and_fp32_fisher.json",
    )
    p.add_argument("--probe_layers", type=str, default="4,12,20,28", help="Comma-separated probe layers")
    p.add_argument("--k_null", type=int, default=DEFAULT_K_NULL, help="Number of null draws K (default 10)")
    p.add_argument("--k_null_part2", type=int, default=5, help="Number of Model A null draws in Part 2 (default 5)")
    p.add_argument("--bisect_steps", type=int, default=DEFAULT_BISECT_STEPS, help="Bisection steps for Models A & B")
    p.add_argument("--max_cot_len", type=int, default=DEFAULT_MAX_COT_LEN, help="Max token cap for GSM8K CoT seqs")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--smoke", action="store_true", help="Smoke mode with reduced corpus/null sizes")
    p.add_argument(
        "--evict_cache",
        nargs="?",
        const=True,
        default=True,
        type=_str2bool,
        help="Evict HF hub repo cache between 7B models (default True)",
    )
    p.add_argument("--no_evict_cache", dest="evict_cache", action="store_false", help="Disable HF cache eviction")
    p.add_argument("--force", action="store_true", help="Recompute even if config-hashed shards exist")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = parse_args(argv)
    enforce_fp32_precision()

    # If neither --run_part1 nor --run_part2 is specified, run BOTH parts.
    do_part1 = bool(args.run_part1 or (not args.run_part1 and not args.run_part2))
    do_part2 = bool(args.run_part2 or (not args.run_part1 and not args.run_part2))

    probe_layers = [int(x.strip()) for x in args.probe_layers.split(",") if x.strip()]
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v5_2_e4_bf16_null_and_fp32_fisher.json"

    merged: Dict[str, Any] = {}
    if out_path.exists():
        try:
            merged = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            merged = {}

    merged["experiment"] = "V5.2_E4_bf16_null_and_fp32_fisher"
    merged["provenance"] = collect_provenance()
    merged["probe_layers"] = probe_layers
    merged["smoke"] = bool(args.smoke)
    merged["seed"] = int(args.seed)

    if do_part1:
        merged["part1_c3_hardened"] = run_part1_c3_hardened(
            out_dir=out_dir,
            probe_layers=probe_layers,
            k_null=int(args.k_null),
            bisect_steps=int(args.bisect_steps),
            smoke=bool(args.smoke),
            seed=int(args.seed),
            device=device,
            evict_cache=bool(args.evict_cache),
            force=bool(args.force),
        )

    if do_part2:
        merged["part2_c4_hardened"] = run_part2_c4_hardened(
            out_dir=out_dir,
            cot_rollouts_path=args.cot_rollouts_path,
            probe_layers=probe_layers,
            max_cot_len=int(args.max_cot_len),
            k_null_model_a=int(args.k_null_part2),
            bisect_steps=int(args.bisect_steps),
            smoke=bool(args.smoke),
            seed=int(args.seed),
            device=device,
            evict_cache=bool(args.evict_cache),
            force=bool(args.force),
        )

    atomic_write_json(out_path, sanitize_for_strict_json(merged))
    _log(f"Saved merged V5.2 E4 results atomically to {out_path}")
    return out_path


if __name__ == "__main__":
    main()
