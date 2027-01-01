"""Phase V — Exp 17A Core Physics Engine: Exact Physics Closure & Mathematical
Theorem of Platonic Operators.

Implements all verified Gate-2 reconciled primitives for Exp 17A.1–17A.5:
  1. **17A.1 — Exact 2D ``(Phi_Platonic, beta_eff)`` Phase Diagram:**
     - ``extract_canonical_attn_layer`` (``fp64``, handles interleaved GPTNeoX QKV,
       explicit ``config.head_dim`` for Qwen3Moe, per-head vs full-width QK-norm,
       GQA expansion, RMSNorm vs mean-centered LayerNorm folding, MusicGen).
     - ``compute_lowfreq_rope_mask`` (reads exact per-layer ``inv_freq`` /
       ``layer_rope_thetas`` / ``partial_rotary_factor``; binary cutoff
       ``omega <= pi / (2 * L_ref)`` plus continuous sinc diagnostic).
     - ``compute_p_prev_probe_layer`` (deterministic data-free anchor+Gaussian
       synthetic sequence working identically on bias-driven Feynman v2 L0 and
       weight-driven pretrained heads).
     - ``compute_phi_platonic_and_beta_eff`` (exact ``O(d * d_h^2)`` QR-factored
       2-layer signed K-composition Wilson loop in ``fp64``, zero ``d x d``
       materialization).
  2. **17A.2 — Differentiable Post-``q_norm`` / Post-``RoPE`` ``fp32`` SDPA
     ``BetaScalingContext`` & Entropy-Matched ``C2`` Head Knockout:**
     - Intercepts strictly AFTER ``q_norm``, ``clip_qkv``, and ``RoPE`` inside a
       registered ``ALL_ATTENTION_FUNCTIONS`` ``fp32`` SDPA wrapper for all HF
       models (Qwen2, Qwen3Moe, OLMoE, GPTNeoX, Llama, MusicGen) AND matching
       ``fp32`` SDPA wrapper for ``TinyCompilerLM`` and ``FeynmanV2Operator``.
     - ``probe_heads_with_entropy``, ``HeadKnockoutContext``, and
       ``run_c2_entropy_matched_knockout`` using ``mechanistic._sample_layer_entropy_matched``.
  3. **17A.3 — Two-Species Classification & Nilpotent Causal Floor:**
     - ``ShuffledHaarLorenz63Task`` (permutes ``(xs, ys, y_clean)`` jointly BEFORE
       ``_pack_paired_sequence`` AND BEFORE ``L=16`` pool slicing).
     - ``eval_p2_analytical_baselines`` (O(3)-equivariant Local-Frenet-Lag1 linear
       & 21-invariant nonlinear, RBF-Global, Global 1-NN).
     - ``verify_nilpotent_causal_floor`` (exact ``fp64`` Volterra nilpotency theorem).
  4. **17A.4 — Pythia 3-Way Causal Autopsy & Exact ``fp64`` RRR vs ``SVD(S)``:**
     - ``discover_pythia_circuit_slice`` (passing ``min_frac=0.0, max_frac=0.95``),
       ``attach_rung1_calibration`` + SHA-256 frozen-attention lock,
       ``fit_rrr_vs_svd_maps``, ``measure_downstream_attn_kl``, and
       ``evaluate_rrr_vs_svd_curve``.
  5. **17A.5 — Airtight Topological-Cut Pentagram & ``FrozenMusicgenAttnSlice``:**
     - ``select_airtight_split`` (hard-set ``split=1`` for ``Feynman v2``;
       ``whitebox.find_topological_split`` for all pretrained models).
     - ``evaluate_airtight_stitch`` using ``exp17_schema.compute_bounded_stitch_metrics``
       and ``sample_true_derangement_perms`` (``n_perm=50``) with empirical ``mse_zero``.
     - ``FrozenMusicgenAttnSlice`` deleting ``fc1/fc2/final_layer_norm`` +
       ``encoder_attn``, fixing ``transformers 5.27.1``'s ``inputs_embeds``
       ``seq_len=1`` positional bug, and applying explicit 4D causal masks.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import random
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    FrozenHFSlice,
    RMSNorm,
    ScalarRMSMatcher,
    _ZeroMLP,
    _apply_rope,
    _build_4d_causal_mask,
    _build_rope_from_positions,
    _get_base_backbone,
    _get_decoder_layers,
    _get_layer_attention,
    _get_rotary_emb,
)
from .exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
    fit_platos_key_procrustes_gauge,
)
from .exp15c_language_vonneumann import ResidualBiasMLP
from .exp16a_genesis import (
    DEFAULT_S3_CKPT_PREFIX,
    GENESIS_88M_CONFIG,
    GENESIS_CKPT_TOKENS_M,
    UNIVERSES,
    ckpt_filename,
)
from .exp16b_pythia_scaling import PYTHIA_SCALES, PYTHIA_SCALE_ORDER
from .exp17_schema import (
    BoundedStitchMetrics,
    SCHEMA_VERSION,
    atomic_write_json,
    compute_bounded_stitch_metrics,
    sample_true_derangement_perms,
)
from .geometry import (
    _batch_task_error,
    _check_finite,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    _eigh_gram_factors,
    fit_closed_form_ridge_stitch,
)
from .mechanistic import (
    _sample_layer_entropy_matched,
    probe_english_heads,
    select_circuit_slice,
)
from .physics_tasks import (
    HaarLorenz63Task,
    _pack_paired_sequence,
    _sample_haar_orthogonal_f64,
    _unpack_paired_sequence,
)
from .tasks import TaskBatch, derive_seed
from .whitebox import find_topological_split

__all__ = [
    "ANCHOR_5_SPEC",
    "BetaScalingContext",
    "CanonicalAttnWeights",
    "EXP13A_DEPTH_CURVE",
    "FrozenMusicgenAttnSlice",
    "GENESIS_27_SPEC",
    "HeadKnockoutContext",
    "PENTAGRAM_NODES",
    "PROTEINS_TOP8_IND_HEADS",
    "PYTHIA_58_SPEC",
    "ROW_SHUFFLE_5_SPEC",
    "ShuffledHaarLorenz63Task",
    "attach_rung1_calibration",
    "attention_weights_sha256",
    "classify_phase_regime",
    "classify_pythia_autopsy",
    "compute_airtight_stitch_metrics",
    "compute_auroc_and_mann_whitney",
    "compute_lowfreq_rope_mask",
    "compute_p_prev_probe_layer",
    "compute_phi_platonic_and_beta_eff",
    "compute_phi_platonic_from_factors",
    "discover_pythia_circuit_slice",
    "eval_p2_analytical_baselines",
    "evaluate_airtight_stitch",
    "evaluate_rrr_vs_svd_curve",
    "extract_canonical_attn_layer",
    "extract_canonical_model_weights",
    "extract_wilson_factors_streaming",
    "fit_rrr_vs_svd_maps",
    "is_valid_json",
    "load_historical_exp16_metrics",
    "measure_downstream_attn_kl",
    "measure_empirical_logit_rms",
    "param_sha256",
    "probe_heads_with_entropy",
    "probe_musicgen_audio_heads",
    "pull_dir_from_s3",
    "run_c2_entropy_matched_knockout",
    "select_airtight_split",
    "strip_non_json",
    "sync_dir_to_s3",
    "verify_nilpotent_causal_floor",
    "verify_rung1_frozen_attention_lock",
]


# ---------------------------------------------------------------------------
# Frozen Manifests & Reference Constants (95-Checkpoint Phase Diagram + 17A)
# ---------------------------------------------------------------------------

GENESIS_27_SPEC: tuple[dict[str, Any], ...] = tuple(
    {
        "ckpt_id": f"genesis_{u}_{m}M",
        "family": "genesis",
        "universe": u,
        "scale": "88m",
        "tokens_m": float(m),
        "step": None,
        "is_null": (m == 0 or u == "integers"),
        "s3_rel_path": f"{u}/{ckpt_filename(u, m)}",
    }
    for u in UNIVERSES
    for m in GENESIS_CKPT_TOKENS_M
)

_PYTHIA_10_STEPS: tuple[str, ...] = (
    "step0",
    "step1000",
    "step2000",
    "step4000",
    "step8000",
    "step16000",
    "step32000",
    "step64000",
    "step96000",
    "step143000",
)
_PYTHIA_4_STEPS: tuple[str, ...] = ("step0", "step4000", "step16000", "step143000")

PYTHIA_58_SPEC: tuple[dict[str, Any], ...] = tuple(
    {
        "ckpt_id": f"pythia_{sc}_{st}",
        "family": "pythia",
        "universe": "pile_deduped",
        "scale": sc,
        "repo_id": PYTHIA_SCALES[sc]["repo_id"],
        "step": int(st.replace("step", "")),
        "step_str": st,
        "tokens_m": float(int(st.replace("step", "")) * 2_097_152 / 1e6),
        "use_safetensors": bool(PYTHIA_SCALES[sc]["use_safetensors"]),
        "is_null": (st == "step0"),
    }
    for sc in PYTHIA_SCALE_ORDER
    for st in (_PYTHIA_10_STEPS if sc in ("70m", "160m", "410m", "1b", "2.8b") else _PYTHIA_4_STEPS)
)

ANCHOR_5_SPEC: tuple[dict[str, Any], ...] = (
    {
        "ckpt_id": "anchor_qwen3_30b",
        "family": "qwen3_moe",
        "universe": "qwen3_pretrain",
        "scale": "30b_a3b",
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "slice_bounds": (16, 23),
        "tokens_m": 36_000_000.0,
        "is_null": False,
    },
    {
        "ckpt_id": "anchor_qwen25_7b",
        "family": "qwen2",
        "universe": "qwen25_pretrain",
        "scale": "7b",
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice_bounds": (10, 17),
        "tokens_m": 18_000_000.0,
        "is_null": False,
    },
    {
        "ckpt_id": "anchor_olmoe_1b_7b",
        "family": "olmoe",
        "universe": "dolma",
        "scale": "1b_7b",
        "repo_id": "allenai/OLMoE-1B-7B-0924",
        "slice_bounds": (0, 15),
        "tokens_m": 5_000_000.0,
        "is_null": False,
    },
    {
        "ckpt_id": "anchor_ar_assoc_d512",
        "family": "tinylm_compiler",
        "universe": "ar_assoc",
        "scale": "d512",
        "slice_bounds": (0, 3),
        "tokens_m": 50.0,
        "is_null": False,
    },
    {
        "ckpt_id": "anchor_feynman_v2",
        "family": "feynman_v2",
        "universe": "analytical_0sgd",
        "scale": "2mb",
        "slice_bounds": (0, 3),
        "tokens_m": 0.0,
        "is_null": False,
    },
)

ROW_SHUFFLE_5_SPEC: tuple[dict[str, Any], ...] = (
    {
        "ckpt_id": "rowshuffle_english_1000M",
        "source_ckpt_id": "genesis_english_1000M",
        "family": "row_shuffle",
        "universe": "english",
        "scale": "88m",
        "tokens_m": 1000.0,
        "is_null": True,
    },
    {
        "ckpt_id": "rowshuffle_proteins_1000M",
        "source_ckpt_id": "genesis_proteins_1000M",
        "family": "row_shuffle",
        "universe": "proteins",
        "scale": "88m",
        "tokens_m": 1000.0,
        "is_null": True,
    },
    {
        "ckpt_id": "rowshuffle_qwen3_30b",
        "source_ckpt_id": "anchor_qwen3_30b",
        "family": "row_shuffle",
        "universe": "qwen3_pretrain",
        "scale": "30b_a3b",
        "tokens_m": 36_000_000.0,
        "is_null": True,
    },
    {
        "ckpt_id": "rowshuffle_pythia_410m_step143000",
        "source_ckpt_id": "pythia_410m_step143000",
        "family": "row_shuffle",
        "universe": "pile_deduped",
        "scale": "410m",
        "tokens_m": float(143000 * 2_097_152 / 1e6),
        "is_null": True,
    },
    {
        "ckpt_id": "rowshuffle_feynman_v2",
        "source_ckpt_id": "anchor_feynman_v2",
        "family": "row_shuffle",
        "universe": "analytical_0sgd",
        "scale": "2mb",
        "tokens_m": 0.0,
        "is_null": True,
    },
)

# Verified Top-8 Induction Heads on UniRef50 Proteins 1000M (Exp 16A)
PROTEINS_TOP8_IND_HEADS: tuple[tuple[int, int], ...] = (
    (6, 5),
    (6, 2),
    (7, 8),
    (6, 8),
    (6, 10),
    (7, 6),
    (6, 9),
    (8, 3),
)

PENTAGRAM_NODES: tuple[str, ...] = (
    "feynman_v2",
    "qwen3_30b",
    "english_1000M",
    "proteins_1000M",
    "pythia_410m",
)

EXP13A_DEPTH_CURVE: dict[int, float] = {
    1: 0.2314,
    2: 0.2048,
    4: 0.1295,
    8: 0.1420,
}


# ---------------------------------------------------------------------------
# Shared IO, Checksum, S3 Sync & Historical Label Helpers
# ---------------------------------------------------------------------------

def is_valid_json(path: Path | str) -> bool:
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with open(p, "r", encoding="utf-8") as fh:
            json.load(fh)
        return True
    except Exception:
        return False


def strip_non_json(obj: Any) -> Any:
    """Recursively convert tensors, numpy values, and Paths to clean JSON primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Tensor):
        if obj.ndim == 0:
            v = float(obj.item())
            return None if not math.isfinite(v) else v
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Refusing to serialize non-finite float: {v}")
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {
            str(k): strip_non_json(v)
            for k, v in obj.items()
            if not isinstance(v, nn.Module)
        }
    if isinstance(obj, (list, tuple)):
        return [strip_non_json(v) for v in obj]
    return obj


def param_sha256(named_params: Iterable[tuple[str, Tensor]]) -> str:
    """Deterministic SHA-256 digest over ``(name, tensor_bytes)`` (bfloat16-safe)."""
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(named_params, key=lambda kv: kv[0]):
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        h.update(raw)
        count += 1
    if count == 0:
        raise ValueError("param_sha256 received zero parameters")
    return h.hexdigest()


_ATTN_PARAM_TOKENS: tuple[str, ...] = (
    "query_key_value",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "q_norm",
    "k_norm",
    "attention.dense",
    "self_attn",
)


def attention_weights_sha256(module: nn.Module) -> str:
    """SHA-256 checksum over ALL attention projection & QK-norm parameters in ``module``."""
    selected: list[tuple[str, Tensor]] = []
    for name, p in module.named_parameters():
        if any(tok in name for tok in _ATTN_PARAM_TOKENS):
            selected.append((name, p))
    if not selected:
        raise ValueError(f"No attention parameters found in {type(module).__name__}")
    return param_sha256(selected)


def sync_dir_to_s3(
    local_dir: Path | str,
    s3_sync_prefix: str | None,
    *,
    region: str = "us-east-1",
) -> bool:
    """Sync ``local_dir`` to ``s3_sync_prefix`` via ``aws s3 sync``.

    - Returns ``False`` silently when ``s3_sync_prefix`` is empty/None.
    - Returns ``False`` with a warning if ``aws`` CLI is missing or credentials are
      unavailable on a non-AWS environment (e.g., local CPU or Colab).
    - Raises ``RuntimeError`` loudly on unexpected ``aws s3 sync`` failures.
    """
    if not s3_sync_prefix:
        return False
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        print("[Exp17A S3] aws CLI not found; skipping s3 sync.", flush=True)
        return False
    dst = str(s3_sync_prefix).rstrip("/")
    res = subprocess.run(
        [
            aws_bin,
            "s3",
            "sync",
            str(local_dir),
            dst,
            "--region",
            str(region),
            "--exclude",
            "ckpt_cache/*",
            "--only-show-errors",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode == 0:
        return True
    err = (res.stderr or res.stdout or "").strip()
    cred_markers = (
        "Unable to locate credentials",
        "NoCredentialsError",
        "ExpiredToken",
        "could not be found",
    )
    if any(m in err for m in cred_markers):
        print(f"[Exp17A S3] credentials unavailable for {dst}; continuing locally: {err}", flush=True)
        return False
    raise RuntimeError(f"aws s3 sync {local_dir} -> {dst} failed (rc={res.returncode}): {err}")


def pull_dir_from_s3(
    s3_sync_prefix: str | None,
    local_dir: Path | str,
    *,
    region: str = "us-east-1",
) -> bool:
    """Pull prior atomic artifacts from ``s3_sync_prefix`` into ``local_dir`` for spot ``--resume``.

    Returns ``False`` cleanly when ``s3_sync_prefix`` is empty, ``aws`` CLI is absent,
    credentials are unavailable, or the remote prefix does not yet exist; raises
    ``RuntimeError`` on unexpected errors.
    """
    if not s3_sync_prefix:
        return False
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        return False
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    src = str(s3_sync_prefix).rstrip("/")
    res = subprocess.run(
        [
            aws_bin,
            "s3",
            "sync",
            src,
            str(local_dir),
            "--region",
            str(region),
            "--exclude",
            "ckpt_cache/*",
            "--only-show-errors",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode == 0:
        return True
    err = (res.stderr or res.stdout or "").strip()
    benign_markers = (
        "Unable to locate credentials",
        "NoCredentialsError",
        "ExpiredToken",
        "could not be found",
        "NoSuchKey",
        "does not exist",
    )
    if any(m in err for m in benign_markers):
        print(f"[Exp17A S3] skipped startup resume pull from {src}: {err}", flush=True)
        return False
    raise RuntimeError(f"aws s3 sync {src} -> {local_dir} failed (rc={res.returncode}): {err}")


def load_historical_exp16_metrics(
    results_root: Path | str | None = None,
    *,
    s3_results_bucket: str | None = "s3://pg-lineage-769063704696",
    allow_s3_fallback: bool = True,
    region: str = "us-east-1",
) -> dict[str, dict[str, float | None]]:
    """Read ground-truth Exp 16A & Exp 16B Attn-Only ``C1a / C2 / P2`` L64 metrics if present.

    If absent locally (e.g. fresh AWS instance without full historical results shipped),
    attempts a best-effort non-fatal S3 pull of ``phase_transfer.json`` & ``exp16b/ckpts/``.
    """
    if results_root is None:
        results_root = Path(__file__).resolve().parents[1] / "results"
    root = Path(results_root)
    out: dict[str, dict[str, float | None]] = {}

    p16a = root / "exp16a_eval" / "phase_transfer.json"
    p16b_dir = root / "exp16b" / "ckpts"

    if allow_s3_fallback and s3_results_bucket and shutil.which("aws") is not None:
        bkt = str(s3_results_bucket).rstrip("/")
        if not p16a.is_file():
            p16a.parent.mkdir(parents=True, exist_ok=True)
            for rel in ("exp16a_eval/phase_transfer.json", "exp16a-eval/out/phase_transfer.json"):
                res = subprocess.run(
                    ["aws", "s3", "cp", f"{bkt}/{rel}", str(p16a), "--region", region, "--only-show-errors"],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                if res.returncode == 0 and p16a.is_file():
                    break
        if not p16b_dir.is_dir() or not any(p16b_dir.glob("*.json")):
            p16b_dir.mkdir(parents=True, exist_ok=True)
            for rel in ("exp16b/ckpts", "exp16b-pythia/out/ckpts"):
                res = subprocess.run(
                    ["aws", "s3", "sync", f"{bkt}/{rel}", str(p16b_dir), "--region", region, "--only-show-errors"],
                    capture_output=True, text=True, timeout=90, check=False,
                )
                if res.returncode == 0 and any(p16b_dir.glob("*.json")):
                    break

    if p16a.is_file():
        try:
            with open(p16a, "r", encoding="utf-8") as fh:
                d16a = json.load(fh)
            full_ao = d16a.get("full_attn_only", {})
            for u, by_m in full_ao.items():
                if not isinstance(by_m, dict):
                    continue
                for m_key, tasks_d in by_m.items():
                    if not isinstance(tasks_d, dict):
                        continue
                    cid = f"genesis_{u}_{m_key}"
                    rec: dict[str, float | None] = {}
                    for tk, col in (("c1a", "c1a_l64"), ("c2", "c2_l64"), ("p2", "p2_l64")):
                        td = tasks_d.get(tk, {})
                        if isinstance(td, dict):
                            ev = td.get("eval", td)
                            val = ev.get("64", ev.get("mse_ood")) if isinstance(ev, dict) else None
                            rec[col] = None if val is None else float(val)
                    out[cid] = rec
        except Exception:
            pass

    if p16b_dir.is_dir():
        for jp in sorted(p16b_dir.glob("*.json")):
            try:
                with open(jp, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                sc = d.get("scale")
                st = d.get("step")
                if not sc or not st:
                    continue
                cid = f"pythia_{sc}_{st}"
                var = d.get("variants", {}).get("mid50", {})
                rec = {}
                for tk, col in (("c1a", "c1a_l64"), ("c2", "c2_l64"), ("p2", "p2_l64")):
                    td = var.get(tk, {})
                    if isinstance(td, dict):
                        val = td.get("mse_ood", td.get("eval", {}).get("64"))
                        rec[col] = None if val is None else float(val)
                out[cid] = rec
            except Exception:
                pass
    return out


# ---------------------------------------------------------------------------
# 17A.1 — Exact Canonical Weight Extraction, Low-Freq RoPE, & QR Wilson Loop
# ---------------------------------------------------------------------------

@dataclass
class CanonicalAttnWeights:
    layer_idx: int
    arch: str
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    W_Q_tilde: Tensor         # [n_q, hd, d] fp64, pre-attn norm folded
    W_K_tilde: Tensor         # [n_q, hd, d] fp64, GQA-expanded & pre-attn norm folded
    W_V_tilde: Tensor         # [n_q, hd, d] fp64, GQA-expanded & pre-attn norm folded
    W_Q_hat: Tensor           # [n_q, hd, d] fp64, QK-norm gamma folded (for Phi)
    W_K_hat: Tensor           # [n_q, hd, d] fp64, QK-norm gamma folded (for Phi)
    W_Q_bar: Tensor           # [n_q, hd, d] fp64, QK-norm gamma/sigma folded (for beta_eff)
    W_K_bar: Tensor           # [n_q, hd, d] fp64, QK-norm gamma/sigma folded (for beta_eff)
    W_O: Tensor               # [n_q, d, hd] fp64
    b_Q: Tensor | None        # [n_q, hd] fp64 or None
    b_K: Tensor | None        # [n_q, hd] fp64 or None
    norm_type: str            # "rmsnorm" | "layernorm"
    has_qk_norm: bool
    qk_norm_mode: str         # "none" | "per_head" | "full_width"
    rope_omegas: Tensor       # [hd] fp64
    lowfreq_mask: Tensor      # [hd] bool
    lowfreq_cos_weights: Tensor  # [hd] fp64


def _read_rope_theta_and_pct(
    cfg: Any | None,
    layer_idx: int = 0,
    layer_type: str | None = None,
) -> tuple[float, float]:
    """Read ``(rope_theta, partial_rotary_factor)`` safely across transformers 4.x & 5.27+."""
    theta = 10000.0
    pct = 1.0
    if cfg is None:
        return theta, pct

    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        # Per-layer-type nested dict (e.g. Gemma3/4) or flat dict (Qwen2/3, OLMoE, GPTNeoX, Llama)
        sub = rp.get(layer_type, rp) if (layer_type is not None and isinstance(rp.get(layer_type), dict)) else rp
        if isinstance(sub, dict):
            if sub.get("rope_theta") is not None:
                theta = float(sub["rope_theta"])
            if sub.get("partial_rotary_factor") is not None:
                pct = float(sub["partial_rotary_factor"])

    if getattr(cfg, "rope_theta", None) is not None:
        theta = float(getattr(cfg, "rope_theta"))
    if getattr(cfg, "rotary_pct", None) is not None:
        pct = float(getattr(cfg, "rotary_pct"))
    elif getattr(cfg, "partial_rotary_factor", None) is not None:
        pct = float(getattr(cfg, "partial_rotary_factor"))

    layer_thetas = getattr(cfg, "layer_rope_thetas", None)
    if layer_thetas is not None and 0 <= layer_idx < len(layer_thetas):
        theta = float(layer_thetas[layer_idx])

    return theta, pct


def _extract_inv_freq_from_rotary(rotary_emb: nn.Module | None, layer_type: str | None = None) -> Tensor | None:
    if rotary_emb is None:
        return None
    if layer_type is not None:
        lt_attr = f"{layer_type}_inv_freq"
        if hasattr(rotary_emb, lt_attr):
            t = getattr(rotary_emb, lt_attr)
            if isinstance(t, Tensor) and t.numel() > 0:
                return t.detach().cpu().to(torch.float64).reshape(-1)
    inv_f = getattr(rotary_emb, "inv_freq", None)
    if isinstance(inv_f, Tensor) and inv_f.numel() > 0:
        return inv_f.detach().cpu().to(torch.float64).reshape(-1)
    return None


def compute_lowfreq_rope_mask(
    head_dim: int,
    *,
    arch: str = "generic",
    inv_freq: Tensor | None = None,
    rope_theta: float = 10000.0,
    partial_rotary_factor: float = 1.0,
    l_ref: int = 64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact per-channel RoPE frequencies ``omega_c``, binary low-frequency mask
    ``omega_c <= pi / (2 * L_ref)``, and continuous cosine weights ``max(0, sinc(omega * L_ref / pi))``.
    """
    hd = int(head_dim)
    if hd < 2:
        raise ValueError(f"head_dim must be >= 2, got {hd}")
    if l_ref < 1:
        raise ValueError(f"l_ref must be >= 1, got {l_ref}")

    omegas = torch.zeros(hd, dtype=torch.float64)
    if arch.lower() in ("musicgen", "gpt2", "opt", "bloom", "tinylm_alibi", "tinylm_abs", "tinylm_nope"):
        pass  # No RoPE -> all frequencies 0.0 (100% low-frequency pass-through)
    elif inv_freq is not None and inv_freq.numel() > 0:
        f = inv_freq.detach().cpu().to(torch.float64).reshape(-1)
        m_rot = int(f.numel())
        d_rot = 2 * m_rot
        if d_rot > hd:
            raise ValueError(f"2 * len(inv_freq) ({d_rot}) > head_dim ({hd})")
        omegas[:m_rot] = f
        omegas[m_rot:d_rot] = f
    else:
        pct = float(partial_rotary_factor)
        if not (0.0 <= pct <= 1.0):
            raise ValueError(f"partial_rotary_factor must be in [0, 1], got {pct}")
        d_rot = int(hd * pct)
        d_rot = d_rot - (d_rot % 2)
        if d_rot > 0:
            if rope_theta <= 0.0:
                raise ValueError(f"rope_theta must be > 0, got {rope_theta}")
            m_rot = d_rot // 2
            f = 1.0 / (float(rope_theta) ** (torch.arange(0, d_rot, 2, dtype=torch.float64) / float(d_rot)))
            omegas[:m_rot] = f
            omegas[m_rot:d_rot] = f

    omega_cut = math.pi / (2.0 * float(l_ref))
    mask = omegas <= (omega_cut + 1e-15)
    # torch.sinc(u) = sin(pi * u) / (pi * u); with u = omega * L_ref / pi, gives sin(omega*L_ref)/(omega*L_ref)
    cos_weights = torch.clamp(torch.sinc(omegas * float(l_ref) / math.pi), min=0.0)
    return omegas, mask, cos_weights


def extract_canonical_attn_layer(
    layer: nn.Module,
    cfg: Any | None = None,
    layer_idx: int = 0,
    *,
    rotary_emb: nn.Module | None = None,
    rope_theta: float | None = None,
    layer_type: str | None = None,
    l_ref: int = 64,
) -> CanonicalAttnWeights:
    """Extract exact ``fp64`` norm-folded, GQA-expanded, QK-norm-folded canonical attention weights."""
    b_Q: Tensor | None = None
    b_K: Tensor | None = None
    attn: nn.Module | None = None

    # 1. Detect architecture & extract raw projections in fp64
    if hasattr(layer, "attention") and hasattr(layer.attention, "query_key_value"):
        # GPTNeoX (Pythia): INTERLEAVED [n_heads, 3, head_dim, d_model] QKV + LayerNorm
        arch = "gpt_neox"
        attn = layer.attention
        cfg = cfg if cfg is not None else getattr(attn, "config", None)
        norm = layer.input_layernorm
        norm_type = "layernorm" if isinstance(norm, nn.LayerNorm) else "rmsnorm"
        d_model = int(attn.dense.weight.shape[0])
        head_dim = int(getattr(attn, "head_size", 0) or (
            getattr(cfg, "hidden_size", d_model) // getattr(cfg, "num_attention_heads", 1)
        ))
        n_q = int(attn.query_key_value.weight.shape[0]) // (3 * head_dim)
        n_kv = n_q
        W_qkv = attn.query_key_value.weight.detach().cpu().to(torch.float64)
        if W_qkv.shape != (3 * n_q * head_dim, d_model):
            raise ValueError(f"Unexpected GPTNeoX QKV weight shape {tuple(W_qkv.shape)}")
        W_qkv = W_qkv.view(n_q, 3, head_dim, d_model)
        W_Q_raw = W_qkv[:, 0, :, :].contiguous()
        W_K_raw = W_qkv[:, 1, :, :].contiguous()
        W_V_raw = W_qkv[:, 2, :, :].contiguous()
        if attn.query_key_value.bias is not None:
            b_qkv = attn.query_key_value.bias.detach().cpu().to(torch.float64).view(n_q, 3, head_dim)
            b_Q = b_qkv[:, 0, :].contiguous()
            b_K = b_qkv[:, 1, :].contiguous()
        W_O_raw = (
            attn.dense.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
    elif hasattr(layer, "self_attn_layer_norm") and hasattr(layer, "self_attn") and hasattr(layer.self_attn, "out_proj"):
        # MusicGen decoder layer (or _ZeroMLPMusicgenLayer)
        arch = "musicgen"
        attn = layer.self_attn
        cfg = cfg if cfg is not None else getattr(attn, "config", None)
        norm = layer.self_attn_layer_norm
        norm_type = "layernorm" if isinstance(norm, nn.LayerNorm) else "rmsnorm"
        d_model = int(attn.out_proj.weight.shape[0])
        head_dim = int(attn.head_dim)
        n_q = int(attn.num_heads)
        n_kv = n_q
        W_Q_raw = attn.q_proj.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_K_raw = attn.k_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_V_raw = attn.v_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_O_raw = (
            attn.out_proj.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
        if attn.q_proj.bias is not None:
            b_Q = attn.q_proj.bias.detach().cpu().to(torch.float64).view(n_q, head_dim)
        if attn.k_proj.bias is not None:
            b_K = attn.k_proj.bias.detach().cpu().to(torch.float64).view(n_kv, head_dim)
    elif hasattr(layer, "q_proj") and hasattr(layer, "norm1"):
        # TinyCompilerBlock / _FeynmanAttnBlock / _PEBlock (Exp 17H)
        if type(layer).__name__ == "_FeynmanAttnBlock":
            arch = "feynman_v2"
        else:
            pe_v = str(getattr(layer, "pe_variant", "rope"))
            if pe_v == "alibi":
                arch = "tinylm_alibi"
            elif pe_v == "abs_learned":
                arch = "tinylm_abs"
            elif pe_v == "nope":
                arch = "tinylm_nope"
            else:
                arch = "tinylm"
        norm = layer.norm1
        norm_type = "layernorm" if isinstance(norm, nn.LayerNorm) else "rmsnorm"
        d_model = int(layer.hidden_size)
        n_q = int(layer.n_heads)
        head_dim = int(layer.head_dim)
        n_kv = n_q
        W_Q_raw = layer.q_proj.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_K_raw = layer.k_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_V_raw = layer.v_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_O_raw = (
            layer.o_proj.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
        if layer.q_proj.bias is not None:
            b_Q = layer.q_proj.bias.detach().cpu().to(torch.float64).view(n_q, head_dim)
        if layer.k_proj.bias is not None:
            b_K = layer.k_proj.bias.detach().cpu().to(torch.float64).view(n_kv, head_dim)
    elif hasattr(layer, "self_attention") and hasattr(layer.self_attention, "query_key_value"):
        # BLOOM ALiBi block: fused QKV shape [n_heads * 3 * head_dim, d_model] -> [n_heads, 3, head_dim, d_model]
        attn = layer.self_attention
        norm = layer.input_layernorm
        norm_type = "layernorm"
        arch = "bloom"
        n_q = int(getattr(attn, "num_heads", 0) or getattr(cfg, "n_head", 0))
        d_model = int(attn.query_key_value.weight.shape[1])
        head_dim = d_model // n_q
        n_kv = n_q
        w_qkv = attn.query_key_value.weight.detach().cpu().to(torch.float64).view(n_q, 3, head_dim, d_model)
        W_Q_raw = w_qkv[:, 0].contiguous()
        W_K_raw = w_qkv[:, 1].contiguous()
        W_V_raw = w_qkv[:, 2].contiguous()
        W_O_raw = (
            attn.dense.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
        if attn.query_key_value.bias is not None:
            b_qkv = attn.query_key_value.bias.detach().cpu().to(torch.float64).view(n_q, 3, head_dim)
            b_Q = b_qkv[:, 0].contiguous()
            b_K = b_qkv[:, 1].contiguous()
    elif hasattr(layer, "attn") and hasattr(layer.attn, "c_attn"):
        # GPT-2 style Conv1D fused QKV (weight shape [d_model, 3*d_model], transposed vs nn.Linear)
        attn = layer.attn
        norm = layer.ln_1
        norm_type = "layernorm"
        arch = "gpt2"
        d_model = int(attn.c_attn.weight.shape[0])
        n_q = int(getattr(attn, "num_heads", 0) or getattr(cfg, "n_head", 0) or getattr(cfg, "num_attention_heads", 0))
        if n_q <= 0 or d_model % n_q != 0:
            raise ValueError(f"Cannot resolve GPT-2 n_heads: d_model={d_model}, n_q={n_q}")
        n_kv = n_q
        head_dim = d_model // n_q
        w_qkv = attn.c_attn.weight.detach().cpu().to(torch.float64).T  # [3*H, H]
        wq_f, wk_f, wv_f = w_qkv.chunk(3, dim=0)
        W_Q_raw = wq_f.contiguous().view(n_q, head_dim, d_model)
        W_K_raw = wk_f.contiguous().view(n_kv, head_dim, d_model)
        W_V_raw = wv_f.contiguous().view(n_kv, head_dim, d_model)
        wo_f = attn.c_proj.weight.detach().cpu().to(torch.float64).T  # [H, H]
        W_O_raw = wo_f.contiguous().view(d_model, n_q, head_dim).permute(1, 0, 2).contiguous()
        if getattr(attn.c_attn, "bias", None) is not None:
            bq_f, bk_f, _ = attn.c_attn.bias.detach().cpu().to(torch.float64).chunk(3, dim=0)
            b_Q = bq_f.contiguous().view(n_q, head_dim)
            b_K = bk_f.contiguous().view(n_kv, head_dim)
    elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj"):
        # Standard HF decoder layer: Qwen2, Qwen3Moe, OLMoE, Llama, OPT
        attn = layer.self_attn
        norm = getattr(layer, "input_layernorm", None) or getattr(layer, "self_attn_layer_norm", None)
        if norm is None:
            raise ValueError(f"Could not locate pre-attention norm on {type(layer).__name__}")
        norm_type = "layernorm" if isinstance(norm, nn.LayerNorm) else "rmsnorm"
        attn_cfg = cfg if cfg is not None else getattr(attn, "config", None)
        cls_name = type(attn).__name__.lower()
        if "qwen3" in cls_name:
            arch = "qwen3_moe"
        elif "olmoe" in cls_name:
            arch = "olmoe"
        elif "qwen2" in cls_name:
            arch = "qwen2"
        elif "llama" in cls_name:
            arch = "llama"
        elif "opt" in cls_name:
            arch = "opt"
        else:
            arch = cls_name

        # CRITICAL: Always read explicit head_dim (e.g. 128 on Qwen3-30B-A3B where H//n_q = 64!)
        explicit_hd = getattr(attn, "head_dim", None)
        if explicit_hd is None and attn_cfg is not None:
            explicit_hd = getattr(attn_cfg, "head_dim", None)
        q_out, d_model = int(attn.q_proj.weight.shape[0]), int(attn.q_proj.weight.shape[1])
        k_out = int(attn.k_proj.weight.shape[0])
        if explicit_hd is not None:
            head_dim = int(explicit_hd)
            if q_out % head_dim != 0 or k_out % head_dim != 0:
                raise ValueError(
                    f"Explicit head_dim={head_dim} does not divide q_out={q_out} or k_out={k_out}"
                )
            n_q = q_out // head_dim
            n_kv = k_out // head_dim
        else:
            n_q = int(getattr(attn_cfg, "num_attention_heads", 0) or getattr(attn, "num_heads", 0))
            if n_q <= 0 or q_out % n_q != 0:
                raise ValueError(f"Cannot resolve head_dim for {type(attn).__name__}: q_out={q_out}, n_q={n_q}")
            head_dim = q_out // n_q
            n_kv = k_out // head_dim

        o_proj_mod = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None)
        if o_proj_mod is None:
            raise ValueError(f"Could not locate output projection on {type(attn).__name__}")
        W_Q_raw = attn.q_proj.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_K_raw = attn.k_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_V_raw = attn.v_proj.weight.detach().cpu().to(torch.float64).view(n_kv, head_dim, d_model)
        W_O_raw = (
            o_proj_mod.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
        if attn.q_proj.bias is not None:
            b_Q = attn.q_proj.bias.detach().cpu().to(torch.float64).view(n_q, head_dim)
        if attn.k_proj.bias is not None:
            b_K = attn.k_proj.bias.detach().cpu().to(torch.float64).view(n_kv, head_dim)
        cfg = attn_cfg
    else:
        raise ValueError(f"Unsupported layer type for canonical extraction: {type(layer).__name__}")

    if n_q % n_kv != 0:
        raise ValueError(f"n_q ({n_q}) not divisible by n_kv ({n_kv})")

    # 2. Pre-attention norm folding (RMSNorm gamma, or LayerNorm gamma + mean-centering P_c + bias folding)
    gamma = norm.weight.detach().cpu().to(torch.float64).reshape(d_model)
    if "gemma" in type(norm).__name__.lower():
        gamma = gamma + 1.0
    _check_finite(gamma, f"layer_{layer_idx}_norm_gamma")
    norm_bias = getattr(norm, "bias", None)
    if norm_type == "layernorm" and norm_bias is not None:
        beta_ln = norm_bias.detach().cpu().to(torch.float64).reshape(d_model)
        _check_finite(beta_ln, f"layer_{layer_idx}_norm_bias")
        shift_Q = torch.einsum("hjd,d->hj", W_Q_raw, beta_ln)
        shift_K = torch.einsum("hjd,d->hj", W_K_raw, beta_ln)
        b_Q = shift_Q if b_Q is None else (b_Q + shift_Q)
        b_K = shift_K if b_K is None else (b_K + shift_K)

    def _fold_pre_norm(W: Tensor) -> Tensor:
        U = W * gamma.view(1, 1, d_model)
        if norm_type == "layernorm":
            U = U - U.mean(dim=-1, keepdim=True)
        return U

    W_Q_tilde = _fold_pre_norm(W_Q_raw)
    W_K_tilde_kv = _fold_pre_norm(W_K_raw)
    W_V_tilde_kv = _fold_pre_norm(W_V_raw)

    # 3. QK-Norm folding (BEFORE GQA expansion so full-width OLMoE k_norm aligns cleanly)
    q_norm = getattr(attn, "q_norm", None) if attn is not None else None
    k_norm = getattr(attn, "k_norm", None) if attn is not None else None
    has_qk_norm = (q_norm is not None) and (k_norm is not None) and hasattr(q_norm, "weight") and hasattr(k_norm, "weight")
    qk_norm_mode = "none"

    if has_qk_norm:
        gq = q_norm.weight.detach().cpu().to(torch.float64).reshape(-1)
        gk = k_norm.weight.detach().cpu().to(torch.float64).reshape(-1)
        if "gemma" in type(q_norm).__name__.lower():
            gq = gq + 1.0
        if "gemma" in type(k_norm).__name__.lower():
            gk = gk + 1.0
        if gq.numel() == head_dim and gk.numel() == head_dim:
            # Per-head RMSNorm (Qwen3Moe)
            qk_norm_mode = "per_head"
            W_Q_hat = W_Q_tilde * gq.view(1, head_dim, 1)
            W_K_hat_kv = W_K_tilde_kv * gk.view(1, head_dim, 1)
            # Linearized RMS under unit-RMS isotropic input: sigma_q^(h) = ||W_Q_tilde^(h)||_F / sqrt(hd)
            sq = torch.linalg.matrix_norm(W_Q_tilde, ord="fro", dim=(-2, -1)) / math.sqrt(float(head_dim))
            sk = torch.linalg.matrix_norm(W_K_tilde_kv, ord="fro", dim=(-2, -1)) / math.sqrt(float(head_dim))
            W_Q_bar = torch.where(sq.view(n_q, 1, 1) > 1e-12, W_Q_hat / sq.clamp_min(1e-12).view(n_q, 1, 1), torch.zeros_like(W_Q_hat))
            W_K_bar_kv = torch.where(sk.view(n_kv, 1, 1) > 1e-12, W_K_hat_kv / sk.clamp_min(1e-12).view(n_kv, 1, 1), torch.zeros_like(W_K_hat_kv))
        elif gq.numel() == n_q * head_dim and gk.numel() == n_kv * head_dim:
            # Full-width RMSNorm (OLMoE)
            qk_norm_mode = "full_width"
            W_Q_hat = W_Q_tilde * gq.view(n_q, head_dim, 1)
            W_K_hat_kv = W_K_tilde_kv * gk.view(n_kv, head_dim, 1)
            sq_full = float(torch.linalg.norm(W_Q_tilde).item()) / math.sqrt(float(n_q * head_dim))
            sk_full = float(torch.linalg.norm(W_K_tilde_kv).item()) / math.sqrt(float(n_kv * head_dim))
            W_Q_bar = W_Q_hat / sq_full if sq_full > 1e-12 else torch.zeros_like(W_Q_hat)
            W_K_bar_kv = W_K_hat_kv / sk_full if sk_full > 1e-12 else torch.zeros_like(W_K_hat_kv)
        else:
            raise ValueError(
                f"Unexpected QK-norm weight sizes: q_norm={gq.numel()}, k_norm={gk.numel()} "
                f"(n_q={n_q}, n_kv={n_kv}, head_dim={head_dim})"
            )
    else:
        W_Q_hat = W_Q_tilde
        W_K_hat_kv = W_K_tilde_kv
        W_Q_bar = W_Q_tilde
        W_K_bar_kv = W_K_tilde_kv

    # 4. GQA expansion (n_kv -> n_q)
    g = n_q // n_kv
    if g > 1:
        W_K_tilde = W_K_tilde_kv.repeat_interleave(g, dim=0).contiguous()
        W_K_hat = W_K_hat_kv.repeat_interleave(g, dim=0).contiguous()
        W_K_bar = W_K_bar_kv.repeat_interleave(g, dim=0).contiguous()
        W_V_tilde = W_V_tilde_kv.repeat_interleave(g, dim=0).contiguous()
        if b_K is not None:
            b_K = b_K.repeat_interleave(g, dim=0).contiguous()
    else:
        W_K_tilde = W_K_tilde_kv.contiguous()
        W_K_hat = W_K_hat_kv.contiguous()
        W_K_bar = W_K_bar_kv.contiguous()
        W_V_tilde = W_V_tilde_kv.contiguous()

    # 5. Per-layer RoPE low-frequency mask
    inv_freq = _extract_inv_freq_from_rotary(rotary_emb, layer_type=layer_type)
    cfg_theta, cfg_pct = _read_rope_theta_and_pct(cfg, layer_idx=layer_idx, layer_type=layer_type)
    use_theta = float(rope_theta) if rope_theta is not None else cfg_theta
    rope_omegas, lowfreq_mask, lowfreq_cos = compute_lowfreq_rope_mask(
        head_dim=head_dim,
        arch=arch,
        inv_freq=inv_freq,
        rope_theta=use_theta,
        partial_rotary_factor=cfg_pct,
        l_ref=l_ref,
    )

    for name_t, tens in (
        ("W_Q_tilde", W_Q_tilde),
        ("W_K_tilde", W_K_tilde),
        ("W_V_tilde", W_V_tilde),
        ("W_O", W_O_raw),
    ):
        _check_finite(tens, f"layer_{layer_idx}_{name_t}")

    return CanonicalAttnWeights(
        layer_idx=int(layer_idx),
        arch=arch,
        d_model=d_model,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        W_Q_tilde=W_Q_tilde,
        W_K_tilde=W_K_tilde,
        W_V_tilde=W_V_tilde,
        W_Q_hat=W_Q_hat,
        W_K_hat=W_K_hat,
        W_Q_bar=W_Q_bar,
        W_K_bar=W_K_bar,
        W_O=W_O_raw,
        b_Q=b_Q,
        b_K=b_K,
        norm_type=norm_type,
        has_qk_norm=has_qk_norm,
        qk_norm_mode=qk_norm_mode,
        rope_omegas=rope_omegas,
        lowfreq_mask=lowfreq_mask,
        lowfreq_cos_weights=lowfreq_cos,
    )


def extract_canonical_model_weights(
    model: nn.Module,
    *,
    cfg: Any | None = None,
    l_ref: int = 64,
) -> list[CanonicalAttnWeights]:
    """Extract canonical ``fp64`` attention weights for every layer of a model or slice."""
    target = getattr(model, "backbone", model)
    if isinstance(target, FeynmanV2Operator):
        out: list[CanonicalAttnWeights] = []
        for idx, (lyr, theta) in enumerate(zip(target.layers, target.layer_rope_thetas)):
            out.append(extract_canonical_attn_layer(lyr, cfg=None, layer_idx=idx, rope_theta=theta, l_ref=l_ref))
        return out

    if hasattr(target, "layers") and isinstance(target.layers, nn.ModuleList):
        layers = target.layers
        use_cfg = cfg if cfg is not None else getattr(target, "cfg", getattr(target, "config", None))
        rotary_emb = getattr(target, "rotary_emb", None)
        layer_types = getattr(target, "layer_types", None)
        layer_indices = getattr(target, "layer_indices", list(range(len(layers))))
        rope_theta_attr = getattr(target, "rope_theta", None)
        out = []
        for loc_i, lyr in enumerate(layers):
            g_idx = int(layer_indices[loc_i]) if loc_i < len(layer_indices) else loc_i
            lt = layer_types[loc_i] if (layer_types is not None and loc_i < len(layer_types)) else None
            out.append(
                extract_canonical_attn_layer(
                    lyr,
                    cfg=use_cfg,
                    layer_idx=g_idx,
                    rotary_emb=rotary_emb,
                    rope_theta=rope_theta_attr if (use_cfg is None and rotary_emb is None) else None,
                    layer_type=lt,
                    l_ref=l_ref,
                )
            )
        return out

    base = _get_base_backbone(target)
    layers = _get_decoder_layers(target)
    rotary_emb = _get_rotary_emb(target, base)
    use_cfg = cfg if cfg is not None else getattr(base, "config", getattr(target, "config", None))
    layer_types = getattr(use_cfg, "layer_types", None) if use_cfg is not None else None
    out = []
    for idx, lyr in enumerate(layers):
        lt = layer_types[idx] if (layer_types is not None and idx < len(layer_types)) else None
        out.append(
            extract_canonical_attn_layer(
                lyr,
                cfg=use_cfg,
                layer_idx=idx,
                rotary_emb=rotary_emb,
                layer_type=lt,
                l_ref=l_ref,
            )
        )
    return out


def _apply_rope_from_omegas_f64(x: Tensor, omegas: Tensor, positions: Tensor) -> Tensor:
    """Apply exact ``fp64`` RoPE (supports full, partial, and zero-RoPE) to ``[B, H, T, hd]``."""
    if float(omegas.abs().max().item()) == 0.0:
        return x
    # Rotated prefix channels have omega > 0; determine rotated width
    nz = torch.nonzero(omegas > 0, as_tuple=False).reshape(-1)
    if nz.numel() == 0:
        return x
    d_rot = int(nz[-1].item()) + 1
    if d_rot % 2 != 0:
        d_rot += 1
    m_rot = d_rot // 2
    inv_freq = omegas[:m_rot]  # [m_rot]
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq.view(1, 1, m_rot)  # [B, T, m_rot]
    cos = torch.cos(angles).unsqueeze(1)  # [B, 1, T, m_rot]
    sin = torch.sin(angles).unsqueeze(1)
    x_rot = x[..., :d_rot]
    x_pass = x[..., d_rot:]
    x1, x2 = x_rot[..., :m_rot], x_rot[..., m_rot:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if x_pass.shape[-1] > 0:
        return torch.cat([y1, y2, x_pass], dim=-1)
    return torch.cat([y1, y2], dim=-1)


def compute_p_prev_probe_layer(
    layer_w: CanonicalAttnWeights,
    *,
    seq_len: int = 64,
    batch_size: int = 16,
    seed: int = 17001,
    embed_positions: Tensor | None = None,
) -> Tensor:
    """Data-free deterministic anchor+Gaussian probe for ``P_prev_probe(h_1)`` in ``fp64``.

    Works identically on bias-driven heads (e.g. ``Feynman v2 L0`` where ``W_Q=W_K=0``)
    and weight-driven pretrained RoPE / sinusoidal heads. Returns ``[n_q_heads]`` in ``[0, 1]``.
    """
    B = max(2, int(batch_size))
    T = max(8, int(seq_len))
    if layer_w.arch in ("musicgen", "gpt2", "opt", "tinylm_abs") and embed_positions is not None:
        T = min(T, int(embed_positions.shape[0]))
    D = layer_w.d_model
    hd = layer_w.head_dim

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 997 * layer_w.layer_idx)
    # Deterministic anchor + Gaussian sequence with exact unit-RMS tokens:
    #   x_{b,t} = sqrt(0.75) * u_b + sqrt(0.25) * z_{b,t}
    # Shared anchor u_b excites lag-1 RoPE heads; i.i.d. z_{b,t} defeats content self-matching.
    u = torch.randn((B, 1, D), generator=gen, dtype=torch.float64)
    if layer_w.norm_type == "layernorm":
        u = u - u.mean(dim=-1, keepdim=True)
    elif B >= 4:
        # Include constant all-ones anchor direction for RMSNorm models whose positional
        # anchor aligns with the mean norm weight direction.
        u[0, 0, :] = 1.0
    u = u / torch.sqrt((u ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-12)

    z = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    if layer_w.norm_type == "layernorm":
        z = z - z.mean(dim=-1, keepdim=True)
    z = z / torch.sqrt((z ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-12)

    x = math.sqrt(0.75) * u + math.sqrt(0.25) * z
    if layer_w.arch in ("musicgen", "gpt2", "opt", "tinylm_abs") and embed_positions is not None:
        pos_emb = embed_positions[:T].detach().cpu().to(torch.float64).unsqueeze(0)
        x = x + pos_emb
    x = x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-12)

    # Project using linearized norm-folded Q/K maps + optional biases
    # q, k: [B, H, T, hd]
    q = torch.einsum("hjd,btd->bhtj", layer_w.W_Q_bar, x)
    k = torch.einsum("hjd,btd->bhtj", layer_w.W_K_bar, x)
    if layer_w.b_Q is not None:
        q = q + layer_w.b_Q.view(1, layer_w.n_q_heads, 1, hd)
    if layer_w.b_K is not None:
        k = k + layer_w.b_K.view(1, layer_w.n_q_heads, 1, hd)

    pos = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, -1)
    q = _apply_rope_from_omegas_f64(q, layer_w.rope_omegas, pos)
    k = _apply_rope_from_omegas_f64(k, layer_w.rope_omegas, pos)

    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(hd))
    if layer_w.arch in ("bloom", "tinylm_alibi"):
        # Add exact Press et al. geometric ALiBi slopes: -m_h * (i - j)
        H = layer_w.n_q_heads
        closest_pow2 = 2 ** math.floor(math.log2(H))
        base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
        slopes = torch.pow(torch.tensor(base, dtype=torch.float64), torch.arange(1, 1 + closest_pow2, dtype=torch.float64))
        if closest_pow2 != H:
            eb = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
            nrem = min(closest_pow2, H - closest_pow2)
            slopes = torch.cat([slopes, torch.pow(torch.tensor(eb, dtype=torch.float64), torch.arange(1, 1 + 2 * nrem, 2, dtype=torch.float64))])
        idx = torch.arange(T, dtype=torch.float64)
        rel = idx[:, None] - idx[None, :]  # i - j
        logits = logits - slopes.view(1, H, 1, 1) * rel.view(1, 1, T, T)
    causal_block = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(causal_block.view(1, 1, T, T), float("-inf"))
    attn = torch.softmax(logits, dim=-1)  # [B, H, T, T]

    # Second-half lag-1 diagonal A(t, t-1) for t in [T//2, T-1] -> uniform floor ~0.02, Feynman L0.H0 = 1.000
    diag_prev = torch.diagonal(attn, offset=-1, dim1=-2, dim2=-1)  # [B, H, T-1]
    start_idx = max(0, (T // 2) - 1)
    p_prev = diag_prev[:, :, start_idx:].mean(dim=(0, 2)).clamp(0.0, 1.0)
    return p_prev  # [H] fp64


@dataclass
class _LayerWilsonFactors:
    layer_idx: int
    n_q_heads: int
    head_dim: int
    r_low: int
    p_prev: Tensor       # [H] fp64
    beta_qk: Tensor      # [H] fp64
    q_bar_scale: Tensor  # [H] fp64 (1/sigma_q for QK-norm, else 1.0)
    k_bar_scale: Tensor  # [H] fp64 (1/sigma_k for QK-norm, else 1.0)
    O_fro: Tensor        # [H] fp64
    O_op: Tensor         # [H] fp64
    K_fro: Tensor        # [H] fp64
    K_op: Tensor         # [H] fp64
    RQ_fro: Tensor       # [H] fp64
    R_V: Tensor          # [H, k_v, hd] fp64
    R_Q: Tensor          # [H, k_q, r_low] fp64 (or empty if r_low == 0)
    O1: Tensor           # [d, H * hd] compact (fp64 or fp32)
    V1_T: Tensor         # [d, H * hd] compact (fp64 or fp32)
    Q_low: Tensor        # [H * r_low, d] compact (fp64 or fp32)
    K_low: Tensor        # [H * r_low, d] compact (fp64 or fp32)
    cos_low_w: Tensor    # [r_low] fp64 sqrt(cos_weights[idx_low])
    bento_rho: Tensor    # [H] fp64 Bento (2611.12206) single-head |tr(W_{QK,low})| / (||W_{QK,low}||_F * sqrt(r_low))
    bento_signed: Tensor # [H] fp64 signed tr(W_{QK,low}) / (||W_{QK,low}||_F * sqrt(r_low))
    abs_ov_id: Tensor    # [H] fp64 single-head |tr(W_OV)| / (||W_OV||_F * sqrt(hd))


def _extract_layer_wilson_factors(
    lw: CanonicalAttnWeights,
    *,
    seq_len: int,
    seed: int,
    embed_positions: Tensor | None,
    store_dtype: torch.dtype,
) -> _LayerWilsonFactors:
    """Compute compact per-layer QR factors & norms in ``fp64``, immediately discarding
    redundant full ``d x d`` projections so peak RAM stays minimal even on 12B models.
    """
    H = lw.n_q_heads
    hd = lw.head_dim
    d = lw.d_model
    p_prev = compute_p_prev_probe_layer(lw, seq_len=seq_len, seed=seed, embed_positions=embed_positions)
    idx_low = torch.nonzero(lw.lowfreq_mask, as_tuple=False).reshape(-1)
    r_low = int(idx_low.numel())

    # Batched thin QR for V1^T ([H, d, hd]), W_Q_bar^T ([H, d, hd]), W_K_bar^T ([H, d, hd])
    V_T = lw.W_V_tilde.transpose(-2, -1).contiguous()  # [H, d, hd]
    _, R_V = torch.linalg.qr(V_T, mode="reduced")      # [H, k_v, hd]
    _, R_Qb = torch.linalg.qr(lw.W_Q_bar.transpose(-2, -1).contiguous(), mode="reduced")
    _, R_Kb = torch.linalg.qr(lw.W_K_bar.transpose(-2, -1).contiguous(), mode="reduced")
    beta_qk = torch.linalg.matrix_norm(torch.matmul(R_Qb, R_Kb.transpose(-2, -1)), ord="fro", dim=(-2, -1)) / math.sqrt(float(hd))

    # Ratio ||W_Q_bar[h]||_F / ||W_Q_hat[h]||_F for exact beta_comp recovery
    qhat_n = torch.linalg.matrix_norm(lw.W_Q_hat, ord="fro", dim=(-2, -1))
    qbar_n = torch.linalg.matrix_norm(lw.W_Q_bar, ord="fro", dim=(-2, -1))
    khat_n = torch.linalg.matrix_norm(lw.W_K_hat, ord="fro", dim=(-2, -1))
    kbar_n = torch.linalg.matrix_norm(lw.W_K_bar, ord="fro", dim=(-2, -1))
    q_bar_scale = torch.where(qhat_n > 1e-15, qbar_n / qhat_n.clamp_min(1e-15), torch.ones_like(qhat_n))
    k_bar_scale = torch.where(khat_n > 1e-15, kbar_n / khat_n.clamp_min(1e-15), torch.ones_like(khat_n))

    O_fro = torch.linalg.matrix_norm(lw.W_O, ord="fro", dim=(-2, -1))
    O_op = torch.zeros(H, dtype=torch.float64)
    nz_o = O_fro > 1e-15
    if nz_o.any():
        O_op[nz_o] = torch.linalg.matrix_norm(lw.W_O[nz_o], ord=2, dim=(-2, -1))

    # Single-head |OV_id| baseline: |tr(W_O @ W_V_tilde)| / (||W_O @ W_V_tilde||_F * sqrt(hd))
    _, R_O = torch.linalg.qr(lw.W_O.contiguous(), mode="reduced")  # [H, k_o, hd]
    ov_tr = (lw.W_O * V_T).sum(dim=(-2, -1))                       # [H]
    ov_fro = torch.linalg.matrix_norm(torch.matmul(R_O, R_V.transpose(-2, -1)), ord="fro", dim=(-2, -1))
    abs_ov_id = torch.where(
        ov_fro > 1e-15,
        (ov_tr.abs() / (ov_fro * math.sqrt(float(hd))).clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(ov_tr),
    )

    if r_low > 0:
        Q_low_h = lw.W_Q_hat[:, idx_low, :].contiguous()  # [H, r_low, d]
        K_low_h = lw.W_K_hat[:, idx_low, :].contiguous()  # [H, r_low, d]
        _, R_Q = torch.linalg.qr(Q_low_h.transpose(-2, -1).contiguous(), mode="reduced")  # [H, k_q, r_low]
        _, R_K_low = torch.linalg.qr(K_low_h.transpose(-2, -1).contiguous(), mode="reduced")
        qk_low_tr = (Q_low_h * K_low_h).sum(dim=(-2, -1))
        qk_low_fro = torch.linalg.matrix_norm(torch.matmul(R_Q, R_K_low.transpose(-2, -1)), ord="fro", dim=(-2, -1))
        sqrt_r_low = math.sqrt(float(r_low))
        bento_signed = torch.where(
            qk_low_fro > 1e-15,
            (qk_low_tr / (qk_low_fro * sqrt_r_low).clamp_min(1e-30)).clamp(-1.0, 1.0),
            torch.zeros_like(qk_low_tr),
        )
        bento_rho = bento_signed.abs()
        RQ_fro = torch.linalg.matrix_norm(R_Q, ord="fro", dim=(-2, -1))
        K_fro = torch.linalg.matrix_norm(K_low_h, ord="fro", dim=(-2, -1))
        K_op = torch.zeros(H, dtype=torch.float64)
        nz_k = K_fro > 1e-15
        if nz_k.any():
            K_op[nz_k] = torch.linalg.matrix_norm(K_low_h[nz_k], ord=2, dim=(-2, -1))
        Q_low_mat = Q_low_h.reshape(H * r_low, d).to(dtype=store_dtype).contiguous()
        K_low_mat = K_low_h.reshape(H * r_low, d).to(dtype=store_dtype).contiguous()
        cos_low_w = torch.sqrt(lw.lowfreq_cos_weights[idx_low].clamp_min(0.0))
    else:
        R_Q = torch.empty((H, 0, 0), dtype=torch.float64)
        bento_signed = torch.zeros(H, dtype=torch.float64)
        bento_rho = torch.zeros(H, dtype=torch.float64)
        RQ_fro = torch.zeros(H, dtype=torch.float64)
        K_fro = torch.zeros(H, dtype=torch.float64)
        K_op = torch.zeros(H, dtype=torch.float64)
        Q_low_mat = torch.empty((0, d), dtype=store_dtype)
        K_low_mat = torch.empty((0, d), dtype=store_dtype)
        cos_low_w = torch.empty((0,), dtype=torch.float64)

    # Pack O1 and V1^T as [d, H * hd] for single-BLAS-GEMM batched matmuls across all (H2, H1) pairs
    O1_mat = lw.W_O.permute(1, 0, 2).reshape(d, H * hd).to(dtype=store_dtype).contiguous()
    V1_T_mat = V_T.permute(1, 0, 2).reshape(d, H * hd).to(dtype=store_dtype).contiguous()

    return _LayerWilsonFactors(
        layer_idx=int(lw.layer_idx),
        n_q_heads=H,
        head_dim=hd,
        r_low=r_low,
        p_prev=p_prev,
        beta_qk=beta_qk,
        q_bar_scale=q_bar_scale,
        k_bar_scale=k_bar_scale,
        O_fro=O_fro,
        O_op=O_op,
        K_fro=K_fro,
        K_op=K_op,
        RQ_fro=RQ_fro,
        R_V=R_V,
        R_Q=R_Q,
        O1=O1_mat,
        V1_T=V1_T_mat,
        Q_low=Q_low_mat,
        K_low=K_low_mat,
        cos_low_w=cos_low_w,
        bento_rho=bento_rho,
        bento_signed=bento_signed,
        abs_ov_id=abs_ov_id,
    )


def extract_wilson_factors_streaming(
    layers_or_model: Sequence[CanonicalAttnWeights] | nn.Module,
    *,
    cfg: Any | None = None,
    l_ref: int = 64,
    seq_len: int = 64,
    seed: int = 17001,
    embed_positions: Tensor | None = None,
    release_layers: bool = False,
    store_dtype: torch.dtype | None = None,
) -> tuple[list[_LayerWilsonFactors], bool]:
    """Stream layer-by-layer into compact per-layer QR factors, freeing raw projections
    (and optionally source model layers when ``release_layers=True``) immediately so
    callers can ``del model_obj; gc.collect()`` BEFORE running the Wilson loop.

    Returns ``(factors, recommend_gpu_blas)``.
    """
    factors: list[_LayerWilsonFactors] = []
    use_gpu_blas = False

    if isinstance(layers_or_model, nn.Module):
        target = getattr(layers_or_model, "backbone", layers_or_model)
        if embed_positions is None and hasattr(target, "embed_positions"):
            ep = getattr(target, "embed_positions")
            if hasattr(ep, "weights"):
                embed_positions = ep.weights

        if isinstance(target, FeynmanV2Operator):
            raw_layers = target.layers
            use_cfg = None
            rotary_emb = None
            layer_types = None
            layer_indices = list(range(len(raw_layers)))
            thetas: Sequence[float] | None = target.layer_rope_thetas
            fallback_theta = None
        elif hasattr(target, "layers") and isinstance(target.layers, nn.ModuleList):
            raw_layers = target.layers
            use_cfg = cfg if cfg is not None else getattr(target, "cfg", getattr(target, "config", None))
            rotary_emb = getattr(target, "rotary_emb", None)
            if rotary_emb is None:
                rotary_emb = _get_rotary_emb(target, _get_base_backbone(target))
            layer_types = getattr(target, "layer_types", None)
            if layer_types is None and use_cfg is not None:
                layer_types = getattr(use_cfg, "layer_types", None)
            layer_indices = list(getattr(target, "layer_indices", range(len(raw_layers))))
            thetas = None
            fallback_theta = getattr(target, "rope_theta", None) if (use_cfg is None and rotary_emb is None) else None
        else:
            base = _get_base_backbone(target)
            raw_layers = _get_decoder_layers(target)
            rotary_emb = _get_rotary_emb(target, base)
            use_cfg = cfg if cfg is not None else getattr(base, "config", getattr(target, "config", None))
            layer_types = getattr(use_cfg, "layer_types", None) if use_cfg is not None else None
            layer_indices = list(range(len(raw_layers)))
            thetas = None
            fallback_theta = None

        n_layers_mod = len(raw_layers)
        if n_layers_mod < 2:
            raise ValueError(f"Need at least 2 attention layers for 2-layer K-composition, got {n_layers_mod}")

        d_est = int(
            getattr(target, "hidden_dim", None)
            or getattr(target, "hidden_size", None)
            or getattr(use_cfg, "hidden_size", 0)
            or 768
        )
        total_est = n_layers_mod * d_est * d_est
        eff_store_dtype = store_dtype if store_dtype is not None else (
            torch.float32 if total_est > 40_000_000 else torch.float64
        )
        use_gpu_blas = (total_est > 40_000_000)

        for loc_i in range(n_layers_mod):
            lyr = raw_layers[loc_i]
            g_idx = int(layer_indices[loc_i]) if loc_i < len(layer_indices) else loc_i
            lt = layer_types[loc_i] if (layer_types is not None and loc_i < len(layer_types)) else None
            th_i = float(thetas[loc_i]) if thetas is not None else fallback_theta
            lw = extract_canonical_attn_layer(
                lyr,
                cfg=use_cfg,
                layer_idx=g_idx,
                rotary_emb=rotary_emb,
                rope_theta=th_i,
                layer_type=lt,
                l_ref=l_ref,
            )
            factors.append(
                _extract_layer_wilson_factors(
                    lw, seq_len=seq_len, seed=seed, embed_positions=embed_positions, store_dtype=eff_store_dtype
                )
            )
            del lw
            if release_layers:
                raw_layers[loc_i] = nn.Identity()
                if (loc_i + 1) % 4 == 0:
                    gc.collect()
        if release_layers:
            gc.collect()
    else:
        layer_ws = list(layers_or_model)
        if len(layer_ws) < 2:
            raise ValueError(f"Need at least 2 attention layers for 2-layer K-composition, got {len(layer_ws)}")
        total_est = sum(lw.n_q_heads * lw.head_dim * lw.d_model for lw in layer_ws)
        eff_store_dtype = store_dtype if store_dtype is not None else (
            torch.float32 if total_est > 40_000_000 else torch.float64
        )
        use_gpu_blas = (total_est > 40_000_000)
        for lw in layer_ws:
            factors.append(
                _extract_layer_wilson_factors(
                    lw, seq_len=seq_len, seed=seed, embed_positions=embed_positions, store_dtype=eff_store_dtype
                )
            )
    return factors, use_gpu_blas


def compute_phi_platonic_from_factors(
    factors: Sequence[_LayerWilsonFactors],
    *,
    work_device: torch.device | str | None = None,
    use_gpu_blas: bool = False,
    release_factors: bool = False,
) -> dict[str, Any]:
    """Run vectorized BLAS-batched 2-layer signed K-composition Wilson loop over compact factors."""
    blas_dev = (
        torch.device(work_device)
        if work_device is not None
        else (torch.device("cuda") if (use_gpu_blas and torch.cuda.is_available()) else torch.device("cpu"))
    )

    n_layers = len(factors)
    if n_layers < 2:
        raise ValueError(f"Need at least 2 attention layers for 2-layer K-composition, got {n_layers}")
    r_low_per_layer = [f.r_low for f in factors]
    beta_qk_matrix = [f.beta_qk.tolist() for f in factors]
    p_prev_list = [f.p_prev for f in factors]

    best_phi_platonic = -1.0
    best_phi_kcomp = -1.0
    best_phi_raw = -1.0
    best_phi_adjacent = -1.0
    best_phi_cos = -1.0
    best_phi_wang_unsigned = 0.0
    best_tau_k_max = 0.0
    best_pair: dict[str, Any] = {}
    best_by_receiver: dict[tuple[int, int], tuple[float, float, float, int, int]] = {}

    for l1 in range(n_layers - 1):
        f1 = factors[l1]
        H1, hd1 = f1.n_q_heads, f1.head_dim
        valid_h1 = f1.O_fro > 1e-15
        if not valid_h1.any():
            if release_factors:
                f1.O1 = torch.empty((0, 0), dtype=f1.O1.dtype)
                f1.V1_T = torch.empty((0, 0), dtype=f1.V1_T.dtype)
            continue

        O1_dev = f1.O1.to(device=blas_dev)
        V1_T_dev = f1.V1_T.to(device=blas_dev)
        R_V_dev = f1.R_V.to(device=blas_dev)

        for l2 in range(l1 + 1, n_layers):
            f2 = factors[l2]
            r = f2.r_low
            if r == 0:
                continue
            H2 = f2.n_q_heads
            valid_h2 = (f2.K_fro > 1e-15) & (f2.RQ_fro > 1e-15)
            if not valid_h2.any():
                continue

            r_eff = min(r, hd1)
            sqrt_r_eff = math.sqrt(float(r_eff))

            # 2 vectorized BLAS GEMMs across ALL H2 x H1 pairs simultaneously!
            K_dev = f2.K_low.to(device=blas_dev)
            Q_dev = f2.Q_low.to(device=blas_dev)
            R_Q_dev = f2.R_Q.to(device=blas_dev)

            C_all = (K_dev @ O1_dev).view(H2, r, H1, hd1).permute(0, 2, 1, 3).to(torch.float64)
            QV_all = (Q_dev @ V1_T_dev).view(H2, r, H1, hd1).permute(0, 2, 1, 3).to(torch.float64)

            tr_all = (C_all * QV_all).sum(dim=(-2, -1)).cpu()
            c_fro_all = torch.linalg.matrix_norm(C_all, ord="fro", dim=(-2, -1)).cpu()
            tmp = torch.matmul(R_Q_dev.unsqueeze(1), C_all)
            Z_all = torch.matmul(tmp, R_V_dev.unsqueeze(0).transpose(-2, -1))
            m_fro_all = torch.linalg.matrix_norm(Z_all, ord="fro", dim=(-2, -1)).cpu()

            w2_cos = (f2.cos_low_w * f2.cos_low_w).to(device=blas_dev).view(1, 1, r, 1)
            tr_cos = (C_all * QV_all * w2_cos).sum(dim=(-2, -1)).cpu()
            del K_dev, Q_dev, R_Q_dev, C_all, QV_all, tmp, Z_all

            valid_pair = valid_h2[:, None] & valid_h1[None, :] & (c_fro_all > 1e-15) & (m_fro_all > 1e-15)
            if not valid_pair.any():
                continue

            phi_raw_all = torch.where(
                valid_pair,
                (tr_all / (m_fro_all * sqrt_r_eff).clamp_min(1e-30)).clamp(0.0, 1.0),
                torch.zeros_like(tr_all),
            )
            tau_den = torch.minimum(
                f2.K_fro[:, None] * f1.O_op[None, :],
                f2.K_op[:, None] * f1.O_fro[None, :],
            )
            tau_k_all = torch.where(
                valid_pair & (tau_den > 1e-15),
                (c_fro_all / tau_den.clamp_min(1e-30)).clamp(0.0, 1.0),
                torch.zeros_like(c_fro_all),
            )
            # Wang (2608.22007) / Elhage unsigned Frobenius K-composition baseline
            wang_den = f2.K_fro[:, None] * f1.O_fro[None, :]
            wang_all = torch.where(
                valid_pair & (wang_den > 1e-15),
                (c_fro_all / wang_den.clamp_min(1e-30)).clamp(0.0, 1.0),
                torch.zeros_like(c_fro_all),
            )
            best_phi_wang_unsigned = max(best_phi_wang_unsigned, float(wang_all.max().item()))
            best_tau_k_max = max(best_tau_k_max, float(tau_k_all.max().item()))
            phi_kcomp_all = phi_raw_all * tau_k_all
            phi_plat_all = phi_kcomp_all * f1.p_prev[None, :]

            phi_cos_all = torch.where(
                valid_pair,
                (tr_cos / (m_fro_all * sqrt_r_eff).clamp_min(1e-30)).clamp(0.0, 1.0) * tau_k_all * f1.p_prev[None, :],
                torch.zeros_like(tr_cos),
            )

            best_phi_raw = max(best_phi_raw, float(phi_raw_all.max().item()))
            best_phi_kcomp = max(best_phi_kcomp, float(phi_kcomp_all.max().item()))
            best_phi_cos = max(best_phi_cos, float(phi_cos_all.max().item()))
            pair_max_plat = float(phi_plat_all.max().item())
            if l2 == l1 + 1:
                best_phi_adjacent = max(best_phi_adjacent, pair_max_plat)

            row_max_plat, row_arg_h1 = phi_plat_all.max(dim=1)
            for h2 in range(H2):
                h1_star = int(row_arg_h1[h2].item())
                p_val = float(row_max_plat[h2].item())
                kc_val = float(phi_kcomp_all[h2, h1_star].item())
                rx_key = (f2.layer_idx, h2)
                prev_rx = best_by_receiver.get(rx_key)
                if prev_rx is None or (p_val, kc_val) > (prev_rx[0], prev_rx[1]):
                    best_by_receiver[rx_key] = (p_val, kc_val, float(f2.beta_qk[h2].item()), f1.layer_idx, h1_star)

            if pair_max_plat > best_phi_platonic:
                best_phi_platonic = pair_max_plat
                flat_idx = int(phi_plat_all.argmax().item())
                h2_b, h1_b = divmod(flat_idx, H1)
                beta_comp_val = (
                    float(f2.q_bar_scale[h2_b].item())
                    * float(f2.k_bar_scale[h2_b].item())
                    * float(m_fro_all[h2_b, h1_b].item())
                    / math.sqrt(float(f2.head_dim))
                )
                best_pair = {
                    "l1": int(f1.layer_idx),
                    "h1": int(h1_b),
                    "l2": int(f2.layer_idx),
                    "h2": int(h2_b),
                    "phi_platonic": float(phi_plat_all[h2_b, h1_b].item()),
                    "phi_kcomp": float(phi_kcomp_all[h2_b, h1_b].item()),
                    "phi_raw": float(phi_raw_all[h2_b, h1_b].item()),
                    "tau_k": float(tau_k_all[h2_b, h1_b].item()),
                    "p_prev_probe": float(f1.p_prev[h1_b].item()),
                    "beta_qk_receiver": float(f2.beta_qk[h2_b].item()),
                    "beta_comp": float(beta_comp_val),
                    "r_low_l2": int(r),
                }
        del O1_dev, V1_T_dev, R_V_dev
        if release_factors:
            f1.O1 = torch.empty((0, 0), dtype=f1.O1.dtype)
            f1.V1_T = torch.empty((0, 0), dtype=f1.V1_T.dtype)

    phi_platonic = max(0.0, best_phi_platonic)
    phi_kcomp = max(0.0, best_phi_kcomp)
    phi_raw_max = max(0.0, best_phi_raw)
    phi_adjacent = max(0.0, best_phi_adjacent)
    phi_cos_weighted = max(0.0, best_phi_cos)

    # Top-4 distinct receiver heads
    ranked_rx = sorted(best_by_receiver.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)
    top4 = ranked_rx[:4]
    phi_top4 = float(sum(v[0] for _, v in top4) / max(len(top4), 1)) if top4 else 0.0

    all_betas = [b for row in beta_qk_matrix for b in row]
    beta_med = float(np.median(all_betas)) if all_betas else 0.0
    if top4:
        w_sum = sum(v[0] for _, v in top4)
        if w_sum > 1e-12:
            beta_eff = float(sum(v[0] * v[2] for _, v in top4) / w_sum)
        else:
            w_kc = sum(v[1] for _, v in top4)
            beta_eff = float(sum(v[1] * v[2] for _, v in top4) / w_kc) if w_kc > 1e-12 else beta_med
    else:
        beta_eff = beta_med

    p_prev_max = float(max(float(p.max().item()) for p in p_prev_list)) if p_prev_list else 0.0
    phi_bento_single_head = float(max(float(f.bento_rho.max().item()) for f in factors)) if factors else 0.0
    phi_bento_signed_max = float(max(float(f.bento_signed.max().item()) for f in factors)) if factors else 0.0
    max_abs_ov_id = float(max(float(f.abs_ov_id.max().item()) for f in factors)) if factors else 0.0

    return {
        "phi_platonic": float(phi_platonic),
        "phi_kcomp": float(phi_kcomp),
        "phi_raw": float(phi_raw_max),
        "phi_top4": float(phi_top4),
        "phi_adjacent": float(phi_adjacent),
        "phi_cos_weighted": float(phi_cos_weighted),
        "phi_wang_unsigned": float(best_phi_wang_unsigned),
        "tau_k_max": float(best_tau_k_max),
        "phi_bento_single_head": float(phi_bento_single_head),
        "phi_bento_signed_max": float(phi_bento_signed_max),
        "max_abs_ov_id": float(max_abs_ov_id),
        "beta_eff": float(beta_eff),
        "beta_top1": float(best_pair.get("beta_qk_receiver", beta_med)),
        "beta_comp": float(best_pair.get("beta_comp", 0.0)),
        "beta_med": float(beta_med),
        "p_prev_max": float(p_prev_max),
        "best_pair": best_pair,
        "r_low_per_layer": r_low_per_layer,
        "beta_qk_per_layer": beta_qk_matrix,
        "p_prev_per_layer": [p.tolist() for p in p_prev_list],
        "top4_receivers": [
            {
                "l2": int(k[0]),
                "h2": int(k[1]),
                "phi_platonic": float(v[0]),
                "phi_kcomp": float(v[1]),
                "beta_qk": float(v[2]),
                "l1": int(v[3]),
                "h1": int(v[4]),
            }
            for k, v in top4
        ],
    }


def compute_phi_platonic_and_beta_eff(
    layers_or_model: Sequence[CanonicalAttnWeights] | nn.Module,
    *,
    cfg: Any | None = None,
    l_ref: int = 64,
    seq_len: int = 64,
    seed: int = 17001,
    embed_positions: Tensor | None = None,
    release_layers: bool = False,
    store_dtype: torch.dtype | None = None,
    work_device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Compute exact ``O(d * d_h^2)`` QR-factored 2-layer signed K-composition Wilson loop
    ``Phi_Platonic``, ``Phi_kcomp``, ``Phi_top4``, and ``beta_eff``.

    Streams layer-by-layer into compact per-layer QR factors (freeing raw projections
    immediately — and optionally releasing source model layers when ``release_layers=True``)
    and evaluates all ``H2 x H1`` head pairs per ``(l1, l2)`` via 2 vectorized BLAS GEMMs
    (>100x faster than scalar head loops, exact ``< 1e-12`` match to dense ``fp64``).
    """
    factors, use_gpu_blas = extract_wilson_factors_streaming(
        layers_or_model,
        cfg=cfg,
        l_ref=l_ref,
        seq_len=seq_len,
        seed=seed,
        embed_positions=embed_positions,
        release_layers=release_layers,
        store_dtype=store_dtype,
    )
    return compute_phi_platonic_from_factors(
        factors,
        work_device=work_device,
        use_gpu_blas=use_gpu_blas,
        release_factors=True,
    )


def compute_auroc_and_mann_whitney(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """Exact rank-based AUROC and Mann–Whitney U p-value (using scipy when available)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return {"auroc": 0.5, "u_stat": 0.0, "p_value": 1.0, "n_pos": int(pos.size), "n_neg": int(neg.size)}
    # Exact tie-aware U statistic
    diff = pos[:, None] - neg[None, :]
    u = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    auroc = float(u / (pos.size * neg.size))
    try:
        from scipy.stats import mannwhitneyu
        res = mannwhitneyu(pos, neg, alternative="greater")
        pval = float(res.pvalue)
    except Exception:
        # Normal approximation fallback
        mu = 0.5 * pos.size * neg.size
        sigma = math.sqrt(pos.size * neg.size * (pos.size + neg.size + 1) / 12.0)
        z = (u - mu) / max(sigma, 1e-12)
        pval = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "auroc": auroc,
        "u_stat": u,
        "p_value": float(pval),
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
    }


def classify_phase_regime(
    phi_platonic: float,
    beta_eff: float,
    *,
    c1a_l64: float | None = None,
    c2_l64: float | None = None,
    is_null: bool = False,
    phi_thresh: float = 0.12,
    beta_freeze_thresh: float = 2.5,
) -> str:
    if is_null:
        return "null"
    if c1a_l64 is not None and c2_l64 is not None:
        if c1a_l64 < 0.35 and c2_l64 < 0.35:
            return "functional_fock"
        if c2_l64 < 0.35 and c1a_l64 >= 0.55:
            return "tropical_1nn"
    if phi_platonic < phi_thresh:
        return "null"
    if beta_eff > beta_freeze_thresh:
        return "tropical_1nn"
    return "functional_fock"


# ---------------------------------------------------------------------------
# 17A.2 — Exact Post-q_norm / Post-clip_qkv / Post-RoPE fp32 SDPA BetaScalingContext
# ---------------------------------------------------------------------------

_BETA_ATTN_IMPL_KEY = "exp17a_beta_fp32_sdpa"
_CAPTURE_ATTN_IMPL_KEY = "exp17a_capture_eager_fp32"

_CTX_LOCK = threading.Lock()
_ACTIVE_BETA_STACK: list["BetaScalingContext"] = []
_CUSTOM_SDPA_LOCAL = threading.local()
_ORIG_F_SDPA: Callable[..., Tensor] | None = None
_F_SDPA_WRAP_REFCOUNT: int = 0
_ACTIVE_CAPTURE_STACK: list["_EagerAttnCaptureContext"] = []


def _to_fp32_sdpa_mask(attn_mask: Tensor | None, kv_len: int, device: torch.device) -> Tensor | None:
    if attn_mask is None:
        return None
    m = attn_mask
    if m.ndim >= 4 and m.shape[-1] > kv_len:
        m = m[..., :kv_len]
    if m.dtype == torch.bool:
        return m.to(device=device)
    if m.is_floating_point():
        min_val = torch.finfo(m.dtype).min
        mf = m.to(device=device, dtype=torch.float32)
        return torch.where(mf <= float(min_val) * 0.5, torch.tensor(float("-inf"), device=device, dtype=torch.float32), mf)
    return m.to(device=device, dtype=torch.float32)


_WRAPPER_ATTN_KEYS: frozenset[str] = frozenset({_BETA_ATTN_IMPL_KEY, _CAPTURE_ATTN_IMPL_KEY})


def _record_true_orig_attn_impl(cfg: Any) -> Any:
    """Capture and return ``cfg``'s exact original ``_attn_implementation`` (preserving ``None``)
    and store the true non-wrapper implementation on ``cfg._exp17a_true_orig_attn_impl``.
    """
    cur = getattr(cfg, "_attn_implementation", None)
    if cur not in _WRAPPER_ATTN_KEYS:
        setattr(cfg, "_exp17a_true_orig_attn_impl", cur)
    return cur


def _resolve_true_orig_attn_impl(cfg: Any) -> str:
    """Return a guaranteed non-wrapper attention impl string (never recursing into our wrappers)."""
    true_orig = getattr(cfg, "_exp17a_true_orig_attn_impl", None) if cfg is not None else None
    if true_orig is None or true_orig in _WRAPPER_ATTN_KEYS:
        return "sdpa"
    return str(true_orig)


@torch.no_grad()
def _compute_logit_rms_and_entropy(
    q_f: Tensor,
    k_f: Tensor,
    scale_factor: float,
    mask_f: Tensor | None,
    is_causal: bool,
) -> tuple[list[float], list[float]]:
    """Compute exact per-head pre-softmax logit RMS & post-softmax Shannon entropy in ``fp32``."""
    # Disable outer AMP autocast so fp32 matmuls are NEVER silently downcast to bf16!
    with torch.amp.autocast(device_type=q_f.device.type, enabled=False):
        B, H, Tq, _ = q_f.shape
        Tk = k_f.shape[2]
        scores = torch.matmul(q_f.detach().float(), k_f.detach().float().transpose(-2, -1)) * float(scale_factor)
        valid = torch.ones((1, 1, Tq, Tk), device=q_f.device, dtype=torch.bool)
        if mask_f is not None:
            if mask_f.dtype == torch.bool:
                valid = valid & mask_f
                scores = scores.masked_fill(~mask_f, float("-inf"))
            else:
                valid = valid & torch.isfinite(mask_f)
                scores = scores + mask_f.float()
        elif is_causal:
            tril = torch.tril(torch.ones((Tq, Tk), device=q_f.device, dtype=torch.bool))
            valid = valid & tril.view(1, 1, Tq, Tk)
            scores = scores.masked_fill(~tril.view(1, 1, Tq, Tk), float("-inf"))

        probs = torch.softmax(scores, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)  # [B, H, Tq]
        ent_h = ent[:, :, 1:].mean(dim=(0, 2)) if Tq > 1 else ent.mean(dim=(0, 2))

        valid_exp = valid.expand(B, H, Tq, Tk)
        sq_valid = torch.where(valid_exp, scores * scores, torch.zeros_like(scores))
        cnt = valid_exp.sum(dim=(0, 2, 3)).clamp_min(1).to(torch.float32)
        rms_h = torch.sqrt(sq_valid.sum(dim=(0, 2, 3)) / cnt)
        return rms_h.detach().cpu().tolist(), ent_h.detach().cpu().tolist()


def _hf_beta_fp32_sdpa_forward(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Registered HF ``ALL_ATTENTION_FUNCTIONS`` ``fp32`` SDPA wrapper for ``BetaScalingContext``.

    Executes strictly AFTER ``q_norm``, ``clip_qkv``, and ``RoPE`` across Qwen2, Qwen3Moe,
    OLMoE, GPTNeoX, Llama, and MusicGen, with AMP autocast explicitly disabled.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    # Find innermost active BetaScalingContext targeting this module (if any)
    matched_ctx: BetaScalingContext | None = None
    matched_entry: tuple[int, Tensor] | None = None
    for ctx in reversed(_ACTIVE_BETA_STACK):
        entry = ctx._hf_module_scales.get(id(module))
        if entry is not None:
            matched_ctx = ctx
            matched_entry = entry
            break

    if matched_ctx is None or matched_entry is None:
        # Delegate untargeted modules directly to the true non-wrapper original attention impl!
        orig_impl = _resolve_true_orig_attn_impl(getattr(module, "config", None))
        fallback = ALL_ATTENTION_FUNCTIONS.get_interface(orig_impl, sdpa_attention_forward)
        return fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    layer_idx, scale_vec = matched_entry
    orig_dtype = query.dtype
    with torch.amp.autocast(device_type=query.device.type, enabled=False):
        q_f = query.float()
        k_f = key.float()
        v_f = value.float()

        # Expand GQA keys/values in fp32 if n_kv < n_q
        if k_f.shape[1] != q_f.shape[1]:
            n_rep = q_f.shape[1] // k_f.shape[1]
            k_f = k_f.repeat_interleave(n_rep, dim=1)
            v_f = v_f.repeat_interleave(n_rep, dim=1)

        sv = scale_vec.to(device=q_f.device, dtype=torch.float32).view(1, -1, 1, 1)
        q_f = q_f * sv

        scale_factor = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q_f.shape[-1])))
        q_len = int(q_f.shape[2])
        kv_len = int(k_f.shape[2])
        eff_is_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        mask_f = _to_fp32_sdpa_mask(attention_mask, kv_len, q_f.device)
        sdpa_is_causal = bool(q_len > 1 and mask_f is None and eff_is_causal)

        if matched_ctx.record_stats:
            rms_h, ent_h = _compute_logit_rms_and_entropy(q_f, k_f, scale_factor, mask_f, sdpa_is_causal)
            matched_ctx._record_layer_stats(layer_idx, rms_h, ent_h)

        if kwargs.get("output_attentions", False):
            scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale_factor
            if mask_f is not None:
                if mask_f.dtype == torch.bool:
                    scores = scores.masked_fill(~mask_f, float("-inf"))
                else:
                    scores = scores + mask_f
            elif sdpa_is_causal:
                causal_block = torch.triu(torch.ones((q_len, kv_len), device=q_f.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_block.view(1, 1, q_len, kv_len), float("-inf"))
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v_f)
            attn_out = attn_out.transpose(1, 2).contiguous().to(dtype=orig_dtype)
            return attn_out, attn_weights.to(dtype=orig_dtype)

        sdpa_fn = _ORIG_F_SDPA if _ORIG_F_SDPA is not None else F.scaled_dot_product_attention
        attn_out = sdpa_fn(
            q_f,
            k_f,
            v_f,
            attn_mask=mask_f,
            dropout_p=float(dropout) if module.training else 0.0,
            is_causal=sdpa_is_causal,
            scale=scale_factor,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().to(dtype=orig_dtype)
        return attn_out, None


def _wrapped_custom_fp32_sdpa(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    **kwargs: Any,
) -> Tensor:
    """Thread-local ``fp32`` SDPA wrapper for ``TinyCompilerBlock`` and ``_FeynmanAttnBlock``."""
    assert _ORIG_F_SDPA is not None
    stack = getattr(_CUSTOM_SDPA_LOCAL, "stack", None)
    if not stack:
        return _ORIG_F_SDPA(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs
        )
    ctx, layer_idx, scale_vec = stack[-1]
    orig_dtype = query.dtype
    with torch.amp.autocast(device_type=query.device.type, enabled=False):
        q_f = query.float()
        k_f = key.float()
        v_f = value.float()

        sv = scale_vec.to(device=q_f.device, dtype=torch.float32).view(1, -1, 1, 1)
        q_f = q_f * sv

        scale_factor = float(scale) if scale is not None else (1.0 / math.sqrt(float(q_f.shape[-1])))
        mask_f = _to_fp32_sdpa_mask(attn_mask, int(k_f.shape[2]), q_f.device)

        if ctx.record_stats:
            rms_h, ent_h = _compute_logit_rms_and_entropy(q_f, k_f, scale_factor, mask_f, bool(is_causal and mask_f is None))
            ctx._record_layer_stats(layer_idx, rms_h, ent_h)

        out_f = _ORIG_F_SDPA(
            q_f,
            k_f,
            v_f,
            attn_mask=mask_f,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale_factor,
            **kwargs,
        )
        return out_f.to(dtype=orig_dtype)


def _ensure_beta_attn_registered() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if _BETA_ATTN_IMPL_KEY not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(_BETA_ATTN_IMPL_KEY, _hf_beta_fp32_sdpa_forward)


def _resolve_layers_and_nheads(model: nn.Module) -> tuple[nn.ModuleList, list[int]]:
    target = getattr(model, "backbone", model)
    if hasattr(target, "layers") and isinstance(target.layers, nn.ModuleList):
        layers = target.layers
    else:
        layers = _get_decoder_layers(target)

    n_heads_list: list[int] = []
    for lyr in layers:
        if hasattr(lyr, "n_heads"):
            n_heads_list.append(int(lyr.n_heads))
        elif hasattr(lyr, "attention") and hasattr(lyr.attention, "query_key_value"):
            attn = lyr.attention
            hd = int(getattr(attn, "head_size", 0) or (attn.dense.weight.shape[0] // attn.config.num_attention_heads))
            n_heads_list.append(int(attn.query_key_value.weight.shape[0]) // (3 * hd))
        elif hasattr(lyr, "attn") and hasattr(lyr.attn, "c_attn"):
            attn = lyr.attn
            nh = int(getattr(attn, "num_heads", 0) or getattr(getattr(attn, "config", None), "n_head", 0) or getattr(getattr(attn, "config", None), "num_attention_heads", 0))
            n_heads_list.append(nh)
        elif hasattr(lyr, "self_attn"):
            attn = lyr.self_attn
            if hasattr(attn, "num_heads"):
                n_heads_list.append(int(attn.num_heads))
            else:
                hd = int(getattr(attn, "head_dim", None) or getattr(attn.config, "head_dim", None) or (
                    attn.q_proj.weight.shape[0] // attn.config.num_attention_heads
                ))
                n_heads_list.append(int(attn.q_proj.weight.shape[0]) // hd)
        else:
            raise ValueError(f"Cannot infer n_heads for layer type {type(lyr).__name__}")
    return layers, n_heads_list


class BetaScalingContext:
    """Exact differentiable ``fp32`` post-``q_norm`` / post-``clip_qkv`` / post-``RoPE``
    inverse-temperature scaling context.

    Supports ALL Exp 17A architectures:
      - HF models via ``ALL_ATTENTION_FUNCTIONS``: Qwen2, Qwen3Moe, OLMoE, GPTNeoX, Llama, MusicGen
      - Custom models via ``fp32`` SDPA wrapper: ``TinyCompilerLM`` / ``FrozenCompilerSlice``, ``FeynmanV2Operator``

    Zero weight mutation; autograd-compatible for adapter training; optional live
    pre-softmax logit RMS & attention entropy recording (``record_stats=True``).
    """

    def __init__(
        self,
        model: nn.Module,
        beta: float,
        target_heads: Sequence[tuple[int, int]] | Mapping[int, Sequence[int]] | None = None,
        *,
        record_stats: bool = False,
    ):
        if not math.isfinite(float(beta)) or float(beta) <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta}")
        self.model = model
        self.beta = float(beta)
        self.target_heads = target_heads
        self.record_stats = bool(record_stats)

        self._hf_module_scales: dict[int, tuple[int, Tensor]] = {}
        self._orig_impl_by_cfg: dict[int, Any] = {}
        self._saved_cfgs: list[tuple[Any, Any]] = []
        self._custom_hooks: list[Any] = []
        self._used_custom_sdpa: bool = False
        self._stats_rms: dict[int, list[list[float]]] = {}
        self._stats_ent: dict[int, list[list[float]]] = {}

    def _build_layer_head_map(self, n_layers: int, n_heads_list: list[int]) -> dict[int, list[int]]:
        if self.target_heads is None:
            return {li: list(range(n_heads_list[li])) for li in range(n_layers)}
        by_layer: dict[int, set[int]] = {}
        if isinstance(self.target_heads, Mapping):
            for li, hlist in self.target_heads.items():
                li_i = int(li)
                if not (0 <= li_i < n_layers):
                    raise ValueError(f"Target layer {li_i} out of range [0, {n_layers})")
                for hi in hlist:
                    hi_i = int(hi)
                    if not (0 <= hi_i < n_heads_list[li_i]):
                        raise ValueError(f"Target head ({li_i}, {hi_i}) out of range [0, {n_heads_list[li_i]})")
                    by_layer.setdefault(li_i, set()).add(hi_i)
        else:
            for li, hi in self.target_heads:
                li_i, hi_i = int(li), int(hi)
                if not (0 <= li_i < n_layers):
                    raise ValueError(f"Target layer {li_i} out of range [0, {n_layers})")
                if not (0 <= hi_i < n_heads_list[li_i]):
                    raise ValueError(f"Target head ({li_i}, {hi_i}) out of range [0, {n_heads_list[li_i]})")
                by_layer.setdefault(li_i, set()).add(hi_i)
        return {li: sorted(hs) for li, hs in by_layer.items()}

    def _record_layer_stats(self, layer_idx: int, rms_h: list[float], ent_h: list[float]) -> None:
        self._stats_rms.setdefault(int(layer_idx), []).append(rms_h)
        self._stats_ent.setdefault(int(layer_idx), []).append(ent_h)

    def reset_stats(self) -> None:
        self._stats_rms.clear()
        self._stats_ent.clear()

    def get_stats_summary(self) -> dict[str, Any]:
        """Return aggregated per-layer and targeted-head logit RMS & attention entropy."""
        per_layer_rms: dict[int, list[float]] = {}
        per_layer_ent: dict[int, list[float]] = {}
        all_rms: list[float] = []
        all_ent: list[float] = []
        for li, samples in sorted(self._stats_rms.items()):
            arr = np.mean(np.asarray(samples, dtype=np.float64), axis=0)
            per_layer_rms[li] = [float(x) for x in arr]
            all_rms.extend(per_layer_rms[li])
        for li, samples in sorted(self._stats_ent.items()):
            arr = np.mean(np.asarray(samples, dtype=np.float64), axis=0)
            per_layer_ent[li] = [float(x) for x in arr]
            all_ent.extend(per_layer_ent[li])
        return {
            "mean_logit_rms": float(np.mean(all_rms)) if all_rms else 0.0,
            "mean_attn_entropy": float(np.mean(all_ent)) if all_ent else 0.0,
            "per_layer_logit_rms": per_layer_rms,
            "per_layer_attn_entropy": per_layer_ent,
        }

    def __enter__(self) -> "BetaScalingContext":
        global _ORIG_F_SDPA, _F_SDPA_WRAP_REFCOUNT

        layers, n_heads_list = _resolve_layers_and_nheads(self.model)
        layer_map = self._build_layer_head_map(len(layers), n_heads_list)

        has_hf = False
        has_custom = False
        for li, heads in layer_map.items():
            lyr = layers[li]
            scale_vec = torch.ones(n_heads_list[li], dtype=torch.float32)
            for hi in heads:
                scale_vec[hi] = self.beta

            attn = _get_layer_attention(lyr)
            if attn is not None and hasattr(attn, "config"):
                has_hf = True
                self._hf_module_scales[id(attn)] = (li, scale_vec)
                cfg = attn.config
                if id(cfg) not in self._orig_impl_by_cfg:
                    orig = _record_true_orig_attn_impl(cfg)
                    self._orig_impl_by_cfg[id(cfg)] = orig
                    self._saved_cfgs.append((cfg, orig))
            else:
                # TinyCompilerBlock / _FeynmanAttnBlock
                has_custom = True

                def _make_hooks(loc_i: int, sv: Tensor):
                    def _pre(_mod: nn.Module, _inp: Any) -> None:
                        st = getattr(_CUSTOM_SDPA_LOCAL, "stack", None)
                        if st is None:
                            st = []
                            _CUSTOM_SDPA_LOCAL.stack = st
                        st.append((self, loc_i, sv))

                    def _post(_mod: nn.Module, _inp: Any, _out: Any) -> None:
                        st = getattr(_CUSTOM_SDPA_LOCAL, "stack", None)
                        if st:
                            st.pop()

                    return _pre, _post

                pre_fn, post_fn = _make_hooks(li, scale_vec)
                self._custom_hooks.append(lyr.register_forward_pre_hook(pre_fn))
                self._custom_hooks.append(lyr.register_forward_hook(post_fn))

        with _CTX_LOCK:
            if has_hf:
                _ensure_beta_attn_registered()
                _ACTIVE_BETA_STACK.append(self)
                for cfg, _ in self._saved_cfgs:
                    cfg._attn_implementation = _BETA_ATTN_IMPL_KEY
            if has_custom:
                if _F_SDPA_WRAP_REFCOUNT == 0:
                    _ORIG_F_SDPA = F.scaled_dot_product_attention
                    F.scaled_dot_product_attention = _wrapped_custom_fp32_sdpa  # type: ignore[assignment]
                _F_SDPA_WRAP_REFCOUNT += 1
                self._used_custom_sdpa = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _ORIG_F_SDPA, _F_SDPA_WRAP_REFCOUNT

        for h in self._custom_hooks:
            h.remove()
        self._custom_hooks.clear()

        with _CTX_LOCK:
            if self._saved_cfgs:
                for cfg, orig in self._saved_cfgs:
                    cfg._attn_implementation = orig
                self._saved_cfgs.clear()
            if self in _ACTIVE_BETA_STACK:
                _ACTIVE_BETA_STACK.remove(self)
            if self._used_custom_sdpa:
                _F_SDPA_WRAP_REFCOUNT = max(0, _F_SDPA_WRAP_REFCOUNT - 1)
                if _F_SDPA_WRAP_REFCOUNT == 0 and _ORIG_F_SDPA is not None:
                    F.scaled_dot_product_attention = _ORIG_F_SDPA  # type: ignore[assignment]
                    _ORIG_F_SDPA = None
                self._used_custom_sdpa = False
            self._hf_module_scales.clear()
            self._orig_impl_by_cfg.clear()
        # Clear any leftover thread-local entries belonging to this context (e.g. if exception raised inside forward)
        st = getattr(_CUSTOM_SDPA_LOCAL, "stack", None)
        if st:
            _CUSTOM_SDPA_LOCAL.stack = [item for item in st if item[0] is not self]


@torch.no_grad()
def measure_empirical_logit_rms(
    model_or_slice: nn.Module,
    *,
    hidden_dim: int | None = None,
    batch_size: int = 8,
    seq_len: int = 64,
    device: torch.device | str = "cpu",
    seed: int = 17009,
) -> dict[str, Any]:
    """Measure empirical pre-softmax attention logit RMS & entropy on a unit-RMS Gaussian probe."""
    dev = torch.device(device)
    target = getattr(model_or_slice, "backbone", model_or_slice)
    d = hidden_dim or int(
        getattr(target, "hidden_dim", None)
        or getattr(target, "hidden_size", None)
        or getattr(getattr(target, "cfg", None), "hidden_size", 0)
        or getattr(getattr(target, "config", None), "hidden_size", 0)
    )
    if d <= 0:
        raise ValueError(f"Cannot infer hidden_dim for {type(target).__name__}")

    dev = next((p.device for p in target.parameters()), torch.device(device))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn((batch_size, seq_len, d), generator=gen, dtype=torch.float32)
    x = x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)

    with BetaScalingContext(target, beta=1.0, record_stats=True) as ctx:
        is_slice = isinstance(target, (FrozenHFSlice, FeynmanV2Operator, FrozenMusicgenAttnSlice)) or (
            type(target).__name__ == "FrozenCompilerSlice"
        )
        emb_mod = (
            getattr(target, "embed_tokens", None)
            or getattr(target, "embed_in", None)
            or (target.get_input_embeddings() if hasattr(target, "get_input_embeddings") and callable(target.get_input_embeddings) else None)
        )
        if not is_slice and emb_mod is not None and hasattr(emb_mod, "num_embeddings"):
            # Generate token IDs on CPU with CPU generator, then transfer to dev (safe on CUDA!)
            vocab_sz = int(emb_mod.num_embeddings)
            ids = torch.randint(0, vocab_sz, (batch_size, seq_len), generator=gen).to(device=dev)
            target(ids)
        else:
            target(x.to(device=dev))
        stats = ctx.get_stats_summary()
    return stats


# ---------------------------------------------------------------------------
# 17A.2B — Head Probing with Entropy & Layer+Entropy-Matched C2 Knockout
# ---------------------------------------------------------------------------

def _hf_capture_eager_fp32_forward(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Registered HF ``ALL_ATTENTION_FUNCTIONS`` eager ``fp32`` attention capture interface."""
    orig_dtype = query.dtype
    with torch.amp.autocast(device_type=query.device.type, enabled=False):
        q_f = query.float()
        k_f = key.float()
        v_f = value.float()
        if k_f.shape[1] != q_f.shape[1]:
            n_rep = q_f.shape[1] // k_f.shape[1]
            k_f = k_f.repeat_interleave(n_rep, dim=1)
            v_f = v_f.repeat_interleave(n_rep, dim=1)

        scale_factor = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(q_f.shape[-1])))
        q_len, kv_len = int(q_f.shape[2]), int(k_f.shape[2])
        eff_is_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        mask_f = _to_fp32_sdpa_mask(attention_mask, kv_len, q_f.device)
        apply_causal = bool(q_len > 1 and mask_f is None and eff_is_causal)

        scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale_factor
        if mask_f is not None:
            if mask_f.dtype == torch.bool:
                scores = scores.masked_fill(~mask_f, float("-inf"))
            else:
                scores = scores + mask_f
        elif apply_causal:
            causal_block = torch.triu(torch.ones((q_len, kv_len), device=q_f.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_block.view(1, 1, q_len, kv_len), float("-inf"))

        attn_w = torch.softmax(scores, dim=-1)  # [B, H, Tq, Tk] fp32
        if _ACTIVE_CAPTURE_STACK:
            cap_ctx = _ACTIVE_CAPTURE_STACK[-1]
            if id(module) in cap_ctx.module_to_idx:
                cap_ctx.captured[cap_ctx.module_to_idx[id(module)]] = attn_w.detach().cpu()

        attn_out = torch.matmul(attn_w, v_f)
        attn_out = attn_out.transpose(1, 2).contiguous().to(dtype=orig_dtype)
        return attn_out, None


class _EagerAttnCaptureContext:
    """Capture exact post-softmax ``fp32`` causal attention matrices ``[B, H, T, T]`` on ANY HF slice/model."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.module_to_idx: dict[int, int] = {}
        self.captured: dict[int, Tensor] = {}
        self._saved_cfgs: list[tuple[Any, Any]] = []

    def __enter__(self) -> "_EagerAttnCaptureContext":
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if _CAPTURE_ATTN_IMPL_KEY not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.register(_CAPTURE_ATTN_IMPL_KEY, _hf_capture_eager_fp32_forward)

        target = getattr(self.model, "backbone", self.model)
        layers = target.layers if hasattr(target, "layers") else _get_decoder_layers(target)
        seen_cfgs: set[int] = set()
        for idx, lyr in enumerate(layers):
            attn = _get_layer_attention(lyr)
            if attn is not None and hasattr(attn, "config"):
                self.module_to_idx[id(attn)] = idx
                cfg = attn.config
                if id(cfg) not in seen_cfgs:
                    seen_cfgs.add(id(cfg))
                    orig = _record_true_orig_attn_impl(cfg)
                    self._saved_cfgs.append((cfg, orig))
        with _CTX_LOCK:
            _ACTIVE_CAPTURE_STACK.append(self)
            for cfg, _ in self._saved_cfgs:
                cfg._attn_implementation = _CAPTURE_ATTN_IMPL_KEY
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with _CTX_LOCK:
            for cfg, orig in self._saved_cfgs:
                cfg._attn_implementation = orig
            self._saved_cfgs.clear()
            if self in _ACTIVE_CAPTURE_STACK:
                _ACTIVE_CAPTURE_STACK.remove(self)


@torch.no_grad()
def _capture_slice_attentions(model_or_slice: nn.Module, h_in: Tensor) -> list[Tensor]:
    """Capture ``[B, H, T, T]`` fp32 post-softmax attention matrices for every layer of a slice."""
    target = getattr(model_or_slice, "backbone", model_or_slice)
    B, T, H = h_in.shape
    device = h_in.device

    # Custom blocks (FeynmanV2Operator / FrozenCompilerSlice / TinyCompilerLM layers)
    if isinstance(target, FeynmanV2Operator) or (
        hasattr(target, "layers")
        and len(target.layers) > 0
        and hasattr(target.layers[0], "q_proj")
        and hasattr(target.layers[0], "norm1")
    ):
        h = h_in.to(dtype=getattr(target, "compute_dtype", h_in.dtype))
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        head_dim = int(getattr(target, "head_dim", target.layers[0].head_dim))
        thetas = getattr(target, "layer_rope_thetas", None)
        default_theta = float(getattr(target, "rope_theta", getattr(getattr(target, "cfg", None), "rope_theta", 10000.0)))
        rope_cache: dict[float, tuple[Tensor, Tensor]] = {}
        attns: list[Tensor] = []
        for idx, lyr in enumerate(target.layers):
            th = float(thetas[idx]) if thetas is not None else default_theta
            if th not in rope_cache:
                rope_cache[th] = _build_rope_from_positions(pos, head_dim, th)
            cos, sin = rope_cache[th]
            h, aw = lyr(h, cos, sin, attn_mask=None, is_causal=True, return_attn_weights=True)
            attns.append(aw.detach().float().cpu())
        return attns

    # HF slice / MusicGen slice via _EagerAttnCaptureContext
    with _EagerAttnCaptureContext(target) as cap:
        target(h_in)
    return [cap.captured[i] for i in sorted(cap.captured.keys())]


def _scores_from_attn_list(
    attns: list[Tensor],
    layer_indices: list[int],
    repeat_len: int,
    num_hidden_layers: int | None = None,
) -> dict[str, Any]:
    heads: list[dict[str, Any]] = []
    for loc_i, aw in enumerate(attns):
        # aw: [B, H, T, T] fp32
        B, n_h, T, _ = aw.shape
        g_layer = int(layer_indices[loc_i]) if loc_i < len(layer_indices) else loc_i
        # Previous-token score: A(t, t-1) for t >= 1
        prev_diag = torch.diagonal(aw, offset=-1, dim1=-2, dim2=-1)  # [B, H, T-1]
        prev_scores = prev_diag.mean(dim=(0, 2))
        # Induction score: A(t, t - repeat_len + 1) for t in [repeat_len, T - 1]
        ind_offset = -(repeat_len - 1)
        if T > repeat_len:
            t_idx = torch.arange(repeat_len, T)
            k_idx = t_idx - repeat_len + 1
            ind_scores = aw[:, :, t_idx, k_idx].mean(dim=(0, 2))
        else:
            ind_scores = torch.zeros(n_h, dtype=torch.float32)
        # Shannon entropy H(A_t) over t >= 1
        ent = -(aw * torch.log(aw.clamp_min(1e-12))).sum(dim=-1)  # [B, H, T]
        ent_scores = ent[:, :, 1:].mean(dim=(0, 2)) if T > 1 else ent.mean(dim=(0, 2))

        for hi in range(n_h):
            heads.append(
                {
                    "layer": g_layer,
                    "local_layer": int(loc_i),
                    "head": int(hi),
                    "prev_token": float(prev_scores[hi].item()),
                    "induction": float(ind_scores[hi].item()),
                    "entropy": float(ent_scores[hi].item()),
                }
            )
    return {
        "layer_indices": [int(x) for x in layer_indices],
        "num_hidden_layers": int(num_hidden_layers if num_hidden_layers is not None else (max(layer_indices) + 1)),
        "repeat_len": int(repeat_len),
        "heads": heads,
    }


@torch.no_grad()
def probe_heads_with_entropy(
    model: nn.Module,
    device: torch.device | str = "cpu",
    *,
    seed: int = 17201,
    batch_size: int = 16,
    repeat_len: int = 24,
    layer_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Probe per-head ``(prev_token, induction, entropy)`` on repeated ``[A, A]`` probes.

    Compatible with ``mechanistic.select_circuit_slice``,
    ``mechanistic._sample_layer_entropy_matched``, and ``whitebox.find_topological_split``.
    """
    dev = torch.device(device)
    target = getattr(model, "backbone", model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    T = 2 * int(repeat_len)

    # Full TinyCompilerLM with token embeddings
    if hasattr(target, "embed_tokens") and hasattr(target, "cfg") and hasattr(target, "layers"):
        vocab_sz = int(target.cfg.vocab_size)
        hi_tok = max(2, vocab_sz - 1)
        half_ids = torch.randint(1, hi_tok, (batch_size, repeat_len), generator=gen)
        ids = torch.cat([half_ids, half_ids], dim=1).to(dev)
        h = target.embed_tokens(ids)
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(batch_size, -1)
        cos, sin = _build_rope_from_positions(pos, target.cfg.head_dim, target.cfg.rope_theta)
        attns: list[Tensor] = []
        for lyr in target.layers:
            h, aw = lyr(h, cos, sin, attn_mask=None, is_causal=True, return_attn_weights=True)
            attns.append(aw.detach().float().cpu())
        idxs = list(range(len(target.layers))) if layer_indices is None else list(layer_indices)
        return _scores_from_attn_list(attns, idxs, repeat_len=repeat_len, num_hidden_layers=len(target.layers))

    # Full HF model with input embeddings (e.g. GPTNeoX / Qwen / Llama)
    if hasattr(target, "get_input_embeddings") and callable(target.get_input_embeddings) and not isinstance(
        target, (FrozenHFSlice, FeynmanV2Operator)
    ):
        emb = target.get_input_embeddings()
        vocab_sz = int(emb.num_embeddings)
        half_ids = torch.randint(1, max(2, vocab_sz - 1), (batch_size, repeat_len), generator=gen)
        ids = torch.cat([half_ids, half_ids], dim=1).to(dev)
        layers = _get_decoder_layers(target)
        idxs = list(range(len(layers))) if layer_indices is None else list(layer_indices)
        with _EagerAttnCaptureContext(target) as cap:
            target(input_ids=ids, use_cache=False)
        attns = [cap.captured[i] for i in sorted(cap.captured.keys())]
        return _scores_from_attn_list(attns, idxs, repeat_len=repeat_len, num_hidden_layers=len(layers))

    # Frozen slice (FrozenHFSlice, FrozenCompilerSlice, FeynmanV2Operator, FrozenMusicgenAttnSlice)
    d = int(getattr(target, "hidden_dim", getattr(target, "hidden_size", 0)))
    if d <= 0:
        raise ValueError(f"Cannot infer hidden_dim for {type(target).__name__}")
    half_x = torch.randn((batch_size, repeat_len, d), generator=gen, dtype=torch.float32)
    half_x = half_x / torch.sqrt((half_x ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
    x = torch.cat([half_x, half_x], dim=1).to(dev)
    attns = _capture_slice_attentions(target, x)
    idxs = (
        list(getattr(target, "layer_indices", range(len(attns))))
        if layer_indices is None
        else list(layer_indices)
    )
    return _scores_from_attn_list(attns, idxs, repeat_len=repeat_len, num_hidden_layers=max(idxs) + 1)


class HeadKnockoutContext:
    """Zeroes ONLY specified ``(local_layer_idx, head_idx)`` outputs immediately before
    ``o_proj`` / ``dense`` / ``out_proj``. Zero weight mutation!
    """

    def __init__(self, model: nn.Module, heads: Sequence[tuple[int, int]]):
        self.model = model
        self.heads = [(int(li), int(hi)) for li, hi in heads]
        self._handles: list[Any] = []

    def __enter__(self) -> "HeadKnockoutContext":
        layers, n_heads_list = _resolve_layers_and_nheads(self.model)
        by_layer: dict[int, set[int]] = {}
        for li, hi in self.heads:
            if not (0 <= li < len(layers)):
                raise ValueError(f"Knockout layer {li} out of range [0, {len(layers)})")
            if not (0 <= hi < n_heads_list[li]):
                raise ValueError(f"Knockout head ({li}, {hi}) out of range [0, {n_heads_list[li]})")
            by_layer.setdefault(li, set()).add(hi)

        for li, hset in by_layer.items():
            lyr = layers[li]
            n_h = n_heads_list[li]
            if hasattr(lyr, "o_proj"):
                proj = lyr.o_proj
            elif hasattr(lyr, "attention") and hasattr(lyr.attention, "dense"):
                proj = lyr.attention.dense
            elif hasattr(lyr, "attn") and hasattr(lyr.attn, "c_proj"):
                proj = lyr.attn.c_proj
            elif hasattr(lyr, "self_attn"):
                attn = lyr.self_attn
                proj = attn.o_proj if hasattr(attn, "o_proj") else attn.out_proj
            else:
                raise ValueError(f"Cannot locate output projection on {type(lyr).__name__}")

            mask = torch.ones(n_h, dtype=torch.float32)
            for hi in hset:
                mask[hi] = 0.0

            def _make_pre_hook(m_vec: Tensor, nh: int):
                def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                    x = args[0]
                    B, T, D_in = x.shape
                    hd = D_in // nh
                    m = m_vec.to(device=x.device, dtype=x.dtype).view(1, 1, nh, 1)
                    x_masked = (x.view(B, T, nh, hd) * m).reshape(B, T, D_in)
                    return (x_masked, *args[1:])

                return _pre

            self._handles.append(proj.register_forward_pre_hook(_make_pre_hook(mask, n_h)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def _eval_transfer_mse_on_batches(
    transfer_model: nn.Module,
    batches: list[TaskBatch],
    task: Any,
    device: torch.device,
) -> float:
    was_train = transfer_model.training
    transfer_model.eval()
    err_sum = 0.0
    cnt_sum = 0
    try:
        for batch in batches:
            b_dev = TaskBatch(
                inputs=batch.inputs.to(device),
                targets=batch.targets.to(device),
                mask=batch.mask.to(device),
                length=batch.length,
            )
            loss, metrics = transfer_model(b_dev)
            val = float(
                metrics.get(
                    "mse_second_half",
                    metrics.get("slot_err_second_half", metrics.get("bit_err", float(loss.item()))),
                )
            )
            bsz = int(batch.inputs.shape[0])
            err_sum += val * bsz
            cnt_sum += bsz
    finally:
        if was_train:
            transfer_model.train()
    return float(err_sum / max(cnt_sum, 1))


@torch.no_grad()
def run_c2_entropy_matched_knockout(
    transfer_model: nn.Module,
    head_probe: dict[str, Any],
    task: Any,
    *,
    k_values: Sequence[int] = (1, 2, 4, 8),
    n_random_draws: int = 10,
    eval_length: int = 64,
    eval_batches: int = 16,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    seed: int = 17205,
) -> dict[str, Any]:
    """Top-k induction-head knockout vs ``n_random_draws`` layer+entropy-matched random draws."""
    dev = torch.device(device)
    backbone = getattr(transfer_model, "backbone", transfer_model)
    slice_layer_indices = list(getattr(backbone, "layer_indices", range(len(backbone.layers))))
    global_to_local = {int(g): i for i, g in enumerate(slice_layer_indices)}

    slice_heads = [
        h for h in head_probe["heads"] if int(h["layer"]) in global_to_local
    ]
    if not slice_heads:
        raise ValueError("head_probe contains zero heads matching transfer_model slice layers")

    ranked = sorted(slice_heads, key=lambda h: (-float(h["induction"]), int(h["layer"]), int(h["head"])))
    task_id = getattr(task, "name", type(task).__name__)
    batches = [
        task.sample(
            batch_size=batch_size,
            length=eval_length,
            seed=derive_seed(f"exp17a_knockout::{task_id}::{eval_length}::{seed}::{bi}"),
        )
        for bi in range(max(1, eval_batches))
    ]
    base_mse = _eval_transfer_mse_on_batches(transfer_model, batches, task, dev)

    rng = random.Random(int(seed))
    results_by_k: dict[str, Any] = {}
    for k in k_values:
        k_eff = min(int(k), len(ranked) // 2)
        if k_eff < 1:
            continue
        top_k = ranked[:k_eff]
        excluded = {(int(h["layer"]), int(h["head"])) for h in top_k}
        top_k_local = [(global_to_local[int(h["layer"])], int(h["head"])) for h in top_k]

        with HeadKnockoutContext(transfer_model, top_k_local):
            topk_mse = _eval_transfer_mse_on_batches(transfer_model, batches, task, dev)

        rand_mses: list[float] = []
        ent_diffs: list[float] = []
        layer_matches: list[float] = []
        for _ in range(int(n_random_draws)):
            draw = _sample_layer_entropy_matched(top_k, slice_heads, excluded, rng)
            draw_local = [(global_to_local[int(h["layer"])], int(h["head"])) for h in draw]
            with HeadKnockoutContext(transfer_model, draw_local):
                rand_mses.append(_eval_transfer_mse_on_batches(transfer_model, batches, task, dev))
            # Exact entropy & layer matching diagnostics
            ent_top = sorted(float(h["entropy"]) for h in top_k)
            ent_drw = sorted(float(h["entropy"]) for h in draw)
            ent_diffs.append(float(np.mean([abs(a - b) for a, b in zip(ent_top, ent_drw)])))
            top_layers = sorted(int(h["layer"]) for h in top_k)
            drw_layers = sorted(int(h["layer"]) for h in draw)
            layer_matches.append(float(sum(1 for a, b in zip(top_layers, drw_layers) if a == b) / k_eff))

        rm = np.asarray(rand_mses, dtype=np.float64)
        rand_mean = float(np.mean(rm))
        rand_std = float(np.std(rm, ddof=1)) if rm.size > 1 else 0.0
        delta_topk = float(topk_mse - base_mse)
        delta_rand = float(rand_mean - base_mse)
        selectivity = float(delta_topk / (abs(delta_rand) + 1e-6))
        z_score = float((topk_mse - rand_mean) / max(rand_std, 1e-6))
        p_val = float((1 + int(np.sum(rm >= topk_mse))) / (rm.size + 1))

        results_by_k[str(k)] = {
            "k": int(k_eff),
            "top_k_heads": [[int(h["layer"]), int(h["head"])] for h in top_k],
            "base_mse": base_mse,
            "topk_mse": topk_mse,
            "rand_mses": [float(x) for x in rand_mses],
            "rand_mean": rand_mean,
            "rand_std": rand_std,
            "delta_topk": delta_topk,
            "delta_rand": delta_rand,
            "selectivity_ratio": selectivity,
            "z_score": z_score,
            "p_value": p_val,
            "mean_abs_entropy_diff": float(np.mean(ent_diffs)),
            "layer_match_rate": float(np.mean(layer_matches)),
        }

    return {
        "task": task_id,
        "eval_length": int(eval_length),
        "n_random_draws": int(n_random_draws),
        "base_mse": base_mse,
        "by_k": results_by_k,
    }


# ---------------------------------------------------------------------------
# 17A.3 — ShuffledHaarLorenz63Task, Analytical Baselines, & Nilpotent Floor
# ---------------------------------------------------------------------------

class ShuffledHaarLorenz63Task(HaarLorenz63Task):
    """Order-destroyed global Lorenz-63 vector field identification (``Shuffled-P2``).

    Permutes ``(xs, ys, y_clean)`` jointly via a fresh per-episode permutation
    ``pi_b ~ Uniform(S_L)`` STRICTLY BEFORE ``_pack_paired_sequence`` AND
    STRICTLY BEFORE ``L=16`` pool slicing (preventing single-lobe contiguous-window
    shift!).
    """

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        ordered_batch, latents = super().sample_with_latents(batch_size=batch_size, length=length, seed=seed)
        xs, ys = _unpack_paired_sequence(ordered_batch, self.d, self.m)  # [B, L, 3] fp64
        y_clean = latents["y_clean"]  # [B, L, 3] fp32

        perm_gen = torch.Generator(device="cpu").manual_seed(
            derive_seed(f"exp17a_shuffled_lorenz_perm::{seed}::{batch_size}::{length}")
        )
        perms = torch.empty((batch_size, length), dtype=torch.long)
        xs_shuf = torch.empty_like(xs)
        ys_shuf = torch.empty_like(ys)
        yc_shuf = torch.empty_like(y_clean)
        ident = torch.arange(length, dtype=torch.long)
        for b in range(batch_size):
            p = torch.randperm(length, generator=perm_gen)
            if length >= 2 and p.equal(ident):
                p = torch.roll(ident, shifts=1)
            perms[b] = p
            xs_shuf[b] = xs[b, p]
            ys_shuf[b] = ys[b, p]
            yc_shuf[b] = y_clean[b, p]

        batch_shuf = _pack_paired_sequence(xs_shuf, ys_shuf)
        latents_shuf = dict(latents)
        latents_shuf["y_clean"] = yc_shuf
        latents_shuf["perm"] = perms
        return batch_shuf, latents_shuf

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if self.pool_size > 0 and length <= self.pool_length:
            s_pool, d_pool = self._ensure_pool()
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
            # CRITICAL: Permute across the FULL pool_length trajectory BEFORE slicing [:length]!
            s_sel = torch.empty((batch_size, length, 3), dtype=torch.float64)
            d_sel = torch.empty((batch_size, length, 3), dtype=torch.float64)
            for b in range(batch_size):
                p_full = torch.randperm(self.pool_length, generator=gen)[:length]
                s_sel[b] = s_pool[int(idx[b]), p_full]
                d_sel[b] = d_pool[int(idx[b]), p_full]
            q_mat = _sample_haar_orthogonal_f64(batch_size, 3, gen)
            q_t = q_mat.transpose(-1, -2)
            xs = torch.bmm(s_sel, q_t)
            y_clean = torch.bmm(d_sel, q_t)
            eps = torch.randn(batch_size, length, 3, generator=gen, dtype=torch.float64) * self.noise_std
            ys = y_clean + eps
            return _pack_paired_sequence(xs, ys)
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


def _build_frenet_o3_design(X: Tensor, Y: Tensor, nonlinear: bool) -> tuple[Tensor, Tensor]:
    """Build O(3)-equivariant lag-1 moving-frame basis ``Phi [B, L-1, 3, F]`` & targets ``Y[:, 1:]``."""
    B, L, _ = X.shape
    xt = X[:, 1:, :]    # [B, L-1, 3]
    xm1 = X[:, :-1, :]  # [B, L-1, 3]
    ym1 = Y[:, :-1, :]  # [B, L-1, 3]
    vecs = (xt, xm1, ym1)
    if nonlinear:
        ones = torch.ones((B, L - 1, 1), dtype=torch.float64)
        scals = (
            ones,
            (xt * xt).sum(dim=-1, keepdim=True),
            (xm1 * xm1).sum(dim=-1, keepdim=True),
            (ym1 * ym1).sum(dim=-1, keepdim=True),
            (xt * xm1).sum(dim=-1, keepdim=True),
            (xt * ym1).sum(dim=-1, keepdim=True),
            (xm1 * ym1).sum(dim=-1, keepdim=True),
        )
        cols = [v * s for v in vecs for s in scals]  # 21 O(3)-equivariant basis vectors
    else:
        cols = list(vecs)
    Phi = torch.stack(cols, dim=-1)  # [B, L-1, 3, F]
    return Phi, Y[:, 1:, :]


def _eval_frenet_baseline_f64(
    X_cal: Tensor,
    Y_cal: Tensor,
    X_te: Tensor,
    Y_te: Tensor,
    *,
    nonlinear: bool,
    lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> float:
    Phi_cal, Y_c = _build_frenet_o3_design(X_cal, Y_cal, nonlinear=nonlinear)
    Phi_te, Y_t = _build_frenet_o3_design(X_te, Y_te, nonlinear=nonlinear)
    Fdim = Phi_cal.shape[-1]
    n_cal = Phi_cal.shape[0]
    split = max(1, int(0.8 * n_cal))
    Xtr = Phi_cal[:split].reshape(-1, Fdim)
    ytr = Y_c[:split].reshape(-1)
    Xva = Phi_cal[split:].reshape(-1, Fdim) if split < n_cal else Xtr
    yva = Y_c[split:].reshape(-1) if split < n_cal else ytr

    G = Xtr.T @ Xtr
    rhs = Xtr.T @ ytr
    I = torch.eye(Fdim, dtype=torch.float64)

    best_lam = lambdas[0]
    best_val = float("inf")
    for lam in lambdas:
        w = torch.linalg.solve(G + float(lam) * I, rhs)
        val_mse = float(((Xva @ w - yva) ** 2).mean().item())
        if val_mse < best_val:
            best_val = val_mse
            best_lam = lam

    # Refit on full calibration split & eval strictly on second half t >= L//2
    Xall = Phi_cal.reshape(-1, Fdim)
    yall = Y_c.reshape(-1)
    w_star = torch.linalg.solve(Xall.T @ Xall + float(best_lam) * I, Xall.T @ yall)
    L = X_te.shape[1]
    half_idx = max(0, (L // 2) - 1)
    Xeval = Phi_te[:, half_idx:, :, :].reshape(-1, Fdim)
    yeval = Y_t[:, half_idx:, :].reshape(-1)
    return float(((Xeval @ w_star - yeval) ** 2).mean().item())


def _eval_rbf_and_1nn_f64(
    X_cal: Tensor,
    Y_cal: Tensor,
    X_te: Tensor,
    Y_te: Tensor,
    gammas: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
) -> tuple[float, float, float]:
    """Causal Nadaraya-Watson RBF (CV gamma*) & Global 1-NN in ``fp64`` on second half."""
    def _rbf_mse(X: Tensor, Y: Tensor, gamma: float) -> float:
        B, L, _ = X.shape
        diff = X.unsqueeze(2) - X.unsqueeze(1)  # [B, L, L, 3]
        d2 = (diff * diff).sum(dim=-1)          # [B, L, L]
        tril = torch.tril(torch.ones((L, L), dtype=torch.bool), diagonal=-1).unsqueeze(0)
        logits = (-float(gamma) * d2).masked_fill(~tril, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        w = torch.where(tril, w, torch.zeros_like(w))
        yhat = torch.bmm(w, Y)
        half = L // 2
        return float(((yhat[:, half:, :] - Y[:, half:, :]) ** 2).mean().item())

    best_g = gammas[0]
    best_cal = float("inf")
    for g in gammas:
        m = _rbf_mse(X_cal, Y_cal, g)
        if m < best_cal:
            best_cal = m
            best_g = g
    rbf_te = _rbf_mse(X_te, Y_te, best_g)

    # Exact Global 1-NN
    B, L, _ = X_te.shape
    diff = X_te.unsqueeze(2) - X_te.unsqueeze(1)
    d2 = (diff * diff).sum(dim=-1)
    tril = torch.tril(torch.ones((L, L), dtype=torch.bool), diagonal=-1).unsqueeze(0)
    d2_masked = d2.masked_fill(~tril, float("inf"))
    nn_idx = d2_masked[:, 1:, :].argmin(dim=-1)  # [B, L-1]
    gather_idx = nn_idx.unsqueeze(-1).expand(-1, -1, Y_te.shape[-1])
    yhat_1nn = torch.gather(Y_te, 1, gather_idx)
    half_idx = max(0, (L // 2) - 1)
    nn_te = float(((yhat_1nn[:, half_idx:, :] - Y_te[:, 1 + half_idx:, :]) ** 2).mean().item())
    return rbf_te, float(best_g), nn_te


def eval_p2_analytical_baselines(
    seed: int = 17301,
    n_eval: int = 256,
    eval_lengths: Sequence[int] = (16, 32, 64),
) -> dict[str, Any]:
    """Compute exact ``fp64`` analytical baselines on Ordered-P2 vs Shuffled-P2."""
    ord_task = HaarLorenz63Task()
    shuf_task = ShuffledHaarLorenz63Task()

    out: dict[str, Any] = {
        "Local-Frenet-Lag1-Linear": {"ordered": {}, "shuffled": {}},
        "Local-Frenet-Lag1-Nonlinear": {"ordered": {}, "shuffled": {}},
        "RBF-Global": {"ordered": {}, "shuffled": {}, "gamma_star": {}},
        "Global-1NN": {"ordered": {}, "shuffled": {}},
    }
    for L in eval_lengths:
        L_int = int(L)
        b_ord_cal = ord_task.sample(n_eval, L_int, seed=derive_seed(f"p2_base_cal::{seed}::{L_int}"))
        b_ord_te = ord_task.sample(n_eval, L_int, seed=derive_seed(f"p2_base_te::{seed}::{L_int}"))
        b_shf_cal = shuf_task.sample(n_eval, L_int, seed=derive_seed(f"p2_base_cal::{seed}::{L_int}"))
        b_shf_te = shuf_task.sample(n_eval, L_int, seed=derive_seed(f"p2_base_te::{seed}::{L_int}"))

        Xo_c, Yo_c = _unpack_paired_sequence(b_ord_cal, 3, 3)
        Xo_t, Yo_t = _unpack_paired_sequence(b_ord_te, 3, 3)
        Xs_c, Ys_c = _unpack_paired_sequence(b_shf_cal, 3, 3)
        Xs_t, Ys_t = _unpack_paired_sequence(b_shf_te, 3, 3)

        k_str = str(L_int)
        out["Local-Frenet-Lag1-Linear"]["ordered"][k_str] = _eval_frenet_baseline_f64(Xo_c, Yo_c, Xo_t, Yo_t, nonlinear=False)
        out["Local-Frenet-Lag1-Linear"]["shuffled"][k_str] = _eval_frenet_baseline_f64(Xs_c, Ys_c, Xs_t, Ys_t, nonlinear=False)
        out["Local-Frenet-Lag1-Nonlinear"]["ordered"][k_str] = _eval_frenet_baseline_f64(Xo_c, Yo_c, Xo_t, Yo_t, nonlinear=True)
        out["Local-Frenet-Lag1-Nonlinear"]["shuffled"][k_str] = _eval_frenet_baseline_f64(Xs_c, Ys_c, Xs_t, Ys_t, nonlinear=True)

        rbf_o, g_o, nn_o = _eval_rbf_and_1nn_f64(Xo_c, Yo_c, Xo_t, Yo_t)
        rbf_s, g_s, nn_s = _eval_rbf_and_1nn_f64(Xs_c, Ys_c, Xs_t, Ys_t)
        out["RBF-Global"]["ordered"][k_str] = rbf_o
        out["RBF-Global"]["shuffled"][k_str] = rbf_s
        out["RBF-Global"]["gamma_star"][k_str] = {"ordered": g_o, "shuffled": g_s}
        out["Global-1NN"]["ordered"][k_str] = nn_o
        out["Global-1NN"]["shuffled"][k_str] = nn_s
    return out


def _bootstrap_ci95(values: np.ndarray, seed: int = 17399, n_boot: int = 400) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    n = values.size
    if n < 2:
        v = float(values[0]) if n == 1 else 0.0
        return v, v
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def verify_nilpotent_causal_floor(
    d: int = 8,
    sigma: float = 0.1,
    L: int = 64,
    n_trials: int = 2000,
    K_values: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16),
    seed: int = 17300,
) -> dict[str, Any]:
    """Exact ``fp64`` numerical proof of the Nilpotent Causal Prequential Volterra Floor."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    B = int(n_trials)
    half = int(L) // 2

    X = torch.randn((B, L, d), generator=gen, dtype=torch.float64)
    w = torch.randn((B, d, 1), generator=gen, dtype=torch.float64) / math.sqrt(float(d))
    eps = torch.randn((B, L, 1), generator=gen, dtype=torch.float64) * float(sigma)
    y_clean = X @ w
    y = y_clean + eps

    # 1. Exact causal Bayes posterior MMSE per step t in [half, L-1]
    I_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)
    lam_bayes = float(d) * float(sigma) ** 2
    bayes_ep_sq = torch.zeros(B, dtype=torch.float64)
    for t in range(half, L):
        Xt = X[:, :t, :]
        yt = y[:, :t, :]
        w_hat = torch.linalg.solve(Xt.transpose(1, 2) @ Xt + lam_bayes * I_d, Xt.transpose(1, 2) @ yt)
        yhat_t = X[:, t : t + 1, :] @ w_hat
        bayes_ep_sq += ((yhat_t - y[:, t : t + 1, :]) ** 2).squeeze(-1).squeeze(-1)
    bayes_ep = (bayes_ep_sq / float(L - half)).numpy()
    bayes_mmse = float(bayes_ep.mean())
    bayes_ci = _bootstrap_ci95(bayes_ep, seed=seed + 1)

    # 2. Build strictly lower-triangular nilpotent K_causal & symmetric batch Gram K_sym
    G = X @ X.transpose(1, 2)  # [B, L, L]
    tril = torch.tril(torch.ones((L, L), dtype=torch.float64), diagonal=-1)
    inv_t = torch.zeros(L, dtype=torch.float64)
    inv_t[1:] = 1.0 / torch.arange(1, L, dtype=torch.float64)
    K_causal = G * tril.unsqueeze(0) * inv_t.view(1, L, 1)
    K_sym = G / float(L)

    # Exact nilpotency check: K_causal is strictly lower triangular => K_causal^L == 0 identically
    upper_max = float(torch.triu(K_causal, diagonal=0).abs().max().item())
    nilpotent_norm = float(torch.linalg.matrix_power(K_causal[0], L).norm().item())
    if upper_max != 0.0 or nilpotent_norm != 0.0:
        raise RuntimeError(f"K_causal nilpotency violation: upper_max={upper_max}, ||K^L||={nilpotent_norm}")

    I_L = torch.eye(L, dtype=torch.float64).unsqueeze(0)
    # Use first 20% of trials strictly for hyperparameter tuning (eta*, gamma*, poly coeffs)
    n_cal = max(16, B // 5)
    K_c_cal, y_cal, yc_cal = K_causal[:n_cal], y[:n_cal], y_clean[:n_cal]
    K_c_te, y_te, yc_te = K_causal[n_cal:], y[n_cal:], y_clean[n_cal:]
    K_s_cal, K_s_te = K_sym[:n_cal], K_sym[n_cal:]

    # 3. Symmetric (non-causal) batch GD evaluated on clean target + irreducible observation noise sigma^2
    sym_gd_curve: dict[str, dict[str, Any]] = {}
    eta_sym_grid = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
    for K in K_values:
        best_eta = eta_sym_grid[0]
        best_cal_m = float("inf")
        for eta in eta_sym_grid:
            M = I_L - torch.linalg.matrix_power(I_L - eta * K_s_cal, int(K))
            yhat = M @ y_cal
            m = float(((yhat[:, half:, :] - yc_cal[:, half:, :]) ** 2).mean().item() + sigma ** 2)
            if m < best_cal_m:
                best_cal_m = m
                best_eta = eta
        M_te = I_L - torch.linalg.matrix_power(I_L - best_eta * K_s_te, int(K))
        yhat_te = M_te @ y_te
        ep_mse = (((yhat_te[:, half:, :] - yc_te[:, half:, :]) ** 2).mean(dim=(1, 2)) + sigma ** 2).numpy()
        ci = _bootstrap_ci95(ep_mse, seed=seed + 10 + int(K))
        sym_gd_curve[str(int(K))] = {
            "mse": float(ep_mse.mean()),
            "ci95": [ci[0], ci[1]],
            "eta_star": float(best_eta),
        }

    # 4. Nilpotent causal prequential GD: (I - (I - eta*(K) K_causal)^K) y
    causal_gd_curve: dict[str, dict[str, Any]] = {}
    gamma_grid = (0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.65, 1.75, 1.9, 2.1)
    for K in K_values:
        best_eta = 1.0 / float(K)
        best_cal_m = float("inf")
        for g_cand in gamma_grid:
            eta = float(g_cand) / float(K)
            M = I_L - torch.linalg.matrix_power(I_L - eta * K_c_cal, int(K))
            yhat = M @ y_cal
            m = float(((yhat[:, half:, :] - y_cal[:, half:, :]) ** 2).mean().item())
            if m < best_cal_m:
                best_cal_m = m
                best_eta = eta
        M_te = I_L - torch.linalg.matrix_power(I_L - best_eta * K_c_te, int(K))
        yhat_te = M_te @ y_te
        ep_y = ((yhat_te[:, half:, :] - y_te[:, half:, :]) ** 2).mean(dim=(1, 2)).numpy()
        ep_yc = ((yhat_te[:, half:, :] - yc_te[:, half:, :]) ** 2).mean(dim=(1, 2)).numpy()
        ci = _bootstrap_ci95(ep_y, seed=seed + 100 + int(K))
        causal_gd_curve[str(int(K))] = {
            "mse": float(ep_y.mean()),
            "mse_clean": float(ep_yc.mean()),
            "ci95": [ci[0], ci[1]],
            "eta_star": float(best_eta),
        }

    # 5. Continuous-depth causal exponential flow: (I - exp(-gamma K_causal)) y
    best_gamma = 1.65
    best_exp_cal = float("inf")
    for g_cand in (1.0, 1.2, 1.4, 1.5, 1.6, 1.65, 1.7, 1.8, 2.0):
        M_exp = I_L - torch.matrix_exp(-float(g_cand) * K_c_cal)
        yhat = M_exp @ y_cal
        m = float(((yhat[:, half:, :] - y_cal[:, half:, :]) ** 2).mean().item())
        if m < best_exp_cal:
            best_exp_cal = m
            best_gamma = float(g_cand)
    M_exp_te = I_L - torch.matrix_exp(-best_gamma * K_c_te)
    yhat_exp_te = M_exp_te @ y_te
    exp_ep_y = ((yhat_exp_te[:, half:, :] - y_te[:, half:, :]) ** 2).mean(dim=(1, 2)).numpy()
    exp_ep_yc = ((yhat_exp_te[:, half:, :] - yc_te[:, half:, :]) ** 2).mean(dim=(1, 2)).numpy()
    exp_ci = _bootstrap_ci95(exp_ep_y, seed=seed + 500)

    # 6. Unconstrained optimal causal degree-K polynomial sum_{j=1}^K c_j K_causal^j y
    max_K = max(int(k) for k in K_values)
    pow_cal = [K_c_cal @ y_cal]
    pow_te = [K_c_te @ y_te]
    for _ in range(1, max_K):
        pow_cal.append(K_c_cal @ pow_cal[-1])
        pow_te.append(K_c_te @ pow_te[-1])

    opt_poly_curve: dict[str, dict[str, Any]] = {}
    for K in K_values:
        k_i = int(K)
        Phi_c = torch.cat([pow_cal[j][:, half:, :] for j in range(k_i)], dim=-1).reshape(-1, k_i)
        yc_flat = y_cal[:, half:, :].reshape(-1)
        # Tiny ridge 1e-8 stabilizes high-degree nilpotent powers
        c_hat = torch.linalg.solve(
            Phi_c.T @ Phi_c + 1e-8 * torch.eye(k_i, dtype=torch.float64),
            Phi_c.T @ yc_flat,
        )
        Phi_t = torch.cat([pow_te[j][:, half:, :] for j in range(k_i)], dim=-1)  # [B_te, L/2, K]
        yhat_p = (Phi_t @ c_hat).unsqueeze(-1)
        ep_p = ((yhat_p - y_te[:, half:, :]) ** 2).mean(dim=(1, 2)).numpy()
        ci_p = _bootstrap_ci95(ep_p, seed=seed + 700 + k_i)
        opt_poly_curve[str(k_i)] = {
            "mse": float(ep_p.mean()),
            "ci95": [ci_p[0], ci_p[1]],
            "coeffs": [float(v) for v in c_hat.tolist()],
        }

    volterra_floor = float(exp_ep_y.mean())
    volterra_floor_clean = float(exp_ep_yc.mean())
    exp13a_k4 = EXP13A_DEPTH_CURVE[4]

    return {
        "d": int(d),
        "sigma": float(sigma),
        "L": int(L),
        "n_trials": B,
        "upper_triangular_max_abs": upper_max,
        "nilpotent_K_pow_L_fro": nilpotent_norm,
        "bayes_mmse": bayes_mmse,
        "bayes_ci95": [bayes_ci[0], bayes_ci[1]],
        "sym_gd_curve": sym_gd_curve,
        "causal_gd_curve": causal_gd_curve,
        "volterra_exp_flow": {
            "gamma_star": best_gamma,
            "mse": volterra_floor,
            "mse_clean": volterra_floor_clean,
            "ci95": [exp_ci[0], exp_ci[1]],
        },
        "opt_poly_curve": opt_poly_curve,
        "exp13a_reference_curve": {str(k): v for k, v in EXP13A_DEPTH_CURVE.items()},
        "exp13a_k4_gap_above_volterra": float(exp13a_k4 - volterra_floor),
        "exp13a_k4_ratio_to_volterra": float(exp13a_k4 / max(volterra_floor, 1e-12)),
    }


# ---------------------------------------------------------------------------
# 17A.4A — Pythia 3-Way Causal Autopsy & Rung-1 Frozen-Attention SHA-256 Lock
# ---------------------------------------------------------------------------

class _Fp32MasterNorm(nn.Module):
    """Wraps a ``LayerNorm`` or ``RMSNorm`` with ``fp32`` master parameters so AdamW
    updates never underflow under ``bfloat16`` backbones while preserving exact input/output dtype.
    """

    def __init__(self, src_norm: nn.Module):
        super().__init__()
        self.is_layernorm = isinstance(src_norm, nn.LayerNorm)
        self.eps = float(getattr(src_norm, "eps", getattr(src_norm, "variance_epsilon", 1e-6)))
        dev = src_norm.weight.device
        self.weight = nn.Parameter(src_norm.weight.detach().to(device=dev, dtype=torch.float32).clone())
        if self.is_layernorm and getattr(src_norm, "bias", None) is not None:
            self.bias: nn.Parameter | None = nn.Parameter(
                src_norm.bias.detach().to(device=dev, dtype=torch.float32).clone()
            )
        else:
            self.register_parameter("bias", None)
        self.normalized_shape = (int(self.weight.numel()),)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            if self.is_layernorm:
                out = F.layer_norm(xf, self.normalized_shape, self.weight, self.bias, self.eps)
            else:
                inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                out = xf * inv_rms * self.weight
            return out.to(dtype=x.dtype)


def attach_rung1_calibration(backbone_slice: nn.Module) -> dict[str, Any]:
    """Attach Rung-1 calibration (``fp32``-master unfrozen ``input_layernorm`` + per-layer
    ``ResidualBiasMLP``) while keeping 100% of attention weights strictly frozen & SHA-256 locked.
    """
    target = getattr(backbone_slice, "backbone", backbone_slice)
    for p in target.parameters():
        p.requires_grad_(False)

    sha_before = attention_weights_sha256(target)
    trainable_params: list[nn.Parameter] = []
    layers = target.layers if hasattr(target, "layers") else _get_decoder_layers(target)
    hidden_size = int(getattr(target, "hidden_dim", None) or getattr(target, "hidden_size", 0))

    for lyr in layers:
        # 1. Replace/wrap input_layernorm / norm1 / self_attn_layer_norm with fp32 master weights
        ln_attr = None
        ln = None
        for cand_attr in ("input_layernorm", "norm1", "self_attn_layer_norm"):
            mod = getattr(lyr, cand_attr, None)
            if mod is not None and hasattr(mod, "weight"):
                ln_attr = cand_attr
                ln = mod
                break
        if ln is not None and ln_attr is not None:
            fp32_ln = _Fp32MasterNorm(ln)
            setattr(lyr, ln_attr, fp32_ln)
            for p in fp32_ln.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)
        # 2. Replace _ZeroMLP with ResidualBiasMLP
        for attr in ("mlp", "block_sparse_moe", "feed_forward"):
            sub = getattr(lyr, attr, None)
            if sub is not None:
                ret_tup = bool(getattr(sub, "return_tuple", False))
                d_h = hidden_size if hidden_size > 0 else int(getattr(ln, "weight").numel())
                dev = next(lyr.parameters()).device
                rb = ResidualBiasMLP(d_h, return_tuple=ret_tup).to(device=dev)
                setattr(lyr, attr, rb)
                for p in rb.parameters():
                    p.requires_grad_(True)
                    trainable_params.append(p)
                break

    # Verify zero attention parameters were accidentally unfrozen
    for name, p in target.named_parameters():
        if p.requires_grad and any(tok in name for tok in _ATTN_PARAM_TOKENS):
            raise RuntimeError(f"Rung-1 invariant violation: attention parameter {name!r} is trainable!")

    return {
        "sha256_before": sha_before,
        "trainable_params": trainable_params,
        "n_trainable_params": int(sum(p.numel() for p in trainable_params)),
    }


def verify_rung1_frozen_attention_lock(backbone_slice: nn.Module, sha_before: str) -> bool:
    """Assert 100% bit-identical attention weights after Rung-1 optimization."""
    target = getattr(backbone_slice, "backbone", backbone_slice)
    sha_after = attention_weights_sha256(target)
    if sha_after != sha_before:
        raise RuntimeError(
            f"Rung-1 frozen-attention SHA-256 lock FAILED! before={sha_before}, after={sha_after}"
        )
    return True


def discover_pythia_circuit_slice(
    hf_model: nn.Module,
    tokenizer: Any | None = None,
    *,
    slice_len: int = 8,
    device: torch.device | str = "cpu",
    dry: bool = False,
) -> dict[str, Any]:
    """Full-depth Pythia head probe + ``select_circuit_slice(..., min_frac=0.0, max_frac=0.95)``."""
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    all_indices = list(range(n_layers))
    eff_len = max(2, min(int(slice_len), n_layers))

    if tokenizer is not None and not dry:
        probe = probe_english_heads(
            hf_model,
            tokenizer,
            layer_indices=all_indices,
            device=device,
            n_passages=32,
            repeat_len=40,
        )
    else:
        probe = probe_heads_with_entropy(
            hf_model,
            device=device,
            batch_size=8 if dry else 16,
            repeat_len=16 if dry else 24,
            layer_indices=all_indices,
        )

    # CRITICAL override: min_frac=0.0, max_frac=0.95 so Pythia-6.9B L1..10 is NEVER excluded!
    win = select_circuit_slice(
        probe,
        slice_len=eff_len,
        min_frac=0.0,
        max_frac=0.95,
        post_margin=1 if eff_len >= 4 else 0,
        pre_margin=1 if eff_len >= 4 else 0,
    )
    return {
        "probe": probe,
        "circuit_window": win,
        "circuit_slice": [int(win["start"]), int(win["end"])],
    }


def classify_pythia_autopsy(
    *,
    intact_l64: float,
    attn_only_circuit_l64: float,
    attn_only_mid50_l64: float | None = None,
    attn_only_rung1_l64: float | None = None,
    row_shuffle_rung1_l64: float | None = None,
    attn_only_beta_best_l64: float | None = None,
) -> str:
    """Unambiguous 3-way causal autopsy classification (H1 / H2 / H3 / H4 / clean)."""
    if row_shuffle_rung1_l64 is not None and row_shuffle_rung1_l64 < 0.80:
        return "INVALID_RUNG1_LEAK"
    if attn_only_mid50_l64 is not None and (attn_only_mid50_l64 - attn_only_circuit_l64) >= 0.20 and attn_only_circuit_l64 < 0.40:
        return "H1_slice_miss"
    if attn_only_circuit_l64 < 0.40:
        return "clean"
    if attn_only_rung1_l64 is not None and attn_only_circuit_l64 >= 0.55 and attn_only_rung1_l64 < 0.40:
        return "H2_gauge_drift"
    if (
        attn_only_beta_best_l64 is not None
        and attn_only_circuit_l64 >= 0.55
        and attn_only_beta_best_l64 < 0.40
        and (attn_only_circuit_l64 - attn_only_beta_best_l64) >= 0.30
    ):
        return "H3_beta_freeze"
    best_ao = min(
        v for v in (attn_only_circuit_l64, attn_only_rung1_l64, attn_only_beta_best_l64) if v is not None
    )
    if intact_l64 < 0.35 and best_ao >= 0.55:
        return "H4_true_entanglement"
    if intact_l64 >= 0.55:
        return "pre_crystallization"
    return "partial_recovery"


# ---------------------------------------------------------------------------
# 17A.4B — Exact fp64 RRR (SVD(Y_hat)) vs Unweighted SVD(S) & Downstream KL
# ---------------------------------------------------------------------------

def fit_rrr_vs_svd_maps(
    X_src: Tensor,
    Y_tgt: Tensor,
    ranks: Sequence[int],
    *,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4),
    val_frac: float = 0.2,
) -> dict[str, Any]:
    """Exact ``fp64`` Reduced-Rank Regression (``SVD(Y_hat)``) vs unweighted ``SVD(S)``.

    Uses compact ``B_yhat = diag(sigma_x^2 / (sigma_x^2 + lam*)) U_x^T Y_c`` so zero
    ``N x d_B`` big SVD is ever materialized.
    """
    Xd = X_src.detach().cpu().to(torch.float64)
    Yd = Y_tgt.detach().cpu().to(torch.float64)
    if Xd.ndim == 3:
        n_ep = Xd.shape[0]
        Xd_flat = Xd.reshape(-1, Xd.shape[-1])
        Yd_flat = Yd.reshape(-1, Yd.shape[-1])
    elif Xd.ndim == 2:
        n_ep = Xd.shape[0]
        Xd_flat = Xd
        Yd_flat = Yd
    else:
        raise ValueError(f"Expected 2D or 3D tensors, got {tuple(Xd.shape)}")

    _check_finite(Xd_flat, "rrr_X_src")
    _check_finite(Yd_flat, "rrr_Y_tgt")
    N, d_A = Xd_flat.shape
    d_B = Yd_flat.shape[1]
    if Yd_flat.shape[0] != N:
        raise ValueError(f"Row mismatch: X has {N}, Y has {Yd_flat.shape[0]}")

    # Select lambda* via episode-disjoint validation split (or GCV when val_frac <= 0)
    if val_frac > 0.0 and n_ep >= 5:
        n_val = max(1, int(round(n_ep * val_frac)))
        if Xd.ndim == 3:
            X_tr = Xd[:-n_val].reshape(-1, d_A)
            Y_tr = Yd[:-n_val].reshape(-1, d_B)
            X_va = Xd[-n_val:].reshape(-1, d_A)
            Y_va = Yd[-n_val:].reshape(-1, d_B)
        else:
            X_tr, Y_tr = Xd_flat[:-n_val], Yd_flat[:-n_val]
            X_va, Y_va = Xd_flat[-n_val:], Yd_flat[-n_val:]
        mu_x_tr = X_tr.mean(dim=0, keepdim=True)
        mu_y_tr = Y_tr.mean(dim=0, keepdim=True)
        Xtr_c = X_tr - mu_x_tr
        Ytr_c = Y_tr - mu_y_tr
        Xva_c = X_va - mu_x_tr
        Yva_c = Y_va - mu_y_tr
        U_tr, s_tr, Vh_tr = torch.linalg.svd(Xtr_c, full_matrices=False)
        UtY_tr = U_tr.T @ Ytr_c
        best_lam = float(alphas[0])
        best_val_mse = float("inf")
        for lam in alphas:
            filt = s_tr / (s_tr * s_tr + float(lam))
            W_cand = Vh_tr.T @ (filt.unsqueeze(-1) * UtY_tr)
            val_mse = float(((Yva_c - Xva_c @ W_cand) ** 2).mean().item())
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_lam = float(lam)
    else:
        best_lam = float(alphas[0])

    # Refit full Ridge solution on all calibration samples in fp64
    mu_A = Xd_flat.mean(dim=0)  # [d_A]
    mu_B = Yd_flat.mean(dim=0)  # [d_B]
    X_c = Xd_flat - mu_A.unsqueeze(0)
    Y_c = Yd_flat - mu_B.unsqueeze(0)

    U_x, s_x, Vh_x = torch.linalg.svd(X_c, full_matrices=False)
    UtY = U_x.T @ Y_c  # [p, d_B]
    s2 = s_x * s_x
    W_full = Vh_x.T @ ((s_x / (s2 + best_lam)).unsqueeze(-1) * UtY)  # [d_A, d_B]
    S_full = W_full.T.contiguous()  # [d_B, d_A]
    b_full = (mu_B - S_full @ mu_A).contiguous()

    # Compact exact SVD(Y_hat): Y_hat = U_x B_yhat => right singular vectors V_yhat identical to B_yhat!
    B_yhat = (s2 / (s2 + best_lam)).unsqueeze(-1) * UtY  # [p, d_B]
    _, s_yhat, Vh_yhat = torch.linalg.svd(B_yhat, full_matrices=False)
    V_yhat = Vh_yhat.T  # [d_B, q]

    # Unweighted SVD(S_full) baseline
    U_s, s_s, Vh_s = torch.linalg.svd(S_full, full_matrices=False)

    max_rank = min(int(V_yhat.shape[1]), int(U_s.shape[1]))
    rrr_maps: dict[int, dict[str, Tensor]] = {}
    svd_maps: dict[int, dict[str, Tensor]] = {}
    clean_ranks: list[int] = []
    for r in sorted({int(rk) for rk in ranks if int(rk) >= 1}):
        r_eff = min(r, max_rank)
        clean_ranks.append(r)
        Vr = V_yhat[:, :r_eff]  # [d_B, r_eff]
        W_r_rrr = (W_full @ Vr) @ Vr.T  # [d_A, d_B]
        S_r_rrr = W_r_rrr.T.contiguous()
        b_r_rrr = (mu_B - S_r_rrr @ mu_A).contiguous()
        rrr_maps[r] = {"S": S_r_rrr.float(), "b": b_r_rrr.float(), "W_f64": W_r_rrr}

        S_r_svd = ((U_s[:, :r_eff] * s_s[:r_eff].unsqueeze(0)) @ Vh_s[:r_eff, :]).contiguous()
        b_r_svd = (mu_B - S_r_svd @ mu_A).contiguous()
        svd_maps[r] = {"S": S_r_svd.float(), "b": b_r_svd.float(), "W_f64": S_r_svd.T}

    return {
        "best_alpha": float(best_lam),
        "S_full": S_full.float(),
        "b_full": b_full.float(),
        "W_full_f64": W_full,
        "mu_A": mu_A,
        "mu_B": mu_B,
        "ranks": clean_ranks,
        "rrr_maps": rrr_maps,
        "svd_maps": svd_maps,
        "s_yhat": s_yhat.tolist(),
        "s_S": s_s.tolist(),
    }


@torch.no_grad()
def measure_downstream_attn_kl(
    receiver_half: nn.Module,
    h_full: Tensor,
    h_rank_r: Tensor,
    *,
    top4_heads: Sequence[tuple[int, int]] | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Exact ``fp64`` causal downstream attention KL divergence ``KL(A_full || A_rank_r)``.

    Strictly sums over causal keys ``s <= t`` and second-half query positions ``t >= T//2``.
    Smooths both distributions identically by ``eps`` over the causal support so
    ``KL == 0.0`` when ``h_rank_r == h_full`` and ``KL >= 0.0`` strictly by Gibbs' inequality.
    """
    attns_full = _capture_slice_attentions(receiver_half, h_full)
    attns_r = _capture_slice_attentions(receiver_half, h_rank_r)
    if len(attns_full) != len(attns_r) or not attns_full:
        raise RuntimeError(f"Attention layer mismatch: full={len(attns_full)}, rank_r={len(attns_r)}")

    top4_set = {(int(li), int(hi)) for li, hi in top4_heads} if top4_heads else set()
    per_layer_kl: list[float] = []
    all_head_kls: list[float] = []
    top4_kls: list[float] = []

    for li, (af, ar) in enumerate(zip(attns_full, attns_r)):
        # af, ar: [B, H, T, T]
        p = af.to(torch.float64)
        q = ar.to(torch.float64)
        B, H, T, _ = p.shape
        half = T // 2
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool))[half:, :]  # [T-half, T]
        p_sub = p[:, :, half:, :]
        q_sub = q[:, :, half:, :]

        # Zero strictly-future positions s > t and smooth strictly over causal support s <= t
        p_c = torch.where(causal.view(1, 1, T - half, T), p_sub.clamp_min(0.0) + eps, torch.zeros_like(p_sub))
        q_c = torch.where(causal.view(1, 1, T - half, T), q_sub.clamp_min(0.0) + eps, torch.zeros_like(q_sub))
        p_c = p_c / p_c.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        q_c = q_c / q_c.sum(dim=-1, keepdim=True).clamp_min(1e-30)

        ratio = torch.where(causal.view(1, 1, T - half, T), p_c / q_c.clamp_min(1e-30), torch.ones_like(p_c))
        kl_pos = torch.where(causal.view(1, 1, T - half, T), p_c * torch.log(ratio), torch.zeros_like(p_c)).sum(dim=-1)
        kl_head = kl_pos.mean(dim=(0, 2)).clamp_min(0.0)  # [H]

        per_layer_kl.append(float(kl_head.mean().item()))
        for hi in range(H):
            v = float(kl_head[hi].item())
            all_head_kls.append(v)
            if (li, hi) in top4_set:
                top4_kls.append(v)

    return {
        "kl_all_heads": float(np.mean(all_head_kls)) if all_head_kls else 0.0,
        "kl_top4_heads": float(np.mean(top4_kls)) if top4_kls else (float(np.mean(all_head_kls)) if all_head_kls else 0.0),
        "per_layer_kl": per_layer_kl,
    }


def _first_rank_at_threshold(ranks: Sequence[int], skills: Sequence[float], thresh: float) -> int | None:
    for r, sk in zip(ranks, skills):
        if sk >= thresh:
            return int(r)
    return None


@torch.no_grad()
def evaluate_rrr_vs_svd_curve(
    model_src: nn.Module,
    model_dst: nn.Module,
    task: Any,
    split_src: int,
    split_dst: int,
    *,
    ranks: Sequence[int] = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256),
    cal_length: int = 24,
    test_length: int = 64,
    n_cal: int = 64,
    n_test: int = 64,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    top4_heads: Sequence[tuple[int, int]] | None = None,
    seed: int = 17400,
) -> dict[str, Any]:
    """Full RRR vs ``SVD(S)`` rank curve + downstream attention KL for a single direction."""
    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_src, "loss_kind", "mse")))
    task_id = getattr(task, "name", type(task).__name__)

    _, second_dst = _split_backbone_halves(model_dst.backbone, split_dst)
    steps_src = {split_src}
    steps_dst = {split_dst}

    was_s, was_d = model_src.training, model_dst.training
    model_src.eval()
    model_dst.eval()
    try:
        # 1. Collect calibration hidden states
        cal_src, cal_dst = [], []
        n_cal_b = max(1, math.ceil(n_cal / batch_size))
        for bi in range(n_cal_b):
            bs = min(batch_size, n_cal - bi * batch_size)
            if bs <= 0:
                break
            b = task.sample(bs, cal_length, seed=derive_seed(f"exp17a_rrr_cal::{task_id}::{seed}::{bi}"))
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            cap_s = _run_model_capture_layer_steps(model_src, b_dev, steps_src)
            cap_d = _run_model_capture_layer_steps(model_dst, b_dev, steps_dst)
            cal_src.append(cap_s[split_src].cpu())
            cal_dst.append(cap_d[split_dst].cpu())
        X_cal = torch.cat(cal_src, dim=0)
        Y_cal = torch.cat(cal_dst, dim=0)

        max_dim = min(int(X_cal.shape[-1]), int(Y_cal.shape[-1]))
        eff_ranks = [r for r in ranks if r < max_dim]
        if max_dim not in eff_ranks:
            eff_ranks.append(max_dim)
        fits = fit_rrr_vs_svd_maps(X_cal, Y_cal, eff_ranks)

        # 2. Collect test batches + source midpoints + empirical mse_zero
        test_batches: list[tuple[TaskBatch, Tensor, int]] = []
        zero_err_sum = 0.0
        zero_cnt = 0
        n_te_b = max(1, math.ceil(n_test / batch_size))
        for bi in range(n_te_b):
            bs = min(batch_size, n_test - bi * batch_size)
            if bs <= 0:
                break
            b = task.sample(bs, test_length, seed=derive_seed(f"exp17a_rrr_te::{task_id}::{seed}::{bi}"))
            T_te = int(b.inputs.shape[1])
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            cap_s = _run_model_capture_layer_steps(model_src, b_dev, steps_src)
            test_batches.append((b, cap_s[split_src].to(dev), T_te))
            ez, cz = _batch_task_error(torch.zeros_like(b.targets), b, loss_kind, task)
            zero_err_sum += ez
            zero_cnt += cz
        mse_zero = float(zero_err_sum / max(zero_cnt, 1))

        def _eval_map(S_m: Tensor, b_v: Tensor) -> float:
            S_dev, b_dev = S_m.to(dev), b_v.to(dev)
            es, cs = 0.0, 0
            for batch, h_src, T_te in test_batches:
                h_map = F.linear(h_src.float(), S_dev, b_dev)
                h_ro = _run_second_half_and_readout(second_dst, model_dst, split_dst, h_map, T_te)
                preds = _decode_from_backbone_exit(model_dst, h_ro)
                e, c = _batch_task_error(preds, batch, loss_kind, task)
                es += e
                cs += c
            return float(es / max(cs, 1))

        full_mse = _eval_map(fits["S_full"], fits["b_full"])
        # Reference full-rank mapped midpoint on batch 0 for attention KL
        _, h_src_kl, _ = test_batches[0]
        h_full_kl = F.linear(h_src_kl.float(), fits["S_full"].to(dev), fits["b_full"].to(dev))
        is_ssm_dst = any(
            getattr(lyr, "mixer", None) is not None and _get_layer_attention(lyr) is None
            for lyr in second_dst.layers
        )

        rrr_mses, svd_mses = [], []
        rrr_kl_all, svd_kl_all = [], []
        rrr_kl_top4, svd_kl_top4 = [], []
        rrr_skills, svd_skills = [], []
        denom_skill = max(mse_zero - full_mse, 1e-6)

        for r in fits["ranks"]:
            rm = _eval_map(fits["rrr_maps"][r]["S"], fits["rrr_maps"][r]["b"])
            sm = _eval_map(fits["svd_maps"][r]["S"], fits["svd_maps"][r]["b"])
            rrr_mses.append(rm)
            svd_mses.append(sm)
            rrr_skills.append(float((mse_zero - rm) / denom_skill))
            svd_skills.append(float((mse_zero - sm) / denom_skill))

            if not is_ssm_dst:
                h_r_rrr = F.linear(h_src_kl.float(), fits["rrr_maps"][r]["S"].to(dev), fits["rrr_maps"][r]["b"].to(dev))
                h_r_svd = F.linear(h_src_kl.float(), fits["svd_maps"][r]["S"].to(dev), fits["svd_maps"][r]["b"].to(dev))
                kl_r = measure_downstream_attn_kl(second_dst, h_full_kl, h_r_rrr, top4_heads=top4_heads)
                kl_s = measure_downstream_attn_kl(second_dst, h_full_kl, h_r_svd, top4_heads=top4_heads)
                rrr_kl_all.append(kl_r["kl_all_heads"])
                svd_kl_all.append(kl_s["kl_all_heads"])
                rrr_kl_top4.append(kl_r["kl_top4_heads"])
                svd_kl_top4.append(kl_s["kl_top4_heads"])
            else:
                rrr_kl_all.append(0.0)
                svd_kl_all.append(0.0)
                rrr_kl_top4.append(0.0)
                svd_kl_top4.append(0.0)

        return {
            "task": task_id,
            "task_dim": int(getattr(task, "d", 0)),
            "best_alpha": float(fits["best_alpha"]),
            "mse_zero": mse_zero,
            "full_mse_l64": full_mse,
            "ranks": [int(r) for r in fits["ranks"]],
            "rrr_mse_l64": rrr_mses,
            "svd_mse_l64": svd_mses,
            "rrr_skill_frac": rrr_skills,
            "svd_skill_frac": svd_skills,
            "rrr_attn_kl_all": rrr_kl_all,
            "svd_attn_kl_all": svd_kl_all,
            "rrr_attn_kl_top4": rrr_kl_top4,
            "svd_attn_kl_top4": svd_kl_top4,
            "r90_rrr": _first_rank_at_threshold(fits["ranks"], rrr_skills, 0.90),
            "r90_svd": _first_rank_at_threshold(fits["ranks"], svd_skills, 0.90),
            "r95_rrr": _first_rank_at_threshold(fits["ranks"], rrr_skills, 0.95),
            "r95_svd": _first_rank_at_threshold(fits["ranks"], svd_skills, 0.95),
            "is_ssm_receiver": bool(is_ssm_dst),
        }
    finally:
        if was_s:
            model_src.train()
        if was_d:
            model_dst.train()


# ---------------------------------------------------------------------------
# 17A.5 — Airtight Topological-Cut Pentagram & FrozenMusicgenAttnSlice
# ---------------------------------------------------------------------------

def select_airtight_split(
    model_tag: str,
    head_probe: dict[str, Any] | None = None,
    layer_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Select the airtight topological cut ``split_local``.

    - ``Feynman v2``: HARD-SET ``split = 1`` (``L0 | L1..3``), putting 100% of
      Dirac lag-1 shift in Half 1 and 100% of content-addressed induction in Half 2.
    - All pretrained / Genesis / Pythia / MusicGen models: exact
      ``whitebox.find_topological_split(head_probe, layer_indices)``.
    """
    tag = str(model_tag).strip().lower()
    if tag == "feynman_v2" or tag.startswith("feynman") or "feynman_v2" in tag:
        layers = [0, 1, 2, 3] if layer_indices is None else [int(x) for x in layer_indices]
        return {
            "model": model_tag,
            "rule": "feynman_v2_hard_split1",
            "layer_indices": layers,
            "split_local": 1,
            "first_half_layers": layers[:1],
            "second_half_layers": layers[1:],
            "prev_tok_mass_half1": 1.0,
            "ind_mass_half2": 1.0,
            "split_margin": 1.0,
        }

    if head_probe is None or layer_indices is None:
        raise ValueError(
            f"Pretrained model {model_tag!r} requires both head_probe and layer_indices for topological split"
        )
    topo = find_topological_split(head_probe, layer_indices)
    split_local = int(topo["split_local"])
    layers = list(topo["layer_indices"])
    if not (1 <= split_local <= len(layers) - 1):
        raise RuntimeError(f"Invalid split_local={split_local} for {len(layers)} layers")

    h1_set = set(topo["first_half_layers"])
    h2_set = set(topo["second_half_layers"])
    prev_h1 = sum(float(h["prev_token"]) for h in head_probe["heads"] if int(h["layer"]) in h1_set)
    prev_h2 = sum(float(h["prev_token"]) for h in head_probe["heads"] if int(h["layer"]) in h2_set)
    ind_h1 = sum(float(h["induction"]) for h in head_probe["heads"] if int(h["layer"]) in h1_set)
    ind_h2 = sum(float(h["induction"]) for h in head_probe["heads"] if int(h["layer"]) in h2_set)
    topo["model"] = model_tag
    topo["rule"] = "find_topological_split"
    topo["prev_tok_mass_half1"] = float(prev_h1)
    topo["prev_tok_mass_half2"] = float(prev_h2)
    topo["ind_mass_half1"] = float(ind_h1)
    topo["ind_mass_half2"] = float(ind_h2)
    topo["split_margin"] = float((prev_h1 - prev_h2) + (ind_h2 - ind_h1))
    return topo


def compute_airtight_stitch_metrics(
    *,
    stitched_mse: float,
    byp1_mse: float,
    byp2_mse: float,
    intact_src_mse: float,
    intact_dst_mse: float,
    mse_zero: float,
    perm_metrics: Sequence[float] | np.ndarray,
    step0_mse: float | None = None,
    bypass_margin: float = 0.05,
    min_r2_task: float = 0.25,
    min_parent_r2: float = 0.15,
    alpha_perm: float = 0.05,
) -> BoundedStitchMetrics:
    """Delegate directly to ``exp17_schema.compute_bounded_stitch_metrics``."""
    return compute_bounded_stitch_metrics(
        stitched_mse=stitched_mse,
        byp1_mse=byp1_mse,
        byp2_mse=byp2_mse,
        intact_src_mse=intact_src_mse,
        intact_dst_mse=intact_dst_mse,
        mse_zero=mse_zero,
        perm_metrics=list(perm_metrics),
        step0_mse=step0_mse,
        bypass_margin=bypass_margin,
        min_r2_task=min_r2_task,
        min_parent_r2=min_parent_r2,
        alpha_perm=alpha_perm,
    )


@torch.no_grad()
def evaluate_airtight_stitch(
    model_a: nn.Module,
    model_b: nn.Module,
    task: Any,
    split_a: int,
    split_b: int,
    *,
    cal_length: int = 16,
    test_length: int = 64,
    n_cal: int = 256,
    n_test: int = 256,
    n_perm: int = 50,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    perm_seed: int = 17500,
    step0_mse_ab: float | None = None,
    step0_mse_ba: float | None = None,
) -> dict[str, Any]:
    """Bidirectional Ridge & Plato's Key Procrustes stitch with ``n_perm=50`` true derangements,
    empirical ``mse_zero``, and bounded 4-part ``airtight_pass`` verdict.
    """
    if n_cal < 2 or n_test < 1 or n_perm < 1:
        raise ValueError(f"Invalid stitch params: n_cal={n_cal}, n_test={n_test}, n_perm={n_perm}")

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "mse")))
    task_id = getattr(task, "name", type(task).__name__)

    _, second_a = _split_backbone_halves(model_a.backbone, split_a)
    _, second_b = _split_backbone_halves(model_b.backbone, split_b)
    n_layers_a = len(model_a.backbone.layers)
    n_layers_b = len(model_b.backbone.layers)
    steps_a = {0, split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}
    steps_b = {0, split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}

    was_a, was_b = model_a.training, model_b.training
    model_a.eval()
    model_b.eval()
    try:
        # 1. Collect calibration hidden states
        cal_a_ent, cal_a_mid, cal_a_ro = [], [], []
        cal_b_ent, cal_b_mid, cal_b_ro = [], [], []
        T_cal: int | None = None
        for bi in range(max(1, math.ceil(n_cal / batch_size))):
            bs = min(batch_size, n_cal - bi * batch_size)
            if bs <= 0:
                break
            b = task.sample(bs, cal_length, seed=derive_seed(f"exp17a_stitch::{task_id}::cal::{cal_length}::{bi}"))
            T_cal = int(b.inputs.shape[1])
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            ca = _run_model_capture_layer_steps(model_a, b_dev, steps_a)
            cb = _run_model_capture_layer_steps(model_b, b_dev, steps_b)
            cal_a_ent.append(ca[0].cpu())
            cal_a_mid.append(ca[split_a].cpu())
            cal_a_ro.append(_model_readout_from_captured(model_a, ca, n_layers_a, T_cal).cpu())
            cal_b_ent.append(cb[0].cpu())
            cal_b_mid.append(cb[split_b].cpu())
            cal_b_ro.append(_model_readout_from_captured(model_b, cb, n_layers_b, T_cal).cpu())

        assert T_cal is not None
        Za_ent, Za_mid, Za_ro = torch.cat(cal_a_ent, 0), torch.cat(cal_a_mid, 0), torch.cat(cal_a_ro, 0)
        Zb_ent, Zb_mid, Zb_ro = torch.cat(cal_b_ent, 0), torch.cat(cal_b_mid, 0), torch.cat(cal_b_ro, 0)
        P_a = int(Za_ent.shape[1]) - T_cal
        P_b = int(Zb_ent.shape[1]) - T_cal
        same_prefix = (P_a == 0 and P_b == 0)
        pfx_a = Za_mid[:1, :P_a, :].to(dev) if P_a > 0 else None
        pfx_b = Zb_mid[:1, :P_b, :].to(dev) if P_b > 0 else None

        # True fixed-point-free Sattolo derangements from exp17_schema!
        perms_np = sample_true_derangement_perms(int(Za_mid.shape[0]), n_perm=n_perm, seed=perm_seed)
        perms = [torch.from_numpy(perms_np[i]).long() for i in range(n_perm)]

        def _fit_dir(Z_s_ent: Tensor, Z_s_mid: Tensor, Z_d_mid: Tensor, Z_d_ro: Tensor) -> dict[str, Any]:
            s_mid = Z_s_mid if same_prefix else Z_s_mid[:, -T_cal:, :]
            s_ent = Z_s_ent if same_prefix else Z_s_ent[:, -T_cal:, :]
            d_mid = Z_d_mid if same_prefix else Z_d_mid[:, -T_cal:, :]
            s_mid_data = Z_s_mid[:, -T_cal:, :]

            def _fit_r(x_t: Tensor, y_t: Tensor, full_gram: tuple | None = None) -> dict[str, Tensor]:
                res = fit_closed_form_ridge_stitch(
                    x_t.to(dev), y_t.to(dev), val_frac=val_frac, alphas=alphas,
                    precomputed_full_gram=full_gram,
                )
                return {"S": res["S"].to(dev), "b": res["b"].to(dev)}

            def _fit_p(x_t: Tensor, y_t: Tensor) -> dict[str, Tensor]:
                res = fit_platos_key_procrustes_gauge(x_t.to(dev), y_t.to(dev))
                return {"S": res["S"].to(dev), "b": res["b"].to(dev)}

            # Episode permutations leave X_all^T X_all (primal mode: n >= d) exact-invariant!
            full_gram_cache = None
            s_flat = s_mid.to(dev, dtype=torch.float64).reshape(-1, int(s_mid.shape[-1]))
            if int(s_flat.shape[0]) >= int(s_flat.shape[1]) and int(s_flat.shape[1]) > 256 and all(float(a) >= 1e-6 for a in alphas):
                mx_all = s_flat.mean(dim=0)
                ev_all, V_all, sc_all, m_all = _eigh_gram_factors(s_flat - mx_all)
                if m_all == "primal" and sc_all > 0.0 and math.isfinite(sc_all):
                    full_gram_cache = (mx_all, ev_all, V_all, sc_all, m_all)

            return {
                "ridge": {
                    "stitched": _fit_r(s_mid, d_mid, full_gram=full_gram_cache),
                    "byp1": _fit_r(s_ent, d_mid),
                    "byp2": _fit_r(s_mid_data, Z_d_ro, full_gram=full_gram_cache if same_prefix else None),
                    "perms": [_fit_r(s_mid.index_select(0, p), d_mid, full_gram=full_gram_cache) for p in perms],
                },
                "procrustes": {
                    "stitched": _fit_p(s_mid, d_mid),
                    "byp1": _fit_p(s_ent, d_mid),
                    "byp2": _fit_p(s_mid_data, Z_d_ro),
                    "perms": [_fit_p(s_mid.index_select(0, p), d_mid) for p in perms],
                },
            }

        fits_ab = _fit_dir(Za_ent, Za_mid, Zb_mid, Zb_ro)
        fits_ba = _fit_dir(Zb_ent, Zb_mid, Za_mid, Za_ro)

        # 2. Evaluate on disjoint test episodes + compute empirical mse_zero!
        def _apply_sec(h_s: Tensor, S_m: Tensor, b_v: Tensor, dst_sec: nn.Module, dst_mod: nn.Module, split_d: int, pfx: Tensor | None, T_d: int) -> Tensor:
            if same_prefix:
                hm = F.linear(h_s.float(), S_m, b_v)
            else:
                hd = F.linear(h_s[:, -T_d:, :].float(), S_m, b_v)
                hm = torch.cat([pfx.expand(hd.shape[0], -1, -1), hd], dim=1) if pfx is not None else hd
            hro = _run_second_half_and_readout(dst_sec, dst_mod, split_d, hm, T_d)
            return _decode_from_backbone_exit(dst_mod, hro)

        def _blank() -> dict[str, Any]:
            return {"stitched": 0.0, "byp1": 0.0, "byp2": 0.0, "perms": [0.0 for _ in range(n_perm)]}

        acc = {
            "a_to_b": {"ridge": _blank(), "procrustes": _blank()},
            "b_to_a": {"ridge": _blank(), "procrustes": _blank()},
        }
        acc_ia, acc_ib, acc_zero, total_cnt = 0.0, 0.0, 0.0, 0

        for bi in range(max(1, math.ceil(n_test / batch_size))):
            bs = min(batch_size, n_test - bi * batch_size)
            if bs <= 0:
                break
            b = task.sample(bs, test_length, seed=derive_seed(f"exp17a_stitch::{task_id}::test::{test_length}::{bi}"))
            T_te = int(b.inputs.shape[1])
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            ca = _run_model_capture_layer_steps(model_a, b_dev, steps_a)
            cb = _run_model_capture_layer_steps(model_b, b_dev, steps_b)

            pa = _decode_from_backbone_exit(model_a, _model_readout_from_captured(model_a, ca, n_layers_a, T_te))
            pb = _decode_from_backbone_exit(model_b, _model_readout_from_captured(model_b, cb, n_layers_b, T_te))
            ea, cnt = _batch_task_error(pa, b, loss_kind, task)
            eb, _ = _batch_task_error(pb, b, loss_kind, task)
            ez, _ = _batch_task_error(torch.zeros_like(b.targets), b, loss_kind, task)
            acc_ia += ea
            acc_ib += eb
            acc_zero += ez
            total_cnt += cnt

            for dkey, cap_s, sp_s, d_sec, d_mod, sp_d, pfx_d, dfits in (
                ("a_to_b", ca, split_a, second_b, model_b, split_b, pfx_b, fits_ab),
                ("b_to_a", cb, split_b, second_a, model_a, split_a, pfx_a, fits_ba),
            ):
                for meth in ("ridge", "procrustes"):
                    mf = dfits[meth]
                    ma = acc[dkey][meth]
                    p_st = _apply_sec(cap_s[sp_s], mf["stitched"]["S"], mf["stitched"]["b"], d_sec, d_mod, sp_d, pfx_d, T_te)
                    p_b1 = _apply_sec(cap_s[0], mf["byp1"]["S"], mf["byp1"]["b"], d_sec, d_mod, sp_d, pfx_d, T_te)
                    p_b2 = _decode_from_backbone_exit(
                        d_mod, F.linear(cap_s[sp_s][:, -T_te:, :].float(), mf["byp2"]["S"], mf["byp2"]["b"])
                    )
                    ma["stitched"] += _batch_task_error(p_st, b, loss_kind, task)[0]
                    ma["byp1"] += _batch_task_error(p_b1, b, loss_kind, task)[0]
                    ma["byp2"] += _batch_task_error(p_b2, b, loss_kind, task)[0]
                    for pi, pf in enumerate(mf["perms"]):
                        p_pm = _apply_sec(cap_s[sp_s], pf["S"], pf["b"], d_sec, d_mod, sp_d, pfx_d, T_te)
                        ma["perms"][pi] += _batch_task_error(p_pm, b, loss_kind, task)[0]

        den = float(max(total_cnt, 1))
        intact_a = acc_ia / den
        intact_b = acc_ib / den
        mse_zero = acc_zero / den

        def _pack_dir(dkey: str, i_src: float, i_dst: float, s0: float | None) -> dict[str, Any]:
            out_d: dict[str, Any] = {}
            for meth in ("ridge", "procrustes"):
                ma = acc[dkey][meth]
                out_d[meth] = compute_bounded_stitch_metrics(
                    stitched_mse=ma["stitched"] / den,
                    byp1_mse=ma["byp1"] / den,
                    byp2_mse=ma["byp2"] / den,
                    intact_src_mse=i_src,
                    intact_dst_mse=i_dst,
                    mse_zero=mse_zero,
                    perm_metrics=[v / den for v in ma["perms"]],
                    step0_mse=s0,
                )
            return out_d

        return {
            "task": task_id,
            "split_a": int(split_a),
            "split_b": int(split_b),
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(n_cal),
            "n_test": int(n_test),
            "n_perm": int(n_perm),
            "intact_a": intact_a,
            "intact_b": intact_b,
            "mse_zero": mse_zero,
            "a_to_b": _pack_dir("a_to_b", intact_a, intact_b, step0_mse_ab),
            "b_to_a": _pack_dir("b_to_a", intact_b, intact_a, step0_mse_ba),
        }
    finally:
        if was_a:
            model_a.train()
        if was_b:
            model_b.train()


# ---------------------------------------------------------------------------
# 17A.5+ — FrozenMusicgenAttnSlice (Zero Text/MLP/CrossAttn + Pos Bug Fixed!)
# ---------------------------------------------------------------------------

class _ZeroMLPMusicgenLayer(nn.Module):
    """Pure self-attention MusicGen decoder layer with fc1/fc2/final_layer_norm & encoder_attn DELETED."""

    def __init__(self, src_layer: nn.Module):
        super().__init__()
        self.self_attn_layer_norm = copy.deepcopy(src_layer.self_attn_layer_norm)
        self.self_attn = copy.deepcopy(src_layer.self_attn)
        self.self_attn.is_causal = True
        self.self_attn.dropout = 0.0

    def forward(self, hidden_states: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        residual = hidden_states
        h = self.self_attn_layer_norm(hidden_states)
        attn_out, _ = self.self_attn(h, attention_mask=attention_mask, cache=None)
        return residual + attn_out


class FrozenMusicgenAttnSlice(nn.Module):
    """Pure-audio Attention-Only slice of ``facebook/musicgen-medium`` decoder.

    - Physically deletes ``fc1``, ``fc2``, ``final_layer_norm``, ``encoder_attn``,
      ``encoder_attn_layer_norm`` (zero MLP, zero text cross-attention!).
    - Fixes ``transformers 5.27.1``'s ``MusicgenDecoder`` ``inputs_embeds`` ``seq_len=1``
      bug by directly indexing ``embed_positions.weights[:T]`` (expanding if needed).
    - Passes an explicit 4D causal mask to every layer so causality holds identically
      in ``eager``, ``sdpa``, and ``BetaScalingContext``.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        embed_positions: nn.Module,
        hidden_dim: int,
        layer_indices: list[int],
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        add_pos_at_entry: bool = True,
    ):
        super().__init__()
        self.layers = layers
        self.embed_positions = embed_positions
        self.hidden_dim = int(hidden_dim)
        self.hidden_size = int(hidden_dim)
        self.layer_indices = [int(i) for i in layer_indices]
        self.n_layers = len(layers)
        self.num_layers = self.n_layers
        self.compute_dtype = compute_dtype
        self.mode = str(mode)
        self.shuffle_seed = int(shuffle_seed)
        self.add_pos_at_entry = bool(add_pos_at_entry)
        self.bidirectional = False
        self.zero_mlp = True

        if mode == "row_shuffle":
            self._apply_row_shuffle(shuffle_seed)
        elif mode != "pretrained":
            raise ValueError(f"Unsupported FrozenMusicgenAttnSlice mode: {mode!r}")

        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenMusicgenAttnSlice":
        return super().train(False)

    def _apply_row_shuffle(self, seed: int) -> None:
        shuffled = 0
        with torch.no_grad():
            for qname, mod in self.layers.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                digest = hashlib.sha256(f"musicgen_rs::{seed}::{qname}".encode()).digest()
                p_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(p_seed)
                perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[perm].contiguous()
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data[perm].contiguous()
                shuffled += 1
        if shuffled == 0:
            raise RuntimeError("FrozenMusicgenAttnSlice._apply_row_shuffle shuffled 0 Linear layers")

    @classmethod
    def from_musicgen_decoder(
        cls,
        decoder: nn.Module,
        start: int,
        end: int,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ) -> "FrozenMusicgenAttnSlice":
        all_layers = decoder.layers
        if not (0 <= start <= end < len(all_layers)):
            raise ValueError(f"Invalid MusicGen slice [{start}, {end}] for {len(all_layers)} layers")
        indices = list(range(start, end + 1))
        stripped = nn.ModuleList([_ZeroMLPMusicgenLayer(all_layers[i]) for i in indices])
        embed_pos = copy.deepcopy(decoder.embed_positions)
        hidden_dim = int(decoder.config.hidden_size)
        return cls(
            layers=stripped,
            embed_positions=embed_pos,
            hidden_dim=hidden_dim,
            layer_indices=indices,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            add_pos_at_entry=True,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "facebook/musicgen-medium",
        start: int = 8,
        end: int = 15,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        auto_select_slice: bool = False,
        slice_len: int = 8,
        probe_device: torch.device | str = "cpu",
    ) -> tuple["FrozenMusicgenAttnSlice", dict[str, Any] | None]:
        """Load ONLY the audio decoder of ``facebook/musicgen-medium``, immediately deleting
        text/audio encoders and all MLP + cross-attention parameters.
        """
        from transformers import MusicgenForConditionalGeneration

        full = MusicgenForConditionalGeneration.from_pretrained(repo_id, dtype=compute_dtype)
        # Immediately delete text_encoder, audio_encoder, enc_to_dec_proj so ZERO text params remain!
        for attr in ("text_encoder", "audio_encoder", "enc_to_dec_proj", "enc_to_proj"):
            if hasattr(full, attr):
                delattr(full, attr)
        decoder = full.decoder.model.decoder
        decoder.eval()
        probe_info: dict[str, Any] | None = None
        try:
            if auto_select_slice:
                probe = probe_musicgen_audio_heads(decoder, device=probe_device)
                win = select_circuit_slice(probe, slice_len=slice_len, min_frac=0.0, max_frac=0.95)
                start, end = int(win["start"]), int(win["end"])
                probe_info = {"probe": probe, "circuit_window": win}
            sl = cls.from_musicgen_decoder(
                decoder,
                start=start,
                end=end,
                compute_dtype=compute_dtype,
                mode=mode,
                shuffle_seed=shuffle_seed,
            )
            return sl, probe_info
        finally:
            del full, decoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenMusicgenAttnSlice":
        """Zero-copy inclusive slice ``[local_start, local_end]`` (avoids double-adding pos at midpoint)."""
        n = len(self.layers)
        if not (0 <= local_start <= local_end < n):
            raise ValueError(f"Invalid MusicGen sub_slice [{local_start}, {local_end}] for {n} layers")
        sub_layers = nn.ModuleList([self.layers[i] for i in range(local_start, local_end + 1)])
        return FrozenMusicgenAttnSlice(
            layers=sub_layers,
            embed_positions=self.embed_positions,
            hidden_dim=self.hidden_dim,
            layer_indices=self.layer_indices[local_start : local_end + 1],
            compute_dtype=self.compute_dtype,
            mode="pretrained",
            shuffle_seed=self.shuffle_seed,
            add_pos_at_entry=(self.add_pos_at_entry and local_start == 0),
        )

    def get_positional_embeddings(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Directly index ``embed_positions.weights[:T]`` (fixing HF 5.27.1 ``seq_len=1`` bug)."""
        if seq_len > int(self.embed_positions.weights.size(0)):
            self.embed_positions.make_weights(seq_len, self.hidden_dim)
        return self.embed_positions.weights[:seq_len].to(device=device, dtype=dtype).unsqueeze(0)

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        if D != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {D}")
        h = x.to(dtype=self.compute_dtype)
        if self.add_pos_at_entry:
            pos = self.get_positional_embeddings(T, device=h.device, dtype=h.dtype)
            h = h + pos

        # Explicit float 4D additive causal mask works cleanly in eager, sdpa, AND BetaScalingContext!
        causal_mask = _build_4d_causal_mask(B, T, h.dtype, h.device, sliding_window=None, boolean=False)
        for layer in self.layers:
            h = layer(h, attention_mask=causal_mask)
        return h.float()


@torch.no_grad()
def probe_musicgen_audio_heads(
    decoder: nn.Module,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 8,
    repeat_len: int = 24,
    seed: int = 17550,
) -> dict[str, Any]:
    """Pure 4-codebook repeating audio-token induction probe (ZERO text tokenizer!)."""
    dev = torch.device(device)
    cfg = decoder.config
    n_cb = int(getattr(cfg, "num_codebooks", 4))
    vocab_sz = int(getattr(cfg, "vocab_size", 2048))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    half_codes = torch.randint(0, max(2, vocab_sz - 1), (batch_size, n_cb, repeat_len), generator=gen)
    codes = torch.cat([half_codes, half_codes], dim=-1).reshape(batch_size * n_cb, 2 * repeat_len).to(dev)

    was_dev = next(decoder.parameters()).device
    decoder.to(dev).eval()
    try:
        with _EagerAttnCaptureContext(decoder) as cap:
            decoder(input_ids=codes, encoder_hidden_states=None, use_cache=False)
        attns = [cap.captured[i] for i in sorted(cap.captured.keys())]
    finally:
        if was_dev != dev:
            decoder.to(was_dev)

    idxs = list(range(len(decoder.layers)))
    return _scores_from_attn_list(attns, idxs, repeat_len=repeat_len, num_hidden_layers=len(decoder.layers))
