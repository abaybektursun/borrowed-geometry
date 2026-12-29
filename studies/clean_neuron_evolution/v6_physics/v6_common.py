"""Shared pure-FP32 / FP64 utilities, dependency-hashed caching, root-finding,
strict parsing, parity gates, and decision-rule statistics for V6-Exp1..Exp4.

All contracts follow Audit Gate 0 (Codex P0-1..P0-8 + Claude P0-1..P0-7):
- Pure FP32 forward/hook/grad math (`allow_tf32=False`, matmul precision `highest`)
- Strict FP64 KL, variance, energy, QR, bisection, and bootstrap reductions
- Full dependency-hashed atomic JSON caching (never silently reuses stale shards)
- Nonmonotone dense-scan + 60-step FP64 bisection returning explicit `status`
  in `{"matched", "exact_zero", "no_bracket_in_search"}` (never claiming proven
  unreachability from a finite search grid)
- Realistic startup parity gate (`max_abs_kl < 1e-6`, `rms_logit < 1e-5`,
  `max_abs_logit < 5e-5`)
- Exact two-sided McNemar, Wilson CI, paired bootstrap CI, and gap-free
  superiority / equivalence / `unresolved` classification
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


V6_COMMON_PATH = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# 1. Precision & Backend Hygiene
# ---------------------------------------------------------------------------

def enforce_pure_fp32_no_tf32() -> Dict[str, Any]:
    """Disable TF32 on matmul & cuDNN and set highest FP32 matmul precision."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    assert torch.backends.cuda.matmul.allow_tf32 is False, "allow_tf32 (matmul) failed to disable!"
    assert torch.backends.cudnn.allow_tf32 is False, "allow_tf32 (cudnn) failed to disable!"
    try:
        import transformers as _tf
        tf_version = str(getattr(_tf, "__version__", "unknown"))
    except Exception:
        tf_version = None
    return {
        "torch_version": str(torch.__version__),
        "transformers_version": tf_version,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "allow_fp16_reduced_precision_reduction": bool(
            getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False)
        ),
        "allow_bf16_reduced_precision_reduction": bool(
            getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False)
        ),
        "float32_matmul_precision": (
            str(torch.get_float32_matmul_precision())
            if hasattr(torch, "get_float32_matmul_precision")
            else "unknown"
        ),
        "device_name": (
            str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
        ),
    }


def get_core_scientific_helper_paths(extra_paths: Sequence[Union[str, Path]] = ()) -> List[Path]:
    """Return canonical transitive scientific helper paths for cache fingerprinting."""
    study_root = V6_COMMON_PATH.parents[1]
    base = [
        V6_COMMON_PATH,
        study_root / "lib" / "mlp_adapter.py",
        study_root / "lib" / "schema.py",
    ]
    out: List[Path] = []
    for p in list(base) + [Path(x).resolve() for x in extra_paths]:
        rp = p.resolve()
        if rp.exists() and rp not in out:
            out.append(rp)
    return out


def get_git_provenance(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Return git HEAD SHA and dirty status without crashing if outside git."""
    cwd = str(repo_root) if repo_root is not None else str(V6_COMMON_PATH.parents[2])
    out: Dict[str, Any] = {"git_commit": None, "git_dirty": None}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        out["git_commit"] = sha
        out["git_dirty"] = bool(len(status) > 0)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# 2. Dependency-Hashed Atomic Caching (Closes Bridge:477 Stale-Cache Bug)
# ---------------------------------------------------------------------------

def sha256_file(path: Union[str, Path]) -> str:
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json_obj(obj: Any) -> str:
    """Canonical sorted-key JSON SHA-256 hex digest."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_dependency_fingerprint(
    config: Dict[str, Any],
    dependency_files: Sequence[Union[str, Path]] = (),
    extra_hashes: Optional[Dict[str, str]] = None,
    include_v6_common: bool = True,
) -> Dict[str, Any]:
    """Compute full + 16-hex SHA-256 fingerprint across config, code, and inputs.

    Always hashes `v6_common.py` alongside caller-supplied entry scripts,
    tokenizer/template files, and frozen input artifacts so no stale cache entry
    can ever be silently reused after code or input changes.
    """
    file_hashes: Dict[str, str] = {}
    paths: List[Path] = []
    if include_v6_common:
        paths.append(V6_COMMON_PATH)
    for fp in dependency_files:
        p = Path(fp).resolve()
        if p not in paths:
            paths.append(p)
    for p in sorted(paths, key=lambda x: str(x)):
        if not p.exists():
            raise FileNotFoundError(f"Dependency file missing for fingerprint: {p}")
        file_hashes[p.name + "::" + sha256_file(p)[:8]] = sha256_file(p)

    payload = {
        "config": config,
        "file_hashes": file_hashes,
        "extra_hashes": dict(sorted((extra_hashes or {}).items())),
    }
    full_sha = sha256_json_obj(payload)
    return {
        "run_fingerprint": full_sha[:16],
        "run_fingerprint_full": full_sha,
        "file_hashes": file_hashes,
        "extra_hashes": dict(sorted((extra_hashes or {}).items())),
    }


def atomic_write_json(path: Union[str, Path], data: Any) -> Path:
    """Atomically serialize JSON to disk via temp sibling + `os.replace`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return p


def load_verified_cache(
    path: Union[str, Path],
    expected_fingerprint: str,
    expected_full: Optional[str] = None,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Load cached JSON shard ONLY if fingerprint matches strictly; fail loud on mismatch.

    Returns `None` if file does not exist or `force=True`.
    Raises `ValueError` if file exists with a mismatched `run_fingerprint` when
    not forcing — preventing silent attribution of stale outputs to new code/inputs.
    """
    p = Path(path)
    if force or not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Corrupt non-dict cache artifact at {p}")
    got_fp = data.get("run_fingerprint")
    if got_fp != expected_fingerprint:
        raise ValueError(
            f"Stale/mismatched cache at {p}: expected run_fingerprint={expected_fingerprint!r}, "
            f"found {got_fp!r}. Pass --force or use a fingerprint-keyed filename."
        )
    if expected_full is not None:
        got_full = data.get("run_fingerprint_full")
        if got_full is not None and got_full != expected_full:
            raise ValueError(
                f"Full fingerprint mismatch at {p}: expected {expected_full!r}, found {got_full!r}"
            )
    return data


# ---------------------------------------------------------------------------
# 3. Exact FP64 KL Divergence & Startup Parity Gate
# ---------------------------------------------------------------------------

def kl_div_from_logits_fp64(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact `KL(softmax(logits_p) || softmax(logits_q))` strictly in FP64.

    Accepts `[..., V]` tensors; returns `torch.float64` tensor of shape `[...]`
    clamped at `>= 0.0`. Chunked along flattened leading dimensions so `V = 100352`
    never spikes VRAM (`128 * 100352 * 8 B ≈ 103 MB` per tensor).
    """
    if logits_p.shape != logits_q.shape:
        raise ValueError(f"Logit shape mismatch: {logits_p.shape} vs {logits_q.shape}")
    lead_shape = logits_p.shape[:-1]
    vocab = logits_p.shape[-1]
    p_flat = logits_p.reshape(-1, vocab)
    q_flat = logits_q.reshape(-1, vocab)
    n = p_flat.shape[0]
    out = torch.empty(n, dtype=torch.float64, device=logits_p.device)
    for start in range(0, n, max(1, int(chunk_size))):
        end = min(n, start + max(1, int(chunk_size)))
        lp = F.log_softmax(p_flat[start:end].to(torch.float64), dim=-1)
        lq = F.log_softmax(q_flat[start:end].to(torch.float64), dim=-1)
        kl = torch.sum(torch.exp(lp) * (lp - lq), dim=-1)
        out[start:end] = kl.clamp_min(0.0)
    return out.reshape(lead_shape)


def assert_parity_gate(
    kl_a: Union[float, np.ndarray, torch.Tensor],
    kl_b: Union[float, np.ndarray, torch.Tensor],
    logits_a: Optional[torch.Tensor] = None,
    logits_b: Optional[torch.Tensor] = None,
    kl_tol: float = 1e-6,
    rms_logit_tol: float = 1e-5,
    max_logit_tol: float = 5e-5,
    label: str = "parity_gate",
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """Audit-Gate-0 startup parity gate (Claude P1-2: KL + RMS logit + max logit).

    At logit magnitudes ~16-32, 1 fp32 ULP is ~1.9e-6, so gating on
    `kl < 1e-6`, `rms_logit < 1e-5`, and `max_abs_logit < 5e-5` avoids spurious
    single-ULP rejections while catching any real padding/mask/suffix bug loudly.
    """
    a_np = np.asarray(kl_a.detach().cpu().numpy() if isinstance(kl_a, torch.Tensor) else kl_a, dtype=np.float64)
    b_np = np.asarray(kl_b.detach().cpu().numpy() if isinstance(kl_b, torch.Tensor) else kl_b, dtype=np.float64)
    max_abs_kl = float(np.max(np.abs(a_np - b_np))) if a_np.size > 0 else 0.0
    passed = math.isfinite(max_abs_kl) and (max_abs_kl < kl_tol)

    rms_logit = None
    max_logit = None
    if logits_a is not None and logits_b is not None:
        diff = (logits_a.detach().to(torch.float64) - logits_b.detach().to(torch.float64))
        rms_logit = float(torch.sqrt(torch.mean(diff * diff)).item())
        max_logit = float(torch.max(torch.abs(diff)).item())
        passed = passed and math.isfinite(rms_logit) and math.isfinite(max_logit)
        passed = passed and (rms_logit < rms_logit_tol) and (max_logit < max_logit_tol)

    report = {
        "label": label,
        "passed": bool(passed),
        "max_abs_kl_diff": max_abs_kl,
        "kl_tol": float(kl_tol),
        "rms_logit_diff": rms_logit,
        "rms_logit_tol": float(rms_logit_tol),
        "max_abs_logit_diff": max_logit,
        "max_logit_tol": float(max_logit_tol),
    }
    if raise_on_fail and not passed:
        raise AssertionError(f"Parity gate FAILED [{label}]: {json.dumps(report)}")
    return report


# ---------------------------------------------------------------------------
# 4. Exact Mezzadri (2007) Haar Orthogonal Matrices (FP64 QR + FP32 Check)
# ---------------------------------------------------------------------------

def generate_haar_orthogonal_fp64_to_fp32(
    dim: int,
    seed: int,
    device: Union[str, torch.device] = "cpu",
    ortho_tol_fp64: float = 1e-12,
    ortho_tol_fp32: float = 1e-5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Draw a Haar-distributed orthogonal matrix `Q in O(dim)` via FP64 Mezzadri QR.

    Always generates Gaussian entries deterministically on CPU (`torch.Generator`),
    runs QR in `torch.float64` (on `device` if CUDA, else CPU), corrects sign by
    `diag(R)`, validates BOTH `fp64` orthogonality (`< 1e-12`) AND cast-`fp32`
    orthogonality (`< 1e-5`, Codex P1-2).
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g_cpu = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    g = g_cpu.to(device=device, dtype=torch.float64)
    q64, r64 = torch.linalg.qr(g, mode="complete")
    diag_r = torch.diagonal(r64)
    signs = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
    q64 = q64 * signs.unsqueeze(0)

    eye64 = torch.eye(dim, dtype=torch.float64, device=device)
    err64 = float(torch.linalg.norm(q64.T @ q64 - eye64).item() / math.sqrt(dim))
    if not (math.isfinite(err64) and err64 < ortho_tol_fp64):
        raise AssertionError(
            f"Haar FP64 orthogonality gate failed (dim={dim}, seed={seed}): err64={err64:.3e}"
        )

    q32 = q64.to(torch.float32)
    del g, r64, q64, eye64
    eye32 = torch.eye(dim, dtype=torch.float32, device=device)
    err32 = float(torch.linalg.norm(q32.T @ q32 - eye32).item() / math.sqrt(dim))
    del eye32
    if not (math.isfinite(err32) and err32 < ortho_tol_fp32):
        raise AssertionError(
            f"Haar FP32 orthogonality gate failed (dim={dim}, seed={seed}): err32={err32:.3e}"
        )
    return q32, {"ortho_err_fp64": err64, "ortho_err_fp32": err32}


# ---------------------------------------------------------------------------
# 5. Nonmonotone Post-RMSNorm Root-Finding Contract (Codex P0-2)
# ---------------------------------------------------------------------------

def post_rmsnorm_write_sq_from_6scalars(
    yy: np.ndarray,
    yd: np.ndarray,
    dd: np.ndarray,
    uu: np.ndarray,
    uv: np.ndarray,
    vv: np.ndarray,
    scale: float,
    d_model: int,
    eps: float,
    is_identity_norm: bool = False,
) -> np.ndarray:
    """Exact per-token `||RMSNorm(y + s*dy) - RMSNorm(y)||_2^2` in FP64 from 6 scalars.

    Here:
      yy = ||y||_2^2, yd = <y, dy>, dd = ||dy||_2^2
      uu = ||gamma * y||_2^2, uv = <gamma * y, gamma * dy>, vv = ||gamma * dy||_2^2
    Valid ONLY for fixed `(y, dy)` (i.e. `output_scale` or fixed-support perturbation;
    NOT for nonlinear SwiGLU `weight_interp`, which must evaluate `d(alpha)` directly).
    """
    s = float(scale)
    if is_identity_norm:
        return np.maximum(0.0, (s * s) * np.asarray(dd, dtype=np.float64))
    yy64 = np.asarray(yy, dtype=np.float64)
    yd64 = np.asarray(yd, dtype=np.float64)
    dd64 = np.asarray(dd, dtype=np.float64)
    uu64 = np.asarray(uu, dtype=np.float64)
    uv64 = np.asarray(uv, dtype=np.float64)
    vv64 = np.asarray(vv, dtype=np.float64)

    inv_r0 = 1.0 / np.sqrt(yy64 / float(d_model) + float(eps))
    yy_s = np.maximum(0.0, yy64 + 2.0 * s * yd64 + (s * s) * dd64)
    inv_rs = 1.0 / np.sqrt(yy_s / float(d_model) + float(eps))

    # ||inv_rs * (g*y + s*g*dy) - inv_r0 * g*y||^2
    a = inv_rs - inv_r0
    b = s * inv_rs
    sq = (a * a) * uu64 + 2.0 * (a * b) * uv64 + (b * b) * vv64
    return np.maximum(0.0, sq)


def solve_scale_nonmonotone(
    eval_fn: Callable[[float], float],
    target: float,
    alpha_max: float = 16.0,
    n_bisect: int = 60,
    rel_tol: float = 1e-6,
    dense_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Codex P0-2 nonmonotone root-finding contract for Post-RMSNorm / nonlinear scales.

    1. Evaluates `eval_fn(alpha)` on a dense pre-scan grid covering `[0, alpha_max]`
       (extra dense on `[0, 2]` plus geometric steps up to `alpha_max`).
    2. Selects the **smallest positive crossing bracket** `[lo, hi]` where
       `f(lo) <= target <= f(hi)` (or `f(lo) >= target >= f(hi)`).
    3. Refines via `n_bisect` FP64 bisection steps.
    4. If NO crossing occurs on `[0, alpha_max]`, explicitly returns
       `status = "no_bracket_in_search"` (NEVER claiming proven unreachability!)
       along with `alpha_best = argmin |f(a) - target|` on the search grid.
    """
    tgt = float(target)
    if not math.isfinite(tgt) or tgt < 0.0:
        raise ValueError(f"Invalid target={tgt}")
    if tgt == 0.0:
        f0 = float(eval_fn(0.0))
        return {
            "scale": 0.0,
            "achieved": f0,
            "target": 0.0,
            "rel_err": 0.0 if f0 == 0.0 else float("inf"),
            "status": "exact_zero",
            "bracket": [0.0, 0.0],
            "grid_max_val": f0,
        }

    if dense_grid is None:
        g_small = np.linspace(0.0, 2.0, 81)
        g_tiny = np.geomspace(1e-5, 0.025, 20)
        if alpha_max > 2.0:
            g_big = np.geomspace(2.0, float(alpha_max), 48)[1:]
            grid = np.unique(np.concatenate([g_tiny, g_small, g_big]))
        else:
            grid = np.unique(np.concatenate([g_tiny, np.linspace(0.0, float(alpha_max), 81)]))
    else:
        grid = np.unique(np.asarray(dense_grid, dtype=np.float64))

    vals = np.array([float(eval_fn(float(a))) for a in grid], dtype=np.float64)
    grid_max_val = float(np.max(vals))

    # Find smallest positive crossing bracket
    lo_a: Optional[float] = None
    hi_a: Optional[float] = None
    f_lo: float = 0.0
    f_hi: float = 0.0
    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if (v0 <= tgt <= v1) or (v0 >= tgt >= v1):
            lo_a, hi_a = float(grid[i]), float(grid[i + 1])
            f_lo, f_hi = float(v0), float(v1)
            break

    if lo_a is None or hi_a is None:
        best_idx = int(np.argmin(np.abs(vals - tgt)))
        a_best = float(grid[best_idx])
        v_best = float(vals[best_idx])
        return {
            "scale": a_best,
            "achieved": v_best,
            "target": tgt,
            "rel_err": float(abs(v_best - tgt) / max(tgt, 1e-30)),
            "status": "no_bracket_in_search",
            "bracket": None,
            "grid_max_val": grid_max_val,
        }

    increasing = f_hi >= f_lo
    orig_bracket = [lo_a, hi_a]
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo_a + hi_a)
        f_mid = float(eval_fn(mid))
        if abs(f_mid - tgt) <= 1e-12 * max(tgt, 1e-30):
            lo_a = hi_a = mid
            break
        if increasing:
            if f_mid < tgt:
                lo_a = mid
            else:
                hi_a = mid
        else:
            if f_mid > tgt:
                lo_a = mid
            else:
                hi_a = mid

    a_sol = 0.5 * (lo_a + hi_a)
    v_sol = float(eval_fn(a_sol))
    rel_err = float(abs(v_sol - tgt) / max(tgt, 1e-30))
    status = "matched" if rel_err <= rel_tol else "bisect_tol_exceeded"
    return {
        "scale": float(a_sol),
        "achieved": float(v_sol),
        "target": tgt,
        "rel_err": rel_err,
        "status": status,
        "bracket": orig_bracket,
        "grid_max_val": grid_max_val,
    }


# ---------------------------------------------------------------------------
# 6. Statistical Inference & Decision-Rule Classifiers (Codex P0-7 + Claude P0-1)
# ---------------------------------------------------------------------------

def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts `(b, c)`."""
    b_i, c_i = int(b), int(c)
    n = b_i + c_i
    if n == 0:
        return 1.0
    k = min(b_i, c_i)
    # Sum_{j=0..k} C(n, j) / 2^n using log-gamma to avoid overflow at n=1319
    log_half = -n * math.log(2.0)
    tail = 0.0
    for j in range(k + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        tail += math.exp(log_comb + log_half)
    return float(min(1.0, 2.0 * tail))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 1.0)
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def paired_bootstrap_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
    equiv_margin: Optional[float] = None,
) -> Dict[str, Any]:
    """Paired bootstrap of `D = mean(vals_a - vals_b)` with 95% & 90% CIs + decision rule.

    Decision rule (Claude P0-1 / Codex P0-7):
      - `95% CI > 0` -> `"a_superior"`
      - `95% CI < 0` -> `"b_superior"`
      - `equiv_margin` given and `90% CI ⊂ [-equiv_margin, +equiv_margin]` -> `"equivalent"`
      - Otherwise -> `"unresolved"` (never silently forces equivalence or superiority!).
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape} vs {b.shape}")
    diff = a - b
    n = diff.size
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(diff[idx], axis=1)
    ci95 = [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))]
    ci90 = [float(np.quantile(boot_means, 0.05)), float(np.quantile(boot_means, 0.95))]
    point = float(np.mean(diff))

    if ci95[0] > 0.0:
        verdict = "a_superior"
    elif ci95[1] < 0.0:
        verdict = "b_superior"
    elif equiv_margin is not None and (ci90[0] >= -abs(equiv_margin) and ci90[1] <= abs(equiv_margin)):
        verdict = "equivalent"
    else:
        verdict = "unresolved"

    return {
        "n": int(n),
        "point_diff": point,
        "boot_se": float(np.std(boot_means, ddof=1)),
        "ci95": ci95,
        "ci90": ci90,
        "a_wins": int(np.sum(diff > 0.0)),
        "b_wins": int(np.sum(diff < 0.0)),
        "ties": int(np.sum(diff == 0.0)),
        "equiv_margin": equiv_margin,
        "verdict": verdict,
    }


def classify_write_match_gate(
    achieved_write: float,
    target_write: float,
    lo: float = 0.97,
    hi: float = 1.03,
) -> Dict[str, Any]:
    """Audit Gate 0 write-match validity gate with explicit `does_not_count` branch."""
    if target_write <= 0.0 or not (math.isfinite(achieved_write) and math.isfinite(target_write)):
        return {
            "ratio": None,
            "valid": False,
            "status": "invalid_target_does_not_count",
        }
    ratio = float(achieved_write / target_write)
    valid = (lo <= ratio <= hi)
    return {
        "ratio": ratio,
        "valid": bool(valid),
        "status": "valid" if valid else "write_match_miss_does_not_count",
        "bounds": [float(lo), float(hi)],
    }


# ---------------------------------------------------------------------------
# 7. Strict Audit-Gate-0 GSM8K Parser (Plain + Markdown Diagnostic, Exact Int)
# ---------------------------------------------------------------------------

def _extract_all_boxed(text: str) -> List[str]:
    out: List[str] = []
    idx = 0
    marker = "\\boxed{"
    n = len(text)
    while idx < n:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        j = start
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out.append(text[start : j - 1])
            idx = j
        else:
            break
    return out


def parse_answer_candidate_numeric(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = re.sub(r"<\|[^|\n]+\|>", "", str(raw)).strip()
    if not s:
        return None
    boxed = _extract_all_boxed(s)
    if boxed:
        s = boxed[-1].strip()
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.strip().strip("\"'`$*").rstrip(".,;:!?").strip("\"'`$*").strip()
    if not s:
        return None
    if "=" in s:
        rhs_val = parse_answer_candidate_numeric(s.split("=")[-1].strip())
        if rhs_val is not None:
            return rhs_val
    s_clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s_clean = s_clean.replace("$", "").replace("\\%", "").replace("%", "").strip()
    s_clean = s_clean.rstrip(".,;:!?").strip("\"'`$* ").strip()
    frac_m = re.fullmatch(r"([-+]?)\s*\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", s_clean)
    if frac_m:
        sign = -1.0 if frac_m.group(1) == "-" else 1.0
        num = parse_answer_candidate_numeric(frac_m.group(2))
        den = parse_answer_candidate_numeric(frac_m.group(3))
        if num is not None and den is not None and abs(den) > 1e-12:
            val = sign * num / den
            return val if math.isfinite(val) else None
        return None
    simple_frac = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)", s_clean)
    if simple_frac:
        den = float(simple_frac.group(2))
        if abs(den) > 1e-12:
            val = float(simple_frac.group(1)) / den
            return val if math.isfinite(val) else None
        return None
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", s_clean):
        val = float(s_clean)
        return val if math.isfinite(val) else None
    nums = re.findall(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_.])", s_clean)
    if len(nums) == 1:
        val = float(nums[0])
        return val if math.isfinite(val) else None
    return None


def _normalize_numeric_for_equality(val: Any) -> Tuple[Optional[int], Optional[float]]:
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
        return (int(val), val) if val.is_integer() else (None, val)
    if isinstance(val, str):
        s = re.sub(r"<\|[^|\n]+\|>", "", val).strip()
        if not s:
            return None, None
        s_clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.strip("\"'`$*")).replace("$", "").strip()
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
        return (int(parsed), parsed) if parsed.is_integer() else (None, parsed)
    return None, None


def is_numeric_equal(
    pred: Optional[Any],
    gold: Optional[Any],
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> bool:
    """Exact arbitrary-precision integer equality when both are integers; float close otherwise."""
    p_int, p_flt = _normalize_numeric_for_equality(pred)
    g_int, g_flt = _normalize_numeric_for_equality(gold)
    if p_int is not None and g_int is not None:
        return p_int == g_int
    if p_flt is None or g_flt is None or not (math.isfinite(p_flt) and math.isfinite(g_flt)):
        return False
    return math.isclose(p_flt, g_flt, rel_tol=rel_tol, abs_tol=abs_tol)


def extract_gsm8k_gold(answer_text: str) -> float:
    hash_matches = re.findall(r"####\s*([^\n]+)", str(answer_text))
    if not hash_matches:
        raise ValueError(f"GSM8K gold answer missing '####': {answer_text!r}")
    val = parse_answer_candidate_numeric(hash_matches[-1])
    if val is None:
        raise ValueError(f"Unable to parse GSM8K gold answer {hash_matches[-1]!r}")
    return float(val)


def parse_gsm8k_completion(raw_text: str) -> Dict[str, Any]:
    """Strict Audit-Gate-0 parser (NO blind last-number fallback) + markdown diagnostic."""
    clean_text = re.sub(r"<\|[^|\n]+\|>", "", str(raw_text or ""))

    def _parse_with_pattern(ans_regex: str, source_tag: str) -> Optional[Dict[str, Any]]:
        lines = [m.strip() for m in re.findall(ans_regex, clean_text) if m.strip()]
        if not lines:
            return None
        valid = [v for v in (parse_answer_candidate_numeric(ln) for ln in lines) if v is not None]
        if valid:
            return {
                "pred": float(valid[-1]),
                "pred_first": float(valid[0]),
                "pred_last": float(valid[-1]),
                "parse_source": source_tag,
                "first_vs_last_answer_agree": bool(is_numeric_equal(valid[0], valid[-1])),
                "n_matches": int(len(valid)),
                "n_answer_lines": int(len(lines)),
            }
        return {
            "pred": None,
            "pred_first": None,
            "pred_last": None,
            "parse_source": f"{source_tag}_unparseable",
            "first_vs_last_answer_agree": None,
            "n_matches": 0,
            "n_answer_lines": int(len(lines)),
        }

    # Strict primary: plain `Answer: ...` line
    strict = _parse_with_pattern(r"(?im)^\s*Answer\s*:\s*(.+)$", "answer_line")
    if strict is None:
        boxed = _extract_all_boxed(clean_text)
        valid_b = [v for v in (parse_answer_candidate_numeric(c) for c in boxed) if v is not None]
        if valid_b:
            strict = {
                "pred": float(valid_b[-1]),
                "pred_first": float(valid_b[0]),
                "pred_last": float(valid_b[-1]),
                "parse_source": "boxed_fallback",
                "first_vs_last_answer_agree": bool(is_numeric_equal(valid_b[0], valid_b[-1])),
                "n_matches": int(len(valid_b)),
                "n_answer_lines": 0,
            }
        else:
            hc = re.findall(r"####\s*([^\n]+)", clean_text)
            valid_h = [v for v in (parse_answer_candidate_numeric(c) for c in hc) if v is not None]
            if valid_h:
                strict = {
                    "pred": float(valid_h[-1]),
                    "pred_first": float(valid_h[0]),
                    "pred_last": float(valid_h[-1]),
                    "parse_source": "hash_fallback",
                    "first_vs_last_answer_agree": bool(is_numeric_equal(valid_h[0], valid_h[-1])),
                    "n_matches": int(len(valid_h)),
                    "n_answer_lines": 0,
                }
            else:
                strict = {
                    "pred": None,
                    "pred_first": None,
                    "pred_last": None,
                    "parse_source": "none",
                    "first_vs_last_answer_agree": None,
                    "n_matches": 0,
                    "n_answer_lines": 0,
                }

    # Markdown-tolerant diagnostic (`**Answer:** 42` or `**Answer**: 42`)
    md = _parse_with_pattern(r"(?im)^\s*(?:\*{1,2}|_{1,2})?\s*Answer\s*(?:\*{1,2}|_{1,2})?\s*:\s*(?:\*{1,2}|_{1,2})?\s*(.+)$", "markdown_answer_line")
    strict["pred_markdown_diag"] = (
        md["pred"] if (md is not None and md["pred"] is not None) else strict["pred"]
    )
    strict["markdown_parse_source"] = (
        md["parse_source"] if (md is not None and md["pred"] is not None) else strict["parse_source"]
    )
    return strict
