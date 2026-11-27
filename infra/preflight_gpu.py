#!/usr/bin/env python3
"""Gate 2.5 Live-Container GPU Preflight CLI (zero non-stdlib startup dependencies).

Designed to run in <20s on a fresh Colab Ultra or Vast.ai VM BEFORE downloading
multi-GB HuggingFace weights, catching container ABI mismatches, old PyTorch versions,
uncapped OpenBLAS threads, low disk space, slow ingress hosts, and synthetic CUDA/bf16
smoke failures up front.

Examples:
  # Local CPU / offline sanity check on laptop:
  python3 infra/preflight_gpu.py --local-check --json

  # Full remote GPU preflight before downloading 60 GB weights:
  python3 infra/preflight_gpu.py \
      --min-vram-gb 75 --min-disk-gb 120 --min-torch 2.6.0 --fix-torchvision \
      --bench-hf-url https://huggingface.co/NousResearch/Meta-Llama-3.1-8B/resolve/main/tokenizer.json \
      --min-mbps 500 \
      --dryrun-cmd "python3 -m studies.keygraft.run_v4_exp12 --dryrun-synthetic --device cuda --dtype bfloat16" \
      --report preflight_report.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

DEFAULT_BLAS_THREADS = 8
DEFAULT_MIN_TORCH = "2.6.0"
DEFAULT_BENCH_MB = 16.0
DEFAULT_BENCH_TIMEOUT_S = 60.0
DEFAULT_DRYRUN_TIMEOUT_S = 180.0

_BLAS_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)

_ABI_ERROR_MARKERS = (
    "torchvision::nms",
    "torchaudio",
    "operator torchvision::",
    "undefined symbol",
    "symbol not found",
    "cannot open shared object",
    "abi",
)

_TRANSFORMERS_PROBE_CODE = (
    "import transformers; "
    "from transformers import AutoConfig, AutoModelForCausalLM; "
    "print(transformers.__version__)"
)


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_version_tuple(version_str: str) -> tuple[int, int, int]:
    """Parse leading numeric semver components (e.g. '2.6.0+cu124' -> (2, 6, 0))."""
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(version_str or ""))
    if not m:
        raise ValueError(f"Unparseable version string: {version_str!r}")
    major = int(m.group(1))
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    return (major, minor, patch)


def enforce_blas_env(blas_threads: int = DEFAULT_BLAS_THREADS) -> dict[str, str]:
    """Export BLAS/OpenMP thread caps into `os.environ` before importing numerical libs."""
    if blas_threads < 1:
        raise ValueError(f"blas_threads must be >= 1, got {blas_threads}")
    val = str(int(blas_threads))
    applied: dict[str, str] = {}
    for key in _BLAS_ENV_KEYS:
        os.environ[key] = val
        applied[key] = val
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return applied


def is_torchvision_abi_error(text: str) -> bool:
    """Detect `torchvision::nms` / `torchaudio` C++ ABI mismatch tracebacks."""
    low = (text or "").lower()
    if "torchvision::nms" in low or "operator torchvision::" in low:
        return True
    has_pkg = ("torchvision" in low) or ("torchaudio" in low)
    if not has_pkg:
        return False
    return any(marker in low for marker in _ABI_ERROR_MARKERS) or ("does not exist" in low)


def check_disk_space(work_dir: str | pathlib.Path, *, min_disk_gb: float = 0.0) -> dict[str, Any]:
    """Check free disk space on `work_dir`."""
    p = pathlib.Path(work_dir).expanduser()
    target = p if p.exists() else p.parent
    if not target.exists():
        return {
            "ok": False,
            "path": str(p),
            "error": f"Work directory does not exist: {p}",
            "min_disk_gb": float(min_disk_gb),
        }
    usage = shutil.disk_usage(target)
    total_gb = round(usage.total / (1024**3), 2)
    used_gb = round(usage.used / (1024**3), 2)
    free_gb = round(usage.free / (1024**3), 2)
    ok = (min_disk_gb <= 0.0) or (free_gb >= float(min_disk_gb))
    res: dict[str, Any] = {
        "ok": ok,
        "path": str(target.resolve()),
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "min_disk_gb": float(min_disk_gb),
    }
    if not ok:
        res["error"] = f"Insufficient disk space: {free_gb:.2f} GB free < required {min_disk_gb:.2f} GB"
    return res


def check_torch_and_cuda(
    *,
    min_vram_gb: float = 0.0,
    min_torch: str = DEFAULT_MIN_TORCH,
    strict_torch: bool = False,
    local_check: bool = False,
) -> dict[str, Any]:
    """Check `torch`, PyTorch version, CUDA availability, and GPU VRAM."""
    warnings: list[str] = []
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        if local_check:
            warnings.append(f"torch not installed in --local-check mode ({type(exc).__name__}: {exc})")
            return {
                "ok": True,
                "installed": False,
                "cuda_available": False,
                "cuda_skipped": True,
                "warnings": warnings,
            }
        return {
            "ok": False,
            "installed": False,
            "cuda_available": False,
            "error": f"Failed to import torch: {type(exc).__name__}: {exc}",
            "warnings": warnings,
        }

    torch_ver = str(getattr(torch, "__version__", "0.0.0"))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    version_ok = True
    if min_torch:
        try:
            version_ok = parse_version_tuple(torch_ver) >= parse_version_tuple(min_torch)
        except ValueError as exc:
            version_ok = False
            warnings.append(str(exc))
    if not version_ok:
        warnings.append(
            f"PyTorch {torch_ver} is older than recommended --min-torch {min_torch} "
            "(PyTorch <2.6 lacks kwargs such as randn_like(..., generator=))."
        )

    cuda_avail = bool(torch.cuda.is_available())
    gpus: list[dict[str, Any]] = []
    if cuda_avail:
        count = int(torch.cuda.device_count())
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = round(float(props.total_memory) / (1024**3), 2)
            gpus.append(
                {
                    "index": idx,
                    "name": str(props.name),
                    "vram_gb": vram_gb,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )

    errors: list[str] = []
    if strict_torch and not version_ok:
        errors.append(f"PyTorch {torch_ver} < --min-torch {min_torch}")

    if not local_check:
        if not cuda_avail:
            errors.append("CUDA is not available (torch.cuda.is_available() == False)")
        elif min_vram_gb > 0.0:
            max_vram = max((g["vram_gb"] for g in gpus), default=0.0)
            if max_vram < float(min_vram_gb):
                errors.append(
                    f"GPU VRAM {max_vram:.2f} GB < required --min-vram-gb {min_vram_gb:.2f} GB"
                )

    result: dict[str, Any] = {
        "ok": len(errors) == 0,
        "installed": True,
        "torch_version": torch_ver,
        "torch_cuda_version": cuda_ver,
        "min_torch": min_torch,
        "torch_version_ok": version_ok,
        "cuda_available": cuda_avail,
        "cuda_skipped": bool(local_check and not cuda_avail),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "primary_gpu_name": gpus[0]["name"] if gpus else None,
        "primary_vram_gb": gpus[0]["vram_gb"] if gpus else 0.0,
        "min_vram_gb": float(min_vram_gb),
        "warnings": warnings,
    }
    if errors:
        result["error"] = "; ".join(errors)
    return result


def _run_transformers_probe(env: dict[str, str], timeout_s: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _TRANSFORMERS_PROBE_CODE],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
        check=False,
    )


def _uninstall_torchvision_torchaudio(env: dict[str, str], timeout_s: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio"],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
        check=False,
    )


def check_transformers(
    *,
    fix_torchvision: bool = False,
    local_check: bool = False,
    require_transformers: bool = False,
    probe_fn=_run_transformers_probe,
    uninstall_fn=_uninstall_torchvision_torchaudio,
) -> dict[str, Any]:
    """Verify `import transformers; from transformers import AutoConfig, AutoModelForCausalLM`.

    Uses a clean child subprocess so post-uninstall re-verification cannot be poisoned
    by stale `sys.modules` entries.
    """
    env = os.environ.copy()
    proc = probe_fn(env)
    if proc.returncode == 0:
        ver = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "unknown"
        return {
            "ok": True,
            "installed": True,
            "version": ver,
            "abi_error_detected": False,
            "fix_attempted": False,
            "fix_succeeded": False,
        }

    combined = f"{proc.stderr or ''}\n{proc.stdout or ''}".strip()
    missing_pkg = "modulenotfounderror: no module named 'transformers'" in combined.lower()
    if missing_pkg and local_check and not require_transformers:
        return {
            "ok": True,
            "installed": False,
            "version": None,
            "abi_error_detected": False,
            "fix_attempted": False,
            "fix_succeeded": False,
            "warnings": ["transformers not installed (allowed in --local-check mode without --require-transformers)."],
        }

    abi_err = is_torchvision_abi_error(combined)
    if abi_err and fix_torchvision:
        un_proc = uninstall_fn(env)
        re_proc = probe_fn(env)
        if re_proc.returncode == 0:
            ver = (re_proc.stdout or "").strip().splitlines()[-1] if (re_proc.stdout or "").strip() else "unknown"
            return {
                "ok": True,
                "installed": True,
                "version": ver,
                "abi_error_detected": True,
                "fix_attempted": True,
                "fix_succeeded": True,
                "uninstall_returncode": un_proc.returncode,
                "warnings": [
                    "Detected torchvision/torchaudio ABI mismatch; auto-uninstalled torchvision & torchaudio and verified clean transformers import."
                ],
            }
        re_err = f"{re_proc.stderr or ''}\n{re_proc.stdout or ''}".strip()
        return {
            "ok": False,
            "installed": True,
            "version": None,
            "abi_error_detected": True,
            "fix_attempted": True,
            "fix_succeeded": False,
            "uninstall_returncode": un_proc.returncode,
            "error": f"transformers import still failed after pip uninstall torchvision torchaudio: {re_err[-1000:]}",
        }

    hint = (
        " (re-run with --fix-torchvision or run `pip uninstall -y torchvision torchaudio`)"
        if abi_err
        else ""
    )
    return {
        "ok": False,
        "installed": not missing_pkg,
        "version": None,
        "abi_error_detected": abi_err,
        "fix_attempted": False,
        "fix_succeeded": False,
        "error": f"transformers import failed{hint}: {combined[-1000:]}",
    }


def _pkg_info(module_name: str, dist_name: str | None = None) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return {"available": False, "version": None}
    version: str | None = None
    for candidate in (dist_name or module_name, module_name.replace("_", "-")):
        try:
            version = importlib.metadata.version(candidate)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"available": True, "version": version}


def check_hf_accelerators() -> dict[str, Any]:
    """Check `hf_xet` (primary in huggingface_hub >= 1.x) and legacy `hf_transfer` availability."""
    hf_xet = _pkg_info("hf_xet", "hf-xet")
    hf_transfer = _pkg_info("hf_transfer", "hf-transfer")
    hf_xet_hp_env = os.environ.get("HF_XET_HIGH_PERFORMANCE")
    hf_transfer_env = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
    warnings: list[str] = []
    if not hf_xet["available"] and not hf_transfer["available"]:
        warnings.append(
            "Neither hf_xet nor hf_transfer is installed; large HuggingFace model pulls may be bandwidth-limited."
        )
    elif hf_xet["available"] and hf_xet_hp_env not in ("1", "true", "TRUE"):
        warnings.append(
            "hf_xet is installed; export HF_XET_HIGH_PERFORMANCE=1 to unlock multi-Gbps Xet transfers."
        )
    elif (not hf_xet["available"]) and hf_transfer["available"] and hf_transfer_env not in ("1", "true", "TRUE"):
        warnings.append("hf_transfer is installed; export HF_HUB_ENABLE_HF_TRANSFER=1 to activate it.")
    return {
        "ok": True,
        "hf_xet": hf_xet,
        "hf_transfer": hf_transfer,
        "HF_XET_HIGH_PERFORMANCE": hf_xet_hp_env,
        "HF_HUB_ENABLE_HF_TRANSFER": hf_transfer_env,
        "warnings": warnings,
    }


def benchmark_hf_ingress(
    url: str,
    *,
    target_mb: float = DEFAULT_BENCH_MB,
    min_mbps: float = 0.0,
    timeout_s: float = DEFAULT_BENCH_TIMEOUT_S,
    urlopen_fn=urllib.request.urlopen,
) -> dict[str, Any]:
    """Download a ranged 10-20 MB slice from `url` to measure real host ingress speed."""
    if target_mb <= 0:
        raise ValueError(f"target_mb must be > 0, got {target_mb}")
    target_bytes = int(target_mb * 1024 * 1024)
    headers = {
        "Range": f"bytes=0-{target_bytes - 1}",
        "User-Agent": "interp-research-preflight-gpu/1.0",
    }
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and "huggingface.co" in url.lower():
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    bytes_read = 0
    t0 = time.monotonic()
    try:
        with urlopen_fn(req, timeout=timeout_s) as resp:
            while bytes_read < target_bytes:
                chunk = resp.read(min(256 * 1024, target_bytes - bytes_read))
                if not chunk:
                    break
                bytes_read += len(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "skipped": False,
            "url": url,
            "target_mb": float(target_mb),
            "bytes_read": bytes_read,
            "min_mbps": float(min_mbps),
            "error": f"HF ingress benchmark failed: {type(exc).__name__}: {exc}",
        }

    elapsed_s = max(time.monotonic() - t0, 1e-6)
    mbps = round((bytes_read * 8.0) / (elapsed_s * 1e6), 2)
    mb_per_s = round(bytes_read / (elapsed_s * 1e6), 2)
    ok = (bytes_read > 0) and ((min_mbps <= 0.0) or (mbps >= float(min_mbps)))
    res: dict[str, Any] = {
        "ok": ok,
        "skipped": False,
        "url": url,
        "target_mb": float(target_mb),
        "bytes_read": bytes_read,
        "elapsed_sec": round(elapsed_s, 3),
        "mbps": mbps,
        "mb_per_sec": mb_per_s,
        "min_mbps": float(min_mbps),
    }
    if bytes_read == 0:
        res["error"] = "Ingress benchmark downloaded 0 bytes"
    elif not ok:
        res["error"] = f"Slow ingress: {mbps:.1f} Mbps < required --min-mbps {min_mbps:.1f} Mbps"
    return res


def run_dryrun_hook(
    cmd: str,
    *,
    work_dir: str | pathlib.Path = ".",
    timeout_s: float = DEFAULT_DRYRUN_TIMEOUT_S,
) -> dict[str, Any]:
    """Execute a container-local smoke command (e.g. `--dryrun-synthetic --device cuda --dtype bfloat16`)."""
    t0 = time.monotonic()
    env = os.environ.copy()
    shell_bin = "/bin/bash" if os.path.isfile("/bin/bash") else "/bin/sh"
    try:
        proc = subprocess.run(
            [shell_bin, "-c", cmd],
            cwd=str(pathlib.Path(work_dir).expanduser()),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.monotonic() - t0, 3)
        return {
            "ok": False,
            "cmd": cmd,
            "returncode": -1,
            "elapsed_sec": elapsed_s,
            "error": f"dryrun-cmd timed out after {timeout_s}s",
            "stdout_tail": (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
        }

    elapsed_s = round(time.monotonic() - t0, 3)
    ok = proc.returncode == 0
    res: dict[str, Any] = {
        "ok": ok,
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "elapsed_sec": elapsed_s,
        "stdout_tail": (proc.stdout or "")[-1500:],
        "stderr_tail": (proc.stderr or "")[-1500:],
    }
    if not ok:
        res["error"] = f"dryrun-cmd exited with code {proc.returncode}"
    return res


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def run_preflight(
    *,
    blas_threads: int = DEFAULT_BLAS_THREADS,
    work_dir: str | pathlib.Path = ".",
    min_vram_gb: float = 0.0,
    min_torch: str = DEFAULT_MIN_TORCH,
    strict_torch: bool = False,
    min_disk_gb: float = 0.0,
    fix_torchvision: bool = False,
    skip_transformers: bool = False,
    require_transformers: bool = False,
    bench_hf_url: str | None = None,
    bench_mb: float = DEFAULT_BENCH_MB,
    bench_timeout: float = DEFAULT_BENCH_TIMEOUT_S,
    min_mbps: float = 0.0,
    dryrun_cmd: str | None = None,
    dryrun_timeout: float = DEFAULT_DRYRUN_TIMEOUT_S,
    local_check: bool = False,
    report_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run all Gate 2.5 live-container preflight checks and return a structured report."""
    t0 = time.monotonic()
    applied_env = enforce_blas_env(blas_threads)

    checks: dict[str, Any] = {}
    warnings: list[str] = []
    failures: list[str] = []

    checks["disk"] = check_disk_space(work_dir, min_disk_gb=min_disk_gb)
    checks["torch_cuda"] = check_torch_and_cuda(
        min_vram_gb=min_vram_gb,
        min_torch=min_torch,
        strict_torch=strict_torch,
        local_check=local_check,
    )
    if skip_transformers:
        checks["transformers"] = {"ok": True, "skipped": True}
    else:
        checks["transformers"] = check_transformers(
            fix_torchvision=fix_torchvision,
            local_check=local_check,
            require_transformers=require_transformers,
        )

    checks["hf_accelerators"] = check_hf_accelerators()

    if bench_hf_url and not local_check:
        checks["hf_ingress"] = benchmark_hf_ingress(
            bench_hf_url,
            target_mb=bench_mb,
            min_mbps=min_mbps,
            timeout_s=bench_timeout,
        )
    else:
        reason = "skipped in --local-check mode" if (bench_hf_url and local_check) else "no --bench-hf-url provided"
        checks["hf_ingress"] = {"ok": True, "skipped": True, "reason": reason}

    if dryrun_cmd:
        checks["dryrun"] = run_dryrun_hook(dryrun_cmd, work_dir=work_dir, timeout_s=dryrun_timeout)
    else:
        checks["dryrun"] = {"ok": True, "skipped": True}

    for name, res in checks.items():
        for w in res.get("warnings", []):
            warnings.append(f"[{name}] {w}")
        if not res.get("ok", False):
            failures.append(f"[{name}] {res.get('error', 'failed')}")

    report: dict[str, Any] = {
        "ok": len(failures) == 0,
        "mode": "local_check" if local_check else "gpu_preflight",
        "utc": _utc_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count() or 0,
        },
        "env_enforced": applied_env,
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
    }

    if report_path is not None:
        rp = _atomic_write_json(pathlib.Path(report_path), report)
        report["report_path"] = str(rp)

    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preflight_gpu",
        description="Gate 2.5 Live-Container GPU Preflight (stdlib-only startup, <20s before weight download).",
    )
    p.add_argument("--blas-threads", type=int, default=DEFAULT_BLAS_THREADS, help="Thread cap for OPENBLAS/OMP/MKL (default: 8)")
    p.add_argument("--work-dir", default=".", help="Directory checked for free disk space and used as cwd for --dryrun-cmd")
    p.add_argument("--min-vram-gb", type=float, default=0.0, help="Fail if primary GPU VRAM is below this GB threshold")
    p.add_argument("--min-torch", default=DEFAULT_MIN_TORCH, help="Minimum recommended PyTorch version (default: 2.6.0)")
    p.add_argument("--strict-torch", action="store_true", help="Fail (instead of warning) if PyTorch < --min-torch")
    p.add_argument("--min-disk-gb", type=float, default=0.0, help="Fail if free disk space on --work-dir is below this GB threshold")
    p.add_argument(
        "--fix-torchvision",
        action="store_true",
        help="Auto-uninstall torchvision & torchaudio if a torchvision::nms / torchaudio ABI error breaks transformers import",
    )
    p.add_argument("--skip-transformers", action="store_true", help="Skip transformers AutoConfig/AutoModelForCausalLM check")
    p.add_argument("--require-transformers", action="store_true", help="Require transformers even in --local-check mode")
    p.add_argument("--bench-hf-url", default=None, help="Optional URL for 10-20 MB ranged GET ingress benchmark")
    p.add_argument("--bench-mb", type=float, default=DEFAULT_BENCH_MB, help="MB to fetch during --bench-hf-url (default: 16)")
    p.add_argument("--bench-timeout", type=float, default=DEFAULT_BENCH_TIMEOUT_S, help="Timeout seconds for ingress benchmark")
    p.add_argument("--min-mbps", type=float, default=0.0, help="Fail if --bench-hf-url throughput is below this Mbps threshold")
    p.add_argument("--dryrun-cmd", default=None, help="Shell command for synthetic CUDA/bf16 smoke verification")
    p.add_argument("--dryrun-timeout", type=float, default=DEFAULT_DRYRUN_TIMEOUT_S, help="Timeout seconds for --dryrun-cmd")
    p.add_argument("--local-check", action="store_true", help="Offline CPU check mode (skips CUDA requirement and network benchmark)")
    p.add_argument("--report", "--report-path", dest="report_path", default=None, help="Write JSON report atomically to this path")
    p.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_preflight(
        blas_threads=args.blas_threads,
        work_dir=args.work_dir,
        min_vram_gb=args.min_vram_gb,
        min_torch=args.min_torch,
        strict_torch=args.strict_torch,
        min_disk_gb=args.min_disk_gb,
        fix_torchvision=args.fix_torchvision,
        skip_transformers=args.skip_transformers,
        require_transformers=args.require_transformers,
        bench_hf_url=args.bench_hf_url,
        bench_mb=args.bench_mb,
        bench_timeout=args.bench_timeout,
        min_mbps=args.min_mbps,
        dryrun_cmd=args.dryrun_cmd,
        dryrun_timeout=args.dryrun_timeout,
        local_check=args.local_check,
        report_path=args.report_path,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        tc = report["checks"]["torch_cuda"]
        dk = report["checks"]["disk"]
        print(
            f"[preflight_gpu] {status} ({report['mode']}, {report['elapsed_sec']:.2f}s) "
            f"torch={tc.get('torch_version', 'missing')} cuda={tc.get('cuda_available')} "
            f"gpu={tc.get('primary_gpu_name') or 'none'} ({tc.get('primary_vram_gb', 0)} GB) "
            f"disk_free={dk.get('free_gb', '?')} GB "
            f"blas_threads={report['env_enforced']['OPENBLAS_NUM_THREADS']}"
        )
        for w in report["warnings"]:
            print(f"  WARN: {w}", file=sys.stderr)
        for f in report["failures"]:
            print(f"  FAIL: {f}", file=sys.stderr)
        if report.get("report_path"):
            print(f"  report: {report['report_path']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
