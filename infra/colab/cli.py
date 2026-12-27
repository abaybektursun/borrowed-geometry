"""CLI for Google Colab compute infrastructure (`cb`).

Subcommands:
  cb usage
  cb run (-m <module> [-- <args...>] | --cmd "<shell>") [options]
  cb session up|exec|ssh|status|stop|reap ...
  cb ls
  cb status <job_id_or_session>
  cb logs <job_id> [-n N]
  cb get <job_id>
  cb kill <job_id_or_session> [--force]
  cb audit [--reap]
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import pathlib
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Callable, Sequence

from infra.colab.config import (
    ACCELERATORS,
    DEFAULT_HOURS,
    DEFAULT_IDLE_MIN,
    RUNS_DIR,
    SESSIONS_DIR,
    SMOKE_MAX_CU,
    SMOKE_MAX_HOURS,
    SMOKE_MAX_MINUTES,
    STATE_DIR,
    estimate_cu,
    select_accelerators,
    should_use_high_mem,
    validate_accelerator_list,
)
from infra.colab.driver import ColabDriver, ColabQuotaError, ColabTimeoutError, LiveSession
from infra.colab.liveness import (
    WORKING_STATES,
    classify_heartbeats,
    compute_cu_spend,
    find_orphans,
    parse_dmon,
    parse_jsonl,
    runway_table,
)
from infra.colab.session_server import (
    DEFAULT_EXEC_TOUCH_TIMEOUT_S,
    DEFAULT_KERNEL_KEEPALIVE_S,
    DEFAULT_SSH_TIMEOUT_S,
    _accepts_kwarg,
    is_dead_runtime_result,
    list_session_records,
    read_endpoint_from_state,
    session_exec,
    session_keepalive,
    session_reap,
    session_ssh,
    session_status,
    session_stop,
    session_up,
)
from infra.colab.storage import S3Bridge, redact_secrets

REMOTE_RUNNER_PATH = pathlib.Path(__file__).resolve().parent / "remote_runner.py"

_DIRTY_TAR_EXCLUDES = {
    ".git",
    "runs",
    ".pgvenv",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "backup",
    "archive",
    "papers",
    "results",
    "figures",
}

_EXCLUDED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".pt",
    ".safetensors",
    ".mp4",
    ".npz",
    ".parquet",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".bin",
    ".log",
)

_S3_CODE_UPLOAD_THRESHOLD_BYTES = 2 * 1024 * 1024  # 2 MB
_MAX_DEFAULT_FILE_BYTES = 5 * 1024 * 1024  # 5 MB per file in default packaging


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _utc_iso(ts: dt.datetime | None = None) -> str:
    return (ts or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_job_id(prefix: str = "cb") -> str:
    ts = time.strftime("%m%d-%H%M%S", time.gmtime())
    return f"{prefix}-{ts}-{secrets.token_hex(2)}"


def _git_output(repo_root: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def validate_clean_git_tree(repo_root: pathlib.Path, *, allow_dirty: bool) -> str:
    """Return commit SHA (with `-dirty` suffix if allowed and dirty); fail loudly if dirty."""
    sha = _git_output(repo_root, "rev-parse", "HEAD")
    porcelain = _git_output(repo_root, "status", "--porcelain")
    if porcelain:
        if not allow_dirty:
            preview = "\n".join(porcelain.split("\n")[:10])
            raise RuntimeError(
                "Working tree is dirty. Commit changes first so the job maps to a clean git SHA, "
                f"or pass --allow-dirty for exploratory work.\n{preview}"
            )
        return f"{sha[:12]}-dirty"
    return sha[:12]


def _infer_package_roots(
    repo_root: pathlib.Path,
    *,
    module: str | None = None,
    extra_includes: Sequence[str] = (),
) -> list[str]:
    """Select compact, study-scoped repo paths to package (avoiding multi-GB result archives)."""
    roots: list[str] = []

    def _add(rel: str) -> None:
        clean = rel.strip().strip("/")
        if clean and clean not in roots and (repo_root / clean).exists():
            roots.append(clean)

    for rel in ("pyproject.toml", "configs", "scripts", "infra/__init__.py", "infra/colab"):
        _add(rel)

    if module:
        parts = module.split(".")
        if parts[0] == "studies" and len(parts) >= 2:
            _add("studies/__init__.py")
            _add(f"studies/{parts[1]}")
        elif len(parts) >= 2:
            _add(f"{parts[0]}/__init__.py")
            _add(f"{parts[0]}/{parts[1]}")
        else:
            _add(parts[0])
            _add(f"{parts[0]}.py")

    for inc in extra_includes:
        _add(inc)

    return roots


def _should_skip_relpath(rel_path: pathlib.Path, explicit_includes: set[str]) -> bool:
    posix = rel_path.as_posix()
    for inc in explicit_includes:
        if posix == inc or posix.startswith(inc + "/"):
            return False
    if any(part in _DIRTY_TAR_EXCLUDES or part.startswith(".git") for part in rel_path.parts):
        return True
    if posix.endswith(_EXCLUDED_SUFFIXES):
        return True
    return False


def package_repo_tarball(
    repo_root: pathlib.Path,
    dest_tar_gz: pathlib.Path,
    *,
    allow_dirty: bool,
    module: str | None = None,
    extra_includes: Sequence[str] = (),
) -> pathlib.Path:
    """Create a compact `.tar.gz` archive of the repo (`git archive HEAD` when clean; filtered tar if dirty).

    Scoping to study/module + lightweight infra paths keeps uploads fast even in repositories
    with gigabytes of archived experiment results.
    """
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    explicit_set = {p.strip().strip("/") for p in extra_includes if p.strip()}
    roots = _infer_package_roots(repo_root, module=module, extra_includes=extra_includes)

    if not allow_dirty:
        ls_cmd = ["git", "ls-files", "--", *roots] if roots else ["git", "ls-files"]
        ls_proc = subprocess.run(ls_cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if ls_proc.returncode != 0:
            raise RuntimeError(f"`git ls-files` failed: {ls_proc.stderr.strip()}")
        tracked = [ln for ln in ls_proc.stdout.split("\n") if ln.strip()]
        selected: list[str] = []
        for rel in tracked:
            rp = pathlib.Path(rel)
            if _should_skip_relpath(rp, explicit_set):
                continue
            full = repo_root / rp
            if full.is_file() and full.stat().st_size > _MAX_DEFAULT_FILE_BYTES and rel not in explicit_set:
                continue
            selected.append(rel)
        if not selected:
            # Fallback for tiny standalone repos with no infra/colab tree.
            all_proc = subprocess.run(["git", "ls-files"], cwd=str(repo_root), capture_output=True, text=True, check=True)
            selected = [ln for ln in all_proc.stdout.split("\n") if ln.strip()]
        proc = subprocess.run(
            ["git", "archive", "--format=tar.gz", "-o", str(dest_tar_gz), "HEAD", "--", *selected],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"`git archive HEAD` failed: {proc.stderr.strip()}")
        return dest_tar_gz

    # Dirty mode: walk selected roots (or repo root if standalone), skipping large/result files.
    walk_targets = [repo_root / r for r in roots] if roots else [repo_root]
    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        added: set[str] = set()
        for target in walk_targets:
            if target.is_file():
                rel = target.relative_to(repo_root)
                arcname = rel.as_posix()
                if arcname not in added and not _should_skip_relpath(rel, explicit_set):
                    tf.add(target, arcname=arcname, recursive=False)
                    added.add(arcname)
                continue
            for root, dirs, files in os.walk(target):
                rel_root = pathlib.Path(root).relative_to(repo_root)
                dirs[:] = [
                    d for d in sorted(dirs)
                    if d not in _DIRTY_TAR_EXCLUDES and not d.startswith(".git")
                ]
                for fn in sorted(files):
                    full = pathlib.Path(root) / fn
                    if full.is_symlink():
                        continue
                    rel = rel_root / fn if str(rel_root) != "." else pathlib.Path(fn)
                    if _should_skip_relpath(rel, explicit_set):
                        continue
                    if full.stat().st_size > _MAX_DEFAULT_FILE_BYTES and rel.as_posix() not in explicit_set:
                        continue
                    arcname = rel.as_posix()
                    if arcname not in added:
                        tf.add(full, arcname=arcname, recursive=False)
                        added.add(arcname)
    return dest_tar_gz


def validate_shard(shard: str | None) -> str | None:
    """Validate `--shard k/N` strictly."""
    if shard is None:
        return None
    if "/" not in shard:
        raise ValueError(f"Invalid --shard {shard!r}; expected 'k/N' (e.g., 0/4 or 1/4).")
    k_s, n_s = shard.split("/", 1)
    if not (k_s.isdigit() and n_s.isdigit()):
        raise ValueError(f"Invalid --shard {shard!r}; k and N must be non-negative integers.")
    k, n = int(k_s), int(n_s)
    if n < 1 or k < 0 or k > n:
        raise ValueError(f"Invalid --shard {shard!r}; require N >= 1 and 0 <= k <= N.")
    return f"{k}/{n}"


def validate_run_budget(
    *,
    candidates: list[str],
    hours: float | None,
    max_cu: float | None,
    smoke: bool,
) -> tuple[float, float | None, float]:
    """Enforce `--hours`, `--smoke`, and `--max-cu` pre-flight gates before allocating a VM.

    Returns `(resolved_hours, effective_max_cu, estimated_cu_primary)`.
    """
    resolved_hours = (SMOKE_MAX_HOURS if smoke else DEFAULT_HOURS) if hours is None else float(hours)
    if resolved_hours <= 0:
        raise ValueError(f"--hours must be > 0, got {resolved_hours}")

    effective_max_cu = max_cu
    if smoke:
        if resolved_hours > SMOKE_MAX_HOURS + 1e-9:
            raise ValueError(
                f"--smoke caps duration at {SMOKE_MAX_MINUTES} min ({SMOKE_MAX_HOURS} h), "
                f"but --hours={resolved_hours} was requested."
            )
        if effective_max_cu is None:
            effective_max_cu = SMOKE_MAX_CU
        elif effective_max_cu > SMOKE_MAX_CU + 1e-9:
            raise ValueError(
                f"--smoke caps compute spend at {SMOKE_MAX_CU} CU, "
                f"but --max-cu={effective_max_cu} was requested."
            )

    if effective_max_cu is not None and effective_max_cu <= 0:
        raise ValueError(f"--max-cu must be > 0, got {effective_max_cu}")

    est_primary = estimate_cu(candidates[0], resolved_hours)
    if effective_max_cu is not None:
        affordable = [c for c in candidates if estimate_cu(c, resolved_hours) <= effective_max_cu + 1e-9]
        if not affordable:
            raise ValueError(
                f"Estimated spend exceeds --max-cu ({effective_max_cu} CU): "
                f"{candidates[0]} for {resolved_hours}h ≈ {est_primary} CU."
            )
        if candidates[0] not in affordable:
            raise ValueError(
                f"Primary accelerator {candidates[0]} for {resolved_hours}h ≈ {est_primary} CU "
                f"exceeds cap {effective_max_cu} CU."
            )
    return resolved_hours, effective_max_cu, est_primary


def provision_with_fallback(
    driver: ColabDriver,
    session_name: str,
    candidates: list[str],
    *,
    high_mem: bool | None = None,
    hours: float = DEFAULT_HOURS,
    max_cu: float | None = None,
) -> str:
    """Try each accelerator in `candidates`; fall back ONLY on ColabQuotaError (HTTP 400/412/503/quota)."""
    attempts: list[tuple[str, str]] = []
    fast_fail_retries = (
        0
        if len(candidates) > 1 and "COLAB_CLI_ASSIGN_RETRIES" not in os.environ
        else None
    )
    accepts_retries = _accepts_kwarg(driver.new, "assign_retries")
    for accel in candidates:
        if max_cu is not None:
            est = estimate_cu(accel, hours)
            if est > max_cu + 1e-9:
                attempts.append((accel, f"skipped: estimated {est} CU > cap {max_cu} CU"))
                continue
        try:
            new_kwargs: dict = {"accelerator": accel, "high_mem": high_mem}
            if fast_fail_retries is not None and accepts_retries:
                new_kwargs["assign_retries"] = fast_fail_retries
            driver.new(session_name, **new_kwargs)
            return accel
        except ColabQuotaError as exc:
            attempts.append((accel, str(exc)))
            continue
        except (ColabTimeoutError, subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                driver.stop(session_name)
            except Exception:
                pass
            raise
    summary = "; ".join(f"{a}: {msg}" for a, msg in attempts)
    raise ColabQuotaError(f"Failed to provision any accelerator from {candidates}: {summary}")


def _job_record_path(job_id: str, runs_dir: pathlib.Path = RUNS_DIR) -> pathlib.Path:
    return runs_dir / f"{job_id}.json"


def _load_all_job_records(runs_dir: pathlib.Path = RUNS_DIR) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    out: list[dict] = []
    for p in sorted(runs_dir.glob("*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _save_job_record(record: dict, runs_dir: pathlib.Path = RUNS_DIR) -> pathlib.Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    p = _job_record_path(record["job_id"], runs_dir)
    p.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return p


def _parse_status_exit_code(status_text: str | None) -> int | None:
    if not status_text:
        return None
    first = status_text.strip().split("\n")[0].strip()
    if first.startswith("exit="):
        token = first[len("exit="):].split()[0]
        if token.lstrip("-").isdigit():
            return int(token)
    return None


def _build_remote_launcher_code(runner_remote: str, runner_args: list[str]) -> str:
    """Small Python snippet sent to `colab exec` to run `remote_runner.py` and stream output via iopub."""
    args_json = json.dumps(runner_args)
    return (
        "import json, subprocess, sys\n"
        f"cmd = [sys.executable, {runner_remote!r}] + json.loads({args_json!r})\n"
        "p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "assert p.stdout is not None\n"
        "for line in p.stdout:\n"
        "    sys.stdout.write(line)\n"
        "    sys.stdout.flush()\n"
        "rc = p.wait()\n"
        "print(f'CB_REMOTE_EXIT={rc}', flush=True)\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )


def _extract_tar_gz(tar_gz_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_gz_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            target = (dest_resolved / member.name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Refusing unsafe member path in out.tar.gz: {member.name!r}")
        tf.extractall(dest_resolved, members=members)


def cmd_usage(
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    *,
    runs_dir: pathlib.Path = RUNS_DIR,
    as_json: bool = False,
) -> int:
    driver = driver_factory(None)
    info = driver.usage()
    table = runway_table(info.balance)
    records = _load_all_job_records(runs_dir)
    recent_cu = round(sum(float(r.get("cu_spent", 0.0) or 0.0) for r in records[-20:]), 4)
    if as_json:
        print(
            json.dumps(
                {
                    "balance": info.balance,
                    "usage_rate": info.usage_rate,
                    "active_assignments": info.active_assignments,
                    "recent_local_cu_spent": recent_cu,
                    "recent_local_jobs": len(records),
                    "runway": table,
                },
                indent=2,
            )
        )
        return 0

    print(f"Colab balance:       {info.balance:.2f} CU (~${info.balance * 0.10:,.2f})")
    print(f"Current usage rate:  {info.usage_rate:.2f} CU/hr")
    print(f"Active assignments:  {info.active_assignments}")
    print(f"Recent local spend:  {recent_cu:.4f} CU across {len(records)} recorded job(s)")
    print()
    print(f"{'ACCEL':6} {'KIND':4} {'VRAM':>6} {'CU/HR':>6} {'GB/CU':>6} {'$/HR':>6} {'HOURS':>8} {'HR/DAY(90d)':>11}")
    for row in table:
        vram = f"{row['vram_gb']}GB" if row["vram_gb"] > 0 else "-"
        gb_cu = f"{row['vram_per_cu']:.1f}" if row["vram_per_cu"] > 0 else "-"
        print(
            f"{row['accelerator']:6} {row['kind']:4} {vram:>6} "
            f"{row['cu_per_hr']:6.2f} {gb_cu:>6} ${row['usd_per_hr']:5.2f} "
            f"{row['hours_remaining']:8.1f} {row['daily_hours_fifo']:11.2f}"
        )
    return 0


def cmd_run(
    args: argparse.Namespace,
    module_args: list[str],
    *,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    s3_factory: Callable[[], S3Bridge],
    repo_root: pathlib.Path,
    runs_dir: pathlib.Path = RUNS_DIR,
    state_dir: pathlib.Path = STATE_DIR,
) -> int:
    if bool(args.module) == bool(args.cmd):
        raise ValueError("Specify exactly one of `-m/--module` or `--cmd`.")

    shard = validate_shard(args.shard)
    if args.gpu and args.tpu:
        raise ValueError("Specify either --gpu or --tpu, not both.")
    if args.gpu:
        candidates = validate_accelerator_list(args.gpu)
    elif args.tpu:
        candidates = validate_accelerator_list(args.tpu)
    else:
        candidates = select_accelerators(min_vram_gb=args.min_vram, tier=args.tier)

    hours, effective_max_cu, est_cu = validate_run_budget(
        candidates=candidates,
        hours=args.hours,
        max_cu=args.max_cu,
        smoke=args.smoke,
    )
    sha = validate_clean_git_tree(repo_root, allow_dirty=args.allow_dirty)

    job_id = args.job_id or _make_job_id("cb")
    s3_prefix = (args.s3_prefix or f"results/colab/{job_id}").strip("/")
    cfg_path = state_dir / f"{job_id}.json"
    high_mem = args.high_mem

    plan = {
        "dry_run": bool(args.dry_run),
        "job_id": job_id,
        "sha": sha,
        "candidates": candidates,
        "high_mem_by_candidate": {c: should_use_high_mem(c, high_mem) for c in candidates},
        "hours": hours,
        "max_cu": effective_max_cu,
        "estimated_cu_primary": est_cu,
        "smoke_only": bool(args.smoke),
        "s3_prefix": None if args.no_s3 else s3_prefix,
        "shard": shard,
        "module": args.module,
        "module_args": module_args,
        "cmd": args.cmd,
        "requirements": args.requirements,
        "hf_token": bool(args.hf_token),
        "config_path": str(cfg_path),
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    driver = driver_factory(cfg_path)
    usage_before = driver.usage()
    if est_cu > usage_before.balance:
        raise ValueError(
            f"Insufficient Colab CU balance: estimated {est_cu} CU for {candidates[0]} ({hours}h) "
            f"exceeds live balance {usage_before.balance:.2f} CU."
        )

    hf_token_val: str | None = None
    secrets_to_redact: list[str] = []
    bridge: S3Bridge | None = None
    if not args.no_s3 or args.hf_token:
        bridge = s3_factory()
    if args.hf_token:
        assert bridge is not None
        hf_token_val = bridge.fetch_hf_token()
        secrets_to_redact.append(hf_token_val)

    # Package repo into temp tar.gz before allocating a billable VM.
    extra_includes = [p.strip() for p in (args.include or "").split(",") if p.strip()]
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"cb_{job_id}_"))
    code_tar = tmp_dir / f"{job_id}_code.tar.gz"
    package_repo_tarball(
        repo_root,
        code_tar,
        allow_dirty=args.allow_dirty,
        module=args.module,
        extra_includes=extra_includes,
    )

    presign_file_local: pathlib.Path | None = None
    code_presigned_url: str | None = None
    if not args.no_s3:
        assert bridge is not None
        expires_s = max(3600, int(hours * 3600) + 3600)
        put_urls = bridge.presign_job_uploads(s3_prefix, expires_s=expires_s)
        secrets_to_redact.extend(put_urls.values())
        if code_tar.stat().st_size > _S3_CODE_UPLOAD_THRESHOLD_BYTES:
            code_key = f"code/colab/{sha}-{job_id}.tar.gz"
            bridge.upload_file(code_tar, code_key)
            code_presigned_url = bridge.presign_get(code_key, expires_s=expires_s)
            secrets_to_redact.append(code_presigned_url)
        presign_gets: list[dict[str, str]] = []
        for spec in getattr(args, "s3_get", None) or []:
            if "=" not in spec:
                raise ValueError(f"--s3-get expects 's3_key=dest_path', got {spec!r}")
            s3_key, dest_path = spec.split("=", 1)
            get_url = bridge.presign_get(s3_key.strip().lstrip("/"), expires_s=expires_s)
            secrets_to_redact.append(get_url)
            presign_gets.append({"url": get_url, "dest": dest_path.strip()})
        presign_file_local = tmp_dir / f"{job_id}_presign.json"
        presign_payload: dict = {"puts": put_urls, "gets": presign_gets}
        if code_presigned_url is not None:
            presign_payload["code_url"] = code_presigned_url
        presign_file_local.write_text(json.dumps(presign_payload), encoding="utf-8")
        os.chmod(presign_file_local, 0o600)

    # Provision VM with auto-fallback on quota/400 error.
    session_name = job_id
    allocated = provision_with_fallback(
        driver,
        session_name,
        candidates,
        high_mem=high_mem,
        hours=hours,
        max_cu=effective_max_cu,
    )

    t0 = time.monotonic()
    record = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "utc_start": _utc_iso(),
        "job_id": job_id,
        "session": session_name,
        "sha": sha,
        "accelerator": allocated,
        "high_mem": should_use_high_mem(allocated, high_mem),
        "hours": hours,
        "max_cu": effective_max_cu,
        "smoke_only": bool(args.smoke),
        "s3_prefix": None if args.no_s3 else s3_prefix,
        "shard": shard,
        "module": args.module,
        "module_args": module_args,
        "cmd": args.cmd,
        "config_path": str(cfg_path),
        "cu_before": usage_before.balance,
        "state": "RUNNING",
    }
    _save_job_record(record, runs_dir)

    remote_workdir = f"/content/cb_jobs/{job_id}"
    remote_code = f"/content/{job_id}_code.tar.gz"
    remote_runner = f"/content/{job_id}_remote_runner.py"
    remote_presign = f"/content/{job_id}_presign.json"

    exit_code = 1
    exec_stdout = ""
    exec_stderr = ""
    stop_error: str | None = None
    try:
        driver.upload(session_name, REMOTE_RUNNER_PATH, remote_runner)
        runner_args = [
            "--job-id",
            job_id,
            "--workdir",
            remote_workdir,
            "--hours",
            str(hours),
        ]
        if code_presigned_url is None:
            driver.upload(session_name, code_tar, remote_code)
            runner_args.extend(["--code-tar", remote_code])
        if presign_file_local is not None:
            driver.upload(session_name, presign_file_local, remote_presign)
            runner_args.extend(["--presign-file", remote_presign])
        if args.module:
            runner_args.extend(["--module", args.module])
            if module_args:
                b64_args = base64.urlsafe_b64encode(json.dumps(module_args).encode("utf-8")).decode("ascii")
                runner_args.extend(["--module-args-b64", b64_args])
        else:
            b64_cmd = base64.urlsafe_b64encode((args.cmd or "").encode("utf-8")).decode("ascii")
            runner_args.extend(["--cmd-b64", b64_cmd])
        if args.requirements:
            runner_args.extend(["--requirements", args.requirements])
        if args.smoke:
            runner_args.append("--smoke")
        if shard:
            runner_args.extend(["--shard", shard])
        if args.hang_timeout_s > 0:
            runner_args.extend(["--hang-timeout-s", str(args.hang_timeout_s)])

        remote_env = {"HF_TOKEN": hf_token_val} if hf_token_val else None
        launcher_py = _build_remote_launcher_code(remote_runner, runner_args)
        hard_exec_timeout_s = max(300.0, float(hours) * 3600.0 + 300.0)
        jupyter_timeout_s = max(300.0, float(hours) * 3600.0 + 180.0)
        boot_timeout_s = float(getattr(args, "boot_timeout_s", 300.0) or 0.0)
        hb_stale_s = float(getattr(args, "heartbeat_stale_s", 600.0) or 0.0)
        poll_interval_s = float(getattr(args, "watchdog_poll_s", 15.0) or 15.0)

        cancel_event = threading.Event()
        done_event = threading.Event()
        watchdog_reason: list[str] = []
        wd_thread: threading.Thread | None = None

        if not args.no_s3 and bridge is not None and (boot_timeout_s > 0 or hb_stale_s > 0):
            hb_key = f"{s3_prefix}/heartbeat.jsonl"

            def _s3_liveness_watchdog() -> None:
                start_mono = time.monotonic()
                first_hb_seen = False
                last_hb_body: str | None = None
                last_change_mono = start_mono
                while not done_event.wait(timeout=max(0.05, poll_interval_s)):
                    now = time.monotonic()
                    try:
                        body = bridge.download_text(hb_key)
                    except Exception:
                        body = None
                    if body and body.strip():
                        if not first_hb_seen or body != last_hb_body:
                            first_hb_seen = True
                            last_hb_body = body
                            last_change_mono = now
                    if not first_hb_seen:
                        if boot_timeout_s > 0 and (now - start_mono) >= boot_timeout_s:
                            msg = (
                                f"[cb run] WATCHDOG: no S3 heartbeat at {hb_key} after "
                                f"{boot_timeout_s:.0f}s (hung Colab boot/kernel) — killing runtime {session_name}"
                            )
                            watchdog_reason.append(msg)
                            print(msg, file=sys.stderr, flush=True)
                            cancel_event.set()
                            return
                    else:
                        if hb_stale_s > 0 and (now - last_change_mono) >= hb_stale_s:
                            msg = (
                                f"[cb run] WATCHDOG: S3 heartbeat {hb_key} stale for "
                                f"{hb_stale_s:.0f}s (hung Colab execution) — killing runtime {session_name}"
                            )
                            watchdog_reason.append(msg)
                            print(msg, file=sys.stderr, flush=True)
                            cancel_event.set()
                            return

            wd_thread = threading.Thread(target=_s3_liveness_watchdog, daemon=True)
            wd_thread.start()

        exec_kwargs: dict = {
            "timeout": jupyter_timeout_s,
            "env": remote_env,
            "process_timeout": hard_exec_timeout_s,
            "check": False,
        }
        if _accepts_kwarg(driver.exec_code, "cancel_event"):
            exec_kwargs["cancel_event"] = cancel_event

        try:
            res = driver.exec_code(session_name, launcher_py, **exec_kwargs)
        except ColabTimeoutError as to_exc:
            msg = f"[cb run] WATCHDOG: local exec exceeded hard wall-clock timeout ({hard_exec_timeout_s:.0f}s): {to_exc}"
            watchdog_reason.append(msg)
            print(msg, file=sys.stderr, flush=True)
            res = type("_Res", (), {"returncode": 124, "stdout": "", "stderr": msg})()
        finally:
            done_event.set()
            if wd_thread is not None:
                wd_thread.join(timeout=5.0)

        exec_stdout = redact_secrets(res.stdout, secrets_to_redact)
        exec_stderr = redact_secrets(res.stderr, secrets_to_redact)
        if exec_stdout:
            sys.stdout.write(exec_stdout)
            if not exec_stdout.endswith("\n"):
                sys.stdout.write("\n")
        if exec_stderr:
            sys.stderr.write(exec_stderr)
            if not exec_stderr.endswith("\n"):
                sys.stderr.write("\n")
        exit_code = 125 if watchdog_reason else res.returncode

        # Retrieve artifacts locally when --no-s3 is set.
        if args.no_s3:
            local_job_dir = runs_dir / job_id
            local_job_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("STATUS", "heartbeat.jsonl", "job.log", "out.tar.gz"):
                try:
                    driver.download(session_name, f"{remote_workdir}/{fname}", local_job_dir / fname)
                except Exception as dl_exc:
                    print(
                        f"[cb run] warning: could not download {fname}: "
                        f"{redact_secrets(str(dl_exc), secrets_to_redact)}",
                        file=sys.stderr,
                    )
            out_tgz = local_job_dir / "out.tar.gz"
            if out_tgz.is_file():
                _extract_tar_gz(out_tgz, local_job_dir / "out")
            status_file = local_job_dir / "STATUS"
            if status_file.is_file():
                parsed_rc = _parse_status_exit_code(status_file.read_text(encoding="utf-8", errors="replace"))
                if parsed_rc is not None:
                    exit_code = parsed_rc
            (local_job_dir / ".copied").touch()
        else:
            assert bridge is not None
            if not watchdog_reason:
                status_body = bridge.download_text(f"{s3_prefix}/STATUS")
                parsed_rc = _parse_status_exit_code(status_body)
                if parsed_rc is not None:
                    exit_code = parsed_rc
    finally:
        try:
            driver.stop(session_name)
        except Exception as exc:
            stop_error = redact_secrets(str(exc), secrets_to_redact)
            print(f"[cb run] WARNING: `colab stop -s {session_name}` failed: {stop_error}", file=sys.stderr)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_s = time.monotonic() - t0
    usage_after = driver.usage()
    spend = compute_cu_spend(usage_before.balance, usage_after.balance, elapsed_s)
    record.update(
        {
            "end": time.time(),
            "utc_end": _utc_iso(),
            "exit_code": exit_code,
            "state": "COMPLETE" if exit_code == 0 else "FAILED",
            "cu_after": usage_after.balance,
            "cu_spent": spend["cu_spent"],
            "effective_cu_per_hr": spend["effective_cu_per_hr"],
            "estimated_usd": spend["estimated_usd"],
            "elapsed_seconds": spend["elapsed_seconds"],
            "stop_error": stop_error,
        }
    )
    _save_job_record(record, runs_dir)

    if stop_error is None and cfg_path.is_file():
        cfg_path.unlink(missing_ok=True)

    if args.json:
        print(json.dumps(record, indent=2))
    else:
        print(
            f"[cb run] {job_id}  accel={allocated}  exit={exit_code}  "
            f"elapsed={spend['elapsed_seconds']:.1f}s  cu={spend['cu_spent']:.4f}  "
            f"balance={usage_after.balance:.2f}"
            + ("  [SMOKE_ONLY]" if args.smoke else ""),
            file=sys.stderr,
        )
    return exit_code


def _resolve_target(
    target: str,
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> tuple[str, dict | None]:
    """Return `(kind, record)` where kind is `'job'`, `'session'`, or `'raw'`."""
    jp = _job_record_path(target, runs_dir)
    if jp.is_file():
        return "job", json.loads(jp.read_text(encoding="utf-8"))
    sp = sessions_dir / f"{target}.json"
    if sp.is_file():
        return "session", json.loads(sp.read_text(encoding="utf-8"))
    return "raw", None


def _read_job_liveness(
    record: dict,
    *,
    s3_factory: Callable[[], S3Bridge],
    runs_dir: pathlib.Path = RUNS_DIR,
) -> dict:
    job_id = record["job_id"]
    local_hb = runs_dir / job_id / "heartbeat.jsonl"
    local_dmon = runs_dir / job_id / "out" / "dmon.log"
    hb_text: str | None = None
    dmon_text: str | None = None
    if local_hb.is_file():
        hb_text = local_hb.read_text(encoding="utf-8", errors="replace")
        if local_dmon.is_file():
            dmon_text = local_dmon.read_text(encoding="utf-8", errors="replace")
    elif record.get("s3_prefix"):
        bridge = s3_factory()
        hb_text = bridge.download_text(f"{record['s3_prefix']}/heartbeat.jsonl")
        dmon_text = bridge.download_text(f"{record['s3_prefix']}/dmon.log")

    if not hb_text:
        return {"state": "UNKNOWN", "why": "no heartbeat.jsonl found locally or in S3"}
    rows = parse_jsonl(hb_text)
    dmon_rows = parse_dmon(dmon_text or "")
    return classify_heartbeats(rows, dmon_rows)


def cmd_ls(
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    *,
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> int:
    live = driver_factory(None).sessions()
    jobs = _load_all_job_records(runs_dir)
    pers = list_session_records(sessions_dir)
    print(f"Live Colab sessions ({len(live)}):")
    if not live:
        print("  (none)")
    for s in live:
        tag = " [ORPHAN]" if s.is_orphan else ""
        print(f"  {s.name:24} {s.accelerator:6} {s.shape:10} {s.status}{tag}")
    active_pers = [p for p in pers if p.get("state") == "ACTIVE"]
    if active_pers:
        print(f"\nTracked persistent sessions ({len(active_pers)}):")
        for p in active_pers:
            print(
                f"  {p['name']:24} {p['accelerator']:6} idle_min={p['idle_min']} "
                f"last={p['last_activity_utc']}"
            )
    if jobs:
        print(f"\nRecent jobs (last {min(len(jobs), 10)} of {len(jobs)}):")
        for r in jobs[-10:]:
            smoke_tag = " SMOKE_ONLY" if r.get("smoke_only") else ""
            print(
                f"  {r['job_id']:22} {r.get('accelerator','?'):6} {r.get('state','?'):9} "
                f"cu={float(r.get('cu_spent', 0.0) or 0.0):6.3f}{smoke_tag}"
            )
    return 0


def cmd_status(
    target: str,
    *,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    s3_factory: Callable[[], S3Bridge],
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> int:
    kind, rec = _resolve_target(target, runs_dir, sessions_dir)
    if kind == "job" and rec is not None:
        live = _read_job_liveness(rec, s3_factory=s3_factory, runs_dir=runs_dir)
        out = {"kind": "job", "record": rec, "liveness": live}
        print(json.dumps(out, indent=2))
        return 0
    if kind == "session" and rec is not None:
        rows = session_status(lambda p: driver_factory(p), target, sessions_dir=sessions_dir)
        print(json.dumps(rows[0], indent=2))
        return 0
    st = driver_factory(None).status(target)
    print(st)
    return 0


def cmd_logs(
    job_id: str,
    *,
    lines: int = 50,
    s3_factory: Callable[[], S3Bridge],
    runs_dir: pathlib.Path = RUNS_DIR,
) -> int:
    local_log = runs_dir / job_id / "job.log"
    text: str | None = None
    if local_log.is_file():
        text = local_log.read_text(encoding="utf-8", errors="replace")
    else:
        jp = _job_record_path(job_id, runs_dir)
        if not jp.is_file():
            raise FileNotFoundError(f"No local log or job record for {job_id!r}.")
        rec = json.loads(jp.read_text(encoding="utf-8"))
        if not rec.get("s3_prefix"):
            raise FileNotFoundError(f"Job {job_id!r} ran with --no-s3 and has no local job.log.")
        text = s3_factory().download_text(f"{rec['s3_prefix']}/job.log")
    if text is None:
        raise FileNotFoundError(f"job.log not yet available for {job_id!r}.")
    safe = redact_secrets(text)
    all_lines = safe.split("\n")
    tail = all_lines[-lines:] if lines > 0 else all_lines
    print("\n".join(tail))
    return 0


def cmd_get(
    job_id: str,
    *,
    s3_factory: Callable[[], S3Bridge],
    runs_dir: pathlib.Path = RUNS_DIR,
) -> int:
    jp = _job_record_path(job_id, runs_dir)
    if not jp.is_file():
        raise FileNotFoundError(f"Unknown job {job_id!r} (no record at {jp}).")
    rec = json.loads(jp.read_text(encoding="utf-8"))
    dest = runs_dir / job_id
    if not rec.get("s3_prefix"):
        if (dest / ".copied").is_file():
            print(str(dest))
            return 0
        raise RuntimeError(f"Job {job_id!r} ran with --no-s3 and local outputs are missing at {dest}.")

    bridge = s3_factory()
    prefix = rec["s3_prefix"]
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("STATUS", "heartbeat.jsonl", "dmon.log", "job.log", "run.json", "out.tar.gz"):
        try:
            bridge.download_file(f"{prefix}/{fname}", dest / fname)
        except Exception as exc:
            response = getattr(exc, "response", None)
            code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
            if code in ("404", "NoSuchKey", "NotFound"):
                continue
            raise
    out_tgz = dest / "out.tar.gz"
    if out_tgz.is_file():
        _extract_tar_gz(out_tgz, dest / "out")
    (dest / ".copied").touch()
    print(str(dest))
    return 0


def cmd_kill(
    target: str,
    *,
    force: bool = False,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    s3_factory: Callable[[], S3Bridge],
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> int:
    """Stop a Colab job or session; REFUSES active COMPUTING/DOWNLOADING/IO/BUSY without --force."""
    kind, rec = _resolve_target(target, runs_dir, sessions_dir)

    if kind == "session" and rec is not None:
        session_stop(lambda p: driver_factory(p), target, force=force, sessions_dir=sessions_dir)
        print(f"stopped session {target}")
        return 0

    cfg_path = pathlib.Path(rec["config_path"]) if (rec and rec.get("config_path")) else None
    driver = driver_factory(cfg_path)
    session_name = rec.get("session", target) if rec else target

    if not force:
        if kind == "job" and rec is not None:
            live = _read_job_liveness(rec, s3_factory=s3_factory, runs_dir=runs_dir)
            if live["state"] in WORKING_STATES:
                print(
                    f"REFUSED killing {target}: heartbeat shows {live['state']} "
                    f"(delta={live.get('delta')}, gpu_util_pct={live.get('gpu_util_pct')}). "
                    "Re-run with --force if you intend to terminate a working job.",
                    file=sys.stderr,
                )
                return 2
        try:
            st = driver.status(session_name)
        except Exception:
            st = ""
        if "BUSY" in st.upper():
            print(
                f"REFUSED killing {target}: Colab status reports BUSY ({st.strip()}). "
                "Re-run with --force if you intend to terminate a busy session.",
                file=sys.stderr,
            )
            return 2

    driver.stop(session_name)
    if kind == "job" and rec is not None:
        rec["state"] = "KILLED"
        rec["utc_end"] = _utc_iso()
        _save_job_record(rec, runs_dir)
    print(f"stopped {session_name}")
    return 0


def cmd_audit(
    *,
    reap: bool = False,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
    as_json: bool = False,
) -> int:
    """Detect untracked or `[?]` orphan Colab VMs still burning CUs; optionally `--reap` them."""
    driver = driver_factory(None)
    usage = driver.usage()
    live = driver.sessions()

    tracked: set[str] = set()
    tracked_endpoints: set[str] = set()
    for r in _load_all_job_records(runs_dir):
        if r.get("state") == "RUNNING":
            sess_name = r.get("session") or r["job_id"]
            tracked.add(sess_name)
            cfg_raw = r.get("config_path")
            if cfg_raw:
                ep = read_endpoint_from_state(pathlib.Path(cfg_raw), sess_name)
                if ep:
                    tracked_endpoints.add(ep)
    for s in list_session_records(sessions_dir):
        if s.get("state") != "ACTIVE":
            continue
        sess_name = s["name"]
        cfg_raw = s.get("config_path")
        state_ep: str | None = None
        pruned_state = False
        if cfg_raw:
            cfg_path = pathlib.Path(cfg_raw)
            if cfg_path.is_file():
                state_ep = read_endpoint_from_state(cfg_path, sess_name)
                try:
                    raw_state = json.loads(cfg_path.read_text(encoding="utf-8"))
                    pruned_state = isinstance(raw_state, dict) and len(raw_state) == 0
                except (OSError, json.JSONDecodeError):
                    pruned_state = False
        if pruned_state:
            continue
        tracked.add(sess_name)
        if state_ep:
            tracked_endpoints.add(state_ep)

    orphans: list[LiveSession] = find_orphans(live, tracked, tracked_endpoints=tracked_endpoints)
    reaped: list[str] = []
    reap_errors: list[dict] = []

    if reap and orphans:
        stop_supports_fail = _accepts_kwarg(driver.stop, "fail_if_not_found")
        for orph in orphans:
            try:
                if orph.is_orphan and stop_supports_fail:
                    driver.stop(orph.name, fail_if_not_found=True)
                else:
                    driver.stop(orph.name)
                reaped.append(orph.name)
            except Exception as exc:
                reap_errors.append({"name": orph.name, "error": str(exc)})
        usage = driver.usage()

    report = {
        "balance": usage.balance,
        "usage_rate": usage.usage_rate,
        "active_assignments": usage.active_assignments,
        "live_count": len(live),
        "tracked_count": len(tracked),
        "orphans": [
            {
                "name": o.name,
                "accelerator": o.accelerator,
                "shape": o.shape,
                "status": o.status,
                "is_orphan": o.is_orphan,
            }
            for o in orphans
        ],
        "reaped": reaped,
        "reap_errors": reap_errors,
    }
    if as_json:
        print(json.dumps(report, indent=2))
        return 1 if (orphans and not reap) or reap_errors else 0

    print(
        f"audit: active_assignments={usage.active_assignments}  usage_rate={usage.usage_rate:.2f}/hr  "
        f"balance={usage.balance:.2f} CU  live={len(live)}  tracked={len(tracked)}  orphans={len(orphans)}"
    )
    if not orphans and usage.active_assignments == 0:
        print("  clean (0 active assignments, 0 orphans).")
        return 0
    for o in orphans:
        tag = "[?]" if o.is_orphan else "[untracked]"
        print(f"  ORPHAN {tag} {o.name}  accel={o.accelerator}  shape={o.shape}  status={o.status}")
    if reap:
        if reaped:
            print(f"  reaped: {', '.join(reaped)}")
        for err in reap_errors:
            print(f"  REAP FAILED for {err['name']}: {err['error']}", file=sys.stderr)
        return 1 if reap_errors else 0
    return 1 if orphans else 0


def _split_double_dash(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1 :]
    return argv, []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cb", description="Google Colab compute CLI for interp_research")
    sub = p.add_subparsers(dest="subcmd", required=True)

    u = sub.add_parser("usage", help="show CU balance, burn rate, VRAM/CU runway table, and local spend")
    u.add_argument("--json", action="store_true")

    r = sub.add_parser("run", help="run an ephemeral job on a fresh Colab VM with guaranteed teardown")
    r.add_argument("-m", "--module", default=None, help="Python module to run (`python3 -m <module>`)")
    r.add_argument("--cmd", default=None, help="shell command to run via `bash -c`")
    r.add_argument("--gpu", default=None, help="strict GPU name or comma-list (T4,L4,G4,H100,A100,CPU)")
    r.add_argument("--tpu", default=None, help="strict TPU name (V5E1,V6E1)")
    r.add_argument("--min-vram", type=int, default=None, help="auto-select accelerators with >= VRAM GB")
    r.add_argument("--tier", default=None, help="auto-select tier: best-vram | fastest | budget | cpu")
    hm = r.add_mutually_exclusive_group()
    hm.add_argument("--high-mem", dest="high_mem", action="store_true", default=None)
    hm.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    r.add_argument("--hours", type=float, default=None, help="hard on-VM wall-clock limit in hours")
    r.add_argument("--max-cu", type=float, default=None, help="refuse launch if estimated CU exceeds this cap")
    r.add_argument("--hang-timeout-s", type=float, default=0.0, help="optional on-VM silent-hang kill seconds (0=off)")
    r.add_argument("--boot-timeout-s", type=float, default=300.0, help="local S3 boot-heartbeat timeout in seconds (0=off, default 300s)")
    r.add_argument("--heartbeat-stale-s", type=float, default=600.0, help="local S3 stale-heartbeat kill timeout in seconds (0=off, default 600s)")
    r.add_argument("--watchdog-poll-s", type=float, default=15.0, help="local S3 watchdog poll interval in seconds (default 15s)")
    r.add_argument("--s3-prefix", default=None, help="custom S3 prefix under bucket (default results/colab/<id>)")
    r.add_argument("--s3-get", action="append", default=None, help="repeatable 's3_key=remote_dest' presigned GET artifact")
    r.add_argument("--no-s3", action="store_true", help="skip S3 bridge and download outputs directly")
    r.add_argument("--shard", default=None, help="shard label k/N exposed via CB_SHARD*")
    r.add_argument("--requirements", default=None, help="requirements.txt path inside repo to install on VM")
    r.add_argument("--include", default=None, help="comma-separated extra repo paths to include in code tarball")
    r.add_argument("--hf-token", action="store_true", help="pass HF_TOKEN from env or SSM securely to VM")
    r.add_argument("--smoke", action="store_true", help="enforce 15m/5CU cap and stamp SMOKE_ONLY")
    r.add_argument("--allow-dirty", action="store_true", help="allow uncommitted working tree changes")
    r.add_argument("--dry-run", action="store_true", help="validate gates and print plan without allocating VM")
    r.add_argument("--job-id", default=None, help="override auto-generated job ID")
    r.add_argument("--json", action="store_true")

    s = sub.add_parser("session", help="manage persistent warm-kernel Colab sessions")
    ssub = s.add_subparsers(dest="session_cmd", required=True)

    su = ssub.add_parser("up", help="create a warm-kernel session with idle watchdog")
    su.add_argument("name")
    su.add_argument("--gpu", default=None)
    su.add_argument("--min-vram", type=int, default=None)
    su.add_argument("--tier", default=None)
    shm = su.add_mutually_exclusive_group()
    shm.add_argument("--high-mem", dest="high_mem", action="store_true", default=None)
    shm.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    su.add_argument("--idle-min", type=int, default=DEFAULT_IDLE_MIN)
    su.add_argument("--dry-run", action="store_true")

    se = ssub.add_parser("exec", help="run code or a .py file in an existing warm kernel")
    se.add_argument("name")
    se.add_argument("-c", "--code", default=None)
    se.add_argument("-f", "--file", default=None)
    se.add_argument("--timeout", type=float, default=0.0, help="Jupyter idle-output timeout in seconds (0=no limit)")
    se.add_argument(
        "--process-timeout",
        type=float,
        default=None,
        help="Hard local wall-clock timeout in seconds (0 or omitted = unlimited)",
    )

    ssh_p = ssub.add_parser("ssh", help="run a one-shot shell command via `colab ssh -s <name> -- <cmd>`")
    ssh_p.add_argument("name")
    ssh_p.add_argument("--binary", action="store_true", help="preserve raw binary stdout (e.g., tar streams)")
    ssh_p.add_argument("--no-touch-idle", action="store_true", help="skip touching /content/.cb_idle_touch on VM")
    ssh_p.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_SSH_TIMEOUT_S,
        help=f"Hard local wall-clock timeout in seconds (default: {int(DEFAULT_SSH_TIMEOUT_S)}, 0=unlimited)",
    )
    ssh_p.add_argument(
        "--keepalive-interval",
        type=float,
        default=DEFAULT_KERNEL_KEEPALIVE_S,
        help=f"Auto-ping Jupyter kernel if older than N seconds (default: {int(DEFAULT_KERNEL_KEEPALIVE_S)}, 0=disable)",
    )

    ska = ssub.add_parser("keepalive", help="ping a warm kernel to refresh watchdog and Colab server keepalive")
    ska.add_argument("name")
    ska.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_EXEC_TOUCH_TIMEOUT_S,
        help=f"Hard local wall-clock timeout in seconds (default: {int(DEFAULT_EXEC_TOUCH_TIMEOUT_S)})",
    )

    sst = ssub.add_parser("status", help="show persistent session status")
    sst.add_argument("name", nargs="?", default=None)

    ssp = ssub.add_parser("stop", help="stop a persistent session")
    ssp.add_argument("name")
    ssp.add_argument("--force", action="store_true")

    ssub.add_parser("reap", help="stop idle-expired persistent sessions")

    sub.add_parser("ls", help="list live Colab sessions and recent local jobs")

    st = sub.add_parser("status", help="inspect job/session status and heartbeat liveness")
    st.add_argument("target")

    lg = sub.add_parser("logs", help="show redacted job log tail")
    lg.add_argument("job_id")
    lg.add_argument("-n", "--lines", type=int, default=50)

    gt = sub.add_parser("get", help="download S3 outputs into runs/colab/<job_id>/")
    gt.add_argument("job_id")

    kl = sub.add_parser("kill", help="stop a job or session (refuses COMPUTING/BUSY without --force)")
    kl.add_argument("target")
    kl.add_argument("--force", action="store_true")

    au = sub.add_parser("audit", help="detect untracked/[?] orphan Colab VMs burning CUs")
    au.add_argument("--reap", action="store_true", help="stop all detected orphan sessions")
    au.add_argument("--json", action="store_true")

    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver] | None = None,
    s3_factory: Callable[[], S3Bridge] | None = None,
    repo_root: pathlib.Path | None = None,
    runs_dir: pathlib.Path = RUNS_DIR,
    state_dir: pathlib.Path = STATE_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    head, extra_after_dash = _split_double_dash(raw_argv)
    parser = build_parser()
    args = parser.parse_args(head)

    drv_factory = driver_factory or (lambda cfg: ColabDriver(config_path=cfg))
    bridge_factory = s3_factory or (lambda: S3Bridge())
    root = repo_root or pathlib.Path.cwd()

    if args.subcmd == "usage":
        return cmd_usage(drv_factory, runs_dir=runs_dir, as_json=args.json)
    if args.subcmd == "run":
        return cmd_run(
            args,
            extra_after_dash,
            driver_factory=drv_factory,
            s3_factory=bridge_factory,
            repo_root=root,
            runs_dir=runs_dir,
            state_dir=state_dir,
        )
    if args.subcmd == "session":
        if args.session_cmd == "up":
            rec = session_up(
                lambda p: drv_factory(p),
                args.name,
                gpu=args.gpu,
                min_vram=args.min_vram,
                tier=args.tier,
                high_mem=args.high_mem,
                idle_min=args.idle_min,
                dry_run=args.dry_run,
                sessions_dir=sessions_dir,
                state_dir=state_dir,
            )
            print(json.dumps(rec, indent=2))
            return 0
        if args.session_cmd == "exec":
            try:
                res = session_exec(
                    lambda p: drv_factory(p),
                    args.name,
                    code=args.code,
                    file_path=args.file,
                    timeout=args.timeout,
                    process_timeout=getattr(args, "process_timeout", None),
                    sessions_dir=sessions_dir,
                )
            except ColabTimeoutError as exc:
                print(f"[cb session exec] TIMEOUT: {exc}", file=sys.stderr)
                return 124
            if res.stdout:
                sys.stdout.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)
            return res.returncode
        if args.session_cmd == "ssh":
            try:
                res = session_ssh(
                    lambda p: drv_factory(p),
                    args.name,
                    extra_after_dash,
                    sessions_dir=sessions_dir,
                    binary=bool(getattr(args, "binary", False)),
                    touch_idle=not bool(getattr(args, "no_touch_idle", False)),
                    process_timeout=getattr(args, "timeout", DEFAULT_SSH_TIMEOUT_S),
                    kernel_keepalive_s=getattr(args, "keepalive_interval", DEFAULT_KERNEL_KEEPALIVE_S),
                )
            except ColabTimeoutError as exc:
                print(f"[cb session ssh] TIMEOUT: {exc}", file=sys.stderr)
                return 124
            if res.stdout:
                if isinstance(res.stdout, bytes):
                    sys.stdout.buffer.write(res.stdout)
                    sys.stdout.buffer.flush()
                else:
                    sys.stdout.write(res.stdout)
            if res.stderr:
                if isinstance(res.stderr, bytes):
                    sys.stderr.buffer.write(res.stderr)
                    sys.stderr.buffer.flush()
                else:
                    sys.stderr.write(res.stderr)
            if is_dead_runtime_result(res):
                print(
                    f"[cb session ssh] hint: HTTP 404/lost runtime on {args.name!r} usually means "
                    "Colab terminated or reclaimed the VM server-side. Run "
                    f"`cb session status {args.name}` and `cb audit`.",
                    file=sys.stderr,
                )
            return res.returncode
        if args.session_cmd == "keepalive":
            try:
                res = session_keepalive(
                    lambda p: drv_factory(p),
                    args.name,
                    process_timeout=getattr(args, "timeout", DEFAULT_EXEC_TOUCH_TIMEOUT_S),
                    sessions_dir=sessions_dir,
                )
            except ColabTimeoutError as exc:
                print(f"[cb session keepalive] TIMEOUT: {exc}", file=sys.stderr)
                return 124
            if res.stdout:
                sys.stdout.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)
            return res.returncode
        if args.session_cmd == "status":
            print(json.dumps(session_status(lambda p: drv_factory(p), args.name, sessions_dir=sessions_dir), indent=2))
            return 0
        if args.session_cmd == "stop":
            rec = session_stop(
                lambda p: drv_factory(p),
                args.name,
                force=args.force,
                sessions_dir=sessions_dir,
            )
            print(json.dumps(rec, indent=2))
            return 0
        if args.session_cmd == "reap":
            reaped = session_reap(lambda p: drv_factory(p), sessions_dir=sessions_dir)
            print(json.dumps({"reaped": [r["name"] for r in reaped]}, indent=2))
            return 0
    if args.subcmd == "ls":
        return cmd_ls(drv_factory, runs_dir=runs_dir, sessions_dir=sessions_dir)
    if args.subcmd == "status":
        return cmd_status(
            args.target,
            driver_factory=drv_factory,
            s3_factory=bridge_factory,
            runs_dir=runs_dir,
            sessions_dir=sessions_dir,
        )
    if args.subcmd == "logs":
        return cmd_logs(args.job_id, lines=args.lines, s3_factory=bridge_factory, runs_dir=runs_dir)
    if args.subcmd == "get":
        return cmd_get(args.job_id, s3_factory=bridge_factory, runs_dir=runs_dir)
    if args.subcmd == "kill":
        return cmd_kill(
            args.target,
            force=args.force,
            driver_factory=drv_factory,
            s3_factory=bridge_factory,
            runs_dir=runs_dir,
            sessions_dir=sessions_dir,
        )
    if args.subcmd == "audit":
        return cmd_audit(
            reap=args.reap,
            driver_factory=drv_factory,
            runs_dir=runs_dir,
            sessions_dir=sessions_dir,
            as_json=args.json,
        )
    raise RuntimeError(f"Unhandled subcommand: {args.subcmd!r}")


if __name__ == "__main__":
    sys.exit(main())
