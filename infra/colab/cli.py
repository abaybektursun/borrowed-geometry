"""CLI for Google Colab compute infrastructure (`cb`).

Subcommands:
  cb usage
  cb run (-m <module> [-- <args...>] | --cmd "<shell>") [options]
  cb attach [<endpoint>] [-s <name>] [--config <path>]
  cb session up|exec|ssh|keepalive|status|stop|reap ...
  cb ls
  cb status <job_id_or_session>
  cb logs <job_id> [-n N]
  cb get <job_id>
  cb kill <job_id_or_session> [--force]
  cb audit [--reap]
  cb doctor [--json]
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
from infra.colab.driver import (
    ColabDriver,
    ColabQuotaError,
    ColabTimeoutError,
    LiveSession,
    ServerAssignment,
    resolve_assign_retry_policy,
    resolve_colab_bin,
)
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
    save_session_record,
    session_exec,
    session_keepalive,
    session_reap,
    session_ssh,
    session_status,
    session_stop,
    session_up,
    snapshot_live_endpoints,
    try_reconcile_post_error_assignment,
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
    assign_retries: int | None = None,
    retry_backoff: float | None = None,
) -> str:
    """Try each accelerator in `candidates`, reconciling post-error assignments before fallback.

    Before attempting `driver.new(...)`, snapshots live server endpoints. If `driver.new(...)`
    fails with `ColabQuotaError` or `ColabTimeoutError` (e.g. GFE 30.0s 503 cutoff when the VM
    finishes booting at 30.5s), immediately reconciles via `driver.sessions()` and adopts any
    newly appeared endpoint matching `accel` into `session_name` instead of orphaning it.
    """
    attempts: list[tuple[str, str]] = []
    accepts_retries = _accepts_kwarg(driver.new, "assign_retries")
    accepts_backoff = _accepts_kwarg(driver.new, "retry_backoff")
    for accel in candidates:
        if max_cu is not None:
            est = estimate_cu(accel, hours)
            if est > max_cu + 1e-9:
                attempts.append((accel, f"skipped: estimated {est} CU > cap {max_cu} CU"))
                continue
        snapshot_ok, before_endpoints = snapshot_live_endpoints(driver)
        eff_retries, eff_backoff = resolve_assign_retry_policy(
            accel,
            num_candidates=len(candidates),
            assign_retries=assign_retries,
            retry_backoff=retry_backoff,
        )
        try:
            new_kwargs: dict = {"accelerator": accel, "high_mem": high_mem}
            if accepts_retries:
                new_kwargs["assign_retries"] = eff_retries
            if accepts_backoff:
                new_kwargs["retry_backoff"] = eff_backoff
            driver.new(session_name, **new_kwargs)
            return accel
        except ColabQuotaError as exc:
            if snapshot_ok:
                reconciled = try_reconcile_post_error_assignment(
                    driver, session_name, accel, before_endpoints
                )
                if reconciled is not None:
                    return accel
            attempts.append((accel, str(exc)))
            continue
        except (ColabTimeoutError, subprocess.TimeoutExpired):
            if snapshot_ok:
                reconciled = try_reconcile_post_error_assignment(
                    driver, session_name, accel, before_endpoints
                )
                if reconciled is not None:
                    return accel
            try:
                driver.stop(session_name)
            except Exception:
                pass
            raise
        except KeyboardInterrupt:
            try:
                driver.stop(session_name)
            except Exception:
                pass
            raise
    summary = "; ".join(f"{a}: {msg}" for a, msg in attempts)
    raise ColabQuotaError(f"Failed to provision any accelerator from {candidates}: {summary}")


def _select_live_assignment(
    driver: ColabDriver,
    endpoint_selector: str | None = None,
) -> ServerAssignment:
    """Resolve a live server assignment for `cb attach` / `cb run --attach` without calling assign."""
    assignments = driver.list_live_assignments()
    if not assignments:
        raise RuntimeError(
            "No live Colab server assignments found to attach. "
            "Allocate a GPU runtime in Colab Web UI (https://colab.research.google.com/) first, "
            "or start one with `cb session up`."
        )

    sel = (endpoint_selector or "").strip()
    if not sel or sel.lower() == "auto":
        if len(assignments) == 1:
            return assignments[0]
        # Multiple live runtimes: if there is a unique `[?]` orphan, auto-pick it.
        orphan_eps: set[str] = set()
        if hasattr(driver, "sessions"):
            try:
                for ls in driver.sessions():
                    if ls.is_orphan:
                        orphan_eps.add(ls.endpoint or ls.name)
            except Exception:
                pass
        orphan_matches = [a for a in assignments if a.endpoint in orphan_eps]
        if len(orphan_matches) == 1:
            return orphan_matches[0]
        choices = ", ".join(
            f"{a.endpoint} ({'CPU' if a.accelerator == 'NONE' else a.accelerator}, {a.machine_shape})"
            for a in assignments
        )
        raise ValueError(
            f"Multiple live Colab assignments found ({len(assignments)}); "
            f"specify an endpoint explicitly: {choices}"
        )

    exact = [a for a in assignments if a.endpoint == sel]
    if len(exact) == 1:
        return exact[0]

    # Also allow matching a local session label reported by `colab sessions`.
    if hasattr(driver, "sessions"):
        try:
            for ls in driver.sessions():
                if ls.name == sel and ls.endpoint:
                    by_ep = [a for a in assignments if a.endpoint == ls.endpoint]
                    if len(by_ep) == 1:
                        return by_ep[0]
        except Exception:
            pass

    partial = [a for a in assignments if sel in a.endpoint]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        ambig = ", ".join(a.endpoint for a in partial)
        raise ValueError(f"Endpoint selector {sel!r} matched multiple live assignments: {ambig}")

    choices = ", ".join(
        f"{a.endpoint} ({'CPU' if a.accelerator == 'NONE' else a.accelerator})"
        for a in assignments
    )
    raise ValueError(
        f"No live Colab assignment matches {sel!r}. Available live assignments: {choices}"
    )


def _default_attached_session_name(assignment: ServerAssignment) -> str:
    accel = "cpu" if assignment.accelerator == "NONE" else assignment.accelerator.lower()
    suffix = "".join(ch for ch in assignment.endpoint[-8:] if ch.isalnum() or ch in ("-", "_"))
    return f"attach-{accel}-{suffix or 'live'}"


def cmd_attach(
    args: argparse.Namespace,
    *,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    state_dir: pathlib.Path = STATE_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> int:
    """Adopt a live server-side Colab runtime into local state without calling POST /tun/m/assign."""
    probe_driver = driver_factory(None)
    chosen = _select_live_assignment(probe_driver, getattr(args, "endpoint", None))
    session_name = (getattr(args, "session", None) or "").strip() or _default_attached_session_name(chosen)

    explicit_cfg = getattr(args, "config", None)
    if explicit_cfg:
        cfg_path = pathlib.Path(explicit_cfg).expanduser()
    else:
        cfg_path = state_dir / f"{session_name}.json"

    driver = driver_factory(cfg_path)
    # Reuse the already-fetched assignment so we don't make a redundant backend round-trip.
    adopted = driver.adopt_assignment(
        chosen.endpoint,
        session_name,
        config_path=cfg_path,
        assignment_fetcher=lambda: [chosen],
    )

    also_default_cfg: str | None = None
    if getattr(args, "default_config", False):
        default_path = pathlib.Path.home() / ".config" / "colab-cli" / "sessions.json"
        if default_path.resolve() != cfg_path.resolve():
            driver.adopt_assignment(
                chosen.endpoint,
                session_name,
                config_path=default_path,
                assignment_fetcher=lambda: [chosen],
            )
            also_default_cfg = str(default_path)

    now_iso = _utc_iso()
    is_high_mem = adopted["machine_shape"] in ("HIGH_RAM", "HIGHMEM", "HIGH_MEM")
    rec = {
        "name": session_name,
        "accelerator": adopted["accelerator"],
        "high_mem": is_high_mem,
        "idle_min": DEFAULT_IDLE_MIN,
        "config_path": str(cfg_path),
        "endpoint": adopted["endpoint"],
        "created_utc": now_iso,
        "last_activity_utc": now_iso,
        "last_kernel_activity_utc": now_iso,
        "state": "ACTIVE",
        "attached": True,
    }
    save_session_record(rec, sessions_dir)

    result = {
        "session": session_name,
        "endpoint": adopted["endpoint"],
        "accelerator": adopted["accelerator"],
        "variant": adopted["variant"],
        "machine_shape": adopted["machine_shape"],
        "url": adopted["url"],
        "token_expires_at": adopted["token_expires_at"],
        "config_path": str(cfg_path),
        "default_config_path": also_default_cfg,
        "attached": True,
    }
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
        return 0

    print("Attached live Colab runtime (zero POST /tun/m/assign):")
    print(f"  session:     {session_name}")
    print(f"  endpoint:    {adopted['endpoint']}")
    print(f"  accelerator: {adopted['accelerator']} ({adopted['machine_shape']})")
    print(f"  config:      {cfg_path}")
    if also_default_cfg:
        print(f"  default cfg: {also_default_cfg}")
    print(f"  url:         {adopted['url']}")
    print()
    print("Ready commands:")
    print(f"  ./infra/colab/cb session ssh {session_name} -- nvidia-smi")
    print(f"  ./infra/colab/cb session exec {session_name} -c \"import torch; print(torch.cuda.get_device_name(0))\"")
    print(f"  ./infra/colab/cb run --attach {adopted['endpoint']} --hours 2.0 -m <module>")
    print(f"  colab --config {cfg_path} exec -s {session_name} -c \"print('ready')\"")
    return 0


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
    attach_target = getattr(args, "attach", None)
    is_attached = attach_target is not None
    stop_attached = bool(getattr(args, "stop_attached", False))
    assign_retries = getattr(args, "assign_retries", None)
    retry_backoff = getattr(args, "retry_backoff", None)
    if assign_retries is not None and int(assign_retries) < 0:
        raise ValueError(f"--assign-retries must be >= 0, got {assign_retries}")

    if args.gpu and args.tpu:
        raise ValueError("Specify either --gpu or --tpu, not both.")

    if is_attached:
        candidates: list[str] = []
        hours = (SMOKE_MAX_HOURS if args.smoke else DEFAULT_HOURS) if args.hours is None else float(args.hours)
        if hours <= 0:
            raise ValueError(f"--hours must be > 0, got {hours}")
        effective_max_cu = args.max_cu
        if args.smoke:
            if hours > SMOKE_MAX_HOURS + 1e-9:
                raise ValueError(
                    f"--smoke caps duration at {SMOKE_MAX_MINUTES} min ({SMOKE_MAX_HOURS} h), "
                    f"but --hours={hours} was requested."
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
        est_cu = 0.0
    else:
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
        "attach": attach_target,
        "stop_attached": stop_attached if is_attached else None,
        "candidates": candidates,
        "high_mem_by_candidate": {c: should_use_high_mem(c, high_mem) for c in candidates},
        "assign_retries": assign_retries,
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
    if not is_attached and est_cu > usage_before.balance:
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

    # Package repo into temp tar.gz before allocating/attaching a VM.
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

    # Acquire runtime: either adopt an existing live runtime (--attach) or provision via fallback.
    session_name = job_id
    attached_endpoint: str | None = None
    if is_attached:
        chosen = _select_live_assignment(driver, attach_target)
        adopted = driver.adopt_assignment(
            chosen.endpoint,
            session_name,
            config_path=cfg_path,
            assignment_fetcher=lambda: [chosen],
        )
        allocated = adopted["accelerator"]
        attached_endpoint = adopted["endpoint"]
        is_high_mem_actual = adopted["machine_shape"] in ("HIGH_RAM", "HIGHMEM", "HIGH_MEM")
        if allocated in ACCELERATORS:
            est_attached = estimate_cu(allocated, hours)
            if effective_max_cu is not None and est_attached > effective_max_cu + 1e-9:
                cfg_path.unlink(missing_ok=True)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise ValueError(
                    f"Attached runtime {attached_endpoint} ({allocated}) for {hours}h "
                    f"≈ {est_attached} CU exceeds cap {effective_max_cu} CU."
                )
            if est_attached > usage_before.balance:
                cfg_path.unlink(missing_ok=True)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise ValueError(
                    f"Insufficient Colab CU balance for attached runtime {attached_endpoint} "
                    f"({allocated}, {hours}h ≈ {est_attached} CU > balance {usage_before.balance:.2f} CU)."
                )
        print(
            f"[cb run] Attached existing runtime {attached_endpoint} ({allocated}) "
            f"as session {session_name!r} (stop_attached={stop_attached})",
            file=sys.stderr,
            flush=True,
        )
    else:
        allocated = provision_with_fallback(
            driver,
            session_name,
            candidates,
            high_mem=high_mem,
            hours=hours,
            max_cu=effective_max_cu,
            assign_retries=assign_retries,
            retry_backoff=retry_backoff,
        )
        is_high_mem_actual = should_use_high_mem(allocated, high_mem)

    t0 = time.monotonic()
    record = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "utc_start": _utc_iso(),
        "job_id": job_id,
        "session": session_name,
        "sha": sha,
        "accelerator": allocated,
        "high_mem": is_high_mem_actual,
        "attached": is_attached,
        "attached_endpoint": attached_endpoint,
        "stop_attached": stop_attached if is_attached else None,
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
        should_stop = (not is_attached) or stop_attached
        if should_stop:
            try:
                driver.stop(session_name)
            except Exception as exc:
                stop_error = redact_secrets(str(exc), secrets_to_redact)
                print(f"[cb run] WARNING: `colab stop -s {session_name}` failed: {stop_error}", file=sys.stderr)
        else:
            print(
                f"[cb run] Leaving attached runtime {attached_endpoint} alive "
                "(pass --stop-attached to terminate on exit).",
                file=sys.stderr,
            )
            cfg_path.unlink(missing_ok=True)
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


def _collect_tracked_sessions(
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> tuple[set[str], set[str]]:
    """Collect locally tracked active session names and live isolated-state endpoint IDs."""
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
    return tracked, tracked_endpoints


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

    tracked, tracked_endpoints = _collect_tracked_sessions(runs_dir, sessions_dir)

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


_PR260_MIGRATION_LINES: tuple[str, ...] = (
    "Public API (colaboratory.googleapis.com) is not enabled/accessible with current credentials.",
    "Legacy tunnel POST /tun/m/assign hits Google GFE's 30.0s 503 timeout on scarce GPUs (G4/A100/H100).",
    "",
    "Option A — Enable async Public API (googlecolab/google-colab-cli PR #260):",
    "  1. Install gcloud CLI and select a GCP project with billing enabled:",
    "       gcloud config set project <YOUR_GCP_PROJECT_ID>",
    "  2. Enable the Colab Public API on that project:",
    "       gcloud services enable colaboratory.googleapis.com",
    "  3. Authenticate ADC with Colab scopes and quota project:",
    "       gcloud auth application-default login \\",
    "         --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory",
    "       gcloud auth application-default set-quota-project <YOUR_GCP_PROJECT_ID>",
    "  4. Install PR #260 branch (async /v1beta/runtimes creation) if upstream release lacks it:",
    "       uv tool install --force \"git+https://github.com/sethtroisi/google-colab-cli.git@public_api_impl\"",
    "  5. Verify read-only access:",
    "       ./infra/colab/cb doctor --auth adc --public-api",
    "  6. Launch jobs via Public API:",
    "       ./infra/colab/cb run --auth adc --public-api --min-vram 80 --hours 2.0 -m <module>",
    "",
    "Option B — Immediate zero-POST-/tun/m/assign workaround (browser GPU adoption):",
    "  1. Allocate an A100/G4/L4 in Colab Web UI (https://colab.research.google.com/).",
    "  2. Adopt it into local CLI state or run directly against it:",
    "       ./infra/colab/cb attach",
    "       ./infra/colab/cb run --attach --hours 2.0 -m <module>",
)


def cmd_doctor(
    *,
    driver_factory: Callable[[pathlib.Path | None], ColabDriver],
    runs_dir: pathlib.Path = RUNS_DIR,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
    as_json: bool = False,
) -> int:
    """Read-only diagnostic of colab CLI, auth/whoami, Public API, ADC/gcloud, and active sessions."""
    colab_bin_path: str | None = None
    driver: ColabDriver | None = None
    driver_error: str | None = None
    try:
        driver = driver_factory(None)
        colab_bin_path = getattr(driver, "colab_bin", None)
    except FileNotFoundError as exc:
        driver_error = str(exc)
    except Exception as exc:
        driver_error = str(exc)

    if colab_bin_path is None:
        try:
            colab_bin_path = resolve_colab_bin()
        except FileNotFoundError:
            colab_bin_path = None

    colab_version: str | None = None
    whoami_data: dict = {"ok": False}
    api_data: dict = {"supported": False, "public_api_ok": False, "tunnel_api_ok": False}
    usage_data: dict | None = None
    usage_error: str | None = None
    live_sessions: list[LiveSession] = []
    sessions_error: str | None = None

    if driver is not None:
        try:
            colab_version = driver.version() or None
        except Exception:
            colab_version = None

        try:
            wi = driver.whoami()
            whoami_data = {
                "ok": wi.ok,
                "auth_provider": wi.auth_provider,
                "email": wi.email,
                "audience": wi.audience,
                "expires_in": wi.expires_in,
                "scopes": list(wi.scopes),
                "has_colaboratory_scope": "https://www.googleapis.com/auth/colaboratory" in wi.scopes,
                "has_cloud_platform_scope": "https://www.googleapis.com/auth/cloud-platform" in wi.scopes,
                "returncode": wi.returncode,
            }
        except Exception as exc:
            whoami_data = {"ok": False, "error": str(exc)}

        try:
            pa = driver.test_public_api()
            api_data = {
                "supported": pa.supported,
                "public_api_ok": pa.public_api_ok,
                "tunnel_api_ok": pa.tunnel_api_ok,
                "returncode": pa.returncode,
            }
        except Exception as exc:
            api_data = {
                "supported": False,
                "public_api_ok": False,
                "tunnel_api_ok": False,
                "error": str(exc),
            }

        try:
            u = driver.usage()
            usage_data = {
                "balance": u.balance,
                "usage_rate": u.usage_rate,
                "active_assignments": u.active_assignments,
            }
        except Exception as exc:
            usage_error = str(exc)

        try:
            live_sessions = driver.sessions()
        except Exception as exc:
            sessions_error = str(exc)

    # Read-only inspection of colab-cli settings cache (non-secret flags only).
    settings_path = pathlib.Path.home() / ".config" / "colab-cli" / "settings.json"
    cached_settings: dict | None = None
    if settings_path.is_file():
        try:
            raw_s = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(raw_s, dict):
                cached_settings = {
                    "use_public_api": raw_s.get("use_public_api"),
                    "public_api_supported": raw_s.get("public_api_supported"),
                    "tunnel_api_supported": raw_s.get("tunnel_api_supported"),
                }
        except (OSError, json.JSONDecodeError):
            cached_settings = None

    # Read-only inspection of gcloud / ADC presence (never reads/prints credential secrets).
    gcloud_bin = shutil.which("gcloud")
    gac_env = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    gac_exists = bool(gac_env and pathlib.Path(gac_env).expanduser().is_file())
    adc_default_path = pathlib.Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    adc_default_exists = adc_default_path.is_file()
    adc_quota_project: str | None = None
    if adc_default_exists:
        try:
            adc_json = json.loads(adc_default_path.read_text(encoding="utf-8"))
            if isinstance(adc_json, dict) and isinstance(adc_json.get("quota_project_id"), str):
                adc_quota_project = adc_json["quota_project_id"]
        except (OSError, json.JSONDecodeError):
            adc_quota_project = None

    tracked, tracked_endpoints = _collect_tracked_sessions(runs_dir, sessions_dir)
    orphans = find_orphans(live_sessions, tracked, tracked_endpoints=tracked_endpoints)

    report = {
        "colab_bin": colab_bin_path,
        "colab_version": colab_version,
        "driver_error": driver_error,
        "auth_flag": getattr(driver, "auth", None) if driver is not None else None,
        "public_api_flag": getattr(driver, "public_api", None) if driver is not None else None,
        "whoami": whoami_data,
        "api_access": api_data,
        "cached_settings": cached_settings,
        "adc": {
            "gcloud_bin": gcloud_bin,
            "google_application_credentials": gac_env,
            "google_application_credentials_exists": gac_exists,
            "gcloud_adc_path": str(adc_default_path),
            "gcloud_adc_exists": adc_default_exists,
            "gcloud_adc_quota_project": adc_quota_project,
        },
        "usage": usage_data,
        "usage_error": usage_error,
        "live_sessions": [
            {
                "name": s.name,
                "endpoint": s.endpoint or s.name,
                "accelerator": s.accelerator,
                "shape": s.shape,
                "status": s.status,
                "is_orphan": s.is_orphan,
            }
            for s in live_sessions
        ],
        "sessions_error": sessions_error,
        "tracked_count": len(tracked),
        "orphans": [
            {
                "name": o.name,
                "endpoint": o.endpoint or o.name,
                "accelerator": o.accelerator,
                "shape": o.shape,
                "status": o.status,
                "is_orphan": o.is_orphan,
            }
            for o in orphans
        ],
        "public_api_migration_needed": not bool(api_data.get("public_api_ok")),
    }

    if as_json:
        print(json.dumps(report, indent=2))
        return 0

    print("=== Colab CLI Doctor (read-only) ===")
    print(f"colab binary:     {colab_bin_path or 'NOT FOUND'}")
    print(f"colab version:    {colab_version or 'unknown'}")
    if driver_error:
        print(f"driver error:     {driver_error}")

    if whoami_data.get("ok"):
        print(
            f"whoami:           provider={whoami_data.get('auth_provider')}  "
            f"email={whoami_data.get('email')}  expires={whoami_data.get('expires_in')}"
        )
        print(
            f"  scopes:         colaboratory={'YES' if whoami_data.get('has_colaboratory_scope') else 'NO'}  "
            f"cloud-platform={'YES' if whoami_data.get('has_cloud_platform_scope') else 'NO'}  "
            f"({len(whoami_data.get('scopes', []))} total)"
        )
    else:
        err_note = whoami_data.get("error") or f"exit={whoami_data.get('returncode')}"
        print(f"whoami:           FAILED ({err_note})")

    pub_label = "OK" if api_data.get("public_api_ok") else ("UNAVAILABLE" if api_data.get("supported") else "UNSUPPORTED/ERROR")
    tun_label = "OK" if api_data.get("tunnel_api_ok") else ("FAILED" if api_data.get("supported") else "UNSUPPORTED/ERROR")
    print(f"Public API:       {pub_label} (colaboratory.googleapis.com)")
    print(f"Tunnel API:       {tun_label} (colab.research.google.com)")
    if cached_settings is not None:
        print(
            f"settings cache:   use_public_api={cached_settings.get('use_public_api')}  "
            f"public_api_supported={cached_settings.get('public_api_supported')}  "
            f"tunnel_api_supported={cached_settings.get('tunnel_api_supported')}"
        )

    print(f"gcloud binary:    {gcloud_bin or 'NOT FOUND'}")
    print(
        f"ADC credentials:  gcloud_adc={'PRESENT' if adc_default_exists else 'MISSING'} "
        f"({adc_default_path})"
        + (f"  quota_project={adc_quota_project}" if adc_quota_project else "")
    )
    if gac_env:
        print(f"  GOOGLE_APPLICATION_CREDENTIALS={gac_env} ({'EXISTS' if gac_exists else 'MISSING'})")

    if usage_data is not None:
        print(
            f"CU balance:       {usage_data['balance']:.2f} CU  "
            f"rate={usage_data['usage_rate']:.2f}/hr  "
            f"active_assignments={usage_data['active_assignments']}"
        )
    elif usage_error:
        print(f"CU balance:       ERROR ({usage_error})")

    print(
        f"Active sessions:  live={len(live_sessions)}  tracked={len(tracked)}  orphans={len(orphans)}"
    )
    if sessions_error:
        print(f"  sessions error: {sessions_error}")
    for s in live_sessions:
        ep = s.endpoint or s.name
        is_orph = any((o.endpoint or o.name) == ep for o in orphans)
        if is_orph:
            tag = " [ORPHAN]"
            disp_status = s.status
        elif s.is_orphan:
            tag = " [tracked-isolated]"
            disp_status = "ACTIVE" if s.status == "ORPHAN" else s.status
        else:
            tag = " [tracked]"
            disp_status = s.status
        print(f"  - {ep}  accel={s.accelerator}  shape={s.shape}  status={disp_status}{tag}")

    if not api_data.get("public_api_ok"):
        print()
        for line in _PR260_MIGRATION_LINES:
            print(line)

    return 0


def _split_double_dash(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1 :]
    return argv, []


def _add_auth_and_api_flags(parser: argparse.ArgumentParser) -> None:
    """Attach `--auth {oauth2,adc}` and `--public-api` / `--no-public-api` to a subparser."""
    parser.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Colab CLI auth strategy ('oauth2' or 'adc').",
    )
    api_grp = parser.add_mutually_exclusive_group()
    api_grp.add_argument(
        "--public-api",
        dest="public_api",
        action="store_true",
        default=None,
        help="Pass --public-api to `colab` (colaboratory.googleapis.com).",
    )
    api_grp.add_argument(
        "--no-public-api",
        dest="public_api",
        action="store_false",
        help="Pass --no-public-api to `colab` (legacy tunnel API).",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cb", description="Google Colab compute CLI for interp_research")
    sub = p.add_subparsers(dest="subcmd", required=True)

    u = sub.add_parser("usage", help="show CU balance, burn rate, VRAM/CU runway table, and local spend")
    u.add_argument("--json", action="store_true")
    _add_auth_and_api_flags(u)

    r = sub.add_parser("run", help="run an ephemeral job on a fresh (or --attach'd) Colab VM")
    r.add_argument("-m", "--module", default=None, help="Python module to run (`python3 -m <module>`)")
    r.add_argument("--cmd", default=None, help="shell command to run via `bash -c`")
    r.add_argument("--gpu", default=None, help="strict GPU name or comma-list (T4,L4,G4,H100,A100,CPU)")
    r.add_argument("--tpu", default=None, help="strict TPU name (V5E1,V6E1)")
    r.add_argument("--min-vram", type=int, default=None, help="auto-select accelerators with >= VRAM GB")
    r.add_argument("--tier", default=None, help="auto-select tier: best-vram | fastest | budget | cpu")
    hm = r.add_mutually_exclusive_group()
    hm.add_argument("--high-mem", dest="high_mem", action="store_true", default=None)
    hm.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    r.add_argument(
        "--attach",
        nargs="?",
        const="auto",
        default=None,
        metavar="ENDPOINT",
        help=(
            "Adopt an existing live Colab runtime (e.g. browser-allocated GPU) instead of calling "
            "POST /tun/m/assign. Omit ENDPOINT or pass 'auto' to auto-select."
        ),
    )
    r.add_argument(
        "--stop-attached",
        action="store_true",
        default=False,
        help="When using --attach, terminate the attached runtime on exit (default: leave alive).",
    )
    r.add_argument(
        "--assign-retries",
        type=int,
        default=None,
        help=(
            "Override COLAB_CLI_ASSIGN_RETRIES (default: 1 for L4/single-GPU, "
            "0 for scarce G4/A100/H100 in multi-GPU fallback)."
        ),
    )
    r.add_argument(
        "--retry-backoff",
        type=float,
        default=None,
        help="Override COLAB_CLI_RETRY_BACKOFF base seconds (clamped >= 10s).",
    )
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
    _add_auth_and_api_flags(r)

    at = sub.add_parser(
        "attach",
        help="adopt a live server-side Colab runtime (e.g. browser-allocated GPU) without POST /tun/m/assign",
    )
    at.add_argument(
        "endpoint",
        nargs="?",
        default=None,
        help="Colab endpoint ID (or unique substring); omit or pass 'auto' to auto-select.",
    )
    at.add_argument("-s", "--session", default=None, help="local session name handle to assign")
    at.add_argument(
        "--config",
        default=None,
        help="target StateStore JSON path (default: runs/colab/.state/<name>.json)",
    )
    at.add_argument(
        "--default-config",
        action="store_true",
        default=False,
        help="also write the adopted entry into ~/.config/colab-cli/sessions.json",
    )
    at.add_argument("--json", action="store_true")
    _add_auth_and_api_flags(at)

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
    su.add_argument("--assign-retries", type=int, default=None, help="Override COLAB_CLI_ASSIGN_RETRIES")
    su.add_argument("--retry-backoff", type=float, default=None, help="Override COLAB_CLI_RETRY_BACKOFF (clamped >= 10s)")
    su.add_argument("--dry-run", action="store_true")
    _add_auth_and_api_flags(su)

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
    _add_auth_and_api_flags(se)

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
    _add_auth_and_api_flags(ssh_p)

    ska = ssub.add_parser("keepalive", help="ping a warm kernel to refresh watchdog and Colab server keepalive")
    ska.add_argument("name")
    ska.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_EXEC_TOUCH_TIMEOUT_S,
        help=f"Hard local wall-clock timeout in seconds (default: {int(DEFAULT_EXEC_TOUCH_TIMEOUT_S)})",
    )
    _add_auth_and_api_flags(ska)

    sst = ssub.add_parser("status", help="show persistent session status")
    sst.add_argument("name", nargs="?", default=None)
    _add_auth_and_api_flags(sst)

    ssp = ssub.add_parser("stop", help="stop a persistent session")
    ssp.add_argument("name")
    ssp.add_argument("--force", action="store_true")
    _add_auth_and_api_flags(ssp)

    sr = ssub.add_parser("reap", help="stop idle-expired persistent sessions")
    _add_auth_and_api_flags(sr)

    ls_p = sub.add_parser("ls", help="list live Colab sessions and recent local jobs")
    _add_auth_and_api_flags(ls_p)

    st = sub.add_parser("status", help="inspect job/session status and heartbeat liveness")
    st.add_argument("target")
    _add_auth_and_api_flags(st)

    lg = sub.add_parser("logs", help="show redacted job log tail")
    lg.add_argument("job_id")
    lg.add_argument("-n", "--lines", type=int, default=50)

    gt = sub.add_parser("get", help="download S3 outputs into runs/colab/<job_id>/")
    gt.add_argument("job_id")

    kl = sub.add_parser("kill", help="stop a job or session (refuses COMPUTING/BUSY without --force)")
    kl.add_argument("target")
    kl.add_argument("--force", action="store_true")
    _add_auth_and_api_flags(kl)

    au = sub.add_parser("audit", help="detect untracked/[?] orphan Colab VMs burning CUs")
    au.add_argument("--reap", action="store_true", help="stop all detected orphan sessions")
    au.add_argument("--json", action="store_true")
    _add_auth_and_api_flags(au)

    doc = sub.add_parser(
        "doctor",
        help="read-only diagnostic of colab CLI version, auth/whoami, Public API, ADC/gcloud, and active sessions",
    )
    doc.add_argument("--json", action="store_true")
    _add_auth_and_api_flags(doc)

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

    auth = getattr(args, "auth", None)
    public_api = getattr(args, "public_api", None)
    drv_factory = driver_factory or (
        lambda cfg: ColabDriver(config_path=cfg, auth=auth, public_api=public_api)
    )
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
    if args.subcmd == "attach":
        return cmd_attach(
            args,
            driver_factory=drv_factory,
            state_dir=state_dir,
            sessions_dir=sessions_dir,
        )
    if args.subcmd == "doctor":
        return cmd_doctor(
            driver_factory=drv_factory,
            runs_dir=runs_dir,
            sessions_dir=sessions_dir,
            as_json=args.json,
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
                assign_retries=getattr(args, "assign_retries", None),
                retry_backoff=getattr(args, "retry_backoff", None),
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
