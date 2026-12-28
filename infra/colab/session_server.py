"""Warm-kernel persistent Colab session manager with on-VM idle watchdog."""
from __future__ import annotations

import datetime as dt
import inspect
import json
import os
import pathlib
import shlex
import subprocess
import sys
from typing import Any, Callable, Sequence

from infra.colab.config import (
    DEFAULT_IDLE_MIN,
    SESSIONS_DIR,
    STATE_DIR,
    select_accelerators,
    should_use_high_mem,
    validate_accelerator_list,
)
from infra.colab.driver import (
    ColabDriver,
    ColabQuotaError,
    ColabTimeoutError,
    ExecResult,
    resolve_assign_retry_policy,
)

IDLE_TOUCH_PATH = "/content/.cb_idle_touch"
DEFAULT_SSH_TIMEOUT_S = 60.0
DEFAULT_EXEC_TOUCH_TIMEOUT_S = 30.0
DEFAULT_KERNEL_KEEPALIVE_S = 480.0

_DEAD_RUNTIME_MARKERS = (
    "http 404",
    "endpoint not found",
    "does not expose the /colab/ssh endpoint",
    "appears to be lost",
    "not found. run `colab sessions`",
)


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def read_endpoint_from_state(config_path: pathlib.Path, session_name: str) -> str | None:
    """Extract the assigned Colab endpoint ID from an isolated `colab-cli` state JSON."""
    if not config_path.is_file():
        return None
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(session_name)
    if isinstance(entry, dict):
        ep = entry.get("endpoint")
        if isinstance(ep, str) and ep.strip():
            return ep.strip()
    return None


def is_dead_runtime_result(res: ExecResult) -> bool:
    """Return True if an exec/ssh result indicates a terminated/pruned Colab runtime."""
    if res.returncode == 0:
        return False
    out = res.stdout.decode("utf-8", errors="replace") if isinstance(res.stdout, bytes) else (res.stdout or "")
    err = res.stderr.decode("utf-8", errors="replace") if isinstance(res.stderr, bytes) else (res.stderr or "")
    low = f"{err}\n{out}".lower()
    return any(m in low for m in _DEAD_RUNTIME_MARKERS)


def _best_effort_stop(driver: ColabDriver, name: str) -> None:
    try:
        driver.stop(name)
    except Exception as stop_exc:
        print(f"[cb session] warning: cleanup stop for {name!r} failed: {stop_exc}", file=sys.stderr)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _utc_iso(ts: dt.datetime | None = None) -> str:
    return (ts or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(text: str) -> dt.datetime:
    return dt.datetime.strptime(text.rstrip("Z"), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def session_record_path(name: str, sessions_dir: pathlib.Path = SESSIONS_DIR) -> pathlib.Path:
    return sessions_dir / f"{name}.json"


def session_state_path(name: str, state_dir: pathlib.Path = STATE_DIR) -> pathlib.Path:
    return state_dir / f"session-{name}.json"


def load_session_record(name: str, sessions_dir: pathlib.Path = SESSIONS_DIR) -> dict:
    p = session_record_path(name, sessions_dir)
    if not p.is_file():
        raise FileNotFoundError(
            f"Unknown Colab persistent session {name!r} (no record at {p}). "
            "Create one with `cb session up <name>`."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def save_session_record(record: dict, sessions_dir: pathlib.Path = SESSIONS_DIR) -> pathlib.Path:
    sessions_dir.mkdir(parents=True, exist_ok=True)
    p = session_record_path(record["name"], sessions_dir)
    p.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return p


def list_session_records(sessions_dir: pathlib.Path = SESSIONS_DIR) -> list[dict]:
    if not sessions_dir.is_dir():
        return []
    out: list[dict] = []
    for p in sorted(sessions_dir.glob("*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _watchdog_bootstrap_code(idle_min: int) -> str:
    """Python snippet run inside the warm kernel to install an on-VM idle watchdog."""
    idle_sec = max(60, int(idle_min * 60))
    return f"""
import os, pathlib, signal, subprocess, sys, time

touch_path = pathlib.Path("/content/.cb_idle_touch")
touch_path.write_text(str(time.time()), encoding="utf-8")
kernel_pid = os.getpid()

pid_path = pathlib.Path("/content/.cb_idle_watchdog.pid")
if pid_path.is_file():
    try:
        old_pid = int(pid_path.read_text(encoding="utf-8").strip())
        if old_pid > 1 and old_pid != os.getpid():
            os.kill(old_pid, signal.SIGTERM)
    except Exception:
        pass

watchdog_py = pathlib.Path("/content/.cb_idle_watchdog.py")
watchdog_py.write_text('''
import os, pathlib, signal, sys, time

kernel_pid = int(sys.argv[1])
idle_sec = int(sys.argv[2])
touch_path = pathlib.Path("/content/.cb_idle_touch")
expired_path = pathlib.Path("/content/.cb_idle_expired")
pid_path = pathlib.Path("/content/.cb_idle_watchdog.pid")
pid_path.write_text(str(os.getpid()), encoding="utf-8")

while True:
    time.sleep(60)
    try:
        os.kill(kernel_pid, 0)
    except ProcessLookupError:
        break
    if not touch_path.is_file():
        continue
    age = time.time() - touch_path.stat().st_mtime
    if age >= idle_sec:
        expired_path.write_text(f"idle_expired_after={{int(age)}}s\\n", encoding="utf-8")
        try:
            os.kill(kernel_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        break
''', encoding="utf-8")

subprocess.Popen(
    [sys.executable, str(watchdog_py), str(kernel_pid), "{idle_sec}"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print(f"CB_IDLE_WATCHDOG_ARMED pid={{kernel_pid}} idle_min={idle_min}")
""".strip()


_TOUCH_SNIPPET = """
import pathlib, time
pathlib.Path("/content/.cb_idle_touch").write_text(str(time.time()), encoding="utf-8")
""".strip()


def resolve_candidates(
    *,
    gpu: str | None = None,
    min_vram: int | None = None,
    tier: str | None = None,
) -> list[str]:
    if gpu is not None:
        return validate_accelerator_list(gpu)
    return select_accelerators(min_vram_gb=min_vram, tier=tier)


def try_reconcile_post_error_assignment(
    driver: ColabDriver,
    session_name: str,
    accel: str,
    before_endpoints: set[str],
) -> str | None:
    """Reconcile a newly appeared server assignment after a 503/timeout/connection error.

    When Google GFE cuts off `POST /tun/m/assign` at 30.0s, the VM frequently finishes
    booting 0.5-8s later on the server. If `driver.sessions()` shows a NEW endpoint whose
    accelerator matches `accel`, adopt its `runtimeProxyInfo` into `session_name` and
    return the adopted endpoint ID. Otherwise return `None`.
    """
    if not (hasattr(driver, "sessions") and hasattr(driver, "adopt_assignment")):
        return None
    try:
        after_sessions = driver.sessions()
    except Exception:
        return None
    target_accel = accel.upper()
    matches = [
        s
        for s in after_sessions
        if (s.endpoint or s.name) not in before_endpoints
        and s.accelerator.upper() == target_accel
    ]
    if not matches:
        return None
    chosen = matches[-1]
    endpoint = chosen.endpoint or chosen.name
    try:
        driver.adopt_assignment(endpoint, session_name)
    except Exception as exc:
        print(
            f"[cb] Warning: detected post-error assignment {endpoint} ({target_accel}) "
            f"but adoption failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    print(
        f"[cb] Reconciled post-error assignment {endpoint} ({target_accel}) "
        f"into session {session_name!r}",
        file=sys.stderr,
        flush=True,
    )
    return endpoint


def snapshot_live_endpoints(driver: ColabDriver) -> tuple[bool, set[str]]:
    """Best-effort snapshot of currently active server endpoints before calling `driver.new`."""
    if not hasattr(driver, "sessions"):
        return False, set()
    try:
        live = driver.sessions()
    except Exception:
        return False, set()
    return True, {s.endpoint or s.name for s in live}


def session_up(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str,
    *,
    gpu: str | None = None,
    min_vram: int | None = None,
    tier: str | None = None,
    high_mem: bool | None = None,
    idle_min: int = DEFAULT_IDLE_MIN,
    assign_retries: int | None = None,
    retry_backoff: float | None = None,
    dry_run: bool = False,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
    state_dir: pathlib.Path = STATE_DIR,
) -> dict:
    """Provision a persistent warm-kernel Colab session with idle auto-watchdog."""
    if not name or not name.strip():
        raise ValueError("Session name must be non-empty.")
    if idle_min <= 0:
        raise ValueError(f"idle_min must be > 0, got {idle_min}")

    candidates = resolve_candidates(gpu=gpu, min_vram=min_vram, tier=tier)
    cfg_path = session_state_path(name, state_dir)

    if dry_run:
        return {
            "dry_run": True,
            "name": name,
            "candidates": candidates,
            "high_mem_by_candidate": {c: should_use_high_mem(c, high_mem) for c in candidates},
            "idle_min": idle_min,
            "assign_retries": assign_retries,
            "config_path": str(cfg_path),
        }

    driver = driver_factory(cfg_path)
    cu_before = driver.usage().balance

    allocated: str | None = None
    attempts: list[tuple[str, str]] = []
    accepts_retries = _accepts_kwarg(driver.new, "assign_retries")
    accepts_backoff = _accepts_kwarg(driver.new, "retry_backoff")
    for accel in candidates:
        snapshot_ok, before_endpoints = snapshot_live_endpoints(driver)
        eff_retries, eff_backoff = resolve_assign_retry_policy(
            accel,
            num_candidates=len(candidates),
            assign_retries=assign_retries,
            retry_backoff=retry_backoff,
        )
        try:
            new_kwargs: dict[str, Any] = {"accelerator": accel, "high_mem": high_mem}
            if accepts_retries:
                new_kwargs["assign_retries"] = eff_retries
            if accepts_backoff:
                new_kwargs["retry_backoff"] = eff_backoff
            driver.new(name, **new_kwargs)
            allocated = accel
            break
        except ColabQuotaError as exc:
            if snapshot_ok:
                reconciled = try_reconcile_post_error_assignment(
                    driver, name, accel, before_endpoints
                )
                if reconciled is not None:
                    allocated = accel
                    break
            attempts.append((accel, str(exc)))
            continue
        except (ColabTimeoutError, subprocess.TimeoutExpired):
            if snapshot_ok:
                reconciled = try_reconcile_post_error_assignment(
                    driver, name, accel, before_endpoints
                )
                if reconciled is not None:
                    allocated = accel
                    break
            # A timed-out assign may have succeeded server-side right at the boundary.
            _best_effort_stop(driver, name)
            raise
        except KeyboardInterrupt:
            _best_effort_stop(driver, name)
            raise

    if allocated is None:
        detail = "; ".join(f"{a}: {msg}" for a, msg in attempts)
        raise ColabQuotaError(
            f"All candidate accelerators failed for session {name!r}: {detail}"
        )

    try:
        wd_res = driver.exec_code(
            name,
            _watchdog_bootstrap_code(idle_min),
            timeout=60.0,
            process_timeout=120.0,
            check=True,
        )
    except BaseException:
        # Never leave a newly allocated VM orphaned if watchdog arming fails or is interrupted.
        _best_effort_stop(driver, name)
        raise

    now_iso = _utc_iso()
    endpoint = read_endpoint_from_state(cfg_path, name)
    record = {
        "name": name,
        "accelerator": allocated,
        "candidates": candidates,
        "high_mem": should_use_high_mem(allocated, high_mem),
        "idle_min": idle_min,
        "config_path": str(cfg_path),
        "endpoint": endpoint,
        "created_utc": now_iso,
        "last_activity_utc": now_iso,
        "last_kernel_activity_utc": now_iso,
        "cu_before": cu_before,
        "state": "ACTIVE",
        "watchdog_output": wd_res.stdout.strip(),
    }
    save_session_record(record, sessions_dir)
    return record


def session_exec(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str,
    *,
    code: str | None = None,
    file_path: str | pathlib.Path | None = None,
    timeout: float = 0.0,
    process_timeout: float | None = None,
    env: dict[str, str] | None = None,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> ExecResult:
    """Execute Python code or a local file in a warm persistent kernel."""
    if (code is None) == (file_path is None):
        raise ValueError("Provide exactly one of `code` or `file_path`.")
    rec = load_session_record(name, sessions_dir)
    if rec.get("state") != "ACTIVE":
        raise RuntimeError(f"Session {name!r} is not ACTIVE (state={rec.get('state')!r}).")

    eff_proc_timeout: float | None = (
        float(process_timeout) if (process_timeout is not None and process_timeout > 0) else None
    )

    driver = driver_factory(pathlib.Path(rec["config_path"]))
    # Touch idle timer in the warm kernel before executing user code.
    driver.exec_code(
        name,
        _TOUCH_SNIPPET,
        timeout=30.0,
        process_timeout=DEFAULT_EXEC_TOUCH_TIMEOUT_S,
        check=False,
    )

    if file_path is not None:
        res = driver.exec_file(
            name,
            file_path,
            timeout=timeout,
            env=env,
            process_timeout=eff_proc_timeout,
            check=False,
        )
    else:
        res = driver.exec_code(
            name,
            code or "",
            timeout=timeout,
            env=env,
            process_timeout=eff_proc_timeout,
            check=False,
        )

    if not is_dead_runtime_result(res):
        now_iso = _utc_iso()
        rec["last_activity_utc"] = now_iso
        rec["last_kernel_activity_utc"] = now_iso
        save_session_record(rec, sessions_dir)
    return res


def session_keepalive(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str,
    *,
    process_timeout: float | None = DEFAULT_EXEC_TOUCH_TIMEOUT_S,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> ExecResult:
    """Ping the warm Jupyter kernel to refresh both on-VM watchdog and Colab server keepalive."""
    rec = load_session_record(name, sessions_dir)
    if rec.get("state") != "ACTIVE":
        raise RuntimeError(f"Session {name!r} is not ACTIVE (state={rec.get('state')!r}).")
    eff_proc_timeout: float | None = (
        float(process_timeout) if (process_timeout is not None and process_timeout > 0) else None
    )
    driver = driver_factory(pathlib.Path(rec["config_path"]))
    res = driver.exec_code(
        name,
        _TOUCH_SNIPPET,
        timeout=15.0,
        process_timeout=eff_proc_timeout,
        check=False,
    )
    if res.returncode == 0:
        now_iso = _utc_iso()
        rec["last_activity_utc"] = now_iso
        rec["last_kernel_activity_utc"] = now_iso
        rec.pop("last_ssh_error", None)
        save_session_record(rec, sessions_dir)
    return res


_SHELL_BINARIES = frozenset({"bash", "sh", "/bin/bash", "/bin/sh"})
_SHELL_CMD_FLAGS = frozenset({"-c", "-lc", "-cl"})


def build_ssh_idle_touch_cmd(
    cmd: Sequence[str],
    *,
    touch_path: str = IDLE_TOUCH_PATH,
) -> list[str]:
    """Wrap an SSH command so it silently refreshes `/content/.cb_idle_touch` on the VM.

    stdout and stderr of the touch side-effect are redirected to `/dev/null`, preserving raw
    binary streams (e.g., `tar -czf -`) and the wrapped command's exact exit status.
    """
    if not cmd:
        raise ValueError("One-shot command is required for `cb session ssh <name> -- <cmd>`.")
    touch_stmt = f"touch {shlex.quote(touch_path)} >/dev/null 2>&1 || true"
    cmd_list = list(cmd)
    if len(cmd_list) >= 3 and cmd_list[0] in _SHELL_BINARIES and cmd_list[1] in _SHELL_CMD_FLAGS:
        script = cmd_list[2]
        wrapped = f"{touch_stmt}; {script}" if script.strip() else touch_stmt
        return [cmd_list[0], cmd_list[1], wrapped, *cmd_list[3:]]
    return ["sh", "-c", f"{touch_stmt}; exec {shlex.join(cmd_list)}"]


def session_ssh(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str,
    cmd: list[str],
    *,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
    binary: bool = False,
    text: bool | None = None,
    touch_idle: bool = True,
    process_timeout: float | None = DEFAULT_SSH_TIMEOUT_S,
    kernel_keepalive_s: float | None = DEFAULT_KERNEL_KEEPALIVE_S,
) -> ExecResult:
    """Run a one-shot shell command on a persistent Colab session."""
    if not cmd:
        raise ValueError("One-shot command is required for `cb session ssh <name> -- <cmd>`.")
    if text is not None:
        if binary and text:
            raise ValueError("Conflicting arguments: binary=True and text=True.")
        use_binary = not text
    else:
        use_binary = bool(binary)
    rec = load_session_record(name, sessions_dir)
    if rec.get("state") != "ACTIVE":
        raise RuntimeError(f"Session {name!r} is not ACTIVE (state={rec.get('state')!r}).")
    eff_proc_timeout: float | None = (
        float(process_timeout) if (process_timeout is not None and process_timeout > 0) else None
    )
    driver = driver_factory(pathlib.Path(rec["config_path"]))

    # Best-effort throttled Jupyter kernel keepalive so SSH-only runs still refresh
    # Colab's server-side kernel activity timer and runtime proxy token.
    last_ka_ts = rec.get("last_kernel_activity_utc")
    if kernel_keepalive_s is not None and kernel_keepalive_s > 0 and last_ka_ts:
        now_dt = _utc_now()
        since_candidates: list[float] = []
        for raw_ts in (last_ka_ts, rec.get("last_kernel_keepalive_attempt_utc")):
            if not raw_ts:
                continue
            try:
                since_candidates.append(max(0.0, (now_dt - _parse_utc(raw_ts)).total_seconds()))
            except (ValueError, TypeError, AttributeError):
                continue
        since_kernel = min(since_candidates) if since_candidates else float(kernel_keepalive_s)
        if since_kernel >= float(kernel_keepalive_s):
            rec["last_kernel_keepalive_attempt_utc"] = _utc_iso(now_dt)
            save_session_record(rec, sessions_dir)
            ka_proc_timeout = (
                min(15.0, eff_proc_timeout * 0.5) if eff_proc_timeout is not None else 15.0
            )
            ka_idle_timeout = min(15.0, ka_proc_timeout)
            try:
                ka_res = driver.exec_code(
                    name,
                    _TOUCH_SNIPPET,
                    timeout=ka_idle_timeout,
                    process_timeout=ka_proc_timeout,
                    check=False,
                )
                if ka_res.returncode == 0:
                    rec["last_kernel_activity_utc"] = _utc_iso()
            except Exception:
                # Never block or break SSH if the kernel is busy or momentarily unreachable.
                pass

    effective_cmd = build_ssh_idle_touch_cmd(cmd) if touch_idle else list(cmd)
    if use_binary:
        res = driver.ssh_cmd(
            name,
            effective_cmd,
            process_timeout=eff_proc_timeout,
            check=False,
            binary=True,
        )
    else:
        res = driver.ssh_cmd(
            name,
            effective_cmd,
            process_timeout=eff_proc_timeout,
            check=False,
        )
    if is_dead_runtime_result(res):
        rec["last_ssh_error"] = "runtime_lost_or_404"
    else:
        rec["last_activity_utc"] = _utc_iso()
        rec.pop("last_ssh_error", None)
    save_session_record(rec, sessions_dir)
    return res


def session_status(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str | None = None,
    *,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> list[dict]:
    """Return status dicts for one session or all tracked persistent sessions."""
    records = [load_session_record(name, sessions_dir)] if name else list_session_records(sessions_dir)
    now = _utc_now()
    out: list[dict] = []
    for rec in records:
        last_dt = _parse_utc(rec["last_activity_utc"])
        idle_s = max(0.0, (now - last_dt).total_seconds())
        live_status = ""
        if rec.get("state") == "ACTIVE":
            driver = driver_factory(pathlib.Path(rec["config_path"]))
            try:
                live_status = driver.status(rec["name"])
            except Exception as exc:
                live_status = f"error: {exc}"
        out.append(
            {
                **rec,
                "idle_seconds": round(idle_s, 1),
                "idle_expired_local": idle_s >= float(rec.get("idle_min", DEFAULT_IDLE_MIN)) * 60.0,
                "live_status": live_status,
            }
        )
    return out


def session_stop(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    name: str,
    *,
    force: bool = False,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> dict:
    """Stop a persistent Colab session; refuses if live status reports BUSY unless `--force`."""
    rec = load_session_record(name, sessions_dir)
    driver = driver_factory(pathlib.Path(rec["config_path"]))

    if not force and rec.get("state") == "ACTIVE":
        try:
            st_text = driver.status(name)
        except Exception:
            st_text = ""
        if "BUSY" in st_text.upper():
            raise RuntimeError(
                f"REFUSED stopping session {name!r}: kernel reports BUSY ({st_text.strip()}). "
                "Re-run with --force to terminate an active kernel."
            )

    driver.stop(name)
    cu_after = driver.usage().balance
    cu_before = float(rec.get("cu_before", cu_after))
    rec["state"] = "STOPPED"
    rec["stopped_utc"] = _utc_iso()
    rec["cu_after"] = cu_after
    rec["cu_spent"] = round(cu_before - cu_after, 4)
    save_session_record(rec, sessions_dir)
    return rec


def session_reap(
    driver_factory: Callable[[pathlib.Path], ColabDriver],
    *,
    now_utc: dt.datetime | None = None,
    sessions_dir: pathlib.Path = SESSIONS_DIR,
) -> list[dict]:
    """Stop tracked ACTIVE sessions whose local idle time exceeded `idle_min`."""
    now = now_utc or _utc_now()
    reaped: list[dict] = []
    for rec in list_session_records(sessions_dir):
        if rec.get("state") != "ACTIVE":
            continue
        if rec.get("attached"):
            # Never auto-reap browser-attached runtimes adopted via `cb attach`.
            continue
        last_dt = _parse_utc(rec["last_activity_utc"])
        idle_limit_s = float(rec.get("idle_min", DEFAULT_IDLE_MIN)) * 60.0
        if (now - last_dt).total_seconds() >= idle_limit_s:
            try:
                stopped = session_stop(driver_factory, rec["name"], force=True, sessions_dir=sessions_dir)
                reaped.append(stopped)
            except Exception as exc:
                print(f"[session reap] failed to stop {rec['name']}: {exc}", file=sys.stderr)
    return reaped
