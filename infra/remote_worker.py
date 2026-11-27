#!/usr/bin/env python3
"""Universal On-VM Keepalive & Progress Wrapper (zero non-stdlib dependencies).

Runs one or more sequential shell commands (via repeated `--cmd` or a `--manifest` JSON)
while:
  1. Touching `/content/.cb_idle_touch` every 15s on a background daemon thread
     (silently ignored on Vast/AWS where `/content` does not exist, or configurable
     via `--touch-path`) to permanently prevent Colab watchdog split-brain.
  2. Enforcing `PYTHONUNBUFFERED=1`, `OPENBLAS_NUM_THREADS=8`, `OMP_NUM_THREADS=8`,
     and `MKL_NUM_THREADS=8` (configurable `--blas-threads`).
  3. Atomically maintaining `<state-dir>/progress.json` at startup, between steps,
     and on completion/failure, plus an `ALL_DONE` or `FAILED` sentinel file.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence

DEFAULT_TOUCH_PATH = "/content/.cb_idle_touch"
DEFAULT_TOUCH_INTERVAL_S = 15.0
DEFAULT_BLAS_THREADS = 8

_BLAS_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclasses.dataclass(frozen=True)
class WorkerStep:
    name: str
    cmd: str | list[str]


def atomic_write_text(path: pathlib.Path, text: str) -> pathlib.Path:
    """Write text atomically via temp file + `os.replace` so readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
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


def atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> pathlib.Path:
    return atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def load_steps(
    cmds: Sequence[str] = (),
    *,
    step_names: Sequence[str] = (),
    manifest_path: str | pathlib.Path | None = None,
) -> list[WorkerStep]:
    """Parse steps from `--manifest` JSON and/or repeated `--cmd` arguments."""
    steps: list[WorkerStep] = []

    if manifest_path is not None:
        raw = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
        items = raw.get("steps") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError(f"Manifest {manifest_path} must be a JSON list or an object with a 'steps' list.")
        for idx, item in enumerate(items, start=1):
            if isinstance(item, str):
                if not item.strip():
                    raise ValueError(f"Empty command string at manifest index {idx - 1}")
                steps.append(WorkerStep(name=f"step_{len(steps) + 1:02d}", cmd=item))
            elif isinstance(item, dict):
                cmd = item.get("cmd")
                if not cmd or (isinstance(cmd, str) and not cmd.strip()) or (
                    isinstance(cmd, list) and not all(isinstance(x, str) for x in cmd)
                ):
                    raise ValueError(f"Invalid 'cmd' at manifest index {idx - 1}: {item!r}")
                name = str(item.get("name") or f"step_{len(steps) + 1:02d}")
                steps.append(WorkerStep(name=name, cmd=cmd))
            else:
                raise ValueError(f"Unsupported manifest entry at index {idx - 1}: {item!r}")

    if step_names and len(step_names) != len(cmds):
        raise ValueError(
            f"--step-name count ({len(step_names)}) must match --cmd count ({len(cmds)})."
        )

    for idx, cmd_str in enumerate(cmds):
        if not cmd_str or not cmd_str.strip():
            raise ValueError(f"Empty --cmd at index {idx}")
        name = step_names[idx] if step_names else f"step_{len(steps) + 1:02d}"
        steps.append(WorkerStep(name=name, cmd=cmd_str))

    if not steps:
        raise ValueError("Provide at least one command via --cmd or --manifest.")

    # Ensure unique step names so step_timings_sec never collides silently.
    seen: dict[str, int] = {}
    unique_steps: list[WorkerStep] = []
    for st in steps:
        cnt = seen.get(st.name, 0) + 1
        seen[st.name] = cnt
        final_name = st.name if cnt == 1 else f"{st.name}_{cnt}"
        unique_steps.append(WorkerStep(name=final_name, cmd=st.cmd))
    return unique_steps


def build_worker_env(
    *,
    blas_threads: int = DEFAULT_BLAS_THREADS,
    extra_env: Sequence[str] = (),
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct child environment enforcing PYTHONUNBUFFERED=1 and BLAS/OpenMP caps."""
    if blas_threads < 1:
        raise ValueError(f"blas_threads must be >= 1, got {blas_threads}")
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONUNBUFFERED"] = "1"
    val = str(int(blas_threads))
    for key in _BLAS_ENV_KEYS:
        env[key] = val
    for pair in extra_env:
        if "=" not in pair:
            raise ValueError(f"Invalid --env entry (expected KEY=VALUE): {pair!r}")
        k, v = pair.split("=", 1)
        if not k:
            raise ValueError(f"Empty key in --env entry: {pair!r}")
        env[k] = v
    return env


class _IdleTouchKeepalive:
    """Background daemon thread touching `/content/.cb_idle_touch` every N seconds."""

    def __init__(self, touch_path: str | pathlib.Path, interval_s: float = DEFAULT_TOUCH_INTERVAL_S):
        self.touch_path = pathlib.Path(touch_path)
        self.interval_s = max(0.05, float(interval_s))
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self.touch_count = 0

    def _touch_once(self) -> bool:
        try:
            if not self.touch_path.parent.is_dir():
                return False
            self.touch_path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            self.touch_count += 1
            return True
        except OSError:
            return False

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            self._touch_once()
            self._stop_ev.wait(self.interval_s)

    def start(self) -> None:
        self._touch_once()
        self._thread = threading.Thread(target=self._loop, name="cb-idle-keepalive", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def run_worker(
    steps: Sequence[WorkerStep],
    *,
    state_dir: str | pathlib.Path = ".",
    cwd: str | pathlib.Path | None = None,
    touch_path: str | pathlib.Path = DEFAULT_TOUCH_PATH,
    touch_interval_s: float = DEFAULT_TOUCH_INTERVAL_S,
    blas_threads: int = DEFAULT_BLAS_THREADS,
    extra_env: Sequence[str] = (),
    log_file: str | pathlib.Path | None = None,
    shell_bin: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute sequential steps with background idle keepalive and atomic progress/sentinels."""
    if not steps:
        raise ValueError("steps must be non-empty.")

    sdir = pathlib.Path(state_dir).expanduser().resolve()
    sdir.mkdir(parents=True, exist_ok=True)
    work_cwd = pathlib.Path(cwd).expanduser().resolve() if cwd else pathlib.Path.cwd()
    progress_path = sdir / "progress.json"
    done_sentinel = sdir / "ALL_DONE"
    fail_sentinel = sdir / "FAILED"

    # Clear stale completion sentinels from any previous run.
    done_sentinel.unlink(missing_ok=True)
    fail_sentinel.unlink(missing_ok=True)

    env = build_worker_env(blas_threads=blas_threads, extra_env=extra_env)
    resolved_shell = shell_bin or ("/bin/bash" if os.path.isfile("/bin/bash") else "/bin/sh")

    utc_started = _utc_iso()
    t_total = time.monotonic()
    keepalive = _IdleTouchKeepalive(touch_path=touch_path, interval_s=touch_interval_s)

    progress: dict[str, Any] = {
        "status": "running",
        "pid": os.getpid(),
        "current_step": steps[0].name,
        "step_index": 0,
        "total_steps": len(steps),
        "completed_steps": [],
        "failed_step": None,
        "step_timings_sec": {},
        "step_exit_codes": {},
        "exit_code": None,
        "blas_threads": int(blas_threads),
        "touch_path": str(touch_path),
        "touch_count": 0,
        "utc_started": utc_started,
        "utc_updated": utc_started,
        "utc_finished": None,
        "total_elapsed_sec": 0.0,
    }

    active_proc: list[subprocess.Popen[Any] | None] = [None]
    received_signal: list[int | None] = [None]

    def _on_signal(signum: int, _frame: Any) -> None:
        received_signal[0] = signum
        proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass

    install_signals = threading.current_thread() is threading.main_thread()
    old_sigterm = old_sigint = None
    if install_signals:
        old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
        old_sigint = signal.signal(signal.SIGINT, _on_signal)

    log_fh = None
    final_rc = 0
    try:
        if log_file is not None:
            lp = pathlib.Path(log_file).expanduser()
            lp.parent.mkdir(parents=True, exist_ok=True)
            log_fh = open(lp, "wb")

        keepalive.start()
        progress["touch_count"] = keepalive.touch_count
        atomic_write_json(progress_path, progress)

        for idx, step in enumerate(steps):
            progress["current_step"] = step.name
            progress["step_index"] = idx
            progress["touch_count"] = keepalive.touch_count
            progress["utc_updated"] = _utc_iso()
            progress["total_elapsed_sec"] = round(time.monotonic() - t_total, 3)
            atomic_write_json(progress_path, progress)

            t_step = time.monotonic()
            argv: list[str]
            if isinstance(step.cmd, str):
                argv = [resolved_shell, "-c", step.cmd]
            else:
                argv = list(step.cmd)

            stdout_target = log_fh if log_fh is not None else None
            stderr_target = subprocess.STDOUT if log_fh is not None else None

            proc = subprocess.Popen(
                argv,
                cwd=str(work_cwd),
                env=env,
                stdout=stdout_target,
                stderr=stderr_target,
                start_new_session=True,
            )
            active_proc[0] = proc
            rc = int(proc.wait())
            active_proc[0] = None

            step_elapsed = round(time.monotonic() - t_step, 3)
            progress["step_timings_sec"][step.name] = step_elapsed
            progress["step_exit_codes"][step.name] = rc
            progress["touch_count"] = keepalive.touch_count
            progress["utc_updated"] = _utc_iso()
            progress["total_elapsed_sec"] = round(time.monotonic() - t_total, 3)

            if received_signal[0] is not None:
                final_rc = 128 + int(received_signal[0])
                progress["status"] = "FAILED"
                progress["failed_step"] = step.name
                progress["exit_code"] = final_rc
                progress["utc_finished"] = _utc_iso()
                atomic_write_json(progress_path, progress)
                atomic_write_text(
                    fail_sentinel,
                    f"FAILED step={step.name} exit_code={final_rc} signal={received_signal[0]} utc={progress['utc_finished']}\n",
                )
                return final_rc, progress

            if rc != 0:
                final_rc = rc
                progress["status"] = "FAILED"
                progress["failed_step"] = step.name
                progress["exit_code"] = final_rc
                progress["utc_finished"] = _utc_iso()
                atomic_write_json(progress_path, progress)
                atomic_write_text(
                    fail_sentinel,
                    f"FAILED step={step.name} exit_code={final_rc} utc={progress['utc_finished']}\n",
                )
                return final_rc, progress

            progress["completed_steps"].append(step.name)
            atomic_write_json(progress_path, progress)

        progress["status"] = "ALL_DONE"
        progress["current_step"] = None
        progress["step_index"] = len(steps)
        progress["exit_code"] = 0
        progress["touch_count"] = keepalive.touch_count
        progress["utc_finished"] = _utc_iso()
        progress["utc_updated"] = progress["utc_finished"]
        progress["total_elapsed_sec"] = round(time.monotonic() - t_total, 3)
        atomic_write_json(progress_path, progress)
        atomic_write_text(
            done_sentinel,
            f"ALL_DONE exit_code=0 steps={len(steps)} elapsed_sec={progress['total_elapsed_sec']} utc={progress['utc_finished']}\n",
        )
        return 0, progress
    finally:
        keepalive.stop()
        if log_fh is not None:
            log_fh.close()
        if install_signals:
            if old_sigterm is not None:
                signal.signal(signal.SIGTERM, old_sigterm)
            if old_sigint is not None:
                signal.signal(signal.SIGINT, old_sigint)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="remote_worker",
        description="Universal on-VM keepalive & atomic progress wrapper for Colab/Vast/AWS runs.",
    )
    p.add_argument("--cmd", action="append", default=[], help="Shell command step to execute (repeatable)")
    p.add_argument("--step-name", action="append", default=[], help="Optional name for each --cmd step (repeatable)")
    p.add_argument("--manifest", default=None, help="JSON manifest file listing sequential steps")
    p.add_argument("--state-dir", "--out-dir", dest="state_dir", default=".", help="Directory for progress.json and ALL_DONE/FAILED sentinels")
    p.add_argument("--cwd", default=None, help="Working directory for executed commands")
    p.add_argument("--touch-path", default=DEFAULT_TOUCH_PATH, help="Idle-watchdog touch file path (default: /content/.cb_idle_touch)")
    p.add_argument("--touch-interval", type=float, default=DEFAULT_TOUCH_INTERVAL_S, help="Keepalive touch interval seconds (default: 15)")
    p.add_argument("--blas-threads", type=int, default=DEFAULT_BLAS_THREADS, help="Thread cap for OPENBLAS/OMP/MKL (default: 8)")
    p.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env override (repeatable)")
    p.add_argument("--log-file", default=None, help="Optional file to capture combined stdout/stderr")
    p.add_argument("--shell", default=None, help="Shell binary used for string commands (default: /bin/bash or /bin/sh)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    steps = load_steps(cmds=args.cmd, step_names=args.step_name, manifest_path=args.manifest)
    rc, _progress = run_worker(
        steps,
        state_dir=args.state_dir,
        cwd=args.cwd,
        touch_path=args.touch_path,
        touch_interval_s=args.touch_interval,
        blas_threads=args.blas_threads,
        extra_env=args.env,
        log_file=args.log_file,
        shell_bin=args.shell,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
