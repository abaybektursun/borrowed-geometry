"""Subprocess wrapper around the official `colab` CLI (v0.8.0)."""
from __future__ import annotations

import inspect
import os
import pathlib
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from infra.colab.config import (
    DEFAULT_COLAB_BIN,
    VALID_ACCELERATORS,
    should_use_high_mem,
    validate_accelerator,
)
from infra.colab.storage import redact_secrets


class ColabError(RuntimeError):
    """Base error for Colab CLI failures."""


class ColabAuthError(ColabError):
    """Raised on authentication/authorization failure (401/403/missing scopes)."""


class ColabQuotaError(ColabError):
    """Raised when Colab refuses an accelerator allocation (HTTP 400 / 412 / 502 / 503 / 504 / quota / capacity)."""


class ColabTimeoutError(ColabError):
    """Raised when a local `colab` CLI subprocess exceeds its wall-clock timeout."""

    def __init__(self, message: str, *, cmd: Sequence[str], timeout: float):
        super().__init__(message)
        self.cmd = list(cmd)
        self.timeout = float(timeout)


class ColabCommandError(ColabError):
    """Raised when a `colab` CLI command exits non-zero or returns unparseable output."""

    def __init__(self, message: str, *, cmd: Sequence[str], returncode: int, stdout: str, stderr: str):
        super().__init__(message)
        self.cmd = list(cmd)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@dataclass(frozen=True)
class UsageInfo:
    """Parsed output of `colab usage`."""

    balance: float
    usage_rate: float
    active_assignments: int
    raw: str


@dataclass(frozen=True)
class LiveSession:
    """Parsed row from `colab sessions`."""

    name: str
    accelerator: str
    shape: str
    status: str
    is_orphan: bool
    raw: str


@dataclass(frozen=True)
class ExecResult:
    """Result of a `colab exec`, `colab run`, `colab ssh`, or `colab install` call."""

    returncode: int
    stdout: str | bytes
    stderr: str | bytes


_TRANSIENT_AVAIL_STATUS_RE = re.compile(
    r"(?:"
    r"(?:\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:\s+code)?[:=\s]+|\breturned\s+|\bcode[:=\s]+|\berror[:\s]+|\bresponse[:\s]+)(?:502|503|504)\b"
    r"|^\s*(?:502|503|504)\b"
    r"|\b(?:502|503|504)\s+(?:service\s+unavailable|bad\s+gateway|gateway\s+timeout|error)\b"
    r"|\bservice\s+unavailable\b"
    r"|\bbad\s+gateway\b"
    r"|\bgateway\s+timeout\b"
    r"|\btemporarily\s+unavailable\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

_AUTH_STATUS_RE = re.compile(
    r"(?:"
    r"(?:\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:\s+code)?[:=\s]+|\breturned\s+|\bcode[:=\s]+|\berror[:\s]+|\bresponse[:\s]+)(?:401|403)\b"
    r"|^\s*(?:401|403)\b"
    r"|\b(?:401|403)\s+(?:unauthorized|forbidden|unauthenticated|error)\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

_AUTH_MARKERS = (
    "unauthorized",
    "unauthenticated",
    "invalid_grant",
    "oauth",
    "credentials",
    "login required",
    "token expired",
)

_QUOTA_MARKERS = (
    "400",
    "412",
    "502",
    "503",
    "504",
    "precondition failed",
    "quota",
    "capacity",
    "unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "temporarily unavailable",
    "entitlement",
    "cannot connect to gpu",
    "no backend",
    "limit exceeded",
    "not supported for your",
    "insufficient compute",
    "bad request",
    "too many",
    "resource exhausted",
)

_ACCEL_TOKEN_RE = re.compile(r"\b(A100|H100|G4|L4|T4|V5E1|V6E1|CPU)\b", re.IGNORECASE)
_SHAPE_TOKEN_RE = re.compile(r"\b(HIGH[-_ ]?MEM|HIGH[-_ ]?RAM|STANDARD)\b", re.IGNORECASE)
_STATUS_TOKEN_RE = re.compile(r"\b(RUNNING|ACTIVE|IDLE|BUSY|STARTING|STOPPING|ORPHAN)\b", re.IGNORECASE)


def resolve_colab_bin(explicit: str | None = None) -> str:
    """Locate the official `colab` CLI binary, failing loudly if missing."""
    if explicit:
        if not os.path.isfile(explicit) or not os.access(explicit, os.X_OK):
            raise FileNotFoundError(f"colab binary not executable at {explicit!r}")
        return explicit
    found = shutil.which("colab")
    if found:
        return found
    if os.path.isfile(DEFAULT_COLAB_BIN) and os.access(DEFAULT_COLAB_BIN, os.X_OK):
        return DEFAULT_COLAB_BIN
    raise FileNotFoundError(
        f"Official `colab` CLI not found on PATH or at {DEFAULT_COLAB_BIN}. "
        "Install with `uv tool install google-colab-cli`."
    )


def _sanitize_cmd_for_log(cmd: Sequence[str], secrets: Sequence[str] = ()) -> str:
    """Redact `--env KEY=VALUE` values and known secrets before formatting a command string."""
    parts: list[str] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok == "--env" and i + 1 < len(cmd):
            kv = cmd[i + 1]
            key = kv.split("=", 1)[0] if "=" in kv else kv
            parts.extend(["--env", f"{key}=[REDACTED]"])
            i += 2
            continue
        if tok.startswith("--env="):
            kv = tok[len("--env="):]
            key = kv.split("=", 1)[0] if "=" in kv else kv
            parts.append(f"--env={key}=[REDACTED]")
            i += 1
            continue
        parts.append(redact_secrets(tok, secrets))
        i += 1
    return " ".join(parts)


def parse_usage_output(text: str) -> UsageInfo:
    """Parse `colab usage` output strictly; raise ValueError on missing fields."""
    bal_m = re.search(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute\s+units", text, re.IGNORECASE)
    rate_m = re.search(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", text, re.IGNORECASE)
    act_m = re.search(r"Active\s+assignments:\s*(\d+)", text, re.IGNORECASE)
    if not (bal_m and rate_m and act_m):
        raise ValueError(f"Could not parse `colab usage` output: {text!r}")
    return UsageInfo(
        balance=float(bal_m.group(1)),
        usage_rate=float(rate_m.group(1)),
        active_assignments=int(act_m.group(1)),
        raw=text,
    )


def parse_sessions_output(text: str) -> list[LiveSession]:
    """Parse `colab sessions` output, including `[?]` orphan backend assignments.

    Never uses `.splitlines()`; splits strictly on `\\n`.
    """
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    if any("no active sessions" in ln.lower() for ln in lines):
        return []

    sessions: list[LiveSession] = []
    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            continue
        # Skip rich/ASCII box borders, headers, and informational banners.
        if all(ch in "─━═┌┐└┘├┤┬┴┼╭╮╰╯│|+-= " for ch in ln):
            continue
        low = ln.lower()
        if low.startswith("[colab]") and "[?]" not in ln:
            continue
        # Strip box-drawing borders for table-formatted rows.
        cleaned = ln.strip("│| ").strip()
        if not cleaned:
            continue
        # Detect header row like "Session | Accelerator | Shape | Status".
        header_tokens = [t.strip().lower() for t in re.split(r"[│|]+|\s{2,}", cleaned) if t.strip()]
        if header_tokens and header_tokens[0] in ("name", "session", "id") and any(
            h in ("accelerator", "gpu", "hardware", "shape", "status") for h in header_tokens[1:]
        ):
            continue

        is_orphan = "[?]" in cleaned
        cleaned_no_tag = cleaned.replace("[?]", " ").strip()
        # Split by table separators or multi-space runs first, fallback to whitespace.
        if "│" in cleaned_no_tag or "|" in cleaned_no_tag:
            cols = [c.strip() for c in re.split(r"[│|]+", cleaned_no_tag) if c.strip()]
        else:
            cols = [c.strip() for c in re.split(r"\s{2,}", cleaned_no_tag) if c.strip()]
            if len(cols) == 1:
                cols = cleaned_no_tag.split()

        if not cols:
            continue

        # Extract name (first token not strictly a punctuation marker or bullet).
        first = cols[0].lstrip("*-•> ").strip()
        if not first:
            continue
        # Handle "name (A100, HIGHMEM)" or "m-s-xxxx  A100  HIGHMEM  RUNNING".
        name = first.split()[0].rstrip(":,")
        accel_m = _ACCEL_TOKEN_RE.search(cleaned_no_tag)
        accel = accel_m.group(1).upper() if accel_m else "UNKNOWN"
        if accel not in VALID_ACCELERATORS:
            accel = "UNKNOWN"
        shape_m = _SHAPE_TOKEN_RE.search(cleaned_no_tag)
        shape = shape_m.group(1).upper() if shape_m else "STANDARD"
        status_m = _STATUS_TOKEN_RE.search(cleaned_no_tag)
        status = status_m.group(1).upper() if status_m else ("ORPHAN" if is_orphan else "ACTIVE")

        sessions.append(
            LiveSession(
                name=name,
                accelerator=accel,
                shape=shape,
                status=status,
                is_orphan=is_orphan,
                raw=raw_ln,
            )
        )
    return sessions


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate a Popen child and its entire process group cleanly."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass


def _default_runner(
    cmd: Sequence[str],
    *,
    input_text: str | bytes | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    text: bool = True,
    cancel_event: threading.Event | None = None,
) -> subprocess.CompletedProcess[Any]:
    proc_input: str | bytes | None = input_text
    if not text and isinstance(input_text, str):
        proc_input = input_text.encode("utf-8")
    if cancel_event is None:
        return subprocess.run(
            list(cmd),
            input=proc_input,
            capture_output=True,
            text=text,
            timeout=timeout,
            env=env,
            check=False,
        )

    # Cancellable process-group runner: guarantees watchdog or wall-clock kills
    # terminate `colab` and every child process within <1s (never hangs forever).
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.PIPE if proc_input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
        env=env,
        start_new_session=True,
    )
    out_chunks: list[Any] = []
    err_chunks: list[Any] = []

    def _drain(stream: Any, sink: list[Any]) -> None:
        try:
            if stream is not None:
                sink.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    if proc_input is not None and proc.stdin is not None:
        try:
            proc.stdin.write(proc_input)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    deadline = (time.monotonic() + float(timeout)) if (timeout is not None and timeout > 0) else None
    cancelled = False
    timed_out = False
    while proc.poll() is None:
        if cancel_event.is_set():
            cancelled = True
            _kill_process_group(proc)
            break
        if deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            _kill_process_group(proc)
            break
        time.sleep(0.25)

    t_out.join(timeout=3.0)
    t_err.join(timeout=3.0)
    empty: Any = "" if text else b""
    stdout_val = out_chunks[0] if out_chunks else empty
    stderr_val = err_chunks[0] if err_chunks else empty

    if timed_out:
        raise subprocess.TimeoutExpired(list(cmd), float(timeout or 0.0), output=stdout_val, stderr=stderr_val)
    rc = 125 if cancelled else int(proc.returncode if proc.returncode is not None else 1)
    return subprocess.CompletedProcess(list(cmd), rc, stdout_val, stderr_val)


def _resolve_binary_mode(*, binary: bool = False, text: bool | None = None) -> bool:
    """Resolve explicit `binary`/`text` flags while keeping `text=True` (`binary=False`) default."""
    if text is not None:
        if binary and text:
            raise ValueError("Conflicting arguments: binary=True and text=True.")
        return not text
    return bool(binary)


def _runner_accepts_kwarg(runner: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(runner)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def _to_text(payload: str | bytes | None) -> str:
    if payload is None:
        return ""
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    return payload


def _to_bytes(payload: str | bytes | None) -> bytes:
    if payload is None:
        return b""
    if isinstance(payload, bytes):
        return payload
    return payload.encode("utf-8")


class ColabDriver:
    """Typed subprocess driver for the official `colab` CLI."""

    def __init__(
        self,
        colab_bin: str | None = None,
        config_path: str | pathlib.Path | None = None,
        auth: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    ):
        self.colab_bin = resolve_colab_bin(colab_bin) if runner is None else (colab_bin or DEFAULT_COLAB_BIN)
        self.config_path = pathlib.Path(config_path) if config_path is not None else None
        if auth is not None and auth not in ("oauth2", "adc"):
            raise ValueError(f"Unsupported auth strategy {auth!r}; expected 'oauth2' or 'adc'.")
        self.auth = auth
        self._runner = runner or _default_runner

    def _build_cmd(self, subargs: Sequence[str]) -> list[str]:
        cmd = [self.colab_bin]
        if self.auth is not None:
            cmd.extend(["--auth", self.auth])
        if self.config_path is not None:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--config", str(self.config_path)])
        cmd.extend(subargs)
        return cmd

    def _invoke(
        self,
        subargs: Sequence[str],
        *,
        input_text: str | bytes | None = None,
        timeout: float | None = None,
        check: bool = True,
        allocation_call: bool = False,
        secrets: Sequence[str] = (),
        binary: bool = False,
        text: bool | None = None,
        env_overrides: dict[str, str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecResult:
        use_binary = _resolve_binary_mode(binary=binary, text=text)
        cmd = self._build_cmd(subargs)
        proc_env: dict[str, str] | None = None
        if env_overrides:
            proc_env = dict(os.environ)
            proc_env.update(env_overrides)
        extra_kw: dict[str, Any] = {}
        if cancel_event is not None and _runner_accepts_kwarg(self._runner, "cancel_event"):
            extra_kw["cancel_event"] = cancel_event
        try:
            if not use_binary:
                proc = self._runner(cmd, input_text=input_text, timeout=timeout, env=proc_env, **extra_kw)
                res = ExecResult(
                    returncode=proc.returncode,
                    stdout=_to_text(proc.stdout),
                    stderr=_to_text(proc.stderr),
                )
            else:
                if _runner_accepts_kwarg(self._runner, "text"):
                    proc = self._runner(cmd, input_text=input_text, timeout=timeout, env=proc_env, text=False, **extra_kw)
                elif _runner_accepts_kwarg(self._runner, "binary"):
                    proc = self._runner(cmd, input_text=input_text, timeout=timeout, env=proc_env, binary=True, **extra_kw)
                else:
                    proc = self._runner(cmd, input_text=input_text, timeout=timeout, env=proc_env, **extra_kw)
                res = ExecResult(
                    returncode=proc.returncode,
                    stdout=_to_bytes(proc.stdout),
                    stderr=_to_bytes(proc.stderr),
                )
        except subprocess.TimeoutExpired as exc:
            safe_cmd = _sanitize_cmd_for_log(cmd, secrets)
            eff_timeout = float(timeout) if timeout is not None else float(exc.timeout or 0.0)
            raise ColabTimeoutError(
                f"`{safe_cmd}` timed out after {eff_timeout:g}s",
                cmd=[safe_cmd],
                timeout=eff_timeout,
            ) from exc
        if check and res.returncode != 0:
            self._raise_for_error(cmd, res, allocation_call=allocation_call, secrets=secrets)
        return res

    def _raise_for_error(
        self,
        cmd: Sequence[str],
        res: ExecResult,
        *,
        allocation_call: bool,
        secrets: Sequence[str],
    ) -> None:
        out_str = _to_text(res.stdout)
        err_str = _to_text(res.stderr)
        combined = f"{err_str}\n{out_str}"
        low = combined.lower()
        safe_cmd = _sanitize_cmd_for_log(cmd, secrets)
        safe_out = redact_secrets(out_str, secrets)
        safe_err = redact_secrets(err_str, secrets)
        detail = f"`{safe_cmd}` exited {res.returncode}: {(safe_err or safe_out).strip()}"
        # On assignment creation, transient 502/503/504 / Service Unavailable errors must
        # classify as ColabQuotaError so multi-accelerator fallback (G4 -> A100 -> L4) works
        # even if debug/traceback output mentions oauth/credentials or unrelated 401/403 digits.
        if allocation_call and _TRANSIENT_AVAIL_STATUS_RE.search(combined):
            raise ColabQuotaError(f"Colab accelerator temporarily unavailable: {detail}")
        if _AUTH_STATUS_RE.search(combined) or any(m in low for m in _AUTH_MARKERS):
            raise ColabAuthError(f"Colab authentication error: {detail}")
        if allocation_call and any(m in low for m in _QUOTA_MARKERS):
            raise ColabQuotaError(f"Colab accelerator quota/capacity error: {detail}")
        raise ColabCommandError(
            detail,
            cmd=[safe_cmd],
            returncode=res.returncode,
            stdout=safe_out,
            stderr=safe_err,
        )

    def usage(self, *, process_timeout: float | None = 45.0) -> UsageInfo:
        res = self._invoke(["usage"], timeout=process_timeout)
        try:
            return parse_usage_output(res.stdout)
        except ValueError as exc:
            raise ColabCommandError(
                str(exc),
                cmd=self._build_cmd(["usage"]),
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            ) from exc

    def sessions(self, *, process_timeout: float | None = 45.0) -> list[LiveSession]:
        res = self._invoke(["sessions"], timeout=process_timeout)
        combined = res.stdout if res.stdout.strip() else res.stderr
        return parse_sessions_output(combined)

    def new(
        self,
        session: str,
        *,
        accelerator: str = "CPU",
        high_mem: bool | None = None,
        timeout: float | None = 300.0,
        assign_retries: int | None = None,
        retry_backoff: float | None = None,
    ) -> str:
        spec = validate_accelerator(accelerator)
        args = ["new", "-s", session]
        if spec.kind == "gpu":
            args.extend(["--gpu", spec.name])
        elif spec.kind == "tpu":
            args.extend(["--tpu", spec.name.lower()])
        if should_use_high_mem(spec.name, high_mem):
            args.append("--high-mem")
        env_overrides: dict[str, str] = {}
        if assign_retries is not None:
            env_overrides["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, int(assign_retries)))
        if retry_backoff is not None:
            env_overrides["COLAB_CLI_RETRY_BACKOFF"] = str(max(0.0, float(retry_backoff)))
        res = self._invoke(
            args,
            timeout=timeout,
            allocation_call=True,
            env_overrides=env_overrides or None,
        )
        return (res.stdout + "\n" + res.stderr).strip()

    def exec_file(
        self,
        session: str,
        file_path: str | pathlib.Path,
        *,
        timeout: float = 0.0,
        env: dict[str, str] | None = None,
        process_timeout: float | None = None,
        check: bool = False,
    ) -> ExecResult:
        p = pathlib.Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"Local file for colab exec not found: {p}")
        args = ["exec", "-s", session, "-f", str(p), "--timeout", str(timeout)]
        secrets: list[str] = []
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
                secrets.append(v)
        return self._invoke(args, timeout=process_timeout, check=check, secrets=secrets)

    def exec_code(
        self,
        session: str,
        code: str,
        *,
        timeout: float = 0.0,
        env: dict[str, str] | None = None,
        process_timeout: float | None = None,
        check: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> ExecResult:
        args = ["exec", "-s", session, "--timeout", str(timeout)]
        secrets: list[str] = []
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
                secrets.append(v)
        return self._invoke(
            args,
            input_text=code,
            timeout=process_timeout,
            check=check,
            secrets=secrets,
            cancel_event=cancel_event,
        )

    def run_script(
        self,
        script_path: str | pathlib.Path,
        script_args: Sequence[str] = (),
        *,
        session: str | None = None,
        accelerator: str = "CPU",
        high_mem: bool | None = None,
        keep: bool = False,
        timeout: float = 0.0,
        env: dict[str, str] | None = None,
        process_timeout: float | None = None,
        check: bool = False,
    ) -> ExecResult:
        p = pathlib.Path(script_path)
        if not p.is_file():
            raise FileNotFoundError(f"Local script for colab run not found: {p}")
        spec = validate_accelerator(accelerator)
        args = ["run"]
        if session:
            args.extend(["-s", session])
        if spec.kind == "gpu":
            args.extend(["--gpu", spec.name])
        elif spec.kind == "tpu":
            args.extend(["--tpu", spec.name.lower()])
        if should_use_high_mem(spec.name, high_mem):
            args.append("--high-mem")
        if keep:
            args.append("--keep")
        args.extend(["--timeout", str(timeout)])
        secrets: list[str] = []
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
                secrets.append(v)
        args.append(str(p))
        args.extend(script_args)
        return self._invoke(
            args,
            timeout=process_timeout,
            check=check,
            allocation_call=True,
            secrets=secrets,
        )

    def ssh_cmd(
        self,
        session: str,
        cmd: Sequence[str],
        *,
        process_timeout: float | None = None,
        check: bool = False,
        binary: bool = False,
        text: bool | None = None,
    ) -> ExecResult:
        if not cmd:
            raise ValueError("ssh_cmd requires a non-empty command list; interactive shell is disallowed here.")
        args = ["ssh", "-s", session, "--", *cmd]
        return self._invoke(args, timeout=process_timeout, check=check, binary=binary, text=text)

    def ssh_pull_bytes(
        self,
        session: str,
        cmd: Sequence[str],
        *,
        process_timeout: float | None = None,
    ) -> bytes:
        """Run a remote SSH command in binary mode (e.g. `tar -czf - ...`) and return raw stdout bytes."""
        res = self.ssh_cmd(session, cmd, process_timeout=process_timeout, check=True, binary=True)
        return _to_bytes(res.stdout)

    def upload(
        self,
        session: str,
        local_path: str | pathlib.Path,
        remote_path: str,
        *,
        process_timeout: float | None = 180.0,
    ) -> str:
        p = pathlib.Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"Local file for colab upload not found: {p}")
        res = self._invoke(["upload", "-s", session, str(p), remote_path], timeout=process_timeout)
        return (res.stdout + "\n" + res.stderr).strip()

    def download(
        self,
        session: str,
        remote_path: str,
        local_path: str | pathlib.Path,
        *,
        process_timeout: float | None = 180.0,
    ) -> str:
        p = pathlib.Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        res = self._invoke(["download", "-s", session, remote_path, str(p)], timeout=process_timeout)
        return (res.stdout + "\n" + res.stderr).strip()

    def install(
        self,
        session: str,
        *,
        packages: Sequence[str] = (),
        requirement_file: str | pathlib.Path | None = None,
        process_timeout: float | None = 600.0,
    ) -> ExecResult:
        args = ["install", "-s", session]
        if requirement_file is not None:
            p = pathlib.Path(requirement_file)
            if not p.is_file():
                raise FileNotFoundError(f"Requirements file not found: {p}")
            args.extend(["-r", str(p)])
        args.extend(packages)
        if not packages and requirement_file is None:
            raise ValueError("install requires at least one package or requirement_file.")
        return self._invoke(args, timeout=process_timeout, check=True)

    def status(self, session: str | None = None, *, process_timeout: float | None = 45.0) -> str:
        args = ["status"]
        if session:
            args.extend(["-s", session])
        res = self._invoke(args, timeout=process_timeout)
        return (res.stdout or res.stderr).strip()

    def stop(
        self,
        session: str,
        *,
        process_timeout: float | None = 60.0,
        fail_if_not_found: bool = False,
    ) -> str:
        res = self._invoke(["stop", "-s", session], timeout=process_timeout)
        out = (res.stdout + "\n" + res.stderr).strip()
        if fail_if_not_found and "not found" in out.lower():
            raise ColabCommandError(
                f"`colab stop -s {session}` reported session not found (untracked `[?]` backend "
                "endpoint cannot be unassigned via `colab stop -s` without its local state entry).",
                cmd=self._build_cmd(["stop", "-s", session]),
                returncode=res.returncode,
                stdout=_to_text(res.stdout),
                stderr=_to_text(res.stderr),
            )
        return out

    def log(
        self,
        session: str | None = None,
        *,
        lines: int | None = None,
        event_type: str | None = None,
        output: str | pathlib.Path | None = None,
    ) -> str:
        args = ["log"]
        if session:
            args.extend(["-s", session])
        if lines is not None:
            args.extend(["-n", str(lines)])
        if event_type:
            args.extend(["-t", event_type])
        if output is not None:
            args.extend(["-o", str(output)])
        res = self._invoke(args)
        return res.stdout
