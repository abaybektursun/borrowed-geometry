"""Subprocess wrapper around the official `colab` CLI (v0.8.0)."""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Sequence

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
    """Raised when Colab refuses an accelerator allocation (HTTP 400 / quota / capacity)."""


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
    stdout: str
    stderr: str


_AUTH_MARKERS = (
    "401",
    "403",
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
    "quota",
    "capacity",
    "unavailable",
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


def _default_runner(
    cmd: Sequence[str],
    *,
    input_text: str | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


class ColabDriver:
    """Typed subprocess driver for the official `colab` CLI."""

    def __init__(
        self,
        colab_bin: str | None = None,
        config_path: str | pathlib.Path | None = None,
        auth: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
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
        input_text: str | None = None,
        timeout: float | None = None,
        check: bool = True,
        allocation_call: bool = False,
        secrets: Sequence[str] = (),
    ) -> ExecResult:
        cmd = self._build_cmd(subargs)
        proc = self._runner(cmd, input_text=input_text, timeout=timeout, env=None)
        res = ExecResult(returncode=proc.returncode, stdout=proc.stdout or "", stderr=proc.stderr or "")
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
        combined = f"{res.stderr}\n{res.stdout}"
        low = combined.lower()
        safe_cmd = _sanitize_cmd_for_log(cmd, secrets)
        safe_out = redact_secrets(res.stdout, secrets)
        safe_err = redact_secrets(res.stderr, secrets)
        detail = f"`{safe_cmd}` exited {res.returncode}: {(safe_err or safe_out).strip()}"
        if any(m in low for m in _AUTH_MARKERS):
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

    def usage(self) -> UsageInfo:
        res = self._invoke(["usage"])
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

    def sessions(self) -> list[LiveSession]:
        res = self._invoke(["sessions"])
        combined = res.stdout if res.stdout.strip() else res.stderr
        return parse_sessions_output(combined)

    def new(
        self,
        session: str,
        *,
        accelerator: str = "CPU",
        high_mem: bool | None = None,
        timeout: float | None = 300.0,
    ) -> str:
        spec = validate_accelerator(accelerator)
        args = ["new", "-s", session]
        if spec.kind == "gpu":
            args.extend(["--gpu", spec.name])
        elif spec.kind == "tpu":
            args.extend(["--tpu", spec.name.lower()])
        if should_use_high_mem(spec.name, high_mem):
            args.append("--high-mem")
        res = self._invoke(args, timeout=timeout, allocation_call=True)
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
    ) -> ExecResult:
        args = ["exec", "-s", session, "--timeout", str(timeout)]
        secrets: list[str] = []
        if env:
            for k, v in env.items():
                args.extend(["--env", f"{k}={v}"])
                secrets.append(v)
        return self._invoke(args, input_text=code, timeout=process_timeout, check=check, secrets=secrets)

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
    ) -> ExecResult:
        if not cmd:
            raise ValueError("ssh_cmd requires a non-empty command list; interactive shell is disallowed here.")
        args = ["ssh", "-s", session, "--", *cmd]
        return self._invoke(args, timeout=process_timeout, check=check)

    def upload(self, session: str, local_path: str | pathlib.Path, remote_path: str) -> str:
        p = pathlib.Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"Local file for colab upload not found: {p}")
        res = self._invoke(["upload", "-s", session, str(p), remote_path])
        return (res.stdout + "\n" + res.stderr).strip()

    def download(self, session: str, remote_path: str, local_path: str | pathlib.Path) -> str:
        p = pathlib.Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        res = self._invoke(["download", "-s", session, remote_path, str(p)])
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

    def status(self, session: str | None = None) -> str:
        args = ["status"]
        if session:
            args.extend(["-s", session])
        res = self._invoke(args)
        return (res.stdout or res.stderr).strip()

    def stop(self, session: str) -> str:
        res = self._invoke(["stop", "-s", session])
        return (res.stdout + "\n" + res.stderr).strip()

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
