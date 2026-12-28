"""Subprocess wrapper around the official `colab` CLI (v0.8.x)."""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from infra.colab.config import (
    DEFAULT_COLAB_BIN,
    VALID_ACCELERATORS,
    should_use_high_mem,
    validate_accelerator,
)
from infra.colab.storage import redact_secrets

# Minimum allowed retry backoff (seconds) to prevent aggressive tight retry loops.
MIN_RETRY_BACKOFF_S = 10.0

# Scarce GPU tiers that hit Google GFE's 30.0s synchronous /tun/m/assign cutoff:
# in multi-GPU fallback chains we default to 0 client-side retries (plus post-error
# reconciliation) so we fail over cleanly without triggering HTTP 412 orphaning.
FAST_FAIL_SCARCE_ACCELS: frozenset[str] = frozenset({"G4", "A100", "H100"})

# Owner-only permissions matching `colab_cli.state.StateStore` (`0600`).
_STATE_FILE_MODE = 0o600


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
    endpoint: str | None = None


@dataclass(frozen=True)
class ServerAssignment:
    """Live server runtime assignment returned by Colab's assignments/runtimes API."""

    endpoint: str
    token: str
    url: str
    token_expires_at: str | None = None
    variant: str = "DEFAULT"
    accelerator: str = "NONE"
    machine_shape: str = "STANDARD"


@dataclass(frozen=True)
class PublicApiStatus:
    """Parsed output of `colab test-public-api`."""

    public_api_ok: bool
    tunnel_api_ok: bool
    supported: bool
    raw: str
    returncode: int = 0


@dataclass(frozen=True)
class WhoamiInfo:
    """Parsed output of `colab whoami`."""

    auth_provider: str | None
    email: str | None
    audience: str | None
    expires_in: str | None
    scopes: tuple[str, ...]
    raw: str
    ok: bool = True
    returncode: int = 0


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

_TRANSIENT_CONNECTION_MARKERS = (
    "remotedisconnected",
    "connection aborted",
    "connection reset",
    "connectionerror",
    "chunkedencodingerror",
    "eof occurred",
    "readtimeout",
    "read timed out",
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
    user_local = os.path.expanduser("~/.local/bin/colab")
    if os.path.isfile(user_local) and os.access(user_local, os.X_OK):
        return user_local
    if os.path.isfile(DEFAULT_COLAB_BIN) and os.access(DEFAULT_COLAB_BIN, os.X_OK):
        return DEFAULT_COLAB_BIN
    raise FileNotFoundError(
        f"Official `colab` CLI not found on PATH, at {user_local}, or at {DEFAULT_COLAB_BIN}. "
        "Install with `uv tool install google-colab-cli`."
    )


def resolve_assign_retry_policy(
    accel: str,
    *,
    num_candidates: int = 1,
    assign_retries: int | None = None,
    retry_backoff: float | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, float]:
    """Compute bounded `(assign_retries, retry_backoff)` for a Colab allocation attempt.

    Policy:
    - Explicit `assign_retries` takes highest precedence (clamped >= 0).
    - Next, `COLAB_CLI_ASSIGN_RETRIES` from environment (clamped >= 0).
    - Default when unset: `1` bounded retry for `L4` (or other non-scarce tiers) and
      all single-GPU requests; `0` for scarce `G4`/`A100`/`H100` in multi-GPU fallback
      so fallback + post-error reconciliation execute promptly without tight 412 loops.
    - `retry_backoff` is ALWAYS clamped `>= MIN_RETRY_BACKOFF_S` (10.0s).
    """
    source = os.environ if env is None else env
    norm_accel = validate_accelerator(accel).name

    if assign_retries is not None:
        if int(assign_retries) < 0:
            raise ValueError(f"assign_retries must be >= 0, got {assign_retries}")
        resolved_retries = int(assign_retries)
    elif "COLAB_CLI_ASSIGN_RETRIES" in source and str(source["COLAB_CLI_ASSIGN_RETRIES"]).strip():
        try:
            resolved_retries = max(0, int(str(source["COLAB_CLI_ASSIGN_RETRIES"]).strip()))
        except ValueError:
            resolved_retries = 0 if (num_candidates > 1 and norm_accel in FAST_FAIL_SCARCE_ACCELS) else 1
    else:
        if num_candidates > 1 and norm_accel in FAST_FAIL_SCARCE_ACCELS:
            resolved_retries = 0
        else:
            resolved_retries = 1

    raw_backoff: float
    if retry_backoff is not None:
        raw_backoff = float(retry_backoff)
    elif "COLAB_CLI_RETRY_BACKOFF" in source and str(source["COLAB_CLI_RETRY_BACKOFF"]).strip():
        try:
            raw_backoff = float(str(source["COLAB_CLI_RETRY_BACKOFF"]).strip())
        except ValueError:
            raw_backoff = MIN_RETRY_BACKOFF_S
    else:
        raw_backoff = MIN_RETRY_BACKOFF_S

    resolved_backoff = max(MIN_RETRY_BACKOFF_S, raw_backoff)
    return resolved_retries, resolved_backoff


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

        # Detect `[name] endpoint | Hardware: ...` or `[?] endpoint | Hardware: ...` lines
        # emitted by `colab sessions` (v0.8.x).
        bracket_m = re.match(r"^\[([^\]]+)\]\s+(\S+)", cleaned)
        is_orphan = "[?]" in cleaned
        endpoint: str | None = None
        if bracket_m:
            tag = bracket_m.group(1).strip()
            ep_tok = bracket_m.group(2).rstrip(":,")
            if tag == "?":
                is_orphan = True
                name = ep_tok
                endpoint = ep_tok
            else:
                name = tag
                endpoint = ep_tok
            cleaned_no_tag = cleaned[bracket_m.end():].strip()
            if not cleaned_no_tag:
                cleaned_no_tag = cleaned.replace(f"[{tag}]", " ").strip()
        else:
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
            if is_orphan:
                endpoint = name

        search_text = cleaned.replace("[?]", " ")
        accel_m = _ACCEL_TOKEN_RE.search(search_text)
        accel = accel_m.group(1).upper() if accel_m else "UNKNOWN"
        if accel not in VALID_ACCELERATORS:
            accel = "UNKNOWN"
        shape_m = _SHAPE_TOKEN_RE.search(search_text)
        shape = shape_m.group(1).upper() if shape_m else "STANDARD"
        status_m = _STATUS_TOKEN_RE.search(search_text)
        status = status_m.group(1).upper() if status_m else ("ORPHAN" if is_orphan else "ACTIVE")

        sessions.append(
            LiveSession(
                name=name,
                accelerator=accel,
                shape=shape,
                status=status,
                is_orphan=is_orphan,
                raw=raw_ln,
                endpoint=endpoint,
            )
        )
    return sessions


def parse_public_api_output(text: str, *, returncode: int = 0) -> PublicApiStatus:
    """Parse `colab test-public-api` output into a structured `PublicApiStatus`."""
    pub_m = re.search(r"Public\s+API[^:\n]*:\s*(OK|FAILED)", text, re.IGNORECASE)
    tun_m = re.search(r"Tunnel\s+API[^:\n]*:\s*(OK|FAILED)", text, re.IGNORECASE)
    if returncode == 0 and (pub_m or tun_m):
        return PublicApiStatus(
            public_api_ok=bool(pub_m and pub_m.group(1).upper() == "OK"),
            tunnel_api_ok=bool(tun_m and tun_m.group(1).upper() == "OK"),
            supported=True,
            raw=text,
            returncode=returncode,
        )
    return PublicApiStatus(
        public_api_ok=False,
        tunnel_api_ok=False,
        supported=False,
        raw=text,
        returncode=returncode,
    )


def parse_whoami_output(text: str, *, returncode: int = 0) -> WhoamiInfo:
    """Parse `colab whoami` output into a structured `WhoamiInfo`."""
    auth_m = re.search(r"^\s*Auth\s+provider:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    email_m = re.search(r"^\s*Email:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    aud_m = re.search(r"^\s*Audience:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    exp_m = re.search(r"^\s*Expires\s+in:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    scopes: list[str] = []
    in_scopes = False
    for raw_ln in text.split("\n"):
        ln = raw_ln.rstrip("\r").strip()
        if ln.lower().startswith("scopes:"):
            in_scopes = True
            continue
        if in_scopes:
            if ln.startswith("- "):
                scopes.append(ln[2:].strip())
            elif ln and ":" in ln:
                in_scopes = False
    return WhoamiInfo(
        auth_provider=auth_m.group(1).strip() if auth_m else None,
        email=email_m.group(1).strip() if email_m else None,
        audience=aud_m.group(1).strip() if aud_m else None,
        expires_in=exp_m.group(1).strip() if exp_m else None,
        scopes=tuple(scopes),
        raw=text,
        ok=(returncode == 0 and bool(auth_m or email_m or scopes)),
        returncode=returncode,
    )


def _normalize_server_assignment(item: Any) -> ServerAssignment:
    """Normalize a `ServerAssignment`, `colab_cli.client.ListedAssignment`, or dict."""
    if isinstance(item, ServerAssignment):
        return item
    if isinstance(item, Mapping):
        rpi = item.get("runtimeProxyInfo") or item.get("runtime_proxy_info")
        if isinstance(rpi, Mapping):
            token = str(rpi.get("token") or "")
            url = str(rpi.get("url") or "")
            exp = item.get("token_expires_at") or rpi.get("token_expires_at") or rpi.get("expireTime")
            if exp is None and rpi.get("tokenExpiresInSeconds") is not None:
                import datetime as dt

                exp_dt = dt.datetime.now(dt.timezone.utc) + dt.timedelta(
                    seconds=int(rpi["tokenExpiresInSeconds"])
                )
                exp = exp_dt.isoformat().replace("+00:00", "Z")
        else:
            token = str(item.get("token") or "")
            url = str(item.get("url") or "")
            exp = item.get("token_expires_at") or item.get("expireTime")

        raw_variant = item.get("variant", "DEFAULT")
        if isinstance(raw_variant, int):
            variant = {0: "DEFAULT", 1: "GPU", 2: "TPU"}.get(raw_variant, "DEFAULT")
        else:
            variant = str(raw_variant or "DEFAULT").upper()

        raw_accel = item.get("accelerator", "NONE")
        accel = str(raw_accel or "NONE").upper()
        if accel == "CPU":
            accel = "NONE"

        raw_shape = item.get("machine_shape") if "machine_shape" in item else item.get("machineShape", "STANDARD")
        if isinstance(raw_shape, int):
            shape = {0: "STANDARD", 1: "HIGH_RAM"}.get(raw_shape, "STANDARD")
        else:
            s_up = str(raw_shape or "STANDARD").upper().replace("-", "_")
            shape = "HIGH_RAM" if s_up in ("HIGH_RAM", "HIGHMEM", "HIGH_MEM", "SHAPE_HIGHMEM") else "STANDARD"

        return ServerAssignment(
            endpoint=str(item.get("endpoint") or ""),
            token=token,
            url=url,
            token_expires_at=str(exp) if exp is not None else None,
            variant=variant,
            accelerator=accel,
            machine_shape=shape,
        )

    # Duck-type `colab_cli.client.ListedAssignment` objects.
    rpi_obj = getattr(item, "runtime_proxy_info", None)
    token = str(getattr(rpi_obj, "token", "") if rpi_obj is not None else getattr(item, "token", ""))
    url = str(getattr(rpi_obj, "url", "") if rpi_obj is not None else getattr(item, "url", ""))
    exp_val: str | None = None
    if rpi_obj is not None and callable(getattr(rpi_obj, "expires_at", None)):
        exp_val = rpi_obj.expires_at().isoformat().replace("+00:00", "Z")
    elif getattr(item, "token_expires_at", None) is not None:
        raw_exp = getattr(item, "token_expires_at")
        exp_val = raw_exp.isoformat().replace("+00:00", "Z") if hasattr(raw_exp, "isoformat") else str(raw_exp)

    v_attr = getattr(item, "variant", "DEFAULT")
    variant = v_attr.name if hasattr(v_attr, "name") else str(v_attr)
    a_attr = getattr(item, "accelerator", "NONE")
    accel = a_attr.value if hasattr(a_attr, "value") else str(a_attr)
    s_attr = getattr(item, "machine_shape", "STANDARD")
    shape = s_attr.name if hasattr(s_attr, "name") else str(s_attr)
    return ServerAssignment(
        endpoint=str(getattr(item, "endpoint", "")),
        token=token,
        url=url,
        token_expires_at=exp_val,
        variant=str(variant).upper(),
        accelerator=str(accel).upper(),
        machine_shape=str(shape).upper(),
    )


def _resolve_colab_python(colab_bin: str) -> str | None:
    """Locate the Python interpreter backing `colab_bin` (e.g. uv tool venv)."""
    candidates: list[str] = []
    try:
        real_bin = os.path.realpath(colab_bin)
        with open(real_bin, "rb") as fh:
            first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
        if first_line.startswith("#!"):
            parts = first_line[2:].strip().split()
            if parts:
                exe = parts[0]
                if os.path.basename(exe) != "env":
                    candidates.append(exe)
                elif len(parts) >= 2:
                    found = shutil.which(parts[1])
                    if found:
                        candidates.append(found)
        bin_dir = pathlib.Path(real_bin).parent
        candidates.append(str(bin_dir / "python"))
        candidates.append(str(bin_dir / "python3"))
    except OSError:
        pass
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


_FETCH_ASSIGNMENTS_PY = """
import json, os, sys

real_stdout = sys.stdout
sys.stdout = sys.stderr

auth_str = sys.argv[1] or "oauth2"
pub_arg = sys.argv[2]

from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import Client, Prod
from colab_cli.state import SettingsStore

settings_store = SettingsStore()
if pub_arg == "true":
    use_public = True
elif pub_arg == "false":
    use_public = False
else:
    use_public = settings_store.load().use_public_api

provider = AuthProvider(auth_str)
oauth_cfg = os.path.expanduser("~/.colab-cli-oauth-config.json")
creds = get_credentials(oauth_cfg, provider=provider)
client = Client(Prod(), creds, use_public_api=use_public, settings_store=settings_store)
assignments = client.list_assignments()

payload = []
for a in assignments:
    rpi = a.runtime_proxy_info
    exp = rpi.expires_at().isoformat().replace("+00:00", "Z") if hasattr(rpi, "expires_at") else None
    payload.append({
        "endpoint": a.endpoint,
        "token": rpi.token,
        "url": rpi.url,
        "token_expires_at": exp,
        "variant": a.variant.name if hasattr(a.variant, "name") else str(a.variant),
        "accelerator": a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator),
        "machine_shape": a.machine_shape.name if hasattr(a.machine_shape, "name") else str(a.machine_shape),
    })
real_stdout.write(json.dumps(payload))
real_stdout.flush()
""".strip()


def _write_state_file_atomic(target_path: pathlib.Path, sessions: dict[str, Any]) -> None:
    """Atomically write a `colab-cli` StateStore JSON file with `0600` permissions."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    content = json.dumps(sessions, indent=2)
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _STATE_FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, _STATE_FILE_MODE)
        os.replace(tmp_path, target_path)
        os.chmod(target_path, _STATE_FILE_MODE)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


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
        public_api: bool | None = None,
        runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
        assignment_fetcher: Callable[[], Sequence[Any]] | None = None,
    ):
        self.colab_bin = resolve_colab_bin(colab_bin) if runner is None else (colab_bin or DEFAULT_COLAB_BIN)
        self.config_path = pathlib.Path(config_path) if config_path is not None else None
        if auth is not None and auth not in ("oauth2", "adc"):
            raise ValueError(f"Unsupported auth strategy {auth!r}; expected 'oauth2' or 'adc'.")
        if public_api is not None and not isinstance(public_api, bool):
            raise ValueError(f"public_api must be bool or None, got {public_api!r}.")
        self.auth = auth
        self.public_api = public_api
        self._runner = runner or _default_runner
        self._assignment_fetcher = assignment_fetcher

    def _build_cmd(self, subargs: Sequence[str]) -> list[str]:
        cmd = [self.colab_bin]
        if self.auth is not None:
            cmd.extend(["--auth", self.auth])
        if self.public_api is True:
            cmd.append("--public-api")
        elif self.public_api is False:
            cmd.append("--no-public-api")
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
        # On assignment creation, transient 502/503/504 / Service Unavailable and abrupt
        # socket drops (RemoteDisconnected, ConnectionError, ChunkedEncodingError, EOF)
        # must classify as ColabQuotaError so reconciliation and multi-accelerator fallback
        # work even if tracebacks mention oauth/credentials or unrelated 401/403 digits.
        if allocation_call and _TRANSIENT_AVAIL_STATUS_RE.search(combined):
            raise ColabQuotaError(f"Colab accelerator temporarily unavailable: {detail}")
        if allocation_call and any(m in low for m in _TRANSIENT_CONNECTION_MARKERS):
            raise ColabQuotaError(f"Colab allocation connection error: {detail}")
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
            env_overrides["COLAB_CLI_RETRY_BACKOFF"] = str(
                max(MIN_RETRY_BACKOFF_S, float(retry_backoff))
            )
        elif "COLAB_CLI_RETRY_BACKOFF" in os.environ:
            try:
                env_backoff = float(os.environ["COLAB_CLI_RETRY_BACKOFF"])
            except ValueError:
                env_backoff = MIN_RETRY_BACKOFF_S
            if env_backoff < MIN_RETRY_BACKOFF_S:
                env_overrides["COLAB_CLI_RETRY_BACKOFF"] = str(MIN_RETRY_BACKOFF_S)
        res = self._invoke(
            args,
            timeout=timeout,
            allocation_call=True,
            env_overrides=env_overrides or None,
        )
        return (res.stdout + "\n" + res.stderr).strip()

    def _default_fetch_live_assignments(
        self,
        *,
        process_timeout: float = 45.0,
    ) -> list[ServerAssignment]:
        """Read live server assignments with `runtimeProxyInfo` via `colab_cli.client` (read-only)."""
        if importlib.util.find_spec("colab_cli") is not None:
            from colab_cli.auth import AuthProvider, get_credentials  # type: ignore[import-not-found]
            from colab_cli.client import Client, Prod  # type: ignore[import-not-found]
            from colab_cli.state import SettingsStore  # type: ignore[import-not-found]

            settings_store = SettingsStore()
            use_public = (
                self.public_api
                if self.public_api is not None
                else settings_store.load().use_public_api
            )
            provider = AuthProvider(self.auth or "oauth2")
            oauth_cfg = os.path.expanduser("~/.colab-cli-oauth-config.json")
            creds = get_credentials(oauth_cfg, provider=provider)
            client = Client(
                Prod(),
                creds,
                use_public_api=use_public,
                settings_store=settings_store,
            )
            return [_normalize_server_assignment(a) for a in client.list_assignments()]

        colab_python = _resolve_colab_python(self.colab_bin)
        if not colab_python:
            raise ColabError(
                f"Cannot query live Colab assignments: `colab_cli` is not installed in the current "
                f"Python environment and no Python interpreter could be resolved for {self.colab_bin!r}."
            )

        pub_arg = "true" if self.public_api is True else ("false" if self.public_api is False else "auto")
        auth_arg = self.auth or "oauth2"
        try:
            proc = subprocess.run(
                [colab_python, "-c", _FETCH_ASSIGNMENTS_PY, auth_arg, pub_arg],
                capture_output=True,
                text=True,
                timeout=process_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ColabTimeoutError(
                f"Fetching live Colab assignments timed out after {process_timeout:g}s",
                cmd=[colab_python, "-c", "<list_assignments>"],
                timeout=process_timeout,
            ) from exc

        if proc.returncode != 0:
            err_detail = redact_secrets((proc.stderr or "").strip())
            raise ColabError(
                f"Failed to fetch live Colab assignments via `colab_cli.client` "
                f"(exit {proc.returncode}): {err_detail}"
            )
        try:
            raw_list = json.loads(proc.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise ColabError(f"Invalid JSON returned while listing live Colab assignments: {exc}") from exc
        if not isinstance(raw_list, list):
            raise ColabError("Unexpected non-list payload returned while listing live Colab assignments.")
        return [_normalize_server_assignment(item) for item in raw_list]

    def list_live_assignments(
        self,
        *,
        assignment_fetcher: Callable[[], Sequence[Any]] | None = None,
        process_timeout: float = 45.0,
    ) -> list[ServerAssignment]:
        """Return live server assignments including `runtimeProxyInfo` (read-only; never calls assign)."""
        fetcher = assignment_fetcher or self._assignment_fetcher
        if fetcher is not None:
            return [_normalize_server_assignment(a) for a in fetcher()]
        return self._default_fetch_live_assignments(process_timeout=process_timeout)

    def adopt_assignment(
        self,
        endpoint: str,
        session_name: str,
        *,
        config_path: str | pathlib.Path | None = None,
        assignment_fetcher: Callable[[], Sequence[Any]] | None = None,
        process_timeout: float = 45.0,
    ) -> dict[str, Any]:
        """Adopt an already-allocated Colab server endpoint into local `StateStore` JSON (`0600`).

        Reads live `runtimeProxyInfo` via `GET /tun/m/assignments` (or Public API
        `GET /v1beta/runtimes`) and writes a `colab_cli.state.SessionState`-compatible entry
        WITHOUT calling `POST /tun/m/assign`. Returns sanitized metadata (never the raw token).
        """
        ep = (endpoint or "").strip()
        name = (session_name or "").strip()
        if not ep:
            raise ValueError("endpoint must be non-empty.")
        if not name:
            raise ValueError("session_name must be non-empty.")

        target_path = (
            pathlib.Path(config_path).expanduser()
            if config_path is not None
            else (
                self.config_path
                if self.config_path is not None
                else pathlib.Path.home() / ".config" / "colab-cli" / "sessions.json"
            )
        )

        assignments = self.list_live_assignments(
            assignment_fetcher=assignment_fetcher,
            process_timeout=process_timeout,
        )
        match = next((a for a in assignments if a.endpoint == ep), None)
        if match is None:
            avail = [f"{a.endpoint} ({'CPU' if a.accelerator == 'NONE' else a.accelerator})" for a in assignments]
            raise ColabError(
                f"Cannot adopt endpoint {ep!r}: not found in live server assignments. "
                f"Available: {avail or ['(none)']}"
            )
        if not match.token or not match.url:
            raise ColabError(
                f"Live server assignment {ep!r} is missing runtimeProxyInfo (token/url)."
            )

        existing: dict[str, Any] = {}
        if target_path.is_file():
            try:
                loaded = json.loads(target_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}

        state_entry: dict[str, Any] = {
            "name": name,
            "token": match.token,
            "url": match.url,
            "endpoint": match.endpoint,
            "token_expires_at": match.token_expires_at,
            "variant": match.variant,
            "accelerator": match.accelerator,
            "machine_shape": match.machine_shape,
            "kernel_id": None,
            "session_id": None,
            "last_execution": None,
            "running": None,
        }
        existing[name] = state_entry
        _write_state_file_atomic(target_path, existing)

        accel_label = "CPU" if match.accelerator == "NONE" else match.accelerator
        return {
            "name": name,
            "endpoint": match.endpoint,
            "url": match.url,
            "token_expires_at": match.token_expires_at,
            "variant": match.variant,
            "accelerator": accel_label,
            "raw_accelerator": match.accelerator,
            "machine_shape": match.machine_shape,
            "config_path": str(target_path),
        }

    def version(self, *, process_timeout: float | None = 15.0) -> str:
        """Return installed `google-colab-cli` version string (read-only)."""
        res = self._invoke(["version"], timeout=process_timeout, check=False)
        text = (_to_text(res.stdout) + "\n" + _to_text(res.stderr)).strip()
        m = re.search(r"Version:\s*([^\s]+)", text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
        return text if res.returncode == 0 else ""

    def whoami(self, *, process_timeout: float | None = 30.0) -> WhoamiInfo:
        """Run read-only `colab whoami` and return parsed credential info."""
        res = self._invoke(["whoami"], timeout=process_timeout, check=False)
        combined = (_to_text(res.stdout) + "\n" + _to_text(res.stderr)).strip()
        return parse_whoami_output(combined, returncode=res.returncode)

    def test_public_api(self, *, process_timeout: float | None = 30.0) -> PublicApiStatus:
        """Run read-only `colab test-public-api` and return parsed API accessibility."""
        res = self._invoke(["test-public-api"], timeout=process_timeout, check=False)
        combined = (_to_text(res.stdout) + "\n" + _to_text(res.stderr)).strip()
        return parse_public_api_output(combined, returncode=res.returncode)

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
