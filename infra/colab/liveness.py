"""Liveness classification, CU economics, and orphan session detection."""
from __future__ import annotations

import json
from typing import Iterable

from infra.colab.config import FIFO_WINDOW_DAYS, USD_PER_CU, ranked_by_vram_per_cu
from infra.colab.driver import LiveSession

PROGRESS_COUNTERS = ("cpu_seconds", "net_rx_bytes", "read_bytes", "write_bytes")
WORKING_STATES = frozenset({"COMPUTING", "DOWNLOADING", "IO"})


def parse_jsonl(text: str) -> list[dict]:
    """Parse JSONL strictly on ASCII LF (`\\n`), never via `.splitlines()`.

    Python's `.splitlines()` splits on Unicode U+2028/U+2029/U+0085/U+000B/U+000C,
    which are legal inside JSON string values and corrupt JSONL lines.
    """
    if not text:
        return []
    rows: list[dict] = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r")
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def parse_dmon(text: str) -> list[dict]:
    """Parse timestamped GPU utilization lines written by `remote_runner.py`."""
    if not text:
        return []
    rows: list[dict] = []
    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r").strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            rows.append(
                {
                    "utc": parts[0],
                    "gpu_util_pct": float(parts[1]),
                    "mem_used_mb": float(parts[2]),
                    "mem_total_mb": float(parts[3]),
                }
            )
    return rows


def classify_heartbeats(
    rows: list[dict],
    dmon_rows: list[dict] | None = None,
) -> dict:
    """Classify job liveness from heartbeat samples + optional GPU dmon samples.

    States: COMPUTING / DOWNLOADING / IO / NO-PROGRESS / UNKNOWN.
    A frozen log_bytes alone never produces NO-PROGRESS, and an unresolved PID
    is reported as UNKNOWN (never measured-zero).
    """
    if len(rows) < 2:
        return {
            "state": "UNKNOWN",
            "why": f"only {len(rows)} heartbeat sample(s); need 2 to compute a delta",
            "latest": rows[-1] if rows else None,
            "n_samples": len(rows),
        }

    prev, curr = rows[-2], rows[-1]
    pid = curr.get("pid")
    if pid is None or str(pid).strip() in ("", "none", "None", "0"):
        return {
            "state": "UNKNOWN",
            "why": "heartbeat could not resolve payload pid; counters are unmeasured, not zero",
            "latest": curr,
            "n_samples": len(rows),
        }

    delta = {k: float(curr.get(k, 0)) - float(prev.get(k, 0)) for k in PROGRESS_COUNTERS}
    gpu_util = float(curr.get("gpu_util_pct", 0.0) or 0.0)
    if dmon_rows:
        gpu_util = max(gpu_util, float(dmon_rows[-1].get("gpu_util_pct", 0.0) or 0.0))

    if delta["cpu_seconds"] > 0 or gpu_util > 0:
        state = "COMPUTING"
    elif delta["net_rx_bytes"] > 0:
        state = "DOWNLOADING"
    elif delta["read_bytes"] > 0 or delta["write_bytes"] > 0:
        state = "IO"
    else:
        state = "NO-PROGRESS"

    return {
        "state": state,
        "delta": delta,
        "gpu_util_pct": gpu_util,
        "from": prev.get("utc"),
        "to": curr.get("utc"),
        "pid": pid,
        "rss_kb": curr.get("rss_kb"),
        "log_bytes": curr.get("log_bytes"),
        "n_samples": len(rows),
    }


def compute_cu_spend(
    cu_before: float,
    cu_after: float,
    elapsed_seconds: float,
) -> dict:
    """Compute exact CU delta, effective CU/hr burn rate, and USD estimate."""
    cu_spent = round(cu_before - cu_after, 4)
    hours = elapsed_seconds / 3600.0 if elapsed_seconds > 0 else 0.0
    effective_cu_per_hr = round(cu_spent / hours, 4) if hours > 0 else 0.0
    estimated_usd = round(cu_spent * USD_PER_CU, 4)
    return {
        "cu_before": round(cu_before, 4),
        "cu_after": round(cu_after, 4),
        "cu_spent": cu_spent,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "effective_cu_per_hr": effective_cu_per_hr,
        "estimated_usd": estimated_usd,
    }


def runway_table(balance_cu: float, fifo_days: int = FIFO_WINDOW_DAYS) -> list[dict]:
    """Compute hours remaining and 90-day FIFO daily runway across Colab accelerators."""
    if fifo_days <= 0:
        raise ValueError(f"fifo_days must be > 0, got {fifo_days}")
    rows: list[dict] = []
    for spec in ranked_by_vram_per_cu():
        hours_remaining = balance_cu / spec.cu_per_hr if spec.cu_per_hr > 0 else 0.0
        rows.append(
            {
                "accelerator": spec.name,
                "kind": spec.kind,
                "vram_gb": spec.vram_gb,
                "cu_per_hr": spec.cu_per_hr,
                "vram_per_cu": round(spec.vram_per_cu, 2),
                "usd_per_hr": round(spec.usd_per_hr, 2),
                "hours_remaining": round(hours_remaining, 1),
                "daily_hours_fifo": round(hours_remaining / fifo_days, 2),
            }
        )
    return rows


def find_orphans(
    live_sessions: Iterable[LiveSession],
    tracked_names: set[str],
    *,
    tracked_endpoints: set[str] | None = None,
) -> list[LiveSession]:
    """Return live Colab sessions that are untracked locally.

    When `cb session up` or `cb run` uses an isolated `--config` state file, default
    `colab sessions` renders that live VM with `[?]` and its raw endpoint ID as `sess.name`.
    Passing `tracked_endpoints` (extracted from live isolated state files) prevents false
    orphan alarms and accidental `--reap` kills of active `cb`-managed sessions.
    """
    known_endpoints = tracked_endpoints or set()
    orphans: list[LiveSession] = []
    for sess in live_sessions:
        if sess.name in known_endpoints or (sess.endpoint and sess.endpoint in known_endpoints):
            continue
        if sess.is_orphan or sess.name not in tracked_names:
            orphans.append(sess)
    return orphans
