"""Run registry — modal.Dict-backed (B6 decision).

Single source of truth for run state across orchestrator + workers.
modal.Dict gives strong consistency + per-key atomic writes — no SQLite-
on-Volume locking, no manual volume.commit/reload.

Public API
----------
- insert_run / update_run / get_run / list_runs
- append_attempted_gpu
- reap_stale
- insert_es_eval / update_es_eval / list_es_evals

Key layout (per naming-convention §4):

    run:{run_id}                          → JSON dict (one row)
    eseval:{run_id}:{gen:04d}:{pop:04d}   → JSON dict (one ES eval row)

A run row is a Python dict with the same fields as the original SQLite
schema (id, phase, config_path, ..., gpu_attempted as a list).

For tests / local dry-runs without a Modal token, set the environment
variable ``NTM_REGISTRY_BACKEND=memory`` to use an in-process dict. All
data lives in process memory and is lost on exit.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Iterator

# Fields legal on a run row. Any other field rejected at update_run time
# to catch typos.
_RUN_FIELDS = frozenset({
    "id", "phase", "config_path", "config_sha", "git_sha",
    "status", "gpu_allocated", "gpu_attempted",
    "modal_call_id", "checkpoint_iter", "target_iter",
    "submitted_at", "started_at", "last_heartbeat", "completed_at",
    "retries", "max_retries", "budget_usd", "error_msg",
    "parent_run_id", "cost_usd",
})

_RUN_KEY = "run:"
_ESEVAL_KEY = "eseval:"

_REGISTRY_NAME = "ntm-ogb-registry"


# ---- backend selection ----

class _MemoryDict:
    """In-process dict mock; for tests without Modal."""
    def __init__(self):
        self._d: dict[str, Any] = {}

    def __setitem__(self, k, v): self._d[k] = v
    def __getitem__(self, k):    return self._d[k]
    def __delitem__(self, k):    del self._d[k]
    def __contains__(self, k):   return k in self._d
    def get(self, k, default=None): return self._d.get(k, default)
    def keys(self) -> Iterator[str]: return iter(list(self._d.keys()))


_dict_handle: Any = None


def _registry() -> Any:
    """Lazily resolve the shared registry dict."""
    global _dict_handle
    if _dict_handle is not None:
        return _dict_handle
    backend = os.environ.get("NTM_REGISTRY_BACKEND", "modal")
    if backend == "memory":
        _dict_handle = _MemoryDict()
    elif backend == "modal":
        import modal  # type: ignore
        _dict_handle = modal.Dict.from_name(_REGISTRY_NAME, create_if_missing=True)
    else:
        raise ValueError(f"unknown NTM_REGISTRY_BACKEND: {backend}")
    return _dict_handle


def _reset_for_tests() -> None:
    """Clear the cached handle. Only call from tests."""
    global _dict_handle
    _dict_handle = None


# ---- helpers ----

def _now() -> int:
    return int(time.time())


def config_sha(config_path: str | Path) -> str:
    h = hashlib.sha256()
    h.update(Path(config_path).read_bytes())
    return h.hexdigest()[:16]


def _run_key(run_id: str) -> str:
    return _RUN_KEY + run_id


def _eseval_key(run_id: str, gen: int, pop: int) -> str:
    return f"{_ESEVAL_KEY}{run_id}:{gen:04d}:{pop:04d}"


# ---- run rows ----

def insert_run(
    *,
    run_id: str,
    phase: str,
    config_path: str,
    git_sha: str,
    target_iter: int,
    budget_usd: float = 50.0,
    max_retries: int = 5,
    parent_run_id: str | None = None,
    initial_status: str = "pending",
    initial_modal_call_id: str | None = None,
) -> None:
    """Insert a fresh row.

    `initial_status` defaults to 'pending' (orchestrator picks up). Set to
    'queued' AND set `initial_modal_call_id` if the caller is claiming the
    row to spawn manually — this closes the dispatch-race window with the
    scheduled orchestrator tick (orchestrator.tick skips
    'queued + modal_call_id != None').
    """
    if initial_status not in ("pending", "queued"):
        raise ValueError(f"initial_status must be 'pending' or 'queued', got {initial_status}")
    if initial_status == "queued" and initial_modal_call_id is None:
        raise ValueError("initial_status='queued' requires initial_modal_call_id (race-safe claim)")
    reg = _registry()
    key = _run_key(run_id)
    if key in reg:
        raise ValueError(f"run_id already exists in registry: {run_id}")
    row = {
        "id": run_id,
        "phase": phase,
        "config_path": config_path,
        "config_sha": config_sha(config_path),
        "git_sha": git_sha,
        "status": initial_status,
        "gpu_allocated": None,
        "gpu_attempted": [],
        "modal_call_id": initial_modal_call_id,
        "checkpoint_iter": 0,
        "target_iter": int(target_iter),
        "submitted_at": _now(),
        "started_at": None,
        "last_heartbeat": None,
        "completed_at": None,
        "retries": 0,
        "max_retries": int(max_retries),
        "budget_usd": float(budget_usd),
        "error_msg": None,
        "parent_run_id": parent_run_id,
        "cost_usd": None,
    }
    reg[key] = row


def update_run(run_id: str, **fields) -> None:
    """Atomic per-row update. Rejects unknown fields (catches typos)."""
    bad = set(fields) - _RUN_FIELDS
    if bad:
        raise KeyError(f"unknown run fields: {sorted(bad)}")
    reg = _registry()
    key = _run_key(run_id)
    row = reg.get(key)
    if row is None:
        raise KeyError(f"run not found: {run_id}")
    row = {**row, **fields}
    reg[key] = row


def get_run(run_id: str) -> dict | None:
    return _registry().get(_run_key(run_id))


def list_runs(
    *,
    status: str | None = None,
    statuses: list[str] | None = None,
    phase: str | None = None,
) -> list[dict]:
    rows = []
    for k in _registry().keys():
        if not k.startswith(_RUN_KEY):
            continue
        r = _registry().get(k)
        if r is None:
            continue  # deleted concurrently
        if status is not None and r.get("status") != status:
            continue
        if statuses is not None and r.get("status") not in statuses:
            continue
        if phase is not None and r.get("phase") != phase:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("submitted_at", 0))
    return rows


def append_attempted_gpu(run_id: str, gpu: str) -> None:
    reg = _registry()
    key = _run_key(run_id)
    row = reg.get(key)
    if row is None:
        raise KeyError(run_id)
    attempted = list(row.get("gpu_attempted") or [])
    if gpu not in attempted:
        attempted.append(gpu)
    row = {**row, "gpu_attempted": attempted}
    reg[key] = row


def reap_stale(stale_seconds: int = 300) -> int:
    """Mark running rows with no recent heartbeat as 'interrupted'.
    Returns count reaped."""
    cutoff = _now() - stale_seconds
    n = 0
    for r in list_runs(status="running"):
        hb = r.get("last_heartbeat")
        if hb is None or hb < cutoff:
            update_run(r["id"], status="interrupted",
                       error_msg="heartbeat stale")
            n += 1
    return n


# ---- ES eval rows ----

def insert_es_eval(
    *,
    run_id: str,
    generation: int,
    pop_idx: int,
    mask_seed: int,
) -> None:
    reg = _registry()
    reg[_eseval_key(run_id, generation, pop_idx)] = {
        "run_id": run_id,
        "generation": int(generation),
        "pop_idx": int(pop_idx),
        "mask_seed": int(mask_seed),
        "fitness": None,
        "gpu_used": None,
        "status": "pending",
        "started_at": None,
        "completed_at": None,
    }


def update_es_eval(
    *,
    run_id: str,
    generation: int,
    pop_idx: int,
    **fields,
) -> None:
    reg = _registry()
    key = _eseval_key(run_id, generation, pop_idx)
    row = reg.get(key)
    if row is None:
        raise KeyError(key)
    reg[key] = {**row, **fields}


def list_es_evals(
    run_id: str, generation: int | None = None, status: str | None = None,
) -> list[dict]:
    prefix = f"{_ESEVAL_KEY}{run_id}:"
    rows = []
    for k in _registry().keys():
        if not k.startswith(prefix):
            continue
        r = _registry().get(k)
        if r is None:
            continue
        if generation is not None and r["generation"] != generation:
            continue
        if status is not None and r["status"] != status:
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r["generation"], r["pop_idx"]))
    return rows


# ---- legacy compatibility (callers used to expect a connect() handle) ----

def connect(*_a, **_kw):
    """Legacy shim. New code calls module-level functions directly. The
    return value is ignored; provided for places that did `conn = ...`
    then passed `conn` around. Future cleanup will drop these callsites."""
    class _Shim:
        def close(self): pass
    return _Shim()
