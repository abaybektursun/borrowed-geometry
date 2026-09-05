# Registry backend decision (BLOCKER B6)

**Date**: 2026-04-27
**Branch**: `research/ogbench-april-2026`
**Status**: decision pending operator approval before commit
**Audit ref**: `research/2026-04-27_pre_spend_audit.md` §B6

---

## Problem

Phase 2 ES will spawn up to 50 concurrent Modal containers per generation, all needing to read/write a shared registry (run state + per-eval fitness). The current SQLite-on-Modal-Volume design has uncertain consistency guarantees:

- Modal Volumes commit at container shutdown OR explicit `volume.commit()` call.
- Mid-container writes are container-local; not visible across containers without `volume.reload()`.
- SQLite WAL adds a `-wal` file that needs to sync atomically with the main DB; volume reloads mid-transaction can break this.

**Failure modes if unfixed**:
- Worker writes heartbeat → not visible to orchestrator → spurious `interrupted` mark.
- ES worker A writes fitness for `(gen=3, pop=7)`; aggregation tick reads stale → recomputes ES update with hole → garbage gradient.
- Concurrent INSERT/UPDATE → SQLite "database is locked" errors on busy timeouts.

**Cost of state corruption**: catastrophic. Lost runs, wrong ES updates, ~$500-1000 of Phase 2 compute on garbage.

---

## Options

| option | consistency | concurrent writes | API complexity | $ cost | local-test |
|---|---|---|---|---|---|
| **A. SQLite + explicit volume.commit/reload** | manual via Modal API | poor (locks) | medium | $0 | yes |
| **B. modal.Dict** | strong (Modal-managed) | good | low | $0 (free tier) | requires Modal CLI |
| **C. Hosted Postgres (Neon free tier)** | strong (ACID) | excellent | medium | $0 (free tier 0.5 GB) | yes (pg locally) |
| **D. Modal Queue + single-writer orchestrator** | event-sourced | trivial | high | $0 | no |

---

## Comparison

### A. SQLite + manual volume sync

```python
# every write
volume.reload()                    # pull latest
conn = sqlite3.connect(...); ... conn.commit(); conn.close()
volume.commit()                    # push our changes
```

- **Pros**: keeps existing schema + SQL queries.
- **Cons**: pull-write-push pattern is racy (TOCTOU); Modal volume API may rate-limit reload/commit; SQLite locking still triggers under bursty writes.
- **Verdict**: not robust for 50-concurrent. Reject.

### B. modal.Dict

```python
import modal
runs = modal.Dict.from_name("ntm-runs", create_if_missing=True)
runs[f"run:{run_id}"] = {"status": "running", ...}    # JSON-serialised dict
status_runs = [k for k in runs.keys() if k.startswith("run:") and runs[k]["status"] == "running"]
```

- **Pros**: Modal-managed strong consistency; primitives are atomic (`__setitem__` is one operation); zero infra to maintain; works seamlessly across containers.
- **Cons**: lose SQL queries — filtering becomes Python iteration. At our scale (~200 runs, ~5000 ES eval rows), trivial. No transactions across keys (each `__setitem__` atomic on its own).
- **Concurrency primitive**: `modal.Dict` is a key-value store with per-key atomic writes. There is no compare-and-set / atomic-increment in the public API. For the few places we need CAS (race on `status` transition), we use a per-run "lock key" pattern: `lock:{run_id}` set with TTL.
- **Verdict**: simplest match for our scale + consistency needs.

### C. Hosted Postgres (Neon free tier)

```python
import psycopg
conn = psycopg.connect(os.environ["DATABASE_URL"])
# same SQL as today
```

- **Pros**: real concurrent writes; preserves existing SQL schema; Neon free tier is 0.5 GB (we'll use < 5 MB); local Postgres for tests is well-supported.
- **Cons**: external service dependency (account, connection string in env, network failures); migration tooling needed; psycopg in image; one more secret to manage.
- **Verdict**: most "professional" but needlessly heavyweight for a 200-run, 5K-row workload.

### D. Modal Queue + single-writer orchestrator

```python
hb_queue = modal.Queue.from_name("heartbeats", create_if_missing=True)
# worker
hb_queue.put({"run_id": run_id, "ts": time.time(), "iter": iteration})
# orchestrator drains queue, updates SQLite (orchestrator-only writer)
```

- **Pros**: only orchestrator writes the registry → no concurrency on the DB.
- **Cons**: workers can't query their own state (e.g., resume_run_id paths) without a separate read channel; requires careful queue draining; failure modes spread across queue + DB.
- **Verdict**: clever but adds coordination layers we don't need.

---

## Recommendation: **B (modal.Dict)**

For our scale and concurrency requirements, modal.Dict is the right primitive:

- Strong consistency for free.
- Zero ops overhead.
- Works in-process for CLI (via `modal.Dict.from_name`) and inside functions identically.
- Loss of SQL is irrelevant at our row count.

### API surface

Same public surface as `infra/registry.py` today (`insert_run`, `update_run`, `get_run`, `list_runs`, `reap_stale`, etc.) but backed by modal.Dict:

```python
# infra/registry.py — modal.Dict-backed implementation

import modal

_dict_handle = None

def _runs() -> modal.Dict:
    global _dict_handle
    if _dict_handle is None:
        _dict_handle = modal.Dict.from_name("ntm-runs-registry", create_if_missing=True)
    return _dict_handle


def insert_run(*, run_id: str, phase: str, ...) -> None:
    key = f"run:{run_id}"
    if key in _runs():
        raise ValueError(f"run already exists: {run_id}")
    _runs()[key] = {
        "id": run_id, "phase": phase, "status": "pending", ...
    }


def update_run(run_id: str, **fields) -> None:
    key = f"run:{run_id}"
    row = _runs().get(key)
    if row is None:
        raise KeyError(run_id)
    row = {**row, **fields}
    _runs()[key] = row    # atomic per-key write


def get_run(run_id: str) -> dict | None:
    return _runs().get(f"run:{run_id}")


def list_runs(status=None, phase=None, statuses=None) -> list[dict]:
    rows = []
    for k in _runs().keys():
        if not k.startswith("run:"):
            continue
        r = _runs()[k]
        if status and r.get("status") != status:
            continue
        if statuses and r.get("status") not in statuses:
            continue
        if phase and r.get("phase") != phase:
            continue
        rows.append(r)
    rows.sort(key=lambda r: r.get("submitted_at", 0))
    return rows


def reap_stale(stale_seconds: int) -> int:
    cutoff = int(time.time()) - stale_seconds
    n = 0
    for r in list_runs(status="running"):
        hb = r.get("last_heartbeat")
        if hb is None or hb < cutoff:
            update_run(r["id"], status="interrupted",
                       error_msg="heartbeat stale")
            n += 1
    return n


# es_evals: same pattern with key prefix "eseval:{run_id}:{gen:06d}:{pop:04d}"
```

Removes `connect()` call entirely — no connection lifecycle, no SQLite, no Volume.

### Race-condition handling

The two CAS-needing transitions:

1. `running → interrupted` (orchestrator-driven; only orchestrator writes this; no race).
2. `pending → queued` after spawn (orchestrator writes this; only orchestrator dispatches; no race).

Workers only ever update fields on rows they own (heartbeat, checkpoint_iter, status=completed/failed of their own run). No two workers touch the same key.

Multiple orchestrator instances running concurrently is the only real race. We avoid this by running orchestrator on Modal's `schedule=` decorator (single-instance scheduled function); manual ticks via CLI are operator-driven and infrequent.

### Migration plan

1. New `infra/registry_dict.py` mirrors the current `registry.py` API surface but uses modal.Dict.
2. Local CLI tests: `modal.Dict` works locally too (transparent — same `from_name`, just makes RPC calls).
3. Existing tests (the smoke test at audit time) re-run against the new backend; semantics identical.
4. Old `registry.py` deleted; `registry_dict.py` renamed to `registry.py`.

### What we lose vs SQLite

- **Multi-key transactions**: e.g., "atomically advance generation and queue next gen evals". Currently advance_generation writes to both `runs` table and `es_evals` table. With modal.Dict, this becomes two sequential writes. If process dies between them: half-applied state. **Mitigation**: write a "pending advance" key first (`advance:{run_id}:{gen}`), then `runs` update, then per-eval rows, then delete pending advance. Orchestrator on next tick checks for pending advances and re-runs them idempotently.
- **Range queries**: list_runs scans all keys. At 200 runs / 5K eval rows, that's a few hundred ms — acceptable.
- **SQL aggregation**: report-style "avg fitness per generation" must be computed in Python. Trivial.

### Cost

modal.Dict is free for the volumes we'd use (kilobytes of state per run × ~200 runs ≈ < 1 MB). No cost.

---

## Decision

**Adopt B (modal.Dict).** Refactor `infra/registry.py` to be modal.Dict-backed.

Time to implement: small refactor; same public API; removes `connect()` lifecycle. Smoke tests rerun against the new backend.

This decision is reversible — if we ever hit limits (key count, request rate), migrate to Postgres later by swapping the implementation.

---

## Followups

- Refactor `infra/registry.py` per the API sketch above.
- Update `infra/orchestrator.py` and `src/train_ogbench.py` callsites (drop `connect()` boilerplate).
- Update `infra/cli.py` similarly.
- Re-run the smoke test from earlier on the new backend; behavior should be identical.
- Verify modal.Dict works locally (no Modal app deployed) — should via the CLI auth.

Author: ab@abay.tech (Agent 4), 2026-04-27.
