# Modal infrastructure plan — run tracking, resumability, GPU fallback

**Date**: 2026-04-27
**Branch**: `research/ogbench-april-2026`
**Worktree**: `../ntm-frozen-gemma-ogbench`
**Owner**: ab@abay.tech (Agent 4)
**Scope**: serves Phase 1 (DT spike) + Phase 1b (n=3) + Phase 2 (ES circuit-ID, N=50). Same infra for cube-double IQL extension if/when added.

---

## 1. Goals + non-goals

**Goals**

- **State**: every run registered + persisted across orchestrator restarts.
- **Resumability**: any interrupted run picks up from last checkpoint; no manual re-launch.
- **Fallback**: B200 → H200 → H100 → A100-80 → L40S → A100-40 priority list; on Modal capacity-fail, auto-bump.
- **Visibility**: operator CLI `list` / `status` / `cancel` / `submit`.
- **Algorithm**: deterministic state machine, no implicit retries, no silent error-swallowing.

**Non-goals**

- No web UI / dashboard. CLI is enough.
- No real DB. SQLite on Modal Volume is enough.
- No Kubernetes / Docker / Compose. Modal handles containers.
- No cross-region / multi-cloud. Modal-only.
- No autoscaler heuristics beyond the fallback list.
- No metrics server / Grafana. `metrics.json` per run + final report sufficient.

---

## 2. Architecture

```
[operator CLI]  ───────►  modal.Volume("runs-db")  ◄────  Modal function workers
       │                       (SQLite registry)               │
       │                                                       │
       ▼                                                       ▼
  modal run -m infra.cli         orchestrate (scheduled, 5m)   train_dt / es_fitness
  submit | list | status                  │                    (write heartbeat
                                          │                     + checkpoint)
                                          ▼
                              picks pending/interrupted runs,
                              allocates GPU via fallback list,
                              spawns worker
```

**Storage layout** (Modal Volumes):

| volume | purpose |
|---|---|
| `runs-db` | `registry.sqlite` — single source of truth |
| `gemma-weights` | Gemma 4 31B layer shards (load once, reuse forever) |
| `torch-compile-cache` | torch.compile JIT cache, persisted across containers |
| `runs-data` | `runs/<run_id>/{config.yaml, metrics.json, checkpoints/, logs/}` |

---

## 3. Registry schema

SQLite tables, single file on `runs-db` volume:

```sql
CREATE TABLE runs (
    id              TEXT PRIMARY KEY,    -- "E0_AM_navigate_s42_g1234567"
    phase           TEXT NOT NULL,       -- "phase1" | "phase1b" | "phase2_es" | "iql_cube_double"
    config_path     TEXT NOT NULL,       -- repo-relative path to yaml
    config_sha      TEXT NOT NULL,       -- sha256 of config content (drift detection)
    git_sha         TEXT NOT NULL,       -- commit at submission
    status          TEXT NOT NULL,       -- pending|queued|running|interrupted|completed|failed|cancelled
    gpu_allocated   TEXT,                -- e.g. "B200"
    gpu_attempted   TEXT NOT NULL DEFAULT '[]',  -- JSON list ["B200","H200"] in order tried
    modal_call_id   TEXT,                -- Modal function call object_id
    checkpoint_iter INTEGER DEFAULT 0,
    target_iter     INTEGER NOT NULL,
    submitted_at    INTEGER NOT NULL,    -- unix epoch
    started_at      INTEGER,
    last_heartbeat  INTEGER,
    completed_at    INTEGER,
    retries         INTEGER NOT NULL DEFAULT 0,
    max_retries     INTEGER NOT NULL DEFAULT 5,
    error_msg       TEXT,
    parent_run_id   TEXT                 -- ES generation rows reference parent ES run
);

CREATE INDEX runs_status ON runs(status);
CREATE INDEX runs_phase ON runs(phase);

CREATE TABLE es_evals (
    run_id          TEXT NOT NULL,       -- FK runs.id (parent ES run)
    generation      INTEGER NOT NULL,
    pop_idx         INTEGER NOT NULL,
    mask_seed       INTEGER NOT NULL,
    fitness         REAL,
    gpu_used        TEXT,
    status          TEXT NOT NULL,       -- pending|running|completed|failed
    started_at      INTEGER,
    completed_at    INTEGER,
    PRIMARY KEY (run_id, generation, pop_idx)
);

CREATE INDEX es_evals_status ON es_evals(run_id, status);
```

---

## 4. State machine (training run)

```
        submit                  orchestrator                worker first
  pending ──────► queued ────────────────────► running ─────heartbeat──┐
                    │                              │                   │
                    │                              │  heartbeat stale  │
                    │                              ▼                   │
                    │                       interrupted                │
                    │                              │                   │
                    │  ◄───────────────────────────┘                   │
                    │  (orchestrator re-queues with resume=True,       │
                    │   increments retries)                            │
                    │                                                  │
                    ▼                                                  ▼
             modal call fails                              worker writes final
             on every GPU                                  metrics.json + status
                    │                                                  │
                    ▼                                                  ▼
                 failed                                            completed
```

**Status transitions** (only these are legal):

| from | to | trigger |
|---|---|---|
| pending | queued | orchestrator picks up |
| queued | running | worker writes first heartbeat |
| queued | failed | all GPUs in priority list exhausted AND `retries >= max_retries` |
| running | completed | worker hits `target_iter` and writes final metrics |
| running | interrupted | `now() - last_heartbeat > 5 min` while status='running' |
| running | failed | worker writes explicit error AND `retries >= max_retries` |
| interrupted | queued | orchestrator re-queues with `resume=True`, `retries++` |
| any non-terminal | cancelled | operator CLI |

---

## 5. Hardware allocation algorithm

```python
GPU_PRIORITY = [
    # (modal_gpu_name, vram_gb, $/hr)
    ("B200",      192, 6.25),
    ("H200",      141, 4.54),
    ("H100",       80, 3.95),
    ("A100-80GB",  80, 2.50),
    ("L40S",       48, 1.95),
    ("A100-40GB",  40, 2.10),
]

MIN_VRAM_GB = 24  # Walker2d hit ~14 GB; 24 GB safe margin

def pick_gpu(attempted: list[str]) -> str | None:
    """Return next GPU to try, or None if all exhausted."""
    for name, vram, _ in GPU_PRIORITY:
        if vram < MIN_VRAM_GB:
            continue
        if name in attempted:
            continue
        return name
    return None
```

**Allocation sequence per run**:

1. Orchestrator calls `pick_gpu(attempted=run.gpu_attempted)` → returns `B200` (or next).
2. Spawn Modal function with `gpu=name`. Modal either accepts the call or raises `modal.exception.NotFoundError` / `OutOfStockError` (capacity-fail).
3. **On capacity-fail**: append `name` to `run.gpu_attempted`, set `status=queued`, return to step 1.
4. **On all-exhausted** (`pick_gpu()` returns None): set `status=queued` (keep waiting), reset `gpu_attempted=[]` after 1-hour cooldown, retry from top of list.
5. **On `retries >= max_retries`**: set `status=failed` with error `"all GPU types exhausted after N retries"`.

**Why we don't auto-fall to <24 GB**: Walker2d compile + bf16 forward at our config OOMs below ~14 GB. 24 GB minimum hard floor; A10/L4/T4 disqualified.

**Why no quota-checking before spawn**: Modal's API is the source of truth; checking quota separately introduces TOCTOU bugs. Just spawn and react to the failure.

---

## 6. Resumability

### 6.1 Phase 1 / 1b / IQL training runs

`train_ogbench.py` already saves checkpoint every `eval_every` iters to `runs/<run_id>/checkpoints/last.pt` (atomic rename) plus optional per-iter snapshots.

Add to `train_ogbench.py`:

```python
def train(cfg, device, config_path=None, resume_run_id=None):
    if resume_run_id is not None:
        ckpt_path = volume_path(f"runs-data/{resume_run_id}/checkpoints/last.pt")
        ckpt = torch.load(ckpt_path)
        start_iter = ckpt["iteration"] + 1
        # restore trainable params, optimizer state, RNG, dataset stats
        ...
    else:
        start_iter = 0

    # heartbeat thread
    threading.Thread(target=heartbeat_loop, args=(run_id,), daemon=True).start()

    for it in range(start_iter, total_iters):
        ...
```

**Heartbeat loop**:

```python
def heartbeat_loop(run_id, interval_s=30):
    while True:
        registry.update(run_id, last_heartbeat=int(time.time()))
        time.sleep(interval_s)
```

**Stale threshold**: 5× heartbeat interval = 150 s. Orchestrator marks `interrupted` if `now() - last_heartbeat > 300`.

**RNG state**: must be saved alongside model state in checkpoint to bit-exactly resume. Add `torch.random.get_rng_state()`, `np.random.get_state()`, `random.getstate()`, dataloader RNG to `last.pt`.

**Optimizer state**: also saved. AdamW second-moment estimates matter post-warmup.

### 6.2 Phase 2 ES

ES restart granularity = **single fitness eval**, not whole generation.

```
parent ES run state:
  - generation 0: 50/50 evals completed → moves to gen 1
  - generation 1: 17/50 evals completed, container died
                  on restart, orchestrator finds 33 pending evals → re-spawns those 33
                  no work lost
  - generation 1: 50/50 → fitness vector assembled → ES update → gen 2
```

**Mask determinism**: every ES eval has `mask_seed` (= `gen * 1_000_000 + pop_idx`) stored in `es_evals` row. Same seed → same mask. Idempotent re-execution.

**Fitness aggregation**: only when ALL `es_evals` rows in a generation have `status=completed` → orchestrator computes ES update + writes next generation's pending evals.

### 6.3 What is NOT recoverable

- compile-cache on volume corrupted → manual nuke + re-warmup
- Gemma weights volume corrupted → re-upload (one-time setup)
- registry.sqlite corrupted → no automatic recovery; manual SQLite repair / restore from backup. Mitigation: SQLite WAL mode + periodic `.backup` snapshot to a sibling file.

---

## 7. Modal app skeleton

```python
# infra/modal_app.py
import modal

app = modal.App("ntm-frozen-gemma-ogbench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers", "ogbench", "h5py", ...)
    .add_local_dir("src", "/repo/src")
    .add_local_dir("configs", "/repo/configs")
)

vol_runs = modal.Volume.from_name("runs-db",   create_if_missing=True)
vol_data = modal.Volume.from_name("runs-data", create_if_missing=True)
vol_wts  = modal.Volume.from_name("gemma-weights")              # uploaded once
vol_jit  = modal.Volume.from_name("torch-compile-cache", create_if_missing=True)

VOLUMES = {
    "/vol/runs": vol_runs,
    "/vol/data": vol_data,
    "/vol/weights": vol_wts,
    "/vol/jit": vol_jit,
}

@app.function(
    image=image, volumes=VOLUMES,
    gpu="B200",  # overridden by .with_options(gpu=...) at spawn time
    timeout=24 * 3600,
    retries=0,    # we handle retries ourselves via orchestrator
)
def train_dt(run_id: str, config_path: str, resume: bool):
    from src import train_ogbench
    from infra.registry import update
    update(run_id, status="running", started_at=int(time.time()))
    # run training; heartbeat thread internal
    ...

@app.function(image=image, volumes=VOLUMES, gpu="B200", timeout=1800, retries=0)
def es_fitness(run_id: str, generation: int, pop_idx: int, mask_seed: int):
    from infra.es_worker import score_mask
    return score_mask(run_id, generation, pop_idx, mask_seed)

@app.function(
    image=image, volumes=VOLUMES, cpu=1.0, timeout=600,
    schedule=modal.Period(minutes=5),  # auto-tick
)
def orchestrate():
    from infra.orchestrator import tick
    tick()
```

---

## 8. Orchestrator algorithm

```python
# infra/orchestrator.py
def tick() -> None:
    """Single dispatcher pass. Runs every 5 min via Modal schedule
    OR on-demand via CLI."""

    # 1. Reap stale heartbeats → interrupted
    reap_stale(stale_seconds=300)

    # 2. Re-queue interrupted (with cooldown if recent)
    requeue_interrupted()

    # 3. For each pending/queued run, attempt allocation
    for run in registry.list(status_in=["pending", "queued"]):
        gpu = pick_gpu(attempted=json.loads(run.gpu_attempted))
        if gpu is None:
            handle_gpu_exhaustion(run)
            continue
        spawn_worker(run, gpu)

    # 4. For each parent ES run with status=running:
    #    - check if current generation's evals are complete
    #    - if yes, compute ES update, queue next generation's evals
    #    - if generation budget exhausted, mark ES run completed
    advance_es_runs()
```

**`handle_gpu_exhaustion`**:

```python
def handle_gpu_exhaustion(run):
    # All GPU types tried; reset attempt list and back off.
    if now() - run.submitted_at > GPU_COOLDOWN_S:  # 1h
        registry.update(run.id, gpu_attempted="[]", retries=run.retries + 1)
        if run.retries >= run.max_retries:
            registry.update(run.id, status="failed",
                            error_msg="GPU pool exhausted")
    # else: leave queued, next tick retries
```

**`spawn_worker`**:

```python
def spawn_worker(run, gpu):
    if run.phase in ("phase1", "phase1b", "iql_cube_double"):
        fn = train_dt.with_options(gpu=gpu)
        call = fn.spawn(run_id=run.id, config_path=run.config_path,
                        resume=(run.status == "queued" and run.checkpoint_iter > 0))
    elif run.phase == "phase2_es":
        # ES parent run: spawn pending fitness evals from current generation
        spawn_es_fitness_for_pending(run, gpu)
        return
    else:
        raise ValueError(f"unknown phase: {run.phase}")

    attempted = json.loads(run.gpu_attempted) + [gpu]
    registry.update(run.id, status="queued",
                    gpu_attempted=json.dumps(attempted),
                    gpu_allocated=gpu, modal_call_id=call.object_id)
```

**Capacity-fail handling**: `train_dt.spawn(...)` returns immediately; capacity-fail surfaces when Modal tries to schedule. Worker function entrypoint catches `modal.exception.OutOfStockError` at start, writes `error_msg="capacity-fail on <gpu>"`, returns. Orchestrator's next tick detects no heartbeat → marks interrupted → re-queues with that GPU in `gpu_attempted` → tries next.

---

## 9. CLI surface

```
modal run -m infra.cli -- submit --config configs/E0_AM_navigate_singletask_s42.yaml --phase phase1
modal run -m infra.cli -- list  [--status running|pending|...] [--phase phase2_es]
modal run -m infra.cli -- status <run_id>
modal run -m infra.cli -- cancel <run_id>
modal run -m infra.cli -- resume <run_id>          # explicit operator override
modal run -m infra.cli -- tick                     # manual orchestrator pass
modal run -m infra.cli -- gpu-pool                 # show priority list + last-attempt stats
```

`submit` writes a row with `status=pending`. Next `tick` (auto or manual) picks it up.

---

## 10. Failure modes + mitigations

| failure | detection | mitigation |
|---|---|---|
| Modal preempts container | heartbeat stale > 5 min | orchestrator re-queues with `resume=True`, ckpt picks up |
| GPU type unavailable | `OutOfStockError` raised in worker entrypoint | append to `gpu_attempted`, fall to next priority |
| Code crash mid-training | worker writes `status=failed`, `error_msg` | if `retries < max`, re-queue (could be transient); else terminal |
| OOM | exception → worker `status=failed` | bump min_vram for this run's `phase`, re-queue |
| Volume disk full | write fails | manual; alarm via SQLite-row error_msg; orchestrator skips writes-only ticks |
| Registry corruption | SQLite read fails | restore from `.backup` sidecar; resumes |
| compile-cache miss | first run on new GPU type pays ~3-5 min JIT | acceptable; cache then shared |
| Gemma weight load slow | first run pulls 6 GB | one-time; cached on volume |
| ES generation has straggler eval (one container slow) | generation can't complete | timeout per eval (1800s); straggler force-killed → eval `status=failed` → orchestrator re-spawns it |
| operator submits config that doesn't parse | `submit` validates + rejects | early error, no row created |

---

## 11. Cost guardrails

Per-run hard caps in registry:

```sql
ALTER TABLE runs ADD COLUMN budget_usd REAL DEFAULT 50.0;
```

Worker checks `(now - started_at) * gpu_hourly_rate > budget_usd` every heartbeat → if true, write `status=failed`, `error_msg="budget cap"`. Operator can raise via `cancel` + new submit with bigger budget.

Phase 2 ES has separate aggregate cap on parent run. `cancel <es_run_id>` cascades to all `es_evals` rows.

---

## 12. Pre-launch checklist (per run)

- [ ] `git status` clean OR explicit dirty-tree flag at submit
- [ ] config YAML parses
- [ ] config doesn't reference paths outside `/vol/*` or `/repo/*`
- [ ] `gemma-weights` volume contains required L24-29 shards
- [ ] `runs-db` volume mounted, `registry.sqlite` accessible
- [ ] `target_iter` and `eval_every` consistent with checkpoint cadence
- [ ] `budget_usd` set explicitly (no silent default in production submits)

---

## 13. Out-of-scope (defer)

- Worktree-aware orchestrator (multiple branches submitting same `run_id` clash) — for now, submitter is responsible for unique IDs
- Multi-region / multi-cloud
- Slack / email notifications on failure (Modal has built-in logs; manual `list --status failed` is enough)
- ES async / streaming variants — sync only for now (per Phase 2 plan §9.3)
- Adaptive population sizing based on convergence
- Inter-run resource scheduling (priority lanes) — FIFO within phase

---

## 14. Files to land

```
infra/
  __init__.py
  registry.py        # SQLite schema + CRUD
  hardware.py        # GPU priority list + pick_gpu()
  orchestrator.py    # tick(), reap, requeue, spawn
  modal_app.py       # modal.App + functions + volumes
  cli.py             # submit/list/status/cancel/tick/gpu-pool
  es_worker.py       # score_mask() — fitness evaluator
  resume.py          # checkpoint load/save with RNG state
```

Plus:

- `src/train_ogbench.py` — extend with `resume_run_id` param + heartbeat thread
- `configs/*.yaml` — add `target_iter`, `budget_usd`, `min_vram_gb` fields (defaults if absent)

---

## 15. Pre-reg

This infra plan was registered before any Modal account was provisioned. Decision rules in §4 (state machine), §5 (allocation), §6 (resumability) are binding. Any deviation must be documented in a follow-up plan + log entry.

Author: ab@abay.tech (Agent 4), 2026-04-27.
