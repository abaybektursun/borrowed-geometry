# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only. Callers of
# fn.with_options(gpu=...) must pass one of those.
"""Orchestrator — picks pending/interrupted runs, allocates GPU, spawns workers.

See research/2026-04-27_modal_infra_plan.md §4 (state machine), §8 (algorithm).
"""

from __future__ import annotations

import time

from . import hardware, registry

GPU_COOLDOWN_S = 3600  # all-types-exhausted cooldown before reset


def _now() -> int:
    return int(time.time())


def reap() -> int:
    """Mark stale running rows as interrupted. Returns reap count."""
    return registry.reap_stale(stale_seconds=300)


def requeue_interrupted() -> int:
    """Move interrupted → pending (with retry++). Returns count."""
    rows = registry.list_runs(status="interrupted")
    n = 0
    for r in rows:
        if r["retries"] >= r["max_retries"]:
            registry.update_run(r["id"], status="failed",
                                error_msg=f"interrupted, retries exhausted ({r['retries']})")
            continue
        registry.update_run(r["id"],
                            status="pending",
                            retries=r["retries"] + 1,
                            last_heartbeat=None,
                            gpu_allocated=None)
        n += 1
    return n


def _handle_gpu_exhaustion(row) -> None:
    """All GPU types tried this cycle. Cool down + reset + maybe fail."""
    age = _now() - row["submitted_at"]
    if age <= GPU_COOLDOWN_S:
        return
    if row["retries"] + 1 >= row["max_retries"]:
        registry.update_run(row["id"], status="failed",
                            error_msg="GPU pool exhausted, retries maxed")
        return
    registry.update_run(row["id"],
                        status="pending",
                        gpu_attempted=[],
                        retries=row["retries"] + 1)


APP_NAME = "ntm-frozen-gemma-ogbench"


def _train_dt_handle(gpu: str):
    """Look up the DEPLOYED train_dt function by name. Works from both
    inside-Modal and local CLI contexts (unlike a direct import which
    requires an active app context)."""
    import modal
    fn = modal.Function.from_name(APP_NAME, "train_dt")
    return fn.with_options(gpu=gpu)


def _es_fitness_handle(gpu: str):
    import modal
    fn = modal.Function.from_name(APP_NAME, "es_fitness")
    return fn.with_options(gpu=gpu)


def _spawn_train_dt(row, gpu: str):
    fn = _train_dt_handle(gpu)
    return fn.spawn(
        run_id=row["id"],
        config_path=row["config_path"],
        resume=(row["checkpoint_iter"] > 0),
    )


def _spawn_es_fitness_for_pending(parent_row, gpu: str) -> None:
    """ES parent run: spawn one worker per pending fitness eval in the
    current generation."""
    pending = registry.list_es_evals(parent_row["id"], status="pending")
    if not pending:
        return
    fn = _es_fitness_handle(gpu)
    for ev in pending:
        call = fn.spawn(
            run_id=parent_row["id"],
            generation=ev["generation"],
            pop_idx=ev["pop_idx"],
            mask_seed=ev["mask_seed"],
        )
        registry.update_es_eval(
            run_id=parent_row["id"],
            generation=ev["generation"],
            pop_idx=ev["pop_idx"],
            status="running", gpu_used=gpu, started_at=_now(),
        )
        if call is not None and parent_row.get("modal_call_id") is None:
            registry.update_run(parent_row["id"],
                                modal_call_id=call.object_id)


def dispatch(row) -> None:
    """Allocate next GPU + spawn worker. Updates row state."""
    attempted = list(row.get("gpu_attempted") or [])
    gpu = hardware.pick_gpu(attempted)
    if gpu is None:
        _handle_gpu_exhaustion(row)
        return

    if row["phase"] in ("phase1", "phase1b", "iql_cube_double"):
        call = _spawn_train_dt(row, gpu)
        modal_call_id = call.object_id if call is not None else None
    elif row["phase"] == "phase2_es":
        _spawn_es_fitness_for_pending(row, gpu)
        modal_call_id = None
    else:
        registry.update_run(row["id"], status="failed",
                            error_msg=f"unknown phase: {row['phase']}")
        return

    attempted = attempted + [gpu]
    registry.update_run(
        row["id"],
        status="queued",
        gpu_attempted=attempted,
        gpu_allocated=gpu,
        modal_call_id=modal_call_id,
    )


def advance_es_runs() -> None:
    """For each phase2_es run with status=running, check if current
    generation's evals are complete. If yes, compute ES update."""
    from .es_worker import advance_generation
    es_runs = registry.list_runs(status="running", phase="phase2_es")
    for r in es_runs:
        all_evals = registry.list_es_evals(r["id"])
        if not all_evals:
            continue
        cur_gen = max(e["generation"] for e in all_evals)
        cur_evals = [e for e in all_evals if e["generation"] == cur_gen]
        if any(e["status"] != "completed" for e in cur_evals):
            continue
        advance_generation(r, cur_gen, cur_evals)


def tick() -> dict:
    """Single dispatcher pass. Returns counters for logging."""
    n_reaped = reap()
    n_requeued = requeue_interrupted()
    pending = registry.list_runs(statuses=["pending", "queued"])
    n_dispatched = 0
    for row in pending:
        if row["status"] == "queued" and row.get("modal_call_id") is not None:
            continue
        dispatch(row)
        n_dispatched += 1
    advance_es_runs()
    return {
        "reaped": n_reaped,
        "requeued": n_requeued,
        "dispatched": n_dispatched,
        "ts": _now(),
    }
