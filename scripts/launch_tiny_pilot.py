"""End-to-end run launcher (used for both the tiny pilot AND the real Phase 1 spike).

Inserts a phase1 row into the modal.Dict registry, spawns
modal_app.train_dt, blocks until completion, reports final state.

Usage:
    python scripts/launch_tiny_pilot.py [CONFIG_PATH] [PHASE]
        CONFIG_PATH defaults to configs/phase1__E0_AM_tiny__s42.yaml
        PHASE defaults to phase1
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "configs/phase1__E0_AM_tiny__s42.yaml"
PHASE = sys.argv[2] if len(sys.argv) > 2 else "phase1"


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def main() -> int:
    import yaml
    import uuid
    cfg = yaml.safe_load(Path(CONFIG_PATH).read_text())
    seed = cfg["seed"]
    exp = cfg["ablation"]
    target_iter = cfg["train"]["total_iterations"]
    budget = cfg.get("budget_usd", 5.0)

    iso = dt.datetime.utcnow().strftime("%Y%m%dT%H%MZ")
    run_id = f"{PHASE}__{exp}__s{seed}__{iso}"
    print(f"[pilot] run_id = {run_id}")
    print(f"[pilot] config = {CONFIG_PATH}")
    print(f"[pilot] target_iter = {target_iter}  budget_usd = ${budget}")

    # Race-safe insert: status=queued + placeholder modal_call_id so the
    # scheduled orchestrate_tick skips this row. We replace the placeholder
    # with the real call_id after spawn.
    from infra import registry
    placeholder = f"manual-pilot-{uuid.uuid4().hex[:8]}"
    registry.insert_run(
        run_id=run_id,
        phase=PHASE,
        config_path=CONFIG_PATH,
        git_sha=_git_sha(),
        target_iter=int(target_iter),
        budget_usd=float(budget),
        max_retries=2,
        initial_status="queued",
        initial_modal_call_id=placeholder,
    )
    print(f"[pilot] registry: inserted {run_id} (status=queued, claim={placeholder})")

    # Spawn deployed train_dt by name. The deployed function has a GPU
    # fallback list ["B200", "H100", "H200", "A100-80GB"] — Modal picks
    # whichever is available first.
    import modal
    print(f"[pilot] spawning train_dt via Function.from_name...")
    fn = modal.Function.from_name("ntm-frozen-gemma-ogbench", "train_dt")
    t_start = time.time()
    call = fn.spawn(run_id=run_id, config_path=CONFIG_PATH, resume=False)
    # Don't update_run after spawn — modal.Dict is eventually consistent
    # across processes, so a launcher write can clobber the worker's writes.
    # Ownership rule: launcher inserts only; worker owns all dynamic fields
    # (status, gpu_allocated, started_at, heartbeat, ckpt_iter, completed).
    print(f"[pilot] spawned: modal_call_id={call.object_id}")

    # Block on completion. Poll registry for live progress instead of a
    # silent wait — Modal Function.get(timeout=N) raises if not done yet.
    print("[pilot] waiting for worker (live progress every 30s)...")
    last_status = None
    last_iter = -1
    while True:
        try:
            call.get(timeout=30)
            break  # done
        except modal.exception.OutputExpiredError:
            print("[pilot] FAIL: Modal output expired (worker took too long)")
            return 3
        except TimeoutError:
            row = registry.get_run(run_id) or {}
            status = row.get("status")
            it = row.get("checkpoint_iter")
            hb = row.get("last_heartbeat")
            hb_age = (int(time.time()) - hb) if hb else None
            if status != last_status or it != last_iter:
                print(f"[pilot]   status={status} iter={it} heartbeat_age={hb_age}s")
                last_status = status
                last_iter = it
            continue
    elapsed = time.time() - t_start
    print(f"[pilot] worker exited after {elapsed:.1f}s")

    # Final registry state.
    final = registry.get_run(run_id)
    print(f"[pilot] final registry row:")
    print(json.dumps(final, indent=2, default=str))

    if final.get("status") != "completed":
        print(f"[pilot] FAIL: status={final.get('status')} error={final.get('error_msg')}")
        return 2
    print("[pilot] PASS — full pipeline completed")
    print(f"  cost_usd={final.get('cost_usd')}  checkpoint_iter={final.get('checkpoint_iter')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
