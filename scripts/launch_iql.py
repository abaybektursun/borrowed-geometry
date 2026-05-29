"""Launcher for IQL Modal worker. Mirrors launch_tiny_pilot.py but spawns
the deployed `train_iql` function instead of `train_dt`.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "configs/phase1__E0_cube_double_iql_1L24__s42.yaml"
PHASE = sys.argv[2] if len(sys.argv) > 2 else "phase1"


def _git_sha() -> str:
    proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def main() -> int:
    import yaml
    cfg = yaml.safe_load(Path(CONFIG_PATH).read_text())
    seed = cfg["seed"]
    exp = cfg["ablation"]
    target_iter = cfg["train"]["total_iterations"]
    budget = cfg.get("budget_usd", 100.0)

    iso = dt.datetime.utcnow().strftime("%Y%m%dT%H%MZ")
    run_id = f"{PHASE}__{exp}__s{seed}__{iso}"
    print(f"[iql] run_id = {run_id}")
    print(f"[iql] config = {CONFIG_PATH}")
    print(f"[iql] target_iter = {target_iter}")

    from infra import registry
    placeholder = f"manual-iql-{uuid.uuid4().hex[:8]}"
    registry.insert_run(
        run_id=run_id, phase=PHASE, config_path=CONFIG_PATH,
        git_sha=_git_sha(), target_iter=int(target_iter),
        budget_usd=float(budget), max_retries=2,
        initial_status="queued", initial_modal_call_id=placeholder,
    )

    import modal
    print("[iql] spawning train_iql via Function.from_name...")
    fn = modal.Function.from_name("ntm-frozen-gemma-ogbench", "train_iql")
    t_start = time.time()
    call = fn.spawn(run_id=run_id, config_path=CONFIG_PATH, resume=False)
    print(f"[iql] spawned: modal_call_id={call.object_id}")

    print("[iql] waiting (live progress every 30s)...")
    last_status = None
    last_iter = -1
    while True:
        try:
            call.get(timeout=30)
            break
        except modal.exception.OutputExpiredError:
            print("[iql] FAIL: output expired")
            return 3
        except TimeoutError:
            row = registry.get_run(run_id) or {}
            status = row.get("status")
            it = row.get("checkpoint_iter")
            hb = row.get("last_heartbeat")
            hb_age = (int(time.time()) - hb) if hb else None
            if status != last_status or it != last_iter:
                print(f"[iql]   status={status} iter={it} heartbeat_age={hb_age}s")
                last_status = status
                last_iter = it
            continue

    elapsed = time.time() - t_start
    print(f"[iql] worker exited after {elapsed:.1f}s")

    final = registry.get_run(run_id)
    print("[iql] final registry row:")
    print(json.dumps(final, indent=2, default=str))

    if final.get("status") != "completed":
        print(f"[iql] FAIL: status={final.get('status')} error={final.get('error_msg')}")
        return 2
    print(f"[iql] PASS — checkpoint_iter={final.get('checkpoint_iter')} cost=${final.get('cost_usd')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
