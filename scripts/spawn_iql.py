"""Fire-and-forget IQL launcher. Spawns Modal train_iql with run_id from
config; updates registry with REAL fc-XXX call_id (unlike launch_iql.py
which used a placeholder); exits immediately. No polling loop."""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFIG_PATH = sys.argv[1]
PHASE = sys.argv[2] if len(sys.argv) > 2 else "phase1"


def _git_sha() -> str:
    proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def main() -> int:
    import yaml
    from infra import registry
    import modal

    cfg = yaml.safe_load(Path(CONFIG_PATH).read_text())
    seed = cfg["seed"]
    exp = cfg["ablation"]
    target_iter = cfg["train"]["total_iterations"]
    budget = cfg.get("budget_usd", 100.0)

    iso = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%MZ")
    run_id = f"{PHASE}__{exp}__s{seed}__{iso}"

    placeholder = f"manual-iql-{uuid.uuid4().hex[:8]}"
    registry.insert_run(
        run_id=run_id, phase=PHASE, config_path=CONFIG_PATH,
        git_sha=_git_sha(), target_iter=int(target_iter),
        budget_usd=float(budget), max_retries=2,
        initial_status="queued", initial_modal_call_id=placeholder,
    )

    fn = modal.Function.from_name("ntm-frozen-gemma-ogbench", "train_iql")
    call = fn.spawn(run_id=run_id, config_path=CONFIG_PATH, resume=False)

    # CRUCIAL: update registry with REAL fc-XXX call_id so we can cancel later
    registry.update_run(run_id, modal_call_id=call.object_id)

    print(f"run_id={run_id}")
    print(f"call_id={call.object_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
