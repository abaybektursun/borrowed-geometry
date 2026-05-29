"""Resume + heartbeat helpers — used by Modal training workers.

See research/2026-04-27_modal_infra_plan.md §6.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from . import registry

HEARTBEAT_INTERVAL_S = 30


def patch_config_paths(
    cfg: dict,
    *,
    run_id: str,
    phase: str,
    parent_run_id: str | None,
    gemma_model_dir: str,
    out_dir_root: str,
) -> dict:
    """Replace local paths with Modal volume paths + inject provenance fields.

    out_dir is set to ``{out_dir_root}/{run_id}`` (NOT config basename) so
    re-submits and parallel multi-seed runs cannot collide on the same path.

    `_phase` and `_parent_run_id` (underscored) are injected so the
    training loop can stamp them into checkpoint dicts per the naming
    convention §3 — these are not user-supplied config fields but
    orchestrator-provided provenance.
    """
    cfg = dict(cfg)
    cfg["backbone"] = dict(cfg.get("backbone", {}))
    cfg["backbone"]["model_dir"] = gemma_model_dir
    cfg["out_dir"] = str(Path(out_dir_root) / run_id)
    cfg["_phase"] = phase
    cfg["_parent_run_id"] = parent_run_id
    return cfg


def start_heartbeat(run_id: str, interval_s: int = HEARTBEAT_INTERVAL_S) -> threading.Event:
    """Spawn a daemon thread that pings the registry every `interval_s`.
    Returns a stop event the caller can set on shutdown."""
    stop = threading.Event()

    def _loop():
        while not stop.is_set():
            registry.update_run(run_id, last_heartbeat=int(time.time()))
            stop.wait(interval_s)

    t = threading.Thread(target=_loop, daemon=True, name=f"heartbeat-{run_id}")
    t.start()
    return stop


def find_resume_checkpoint(run_id: str, runs_dir: str = "/vol/data/runs") -> Path | None:
    """Look up the last checkpoint for a run. Returns None if none found."""
    p = Path(runs_dir) / run_id / "checkpoints" / "last.pt"
    return p if p.exists() else None


def save_rng_state() -> dict[str, Any]:
    import random
    import numpy as np
    import torch
    return {
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": [torch.cuda.get_rng_state(d) for d in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else [],
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def load_rng_state(state: dict[str, Any]) -> None:
    import random
    import numpy as np
    import torch
    torch.random.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available():
        for d, s in enumerate(state.get("torch_cuda", [])):
            torch.cuda.set_rng_state(s, d)
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
