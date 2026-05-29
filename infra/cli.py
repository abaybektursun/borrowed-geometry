"""Operator CLI — submit, list, status, cancel, resume, tick, gpu-pool.

Usage (local, after `modal deploy infra/modal_app.py`):
    modal run -m infra.cli -- submit --config configs/E0_AM_navigate_singletask_s42.yaml --phase phase1
    modal run -m infra.cli -- list
    modal run -m infra.cli -- list --status running
    modal run -m infra.cli -- status <run_id>
    modal run -m infra.cli -- cancel <run_id>
    modal run -m infra.cli -- resume <run_id>
    modal run -m infra.cli -- tick
    modal run -m infra.cli -- gpu-pool
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import hardware, registry


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _gen_run_id(phase: str, config_path: str, *, seed: int, exp: str) -> str:
    """Run ID per the naming standard.

    See research/2026-04-27_naming_convention.md §1. Format:
        {phase}__{exp}__s{seed}__{YYYYMMDDTHHMMZ}
    """
    import datetime as _dt
    iso = _dt.datetime.utcnow().strftime("%Y%m%dT%H%MZ")
    return f"{phase}__{exp}__s{seed}__{iso}"


_RUN_ID_RE = __import__("re").compile(
    r"^(phase1|phase1b|phase2_es|iql_cube_double)"
    r"__[A-Za-z0-9_]+"
    r"__s\d+"
    r"__\d{8}T\d{4}Z$"
)


def _validate_run_id(run_id: str) -> None:
    """Refuse non-conformant run_ids per the naming standard."""
    if not _RUN_ID_RE.match(run_id):
        raise ValueError(
            f"run_id '{run_id}' does not match naming standard "
            f"'{{phase}}__{{exp}}__s{{seed}}__YYYYMMDDTHHMMZ' "
            f"(see research/2026-04-27_naming_convention.md §1)"
        )


def cmd_submit(args) -> int:
    config_path = args.config
    if not Path(config_path).exists():
        print(f"config not found: {config_path}", file=sys.stderr)
        return 2
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    target_iter = cfg.get("train", {}).get("total_iterations")
    if target_iter is None:
        print("config missing train.total_iterations", file=sys.stderr)
        return 2
    seed = cfg.get("seed")
    if seed is None:
        print("config missing seed", file=sys.stderr)
        return 2
    exp = cfg.get("ablation")
    if not exp:
        print("config missing ablation (used as exp slug in run_id)", file=sys.stderr)
        return 2

    run_id = args.run_id or _gen_run_id(args.phase, config_path, seed=seed, exp=exp)
    _validate_run_id(run_id)

    registry.insert_run(
        run_id=run_id,
        phase=args.phase,
        config_path=config_path,
        git_sha=_git_sha(),
        target_iter=int(target_iter),
        budget_usd=args.budget,
        max_retries=args.max_retries,
        parent_run_id=args.parent,
    )
    print(f"submitted: {run_id}")
    print(f"  phase={args.phase}  exp={exp}  seed={seed}  target_iter={target_iter}  budget=${args.budget:.2f}")
    return 0


def cmd_list(args) -> int:
    rows = registry.list_runs(status=args.status, phase=args.phase)
    if not rows:
        print("(no runs)")
        return 0
    for r in rows:
        attempted = r.get("gpu_attempted") or []
        progress = ""
        if r.get("target_iter"):
            progress = f"  iter {r.get('checkpoint_iter', 0)}/{r['target_iter']}"
        print(f"{r['id']:<60} {r['status']:<12} {r['phase']:<14} "
              f"gpu={r.get('gpu_allocated') or '-':<10} attempted={attempted}{progress}")
    return 0


def cmd_status(args) -> int:
    row = registry.get_run(args.run_id)
    if row is None:
        print(f"not found: {args.run_id}", file=sys.stderr)
        return 2
    print(json.dumps(row, indent=2, default=str))
    return 0


def cmd_cancel(args) -> int:
    row = registry.get_run(args.run_id)
    if row is None:
        print(f"not found: {args.run_id}", file=sys.stderr)
        return 2
    if row["status"] in ("completed", "failed", "cancelled"):
        print(f"already terminal: status={row['status']}")
        return 0
    registry.update_run(args.run_id, status="cancelled",
                        error_msg="cancelled by operator")
    print(f"cancelled: {args.run_id}")
    return 0


def cmd_resume(args) -> int:
    """Force-resume an interrupted/failed run by setting status=pending."""
    row = registry.get_run(args.run_id)
    if row is None:
        print(f"not found: {args.run_id}", file=sys.stderr)
        return 2
    registry.update_run(args.run_id, status="pending", error_msg=None,
                        gpu_attempted=[])
    print(f"resumed (set to pending): {args.run_id}  "
          f"checkpoint_iter={row.get('checkpoint_iter', 0)}")
    return 0


def cmd_tick(args) -> int:
    """Manual orchestrator pass. Mainly for debugging."""
    from .orchestrator import tick
    out = tick()
    print(json.dumps(out, indent=2))
    return 0


def cmd_gpu_pool(args) -> int:
    print(f"min_vram_gb = {hardware.MIN_VRAM_GB}")
    print(f"{'gpu':<14} {'vram_gb':<8} {'$/hr':<6}  eligible")
    for name, vram, rate in hardware.GPU_PRIORITY:
        eligible = "yes" if vram >= hardware.MIN_VRAM_GB else "no  (below floor)"
        print(f"{name:<14} {vram:<8} {rate:<6.2f}  {eligible}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ntm-modal")
    # --db is legacy; registry now lives in modal.Dict (B6 decision). Kept
    # for backwards-compat with operator muscle-memory; ignored.
    p.add_argument("--db", default=None, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("submit")
    sp.add_argument("--config", required=True)
    sp.add_argument("--phase", required=True,
                    choices=["phase1", "phase1b", "phase2_es", "iql_cube_double"])
    sp.add_argument("--run-id", default=None)
    sp.add_argument("--budget", type=float, default=50.0)
    sp.add_argument("--max-retries", type=int, default=5)
    sp.add_argument("--parent", default=None,
                    help="parent_run_id (e.g. ES parent for phase2_es children)")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("list")
    sp.add_argument("--status", default=None)
    sp.add_argument("--phase", default=None)
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("status")
    sp.add_argument("run_id")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("cancel")
    sp.add_argument("run_id")
    sp.set_defaults(func=cmd_cancel)

    sp = sub.add_parser("resume")
    sp.add_argument("run_id")
    sp.set_defaults(func=cmd_resume)

    sp = sub.add_parser("tick")
    sp.set_defaults(func=cmd_tick)

    sp = sub.add_parser("gpu-pool")
    sp.set_defaults(func=cmd_gpu_pool)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
