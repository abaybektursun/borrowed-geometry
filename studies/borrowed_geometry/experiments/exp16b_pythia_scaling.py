"""Experiment 16B CLI: True Parameter & Compute Scaling Law across Pythia-70M -> 12B
and Training Steps 0 -> 143k.

Three resume-safe, watchdog-protected phases:
  - ``trajectory``: evaluates frozen ``Attn-Only`` (``mid50`` + ``mid4``, plus
    matched ``RowShuffle(Attn-Only)`` null at ``step143000`` and optionally
    ``step0``) across requested ``--scales`` and ``--steps`` on 4 unseen
    continuous physics tasks (``c1a``, ``c2``, ``p2``, ``ks``), writing atomic
    per-checkpoint JSONs under ``{out_dir}/ckpts/{scale}_{step}.json``.
  - ``procrustes``: Cross-Scale *Plato's Key* Rigid Procrustes stitching on
    ``{c1a, p2}`` for ``--procrustes-scales`` at ``step143000`` and training-step
    trajectories for ``--procrustes-traj-scales`` against ``--procrustes-anchors``
    (``feynman_v2`` and/or ``qwen3_30b``).
  - ``fit``: fp64 Chinchilla power-law regression
    ``MSE(N, D) = A + B * N^(-alpha) + C_tok * D^(-beta)`` across all collected
    checkpoint JSONs under ``{out_dir}/ckpts/``, reporting ``N_non_emb``,
    ``N_total``, ``R^2``, and iso-compute ``C = 6 N D`` slope.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.lib.exp16b_pythia_scaling import (
    PROCRUSTES_TASKS,
    PYTHIA_DEFAULT_STEPS,
    PYTHIA_SCALES,
    PYTHIA_SCALE_ORDER,
    PYTHIA_TASKS,
    atomic_write_json,
    eval_pythia_checkpoint,
    fit_pythia_scaling_laws,
    maybe_s3_sync,
    run_pythia_procrustes_matrix,
)

ALL_PHASES: tuple[str, ...] = ("trajectory", "procrustes", "fit")

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


class _WatchdogExceeded(RuntimeError):
    pass


def _check_watchdog(t_start: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0:
        return
    elapsed_min = (time.time() - t_start) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"Watchdog limit {max_minutes:.1f} min reached before {label} "
            f"(elapsed={elapsed_min:.2f} min)"
        )


def _parse_csv_tokens(raw: Sequence[str] | None, allowed: Sequence[str] | None, default: Sequence[str]) -> list[str]:
    if not raw:
        return list(default)
    tokens: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip()
            if p:
                tokens.append(p)
    if not tokens:
        return list(default)
    if allowed is not None:
        unknown = [t for t in tokens if t not in allowed]
        if unknown:
            raise ValueError(f"Unknown values {unknown}; allowed: {list(allowed)}")
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_dtype(dtype_arg: str, device: torch.device, dry: bool) -> torch.dtype:
    if dtype_arg == "auto":
        if dry or device.type == "cpu":
            return torch.float32
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.bfloat16
    key = dtype_arg.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype {dtype_arg!r}; expected one of {list(DTYPE_MAP)}")
    return DTYPE_MAP[key]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 16B: Pythia-70M -> 12B Parameter & Compute Scaling Law"
    )
    p.add_argument(
        "--scales",
        nargs="+",
        default=None,
        help=f"Pythia scales to evaluate (default: {','.join(PYTHIA_SCALE_ORDER)})",
    )
    p.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help=f"Training steps to evaluate (default: {','.join(PYTHIA_DEFAULT_STEPS)})",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp16b",
        help="Output directory for atomic checkpoints, procrustes JSONs, and scaling fits",
    )
    p.add_argument(
        "--phases",
        nargs="+",
        default=None,
        help=f"Phases to run (subset of {','.join(ALL_PHASES)}; default: all)",
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help=f"Physics tasks for trajectory eval (default: {','.join(PYTHIA_TASKS)})",
    )
    p.add_argument(
        "--procrustes-scales",
        nargs="+",
        default=None,
        help="Scales to include at step143000 in Procrustes phase (default: same as --scales)",
    )
    p.add_argument(
        "--procrustes-traj-scales",
        nargs="+",
        default=None,
        help="Scales to run step-trajectory Procrustes on (default: 410m,2.8b filtered to --scales if dry)",
    )
    p.add_argument(
        "--procrustes-traj-steps",
        nargs="+",
        default=None,
        help="Steps for step-trajectory Procrustes (default: same as --steps)",
    )
    p.add_argument(
        "--procrustes-anchors",
        nargs="+",
        default=None,
        help="Procrustes anchors: feynman_v2, qwen3_30b (default: both)",
    )
    p.add_argument(
        "--s3-sync-prefix",
        type=str,
        default=None,
        help="Optional s3://bucket/prefix for per-checkpoint aws s3 cp sync",
    )
    p.add_argument("--resume", action="store_true", help="Skip already-completed checkpoints & pairs")
    p.add_argument("--dry", action="store_true", help="Fast synthetic GPTNeoX end-to-end smoke run")
    p.add_argument("--no-evict", action="store_true", help="Keep HF Hub cache after each checkpoint")
    p.add_argument("--max-minutes", type=float, default=360.0, help="Wall-clock watchdog limit in minutes")
    p.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    p.add_argument("--dtype", type=str, default="auto", help="Compute dtype (auto, bfloat16, float32, float16)")
    p.add_argument("--train-steps", type=int, default=1200, help="Adapter training steps per task")
    p.add_argument("--batch-size", type=int, default=64, help="Adapter training batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Adapter learning rate")
    p.add_argument("--n-perm", type=int, default=10, help="Permutation null draws for Procrustes")
    p.add_argument(
        "--row-shuffle-step0",
        action="store_true",
        help="Also run RowShuffle(Attn-Only) null at step0 in addition to step143000",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scales = _parse_csv_tokens(args.scales, PYTHIA_SCALE_ORDER, PYTHIA_SCALE_ORDER)
    steps = _parse_csv_tokens(args.steps, None, PYTHIA_DEFAULT_STEPS)
    phases = _parse_csv_tokens(args.phases, ALL_PHASES, ALL_PHASES)
    tasks = _parse_csv_tokens(args.tasks, PYTHIA_TASKS, PYTHIA_TASKS)
    proc_scales = _parse_csv_tokens(args.procrustes_scales, PYTHIA_SCALE_ORDER, scales)
    default_traj_scales = [s for s in ("410m", "2.8b") if s in scales] or scales[:1]
    proc_traj_scales = _parse_csv_tokens(
        args.procrustes_traj_scales, PYTHIA_SCALE_ORDER, default_traj_scales
    )
    proc_traj_steps = _parse_csv_tokens(args.procrustes_traj_steps, None, steps)
    proc_anchors = _parse_csv_tokens(
        args.procrustes_anchors, ("feynman_v2", "qwen3_30b"), ("feynman_v2", "qwen3_30b")
    )

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    print(
        f"[Exp16B] phases={phases} scales={scales} steps={steps} "
        f"device={device} dtype={compute_dtype} dry={args.dry} resume={args.resume}",
        flush=True,
    )

    summary: dict[str, Any] = {
        "phases": phases,
        "scales": scales,
        "steps": steps,
        "tasks": tasks,
        "procrustes_scales": proc_scales,
        "procrustes_traj_scales": proc_traj_scales,
        "procrustes_anchors": proc_anchors,
        "dry": bool(args.dry),
        "watchdog_triggered": False,
        "completed_ckpts": [],
    }

    try:
        # Phase 1: Trajectory Evaluation
        if "trajectory" in phases:
            for sc in scales:
                for st in steps:
                    _check_watchdog(t_start, args.max_minutes, f"trajectory:{sc}@{st}")
                    eval_pythia_checkpoint(
                        sc,
                        st,
                        out_dir=out_dir,
                        device=device,
                        compute_dtype=compute_dtype,
                        tasks=tasks,
                        train_steps=args.train_steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        row_shuffle_at_step0=bool(args.row_shuffle_step0),
                        save_procrustes_adapters=True,
                        resume=bool(args.resume),
                        dry=bool(args.dry),
                        no_evict=bool(args.no_evict),
                        s3_sync_prefix=args.s3_sync_prefix,
                    )
                    summary["completed_ckpts"].append(f"{sc}_{st}")

        # Phase 2: Cross-Scale Plato's Key Rigid Procrustes
        if "procrustes" in phases:
            _check_watchdog(t_start, args.max_minutes, "procrustes")
            proc_res = run_pythia_procrustes_matrix(
                out_dir=out_dir,
                scales=proc_scales,
                trajectory_scales=proc_traj_scales,
                trajectory_steps=proc_traj_steps,
                anchors=proc_anchors,
                tasks=PROCRUSTES_TASKS,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                n_perm=args.n_perm,
                resume=bool(args.resume),
                dry=bool(args.dry),
                no_evict=bool(args.no_evict),
                s3_sync_prefix=args.s3_sync_prefix,
                check_watchdog=lambda label: _check_watchdog(t_start, args.max_minutes, label),
            )
            summary["procrustes_pairs_count"] = len(proc_res.get("pairs", {}))

        # Phase 3: Fp64 Chinchilla Power-Law Fit
        if "fit" in phases:
            _check_watchdog(t_start, args.max_minutes, "fit")
            fit_path = out_dir / "scaling_fits.json"
            fit_res = fit_pythia_scaling_laws(
                out_dir,
                out_path=fit_path,
                variants=("mid50", "mid4"),
                tasks=tasks,
                metric_key="mse_ood",
                s3_sync_prefix=args.s3_sync_prefix,
            )
            summary["fit_checkpoints_loaded"] = int(fit_res.get("n_checkpoints_loaded", 0))
            summary["fit_path"] = str(fit_path)

    except _WatchdogExceeded as exc:
        print(f"[Exp16B] {exc}", flush=True)
        summary["watchdog_triggered"] = True
        summary["watchdog_message"] = str(exc)

    summary["elapsed_sec"] = float(time.time() - t_start)
    summary_path = out_dir / "exp16b_summary.json"
    atomic_write_json(summary_path, summary)
    maybe_s3_sync(summary_path, args.s3_sync_prefix, "exp16b_summary.json")
    print(f"[Exp16B] done in {summary['elapsed_sec']:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
