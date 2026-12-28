#!/usr/bin/env python3
"""AWS ``pg run`` script to record REAL Qwen3-30B-A3B (0%-MLP, L16..23) vs. Shuffled-weights
predictions on the exact Plate XV specimen episodes.

Usage (local CPU dry-run):
  .venv/bin/python studies/borrowed_geometry/run_plate15_preds_aws.py --out /tmp/p15_dry --dry

Usage (AWS g6e.2xlarge):
  ./infra/aws_pg/pg run --type g6e.2xlarge --no-weights --budget-min 30 \
      studies/borrowed_geometry/run_plate15_preds_aws.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch import Tensor

from studies.borrowed_geometry.lib import (
    exp13_depth_tropical,
    exp15b_coprocessor,
    physics_tasks,
    tasks,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    _rms_norm_paramfree,
    train_transfer,
)

QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"
SLICE_START = 16
SLICE_END = 23

# Exact Plate XV task specs matching studies/borrowed_geometry/visual/build_task_specimens.py
# Each tuple: (task_id, specimen_L, seeds, train_min_len, train_max_len, target_ch, ch_label, steps, finite_n)
TASK_SPECS: tuple[tuple[str, int, list[int], int, int, int, str, int, int | None], ...] = (
    ("c1a", 16, [42, 43, 44], 8, 16, 0, "y", 2400, None),
    ("c1c", 16, [42, 43, 44], 8, 16, 0, "y", 2400, None),
    ("l4b", 16, [42, 43, 44], 8, 16, 0, "y", 2400, None),
    ("t3_tropical", 16, [42, 43, 44], 8, 16, 0, "y", 2400, None),
    ("c2", 32, [42, 43, 44], 8, 32, 0, "s1", 2400, None),
    ("l4a", 32, [42, 43, 44], 8, 32, 0, "s1", 2400, None),
    ("p1", 24, [42, 43, 44], 8, 24, 0, "tau1", 1600, None),
    ("p2", 64, [42, 43, 44], 16, 32, 0, "du1/dt", 1000, None),
    ("p3", 48, [42, 43, 44], 16, 32, 0, "ddtheta1", 800, None),
    ("ks_pde", 48, [42, 43, 44], 16, 32, 0, "mode1", 800, None),
    ("t1_billiards", 32, [42, 43, 44], 32, 32, 1, "v_next", 1000, 2048),
    ("t2_stick_slip", 32, [44, 45, 46], 32, 32, 1, "v_next", 1000, 1024),
)


def _round_list(vals: list[float], nd: int = 4) -> list[float]:
    return [round(float(v), nd) for v in vals]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp, path)


def _make_dry_qwen3(out_dir: Path) -> Path:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    d = out_dir / "_dry_qwen3"
    if not (d / "config.json").is_file():
        d.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(1104)
        cfg = Qwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            max_position_embeddings=256,
        )
        Qwen3MoeForCausalLM(cfg).eval().save_pretrained(d, safe_serialization=True)
    return d


def _make_task(task_id: str, *, for_train: bool, dry: bool, pool_cache: dict[str, Any]) -> Any:
    if task_id == "c1a":
        return tasks.InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_id == "c1c":
        return tasks.InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    if task_id == "l4b":
        return tasks.InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_id == "t3_tropical":
        return exp13_depth_tropical.PiecewiseLinearRidgeTask(d=8, n_ridges=4)
    if task_id == "c2":
        return tasks.InContextLDSTask(d=6)
    if task_id == "l4a":
        return tasks.InContextSwitchingLDSTask(d=4)
    if task_id == "p1":
        return physics_tasks.PlanarArm2LinkTask()
    if task_id == "p2":
        if dry:
            return physics_tasks.HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in pool_cache:
                t0 = time.perf_counter()
                pool_cache["p2"] = physics_tasks.HaarLorenz63Task(pool_size=2048, pool_length=32)
                print(f"[Pool] p2 2048x32 built in {time.perf_counter()-t0:.1f}s", flush=True)
            return pool_cache["p2"]
        return physics_tasks.HaarLorenz63Task(pool_size=0)
    if task_id == "p3":
        if dry:
            return physics_tasks.DoublePendulumTask(aux_points=32, pool_size=0)
        if for_train:
            if "p3" not in pool_cache:
                t0 = time.perf_counter()
                pool_cache["p3"] = physics_tasks.DoublePendulumTask(pool_size=1024, pool_length=32)
                print(f"[Pool] p3 1024x32 built in {time.perf_counter()-t0:.1f}s", flush=True)
            return pool_cache["p3"]
        return physics_tasks.DoublePendulumTask(pool_size=0)
    if task_id == "ks_pde":
        if dry:
            return exp15b_coprocessor.KuramotoSivashinskyPDETask(N=64, n_modes=8, pool_size=0)
        if for_train:
            if "ks_pde" not in pool_cache:
                t0 = time.perf_counter()
                pool_cache["ks_pde"] = exp15b_coprocessor.KuramotoSivashinskyPDETask(
                    N=64, n_modes=8, pool_size=2048, pool_length=32
                )
                print(f"[Pool] ks_pde 2048x32 built in {time.perf_counter()-t0:.1f}s", flush=True)
            return pool_cache["ks_pde"]
        return exp15b_coprocessor.KuramotoSivashinskyPDETask(N=64, n_modes=8, pool_size=0)
    if task_id == "t1_billiards":
        return exp13_depth_tropical.ElasticBilliardsTask()
    if task_id == "t2_stick_slip":
        return exp13_depth_tropical.StickSlipFrictionTask()
    raise ValueError(f"Unknown task_id: {task_id!r}")


@torch.no_grad()
def _predict_raw(model: LinearTransferModel, batch: tasks.TaskBatch, device: torch.device) -> Tensor:
    model.eval()
    x = batch.inputs.to(device=device, dtype=torch.float32)
    h = model.input_enc(x).float()
    if model.proj_in is not None:
        h = h @ model.proj_in.float()
    if model.stats_matcher is not None:
        h = model.stats_matcher(h)
    h = model.backbone(h).float()
    if model.proj_out is not None:
        h = h @ model.proj_out.float()
    if model.pre_readout_rmsnorm:
        h = _rms_norm_paramfree(h)
    return model.decoder(h).float().cpu()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record real Qwen3-30B-A3B 0%-MLP predictions for Plate XV")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry", action="store_true", help="Fast CPU smoke test with tiny Qwen3Moe")
    args, _ = parser.parse_known_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "predictions.json"

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.dry) else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.dry:
        source: str | Path = _make_dry_qwen3(out_dir)
        s_start, s_end = 1, 2
    else:
        source = QWEN3_30B_REPO
        s_start, s_end = SLICE_START, SLICE_END

    t_global = time.perf_counter()
    print(
        f"[Plate15] Starting: model={QWEN3_30B_REPO} L{s_start}..{s_end} zero_mlp=True "
        f"device={device} dtype={compute_dtype} steps={args.steps} bs={args.batch_size} lr={args.lr} dry={args.dry}",
        flush=True,
    )

    # Pre-sample the exact specimen batches once on CPU so both conditions see identical tensors
    eval_batches: dict[str, list[tasks.TaskBatch]] = {}
    pool_cache: dict[str, Any] = {}
    for task_id, spec_L, seeds, *_ in TASK_SPECS:
        eval_task = _make_task(task_id, for_train=False, dry=args.dry, pool_cache=pool_cache)
        eval_batches[task_id] = [eval_task.sample(1, spec_L, seed=s) for s in seeds]

    results: dict[str, Any] = {
        "model": QWEN3_30B_REPO,
        "slice": f"L{s_start}..{s_end}",
        "zero_mlp": True,
        "steps": 3 if args.dry else int(args.steps),
        "batch_size": 4 if args.dry else int(args.batch_size),
        "lr": float(args.lr),
        "dry": bool(args.dry),
        "tasks": {},
    }

    # Initialize task shells with y_true
    for task_id, spec_L, seeds, _, _, ch, ch_label, _, _ in TASK_SPECS:
        ep_list = []
        for s, b in zip(seeds, eval_batches[task_id]):
            m = b.mask[0] > 0
            y_true = b.targets[0, m, ch].float().tolist()
            ep_list.append({
                "seed": int(s),
                "L": int(spec_L),
                "y_true": _round_list(y_true, 4),
            })
        results["tasks"][task_id] = {
            "channel": int(ch),
            "channel_label": ch_label,
            "episodes": ep_list,
        }

    # Run both conditions sequentially, loading the frozen slice ONCE per condition
    for cond_key, mode in (("attn", "pretrained"), ("rs", "row_shuffle")):
        t_load = time.perf_counter()
        backbone = FrozenHFSlice.from_pretrained_selective(
            source,
            start=s_start,
            end=s_end,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=int(args.seed) + 77,
            grad_checkpointing=False,
            device=device,
            zero_mlp=True,
        )
        n_params = sum(p.numel() for p in backbone.parameters())
        print(
            f"[Plate15] Loaded {cond_key} (mode={mode}) in {time.perf_counter()-t_load:.1f}s "
            f"({n_params/1e6:.1f}M frozen params)",
            flush=True,
        )

        for idx, (task_id, spec_L, seeds, tmin, tmax, ch, ch_label, task_steps, task_finite_n) in enumerate(TASK_SPECS):
            t_tk = time.perf_counter()
            train_task = _make_task(task_id, for_train=True, dry=args.dry, pool_cache=pool_cache)
            eval_task = _make_task(task_id, for_train=False, dry=args.dry, pool_cache=pool_cache)

            model = LinearTransferModel(
                backbone=backbone,
                input_dim=int(train_task.input_dim),
                output_dim=int(train_task.output_dim),
                stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                init_seed=int(args.seed) + idx * 17,
                loss_kind="mse",
                pre_readout_rmsnorm=True,
            ).to(device)

            steps = 3 if args.dry else int(task_steps)
            bs = 4 if args.dry else int(args.batch_size)
            finite_n = 8 if (args.dry and task_finite_n is not None) else task_finite_n
            eff_tmin = min(tmin, 8) if args.dry else int(tmin)
            eff_tmax = min(tmax, 8) if args.dry else int(tmax)
            if finite_n is not None:
                eff_tmin = eff_tmax

            cfg = TrainConfig(
                seed=int(args.seed) + idx * 17,
                total_steps=steps,
                batch_size=bs,
                lr=float(args.lr),
                warmup_steps=1 if args.dry else min(120, max(1, steps // 10)),
                train_min_len=eff_tmin,
                train_max_len=eff_tmax,
                eval_lengths=(min(spec_L, 8),) if args.dry else (int(spec_L),),
                eval_every=steps + 1,  # skip intermediate evals for speed; eval at end
                eval_samples_per_length=4 if args.dry else 64,
                eval_batch_size=4 if args.dry else 32,
                log_every=steps,
                rand_pos_max=0,
                finite_train_size=finite_n,
                loss_kind="mse",
            )

            train_transfer(
                model=model,
                task=train_task,
                cfg=cfg,
                device=device,
                eval_task=eval_task,
            )

            # Evaluate on the exact 3 specimen episodes
            ep_mses: list[float] = []
            for ep_i, b in enumerate(eval_batches[task_id]):
                preds = _predict_raw(model, b, device)
                m = b.mask[0] > 0
                y_true_t = b.targets[0, m, ch].float()
                y_pred_t = preds[0, m, ch].float()
                L_eff = int(y_true_t.numel())
                mse_2h = float(torch.mean((y_pred_t[L_eff // 2 :] - y_true_t[L_eff // 2 :]) ** 2).item())
                mse_all = float(torch.mean((y_pred_t - y_true_t) ** 2).item())
                ep_mses.append(mse_2h)

                ep_rec = results["tasks"][task_id]["episodes"][ep_i]
                ep_rec[f"y_pred_{cond_key}"] = _round_list(y_pred_t.tolist(), 4)
                ep_rec[f"mse_{cond_key}"] = round(mse_2h, 4)
                ep_rec[f"mse_all_{cond_key}"] = round(mse_all, 4)

            mean_mse = sum(ep_mses) / len(ep_mses)
            results["tasks"][task_id][f"mean_mse_{cond_key}"] = round(mean_mse, 4)
            print(
                f"[Plate15] {cond_key:4s} | {task_id:13s} | 2H-MSE={mean_mse:.4f} "
                f"({[round(x, 4) for x in ep_mses]}) | {time.perf_counter()-t_tk:.1f}s",
                flush=True,
            )
            del model
            _write_json_atomic(out_json, results)

        del backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t_global
    results["elapsed_sec"] = round(elapsed, 1)
    _write_json_atomic(out_json, results)
    print(f"[Plate15] DONE in {elapsed:.1f}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
