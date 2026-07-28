"""LACUNA Arm 3 — fine-tune ONE unit at ONE budget with ONE seed on LIBERO-Spatial, then eval.

The unit of work is deliberately (unit × budget × seed) so the grid fans out with `pg map` and a
single crash costs one cell, not the arm. Training and evaluation both go through lerobot's OWN
harness (`lerobot-train` / `lerobot-eval`) — the N5a lesson: a hand-rolled obs→action mapping cost
five rollout attempts and ended in a version-drift wall, while the official harness builds the
LIBERO env, the obs/action mapping and the normalisation itself.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.lacuna_a3_run --type g6e.8xlarge --no-weights \
      --args "--unit U3 --steps 4000 --seed 0" --s3-prefix results/lacuna_a3_U3_b1_s0 --budget-min 600
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

S3 = "s3://pg-lineage-769063704696"
DATASET_REPO = "HuggingFaceVLA/libero"
SUITE = "libero_spatial"
HF_UNITS = {"U1": "lerobot/pi0_base", "U2": "lerobot/pi05_base"}


def _sh(cmd, **kw):
    print(f"[A3] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=True, **kw)


def unit_path(unit, work):
    """U1/U2 come from the Hub; U3/U4 from the S3 copy F0 wrote (built once, reused by every cell)."""
    if unit in HF_UNITS:
        return HF_UNITS[unit]
    d = pathlib.Path(work) / unit
    d.mkdir(parents=True, exist_ok=True)
    _sh(["aws", "s3", "sync", f"{S3}/weights/lacuna_units/{unit}/", str(d), "--region", "us-east-1"])
    assert (d / "config.json").exists(), f"{unit}: no config.json synced from S3 — run F0 first"
    return str(d)


def main():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--unit", required=True, choices=("U1", "U2", "U3", "U4"))
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--task-ids", default="[0,1,2,3,4,5,6,7,8,9]")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = all LIBERO-Spatial episodes")
    ap.add_argument("--work", default="/work/a3")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from infra.aws_pg.jobs.n5a_pi0_libero_eval import _install
    _install()
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import torch
    from infra.pg import ctrliface_lerobot as CL

    t0 = time.time()
    rep = {"object": "lacuna_a3_run_v1", "unit": a.unit, "steps": a.steps, "seed": a.seed,
           "batch_size": a.batch_size, "suite": SUITE, "dataset": DATASET_REPO,
           "gpu": torch.cuda.get_device_name(0)}

    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    src = unit_path(a.unit, a.work)
    rep["unit_path"] = src
    # LIBERO-Spatial episode restriction — the training population the estimand names (§2.3)
    meta = CL.dataset_meta(DATASET_REPO)
    eps = CL._episodes_for_suites(meta, ("spatial",))
    assert eps, "no LIBERO-Spatial episodes matched (task naming drift)"
    if a.max_episodes:
        eps = eps[: a.max_episodes]
    rep["n_train_episodes"] = len(eps)
    _w()

    train_dir = pathlib.Path(a.work) / f"train_{a.unit}_{a.steps}_{a.seed}"
    binp = pathlib.Path(sys.executable).parent
    train_cmd = [str(binp / "lerobot-train")] if (binp / "lerobot-train").exists() else \
        [sys.executable, "-m", "lerobot.scripts.train"]
    _sh(train_cmd + [
        f"--dataset.repo_id={DATASET_REPO}",
        f"--dataset.episodes={json.dumps(eps)}",
        f"--policy.path={src}",
        "--policy.device=cuda",
        f"--output_dir={train_dir}",
        f"--steps={a.steps}",
        f"--batch_size={a.batch_size}",
        f"--seed={a.seed}",
        f"--save_freq={a.steps}",
        "--eval_freq=0",
        "--log_freq=100",
        "--wandb.enable=false",
    ], env={**os.environ})
    ckpt = train_dir / "checkpoints" / "last" / "pretrained_model"
    assert ckpt.exists(), f"no checkpoint at {ckpt} (contents: {sorted(train_dir.rglob('*'))[:20]})"
    rep["checkpoint"] = str(ckpt)
    rep["train_elapsed_s"] = round(time.time() - t0, 1)
    _w()

    eval_dir = out / "eval"
    eval_cmd = [str(binp / "lerobot-eval")] if (binp / "lerobot-eval").exists() else \
        [sys.executable, "-m", "lerobot.scripts.eval"]
    _sh(eval_cmd + [f"--output_dir={eval_dir}", "--env.type=libero", f"--env.task={SUITE}",
                    f"--env.task_ids={a.task_ids}", "--eval.batch_size=1",
                    f"--eval.n_episodes={a.eval_episodes}", f"--policy.path={ckpt}",
                    f"--policy.n_action_steps={a.n_action_steps}", "--env.max_parallel_tasks=1"],
        env={**os.environ})

    found = sorted(str(p) for p in eval_dir.rglob("*.json"))
    agg, per_task = {}, {}
    for f in found:
        j = json.loads(pathlib.Path(f).read_text())
        if not isinstance(j, dict):
            continue
        agg[pathlib.Path(f).name] = j.get("aggregated", j)
        for k in ("per_task", "per_episode", "episodes"):
            if k in j:
                per_task[pathlib.Path(f).name + "/" + k] = j[k]
    rep["eval_jsons"] = found
    rep["aggregated"] = agg
    rep["per_task"] = per_task
    rep["elapsed_s"] = round(time.time() - t0, 1)
    _w()
    print("LACUNA_A3_RUN_OK", json.dumps({"unit": a.unit, "steps": a.steps, "seed": a.seed,
                                          "aggregated": agg}, default=str)[:1500], flush=True)


if __name__ == "__main__":
    main()
