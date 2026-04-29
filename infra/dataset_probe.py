"""CPU-only Modal probe — load OGBench dataset, return distribution stats.
~$0.01 cost. Used post-Phase-1 to diagnose whether target_return=-100
was in-distribution or OOD.

Usage:
    modal run -m infra.dataset_probe
"""

from __future__ import annotations

import modal

app = modal.App("ntm-ogb-probe")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("ogbench>=1.2.1", "mujoco>=3.1.6", "dm_control>=1.0.20",
                 "gymnasium", "numpy")
    .env({"PYTHONUNBUFFERED": "1"})
)


@app.function(image=image, cpu=2.0, timeout=600)
def probe(dataset_name: str = "antmaze-medium-navigate-singletask-task1-v0") -> dict:
    import numpy as np
    import ogbench
    print(f"[probe] make_env_and_datasets({dataset_name!r})")
    env, train_ds, _val = ogbench.make_env_and_datasets(dataset_name, compact_dataset=True)

    keys = sorted(train_ds.keys())
    print(f"[probe] keys: {keys}")

    obs = np.asarray(train_ds["observations"], dtype=np.float32)
    acts = np.asarray(train_ds["actions"], dtype=np.float32)
    rewards = np.asarray(train_ds["rewards"], dtype=np.float32).reshape(-1)
    terminals = np.asarray(train_ds["terminals"]).reshape(-1)
    valids = np.asarray(train_ds["valids"]).reshape(-1) if "valids" in train_ds else None

    out: dict = {
        "dataset_name": dataset_name,
        "keys": keys,
        "obs_shape": list(obs.shape),
        "act_shape": list(acts.shape),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "reward_mean": float(rewards.mean()),
        "reward_unique_first10": sorted(set(rewards.tolist()))[:10],
        "terminals_sum": int(terminals.sum()),
    }
    if valids is not None:
        out["valids_sum"] = int(valids.sum())

    # Segment trajectories same way the loader does.
    bounds = []
    start = 0
    n = len(rewards)
    for t in range(n):
        is_term = bool(terminals[t])
        is_invalid_next = (
            valids is not None and t + 1 < n and not bool(valids[t + 1])
        )
        if is_term or is_invalid_next or t == n - 1:
            bounds.append((start, t + 1))
            start = t + 1
    out["n_trajectories"] = len(bounds)
    traj_lens = np.array([e - s for s, e in bounds])
    out["traj_lens_q01"] = int(np.quantile(traj_lens, 0.01))
    out["traj_lens_q50"] = int(np.quantile(traj_lens, 0.5))
    out["traj_lens_q99"] = int(np.quantile(traj_lens, 0.99))
    out["traj_lens_max"] = int(traj_lens.max())
    out["traj_lens_min"] = int(traj_lens.min())

    # RTG distribution
    rtg_all = []
    for s, e in bounds:
        r = rewards[s:e]
        rtg = np.zeros_like(r)
        rtg[-1] = r[-1]
        for t in range(len(r) - 2, -1, -1):
            rtg[t] = r[t] + rtg[t + 1]
        rtg_all.append(rtg)
    rtg_all = np.concatenate(rtg_all)
    qs = np.quantile(rtg_all, [0.001, 0.01, 0.5, 0.9, 0.95, 0.99, 0.999])
    out["rtg_quantiles"] = {
        "q.001": float(qs[0]),
        "q.01": float(qs[1]),
        "q.5": float(qs[2]),
        "q.9": float(qs[3]),
        "q.95": float(qs[4]),
        "q.99": float(qs[5]),
        "q.999": float(qs[6]),
    }
    out["rtg_min"] = float(rtg_all.min())
    out["rtg_max"] = float(rtg_all.max())

    # Goal vector
    env.reset(seed=0)
    target = env
    while True:
        if hasattr(target, "cur_goal_xy"):
            out["goal_xy"] = list(np.asarray(target.cur_goal_xy, dtype=float))
            break
        if hasattr(target, "unwrapped") and target.unwrapped is not target:
            target = target.unwrapped
        else:
            break

    # Action ranges
    out["action_low"] = list(env.action_space.low.tolist())
    out["action_high"] = list(env.action_space.high.tolist())

    # Per-dim action stats (training)
    out["action_min_per_dim"] = acts.min(axis=0).tolist()
    out["action_max_per_dim"] = acts.max(axis=0).tolist()
    out["action_mean_per_dim"] = acts.mean(axis=0).tolist()
    out["action_std_per_dim"] = acts.std(axis=0).tolist()

    print(f"[probe] result keys: {sorted(out.keys())}")
    return out


@app.local_entrypoint()
def main(dataset: str = "antmaze-medium-navigate-singletask-task1-v0"):
    import json
    out = probe.remote(dataset)
    print(json.dumps(out, indent=2))
