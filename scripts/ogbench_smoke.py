"""Laptop smoke test — validate every OGBench assumption before Modal spend.

Run:
    pip install ogbench mujoco gymnasium dm_control
    python scripts/ogbench_smoke.py

Writes findings to research/2026-04-27_ogbench_smoke_findings.md.

What this verifies (each is a BLOCKER assumption in the spike plan):

  1. Dataset key names: observations, actions, rewards, terminals, valids
  2. Observation shape & dtype
  3. Action shape & dtype + bounds
  4. Reward sign convention (-1/0 for singletask vs 0/+1 for multi-goal)
  5. Goal attribute name on env (task_goal | cur_goal | goal)
  6. Goal shape (full state-dim or just xy)
  7. RTG distribution (training prior — informs target_return choice)
  8. Episode length / max_episode_steps
  9. info dict keys at each step (success detection)
 10. Observation space, action space declarations from env

If ANY of these does not match the spike plan's assumption, document
the discrepancy in the findings doc and fix the loader / config / plan
before launching Modal jobs.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np

DATASET = "antmaze-medium-navigate-singletask-task1-v0"
FINDINGS_PATH = Path(__file__).resolve().parent.parent / "research" / "2026-04-27_ogbench_smoke_findings.md"


def _section(title: str) -> str:
    return f"\n## {title}\n\n"


def _kv(key: str, val) -> str:
    return f"- **{key}**: `{val}`\n"


def main() -> int:
    out: list[str] = []
    out.append(f"# OGBench laptop smoke test findings\n\n")
    out.append(f"**Generated**: {dt.datetime.utcnow().isoformat()}Z\n")
    out.append(f"**Script**: `scripts/ogbench_smoke.py`\n")
    out.append(f"**Dataset**: `{DATASET}`\n")
    out.append(f"**Python**: `{sys.version.split()[0]}`\n")
    out.append(f"**CWD**: `{os.getcwd()}`\n")

    # ---- import ----
    out.append(_section("1. Import + version"))
    try:
        import ogbench  # noqa: PLC0415
        out.append(_kv("ogbench version", getattr(ogbench, "__version__", "unknown")))
    except Exception as e:
        out.append(f"**FAIL**: ogbench import — `{type(e).__name__}: {e}`\n")
        out.append("\nFix: `pip install ogbench`\n")
        FINDINGS_PATH.write_text("".join(out))
        print(f"wrote partial findings to {FINDINGS_PATH}")
        return 1

    # ---- load env + datasets ----
    out.append(_section("2. make_env_and_datasets"))
    env, train_ds, val_ds = ogbench.make_env_and_datasets(DATASET, compact_dataset=True)
    out.append(_kv("env type", type(env).__name__))
    out.append(_kv("env unwrapped type", type(getattr(env, "unwrapped", env)).__name__))

    out.append(_section("3. Spaces"))
    out.append(_kv("observation_space", env.observation_space))
    out.append(_kv("action_space", env.action_space))
    out.append(_kv("action low", env.action_space.low.tolist() if hasattr(env.action_space, "low") else "n/a"))
    out.append(_kv("action high", env.action_space.high.tolist() if hasattr(env.action_space, "high") else "n/a"))

    # ---- dataset structure ----
    out.append(_section("4. Train dataset structure"))
    out.append(_kv("type", type(train_ds).__name__))
    out.append(_kv("keys", sorted(train_ds.keys())))
    for k in sorted(train_ds.keys()):
        arr = np.asarray(train_ds[k])
        out.append(f"  - `{k}`: shape={arr.shape}  dtype={arr.dtype}  "
                   f"min={float(arr.min()) if arr.size else 'n/a'}  "
                   f"max={float(arr.max()) if arr.size else 'n/a'}\n")

    out.append(_section("5. Val dataset structure"))
    if val_ds is None:
        out.append("(no val dataset)\n")
    else:
        out.append(_kv("keys", sorted(val_ds.keys())))

    # ---- reward sign ----
    out.append(_section("6. Reward sign convention (BLOCKER B1)"))
    rewards = np.asarray(train_ds["rewards"]).reshape(-1)
    out.append(_kv("min", float(rewards.min())))
    out.append(_kv("max", float(rewards.max())))
    out.append(_kv("mean", float(rewards.mean())))
    out.append(_kv("unique values (first 10)", sorted(set(rewards.tolist()))[:10]))
    if rewards.min() < 0 and rewards.max() <= 0:
        out.append("\n→ **CONFIRMED -1/0 (singletask convention).**  Plan §5 default `target_return=-100` is correct.\n")
    elif rewards.min() >= 0 and rewards.max() > 0:
        out.append("\n→ **0/+1 detected (multi-goal convention).** Plan §5 must change `target_return` to a positive in-distribution value (~+1 for instant-success prompt).\n")
    else:
        out.append("\n→ **MIXED — unexpected reward range.**  Investigate before launch.\n")

    # ---- terminals + segmentation ----
    out.append(_section("7. Trajectory segmentation"))
    terminals = np.asarray(train_ds["terminals"]).reshape(-1)
    valids = np.asarray(train_ds["valids"]).reshape(-1) if "valids" in train_ds else None
    out.append(_kv("terminals sum", int(terminals.sum())))
    out.append(_kv("terminals coverage", f"{terminals.sum()}/{len(terminals)}"))
    if valids is not None:
        out.append(_kv("valids sum", int(valids.sum())))
        out.append(_kv("valids coverage", f"{int(valids.sum())}/{len(valids)}"))

    # ---- compute training RTG quantiles ----
    out.append(_section("8. Training RTG distribution (informs target_return)"))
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
    out.append(_kv("# trajectories", len(bounds)))
    traj_lens = np.array([e - s for s, e in bounds])
    out.append(_kv("traj len q01/q50/q99", f"{int(np.quantile(traj_lens, 0.01))}/{int(np.quantile(traj_lens, 0.5))}/{int(np.quantile(traj_lens, 0.99))}"))

    rtg_all = []
    for s, e in bounds:
        r = rewards[s:e]
        rtg = np.zeros_like(r)
        rtg[-1] = r[-1]
        for t in range(len(r) - 2, -1, -1):
            rtg[t] = r[t] + rtg[t + 1]
        rtg_all.append(rtg)
    rtg_all = np.concatenate(rtg_all)
    qs = np.quantile(rtg_all, [0.001, 0.01, 0.5, 0.99, 0.999])
    out.append(_kv("RTG q.001/.01/.50/.99/.999", " / ".join(f"{q:.2f}" for q in qs)))
    out.append(_kv("RTG min", float(rtg_all.min())))
    out.append(_kv("RTG max", float(rtg_all.max())))

    # Recommend a target_return inside this distribution.
    if rtg_all.min() < 0 and rtg_all.max() <= 0:
        suggested = float(np.quantile(rtg_all, 0.99))  # high-fitness end of negative-RTG distribution
        out.append(f"\n→ **Suggested `target_return`** (q99 of training RTG): `{suggested:.1f}`\n")
        out.append(f"→ Current config sets `-100`. If `q99 ≈ -50..-150`, the config is roughly aligned. Adjust if very different.\n")
    elif rtg_all.max() > 0:
        out.append(f"\n→ Reward sign positive → `target_return` should be ~`{float(rtg_all.max()):.2f}` (max possible).\n")

    # ---- goal field on env ----
    out.append(_section("9. Goal attribute on env (BLOCKER for goal-aug)"))
    env.reset(seed=0)
    found = False
    for attr in ("task_goal", "cur_goal", "goal", "_goal", "task_id", "cur_task_id"):
        target = env
        while True:
            if hasattr(target, attr):
                val = getattr(target, attr)
                arr = np.asarray(val) if not callable(val) else None
                shape = arr.shape if arr is not None else "callable"
                out.append(_kv(f"env.{attr}", f"shape={shape}  type={type(val).__name__}"))
                if arr is not None and not callable(val):
                    found = True
                break
            if hasattr(target, "unwrapped") and target.unwrapped is not target:
                target = target.unwrapped
            else:
                break
    out.append(_kv("goal-source resolved", found))
    if not found:
        out.append("\n→ **BLOCKER**: no usable goal attribute found. Loader must be patched.\n")

    # ---- one episode rollout to inspect info dict + episode length ----
    out.append(_section("10. One random-policy episode (info keys, episode length)"))
    obs, info = env.reset(seed=0)
    out.append(_kv("reset info keys", sorted(info.keys()) if info else "(empty)"))
    out.append(_kv("reset obs shape", np.asarray(obs).shape))
    success_in_info = False
    info_keys_seen: set = set()
    ep_len = 0
    for t in range(2000):
        a = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(a)
        info_keys_seen.update(info.keys() if info else [])
        if isinstance(info, dict) and info.get("success"):
            success_in_info = True
        ep_len = t + 1
        if terminated or truncated:
            break
    out.append(_kv("episode length under random policy", ep_len))
    out.append(_kv("info keys observed across step()", sorted(info_keys_seen)))
    out.append(_kv("success seen under random?", success_in_info))
    out.append(_kv("final terminated", bool(terminated)))
    out.append(_kv("final truncated", bool(truncated)))
    out.append(_kv("final reward", float(reward)))

    # ---- summary cross-check vs plan ----
    out.append(_section("11. Cross-check vs plan assumptions"))
    state_dim = np.asarray(train_ds["observations"]).shape[1]
    action_dim = np.asarray(train_ds["actions"]).shape[1]
    out.append(_kv("state_dim (raw)", state_dim))
    out.append(_kv("action_dim", action_dim))
    plan_exp_state = 27   # plan estimate for Ant 8-DoF
    plan_exp_action = 8
    out.append(_kv("plan-expected state_dim", plan_exp_state))
    out.append(_kv("plan-expected action_dim", plan_exp_action))
    if state_dim != plan_exp_state:
        out.append(f"\n→ **MISMATCH**: state_dim {state_dim} ≠ plan {plan_exp_state}. Update plan §2.\n")
    if action_dim != plan_exp_action:
        out.append(f"\n→ **MISMATCH**: action_dim {action_dim} ≠ plan {plan_exp_action}. Update config.\n")

    out.append("\n---\n\n")
    out.append("**Verdict** (operator fills in after reviewing above):\n\n")
    out.append("- [ ] All assumptions hold → safe to proceed to pilot ($10–$20)\n")
    out.append("- [ ] One or more BLOCKER assumptions broken → fix loader/plan/config first\n")

    FINDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINDINGS_PATH.write_text("".join(out))
    print(f"wrote {FINDINGS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
