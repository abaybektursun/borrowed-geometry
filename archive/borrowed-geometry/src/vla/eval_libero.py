"""LIBERO sim-rollout eval for Gemma-4-substrate VLA policies.

Adapts openpi/examples/libero/main.py:
  - OffScreenRenderEnv per task, 256x256 render
  - replan_steps=5, num_steps_wait=10 settle
  - per-suite max_steps (spatial=220, object=280, goal=300, libero_10=520)
  - 180-degree image rotation
  - obs keys: agentview_image, robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos

Policies live in src/vla/policies/* and implement VLAPolicy.predict_chunk(...).
Pick the strategy via the Modal entrypoint; eval logic is policy-agnostic.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

# Backwards-compat alias for callers that import FrozenGemmaPolicy from here.
from src.vla.policies import FrozenSlicePolicy as FrozenGemmaPolicy  # noqa: F401
from src.vla.policies.base import VLAPolicy


# ------------------------- Eval loop ---------------------------------

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object":  280,
    "libero_goal":    300,
    "libero_10":      520,
    "libero_90":      400,
}


def _quat2axisangle(q: np.ndarray) -> np.ndarray:
    """quaternion (x,y,z,w) → axis-angle 3-vector. openpi convention."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    angle = 2.0 * np.arccos(np.clip(qw, -1.0, 1.0))
    sin_half = (max(1.0 - qw * qw, 1e-9)) ** 0.5
    if sin_half < 1e-6:
        return np.zeros(3, dtype=np.float32)
    axis = np.array([qx, qy, qz], dtype=np.float32) / sin_half
    return (axis * angle).astype(np.float32)


def _extract_state(obs: dict) -> np.ndarray:
    """LIBERO obs → 8-dim state (3 eef-pos + 3 axis-angle + 2 gripper)."""
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
    axis_angle = _quat2axisangle(eef_quat)
    return np.concatenate([eef_pos, axis_angle, gripper])


def run_libero_eval(
    policy: FrozenGemmaPolicy,
    task_suite_name: str = "libero_spatial",
    num_episodes_per_task: int = 50,
    replan_steps: int = 5,
    num_settle_steps: int = 10,
    render_h: int = 256,
    render_w: int = 256,
    seed: int = 7,
    out_dir: str | None = None,
) -> dict:
    """Run LIBERO rollouts, return per-task + aggregated success rates."""
    # torch 2.6 made weights_only=True default; LIBERO's init-states pickle
    # contains numpy._reconstruct → UnpicklingError. Patch back to old default.
    import torch
    import functools
    _orig_load = torch.load
    torch.load = functools.partial(_orig_load, weights_only=False)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    n_tasks = task_suite.n_tasks
    max_steps = MAX_STEPS[task_suite_name]
    print(f"[eval] suite={task_suite_name} tasks={n_tasks} "
          f"episodes_per_task={num_episodes_per_task} max_steps={max_steps} "
          f"replan_steps={replan_steps}")

    settle_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    bddl_root = Path(get_libero_path("bddl_files"))

    per_task = {}
    total_success = 0
    total_trials = 0
    trial_traces = []
    t_start = time.time()

    for task_id in range(n_tasks):
        task = task_suite.get_task(task_id)
        bddl_file = str(bddl_root / task.problem_folder / task.bddl_file)
        init_states = task_suite.get_task_init_states(task_id)
        n_eps = min(num_episodes_per_task, len(init_states))

        task_success = 0
        env_args = dict(
            bddl_file_name=bddl_file,
            camera_heights=render_h,
            camera_widths=render_w,
        )
        env = OffScreenRenderEnv(**env_args)
        env.seed(seed)

        for ep in range(n_eps):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(num_settle_steps):
                obs, _, _, _ = env.step(settle_action)

            action_plan: deque = deque()
            done = False
            success = False
            # Per-rollout diagnostics for research artifacts
            executed_actions: list[np.ndarray] = []
            reward_trace: list[float] = []
            success_step: int | None = None
            for step in range(max_steps):
                if not action_plan:
                    img = obs["agentview_image"][::-1, ::-1].copy()
                    pc_kw = {}
                    if getattr(policy, "needs_wrist_image", False):
                        pc_kw["wrist_uint8"] = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    chunk = policy.predict_chunk(
                        img,
                        state=_extract_state(obs),
                        instruction=task.language,
                        **pc_kw,
                    )
                    if len(chunk) < replan_steps:
                        raise RuntimeError(
                            f"policy returned chunk len {len(chunk)} "
                            f"< replan_steps {replan_steps}")
                    for a in chunk[:replan_steps]:
                        action_plan.append(a)
                action = action_plan.popleft()
                obs, reward, done, info = env.step(action)
                executed_actions.append(np.asarray(action, dtype=np.float32))
                reward_trace.append(float(reward))
                if reward > 0.0 and success_step is None:
                    success = True
                    success_step = step
                    break
                if done:
                    break
            task_success += int(success)
            acts = np.stack(executed_actions, axis=0) if executed_actions else np.zeros((0, 7))
            trial_traces.append({
                "task_id": task_id,
                "episode": ep,
                "success": int(success),
                "steps": step + 1,
                "success_step": success_step,
                "action_stats": {
                    "min": acts.min(axis=0).tolist() if len(acts) else [],
                    "max": acts.max(axis=0).tolist() if len(acts) else [],
                    "mean": acts.mean(axis=0).tolist() if len(acts) else [],
                    "std": acts.std(axis=0).tolist() if len(acts) else [],
                    "n_steps": int(len(acts)),
                },
                "reward_trace": reward_trace,
            })
        env.close()
        per_task[task.language] = {
            "task_id": task_id,
            "n_episodes": n_eps,
            "successes": task_success,
            "success_rate": task_success / n_eps,
        }
        total_success += task_success
        total_trials += n_eps
        elapsed = time.time() - t_start
        print(f"[eval] task {task_id+1}/{n_tasks} '{task.language[:50]}' "
              f"{task_success}/{n_eps} = {task_success/n_eps:.2%} "
              f"(elapsed {elapsed:.0f}s)")

    result = {
        "task_suite": task_suite_name,
        "num_tasks": n_tasks,
        "num_episodes_per_task": num_episodes_per_task,
        "replan_steps": replan_steps,
        "num_settle_steps": num_settle_steps,
        "max_steps": max_steps,
        "render_size": [render_h, render_w],
        "total_success_rate": total_success / max(total_trials, 1),
        "total_successes": total_success,
        "total_trials": total_trials,
        "per_task": per_task,
        "trial_traces": trial_traces,
        "policy": {
            "slice": [policy.slice_start, policy.slice_end],
            "action_horizon": policy.action_horizon,
            "action_dim": policy.action_dim,
        },
        "elapsed_seconds": time.time() - t_start,
    }
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir) / f"libero_{task_suite_name}_eval.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(f"[eval] wrote {out_path}")
    print(f"[eval] AGGREGATE {total_success}/{total_trials} = "
          f"{total_success/max(total_trials,1):.2%}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--slice-start", type=int, required=True)
    ap.add_argument("--slice-end", type=int, required=True)
    ap.add_argument("--task-suite", default="libero_spatial")
    ap.add_argument("--episodes-per-task", type=int, default=50)
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    policy = FrozenGemmaPolicy(
        checkpoint_path=args.checkpoint,
        model_dir=args.model_dir,
        slice_start=args.slice_start,
        slice_end=args.slice_end,
    )
    run_libero_eval(
        policy=policy,
        task_suite_name=args.task_suite,
        num_episodes_per_task=args.episodes_per_task,
        replan_steps=args.replan_steps,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
