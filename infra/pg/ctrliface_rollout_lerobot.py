"""CTRLIFACE rollout binding — reuse lerobot 0.5.2's OWN rollout/env stack with a HOOK-instrumented
policy (the only way to ablate the backbone DURING a LIBERO rollout; the N5a console-script path is
black-box). Correct obs/action/normalization by construction (N5a lesson). Heavy imports inside
functions. Pinned at Gate-0c: `lerobot.scripts.lerobot_eval.rollout(env, policy, env_pre, env_post,
pre, post, seeds)` returns {success:(n,seq)bool, done, reward, action}; `lerobot.envs.factory`
`make_env_config(env_type, **kw)` / `make_env(cfg, n_envs)` / `make_env_pre_post_processors(env_cfg,
policy_cfg)`; `lerobot.policies.factory.make_pre_post_processors(config, pretrained_path, dataset_stats)`.
"""
from __future__ import annotations

from infra.pg.ctrliface_rollout import install_ablation
from infra.pg.ctrliface_lerobot import POLICY_REPO, DATASET_REPO


def load_processors(policy, dataset_stats=None):
    """Policy pre/post processors (normalize + tokenize `task` → observation.language.tokens)."""
    from lerobot.policies.factory import make_pre_post_processors
    return make_pre_post_processors(policy.config, pretrained_path=POLICY_REPO,
                                    dataset_stats=dataset_stats)


def dataset_stats(repo=DATASET_REPO):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    return LeRobotDatasetMetadata(repo).stats


def _single_vecenv(envs):
    """Extract the one gym VectorEnv from make_env's dict[str, dict[int, VectorEnv]]."""
    for _name, taskmap in envs.items():
        for _tid, venv in taskmap.items():
            return venv
    raise AssertionError("make_env returned no environment")


def make_libero_vecenv(suite, task_id, n_envs):
    """A LIBERO gym VectorEnv of `n_envs` parallel copies of one task (suite, task_id). Returns
    (venv, env_cfg). `suite` e.g. 'libero_spatial'; task_id int (matches N5a --env.task/--env.task_ids)."""
    from lerobot.envs.factory import make_env, make_env_config
    cfg = make_env_config("libero", task=suite, task_ids=[task_id])
    envs = make_env(cfg, n_envs=n_envs)
    return _single_vecenv(envs), cfg


def eval_task(policy, pre, post, layers, d, suite, task_id, n_episodes, spec, bases, hbars, seed,
              n_prefix=None, E_target=None, trace_C=None):
    """Roll out one LIBERO task `n_episodes` times under an ablation `spec` and return the per-episode
    success list (1.0/0.0). `spec` = {"kind":..,"L":..,"k":..}. Ablation hooks are installed on
    layers[spec['L']] for the whole rollout, then removed. Reuses lerobot's `rollout` (correct
    obs/action/normalization). success is only True at termination ⇒ per-episode = success.any(seq)."""
    import torch
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.scripts.lerobot_eval import rollout

    venv, cfg = make_libero_vecenv(suite, task_id, n_envs=n_episodes)
    env_pre, env_post = make_env_pre_post_processors(cfg, policy.config)
    handles = install_ablation(layers, spec["kind"], spec["L"], spec["k"], bases, hbars, d, seed,
                               n_prefix=n_prefix, E_target=E_target, trace_C=trace_C)
    if hasattr(policy, "reset"):
        policy.reset()
    torch.manual_seed(seed)                                 # fix the flow-sampler noise across arms
    r = rollout(venv, policy, env_pre, env_post, pre, post, seeds=[seed + i for i in range(n_episodes)])
    for h in handles:
        h.remove()
    venv.close()
    success = r["success"]                                  # (n_envs, seq) bool
    return [float(x) for x in success.any(dim=1).float().tolist()]
