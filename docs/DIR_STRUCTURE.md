# D4RL Directory & Artifact Structure

**Principle:** one run = one atomic directory. Everything for that run lives under
`runs/<tag>/`. Tag encodes arch + env + seed. Nothing about a run lives outside
its tag dir except the config file (which is checked into git).

## Layout

```
configs/
    <arch>_<env>_<detail>_s<seed>.yaml       # git-tracked; only input per run

runs/
    <arch>_<env>_s<seed>/                    # atomic run unit
        config.yaml                          # copy of the config used (snapshot)
        meta.json                            # provenance: git SHA, GPU, start/end, trainable params
        metrics.json                         # full train[] + eval[] trajectories
        train.log                            # trainer stdout (unbuffered)
        checkpoints/
            last.pt                          # overwritten every eval (no config)
            iter_<N:06d>.pt                  # per-eval snapshot (preserved, has config)
            final.pt                         # end of training (has config)
        renders/
            iter_<N:06d>/
                ep<k>_len<L>_score<S>.mp4    # lossy preview
                ep<k>_len<L>_score<S>.npz    # lossless: seed + actions + qpos/qvel/obs/rewards
        render.log                           # sidecar stdout for this run

docs/
    DIR_STRUCTURE.md                         # this file
    D4RL_INVENTORY.md                        # table of every run × artifact (regen from runs/)
    D4RL_PUBLISHED_BASELINES.md              # frozen reference numbers from Chen/Kostrikov
    D4RL_RESULTS.md                          # aggregated our-runs score table (regen)

experiments/reports/
    <date>-<exp-name>.md                     # human-authored reports per experiment

scripts/
    train_d4rl.py                            # writes to runs/<tag>/ per config.out_dir
    render_d4rl_rollout.py                   # one-shot render of a checkpoint
    replay_d4rl_trajectory.py                # re-render .npz at any fps/resolution
    render_sidecar.py                        # watches runs/*/checkpoints/last.pt, renders
    aggregate_d4rl_results.py                # walks runs/, emits D4RL_INVENTORY.md + D4RL_RESULTS.md
    launch_<experiment>.sh                   # batch launcher per experiment
    eval_d4rl_rollout.py                     # headless numeric-only eval of a ckpt

src/
    models/
        gemma_decision_transformer.py        # GemmaDT (frozen pretrained L24-29)
        random_slice_decision_transformer.py # RandomSliceDT (frozen random init) — TODO
        fulltrain_decision_transformer.py    # FullTrainDT (random init, fully trainable) — TODO
        matched_decision_transformer.py      # MatchedDT (from-scratch small body) — TODO
    train_d4rl.py                            # backwards-compat alias to scripts/
    train_bc.py                              # behavior cloning baseline — TODO
```

## Arch tag vocabulary

| Tag | Body | Init | Trainable (walker/hc) | Trainable (hopper) |
|-----|------|------|----------------------:|-------------------:|
| `GemmaDT` | Gemma 4 L24-29 | pretrained, frozen | 521,478 | 456,963 |
| `RandomSliceDT` | Gemma 4 L24-29 | random, frozen | 521,478 | 456,963 |
| `FullTrainDT` | Gemma 4 L24-29 | random, trainable | ~2.93 B | ~2.93 B |
| `MatchedDT` | 3-layer from-scratch transformer | random, trainable | 521,478 (tuned) | 456,963 (tuned) |
| `MatchedBC` | same as MatchedDT minus RTG | random, trainable | ~500 K | ~450 K |

## meta.json schema

```json
{
  "tag": "GemmaDT_walker2d_s1337",
  "arch": "GemmaDT",
  "env": "walker2d-medium-v2",
  "seed": 1337,
  "git_sha": "abc1234",
  "config_path": "configs/GemmaDT_walker2d_medium_s1337.yaml",
  "gpu": "NVIDIA L40S",
  "gpu_memory_gb": 46,
  "started_utc": "2026-04-22T12:47:00Z",
  "ended_utc": "2026-04-23T00:35:00Z",
  "trainable_params": 521478,
  "frozen_params": 2928805376,
  "iterations_reached": 100000,
  "status": "completed"
}
```

Status values: `running | completed | failed | stopped`.

## Rules

1. **Configs set `out_dir: runs/<tag>`**; nothing else overrides.
2. **Nothing outside `runs/<tag>/` for a run.** No loose `last.pt`, no
   render dir elsewhere, no scattered logs.
3. **`checkpoints/iter_<N>.pt` preserved** (not overwritten). Enables post-hoc
   rendering of every eval point. Disk cost ~2 MB × 10 evals × n_runs = cheap.
4. **Every `.pt` save also saves config into the file.** `last.pt` includes
   `config` key so rendering/replay never needs side-channel YAML.
5. **`renders/iter_<N>/` parallels `checkpoints/iter_<N>.pt`** — same iter
   number, one-to-one.
6. **`runs/` is `.gitignore`d** (large). Only `configs/`, `docs/`, `scripts/`, `src/`
   tracked.
7. **`aggregate_d4rl_results.py` is the only way** tables get built. Never
   edit `D4RL_INVENTORY.md` or `D4RL_RESULTS.md` by hand — regenerate.
