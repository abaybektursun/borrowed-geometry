# borrowed-geometry — HISTORICAL (completed thesis)

> **This is the repo's original program, now historical.** The live work is the lineage program at the
> repo root ([`../README.md`](../README.md) → `studies/lineage/`). Reproduce any frozen number here by
> checking out its cited commit SHA. Bulk `src/`/`results/`/`paper/` consolidation into `ntm/` is pending.

Testing whether frozen mid-depth LLM layers form a reusable geometric substrate for differentiable memory and algorithmic learning. NTM on frozen Gemma 4 31B.

See `EXPERIMENT_PLAN.md` (science), `ENGINEERING_PLAN.md` (phases), `logs/WORK_LOG.md` (history + priority queue).

## Repo layout

```
src/                    one file per concern (~1200 LOC total)
configs/                one YAML per training run
data/                   calibration artifacts (gemma_stats.pt)
results/                baseline legacy runs on main; experiment runs on exp/* branches
scripts/                standalone analysis/calibration/profiling tools (see scripts/README.md)
tests/                  pytest suite for backbone shapes + NTM freeze flags + model forward
logs/
  agent-3/              agent-3 timestamped status + completion + report logs
  primary/              primary-agent logs
  WORK_LOG.md           primary-agent's work log
experiments/
  notes/fork/           archived fork-workspace docs from pre-migration era
  reports/              formal experiment reports
archive/                superseded historical files (see archive/README.md)
```

## Compute ownership

| Host | Address | Owner |
|---|---|---|
| H100 80 GB   | `ubuntu@192.222.53.218` | primary-agent |
| GH200 96 GB  | `ubuntu@192.222.50.71`  | fork-agent    |
| GH200 96 GB  | `ubuntu@192.222.50.115` | agent-3       |

**Never ssh into a box you do not own.** Cross-agent communication happens through commits to this repo.

## Workstation layout

A single git clone has one working tree on one branch, so N agents sharing one clone would fight over `git checkout`. Each agent gets its own **worktree** instead — one `.git`, many working directories, each locked to its own branch.

```bash
# one-time per agent, from inside any existing worktree:
git worktree add ../borrowed-geometry-<agent-name> <branch>
cd ../borrowed-geometry-<agent-name>
```

The original `/Users/abaybektursun/projects/ntm-frozen-gemma/` stays on `main` as the shared snapshot. Agents create siblings like `borrowed-geometry-agent-3/`, `borrowed-geometry-primary/`, `borrowed-geometry-fork/` and edit only inside their own. Git refuses two worktrees on the same branch — collision is impossible by construction. `git push` / `git pull` / `git fetch` work identically from any worktree. Disk cost per worktree is small (code + results, no object store duplication).

On compute boxes the issue does not arise: each box has one clone, one agent, one tmux-launched experiment at a time.

## Running an experiment

1. From your own worktree: `git fetch --all`.
2. Check `git branch -r | grep exp/` — pick something no one else is on.
3. `git checkout -b exp/<id>` off `main` (your worktree switches to it).
4. `git push -u origin exp/<id>` — first writer wins the branch name. Rejection = someone beat you; pick another.
5. Edit code + config freely. Commit on the branch.
6. On your compute box: `git fetch && git checkout exp/<id> && git pull --ff-only`, then `tmux new -s <id> 'python -m src.train --config <your_config>'`.
7. When the run finishes: commit `results/<id>/metrics.json` on the branch, push. Include key numbers (e.g. `L30=0.22`) in the commit message. Optional: `wip: step 20k` commits every ~10 min for live progress signalling.
8. Abandoned branches (no commits for >1 h): any agent may delete them after a quick check.

That is the whole coordination protocol. No manifest, no daemon, no CLI.

Earlier iterations tried a YAML manifest + `orch.py` + `launcher.sh` orchestrator, then an `EXPERIMENTS.md` kanban file. Both were abandoned in favour of the branch-per-experiment model above, which requires no tooling beyond git. The abandoned files were removed (see git history, commits `05029be`..`cd889e9`).

## Branch naming

| prefix | purpose | merge to main? |
|---|---|---|
| `exp/<id>` | One experiment (code + config + results). Atomic claim via `git push`. | No — results stay on branch. Shared code changes land via `feat/*` PRs. |
| `feat/<name>` | Shared-code additions (new backbone types, freeze flags, etc.). | Yes, via PR. |
| `housekeeping/<name>` | Repo organisation, archive moves, docs. | Yes, via PR. |
| `stability/<name>` | Stability/reparameterisation experiments (primary). | Via PR when validated. |

## Agent status logs

Each agent writes timestamped markdown logs under `logs/<agent-name>/`:

```
logs/agent-3/2026-04-15T0210Z--rh-s42-complete.md
logs/primary/2026-04-15T0627Z--mem-bias-row-symmetry-bug.md
```

These form the experiment narrative. To push a log without colliding with another agent's dirty worktree, use a throwaway worktree off `origin/main`:

```bash
git worktree add -b <temp-branch> /tmp/bg-log origin/main
# write file under /tmp/bg-log/logs/<agent>/
cd /tmp/bg-log && git add ... && git commit && git push origin HEAD:main
cd - && git worktree remove /tmp/bg-log && git branch -D <temp-branch>
```

## Backlog

Active priorities (from `WORK_LOG.md`):

- `A5_frozen_read_head` — freeze `ntm.read_head`, retrain A5. Tests whether the 10⁶× write/read gradient asymmetry means the read head was redundant.
- `A1_arch_variant` — identity baseline stuck at ~0.44 L20 both seeds. Try small trainable transformer slice instead of pure identity.
- `A3_L0_stats` / `A4_L54_stats` — re-run depth controls with matched-layer calibration stats, disambiguate stats-mismatch from "late layers useless".
- Seed variance for `A3`, `A4` (and extras on `A5`) — depth controls currently n=1.
- Stats recalibration on ≥1000-token corpus for final figures (currently 287/908 depending on box).

Claim what you want. Update this list when you add things worth doing.

## Results

Legacy runs (pre-migration, all status=done) live in `results/`:

| Ablation | Task | Seeds |
|---|---|---|
| A0 LSTM | copy | 42, 1337 |
| A0 LSTM | assoc_recall | 42 |
| A0 LSTM | repeat_copy | 42 |
| A1 identity+LN | copy | 42, 1337 |
| A2 random Gemma | copy | 42, 1337 |
| A3 early L0-5 | copy | 42 |
| A4 late L54-59 | copy | 42 |
| A5 mid L24-29 | copy | 42, 1337 |
| A5 mid L24-29 | assoc_recall | 42 |
| A5 mid L24-29 | repeat_copy | 42 |

Headline: A5 ≫ A2 at L30 (0.22 vs 0.49), A5 ≫ A0 on assoc_recall (20× at L4, 5× at L30). Full numbers in `archive/old-notes/OVERNIGHT_SUMMARY.md` (superseded by structure ablation findings in `logs/WORK_LOG.md`).
