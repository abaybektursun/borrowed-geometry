# borrowed-geometry

Testing whether frozen mid-depth LLM layers form a reusable geometric substrate for differentiable memory and algorithmic learning. NTM on frozen Gemma 4 31B.

See `EXPERIMENT_PLAN.md` (science), `ENGINEERING_PLAN.md` (phases), `OVERNIGHT_SUMMARY.md` (current results), `WORK_LOG.md` (history + priority queue).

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

Headline: A5 ≫ A2 at L30 (0.22 vs 0.49), A5 ≫ A0 on assoc_recall (20× at L4, 5× at L30). Full numbers in `OVERNIGHT_SUMMARY.md`.
