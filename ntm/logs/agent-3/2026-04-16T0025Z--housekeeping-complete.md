# 2026-04-16T00:25Z — housekeeping pass complete

Post-sweep cleanup + compute-box artifact inventory. Nothing deleted.

## Actions

### 1. Compute-box artifact inventory and backup (GH200 `192.222.50.115`)

**Local (off-git) backup created** at `/Users/abaybektursun/projects/borrowed-geometry-backup/gh200-115/`:

| file | size | description |
|---|---|---|
| `tmux_tee_logs/*.log` | 19 files, ~500 KB | stdout of every agent-3 training run. **Only copy outside the compute box** (not in git). Contains step-by-step loss/warmup/eval output per run. |
| `file_inventory.txt` | 140 KB, 1977 rows | `<size> <absolute_path>` for every artifact (metrics.json, instr.jsonl, *.pt) across all 10 agent-3 worktrees on GH200 .115 |
| `checkpoint_sha256.txt` | 15 KB, 102 rows | sha256 for `best_*.pt`, `checkpoint.pt`, `last.pt` — use for integrity verification if re-fetched |
| `MANIFEST.md` | — | full description of backup contents, recovery procedure, worktree→branch mapping |

**Total on-box artifact bytes**: 130.7 GB across 10 worktrees. Most is spike dumps (~100 GB, debug-only, not paper-relevant) and model checkpoints (~3 GB, regenerable by deterministic re-training). Per user direction ("we can't afford to download GBs, checkpoints stay on server") the checkpoints remain on `192.222.50.115`.

**What genuinely can't be recovered if the box is deallocated**: the 19 tmux tee logs. Those are now safe on the laptop.

### 2. Archive directory created on main via PR #7

Branch `housekeeping/archive-and-server-backup` pushed, PR #7 opened at https://github.com/abaybektursun/borrowed-geometry/pull/7 (not merged — awaiting primary review).

New layout:

```
archive/
├── README.md                              explains move-only semantics
├── old-notes/
│   ├── INSTRUMENT_FIX_READ_ME.md          moved from logs/ (git mv, history preserved)
│   └── HANDOFF.md                         moved from logs/ (git mv, history preserved)
└── compute-box-backup/
    └── MANIFEST.md                        pointer stub to the off-git laptop backup
```

**Moved (via `git mv`, blame preserved):**

- `logs/INSTRUMENT_FIX_READ_ME.md` — early-project instrument.py bug note. Fix was landed long ago. Zero references in any current log, README, or plan doc.
- `logs/HANDOFF.md` — one-shot migration handoff written during the agent-freeze period. Both agents long since unfrozen. Zero references.

**Grep evidence** for staleness, run on origin/main in the housekeeping worktree:

```
grep -rl 'HANDOFF.md\|INSTRUMENT_FIX_READ_ME' logs/ README.md ENGINEERING_PLAN.md EXPERIMENT_PLAN.md
# → zero matches
```

**Not touched** (intentionally kept in place):

- `logs/OVERNIGHT_SUMMARY.md` — still-current audit-corrected narrative.
- `logs/WORK_LOG.md` — primary's active log.
- `logs/agent-3/*.md`, `logs/primary/*.md` — active agent status logs.
- `experiments/notes/fork/` — already archived in place from an earlier migration; not re-nested to avoid breaking prior-agent-log references.
- `ENGINEERING_PLAN.md`, `EXPERIMENT_PLAN.md`, `README.md`, `pyproject.toml` — active project docs.
- Primary-agent's dirty workspace on `/Users/abaybektursun/projects/ntm-frozen-gemma` — untouched per coordination rules.

### 3. Worktrees NOT cleaned up

I left my historical worktrees in place (`borrowed-geometry-agent-3`, `-agent-3-wh`, `-a1`, `-caps`) — their branches are committed + pushed, but removing the worktree dir would delete working-copy files. Per user's "don't delete" rule, I'm leaving them. They cost ~2 GB laptop disk each and zero functional risk. Future housekeeping can remove them via `git worktree remove` if needed.

### 4. What PR #7 deliberately skipped

- No deletion of stale branches on origin. GitHub shows several `agent3-log-temp-*` branches from earlier wakeups that should have been cleaned up; I did not delete them per the "don't delete anything" rule.
- No git-lfs setup for checkpoints. Size (~3 GB of `best_*.pt`) would strain a repo; user preference is clear that checkpoints stay on box.
- No migration of spike dumps. Debug-only, no paper value, and ~100 GB. Left in place on the box, inventoried in `file_inventory.txt`.

## Paper-critical data now lives in 3 places

1. **Git remote** (`origin`): metrics.json + instr.jsonl + configs + code + status logs across `exp/*` branches. Permanent.
2. **Laptop local backup** (`/Users/abaybektursun/projects/borrowed-geometry-backup/gh200-115/`): tmux tee logs. Permanent subject to laptop survival.
3. **Compute box** `192.222.50.115`: the full artifact set including checkpoints. Ephemeral.

Losing (3) still leaves (1) + (2) — sufficient to reproduce every number in the random-capacity-sweep report and in the frozen-heads / A1_mini_transformer work. The only thing that would require retraining is the model weights themselves.

## State at 00:25Z

- 8/8 random-capacity-sweep runs committed on `exp/random_caps`, final report at `logs/agent-3/2026-04-15T2243Z--random-capacity-sweep-report.md`.
- PR #5 (shared-backbones-and-freeze-heads) merged at `b2dc7a9`.
- PR #7 (housekeeping) opened, awaiting review.
- No active training runs on agent-3's compute box. GPU idle.
- Primary continues working on H100 and a new `exp/A6_L36_depth_sweep` branch (visible in laptop worktree list) — outside agent-3's scope.

## Not scheduling a wakeup

Housekeeping complete. No experiments queued, no runs in flight, no tight finish windows. Returning to idle.
