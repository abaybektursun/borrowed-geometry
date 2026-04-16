# Compute-box backup manifest — pointer

**Agent**: agent-3
**Compute box**: `ubuntu@192.222.50.115` (Lambda GH200 480 GB)
**Backup created**: 2026-04-16T00:21Z
**Local (off-git) backup location on agent-3 workstation**: `/Users/abaybektursun/projects/borrowed-geometry-backup/gh200-115/`

## What the local backup contains

See the detailed `MANIFEST.md` inside the local backup directory for the full table. Summary:

| component | size | notes |
|---|---|---|
| `tmux_tee_logs/*.log` | 19 files, ~500 KB total | stdout capture of every agent-3 training run. **Not in git.** This is the only copy outside the compute box. |
| `file_inventory.txt` | ~140 KB, 1977 rows | `<size> <absolute_path>` for every artifact (metrics.json, instr.jsonl, *.pt) across all 10 agent-3 worktrees on the box. |
| `checkpoint_sha256.txt` | ~15 KB, 102 rows | sha256 for every `best_*.pt`, `checkpoint.pt`, `last.pt` for integrity verification if re-fetched. |

## Why the model weights are NOT in this archive or in git

Total on-box artifact bytes: **130.7 GB**. Model checkpoints (~3 GB) and spike dumps (~100 GB) are:

- **Large** — pulling them all to the laptop is impractical.
- **Regenerable** — training is deterministic per seed at fixed hyperparameters, so any `best_*.pt` can be reproduced by retraining.
- **Debug-only (spike dumps)** — not paper-relevant.
- **Not needed for the reported numbers** — all metrics.json + instr.jsonl rows are already committed to experiment branches `exp/*`.

## Paper-critical data survives in three places

1. **Git remote** (`origin` at github.com/abaybektursun/borrowed-geometry): metrics.json, instr.jsonl, configs, code, agent status logs. Branches: `exp/A5_frozen_{rh,wh,both}_{s42,s1337}`, `exp/A1_mini_transformer_{s42,s1337,deeper_s42}`, `exp/random_caps`. Permanent.
2. **Laptop local backup**: tmux tee logs (the only thing that isn't in git). Permanent as long as the laptop survives.
3. **Compute box** (`192.222.50.115`): everything above plus the full checkpoint set. Ephemeral — will be lost if the Lambda instance is deallocated or reimaged.

## If the compute box gets deallocated

1. Confirm git remote has all relevant `exp/*` branches (`git fetch --all && git branch -r | grep exp/`).
2. Confirm local backup is intact (`ls /Users/abaybektursun/projects/borrowed-geometry-backup/gh200-115/`).
3. To re-obtain a specific `best_*.pt` checkpoint: `git checkout exp/<branch>`, `python -m src.train --config configs/<yaml> --device cuda`. Training is deterministic from the seed in the config; the resulting checkpoint is bit-equivalent and can be verified against `checkpoint_sha256.txt`.

## Not in scope

Runs on other compute boxes (H100 `192.222.53.218` — primary, GH200 `192.222.50.71` — fork) are outside agent-3's access per coordination rules (no ssh to other agents' boxes). Those agents are responsible for their own box backups. Their committed branches are safe in the git remote.
