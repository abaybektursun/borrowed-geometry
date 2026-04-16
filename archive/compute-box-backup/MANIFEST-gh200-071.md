# Compute-box backup manifest — GH200 `192.222.50.71` (fork-agent)

**Agent**: fork-agent
**Compute box**: `ubuntu@192.222.50.71` (Lambda GH200 480 GB)
**Backup created**: 2026-04-15 ~19:20 UTC
**Local (off-git) backup location**: `/Users/abaybektursun/projects/borrowed-geometry-backup/gh200-071/`

## What the local backup contains

Full rsync snapshot (metrics + instrumentation + configs + code + training stdout). See the detailed `MANIFEST.md` inside the local backup directory. Summary:

| component | size | notes |
|---|---|---|
| `results/<ablation>/<seed>/metrics.json` | 22 files, ~2 MB | per-step eval curves for every training run |
| `results/<ablation>/<seed>/instr.jsonl` | 18 files, ~433 MB | per-step instrumentation: grad norms, attention entropy, NTM diagnostics, spike events |
| `configs/*.yaml` | all configs | every ablation variant that has run on this box |
| `scripts/*.py` | all scripts | calibrate_stats, analyze, stage0_profile, a5_lite_smoke |
| `data/gemma_stats_*.pt` | 5 files, ~225 KB | per-slice calibration (L0, L24, L36, L54 + legacy) |
| `src/` | full source tree | exact code state that produced these results (post-stability-fix: smooth γ,β + F.normalize) |
| `tmp-logs/*.log` | 27 files, ~500 KB | /tmp/*.log bundle — stdout of every training run. **Only copy outside the compute box.** Includes NaN events, gnorm spike prints, LR schedules, eval prints, daemon output. |

## What is NOT backed up locally

| component | approx size | reason | how to recover |
|---|---|---|---|
| `results/*/spikes/*.pt` | ~100 GB | debug artifacts, laptop disk full | rsync per-run on demand |
| `results/*/best_*.pt` | ~1.7 GB | reproducible from config + seed | rsync per-run on demand |
| `results/*/checkpoint.pt` | ~430 MB | reproducible | rsync per-run on demand |
| `results/*/last.pt` | ~430 MB | periodic save, reproducible | rsync per-run on demand |

Checkpoints intentionally stay on the compute box per user direction (laptop disk at 93% capacity). If the box is reclaimed, re-run from configs and seeds (~3 h per run on GH200).

## Runs covered (18 training runs)

| ablation | seeds | task |
|---|---|---|
| A0_assoc_recall | 42, 1337 | assoc-recall |
| A3 (L0-5) | 42 | copy |
| A3_L0stats | 1337 | copy |
| A3_assoc_recall | 42, 1337 | assoc-recall |
| A3_repeat_copy | 42 | repeat-copy |
| A4 (L54-59) | 42 | copy |
| A4_L54stats | 1337 | copy |
| A4_assoc_recall | 42, 1337 | assoc-recall |
| A4_repeat_copy | 42 | repeat-copy |
| A5_assoc_recall | 42 | assoc-recall |
| A5_assoc_recall_stab | 1337 | assoc-recall |
| A5_stab_v1 | 42, 1337 | copy |
| A5_stab_v2 | 42, 1337 | copy |
| A6_L36 (L36-41) | 42, 1337 | copy |

## If the compute box gets deallocated

1. Confirm local backup is intact: `ls /Users/abaybektursun/projects/borrowed-geometry-backup/gh200-071/`
2. Confirm git remote has `results/A6_L36/` on main (merged via PR #6) and `exp/*` branches for other runs.
3. To re-obtain a checkpoint: retrain from the backed-up config + seed. Training is deterministic.
4. `tmp-logs/` is the only irreplaceable data — training stdout not committed to git.
