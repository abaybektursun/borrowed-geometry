# Compute-box backup manifest — H100 (primary agent)

**Agent**: primary
**Compute box**: `ubuntu@192.222.53.218` (H100 80GB)
**Backup created**: 2026-04-16T01:22Z (refreshed from 2026-04-15T19:22Z initial)
**Local (off-git) backup location**: `backup/` at project root (gitignored)

## What the local backup contains

```
backup/                                    5.1 MB total
├── README.md                              inventory + rsync refresh commands
├── h100_results/                          3.4 MB
│   ├── _MANIFEST_server_results_tree.txt  48 run directories listed
│   ├── _MANIFEST_server_checkpoints.txt   2230 files with sizes (all .pt/.json/.jsonl on server)
│   └── <run>/<seed>/metrics.json          per-step train loss + per-length eval bit_err (48 files)
├── h100_configs/                          208 KB, 52 YAML config files
├── h100_logs/                             1.1 MB, 60 /tmp/*.log train-loop stdout
├── h100_src/                              92 KB, snapshot of src/ on H100
└── h100_scripts/                          52 KB, snapshot of scripts/ on H100 (includes zero_ntm_reeval.py)
```

## Run inventory (48 runs as of backup)

### Baselines (pre-fix, NTM memory vestigial)
- A0 (LSTM+NTM) × s42, s1337 — copy task
- A0_assoc_recall × s42, s1337
- A0_repeat_copy × s42
- A1 (identity backbone) × s42, s1337
- A2 (random Gemma) × s42, s1337
- A3 (deep Gemma L0-5) × s42, s1337
- A4 (deep Gemma L54-59) × s42
- A5 (mid Gemma L24-29) × s99 — copy task
- A5_assoc_recall × s42, s1337
- A5_repeat_copy × s42
- A5_smooth_sharp × s42, s101, s202, s303, s404, s1337

### Mem-init fix runs (NTM memory functional)
- A5_mem_init_fix × s42, s99, s1337 — copy task
- A5_mem_init_fix_N1 × s42 — copy, N=1 capacity ablation
- A5_mem_init_fix_N4 × s42 — copy, N=4 capacity ablation
- A5_assoc_recall_mem_init_fix × s42, s1337
- A5_assoc_recall_mem_init_fix_N1 × s42
- A5_assoc_recall_mem_init_fix_N4 × s42
- A5_repeat_copy_mem_init_fix × s42 (+ killed-at-16k partial in 42_killed_at16k/)

### Structure ablation — copy task
- structure_row_shuffle × s42, s1337
- structure_layer_shuffle × s42, s1337
- structure_lstm_floor × s42, s1337

### Structure ablation — associative recall
- assoc_recall_structure_row_shuffle × s42, s1337
- assoc_recall_structure_layer_shuffle × s42, s1337
- assoc_recall_structure_lstm_floor × s42, s1337

### Structure ablation — repeat copy
- repeat_copy_structure_row_shuffle × s42
- repeat_copy_structure_layer_shuffle × s42
- repeat_copy_structure_lstm_floor × s42

## Why checkpoints stay on the compute box

Total checkpoint footprint: ~180 GB across 48 runs. Each run has:
- `best_L30.pt` (~24 MB, trainable params only) — the paper-relevant checkpoint
- `best_L20.pt`, `best_L60.pt`, `best_avg_ood.pt` (~24 MB each)
- `last.pt`, `checkpoint.pt` (~24 MB each)
- `instr.jsonl` (~25 MB) — per-step per-module gradient norms
- `spikes/` (variable, up to 4.6 GB) — training-time anomaly snapshots

Paper analysis uses metrics.json only (fully in this backup). Checkpoint re-eval uses best_L30.pt (on server via `scripts/reeval.py --ckpt ... --samples 1024`). NTM addressing dumps use last.pt/best_L30.pt (on server via `scripts/dump_addressing.py`).

## How to refresh

```sh
cd /Users/abaybektursun/projects/ntm-frozen-gemma
rsync -az --include='*/' --include='metrics.json' --exclude='*' \
  ubuntu@192.222.53.218:ntm-frozen-gemma/results/ backup/h100_results/
rsync -az ubuntu@192.222.53.218:ntm-frozen-gemma/configs/ backup/h100_configs/
rsync -az 'ubuntu@192.222.53.218:/tmp/*.log' backup/h100_logs/
rsync -az --exclude='__pycache__/' ubuntu@192.222.53.218:ntm-frozen-gemma/src/ backup/h100_src/
rsync -az --exclude='__pycache__/' ubuntu@192.222.53.218:ntm-frozen-gemma/scripts/ backup/h100_scripts/
```

Idempotent; rsync only pulls changed files.

## If the H100 instance is deallocated

1. metrics.json files survive in `backup/h100_results/` locally (gitignored but on disk).
2. Configs survive in `backup/h100_configs/` locally AND in git (configs/).
3. Code survives in git (src/, scripts/).
4. Checkpoints are lost. To re-obtain: re-run the config on any H100 with Gemma 4 31B weights. Training is deterministic per seed.
5. The zero_ntm_reeval.py results are only in the conversation log + memory files — not in any metrics.json. Re-derive by rerunning the script on any checkpoint.
