# H100 backup snapshot

Pulled **2026-04-15** from `ubuntu@192.222.53.218:ntm-frozen-gemma/`.

This directory is the paper-safe portion of everything that lived on the H100 dev server. Checkpoints and spike dumps are intentionally NOT copied (too large). Everything needed to reproduce / analyze results offline is here.

## Contents

```
backup/
├── README.md                         this file
├── h100_results/                     per-run metrics.json (48 runs)
│   ├── _MANIFEST_server_results_tree.txt    list of all runs on server
│   ├── _MANIFEST_server_checkpoints.txt     list of all *.pt / *.json / *.jsonl on server with sizes
│   └── <run_name>/<seed>/metrics.json       train-loss curves + per-length eval bit_err at each eval step
├── h100_configs/                     YAML configs used to launch every run (52 files)
├── h100_logs/                        /tmp/*.log — raw train-loop stdout for every launched run (60 files)
├── h100_src/                         snapshot of src/ as it existed on H100 at backup time
└── h100_scripts/                     snapshot of scripts/ as it existed on H100 at backup time
```

## What is NOT here (and why)

- **Trainable checkpoints (`*.pt`)**: ~24 MB per file × ~7 files per run × 48 runs ≈ 8 GB. Live on H100 only. Reach them at `ubuntu@192.222.53.218:ntm-frozen-gemma/results/<run>/<seed>/best_L30.pt` etc.
- **Instrumentation logs (`instr.jsonl`)**: ~25 MB per run × 48 runs ≈ 1.2 GB. Per-step per-module gradient norms. Live on H100 only. Used via `scripts/analyze_instr.py` on the server if needed.
- **Spike dumps (`spikes/`)**: multi-GB per run (training-time spike snapshots). Live on H100 only. Generally not needed for paper analysis.
- **Frozen Gemma weights (`/home/ubuntu/models/gemma-4-31B`)**: ~60 GB. Downloaded from HF, not project-authored.

## Reproducing offline analyses

From this backup alone you can:

1. Plot train-loss curves + L20/L30/L60/L120 trajectories per run (metrics.json has all of it).
2. Re-derive any L30 summary table (see `scripts/analyze.py` snapshot in `h100_scripts/`).
3. Verify the exact configs used for each run (h100_configs/).
4. Re-run any experiment from scratch on a fresh H100 by rsyncing `h100_src/` + `h100_configs/` + `h100_scripts/` back to a machine with the Gemma 4 31B weights.

You CANNOT from this backup alone:

1. Re-eval any checkpoint offline at higher sample count — need the .pt files on H100.
2. Dump NTM addressing traces — needs `last.pt` or `best_*.pt` on H100 + `scripts/dump_addressing.py`.
3. Inspect per-module gradient norms during training — needs instr.jsonl on H100.

For those, ssh to H100. Checkpoints stay on the server; this backup is for the paper-writing workflow.

## Run inventory (as of 2026-04-15 backup)

See `_MANIFEST_server_results_tree.txt` for the full list of 48 run directories. Highlights:

- **Baselines (pre-fix)**: A0, A1, A2, A3, A4, A5 (copy), A0/A5_assoc_recall, A0/A5_repeat_copy. All ran with the `mem_bias = torch.full((N,M), 1e-3)` bug that made the NTM memory vestigial.
- **Mem-init fix runs** (`mem_init_fix` suffix): A5 copy (s42, s99, s1337), A5 assoc_recall (s42, s1337), A5 repeat_copy (s42 + s42_killed_at16k from earlier relaunch).
- **Capacity ablation**: `A5_mem_init_fix_N1`, `A5_mem_init_fix_N4`, `A5_assoc_recall_mem_init_fix_N1`, `A5_assoc_recall_mem_init_fix_N4`.
- **Copy-task structure ablation** (`structure_*`): row_shuffle / layer_shuffle / lstm_floor, s42 + s1337.
- **Assoc_recall structure ablation** (`assoc_recall_structure_*`): same 3 variants, s42 + s1337.
- **Repeat_copy structure ablation** (`repeat_copy_structure_*`): same 3 variants, s42 only.
- **Smooth-sharp sweep** (`A5_smooth_sharp`): seeds 42, 101, 202, 303, 404, 1337 — characterizes pre-fix bimodal basin distribution.

## How to refresh this backup

```sh
cd /Users/abaybektursun/projects/ntm-frozen-gemma

# metrics.json only
rsync -az --include='*/' --include='metrics.json' --exclude='*' \
  ubuntu@192.222.53.218:ntm-frozen-gemma/results/ backup/h100_results/

# configs
rsync -az ubuntu@192.222.53.218:ntm-frozen-gemma/configs/ backup/h100_configs/

# train logs
rsync -az 'ubuntu@192.222.53.218:/tmp/*.log' backup/h100_logs/

# src + scripts snapshots
rsync -az --exclude='__pycache__/' ubuntu@192.222.53.218:ntm-frozen-gemma/src/ backup/h100_src/
rsync -az --exclude='__pycache__/' ubuntu@192.222.53.218:ntm-frozen-gemma/scripts/ backup/h100_scripts/
```

Re-running the above is idempotent; rsync will only pull changed files.
