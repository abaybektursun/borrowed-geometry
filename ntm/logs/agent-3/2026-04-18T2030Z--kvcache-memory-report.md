# agent-3 log: 2026-04-18 20:30Z — KV-Cache Memory experiment

## What was done

1. Pre-registration written predicting KVM ≈ A5 on AR, ≈ A7 on copy, plateau on Dyck-2
2. Implemented `src/models/kvcache_memory.py` — KVCacheMemoryModel with V1/V2/V3 variants
3. Integrated into `src/train.py` via `kvcache` backbone type
4. Created 8 configs (V1+V2 × 4 tasks)
5. Ran full 50k-step sweep on GH200 (8 runs, ~10 hours)
6. Collected results, wrote report

## Key results

| Task | KVM V1 L30 | KVM V2 L30 | A5/A7 baseline |
|------|-----------|-----------|----------------|
| assoc_recall | 0.038 | **0.037** | ~0.05 |
| copy | 0.131 | **0.129** | ~0.15 |
| addition | 0.258 | **0.249** | TBD |
| dyck | **0.024** | 0.025 | ~0.031 |

## Surprises

1. KVM beats A5/A7 on AR by ~24%. Predicted ≈, got better.
2. KVM breaks the Dyck-2 plateau: 0.024 vs 0.031. Predicted no improvement.
3. V1 vs V2 barely matters — layer pooling is sufficient.

## Files changed

- `src/models/__init__.py` (new)
- `src/models/kvcache_memory.py` (new — KVCacheMemoryModel)
- `src/train.py` (added kvcache backbone type)
- `configs/KVM_V{1,2}_{copy,assoc_recall,addition,dyck}_s42.yaml` (8 new)
- `experiments/reports/2026-04-18-kvcache-memory-prereg.md` (new)
- `experiments/reports/2026-04-18-kvcache-memory.md` (new)
- `logs/agent-3/2026-04-18T2030Z--kvcache-memory-report.md` (this file)

## Compute

- GH200 480GB at 192.222.50.71
- Shared GPU with agent-1 (SOK_MT, HR_copy runs)
- ~10 hours total wall time for 8 sequential runs
- Each run: ~75 min, ~1.5M trainable params, ~50k steps
