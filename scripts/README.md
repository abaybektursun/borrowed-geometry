# scripts/

Standalone utilities. Run from repo root: `python -m scripts.<name>` (or `python scripts/<name>.py`).

## Analysis

| script | what it does | typical invocation |
|---|---|---|
| `analyze.py` | Compare per-length eval curves across ablations. Reads `results/*/metrics.json`. | `python -m scripts.analyze [results_dir]` |
| `analyze_instr.py` | Summarise `instr.jsonl` instrumentation dumps (per-module grad norms, spikes, weight drift). | `python -m scripts.analyze_instr [results_dir]` |
| `reeval.py` | Re-evaluate a finished run at a configurable sample count (addresses eval-noise from small sample budgets). | `python scripts/reeval.py --config <yaml> --checkpoint <path> --samples 1000` |
| `dump_addressing.py` | Extract NTM addressing traces (`w_read`, `w_write`, shifts, gammas) from a checkpoint over a fixed eval batch. | `python scripts/dump_addressing.py --config <yaml> --checkpoint <path>` |
| `check_a2_a4.py` | Diagnostic for A2 random-init correctness and A4 `shared_kv_states` workaround. | `python scripts/check_a2_a4.py` |

## Calibration

| script | what it does | typical invocation |
|---|---|---|
| `calibrate_stats.py` | Collect mean/std of Gemma hidden-state input at layer 24. Saves to `data/gemma_stats.pt`. Requires full Gemma 4 31B on disk. | `python scripts/calibrate_stats.py` |
| `calibrate_stats_L36.py` | Same as above but targets layer 36 input (for depth-sweep experiments). | `python scripts/calibrate_stats_L36.py` |

## Profiling + smoke

| script | what it does | typical invocation |
|---|---|---|
| `stage0_profile.py` | Measure forward+backward step time and peak VRAM for an A5 model at batch=32 seq=40. GPU required. | `python scripts/stage0_profile.py` |
| `a5_lite_smoke.py` | Integration smoke test: builds A5 model with GemmaSlice + FiLMAdapter, runs a few training steps. GPU required. | `python scripts/a5_lite_smoke.py` |
