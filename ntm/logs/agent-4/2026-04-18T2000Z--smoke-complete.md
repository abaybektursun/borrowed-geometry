# Agent 4 — 2026-04-18T2000Z — distillation smoke complete, launching full runs

## Completed
- Created worktree `ntm-frozen-gemma-distill` on branch `exp/extract-distill-geometry`.
- Pre-registration committed: `experiments/reports/2026-04-18-distill-geometry-prereg.md`.
- Implementation committed:
  - `src/student_transformer.py` — 4-layer pre-LN student (5.27M params at 256/4/4/2048) with per-layer hint extraction.
  - `src/distill_losses.py` — MSE+projection, linear CKA (HSIC unbiased), Procrustes residual. 10 unit tests pass.
  - `src/distill_trainer.py` — joint student+teacher with λ schedule (warmup 0–5k, joint 5–35k, fine-tune 35–50k). BS skips teacher entirely.
- 16 configs generated (4 tasks × 4 conditions × seed 42).
- Agent 4 GPU server `192.222.57.51` (GH200 480 GB) set up from scratch: venv, torch 2.11, transformers 5.5.4, Gemma 4 31B downloaded (59 GB).

## Smoke results (copy task, 2 000 steps, DS-MSE)
- Warmup (0–500, λs=0): teacher task loss falls 1.01 → 0.34, aux loss 1.98 → 0.02, student task loss flat (no gradient via task loss, only aux).
- Joint (500–1500): student L5=0.32 → 0.08, L20=0.41 → 0.32. Rapid recovery.
- Fine-tune (1500–2000): L5=0.008, L10=0.024, L20=0.22 at step 1999.
- Runtime: 95 s for 2 000 steps → 0.047 s/step → ~40 min per 50 k run. 16 runs ≈ 11 h wall-time sequential.

## Launch plan
Sequential loop via tmux on the GH200. Order: all BS first (quick baseline
floor), then DS-CKA, DS-PROC, DS-MSE (slowest). stdout → `logs/agent-4/stdout-logs/Distill_<task>_<cond>_s42.log`.
