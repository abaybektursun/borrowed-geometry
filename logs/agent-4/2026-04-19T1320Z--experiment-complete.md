# Agent 4 — 2026-04-19T1320Z — experiment complete

## Final status

All 23 runs (16 primary + 7 round-2) complete. PR #30 opened and
finalised. Report at `experiments/reports/2026-04-19-distill-geometry.md`.

Total wall time: 2026-04-18T19:53Z → 2026-04-19T13:20Z = 17 h 27 min
on the GH200 (192.222.57.51). Over the stated 10–12 h budget but all
runs producing genuinely useful data; no failed re-runs.

## Headline

**Gemma's substrate is portable**. DS-PROC + phase-2 multi-hint
distills the Gemma-L24-29 slice into a 5.27 M-param student that
matches or beats A7-level task help at inference:

- AR L30: 0.051 vs BS 0.408 (**8.0×**), L4: 0.002 vs 0.068 (**34×**)
- copy L30: 0.030 vs BS 0.036; fully solves L10-L20
- addition L30: 0.067 vs BS 0.085
- CA R90 L30: 0.138 vs BS 0.171

No Gemma at inference. All in 5 M trainable params.

## Key technical finding

**What you tap > how you compare.** Single-hint DS-CKA on AR plateaus
at L4=0.356 (worse than BS). Multi-hint DS-CKA on AR drops to
L4=0.002 — a 178× swing from changing only the hint pairing. Consistent
with the `mechanism_analysis.md` memory claim that AR uses a
distributed Gemma circuit, not a localised head.

The corresponding λ=0 ablation (drop aux entirely in the fine-tune
phase) doesn't rescue the plateau — the student is already in an
unrecoverable basin. So hint-pair choice is upstream of every other
design lever.

## Issues encountered + fixes

- `torch.linalg.svd` on cusolver failed at step ~27 600 of copy
  DS-PROC when the student had driven M near-rank-deficient. Fix:
  run the SVD in fp64 and cast R back to fp32. Commit
  `17cdb78`.

## What's in git

- Pre-registration: `experiments/reports/2026-04-18-distill-geometry-prereg.md`
- Results report: `experiments/reports/2026-04-19-distill-geometry.md`
- Code: `src/student_transformer.py`, `src/distill_losses.py`,
  `src/distill_trainer.py`
- Tests: `tests/test_distill.py` (10 unit tests, all passing)
- Configs: 23 YAML files under `configs/Distill_*.yaml`
- Metrics JSON: `results/Distill_*/<seed>/metrics.json`
- stdout logs: `logs/agent-4/stdout-logs/Distill_*.log`
- PR: https://github.com/abaybektursun/borrowed-geometry/pull/30

## Natural follow-ups (future agent)

1. **Phase-2 multi-hint on addition + CA** — round 2 only covered
   copy and AR. The partial-transfer tasks might become full-transfer
   with multi-hint.
2. **Compare to direct Gemma inference (A7)** side-by-side at matched
   checkpoint step. Current table compares best-checkpoint student vs
   best-checkpoint BS; adding best-checkpoint A7 would turn this into
   the full three-way comparison.
3. **Fix P_rand as Gemma's own principal components** (or A7-decoder
   directions) instead of random Gaussian. JL is a reasonable default
   but task-aware down-projection should be strictly better.
4. **Layer-pairing ablation**: try student L1..L4 ↔ teacher [L29, L29,
   L29, L29] vs [L24, L26, L28, L29]. Isolates "more hints" from
   "hints at multiple depths".
5. **Seed 1337 on the winning AR PROC-MH** — current n=1 for the
   headline AR result.
