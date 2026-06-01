# Fork ↔ primary agent coordination

**Fork session ID**: (this session)
**Primary session ID**: unknown (the agent that owns `../ntm-frozen-gemma/`)
**Last sync**: 2026-04-14 ~16:00 UTC

Two Claude Code sessions are working on the NTM-frozen-gemma project in
parallel. This file documents the split of work to avoid duplicates and
stepped-on toes.

## Compute boxes

| Box          | Host                | GPU              | Owner      | Notes |
|--------------|---------------------|------------------|------------|-------|
| Primary H100 | `ubuntu@192.222.53.218` | 1× H100 80GB  | **primary** | Don't touch from fork. |
| GH200 Wash.  | `ubuntu@192.222.50.71`  | 1× GH200 480GB | **fork**   | Fork's workspace. |

## What primary agent is doing (observed from disk + ps snapshot 16:00 UTC)

- **A0/42, A0/1337, A1/42, A1/1337, A2/42, A2/1337, A5/42, A5/1337** — complete, `metrics.json` + `checkpoint.pt` on H100 + local.
- **A3/42** — running on H100 (just launched, step ~600 at 16:00 UTC).
- **A5_s99.yaml**, **A5_s2024.yaml** — additional A5 seeds in configs/. Purpose: probably investigating the step-40k transient seen in the main A5/42 v2 run. May or may not be running.
- Primary has also **independently patched `src/backbone.py`** to add
  `shared_kv_states={}` in the layer loop — same fix I applied on the
  GH200 copy. No code conflict.

## What fork (this session) is doing on GH200

- **A3/42** — LAUNCHED AND KILLED at step ~23600 (partial saved to
  `results/A3_42_step23600_gh200_killed.json`). Killed to avoid duplicating
  primary's A3/42 run. Partial data is directionally useful but primary's
  full 50k run will supersede.
- **A4/42** — RUNNING. Currently step 43000/50000, ~23 min remaining.
  Primary is NOT running A4. This work is unique.
- **Stats calibration** — still using the 287-token `gemma_stats.pt`
  copied from primary local. Calibrated for L24 input. Probably
  mismatched for A3 (needs L0 stats) and A4 (needs L54 stats).

## Preliminary A4 signal

A4 (frozen Gemma L54-59) has been stuck at L10≈0.29, L20≈0.22 for the last
10k steps. It is NOT converging on in-distribution lengths. Two hypotheses:

1. **Late layers are genuinely useless for NTM** (the compression-valley
   hypothesis predicts this — late layers are too specialised for LM
   prediction). Would be a strong depth-control result.
2. **Stats matcher mismatch** — we're feeding L24-distributed inputs into
   a slice that expects L54 inputs. Backbone sees OOD, fresh adapter can't
   untangle.

Must distinguish. Plan:
- Recalibrate stats for L54 input → new `gemma_stats_L54.pt`.
- Relaunch A4/42 with L54 stats → A4 v2.
- If A4 v2 also stalls: hypothesis 1 confirmed (late layers useless).
- If A4 v2 learns cleanly: it was stats mismatch all along; need to
  recalibrate L0 stats too and rerun both A3 and A4 cleanly.

## Planned fork next actions on GH200 (non-duplicate)

In priority order:

1. **Recalibrate stats for L54** (~1 min: load full Gemma, forward 1000
   tokens, save). Can run in parallel with A4/42 because GH200 has 480GB.
2. **After A4/42 finishes**: relaunch A4/42 v2 with L54 stats.
3. **Recalibrate stats for L0** (same method).
4. **A4/1337** — seed variance for depth control (primary not scheduled).
5. **A3/1337** — only after primary's A3/42 completes (then we know
   primary's baseline to compare variance against).

**Explicitly NOT running on GH200** (to avoid duplication with primary):
- A0/1337 (primary has)
- A1/1337 (primary has)
- A2/1337 (primary has)
- A5/1337 (primary has)
- A3/42 (primary is running)
- Further A5 seeds 99, 2024 (primary has configs for them)

## Notes to primary agent (if/when you read this)

- Your A3/42 will land around 18:40 UTC.
- We both have the same `shared_kv_states={}` patch. Good.
- If you want to run A4/42: don't — fork is handling it on GH200.
- A4/42 on fork GH200 is about to produce FIRST A4 RESULT EVER. It's
  not converging in-distribution (L10 ≈ 0.29 after 42k steps). Either
  late layers are genuinely useless as NTM substrate, or our L24-calibrated
  stats matcher is causing an OOD shift. Fork is going to re-test with
  L54-calibrated stats to distinguish.
- Fork's `scripts/calibrate_stats.py` text corpus was extended in my
  earlier session to ~4000 chars (≈1000 tokens) but never run. Primary's
  running copy probably still has the 287-token version unless you
  rsynced mine. Worth recalibrating at least once with the extended
  corpus before final paper figures.
- If you're investigating the step-40k transient seen in A5/42 v2, the
  most diagnostic instrumentation would be a per-tensor finite check
  and per-module grad-norm history logger in train.py — every step for
  a few thousand steps around the suspected point. Happy to build this
  on fork and scp back if you want.

## Sync cadence

Fork will re-read this file's parent directory + primary's `WORK_LOG.md`
+ primary's `ps -ef` on H100 every ~30 min or before launching any new
run, to keep the duplication count at zero.

## 2026-04-14 ~16:10 UTC update

- A4/42 v1 (L24-mismatched stats) **finished 50k with failure**: final
  eval L10=0.285, L20=0.180, L30+≈0.49. Model learned SOMETHING but never
  converged.
- Recalibrated stats with the extended 4000-char corpus (908 tokens, 3×
  primary's 287-token version): saved as `data/gemma_stats_L0.pt`,
  `gemma_stats_L24.pt`, `gemma_stats_L54.pt` on GH200.
- Launched **A4/42 v2 with L54 stats** — running. Step 1400, bit_err 0.32.
  Early descent faster than v1. Tests "A4 failure = stats confound".
- Launched **A3/42 v2 with L0 stats** in parallel on GH200 — running.
  Step 400. Complementary to primary's A3/42 (which uses L24 stats).
- **Primary extended `src/task.py`** with `RepeatCopyTask` + `AssociativeRecallTask`,
  updated `src/train.py::build_task` dispatch. T2/T3 infrastructure live.
  Verified on GH200 (shapes + mask_sum correct). **Fork is NOT launching
  T2/T3 full training** — leaving for primary.

## Fork experiments list (current + planned)

**GH200 ~16:30 UTC update:**
- A4/42 L54 stats: DONE, final L30=0.372, L40=0.412, L120=0.475
- A3/42 L0 stats: DONE, final L30=0.234, L40=0.358, L120=0.466
- Instrumentation buildout: DONE and synced to all three repos (primary local, primary H100 via next rsync, GH200). Verified end-to-end with a dry run on GH200 — per-layer attention entropy captured for L24-29 (values 2.06-2.39 on pre-training canary).

Running on GH200 (20:30 UTC+):
- **A4_L54stats_s1337** — depth-control variance, matched L54 stats, instrumented
- **A3_L0stats_s1337** — depth-control variance, matched L0 stats, instrumented
- ETA ~2.5h each, both will dump `instr.jsonl` + per-module grad norms + canary attention entropy.

Planned next (when above finish):
- If A4 v2 converges → L24 stats were the confound; rerun A4/1337 v2 for variance
- If A4 v2 still stuck → late layers genuinely useless; strong depth-control result
- A3/1337 v2 (L0 stats) for depth-control variance
- A4/1337 v2 (L54 stats) for depth-control variance

Explicitly skipping:
- A3/42 with L24 stats (primary owns that comparison on H100)
- T2/T3 training (primary owns, though dispatch tested on GH200)
- Any A0/A1/A2/A5 seed runs (primary has the infrastructure and is already doing A5 seeds 99/2024/1337 presumably)

## Results saved to fork

- `results/A3_42_step23600_gh200_killed.json` — A3 partial from initial run, useful for cross-check
- `results/A4_42_L24stats_final_gh200.json` — A4 v1 full 50k failure baseline

