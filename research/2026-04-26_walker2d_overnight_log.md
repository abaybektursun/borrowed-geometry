# Overnight log — walker2d-stack autonomous run

**Started**: 2026-04-26 evening
**Branch**: `exp/walker2d-stack`
**Server**: L40S `ubuntu@54.210.7.55` (I am Agent 4)

This file records autonomous progress and queued experiments overnight.
Append-only — each event timestamped.

---

## Experiments queued

### Round 1 — currently running (started ~14:51 / 14:53)

| run | tmux session | log file | config | status |
|---|---|---|---|---|
| GAGT_walker2d_s42 (v2, scale fix) | `gagt` | `logs/walker2d-stack/gagt_s42_v2.log` | `configs/GAGT_walker2d_medium_s42.yaml` (target_adv=1500) | running |
| GDTExtra_walker2d_s42 | `gdtextra` | `logs/walker2d-stack/gdtextra_s42.log` | `configs/GDTExtra_walker2d_medium_s42.yaml` (bottleneck=12) | running |

### Round 2 — queued (auto-launches when Round 1 finishes)

| run | tmux session (will be) | log file | config | rationale |
|---|---|---|---|---|
| GAGT_walker2d_targadv500_s42 | `gagt2` | `logs/walker2d-stack/gagt_targadv500.log` | `configs/GAGT_walker2d_medium_targadv500_s42.yaml` | test if GAGT plateau at 62 is hyperparam-specific (lower target_advantage=500) |
| GAGT_walker2d_targadv2500_s42 | `gagt3` | `logs/walker2d-stack/gagt_targadv2500.log` | `configs/GAGT_walker2d_medium_targadv2500_s42.yaml` | test higher target_advantage=2500 (more aggressive "do better than expected") |

Queue script: `scripts/walker2d_overnight_queue.sh` running in tmux session `queue`.

---

## Live progress notes

Append below as evals come in or rounds transition.

### 2026-04-26 evening — Round 1 progress

**GAGT v2 evals (target_advantage=1500, adv_scale=1000)**:
- iter 10K: norm=58.0 ±10.6
- iter 20K: norm=59.7 ±10.6
- iter 30K: norm=62.9 ±18.8
- iter 40K: norm=62.1 ±23.6
- (subsequent evals: see `logs/walker2d-stack/gagt_s42_v2.log`)

Trajectory: slow climb 58 → 62, plateau likely. Best so far well below baseline 75.83.

**GDTExtra evals (bottleneck=12)**:
- iter 10K: norm=14.3 ±19.2
- iter 20K: norm=73.1 ±1.7
- iter 30K: norm=66.9 ±15.0
- iter 40K: norm=72.0 ±12.3
- iter 50K: **norm=78.4 ±1.2** (best so far — beats baseline 75.83)
- iter 60K: norm=68.8 ±18.4 (peak past)

**Initial preliminary read** (REVISED below — late-stage GAGT recovery flipped the call):
- ~~GDTExtra (extra capacity) wins at 78.4, BEATS Gemma-DT baseline (75.83) by +2.6.~~
- ~~GAGT v2 (advantage signal) plateaus ~62, LOSES to baseline by ~13.~~
- ~~H1a/H1b currently FAIL. H4 (NC3 < GAGT) currently FAIL.~~

### 2026-04-27 ~10:09 UTC — Round 1 COMPLETE — REVISED RESULTS

**Full GAGT v2 eval trajectory** (target_advantage=1500, adv_scale=1000):
- iter 10K: 58.0 ±10.6
- iter 20K: 59.7 ±10.6
- iter 30K: 62.9 ±18.8
- iter 40K: 62.1 ±23.6
- iter 50K: 55.3 ±27.3 (dip)
- iter 60K: 72.1 ±8.0 (jump)
- iter 70K: 60.7 ±27.3 (dip)
- iter 80K: 77.5 ±1.2 (ep_len=1000)
- iter 90K: 77.6 ±7.4
- iter 99999: **79.4 ±6.2** (ep_len=977) ← best-checkpoint

**Full GDTExtra eval trajectory** (bottleneck=12):
- iter 10K: 14.3 ±19.2
- iter 20K: 73.1 ±1.7
- iter 30K: 66.9 ±15.0
- iter 40K: 72.0 ±12.3
- iter 50K: **78.4 ±1.2** (ep_len=1000) ← best-checkpoint
- iter 60K: 68.8 ±18.4
- iter 70K: 70.2 ±11.1
- iter 80K: 78.4 ±2.5 (ep_len=999) ← tied best
- iter 90K: 71.1 ±9.3
- iter 99999: 66.9 ±19.1

**Final best-checkpoint comparison**:

| arch | best-ckpt norm | best_iter | ep_len | Δ vs baseline 75.83 |
|---|---|---|---|---|
| GemmaDTFast s42 (baseline) | 75.83 | 20000 | — | — |
| GDTExtra s42 (NC3 capacity) | **78.38** | 80000 | 999 | **+2.55** |
| GAGT v2 s42 (advantage cond.) | **79.36** | 99999 | 977 | **+3.53** |

(Baseline doc: `docs/WALKER_BASELINES.md` regenerated at commit `e1a7a30`.)

**Hypothesis test outcomes**:
- **H1a PASS**: GAGT (79.36) > GemmaDTFast s42 baseline (75.83) by +3.53.
- **H1b PASS**: GAGT (79.36) ≥ 78 threshold.
- **H4 PASS**: GAGT (79.36) > GDTExtra (78.38) by +0.98 → advantage signal load-bearing **beyond** raw extra capacity.

**Story (revised, n=1)**: AGT-style advantage conditioning **does** stack on the borrowed-geometry substrate. The mid-training GAGT plateau ~60 was misleading; final-stage convergence brings GAGT to 79.4, edging out the matched-capacity NC3 control by +1.0. Both methods beat the frozen-Gemma+linear baseline by ~2.5-3.5 normalized points.

**Caveats**:
- n=1 (s42 only). Variance per eval ±6-27 norm points → confidence interval at one seed is wide.
- GAGT mid-training was below baseline; only the final-iter eval crossed the threshold. Best-checkpoint protocol (mandated by CLAUDE.md) saves the +3.5 lead. Final-iter alone would have shown 79.4 too — late-stage stable.
- H4 margin (+0.98) is within the noise (±6-7 std at iter 99999 for GAGT) — directionally suggestive, not statistically conclusive at n=1.

### Pending events (Round 2)

Queue script `scripts/walker2d_overnight_queue.sh` detected Round 1 completion at 2026-04-27T10:09:31Z. Auto-launched Round 2:
- `gagt2`: GAGT_walker2d_targadv500_s42 (target_advantage=500, lower)
- `gagt3`: GAGT_walker2d_targadv2500_s42 (target_advantage=2500, higher)

Round 2 ETA: ~14h from launch (concurrent on GPU). Done by ~01:00 next day.

Round 2 will tell us:
- If both 500 AND 2500 also reach 78+, AGT robust across hyperparams. Strongest result.
- If only 1500 (Round 1) hits 78+ and 500/2500 plateau lower, AGT needs lr-style hyperparam tuning. Weaker positive result.
- If neither 500 nor 2500 hits 78, Round 1 GAGT result was hyperparam-lucky single point.

### Round 3 contingency (deferred)

Default stop after Round 2 — open PR with n=1 results, recommend n=3 follow-up if Round 2 hyperparam-sweep robust.

### 2026-04-27 ~11:00 UTC — TERMINATED MID-ROUND-2 (scope mistake)

User clarified that the **intended** research direction was the **compression** sibling plan (`research/2026-04-26_walker2d_compression_plan.md`), not the stacking plan I executed. Stacking (this PR) addresses method-advance composition; compression addresses §12 limit 1 reviewer objection ("you smuggled 31B and called it borrowed"). Stacking does **not** address that.

Round 2 partial data captured (3 evals each) before termination:
- GAGT_targadv500: 67.3 → 57.6 → 73.0 (best at iter 30000)
- GAGT_targadv2500: 2.9 → 19.3 → 67.0 (best at iter 30000)

Both terminated at ~30K of 100K iters via `pkill -f src.train_d4rl` and `tmux kill-session -t {gagt2,gagt3,queue}`.

Compute spent on stacking direction: ~26 GPU-hours total. Sunk cost; closing this PR with full disclosure. Compression follow-up belongs in a separate PR.

See `docs/WALKER2D_STACK_RESULTS.md` for complete results + scope-mistake disclosure.
