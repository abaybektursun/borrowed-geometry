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

**Initial preliminary read** (subject to revision once 100K finishes):
- GDTExtra (extra capacity) wins at 78.4, BEATS Gemma-DT baseline (75.83) by +2.6.
- GAGT v2 (advantage signal) plateaus ~62, LOSES to baseline by ~13.
- H1a/H1b currently FAIL. H4 (NC3 < GAGT) currently FAIL.
- Story shape: extra trainable capacity on top of frozen Gemma helps. Advantage conditioning hurts (or fails to help).

### Pending events

- Round 1 wall-clock finish ETA: ~6h from 22:09 (i.e. ~04:09 the next morning).
- Queue auto-launches Round 2 immediately on Round 1 completion.
- Round 2 wall-clock finish ETA: ~14h after Round 1 completes (i.e. ~18:09 the next day).

### Round 3 contingency

If Round 2 also shows AGT plateau across all target_advantage values, AGT method is not stacking on this substrate. Decision per pre-reg §4: write null result, no further AGT runs.

If any target_advantage breaks 75+, that's evidence AGT can stack with right hyperparam. Consider Round 3 = n=1 → n=3 to confirm with seeds {1337, 2024}.

Default: stop after Round 2, finalize PR.
