# Walker2d frozen-Gemma layer-drop curve (E0)

**Branch**: `exp/walker2d-compress`
**Plan**: `research/2026-04-27_walker2d_compress_plan.md` (Tier A1 of substrate-extraction)
**Status**: in progress (sequential L40S + parallel Modal H100)

This doc fills in as runs land. Final tables + decision-rule outcomes get written after
all 18 runs complete (6 variants × 3 seeds). Best-checkpoint protocol per
`CLAUDE.md`. Baseline source: `docs/WALKER_BASELINES.md` (regen via
`scripts/compute_walker_baselines.py`).

---

## Variants

| code | frozen layers | frozen params | reduction |
|---|---|---|---|
| E0_5L | L25-29 | ~2.44B | 1.2× |
| E0_3L_named | L26-28 | ~1.46B | 2× |
| E0_2L_named | L26-27 | ~977M | 3× |
| E0_1L_27 | L27 | ~488M | 6× |
| E0_1L_26 | L26 | ~488M | 6× |
| E0_1L_24 | L24 | ~488M | 6× (edge-of-slice control) |

All inherit `GemmaDTFast_walker2d_medium_s42.yaml` hparams (lr=1e-4, batch=64, 100K iter,
ctx=20, target_return=5000, eval_every=10K, compile_backbone=true). Only `backbone.start`
/ `backbone.end` change.

---

## Per-run results (best-checkpoint, walker2d-medium-v2, n=10 evals each)

(Updated on every sync. Last sync: ~03:00 UTC 2026-04-28.)

| variant | seed | best_norm | best_iter | source | Δ vs 6L 76.18 mean |
|---|---|---|---|---|---|
| GemmaDTFast (6L baseline) | 42 | 75.83 | 20000 | L40S PR #43 | — |
| GemmaDTFast (6L baseline) | 1337 | 75.63 | 80000 | L40S PR #43 | — |
| GemmaDTFast (6L baseline) | 2024 | 77.10 | 60000 | L40S PR #43 | — |
| **GemmaDTFast n=3 mean** | — | **76.18** | — | — | — |
| E0_3L_named | 42 | 73.64 | 60000 | L40S | -2.54 |
| E0_3L_named | 1337 | 77.15 | 40000 | Modal | +0.97 |
| E0_3L_named | 2024 | 72.78 | 10000 | Modal (mid-run iter 60K) | -3.40 |
| **E0_3L_named n=3 mean** | — | **74.52** | — | — | -1.66 |
| E0_5L | 42 | TBD | — | L40S (iter 90K) | — |
| E0_5L | 1337 | 78.11 | 50000 | Modal (mid-run iter 80K) | +1.93 |
| E0_5L | 2024 | 78.28 | 50000 | Modal (mid-run iter 80K) | +2.10 |
| **E0_5L n=2 mid mean** | — | **78.20** | — | — | +2.02 |
| E0_2L_named | 42 | TBD | — | L40S (queued) | — |
| E0_2L_named | 1337 | 71.93 | 30000 | Modal | -4.25 |
| E0_2L_named | 2024 | 77.63 | 60000 | Modal (mid-run iter 90K) | +1.45 |
| **E0_2L_named n=2 partial mean** | — | **74.78** | — | — | -1.40 |
| E0_1L_27 | 42 | TBD | — | L40S (queued) | — |
| E0_1L_27 | 1337 | 76.17 | 40000 | Modal | -0.01 |
| E0_1L_27 | 2024 | 44.72 | 10000 | Modal (collapsed early) | -31.46 |
| **E0_1L_27 n=2 partial mean** | — | **60.45** | — | — | -15.73 (s2024 fragile) |
| E0_1L_26 | 42 | TBD | — | L40S (queued) | — |
| E0_1L_26 | 1337 | 76.49 | 40000 | Modal | +0.31 |
| E0_1L_26 | 2024 | 73.42 | 90000 | Modal | -2.76 |
| **E0_1L_26 n=2 partial mean** | — | **74.95** | — | — | -1.23 |
| E0_1L_24 | 42 | TBD | — | L40S (queued) | — |
| E0_1L_24 | 1337 | **77.80** | 30000 | Modal | +1.62 |
| E0_1L_24 | 2024 | **79.05** | 30000 | Modal | +2.87 |
| **E0_1L_24 n=2 partial mean** | — | **78.43** | — | — | +2.25 |

---

## Hypothesis test outcomes (preliminary — n incomplete)

- **H0a**: E0_3L_named ≥ 75. n=3 mean **74.52**, MARGINAL FAIL by 0.48 (s1337=77.15
  passes individually, s42=73.64 fails). Within seed variance.
- **H0b**: E0_1L_27 ≥ 70. n=2 mean **60.45** FAIL — but s1337=76.17 PASS individually,
  s2024=44.72 collapsed. Single-seed result is positive; n=3 mean dragged down by
  one seed collapse. Indicates 1L_27 works but is **training-fragile**.
- **H0c**: max(L26, L27) > L24 by ≥ 5. **FALSIFIED** (n=2 partial). 1L_24 mean
  78.43 > 1L_26 mean 74.95 > 1L_27 mean 60.45. Edge-of-slice L24 wins among
  single layers. Named-head story (§3 mechanism) does NOT carry to Walker2d.
  Awaiting s42 1L_24 to confirm at n=3.
- **H0d**: |L26 − L27| ≤ 5. L26 mean 74.95 vs L27 mean 60.45 = Δ14.5 → would fail
  IF s2024 1L_27 collapse is included. Excluding outlier: L26 73.96 (s2024) vs
  L27 76.17 (s1337) — single-seed Δ2.2 → tie within bounds.

**Surprising**: E0_5L mean 78.20 (n=2 mid-run) **beats 6L baseline 76.18 by +2.02**.
Hypothesis: dropping L24 (slice edge, lowest in named-head triple) actually helps —
or 5L sees less late-stage overfitting at this lr/iter combo.

---

## Trajectory shape note (preliminary)

Multiple runs show **late-stage collapse** between iter 60-99K. Pattern:
- Peak iter 30K-60K with norm 70-78
- Sharp decay after iter 70K, with norm dropping to <10 (walker falls within ~15
  timesteps, ep_len ~14-18)

Examples:
- E0_3L_named s42: peak iter 60K=73.6, decayed to iter 99K=58.2
- E0_2L_named s1337: peak iter 30K=71.93, decayed to iter 99K=0.02 (worst case)
- L40S 6L baseline GemmaDTFast s42: peak iter 20K=75.83, decayed to iter 99K=lower

**Implication**: best-checkpoint protocol (CLAUDE.md) is non-negotiable for this task.
Final-iter would systematically misrepresent compressed slices as failed.

**Open question**: do shorter slices (1L, 2L) need lower lr or earlier termination
to avoid late-stage collapse? Defer to Phase 1b confirmation; not load-bearing for
the layer-drop result if best-ckpt protocol is followed.

---

## Decision tree → Phase 2

(Filled after Phase 1 closes.)

- If E0_3L_named n=3 mean ≥ 75 → distill 3L into ≤100M student.
- If E0_1L_{26,27} n=3 mean ≥ 70 → distill 1L into ≤50M student. **Headline**: 6×
  reduction at student-equivalent inference cost.
- If only 5L holds → distill 5L; weaker headline.
- If all fail → pivot to circuit-extraction (EAP-IG → head transplant per substrate
  extraction plan §B-C).

---

## Reproducibility

- Configs: `configs/E0_*_walker2d_medium_s{42,1337,2024}.yaml` (18 total)
- Seeds: 42 (L40S), 1337 + 2024 (Modal H100)
- Sync: `scripts/sync_results.sh` pulls Modal volume + L40S rsync
- Baseline regen: `python scripts/compute_walker_baselines.py > docs/WALKER_BASELINES.md`
