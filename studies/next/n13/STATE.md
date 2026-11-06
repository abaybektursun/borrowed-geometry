# N13 state

Written 2026-11-06 by the ninth N13 executor (A25 to A28 in code; before the freeze-1 tag and the S3 launch). Replaces the
2026-11-06T03:50Z version of the eighth executor, which holds the single-launch table under the 35 GPU-h ceiling (`git show f55da49b6:studies/next/n13/STATE.md`).

**Roster: 2 run (R0, the smoke), 0 parked, the rest unrun.**
- Unrun: 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs, and R1.
- **Spent: 7.062 GPU-h. No study ceiling (A27).** 5.099 for attempts 1 to 8 plus 1.963 for attempt 9
  (`infra/aws_pg/operations/2026-11-05_next_n13_r0.md` §"Attempt 9 as run").
- **Open instances: none.** `i-05bc3bb26bd3188fd` (attempt 9) read `terminated` at about 03:28:11Z.
- Freeze 1: not yet tagged; the head authorized the tag on the commit that holds A19–A28.

## Where things stand

- **C = 16,384** (§2.3 as amended by A17, on RL problems 0–19; `studies/next/n13/r0/s2smoke-09/smoke_analysis.json`).
- **The smoke** (`studies/next/n13/r0/s2smoke-09/`; reading in `JOURNAL.md`, 2026-11-06 03:40Z): base 177 of 300 right under A26
  (153 as recorded on the instance), mean 2,896.6 output tokens, 33 at the cap, 7 empty; RL 131 of the 142 finished right.
- **The rate** is r_sat 236.6 output tokens per second (base smoke; A22, A24).
- **A23, A24** in code (eighth executor). **A25** (G-COMPLETE: n_generated ≥ 1 and a finish_reason; empty text counted as `n_empty`)
  and **A26** (the `Answer:` label inside one markdown emphasis pair) in code at `e897d9b53`; on the smoke, base 153 → 177 of 300,
  RL unchanged (`studies/next/n13/amendments/a26_rescore.json`).
- **A27** (the user, 2026-11-05 21:42 CST: "Remove the GPU limits."): no study ceiling; each launch's allowance is 1.3 × its
  projection, in the manifest and in `--budget-min`; the park order applies only to that allowance.
- **A28** (the head): S3 in two launches, S4 in four. `zero` and `id` read nothing of R1's output.
- `N13_DRYRUN_OK` 107 of 107 (`studies/next/n13/offline_gate/rerun_a27/`).

## Projection per launch (A24 `prefix`; rate 236.6; L_math 5,498.7; L_gsm 940 flagged; F 9.35 min per load; build 5 min per built arm)

Source: `studies/next/n13/r0/s2smoke-09/projection.json` → `launches`. Manifests in `infra/aws_pg/steps/`.

| launch | manifest | arms | projection, min | GPU-h | allowance, min |
|---|---|---|---|---|---|
| S3 | `n13_s3gate-01.json` | setup with stage 2, R1, base, rl (+GSM8K) | 675.8 | 11.26 | 879 |
| S3 | `n13_s3gate-02.json` | setup, zero, id (+GSM8K) | 610.8 | 10.18 | 794 |
| S4 | `n13_s4armsA1-01.json` | top_k1, mlp, top_k0.3, dare_k3, dare_k0.1, comp_k3, top_k1_B | 1,651.0 | 27.52 | 2,146 |
| S4 | `n13_s4armsA2-01.json` | dare_k1, top_k3, top_k0.1, dare_k0.3, comp_k1, rnd0_k1, dare_k1_d2 | 1,651.0 | 27.52 | 2,146 |
| S4 | `n13_s4armsB1-01.json` | rndE_k1, attn, rndT_k3, rndT_k0.3, rndT_k0.1, comp_k0.1, topF_k1 (conditional) | 1,651.0 | 27.52 | 2,146 |
| S4 | `n13_s4armsB2-01.json` | rndT_k1, rndE_k3, rndE_k0.3, rndE_k0.1, comp_k0.3, rndT_k1_d2 | 1,355.6 | 22.59 | 1,762 |

S3: 21.44 GPU-h, wall clock about 11.3 h (the longer launch). S4: 105.14 GPU-h, wall clock about 27.5 h. Cumulative 28.50 GPU-h
after S3, 133.65 after S4. S4 through P1 across the four launches: 21.03 GPU-h; through P2: 30.87 (`s4_by_priority_four_launches`).
The S4 manifests read `sets.json`, `controls.json` and `thresholds.json` from `s3://pg-lineage-769063704696/results/next_n13/<kind>-01/inputs/`;
they are regenerated after S3 if the projection inputs change. S4 is not launched: the head reads the S3 gate first.

## Open for the head

1. The S3 gate, when it lands.
2. Carried over: every S3 and S4 arm runs through vLLM's Transformers modeling backend (A21).

## Exact next action

Tag `n13-freeze-1`, record it in `N13_SPEC.md` §0, then launch `s3gate-01` and `s3gate-02` (the capacity rule of the head's brief).
