# N13 state

Written 2026-11-06T05:50Z by the ninth N13 executor (S3 launched; `s3gate-01` stopped in R1; A29 proposed, in code). Replaces the
2026-11-06T03:50Z version of the eighth executor, which holds the single-launch table under the 35 GPU-h ceiling (`git show f55da49b6:studies/next/n13/STATE.md`).

**Roster: 2 run (R0, the smoke), 1 running (`zero`), 0 parked, the rest unrun.** R1 failed in stage 6 (A29).
- Unrun: 30 MATH-500 arm runs (29 unconditional, 1 conditional), 10 GSM8K arm runs, and R1 (to rerun).
- **Spent: 8.631 GPU-h, plus `s3gate-02` while it runs. No study ceiling (A27).** 7.062 before S3, plus 1.569 for `s3gate-01`
  (`infra/aws_pg/operations/2026-11-05_next_n13_r0.md` §"S3 as run so far").
- **Open instances: 1.**
  - `i-02a1d57859ff38ea5`, `results/next_n13/s3gate-02` (setup, zero, id), launched 04:07:54Z, budget 794 min, reaper
    `at(2026-11-06T17:31:54)`. `zero` is running (335 of 500 MATH-500 answers at 05:35Z). `id` is predicted to fail at its build
    (A29, pre-A29 code).
  - `i-0f87b6f6fad1ff3aa` (`s3gate-01`) read `terminated` at 05:41:56Z.
- **Freeze 1: `n13-freeze-1`**, tagged 2026-11-06T04:00:49Z on `79e9a28e5` (A1–A28), on the head's authorization.
- **Freeze 1a: `n13-freeze-1a`**, tagged 2026-11-06T05:48:57Z on `b8ae07996` (freeze 1 plus A29, approved by the head).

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

## `s3gate-01` (R1 stopped in stage 6)

- Setup passed: G-GRADER, G-INIT (a) and G-TEMPLATE. R1 stages 1–5 passed:
  - G-PARTITION;
  - G-INIT (b): unchanged MLP share 0.5626 for base `main` against 0.0055 for stage 2, difference 0.557 against the margin 0.10;
  - PC-RANK: recovery 1.0, failing input 0.0;
  - PC-ART: P+ SUPPORTED, P− REFUTED.
- `sets.json` was written. Stage 6 (arm hashes) stopped on `id`: the c = 1 builder check meets inexact Δ entries. R1 counts 152 in
  the MLP, 144 in attention and 17 in the embedding. The arms themselves are bit copies and were never wrong. Proposed fix A29.
- A20 block profile (`r1_rank/weight_stats.json` → `block_profile`): flat. MLP ‖Δθ‖/‖θ_b‖ is 0.00223 to 0.00238 per block (max/min
  1.065); attention is 0.00242 to 0.00296 (max/min 1.22), highest in block 0 and blocks 28–31.
- Banked in `studies/next/n13/s3/s3gate-01/`. `ranking.npz` stays on S3.
- **Block-window arms retired.** The block-window transplant arms of `12_SHAPING_NOTE.md` §4 item 7 were conditional on a
  block peak in A20. The profile is flat (MLP max/min 1.065, attention 1.22), so they do not run.

## Open for the head

1. **A29** (`N13_SPEC.md` §"Amendments after freeze 1"): approve the builder-check fix, which is in code at the commit that adds this
   line (proposed; `n13-freeze-1` still points at `79e9a28e5`), with `N13_DRYRUN_OK` 108 of 108; then a relaunch. Proposed relaunch: `s3gate-03` = setup with stage 2, R1, base, rl
   (the `s3gate-01` manifest, allowance unchanged at 879 min), and `s3gate-04` = setup, id, if `s3gate-02` fails at `id` as
   predicted. `zero`'s banks from `s3gate-02` stand: `zero` needs no R1 output, and its build is unchanged by A29.
2. R1 stages 1–5 took about 75 min, the spec's allowance. Stage 6 builds 29 arms in memory at about 1.5 min each, about 45 min more.
   That is within `s3gate-01`'s 879 min allowance (projection 675.8 min).
3. Carried over: every S3 and S4 arm runs through vLLM's Transformers modeling backend (A21).

## Exact next action

Wait for the head on A29. Meanwhile, watch `s3gate-02` every 120 s (`out/pipeline_status.json`, `out/zero/zero/{math500,gsm8k}/metrics.json`,
`STATUS`; never `job.log`). When it ends: copy `job.log` once, bank `zero`'s banks and the `id` failure, and record the cost.
No relaunch without the head. Do not launch S4.
