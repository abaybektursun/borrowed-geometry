# N13 state

Written 2026-11-06T11:00Z by the ninth N13 executor (R1 reproduced at `s3gate-03`; `base` running there; `id` running at `s3gate-04`). It replaces the 2026-11-06T03:50Z version of the eighth executor, which holds the single-launch table under
the 35 GPU-h ceiling (`git show f55da49b6:studies/next/n13/STATE.md`).

**Roster: 5 run (R0, R1, the smoke, `zero` and `id` on MATH-500 and GSM8K), 1 running (`base`, then `rl`), 0 parked, the rest
unrun.**
- Unrun: 28 MATH-500 arm runs (27 unconditional, 1 conditional), 8 GSM8K arm runs.
- **Spent: 16.226 GPU-h, plus `s3gate-03` while it runs. No study ceiling (A27).** 7.062 before S3, 1.569 for `s3gate-01`, 3.321 for
  `s3gate-02`, 4.274 for `s3gate-04` (`infra/aws_pg/operations/2026-11-05_next_n13_r0.md` §"S3 as run so far").
- **Open instances: 1.**
  - `i-024d55ad5aef03233`, `results/next_n13/s3gate-03` (setup with stage 2, R1, base, rl), launched 08:19:32Z, budget 946 min, reaper
    `at(2026-11-07T00:15:33)`.
  - `s3gate-01`, `s3gate-02` and `s3gate-04` are terminated.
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

## `s3gate-03` R1 (done 10:53Z)

- `sets.json` reproduces `s3gate-01`'s bit for bit (sha256 `49a1065c…`); so do `weight_stats.json` and `ranking.npz`
  (`studies/next/n13/s3/s3gate-03/r1_rank/reproduce_s3gate01.json`).
- R1's gates pass, each with its failing input failing: G-PARTITION, G-INIT, PC-RANK 1.0, PC-ART, G-HASH (zero, id), G-MASK (20 arms).
  The DARE kept counts are within tolerance.
- R1 took 145.1 min. The stage-2 deletion left base `main`.
- **Flag → A30** (the head; in code, `N13_DRYRUN_OK` 110 of 110): the `rndE` arms realized 0.70 to 0.82 of their intended energy.
  From freeze 2 on they use stochastic bf16 rounding plus at most three c adjustments to land within 5 %. Only the `rndE` arm
  hashes change. rndT realizes 1.0000 to 1.0011 of E(S_k) (reported).

## `s3gate-04` (`id` banked)

- `id`: MATH-500 500 of 500 answers, GSM8K 1,319 of 1,319. G-COMPLETE passes on both (`n_empty` 0). G-HASH passed at the build (A29
  code) and its failing input fails. The damage screen did not fire. Banked in `studies/next/n13/s3/s3gate-04/`.

## `s3gate-02` (`zero` banked; `id` failed as A29 predicted)

- `zero`: MATH-500 500 of 500 answers and GSM8K 1,319 of 1,319. G-COMPLETE passes on both (A25; `n_empty` 11 and 83). G-HASH
  passed at the build, and its failing input fails. G-TEMPLATE passed. The damage screen did not fire. Status `done`.
- `id` stopped in its build with the pre-A29 AssertionError, as predicted. That is A29's prediction holding.
- `zero`'s MATH-500 mean output was 3,280.6 tokens and GSM8K 571.5, both shorter than the projection's 5,498.7 and 940.
- The n13 pip freeze equals `s3gate-01`'s and attempt 9's.
- Banked in `studies/next/n13/s3/s3gate-02/`. The two `generations.jsonl` files stay on S3; their sha256 are in the operations note.

## Open for the head

1. `s3gate-03` launched at 08:19:32Z. Its R1 must reproduce `sets.json` sha256 `49a1065c…`.
2. Carried over: every S3 and S4 arm runs through vLLM's Transformers modeling backend (A21).

## Exact next action

- Watch `s3gate-03` and `s3gate-04` every 120 s: `out/pipeline_status.json`, the running step's `metrics.json`,
  `STATUS`; never `job.log`.
- When `s3gate-03`'s R1 lands: compare `sets.json` with `s3gate-01`'s, sha256 `49a1065c…`. A difference stops S3 and goes to the head.
- When base, rl and id land: run the S3 close-out (G-HASH, G-COMPLETE, G-GATE, G-ID, S-BAND, G-GATE-GSM, `freeze_thresholds.py`),
  commit `thresholds.json` and tag `n13-freeze-2`.
- No S4.
