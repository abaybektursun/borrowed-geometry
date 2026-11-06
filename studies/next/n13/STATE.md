# N13 state

Written 2026-11-06T18:30Z by the tenth N13 executor (S4 launching). It replaces the 2026-11-06T18:10Z version of the ninth executor
(`git show 9cf5e73c6:studies/next/n13/STATE.md`).

**Roster: 6 run (R0, R1, the smoke, `base`, `rl`, `zero`, `id`; the four gate arms each on MATH-500 and GSM8K), 0 parked, the rest
unrun.** S4 running: `s4armsA2-01` (7 arms); `s4armsA1-01`, `s4armsB1-01`, `s4armsB2-01` waiting for G-family vCPU.
- Unrun: 27 MATH-500 arm runs (26 unconditional, 1 conditional; J_floor(1 %) = 0.642 < 0.9, so `topF_k1` runs) and 7 GSM8K arm runs,
  all S4.
- **Spent: 26.044 GPU-h before S4. No study ceiling (A27).** S4 instance time accrues from 18:17:35Z (A2).
- **Open instances: `i-01d5767e8f71ced3f`** (`results/next_n13/s4armsA2-01`, g6e.4xlarge, us-east-1b, launched 18:17:35Z, reaper
  `at(2026-11-08T06:13:35)`).
- **Freeze 1: `n13-freeze-1`**, tagged 2026-11-06T04:00:49Z on `79e9a28e5` (A1–A28), on the head's authorization.
- **Freeze 2: `n13-freeze-2`**, tagged 2026-11-06T18:09:51Z on `ad8a3da39` (`studies/next/n13/thresholds.json`).
- **Freeze 1a: `n13-freeze-1a`**, tagged 2026-11-06T05:48:57Z on `b8ae07996` (freeze 1 plus A29, approved by the head).

## S4 (2026-11-06, tenth N13 executor)

- The head read the S3 gate and directed S4. Launched from `9cf5e73c6` (code equal to `n13-freeze-2`), tracked tree clean.
- Inputs in every prefix's `inputs/`, read back equal: `sets.json` `49a1065c…`, `thresholds.json` `60bf6d4e…` (= `n13-freeze-2`),
  `controls.json` `f98c30e4…` (`s3gate-03`). steps.json = the committed manifest in each prefix.
- `s4armsA2-01` runs (`i-01d5767e8f71ced3f`). A1, B1 and B2 retry with `--type g6e.2xlarge` only (the head, option 2) under its capacity rule (180 s for six tries, then 600 s, no
  time limit; `VcpuLimitExceeded` and `RequestLimitExceeded` retried; tries of the three loops at least 60 s apart). The G quota is
  32 vCPU, shared with the user's other agent (16 in use there); three S4 launches at a time is accepted by the head, and the fourth
  launches when a slot frees. Operations: `infra/aws_pg/operations/2026-11-06_next_n13_s4.md`.
- Blind protocol (§9.5): during S4 the executor reads samples and `metrics.json` status fields, not accuracies or arm comparisons.
- The head (received 18:35Z; `N13_SPEC.md` §9.4 S4 head's note): the n13 pip freeze of `s4armsA2-01` differs from S3's in three
  unpinned packages (click, jiter, typer) and stays as it is. Every arm's engine block and library versions are compared with
  S3's as it lands (`engine_check.py`); any difference is reported to the head at once and the instance keeps running; the head decides whether to terminate it; an arm with a differing engine does not count, whatever its output (the head, 18:37Z).
- Banking: each finished step is copied from S3 and its record written to `studies/next/n13/s4/<prefix>/<step>/` (`arm_record.json`:
  gates, G-COMPLETE recount, mask, DARE counts, rndE energy passes and `c_built`, hashes against R1 stage 6, cap hits, lengths, no
  accuracy). Files of 1 MB or more stay on S3 and are named with sha256 in `on_s3.json`.
- For S5: the R0 G-KNOWN record is `studies/next/n13/r0/s2setup-07/r0_known/metrics.json` (G-KNOWN 39.96, pass; failing input 1.12,
  fails).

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
they were not regenerated: S4 launched with the committed manifests (the head, after its read of the S3 gate).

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

## S3 close-out (2026-11-06 18:10Z): every gate passes

Inputs are the four gate banks on MATH-500 and GSM8K: `base`-A and `rl`-A from `s3gate-03`, `zero`-B from `s3gate-02`, `id`-B from
`s3gate-04`. `studies/next/n13/thresholds.json` is written by `freeze_thresholds.py --cap 16384 --pair pair1`; bank sha256 are in it.

**Laptop regrade** (`studies/next/n13/s3/regrade.py`, `regrade.json`). All 7,276 answers of the eight banks re-extract and re-grade to
their recorded mode, extracted string and score: 0 mismatches. Every recount equals its `metrics.json`.

| gate | value | bound | failing input | result |
|---|---|---|---|---|
| G-GRADER | 500/500, 24/24, 16/16, derangement 0.006 (each setup) | ≤ 0.016 | derangement as identity: fails | pass |
| G-TEMPLATE | 500/500 and 1,319/1,319 per arm, no BOS | — | `add_generation_prompt=False` differs | pass |
| G-INIT, G-PARTITION, PC-RANK, PC-ART, G-MASK | R1 (`s3gate-03`; `sets.json` = `s3gate-01`'s) | as registered | each fails | pass |
| G-HASH | `zero` = base and `id` = RL, every tensor (at build; R1 too) | — | neuron (0, 0) changed: fails | pass |
| G-COMPLETE (A25) | 8 banks, every index once, seeded, n_generated ≥ 1; `n_empty`: base 7 / 71, rl 0 / 0, zero 11 / 83, id 0 / 0 (MATH-500 / GSM8K) | — | one answer removed: fails | pass |
| G-GATE (MATH-500) | G = L − B = 92.0 − 57.2 = 34.8; G' = L' − B' = 91.2 − 55.4 = 35.8; McNemar (rl-A vs base-A) p = 1.1e-45 | G, G' ≥ 5√2σ = 13.60; p < 0.001 | (rl-A, id-B) as the pair: G 0.8, fails | pass |
| G-ID (MATH-500) | \|L − L'\| = 0.8; \|B − B'\| = 1.8 | ≤ 3√2σ = 8.16 | (base-A, rl-A) as identity: −34.8, fails | pass |
| S-BAND | L' = 91.2 | [81.5, 96.7] | id-B against deranged golds: 0.8, fails | pass |
| room | G = 34.8 | ≥ 2.5δ = 13.60 | — | pass |
| G-GATE-GSM | G = 92.34 − 63.61 = 28.73; G' = 92.04 − 64.22 = 27.82; p = 2.9e-82 | ≥ 5√2σ_gsm = 8.73 | (rl-A, id-B): 0.30, fails | pass |
| G-ID (GSM8K) | \|L − L'\| = 0.30; \|B − B'\| = 0.61 | ≤ 5.24 | (base-A, rl-A): fails | pass |

**Frozen numbers (MATH-500, points):**
- σ_base 1.924 and σ_rl 0.693, so σ = 1.924 and δ = 2√2σ = 5.441;
- B 57.2, L 92.0, G 34.8; B' 55.4, L' 91.2, G' 35.8;
- H = B + G/2 = 74.6; Q = B + G/4 = 65.9;
- C = 16,384.

**GSM8K:** σ 1.234, δ 3.491, B 63.61, L 92.34, G 28.73, H 77.98, Q 70.79. No ceiling or floor stamp: L < 98 and B > 2.

**Same engine on every launch (A28).** Every launch ran vLLM 0.32.0 with max_num_seqs 128, 12,817 GPU blocks, max_num_batched_tokens
2,048, FLASH_ATTN and the FlashInfer sampler off. The n13 pip freezes of `s3gate-01` to `-04` are equal line for line.

**One right and one wrong per arm (MATH-500, from `samples.jsonl`):**
- `base`: problem 0, extracted `(3, π/2)` in mode answer_line (A26), right, answer probability 0.397. Problem 2, boxed `-1` against
  gold `\frac{14}{3}`, wrong, probability 0.995.
- `rl`: problem 0, `(3, \frac{\pi}{2})`, right, 0.450. Problem 9, cut at the 16,384 cap, no answer, wrong.
- `zero`: problem 1, `p - q`, right, 1.000. Problem 0, no answer (mode none), wrong.
- `id`: problem 0, `\left(3, \frac{\pi}{2}\right)`, right, 0.375. Problem 9, boxed `2` against gold `4`, wrong, 1.000.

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

1. Carried over: every S3 and S4 arm runs through vLLM's Transformers modeling backend (A21).

## Exact next action

Keep the A1, B1 and B2 launch loops running; on each launch check the instance and its code tarball and start its watch. As steps land,
bank them, write `arm_record.json`, open the first finished `samples.jsonl` of each instance and record (a), (b), (c) in the journal.
After the last S4 step: S5 (`verdict_n13.py` once on one banks tree holding every arm and benchmark once).

## Resume steps

- Launch loops: `$SP/s4launch/launch_s4c.sh <prefix> <budget min> $SP/s4launch/<prefix>.log <next try number>` ($SP is this session's
  scratchpad); the logs in `$SP/s4launch/` hold every try. Budgets: A1, A2, B1 2146; B2 1762.
- Watch: `python3 -I $SP/s4launch/watch_s4.py <log> <max polls> <prefix> <instance id>`.
- The tools are also in `studies/next/n13/s4/tools/`. Engine check at each engine load: `python3 -I $SP/s4tools/engine_check.py <prefix> <step>` (the head's rule: any difference is reported to the head at once and the instance keeps running; the head decides whether to terminate it; an arm with a differing engine does not count, whatever its output).
- Bank: `python3 -I $SP/s4tools/bank_s4.py <prefix> <step>`; record: `PYTHONPATH=<worktree> $SP/n13_venv/bin/python
  $SP/s4tools/arm_record.py <prefix> <step>`.
