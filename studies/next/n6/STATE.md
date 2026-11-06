# N6 state, 2026-11-06T16:30Z

**L1-02 completed and its banks are in; stage 2 kept 45 pairs (28 freeze, 17 test), balanced; L2 is not launched and waits
for the head.** Three things need the head's decision before freeze 1b: G-ZN and G-CACHE failed their bitwise bar by fp32
rounding (`diag/L1-02/record.md`); at 17 test pairs the FLAT label has no room (Wilson at p = 0.5 is [0.285, 0.715], outside
[0.30, 0.70]); a preview of G-RES on the ten L1 column edits fails by a factor 1.14.

| item | state |
|---|---|
| freeze 1 | tag `n6-freeze-1` (tag object `9f9c3b040`) on `743d22324`, 2026-11-06T15:13:49Z |
| L1-01 | `i-075cff985f3d39f3e`; stopped at G-POLE (0.01506 against 0.01), DOES NOT COUNT (`diag/L1-01/cause.md`); 0.176–0.179 GPU-h, $0.39–0.40 |
| amendment A1 | commit `e5c5f21f2`: G-POLE tolerance 0.05; `g_pole.npz`; `measured.peak_mem_gib`; stage-2 file `pairs_L2.json`; the two-path rule (`N6_OFFLINE_GATE.md` §6); dry run `N6_DRYRUN_OK` 83 checks |
| freeze 1a | tag `n6-freeze-1a` (tag object `ba2674cc5`) on `e5c5f21f2`, 2026-11-06T15:48:33Z |
| L1-02 | `i-04e9ceb7f4c8973f2`, g6e.2xlarge, us-east-1d; 15:50:41Z to `shutting-down` between 16:19:20Z and 16:19:51Z: 0.478–0.486 GPU-h, $1.07–1.09; exit 0, 13 of 13 edits |
| L1-02 gates | G_SAME, G_REV, K1 (0.6742177606), K2 (2.675372037760417), G_POLE (0.01506 ≤ 0.05), G_FP32, K3 (2.675162), G_ID (0.0), G_EPS (1.22e-8 ≤ 1e-6), G_NORM, G_SAMPLES pass; **G_ZN, G_CACHE fail** (−3.0e-11; 9.5e-7) |
| measured | fp32 rate 29.0 TFLOP/s on the edits, 24.8 on pass 1; 3.20 s per edit-layer unit; peak memory 36.2 GiB (progression), no step above 48 GB |
| banks | `banks/L1-02/{colnorms.npy, energies.npy, g_pole.npz, metrics.json, edits.jsonl, samples/raw_examples.jsonl}` |
| raw examples | `samples/raw_examples_L1.{json,md}` (ten column edits; ΔL −4.9e-6 to +9.8e-6 nats per token) |
| stage 2 | `pairs_L2.json` (sha256 `466278270944e73f831f6bee6fbdb23f0e7503e7d7cda2ae7266c81f04603849`): 45 pairs in 25 layers; calipers ln max\|a\| 0.10, ln density 0.50, ln ‖w‖ 0.10, ln E⁺ 0.25; record `stage2_check.json` |
| L2 projection | `projection_L1.json`: 281 edits, center 4.466 GPU-h, high 5.582 GPU-h ($10.00–12.50 at $2.24); hard kill 436 min; job `--budget-min` 392 |

## Decisions for the head before freeze 1b

1. **G-ZN and G-CACHE.** They compare the progression (head applied per window) with the model's forward (head applied to a batch
   of 4) at a bitwise bar, and failed on the GPU by fp32 rounding. L2 runs the same code, so they would fail again and every L2
   label would be DOES NOT COUNT (§4). Options (none applied): a tolerance frozen from L1-02's values; the base pass on the
   progression's path; report rather than gate.
2. **Room at 17 test pairs.** SUPPORTED needs 13 of 17 wins, REVERSED at most 4; FLAT cannot fire at any count (§6.3 keeps the
   band). H_adj has 12 concordant test pairs (SUPPORTED needs 10).
3. **G-RES preview.** F_eps 1.221e-8 against 0.01 × the 10th percentile of \|ΔL_col\| on the ten L1 edits, 1.075e-8.
4. ρ_pair(age, ln ‖w‖) is +0.111 on the stage-2 set; the registered rule bounds ρ_pair on ln max\|a\| and ln density only and SMD
   on all four (ln ‖w‖ SMD +0.061), so the set is balanced by the rule.

## L2 commands (not run; on the head's word, after freeze 1b)

Freeze 1b (laptop), as spec §9.5 S3 writes it:
1. `infra/aws_pg/jobs/n6_edit.py`: `INPUT_SHA["L2"] = {"pairs_L2.json": "466278270944e73f831f6bee6fbdb23f0e7503e7d7cda2ae7266c81f04603849",
   "e1_known.json": "79da230cc099e6981dad1df00bee7c46dfd3b6e890cb9ca7e9a174937e27db61"}`.
2. `infra/aws_pg/steps/next_n6_L2.json`: `--budget-min 392` (now 511).
3. Any amendment the head decides on items 1–3; the dry run (`N6_DRYRUN_OK`); commit; tag `n6-freeze-1b`; record in spec §0.

Upload and launch (`B=s3://pg-lineage-769063704696`; `results/next_n6/inputs_L2/` and `L2-01/` checked empty first):
```
aws s3 cp studies/next/n6/pairs_L2.json $B/results/next_n6/inputs_L2/pairs_L2.json --profile fuelos --region us-east-1
aws s3 cp studies/next/n6/inputs/e1_known.json $B/results/next_n6/inputs_L2/e1_known.json --profile fuelos --region us-east-1
aws s3 cp infra/aws_pg/steps/next_n6_L2.json $B/results/next_n6/L2-01/steps.json --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 $B/results/next_n6/L2-01/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n6/L2-01 --budget-min 436 --json --detach
```
The capacity rule as for L1 (every 180 s for six tries, then every 600 s); watch `metrics.json`, `pipeline_status.json`, `STATUS`
every 120 s.
