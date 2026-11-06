# N6 state, 2026-11-06T17:30Z

**A4 is written, the dry run is green (`N6_DRYRUN_OK`, 117 checks), freeze 1b is tagged (`n6-freeze-1b` on `eba7035cb`), and L2 is
not launched: the head launches it after N13's S4 is on the GPUs.** L2 is now projected at 35.20 GPU-h center and 44.01 high
($78.86 / $98.57 at $2.24 per hour), 7.9 times A3's 4.47 GPU-h, because 1,024 eval windows multiply every edit's cost by 10.67
(`projection_L1.json`). §9.6's rule (high above 12 GPU-h) fires; A4 is the head's decision under it, and this cost is for the launch call.

| item | state |
|---|---|
| freeze 1, 1a, 1b | `n6-freeze-1` on `743d22324`; `n6-freeze-1a` on `e5c5f21f2`; `n6-freeze-1b` (tag object `4cc2251e0`) on `eba7035cb` (`eba7035cbfd874c433274f09b720ea0b4ff6989a`), 2026-11-06T17:28:17Z |
| L1-01, L1-02 | L1-01 DOES NOT COUNT (G-POLE at the old bar); L1-02 complete, banks in `banks/L1-02/` |
| A2, A3 | G-ZN, G-CACHE tolerances; the split 24 test / 21 freeze (spec §14) |
| A4 part 1 | G-RES passes when F_eps ≤ min(1e-6, q10 / 50); L1-02 preview passes at 50 (F_eps / bound 0.568), failed at 100 (1.136); set after the preview, said so; a floor at 0.05 × q10 fails (planted) |
| A4 part 2 | 1,024 eval windows (`n6.eval_windows(1024)`, 10,045–24,663, list sha256 `5822191…`); G-POWER at freeze 2 (τ_s ≤ 0.5 × median \|D_col\| over the freeze pairs, else UNDECIDED_NO_POWER, test half unread); positive control in layers 0, 4, …, 28, G-PC and G-DOSE at 6 of 8 (chance 0.145) |
| A4 consequences in the job | G-INST's E⁺ from its own pass over L1's 96 windows; the kept residual (34.4 GB) in host memory, chunks of 96 windows on the GPU; host memory asserted at start (≥ 40.0 GiB) |
| G-POWER room | L1 preview 1.42 at 96 windows (fails); 0.435 at 1,024 if \|D_col\| held (passes; optimistic) (`diag/L1-02/a4_preview.json`) |
| dry run | `N6_DRYRUN_OK` 117 checks, 0 failed (`offline_gate/dryrun_A4.log`); rerun on `eba7035cb` before the tag, CHECK lines identical |
| L2 inputs | `INPUT_SHA["L2"]`: `pairs_L2.json` `7e3a9948…` (only the eval set changed from A3's `2d206ffc…`), `e1_known.json` `79da230c…` |
| L2 manifest | `infra/aws_pg/steps/next_n6_L2.json`, job stop rule `--budget-min 3089`; hard kill `--budget-min 3433` |
| S3 | nothing uploaded for L2; `results/next_n6/inputs_L2/` and `L2-01/` not written |

## The L2 projection (`projection_L1.json`)

- 209 edits: 24 positive control (8 layers × col, rand, col_half), 2 positive-control probes (layers 0, 31), 180 pair edits (45 pairs ×
  early, late × col, rand), 2 pair probes, 1 zero edit.
- Seconds: edits 121,345 (FLOPs at L1-02's 29.01 TFLOP/s); window-dependent non-edit 4,290 (L1's 402 × 10.67); fixed 604; G-INST pass 113;
  host-device copies 384 (2,303 GB at an assumed 6 GB/s). **Center 35.20 GPU-h, high 44.01 GPU-h; $78.86 / $98.57; hard kill 3,433 min
  (57.2 h); job stop rule 3,089 min.**
- GPU peak per phase (GiB, projected at L1-02's measured): load_K1 13.94, K2 18.195, G_POLE 15.384, bf16_probes 16.664, cast 27.96, K3
  31.023, pass1 31.024, inst 31.024, pass2 31.024, progression ≤ 36.201 (38.9 GB of 48 GB). Host: 36.3 GiB of 64 GiB (g6e.2xlarge).
- Other eval-set sizes, same model and roster (center / high GPU-h; G-POWER preview ratio with \|D_col\| held, bar 0.5): 256 windows
  8.95 / 11.19 (0.87); 512 17.70 / 22.13 (0.615); 774 26.66 / 33.32 (0.500); 1,024 35.20 / 44.01 (0.435).

## Not verified (said plainly)

- The host-device copy rate (6 GB/s assumed); MemAvailable at start on the instance (the job asserts ≥ 40.0 GiB and stops in seconds if
  not); the chunked progression's GPU peak (projected ≤ 36.201 GiB; the job records it).
- Base pass 2's time (taken equal to pass 1) and the bf16 probe passes (FLOPs at 4 × the edit rate); both scale by 10.67.
- G-POWER at 1,024 windows: the 0.435 preview holds \|D_col\| at its noisy 96-window value; smaller true contrasts would raise the ratio.

## L2 launch (the head's; not run)

```
B=s3://pg-lineage-769063704696
P="--profile fuelos --region us-east-1"
# 1. both prefixes hold no object version and no delete marker
aws s3api list-object-versions --bucket pg-lineage-769063704696 --prefix results/next_n6/inputs_L2/ $P
aws s3api list-object-versions --bucket pg-lineage-769063704696 --prefix results/next_n6/L2-01/ $P
# 2. upload (from the worktree at n6-freeze-1b or a later commit with the same three files)
aws s3 cp studies/next/n6/pairs_L2.json $B/results/next_n6/inputs_L2/pairs_L2.json $P
aws s3 cp studies/next/n6/inputs/e1_known.json $B/results/next_n6/inputs_L2/e1_known.json $P
aws s3 cp infra/aws_pg/steps/next_n6_L2.json $B/results/next_n6/L2-01/steps.json $P
# 3. download back; sha256 must be 7e3a99480b3a2b939ca6eb0a8ae6fe43ee0e8bad22bee302c1a37ca1e4e1755b (pairs_L2.json) and
#    79da230cc099e6981dad1df00bee7c46dfd3b6e890cb9ca7e9a174937e27db61 (e1_known.json); steps.json byte-equal to next_n6_L2.json
# 4. launch: hard kill 3,433 min; the job's stop rule (in steps.json) 3,089 min
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 $B/results/next_n6/L2-01/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n6/L2-01 --budget-min 3433 --json --detach
```
The capacity rule (every 180 s for six tries, then every 600 s); watch `metrics.json`, `pipeline_status.json`, `STATUS` every 120 s.
First reads: G-SAME, K1, K2, G-POLE, `host_mem`, `w_eval` 1,024, `eval_windows_sha256` = `5822191…`, G-INST, `peak_mem_gib`, then
`measured.sec_per_edit_layer_unit` (projected about 34 s at 1,024 windows). After L2: freeze 2 reads G-POWER and G-RES before any test pair.
