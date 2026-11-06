# N6 state, 2026-11-06T16:50Z

**A2 and A3 are written and the dry run is green (`N6_DRYRUN_OK`, 99 checks); freeze 1b is not tagged and L2 is not launched,
because G-RES has no clear fix and waits for the head (A4).** G-RES's preview on L1-02 fails by 1.14: F_eps 1.221e-8 against the bound
0.01 × q10 = 1.075e-8 (`diag/L1-02/g_res_preview.json`). It is not a two-path gate and no defect was found; the column edits are small.

| item | state |
|---|---|
| freeze 1, 1a | tags `n6-freeze-1` on `743d22324`; `n6-freeze-1a` on `e5c5f21f2` |
| L1-01, L1-02 | L1-01 DOES NOT COUNT (G-POLE at the old bar); L1-02 complete, banks in `banks/L1-02/` (0.654–0.665 GPU-h, $1.46–1.49 for both) |
| A2 (G-ZN, G-CACHE) | written: G-ZN \|ΔL\| ≤ 1.221e-7; G-CACHE \|mean\| ≤ 1.221e-7 and largest ≤ 1e-5 nats; failing inputs kept (first column edit; another window's residual); head input shapes recorded (spec §14 A2) |
| A3 (split) | written: test when the early neuron is even, freeze when odd, the 4 pairs with an L1 outcome kept in freeze: **24 test, 21 freeze** (not 28 / 17); `pairs_L2.json` sha256 `2d206ffc…` (spec §14 A3) |
| A4 (G-RES) | not written; the head decides (below) |
| dry run | `N6_DRYRUN_OK` 99 checks, 0 failed (`offline_gate/dryrun_A2A3.log`); the 83 earlier lines unchanged; `GATE_SIDES_OK` |
| L2 inputs prepared | `INPUT_SHA["L2"]` = `pairs_L2.json` `2d206ffc…`, `e1_known.json` `79da230c…`; `next_n6_L2.json` `--budget-min 392`; hard kill 436 min; projection 4.466 / 5.582 GPU-h (`projection_L1.json`) |
| S3 | nothing uploaded for L2; `results/next_n6/inputs_L2/` and `L2-01/` not written |

## A3: why 24 test pairs and not 28

Four of the 45 stage-2 pairs are L1 pairs with the same two poles and the same c, so their D_col is already banked: P003
(L03N6372− / L03N7574−), P008 (L22N7990− / L22N10231+), P025 (L15N10390− / L15N6531−), P039 (L30N6280+ / L30N7717−). All four have
even early neurons, so the swap alone puts them in the test half. Kept in freeze as the head ordered, the test half is 24. Room at 24:
Wilson at 0.5 [0.314, 0.686]; FLAT fires only at exactly 12 wins; SUPPORTED needs 17; REVERSED at most 7. H_adj: 16 concordant test
pairs (SUPPORTED 12, REVERSED at most 4, FLAT cannot fire). If the head wants 28 test pairs, the four seen pairs enter the test half.

## G-RES for the head (A4)

- **Definition** (spec §3.4; `n6.freeze`, `n6.verdict`). Passes when F_eps ≤ min(1e-6, 0.01 × q10). F_eps = the largest \|ΔL\| of the
  fp32 rounding probes (L2: four, on two pair poles and the positive controls of layers 0 and 31). q10 = `np.percentile` (linear) at
  10 of \|ΔL_col\| over both members' column edits of the freeze pairs (42 edits after A3). Read at freeze 2; a failure makes every
  label DOES NOT COUNT. Registered failing input: F_eps 5e-5 (dry run C).
- **Preview numbers** (`diag/L1-02/g_res_preview.json`, from `banks/L1-02/`). Ten column edits, \|ΔL\| 6.742e-7 to 9.763e-6 (median
  2.237e-6). q10 1.0753e-6; bound 1.0753e-8; F_eps 1.2211e-8 (P002_late_probe; P069_late_probe 5.65e-9). F_eps / bound 1.136. q10 /
  F_eps 88.1, against the 100 the rule needs.
- **Cause.** Not two paths: the probe and the zero edit run the same path; the zero edit's ΔL (the path offset) is −3.0e-11, 0.25 % of
  F_eps, and its largest per-token difference equals G-CACHE's 9.537e-7. The probe differs from the zero edit only by the
  add-and-subtract rounding, so F_eps is the fp32 floor on one path. The edits are small: the spec predicted a median \|ΔL_col\| of 1e-5
  to 1e-3 (§12) and F_eps ≤ 1e-8; L1 gave a median of 2.2e-6 and F_eps 1.22e-8.
- **A larger problem the preview shows: eval-set noise.** The window-bootstrap sd of D_col (`n6.boot_sd_win`, the per-pair input of
  τ_s) on the five L1 pairs is 3.5e-6 to 1.16e-5 (median 6.6e-6); \|D_col\| is 2.1e-6 to 6.0e-6; \|D_col\| / (2 sd) is 0.16 to 0.86, so
  none would count toward R. 9 of the 10 single column edits are within one bootstrap sd of zero. The five D_col are all negative (the
  early member cost less); these are freeze-side pairs, five of them, not a test.
- **Options.** (a) Keep G-RES and launch: G-RES will likely fail at freeze 2 (L2's F_eps is the largest of four probes, two of them on
  positive-control poles L1 did not probe), and every label would be DOES NOT COUNT, for 4.47–5.58 GPU-h. (b) Report G-RES rather than
  gate it, as a dated A4 said plainly to be set after this preview, with the failing input kept as a flag: the floor is 1/88 of the
  10th-percentile edit and about 1/540 of one pair's eval-set noise, and the verdict already counts \|D_col\| ≤ τ_eps as a tie. (c) Hold
  L2 and change the design for power (τ_s falls as one over the square root of the window count; halving it takes four times the
  windows and about four times the edit GPU-hours).
- **Proposal.** (b), with the head aware that R will likely stay below 0.5: FLAT will then not fire, and L2 reads SUPPORTED or REVERSED
  only if at least 17 or at most 7 of the 24 signs agree, otherwise UNDECIDED_NO_POWER. (c) if a FLAT answer is what the run must
  deliver.

## After the head's word (not run)

1. A4 as decided (code, dry run, spec §14); commit named files; tag `n6-freeze-1b`; record in spec §0.
2. Upload (`B=s3://pg-lineage-769063704696`; `inputs_L2/` and `L2-01/` checked empty first):
```
aws s3 cp studies/next/n6/pairs_L2.json $B/results/next_n6/inputs_L2/pairs_L2.json --profile fuelos --region us-east-1
aws s3 cp studies/next/n6/inputs/e1_known.json $B/results/next_n6/inputs_L2/e1_known.json --profile fuelos --region us-east-1
aws s3 cp infra/aws_pg/steps/next_n6_L2.json $B/results/next_n6/L2-01/steps.json --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 $B/results/next_n6/L2-01/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n6/L2-01 --budget-min 436 --json --detach
```
The capacity rule (every 180 s for six tries, then every 600 s); watch `metrics.json`, `pipeline_status.json`, `STATUS` every 120 s.
