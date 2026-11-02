# REALIZEDNULL — handoff (end of S1c, 2026-11-01)

roster 12: run 0 · unrun 12 · parked 0

## State

- **Branch:** `science/realizednull` in the worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- **Freeze:** tag `realizednull-freeze-v1.0` = `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a`, 2026-11-02T01:37:28Z. SPEC's title,
  §0 status row and freeze row now say so.
- **Code commit (S1c):** `1d843e236fa8cbe79239975d8dd6b843e9a8a273`. It contains:
  - N5 `scripts/realizednull_analyze.py`;
  - N6 `scripts/realizednull_figures.py`;
  - `scripts/test_realizednull_scripts.py`;
  - SPEC §0 freeze cells and §0.4 P4–P6;
  - the S1c journal entry.

  The S1a code commit is `09f02c4b5` (N1, N2, N4).
- **Job branch:** N3 is on `science/realizednull-job` (worktree `../interp_research-realizednull-job`, head `ca1a7d60b`,
  code `1c213743f`). It is **not merged** into this branch yet. That merge is the closing session's first step.
- **Open jobs:** none. No instance was launched and nothing was downloaded in S1c.
- **Tests** (system `python3`, pytest 9.0.3):
  `python3 -m pytest infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q`
  gives **141 passed in 256 s**:
  - 111 core;
  - 23 gutenberg;
  - 7 scripts.

  `test_synthetic_all_reaches_every_label` alone runs every synthetic case and takes about 4.5 minutes.
- **Dry run:** `python3 scripts/realizednull_analyze.py --synthetic all` (about 4.5 minutes) has 63 of 63 cases `ok`.
  Its table is below.
- **Done in §9.3:** steps 1–3, and items N1, N2, N4, N5, N6 of step 4. N3 is written on the job branch.
- **Not started:** step 5 with N3 merged, then step 6 (stamp and smoke R1).

## Exact next command (closing session)

```
cd /Users/abaybektursun/projects/interp_research-realizednull && \
  git merge --no-ff science/realizednull-job -m "realizednull: merge N3 job (S1d)" && \
  python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py \
    infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q && \
  python3 scripts/realizednull_analyze.py --synthetic all && \
  grep -n "# N1:" infra/aws_pg/jobs/realizednull_pg1.py && \
  grep -n "try:\|except" infra/aws_pg/jobs/realizednull_pg1.py scripts/realizednull_analyze.py \
    scripts/realizednull_figures.py; echo "grep exit $? (1 = no try/except)"
```

Expected results:
- 161 passed: 20 job, 111 core, 23 gutenberg and 7 scripts.
- Every synthetic row `ok`.
- 13 `# N1:` lines.
- grep exit 1.

The job branch changed only `infra/aws_pg/jobs/*` and `HANDOFF_job.md` after its N1 merge. This branch changed
`scripts/*`, `SPEC.md`, `JOURNAL.md` and `HANDOFF.md`. No conflict is expected.

That command is §9.3 step 5's gate. Its parts:
- every §6.4 branch is reached;
- every §6.1 failing input fails;
- synthetic samples hold a right and a wrong token;
- N3's `test_no_confirm_stat_in_job_outputs` passes.

Then §9.3 step 6: stamp and launch the smoke R1.

## Synthetic branch table (`--synthetic all`, S1c)

| case | gate | gate is | label reached | notes |
|---|---|---|---|---|
| RUN-DOES-NOT-COUNT | G-ENV | fails | RUN-DOES-NOT-COUNT (G-ENV) | — |
| E-DOES-NOT-COUNT | G-DRAWS:E | fails | E-DOES-NOT-COUNT (G-DRAWS:E) | — |
| H0-WINDOWS | — | — | H0-WINDOWS | — |
| INCONCLUSIVE-E | — | — | INCONCLUSIVE-E | — |
| UNDERPOWERED-E | — | — | UNDERPOWERED-E | — |
| M-DOES-NOT-COUNT | G-MEANPOS | fails | CONTROL-RULE | M-DOES-NOT-COUNT (G-MEANPOS), T-QUANTITY |
| H0-MEAN (θ_M) | — | — | H0-MEAN | — |
| H0-MEAN (Δ_M) | G-MDENOM | fires | H0-MEAN | — |
| INCONCLUSIVE-M (Δ_M) | G-MDENOM | fires | CONTROL-RULE | INCONCLUSIVE-M, T-QUANTITY |
| INCONCLUSIVE-M (θ_M) | — | — | CONTROL-RULE | INCONCLUSIVE-M, T-QUANTITY |
| UNDERPOWERED-M | — | — | CONTROL-RULE | UNDERPOWERED-M, T-QUANTITY |
| RT-DOES-NOT-COUNT | G-REACH:rt | fails | RT-DOES-NOT-COUNT (G-REACH:rt, G-DRAWS:R) | — |
| DOSE-DOES-NOT-COUNT | G-REACH:rthalf, rt2x | fail | CONTROL-RULE | DOSE-DOES-NOT-COUNT, T-QUANTITY |
| CONTROL-RULE | — | — | CONTROL-RULE | T-QUANTITY |
| LOW-POWER | — | — | CONTROL-RULE | LOW-POWER, T-QUANTITY |
| INCONCLUSIVE-R (RULE-MISCALIBRATED) | G-PSEUDO | fails | INCONCLUSIVE-R (RULE-MISCALIBRATED) | — |
| BEYOND-CHEAPER | — | — | BEYOND-CHEAPER | — |
| BEYOND-COSTLIER | — | — | BEYOND-COSTLIER | — |
| UNDERPOWERED-R (H2-UNREACHABLE) | — | — | UNDERPOWERED-R (H2-UNREACHABLE) | — |
| BEYOND-WITHIN-SPREAD | — | — | BEYOND-WITHIN-SPREAD | — |
| UNDERPOWERED-R (H1-POWER) | — | — | UNDERPOWERED-R (H1-POWER) | — |
| INCONCLUSIVE-R | — | — | INCONCLUSIVE-R | — |
| T-DOES-NOT-COUNT | G-REACH:emt | fails | CONTROL-RULE | T-DOES-NOT-COUNT (G-REACH:emt, G-DRAWS:T) |
| T-QUANTITY | — | — | CONTROL-RULE | T-QUANTITY |
| T-CHEAPER | — | — | CONTROL-RULE | T-CHEAPER |
| T-POSITIONS-OR-SCHEME | — | — | CONTROL-RULE | T-POSITIONS-OR-SCHEME |
| T-INCONCLUSIVE | — | — | CONTROL-RULE | T-INCONCLUSIVE |
| T-UNDERPOWERED | — | — | CONTROL-RULE | T-UNDERPOWERED |
| MASK-UNKNOWN | G-MASK | mask_unknown | CONTROL-RULE | MASK-UNKNOWN, T-QUANTITY |
| SEAL-BROKEN | G-NOLEAK | fails | CONTROL-RULE | T-QUANTITY, SEAL-BROKEN |
| G-ENV missing version | G-ENV | fails | RUN-DOES-NOT-COUNT (G-ENV) | — |
| G-MASK unresolved probe | G-MASK | fails | CONTROL-RULE | T-QUANTITY |
| G-PRE1 (ppl 22.10) | G-PRE1 | fails | RUN-DOES-NOT-COUNT (G-PRE1) | — |
| G-PRE2 | G-PRE2 | fails | RUN-DOES-NOT-COUNT (G-PRE2) | — |
| G-PRE3 | G-PRE3 | fails | RUN-DOES-NOT-COUNT (G-PRE3) | — |
| G-PRE4 | G-PRE4 | fails | RUN-DOES-NOT-COUNT (G-PRE4) | — |
| G-ID1 on 0-97 | G-ID1 | fails | RUN-DOES-NOT-COUNT (G-ID1) | — |
| G-ID1 on 98-195 | G-ID1 | fails | RUN-DOES-NOT-COUNT (G-ID1) | — |
| G-ID3 on 0-97 | G-ID3 | fails | RUN-DOES-NOT-COUNT (G-ID3) | — |
| G-ID3 on 98-195 | G-ID3 | fails | RUN-DOES-NOT-COUNT (G-ID3) | — |
| G-ID2 | G-ID2 | fails | RUN-DOES-NOT-COUNT (G-ID2) | — |
| G-SCALE | G-SCALE | fails | RUN-DOES-NOT-COUNT (G-SCALE) | — |
| G-POS | G-POS | fails | RUN-DOES-NOT-COUNT (G-POS) | — |
| G-BRACKET:E | G-BRACKET:E | fails | E-DOES-NOT-COUNT (G-BRACKET:E) | — |
| G-BRACKET:M | G-BRACKET:M | fails | CONTROL-RULE | M-DOES-NOT-COUNT (G-BRACKET:M), T-QUANTITY |
| G-BRACKET:R | G-BRACKET:R | fails | RT-DOES-NOT-COUNT (G-BRACKET:R) | — |
| G-BRACKET:T | G-BRACKET:T | fails | CONTROL-RULE | T-DOES-NOT-COUNT (G-BRACKET:T) |
| G-BRACKET:spec (exploratory) | G-BRACKET:spec | fails (marked) | CONTROL-RULE | T-QUANTITY |
| G-EMATCH one draw | G-EMATCH | fails | CONTROL-RULE | T-QUANTITY |
| G-REACH:rthalf | G-REACH:rthalf | fails | CONTROL-RULE | T-QUANTITY |
| G-REACH:rtall | G-REACH:rtall | fails (marked) | CONTROL-RULE | T-QUANTITY |
| G-MATCH one draw | G-MATCH:rt | fails | CONTROL-RULE | T-QUANTITY |
| G-DRAWS:R | G-DRAWS:R | fails | RT-DOES-NOT-COUNT (G-DRAWS:R) | — |
| G-DRAWS:T | G-DRAWS:T | fails | CONTROL-RULE | T-DOES-NOT-COUNT (G-DRAWS:T) |
| G-GEN one draw | G-GEN:rt | fails | CONTROL-RULE | T-QUANTITY |
| G-PIVOT:rt | G-PIVOT:rt | fails | RT-DOES-NOT-COUNT (G-PIVOT:rt) | — |
| G-PIVOT:emt | G-PIVOT:emt | fails | CONTROL-RULE | T-DOES-NOT-COUNT (G-PIVOT:emt) |
| G-EXHAUST:rt | G-EXHAUST:rt | fails | RT-DOES-NOT-COUNT (G-EXHAUST:rt, G-DRAWS:R) | — |
| G-DOSE flat | G-DOSE | fails | RT-DOES-NOT-COUNT (G-DOSE) | — |
| G-BOOT:E on 98-195 | G-BOOT:E | fails | E-DOES-NOT-COUNT (G-BOOT:E) | — |
| G-BOOT:M on 98-195 | G-BOOT:M | fails | CONTROL-RULE | M-DOES-NOT-COUNT (G-BOOT:M), T-QUANTITY |
| G-BOOT:R on 98-195 | G-BOOT:R | fails | RT-DOES-NOT-COUNT (G-BOOT:R) | — |
| G-BOOT:T on 98-195 | G-BOOT:T | fails | CONTROL-RULE | T-DOES-NOT-COUNT (G-BOOT:T) |
| G-READOUT:R | G-READOUT:R | fails | RT-DOES-NOT-COUNT (G-READOUT:R) | — |
| G-SEAL | G-SEAL | refuses | refused before reading sealed/ (sealed NLL deleted first) | — |

Every unblinded case banked one right and one wrong top-1 example per sampled arm. That is 7 arms, or 6 when RT or
EM_T has no counted draw.

Not reached by a case:
- G-PRE0 is smoke-only, and N5 refuses the smoke.
- G-DRAWS:M shares G-DRAWS:E's G-EMATCH validity, so it fails only together with G-DRAWS:E.
- G-CROSSJOB is reached, passing and failing, in `test_topup_pools_draws`.

## How S2 and S3 run N5 and N6

1. Collect R2 without F. This is §9.4 step 2's sync, plus `job.log`, which `run_job.sh` uploads beside `out/`. N5
   raises without it.
   ```
   aws s3 cp s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/job.log \
       studies/realizednull/results/pg1_full_a1/job.log --profile fuelos --region us-east-1
   ```
2. Discovery: `python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase discovery`.
   - R3: add `--r2-run-dir <R2 dir>` with R3 as `--run-dir`.
   - R4: add `--topup-run-dir <R4 dir>` to R2's command. A top-up directory given alone is refused.
   - Pass the same flags to both phases.
3. Unblind: `… --phase unblind --thresholds-sha256 <sha committed in JOURNAL.md>`, with the same `--topup-run-dir` list.
4. Figures: `python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/pg1_full_a1/verdict.json`.
   They are written to `figures/` beside `verdict.json`.

## What N5 reads from N3 (as of job branch `1c213743f`)

- `env.json`: `args` (`n_construct`, `n_windows`, `draws_*`, `slot_offset`), `mask`, `forced_masks`, `instance_type`,
  `provenance.commit_sha`.
- `mask_probe.json`: `native` and `forced.<mode>`, each with the four probe numbers and `image_sees_text`.
- `metrics.json`: `smoke`, `stopped`, `topup_families`, `arms.<arm>.{ppl_w0_97, c_w32_97}` (checked against the
  per-window NLL to 1e-9), and `job_metrics`, used as N1's `gates()` job side.
- `arm_stats.json → per_basis.{C_w0_31, D_w32_97}.<basis>.{N_T, N_T_sum}`.
- `window_nll_rd.jsonl`, and at unblind `sealed/window_nll_confirm.jsonl`.
- `samples/discovery/<arm>.json`, and at unblind `sealed/samples/<arm>.json`: `op`, `examples`, and
  `windows[*].{role, index, text_seen, n_text, ntok, Y, n_right}`.
- `progress.json`, `job.log`, and every other unsealed file, for G-NOLEAK.

## Not settled here

1. **R4 pooled ratios** (SPEC P6 item 6). §6.5 says ratios are computed within each run. A pooled R4 draw's ratio
   here uses R2's band. The difference is the band-cost ratio, which G-CROSSJOB bounds at 0.005 in ln.
   Making the ratios exactly within-run means rescaling each top-up draw's Y by c(band, R2)/c(band, R4). The
   coordinator asked for plain appending.
2. **R3 path** (`--r2-run-dir`). Written, but no test covers it.
3. **Commit trailer.** The brief asked for `Co-Authored-By: Claude Fable 5.1`. The commits carry `Claude Opus 5.5`, the
   model that wrote the code, under the user's rule that workers are Opus. S1b and S1d did the same.
4. **Local sync size.** `banks.npz` (about 0.7 GB) and `grams_c.npz` (about 0.6 GB) sit in `out/`. N5 does not read
   them. It does hash every run file at discovery, and checks the same set at unblind. Either always sync them or
   always exclude them (`--exclude "*.npz"`).
5. **Spec amendments in this session:**
   - P4: N1's 13 resolutions;
   - P5: G-PSEUDO's failing input at D = 40;
   - P6: N5's 10 resolutions, added in the same form as P4.

   The coordinator asked for P4 and P5 only, so P6 should be reviewed.

## Resume steps

1. Run the next command above. Confirm every expected result.
2. Read SPEC §9.3 steps 6–10. Stamp with `python3 scripts/realizednull_stamp.py` and launch the smoke R1 (§9.3 step 6).
3. Write `HANDOFF.md` at the end of S1, with the roster line, open jobs from `./infra/aws_pg/pg ps`, and the next command.
