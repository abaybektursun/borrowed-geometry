# REALIZEDNULL — handoff (end of S1, session S1e, 2026-11-01; times UTC)

roster 12: run 1 · unrun 11 · parked 0

R1 (smoke) ran once and finished with `exit=0`. R2 is next. Nothing of this study is running.

## State

- **Branch:** `science/realizednull` in the worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- **Freeze:** tag `realizednull-freeze-v1.0` = `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a`.
- **Code tag:** `realizednull-code-v1.0` (annotated) → commit `aeb1c8732453a90923aeb9d717c1f5c288f0268a`, the
  commit stamped and launched for R1. Later commits change only `studies/realizednull/` (journal, handoff,
  smoke results). So R2's stamp will name a later commit with the same `infra_tree`
  (`8286415a97a30008c2ef5ad5a91ee22ae703323c`).
- **S1e commits:**
  - `632c73697`: merge of `science/realizednull-job` (N3), no conflicts.
  - `aeb1c8732`: the two N5 changes with tests, SPEC §0.4 P6 item 6, and the journal.
  - The commit holding this handoff, the smoke journal entries and `results/pg1_smoke_a1/`.
- **Gate (§9.3 step 5) on the merged tree:** `python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py
  infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q` gives
  **162 passed** (20 job, 111 core, 23 gutenberg, 8 scripts; 161 before the new hash-set test). `--synthetic all`
  gives 65 of 65 `ok`. The try/except grep over N1, N3, N5 and N6 prints nothing. There are 13 `# N1:` lines.
- **Open jobs:** none of this study. `pg ack` removed R1 from `registry/active/`. Other studies' instances
  (`reuse`) were running at session end; see the journal.

## Smoke R1

| attempt | prefix | type | instance | outcome |
|---|---|---|---|---|
| a1 | `results/realizednull_pg1_smoke_a1` | `g6.xlarge` (us-east-1d) | `i-04e129b4680bda2b0`, launched 03:19:27Z | STATUS `exit=0` after 733 s of watch; 44 arms, 1 skipped (`rt2x_s0`) |

- Local copy: `studies/realizednull/results/pg1_smoke_a1/`, which holds `out/` without `banks.npz` and
  `grams_c.npz`, plus `job.log`, `STATUS` and `heartbeat.jsonl`.
- Gates:
  - G-ENV passes.
  - G-MASK passes: native `causal`, r_prior 0.0, r_self 0.371, all three forced self-tests pass, `forced_masks: on`.
  - G-PRE0 passes. Max rel. error is 0.00120 (`none`), 0.00124 (`band`) and 0.00170 (`em_s0`), against 0.002.
    So P1-smoke does not fire.
  - G-ID1/3: max |Y| = 0.0.
  - G-REACH, G-EXHAUST and G-PIVOT pass for rt, rtall, rthalf and emt. **rt2x is unreachable at layer 17**.
  - G-MATCH passes for 6 of 6 draws.
  - N5's leak scan finds 0 leaks.
- `compute.json`:
  - s_fwd 0.1396 s;
  - t_con 0.0196 s;
  - peak host RSS 11.998 GiB;
  - peak GPU memory 7.43 GiB.
- R2 budget: ceil(1.5 × (0.13960 × 42,600 + 0.01961 × 1,638 + 900) / 60) = **172 min**.
- R2 type: **`g6.xlarge`**. The extrapolated peak host RSS is 11.998 GiB. It comes from the model load, which
  does not grow with run size. The data stages extrapolate to at most 9.5 GiB. This does not exceed 12 GiB, so
  no amendment was written. The journal has the arithmetic.
- **The sample check, gate table and memory analysis** are in `JOURNAL.md`, under "S1e: smoke R1 finished".

## Exact next command (S2, §9.4 step 1)

From the worktree root. P1-smoke did not fire, so the mask is `native`. The forced self-tests passed, so
`--forced-masks` stays at its default `on`. The OOM pivot did not fire, so the type list is §9.4's.

```
cd /Users/abaybektursun/projects/interp_research-realizednull
python3 scripts/realizednull_stamp.py
./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_pg1 --args " --mask native" \
    --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 \
    --s3-prefix results/realizednull_pg1_full_a1 --budget-min 172 --detach
./infra/aws_pg/pg watch results/realizednull_pg1_full_a1
```

- `--args " --mask native"` keeps the leading space.
- `g6e.xlarge` is the capacity fallback only. R3, R4 and R5 run on the type R2 lands on, passed alone to `--type`.
- Watch with `pg watch` (re-run it if the shell ends it) and `pg liveness results/realizednull_pg1_full_a1`.
  Poll `out/progress.json`, never `job.log`.
- If R2 dies with `exit=137` while `model_load` has no `model_loaded`, and before start + budget − 60 s, apply
  §6.6: relaunch on `--type g6.2xlarge` with prefix `results/realizednull_pg1_full_a2`.

## Syncs (exact; from the worktree root)

`banks.npz` (smoke: 104 MB; R2: about 0.7 GB) and `grams_c.npz` (604 MB) are excluded at both phases.

- N5 reads neither file.
- Its run-file hash set ignores both names (`NOT_SYNCED` in `scripts/realizednull_analyze.py`), so discovery
  and unblind check the same set either way.
- `job.log` lands beside `out/` on S3. N5 reads it inside the run directory (G-NOLEAK) and raises without it.
  It is copied there once, at discovery.

§9.4 step 2 (discovery). R2 is shown. R3, R4 and R5 are the same with their own prefix and directory.
```
aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/ \
    studies/realizednull/results/pg1_full_a1/ \
    --exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" --profile fuelos --region us-east-1
aws s3 cp s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/job.log \
    studies/realizednull/results/pg1_full_a1/job.log --profile fuelos --region us-east-1
```

§9.5 step 1 (unblind, after the thresholds-sha256 commit of §9.4 step 8):
```
aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/ \
    studies/realizednull/results/pg1_full_a1/ \
    --exclude "*" --include "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz" \
    --profile fuelos --region us-east-1
```

## How S2 and S3 run N5 and N6

1. Collect R2 with the discovery sync above. Then run the D-sample check of §9.4 step 3.
2. Discovery: `python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase discovery`.
   - R3: add `--r2-run-dir <R2 dir>`, with R3 as `--run-dir`.
   - R4: add `--topup-run-dir <R4 dir>` to R2's command. A top-up directory given alone is refused.
   - Pass the same flags to both phases.
3. Unblind: `… --phase unblind --thresholds-sha256 <sha committed in JOURNAL.md>`, with the same
   `--topup-run-dir` list.
4. Figures: `python3 scripts/realizednull_figures.py --verdict studies/realizednull/results/pg1_full_a1/verdict.json`.

Since S1e, a pooled R4 draw's ratio is taken against its own run's `band` (or `band_mean` for `em_mean`)
(§6.5; SPEC P6 item 6 rewritten). The S1c handoff's sections "Synthetic branch table" and "What N5 reads from N3"
still hold: `git show a87386ae6:studies/realizednull/HANDOFF.md`.

## Risks for R2 found in the smoke

1. **G-GEN failed for 5 of 6 constructed draws.** On D (windows 4–5), the summed ratio was:

   | draw | ratio |
   |---|---|
   | rt_s0 | 0.911 |
   | rt_s1 | 0.910 |
   | rthalf_s0 | 0.943 |
   | emt_s0 | 0.907 |
   | emt_s1 | 0.935 |
   | rtall_s0 | 0.956 (the one pass) |

   The bound is ±5%. Every draw matched within 0.5% on C. The smoke's C is 4 windows, about 2,000 text
   positions in 2,048 dimensions, so the construction overfits C. R2's C has 32 windows. If R2's ratios stay
   below 0.95, G-DRAWS:R and G-DRAWS:T fail (RT-DOES-NOT-COUNT and the T note). This is not a smoke gate,
   and nothing here changes the frozen rule.

   **Checked in S1f** with the GPU `--gram-only` calibration `results/pg1_gencal_a1/` (journal, "S1f: G-GEN
   calibration finished"). At 32 construction windows, 9 of 40 rt and 2 of 40 emt draws pass G-GEN on windows
   32–97, so G-DRAWS:R and G-DRAWS:T would fail. At 64 construction windows, 39 of 40 pass in both families on
   windows 64–97. SPEC §0.4 P7 (S2) sets C = 0–63 and D = 64–97 (`--n-construct 64`); the 5% bound is unchanged.
2. **rt2x is unreachable at layer 17.** If all three of R2's rt2x draws fail the same way, G-REACH:rt2x
   fails. It is non-gating, so the result is the DOSE-DOES-NOT-COUNT note.
3. **G-PRE0's `em_s0` error was 0.00170** of the 0.002 bound. G-PRE3 in R2 uses a ppl-ratio test with its own
   tolerance, not this one.
4. **Host memory sits 2 MiB under the 12 GiB line.** The peak is attributed to the model load from 30-s RSS
   samples, not measured per stage. A host OOM at load is covered by §6.6's automatic pivot. A death after
   `model_loaded` is not a registered pivot.

## Not settled

1. **x_rt and Δ_M under pooling.** Only the ratios were made within-run. x_rt (the step-R prediction interval,
   ln c_F(rt_d)) and Δ_M (c(em_mean_d) − c(band_mean)) still use a pooled draw's own cost against the decision
   run's band. The gap is at most G-CROSSJOB's 0.005 in ln for the band. For `band_mean` under G-MDENOM it is not
   bounded. This matters only if R4 runs.
2. **The decision interval's bootstrap** still resamples the decision run's comparator for pooled draws. N1's
   `decision_interval` takes one comparator. The point estimate and the log-t interval are exactly within-run.
3. **The R3 path** (`--r2-run-dir`) still has no test.
4. **Commit trailer.** The brief asked for `Co-Authored-By: Claude Fable 5.1`. The S1e commits carry
   `Claude Opus 5.5`, the model that wrote them, as S1a–S1d did.
5. **`progress.json → arms_done`** lists a skipped arm (`rt2x_s0`) beside `skipped`. This is bookkeeping only.
   N5 reads `metrics.json → arms`, which omits it.
6. **The S1c journal's "63 of 63"** synthetic cases is 65 of 65. `CASES` has 65 entries.

## Resume steps

1. `git -C /Users/abaybektursun/projects/interp_research-realizednull log --oneline -4` and
   `git tag -l "realizednull-*"`. Expect both tags. Check that `./infra/aws_pg/pg ps` shows no
   `realizednull` instance.
2. Read SPEC §9.4. Decide on risk 1 above, and optionally run the offline G-GEN check. Then run the next command.
3. When STATUS lands, use the discovery sync and `job.log` copy above. Then follow §9.4 steps 3–9 in order:
   sample check first, then the preflight values, then N5's discovery phase.
