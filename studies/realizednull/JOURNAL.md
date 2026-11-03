# REALIZEDNULL — journal

One entry per milestone: date · what changed · why · what is open. Never backfilled.

## 2026-11-01 · S1a start: worktree, freeze identity, banked-input checks

**Freeze.** Tag `realizednull-freeze-v1.0` → commit `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a`, committed
2026-11-02T01:37:28Z (2026-11-01 17:37:28 −0800). Worktree `../interp_research-realizednull`, branch
`science/realizednull`, created from the tag; `.pgvenv` symlinked to the main worktree's venv.

**AMI transformers version (§9.3 step 2).**
`aws s3 cp s3://pg-lineage-769063704696/bake/pip-freeze.txt - --profile fuelos --region us-east-1`
(object dated 2026-05-28 16:59:13, 2,293 bytes) reads `transformers==5.9.0`, `torch==2.12.0`,
`numpy==2.4.6`, `scipy==1.17.1`, `torchvision==0.27.0`. This matches the repo's record
(`infra/pg/MATRIX_CONTRACT.md:14`, transformers 5.9.0).

**GB-1 banked inputs (§9.3 step 3).** `aws s3 ls s3://pg-lineage-769063704696/results/gutenberg_gb1_v2/out/`:

| file | bytes | S3 date | sha256 (streamed, not stored in the repo) |
|---|---|---|---|
| `gb1_window_nll.json` | 99,519 | 2026-08-19 15:49:06 | `34725f0c369ae70f0416eee29705b53e3e0b303e57c7bfbc73169e4e71b0d5bc` |
| `gb1_banks.npz` | 26,348,364 | 2026-08-19 15:49:06 | `93f9885d07307fe3738c62319036d2e0d42e53dfd04205f7e307bc3576d3720f` |

`gb1_window_nll.json` was copied to the session scratchpad (`realizednull_inputs/`, outside the repo) and
read with a `python3 -I` script from another directory. Its sha256 there equals the streamed one. Keys:
top level `alignment_key`, `n_abl_windows`, `per_window_by_site`; `per_window_by_site.q` holds 15 arms
(`anti32, bottomsigma32, core32, energymatched32_s{0,1,2}, haar32_s{0,1,2}, none, specmatched32_s{0,1,2},
topenergy32, topsigma32`). `per_window_by_site.q.{none,core32,energymatched32_s0}.{nll,ntok}` all exist with
98 entries each; every `ntok` of `none` is 511. First two `nll` values: `none` 1322.7614, 1644.1042;
`core32` 1387.1106, 1719.0343; `energymatched32_s0` 1523.3569, 1880.4741.

**Test runner.** `pytest` is not in `.pgvenv`. The system interpreter `/opt/homebrew/bin/python3`
(Python 3.14.2, numpy 2.4.3, scipy 1.17.1) has `pytest 9.0.3`, so every test command in this study uses
`python3 -m pytest` with the system interpreter; nothing was installed. The existing suite
`python3 -m pytest infra/pg/test_gutenberg_core.py -q` gives **23 passed**, as the spec expects.

**Open.** N1, N2, N4 in this session (S1a). N3, N5, N6 next; then the dry run (§9.3 step 5) and the smoke.

## 2026-11-01 · S1a: N1, N2, N4 written; §9.2 checked against the tree

**What changed.** Three new files:

- N1 `infra/pg/realizednull_core.py`: every function in the §9.2 signature table.
- N2 `infra/pg/test_realizednull_core.py`.
- N4 `scripts/realizednull_stamp.py`: a copy of `scripts/gutenberg_stamp.py` with program `realizednull` and output
  `infra/pg/realizednull_provenance.json`.

N1 imports its REUSED functions and does not copy them:

- `G.haar_frame`, `G.reader_gain`, `G.boot_mean_ci`;
- `C.orthonormal_or_die`;
- `K, N_IN, PPL_NONE_BAND, TOPE_MIN_RATIO` from `gutenberg_gb1.py`.

Its GB-1 reference numbers are `research/gutenberg_gb1_verdict.json → sites.q.ppl`. The G-PRE2–4 bands computed from
them equal §6.1's printed intervals to 1e-6 (`test_pre2_rejects_off_band`). The stamp was not written into `infra/pg/`;
a dry run to the scratchpad wrote `program: realizednull`.

**Tests.**

- `python3 -m pytest infra/pg/test_realizednull_core.py -q`: **111 passed** (8.4 s).
- `python3 -m pytest infra/pg/test_gutenberg_core.py -q`: **23 passed**.

**Mutation check of the tests.** I made 15 deliberate one-line defects in N1, one at a time, and ran the suite on
each.

- The first version of the suite missed 6 of them:
  - the residual sign in the closing step;
  - G-MDENOM's "lies below" read as the lower bound;
  - `≤` changed to `<` in H0-MEAN;
  - the (BIDIRECTIONAL, IMAGE-CAUSAL) mapping;
  - the grid-neighbour fallback removed;
  - power_T built at 1.30 instead of 2.842.
- I added tests for the first five, and the suite now catches 14 of 15.
- The power_T defect does not change behaviour, so no test can catch it. P(I ⊂ [1/δ, δ] | θ = 1) is always the
  smaller term of both mins (power_E's and power_T's), so the second term never binds.

**§9.2 against the tree.** Every REUSED file:line was checked at the tag. Two discrepancies went into SPEC §0.4 as
P1–P2:

- P1: `infra/vast/controller.py` line numbers moved (session 2 only).
- P2: GB-1's trailing-token trim catches an `AssertionError`, which N3 must not copy.

P3 records N1's signatures as built. Everything else in §9.2 holds, including `gutenberg_core.py:99-104, 112-117,
120-122, 169-214, 317-362`, `conserved_core_probes.py:237-265, 288-298` and `copernicus_core.py:221, 626, 632`.

**Finding: G-PSEUDO's registered failing input does not fail the gate at D = 40.** §6.1 registers "Cauchy log-costs"
as the input that makes G-PSEUDO fail (f_H2 > 0.10). With 12 windows and 10,000 bootstrap replicates per pseudo-band:

| input | D | f_H2 | fails the gate? |
|---|---|---|---|
| Cauchy, 60 random seeds | 40 | mean 0.049, max 0.10 | none of the 60 |
| Cauchy, evenly spaced quantiles | 40 | 0.05 | no |
| Cauchy, evenly spaced quantiles | 10 | 0.20 | yes |
| contaminated sample (tight core, 15% of draws at ±1) | 40 | 0.15 | yes |

The Cauchy outliers inflate s, so only the two extremes fall outside the leave-one-out PI. The gate can still fire:
the contaminated sample shows it. `test_pseudo_heavy_tails` records all four rows and feeds the contaminated sample to
the verdict (`INCONCLUSIVE-R (RULE-MISCALIBRATED)`). The rule (§6.1) is unchanged. The registered input's description
is wrong at the registered draw count.

**Readings N1 encodes where the spec is silent or loose** (listed in `HANDOFF.md` for the coordinator):

- §2.2:
  - A light layer with no bracketing grid point takes the closest median.
  - The heaviest layer's residual target is N* − Σ_{L≠hl} N_L.
  - Each grid neighbour gets max_resample draws, in the order −1, +1, −2, +2.
  - A closing round keeps the first frame within 0.002·N* of its goal that also keeps a heavy layer within 5%.
  - Pivot candidates are every frame drawn at the heaviest layer in the attempt.
  - Acceptance re-checks every heavy layer at 5% after the pivot.
- §2.4: BIDIRECTIONAL maps to bidir whatever the image label says.
- §6.1:
  - G-MDENOM's "lies below" means the whole interval is below max haar_mean.
  - The G-BRACKET share is taken over valid draws, and exactly 10% passes.

**Open.** N5, N6, N3 (§9.3 step 4 order), then the dry run (step 5). Four registered tests belong to N3 and N5:

- `test_probe_hooks_out_of_place` (N3);
- `test_no_confirm_stat_in_job_outputs` (N3, N5);
- `test_noleak_script_flags_range` (N5);
- `test_unblind_refuses_without_committed_sha` (N5).

The coordinator should decide whether the G-PSEUDO finding needs a note beside §6.1.

## 2026-11-01 · S1c: N5 analysis and N6 figures written; SPEC freeze cells and amendments P4–P6

**What changed.** Three new files and one spec edit:

- N5 `scripts/realizednull_analyze.py`. Flags: `--run-dir`, `--phase {discovery,unblind}`, `--thresholds-sha256`,
  `--topup-run-dir` (repeatable), `--r2-run-dir` (R3 only) and `--synthetic {all|<case>}`.
- N6 `scripts/realizednull_figures.py`. Draws F1–F5 from `verdict.json` only, as PNG and PDF.
- `scripts/test_realizednull_scripts.py`, with 7 tests.
- SPEC:
  - The title, the §0 status row and the freeze row now name tag `realizednull-freeze-v1.0`, commit
    `0f0384c8210afa56bae8c3eaf2d0063bfdb4869a` and 2026-11-02T01:37:28Z.
  - §0.4 gains P4 (N1's 13 resolutions of spec silence), P5 (G-PSEUDO's failing input at D = 40 is the 15%-outlier
    sample) and P6 (N5's 10 resolutions).
  - §1 and §6 are unchanged.

**Why.** §9.3 step 4 orders N1, N2, N4, N5, N6, N3. N1, N2 and N4 were done in S1a. N3 was written in parallel on
`science/realizednull-job` (S1b, S1d).

**What N5 reads.** I first wrote N5 against N3 at `85d9fd76a`. During the session N3 changed (S1d, `1c213743f`):
`metrics.json → job_metrics` now holds N1's `gates()` job-side input, and env keys and sample windows use N1's
names. I rewrote N5 to read that directly; it adds `run` and `pre1_reference`.

N3 at `85d9fd76a` disagreed with N1 in three places, all fixed by S1d before N5 was finished:
- `sample_record`'s `text_seen`;
- `arm_stats`' `grams` and `means`;
- `readout_validity` never reading None.

**Top-up pooling (the coordinator's requirement, mid-session).** R4's `job_metrics` lists only its own families, so
it cannot go through `gates()` alone. `--topup-run-dir` merges it into the decision run before any gate:

- its draws are appended at its `slot_offset`, in the per-window Y (each arm against its own run's `none`) and in
  `job_metrics`;
- the decision run keeps its preflight arms, positive controls and readout-validity numbers;
- a top-up whose band cost on D differs by more than 0.005 in ln is not pooled (G-CROSSJOB).

A pooled draw's ratio uses the decision run's band, so it differs from §6.5's within-run ratio by at most that
0.005 (P6 item 6). A top-up directory given alone is refused.

**Tests.**

- `python3 -m pytest infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q`:
  **141 passed** in 256 s: 111 core, 23 gutenberg and 7 scripts. The 7 are:
  - `test_noleak_script_flags_range`;
  - `test_unblind_refuses_without_committed_sha`;
  - `test_synthetic_all_reaches_every_label`;
  - `test_registry_has_a_row_for_every_number`;
  - `test_figures_raise_on_missing_elements`;
  - `test_topup_pools_draws`;
  - `test_topup_run_alone_is_refused`.
- Mutation check: 8 one-line defects in N5 and N6, one at a time, each run against the tests. All 8 were caught.
  - the window-range test reading only `lo`;
  - G-SEAL without the journal check;
  - one registry row dropped;
  - top-up draw counts not increased;
  - a top-up directory accepted alone;
  - every top-up pooled whatever its G-CROSSJOB value;
  - a G-ID1 failure on 0–97 not carried to unblind (caught by the synthetic case);
  - the figures' required-element check removed.
- `python3 scripts/realizednull_analyze.py --synthetic all`: 63 of 63 cases reach their registered label.
  - Every §6.4 label and note is reached: 28 distinct, including `SEAL-BROKEN` and `MASK-UNKNOWN`.
  - Every gate failure N5 can evaluate is reached, G-ID1/3 on both window ranges and G-BOOT on F included.
  - G-SEAL refuses an uncommitted sha256 with the sealed NLL deleted, so a read of F would have failed differently.
  - Every unblinded case banks one right and one wrong top-1 example for each sampled arm.
  - Not reached by a case:
    - G-PRE0 is smoke-only, and N5 refuses the smoke.
    - G-DRAWS:M shares G-DRAWS:E's G-EMATCH validity, so it fails only together with it.
    - G-CROSSJOB is reached, passing and failing, by `test_topup_pools_draws`.

**Findings.**

- N1's G-BRACKET:M record carries the floor −inf by design when G-MDENOM fires. N5 therefore writes JSON with
  Python's Infinity/NaN extensions, which read back exactly; nothing is replaced.
- G-NOLEAK reads `job.log`, which `run_job.sh` uploads beside `out/`, not inside it. Copy it into the run directory
  before the discovery phase; N5 raises if it is missing.
- §9.4 step 2's sync would also copy `banks.npz` (~0.7 GB) and `grams_c.npz` (~0.6 GB). N5 does not read them, but
  hashes every run file at discovery and checks the same set at unblind. Either keep them, or exclude them on every
  sync.
- N5's `noleak_scan` was run on N3's own writer output: N3's `_run_writers` harness from the job worktree at
  `ca1a7d60b`, imported read-only into a scratch script, with its stdout saved as `job.log`. It found 0 leaks in 19
  files outside `sealed/`. A planted `job.log` line `c_w32_195` was found. So the scan raises no false alarm on N3's
  format and fires on a leak.

**Open.**
- Merge `science/realizednull-job`, then run the full §9.3 step 5 gate with N3's tests.
- The R3 path (`--r2-run-dir`) has no test.
- The coordinator may want R4's pooled ratios made exactly within-run.

## 2026-11-01 · S1e: N3 merged, full dry-run gate, two N5 changes, launch checks

**Merge.** `git merge --no-ff science/realizednull-job -m "realizednull: merge N3 job (S1e)"` gave merge commit
`632c73697`, no conflicts. It added `infra/aws_pg/jobs/realizednull_pg1.py`, `infra/aws_pg/jobs/test_realizednull_pg1.py`
and `studies/realizednull/HANDOFF_job.md`.

**§9.3 step 5 gate, on the merge commit.**

- `python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py
  infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q`: **161 passed** in 256 s
  (20 job, 111 core, 23 gutenberg, 7 scripts).
- `python3 scripts/realizednull_analyze.py --synthetic all`: **65 of 65** cases `ok`, exit 0. `CASES` holds
  65 entries; the S1c entry's "63 of 63" undercounted the same table.
- `grep -n "try:\|except"` over `realizednull_pg1.py`, `realizednull_core.py`, `realizednull_analyze.py` and
  `realizednull_figures.py` prints nothing (exit 1).
- `grep -c "# N1:" infra/aws_pg/jobs/realizednull_pg1.py` gives 13.

**Two N5 changes (the coordinator's, S1e), each with a test.**

1. **Pooled top-up ratios are within-run (§6.5, settles P6 item 6 and the S1c open item).** A pooled R4 draw's
   ratio r_d is now its cost over its own run's comparator cost (`band`, or `band_mean` for `em_mean`), each
   from that run's per-window NLL on the same windows, on D and on F. `split_Y` returns, beside Y, each pooled
   draw's own-run comparator Y; `family_split` uses it for r_d, its paired bootstrap interval, sd(ln r_d) and
   the leave-one-out range. N1's `decision_interval` takes one comparator, so a pooled draw enters it scaled
   by c(decision run's comparator) / c(own comparator). Its point ratio, and so θ and the log-t interval, are
   then exactly the within-run ratio. The percentile bootstrap still resamples the decision run's comparator
   for every draw, so a pooled draw's bootstrap replicate differs from a within-run one by the two runs'
   band-cost ratio on that replicate's windows; G-CROSSJOB bounds the full-sample ratio at 0.005 in ln.
   G-CROSSJOB is unchanged: it still compares the two runs' band costs on D. Left as they were, and so still
   cross-run for a pooled draw: x_rt (step R's prediction interval, defined in N1 as ln c_F(rt_d)), Δ_M
   (c(em_mean_d) − c(band_mean) under G-MDENOM, a difference, not a ratio), the dose curve and the exploratory
   cost table, which use costs, not ratios. `test_topup_pools_draws` now builds the top-up with its band 0.4%
   costlier on D (ln 1.004 = 0.0040, pooled) and checks r(rt_s0) = c/c_band(R2), r(rt_s40) = c/c_band(R4),
   θ_R = exp(mean ln r_d) and s = sd(ln r_d) over the 60 counted draws. Against the old script it fails at the
   rt_s40 line (0.5535 against 0.5513).
2. **The run-file hash set ignores `banks.npz` and `grams_c.npz`.** `run_files` skips the two names
   (`NOT_SYNCED`), so the set discovery records and unblind checks is the same whether or not they were synced.
   New test `test_hash_set_ignores_unsynced_arrays`: adding the two files leaves `input_hashes` unchanged;
   adding `other.npz` changes it. Against the old script it fails (the set gains two items). The exact syncs
   and the `job.log` copy are in `HANDOFF.md`.

**HF dataset path (readiness item 6, closed).** S3 caches only wikitext-2-raw-v1, and `run_job.sh:230` exports
`HF_HUB_OFFLINE=1`. In the job, `hf_setup()` runs at `realizednull_pg1.py:1070`, the first statement after the
`start` event and before `import transformers` (:1071). It calls `humboldt_core.py:429-441` →
`diff_harvest.py:30-51` (`hf_online_setup`), which reads the token from SSM `/pg-lineage/hf-token` and sets
`HF_HUB_OFFLINE=0` and `HF_DATASETS_OFFLINE=0`. The corpus is loaded later, by `build_windows`
(`realizednull_pg1.py:1148` for window 0, :1179 for all windows) → `gutenberg_gb1.py:50-52`,
`load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", revision=WIKITEXT_REV)` with
`WIKITEXT_REV = b08601e0…` (`gutenberg_gb1.py:34`). Importing the job module on the laptop loads none of
`transformers`, `datasets` or `huggingface_hub`, so no HF library reads the offline flag before `hf_setup()`
flips it. Not checked from the laptop: the SSM parameter and hub reachability (the smoke tests both).

**S3 inputs (readiness item 5, re-run).** The job reads four S3 keys, all through `_fetch`
(`realizednull_pg1.py:1080, 1083, 1084, 1111`); `aws s3 ls` finds each:

| constant (defined at) | key under `s3://pg-lineage-769063704696/` | bytes | S3 time |
|---|---|---|---|
| `A1_MANIFEST` (`gutenberg_gb1.py:33`) | `results/copernicus_a1_banks/out/a1_banks_manifest.json` | 100,521 | 2026-08-17 13:41:42 |
| `A1_NPZ` (`gutenberg_gb1.py:32`) | `results/copernicus_a1_banks/out/a1_banks.npz` | 296,267,841 | 2026-08-17 13:41:41 |
| `GB1_BANKS` (`gutenberg_gb2c_o1twin.py:43`) | `results/gutenberg_gb1_v2/out/gb1_banks.npz` | 26,348,364 | 2026-08-19 15:49:06 |
| `GB1_NLL` (`realizednull_pg1.py:50`, smoke only) | `results/gutenberg_gb1_v2/out/gb1_window_nll.json` | 99,519 | 2026-08-19 15:49:06 |

`REPO_FACTS` is the shipped `infra/pg/matrix_repo_facts.json`. No `results/realizednull*` prefix exists yet.

**Gate after the two changes.** The same pytest command gives **162 passed** in 329 s (the new hash-set test is
the 162nd). `--synthetic all` again gives 65 of 65 `ok`, its table identical row for row to the merge run's.
The try/except grep still prints nothing.
SPEC §0.4 P6 item 6, which described the old cross-run ratio, is rewritten to the within-run rule, marked as
changed in S1e.

## 2026-11-01 · S1e: smoke R1 launched (§9.3 step 6; times UTC, 2026-11-02)

- Stamp: `python3 scripts/realizednull_stamp.py` at 2026-11-02T03:19:18Z → `commit_sha`
  `aeb1c8732453a90923aeb9d717c1f5c288f0268a`, `dirty: false`, `infra_tree` `8286415a97a3…`,
  `infra_worktree_sha256` `1129ede3060f…`.
- Launch, from the worktree root, at 2026-11-02T03:19:22Z: the §9.3 step 6 command, unchanged
  (`--args " --smoke" --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224
  --s3-prefix results/realizednull_pg1_smoke_a1 --budget-min 40 --detach`).
- Result: **`i-04e129b4680bda2b0`, `g6.xlarge`, us-east-1d, LaunchTime 2026-11-02T03:19:27Z**; reaper at
  2026-11-02T04:09:27Z (budget 2400 s + 600 s). First type tried, so no capacity fallback.
- Before launch, `pg ps` showed one other instance, `i-0a7f1e6100a22d960` (`g6e.2xlarge`, `s3prefix`
  `results/reuse/ab_sniper/1`, launched 03:18:43Z): another study's job, not this one. 4 + 8 vCPU is within the
  32-vCPU quota.

## 2026-11-01 · S1e: smoke R1 finished; sample check, smoke gates, compute, R2 budget and type

**Outcome.** `pg watch` returned 0 at 733 s: STATUS `exit=0`. `out/events.jsonl`: `start` 03:22:57Z
(`budget_s` 2400), `model_load` 03:23:57Z, `model_loaded` 03:24:40Z, `done` 03:31:09Z. `job.log` ends with
`REALIZEDNULL_PG1_OK arms=44 skipped=1`. Neither registered pivot applies: `model_loaded` is present and the
exit is 0; `forced_mask_selftest_done` follows `forced_mask_selftest`. One launch in this session.
Collected to `studies/realizednull/results/pg1_smoke_a1/`:
`aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_smoke_a1/out/ studies/realizednull/results/pg1_smoke_a1/ --exclude "banks.npz" --exclude "grams_c.npz" --profile fuelos --region us-east-1`,
then `job.log`, `STATUS` and `heartbeat.jsonl` copied beside it with `aws s3 cp` (the job had ended).

**First-batch sample check (§9.3 step 8), answered before any smoke number.** Files
`samples/smoke/{none,band,em_s0,rt_s0,emt_s0,band_mean}.json`, three windows each (max-Y, min-Y and the
common window; the smoke's D is windows 4–5, so the roles fall on windows 4 and 5). Checked by a scratch
script over every position of every window.

1. **Input.** Yes. Every `text_seen` starts `<image>×256 <bos>` and ends with `"\n"`; window 4 reads
   `<image>×256 <bos> . He failed , to his surprise and that of centuries … Although this was a minor post\n`.
   The `<image>×256` is N3's label; the ids behind it are asserted in the job (`realizednull_pg1.py:1182-1184`:
   positions 0–255 are `<image>`, position 256 is `<bos>`), and the decoded tail starts with `<bos>`.
2. **Scored positions and targets.** Yes. Every window has n_text = 512 and 511 = n_text − 1 positions. The
   511 target strings, joined, equal the window text after its first token (`▁.`), ending at `▁post`; the
   trailing `"\n"` is input, not a target. Example: position 257 (the first text token) scores target `▁He`.
3. **Logged value.** Yes, the model's log-softmax at the target. Every log p ≤ 0; at every position
   p(top-1) ≥ p(target); where the top-1 token is the target, ln p(top-1) equals the logged log p to at most
   1.4e-7 (same distribution). The per-position sums reproduce `window_nll_rd.jsonl` (window 4, `none`:
   1544.3566 from positions, 1544.3564 in the file; the difference is fp32 summation).
4. **A right and a wrong target per file.** Yes. Window 4 under `none`: 211 of 511 top-1 right. Right:
   position 265, target `▁of`, log p −0.0279, top-1 `▁of` p 0.9725. Wrong: position 257, target `▁He`,
   log p −8.6119, top-1 `<eos>` p 0.5175. Under `band` the same wrong position has log p −13.5243 and top-1
   `gif` (p 0.2178); `band`'s right example is position 261, target `▁his`, log p −1.7129 (−2.9813 under
   `none`). `em_s0`, `rt_s0`, `emt_s0` and `band_mean` each hold one right and one wrong example under the arm
   and under `none`.

**Smoke gates (§9.3 step 7).** N1's `gates()` was run on `metrics.json → job_metrics` (with `run` R1 and no
G-PRE1 reference), with the discovery side built from the smoke's per-window NLL (R = windows 0–5, D = 4–5).
The values below are the job-side records in `metrics.json → gates` and N1's, which agree.

| gate | value | pass |
|---|---|---|
| G-ENV | no key missing; `_attn_implementation` eager; transformers 5.9.0, torch 2.12.0+cu130, numpy 2.4.6, CUDA 13.0, NVIDIA L4, `g6.xlarge` | yes |
| G-MASK | native mode `causal`: d_before 0.0, d_after 29.80, r_prior 0.0, r_self 0.371, `image_sees_text` false. Forced self-tests: causal (0.0, 29.80, 0.0, 0.371) → causal; bidir (7.25, 26.78, 0.051, 0.357) → bidir; prefixlm (0.0, 29.31, 0.117, 0.388) → prefixlm; all three pass, `forced_masks: on` | yes |
| G-PRE0 | max rel. error over windows 0–5 against `gb1_window_nll.json`: `none` 0.00120, `band` 0.00124, `em_s0` 0.00170 (bound 0.002) | yes |
| P1-smoke rows | `none_causal` matches GB-1's `none` on 0–5 (ppl 22.3737, the same as native); `none_bidir` (39.538) and `none_prefixlm` (28.954) do not. G-PRE0 passed, so the pivot does not fire | — |
| G-ID1 / G-ID3 | max \|Y\| over windows 0–5: `ident_zero` 0.0, `ident_mean` 0.0 (bound 1e-3) | yes |
| G-REACH | rt, rtall, rthalf, emt reachable; **rt2x unreachable at layer 17** (draw 0) | rt, rtall, rthalf, emt yes; rt2x no |
| G-EXHAUST | share 0.0 for rt, rtall, rthalf, emt; **rt2x 1.0** | rt2x no |
| G-PIVOT | share 0.0 in every family | yes |
| G-MATCH (on C, 0–3) | summed ratio rt_s0 0.9994, rt_s1 0.9991, rtall_s0 1.0000, rthalf_s0 0.9991, emt_s0 1.0047, emt_s1 0.9962; no heavy layer outside 5.5% | yes (6 of 6) |
| G-EMATCH | em_s3 within 10% at every layer | yes |
| G-GEN (on D, 4–5; not a step 7 gate, recorded) | summed ratio rt_s0 0.911, rt_s1 0.910, rtall_s0 0.956, rthalf_s0 0.943, emt_s0 0.907, emt_s1 0.935 (bound ±5%) | **rt 0 of 2, rthalf 0 of 1, emt 0 of 2, rtall 1 of 1** |

- Stage markers in `events.jsonl`: `start`, `model_load`, `model_loaded`, `probes`, `forced_mask_selftest`,
  `forced_mask_selftest_done`, `corpus`, `gram_c`, `construct`, `verify_c`, `gram_d`, `arm_stats`, one `arm`
  per arm, `done`. All present.
- Arms: 44 in the roster. 43 wrote a line to `window_nll_rd.jsonl` (windows 0–5) and a file under
  `samples/smoke/`. `rt2x_s0` was not constructed (`fail_reason` "unreachable: [17]", `exhausted` true after
  three redraws); `samples/coverage.json` lists it `PENDING` with that reason. `progress.json → arms_done`
  also lists it, beside `skipped`.
- N5's leak scan (`noleak_scan`, called directly; N5 refuses the smoke as a phase) on
  `studies/realizednull/results/pg1_smoke_a1/`, with `job.log` inside: **0 leaks**. The smoke has no window ≥ 98
  and no `sealed/` directory.

Two findings for R2, neither a smoke gate:
1. **rt2x cannot reach 2 × the band's N at layer 17** in the smoke. If the same holds for R2's three rt2x
   draws, G-REACH:rt2x fails (non-gating; the DOSE-DOES-NOT-COUNT note), as §6.6 provides.
2. **G-GEN failed for 5 of 6 constructed draws**: on D every draw realized 4–9% less of its quantity than
   the band, though it matched the band within 0.5% on C. The smoke's C is 4 windows (about 2,000 text
   positions in 2,048 dimensions), so a construction fit to C's Gram is expected to lose on held-out windows;
   R2's C is 32 windows (about 16,000 positions). Whether the loss stays under 5% at that size is not known
   from this run. If it does not, G-DRAWS:R and G-DRAWS:T fail in R2 (RT-DOES-NOT-COUNT, and the T note).

**Compute (`compute.json`).** s_fwd **0.1396 s** per scored window forward (258 forwards); t_con **0.0196 s**
per layer-draw (126 layer-draws; the grid scan is outside it and took 261 s); peak host RSS
**11.998 GiB** (`ru_maxrss`); peak GPU memory **7.43 GiB** (`max_memory_allocated`). Stage seconds: banks 60,
model 45, probes 39, corpus 1, none + K1 4, Gram on C 1.5, eigencoords + grids 261, construction 17,
verification 0.5, Gram on D 6.6, arm_stats 21, arms 34.

**R2 budget (§9.3 step 9).** budget_min = ceil(1.5 × (0.13960 × 42,600 + 0.01961 × 1,638 + 900) / 60)
= ceil(1.5 × (5,947.1 + 32.1 + 900) / 60) = ceil(171.98) = **172 minutes** (2.9 h), under the 360-minute stop.
The formula leaves out the fresh-EM construction, which sits in the 17 s construction stage beside t_con's
2.5 s; at 37 fresh EM draws that is at most about 9 minutes, inside the 1.5 factor.

**Host memory extrapolation (R2 type).** The smoke's peak, 11.998 GiB, is 2 MiB under the 12 GiB line. Where
it occurred is inferred from `heartbeat.jsonl` (RSS sampled every 30–35 s), since `ru_maxrss` keeps only
the maximum:
- Model load (03:23:57–03:24:40): 0.66 GB before, 5.26 GB three seconds in, no further sample until 03:24:59
  (1.61 GB, after the load). The shards are an 11.7 GB fp32 checkpoint read through safetensors. This is the
  only stage whose arrays reach 12 GiB, and none of them depends on the run's size: before the load the job
  holds only the fetched banks, the same in the smoke and R2.
- Eigencoordinates, grid scan and construction: a flat 6.51 GiB in five samples (03:26:42–03:29:33).
- arm_stats: not sampled (21 s between samples). 3.83 GiB before the D Gram plus the handoff's 4.8 GB of fp64
  Grams, V, M and W gives at most 8.3 GiB.

The arrays that grow from the smoke to R2 are the bases in host memory: 146 bases against the smoke's 23,
at 9.0 MiB each in fp64 (18 × 2048 × 32), so +1.08 GiB. The processor units grow by 0.11 GiB (190 more windows).
Neither is alive at model load. R2's estimates are therefore: model load 12.0 GiB (unchanged), construction
6.51 + 1.19 = 7.7 GiB, arm_stats at most 8.3 + 1.19 = 9.5 GiB. The extrapolated peak is 11.998 GiB. It does
not exceed 12 GiB, so **R2 stays on `g6.xlarge`**, the type the smoke landed on, and no §0.4 amendment is
written. If R2 does hit a host OOM at model load, §6.6's automatic `g6.2xlarge` relaunch applies. GPU: 7.43 GiB
plus about 0.9 GB of constructed bases during verification is about 8.3 GiB of the L4's 22.4 GiB.

**End of S1 (§9.3 step 10).**
- Code tag: `realizednull-code-v1.0` (annotated, tag object `d886de76b2bb`) → commit `aeb1c8732453a90923aeb9d717c1f5c288f0268a`,
  the commit stamped and launched for R1.
- `pg ack results/realizednull_pg1_smoke_a1` removed R1 from `registry/active/`.
- At 03:39:00Z, `i-04e129b4680bda2b0` was `terminated`. `pg ps` listed only `i-097a247b244d8944b`
  (`g6e.2xlarge`, `results/reuse/ab_primary/1`), another study's job.
- `pg audit` listed R1's reaper schedule `pg-reap-i-04e129b4680bda2b0` as an orphan. It fires at 04:09:27Z
  against the terminated instance and then deletes itself (`ActionAfterCompletion=DELETE`). It was left alone.
- `HANDOFF.md` was rewritten with the roster line, the R2 command (`--args " --mask native"`,
  `--type g6.xlarge,g6e.xlarge`, `--budget-min 172`), the syncs and the R2 risks.

**Open.**
- The G-GEN shortfall on the smoke's 4-window C (risk 1 in `HANDOFF.md`).
- rt2x reach at layer 17.
- x_rt and Δ_M under pooling.
- The R3 path test.

## 2026-11-01 · S1f: G-GEN calibration (`--gram-only`) written and launched (times UTC, 2026-11-02)

Instrument check, not a registered run: does the realized match of the constructed twins hold off C, at 32, 64
and 98 construction windows? It reads no ablation cost, scores no window, touches no window ≥ 98, and changes no
rule. The frozen G-GEN reads windows C..97 (`splits()` D; at C = 0–31 that is 32–97). The job reports that set
and also 0–97, which contains C; at C = 0–97 only the in-sample 0–97 exists.

- **Code.** `8d5914690`: `--gram-only` in `realizednull_pg1.py`. `gram_pass` runs over three disjoint blocks
  (0–31, 32–63, 64–97; 98 forwards, as one pass over 0–97). C32, C64 and D98 are block sums. Per C, the job's
  own `eigen_sets`, `quantity_grids`, `construct_family` (rt 40, rtall 5, rthalf 3, rt2x 3, emt 40, registered
  seeds), `verify_pass` on C, `family_gates`, `match_gate`, then G-GEN through `arm_stats_grams` and N1
  `realized_quantity`, the same operators as `gen_rows`. Output: `out/gencal.json` (rewritten after each C),
  `compute.json`, `events.jsonl`, `progress.json`. No NLL pass, no samples, no `sealed/`. Test
  `test_gram_only_flags_and_gencal_writer_on_tiny_grams`. With the valid-draw rule broken (G-MATCH dropped),
  the test fails. `78ce2cb86`: N5's pooled top-up draws enter x_rt and Δ_M within their own run, with test
  `test_pooled_x_rt_and_delta_m_are_within_run` (fails on the old code: x_rt[3] −1.7505 against −1.8151).
- **Gate.** The four-file pytest gate: **164 passed** (162 + 2). `--synthetic all`: 65 of 65 `ok`, exit 0.
  try/except grep: nothing (exit 1). `# N1:` lines: 14 (one new `realized_quantity` site in `gen_quantities`).
- **Offline dry run** (scratch, not committed): `gram_only` end to end on the test module's toy 18-layer
  model, 98 toy windows, full draw counts, k = 2. It wrote the three C entries, both window sets per C (one at
  C = 0–97), the stage markers `gram`, then `construct`, `verify_c`, `gen` per C, then `done`. It made no
  `sealed/` or `samples/`.
- **infra tree changed.** `infra_tree` is now `c8640faddd8b…` (was `8286415a97a3…` at
  `realizednull-code-v1.0`). R2's stamp will name this tree, not the tagged one.
- **Stamp** at 04:03:03Z: `commit_sha` `78ce2cb86161dcd72102962fe3dc633b6b9f6607`, `infra_worktree_sha256`
  `508f98d5a8e3…`, `dirty: true`. The only dirty file is the stamp file itself, untracked since R1. Nothing
  reads the flag.
- **Launch** at 04:03:17Z from the worktree root: `pg run infra.aws_pg.jobs.realizednull_pg1 --args
  " --gram-only" --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 --s3-prefix
  results/realizednull_pg1_gencal_a1 --budget-min 45 --detach`. Result: **`i-0af1d06ed9f69766b`,
  `g6.xlarge`, us-east-1d, LaunchTime 04:03:23Z**, reaper at 04:58:24Z. First type tried. `pg ps` also shows
  `i-097a247b244d8944b` (`g6e.2xlarge`, another study's job).

## 2026-11-01 · S1f: G-GEN calibration finished (gencal_a1; times UTC, 2026-11-02)

**Answer.** At the frozen 32 construction windows the match does not hold off C. On the registered G-GEN
windows 32–97, **9 of 40 rt draws and 2 of 40 emt draws** are within 5%; the median summed ratios are 0.942 and
0.937. So G-DRAWS:R (9 < 32) and G-DRAWS:T (2 < 32) would fail in R2. At 64 windows, on the 34 windows 64–97
outside C, 39 of 40 pass in both families (medians 0.977 and 0.967). At 98 windows no window below 98 lies
outside C. Its 0–97 values (medians 1.000) are in-sample and test nothing about generalization.

**Outcome.** `pg watch` returned 0. STATUS `exit=0`. `events.jsonl`:

| stage | UTC |
|---|---|
| `start` (`budget_s` 2700) | 04:06:32 |
| `model_load` | 04:07:22 |
| `model_loaded` | 04:07:42 |
| `corpus` | 04:07:44 |
| `gram` | 04:07:59 |
| `construct`, C = 0–31 | 04:08:25 |
| `verify_c`, then `gen` | 04:13:28, 04:13:34 |
| `construct`, C = 0–63 | 04:14:19 |
| `verify_c`, then `gen` | 04:19:20, 04:19:31 |
| `construct`, C = 0–97 | 04:20:16 |
| `verify_c`, then `gen` | 04:25:18, 04:25:35 |
| `done` | 04:25:57 |

- `job.log` ends `REALIZEDNULL_PG1_GENCAL_OK`. Neither registered pivot applies. This was one launch.
- Collected to `studies/realizednull/results/pg1_gencal_a1/` with
  `aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_gencal_a1/out/ studies/realizednull/results/pg1_gencal_a1/ --profile fuelos --region us-east-1`.
  `job.log`, `STATUS` and `heartbeat.jsonl` were then copied beside it with `aws s3 cp`.
- `pg ack` removed the prefix from `registry/active/`. At 04:27:01Z, `i-0af1d06ed9f69766b` was
  `shutting-down` and `pg ps` printed "no pg-lineage instances running".
- `pg audit` lists two orphan reapers:
  - `pg-reap-i-0af1d06ed9f69766b` (ours) fires at 04:58:24Z against the terminated instance, then deletes itself.
  - `pg-reap-i-097a247b244d8944b` belongs to the other study's instance.
  - Both were left alone.

**Per C size and family.** In the tables:
- G-MATCH is hook-verified on C.
- G-GEN cells read passes / median summed ratio / worst summed ratio (worst = furthest from 1).
- Ratios are draw over dose × band, from `gencal.json → by_C`.

C = 0–31 (the frozen setting):

| family | attempted | matched | G-MATCH | G-GEN on 32–97 (registered) | G-GEN on 0–97 (contains C) | unreachable layers |
|---|---|---|---|---|---|---|
| rt | 40 | 40 | 40 | 9/40 · 0.9416 · 0.9245 | 38/40 · 0.9608 · 0.9483 | none |
| rtall | 5 | 5 | 5 | 4/5 · 0.9724 · 0.9478 | 5/5 · 0.9819 · 0.9644 | none |
| rthalf | 3 | 3 | 3 | 2/3 · 0.9609 · 0.9272 | 3/3 · 0.9735 · 0.9510 | none |
| rt2x | 3 | 0 | — | — | — | 17 (3 of 3 draws, every redraw) |
| emt | 40 | 40 | 40 | 2/40 · 0.9369 · 0.9126 | 35/40 · 0.9576 · 0.9395 | none |

C = 0–63:

| family | attempted | matched | G-MATCH | G-GEN on 64–97 (outside C) | G-GEN on 0–97 (contains C) | unreachable layers |
|---|---|---|---|---|---|---|
| rt | 40 | 40 | 40 | 39/40 · 0.9773 · 0.9478 | 40/40 · 0.9924 · 0.9821 | none |
| rtall | 5 | 5 | 5 | 5/5 · 0.9871 · 0.9828 | 5/5 · 0.9955 · 0.9931 | none |
| rthalf | 3 | 3 | 3 | 3/3 · 0.9787 · 0.9660 | 3/3 · 0.9914 · 0.9888 | none |
| rt2x | 3 | 0 | — | — | — | 17 |
| emt | 40 | 40 | 40 | 39/40 · 0.9671 · 0.9447 | 40/40 · 0.9882 · 0.9815 | none |

C = 0–97 (no set outside C below window 98):

| family | attempted | matched | G-MATCH | G-GEN on 0–97 (= C) | unreachable layers |
|---|---|---|---|---|---|
| rt | 40 | 40 | 40 | 40/40 · 1.0003 · 0.9956 | none |
| rtall | 5 | 5 | 5 | 5/5 · 1.0007 · 1.0021 | none |
| rthalf | 3 | 3 | 3 | 3/3 · 0.9987 · 0.9986 | none |
| rt2x | 3 | 0 | — | — | 17 |
| emt | 40 | 40 | 40 | 40/40 · 0.9996 · 0.9950 | none |

- G-PIVOT is 0.0 in every family at every C.
- G-EXHAUST is 0.0, except rt2x at 1.0.
- G-REACH fails only for rt2x, at layer 17, at all three C sizes. Three draw indices needed a redraw at each C.

**G-DRAWS** (valid = matched, G-MATCH on C and G-GEN on the set, as N1's `gates()` counts; frozen need ≥ 32 of 40):

| C | G-GEN set | R (rt) | T (emt) |
|---|---|---|---|
| 0–31 | 32–97 (registered: R2's G-GEN) | 9 — **fail** | 2 — **fail** |
| 0–31 | 0–97 (contains C) | 38 — pass | 35 — pass |
| 0–63 | 64–97 | 39 — pass | 39 — pass |
| 0–63 | 0–97 | 40 — pass | 40 — pass |
| 0–97 | 0–97 (= C) | 40 — pass | 40 — pass |

The C = 0–31 / 32–97 row is the frozen rule: the same C, seeds, grids and windows R2's `splits()` gives. R2's
Gram on 32–97 is one `gram_pass` where this run sums two. They differ only by fp32 summation order.

**Where the shortfall sits** (C = 0–31, on 32–97).
- rt: the per-layer median ratio is 0.873 at layer 15 and 0.893 at layer 16. The other heavy layers are
  0.93–1.00. Layer 15 or 16 is the worst heavy layer for 34 of 40 rt draws.
- emt: 0.891 at layer 14 and 0.864 at layer 15. Layer 14 or 15 is the worst heavy layer for 31 of 40 emt draws.
- Layer 0 is the only light layer. Its share of the summed target is 1.5e-7 (N_T) and 6.1e-6 (E_T); it is free
  in the construction and not counted.

**One draw that passes and one that fails** (C = 0–31):

| draw | ratio on the C Gram | hook-verified G-MATCH | ratio on 32–97 | G-GEN | worst heavy layer |
|---|---|---|---|---|---|
| rt_s0 | 0.99891 | 0.99891 | 0.9546 | pass | layer 1, 0.889 |
| rt_s1 | 0.99936 | 0.99936 | 0.9444 | fail | layer 15, 0.847 |

**Instrument checks.**
- Fit on C: the band's quantity on C from the Gram and from the hooks agrees within 5e-6 (max per-layer relative
  difference, every quantity, every C). G-MATCH passes 40/40 for rt and emt at every C.
- Identity: at C = 0–97 the G-GEN path (model coordinates, `realized_quantity` on the 0–97 Gram) reproduces each
  draw's construction-time ratio (eigen-coordinates) to at most 9e-16.
- The shortfall falls as C grows. The rt medians outside C are:
  - 0.91 at C = 0–3 (smoke, on 4–5);
  - 0.942 at C = 0–31;
  - 0.977 at C = 0–63.

  This is not a matched contrast: the held-out windows differ.
- No external known number is reproduced: the mode runs no NLL pass.

**Compute** (`compute.json`).

| quantity | C = 0–31 | C = 0–63 | C = 0–97 |
|---|---|---|---|
| t_con (s per layer-draw; smoke 0.0196) | 0.0207 | 0.0202 | 0.0203 |
| construction wall-clock (s) | 302 | 301 | 302 |
| of which grid scan (s) | 264 | 262 | 262 |
| of which draws (s) | 41 | 40 | 40 |
| verification (s) | 5.8 | 11.3 | 17.3 |
| G-GEN (s) | 45 | 45 | 22 |

- Shared stages: Gram over 98 windows 24 s, banks 50 s, model 22 s, corpus 15 s. Job wall-clock is 19.4 min.
- Peak host RSS (`ru_maxrss`) is **12.020 GiB**; the smoke's was 11.998. The highest heartbeat sample after the
  load is 8.62 GiB, so the peak falls in the model load (04:07:22–04:07:42, between samples of 0.74 and 3.28 GB).
- Peak GPU memory 6.74 GiB. The instance ran 04:03:23–04:27, about 0.4 h of `g6.xlarge`.

**Not settled.**
1. The 32-against-64 comparison carries a window-set difference: 32–97 against 64–97. C = 0–31's ratio on
   64–97 alone is not in the artifact. `gencal.json` banks ratios, not the absolute per-set quantities, so it
   cannot be recovered by subtraction.
2. At C = 0–97, G-GEN has no window below 98 to read. A held-out check there would need F (sealed) or more
   windows.
3. The brief named D as 0–97; §4.2 says D = 32–97 (R = 0–97). Both sets are reported, and the registered one
   decides the G-DRAWS rows above.
4. `infra_tree` moved from `8286415a97a3…` (`realizednull-code-v1.0`) to `c8640faddd8b…` with `--gram-only`.
5. The model-load peak is 20 MiB above the 12 GiB line the S1e extrapolation used. The host has 16 GiB. No OOM.
6. SPEC §0.4 P6 item 6 still says x_rt and Δ_M use costs. Since `78ce2cb86` they are within-run. The spec text is
   not changed here.

R2 was not launched. No spec text was changed.

## 2026-11-01 · S2: amendments P7 and P8, N5 windows from `n_construct`, R2 budget (times UTC, 2026-11-02)

**What changed.** SPEC §0.4 gained "Phase 2 amendments, 2026-11-01 (post-freeze, S2)". §1 and §6 unchanged.
- **P7.** C = windows 0–63 (`--n-construct 64`), D = windows 64–97 (34 windows). The coordinator decided it from
  the Phase-2 calibration `results/pg1_gencal_a1/gencal.json → by_C`:

  | C | G-GEN window set | rt pass | emt pass | G-DRAWS (≥ 32 of 40) |
  |---|---|---|---|---|
  | 0–31 (frozen) | 32–97 | 9 of 40 | 2 of 40 | fails for R and T |
  | 0–63 | 64–97 | 39 of 40 | 39 of 40 | passes for R and T |

  Unchanged: G-GEN's 5% bound, G-DRAWS and every other §6 rule; F = 98–195; R = 0–97; G-ID1/3 on 0–97 at
  discovery. The common open sample window becomes 64. Every R2–R5 launch carries `--n-construct 64`.
  No ablation cost on any window ≥ 6 had been read in this study when P7 was written.
- **P8.** Pooled top-up draws' x_rt and Δ_M are within-run (commit `78ce2cb86`). This replaces P6 item 6's
  sentence that they use costs.
- **HANDOFF risk 1** now says the G-GEN check was run (gencal_a1) and points to P7.

**Where C and D come from.**
- The job (`infra/aws_pg/jobs/realizednull_pg1.py`): `splits(n_windows, n_construct)` (line 158) builds C, R, D, F
  and the common sample windows from `--n-construct`. Every later use reads `sp`; the only literal 32/64 window
  blocks are `GRAM_BLOCKS`/`GRAM_C`, used by `--gram-only` alone. `env.json → args.n_construct` records the flag.
  No change.
- N5 (`scripts/realizednull_analyze.py`) hard-coded `C_WIN = 0–31`, `D_WIN = 32–97`. `read_run` refused any
  `n_construct` other than 32. **Changed:** a new `splits(n_construct)` reads `env.json → args.n_construct`. The
  run carries `C` and `D`. Discovery, the per-arm cross-check, the top-up band costs, `N_section`, the
  `discovery.json → windows` record (now `C`, `D`, `G-ID1/3`), the figure captions and the synthetic writer use
  them. A top-up built on a different C is refused.
- Test `test_windows_follow_n_construct` (scripts/test_realizednull_scripts.py). It builds a synthetic run at
  `n_construct` 64 and checks three things: `windows` reads C 0-63, D 64-97; the band's c_D equals its mean Y
  over 64–97 and differs from the 32–97 mean; a 32-window top-up is refused. On the old N5 it fails with
  `ValueError: … n_construct 64, n_windows 196 (§4.2)`.

**Gate.**
- The four-file pytest gate gave **165 passed** (164 + 1) and 1 warning.
- `--synthetic all` gave 65 of 65 `ok`, exit 0.
- The try/except grep over N1, N2, N3, N5, N6, the stamp script and the three test files printed nothing (exit 1).
- There are 14 `# N1:` lines.

**R2 budget.**
- The frozen formula (§9.3 step 9) on the smoke's numbers is ceil(1.5 × (0.13960 × 42,600 + 0.01961 × 1,638 +
  900) / 60) = ceil(1.5 × 6,879.1 / 60) = ceil(171.98) = 172 min. Its t_con term (32 s) covers the draws only.
- The calibration measured the grid scan per construction set at 264 s (C = 0–31) and 262 s (C = 0–63)
  (`compute.json → seconds_per_stage.grid_*`).
- With the 262 s scan inside the formula: ceil(1.5 × (6,879.1 + 262) / 60) = ceil(178.53) = 179 min.
- R2 gets **`--budget-min 180`**: 3.0 h, under the 360-minute stop.
- The smoke's own compute shows a 261 s grid stage too. So the scan was already inside the smoke's wall-clock,
  but not inside the formula's terms.
- The larger C costs little: verification on C was 11.3 s at 64 windows against 5.8 s at 32. The Gram on C
  grows while the Gram on D shrinks.

**Open.** R2 is next: stamp, tag `realizednull-code-v1.1`, launch.

## 2026-11-01 · S2: R2 launched (§9.4 step 1; times UTC, 2026-11-02)

- **Code tag:** `realizednull-code-v1.1` (annotated, tag object `6c49e90da195`) → commit
  `a86433439d4cc0a8da04a68cafe6ec536f86c5e6`. `infra_tree` is `c8640faddd8bee399ed8159f7fd8f28374bd2ff0`; it was
  `8286415a97a3…` at v1.0, and `--gram-only` moved it.
- **Stamp** at 04:44:54Z:
  - `commit_sha` `a86433439d4c…`;
  - `infra_worktree_sha256` `508f98d5a8e3…`;
  - `tags_at_head` `["realizednull-code-v1.1"]`;
  - `dirty: true`. The only dirty file is the stamp file itself, untracked since R1.
- **Launch** at 04:44:57Z from the worktree root:
  ```
  ./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_pg1 --args " --mask native --n-construct 64" \
      --type g6.xlarge,g6e.xlarge --weights models--google--paligemma-3b-pt-224 \
      --s3-prefix results/realizednull_pg1_full_a1 --budget-min 180 --detach
  ```
- **Instance:** **`i-008df0960e7fd78f2`, `g6.xlarge`, us-east-1d, LaunchTime 04:45:04Z**. It landed on the first
  type tried. The reaper is at 07:55:04Z.
- `pg ps` shows only this instance.
- Launch 1 of at most 3 in this session.

## 2026-11-01 · S2 resumed: R2 watched by a new executor (times UTC, 2026-11-02)

- The previous executor's session ended after the R2 launch entry (`aa583c922`). This session resumes at §9.4
  step 1's watch. No code or spec text changed between the launch and this entry.
- Liveness at 06:01:59Z: `pg liveness results/realizednull_pg1_full_a1` gives `COMPUTING` (pid 2094, RSS
  5.2 GB, 33 CPU-s in the last 33 s). `pg ps` shows only `i-008df0960e7fd78f2` (`g6.xlarge`, uptime 1.30 h).
- `out/progress.json` at 06:01:33Z: stage `arms`, arm `emt_s29`, 142 of 218 arms done. Three skipped:
  `rt2x_s0`, `rt2x_s1`, `rt2x_s2`, each "basis not constructed … `reachable: false`, `exhausted: true`,
  `fail_reason: unreachable: [17]`", as in the smoke and the calibration.
- `out/events.jsonl` (read once): `start` 04:48:16Z with `budget_s` 10800, `model_load` 04:49:11Z,
  `model_loaded` 04:49:44Z, `forced_mask_selftest` and `forced_mask_selftest_done` 04:50:09–10Z, `gram_c`
  04:51:17Z, `construct` 04:51:26Z, `verify_c` 04:56:54Z, `gram_d` 04:57:07Z, `arm_stats` 04:57:39Z. The arm
  loop runs at about 27 s per arm; at 06:02:00Z it was at arm 139 of 214. Expected end about 06:37Z; the
  budget ends at 07:48:16Z.
- Neither OOM marker case applies: `model_loaded` is present. The `job.log` is not read while the job runs.

## 2026-11-01 · S2: R2 finished; D sample check, then preflight (§9.4 steps 2–4; times UTC, 2026-11-02)

**Outcome.** `pg watch` returned 0: STATUS `exit=0`, written 06:36:34Z. `out/events.jsonl`: `start` 04:48:16Z
(`budget_s` 10800), `model_load` 04:49:11Z, `model_loaded` 04:49:44Z, `done` 06:36:14Z, 218 `arm` events.
`job.log` ends `REALIZEDNULL_PG1_OK arms=218 skipped=3` (`rt2x_s0..s2`). `metrics.json → stopped` is null. No
pivot applies. One launch in this session; no relaunch.
- Wall-clock: job 1 h 48 min (start to `done`); instance 04:45:04Z to `shutting-down` at 06:38Z, about 1.88 h
  of `g6.xlarge` at $0.8048/h, about **$1.52**.
- Collected with the §9.4 step 2 sync (`--exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz"`) to
  `studies/realizednull/results/pg1_full_a1/`, then `job.log`, `STATUS` and `heartbeat.jsonl` copied beside it
  with `aws s3 cp`. No path under `sealed/` exists locally (`find … -path "*sealed*"` prints nothing).
- `pg ack results/realizednull_pg1_full_a1` removed the prefix from `registry/active/`. At 06:38:10Z `pg ps`
  printed "no pg-lineage instances running". `pg audit`: 0 running, one orphan reaper,
  `pg-reap-i-008df0960e7fd78f2` (ours, for the terminated instance); it deletes itself after firing. Left alone.
- 215 arms wrote a line to `window_nll_rd.jsonl` and a file under `samples/discovery/`. `samples/coverage.json`
  lists 218 arms: the three `rt2x` arms `PENDING` (not constructed) and the three K1 arms with sealed samples
  `PENDING` (K1 scores windows 0–97 only).

**D sample check (§9.4 step 3), answered before any number of this run is written.** Files
`samples/discovery/{none,band,em_s3,rt_s0,emt_s0,rthalf_s0,band_mean,em_mean_s0,topenergy32,topenergy32_mean}.json`,
three windows each (max-Y, min-Y and the common window 64). Every window named is in D = 64–97. A scratch script
checked every position of every window.

1. **Input.** Yes, in all 30 windows. Every `text_seen` starts `<image>×256 <bos>` and ends with `"\n"`.
   Window 64 reads `<image>×256 <bos>yong = = = \n\n\n North of the US 9th Infantry … But the\n`.
2. **Scored positions and targets.** Yes. Every window has n_text = 512 and 511 = n_text − 1 scored
   positions, `pos` 0–510 (absolute positions 257–767). The joined target strings equal the window text after
   its first token: window 64's first token is `yong` and its targets start `▁=`, `▁=`, `▁=`, `▁`, `\n\n\n`,
   `▁North`; window 87's first token is a bare `▁` and its targets start `4`, `0`, `6`. The trailing `"\n"` is
   input, not a target.
3. **Logged value.** Yes, the model's log-softmax at the target. Every log p ≤ 0 under `none` and under the arm;
   at every position p(top-1) ≥ p(target); where the top-1 token is the target, |ln p(top-1) − log p| ≤ 1.54e-7.
   The per-position sums reproduce `window_nll_rd.jsonl` for both `none` and the arm, to at most 6e-4 nats per
   window (fp32 summation; window 71 under `topenergy32`: 6305.1588 from positions, 6305.1582 in the file).
   Each file's stored Y equals (NLL_arm − NLL_none) / ntok.
4. **A right and a wrong target per file.** Yes. In every window both `none` and the arm have between 1 and
   510 top-1 hits. Window 64 under `none`: 180 of 511 right. Right: position 266, target `▁`, log p −1.9779,
   top-1 `▁` p 0.1384. Wrong: position 257, target `▁=`, log p −11.1637, top-1 `<eos>` p 0.0479. Per arm, the
   arm's own pair at window 64:

   | arm | right (position, target, log p arm, top-1 arm p) | wrong (position, target, log p arm, top-1 arm p) |
   |---|---|---|
   | band | 277, `ong`, −0.7510, `ong` 0.4719 (none −0.2235) | 257, `▁=`, −11.5656, `▁mu` 0.0320 |
   | em_s3 | 258, `▁=`, −1.6361, `▁=` 0.1947 (none −4.7090, top-1 `▁no`) | 257, `▁=`, −10.8388, `<eos>` 0.0358 |
   | rt_s0 | 266, `▁`, −1.7204, `▁` 0.1790 | 257, `▁=`, −10.8103, `g` 0.0293 |
   | emt_s0 | 258, `▁=`, −2.4980, `▁=` 0.0823 | 257, `▁=`, −10.7363, `▁people` 0.0456 |
   | rthalf_s0 | 266, `▁`, −1.7681, `▁` 0.1707 | 257, `▁=`, −11.0251, `<eos>` 0.0403 |
   | band_mean | 266, `▁`, −1.9162, `▁` 0.1472 | 257, `▁=`, −11.1786, `<eos>` 0.0423 |
   | em_mean_s0 | 274, `▁the`, −1.4376, `▁the` 0.2375 (none top-1 `▁which`) | 257, `▁=`, −12.2371, `▁woman` 0.0262 |
   | topenergy32 | 258, `▁=`, −0.4366, `▁=` 0.6462 | 257, `▁=`, −7.6305, `▁thing` 0.2762 |
   | topenergy32_mean | 264, `▁the`, −1.6432, `▁the` 0.1934 (none top-1 `▁`) | 257, `▁=`, −11.9377, `▁woman` 0.0353 |

   Window 64 begins at the end of a heading (first token `yong`, then ` = = =`), so `▁=` is hard at position 257
   under every arm and the `none` top-1 there is `<eos>`. Under `topenergy32` the top-1 hit count falls to 35–56 of 511 in its
   three windows (180–208 under `none`), which is what a dead-model positive control should look like.

**Preflight (§9.4 step 4).** From `metrics.json → gates`, `env.json`, `mask_probe.json`.

| item | value | band / rule | pass |
|---|---|---|---|
| G-ENV | transformers **5.9.0**, torch 2.12.0+cu130, numpy 2.4.6, CUDA 13.0, NVIDIA L4, `g6.xlarge`, `_attn_implementation` eager, nothing missing | §6.1 | yes |
| G-MASK | native mode **`causal`**: d_before 0.0, d_after 29.80, r_prior 0.0, r_self 0.3706, `image_sees_text` false (max \|Δh\| at layer 17 over the prefix 0.0). Forced self-tests: causal (0.0, 29.80, 0.0, 0.3706) → causal; bidir (7.25, 26.78, 0.0508, 0.3571) → bidir; prefixlm (0.0, 29.31, 0.1171, 0.3883) → prefixlm. **Forced masks on**, all three pass | §2.4 | yes |
| G-PRE1 | ppl(`none`) on 0–97 = **22.02891**; rel. error to 22.02971 is 3.6e-5 | [21.9856, 22.0738] and [18, 28] | yes |
| available ppl on 0–97 | native 22.02891; forced causal 22.02891; forced bidir 35.17219; forced prefixlm 27.83300 | — | — |
| G-PRE2 | ΔNLL(`band`) 0.152493 | [0.149161, 0.155250] | yes |
| G-PRE3 | ΔNLL(`em_s0`) 0.452823 | [0.444819, 0.462975] | yes |
| G-PRE4 | `em_s1` 0.329092; `em_s2` 0.544806; `spec_s0` 0.445155; `spec_s1` 0.268853; `spec_s2` 0.397692; `topenergy32` 6.210917; `topsigma32` 4.109161; `anti32` 4.074258 | each inside its §6.1 band | yes, 8 of 8 |
| G-PRE4 recorded (not gating) | `haar_s0` 0.008684; `haar_s1` 0.002275; `haar_s2` 0.009173; `bottomsigma32` 0.000203 | each inside its band | yes, 4 of 4 |

Construction gates per family (job side; G-MATCH on C = 0–63, G-GEN on D = 64–97):

| family | G-REACH | G-PIVOT share | G-EXHAUST share | G-MATCH (summed ratio range) | G-GEN pass · median · worst |
|---|---|---|---|---|---|
| rt | pass | 0.0 | 0.0 | 40/40 (0.9954–1.0047) | 39/40 · 0.9777 · 0.9479 (`rt_s6` fails) |
| rtall | pass | 0.0 | 0.0 | 5/5 (0.9985–1.0019) | 5/5 · 0.9871 · 0.9828 |
| rthalf | pass | 0.0 | 0.0 | 3/3 (0.9981–1.0009) | 3/3 · 0.9787 · 0.9662 |
| rt2x | **fail**, layer 17, draws 0–2 | 0.0 | **1.0** | not constructed | — |
| emt | pass | 0.0 | 0.0 | 40/40 (0.9961–1.0045) | 39/40 · 0.9671 · 0.9447 (`emt_s6` fails) |

- G-EMATCH: 37 of 37 fresh EM draws (s3–s39) within 10%.
- The G-GEN counts, medians and worst values equal the calibration's C = 0–63 row (gencal_a1: 39/40 · 0.9773 ·
  0.9478 for rt and 39/40 · 0.9671 · 0.9447 for emt): the same seeds give the same draws. The rt median differs
  in the fourth digit (0.9777 against 0.9773); the calibration summed two Gram passes, R2 one.
- rt2x is unreachable at layer 17, as in the smoke and the calibration: G-REACH:rt2x and G-EXHAUST:rt2x fail.
  rt2x is a dose family, not a confirmatory one. G-DOSE then has one reachable dose family (rthalf) and checks
  its one step (RC15).
- No preflight gate failed, so §6.6 does not apply.
- `compute.json`: s_fwd 0.1388 s over 41,846 scored window forwards; t_con 0.0201 s; peak host RSS 12.015 GiB;
  peak GPU memory 7.43 GiB; the arm loop took 5,776 s.

## 2026-11-01 · S2: discovery phase on R2 — gate values and DISCOVERY statistics (§9.4 step 5; times UTC, 2026-11-02)

Command, from the worktree root:
`python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase discovery`.
It wrote `thresholds.json`, `discovery.json` and `controls.json` into the run directory. D = windows 64–97,
C = 0–63, G-ID1/3 on 0–97. Analysis commit `a72ac68ef` (dirty only by untracked files: the stamp and this run's
directory). Every number below is labelled **DISCOVERY** (windows 64–97 unless stated). Nothing under `sealed/`
was read.

**Every gate** (`controls.json → gates`):

| gate | value | rule | pass |
|---|---|---|---|
| G-ENV | nothing missing, eager | §6.1 | yes |
| G-MASK (not gating) | native `causal`, decision mode `causal`, forced masks on, self-tests 3/3; `r3_required` false, `mask_unknown` false | §2.4 | yes |
| G-PRE1 | ppl 22.02891 against 22.02971 | rel 2e-3 and [18, 28] | yes |
| G-PRE2 | band 0.152493 (tol 0.003044 around 0.152205) | §6.1 | yes |
| G-PRE3 | em_s0 0.452823 (tol 0.009078 around 0.453897) | §6.1 | yes |
| G-PRE4 | 8 of 8 arms inside their bands (values in the preflight entry) | §6.1 | yes |
| G-ID1 | max \|Y(ident_zero)\| on 0–97 = 0.0 | ≤ 1e-3 | yes |
| G-ID3 | max \|Y(ident_mean)\| on 0–97 = 0.0 | ≤ 1e-3 | yes |
| G-ID2 | \|ln(c_D(band_dup)/c_D(band))\| = 0.0 | ≤ 0.02 | yes |
| G-SCALE | c_D(band)/max c_D(haar_s) = 0.171710 / 0.009863 = 17.41 | [5, 500] | yes |
| G-POS | c_D(topenergy32) = 6.5944; 10 × haar max = 0.0986 | ≥ 10 × haar max, finite, ≤ 20 | yes |
| G-EMATCH (per draw) | 0 draws rejected of 37 | within 10% | yes |
| G-REACH:rt / G-PIVOT:rt / G-EXHAUST:rt | reachable; 0.0; 0.0 | §6.1 | yes / yes / yes |
| G-MATCH:rt (per draw) | 0 rejected of 40 | §6.1 | yes |
| G-GEN:rt (per draw, not gating) | draw 6 rejected (0.9479) | within 5% | 39 of 40 |
| G-REACH / PIVOT / EXHAUST / MATCH / GEN: rtall (not gating) | reachable; 0.0; 0.0; 0 rejected; 0 rejected | §6.1 | yes |
| same: rthalf (not gating) | reachable; 0.0; 0.0; 0 rejected; 0 rejected | §6.1 | yes |
| G-REACH:rt2x (not gating) | unreachable at layer 17, draws 0–2 | §6.1 | **no** → excluded from G-DOSE |
| G-PIVOT:rt2x / G-EXHAUST:rt2x (not gating) | 0.0 / **1.0** | ≤ 25% | yes / **no** → excluded from G-DOSE |
| G-REACH:emt / G-PIVOT:emt / G-EXHAUST:emt | reachable; 0.0; 0.0 | §6.1 | yes / yes / yes |
| G-MATCH:emt (per draw) | 0 rejected of 40 | §6.1 | yes |
| G-GEN:emt (per draw, not gating) | draw 6 rejected (0.9447) | within 5% | 39 of 40 |
| G-DRAWS:E | 40 of 40 | ≥ 32 | yes |
| G-DRAWS:M | 40 of 40 | ≥ 32 | yes |
| G-DRAWS:R | 39 of 40 | ≥ 32 | yes |
| G-DRAWS:T | 39 of 40 | ≥ 32 | yes |
| G-MDENOM (not a failure) | c_D(band_mean) 0.005255, 95% interval [0.001545, 0.009017]; haar_mean max 0.007720 | fires iff the interval contains 0 or lies wholly below the haar_mean max | **does not fire**: θ_M is formed, Δ_M is not |
| G-BRACKET:E / M / R / T | share 0.0 each (references: zero (0.009863, 6.5944); mean (0.007720, 0.4014)) | ≤ 10% | yes ×4 |
| G-BRACKET exploratory (spec, rtall, rthalf, rt2x, em_zt, rt_zt, rt_mean, spec_mean) | share 0.0 each | marked only | — |
| G-DOSE | one computable step: c_D(rt)/c_D(rthalf) = 2.1067; rt2x not reachable, so no max-rt2x check | [1.41, 4] | yes (n_steps 1) |
| G-MEANPOS | c_D(topsigma32_mean) = 0.4014; floor max(0.1, 0.0772) = 0.1 | ≥ floor, finite, ≤ 20 | yes |
| G-PSEUDO (not gating) | f_H2 = 1/39 = 0.0256 | ≤ 0.10 | yes |
| G-BOOT:E / M / R / T | 0.0 / 0.0026 / 0.0 / 0.0 (M: 26 of 10,000 replicates degenerate) | ≤ 0.01 | yes ×4 |
| G-READOUT:E / M / R / T | nothing missing | all three present | yes ×4 |
| G-NOLEAK (script) | 0 leaks over every run file outside `sealed/`, `job.log` included | none | yes |

The only failing records are the per-draw G-GEN exclusions (rt draw 6, emt draw 6) and rt2x's G-REACH and
G-EXHAUST. None of them gates a statistic. G-SEAL and G-CROSSJOB are not discovery gates (no R4).

**DISCOVERY statistics on D** (θ = geometric mean of per-draw r_d against the comparator; interval = N1's
decision interval, 10,000 window-bootstrap replicates):

| stat | family / comparator | draws | c_D comparator (nats/token) | geo. mean c_D draws | θ on D [95% interval] | sd(ln r_d) | leave-one-out θ range |
|---|---|---|---|---|---|---|---|
| θ_E | em / band (zero) | 40 | 0.171710 | 0.390234 | **2.2726 [2.0670, 2.4905]** | 0.1751 | 2.2483–2.2932 |
| θ_M | em_mean / band_mean (mean) | 40 | 0.005255 | 0.134953 | **25.6786 [15.0806, 77.8571]** | 0.0927 | 25.5481–25.8161 |
| θ_R | rt / band (zero) | 39 | 0.171710 | 0.073069 | **0.4255 [0.3804, 0.4724]** | 0.1798 | 0.4218–0.4306 |
| θ_T | emt / band (zero) | 39 | 0.171710 | 0.556953 | **3.2436 [2.9648, 3.5449]** | 0.1721 | 3.2054–3.2681 |

- Δ_M is not formed: G-MDENOM does not fire.
- RT prediction interval on D (DISCOVERY; §6.4's formula on D costs): x_band = ln 0.171710 = −1.7619; over the
  39 counted RT draws m = −2.6164, s = 0.1798, PI = [−2.9849, −2.2478], i.e. costs [0.0505, 0.1056]
  nats/token. On D the band's cost lies above the RT prediction interval.
- Thin denominator in θ_M. c_D(band_mean) is 0.0053 nats/token, and its interval is [0.0015, 0.0090]. So θ_M's
  upper end is 77.9, and 26 bootstrap replicates are degenerate. The interval's upper end, 0.0090, is above
  max c_D(haar_mean) = 0.0077. So G-MDENOM does not fire, by the frozen rule, and θ_M decides step M. This is
  recorded, not re-ruled. The absolute costs: em_mean geometric mean 0.1350 nats/token; band_mean 0.0053.
- Other D costs (nats/token): band_zt 0.170882; band_mean 0.005255; topenergy32 6.5944; topsigma32 4.1328;
  anti32 4.1017; bottomsigma32 0.000124; topenergy32_mean 0.1933; topsigma32_mean 0.4014; none_bidir 0.5125;
  none_prefixlm 0.1988; none_causal 0.0.
- Exploratory families on D (θ against their own operation's band; EXPLORATORY): rtall 0.372 (5 draws); rthalf
  0.202 (3); spec 2.337 (5); haar 0.0330 (5); em_zt 2.373 (5, against band_zt); rt_zt 0.441 (5, against band_zt);
  rt_mean 7.51 (5, against band_mean); spec_mean 5.87 (3); haar_mean 1.34 (3).
- Realized perturbation N on T, summed over layers (`discovery.json → N`): band 1.6978e8 on C and 8.985e7 on D;
  heavy layers 1–17. Median draw/band on C (on D): rt 1.0002 (0.9773); rthalf 0.4997 (0.4894); rtall 0.8992
  (0.8867); em 2.3297 (2.2943); emt 2.8644 (2.8086).
- §3.7 (EXPLORATORY, D): N(EM)/N(band) on C = 2.3297 (median over 40 draws; per-draw range 2.181–2.450), inside
  θ_E's D interval, so the GB-2c rule with realized perturbation reads MECHANISM-EXPLAINS on D. The dose fit of
  ln c on ln N over 42 counted RT and RT_half draws gives slope b = 1.073, with draw-bootstrap interval [−3.58,
  1.48]. The band's N_eq / N(band) is 2.219.

**Thresholds and power** (`thresholds.json`, from the D spreads; δ = 1.140390, 1/δ = 0.876893, α = 0.05, s* = 0.22):

| figure | value |
|---|---|
| power_E (s 0.1751, D 40, t 2.0227) | 0.99677 |
| power_M (s 0.0927, D 40) | 1.00000 (0.999999999998) |
| p_control_rule_at_1 (R: s 0.1798, D 39, t 2.0244) | 0.98890 |
| p_lo_at_1.30 | 0.99424 |
| p_beyond_at_1.30 | 0.00011 |
| h2_reachable_at_1.30 | **false**: ln 1.30 = 0.2624 < t · s · √(1 + 1/D) = 0.3685 |
| power_T (s 0.1721, D 39) | 0.99390 |
| f_H2 (G-PSEUDO; formed) | 0.02564 (1 of 39 counted RT draws, `rt_s18`, returns BEYOND-* as a pseudo-band) |
| ε_M | 0.002 (both identity pairs read 0.0 on D) |
| top-up | `fires: false`; the largest sd(ln r_d) is 0.1798 (R), below 0.22 |

A frozen-tree consequence, stated now: p_beyond_at_1.30 is 0.0001, below 0.8. So any `BEYOND-CHEAPER` or
`BEYOND-COSTLIER` verdict on F carries the note `LOW-POWER` (§6.4).

## 2026-11-01 · S2: predictions before unblinding (§9.4 step 6; SPEC §11 restated unchanged)

Predicted cells per hypothesis; "—" means the hypothesis makes no prediction. Observed and verdict columns
stay empty until §9.5.

| row | quantity (F unless noted) | H0-WINDOWS | H0-MEAN | H1 CONTROL-RULE | H2a BEYOND-CHEAPER | H2b BEYOND-COSTLIER | observed | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | θ_E (EM/band, zero) | hi < δ | lo > δ (GB-1 per-draw 2.16–3.57) | lo > δ | lo > δ | lo > δ | | |
| 2 | θ_M (EM/band, mean), or Δ_M if G-MDENOM fires | — | hi < δ (Δ_M: hi ≤ ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | lo > δ (Δ_M: lo > ε_M) | | |
| 3 | θ_R (RT/band, zero) | — | — | inside [0.877, 1.140] | lo > 1.140 (≈ 1.30 if the GB-2c residual transfers) | hi < 0.877 | | |
| 4 | band vs RT prediction interval | — | — | inside or outside | below | above | | |
| 5 | θ_T (EM_T/band, zero), read after CONTROL-RULE: EM_T costlier | — | — | lo > δ (`T-QUANTITY`) if the read weight is what matters and EM_T inherits EM's mispricing | — | — | | |
| 5b | θ_T, EM_T cheaper than the band | — | — | hi < 1/δ (`T-CHEAPER`) if the read weight matters and the move to text-position, summed matching over-corrects | — | — | | |
| 5c | θ_T, EM_T prices the band | — | — | inside [0.877, 1.140] (`T-POSITIONS-OR-SCHEME`) if the position set or scheme, not the read weight, separates RT from GB-1's EM | — | — | | |
| 6 | power on D: `p_control_rule_at_1`, `h2_reachable_at_1.30` | — | — | ≥ 0.8 | `h2_reachable_at_1.30` true needs s < 0.13 | same | | |
| 7 | N(EM)/N(band) on C (summed over layers) | — | — | ≈ θ_E (realized perturbation explains the EM gap) | < θ_E | > θ_E | | |
| 8 | dose slope b of ln c on ln N | — | — | > 0 | > 0 | > 0 | | |
| 9 | band's N_eq / N(band) (F3) | — | — | ≈ 1 | < 1 | > 1 | | |
| 10 | θ for RT_all (exploratory) | — | — | ≈ θ_R | ≈ θ_R | ≈ θ_R | | |
| 11 | θ for spec (exploratory) | — | — | > 1 | > 1 | > 1 | | |
| 12 | Haar/band (D) | 0.01–0.07 (GB-1 per-draw 0.012–0.061) | same | same | same | same | | |
| 13 | topenergy32_mean vs topenergy32 (exploratory) | — | mean ≪ zero | — | — | — | | |
| 14 | native mask mode (text label, image label, r_prior, r_self) and which run is the decision run | — | — | — | — | — | | |
| 15 | session 2: θ_R on O3 | — | — | inside [0.877, 1.140] (weight-only residual 1.080) | — | — | | |

Copied byte for byte from `SPEC.md` lines 1523–1544 at commit `a72ac68ef`. Nothing in the grid was changed.

## 2026-11-01 · S2: R3 and R4 decisions (§9.4 step 7; frozen rules, decided before unblinding)

- **R3 does not run.** Its rule: run R3 iff the decision run's mode is not `causal` or G-MASK returned
  `MASK-DOES-NOT-COUNT`. R2's native mode is `causal` (text label CAUSAL, d_before 0.0; image label
  IMAGE-CAUSAL, r_prior 0.0; both positive controls fired, d_after 29.80 and r_self 0.3706). G-MASK passes,
  with `r3_required` false and `mask_unknown` false. R2 is the decision run. No `MASK-UNKNOWN` note.
- **R4 does not run.** Its rule (§6.5): run R4 iff sd(ln r_d) on D exceeds 0.22 for any of the four confirmatory
  families. The values are E 0.1751, M 0.0927, R 0.1798 and T 0.1721, all at or below 0.22.
  `thresholds.json → topup.fires` is false. No draws are added, and the power figures stay at D = 40 (E, M) and
  39 (R, T).
- So `thresholds.json` from the R2 discovery phase above is final. No second launch was needed in this session.

## 2026-11-01 · S2: thresholds sha256 before unblinding (§9.4 step 8; G-SEAL's timestamp; times UTC, 2026-11-02)

sha256(studies/realizednull/results/pg1_full_a1/thresholds.json) = abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3

- Final: R3 and R4 are not due, so this is the R2 discovery phase's `thresholds.json`, committed in `512f89b8e`.
  `discovery.json → thresholds_sha256` carries the same value. The run files' sha256 set (229 files) equals
  `discovery.json → inputs` at the time of this entry.
- Nothing under `sealed/` has been synced, read or summarized. The unblinding is S3's (§9.5).

## 2026-11-01 · S3: the unblinding, F sample check, verdict and numbers (§9.5 steps 1–3; times UTC, 2026-11-02)

**Precondition (step 1).** `git log -p studies/realizednull/JOURNAL.md` shows commit
`bdc0f4b85ff0667d05bfab32e57e4ce5d446f981` (2026-11-02T06:43:24Z) adding the line with
`abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`; `shasum -a 256 thresholds.json` prints the same
value. Before the sync, the 229 run files outside `sealed/` hashed equal to `discovery.json → inputs` (scratch
check with the script's own `input_hashes`).

**Sync, 06:46:56–06:47:03Z.** `aws s3 sync s3://pg-lineage-769063704696/results/realizednull_pg1_full_a1/out/
studies/realizednull/results/pg1_full_a1/ --exclude "*" --include "sealed/*" --profile fuelos --region us-east-1`.
It brought 214 files, 118 MB: `sealed/window_nll_confirm.jsonl` (212 arms × windows 98–195), `sealed/corpus_f.json`
and 212 files under `sealed/samples/`. 218 arms minus the 3 unconstructed `rt2x` arms minus the 3 K1 arms (scored on
0–97 only) gives 212.

**The one unblinding (step 2), 06:47:08–06:47:09Z.** From the worktree root:
`python3 scripts/realizednull_analyze.py --run-dir studies/realizednull/results/pg1_full_a1 --phase unblind
--thresholds-sha256 abf25fbcf8cc2277093a52a634261801a32fae7f4fd9eaf2241a2e56384b98e3`. Exit 0. G-SEAL passed, the
229 run-file hashes matched discovery, `thresholds.json` re-derived from `discovery.json → gates_input`, and draw
validity matched. It wrote `verdict.json` (sha256 `63663941…af97`), `registry.json` (`eda3a87c…a82a`) and
`exploratory.json` (`12d24707…efef5`). Analysis commit `a80446570` (dirty only by untracked files).
`sealed/window_nll_confirm.jsonl` sha256 `4dcea606…893e`. The script printed the label, the notes and the four θ on
stdout. No number was written into this journal or any file before the sample check below.

**F sample check (step 3), answered before any number was written down.** Files
`sealed/samples/{none,band,em_s3,rt_s0,emt_s0,band_mean,em_mean_s0,topenergy32_mean,topsigma32_mean,topenergy32}.json`,
three windows each (max-Y, min-Y and the common window 98). Every window named is in F = 98–195. A scratch script
checked every position of every window against `sealed/window_nll_confirm.jsonl`.

1. **Input.** Yes, in all 30 windows. Every `text_seen` starts `<image>×256 <bos>` and ends with `"\n"`.
   Window 98 reads `<image>×256 <bos> negated these advantages — a problem the British Admiralty frequently
   acknowledged but never countered … as the war was settled entirely on\n`.
2. **Scored positions and targets.** Yes. Every window has n_text = 512 and 511 = n_text − 1 scored positions,
   `pos` 0–510 (absolute positions 257–767). The joined target strings equal the window text after its first
   token: window 98's first token is ` neg` and its targets start `ated`, `▁these`, `▁advantages`, `▁—`, `▁a`;
   window 180's first token is `\n\n\n` and its targets start `▁Despite`, `▁the`. The trailing `"\n"` is input,
   not a target.
3. **Logged value.** Yes, the model's log-softmax at the target. Every log p ≤ 0 under `none` and under the arm;
   at every position p(top-1) ≥ p(target); where the top-1 token is the target, |ln p(top-1) − log p| ≤ 1.71e-7.
   The per-position sums reproduce `sealed/window_nll_confirm.jsonl` for both `none` and the arm to at most
   2.44e-4 nats per window (fp32 summation; `em_s3` window 180). Each file's stored Y equals
   (NLL_arm − NLL_none) / ntok, and each stored `n_right` equals the count of top-1 hits.
4. **A right and a wrong target per file.** Yes. In every window both `none` and the arm have between 44 and
   263 top-1 hits of 511. Window 98 under `none`: 192 of 511 right. Right: position 269, target `▁never`, log p
   −1.7889, top-1 `▁never` p 0.1671. Wrong: position 257, target `ated`, log p −5.3980, top-1 `ati` p 0.4074.
   Per arm, the arm's own pair at window 98:

   | arm | Y(98) | right (position, target, log p arm, top-1 arm p) | wrong (position, target, log p arm, top-1 arm p) |
   |---|---|---|---|
   | band | 0.22160 | 269, `▁never`, −2.1626, `▁never` 0.1150 | 257, `ated`, −4.2530, `ir` 0.2521 |
   | em_s3 | 0.44954 | 269, `▁never`, −1.3227, `▁never` 0.2664 | 257, `ated`, −6.0055, `ati` 0.6421 |
   | rt_s0 | 0.10850 | 269, `▁never`, −1.7846, `▁never` 0.1679 | 257, `ated`, −5.8118, `ati` 0.4441 |
   | emt_s0 | 0.66713 | 269, `▁never`, −1.5732, `▁never` 0.2074 | 257, `ated`, −6.3453, `ati` 0.8540 |
   | band_mean | 0.00857 | 269, `▁never`, −1.9268, `▁never` 0.1456 | 257, `ated`, −5.4715, `ati` 0.4029 |
   | em_mean_s0 | 0.09636 | 269, `▁never`, −2.2297, `▁never` 0.1076 | 257, `ated`, −5.0489, `ati` 0.4498 |
   | topenergy32_mean | 0.14555 | 269, `▁never`, −1.9828, `▁never` 0.1377 | 257, `ated`, −6.0819, `ati` 0.2810 |
   | topsigma32_mean | 0.35903 | 272, `▁the`, −0.3774, `▁the` 0.6857 | 257, `ated`, −4.6225, `ati` 0.2698 |
   | topenergy32 | 5.12773 | 272, `▁the`, −0.4104, `▁the` 0.6634 | 257, `ated`, −4.6123, `itive` 0.6143 |

   Under `topenergy32` the top-1 hit count falls to 44–56 of 511 in its three windows (187–233 under `none`), the
   positive control's dead-model signature. `band_mean`'s min-Y window is 123 with Y = −0.04891: the band's
   mean-ablation lowers the NLL there (234 of 511 right against 233 under `none`). Over F, `band_mean` has Y < 0
   on 24 of 98 windows. `none`'s file repeats window 98 three times, since Y(none) = 0 everywhere.

**Verdict (decision run R2, native mode `causal`, no `MASK-UNKNOWN`): `BEYOND-COSTLIER`, notes `[LOW-POWER]`.**
`numbers.stopped_at` is null: the tree reached step R and returned a verdict there. Step T is read only after
`CONTROL-RULE`, so it added no note. No `SEAL-BROKEN` (G-NOLEAK found 0 leaks at discovery).

- Step E passes: lo(I_E) 2.1008 > δ 1.1404.
- Step M passes: G-MDENOM did not fire (frozen on D), so θ_M decides; lo(I_M) 11.0043 > δ.
- Step R: hi(I_R) 0.4801 < 1/δ 0.8769, so the side is COSTLIER. G-PSEUDO passed (f_H2 0.0256 ≤ 0.10). x_band
  −1.7823 is above PI.hi −2.2667, so `BEYOND-COSTLIER`.
- `LOW-POWER`: p_beyond_at_1.30 = 0.000113 < 0.8 (§6.4). This is the frozen power for H2's registered size,
  θ_R = 1.30 on the cheaper side; `h2_reachable_at_1.30` is false (ln 1.30 = 0.2624 < t·s·√(1+1/D) = 0.3685).

**Confirmatory statistics on F = windows 98–195 (98 windows).** θ = geometric mean of per-draw r_d; decision
interval = hull of the log-t interval and the two-way percentile bootstrap (10,000 replicates, seed 20261101).
Costs in nats per token.

| stat | family / comparator | draws | c_F comparator [95% CI] | geo. mean c_F draws | θ on F [decision interval] | log-t part | bootstrap part (degenerate) | sd(ln r_d) F | leave-one-out θ range F | θ on D [interval] | systematic \|ln θ_F − ln θ_D\| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| θ_E | em / band (zero) | 40 | 0.168254 [0.160329, 0.176284] | 0.379811 | **2.2574 [2.1008, 2.4229]** | [2.1449, 2.3757] | [2.1008, 2.4229] (0 of 10000) | 0.1597 | 2.2380–2.2755 | 2.2726 [2.0670, 2.4905] | 0.0067 |
| θ_M | em_mean / band_mean (mean) | 40 | 0.008710 [0.006015, 0.011207] | 0.123293 | **14.1560 [11.0043, 20.1917]** | [13.7544, 14.5694] | [11.0043, 20.1917] (0 of 10000) | 0.0900 | 14.0875–14.2153 | 25.6786 [15.0806, 77.8571] | 0.5955 |
| θ_R | rt / band (zero) | 39 | 0.168254 [0.160329, 0.176284] | 0.074953 | **0.4455 [0.4122, 0.4801]** | [0.4232, 0.4689] | [0.4122, 0.4801] (0 of 10000) | 0.1581 | 0.4420–0.4497 | 0.4255 [0.3804, 0.4724] | 0.0458 |
| θ_T | emt / band (zero) | 39 | 0.168254 [0.160329, 0.176284] | 0.537530 | **3.1947 [2.9779, 3.4302]** | [3.0372, 3.3604] | [2.9779, 3.4302] (0 of 10000) | 0.1560 | 3.1574–3.2161 | 3.2436 [2.9648, 3.5449] | 0.0152 |

- Δ_M is not formed (`numbers.stats.Delta_M` null). δ = 1.140390, 1/δ = 0.876893, ε_M = 0.002.
- Per-draw r_d on F (range over counted draws): em 1.6509–3.1597; em_mean 12.0279–17.1057; rt 0.3101–0.5993; emt
  2.4798–4.9952. Every r_d with its window CI is in `GRID.md`'s per-draw table, from `verdict.json → families.<f>.F`.
- RT prediction interval on F (§6.4): over 39 counted RT draws m = mean ln c_F(rt_d), s = 0.1581, t = 2.0244;
  PI = [−2.9151, −2.2667], i.e. costs [0.05420, 0.10366]. x_band = ln 0.168254 = −1.7823, 0.4844 above PI.hi (the
  band costs 1.623× the PI's upper cost).
- Excluded draws (G-GEN on D, cost not read): `rt_s6` has r_F 0.6198 and `emt_s6` 3.0423; both are inside their
  families' ranges.
- Independent recomputation (scratch, from `sealed/window_nll_confirm.jsonl` alone): θ_E 2.25736, θ_M 14.15602,
  θ_R 0.44547, θ_T 3.19475, PI and x_band equal to `verdict.json` to the printed digits.

**Thin denominator beside θ_M (absolute mean-ablation costs).** c_F(band_mean) = 0.008710 [0.006015, 0.011207];
c_D(band_mean) = 0.005255 [0.001545, 0.009017]. The EM_mean twins: geometric mean c_F 0.123293 (range 0.104758–
0.148984 over 40 draws); on D 0.134953. Other mean-ablation rows on F: rt_mean geometric mean 0.036784 (5 draws),
spec_mean 0.031801 (3), haar_mean 0.005689 (3; draws 0.004229, 0.005159, 0.008437), topsigma32_mean 0.442918,
topenergy32_mean 0.196745. On F the bootstrap has 0 degenerate replicates for M (26 of 10,000 on D). θ_M moved
from 25.68 on D to 14.16 on F (systematic term 0.5955 in log), the largest D-to-F change of the four, and almost all
of it is the denominator (0.005255 → 0.008710); the numerator moved 0.1350 → 0.1233. c_F(band_mean) stays above
max c_D(haar_mean) 0.007720.

**Power beside `LOW-POWER`** (from N1's `power_figures`, `infra/pg/realizednull_core.py:698`):
- Frozen (`thresholds.json → power_by_family.R`, s_D 0.1798, D 39): p_beyond_at_1.30 = 0.000113; p_lo_at_1.30 =
  0.9942; h2_reachable_at_1.30 false; smallest θ the PI clause admits = 1.4456.
- EXPLORATORY, dated 2026-11-02: power at the observed effect size. The costlier side at θ_R = 0.44547 has the same
  probability as the cheaper side at 1/0.44547 = 2.2448 (the formula is symmetric in ln θ). Calling
  `power_figures(0.1797568743508385, 39, 1.1403901741456126)` with the module's `THETA_H2` set to 2.2448 gives
  p_beyond = 1.000000 (and 1.000000 with s_F 0.1581). This does not change the frozen note; it states that the
  observed effect is far outside the size the frozen power was computed for.

**Gates on F.** The unblind recomputes G-ID1/G-ID3 on 98–195 and G-BOOT on F; every other gate reads D, C, 0–97
or the job side by rule, and its value in `verdict.json` equals the discovery entry above (scratch comparison:
only G-ID1, G-ID3 and G-BOOT:M differ).

| gate | value on F | rule | pass |
|---|---|---|---|
| G-ID1 | max \|Y(ident_zero)\| on 98–195 = 0.0 | ≤ 1e-3 | yes |
| G-ID3 | max \|Y(ident_mean)\| on 98–195 = 0.0 | ≤ 1e-3 | yes |
| G-BOOT:E / M / R / T | 0.0 / 0.0 / 0.0 / 0.0 | ≤ 0.01 | yes ×4 |
| every gating gate of §6.4 (G-ENV, G-PRE1–4, G-ID2, G-SCALE, G-POS; E, M, R, T families) | as in the discovery entry | §6.1 | yes |
| non-gating failures | G-GEN:rt [6], G-GEN:emt [6] (draws do not count); G-REACH:rt2x and G-EXHAUST:rt2x (excluded from G-DOSE) | — | as at discovery |

**Arm costs, D and F** (`verdict.json → arms`; nats per token [95% window CI], ppl):

| arm | c_D [95% CI] | ppl_D | c_F [95% CI] | ppl_F |
|---|---|---|---|---|
| none | 0 | 22.9027 | 0 | 21.7590 |
| band | 0.171710 [0.160714, 0.183164] | 27.1932 | 0.168254 [0.160329, 0.176284] | 25.7461 |
| band_dup | 0.171710 [0.160714, 0.183164] | 27.1932 | 0.168254 [0.160329, 0.176284] | 25.7461 |
| band_zt | 0.170882 [0.159874, 0.182317] | 27.1707 | 0.168406 [0.160462, 0.176467] | 25.7500 |
| band_mean | 0.005255 [0.001545, 0.009017] | 23.0234 | 0.008710 [0.006015, 0.011207] | 21.9494 |
| ident_zero, ident_mean | 0 | 22.9027 | 0 | 21.7590 |
| topenergy32 | 6.594352 [6.230366, 6.981349] | 16740.8831 | 6.529848 [6.244548, 6.848298] | 14911.3228 |
| topsigma32 | 4.132766 [4.037162, 4.240188] | 1427.9887 | 4.312820 [4.202220, 4.435075] | 1624.3264 |
| bottomsigma32 | 0.000124 [−0.000601, 0.000853] | 22.9056 | 0.000020 [−0.000417, 0.000465] | 21.7594 |
| anti32 | 4.101660 [3.948124, 4.255390] | 1384.2538 | 4.454844 [4.352099, 4.560581] | 1872.2043 |
| topenergy32_mean | 0.193280 [0.181407, 0.205107] | 27.7861 | 0.196745 [0.188763, 0.204924] | 26.4901 |
| topsigma32_mean | 0.401412 [0.370503, 0.432605] | 34.2152 | 0.442918 [0.420184, 0.466732] | 33.8841 |
| none_causal / none_bidir / none_prefixlm | 0 / 0.512540 / 0.198822 | 22.9027 / 38.2368 / 27.9406 | not scored on F (K1 scores 0–97) | — |

**Exploratory families on F** (EXPLORATORY; θ against the family's own operation's band):

| family | op / comparator | draws counted | geo. mean c_F | θ on F [interval] | sd(ln r_d) F | θ on D [interval] |
|---|---|---|---|---|---|---|
| spec | zero / band | 5 of 5 | 0.373175 | 2.2179 [1.6929, 2.9058] | 0.2176 | 2.3370 [1.8060, 3.0241] |
| rtall | zero / band | 5 of 5 | 0.066645 | 0.3961 [0.3352, 0.4680] | 0.1344 | 0.3724 [0.2986, 0.4645] |
| rthalf | zero / band | 3 of 3 | 0.035578 | 0.2115 [0.1389, 0.3218] | 0.1691 | 0.2020 [0.0972, 0.4196] |
| rt2x | zero / band | 0 of 3 | — | not formed (not constructed) | — | — |
| haar | zero / band | 5 of 5 | 0.004641 | 0.0276 [0.0125, 0.0609] | 0.6382 | 0.0330 [0.0145, 0.0752] |
| em_zt | zero_text / band_zt | 5 of 5 | 0.393632 | 2.3374 [1.8440, 2.9629] | 0.1910 | 2.3733 [1.8499, 3.0449] |
| rt_zt | zero_text / band_zt | 5 of 5 | 0.075356 | 0.4475 [0.3442, 0.5818] | 0.2114 | 0.4415 [0.3540, 0.5505] |
| rt_mean | mean / band_mean | 5 of 5 | 0.036784 | 4.2234 [3.2662, 6.0752] | 0.0604 | 7.5113 [4.5018, 22.9385] |
| spec_mean | mean / band_mean | 3 of 3 | 0.031801 | 3.6513 [1.6107, 8.2771] | 0.3295 | 5.8702 [2.4544, 18.4365] |
| haar_mean | mean / band_mean | 3 of 3 | 0.005689 | 0.6531 [0.2700, 1.5798] | 0.3556 | 1.3367 [0.7589, 4.4098] |

- §3.7 on F (`exploratory.F`): the GB-2c rule with realized perturbation, N(EM)/N(band) on C = 2.3297 (median over
  40 draws, range 2.181–2.450), is inside θ_E's F interval [2.1008, 2.4229]: label MECHANISM-EXPLAINS. The dose fit
  of ln c_F on ln N over 42 RT and RT_half draws: slope b = 1.0730, draw-bootstrap interval [−0.2523, 1.2857]
  (0 degenerate); a = −22.9246; the band's N_eq / N(band) = 2.1254 (2.2188 on D).
- BH table on F (q = 0.10, against `band` zero for every arm): every multi-draw and single arm rejects except
  `band_zt` (ratio 1.0009, p 0.6455) and `rt2x` (not formed). `topenergy32_mean`/`topenergy32` on F = 0.0301
  (0.0293 on D).

**Two readings for the critic (EXPLORATORY, dated 2026-11-02; scratch computations from `verdict.json`, nothing
re-ruled).**
- Cost per unit of realized perturbation. θ_F divided by the family's median N(draw)/N(band) on C
  (`N.bases.<arm>.C_sum`): em 2.2574 / 2.3297 = 0.969; emt 3.1947 / 2.8676 = 1.114; rt 0.4455 / 1.0001 = 0.445;
  rthalf 0.2115 / 0.4997 = 0.423; rtall 0.3961 / 0.8992 = 0.440; haar 0.0276 / 0.1305 = 0.211. The band (1 by
  definition), EM and EM_T lie within 0.97–1.11 of one cost per unit N; the three RT families lie at 0.42–0.45.
  So at matched N the band costs more than the RT draws, but no more per unit N than random energy-matched
  subspaces. §1.2's scope note applies: every RT draw lies inside one top-m* or bottom-m* eigenspace of the
  all-position Gram per layer, and these draws are cheap per unit N.
- The operation reverses the order. Under mean-ablation the RT_mean draws cost 4.2234 [3.2662, 6.0752] times
  band_mean (5 draws; 7.51 on D). Per `exploratory.F.zero_vs_mean`, mean-ablation keeps 0.0087 of the band's
  0.1683 zero-ablation cost (5%; text-position mean part 0.1597), and keeps 0.0371 of `rt_s0`'s 0.1008 (37%).

**Figures (step 5), 06:54Z.** `python3 scripts/realizednull_figures.py --verdict
studies/realizednull/results/pg1_full_a1/verdict.json --out studies/realizednull/figures` (exit 0; the script requires
`--verdict`, and its default output is `figures/` beside `verdict.json`, so `--out` puts them under
`studies/realizednull/figures/`). F1–F5, PNG and PDF. Opened all five PNGs: each title states the number on the panel
(F1 θ_R 0.445 [0.412, 0.480]; F2 θ_M 14.156 [11.004, 20.192]; F3 b 1.07 [−0.25, 1.29], N_eq/N 2.125; F4 RT summed N
on C median 1.0001, range [0.9954, 1.0047]; F5 ppl(none) 22.0289), and each footer carries the run, job commit
`a86433439d4c`, analysis commit `a804465703ee` (dirty) and the thresholds sha256. Labels from `registry.json`: F1, F2
CONFIRMATORY; F3 EXPLORATORY; F4, F5 DISCOVERY. In F3 two of the three RT_half points overlap (ln c −3.442 and
−3.425).

**Open.** The verdict is read by the critic before anything is believed (§9.5 step 6). `RESULT.md` is not written.
§9.5 step 7: `BEYOND-COSTLIER` with no M note meets §3.8's condition for session 2; that step follows the critic.

## 2026-11-01 · S3: session-2 code merged; test gate; liveness (§9.5 step 8; times UTC, 2026-11-02)

- `git merge --no-ff science/realizednull-q14` → `1aa1bb792` ("realizednull: merge session-2 code (N7, N8, N9)").
  Six new files (N7, N8, N9, the input-hash table, 26 tests, `HANDOFF_q14.md`); no run file touched.
- Five-file gate on the merged tree: **191 passed**, 1 warning (as in `HANDOFF_q14.md`), 244.6 s. `verdict.json` and
  `thresholds.json` hash as before (`63663941…af97`, `abf25fbc…98e3`).
- 07:00:24Z: `pg ps` printed "no pg-lineage instances running -> $0 GPU spend". `pg audit`: 0 running, 1 orphan
  reaper, `pg-reap-i-008df0960e7fd78f2` (R2's terminated instance), left alone.
- Session 2: code merged, not rented. §9.5 step 7 is decided after the critic. `HANDOFF.md` rewritten.

## 2026-11-01 · S3: closeout after the critic (§9.5 steps 6–8, §9.9; times UTC, 2026-11-02)

**What changed.** The critic's result review landed (different model, Opus 5.5, read-only; copied unchanged as
`critic_result_review_2026-11-02.md`, sha256 `59e0a8a7…f853`). It recomputed every verdict number from the per-window
NLL and found none different. The coordinator's closeout decisions were applied:

- The frozen label stands: `BEYOND-COSTLIER`, note `LOW-POWER`. `RESULT.md` reports it as such, states R1–R7, and
  does not call the band special.
- `scripts/realizednull_closeout.py` (new) reads `verdict.json`, `registry.json`, `arm_stats.json`, `thresholds.json`,
  `metrics.json` and `pg1_gencal_a1/gencal.json` and writes `results/pg1_full_a1/closeout_2026-11-02.json` (sha256
  `ee9bc745…7d96`, 735 registry rows). Command: `python3 scripts/realizednull_closeout.py --run-dir
  studies/realizednull/results/pg1_full_a1 --gencal studies/realizednull/results/pg1_gencal_a1/gencal.json`.
  Its power section reproduces the frozen p_beyond_at_1.30 (0.00011278915585779269) before computing the value at
  the observed effect, 1.000000. Its per-unit, spectral, zero/mean, band_mean-floor, Δ_M and D-match numbers equal
  the critic's to the printed digits (EM 0.966, EM_T 1.110, spec 1.183, RT 0.445, RT_all 0.440, RT_half 0.423;
  RT top-eigenvector weight 0.052–0.097 at layers 1–13; band mean offset 0.948; Δ_M 0.1303 on D and 0.1151 on F;
  RT N ratio on D median 0.9777, 39 of 39 below 1).
- `CLAIMS.md`: C1, C7, C7a, C9, C14, C15 and C16 revised; C14 split into C14 (DISCOVERY) and C14a (EXPLORATORY);
  C18, C18a, C19, C20, C20a and C21 added. No claim deleted. C1's string leaves, C7's bool and every closeout number
  now have registry rows; the F values of `rt_s6` and `emt_s6` and the four `systematic` terms are relabelled
  EXPLORATORY beside their old CONFIRMATORY label.
- `SPEC.md` §0.4: post-unblinding amendments U1 (G-MDENOM's condition), U2 (no registered effect size for the
  costlier direction), U3 (RT's spectral placement unmatched), marked found after unblinding, frozen rule decided,
  filed for the successor.
- Figures: `scripts/realizednull_figures.py` takes `--titles <closeout JSON>`. F1, F2 and F4 retitled to the
  findings, F3's caption states the slope interval [−0.25, 1.29], the 3 RT_half draws and RT2x's absence, every
  footer names the code tag. All five regenerated from `verdict.json` and opened. `python3 -m pytest
  scripts/test_realizednull_scripts.py -q`: 10 passed, 1 warning (the existing scipy precision warning).
- `RESULT.md` written; `README.md` and `HANDOFF.md` rewritten.

**Corrections to the brief, from the artifacts.** 1/2.2574 is 0.4430, not 0.4429. The top-eigenvector weight for
the band, EM, EM_T and spec at layers 1–13 spans 0.17–0.53 (EM 0.177, spec 0.169), not 0.18–0.53; Haar frames carry
0.012–0.017. The three launches add to about 2.6 `g6.xlarge` instance-h (smoke ≤ 0.33, gencal 0.39, R2 1.88, from
the launch and termination times above), about $2.1, not 3.3 GPU-h; under $3 holds.

**Session 2.** Not run (RESULT.md R7): the frozen action for `BEYOND-COSTLIER` is unsupported by these artifacts,
and G-SCALE at 14B reads 4.13 on D on GB-3's banked numbers (`HANDOFF_q14.md`), against the floor of 5. The 4.13 was
not recomputed here; no S3 object was downloaded.

**Liveness.** 07:34:10Z `pg ps`: "no pg-lineage instances running -> $0 GPU spend". 07:34:16Z `pg audit`: 0 running,
1 orphan reaper, `pg-reap-i-008df0960e7fd78f2` (R2's terminated instance; it deletes itself after firing). No vast
rental exists for this study.

**Open.** A committed sha256 manifest of the 406 untracked sample files and `sealed/corpus_f.json` (critic F-10) was
not written. The study is closed; a successor is a new pre-registration (RESULT.md, "Successor questions").

## 2026-11-02 · S4a: N1's gates() and N5 read a session-2 run (the q14 parameter set)

**What changed.** Commit `9ad20cfa8559e799d464b0dc3a04f8925783de11` on `science/realizednull` (four files):

- N1 (`infra/pg/realizednull_core.py`). Two family parameter sets, PG1 and `family_params("q14")`, selected from
  env.json by `family_of`. Each set holds: G-ENV's attention, the q_proj input width and the K/width floor of
  G-EMATCH, the layer count, the families a run must contain with each draw count's env.json → args key, the
  constructed families, G-SCALE's range, the run gates the verdict reads first, and the preflight reference numbers.
  The q14 set reads GB-3's numbers from `research/gutenberg_gb3_verdict.json` by key path (`key_path`), when the set
  is built, not at import; the vast box ships `infra/`, `configs/` and `scripts/` only, and the cell imports N1.
  - `gates(job_metrics, discovery, params=PG1)` reads the set: attention, preflight, floor, constructed families,
    G-SCALE range. The PG1 preflight (G-PRE0–4) moved unchanged into `_pre_gb1`. It reads GB-1's numbers from PG1.
  - For q14, `_g14pre` evaluates G14-PRE a second time, from `job_metrics → ppl_R` and the cell's `g14pre.json`, with
    GB-3's numbers from the q14 set.
  - `verdict(stats, gates, thresholds, params=PG1)` reads the set's `run_gates`; for q14, G14-PRE takes the place
    of G-PRE1–4.
- N5 (`scripts/realizednull_analyze.py`).
  - `read_run` picks the set.
  - `load_run` takes draw counts from the set's args keys. It refuses a run that is missing a draw of a listed
    family (neither run nor skipped), or that holds a draw of a family outside the list. For q14 it adds
    `g14pre.json` to job_metrics.
  - `validity` and `pivots` use the set's floor and constructed families; discovery and unblind iterate over the
    run's families.
  - The preflight record and the F5 block carry G14-PRE for q14. F3's layer count comes from the band's N_T, which
    `N_section` checks against the set.
- N7 (`infra/vast/cells/realizednull_q14.py`). env.json gains `"family": "q14"`. The cell has not run.
- Tests (`infra/vast/cells/test_realizednull_q14.py`, 3 new):
  - `test_family_parameter_set_from_env_json`;
  - `test_gates_on_a_q14_run_pass_and_each_registered_input_fails` (27 failing inputs);
  - `test_analysis_reads_a_q14_run_directory`. It builds a full-cell out/ with N7's own writers. Discovery runs end
    to end, and unblind refuses an uncommitted sha256. With the sha256 committed, unblind reaches the planted
    CONTROL-RULE with note T-QUANTITY.

**The q14 parameter set.**

| field | value | source |
|---|---|---|
| attention (G-ENV) | `sdpa` | §3.8, GB-3's `v1_ablation.py:96` |
| width, layers | 5120, 48 | §3.8 (typed; N7's `D_MODEL`, `N_LAYERS`, tested equal) |
| G-EMATCH floor | 32/5120 = 0.00625 | K / width |
| families | PG1's minus `rtall`; constructed `rt`, `rthalf`, `rt2x`, `emt` | §3.8 |
| G-SCALE | [5, 500] | §6.1, unchanged |
| run gates | G-ENV, G14-PRE, G-ID1, G-ID3, G-ID2, G-SCALE, G-POS | §6.1, §3.8 |
| ppl rel tol | 0.001 | `reproduction_gate.tol` |
| reproduction arms | 10 GB-3 arms | `reproduction_gate.checked` |
| band ΔNLL reference | 0.02412969044657522 | `dnll.core32[0]` |
| E/C reference | 5.516048806709715 | `E_over_C[0]` |
| E/C bases | energymatched32_s3–s5 → em_s3–s5 | `fresh_draw_arms.ematch` |
| windows | 0–97 | `n_windows` (98) |
| band ΔNLL and E/C tolerances | max(0.002, 2%), 5% | §6.1 (typed) |

**Why.** `HANDOFF_q14.md`, "Not settled" item 3: G-ENV expected `eager`, G-PRE1–4 used GB-1's numbers, the G-EMATCH
floor was K/2048, and `CONSTRUCTED` held `rtall`, so `gates()` and N5 raised on a session-2 run. §3.8 states which
reference numbers and shapes apply to O3. Every §6 rule is unchanged.

**Readings of the spec made in code (before any session-2 data).**
1. G-PRE1–4 have no label for a G14-PRE miss, and §6.6 registers no response to one. N1 reads G14-PRE as a run
   gate, labelled `RUN-DOES-NOT-COUNT (G14-PRE: <failing parts>)` like G-PRE2–4. A full cell that misses G14-PRE
   stops with `stopped` in metrics.json, and N5 refuses a stopped run. So on any run N5 accepts, N1's G14-PRE is a
   second evaluation of the cell's: it raises if `g14pre.json` holds different run numbers, references or outcome
   (rel 1e-9). This also checks the cell's typed GB-3 constants against the verdict JSON.
2. GB-3's per-arm ppl rows are in `v1abl_rows.json`, which is on S3 and not in the repo. N1 takes them from
   `g14pre.json → rows.<arm>.gb3_ppl`, as the cell recorded them; the cell asserts that file's sha256 against
   `realizednull_q14_inputs.json`. N1 checks that the arm set equals `reproduction_gate.checked`.
3. N1 computes band ΔNLL and E/C from ppl_R. Every window has the same ntok (511 at 14B), so mean per-window ΔNLL =
   ln(ppl(arm)/ppl(none)). This equals the cell's `run_e_over_c` to float precision.
4. `thresholds_from_controls()` is unchanged and takes no parameter set. Every number it reads is from §6.2 (δ0, α,
   s*, the ε_M rule), and §3.8 keeps those. The other two are THETA_GB1 = 2.842 (the alternative in power_E and
   power_T, from GB-1) and THETA_H2 = 1.30; §3.8 does not register either again for 14B. Open.
5. N3's env.json has no family field. `family_of` identifies pg1 by `base` = `google/paligemma-3b-pt-224@<sha>`;
   R2's env.json reads as pg1. A q14 env.json must also give `d_model` 5120 and `n_layers` 48.

**Checks.**
- Five-file gate: **194 passed** (191 + 3), 1 warning (the existing scipy precision warning), 251 s.
- `python3 scripts/realizednull_analyze.py --synthetic all`: 65 of 65 ok.
- **pg1 path on R2.** Discovery and unblind ran with the changed code on a scratchpad copy of
  `results/pg1_full_a1`; no repo file was written.
  - thresholds.json is byte-identical (sha256 `abf25fbc…98e3`).
  - discovery.json is identical except `inputs`. The copy also holds `closeout_2026-11-02.json`, written after
    discovery.
  - verdict.json is identical in every key except `provenance.run_dir` and `provenance.analysis`:
    `BEYOND-COSTLIER`, `LOW-POWER`.
  - exploratory.json and controls.json are byte-identical.
- **Mutation check.** Each of 12 planted bugs failed a new test:
  - q14 attention `eager`;
  - the K/2048 floor at q14;
  - `rtall` constructed at q14;
  - no E/C check;
  - the verdict reading PG1's run gates;
  - key path `dnll.core32[1]`;
  - a fixed 0.01 band tolerance;
  - G-SCALE floor 4;
  - N5 not reading `g14pre.json`;
  - N5's `gates()` without the set;
  - N5's `verdict()` without the set;
  - the cell's env.json without `family`.
- `grep -n "try:\|except"` over the four files: exit 1. pyflakes: clean.

**Open.**
- N6 (`scripts/realizednull_figures.py`) F5 still draws GB-1's band (`preflight.gb1_ppl_none`), so it raises on a
  q14 verdict.json. Not in this lane.
- THETA_GB1 for the 14B power figures (reading 4).
- On GB-3's banked numbers, G-SCALE at 14B is 4.13 on D, below the frozen floor of 5 (`HANDOFF_q14.md` item 1). It
  is unchanged here. The q14 gate test registers 4.13 as a failing input.
- `HANDOFF_q14.md` items 1, 2, 4, 5 and 6 are not touched.

## 2026-11-02 · S4c: preflight, test gate, plan and rental (§9.6 steps 4–6; times UTC)

Executor session S4c, worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD `a77ea3db9`
(`HEAD:infra` = `1d4fc7e1cc99a6ef6e477ce204839e880ca69c3d`). Nothing under `out/sealed/` or any `sealed/` prefix is
synced, read or summarized in this session.

**Preflight (§9.6 step 4).**
- 08:15:35Z: the untracked N4 stamp `infra/pg/realizednull_provenance.json` (sha256 `fbefce65…a1f6`) moved to the
  scratchpad. `git status --porcelain -- infra` then printed nothing.
- 08:15:41Z: `bash infra/vast/launch_preflight.sh` launched `i-03c25a8b0c5867a66` (g6e.2xlarge, tier 3) at
  `a77ea3db9`. 08:25:10Z: `[preflight] PASS stamp a77ea3db9 pulled to the local gate`, exit 0 (9.5 min).
- `a77ea3db9_pass.log`: `OK: 26/26 scenarios + invariants`, `T1 PASS`, `DRYRUN-V1 PASS`, `AMUNDSEN DRYRUN PASS`,
  `T2b PASS`, `PREFLIGHT PASS (T3) a77ea3db9`.
- `infra/vast/.preflight_pass` reads `a77ea3db9`; `a77ea3db9:infra` equals `HEAD:infra` (`1d4fc7e1…`).
- 08:25:10Z: the stamp moved back; its sha256 is unchanged (`fbefce65…a1f6`). The preflight instance read
  `shutting-down` at 08:25Z.

**Five-file gate.** `python3 -m pytest infra/vast/cells/test_realizednull_q14.py
infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py
scripts/test_realizednull_scripts.py -q`: **194 passed**, 1 warning (the existing scipy precision warning),
255.1 s (08:15:43Z → 08:19:59Z).

**Plan (§9.6 step 6), 08:25:29Z.**
```
offer   58337839  1x CMP 170HX          $0.400/hr  work=$6.15m  min_bid=$0.267  down=833Mb/s  disk=$0.13/GB/mo  ram=63GB/48c  rel=0.984  m152047  Kenya, KE
offer   56735568  1x RTX PRO 5000       $0.753/hr  work=$4.56m  min_bid=$0.533  down=4831Mb/s  disk=$0.20/GB/mo  ram=47GB/48c  rel=0.980  m98453  , US
offer   53428983  1x RTX PRO 6000 WS    $1.571/hr  work=$14.26m  min_bid=$1.077  down=822Mb/s  disk=$0.20/GB/mo  ram=126GB/20c  rel=0.995  m152588  Taiwan, TW
offer   58779461  1x RTX PRO 6000 Max-Q $1.613/hr  work=$5.75m  min_bid=$1.360  down=2659Mb/s  disk=$0.13/GB/mo  ram=124GB/6c  rel=0.983  m137973  Norway, NO
offer   57266226  1x RTX PRO 6000 WS    $1.813/hr  work=$6.40m  min_bid=$1.620  down=1634Mb/s  disk=$0.13/GB/mo  ram=186GB/24c  rel=0.999  m49782  Minnesota, US
offer   55498888  1x RTX PRO 6000 WS    $2.007/hr  work=$7.08m  min_bid=$0.995  down=4796Mb/s  disk=$0.20/GB/mo  ram=125GB/48c  rel=0.997  m149294  New York, US

6 offers (7 wedged hosts excluded)
```
No RTX A6000 passes the base filter. A read-only A6000 search at the same minute returned four offers, all
bandwidth-charging; only 58617054 has host memory ≥ 56 GiB:

| offer | $/h | host RAM (GiB) | dlperf | inet down / up (Mb/s) | $/GB down, up | machine | CPU |
|---|---|---|---|---|---|---|---|
| 51222007 | 0.486 | 47.2 | 54.5 | 754 / 373 | 0.0053, 0.0067 | m10234 RO | Xeon Gold 6248R, 6 cores |
| **58617054** | **0.492** | **94.3** | **57.2** | **103 / 116** | **0.02, 0.02** | **m149573 AZ, US** | **Xeon Gold 6246R, 16 cores** |
| 52702111 | 0.512 | 54.0 | 54.5 | 795 / 450 | 0.0053, 0.0067 | m152180 RO | Xeon Gold 6248R, 4.6 cores |
| 51092042 | 0.539 | 47.2 | 54.4 | 859 / 815 | 0.0053, 0.0067 | m11438 RO | Xeon Gold 6248R, 4.7 cores |

Credit before renting: `vastai show user --raw → credit` = 30.5577385224409 (`balance` 0).

**Rental, coordinator's decision applied.** Offer 58617054 is outside the controller's base filter (it charges
$0.02/GB each way). The README's offer-filter rule is set aside for this rental as a dated deviation, logged in
`infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`.
- 08:25:48Z: `python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json 58617054` →
  `[rent] instance 58792723 (primary) recorded in ledger`, exit 0 at 08:25:53Z. ship()'s stamp gate passed.
- Instance **58792723**, label `mendeleev_realizednull_q14`, RTX A6000, $0.4922/h (`dph_total`), m149573,
  Arizona, host RAM 96,538 MiB (94.3 GiB), disk 70 GB. The coordinator's brief quoted $0.519/h; the offer read
  $0.492/h at 08:16Z and at rent.
- S3 at 08:25:50Z: `code.tar.gz` (8,071,900 B) and `manifest.json` (1,528 B) under
  `results/mdl/mendeleev_realizednull_q14/`; the prefix was empty before.
- Watchdog: `cd infra/vast && python3 -u watchdog.py` started at 08:25:40Z, pid 66471 (`WATCHDOG up … ceiling=$36.0`).
  It printed `BUDGET-SOFT realized+open=$32.12` at once: the spend record already holds $32.12 of realized spend
  against the $36 program ceiling, so the hard ceiling leaves about $3.88 of open spend (7.9 h at $0.492/h).
- Power alternatives for 14B stay at the registered values (THETA_GB1 2.842 and THETA_H2 1.30), as the
  coordinator decided; a reading, no spec change.

**Readings fixed before any smoke number (how this session acts on the smoke).**
1. The smoke is decisive on: G-ENV; G-MASK (text probe `causal`); G14-PRE on windows 0–5; host memory ≥ 56 GiB;
   `provenance.commit_sha` equal to `a77ea3db9…`; the 100 input hashes and the corpus check; hidden size 5120 and
   48 layers; the `Ġthe`/`Ġa` decode; the logits' vocabulary dimension; peak GPU memory below the A6000's 48 GiB;
   every arm writing per-window NLL and a sample file with a right and a wrong top-1 for `none`; G-ID1/G-ID3
   (identity arms) at ≤ 1e-3. A failure of any of these ends the rental: collect what shipped, destroy, hand off.
2. The smoke's construction outcomes (G-REACH, G-MATCH, G-GEN, G-EXHAUST, G-EMATCH) are recorded and not
   decisive. Its C is 4 windows (2,048 positions in 5,120 dimensions, Σ rank-deficient), so they measure time,
   not reachability (`HANDOFF_q14.md`, watch item 11 and "Not settled" item 6).
3. A full-cell projection above the remaining `max_billed_h` (4 h minus the smoke's billed time) is recorded with
   the measured s_fwd and t_con; the watchdog's ceiling then stops the full cell, and the live sync keeps its
   per-arm rows.
4. The watchdog auto-respawns on infra kills onto the base filter's cheapest offer (now the CMP 170HX at $0.400/h,
   not an A6000). Two rentals at most in this session: a respawn onto a GPU other than the coordinator's rule
   (A6000 with ≥ 56 GiB and dlperf ≥ 40; else the cheapest RTX PRO 6000 with ≥ 56 GiB) is destroyed while
   loading and the qualifying offer rented instead; any third instance is destroyed at once.

## 2026-11-02 · S4c: first rental failed the net probe; auto-respawn destroyed; second rental (times UTC)

**Rental 1 (instance 58792723, offer 58617054, m149573).**
- Image pull: `loading` from 08:25:53Z to about 09:04:00Z (status `running` first read at 09:04:18Z), about
  38 min against the lane-scout estimate of 5–10 min (`infra/aws_pg/operations/2026-09-05_vast_lane_scout.md:12`).
  The host advertises 103 Mb/s down. The image is 69 layers, 27.59 GB, the largest 4.10 GB and seven of about
  3.1 GB (ECR manifest `sha256:75b04dcf…`).
- During the pull the status line did not change from about 08:27Z to 08:42:59Z. The watchdog warned
  `no pull progress` from 5 to 14 polls (its kill rule is 25). Layer completions at 08:42:59Z reset its count.
- `job.log` (read after the box had ended): `[lifecycle] rental=realizednull_q14 start=2026-11-02T09:03:51Z`,
  `NVIDIA RTX A6000, 49140 MiB, 595.99.02`, `[lifecycle] net probe: 2.0 MB/s (50 MB ranged GET)`,
  `net probe FAILED (< 10 MB/s) — aborting before any billed cell (D21)`, exit code 9.
  `_rental_complete.json`: `{"rental": "realizednull_q14", "reason": "net_probe", "exit_code": 9, "mb_per_s": 2.0}`.
  The lifecycle trap destroyed the box at 09:04:20Z. No cell started; no model loaded; nothing under `cells/` or
  `live_out/`.
- The watchdog stamped m149573 `slow_net` (now excluded from plans), printed `FAILED realizednull_q14: net probe
  2.0 MB/s on m149573 — respawning on a different host`, moved the attempt's files to `attempts/1/` on S3, and
  ran `controller.py respawn`.

**The auto-respawn (instance 58796428).** I stopped the watchdog (pid 66471) at 09:04:45Z to prevent this, but
its respawn subprocess had already created instance 58796428 at 09:04:48Z on offer 58337839: a **CMP 170HX**
($0.3996/h, m152047, Kenya), the base filter's cheapest offer. That GPU is neither an RTX A6000 nor an RTX PRO
6000, so by reading 4 above I destroyed it while it was loading: `python3 infra/vast/controller.py kill 58796428`
at 09:05:04Z; `vastai show instances` read `[]` at 09:05:08Z. Its spend-record row is marked `killed_operator`
with a note; no host verdict.

**Reading of the pivot rule.** The coordinator's pivot names a load failure. A net-probe failure is the same
class (an infra failure of the host before any cell), so I applied "rent the next qualifying offer once". The
auto-respawn is counted as an instance created and destroyed, not as a rental of this session; rental 2 below is
the second and last rental.

**Rental 2 (instance 58796532).** A read-only A6000 search at 09:05:32Z returned five offers. Two have host
memory ≥ 56 GiB and dlperf ≥ 40: 58617054 (m149573, just failed) and **58796199**. The plan at the same time had
no A6000. 57876972 (55.0 GiB) fails the cell's 56 GiB assert.
- 09:05:4xZ: watchdog restarted (pid 1972), appending to the same log.
- 09:05:52Z: `python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json 58796199` →
  `[rent] instance 58796532 (primary) recorded in ledger`, exit 0 at 09:05:58Z. Same HEAD and stamp; ship()
  re-uploaded the same `code.tar.gz` (8,071,900 B) and `manifest.json` (1,528 B).
- Instance **58796532**: RTX A6000, **$0.5528/h**, m51579 (Virginia, US), host RAM 189 GiB (offer), dlperf 54.5,
  2,276 Mb/s down and 2,234 Mb/s up, **$0.0039/GB each way** (also outside the base filter, same deviation),
  storage $0.20/GB/month, reliability 0.9992, Xeon E5-2699 v4 (11 effective cores).

**Rental 2 start.** `loading` 09:05:58Z → running at about 09:12Z (watchdog: `phase loading -> running (+5min)`;
`actual_status` first read `running` at 09:12:16Z). The net probe passed: `live_out/progress.json` read
`{"cell": "q14_smoke", "state": "start", …, "utc": "2026-11-02T09:11:58Z"}` at 09:12:38Z. At 09:22:50Z the smoke's
`progress.json` listed 38 of 46 arms done, 0 skipped.

**Watchdog crash (infrastructure, not science).** The restarted watchdog (pid 1972) exited with a traceback some
time after 09:12Z: `subprocess.TimeoutExpired: Command '['vastai', 'show', 'instances', '--raw']' timed out after
60 seconds` (`watchdog.py:78`, `sh()` at `:74`). Its docstring says a failed poll is a skipped tick; a CLI timeout
raises instead. Not fixed here (no code edits in this session); filed as a follow-up. Response at 09:25:16Z: the
watchdog runs under a shell loop that restarts it on exit (pid 38737; it re-read the instance as
`phase None -> running`). Each restart resets its `run_t0`, so `max_billed_h` 4 is also enforced by an absolute
deadline: a background check destroys any `mendeleev_realizednull_q14` instance still alive at 13:12:16Z (4 h after
the first `running` read).

## 2026-11-02 · S4c: smoke timing projects the full cell above max_billed_h (§6.6; times UTC)

**Measured (read 10:26Z from `live_out/q14_smoke/compute.json` and `events.jsonl`; timing and stage markers only).**
- Stages: inputs 16.4 s; model 12.4 s; bases 268.0 s (48 fp32 SVDs and the bank loads); probes 0.7 s; g14pre
  20.7 s; gram_c 0.8 s; eigen 124.8 s; em_spec 91.6 s. Peak GPU memory 38.65 GiB; peak host RSS 35.84 GiB; host RAM
  read by the cell 513.1 GiB.
- `s_fwd` = 0.5151 s per window forward over 228 scored window forwards.
- Before the construction thread started (09:16:56Z–09:17:17Z): `none` and the 12 G14-PRE arms, 6 windows each
  (78 window forwards), in 20.7 s, so 0.266 s per window. Two of the six windows are D windows that also accumulate
  the realized change.
- After `construct_thread_start` (09:20:54Z): 27 arms, 6 windows each, from 09:20:54Z to about 09:22:50Z, so about
  0.72 s per window, 2.7 times slower while the CPU thread runs.
- Phase A ended at 09:22:50Z (38 of 46 arms). The main thread has waited for `construct_all` since then: 63 min at
  10:25Z, with no new event, no new file and no growth of the live log (9,327 B). The streamer is alive
  (`job_live.log` re-uploaded each minute).

**Projection for `q14_full`.** It scores 41,422 window forwards (`HANDOFF_q14.md`).
- At the uncontended 0.266 s per window: 3.06 h. With GB-3's 0.168 s for the 162 non-D windows and the smoke's
  implied 0.46 s for D windows: about 0.219 s per window, 2.52 h.
- Either figure is forwards alone. It leaves out the full cell's construction, which includes the same 96 grid
  scans the smoke has run for over an hour plus 86 draws against the smoke's 6. It also leaves out the 2.7×
  slowdown of phase A while that thread runs, and the arm_stats thread in phase B.
- Remaining at 10:26Z under `max_billed_h` 4 (first `running` 09:12:16Z, deadline 13:12:16Z): 2.77 h, before
  the smoke has ended.
- So the full cell cannot finish inside the declared bound on this box.

**Response (decided now, before any smoke gate value is read).** §6.6's frozen row "smoke timing projects R2 above
4 GPU-h → stop; handoff with the measured s_fwd and t_con; the user decides scope" decides. My reading 3 above
(let the ceiling stop the full cell) contradicted that row; the frozen row stands, and an incomplete full cell
would give N5 nothing to analyse.
1. The smoke is allowed to finish so that `t_con`, `t_grid_per_layer` and the smoke gates are banked. Cutoff:
   if `cells/q14_smoke/_done.json` is not on S3 by 11:12:16Z (2 h billed), destroy.
2. When the full cell starts, it runs only until its `g14pre.json` (G14-PRE on windows 0–97, the registered gate)
   appears in `live_out/q14_full/`, at most 25 min. Then I destroy the box and read it.
3. No discovery phase, no thresholds and no sha256 commit this session: there is no complete full-cell run.

## 2026-11-02 · S4c: smoke cut off, box destroyed; what the smoke banked (times UTC)

**End of the rental.** `cells/q14_smoke/_done.json` was not on S3 at the cutoff. The cutoff check destroyed
instance 58796532 at 11:12:42Z (`destroying instance 58796532.`); `vastai show instances` read `[]` at 11:12:57Z;
the watchdog printed `EVENT 58796532: instance gone` at about 11:13:40Z. Then the watchdog loop, the 13:12Z deadline
check and the progress poller were stopped; no watchdog process remains.
- Smoke wall-clock: cell start 09:11:58Z → destroyed 11:12:42Z, 2 h 0.7 min, not finished. From 09:22:50Z
  (38 of 46 arms) to the end, 1 h 50 min, the main thread waited for `construct_all` (the 96 grid scans and the 6
  draws on the smoke's 4-window Σ). Nothing new was written in that time.
- `q14_full` never started. No file exists under `cells/` for either cell (no cell banked) and none under
  `live_out/q14_full/`.
- The lifecycle trap did not run (external destroy), so no `job.log` shipped. The streamer's last copy,
  `job_live.log` (9,327 B, 54 lines), was read after the destroy.

**Collected** (open files only): `aws s3 sync …/mendeleev_realizednull_q14/live_out/q14_smoke/
studies/realizednull/results/q14_smoke_a1/ --exclude "sealed/*" --exclude "banks.npz" --exclude "grams_c.npz"`, plus
`job_live.log` and the cell-boundary note as `rental_progress.json`. 49 files, 21 MB. The smoke has no window ≥ 98;
nothing under any `sealed/` prefix was listed, synced or read.

**Smoke sample check (§9.3 step 8).** Order, stated as it happened: the G14-PRE line of `job_live.log` and `g14pre.json` were read first (11:14Z), then the samples were checked. Files
`samples/smoke/{none,band,em_s0,em_s3,band_mean,em_mean_s0,topenergy32,topenergy32_mean}.json`. `rt_s0` and
`emt_s0` never ran (phase B). The smoke's D is windows 4–5, so every file holds windows 4 and 5 (max, min,
common = 4). A scratch script checked every position of all 24 windows against `corpus196.npy` (sha256
`ecc78704…ae63`, rows 0–5 only).
1. **Input.** Yes: the decoded 512-token window, no image block, no BOS (§3.8). Window 4 reads `' by his early teens ,
   but these have been lost . \n\n In the early 730s , he trave…'`; n_text 512, ntok 511 everywhere.
2. **Scored positions and targets.** Yes: positions 0–510, and every target id equals the corpus ids[w][1:]
   (window 4's targets start `Ġhis`, `Ġearly`, `Ġteens`, `Ġ,`, `Ġbut`, `Ġthese`).
3. **Logged value.** Yes: every log p ≤ 0; p(top-1) ≥ p(target) to 1.1e-7; where the top-1 is the target,
   |ln p(top-1) − log p| ≤ 1.4e-7; the per-position sums reproduce `window_nll_rd.jsonl` to 1.7e-4 nats per
   window; each stored Y equals (NLL_arm − NLL_none)/ntok exactly.
4. **A right and a wrong target per file.** Yes. `none`, window 4: 429 of 511 right. Right: position 7, target
   `Ġbeen`, log p −1.3385, top-1 `Ġbeen` p 0.2622. Wrong: position 0, target `Ġhis`, log p −5.6481, top-1 `Ġthe`
   p 0.1924. Under `topenergy32` (the dead-model control) window 4 has 117 of 511 right. Position 0's
   prediction is identical under every arm: with one key, the softmax at position 0 does not depend on the query.

**The smoke's decisive checks (readings fixed in the rental entry).**

| check | value | pass |
|---|---|---|
| G-ENV | transformers 5.15.0, torch 2.11.0+cu128, numpy 2.4.3, CUDA 12.8, NVIDIA RTX A6000, `vast.ai`, `_attn_implementation` sdpa; no N1 ENV_KEYS missing | yes |
| G-MASK (text probe) | mode `causal`: d_before 0.0, d_after 27.854, edit at 448; r_prior 0.0 and r_self 1.0 are the `NO_IMAGE_BLOCK` constants | yes |
| host memory | 513.1 GiB read by the cell (≥ 56) | yes |
| provenance | `commit_sha` a77ea3db9393c25af737a501109c354183ca1b36 (the rented HEAD), code archive sha256 `c5ead2bc…e9` | yes |
| inputs, corpus | 100 of 100 sha256 equal the table; corpus `ecc78704…ae63`, (196, 512), windows 0–97 equal the baked 98 | yes |
| model shape | 48 layers, d 5120 (config and model); decode of `Ġthe`/`Ġa` and the logits' vocabulary assert did not fire | yes |
| scipy | absent from the image; `pip install --no-deps scipy==1.17.1` on the box (`scipy_installed_at_start` true) | — |
| peak GPU memory | 38.65 GiB (A6000: 48 GiB); peak host RSS 35.84 GiB | yes |
| per-arm writes | 38 per-window NLL rows (none + 37 arms) and 38 sample files; 8 arms pending (phase B) | yes, for the arms that ran |
| G-ID1 / G-ID3 / identity pair | ident_zero, ident_mean: NLL equal to `none` on windows 0–5 (max difference 0.0); band_dup equals band (0.0) | yes |
| **G14-PRE on windows 0–5** | **FAIL**: see below | **no** |

**G14-PRE on the smoke (references: GB-3's per-window NLL on windows 0–5).** ppl rel to GB-3, tolerance 1e-3: none
1.64e-4; band 2.90e-4; **anti32 2.75e-3**; haar_s0 4.98e-4; haar_s1 8.59e-4; haar_s2 8.21e-4; bottomsigma32
2.12e-4; **topsigma32 1.28e-3**; **topenergy32 2.00e-3**; topenergy128 6.83e-4. Band ΔNLL 0.043759 against
0.043305 (tol 0.002): pass. E/C 6.4278 against 6.4837 (rel 0.0086, tol 0.05): pass. Three high-cost arms miss.

**Where the miss sits (computed after the destroy from the banked per-window NLL; GB-3's
`v1abl_window_nll.json`, sha256 `77df383b…180b`, fetched to the scratchpad).** For all 13 arms, the NLL sums on
windows 0–3 equal GB-3's exactly (maximum difference 0.0 nats per window; `none` window 0: 935.1304931640625 on
both). On windows 4–5 they differ by up to 6.06 nats per window (0.012 nats/token); ppl rel on windows 4–5 alone
reaches 8.3e-3 (anti32). The smoke batches windows as [0–3], [4–5]; GB-3 batched [0–3], [4–7]. Windows 0–3 sit in
identical batches and reproduce bit for bit; windows 4–5 do not. Reading, not a test: the smoke's miss is the
batch shape at bf16 (a smoke of 6 windows cannot batch windows 4–5 as GB-3 did), not this host. The full cell's
windows 0–97 batch exactly as GB-3's (`batches()`, [96, 97] last), so this observation predicts that the full
cell's G14-PRE would reproduce GB-3; it does not show it. By reading 1 a smoke G14-PRE miss ends the rental; the
timing rule had already ended it.

**Not banked.** `t_con`, `t_grid_per_layer`, `stats_thread_s`, the smoke's construction gates (G-EMATCH, G-REACH,
G-MATCH, G-GEN, G-PIVOT, G-EXHAUST) and `metrics.json`: the cell writes them after `construct_all` returns.

**Spend** (`python3 infra/vast/controller.py ledger` at 11:15:42Z; vast invoices):

| instance | GPU h · $ | storage h · $ | download | total |
|---|---|---|---|---|
| 58792723 (rental 1, m149573) | 0.010 h · $0.005 | 0.642 h · $0.025 | none invoiced | $0.030 |
| 58796428 (auto-respawn, CMP 170HX) | — | — | — | no invoice line |
| 58796532 (rental 2, m51579) | 2.045 h · $1.091 ($0.5333/h) | 2.139 h · $0.042 | 0.483 GB · $0.002 | $1.135 |

Session total $1.165; credit 30.5577 → 29.3938 (Δ $1.164). GPU-billed 2.055 h. The image pulls were not invoiced as
download: rental 1 pulled 27.59 GB at $0.02/GB and shows no download line; rental 2's 0.483 GB matches the inputs
(0.39 GB), the scipy wheel (35 MB) and the net probe (50 MB).

**Step 6 of the brief (discovery, θ, thresholds, sha256 commit) cannot run**: there is no full-cell run. No
`thresholds.json` exists for session 2 and nothing was committed under the message
`realizednull: session-2 thresholds sha256 before unblinding`. §11 row 15 stands as registered (H1: θ_R on O3
inside [0.877, 1.140], weight-only residual 1.080); no unblinding is due. R3's rule reads the mode: the smoke's text
probe is `causal`, so R3 would not run; R4 needs D spreads and is not decidable.

## 2026-11-02 · S4d: session 2 closed as stopped under §6.6 by analogy; G-SCALE prediction banked; corrections to S4c (times UTC)

Executor session S4d, worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD `906d19b22`. No
model run, no download, no rental. Nothing on vast.ai or AWS except the read-only liveness commands. Nothing under
any `sealed/` path was opened. Source for the spec reading: a read-only check of the frozen spec against the S4c
record, 2026-11-02; every `file:line` below is in this worktree at `906d19b22`. U4, inserted into `SPEC.md`
§0.4 in this session, adds 11 lines after line 355, so every `SPEC.md` line cited below above 355 is now 11
higher (for example §6.6's timing row moves from 1158 to 1169).

**What the frozen spec says about the stopped session 2.**
1. §6.6's timing row is written for session 1's R2 (`SPEC.md:1158`): "smoke timing projects R2 above 4 GPU-h |
   … | stop at the code-tag step; handoff with the measured s_fwd and t_con; the user decides scope". Its numeric
   trigger is defined only for R2 (`SPEC.md:1375-1376`, §9.3 step 9). No §6.6 row and no §9.6 step registers a
   timing rule for session 2. S4c applied the row to session 2 by analogy and said so (`JOURNAL.md:1437-1440`).
2. The row registers no label. The stop is not `RUN-DOES-NOT-COUNT` or any other §6.4 label: §6.4 assigns
   `RUN-DOES-NOT-COUNT` only when a gate fails (`SPEC.md:1068`), and a failed step takes the §6.6 response with
   "nothing else … improvised" (`SPEC.md:1228`).
3. §11 row 15 (session 2: θ_R on O3, `SPEC.md:1576`) is filled only at unblinding (`SPEC.md:1553-1556`). A stopped
   session 2 has no θ_R, so row 15 stays unfilled. §3.8's standing rule (`SPEC.md:840-842`): session 1's verdict
   stands alone if session 2 is not run.
4. §12.1 registers "one full re-rental" (2.0–2.8 vast GPU-h) and a ceiling of 3 rentals and 7.2 vast GPU-h, with no
   trigger condition (`SPEC.md:1635-1639`). It is unspent. The AWS fallback's conditions (`SPEC.md:887`: no
   qualifying A6000 offer for 48 h, or the box fails twice at start) are not met: one failed start (rental 1's net
   probe), and 48 h from the qualifying offer of 2026-11-02T00:00:46Z (`SPEC.md:1642-1643`) have not passed.
5. Amendments. Later changes are dated §0.4 amendments only (`SPEC.md:14`), and no amendment may change §1 or §6
   (`SPEC.md:1332-1333`). After the unblinding a rule found wrong is reported beside the frozen one as a dated
   exploratory deviation, and the frozen rule decides (`SPEC.md:1463-1466`, `:1485`). So a construction-code change
   or a budget-number change (`max_billed_h` at `SPEC.md:149` and `:1304`; §12.1's 0.168 s and "about 5 min" at
   `:1634`) can be a dated amendment with §1 and §6 unchanged; G-SCALE's floor cannot change.
6. The smoke's G14-PRE miss on windows 4–5 decides nothing. G14-PRE is registered on windows 0–97 against GB-3's
   rows (`SPEC.md:1011-1015`). The spec has no smoke version of it, no label for a miss and no §6.6 row for one;
   the smoke-on-0–5 rule is a code reading (`HANDOFF_q14.md:305-306`). Six windows in batches of 4
   (`SPEC.md:846-847`, `:1456`) batch as [0–3], [4–5], while GB-3 batched [4–7], so windows 4–5 cannot be
   bit-identical to GB-3 under the registered settings.

**G-SCALE recompute, now held in an artifact.**
- Command, from the worktree root, 2026-11-02T11:38:45Z:
  `python3 -I studies/realizednull/results/q14_gscale_prediction/gscale.py`. It writes
  `studies/realizednull/results/q14_gscale_prediction/gscale.json` (sha256 `9f18d784…8f76`); script sha256
  `a6a1c094…246e`.
- Input: GB-3's per-window NLL, `s3://pg-lineage-769063704696/results/gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json`,
  banked beside the script as `results/q14_gscale_prediction/v1abl_window_nll.json` (74,951 B), copied from the
  S4c fetch. Its sha256 `77df383b7b974a42c84fb07b7f64f91dd7ccb3eeedef94b4881a6672d2ed180b` equals the registered
  value (`infra/vast/cells/realizednull_q14_inputs.json:10`); the script asserts the equality.
- Rule: G-SCALE = c_D(band) / max_s c_D(haar_s), pass in [5, 500], fail → `RUN-DOES-NOT-COUNT` (`SPEC.md:991`,
  `:1068`), applied to session 2 unchanged (`SPEC.md:896-897`, `:1066`; code `infra/pg/realizednull_core.py:41`,
  `:165-166`). c is the mean over windows of (NLL_sum(arm) − NLL_sum(none)) / ntok, in nats per token, as N5's
  `Y_of`. band = `core32`; Haar = `haar32_s0..s2`, the frames `q14_full` reuses.

| windows | c(band) | c(haar s0, s1, s2) | G-SCALE | in [5, 500] |
|---|---|---|---|---|
| D = 64–97 (P7; the registered D for `q14_full`) | 0.021975 | 0.004914, 0.003673, 0.005322 | **4.1290** | no |
| 32–97 (frozen §4.2 split) | 0.022160 | 0.004647, 0.002582, 0.004303 | 4.7684 | no |
| 0–97 | 0.024130 | 0.004990, 0.003533, 0.004051 | 4.8354 | no |

- Instrument check: c(band) on 0–97 is 0.02412969044657522, equal to
  `studies/lineage/paligemma1-pi0/research/gutenberg_gb3_verdict.json → dnll.core32[0]` in every digit.
- Reading. `q14_full` reuses GB-3's windows, band bank, Haar s0–s2 (`default_rng(1337)`, `SPEC.md:847`) and batches
  of 4 (`infra/vast/cells/realizednull_q14.py:180-188`). Its Haar s3–s4 are new draws, and a new draw can only raise
  max_s c_D(haar_s), which lowers the ratio. So a completed `q14_full` is predicted to return
  `RUN-DOES-NOT-COUNT (G-SCALE)`. θ_R on O3 would still be computed (`SPEC.md:1067`) and could only be an
  exploratory number.
- Refuted if a completed `q14_full` reads G-SCALE ≥ 5 on D = 64–97. With the other term at its banked value, that
  needs the Haar maximum at most 0.004395 (17.4% lower) or the band at least 0.026611 (21.1% higher). The
  prediction assumes exact reproduction of GB-3's per-window NLL on windows 64–97: G14-PRE's tolerance (rel 1e-3)
  alone would not hold the ratio below 5. The smoke reproduced windows 0–3 exactly for all 13 G14-PRE arms (maximum
  difference 0.0 nats per window); 0–97 is not observed.
- The 4.13 first appeared as a hand computation in `HANDOFF_q14.md:329-335`. No script or JSON held it before this
  entry.

**Budget miss.** §12.1 assumed ~41,300 window forwards at 0.168 s, GB-3's fixed 8.7 + 8.2 min, and construction as
batched fp32 products on the GPU in about 5 min (`SPEC.md:1600-1601`, `:1634`). Measured in the smoke
(`results/q14_smoke_a1/compute.json`, `events.jsonl`):

| quantity | §12.1 | smoke | ratio |
|---|---|---|---|
| forwards, full cell | ~41,300 | 41,422 as coded (210 passes × 196 windows, `topenergy128` on 0–97, 162 activation, 2 probe) | 1.003 |
| s per window forward, uncontended | 0.168 | 0.266 (78 forwards in 20.74 s, `seconds_per_stage.g14pre`) | 1.58 |
| construction | about 5 min on the GPU | `construct_all`, N1's numpy code in a Python thread on the CPU (`infra/vast/cells/realizednull_q14.py:557-565`, `:583-601`, `:985`); alive 09:20:54Z → destroyed 11:12:42Z, 1.863 h, unfinished (96 grid scans and 6 draws) | > 22 |
| s per window forward while the thread ran | — | 0.773 (150 forwards in 116 s) | 2.9 × uncontended |

- The forward count was right. The per-forward time was 1.58× the assumption. The decisive miss is construction.
- It is a gap between spec and code, not only an estimate. §12.1 assumed GPU construction; §9.2's N1 contract is
  numpy in and numpy out (`SPEC.md:1307`), and N7 calls N1 on the CPU.
- Uncontended forwards plus GB-3's fixed stages come to 3.33 h. That leaves 2,400 s under 4 h, which is 0.58 s per
  layer-draw over 86 draws × 48 layers, grid scans included.
- `t_con` and `t_grid_per_layer` were never written (`compute.json`: null). The construction step's duration at
  d = 5120 on a full-rank Σ is unmeasured.

**Relaunch cost, same RTX A6000, $0.55/h, full cell only** (smoke-measured fixed stages 514 s and start 378 s):

| assumption | full cell | $ |
|---|---|---|
| construction before the arm loop on the CPU, at least the smoke's unfinished 1.863 h; forwards at 0.266 s | ≥ 5.16 h | ≥ 2.84 |
| construction on the GPU at §12.1's 5 min (never measured); forwards at 0.266 s | 3.38 h | 1.86 |
| as coded with the thread, forwards at 0.72 s | 8.26 h (forwards only) | 4.54 |
| as coded with the thread, forwards at the corrected 0.773 s | 8.87 h (forwards only) | 4.88 |

The same rental runs the smoke first; as coded, the smoke's own `construct_all` adds at least 1.86 h. Only GPU
construction at about 5 min fits `max_billed_h` 4, and that time has never been measured.

**Correction to the S4c entry "smoke timing projects the full cell above max_billed_h" (dated 2026-11-02, S4d; the
S4c text is left as written).**
1. `JOURNAL.md:1421-1422` counts 27 arms after `construct_thread_start`. `events.jsonl` lists 25 (38 done minus 13
   before the thread). 25 arms × 6 windows = 150 forwards in 116 s (09:20:54Z → 09:22:50Z), so the contended rate is
   0.773 s per window, 2.9× the uncontended 0.266 s, not 0.72 s and 2.7×.
2. 41,422 forwards at 0.266 s take 3.06 h, under 4 h. The full cell exceeds `max_billed_h` 4 only once construction
   or contention is added; the projection above 4 h rests on those two, not on the forward count.

**Coordinator's decision (recorded verbatim; not reopened).**
> Session 2 is closed as stopped under §6.6 applied by analogy. No label is registered and row 15 stays unfilled.
> The relaunch is not run now: the frozen G-SCALE floor would register a completed run as not counting, the
> construction step needs a code change and an unmeasured runtime, and the deciding next measurement is the
> successor study (one forward pass over windows 0–63 recording keys, about 0.1 GPU-h, testing whether the change
> in attention logits makes cost per unit realized perturbation uniform across families). The relaunch goes to the
> user as a costed option, in the handoff.

**Documents.** `SPEC.md` §0.4 gains U4 and nothing else. `RESULT.md` R7, the T14/T15 row, the spend sentence and the
files line are corrected; `README.md` line 8 says the same. `GRID.md` row 15 is set to "not run to completion".
`CLAIMS.md` gains C22. `HANDOFF.md` is rewritten. The operations record gains two follow-ups. Figures do not change:
no session-1 number moved and there is no session-2 verdict, so `scripts/realizednull_figures.py` was neither run
nor edited.

**Liveness, 2026-11-02T11:41:21Z.** `vastai show instances` → "No instances found." (`--raw` → `[]`);
`./infra/aws_pg/pg ps` → "no pg-lineage instances running  ->  $0 GPU spend"; `aws ec2 describe-instances` for
pending or running instances (profile `fuelos`, us-east-1) → no output.

## 2026-11-02 · S5: README as the narrative entry point; directory map; outcome carried to the salvage review (times UTC)

Record-editor session, written 2026-11-02T16:21Z; worktree `interp_research-realizednull`, branch
`science/realizednull`, HEAD `322a89491`.
No model run, no download, no rental, no cloud call. Nothing under any `sealed/` path was opened.

**Purpose.** The study directory had grown to 13 top-level files plus `figures/` and `results/`, and `README.md`
predated the run. The user asked that every file have a stated purpose and that the narrative (question, why it
matters, what was decided, what it means, what is next) stay visible. Numbers were read from `RESULT.md`,
`CLAIMS.md`, `results/pg1_full_a1/verdict.json` (sha256 `63663941…af97`), `exploratory.json` (`12d24707…efef5`),
`closeout_2026-11-02.json` (`ee9bc745…7d96`), `results/q14_gscale_prediction/gscale.json` and SPEC §0–§3, §11.

**Files changed.**
- `README.md` rewritten (120 lines): answer paragraph first, then Question, Design, Result, Meaning, Session 2,
  Next, and a directory map with one line per top-level file and directory (purpose and status). Prose cites
  claim IDs.
- `RESULT.md`: one sentence added to the opening paragraph, the meaning with claim IDs (C10, C3, C19, C20a).
  Nothing else changed.
- `JOURNAL.md`: this entry.
- Not committed (gitignored, main worktree): `research-evaluation-fable/salvage_2026-11-01/README.md`, line 353.
  The "Executed 2026-11-02" pointer was replaced by an outcome paragraph of seven sentences. Nothing else in that
  file changed.

**Where the coordinator's brief disagreed with the artifacts (the artifacts were used).**
1. The brief called EM "a twin matched on weight-space energy". EM is matched on the input energy share
   e(U) = Σ_t ‖Uᵀ h_t‖² / Σ_t ‖h_t‖² at the q_proj input, uncentered, all positions; W_q does not enter
   (SPEC §0.3; the salvage review §2 says "matched on removed energy" and "uncentered input energy"). The README
   says "input energy".
2. The brief's meaning said the realized-matched twin "is built from low-weight directions and does not carry the
   band's mean offset, so it is cheaper". The artifacts give: RT frames carry 0.05–0.10 of their weight on the top
   Gram eigenvector at layers 1–13 (C18) and 0.16–0.46 at layers 14, 16 and 17 (critic F-2); the mean component is
   0.683 of RT's realized perturbation against 0.822 of the band's (`closeout → results.mean_var`, RT s0–s4), so RT
   does carry a mean component; that mean term is priced at 0.29 of the band's per unit (C19). Neither difference
   is shown to cause RT's low cost per unit (C18a, C19). The README states the two differences and that the cause
   is not shown.
3. The brief's refuting observation for the successor was "the band and the realized-matched families still differ
   in cost per unit by more than the session-1 gap". `RESULT.md` (successor 1), `HANDOFF.md` and the critic's Q-2
   register: prediction, cost per unit uniform within ×1.3 across band, EM, EM_T, spec, RT and Haar; refuted if RT's
   cost per unit stays ≤ 0.6 of the others. The README and the salvage paragraph use the registered text.
4. The brief said the five process logs are cited by path from journal entries. `JOURNAL.md` cites
   `HANDOFF_job.md` (once) and `HANDOFF_q14.md` (10 times). `S4_staging.md` is cited by `HANDOFF.md` and
   `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`; `gpu_selection_2026-11-01.md` by `SPEC.md`,
   `RESULT.md` and `critic_2026-11-01.md`; `critic_2026-11-01.md` by no file (SPEC §0 names the report
   `realizednull_critic.md` in the coordinator's scratchpad). All five stay in place; the map states the citers.
5. GB-1's per-draw ratios 2.98, 2.16, 3.57 were recomputed from `sites.q.ppl` (salvage round 2, SPEC §0.2), while
   23.1 and 2.902 are ratios of `sites.q.dnll` in nats per token (SPEC §0.1 item 2). The README cites each to its
   source; the GB-1 JSON was not reopened.
6. The salvage review's previous pointer said "Session 2 (14B) was not run" (it was attempted and stopped at its
   smoke; R7, C22) and that the label "characterizes the realized-matched construction's spectral placement" (a
   candidate, not shown; U3, C18a). Both are replaced.

Every other number in the brief matched its artifact: 23× and 2.9× (SPEC §0.1), [0.877, 1.140] (SPEC §11 row 3),
2.33 (C10, 2.3297), per unit 0.97, 1.11, 1.18 and 0.42–0.45 (C16), about 95% (C19, 94.8%), G-SCALE 4.129
(`gscale.json`, 4.12903), about 0.1 GPU-h (RESULT.md successor 1).

**Open.** Unchanged: the successor is not pre-registered; the session-2 relaunch is the user's decision
(`HANDOFF.md`).

## 2026-11-02 · S5a: U5 — construction before the arm loop, smoke windows 0–7, max_billed_h 7, budget 42, expected_gpu (times UTC)

Executor session S5a, written 2026-11-02T16:55Z; worktree `interp_research-realizednull`, branch
`science/realizednull`, HEAD `65467153f`. No model run, no download, no container build, no rental. Nothing under
any `sealed/` path was opened. The one AWS action, the preflight, follows in the next entry.

**Coordinator's decisions (verbatim; recorded, not reopened).**
> 1. The relaunch happens. Session 2's result will be registered under the frozen gates; G-SCALE is predicted at
>    4.129 against floor 5, so the registered outcome is expected to be RUN-DOES-NOT-COUNT with the 14B ratios as
>    exploratory numbers. That is the pre-registration run to completion, and the exploratory ratios test whether
>    the per-unit-cost gap (C18a) replicates in a second model.
> 2. Construction moves out of the thread and before the arm loop, in the main process, uncontended, and `t_con`
>    and `t_grid_per_layer` are written to the compute file immediately after construction, before the first arm
>    forward.
> 3. Decision rule for where construction runs. First time it on the laptop on a synthetic problem: one layer at
>    width 5120, full-rank synthetic Gram, the full set of families and draws the manifest registers for one
>    layer, numpy only, `timeout 600`, one process, run with `python -I` from the worktree. Extrapolate to 48
>    layers. If the projection for all layers is at most 60 minutes uncontended, keep the numpy construction
>    (option CPU). If it is more, implement the construction on the GPU in torch with float64 for the
>    eigendecomposition and the matching arithmetic (option GPU), mirroring the numpy functions, and add a test
>    that the torch path and the numpy path agree on a small synthetic case to 1e-9 relative on the realized
>    quantity and to 1e-6 on the subspace projector. Report which option the rule selected and the measured
>    number.
> 4. Smoke cell: windows 0–7, batched as GB-3 batched them ([0–3], [4–7]) so its G14-PRE comparison is
>    like-for-like. Keep every other smoke setting.
> 5. Manifest: `max_billed_h` 7; `expected_gpu` set to the A6000 string the watchdog's filter compares against
>    (read `infra/vast/watchdog.py` and `infra/vast/controller.py` to find the exact field and format), so an
>    auto-respawn can never land on another GPU type.
> 6. Budget: raise the limit in `infra/vast/budget.json` from 36.0 to 42.0 and add a dated note in that file's
>    existing note field or, if none, in the operations record
>    `infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`: "2026-11-02: limit raised 36 → 42 by the
>    coordinator under the user's full-control grant of 2026-11-02 for the session-2 relaunch; spent to date
>    $33.29". Infrastructure only.
> 7. SPEC.md §0.4: add amendment U5 dated 2026-11-02 in the existing U-series format: construction before the arm
>    loop in the main process (and on the GPU if option GPU was selected, with the agreement test named); smoke
>    windows 0–7 with GB-3 batching; `max_billed_h` 7; §12.1 ceiling raised to $42; §1 and §6 unchanged; the
>    result is registered under the frozen gates. Change nothing else in SPEC.md.
> 8. The untracked `infra/pg/realizednull_provenance.json`: the preflight refuses untracked files under `infra/`.
>    Find out what writes it (grep the scripts); if it is a generated artifact, add it to `.gitignore` with a
>    one-line comment; if it is a real input, commit it. Report which.
> 9. No changes to `watchdog.py` or `controller.py`. The rental executor will run the watchdog under a shell
>    restart loop with an absolute deadline, as S4c did.

**Decision 3: the timing (laptop: Apple M4 Pro, 12 cores, Python 3.14.2, numpy 2.4.3 on Accelerate).**
- Script `results/q14_construct_timing/time_construct.py`. It builds one synthetic layer: Σ = O diag(λ) Oᵀ with O a
  Haar orthogonal matrix, λ_i = 1/i with the top 8 × 30, full rank; W_q Gaussian with column scales i^−0.3; a band
  frame drawn in the top-1024 eigenspace. It calls the cell's own `construct_all` (N3's `band_targets`,
  `quantity_grids`, `construct_family`; N1's `reach_grid`, `construct_draw`) with `q14_full`'s slots from the
  manifest: rt 40, rthalf 3, rt2x 3, emt 40, 86 draws, both quantities' grid scans. numpy only, one process,
  `python3 -I` from the worktree root. `timeout` is not installed on this laptop, so each run used
  `perl -e 'alarm shift; exec @ARGV' 600 …` (SIGALRM at 600 s), the same bound.
- Result (`time_5120_full.json`): **13.56 s per layer** (grid scans 5.80 s, 2.90 s per quantity-layer; 86 draws
  7.43 s; 86 of 86 matched, none exhausted; m* 870 for rt and emt, 1658 rthalf, 421 rt2x, all top family).
  **48 layers: 10.8 min, at most 60 min → option CPU.** A first run of the same script from the scratchpad
  (16:30:07Z) gave 12.33 s per layer, 9.9 min.
- Also measured, for the projection only:

| run | file | per layer | 48 layers |
|---|---|---|---|
| smoke settings on a rank-2048 Σ (the smoke's C = 4 windows), 6 draws | `time_5120_smoke_rank2048.json` | 6.65 s | 5.3 min |
| width 2048, full rank, 86 draws (calibration) | `time_2048_full.json` | 3.99 s (grid 0.99 s per quantity-layer, eigencoords 0.71 s) | — |
| arm_stats and G-GEN (`layer_stats`), 10 bases at 5120 | `time_stats_5120.json` | 0.129 s per basis | 142 bases: 14.7 min |
| 37 fresh EM draws, 3 fresh spec draws at 5120 | `time_5120_full.json` | 0.24 s, 0.03 s | 11 s, 1.5 s |

- Calibration against a measured box. pg1's `grid` stage on `g6e.2xlarge` (`results/pg1_full_a1/compute.json`)
  holds two eigencoords and three grid scans per layer at width 2048: 258.68 s / 18 layers = 14.37 s per layer.
  The laptop's equivalent is 2 × 0.705 + 3 × 0.986 = 4.37 s, so g6e.2xlarge ran this code 3.3× slower than the
  laptop. The arm_stats scaling agrees: pg1's 139.2 s × (5120/2048)² × 48/18 = 38.7 min against the laptop's
  14.7 min × 3.3 = 48 min.

**What the rule does not see (a reading, not a test).** The S4c smoke ran `construct_all` (96 grid scans and 6
draws on a 4-window Σ) for 6,592 s alone after phase A ended (09:22:50Z → 11:12:42Z) plus 116 s beside the arm
loop, and did not finish. The laptop does the same work on a synthetic rank-2048 Σ in 5.3 min. Either the
vast box (Xeon E5-2699 v4, 11 effective cores; numpy from the image's pip wheel) runs this numpy code at least
20.7× slower than the laptop, or the real 4-window Σ makes N1's resampling far longer than the synthetic one does.
The two readings predict different full cells:

| reading | `construct_all`, full cell | full cell (forwards 3.06 h at 0.266 s + construction) |
|---|---|---|
| laptop speed | 0.18 h | 3.24 h |
| g6e.2xlarge speed (3.3×) | 0.60 h | 3.66 h |
| the S4c smoke's box speed (≥ 20.7×) | ≥ 3.7 h | ≥ 6.8 h, before the phase-B arm_stats thread (14.7 min laptop, ≥ 5 h at that speed) |

Not counted in the column: the fixed stages (smoke-measured inputs, model, bases, probes and eigen about 0.12 h),
the Grams, G-MATCH's verification pass, and the arm_stats thread's contention with phase B. The grid scan's cost
does not depend on the Gram's values (fixed m grid, 16 probes each), so the smoke's `t_grid_per_layer` measures the
box's speed directly: about 3 s on the laptop, about 10 s at g6e.2xlarge speed, about 60 s or more under the
third reading. Under U5 the smoke's construction runs before its arms, so its G14-PRE on 0–7 comes after it.

**Code (decisions 2, 4, 5, 6, 8).**
- `infra/vast/cells/realizednull_q14.py` `run()`: Gram on C → eigen-coordinates → fresh EM and spec → event
  `construct_all` → `construct_all(fam_in, band64, sl)` in the main process → bases, `jm["construction"]`, family
  gates → `t_con`, `t_grid` → `write_compute()` → event `constructed` (with both numbers) → `none` → G14-PRE arms →
  G14-PRE (a full-cell miss still stops) → phase A → verification on C → banks → Gram on D → arm_stats thread →
  phase B. The construction thread and its event `construct_thread_start` are gone; `start_thread` serves only
  the arm_stats thread. Docstrings follow. `construct_all` itself is unchanged.
- `infra/vast/manifests/realizednull_q14.json`: `q14_smoke` `n_windows` 6 → 8 (C = 0–3 and the smoke draws
  unchanged); `watch.max_billed_h` 4 → 7; `expected_gpu` "" → `RTX A6000`. The controller's `search_offers`
  (`controller.py:89-91`, used by `plan`, `rent --race` and `respawn`, which reads the manifest banked at rent;
  a plain `rent <offer>` takes the named offer)
  keeps an offer only if the lowercased name with spaces and underscores removed contains `rtxa6000`; vast names
  the card `RTX A6000`. `lifecycle.sh:51-54` greps the same string case-insensitively in nvidia-smi's
  `NVIDIA RTX A6000` and exits 12 on a mismatch.
- `infra/vast/budget.json`: `program_ceiling_usd` 36.0 → 42.0; the dated note is appended to the file's existing
  note field `_why`, so the operations record is not edited. $33.29 is the realized total over
  `infra/vast/operations/probe_session_20261027/spend.json` (29 rows), recomputed in this session.
- Decision 8: `infra/pg/realizednull_provenance.json` is written by `scripts/realizednull_stamp.py` (N4) before
  every `pg run` and read by N1's `provenance()`; it is a generated artifact. It is now in `.gitignore` with a
  one-line comment, beside the darwin, mercator, copernicus and mendel stamps. `pg` tars the working tree with
  plain `tar` (`infra/aws_pg/pg.py:71`), so the stamp still ships on the AWS lane; `launch_preflight.sh` checks
  `git status --porcelain -- infra`, which lists no ignored file; the vast cell reads its commit from the code
  archive's pax header, not from this stamp.
- `studies/realizednull/SPEC.md` §0.4: U5 and nothing else. U5 adds 23 lines after line 367, so every `SPEC.md`
  line cited in earlier entries above 367 is now 23 higher.

**Tests.** `infra/vast/cells/test_realizednull_q14.py`:
- new `test_construction_runs_in_the_main_process_before_any_arm_record` (reads `run()`'s own statements with
  `ast`: `construct_all` is called after `eigen_stage`, `t_con` and `t_grid` are assigned, `write_compute()`
  follows, all before the first `record_arm`/`run_arm`; no `start_thread` gets `construct_all`);
- new `test_smoke_scores_windows_0_to_7_in_gb3s_batches`;
- updated `test_manifest_matches_registered_fields` (watch {90, 7}; `expected_gpu`; the controller's offer search
  on four planted offers keeps only `RTX A6000`; the boot grep) and `test_run_orders_its_stages`;
- the toy fixture now calls `construct_all` directly, as `run()` does.
- Mutation check (scratch): the construction-order test fails on HEAD's cell (thread), on a cell with construction
  moved after G14-PRE, and on a cell without the `write_compute()` after construction; the smoke test fails on
  HEAD's manifest.
- Five-file gate (`python3 -m pytest infra/vast/cells/test_realizednull_q14.py
  infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py
  scripts/test_realizednull_scripts.py -q`): **196 passed** (194 + 2), 1 warning (the existing scipy precision
  warning), 250.0 s, 16:41:10Z → 16:45:23Z.
- `pyflakes` on both changed Python files: clean. `grep -n "try:\|except"` on both: exit 1.

**Offline gate.** The cell has no weight-free path for `run()`: it fetches its inputs from S3, hard-codes
`dev = "cuda"` and asserts CUDA, reads `/tmp/c.tgz` and `/app/pip_freeze.txt`, and asserts width 5120 and 48
layers. `infra/vast/dryrun_v1.py` and `dryrun_amundsen.py` exercise other cells. No dry run was invented. The
cell's pipeline minus the model forward runs in the test file's toy integration tests (Grams, eigen stage,
`construct_all`, verification, arm_stats, N1 call sites, a full-cell run directory read by N1's `gates()` and N5),
inside the 196. `python3 scripts/realizednull_analyze.py --synthetic all` (N5, unchanged): 65 of 65 `ok`, exit 0.

**Files changed.** `infra/vast/cells/realizednull_q14.py`, `infra/vast/cells/test_realizednull_q14.py`,
`infra/vast/manifests/realizednull_q14.json`, `infra/vast/budget.json`, `.gitignore`, `studies/realizednull/SPEC.md`,
this journal, and new `studies/realizednull/results/q14_construct_timing/` (two scripts, four JSON files).

## 2026-11-02 · S5a: preflight at `5ab61f08e` (times UTC)

- Five-file gate, second run (same command as the S5a entry): **196 passed**, 1 warning, exit 0, 255.4 s
  (16:54:51Z → 16:59:09Z).
- Commit `5ab61f08e` holds U5; `HEAD:infra` = `08fa28e582323ff8697c574052250933b55225db`.
  `git status --porcelain -- infra` printed nothing. The N4 stamp `infra/pg/realizednull_provenance.json` is ignored
  now, so it stayed in place (S4c had to move it aside).
- 17:02:25Z: `bash infra/vast/launch_preflight.sh` launched **`i-0e38ca2fdccc288ca`** (g6e.2xlarge, tier 3) at
  `5ab61f08e`. 17:10:26Z: `[preflight] PASS stamp 5ab61f08e pulled to the local gate`, exit 0 (8.0 min).
- `5ab61f08e_pass.log`: `OK: 26/26 scenarios + invariants`, `T1 PASS: layers<=40, manifests sane, no bare destroys`,
  `DRYRUN-V1 PASS: hooks, sums, offline share math, energy conservation (qwen2+gemma)`, `AMUNDSEN DRYRUN PASS`,
  `T2b PASS: env contract`, `PREFLIGHT PASS (T3) 5ab61f08e`.
- `infra/vast/.preflight_pass` reads `5ab61f08e`, sha256
  `23b7d8b836080f446de6619751a5ca0adf7289ef045875d0dd5a983352841f6d`. `5ab61f08e:infra` equals `HEAD:infra`
  (`08fa28e5…`), so the stamp covers `HEAD:infra`.
- 17:10:45Z: `aws ec2 describe-instances` read the preflight instance as `shutting-down`.

## 2026-11-02 · S5b: checks, stale log moved, watchdog, offer and rental (§9.6 steps 5–6 under U5; times UTC)

Executor session S5b, worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD `38b12cd93`
(confirmed). Nothing under any `sealed/` path is listed, synced or read in this session.

**Checks before renting.**
- Stamp: `git status --porcelain -- infra` printed nothing; `infra/vast/.preflight_pass` reads `5ab61f08e` (sha256
  `23b7d8b8…41f6d`, unchanged); `5ab61f08e:infra` = `HEAD:infra` = `08fa28e582323ff8697c574052250933b55225db`.
- Namespace, 19:51:44Z: `vastai show instances --raw` listed 0 instances (no `mendeleev_*`). The lock file
  `/tmp/vast-watchdog-501-mendeleev.lock` reads `{"pid": 5883, "cwd": ".../interp_research-reuse/infra/vast"}`;
  `ps -p 5883` finds no process, and no `watchdog.py` process runs. REUSE has finished; hazard (c) is closed.
- Vast credit, 19:51Z: `vastai show user --raw` → credit 26.99702839244037, balance 0 (29.3938 at the S4c reading;
  REUSE's rental ran between the two readings).
- 19:52:01Z: `aws s3 mv …/mendeleev_realizednull_q14/job_live.log …/attempts/2/job_live.log` (hazard (a)). The top
  level then held only `attempts/`, `live_out/`, `code.tar.gz` and `manifest.json`: no `job_live.log`, `job.log` or
  `_rental_complete.json`; nothing under `cells/`. `live_out/q14_smoke/` still holds S4c's smoke files (last
  written 09:23:38Z); every live read below checks its file's time.
- About 19:52:10Z: the watchdog started under a restart loop, logging to the scratchpad file
  `watchdog_s5b.log`. First line: `WATCHDOG up pid=68206 poll=60s ceiling=$42.0`.

**Offer (19:52:35Z–19:54:11Z).** `controller.py plan` → `0 offers (8 wedged hosts excluded)`. The read-only search
`'gpu_name=RTX_A6000 num_gpus=1 verified=true rentable=true'` returned two offers: 57940697 (Ryzen 9 7900X, 24
effective cores, 124.9 GiB, reliability 0.793, below the base filter's 0.98, which SPEC §3.8 names) and 51222176
(47.2 GiB, 40 GB disk; fails the cell's 56 GiB assert and the manifest's 70 GB). No verified offer meets both the
56 GiB host memory and reliability > 0.98. The same search with `verified=any` at 19:54:11Z (57940697 had gone):

| offer | $/h | host RAM GiB | eff. cores | CPU | dlperf | down Mb/s | reliability | verification | storage $/GB/mo | rule |
|---|---|---|---|---|---|---|---|---|---|---|
| 58853312 | 0.269 | 62.1 | 48 | Threadripper 9960X | 51.0 | 136 | 0.600 | unverified | 0.333 | down < 500 |
| 58835022 | 0.348 | 93.0 | 16 | Xeon Silver 4215R | 54.5 | 471 | 0.600 | unverified | 0.200 | down < 500 |
| 58860793 | 0.401 | 98.2 | 32 | EPYC 7B13 | 54.5 | 285 | 0.600 | unverified | 0.200 | down < 500 |
| **57085859** | **0.455** | **62.7** | **36** | **Xeon w9-3475X** | **54.5** | **655** | **0.986** | **unverified** | **0.267** | **meets the brief's rule** |
| 54673122 | 0.456 | 125.9 | 16 | EPYC 7542 | 54.5 | 761 | 0.996 | deverified | 0.333 | meets it; storage > 0.30 |
| 51222007 | 0.456 | 47.2 | 6 | Xeon Gold 6248R | 54.5 | 767 | 0.992 | verified | 0.333 | RAM < 56 |
| 57626454 | 0.456 | 47.2 | 6 | Xeon Gold 6248R | 52.2 | 896 | 0.985 | verified | 0.333 | RAM < 56 |
| 56922864 | 0.468 | 125.9 | 64 | EPYC 7513 | 54.4 | 91 | 0.966 | unverified | 0.200 | down < 500 |

57085859 is the lowest-priced offer that meets the coordinator's rule (Sapphire Rapids Xeon, 36 effective cores,
host RAM ≥ 56 GiB, dlperf ≥ 40, down ≥ 500 Mb/s). It also meets reliability > 0.98 and storage ≤ 0.30. It is
outside the base filter on `verified=true` and on the bandwidth terms: a dated deviation, logged in
`infra/aws_pg/operations/realizednull/2026-11-02_vast_rental.md`. The S4c host m51579 was not offered. 58467088
was not offered.

**Rental.** 19:54:17Z `python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json 57085859`
→ `[rent] instance 58869906 (primary) recorded in ledger`, exit 0 at 19:54:22Z. ship()'s stamp gate passed.
- Instance **58869906**, label `mendeleev_realizednull_q14`, RTX A6000, `dph_total` $0.4793/h, machine m154819
  (Kentucky, US), Xeon w9-3475X (36 effective cores), `cpu_ram` 128,430 MB, disk 70 GB, driver 615.71.10 (GB-3's
  rental and S4c's rental 2 had 580.173.02), $0.0026/GB down and $0.0039/GB up, created 19:54:22Z.
- S3 at 19:54:19Z: `code.tar.gz` (8,077,772 B) and `manifest.json` (1,714 B) re-shipped.
- Absolute deadline: a background loop destroys instance 58869906 if it is alive at **2026-11-03T02:54:22Z**,
  creation + 7 h (the brief's "rental start + 7 h at the latest"; it is earlier than first `running` + 7 h).

**Rule fixed before any smoke number (U5's budget).** After the smoke's `constructed` event: f = (box's
`construct_all` seconds) / 319 s, where 319 s is the laptop's 48 × 6.654 s for the smoke's construction (the
first draft read 318 s, an arithmetic slip corrected at 20:08Z, before any smoke number existed)
(`results/q14_construct_timing/time_5120_smoke_rank2048.json`, `construct_all_s`). `compute.json`'s `t_con` is
seconds per layer-draw (`t_con_s / n_ld`, `realizednull_q14.py:982`) and `t_grid_per_layer` is seconds per
quantity-layer, so the box's `construct_all` seconds are t_grid × 96 + t_con × 6 × 48, cross-checked against the
`construct_all` → `constructed` event times. Projected full cell = 41,422 × s_fwd + f × 10.8 min + 1.9 × f ×
14.7 min + the smoke's elapsed time (cell start → `cells/q14_smoke/_done.json`, projected from the reading if the
smoke has not banked) + 10 min, with s_fwd read from `compute.json` during phase A (no thread runs then). The image
load (creation → smoke start) is reported beside it, because the deadline counts from creation. Above 6.5 h: the
full cell gets no run time (`run_cells.py` starts it right after the smoke banks, so the box is destroyed once
`cells/q14_smoke/_done.json` exists); the smoke is collected and journaled as a registered U5 budget stop.

## 2026-11-02 · S5b: smoke box speed and the U5 projection; smoke G14-PRE on 0–7 (times UTC)

**Start.** First `running` read 20:08:52Z (image load from creation 19:54:22Z: 14.5 min at 655 Mb/s). Lifecycle
start 20:08:29Z; net probe 29.2 MB/s; scipy 1.17.1 installed on the box; smoke cell start 20:08:35Z.

**Stages** (`live_out/q14_smoke/compute.json`, written 20:33:28Z; events with utc ≥ 19:54Z only): inputs 17.7 s,
model 7.2 s, bases 267.8 s, probes 0.5 s, gram_c 0.9 s, eigen 108.7 s, em_spec 35.6 s (S4c box: 91.6 s),
**construct 1027.1 s**, g14pre 23.8 s. Host RAM read by the cell 85.1 GiB (≥ 56); peak host RSS 36.0 GiB; peak GPU
memory 38.65 GiB.

**Box speed.** Event `construct_all` 20:15:53Z → `constructed` 20:33:00Z = 1027 s, with nothing else running.
`t_grid_per_layer` 10.233 s and `t_con` 0.1448 s per layer-draw, so t_grid × 96 + t_con × 288 = 1024.1 s.
f = 1024.1 / 319.4 = **3.21** (events: 3.22). This is the g6e.2xlarge row of the S5a table (3.3×), not the S4c box
row (≥ 20.7×). The S5a prediction "`t_grid_per_layer` about 10 s at g6e.2xlarge speed" landed at 10.23 s.

**Projection (the rule fixed in the rental entry).** s_fwd = 0.2172 s over 112 scored window forwards (`none` and the
12 G14-PRE arms on 8 windows; no thread runs). Full cell: forwards 41,422 × 0.2172 s = 2.499 h; construction
3.21 × 10.85 min = 0.580 h; arm_stats 1.9 × 3.21 × 14.7 min = 1.492 h; plus 10 min: **4.74 h**, before the smoke's
elapsed time. The smoke had 42 of 46 arms written at 20:34Z; its elapsed time projects to about 0.55 h, so the
total is about **5.3 h, below 6.5 h**: the full cell gets its run time. With the 0.24 h image load the box would
stand at about 5.5 h from creation at the full cell's end, inside the 02:54:22Z deadline (creation + 7 h).

**Smoke G14-PRE on windows 0–7, GB-3's batches [0–3], [4–7]** (`live_out/q14_smoke/g14pre.json`, 20:33:28Z):
`pass` true; every one of the 10 arms at rel 0.0 (tolerance 1e-3); band ΔNLL 0.042686 against 0.042686; E/C
7.39785 against 7.39785 (rel 0.0). Independent check (scratch, `window_nll_rd.jsonl` against GB-3's
`results/q14_gscale_prediction/v1abl_window_nll.json`): the NLL sums of all 10 arms on all 8 windows equal GB-3's
exactly (maximum difference 0.0 nats per window; `none` window 4: 362.1794128417969 on both). The gate can fail:
it failed on S4c's [4–5] batch (anti32 rel 2.75e-3). The S4c reading "the miss is the batch shape" predicted this
and it landed: same windows in the same batch shapes reproduce bit for bit on a different host and driver
(615.71.10 against GB-3's 580.173.02).

## 2026-11-02 · S5b: smoke banked; checks and sample check; full cell started (times UTC)

**Smoke end.** Event `done` 20:42:55Z; `cells/q14_smoke/_done.json` utc 20:43:40Z, `seconds` 2105.6, 58 artifacts,
none under `sealed/`. Cell start → done 34.3 min (0.572 h). The projection therefore reads 4.74 + 0.57 = **5.31 h**
(below 6.5 h). `q14_full` started at 20:43:42Z (model loaded 20:44:04Z).

**Collected** (step 7): `aws s3 sync …/cells/q14_smoke/ studies/realizednull/results/q14_smoke_a2/ --exclude
"sealed/*" --exclude "banks.npz" --exclude "grams_c.npz"`, exit 0: 58 files, 27 MB.

**Smoke timing** (`q14_smoke_a2/compute.json`): arms_a 47.1 s, verify_c 0.8 s, gram_d 3.1 s, arms_b 23.3 s,
**arm_stats_wait 496.2 s**; `stats_thread_s` 518.4 s for 27 bases × 48 layers = 0.400 s per basis-layer (laptop
0.129 s, ratio 3.10, the same box factor as f). `s_fwd` 0.2421 s over 368 window forwards. For the full cell's 142
bases this scales to 142 × 48 × 0.400 s = 0.76 h, beside phase B's forwards; the projection's arm_stats term
(1.49 h, counted serially) covers it.

**Smoke checks.**

| check | value | pass |
|---|---|---|
| G-ENV | nothing missing, `sdpa` | yes |
| G-MASK | native `causal`, text only, forced masks off | yes |
| host memory | 85.1 GiB read by the cell (≥ 56) | yes |
| provenance | `commit_sha` 38b12cd93592737372832ba0fa145990e1675d3b (the rented HEAD; its `infra` tree is the stamped `08fa28e5…`), code archive sha256 `37427693…af28` | yes |
| corpus | `array_sha256_w0_7` `2e02bc76…eed4`; `first98_equal_to_baked` true | yes |
| peak GPU memory | 38.65 GiB (A6000 48 GiB); peak host RSS 36.0 GiB | yes |
| arms | 46 of 46 done, 0 skipped; 46 sample files | yes |
| G14-PRE on 0–7 | pass, every arm rel 0.0 (previous entry) | yes |
| identity arms | `none`/`ident_zero` window 4 Y 0.0 (sample file) | yes |
| G-EMATCH | 3 of 3 fresh EM draws | yes |
| G-REACH / G-PIVOT / G-EXHAUST | rt, rthalf, rt2x, emt reachable; shares 0.0 | yes (not decisive) |
| G-MATCH on C | rt 1.0029, 1.0014; rthalf 0.9969; rt2x 0.9988; emt 1.0049, 1.0036 | yes (not decisive) |
| G-GEN on D (not gating) | rt 0.828, 0.831; rthalf 0.937; rt2x 0.789; emt 0.730, 0.733 | **no, 0 of 7** (not decisive) |

G-GEN reading (not a test): the smoke's C is 4 windows (Σ of rank ≤ 2,048 in 5,120 dimensions), so a draw matched
on C carries 73–94% of its target quantity on the smoke's 4 D windows. On session 1 (C = 64 windows) G-GEN passed
39 of 40 per family. S4c's reading 2 makes the smoke's construction outcomes non-decisive; the full cell's C is 64
windows.

**Smoke sample check** (scratch script `tools/sample_check.py`, every position of every window, against
`corpus196.npy` sha256 `ecc78704…ae63`; arms none, band, em_s0, rt_s0, emt_s0, topenergy32, band_mean, rt2x_s0).
1. Input: the decoded 512-token window, no image block (`n_text` 512, `ntok` 511). Window 4 reads `' by his early
   teens , but these have been lost . \n\n In the early 730s , he trave…'`.
2. Scored positions 0–510; every target id equals corpus ids[w][1:] (window 4: `Ġhis`, `Ġearly`, `Ġteens`, …).
3. Logged values: every log p ≤ 0; p(top-1) ≥ p(target) to 1.2e-7; where the top-1 is the target, |ln p(top-1) −
   log p| ≤ 1.6e-7; per-position sums reproduce `window_nll_rd.jsonl` to 1.9e-4 nats per window; each stored Y
   equals (NLL_arm − NLL_none)/ntok exactly.
4. Right and wrong, `none`, window 4 (428 of 511 right): right, position 7, target `Ġbeen`, log p −1.3410, top-1
   `Ġbeen` p 0.2616; wrong, position 0, target `Ġhis`, log p −5.6865, top-1 `Ġthe` p 0.1852. Under `topenergy32`
   window 4 has 117 of 511 right (Y 3.762). S4c's smoke read −1.3385 and 429 right on the same window in its [4–5]
   batch; this smoke's [4–7] batch is GB-3's, and its NLL equals GB-3's.

## 2026-11-02 · S5b: full cell — construction and G14-PRE on windows 0–97 (times UTC)

- Stages (`live_out/q14_full/compute.json`, 21:30Z): inputs 15.8 s, model 6.7 s, bases 266.6 s, gram_c 13.4 s,
  eigen 107.7 s, em_spec 317.4 s (37 fresh EM, 3 spec), **construct 1627.4 s**. Event `construct_all` 20:55:50Z →
  `constructed` 21:22:57Z (27.1 min; the projection's construction term was 0.58 h = 35 min). `t_grid_per_layer`
  10.052 s (smoke 10.233 s), `t_con` 0.1514 s per layer-draw. Peak host RSS 42.1 GiB of 85.1 GiB.
- s_fwd 0.1840 s over 2,450 window forwards (`none` on 196 windows and the 12 G14-PRE arms), against the
  projection's 0.2172 s from the smoke.
- **G14-PRE (the registered gate, §6.1), `live_out/q14_full/g14pre.json`, 21:30Z: pass.** ppl on windows 0–97
  against the registered references (`v1abl_rows.json` of V1a; GB-3's verdict for ΔNLL and E/C), tolerance 1e-3:
  none 2.42e-4 (6.18545 against 6.18695); band 5.99e-5; anti32 2.54e-4; haar_s0 2.80e-5; haar_s1 9.16e-5;
  haar_s2 1.36e-4; bottomsigma32 2.02e-4; **topsigma32 6.74e-4** (the largest); topenergy32 3.46e-4; topenergy128
  6.25e-5. Band ΔNLL 0.0241297 against 0.0241297 (tol 0.002); E/C 5.51605 against 5.51605 (rel 0.0).
- Independent check (scratch): `live_out/q14_full/window_nll_rd.jsonl` (13 arms; highest window 97, so no sealed
  window in the open file) against GB-3's per-window file `results/q14_gscale_prediction/v1abl_window_nll.json`:
  all 10 G14 arms on all 98 windows equal GB-3's NLL sums exactly (maximum difference 0.0). The non-zero ppl rel
  above is the distance between GB-3 and V1a's rows, not between this run and GB-3.

## 2026-11-02 · S5b: full cell banked, box gone, collection, D sample check (§9.4 steps 2–4 on the session-2 run; times UTC)

**End of the rental.** Event `done` 23:46:15Z; `cells/q14_full/_done.json` utc 23:51:46Z, `seconds` 11283.9 (3.134 h),
435 artifacts (212 of them under `sealed/`; counted from the marker, names not listed). `_rental_complete.json` utc
23:51:47Z, `total_seconds` 13393.1; `timings.tsv` ends `finish_enter_code_0`. The lifecycle trap destroyed the box:
`vastai show instances --raw` → `[]` at 23:52Z; the watchdog printed `EVENT 58869906: instance gone (complete marker
present -> ledger closed)`. The watchdog loop (no restart in the whole rental, 0 `WATCHDOG-EXIT` lines), the
deadline loop and every poller were then stopped; no process remains.
- Full-cell timing (`compute.json`): construct 1627.4 s, g14pre 451.9 s, arms_a 3770.2 s, verify_c 26.7 s, gram_d
  8.2 s, arms_b 4336.9 s, arm_stats_wait 0.05 s (`stats_thread_s` 4335.9 s, fully hidden behind phase B). s_fwd
  0.2067 s over **41,258** window forwards (the S4c entry quoted 41,422 planned and ~41,300 registered). 211 arms
  done (210 + `none`), 0 skipped, `stopped` null. Peak host RSS 42.1 GiB; peak GPU memory 38.65 GiB.
- Projection check: projected 4.74 h for the full cell; measured 3.13 h. The arm_stats term (1.49 h) did not occur
  serially, and s_fwd was 0.207 s, not 0.217 s.

**Collected (step 7).** `aws s3 sync …/cells/q14_full/ studies/realizednull/results/q14_full_a1/ --exclude "sealed/*"
--exclude "banks.npz" --exclude "grams_c.npz"` and `aws s3 cp …/job.log …/q14_full_a1/job.log`, both exit 0: 224
files, 125 MB, none under `sealed/`. All 222 synced cell files equal `_done.json`'s sha256 and byte counts.
`metrics.json → provenance.commit_sha` 38b12cd93592737372832ba0fa145990e1675d3b; corpus `array_sha256_w0_97`
`e7ab3704…304f`, `first98_equal_to_baked` true.

**D sample check (§9.4 step 3)**, scratch `tools/sample_check.py` over every position of every window in the files
of `none`, `band`, `em_s3`, `rt_s0`, `emt_s0`, `rthalf_s0`, `band_mean`, `em_mean_s0`, `topenergy32`,
`topenergy32_mean` (D windows 64–97 only; corpus rows 64–97 of `corpus196.npy`, sha256 `ecc78704…ae63`). Exit 0,
every assertion held.
1. Input: the decoded 512-token window, no image block, `n_text` 512, `ntok` 511. Window 64 reads `' to pieces . "
   Failing in frontal infantry attack to reduce the little defending…'`.
2. Scored positions 0–510; every target id equals corpus ids[w][1:].
3. Every log p ≤ 0; p(top-1) ≥ p(target) to 1.1e-7; where the top-1 is the target, |ln p(top-1) − log p| ≤ 1.7e-7;
   per-position sums reproduce `window_nll_rd.jsonl` to 7.8e-5 nats per window; each stored Y equals
   (NLL_arm − NLL_none)/ntok exactly.
4. `none`, window 64 (228 of 511 right): right, position 11, target `Ġthe`, log p −0.5003, top-1 `Ġthe` p 0.6064;
   wrong, position 0, target `Ġpieces`, log p −10.1741, top-1 `Ġthe` p 0.1210. Under `topenergy32`, window 87 has
   147 of 511 right against 364 under `none` (Y 3.728).

**Preflight record (§9.4 step 4; q14 set).** Native mode `causal`, text only, forced masks off; text probe
d_before 0.0, d_after 27.8535; r_prior 0.0 and r_self 1.0 are the no-image constants; transformers 5.15.0 (env.json);
G14-PRE pass (previous entry); G-REACH, G-PIVOT and G-EXHAUST pass for rt, rthalf, rt2x and emt (no unreachable
draw or layer; shares 0.0); G-MATCH on C: rt 40 of 40 (0.9952–1.0048), rthalf 3 of 3, rt2x 3 of 3, emt 40 of 40
(0.9951–1.0049).

## 2026-11-02 · S5b: discovery phase on the session-2 run — gates and DISCOVERY statistics (§9.4 step 5; times UTC)

Command, worktree root, 23:53:24Z: `python3 scripts/realizednull_analyze.py --run-dir
studies/realizednull/results/q14_full_a1 --phase discovery`, exit 0. It wrote `thresholds.json`, `discovery.json` and
`controls.json`. Analysis commit `38b12cd93`, dirty (this journal, the operations record, the spend record and
untracked result files). D = 64–97, C = 0–63, G-ID1/3 on 0–97. Every number below is **DISCOVERY**. Nothing under
`sealed/` was read.

Printed: `FAIL G-SCALE: RUN-DOES-NOT-COUNT (gating=True)`, `FAIL G-GEN:rt / rt2x / emt: draw does not count
(gating=False)`, `FAIL G-DRAWS:R: RT-DOES-NOT-COUNT (gating=True)`, `FAIL G-DRAWS:T: T-DOES-NOT-COUNT (gating=True)`,
`θ_E on D = 7.5844 [5.8585, 10.6289]`, `θ_M on D = 6.3905 [4.8807, 9.1539]`.

**Every gate** (`controls.json → gates`):

| gate | value | rule | pass |
|---|---|---|---|
| G-ENV | nothing missing, `sdpa` | §6.1, q14 set | yes |
| G-MASK (not gating) | native `causal`, decision mode `causal`; `r3_required` false, `mask_unknown` false | §2.4 | yes |
| G14-PRE | as the cell's (N1's second evaluation agrees) | §6.1, q14 | yes |
| G-ID1 / G-ID3 | max \|Y\| on 0–97 = 0.0 / 0.0 | ≤ 1e-3 | yes |
| G-ID2 | 0.0 | ≤ 0.02 | yes |
| **G-SCALE** | **c_D(band)/max c_D(haar_s) = 0.021975 / 0.005322 = 4.1290** | **[5, 500]** | **no → RUN-DOES-NOT-COUNT** |
| G-POS | c_D(topenergy32) 2.9568; 10 × haar max 0.0532 | ≥ 10 × haar max, finite, ≤ 20 | yes |
| G-EMATCH (per draw) | 0 rejected | within 10% | yes |
| G-REACH / G-PIVOT / G-EXHAUST, rt and emt | reachable; 0.0; 0.0 | §6.1 | yes |
| G-MATCH:rt / :emt (per draw) | 0 rejected of 40 / 0 of 40 | §6.1 | yes |
| **G-GEN:rt (per draw)** | **40 of 40 rejected**: summed ratio on D 0.9322–0.9475, median 0.9403 | within 5% | **no** |
| G-GEN:rthalf (not gating) | 0 rejected of 3 (0.9692–0.9712) | within 5% | yes |
| G-GEN:rt2x (not gating) | 3 of 3 rejected (0.9277–0.9347) | within 5% | no |
| **G-GEN:emt (per draw)** | **40 of 40 rejected**: 0.9142–0.9332, median 0.9256 | within 5% | **no** |
| G-DRAWS:E / :M | 40 of 40 / 40 of 40 | ≥ 32 | yes |
| **G-DRAWS:R** | **0 of 40** | ≥ 32 | **no → RT-DOES-NOT-COUNT** |
| **G-DRAWS:T** | **0 of 40** | ≥ 32 | **no → T-DOES-NOT-COUNT** |
| G-MDENOM (not a failure) | c_D(band_mean) 0.015323, interval [0.010226, 0.020787]; haar_mean max 0.003779 | fires iff the interval contains 0 or lies below the haar_mean max | does not fire |
| G-BRACKET:E / M / R / T | share 0.0 each | ≤ 10% | yes |
| G-DOSE | 0 computable steps (rt draws do not count; rt2x does not count) | [1.41, 4] | pass with n_steps 0 |
| G-MEANPOS | c_D(topsigma32_mean) 0.6315; floor 0.1 | ≥ floor | yes |
| G-PSEUDO (not gating) | 0.0, not formed (no counted RT draw) | ≤ 0.10 | — |
| G-BOOT:E / M | 0.0 / 0.0 | ≤ 0.01 | yes |
| G-READOUT:E / M / R / T | nothing missing | all three present | yes |
| G-NOLEAK (script) | 0 leaks over every run file outside `sealed/`, `job.log` included | none | yes |

**G-SCALE prediction (S4d, `results/q14_gscale_prediction/gscale.json`; registered in U5's decision 1): 4.129 on D
against the floor of 5. Observed 4.12903.** The prediction landed. Its refutation, "G-SCALE ≥ 5 on D", did not occur.
The new Haar draws s3 and s4 did not raise the Haar maximum (haar max 0.005322).

**DISCOVERY statistics on D** (counted draws; N1's decision interval, 10,000 window-bootstrap replicates):

| stat | family / comparator | draws | c_D comparator (nats/token) | geo. mean c_D draws | θ on D [95% interval] | sd(ln r_d) |
|---|---|---|---|---|---|---|
| θ_E | em / band (zero) | 40 | 0.021975 | 0.166669 | **7.5844 [5.8585, 10.6289]** | 0.0607 |
| θ_M | em_mean / band_mean (mean) | 40 | 0.015323 | 0.097920 | **6.3905 [4.8807, 9.1539]** | 0.0642 |
| θ_R | rt / band | 0 counted | — | — | not formed (G-DRAWS:R) | — |
| θ_T | emt / band | 0 counted | — | — | not formed (G-DRAWS:T) | — |

- D costs (nats/token): band 0.021975 [0.014693, 0.029910]; band_zt 0.021944; band_mean 0.015323; topenergy32
  2.9568; topsigma32 3.1589; anti32 3.1735; bottomsigma32 0.000478 [−0.000446, 0.001328]; topenergy32_mean
  0.2234; topsigma32_mean 0.6315; none 0.0 (ppl 6.1729 on D).
- Exploratory, from `discovery.json → exploratory`: spec/band 7.148 (5 draws), em_zt/band_zt 7.113 (5), haar/band
  0.2102 (5), spec_mean 2.596 (3), haar_mean 0.1272 (3), rthalf/band 0.4885 (3, the only counted constructed
  family). GB-2c rule: N(EM)/N(band) on C = 5.353 (median of 40), inside θ_E's D interval → label
  `MECHANISM-DIRECTIONAL` as the script prints it. Dose fit over 3 rthalf points only: b = −28.6, interval
  [−167, 143] (1,045 degenerate replicates); not informative.
- **EXPLORATORY, outside the frozen tree** (scratch, from `window_nll_rd.jsonl`; the same code reproduces θ_E =
  7.5844 exactly): over all 40 rt draws, which G-GEN excludes, geometric mean of c_D(rt_s)/c_D(band) = **0.9053**
  (sd of ln r 0.148, per-draw range 0.670–1.334); over all 40 emt draws, 7.776 (sd 0.071); rt2x 2.259 (3);
  rt_zt/band_zt 0.853 (5); rt_mean/band_mean 0.735 (5). These draws carry 93–95% (rt) and 91–93% (emt) of the band's
  quantity on D (G-GEN above). The number has no registered status: G-DRAWS:R decides that θ_R is not formed.
- Thresholds (`thresholds.json`): δ 1.140390; E: s 0.0607, D 40, power_E 1.0; M: s 0.0642, D 40, power_M 1.0; R and
  T: s null, D 0, so `p_control_rule_at_1`, `p_lo_at_1.30`, `p_beyond_at_1.30`, `h2_reachable_at_1.30` and
  `power_T` are null; f_H2 0.0, not formed; ε_M 0.002; top-up `fires: false`.

**Correction to this session's smoke entry.** There I read the smoke's G-GEN miss (0.73–0.94) as a consequence of its
4-window C. The full cell has C = 64 windows and still misses G-GEN on every rt, rt2x and emt draw (0.914–0.948).
So the 4-window C does not explain the miss on 14B. Session 1's 39 of 40 at C = 64 (P7) was calibrated on PG1's
Grams; no 14B G-GEN calibration exists.

## 2026-11-02 · S5b: predictions before unblinding (§9.4 step 6; SPEC §11 row 15 restated unchanged)

| row | quantity (F unless noted) | H0-WINDOWS | H0-MEAN | H1 CONTROL-RULE | H2a BEYOND-CHEAPER | H2b BEYOND-COSTLIER | observed | verdict |
|---|---|---|---|---|---|---|---|---|
| 15 | session 2: θ_R on O3 | — | — | inside [0.877, 1.140] (weight-only residual 1.080) | — | — | | |

Copied byte for byte from `SPEC.md` line 1610 at HEAD `38b12cd93`. Rows 1–14 are session 1's and were filled at
its unblinding. The registered expectation for this run (U5's decision 1 and the S4d prediction): the label
`RUN-DOES-NOT-COUNT (G-SCALE)`. §6.4's first line stops the tree on a run-gate failure, and G-SCALE failed on D.
G-DRAWS:R (0 of 40) also means θ_R is not formed on F. Row 15's observed cell can only read "not formed".

## 2026-11-02 · S5b: R3 and R4 decisions (§9.4 step 7; frozen rules, before unblinding)

- **R3 does not run.** The decision run's native mode is `causal` and G-MASK passes (`r3_required` false,
  `mask_unknown` false).
- **R4 does not run.** §6.5 fires iff sd(ln r_d) on D exceeds 0.22 for a confirmatory family: E 0.0607, M 0.0642;
  R and T have no counted draws. `thresholds.json → topup.fires` is false.
- So `thresholds.json` from this discovery phase is final.

## 2026-11-02 · S5b: session-2 thresholds sha256 before unblinding (§9.4 step 8; G-SEAL's timestamp; times UTC)

sha256(studies/realizednull/results/q14_full_a1/thresholds.json) = 125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380

- Final: R3 and R4 are not due. This is the discovery phase's `thresholds.json`, committed in `da55dae2d`.
  `discovery.json → thresholds_sha256` carries the same value.
- Nothing under `sealed/` has been synced, listed by name, read or summarized. The unblinding belongs to a separate
  executor (coordinator's instruction); the command is in `HANDOFF.md`.

## 2026-11-02 · S5c: session-2 unblinding, F sample check, verdict and numbers (§9.5 steps 1–5 on the session-2 run; times UTC, 2026-11-03)

**Preconditions (HANDOFF checks 1–3), 00:00–00:01Z.** Worktree branch `science/realizednull` at `0b11850ab`; no
tracked file modified (untracked: sample files only). (1) `shasum -a 256 results/q14_full_a1/thresholds.json` prints
`125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380`. (2) `git log -p -- JOURNAL.md` shows that value on
a line added in `81c7dd57f` (2026-11-02T23:56:42Z). (3) The 224 run files outside `sealed/` hashed equal to
`discovery.json → inputs` (scratch call of the script's own `input_hashes`); `sealed/` did not exist; `_done.json`
lists 212 files under `sealed/`.

**Sync, 00:01:07–00:01:15Z.** `aws s3 sync s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/cells/q14_full/
studies/realizednull/results/q14_full_a1/ --exclude "*" --include "sealed/*" --profile fuelos --region us-east-1`,
exit 0: 212 files, 116 MB. They are `sealed/window_nll_confirm.jsonl` (210 arms × windows 98–195; `topenergy128` is
scored on 0–97 only), `sealed/corpus_f.json` and 210 files under `sealed/samples/`. All 212 equal `_done.json`'s
sha256. `corpus_f.json → array_sha256` (`57ed7169…4728`) equals the sha256 of rows 98–195 of `corpus196.npy`
(file sha256 `ecc78704…ae63`).

**The one unblinding, 00:01:25–00:01:27Z.** From the worktree root: `python3 scripts/realizednull_analyze.py --run-dir
studies/realizednull/results/q14_full_a1 --phase unblind --thresholds-sha256
125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380`, no `--topup-run-dir`, no `--r2-run-dir`. Exit 0.
G-SEAL passed, the 224 run-file hashes matched discovery, `thresholds.json` re-derived from `discovery.json →
gates_input`, and draw validity matched. Outputs (sha256):
- `verdict.json` `511e9bd8f21bb41df46c725a6097319840bc4cd2c76dd0a7f879f8c7857aac0f`
- `registry.json` `82dffb4df7f4ad88cb6b89555c46ca3dc83abd54bd89cbd7f15db79491df5721`
- `exploratory.json` `af7fe8e6701afc790c2ed70dcc86b8ec67ab3f28411c547a331af3f1780c75ed`
- input `sealed/window_nll_confirm.jsonl` `435ef916f2db6053ea39e89cdfd760ec45a64dddaf8342de8bfcdc90fb72e5b4`

Analysis commit `0b11850ab`, dirty by untracked files only. The script printed the label, θ_E and θ_M on stdout.
No number was written into any file before the sample check below.

**F sample check (§9.5 step 3), answered before any number was written down.** A scratch script (S5b's
`tools/sample_check.py` with the sealed paths and F = 98–195) checked every position of every window in
`results/q14_full_a1/sealed/samples/{none,band,em_s3,rt_s0,emt_s0,rthalf_s0,band_mean,em_mean_s0,topenergy32,topenergy32_mean}.json`
against rows 98–195 of `corpus196.npy` and `sealed/window_nll_confirm.jsonl`. Exit 0; every assertion held; every
window named is in F.
1. **Input.** Yes: the decoded 512-token window, no image block, `n_text` 512, `ntok` 511. Window 98 reads
   `'clads . \n\n During the 1860s , steam engines improved with the adoption of double…'` and ends
   `'…uld have been too slow to outr'`.
2. **Scored positions and targets.** Yes: positions 0–510, and every target id equals corpus ids[w][1:]. Window 98's
   targets start `ads`, `Ġ.`, `ĠĊĊ`, `ĠDuring`, `Ġthe`.
3. **Logged value.** Yes, the log-softmax at the target. Every log p ≤ 0; p(top-1) ≥ p(target) to 1.1e-7; where the
   top-1 token is the target, |ln p(top-1) − log p| ≤ 1.4e-7. The per-position sums reproduce
   `sealed/window_nll_confirm.jsonl` to 1.6e-4 nats per window, and each stored Y equals (NLL_arm − NLL_none)/ntok
   exactly.
4. **A right and a wrong target per file.** Yes: in every window both `none` and the arm have between 106 and 332
   top-1 hits of 511. Window 98 under `none` (332 of 511 right): right, position 4, target `Ġthe`, log p −0.4856,
   top-1 `Ġthe` p 0.6153; wrong, position 0, target `ads`, log p −9.9139, top-1 `::` p 0.0675. The arms at window 98
   (Y; log p and top-1 p at position 4): band 0.036138, −0.4886, 0.6135 (323 right); em_s3 0.154165, −0.5046,
   0.6038; rt_s0 0.025724, −0.5057, 0.6031; emt_s0 0.133507, −0.4888, 0.6134; rthalf_s0 0.010649, −0.5202, 0.5944;
   band_mean 0.025627, −0.5350, 0.5857; em_mean_s0 0.088936, −0.5073, 0.6021; topenergy32 2.952290, −0.7100, 0.4917
   (154 right); topenergy32_mean 0.219849, −0.6106, 0.5430. Position 0's log p is −9.9139 under every arm: the
   query at position 0 attends only to its own key, so no q_proj-input deletion changes it. Under `topenergy32`
   the max-Y window 187 has 106 of 511 right against 288 under `none` (Y 3.592), the positive control's signature.
   The band's min-Y window is 141 (Y −0.004590).

**Verdict: `RUN-DOES-NOT-COUNT (G-SCALE)`, notes `[]`, `numbers.stopped_at` "RUN".** §6.4's first line stops the tree
on the run gate G-SCALE. This is the label the S5b prediction entry and U5 decision 1 registered as expected.

**Gates** (`verdict.json → gates`). The unblind recomputes G-ID1/3 on 98–195 and G-BOOT on F; every other gate reads
D, C, 0–97 or the job side by rule. A scratch comparison with `controls.json → gates` finds only G-ID1 and G-ID3
different, by their window range. G-GEN ratios from `metrics.json → job_metrics.gen_D` (summed N on D over target).

| gate | value | floor | ceiling | verdict |
|---|---|---|---|---|
| G-ENV | nothing missing, `sdpa` | — | — | pass |
| G-MASK (not gating) | native `causal`, decision mode `causal`, forced masks off | — | — | pass |
| G14-PRE | ppl rel to GB-3's rows: largest 6.74e-4 (topsigma32), none 2.42e-4; band ΔNLL 0.0241297 against 0.0241297; E/C 5.51605 against 5.51605 | — | rel 1e-3; ΔNLL ±0.002; E/C ±5% | pass |
| G-ID1 | max \|Y(ident_zero)\| on 98–195 = 0.0 | — | 1e-3 | pass |
| G-ID3 | max \|Y(ident_mean)\| on 98–195 = 0.0 | — | 1e-3 | pass |
| G-ID2 | 0.0 | — | 0.02 | pass |
| **G-SCALE** | **c_D(band) / max c_D(haar_s) = 0.021975 / 0.005322 = 4.12903** | **5** | **500** | **fail → `RUN-DOES-NOT-COUNT`** |
| G-POS | c_D(topenergy32) 2.95678 | 10 × haar max = 0.05322 | 20 | pass |
| G-EMATCH (per draw) | 0 rejected | — | 10% | pass |
| G-REACH / G-PIVOT / G-EXHAUST: rt, emt (rthalf, rt2x not gating) | reachable; 0.0; 0.0 | — | 25% (pivot, exhaust) | pass |
| G-MATCH (per draw): rt, emt, rthalf, rt2x | 0 rejected | — | 1% summed | pass |
| **G-GEN:rt** (per draw) | **40 of 40 rejected**: 0.9322–0.9475, median 0.9403 | 0.95 | 1.05 | fail: the draws do not count |
| **G-GEN:emt** (per draw) | **40 of 40 rejected**: 0.9142–0.9332, median 0.9256 | 0.95 | 1.05 | fail: the draws do not count |
| G-GEN:rt2x (not gating) | 3 of 3 rejected: 0.9277–0.9347 | 0.95 | 1.05 | fail |
| G-GEN:rthalf (not gating) | 0 of 3 rejected: 0.9692–0.9712 | 0.95 | 1.05 | pass |
| G-DRAWS:E / :M | 40 / 40 of 40 | 32 | — | pass |
| G-DRAWS:R | 0 of 40 | 32 | — | fail (`RT-DOES-NOT-COUNT`; step R not reached) |
| G-DRAWS:T | 0 of 40 | 32 | — | fail (`T-DOES-NOT-COUNT`; step T not reached) |
| G-MDENOM (not a failure) | c_D(band_mean) 0.015323 [0.010226, 0.020787]; haar_mean max 0.003779 | fires iff the interval contains 0 or lies below the haar_mean max | — | does not fire |
| G-BRACKET:E / M / R / T | share 0.0 each (R, T over 0 counted draws) | — | 10% | pass |
| G-DOSE | 0 computable steps | 1.41 | 4 | pass, n_steps 0 |
| G-MEANPOS | c_D(topsigma32_mean) 0.63150 | max(0.1, 10 × 0.003779) = 0.1 | 20 | pass |
| G-PSEUDO (not gating) | 0.0, not formed (no counted RT draw) | — | 0.10 | — |
| G-BOOT:E / M (on F) | 0.0 / 0.0 | — | 0.01 | pass |
| G-BOOT:R / T | 0.0, not formed (P6 item 4) | — | 0.01 | — |
| G-READOUT:E / M / R / T | nothing missing | — | — | pass |
| G-NOLEAK (script) | 0 leaks | — | — | pass |

**Confirmatory statistics on F, computed and reported whatever the stop (§6.4); none enters the label.** Decision
interval = hull of the log-t interval and the two-way percentile bootstrap (10,000 replicates, seed 20261101). Costs
in nats per token.

| stat | family / comparator | draws | c_F comparator [95% CI] | geo. mean c_F draws | θ on F [decision interval] | log-t part | bootstrap part (degenerate) | sd(ln r_d) F | leave-one-out θ F | θ on D [interval] | \|ln θ_F − ln θ_D\| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| θ_E | em / band (zero) | 40 | 0.023248 [0.019800, 0.026855] | 0.075218 | **3.2355 [2.6546, 3.8731]** | [3.1273, 3.3475] | [2.6546, 3.8731] (0 of 10000) | 0.1064 | 3.2161–3.2571 | 7.5844 [5.8585, 10.6289] | 0.8519 |
| θ_M | em_mean / band_mean (mean) | 40 | 0.012514 [0.009998, 0.015147] | 0.053796 | **4.2990 [3.6260, 5.2038]** | [4.1651, 4.4372] | [3.6260, 5.2038] (0 of 10000) | 0.0989 | 4.2805–4.3213 | 6.3905 [4.8807, 9.1539] | 0.3964 |
| θ_R | rt / band (zero) | 0 counted of 40 | — | — | **not formed (G-DRAWS:R)** | — | — | — | — | not formed | — |
| θ_T | emt / band (zero) | 0 counted of 40 | — | — | **not formed (G-DRAWS:T)** | — | — | — | — | not formed | — |

- Per-draw r_d on F: em 2.4952–4.0891; em_mean 3.5113–5.0831 (`families.<f>.F.r`). EM draws c_F 0.058007–0.095064;
  EM_mean 0.043939–0.063608.
- Δ_M not formed (G-MDENOM did not fire). δ = 1.140390, 1/δ = 0.876893, ε_M = 0.002. `numbers.PI` null, `x_rt`
  empty, `x_band` = ln c_F(band) = −3.7615.
- Power (`numbers.power`, equal to `thresholds.json`): power_E 1.0 (s_D 0.0607, D 40), power_M 1.0 (s_D 0.0642, D 40);
  p_control_rule_at_1, p_lo_at_1.30, p_beyond_at_1.30, h2_reachable_at_1.30 and power_T null (R and T have no
  counted draw); f_H2 0.0, not formed; top-up did not fire.
- `systematic` E 0.8519, M 0.3964, R and T null.

**Arm costs, D and F** (`verdict.json → arms`; nats per token [95% window CI], ppl):

| arm | c_D [95% CI] | ppl_D | c_F [95% CI] | ppl_F |
|---|---|---|---|---|
| none | 0 | 6.1729 | 0 | 6.9190 |
| band, band_dup | 0.021975 [0.014693, 0.029910] | 6.3100 | 0.023248 [0.019800, 0.026855] | 7.0817 |
| band_zt (zero excluding position 0) | 0.021944 [0.014545, 0.030095] | 6.3098 | 0.023013 [0.019528, 0.026688] | 7.0800 |
| band_mean | 0.015323 [0.010226, 0.020787] | 6.2682 | 0.012514 [0.009998, 0.015147] | 7.0061 |
| ident_zero, ident_mean | 0 | 6.1729 | 0 | 6.9190 |
| topenergy32 | 2.956779 [2.791710, 3.115079] | 118.7410 | 2.789923 [2.725424, 2.853738] | 112.6389 |
| topsigma32 | 3.158884 [2.979504, 3.333172] | 145.3362 | 3.090354 [3.026236, 3.153222] | 152.1122 |
| bottomsigma32 | 0.000478 [−0.000446, 0.001328] | 6.1758 | −0.000131 [−0.000592, 0.000323] | 6.9180 |
| anti32 | 3.173483 [2.986528, 3.356661] | 147.4735 | 3.077751 [3.002817, 3.152093] | 150.2071 |
| topenergy32_mean | 0.223434 [0.190115, 0.259944] | 7.7183 | 0.155682 [0.140899, 0.171135] | 8.0845 |
| topsigma32_mean | 0.631499 [0.548628, 0.717786] | 11.6076 | 0.500605 [0.469521, 0.532949] | 11.4143 |
| haar_s0–s4 | 0.003673–0.005322 (geo. mean 0.004619) | — | 0.002354–0.004259 (geo. mean 0.002969) | — |
| haar_mean_s0–s2 | 0.002291–0.003779 | — | 0.001197–0.002728 | — |

- EXPLORATORY, does not count, not a gate (G-SCALE reads D by rule): the same ratio on F is c_F(band) / max c_F(haar_s)
  = 0.023248 / 0.004259 = 5.4586. Session 1's G-SCALE read 17.41 on D (20.33 on F).

**Exploratory on F as `exploratory.json → F` writes it.** EXPLORATORY; the run does not count, so none has a
registered reading.
- §7 table, every arm against `band` (zero), BH at q = 0.10: spec 3.0655 (5 draws, p_BH 1.4e-4); em_zt 2.9382 (5);
  rthalf 0.2011 (3, p_BH 0.0118); haar 0.1277 (5); spec_mean 1.6694 (3, p_BH 0.0613); haar_mean 0.0681 (3);
  band_zt 0.9899 (p_BH 0.238, the one formed row not rejected); band_mean 0.5383; topenergy32 120.008; topsigma32
  132.931; anti32 132.389; bottomsigma32 −0.0056; topenergy32_mean 6.6966; topsigma32_mean 21.5334. rt2x, rt_zt and
  rt_mean are not formed (0 counted draws). topenergy32_mean / topenergy32 = 0.0558.
- GB-2c rule: N(EM)/N(band) on C = 5.3531 (median of 40, range 4.9256–5.4446), above θ_E's F interval [2.6546,
  3.8731] and below its D interval [5.8585, 10.6289]; the script prints `MECHANISM-DIRECTIONAL` for both.
- Dose: 3 RT_half points only (rt and rt2x do not count), with N within 0.17% of each other (6.388e7–6.399e7):
  b = 176.11 [−256.09, 712.10], 1,045 degenerate replicates; band N_eq/N(band) 0.504. Not informative.
- Zero vs mean: band zero 0.023248, zero excluding position 0 0.023013, mean 0.012514; position-0 part 0.000235,
  text-position mean part 0.010499. EM s0–s4 position-0 parts −0.000234 to 0.000239.
- `position_sets`: θ_E as above; θ_R and θ_T null.

**Exploratory numbers the script does not write.** Scratch `numbers.py`, `c18a.py` and `blocks.py`, reading
`verdict.json → families.<f>.{D,F}.{c,r}` and `arms`, `arm_stats.json → per_basis.C_w0_63.<arm>.{N_T_sum,w_top1}`,
and the two per-window files. EXPLORATORY, and they do not count: G-GEN excludes every rt, emt and rt2x draw, and the
run does not count. The same code recomputes every per-draw r_d of every family on D and F from the per-window files
and matches `verdict.json` exactly (largest difference 0.0); it also gives θ_E 3.2355 and θ_M 4.2990 on F.

| ratio: geo. mean of per-draw c(draw)/c(comparator) | draws (counted) | F | sd ln r F | range F | D |
|---|---|---|---|---|---|
| rt / band | 40 (0) | 0.3589 | 0.3009 | 0.1714–0.6930 | 0.9053 |
| emt / band | 40 (0) | 3.3219 | 0.1029 | 2.5489–4.0012 | 7.7764 |
| rt2x / band | 3 (0) | 0.9358 | 0.2473 | 0.7124–1.1537 | 2.2587 |
| rt_zt / band_zt | 5 (0) | 0.3894 | 0.2068 | 0.2757–0.4588 | 0.8527 |
| rt_mean / band_mean | 5 (0) | 0.5474 | 0.2765 | 0.3919–0.7879 | 0.7346 |
| rthalf / band | 3 (3) | 0.2011 | 0.2763 | 0.1549–0.2685 | 0.4885 |

Cost per unit of summed realized query perturbation N (on T, on C = 0–63), relative to the band, with session 1's
closeout formula (`scripts/realizednull_closeout.py`, `per_unit`), geometric mean over all draws of each family:

| family | draws (counted) | median N / N(band) on C | per unit on F [range] | per unit on D |
|---|---|---|---|---|
| band | — | 1 | 1 | 1 |
| EM | 40 (40) | 5.3531 | 0.6077 [0.4711, 0.7826] | 1.4245 |
| EM_T | 40 (0) | 5.3436 | 0.6219 [0.4767, 0.7526] | 1.4557 |
| spec | 5 (5) | 4.0558 | 0.7601 [0.6453, 0.8839] | 1.7725 |
| RT | 40 (0) | 0.9971 | 0.3594 [0.1712, 0.6954] | 0.9066 |
| RT_half | 3 (3) | 0.4996 | 0.4025 [0.3100, 0.5371] | 0.9779 |
| RT2x | 3 (0) | 1.9974 | 0.4684 [0.3554, 0.5776] | 1.1306 |
| Haar | 5 (5) | 0.2278 | 0.5612 [0.4444, 0.8095] | 0.9236 |

- Band mean-offset share, 1 − c(band_mean)/c(band): 0.4617 on F (mean-ablation keeps 0.5383), 0.3027 on D.
- Top-eigenvector weight, mean over layers 1–47 on C (`w_top1`): band 0.231, spec 0.198 (median of 5), EM 0.147,
  EM_T 0.145, RT 0.024, RT_half 0.012, Haar 0.006. Within a family, Spearman ρ of that weight against cost per unit
  N on F: EM −0.068 (40 draws, p 0.68), EM_T −0.171 (40, p 0.29), RT −0.329 (40, p 0.038).
- Window blocks (geometric mean over draws of block cost over band block cost): em/band 6.623 (windows 0–31), 3.123
  (32–63), 7.584 (64–97), 3.878 (98–130), 1.638 (131–163), 3.800 (164–195); band's block cost 0.0282, 0.0224,
  0.0220, 0.0254, 0.0191, 0.0252. The ratio moves between blocks inside the open windows as well (3.12 to 7.58), and
  there is no step at window 98. θ_E's change from D to F sits in the draws' costs (EM geometric mean 0.166669 on D,
  0.075218 on F) while the band's moved 0.021975 → 0.023248.

**Session 1 beside session 2** (session 1 from `results/pg1_full_a1/verdict.json` and `closeout_2026-11-02.json`;
numbers only):

| quantity | session 1 (PaliGemma-3B, run R2), F | session 2 (Qwen2.5-14B, `q14_full_a1`), F | session-2 status |
|---|---|---|---|
| label | `BEYOND-COSTLIER`, note `LOW-POWER` | `RUN-DOES-NOT-COUNT (G-SCALE)` | registered |
| G-SCALE on D | 17.41 | 4.1290 | registered gate, fails |
| G-GEN draws counted, rt / emt | 39 / 39 of 40 | 0 / 0 of 40 | registered gate |
| θ_E | 2.2574 [2.1008, 2.4229] | 3.2355 [2.6546, 3.8731] | computed; enters no label |
| θ_M | 14.1560 [11.0043, 20.1917] | 4.2990 [3.6260, 5.2038] | computed; enters no label |
| θ_R (session 2: rt/band over all draws) | 0.4455 [0.4122, 0.4801], 39 draws | not formed; 0.3589 over 40 draws | exploratory; does not count |
| θ_T (session 2: emt/band over all draws) | 3.1947 [2.9779, 3.4302], 39 draws | not formed; 3.3219 over 40 draws | exploratory; does not count |
| per unit N: band | 1 | 1 | — |
| per unit N: EM / EM_T / spec | 0.966 / 1.110 / 1.183 | 0.608 / 0.622 / 0.760 | exploratory; EM_T does not count |
| per unit N: RT / RT_all / RT_half | 0.445 / 0.440 / 0.423 | 0.359 / no RT_all / 0.402 | exploratory; RT does not count |
| per unit N: Haar | 0.215 | 0.561 | exploratory |
| band mean-offset share | 0.948 | 0.462 | exploratory |
| within-family ρ, EM / EM_T / RT | 0.24 / 0.31 / 0.03 | −0.07 / −0.17 / −0.33 | exploratory; EM_T, RT do not count |
| \|ln θ_E,F − ln θ_E,D\| | 0.0067 | 0.8519 | — |

**Two design misses.**
1. G-SCALE's floor of 5 was frozen in §6.1 (freeze `0f0384c8`, 2026-11-02T01:37:28Z) and carried into session 2
   unchanged by §3.8, before anyone computed G-SCALE for the 14B family. The repo rule is to check that a condition
   has room to fire before freezing it; nobody checked whether a 14B run could pass this one. The first computation,
   4.13 on D from GB-3's banked NLL, came after the freeze (`HANDOFF_q14.md`, commit `cc65a781e`,
   2026-11-02T05:31:42Z; then `results/q14_gscale_prediction/gscale.json`). The completed run read 4.1290.
2. No 14B G-GEN calibration was run before session 2. Session 1 had one (`results/pg1_gencal_a1/`, Grams only, no
   ablation cost), which set C = 64 (amendment P7). Session 2 inherited C = 64 with no 14B check, and every rt, rt2x
   and emt draw then missed the 5% bound on D (0.914–0.948).

**Figures (§9.5 step 5 via §9.6 step 7).** §9.6 step 7 runs §9.5 step 5 (F1–F5) on the session-2 run directory, so
F1–F5 are registered for session 2. F1 (θ_R) and F4 (the RT match over counted draws) are not formed: their
`verdict.json → figures` blocks carry no claim, and the figures script raises on them, as designed. F5 raised on a
q14 verdict because it read GB-1's band. `scripts/realizednull_figures.py` now takes `--only` (check and draw the named
figures alone) and `--prefix` (output file names), and F5 draws G14-PRE when `preflight` carries it; one test added
(`test_figures_q14_selection_and_g14pre`). `python3 -m pytest scripts/test_realizednull_scripts.py -q`: **11 passed**,
1 warning (the existing scipy precision warning), 240.5 s. Command: `python3 scripts/realizednull_figures.py --verdict
studies/realizednull/results/q14_full_a1/verdict.json --out studies/realizednull/figures --only F2 F3 F5 --prefix q14_`
→ `figures/q14_F2`, `q14_F3`, `q14_F5` (PNG, PDF). Opened the three PNGs: F2's title is θ_M = 4.299 [3.626, 5.204]
with the label; F3's is b = 176.11 [−256.09, 712.10] over 3 RT_half draws, and the fit line, not the points, sets its
y axis; F5's is ppl(none) 6.1854 against GB-3's 6.1869, with the ten arms' relative distances below 1e-3. Footers name
job commit `38b12cd93592`, analysis commit `0b11850ab2b5` (dirty tree) and the thresholds sha256. Session 1's
`figures/F1`–`F5` are untouched.

**Open.** The critic (S5d, a different model) reads the artifacts before anything is believed. `GRID.md` row 15,
`CLAIMS.md` C23–C26, `RESULT.md` R7 and `README.md` updated in the same commit.

## 2026-11-02 · S5d: session-2 critic — every number recomputed, gates shown failing, samples opened, corrections dated (times UTC, 2026-11-03)

Critic and closer, Claude Opus 5.5, worktree `interp_research-realizednull`, branch `science/realizednull`, HEAD
`edf1e3840` at the start; entry written 00:45Z. No model, no download, no rental. Report: `critic_session2_2026-11-03.md`. Scripts and outputs,
all run from the worktree root with `python3 studies/realizednull/results/q14_critic/<script>.py`:
`recompute.py` → `recompute.json`, `gate_failures.py` → `gate_failures.json`, `windows.py` → `windows.json`,
`sample_check.py` → `sample_check.json`; shared loaders in `critic_lib.py`, which does not import the analysis
script.

**Recomputation.** 276 checks, 0 differ (`recompute.json → n_differ`).
- The label is `RUN-DOES-NOT-COUNT (G-SCALE)`. G-SCALE is 0.021975 / 0.005322 = 4.129032.
- Every arm's cost on D and F equals `verdict.json` (max abs diff 0.0).
- G14-PRE: largest ppl rel 6.738e-4 (topsigma32). Band ΔNLL 0.0241297 and E/C 5.516049 equal GB-3's banked
  per-window file. The NLL sums of the 10 checked arms and em_s3–s5 equal that file on all 98 windows.
- G-GEN: rt 40 of 40 rejected (0.9322–0.9475), emt 40 of 40 (0.9142–0.9332). G-DRAWS E/M/R/T read 40/40/0/0.
- θ_E 3.2355 [2.6546, 3.8731] and θ_M 4.2990 [3.6260, 5.2038] on F. An independent bootstrap stream gives
  [2.6526, 3.8930] and [3.6358, 5.1961].
- Every exploratory ratio, per-unit cost, mean-offset share, w_top1 median, Spearman ρ and block value of the S5c entry
  reproduces to its quoted digits.
- G-SEAL holds: the sha256 is on a line of `81c7dd57f` (23:56:42Z), and no sealed path is in that tree.
- All 434 local run files, including the 400 untracked sample files, match the committed `_done.json` sha256 values.
  `banks.npz` is on S3.
- My first pass flagged 9 differences. Cause: I had divided em_zt, spec_mean and haar_mean by their own-operation
  comparators. The §7 table divides every arm by `band`. Fixed in my script before anything was written down.

**Gates shown failing** (`gate_failures.json`).
- The frozen N1 `gates()`/`verdict()` on the run's own inputs returns `verdict.json`'s label and every gate flag.
- One registered failing input at a time fails G-SCALE, G-GEN:rt, G14-PRE, G-ID1, G-ID3, G-ID2 and G-POS. The label
  then names each gate.
- G-SCALE has room to pass: band × 1.2110 gives 5.0001. The tree then passes E and M and returns
  `RT-DOES-NOT-COUNT (G-DRAWS:R)`.
- The analysis script's `--synthetic` cases G-SCALE, G-GEN one draw, G-DRAWS:R, G-ID1/G-ID3 on 98–195, G-ID2 and
  G-POS all reach their labels.
- G14-PRE's cell tests pass (`python3 -m pytest infra/vast/cells/test_realizednull_q14.py -q -k g14pre`: 3 passed).

**D against F** (`windows.json`; exploratory).
- On D the five costliest band windows (87, 90, 93, 91, 95) carry 42.9% of the band's summed cost. Without them,
  RT/band is 1.087 and EM/band 9.45.
- On F the five costliest band windows carry 15.5%. Without them, RT/band is 0.339 and EM/band 3.20.
- Over 163 contiguous 34-window blocks, RT/band (ratio of means) spans 0.162–1.023 and EM/band 1.58–8.07, moving
  together (Pearson r of logs 0.981). D is the top block inside 0–97.
- The G-SCALE-form ratio spans 3.26–9.39 over the blocks, with 65 below 5.
- The per-unit ordering (band costlier per unit than every family) holds on F, with or without the top windows. It
  fails on D: EM 1.425, EM_T 1.456, spec 1.773 and RT2x 1.131 are above 1.

**Samples.** Four questions on files I chose: sealed `rt_s27`, `spec_s2`, `haar_mean_s1`; open `em_s17`, `anti32`,
`rt_zt_s3`. That is 18 windows; all hold.
- The targets were checked against the window text by byte-level BPE decoding, because `corpus196.npy` is not in
  the repo. A window-swap control failed, as it should.
- Σ(−log p) equals the JSONL sum to 7.6e-5 nats per window.

**Corrections, dated 2026-11-03, appended, not rewritten.**
- README: Session-2 paragraph and directory-map note.
- GRID: note under row 15.
- RESULT: R7 correction and the Files list.
- CLAIMS: header line; dated sentences on C22, C24 and C26; new C27 (window blocks) and C28 (the G-SCALE
  counterfactual).
- The overstatements were:
  - "0.3589 … against session 1's θ_R" without D's 0.9053, in README and GRID.
  - "as (S4d) predicted" / "the prediction landed" for a replay of GB-3's banked NLL, in README, RESULT and C22.
  - "RT cheapest on both splits", which holds by 0.017 on D.
  - The Spearman values cited to C26.
- Correction to the S5b entry: its "em_zt/band_zt 7.113" is em_zt against `band`; em_zt/band_zt on D is 7.123.

**Figures.**
- q14_F3 and q14_F5 carried no label; q14_F2's footer read CONFIRMATORY with no "does not count".
- `scripts/realizednull_figures.py → _finish` now adds, for a `RUN-DOES-NOT-COUNT` label, the label and "(the run
  does not count)" to the title, a status sentence to the caption and the status to the footer. F3 also lists its
  counted draws (RT 0, RT_half 3, RT2x 0).
- Regenerated only q14_F2, q14_F3, q14_F5. `python3 -m pytest scripts/test_realizednull_scripts.py -q -k figures`:
  2 passed.

**Process.** The S5c executor's commits carry an Opus 5.5 line, and so does this critic. This is a separate agent
instance, not a different model.
