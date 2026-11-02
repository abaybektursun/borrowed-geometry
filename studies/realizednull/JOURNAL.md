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
