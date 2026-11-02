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
