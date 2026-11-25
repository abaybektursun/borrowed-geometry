# REALIZEDNULL — handoff, session S1d (N3 integrated with N1), 2026-11-01

N3 now calls N1 with the shapes N1 reads, and 154 tests pass: 20 job, 111 core, 23 gutenberg. Nothing was
launched or downloaded. Nothing was merged back into `science/realizednull`.

## State

- **Branch:** `science/realizednull-job`, worktree `/Users/abaybektursun/projects/interp_research-realizednull-job`.
- **Merge of N1:** `726a2c78b` (`git merge --no-ff science/realizednull`, core at `25d8dae12`). No conflicts.
  `SPEC.md` and `JOURNAL.md` are byte-identical to the core branch.
- **Code commit:** `1c213743f32365e03e301be2188704434480a6f3`, two files:
  `infra/aws_pg/jobs/realizednull_pg1.py` and `infra/aws_pg/jobs/test_realizednull_pg1.py`.
- **Tests:** `python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py
  infra/pg/test_gutenberg_core.py -q` gives **154 passed** in about 11 s (system Python 3.14, pytest 9.0.3).
- **pyflakes:** `python3 -m pyflakes` does not work: the system Python 3.14 has no pyflakes module, and nothing
  was installed. `/Library/Frameworks/Python.framework/Versions/3.13/bin/pyflakes` (pyflakes 3.4.0) on N3, N1
  and the test file prints nothing.
- **Amendment P2 holds.** `grep -n "try:\|except" infra/aws_pg/jobs/realizednull_pg1.py` prints nothing; the
  docstring line that used to match now reads "nothing in the job catches an error". `make_units` searches
  with `block_at`, which returns None for a missing block. It trims the final token once, then calls
  `_locate_text_block`, which raises if the block is still missing. GB-1's catch is at `gutenberg_gb1.py:117-120`.
- **Commit trailer.** The brief asked for `Co-Authored-By: Claude Fable 5.1`. The commit carries
  `Co-Authored-By: Claude Opus 5.5`, the model that wrote the code, as S1b's commit did. Amend before merging
  if the Fable line is wanted.

## N1 call sites after S1d

`grep -n "# N1:" infra/aws_pg/jobs/realizednull_pg1.py` prints 13 lines: 12 call sites and the docstring. Each
call sits in a named helper that builds its inputs, and the tests call that same helper.

| line | N1 call | inputs, as built | keys N3 reads |
|---|---|---|---|
| 729, 730 | `eigencoords(SA, M, Σ_T)`, `eigencoords(SA, M, SA)` in `eigen_sets` | Σ_all and Σ_S fp64 from the fp32 Gram; M = W_qᵀW_q fp64 from the bf16 weight | `V`, `mu`, `Mp`, `Sp`; `denom` is checked equal to `arm_stats_grams`' denominators |
| 748 | `realized_quantity(Vᵀ band, Mp, Sp)` in `band_targets` | eigen-coordinates; Mp = I for E_T | float |
| 760 | `reach_grid(Mp, Sp, k=, n_grid=, n_probe=, seed=R.GRID_SEED_BASE + L)` in `quantity_grids` | `seed` by keyword | passed whole to `construct_draw`; banked in `arm_stats.json → grids` |
| 777 | `construct_draw(Mp, Sp, dose·targets, base_seed, grids=grids[q], max_redraws=3, **CONSTRUCT_KW)` in `construct_family` | §3.2 base seeds | `matched`, `Ue`; the record keeps every key but `Ue` |
| 810 | `realized_quantity(U, M or I, Σ_D)` in `summed_quantity` | model coordinates on D | float |
| 967 | `mask_probe_verdict(d_before, d_after, r_prior, r_self)` in `probe_mode` | four floats | the label |
| 1048 | `sample_record(window, lp_none, lp_arm, top_none, top_arm)` in `sample_payload` | `window` from `sample_window`: `index, text_seen, n_text, target_ids, target_strs` | the whole record, plus `role` |
| 1075 | `provenance()` in `main` | none | the dict, into `env.json` and `metrics.json` |
| 1259 | `class_means(sums, counts)` in `main`, inputs from `class_inputs` | keys 0…256 and `"text"` | the dict, through `class_rows` |
| 1402 | `arm_stats(U, gramsC, W64, meansC)` | `arm_stats_grams(gC, V, Ms)`, `arm_stats_means(mu, counts, gC, n_T)` | the dict, banked |
| 1403 | `arm_stats(U, gramsD, W64, None)` | `arm_stats_grams(gD, V, Ms)` | the dict, banked |

## Every change, with its reason

Call sites:

1. **`arm_stats` grams.** N3 passed `{all, T, all_centered, T_centered}`. N1 reads `{all, T, V, denom_all, denom_T}`,
   so the old call raised a KeyError on `V`. Now `arm_stats_grams` (line 822) passes C's eigenbasis V on both
   splits and each split's own tr(M Σ). On C these equal `eigencoords`' `denom`, which the test checks.
2. **`arm_stats` means.** N3 passed `{L: class_means dict}`. N1 reads per-layer lists `{mu, counts, text,
   T_sum, T_count}`. Now `arm_stats_means` (line 832) builds them. D gets `means=None`, as N1's handoff says: the
   counts describe C's Gram, so D's centered columns would be wrong.
3. **`centered_gram`, both calls removed.** N1's `arm_stats` computes `e_all_centered` and `N_T_centered` from
   the means, and never reads a centered Gram. The two calls built 36 unused (2048, 2048) fp64 matrices, 1.2 GB
   of host memory. The test checks both centered columns against direct sums over the hook's rows.
4. **`sample_record` window.** N1 requires `text_seen`; N3 passed `input_as_seen` instead, a KeyError. Now
   `sample_window` (line 842) builds `"<image>×256 " + decode(ids[256:])`, the format in N1's test. N3's
   `ntok`, `nll_sum_*` and `Y` are no longer passed: N1 computes them from the log-probabilities. N1 drops
   `role`, so N3 adds it back to each record. `sample_payload` lost its unused `Y` argument.
5. **`construct_draw` grids.** N3 computed the grids but did not pass them, so every attempt re-ran the
   18-layer scan at n = 2048. Now `grids=grids[q]` is passed. N1 gives the same result either way. t_con
   measured in the smoke falls by the scan time per attempt, and R2's budget (§9.3 step 9) is computed from it.
6. **`construct_draw` record.** It now keeps every key except `Ue`, so `fail_reason` is banked. A skipped
   arm's reason in `progress.json` also names it.
7. **`reach_grid` seed.** It is passed as `R.GRID_SEED_BASE + L`, the same value as the old literal 190_000 + L.
8. **`gram_pass` and `verify_pass`.** Widths and layer counts are read from `pg.layers` (`q_proj.in_features`,
   `len(pg.layers)`), not from the module constants. The real model reads the same 2048 and 18, and the toy
   model in the tests reads 16 and 18.

Job-side records that N1's `gates()` reads (HANDOFF.md, "job_metrics (job side)"):

9. **`metrics.json → job_metrics`** is new. It holds `env`, `mask`, `mask_probe`, `ematch`, `construction`,
   `verify_C`, `gen_D`, `ppl_R`, `readout_validity` and, in the smoke, `pre0`, all in N1's shapes. Before
   S1d the job did not bank the per-layer hook N of each draw, or G-GEN's numerator and denominator, so N5
   could not have rebuilt `verify_C` or `gen_D`. It has no `run` and no `pre1_reference`: N5 adds them.
10. **`env.json` keys.** `gpu` becomes `gpu_name`, and `attn_implementation` becomes `_attn_implementation`
    (N1's `ENV_KEYS`, SPEC §10.2). `env_gate` reads `R.ENV_KEYS`.
11. **`readout_validity`.** A part with any missing number is now None, which is how N1's G-READOUT detects a
    gap. Before, N3 always wrote dicts, so G-READOUT could never fire. A gate with n = 0 counts as missing.

Where N1 wins over an S1b reading:

12. **Reading 14 (G-PIVOT share).** S1b counted draws with `pivot` and `matched`. N1 and §6.1 count every
    record with `pivot = True`. `family_gates` now does the same.
13. **Reading 9 (G-MATCH heavy layers).** S1b took heavy layers from the construction targets and the
    reference from the hook-measured band. N1's `_match_ok` reads one `targets` array for both. `verify_rows`
    passes dose × the hook-measured band, so the reference half of reading 9 stays, and heavy layers now come
    from that array. On C the two arrays agree to fp32 accuracy, so heavy layers change only right at the 1% line.
14. **Reading 20 (`_w{lo}_{hi}` on every key).** `job_metrics` uses N1's bare key names. Every number in it
    is on windows < 98, and `Sink` still runs `assert_open` on the whole document.
15. **G-REACH layers (a crash fix).** S1b ran `int(L)` over the union of `unreachable_layers`. N1 puts `"sum"`
    in that list when the summed target is out of range, so the record would have raised a ValueError. It now
    reports the first unreachable draw's list, as N1's `gates()` does, plus `unreachable_draws`.

None of N1's 13 resolutions conflicted with an S1b reading in any other place.

## Tests added (8; 20 in the file)

The toy model has 18 one-head attention layers of width 16, called with PaliGemma's signature. Its 2-D
processor mask is causal, and a 4-D forced mask is added to the attention scores. Units come from N3's
`make_units`.

| test | what it checks |
|---|---|
| `test_family_gates_count_as_n1_does` | pivot share over all records; `"sum"` survives |
| `test_n1_mask_probe_verdict_on_the_toy_masks` | `probe_mode` → `mask_probe_verdict`: native reads `causal`, each forced mask reads as itself; `probe_numbers` holds N1's four arguments |
| `test_n1_class_means_eigencoords_and_arm_stats_call_sites` | `gram_pass` → `class_inputs` → `class_means` → `class_rows`; `eigen_sets`; `arm_stats` on C and D: keys, plus class means, `e_all_centered`, `N_T`, `N_T_centered`, `rho_T`, D's `rho_all` equal to direct sums over the hook's rows at layer 5; denominators equal `eigencoords`' |
| `test_n1_realized_quantity_reach_grid_construct_draw_call_sites` | band targets equal the hook-measured band quantity; grids reproduce with seed 190_003; record keys; §3.2 base seeds; a matched draw's model-space basis gives its constructed N through the hooks and passes `match_gate`; matched and unreachable draws both occur |
| `test_n1_sample_record_call_site` | `PG1.scores` on the toy (VOCAB patched) → `sample_payload`: roles, `text_seen`, N1's NLL sums equal N3's cross-entropy to 1e-5, right and wrong examples |
| `test_n1_provenance_and_env_keys` | `provenance()` through `_n1()`; `env_gate` on N1's names |
| `test_job_metrics_is_n1_gates_input` | `job_metrics` read back from `metrics.json` runs through N1's `gates()`; N1's G-ENV, G-MASK, G-PRE0, G-PRE2, G-REACH, G-PIVOT, G-EXHAUST, G-MATCH and G-GEN agree with N3's records; a missing `ident_mean` makes all four G-READOUT gates fail |
| `test_smoke_main_parses_and_writes_start_marker_without_a_model` | `main(["--smoke", "--out", d])`, with the parent command line from `timeout` and the run stopped at `hf_setup`: `start` with `budget_s` 2400 is the only event, and `samples/smoke/` and `sealed/samples/` exist |

**Power check.** Six mutants of N3 were each run against the test file, and each one failed exactly one test:
- the text-class count off by one in `arm_stats_means`;
- `N_all` verified on T positions;
- the wrong layer's V in the model-space map;
- `text_seen` without the image count;
- S1b's `family_gates`;
- `readout_validity` without `present`.

In the toy, only the `rtall` and `emt` draws match. The other families are unreachable at some heavy layer,
which runs the unreachable path. The toy produced no φ pivot. The pivot rule is therefore tested only on
synthetic records.

## What the smoke must watch (not testable without the model)

Line numbers are in `infra/aws_pg/jobs/realizednull_pg1.py` at `1c213743f`.

1. `:1061`: the budget is read from the parent's `/proc` command line. The job asserts that the parent is `timeout`.
2. `:1075`: `provenance()` raises if `scripts/realizednull_stamp.py` was not run before `pg run`. The stamp
   file is not in git; it ships inside the working-tree `infra/`.
3. `:1080, :1111`: S3 fetches of the A1 manifest and banks, GB-1's banks and, in the smoke, `gb1_window_nll.json`.
4. `:1119, :1121`: the model load, and the eager-attention assert.
5. `:1127`: the config sha256 against `matrix_repo_facts.json`. `:1133`: `gpu_name` and the IMDSv2 instance type.
6. `:1150`: `▁the` and `▁a` are not the unk token in the real tokenizer.
7. `:1160, :1169`: the three forced 4-D bf16 masks run through transformers' eager attention, and the forced
   mode passes its own self-test (§9.3 step 6 `FORCED-MASK-UNAVAILABLE` rule). The toy shows the probe logic
   and the verdicts. It cannot show that transformers accepts the 4-D mask.
8. `:1182, :1184`: `<image>` × 256 then `<bos>`, and pos = 257 in every window.
9. `:888`: logits have last dimension 257,216.
10. `:976`: `q_proj.in_features` is 2048 on the Gemma decoder. `:1260`: `mu` is (258, 2048).
11. `:1273` (eigencoords) and `:1280` (grids at n = 2048): host memory. `ecT` and `ecA` hold about 3.5 GB.
    Watch peak host RSS in `compute.json` (`:1224`) on `g6.xlarge` (16 GiB).
12. `:1288`: `energy_matched_subspace` on the real V and μ, through G-EMATCH.
13. `:1325`: construction time per layer-draw (t_con) now excludes the per-attempt grid scan. Watch G-REACH,
    G-PIVOT and G-EXHAUST per family, and `fail_reason` in `arm_stats.json → construction`.
14. `:1348`: GPU memory of `verify_pass` with every constructed basis on the device (about 0.9 GB at full R2 size).
15. `:1375, :1397`: host memory at the arm_stats stage (two fp64 Gram sets, V, M, W, about 4.8 GB).
16. `:848`: `text_seen` decodes `<bos>` and the trailing newline with the real tokenizer (§9.3 step 8, first
    question).
17. `:480`: `sample_examples` asserts that `none` has a right and a wrong top-1 in the sampled windows.
18. `:1441`: the smoke's `job_metrics → pre0` against GB-1's per-window NLL on windows 0–5.

## Readings of the spec (S1b), as of S1d

Unchanged from S1b unless marked. The S1b text is at `git show 138c717c1:studies/realizednull/HANDOFF_job.md`.

1. Budget is read from the parent `timeout` command line (now through `parent_cmdline()`).
2. Probes run on window 0 before the corpus is built.
3. A preflight stop applies only under `--mask native`, outside the smoke.
4. The smoke's D is windows 4–5.
5. Open samples are on D, and the common window is 32.
6. Top-up: 20 slots per listed family. `em` and `em_mean` both run new EM bases under zero and mean ablation.
7. EM and spec fresh draws use `eigencoords`' V and μ.
8. RT_all has its own `eigencoords` call.
9. G-MATCH reference: the hook-measured band × dose. **S1d:** heavy layers come from the same array (change 13).
10. A draw that is not matched gets no ablation pass. It is listed under `skipped`, now with `fail_reason`.
11. A forced `--mask` must pass its own self-test.
12. Corpus hashes: 0–97 are unsealed, 98–195 are sealed.
13. Vocab 257,216 is asserted on the logits.
14. **S1d:** G-PIVOT counts every record with `pivot` (change 12).
15. Grams are banked to `grams_c.npz`, and bases and μ to `banks.npz`.
16. `--seed` is stamped only.
17. G-EMATCH and G-GEN run on the box.
18. Under-ablation N is taken on D's T positions from the realized change.
19. Text probe positions: d_before over pos … e−1, d_after over e … end.
20. **S1d:** window ranges are in the keys, except inside `job_metrics`, which uses N1's names (change 14).
21. Right and wrong examples, picked by N3, sit beside N1's per-window records.
22. Events: one `arm` event per arm, plus the stage events.

New in S1d:

23. ρ on D uses D's own tr(M Σ_D). The formula is `eigencoords`' denominator, computed without an eigh.
    `w_top1` and `w_top5` on D use C's V.
24. `job_metrics → ematch` lists this run's EM slots in order, with None for s0–s2. N1 reads the list
    position as the slot.

## Not settled here

1. **R4 (top-up) `job_metrics` is not a complete `gates()` input on its own.** Families not topped up have
   empty `construction`, `verify_C` and `gen_D` lists, and N1 raises on an empty family. `ppl_R` lacks the
   G-PRE2–4 arms, except `band`. `ematch` positions are 0–19 for slots 40–59. `readout_validity → M` has no
   `topsigma32_mean`. N5 must pool R2's and R4's `job_metrics` before calling `gates()`.
2. **`main()` has still not run end to end.** The tests cover:
   - the start of `main()` with `--smoke`;
   - probes, Gram and verification passes, construction, `arm_stats`, scoring and samples, on the toy;
   - `job_metrics` through N1's `gates()`.

   They do not cover:
   - S3, the model, the real processor and tokenizer;
   - the arm loop's preflight checkpoint;
   - `banks.npz` and `grams_c.npz`;
   - the stop path.

   The smoke R1 is the first full execution.
3. **The commit trailer** (see State).
4. **`python3 -m pyflakes`** does not exist for the system Python. Install pyflakes there, or keep using the
   3.13 binary.

## Merge (closing session)

The core branch was still at `25d8dae12` when S1d ended. If N5 or N6 has changed `realizednull_core.py` since
then, the integration tests here will show it.

```
cd /Users/abaybektursun/projects/interp_research-realizednull && \
  git merge --no-ff science/realizednull-job -m "realizednull: merge N3 job (S1d)" && \
  python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py \
    infra/pg/test_gutenberg_core.py -q && \
  grep -n "# N1:" infra/aws_pg/jobs/realizednull_pg1.py && \
  grep -n "try:\|except" infra/aws_pg/jobs/realizednull_pg1.py; echo "grep exit $? (1 = no try/except)"
```

Expect 154 passed, plus any tests that N5 and N6 added, 13 `# N1:` lines, and grep exit 1.
