# REALIZEDNULL — handoff, session S1b (N3 job), 2026-11-01

The N3 job and its tests are committed on `science/realizednull-job` at
`85d9fd76a4fc2ca909ed137debcf06b198c91645`, branched from `realizednull-freeze-v1.0` (`0f0384c8`).
12 of 12 tests pass without N1. Nothing was launched. Nothing is merged.

## Files

| file | contents |
|---|---|
| `infra/aws_pg/jobs/realizednull_pg1.py` | N3: flags, writers, gates, hooks, probes, `main()` |
| `infra/aws_pg/jobs/test_realizednull_pg1.py` | 12 tests on tiny tensors, no model, no N1 |

## Tests

`python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py -q` → 12 passed (system Python 3.14,
pytest 9.0.3, torch 2.11.0, numpy 2.4.3; pytest is not in `.pgvenv`, nothing was installed there).

| test | behaviour |
|---|---|
| `test_forced_masks_on_toy_sequence_with_image_block` | causal, bidir, prefixlm 4-D masks, shape (1,1,S,S), bf16, values 0 or finfo.min |
| `test_position_bookkeeping_image_bos_text_newline` | 256 image + bos + text + newline, pos 257, scored positions n_text − 1, logit row pos+i scores win_ids[i+1] |
| `test_units_and_trailing_token_trim_match_gb1` | GB-1's trim on a tokenizer whose "x\n" merges; still-absent block raises; `build_windows` and `_locate_text_block` are GB-1's and FUNC's objects |
| `test_probe_hooks_out_of_place` | q_proj input bitwise unchanged while the k/v probe hooks run on one shared tensor; g only at 200–255 |
| `test_ablation_hook_identity_projection_and_realized_perturbation` | k = 0 is the identity bitwise for zero, zero_text, mean; zero removes the span; zero_text leaves the prefix; mean leaves a prefix at its class mean; the under-ablation sums |
| `test_no_confirm_stat_in_job_outputs` | writers on synthetic NLL for 196 windows, run twice with different windows ≥ 98: every file outside `sealed/` and stdout are byte-identical; no key range, `window(s)` or `index` field ≥ 98 outside `sealed/`; the write guard fires on three planted leaks |
| `test_event_markers_in_order` | Sink appends in call order; `start` carries `budget_s` and `utc`; `main()` emits start, model_load, (load), model_loaded, forced_mask_selftest, forced_mask_selftest_done, arm in that source order |
| `test_progress_rewritten_per_arm` | `progress.json` is one document, replaced after each arm |
| `test_sample_writer_right_and_wrong_examples` | one right and one wrong top-1 example per model from synthetic arrays; an arm with no right example reports None; `none` without both raises |
| `test_smoke_sets_windows_and_draws` | `--smoke`: 6 windows, construction 0–3, the §9.3 step 6 draw counts, 40 ablation arms; full roster 214 arms in §9.4 order; top-up roster 65 arms |
| `test_budget_from_parent_cmdline` | budget parsed from the parent `timeout` command line |
| `test_preflight_bands_match_spec` | G-PRE2–4 bands equal §6.1's to 1e-6; G-PRE1 rejects 36.8, 22.08, 21.98 |

The leak test was checked for power with three mutants in a scratch file (D running into F; a log
line summing all windows; an extra unsealed NLL file): all three fail it.

`pyflakes` on both files: clean.

## N1 functions called, with the arguments passed

Grep: `grep -n "# N1:" infra/aws_pg/jobs/realizednull_pg1.py` → 15 lines: 14 call sites and one docstring line. N1 is imported on first
use (`_n1()`), so the test file and the writers load without it.

| N1 function | call | arguments as passed |
|---|---|---|
| `provenance` | once at start | none; result stored in `env.json` and `metrics.json` |
| `mask_probe_verdict` | native probe and each forced mode | `(d_before: float, d_after: float, r_prior: float, r_self: float)`; result compared with `"causal"`, `"bidir"`, `"prefixlm"` |
| `class_means` | per layer | `sums`: dict with int keys 0…256 (one per prefix position) and `"text"`, each `ndarray (2048,)` fp64; `counts`: same keys → int (32 for each prefix key, total text-block positions for `"text"`). Job reads keys 0…256 and `"text"` from the result |
| `eigencoords` | twice per layer | `(sigma_all (2048,2048) fp64, M = W_qᵀW_q (2048,2048) fp64 from the bf16 weight, sigma_S (2048,2048) fp64)`; sigma_S = Σ_T for the T call, Σ_all for the all-positions call. Job reads keys `V`, `mu`, `Mp`, `Sp` |
| `realized_quantity` | band targets; G-GEN | (a) eigen-coordinates: `(Vᵀ U_band (2048,32), Mp, Sp)` and `(Vᵀ U_band, np.eye(2048), Sp_T)`; (b) original coordinates on D: `(U (2048,32), W_qᵀW_q or np.eye(2048), Σ_D_T or Σ_D_all)`. (b) relies on the trace being basis-invariant |
| `reach_grid` | per layer per matched quantity | `(Mp (2048,2048), Sp (2048,2048), k=32, n_grid=64, n_probe=16, seed=190_000 + L)`; result banked in `arm_stats.json → grids` |
| `construct_draw` | each RT-family and EM_T draw | `(Mp: list of 18 (2048,2048), Sp: list of 18, targets: ndarray (18,), base_seed: int)` positional, then `max_redraws=3, k=32, tol_sum=0.005, tol_layer=0.05, heavy_frac=0.01, n_grid=64, n_probe=16, max_resample=20000, max_closing=50`. EM_T passes `[np.eye(2048)] * 18` (one shared array) as Mp. Job reads `Ue` (18 × (2048,32)), `N`, `N_sum`, `family`, `m`, `draws`, `pivot`, `matched`, `reachable`, `unreachable_layers`, `redraw`, `exhausted`, `seconds` |
| `centered_gram` | per layer, twice | `(Σ_all, sums, counts)` with the 258 classes above; `(Σ_T, {"text": Σ_{t∈T} h_t}, {"text": n_T})` |
| `arm_stats` | each basis, on C and on D | `(U_by_layer: list of 18 (2048,32) fp64, grams, W_by_layer: list of 18 (2048,2048) fp64, means: {L: class_means result})`. `grams` on C = `{"all", "T", "all_centered", "T_centered"}`, each a list of 18 (2048,2048) fp64; on D = `{"all", "T"}` only |
| `sample_record` | 3 windows per arm per split | `(window: dict, logp_none: ndarray (ntok,), logp_arm: ndarray (ntok,), top_none: tuple, top_arm: tuple)`. `window` keys: `index, role, input_as_seen {n_image_tokens, after_image}, n_text, ntok, nll_sum_none, nll_sum_arm, Y, target_ids (ntok,), target_strs`. Each top tuple is `(top1_ids ndarray (ntok,), top1_strs list, top1_probs ndarray (ntok,))` |

Not called by the job (analysis side): `per_draw_ratios`, `decision_interval`, `difference_interval`,
`prediction_interval`, `power_figures`, `pseudo_band_calibration`, `thresholds_from_controls`, `gates`,
`verdict`.

The signature table leaves the contents of `grams`, `means`, `class_means`' keys, `sample_record`'s
`window` and top tuples, and `eigencoords`' result keys open. The table above is what N3 passes and
reads. If N1 chose otherwise, the merge check must change one side before the smoke.

## Places where the spec was ambiguous, and the reading taken

1. **Budget in the `start` marker.** `run_job.sh` does not export the budget and §9.2 has no budget
   flag. The job reads it from its parent's command line, `timeout --signal=KILL <n>s …`, via
   `/proc/<ppid>/cmdline`, and fails loud if the parent is not `timeout`.
2. **Probes before the corpus.** Window 0 is needed for the probes, so the job builds it with
   `build_windows(tok, 1, 512)`, runs the probes and the self-test, then builds all 196 windows and
   asserts window 0 is unchanged. One extra tokenization of the test split.
3. **Where a preflight miss stops.** Stops apply only under `--mask native` and only outside the
   smoke. Under a forced `--mask` the job cannot tell R3 (G-PRE1 against R2's own `none_causal`,
   G-PRE2–4 recorded only) from a P1 relaunch of R2, so it records every preflight gate against GB-1's
   numbers and continues; the analysis applies the right reference. G-PRE2 is evaluated together with
   G-PRE3/4 at the checkpoint after the 13 banked-basis arms, and a G-PRE2 miss stops there as well
   (§6.6 gives G-PRE2–4 the same response).
4. **Smoke D.** The smoke never touches windows 32–195. Its stand-in for D is windows 4–5
   (n_construct … 5): the Gram on D, G-GEN, the under-ablation numbers and the open samples (common
   window 4) use them, so every code path runs once.
5. **Open-sample split.** `samples/discovery/` takes max-Y and min-Y over D (32–97) with common window
   32, because §9.4 step 3 reads them as D samples.
6. **Top-up run (R4).** The command in §9.4 step 7 passes only `--topup-families <list> --slot-offset
   40`, so the job draws 20 slots (§6.5) per listed family, offset … offset+19, plus `band`,
   `band_dup`, `band_mean`, `ident_zero`, `ident_mean`. Families: `em`, `em_mean`, `rt`, `emt`;
   either EM name runs the new EM bases under zero and mean.
7. **Eigenbasis for EM and spec fresh draws.** They use N1's `eigencoords` `V`, `mu` (one eigh per
   Gram), not GB-1's separate fp32 torch eigh.
8. **RT_all.** It has its own `eigencoords` call with Σ_all as sigma_S, and its frames map back with
   that call's `V`. No assumption that two eigh calls return the same `V`.
9. **G-MATCH reference.** The hook-measured band quantity × dose on C is the target, so the check
   stays independent of the Gram. Heavy layers come from the construction targets.
10. **Draws that do not count.** A draw with `matched = False` or `exhausted` gets no ablation pass, and
    neither do its `rt_zt` / `rt_mean` uses. It is listed under `skipped` in `progress.json`,
    `metrics.json` and `samples/coverage.json` (coverage stays `PENDING`). G-EMATCH, G-MATCH and G-GEN
    failures keep their pass and are marked; the analysis excludes them.
11. **A forced `--mask` must pass its own self-test.** Otherwise the job raises right after the
    self-test; the run could not be what it claims.
12. **Corpus hash.** sha256 of the `build_windows` strings (before any trim) joined by `\x00`. The
    0–97 hash and trims are in `metrics.json → corpus`; the 98–195 hash and trims are in
    `sealed/corpus_f.json`, so no unsealed file names a window ≥ 98.
13. **Vocab 257,216.** Asserted on the logits' last dimension, not on the tokenizer length, which
    is likely 257,152 or 257,153.
14. **G-PIVOT share.** Draws with `pivot` and `matched`, over all draw indices of the family.
15. **Grams banked.** F-REACH reads "this run's banked Grams", so Σ_all and Σ_T on C go to
    `out/grams_c.npz` (fp32, about 604 MB). `banks.npz` holds every basis built in the run plus μ
    (about 0.7 GB); fetched banks are not repeated.
16. **`--seed`.** Stamped in `env.json → args`. Nothing in the job draws from it; every construction
    seed follows the §3.2 formulas.
17. **G-EMATCH and G-GEN on the box.** They need the C and D Grams, which only the box holds, so the
    job writes their values and pass flags. The EM energy target is the band's share from the C Gram
    trace, not GB-1's hook share (same quantity, different accumulation).
18. **Under-ablation N (§3.6).** Taken on the scored text positions T of D windows, from the realized
    change h32 − bf16(out), so it is the perturbation the hook actually applied.
19. **Text probe positions.** d_before over text positions pos … e−1; d_after over e … end, including
    the trailing newline position.
20. **Window ranges in keys.** Every statistic key in `metrics.json`, `progress.json` and the other
    unsealed files ends `_w{lo}_{hi}` (e.g. `c_w32_97`, `ppl_w0_97`). N5's G-NOLEAK script can parse
    `_w(\d+)_(\d+)`.
21. **Right and wrong examples.** Picked by N3 from the arrays (common window first, then max-Y,
    then min-Y), under the arm and under `none`, beside N1's per-window records. `none` must have both;
    an arm that never predicts the target has `None` in that slot.
22. **Events.** One `arm` event per arm at its start, including skipped arms (`skipped: true`), plus
    stage events (`probes`, `corpus`, `gram_c`, `construct`, `verify_c`, `gram_d`, `arm_stats`, `stop`,
    `done`).

## Not settled here

1. **`main()` has not executed anywhere.** Everything that needs the model, S3, IMDS or N1 is
   reachable only on the box. The smoke R1 is its first execution. A fake-model dry run of `main()`
   was not written (it would need fakes for transformers, datasets, S3 and N1).
2. **The N1 contract** in the table above is a reading of an open signature table. Check it against
   N1 at merge.
3. **Host memory on `g6.xlarge` (16 GiB).** Estimated peak after load is about 6 GB of fp64 arrays
   (two eigencoords sets during construction, the C and D Grams during arm_stats). The §6.6 host-OOM
   rule only covers model load; a later OOM would read as a lost instance.
4. **Commit trailer.** The brief asked for `Co-Authored-By: Claude Fable 5.1`. The commit carries
   `Co-Authored-By: Claude Opus 5.5`, the model that wrote the code (the user's rule: workers are Opus).
   Amend before merging if the Fable line is wanted.

## Merge

After N1 (`infra/pg/realizednull_core.py`) lands on `science/realizednull`:

```
cd /Users/abaybektursun/projects/interp_research-realizednull && \
  git merge --no-ff science/realizednull-job -m "realizednull: merge N3 job (S1b)" && \
  python3 -m pytest infra/aws_pg/jobs/test_realizednull_pg1.py infra/pg/test_realizednull_core.py -q && \
  grep -n "# N1:" infra/aws_pg/jobs/realizednull_pg1.py
```
