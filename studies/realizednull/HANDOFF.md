# REALIZEDNULL — handoff (end of S1a, 2026-11-01)

roster 12: run 0 · unrun 12 · parked 0

## State

- **Branch:** `science/realizednull` in the worktree `/Users/abaybektursun/projects/interp_research-realizednull`.
- **Freeze:** tag `realizednull-freeze-v1.0` = `0f0384c8`.
- **Code commit:** `09f02c4b59693666a23885ff273a50a92c4aacb3`. It contains N1, N2, N4, SPEC §0.4 amendments P1–P3 and
  `JOURNAL.md`.
- **Open jobs:** none. `./infra/aws_pg/pg ps` at the end of S1a reported "No pg-lineage instances running". No
  instance was launched and nothing was downloaded beyond the two GB-1 hashes recorded in the journal.
- **Tests:** run with the system `python3` (pytest 9.0.3). `.pgvenv` has no pytest.
  - `python3 -m pytest infra/pg/test_realizednull_core.py -q`: **111 passed** (about 8 s).
  - `python3 -m pytest infra/pg/test_gutenberg_core.py -q`: **23 passed**.
- **Done in §9.3:** steps 1–3, and items N1, N2, N4 of step 4.
- **Not started:** N5, N6, N3. Then step 5 (the dry run), the stamp and the smoke R1.

## Exact next command

```
cd /Users/abaybektursun/projects/interp_research-realizednull && git log --oneline -3 && python3 -m pytest infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py -q
```

Expect 134 passed. Then write N5 `scripts/realizednull_analyze.py`, then N6, then N3, in §9.3 step 4's order. Each
uses N1 as described below.

## What N3, N5 and N6 may assume about N1 (`infra/pg/realizednull_core.py`)

Every function raises on a bad shape or a non-finite input, and nothing catches an error. The one exception is
`gates()`, which reads `c_D.topenergy32` and `c_D.topsigma32_mean` as given, so a NaN fails G-POS or G-MEANPOS with its
label (§6.1).

**Construction (N3).**

- `eigencoords(sigma_all, M, sigma_S)` returns `{V, mu, Mp, Sp, denom}` in fp64. `M` = W_qᵀW_q, or `np.eye(n)` for EM_T.
  `sigma_S` is Σ over T for RT and EM_T, and over all positions for RT_all. `denom` = tr(M Σ_S).
- `reach_grid(Mp, Sp, k, n_grid, n_probe, *, seed)`: `seed` is keyword-only; pass `seed=190_000 + L`.
- `realized_matched_subspace(Mp_list, Sp_list, targets, seed, …, grids=None)`. Compute the grids once per family
  (`[reach_grid(Mp[L], Sp[L], seed=R.GRID_SEED_BASE + L) for L]`) and pass them; `None` recomputes them each attempt
  and gives the same result.
- `construct_draw(Mp, Sp, targets, base_seed, grids=…)` returns:
  - `Ue`: a list of (n, 32) frames in **eigen-coordinates**, or None when not matched. The model-space basis is
    `V @ Ue[L]`.
  - `N`, `N_sum`, `family`, `m`, `draws`, `pivot`, `matched`, `reachable`, `unreachable_layers`, `fail_reason`.
  - `redraw` (0–3) and `exhausted`.
  - `seconds`: the total over the attempts, which is t_con for that draw index.
  - It never raises on a failed match.
- **Base seeds** (§3.2): RT `200_000 + 1000·s`, RT_all `300_000 + 1000·s`, RT_half `400_000 + 1000·s`, RT2x
  `500_000 + 1000·s`, EM_T `600_000 + 1000·s`. Targets are N*_L, scaled by 0.5 or 2 for the dose families. EM_T's
  targets are E*_L, from `Mp = I`.
- `class_means(sums, counts)` and `centered_gram(sigma, class_sums, class_counts)`: the centering uses the mean of the
  positions summed into `sigma`.
- `arm_stats(U_by_layer, grams, W_by_layer, means)`:
  - Bases are in **model** coordinates.
  - `grams = {all, T, V, denom_all, denom_T}`, as per-layer lists. `V` is C's eigenbasis; `denom_*` come from
    `eigencoords(…)["denom"]`.
  - `means = None` on D. On C it is `{mu: (258, n), counts: (258,), text: 257, T_sum: (n,), T_count: int}` per layer.
  - It raises on an arm with 0 columns, so do not call it for `ident_*`.
- `mask_probe_verdict(d_before, d_after, r_prior, r_self)` returns `causal`, `bidir`, `prefixlm` or
  `MASK-DOES-NOT-COUNT`.
- `sample_record(window, logp_none, logp_arm, top_none, top_arm)`:
  - `window = {index, text_seen, n_text, target_ids, target_strs}`.
  - `top_* = (ids, strs, probs)` at each scored position.
  - It returns one window of an arm's sample file, with `right_example` and `wrong_example`.
- `provenance()` reads `infra/pg/realizednull_provenance.json` and refuses any other program. Stamp with
  `python3 scripts/realizednull_stamp.py` immediately before each `pg run`.

**Analysis (N5).** Statistics:

- `per_draw_ratios(Y, Y_band)`.
- `decision_interval(Y, Y_band)` returns `{theta, lo, hi, logt, boot, n_degenerate, n_boot, D}`. `theta`, `lo` and
  `hi` are None when a full-sample cost is not positive.
- `difference_interval(c_draws, c_band)` returns `(mean, lo, hi)`. Pass it to `verdict` as
  `stats["Delta_M"] = {mean, lo, hi}`.
- `prediction_interval(x)`, `power_figures(s, D, delta)`, `pseudo_band_calibration(Y_rt_D, delta)` (gives `f_H2`).

`thresholds_from_controls(discovery)` reads:

- `discovery["families"][stat] = {s, D}` for stat in E, M, R, T, where s = sd(ln r_d) on D (None if not formed) and D
  is the valid draws after any top-up;
- `discovery["c_D"]` (`ident_mean`, `band_dup`, `band`);
- `discovery["f_H2"]`.

It returns δ, ε_M, every power figure, and `topup = {fires, stats_exceeding, run_families}`. `run_families` uses
`em`, `rt`, `emt`; `em` means both the zero and mean rows.

`gates(job_metrics, discovery)` takes these inputs. The docstring has the full list.

- `job_metrics` (job side):
  - `env`, with keys `transformers`, `torch`, `numpy`, `cuda`, `gpu_name`, `instance_type`, `_attn_implementation`;
  - `run`;
  - `mask`, the `--mask` flag;
  - `mask_probe = {native, forced_masks: on|off, forced: {mode: probe numbers}}`;
  - `pre0`, smoke only;
  - `ppl_R`, ppl on windows 0–97 for `none` and every `R.PRE_ARMS` key;
  - `pre1_reference`: R2's `none_causal` ppl in R3, otherwise None;
  - `ematch`: a list per EM slot, None for banked s0–s2, otherwise per-layer `{e_target, e_realized}`;
  - `construction[family]`: the `construct_draw` records without `Ue`;
  - `verify_C[family]`: `{N, targets}` per draw;
  - `gen_D[family]`: `{N_sum, target_sum}` per draw, where `target_sum` is the dose factor × the band's N_sum on D;
  - `readout_validity[stat] = {fit, positive_control, identity}`.
- `discovery`, computed on the windows of the phase:
  - `c_D`;
  - `c_D_draws[family]`, with None where no arm ran;
  - `Y_band_mean_D`;
  - `id_max`, and `id_windows` = `0-97` or `98-195`;
  - `boot[stat] = {n_degenerate, n_boot}`; omit M when G-MDENOM fires;
  - `f_H2`;
  - `noleak = {leaks: [...]}`, produced by N5's own G-NOLEAK scan;
  - `planned_draws[stat]`;
  - `c_D_band_R4`, R4 only.

Family names are `em`, `em_mean`, `rt`, `emt`, `rtall`, `rthalf`, `rt2x`, `haar`, `haar_mean`, and the exploratory
`spec`, `em_zt`, `rt_zt`, `rt_mean`, `spec_mean`.

`verdict(stats, gates, thresholds)`:

- `stats` = `{E, M or None, Delta_M or None, R, T, x_band, x_rt}`.
- It returns `{label, notes, numbers}`. Does-not-count labels name their failing gates, for example
  `RT-DOES-NOT-COUNT (G-REACH:rt, G-DRAWS:R)`.

**Figures (N6)** read `verdict.json` only. `numbers` carries every statistic, the RT prediction interval, δ, ε_M, the
power figures and `stopped_at`.

**Registered tests N3 and N5 still owe** (§6.1, §2.4):

- `test_probe_hooks_out_of_place` (N3);
- `test_no_confirm_stat_in_job_outputs` (N3 and N5);
- `test_noleak_script_flags_range` (N5);
- `test_unblind_refuses_without_committed_sha` (N5).

## For the coordinator

1. **G-PSEUDO's registered failing input does not fail the gate at D = 40.** "Cauchy log-costs" gives f_H2 = 0.05
   (quantiles), and over 60 seeds the mean was 0.049 with none above 0.10. Cauchy fails only at D = 10 (0.20). A
   contaminated sample (15% outliers) fails at D = 40 (0.15). The test records all of this, and the rule is unchanged.
   Decide whether §6.1 needs a note.
2. **Readings N1 encodes where the spec is silent or loose.** Each is tested; change any of them before N5 is built
   on it.
   - §2.2: a light layer with no bracketing grid point draws at the closest median.
   - §2.2: the residual target is N* − Σ_{L≠hl} N_L. The spec writes N*_L − (ΣN − N*), which equals this only with
     the sums taken over the other layers.
   - §2.2: each grid neighbour gets max_resample draws, in the order −1, +1, −2, +2.
   - §2.2: a closing round draws up to max_resample frames and keeps the first within 0.002·N* of its goal that also
     keeps the layer within 5%. Own-target redraws use the same tolerance. A round with no candidate layer ends the
     closing.
   - §2.2: pivot candidates are every frame drawn at the heaviest layer in the attempt, closest above and below.
     Frames are regenerated from the saved generator state.
   - §2.2: acceptance re-checks every heavy layer at 5% after the pivot (§0.3's definition).
   - §2.2: `construct_draw` retries an unreachable target too. The grid is seed-independent, so it ends exhausted
     with `reachable = False`.
   - §2.4: BIDIRECTIONAL maps to `bidir` whatever the image label says.
   - §6.1 G-MDENOM: "lies below" means the whole 95% interval is below max haar_mean.
   - §6.1 G-BRACKET: the share is over valid draws, the reference interval is open, and exactly 10% passes.
   - §6.1 G-DOSE: a dose family counts when it passes G-REACH, G-PIVOT and G-EXHAUST and has a valid draw. The
     geometric means are over valid draws.
   - §6.1 G-BOOT:M: when G-MDENOM fires, θ_M is not formed. The gate is recorded as a pass with value None, because
     Δ_M is a t-interval.
   - §6.4: MASK-UNKNOWN is added after the run gates. SEAL-BROKEN is added on every return.
3. **SPEC §0.4 P1–P3:** controller.py line numbers moved, which affects session 2 only. The GB-1 trim loop's
   `try/except` must be restated without the catch in N3. N1's signatures are recorded as built.
4. **Unfilled freeze cells.** At the tag, SPEC.md's title still says "DRAFT, not frozen", and the §0 freeze row was
   never filled. The freeze identity is recorded in `JOURNAL.md`: `0f0384c8`, 2026-11-02T01:37:28Z. The spec text
   was left as frozen.

## Resume steps

1. Run the next command above and confirm 134 passed.
2. Read SPEC §9.2 rows N5, N6, N3, §9.3 steps 4–10, and this file's API section.
3. Write N5, then N6, then N3, each with its tests. Commit named files only, on `science/realizednull`.
4. Run §9.3 step 5's dry run: the three commands, and every gate green.
5. Run step 6: stamp and launch the smoke R1.
