# READ: SPEC12 LOWLAYER, different-model read (Opus 5.5), 2026-11-03

The frozen readings reproduce: E1 is not separated, the gain holds and E2 is above 0. Two claims in the Decision go further than the bank supports. First, the strata differ on E1 and the gain but not on E2 or the per-context locking. Second, the proposed successor (a calendar-matched E1) already fires on SPEC5's deeper set, so it cannot tell an event from drift. Class counts: (a) 2, (b) 9, (c) 6.

Scope. Read-only on every existing file. New files only: `recount_reader.py` → `recount_reader.json` (seed 2, 2,000 draws, no study code imported) and `explore_reader.py` → `explore_reader.json` (exploratory, imports only `recount_reader.py`). Both files are in this directory. I ran both scripts twice and got the same numbers. No GPU, no API, no model.

## 1. Recount against Results 59 to 65 and the review's table

Every number is from `recount_reader.json` (low-layer: `lowlayer`; deeper: `deeper_SPEC5`). The verdict column is `verdict_lowlayer.json`.

| quantity | verdict (seed 0) | reader (seed 2) | agree |
|---|---|---|---|
| cases; live; neurons | 84; 84; 41 | 84; 84; 41 | yes |
| J_tok and O_tok equal to npz `tok` at the ranks | — | 1,344 case×load checks, 0 mismatches | yes |
| aP = sign·silu(gP)·uP vs banked aP; s_P vs items | asserted | equal (rtol 1e-12; s_P exactly equal) | yes |
| min valid share from T_9 | 0.964 | 0.9643 | yes |
| E1; within 1; null p95 | 0.440 [0.329, 0.545]; 37; 0.405 | 0.440 [0.341, 0.549]; 37; 0.393 | yes. p95 is 0.405 at seed 0 and 0.393 at seeds 1 and 2; the reading is unchanged |
| break − t_b: before / at / after | 54 (15 at −1) / 8 / 22 (14 at +1) | 54 (15) / 8 / 22 (14) | yes |
| gain; entering; excluded | 1.372 [1.094, 1.747]; 70; 12 + 2 | 1.372 [1.094, 1.754]; 70; 12 + 2 | yes |
| E2; J; mixed | 0.073 [0.005, 0.143]; 0.525; 0.451 | 0.074 [0.010, 0.142]; 0.525; 0.451 | yes |
| E2 variant (O* mean > 0 per context) | (recount) 0.054 [−0.018, 0.133] | 0.053 [−0.021, 0.135] | yes |
| locking J − O*; J; O* | 0.191 [0.097, 0.283]; 0.336; 0.145 | 0.191 [0.101, 0.285]; 0.336; 0.145 | yes |
| calendar percentile, ratio form (82) / log form (70) | 0.655 [0.598, 0.712] / (recount) 0.672 | 0.655 [0.597, 0.711] / 0.672 [0.602, 0.739] | yes. The verdict's 82-case number ranks raw ratio changes; the recount's 70-case number ranks log changes |
| E3 r_J; r_O | 3.247 [2.687, 3.921]; 1.832 [1.578, 2.571] | 3.247 [2.687, 3.896]; 1.832 [1.534, 2.555] | yes |
| E4; pair; null p95 | 0.131 [0.050, 0.222]; T_12; 0.214 | 0.131 [0.047, 0.223]; T_12; 0.214 | yes |
| births; share T_12 or T_13 | {5:2, 6:1, 8:4, 9:5, 10:11, 11:15, 12:17, 13:29}; 0.548 | the same; 0.548 | yes |
| J/O* aligned −8 … +3 | 0.122 … 0.896 | the same at all 12 offsets | yes |
| deeper E1; p95 | 0.300 [0.240, 0.364]; 0.275 | 0.300 [0.235, 0.364]; 0.275 | yes |
| deeper gain (n) | 1.092 [1.019, 1.204] | 1.092 [1.021, 1.205] (227; 12 + 1 excluded) | yes |
| deeper E2 (n); locking; calendar | 0.022 [−0.004, 0.049]; 0.143; 0.593 | 0.021 [−0.006, 0.048] (231); 0.143 [0.112, 0.174]; 0.593 [0.552, 0.634] | yes |

Results 59 against the gate records. The failing-input ranges check out: previous load 0.402 to 2.295, next load 0.280 to 2.134, layer above 0.070 to 14.46. The route agreement is 3.9e-8 and 72 of 72 gates pass. The deeper set's validity is taken from `dating/amend5b/verdict_dating.json → cases[].valid`; I did not rederive it. Its side means are recomputed from `dating/1/t<nn>/dating/*.npz`.

The recount found no disagreement with any number in Results 59 to 65 or the review's table. The wording items are in §3(b).

## 2. Gates (task 2)

The verdict reads every gate. If any gate fails, every rule becomes "not read" and the readings become `{"not read": failed}` (`verdict_lowlayer.py` `rule()`, `readings`).

| gate | could fail on this bank | sided | failing input fails for the stated reason |
|---|---|---|---|
| known_harvest ×16, known_harvest_new | yes (value 0.0 to 0.004 against a 0.02 line) | one-sided identity line, appropriate | yes: previous load 0.40 to 2.29; reversed ranks 0.154 |
| known_instrument ×16 | yes | one-sided | yes: next load 0.28 to 2.13. The value is the job's own record, not recomputed by the verdict, and only one pole (L03N1487+, layer 3) is read; see (c) |
| capture_identity ×16 | yes | one-sided | yes: layer above 0.070 to 14.5 > 1e-5. The value is the job's record |
| completeness ×16 | yes | — | in mode `completeness_minus_one` yes. In the normal run the gate's `failing_input_failed` is the constant `True`; see (c) |
| routes | yes | one-sided | yes: aP×1.1 gives 0.0999 at every load |
| clusterer | yes | — | `sample 1 left out` gives 1 violation. §5's registered input, a duplicated rank that `collect-clusters` must reject, was not run; see (c) |
| dating_known | yes | exact | yes: next-checkpoint q999 changes 147 births |
| global_scale | yes | — | yes: the sha256 and t_index checks refuse T_1's file |
| scale_validity | yes (0.964 against 0.90) | one-sided | the failing input exercises only the s_P(T_15) > 0 half, not the 0.90 share |
| null_power | yes | two-sided (0.1, 0.5), 0.405 inside | yes: with shuffled births, lo 0.287 < p95 |
| case_count | yes | one-sided | in mode yes (39 cases). `failing_input_failed` is the constant `True`; the 20-neuron floor is not exercised (amendment 12b-12 says so) |

## 3. Findings

### (a) Items that change a claim in the RESULTS section, the Decision or the review

**a1. The strata difference is established for E1 and the gain only, not for E2 or the per-context locking.** This is exploratory.
- Where: RESULTS Decision, "On every reported quantity the low-layer set reads higher … the low-layer birth carries a larger and context-level locked rise than the deeper birth". Also REVIEW F4, "differ in degree on every quantity … reported, not established".
- My numbers: a two-set bootstrap over neurons (each set resampled within itself, 2,000 draws, seed 2), low-layer minus deeper:
  - E1: +0.140 [0.016, 0.263]
  - gain: +0.280 [0.010, 0.666]
  - E2: +0.052 [−0.020, 0.130]
  - locking: +0.048 [−0.045, 0.145]
- The deeper set's own locking is 0.143 [0.112, 0.174], above 0 by its whole interval. So a context-level locked rise exists on both strata, and its size does not differ by this test.
- Proposed wording: "the low-layer birth carries a larger locked rise (E1, gain; exploratory two-set interval) than the deeper birth; the context-level quantities (E2, locking) are not shown to differ".
- Artifact: `explore_reader.json → strata_difference_low_minus_deeper`.

**a2. The proposed successor, a calendar-matched E1, can be computed from this bank, and it fires on both strata.** This is exploratory.
- Where: the RESULTS Decision ("Successor, not queued: a break test whose null holds the birth checkpoint fixed (a calendar-matched E1) … would give E1 the room this set's late births deny it"). Also REVIEW F6(a) and §3.
- My numbers: per case, I took own I(|break − t_b| ≤ 1) and subtracted the share of cases born ≥ 3 steps away whose break lies within one step of this t_b.
  - Low-layer: own 0.440 against others 0.095; difference 0.346 [0.243, 0.457], 84 cases.
  - SPEC5 deeper: own 0.300 against others 0.126; difference 0.174 [0.106, 0.241], 240 cases.
- This statistic tests whether break and birth are dependent. Drift combined with a threshold-crossing birth rule can produce that dependence (not shown here by a planted control), and the test fires on the set SPEC8 read as drift. So it does not have the power to separate an event from drift.
- A discriminating successor would need a positive control: drift curves with births dated by the same q999 rule.
- Artifact: `explore_reader.json → calendar_matched_E1`.

### (b) Items that change a number or a wording

**b1. E2's positive reading comes from layer 3 and from cases whose sides repeat documents.** This should be added to Limits, Results 63 and REVIEW F5.
- Per layer:
  - layer 3: 0.181 [0.069, 0.321] (23 cases, 13 neurons)
  - layer 1: 0.036 [−0.043, 0.116] (19 cases)
  - layer 2: 0.043 [−0.073, 0.163] (39 cases)
  - layer 0: −0.105 (3 cases)
- Documents: 54 of 84 cases have J contexts that share a document within J (169 repeated J contexts in all), and 59 have the same within O* (204).
  - On the 53 cases with at least 6 distinct documents a side, E2 is 0.036 [−0.011, 0.093] without deduplication and 0.029 [−0.029, 0.089] with one context per document.
  - The locking survives deduplication: 0.197 [0.118, 0.290].
- With a concentration window of 0 steps, the deeper set's E2 also fires: 0.068 [0.040, 0.098]. The low-layer set gives 0.117 [0.054, 0.186] at window 0 and 0.072 [0.017, 0.135] at window 2.
- Artifacts: `explore_reader.json → per_layer, dedup_E2, window_sensitivity`.

**b2. The gain's reading depends on the sign rule.** This should be added to Limits, beside "drops 12 cases".
- Under SPEC8's original rule, where the 12 cases are ranked below every fall: 1.137 [0.970, 1.514], not separated.
- With the 12 counted as the largest gains: 1.699 [1.276, 2.203].
- The frozen rule (drop) gives 1.372, between these two bounds. The 12 are cases where J's mean was ≤ 0 two steps before the birth, so they are rises. The frozen reading stands, but "H_same is refuted by the gain" holds only under the pre-data amended rule.
- Deeper set: 1.066 [0.990, 1.169] under the original rule; 1.165 [1.039, 1.249] counted as largest.
- Artifact: `explore_reader.json → gain_variants`.

**b3. Results 62 gives the wrong reason for 2 of the gain exclusions.**
- Sentence: "2 because t_b − 2 lies before the grid".
- The two cases are L00N2243-:c1 (t_b T_13) and L01N10764-:c6 (t_b T_11). No birth is before T_5, so t_b − 2 is always inside the grid. Both cases are excluded because t_b − 2 is not valid: s_P(t_b − 2) ≤ 0.01 s_P(T_15). Both also have J's mean < 0 at t_b − 2.
- Artifact: `verdict_lowlayer.json → cases[].valid, mean_J`.

**b4. The rise is not confined to the two-step window into t_b.**
- The two-step gain over elsewhere into t_b + 1 is 1.380 [1.265, 1.701] (80 cases), the same as into t_b (1.372). On the deeper set the window into t_b + 1 is larger than the window into t_b: 1.250 [1.175, 1.350] against 1.092. Both windows contain the birth step.
- The break's within-one-step share peaks at t_b on the low-layer set: 0.440 at t_b against 0.381 at t_b − 1 and 0.333 at t_b + 1. On the deeper set it peaks at t_b − 2 (0.354, against 0.300 at t_b).
- This is the clearest descriptive difference between the strata. It belongs beside Results 61 and 62.
- Artifacts: `explore_reader.json → gain_profile, break_offset_share`.

**b5. Part of what the birth rule dates is the threshold moving, not J rising.**
- In 15 of 84 cases, J's median activation is flat or falls from t_b − 1 to t_b while q999 falls. Across cases, the median q999 ratio at the birth is 0.794, which is one log10 histogram bin of 0.1; the median J ratio is 1.98.
- In 15 cases J sits within 10 percent above q999 at t_b.
- In 3 cases J is not present at some load after t_b + 1 (UNITE's rule permits this).
- Of the 15 threshold-moved births, 3 have the break within one step.
- This bears on the threat "selection built into the birth rule" (§8) and should be stated in Limits.
- Artifact: `explore_reader.json → dating`.

**b6. REVIEW F1, "Nothing in the pipeline is approximate", is too strong.**
- On the 87.6 percent of positions whose harvest prefix exceeds 256 tokens, the readout (the 256-token window) differs from the dating activation by a median relative difference of 1.149 at T_0, 0.154 at T_5, 0.075 at T_9, 0.037 at T_13 and 0.022 at T_15.
- The dating and the readout are two instruments that agree closely only late in training.
- Artifact: `verdict_lowlayer.json → gates.routes.reported_far_positions_median`.

**b7. The answering-agent count is wrong in two records.**
- RESULTS states "53 Claude Code Sonnet subagents in chunks of five", and `reasks.json → answering_record` says "53 chunk agents plus the re-ask agent".
- `manual_answering_models.jsonl` holds 53 records: 52 chunk agents (26 for s0, 26 for s1) and 1 re-ask agent.
- The records' model field is the alias `sonnet`, not `claude-sonnet-5-5` as amendment 12b-13 says. The full name appears only in `calls.jsonl`, written at prepare time.

**b8. The figure `fig1_lowlayer.png` has overlapping labels and one wrong count.**
- Every bar, interval, line and count matches the JSON, except that the legend's "240" is the deeper E1 and gain count; E2 is on 231 cases.
- Three labels overlap other text:
  - the "within-set null 95th pct 0.40 / 0.28" text overlaps the 0.44 value label;
  - the "1.37" label overlaps the legend;
  - "UNITE's birth t_b" overlaps the "84" count at +2.
- The bars T_5 0.024, T_13 0.345, third-set T_12 0.294 and T_13 0.309, and the 68 and 84 totals all check.

**b9. The ops record's times differ from the metrics.**
- `2026-11-03_reuse_lowlayer_run.md` says the download took "143 to 150 s at about 100 MB/s". The metrics give 119 to 156 s at 93 to 122 MB/s.
- The record says "load 63 s". The metrics give 62.9 s at T_15, the first load, and 4.7 to 4.9 s at the other 15 loads.
- Captures 6,876, windows 5,454, 12.83 M tokens, 103,368 to 105,003 tokens/s, peak memory 16.45 of 47.67 GB, 2,226 files, 9.5 MB and 4,529 s all check.
- Artifact: `lowlayer/1/t<nn>/metrics.json → download.seconds, load_s`.

### (c) Process defects

- **c1. The clusterer gate ran a substituted failing input.** §5 registers "an answer with a duplicated rank, which `collect-clusters` must reject". The verdict runs `sample 1 left out` instead. Neither amendment block records the change, and no artifact shows the duplicated-rank input being run. The partition check would catch a duplicated rank, but the registered input was not exercised.
- **c2. Two gates report a constant instead of a computed failure.** `completeness` and `case_count` hard-code `failing_input_failed = True` in the normal run (`verdict_lowlayer.py`, the `V2.gate(...)` calls). Their failure is exercised only in the mode runs.
- **c3. Two gates are read from the job's own records.** `known_instrument` and `capture_identity` take the job's `metrics.json` values without recomputing them. `known_instrument` reads one layer-3 pole. This is stated in amendment 12a-2, but the review's "SPEC8's instrument reproduces its banked captures exactly" rests on 36 contexts of one pole.
- **c4. The E1 null's p95 is seed-sensitive.** It is 0.405 at seed 0 and 0.393 at seeds 1 and 2. The reading is unchanged, but the RESULTS text quotes 0.405 as if it were fixed.
- **c5. The clusters may not be the same object as W4's.** The route here is Sonnet subagents in chunks of five under a proof-of-read gate. It found the Read tool cutting files at contexts #29 and #31 without notice. W4's 1,088 subagent answers relied on transcript audits instead. Whether those audits would have caught a silent cut at around 30 kB has not been checked. If they would not have, the W4 clusters of the existing poles and these clusters may differ, so the low-layer versus deeper comparison is not purely like for like. Follow-up outside this lane: check W4's subagent answers for answers that cover only the first ~30 contexts.
- **c6. Within-side document repetition is not controlled.** The spec filters J against O* by document but not within a side. 54 of 84 J sides repeat a document. In L01N3291+:c0, J is six NPR `/embed` iframe lines from repeated pages, and O* is eight copies of "journalArticle⟦peer⟧-review" boilerplate. Within-side documents inflate E2 (see b1) and reduce the effective count of contexts.

## 4. Samples (task 3)

- `t15/samples/known.json` and `new.json` hold real corpus contexts with their marked tokens. Two examples: L00N181+ rank 0 is " ♥" in a logo-design comment thread, with a_h 0.32781 equal to bank 0.32781 and aP 0.33046; L00N7551+ rank 0 is "記事", with a_h 0.27283 equal to bank and aP 0.26267. The harvest condition is exact, and the 256-token window is within 0 to 4 percent here.
- I rendered three cases from `requests/llc-clusterer-s0.jsonl`:
  - **L02N6099+:c1 (t_b T_8).** J is "H⟦opt⟧ v. Utah", "H⟦opp⟧a", "H⟦ope⟧ Dies Last", "MISS H⟦OP⟧KINS". O* is "H⟦ott⟧est" and "H⟦ott⟧entot" (12 lines). These are distinct token-level jobs: the subword after "H" is op… against ott.
  - **L03N231+:c0 (t_b T_10).** J is a token glued after punctuation ("the⟦.NET⟧", "our⟦.th⟧ere", "⟦&lt⟧;br"). O* is replacement-character byte pieces ("⟦ �⟧�"). These are distinct.
  - **L01N3291+:c0 (t_b T_13).** J is "player⟦/embed⟧" in NPR iframes. O* is "journalArticle⟦peer⟧-review". These are distinct but both are boilerplate with repeated pages (c6).
- J_tok equals the npz `tok` at J_ranks, and O_tok at O_ranks, for all 84 cases at all 16 loads (1,344 checks, 0 mismatches).

## 5. Dating (task 4)

- I re-dated every case pole from scratch: a_h at T_0 to T_14, the poles file's `a` at T_15, and the grid's q999 and max_abs (`grid/{1,1b}/out/t<T>_step<S>/stats/layer_0<L>.npz`), by UNITE's rule.
- Results: 0 of 84 births differ; all 84 J clusters are late_primary (later than the pole's earliest birth, not T_1, raw reading late, majority-matched in sample 1); all 84 O* are present at t_before.
- I would date no case differently under the rule. b5 shows what the rule dates.
- Artifact: `explore_reader.json → dating.rows`.

## 6. Clusterer bank (task 5)

- 256 plans, 256 responses, 256 `clusters.jsonl` rows and 256 calls, every id exactly once. All 128 poles have samples 0 and 1.
- Every response equals its `clusters.jsonl` row. Every answer partitions ranks 0 to 49, and every echo cluster equals the plan's double-negative ranks. Violations: 0.
- Re-asks: 2 withheld (ids llc:2 and llc:3) and 0 rejected, so 0.008 per request.
- Clusters per answer range from 1 to 12, with a mode of 4. 17.6 percent of answers contain a "miscellaneous" or "mixed" cluster.
- Artifact: `explore_reader.json → clusterer_bank`.
- For differences from W4, see c5 and b7.

## 7. Further exploratory readings

- **Per neuron, equal weight** (41 neurons): E1 0.425 [0.305, 0.560], E2 0.096 [0.026, 0.176], locking 0.200 [0.134, 0.272], gain 1.238 [1.084, 1.747].
- **Leave one neuron out**, for the four neurons with the most cases (L02N1112 with 7, L02N6099 with 6, L02N8967 with 6, L03N231 with 5): E1 0.418 to 0.455, gain 1.276 to 1.455, E2 0.054 to 0.084. No single neuron drives a reading.
- **Per layer, E1 against the within-layer null's p95:** layer 1 0.579 [0.316, 0.800] against 0.526; layer 2 0.385 [0.244, 0.533] against 0.359; layer 3 0.478 [0.235, 0.667] against 0.522. None is separated.
- Artifact: `explore_reader.json → per_neuron, per_layer`.
