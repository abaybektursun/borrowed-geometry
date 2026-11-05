# infra/neurons: the clean-neuron library

Phase 3 of `studies/neurons/CONSOLIDATION_2026-11-04.md` (section 4). The reproduction gate passes: 40 of 40 lines match, every number with a
full-precision difference of 0 against its committed verdict (`tests/neurons/test_reproduce.py`, below). Eight modules carry the instruments,
plus `toy.py`, a tiny decoder for selfchecks. Each module has `selfcheck()` on tiny tensors and fails loud (no try/except, no fallback).

    python3 -c "from infra.neurons import rules; print(rules.selfcheck())"        # any module but figures
    uv run --no-project --with matplotlib --with numpy python -c "import sys; sys.path.insert(0, '.'); from infra.neurons import figures; print(figures.selfcheck())"
    python3 -I tests/neurons/test_reproduce.py                                    # the gate; exit 0 when every line matches

## What each module replaces

| module | lines | carries | logic moved from (behaviour unchanged) |
|---|---|---|---|
| `capture` | 377 | the adapter (OLMo 3, OLMo 2, Gemma 3, Qwen 3); hooks on the MLP input, the attention weights and the attention output; the per-context attribution A and its coefficient c; completeness | `unite_route` (pack, upto_layer, capture, Rows, attribution, completeness), `instruments_adapter`, `instruments_linear` (c and its check), `reuse_ablate.direct_A` and `background_mean_a`, `instruments_values.capture_background`, `mechanics` (tap, attn_tap, o_tap), `neurons_harvest` (text_tower, forward, act_name, pole ids), `neuron_rw_core` (norm gains) |
| `write` | 272 | the written values (mean, zero, median, resample 0 to 3), at every window position or at the marked token, with the identity assertion; the readout; head zeroing; the identity gates' failing input; falls and the cancel rule; the column edit and the strength match | `reuse_ablate` (ablation_dict, replaced, readout, job_fall, cancel), `instruments_values`, `instruments_e5` (replaced_at, readout_marked), `mechanics` (ablate, write_neuron), `alwayson_edit` (edit_columns, strength_matching) |
| `sets` | 186 | top-m by attribution; the outlier set, global and within-layer; top-m excluded; random sets matched in |ā| or by layer; members alone | `reuse_ablate` (top_m, random_matched), `reuse_birth` (high_background, top_m_excluded, random_matched_excluded, set_flags, top_bank), `reuse_generic` (cut, members_alone, single_largest), `mechanics` (top_cells, layer_matched) |
| `references` | 173 | the two-neuron null (load- and tercile-weighted), the tercile-median null, the room between split-cluster halves and the null, permutation nulls, shuffled births, ARI and the average-linkage partition | `unite_route.planted_unit`, `verdict2.planted_ref`, `unite_analysis` (planted_median, delta, room_margin), `verdict_birthobject` (e1_null, e4_null), `driver_partition` (ari, average linkage), `neuron_rw_core.derangement` |
| `rules` | 258 | gates with failing inputs and identity values; three-way readings with lines (both directions, strict or inclusive); bootstraps over neurons, pairs, poles or groups with seeds; the tercile-weighted lower median and the plain median; exit codes 0/1/3/4/5; the grid line | `unite_stats` (boot_neurons, rule_median, tercile), `verdict.py` (boot, med_of, readable, vs_planted), `verdict2.py` (wq, gate, joint_rise), the bootstraps of `verdict_e1/e3/e4.py` and `verdict_mechanics.py` |
| `readers` | 172 | request sets in `neurons_llm`'s format with blind ids and the record-order coin, the answer key apart, collection with declines, the two constructed control groups, gate coh; model ids only from a settings file (default `infra/pg/settings/anthropic_opus55_high.json`) | `studies/reuse/scripts/judge_items.py`, `judge_verdict.py` (judge_labels, control_gate), the per-study copies in instruments |
| `figures` | 104 | one panel per claim: the null's interval and 95th percentile drawn, the rule's lines, the title the verdict's reading; a claim without a null needs its reason | the panel code of the 21 figure scripts |
| `banks` | 228 | the harvest bank's topk and stats, the scale, the corpus (sha256 checked) and its windows, the random-sequence vocabulary, the contexts format, the falls readers, the S3 pull command and the sha256 index check | `neurons_harvest` (context, pole_contexts), `neurons_corpus.load_tok`, `mechanics` (scale_from_q999, sampling_ids, window_ids, natural_windows, repeat_flag), `verdict.py` (fall_stats, set_of, read_arms) |
| `toy` | 107 | a tiny plain-torch decoder with the three families' module names | the stand-ins `mechanics._Toy` and, for selfchecks, the transformers-built tiny models |

Exit codes follow the instruments and mechanics convention: 0 read, 1 a failing input did not fail, 3 a known number missed, 4 a rule
cancelled, 5 an incomplete bank. The reuse scripts used 4 for an incomplete bank; their committed verdicts are not rewritten.

## The reproduction gate (`tests/neurons/test_reproduce.py`, 2026-11-04)

It recomputes, with infra/neurons only, the deciding numbers of seven committed verdicts from their banks: the cases read, the live flags, the
falls, the bootstraps (draw order and seed as committed), the nulls and the readings. Committed verdicts are read from this worktree; banks by
absolute path, read only: the reuse banks in this tree, the SPEC4 birth falls (`results/birth/1/t*/falls/*.npz`, not in main) in
`/Users/abaybektursun/projects/interp_research-clean-neurons`, the instruments banks in the main worktree, the mechanics npz bank in
`/Users/abaybektursun/projects/interp_research-clean-neurons`. E3's V is rebuilt
from the npz bank (average linkage on the attribution rows with the outlier columns removed), not taken from partitions.json. The test's own
failing input (R1c at bootstrap seed 1) prints DIFF, as it must. Printed lines, verbatim:

```
SPEC4 R1c I': recomputed 0.207 [0.156, 0.291] | committed 0.207 [0.156, 0.291] | max diff 0.0e+00 | MATCH | n 149 rows, 103 neurons
SPEC4 R1c null': recomputed 0.012 [0.002, 0.024] p95 0.172 | committed 0.012 [0.002, 0.024] p95 0.172 | max diff 0.0e+00 | MATCH
SPEC4 R1c reading: recomputed ("not refuted: no overlap and real I' is higher", {'overlap': False, 'side': 'real T higher'}) | committed ("not refuted: no overlap and real I' is higher", {'overlap': False, 'side': 'real T higher'}) | MATCH
SPEC4 R1c15 I': recomputed 0.294 [0.229, 0.345] | committed 0.294 [0.229, 0.345] | max diff 0.0e+00 | MATCH | n 150 rows, 104 neurons
SPEC4 R1c15 null': recomputed 0.065 [0.034, 0.088] p95 0.376 | committed 0.065 [0.034, 0.088] p95 0.376 | max diff 0.0e+00 | MATCH
SPEC4 R1c15 reading: recomputed ("not refuted: no overlap and real I' is higher", {'overlap': False, 'side': 'real T higher'}) | committed ("not refuted: no overlap and real I' is higher", {'overlap': False, 'side': 'real T higher'}) | MATCH
SHARED X1: recomputed 0.028 [0.002, 0.104] | committed 0.028 [0.002, 0.104] | max diff 0.0e+00 | MATCH | n 64 rows, 28 neurons
SHARED X1 reading: recomputed 'not separated: the interval contains 0.05' | committed 'not separated: the interval contains 0.05' | MATCH
SHARED X1f: recomputed -0.046 [-0.091, 0.030] | committed -0.046 [-0.091, 0.030] | max diff 0.0e+00 | MATCH | n 43 rows, 17 neurons
SHARED X1f reading: recomputed 'H_old refuted: the interval is below 0.05 (the dependence is shared)' | committed 'H_old refuted: the interval is below 0.05 (the dependence is shared)' | MATCH
SHARED Y1: recomputed -0.005 [-0.051, 0.028] | committed -0.005 [-0.051, 0.028] | max diff 0.0e+00 | MATCH | n 47 rows, 28 neurons
SHARED Y1 reading: recomputed 'H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)' | committed 'H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)' | MATCH
SHARED Y1f: recomputed -0.014 [-0.076, 0.025] | committed -0.014 [-0.076, 0.025] | max diff 0.0e+00 | MATCH | n 36 rows, 17 neurons
SHARED Y1f reading: recomputed 'H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)' | committed 'H_old-at-birth refuted: the interval is below 0.05 (at the birth the dependence is shared)' | MATCH
E1 A1 mean__u: recomputed 0.163 [0.109, 0.220] p95 0.468 | committed 0.163 [0.109, 0.220] p95 0.468 | max diff 0.0e+00 | MATCH
E1 A1 mean__e: recomputed 0.067 [0.034, 0.089] p95 0.384 | committed 0.067 [0.034, 0.089] p95 0.384 | max diff 0.0e+00 | MATCH
E1 A1 zero__u: recomputed 0.094 [0.040, 0.183] p95 0.661 | committed 0.094 [0.040, 0.183] p95 0.661 | max diff 0.0e+00 | MATCH
E1 A1 zero__e: recomputed 0.007 [-0.002, 0.032] p95 0.210 | committed 0.007 [-0.002, 0.032] p95 0.210 | max diff 0.0e+00 | MATCH
E1 A1 median__u: recomputed 0.152 [0.104, 0.213] p95 0.449 | committed 0.152 [0.104, 0.213] p95 0.449 | max diff 0.0e+00 | MATCH
E1 A1 median__e: recomputed 0.049 [0.024, 0.081] p95 0.434 | committed 0.049 [0.024, 0.081] p95 0.434 | max diff 0.0e+00 | MATCH
E1 A1 res_mean__u: recomputed 0.203 [0.158, 0.258] p95 0.472 | committed 0.203 [0.158, 0.258] p95 0.472 | max diff 0.0e+00 | MATCH
E1 A1 res_mean__e: recomputed 0.147 [0.119, 0.196] p95 0.338 | committed 0.147 [0.119, 0.196] p95 0.338 | max diff 0.0e+00 | MATCH
E1 A1 res_median__u: recomputed 0.203 [0.153, 0.259] p95 0.469 | committed 0.203 [0.153, 0.259] p95 0.469 | max diff 0.0e+00 | MATCH
E1 A1 res_median__e: recomputed 0.149 [0.114, 0.190] p95 0.333 | committed 0.149 [0.114, 0.190] p95 0.333 | max diff 0.0e+00 | MATCH
E1 R1: recomputed 0.041 [0.005, 0.084] G_mean 0.096 G_v 0.055 | committed 0.041 [0.005, 0.084] G_mean 0.096 G_v 0.055 | max diff 0.0e+00 | MATCH | n 56
E1 R1 reading: recomputed 'not separated' | committed 'not separated' | MATCH
E1 R1m: recomputed -0.006 [-0.017, 0.012] G_mean 0.096 G_v 0.103 | committed -0.006 [-0.017, 0.012] G_mean 0.096 G_v 0.103 | max diff 0.0e+00 | MATCH | n 56
E1 R1m reading: recomputed 'H_value refuted' | committed 'H_value refuted' | MATCH
E3 R1: recomputed -0.004 [-0.040, 0.024] | committed -0.004 [-0.040, 0.024] | max diff 0.0e+00 | MATCH | n 351 poles
E3 R1 reading: recomputed 'not separated' | committed 'not separated' | MATCH
E3 R2: recomputed -0.117 [-0.142, -0.093] | committed -0.117 [-0.142, -0.093] | max diff 0.0e+00 | MATCH | n 351 poles
E3 R2 reading: recomputed 'H_predict refuted' | committed 'H_predict refuted' | MATCH
E4 R1: recomputed 0.808 [0.759, 0.849] | committed 0.808 [0.759, 0.849] | max diff 0.0e+00 | MATCH | n 277 cases, 234 neurons
E4 R1 reading: recomputed 'EXPLORATORY: the forecast holds' | committed 'EXPLORATORY: the forecast holds' | MATCH
MECH R1 N_ind, line, reading: recomputed (1336, 0.2, 'holds') | committed (1336, 0.2, 'holds') | MATCH
MECH R2: recomputed 0.771 [0.706, 0.839] | committed 0.771 [0.706, 0.839] | max diff 0.0e+00 | MATCH | n 100
MECH R2 reading: recomputed 'refuted' | committed 'refuted' | MATCH
MECH R3: recomputed 8.000 [4.000, 12.000] | committed 8.000 [4.000, 12.000] | max diff 0.0e+00 | MATCH | n [100, 300]
MECH R3 reading: recomputed 'holds' | committed 'holds' | MATCH
FAILING INPUT SPEC4 R1c I' at seed 1: recomputed 0.207 [0.156, 0.297] | committed 0.207 [0.156, 0.291] | max diff 5.9e-03 | DIFF (fails as it must)
REPRODUCE OK: 40 of 40 lines match
```

## Jobs and the worked example

`infra/aws_pg/jobs/neurons_job.py` is the one job shape (command line, items, corpus check, metrics.json, the dry run on a tiny random Olmo 3
built from its transformers config with `uv run --offline`, nothing downloaded). One job per instrument: `neurons_capture`, `neurons_ablation`,
`neurons_screen`, `neurons_edit`. Each dry run passes every gate, every failing input fails (exit 0), and it checks the library against the
module it replaces, exactly: capture, direct_A, c, completeness and the background capture against `instruments_adapter`; the readout under a
write against `reuse_ablate.readout` and `instruments_e5.readout_marked`; the screen's sequences against `mechanics`; the edit against
`alwayson_edit`. Two port errors were caught this way and fixed before any use (a late-bound hook closure in `write.replaced`, and a summation
order in `capture.completeness`). None of the jobs has been launched.

`studies/mechanics/scripts/next0_control_forward/` (175 lines; verdict 77) is the first study on the library: mechanics NEXT item 0, the
control forward. Its dry run is green (exits 0, then 3 with run 1's E taken from the shuffled pass, then 5 without a bank). Its line is a
draft, not frozen on control data; it has not been launched.

## What was archived, and why nothing was

Nothing was moved to `infra/pg/archive/`. The rule is that a module moves only after its logic has a home here, and every candidate fails it
or is still imported at HEAD:
- `reuse_ablate2` (head attribution, mean-z head writes, the reader instrument), `unite_swap` (parent and child weight swaps scored on
  wikitext), `instruments_e2` (the presence penalty, onset, Kaplan-Meier and KL matching of generations) and `instruments_e5`'s input hold (T1)
  and members' residual write (T5) have no home in these modules.
- Every line module in `infra/pg` is still imported by a job, a dry run or a verdict script (counted on this branch), so a move would break
  HEAD; each one's code stays where it is, and stays reachable at the freeze tags.

## What was not migrated, and why

- Transport and infrastructure, kept as they are and called by the jobs: `neurons_llm` (the Message Batches transport), `neurons_harvest`
  (the harvest job, model loading, download and fetch), `neurons_corpus` (the corpus build).
- Study-specific analysis, not an instrument: `neurons_verdict` and `neurons_explain` (the already-clean study's verdict and explainer),
  `unite_analysis` (the Gram readouts), `reuse_birth.part_a` (the pre-birth bank), the mechanics screen's head, copying, T, U, P, R, F
  accumulators and weight moments (`mechanics.py`, `mechanics_screen.py`), `reuse_generic`'s held output-norm scale and norm probe,
  `unite_route`'s gradient attribution and planted scan, `reuse_ablate`'s gradient-times-activation ranking and linear fit,
  `instruments_linear.pred_fall`, and `alwayson_edit`'s generation flags.
- A different object: `reuse_estimators` estimates reuse between two fine-tune updates (lineage), not between a pole's clusters.
- The study verdict scripts themselves: each committed verdict stays produced by its own script at its freeze tag; the test above shows the
  library gives the same numbers.
