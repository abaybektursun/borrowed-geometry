# UNITE results

**Not closed: awaiting review by a different model.** Every result below carries this status. This is not a closeout.

Bucket root `B` = `s3://pg-lineage-769063704696/results/unite`. Local paths are relative to `studies/unite/results/`. Pre-registration: `../PREREG.md`, freeze 1 tag `unite-freeze-1` (4f00ea29), freeze 2 tag `unite-freeze-2` (94048a97, `../PREREG_FREEZE2.json`), §13 amendment tag `unite-amendment-13` (48251bad). Journal: `../JOURNAL.md`. Inputs: `B/inputs/7076e7e5407b/`.

**On the primary gradient readout, late-born clusters on O7 have median T 0.356 [0.307, 0.384] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.median_T_birth --> at birth, above the fake-pole median 0.159 [0.105, 0.216], so H_grown is not refuted, and no shared input also holds, p 0.578 [0.522, 0.632].** The two rules ask different things and both fire. The median cluster has T above the fake-pole median and below the two-halves reference of 0.805, at position 0.305 [0.200, 0.378] between them. Separately, 64.8% of live clusters lie inside the frozen band of single fake two-neuron poles, against 16.6% of two halves of one cluster, which gives the estimate p.

**A low T does not prove packing.** One broad feature built from separate upstream detectors also shows unrelated inputs. Muhammed Eliwat's recgen-checkpoints ran the first input-side test of this question, on Pythia-410m, and is the source of that caution (v23). Every claim here is at top-50 activation. Limits that stay on every Arm 1 number: the fake-pole reference is from T_15 only, and there is no usable energy-matched control.

## 1. Arm 1, J4 verdict

Primary set 841 clusters, born at or before T_13, 251 neurons. Bootstrap over neurons, 10,000 draws, seed 0, 95%. Artifacts: `j4/verdict_gradient.json`, `j4/verdict_direct.json`, sections `primary`, computed once from `B/j4a/1/out/`, `B/j4b/1/out/`, `B/j4c/1/out/` at commit 48251bad.

| readout | gradient (primary) | direct (secondary) | JSON path in `primary` |
|---|---|---|---|
| Clusters live, cancelled | 699, 142 | 705, 136 | `n_jobs`, `n_cancelled` |
| Median T at birth | 0.356 [0.307, 0.384] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.median_T_birth --> | 0.339 [0.296, 0.390] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_comparison.median_T_birth --> | `median_T` |
| Median X, W(J), W(O) | 0.614 <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_X -->, 1.681 <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_WJ -->, 2.731 <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_WO --> | 0.468 <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_X -->, 1.350 <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_WJ -->, 2.645 <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_WO --> | `median_X`, `median_WJ`, `median_WO` |
| Fake-pole median T, cluster-count weighted | 0.159 [0.105, 0.216] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.planted_median --> | 0.0046 [−0.0037, 0.0233] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_comparison.planted_median --> | `median_comparison.planted_median` |
| Intervals overlap | no, real T higher | no, real T higher | `median_comparison.birth_vs_planted` |
| Median two-halves reference T | 0.805 <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.median_ceiling --> | 0.869 <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_comparison.median_ceiling --> | `median_comparison.median_ceiling` |
| (T − fake-pole) / (two-halves reference − fake-pole) | 0.305 [0.200, 0.378] | 0.387 [0.331, 0.444] | `median_comparison.position_between_planted_and_ceiling` |
| f, f_c | 0.648, 0.166 | 0.291, 0.008 | `f`, `f_c` |
| p | 0.578 [0.522, 0.632] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.p --> | 0.285 [0.237, 0.334] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.p --> | `p` |
| Median T_own − T_foreign | 0.115 [0.096, 0.142] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_T_minus_T_foreign --> | 0.008 [−0.002, 0.016] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_T_minus_T_foreign --> | `median_T_minus_T_foreign` |
| Median T_foreign | 0.123 <!-- ref: studies/unite/results/j4/extras.json : gradient.median_T_foreign -->, n 594 | 0.332 <!-- ref: studies/unite/results/j4/extras.json : direct.median_T_foreign -->, n 705 | `j4/extras.json` |
| Median T at T_15, same pairs | 0.453 [0.422, 0.492] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.median_T_T15 --> | 0.361 [0.319, 0.425] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_comparison.median_T_T15 --> | `median_comparison.median_T_T15` |

**Verdicts returned by the frozen rules, as amended before unblinding.**

| rule | gradient, decides | direct, secondary |
|---|---|---|
| H_grown (§13) | Not refuted | Not refuted |
| No shared input (0.10, 0.20 lines) | Holds | Holds |
| H_context | Interval excludes 0: does not hold | Interval includes 0: holds |
| H_own-route (§13) | Does not hold | Does not hold |
| H_grown, original rule, superseded before unblinding | Refuted: median T inside the band | Not refuted: above the band |
| H_own-route, original rule, superseded before unblinding | Holds | Does not hold |

Two points a reader must keep beside this table.

1. **The H_grown headline turned on the §13 amendment.** Under the original rule the primary readout returned refuted. The amendment was committed before any J4 output was read, and the J1g journal entry had recorded the defect from control data.
2. **H_context does not compare like with like across readouts.** The direct foreign Gram keeps P's coefficients under another neuron's rows, as `PREREG.md` §2 says. The gradient foreign Gram differentiates the foreign neuron's own activation, so it carries that neuron's gate state at contexts it did not select, and 105 of 699 live clusters had no finite T_foreign. That difference was not written in the pre-registration (deviation 8). On the like-for-like direct readout T_foreign is 0.332 against T 0.339, so that readout's excess over the fake poles is not specific to this neuron's rows. I read the primary's H_context result as weaker than its interval suggests.

**Secondaries** (`j4/verdict_*.json`, same fields, sections `all_1049`, `tercile_0`, `tercile_1`, `tercile_2`; `flagged_vs_unflagged`, `sensitivity`, `sample_1`; `j4/extras.json`).

| secondary | gradient | direct |
|---|---|---|
| All 1,049: median T; p | 0.347 [0.301, 0.382] <!-- ref: studies/unite/results/j4/verdict_gradient.json : all_1049.median_T -->; 0.575 [0.524, 0.624] <!-- ref: studies/unite/results/j4/verdict_gradient.json : all_1049.p --> | 0.331 [0.285, 0.378] <!-- ref: studies/unite/results/j4/verdict_direct.json : all_1049.median_T -->; 0.291 [0.246, 0.337] <!-- ref: studies/unite/results/j4/verdict_direct.json : all_1049.p --> |
| Tercile L 0–10: n, cancelled; T; p | 316, 138; 0.242 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_0.median_T.point -->; 0.593 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_0.p.point --> | 316, 133; 0.176 <!-- ref: studies/unite/results/j4/verdict_direct.json : tercile_0.median_T.point -->; 0.471 |
| Tercile L 11–21: n, cancelled; T; p | 246, 4; 0.380 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_1.median_T.point -->; 0.604 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_1.p.point --> | 246, 3; 0.408 <!-- ref: studies/unite/results/j4/verdict_direct.json : tercile_1.median_T.point -->; 0.214 <!-- ref: studies/unite/results/j4/verdict_direct.json : tercile_1.f --> |
| Tercile L 22–31: n, cancelled; T; p | 279, 0; 0.383 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_2.median_T.point -->; 0.545 <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_2.p.point --> | 279, 0; 0.400 <!-- ref: studies/unite/results/j4/verdict_direct.json : tercile_2.median_T.point -->; 0.229 <!-- ref: studies/unite/results/j4/verdict_direct.json : tercile_2.f --> |
| Flagged minus unflagged median T | −0.112 [−0.230, 0.101] <!-- ref: studies/unite/results/j4/verdict_gradient.json : flagged_vs_unflagged.difference -->, corrected −0.194 <!-- ref: studies/unite/results/j4/verdict_gradient.json : flagged_vs_unflagged.difference_corrected_by_0.58 --> | −0.142 [−0.230, 0.002] <!-- ref: studies/unite/results/j4/verdict_direct.json : flagged_vs_unflagged.difference -->, corrected −0.244 <!-- ref: studies/unite/results/j4/verdict_direct.json : flagged_vs_unflagged.difference_corrected_by_0.58 --> |
| Sample 1: scored, cancelled; T; f | 564, 162; 0.298 <!-- ref: studies/unite/results/j4/verdict_gradient.json : sample_1.median_T -->; 0.707 | 564, 154; 0.267 <!-- ref: studies/unite/results/j4/verdict_direct.json : sample_1.median_T -->; 0.373 <!-- ref: studies/unite/results/j4/verdict_direct.json : sample_1.f --> |
| Maximum over older clusters; pooled older clusters | 0.404 <!-- ref: studies/unite/results/j4/verdict_gradient.json : sensitivity.median_T_max_over_older -->; 0.386 <!-- ref: studies/unite/results/j4/verdict_gradient.json : sensitivity.median_T_pooled_older --> | 0.400 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.median_T_max_over_older -->; 0.372 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.median_T_pooled_older --> |
| Fixed coefficients | no such Gram | 0.255 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.median_T_fixed_coefficients --> |
| Births at T_7, T_15 excluded | 0.355 <!-- ref: studies/unite/results/j4/verdict_gradient.json : sensitivity.excluding_births_T7_T15 --> | 0.332 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.excluding_births_T7_T15 --> |
| L under 3 (n; T) | 5; 0.090 <!-- ref: studies/unite/results/j4/verdict_gradient.json : sensitivity.shallow_L_under_3.median_T --> | 4; 0.051 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.shallow_L_under_3.median_T --> |

- At tercile L 11–21 the gradient H_grown comparison overlaps: 0.380 [0.316, 0.451] <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_1.median_comparison.median_T_birth --> against 0.217 [0.097, 0.385] <!-- ref: studies/unite/results/j4/verdict_gradient.json : tercile_1.median_comparison.planted_median -->. The direct readout does not. Terciles are descriptive.
- 44% of the shallow tercile's clusters are cancelled by the single frozen `W_noise`, against about 1% of the other two. Shallow-tercile numbers rest on the remaining 56%.
- The flag contrast's intervals include 0 on both readouts. Flagged clusters read lower in both, with 46 and 47 live flagged clusters.
- MLP share on S at birth, exploratory: median 0.402 <!-- ref: studies/unite/results/j4/extras.json : mlp_share_on_S_at_birth_exploratory.median -->, restricted 0.069 <!-- ref: studies/unite/results/j4/extras.json : mlp_share_on_S_at_birth_exploratory.restricted_median --> (`j4/extras.json`). It agrees with the gate's reading on half B.

**Samples.** Direct-readout pairs, `B/j4a/1/out/t08/samples/pairs.jsonl`. Scored most shared: L06N6273-:c3 at T_8, T 0.897, X 1.077, W 1.005 and 1.438, marking ` animated` in "commercial series we filmed and animated" (a 12.0) against ` analyze` in "Aggregate, distribute and analyze" (a 8.3). Scored least shared: L04N3542-:c2 at T_8, T 0.026, X 0.183, W 13.78 and 3.56, marking `mp` in "ACM SIGGRAPH Symp" (a 11.1) against `.dot` in code (a 11.9). Every step has `samples/pairs.jsonl`, at most two records per depth tercile. These records show the prompt, activations, g, u and top inputs, not an outcome right or wrong; T has no gold.

**Check.** T recomputed for 1,049 clusters by raw NumPy on the banked Grams, without the analysis code, differs from the verdict by at most 1.2e-7 on both readouts (`j4/extras.json`).

## 2. Arm 1, gates

Each failing input is shown beside its gate. Artifacts: `j1/pilot.json → gates`, `j1g/pilot_grad.json → gates`, `B/j0/1/out/metrics.json`, `B/j1/1/out/t*/metrics.json`, `B/j4*/1/out/t*/metrics.json`.

| gate | result | line | failing input | verdict |
|---|---|---|---|---|
| Known number, J0 | 0.0 | ≤ 1e-2 | Previous checkpoint's bank 0.161 | Pass, failing input fails |
| Completeness, J0 | 0.00093 | ≤ 1e-2 | Wrong-layer column 0.291 | Pass, failing input fails |
| Known number, 12 J4 loads, 4 J1 loads | 0.0 to 0.0017 | ≤ 1e-2 | 0.030 to 0.195 <!-- ref: studies/unite/results/j1/pilot.json : planted_band_at_other_checkpoints_exploratory.T_10.2.hi --> | Pass at every load |
| Completeness, 12 J4 loads, 4 J1 loads | 0.00085 to 0.00125 | ≤ 1e-2 | 0.169 to 0.332 | Pass at every load |
| Identity | Same context twice, T 1.0, n 30. 4 real pairs, T 0.992 | [0.9, 1.1] | Two poles −0.002 | Pass, failing input fails |
| Window | Median 0.029, P90 0.178 | 0.05, 0.25 | 16 tokens: 0.296, 0.932 | Pass, 256 tokens |
| W noise, direct | 13.3% of half B cancelled, `W_noise` 0.00312 <!-- ref: studies/unite/results/j1/pilot.json : freeze2.W_noise --> | under 40% | No cluster 98.5% | Pass, failing input fails |
| W noise, gradient | 10.0%, `W_noise` 0.00536 <!-- ref: studies/unite/results/j1g/pilot_grad.json : freeze2.W_noise --> | under 40% | No cluster 99.0% | Pass, failing input fails |
| Room, direct | Δ_B 0.749 <!-- ref: studies/unite/results/j1/pilot.json : gates.room.delta_B -->, median two-halves reference 0.899 <!-- ref: studies/unite/results/j1/pilot.json : gates.room.median_ceiling_B --> | max(m 0.205 <!-- ref: studies/unite/results/j1/pilot.json : gates.room.m -->, 0.20); ≤ 1.2 | Labels shuffled −0.537 <!-- ref: studies/unite/results/j1/pilot.json : gates.room.delta_labels_shuffled --> | Pass, failing input fails |
| Room, gradient | Δ_B 0.394 <!-- ref: studies/unite/results/j1g/pilot_grad.json : gates.room.delta_B -->, median two-halves reference 0.862 <!-- ref: studies/unite/results/j1g/pilot_grad.json : gates.room.median_ceiling_B --> | max(m 0.225 <!-- ref: studies/unite/results/j1g/pilot_grad.json : gates.room.m -->, 0.20); ≤ 1.2 | Labels shuffled −0.372 <!-- ref: studies/unite/results/j1g/pilot_grad.json : gates.room.delta_labels_shuffled --> | Pass, failing input fails |
| MLP share, half B | **0.408 <!-- ref: studies/unite/results/j1/pilot.json : gates.MLP_share.share -->** | ≥ 0.50 keeps direct | Restricted share 0.085 <!-- ref: studies/unite/results/j1/pilot.json : gates.MLP_share.restricted_share_half_B -->, must be under 0.50 | **Under the line: gradient primary**, failing input works |

Bands, count-matched, T_15, `PREREG_FREEZE2.json`. Gradient: [−0.067, 0.348] <!-- ref: studies/unite/results/j1g/pilot_grad.json : band_count_matched.0 -->, [0.036, 0.561] <!-- ref: studies/unite/results/j1g/pilot_grad.json : band_count_matched.1 -->, [0.064, 0.535] <!-- ref: studies/unite/results/j1g/pilot_grad.json : band_count_matched.2 -->. Direct: [−0.026, 0.175] <!-- ref: studies/unite/PREREG_FREEZE2.json : secondary_direct.band_edges.0 -->, [−0.087, 0.166] <!-- ref: studies/unite/PREREG_FREEZE2.json : secondary_direct.band_edges.1 -->, [−0.029, 0.177] <!-- ref: studies/unite/PREREG_FREEZE2.json : secondary_direct.band_edges.2 -->. Fake two-neuron poles kept 18, 20, 18; no reserve pair used (`B/j1/1/out/t15/metrics.json → scan`). Energy-matched pairs within 25% of a real cluster's ‖mean A‖: 1, 2, 0 through the gradient and 0, 1, 0 direct, so no usable band exists; the fake two-neuron poles carry about a quarter of a real cluster's ‖mean A‖ in the two deeper terciles.

## 3. Arm 2, F1

Artifact: `j2/report.json`, per-window values in `B/j2/1/out/per_item/`. 54 scored wikitext windows, bootstrap over windows, 10,000 draws. Gates at every hop: parent and child NLL equal SINKPATCH's banked values to every printed digit; k = 0 reproduces the child exactly; all text parameters reproduce the parent exactly. Failing input, Molmo2-4B's blocks: R −105.5, −45.1, −77.8, so not near 1.

**All three registered predictions are refuted.**

| hop | parent, child NLL | last 4 plus head NLL | R | predicted R | verdict |
|---|---|---|---|---|---|
| H5 LIBERO | 2.7149 <!-- ref: studies/unite/results/j2/report.json : hops.H5.gates.parent_nll -->, 3.0020 <!-- ref: studies/unite/results/j2/report.json : hops.H5.gates.k0_nll --> | 2.8478 [2.7453, 2.9506] | 0.537 [0.520, 0.556] <!-- ref: studies/unite/results/j2/report.json : hops.H5.prediction_last_4_head --> | 0.37 | Refuted, R higher |
| H5′ DROID | 2.7149 <!-- ref: studies/unite/results/j2/report.json : hops.H5.gates.parent_nll -->, 3.1100 | 2.8341 [2.7314, 2.9365] | 0.698 [0.686, 0.710] <!-- ref: studies/unite/results/j2/report.json : hops.H5p.prediction_last_4_head --> | 0.57 | Refuted, R higher. Carries SINKPATCH's G4 caveat |
| H4 | 2.5897 <!-- ref: studies/unite/results/j2/report.json : hops.H4.gates.parent_nll -->, 2.7149 <!-- ref: studies/unite/results/j2/report.json : hops.H4.gates.k0_nll --> | 2.6475 [2.5451, 2.7494] | 0.538 [0.513, 0.565] <!-- ref: studies/unite/results/j2/report.json : hops.H4.prediction_last_4_head --> | 0.77 | Refuted, R lower |

Other arms, R with mass share of the text tower's ‖ΔW‖²:

| arm | H5 | H5′ | H4 |
|---|---|---|---|
| Last 1 | 0.294 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_1.R -->, 0.029 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_1.mass_share --> | −1.068 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_1.R -->, 0.014 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_1.mass_share --> | −3.020 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_1.R -->, 0.021 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_1.mass_share --> |
| Last 3 | 0.501 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_3.R -->, 0.097 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_3.mass_share --> | −1.061 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_3.R -->, 0.053 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_3.mass_share --> | −7.759 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_3.R -->, 0.062 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_3.mass_share --> |
| Last 4 | 0.537 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_4.R -->, 0.132 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_4.mass_share --> | −1.034 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_4.R -->, 0.076 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_4.mass_share --> | −8.450 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_4.R -->, 0.083 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_4.mass_share --> |
| Last 12 | 0.666 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_12.R -->, 0.435 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_12.mass_share --> | −0.901 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_12.R -->, 0.277 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_12.mass_share --> | −9.602 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_12.R -->, 0.251 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_12.mass_share --> |
| Last 36 | 0.993 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_36.R -->, 1.000 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_36.mass_share --> | −0.726 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_36.R -->, 0.975 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_36.mass_share --> | −9.640 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_36.R -->, 0.695 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_36.mass_share --> |
| First 12 | 0.321 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.first_12.R -->, 0.189 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.first_12.mass_share --> | 0.179 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.first_12.R -->, 0.285 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.first_12.mass_share --> | −0.497 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.first_12.R -->, 0.175 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.first_12.mass_share --> |
| Head only | 0.000, 0.000 | 0.288 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.head.R -->, 0.013 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.head.mass_share --> | −7.972 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.head.R -->, 0.152 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.head.mass_share --> |
| Final norm only | −0.002 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.final_norm.R -->, 0.000 | −0.016 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.final_norm.R -->, 0.000 | −0.004 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.final_norm.R -->, 0.000 |

At H4 and H5′ blocks and head cannot be restored separately: each alone raises NLL, or recovers far less, and together they recover 0.538 <!-- ref: studies/unite/results/j2/report.json : hops.H4.arms.last_4_head.R --> and 0.698 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.arms.last_4_head.R -->. At H5 the head barely changed. This coupling was not registered.

Reverse arms, exploratory, top-1 agreement with the child (`j2/report.json → hops.*.reverse_top1_agreement_with_child`, samples `B/j2/1/out/samples/*_reverse_*`). H5: parent itself B1 0.463 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.parent_itself.B1 -->, LIBERO 0.850 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.parent_itself.LIBERO -->; with the child's last 3, 0.529 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.arms.rev_last_3.B1 -->, 0.900 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.arms.rev_last_3.LIBERO -->; last 36, 0.992 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.arms.rev_last_36.B1 -->, 1.000 <!-- ref: studies/unite/results/j2/report.json : hops.H5.reverse_top1_agreement_with_child.arms.rev_last_36.LIBERO -->. H5′: parent 0.518 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.reverse_top1_agreement_with_child.parent_itself.B1 -->, 0.825 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.reverse_top1_agreement_with_child.parent_itself.LIBERO -->; last 3, 0.525 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.reverse_top1_agreement_with_child.arms.rev_last_3.B1 -->, 0.725 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.reverse_top1_agreement_with_child.arms.rev_last_3.LIBERO -->; last 36, 0.573 <!-- ref: studies/unite/results/j2/report.json : hops.H4.reverse_top1_agreement_with_child.arms.rev_last_3.B1 -->, 0.725 <!-- ref: studies/unite/results/j2/report.json : hops.H5p.reverse_top1_agreement_with_child.arms.rev_last_3.LIBERO -->. H4: parent 0.718 <!-- ref: studies/unite/results/j2/report.json : hops.H4.reverse_top1_agreement_with_child.parent_itself.B1 -->, 0.875 <!-- ref: studies/unite/results/j2/report.json : hops.H4.reverse_top1_agreement_with_child.parent_itself.LIBERO -->; last 3, 0.573 <!-- ref: studies/unite/results/j2/report.json : hops.H4.reverse_top1_agreement_with_child.arms.rev_last_3.B1 -->, 0.000. The child's last 3 blocks do not transfer most of the child's text behaviour at any hop. This is text agreement, not robot success.

## 4. Arm 2, F2

Artifact: `j5/report.json`, per-window values in `B/j5/1/out/per_item/`. Mass table, before any forward: the top 10,000 of 350,208 neurons hold 5.1%, 4.4%, 4.8% of MLP ‖ΔW‖² at H5, H5′, H4, and a least-changed set within 5% exists for every k at every hop.

**H5, all-MLP two-halves reference R 0.773 [0.756, 0.792], all-attention 0.617 [0.601, 0.633].** Sides "both":

| k | top k R | tail R | top − tail | SV control R | reading |
|---|---|---|---|---|---|
| 10 | −0.006 | 0.001 <!-- ref: studies/unite/results/j5/report.json : hops.H5.arms.sv10_both.mass_share --> | [−0.009, −0.006] <!-- ref: studies/unite/results/j5/report.json : hops.H5.reading_by_k.10.sides.both.top_minus_tail --> | −0.055, mass not matched | Diffuse erosion by the rule, on recoveries close to zero |
| 100 | 0.002 | 0.002 | [−0.008, 0.006] <!-- ref: studies/unite/results/j5/report.json : hops.H5.reading_by_k.100.sides.both.top_minus_tail --> | −0.055 | Neither |
| 1,000 | 0.013 | 0.021 | [−0.013, −0.004] <!-- ref: studies/unite/results/j5/report.json : hops.H5.reading_by_k.1000.sides.both.top_minus_tail --> | −0.093 | Diffuse erosion |
| 10,000 | 0.059 | 0.136 | [−0.089, −0.065] <!-- ref: studies/unite/results/j5/report.json : hops.H5.reading_by_k.10000.sides.both.top_minus_tail --> | −0.069 | Diffuse erosion |

Input and output sides are in `reading_by_k`. Top k does not recover most at any k.

**H5′ and H4 are not read.** All-MLP two-halves reference R −0.409 [−0.500, −0.315] and −5.725 [−6.145, −5.334], under the 0.25 line, so no k has room. All-attention −0.009 <!-- ref: studies/unite/results/j5/report.json : hops.H5p.arms.all_attention.R --> and −0.639 <!-- ref: studies/unite/results/j5/report.json : hops.H4.arms.all_attention.R -->.

**F3 trigger.** Not triggered: no H5 arm's NLL upper bound is at or under 2.8585 within 25% of the mass (`j2/report.json → F3_trigger`, `j5/report.json → F3_trigger`). F3 stays parked. Exploratory note: that upper bound carries the between-window spread, so last 4 at R 0.537 [0.520, 0.556] <!-- ref: studies/unite/results/j2/report.json : hops.H5.prediction_last_4_head -->, mass share 0.132 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_4.mass_share -->, misses it at 2.9506 <!-- ref: studies/unite/results/j2/report.json : hops.H5.arms.last_4.nll_hi -->. Read on R's paired lower bound, last 4 and last 6 would clear it. The frozen rule decides. The parent itself remains the baseline that recovers everything.

## 5. Prediction grid

| prediction | predicted | observed | verdict | artifact |
|---|---|---|---|---|
| H_grown | no point registered | T 0.356 [0.307, 0.384] against fake poles 0.159 [0.105, 0.216] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.planted_median --> | Not refuted | `j4/verdict_gradient.json → primary` |
| No shared input | no point registered | p 0.578 [0.522, 0.632] | Holds | same |
| H_context | no point registered | 0.115 [0.096, 0.142], unlike objects; direct 0.008 [−0.002, 0.016] <!-- ref: studies/unite/results/j4/verdict_direct.json : primary.median_T_minus_T_foreign --> | Does not hold on primary, holds on direct | same, `j4/verdict_direct.json` |
| H_own-route | no point registered | T_15 0.453 [0.422, 0.492] <!-- ref: studies/unite/results/j4/verdict_gradient.json : primary.median_comparison.median_T_T15 -->, no overlap | Does not hold | `j4/verdict_gradient.json` |
| F1 last 4 plus head, H5 | R 0.37 <!-- ref: studies/unite/results/j2/report.json : hops.H5.prediction_last_4_head.predicted_R --> | 0.537 [0.520, 0.556] <!-- ref: studies/unite/results/j2/report.json : hops.H5.prediction_last_4_head --> | Refuted | `j2/report.json` |
| F1 last 4 plus head, H5′ | R 0.57 | 0.698 [0.686, 0.710] <!-- ref: studies/unite/results/j2/report.json : hops.H5p.prediction_last_4_head --> | Refuted | `j2/report.json` |
| F1 last 4 plus head, H4 | R 0.77 | 0.538 [0.513, 0.565] <!-- ref: studies/unite/results/j2/report.json : hops.H4.prediction_last_4_head --> | Refuted | `j2/report.json` |
| F2 | sparse against diffuse | H5: diffuse at k 10, 1,000, 10,000, neither at k 100. H5′, H4: not read | Sparse not supported at H5 | `j5/report.json` |

My own journal guesses, no rule attached (`../JOURNAL.md`). Right: MLP share under 0.50 <!-- ref: studies/unite/results/j4/verdict_gradient.json : freeze.gates.MLP_share.line -->; median T 0.25 to 0.45; p near 0.6; no shared input holds; H_grown not refuted under §13. Wrong: f_c near 0.05 (0.166); H_grown refuted, written before §13; H_own-route holds, written before §13. Room Δ near 0.3 to 0.5 was right on the gradient and low on the direct readout (0.749 <!-- ref: studies/unite/results/j4/verdict_gradient.json : freeze.gates.direct_room.delta_B -->).

## 6. Dimensions

- **Predictive.** All three F1 point predictions missed their intervals. Arm 1 rules were frozen on control data and read once.
- **Novel.** Not yet checked against the Goodfire companion paper, which is not out. New relative to the prior input-side test: SwiGLU, gate and up separated, fake-pole units in the input test, 841 clusters. New in Arm 2: block swap on a decoder with head arms; the head coupling.
- **Practical.** No measured win. T against LLM labelers on the same fake poles was not run. F2 gives no small restore that clears the frozen bar.

## 7. Compute

Launch to `STATUS`, one `g6e.2xlarge` each, 10.90 GPU-hours against a 24 cap.

| job | instance | prefix | GPU-h |
|---|---|---|---|
| J0 | i-0bda2980a56894b0f | `B/j0/1` | 0.12 |
| J1 | i-0323b0fd8ade08e4c | `B/j1/1` | 0.99 |
| J2 | i-0be084c91087c88eb | `B/j2/1` | 0.75 |
| J1g | i-0e9b993408cb40dd7 | `B/j1g/1` | 0.51 |
| J4a | i-0a459041a080c1c63 | `B/j4a/1` | 2.15 |
| J4b | i-0224429b5042b989d | `B/j4b/1` | 3.26 |
| J4c | i-0cdd6ac1807542a17 | `B/j4c/1` | 2.49 |
| J5 | i-03c9f4b5eda779a94 | `B/j5/1` | 0.63 |

## 8. Deviations

1. **J3 dropped**, by the user before any Arm 1 data (`PREREG.md` §0). Before that message I had read Eliwat's method text and result JSON at the pinned commit; none of it entered a job.
2. **H_grown and H_own-route amended**, by the coordinator, after freeze 2 and before any J4 output was read (`PREREG.md` §13). It changes the primary H_grown verdict, as §1 states.
3. **J1g added**, the frozen MLP-share branch, 0.51 GPU-h. It is a branch, not a rule change.
4. **J4 forwarded all 50 ranks**, 58,050 contexts against the queue's 35,089, so that any partition can be scored. Pre-registered.
5. **Reserve fake two-neuron poles** added at freeze. None used.
6. **LIBERO list source.** `ctrliface_gate0b.py` holds one synthetic instruction, so 40 instructions came from `studies/lineage/cross-lineage/results/parallax_pi0_endpoint_artifact_p1b_v1/result.json`.
7. **Energy-matched reference defect.** `PREREG.md` §3 used sqrt(X) of real clusters, which is not a cluster's energy. Found at J1, recorded. Reference fixed exploratorily in freeze 2; the band still has too few pairs. It decides nothing.
8. **Gradient foreign Gram.** It differentiates the foreign neuron's own activation, not P's coefficients under foreign rows as `PREREG.md` §2 defines. The journal's J4 plan said "foreign gradient Gram" without this difference; I found it when reading the verdict. It was skipped at T_15 for cost, so T_15-born clusters have no gradient T_foreign. No primary cluster is affected by the skip.
9. **Samples at T_15.** J1 wrote no pair record at T_15, a code defect; `j1/samples_t15.jsonl` was written offline. J4's T_15 step writes them.
10. **Overlap in time.** J2 ran beside J1, and J5 beside J4, launched in stated order. J5's first launch failed with `VcpuLimitExceeded` and succeeded eight minutes later on an unused prefix.
11. **First verdict attempt** failed on a shell word-splitting error before it read any Gram. The analysis then ran once.
12. **Choices the queue left open, fixed in the pre-registration:** O* as the single reference cluster, the foreign neuron rule, pair-level identity T, the W noise draw, F2's "recovers most" and singular-value reading, `H_grown`'s scoring per tercile.

## 9. Not verified

- No different model has read these artifacts.
- Fake-pole T through the gradient exists at T_15 only. Direct fake-pole bands at T_13, T_10, T_7 move (`j1/pilot.json → planted_band_at_other_checkpoints_exploratory`, for example [−0.99, 0.36] <!-- ref: studies/unite/results/j1/pilot.json : planted_band_at_other_checkpoints_exploratory.T_7.0 --> at T_7), so a T_15 reference at earlier births is an assumption.
- Laptop dry runs used transformers 5.20.2 from the harvest worktree's venv; clusters used the AMI's 5.9.0. J0 tested the O7 path on 5.9.0. The stub tower, not MolmoAct2, tested J2's and J5's code before their first real run.
- `sinkpatch` reference values are SINKPATCH's own, not re-derived beyond the reproduction gate.
- The gate's noise level is one number across depths, from half-A gate poles at T_15. Applied at earlier checkpoints and shallow layers it cancels unevenly, as §1 shows.

## 10. Coordinator check, 2026-11-01. Exploratory, after unblinding

This is the same model as the run, so it is not the review by a different model. Script `../scripts/j4_check.py`, which imports none of the study's code. Output `j4/reads/check.txt`. No frozen verdict changes.

**Reproduced from the banked Grams.** On both readouts: median T, median two-halves reference, f, f_c, p, T_15 medians and T_foreign. T agrees within 4.2e-6 on all 841 primary clusters, and the cancel flags are equal. Intervals under a different seed agree within 0.002.

1. **The gradient foreign Gram is mostly under the noise line.** Median own W is 1.68 and 2.73; median foreign W is 0.0030 and 0.0027; `W_noise` is 0.00536. Of 699 live clusters, 105 have no finite T_foreign and 398 more have a foreign W at or under `W_noise`. The frozen rule did not apply this filter to T_foreign. On the 196 clusters left, 109 neurons, 129 of them in the deep tercile: T 0.356 [0.316, 0.436], T_foreign 0.208 [0.122, 0.292], difference 0.086 [0.038, 0.124]. The frozen result stays "does not hold". It was read on a Gram that differs from §2's definition and is mostly noise.
2. **On the direct readout, the gap to the fake poles does not need this neuron's rows.** T_foreign is 0.332 against T 0.339. Fake two-neuron poles under foreign rows read 0.024, and under their own rows 0.004. By tercile, T and T_foreign are 0.176, 0.179; 0.408, 0.382; 0.400, 0.391. My reading of the formula, not a measurement: when coefficients are similar, `M_ij` sums products of upstream activations weighted by squared row weights, so any rows give a similar T. Fixed coefficients give 0.255 <!-- ref: studies/unite/results/j4/verdict_direct.json : sensitivity.median_T_fixed_coefficients -->.
3. **Fake two-neuron poles do not pass through the W filter that real clusters do.** Through the gradient, 12 of 18, 2 of 20 and 0 of 18 fake two-neuron poles are at or under `W_noise`. With the same filter the fake-pole median is 0.143 [0.092, 0.216] on 6, 18, 18 pairs. Weighted by live clusters instead of all clusters it is 0.177 [0.113, 0.243]. Neither overlaps median T [0.307, 0.384]. Direct, same filter: 0.003 [−0.006, 0.022]. The H_grown reading does not change.
4. **F2's tail sets are matched on mass, not on count.** At H5 they hold 12,249, 13,348, 19,706 and 56,478 neurons against k 10, 100, 1,000 and 10,000 (`j5/report.json → hops.H5.mass_table.k`). `CLAUDE.md` asks for a control matched on both, and the queue's rule did not. So "diffuse erosion" may partly be a count effect. The frozen rule still decides.

## 11. Document-disjoint secondary, 2026-11-01

Exploratory, after unblinding (`../PREREG.md` §14; review D1). Script `../scripts/doc_disjoint.py`, output `j4/doc_disjoint.json`. T recomputed from the banked Grams agrees with `j4/verdict_*.json` within 4.2e-6 (gradient) and 3.1e-6 (direct), with equal cancel flags, and the 841-cluster rows reproduce `primary` there. Every row uses the frozen primary two-halves references, 436, of which 386 live (gradient) and 391 live (direct); median two-halves reference 0.805 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.median_ceiling --> and 0.869 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.median_ceiling -->. The frozen headline in §1 still decides.

| readout | clusters | n | live | median T at birth | fake-pole median, weighted | intervals overlap | p | position between the fake poles and the two-halves reference |
|---|---|---|---|---|---|---|---|---|
| gradient | all primary, frozen | 841 | 699 | 0.356 [0.307, 0.384] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.median_T --> | 0.159 [0.105, 0.216] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.planted_median --> | no | 0.578 [0.522, 0.632] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.p --> | 0.305 [0.200, 0.377] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.position_between_planted_and_ceiling --> |
| gradient | J and O* share no document | 632 | 509 | 0.285 [0.254, 0.311] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.median_T --> | 0.151 [0.102, 0.207] | no | 0.661 [0.604, 0.716] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.p --> | 0.204 [0.119, 0.275] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.position_between_planted_and_ceiling --> |
| gradient | J and O* share a document | 209 | 190 | 0.562 [0.501, 0.610] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.shares_document.median_T --> | 0.181 [0.113, 0.244] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.shares_document.planted_median --> | no | 0.356 [0.254, 0.454] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.shares_document.p --> | 0.611 [0.493, 0.697] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.shares_document.position_between_planted_and_ceiling --> |
| direct | all primary, frozen | 841 | 705 | 0.339 [0.296, 0.390] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.median_T --> | 0.0046 [−0.0037, 0.0233] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.planted_median --> | no | 0.285 [0.237, 0.334] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.p --> | 0.387 [0.330, 0.444] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.position_between_planted_and_ceiling --> |
| direct | J and O* share no document | 632 | 516 | 0.258 [0.220, 0.306] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.median_T --> | 0.0044 [−0.0044, 0.0225] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.planted_median --> | no | 0.361 [0.302, 0.418] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.p --> | 0.294 [0.243, 0.349] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.position_between_planted_and_ceiling --> |
| direct | J and O* share a document | 209 | 189 | 0.571 [0.500, 0.621] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.shares_document.median_T --> | 0.0054 [−0.0026, 0.0261] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.shares_document.planted_median --> | no | 0.078 [0.040, 0.119] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.shares_document.p --> | 0.655 [0.573, 0.711] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.shares_document.position_between_planted_and_ceiling --> |

- **Gradient.** On the 509 live document-disjoint clusters, median T 0.285 [0.254, 0.311] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.median_T --> stays above the fake-pole median 0.151 [0.102, 0.207], so §13 would still read H_grown as not refuted, but the position between the fake poles and the two-halves reference falls from 0.305 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.position_between_planted_and_ceiling.point --> to 0.204 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.position_between_planted_and_ceiling.point --> and p rises from 0.578 to 0.661 (f 0.717 against 0.648).
- **Direct.** On the 516 live document-disjoint clusters, median T 0.258 [0.220, 0.306] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.median_T --> stays above the fake-pole median 0.0044 [−0.0044, 0.0225] <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.planted_median -->, the position falls from 0.387 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.position_between_planted_and_ceiling.point --> to 0.294 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.document_disjoint.position_between_planted_and_ceiling.point -->, and p rises from 0.285 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.median_T.point --> to 0.361 (f 0.366 against 0.291).

The review's "about 0.195" for the gradient position used the 841-cluster fake-pole weights; with the 632 clusters' own weights it is 0.204 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.document_disjoint.position_between_planted_and_ceiling.point -->. Two interval ends in §1 are rounded one step off their JSON values: the gradient position's upper end is 0.37746 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.gradient.all_primary.position_between_planted_and_ceiling.hi --> (§1 says 0.378) and the direct position's lower end is 0.33049 <!-- ref: studies/unite/results/j4/doc_disjoint.json : readouts.direct.all_primary.position_between_planted_and_ceiling.lo --> (§1 says 0.331). No verdict depends on either.
