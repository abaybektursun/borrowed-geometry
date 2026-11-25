Cases 150: live 149 (cancelled 1 free, 38 held); ceiling splits 129; planted pairs 56 (33 with B_t members in the unexcluded cross set); W1 rows 149.

# SPEC6 GENERIC verdict: §10 grid and §7 predictions (failing input: completeness_free)

Every number is in `studies/reuse/results/generic/failing_input_completeness_free/verdict_generic.json` with the artifact it was read from. Intervals: the nulls and the paired differences over pairs within tercile (terciles weighted as the primary cases), 2,000 draws, seed 0; the medians over cases over neurons, 2,000 draws, seed 0.

| rule | reading | outcome |
|---|---|---|
| N1 | not read | not read (gates failed: held_completeness, positive_control, room) |
| N2 | not read | not read (gates failed: held_completeness, positive_control, room) |
| N3 | not read | not read (gates failed: held_completeness, positive_control, room) |
| N4 | not read | not read (gates failed: held_completeness, positive_control, room) |
| W1 | not read | not read (gates failed: held_completeness, positive_control, room) |
| gates | known_number 0.000; completeness 0.001; identity 0.000; held_identity 0.000; held_completeness 0.795; known_a 0.004; known_b 0.001; known_c 0.000; positive_control null; room -0.722; cancel 0.007; exclusion 0.000; memory 20.947 | FAIL: held_completeness, positive_control, room |
| GPU hours | job wall 0.275 h | billed time is the launcher's record |

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| Δ_held, unexcluded null (N1) | 0.06 [0.03, 0.09] | outside [0.00, 0.15] | -0.079 [-0.246, -0.015] | refuted |
| Δ_held, 1%-excluded null | 0.01 [0.00, 0.03] | outside [−0.02, 0.06] | -0.045 [-0.480, -0.009] | refuted |
| Δ_cut (N2) | 0.015 [0.00, 0.03] | outside [−0.02, 0.06] | 0.029 [0.001, 0.053] | landed |
| null′_perlayer_free − null′_1%_free (N3) | 0.00 [−0.02, 0.02] | outside [−0.05, 0.05] | -0.042 [-0.082, -0.016] | landed |
| own′_held | 0.50 [0.42, 0.56] | outside [0.25, 0.70] | null | refuted |
| I′_held (N4) | 0.27 [0.20, 0.33] | outside [0.10, 0.45] | null [null, null] | refuted |
| null′_1%_held | 0.05 [0.03, 0.08] | outside [0.00, 0.12] | 0.068 [0.027, 0.139] | landed |
| members-alone fall, free; norm share 1 − held/free | 0.08; 0.6 | outside [0.02, 0.20]; outside [0.2, 0.9] | 0.086; -0.606 | refuted |
| W1 weights-only overlap at T_15 | 0.08 [0.05, 0.11] | outside [0.00, 0.25] | 0.120 [0.100, 0.140] | landed |
| proxy overlap at T_15 (reported) | 0.60 [0.5, 0.7] | outside [0.3, 0.9] | 0.700 [0.680, 0.720] | landed |
| GPU hours (one load) | 1.0 [0.7, 1.5] | over 2.5 | job wall 0.27 h (billed time is the launcher's record) | not read here |

Per tercile (reported, no rule):

| tercile | N1 Δ_held | N4: I′_held against null′_1%_held |
|---|---|---|
| 0 | -0.103 [-0.414, 0.002] | 0.550 [0.368, 0.710] against 0.115 [0.034, 0.271]: real T higher |
| 1 | -0.079 [-0.613, -0.007] | null [null, null] against 0.044 [-0.018, 0.091]: cannot be read: interval undefined |
| 2 | -0.054 [-0.060, -0.014] | null [null, null] against 0.046 [0.011, 0.122]: cannot be read: interval undefined |

| null (exclusion, scale) | median [interval] | p95 |
|---|---|---|
| none_free | 0.163 [0.109, 0.220] | 0.468 |
| none_held | 0.188 [0.092, 0.418] | 0.919 |
| g1_free | 0.067 [0.034, 0.089] | 0.384 |
| g1_held | 0.068 [0.027, 0.139] | 1.455 |
| g3_free | 0.026 [0.014, 0.041] | 0.172 |
| g3_held | 0.030 [0.020, 0.062] | 0.429 |
| pl1_free | 0.015 [0.008, 0.030] | 0.137 |
| pl1_held | 0.018 [0.010, 0.034] | 0.143 |

| gate | value | failing input | identity | ok |
|---|---|---|---|---|
| known_number | 0.0 | a_wrong at T_15: the previous grid checkpoint's exemplar_a: 0.19487728677276725 | 0.0 | pass |
| completeness | 0.0010306638723704964 | the column from the wrong layer: 0.3238200545310974 | None | pass |
| identity | 0.0 | own' (free) in place of the identity arm: contexts over 1e-3: 1464 | 0.0 | pass |
| held_identity | 0.0 | layer l replays the inv recorded at layer l-1: 0.20924876630306244 | 0.0 | pass |
| held_completeness | 0.7946933507919312 | the free-scale norm output in place of the held output: 0.7946933507919312 | 0.0 | FAIL |
| known_a | 0.0036050394715898297 | SPEC5's dating a_P at T_14 on the same contexts in place of SPEC4's T_15 bank: 0.1568091990306964 | 0.0 | pass |
| known_b | 0.001321498936096066 | the next case's SPEC4 falls: 0.12027125605840949 | 0.0 | pass |
| known_c | 0.0 | the 1%-excluded free null in place of the unexcluded one: 0.09637430689437243 | 0.0 | pass |
| positive_control | nan | random'_held in place of own'_held: nan | 0.0 | FAIL |
| room | -0.7224952791551802 | own and cross labels swapped within each pair with probability 1/2 (default_rng(0)): -50.32372657893098 | None | FAIL |
| cancel | 0.006666666666666667 | own' and random' swapped: 1.0 | None | pass |
| exclusion | 0 | the unexcluded pair sets against B_t: members found: 264 | 0 | pass |
| memory | 20.946566144 | | | reported |
