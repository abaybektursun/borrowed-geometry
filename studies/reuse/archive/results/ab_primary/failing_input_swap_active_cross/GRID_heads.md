Jobs over 150: read at birth 150, not run 0, cancelled at birth 11, live at birth 139 (by load {'t06': 1, 't07': 3, 't08': 7, 't09': 14, 't10': 11, 't11': 27, 't12': 41, 't13': 35}), live at T_15 148, live at both 139, live under both instruments 138; ceiling reads at birth 138, splits at T_15 129; planted pairs 56; h 10.

# SPEC B verdict: attention heads as drivers (failing input: swap_active_cross)

Every number is in `studies/reuse/results/ab_primary/failing_input_swap_active_cross/verdict_heads.json` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; the head null's over pairs within tercile, birth loads weighted by their live-job count. h 10, direct head ranking, mean replacement.

| SPEC B §6 prediction | observed | outcome |
|---|---|---|
| Own head fall at frozen h 0.35 | 0.411 (median own fall at birth over 150 jobs, h 10) | point only: no range registered |
| head null at birth 0.05 | 0.273 [0.177, 0.362] | point only: no range registered |
| head ceiling at birth 0.55 | 0.872 over 138 reads | point only: no range registered |
| median I_head at birth 0.15 [0.08, 0.22] | 0.062 [0.021, 0.105] | refuted |
| so R1h not refuted | lower than the head null: its own outcome | refuted |
| R2h specific against foreign, not against activity-matched (interval containing 0) | foreign -0.083 [-0.097, -0.058]; activity-matched -0.228 [-0.252, -0.189] | refuted |
| R5h: I_head below I_MLP by 0.08 [0.02, 0.14] | I_head - I_MLP -0.150 [-0.204, -0.077] | refuted |
| H(J) concentrated in the four layers below L for over half the jobs | 81 of 139 live jobs (0.583) | landed |

| rule | observed | verdict |
|---|---|---|
| R1h | median I_head at birth 0.062 [0.021, 0.105] on 139 live jobs against the head null at birth 0.273 [0.177, 0.362] | lower than the head null: its own outcome |
| R2h | cross − foreign -0.083 [-0.097, -0.058]; cross − activity-matched -0.228 [-0.252, -0.189] | not specific: the interval against foreign and activity-matched is not above 0 |
| R5h | paired I_head − I_MLP -0.150 [-0.204, -0.077] on 138 jobs | heads carry less: the interval is below 0 |

SPEC B §1 row: I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows

| gate | value | failing input | identity | ok |
|---|---|---|---|---|
| known_number t15 | 0.0 | a_wrong at T_15: the previous grid checkpoint's exemplar_a: 0.19487728677276725 | 0.0 | pass |
| completeness t15 | 0.0010306638723704964 | the column from the wrong layer: 0.3238200545310974 | None | pass |
| head_check t15 | 0.0004684489977080375 | the wrong layer: 0.10789536312222481 | None | pass |
| identity t15 | 0.0 | own_direct_m10 (contexts over 1e-3): 2351 | None | pass |
| known_number t06 | 0.0 | a_wrong at T_6: the previous grid checkpoint's exemplar_a: 0.06333445371846437 | 0.0 | pass |
| completeness t06 | 0.001118676271289587 | the column from the wrong layer: 0.22408752143383026 | None | pass |
| head_check t06 | 0.0003379804256837815 | the wrong layer: 0.14937343448400497 | None | pass |
| identity t06 | 0.0 | own_direct_m10 (contexts over 1e-3): 1376 | None | pass |
| known_number t07 | 0.000819961463809643 | a_wrong at T_7: the previous grid checkpoint's exemplar_a: 0.07868939426605578 | 0.0 | pass |
| completeness t07 | 0.0012617202010005713 | the column from the wrong layer: 0.32522740960121155 | None | pass |
| head_check t07 | 0.0012003747979179025 | the wrong layer: 0.09704118221998215 | None | pass |
| identity t07 | 0.0 | own_direct_m10 (contexts over 1e-3): 1390 | None | pass |
| known_number t08 | 0.0008851542610905565 | a_wrong at T_8: the previous grid checkpoint's exemplar_a: 0.05364612084112383 | 0.0 | pass |
| completeness t08 | 0.0011829049326479435 | the column from the wrong layer: 0.24265962094068527 | None | pass |
| head_check t08 | 0.0018707632552832365 | the wrong layer: 0.23820842057466507 | None | pass |
| identity t08 | 0.0 | own_direct_m10 (contexts over 1e-3): 1481 | None | pass |
| known_number t09 | 0.00024701980075715423 | a_wrong at T_9: the previous grid checkpoint's exemplar_a: 0.029578937538463485 | 0.0 | pass |
| completeness t09 | 0.0008651390089653432 | the column from the wrong layer: 0.23180870711803436 | None | pass |
| head_check t09 | 0.000629425048828125 | the wrong layer: 0.13259492814540863 | None | pass |
| identity t09 | 0.0 | own_direct_m10 (contexts over 1e-3): 1640 | None | pass |
| known_number t10 | 0.0007734560594757688 | a_wrong at T_10: the previous grid checkpoint's exemplar_a: 0.1468453072399958 | 0.0 | pass |
| completeness t10 | 0.0012794611975550652 | the column from the wrong layer: 0.24074269086122513 | None | pass |
| head_check t10 | 0.000286877533653751 | the wrong layer: 0.09305600821971893 | None | pass |
| identity t10 | 0.0 | own_direct_m10 (contexts over 1e-3): 1549 | None | pass |
| known_number t11 | 0.0003021315977600342 | a_wrong at T_11: the previous grid checkpoint's exemplar_a: 0.12102014709698802 | 0.0 | pass |
| completeness t11 | 0.0009985077776946127 | the column from the wrong layer: 0.2558227553963661 | None | pass |
| head_check t11 | 0.0006281142705120146 | the wrong layer: 0.11375435069203377 | None | pass |
| identity t11 | 0.0 | own_direct_m10 (contexts over 1e-3): 1784 | None | pass |
| known_number t12 | 0.0008169767474135661 | a_wrong at T_12: the previous grid checkpoint's exemplar_a: 0.12603903111757375 | 0.0 | pass |
| completeness t12 | 0.0009582680650055408 | the column from the wrong layer: 0.2692252993583679 | None | pass |
| head_check t12 | 0.0005310589913278818 | the wrong layer: 0.10891059786081314 | None | pass |
| identity t12 | 0.0 | own_direct_m10 (contexts over 1e-3): 2008 | None | pass |
| known_number t13 | 0.0013254752973527384 | a_wrong at T_13: the previous grid checkpoint's exemplar_a: 0.1288775479989188 | 0.0 | pass |
| completeness t13 | 0.001132183417212218 | the column from the wrong layer: 0.2754121795296669 | None | pass |
| head_check t13 | 0.0008267894736491144 | the wrong layer: 0.14291097223758698 | None | pass |
| identity t13 | 0.0 | own_direct_m10 (contexts over 1e-3): 1911 | None | pass |
| positive_control | 0.411347434756446 | random-matched heads in place of own: median fall at birth must be under 0.25: 0.013299691105290784 | 0.0 | pass |
| room | -0.30241112884109334 | planted side labels shuffled within pair at the same loads (own and cross): -0.7358363779320369 | None | FAIL |
| cancel_share | 0.07333333333333333 | own and random head arms swapped in the bank: 1.0 | None | pass |
