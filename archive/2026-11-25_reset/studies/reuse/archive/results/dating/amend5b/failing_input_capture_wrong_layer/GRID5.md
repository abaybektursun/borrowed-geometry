Cases 243 (150 primary, 93 fresh) on 183 poles; live 149 primary, 91 fresh; loads 16 (t00..t15); contexts per load 4979.

# SPEC5 DATING verdict (amendment 5b): §10 grid and §7 predictions (failing input: capture_wrong_layer)

Every number is in `studies/reuse/results/dating/amend5b/failing_input_capture_wrong_layer/verdict_dating.json` with the artifact it was read from. r_J(t) = mean a_P over J at T_t / s_P(t); intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0. The 150 primary cases are discovery, the 93 fresh cases confirmation; live as SPEC4 at birth. Amendment 5b: s_P(t) is the scale run's median at T_t (studies/reuse/results/dating/2).

| row | predicted | observed | verdict |
|---|---|---|---|
| D1 fresh | 0.35 | not read | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| D2 | 1.4; 0.7 | not read | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| D3 | 0.5 | not read | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| gates | pass | 66 of 98 pass | FAIL: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15 |
| GPU hours | 1.8 | 1.038 h job wall time | landed |

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| D1 share with a doubling pair, fresh | 0.35 [0.2, 0.5] | outside [0.1, 0.7] | not read | not read: gates failed capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15 |
| D2 r_J(t_b)/r_J(t_b−2); r_O | 1.4 [1.1, 1.8]; 0.7 [0.5, 0.9] | outside [0.8, 2.5]; outside [0.3, 1.2] | not read | not read: gates failed capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15 |
| D3 share within one step | 0.5 [0.35, 0.65] | outside [0.2, 0.8] | not read | not read: gates failed capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15 |
| largest adjacent ratio, median | 1.6 [1.3, 2.0] | outside [1.1, 3] | 2.268 [1.897, 2.754] | landed (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| GPU hours | 1.8 [1.2, 2.6] | over 3.0 | 1.038 h of job wall time | landed |

| rule | primary (discovery) | fresh (confirmation) |
|---|---|---|
| D1 | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| D2 | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |
| D3 | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) | not read (gates failed: capture_identity t00, capture_identity t01, capture_identity t02, capture_identity t03, capture_identity t04, capture_identity t05, capture_identity t06, capture_identity t07, capture_identity t08, capture_identity t09, capture_identity t10, capture_identity t11, capture_identity t12, capture_identity t13, capture_identity t14, capture_identity t15, capture_identity scale t00, capture_identity scale t01, capture_identity scale t02, capture_identity scale t03, capture_identity scale t04, capture_identity scale t05, capture_identity scale t06, capture_identity scale t07, capture_identity scale t08, capture_identity scale t09, capture_identity scale t10, capture_identity scale t11, capture_identity scale t12, capture_identity scale t13, capture_identity scale t14, capture_identity scale t15) |

Curves (reported, no rule): median over live cases per checkpoint, valid pairs only (s_P(t) > 0.01 s_P(T_15)); valid share over all cases of the set.

| checkpoint | r_J primary | r_O primary | r_J fresh | r_O fresh | s_P median (fresh) | valid primary | valid fresh |
|---|---|---|---|---|---|---|---|
| T_0 | 6.713 | 8.277 | 8.197 | 11.634 | 0.000 | 0.160 | 0.301 |
| T_1 | 1.180 | 1.947 | 1.223 | 2.258 | 0.087 | 0.540 | 0.527 |
| T_2 | 1.019 | 2.232 | 1.987 | 4.319 | 0.215 | 0.613 | 0.634 |
| T_3 | 1.023 | 2.882 | 1.413 | 2.247 | 2.820 | 0.720 | 0.677 |
| T_4 | 1.182 | 2.295 | 1.212 | 1.979 | 8.889 | 0.807 | 0.720 |
| T_5 | 1.128 | 2.125 | 1.307 | 1.896 | 20.543 | 0.793 | 0.753 |
| T_6 | 1.004 | 1.809 | 1.075 | 1.822 | 48.362 | 0.887 | 0.796 |
| T_7 | 0.982 | 1.556 | 0.923 | 1.715 | 41.431 | 0.893 | 0.882 |
| T_8 | 0.947 | 1.690 | 0.916 | 1.579 | 25.196 | 0.933 | 0.871 |
| T_9 | 0.957 | 1.552 | 0.891 | 1.494 | 12.978 | 0.967 | 0.935 |
| T_10 | 0.933 | 1.448 | 0.961 | 1.453 | 5.742 | 0.987 | 1.000 |
| T_11 | 0.953 | 1.418 | 0.880 | 1.285 | 4.272 | 1.000 | 1.000 |
| T_12 | 0.977 | 1.294 | 0.939 | 1.278 | 4.796 | 1.000 | 1.000 |
| T_13 | 0.996 | 1.184 | 0.960 | 1.106 | 4.408 | 1.000 | 1.000 |
| T_14 | 0.993 | 1.110 | 1.009 | 1.091 | 3.619 | 1.000 | 1.000 |
| T_15 | 1.028 | 1.060 | 1.022 | 1.082 | 3.006 | 1.000 | 1.000 |

Doubling pairs (reported): primary 117 pairs, 11 at t_b; fresh 73 pairs, 7 at t_b.
Global scale: not available (the layer's median |ā| is banked by this run at T_15 only (t15/background.json) and by SPEC4 at T_5..T_13 and T_15 (results/birth/1/t*/background.json); T_0..T_4 and T_14 have none, so the 16-checkpoint statistics with s_P replaced by it cannot be formed).

B_15 stability and token coverage (reported, no rule): Jaccard of B_15 and the 1M-position top 1% 0.832; B_15 members' median share of positions with a > 0 0.551, with |a| > 0.5 |ā_200| 0.838; 1022000 positions.

| gate | value | failing input | identity | ok |
|---|---|---|---|---|
| known_number t00 | 0.0 | a_wrong at T_0: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.312225493873111 | 0.0 | pass |
| completeness t00 | 0.002849033335223794 | the column from the wrong layer: 0.3608144372701645 | None | pass |
| capture_identity t00 | 22.957395137263255 | P's neuron read at layer 3 (the hook on L-1): 22.957395137263255 | 0.0 | FAIL |
| known_number t01 | 0.0 | a_wrong at T_1: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 1.2749011732901587 | 0.0 | pass |
| completeness t01 | 0.0015712773893028498 | the column from the wrong layer: 0.330911248922348 | None | pass |
| capture_identity t01 | 40.17219822275075 | P's neuron read at layer 3 (the hook on L-1): 40.17219822275075 | 0.0 | FAIL |
| known_number t02 | 0.0 | a_wrong at T_2: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.08997557734586176 | 0.0 | pass |
| completeness t02 | 0.001593678374774754 | the column from the wrong layer: 0.3030632585287094 | None | pass |
| capture_identity t02 | 101.07223549978872 | P's neuron read at layer 3 (the hook on L-1): 101.07223549978872 | 0.0 | FAIL |
| known_number t03 | 0.0 | a_wrong at T_3: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.08787699735994971 | 0.0 | pass |
| completeness t03 | 0.0013878460158593953 | the column from the wrong layer: 0.37077200412750244 | None | pass |
| capture_identity t03 | 111.21573591122953 | P's neuron read at layer 3 (the hook on L-1): 111.21573591122953 | 0.0 | FAIL |
| known_number t04 | 0.0 | a_wrong at T_4: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12735407148425432 | 0.0 | pass |
| completeness t04 | 0.0008974310185294598 | the column from the wrong layer: 0.2756931185722351 | None | pass |
| capture_identity t04 | 135.99074532306835 | P's neuron read at layer 3 (the hook on L-1): 135.99074532306835 | 0.0 | FAIL |
| known_number t05 | 0.0 | a_wrong at T_5: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.05933579160573861 | 0.0 | pass |
| completeness t05 | 0.001219068537466228 | the column from the wrong layer: 0.2321346029639244 | None | pass |
| capture_identity t05 | 135.499532384797 | P's neuron read at layer 3 (the hook on L-1): 135.499532384797 | 0.0 | FAIL |
| known_number t06 | 0.0 | a_wrong at T_6: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.06333445371846437 | 0.0 | pass |
| completeness t06 | 0.001118676271289587 | the column from the wrong layer: 0.22408752143383026 | None | pass |
| capture_identity t06 | 68.6832524422879 | P's neuron read at layer 3 (the hook on L-1): 68.6832524422879 | 0.0 | FAIL |
| known_number t07 | 0.000819961463809643 | a_wrong at T_7: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.07868939426605578 | 0.0 | pass |
| completeness t07 | 0.0012617202010005713 | the column from the wrong layer: 0.32522740960121155 | None | pass |
| capture_identity t07 | 49.25235150080782 | P's neuron read at layer 3 (the hook on L-1): 49.25235150080782 | 0.0 | FAIL |
| known_number t08 | 0.0008851542610905565 | a_wrong at T_8: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.05364612084112383 | 0.0 | pass |
| completeness t08 | 0.0011829049326479435 | the column from the wrong layer: 0.24265962094068527 | None | pass |
| capture_identity t08 | 20.36868023221645 | P's neuron read at layer 3 (the hook on L-1): 20.36868023221645 | 0.0 | FAIL |
| known_number t09 | 0.00024701980075715423 | a_wrong at T_9: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.029578937538463485 | 0.0 | pass |
| completeness t09 | 0.0008651390089653432 | the column from the wrong layer: 0.23180870711803436 | None | pass |
| capture_identity t09 | 6.469266346242089 | P's neuron read at layer 3 (the hook on L-1): 6.469266346242089 | 0.0 | FAIL |
| known_number t10 | 0.0007734560594757688 | a_wrong at T_10: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.1468453072399958 | 0.0 | pass |
| completeness t10 | 0.0012794611975550652 | the column from the wrong layer: 0.24074269086122513 | None | pass |
| capture_identity t10 | 3.02584609097348 | P's neuron read at layer 3 (the hook on L-1): 3.02584609097348 | 0.0 | FAIL |
| known_number t11 | 0.0003021315977600342 | a_wrong at T_11: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12102014709698802 | 0.0 | pass |
| completeness t11 | 0.0009985077776946127 | the column from the wrong layer: 0.2558227553963661 | None | pass |
| capture_identity t11 | 1.8653475996204523 | P's neuron read at layer 3 (the hook on L-1): 1.8653475996204523 | 0.0 | FAIL |
| known_number t12 | 0.0008169767474135661 | a_wrong at T_12: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12603903111757375 | 0.0 | pass |
| completeness t12 | 0.0009582680650055408 | the column from the wrong layer: 0.2692252993583679 | None | pass |
| capture_identity t12 | 1.68084524513291 | P's neuron read at layer 3 (the hook on L-1): 1.68084524513291 | 0.0 | FAIL |
| known_number t13 | 0.0013254752973527384 | a_wrong at T_13: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.1288775479989188 | 0.0 | pass |
| completeness t13 | 0.001132183417212218 | the column from the wrong layer: 0.2754121795296669 | None | pass |
| capture_identity t13 | 1.5802226088846887 | P's neuron read at layer 3 (the hook on L-1): 1.5802226088846887 | 0.0 | FAIL |
| known_number t14 | 0.0017313122416193999 | a_wrong at T_14: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.13860545094057528 | 0.0 | pass |
| completeness t14 | 0.0010764695471152663 | the column from the wrong layer: 0.2910688892006874 | None | pass |
| capture_identity t14 | 0.8246320650097548 | P's neuron read at layer 3 (the hook on L-1): 0.8246320650097548 | 0.0 | FAIL |
| known_number t15 | 0.0 | a_wrong at T_15: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.19487728677276725 | 0.0 | pass |
| completeness t15 | 0.0010306638723704964 | the column from the wrong layer: 0.3238200545310974 | None | pass |
| capture_identity t15 | 0.35796789287815806 | P's neuron read at layer 3 (the hook on L-1): 0.35796789287815806 | 0.0 | FAIL |
| known_number scale t00 | 0.0 | a_wrong at T_0: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.312225493873111 | 0.0 | pass |
| completeness scale t00 | 0.002849033335223794 | the column from the wrong layer: 0.3608144372701645 | None | pass |
| capture_identity scale t00 | 22.957395137263255 | P's neuron read at layer 3 (the hook on L-1): 22.957395137263255 | 0.0 | FAIL |
| known_number scale t01 | 0.0 | a_wrong at T_1: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 1.2749011732901587 | 0.0 | pass |
| completeness scale t01 | 0.0015712773893028498 | the column from the wrong layer: 0.330911248922348 | None | pass |
| capture_identity scale t01 | 40.17219822275075 | P's neuron read at layer 3 (the hook on L-1): 40.17219822275075 | 0.0 | FAIL |
| known_number scale t02 | 0.0 | a_wrong at T_2: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.08997557734586176 | 0.0 | pass |
| completeness scale t02 | 0.001593678374774754 | the column from the wrong layer: 0.3030632585287094 | None | pass |
| capture_identity scale t02 | 101.07223549978872 | P's neuron read at layer 3 (the hook on L-1): 101.07223549978872 | 0.0 | FAIL |
| known_number scale t03 | 0.0 | a_wrong at T_3: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.08787699735994971 | 0.0 | pass |
| completeness scale t03 | 0.0013878460158593953 | the column from the wrong layer: 0.37077200412750244 | None | pass |
| capture_identity scale t03 | 111.21573591122953 | P's neuron read at layer 3 (the hook on L-1): 111.21573591122953 | 0.0 | FAIL |
| known_number scale t04 | 0.0 | a_wrong at T_4: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12735407148425432 | 0.0 | pass |
| completeness scale t04 | 0.0008974310185294598 | the column from the wrong layer: 0.2756931185722351 | None | pass |
| capture_identity scale t04 | 135.99074532306835 | P's neuron read at layer 3 (the hook on L-1): 135.99074532306835 | 0.0 | FAIL |
| known_number scale t05 | 0.0 | a_wrong at T_5: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.05933579160573861 | 0.0 | pass |
| completeness scale t05 | 0.001219068537466228 | the column from the wrong layer: 0.2321346029639244 | None | pass |
| capture_identity scale t05 | 135.499532384797 | P's neuron read at layer 3 (the hook on L-1): 135.499532384797 | 0.0 | FAIL |
| known_number scale t06 | 0.0 | a_wrong at T_6: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.06333445371846437 | 0.0 | pass |
| completeness scale t06 | 0.001118676271289587 | the column from the wrong layer: 0.22408752143383026 | None | pass |
| capture_identity scale t06 | 68.6832524422879 | P's neuron read at layer 3 (the hook on L-1): 68.6832524422879 | 0.0 | FAIL |
| known_number scale t07 | 0.000819961463809643 | a_wrong at T_7: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.07868939426605578 | 0.0 | pass |
| completeness scale t07 | 0.0012617202010005713 | the column from the wrong layer: 0.32522740960121155 | None | pass |
| capture_identity scale t07 | 49.25235150080782 | P's neuron read at layer 3 (the hook on L-1): 49.25235150080782 | 0.0 | FAIL |
| known_number scale t08 | 0.0008851542610905565 | a_wrong at T_8: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.05364612084112383 | 0.0 | pass |
| completeness scale t08 | 0.0011829049326479435 | the column from the wrong layer: 0.24265962094068527 | None | pass |
| capture_identity scale t08 | 20.36868023221645 | P's neuron read at layer 3 (the hook on L-1): 20.36868023221645 | 0.0 | FAIL |
| known_number scale t09 | 0.00024701980075715423 | a_wrong at T_9: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.029578937538463485 | 0.0 | pass |
| completeness scale t09 | 0.0008651390089653432 | the column from the wrong layer: 0.23180870711803436 | None | pass |
| capture_identity scale t09 | 6.469266346242089 | P's neuron read at layer 3 (the hook on L-1): 6.469266346242089 | 0.0 | FAIL |
| known_number scale t10 | 0.0007734560594757688 | a_wrong at T_10: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.1468453072399958 | 0.0 | pass |
| completeness scale t10 | 0.0012794611975550652 | the column from the wrong layer: 0.24074269086122513 | None | pass |
| capture_identity scale t10 | 3.02584609097348 | P's neuron read at layer 3 (the hook on L-1): 3.02584609097348 | 0.0 | FAIL |
| known_number scale t11 | 0.0003021315977600342 | a_wrong at T_11: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12102014709698802 | 0.0 | pass |
| completeness scale t11 | 0.0009985077776946127 | the column from the wrong layer: 0.2558227553963661 | None | pass |
| capture_identity scale t11 | 1.8653475996204523 | P's neuron read at layer 3 (the hook on L-1): 1.8653475996204523 | 0.0 | FAIL |
| known_number scale t12 | 0.0008169767474135661 | a_wrong at T_12: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.12603903111757375 | 0.0 | pass |
| completeness scale t12 | 0.0009582680650055408 | the column from the wrong layer: 0.2692252993583679 | None | pass |
| capture_identity scale t12 | 1.68084524513291 | P's neuron read at layer 3 (the hook on L-1): 1.68084524513291 | 0.0 | FAIL |
| known_number scale t13 | 0.0013254752973527384 | a_wrong at T_13: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.1288775479989188 | 0.0 | pass |
| completeness scale t13 | 0.001132183417212218 | the column from the wrong layer: 0.2754121795296669 | None | pass |
| capture_identity scale t13 | 1.5802226088846887 | P's neuron read at layer 3 (the hook on L-1): 1.5802226088846887 | 0.0 | FAIL |
| known_number scale t14 | 0.0017313122416193999 | a_wrong at T_14: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.13860545094057528 | 0.0 | pass |
| completeness scale t14 | 0.0010764695471152663 | the column from the wrong layer: 0.2910688892006874 | None | pass |
| capture_identity scale t14 | 0.8246320650097548 | P's neuron read at layer 3 (the hook on L-1): 0.8246320650097548 | 0.0 | FAIL |
| known_number scale t15 | 0.0 | a_wrong at T_15: the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1): 0.19487728677276725 | 0.0 | pass |
| completeness scale t15 | 0.0010306638723704964 | the column from the wrong layer: 0.3238200545310974 | None | pass |
| capture_identity scale t15 | 0.35796789287815806 | P's neuron read at layer 3 (the hook on L-1): 0.35796789287815806 | 0.0 | FAIL |
| scale | {"n_nonpositive_T15": 0, "min_valid_share_from_T9": 0.9547325102880658, "max_abs_diff_T15": 0.0} | each pole's scale-run T_15 median against the dating run's T_15 median of the next pole: 43.48078457499366 | 0.0 | pass |
| anchor | 0.0025975560545547227 | SPEC4's rho_P_J of the next case: 0.5464571529325414 | 0.0 | pass |
