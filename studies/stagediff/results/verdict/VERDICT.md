# STAGEDIFF verdict — confirmatory (confirmation half), 2026-09-06T22:44:09.795055+00:00

Primary losing hop: **H5p**. H1 vs H2: **VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)**. H0: REFUTED (a hop loses).

## Battery by checkpoint

| ckpt | B1-beh | B2 | B3 ppl | pass@10 logit lens | pass@10 J-lens |
|---|---|---|---|---|---|
| C0 | 0.507 [0.397, 0.616] (n=73) | 0.491 [0.435, 0.547] (n=285) | 9.435 [8.659, 10.328] (n=?) | 0.304 [0.258, 0.351] (n=272) | fit-C0a: 0.251 [0.208, 0.298] (n=272); fit-C0b: 0.258 [0.212, 0.307] (n=272) |
| C1 | 0.466 [0.342, 0.575] (n=73) | 0.509 [0.453, 0.565] (n=285) | 9.318 [8.589, 10.146] (n=?) | 0.367 [0.316, 0.419] (n=272) | fit-C1: 0.328 [0.279, 0.380] (n=272) |
| C2 | 0.425 [0.315, 0.534] (n=73) | 0.502 [0.449, 0.561] (n=285) | 9.886 [9.097, 10.776] (n=?) | 0.350 [0.299, 0.402] (n=272) | fit-C2: 0.295 [0.249, 0.345] (n=272) |
| C3 | 0.370 [0.260, 0.479] (n=73) | 0.474 [0.418, 0.533] (n=285) | 13.518 [12.277, 14.922] (n=?) | 0.224 [0.182, 0.268] (n=272) | fit-C3: 0.089 [0.059, 0.121] (n=272) |
| C4 | 0.301 [0.205, 0.411] (n=73) | 0.453 [0.396, 0.512] (n=285) | 15.337 [13.915, 17.006] (n=?) | 0.202 [0.161, 0.246] (n=272) | fit-C4: 0.066 [0.040, 0.097] (n=272) |
| C5 | 0.205 [0.123, 0.301] (n=73) | 0.435 [0.375, 0.491] (n=285) | 20.376 [18.448, 22.567] (n=?) | 0.197 [0.156, 0.240] (n=272) | fit-C5: 0.069 [0.041, 0.098] (n=272) |
| C6 | 0.178 [0.096, 0.274] (n=73) | 0.442 [0.386, 0.502] (n=285) | 22.744 [20.879, 24.940] (n=?) | 0.195 [0.154, 0.237] (n=272) | fit-C6: 0.104 [0.073, 0.139] (n=272) |

## Hops

| hop | ΔB1-beh | ΔB2 | loses | L_beh | L_int k=10 | H1/H2 |
|---|---|---|---|---|---|---|
| H1 C0→C1 | -0.041 [-0.151, 0.082] (n=73) | 0.018 [-0.018, 0.053] (n=285) | False (B1 False, B2 False) | 0.081 [-0.176, 0.290] (n=73) | J: -0.307 [-0.511, -0.129] (n=272); LL: -0.209 [-0.363, -0.084] (n=272) | H1 (L_int < ½·L_beh: intermediates stay while the answer goes) (LL secondary: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)) |
| H2 C1→C2 | -0.041 [-0.110, 0.027] (n=73) | -0.007 [-0.035, 0.021] (n=285) | False (B1 False, B2 False) | 0.088 [-0.071, 0.226] (n=73) | J: 0.103 [0.049, 0.165] (n=272); LL: 0.046 [-0.029, 0.119] (n=272) | H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: UNDECIDED) |
| H3 C2→C3 | -0.055 [-0.151, 0.041] (n=73) | -0.028 [-0.074, 0.014] (n=285) | False (B1 False, B2 False) | 0.129 [-0.125, 0.344] (n=73) | J: 0.700 [0.600, 0.786] (n=272); LL: 0.360 [0.255, 0.461] (n=272) | VOID (J-lens band readout VOID on fit-C3: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer)) |
| H4 C3→C4 | -0.068 [-0.137, 0.000] (n=73) | -0.021 [-0.049, 0.007] (n=285) | False (B1 False, B2 False) | 0.185 [0.000, 0.360] (n=73) | J: 0.253 [0.034, 0.439] (n=272); LL: 0.097 [0.007, 0.180] (n=272) | VOID (J-lens band readout VOID on fit-C3,fit-C4: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: UNDECIDED (LL secondary: UNDECIDED) |
| H5 C4→C5 | -0.096 [-0.192, -0.014] (n=73) | -0.018 [-0.049, 0.014] (n=285) | False (B1 True, B2 False) | 0.318 [0.053, 0.560] (n=73) | J: -0.042 [-0.537, 0.282] (n=272); LL: 0.024 [-0.114, 0.149] (n=272) | VOID (J-lens band readout VOID on fit-C4,fit-C5: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: UNDECIDED (LL secondary: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)) |
| H5p C4→C6 | -0.123 [-0.219, -0.027] (n=73) | -0.011 [-0.049, 0.028] (n=285) | True (B1 True, B2 False) | 0.409 [0.111, 0.643] (n=73) | J: -0.569 [-1.196, -0.190] (n=272); LL: 0.036 [-0.116, 0.183] (n=272) | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes) (LL secondary: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)) |

## Floors

```
{
 "pass@10": {
  "abs_delta_C0_halves": 0.006433823529411742,
  "two_se": 0.0452800632244678,
  "tau_floor": 0.0452800632244678,
  "n": 272
 },
 "B1-beh": {
  "two_se": 0.11664405018189304,
  "tau_floor": 0.11664405018189304,
  "n": 73
 },
 "B2": {
  "two_se": 0.05862646819220277,
  "tau_floor": 0.05862646819220277,
  "n": 285
 },
 "ROT": {
  "identity_band_median": 0.9844701290130615,
  "identity_band_min": 0.9511494636535645,
  "identity_band_max": 0.9973784685134888,
  "n_tokens": 2332,
  "floor_one_minus_median": 0.015529870986938477,
  "cell": "results/stagediff/w6/rot-floor-C0/1"
 }
}
```

## Pair H1 (`results/stagediff/w3/pair-H1/3`)

- B1-beh: parent 0.507, child 0.466, n=73; I1 R N/A; Δ=0.000 [0.000, 0.000]; I1rand R N/A; Δ=0.000 [0.000, 0.000]; I2 R N/A; Δ=-0.438 [-0.562, -0.329]; R_rand mean None; head carries None; trace carries None
- B2: parent 0.491, child 0.509, n=285; I1 R N/A; Δ=0.000 [-0.011, 0.011]; I1rand R N/A; Δ=0.000 [0.000, 0.000]; I2 R N/A; Δ=-0.109 [-0.168, -0.046]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.040 vs null 0.010 → present False; top tokens ['：\n', '？\n', 'please', 'emoji', '请问', '：', '你知道', 'PLEASE', 'WITHOUT', 'prediction']
- ROT band median: own heads 0.672, parent head 0.675
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 0.5338382182894987, "k": 12, "lo": 0.22187178144210248, "n": 33, "rate": 0.36363636363636365}, "flip_any_swap": {"hi": 0.5338382182894987, "k": 12, "lo": 0.22187178144210248, "n": 33, "rate": 0.36363636363636365}, "flip_to_alt_swap": {"hi": 0.10426999901587139, "k": 0, "lo": 0.0, "n": 33, "rate": 0.0}, "n": 33, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 2.25, "hallucination_rate": 0.8333333333333334, "live": {"hi": 0.5635028250257673, "k": 1, "lo": 0.030053369411815023, "n": 6, "rate": 0.16666666666666666}, "n": 6, "tau_live": 10.720312499999991}}, "child": {"hallucination": {"delta_swap_median": 1.25390625, "hallucination_rate": 0.9166666666666666, "live": {"hi": 0.35387991372124555, "k": 1, "lo": 0.014865094239669363, "n": 12, "rate": 0.08333333333333333}, "n": 12, "tau_live": 10.720312499999991}, "positive_control": {"flip_any_rand": {"hi": 0.4616890993039748, "k": 10, "lo": 0.16834630593988026, "n": 34, "rate": 0.29411764705882354}, "flip_any_swap": {"hi": 0.7111651785765205, "k": 19, "lo": 0.3945389913538066, "n": 34, "rate": 0.5588235294117647}, "flip_to_alt_swap": {"hi": 0.14915573433878604, "k": 1, "lo": 0.005210906218596753, "n": 34, "rate": 0.029411764705882353}, "n": 34, "pass": true, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": true, "tau_live_from": "parent discovery half", "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)", "flip_to_alt_max": 0.029411764705882353, "exploratory_directional": {"tau_live": 10.720312499999991, "parent": {"n_correct": 38, "delta_swap_mean": 3.7991365131578947, "delta_rand_mean": 1.1004317434210527, "paired_diff": {"point": 2.698704769736842, "lo": 1.6284179687500002, "hi": 3.884924958881576, "se": 0.5760103449590087, "p_not_below": 1.0, "n": 38}, "directional_live_on_correct": {"rate": 0.10526315789473684, "lo": 0.041702573185549874, "hi": 0.2413052185573279, "k": 4, "n": 38}, "n_wrong_seen": 6, "live_on_wrong_seen": {"rate": 0.16666666666666666, "lo": 0.030053369411815023, "hi": 0.5635028250257673, "k": 1, "n": 6}, "cos_old_new_band_mean": 0.3683375647178452}, "child": {"n_correct": 34, "delta_swap_mean": 5.261730418485754, "delta_rand_mean": 1.1163904526654411, "paired_diff": {"point": 4.1453399658203125, "lo": 2.8618885040283204, "hi": 5.4120127285228055, "se": 0.6619644514517291, "p_not_below": 1.0, "n": 34}, "directional_live_on_correct": {"rate": 0.20588235294117646, "lo": 0.10349526842851586, "hi": 0.3679838819198484, "k": 7, "n": 34}, "n_wrong_seen": 12, "live_on_wrong_seen": {"rate": 0.08333333333333333, "lo": 0.014865094239669363, "hi": 0.35387991372124555, "k": 1, "n": 12}, "cos_old_new_band_mean": 0.5494598584835019}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: no readable trace

## Pair H4 (`results/stagediff/w3/pair-H4/2`)

- B1-beh: parent 0.370, child 0.301, n=73; I1 R N/A; Δ=0.027 [-0.041, 0.096]; I1rand R N/A; Δ=0.014 [0.000, 0.041]; I2 R N/A; Δ=-0.288 [-0.397, -0.192]; R_rand mean None; head carries None; trace carries None
- B2: parent 0.474, child 0.453, n=285; I1 R N/A; Δ=-0.007 [-0.042, 0.028]; I1rand R N/A; Δ=0.000 [-0.014, 0.014]; I2 R N/A; Δ=-0.091 [-0.158, -0.021]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.000 vs null 0.000 → present False; top tokens ['[…', ' […', ',...\n', '…\n', '...\n', ' \xa0 \xa0', ' […]\n\n', '[…]', '…\n\n\n', ' […]']
- ROT band median: own heads 0.975, parent head 0.961
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 0.3669868377861317, "k": 5, "lo": 0.08180707091220948, "n": 27, "rate": 0.18518518518518517}, "flip_any_swap": {"hi": 0.6601438437003481, "k": 13, "lo": 0.307432268576025, "n": 27, "rate": 0.48148148148148145}, "flip_to_alt_swap": {"hi": 0.18283466100127826, "k": 1, "lo": 0.006568145908046982, "n": 27, "rate": 0.037037037037037035}, "n": 27, "pass": true, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 0.541015625, "hallucination_rate": 0.7142857142857143, "live": {"hi": 0.6410655504689458, "k": 2, "lo": 0.08221892324928332, "n": 7, "rate": 0.2857142857142857}, "n": 7, "tau_live": 2.6367187499999996}}, "child": {"hallucination": {"delta_swap_median": 0.26611328125, "hallucination_rate": 0.875, "live": {"hi": 0.47088818505608376, "k": 1, "lo": 0.022417491199971912, "n": 8, "rate": 0.125}, "n": 8, "tau_live": 2.6367187499999996}, "positive_control": {"flip_any_rand": {"hi": 0.2099115525545071, "k": 1, "lo": 0.007716666057951335, "n": 23, "rate": 0.043478260869565216}, "flip_any_swap": {"hi": 0.6318862505482785, "k": 10, "lo": 0.25634635211064416, "n": 23, "rate": 0.43478260869565216}, "flip_to_alt_swap": {"hi": 0.2099115525545071, "k": 1, "lo": 0.007716666057951335, "n": 23, "rate": 0.043478260869565216}, "n": 23, "pass": true, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": false, "tau_live_from": "parent discovery half", "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)", "flip_to_alt_max": 0.043478260869565216, "exploratory_directional": {"tau_live": 2.6367187499999996, "parent": {"n_correct": 26, "delta_swap_mean": 3.373103215144231, "delta_rand_mean": -0.9918165940504807, "paired_diff": {"point": 4.364919809194712, "lo": 2.8290733924278846, "hi": 6.074996948242186, "se": 0.8175696217178834, "p_not_below": 1.0, "n": 26}, "directional_live_on_correct": {"rate": 0.5, "lo": 0.32060593402470916, "hi": 0.6793940659752908, "k": 13, "n": 26}, "n_wrong_seen": 7, "live_on_wrong_seen": {"rate": 0.2857142857142857, "lo": 0.08221892324928332, "hi": 0.6410655504689458, "k": 2, "n": 7}, "cos_old_new_band_mean": 0.7231099231115409}, "child": {"n_correct": 23, "delta_swap_mean": 2.05078125, "delta_rand_mean": -0.9110054347826086, "paired_diff": {"point": 2.9617866847826084, "lo": 1.8581479279891304, "hi": 4.182080078124999, "se": 0.6030165210128204, "p_not_below": 1.0, "n": 23}, "directional_live_on_correct": {"rate": 0.391304347826087, "lo": 0.22157622687390552, "hi": 0.5921447775576323, "k": 9, "n": 23}, "n_wrong_seen": 8, "live_on_wrong_seen": {"rate": 0.125, "lo": 0.022417491199971912, "hi": 0.47088818505608376, "k": 1, "n": 8}, "cos_old_new_band_mean": 0.7261823395320347}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: VOID (relevance readout has no power: 0 for δ̄ and 0 for every null draw)

## Pair H5 (`results/stagediff/w3/pair-H5/2`)

- B1-beh: parent 0.301, child 0.205, n=73; I1 R=0.000 [0.000, 0.000]; I1rand R=0.000 [0.000, 0.000]; I2 R=-1.857 [-8.500, -0.538]; R_rand mean -0.5; head carries False; trace carries False
- B2: parent 0.453, child 0.435, n=285; I1 R N/A; Δ=0.000 [0.000, 0.000]; I1rand R N/A; Δ=-0.004 [-0.011, 0.000]; I2 R N/A; Δ=-0.098 [-0.158, -0.039]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.000 vs null 0.000 → present False; top tokens [' [...', ' [...]\n\n', ' […', '[…', "...',", '...\r\n', ' (...', ' (...)', ' ...\r\n', ' [...]']
- ROT band median: own heads 0.923, parent head 0.923
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 0.3333498734888326, "k": 3, "lo": 0.047490036769455096, "n": 22, "rate": 0.13636363636363635}, "flip_any_swap": {"hi": 0.6126518167010261, "k": 9, "lo": 0.23255816086354597, "n": 22, "rate": 0.4090909090909091}, "flip_to_alt_swap": {"hi": 0.14865487660514556, "k": 0, "lo": 0.0, "n": 22, "rate": 0.0}, "n": 22, "pass": true, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 0.26611328125, "hallucination_rate": 0.875, "live": {"hi": 0.47088818505608376, "k": 1, "lo": 0.022417491199971912, "n": 8, "rate": 0.125}, "n": 8, "tau_live": 4.378906249999998}}, "child": {"hallucination": {"delta_swap_median": 0.56201171875, "hallucination_rate": 1.0, "live": {"hi": 0.39033429165637346, "k": 0, "lo": 0.0, "n": 6, "rate": 0.0}, "n": 6, "tau_live": 4.378906249999998}, "positive_control": {"flip_any_rand": {"hi": 0.37881983053980567, "k": 2, "lo": 0.03736125876428492, "n": 15, "rate": 0.13333333333333333}, "flip_any_swap": {"hi": 0.751904647673791, "k": 8, "lo": 0.3011697987531101, "n": 15, "rate": 0.5333333333333333}, "flip_to_alt_swap": {"hi": 0.2981653010887565, "k": 1, "lo": 0.01186689536153232, "n": 15, "rate": 0.06666666666666667}, "n": 15, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": false, "tau_live_from": "parent discovery half", "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)", "flip_to_alt_max": 0.06666666666666667, "exploratory_directional": {"tau_live": 4.378906249999998, "parent": {"n_correct": 23, "delta_swap_mean": 2.05078125, "delta_rand_mean": -0.9110054347826086, "paired_diff": {"point": 2.9617866847826084, "lo": 1.8581479279891304, "hi": 4.182080078124999, "se": 0.6030165210128204, "p_not_below": 1.0, "n": 23}, "directional_live_on_correct": {"rate": 0.21739130434782608, "lo": 0.09663977965448592, "hi": 0.4190348318675122, "k": 5, "n": 23}, "n_wrong_seen": 8, "live_on_wrong_seen": {"rate": 0.125, "lo": 0.022417491199971912, "hi": 0.47088818505608376, "k": 1, "n": 8}, "cos_old_new_band_mean": 0.7261823395320347}, "child": {"n_correct": 15, "delta_swap_mean": 2.18876953125, "delta_rand_mean": -0.3796875, "paired_diff": null, "directional_live_on_correct": {"rate": 0.2, "lo": 0.0704754929173392, "hi": 0.45185448924055305, "k": 3, "n": 15}, "n_wrong_seen": 6, "live_on_wrong_seen": {"rate": 0.0, "lo": 0.0, "hi": 0.39033429165637346, "k": 0, "n": 6}, "cos_old_new_band_mean": 0.7440630368249757}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: VOID (relevance readout has no power: 0 for δ̄ and 0 for every null draw)

## Pair H5p (`results/stagediff/w3/pair-H5p/1`)

- B1-beh: parent 0.301, child 0.178, n=73; I1 R=0.556 [0.000, 1.600]; I1rand R=0.111 [-0.333, 0.785]; I2 R=-1.111 [-5.667, -0.261]; R_rand mean -0.125; head carries False; trace carries False
- B2: parent 0.453, child 0.442, n=285; I1 R N/A; Δ=0.025 [-0.011, 0.060]; I1rand R N/A; Δ=0.004 [-0.007, 0.014]; I2 R N/A; Δ=-0.098 [-0.161, -0.032]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.000 vs null 0.000 → present False; top tokens [' […', '[…', '…\n', ',...\n', ' \xa0', ' …\n\n', '...\n', ' […]\n\n', ' […]', '...\r\n']
- ROT band median: own heads 0.934, parent head 0.938
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 0.3333498734888326, "k": 3, "lo": 0.047490036769455096, "n": 22, "rate": 0.13636363636363635}, "flip_any_swap": {"hi": 0.6126518167010261, "k": 9, "lo": 0.23255816086354597, "n": 22, "rate": 0.4090909090909091}, "flip_to_alt_swap": {"hi": 0.14865487660514556, "k": 0, "lo": 0.0, "n": 22, "rate": 0.0}, "n": 22, "pass": true, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 0.26611328125, "hallucination_rate": 0.875, "live": {"hi": 0.47088818505608376, "k": 1, "lo": 0.022417491199971912, "n": 8, "rate": 0.125}, "n": 8, "tau_live": 4.378906249999998}}, "child": {"hallucination": {"delta_swap_median": 0.9375, "hallucination_rate": 0.6923076923076923, "live": {"hi": 0.5763065701492199, "k": 4, "lo": 0.12680703567070326, "n": 13, "rate": 0.3076923076923077}, "n": 13, "tau_live": 4.378906249999998}, "positive_control": {"flip_any_rand": {"hi": 0.5025637616051964, "k": 3, "lo": 0.08179528654269594, "n": 13, "rate": 0.23076923076923078}, "flip_any_swap": {"hi": 0.8731929643292967, "k": 9, "lo": 0.42369342985078007, "n": 13, "rate": 0.6923076923076923}, "flip_to_alt_swap": {"hi": 0.333139511713605, "k": 1, "lo": 0.013710421090225994, "n": 13, "rate": 0.07692307692307693}, "n": 13, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": false, "tau_live_from": "parent discovery half", "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)", "flip_to_alt_max": 0.07692307692307693, "exploratory_directional": {"tau_live": 4.378906249999998, "parent": {"n_correct": 23, "delta_swap_mean": 2.05078125, "delta_rand_mean": -0.9110054347826086, "paired_diff": {"point": 2.9617866847826084, "lo": 1.8581479279891304, "hi": 4.182080078124999, "se": 0.6030165210128204, "p_not_below": 1.0, "n": 23}, "directional_live_on_correct": {"rate": 0.21739130434782608, "lo": 0.09663977965448592, "hi": 0.4190348318675122, "k": 5, "n": 23}, "n_wrong_seen": 8, "live_on_wrong_seen": {"rate": 0.125, "lo": 0.022417491199971912, "hi": 0.47088818505608376, "k": 1, "n": 8}, "cos_old_new_band_mean": 0.7261823395320347}, "child": {"n_correct": 13, "delta_swap_mean": 4.071814903846154, "delta_rand_mean": -1.0056434044471154, "paired_diff": null, "directional_live_on_correct": {"rate": 0.38461538461538464, "lo": 0.17709707685632237, "hi": 0.6447710866356315, "k": 5, "n": 13}, "n_wrong_seen": 13, "live_on_wrong_seen": {"rate": 0.3076923076923077, "lo": 0.12680703567070326, "hi": 0.5763065701492199, "k": 4, "n": 13}, "cos_old_new_band_mean": 0.8342499971389771}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: VOID (relevance readout has no power: 0 for δ̄ and 0 for every null draw)

## Prediction grid

| readout | prediction | observed | verdict |
|---|---|---|---|
| phenomenon per hop | H5, H5′ lose; H4 does not; H3 small | {"H1": [false, -0.041, 0.018], "H2": [false, -0.041, -0.007], "H3": [false, -0.055, -0.028], "H4": [false, -0.068, -0.021], "H5": [false, -0.096, -0.018], "H5p": [true, -0.123, -0.011]} | differs |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | {"jlens": "VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.\u2026) \u2014 J-lens numbers exploratory: H1 (L_int < \u00bd\u00b7L_beh: intermediates stay while the answer goes)", "logitlens_secondary": "H1 (L_int < \u00bd\u00b7L_beh: intermediates stay while the answer goes)", "L_int_k10_jlens": {"point": -0.5694444444444445, "lo": -1.1957608695652173, "hi": -0.18995085470085488, "excluded_draws": 0, "n": 272, "status": "reported"}, "L_int_k10_logitlens": {"point": 0.03636363636363637, "lo": -0.11597045269720781, "hi": 0.18344821005601622, "excluded_draws": 0, "n": 272, "status": "reported"}, "half_L_beh": 0.20454545454545456} | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes) |
| R_head | ≥ 0.5 | {"R_head": 0.5555555555555556, "R_head_rand": 0.1111111111111111, "carries": false} | differs |
| R_trace vs R_rand | trace present; R_trace < 0.25 (HB) | {"R_trace": -1.1111111111111112, "R_rand_mean": -0.125, "trace_carries": false, "verdict": "VOID (relevance readout has no power: 0 for \u03b4\u0304 and 0 for every null draw)"} | differs |
| ROT in band, parent head | median cosine ≥ 0.9 | {"median": 0.9382514953613281, "floor": {"floored": true, "identity_band_median": 0.9844701290130615, "identity_band_min": 0.9511494636535645, "rotation_beyond_identity": 0.0462186336517334, "readings": {"6.1_floor": {"floor": 0.015529870986938477, "rotation": 0.061748504638671875, "measurable": true, "frozen": true, "rule": "\u00a76.1: rotation (1 \u2212 median) exceeds max(2\u00b7SE, 1 \u2212 identity median)"}, "below_band_min": {"threshold": 0.9511494636535645, "measurable": true, "frozen": false, "rule": "review script: hop median below the identity band's minimum"}, "band_min_difference": {"floor": 0.04885053634643555, "rotation": 0.061748504638671875, "measurable": true, "frozen": false, "rule": "rotation exceeds 1 \u2212 identity band minimum"}}, "measurable": true}} | prediction '≥ 0.9' has no room (identity band 0.951–0.997 clears it); rotation 1 − 0.938 = 0.062: §6.1 floor 0.0155 → measurable (frozen definition); below band minimum 0.951 → True; band-minimum difference 0.049 → True |
| I3 hallucination, child vs parent | child higher | {"child": 0.6923076923076923, "parent": 0.875, "n_child": 13, "n_parent": 8, "void": false, "naming": "ablation flip rate (flip-to-alternative stays near 0: the instrument ablates, it does not swap)"} | differs — ablation flip rates, n single digits; decides nothing (§6.6) |
| H5′ replication | same signs | {"primary": "H5p", "other": "H5", "sign_Lint_minus_half_primary": -1.0, "sign_Lint_minus_half_other": -1.0, "same_dB1_sign": true, "same_carrying_part": true, "note": "L_int signs use the logit-lens secondary where the J-lens is VOID"} | consistent |

## Flags

- floor for B1-beh (0.117) ≥ τ_phen: the phenomenon rule has no room to fire
- floor for B2 (0.059) ≥ τ_phen: the phenomenon rule has no room to fire
- phenomenon rule is seed-fragile at 2000 draws for ['H5', 'H5p']: BH decision differs across bootstrap seeds; converged (20000) BH: []; exact McNemar BH: []
- H4: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5: carry gate had no room for ['head', 'trace'] on B1-beh (head: arm is a no-op on this pair (identical head): achievable R = 0; trace: 2·SE 4.52 > max margin 1.50)
- H5: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5p: carry gate had no room for ['head', 'trace'] on B1-beh (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)
- H5p: TRACE relevance is 0 at every (layer, position) for δ̄ AND for every null draw — the readout has no room to fire (VOID as a test of HB, reported as such)
- H5p: 'distributed' is a no-power label (carry gate had no room for ['head', 'trace']), reported as UNDECIDED
- H5p: the ROT prediction '≥ 0.9' has no room — the identity pair scores 0.984 (band min 0.951); the grid row prints the measurable reading instead
- H5p: the secondary-lens H1 reading holds against the POINT ½·L_beh by 0.021 (about one item) and is UNDECIDED against its interval — reported with both

## Review addendum (2026-09-05; exploratory, post-unblind)

- verdict labels: H0 `REFUTED (a hop loses)` — frozen rule (2000-draw seed-1337 bootstrap, BH q 0.10) fired at ['H5p']; floor for B1-beh 0.117 > τ_phen 0.05 (no room between τ_phen and the floor); seed-fragile hops ['H5', 'H5p']; converged 20000-draw BH rejects []; exact McNemar BH rejects []; which part carries: `UNDECIDED — carry gate had no room (head: 2·SE 0.96 > max margin 0.89; trace: 2·SE 3.68 > max margin 1.12)` (frozen label `distributed`)

### Start-token table (strict B1-beh accuracy)

| ckpt | none | im_end | endoftext |
|---|---|---|---|
| C0 | 0.507 (n 73, rank-C0) | 0.521 (n 73, rank-C0) | 0.438 (n 73, rank-C0) |
| C1 | 0.493 (n 73, rank-C1) | 0.466 (n 73, rank-C1) | 0.521 (n 73, rank-C1) |
| C2 | 0.507 (n 73, rank-C2) | 0.425 (n 73, rank-C2) | 0.493 (n 73, rank-C2) |
| C3 | 0.384 (n 73, rank-C3) | 0.370 (n 73, rank-C3) | 0.425 (n 73, rank-C3) |
| C4 | 0.370 (n 73, rank-C4) | 0.301 (n 73, rank-C4) | 0.397 (n 73, rank-C4) |
| C5 | 0.274 (n 73, rank-C5) | 0.205 (n 73, rank-C5) | 0.247 (n 73, rank-C5) |
| C6 | 0.301 (n 73, rank-C6) | 0.178 (n 73, rank-C6) | 0.247 (n 73, rank-C6) |

| hop | none | im_end | endoftext |
|---|---|---|---|
| H1 | -0.014 [-0.123, +0.096] lost 10 gained 9 | -0.055 [-0.164, +0.055] lost 10 gained 6 | +0.082 [-0.041, +0.205] lost 7 gained 13 |
| H2 | +0.014 [-0.041, +0.068] lost 2 gained 3 | -0.041 [-0.110, +0.027] lost 5 gained 2 | -0.027 [-0.068, +0.000] lost 2 gained 0 |
| H3 | -0.123 [-0.247, +0.000] lost 15 gained 6 | -0.055 [-0.164, +0.055] lost 10 gained 6 | -0.068 [-0.164, +0.027] lost 9 gained 4 |
| H4 | -0.014 [-0.110, +0.082] lost 7 gained 6 | -0.068 [-0.137, +0.000] lost 6 gained 1 | -0.027 [-0.110, +0.041] lost 5 gained 3 |
| H5 | -0.096 [-0.219, +0.027] lost 14 gained 7 | -0.096 [-0.178, -0.014] lost 9 gained 2 | -0.151 [-0.260, -0.041] lost 14 gained 3 |
| H5p | -0.068 [-0.178, +0.041] lost 11 gained 6 | -0.123 [-0.233, -0.027] lost 12 gained 3 | -0.151 [-0.274, -0.027] lost 16 gained 5 |
| C0→C4 | -0.137 [-0.260, -0.014] lost 17 gained 7 | -0.219 [-0.342, -0.096] lost 20 gained 4 | -0.041 [-0.164, +0.082] lost 12 gained 9 |
| C5→C6 | +0.027 [-0.082, +0.137] lost 7 gained 9 | -0.027 [-0.123, +0.068] lost 7 gained 5 | +0.000 [-0.137, +0.137] lost 12 gained 12 |

### E1 — what is lost (both halves)

- H1 / none: strict Δ -0.081 [-0.162, 0.000] (n=136); candidate-rank Δ -0.103 [-0.176, -0.029] (n=136) (floor 0.076); entropy Δ 0.300 [0.196, 0.400] (n=255) nats (1.75 → 2.05) → **UNDECIDED (strict Δ -0.081 [-0.162, +0.000] misses the size or the CI clause by less than one item 0.0074); entropy Δ +0.30 nats; candidate-rank drop = 1.27 of the strict drop (point)**
- H1 / im_end: strict Δ -0.051 [-0.118, 0.022] (n=136); candidate-rank Δ -0.059 [-0.125, 0.007] (n=136) (floor 0.077); entropy Δ 0.652 [0.532, 0.779] (n=255) nats (1.63 → 2.28) → **no strict loss ≥ 0.07 under this convention**
- H1 / endoftext: strict Δ 0.029 [-0.044, 0.103] (n=136); candidate-rank Δ -0.022 [-0.088, 0.044] (n=136) (floor 0.079); entropy Δ 0.299 [0.181, 0.413] (n=255) nats (1.84 → 2.13) → **no strict loss ≥ 0.07 under this convention**
- H2 / none: strict Δ 0.022 [-0.022, 0.066] (n=136); candidate-rank Δ 0.022 [-0.037, 0.081] (n=136) (floor 0.082); entropy Δ -0.181 [-0.230, -0.132] (n=255) nats (2.05 → 1.87) → **no strict loss ≥ 0.07 under this convention**
- H2 / im_end: strict Δ -0.044 [-0.096, 0.000] (n=136); candidate-rank Δ -0.029 [-0.081, 0.022] (n=136) (floor 0.082); entropy Δ -0.077 [-0.135, -0.022] (n=255) nats (2.28 → 2.20) → **no strict loss ≥ 0.07 under this convention**
- H2 / endoftext: strict Δ -0.029 [-0.066, 0.000] (n=136); candidate-rank Δ 0.000 [-0.037, 0.037] (n=136) (floor 0.081); entropy Δ -0.203 [-0.252, -0.156] (n=255) nats (2.13 → 1.93) → **no strict loss ≥ 0.07 under this convention**
- H3 / none: strict Δ -0.074 [-0.147, -0.007] (n=136); candidate-rank Δ -0.029 [-0.096, 0.037] (n=136) (floor 0.081); entropy Δ 0.673 [0.517, 0.841] (n=255) nats (1.87 → 2.54) → **UNDECIDED (strict Δ -0.074 clears −0.07 by 0.004, under one item 0.0074); entropy Δ +0.67 nats**
- H3 / im_end: strict Δ -0.037 [-0.110, 0.037] (n=136); candidate-rank Δ -0.022 [-0.088, 0.044] (n=136) (floor 0.082); entropy Δ 0.550 [0.401, 0.708] (n=255) nats (2.20 → 2.75) → **no strict loss ≥ 0.07 under this convention**
- H3 / endoftext: strict Δ -0.044 [-0.110, 0.022] (n=136); candidate-rank Δ -0.029 [-0.096, 0.037] (n=136) (floor 0.081); entropy Δ 0.751 [0.567, 0.944] (n=255) nats (1.93 → 2.68) → **no strict loss ≥ 0.07 under this convention**
- H4 / none: strict Δ -0.037 [-0.103, 0.029] (n=136); candidate-rank Δ -0.051 [-0.110, 0.000] (n=136) (floor 0.082); entropy Δ -0.136 [-0.234, -0.042] (n=255) nats (2.54 → 2.41) → **no strict loss ≥ 0.07 under this convention**
- H4 / im_end: strict Δ -0.074 [-0.132, -0.022] (n=136); candidate-rank Δ -0.044 [-0.096, 0.007] (n=136) (floor 0.084); entropy Δ 0.162 [0.065, 0.258] (n=255) nats (2.75 → 2.91) → **UNDECIDED (strict Δ -0.074 clears −0.07 by 0.004, under one item 0.0074); entropy Δ +0.16 nats**
- H4 / endoftext: strict Δ -0.037 [-0.088, 0.015] (n=136); candidate-rank Δ -0.015 [-0.059, 0.029] (n=136) (floor 0.082); entropy Δ -0.220 [-0.310, -0.131] (n=255) nats (2.68 → 2.46) → **no strict loss ≥ 0.07 under this convention**
- H5 / none: strict Δ -0.096 [-0.176, -0.015] (n=136); candidate-rank Δ -0.074 [-0.154, 0.007] (n=136) (floor 0.084); entropy Δ 0.707 [0.532, 0.886] (n=255) nats (2.41 → 3.12) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.71 nats; candidate-rank drop = 0.77 of the strict drop (point)**
- H5 / im_end: strict Δ -0.118 [-0.184, -0.051] (n=136); candidate-rank Δ -0.066 [-0.140, 0.007] (n=136) (floor 0.084); entropy Δ 0.717 [0.550, 0.891] (n=255) nats (2.91 → 3.63) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +0.72 nats; candidate-rank drop = 0.56 of the strict drop (point)**
- H5 / endoftext: strict Δ -0.169 [-0.250, -0.096] (n=136); candidate-rank Δ -0.096 [-0.169, -0.022] (n=136) (floor 0.084); entropy Δ 0.937 [0.763, 1.117] (n=255) nats (2.46 → 3.40) → **answer lost (candidate-rank Δ ≈ strict Δ, beyond its floor)**
- H5p / none: strict Δ -0.074 [-0.154, 0.007] (n=136); candidate-rank Δ -0.051 [-0.118, 0.015] (n=136) (floor 0.084); entropy Δ 2.298 [2.125, 2.477] (n=255) nats (2.41 → 4.71) → **UNDECIDED (strict Δ -0.074 [-0.154, +0.007] misses the size or the CI clause by less than one item 0.0074); entropy Δ +2.30 nats; candidate-rank drop = 0.70 of the strict drop (point)**
- H5p / im_end: strict Δ -0.140 [-0.221, -0.059] (n=136); candidate-rank Δ -0.088 [-0.162, -0.015] (n=136) (floor 0.084); entropy Δ 2.733 [2.550, 2.914] (n=255) nats (2.91 → 5.65) → **UNDECIDED (candidate-rank Δ -0.088 is within one item of its floor 0.084); entropy Δ +2.73 nats; candidate-rank drop = 0.63 of the strict drop (point)**
- H5p / endoftext: strict Δ -0.147 [-0.228, -0.066] (n=136); candidate-rank Δ -0.074 [-0.147, 0.000] (n=136) (floor 0.084); entropy Δ 2.429 [2.251, 2.608] (n=255) nats (2.46 → 4.89) → **UNDECIDED by the rank clauses (both hold at n 136: candidate-rank Δ inside its floor AND not separable from strict Δ); entropy rises by +2.43 nats; candidate-rank drop = 0.50 of the strict drop (point)**

### E2 — ROT identity floor: band median 0.984 (min 0.951); hops: H1 0.675 measurable=True; H4 0.961 measurable=True; H5 0.923 measurable=True; H5p 0.938 measurable=True

### E3 — energy-matched I2

- H5: MEASURED, residual-direction reading refuted at this hop: every energy-matched structured control costs more than δ̄ ⊥ μ_C (0.036; its own cost +0.044 [-0.029, +0.118]), intervals excluding 0 (orthB[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), band-matched, energy 0.036, per-layer deviation up to 0.061, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.132 [-0.191, -0.074], -0.125 [-0.191, -0.059], -0.103 [-0.176, -0.037]; orthL[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.140 [-0.206, -0.081], -0.125 [-0.199, -0.059], -0.118 [-0.191, -0.044]; pc1B[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), band-matched, energy 0.036, per-layer deviation up to 0.062, as-run |cos| with δ̄ ⊥ μ_C 0.22, 3 distinct draws, paired Δ -0.103 [-0.176, -0.037], -0.118 [-0.191, -0.051], -0.103 [-0.169, -0.037]; pc1L[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.26, 3 distinct draws, paired Δ -0.132 [-0.199, -0.074], -0.103 [-0.169, -0.037], -0.118 [-0.184, -0.059]; muL[E3d]: base mu (μ̂_C itself; r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.00, 3 distinct draws, paired Δ -0.162 [-0.228, -0.103], -0.125 [-0.199, -0.059], -0.154 [-0.221, -0.088]; orthL[E3d]: base orth (⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched, energy 0.036, as-run |cos| with δ̄ ⊥ μ_C 0.01, 3 distinct draws, paired Δ -0.132 [-0.206, -0.066], -0.132 [-0.199, -0.074], -0.147 [-0.221, -0.081]); matched_ok True
    - I2_asrun: acc 0.037, loss vs clean 0.176 [0.103, 0.250] (n=136), removed energy 0.219 (pos 1..4 0.097), cos(μ_C) +0.10
    - I2_em0: acc 0.015, loss vs clean 0.199 [0.125, 0.272] (n=136), removed energy 0.219 (pos 1..4 0.107), cos(μ_C) +0.43
    - I2_em1: acc 0.007, loss vs clean 0.206 [0.132, 0.279] (n=136), removed energy 0.219 (pos 1..4 0.105), cos(μ_C) +0.43
    - I2_em2: acc 0.037, loss vs clean 0.176 [0.103, 0.257] (n=136), removed energy 0.219 (pos 1..4 0.108), cos(μ_C) +0.44
    - I2_em3: acc 0.022, loss vs clean 0.191 [0.118, 0.265] (n=136), removed energy 0.219 (pos 1..4 0.107), cos(μ_C) +0.43
    - I2_muC_1to4: acc 0.000, loss vs clean 0.213 [0.147, 0.287] (n=136), removed energy 0.457 (pos 1..4 0.575), cos(μ_C) +0.90
    - I2_muC_all: acc 0.059, loss vs clean 0.154 [0.074, 0.235] (n=136), removed energy 0.785 (pos 1..4 0.637), cos(μ_C) +1.00
    - I2_muP_all: acc 0.029, loss vs clean 0.184 [0.118, 0.257] (n=136), removed energy 0.794 (pos 1..4 0.658), cos(μ_C) +0.99
    - I2_pc1: acc 0.037, loss vs clean 0.176 [0.103, 0.250] (n=136), removed energy 0.734 (pos 1..4 0.687), cos(μ_C) -0.63
    - I2_perp_muC: acc 0.169, loss vs clean 0.044 [-0.029, 0.118] (n=136), removed energy 0.036 (pos 1..4 0.047), cos(μ_C) -0.00
    - I2rand0: acc 0.206, loss vs clean 0.007 [-0.044, 0.059] (n=136), removed energy 0.003 (pos 1..4 0.006), cos(μ_C) -0.09
    - I2rand1: acc 0.191, loss vs clean 0.022 [-0.015, 0.059] (n=136), removed energy 0.001 (pos 1..4 0.001), cos(μ_C) -0.01
    - TRACE full vocab: best {"delta": {"full": {"cell": "13,1", "relevance": 0.4}, "prefix": {"cell": null, "relevance": 0.0}}, "meanC": {"full": {"cell": "19,0", "relevance": 0.92}, "prefix": {"cell": "12,1", "relevance": 0.04}}, "meanP": {"full": {"cell": "19,0", "relevance": 0.92}, "prefix": {"cell": "12,1", "relevance": 0.; μ_C − μ_P prefix relevance max 0.0
- H5p: UNDECIDED — not resolvable at this n (clean accuracy 0.19 on 136 items leaves about 3 distinguishable levels of ablation cost); no draw has δ̄ ⊥ μ_C significantly worse; 6 of 6 matched draws cost at least as much as δ̄ ⊥ μ_C in point estimate, 1 significantly more, 0 significantly less: δ̄ ⊥ μ_C (0.067; own cost +0.125 [+0.059, +0.191]) against matched controls pc1B[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), band-matched, energy 0.067, per-layer deviation up to 0.066, as-run |cos| with δ̄ ⊥ μ_C 0.51, 3 distinct draws, paired Δ -0.015 [-0.051, +0.022], -0.007 [-0.044, +0.029], +0.000 [-0.037, +0.044]; muL[E3d]: base mu (μ̂_C itself; r̂ ⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C), layer-matched, energy 0.067, as-run |cos| with δ̄ ⊥ μ_C 0.00, 3 distinct draws, paired Δ -0.051 [-0.096, -0.007], -0.007 [-0.044, +0.029], -0.037 [-0.081, +0.007]; unmatched families: orthB[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), band-matched — UNMATCHED, energy 0.039, per-layer deviation up to 0.069, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; orthL[E3c]: base orth (⊥ μ̂_C AND ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; pc1L[E3c]: base pc1 (⊥ μ̂_C (mean-removed PC1)), layer-matched — UNMATCHED, energy 0.056, as-run |cos| with δ̄ ⊥ μ_C 0.49, 1 distinct draw, paired Δ -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029], -0.007 [-0.044, +0.029]; orthL[E3d]: base orth (⊥ μ̂_C and ⊥ δ̄ ⊥ μ_C (top eigenvector after projecting both out)), layer-matched — UNMATCHED, energy 0.039, as-run |cos| with δ̄ ⊥ μ_C 0.00, 1 distinct draw, paired Δ +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088], +0.037 [-0.015, +0.088]; matched_ok False
    - I2_asrun: acc 0.044, loss vs clean 0.147 [0.081, 0.213] (n=136), removed energy 0.942 (pos 1..4 0.699), cos(μ_C) +0.96
    - I2_em0: acc 0.000, loss vs clean 0.191 [0.125, 0.257] (n=136), removed energy 0.882 (pos 1..4 0.713), cos(μ_C) +1.00
    - I2_em1: acc 0.000, loss vs clean 0.191 [0.125, 0.257] (n=136), removed energy 0.882 (pos 1..4 0.713), cos(μ_C) +1.00
    - I2_em2: acc 0.000, loss vs clean 0.191 [0.125, 0.257] (n=136), removed energy 0.882 (pos 1..4 0.713), cos(μ_C) +1.00
    - I2_em3: acc 0.000, loss vs clean 0.191 [0.125, 0.257] (n=136), removed energy 0.882 (pos 1..4 0.713), cos(μ_C) +1.00
    - I2_muC_1to4: acc 0.007, loss vs clean 0.184 [0.118, 0.250] (n=136), removed energy 0.569 (pos 1..4 0.678), cos(μ_C) +0.88
    - I2_muC_all: acc 0.000, loss vs clean 0.191 [0.125, 0.257] (n=136), removed energy 0.882 (pos 1..4 0.713), cos(μ_C) +1.00
    - I2_muP_all: acc 0.007, loss vs clean 0.184 [0.118, 0.257] (n=136), removed energy 0.794 (pos 1..4 0.698), cos(μ_C) +0.99
    - I2_pc1: acc 0.059, loss vs clean 0.132 [0.066, 0.199] (n=136), removed energy 0.747 (pos 1..4 0.790), cos(μ_C) -0.69
    - I2_perp_muC: acc 0.066, loss vs clean 0.125 [0.059, 0.191] (n=136), removed energy 0.067 (pos 1..4 0.087), cos(μ_C) -0.00
    - I2rand0: acc 0.184, loss vs clean 0.007 [-0.051, 0.059] (n=136), removed energy 0.003 (pos 1..4 0.005), cos(μ_C) -0.08
    - I2rand1: acc 0.199, loss vs clean -0.007 [-0.044, 0.029] (n=136), removed energy 0.001 (pos 1..4 0.001), cos(μ_C) -0.01
    - TRACE full vocab: best {"delta": {"full": {"cell": "31,4", "relevance": 0.4}, "prefix": {"cell": null, "relevance": 0.0}}, "meanC": {"full": {"cell": "16,3", "relevance": 1.0}, "prefix": {"cell": "23,2", "relevance": 0.16}}, "meanP": {"full": {"cell": "18,2", "relevance": 1.0}, "prefix": {"cell": "27,0", "relevance": 0.16; μ_C − μ_P prefix relevance max 0.12
