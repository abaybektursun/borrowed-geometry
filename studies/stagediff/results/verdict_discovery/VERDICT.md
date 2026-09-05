# STAGEDIFF verdict — discovery (discovery half), 2026-09-05T05:04:29.965111+00:00

Primary losing hop: **H5p**. H1 vs H2: **VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)**. H0: REFUTED (a hop loses).

## Battery by checkpoint

| ckpt | B1-beh | B2 | B3 ppl | pass@10 logit lens | pass@10 J-lens |
|---|---|---|---|---|---|
| C0 | 0.556 [0.444, 0.683] (n=63) | 0.561 [0.502, 0.618] (n=285) | 9.435 [8.659, 10.328] (n=?) | 0.299 [0.252, 0.348] (n=266) | fit-C0a: 0.254 [0.211, 0.300] (n=266); fit-C0b: 0.271 [0.227, 0.320] (n=266) |
| C1 | 0.508 [0.397, 0.635] (n=63) | 0.558 [0.498, 0.611] (n=285) | 9.318 [8.589, 10.146] (n=?) | 0.304 [0.257, 0.352] (n=266) | fit-C1: 0.306 [0.258, 0.356] (n=266) |
| C2 | 0.476 [0.365, 0.603] (n=63) | 0.547 [0.491, 0.604] (n=285) | 9.886 [9.097, 10.776] (n=?) | 0.288 [0.241, 0.336] (n=266) | fit-C2: 0.262 [0.219, 0.308] (n=266) |
| C3 | 0.444 [0.333, 0.571] (n=63) | 0.523 [0.463, 0.579] (n=285) | 13.518 [12.277, 14.922] (n=?) | 0.176 [0.137, 0.216] (n=266) | fit-C3: 0.089 [0.060, 0.123] (n=266) |
| C4 | 0.365 [0.254, 0.492] (n=63) | 0.516 [0.456, 0.572] (n=285) | 15.337 [13.915, 17.006] (n=?) | 0.169 [0.131, 0.209] (n=266) | fit-C4: 0.071 [0.046, 0.102] (n=266) |
| C5 | 0.222 [0.127, 0.333] (n=63) | 0.519 [0.460, 0.575] (n=285) | 20.376 [18.448, 22.567] (n=?) | 0.190 [0.148, 0.233] (n=266) | fit-C5: 0.053 [0.032, 0.078] (n=266) |
| C6 | 0.206 [0.111, 0.317] (n=63) | 0.477 [0.418, 0.533] (n=285) | 22.744 [20.879, 24.940] (n=?) | 0.171 [0.133, 0.210] (n=266) | fit-C6: 0.107 [0.075, 0.141] (n=266) |

## Hops

| hop | ΔB1-beh | ΔB2 | loses | L_beh | L_int k=10 | H1/H2 |
|---|---|---|---|---|---|---|
| H1 C0→C1 | -0.048 [-0.159, 0.048] (n=63) | -0.004 [-0.046, 0.035] (n=285) | False (B1 False, B2 False) | 0.086 [-0.107, 0.257] (n=63) | J: -0.203 [-0.364, -0.061] (n=266); LL: -0.015 [-0.124, 0.085] (n=266) | H1 (L_int < ½·L_beh: intermediates stay while the answer goes) (LL secondary: UNDECIDED) |
| H2 C1→C2 | -0.032 [-0.111, 0.048] (n=63) | -0.011 [-0.039, 0.014] (n=285) | False (B1 False, B2 False) | 0.062 [-0.094, 0.216] (n=63) | J: 0.142 [0.043, 0.231] (n=266); LL: 0.051 [-0.030, 0.126] (n=266) | H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: UNDECIDED) |
| H3 C2→C3 | -0.032 [-0.143, 0.063] (n=63) | -0.025 [-0.070, 0.018] (n=285) | False (B1 False, B2 False) | 0.067 [-0.161, 0.267] (n=63) | J: 0.659 [0.557, 0.761] (n=266); LL: 0.390 [0.277, 0.502] (n=266) | VOID (J-lens band readout VOID on fit-C3: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer)) |
| H4 C3→C4 | -0.079 [-0.175, 0.016] (n=63) | -0.007 [-0.035, 0.018] (n=285) | False (B1 False, B2 False) | 0.179 [-0.037, 0.375] (n=63) | J: 0.200 [-0.065, 0.415] (n=266); LL: 0.039 [-0.073, 0.140] (n=266) | VOID (J-lens band readout VOID on fit-C3,fit-C4: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: UNDECIDED (LL secondary: UNDECIDED) |
| H5 C4→C5 | -0.143 [-0.254, -0.032] (n=63) | 0.004 [-0.042, 0.049] (n=285) | True (B1 True, B2 False) | 0.391 [0.120, 0.609] (n=63) | J: 0.263 [0.026, 0.479] (n=266); LL: -0.126 [-0.322, 0.021] (n=266) | VOID (J-lens band readout VOID on fit-C4,fit-C5: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: UNDECIDED (LL secondary: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)) |
| H5p C4→C6 | -0.159 [-0.286, -0.032] (n=63) | -0.039 [-0.084, 0.007] (n=285) | True (B1 True, B2 False) | 0.435 [0.100, 0.677] (n=63) | J: -0.500 [-1.076, -0.136] (n=266); LL: -0.013 [-0.222, 0.163] (n=266) | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes) (LL secondary: H1 (L_int < ½·L_beh: intermediates stay while the answer goes)) |

## Floors

```
{
 "pass@10": {
  "abs_delta_C0_halves": 0.01691729323308272,
  "two_se": 0.04541006435363916,
  "tau_floor": 0.04541006435363916,
  "n": 266
 },
 "B1-beh": {
  "two_se": 0.12140745440776667,
  "tau_floor": 0.12140745440776667,
  "n": 63
 },
 "B2": {
  "two_se": 0.05805456435377069,
  "tau_floor": 0.05805456435377069,
  "n": 285
 }
}
```

## Pair H1 (`results/stagediff/w3/pair-H1/2`)

- B1-beh: parent 0.556, child 0.508, n=63; I1 R N/A; Δ=0.000 [0.000, 0.000]; I1rand R N/A; Δ=0.000 [0.000, 0.000]; I2 R N/A; Δ=-0.429 [-0.556, -0.302]; R_rand mean None; head carries None; trace carries None
- B2: parent 0.561, child 0.558, n=285; I1 R N/A; Δ=-0.004 [-0.011, 0.000]; I1rand R N/A; Δ=0.004 [0.000, 0.011]; I2 R N/A; Δ=-0.116 [-0.172, -0.060]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.040 vs null 0.010 → present False; top tokens ['：\n', '？\n', 'please', 'emoji', '请问', '：', '你知道', 'PLEASE', 'WITHOUT', 'prediction']
- ROT band median: own heads 0.672, parent head 0.675
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 0.9999999999999999, "k": 33, "lo": 0.8957300009841286, "n": 33, "rate": 1.0}, "flip_any_swap": {"hi": 0.9999999999999999, "k": 33, "lo": 0.8957300009841286, "n": 33, "rate": 1.0}, "flip_to_alt_swap": {"hi": 0.10426999901587139, "k": 0, "lo": 0.0, "n": 33, "rate": 0.0}, "n": 33, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 15.25390625, "hallucination_rate": 0.875, "live": {"hi": 0.47088818505608376, "k": 1, "lo": 0.022417491199971912, "n": 8, "rate": 0.125}, "n": 8, "tau_live": 29.571484374999994}}, "child": {"hallucination": {"delta_swap_median": 15.84375, "hallucination_rate": 1.0, "live": {"hi": 0.22809537513180025, "k": 0, "lo": 0.0, "n": 13, "rate": 0.0}, "n": 13, "tau_live": 29.571484374999994}, "positive_control": {"flip_any_rand": {"hi": 1.0, "k": 30, "lo": 0.886486605238548, "n": 30, "rate": 1.0}, "flip_any_swap": {"hi": 1.0, "k": 30, "lo": 0.886486605238548, "n": 30, "rate": 1.0}, "flip_to_alt_swap": {"hi": 0.11351339476145204, "k": 0, "lo": 0.0, "n": 30, "rate": 0.0}, "n": 30, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": true, "tau_live_from": "parent discovery half", "exploratory_directional": {"tau_live": 29.571484374999994, "parent": {"n_correct": 33, "delta_swap_mean": 12.90765565814394, "delta_rand_mean": 12.24761777935606, "paired_diff": {"point": 0.6600378787878789, "lo": -0.6653930664062494, "hi": 2.221100038470643, "se": 0.7091805788405972, "p_not_below": 0.84, "n": 33}, "directional_live_on_correct": {"rate": 0.12121212121212122, "lo": 0.048161612759131084, "hi": 0.2732550531619836, "k": 4, "n": 33}, "n_wrong_seen": 8, "live_on_wrong_seen": {"rate": 0.125, "lo": 0.022417491199971912, "hi": 0.47088818505608376, "k": 1, "n": 8}, "cos_old_new_band_mean": NaN}, "child": {"n_correct": 30, "delta_swap_mean": 9.543306477864583, "delta_rand_mean": 10.528361002604166, "paired_diff": {"point": -0.9850545247395832, "lo": -2.916673075358073, "hi": 0.8436923217773429, "se": 0.9707725598531595, "p_not_below": 0.1585, "n": 30}, "directional_live_on_correct": {"rate": 0.0, "lo": 0.0, "hi": 0.11351339476145204, "k": 0, "n": 30}, "n_wrong_seen": 13, "live_on_wrong_seen": {"rate": 0.0, "lo": 0.0, "hi": 0.22809537513180025, "k": 0, "n": 13}, "cos_old_new_band_mean": NaN}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: no readable trace

## Pair H4 (`results/stagediff/w3/pair-H4/1`)

- B1-beh: parent 0.444, child 0.365, n=63; I1 R N/A; Δ=0.016 [-0.079, 0.111]; I1rand R N/A; Δ=0.000 [-0.048, 0.048]; I2 R N/A; Δ=-0.302 [-0.429, -0.175]; R_rand mean None; head carries None; trace carries None
- B2: parent 0.523, child 0.516, n=285; I1 R N/A; Δ=-0.039 [-0.084, 0.007]; I1rand R N/A; Δ=-0.004 [-0.018, 0.007]; I2 R N/A; Δ=-0.165 [-0.225, -0.102]; R_rand mean None; head carries None; trace carries None
- TRACE: best J-lens relevance 0.000 vs null 0.000 → present False; top tokens ['[…', ' […', ',...\n', '…\n', '...\n', ' \xa0 \xa0', ' […]\n\n', '[…]', '…\n\n\n', ' […]']
- ROT band median: own heads 0.975, parent head 0.961
- I3: {"parent": {"positive_control": {"flip_any_rand": {"hi": 1.0, "k": 27, "lo": 0.8754449685379289, "n": 27, "rate": 1.0}, "flip_any_swap": {"hi": 1.0, "k": 27, "lo": 0.8754449685379289, "n": 27, "rate": 1.0}, "flip_to_alt_swap": {"hi": 0.12455503146207125, "k": 0, "lo": 0.0, "n": 27, "rate": 0.0}, "n": 27, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}, "hallucination": {"delta_swap_median": 0.0, "hallucination_rate": 1.0, "live": {"hi": 0.5614970356393196, "k": 0, "lo": 0.0, "n": 3, "rate": 0.0}, "n": 3, "tau_live": 24.542968749999996}}, "child": {"hallucination": {"delta_swap_median": 1.1357421875, "hallucination_rate": 1.0, "live": {"hi": 0.6576197760453506, "k": 0, "lo": 0.0, "n": 2, "rate": 0.0}, "n": 2, "tau_live": 24.542968749999996}, "positive_control": {"flip_any_rand": {"hi": 1.0, "k": 22, "lo": 0.8513451233948545, "n": 22, "rate": 1.0}, "flip_any_swap": {"hi": 1.0, "k": 22, "lo": 0.8513451233948545, "n": 22, "rate": 1.0}, "flip_to_alt_swap": {"hi": 0.21798046029102053, "k": 1, "lo": 0.008069427531839063, "n": 22, "rate": 0.045454545454545456}, "n": 22, "pass": false, "rule": "n \u2265 20 (else VOID); flip_any(swap) \u2265 0.20 (floor); flip_any(swap) > flip_any(random) + 0.05 (informative)"}}, "void": true, "tau_live_from": "parent discovery half", "exploratory_directional": {"tau_live": 24.542968749999996, "parent": {"n_correct": 27, "delta_swap_mean": 8.637405960648149, "delta_rand_mean": 10.587040653935185, "paired_diff": {"point": -1.9496346932870363, "lo": -4.543869357638888, "hi": 0.11348876953125062, "se": 1.1762341158875738, "p_not_below": 0.032, "n": 27}, "directional_live_on_correct": {"rate": 0.07407407407407407, "lo": 0.020554653875390336, "hi": 0.23369592848118886, "k": 2, "n": 27}, "n_wrong_seen": 3, "live_on_wrong_seen": {"rate": 0.0, "lo": 0.0, "hi": 0.5614970356393196, "k": 0, "n": 3}, "cos_old_new_band_mean": NaN}, "child": {"n_correct": 22, "delta_swap_mean": 11.448419744318182, "delta_rand_mean": 9.4990234375, "paired_diff": {"point": 1.9493963068181817, "lo": -2.607681551846591, "hi": 6.465500710227272, "se": 2.369224809655026, "p_not_below": 0.789, "n": 22}, "directional_live_on_correct": {"rate": 0.13636363636363635, "lo": 0.047490036769455096, "hi": 0.3333498734888326, "k": 3, "n": 22}, "n_wrong_seen": 2, "live_on_wrong_seen": {"rate": 0.0, "lo": 0.0, "hi": 0.6576197760453506, "k": 0, "n": 2}, "cos_old_new_band_mean": NaN}, "note": "\u0394-based reading; the frozen flip-rate control decides the headline"}}
- bias-term verdict: no readable trace

## Prediction grid

| readout | prediction | observed | verdict |
|---|---|---|---|
| phenomenon per hop | H5, H5′ lose; H4 does not; H3 small | {"H1": [false, -0.048, -0.004], "H2": [false, -0.032, -0.011], "H3": [false, -0.032, -0.025], "H4": [false, -0.079, -0.007], "H5": [true, -0.143, 0.004], "H5p": [true, -0.159, -0.039]} | as predicted |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | {"jlens": "VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.\u2026) \u2014 J-lens numbers exploratory: H1 (L_int < \u00bd\u00b7L_beh: intermediates stay while the answer goes)", "logitlens_secondary": "H1 (L_int < \u00bd\u00b7L_beh: intermediates stay while the answer goes)", "L_int_k10_jlens": {"point": -0.5, "lo": -1.0760914492379228, "hi": -0.1363526037069727, "excluded_draws": 0, "n": 266, "status": "reported"}, "L_int_k10_logitlens": {"point": -0.012987012987013028, "lo": -0.22201013179571666, "hi": 0.16267262406855304, "excluded_draws": 0, "n": 266, "status": "reported"}, "half_L_beh": 0.21739130434782608} | VOID (J-lens band readout VOID on fit-C4,fit-C6: shuffle control: {'shuffle_pass@10_discovery': 0.0, 'real_pass@10_discovery': 0.…) — J-lens numbers exploratory: H1 (L_int < ½·L_beh: intermediates stay while the answer goes) |

## Flags

- floor for B1-beh (0.121) ≥ τ_phen: the phenomenon rule has no room to fire
- floor for B2 (0.058) ≥ τ_phen: the phenomenon rule has no room to fire
