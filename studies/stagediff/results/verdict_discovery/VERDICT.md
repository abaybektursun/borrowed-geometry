# STAGEDIFF verdict — discovery (discovery half), 2026-09-05T04:12:31.342910+00:00

Primary losing hop: **H5p**. H1 vs H2: **None**. H0: REFUTED (a hop loses).

## Battery by checkpoint

| ckpt | B1-beh | B2 | B3 ppl | pass@10 logit lens | pass@10 J-lens |
|---|---|---|---|---|---|
| C0 | 0.556 [0.444, 0.683] (n=63) | 0.561 [0.502, 0.618] (n=285) | 9.435 [8.659, 10.328] (n=?) | 0.299 [0.252, 0.348] (n=266) | fit-C0a: 0.254 [0.211, 0.300] (n=266); fit-C0b: 0.271 [0.227, 0.320] (n=266) |
| C1 | 0.508 [0.397, 0.635] (n=63) | 0.558 [0.498, 0.611] (n=285) | 9.318 [8.589, 10.146] (n=?) | 0.304 [0.257, 0.352] (n=266) | fit-C1: 0.306 [0.258, 0.356] (n=266) |
| C2 | 0.476 [0.365, 0.603] (n=63) | 0.547 [0.491, 0.604] (n=285) | 9.886 [9.097, 10.776] (n=?) | 0.288 [0.241, 0.336] (n=266) | fit-C2: 0.262 [0.219, 0.308] (n=266) |
| C3 | 0.444 [0.333, 0.571] (n=63) | 0.523 [0.463, 0.579] (n=285) | 13.518 [12.277, 14.922] (n=?) | 0.176 [0.137, 0.216] (n=266) | fit-C3: 0.089 [0.060, 0.123] (n=266) |
| C4 | 0.365 [0.254, 0.492] (n=63) | 0.516 [0.456, 0.572] (n=285) | 15.337 [13.915, 17.006] (n=?) | 0.169 [0.131, 0.209] (n=266) | fit-C4: 0.071 [0.046, 0.102] (n=266) |
| C5 | 0.222 [0.127, 0.333] (n=63) | 0.519 [0.460, 0.575] (n=285) | 20.376 [18.448, 22.567] (n=?) | 0.190 [0.148, 0.233] (n=266) |  |
| C6 | 0.206 [0.111, 0.317] (n=63) | 0.477 [0.418, 0.533] (n=285) | 22.744 [20.879, 24.940] (n=?) | 0.171 [0.133, 0.210] (n=266) |  |

## Hops

| hop | ΔB1-beh | ΔB2 | loses | L_beh | L_int k=10 | H1/H2 |
|---|---|---|---|---|---|---|
| H1 C0→C1 | -0.048 [-0.159, 0.048] (n=63) | -0.004 [-0.046, 0.035] (n=285) | False (B1 False, B2 False) | 0.086 [-0.107, 0.257] (n=63) | J: -0.203 [-0.364, -0.061] (n=266); LL: -0.015 [-0.124, 0.085] (n=266) | H1 (L_int < ½·L_beh: intermediates stay while the answer goes) (LL secondary: UNDECIDED) |
| H2 C1→C2 | -0.032 [-0.111, 0.048] (n=63) | -0.011 [-0.039, 0.014] (n=285) | False (B1 False, B2 False) | 0.062 [-0.094, 0.216] (n=63) | J: 0.142 [0.043, 0.231] (n=266); LL: 0.051 [-0.030, 0.126] (n=266) | H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: UNDECIDED) |
| H3 C2→C3 | -0.032 [-0.143, 0.063] (n=63) | -0.025 [-0.070, 0.018] (n=285) | False (B1 False, B2 False) | 0.067 [-0.161, 0.267] (n=63) | J: 0.659 [0.557, 0.761] (n=266); LL: 0.390 [0.277, 0.502] (n=266) | VOID (J-lens band readout VOID on fit-C3: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer) (LL secondary: H2 (L_int ≥ ½·L_beh: intermediates leave the band with the answer)) |
| H4 C3→C4 | -0.079 [-0.175, 0.016] (n=63) | -0.007 [-0.035, 0.018] (n=285) | False (B1 False, B2 False) | 0.179 [-0.037, 0.375] (n=63) | J: 0.200 [-0.065, 0.415] (n=266); LL: 0.039 [-0.073, 0.140] (n=266) | VOID (J-lens band readout VOID on fit-C3,fit-C4: shuffle control: {'shuffle_pass@10_discovery': 0.002819548872180451, 'real_pass@…) — J-lens numbers exploratory: UNDECIDED (LL secondary: UNDECIDED) |
| H5 C4→C5 | -0.143 [-0.254, -0.032] (n=63) | 0.004 [-0.042, 0.049] (n=285) | True (B1 True, B2 False) | — | J: —; LL: — | — (LL secondary: —) |
| H5p C4→C6 | -0.159 [-0.286, -0.032] (n=63) | -0.039 [-0.084, 0.007] (n=285) | True (B1 True, B2 False) | — | J: —; LL: — | — (LL secondary: —) |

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

## Prediction grid

| readout | prediction | observed | verdict |
|---|---|---|---|
| phenomenon per hop | H5, H5′ lose; H4 does not; H3 small | {"H1": [false, -0.048, -0.004], "H2": [false, -0.032, -0.011], "H3": [false, -0.032, -0.025], "H4": [false, -0.079, -0.007], "H5": [true, -0.143, 0.004], "H5p": [true, -0.159, -0.039]} | as predicted |
| L_int vs ½·L_beh at the primary hop | H1: L_int < ½·L_beh | null | UNRUN |

## Flags

- floor for B1-beh (0.121) ≥ τ_phen: the phenomenon rule has no room to fire
- floor for B2 (0.058) ≥ τ_phen: the phenomenon rule has no room to fire
