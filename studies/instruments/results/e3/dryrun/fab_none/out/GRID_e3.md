# GRID_e3 (studies/instruments/SPEC_instruments.md §14 and §5.5 rows for E3)

Mode: as banked. Verdict: `studies/instruments/results/e3/dryrun/fab_none/out/verdict_e3.json`.

| row | prediction | outcome | reading |
|---|---|---|---|
| median ARI(V, C) | 0.12 [0.05, 0.25] | -0.005 [-0.009, -0.002] (n 59) |  |
| null 95th percentile (median over poles) | 0.08 | 0.030 |  |
| ceiling ARI(s0, s1), low-layer poles | 0.35 [0.20, 0.50] | 0.703 |  |
| ARI(K, C) | 0.10 [0.03, 0.20] | +0.003 [-0.002, +0.010] (n 59) |  |
| R1 D | +0.03 [-0.05, 0.12] -> not separated | -0.007 [-0.016, -0.005] (n 59) | not separated |
| R2 D (mean over poles, amendment 25) | +0.05 [-0.05, 0.15] -> not separated | -0.015 [-0.054, +0.027] (n 59) | not separated |
| flagged share, layers 1-3 (amendments 18, 24, 26; §5.5 says 0 to 3) | 0.30 [0.10, 0.50] | +0.000 [+0.000, +0.000] (n 29) |  |
| flagged share, layers 4-31 (amendments 18, 24) | 0.55 [0.35, 0.75] | +0.000 [+0.000, +0.000] (n 30) |  |
| R3 (reader) | +0.07 -> not separated | not read here: verdict_e3_r3.py |  |
