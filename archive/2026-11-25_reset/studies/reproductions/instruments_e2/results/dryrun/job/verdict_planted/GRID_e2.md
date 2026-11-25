# E2 grid

Bank `studies/instruments/results/e2/dryrun/job/bank_planted`; verdict `studies/instruments/results/e2/dryrun/job/verdict_planted/verdict_e2.json`; exit 0 (full read).

| rule | prediction | outcome | reading |
|---|---|---|---|
| E2 R1 (positive control) | R_E 0.30 → read | 0.750 [0.500, 1.000] | read (R_E's interval above 0.15) |
| E2 R2 (recipe) | Q 0.85 → not separated at 0.8 | 0.889 [0.636, 1.000] | not separated |
| E2 R3 (product) | D 0.10 → holds | 0.500 [0.250, 0.750] | H_product holds |
| E2 R4 (direction) | D 0.15 → refuted | 0.583 [0.333, 0.833] | H_direction refuted |
| E2 R5 (dose) | monotone | {"P16": 0.41666666666666663, "P64": 0.6666666666666666, "P256": 0.8333333333333333} | H_dose refuted |
| E2 R6 (match) | 0.05 → not separated | 0.167 [0.000, 0.417] | not separated |

| arm | rep [95%] | R [95%] | Δloss | KL | accuracy | onset median (first; second) |
|---|---|---|---|---|---|---|
| base | 0.917 [0.750, 1.000] | n/a [n/a, n/a] | n/a | n/a | 0.083 | 1.0; 11.0 |
| E | 0.167 [0.000, 0.417] | 0.750 [0.500, 1.000] | 0.0007 | 0.0000 | 0.417 | None; None |
| D | 0.750 [0.500, 1.000] | 0.167 [0.000, 0.417] | -0.0033 | 0.0001 | 0.167 | 1.0; 11.0 |
| A | 0.833 [0.583, 1.000] | 0.083 [0.000, 0.250] | -0.0005 | 0.0000 | 0.083 | 1.0; 11.0 |
| P16 | 0.500 [0.250, 0.750] | 0.417 [0.167, 0.667] | -0.0009 | 0.0001 | 0.250 | 1.0; 11.0 |
| P64 | 0.250 [0.000, 0.500] | 0.667 [0.417, 0.917] | -0.0021 | 0.0001 | 0.417 | None; None |
| P256 | 0.083 [0.000, 0.250] | 0.833 [0.583, 1.000] | -0.0031 | 0.0001 | 0.500 | None; None |
| R_norm | 0.833 [0.583, 1.000] | 0.083 [0.000, 0.250] | 0.0001 | 0.0001 | 0.083 | 1.0; 11.0 |
| R_KL | 0.667 [0.417, 0.917] | 0.250 [0.000, 0.500] | 0.0001 | 0.0001 | 0.167 | 1.0; 11.0 |
