# DEPTHOPEN results — filled from the artifacts

Every number is read from the `metrics.json` its row names; the rule columns are computed by `infra/pg/depthopen_rules.py`, which was gated on planted numbers before any arm ran.

## Substrate

| what | measured | artifact |
|---|---|---|
| data files enumerated | 379 | results/data/2/out/metrics.json |
| episodes present / listed | 1693 / 1693 | same |
| rows present | 273465 | same |
| `data/file_index` off by one | 373 (histogram {'1': 373}) | same |
| training subset | 400 episodes / 65218 frames in 91 files, per suite {'libero_10': 102, 'libero_goal': 97, 'libero_object': 100, 'libero_spatial': 101} | same |
| depth companions | 65218 rows at 23.5 frames/s | same |

## Gates before the freeze

| gate | measured | passes |
|---|---|---|
| G-smoke | peak 40.74 GB against a 46.0 GB cap, 1.73 s/step at device batch 4, merged checkpoint yes, reloads and acts yes, tensors moved 24/24 (max abs delta 0.0002122) | yes |
| G-grad | 72 of 72 gate tensors trainable, group ['action_expert']; hooks fired 0 (A6: not readable under FSDP), realized bias move per arm {'A0': '0.001231', 'A3': '3.376e-05'} | yes |

## R1 — the gate after training

| arm | init bias | trained bias (min … median … max) | gate = sigmoid(bias) | max abs bias move from init | max abs gate move | head weight L2 (median) | artifact |
|---|---|---|---|---|---|---|---|
| A0 | -4.0 | -4.001 … -4 … -3.999 | 0.01797 … 0.01801 | 0.001231 | 2.175e-05 | 0.0007624 | arm/A0/1/out/metrics.json |
| A3 | 0.0 | -1.608e-05 … 9.594e-07 … 3.376e-05 | 0.5 … 0.5 | 3.376e-05 | 8.439e-06 | 3.254e-05 | arm/A3/1/out/metrics.json |
| A4 | no gate | — | — | — | — | — | arm/A4/1/out/metrics.json |

## R2 — does the arm read its grid

| arm | m | shuffle ÷ ceiling [95 %] | const ÷ ceiling | removal ÷ floor | identity max Δ | rule 1 |
|---|---|---|---|---|---|---|
| A0 | 3.327 | 0.007184 [0.005123, 0.008302] | 0.03012 | 0.1076 | 1.192e-07 | **no room** |
| A3 | 2.85 | 0.006709 [0.005823, 0.01] | 0.02646 | 0.1294 | 3.457e-06 | **no room** |
| A4 | 3.188 | 0.007187 [0.005546, 0.009277] | 0.02365 | 0.04415 | 1.192e-07 | **no room** |

## R3 — cross-attention on the depth positions

| arm | median share | min | max | uniform | ÷ uniform |
|---|---|---|---|---|---|
| A0 | 0.1441 | 0.01757 | 0.2525 | 0.17 | 0.8478 |
| A3 | 0.1462 | 0.01949 | 0.2542 | 0.17 | 0.86 |
| A4 | — | — | — | — | — |

## R4 — standard LIBERO (collapse check, ±8 points)

| arm | pooled | spatial | object | goal | 10 | G-known |
|---|---|---|---|---|---|---|
| A0 | 0.0% [0.0, 1.9] (0/200) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0/10 no |
| A3 | 0.0% [0.0, 1.9] (0/200) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0.0% [0.0, 7.1] (0/50) | 0/10 no |

## R5 — LIBERO-plus

| model | dimension | success | per level | artifact |
|---|---|---|---|---|
| released (run 1) | camera | 67.5% [60.7, 73.6] (135/200) | {"1": 88.0, "2": 84.4, "3": 75.6, "4": 72.4, "5": 38.3} | released/camera/1/out/metrics.json |
| released (run 1) | layout | 86.5% [81.1, 90.5] (173/200) | {"1": 87.0, "2": 92.5, "3": 90.5, "4": 85.3, "5": 76.3} | released/layout/1/out/metrics.json |

## The frozen rules

**Rule 2:** undecidable: no arm has room — every arm's removal over seed floor is below the bar rule 1 sets, so no arm could have shown the difference; H_need is a claim about arms that had room and did not read

## §11 prediction grid, filled

| clause | H_open predicts | H_need predicts | observed |
|---|---|---|---|
| A3 gate after training | median sigmoid stays above 0.3 | drifts below 0.1 | 0.5 |
| A3 shuffle over ceiling vs m | above | below | no room |
| A4 shuffle over ceiling vs m | above | below | no room |
| A0 shuffle over ceiling vs m | below | below | no room |
| A3 attention share on depth vs A0 | higher | equal | {"A3": 0.14616608247160912, "A0": 0.14409923925995827} |
| A3 minus A0 camera success | H_better: positive, H_harm: negative | 0 | — |
| A3 minus A0 standard LIBERO | within 8 | within 8 | — |

