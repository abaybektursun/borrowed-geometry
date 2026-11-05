# ALWAYSON SPEC2 grid (failing input identity_editor)

Bank `studies/alwayson/results/edit/1` (job status done); verdict `studies/alwayson/results/edit/failing_input_identity_editor/verdict_edit.json`.

## §10 grid

| rule | reading | outcome |
|---|---|---|
| E1 | not read: identity_forward, positive_control | not read |
| E2 | not read: identity_forward, positive_control | not read |
| gates | known_number pass, restore pass, identity_forward FAIL, positive_control FAIL, room pass, detector pass, completeness pass, samples pass | FAIL: identity_forward, positive_control |
| GPU hours | 1.463 (launch to STATUS (given)) | within 2.5 |

## §7 point predictions

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| L_0 (base loop share, 4,096 cap, no presence penalty) | 0.80 [0.55, 0.95] | under 0.50 (the room gate) | 0.990 | not refuted |
| L_1 (editor's edit) | 0.45 [0.25, 0.65] | R_1 under 0.15 (the positive control) | 0.965 (R_1 0.025) | refuted |
| R_2 (always-on edit) | 0.02 [−0.08, 0.12] | outside [−0.20, 0.30] | 0.000 | not refuted |
| ρ = R_2/R_1 (E1) | 0.05 [−0.20, 0.35] | above 0.5 | 0.000 | not refuted |
| R_2 − R_3 (E2) | 0.01 [−0.08, 0.10] | outside [−0.20, 0.25] | 0.000 | not refuted |
| R_4 (editor's columns at a quarter of the norm) | 0.12 [0.00, 0.30] | outside [−0.10, 0.45] | -0.010 | not refuted |
| GPU hours (launch to STATUS) | 1.0 [0.5, 2.0] | over 2.5 | 1.463 (launch to STATUS (given)) | not refuted |

## Gates (§5)

| gate | value | failing input | identity | ok |
|---|---|---|---|---|
| known_number | {"15": {"base": true, "A1": true}, "19": {"base": true, "A1": true}} | {"15": "441c89f40da199a4acd0238276db549b8c2997d77c6a7e762640 (failed) | true | pass |
| restore | [true, true, true, true, true, true, true, true, true, true] | {"15": "d813a8774bccb9ccc60eb285a11832e8b03ed01803dc6b2bfe23 (failed) | true | pass |
| identity_forward | 4.03125 | 4.03125 (failed) | 0.0 | FAIL |
| positive_control | 0.025000000000000022 | 0.0 (failed) | 0.0 | FAIL |
| room | 0.99 | 0.0 (failed) | null | pass |
| detector | {"pilot_A0_rep_fires": 6, "pilot_A0_n": 8, "planted_fires": true, "shuffled_fires": false} | false (failed) | true | pass |
| completeness | {"A0": true, "A1": true, "A2": true, "A3": true, "A4": true} | {"n": 199, "distinct": 199, "in_order": true, "empty": 0, "s (failed) | null | pass |
| samples | {"rows": 40, "expected": 40, "ok": true} | 39 (failed) | null | pass |

## Arms, reported (§6, no rule)

| arm | n | complete | L [95%] | R = L_0 − L_a [95%] | rep | cut | boxed | cap hit | exact (exploratory) | new tokens mean / median |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 200 | True | 0.990 [0.975, 1.000] | n/a | 0.670 | 0.990 | 0.010 | 0.990 | 0.010 | 4086.2 / 4096.0 |
| A1 | 200 | True | 0.965 [0.940, 0.990] | 0.025 [0.000, 0.050] | 0.365 | 0.965 | 0.035 | 0.965 | 0.030 | 4036.4 / 4096.0 |
| A2 | 200 | True | 0.990 [0.975, 1.000] | 0.000 [-0.015, 0.015] | 0.580 | 0.990 | 0.010 | 0.990 | 0.010 | 4071.7 / 4096.0 |
| A3 | 200 | True | 0.990 [0.975, 1.000] | 0.000 [-0.020, 0.020] | 0.620 | 0.990 | 0.010 | 0.990 | 0.010 | 4081.4 / 4096.0 |
| A4 | 200 | True | 1.000 [1.000, 1.000] | -0.010 [-0.025, 0.000] | 0.520 | 1.000 | 0.000 | 1.000 | 0.000 | 4096.0 / 4096.0 |

## Weights per arm

| arm | block | columns | strength | ‖ΔW‖_F intended | ‖ΔW‖_F realized (bf16) | sha256 |
|---|---|---|---|---|---|---|
| A0 | 15 | none | n/a | n/a | 0.0000 | `ef60d2c687ba` |
| A0 | 19 | none | n/a | n/a | 0.0000 | `638eedeb701b` |
| A1 | 15 | the released edit | n/a | n/a | 1.7489 | `82e2d733ea64` |
| A1 | 19 | the released edit | n/a | n/a | 1.3988 | `8ef3c61bc36a` |
| A2 | 15 | S_on | 6.0000 | 0.4031 | 0.4031 | `d813a8774bcc` |
| A2 | 19 | S_on | 6.0000 | 0.4942 | 0.4942 | `c1eb993fd74f` |
| A3 | 15 | S_rand | 6.6135 | 0.4031 | 0.4031 | `f82d663aea6c` |
| A3 | 19 | S_rand | 5.0635 | 0.4942 | 0.4941 | `c5825ce4cd0b` |
| A4 | 15 | S_ed | 1.3830 | 0.4031 | 0.4031 | `1070e6d9cbcc` |
| A4 | 19 | S_ed | 2.1198 | 0.4942 | 0.4942 | `a7360a67c769` |
