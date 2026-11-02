Primary 150: read at birth 150, live 0 (by load {'t06': 0, 't07': 0, 't08': 0, 't09': 0, 't10': 0, 't11': 0, 't12': 0, 't13': 0}), read at T_15 150, live 0; fresh 93: read 93, live 0; ceiling reads at birth 138 primary, 31 fresh; splits at T_15 129; planted pairs 56; loads t15, t05, t06, t07, t08, t09, t10, t11, t12, t13.

# SPEC4 BIRTH verdict: §15 grid and §5 predictions (failing input: swap_own_random)

Every number is in `studies/reuse/results/birth/failing_input_swap_own_random/verdict_birth.json` with the artifact it was read from. Primes: B_t excluded from every set. The 150 primary cases are a re-analysis under the changed instrument; the 93 fresh cases and the pre-birth captures are confirmatory. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; the nulls over pairs within tercile, weighted as SPEC2 B1.

| row | predicted (§5) | observed | verdict |
|---|---|---|---|
| gate L | 1.0 [0.8, 1.2] | primary: ρ_a(O*) null [null, null], ρ_ω(O*) null [null, null]; failing input ρ_P null; fresh: ρ_a(O*) null [null, null], ρ_ω(O*) null [null, null]; failing input ρ_P null | primary FAIL, fresh FAIL |
| L1, primary | H_read | not read | not read (gates failed: gate_L primary, positive_control primary, cancel_share primary) |
| L1, fresh | H_read | not read | not read (gates failed: gate_L fresh, positive_control fresh, cancel_share fresh); decision: not read |
| room-c, room-c15 | 0.45; ≥ 0.20 | 6.696 (ceiling 0.649 − null p95 -6.047); 0.296 (ceiling 0.672 − null p95 0.376); shuffled 6.967, -0.305 | FAIL, pass |
| R1c, R1c15 | not refuted, not refuted | not read; I′ null [null, null] against null′ 0.065 [0.034, 0.088] | not read (gates failed: room_c, positive_control primary, cancel_share primary); cannot be read: interval undefined |
| M1 | 0.02, inside the band | null [null, null] | cannot be read: interval undefined |
| M2 | one null | T_15 0.065 [0.034, 0.088] against birth -3.186 [-3.186, -0.482] | the T_15 null has a term the high-background neurons do not explain |
| R2c | specific | not read | not read (gates failed: positive_control primary, cancel_share primary) |
| R3c | generic | not read | not read (gates failed: positive_control primary, cancel_share primary) |
| S1 | not refuted, 0.11 against 0.05 | not read | not read (gates failed: positive_control fresh, cancel_share fresh) |
| positive control, cancel share, identity, known number, completeness, exclusion, memory | as §7 | own′ at birth 0.002 / 0.000; cancel share 1.000 / 1.000; identity max 0; exclusion members in B_t 0 of 293350 (failing input 2665); memory {"t15": 20.97023488, "t05": 20.52742656, "t06": 20.52742656, "t07": 20.531293184, "t08": 20.646338048, "t09": 20.97023488, "t10": 20.97023488, "t11": 20.97023488, "t12": 20.97023488, "t13": 20.97023488} | FAIL: positive_control primary, cancel_share primary, positive_control fresh, cancel_share fresh, room_c, gate_L primary, gate_L fresh |
| billed hours, dollars, offer rented | 0.75 h, $0.6 | not in the bank | the rental record |

| quantity | predicted | refuted if | observed | outcome |
|---|---|---|---|---|
| null′ at T_15 (M2 input) | 0.05 [0.02, 0.10] | outside [0.00, 0.12] | 0.065 [0.034, 0.088] | landed |
| null′ at birth | 0.01 [0.00, 0.03] | outside [−0.02, 0.05] | -3.186 [-3.186, -0.482] | refuted |
| room-c at birth | 0.45 | under 0.20 | 6.696 | landed |
| I′ at birth, primary re-read | 0.17 [0.12, 0.23] | outside [0.08, 0.30] | null [null, null] | refuted |
| I′ at birth, fresh set | 0.17 [0.10, 0.25] | outside [0.05, 0.35] | null [null, null] | refuted |
| I′ at T_15, primary | 0.24 [0.18, 0.31] | outside [0.12, 0.40] | null [null, null] | refuted |
| M1, foreign′ − random′ at T_15 | 0.02 [−0.01, 0.04] | above 0.05 | null [null, null] | cannot be read: no live case |
| R2c | specific against both | either interval contains 0 | not read | not read: positive_control primary, cancel_share primary |
| R3c | generic, difference 0.00 [−0.05, 0.05] | interval above 0.05 or below −0.05 | not read | not read: positive_control primary, cancel_share primary |
| S1, fresh s′ | 0.11 [0.07, 0.15] against a null′ p95 of 0.05 and a ceiling′ of 0.38 | interval touches the p95 | not read | not read: positive_control fresh, cancel_share fresh |
| L1 | H_read: r_a 0.75 [0.55, 0.95], r_ω 0.35 [0.15, 0.55], ρ_P 0.15 [0.05, 0.30] | r_a under 0.5 or r_ω over 0.5 | primary: not read; fresh: not read | primary not read; fresh not read |
| gate L baseline, ρ_a(O*), ρ_ω(O*) | 1.0 [0.8, 1.2] each | outside [0.5, 2.0] | primary: ρ_a(O*) null [null, null], ρ_ω(O*) null [null, null]; fresh: ρ_a(O*) null [null, null], ρ_ω(O*) null [null, null] | primary refuted; fresh refuted |
| peak GPU memory, deepest poles | 23 GB [19, 27] | outside | max 20.970 GB over 10 loads | landed |
| billed time on the rental | 0.75 h [0.5, 1.3]; cost $0.6 [0.4, 1.2] of credit | over 2 h or $2 | not in the bank (the rental record) | not read here |

Per tercile (reported, no rule):

| tercile | M1 | M2 | R1c: I′ against null′ |
|---|---|---|---|
| 0 | null [null, null]: cannot be read: interval undefined | 0.038 vs -6.047: the T_15 null has a term the high-background neurons do not explain | null [null, null] against -6.047 [-6.047, -0.214]: cannot be read: interval undefined |
| 1 | null [null, null]: cannot be read: interval undefined | 0.089 vs -2.151: the T_15 null has a term the high-background neurons do not explain | null [null, null] against -2.151 [-2.151, -0.505]: cannot be read: interval undefined |
| 2 | null [null, null]: cannot be read: interval undefined | 0.067 vs -1.359: the T_15 null has a term the high-background neurons do not explain | null [null, null] against -1.359 [-1.359, -0.037]: cannot be read: interval undefined |

| gate | value | failing input | identity | ok |
|---|---|---|---|---|
| known_number t15 | 0.0031067298450119176 | a_wrong at T_15: the previous grid checkpoint's exemplar_a: 0.1959097573097563 | 0.0 | pass |
| completeness t15 | 0.0008556043612770736 | the column from the wrong layer: 0.32718442380428314 | None | pass |
| identity t15 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 3696 | None | pass |
| known_number t05 | 0.0006347999899440761 | a_wrong at T_5: the previous grid checkpoint's exemplar_a: 0.049414852234093115 | 0.0 | pass |
| completeness t05 | 0.001098610955523327 | the column from the wrong layer: 0.23023514449596405 | None | pass |
| identity t05 | not read: no arm is read at a pre-birth load; the identity gate has nothing to read | | | reported |
| known_number t06 | 0.0010430887959292081 | a_wrong at T_6: the previous grid checkpoint's exemplar_a: 0.06570649178445889 | 0.0 | pass |
| completeness t06 | 0.0012146575609222054 | the column from the wrong layer: 0.22653408348560333 | None | pass |
| identity t06 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1397 | None | pass |
| known_number t07 | 0.0 | a_wrong at T_7: the previous grid checkpoint's exemplar_a: 0.07684167890406367 | 0.0 | pass |
| completeness t07 | 0.0011196023551747203 | the column from the wrong layer: 0.32495424151420593 | None | pass |
| identity t07 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1424 | None | pass |
| known_number t08 | 0.0 | a_wrong at T_8: the previous grid checkpoint's exemplar_a: 0.05266428403910494 | 0.0 | pass |
| completeness t08 | 0.0010166307329200208 | the column from the wrong layer: 0.24135342240333557 | None | pass |
| identity t08 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1520 | None | pass |
| known_number t09 | 0.0 | a_wrong at T_9: the previous grid checkpoint's exemplar_a: 0.02960960103208915 | 0.0 | pass |
| completeness t09 | 0.0013297644327394664 | the column from the wrong layer: 0.23069265484809875 | None | pass |
| identity t09 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1696 | None | pass |
| known_number t10 | 0.0 | a_wrong at T_10: the previous grid checkpoint's exemplar_a: 0.14684500886684276 | 0.0 | pass |
| completeness t10 | 0.0009752684272825718 | the column from the wrong layer: 0.24425402283668518 | None | pass |
| identity t10 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1757 | None | pass |
| known_number t11 | 0.0 | a_wrong at T_11: the previous grid checkpoint's exemplar_a: 0.12237208964167065 | 0.0 | pass |
| completeness t11 | 0.0011171804799232632 | the column from the wrong layer: 0.2551591396331787 | None | pass |
| identity t11 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 1910 | None | pass |
| known_number t12 | 0.0 | a_wrong at T_12: the previous grid checkpoint's exemplar_a: 0.12647526588569538 | 0.0 | pass |
| completeness t12 | 0.0009450121433474123 | the column from the wrong layer: 0.27013564109802246 | None | pass |
| identity t12 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 2331 | None | pass |
| known_number t13 | 0.0 | a_wrong at T_13: the previous grid checkpoint's exemplar_a: 0.1288775479989188 | 0.0 | pass |
| completeness t13 | 0.0012340612011030316 | the column from the wrong layer: 0.2729680836200714 | None | pass |
| identity t13 | 0.0 | own' drivers, m 50 (contexts over 1e-3): 2290 | None | pass |
| exclusion | 0 | the primary bank's own and cross sets (no exclusion) at 9 loads against this run's B_t: members found: 2665 | 0 | pass |
| positive_control primary | 0.0015876556583371464 | random' in place of own': median fall at birth under 0.25: 0.5436362449371597 | 0.0 | FAIL |
| cancel_share primary | 1.0 | own' and random' swapped in the bank: 0.006666666666666667 | None | FAIL |
| positive_control fresh | 0.0004488987654441164 | random' in place of own': median fall at birth under 0.25: 0.5358899337826667 | 0.0 | FAIL |
| cancel_share fresh | 1.0 | own' and random' swapped in the bank: 0.021505376344086023 | None | FAIL |
| room_c | 6.695853101860448 | planted side labels shuffled within pair (own' and cross'): 6.9674301980116775 | None | FAIL |
| room_c15 | 0.29588702213844076 | planted side labels shuffled within pair (own' and cross'): -0.30533656647964635 | None | pass |
| gate_L primary | {"rho_a_O": null, "rho_w_O": null} | rho_P (P's own mean activation on J at t_b - 1 over t_b) as the baseline: must read under 0.5: None | None | FAIL |
| gate_L fresh | {"rho_a_O": null, "rho_w_O": null} | rho_P (P's own mean activation on J at t_b - 1 over t_b) as the baseline: must read under 0.5: None | None | FAIL |
| memory | {"t15": 20.97023488, "t05": 20.52742656, "t06": 20.52742656, "t07": 20.531293184, "t08": 20.646338048, "t09": 20.97023488, "t10": 20.97023488, "t11": 20.97023488, "t12": 20.97023488, "t13": 20.97023488} | | | reported |
