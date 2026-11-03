# INSTRUMENTS: claims register (one line per load-bearing claim; status tags: HOLDS, REFUTED, NOT SEPARATED, CANCELLED, EXPLORATORY, PENDING; a claim contradicted by its artifact is retagged the day it is found)

| id | claim | status | artifact |
|---|---|---|---|
| I1 | E0's same-token positive control fails on its draw (20 of 30); R0 cancelled | CANCELLED (gate) | `results/e0/verdict_e0.json` |
| I2 | Low-layer clusterer sets read coherent more often than deep ones (0.486 vs 0.289 per pole) | EXPLORATORY | `results/e0/verdict_e0.json`, recount in the journal 15:50 CST |
| I3 | The reader is stable (27 of 30 on SPEC3's sets; 28 labels identical); the same-token-same-document control passes (29 of 30) | HOLDS | `results/e0b/verdict_e0b.json` |
| I4 | E1's gates pass on the real model; known numbers 0.163, 0.067, 0.294 reproduce | HOLDS | `results/e1/verdict_e1.json` |
| I5 | Resampling shrinks the exclusion gap from 0.096 to 0.055 (D1 0.041 [0.005, 0.084]) | NOT SEPARATED at 0.049 | `results/e1/verdict_e1.json` R1 |
| I6 | The median value leaves the gap unchanged (H_value refuted for the median) | REFUTED (H_value) | `results/e1/verdict_e1.json` R1m |
| I7 | With the global exclusion the null is 0.147 (resample), 0.067 (mean), 0.049 (median), 0.007 (zero); own falls unchanged | HOLDS | `results/e1/verdict_e1.json` A1; read item 2 |
| I8 | The real cases' ratio is 0.293 under zero and 0.300 under the median (0.294 mean), 0.362 under resample | HOLDS | R3; `cases_I` |
| I9 | Exclusion and resampling do not agree as routes (R2 0.128 [0.079, 0.177]) | HOLDS (disagree) | R2 |
| I10 | 91 of 150 cases clear their rule's line under zero with exclusion, 57 of 149 under the mean | HOLDS | `results/e1/read/READ_e1.md` item 14 |
| I11 | The members' push is unchanged by resampling (1.06 [0.78, 1.21]) and not predicted by the direct marked-token term (median 0.0004 vs 0.066; r 0.29) | HOLDS | `members_ratio`, R4 members; read items 10, 17 |
| I12 | On the own arm the direct term predicts the fall with r 0.77 and over-predicts by a fifth | HOLDS | R4 own; read item 11 |
| I13 | "Zero removes a constant push" as a mechanism | HYPOTHESIS (untested; r −0.003) | read item 12 |
| I14 | E3's gates pass; the clusterer's self-agreement ceiling 0.645 (0.763 low-layer) | HOLDS | `results/e3/verdict_e3.json` |
| I15 | The driver partition sees the clusterer's split above chance (0.253 vs 0.061; 79 percent of poles) | HOLDS (H_boring refuted) | `results/e3/verdict_e3.json` |
| I16 | …but no more than the token partition (R1 −0.004 [−0.040, +0.024]) | NOT SEPARATED | R1 |
| I17 | The token predicts held-out labels better than the drivers (R2 −0.117 [−0.142, −0.093]) | REFUTED (H_predict) | R2 |
| I18 | Ward linkage on the same vectors sees the split beyond the token (D +0.155 [0.118, 0.191]) | EXPLORATORY (post hoc rule) | `results/e3/read/READ_e3.md` item 10 |
| I19 | The detector's silhouette clause has no room; the flag is the ARI clause (0.81 and 0.74) | HOLDS (instrument) | `results/e3/verdict_e3.json` |
| I20 | Driver-defined sets read as one role less often than the clusterer's (R3 −0.154 [−0.193, −0.115]) | HOLDS | `results/e3r/verdict_e3r.json` |
| I21 | On multi-token sets alone the difference is −0.124 [−0.162, −0.086] | NOT SEPARATED at −0.10 | read item 13 |
| I22 | E1b: the instrument works on gemma-3-4b-pt and Qwen3-4B-Base (own 0.647, 0.570; random ≈ 0) | HOLDS | `results/e1b/verdict_e1b.json` |
| I23 | Neither model has a generic term (G(mean) 0.005 and 0.002; null ≈ 0.004 under every value); H_model refuted | REFUTED (H_model) | `results/e1b/verdict_e1b.json` R5 |
| I24 | E2: the product ranking is stable across halves (overlap 106 of 128) and recovers 72 of the editor's 128 | PENDING (rank stage banked; verdict after the full run) | `results/instruments/e2/1/out/rank/metrics.json` (S3) |
| I25 | E2: the editor's edit lowers the repetition share by 0.40 on the pilot's 50 problems | PENDING (full run) | `out/pilot/metrics.json` (S3) |
| I26 | E4: not run under its frozen condition; an exploratory Ward-defined run is decided at closeout | PENDING decision | spec errata E3-f |
