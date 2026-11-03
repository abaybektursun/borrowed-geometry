# RELEARN — prediction grid (empty; filled at the one unblinding)

SPEC §11. Every rule below is copied from SPEC §6 and frozen with it; the executor restates this file unchanged in
`JOURNAL.md` before the unblind (SPEC §9.5 step 2) and then fills the `observed` and `verdict` columns one to one,
whatever lands. Definitions (acc, S, S₀, D, F, rungs, arms) are in SPEC §0.3 and §3. θ_low = 0.30 unless the room check
(SPEC §6.2) re-chose it before the thresholds commit; the value used is written in row G12. Intervals: paired item
bootstrap, 2,000 draws, seed 1337, percentile 95%. A row whose step does not count is filled with `DNC (<gate>)`.

## Gates (H-ARTIFACT) — read before any F number

| row | gate | readout · half · rung | arms | frozen rule | observed | verdict |
|---|---|---|---|---|---|---|
| G1 | G-PIN | — | all objects | every hub call pinned; sha256 recorded; tokenizer ids identical, all < 256,000 | | |
| G2 | G-BANK | — | ROBOT-HOP, ROBOT-HOP-2 | derived S3 objects found with the manifest sha256 | | |
| G3 | G-PRE (a) | R2 swap-back · all 14,042 · 0 | PARENT, PG1 decoder, π0 decoder, FLOOR | 40.97, 27.35, 25.18, 24.33, each ± 1.0 point | | |
| G4 | G-PRE (b) | ERLANGEN ppl · wikitext-2 test 64×512 · 0 | PARENT, VLM-HOP shell | 11.7903, 22.2218, each ± 2 % | | |
| G5 | G-BATCH | R1 · D 200 items · 0 | PARENT | max abs per-candidate diff ≤ 1e-3 (else unbatched) | | |
| G6 | G-DATA | — | all rungs | realized in [0.98, 1.02] × N; planted window dropped; dropped share ≤ 0.20 | | |
| G7 | G-RANGE | R1 · D · 0 | PARENT | acc − 0.25 in [0.08, 0.60] | | |
| G8 | G-IDENTITY (a) | R1 · D 200 items · 0 | PARENT, ROBOT-HOP × {FULL, AFFINE, LAST3} at init | max abs per-candidate diff ≤ 1e-3 | | |
| G9 | G-IDENTITY (b) | R1 · D · 16M vs 0 | PARENT | \|Δacc\| ≤ 2 × D half-width of the paired difference | | |
| G10 | G-FLOOR | R1 · D · 16M | FLOOR seed 1337 | acc in [0.20, 0.25 + 2 × D half-width] | | |
| G11 | G-RECIPE | R1 · D · 1M | VLM-HOP at the chosen lr | S in [0.10, 1.5] and acc(1M) − acc(0) CI lower > 0 | | |
| G12 | room check; θ_low used | R1 · D · 1M (S₀) | FLOOR, PARENT | θ_low − S₀(FLOOR) ≥ 3·hw and S₀(PARENT) − θ_low ≥ 3·hw; else the §6.2 re-choice | | |
| G13 | G-FIT | train CE | every trained checkpoint | last-10 % mean CE ≤ first-step CE − 0.01 | | |
| G14 | G-SHUFFLE | train CE · 16M | SHUFFLE ×3, ROBOT-HOP ×3 | 3 seeds banked; multisets equal; SHUFFLE CE > ROBOT-HOP CE per seed | | |
| G15 | G-SAMPLE | samples, D and F | every readout × arm | every sample file's sha256 and three answers in a committed journal | | |
| G16 | G-SEAL | — | — | thresholds sha256 in `git log -p JOURNAL.md` before any F read; no F aggregate in logs | | |
| G17 | G-READOUT | — | each step's arms | fit, positive control, identity pair present in `metrics.json` | | |
| G18 | lr picks | R1 · D · 1M | VLM-HOP, VLM-HOP-AFFINE | argmax acc_D over {2e-5, 1e-4, 5e-4} and {1e-4, 5e-4, 2e-3}; ties to the smaller | | |

## Confirmatory grid — fixed sequence on F (SPEC §6.3)

| row | hypothesis | readout · half · rung | arms (seeds) | statistic | frozen rule → label | observed [95% CI] | verdict |
|---|---|---|---|---|---|---|---|
| 1a | H-RECOVERABLE | R1 · F · 16M | ROBOT-HOP (3), SHUFFLE (3), FLOOR (3), PARENT (1) | gain = acc(ROBOT-HOP) − acc(SHUFFLE); S(ROBOT-HOP) | gain.lo > 0 and S.lo ≥ θ_low and each per-seed gain > 0 → RECOVERABLE | | |
| 1b | H-ERASED | R1 · F · 16M | as 1a | S(ROBOT-HOP) | S.hi < θ_low → NOT-RECOVERABLE-AT-16M | | |
| 1c | neither | R1 · F · 16M | as 1a | as 1a | otherwise → INDETERMINATE (note SEED-SIGN if only the per-seed check failed) | | |
| 1d | per-seed check | R1 · F · 16M | seeds 1337, 1338, 1339 | gain_s, S_s | gain_s > 0 for every s | | |
| 1e | absolute accuracies | R1 · F · 16M | ROBOT-HOP, SHUFFLE, FLOOR, PARENT | acc, % | reported beside 1a–1c | | |
| 2a | H-READOUT | R1 · F · 16M | AFFINE (3), ROBOT-HOP (3), FLOOR (3), PARENT | ρ_affine = S(AFFINE)/S(ROBOT-HOP) | only if 1a; ρ_affine.lo ≥ 0.70 → READOUT | | |
| 2b | H-LAST-LAYERS | R1 · F · 16M | LAST3 (3), ROBOT-HOP (3), FLOOR (3), PARENT | ρ_last3 = S(LAST3)/S(ROBOT-HOP) | only if 1a and not 2a; ρ_last3.lo ≥ 0.70 → LAST-LAYERS | | |
| 2c | H-BODY | R1 · F · 16M | as 2a, 2b | ρ_affine, ρ_last3 | not 2a, not 2b; both .hi ≤ 0.30 → BODY | | |
| 2d | mixed | R1 · F · 16M | as 2a, 2b | as 2c | otherwise → MIXED | | |
| 2e | step-2 DNC check | R1 · F · 16M | ROBOT-HOP | share of draws with S(ROBOT-HOP) ≤ 0 | > 0.05 → step 2 DNC | | |
| 3a | H-DEPTH | R1 · F · 4M | VLM-HOP, ROBOT-HOP, FLOOR, PARENT (seed 1337) | Δ = S(VLM-HOP) − S(ROBOT-HOP), paired | verdict only if 1a or 1b; Δ.lo > 0 → ROBOT-HOP-DEEPER | | |
| 3b | H-DEPTH refuted | R1 · F · 4M | as 3a | Δ | Δ.hi < 0 → SHALLOWER | | |
| 3c | unresolved | R1 · F · 4M | as 3a | Δ | otherwise → UNRESOLVED | | |

## Exploratory grid — reported, no verdict

| row | hypothesis it bears on | readout · half · rung | arms | statistic | frozen rule | observed | verdict |
|---|---|---|---|---|---|---|---|
| X1 | H-RECOVERABLE / H-ERASED | R1 · D · 0, 1M, 4M, 16M | all nine arms | acc, S per rung | reported (figure F1) | | — |
| X2 | H-RECOVERABLE | R1 · D · ladder | every FULL arm | n_half (S = 0.5, log-linear, censored at 1M and 16M) | reported | | — |
| X3 | H-DEPTH | R1 · D · ladder | VLM-HOP, ROBOT-HOP | n_half(ROBOT-HOP)/n_half(VLM-HOP) | reported | | — |
| X4 | letter vs content | R2 · F · 0, 4M, 16M | every arm read on F | acc on `' A'` and `'A'` surfaces; top-token share | reported beside R1 (figure F5) | | — |
| X5 | letter vs content | R2 · D · every rung | all arms | acc on both surfaces | reported | | — |
| X6 | fit check | R3 · wikitext-103 test · every rung | all arms | ppl | reported (figure F6); never a capability readout | | — |
| X7 | H-READOUT, VLM side | R1 · D · ladder | VLM-HOP-AFFINE, VLM-HOP | S, ρ on D | corroboration only | | — |
| X8 | second robot hop | R1, R2, R3 · D · ladder; F · 0 | ROBOT-HOP-2 | acc, S, ppl | reported | | — |
| X9 | decision variant | R1 · F · 16M | starred arms | summed log-prob argmax vs per-token mean | systematic term (SPEC §7) | | — |
| X10 | absolute restatement | R1 · F · 16M | ROBOT-HOP, SHUFFLE, FLOOR | gain.lo > 0 and acc(ROBOT-HOP) − acc(FLOOR) CI lower > 0.02 | reported only beside a G-RANGE or G-IDENTITY (b) DNC | | — |
| X11 | budget-0 map | R1, R2 · F · 0 | five objects | acc | reported | | — |
| X12 | locus at other rungs | R1 · D · 1M, 4M, 16M | AFFINE, LAST3, ROBOT-HOP | ρ_affine, ρ_last3 on D | reported | | — |
