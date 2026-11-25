# RELEARN — prediction grid (empty; filled at the one unblinding)

SPEC §11. Every rule below is copied from SPEC §6 and frozen with it (v1.2). Before the unblind (SPEC §9.5 step 2) the
executor writes in `JOURNAL.md`, and commits, one predicted label, one point value and a probability for each
confirmatory row 1a–3c, from the D ladder; the `predicted` column copies them. After the unblind the `observed` and
`verdict` columns are filled one to one, whatever lands. Definitions (acc, S, S₀, D, F, G, rungs, arms) are in SPEC §0.3
and §3. θ_low = 0.30 unless the room check (SPEC §6.2, once per data version) re-chose it before the thresholds commit;
the value used is written in row G12. Intervals: paired item bootstrap, 2,000 draws, seed 1337, percentile 95 % for gates
and step 1, 97.5 % for steps 2 and 3.

Fill rules for labels that are not verdicts:

- A row whose step does not count is filled with `DNC (<gate>)`.
- Step 3 (rows 3a–3c) is filled `EXPLORATORY`, with Δ and its CI, when step 1 is not RECOVERABLE,
  RECOVERED-WITHOUT-WORD-ORDER or NOT-RECOVERABLE-AT-16M.
- If G16 (G-SEAL) fails: rows 1a–1d are filled `DNC (G-SEAL)`, rows 2a–2d `DNC (step 1)`, rows 3a–3c `EXPLORATORY`, and
  every verdict in 1a–3c carries the stamp `SEAL-BROKEN`; the observed values are filled and are EXPLORATORY.
- After a SPEC §6.4 stop, every row without an observed value is filled `STOPPED (<gate>)`, where `<gate>` is one of
  G-PIN, G-BANK, G-PRE, G-PRE-SHELL, G-IDENTITY, G-RECIPE, G-FLOOR, G-DATA; gate rows already observed keep their values.
  No F number exists after a stop (SPEC §6.4: no `--phase unblind`).

## Gates (H-ARTIFACT) — read before any F number

| row | gate | readout · half · rung | arms | frozen rule | observed | verdict |
|---|---|---|---|---|---|---|
| G1 | G-PIN | — | all objects | revision guard raises on None; every hub call pinned (MMLU `c30699e8…`); sha256 recorded; tokenizer ids identical; head-row median cosine beats rows offset by one by ≥ 0.5 (π0 vs PG1, PG1 vs gemma-2b) | | |
| G2 | G-BANK | — | ROBOT-HOP | derived S3 object found with the manifest sha256 | | |
| G3 | G-PRE (a) | R2 swap-back · D · 0 | PARENT, PG1 decoder, π0 decoder, FLOOR | 41.65, 27.80, 25.24, 24.33, each ± 1.0 point; ≥ 97 % per-item agreement with VLAT's `per_item` | | |
| G4 | G-PRE (b) | ERLANGEN ppl · `wikitext-2-raw-v1` test at `b08601e…`, 64×512 · 0 | PARENT (J1a), VLM-HOP shell (full head, J1b, `load_pg1` wrapper beside it) | 11.7903, 22.2218, each ± 2 % | | |
| G4c | G-PRE (c) | R1 · D · 0 | PARENT, FLOOR, ROBOT-HOP (full head) vs PCR `base`, `floor`, `pi0` `cloze_per_item` | PCR file asserted first (`meta.pi0.source_sha` 25c379b5…, `n_items` 14,042, `seeds.floor` 1337, `per_item_hash` on D equal); an arm failing an assert → REFERENCE-MISMATCH, its (c) not counted; else ≥ 97 % per-item agreement and accuracy within 0.5 point, each | | |
| G5 | G-BATCH | R1 · D 200 items · 0 | PARENT | max abs per-candidate diff ≤ 1e-3 (else unbatched) | | |
| G6 | G-DATA | — | rungs 1M, 4M, 16M | realized in [0.98, 1.02] × N; planted window dropped; dropped share ≤ 0.20; every job's token-array sha256 = manifest; any failure → P-DATA once, a second → STOPPED (G-DATA) | | |
| G7 | G-RANGE | R1 · D · 0 | PARENT | acc − 0.25 in [0.08, 0.60] | | |
| G8 | G-IDENTITY (a) | R1 · D 200 items · 0 | PARENT, ROBOT-HOP × {FULL, AFFINE, LAST3} at init | max abs per-candidate diff ≤ 1e-3 | | |
| G9 | G-IDENTITY (b) | R1 · D · 16M vs 0 | PARENT | acc(16M) − acc(0) ≥ −max(2·hw, 0.02); an increase is reported, not gated | | |
| G10 | G-FLOOR | R1 · D · 16M | FLOOR seed 1337 | acc in [0.20, acc_D(FLOOR, 0) + 2·hw], hw of the paired difference | | |
| G11 | G-RECIPE | R1 · D∖G · 1M | VLM-HOP at the pick | read only if S₀,D(VLM-HOP, 0) ≤ 0.70 (else NOT-COUNTED → RECIPE-UNVERIFIED on a NOT-RECOVERABLE label); S in [0.10, 1.5] and acc(1M) − acc(0) CI lower > 0 | | |
| G12 | room check; θ_low used | R1 · D · 1M | VLM-HOP, FLOOR, PARENT | hw_S of S_D(VLM-HOP, 1M) × √(6589/7453); pass if θ_low ≥ 2·hw_S and 1 − θ_low ≥ 2·hw_S; else θ_low = 2·hw_S; run once per data version, each time from 0.30 (S-A windows; P-FLOOR's rebuilt windows), the latest value used, both journaled; ROOM-NARROW if 1 − 2·hw_S < 2·hw_S | | |
| G13 | G-FIT | train CE | every trained checkpoint | last-10 % mean CE ≤ first-step CE − 0.01; and ≥ 1.0 nats on every non-FLOOR, non-SHUFFLE arm | | |
| G14 | G-SHUFFLE | train CE · 16M | SHUFFLE ×3, ROBOT-HOP ×3 | 3 seeds banked; multisets equal; SHUFFLE CE > ROBOT-HOP CE per seed | | |
| G15 | G-SAMPLE | samples, D and F | every readout × arm | every sample file's sha256 and three answers in a journal committed before `--phase unblind`; F = `sealed/samples/` only, synced after the predictions commit | | |
| G16 | G-SEAL | — | — | checked by `--phase unblind` before it reads any F file beyond `sealed/samples/`: latest thresholds sha256 in `git log -p JOURNAL.md`; no F aggregate in any `job.log` or `metrics.json`; `results/*/sealed/` holds only `samples/`. Fail → step 1 `DNC (G-SEAL)` and `SEAL-BROKEN` on every label of every step | | |
| G17 | G-READOUT | — | each step's arms | fit, positive control, identity pair present in `metrics.json`; step 2's control is FULL's, with X7's AFFINE and LAST3 gains on VLM-HOP at 1M written beside 2a–2d | | |
| G18 | lr picks; rate rule | R1 · G · 1M | VLM-HOP (FULL r_V, AFFINE, LAST3), ROBOT-HOP (FULL r_B, J3b at J3's rates) | argmax acc on G over FULL {2e-5, 1e-4, 5e-4} (plus {1e-3, 2e-3} after P-RECIPE), AFFINE and LAST3 {1e-4, 5e-4, 2e-3}; ties to the smaller. ROBOT-HOP and SHUFFLE use r_B only if r_B ≠ r_V and acc_G(ROBOT-HOP, r_B) − acc_G(ROBOT-HOP, r_V), paired, has 95 % CI lower > 0; else r_V. Rate used ≠ r_V → LR-MISMATCH | | |

## Confirmatory grid — on F (SPEC §6.3): step 1 gates steps 2 and 3, which run in parallel

| row | hypothesis | readout · half · rung | arms (seeds) | statistic | frozen rule → label | predicted (label, value, p) | observed [CI] | verdict |
|---|---|---|---|---|---|---|---|---|
| 1a | H-RECOVERABLE | R1 · F · 16M | ROBOT-HOP (3), SHUFFLE (3), FLOOR (3), PARENT (1) | gain = acc(ROBOT-HOP) − acc(SHUFFLE); S(ROBOT-HOP); 95 % | gain.lo > 0 and S.lo ≥ θ_low and each per-seed gain > 0 → RECOVERABLE | | | |
| 1b | bag of words suffices | R1 · F · 16M | as 1a | as 1a | S.lo ≥ θ_low and gain.hi ≤ 0 → RECOVERED-WITHOUT-WORD-ORDER | | | |
| 1c | H-ERASED | R1 · F · 16M | as 1a | S(ROBOT-HOP) | S.hi < θ_low → NOT-RECOVERABLE-AT-16M (+ RECIPE-UNVERIFIED if G11 not counted) | | | |
| 1d | neither | R1 · F · 16M | as 1a | as 1a | otherwise → INDETERMINATE (SEED-SIGN if only the per-seed check failed); any label + ROOM-NARROW if G12 set it, + LR-MISMATCH if G18 set it, + SEAL-BROKEN if G16 failed | | | |
| 1e | per-seed check | R1 · F · 16M | seeds 1337, 1338, 1339 | gain_s, S_s | gain_s > 0 for every s | | | |
| 1f | absolute accuracies | R1 · F · 16M | ROBOT-HOP, SHUFFLE, FLOOR, PARENT | acc, % | reported beside 1a–1d | | | |
| 2a | H-READOUT | R1 · F · 16M | AFFINE (3), ROBOT-HOP (3), FLOOR (3), PARENT | ρ_affine = S(AFFINE)/S(ROBOT-HOP); 97.5 % | only if 1a; ρ_affine.lo ≥ 0.70 → READOUT | | | |
| 2b | H-LAST-LAYERS | R1 · F · 16M | LAST3 (3), ROBOT-HOP (3), FLOOR (3), PARENT | ρ_last3 = S(LAST3)/S(ROBOT-HOP); 97.5 % | only if 1a and not 2a; ρ_last3.lo ≥ 0.70 → LAST-LAYERS | | | |
| 2c | H-BODY | R1 · F · 16M | as 2a, 2b | ρ_affine, ρ_last3 | not 2a, not 2b; both .hi ≤ 0.30 → BODY (+ LR-BIAS if step 1 carries LR-MISMATCH) | | | |
| 2d | mixed | R1 · F · 16M | as 2a, 2b | as 2c | otherwise → MIXED (+ LR-BIAS if step 1 carries LR-MISMATCH); every step-2 label + SEAL-BROKEN if G16 failed | | | |
| 3a | H-DEPTH | R1 · F · 4M | VLM-HOP, ROBOT-HOP, FLOOR, PARENT (seed 1337) | Δ = S(VLM-HOP) − S(ROBOT-HOP), paired; 97.5 % | verdict only if 1a, 1b or 1c; Δ.lo > 0 → VLM-HOP-HIGHER-S-AT-4M | | | |
| 3b | H-DEPTH refuted | R1 · F · 4M | as 3a | Δ | Δ.hi < 0 → ROBOT-HOP-HIGHER-S-AT-4M | | | |
| 3c | unresolved | R1 · F · 4M | as 3a | Δ | otherwise → UNRESOLVED; step 1 not 1a, 1b or 1c → EXPLORATORY in 3a–3c; + SEAL-BROKEN if G16 failed | | | |

## Exploratory grid — reported, no verdict

| row | hypothesis it bears on | readout · half · rung | arms | statistic | frozen rule | observed | verdict |
|---|---|---|---|---|---|---|---|
| X1 | H-RECOVERABLE / H-ERASED | R1 · D · 0, 1M, 4M, 16M | the seven starred arms | acc, S per rung | reported (figure F1) | | — |
| X2 | H-RECOVERABLE | R1 · D · ladder | every FULL arm | n_half (S = 0.5, log-linear, censored at 1M and 16M) | reported | | — |
| X3 | H-DEPTH | R1 · D · ladder | VLM-HOP, ROBOT-HOP | n_half(ROBOT-HOP)/n_half(VLM-HOP) | reported | | — |
| X4 | letter vs content (Dominguez-Olmedo) | R2 · F · 0, 4M, 16M | every arm read on F | acc on `' A'` and `'A'` surfaces; top-token share | reported beside R1 (figure F5) | | — |
| X5 | letter vs content | R2 · D · every checkpoint | all arms | acc on both surfaces | reported | | — |
| X6 | fit check | R3 · wikitext-103 test · 0 and 16M | all arms at those budgets | ppl | reported (figure F6); never a capability readout | | — |
| X7 | learning-rate search | R1 · D · 1M | the 12 lr checkpoints | acc on G and on D∖G; AFFINE and LAST3 gain on VLM-HOP over budget 0 at their picks | reported; the two gains beside 2a–2d (G17) | | — |
| X9 | decision variant | R1 · F · 16M | starred arms | summed log-prob argmax vs per-token mean | systematic term (SPEC §7) | | — |
| X10 | absolute restatement | R1 · F · 16M | ROBOT-HOP, SHUFFLE, FLOOR | gain.lo > 0 and acc(ROBOT-HOP) − acc(FLOOR) CI lower > 0.02 | reported only beside a G-RANGE or G-IDENTITY (b) DNC | | — |
| X11 | budget-0 map | R1, R2 · F · 0 | four objects | acc | reported | | — |
| X12 | locus at other rungs | R1 · D · 1M, 4M, 16M | AFFINE, LAST3, ROBOT-HOP | ρ_affine, ρ_last3 on D | reported | | — |
| X13 | readout support | R1 · D · 0 | ROBOT-HOP (J1b) | per-item agreement, full head (G-PRE c) vs rows [0:256000] | systematic term (SPEC §7) | | — |

Rows X7 (v1: VLM-HOP-AFFINE ladder) and X8 (v1: ROBOT-HOP-2) changed or were cut in v1.1 (SPEC §0.1 D15); X8 is not reused.
