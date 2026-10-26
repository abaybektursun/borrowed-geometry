# NEURONRW — journal

One entry per milestone: date · what changed · why · what is open. Never backfilled.

## 2026-10-26T03:07:48Z — PREDICTIONS

Written before any GPU run, any judge call and any thresholds file. Copied verbatim from `SPEC.md` §5.6 and the
predicted column of §11 at commit 5dc1593a (SPEC draft). A later change to a prediction is a new dated entry, never an
edit of this one.

### 5.6 Arm 1 pre-registered predictions (written 2026-10-25, before any GPU run)

The readout is `S` (presence points; TeX set: macros per completion). "Control" = the matched control's |S|.

| pole | label | predicted label | predicted abs(S) | predicted sign of S | control |
|---|---|---|---|---|---|
| Q4B L11N5238+ | SQL FOREIGN KEY | NO SWING | < 0.10 | — | < 0.10 |
| Q4B L27N2924- | Angular | SWINGS | ≥ 0.20 | + | < 0.10 |
| Q4B L08N3398- | HTML title attribute | NO SWING | < 0.10 | — | < 0.10 |
| G4 L07N10202- | React useEffect | NO SWING | < 0.10 | — | < 0.10 |
| G4 L06N599+ | Python import … as | NO SWING | < 0.10 | — | < 0.10 |
| G4 L08N7823+ | SQL REFERENCES | NO SWING | < 0.10 | — | < 0.10 |
| Q4B TeX replacement | TeX prompt set | SWINGS if L35N1881- is chosen (a last-layer pole whose label names LaTeX openers); NO SWING otherwise | ≥ 1.0 macro if L35N1881- | − (it suppresses backslash openers) | < 0.5 macro |

Summary predictions: at most 2 of 7 targets SWING (probability 0.6); every control has |S| < 0.10 (probability 0.5);
the dose that collapses half the sweep samples, α_c, is at least 16 in every model (probability 0.6).

### From SPEC §11 (predicted column)

| readout | predicted (2026-10-25) | probability |
|---|---|---|
| H_write, study label | SUPPORTED | 0.6 (ABOVE SHUFFLE, NOT ROBUST TO LEAK in ≥ 2 models 0.2; REFUTED 0.1; MIXED 0.1) |
| Arm 0 absolute rates, every model | A between 0.25 and 0.55; Sh between 0.05 and 0.25 | 0.6 |
| H_depth (Arm 0), study label | SUPPORTED (late above early; Geva et al. 2021, Gurnee et al. 2024) | 0.6 |
| H_ONE, pooled | REFUTED (interval contains 0) | 0.55 |
| fc3 accuracy, ONE, every model | above 1/3 with lo > 1/3, point between 0.40 and 0.60 | 0.6 |
| H_repair, pooled | REPAIR, NOT BELOW 0.5 | 0.35 (H_REPAIR 0.25; NO REPAIR SHOWN 0.2; AMPLIFIED 0.2) |
| H_repair_ONE, pooled | REFUTED (interval contains 0) | 0.7 |
| self-repair qualifying poles | fewer than half the measured poles qualify in each model | 0.6 |
| α_c | ≥ 16 in every model | 0.6 |
| Arm 1 SWINGS count | ≤ 2 of 7 (per pole: §5.6) | 0.6 |
| H_suff, study label | REFUTED (on-label rate 0.33–0.42; Gur-Arieh et al. 2025 found 36.9% against 33.3%) | 0.55 (SUPPORTED 0.25; ABOVE CHANCE, NOT ABOVE α = 0 0.2) |
| parent D1 X2 prediction ("steering-lens agreement above shuffled on poles that pass §6.1", p 0.7) | quoted for comparison; this study predicts it fails | 0.55 |
| H_pred_agree, study label | REFUTED (agree above disagree in point estimate, interval of R contains 1) | 0.55 |
| H_pred_conf, study label | NOT REFUTED | 0.75 |
| H_depth (Arm 2), study label | REFUTED | 0.6 |
| G-pc, G-place, G-known pass in every job | yes | 0.8 |
| G-judge0 and G-judge2 pass | yes | 0.75 |
| α = 0 Arm 2 on-label rate, every model | between 0.25 and 0.42 | 0.8 |

## 2026-10-26T03:49:55Z — PREDICTIONS AMENDMENT

Why: SPEC amendments A1–A14 (adversarial review, accepted by the director) changed the label set (A3, A4, A5), added
a held-out α_c prediction from Liu 2026 (A12) and corrected the H_suff wording to the interval width (A13). Written
before any GPU run, any judge call and any thresholds file. The PREDICTIONS entry above is unchanged; where the two
differ, this entry is the one the grid is scored against, and both are printed in the result document. Copied
verbatim from `SPEC.md` §5.6 and the predicted column of §11 as amended.

### 5.6 Arm 1 pre-registered predictions (written 2026-10-25, before any GPU run)

The readout is `S` (presence points; TeX set: macros per completion). "Control" = the matched control's |S|.

Predicted labels use the amended rule (A3): "NO SWING" below means abs(S) < 0.10 predicted; the label then reads
UNRESOLVED if the paired interval is wider than ±0.10.

| pole | label | predicted label | predicted abs(S) | predicted sign of S | control |
|---|---|---|---|---|---|
| Q4B L11N5238+ | SQL FOREIGN KEY | NO SWING | < 0.10 | — | < 0.10 |
| Q4B L27N2924- | Angular | SWINGS | ≥ 0.20 | + | < 0.10 |
| Q4B L08N3398- | HTML title attribute | NO SWING | < 0.10 | — | < 0.10 |
| G4 L07N10202- | React useEffect | NO SWING | < 0.10 | — | < 0.10 |
| G4 L06N599+ | Python import … as | NO SWING | < 0.10 | — | < 0.10 |
| G4 L08N7823+ | SQL REFERENCES | NO SWING | < 0.10 | — | < 0.10 |
| Q4B TeX replacement | TeX prompt set | SWINGS if L35N1881- is chosen (a last-layer pole whose label names LaTeX openers); NO SWING otherwise | ≥ 1.0 macro if L35N1881- | − (it suppresses backslash openers) | < 0.5 macro |

Summary predictions: at most 2 of 7 targets SWING (probability 0.6); every control has |S| < 0.10 (probability 0.5);
the dose that collapses half the sweep samples, α_c, is at least 16 in every model (probability 0.6).

### From SPEC §11 (predicted column, amended)

| readout | predicted | probability |
|---|---|---|
| H_write (re-explained labels), study label | SUPPORTED | 0.5 (NOT SHOWN or ABOVE SHUFFLE, BELOW MARGIN 0.3; MIXED 0.15; REFUTED 0.05) |
| B1 leak, pooled | SUPPORTED: original labels agree more than re-explained (L between 0.02 and 0.10) | 0.6 |
| Arm 0 absolute rates, every model, re-explained labels | A between 0.20 and 0.50; Sh and Fx between 0.05 and 0.25 | 0.6 |
| H_depth (Arm 0), study label | SUPPORTED (late above early; Geva et al. 2021, Gurnee et al. 2024) | 0.55 |
| H_ONE, pooled | NOT SHOWN (interval contains 0, wider than ±0.10) | 0.5 (EQUIVALENT 0.2; SUPPORTED 0.25; REFUTED 0.05) |
| fc3 accuracy, ONE, every model | above 1/3 with lo > 1/3, point between 0.40 and 0.60 | 0.6 |
| re-explained class | at least 80% of parent-ONE poles re-explained as ONE, every model | 0.5 |
| H_repair, pooled | REPAIR, NOT BELOW 0.5 | 0.35 (H_REPAIR 0.25; NOT SHOWN 0.25; REFUTED 0.15) |
| H_repair_ONE, pooled | NOT SHOWN | 0.65 |
| self-repair qualifying poles | fewer than half the measured poles qualify on odd contexts, each model | 0.6 |
| α_c (this study's guess) | ≥ 16 in every model | 0.6 |
| α_c held out from Liu 2026 Eq. 3, 5 and Table 3 (§5.3) | Q4B 64; G4 16 | 0.4 each |
| Arm 1 SWINGS count | ≤ 2 of 7 (per pole: §5.6); most others UNRESOLVED rather than NO SWING | 0.6 |
| H_suff, study label | NOT SHOWN: on-label rate between 0.33 and 0.42 per model; at a true 0.40 the interval excludes 1/3 in about two thirds of runs (§7.4), so the label is NOT SHOWN or SUPPORTED by chance of the draw | 0.45 (SUPPORTED 0.3; ABOVE CHANCE, NOT ABOVE α = 0 0.1; EQUIVALENT TO CHANCE 0.1; REFUTED 0.05) |
| parent D1 X2 prediction ("steering-lens agreement above shuffled on poles that pass §6.1", p 0.7) | quoted for comparison; this study predicts H_suff is not SUPPORTED | 0.7 |
| H_pred_agree, study label | NOT SHOWN (agree above disagree in point estimate, interval of R contains 1) | 0.55 |
| H_pred_conf, study label | NOT SHOWN (interval contains 0 but is wider than ±0.2 at n = 80) | 0.6 (SUPPORTED 0.15; REFUTED 0.25) |
| H_depth (Arm 2), study label | NOT SHOWN | 0.6 |
| G-pc, G-place, G-gen, G-known pass in every job | yes | 0.8 |
| G-judge0 and G-judge2 pass | yes | 0.75 |
| α = 0 Arm 2 on-label rate, every model | between 0.25 and 0.42 | 0.8 |

## 2026-10-26T03:58:48Z — PREDICTIONS AMENDMENT 2

Why: SPEC A16 redefined B1 (same re-explainer with against without the vocabulary lines), A17 widened the Liu held-out
α_c for G4 to {16, 32} and added Arad et al. 2025, whose early-layer input scores lower the H_depth (Arm 0)
probability from 0.55 to 0.45. Written before any GPU run, any judge call and any thresholds file; the two entries
above are unchanged, and this one is what the grid is scored against. §5.6 is unchanged since PREDICTIONS AMENDMENT.
Copied verbatim from the predicted column of `SPEC.md` §11 as amended.

| readout | predicted | probability |
|---|---|---|
| H_write (re-explained labels), study label | SUPPORTED | 0.5 (NOT SHOWN or ABOVE SHUFFLE, BELOW MARGIN 0.3; MIXED 0.15; REFUTED 0.05) |
| B1 leak, pooled (A16 definition) | SUPPORTED: labels written with the vocabulary lines agree more than labels written without them, L between 0.02 and 0.10 | 0.55 |
| Arm 0 absolute rates, every model, re-explained labels | A between 0.20 and 0.50; Sh and Fx between 0.05 and 0.25 | 0.6 |
| H_depth (Arm 0), study label | SUPPORTED (late above early; Geva et al. 2021, Gurnee et al. 2024); Arad et al. 2025's token-identity input score is highest early, so REFUTED is not unlikely | 0.45 (REFUTED or NOT SHOWN 0.45; MIXED 0.1) |
| H_ONE, pooled | NOT SHOWN (interval contains 0, wider than ±0.10) | 0.5 (EQUIVALENT 0.2; SUPPORTED 0.25; REFUTED 0.05) |
| fc3 accuracy, ONE, every model | above 1/3 with lo > 1/3, point between 0.40 and 0.60 | 0.6 |
| re-explained class | at least 80% of parent-ONE poles re-explained as ONE, every model | 0.5 |
| H_repair, pooled | REPAIR, NOT BELOW 0.5 | 0.35 (H_REPAIR 0.25; NOT SHOWN 0.25; REFUTED 0.15) |
| H_repair_ONE, pooled | NOT SHOWN | 0.65 |
| self-repair qualifying poles | fewer than half the measured poles qualify on odd contexts, each model | 0.6 |
| α_c (this study's guess) | ≥ 16 in every model | 0.6 |
| α_c held out from Liu 2026 Eq. 3, 5 and Table 3 (§5.3; A17) | Q4B 64; G4 16 or 32 | 0.4 (Q4B), 0.55 (G4) |
| Arm 1 SWINGS count | ≤ 2 of 7 (per pole: §5.6); most others UNRESOLVED rather than NO SWING | 0.6 |
| H_suff, study label | NOT SHOWN: on-label rate between 0.33 and 0.42 per model; at a true 0.40 the interval excludes 1/3 in about two thirds of runs (§7.4), so the label is NOT SHOWN or SUPPORTED by chance of the draw | 0.45 (SUPPORTED 0.3; ABOVE CHANCE, NOT ABOVE α = 0 0.1; EQUIVALENT TO CHANCE 0.1; REFUTED 0.05) |
| parent D1 X2 prediction ("steering-lens agreement above shuffled on poles that pass §6.1", p 0.7) | quoted for comparison; this study predicts H_suff is not SUPPORTED | 0.7 |
| H_pred_agree, study label | NOT SHOWN (agree above disagree in point estimate, interval of R contains 1) | 0.55 |
| H_pred_conf, study label | NOT SHOWN (interval contains 0 but is wider than ±0.2 at n = 80) | 0.6 (SUPPORTED 0.15; REFUTED 0.25) |
| H_depth (Arm 2), study label | NOT SHOWN | 0.6 |
| G-pc, G-place, G-gen, G-known pass in every job | yes | 0.8 |
| G-judge0 and G-judge2 pass | yes | 0.75 |
| α = 0 Arm 2 on-label rate, every model | between 0.25 and 0.42 | 0.8 |

## 2026-10-26T05:06:42Z — Offline gate, merge, freeze

- F3 merge: `git merge --no-ff neurons/rw-code` (f84fd1c0) at 144a5523; disjoint files; merged tree equals f84fd1c0's.
- F1 on the merged tree (scratchpad venv `nvenv`, no weights): `python -m pytest -q tests/test_neuron_rw.py` →
  `72 passed, 3 warnings in 91.05s (0:01:31)`; `python -m pytest -q tests/test_neuron_off_core.py` →
  `72 passed, 2 warnings in 260.83s (0:04:20)`; nine dry runs exit 0 with `NEURON_RW_DRYRUN_OK`;
  `neuron_rw_judge reexplain --dry-run` → `REEXPLAIN_VERIFIED` for Q4B, G4, O7 with hashes equal to the manifests;
  `neuron_rw_analysis tokcheck` → 79 of 80 (Q4B; L04N5165p prompt 7 fails) and 60 of 60 (G4) prefix records, no
  neutral prompt with a tokenizer BOS.
- F2: plans reproduced byte for byte at 4b28e2c3 (17 of 17); the merge touched no plan file.
- F4: PREDICTIONS ef011487, AMENDMENT a5adb20d, AMENDMENT 2 c3e38c12; no thresholds file in any commit.
- Tag `neuronrw-freeze-1` on the commit that adds this entry and the SPEC §13 freeze record. Next: R0 RE-EXPLAIN
  (director, SPEC §9.2 R0 and §9.5), then F5 and L1.

## 2026-10-26T05:37:24Z — F5 done; R0 RE-EXPLAIN stopped at 1,419 of 2,674 requests by the provider's spending limit

- Key: `infra/pg/settings/deepinfra_neuronrw_judge.json → key_env` = `NEURONS_API_KEY_1`, supplied as the parent did, by
  `set -a; . ~/.config/interp_research/keys.env; set +a` (SPEC §9.5). Not set in the shell; present in that file.
- Model check (§5.8): `anthropic/claude-sonnet-5-5` is listed by `GET https://api.deepinfra.com/v1/openai/models`
  (175 ids, 2026-10-26T05:09Z); listed price $2.00 / M input tokens, $10.00 / M output tokens. Every response so far
  reports that model.
- F5: `arm0_<M>.json` for Q4B, G4, O7 copied to `s3://pg-lineage-769063704696/results/neurons/rw/plans/1/`; sha256 equal to
  `plan/budget.json → plan_sha256` (91abd076…, 078efbf6…, 3caceda6…).
- Build: `neuron_rw_judge reexplain --dry-run` → `REEXPLAIN_VERIFIED` for Q4B (550 + 358), G4 (557 + 338), O7 (560 + 311);
  `build --step RX --out bank/rw/reexplain` wrote six request files whose file sha256 equal the manifests'
  `requests_sha256` (rx-Q4B 8f1af43b…, rxv-Q4B b1f53672…, rx-G4 146d122f…, rxv-G4 ec68ea3d…, rx-O7 c3bf776e…,
  rxv-O7 e751ccde…). 1,667 + 1,007 = 2,674 requests.
- Run (`neurons_llm run-many`, concurrency 8, `bank/rw/reexplain`):
  - run 1, 05:10:11Z–05:33:35Z: rx-Q4B 550/550, rxv-Q4B 358/358, rx-G4 461; then 8 requests in flight got no bytes for
    600 s (urlopen read timeout, last answer 05:23:01Z) and the run raised.
  - run 2 (resume, the client's retry path), 05:33:53Z–05:34:26Z: rx-G4 +50 (511/557); then HTTP 402 "inference
    prohibited, you have reached user-set limit" on 4 requests.
  - run 3, 05:35:38Z: HTTP 402 again on 2 requests, 0 answered. Stopped.
  - Logs: `bank/rw/reexplain/run_logs/rx_run{1,2,3}.log`.
- Answered 1,419 (rx-Q4B 550, rxv-Q4B 358, rx-G4 511); every one attempt 1, finish_reason stop, schema-valid
  (`validate_many`: 0 answer problems). Declined 0. Not yet answered 1,255: rx-G4 46, rxv-G4 338, rx-O7 560, rxv-O7 311.
  No request is dropped: a rerun resumes exactly these ids.
- Tokens and cost (usage files × listed price): 22,200,123 input, 490,241 output → $49.30 (rx-Q4B $19.00, rxv-Q4B
  $12.63, rx-G4 $17.67). Remaining 1,255 requests at the measured mean (15.6k in, 345 out) ≈ $44.
- Q4B collected (`collect --step RX --model Q4B --out bank/rw/reexplain`): `results/reexplain_Q4B.jsonl` 550 answered,
  0 declined; `results/reexplain_vocab_Q4B.jsonl` 358, 0 declined. Re-explained class against the parent's (rx):
  parent ONE → ONE 329, TWO-REL 23, UNREL 4, UNK 2 (329/358 = 0.919 of parent-ONE poles re-explained ONE); parent UNK →
  ONE 166, TWO-REL 16, UNREL 5, UNK 5. With-vocabulary variant (rxv), parent ONE → ONE 324, TWO-REL 27, UNREL 4, UNK 3.
- Banked: `bank/rw/reexplain/` (requests, responses, sidecars, usage, `calls.jsonl` for the two Q4B batches) synced to
  `s3://pg-lineage-769063704696/results/neurons/rw/reexplain/1/` (partial; the final sync after G4 and O7 replaces the
  rx-G4 files with new versions).
- Open: R0 cannot finish until the DeepInfra spending limit is raised (a user decision). SPEC §9.2 puts R0 before L1,
  so no GPU cell is launched. Next action once raised: rerun `run-many --batches rx-G4,rxv-G4,rx-O7,rxv-O7`, collect
  G4 and O7, commit, sync, then L1.

## 2026-10-26T09:23:38Z — R0 RE-EXPLAIN complete (2,674 of 2,674); stopped before L1 on the coordinator's instruction

- The DeepInfra limit was raised by $50. Resumed per the handoff, without-vocabulary batches first:
  run 4 `--batches rx-G4,rx-O7` 09:09:44Z–09:15:29Z (rx-G4 +46 → 557/557, rx-O7 560/560); run 5
  `--batches rxv-G4,rxv-O7` 09:16:03Z–09:22:02Z (rxv-G4 338/338, rxv-O7 311/311). Both exited 0; no 402, no timeout.
  The coordinator's later instruction not to run the rxv batches arrived after run 5 had finished, so they are answered.
- Every answer attempt 1, finish_reason stop, model `anthropic/claude-sonnet-5-5`; `validate_many` found 0 problems in
  all six batches, so no reject round was needed. Declined 0 in every batch (P12: 0% of any model's ONE poles
  without a re-explanation).
- Collected (`collect --step RX --model G4|O7 --out bank/rw/reexplain`): `results/reexplain_G4.jsonl` 557,
  `reexplain_vocab_G4.jsonl` 338, `reexplain_O7.jsonl` 560, `reexplain_vocab_O7.jsonl` 311; declined files empty.
  `bank/rw/reexplain/calls.jsonl` holds 2,674 ids, equal to the usage files' ids.
- Re-explained class against the parent's (rx). G4: parent ONE → ONE 306, TWO-REL 25, UNREL 5, UNK 2 (306/338 = 0.905);
  parent UNK → ONE 180, TWO-REL 23, UNREL 9, UNK 7. O7: parent ONE → ONE 292, TWO-REL 13, UNREL 5, UNK 1 (292/311 =
  0.939); parent UNK → ONE 213, TWO-REL 21, UNREL 6, UNK 9. With-vocabulary (rxv), parent ONE → ONE: G4 300/338,
  O7 287/311 (Q4B 324/358, entry 05:37:24Z).
- Cost of this resume (usage-file token counts; calls.jsonl carries none) at $2 / $10 per M: 19,709,584 input +
  431,470 output tokens = $43.73 (rx-G4 $1.64, rx-O7 $19.40, rxv-G4 $11.86, rxv-O7 $10.84). RE-EXPLAIN total
  41,909,707 input + 921,711 output = $93.04.
- Banked: `bank/rw/reexplain/` synced to `s3://pg-lineage-769063704696/results/neurons/rw/reexplain/1/`; every response,
  usage and calls file's sha256 equal on both sides.
- Open: the coordinator stopped the run here while the user decides whether to cut the judge-step scale. No GPU cell
  launched; next runbook step is §9.4 L1.

## 2026-10-26T09:27:15Z — L1 preflight launched

- Hold lifted by the coordinator ("user says finish"). R0 already complete (entry 09:23:38Z), so the runbook continues at
  §9.4 L1.
- `pre_q4b/1`: instance i-04eabec1d94728a7e, g6e.4xlarge (g6e.2xlarge tried first, no capacity), launch command issued
  09:24:58Z, returned 09:27:15Z; reaper `at(2026-10-26T10:22:13)`; `--budget-min 45`; prefix
  `results/neurons/rw/pre_q4b/1`, plan `results/neurons/rw/plans/1/arm0_Q4B.json`.
