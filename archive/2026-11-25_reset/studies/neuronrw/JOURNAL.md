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

## 2026-10-26T09:42:00Z — L1 preflight `pre_q4b/1` crashed in stage work (exit 1); every model gate passed; run stopped

Cell: i-04eabec1d94728a7e (g6e.4xlarge), RunInstances 09:27:13Z, job start 09:31:28Z, last metrics 09:34:36Z,
`STATUS exit=1` 09:34:53Z. metrics.json: `bank/rw/pre_q4b/1/out/metrics.json` (S3
`results/neurons/rw/pre_q4b/1/out/metrics.json`), status still "running" because the job raised before its last
write; code at pg_git_sha 0dd8d919 (code tree identical to the freeze; later commits touch only notes and results).

Gate readings (`out/controls.json`), each against SPEC §6:
- G-det: clean repeat max |Δlogit| 0.0 over 4,094 positions (pass); failing input (token 100 of window 1 changed) 21.04 (fails, as registered).
- G-ident (pole L00N160+, natural spans 0–1, P = 32, no BOS): α = 0 → 0.0 (pass); failing input α = 1 → 0.4375 (fails).
- G-place (L00N2622-, L01N2695-, L02N52- at α 1 and 32, 97 positions): cos median 0.9963–0.999996, ratio median
  0.99994–1.0037, inside [0.95, 1 + 1e-6] and [0.9, 1.1] (pass); failing input (MLP-input placement) cos median
  −0.435 to 0.121, ratio median 0.076–0.469 (each fails). Placement check: hook after `mlp`, no post-MLP norm (Qwen 3).
- G-gen (same poles, α 1 and 32, decode steps 1–3): cos 0.9937–0.999997, ratio 0.99974–1.0069 (pass); failing input
  (per-forward-index hook) cos 0, ratio 0 at every step (fails).
- G-known (L31N6653+, 100 contexts): median |a/a_banked − 1| = 0.0 (100 exact, 0 sign mismatches); own clean NLL mean
  1.3216137 vs banked 1.3216137 (Δ 0.0); own ΔNLL mean 0.3082006 vs 0.3082006 (Δ 0.0) — pass, exact match flagged as
  SPEC allows. Failing input (layer-0 MLP zeroed): clean NLL mean 4.6879, shift 3.366 nats ≥ 0.5 (fails, as registered).
  Known number reproduced.
- G-floor-dir: α = 0 → 0.0 (pass); failing input α = 32 → 9.375 (fails). G-floor-pos: real hook at α = 32, positions
  < P − 1 → 0.0 (pass); failing input start 0 → 23.44 (fails).
- G-pc (50 poles × 10 spans, 48,000 positions, α = 32): mean ΔNLL 0.5406 nats, 95% interval [0.335, 0.793], inside
  [0.05, 15] (pass); failing input α = 0 → 0.0 (fails).
- G-coh: not reached (computed after the repair forwards). G-proj and G-repair-fit: not computable (no repair file;
  the analysis gates need a complete cell).
- Throughput (metrics.json): forward 3,668 tokens/s, generation 17.17 rows/s (sweep), probe 21.10 rows/s, scoring
  16,169 tokens/s, Arm 1 mean prompt 41.0 tokens.

Crash (`bank/rw/pre_q4b/1/job.log.tail12k.txt`, the last 12 KB read once after the job ended):
`neuron_rw.py:829 firing_tokens: AssertionError: L00N4968+: 3 distinct firing tokens in 300 positions`. The job asserts
exactly 20 distinct decoded strings per `judge0_pc` pole; the plan carries only the first 300 top positions
(`make_plan.py:194`, `T[j][:300]`) while SPEC §5.1 says the top-1000. Scope, counted on the laptop from the banked harvest
arrays and tokenizer files (`bank/rw/checks/firing_scope.py`, output `firing_scope.out.txt`; it reproduces the job's 3 for L00N4968+): poles with fewer than
20 distinct strings in the plan's 300 positions — Q4B 7 of 100, G4 7, O7 2; in the harvest's full 1,000 — Q4B 3
(L00N4968+ 14, L03N8511+ 11, L33N1238+ 15), G4 2 (L01N5562+ 1, L29N4505+ 10), O7 0. Every Arm 0 cell would raise at the
same step, so a re-run cannot pass without a code or plan change, which this runner may not make. Not re-run.

Second defect found in the L3 sample check (`out/sweep/samples.jsonl`): `realized_cos` is the cosine with +w for every
dose, so negative doses bank ≈ −1.0 (α −1 … −32: −0.9974 … −0.999997) while positive doses bank 0.989–0.999995. The
analysis (`neuron_rw_analysis.cell_realized`, `d_star` path in §7.3) applies "median < 0.95 → instrument not shown to
fire" without the sign, so every −d* cell of Arm 1 would read INSTRUMENT NOT SHOWN TO FIRE. Arm 2 (positive doses only)
is not affected. G-place and G-gen test only α = 1 and 32, so no gate caught it.

Other L3 answers: prompts as the model saw them carry no BOS for Q4B (correct); sweep outputs are in format (580 rows,
128 new tokens unless EOS); the α = 0 and steered completions are fluent English at this pole; scored NLLs are the
model's own (G-known exact). Collapse inputs: not reached (G-coh).

Stop: the preflight did not pass L2 (`status: complete` required). Both defects need a dated amendment and a code
change by the director and code writer, then a fresh preflight at `results/neurons/rw/pre_q4b/2`.

## 2026-10-26T09:46:31Z — Post-freeze amendments A20 and A21 (SPEC §13, §14.2)

Director's decisions after preflight attempt 1 (`pre_q4b/1`, counted as attempt 1): A20 takes the G-judge0 firing
tokens from the top 1,000 positions, top 20 distinct strings by frequency with a floor of 10, replacing short poles
in a new frozen order (expected: one replacement, G4 L01N5562+); A21 computes `realized_cos` against the signed
intended vector and adds a wrong-sign failing input at α = −1. Both are instrument fixes found before any arm ran
and before any unblinding; no threshold moves. Next: plan regeneration as `plans/2` and the code change, then the
fresh preflight at `results/neurons/rw/pre_q4b/2`.

## 2026-10-26T10:12:40Z — A22 judge budget ($30); predictions marked underpowered before any judge call

- A20/A21 code `neurons/rw-code` 1b46ff2e merged into `neurons/rw` at 949e6f4d. F2 for `plans/2`:
  `nvenv/bin/python -I studies/neuronrw/plan/make_plan.py` reproduces 17 of 17 plan files byte for byte. Replacement:
  G4 L01N5562+ → L24N8171- (194 distinct), `shuf1` L28N2702+.
- A22 (SPEC §13, §14.2): judge steps J0, A0, J2, A2 capped at $30, stop rule at a projected $28; calls cut from 24,393
  to 6,908 (worst case). No judge call has been made; nothing is unblinded.
- Marks on the grid of PREDICTIONS AMENDMENT 2 (that entry is not edited; these marks are scored with it):
  - Underpowered at the A22 n: B1 pooled; H_depth (Arm 0); H_ONE pooled; H_suff (the NOT SHOWN band; EQUIVALENT TO
    CHANCE unreachable); H_pred_agree; H_pred_conf; H_depth (Arm 2).
  - Not measured under A22: fc3 accuracy, ONE, every model (Arm 0 fc3 is not run).
  - Keep power: H_write study label (for D_w ≥ 0.2); Arm 0 absolute rates; parent D1 X2 comparison (against an on-label
    rate ≥ 0.45); α = 0 Arm 2 on-label rate; G-judge0 and G-judge2 pass; G-pc, G-place, G-gen, G-known pass; every
    GPU-only row (self-repair, α_c, Liu α_c, Arm 1). The re-explained-class row was already observed in R0 (Q4B
    329/358, G4 306/338, O7 292/311 re-explained ONE).

## 2026-10-26T10:35:46Z — A22 code merged; A22 addendum

- `neurons/rw-code` d6b405c5 (A22: subsample, task lists, judged Arm 2 prompts, cost stop rule) merged into
  `neurons/rw` at 921586de. F2: `nvenv/bin/python -I studies/neuronrw/plan/make_plan.py` reproduces 17 of 17 plan files
  byte for byte.
- A22 addendum (SPEC §14.2): A0 retest seed `[20261025, model_index, 18]`; B1 room null from the re-explained set's
  `y_s1 − y_s2`; with-vocabulary and original-label rows report the yes-rate A only; A2 retest 288 (fc3 cells only)
  adopted over the frozen rule's 300. Judge steps run through `neuron_rw_judge run` (projection printed, refusal past
  $28). No judge call has been made.

## 2026-10-26T10:39:18Z — Restart after A20–A22: plans/2 on S3; F2 re-checked

- Branch at b2e7f702 (A20/A21 code merged 949e6f4d, A22 code merged 921586de). F2 rerun with
  `nvenv/bin/python -I studies/neuronrw/plan/make_plan.py`: 17 of 17 plan files byte-identical to the committed ones.
- The five plan files A20 changed against plans/1 (sha256; SPEC §14.2 A20 addendum lists the 949e6f4d values):
  `arm0_Q4B.json` 19e5c7810c7145f77fa9fa73c68b94fa14af7da056aa6ac10a8ae624416a1826;
  `arm0_G4.json` 54c1eecd76bb078f17279ab77c94c2d0fbd4882e67589220e0a55d74eed9e4ca;
  `arm0_O7.json` 5bcb87cfa42fb768e3119fb4fbe29d73960e4c30e3dac8a56c0dad71e16b8cd7;
  `judge_draws_G4.json` c819c3b0ef78e0fcb5cd828260b199c982b6a494e22ca29d66848ddafd6f1561 at 949e6f4d, now
  d4d416721af2c9b5f83978b99fab792ef9953bb8e38a52894690a21d858bff26 after A22 (d6b405c5);
  `budget.json` d506fe6d4c315db6808dce336cf62218b7b60e5c218303c508ebad394bf2f5f8 at 949e6f4d, now
  8bfb64c92bd75cd1aba6a49b1ec6431b5b5f9eceddd4209c3dbe0504b2cb62f6 after A22. A22 also changed
  `judge_draws_Q4B.json` (645ffef1…), `judge_draws_O7.json` (55554a5c…) and `judge_prompts.json` (9adc09ad…); the
  Arm 0 job plans are byte-identical to the A20 values.
- Uploaded the three job plans to a fresh `s3://pg-lineage-769063704696/results/neurons/rw/plans/2/` (prefix empty
  before; plans/1 untouched); S3 copies hash equal to the local files.

## 2026-10-26T10:41:44Z — L1 preflight attempt 2 launched

- `pre_q4b/2`: instance i-048d967ab24b75477, g6e.4xlarge (g6e.2xlarge tried first, no capacity), command issued
  10:39:26Z, returned 10:41:44Z; reaper `at(2026-10-26T11:36:42)`; `--budget-min 45`; plan
  `results/neurons/rw/plans/2/arm0_Q4B.json`.

## 2026-10-26T10:56:38Z — L1/L2 preflight attempt 2 (`pre_q4b/2`): all job gates green; G-repair-fit lands wrong; stopped before L4

Cell: i-048d967ab24b75477 (g6e.4xlarge), RunInstances 10:41:42Z, job start about 10:46Z, `status: complete` at
10:49:44Z, `STATUS exit=0`. metrics.json: `bank/rw/pre_q4b/2/out/metrics.json` (S3
`results/neurons/rw/pre_q4b/2/out/metrics.json`); pg_git_sha of the instance = the launch commit (5e6bcd15 tree, code
as merged at 921586de).

L3 sample check (opened before reading any gate number): `samples/steer.jsonl`, `samples/coherence_inputs.jsonl`,
`samples/repair.jsonl`, `arm0/repair/L04N5557m.json`, `sweep/samples.jsonl` one row per dose. Prompts as the model saw
them carry no BOS (Q4B, correct). Outputs in format (128 new tokens unless EOS). The scored NLL is the model's own
(G-known exact). Realized dose matches the intended one at every sweep dose, now including negative doses (A21:
`realized_cos` 0.9893–0.999995 over α ±1 … ±32; attempt 1 banked ≈ −1.0 for α < 0). Both collapse inputs are marked
collapsed (repeated top-1 token NLL 0.237 < L; random attested ids 13.55 > U).

Job gates (`out/controls.json`), every passing input passed and every registered failing input failed:
- G-det 0.0 over the clean repeat; failing input 21.04. G-ident (L00N160+) 0.0; failing input α = 1 → 0.4375.
- G-place at α = 1 and 32 on L00N2622-, L01N2695-, L02N52-: cos median 0.99633–0.999996, ratio median 0.99994–1.00366;
  MLP-input failing input cos −0.435 to 0.121, ratio 0.076–0.469 (each fails). New A21 entries at α = −1: real hook cos
  median 0.99636 / 0.99694 / 0.99670, ratio 1.0034 / 1.0013 / 1.0020 (pass); wrong-sign hook (adds −v) cos −0.9963 /
  −0.9969 / −0.9967 (each fails, reads "instrument not shown to fire").
- G-gen at α 1 and 32, decode steps 1–3: cos 0.9937–1.0, ratio 0.9997–1.0069; per-forward-index hook 0 at every step.
- G-known: median |a/a_banked − 1| = 0.0 (100 of 100 exact); own clean NLL mean 1.3216137015563436, own ΔNLL mean
  0.3082006178121082, both equal to the banked values (Δ 0.0) — the known number reproduces exactly again. Layer-0
  failing input shift 3.366 nats (≥ 0.5, fails as registered).
- G-floor-dir 0.0; failing input α = 32 → 9.375. G-floor-pos 0.0; failing input start 0 → 23.44.
- G-pc (α = 32, 50 poles, 48,000 positions): 0.5406 nats, [0.335, 0.793] inside [0.05, 15]; α = 0 failing input 0.0.
- G-coh (sweep band, 50 calibration / 50 test α = 0 rows): L 0.7835, U 4.9974 (U from natural spans; α = 0 p97.5
  2.022); repeated-token and random-token inputs collapsed; natural test spans 0.934 coherent (≥ 0.90); α = 0 test half
  0.900 coherent (≥ 0.90, at the line).
- A20 firing tokens: 100 rows, each `n_distinct` equal to the plan's, every `n_distinct` ≥ 10 (smallest 11, 14, 15:
  L03N8511+, L00N4968+, L33N1238+), token lists 11–20 long, 1,000 ranks read; no Q4B replacement.

Analysis gates on the preflight bank (`neuron_rw_analysis gates0 --bank bank/rw/pre_q4b/2/out --results-dir
bank/rw/pre_q4b/2/analysis`; scratch output, not `results/`):
- G-proj: 20 of 20 top-10 lists equal the harvest's (share 1.0), median relative score error 6.6e-7 (pass); failing
  input (bottom 10) share 0.0 (fails).
- G-repair-fit on the 3 smoke poles: identity max |Δlogit| 0.0, a and clean NLL exact on all three.
  - L04N5165-: manual path median 3.2e-5, p95 0.0050 (pass); failing input (manual path on the residual entering layer
    34) median |Δ| 0.203 nats — does NOT exceed 0.5, so the registered failing input passes.
  - L04N5557-: manual median 0.0211 (> 0.01), p95 0.0697 (> 0.05) → pole fails the gate; failing input 1.623 (fails).
  - L05N471-: manual median 4.0e-4, p95 0.0411 (pass); failing input 0.096 — does NOT exceed 0.5.
  - Model-level: 1 of 3 poles out (33% > the 30% line) and the failing input did not fail on 2 of 3 poles. Under the
    frozen analysis (`repair_compute`), either condition cancels the model's repair labels.

Decision: SPEC §6 requires each gate's registered failing input to fail on preflight data (G-repair-fit is listed among
the gates whose inputs run in `pre_q4b`), and the runner's rule is to stop when a gate's input lands wrong. The job
gates are green, but G-repair-fit's failing input passed on 2 of 3 poles. Stopped before L4 for the director's call:
proceed as frozen (Q4B and G4 repair labels likely read CANCELLED; the failing input's layer is fixed in the job, so a
later change of it would need the repair forwards re-run) or amend before the Arm 0 cells. Nothing else blocks L4.

L3b (from this preflight; `bank/rw/pre_q4b/2/analysis/budget_min.json`): fixed 0.142 h (load 53.2 s, RMS 10.7 s, gates
87.0 s, + 0.1 h); rates forward 6,027 tokens/s, generation 16.54 rows/s, scoring 15,940 tokens/s (O7 × 0.56); projected
Arm 0 hours Q4B 1.419, G4 1.779, O7 0.276 → `--budget-min` Q4B 111, G4 139, O7 60. Arm 1 probe 20.33 rows/s, Arm 1 mean
prompt 41.0 tokens.

## 2026-10-26T11:12:21Z — Post-freeze amendment A23 (SPEC §13, §14.2)

Director's decision after preflight attempt 2 (`pre_q4b/2`, counted as attempt 2; every job gate passed, G-known exact,
G-pc 0.541 [0.335, 0.793], A21 α = −1 entries pass and their wrong-sign inputs fail, firing tokens 11–20). A23 fixes
G-repair-fit: the fit compares the manual path computed in the model's dtype (`clean_nll_manual_model_dtype`) with the
model's NLL, limits unchanged, frozen fp32 reading printed beside it, failing input a wrong final-norm epsilon; and the
fit's other failing input reads the residual at layer n_layers // 2 and must shift NLL by more than 0.5 nats on every
pole at `pre_q4b/3`. Found before any arm ran and before any unblinding; no hypothesis threshold moves. Code not merged
here (the runner merges it). Next: the code pass, then preflight attempt 3 at `results/neurons/rw/pre_q4b/3`.

## 2026-10-26T11:26:39Z — A23 code merged; plans unchanged; preflight attempt 3 next

- `git merge --no-ff neurons/rw-code` (c95206fc, A23 code) at 06442199; the merged code tree equals c95206fc's.
- `tests/test_neuron_rw.py` on the merged tree (nvenv): 92 passed.
- F2 with `nvenv/bin/python -I studies/neuronrw/plan/make_plan.py`: 17 of 17 plan files byte-identical. The three Arm 0
  plans are byte-identical to `plans/2` on S3 (19e5c781…, 54c1eecd…, 5bcb87cf…), so no new plan upload; Arm 1 plans
  go to `plans/3` and Arm 2 plans to `plans/4` as SPEC A20 says.

## 2026-10-26T11:28:04Z — L1 preflight attempt 3 launched

- `pre_q4b/3`: instance i-0371d8098d3386111, g6e.2xlarge, command issued 11:26:47Z, returned 11:28:04Z; reaper
  `at(2026-10-26T12:23:02)`; `--budget-min 45`; plan `results/neurons/rw/plans/2/arm0_Q4B.json`; code at 14f0d0bb.

## 2026-10-26T11:40:00Z — L2/L3/L3b: preflight attempt 3 (`pre_q4b/3`) green on every gate; Arm 0 next

Cell: i-0371d8098d3386111 (g6e.2xlarge), RunInstances 11:28:02Z, `status: complete` 11:35:28Z, `STATUS exit=0`;
pg_git_sha 14f0d0bb. metrics.json: `bank/rw/pre_q4b/3/out/metrics.json` (S3 `results/neurons/rw/pre_q4b/3/out/metrics.json`).

L3 sample check (before the numbers): `samples/steer.jsonl` prompt as seen `'Here is some text:\n'`, no BOS (Q4B,
correct), top-5 next tokens banked (`The` 0.085, `` `` `` 0.046, …); sweep rows in format; `realized_cos` 0.9878–0.999996 for
α < 0 and 0.9858–0.999996 for α > 0 (240 rows each, A21 sign fix holds); collapse inputs collapsed; repair files carry
the A23 fields. Every output that does not depend on the A23 code (sweep samples, projections, firing tokens, natural
spans, steer samples, coherence inputs, RMS) is byte-identical to attempt 2 (run on g6e.4xlarge).

Job gates, each passing input passing and each registered failing input failing (values identical to attempt 2):
G-det 0.0 (21.04); G-ident 0.0 (α = 1: 0.4375); G-place α 1 and 32 cos median 0.99633–0.999996, ratio 0.99994–1.00366
(MLP-input placement −0.435 to 0.121); α = −1 real hook cos 0.99636 / 0.99694 / 0.99670, wrong-sign hook −0.9963 /
−0.9969 / −0.9967; G-gen cos 0.9937–1.0, ratio 0.9997–1.0069 (per-forward-index hook 0); G-known median |a/a_banked − 1|
0.0 (100/100 exact), own clean NLL mean 1.3216137015563436 and own ΔNLL mean 0.3082006178121082, both Δ 0.0 from the
banked values (known number reproduced exactly a third time), layer-0 failing input shift 3.366 nats; G-floor-dir 0.0
(9.375); G-floor-pos 0.0 (23.44); G-pc 0.5406 [0.335, 0.793] (α = 0: 0.0); G-coh L 0.7835, U 4.9974, natural test 0.934,
α = 0 test half 0.900, both collapse inputs collapsed. A20 firing tokens: 100/100 counts equal the plan's, smallest 11,
lists 11–20 long.

Analysis gates (`gates0 --bank bank/rw/pre_q4b/3/out --results-dir bank/rw/pre_q4b/3/analysis`, scratch output):
- G-proj 20/20 equal, median relative error 6.6e-7 (pass); bottom-10 failing input share 0.0 (fails).
- G-repair-fit as amended by A23, per pole (L04N5165-, L04N5557-, L05N471-): identity 0.0, a and clean NLL exact;
  model-dtype manual path against the model's NLL median 0.0 / p95 0.0 on all three (pass; limits 0.01 / 0.05);
  wrong-epsilon failing input median / p95 0.0108 / 0.210, 0.542 / 1.008, 0.186 / 1.256 (each exceeds a limit, fails as
  registered); early-layer failing input at layer 18 (n_layers // 2) shifts 13.53, 7.86, 11.46 nats (each > 0.5, fails as
  registered). 0 of 3 out. Frozen fp32 reading beside it: medians 3.2e-5, 0.0211, 4.0e-4, p95 0.0050, 0.0697, 0.0411 —
  L04N5557- out (1 of 3, 33%); error / (1 − p) median 0.032, 0.034, 0.038.

L3b (`bank/rw/pre_q4b/3/analysis/budget_min.json`): fixed 0.136 h; forward 6,225 tokens/s, generation 16.59 rows/s,
scoring 15,812 tokens/s (O7 × 0.56); projected Arm 0 hours Q4B 1.374, G4 1.723, O7 0.268 → `--budget-min` Q4B 108, G4 135,
O7 60. Spent so far about 0.75 instance-hours (three preflights). Arm 0 launch order: Q4B and G4 together (two
instances), O7 when one finishes.

## 2026-10-26T11:50:30Z — L4 Arm 0 launches

- 11:37:42Z first `arm0_q4b/1` launch: no capacity for g6e.2xlarge or g6e.4xlarge in any AZ (InsufficientInstanceCapacity);
  nothing created. Retried every 5 min (P2 allows 2 h).
- `arm0_q4b/1`: instance i-03e300d15a7bc3154, g6e.4xlarge, launched 11:49:44Z (try 2); reaper `at(2026-10-26T13:47:42)`;
  `--budget-min 108`; plan `plans/2/arm0_Q4B.json`.
- `arm0_g4/1`: launch started 11:50Z with the same retry rule (`--budget-min 135`); O7 waits for a free slot (two
  instances of this study at most).
- `arm0_g4/1`: instance i-03658137aa0e4f225, g6e.4xlarge, launched 11:51:45Z (try 1); reaper `at(2026-10-26T14:16:44)`;
  `--budget-min 135`; plan `plans/2/arm0_G4.json`.

## 2026-10-26T12:50:00Z — Arm 0 Q4B complete; L5 for Q4B; O7 launched

- `arm0_q4b/1` (i-03e300d15a7bc3154): `status: complete` 12:35:09Z, `STATUS exit=0`; terminated by 12:41:42Z; reaper
  removed with `pg kill`. Banked at `bank/rw/arm0_q4b/1/` (job.log not copied).
- Job gates as in the preflight (same values: G-det 0.0 / 21.04, G-ident 0.0 / 0.4375, G-place incl. α = −1, G-gen,
  G-known exact 1.3216137015563436 / 0.3082006178121082, G-floor 0.0 / 9.375 and 0.0 / 23.44, G-pc 0.541 [0.335, 0.793]);
  G-coh pass (L 0.444, U 4.997; natural test 0.934, α = 0 test half 0.96; both collapse inputs collapsed). A23 early-layer
  shift (layer 18) > 0.5 on all 156 repair poles (smallest 5.71 nats).
- `gates0`: G-proj 453 of 454 top-10 lists equal (share 0.9978 ≥ 0.99), median error 6.0e-7, pass; failing input 0.0.
  G-repair-fit (A23): 0 of 156 out, wrong-epsilon and early-layer failing inputs fail on every pole; frozen fp32 reading
  would put 128 of 156 out (82%). `results/gates0_Q4B.json`.
- `dose_scale`: α_c(Q4B) = 64 (collapsed share at most 0.085 at α = −32 and 0.03 at +32; no positive dose up to 32
  reaches 0.5). Liu's held-out prediction (64) lands; α* recomputed from the sweep layers' mean_norm / RMS (48.14) =
  65.9. Arm 1 grid ±64, ±32, ±16, ±8, 0; Arm 2 doses {2, 4, 32}, d_p = 32. G-coh of the sweep passed (no stamp).
- `replacement`: firing counts L11N5238+ 20, L27N2924- 17, L08N3398- 14, L16N9243+ 0, L29N34+ 5, L35N1881- 1, L04N5165+ 2
  → "dropped: no candidate fires on at least 15 of 20 prompts" (P9). Q4B Arm 1 keeps three pairs.
- `arm0_o7/1`: instance i-0e7a49acab8cb02ab, g6e.2xlarge, launched 12:43:25Z; reaper `at(2026-10-26T13:53:23)`;
  `--budget-min 60`; `--no-weights`, `--revision stage1-step1413814`.

## 2026-10-26T13:20:00Z — Arm 0: G4 complete with G-coh and G-proj landing wrong; O7 aborted on G-known; stopped before J0

`arm0_g4/1` (i-03658137aa0e4f225, g6e.4xlarge, launched 11:51:44Z): `status: complete` 12:53:51Z, `STATUS exit=0`
12:54:06Z; banked at `bank/rw/arm0_g4/1/`; reaper removed. metrics.json `bank/rw/arm0_g4/1/out/metrics.json`.
- Model gates pass, every registered failing input fails: G-det 0.0 (12.05); G-ident 0.0 (α = 1: 6.06); G-place α 1 and
  32 cos ≥ 0.9992, ratio 0.9998–1.0007, MLP-input placement fails (cos −0.168 to 0.039); α = −1 real hook 0.9992–0.9995,
  wrong-sign −0.999; reported down_proj-output placement (the saturating location) ratio 12.98 / 12.66 / 5.44 at α = 1
  and 1.00 / 0.97 / 0.23 at α = 32; G-gen cos ≥ 0.9991; G-known exact (100/100 a; own clean NLL 2.855343296620995, own
  ΔNLL 2.5111956053151516, Δ 0.0 from banked 2.8553 / 2.5112; layer-0 failing input shift 1.132 nats); G-floor-dir 0.0
  (22.26); G-floor-pos 0.0 (31.16); G-pc 12.318 nats [10.70, 14.14] inside [0.05, 15] (α = 0: 0.0).
- **G-coh fails** (sweep band L 0.2155, U 4.5945): the repeated-token failing input has NLL 0.555 ≥ L, so it is not
  marked collapsed; natural test spans 0.887 coherent (< 0.90). Random-token input collapsed; α = 0 test half 0.94.
  Frozen branch (§5.2, P8): the sweep's coherent-only readouts for G4 are cancelled, α_c is still written and stamped
  "coherence gate not shown to work" beside every G4 Arm 1 and Arm 2 label (§13 reading 2). The run continues under P8.
- `gates0`: **G-proj fails**: 383 of 435 full-vocabulary top-10 lists equal the harvest's in order (share 0.880 < 0.99);
  median relative score error 2.8e-4 (≤ 1e-3, passes); failing input share 0.0 (fails as registered). Of the 52
  mismatches, 41 are order swaps among near-tied tokens and 11 swap a token at the 10th/11th boundary; our scores sit a
  median 0.027% above the banked ones (p5 −0.013%, p95 +0.065%), a precision difference in the gain or unembedding path.
  Frozen cancelled branch: "Arm 0 labels cancelled" for G4. G-repair-fit (A23): 0 of 201 out, both failing inputs fail
  on every pole (early-layer shift at layer 17 ≥ 3.79 nats); frozen fp32 reading 128 of 201 out. `results/gates0_G4.json`.
- `dose_scale`: α_c(G4) = 64, stamped "coherence gate not shown to work". Collapsed share 0.42 (α −32), 0.425 (−16),
  0.14 (−8), 0.39 (+16), 0.40 (+32), at most 0.025 for |α| ≤ 4; no positive dose reaches 0.5. Liu's held-out {16, 32}
  does not land; α* recomputed 14.8 (mean_norm / RMS 47.9). Arm 1 grid ±64 … 0; Arm 2 doses {2, 4, 32}, d_p 32.
- Expected next failure: G-pc's pass condition has a 15-nat ceiling and its dose in the Arm 1 and Arm 2 jobs is α_c = 64;
  G4 already gives 12.3 nats [10.7, 14.1] at α = 32, so the G4 Arm 1 and Arm 2 jobs are likely to abort on G-pc's
  ceiling (P1, then the twice-failed stop).

`arm0_o7/1` (i-0e7a49acab8cb02ab, g6e.2xlarge, launched 12:43:23Z): **`status: aborted_gate`**, `STATUS exit=1`
12:50:15Z; banked at `bank/rw/arm0_o7/1/`; reaper removed. metrics.json `bank/rw/arm0_o7/1/out/metrics.json`.
- G-known's readings pass (a median relative error 0.0043 ≤ 0.03, 0 exact, 0 sign mismatches; 120,000-target NLL mean
  2.6753136 vs 2.6753720, Δ 5.8e-5 ≤ 0.005), but its registered failing input (layer-0 MLP output zeroed) moves the
  120,000-target mean by only 0.114 nats (< 0.5), so the failing input passes and the gate fails. Every other gate
  passes with its failing input failing: G-det 0.0 (24.94), G-ident 0.0 (0.719), G-place (α 1, 32, −1; cos ≥ 0.9954),
  G-gen, G-floor-dir 0.0 (20.31), G-floor-pos 0.0 (21.03), G-pc 0.199 [0.176, 0.222].
- P1 re-run at `arm0_o7/2` on g6e.2xlarge: three launch tries (12:58, 13:04, 13:11Z) found no g6e.2xlarge capacity in
  any AZ; the retry loop was stopped at 13:13Z with nothing created (`arm0_o7/2` empty). The failing input is a
  property of OLMo 3's layer 0 on fixed weights and corpus, so the re-run would read 0.114 again; under the runner's rule
  a second failure stops the run.

L5 done for Q4B and G4: `make_plan.py` rerun rewrote `arm1_Q4B.json` (e406cfa4…, three pairs, TeX slot dropped) and
`arm1_G4.json` (f50c8f87…, three pairs), both α_c 64, grid ±64, ±32, ±16, ±8, 0, pc / place / floor dose 64, and
`budget.json` (ae318a6e…); uploaded to a fresh `s3://pg-lineage-769063704696/results/neurons/rw/plans/3/`.

Instance-hours (launch to STATUS plus shutdown, upper bounds): pre_q4b/1 0.24, pre_q4b/2 0.25, pre_q4b/3 0.23,
arm0_q4b/1 0.87, arm0_g4/1 1.14, arm0_o7/1 0.22; total about 2.95. Judge spend $0.

Stopped before L6 (J0): three gate outcomes need the director — G4 G-proj (G4 Arm 0 labels cancelled as frozen), O7
G-known failing input without room (O7 out of Arm 0 after a second failure, or an amendment), and the expected G4 G-pc
ceiling at α = 64. `pg audit` clean at 13:13Z.

## 2026-10-26T13:18:19Z — Post-freeze amendment A24 (SPEC §13, §14.2)

Director's decision after the Arm 0 cells, before any judge call and any unblinding; no hypothesis threshold moves.
(1) G-proj matches at 9-of-10 top-10 overlap, order ignored, numeric gate primary, neighbouring-column failing input,
frozen exact-order share printed beside (G4 0.880 under the frozen reading). (2) G-known's failing input zeroes the MLP
outputs of layers 0 through n_layers // 4; O7 Arm 0 re-runs as attempt 2 at `arm0_o7/3`, g6e.4xlarge allowed when
g6e.2xlarge has no capacity. (3) When G-coh fails for a model, the running α_c is the largest sweep dose whose
positive-control ΔNLL is below 15 nats (G4: 32); the frozen α_c (G4: 64) is the one Liu's prediction is judged on
(missed). Runner rule: a model whose Arm 0 cell fails twice leaves Arms 1 and 2; the run stops only if Q4B leaves.
Code not merged here.

## 2026-10-26T13:45:00Z — A24 merged; G-proj recomputed; dose scale with the A24 fallback; Arm 1 plans to plans/4

- `git merge --no-ff neurons/rw-code` (98e5d695, A24 code) at a900ed6b; merged code tree equals 98e5d695;
  `tests/test_neuron_rw.py` 97 passed.
- gates0 recomputed with the A24 analysis (the pre-A24 files kept as `results/gates0_{Q4B,G4}_preA24.json`):
  - Q4B: numeric median error 6.0e-7 (pass); 9-of-10 overlap share 1.0 (453 lists at 10, 1 at 9) → G-proj pass;
    frozen exact-order share 0.9978 (pass). Failing input (bank made before A24, so the next audited pole of another
    neuron stands in for the neighbouring column, labelled so): share 0.0, median overlap 0 (fails as registered).
  - G4: numeric 2.8e-4 (pass); overlap share 1.0 (424 at 10, 11 at 9) → G-proj pass under A24; frozen exact-order share
    0.880 (frozen reading: Arm 0 labels cancelled). Failing input share 0.0 (fails). G4's Arm 0 labels carry both.
  - G-repair-fit unchanged: 0/156 and 0/201 out; frozen fp32 reading 128/156 and 128/201 out.
- `dose_scale` recomputed with the A24 code for both models (pre-A24 files moved to `results/dose_scale_{Q4B,G4}_preA24.json`,
  because `missed` reads the new `alpha_c_frozen` field): Q4B α_c 64 = frozen 64, Liu "lands"; G4 running α_c 32 (A24
  fallback: G-pc 12.318 nats at dose 32 below the 15-nat ceiling), frozen α_c 64, Liu "missed (64 against 16 or 32)",
  stamp "coherence gate not shown to work". G4 Arm 1 grid ±32, ±16, ±8, ±4, 0; Arm 2 doses {2, 4, 16}, d_p 16.
- `make_plan.py` rerun: `arm1_Q4B.json` unchanged (e406cfa4…), `arm1_G4.json` b41e0648adf50e52bc2b61c3a8cf66060c6d95f7e2e7389839a6d02ffcc2b5d4
  (pc, place, floor dose 32), `budget.json` 1a7f5c11…; `dose_scale_Q4B.json` aed0129d…, `dose_scale_G4.json` 95323c89….
  Uploaded `arm1_Q4B.json` and `arm1_G4.json` to a fresh `s3://pg-lineage-769063704696/results/neurons/rw/plans/4/`.
- O7 Arm 0 attempt 2 launching at `arm0_o7/3` (g6e.2xlarge, g6e.4xlarge allowed; A24).

## 2026-10-26T13:47:00Z — J0 (Q4B judge preflight) done; G-judge0 passes

- Model check: `anthropic/claude-sonnet-5-5` listed (175 ids). `neuron_rw_judge build --step J0 --model Q4B --bank
  bank/rw/arm0_q4b/1/out`: 140 requests (20 items × yn_true, yn_shuf1, yn_shuf2, yn_fixed, fc3; 20 pc_true + 20 pc_shuf),
  0 skipped; first request inspected (token list as JSON strings, label text only, no pole id; a scan for `L\d+N\d+`
  over all 140 finds none). `run --step J0` (not budget-gated): 140 answered, 0 declined; `collect` →
  `results/judge_j0-Q4B.jsonl` (sha256 dc16c83c…).
- Cost from usage: 95,498 input + 4,081 output tokens = $0.232 (682 in / 29 out per call). Judge spend so far $0.232.
- `judge0 --model Q4B` → `results/j0_gates_Q4B.json`: G-judge0 PASS — firing-token lists against their re-explained
  labels yes-rate 1.00 (20; floor 0.60); shuffled-label yes-rate in J0 0.025 (ceiling 0.50); registered failing input
  (firing tokens against shuf1 labels) yes-rate 0.10 (< 0.60, fails as registered). A20 split: 10–12 distinct tokens
  1/1 yes, 13–20 19/19 yes; no "floor too low" note. Preflight answers are excluded from the readouts.
- 13:51:08Z: `arm0_o7/3` (O7 Arm 0 attempt 2, A24) launched on i-0cb264e2a01a552a5, g6e.4xlarge (no g6e.2xlarge on try 1 at
  13:44Z or try 2), reaper `at(2026-10-26T15:01:06)`, `--budget-min 60`, plan `plans/2/arm0_O7.json`, code a900ed6b+.

## 2026-10-26T14:00:00Z — A0 for Q4B and G4 answered; freeze0 written; H_write room check cannot fail; unblind0 held

- A0 Q4B: `build` projection spent $0.232 + step $1.33 (880 calls at J0's mean yn cost $0.00151) + rest of study $26.04
  < $28 → run. 880 answered, 0 declined (a0-yn 550, a0-yn-vocab 100, a0-yn-orig 100, a0-pc 100, a0-retest 30).
- A0 G4: projection spent $1.530 + step $1.33 < $28 → run. 880 answered, 0 declined. Collected to
  `results/judge_a0-*-{Q4B,G4}.jsonl` (committed 1632fa5d). Only counts were read.
- `freeze0` (control rows only) → `results/thresholds_arm0_{Q4B,G4}.json`:
  - δ_w: Q4B 0.03, G4 0.05. G-judge0 (A0, 50 poles): Q4B pc_true 0.94, shuffle 0.0067, pc_shuf 0.02 → PASS; G4 1.00,
    0.013, 0.04 → PASS.
  - G-retest: yn_true kappa 1.0 (15 items) on both models, derangement input −0.15 / −0.07 (fails as registered) → pass;
    yn_shuf1 retest has one category only (all "no"), kappa null → "judge unreliable (kappa None)" for that task's
    stamp (the code stamps Arm 0 labels from the yn_true retest).
  - Room (§7.5): H_write Q4B R-null 0.0215, R-pass 1.00, R-equiv 0.9965; G4 0.018, 1.00, 0.9765. **Registered failing
    input (R-pass at n = 5) does not fail on either model** (Q4B 1.00, G4 0.95), so both read "room check cannot fail"
    and the frozen rule makes H_write's supported label NOT READABLE. Cause, read from `null_values`: the shuffled-label
    yes-rate is near 0 (Q4B 0.0067, G4 0.013), so almost every null value y_s1 − y_s2 is 0 and the planted +0.15 gives a
    near-constant sample that clears the interval even at n = 5. Same stamp on H_depth (Q4B), H_ONE_model (Q4B, G4; Q4B
    also "rule fires on the null" 0.149, "no room for equivalence"), B1_model (both). G4 H_depth: "underpowered for a
    direction" (R-pass 0.77), "no room for equivalence".
- Decision: the thresholds files are committed (freeze before unblind holds), but unblind0 is held. Unblinding is
  irreversible; any change to the room check's failing input has to be made before the labels are seen, so this goes
  to the director first. O7 Arm 0 attempt 2 is running.

## 2026-10-26T14:12:00Z — O7 Arm 0 attempt 2 green on its gates; A0 O7 answered; freeze0 O7; all three H_write room checks cannot fail; stopped before unblind0

`arm0_o7/3` (i-0cb264e2a01a552a5, g6e.4xlarge, launched 13:51:06Z): `status: complete` 14:03:18Z, `STATUS exit=0`
14:03:49Z, terminated by 14:10Z, reaper removed. metrics.json `bank/rw/arm0_o7/3/out/metrics.json`.
- Model gates pass with every registered failing input failing: G-det 0.0 (24.94); G-ident 0.0 (0.719); G-place α 1,
  32, −1 cos ≥ 0.9954 (MLP-input and wrong-sign inputs fail); G-gen pass; G-known: activation median relative error
  0.0043 (≤ 0.03), 120,000-target NLL 2.6753136 against 2.6753720 (Δ 5.8e-5 ≤ 0.005), **amended failing input (MLPs of
  layers 0..8 zeroed) shifts 2.321 nats (> 0.5, fails as registered)**; layer-0-only reading 0.114 nats, reported, not
  inside the tolerance; G-floor-dir 0.0 (20.31); G-floor-pos 0.0 (21.03); G-pc 0.199 [0.176, 0.222].
- **G-coh fails** on O7: the repeated-token input's NLL 0.252 ≥ L 0.126 (not flagged); random-token input collapsed;
  natural test 0.922, α = 0 test half 0.98. A24 (3) fallback applies.
- `gates0`: G-proj 411/411 at 10-of-10 overlap, numeric 7.4e-7, frozen exact-order 1.0; failing input (neighbouring
  column, banked by the A24 job) share 0.0 → pass. No repair poles for O7.
- `dose_scale`: running α_c(O7) = 32 (A24 fallback; G-pc 0.199 nats at 32), frozen α_c 64 (collapsed share ≤ 0.05 at
  every dose); stamp "coherence gate not shown to work"; no Liu prediction for O7. Arm 2 doses {2, 4, 16}, d_p 16.
- A0 O7: projection spent $2.82 + step $1.33 < $28 → run; 880 answered, 0 declined; collected (committed 8b816035).
- `freeze0` O7: δ_w 0.10; shuffle yes-rate 0.065, fixed 0.05; G-judge0 PASS (pc_true 0.88, shuffle 0.057, pc_shuf
  0.04); G-retest yn_true κ 1.0, yn_shuf1 κ 1.0 (derangements 0.17 / −0.07 fail). Room: H_write R-null 0.0275, R-pass
  0.9945, R-equiv 0.4845, **n = 5 failing input R-pass 0.8255 — does not fail → "room check cannot fail"**, plus "no room
  for equivalence"; H_ONE_model and B1_model also "rule fires on the null" (0.2785, 0.136); H_depth underpowered (0.608).

So on all three models the frozen §7.5 failing input for H_write (R-pass at n = 5) does not fail (Q4B 1.00, G4 0.95,
O7 0.83), and under the frozen rule the supported H_write label would print NOT READABLE on every model. The cause is
the low shuffled-label yes-rate (0.005, 0.015, 0.065): the null values y_s1 − y_s2 are almost all 0, so a planted
+0.15 gives a near-constant sample. Thresholds files for all three models are committed; unblind0 is held for the
director, because a change to the room check is only clean before the labels are read.

Judge spend so far: 2,780 calls, 1,814,829 input + 50,683 output tokens = $4.14 (J0 $0.23, A0 3 × 880). Instance-hours
about 3.2 (preflights 0.72, arm0_q4b 0.87, arm0_g4 1.14, arm0_o7/1 0.22, arm0_o7/3 0.32).

## 2026-10-26T14:14:50Z — Post-freeze amendment A25 (SPEC §13, §14.2)

Director's decision after freeze0 and before unblind0; nothing unblinded, no true-label yes-rate seen; δ_w and the
H_write rule unchanged. The §7.5 Arm 0 room check planted a constant +0.15 on nulls that are almost all 0 (shuffled
yes-rates 0.005 / 0.015 / 0.065), so its n = 5 failing input read 1.00 / 0.95 / 0.83 and could not fail. A25 plants
Bernoulli true-label answers at `p_sh + E (1 − p_sh)` instead, keeps the frozen reading beside it, and adds a +0.0-plant
failing input. Next: `freeze0` re-run with the amended check (frozen files kept as `*_preA25`), then `unblind0` once.

## 2026-10-26T14:35:00Z — A25 merged; freeze0 re-run with the Bernoulli plant (before unblind0)

- `git merge --no-ff neurons/rw-code` (44c6f474, A25 code) at c6b944cb; code equals 44c6f474; tests 99 passed. The frozen
  thresholds files are kept as `results/thresholds_arm0_{Q4B,G4,O7}_preA25.json` (2bb926d3). `freeze0` re-run; δ_w
  unchanged (0.03 / 0.05 / 0.10). No true-label answer was read.
- Room checks, amended (Bernoulli plant) | n = 5 amended R-pass (must be < 0.80) | +0.0 plant at n = 5 / full n | frozen
  constant-plant R-pass at n = 5:
  - Q4B H_write: R-null 0.000, R-pass 0.999, R-equiv 1.000 | 0.0255 | 0.000 / 0.000 | 1.00 → readable, no stamp.
  - Q4B H_depth: 0.000, 0.787, 0.958 | 0.0545 | 0.000 / 0.000 | 1.00 → "underpowered for a direction".
  - Q4B H_ONE_model: 0.009, 0.880, 0.9305 | 0.0375 | 0.000 / 0.009 | 1.00 → readable.
  - Q4B B1_model: 0.000, 0.9355, 0.865 | 0.0095 | 0.000 / 0.000 | 1.00 → readable.
  - G4 H_write: 0.001, 0.9945, 0.999 | 0.0285 | 0.000 / 0.001 | 0.95 → readable.
  - G4 H_depth: 0.0035, 0.5995, 0.775 | 0.0705 | 0.0005 / 0.0035 | 0.70 → "underpowered for a direction".
  - G4 H_ONE_model: 0.0435, 0.8475, 0.7435 | 0.0435 | 0.000 / 0.0435 | 0.91 → readable.
  - G4 B1_model: 0.012, 0.857, 0.4545 | 0.012 | 0.000 / 0.012 | 0.95 → "no room for equivalence".
  - O7 H_write: 0.001, 0.8195, 0.773 | 0.043 | 0.002 / 0.001 | 0.83 → readable.
  - O7 H_depth: 0.3905, 0.913, 0.0455 | 0.256 | **0.0965** / 0.3905 | 0.48 → +0.0 plant fires above 5% at n = 5 and
    "rule fires on the null": the supported and EQUIVALENT labels of O7 H_depth cannot be read (stamped).
  - O7 H_ONE_model: 0.0155, 0.356, 0.023 | 0.0725 | 0.0155 / 0.0155 | 0.83 → "underpowered for a direction", "no room
    for equivalence".
  - O7 B1_model: 0.0215, 0.538, 0.0025 | 0.027 | 0.001 / 0.0215 | 0.83 → "underpowered", "no room for equivalence".
- The amended n = 5 R-pass is below 0.80 on every row of every model, so A25's "frozen stamp stands" condition does
  not apply anywhere. The frozen constant-plant readings are banked beside the amended ones and carried by the labels.

## 2026-10-26T14:45:00Z — unblind0 (once per model), study0, repair

Arm 0 absolute rates (re-explained labels, A22 subsample of 150 items, 100 ONE; 95% intervals):
- Q4B: A 0.180 [0.110, 0.260], Sh 0.005 [0.000, 0.015], Fx 0.020 [0.000, 0.050]; D_w 0.175 [0.105, 0.250], D_f 0.160
  [0.090, 0.240], δ_w 0.03 → **H_WRITE**, interval above the margin [R-pass 1.00, R-equiv 1.00; frozen constant plant
  R-pass 1.00, n = 5 1.00, cannot fail].
- G4: A 0.200 [0.120, 0.280], Sh 0.015 [0.000, 0.035], Fx 0.010 [0.000, 0.030]; D_w 0.185 [0.110, 0.265], D_f 0.190
  [0.110, 0.270], δ_w 0.05 → **H_WRITE**, interval above the margin [R-pass 0.99, R-equiv 1.00; frozen 1.00, n = 5 0.95,
  cannot fail]. G-proj: amended (A24) pass, frozen exact-order 0.880 fails — under the frozen G-proj reading every G4
  Arm 0 label reads CANCELLED ("G-proj failed").
- O7: A 0.190 [0.120, 0.270], Sh 0.065 [0.030, 0.105], Fx 0.050 [0.010, 0.100]; D_w 0.125 [0.035, 0.215], D_f 0.140
  [0.060, 0.220], δ_w 0.10 → **H_WRITE**, interval crosses the margin δ_w 0.10 [R-pass 0.82, R-equiv 0.77; frozen 0.99,
  n = 5 0.83, cannot fail].
- H_depth (Arm 0, D_w tercile 2 − tercile 0): Q4B 0.344 [0.173, 0.522] SUPPORTED (underpowered for a direction, R-pass
  0.79); G4 0.076 [−0.114, 0.266] NOT SHOWN (underpowered, R-pass 0.60); O7 0.217 [−0.003, 0.442] NOT SHOWN (room check:
  zero plant fires above 5% at n = 5, rule fires on the null, no room for equivalence).
- H_ONE per model: Q4B 0.020 [−0.110, 0.150], G4 0.090 [−0.040, 0.230], O7 0.040 [−0.120, 0.200], all NOT SHOWN.
- B1 per model: Q4B 0.020 [−0.020, 0.060], G4 0.020 [0.000, 0.050], O7 0.000 [−0.050, 0.050], all NOT SHOWN.
- fc3: NOT MEASURED (A22).
- `study0` (`results/study_arm0.json`; 3 counted models): H_write **H_WRITE** (study label, SUPPORTED); H_depth MIXED;
  H_ONE pooled NOT SHOWN [R-pass 0.98, R-equiv 0.97]; B1 pooled **EQUIVALENT** (inside ±0.05) [R-pass 0.99, R-equiv 0.90;
  frozen constant plant n = 5 0.92, cannot fail].
- `repair` (A23 fit: 0 poles out; frozen fp32 fit reading beside):
  - Q4B: 16 of 156 poles qualify on odd contexts (5 with D_p ≤ 0); M_r 3.94 [0.265, ∞) → CANCELLED (underpowered, 16 <
    20); label if not cancelled NOT SHOWN. Frozen fit reading: 128 of 156 out → CANCELLED (82% out; 2 qualifying).
  - G4: 15 of 201 qualify (2 with D_p ≤ 0); M_r 0.725 [0.196, 3.04] → CANCELLED (underpowered); if not cancelled NOT
    SHOWN. Frozen fit: 128 of 201 out (64%) → CANCELLED.
  - Pooled: H_repair and H_repair_ONE CANCELLED (both models cancelled; 0 qualifying pairs).

## 2026-10-26T14:50:00Z — L7 budget; L8 Arm 1 launches

- `budget --spent-hours 3.3` with each arm's measured rates (`results/budget_1.json`): projected arm1_Q4B 0.312 h,
  arm1_G4 0.337, arm2_Q4B 0.479, arm2_G4 0.529, arm2_O7 0.553; spent + projected 5.51 h ≤ 11.0 → decision "run", no
  ladder step. `--budget-min` 60 for every cell (floor).
- Correction (14:41Z): several entry headings written this session carry estimated clock times rather than the time of
  writing; SPEC A24/A25 cite them, so they are left as written. Actual write times (commit times): "11:40:00Z" entry
  11:37:30Z; "12:50:00Z" 12:43:48Z; "13:20:00Z" 13:12:35Z; "13:45:00Z" 13:44:12Z; "13:47:00Z" 13:46:03Z; "14:00:00Z"
  13:54:41Z; "14:12:00Z" 14:10:39Z; "14:35:00Z" 14:28:22Z; "14:45:00Z" 14:30:16Z; "14:50:00Z" 14:30:36Z. Later headings
  use the clock at writing.
- 14:33Z Arm 1 launches: no g6e.2xlarge or g6e.4xlarge capacity (try 1 for both cells); 14:38Z the Q4B retry failed
  uploading the code tarball to S3 (`S3UploadFailedError … IncompleteBody`), nothing created; relaunching.

## 2026-10-26T14:49:00Z — Arm 1 cells launched

- `arm1_q4b/1`: i-0623b96ca094a7ebd, g6e.4xlarge, launched 14:43:28Z; reaper `at(2026-10-26T15:53:27)`; `--budget-min 60`;
  plan `plans/4/arm1_Q4B.json`; `--rms` `arm0_q4b/1/out/arm0/rms.json`.
- `arm1_g4/1`: i-0f43b67a0a7dd5744, g6e.4xlarge, launched 14:48:26Z (try 3); reaper `at(2026-10-26T15:58:25)`;
  `--budget-min 60`; plan `plans/4/arm1_G4.json` (running α_c 32); `--rms` `arm0_g4/1/out/arm0/rms.json`.

## 2026-10-26T14:53:00Z — L9 Arm 2 draw; plans/5

- `make_plan.py` rerun (it now finds the dose scales, `results/judge_a0-yn-<M>.jsonl` and the re-explanations): writes
  `arm2_{Q4B,G4,O7}.json` and the roles `arm2` blocks; Arm 1 plans unchanged.
  - Q4B: population 94 (A22 subsample ONE items with a yn_true answer, minus sweep, Arm 1 and TeX poles); 80 ONE drawn
    (agree-0 1, agree-1 4, agree-2 13, disagree-0 22, disagree-1 22, disagree-2 18; agree strata short, the shortfall
    passed in stratum order), 40 UNK controls; truth letters 40/40/40; doses {2, 4, 32}, d_p 32; pc 64; place/floor 32.
  - G4: population 100; agree 4 / 10 / 6, disagree 20 / 20 / 20; 40 UNK; doses {2, 4, 16}, d_p 16 (running α_c 32).
  - O7: population 96; agree 5 / 7 / 6, disagree 21 / 21 / 20; 40 UNK; doses {2, 4, 16}, d_p 16 (running α_c 32).
- sha256: `arm2_Q4B.json` e9efd66391953a55c480a5214e784b56de7f46308aa6632c0616321ec5d4b7a2, `arm2_G4.json`
  4a27c30da5080fe7f868d62450d967fa4a5e5a039e39abf2cbd041ff5f28747c, `arm2_O7.json`
  4397fe64fdfaaf16048a89660ccd0b68aeeda6dcfe389049b6f99025fd77b8fa; roles 78d2740c… / 3ba4130e… / cce16a63…; budget 151ac66f….
  Uploaded the three Arm 2 plans to a fresh `s3://pg-lineage-769063704696/results/neurons/rw/plans/5/`.

## 2026-10-26T15:21:00Z — Arm 1: Q4B aborted on G-known (ΔNLL 0.0034 > 0.002); G4 complete with G-coh failing; stopped before the next step

`arm1_q4b/1` (i-0623b96ca094a7ebd, g6e.4xlarge, 14:43:28Z): **`status: aborted_gate`**, `STATUS exit=1` 14:49:09Z;
banked `bank/rw/arm1_q4b/1/`; terminated, reaper removed. metrics.json `bank/rw/arm1_q4b/1/out/metrics.json`.
- G-known on the plan's first 20 known contexts (L31N6653+): activations median relative error 0.0 (19 of 20 exact, max
  0.0044; pass); own clean NLL mean 1.4825952 vs banked 1.4817735 (Δ 0.00082 ≤ 0.002, pass); **own ΔNLL mean 0.6278234
  vs banked 0.6311797 (Δ 0.00336 > 0.002, fails)**. A24 failing input (layers 0..9 zeroed) shift 15.41 nats (fails as
  registered); layer-0-only 3.65. Every other gate passes with its failing input failing: G-det 0.0 (21.04), G-ident 0.0
  (0.375), G-place α 1, 64, −1 cos ≥ 0.9963, G-gen pass, G-floor-dir 0.0 (11.34), G-floor-pos 0.0 (23.44 → 16.25 at 64),
  G-pc at α_c 64: 1.712 nats [1.339, 2.129].
- Reading of the cause (code, not changed): `neuron_rw.py:by_window` forwards each known window only up to the last of
  the contexts given. Arm 0 passes 100 contexts and reproduced every banked value exactly three times; Arms 1 and 2 pass
  the first 20, so windows that held later contexts are forwarded shorter, and the bf16 numbers at the same positions
  move (19/20 activations still exact, ΔNLL off by 0.0034 nats on average). G4 Arm 1 on the same rule read Δ 3.5e-7, so
  the shift depends on which windows get shortened. The Q4B Arm 2 plan carries the same 20 contexts, so a Q4B Arm 2 cell
  is expected to read the same value; a P1 re-run of Q4B Arm 1 on g6e.2xlarge is expected to read it again.
`arm1_g4/1` (i-0f43b67a0a7dd5744, g6e.4xlarge, 14:48:26Z): `status: complete` 15:12:35Z, `STATUS exit=0` 15:12:56Z;
10,200 samples in 120 generate calls; banked `bank/rw/arm1_g4/1/`; terminated, reaper removed.
- Model gates pass with every failing input failing: G-det 0.0 (12.05); G-ident 0.0 (6.69); G-place α 1, 32, −1
  cos ≥ 0.9992; G-gen pass; G-known activations exact (20/20), clean NLL 3.4486424 and ΔNLL 3.0154911 within 3.5e-7 of
  banked, A24 failing input shift 4.84 nats; G-floor-dir 0.0 (40.84); G-floor-pos 0.0 (20.78); G-pc at running α_c 32:
  12.318 nats [10.70, 14.14] (below the 15-nat ceiling, as A24 expected). RMS re-check passed.
- **G-coh fails** again (Arm 1 band from 300 calibration α = 0 rows: L 0.064, U 4.595): repeated-token input NLL 0.298 not
  flagged; natural test spans 0.887 < 0.90; random-token input collapsed; α = 0 test half 0.98. Frozen branch (§5.2,
  P8): G4's Arm 1 coherent-only readouts are cancelled ("coherence gate not shown to work"); the all-sample curves are
  exploratory. The run continues under P8.
- Instance-hours added: arm1_q4b/1 about 0.15, arm1_g4/1 about 0.51; total about 4.0. Judge spend $4.14.

Stopped before the next step (P1 re-run of Q4B Arm 1, Arm 2 launches) because a gate landed wrong: under P1 a second
Q4B Arm 1 failure takes Q4B out of Arm 1, and the same G-known reading is expected in the Q4B Arm 2 cell.

## 2026-10-26T15:23:05Z — Post-freeze amendment A26 (SPEC §13, §14.2)

Director's decision after Arm 0 was unblinded and before any Arm 1 or Arm 2 label was frozen or unblinded; no
hypothesis threshold moves. G-known in every stage now runs on exactly the Arm 0 known-context windows (all 100
contexts, loaded from the Arm 0 plan), tolerance 0.002 and the A24 failing input unchanged, the truncated-window reading
printed beside. `arm1_q4b` re-runs as attempt 2 at `arm1_q4b/2` under the amended gate; `arm1_g4/1` stands (its gate
passed; its job predates A26). If the full-window G-known still misses 0.002 at `arm1_q4b/2`, Q4B leaves Arm 1 under P1.

## 2026-10-26T15:35:15Z — A26 merged; Q4B Arm 1 attempt 2 and Arm 2 cells next

- `git merge --no-ff neurons/rw-code` (2549029f, A26 code) at 413e3c0b; code equals 2549029f; tests 100 passed.
- Launch plan: `arm1_q4b/2` (P1 re-run under A26, `--known-plan plans/2/arm0_Q4B.json`) and `arm2_g4/1` first, then
  `arm2_q4b/1` and `arm2_o7/1` as slots free (two instances at most); every Arm 2 cell with `--known-plan` = its
  model's Arm 0 plan (plans/2), `--rms` from its Arm 0 bank, `--budget-min 60`.

## 2026-10-26T15:46:00Z — Q4B Arm 1 attempt 2 launched; G4 Arm 2 launch withdrawn after the G4 Arm 1 sample check

- `arm1_q4b/2`: i-07260b818ef1f037a, g6e.4xlarge, launched 15:45:27Z (try 2; try 1 at 15:38Z no capacity); reaper
  `at(2026-10-26T16:55:26)`; `--known-plan plans/2/arm0_Q4B.json`, plan `plans/4/arm1_Q4B.json`, `--rms` arm0_q4b/1.
- L11 sample check of `arm1_g4/1` (`samples/steer.jsonl`, k = 0 of prompt 0 per pole and dose), before freeze1: at the
  running α_c = ±32 the continuations of all six poles are mostly not text (React pair: "-_-, -_\n_-, along__0 …",
  "in\n in\n in …", "contain a be data … no be"; SQL pair: "ARE ARE ARE ARE …", "customerinterestexpBESah…"; import pair:
  "{\n {\n \n …", "the term the\n, only the simple, explain, and to, …"), and ±16 is largely degraded too (repetition loops,
  mixed scripts). The Arm 0 sweep shows the same for G4 at ±32 and +16 (Norwegian/Swedish function-word strings, "I am
  I am …") and for O7 at ±32 (". . . .", "Here is some text:\nHere is some text: …" repeated); Q4B at ±32 is fluent text.
  The Arm 1 band flags few of these as collapsed (G4 +32 collapse 0.00–1.00 by pole, −32 0.04–0.80) because its floor
  L = 0.064 does not catch repetition (the G-coh failure already recorded).
- This is the observation A24 (3) names as showing its fallback too loose ("the sample check finds the ±α_c
  continuations mostly not text"), for G4, with the same reading for O7's fallback α_c. freeze1/unblind1 for G4 and the
  G4 and O7 Arm 2 cells (whose doses {2, 4, 16} and pc dose 32 come from the fallback) are held for the director. The
  `arm2_g4/1` launch loop was stopped during its 5-minute wait after one no-capacity try; nothing was created.
- `arm2_q4b/1` (Q4B's Arm 2 does not depend on the A24 fallback): i-066ce6eccb0cf4430, g6e.4xlarge, launched 15:48:20Z;
  reaper `at(2026-10-26T16:58:19)`; plan `plans/5/arm2_Q4B.json`, `--known-plan plans/2/arm0_Q4B.json`, `--budget-min 60`.

## 2026-10-26T16:23:00Z — Q4B Arm 1 attempt 2 and Q4B Arm 2 complete; G-coh lands wrong in both; stopped before freeze1/unblind1 and J2

`arm1_q4b/2` (i-07260b818ef1f037a, 15:45:27Z): `status: complete` 16:08:23Z, `STATUS exit=0` 16:08:59Z; 10,200 samples;
banked `bank/rw/arm1_q4b/2/`; reaper removed.
- Model gates pass, every registered failing input fails: G-det 0.0 (21.04); G-ident 0.0 (0.375); G-place α 1, 64, −1
  cos ≥ 0.9963; G-gen pass; **G-known (A26, full Arm 0 windows): 100/100 activations exact, own clean NLL
  1.3216137015563436 and own ΔNLL 0.3082006178121082, both Δ 0.0** — the truncated-window reading printed beside reads
  1.4825952 / 0.6278234 (Δ 0.00082 / 0.00336, as attempt 1); A24 failing input 16.12 nats (layer-0-only 3.37);
  G-floor-dir 0.0 (11.34); G-floor-pos 0.0 (16.25); G-pc at α_c 64: 1.712 nats [1.339, 2.129].
- **G-coh fails** (Arm 1 band from 300 calibration α = 0 rows: L 0.077, U 4.997): the repeated-token failing input
  (neutral prompt 0 + "cj" × 96, the attested top-1 of plan.poles[0] L11N5238+) has NLL 1.339 inside the band, so it is
  not flagged; natural test 0.934 and α = 0 test half 0.947 pass; random input collapsed. The floor is set by Arm 1's α = 0
  code continuations, whose NLL is very low, so a repeated-token string cannot fall under it. Frozen branch (§5.2, P8):
  Q4B's Arm 1 coherent-only readouts are cancelled, all-sample curves exploratory.
- Sample check at ±32 / ±64: SQL and HTML pairs read as text at every dose; the Angular pair degrades at ±64 (digit and
  "unun…" strings) and partly at +32.
`arm2_q4b/1` (i-066ce6eccb0cf4430, 15:48:20Z): `status: complete` 16:15:33Z, `STATUS exit=0` 16:15:57Z; 18,450 samples in
155 generate calls; banked `bank/rw/arm2_q4b/1/`; reaper removed.
- Model gates pass, failing inputs fail: G-det 0.0 (21.04); G-ident 0.0 (0.375); G-place α 1, 32, −1; G-gen; G-known exact
  (A26); G-floor-dir 0.0 (10.28); G-floor-pos 0.0 (8.73); G-pc 1.712 [1.339, 2.129] at 64.
- Job G-coh (preview band from Arm 2's own 25 calibration α = 0 rows; L 0.514, U 4.997): both collapse inputs flagged;
  natural 0.934, α = 0 test half 0.92 pass; **label-prompted continuations 0.745 coherent (< 0.90)**. The decisive Arm 2
  band pools the sweep's and Arm 2's α = 0 rows (§13 reading 1) and is computed by freeze2.
- Sample check (prompt 0, k = 0): α 2, 4 fluent; α 32 mostly fluent, one pole's text turns to a code-like string.
Instance-hours added: arm1_q4b/2 about 0.46, arm2_q4b/1 about 0.54; total about 5.0. Judge spend $4.14. `pg audit` clean.

Open for the director: (1) A24 (3)'s own "too loose" observation fired for G4 (and the same reading for O7): at the
fallback α_c 32 the continuations are mostly not text; G4 freeze1/unblind1 and the G4 and O7 Arm 2 cells are held.
(2) The repeated-token failing input of G-coh does not fail in either Arm 1 cell (Q4B 1.339, G4 0.298 against floors
0.077 and 0.064), so both models' Arm 1 coherent-only readouts are cancelled under the frozen branch. (3) Q4B Arm 2's
preview band fails the label-prompted passing input (0.745); the decisive band is freeze2's. Nothing in Arm 1 or Arm 2
is frozen or unblinded.

## 2026-10-26T16:25:52Z — Post-freeze amendment A27 (SPEC §13, §14.2)

Director's decision before any Arm 1 or Arm 2 freeze or unblinding; no hypothesis threshold moves. No change to the
coherence instrument mid-run: Arm 1 coherent-only readouts are CANCELLED on every model under P8, all-sample curves
exploratory. G4 and O7 have no validated dose scale (A24's fallback refuted by its own check): their Arm 2 cells run at
{2, 4, 16} for banking, every label exploratory and stamped, excluded from the H_suff study verdict, which is decided on
Q4B alone (d_p 32). If G-coh fails at freeze2, the A2 judge runs on all samples of that model with the stamp. Cost so
far about 5.0 instance-hours, judge $4.14, under the A22 $28 rule.

## 2026-10-26T16:46:42Z — A27 merged; G4 and O7 Arm 2 launching

- `git merge --no-ff neurons/rw-code` (38d73978, A27 code) at d7971e69. G4 and O7 Arm 2 cells launch
  from plans/5 (A24 doses {2, 4, 16}; their labels exploratory under A27 (2)).

## 2026-10-26T16:45:00Z — freeze1 and unblind1 (Q4B arm1_q4b/2, G4 arm1_g4/1): every Arm 1 label CANCELLED under P8; curves exploratory

- freeze1 (control rows only): G-coh false on both. d*: Q4B 64 for all three pairs; G4 16, 16, 8. Room (A18 plant 0.30):
  Q4B SQL R-pass 0.9985 but 2-prompt failing input 1.00 → "room check cannot fail"; Q4B Angular 0.001 and HTML 0.2885 →
  "underpowered for a swing"; G4 React 1.00 (failing input 0.0985, fails) → no stamp; G4 import 0.968 → "NO SWING cannot
  be read"; G4 SQL 0.0 → underpowered. Thresholds committed (7a296e55) before unblind1.
- unblind1: every target reads **CANCELLED (coherence gate not shown to work)** (P8, A27 (1)); G4 labels also carry
  "exploratory: dose scale not validated … running α_c 32 (A24), frozen α_c 64 (A27)". Readings the labels would carry
  if not cancelled (coherent samples, ±d*):
  - Q4B SQL FOREIGN KEY L11N5238+ (control L11N4144+, d 0.61; fires 20/20): S_t +0.086, S_c −0.010, paired S_t − S_c
    0.096 [0.020, 0.193] → UNRESOLVED.
  - Q4B Angular L27N2924- (L27N7674+, d 0.06; 17/20): S_t +0.124, S_c −0.273, paired 0.397 [0.228, 0.577] → UNRESOLVED
    (S_t below the 0.20 threshold).
  - Q4B HTML title L08N3398- (L08N9674-, d 1.43, poor control match; 14/20): S_t +0.315, S_c −0.075, paired 0.390 [0.193,
    0.604] → SWINGS (underpowered for a swing, R-pass 0.29).
  - G4 React useEffect L07N10202- (L07N5834-, d 0.46; 12/20): S_t −0.240, S_c +0.229, paired −0.469 [−0.761, −0.205]
    → SWINGS (negative).
  - G4 Python import L06N599+ (L06N8972-, d 0.45; 16/20): S_t +0.230, S_c +0.450, paired −0.220 [−0.395, −0.030] →
    UNRESOLVED.
  - G4 SQL REFERENCES L08N7823+ (L08N6441+, d 0.43; 13/20): S_t +0.029, S_c −0.626, paired 0.655 [0.506, 0.794] → UNRESOLVED.
- All-sample presence curves R(α) (exploratory, stamped; 200 samples per point):
  - Q4B SQL target −64 0.895 · −32 0.955 · 0 0.965 · +32 0.975 · +64 0.965; control −64 0.925 · 0 0.965 · +64 0.915.
  - Q4B Angular target −64 0.090 · −32 0.375 · −16 0.730 · 0 0.875 · +16 0.885 · +32 0.830 · +64 0.210; control −64 0.425
    · −32 0.830 · 0 0.875 · +32 0.605 · +64 0.150.
  - Q4B HTML target −64 0.510 · −32 0.670 · 0 0.765 · +32 0.805 · +64 0.830; control −64 0.680 · 0 0.765 · +64 0.605.
  - G4 React useEffect target −32 0.000 · −16 0.260 · −8 0.530 · −4 0.705 · 0 0.810 · +4 0.655 · +8 0.520 · +16 0.020 ·
    +32 0.000; control −16 0.120 · −8 0.630 · 0 0.810 · +8 0.610 · +16 0.365 · +32 0.040.
  - G4 import target −32 0.000 · −16 0.410 · 0 0.985 · +16 0.640 · +32 0.145; control −16 0.270 · 0 0.985 · +16 0.720 ·
    +32 0.350.
  - G4 SQL target −8 0.075 · −4 0.840 · 0 0.975 · +4 0.900 · +8 0.095 · +16 0.025; control −8 0.805 · 0 0.975 · +8 0.190 ·
    +16 0.000.
  Collapsed share by the Arm 1 band ≤ 0.055 everywhere on Q4B; on G4 up to 0.255 / 0.69 (React pair, −32), 0.80 / 0.32
  (import control ±32), 1.00 (SQL control +32).

## 2026-10-26T16:55:47Z — J2 (Q4B judge preflight) done; G-judge2 lands as registered; Q4B Arm 2 G-coh (pooled band) fails on the label-prompted input

- Q4B Arm 2 G-coh on the decisive band (sweep + Arm 2 α = 0 rows pooled, 75 / 75; L 0.370, U 4.997): repeated-token
  (0.274) and random (13.55) inputs collapsed; natural test 0.934 and α = 0 test half 0.987 pass; **label-prompted
  continuations 0.880 coherent (< 0.90) → G-coh fails**. A27 (3) applies: the A2 judge for Q4B runs on all samples
  without the coherence filter and its labels carry the stamp. A27 (4)'s condition (natural spans or α = 0 test half below
  0.90) does not hold, so H_suff stays decided on Q4B, stamped.
- `build --step J2 --model Q4B`: 120 requests (100 fc3_alpha0, 20 fc3_label_prompt; 10 texts each; no coherence
  filter); first request inspected, no pole id in any request. Projection spent $4.14 + step $0.64 < $28 → run; 120
  answered, 0 declined; `results/judge_j2-Q4B.jsonl` (7ea9bb61…). Cost $0.858 (316,580 in / 22,463 out; 2,638 / 187 per call).
- G-judge2 on J2 (frozen rule, computed from the collected answers): label-prompted on-label rate 20/20 = 1.00 (floor
  0.60, pass); α = 0 on-label rate 32/100 = 0.32 (ceiling 0.50, pass); registered failing input (α = 0 continuations of
  the same poles) 0.32 < 0.60 (fails as registered). α = 0 letter shares A 0.38, B 0.32, C 0.30 (within 1/3 ± 0.1).
  Preflight answers stay out of the readouts. Judge spend $4.99.

## 2026-10-26T17:16:36Z — A2 Q4B, freeze2 Q4B, unblind2 Q4B

- A2 Q4B: projection spent $4.99 + step $9.55 (1,336 calls at J2's mean $0.00715) < $28 → run. Answered 1,336
  (a2-fc3 1,000, a2-guess 240, a2-retest 96), 0 declined, unfiltered (A27 (3)). Judge spend now $13.83 (4,236 calls).
- freeze2 Q4B (control rows only): G-coh fails (label-prompted 0.880, as above); G-judge2 PASS — label-prompted on-label
  1.00 (40 poles; floor 0.60), α = 0 on-label 0.396 (ceiling 0.50), failing input (α = 0 rate of the same poles) 0.3125
  (< 0.60, fails as registered); α = 0 letter shares A 0.40, B 0.24, C 0.36 (B3 letters within 1/3 ± 0.1: true); G-retest
  fc3_alpha0 κ 0.94 (25), fc3_steer κ 0.86 (71), derangements 0.03 / −0.09 (fail as registered). Room: H_suff R-null
  0.023, R-pass 0.95, R-equiv 0.00 (n = 5 failing input 0.229, fails) → "no room for equivalence".
- unblind2 Q4B (d_p 32; 80 of 80 ONE poles contribute; G-n 56 needed):
  - **H_suff: SUPPORTED** — o(d_p) 0.531 [0.425, 0.637] above 1/3; paired o(d_p) − o(0) 0.188 [0.056, 0.325] above 0
    [R-pass 0.95; no room for equivalence] [coherence gate not shown to work]. Frozen coherent-only reading beside (cells
    whose shown samples all lie in the band, 75 poles): o(d_p) 0.487 [0.380, 0.600], paired 0.140 [0.007, 0.280] → would
    read SUPPORTED; frozen label CANCELLED under P8.
  - On-label rate per dose: α 0 0.344 [0.262, 0.431]; α 2 0.338 [0.250, 0.425]; α 4 0.394 [0.306, 0.475]; α 32 0.531
    [0.425, 0.637].
  - H_pred_agree: R 1.518 [1.000, 2.217], difference 0.246 [−0.000, 0.475] → NOT SHOWN (underpowered).
  - H_pred_conf: Spearman −0.033 [−0.249, 0.192] → NOT SHOWN (no room for equivalence).
  - H_depth (Arm 2): 0.069 [−0.195, 0.334] → NOT SHOWN (rule fires on the null, underpowered).
  - Secondary: ONE − matched UNK at d_p 0.000 [−0.200, 0.188] (40 pairs); by explainer Opus 0.491 [0.379, 0.603] (58),
    Sonnet 0.636 [0.455, 0.818] (22).

## 2026-10-26T17:50:09Z — G4 and O7 Arm 2 banked; A2 G4 answered; freeze2/unblind2 G4 (exploratory); A2 O7 refused by the $28 stop rule

- `arm2_o7/1` (i-0ec4b56bb8a9aface, g6e.2xlarge, launched 16:47:23Z): complete, `STATUS exit=0` 17:19:17Z, 18,450 samples;
  model gates pass with failing inputs failing (G-det 0.0 / 24.94; G-ident 0.0 / 0.50; G-known 120k NLL Δ 5.8e-5, A24 input
  2.32 nats; G-floor 0.0 / 4.36 and 0.0 / 14.23; G-pc 0.199 at 32); job G-coh fails (repeated-token NLL 1.510 not flagged;
  natural 0.922, α = 0 1.00, label-prompted 0.978 pass). Banked `bank/rw/arm2_o7/1/`; reaper removed.
- `arm2_g4/1` (i-0f79c4e824803b6e2, g6e.4xlarge, launched 16:56:39Z): complete, `STATUS exit=0` 17:29:02Z, 18,450
  samples; model gates pass (G-known exact 2.8553433 / 2.5111956 on the Arm 0 windows, A24 input 6.21 nats; G-pc 12.318 at
  32); job G-coh fails (repeated-token 0.324 not flagged; natural 0.887). Banked; reaper removed. `pg audit` clean 17:50Z.
- A2 G4: projection spent $13.83 + $9.55 < $28 → run; 1,336 calls; one guess (`judge:a2-guess-G4:000042`) came back
  empty with finish_reason content_filter three times → declined after 3 attempts (neurons_llm rule; counted).
  `collect` had already written and logged `a2-fc3-G4` before the decline loop, so its results file was rebuilt from the
  same answers without re-logging (sha256 0ee6442b… identical); guess and retest collected (f9dd475f…, 04fce36c…).
- freeze2 G4: G-coh fails; G-judge2 PASS (label-prompted 1.00, α = 0 0.375, failing input 0.225); letters A 0.33, B 0.31,
  C 0.36; G-retest κ 0.81 / 0.88. unblind2 G4 (every label exploratory under A27 (2), stamped): H_suff o(d_p 16) 0.525
  [0.419, 0.631], paired vs α = 0 0.281 [0.138, 0.419] → SUPPORTED (exploratory); per dose α 0 0.244 [0.175, 0.319], α 2
  0.463 [0.375, 0.550], α 4 0.500 [0.406, 0.594], α 16 0.525; H_pred_agree R 1.846 [1.279, 2.681] → AGREE ABOVE DISAGREE,
  BELOW 2× (underpowered); H_pred_conf ρ −0.067 [−0.286, 0.154] NOT SHOWN; H_depth 0.122 [−0.158, 0.389] NOT SHOWN.
  Frozen coherent-only reading beside: H_suff CANCELLED: NO COHERENT DOSE (47 of 80 ONE poles contributing), o(d_p) 0.489
  [0.351, 0.628].
- **A2 O7 refused**: `build --step A2 --model O7` printed spent $22.50 + projected $9.55 (1,336 calls at J2's mean
  $0.00715) = $32.05 > $28 → "A22 stop rule: A2 refused". No O7 A2 request was written or sent. Judge spend $22.50
  (5,574 calls; 8,811,505 input + 487,214 output tokens).
- Instance-hours added: arm2_o7/1 about 0.6, arm2_g4/1 about 0.64; total about 6.2.
- Not run yet, pending the director: A2 O7, freeze2/unblind2 O7, `missed`, `study2` (study2 writes a file that cannot be
  rewritten, so it waits for the O7 decision).

## 2026-10-26T18:13:36Z — O7 Arm 2 not judged; missed predictions; study2; bank sync verified; run closed

- O7 Arm 2: **not judged: A22 stop rule ($22.50 spent, $9.55 projected, stop at $28)** — the coordinator's decision; no
  smaller O7 A2. Samples banked at `s3://pg-lineage-769063704696/results/neurons/rw/arm2_o7/1/` (18,450 rows); the exact
  commands that would judge them later are in the handoff. A row saying so is appended to `results/grid.md`.
- `missed` → `results/missed_predictions.md`: 11 of 18 predictions missed (all six §5.6 Arm 1 target rows, four of six
  control rows, Liu's G4 α_c); hits: two controls, "at most 2 of 7 SWING", α_c ≥ 16 on all three models, Liu's Q4B α_c.
- `study2` → `results/study_arm2.json`: H_suff **SUPPORTED (decided on Q4B alone, A27)**; H_depth NOT SHOWN (Q4B alone);
  G4 excluded as exploratory ("dose scale not validated; coherence gate not shown to work"); O7 not judged.
- Bank sync: `aws s3 sync bank/rw/ … --dryrun` (RE-EXPLAIN mapped to `reexplain/1/`) found nothing to upload. Every one of
  the 579 local bank files was hashed and compared with the sha256 of its S3 object: 0 mismatches. Manifest
  `bank/rw/BANK_SHA256.txt` (579 lines, sha256 6f232bea016baed281542c4e4502828cebe81d9fd8a1682f0fe656401d4d4d7c) uploaded to
  `s3://pg-lineage-769063704696/results/neurons/rw/BANK_SHA256.txt` and verified equal.
- `pg ps`: no instances; `pg audit` at 18:13:36Z: 0 running, 0 reapers, 0 orphans, clean. Instance-hours 5.99 over 13
  instances; judge spend $22.50 (5,574 calls); RE-EXPLAIN $93.04. Final handoff `studies/neuronrw/handoff/2026-10-26_run.md`.

## 2026-10-26T18:40:05Z — Post-freeze amendment A28 (SPEC §13, §14.2); P-lit registered before any O7 Arm 2 judge call

A22 budget parameters become `limit_usd` 50, `stop_usd` 48 (spend so far $22.50; O7 A2 projected about $9.55). Held-out
prediction P-lit registered on O7's Arm 2 before it is judged (no O7 Arm 2 key or response file exists): literal poles
by the reviewer's rule (`literal_overlap` on the banked top-20 and the re-explained label; reproduces Q4B's 17 / 63);
O7 16 literal / 64 non-literal, listed in SPEC §14.2. Prediction: literal paired gain ≥ 0.30 and non-literal interval
including 0.10 or below; refuted by a non-literal interval entirely above 0.15. Review findings accepted for the
closeout are listed in SPEC §14.2 A28 (3).

## 2026-10-26T19:13:30Z — A28 merged; plans regenerated

- `git merge --no-ff neurons/rw-code` (b46a877b, A28 code and review additions) at 4fbe1e9f; code equals b46a877b;
  `tests/test_neuron_rw.py` 109 passed. Review read: `studies/neuronrw/checks/2026-10-26_result_review.md` (ade57f08).
- F2 with `nvenv/bin/python -I studies/neuronrw/plan/make_plan.py` into a scratch folder: 20 plan files generated, all 20
  byte-identical to the committed ones. Against the closing commit ca4fe721 only `judge_prompts.json` changed (sha256
  9adc09ad… → 8278d68a…, budget `limit_usd` 50, `stop_usd` 48); the other 19 generated files are unchanged.

## 2026-10-26T19:32:02Z — O7 Arm 2 judged (A28); freeze2/unblind2 O7; P-lit not confirmed; literal split for three models

- Before any O7 Arm 2 judge call: no O7 A2 key or response file existed; the O7 literal split recomputed from the banked
  top-20 and the re-explained labels equals the 16 poles listed in SPEC A28 (2) (Q4B 17 / 63 and G4 16 / 64 reproduce).
- A2 O7: `build` projection spent $22.50 + step $9.55 (1,336 calls at J2's mean) < $48 (A28) → run; 1,336 answered, 0
  declined, all schema-valid, unfiltered (A27 (3)); cost $8.69 (3,275,145 in / 214,379 out). Collected: a2-fc3-O7
  503666cc…, a2-guess-O7 e89b8f88…, a2-retest-O7 58124137…. Judge spend now $31.19 (6,910 calls).
- freeze2 O7: G-coh fails (repeated-token NLL 1.510 inside L 0.113; natural 0.922, α = 0 0.973, label-prompted 0.978
  pass); G-judge2 PASS (label-prompted 1.00, α = 0 0.325, failing input 0.275); letters A 0.40 / B 0.32 / C 0.29; G-retest
  fc3_alpha0 κ 0.92, fc3_steer κ 0.80 (derangements −0.10 / 0.02). Room H_suff R-null 0.016, R-pass 0.99.
- unblind2 O7 (exploratory under A27, stamped "dose scale not validated; coherence gate not shown to work"; d_p 16, 80/80
  poles): H_suff o(d_p) **0.450 [0.350, 0.550]**, paired vs α = 0 **0.156 [0.044, 0.263]** → SUPPORTED (exploratory); per dose
  α 0 0.294 [0.219, 0.369], α 2 0.325 [0.244, 0.412], α 4 0.331 [0.256, 0.412]; H_pred_agree R 1.235 [0.673, 1.966] NOT
  SHOWN; H_pred_conf ρ −0.365 [−0.539, −0.129] → REFUTED (negative) NOT READABLE (rule fires on the null); H_depth 0.154
  [−0.108, 0.414] NOT SHOWN; ONE − matched UNK 0.025 [−0.175, 0.212]. Frozen coherent-only reading: CANCELLED (P8), would
  read SUPPORTED, o(d_p) 0.473 [0.360, 0.580], paired 0.180 [0.073, 0.287].
- **P-lit (A28 (2), registered on O7): P-lit not confirmed.** Literal 16 poles paired gain 0.250, two-way interval
  [0.031, 0.500] (pole-only [0.094, 0.438]); non-literal 64 poles 0.133, two-way [0.016, 0.250] (pole-only [0.039, 0.227]).
  The literal point is below 0.30, so the confirming condition fails; the non-literal interval does not lie above 0.15, so
  the refuting condition fails too. (The rule also prints "confirmed" on Q4B and G4, whose data built the prediction:
  Q4B literal 0.500 [0.294, 0.706], non-literal 0.103 two-way [−0.048, 0.262]; G4 literal 0.500 [0.188, 0.750], non-literal
  0.227 [0.063, 0.391]. Those are not held-out tests.)
- Literal split, Arm 0 D_w (exploratory): Q4B literal 0.553 [0.342, 0.763] (19) / non-literal 0.086 [0.037, 0.148] (81); G4
  0.618 [0.353, 0.853] (17) / 0.096 [0.036, 0.163] (83); O7 0.556 [0.333, 0.778] (18) / 0.030 [−0.055, 0.116] (82).
- Repetition (distinct-bigram ratio < 0.5, the review's post-hoc metric) beside the band's collapsed share, at the Arm 2
  primary dose: Q4B α 32 29.3% of ONE cells (35.9% of samples) against 4.1% band-collapsed; G4 α 16 48.3% (48.6%) against
  28.4%; O7 α 16 7.0% (22.1%) against 2.3%. At α 2: Q4B 0.0%, G4 4.5%, O7 4.3% of cells.

## 2026-10-26T19:33:28Z — Study outputs regenerated with the A28 code (frozen-first); G4 Arm 0 verdict re-rendered

- `verdict_arm0_G4.json` re-rendered through `unblind0` with the same committed frozen thresholds
  (`results/thresholds_arm0_G4.json`); the previous file is kept as `results/verdict_arm0_G4_preA28.json`. A recursive
  comparison of every non-label field of the two files finds 0 differences: no number changed; every G4 Arm 0 label now
  carries "[frozen G-proj reading: exact-order share 0.880 < 0.99, CANCELLED under the frozen rule]".
- Earlier study outputs kept as `results/study_arm0_preA28.json`, `study_arm2_preA28.json`, `missed_predictions_preA28.md`.
- `study0 --bank Q4B=… --bank G4=… --bank O7=…` → `results/study_arm0.json`: **frozen rule — H_write MIXED (1 counted model)**
  (G4 CANCELLED by exact-order G-proj 0.880; O7 CANCELLED by the layer-0 G-known failing input 0.114 nats; Q4B H_WRITE NOT
  READABLE under the constant-plant room check), H_depth MIXED (1 counted model); amended, exploratory (A24, A25): H_write
  H_WRITE (3 counted models), H_depth MIXED; H_ONE pooled NOT SHOWN 0.050 [−0.033, 0.133]; B1 pooled EQUIVALENT 0.013
  [−0.010, 0.037].
- `study2` → `results/study_arm2.json`: **frozen rule — H_suff MIXED (0 counted models; every model CANCELLED under P8);
  the two-model rule on Q4B alone reads MIXED (1 counted model)**; amended, exploratory (A24, A27): H_suff SUPPORTED
  (decided on Q4B alone), H_depth NOT SHOWN; G4 and O7 excluded (dose scale not validated). Q4B's H_suff printed beside
  with its coherence stamp and the frozen coherent-only reading (0.487 [0.380, 0.600], CANCELLED under P8).
- `missed --journal --bank-root bank/rw` → `results/missed_predictions.md`: **15 of 25 missed under the frozen rules** (2 not
  scorable or not decidable), **17 of 25 under the amendments**; Liu's G4 α_c reads "not decidable with this coherence
  instrument" with the stamp "collapse instrument failed G-coh on G4". The §11 rows (H_suff, D1 X2, B1, absolute rates,
  H_depth, gates, α = 0 Arm 2 rate) are now included.
- `results/grid.md`: rows appended by the G4 re-render, study0 and study2, carrying the frozen G-proj stamp, the frozen-rule
  reasons and study readings, and the amended rows marked exploratory.

## 2026-10-26T19:35:20Z — Handoff updated after A28; bank sync re-verified; closed

- Handoff `studies/neuronrw/handoff/2026-10-26_run.md` updated: frozen-first verdict table, O7 Arm 2 numbers, P-lit
  verdict with both intervals, literal split for three models, repetition shares beside the band's, judge spend by step
  ($31.19 total, 6,910 calls), missed predictions 15/25 frozen and 17/25 amended, Liu G4 "not decidable", the A28 line,
  and the review's FLAG/FAIL items with what was done for each.
- Bank: no bank file changed in this stage (O7's judge records live in the committed `studies/neuronrw/judge/`). Sync
  dry-runs (cells to `results/neurons/rw/`, RE-EXPLAIN to `reexplain/1/`) find nothing to upload; all 579 local files
  re-hashed equal to `bank/rw/BANK_SHA256.txt`, so the manifest is unchanged (sha256 6f232bea…, 579 lines) and its S3 copy
  hashes equal.
- `pg ps`: no instances; `pg audit` 19:35:20Z: 0 running, 0 reapers, 0 orphans, clean.

## 2026-10-26T20:18:10Z — Post-unblinding re-renders after the review's second pass (bootstrap fix C10, pooling fix B1, listing fixes B2, C3, C8)

These are re-renders of already-unblinded outputs with the merged code (`neurons/rw-code` eabc64cd, merged at bf38fb0f;
tests 110 passed) and the same committed frozen thresholds. Two are corrections of the computation: C10 (the Arm 2
paired bootstrap resampled 5 α = 0 prompt slots while only prompts 0 and 1 are judged under A22; it now resamples the 2
judged prompts) and B1 (the frozen pooled H_ONE and B1 now pool only the model the frozen rules count, Q4B). B2 lists
every prediction, C3 reads P-lit on O7 only, C8 regenerates `grid.md` from the results. Pre-fix files are kept:
`verdict_arm2_{Q4B,G4,O7}_preC10.json`, `literal_split_{Q4B,G4,O7}_preC10.json`, `study_arm2_preC10.json`,
`missed_predictions_preC10.md`, `grid_preC10.md`, `study_arm0_preB1.json` (commit d611393c); re-rendered files at 30229f48.

Every number that moved (old → new; intervals 95%):
- Q4B Arm 2: H_suff unchanged — o(32) 0.531 [0.425, 0.637], paired 0.188 [0.056, 0.325], SUPPORTED (amended). H_pred_agree
  R 1.518 [1.000, 2.217] → [1.003, 2.204], difference [−0.000, 0.475] → [0.002, 0.473]; **amended label NOT SHOWN → AGREE
  ABOVE DISAGREE, BELOW 2X** (frozen stays CANCELLED, P8). H_pred_conf [−0.249, 0.192] → [−0.248, 0.186] (NOT SHOWN). H_depth
  [−0.195, 0.334] → [−0.190, 0.326] (NOT SHOWN). Coherent-only reading: o(32) [0.380, 0.600] → [0.380, 0.593]; paired
  [0.007, 0.280] → [0.000, 0.280]; **its reading SUPPORTED → ABOVE CHANCE, NOT ABOVE α = 0** (frozen label stays CANCELLED);
  coherent-only H_pred_agree R [0.987, 2.437] → [0.985, 2.424], H_pred_conf [−0.208, 0.247] → [−0.213, 0.243], H_depth
  [−0.202, 0.343] → [−0.201, 0.339].
- G4 Arm 2 (exploratory): H_suff unchanged — 0.525 [0.419, 0.631], paired 0.281 [0.138, 0.419]. H_pred_agree R [1.279, 2.681]
  → [1.282, 2.684], difference [0.141, 0.568] → [0.142, 0.570] (label unchanged). H_pred_conf [−0.286, 0.154] → [−0.287,
  0.163]; H_depth [−0.158, 0.389] → [−0.150, 0.390]. Coherent-only: paired upper 0.457 → 0.447, R [1.382, 4.086] → [1.384,
  4.000], H_pred_conf [−0.434, 0.137] → [−0.426, 0.138], H_depth [−0.273, 0.395] → [−0.274, 0.385]. No label changed.
- O7 Arm 2 (exploratory): **o(16) 0.450 [0.350, 0.550] → [0.350, 0.556]; paired 0.156 [0.044, 0.263] → [0.050, 0.263]**
  (label unchanged, SUPPORTED exploratory). H_pred_agree R [0.673, 1.966] → [0.688, 1.973], difference lower −0.151 → −0.147;
  H_pred_conf [−0.539, −0.129] → [−0.540, −0.129]; H_depth [−0.108, 0.414] → [−0.107, 0.411]. Coherent-only o(16) [0.360,
  0.580] → [0.367, 0.587], paired upper 0.287 → 0.293. No label changed.
- study_arm0 frozen block (B1): pooled rows added over Q4B alone — **B1 0.020 [−0.020, 0.060] NOT SHOWN** (room check cannot
  fail) and **H_ONE 0.020 [−0.110, 0.150] NOT SHOWN** (50 pairs). The amended pooled rows are unchanged (B1 EQUIVALENT 0.013
  [−0.010, 0.037]; H_ONE NOT SHOWN 0.050 [−0.033, 0.133]).
- study_arm2 frozen block: H_suff "MIXED (0 counted models)" → "CANCELLED (P8: coherence gate not shown to work on every
  model)"; frozen H_depth added, CANCELLED (P8). The two-model rule on Q4B still reads MIXED (1 counted model).
- literal_split: no number moved; the Q4B and G4 P-lit readings "P-lit confirmed" → "in sample (P-lit was built from these
  data), not a test". O7 unchanged: P-lit not confirmed (literal 0.250 [0.031, 0.500], non-literal 0.133 [0.016, 0.250]).
- missed_predictions.md: "15 of 25 frozen (2 not scorable), 17 of 25 amended" (rows) → counted over 37 predictions: **frozen 17
  missed, 10 not scorable, 10 landed; amended 19 missed, 6 not scorable, 12 landed.** Added rows: §11 H_write (frozen missed,
  amended landed), TeX target and control (not scorable), "every control |S| < 0.10" (missed), H_ONE pooled (landed), fc3
  (not scorable), re-explained class (landed), H_repair and H_repair_ONE (not scorable), self-repair qualifying poles
  (landed), H_pred_agree (frozen not scorable, amended missed — Q4B now AGREE ABOVE DISAGREE, BELOW 2X), H_pred_conf and
  H_depth Arm 2 (frozen not scorable, amended landed), G-judge0 and G-judge2 pass (landed). The B1 row's frozen column now
  reads the Q4B-alone value.
- grid.md: regenerated from the results (53 rows), superseded appended rows gone.

## 2026-10-26T20:38:36Z — Post-unblinding stamp re-render (review A7): G4 Arm 0 verdict and study_arm0

- `neurons/rw-code` ea130b09 merged at 6736be12; tests 111 passed. `verdict_arm0_G4.json` and `study_arm0.json` kept as
  `*_preA7` (28920784) and re-rendered through `unblind0` (G4, same committed frozen thresholds) and `study0`.
- Stamp re-render only: 22 of the 23 label strings in `verdict_arm0_G4.json` now carry "[frozen G-proj reading:
  exact-order share 0.880 < 0.99, CANCELLED under the frozen rule]" (the `secondary` rows included; the G-judge0 gate
  label is not an Arm 0 row). A flattened diff of every non-label field against `verdict_arm0_G4_preA7.json` finds 0
  differences; `study_arm0.json` differs only in the G4 label of `frozen_rule.H_write_room_check_only`. No number changed.
- `grid.md`: `grid --out` from the results is byte-identical to the committed file (its G4 rows already carried the stamp;
  the verdict's `secondary` block is not in the grid), so the committed `grid.md` stands; the rows `unblind0`/`study0`
  append as a side effect were discarded.

## 2026-10-26T21:00:42Z — N1 re-render of the missed-prediction list; N2 handoff fix; study closed

- `neurons/rw-code` e40e190e (one not-scorable rule for every row, review N1) merged at a5b2cf02; tests 112 passed.
- `results/missed_predictions.md` kept as `results/missed_predictions_preN1.md` (20fc7aad) and regenerated (3511ec7e) with
  the rule "a prediction whose readout a gate cancelled (a CANCELLED label, or a number read from a cancelled cell, such
  as a cancelled Arm 1 pair's S) is not scorable". Counts over 37 predictions: frozen 17 missed / 10 not scorable / 10
  landed → **6 / 24 / 7**; amended 19 / 6 / 12 → **8 / 20 / 9**. The 14 predictions that moved to not scorable: the six
  §5.6 Arm 1 targets (were missed), their six controls (four missed, two landed), "at most 2 of 7 SWING" (was landed) and
  "every control |S| < 0.10" (was missed); all Arm 1 cells are cancelled under P8. 24 of 37 predictions could not be scored
  under the frozen rules: 20 because a gate cancelled their readout, and 4 because the readout was not measured (fc3),
  dropped (TeX target and control) or not decidable (Liu's G4 α_c). No label or headline changed; this is a post-unblinding
  re-render of a counting rule.
- Counts updated in `RESULTS.md` (§1 table and its definition paragraph, §9 Predictive, §11 review rows E1/B2, N1, N2),
  `CLOSEOUT.md` §2 item 7, the study `README.md` status, the root `README.md` bullet, and the handoff.
- N2: the handoff's A27 line now reads Q4B's coherent-only reading as ABOVE CHANCE, NOT ABOVE α = 0 (o 0.487 [0.380,
  0.593], paired 0.140 [0.000, 0.280]).
- Bank unchanged: 579 files equal `bank/rw/BANK_SHA256.txt` (sha256 6f232bea…), S3 copy equal. `pg ps` no instances; `pg
  audit` 21:00:42Z clean. The study is closed (handoff and study README); review file
  `checks/2026-10-26_result_review.md` in three passes, every item resolved.
