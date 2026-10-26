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
