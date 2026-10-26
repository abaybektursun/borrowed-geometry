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
