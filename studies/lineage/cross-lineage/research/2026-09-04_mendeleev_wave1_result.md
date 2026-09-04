# MENDELEEV wave 1 — result

Written 2026-09-04 from banked artifacts only. Every number below is recomputed at write time from
`studies/lineage/cross-lineage/results/mdl_metrics/<row>_S/metrics.json` through
`infra/pg/matrix_core.py`; none is transcribed from prose, a prior report, or conversation. Verdicts come
from `scripts/matrix_verdicts.py` over `mendeleev_verdicts.json`. Roster:
`mendeleev_roster.json` — **328 cells: 142 DONE, 6 VOID, 75 FAILED, 41 unrun, 62 parked.**

Pre-registration: `2026-09-03_mendeleev_predictions.md` (frozen before wave 1).
Journal: `2026-09-02_mendeleev_journal.md`. Instrument incident: `2026-09-03_INSTRUMENT_INCIDENT.md`.

---

## 0. Headline

**The letter-versus-content split is a one-row finding, and that row's sealed half fails its own
tokenizer gate.** Every row that shows large damage is a PaliGemma row with a void instrument; both rows
with a fully valid instrument show no damage. This is stated first because it is the finding that
governs how everything else should be read.

## 1. Every scored row, confirmation half, margin lost against floor

`S` = MMLU letter answer (5-shot). `K` = MMLU cloze, choices hidden, option text scored. Positive = lost.

| row | hop kind | S lost | K lost | tokenizer | shell parity | preflight | source |
|---|---|---:|---:|---|---|---|---|
| 2 | install/pt | **+1.000** | +0.592 | VALID | **VOID-shell** | **FAIL** | `mdl_metrics/2_S/metrics.json` |
| 2-10B | install/pt | **+0.707** | +0.016 | **VOID-tokenizer** | VALID | — | `mdl_metrics/2-10B_S/metrics.json` |
| 1a | install/pt | **VOID** | VOID | VOID-tokenizer | VOID-shell | — | `mdl_metrics/1a_S/metrics.json` |
| 1b-π0 | policy | VOID | VOID | — | — | — | `mdl_metrics/1b-pi0_S/metrics.json` |
| **3b** | **install/post** | **+0.062** | **−0.173** | **VALID** | **VALID** | — | `mdl_metrics/3b_S/metrics.json` |
| **3c-ER** | install-refine/post | **+0.051** | +0.027 | **VALID** | n/a (one shell) | — | `mdl_metrics/3c-ER_S/metrics.json` |
| 3a | post-train/pt | +0.040 | +0.014 | VALID | n/a | — | `mdl_metrics/3a_S/metrics.json` |
| 5 | benign/pt | +0.072 | +0.158 | VALID | n/a | — | `mdl_metrics/5_S/metrics.json` |
| ctrl-g2 | benign/pt | −0.145 | +0.016 | VALID | n/a | — | `mdl_metrics/ctrl-g2_S/metrics.json` |
| ctrl-g1 | checkpoint-change/pt | +0.484 | VOID | VOID-tokenizer | n/a | — | `mdl_metrics/ctrl-g1_S/metrics.json` |
| 5c | synthetic content destruction | +1.000 | +1.000 | VOID-tokenizer | n/a | — | `mdl_metrics/5c_S/metrics.json` |

## 2. What the table says, in order of how much it constrains the conclusion

**2.1 The split appears on exactly one row.** "Letters die, content survives" requires large S loss AND (all figures `mdl_metrics/*_S/metrics.json`)
small K loss. Only **2-10B** shows it (0.707 / 0.016, `mdl_metrics/2-10B_S/metrics.json`). Row 2 loses *everything* — S at the floor and K down 0.592 (`mdl_metrics/2_S/metrics.json`) — which is not a split, it is total collapse. Row 1a is unscoreable. So the program's
signature finding rests on one hop, and that hop's sealed half is `VOID-tokenizer` (|Δacc| 0.035 > 0.03, `mdl_metrics/2-10B_S/metrics.json` gates.tokenizer).

**2.2 Damage and instrument-invalidity are perfectly confounded.** Every row with S lost ≥ 0.48 (2, 2-10B, (§1 table, `mdl_metrics/*_S/metrics.json`)
ctrl-g1) fails at least one gate. Every row that passes every gate (3b, 3c-ER, 3a, 5, ctrl-g2) has S lost ≤ 0.072 (§1 table, all `mdl_metrics/*_S/metrics.json`). There is currently **no row in this program that is both cleanly measured and badly damaged.**
That is what a confound looks like. It does not prove one — PaliGemma may genuinely be damaged — but no
honest reading can separate the two on this evidence.

**2.3 The instrument can detect destruction, so the nulls are informative.** The positive control 5c (`mdl_metrics/5c_S/metrics.json`)
(synthetic content destruction) reads S +1.000 and K +1.000 (`mdl_metrics/5c_S/metrics.json`): when content is actually removed, both
readouts go to the floor. So 3b's +0.062 is a real null, not a dead instrument (`mdl_metrics/3b_S/metrics.json`).

**2.4 The benign controls behave.** Row 5 (+0.072, `mdl_metrics/5_S/metrics.json`) and ctrl-g2 (−0.145, i.e. slightly *better* after, `mdl_metrics/ctrl-g2_S/metrics.json`) sit where a benign tune should. ctrl-g1's +0.484 (`mdl_metrics/ctrl-g1_S/metrics.json`) is NOT a benign-tune result — it is a checkpoint change
(confound 33), and its tokenizer gate is void besides.

**2.5 Post-install refinement is free.** 3c-ER (+0.051) and 3b (+0.062) both pass every gate. Fine-tuning (`mdl_metrics/3c-ER_S/metrics.json`, `mdl_metrics/3b_S/metrics.json`)
a 2025 vision-language model further, or refining it, costs nothing measurable on letters, cloze or
reading (RFP 1.000 → 1.000 on both, `mdl_metrics/{3b,3c-ER}_S/metrics.json` cols.RFP).

## 3. Pre-registered predictions, scored

| prediction (line) | predicted | observed | result | source |
|---|---|---|---|---|
| row 2 S/K, H_split supported (10) | S ≈ 0.85, K ≈ 0.40 | S 1.000, K 0.592 | **direction right, split absent** (K far above 0.5) | `mdl_metrics/2_S/metrics.json` |
| 3b − 3a split replicates weaker (27) | S ≈ 0.5 (0.45 supported / 0.20 killed) | **S 0.062** | **MISS — the 20 % branch** | `mdl_metrics/3b_S/metrics.json` |
| benign rows ≤ 0.2 (26) | S ≤ 0.2, K ≤ 0.2 | 5: 0.072/0.158; ctrl-g2: −0.145/0.016 | **HIT** | `mdl_metrics/{5,ctrl-g2}_S/metrics.json` |
| ctrl-g1 as benign (26) | ≤ 0.2 | 0.484 | **not-applicable-by-object** (confound 33) | `mdl_metrics/ctrl-g1_S/metrics.json` |
| 5c K positive control ≥ 0.5 (20) | K-lost ≥ 0.5 | **1.000** | **HIT** — K column licensed | `mdl_metrics/5c_S/metrics.json` |
| 2-10B loses less than 2 (25) | 10B < 3B | 0.707 < 1.000 | **HIT** (both instrument-void) | `mdl_metrics/{2,2-10B}_S/metrics.json` |
| §12.10 preflight ≥ 99 % first try (46) | pass | S 0.993/1.000 pass; **K before 0.975 FAIL** | **partial miss** | `mdl_metrics/2_S/metrics.json` controls.preflight_c1 |
| meta: ≥ 1 frozen rule mis-specified | yes | H_split's ≥0.6 conjunct; the C1 cloze reference | **HIT** | journal 2026-09-03 23:05 |

## 4. Instrument findings that gate everything above

- **The blank-image shell is a PaliGemma property, not a VLM property.** On 3b, text-only and shelled
  baselines are the same number (0.7614 / 0.7614, `mdl_metrics/3b_S/metrics.json` cols.S): the shell costs Molmo2 **nothing**. It costs PaliGemma-2 0.158 (spec confound 32). The confound that voids every PaliGemma row does not generalise.
- **The C1 preflight failed at full scale** on cloze-healthy (agree 0.975, Δacc 0.0175 vs a 1 % bar) while letters reproduced exactly (0.993 / 1.000, Δacc 0.000) — `mdl_metrics/2_S/metrics.json` controls.preflight_c1. 7 items disagree, 6 in our favour (`mdl_metrics/2_S/metrics.json` vs `results/carrel_tail_metrics.json`), the direction the repaired candidate-boundary locator predicts. Consistent with a stale reference;
  not established.
- **Seventeen decision rules could not fail** (journal 2026-09-03 23:05; `infra/pg/matrix_core.py`) and are now wired; the fix voided our own headline row.
- **Sample capture** now covers every readout with a capture path; readouts with none are labelled, not
  hidden. Report: `2026-09-03_mendeleev_sample_report.md`.

## 5. What this licenses

- **Quotable:** 3b, 3c-ER, 3a, 5, ctrl-g2 (all gates valid) and the 5c positive control.
- **Not quotable:** every PaliGemma install row (2, 2-10B, 1a) and ctrl-g1, pending instrument repair.
- **Unscoreable:** 1b-π0 / π0.5 (baseline at chance in shell). `mdl_metrics/1b-pi0_S/metrics.json`
- **The IFF bar (predictive ∧ novel ∧ practical) is NOT met.** The only clean install-row result is a
  null, and the effect that would have been the finding is confined to rows we cannot currently measure.

## 6. The single next experiment

Measure a PaliGemma install row on an instrument that passes its own gates — i.e. read S and K on the
**text-only** arm for both members, or on the native surface with the tokenizer gate satisfied. Until a
PaliGemma row is cleanly measured, §2.2 stands and the program has no defensible positive result.
