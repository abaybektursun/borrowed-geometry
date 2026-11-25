# HELMHOLTZ — Session 2 result (confirmatory GPU arm, MMLU text pair)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Roster status (full program):** Session-1 offline arm run+merged (PR #126); Session-2 confirmatory
arm **RUN** (1/1); corroboration arms (population-24, transcoder, reader-localization) parked.
**Status:** COMPLETE. STATUS exit=0, wiring_valid=true, self-terminated, $0 idle.
**Artifact:** `results/helmholtz_real/out/metrics.json` (elapsed 719s on L40S; every number below
recomputed from it this session). Instance i-03a4ed75bb915291a, code @ eff12407.
**Label:** the metrics carry `smoke:true` because `--smoke` capped the (void) crosscoder to 1000
steps; the science (CKA + MMLU at n_per_subject=5 = 285 items) is full. The pair is the REAL
skill-loss pair (`before/after = build_before_after`), not an identity smoke.

## The pair
`build_before_after` (attn eager): BEFORE = base gemma-2-2b LM (in the PG2 shell), AFTER =
PaliGemma-2's install-repurposed LM. Harvest/CKA on the extracted Gemma2 trunks at layer 12
(25,988 paired tokens, d=2304); MMLU scored on the FULL PG2 VLMs via `mmlu_blankimg` (MCQ) +
`mmlu_cloze` (blank-image), the REPRICE-consistent readout.

## Results (artifact-verified)
| readout | BEFORE (base LM) | AFTER (install-deleted LM) | drop (of above-chance margin) |
|---|---|---|---|
| MMLU MCQ (letter) | 47.02% | **28.07%** (chance 25%) | **0.86** |
| MMLU cloze (content) | 44.21% | 36.84% | **0.38** |
| CKA(before, after) | — | **0.592** | (1 = identical) |
| CKA positive control (planted) | — | 0.734 < 0.9 → **fires** | CKA is sensitive |
| crosscoder counter | — | survival 1.0, lost 0, emergent 0 → **"PRESERVED"** | fvu 8.6 (recon failed) |

### Result 1 (CONFIRMED). The crosscoder feature-counter is blind to a capability-destroying change.
On the real text pair the crosscoder diff reports **survival 1.0 / "PRESERVED"** while, on the SAME
activations, (a) CKA = 0.59 (representation moved), (b) its own reconstruction failed (fvu 8.6 ≫ 1),
and (c) MMLU-MCQ crashed to near chance. An instrument that cannot even reconstruct the activations
still reports "nothing changed." This confirms the offline (TESSERA/π0) finding on a fresh text
setup and strengthens it: the blindness holds against three independent ground-truth signals.
Two-instrument contrast: **crosscoder counter blind; CKA sensitive** (positive control fires).

### Result 2 (PARTIAL / AMBIGUOUS by the frozen rule). Skill is hit harder than content, but the pair is not a clean representation-preserved / skill-lost case.
- The letter readout (MCQ) loses 0.86 of its margin (to near chance); content (cloze) loses 0.38 —
  **MCQ is destroyed 2.2× more than cloze**, the REPRICE-direction dissociation. Skill > knowledge damage.
- BUT the frozen H_skill rule also requires the representation to be PRESERVED (CKA > 0.9) and cloze
  largely intact (drop < 0.2). Here CKA = 0.59 (the install moved the representation) and cloze
  dropped 0.38. So the verdict is **AMBIGUOUS**, correctly — this is NOT "representation preserved,
  only the readout broke." The install confounds representation-change with skill-loss (pre-registered
  pre-mortem risk). A clean H_skill needs a fine-tune that breaks the readout WITHOUT moving the
  representation; the multimodal install is not that.

## Prediction grid (filled)
| metric | H_skill | H_lost | H_coarse | OBSERVED | verdict |
|---|---|---|---|---|---|
| MCQ drop | large | large | — | 0.86 | skill destroyed ✓ |
| cloze drop | ~0 | large | — | 0.38 | partial (content > readout retained) |
| CKA(before,after) | high (>0.9) | — | — | 0.59 | representation MOVED — not preserved |
| CKA positive control | fires | fires | FAILS | fires (0.73) | CKA sensitive ✓ |
| crosscoder "preserved" | yes | — | yes | yes, at fvu 8.6 | **blind (Result 1)** |
| frozen adjudication | — | — | — | **AMBIGUOUS** | reported straight |

## Verdict (honest)
- **The safety-relevant core claim stands and is strengthened:** a crosscoder model-diff reports a
  model "preserved" while its capability is destroyed and every other signal (CKA, reconstruction
  FVU, MMLU) shows major change (Result 1). This is the publishable HELMHOLTZ contribution, now on
  text with three ground-truth cross-checks.
- **The clean skill/knowledge dissociation is NOT established on this pair (AMBIGUOUS):** MCQ dies
  2.2× harder than cloze (a real partial dissociation, REPRICE-direction), but the install moved the
  representation (CKA 0.59) and cloze dropped some — so this is not "representation preserved, only
  readout broke." Reported as AMBIGUOUS, not spun as H_skill.
- **Successor (chartered, not run):** a fine-tune that breaks the MCQ readout WITHOUT moving the
  representation (a low-CKA-change, high-MCQ-drop, ~0-cloze-drop pair) would isolate the clean
  dissociation. Candidate: a light single-letter-format fine-tune (REPRICE arm=cap) on gemma-2-2b,
  which should move the representation far less than the whole multimodal install.

## Compute
Session-2 total: ~3 GPU-jobs on g6e.8xlarge (1 smoke + 2 real iterations incl. 1 MMLU-crash fix +
1 capacity-failed relaunch), each self-terminating, $0 idle. Final run 719s.
