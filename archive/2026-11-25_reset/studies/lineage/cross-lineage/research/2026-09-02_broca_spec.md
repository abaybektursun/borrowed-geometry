# BROCA — pre-registration: causally localize a deleted capability, then re-audit the instruments at the locus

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

## 0. Status + provenance
PRE-FREEZE DRAFT 2026-09-02 (freeze = dry-run gate + BINDs + review). Parent: HELMHOLTZ-1
(the pair + AMBIGUOUS verdict; PRs #126-128) and HELMHOLTZ-2 (validated instrument stack,
H_dose boundary; PR #129). Named for Broca: function localized by lesion. Generation firewall:
this is a gemma-2-generation program; no numeric comparison to gemma-3 results.

## 1. Question, decision, hypotheses
**Question.** PaliGemma-2's install deleted its decoder's MMLU-MCQ (found object; letter margin
−86%, content −38%, CKA 0.59 @L12). WHERE is the lesion — a localized late "reader" atop an
intact computation, distributed damage, or consumed content — and do dictionary diffs fail AT
the causal locus or away from it?
**Decision.** H_reader ⇒ knowledge/readout separate causally (the program's core thesis lands,
mechanism in hand) and the diffing blindness gets a mechanistic explanation to test (nodes
preserved, edges rewired). H_distributed/H_lost ⇒ the dissociation story is retired for this
pair and the blindness result stands as measured, unexplained by locality.
**Hypotheses / killers (primary readout: prefix-graft restoration curve R(L)):**
- **H_reader:** grafting the healthy model's residual prefix into the broken model restores
  ≥60% of the lost letter margin from some late layer L* on, with a narrow transition band
  (≤ n_layers/6 wide). KILLED if restoration requires prefix-grafts covering > n_layers/3, or
  never exceeds the null band.
- **H_distributed:** R(L) rises gradually across ≥ n_layers/3 with no band. KILLED by a sharp
  transition or by flat-at-null.
- **H_lost:** R(L) ≤ null band at every cut (nothing upstream is recoverably intact). KILLED by
  any above-null restoration.
- **H_instrument-explained (secondary, gated on H_reader):** crosscoder/SAE feature survival is
  high UPSTREAM of L* and its change concentrates DOWNSTREAM, while CKA mirrors it — the miss
  is a probing-locus effect. KILLED if the dictionary reads "preserved" even downstream of L*
  at fidelity (then blindness is deeper than placement).

## 2. Estimand + instrument identity
- Population: the frozen HELMHOLTZ-1 pair via `diff_harvest.build_before_after` (AFTER =
  PG2-install-deleted LM inside the VLM; BEFORE = same shell, base gemma-2-2b LM; eager attn —
  the validated construction, incl. the trunk-has-no-logits lesson: score FULL VLMs via
  `mmlu_blankimg`).
- Contrast: R(L) = (margin_patched(L) − margin_after) / (margin_before − margin_after), margins
  = MCQ letter accuracy − 0.25, per layer L of the 26-layer gemma-2-2b decoder; both directions
  (prefix-graft healthy→broken = restoration; broken→healthy = ablation A(L)).
- Instrument: a PatchedLM wrapper — donor forward (no-grad) on IDENTICAL inputs captures layer-L
  residual output; recipient forward runs with a hook REPLACING its layer-L output. Item pairing
  by per_item_hash; identical prompts, padding, blank-image forwards both sides.
- Per-unit: 285 MMLU items (5/subject, HELMHOLTZ-1's set) per cut; cloze added at L* only.
- Intercurrent: a cut is VOID unless its same-model self-patch reproduces baseline accuracy
  exactly (wiring gate, every cut); the null band (below) gates every claim.
- Summary: R(L) and A(L) curves with item-bootstrap CIs; L* = first L with R ≥ frozen threshold;
  band width = #layers from first-above-null to R≥0.6.

## 3. Design + MDE + arms
**MDE = Arm 1:** coarse-to-fine layer sweep. Pass 1: every 2nd layer + last (14 cuts × 2
directions). Pass 2: refine ±2 layers around the transition (≤8 cuts). ~22 evals × 285 items.
**Controls (each gates a claim):**
- Self-patch identity (before→before, after→after) at 3 layers: must equal unpatched accuracy
  EXACTLY (wiring; also the minute-1 preflight).
- **Mismatched-item null** (the achievable-null discipline): donor activations from a
  DIFFERENT item (fixed derangement, seed 1337) at 5 layers spanning depth → the null
  restoration band; frozen threshold = max(2× null band, 0.1).
- Positive control: patch at the LAST layer with matched items must push letter accuracy toward
  the donor's (sanity that grafting transports behavior at all).
**Arm 2 (gated on a transition found):** component resolution at the band — replace residual
graft with (a) attn-out-only, (b) MLP-out-only, (c) per-head at the sharpest layer. Same nulls.
**Arm 3 (gated on H_reader):** instrument re-audit at the locus — harvest paired residuals at
L*−2 / L* / L*+2, run the HELMHOLTZ-1 crosscoder + CKA per site with FVU + plant (spectrum-dosed
per A1), test H_instrument-explained. REUSES the frozen HELMHOLTZ-2 fires-rules shapes with
bands recalibrated on THIS pair's identity splits (control data only, before Arm-3 unblind).
**Arm 4 (stretch, gated on Arm 2 narrowing to ≤2 modules): weight transplant** — copy the base
model's weights for exactly those modules into the broken model; if MCQ returns at behavioral
scale, the lesion is nailed at weight level (the strongest possible claim).

## 4. Mistake ledger (HELMHOLTZ-1/2 lessons, each with its enforcement here)
1. Vendor/artifact naming drift → every repo/dir/shape BIND read from artifacts at seed; no
   prose numbers (enforced: bind block in job reads the cached HF snapshot, asserts d_model=2304,
   n_layers=26).
2. Late-failing wiring → minute-1 preflight runs: model load, self-patch identity at one layer,
   1-batch mmlu_blankimg smoke, BEFORE the sweep loop.
3. Elementwise-parity trap (TF32/knife-edge) → self-patch gate uses accuracy equality and
   logit max-|Δ| < 1e-3 diagnostics printed, not raw allclose asserts on big tensors.
4. Self-clobbering artifacts (30s sync) → per-cut results append to metrics.json incrementally
   (fine) but any cross-run cache lives under a version-pinned SEPARATE prefix.
5. Eval-cost-per-iteration → behavior baselines (before/after unpatched) computed ONCE, first,
   cached in-run; every later cut reuses them.
6. Quota/capacity thrash → single g6e.2xlarge job (weights cached, no p5 dependency); type
   ladder 2xl,xl,4xl,8xl; guarded retry-with-watch-reattach; server-side sequencing in ONE job
   (no laptop chaining); monitors via reconcile lines only.
7. zsh word-split / vast traps → no vast; any ssh helper is a function; all destroys yes-piped
   (n/a here).
8. Post-hoc re-tuning → thresholds (null band multiplier, R≥0.6, band-width bars) frozen HERE,
   before any patched accuracy exists; pass-2 refinement layers are chosen by a FROZEN rule
   (bracket the first above-threshold transition), not by inspection.
9. Session capacity → one session, one job module + one pure core; Arms 2-4 same job, gated
   flags; HANDOFF if split.
10. CE-ratio/1-epoch style metric artifacts → no training in this program at all.

## 5. Metrics + frozen decision rules
Computed on control data before unblinding the sweep: null band from the 5 mismatched-item
cuts; threshold T = max(2×band, 0.10). H_reader ⟺ ∃ L*: R(L) ≥ 0.6 for all L ≥ L* AND
first-above-null→0.6 band ≤ 5 layers (26/6 rounded) AND early third of layers all ≤ T.
H_distributed ⟺ above-null spread ≥ 9 layers with monotone rise. H_lost ⟺ all R ≤ T.
MIXED otherwise (report components). Cloze at L*: content restoration reported descriptively.
Verdict function lives in `infra/pg/broca_core.py` (pure, dry-run-gated).

## 6. Threats
| threat | mitigation |
|---|---|
| prefix-graft trivially monotone (carries ALL upstream) | the object is the transition SHAPE + the ablation direction A(L) bracketing; verdicts use band width, not bare monotone rise |
| position misalignment between models | identical tokenizer/prompts/padding asserted; per-item hash pairing; self-patch gate would fail loudly |
| image-token offsets (PG2 VLM) | patch INSIDE the LM decoder layers on the full sequence incl. image positions (same length both sides — asserted) |
| donor distribution shift at late layers | positive control at last layer quantifies transport; null band absorbs generic graft shock |
| single seed/config | item-bootstrap CIs; the pair is deterministic (no training) |
| cherry-picked refinement | pass-2 layer choice by frozen bracketing rule |

## 7. Runbook + budget
Preflight (minute-1 gates) → baselines once → null cuts + self-patches (controls BEFORE
contrast) → pass-1 sweep → frozen-rule pass-2 → verdict grid fill → Arms 2/3/4 as gated.
Everything one `pg run` job (server-side loop), metrics.json incremental, monitors on reconcile.
Budget: ~22 cuts × (285 items ≈ 4 min) ≈ 100 min + controls ≈ 40 min + Arm 2/3 ≈ 2h ⇒
≈ 5 GPU-h g6e.2xlarge ≈ **$12**. No new weights to seed (gemma-2-gen set cached since H-1).

## 8. Prediction grid (fill at unblind)
| readout | H_reader | H_distributed | H_lost | OBSERVED |
|---|---|---|---|---|
| R(L) early third | ≤ T | rising | ≤ T | [ ] |
| R(L) transition band width | ≤ 5 | ≥ 9 | n/a | [ ] |
| max R(L) | ≥ 0.8 | 0.3–0.8 | ≤ T | [ ] |
| A(L) (broken→healthy) | mirror at same L* | diffuse | flat high damage | [ ] |
| cloze restoration at L* | partial (content path distinct) | tracks MCQ | none | [ ] |
| crosscoder/CKA at locus (Arm 3) | preserved above L*, moved below | moved throughout | — | [ ] |

## Reuse ledger (verify each at freeze)
REUSED: `diff_harvest.build_before_after` (+eager, validated), `text_eval.mmlu_blankimg` /
`mmlu_cloze(processor=...)` (+per_item_hash), `gemma_scope.ResidualHarvest` pattern (hooks),
`tessera_crosscoder` + `helmholtz2_core` fires-rule shapes + `plant_alpha_from_spectrum` (A1).
NEW: `infra/pg/broca_core.py` (R/A computation, null band, band-finder, verdict — pure numpy,
_dryrun REQUIRED), `infra/aws_pg/jobs/broca_sweep.py` (PatchedLM wrapper + runbook loop).
