# BROCA — result (unblinded once; VERDICT: H_reader)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Roster:** RUN — preflight gates, 3 self-patches, 5 mismatched-donor nulls, 14+5 prefix-graft
cuts (pass-1 + frozen pass-2), ablation direction (pass-1), Arm 2 (component patch at L*),
Arm 3 (cloze at L* + CKA at the locus band). UNRUN: Arm 4 weight transplant (gate required Arm 2
to narrow the lesion to ≤2 modules; it did not — see below). Artifact:
s3 results/broca_sweep/out/metrics.json; 32.1 min on one g6e.4xlarge (≈$1.6).

## Verdict (frozen rules, T = 0.259 from the null band, set before any contrast)
**H_reader: the deleted capability's knowledge computation is INTACT; the lesion is a localized
late reader.** Grafting the healthy model's residual prefix into the "destroyed" model restores
the lost MCQ margin from nothing to everything across a 5-layer band: R ≤ 0.06 for L0–L14
(early third quiet), first-above-null L16, R ≥ 0.6 sustained from L* = 21, R = 0.96–1.00 at
L22–25. Max restoration 1.00 of the lost above-chance margin (baselines: before 47.0%, after
28.1%, n = 285 paired items).

## Prediction grid (filled 1:1)
| readout | H_reader predicted | OBSERVED |
|---|---|---|
| R(L) early third | ≤ T | −0.11…+0.06 ✓ |
| transition band width | ≤ 5 | 5 (L16→L21) ✓ |
| max R | ≥ 0.8 | 1.00 ✓ |
| A(L) mirror | at same L* | see asymmetry note — NOT a clean mirror |
| cloze at L* | partial restoration | 0.368 → 0.467 (above the 0.442 healthy baseline) ✓ |
| instruments at locus | moved below L* | CKA 0.74/0.71/0.75 at L19/21/23 — moved exactly there ✓ |

## Curve record (R = restored fraction of lost margin; D = damage transported by the converse graft)
L:     0     2     4     6     8    10    12    14    15    16    17    18    19    20    21    22    23    24    25
R: −.04  −.11  −.04  −.06  −.07  −.04   .04   .06   .20   .44   .24   .48   .74   .56   .65   .96   .98  1.00  1.00
D:  .06   .09   .39   .59   .48  1.09  1.04  1.02    —   1.02    —   .96    —   1.26    —  1.13    —  1.00  1.00

## The asymmetry (exploratory flag — the sharpest open question this result creates)
The two directions do NOT mirror: the broken model's prefix poisons the healthy model from L10
on (D ≈ 1.0), while the healthy prefix only rescues the broken model from L19+. So between L10
and L21 EACH model's suffix rejects the other's mid-stack state — the fine-tune did not merely
break a reader; it also migrated the mid-stack code into a format only its own (broken) reader
consumes, while leaving the content recoverable (cloze restores fully at L21). Interpretation
kept descriptive; adjudicating "format drift vs. distributed damage" needs a basis-alignment
arm (e.g., linear-map-then-graft), chartered below.

## Arm 2 — no single-module carrier
Replacing only attention output (R = 0.06) or only MLP output (R = −0.02) at L21 restores
nothing: the rescue requires the full residual state, i.e. the lesion band's effect is carried
by the accumulated stream, not one module at one layer. Arm 4 (weight transplant) correctly
did not fire.

## What this settles
1. **The HELMHOLTZ-1 AMBIGUOUS verdict resolves causally as H_skill/H_reader** for this pair:
   knowledge present and readable (R = 1.0 with the right suffix; cloze fully restored), the
   answer-production stage destroyed. The program's central dissociation — a capability can die
   while its knowledge computation survives — is now an intervention result, not a readout
   inference.
2. **The diffing blindness gets its mechanistic reading:** CKA at the causal locus (0.71–0.75)
   shows the representation moved exactly where the lesion is — instruments probing mid-stack
   state (or trained to a shared code) reported "preserved" about layers that were indeed
   functionally recoverable, while the change that mattered sat in a late band. The
   nodes-vs-edges steelman survives contact with causal data for state-probing tools; the
   pair-trained crosscoder's plant failure remains a separate, instrument-level defect.

## Chartered next (not run)
- Basis-alignment graft (fit linear map healthy→broken mid-stack, then graft) — adjudicates
  format-drift vs damage for the L10–L21 asymmetry.
- Per-head / per-layer-subset grafts across the L16–23 band (the band, not L21 alone).
- Transcoder-diff at the band (computation-level instrument vs the located edge-change).
