# Latent-Locus — RESULT (in progress)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Companion to the prereg `2026-06-28_latent_locus_prereg.md` (+ §0.1 refinements) and the live journal
`2026-06-28_latent_locus_journal.md`. This doc fills the prereg §11 prediction grid 1:1 at unblinding.
**Status: PENDING** — discovery onset to be frozen, then confirmation tested once. No observed cell is
filled until its run lands; predictions below were logged in the journal BEFORE any result was seen.

## What was run (instruments)

Causal depth-resolved localization of the Gemma-2 latent head-only blank-image MMLU-MCQ deletion via
cross-MODEL residual transplant: intact = PaliGemma2 with the decoder reset to base `gemma-2-2b`;
deleted = released PaliGemma2; they share a bitwise-identical embed+head and differ only in the 26
decoder layers (`diff_harvest.build_before_after`, eager). Primary readout **ΔRF(L) = RF(correct-donor)
− RF(wrong-donor)** at matched depth on the same per-item set; same-length-bucket wrong-donor null
(5 seeds); concentration adjudicated by the **stable-onset depth** (earliest layer from which ΔRF stays
≥ δ=0.20), with the §6 novelty gate (final 1–2 layers = trivial). Blind: discovery (`is_grid_subset`)
nominates the onset; confirmation (`is_confirmation`) tests ΔRF at the frozen onset ONCE + the
symmetric corrupt patch. Provenance: every number below resolves to `results/latloc_*/out/latloc_*.json`
at the recorded run + SHA.

## Anchors (recomputed at preflight — never quoted)

| anchor | discovery (latloc_disc) | confirmation (latloc_confirm2) |
|--------|-------------------------|--------------------------------|
| intact blank-image MCQ | 0.476 | 0.449 |
| deleted blank-image MCQ | 0.240 | 0.232 |
| intact−deleted gap (gate ≥0.15) | 0.236 ✓ | 0.217 ✓ |
| same-length-bucket retention | 81.0% (1543/1904) | 92.8% (6918/7453) |
| dropped-item length bias | used 805 / dropped 1475 tok | — |

(Both halves pass the §9 structural preflight: deleted MCQ near chance, gap ≥ 0.15.)

## §11 prediction grid (filled at unblind)

| Cell | H_localized predicts | H_distributed predicts | Predicted (journal, pre-result) | Observed (confirmation, sealed) | Verdict |
|------|----------------------|------------------------|----------------------------------|-------------------------|---------|
| ΔRF(L\*) CI-lower vs δ=0.20 | > 0.20 | ≤ 0.20 | **> 0.20** | **0.331 (ΔRF=0.365 CI[0.331,0.401])** | **CONFIRMS** — item-specific restoration real |
| stable-onset depth (adjudicator) | mid-stack | final-only / none | **final-layer (trivial)** | **L16 — MID-STACK** | prediction WRONG; **novel branch** |
| earliest info-set depth L\* | ≪ L25 (ideally mid) | none / diffuse | **late** | **L16 (≪ L25, not-late)** | surprise (not-late) |
| wrong-donor restoration at onset | ≪ correct | ≈ correct | **≪ correct** | **≪ correct (ΔRF=0.365)** | as H_localized |
| symmetric corrupt patch | correct degrades intact > wrong | non-specific | **item-specific (yes)** | **gap 0.002, SATURATED** (both→chance ~0.23) | NOT item-specific — but floor-effect, inconclusive |
| novelty gate (mid-stack vs final) | NOVEL | — | **trivial-confirmed** | **NOVEL (mid-stack L16)** | novel, not trivial |
| Arm 2 (weight restore) | run if mid-stack | not run | **not run** | RF 0.008 vs random 0.053 (beats_random=False) | **NULL** — not weight-exploitable (splice caveat) |
| Arm 4 (cloze + content at L\*) | run if localized | not run | **conditional** | MCQ RF −0.089 (collapsed) / cloze RF 0.571 (retained) | **dissociation CONFIRMED** (readout vs content) |
| Arm 3 (two categorical labels) | latent=late; erased=early/none | collapses / cannot adjudicate | **OPEN** | latent(PG2)=mid/non-trivial; erased(π0)=late/trivial-final-only | **distinction HOLDS** (not conjectured form) |

## Verdict

**Item-specific restoration at a NOVEL mid-stack locus L16 is CONFIRMED** on the sealed half (ΔRF(L16) =
0.365, bootstrap 95% CI [0.331, 0.401]; CI-lower 0.331 > δ=0.20), contradicting the pre-registered
prediction of a late/trivial readout-collapse onset.

The **full pre-registered §6 H_localized verdict is NOT formally declared**, because its third conjunct —
the symmetric corrupt-patch directionality — is not met (gap 0.002, CI includes 0). Per
`feedback_no_post_unblind_rule_swap` the frozen rule is NOT reinterpreted. However, the corrupt-patch
null is a **saturation/floor effect**, not a positive null: *any* item's deleted residual injected at
L16 collapses intact MCQ to chance (~0.23), so the correct-vs-wrong gap has no dynamic range. The
deletion's corruption at L16 is **item-generic and saturating**; the recovery is **item-specific**.

**Headline (held to the bar):** a confirmed, novel, mid-stack item-specific *restoration* locus with a
generic-corruption / specific-recovery asymmetry.

**Mechanism synthesis (Arm 1 + 2 + 4):** the blank-image VL fine-tuning installs a **generic, saturating,
mid-stack (~L16) corruption that collapses the MMLU-MCQ readout to chance** (MCQ RF(deleted) ≈ −0.09)
**while preserving content** (cloze RF(deleted) ≈ 0.57 retained) — the readout-vs-content dissociation
(Arm 4). The collapse is **reversible by injecting the item-specific intact residual at L16+** (Arm 1
functional locus, ΔRF CI-lower 0.331), but **NOT by a localized weight-restore** of the same layers
(Arm 2 NULL: RF 0.008, does not beat the random-layer null 0.053; splice caveat). The corrupt direction
saturates (any deleted residual at L16 → chance). Net: the deletion's *effect* localizes in
**activation/function space at mid-stack**, while its *weights* are distributed — "measure is not the
mechanism," sharpened.

**Against the mission bar (predictive ∧ novel ∧ practical — `project_success_criteria`):**
- **Predictive** ✓ — the L16 functional locus is identified on discovery and *replicates* on the sealed
  half; it predicts where injecting the intact residual restores.
- **Novel** ✓ — mid-stack onset, surprising vs the pre-registered late/trivial prediction; the
  generic-corruption / specific-recovery + readout-collapse picture is new for this deletion.
- **Practical** ✗ (so far) — the localization is **not** exploitable as a small-weight surgery (Arm 2
  null), and the activation patch is not deployable (needs the intact model at inference). The prereg's
  §3.2 relearn-cost comparison ("relearn steps to reach the same RF") is **degenerate here**: the
  weight-restore reaches RF ≈ 0, so there is no positive RF at which to compare relearn cost — it is N/A,
  not silently skipped (a relearn *curve* to a target RF would answer the REPRICE retraining question, a
  different one, already established). The genuinely **open practical question** is whether ANY localized
  exploitation of the mid-stack functional locus exists; the weight-restore (the deployable candidate the
  prereg named) does not.
So this clears predictive ∧ novel but **not** the full practical leg; reported as a genuine mechanistic
finding, not a mission-success claim. (A null on the practical leg is a real result, not a failure.)

**Generality — Arm 3 (π0 erased, EXPLORATORY, by-analogy across the firewall).** Two INDEPENDENT
per-generation categorical labels (no number/layer-index compared across generations): the **latent**
Gemma-2 PG2 deletion has a **mid-band, non-trivial** restoration onset (recoverable from mid-stack); the
**erased** Gemma-1 π0 deletion (genuine erasure; MCQ at chance) has ΔRF ≈ 0 at every layer EXCEPT its own
final layer (0.95) — a **trivial final-layer-only** onset, i.e. NO non-trivial recoverability. The two
labels differ → the latent-vs-erased distinction **holds** (the §1.6 collapse-killer is not triggered),
in a cleaner direction than the prereg's loose "latent=late/erased=early" conjecture: *a recoverable
(latent) deletion is restorable from mid-stack; a genuine erasure is restorable only by the trivial
final-layer injection.* Firewall: F7 shows two separate per-generation panels; 16 vs 17 are never
differenced.

## Provenance (runs · SHA uncommitted)

| arm | run id | S3 prefix |
|-----|--------|-----------|
| Arm 1 discovery (onset L16) | i-0795a8700b87979ed | results/latloc_disc |
| Arm 1 confirmation (ΔRF(L16) CI, corrupt) | i-03ac5305131fddabc | results/latloc_confirm2 |
| Arm 2 weight-restore + Arm 4 cloze | i-011b05dd80c8b3d3f | results/latloc_arm2 |
| Arm 3 π0 (latent-vs-erased) | i-05d7d771e60c61884 | results/latloc_arm3 |
| figures F1/F3/F4/F7 | (CPU) | results/latloc_figs2 |

Weight-free dry-run (§13) green; preflight structural gates passed both halves. Numbers recomputed from
the banked JSONs; never quoted from prose. Code uncommitted on `main` (`infra/pg/latloc.py`,
`infra/aws_pg/jobs/latloc_{cell,arm2,arm3,figures}.py`).

## Limitations (from the threats budget + execution)

- **Same-length-bucket retention** drops unique-length items non-randomly (a mild length-bias, quantified
  in the anchors table). The wrong-donor null requires read-position alignment, which the bucketing buys.
- **Step statistic demoted** (§0.1 item 6): a distributed deletion yields a jagged ΔRF with a high step,
  so concentration is adjudicated by the stable-onset depth, not the second difference.
- **Novelty**: per REPRICE (readout-only collapse) a final-layer onset is the EXPECTED, trivial outcome;
  novelty hinges on a surprising mid-stack onset or on Arm 3.
- **Generation firewall**: Arm 3 (Gemma-1 π0) is verdict-level categorical ONLY; no number/layer-index is
  compared to the Gemma-2 Arm-1 onset.

## Artifact registry (figure → number+CI+null → script)

| figure | backs | source JSON |
|--------|-------|-------------|
| F1 ΔRF profile + CI + 5-seed band + onset | the locus vs the depth artifact | latloc_disc (DISCOVERY) |
| F3 confirmation headline bar (ΔRF(L\*) CI vs δ) | the verdict | latloc_confirm (CONFIRMATORY) |
| F4 corrupt-patch item-specific bars | directionality | latloc_confirm (CONFIRMATORY) |
| F7 Arm-3 two per-generation labels (no shared axis) | latent≡late-restorable | latloc_arm3 (EXPLORATORY) |

Figures generated by `infra/aws_pg/jobs/latloc_figures.py` (weight-free).
