# CARREL — result (unblinded once; VERDICT: distributed — no contiguous weight band ≤ 11 layers restores)

**Roster:** RUN — 21/21 transplant configs (sanity ×2, controls ×3, bands ×4, solo layers ×8,
module-only ×2, head ×1, exploratory tail+norm ×1; every restore wiring gate TRUE, sanity identities
exact), cloze ×3 and vision ×3 (tail job, exit=0, its band_16_22 hybrid re-measured at 81/285 =
the roster value). UNRUN: none. PARKED: none. Artifacts: `studies/lineage/cross-lineage/results/
carrel_metrics.json` (roster; S3 `results/carrel_transplant/out/metrics.json`) and
`carrel_tail_metrics.json` (cloze + vision; S3 `results/carrel_tail/out/metrics.json`). Two
g6e.2xlarge runs (roster 44 min wall incl. a 149 GB weights sync, exit=1 AFTER the roster in the
cloze bootstrap — journal S2 — fixed and re-run as the 31-min tail job); ≈ 1.3 GPU-h ≈ $2.9 at
list price (cap was $8).
Every number below is read from those two files.

## 1. Verdict (frozen rules, spec §6; T = 0.407 from the null band 0.204, set before any band)
**Distributed.** Copying the healthy model's weights for BROCA's band [16,22] into the broken model
restores R = 0.019 [−0.13, 0.15] of the lost MMLU margin (81/285 vs AFTER 80/285, BEFORE 134/285);
band + tail [16,25] restores exactly 0.000 [−0.21, 0.18] (80/285). Neither reaches 0.6, so
H_nailed and H_tail are killed; every one of the 19 partial hybrids sits inside the null band;
no single layer 16–23 is a carrier at T = 0.407 (none reaches even 0.10); attention-only and
MLP-only within [16,22] restore nothing; the final norm alone changes no item.
Controls: band 0.204 ≤ 0.30 ceiling (controls_within_ceiling TRUE); the literal "controls ≤ T"
clause reads TRUE (it cannot fail — spec §6). Carriers: []. Best band (frozen selector): band_16_22.

## 2. Prediction grid (filled 1:1; predictions logged in the journal S1 before launch)
| readout | H_nailed | H_tail | H_distributed | OBSERVED |
|---|---|---|---|---|
| none / all sanity | 80/285, 134/285 exact | same | same | 80/285, 134/285 exact (per-item identical) ✓ |
| ctrl_0_15 replication of BROCA R(15) | 91/285 (R 0.204 ± 0.037) | same | same | 91/285, R = 0.2037 — EXACT match ✓ |
| ctrl_2_8, ctrl_6_12 | ≤ T | ≤ T | ≤ T | −0.037, −0.093 ✓ |
| R(band_16_22) | ≥ 0.6 | < 0.6 | < 0.6 | **0.019** [−0.132, 0.145] → H_distributed |
| R(band_16_25) | ≥ 0.6 | ≥ 0.6 | < 0.6 | **0.000** [−0.208, 0.184] → H_distributed |
| R(band_19_23), R(band_14_24) | narrow ≥ T; wide ≥ 0.6 | wide < 0.6 | both < 0.6 | −0.019, −0.074 → H_distributed |
| carriers (solo R ≥ T) | ≥ 1 | 0 | 0 | 0 (max solo R = 0.000 at L22) ✓ |
| attn-only / MLP-only [16,22] | one ≥ T | both ≤ T | both ≤ T | −0.019 / −0.093 ✓ |
| head (final norm) | ≤ T | ≤ T | ≤ T | 0.000 exactly (no item changes) ✓ |
| tail_norm_16_25 (exploratory) | ≈ 1 − D(15) | ≈ 1 − D(15) | ≈ 1 − D(15) ≈ 0 | −0.037 ⇒ D(15) = 1.037, bracketed by BROCA D(14) = D(16) = 1.019 (1 item) ✓ |
| cloze at best band | partial–full | partial | ≈ none | **R_cloze = 0.52** [0.00, 1.33] (116/285; after 105, before 126) — partial, NOT ≈ none: the one cell H_distributed mis-predicted |
| vision retention F at best band | reported | reported | reported | **F = 0.00** [0.00, 0.00] (hybrid 0/200; AFTER 62/200 = 0.31, BEFORE 0/200) |

## 3. Config record (R = restored fraction of the 54 lost items; paired item-bootstrap 95 % CI, 2000 draws, seed 1337)
| config | healthy keys | correct /285 | acc | R | 95 % CI |
|---|---|---|---|---|---|
| none (sanity = AFTER) | 0 | 80 | 0.2807 | 0.000 | exact |
| all (sanity = BEFORE) | 289 | 134 | 0.4702 | 1.000 | exact |
| ctrl_0_15 | 176 | 91 | 0.3193 | +0.204 | [+0.022, +0.413] |
| ctrl_2_8 | 77 | 78 | 0.2737 | −0.037 | [−0.178, +0.073] |
| ctrl_6_12 | 77 | 75 | 0.2632 | −0.093 | [−0.452, +0.154] |
| **band_16_22** | 77 | 81 | 0.2842 | **+0.019** | [−0.132, +0.145] |
| **band_16_25** | 110 | 80 | 0.2807 | **0.000** | [−0.208, +0.184] |
| band_19_23 | 55 | 79 | 0.2772 | −0.019 | [−0.130, +0.071] |
| band_14_24 | 121 | 76 | 0.2667 | −0.074 | [−0.220, +0.033] |
| solo_16 | 11 | 78 | 0.2737 | −0.037 | [−0.176, +0.063] |
| solo_17 | 11 | 77 | 0.2702 | −0.056 | [−0.220, +0.071] |
| solo_18 | 11 | 74 | 0.2596 | −0.111 | [−0.276, 0.000] |
| solo_19 | 11 | 79 | 0.2772 | −0.019 | [−0.113, +0.061] |
| solo_20 | 11 | 76 | 0.2667 | −0.074 | [−0.216, +0.020] |
| solo_21 | 11 | 77 | 0.2702 | −0.056 | [−0.231, +0.057] |
| solo_22 | 11 | 80 | 0.2807 | 0.000 | [−0.174, +0.140] |
| solo_23 | 11 | 76 | 0.2667 | −0.074 | [−0.234, +0.045] |
| attn_16_22 | 42 | 79 | 0.2772 | −0.019 | [−0.146, +0.091] |
| mlp_16_22 | 35 | 75 | 0.2632 | −0.093 | [−0.250, +0.019] |
| head (embed + lm_head + final norm) | 3 | 80 | 0.2807 | 0.000 | exact (per-item = AFTER) |
| tail_norm_16_25 (exploratory) | 113 | 78 | 0.2737 | −0.037 | [−0.278, +0.148] |
Anatomy bound in-run: 289 LM keys = 26 × 11 layer tensors + embed + lm_head + final norm;
`lm_head.weight` is tied to `embed_tokens.weight` (config TRUE, storage shared) and both are
bitwise identical across the pair (kept from PG in the BEFORE construction), so `head` is the
final norm alone. Roster CIs were computed by the pre-fix bootstrap; the MCQ pair loses 54 items
and no draw was degenerate (a degenerate draw would have aborted the roster), so they are
identical to what the fixed code produces.

## 4. Instrument cross-checks (all passed)
1. Sanity identities: `none` and `all` reproduce AFTER and BEFORE per item.
2. Wiring gate after every one of the 21 restores: the restored model reproduces AFTER per item.
3. Replication: healthy layers [0,15] inside the broken model is the same computation as BROCA's
   activation prefix-graft at L15; it lands on 91/285, R = 0.2037 — the artifact value to the item.
   The two mechanisms (hook vs weight copy) agree exactly.
4. Converse identity: [16,25] + final norm inside the broken model is BROCA's converse graft at L15;
   R = −0.037 ⇒ D(15) = 1.037, one item outside BROCA's D(14) = D(16) = 1.019 bracket.

## 5. Content axis (cloze) and skill retention (RefCOCO acc@0.5) at band_16_22 — tail job
| readout | AFTER (broken) | BEFORE (healthy) | hybrid band_16_22 | restored / retained |
|---|---|---|---|---|
| MMLU-MCQ letter (285) | 80 (0.2807) | 134 (0.4702) | 81 (0.2842) | R = 0.019 [−0.13, 0.15] |
| MMLU cloze, content (285) | 105 (0.3684) | 126 (0.4421) | 116 (0.4070) | R_cloze = 0.524 [0.000, 1.333]; 0.15 % degenerate draws, CI valid |
| RefCOCO acc@0.5 (testA, n = 200) | 0.310 [0.245, 0.380] | 0.000 | 0.000 [0, 0] | F = 0.00 [0.00, 0.00]; range 0.31 ≥ 0.15 (valid); repair-without-loss FALSE |
- The band_16_22 hybrid dissociates the two MMLU axes: the letter readout stays at the broken
  floor (1 item), while the content readout recovers 11 of the 21 lost cloze items (point 0.52; the
  CI spans 0 to > 1 because the cloze pair loses only 21 items — one item = 0.048 R). Journal S1
  item 10 predicted R_cloze < 0.5 (P 0.7): missed by one item; recorded as such.
- The same hybrid loses the fine-tune's own skill COMPLETELY: 0 of 200 RefCOCO boxes at IoU ≥ 0.5
  vs 62/200 for the released model. Replacing 7 mid-late decoder layers with base weights is not a
  neutral edit for the installed capability even though it is a null edit for the deleted one.
  Journal S1 item 11 (F < 0.3, P 0.4) landed. Vision anchors here are eager-attention numbers
  (AFTER 0.31 vs e4's sdpa-era 0.28 at n = 100); they are recomputed, not reused.

## 6. What this settles (within the frozen rules)
- **Activation-locality ≠ weight-locality for this pair.** BROCA's prefix-graft transition band
  [16,22] is where a HEALTHY prefix stops needing repair from the broken suffix; it is not where the
  weights that matter differ. Healthy [16,22] weights — or the whole healthy tail [16,25] — do
  nothing when fed the broken model's own layer-15 state. The "copy 7 layers" repair recipe is dead.
- The result is exactly the number BROCA's converse curve implied (D(14) = D(16) = 1.02: a
  broken prefix state poisons any healthy suffix); the pre-registered prediction (journal S1 item
  4–5, P 0.65 / 0.75) landed.
- The band transplant is asymmetric in what it touches: it cannot give the broken model back its
  deleted letter readout, half-returns the content readout, and takes away the installed vision
  skill entirely. "Skill retention" for a weight-level repair of this pair is 0.
- Both ends are needed: from BROCA, a healthy prefix must reach L21 to restore ≥ 0.6 and a healthy
  suffix must start at L≤4 (D(4) = 0.39) to restore ≥ 0.6 — the functionally relevant weight change
  spans roughly L3–L21, and no ≤ 11-layer contiguous block compensates from either side.

## 7. POST-HOC interpretation — hypothesis-to-kill, not a result
The band transplants fail precisely where BROCA's converse graft said they must: healthy late
layers cannot read the broken prefix's state. One reading is that the fine-tune did not install a
localized late defect at all, but drifted the representation FORMAT of the mid-stack (a seam
incompatibility between the broken prefix and healthy late layers) while leaving the content
recoverable (BROCA: cloze restores fully at L21 from a healthy prefix). That is NOETHER's gauge-drift
hypothesis (`2026-09-02_noether_spec.md`, pre-registered on the unmerged branch science/noether): if a linear seam adapter fitted at L≈15 lets healthy
late weights restore MMLU, the lesion is "format + reader", and a repair = healthy late weights PLUS
a seam adapter (NOETHER's aligned graft). If the aligned graft restores nothing, the damage is
genuinely distributed across L3–L21 and no local repair exists. Both outcomes are live; CARREL
cannot distinguish them and does not try.

## Chartered next (not run)
- NOETHER aligned graft at L10–15 (already pre-registered) now carries the decisive test.
- Non-contiguous transplants (e.g. healthy [3,8] ∪ [16,22]) only AFTER NOETHER, and only if it
  finds the seam is low-rank — otherwise they are a fishing expedition.
