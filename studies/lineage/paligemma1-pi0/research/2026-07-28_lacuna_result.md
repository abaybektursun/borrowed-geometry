# LACUNA — result

> **Status: EXECUTION IN PROGRESS.** Sections 1–4 (question, setup, method, threats) are written
> and carry no numbers. Section 5 (results), section 6 (the §11 grid) and section 7 (verdicts) are
> filled from `scripts/lacuna_tables.py`, which renders every number straight from the banked
> artifacts — no value in this document is typed by hand. Nothing is asserted here until its arm's
> gates have passed and the confirmation half has been scored once.

Spec: [`2026-07-27_lacuna_program_spec.md`](2026-07-27_lacuna_program_spec.md) · sha256
`9964d5d616f99da83873ce3d72d89bb3590b52e975bc9ffb5934dd35e6ac6214` · frozen 2026-07-28T00:12:34Z
on `science/lacuna` @ `c97f7b2`, tag `lacuna-freeze-program-2026-07-28`.
Journal: [`2026-07-28_lacuna_journal.md`](2026-07-28_lacuna_journal.md).

---

## 1. The question

The program's mission sentence — *what changes and what is preserved as we fine-tune
production-grade models* — was audited on 2026-07-27 as a hop × axis matrix over
`gemma-2b → paligemma-3b-pt-224 (PG1) → π0 / π0.5`. The audit found the coverage lopsided: the
*preserved / destroyed* half of the sentence is deep on the text axis, and the *changed / installed*
half is nearly empty. In particular:

- nobody had asked whether the VLA hop consumed the **multimodal** capability (cells 5C/5D-mm) —
  every deployed-policy readout to date is text;
- the install contrast `gemma-2b → PG1` had **no pre-point** (cell 5A) — PG1's VQA number was a
  level, not a contrast;
- the cloze readout, the one that distinguishes *content* from *letter-readout*, **skipped PG1**
  (cell 4A-cloze), so the deployed policies had never been scored against the stage they came from;
- the **vision tower** was planned as an axis on day one and never measured (cells 8A–8D);
- control was never measured **on-chain** (cells 5C/5D-action) — only an off-chain finetune point.

LACUNA fills every fundable cell in one program and documents an explicit unblock gate for each one
it declines.

## 2. Setup

**The measured object is the lineage map itself.** Three arms:

**Arm 1 — THE LADDER.** One shell (the PG1 VLM architecture, eager attention, one processor, one
prompt per task, greedy decode), one battery, every lineage stage. Rows:

| row | what it is | role |
|---|---|---|
| R1 | `gemma-2b`, question-only text forward | the pure language prior |
| R2 | STITCH-0: SigLIP-so400m release + Frobenius-matched **random** projector + `gemma-2b` decoder (2 seeds) | the install pre-point |
| R3 | PG1 native-in-shell | **CEILING** + shell identity |
| R4 / R5 | π0 / π0.5 re-shelled (vision tower + projector + 18L LM + own tied `lm_head`) | the unknown |
| R4b / R5b | the same policy VLM under PG1's embedding table | the interface control |
| R6 | PG1 LM + per-matrix Frobenius-matched Gaussian ΔW of the **PG1→π0** hop | **FLOOR** (achievable damage) |
| R6′ | the same, matched to the **PG1→π0.5** hop | post-freeze sensitivity floor |
| R7 | PG1 LM matrices → std-matched Gaussian | scale zero (ordering check) |

Battery: VQAv2 soft accuracy, COCO CIDEr-D, TextVQA ANLS, RefCOCO acc@0.5 IoU — every multimodal
row run **paired {real image, gray-128 image}** on identical items in identical order — plus the
text battery (MMLU-MCQ letters, MMLU cloze content, read-from-passage, wikitext ppl) through the
own-embed / swap-back text shell.

Readout: **S = (score − FLOOR)/(CEILING − FLOOR)**, item-paired bootstrap, and
**Δ_perception = acc(real) − acc(gray)**, paired per item. Δ_perception is the discriminator the
text program never had: it separates *the capability is gone* from *the re-shell forward is OOD*,
because it asks whether image information still **flows** regardless of how much task score
survives.

**Arm 2 — the weight/geometry census** (cached weights, mostly CPU): the vision tower byte-compare
across the VLA hop and its subspace profile against an analytic matched-rotation null (2a); PG1's
vision tower against the SigLIP release (2b, assumption-gated exploratory); the `gemma-2b → PG1` LM
ΔW rank/depth profile against a Frobenius-matched random-ΔW band (2c); text-geometry preservation
across the install (2d); the VLA-hop raw-ΔW census (2e, exploratory, every out-of-span number
labelled RAW); and the embedding-table census (2f).

**Arm 3 — CONTROL-SAV**: LIBERO-Spatial savings for U1 π0, U2 π0.5, U3 PG1-backbone + fresh action
expert, U4 random-init VLM + fresh expert, fine-tuned through lerobot's own harness at two nested
budget points × 2 seeds, gated by an F0 feasibility preflight with pre-registered pivots.

## 3. Method — what makes each number interpretable

- **One shell, verified.** G2 requires the shell to reproduce the invcore-FUNC blank-image wikitext
  ppl anchor digit-exactly on every model load; P1 requires the July multimodal collateral read and
  the LACUNA ladder read to agree on the same items in the same job.
- **Every floor has a ceiling.** R6 is the achievable-damage floor and R3 the ceiling; the null band
  θ_null is the S a floor row scores *against itself* (split-half), and it carries a saturation
  guard — if θ_null swallows the retained band, the labels VOID rather than report.
- **Gates before flags.** G1 → G2 → G3 (per-task power) → G4 (does the shell read the image at all)
  → labels → G5 (the pre-committed scope cap) → BH. Status flags are computed last, mechanically.
- **Discovery / confirmation.** Every item is assigned by the parity of its full content hash;
  all tuning happens on the discovery half and control rows, and the confirmation half is scored
  once.
- **Controls that can fail.** N1 (the floor must bite), N2 (scale zero must sit below the floor),
  N3 (the random projector must not leak), S1 (answer permutation must collapse every scorer),
  S2 (caption permutation must collapse CIDEr), G (the gray-paired forward). Each has a named
  FAILURE signature and a VOID branch.

## 4. Threats carried, and what bounds each

| threat | direction | what bounds it |
|---|---|---|
| the re-shell forward is OOD for policy weights (the RFP limit) | over-reads consumption | Δ_perception; the pre-committed G5 scope cap; the R4b/R5b interface control |
| the policies' own embedding distorts IO | biases the policy rows | own-embed primary + PG1-embed control row + the 2f embedding census |
| a gray image is not a no-image control (prior leaks through the projector) | under-reads Δ_perception | R1 question-only bounds the pure prior; both are always reported |
| the stitch retains PG1's extended-vocab embedding (AMENDMENT-A4) | inflates the pre-point | **Δ_install is reported as a LOWER bound on the install** |
| R6 is matched to π0's ΔW but also floors π0.5 | anti-conservative for π0.5 | R6′, the π0.5-matched floor, reported beside the frozen primary |
| the policy processor / resolution differs from PG1's | under-reads policy perception | the PG1 processor is the fixed instrument — disclosed as shell scope |
| the text axis has almost no range with PG1 as ceiling (AMENDMENT-A10) | would manufacture a verdict | S reported against **both** PG1 and base gemma-2b, each with its own power gate; the text axis carries no confirmatory weight |
| LIBERO env fragility | Arm-3 crashes | EGL-before-CUDA; lerobot's own harness; F0 + pre-registered pivots |

## 5. Results

_Filled from `scripts/lacuna_tables.py` at unblind._

## 6. The §11 prediction grid

_Filled at unblind, whatever lands._

## 7. Verdicts

_Written only after §5 and §6, and only for arms whose gates passed._
