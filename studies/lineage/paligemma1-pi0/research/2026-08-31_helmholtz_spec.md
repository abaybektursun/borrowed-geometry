# HELMHOLTZ — pre-registration (spec)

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

**Status:** DRAFT (pre-freeze). Not frozen until a tag + commit SHA + UTC are stamped in §0 and the
weight-free dry-run + reuse-ledger gates pass. Named for Helmholtz, who mapped the eye's blind spot.
**Branch/worktree:** `science/helmholtz` / `../ntm-frozen-gemma-helmholtz`.
**Parent docs:** `mats-application/ANGLE.md`; scoop verdict `mats-application/pricing/PAPERS.md` §18;
Phase-0 design `scratchpad/helmholtz_phase0.md`.
**Provenance rule (#6):** no number in the result may be quoted from prose/memory; each recomputes
from its artifact (run id + S3 path + SHA). Baselines only via the canonical path. Generation
firewall: PG1 (gemma-2b) and PG2 (gemma-2-2b) numbers never compared, only verdicts.

---

## 1. Question, hypotheses, falsification

**Question.** When a fine-tune drives MMLU multiple-choice to chance, does SAE/crosscoder model
diffing report the model's features as *preserved* — and if so, is that because the *knowledge* is
genuinely intact (only the answer-production *skill* broke), or because the crosscoder is too coarse
to detect the change at all?

**Decision.** Positive → the SAE-blindness program is real and worth building (novel per §18: the
bare dissociation is Bersia 2607.23379; the diffing-blindness is unclaimed). Coarse-null → the
honest, still-important claim inverts to "crosscoder diffing misses capability loss regardless of
kind." Knowledge-loss → the skill/knowledge split is not present on this model; pivot. Every branch
changes the next action, so the experiment is worth running (#1).

**Hypotheses** (mutually exclusive on the primary readouts):
- **H_skill** — knowledge intact (≥2 non-MCQ readouts on the same items at the chance checkpoint);
  crosscoder preserved because the representation is preserved; the break is in the reader.
- **H_lost** — knowledge genuinely gone; every readout drops together on the same items.
- **H_coarse** — the crosscoder reports preserved even for a genuine knowledge deletion (positive
  control); the instrument is insensitive, so "preserved" is uninformative.
- **H_artifact** — "cloze recovers" is a lucky format; the non-MCQ readouts do NOT converge.

**Falsification table.**
| hypothesis | observation that kills it |
|---|---|
| H_skill | same items fail on cloze AND probe AND reasoning-use at the chance checkpoint |
| H_skill (novel leg) | crosscoder does not move for the genuine-knowledge-deletion positive control |
| H_lost | the same items survive on ≥2 non-MCQ readouts |
| H_coarse | crosscoder moves for genuine deletion but not for the skill loss |
| H_artifact | cloze, probe, reasoning-use all converge on knowledge-present |
| "break is in the reader" | no localized component restores MCQ; crosscoder also changes upstream of it |

## 2. Estimand (ICH E9) + instrument identity

- **Population.** Models in ONE base generation (PG1/gemma-2b unless recon says otherwise): an intact
  base, a skill-loss model (MCQ chance, knowledge verified intact), a genuine-knowledge-loss model
  (all readouts at floor), and — corroboration — the 24 same-init fine-tunes.
- **Contrast (primary).** crosscoder feature-preservation(skill-loss) − crosscoder
  feature-preservation(knowledge-loss), paired by crosscoder site/feature.
- **Variable.** the banked crosscoder preservation metric — [BIND: exact metric + function from
  TESSERA, e.g. shared-feature fraction / per-feature retention / diff score].
- **Intercurrent events.** crosscoder fidelity (FVU / loss-recovered) reported so "preserved" is
  scoped to the resolved-feature subspace (dark-matter caveat, Engels 2410.14670).
- **Summary.** paired difference, bootstrap 95% CI (10k resamples), FDR across sites. H_skill ⇒
  preservation(skill-loss) ≫ preservation(knowledge-loss); H_coarse ⇒ both high, difference CI spans 0.
- **Instrument identity (#13, to bind + grep-verify at freeze):**
  - MMLU MCQ score — [BIND: `text_eval.py::mmlu_accuracy` signature + return].
  - MMLU cloze score — [BIND: `text_eval.py::mmlu_cloze` signature + return]; forward-condition
    parity with MCQ (same image/blank-image condition).
  - probe readout — [BIND: exists? else NEW: linear probe on layer-L residual, trained on base,
    applied to the loss model; per-item paired].
  - reasoning-use readout — [BIND: NEW: multi-hop items where the target fact is an intermediate step].
  - crosscoder preservation — [BIND: TESSERA instrument + banked per-model retention artifact].
  - alignment key: per-item hash so MCQ/cloze/probe/reasoning are paired by item.

## 3. Design + MDE

**MDE (cheapest decisive, #11).** The paired multi-readout knowledge test at the MMLU-chance
checkpoint: kills the thesis cheapest if knowledge is gone (H_lost) or readouts diverge (H_artifact).
Run on a checkpoint where MCQ-at-chance is already established, NOT a deep-lineage one known to
consume content.

**Primary novel contrast.** crosscoder preservation for skill-loss vs genuine-knowledge-loss
(positive control) — decisive between H_skill and H_coarse, either outcome publishable.

**Corroboration (not the MDE).** (a) population: does the crosscoder miss the same skill loss across
the 24 fine-tunes; (b) lineage: blind across hops while behavior degrades; (c) SAE-vs-transcoder:
does a transcoder catch what the SAE missed; (d) reader localization: component patch restores MCQ,
crosscoder preserved upstream / changed downstream.

**Offline-first.** If TESSERA banked per-model crosscoder retention AND REPRICE/PCR banked MCQ+cloze
on the same PG1 models, the primary contrast is minable from artifacts at ~$0 (VESALIUS precedent).
Any readout not banked is a light GPU eval via `pg run` (g6e.xlarge). No current-model work (Gemma 4
weights unseeded — out of autonomous scope this session).

## 4. Data — [BIND after recon]
Manifest with content hashes + sizes: the base checkpoint, the skill-loss checkpoint, the
knowledge-loss checkpoint, the 24-FT delta manifest, the TESSERA crosscoder artifact(s), MMLU items
(same set across readouts). Discovery/confirmation split: item-level sha1 bucket (~25% sealed) for
any tuned threshold; the primary contrast is a single frozen comparison (no tuning) so it reads on
the full set. Forward-condition parity across readouts. Contamination: MMLU items are eval-only.

## 5. Controls (each gates one claim)
- **Positive control** (gates "crosscoder is sensitive") — genuine-knowledge-deletion model; crosscoder
  must move. Decisive; without it the claim is H_coarse.
- **Null/matched-random** (gates "skill-loss localization is real") — random-data fine-tune; random
  component patch.
- **Shuffle** (gates "paired dissociation is not arithmetic") — item-id shuffle collapses it.
- **Convergence** (gates "knowledge not format-luck") — ≥2 non-MCQ readouts agree.
- **Fidelity report** (gates coarseness) — crosscoder FVU / loss-recovered stated with every
  "preserved".

## 6. Metrics + frozen decision rules (calibrated on control data only, #2)
- Skill-loss present ⟺ MCQ ≤ [BIND chance+δ, δ from control] AND (cloze AND probe) ≥ [BIND
  retained-threshold from base]. 
- Crosscoder "preserved" ⟺ preservation ≥ [BIND threshold from base-vs-base/seed-diff null].
- Crosscoder "moved" ⟺ preservation < that threshold with paired-bootstrap CI excluding it.
- Primary verdict: H_skill if preserved(skill-loss) ∧ moved(knowledge-loss); H_coarse if
  preserved(both); H_lost if the MDE shows knowledge gone on the skill-loss model.
All thresholds set on base/seed-diff/matched-random data BEFORE the loss-model contrast is computed.

## 7. Statistical plan
Paired bootstrap 95% CIs (10k) on every reported number; BH-FDR across crosscoder sites/features;
effect vs the seed-diff null, never vs zero; stability across ≥2 crosscoder widths/layers where
banked. Any promoted-from-discovery threshold tested once on the sealed item half.

## 8. Threats-to-validity budget
| threat | effect | mitigation |
|---|---|---|
| crosscoder coarse (H_coarse) | "preserved" uninformative | positive control + report FVU/loss-recovered |
| cloze is a format artifact | false "knowledge intact" | convergence: probe + reasoning-use required |
| generation firewall breach | invalid cross-gen compare | all three models + crosscoder in ONE generation |
| deep-lineage content consumption | H_lost mistaken for the setting | choose a checkpoint with MCQ-chance/cloze-high established |
| GQA/position-0 read defects (VESALIUS) | void per-position claims at o_proj_in | avoid that site; read q_proj-input |
| single seed | unstable | ≥2 seeds where compute allows; label single-seed arms |

## 9. Blind protocol + runbook + session plan
1. **Preflight (#12, first step):** reproduce ONE known banked number (e.g. REPRICE MCQ or TESSERA
   retention) on the real artifact/weights to prove wiring.
2. Freeze thresholds on control data (§6).
3. Controls before contrast: seed-diff null, matched-random, shuffle, fidelity.
4. Primary contrast; then corroboration arms.
5. Unblind once → fill the §11 grid.
**Session plan.** Session 1 (offline): preflight + mine banked TESSERA/REPRICE/PCR artifacts for the
primary contrast (≤2 instruments). Session 2 (light GPU): any missing readout eval + the positive-
control crosscoder run. Session 3: corroboration (24-FT population, transcoder, localization).
A session ends only at an arm boundary and writes a HANDOFF (ledger, open jobs, next action). Every
status report's first line = run/unrun/parked over the full arm roster.
**Autonomy.** Blocked path → pivot to the pre-specified branch (§ pre-mortem in phase0), never halt;
document in the journal first.

## 10. Artifacts + figures
`metrics.json` (every number the figures cite), `controls.json`, per-item paired parquet, `run.log`
+ append-only `events.jsonl`, artifact registry (figure/number → script + input hash +
DISCOVERY/CONFIRMATORY tag). Figures: (1) headline — crosscoder preservation for skill-loss vs
knowledge-loss with the seed-diff null overlaid; (2) the multi-readout dissociation, same items;
(3) crosscoder fidelity (FVU/loss-recovered) context. Each: CI bars, null overlaid, plain-language
title, provenance footer.

## 11. Pre-registered prediction grid (fill at unblind)
(as in `scratchpad/helmholtz_phase0.md`; ported verbatim at freeze)

## 12. Compute budget
Session 1 offline ≈ $0 (artifact mining). Session 2 ≤ ~2 GPU-h on g6e.xlarge (evals + one crosscoder
pass). Session 3 ≤ ~4 GPU-h. Hard ceiling this program: [BIND] GPU-h; self-terminating jobs, $0 idle.

## Reuse ledger (NEW vs REUSED — verified against the tree 2026-08-31)
- REUSED `infra/pg/text_eval.py::mmlu_accuracy` (:65), `mmlu_cloze` (:517), `mmlu_blankimg` (:156) —
  MCQ letter / cloze content / blank-image. Verified present.
- REUSED `infra/pg/delta_crosscoder.py::{decoder_norms, CrosscoderFeatureStats, classify_features}`
  and `infra/pg/tessera_crosscoder.py::{train_crosscoder, code_stats, fvu, pair_fractions}` — verified.
  CAVEAT (Session-1 Result 2): the `emergent` leg is instrument-void; the confirmatory arm MUST add a
  validated positive control (`diff_metrics.plant_direction`) and report FVU.
- REUSED positive-control + shuffle null: `infra/pg/diff_metrics.py::{plant_direction, make_shuffled_delta}` (verified).
- REUSED reconstruction patch-back concept `infra/aws_pg/jobs/tessera_c2.py` — but it ran a
  `[flat,flat]` no-op (fix-result AF-6); the confirmatory arm must FIX the bug and swap the VQA
  battery for the MMLU readout. Treat as NEW work on a REUSED skeleton.
- REUSED offline job pattern `infra/aws_pg/jobs/tessera_aggregate.py` (`--no-weights --type r7i.2xlarge`)
  and weight-free gate pattern `infra/aws_pg/jobs/tessera_offline.py`.
- NEW: MMLU-targeted crosscoder-blindness job (`infra/aws_pg/jobs/helmholtz_confirm.py`) + pure core
  (`infra/pg/helmholtz_core.py`) — trains a crosscoder on a text checkpoint pair AND runs
  mmlu_accuracy+mmlu_cloze on the same checkpoint, with plant-direction positive control + FVU report.
  Weight-free dry-run REQUIRED before freeze of the confirmatory arm.
- NEW: probe readout (linear MMLU-knowledge probe) and reasoning-use readout — build only if the
  cloze+MCQ contrast is ambiguous (pre-mortem convergence control).

## Generation binding (firewall)
- Offline EXPLORATORY arm (Session 1, DONE): PG1/gemma-2b, TESSERA Arm-X banked metrics. Result:
  `2026-08-31_helmholtz_session1_result.md`.
- Confirmatory CONFIRMATORY arm (Session 2, GPU): PG2/gemma-2-2b — the REPRICE generation where the
  MMLU MCQ-vs-cloze dissociation is established (`studies/lineage/paligemma2/research/
  2026-06-15_reprice_*`). Needs: a skill-loss checkpoint (REPRICE "deleted": MCQ chance / cloze
  retained) and a knowledge-loss checkpoint (all readouts at floor), same base gemma-2-2b (SEEDED),
  a crosscoder at 1-2 text layers. Verify these checkpoints are banked on S3 before launch; if not,
  the deletion fine-tune is a prepended build step. NEVER compare PG1 and PG2 numbers.
