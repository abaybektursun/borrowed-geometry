# HELMHOLTZ — Session 2 journal (live; confirmatory GPU arm)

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

## 2026-09-01 — build + smoke, autonomous
- Built confirmatory instrument core `infra/pg/helmholtz_core.py` (linear_cka + crosscoder
  preservation verdict + plant positive-control gate + adjudicate); weight-free dry-run PASS
  (CKA identical=1.0/noise=0.9999/indep=0.114; H_skill/H_coarse/H_lost separated). Commit 45e2ce22.
- Built GPU job `infra/aws_pg/jobs/helmholtz_confirm.py` (commit 649545b5). Launched IDENTITY-pair
  smoke → `results/helmholtz_smoke` (gemma-2-2b vs itself, layer 12, n_per_subject 2).
- Smoke validated legs (artifact `results/helmholtz_smoke/out/metrics.json`):
  - CKA = 1.0000 (10,265 paired tokens, d=2304). Primary diff signal wired.
  - Real crosscoder: survival 1.0, lost 0, emergent 0, **fvu 0.027 (NON-DEGENERATE** — unlike
    TESSERA's VLM crosscoder which hit exact 0.0000), verdict PRESERVED-INSIDE-IDENTITY-BAND. dict
    36864, k=100, 1000 steps (smoke cap).
  - Plant control [3] + MMLU [4]: pending at time of writing.
  - Benign: `dictionary_learning.trainSAE` emits a `NoneType len()` notice at end-of-training
    validation (no val set); caught inside the library; our code stays try/except-free.

## Real-run design (LOAD-BEARING — verified in the tree)
- **Skill-loss pair needs NO training.** `infra/pg/diff_harvest.py::build_before_after(device,
  pg_key="PG", attn_impl=...)` returns (pg_after, pg_before, proc, paths, image_token_index, gate):
  AFTER = PaliGemma-2 as released (text MMLU-MCQ at chance per REPRICE/W11 = the DELETED/skill-loss
  state), BEFORE = PG2 with the LM decoder reset to base gemma-2-2b (has MMLU). Weight-swap only.
  Fail-loud gates inside: swapped decoder differs; vision+projector+embed bitwise-identical; forwards finite.
- **TRAP: MMLU scoring on PaliGemma-2 must use `attn_impl="eager"`** — sdpa mishandles PG2's
  prefix-LM bidirectional mask → wrong logits/ppl (reference_paligemma_sdpa_wrong_forward; latloc §4).
  Residual HARVEST may use sdpa; the MCQ/cloze SCORING forward must be eager.
- Real mode must run MMLU (accuracy + cloze) on BOTH before and after to compute behavior_drop and
  confirm cloze retained on the after (the skill-loss) model. Expected (REPRICE): after MCQ ≈ chance,
  after cloze ≈ retained → skill loss; before MCQ ≫ chance.
- Frozen adjudication (helmholtz_core.adjudicate): H_skill if CKA high ∧ MCQ destroyed ∧ cloze
  retained ∧ crosscoder PRESERVED ∧ plant fires; H_coarse if plant fails; H_lost if cloze also drops.

## Next action (after smoke [3]/[4] validate)
1. Add `--real` mode to helmholtz_confirm.py: source the pair via `build_before_after` (attn eager for
   scoring), run MMLU on before+after, keep the crosscoder + plant + CKA legs unchanged.
2. Weight-free re-check of any new pure logic; then launch full run (n_per_subject full, CC_TRAIN_STEPS)
   → `results/helmholtz_real` via `pg run g6e.8xlarge,p5.4xlarge`. Reconciler surfaces completion.
3. Adjudicate; write result doc; fill the spec §11 prediction grid.

## 2026-09-01 — smoke complete (STATUS exit=1, wiring_valid=false, self-terminated, $0 idle)
Artifact: `results/helmholtz_smoke/out/metrics.json` (elapsed 661s on L40S).
- CKA=1.0 (identity) ✓ ; MMLU acc=56.14% cloze=47.37% (n=114, gemma-2-2b text) ✓ ; real crosscoder
  fvu=0.027 non-degenerate ✓.
- **Plant positive control FAILED** (`positive_control_fires=false`): crosscoder trained on
  (acts_after, acts_after+plant) reads survival=1.0/lost=0/emergent=0 — it learns a SHARED code for
  the planted direction, so it cannot flag the change. This is intrinsic to training-on-the-pair and
  REPLICATES the TESSERA crosscoder-counter degeneracy on fresh text. The job correctly flagged
  wiring_valid=false (fail-loud working).
- **DECISION (consistent with frozen spec — CKA already named the robust primary signal):** pivot the
  confirmatory arm to CKA as primary diff instrument; report the crosscoder feature-counter as
  VOID-INSTRUMENT (fails its own positive control). Stronger, honest result: two model-diffing
  methods, both blind to the change, one provably so.
- Real-run positive control switches to CKA: CKA(before, planted-before) MUST drop < ~0.9 (proves CKA
  is sensitive), so CKA≈1 on the real skill-loss pair means genuinely-preserved, not insensitive.

## 2026-09-01 — confirmatory run COMPLETE (after MMLU-crash fix + capacity wait)
- iter1 crashed at MMLU ([HELM][4]) — extracted LM trunk has no .logits; fixed to score full PG2 via
  mmlu_blankimg (eff12407). iter2 relaunch failed on G-quota (prior instance shutting-down). Waited
  for quota, relaunched (i-03a4ed75) — STATUS exit=0, wiring_valid=true, 719s, $0 idle.
- RESULT (artifact-verified, `results/helmholtz_real`): MCQ 47.0%->28.1% (drop 0.86, near chance);
  cloze 44.2%->36.8% (drop 0.38); CKA 0.59 (rep moved); CKA control fires; crosscoder "PRESERVED" at
  fvu 8.6 (blind). Verdict AMBIGUOUS by the frozen rule.
- CONFIRMED: crosscoder-blindness (Result 1) on text, 3 ground-truth cross-checks. PARTIAL: skill hit
  2.2x harder than content, but install moved the representation -> not a clean H_skill (reported straight).
- Result doc: `2026-09-01_helmholtz_session2_result.md`. Successor charted: readout-only fine-tune
  (low CKA change, high MCQ drop) to isolate the clean dissociation.

## 2026-09-01 — SUCCESSOR arm run + unblinded (branch science/helmholtz-successor)
- Prereg frozen pre-run (a81ca4b6): shuffled-label LoRA (r16, n2000, lr5e-6) should break letter
  binding (MCQ drop>0.5) with content untouched (cloze<0.2) and representation preserved (CKA>0.9).
- OBSERVED (`results/helmholtz_successor/out/metrics.json`, 810s, $0 idle): MCQ 52.98->46.67%
  (drop 0.226) — KILLER #1 FIRED (dose too weak; train CE stuck at ln4). Cloze 47.02->48.77%
  (drop 0.0). CKA 0.99979. CKA plant control FAILED (0.9991 vs 0.734 in Session-2) -> frozen rule
  returns VOID-INSTRUMENT; no H_skill claim. Exploratory: the split runs the predicted direction
  (MCQ -6.3 pts, cloze +1.75) — direction-consistent, no confirmatory weight.
- Chartered (not run, honoring the freeze): plant-dose calibration vs the activation spectrum;
  then a shuffled-label dose ladder gated on train-CE < ln4.
