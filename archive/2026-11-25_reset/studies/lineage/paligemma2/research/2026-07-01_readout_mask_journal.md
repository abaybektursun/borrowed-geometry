# RMASK — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Companion to the frozen prereg `2026-07-01_readout_mask_prereg.md` (slug `rmask`). Lab-notebook, not a
machine log: what changed · why · what's now open. Appended at every milestone, never backfilled in batch.
Predictions are recorded BEFORE the confirmation contrast is unblinded (anti-HARKing / blind-analysis
provenance, prereg §9).

---

## 2026-07-01 — FREEZE (worktree `../ntm-frozen-gemma-rmask`, branch `science/rmask` off `science/flens`)

**What.** Froze the RMASK substrate: `infra/pg/rmask.py` (pure numpy core), `infra/aws_pg/jobs/rmask_cell.py`
(GPU harvest + sklearn probe), `infra/aws_pg/jobs/rmask_figures.py` (F1–F4), and the prereg. Branched off
`science/flens` (not main) because RMASK reuses the FLENS/LATLOC/LATABLATE harvest infra
(`diff_harvest.build_before_after`, `latloc_cell._capture` / `build_confirmation_items`,
`text_eval.mmlu_blankimg`, `w16_probes.is_grid_subset`/`is_confirmation`, `gemma_scope.resolve_gemma2_layers`).

**Why this study.** After five studies that all probed the deleted−intact DIFFERENCE for
removability/sparsity/predictability (all NO), RMASK reads the DELETED residual ALONE: is the gold MMLU
answer still linearly PRESENT at L16 (a readout MASK of preserved computation) or gone by mid-stack (a
LOSS)? A frozen linear probe judged against an intact-L16 CEILING (+ fail-fast preflight), an early-layer
L_e=4 FLOOR, and a shuffled-label NULL — the triangle that makes NO outcome instrument-ambiguous.

**Pre-freeze code audit (verified the reuse ledger against the tree; two defects fixed while still DRAFT).**
1. `_capture(model, layers, layer_idxs, ids, am, pv)` confirmed multi-layer one-forward, returns `{L: (b,T,d)}`;
   the cell reads `cap[L][:, -1, :]` (last-token). ✓
2. The **masking-gap pairing** is aligned by construction, not just length: `mmlu_blankimg` and
   `build_confirmation_items` both iterate `sorted(test_by_subj)` → rows → `[:n_per_subject]` → the SAME
   `is_confirmation` sha1 hash filter, identical recipe. The cell's length-assert is a cheap guard on top. ✓
3. `pg_after`/`pg_before` are `PaliGemmaForConditionalGeneration` directly (not wrappers) → `align()`'s
   `get_output_embeddings().weight[letter_ids]` and `mmlu_blankimg(pg_after,…)` are both valid; `.model.
   language_model` is the nested decoder for the hooks. ✓
4. **FIX (defect):** `data_eff` re-ran 5-fold CV per subset; at `ntr=25` an unlucky draw (a class with <5
   members) makes `StratifiedKFold` raise → the run would die AFTER the expensive harvest. Now the
   data-efficiency curve holds **C fixed at the headline-selected C** across sizes (only train size varies —
   the correct isolation for a data-efficiency curve, and crash-proof). Spec §6/§10-F3 tightened to match.
5. **FIX (blind):** the `H_partial` branch used `not near_ceiling` (looser) where prereg §6 says deleted
   CI-hi `< intact−γ` (clearly below). Code aligned to the spec so the frozen decision rule ≡ the code.

**Weight-free validation (§13 gate, local).** All three modules compile; the pure numpy `dry_run()` passes
all 6 checks post-edit (ceiling 1.0, floor 0.232, shuffled-null 0.249, mask-vs-loss separates 1.0/0.228,
bootstrap brackets, saturation 1.0, readout-alignment aligned≈1/orthogonal≈0). The on-box sklearn dry-run
(real `LogisticRegression`) is re-run next from the frozen worktree before the GPU launch.

**Predictions BEFORE unblinding (my honest prior; held loosely — the probe adjudicates, no favourite).**
The banked picture (recompute at analysis time): the deletion is ~78% a generic near-rank-1
readout-saturating shift (LATABLATE) over content that is item-specifically restorable (LATLOC ΔRF 0.365)
and partially preserved (cloze +57% above chance, MCQ −9%). If the *answer* tracks the *content*, the
deleted-L16 probe should beat both the model's own (saturated) MCQ and the surface floor, but sit somewhat
below the intact ceiling → **H_partial, leaning mask** is my modal prior. The two poles are live: a
near-ceiling decode → H_mask (a frozen probe recovers the "deleted" capability); a floor-level decode →
H_loss (answer-selection gone by L16, cloze uses a later pathway). The identification triangle makes each
outcome interpretable, so I am NOT invested in the middle — I expect to report whatever the gaps say.

**Open.** (a) on-box sklearn dry-run green from the frozen SHA; (b) the GPU harvest + probe run
(fail-fast preflight is the first in-run step — intact-L16 CV ≥ chance+δ, else pivot 16→20→12→25→8);
(c) critic → figures → result doc filling the §11 grid.

---

## 2026-07-01 — RUN COMPLETE + critic pass → VERDICT = H_loss (my pre-registered prior was FALSIFIED)

**Run.** g6e.8xlarge (L40S), s3://…/results/rmask/out/rmask.json, frozen SHA 2095c0d. Weight sync + eager
loader OK; firewall 26==26; decoder-swap gate 0.164 (models distinct). All numbers below RECOMPUTE from
rmask.json — do not quote this prose as a source.

**Instrument checks (the identification triangle held — no instrument-ambiguity).**
- Premise confirmed on the sealed set: deleted MCQ 0.232 ≈ chance (the "deletion"); intact MCQ 0.449.
- Preflight PIVOTED L_head 16→20 (per the frozen order): intact-L16 CV 0.313 < chance+δ=0.35; intact-L20
  CV 0.420 clears it. Instrument valid at L20. (The conclusion is layer-invariant — see profile.)
- Ceiling: intact-L20 probe 0.438 ≈ the intact model's OWN MCQ 0.449 → the probe reads ~all the linearly
  available answer signal (positive control holds).
- Shuffled null: 0.253 (seeds 0.248–0.256) ≈ chance → NOT memorization/artifact.

**Verdict = H_loss.** The gold MMLU answer is NOT linearly decodable from the DELETED model's last-token
residual at ANY probed depth (deleted acc flat at chance: L2..L25 = 0.259/0.266/0.282/0.280/0.266/0.265/
0.266), while the intact probe BUILDS with depth (0.259→0.352→0.438→0.460). Headline @L20: deleted 0.265
[0.255,0.275]; computation gap (vs L4 surface floor) −0.00 [−0.014,0.013] (AT the floor); ceiling gap
0.173 [0.159,0.188] (far below the validated ceiling); masking gap 0.033 [0.019,0.047] (≪ δ).

**Critic pass (scrutinised harder BECAUSE it is decisive).**
1. Robust across all 7 layers (deleted flat at chance; holds at L16 too) → the L16→L20 pivot does not
   manufacture it.
2. The masking-gap whisper (0.033, excludes 0) is NOT preserved computation: deleted-MCQ (0.232) sits
   *below* chance while a fitted probe reaches chance (0.265); comp_gap ≈ 0 confirms no mid-stack signal
   above the surface floor. Reported as such, not as a trace of masking.
3. Data-efficiency corroborates: deleted probe flat at chance for EVERY train size (25→all) → not a data
   limit, the signal isn't there. (sat_index 0.871 is near-chance/near-chance = n/a, as the spec said for
   H_loss.)
4. Readout-alignment null for both models (0.017 = random null) — the rough cross-layer L20→final-unembed
   proxy is uninformative at this depth gap; NOT load-bearing (verdict rests on the decodability triangle).

**My prediction was wrong — recorded plainly.** I pre-registered H_partial-leaning-MASK (banked 78%-generic
/ 22%-item-specific picture). FALSIFIED: the item-specific residual content is not a linearly-decodable
ANSWER. A caught wrong-prior is the process working (CLAUDE.md §1: scrutinise the elegant unification harder).

**Reconciliation with the banked lineage (recompute at analysis time).** LATLOC restored the answer by
patching the INTACT residual into the deleted stream (ΔRF 0.365) — injecting signal, NOT reading it from the
deleted residual, which RMASK shows carries none linearly. LATLOC cloze +57% is a DIFFERENT readout
(generative recognition), not the 4-way MCQ answer at the readout position. So the banked "content preserved"
model is revised to **content-recognition preserved (cloze) but MCQ answer-selection not linearly present by
mid-to-late stack** — exactly the H_loss branch's pre-specified revision (prereg §1.4 / §6 exit).

**Honest scope (goes in the result doc).** H_loss here = *not LINEARLY decodable at the last-token readout
position*, judged vs a validated ceiling + chance null. It does NOT establish information-theoretic absence:
a non-linear / other-position readout or sample-efficient re-learning could still recover it (consistent
with the elicitation/"deleted capability recoverable" literature). H_mask — the answer sitting there
linearly for a frozen probe to read — is FALSIFIED. The frozen-probe reuse path is closed (a real negative).

**Open → §6 exit (H_loss branch).** The removability/presence question is DONE. Next is the content-vs-
selection dissociation (does cloze use a later/answer-conditioned pathway; layer-resolved death of MCQ
selection). NOT another decomposition of the deleted−intact difference.

---

## 2026-07-01 — CLOSEOUT (figures + result doc + index; thread CLOSED)

- **Figures.** F1–F4 rendered on r7i.2xlarge (`results/rmask_figs`, exit=0), pulled to `figs/rmask_F*`.
  F1 (mandated decodability×depth sweep) verified visually: deleted-probe flat at chance across all 7
  layers, intact-probe builds to the ceiling; chance/MCQ/floor/null overlays + L_head marker all present,
  Okabe-Ito, SHA-stamped. F2 (gaps) verified: intact ceiling alone above chance, deleted/floor/MCQ/null
  clustered at chance.
- **Result doc.** `2026-07-01_readout_mask_result.md` — §11 grid filled 1:1 (every cell lands on its
  H_loss prediction). Cite-verify pass (claim-level, quotes recorded): Alain & Bengio 2016 (linear probes);
  Belrose et al. 2023 tuned lens (arXiv:2303.08112, verified affine-decode quote); Zhou et al. LIMA
  (arXiv:2305.11206, verified superficial-alignment quote); Deeb & Roger unlearning-recoverability
  (arXiv:2410.08827, verified obscure≠eliminate) — all **consistent-with**, none **predicted-by**.
- **Index.** `RESEARCH_INDEX.md` (table row + Clean-negatives spine + Codes registry) and `README.md`
  (narrative paragraph) both updated — kept in sync (they drift).
- **Provenance.** Committed specific files on `science/rmask`; both GPU/CPU instances self-terminate
  (zero-idle). Artifact `results/rmask/out/rmask.json` @ frozen SHA 2095c0d.
- **Verdict banked: H_loss.** The LATLOC→LATABLATE→FLENS→RMASK removability/presence thread is CLOSED.
  A pre-registered prior (H_partial-mask) was falsified and reported plainly — the process working.

**Post-hoc figure-honesty fix (F3/F4).** On re-verifying every figure (not just F1/F2), F3's title read
"saturation index 0.871 (≈1 ⇒ preserved signal READ)" on a zoomed 0.250–0.266 axis — glanced at alone it
suggested preserved signal and CONTRADICTED the H_loss headline (a narrative-ahead-of-data desync). No
number changed; the presentation was misleading. Regenerated F3 on a chance→ceiling y-axis with an honest
title ("FLAT AT CHANCE at every train size → saturation index N/A (H_loss)") + an intact-ceiling reference
line, so the deleted probe visibly hugs chance far below the ceiling. Also fixed F4's footer (hardcoded
"L16 probe" → the pivoted L_head=20). Figures code re-committed; figs re-rendered from the SAME banked
rmask.json @ 2095c0d. (`feedback_post_critic_artifact_desync`: regenerate figures so they carry the final
verdict, not a pre-critic reading.)
