# RMASK — live research journal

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
