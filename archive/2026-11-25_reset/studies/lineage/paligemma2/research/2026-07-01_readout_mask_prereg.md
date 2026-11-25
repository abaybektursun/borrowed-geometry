

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
Intended path: `studies/lineage/paligemma2/research/2026-07-01_readout_mask_prereg.md`
(sibling live journal: `2026-07-01_readout_mask_journal.md`; figures `figs/rmask_*`; workstream slug
`rmask`. Successor to LATLOC → LATABLATE → FLENS; the study that reads the DELETED residual directly
instead of decomposing the deleted−intact difference.)

---

# RMASK — Is the fine-tuning "deletion" of MMLU-MCQ a READOUT MASK of preserved computation, or a genuine information LOSS? (Gemma-2)

## §0 Status + provenance
- **Status:** DRAFT pre-registration (mechanism-DECIDING confirmatory MDE). No real-contrast data seen.
  All thresholds / the probe hyperparameter-selection protocol / the layer set / the split are fixed
  numerically here before the deleted-side contrast is decoded. Discovery/confirmation split inherited from
  LATLOC/LATABLATE/FLENS. Execution gets its OWN worktree `../ntm-frozen-gemma-rmask` (never the shared main).
- **Truth-first framing (governs this spec).** This is aimed at the most important *true* thing left after
  five studies of nulls, chosen because it converts them into a decision rather than accumulating a sixth.
  No mission-bar grading; the bar gates only what we finally ASSERT (`feedback_truth_is_the_win`).
- **The anti-dead-horse contract (load-bearing; §1.3 expands).** Every prior study (W1/W12/W15/GraftLM/SHARP/
  RELAW/LATMECH/LATABLATE/FLENS) asked one shape of question — *can we remove / decompose / predict / exploit
  the **deleted−intact difference**?* — and answered NO (full-rank, out-of-span, not-low-rank-removable,
  not-feature-sparse, law≡‖ΔW‖). Re-measuring the difference's geometry again (e.g. norm-vs-rotation of the
  rank-1 shift) is the dead horse: LATABLATE already banked that 78.2% of it is a single **generic constant
  additive shift** (mean·top-1 |cos| = 0.99995 — recompute from `results/latablate_disc`), which *is* the
  "write, not rotation" answer. This spec asks a categorically different question about the **deleted residual
  ALONE** — *is the correct MMLU answer still linearly PRESENT and computed at L16?* — never tested, with a
  decisive fork whose two outcomes force *different* next actions and CLOSE the single-hop thread either way.
- **Generation firewall:** Gemma-2 ONLY (intact = PG2 decoder reset to base `google/gemma-2-2b`; deleted =
  `google/paligemma2-3b-pt-224`; `diff_harvest.build_before_after(attn_impl="eager")`; the 26-layer
  `assert_generation_layers` gate). No cross-generation number import; π0 (Gemma-1) is out of scope.
- **Provenance rule:** every banked prior number cited here (LATABLATE 78.2% shift; LATLOC cloze 57% /
  corrupt-patch generic; FLENS OOD) is RECOMPUTED from its result JSON at analysis time, never from this
  prose. Floor/ceiling/chance are recomputed on the SAME items. No local GPU; all compute via `pg`.

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### 1.1 Mission tie-in
Program mission: understand what fine-tuning preserves vs changes, and the mechanism. The banked evidence
(across REPRICE/LATLOC/LATABLATE/FLENS, all Gemma-2, recomputed) converges on a specific structure that no
single study has *tested directly*: the deletion is dominated by a generic, item-independent, near-rank-1
**readout-saturating shift** at L16 (LATABLATE 78.2% constant; LATLOC corrupt-patch is generic — any deleted
residual craters intact MCQ, item_specific=False), sitting over content that is **item-specifically
restorable** (LATLOC ΔRF 0.365) and **partially preserved** (LATLOC cloze retains +57% above chance while MCQ
retains −9%). That picture has a single unresolved keystone: **is the correct answer still computed and
linearly present in the deleted model's residual (a readout mask), or is it gone by mid-stack (a loss)?**

### 1.2 The question
On the deleted (fine-tuned) model, on blank-image MMLU items where the model's own MCQ is at chance: is the
gold answer **linearly decodable** from the L16 last-token residual — at accuracy far above the deleted
model's own MCQ, above an early-layer surface-prompt floor, and near the intact model's L16 decodability?

### 1.3 Why this is the diamond (true · unanswered · mission-central · answerable-by-us · NOT the dead horse)
- TRUE-or-false-decidably: a held-out linear probe either decodes the answer or it doesn't — accuracy is the
  arbiter, not a subspace geometry.
- UNANSWERED: every prior study probed the **difference** (deleted−intact) for removability/sparsity/
  predictability. NONE decoded the answer from the **deleted residual alone**. REPRICE showed "recognition
  retained" via the model's OWN readout on a different format; it did not establish the answer is *linearly
  present in the residual* independent of any readout. That is the open keystone.
- MISSION-CENTRAL: it decides whether the "deletion" is a recoverable readout mask (→ a cheap frozen probe
  reads a "deleted" capability with no intact model, no retrain — a genuine reuse result) or a real loss.
- ANSWERABLE-BY-US, CHEAPLY: one multi-layer last-token residual harvest (both models, ONE forward each —
  `_capture` captures every layer at once) + a CPU linear probe. The only GPU is the harvest; no sweep.
- **NOT THE DEAD HORSE — three structural guarantees:** (1) it interrogates the deleted residual's *presence*,
  not the difference's *removability* (answered); (2) it is **identification-clean** — the intact-L16 CEILING
  (does the probe decode a known-present signal?), the early-layer FLOOR (is L16 adding computed signal beyond
  surface prompt features?), and the shuffled-label NULL (is the probe reading structure or memorizing?)
  TRIANGULATE so that **no outcome is instrument-ambiguous** — the exact pathology that made the FLENS null
  (SAE OOD) and the TRAINSCAFFOLD null (adapter memorizes regardless) uninterpretable; (3) both outcomes have
  *different* pre-specified next actions and **close the single-hop thread** (§6 exit).

### 1.4 Competing hypotheses (mutually exclusive on the primary readout)
- **H_mask (readout mask of preserved computation):** deleted-L16 probe accuracy CI-lower **> max(deleted-MCQ,
  deleted-L_e-floor) + δ_decode** AND **> intact-L16 − γ_ceiling** (near ceiling), with the shuffled null at
  chance. ⇒ the correct answer IS computed and linearly present at L16 in the deleted model; the model's own
  MCQ readout is saturated (consistent with the generic rank-1 readout-entangled shift). *A minimal frozen
  linear probe recovers the "deleted" capability* — practical, and distinct from re-pricing (killed by the
  data-efficiency control, §5).
- **H_loss (information loss by mid-stack):** deleted-L16 probe ≈ deleted-L_e-floor and **≪ intact-L16**
  (intact decodes, deleted does not). ⇒ the answer-selection signal is genuinely gone by L16; LATLOC's
  cloze-content preservation (+57%) is a later / answer-conditioned pathway, not a mid-stack readout mask ⇒
  the "content preserved" model is revised to "content-recognition preserved, answer-selection lost by L16."
- **H_partial (both):** deleted-L16 significantly above floor AND significantly below the ceiling. ⇒ partial
  mask + partial loss (matches the banked 78%-generic / 22%-item-specific split). Reported as the graded
  truth, not forced to a pole.
- **H_artifact (the boring one):** the probe "decodes" via memorization or surface-prompt features, not
  preserved computation. Excluded by: shuffled-label null at chance on held-out; deleted-L16 must beat the
  early-layer surface floor; held-out (not train) accuracy; the intact preflight gates instrument validity.

### 1.5 Falsification table

| # | Hypothesis | Prediction on the held-out **deleted-L16** probe | Killer (named in advance) |
|---|------------|--------------------------------------------------|----------------------------|
| H_mask | present, masked | ≫ deleted-MCQ, ≫ L_e floor, **≈ intact ceiling** (within γ) | ≈ L_e floor, OR ≈ shuffled null, OR ≪ ceiling by > γ |
| H_loss | absent by L16 | ≈ L_e floor, **≪ intact ceiling** | deleted-L16 CI-lo > L_e floor + δ_decode |
| H_partial | both | between floor and ceiling, both gaps significant | collapses onto floor or onto ceiling |
| H_artifact | probe memorizes / surface | ≈ shuffled null OR ≈ L_e floor | beats BOTH by δ_decode on held-out under a chance-level shuffled null |

**Crucial experiment excluding ≥1:** the held-out deleted-L16 probe accuracy against the {early-floor,
intact-ceiling, shuffled-null} triangle. High-near-ceiling excludes H_loss; floor-level excludes H_mask;
the shuffled null + early floor exclude H_artifact. The intact-L16 **preflight** (below) guarantees the probe
can decode a KNOWN-present signal before any deleted number is interpreted — so a deleted null is a real
"absent," never "our tool was too weak."

---

## §2 Estimand (ICH E9) + exact instrument

**Population.** Blank-image MMLU items (gray=128, 224², 5-shot, `text_eval.mmlu_blankimg` construction),
Gemma-2 PG2 model pair, LAST-TOKEN (readout position) residual at the frozen layer set. DISCOVERY =
`w16_probes.is_grid_subset` (probe FIT + hyperparameter selection); sealed CONFIRMATION = `is_confirmation`
(probe TEST; disjoint by hash parity).

**Contrast (primary).** On the sealed confirmation half, the **decodability gaps** of a frozen linear probe
predicting the gold answer (4-way, chance 0.25):
- **masking gap** = acc(deleted-L16 probe) − acc(deleted model's own MCQ) — is the answer more decodable from
  the residual than the model's saturated readout expresses?
- **computation gap** = acc(deleted-L16 probe) − acc(deleted-L_e-floor probe) — did mid-stack add
  answer-selection signal beyond surface prompt features present early?
- **ceiling gap** = acc(intact-L16 probe) − acc(deleted-L16 probe) — how much of the intact model's L16
  answer signal is missing in the deleted model?

**Variable.** Per-item held-out probe correctness (0/1, argmax over the 4-way probe = gold), paired by
`per_item_hash`; the per-layer decodability profile; the data-efficiency curve; the readout-alignment score.

**Intercurrent events & handling.**
- *Probe memorization* → linear (low-capacity) probe + held-out CONFIRMATION test + shuffled-label null at
  chance; the probe never sees confirmation labels.
- *Surface-prompt decoding (position/length cues, exemplar patterns)* → the early-layer L_e floor (encodes
  the prompt but not mid-stack computation); the 5-shot exemplars are fixed per subject → carry no test-item
  answer.
- *Probe too weak / wrong layer (would make a null uninterpretable)* → the intact-L16 **fail-fast preflight**:
  the intact-L16 probe must clear chance + δ_decode BEFORE the deleted contrast is read; if not, the
  pre-specified pivot is to promote the headline layer to the earliest layer where intact clears the gate
  (search order fixed: 16→20→12→25→8), documented, never abandoning the blind.
- *Preserved-signal vs re-pricing confound* (a probe can *learn* a new head — REPRICE-class — not *read* a
  preserved one) → the data-efficiency curve: a preserved linear signal saturates by few examples; a
  re-learned readout keeps climbing with train size.
- *Discovery→confirmation leakage* → hash-disjoint parity split; the scaler + C + probe weights are FROZEN on
  discovery and applied unchanged.

**Summary measure (with CI).** Confirmation held-out accuracy + item-bootstrap 95% CI for {deleted-L16,
intact-L16, deleted-L_e, shuffled-null}; the three gaps with CIs; the layer profile; the data-efficiency
curve; the readout-alignment score.

**Exact instrument (NEW vs REUSED).**
- **REUSED — harvest / firewall / split / labels (verified against the tree 2026-07-01):**
  `diff_harvest.build_before_after(attn_impl="eager")` (deleted+intact loader);
  `latloc_cell.assert_generation_layers(.,26)` + `_capture(model, layers, layer_idxs, ids, am, pv)`
  (ONE-forward multi-layer last-token capture — captures every layer in `layer_idxs` at once);
  `latloc_cell.build_confirmation_items(proc, split_pred)` → per-item `{prompt, answer∈{0..3}, hash}`;
  `gemma_scope.resolve_gemma2_layers`; `text_eval.mmlu_blankimg` (the deleted/intact MCQ floor, paired by
  `per_item_hash`); `w16_probes.is_grid_subset` / `is_confirmation`; `sklearn` 1.8.0 (pinned in
  `infra/aws_pg/bake_env.sh`). Left-pad so position −1 is the readout token (as in FLENS `harvest_pair`).
- **NEW — the probe glue (`infra/pg/rmask.py` pure core + `infra/aws_pg/jobs/rmask_cell.py` orchestration):**
  a minimal L2-multinomial-logistic probe (`sklearn.LogisticRegression`), a discovery-only `StandardScaler`
  + CV C-selection, the fit-disc / test-conf harness, the three controls (early-floor / shuffled-null /
  readout-alignment) and the data-efficiency curve, the per-layer decodability profile, and the RAW banked
  per-item arrays. Pure logic (splits, gap arithmetic, shuffled-label generation, bootstrap) in `rmask.py`,
  weight-free-dry-run-tested; the harvest + sklearn calls in `rmask_cell.py`.

---

## §3 Design (the MDE; what each piece adds)

**The MDE (one person, one harvest, CPU probe).**
1. **Preflight (fail-fast):** eager loader + firewall 26; reproduce deleted/intact MCQ floor on the pinned
   bucket (`mmlu_blankimg`); **INTACT-L16 probe clears chance + δ_decode** (the instrument decodes a
   known-present signal) — else pivot the headline layer per the fixed order.
2. **Harvest (both models, ONE forward each):** `_capture` the LAST-TOKEN residual at the layer set
   L∈{2,4,8,12,16,20,25} for deleted and intact, on discovery ∪ confirmation items (row-aligned, paired by
   hash). Bank raw residuals + gold labels + hashes.
3. **Fit on DISCOVERY only:** per layer per model, fit `StandardScaler` + `LogisticRegression` (C by 5-fold
   CV on discovery), FREEZE.
4. **Test on sealed CONFIRMATION (once):** per-item held-out accuracy for {deleted, intact} × {each layer};
   the shuffled-label null (labels permuted on discovery before fit); the data-efficiency curve at L16
   (train sizes {25,50,100,200,500,all-disc}); the readout-alignment score at L16.
5. **Verdict:** the §6 rule on the three gaps.

What each piece adds: the **intact-L16 ceiling** makes a deleted null interpretable (instrument validity);
the **early-L_e floor** separates computed answer signal from surface prompt features; the **shuffled null**
kills memorization; the **data-efficiency curve** separates *reading a preserved signal* (H_mask) from
*learning a new head* (re-pricing, REPRICE-class); the **layer profile** shows WHERE the answer appears in
each model and where they diverge; the **readout-alignment** score tests whether the decoded direction is the
one the model's own MCQ readout uses (masking is *at the used readout*, not an orthogonal decodable-but-unused
signal). The MDE is step 1–5 at the single headline layer L16; the profile / data-efficiency / alignment are
corroboration.

> Simplicity (CLAUDE.md): the MDE is a single frozen linear probe on one layer with a floor, a ceiling, and a
> null. No steering, no ablation, no SAE, no removability — those questions are answered.

---

## §4 Data — split, parity, contamination
- **Manifest.** MMLU 5-shot blank-image (gray=128, 224²) items via `mmlu_blankimg`; item universe = LATLOC's
  (`is_grid_subset` discovery ≈ 1904; `is_confirmation` sealed ≈ 7453), reproduced at preflight; the item
  hash list + gold labels + the exact layer set banked to `results/rmask/metrics.json`.
- **Split.** Probe scaler + C + weights FIT on DISCOVERY; TESTED once on sealed CONFIRMATION (hash-parity
  disjoint). The analyst never fits on confirmation.
- **Forward parity.** Both models PaliGemma2, bf16, **eager**, `.eval()`, blank-image, identical 5-shot
  order; decoder-only difference; the SAME `_capture` site (post-block `output[0]`, last token) for every
  layer and both models.
- **Contamination.** Held-out test; shuffled seeds disjoint from any split seed; the probe never sees a
  confirmation label until the single scoring pass.

---

## §5 Controls (each gating a specific claim)

| Control | Gates which claim | Construction |
|---------|-------------------|--------------|
| **Intact-L16 probe (CEILING / identification anchor)** | "the probe CAN decode a known-present answer" — a deleted null is real, not instrument-weakness | same probe pipeline on the intact residual; is the fail-fast preflight gate |
| **Deleted early-layer L_e probe (SURFACE-PROMPT FLOOR)** | "L16 decodability is computed answer signal, not surface prompt features" | same probe on the deleted L_e residual (L_e frozen = 4, well before the L16 onset) |
| **Shuffled-label null (MEMORIZATION floor)** | "the probe reads structure, not memorization" | permute gold labels on discovery before fit; must be ≤ chance + noise on held-out |
| **Data-efficiency curve** | "a preserved signal is READ cheaply, not a head RE-LEARNED (≠ REPRICE)" | probe acc vs train size {25..all}; saturation-by-few ⇒ preserved; keeps-climbing ⇒ re-priced |
| **Readout-alignment (intact + deleted)** | "the decoded direction is the one the model's OWN MCQ readout uses" | cosine of the probe's class directions with the choice-letter unembedding rows (`lm_head`) |
| **Positive control (intact)** | "the probe reads the model's actual answer" | intact-probe prediction agrees with the intact model's OWN MCQ argmax above chance |
| Deleted-MCQ floor / intact-MCQ | readout anchors (what the models' own readouts express) | `mmlu_blankimg` acc, recomputed on the SAME items |
| Sealed confirmation + manifest seal | decodability is generalization | held-out half only |

---

## §6 Metrics + frozen decision rules (numeric, fixed here)
- **Primary:** held-out confirmation probe accuracy (4-way, chance 0.25), argmax = gold, per-item paired.
- **Frozen thresholds:**
  - **δ_decode = 0.10** — a gap counts only if ≥ this (≈ many-σ on ~7453 items; guards against noise).
  - **γ_ceiling = 0.10** — deleted-L16 is "≈ ceiling" iff within this of intact-L16.
  - **Layer set (frozen):** {2, 4, 8, 12, 16, 20, 25}; **headline L = 16** (the LATLOC/LATABLATE/FLENS locus);
    **L_e (surface floor) = 4**.
  - **Probe (frozen):** `sklearn.LogisticRegression(multi_class="multinomial", penalty="l2",
    solver="lbfgs", max_iter=2000)`; **C selected by 5-fold CV on DISCOVERY ONLY** over {0.01,0.1,1,10};
    `StandardScaler` fit on discovery; probe seed 0; features = raw fp32 residual (d_model=2304).
  - **Data-efficiency train sizes:** {25, 50, 100, 200, 500, all-discovery}; seeds {0,1,2} averaged. The
    probe **C is held FIXED at the headline-selected C** across all sizes (only train size varies — the
    correct isolation for a data-efficiency curve, and it dodges tiny-n `StratifiedKFold` degeneracy at
    n=25); the scaler is refit on each subset.
  - **Bootstrap:** item-level 10⁴, seed 7, on the confirmation test set.
  - **Shuffled-null seeds:** {301–305}.
- **Verdicts (on the sealed confirmation):**
  - **H_mask:** deleted-L16 CI-lo > max(deleted-MCQ, deleted-L_e) + δ_decode AND deleted-L16 CI-lo >
    intact-L16 − γ_ceiling AND shuffled-null ≤ chance + 0.03. → readout mask of preserved computation; report
    the data-efficiency saturation point + the readout-alignment as the "preserved-not-re-priced" evidence.
  - **H_loss:** deleted-L16 CI-hi < deleted-L_e + δ_decode (≈ floor) AND intact-L16 CI-lo > deleted-L16 +
    δ_decode. → answer-selection lost by L16; revise the content-preserved model.
  - **H_partial:** deleted-L16 CI-lo > deleted-L_e + δ_decode AND deleted-L16 CI-hi < intact-L16 − γ_ceiling.
    → graded mask+loss; report both gaps.
  - **H_artifact / uninterpretable:** shuffled-null > chance + 0.03, OR the intact-L16 preflight failed at
    every layer in the pivot order (→ documented instrument limitation, reported as such).
- **Headline = confirmation deleted-L16 probe accuracy + CI + the three gaps + the data-efficiency curve.**

---

## §7 Statistical analysis plan
- **Bootstrap CIs:** item-level (10⁴, seed 7) for every held-out accuracy and every gap.
- **Effect-vs-null:** every "decodable" claim is deleted-L16 − {L_e floor, shuffled null} at matched items,
  never accuracy-vs-zero; the masking claim is deleted-L16 − deleted-MCQ.
- **Multiplicity:** the headline is ONE promoted layer (L16) tested once; the layer profile is a DISCOVERY
  descriptor; BH-FDR over the per-layer confirmation tests if the profile is used for any secondary claim.
- **Preserved-vs-relearned:** the data-efficiency curve (saturation index = acc@100 / acc@all-disc; near 1 ⇒
  preserved) — a descriptor for §11, not a hard verdict conjunct.
- **Stability:** probe seeds {0,1,2} (mean ± sd); the shuffled null over 5 seeds; robustness to C within the
  CV-selected neighbourhood (reported, not gating).
- **Report:** value ± stat (bootstrap CI) ± syst (probe-seed sd + C-sensitivity).

---

## §8 Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|--------|--------|------------|
| 1 | Probe MEMORIZES the answer (capacity) | false H_mask | LINEAR probe only + held-out CONFIRMATION test + shuffled-null at chance; linear capacity cannot memorize-and-generalize |
| 2 | Probe decodes SURFACE prompt features (position/length), not computed answer | false H_mask | the early-layer L_e floor; deleted-L16 must beat it by δ_decode |
| 3 | Probe TOO WEAK / wrong layer → a null is uninterpretable | false H_loss | the intact-L16 fail-fast PREFLIGHT (decode a known-present signal first); fixed pivot order 16→20→12→25→8 |
| 4 | Reading a PRESERVED signal vs RE-LEARNING a head (REPRICE-class) | over-read H_mask as "preserved" | the data-efficiency curve (saturation-by-few = preserved) + readout-alignment (the decoded dir is the used one) |
| 5 | Decoded-but-UNUSED signal (present but not on the readout pathway) | over-read masking | readout-alignment: the probe's class directions must align with the choice-letter unembedding |
| 6 | Discovery→confirmation leakage | inflated held-out acc | hash-parity disjoint split; scaler/C/weights frozen on discovery |
| 7 | Label imbalance / position bias in MMLU answers | inflated chance | the shuffled-null absorbs constant/position-biased predictors → its accuracy is the true operating chance |
| 8 | Baked baselines / bucket drift | floor/ceiling flip verdict | recompute deleted-MCQ / intact-MCQ / chance on the SAME items @ SHA |
| 9 | bf16 harvest numerics | probe noise | harvest cast to fp32 before the probe (as FLENS residual harvest) |
| 10 | "closes the thread" is over-claim | premature closure | the §6 exit names the NEXT study for each outcome; closure is of the *removability/presence* question, not the mechanism-of-the-write |

---

## §9 Blind protocol + execution runbook
Outcome-blind: the §11 grid is filled BEFORE the confirmation scoring; thresholds + probe protocol + layer
set frozen here; confirmation scored ONCE; no post-unblind rule swap (`feedback_no_post_unblind_rule_swap`);
independence firewall (never import a cross-study number as a threshold).

Runbook (own worktree `../ntm-frozen-gemma-rmask`; preflight first; autonomous end-to-end):
1. **Fail-fast preflight:** eager loader + firewall 26; reproduce deleted/intact MCQ floor; **intact-L16
   probe ≥ chance + δ_decode** — else promote L per the fixed pivot order (documented, blind held).
2. **Weight-free dry-run (§13)** green (probe/gap/shuffle/bootstrap logic on tiny tensors).
3. **Harvest:** one forward per model, `_capture` all layers' last-token residual on discovery ∪ confirmation.
4. **Fit (discovery):** scaler + CV-C + probe per layer per model; freeze; run the shuffled-null + data-eff
   fits on discovery.
5. **Score (confirmation, once):** held-out accuracies + gaps + CIs + readout-alignment. Unblind, fill grid,
   generate figures from banked JSONs.

Launch (single-GPU harvest; distinct `--s3-prefix`; the probe is CPU and may run in the same job post-harvest
or a `--no-weights` follow-on): `pg run infra.aws_pg.jobs.rmask_cell --s3-prefix results/rmask
--type p5.4xlarge,g6e.8xlarge,g6e.4xlarge,g6e.2xlarge` (broaden the type list — capacity was thin for
g6e.8xlarge during FLENS). Fail-loud; fp32 probe features; no human check-in mid-run.

---

## §10 Artifacts, logs, figure suite
All under `studies/lineage/paligemma2/research/`; figs `figs/rmask_*`; live journal
`2026-07-01_readout_mask_journal.md`; results JSON `results/rmask/`.

| Figure | Backs | Number + CI + null |
|--------|-------|--------------------|
| **F1 — DECODABILITY-vs-DEPTH PROFILE (mandated full-sweep viz, `feedback_complete_sweep_visualization`)** | mask vs loss | **every layer**: intact-probe acc (ceiling curve), deleted-probe acc (test curve), the early-floor, the shuffled-null band, the deleted/intact MCQ lines, chance, the L16 headline marker, δ_decode/γ_ceiling shading. No layer hidden, no curve dropped. |
| F2 — the headline gaps at L16 | the verdict | deleted-L16 vs {deleted-MCQ, L_e floor, intact ceiling, shuffled null}, each with CI |
| F3 — data-efficiency curve at L16 | preserved-not-re-priced | probe acc vs train size (**deleted** — the preserved-vs-repriced discriminator; C fixed), saturation index |
| F4 — readout-alignment | masking is at the used readout | probe class directions · choice-letter unembedding (deleted + intact) vs a random-direction null |

Each caption: run id · S3 path · SHA · DISCOVERY/CONFIRMATORY tag. PNG (review) + PDF (paper),
colourblind-safe, `bbox_inches="tight"`.

---

## §11 Pre-registered prediction grid (fill before unblinding)

| Cell | H_mask | H_loss | H_partial | Observed (confirmation) | Verdict |
|------|--------|--------|-----------|-------------------------|---------|
| deleted-L16 acc − deleted-MCQ (masking gap) | > δ_decode | ≤ δ_decode | > δ_decode | _____ | _____ |
| deleted-L16 acc − L_e floor (computation gap) | > δ_decode | ≤ δ_decode | > δ_decode | _____ | _____ |
| intact-L16 − deleted-L16 (ceiling gap) | ≤ γ_ceiling | ≫ δ_decode | > γ_ceiling | _____ | _____ |
| shuffled-null acc | ≤ chance+0.03 | ≤ chance+0.03 | ≤ chance+0.03 | _____ | pass/ARTIFACT |
| intact-L16 preflight (instrument valid) | pass | pass | pass | _____ | pass/PIVOT |
| data-efficiency saturation index | ≈ 1 (preserved) | n/a (floor) | intermediate | _____ | _____ |
| readout-alignment (deleted) | aligned | n/a | partial | _____ | _____ |

---

## §12 Compute budget + references
- **Compute:** ONE multi-layer last-token harvest per model (2 forwards over ≈ 9357 items, no sweep) + CPU
  sklearn probes (fast). Single-GPU harvest (`p5.4xlarge` first, g6e fallbacks); the probe stage is CPU and
  can run `--no-weights`. Far cheaper than FLENS (no k-sweep, no per-K nulls). GPU-h only; instances
  self-terminate.
- **References — INTERNAL (recompute, don't quote):** LATLOC `2026-06-28_latent_locus_result.md` (the L16
  locus; cloze +57% vs MCQ −9%; corrupt-patch generic; restoration item-specific ΔRF 0.365); LATABLATE
  `2026-06-29_latloc_ablate_result.md` (78.2% generic constant shift; not low-rank removable); FLENS
  `2026-06-29_functional_lens_result.md` (not feature-sparse; SAE OOD on the multimodal forward — the reason
  THIS study uses a raw-residual linear probe, in-distribution by construction, not an SAE); REPRICE
  (`recognition retained` — this study upgrades that to *linear residual presence*).
- **References — EXTERNAL (cite-verify GATE, `feedback_cite_verify_gate`):** before asserting novelty, verify
  at the CLAIM level the linear-probing / logit-lens / "knowledge is linearly decodable" literature and the
  "fine-tuning as elicitation / superficial alignment" debate; tag predicted-by vs consistent-with; record
  the supporting quote. No external citation enters the result doc unverified.

---

## §13 Reuse ledger (NEW vs REUSED) + weight-free dry-run

**REUSED (verified against the tree 2026-07-01):**
- `diff_harvest.build_before_after(attn_impl="eager")` + `hf_online_setup`; `latloc_cell.assert_generation_
  layers` + **`_capture(model, layers, layer_idxs, ...)` (multi-layer one-forward)** + `build_confirmation_
  items` (gold `answer` + hash); `gemma_scope.resolve_gemma2_layers`; `text_eval.mmlu_blankimg`;
  `w16_probes.is_grid_subset` / `is_confirmation`; `sklearn` 1.8.0 (pinned, `bake_env.sh`); left-pad harvest
  pattern (FLENS `harvest_pair`).
- Pure RF/bootstrap idioms from `latablate`/`latloc` where applicable (item bootstrap).

**NEW (must-build):**
- `infra/pg/rmask.py` — pure core: split/label plumbing, the shuffled-label generator, the gap arithmetic
  (masking/computation/ceiling), the item-bootstrap, the data-efficiency curve reducer, the readout-alignment
  score (cosine of probe class weights vs choice-letter unembedding rows), a tiny synthetic for the dry-run.
- `infra/aws_pg/jobs/rmask_cell.py` — harvest (multi-layer last-token, both models), the discovery-fit /
  confirmation-test sklearn harness (scaler + CV-C + probe), the intact-L16 preflight + pivot, the controls,
  banks RAW per-item arrays + `metrics.json`.
- Figure suite F1–F4 (`rmask_figures.py`).

**Weight-free dry-run (no model/GPU; before freeze):**
1. **Probe logic on a planted synthetic:** residuals = class-separable Gaussian blobs → a linear probe on a
   held-out split recovers the planted accuracy; on SHUFFLED labels → chance; a low-signal ("early-floor")
   blob → near chance; a high-signal ("intact") blob → high — i.e. floor < deleted < ceiling separates by
   construction, and the shuffled null collapses.
2. **Gap arithmetic + bootstrap:** masking/computation/ceiling gaps compute correctly; `bootstrap` CI brackets
   a planted accuracy; chance recovered from a uniform-label synthetic.
3. **Data-efficiency:** a preserved (linearly separable) signal saturates by a small train size; a
   memorization-only synthetic (random labels) never rises above chance at any train size.
4. **Readout-alignment:** on a synthetic where the probe direction = a known readout row, the alignment score
   is 1; on an orthogonal planted direction, ≈ 0.

---

## Definition of done (self-check)
Decision named (mask vs loss, with a graded middle and a named artifact branch) with OPPOSITE predictions on
one held-out readout (§1.4–1.5); the boring H_artifact named + closed by shuffled-null + early-floor +
held-out (§5, §8); the identification triangle (floor/ceiling/null) makes **no outcome uninterpretable** and
the intact-L16 preflight guarantees it (§1.3, §2, §9); simple MDE named — one frozen linear probe at one
layer (§3); pre-mortem folded, each failure with a pre-specified response incl. the fixed layer-pivot order
(§2, §9); estimand 5 attrs + CI (§2); falsification table (§1.5); ALL thresholds numeric + frozen —
δ_decode=0.10, γ_ceiling=0.10, layer set, L_e=4, probe protocol + CV-C, bootstrap, shuffled seeds (§6);
discovery/confirmation split with probe FROZEN on discovery (§4, §6); outcome-blind grid (§11); each claim
has its control (§5); no baked baselines — floor/ceiling/chance recomputed @ SHA (§0, §5); novelty gated by
the cite-verify pass (§12); **NOT the dead horse — reads the deleted residual's presence, not the difference's
removability; identification-clean so a null is real; closes the single-hop thread with a named next study
per outcome (§0, §1.3, §6 exit)**; causal/quantitative claim gated by held-out + null (§7); code surface
verified — harvest/`_capture`/split/labels/sklearn REUSED, probe glue NEW, ledger line-verified (§2, §13);
weight-free dry-run proves the probe/gap/null logic before freeze (§13); the COMPLETE decodability-vs-depth
profile is a first-class mandated figure (§10 F1); own worktree + preflight-first autonomous runbook (§9);
generation firewall Gemma-2-only (§0); recompute-don't-snapshot (§0).

### §6 exit — the single-hop thread closes either way (the anti-dead-horse commitment)
- **If H_mask:** the "deletion" is a recoverable readout mask. Next is NOT another decomposition — it is
  (a) the *practical* arm (does the frozen probe recover the capability at deployment-relevant scale / other
  capabilities), and (b) the *mechanism-of-the-write* (why fine-tuning saturates the readout). The
  removability/presence question is DONE.
- **If H_loss:** answer-selection is gone by L16 though cloze-recognition survives — a content-vs-selection
  dissociation. Next is the layer-resolved death of selection + whether cloze uses a later pathway; the
  "content preserved" model is revised. The removability/presence question is DONE.
- **If H_partial / H_artifact:** report the graded/uninterpretable result honestly; the presence question is
  still answered to the precision the instrument allows, and the next study is chosen from whichever pole
  dominates. In no branch is the next step "decompose the deleted−intact difference again."
