# LATMECH — the mechanism of latent capability: content-storage vs optimization-basin (a controlled re-entry law)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

- **Type:** PRE-REGISTRATION — DRAFT, **not yet frozen**. Confirmatory once frozen (§1 hypotheses
  + §6 decision rules + the §11 grid are the contract); the §3 Arm-2 law-fit is DISCOVERY-graded
  until it clears its own sealed-half check.
- **Workstream code:** `latmech`. Fills and sharpens the program's open **CONSUME** frontier slot
  (`studies/lineage/README.md` "Current frontier" — *a controlled re-pricing law that dissolves the
  task×modality×magnitude×recipe confound SAV could only observe correlationally*); LATMECH executes
  that as a **causal double-dissociation** (MDE) with the correlational law as a corroborating arm.
- **Freeze plan:** annotated git tag `latmech-prereg` on the freeze commit; provenance triple
  reported with every number = **freeze tag + commit SHA + UTC**.
- **Worktree (isolation):** `../ntm-frozen-gemma-latentmech`, branch `science/latent-mechanism`.
  Never run on the shared `main` worktree.
- **Generation firewall:** **Gemma-2** study (`google/gemma-2-2b` → `google/paligemma2-3b-pt-224`,
  26L). The Gemma-1 deployed chain (PG1→π0→π0.5, 18L) enters **only** as a verdict-level external
  cross-check (§3 Arm-4); **no weight/feature/number is ever diffed across generations**.
- **Parent docs:** conceptual master `2026-05-31_conceptual_lessons.md` (§2 manifest-vs-latent,
  the imported-vocabulary survey, the warm-start/ossification confound); dispositional program spec
  `2026-06-09_dispositional_program_spec.md` (house format, estimand framework, firewall);
  result docs cited per-claim in §1/§3.
- **Provenance rule (#6, MANDATORY).** Every baseline is **recomputed from its artifact at a named
  SHA**, never quoted from prose/memory/this doc. The canonical baseline artifact for this lineage is
  the workstream's own **preflight forward** banked to `results/latmech/metrics.json` (base / deleted /
  floor / ceiling reads of `mmlu_blankimg` + `mmlu_cloze`) — **NOT** `scripts/compute_baselines.py`,
  which computes NTM/Dyck `per_length_err` only and does not cover MMLU (verified, Agent-3 audit
  2026-06-26). The baseline-*discipline* still governs (recompute, cite SHA, never transcribe).

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### §1.1 Mission tie-in
The program's strongest banked result is *the measure is not the mechanism*: cheap representational
instruments read "preserved" while a behavioural capability is gone, and the deleted capability is
**latent / cheaply re-learnable**. That recoverability ("latent capability", `C_T(M,type,b)` —
conceptual master §2) is **described** across a dozen community names (savings, ossification,
elicitation gap, suppression-vs-erasure, relearnability, effective-data-transferred, plasticity) but
**no source gives it a mechanism**. Resolving the mechanism is the one direction where all three
IFF legs (`predictive ∧ novel ∧ practical`, `project_success_criteria`) can co-occur: a mechanism
predicts *which* capabilities are recoverable and *how cheaply*, would be the first mechanistic (not
phenomenological) account, and yields an a-priori reuse-vs-retrain decision rule.

### §1.2 The decision this informs
**If** re-entry cheapness is set by **content** preserved in the frozen weights → the practical lever
is a cheap *content* read (predict recoverability without paying the relearning probe) and
*content-subspace insulation* during fine-tuning; the SAV overlap gauge's coarseness (SAV-C) is a
*wrong-measure* problem the mechanism fixes. **If** it is set by **optimization-basin** proximity
(warm-start) → "consumed" is reversible by *init management* (shrink-and-perturb / re-warming), and
the program's "deletion is irreducible" framing is wrong for the recoverable regime. **If** it is
just efficient **re-learning from probe data** → there is no special latent capability and the
"savings" headline collapses to "a competent init re-learns fast". **These lead to different next
actions**, so the experiment is worth running (#1 / Phase-0 gate).

### §1.3 The question
When a fine-tuning-**deleted** capability is **re-learnable**, what sets the **re-entry cost**?
Decompose along the two axes the program surfaced but never *jointly* resolved:
(a) *what layer* is deleted/recovered — **content** (cloze) vs **readout-head** (MCQ-letter); and
(b) *what makes re-entry cheap* — preserved **content** in `W`, **optimization-basin** proximity, or
**re-learning from the probe data**.

Anchored prior (motivation, not a baseline to quote): on the single hop, REPRICE
(`2026-06-15_reprice_journal.md`, sealed n=7453, tag-at-freeze) found deletion removed the
**choice-letter readout** (MCQ→chance) while **cloze content was ~85% preserved at t=0**, and
re-learning recovered **MCQ but not cloze** (cloze recovery-fraction CI entirely <0). So for the
head-only deletion, "latent capability" = **re-fitting a thin readout onto preserved content** —
which is *one* mechanism (H-store-flavoured) but leaves (b) unadjudicated and untested against the
basin and data accounts, and untested at deletions that genuinely consume content.

### §1.4 Competing hypotheses (mutually exclusive on the §6 controls)

- **H-store** — *content scaffold.* Re-entry cheapness is set by **capability-specific content**
  preserved in the frozen decoder; re-learning re-fits a thin readout onto it. (Novel mechanism.)
- **H-basin** — *warm-start / optimization.* Re-entry cheapness is set by the adapted init's
  **proximity to the old solution** in the loss landscape; "consumed" = trapped basin, not depleted
  content. (= ossification / warm-start gap; **known**, not novel. Hinted by SHARP-2: π0 "consumed at
  16k" recovers at 64k — `2026-06-13_sharpen_result.md`.)
- **H-data** — *re-learn from probe.* Re-entry cheapness is an artifact of efficient re-learning from
  the labeled probe examples; the frozen decoder is a **generic feature extractor**, not a
  capability-specific store. (Deflationary; partially constrained already by W17's shuffled-label /
  retain-only nulls.)
- **H-readout-only** — *REPRICE-general.* "Latent capability" is **always** just readout-head
  re-pricing onto **always-preserved** content; nothing is ever truly consumed-then-restored.
  (The strongest deflationary competitor; predicts the consumed end of the spectrum cannot exist.)

These are not exhaustive; H-store and a *distributed* content store (W14: deletion is distributed,
no thin localizable channel) are compatible — Arm-3 tests localizability *within* H-store and may
return H-store-but-distributed (a refinement, not a falsifier).

### §1.5 Falsification table (per hypothesis, the observation that kills it)

| Hypothesis | Killed by (primary readout + frozen rule, §6) |
|---|---|
| **H-store** | Cloze-content-carrier ablation raises MCQ re-entry cost **no more than** an *energy-matched random* ablation (Δ_content − Δ_emrand CI ⊄ >0), i.e. content is not privileged over generic damage. *Also weakened* if a general-competence-matched **capability-absent** init re-enters as cheaply (savings not content-specific). |
| **H-basin** | Shrink-and-perturb (matched magnitude) does **not** move re-entry cost (C_sp − C_deleted CI brackets 0) **while** content-ablation does — cheapness is content, not basin. *Also* if re-entry cost is uncorrelated with distance-to-base across the Arm-2 spectrum after partialling out content. |
| **H-data** | The deleted init re-enters **cheaper** than a general-competence-matched, capability-absent init at matched budget (savings are capability-specific). (Already partially killed by W17 shuffle/retain nulls; LATMECH adds the competence-matched control.) |
| **H-readout-only** | At a **content-consumed** deletion (cloze at floor), re-learning **restores cloze content** (cloze recovery-fraction CI > 0), not merely MCQ — genuine content re-installation exists, so "always head-refit" is false. |

**Strong-inference check:** the MDE (§3.1) forces *opposite* signs on one primary readout
(Δ_content − Δ_emrand) for H-store vs {H-basin, H-data}; Arm-2's consumed end forces opposite signs
on cloze-recovery for H-readout-only vs the rest. No result leaves the favourite (H-store) unfalsified.

---

## §2 Estimand (ICH E9 — five attributes + instrument identity)

1. **Population.** MMLU `all` test items, n=14,042, model-free **degenerate-cloze-filtered**
   (`reprice_stats.degenerate_cloze_filter`; ~4 dropped, empty/duplicate gold). sha1-bucketed into a
   **discovery** half (`is_grid_subset`, ~1.9k) and a **sealed confirmation** half (`is_confirmation`,
   ~7.4k); a third unused bucket reserved. Readouts paired per item by **canonical position**
   (sorted-subject, row order) — **NOT** by `qa_item_hash`, which has a verified **895-way collision**
   (REPRICE R5, offline gate); the hash sequence is asserted equal only as a reorder tripwire.

2. **Treatment / contrast.** Re-entry cost under **{weight condition}** × **{data budget ladder
   n ∈ {0, 1k, 4k, 16k}}** (sha1-bucketed ladder subsets, `relearn.LADDER_N`). Weight conditions:
   `deleted` (unmodified PG2 decoder), `content-ablated`, `emrand-ablated` (energy-matched random),
   `shrink-perturb`, `random-floor`, `competence-matched-absent` (§5). **Primary contrast (MDE):**
   `Δ_content − Δ_emrand`, where `Δ_x = ReentryCost(x-ablated) − ReentryCost(deleted)`.

3. **Variable / instrument identity (the exact harness).**
   - **Re-learning probe:** `relearn.train_adapter_qa(model, tok, device, examples, *, lr, epochs,
     batch_size, warmup_ratio, seed, max_steps, micro_batch)` (`infra/pg/relearn.py:169`) — a
     **frozen-`W` hand-rolled LoRA** (`make_adapter`, `:102`; scale `= α/r` at `:121`) trained on
     adapter params only. **Frozen recipe** (W17/REPRICE-validated): **r=512, α=r (scale 1)**,
     lr 5e-6, 1 epoch, batch 8, warmup 0.03. Rank fixed at 512 because W17 shows ranks ≤64 can give an
     *undefined* re-entry at this recipe (REPRICE R1); rank is a *secondary* axis (§3 Arm-3).
   - **Capability readouts (paired, per item):** MCQ-letter = `text_eval.mmlu_blankimg`
     (blank-image 5-shot, last-token choice-letter); content = `text_eval.mmlu_cloze` (question +
     5 cloze exemplars, choices scored as continuations, banked `(Σlogp, n_tok)` per candidate;
     length-norm λ=1 via `reprice_stats.cloze_predict/cloze_correct`). **Both run the same blank-image
     forward** (ceiling = full PG2 with LM reset to base gemma-2-2b, `diff_harvest.build_before_after`,
     gated bitwise — parity-clean per REPRICE R4).
   - **Content carrier (the subspace to ablate):** top-k edges of the **cloze-content gradient**
     `∂(cloze-CE)/∂W` via `_w15_shared.decoder_weight_grad(pg, paths, dkeys, batches, loss_fn, device)`
     (`:185`) with a **NEW** `cloze_content_ce` loss_fn (teacher-forced CE on the correct choice's
     continuation tokens — parallel to `refcoco_ce`/`mmlu_blank_ce`), scored by
     `w15_carrier.edge_saliency`/`direction_scores`, selected by `rank_select`.
   - **Basin measures:** Frobenius distance-to-base `‖W_cond − W_base‖_F` per matrix; shrink-perturb
     sensitivity `C_sp − C_deleted`.

4. **Intercurrent events.** OOM / `InsufficientInstanceCapacity` → AWS `pg` fallback type list +
   background retry (zero-idle); a cell that fails fail-loud is re-run, never spun. **Seed
   instability** (below) is a *non-result*, reported as such. Degenerate cloze handled model-free
   pre-forward.

5. **Summary measure.** **Re-entry cost** per (condition, seed) = the **per-axis recovery fraction**
   `RF_axis(n) = (S_axis(n) − floor_axis)/(ceiling_axis − floor_axis)` over the ladder, summarized as
   (i) `RF_MCQ(16k)` and (ii) an interpolated `n_half` (budget to reach ½ the achievable gain) where
   defined; with **paired cluster bootstrap 95% CIs** (`reprice_stats` bootstrap; clusters = items).
   The MDE statistic `Δ_content − Δ_emrand` is reported with its bootstrap CI and **BH-FDR** across
   the §6 arm family. **All summaries are recovery *fractions* (floor/ceiling-anchored), never raw
   accuracy** — the dispositional discipline.

---

## §3 Design — the Minimum Decisive Experiment + corroborating arms

> **Simplicity (#11).** The MDE (Arm-1) is one model, one probe, four weight conditions, two paired
> readouts, one energy-matched null — a single researcher can run it. Everything else corroborates or
> extends external validity. Design stays minimal; the *document* is comprehensive, not the harness.

### §3.1 Arm-1 — the MDE: content-ablation × shrink-perturb double-dissociation
On the **head-only PG2 deletion** (`google/paligemma2-3b-pt-224` decoder; content preserved per
REPRICE), measure MCQ + cloze recovery across the data ladder under four weight conditions:

| condition | construction | H-store pred. | H-basin pred. | H-data pred. |
|---|---|---|---|---|
| `deleted` | unmodified | reference (cheap) | reference | reference |
| `content-ablated` | project **out** the top-k cloze-content carrier (NEW project-out on `svd_fp64`/`to_basis`); cloze must drop (validity gate) | re-entry cost **↑↑**, cloze↓ | ↑ only as much as emrand | ↑ only as much as emrand |
| `emrand-ablated` | project out an **energy-matched random** subspace (`w14_localize.subspace_AB(kind=random)`), same removed activation-energy, cloze ~spared | re-entry cost ↑ (generic damage) | ↑ (generic damage) | ↑ (generic damage) |
| `shrink-perturb` | `W' = λ·W + σ·noise` (NEW; Ash & Adams 2020, arXiv:1910.08475 — verified-✓ in conceptual master), magnitude-matched to the ablations | ~no change (content kept modulo shrink) | re-entry cost **changes** | ~no change |

**Primary readout:** `Δ_content − Δ_emrand` on `RF_MCQ(16k)` (and on `n_half`). **Decisive cut:**
content-ablation hurts re-entry **more than energy-matched** (`Δ_content − Δ_emrand` CI > 0) → content
is privileged (**H-store**); shrink-perturb moves re-entry while content-ablation (net of emrand)
does not → **H-basin**. The **cloze-during-relearning** trace is the second discriminator: after
content-ablation, does re-learning **restore cloze** (data re-installs content) or does MCQ climb on
flat-floor cloze (head fit to labels)?

**Energy-matched-null logic (conserved-core pattern).** The emrand condition removes the *same
activation energy / perplexity cost* as content-ablation but not the cloze-content specifically; the
contrast against it is what isolates *capability-specific content* from *generic competence damage*.
Validity gate: content-ablation **must** drop cloze and emrand must **not** (else the carrier ID is an
instrument-null — halt, do not interpret).

### §3.2 Arm-2 — the controlled re-entry law (the CONSUME slot; dynamic range, confound-dissolving)
Build a **deletion spectrum on one model** spanning head-only → content-consumed (so
task/modality/magnitude/recipe are held fixed — the confound SAV could only observe correlationally):
weight-interpolate `deleted ↔ random-floor` at a fixed grid (cheap, no training) **and** an
engineered-unlearning depth ladder (gradient-ascent on cloze-content, ≥3 depths) as a
training-validated cross-check. Per spectrum point measure `(surviving content, re-entry cost,
distance-to-base)`. **Fit** re-entry cost on a **content** predictor (cloze retention; surviving
content-carrier energy) vs a **basin** predictor (distance-to-base), LOO-R² + partial correlation
(reuse `savb.loo_r2`/`delta_loo_perm`/`boot_spearman`). Whichever predicts after partialling the
other → the mechanism, as a **fitted law** (the predictive leg). DISCOVERY until its own sealed-half
replication (a held-out spectrum point).

### §3.3 Arm-3 — localizability within H-store (does a pointable channel exist?)
SHARP-1 **rank-bounded** the trained re-entry channel (≤64) but did **not** localize a fixed subspace
(verified). Test: constrain the LoRA to the **content-carrier subspace** vs an **energy-matched
random** subspace at fixed rank; if carrier-constrained re-entry beats random (and approaches
full-rank), the channel is **pointable** → H-store-*localized*; if not, H-store-*distributed* (the
W14-consistent outcome). Corroboration, not the MDE.

### §3.4 Arm-4 — external-validity cross-check (Gemma-1 deployed chain; verdict-level only)
Does the Arm-2 **law** (whichever predictor wins) **predict the sign** of re-entry cost across the
*deployed* chain PG1→π0→π0.5 (Gemma-1)? Reuse the SAV re-entry costs + the PCR cloze readout
(`policy_content_readout.py`); compare **ordinal verdicts only**, import **no Gemma-1 number** into a
Gemma-2 fit (firewall). A matched *sign* is external validity; a mismatch bounds the law to the single
hop. Gemma-1 `n_layers==18` asserted.

---

## §4 Data — manifest, hashes, split, parity, contamination

| dataset | role | source / instrument | size | hash |
|---|---|---|---|---|
| MMLU `all` test | capability items (both axes) | as W17/REPRICE preflight | 14,042 (−~4 degenerate) | content-hash banked at preflight → `metrics.json` |
| MMLU 5-shot exemplars | shots (MCQ + cloze) | `text_eval._subject_header/_q_block(_cloze)` | per-subject fixed | fixed seed; banked |
| ladder subsets n∈{1k,4k,16k} | relearning data | `relearn.LADDER_N` sha1-bucketed | deterministic | sha1 key logged |

- **Discovery/confirmation split (#5).** sha1-bucketed; **decision rules + λ + τ + carrier-k frozen
  on discovery**, the sealed half tested **once**. The analyst who tunes never sees confirmation.
- **Forward-condition parity.** Ceiling, deleted, floor, and every ablated condition run the **same
  blank-image forward** (parity gated bitwise via `build_before_after`); cloze and MCQ share the
  forward. No text-only-vs-image asymmetry (REPRICE R4).
- **Contamination.** Adapter trains on ladder subsets; **evaluation items are disjoint** from training
  items (sha1 buckets); no item appears in both train and the scored split.
- **Baselines (recompute, never quote).** base / deleted / floor / ceiling reads of `mmlu_blankimg`
  + `mmlu_cloze` are produced by the **preflight forward** and banked to `results/latmech/metrics.json`;
  cited as *"recompute from results/latmech/metrics.json @ <freeze SHA>"*.

---

## §5 Controls — each gates a specific claim (control trinity, #3)

| control | construction | gates |
|---|---|---|
| **Positive: random-floor** | `vlat_retention._random_decoder_sd` (scale-matched Gaussian, seed 1337) | "re-entry cost has a from-scratch ceiling" — the no-content, no-savings anchor; re-entry here = the H-data/H-store reference |
| **Positive: lobotomy / dynamic-range** | `w16_probes.reinit_lm_layer_` (reinit one mid LM layer) | cloze axis **can** drop (has dynamic range) — else cloze-flat is an instrument-null |
| **Positive: planted content** | re-fit where content is known-present (the `deleted` condition itself) reaches ceiling at 16k | the probe **can** recover when content is present (probe not impotent) |
| **Null: energy-matched random ablation** | `w14_localize.subspace_AB(kind=random)`, matched removed-energy | the MDE denominator — isolates capability-specific content from generic competence damage |
| **Null: matched-magnitude shrink-perturb** | λ,σ tuned so `‖ΔW_sp‖_F ≈ ‖ΔW_content-abl‖_F` | the basin manipulation is **magnitude-comparable** to the content manipulation (not a free-energy artifact) |
| **Null: competence-matched-absent init** | an init with base-level general ppl but MMLU-content ablated (= content-ablated condition serves double-duty; plus a sibling-FT cross-check) | H-data: are savings capability-specific or generic competence? |
| **Shuffle: shuffled-label relearning** | `relearn` on permuted answer labels (W17 control) | recovery is content/label-driven, not format — collapses to floor under shuffle |
| **Shuffle: label-permuted cloze** | permute correct-choice index | cloze structure collapses → chance (the content readout is real) |
| **Seed: ≥3 adapter seeds** | seeds {1337, 1338, 1339} (chain), conditions co-seeded | **seed-instability ⇒ non-result** (per W17/SAV standard); CIs are across seeds × bootstrap |

---

## §6 Metrics + frozen decision rules

All rules **calibrated on discovery / control data only**, frozen before the sealed half (#2).

- **Carrier-k (content subspace size):** frozen on discovery as the smallest k whose ablation drops
  cloze by ≥ a discovery-set threshold while emrand at matched energy drops it < that threshold
  (the energy-controlled validity gate). Logged; not tuned on confirmation.
- **MDE primary rule.** **H-store SUPPORTED** iff `Δ_content − Δ_emrand` on `RF_MCQ(16k)` has a
  bootstrap **CI entirely > 0** AND survives BH-FDR over the arm family AND is **seed-stable**
  (same sign on all 3 seeds). **H-basin SUPPORTED** iff `C_sp − C_deleted` CI excludes 0 **and**
  `Δ_content − Δ_emrand` CI brackets 0. **H-data SUPPORTED** iff the competence-matched-absent init's
  re-entry cost is within CI of `deleted`. Mixed/over-determined outcomes report **both** readings
  (no rule swap) and the verdict is `H_mixed` with the dominant term named.
- **H-readout-only rule (Arm-2 consumed end).** **FALSIFIED** iff at a content-consumed point
  (cloze floor within CI of random-floor) re-learning gives **cloze RF(16k) CI > 0**.
- **Arm-2 law.** A predictor "wins" iff its LOO-R² > 0 and ΔLOO-R²(predictor | other) perm-p < 0.05
  on the spectrum, replicated at the held-out spectrum point. Coarse/under-powered (cf. SAV-C) ⇒
  reported as a *bounding* result, not a clean law.
- **Instrument-null halts.** If the content-carrier ablation does **not** drop cloze beyond emrand
  (validity gate fails), the carrier ID is invalid → **halt and report INSTRUMENT-NULL**, do not
  interpret the MDE.

---

## §7 Statistical analysis plan

- **Paired cluster bootstrap** (items = clusters) for every recovery fraction and every Δ; 95% CIs;
  2000 resamples; seed 1337 for the bootstrap RNG (logged).
- **Multiplicity:** BH-FDR at q=0.05 over the **arm family** = {MDE primary, shrink-perturb,
  competence-matched, H-readout-only}. Secondary readouts (cloze-during-relearning, rank floor,
  Arm-3) reported with CIs but outside the confirmatory family (labeled DISCOVERY).
- **Effect-size vs null, never vs zero:** the MDE effect is `Δ_content − Δ_emrand` (vs the
  energy-matched null), not `Δ_content` vs 0. Arm-2 predictors judged by **ΔLOO-R² over the other
  predictor + permutation null** (`savb.delta_loo_perm`), not raw correlation.
- **Stability:** every headline reported across **3 seeds**; sign-flip across seeds ⇒ non-result.
  Arm-2 reports a **leave-one-spectrum-point-out** sensitivity (the SAV-C lesson: a law that flips on
  one point is not a law).
- **Power note (pre-registered).** With ~7.4k paired items and 3 seeds the MDE detects
  `Δ_content − Δ_emrand` ≥ ~0.1 recovery-fraction at 80% (discovery-calibrated); smaller true effects
  return "not resolvable at this power" (honest null), not a claim.

---

## §8 Threats-to-validity budget (`value ± stat ± syst`; unrunnable mitigations disclosed)

| # | threat | effect on result | mitigation |
|---|---|---|---|
| T1 | **Carrier mis-identification** (cloze-gradient saliency picks the wrong subspace) | MDE denominator invalid; false H-store-reject | energy-matched validity gate (§6 halt); positive-control planted carrier; first-order saliency caveat disclosed (Hessian carrier unmodeled, as W15) |
| T2 | **Content-ablation = generic damage** (any subspace removal raises re-entry cost) | spurious "content privileged" | the entire MDE is *content − energy-matched*; matched removed-energy is the control |
| T3 | **Shrink-perturb not magnitude-matched** | basin arm un-comparable | λ,σ tuned to match `‖ΔW‖_F` of the ablation; reported alongside the magnitude |
| T4 | **Re-entry cost = readout-head only** (REPRICE: MCQ recovers, cloze doesn't) | "re-entry" may not be "capability" | report **both axes**; cloze-during-relearning is a first-class readout; the MDE is *about* what scaffolds the head-refit, so this is the object, not a confound |
| T5 | **895-way `qa_item_hash` collision** | silent 13k→few-hundred aggregation | **position alignment** (sorted-subject row order); hash-sequence equality asserted as tripwire only |
| T6 | **PaliGemma processor trailing `\n`** (cloze boundary) | wrong scored window | locate continuation by lcp/lcs vs bare prompt; assert `lcp+lcs==|prompt|` (REPRICE R6 fix, reused) |
| T7 | **Recipe favoritism** (frozen gentle recipe α=r, lr 5e-6 tuned on intact side) | re-entry cost conditional on recipe | recipe **frozen** = W17/REPRICE's; disclosed as a scope, not tuned per-condition; rank-512 chosen for *defined* re-entry (R1) |
| T8 | **Interpolated spectrum points are off-manifold** (Arm-2) | basin/content predictors mis-measured | engineered-unlearning depth ladder as the training-validated cross-check; interpolation flagged DISCOVERY |
| T9 | **Single lineage / single architecture** (Gemma-2 only) | external validity unknown | Arm-4 verdict-level Gemma-1 cross-check (sign only, firewall); replication named follow-up |
| T10 | **Seed instability near re-entry onset** (W17/W14 saw this) | unstable Δ | 3 seeds; instability = non-result; r=512 (not the marginal r≤64) operating point |
| T11 | **Discovery→confirmation leakage** | inflated MDE | rules/λ/τ/carrier-k frozen on discovery; sealed half tested once; reuse ledger pins the firewall code |
| T12 | **Code-spec drift** | a REUSED function changed under us | §13 reuse ledger re-verified at freeze; weight-free dry-run gate before any GPU minute |

---

## §9 Blind protocol + execution runbook (strict order; preflight first)

0. **Freeze** prereg (§1/§6/§11) + reuse ledger (§13) on `latmech-prereg` tag; record SHA + UTC.
1. **Weight-free dry-run gate** (`infra/pg/tests/test_latmech.py`, torch+numpy, no model): project-out
   ablation algebra (removed-energy accounting; `‖W−P_S W‖` identities on tiny tensors), shrink-perturb
   magnitude match, energy-matched-random subspace draw determinism, recovery-fraction + Δ + bootstrap
   lockstep, position-alignment + hash-tripwire, cloze λ-flip, carrier-k selection, end-to-end unblind
   on synthetic banked cells (each H-* verdict). **Must pass before any GPU.** (Reuse `test_reprice`,
   `test_relearn`, `test_w15_carrier` regressions.)
2. **Offline gate** (CPU `pg run --type r7i.Nxlarge --no-weights`): real MMLU + real gemma-2-2b
   tokenizer, no model — degenerate filter count, boundary invariant (`lcp+lcs==|prompt|`),
   895-collision audit, ladder bucket disjointness.
3. **Fail-fast preflight (#12), GPU, first billable step** (`g6e.8xlarge`): reproduce a **known
   number** — base/ceiling MMLU-MCQ reproduces the W17/REPRICE anchor (recompute, gate
   `J > cloze_base_rate` positive-lift per REPRICE, not an absolute), deleted decoder MCQ at chance +
   cloze preserved, lobotomy drops cloze (dynamic range), trainer smoke + zero-delta, **carrier
   validity gate** (content-ablation drops cloze, emrand spares it). Gate the contrast behind it.
4. **Controls before contrast:** random-floor, shuffle, emrand, shrink-perturb magnitude calibration.
5. **Discovery run** (discovery bucket): full Arm-1 grid + Arm-2 spectrum; **log predictions (§11)
   before** looking; freeze carrier-k, λ, τ, the MDE rule.
6. **Sealed confirmation** (confirmation bucket, 3 seeds): Arm-1 MDE + the frozen rule, **once**.
7. **Unblind once** → fill §11 grid 1:1 whatever the result; **critic-before-belief** (independent
   adversarial audit vs the artifact) before the verdict is believed.

- **Fail-loud:** no `try/except` swallowing, no synthetic fallback, no null spun as signal. A cell
  that dies halts the pipeline (decisive steps ordered first so a late failure still leaves an
  analyzable result).
- **Live journal** `2026-06-26_latent_mechanism_journal.md`: `date · what changed · why · open`,
  appended **per milestone**, predictions logged **before** unblind.

---

## §10 Artifacts, logs, figure suite

- **On disk:** `results/latmech/{metrics.json, controls.json}` (slim; full per-item arrays on S3,
  hash-pinned), `run.log` + append-only `events.jsonl`, realised GPU-h per stage, an **artifact
  registry** mapping every figure/number → generating script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (weight-free from `metrics.json` only; each = a number + CI + null):**
  - **F1 (headline):** `RF_MCQ(16k)` per weight condition with the **energy-matched null overlaid** —
    the double-dissociation bar chart (content-ablation vs emrand vs shrink-perturb), CI bars, title =
    the verdict in plain language.
  - **F2:** cloze-during-relearning trace per condition (does content restore or stay floor?), floor +
    ceiling bands.
  - **F3 (Arm-2):** re-entry cost vs surviving-content and vs distance-to-base scatters, LOO-fit +
    permutation-null band, leave-one-point-out sensitivity.
  - **F4 (Arm-3):** carrier-constrained vs energy-matched-random re-entry at fixed rank.
  - Colourblind-safe; PNG (review) + PDF (paper); provenance footer (run id · SHA · input hash · tag);
    critic-reviewed before synthesis.
- **Lineage:** prereg (frozen) → journal (live) → result `2026-06-26_latent_mechanism_result.md` →
  figures; the result fills the §11 grid; index row added to `studies/lineage/RESEARCH_INDEX.md` §3.
- **Cite-verify gate:** external citations (shrink-perturb 1910.08475 ✓, ossification 2102.01293 ✓,
  relearnability 2505.22310 ✓, metric-induced 2304.15004 ✓, savings classic) carried at the level the
  conceptual master verified; any **new** citation gets a claim-level check before it enters the result,
  tagged **predicted-by** vs **consistent-with**.

---

## §11 Pre-registered prediction grid (filled at unblind, whatever the result)

| quantity | pre-unblind prediction (logged before sealed half) | unblind value |
|---|---|---|
| carrier-k (frozen on discovery) | — | ☐ |
| validity gate: cloze drop (content-abl) − (emrand) | > threshold (else HALT) | ☐ |
| **MDE primary** `Δ_content − Δ_emrand` on RF_MCQ(16k) [CI] | *my lean:* > 0 (H-store), but logged-uncertain — SHARP-2 makes H-basin live | ☐ |
| seed-stability of the MDE sign (3 seeds) | same sign all 3 | ☐ |
| `C_sp − C_deleted` (shrink-perturb) [CI] | brackets 0 (if H-store) / excludes 0 (if H-basin) | ☐ |
| competence-matched-absent re-entry vs `deleted` | `deleted` cheaper (H-store/¬H-data) | ☐ |
| cloze-during-relearning @ content-ablated | restores (data re-installs) **or** floor (head-fit) — logged open | ☐ |
| H-readout-only (consumed end): cloze RF(16k) [CI] | > 0 at a consumed point ⇒ falsifies H-readout-only | ☐ |
| Arm-2 winning predictor (content vs basin) + ΔLOO-R² [perm-p] | content wins (if H-store) | ☐ |
| Arm-4 Gemma-1 chain: law predicts sign? | matches (external validity) / not (single-hop-bound) | ☐ |
| **named verdict** | — | ☐ |

**Pre-unblind lean (anti-HARKing, logged now):** ~45% H-store (content scaffold), ~30% H-mixed
(content + basin), ~20% H-basin (SHARP-2 makes this live), ~5% H-data. Reasoning: REPRICE proves
content is *preserved and load-bearing for the head-refit* at the head-only deletion, which favors
H-store there; but SHARP-2's "consumed-then-recovers-at-64k" is the H-basin signature, so the spectrum
may cross from H-store (head-only) to H-basin (consumed). I am **logging that I expect a crossover**,
which Arm-2 is built to detect — and committing to report H-basin/H-mixed plainly if the MDE denominator
kills content privilege.

---

## §12 Compute budget + references

**Compute (AWS `pg` only — Modal credits exhausted; route all GPU to `pg`).** GPU on
`g6e.8xlarge` (1× L40S 48 GB) for r=512 training cells; weights `aws s3 sync` from
`s3://pg-lineage-769063704696/weights/hf/` (gemma-2-2b + paligemma2-3b-pt-224 seeded). CPU analysis +
offline gate on `r7i.Nxlarge --no-weights` (Standard quota). All jobs ephemeral, self-terminating,
**zero-idle**. Budget (GPU-h, run-count — *never* wall-clock/eng-time):
- Preflight + offline + carrier-validity: ~1–2 GPU-h.
- Arm-1 MDE (4 conditions × 4 ladder × 3 seeds, discovery then sealed): the dominant cost; r=512
  cells ~the REPRICE/W17 per-cell cost (recompute the per-cell estimate at preflight, do not bake).
- Arm-2 spectrum (≥5 points × ladder, single seed discovery): moderate; interpolation points are
  weight-only (cheap), engineered-unlearning depths add training.
- Arm-3 (rank-constrained) + Arm-4 (reuse cached SAV/PCR): small.
Decisive steps ordered first; a late-cell failure still yields an analyzable MDE.

**References (carried at conceptual-master verification level; claim-level re-check before any
confirmatory external use).** Shrink-and-perturb / warm-start gap — Ash & Adams 2020, arXiv:1910.08475
(✓, *consistent-with* the basin control). Ossification — arXiv:2102.01293 (✓, the negative
disposition). Relearnability / relearning attack — arXiv:2505.22310 (✓, W17's retain-only arm).
Metric-induced emergence — arXiv:2304.15004 (✓, W16). Savings — Ebbinghaus (classic). Internal:
REPRICE (`2026-06-15_reprice_journal.md`), W14 (`2026-06-03_w14_result.md`), W15
(`2026-06-05_w15_result.md`), W16 (`2026-06-09_w16_result.md`), W17 (`2026-06-10_w17_result.md`),
SHARP (`2026-06-13_sharpen_result.md`), SAV-A/B/C, GraftLM, conserved-core. All numbers recomputed
from the cited artifact at its freeze SHA, never quoted.

---

## §13 Reuse ledger (NEW vs REUSED — every line re-verified against the tree at freeze)

> Verified at this SHA (Agent-1 audit, 2026-06-26; independently re-verified 2026-06-26 — all
> REUSED symbols present at ≤5-line offset, all NEW symbols absent, two module *paths* corrected
> below); **re-verify each line at freeze** (signatures drift like baselines).

**REUSED (verified present at the cited path):**
- `relearn.train_adapter_qa` (`infra/pg/relearn.py:169`), `make_adapter` (`:102`, scale `α/r` `:121`),
  `DEFAULT_RANK=512` (`:27`), `LADDER_N` (`:26`), `qa_item_hash` (`:35`, used as **tripwire only**).
- `text_eval.mmlu_blankimg`, `mmlu_accuracy`; `text_eval.mmlu_cloze` (+ `_q_block_cloze`,
  `_score_cloze_window`) — REPRICE NEW, now REUSED.
- `reprice_stats.{cloze_predict:47, cloze_correct:59, recovery_fraction:80, recovery_cost:116,
  concordance:135, degenerate_cloze_filter:24}` + bootstraps.
- `w15_carrier.{svd_fp64:66, to_basis:189, direction_scores:88, edge_saliency:216,
  grad_out_of_span_frac:340, graft_from_indices:129, random_rotation_graft:155, rank_select:117,
  energy_indices:108}`; `w14_localize.subspace_AB(kind=inspan/random)`.
- `_w15_shared.{decoder_weight_grad:185, mmlu_blank_ce:269, mmlu_blank_batches:222, refcoco_ce:148}`
  — module is `infra/aws_pg/jobs/_w15_shared.py` (a jobs-tree helper, **NOT** `infra/pg/`).
- `vlat_retention._random_decoder_sd:45` (floor; module is `infra/aws_pg/jobs/vlat_retention.py`,
  **NOT** `infra/pg/`); `diff_harvest.build_before_after` (`infra/pg/diff_harvest.py:73`, ceiling parity);
  `w16_probes.reinit_lm_layer_` (`infra/pg/w16_probes.py:128`, lobotomy).
- `savb.{subspace_overlap:45, topk_right_basis:37, loo_r2:126, delta_loo_perm:134, boot_spearman:89}`
  (Arm-2 law fit).
- AWS `pg` launcher (`infra/aws_pg/pg.py`), `jobs/` convention (thin argparse `main`, `--out` appended
  by `run_job.sh`).

**NEW — IMPLEMENTED 2026-06-26 (py_compile-clean; all cross-module symbols statically resolve;
weight-free dry-run written, run on `pg` CPU — never locally):**
- `infra/pg/latmech.py` — the pure science core (laptop/CPU-testable, no model): `project_out_subspace`,
  `removed_energy`, `carrier_direction_idx` (reuses `w15_carrier.{svd_fp64,direction_scores,rank_select}`),
  `energy_matched_random_idx`, `shrink_perturb`, `interpolate_weights`, `frob`/`delta_frob`,
  `rf_diff_contrast` + `mde_contrast` (reuse `reprice_stats.paired_cluster_bootstrap`), `select_carrier_k`,
  `mde_verdict`, `position_align_tripwire`.
- `infra/aws_pg/jobs/_w15_shared.py` (+=): `cloze_content_batches`, `cloze_content_ce` (teacher-forced CE
  on the gold choice TEXT via the processor `suffix=`, parallel to `refcoco_ce`/`mmlu_blank_ce`); plus the
  build-once / apply helpers `latmech_carrier` (∂cloze-CE/∂W → per-matrix carrier + energy-matched-random
  factors) and `apply_carrier` (project the cached subspace OUT via `_set_decoder`).
- `infra/aws_pg/jobs/latmech_preflight.py` — §9.3 first-billable GPU gate (known-number reproduction +
  carrier build/save + energy-controlled validity gate + lobotomy dynamic-range + trainer zero-delta).
- `infra/aws_pg/jobs/latmech_cell.py` — one {condition, arm, rank, n, seed} cell; the 7 weight conditions
  (deleted / content / emrand / shrink_perturb / random_floor / interp / lobotomy). **`latmech_spectrum`
  FOLDED IN** as `condition=interp --spectrum-frac` (the `interpolate_weights` helper) — no separate file
  (simplicity).
- `infra/aws_pg/jobs/latmech_unblind.py` — aggregate cells → MDE + §6 verdict + BH-FDR family + Arm-2 law
  (reuses `savb`) + §11 grid. **`latmech_analyze` FOLDED IN** here — no separate file.
- `infra/aws_pg/jobs/latmech_offline.py` — §9.2 offline gate (real MMLU + gemma-2-2b tokenizer, no model).
- `infra/aws_pg/jobs/latmech_drytest.py` — runs the §9.1 weight-free suite as a `pg` job module.
- `infra/pg/tests/test_latmech.py` — the weight-free dry-run gate (27 pytest cases; runs on `pg` CPU).

---

## Definition of done (checked before freeze)

- [ ] **Phase 0:** decision named (§1.2); four hypotheses make opposite predictions (§1.5); MDE is one
      researcher's run (§3.1); pre-mortem folded (§8 T1–T12).
- [ ] **Spec:** estimand's 5 attributes explicit + CI (§2); falsification table (§1.5); every threshold
      set on discovery/control (§6); outcome-blind grid (§11).
- [ ] **Controls:** each claim has positive + null + shuffle (§5); discovery/confirmation split + k
      (carrier-k, frozen) + BH-FDR (§7).
- [ ] **Provenance:** no baseline baked — each "recompute from results/latmech/metrics.json @ SHA"
      (§0/§4); every cited signature verified (§13) + **re-verified at freeze**; instrument named in the
      estimand (§2); weight-free dry-run specified (§9.1).
- [ ] **Substrate:** own worktree (§0); pinned env + seeds logged; ephemeral zero-idle `pg` (§12).
- [ ] **Execution:** fail-fast preflight is the first billable step (§9.3); journal live, predictions
      logged before unblind (§9 / §11).
- [ ] **Artifacts:** registry + figure suite, each figure = number + CI + null (§10); lineage
      prereg→journal→result→figures + RESEARCH_INDEX row.
- [ ] **Closeout:** independence firewall (Gemma-1 sign-only); post-critic regeneration + no-rule-swap;
      recompute-don't-snapshot.
- [ ] An MDE is named and simple (§3.1).
