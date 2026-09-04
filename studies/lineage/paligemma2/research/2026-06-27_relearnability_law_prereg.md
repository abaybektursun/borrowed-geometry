# RELAW — the re-learnability law: is latent capability PREDICTABLE from, and CAUSALLY set by, a preserved weight substrate?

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

- **Type:** PRE-REGISTRATION — **FROZEN** on tag `relaw-prereg` (2026-06-27 UTC). The §1 hypotheses +
  §6 decision rules + the §11 grid are the contract. Confirmatory arms are labelled; descriptive/law-fit
  arms are DISCOVERY-graded until they clear their own sealed-half / held-out checks (§5/§6).
- **Sealed held-out SAV member (named blind at freeze, alphabetical median of the 15 PG1 fine-tune
  units):** `paligemma-3b-ft-refcoco-seg-224`. Tested ONCE for the MDE held-out lift (§3.1/§6); never
  used to freeze r or the rules.
- **⚠️ Pre-unblind correction to the Arm-1 rule (2026-06-27, BEFORE any Arm-1 contrast at the added
  seeds was computed; logged in the journal).** The original frozen Arm-1 denominator was `randspan`
  (random σ-energy-matched within the top-M band). A critic pass caught that randspan matches σ-*energy*
  over a wide band, so it usually misses the critical top-*rank* directions — making "content craters
  more than randspan" **mislabel H-prin as H-spec** (LATMECH at seed 1337: content RF≈0.01 ≈ top-σ
  RF≈0.01, both crater; randspan RF≈0.82 recovers). The correct content-specificity discriminator is
  **content vs top-σ** (same rank, content-selection vs σ-selection): H-spec iff content craters MORE
  than top-σ; content ≈ top-σ ⇒ H-prin. `randspan` is retained as the **band-recovery control** (shows
  the scaffold is the specific top-rank subspace, not diffuse band energy). This is a logical fix to a
  mis-specified rule, made pre-unblind; **both** contrasts (content−top-σ AND content−randspan) are
  reported. §3.2/§5/§6/§11 below reflect the corrected rule (tag moved to the correction commit).
- **R_prin base = PG1 (`paligemma-3b-pt-224`)** (§2.1): R_prin/R_dist measure the TASK fine-tune's
  effect on PG1's principal substrate (PG1→ft), isolating within-family dynamic range — NOT the
  gemma-2b→ft chain, which is dominated by the shared PaliGemma-pretraining hop and would have near-zero
  within-family variance. R_ovl stays the banked SAV-B L9 activation gauge (vs gemma-2b) — the
  cross-instrument comparator. Three validation gates GREEN before freeze: weight-free dry-run (22
  tests), offline (SAV-C within-family ΔLOO-R² reproduced to ~1e-14 + firewall), MMLU data wiring.
- **Workstream code:** `relaw`. **Direct successor to LATMECH** (`2026-06-26_latent_mechanism_journal.md`
  RESULT §), which established — causally, on the Gemma-2 single hop — that re-acquisition of a
  deleted-but-latent capability is scaffolded by the decoder's **top-σ principal subspace** (ablate it →
  re-entry at the from-scratch floor; energy-matched / σ-matched-random / basin perturbations recover),
  but left the *content-specific vs generic-principal* reading **confounded** (the energy-matched null
  did not control the σ-profile). RELAW (a) **settles that confound** (Arm-1 σ-matched gate) and (b) asks
  the program-bar question LATMECH could not: **can re-learnability be PREDICTED a-priori from a cheap
  static read of the fine-tuned weights, and is that read the CAUSAL scaffold** (so insulating it during
  fine-tuning preserves re-learnability)? A YES is **predictive ∧ novel ∧ practical**
  (`memory/project_success_criteria.md`): a-priori reuse-triage + an insulation recipe.
- **Freeze plan:** annotated git tag `relaw-prereg` on the freeze commit; provenance triple reported
  with every number = **freeze tag + commit SHA + UTC**.
- **Worktree (isolation, MANDATORY):** create `../ntm-frozen-gemma-relaw`, branch
  `science/relearnability-law`. Never run on the shared `main` worktree or another study's worktree.
- **⚠️ Generation firewall (LOAD-BEARING here — RELAW spans both lineages).**
  - **Gemma-2** (`google/gemma-2-2b` → `google/paligemma2-3b-pt-224`, **26L**): the MECHANISM + CAUSAL
    arms (Arm-1 σ-gate, Arm-3 insulation), built directly on LATMECH.
  - **Gemma-1** (`google/gemma-2b` → `paligemma-3b-pt-224` → `paligemma-3b-ft-*` / `pi0`/`pi05`, **18L**):
    the banked SAV fine-tune family with measured re-learnability — the MDE's predictive test bed.
  - **Every predictor is a WITHIN-generation quantity** (base→FT overlap computed inside one model's own
    weights; no weight/feature is ever diffed across generations). The *law* (does the read predict G) is
    fit within each generation; cross-generation results are compared **verdict-level only** — a *strength*
    (replication of the law across generations), never a numerical import (firewall;
    `memory/feedback_no_post_unblind_rule_swap.md`). The code asserts `n_layers==26` vs `==18`.
- **Parent docs (per-claim citations in §1/§3, recompute-don't-quote):** LATMECH
  (`2026-06-26_latent_mechanism_journal.md` RESULT §) · SAV-B/SAV-C (`paligemma1-pi0/research/
  2026-06-12_sav_b_result.md`, `2026-06-24_savc_result.md`) · SHARP-2 (`2026-06-13_sharpen_result.md`) ·
  REPRICE (`2026-06-15_reprice_journal.md`) · W12/W14/W15 (`2026-05-31`/`2026-06-03`/`2026-06-05_*`) ·
  conceptual master (`2026-05-31_conceptual_lessons.md` §2 manifest-vs-latent).
- **Provenance rule (#6, MANDATORY).** Every baseline/ground-truth recomputes from its artifact at a
  named SHA, never from prose/memory/this doc. Canonical sources: re-learnability G (Gemma-2) from the
  workstream's own `results/relaw/*/metrics.json` (the RF banked by `latmech_cell`); G (Gemma-1) from the
  SAV artifacts (`savb_unit` `unit_*.json` / `savb_metrics.json`) at the SAV freeze SHA. **NOT**
  `scripts/compute_baselines.py` (NTM/Dyck `per_length_err` only — verified, does not cover MMLU/SAV).

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### §1.1 Mission tie-in
The program's banked spine is *the measure is not the mechanism* + *the deletion is manifest, the
capability latent / cheaply re-learnable* (W16/W17, SHARP). LATMECH added the first **causal** handle on
the latency mechanism (principal-subspace scaffold) but could not (a) disambiguate content-specific from
generic-substrate, nor (b) turn it into a **predictive, practical** lever. RELAW is the one direction
where all three IFF legs can co-occur: a **cheap predictor of re-learnability** is *predictive*; a
*mechanistic* (not phenomenological) account of latent capability is *novel*; an a-priori reuse-triage +
a "fine-tune-to-preserve-recoverability" recipe is *practical*. This is the "map the mechanism → huge"
bet, held to the full bar.

### §1.2 The decision this informs
- **If** re-learnability is **predictable** from a cheap static weight read **and** that read is the
  **causal** scaffold → build (i) an a-priori reuse-triage (predict recoverability without paying the
  relearning probe) and (ii) an **insulation recipe** (fine-tune in the complement of the substrate to
  keep prior capabilities recoverable). Practical reuse lever — fund it.
- **If** a read **predicts** but is **not causal** (insulation does not move G) → a useful diagnostic
  triage, but no insulation recipe; scope the claim to prediction only.
- **If** **no** cheap read beats the trivial weight-distance baseline out-of-sample → latent capability
  is **probe-only** (deflationary); stop seeking a cheap reuse lever, redirect to the consumed-regime
  question (Arm-3) or CONSUME.
- **If** the scaffold is **content-specific** (Arm-1) vs **generic-principal** → determines whether the
  predictor/insulation is capability-targeted (read/protect a specific trace) or substrate-wide.

These lead to **different next actions** ⇒ the experiment is worth running (Phase-0 gate passed).

### §1.3 The question
For a pretrained model and a fine-tune of it, when a forgotten/deleted capability is *latent*
(re-learnable below the from-scratch floor): **(Q1, mechanism)** is the re-learnability scaffold
**capability-specific** or the **generic top-σ principal substrate**? **(Q2, predictive)** does a cheap
static read of the fine-tuned weights — *principal-subspace survival* (base→FT top-σ overlap) — **predict
measured re-learnability out-of-sample**, beating a weight-distance baseline and matching/beating the SAV
L9 representation-overlap gauge? **(Q3, causal/practical)** does **insulating** that substrate during a
fine-tune (gradient-orthogonalised FT) **preserve** re-learnability past a matched non-insulating FT?

### §1.4 Competing hypotheses (mutually exclusive on the §6 readouts)
- **H-prin — generic principal substrate.** Re-learnability is set by the survival of the base model's
  **top-σ principal subspace** through the fine-tune (the dominant representational structure), *not* any
  capability-specific trace. Predictor `R_prin` (base→FT principal overlap) predicts G; ablating the
  principal subspace craters G; the content-carrier ablation craters G **no more than** the same-rank
  **top-σ** ablation (content ≈ top-σ). *(LATMECH's leaning; the leading hypothesis.)*
- **H-spec — capability-specific carrier.** Re-learnability is set by a **capability-specific** subspace
  (the content directions that carry *that* capability). The content-carrier ablation craters G **more
  than** the same-rank **top-σ** ablation (CI-separated); a capability-specific read `R_spec` predicts G
  **beyond** `R_prin`. *(The "huge" content-targeted version.)*
- **H-overlap — representation distance.** Re-learnability is set by **activation-space** overlap (SAV-B's
  L9 subspace gauge), which may be a downstream shadow of, or independent from, weight-space `R_prin`.
- **H-dist — trivial magnitude (the boring baseline).** Re-learnability is just "the fine-tune moved
  little": G ∝ −‖ΔW‖. Any predictor must **beat this** out-of-sample to count.
- **H-probe — deflationary null.** No cheap static read predicts G out-of-sample beyond `R_dist`;
  re-learnability requires the relearning probe. (Killing this is the minimum for any "map".)

These are not fully exhaustive; H-prin and H-overlap can **co-hold** (weight-principal ≈ activation
overlap) — Arm-2 partials them apart and reports `H-prin≈overlap` as a refinement, not a failure.

### §1.5 Falsification table (per hypothesis: the observation that kills it, with the §6 frozen rule)

| Hypothesis | Killed by (primary readout + frozen rule) |
|---|---|
| **H-prin** | (a) `R_prin` does **not** beat `R_dist` out-of-sample (ΔLOO-R²(R_prin\|R_dist) perm-p ≥ 0.05, no held-out lift) on the SAV family [MDE]; **or** (b) ablating the principal subspace does **not** crater G past a matched null (it already did in LATMECH — top-σ RF≈0.01 vs randspan 0.82 — so this is a positive control here); **or** (c) `R_spec` beats `R_prin` (Arm-1+2) ⇒ H-spec. |
| **H-spec** | The content-carrier ablation craters re-entry **no more than** the same-rank top-σ ablation (Arm-1: `RF_content − RF_topσ` CI ⊅ <0) **and** `R_spec` adds nothing over `R_prin` out-of-sample (ΔLOO-R²(R_spec\|R_prin) perm-p ≥ 0.05). *(LATMECH already hints this — content≈top-σ both crater, content↔top-σ overlap 0.35.)* |
| **H-overlap** | `R_prin` predicts G **with** `R_ovl` partialled out (ΔLOO-R²(R_prin\|R_ovl) perm-p < 0.05) ⇒ weight-principal carries signal beyond activation overlap (overlap is a shadow). Symmetric test reported. |
| **H-dist** | Any cheap read beats `R_dist` out-of-sample (ΔLOO-R²(read\|R_dist) perm-p < 0.05 + held-out lift). |
| **H-probe** | **Any** read with out-of-sample ΔLOO-R² over `R_dist` (perm-p < 0.05) **and** a held-out-family-member lift ⇒ a cheap predictor exists. |

**Strong-inference check.** The MDE (§3.1) forces **opposite** predictions on one primary readout
(ΔLOO-R²(R_prin\|R_dist) > 0 vs ≤ 0) for {H-prin/H-overlap} vs {H-probe/H-dist}. Arm-1 forces opposite
signs on `RF_content − RF_topσ` for H-spec vs H-prin. Arm-3 forces opposite signs on
`G_insulated − G_standard` for "causal substrate" vs "predictor-only". No result leaves the favourite
(H-prin) unfalsified.

---

## §2 Estimand (ICH E9 — five attributes + instrument identity)

1. **Population / units.** The unit of analysis for the predictive law is a **(base, fine-tune) pair**.
   - **SAV family (Gemma-1, MDE + Arm-2a):** the banked SAV-B/C fine-tune set — PG1 `paligemma-3b-pt-224`
     base, fine-tunes `paligemma-3b-ft-*` + `pi0`/`pi05` (the n≈18 pooled SAV-C set; the 24 same-init PG1
     fine-tunes of `invariant_core` are the candidate extension pool). Re-learnability G **already
     measured** (`savb_unit`).
   - **Gemma-2 family (Arm-2b):** the LATMECH **ablation family** (7 weight conditions with measured G:
     deleted/content/top-σ/randspan/emrand/shrink-perturb/random_floor; G = 1.0/0.01/0.01/0.82/0.86/0.90/0
     — recompute from `results/latmech-*`) **plus** ≥4 purpose-built **real** PG2 fine-tunes spanning G
     (Arm-2b §3.3). MMLU `all` test items (n=14,042) are the capability probe substrate for G, sha1-split
     into discovery (`is_grid_subset`) / sealed confirmation (`is_confirmation`, n≈7,453) — REUSED from
     LATMECH/REPRICE.
   - **Split for the law:** the *family* is the resampling unit. **Leave-one-fine-tune-out** (LOO) is the
     out-of-sample protocol; a **held-out family member** (named in advance, §4) is the sealed
     confirmation point for the predictive law.

2. **Treatment / contrast.**
   - **MDE / predictive law:** the contrast is between **cheap reads** as predictors of G — primary
     `R_prin` vs the baseline `R_dist`; secondary `R_ovl`, `R_spec`. Statistic: **ΔLOO-R²(read | baseline)**
     with a permutation null (`savb.delta_loo_perm`).
   - **Arm-1 (mechanism gate, Gemma-2):** weight condition ∈ {`content` (content-gradient top-k),
     `top-σ` (top-k BY σ, content-agnostic — the discriminator), `randspan` (σ-energy-matched band —
     recovery control), `deleted` (ref), `random_floor` (floor)};
     contrast `RF_content − RF_topσ` (primary) on re-entry RF_MCQ(16k); `RF_content − RF_randspan` reported.
   - **Arm-3 (causal/practical, Gemma-2):** fine-tune mode ∈ {`standard`, `insulated` (gradients
     orthogonalised off the top-σ principal subspace), `anti-insulated` (gradients projected INTO the
     top-σ subspace — the magnitude-matched adversarial null)}; contrast `G_insulated − G_standard` and
     `G_insulated − G_anti` on re-entry RF of a held-out target capability.

3. **Variable / instrument identity (exact functions, forward conditions, returns, alignment keys).**
   - **Ground-truth re-learnability G (Gemma-2):** `RF_MCQ(16k)` = `reprice_stats.recovery_fraction`
     (`infra/pg/reprice_stats.py:80`) over the `relearn.train_adapter_qa` (`infra/pg/relearn.py:169`,
     frozen recipe r=512, α=r, lr 5e-6, 1 epoch, batch 8, warmup 0.03) re-acquisition, MCQ axis
     `text_eval.mmlu_blankimg`, floor=`random_floor`@16k, ceiling=`deleted`@16k. **The LATMECH `latmech_cell`
     instrument verbatim.** Per-item paired by **canonical position** (REPRICE; `qa_item_hash` a reorder
     tripwire only — `latmech.position_align_tripwire`).
   - **Ground-truth G (Gemma-1):** SAV `S(16k)` from `savb_unit` (banked `unit_*.json`); recompute from
     the SAV freeze SHA, never quote SAV-C prose.
   - **`R_prin` — principal-subspace survival (the candidate law's read; NEW `principal_survival`):** per
     decoder matrix, the mean of `savb.subspace_overlap` (`infra/pg/savb.py:45`) between the **top-r left**
     singular bases of `W_base` and `W_FT`, and between the **top-r right** bases; pooled across the 182
     (Gemma-2) / matrices. Built on `w15_carrier.svd_fp64` (`infra/pg/w15_carrier.py:66`) +
     `savb.topk_right_basis` (`:37`). Returns a scalar per (base,FT) pair ∈ [0,1]. **r frozen on
     discovery** (§6). *(Within-generation — base and FT are the same model generation.)*
   - **`R_dist` — weight distance (the baseline to beat):** pooled `‖W_FT − W_base‖_F / ‖W_base‖_F`
     (`latmech.delta_frob`/`frob`, `infra/pg/latmech.py`). Scalar per pair.
   - **`R_ovl` — representation overlap (SAV-B gauge):** L9 activation top-`OVERLAP_K(=16)` subspace overlap,
     `savb.subspace_overlap` of `savb.topk_right_basis(hidden)` — the SAV-B instrument verbatim (banked for
     the SAV family; recomputed for Gemma-2). Scalar per pair.
   - **`R_spec` — capability-carrier survival:** base→FT overlap of the **σ-matched content carrier** (the
     Arm-1 carrier directions, `latmech` content-gradient selection restricted to the top-σ band). Scalar
     per pair. *Only defined/used if Arm-1 establishes content-specificity.*
   - **Ablation instruments (Arm-1):** `latmech_topsig --mode {topk,randspan}` + `latmech_cell --condition
     content --carrier <…>` — **LATMECH verbatim** (`infra/aws_pg/jobs/latmech_topsig.py`,
     `latmech_cell.py`).
   - **Insulation instrument (Arm-3, NEW `train_adapter_qa_insulated` / a gradient-projection FT):** a
     fine-tune that, each step, projects the decoder-weight gradient **off** (insulated) or **into**
     (anti) the top-σ principal subspace of `W_base` before the optimizer step. Returns the fine-tuned
     decoder; G measured downstream by the standard instrument.

4. **Intercurrent events.** OOM / `InsufficientInstanceCapacity` → `pg` fallback type list + background
   retry (zero-idle); a failed cell is re-run, never spun. SVD non-convergence on a matrix → fail-loud,
   logged, that matrix excluded with a logged count (never silently). Seed-instability (Arm-1/Arm-3) is a
   **non-result**, reported as such. Degenerate cloze handled model-free pre-forward (REPRICE filter).

5. **Summary measure (with CI).**
   - **Predictive law:** `ΔLOO-R²(read | baseline)` (point) with a **permutation-null p** (`delta_loo_perm`,
     n_perm≥2000) and a **leave-one-fine-tune-out** sensitivity; plus the held-out-family-member OOS R².
     Spearman ρ(read, G) with bootstrap CI (`savb.boot_spearman`) as a secondary.
   - **Arm-1:** `RF_content − RF_topσ` (primary discriminator) + `RF_content − RF_randspan` (reported)
     with **paired cluster bootstrap 95% CI** (`reprice_stats`, clusters = items), across 3 seeds.
   - **Arm-3:** `G_insulated − G_standard` and `G_insulated − G_anti`, paired item bootstrap CI, 3 seeds.
   - **All G are recovery *fractions* (floor/ceiling-anchored), never raw accuracy** — the dispositional
     discipline. Headlines are the **sealed/held-out** estimates (§5).

---

## §3 Design — the Minimum Decisive Experiment + corroborating arms

> **Simplicity (#11).** The MDE (§3.1) is a CPU/SVD correlation over an **already-measured** family —
> one researcher, no new training. Each arm adds exactly one decisive piece: Arm-1 = *what* the scaffold
> is (content vs generic); Arm-2 = *does the read predict* (within-gen replication + partials); Arm-3 =
> *is it causal/actionable* (insulation). Design minimal; the *document* is comprehensive, not the harness.

### §3.1 MDE — does a cheap weight read predict banked re-learnability? (predictive, Gemma-1 SAV family)
On the **banked SAV fine-tune family** (G = `S(16k)` already measured per fine-tune), compute the cheap
reads `R_prin`, `R_dist`, `R_ovl` per (PG1-base, FT) pair and ask: **does `R_prin` predict G
out-of-sample beyond `R_dist`?** — `ΔLOO-R²(R_prin | R_dist)` with permutation null + the held-out
family member. **Decisive cut:** ΔLOO-R² perm-p < 0.05 **and** held-out lift > 0 ⇒ a cheap weight-space
predictor of latent re-learnability exists (kills H-probe/H-dist); else ⇒ no cheap predictor (H-probe).
This is the cheapest observation that forces the central predictive fork, on data that already exists.
*(Pre-mortem-hardened: SAV-C showed the L9 gauge is between-regime-only/coarse — so the MDE pre-registers
that `R_prin` is judged on the SAME pooled set + within-regime sensitivity, and a between-regime-only
predictor is reported as such, not inflated to within-family.)*

### §3.2 Arm-1 — the σ-rank-matched mechanism gate (content-specific vs generic-principal; Gemma-2, reuses LATMECH)
The control LATMECH lacked at multi-seed. On the LATMECH Gemma-2 single-hop deletion, contrast re-entry
RF_MCQ(16k) under **`content`** (top-k by content-gradient, `latmech_cell --condition content`) vs the
**`top-σ`** removal (top-k BY σ, content-agnostic, `latmech_topsig --mode topk`), with `deleted`/
`random_floor` as ceiling/floor and **`randspan`** (random σ-energy-matched within the top-M band) as the
band-recovery control, **3 seeds** on the sealed half. **Decisive cut (corrected, see §0):**
`RF_content − RF_topσ` CI < 0 (content craters re-entry MORE than the same-rank pure-σ removal) ⇒
**H-spec** (content-specific beyond magnitude) ⇒ define `R_spec`; CI brackets 0 (content ≈ top-σ) ⇒
**H-prin** (generic principal substrate). The `randspan` recovery confirms the scaffold is the specific
top-rank subspace, not diffuse band energy. *(LATMECH at seed 1337: content [RF 0.01] ≈ top-σ [RF 0.01],
randspan recovered [0.82], content↔top-σ overlap 0.35 — H-prin is the logged lean; Arm-1 is the seeded,
sealed confirmation of seed-stability.)*

### §3.3 Arm-2 — predictive-law replication + partials (Gemma-2 + cross-generation verdict)
- **2a (cross-gen replication, verdict-level):** repeat the MDE law-fit independently on the Gemma-2
  families (the LATMECH ablation family with recomputed G; ≥4 purpose-built real PG2 fine-tunes spanning
  G — e.g. pt→mix, magnitude-scaled, a near-task vs far-task FT). Does `R_prin` predict G within Gemma-2
  too? Matching *sign/verdict* across generations = external validity (firewall: no number crosses).
- **2b (partials — which read is fundamental):** `ΔLOO-R²(R_prin | R_ovl)` and `ΔLOO-R²(R_ovl | R_prin)`
  — does weight-principal survival carry signal beyond the activation-overlap gauge, or vice-versa (are
  they the same thing)? And, if Arm-1 = H-spec, `ΔLOO-R²(R_spec | R_prin)`. DISCOVERY-graded (small n);
  reported with the leave-one-out sensitivity, never over-claimed past SAV-C's resolution lesson.

### §3.4 Arm-3 — the causal/practical lever: substrate insulation (Gemma-2)
The actionable test. Fine-tune PG2 on a task (consuming MMLU re-learnability) **two/three ways**:
`standard` FT; `insulated` FT (decoder-weight gradients orthogonalised **off** the top-σ principal
subspace each step); `anti-insulated` FT (gradients projected **into** the top-σ subspace — the
magnitude-matched adversarial null). Then measure re-entry RF of the deleted MMLU capability after each.
**Decisive cut (necessity already shown by LATMECH ablation; this is sufficiency/actionability):**
`G_insulated − G_standard` CI > 0 **and** `G_insulated − G_anti` CI > 0 ⇒ **insulating the principal
substrate preserves re-learnability** — the practical recipe (predictive ∧ novel ∧ practical clears).
Brackets 0 ⇒ the substrate is the scaffold but not a usable FT lever (predictor-only); report honestly.

### §3.5 Arm-4 — the consumed regime (external validity, verdict-level, Gemma-1 π0/deployed)
Where content is **genuinely erased** (PCR: deployed π0 cloze at floor; SHARP-2: re-priced not destroyed),
is re-learnability still principal-substrate-scaffolded (substrate survives even when content is gone) or
truly from-scratch? Reuse the banked SAV-A/SHARP-2 π0/π0.5 re-learnability + compute `R_prin`(base→π0).
Verdict-level only (firewall). Distinguishes "latent = preserved substrate" from "latent = preserved
content". DISCOVERY/bounding.

---

## §4 Data — manifest, family, split, parity, contamination

| dataset / family | role | source / instrument | size | hash / provenance |
|---|---|---|---|---|
| SAV PG1 fine-tune family | MDE units (G banked) | `savb_unit` `unit_*.json` + `savc` pool | n≈18 (24 PG1 pool) | SAV freeze SHA; recompute G |
| LATMECH ablation family | Arm-2a Gemma-2 units | `results/latmech-{grid,topsig,randspan,…}` | 7 conditions | LATMECH freeze `latmech-prereg` |
| purpose-built PG2 FTs | Arm-2a real-FT units | NEW (≥4 spanning G) | ≥4 | seeds + recipe logged |
| MMLU `all` test | capability probe for G | LATMECH/REPRICE | 14,042 (−~4 degenerate) | content-hash banked |
| decoder weights (base/FT) | `R_prin`/`R_dist`/`R_spec` inputs | per-model `state_dict` | 182 (G2)/ (G1) matrices | S3-synced, SHA-pinned |

- **Discovery/confirmation split (#5).** **Two split axes, both pre-registered:** (i) the **family** axis
  — leave-one-fine-tune-out for the law; a **named held-out fine-tune** (Arm-2/MDE) is the sealed
  confirmation member (chosen blind: the alphabetically-median SAV unit, named in the freeze commit). (ii)
  the **item** axis — MMLU `is_grid_subset` (discovery: tune r, the carrier-k, decision rules) vs
  `is_confirmation` (sealed; tested once). The analyst tunes only on discovery + the LOO interior; the
  held-out member + confirmation items are seen once.
- **Predictor r (the only law hyperparameter) frozen on discovery** as the r maximising LOO-R²(R_prin,G)
  on the discovery/interior set, swept over r∈{8,16,32,64,128,256,512} — logged, not tuned on the held-out
  member (§6).
- **Forward-condition parity.** All G (Gemma-2) use the **same blank-image forward** + the same recipe
  (bitwise parity via `diff_harvest.build_before_after`, REPRICE R4). `R_ovl` uses one fixed L9 harvest
  forward across all units.
- **Contamination.** Re-learning trains on MMLU `auxiliary_train` ladder subsets (sha1-bucketed),
  **disjoint** from the scored test items (REUSED dedup). The predictor reads only **weights** (no probe
  data) — so prediction is genuinely a-priori. No fine-tune appears in both the LOO-train and its own
  held-out test.

---

## §5 Controls — each gates a specific claim (control trinity, #3)

| control | construction | gates |
|---|---|---|
| **Positive: principal-ablation craters G** | LATMECH top-σ / content ablation (RF≈0.01) | the G instrument + the scaffold *necessity* HAVE dynamic range (already shown — re-used as the positive anchor) |
| **Positive: planted predictor** | inject G = `R_prin` + noise on synthetic units; fit must recover it | the law-fit machinery can detect a real predictor (not impotent) |
| **Null: weight-distance baseline `R_dist`** | pooled ‖ΔW‖_F | the predictor must beat *trivial magnitude* — the headline denominator |
| **Denominator: top-σ ablation** | `latmech_topsig --mode topk` (top-k BY σ, content-agnostic, same rank) | Arm-1 discriminator — content craters MORE than top-σ ⇒ H-spec; content ≈ top-σ ⇒ H-prin |
| **Band-recovery control: `randspan`** | `latmech_topsig --mode randspan` (σ-energy-matched within top-M) | confirms the scaffold is the specific top-RANK subspace (randspan recovers), not diffuse band energy |
| **Null: anti-insulated FT** | gradients projected INTO the top-σ subspace, magnitude-matched | Arm-3 denominator — isolates "insulation" from "any matched gradient surgery" |
| **Shuffle: permuted (read,G) pairing** | permute G across fine-tunes | the law collapses to chance under permutation (`delta_loo_perm`) — the predictive null |
| **Shuffle: label-permuted relearning** | `relearn` on permuted answer labels (W17 control) | G reflects content re-acquisition, not format |
| **Seed: ≥3 seeds (Arm-1/Arm-3); LOO + held-out (law)** | co-seeded conditions; leave-one-fine-tune-out | seed-instability ⇒ non-result; a law that flips on one fine-tune is not a law (SAV-C lesson) |

---

## §6 Metrics + frozen decision rules

All rules **calibrated on discovery / LOO-interior / control data only**, frozen before the held-out
member + sealed items (#2).

- **Predictor r:** frozen on discovery as argmax_r LOO-R²(R_prin, G) over the swept grid; logged.
- **MDE / predictive-law rule.** **A read PREDICTS** iff `ΔLOO-R²(read | R_dist)` has permutation-p <
  0.05 (BH-FDR over the read family) **AND** the **held-out fine-tune** OOS R²(read) > R²(R_dist) **AND**
  it is **leave-one-out stable** (does not depend on any single fine-tune flipping the sign). **H-probe
  SUPPORTED** iff no read clears this. Coarse/between-regime-only resolution (cf. SAV-C) ⇒ reported as a
  *bounding/triage* result, explicitly not within-family.
- **Arm-1 (mechanism) rule (corrected, §0).** **H-spec** iff `RF_content − RF_topσ` bootstrap CI **< 0**
  (entirely), BH-FDR-surviving, seed-stable (same sign 3/3); else **H-prin** (content ≈ top-σ). The
  `randspan` band-recovery control is reported alongside (RF_randspan ≫ RF_topσ confirms the top-rank
  specificity); `RF_content − RF_randspan` is also reported but is NOT the discriminator (it conflates
  content-specificity with top-rank membership). No rule swap post-unblind; mixed ⇒ `H-mixed`.
- **Arm-2b (partials).** `R_prin` is **fundamental over overlap** iff `ΔLOO-R²(R_prin|R_ovl)` perm-p <
  0.05 while `ΔLOO-R²(R_ovl|R_prin)` ≥ 0.05; symmetric ⇒ report `R_prin ≈ R_ovl` (same construct).
- **Arm-3 (causal/practical) rule.** **Insulation WORKS** iff `G_insulated − G_standard` CI > 0 **AND**
  `G_insulated − G_anti` CI > 0, BH-FDR, seed-stable. Only `>standard` (not `>anti`) ⇒ confounded by
  generic gradient surgery, report as such.
- **Program-bar gate.** The predictive∧novel∧practical headline is asserted **only if** the MDE predicts
  (P) **and** Arm-3 insulation works (causal/practical) **and** Arm-1 fixes the mechanism label. Any leg
  failing ⇒ the result is scoped down (diagnostic/predictor-only/deflationary) and reported in full.
- **Instrument-null halts.** If the planted-predictor positive control fails to recover, or the
  principal-ablation positive control does not crater G on this run, **halt and report INSTRUMENT-NULL**.

---

## §7 Statistical analysis plan
- **Out-of-sample by construction:** the law is judged by **LOO-R² + a sealed held-out fine-tune**, never
  in-sample R² (winner's-curse discipline; SAV-C lesson). `savb.loo_r2` (`:126`).
- **Effect-vs-null, never vs zero:** every predictor judged by **ΔLOO-R²(read | baseline) + permutation
  null** (`savb.delta_loo_perm` `:134`, n_perm≥2000), not raw R²; Spearman with bootstrap CI
  (`savb.boot_spearman` `:89`) secondary. Arm-1/Arm-3 effects vs their **matched nulls** (randspan / anti),
  paired cluster bootstrap (items = clusters), 2000 resamples, seed 1337 logged.
- **Multiplicity:** BH-FDR at q=0.05 over (i) the read family {R_prin, R_ovl, R_spec} for the law, (ii)
  the arm family {MDE, Arm-1, Arm-3} for the program-bar gate. Secondary readouts labelled DISCOVERY.
- **Stability:** LOO sensitivity for the law (drop each fine-tune, re-fit — a flip ⇒ non-law); 3 seeds for
  Arm-1/Arm-3 (sign-flip ⇒ non-result).
- **Power note (pre-registered).** The SAV family is small (n≈18); the law-fit is **inherently
  low-powered** for *within-family* resolution (SAV-C established this). RELAW pre-commits: a
  *between-regime* predictor that fails *within-family* is reported as **triage-grade**, not a clean law.
  Arm-2a's Gemma-2 family + Arm-3's causal test carry the confirmatory weight the small-n correlation
  cannot. Smaller true effects ⇒ "not resolvable at this power" (honest null), not a claim.

---

## §8 Threats-to-validity budget (`value ± stat ± syst`; unrunnable mitigations disclosed)

| # | threat | effect on result | mitigation |
|---|---|---|---|
| T1 | **Small-n family / within-family unresolvable** (SAV-C) | law looks null or over-fit | LOO + held-out member + permutation null; Arm-2a Gemma-2 family + Arm-3 causal carry the weight; triage-grade label pre-committed |
| T2 | **`R_prin` ≈ `R_dist`** (principal-survival is just "small FT") | predictor trivial | the headline IS ΔLOO-R²(R_prin\|R_dist); if it doesn't beat distance, H-dist by rule |
| T3 | **`R_prin` ≈ `R_ovl`** (weight = activation shadow) | novelty unclear | Arm-2b symmetric partials; report `R_prin≈R_ovl` honestly (still a *cheaper weight-only* read = practical even if same construct) |
| T4 | **Generation firewall breach** | invalid cross-gen number | predictors within-generation only; cross-gen verdict-level; code asserts 26 vs 18; no number crosses |
| T5 | **Arm-1 randspan not σ-profile-matched** | the gate denominator invalid | `latmech_topsig --mode randspan` matches energy AND draws within the top-σ band; report achieved energy + band |
| T6 | **Insulation = generic gradient surgery** (Arm-3) | spurious "insulation works" | the `anti-insulated` magnitude-matched null is the denominator; insulation must beat BOTH standard and anti |
| T7 | **`R_prin` mis-estimated** (randomized-SVD basis instability of top-r) | predictor noisy | fp64 / oversampled SVD (`svd_fp64`), r frozen on discovery, subspace overlap is rotation-invariant; per-matrix CI |
| T8 | **G instrument recipe-conditional** (r512/16k frozen recipe) | G is one slice | recipe frozen = LATMECH/W17; disclosed as scope; the law predicts *this* G, replicated across families |
| T9 | **Contamination** (predictor sees probe data) | inflated prediction | predictor reads weights ONLY; train/eval item-disjoint; held-out FT never in LOO-train |
| T10 | **Position/hash pairing drift** | silent mis-pairing of G | `latmech.position_align_tripwire` (REUSED); 895-collision audit (offline gate) |
| T11 | **Seed instability near re-entry onset** (W17/LATMECH) | unstable Arm-1/3 | 3 seeds; instability = non-result; r512 operating point |
| T12 | **Code-spec drift** | a reused fn changed under us | §13 reuse ledger re-verified at freeze; weight-free dry-run gate before any GPU |

---

## §9 Blind protocol + execution runbook (strict order; preflight first)
0. **Freeze** prereg (§1/§6/§11) + reuse ledger (§13) on `relaw-prereg`; record SHA + UTC; name the
   held-out SAV fine-tune in the freeze commit.
1. **Weight-free dry-run gate** (`infra/pg/tests/test_relaw.py`, torch+numpy, no model): `principal_survival`
   identities (overlap=1 for W↔W; rotation-invariance; chance≈r/dim on random pairs), the LOO/ΔLOO/perm
   lockstep on planted (R,G), the insulation gradient-projection algebra (‖P_⊥ g‖²+‖P g‖²=‖g‖² on tiny
   tensors), the σ-matched-random draw determinism, the predictor-r selection, end-to-end law-verdict on
   synthetic units (each H-* outcome). **Must pass before any GPU.**
2. **Offline gate** (CPU `pg run --type r7i.Nxlarge --no-weights`): SAV `unit_*.json` G recomputes from
   the SAV SHA; MMLU degenerate-filter + boundary invariant + 895-collision audit + ladder disjointness
   (REUSED from LATMECH offline gate).
3. **Fail-fast preflight (#12), GPU, first billable step:** reproduce a **known number** — LATMECH's
   `content` RF≈0.01 and `randspan` RF≈0.82 on one seed (the positive-control crater + recovery); the SAV
   held-out unit's banked G recomputed within tol. Gate the contrasts behind it.
4. **Controls before contrast:** planted-predictor recovery, permutation null, `randspan`/`anti` nulls.
5. **Discovery / interior:** fit the law on LOO-interior + discovery items; **freeze r, the read family,
   the §6 rules**; log §11 predictions BEFORE the held-out member / sealed items.
6. **Sealed confirmation (once):** the held-out SAV fine-tune (MDE) + sealed MMLU items (Arm-1/Arm-3, 3
   seeds), frozen rules applied once.
7. **Unblind once** → fill §11 grid 1:1; **critic-before-belief** (independent adversarial audit vs the
   artifacts — mandatory; LATMECH's headline was a confound the critic + de-confound caught) before any
   verdict is believed; regenerate every figure to the post-critic verdict.

- **Fail-loud:** no try/except swallowing, no synthetic fallback, no null spun as signal. Decisive steps
  ordered first so a late failure still leaves an analyzable result.
- **Live journal** `2026-06-27_relearnability_law_journal.md`: `date · what changed · why · open`,
  per-milestone, predictions logged **before** unblind.

---

## §10 Artifacts, logs, figure suite
- **On disk:** `results/relaw/{metrics.json, controls.json}` (slim; per-unit reads + G arrays + the LOO
  fits), `run.log` + append-only `events.jsonl`, realised GPU-h/stage, an **artifact registry** mapping
  each figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (weight-free from metrics.json; each = number + CI + null):**
  - **F1 (headline):** G vs `R_prin` scatter across the family, LOO-fit line + permutation-null band +
    the `R_dist` baseline fit overlaid; the held-out member starred; title = the law verdict.
  - **F2 (mechanism):** Arm-1 RF bar — content vs randspan vs deleted/floor, CI bars (the σ-matched gate).
  - **F3 (causal):** Arm-3 G under standard / insulated / anti, CI bars (the insulation lever).
  - **F4 (partials/cross-gen):** ΔLOO-R² partials (R_prin\|R_dist, R_prin\|R_ovl) + the Gemma-1/Gemma-2
    verdict-replication panel (verdict-level, no shared axis — firewall).
  - Colourblind-safe; PNG + PDF; provenance footer (run id · SHA · input hash · tag); critic-reviewed.
- **Lineage:** prereg (frozen) → journal (live) → result (recorded in the journal RESULT §, per the
  no-standalone-snapshot discipline) → figures; the result fills §11; RESEARCH_INDEX + per-study README
  rows added.
- **Cite-verify gate (#cite-verify).** Every external citation gets a **claim-level** check before it
  enters the result, tagged **predicted-by** vs **consistent-with**: orthogonal/gradient-projection FT
  (insulation prior art), linear-mode-connectivity / warm-start (basin), savings/relearnability,
  loss-landscape principal-subspace. Carried at the SAV/LATMECH verification level until then.

---

## §11 Pre-registered prediction grid (filled at unblind, whatever the result)

| quantity | pre-unblind prediction (logged before sealed/held-out) | unblind value (recompute from artifacts) |
|---|---|---|
| predictor r (frozen on discovery) | — | r*=512 (interior LOO-R²; rule incoherent on saturated R_prin, but verdict r-robust) |
| **MDE** ΔLOO-R²(R_prin\|R_dist) [perm-p] | *lean:* > 0 (a weight predictor exists), but SAV-C ⇒ between-regime-only is live | **−1.054 [p=0.95]** — R_prin does NOT beat distance; no r in {8..512} significant (best p≈0.18) |
| held-out SAV member OOS R²(R_prin) vs R²(R_dist) | R_prin ≥ R_dist | R_prin lift **−0.005** (worse than distance) |
| LOO stability of the law (sign) | stable | stable (but the fit is robustly NEGATIVE) |
| **Arm-1** RF_content − RF_topσ [CI] (discriminator) | *lean:* brackets 0 ⇒ **H-prin** (LATMECH: content≈top-σ, both crater) | **[−0.001, +0.000] ⇒ H-prin** (top-σ *sufficiency*; H-spec UNOBSERVABLE — floor-limited, per critic) |
| Arm-1 RF_randspan (band-recovery control) | recovers (≫ RF_topσ) | seed-UNSTABLE: RF 0.82 / 0.14 / 0.71 (the reason it is not the discriminator) |
| Arm-1 RF_content − RF_randspan [CI] (reported, not discriminator) | < 0 (content & top-σ both crater) | [−0.60, −0.52] (would falsely read H-spec — NOT used) |
| Arm-1 seed-stability (3 seeds) | same sign 3/3 | signs [−1,−1,−1]; but 2/3 are floor-degenerate ⇒ **1 informative seed (1337)** |
| **Arm-2b** ΔLOO-R²(R_prin\|R_ovl) / (R_ovl\|R_prin) | R_prin ≥ overlap (weight read ≥ activation), logged-uncertain | R_prin\|R_ovl p=0.035 / R_ovl\|R_prin p=0.004 (both, vs WEAK baselines — red herring; neither beats R_dist) |
| Arm-2a Gemma-2 law verdict | matches Gemma-1 (cross-gen replication) | **NOT TESTABLE** — Gemma-2 re-entry is robust to FT (no G dynamic range; Arm-3 RF 0.97–1.0); dedicated real-FT family deferred (DISCOVERY) |
| **Arm-3** G_insulated − G_standard [CI] | > 0 (insulation preserves re-learnability) — the practical bet | **[−0.065, +0.048]** (brackets 0 ⇒ no benefit) |
| Arm-3 G_insulated − G_anti [CI] | > 0 (beyond generic surgery) | **[−0.070, +0.043]** (brackets 0 ⇒ INSULATION-NULL; anti does not crater either) |
| Arm-4 consumed-regime (π0) scaffold | substrate-scaffolded (preserved-substrate, not preserved-content) | verdict-level (banked): pi0/pi05 lowest G (0.15/0.07) ∧ lowest overlap (0.51/0.49) — between-regime-consistent |
| **named verdict + program-bar (P∧N∧Pr?)** | — | **DIAGNOSTIC / DEFLATIONARY — bar NOT cleared** (Q2 H-probe, Q1 top-σ sufficiency, Q3 insulation-null) |

**Pre-unblind lean (anti-HARKing, logged now):** ~50% **H-prin + predictor-exists + insulation-works**
(the substrate IS the scaffold and a cheap weight read tracks it — the win), ~25% **predictor-only**
(R_prin predicts but insulation doesn't move G — diagnostic), ~20% **between-regime-only/deflationary**
(SAV-C coarseness wins; no within-family law), ~5% **H-spec** (content-specific — would be the biggest
result; LATMECH makes it unlikely). Logged commitment: report the deflationary/predictor-only outcomes
plainly; the bar (P∧N∧Pr) is asserted only if all three legs land.

---

## §12 Compute budget + references
**Compute (AWS `pg` only; route all GPU to `pg`; zero-idle, self-terminating).** GPU on
`g6e.{2,4,8}xlarge` (1× L40S 48 GB) — fallback list per LATMECH; CPU/SVD + law-fit on
`r7i.Nxlarge --no-weights` (Standard quota). Weights `aws s3 sync` from the seeded bucket. Budget
(GPU-h, run-count — never wall-clock/eng-time):
- MDE (SAV `R_prin`: download + SVD the PG1 family + the law-fit): ~3–6 GPU-h (mostly SVD; G banked).
- Arm-1 σ-gate (content/randspan/deleted/floor × 3 seeds, sealed): the LATMECH per-cell cost × ~12 cells
  (recompute the per-cell estimate at preflight); ~the LATMECH grid scale.
- Arm-2a Gemma-2 family (≥4 real FTs + reads + G) + Arm-2b partials: moderate (FTs are the cost).
- Arm-3 insulation (standard/insulated/anti FTs + downstream G × 3 seeds): the dominant new cost.
- Arm-4 (reuse cached SAV-A/SHARP-2 π0 + compute R_prin): small.
Decisive steps ordered first; a late-cell failure still yields an analyzable MDE + Arm-1.

**References (carried at SAV/LATMECH verification level; claim-level re-check before any confirmatory
external use, tagged predicted-by vs consistent-with).** Internal (recompute from artifact at freeze SHA,
never quote prose): LATMECH (`2026-06-26_latent_mechanism_journal.md`), SAV-B/C, SHARP-2, REPRICE,
W12/W14/W15, conceptual master. External (to claim-level verify at freeze): orthogonal/gradient-projection
fine-tuning (insulation), linear-mode-connectivity & warm-start (basin), savings/relearnability,
loss-landscape top-subspace.

---

## §13 Reuse ledger (NEW vs REUSED — every line re-verified against the tree at freeze)

> Verified at this SHA (this session, 2026-06-27); **re-verify each line at freeze** (signatures drift).

**REUSED (verified present):**
- `savb.{subspace_overlap:45, topk_right_basis:37 (OVERLAP_K=16), loo_r2:126, delta_loo_perm:134,
  boot_spearman:89}` (`infra/pg/savb.py`) — the law-fit + overlap engine.
- `latmech.{project_out_subspace, energy_matched_random_idx, frob, delta_frob, position_align_tripwire,
  rf_diff_contrast, mde_contrast}` (`infra/pg/latmech.py`, LATMECH); `w15_carrier.{svd_fp64:66,
  direction_scores:88, rank_select:117}` (`infra/pg/w15_carrier.py`).
- `latmech_topsig --mode {topk,randspan}` + `latmech_cell` + `latmech_overlap` + `latmech_unblind`
  (`infra/aws_pg/jobs/`, LATMECH — the σ-gate + RF + carrier-overlap + law-aggregation harness).
- `relearn.{train_adapter_qa:169, make_adapter:102, attach_adapters, LADDER_N, qa_item_hash}`,
  `reprice_stats.{recovery_fraction:80, paired_cluster_bootstrap, degenerate_cloze_filter}`,
  `text_eval.{mmlu_blankimg, mmlu_cloze}`, `diff_harvest.build_before_after`,
  `w14_localize.decoder_keys` (the 182-key list / 26L firewall).
- SAV ground-truth: `savb_unit` (`unit_*.json` G), `savc_analyze` (frozen §6 pool), `n.hidden_basis`
  (`infra/aws_pg/jobs/`); PG1 fine-tune family download/processing pattern from `invariant_core.py`.
- AWS `pg` launcher + `jobs/` convention + `pipeline.py` (server-side sequencing).

**NEW (to write + weight-free dry-run before freeze):**
- `principal_survival(W_base, W_FT, r)` (`infra/pg/relaw.py`) — pooled base→FT top-r left/right
  subspace overlap (built on `svd_fp64` + `savb.subspace_overlap`); the candidate law read `R_prin`.
- `relaw_reads.py` job — compute `{R_prin, R_dist, R_ovl, R_spec}` per (base,FT) over a family → reads.json.
- `relaw_lawfit.py` job — LOO-R² + ΔLOO-R²(read|baseline) + perm-null + held-out OOS + the §11 grid (reuses `savb`).
- `train_adapter_qa_insulated(..., mode∈{off,into}, subspace)` — gradient-projection FT (Arm-3 insulation
  / anti); per-step project decoder-weight grad off/into the cached top-σ principal subspace of W_base.
- `infra/aws_pg/jobs/relaw_insulate_cell.py` — Arm-3 orchestration (insulated/anti/standard FT → G).
- `infra/pg/tests/test_relaw.py` — the weight-free dry-run gate.

---

## Definition of done (checked at freeze, 2026-06-27)
- [x] **Phase 0:** decision named (§1.2); 5 hypotheses make opposite predictions (§1.5); MDE is one
      researcher on already-measured data (§3.1); pre-mortem folded (§8 T1–T12).
- [x] **Spec:** estimand's 5 attributes + CI (§2); falsification table (§1.5); every threshold set on
      discovery/LOO-interior/control (§6); outcome-blind grid (§11).
- [x] **Controls:** each claim has positive + null + shuffle (§5); LOO + held-out member + item
      discovery/confirmation split + frozen r + BH-FDR (§7).
- [x] **Provenance:** no baseline baked — G recomputes from `savc_metrics.json`/SAV artifacts (G1) /
      `results/latmech-*` (G2); every cited signature **re-verified against the tree at freeze** (§13);
      instrument named in the estimand (§2); generation firewall explicit (§0); weight-free dry-run
      passed (§9.1, 22 tests).
- [x] **Substrate:** own worktree `../ntm-frozen-gemma-relaw` (§0); pinned `pg-env` AMI + seeds logged;
      ephemeral zero-idle `pg` (§12).
- [x] **Execution:** fail-fast preflight is the first billable step (§9.3); journal live, predictions
      logged before unblind (§9 / §11).
- [x] **Artifacts:** registry + figure suite specified, each figure = number + CI + null (§10); lineage
      prereg→journal→result→figures + RESEARCH_INDEX row (added at result); cite-verify gate on external
      refs (§10/§12).
- [x] **Closeout:** generation firewall (verdict-level cross-gen, no number crosses); critic-before-belief
      mandatory (LATMECH lesson); post-critic figure regeneration + no-rule-swap; recompute-don't-snapshot.
- [x] An MDE is named and simple (§3.1): a CPU/SVD correlation over an already-measured family.
