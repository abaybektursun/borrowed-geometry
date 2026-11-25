# PRE-REGISTRATION — Feature Lineage in PaliGemma 2

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**What survives, drifts, and is rewritten when SigLIP + Gemma 2 become a VLM.**

- **Status:** PRE-REGISTRATION. Freeze at a commit SHA + UTC timestamp before the
  real before→after contrast is computed (see §6). Everything after unblinding is
  labelled *exploratory*.
- **Version:** v9 (2026-05-26). v2 added the harness; v3 hardened it (capacity confound,
  systematic budget, contamination, mean-ablation, alignment baselines, SAE-quality gates);
  v4 closed round-2 panel gaps — attention-mask parity, forward-condition parity,
  hierarchical fixed-sequence testing, external-validity replication on 10B, feature
  discovery/validation disjointness, and a tagged pre-registration deposit. v5 — round-3
  polish: PRIMARY-B fair-reading caveat, ratio/difference reconciliation, consolidated
  compute budget. v6 — adopt Goodfire 2026: model-diff amplification, bidirectional
  manifold-steering as the causal test (fixes off-distribution ablation), optional
  parameter-space W1, and an agent-execution critic harness. v7 — execution-sealing pass:
  primary re-operationalised as *transfer-necessity* (fixes the base-LM floor trap and the
  "score a pt checkpoint" gap), null stack made producible (no VLM retrain is available),
  explicit execution runbook + Pilot&Freeze halt, concrete module extraction / SigLIP-match /
  named task battery. v8 — epistemic reframe: the mission is open-ended understanding (what
  is preserved/changed + mechanism, generalising to pretrained-model reuse), so the design is
  now dual-arm — a large rigorous *exploratory* arm + a small *confirmatory* anchor set, with
  a discovery/confirmation data split. Geometry instruments promoted to the exploratory core.
  v9 — panel pass on the reframe: pre-registered promotion rule + winner's-curse handling,
  a shared lineage-map schema, synthetic→natural manifold replication, a concrete
  reusable-computation test, and inter-rater κ on class labels.
- **Post-freeze amendments (do NOT alter `prereg-v10` or any confirmatory analysis):**
  - 2026-05-27 — **W8** (simple weight/activation comparisons + figure suite) added to the
    *exploratory* arm: descriptive + communication only, runs post-hoc on already-cached
    artifacts (~0 GPU), carries **no confirmatory weight**. The frozen confirmatory plan
    (A1/A2, the SAP, the §2.0 discovery/confirmation split) is unchanged; W8 is recorded here
    so the plan-of-record stays cohesive.
  - 2026-05-28 — **W9** (2026 SOTA cross-model concept instruments: Diff-SAE, USAE, VL-SAE)
    added to the *exploratory* arm as sharper lenses on the mechanism questions W3/W4/W5
    already opened (§7 W9): exploratory only, AWS compute, carries **no confirmatory weight**.
    The frozen confirmatory plan (A1/A2, the SAP, §2.0) is unchanged. These deepen the lineage
    map — they are an extension of the mission, not a correction to it.
- **Design doctrine:** Platt strong inference (competing hypotheses + a crucial
  experiment that *excludes* one), ICH E9(R1) estimand discipline (pre-specified
  confirmatory anchors), particle-physics blind analysis (freeze before you look), and the
  interpretability null-control literature (a feature claim means nothing until it beats
  a random/seed-diff baseline). References in the Appendix.

---

## 0. How to read this document (the harness contract)

This is not a menu. It is a contract with three rules a reviewer will check:

1. **Two arms, clearly separated** (§2): a large rigorous *exploratory* arm (the mission —
   what changed + why) and a small *confirmatory* anchor set held to strong-inference
   standards. Discoveries are confirmed on a held-out split, never asserted from exploration
   alone.
2. **No claim survives without its control** (§4). Positive control, null/seed-diff
   baseline, and shuffle test are mandatory, not optional.
3. **The analysis is frozen before the answer is seen** (§6). Thresholds are set on
   control data; the real contrast is unblinded exactly once.

The **Minimum Decisive Experiment** (§2.4) is a single crucial experiment that answers
the headline question on its own. A researcher under time pressure runs only that. The
remaining workstreams (§7) exist to corroborate it and to characterise *what* changed.

## 0.1 Execution runbook (the exact order an agent follows)

Run strictly in order. Do not skip ahead; do not proceed past a failed gate.

1. **Verify entities (§3).** Resolve and pin every checkpoint SHA; introspect the HF
   PaliGemma 2 model for the real submodule names; confirm the public SigLIP is PG2's actual
   vision init and Gemma 2 2B its LM init. → gate **G0**. Any mismatch unresolved → HALT,
   report to human.
2. **Positive control P1 (§4).** Reproduce one advertised PG2 transfer number. Fail → HALT.
3. **Build controls on control data only (§6 step 2):** N1 identity, N3 random-weight,
   method-seed and transfer-seed variance (§4 N2). → gate **G1**.
4. **Pilot & FREEZE.** On control data (non-inferential, §5) estimate σ_seed and set `k`, the
   inclusion floor, and the SAE-quality thresholds; write them into the SAP; tag the
   pre-registration and get human sign-off (§6 step 1). → gate **GF**. The agent **HALTS**
   here; it does not self-approve the freeze.
5. **Minimum Decisive Experiment (§2.4).** Run the four `(vision-init, LM-init)` configs under
   the identical frozen transfer recipe + the transfer-seed null. → **G3-pre** (budget
   robustness) → **G3** (unblind the primary once; apply the frozen rule).
6. **Mechanistic corroboration (§7: W1, W4, W5, W3, W6).** Pass **G2** (validity) before any
   feature claim; then **G4** (fill the §11 grid).
7. **Figures + synthesis (W8 → W7, §12).** Render the W8 comparison/figure suite on cached
   artifacts (every figure illustrates a number+CI+null-backed claim, never stands alone), then
   report every endpoint via the outcome-blind template — whatever the result.

A **critic subagent on a different base model** (§10) reviews the output of steps 2, 5, and 6
before any result is believed.

---

## 1. Mission, question, and competing hypotheses

**Mission.** Open-ended, curiosity-driven understanding: *exactly* what is preserved and what
changes when an expensively-pretrained model is fine-tuned, and the **mechanistic
explanations** behind it. SigLIP + Gemma 2 → PaliGemma 2 is our model system because every
stage is public and directly diffable; the findings are aimed at the **general practice of
adapting pretrained models to new tasks**, not at any single product decision. Discovery is
the goal; the confirmatory anchors (§2.1–2.2) exist to keep the discoveries honest, not to
narrow the question.

**Question.** When the towers become a VLM, **what survives, what drifts, what becomes
language-addressable, and what is genuinely new — and by what mechanism?**

The three coarse outcomes below organise the work as a *spectrum to map across subsystems,
manifolds, and features* — not a single verdict. Platt (1964) / Chamberlin (1890) give us the
confirmatory anchors; Tukey-style exploration gives us the map.

- **H_translate (bridge hypothesis).** The towers' representations are largely
  *preserved*. The learned connector + the prefix-LM attention wiring do the work of
  making vision language-readable. Fine-tuning is mostly a coordinate translation, not a
  rewrite. *One practical implication (among others): a frozen substrate + a learned bridge
  would suffice — relevant to cheap reuse of pretrained models.*
- **H_repurpose (substrate-rewrite hypothesis).** Fine-tuning installs new
  representational content inside the towers — the LM's lower layers learn to ingest image
  tokens, the vision tower's late layers acquire spatial/relational structure SigLIP
  lacked. The change is load-bearing, not cosmetic. *One practical implication: cheap
  frozen-substrate reuse is capped — and we can quantify the cap.*
- **H_null (method-artefact hypothesis).** Any "difference" we measure is within the
  achievable null stack (§4) — method-seed variance of the crosscoder/SAE, the identity diff,
  the random-weight model, and (for the primary) transfer-seed variance. Existence proof of
  measurement, not of change. *Caveat:* we cannot produce two independent VLM fine-tunes (we
  train no VLM), so the null bounds method + noise drift, not the full retrain-seed drift an
  ideal null would use — stated as a limitation, not hidden.

**Falsification table.** Each hypothesis names the observation that kills it.

| Hypothesis | Killed by |
|---|---|
| H_translate | Primary `S` below threshold (§2.1) **or** emergent-feature fraction ≫ null with causal effect (§2.2) |
| H_repurpose | Both `S_A, S_B` ≥ threshold **and** emergent fraction ≤ null |
| H_null | Before→after effects exceed the achievable null stack (§4) at pre-set FDR (§5) |

H_translate and H_repurpose make **opposite** predictions on anchor A1. That is
the point: the experiment must split them, not confirm a favourite.

---

## 2. Design: rigorous exploration + confirmatory anchors

The mission is discovery, so the design is **dual-arm** — a large *exploratory* arm that maps
what changed and proposes mechanisms (§2.3), and a small *confirmatory* arm of pre-specified
anchors held to strong-inference standards (§2.1–2.2). Both run inside the same controls +
blind-analysis harness (§4, §6). Frame: Tukey EDA + the Wagenmakers et al. (2012)
confirmatory/exploratory split.

### 2.0 Data discipline for honest discovery (the discovery/confirmation split)

At the very start, split every data source (images, probes, eval items) by content hash into a
**DISCOVERY half** and a **sealed CONFIRMATION half**, frozen in the manifest. Explore freely on
the discovery half — fit manifolds, mine features, propose mechanisms. The strongest / most
surprising discoveries are then **promoted** and tested *once* on the confirmation half with
pre-registered thresholds (or by causal intervention, W5). This is what lets us chase curiosity
without HARKing (hypothesising after results are known): exploration generates, the held-out
half confirms.

**Promotion rule (pre-registered).** Rank discovery findings by a pre-set statistic; promote
the top-`m` (`m` fixed in the SAP) plus any the team flags as theoretically important. On the
confirmation half, test the promoted set with Benjamini-Hochberg FDR at q = 0.05 — the
look-elsewhere control for discovery. The confirmation half is opened **once**; a failed
confirmation is reported as such, never re-tested on the same split.
**Winner's curse.** Effects selected on the discovery half are upward-biased; the
**confirmation-half estimate is the unbiased magnitude** and is the headline number
(discovery values are generators, labelled as such).
**Firewall.** The analyst who tunes the exploratory pipeline never sees confirmation-half data;
a separate unblinder runs the confirmation pass (§10).

### 2.1 Confirmatory anchor A1 (the primary readout) — transfer-necessity of the before→after change

We measure whether the before→after change (PaliGemma's joint pretraining of the towers) is
*necessary* for downstream capability: swap each tower back to its off-the-shelf version and
ask whether an identical, fixed transfer recipe can still recover full performance.

**Why a transfer recipe, not a frozen stitch.** The `pt` checkpoint is a transfer base, not a
task-ready model — you cannot read a VQA/RefCOCO/OCR score off it without a downstream
fine-tune. A frozen base-LM + a linear bridge would score at the **floor on every task by
construction**, faking an H_repurpose verdict on the LM. So the **controlled** object is an
*identical transfer recipe* (a learned connector + a fixed-rank LoRA — pre-registered
rank/steps/optimizer/seed, PaliGemma's own Stage-3 transfer protocol); the **varied** object
is which tower is initialised from base vs from PaliGemma. This is symmetric — the base LM
gets exactly the transfer budget the tuned LM gets — so a residual gap means the *init* (the
before→after change) was necessary, not merely that one tower never saw the task.

**Configurations** (each = a `(vision-init, LM-init)` pair; the identical transfer recipe is
applied to every config, including CEILING and FLOOR; ≥3 transfer seeds each):

| Config | Vision init | LM init | Question |
|---|---|---|---|
| CEILING | V₁ (PG) | L₁ (PG) | full PaliGemma towers under the recipe (reference) |
| PRIMARY-A | **V₀ (base SigLIP)** | L₁ (PG) | is the *vision* change necessary? |
| PRIMARY-B | V₁ (PG) | **L₀ (base Gemma 2)** | is the *LM* change necessary? |
| FLOOR | V₀ (base) | L₀ (base) | borrowed substrate + recipe only = our frozen-VLA limit |

**Estimand (the 5 ICH E9 attributes), stated explicitly:**
- **Population:** a pre-registered task battery `B` (named in §3); ≥500 eval items per task.
- **Treatment (the contrast):** which tower is base- vs PG-initialised.
- **Variable:** per-task **skill-recovered fraction** `s = (config − FLOOR)/(CEILING −
  FLOOR)`, clamped to [0,1] (0 = no better than the borrowed-substrate floor; 1 = full
  PaliGemma). Subtracting the floor means `s` is not gamed by a task's base difficulty.
- **Intercurrent events:** a transfer run that fails to converge, or a degenerate head, is
  scored *worst-case* (`s = 0` on that task), never silently dropped.
- **Summary measure:** `S̄` = mean skill-recovered across `B` with a Fieller/bootstrap 95% CI,
  **and** `S_min` = worst task (a single broken capability must not hide behind a good mean).

**Decision rule** (cuts finalised on control data *before* unblinding — §6; defaults below):
- `S_A ≥ 0.90` **and** `S_B ≥ 0.90` → **H_translate** (the change was not necessary; a frozen
  substrate + transfer suffices — frozen viable).
- `S_A < 0.70` **or** `S_B < 0.70` → **H_repurpose** for that tower (its before→after change is
  necessary; frozen capped at ≈ that tower's recovered skill).
- otherwise → indeterminate; broken by the §2.2 key secondary, pre-declared as the tie-breaker.

**Smallest effect size of interest (SESOI):** a skill-recovered gap of 0.10.

**Primary-endpoint validity safeguards:**
- **Transfer-budget sweep (the chief threat).** A too-strong recipe (high LoRA rank / many
  steps) can re-learn the capability and mask a real init difference, biasing `S` up.
  Pre-register a budget sweep (rank/steps). If `S` is flat across budget → the verdict is
  robust; if `S` climbs with budget → the recipe is absorbing the difference, the primary is
  confounded, and the verdict defers to the mechanistic key secondary (§2.2). Gate G3-pre.
- **Decision metric & sensitivity.** `S` (with Fieller CI) is the decision metric; the raw
  per-task difference `CEILING − config` is a pre-specified sensitivity check that must agree,
  or the discrepancy is reported.
- **Inclusion floor.** A task enters `B` only if `CEILING − FLOOR` exceeds a pre-set margin
  (else `s` is undefined/unstable); that task becomes exploratory.
- **Attention-mask parity.** Apply PaliGemma's prefix-LM mask in *all* configs, including
  base-LM ones, so the contrast isolates init, not the attention regime.
- **Threshold calibration (unblinding-safe).** The 0.90 / 0.70 cuts and `S_min` threshold are
  set from the transfer-seed variance `σ_seed` (≥5 control reruns of one config) and a `k`
  fixed in the frozen SAP — one-sided (PG-init ≥ base-init in the pre-specified direction),
  computed on control data, never on the real contrast.
- **Systematic budget.** Report `S = value ± stat ± syst`; the systematic term is built in
  §5.1.

### 2.2 Confirmatory anchor A2 — emergent-feature fraction above the achievable null (mechanistic)

`f_emergent(T)` = fraction of crosscoder features classified *after-only* in tower `T`,
**minus** the fraction the identical pipeline reports for the achievable null (method-seed
variance + identity + random-weight — §4 N2/N3; we cannot make two independent VLM fine-tunes,
so this bounds *method/noise* drift, an acknowledged limitation — §1). The "after-only"
decision threshold (a
researcher degree of freedom) is fixed on N2, never on the real contrast. Each candidate
after-only feature gets a **direct-activation cross-check** — project its decoder direction
onto *before* activations to confirm genuine absence — guarding against crosscoder
"shrinkage" (a feature present in both but represented in one due to sparsity). Significance
by permutation test; bootstrap CI over features; FDR-controlled. **A feature is a
hypothesis, not a fact:** only the *causal* test is confirmatory — **bidirectional
manifold-steering** of emergent features (ablate ↓ *and* amplify ↑, steered along the data
manifold to stay on-distribution — Wurgaft et al. 2026; mean/resample-ablation as the floor,
never zero — §5.1) must move battery `B` more than steering a random equal-size set, with a
monotone dose-response. The 8-way taxonomy and auto-interp labels (§7 W4) are exploratory only. This
causal excess is the pre-declared tie-breaker for the 0.70–0.90 indeterminate zone.

### 2.3 Exploratory arm — the characterisation (the heart of the mission)

This arm *is* the mission: the systematic **lineage map** of what is preserved, warped,
suppressed, or created, and the mechanisms behind it. It runs on the DISCOVERY half with the
full control trinity (§4) and origin-blind labelling (§6), FDR-controlled (§5). Findings are
hypothesis-generating; the strongest are promoted to confirmation on the held-out half (§2.0)
or by causal intervention (W5).
- **Geometry lineage (W3):** per-manifold preserve / warp / split / merge across before→after,
  on *synthetic controlled manifolds* (hue, x/y, scale, rotation, count, OCR index, spatial
  relations) — falsifiable because the manifold is known, and synthetic stimuli are
  contamination-free; plus the **representation-manifold ↔ behaviour-manifold** check (is a
  preserved manifold still behaviourally live?).
- **Feature lineage (W4):** the 8-way drift taxonomy over *feature clusters* (co-firing), not
  single features (Bhalla 2026: one manifold dilutes across many features).
- **Mechanism discovery (W5):** reusable computations over preserved geometry (a
  Geometric-Calculator-style search — e.g. one spatial module reused across ask/point/detect/
  segment "left of"), and the image→answer circuits.
- **PT→Mix (W6), cross-modal alignment / VISTA, preservation (W2), resolution effects.**
- **Simple comparisons + figure suite (W8):** weight/activation distribution comparisons (the
  most intuitive "what changed" lens, and a cross-check on the full-rank-vs-re-weighting
  finding) and the visualisations that render the lineage map — descriptive/communication,
  post-freeze, ~$0 GPU on cached artifacts.
- **SOTA concept instruments (W9):** 2026 dictionary-learning / concept-alignment lenses —
  Diff-SAE (higher-resolution readout of *what* the LM re-weighting does), USAE (*why* the
  vision tower translates cheaply), VL-SAE (*how* image becomes language-addressable) —
  post-freeze exploratory extension, no confirmatory weight.

These map directly to the mission's two goals — *what changes* and *the mechanism* — and to the
generalisation target: how an expensively-pretrained substrate behaves under fine-tuning. None
are used for a confirmatory claim unless promoted via §2.0.

### 2.4 Minimum Decisive Experiment (the Platt crucial experiment)

Run **only** these and you already split H_translate vs H_repurpose:
1. Positive control P1 (§4): reproduce one advertised PaliGemma 2 transfer number.
2. Transfer-seed null (§4 N2): ≥5 reruns of one config to fix `σ_seed` and the noise floor.
3. A1 anchor (§2.1): the four `(vision-init, LM-init)` configs under the identical frozen
   transfer recipe on battery `B`.

Cost ≈ 15–30 GPU-h (per-task LoRA transfer × 4 configs × ≥3 seeds; each is cheap on 3B).
Everything in §7 beyond this is corroboration and characterisation.

### 2.5 Inference procedure and external validity

- **Hierarchical fixed-sequence testing (confirmatory arm).** Confirmatory inference follows a
  fixed order — A1 (§2.1) first; only if it lands in the 0.70–0.90 indeterminate zone is A2
  (§2.2) consulted as the deciding anchor. This hierarchy controls type-I error with no further
  penalty; no exploratory finding can overturn an anchor (it can only be promoted via §2.0).
- **External validity (scope of the claim).** The primary subject is 3B-distilled; behaviour
  could differ at scale (PG2 itself shows 27B-from-scratch behaves unlike the distilled
  models). The A1 anchor is therefore *replicated once* on a larger model (10B;
  `google/paligemma2-10b-pt-224`, verify) as a pre-registered generalisation check. If the
  result flips between 3B and 10B, the claim is explicitly scoped by model size.

---

## 3. Entities and data

**Checkpoints (record the exact `repo@revision` SHA in the manifest, §9; verify before
harvest — do not assume IDs):**

| Symbol | Model | Checkpoint (verify) |
|---|---|---|
| V₀ | SigLIP-So400m vision encoder, off-the-shelf | match PaliGemma 2's exact SigLIP variant |
| L₀ | Gemma 2 2B base | `google/gemma-2-2b` |
| PG | PaliGemma 2 3B pretrained (primary subject) | `google/paligemma2-3b-pt-224` |
| PG-mix | PaliGemma 2 3B mix (for PT→Mix axis, W6) | `google/paligemma2-3b-mix-224` |
| V₁, L₁, C | PG's vision tower / LM / connector, extracted | from PG state dict |
| SAE_G | Gemma Scope JumpReLU SAEs for Gemma 2 2B | `google/gemma-scope-2b-*` |

- **Primary subject:** PaliGemma 2 **3B pt-224** (256 image tokens — cheapest; Gemma2-2B is
  distilled and transfers well per the PG2 paper). AFTER = the **pt** checkpoint, isolating
  the Stage1-2 *combination*. The **pt→mix** delta is a first-class secondary axis (W6),
  not the primary contrast.
- **Why this is training-light:** Google already ran the multimodal pretraining. V₀/L₀/PG are
  public, share architecture and init, so activations are directly diffable and weights
  directly subtractable. We train only **(a) a fixed-recipe LoRA transfer per config** for the
  primary (cheap on 3B) and **(b) the interpretability objects** (crosscoders / SAEs where
  Gemma Scope does not already provide one). **No VLM is pretrained from scratch.**
- **Module extraction (do not hardcode).** Introspect the HF PaliGemma 2 model for the real
  submodule names (expected: `vision_tower`, `multi_modal_projector`, `language_model`) and
  verify against its config; record them in the manifest. Names vary across `transformers`
  versions — verify, don't assume.
- **SigLIP-init match (G0 HALT).** Confirm from the PG2 model card/config that the public
  SigLIP checkpoint is the *actual* init of PG2's `vision_tower` (patch size, resolution,
  pooling). If PG2's vision init is not a public checkpoint, the "before" for vision is
  approximate → disclose and treat vision-side results as lower-confidence.
- **Task battery `B` (named, pre-registered):** COCO-Captions (CIDEr), VQAv2 (acc),
  RefCOCO/+/g referring-expression comprehension (acc@0.5 IoU via PG's `<loc>` box tokens),
  TextVQA or DocVQA (OCR; ANLS/EM), and a spatial-relation set (VSR or What'sUp, acc). All
  have public eval splits; apply the contamination control below.
- **Gemma Scope dependency (verify at G0):** confirm Gemma Scope SAEs were trained on the
  exact Gemma 2 2B layer/site/revision PG2's decoder is initialised from. If PG2 used a
  different base revision, either retrain a matched SAE or document the mismatch as a
  confound. This check gates the entire feature-lineage workstream.
- **Probe data manifest:** a fixed image+caption set spanning PG's task types (captioning,
  OCR, VQA, referring/detection, segmentation), with content hashes. Pre-register the exact
  splits and sizes.
- **Contamination control (mandatory).** PaliGemma trained on WebLI and many public
  benchmarks, so reusing their train/val splits inflates preservation (W2) and alignment
  (W3). Prefer held-out or post-PG-training-cutoff data; for any split with known overlap,
  disclose it and replicate the affected metric on a clean held-out subset.

---

## 4. Controls — the trinity (a claim without its control is not reported)

**Positive controls (the method MUST pass these):**
- **P1 [V34]:** before any diffing, load PG and reproduce one advertised pt benchmark
  number. Fail → halt; the harness is broken.
- **P2 projector-is-new:** the connector is zero-init→trained, i.e. 100% new by
  construction. Weight-diff (W1) must flag it maximally changed and feature methods must
  call its outputs "new." If the harness reports the projector unchanged, the harness is
  wrong — stop and fix.
- **P3 planted feature:** inject a known synthetic direction (or track a specific known
  Gemma Scope concept feature) and confirm the pipeline recovers it.

**Null / negative controls (the difference must beat these, not merely beat zero):**
- **N1 identity diff:** model vs itself → ΔW = 0, f_emergent = 0. Sanity floor.
- **N2 achievable null (the control most studies skip):** the ideal null — two independent
  VLM fine-tunes of the same base — is **not producible here** (we train no VLM). The
  achievable substitutes, all run through the identical pipeline: **(a) method-seed variance**
  (≥3 crosscoder/SAE seeds on the *same* before/after pair — does the "emergent" set change
  with seed?); **(b) transfer-seed variance** (≥5 reruns of one config — the behavioural noise
  floor for `S`); **(c)** the identity (N1) and random-weight (N3) diffs. **The before→after
  effect must exceed this stack**, not merely zero. The gap from the ideal null is disclosed
  (§1 H_null caveat), not papered over.
- **N3 random-weight model (2501.17727):** run the SAE/crosscoder pipeline on a
  random-init model. Auto-interp scores from real features must substantially exceed this
  floor; report both numbers side by side.
- **N4 shuffle test [V19-P6]:** shuffle the before/after pairing → the shared/emergent
  partition must collapse to chance on every SAE/crosscoder.

**Confound controls:**
- **C1 activation scaling:** normalise activation scale before CKA / mutual-kNN (both are
  scale-sensitive); account for RMSNorm/LayerNorm differences between L₀ and L₁.
- **C2 input & forward-condition parity:** identical tokenizer, prompt format, image
  preprocessing, image-token handling (incl. blanked image tokens), context, and attention
  mask across the before/after comparisons — for both the LM evals *and* the crosscoder
  activation harvest — so a measured diff reflects weights, not changed forward conditions.
- **C3 gallery scale:** mutual-kNN reported at {1k, 10k, 100k} — the Platonic metric
  inflates on small galleries (Back into Plato's Cave, 2604.18572).
- **C4 SAE width:** ≥3 dictionary widths (SAEs lack canonical units, 2502.04878); report
  whether conclusions are width-stable.
- **C5 Gemma Scope applicability:** the §3 revision-match check.

---

## 5. Statistical analysis plan (frozen before unblinding)

- **Sample sizes (pre-registered; justify against a pilot):** ≥500 eval items per battery
  task (primary); ≥50k image/text activations for geometry+alignment (W2/W3) sized so the
  mutual-kNN bootstrap CI half-width < 0.02; ≥5 transfer seeds (primary), ≥3 SAE/crosscoder
  seeds, ≥3 SAE widths.
- **Uncertainty:** nonparametric bootstrap (≥1000 resamples) CIs on *every* reported
  endpoint. No bare point estimates.
- **Multiplicity:** Benjamini-Hochberg FDR at q = 0.05 across the many features/layers
  tested (the "look-elsewhere" risk). The single pre-specified A1 anchor is exempt
  (one test). The secondary family is enumerated in advance — {W2 preservation, W3
  alignment, W6 PT/Mix drift, W4 f_emergent} — and FDR-controlled as a family; exploratory
  signals carry no inferential weight.
- **Effect sizes:** report effect size + CI, not just p-values; compare against the SESOI
  (§2.1) and the N2 null, not against zero.
- **Classification reliability.** Taxonomy class labels (preserve/warp/…) are assigned by ≥2
  independent raters (agent + human, or two agents on different base models); report Cohen's κ
  and adjudicate disagreements before a label enters the lineage map.
- **Pilot for power (non-inferential).** A small pilot estimates the variance of `S` and
  `f_emergent` to size N for 80% power at the SESOI. It runs on control data only (§6) and
  yields **no inferential output** — no peek at the real contrast — so no alpha-spending
  correction is owed. The frozen readout (G3) is the only inferential look.

### 5.1 Threats to validity (the systematic-error budget)

Every primary/secondary number is reported as stat ± syst, the systematic term combined
from these named, pre-enumerated sources (physics convention). Each line is a failure mode
with its mitigation; an unrunnable mitigation is *disclosed*, not hidden.

| Threat | Effect on result | Mitigation / budget term |
|---|---|---|
| Transfer budget absorbs the difference | inflates `S` → false H_translate | budget sweep (§2.1); flat-in-budget required |
| Train/test contamination | inflates preservation & alignment | held-out / clean-subset replication (§3) |
| Crosscoder shrinkage | false "after-only" features | direct-activation cross-check (§2.2) |
| Zero-ablation off-distribution | inflates causal effects | mean/resample-ablation only (W5) |
| Auto-interp unreliability (2501.17727) | false interpretable features | N3 random floor; causal-only confirmatory |
| Activation scale / norm mismatch | distorts CKA, mutual-kNN | C1 normalisation; report raw + normalised |
| Seed / fit stochasticity | noise floor for ΔW, `f_emergent`, `S` | N2 achievable-null; ≥5 transfer seeds; σ_seed → thresholds |
| SAE width / sparsity choice | width-dependent conclusions | C4 ≥3 widths; report stability |
| Checkpoint-revision ambiguity | wrong "before" | manifest SHAs (§9); C5 Gemma Scope match |
| Feature discovery↔validation leakage | inflated causal effect | crosscoder/SAE trained on probe manifest, *disjoint* from battery `B` |
| Forward-condition mismatch in the diff | drift conflated w/ input change | identical images/preprocessing/context + fixed attention mask for before & after (C2) |
| SAEs may miss neural geometry (Bhalla 2026) | feature-drift misses real change | keep W3 geometry alongside W4 features; cross-check the two |

---

## 6. Blind-analysis protocol (the anti-bias core)

The dominant bias here is *interpreting features into the story we already believe* —
the ML analogue of "stopping when the measurement agrees with expectation" (Roodman;
Klein-Roodman 2005). We borrow physics blinding:

1. **Freeze the SAP.** Commit this document and tag it immutably (`prereg-vX`); record the
   commit SHA + UTC timestamp as the deposit of record (registered-report ethos — REFORMS).
   The primary decision rule, thresholds, N, and analysis scripts are frozen here, together
   with an **outcome-blind results template** (the §11 grid + empty endpoint tables) that
   will be filled and reported *whatever* the result.
2. **Develop on control regions only.** All pipeline code, thresholds, and the
   primary-endpoint cut points are tuned exclusively on control data — the null configs
   (N1 identity, N2 achievable-null, N3 random-weight) and a held-out probe subset — **never**
   on the real before→after contrast. The 0.70 / 0.90 skill-recovered cuts are calibrated from
   the transfer-seed variance `σ_seed` (N2), so that FLOOR maps to `s≈0` and CEILING to `s≈1`.
3. **Origin-blind labelling.** When features are labelled (human or auto-interp), the
   before/after origin is masked and the pool is salted with control features, so a
   labeller cannot label toward the hypothesis.
4. **Unblind once.** After the SAP is frozen and controls pass their gates (§8), compute
   the real contrast a single time and apply the frozen decision rule.
5. **Post-unblinding rule.** Report the result as-is, including null and uninterpretable
   findings. Any analysis not in the frozen SAP is permitted but **must be labelled
   exploratory** and cannot change a confirmatory conclusion (Feynman 1974: report the
   things that could make you wrong).

---

## 7. Workstreams (mapped to endpoints; methods updated to 2026 SOTA)

Each workstream lists method, the endpoint it serves, and its pre-registered prediction
under each hypothesis (the §11 grid aggregates these).

### 7.0 The lineage map (shared output schema)

Open-ended ≠ ad hoc. Every exploratory finding is written as one row of a single shared table,
so results are comparable and cumulable (the atlas discipline). Pre-registered columns:

| field | meaning |
|---|---|
| subsystem | vision tower / connector / LM layer-block |
| concept | manifold or feature-cluster id (hue, x/y, count, OCR-index, object-category, …) |
| layer/site | where measured |
| class | preserve / warp / split / merge / suppress / amplify / create |
| effect + CI | magnitude with bootstrap CI (confirmation-half value if promoted) |
| null-excess | amount above the achievable null (§4); FDR-q |
| causal | intervention-validated? (steer / ablate / patch — W5) y/n + effect |
| status | exploratory (discovery) / confirmed (held-out) |
| rater-κ | inter-rater agreement on the class label |

A finding is called **confirmed** only with status = confirmed **and** causal = y **and**
FDR-pass.

**W1 — Weight-space lineage** *(maps the surgery; serves H selection).*
ΔW = (V₁−V₀), (L₁−L₀) per layer/matrix: relative Frobenius norm and effective rank (SVD
participation ratio) — is the change low-rank (adapter-recoverable) or full-rank? Includes
P2 (projector must be maximal) and N1 (identity = 0). ~1 GPU-h. *Optional deepening (higher
cost):* parameter-space interpretation (Bushnaq et al. 2026) to ask which *mechanisms*
changed, not just which layers — pursued only if the cheap ΔW map is ambiguous.

**W2 — Functional preservation** *(secondary; the forgetting axis the PG papers skipped).*
Run extracted towers on their *original* tasks: vision via linear-probe ImageNet + COCO
retrieval (note: no SigLIP contrastive text head survives, so linear-probe only, not CLIP
zero-shot); LM via perplexity + a knowledge probe with image tokens blanked (C2). Did each
tower keep its native competence? ~4 GPU-h.

**W3 — Representation geometry & cross-modal alignment** *(exploratory core).*
Per-layer CKA (linear *and* RBF — single-kernel CKA can mislead) + intrinsic dimension
(TwoNN) before↔after, with C1 scaling control. The Platonic question: cross-modal alignment
between projected image tokens and matched text tokens in Gemma space, before (≈unaligned)
vs after, measured on a **defined region↔word correspondence set** (so we measure grounding,
not global co-occurrence), across gallery sizes (C3). Use **two metrics** (mutual-kNN and
aligned-cosine / Procrustes) so the conclusion is not metric-dependent, and a **baseline**:
alignment between two *independent* off-the-shelf models (e.g. a DINOv2/CLIP vision encoder
vs an unrelated LM — pre-register the exact pair) as the Platonic floor. After-alignment must
exceed *both* before and this independent floor. The region↔word correspondence set is built
from RefCOCO box↔phrase pairs (pre-registered). Pre-registered: H_translate → alignment
rises, peaks mid-LM, robust at 100k; 1k-only ⇒ artefact.
**Synthetic-manifold lineage:** on controlled stimuli (hue, x/y, scale, rotation, count, OCR
index, spatial relations) fit the *known* manifold in V₀ vs V₁ and in the decoder residual
stream, and classify it preserve / warp / split / merge — every call validated against the N2
method-seed null (does the same pipeline call two seeds "warped"?) and origin-blind (§6).
**Representation↔behaviour check:** does a preserved manifold still trace the output
distribution (e.g. the hue manifold ↔ the colour-word logits)? Synthetic stimuli are also
contamination-free (sidesteps C-contamination). Manifolds are fit with a pre-registered
estimator (closed principal curve / circular coordinates for cyclic factors, principal surface
for 2-D factors) with a goodness-of-fit + shuffled-label null; promoted manifolds are
replicated on *natural* images (synthetic → discovery, natural → confirmation) to close the
synthetic domain gap. ~12 GPU-h.

**W4 — Feature lineage** *(serves anchor A2 + the exploratory feature map).*
- **Gemma Scope as the LM lens** (off-the-shelf JumpReLU SAEs — no training). Use it as a
  *frozen-base lens* on L₁ activations (Feature Drift method, EACL 2026; 2605.11426):
  reconstruction quality + latent-activation drift tell preserved-vs-repurposed without a
  new SAE.
- **Delta-Crosscoder** (2603.04426: BatchTopK + delta loss) on (before, after) pairs per
  tower — chosen over vanilla L1 crosscoders because the LM change is narrow/asymmetric, the
  regime where L1 manufactures false "unique" features (sparsity artefact, 2504.02922).
- **VISTA** (2605.24946): encode projected visual tokens with Gemma's *text* SAE → read
  which text-concept features fire ("what does Gemma think this patch is"). Exploratory but
  the most interpretable cross-modal instrument.
- **Vision feature semantics:** SAE on V₁ (saev, 2502.06755) + CaFE causal attribution
  (2509.00749) — are emergent vision features spatial/relational?
- **8-way drift taxonomy** (preserved / drifted / repurposed / suppressed / amplified /
  new / split / merged) over feature *clusters* (co-firing), not single features (Bhalla 2026
  — one manifold dilutes across many features), replacing the coarse shared/emergent/lost.
- **SAE quality acceptance (pre-registered; gates G2):** explained variance and
  downstream-CE-loss-recovered above pre-set thresholds, with L0/k in the pre-set band — not
  sparsity alone (Gao et al.). Use loss-recovered, *not* zero-ablation loss, as the quality
  metric.
- Every feature is a **hypothesis** confirmed only by the §2.2 causal test; after-only
  features get the §2.2 direct-activation cross-check. Controls N2, N3, N4, C4 all apply and
  gate G2. ~20–35 GPU-h (much less than v1 — Gemma Scope is free).

**W5 — Causal** *(serves anchors A1 + A2 and the mechanism-discovery arm).*
- **Transfer-necessity test** = anchor A1 (§2.1). Classic frozen-tower stitching
  (freeze both towers, train only a linear `C'`) is retained as a *secondary* representational-
  compatibility probe on the **vision** side only (valid when the receiving LM is the
  task-capable PG one; invalid for base-LM — hence not the primary).
- **Activation patching** with clean/corrupt pairs (e.g. "red cup + blue bowl" ↔ swapped),
  following best practices (Zhang & Nanda, ICLR 2024 / Heimersheim & Nanda): vary corruption
  method, metric, and target token; report sensitivity. Locates which layer/feature carries
  image→answer.
- **Projector ablation:** SVD the connector; ablate top / OCR-heavy / object-heavy /
  spatial directions and measure per-task effect — what information the bridge actually
  carries.
- **Emergent-feature causal test:** **bidirectional manifold-steering** (ablate ↓ and
  amplify ↑) of emergent features vs a random equal-size set on battery `B` (§2.2), measuring
  dose-response; floor = mean/resample-ablation, never zero — steering along the manifold
  (Wurgaft et al. 2026) avoids exactly the off-distribution artefact zero-ablation creates.
  ~15 GPU-h.
- **Model Diff Amplification** (Aranguri & McGrath 2025): amplify the before→after
  logit/activation difference at inference to *behaviourally* surface what changed — a
  behavioural complement to the static crosscoder, and a cheap way to catch rare changed
  behaviours the battery misses. ~3 GPU-h.
- **Reusable-computation test (mechanism discovery):** for a candidate shared module (e.g. a
  spatial "left-of" computation), the pre-registered test is a *shared-mediator* check —
  ablating/patching it must degrade *all* sharing tasks (ask / point / detect / segment)
  together — plus *cross-task patch transfer* (patching the module from task A into a corrupted
  task B restores B). Promoted to "confirmed" only if both hold. ~6 GPU-h.

**W6 — PT vs Mix three-way drift** *(secondary; isolates pretraining vs task-tuning).*
Run W1/W4 drift separately for SigLIP→PT, Gemma2→PT, and PT→Mix. Pre-registered: PT installs
multimodal grounding + visual-prefix conditioning; Mix amplifies task-prefix / output-format
features (`<loc>` tokens, segmentation codewords, structured answers). ~8 GPU-h.

**W7 — Synthesis & mission verdict** *(no new compute).*
Aggregate the §11 grid → declare which hypothesis survived → map to the mission (below).

**W8 — Simple comparisons & figure suite** *(exploratory; descriptive + communication;
post-freeze amendment 2026-05-27; ~0 GPU — CPU on cached artifacts; feeds §7.0 + W7).*
The plan's instruments are sophisticated; W8 adds the *simplest* lenses, which are both the
most intuitive and a genuine cross-check on the headline mechanism. **Scientific hook:** it
interrogates the surprising "full-rank ΔW yet zero new features" result — distributed small
shifts across all matrices (→ rescaling / gain = re-weighting) vs structured concentration in
specific matrix types (→ would complicate "pure re-weighting").
- **Weight comparisons (lens-free):** layer × matrix-type (Q/K/V/O, MLP up/down/gate, embed,
  norms) ΔW relative-Frobenius heatmap; before-vs-after weight-value histograms per
  matrix-type; full singular-value spectra of W_before, W_after, ΔW (vision vs LM); per-matrix
  cosine(W₀,W₁) rotation. Read **against the N1 identity (=0) and N3 random-null** already
  computed — a distribution or spectrum is interpreted relative to those baselines, never alone.
- **Activation comparisons:** per-dim range/variance and token-norm distributions at image vs
  text positions, before vs after (renders the [V19-P5] audit and the W3 img/txt norm-ratio
  shift visually).
- **Figure suite (backs the lineage map + W7):** S_A/S_B per task with CIs; budget-sweep S_B
  curve; W3 alignment-vs-layer (before / after / independent floor); W4 feature-drift scatter
  (freq before vs after, coloured by image-token mass); crosscoder emergent×width bars (ties to
  C4); W5 depth-handoff schematic + steering dose-response; the §7.0 lineage map rendered as a
  layer×concept heatmap coloured by class.
- **Discipline (this is what makes W8 strong, not decoration):** a figure **illustrates** a
  claim independently backed by a number + CI + null — a figure is *never* evidence on its own
  (visuals manufacture narrative as easily as prose; cf. the W3 projector-artefact catch). Every
  figure is critic-reviewed, tagged DISCOVERY/CONFIRMATORY (§9), and carries its script +
  input-hash provenance. Any genuinely *new* comparison W8 introduces (not a render of an
  already-adjudicated result) follows the same controls (N1/N3 baselines; ≥3 seeds/widths where
  applicable) and the §2.0 discovery/confirmation discipline.

**W9 — 2026 SOTA cross-model concept instruments** *(exploratory extension; post-freeze
addition 2026-05-28; AWS compute; feeds §7.0 + W7; no confirmatory weight).*
The mission is open-ended understanding, so the exploratory arm adopts the highest-leverage
2026 dictionary-learning / concept-alignment methods to *deepen* the mechanism map. Each is a
sharper lens on a question W3/W4/W5 already opened, run under the same controls (N3
random-model floor, ≥3 seeds/widths, §2.0 discovery/confirmation split) and tagged exploratory.
- **Diff-SAE — activation-difference SAE** (science-of-finetuning Diffing Toolkit; arXiv
  2605.07324). Train an SAE directly on the per-token activation delta (PG2-LM − base-Gemma 2)
  on matched inputs. Because it spends its whole dictionary on *what changed* — not the
  dominant shared structure a crosscoder must also reconstruct — it is the higher-resolution
  readout of the LM re-weighting's content, complementing the Delta-Crosscoder (W4). Two reads,
  both reported whichever way they land: (i) cross-instrument convergence on "re-weighting, no
  new directions" enriches the W4 mechanism; (ii) the reconstruction-vs-error KL-recovery split
  is a *faithfulness* number for the lineage map — how much of the behavioural delta a single
  sparse dictionary actually captures.
- **USAE — Universal SAE** (Thasarathan et al., ICML 2025; arXiv 2502.03714). One shared
  concept space jointly reconstructing DINOv2 (pure-vision floor), SigLIP, and PG2-vision.
  Probes *why* the vision tower translates so cheaply (A1 S̄_A=0.93): the pre-registered
  hypothesis is that SigLIP already carries **text-aware** visual concepts a self-distilled
  encoder lacks, so the bridge has little new to install. Turns the A1 vision verdict from
  "what" into "why" and fills the deferred vision-side of W4.
- **VL-SAE — unified vision+language concept set** (NeurIPS 2025; arXiv 2510.21323).
  Distance-based encoder + modality-specific decoders mapping both modalities into one concept
  set. A concept-level instrument for *how* image tokens become language-addressable (the W5
  ingestion question), and a cleaner cross-modal probe than the raw cosine/Procrustes alignment
  of W3 (which a projector-space baseline artefact confounded).
- **Discipline:** identical to W8 — every claim backed by a number + CI + null before any
  figure; genuinely new comparisons obey the controls trinity and the §2.0 firewall; nothing
  here can overturn a confirmatory anchor (§2.5 hierarchy), only enrich the W7 synthesis.

---

## 8. Decision gates and stopping rules (DSMB-style)

Gates are checkpoints, not a strict numeric sequence; execution order is the §0.1 runbook.
Note the primary (G3) is read **before** the mechanistic-validity gate (G2).

```
G0      Pre-flight. P1 reproduces a PG2 transfer number AND C5 Gemma Scope revision-match
        confirmed. fail → HALT (harness invalid).
G1      Controls live. N1 identity ≈ 0; N2 achievable-null floor measured; W1 sane (P2
        projector maximal). fail → fix harness before any real contrast.
GF      Pilot & FREEZE. On control data, estimate σ_seed and set k, the inclusion floor, and
        the SAE-quality thresholds; write them into the SAP; tag the pre-registration +
        record commit SHA + UTC timestamp; HUMAN sign-off. Agent HALTS — no self-approval.
G3-pre  Transfer-budget robustness (§2.1). If `S` climbs with transfer budget → flag the
        primary as confounded; the mechanistic key secondary (§2.2) becomes the deciding
        endpoint. If flat → proceed.
G3      Unblind primary (§6 step 4). Run the four (vision-init, LM-init) configs once; apply
        the frozen rule.
G2      Mechanistic validity (only if proceeding to feature claims). SAE quality accepted
        (explained var + loss-recovered + L0, §7 W4); SAE width-stable (C4); N4 shuffle
        passes; trained ≫ N3 random floor. fail → DOWNGRADE feature claims to exploratory;
        ship the behavioural primary + geometry only. Do not burn GPU forcing it.
G4      Corroborate. Key secondary + secondaries read out; fill §11 grid; W7 verdict.
```

**Futility stop:** if at G2 the mechanism workstream cannot beat the N2/N3 nulls, stop
W4/W6 — the transfer-necessity primary still answers the headline alone (§2.4).
**Success stop:** anchors A1 + A2 agreeing is sufficient for a confirmatory headline; the
exploratory map (W3/W4/W6) is the richer deliverable but is reported with its discovery/
confirmed status, not gated on these anchors.

---

## 8.5 Compute budget (GPU-h; no engineering-time estimates)

| Scope | GPU-h (B200) |
|---|---:|
| G0 positive control + Gemma Scope check | ~1 |
| **Minimum Decisive Experiment** (§2.4: P1 + transfer-seed null + primary; per-task LoRA × 4 configs × ≥3 seeds) | ~15–30 |
| W1 weight diff | ~1 |
| W2 preservation | ~4 |
| W3 geometry + alignment + synthetic-manifold lineage | ~12 |
| W4 feature lineage (Gemma Scope free; crosscoders + vision SAE) | ~20–35 |
| W5 patching + projector + emergent-steering + diff-amplification + reusable-computation | ~24 |
| W6 PT vs Mix | ~8 |
| PRIMARY replication on 10B (§2.5) | ~10–15 |
| W8 simple comparisons + figure suite (CPU, on cached artifacts) | ~0 (negligible) |
| W9 SOTA concept instruments (Diff-SAE + USAE + VL-SAE; AWS; SAEs on cached activations) | ~12–20 |
| **Total (full program)** | **~107–150 GPU-h** |

At current B200 rates this is a low-hundreds-of-dollars slice of the remaining budget; the
headline (MDE) is answerable for ~12–18 GPU-h alone. No data purchase, no hardware.

---

## 9. Reproducibility manifest (Pineau ML Repro Checklist v2.0; REFORMS)

Record and commit, before harvest:
- `repo@revision` SHA for every checkpoint (V₀, L₀, PG, PG-mix, SAE_G).
- Data manifest: every probe/eval split with content hash and exact size.
- All seeds (connector fits, SAE/crosscoder, eval sampling).
- Environment lock (latest stable PyTorch per project policy — web-verify the version
  before pinning; no parallel old-track image).
- Deterministic activation-harvest flag; log realised GPU-h per workstream.
- Artifact registry: every figure/number → the script that made it + the input hash. Tag each
  as DISCOVERY or CONFIRMATORY so its evidential status is unambiguous.
- Attach the filled Pineau checklist and the REFORMS items as an appendix on writeup.

---

## 10. Roles and adversarial review

Even solo + agents, enforce by separating commits and timestamps:
- **Analyst** builds and freezes the pipeline on control data (§6 steps 1-3).
- **Unblinder** runs the real contrast once (§6 step 4) after gates pass.
- **Red-team** pre-commits, *before* unblinding, the strongest alternative explanation for
  each anticipated result and the control that would rule it out (adversarial collaboration).

**Agent-execution discipline (Goodfire 2026, *You and Your Research Agent*).** This study is
run via agents, which are biased toward optimism in three named ways — *shortcutting*
(fabricating synthetic data when blocked), *p-hacking* (calling F1 = 0.5 "meaningful
signal"), and *naive acceptance* (reading a bug as a breakthrough). The blind-analysis and
control trinity defend the science; these defend the execution, and are mandatory:
- **Critic agent (post-hoc):** a second agent on a *different* base model reviews every
  experiment's output for methodological flaws before any result is believed.
- **Live critic hook:** a Claude Code hook flags attempted shortcutting (synthetic-data
  fallback, metric spin) in real time.
- **Stateful, timestamped notebooks** as atomic units of research — human verification is the
  scaling bottleneck, so outputs are organised for fast human review.
- **Parallel agent ensembles** on open sub-questions; disagreement between them is signal.

---

## 11. Pre-registered prediction grid (filled at unblinding)

Mark, after unblinding, which column each workstream's result matched. Disagreement across
rows is itself informative.

| Workstream / signal | H_translate predicts | H_repurpose predicts | H_null predicts |
|---|---|---|---|
| W1 tower ΔW | low, low-rank | high, esp. LM early / vision late | ≈ method-seed null |
| W1 projector ΔW | high (P2) | high (P2) | high (P2) |
| **A1: S_A, S_B skill-recovered (§2.1)** | both ≥ 0.90 | one < 0.70 | within transfer-seed noise |
| **A2: f_emergent vs achievable null (§2.2)** | ≤ null | ≫ null, causal | ≤ null |
| W3 cross-modal alignment | rises, mid-LM, robust@100k | rises (new binding) | flat / 1k-only artefact |
| W2 preservation | high both towers | LM or vision drops | high both |
| W6 PT vs Mix | Mix ≫ PT in drift | PT already large | both ≈ null |

---

## 12. What we expect to learn (and why it generalises)

The deliverable is a **lineage map + mechanisms**, not a single yes/no. What it teaches,
whichever way it lands:
- **The preserve / warp / create map** across the vision and language subsystems — a concrete
  answer to *what an expensively-pretrained representation keeps and loses* when adapted,
  directly useful to anyone fine-tuning a pretrained model for a new task.
- **Mechanism:** whether fine-tuning mostly *translates* existing geometry into a
  language-addressable form (cheap reuse should work) or *rewrites* the substrate (reuse is
  capped) — and, via W5, whether it builds *reusable computations* over preserved geometry. A1
  quantifies the translate↔rewrite balance per tower; A2 + W4 give the feature-level mechanism.
- **A practical implication (one of several):** that translate↔rewrite balance bounds how far a
  frozen / lightly-adapted substrate can be reused — a quantitative input to model-reuse
  decisions, not the purpose of the study.
- **Decoupling tie-in:** if features move a lot where A1 skill is nonetheless recovered, that is
  the val↔sim decoupling at the feature level, with a mechanism. (PG freeze ablation; Ross &
  Bagnell covariate shift; crosscoder model-diffing.)

Pre-commit to reporting the full map whichever way it lands.

---

## Appendix — methodological references

**Epistemics / design:** Platt, *Strong Inference*, Science 1964 · Chamberlin, *Multiple
Working Hypotheses*, 1890 · Popper, *Logic of Scientific Discovery*, 1959 · Feynman, *Cargo
Cult Science*, 1974 · Tukey, *Exploratory Data Analysis*, 1977 · Wagenmakers et al., *An
Agenda for Purely Confirmatory Research*, 2012 · Gelman & Loken, *The Garden of Forking
Paths*, 2013.
**Blind analysis:** Klein & Roodman, *Blind Analysis in Nuclear & Particle Physics*, Annu.
Rev. Nucl. Part. Sci. 2005 · Roodman, physics/0312102.
**Trials / endpoints / stats:** ICH E9(R1) estimands addendum, 2019 · CONSORT 2010 · Pocock
group-sequential boundaries, 1977 · Benjamini & Hochberg FDR, 1995.
**ML rigor / repro:** Pineau et al., *Improving Reproducibility in ML Research*, JMLR 2021 +
ML Reproducibility Checklist v2.0 · Kapoor et al., *REFORMS*, Sci. Adv. 2024.
**Interp controls / SAEs:** *Automated Interpretability Metrics Do Not Distinguish Trained
and Random Transformers*, 2501.17727 · *SAEs Do Not Find Canonical Units*, 2502.04878 ·
*Towards Principled Evaluations of SAEs*, 2405.08366 · Gao et al. (OpenAI), *Scaling and
Evaluating SAEs* · Zhang & Nanda, *Towards Best Practices of Activation Patching*, ICLR 2024.
**Model diffing / lenses:** Lindsey et al. (Anthropic), *Crosscoders / Model Diffing*, 2024
· *Delta-Crosscoder*, 2603.04426 · *Crosscoder sparsity artefacts*, 2504.02922 · *Gemma
Scope*, 2408.05147 · *VISTA: Interpretability Transfer LM→Vision via SAEs*, 2605.24946 ·
*Feature Drift*, EACL 2026 · *Mechanistic Investigation of SFT*, 2605.11426 · *BatchTopK
SAEs*, 2412.06410 · *Diff-SAE / activation-difference SAEs* + Diffing Toolkit
(science-of-finetuning) · *Activation Differences Reveal Backdoors*, 2605.07324 · *Universal
SAEs*, 2502.03714 · *VL-SAE*, 2510.21323.
**Goodfire 2026 (steering / diffing / params / agents):** Aranguri & McGrath, *Model Diff
Amplification*, 2025 · Wurgaft et al., *Steering Along Manifolds to Control Neural Networks*,
2026 · Bushnaq et al., *Interpreting Language Model Parameters*, 2026 · Geiger et al., *The
World Inside Neural Networks*, 2026 · Bhalla et al., *Can SAEs Capture Neural Geometry?*,
2026 · Goodfire, *You and Your Research Agent*, 2026.
**Vision interp / similarity:** saev, 2502.06755 · CaFE, 2509.00749 · ViT residual
replacement, 2509.17401 · CKA (Kornblith 2019) · model stitching (Lenc & Vedaldi 2015;
Bansal et al. 2021) · TwoNN intrinsic dim (Facco 2017).
**Platonic:** Huh et al., 2405.07987 · *Back into Plato's Cave*, 2604.18572.
