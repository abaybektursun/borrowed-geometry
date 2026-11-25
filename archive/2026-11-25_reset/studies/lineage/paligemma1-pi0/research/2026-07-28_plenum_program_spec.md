# PLENUM — program pre-registration: complete the map (zero pending cells)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **The deliverable is a completed map.** After full execution, every cell of the refactored
> lineage map (UNITS × PROBES) is in exactly one terminal state — **measured** (verdict + scope +
> artifact pointer), **impossible** (structural reason), or **VOID** (a named gate ran and failed) —
> and no cell is *pending*. "Filled" is a mechanical predicate computed by the map renderer, not a
> judgment. The program also converts the map from a coverage object into a **prediction ledger**:
> every behavioral cell is predicted from frozen rules *before* it is measured, so completion and
> theory-testing are the same act. The mission sentence being served: *what gets changed and what
> gets preserved as production-grade models are fine-tuned* — now measured uniformly, not by
> per-experiment selection.

## 0. Status & provenance

- **Type:** program pre-registration (confirmatory where sealed; census/discovery where marked).
  **NOT YET FROZEN.**
- **Pre-freeze amendment 2026-07-28-b (executor review, three defects):** unit count corrected
  31 → **32**; the law's **fit population pinned** (the 26 PG1-hop children; U3/U3c held out as
  sealed prediction targets); H_embed-carrier split into two hypotheses with separate kill rows;
  budget ladder re-armed (trigger = projected total exceeds the cap, not >20% overrun — with 3%
  headroom the old trigger could only fire after breach).
- **Pre-freeze amendment 2026-07-28-c (executor review, split blast-radius):** §11 rows 5/12
  renamed to the split hypotheses (a stale identifier in the sealed grid was the one dangerous
  residual); held-out set conformed to §2.1 — **U3/U3c only**; U4 excluded from law scoring
  (membership undefined; floor-by-construction would inflate the out-of-population score) and
  kept as the N4 floor control.
- **Freeze mechanics:** merge `science/lacuna` → `main`; branch `science/plenum`; worktree
  `../ntm-frozen-gemma-plenum` (symlink `.pgvenv` before any `pg run`); tags
  `plenum-freeze-<arm>-<date>` + spec sha256 + UTC. Reuse ledger (§13) re-verified line-by-line at
  freeze. `HF_HUB_DISABLE_XET=1` and `hf_online_setup()` before transformers in every job.
- **Parents (verdicts only — recompute every number from its artifact):**
  - `2026-07-28_lacuna_result.md` — the ladder instrument + its seven attack points (each becomes a
    PLENUM fix); the unfailable-srank-band lesson; the embed trap; the forced-choice reversal;
    Arm-3 F0 (U3/U4 banked to `s3://…/weights/lacuna_units/`); the LIBERO suite-tag defect.
  - `2026-07-27_lacuna_program_spec.md` — instruments, gates, and label rules PLENUM inherits.
  - The map refactor (this conversation, 2026-07-28): UNITS × PROBES × MAP + claims ledger;
    Tier-1 invariant ("no unit without a full Tier-1 row"); Tier-2 frozen selection; Tier-3 triggers.
  - `2026-06-12_sav_a_result.md` (dynamics estimand) · `2026-06-18_n5a_libero_aws_probe.md` (control
    harness) · FLENS / GRAIN / REGRAIN memories (SAE instrument lessons) · `invariant_core*` (the
    24-FT roster + capture infra) · CARRY (the banked 24 PG1 ΔW).
- **Baseline discipline.** `python scripts/compute_baselines.py > docs/BASELINES.md` + SHA at
  analysis time for anything it covers; base ppl anchor recomputed digit-exact on every load
  (invcore-FUNC reference); no threshold imported from any prior report. **Any spectral-band test
  MUST ship with the base-matrix control attached** (the LACUNA 2c lesson) — a band 123/126 base
  matrices also fail is not a null.
- **Firewall.** Gemma-1/PG1/π0 numbers only; PG2 enters verdict-level. Raw-ΔW vs install-gradient
  objects never compared (`reference_fperp_two_objects`).
- **Critic-before-belief is a hard runbook step this time.** LACUNA disclosed that no independent
  critic ran. PLENUM's result doc is not DONE until an adversarial pass by a different model has run
  on the frozen result bundle and its findings are folded or rebutted in writing (§9 step 10).

## 1. The completion criterion, the decision, hypotheses

### 1.1 The map being completed

- **UNITS (32 + synthetic controls):** `gemma-2b` (u-base) · STITCH-0 (u-stitch, control unit) ·
  PG1 (u-install) · the **24 HF PG1 fine-tunes** (u-ft-*, roster = the invariant_core constant,
  verified at freeze) · π0 (u-pi0) · π0.5 (u-pi05) · U3 PG1+fresh-expert (u-u3) · U4
  random-VLM+fresh-expert (u-u4) · U3c co-trained variant (u-u3c, NEW) · synthetic controls
  (matched-random-ΔW, random decoder). Each unit row carries its **recipe descriptor** (supervision
  present, insulation, provenance status — filled from cite-verified sources only).
- **Role partition (fixed at freeze, unambiguous):** the **law fit population = the 26 PG1-hop
  children** (24 FTs + π0 + π0.5) — the units that *are* fine-tunes of PG1 with a recipe. PG1 and
  `gemma-2b` are references/ceilings, never fit rows. STITCH-0 and the synthetics are controls.
  **U3 and U3c are the held-out prediction targets**: their behavioral cells are predicted from
  the fitted law (sealed before their measurement) and score it out-of-population; they never
  enter the fit. **U4 is not a law target** — it has no PG1 recipe (the membership predictor is
  undefined on it) and its faculty cells sit at floor by construction; it serves solely as the
  Arm-3 floor control (§5 N4).
- **PROBES:** component {LM backbone, vision tower, projector, embedding/head, action expert,
  whole-system} × layer {weights, geometry, features, behavior, dynamics} × faculty (behavior:
  VQA, OCR, grounding, caption, text-recall, reading, control) × readout (generation,
  forced-choice, cloze, MCQ, ppl, task-native), each with instrument identity + validity bounds.
- **Terminal-state predicate (the program's definition of done):** the renderer
  (`scripts/plenum_map_render.py`, NEW) emits `pending=0` over: (i) the full Tier-1 grid for all
  units; (ii) the Tier-2 cells named by the frozen selection rule (§3.4); (iii) every Tier-3
  trigger resolved (fired → measured; not-fired → recorded with the trigger value). Impossible
  cells (e.g., image faculties on `gemma-2b`, action on non-policy units without an expert) are
  enumerated at freeze in `map_impossible.json` — a cell may not be declared impossible after
  measurement begins.

### 1.2 The decision

PLENUM's outcomes change different things per arm, and each pair of competing hypotheses forces
different next programs: (Arm 1) whether faculty survival is **predictable from the recipe** — if
yes, the program finally has a predictive law with practical reach (know what a fine-tune will
destroy *before* training); if survival tracks update magnitude or intrinsic fragility instead, the
recipe story is a 2-point coincidence and dies here. (Arm 2) whether the feature layer shows the
install/consumption at all on this lineage — fills the last blocked row either way (measured or
gate-VOID). (Arm 3) whether the VLA hop **installs** an adaptation substrate, and — the film — the
*order and shape* of consumption vs installation, plus the **causal** recipe test (does adding VL
co-training to the same control fine-tune spare the faculties LACUNA saw spared?). (Arm 4) *where*
π0.5's retained multimodal function lives (embedding vs interface vs mid-stack) — the mechanism
cells the endpoint map cannot supply.

### 1.3 Competing hypotheses + falsification tables

**Arm 1 — the survival×recipe law** (primary: the 26-hop-children × 6-faculty behavioral grid;
fit population per §1.1's role partition):

| id | hypothesis | prediction on the grid |
|---|---|---|
| **H_recipe** | a faculty survives a hop iff faculty-typed supervision is in the hop's recipe | survival ~ recipe-membership; cross-survival asymmetries (vqav2-FT keeps VQA, drops loc; refcoco-FT the mirror) |
| **H_magnitude** | survival is monotone in the unit's ‖ΔW‖; faculty-independent | within-unit survival uniform; ordering across units tracks ‖ΔW‖ |
| **H_fragility** | the faculty ordering is intrinsic (VQA hardy … loc fragile), unit-independent | same faculty ordering in every unit regardless of recipe |
| **H_similarity** (refinement of H_recipe) | survival graded by task-similarity, not binary membership | membership-mismatched but similar faculties survive partially |

| hypothesis | killed by |
|---|---|
| H_recipe | membership adds no held-out predictive power over ‖ΔW‖ (ΔLOO ≤ 0), or the MDE cross-grid comes back symmetric |
| H_magnitude | within-unit faculty *splits* at fixed ‖ΔW‖ (any unit with one faculty retained and another consumed) |
| H_fragility | any pair of units with **reversed** faculty orderings (the MDE is built to produce exactly this if H_recipe holds) |
| H_similarity | binary membership beats graded similarity on held-out units |

**Arm 2 — the feature layer** (only after the SAE instrument passes its gates):

| id | hypothesis | killed by |
|---|---|---|
| **H_no-new-features** (install hop; the W4 verdict-level analogue) | emergent_frac above the seed-pair null band |
| **H_features-preserved-unread** (π0.5 mm stream: base features present, task-aligned reads intact) | feature-match to PG1 below the cross-seed identity floor |
| **H_features-erased** (π0 mm stream) | feature-match ≈ PG1-level (features present despite behavioral floor) |
| **H_instrument-VOID** (the honest branch) | the SAE passes cosine-ID + behavioral gates — else every feature cell is VOID and the row completes as VOID |

**Arm 3 — action + the film:**

| id | hypothesis | killed by |
|---|---|---|
| **H_control-installed** | savings(π0/π0.5 vs U3) CIs straddle 0 at both budgets |
| **H_generic-VLM** | U3 ≈ U4 (backbone identity irrelevant) or savings > 0 sig |
| **H_no-transfer** | any significant U1–U4 separation |
| **H_consume-to-install** (film: consumption co-times with control acquisition) | text/mm faculties collapse in the first checkpoint window while control is still at floor (consumption precedes install) — or faculties never collapse |
| **H_immediate-collapse** | faculty survival through early checkpoints with late decline |
| **H_recipe-causal** (U3c spares faculties U3 loses, at matched control competence) | U3c ≈ U3 on faculty survival (co-training does not cause sparing) — or U3c never reaches matched control (confound branch: report at matched-budget instead, disclosed) |

**Arm 4 — mechanism of π0.5's retention** (Tier-3, triggers already fired by LACUNA):

| id | hypothesis | killed by |
|---|---|---|
| **H_embed-carries-generation** (the co-trained embedding carries the *generation interface*; the capability itself is upstream) | killed if R5b **collapses under forced-choice** (predicted: R5b forced-choice ≈ R5 forced-choice despite the 7× generation gap — collapse means the embedding carries the capability, not just its readout) |
| **H_embed-sufficient** (the co-trained embedding is *sufficient* to unlock mm capability in π0) | killed if the π0.5-embed-into-π0 swap moves S by nothing beyond the paired-CI null (with the reverse swap required for any positive claim, per §6) |
| **H_interface-locus** (retention decided at projector/embedding) | depth-resolved patching localizes ΔS mid-stack instead |
| **H_midstack-locus** | patching localizes at the interface layers |
| **H_projector-inert** | projector swap (PG1↔π0.5) moves S beyond the paired-CI null |

### 1.4 No exclusions this time — the two former exclusions are funded

- **E1 (features row): FUNDED as Arm 2** — the instrument is built and gated; the row terminates as
  measured or VOID, never "blocked."
- **E2 (VLA-hop locus): TRIGGERED → Arm 4** — LACUNA gave π0.5 non-floor readouts with range.
- Structural impossibles remain (enumerated at freeze); they are terminal states, not gaps.

## 2. Estimands (five attributes + instrument, per arm)

### 2.1 Arm 1 — GRID (the uniform Tier-1 sweep + the law)

- **Population:** all 31 units × the full battery: mm {VQAv2 4,000 · TextVQA 2,000 · RefCOCO 1,975
  (the real testA count) · COCO 2,000} × {real, gray-128} × readout {generation, **forced-choice**}
  + text {MMLU-MCQ, MMLU-cloze, RFP-cloze, RFP-MCQ} + wikitext ppl; weight/geometry census per
  component (LM, vision tower, projector, embedding; expert where present). Discovery/confirmation
  by full-content-hash parity (LACUNA splitter, REUSED).
- **Contrast:** per (unit, faculty, readout): S = (score − FLOOR)/(CEILING − FLOOR), FLOOR =
  matched-random-ΔW, CEILING = PG1-in-shell; **forced-choice is the primary readout family**
  (real chance floor; the generation null band is zero-width — LACUNA attack #3), generation
  reported beside. The 24 FTs load natively (no re-shell); policies re-shell via `lacuna_shell`.
- **Variable (the law):** survival class per behavioral cell (LACUNA label rules v2: band-membership
  + retention-exclusion guard + `exceeds_ceiling` disclosure) regressed on frozen per-unit
  predictors {recipe-membership (binary, from the cite-verified recipe descriptor), ‖ΔW‖ (component
  LM, recomputed), task-similarity (frozen embedding of task descriptions, computed pre-measurement)}
  — **fit over the 26 hop-children only (§1.1 role partition); U3/U3c score the fitted law
  out-of-population via their sealed predictions.**
- **Intercurrent:** unit load failure → row VOID; RefCOCO item-count drift → manifest gate;
  overrun → the §12 degradation ladder (items floor 1,000/task), never unit-dropping.
- **Summary:** per-cell S + CI (paired item bootstrap); law-level: ΔLOO (leave-one-UNIT-out)
  predictive gain of each predictor over the others, bootstrap CI; BH within family A.
- **Instrument identity:** `lacuna_{core,shell}.py` + `lacuna_ladder/lacuna_mmcloze/lacuna_text`
  jobs (REUSED, forced-choice extended to all mm tasks — NEW thin extension); census via
  `lacuna_a2_bytes` generalized over the roster (NEW thin loop). Eager everywhere; ppl anchor gate
  on every load. **T6 re-estimated on forced-choice** (the graded install contrast; LACUNA attack
  #2). **Contamination bound:** one VQA-style benchmark whose public release date postdates the
  π0.5 checkpoint — selected and web-verified at freeze (none is named here from memory); reported
  as a bound on the π0.5 *level*, not a family test.

### 2.2 Arm 2 — FEATURES (instrument build + the feature layer)

- **Population:** residual streams at two sites (L9, L14 — SAV-B's site + one late) for four
  streams: `gemma-2b` text, PG1 text-shell (blank-image), PG1 mm (real images), π0.5 mm re-shell;
  π0 mm re-shell measured last (gibberish-adjacent — expected VOID-prone, gates decide).
- **Contrast:** feature-identity across hops: emergent_frac (features in child with no parent match
  above the **cross-seed identity floor** — two SAE seeds per stream define what "same feature"
  means); feature-survival frac (parent features present in child).
- **Variable/summary:** matched-cosine feature identity + behavioral patch effect per feature set;
  fractions with seed-pair bootstrap CIs.
- **Intercurrent:** training divergence → one retry at halved LR → VOID.
- **Instrument:** house BatchTopK featurizer (`grain_bsf.py`, m=1 ≡ house BatchTopK; **fixed
  b_dec** — REGRAIN: learned b_dec voids the cone), trained per stream × 2 seeds. **Validity gates
  (all pre-registered, all can fail):** dead-latent frac ≤ 0.5; cross-seed matched-cosine ≥ frozen
  floor (calibrated on the two seeds of the SAME stream — the identity ceiling); **behavioral
  gate** (FLENS lesson): patching the SAE reconstruction into the forward must preserve the
  unit's own battery score within a frozen tolerance on the *stream it was trained on* — gate on
  cosine/behavior, never variance-EV; no em-random-subspace null anywhere (REGRAIN); R² never used
  to rank featurizers. Gate failure → that stream's feature cells are VOID (terminal, honest).

### 2.3 Arm 3 — ACTION + FILM

- **Population re-scope (the LACUNA-recorded defect, decided here):** `HuggingFaceVLA/libero`
  carries no per-episode suite tag, so the frozen *training* population is the **combined LIBERO
  dataset**; the *evaluation* population is per-suite via the env (suite lives in the env, not the
  dataset) — primary eval LIBERO-Spatial 10 tasks × 5 episodes, secondary LIBERO-Object (external
  validity, exploratory). This is a re-scoped population relative to LACUNA §2.3, disclosed, frozen
  before any training step.
- **Units:** U1 π0 · U2 π0.5 · U3 PG1+fresh expert (banked) · U4 random-VLM+fresh expert (banked) ·
  **U3c = U3 + VL co-training** (interleave a VQA-style supervision stream at a frozen mixing ratio
  — the causal recipe intervention; loader NEW). 2 seeds each.
- **Contrast/variable:** (savings) pc_success at budgets {B\*/4, B\*} (B\* by the LACUNA frozen
  calibration procedure on U1, cap 16k); (film) the **full Tier-1 battery at every checkpoint** of
  U3, U3c, U1 — checkpoint grid: step 0 (the on-chain zero-shot point) then every B\*/8; (census)
  action-expert srank/‖W‖/coupling stats per checkpoint (no "before" exists — census, exploratory).
- **Summary:** savings vs U3 with tasks×episodes×seeds bootstrap; film: per-faculty **onset step**
  (first checkpoint whose S drops below half its step-0 value, and the control **acquisition step**
  (first pc_success ≥ 0.5·final) — the pre-registered order statistic is
  `onset(faculty) − acquisition(control)` per seed; recipe-causality: U3c − U3 faculty S at
  **matched control competence** (primary) and matched budget (fallback, disclosed).
- **Instrument:** `ctrliface_lerobot` + `lerobot-eval` + `lacuna_units/lacuna_a3_run` (REUSED);
  co-train loader NEW. EGL-before-CUDA; step-0 evals double as the on-chain zero-shot cells.

### 2.4 Arm 4 — MECHANISM (Tier-3)

- **Population:** π0.5 mm forward on the VQAv2+TextVQA forced-choice items (confirmation half);
  π0 for the swap arms.
- **Contrasts:** (locus) depth-resolved residual patching PG1↔π0.5 at every LM layer, last-token
  and image-token blocks separately; ΔS(layer) vs a same-depth-count patch null; (embedding-swap)
  π0.5's embedding+head into π0 (and reverse); (projector-swap) PG1↔π0.5. Monotone dose-response
  (1, 2, 4 contiguous layers) required for any locus claim (#7 causal bar).
- **Summary:** ΔS with paired-item CIs; locus label only if a contiguous window beats the null with
  dose-response; otherwise `distributed`.
- **Instrument:** `lacuna_shell` + a patching hook port of the LATLOC transplant pattern (NEW,
  logic dry-run-gated); all swaps are pure state-dict compositions (the LACUNA canonicalisation
  rule: drop path components equal to `model`, never the substring).

## 3. Design — MDE, structure, tiers

- **3.1 The program MDE (≈2 GPU-h, decides the law's shape):** the 2×2 cross-survival grid —
  {vqav2-FT, refcoco-seg-FT} × {VQAv2, RefCOCO} forced-choice. H_recipe predicts the
  anti-diagonal (each keeps its own, drops the other's); H_fragility predicts identical orderings;
  H_magnitude predicts uniformity within units. One morning, three hypotheses split.
- **3.2 Everything else in Arm 1 is the same instrument fanned out** — no new design freedom, which
  is the point: the grid's value is uniformity (the ablation property — any two rows differ only in
  the unit).
- **3.3 Arm order:** 0 (map substrate, CPU) → 1-MDE → 1 (full grid; predictions sealed first) →
  4 (cheap, uses Arm-1 rows) → 2 ∥ 3 (the two expensive arms, parallel queues).
- **3.4 Tier-2 frozen selection rule (dynamics beyond the film):** relearnability cells exist for
  the SAV-18; the rule adds none (the film supplies dynamics for U1/U3/U3c; further per-FT
  relearn sweeps are not funded — recorded as rule-selected-out, which is a terminal state, not
  pending). This is the one place PLENUM's "everything" is a frozen rule rather than a measurement:
  the map's dynamics layer is complete *per the rule*, and the rule is printed in MAP.md.

## 4. Data & units

Manifests content-hashed at freeze (`plenum_data_manifest.json`): the four mm task sets (LACUNA
manifests REUSED; RefCOCO 1,975), MMLU/RFP banks (REUSED), wikitext windows, LIBERO episode
manifest, the co-train VL stream (selected at freeze from already-manifested task data — no new
external dataset without a manifest + hash), the contamination benchmark (web-verified release
date + hash at freeze). Checkpoints: the 24-FT roster (invariant_core constant, key-count gate per
unit), policies + PG1 + gemma-2b (LACUNA bindings REUSED), U3/U4 from
`s3://…/weights/lacuna_units/` (sha-asserted in-run — `pg` ships only `infra/`, so repo artifacts
are read from S3 copies). Recipe descriptors: filled only from cite-verified sources (HF cards for
the 24 FTs — claim-level check each; π0/π0.5 recipes already verified in VLAT).

## 5. Controls (each with its FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 harness: PG1 battery reproduces the LACUNA banked read bit-level on shared items | Arm 1 | any drift → halt-fix pre-freeze |
| P2 ppl anchor digit-exact per load | every arm | drift → row VOID |
| P3 `pi05_libero_finetuned` eval non-floor (recompute) | Arm 3 harness | ≈ floor → harness VOID |
| P4 SAE positive control: the two same-stream seeds match each other above the cross-stream match | Arm 2 identity floor | seeds don't match themselves → instrument VOID |
| P5 patching positive control: PG1→PG1 self-patch moves nothing; full-depth PG1→π0.5 patch reproduces the endpoint gap | Arm 4 | either fails → arm VOID |
| N1 matched-random-ΔW floor bites on forced-choice (real chance ≠ 0) | Arm 1 labels | floor ≈ ceiling → power VOID |
| N2 base-matrix control on every spectral band | Arm 1/2 census | band that base matrices also fail → band withdrawn, census only |
| N3 same-depth-count patch null | Arm 4 locus | null ≈ signal → `distributed` |
| N4 U4 random-VLM floor | Arm 3 | U4 ≈ U3 → H_generic-VLM contrast dead, disclosed |
| S1/S2 label/caption shuffles → chance/collapse per scorer | Arm 1 | shuffle ≠ chance → scoring bug |
| SEEDS: 2 per SAE stream, 2 per FT run, stitch draws | 2/3 | sign flips → reported unstable, no verdict |

Every floor has a ceiling; every gate has a VOID branch; saturation guards inherited from LACUNA
G5 (scope caps pre-committed, including the π0-stream VOID language in Arm 2).

## 6. Frozen decision rules (mechanical; flags last)

- **Labels (Arm 1):** LACUNA v2 rules verbatim — band-membership on the point estimate +
  `upper95(S) < 0.5` retention-exclusion + CI test as the confirmatory statistic +
  `exceeds_ceiling` disclosure. Forced-choice primary; generation secondary.
- **The law (Arm 1):** H_recipe supported iff ΔLOO(membership | ‖ΔW‖, similarity) > 0 with
  bootstrap CI excluding 0 AND the MDE anti-diagonal holds; H_magnitude/H_fragility adjudicated by
  their §1.3 kill rows. All four can lose (the grid can come back unpredicted-by-everything — that
  verdict is reportable and terminal).
- **Features (Arm 2):** gates first (§2.2); emergent_frac verdict only against the cross-seed
  identity floor; every claim carries the site (L9/L14) — no pooling across sites without both
  agreeing in sign.
- **Film (Arm 3):** onset/acquisition order statistic per §2.3 with seed agreement required;
  recipe-causality primary at matched control competence, fallback matched-budget labeled.
- **Mechanism (Arm 4):** locus label needs contiguity + dose-response + null-beating; else
  `distributed`. Embedding sufficiency claimed only if the swap moves S beyond paired CI *and*
  the reverse swap moves it back (both directions).
- **No post-unblind rule swap anywhere**; wrong rules get both readings reported, labeled.

## 7. Statistical analysis plan

Bootstrap 95% CIs on every number. Four BH families (q=0.05 each, m disclosed in the result):
**A (law):** the three ΔLOO contrasts + the MDE anti-diagonal test + T6-forced-choice + R5b-vs-R5
(m=6). **B (features):** emergent_frac(install), survival(π0.5-mm), survival(π0-mm), gate-pass
meta-test (m=4). **C (action/film):** savings(π0), savings(π0.5), π0.5−π0, order-statistic sign,
U3c−U3 sparing, U3-vs-U4 sanity (m=6). **D (mechanism):** locus window, embed-swap forward,
embed-swap reverse, projector-swap, locus dose-response, image-token-vs-last-token split (m=6).
Census cells (weights/geometry per component, expert census, 2e-style profiles) are exploratory,
labeled, never in a family. Headlines: confirmation half (Arm 1/4), full frozen family (2/3).
Per-cell predictions (all four predictors) sealed in `plenum_predictions.json` before the first
grid job; the prediction-scoring table is itself a §11 deliverable.

## 8. Threats-to-validity budget

| threat | direction | bound |
|---|---|---|
| shell-OOD at policies (RFP limit) | over-reads consumption | Δ_perception per cell; G5-style caps; forced-choice primary |
| recipe descriptors wrong (HF cards err) | corrupts the law's predictor | claim-level cite-verify per card at freeze; a card that can't be verified → unit's law cells carry `recipe-unverified` and drop from the law fit (still measured) |
| π0.5 contamination | inflates levels | the post-checkpoint benchmark bound; ordering claims stay level-free |
| SAE OOD / dead instrument | fake feature verdicts | the three gates + P4; VOID is a terminal, reportable state |
| co-train mixing ratio choice (U3c) | recipe-causality confound | ratio frozen pre-training; matched-competence primary; both matchings reported |
| film checkpoint density too coarse for onset | order statistic undefined | onset defined on the frozen grid; if undefined → reported undefined (no interpolation) |
| U3 surgery / interface drift | corrupts all Arm-3 contrasts | banked units sha-asserted; F0 smoke re-run at restart; unit-diff key audit |
| generation readout near-binary | tautological contrasts | forced-choice primary everywhere; generation demoted to secondary |
| spectral bands unfailable | fake weight verdicts | N2 mandatory base-matrix control; bands failing it are census-only |
| quota/wall-clock (32 vCPU G) | starves Arms 2/3 | §12 degradation ladder (density before scope); g6e.2xlarge default, p5 H100 for FT |
| disk/log bloat | dead workers | stream datasets; poll `out/metrics.json` only; incremental save bound before loops |

## 9. Blind protocol + runbook (autonomous; strict order)

1. **Arm 0:** materialize `studies/lineage/MAP.md` (UNITS/PROBES/MAP, verdict+pointer cells, no
   numbers) + `plenum_map_render.py` + `map_impossible.json`. CPU only.
2. **Offline gate:** weight-free dry-runs of every NEW logic path (label rules replay the LACUNA
   known events incl. the S>ceiling case; splitter; surgery compositions; onset statistic on
   synthetic curves; SAE gate logic on toy dictionaries). `py_compile` all.
3. **Freeze:** ledger re-verified; manifests hashed; recipe descriptors cite-verified;
   contamination benchmark selected + verified; predictions sealed (`plenum_predictions.json`);
   tag.
4. **Preflights P1–P5** on discovery halves / smoke slices.
5. **Arm 1-MDE** (journal the prediction before unblinding the 2×2).
6. **Arm 1 full grid** discovery → seal → confirmation once. Journal predictions before every
   unblind (contemporaneous, per-arm).
7. **Arm 4** (rides Arm-1 rows).
8. **Arms 2 ∥ 3** (separate pg queues; film checkpoints battery-evaluated as they land).
9. **Aggregate + render:** `pending=0` or the run is not done; figures; result doc fills §11.
10. **Critic pass (different model) — mandatory**; fold or rebut in writing; regenerate every
    downstream artifact post-critic; then registries (RESEARCH_INDEX + README ledger + MAP) update.

**Pivots (pre-registered):** SAE gate fail → stream VOID (terminal). U3c loader infeasible →
recipe-causality UNTESTED, film proceeds (cell terminal as VOID-feasibility). Contamination
benchmark unavailable at freeze → π0.5 level reported UNBOUNDED (disclosed; ordering unaffected).
A policy stream gibberish (Arm 2) → gates VOID it. Pool dry → house instance fallback; never idle,
never wait. **Budget:** the degradation ladder arms the moment the running projection (spent +
committed estimates) **exceeds the 600 GPU-h cap** — with ~3% headroom the ladder is effectively
live from day one, so density is the standing free variable: checkpoint grid halves first (floor:
5 points — 0, B\*/4, B\*/2, 3B\*/4, B\*), then item counts (floor: 1,000/task); **units and arms are
never cut** (this program's contract is the full map).

## 10. Artifacts + figures

`results/plenum_*/out/{metrics,controls}.json` + per-cell parquet; `plenum_predictions.json`
(sealed) + `plenum_prediction_score.json` (rendered at closeout); the MAP renderer output committed
as `studies/lineage/MAP.md` (cells = verdict + scope + pointer, **never numbers** — the
no-snapshot rule); artifact registry per figure/number with DISCOVERY/CONFIRMATORY tags. Figures
(each backed by number+CI+null; regenerated post-critic): **F1 the completed map** (units × probes,
terminal-state coloring — the program's deliverable rendered); **F2 the law** (survival grid
units × faculties with per-cell predictions overlaid — hit/miss marks); F3 features (identity/
emergent fractions vs floors, per site); **F4 the film** (per-faculty S + control pc_success vs
step, all seeds, onset/acquisition marks — the complete-sweep rule: every checkpoint × every
faculty plotted); F5 mechanism (ΔS by depth + swap bars vs nulls); F6 savings (all units × budgets
× seeds, U4 floor shaded).

## 11. Pre-registered prediction grid (filled at unblind, whatever lands)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | MDE 2×2 cross-survival pattern | anti-diagonal / uniform / same-order | | |
| 2 | law ΔLOO(membership \| ‖ΔW‖, similarity) | >0 (H_recipe) / ≤0 | | |
| 3 | per-cell prediction score (sealed registry vs measured) | reported whole-grid | | |
| 4 | T6 on forced-choice | >0 graded / collapses | | |
| 5 | R5b vs R5 forced-choice | ≈ (H_embed-carries-generation) / R5b collapses | | |
| 6 | emergent_frac(install) vs seed floor | ≈0 (no-new) / >0 / VOID | | |
| 7 | feature survival π0 vs π0.5 mm streams | present-unread / erased / VOID | | |
| 8 | savings(π0), savings(π0.5) | installed / generic-VLM / no-transfer | | |
| 9 | film order statistic onset−acquisition | consume-first / co-timed / install-first / undefined | | |
| 10 | U3c − U3 faculty sparing at matched competence | >0 (recipe-causal) / ≈0 | | |
| 11 | π0.5 retention locus | interface / mid-stack / distributed | | |
| 12 | embed-swap both directions (H_embed-sufficient) | sufficient / partial / inert | | |
| 13 | gates + VOIDs fired | enumerated | | |
| 14 | `pending` count at closeout | **must be 0** | | |

## 12. Compute budget + references

- **GPU-h + run counts only.** Arm 1 ≈ 120 GPU-h (≤ 40 forward-eval runs, L40S default; the MDE ≈ 2).
  Arm 2 ≈ 160 GPU-h (8 SAE trainings + gate/patch evals; H100 for training). Arm 3 ≈ 260 GPU-h
  (10 FT runs incl. U3c ×2 seeds + ~24 checkpoint-battery evals + savings evals; p5 H100 preferred).
  Arm 4 ≈ 40 GPU-h (patching + swap forwards). **Program cap 600 GPU-h against a 580 GPU-h arm sum
  (~3% headroom)** — so the §9 ladder is effectively live from day one and **density (checkpoint
  grid, item counts) is the real free variable, tracked against projection at every stage
  boundary**; scope is contractual, density is not. Curiosity reserve: the MDE and the step-0
  zero-shot evals are the free-shot class and run early regardless.
- **References:** house parents (§0, read directly); external claims — π0/π0.5 recipes (already
  claim-verified in VLAT), the 24 FT task cards (verify each at freeze), the contamination
  benchmark (selected + verified at freeze), CIDEr/ANLS/VQA conventions (vendored, cited in
  `battery_tasks.py`). No citation enters the result doc without a claim-level check;
  consistent-with is never inflated to predicted-by.

## 13. Reuse ledger (verified against `science/lacuna` @ `6b298eb` on 2026-07-28; re-verify at freeze)

| surface | status | evidence |
|---|---|---|
| `infra/pg/lacuna_{core,shell,units}.py` | REUSED | present (ls verified) |
| `infra/aws_pg/jobs/lacuna_{offline,preflight,ladder,text,mmcloze,a2_bytes,a2_geom,a3_f0,a3_run,aggregate,figures}.py` | REUSED | present (ls verified) |
| forced-choice mm readout | REUSED (extend to all mm tasks) | `lacuna_mmcloze.py` (grep verified) |
| `battery_tasks.py` scorers + `bootstrap_S_ci` | REUSED | verified 2026-07-27 (`:61,150,209–349`) |
| `inherit_pg1.eval_pg1` | REUSED | `infra/pg/inherit_pg1.py:177` |
| `grain_bsf.py` BatchTopK featurizer | REUSED (fixed b_dec config) | present (ls verified) |
| `ctrliface_lerobot.*` + `lerobot-eval` | REUSED | verified 2026-07-27 (`:21–156`) |
| 24-FT roster constant | REUSED | `invariant_core_{triv,func}.py`, `comwrite_gate0.py` (grep) — bind exact symbol at freeze |
| banked 24 ΔW (CARRY) + U3/U4 units | REUSED | S3 per CARRY/LACUNA result docs — sha-assert in-run |
| `scripts/compute_baselines.py` | REUSED | repo root |
| map renderer + `MAP.md` seeder | **NEW** | verified absent |
| forced-choice extension for {VQAv2, COCO, RefCOCO} | **NEW** (thin, pattern exists) | `lacuna_mmcloze.py` covers a subset today |
| roster-loop census job (vision/projector/embed per FT) | **NEW** (thin loop over `lacuna_a2_bytes`) | verified absent |
| SAE training job + 3 gates | **NEW** (wraps `grain_bsf`) | verified absent |
| U3c co-train loader | **NEW** | verified absent |
| depth-patching hook (LATLOC pattern, PG1 shell) | **NEW** | verified absent in `infra/pg/lacuna_*` |
| swap compositions (embed/projector) | **NEW** (state-dict ops per LACUNA canonicalisation rule) | verified absent |

## 14. Self-audit vs the 13 principles

1 strong inference — four falsification tables; the MDE splits three hypotheses in one morning ·
2 blind analysis — sealed per-cell predictions before measurement; frozen labels; no rule swap ·
3 controls beat the null — real-chance forced-choice floors; base-matrix control mandatory on
bands; identity floors for SAEs · 4 estimand — five attributes + instrument per arm; readout an
explicit attribute · 5 discovery/confirmation — hash-parity halves; headlines from confirmation ·
6 provenance — MAP cells are pointers, never numbers; registry per figure · 7 causal vs
descriptive — censuses labeled; locus needs dose-response; recipe-causality is an intervention
(U3c) · 8 threats — §8 with per-row bounds · 9 critic-before-belief — **mandatory runbook step
10, different model, before DONE** · 10 honest scope — VOID/impossible are terminal reportable
states; "unpredicted-by-everything" is a legal law verdict · 11 simplicity — one battery fanned
out; no new design freedom inside Arm 1 · 12 preflight — P1–P5 reproduce known numbers/behaviors
first · 13 code provenance — §13 ledger line-verified; weight-free dry-runs incl. replayed known
events (the S>ceiling case) before freeze.
