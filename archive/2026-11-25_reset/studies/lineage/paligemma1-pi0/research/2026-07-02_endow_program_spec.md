# ENDOW — the pretrained endowment: origin · potential · form · plurality (program pre-registration)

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

**Status:** PRE-FREEZE program pre-registration. ENDOW is one program with four workstreams —
**ENDOW-O** (origin), **ENDOW-R** (reachability), **ENDOW-F** (form), **ENDOW-J** (joints). Each
workstream freezes **separately**: the executor completes Phase 2 for that workstream (reuse-ledger
re-grep, weight-free dry-run, offline gate, Gate-0) and tags `endow-<ws>-freeze-<date>` + SHA + UTC
**before** that workstream's decisive contrast is computed. Authoring is this document; execution is
fully autonomous downstream (no human in the loop; every fork the run can hit is pre-resolved in §9).

**Lineage + firewall.** Every NEW number in this program is **Gemma-1** (`gemma-2b`, 18L, d=2048 →
`paligemma-3b-pt-224` (PG1) → `pi0_base` / `pi05_base`). The Gemma-1/Gemma-2 generation firewall
applies: no number, axis, threshold, or chart is shared with the PaliGemma-2 study; Gemma-2 results
enter only as **verdict-level labels** in ENDOW-J, marked *by-analogy*.

**Retirement compliance.** Per the 2026-07-01 direction ruling, the Gemma-2 MMLU-deletion object
(LATLOC/LATABLATE/FLENS/RMASK) is retired. **No ENDOW arm runs a new contrast on that object.** Its
banked verdicts appear only as by-analogy rows in the ENDOW-J ledger.

**Parents (each verified at its tag at freeze, never quoted from prose):**
- **CTRLIFACE** `2026-07-01_control_interface_{spec,journal,result}.md`, tag
  `ctrliface-freeze-2026-07-01` — the `S_action` instrument, banked V-banks, rollout harness, frozen
  k-grid, depth profile, no-bite layers.
- **INHERIT** `2026-07-02_inherit_{spec,journal,result}.md` (branch `science/inherit`) — the
  exploratory origin read, the **preserved sealed VQA half** (the seal ENDOW-O spends), the PG1
  ablation adapter, `S_vl` bank, the dead-model-floor correction, the CKA-gate failure.
- **invariant_core (+TRIV/FUNC)** `2026-06-13/18_*` — `U_unt` (q/k), the consensus recipe, the
  blank-image wikitext ppl instrument + eager gate; **conserved-core** `2026-06-19_*` — the
  position/addressing label.
- **SAV-A/B/C** `2026-06-12/24_*` — the Gemma-1 relearn instrument (`savb_unit`, `sav_controls`,
  recipe-search protocol) and the 18-unit fine-tune family; **SHARP** `2026-06-13_sharpen_result.md`
  — the π0 *slower-not-terminal* verdict and its separation budget.
- **FAIRSCRATCH** `2026-06-23_fair_scratch_access_result.md` — the fair-recipe **protocol rule**
  (Gemma-2; verdict-level only).
- **TRAINSCAFFOLD** `2026-06-28_*` — the identification lesson (verdict-level, cross-firewall):
  "can-it-learn" probes are confounded by the learner's own capacity; held-out generalization and
  eval-only collaterals are the clean readouts.
- **PCR / RFP** `2026-06-19/20_*` — the deployed-policy text-death verdicts (π0 reader-dead; scope:
  text-shell).
- **N5a** `2026-06-18_n5a_libero_aws_probe.md` — the lerobot rollout harness.
- **Ablation-site memo** `memory/reference_ablation_site_confound.md` — stream-site vs read-path
  (Site-R), folded in as ENDOW-O Arm O-C.

**Provenance rule (#6).** This document contains **no baseline numbers**. Every quantity it depends
on (CTRLIFACE's bite/no-bite layers and k-grid, INHERIT's promoted cells and floors, invcore's ppl
gate value, SHARP-2's separation budget, SAV's probe config) is **recomputed from its artifact at
freeze**; the *selection rules* are frozen here, the values are read from the artifacts, never from
prose. Where a behavioral comparison needs a baseline, the executor recomputes best-checkpoint values
from the banked `metrics.json` at the parent's tag and cites file + SHA.

**Branch base.** The executor branches its own worktree from the `science/inherit` tip (instrument
code, V-banks pointers, and the updated index live there). Never work on the shared main worktree.

---

## §1 The program — one object of study, four questions

**Definition (the endowment).** For a pretrained backbone B inside a fine-tuned system Y, the
*endowment* is the set of structures B contributes that an untrained network of the same architecture
— and, stronger, of the same per-matrix weight statistics — does not. The program's prior work
established that the endowment is not "the weights as a reusable module" (cheap weight-space reuse is
dead five ways) and not "retained task content" (deployed policies are text-dead yet re-learnable).
What it *is* remains unnamed. ENDOW names it along four axes:

| ws | question | decision it informs |
|---|---|---|
| **ENDOW-O** (origin) | Did pretraining build the directions the deployed controller depends on — **confirmatory**, and stratified by depth? | Protect pretrained carriers vs treat the backbone as initialization; *where* (by depth) each recipe applies. |
| **ENDOW-R** (potential) | What property of the pretrained init makes a lost capability re-learnable: holistic configuration, a component family, or mere weight statistics? | What must be preserved/transplanted to keep re-learnability; whether "backbone value" is one thing or decomposable. |
| **ENDOW-F** (form) | Is function stored in **two kinds** — compact/canonical primitives vs distributed/family capability-reads? | Which intervention classes can work at all: replacement/patching vs projection/subtraction vs protection. |
| **ENDOW-J** (plurality) | Is the endowment one structure or several — do the named properties cross-predict? | Whether one reuse recipe can address "the" endowment, or recipes must be per-structure. |

**Shared objects (defined once, used everywhere).**
- `S_action(k, L)` — the rank-k action-sensitivity subspace of the π0.5 backbone residual entering
  layer L (top-k eigendirections of the action flow-matching loss gradient Gram). Banked by
  CTRLIFACE; **loaded, never re-estimated** (B1 discipline).
- `S_vl(k, L)` — the same construction with PG1's vision-language next-token loss, estimated natively
  on PG1. Banked by INHERIT (`inherit_svl`).
- `S_lm(k, L)` — NEW: the same construction with the blank-image text next-token loss on PG1 (the
  text faculty's read).
- `U_unt(L)` — the rank-k universally-untouched q/k **input** subspace (bottom-k of the consensus
  Gram over the 24-FT PG1 family). Banked by invariant_core. `U_unt-vo`, `U_unt-mlp` — NEW candidate
  analogues on the v/o and MLP input Grams.
- `top-σ(L)` — the top activation-covariance subspace (generic-criticality control object).

**Why one program.** The four questions are four properties of this one zoo. Running them under one
pre-registration lets each workstream's cells double as another's controls (O's origin cells and F's
axes fill J's ledger; R's UNT cell tests F's primitive in the reachability currency), and forces one
firewall, one provenance rule, one journal discipline across all of it.

**Program decision tree (every leaf is a lesson — no dead branch).**

```
ENDOW-O sealed origin @ L0
├─ H_inherited confirmed → the deployed controller runs pretraining-made structure (confirmatory).
│    └─ genesis-by-depth (L14): aligned / rotated / constructed → the first depth-stratified
│       borrow-vs-build map; each label prescribes a different mid-stack reuse posture.
└─ H_inherited fails on the seal → the exploratory read was a discovery-half artifact; origin
     reverts to open; J2 fails; the transport instrument itself becomes the named finding.

ENDOW-R R0 (π0 vs fair-scratch, in-lineage)
├─ G(π0) ≫ 0 → reachability-without-content EXISTS in one lineage (the elimination completes
│    cleanly) → the ladder names the carrier:
│    ├─ some component cell clears → H_component (the carrier has a name; dose leg follows)
│    ├─ only statistics clear → H_statistical (deflationary: the endowment is weight statistics —
│    │    a major simplification, immediately testable further)
│    └─ nothing below full copy clears → H_holistic (the endowment is configuration-level; basin
│         language earns its place; protection recipes are the wrong shape)
└─ G(π0) ≈ 0 → H_no-endowment: Gemma-1 re-learnability is generic trainability; SHARP-2 gets
     re-scoped; the reachability question moves to where the effect lives (Gemma-2, banked).

ENDOW-F atlas (6 objects × 3 axes)
├─ strict two-group separation → the two-kinds law stands on a battery it could have failed;
│    intervention-class predictions become pre-registrable on the next object.
└─ any violating pair → a named counterexample: a compact capability handle (practical lever,
     successor flagged) or a family-primitive (the law dies; the atlas remains the deliverable).

ENDOW-J ledger (5 cross-predictions)
├─ ≥4 hold → the taxonomy has joints; the endowment is structured, not a zoo.
├─ ≥2 fail → H_plural: the endowment is several weakly-coupled structures (INHERIT's direction),
│    and per-structure recipes are the right shape.
└─ J3 boring-branch (low-write is generic) → invariant-core conservation is re-read program-wide —
     a correction win in the LATMECH/TRAINSCAFFOLD register.
```

**Ordering.** ENDOW-O first (it spends an existing seal; eval-only; cheapest). ENDOW-F in parallel
(eval-only + CPU). ENDOW-J after O and F (it consumes their cells) plus its own cheap cells. ENDOW-R
throughout (training-heavy, independent of the others; its instrument gate can run day one).

**MDEs (one per workstream; everything else is corroboration).**
- **O-MDE:** the sealed L0 origin contrast under the direct forward-effect gate. One GPU, eval-only.
- **R-MDE:** R0 — π0 backbone vs fairly-trained scratch under the frozen relearn probe. Decisive both
  ways.
- **F-MDE:** `S_vl` RF(k) in its home model + one new consensus core — the two cells that can break
  the two-kinds law fastest.
- **J-MDE:** the J3 write-fraction battery — one CPU/GPU job over cached ΔW.

---

## §2 Shared discipline (binds every workstream)

- **RF convention.** RF = (score_ablate − floor)/(score_intact − floor). Floors are **measured, never
  assumed**. For PG1 VQA the floor is the **dead-model floor** (full-read mean-replace at all layers,
  PG1-native) — the INHERIT R10b correction, frozen here program-wide; the scrambled-image score is
  reported as a second reference point, not used as the RF denominator.
- **Null discipline.** The decisive null everywhere is the **equal-k energy-matched random** subspace;
  equal-k random is the artifact gate; shuffle (basis rolled across layers) tests structure; identity
  (k=0) tests harness inertness; ≥3 null draws (report the band, never the best draw).
- **ppl instrument.** Any perplexity number on the PaliGemma family runs **eager attention** (the sdpa
  prefix-LM trap) and first reproduces the invariant_core-FUNC base-ppl gate value (recomputed from
  its artifact). Text-token location by exact token-block match (trailing-newline trap).
- **Model pins.** PG1 at the invariant_core-FUNC revision (read from its artifact); π0.5 via the
  N5a/CTRLIFACE port under the compartment gate (`pi0_port.py::remap_backbone_lm` + `assert_18x7`
  — no action-expert key ever enters a backbone tensor set).
- **Adapters.** Any adapter config states `--alpha` explicitly (the α/r scale convention); rank/α/lr/
  steps for relearn probes are bound at freeze from the SAV-C artifacts, identical across every init.
- **Splits + seals.** Item-level sha1-bucketed discovery/confirmation halves; the sealed half is
  touched **once**, by the promoted set only, under BH-FDR within that workstream's promoted family.
  No pooling of FDR across workstreams (different estimands). The analyst-executor never computes a
  decisive contrast on a sealed half before the freeze-ordered unblind step.
- **Robust-adverb rule.** The word "robust" appears only where two readouts (or two suites) agree in
  sign.
- **Journals.** Each workstream keeps a live journal from day one, appended at every milestone, never
  backfilled; author predictions (§11) are re-affirmed or amended by the executor, timestamped,
  **before** each unblind.
- **Critic-before-belief.** Each workstream's result is adversarially audited before it is believed;
  if a verdict moves, every downstream figure/table is regenerated (post-critic desync rule). No
  post-unblind rule swap: a wrong rule is reported alongside both readings, never silently re-derived.
- **Figures.** Full-sweep discipline: every swept point and **all** component curves (raw + difference
  + floor + intact + CI bands + null bands) on one axis; each figure backs a number + CI + null and
  carries a provenance footer (run id · SHA · input hash · DISCOVERY/CONFIRMATORY tag).
- **Compute.** All jobs via the `pg` launcher: ephemeral, self-terminating, zero-idle; H100
  (p5.4xlarge) first, L40S (g6e) fallback; CPU jobs on r7i (Standard quota). Offline gate (full
  pipeline minus model forward, real data + tokenizers + banks) before any GPU spend. Nothing runs
  locally.

---

## §3 ENDOW-O — origin: the confirmatory genesis claim + the depth-genesis map

### §3.1 Question, hypotheses, falsification

**Question.** INHERIT's origin read — transported `S_action` is load-bearing in PG1 at L0 — is
exploratory-strong but unconfirmed (its CKA transport gate failed as an instrument while its positive
leg passed, so the sealed half was correctly skipped and preserved). ENDOW-O (a) replaces the broken
gate with a **direct forward-effect gate**, (b) spends the preserved seal **once** for a confirmatory
origin verdict at L0, and (c) upgrades the flat-at-L14 observation into a three-way **genesis-by-depth**
verdict using a rotation-aware transport.

**Hypotheses, per tested layer L (mutually exclusive at each L):**
- **H_inherited-aligned(L)** — the identity-transported `S_action` span is load-bearing in PG1 at L
  beyond the energy-matched null: the directions pre-existed, in the same coordinates.
- **H_inherited-rotated(L)** — identity transport is flat, but the **Procrustes-aligned** transport
  (orthogonal map fitted on paired PG1/π0.5 activations, discovery data only) is load-bearing:
  the structure pre-existed; fine-tuning rotated its coordinates.
- **H_constructed(L)** — both transports flat while the validity gates are green: robot training
  built the read at this depth.
- **H_stale-instrument(L)** (the boring one) — the transported positive control fails at L: the cell
  is unanswerable by this instrument; reported as such, no origin claim at L.

**Falsification table (with the lesson each branch teaches):**

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_inherited-aligned(L0) | sealed gap(em-random − S_action) CI-lo ≤ δ_O at every promoted (readout, k) under BH | the exploratory origin read was a discovery artifact; origin reverts to open; the transport instrument becomes the finding |
| H_inherited-rotated(L14) | Procrustes cell flat (gap CI brackets 0) given green gates | mid-stack read has no pre-existing carrier even up to rotation |
| H_constructed(L14) | either transport clears its rule | the mid-stack read pre-existed (aligned or rotated) |
| H_stale-instrument(L) | transported top-σ craters PG1 at L | the instrument reaches this depth; origin cells are interpretable |

**Decision informed.** Inherited-at-L0 (confirmed) + constructed-or-rotated-at-mid is the program's
first depth-stratified borrow-vs-build map: protection recipes aim at early inherited carriers;
mid-stack is where fine-tuning does its own construction (or its own re-coordinatization — different
recipes again).

### §3.2 Estimand (ICH E9) + instrument

- **Population.** Held-out PG1 VQAv2 items — **INHERIT's preserved sealed confirmation half**,
  untouched by any S_action-in-PG1 contrast (verified at Gate-0 from the INHERIT journal +
  `events.jsonl`). Unit = item; alignment key = content hash. Collateral population: the
  invariant_core-FUNC blank-image wikitext stream (corroborative, not confirmatory).
- **Contrast.** PG1 forward with span(V) mean-ablated at the residual entering layer L, where V is
  (a) the frozen π0.5 `S_action` bank (identity transport) or (b) R·V with R the frozen Procrustes
  map — versus equal-k energy-matched random span, equal-k random, and identity. h̄ is PG1-native
  (discovery-harvested). The bank is **loaded**; nothing is re-estimated on PG1 data.
- **Variable.** Per-item VQAv2 soft-accuracy (confirmatory); blank-image wikitext ppl (corroborative).
- **Intercurrent events.** Generation failure on any item → fail-loud, abort the stage (no silent
  skips); re-run once from checkpoint; second failure → halt-and-document.
- **Summary measure.** Sealed-half **gap = RF(em-random) − RF(S_action-transport)** per promoted
  (readout, k) cell, per-item bootstrap 95% CI, BH-FDR over the promoted set. RF uses the dead-model
  floor (§2).

**Instrument identity (verify each line against the tree at freeze):**
- Projector/energy/overlap math: `infra/pg/ctrliface_core.py` + `infra/pg/inherit_core.py` (REUSED;
  weight-free suites `infra/pg/tests/test_ctrliface_core.py`, `test_inherit_core.py`).
- PG1-side ablation: `infra/pg/inherit_pg1.py` pre-hook adapter (REUSED).
- Eval loaders/split/bootstraps: `infra/pg/projector_ablation.py` patterns via the INHERIT jobs
  (`infra/aws_pg/jobs/inherit_{controls,disc,confirm}.py`, REUSED).
- Procrustes transport: **NEW** — orthogonal Procrustes R(L) fitted on paired, mean-centered
  PG1/π0.5 residuals over identical discovery inputs (capture surface: the INHERIT alignment-check
  machinery in `inherit_controls.py`, REUSED); pure math added to `inherit_core.py` with tiny-tensor
  dry-run tests (R orthogonal; recovers a planted rotation; identity when streams match).
- Site-R rollout hook (Arm O-C): **NEW** — a KV-branch variant of the `compute_layer_complete`
  monkeypatch (`infra/pg/ctrliface_pi05_hook.py`, REUSED surface) that ablates span(V) **only in the
  k/v states the action expert attends to**, leaving the backbone's own residual stream intact.
  Feasibility asserted at Gate-0 (the monkeypatch must expose the shared-KV branch); if not exposable
  → SKIP + disclose (frozen skip rule).

### §3.3 Design — arms

- **Arm O-A (the MDE — sealed origin at L0).** Promoted set = the (readout, k) cells that cleared the
  em-null on the **INHERIT discovery artifact** (`results/inherit_disc`), re-derived mechanically at
  freeze (rule, not values), plus the same cells for the em/random/identity controls. One sealed
  pass. Verdict per §3.5.
- **Arm O-B (genesis-by-depth at L14).** At the strongest mid-stack π0.5-bite layer from CTRLIFACE's
  confirmed depth profile (read at freeze; L14 by that profile's construction): identity-transport
  cells (from INHERIT discovery, expected flat) + **Procrustes-transport cells** at the same k-grid.
  Procrustes cells run discovery-first; promoted Procrustes cells join the single sealed pass.
  Exploratory twin at one additional mid layer (the second-strongest bite layer) if budget remains.
- **Arm O-C (Site-R — what "read" means).** π0.5 rollouts with `S_action` ablated (i) at the stream
  site (banked CTRLIFACE cells, recomputed) vs (ii) only at the reader-visible KV branch. Same
  suites, seeds, and RF convention as CTRLIFACE-confirm. Distinguishes "the controller reads these
  directions" from "the backbone forward needs them" — the ablation-site memo folded in. This arm
  qualifies the *word* "read" in every ENDOW-O claim; the origin verdict does not hang on it.
- **Arm O-D (validity + anchors).** Transported top-σ positive (must crater PG1 at each tested L);
  native top-σ positive (harness teeth without transport); em-random / random / shuffle / identity
  nulls; **negative anchors** = CTRLIFACE no-bite layers transported into PG1 (must stay ≈ 1; any
  crater trips halt-and-document); dead-model floor; ppl wiring gate; **Procrustes guard** —
  Procrustes-transported em-random must remain null (if R manufactures bite on a random span, the
  rotated transport is an artifact and O-B's rotated branch is voided; frozen rule).
- **π0-base replication:** named successor, **not run** (zero-shot LIBERO headroom unproven; frozen
  out of budget).

### §3.4 Controls (each gates a specific claim)

| control | construction | gates |
|---|---|---|
| transported top-σ | π0.5 activation-covariance top subspace → PG1 | the direct forward-effect transport gate (replaces CKA) |
| native top-σ | PG1's own top subspace | harness teeth independent of transport |
| em-random (decisive) | random span scaled to equal removed residual energy | direction-specificity of every crater |
| equal-k random | QR of seeded Gaussian | any-rank-k-removal artifact |
| shuffle | S_action basis rolled across layers | structure vs generic removal |
| identity k=0 | — | harness inert |
| negative anchors | no-bite layers transported | artifact tripwire |
| Procrustes guard | R·(em-random span) | the rotation map itself does not manufacture bite |
| dead-model floor | full-read mean-replace, all layers | RF denominator (R10b fix) |
| seed | ≥3 null draws; ≥3 rollout seeds (O-C) | effect exceeds draw/rollout noise |
| ppl wiring | reproduce invcore base-ppl, eager | collateral instrument wired |

### §3.5 Frozen decision rules (recipes now, values from control data at freeze)

- **Transport gate at L (green iff):** transported top-σ RF ≤ τ_pos(L), where τ_pos is calibrated
  from the native-positive crater on discovery (CTRLIFACE convention: τ_pos = pos_RF + (null_RF −
  pos_RF)/3). A **positive transported S_action effect is additionally self-certifying** (a causal
  effect through identity coordinates is itself evidence the coordinates carry over); the gate is
  load-bearing only for **negative** (constructed) readings.
- **δ_O** = (RF_null − RF_pos)/3 from ENDOW-O's own discovery-half control run.
- **H_inherited-aligned(L0)** iff, on the sealed half, gap CI-lo > δ_O at ≥1 promoted (VQA, k) cell
  under BH, with sealed RF non-increasing across the promoted k's. ppl cells corroborate (sign
  agreement → "robust").
- **H_inherited-rotated(L14)** iff aligned cells fail their rule AND ≥1 promoted Procrustes (VQA, k)
  cell clears the same rule AND the Procrustes guard is null.
- **H_constructed(L14)** iff both transports fail AND the transport gate at L14 is green.
- **H_stale-instrument(L)** iff the transported top-σ fails at L — that cell reports "unanswerable",
  never a genesis label.
- Report the full RF(k) curves for every arm regardless (full-sweep figure discipline).

### §3.6 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| seal already burnt | confirmatory claim void | Gate-0 audits INHERIT journal + events.jsonl that no S_action-in-PG1 contrast touched the confirmation half; else ABORT to exploratory-only |
| Procrustes overfit | fake "rotated" verdict | fit on discovery only; em-random guard; report ‖R−I‖_F (itself a descriptive datum: how much FT rotated the geometry) |
| VQA thin dynamic range at small k | false flat | promoted cells come from the discovery-cleared set; ppl corroborates; the k-grid includes the high-k cells where discovery saw range |
| generic criticality (S_action ≈ top-σ) | inflated "inherited" | em-random decisive null + report overlap(S_action, top-σ) + ppl collateral separates VL-specific from generic |
| Site-R hook infeasible | O-C skipped | frozen skip rule + disclosure; origin verdict independent of O-C |
| single-layer genesis claims | over-generalization | claims are per-layer labels on the tested grid only; the map is the deliverable, not a universal law |

---

## §4 ENDOW-R — potential: what property of the init carries re-learnability

### §4.1 Question, hypotheses, falsification

**Question.** The program has eliminated retained-content (LATMECH de-confound; deployed policies
text-dead yet re-learnable) and protectable-localized-substrate (RELAW insulation-null; TRAINSCAFFOLD
general-criticality) as the mechanism of re-learnability. What remains unnamed is the **reachability
endowment**: the property of a pretrained init that makes a lost capability cheaply re-learnable when
a fairly-trained from-scratch network of the same architecture is not. ENDOW-R (a) completes the
elimination **within one lineage** (the current discriminating pair spans the firewall), then (b)
names the carrier by **gain-of-function transplantation** into scratch.

**Definitions.** *Relearn probe* = the frozen SAV relearn unit (`savb_unit` config — task, rank, α,
lr, steps — bound at freeze from the SAV-C artifacts; identical for every init; `--alpha` explicit).
*Savings* G(I) = held-out best-checkpoint score of init I under the probe, minus the same for the
reference init named per contrast. *Raw-random* = seeded random init of the `gemma-2b` architecture.
*Scratch-fair* = raw-random after the fair-training protocol (§4.3).

**Hypotheses (adjudicated by the frozen outcome-pattern over R0 + the ladder):**
- **H_no-endowment** (the boring one) — G(π0 vs scratch-fair) ≈ 0: Gemma-1 re-learnability is generic
  trainability. Kills the in-lineage elimination; SHARP-2's *slower-not-terminal* gets re-scoped;
  the ladder is moot (frozen pivot: report + stop R after R0).
- **H_statistical** (deflationary) — the SPEC cell (weight statistics only) clears at the frozen
  fraction of the full-copy ceiling: the endowment is per-matrix spectra, not learned structure.
- **H_component** — ≥1 proper-subset structural cell clears while SPEC does not reach the same band:
  the carrier has a component name (embeddings / attention / MLP / a depth band / the conserved
  primitive).
- **H_holistic** — R0 positive but **no** proper-subset cell clears (including SPEC): reachability is
  a configuration-level (basin) property; component transplants cannot carry it.

**Falsification + lessons:**

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_no-endowment | G(π0) CI-lo > δ_R | (its death is the expected branch) — reachability-without-content exists in-lineage |
| H_statistical | SPEC cell fails its clears-rule | statistics don't suffice → the endowment is learned structure |
| H_component | no structural cell clears | no component carries it alone |
| H_holistic | any proper-subset cell clears | the endowment decomposes |
| (instrument) | base-ceiling cell fails to beat raw-random on discovery | INSTRUMENT-NULL: the probe cannot see reachability at this budget → abort R, report (no verdicts) |

### §4.2 Estimand + instrument

- **Population.** The frozen relearn eval item set (bound at freeze from the SAV artifacts),
  sha1-bucketed: discovery half (single-seed ladder sweep, threshold calibration) / sealed
  confirmation half (promoted cells, +2 seeds, one pass). Unit = item; key = item content hash.
- **Contrast.** Init condition I ∈ {π0-backbone, scratch-fair, base-`gemma-2b` (ceiling), raw-random
  (zero anchor), 8 transplant cells} → identical frozen relearn probe → held-out score.
- **Variable.** Held-out **best-checkpoint** task score (never final-step; recompute from
  `metrics.json`). Covariates reported per init at t=0, eval-only: blank-image text ppl + a fixed
  recognition set (forward-health), and train-fit CE at probe end (the fit-vs-generalize
  dissociation).
- **Intercurrent events.** Loss NaN/divergence → fail-loud, one retry at the next seed; second
  failure → cell reported FAILED (never imputed).
- **Summary.** G(cell) = score(cell) − score(reference) with item-bootstrap 95% CI and the seed band
  (3 seeds on promoted cells); BH over the promoted family. R0's reference = scratch-fair; ladder
  reference = raw-random.

**Instrument identity:** `infra/aws_pg/jobs/savb_unit.py` + `sav_controls.py` + `sav_preflight.py`
(REUSED; `test_sav_verdict.py`, `test_relearn.py` weight-free suites); fair-recipe search =
`sav_recipe_search.py` protocol (REUSED) applied to the scratch init; transplant builder = **NEW**
pure function (weight-surgery on state-dicts; dry-run tests below); probe-budget rule reads the
SHARP-2 separation budget from the sharpen artifacts (fallback: the largest banked SAV probe budget).

### §4.3 Design — arms

- **Arm R0 (the MDE).** {π0-backbone, scratch-fair, base-`gemma-2b`} under the frozen probe at
  budget n\* (the SHARP-2 rule — the probe must sit beyond π0's banked consumed-radius so π0 has
  measurable savings room; recompute, don't transcribe). *Scratch-fair, two treatments:* primary =
  the identical frozen probe (perfectly matched — kills the "you handicapped scratch" objection);
  secondary fairness upgrade = a bounded recipe search for scratch (`sav_recipe_search` protocol, same
  compute ceiling as one probe run). If no admissible recipe trains scratch at all, that row is
  **INDETERMINATE-untrainable** (a verdict-level FAIRSCRATCH replication on Gemma-1 — informative,
  disclosed), and the ladder's zero anchor carries the comparisons.
- **Arm R1 (the transplant ladder — gain-of-function).** Eight hybrid inits; in each, the named
  component is **copied from base `gemma-2b`** (pretraining's endowment, deliberately not PG1's) and
  everything else stays raw-random. All structural cells except EMB also receive base embeddings
  (embeddings are the interface; the ladder measures marginal value **beyond** a shared interface —
  EMB-only measures that interface itself):
  1. **EMB** — embeddings (+tied head) only.
  2. **ATTN** — all attention projections (q,k,v,o), all layers, + base embeddings.
  3. **MLP** — all MLP blocks + base embeddings.
  4. **EARLY** — layers 0–5 complete + base embeddings.
  5. **MID** — layers 6–11 complete + base embeddings.
  6. **LATE** — layers 12–17 complete + base embeddings.
  7. **SPEC** — statistics-only: every matrix (embeddings included) replaced by U_r Σ V_rᵀ with the
     base singular values Σ and seeded Haar-random U_r, V_r. The statistics-matched-displaced
     hypothesis as a ladder cell.
  8. **UNT** — base q/k weights restricted to the conserved primitive's span: W = W_rand(I−P_U) +
     W_base·P_U on q/k inputs, + base embeddings; everything else random. *The curiosity slice
     (never skipped): does the structure every fine-tune preserves buy reachability by itself?*
- **Dose leg (confirmation only).** The strongest discovery cell gets a half-dose variant (e.g.
  EARLY → layers 0–2) — monotone dose-response for the causal register (#7).
- **Promotion rule.** Promote to the sealed pass: R0's three cells and SPEC **always**, plus the top-3
  ladder cells by discovery G. Confirmation = sealed item half + 2 additional seeds per promoted cell.
- **Skip rule (budget).** If the realized GPU-h at the ladder's midpoint exceeds the §12 cap, drop
  MID and LATE (disclose); EMB/ATTN/MLP/EARLY/SPEC/UNT are protected.

**Transplant builder dry-run tests (weight-free, tiny tensors, pre-freeze):** SPEC output has exactly
the input singular values with rotated factors; UNT hybrid ≡ base on U_unt-span inputs and ≡ random on
the complement; layer-band cells copy complete blocks (attn+MLP+norms) and nothing else; every cell's
state-dict passes the architecture assert (18×7 keys).

### §4.4 Frozen decision rules

- **Instrument gate (before any verdict):** discovery G(base-ceiling vs raw-random) CI-lo > δ_R,
  else INSTRUMENT-NULL abort (report; no cell verdicts).
- **δ_R** = max(2 × seed-SD of the raw-random cell's discovery score, one-tenth of the discovery
  base-ceiling G) — calibrated on discovery controls only.
- **R0 verdict:** H_endowment iff sealed G(π0 vs scratch-fair) CI-lo > δ_R; H_no-endowment iff the CI
  brackets 0 with width < the base-ceiling G (i.e., a *powered* null); else UNDERPOWERED (reported,
  no verdict).
- **Cell clears** iff sealed G(cell vs raw-random) CI-lo > δ_R under BH over the promoted family.
- **H_statistical** iff SPEC clears AND its point estimate ≥ ½ × sealed G(base-ceiling vs raw-random).
  **H_component** iff ≥1 structural cell clears and SPEC does not meet the H_statistical bar.
  **H_holistic** iff R0 positive and no ladder cell clears. Report the full ladder + covariates
  regardless.
- **Identification discipline (TRAINSCAFFOLD lesson, frozen):** all claims ride on held-out
  generalization contrasts between inits at matched probe; train-fit CE is reported to expose
  memorization; no absolute "can it learn" claim appears anywhere in the result.

### §4.5 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| broken-forward confound | hybrids floor for boring reasons | gain-of-function direction (all cells start ~broken; the question is which the probe can pull up); health covariate reported per cell; claims are init-vs-init contrasts |
| probe capacity fits anything | fake positives | held-out best-checkpoint readout only; train-CE reported (FAIRSCRATCH dissociation); raw-random anchor absorbs the "adapter alone" effect |
| scratch unfairly trained | inflated R0 | dual treatment: identical-probe primary + bounded recipe-search secondary; INDETERMINATE-untrainable branch pre-specified |
| no savings room for π0 | false H_no-endowment | probe budget n\* bound to the SHARP-2 separation radius (recomputed); UNDERPOWERED verdict pre-specified if the null is wide |
| seed variance | unstable ladder ranking | promotion by discovery G but confirmation adds 2 seeds; the seed band is reported alongside the item CI |
| tokenizer/embedding coupling | EMB confounds every cell | made explicit by design: EMB-only is its own cell; structural cells state "beyond shared embeddings" |
| component interactions | additivity over-read | claims are per-cell marginal-value only; no additivity claim without the dose leg |

---

## §5 ENDOW-F — form: the storage-form atlas

### §5.1 Question, hypotheses

**Question.** Across the program's objects, task-capability reads have resisted direction-level
compression (no low-rank k\* for the control read; graded-no-floor for the transported read in PG1)
while the conserved primitive is direction-compact and depth-distributed. Is this a **two-kinds law**
— *capability-reads are depth-addressable but direction-distributed and family-valued; primitives are
direction-compact, canonical, and depth-distributed* — or an artifact of having measured too few
objects with heterogeneous instruments? ENDOW-F measures a 6-object battery under **one** instrument
suite and three pre-defined axes.

**Hypotheses:**
- **H_two-kinds** — strict group separation (§5.4) on compactness and canonicity between primitives
  and capability-reads.
- **H_continuum** — the axes fill in without group structure.
- **H_estimator-shaped** (the boring one) — apparent compactness/canonicity differences track the
  estimation construction (rank cutoffs, consensus averaging), not the objects; adjudicated by the
  saturation and normalization rules below.
- **H_absent** (per new object) — a candidate consensus core (v/o, MLP) does not exist beyond the
  matched rotation null; the object drops out of the law verdict and becomes a J-datum
  ("conservation is q/k-special").

### §5.2 Objects × axes

**Objects (all Gemma-1):** `S_action` (π0.5; banked) · `S_vl` (PG1, banked bank; home-effects NEW)
· `S_lm` (PG1 text read; NEW) · `U_unt-qk` (banked) · `U_unt-vo` (NEW) · `U_unt-mlp` (NEW).

**Axes (mechanical definitions, frozen):**
- **Load-bearing gate (per object, prerequisite):** at the grid-max rank, the object's ablation
  effect on its home readout beats the em-random band (CI-lo > δ_F, calibrated per readout on
  control data). Fails → axes undefined; object reported, dropped from the law verdict.
- **Compactness k_90.** E(k) = max(0, 1 − RF(k)) on the home readout over the frozen k-grid
  (CTRLIFACE's grid reused). k_90 = min{k : E(k) ≥ 0.9 · E(k_grid-max)}. If E is still rising at
  grid-max by more than the null band's width, the label is **distributed (k_90 undefined at grid)** —
  the saturation rule that stops estimator rank choices from faking compactness.
- **Canonicity c.** ≥3 independent estimation draws per object (reads: re-estimation seeds — the
  flow-noise/gradient-sampling draws; consensus cores: 12-of-24 random FT-subsets); c = mean pairwise
  principal-subspace overlap at k_can = 16, normalized as (o − k/d)/(1 − k/d). Draw recipes frozen
  per object.
- **Depth-spread (descriptive, no verdict).** Participation ratio PR = (Σ_L e_L)² / Σ_L e_L² over
  per-layer effects e_L = max(0, 1 − RF(L)) at the object's banked per-layer rank where one exists
  (else k_90, else grid-max).

**Home readouts + instruments:** `S_action` → rollout RF (banked CTRLIFACE cells recomputed);
`S_vl` → PG1 VQA RF(k) sweep (NEW cells; INHERIT PG1 adapter, discovery half only until promoted);
`S_lm` → blank-image next-token/ppl RF(k) (NEW; `ctrliface_stext.py` machinery with the LM loss —
REUSED pattern, NEW glue); `U_unt-*` → the invariant_core-FUNC ppl instrument at the matching input
site (q/k banked; v/o + MLP NEW hooks following the FUNC pattern). Every sweep carries em-random /
random / identity controls and ≥3 draws.

### §5.3 New-core estimation

`U_unt-vo`, `U_unt-mlp`: the invariant_core consensus recipe (`infra/aws_pg/jobs/invariant_core.py`,
REUSED; extension flags verified at freeze — if the projection-site flag is absent it is a **NEW**
small extension, dry-run-tested) on the cached 24-FT ΔW set, with the **matched rotation null**
(the invariant_core null machinery) deciding existence. CPU-dominant (r7i), GPU only for the causal
ppl checks.

### §5.4 Frozen law rule (threshold-free)

**H_two-kinds holds iff** both: (a) every primitive's k_90 < every capability-read's k_90 (reads with
"distributed/undefined" labels count as larger than any defined k_90); and (b) every primitive's
c > every capability-read's c. **Any violating pair is a named counterexample** and the law verdict is
H_continuum-or-counterexample with the pair identified. Objects failing their load-bearing gate or
existence null are excluded from the quantifiers and listed. Depth-spread is reported descriptively
alongside (predicted: primitives high, reads structured-diffuse) — no verdict rides on it.

### §5.5 Threats

| threat | effect | mitigation |
|---|---|---|
| estimator-shaped compactness | fake two-kinds | saturation rule (rising-at-grid-max ⇒ distributed); one shared k-grid; normalized canonicity vs the k/d floor |
| home-readout heterogeneity | incomparable E(k) | axes are within-object (saturation/reproducibility), never cross-object effect sizes; the law compares labels and orderings only |
| draw recipes differ by object class | canonicity bias | recipes frozen per object pre-contrast; the read draws follow the INHERIT re-estimate protocol; core draws are subsample-consensus; both normalized identically |
| VQA range at small k | S_vl mislabeled compact/flat | the load-bearing gate is at grid-max; the ppl collateral corroborates; thin-range cells reported |
| n_objects = 6 | weak generalization | scoped claim: "on this battery"; the atlas is the deliverable; each new program object adds a row under the same frozen axes |

---

## §6 ENDOW-J — plurality: the joints ledger

### §6.1 The matrix

Rows (objects): `U_unt-qk`, `U_unt-vo`\*, `U_unt-mlp`\* (\*if they exist per §5.3), `S_action`,
`S_vl`, `S_lm`, `top-σ(PG1)`. By-analogy verdict rows (labels only, no numbers, firewall-marked):
the Gemma-2 deletion object (depth-localized · not direction-removable · not feature-lensable ·
information-loss) and FAIRSCRATCH (reachability = construction).

Columns (properties, each cell = banked-recompute | NEW-cell | n/a):
1. **conserved-by-FT-family** — weight-write avoidance across the 24-FT ΔW set (invariant_core
   recipe).
2. **conserved-by-robot-hop** — ‖ΔW·P_span‖/‖ΔW‖ vs matched-random span for the π0.5 hop (the
   INHERIT R6 instrument, generalized to every row object — the J3 battery).
3. **critical-for-text** — blank-image ppl ablation effect vs em-null (FUNC instrument).
4. **critical-for-VQA** — PG1 VQA RF vs em-null (INHERIT/F cells).
5. **critical-for-control** — π0.5 rollout RF vs em-null (CTRLIFACE/INHERIT cells).
6. **inherited** — from ENDOW-O where measured (S_action; others n/a or exploratory).
7. **compact / canonical** — from ENDOW-F.

Most cells recompute from banked artifacts; the genuinely NEW cells are the J3 write-fraction battery
(one job over cached ΔW) and any missing criticality cells for `S_vl`/`S_lm` (eval-only, small).

### §6.2 Pre-registered cross-predictions (each with its frozen rule and named killer)

- **J1 — conservation ⇒ criticality somewhere.** Every object conserved beyond the rotation null is
  load-bearing on ≥1 of {text, VQA, control} (em-null-beating, CI-lo > δ of that readout's F/O rule).
  *Killer:* a conserved core causally null on all three → "routing-around" does not imply functional
  protection; the invariant-core reading narrows.
- **J2 — read ⇒ inherited.** What a deployed controller reads pre-exists in its pretrained parent
  (ENDOW-O sealed verdict at L0). *Killer:* the seal flips the exploratory read.
- **J3 — conservation-specialness.** The robot hop avoids writing into `U_unt-qk` **more** than into
  matched named spans (`S_vl`, `S_lm`, `S_action`) and matched-random (write-fraction rank-ordered,
  bootstrap over layers; rule: U_unt's avoidance beats every comparison span's CI). *Killer:*
  comparable avoidance everywhere → low-write is generic FT behavior, and every "conserved" claim in
  the program gets a correction pass — the pre-registered boring branch.
- **J4 — criticality nesting.** Every task-critical object (control- or VQA-critical) is also
  generically load-bearing (text-ppl effect beats em-null). *Killer:* a task-critical, generic-null
  object — a **surgical carrier**, which would be the program's first compact practical lever;
  flagged for an immediate successor if it appears.
- **J5 — compact ⇔ canonical.** On the F battery, the compact set and the canonical set are the same
  set. *Killer:* any off-diagonal object (compact-but-family or distributed-but-canonical).

### §6.3 Frozen program verdict

Each J-row verdicts independently (held / failed / untestable, with its rule). Program label:
**H_jointed** iff ≥4 of J1–J5 hold; **H_plural** iff ≥2 fail; else **H_mixed**. The filled ledger —
including untestable cells — is the deliverable regardless of label. (INHERIT's precedent is noted as
the author's prior: its three unifying predictions all failed.)

---

## §7 Statistical analysis plan (program)

Per-item bootstrap CIs for every eval number (PG1 VQA n in the thousands; the relearn eval set at its
banked size); cluster-by-task bootstrap for rollout cells; seed bands (≥3) reported wherever training
or draw noise enters; layer-bootstrap for the J3 write-fractions. Multiplicity: BH-FDR **within** each
workstream's promoted sealed family — {O: promoted (readout,k) + Procrustes cells}, {R: promoted
cells}, {F: per-object load-bearing gates}, {J: the five row rules} — never pooled across workstreams.
Effect sizes are always against the achievable matched null, never zero. Discovery values are labeled
generators; every headline is a sealed/confirmation estimate. The robust-adverb rule (§2) applies
program-wide.

## §8 Program-level threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| registry drift | successors mis-grounded (the CTRLIFACE/INHERIT precedent) | each workstream's closeout commits RESEARCH_INDEX + both READMEs in the same change; the program result doc links all four |
| firewall leakage | cross-generation numeric claims | Gemma-2 enters only as by-analogy labels in J; the code asserts 18-layer shapes on every Gemma-1 job |
| cross-workstream contamination | F sweeps burning O's seal | F's `S_vl`/`S_lm` sweeps run on the discovery half only until their own promotion; the O seal is a named artifact audited at Gate-0 |
| compute pool dry | stalls | H100-first / L40S-fallback frozen; never wait on a dry pool; CPU work routed to r7i |
| text-shell OOD scope (RFP) | over-reading π0 covariates | health covariates are covariates, not verdicts; R's contrasts are init-vs-init under one probe |
| author's unification bias | four elegant hypotheses | every workstream carries its boring hypothesis with a pre-registered rule that can hand it the verdict; §11 records the author's predictions so misses are visible |

## §9 Blind protocol + runbook (strict order; autonomous)

Per workstream: **Gate-0 → weight-free dry-run → offline gate → FREEZE (tag+SHA+UTC) → controls
(discovery) → calibrate + freeze thresholds → discovery → promote (rules above) → journal predictions
re-affirmed → sealed pass (once) → result doc + figures + index updates.**

0. **Gate-0 (per workstream).** Verify at the tree/artifacts: banks exist with needed (k, L) coverage
   (shapes asserted); the INHERIT sealed-half integrity audit (O); SAV probe config + item set +
   SHARP-2 budget readable (R); cached 24-FT ΔW reachable (F/J); PG1/π0.5 load under the compartment
   gate; eager-ppl reproduces the invcore gate value; reuse ledger re-grepped line-by-line (every
   REUSED surface named in §3–§6 confirmed present; every NEW item confirmed absent then scoped).
   Any missing surface = spec defect: fix before that workstream's freeze, never improvise mid-run.
1. **Weight-free dry-runs.** Extend the existing suites: Procrustes math + guard, KV-branch hook
   contract (O); transplant builder invariants (R; §4.3); atlas axes (E(k), k_90 saturation rule,
   normalized canonicity, PR) on tiny tensors (F); write-fraction math (J). Seconds, CPU, no weights.
2. **Offline gates.** Full pipeline minus model forward, real data + tokenizers + banks, per
   workstream, before any GPU.
3. **Execution order.** O (controls → sealed) ∥ F (new-object estimation → gates → sweeps) → J
   (banked recomputes + J3 + missing cells) — with R running throughout (instrument gate → R0 →
   ladder discovery → promotion → sealed confirmation → dose leg).
4. **Pivot table (pre-specified; the executor never stops to ask):**
   - O transport gate red at a layer → that layer reports H_stale-instrument; remaining layers
     proceed; if red at ALL layers → O reports instrument-bound, F/J/R unaffected.
   - O seal-integrity audit fails → O runs exploratory-only, says so, and J2 goes untestable.
   - Procrustes guard fires → O-B rotated branch voided; aligned/constructed still adjudicate.
   - Site-R hook infeasible at Gate-0 → skip + disclose.
   - R instrument gate fails → INSTRUMENT-NULL: report, stop R (no verdicts), reallocate the unspent
     R budget per §12's reserve rule.
   - R scratch untrainable under recipe search → INDETERMINATE-untrainable row + ladder vs
     raw-random proceeds.
   - F new core fails existence null → object dropped from the law quantifiers, logged as a J-datum.
   - Any harness block → recover or halt-and-document in the journal; a dry GPU pool → fallback
     instance type, never idle waiting.
5. **Closeout (per workstream + program).** Numbered quotable Results; caveats after claims; nulls in
   the same register; §11 grid filled 1:1 whatever lands; figures regenerated post-critic if any
   verdict moves; RESEARCH_INDEX + both READMEs updated in the same commit (they drift). A final
   **program synthesis doc** reads the four verdicts together against §1's decision tree — verdicts
   and labels only, every number recomputed from the workstream artifacts.

## §10 Artifacts + figure suite

`results/endow_{o,r,f,j}_{gate0,dryrun,controls,disc,confirm,figs,...}`; per stage: `metrics.json` +
`controls.json` + per-item parquet + append-only `events.jsonl`; artifact registry mapping every
figure/number → script + input hashes + DISCOVERY/CONFIRMATORY tag; realized GPU-h logged per stage.

Figures (each = a claim backed by number + CI + null; full-sweep discipline):
- **F-O1** the origin headline: sealed PG1 RF(k) at L0 — S_action vs em-random vs random vs identity
  vs positives, CI bands, dead-model floor. **F-O2** the genesis map: per-layer verdict labels with
  the per-layer RF profiles (identity + Procrustes + controls) under them. **F-O3** Site-R: stream vs
  KV-branch rollout RF. **F-O4** transport-gate panel (positives, anchors, Procrustes guard, ‖R−I‖).
- **F-R1** the ladder: G(cell) for every init (anchors + 8 cells + dose leg), item CI + seed band +
  δ_R line, discovery and sealed panels. **F-R2** identification panel: held-out score vs train-CE
  per cell (the fit-vs-generalize dissociation made visible). **F-R3** health covariates vs G.
- **F-F1** the atlas: the 6 objects on the compactness × canonicity plane, group hulls, with
  per-object E(k) saturation curves and draw-overlap distributions as side panels. **F-F2** depth
  profiles (descriptive).
- **F-J1** the ledger: the object × property matrix with per-cell provenance tags and the five
  cross-prediction verdicts; J3 write-fraction distributions as the side panel.

## §11 Pre-registered prediction grid (author's blind predictions; executor re-affirms before each unblind)

| # | quantity | author's prediction | sealed result | verdict |
|---|---|---|---|---|
| O1 | sealed origin @ L0 | **H_inherited-aligned confirmed** (gap clears at the high-k promoted cells) | — | — |
| O2 | genesis @ L14 | **H_inherited-rotated** (Procrustes bites where identity was flat) | — | — |
| O3 | negative anchors + Procrustes guard | quiet / null | — | — |
| O4 | Site-R (if run) | KV-branch ablation craters ≈ stream (the read is a genuine read) | — | — |
| O5 | ‖R−I‖ by depth | grows with depth (FT rotates mid-stack more than early) | — | — |
| R1 | instrument gate | base-ceiling ≫ raw-random (gate green) | — | — |
| R2 | R0 | **H_endowment** — π0 clears scratch-fair | — | — |
| R3 | SPEC | does NOT reach the statistical bar (statistics insufficient) | — | — |
| R4 | ladder pattern | **H_component**: EARLY strongest, ATTN second; EMB alone insufficient | — | — |
| R5 | UNT (curiosity) | does not clear alone (the primitive is necessary-ish, not sufficient) | — | — |
| R6 | dose leg | monotone (half-dose < full-dose) | — | — |
| F1 | S_vl at home | distributed (k_90 undefined at grid; no compact floor) | — | — |
| F2 | S_lm at home | distributed | — | — |
| F3 | U_unt-vo / U_unt-mlp existence | vo exists (weaker than q/k); mlp does NOT | — | — |
| F4 | canonicity ordering | every primitive > every read | — | — |
| F5 | law verdict | **H_two-kinds holds** on this battery | — | — |
| J1 | conservation ⇒ criticality | holds for q/k; the new-core cells decide the rest | — | — |
| J2 | read ⇒ inherited | holds (rides O1) | — | — |
| J3 | conservation-specialness | U_unt avoidance beats named spans (specialness real) | — | — |
| J4 | criticality nesting | holds (no surgical carrier appears) | — | — |
| J5 | compact ⇔ canonical | holds | — | — |
| J6 | program label | **H_mixed** (3 of 5 hold — the author's own unifications have a poor track record) | — | — |

Filled 1:1 at each unblind, whatever lands; a null in any row is a finding in the same register as a
positive.

## §12 Compute budget + references

**Budget (GPU-h, run-count; no other cost units).**
- ENDOW-O: Gate-0 + controls + discovery deltas + one sealed pass (eval-only) ≈ 10–18 GPU-h; O-C
  Site-R rollouts ≈ one CTRLIFACE-confirm-scale cell ≈ 10–20 GPU-h (L40S). ~10 pg jobs.
- ENDOW-R: recipe search (bounded, ≤ one probe-run ceiling) + (3 anchors + 8 cells) discovery +
  (≤6 promoted × 3 seeds) confirmation + dose leg ≈ 80–130 GPU-h. ~25 pg jobs. The dominant spend;
  the §4.3 skip rule caps it.
- ENDOW-F: S_lm estimation + S_vl/S_lm sweeps + new-core consensus (CPU r7i) + FUNC-style causal
  checks ≈ 15–25 GPU-h + CPU. ~8 jobs.
- ENDOW-J: J3 battery + missing criticality cells ≈ 6–10 GPU-h + CPU. ~5 jobs.
- **Program total ≈ 120–200 GPU-h across ~45–50 self-terminating jobs.** Curiosity reserve (creed §4):
  the UNT cell and the J3 battery are the protected high-leverage-might-return-nothing slice; if R
  aborts at its instrument gate, its unspent budget rolls to the O-B exploratory twin layer and a
  second F draw round, in that order (frozen reallocation).

**References are internal and claim-level-verifiable at their tags** (§0 parents list). No external
citation enters any ENDOW doc without the claim-level cite-verify gate (verify the mapping, not the
arXiv id; predicted-by vs consistent-with tagged).

---

## Freeze checklist (per workstream; executor completes, then tags)

- [ ] Reuse ledger re-grepped line-by-line: `ctrliface_core.py` / `inherit_core.py` /
      `inherit_pg1.py` / `ctrliface_pi05_hook.py` / `projector_ablation.py` / `pi0_port.py` gates /
      `savb_unit.py` + `sav_controls.py` + `sav_preflight.py` + `sav_recipe_search.py` /
      `invariant_core*.py` / invcore ppl job — each verified against the tree; NEW items (Procrustes
      math, KV-branch hook, transplant builder, S_lm glue, new-core extension flags, atlas axes,
      write-fraction battery) confirmed absent and scoped.
- [ ] Banks + artifacts located (CTRLIFACE V-bank coverage asserted; INHERIT sealed-half integrity
      audited; SAV config + item set + SHARP-2 budget read; 24-FT ΔW cache reachable; U_unt basis
      located).
- [ ] Weight-free dry-runs green (suites extended per §9.1); offline gates green.
- [ ] Calibration *recipes* frozen (τ_pos, δ_O, δ_R, δ_F per readout, k_can, promotion rules);
      discovery/confirmation splits enforced; journal opened with this doc as entry one.
- [ ] Tag `endow-<ws>-freeze-<date>`; record SHA + UTC in the journal; execute §9 in order,
      autonomously.
