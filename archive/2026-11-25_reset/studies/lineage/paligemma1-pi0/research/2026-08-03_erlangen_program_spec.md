# ERLANGEN — program pre-registration: the type system of fine-tuning, by invariance not content

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **The question.** The lineage program keeps discovering *content-free roles* — interface,
> knowledge, addressing, routing — by accident, one dissociation at a time. ERLANGEN systematizes
> the accident: characterize every part of the network by **what transformations and interventions
> leave its function unchanged** (the Erlangen-program move: objects are their invariance groups),
> let types emerge as *clusters in response-fingerprint space*, and grow an **edit-grammar** whose
> terms are those types, scored by compression of the lineage's actual weight diffs.
> **The theory under test** (the director's intuition, held as hypothesis-to-kill): *the network's
> computation is itself a geometric object — behavior lives in a structured space whose hard
> boundaries are set by architecture and whose metric is set by parameterization + optimizer.* The
> program tests it four independent ways, each killable: (i) the type inventory must CONVERGE (a
> small stable set, transferable across models) rather than multiply; (ii) retargeting costs must
> approximately satisfy **metric axioms**; (iii) the untouched core's avoidance must be typed as
> architecture-wall vs optimizer-wall by live-training measurement; (iv) task *compositional*
> structure must predict transplant compatibility. If all four fail, the geometric picture is
> wrong and the honest verdict is "computation-space is combinatorial/idiosyncratic" — reportable.
> **Paradigm commitments** (from the assay-paradigm review): search over summary (witnesses, not
> statistics); saturation screens over bespoke probes; behavioral oracles at every step; record
> and replay where we own the training run.

## 0. Status & provenance

- **Type:** program pre-registration — **discovery-heavy by design**; every arm labels its
  confirmatory legs explicitly, everything else is exploratory and says so. NOT YET FROZEN.
- **Fork-prevention governance (standing, from the C6 incident — three misses of one test):**
  the authoritative spec copy lives in the worktree that executes it (`../ntm-frozen-gemma-erlangen`,
  branch `science/erlangen` from current `main`); director amendments are synced there explicitly;
  **freeze sha-compares executor copy vs director copy and HALTS on mismatch**; and every probe
  family enumerates coverage against the full UNITS table at freeze (measured / impossible /
  VOID-expected / pending — no silently absent cells).
- **Parents (verdicts only; recompute all numbers):** the completed map (MAP v3) + LACUNA/PLENUM/
  TESSERA/FIX result docs — in particular: interface-vs-knowledge (REPRICE; LACUNA embedding),
  addressing (the untouched core + conserved-core), routing-carries-forgetting (W12), n\*
  continuum (QUORUM), cliffs (GraftLM; π0-vs-π0.5), readout-conditionality (PLENUM/FIX),
  present-but-unread (TESSERA R6 as re-scoped by FIX: LOST real vs sibling band, interpretation
  scope-capped), flatness confound (FIX C4), N4-lesson (positive controls before interpreting any
  patch-back), fork lesson (above). `2026-08-03_core_provenance_addendum_spec.md` (CORE-PROVENANCE)
  is a **prerequisite rider**: Arm B consumes its correspondence gate.
- **House rules inherited verbatim:** baseline discipline (recompute; digit-exact ppl anchors);
  generation firewall; no-Modal; eager attention; quota defaults; base-matrix control on every
  band; every gate's FAILURE named; flags last; critic pass (different model) mandatory before
  DONE; registries after critic.
- **Compute cap: 500 GPU-h.** Cut order §12.

## 1. Decisions, hypotheses, falsification

### 1.1 What each arm decides

| arm | decides |
|---|---|
| **T** typing engine | whether content-free types are *discoverable* (clusters stable across seeds/models/readouts) — the paradigm's viability |
| **A** intervention algebra | whether mechanism order/dependency is extractable from commutators without content labels |
| **X** transplant matrix | the compatibility type-structure + the mirror-v2 test (compositional structure → swappability) |
| **M** metric axioms | whether retargeting-cost space is geometric, quasi-metric, or non-geometric |
| **B** boundary type | whether the core's avoidance is no-gradient (architecture/shared-optimum) or repelled/curvature (optimizer) |
| **D** minimal restoration set | the witness-level answer to "what did the VLA hop actually do" — search, not summary |
| **G** grammar loop | whether typed edit-programs compress real hops beyond a structure-free baseline; residuals nominate missing types |

### 1.2 Program-level hypotheses (the theory's four legs, each killable)

| id | claim | killed by |
|---|---|---|
| **H_types-converge** | the fingerprint clusters form a small stable inventory that recovers the three KNOWN types and transfers across model pairs | clusters unstable under split-half/seed resampling (ARI vs permuted below threshold), or the known-type positive control fails (§5-P1), or inventory grows without closure across arms |
| **H_metric** | d(task→task) retargeting costs satisfy approximate symmetry + triangle inequality (violations within bootstrap noise) | systematic triangle violations beyond noise → computation-space non-geometric (quasi-metric verdict if only symmetry fails — all three outcomes reportable) |
| **H_architecture-wall** | gradient into the untouched core ≈ 0 throughout live fine-tuning (no data-generated signal exists) | per-step gradient projection into the core ≫ matched-random-direction floor → the wall is optimizational (**H_repelled**: nonzero gradient, ≈0 net displacement — cancellation; distinguishable and registered as the alternative) |
| **H_mirror-v2** | task pairs sharing a pre-registered compositional sub-process show higher transplant compatibility | no association under matrix-permutation test (similarity already died in PLENUM; this is the structured retry, and it can die too) |

### 1.3 Arm-level falsification (the discovery arms)

- **T**: the battery must *rediscover* interface / knowledge / addressing as separable clusters
  (they are known ground truth from three programs) — fail → the typing instrument is VOID and the
  program's §1.2-1 dies immediately (this is also the program MDE, §3).
- **A**: architecture-ordered intervention pairs (layer ℓ before ℓ+1) must non-commute in the
  known direction (positive control); interventions on independent matched-random subspaces must
  commute (null). Either fails → algebra VOID.
- **D**: found witness sets must beat matched-random restoration sets of equal size; witness
  families reported (non-uniqueness is data, not embarrassment); quasi-monotonicity checked and
  reported (delta-debug's assumption is falsifiable and its failure is a finding about
  interaction structure).
- **G**: compression vs a structure-free null grammar (raw sparse diff at matched behavioral
  fidelity); no term enters the inventory without a kill condition attached.

## 2. Estimands (population · contrast · variable · intercurrent · summary · instrument)

**T — dissociation fingerprinting (screen).** *Population:* components = every LM matrix (18×7),
embedding, projector, vision tower blocks, per-head q/k/v slices at 3 probe layers — the unit
grid frozen at freeze; units: PG1, π0.5-reshell, 2 FTs (ft-max, ft-min), gemma-2b (text rows).
*Contrast:* response fingerprint = Δ(battery) under {zero-, mean-, noise-matched-, swap-to-parent-,
swap-to-sibling-ablation} × {content permutation (vocab remap), position shift/permute, format
swap (MCQ↔cloze↔generation), real↔gray, gain ×{0.5,2}} — the transformation set frozen with
seeds. *Variable:* the fingerprint vector (per-readout deltas with CIs). *Summary:* clusters
(hierarchical + k-selection by stability), split-half ARI vs permuted-fingerprint null.
*Intercurrent:* a component whose every intervention floors the model = `critical-everywhere`, a
type, not a dropout. *Instrument:* the LACUNA/PLENUM battery + shell (REUSED), hook-level
intervention runner (NEW), `@no_grad` on all projection ports (GRAIN lesson).

**A — intervention algebra.** *Population:* K≈24 interventions (frozen list: the T-battery's
ablations at 8 loci × 3 kinds). *Contrast:* commutator ‖b(i∘j) − b(j∘i)‖ and absorption
‖b(i∘j) − b(i)‖ over behavior vectors b (battery deltas). *Summary:* the K×K commutation/
absorption matrices; directed dependency graph extracted by frozen rule; positive/null controls
§1.3. *Instrument:* same runner, composed hooks.

**X — transplant compatibility.** *Population:* component × (model pair) grid over {embedding,
projector, vision tower, per-layer LM blocks in 3 depth bands, q/k vs v/o vs mlp} × ordered pairs
from {PG1, π0, π0.5, ft-max, ft-min}. *Contrast:* battery delta of the transplant vs both
endpoints (S-normalized). *Summary:* the compatibility matrix; co-clustering; **mirror-v2**:
association between a pre-registered task-composition annotation (frozen BEFORE any transplant
runs; recorded with its author and date — a disclosed judgment layer) and compatibility,
matrix-permutation p. *Instrument:* state-dict surgery (lacuna_units conventions: canonical
key-remap, both vocab-width slots), N4-lesson: every transplant's forward validated (ppl anchor +
a perception check for mm rows) before its delta is interpreted.

**M — metric axioms.** *Population:* task set T = 5 tasks (frozen at freeze from the FT roster's
behaviorally-distinct extremes + control), all 20 ordered pairs. *Contrast:* d(A→B) = adaptation
cost (curve-AUC to criterion, the SAV estimand verbatim, frozen recipe r512/α=r512, budget ladder
{1k, 4k}) starting from ft-A toward task B. *Variable/summary:* the 5×5 directed cost matrix with
item+seed bootstrap; symmetry index |d(A→B)−d(B→A)|/mean vs noise band; triangle-violation count
and magnitude vs bootstrap null. *Intercurrent:* a pair failing to reach criterion at max budget →
censored, reported (censoring itself is directional data). *Instrument:* `sav_cell`/`savb_unit`
family (REUSED), 2 seeds on a frozen 6-pair subset for stability.

**B — boundary type (rider on M's runs + U3-class runs).** *Population:* every training run the
program executes, instrumented. *Contrast:* per-step ⟨g, Π_core g⟩ vs ⟨g, Π_rand g⟩ (matched-
random direction sets, per-matrix seeds) + net displacement in-core vs random; curvature
quadratic forms in both (SPECTER operator, fp32 certify) at 3 checkpoints. *Summary:* gradient
ratio + displacement ratio with CIs → the §1.2 rule. *Prerequisite:* CORE-PROVENANCE's
correspondence gate for any non-PG1-coordinate run.

**D — minimal restoration set.** *Population:* the PG1→π0 diff, group structure = component →
layer → matrix → 64-row blocks. *Contrast:* restoration of candidate subsets to PG1 values inside
π0; oracle = forced-choice VQA (chance floor known) + ppl-anchor sanity. *Summary:* witness
family (≥3 restarts), minimal size, overlap between witnesses; vs matched-random sets of equal
size at every accepted level. *Budget:* ≤600 oracle evals (frozen). *Instrument:* ddmin-style
searcher (NEW, weight-free dry-run on a planted synthetic diff with known witness), lacuna_shell.

**G — grammar loop (methods-exploratory, round 1).** *Population:* 5 hops (install, π0, π0.5,
ft-max, ft-min). *Grammar v0 terms:* {rank-r factor, sparse row-set, interface-swap (embedding/
projector), gain rescale, dense residual}. *Contrast:* shortest edit-program reproducing the
child's battery within ε (fit on discovery-half items; behavioral fidelity scored on
confirmation half); baseline = structure-free sparse diff at matched fidelity. *Summary:*
description length per hop per grammar; residual analyses (which behavior the program fails to
reproduce → nominated next term, each with a kill). No confirmatory claims this round; the
deliverable is the engine + the honest compression table.

## 3. Design — MDE, ordering, tiers

**Program MDE (≈8 GPU-h): the T-pilot with the known-type positive control.** One pair (PG1,
π0.5-reshell), ~12 components, full battery: the clustering must rediscover
interface/knowledge/addressing as separable, seed-stable clusters. Pass → the typing paradigm has
an instrument and the program proceeds; fail → §1.2-1 is dead at minimal cost, and the program
pivots to its search arms (D, M, B), which do not depend on typing.
Order: MDE → T (full screen) ∥ D → A → X → M (with B riding M's runs) → G (consumes T's types
and X/D's structures). CORE-PROVENANCE executes before B needs its gate.

## 4. Data & units

All behavioral populations = the frozen LACUNA/PLENUM manifests (discovery halves for anything
any instrument trains on or searches against; confirmation halves only for frozen scoring).
Units/checkpoints: the map's bindings (REUSED); banked FTs; the U3/U3c units; no new external
data. New artifacts: fingerprint tensors, commutator matrices, compatibility matrix, cost matrix,
witness sets, edit-programs — all content-hashed, all with per-cell provenance.

## 5. Controls

| control | gates | FAILURE looks like |
|---|---|---|
| P1 known-type recovery (MDE) | Arm T | interface/knowledge/addressing not separable → typing VOID, §1.2-1 killed |
| P2 architecture-order pairs non-commute; random-subspace pairs commute | Arm A | either fails → algebra VOID |
| P3 self-transplant identity (A→A swaps ≈ no-op) | Arm X | non-zero deltas → surgery bug, halt |
| P4 d(A→A) ≈ 0 and known-hard pair ≫ known-easy pair | Arm M | cost instrument can't rank obvious pairs → VOID |
| P5 planted-witness recovery on synthetic diff | Arm D | searcher misses a known witness → VOID |
| P6 grammar recovers a planted low-rank+interface edit exactly | Arm G | engine VOID |
| N1 matched-random direction/set nulls everywhere (per-matrix seeds) | T/B/D | null band ≈ signal → no claim |
| N2 permuted-fingerprint / permuted-matrix nulls | T/X | clusters/associations survive permutation → leak, halt |
| N3 forward-validity per transplant/re-shell row (ppl anchor + perception check) | T/X | invalid forward → row VOID, never interpreted |
| seeds: 2 on every stochastic leg; battery item-bootstrap throughout | all | sign flips → unstable, reported |

## 6. Frozen decision rules

§1.2 table verbatim; type-inventory claims only from clusters passing split-half ARI vs N2;
metric verdict = three-way (geometric / quasi-metric / non-geometric) by the frozen violation
statistics; B's verdict by gradient-ratio then displacement-ratio in that order; D reports witness
families, never a single set; G makes no confirmatory claim. No post-unblind rule swaps; wrong
rules get both readings, labeled.

## 7. SAP

Families (BH q=0.05, m disclosed): **F-theory** {H_metric symmetry, H_metric triangle, H_wall
gradient-ratio, H_mirror-v2 association} m=4. **F-instruments** {P1..P6 as pass/fail gates — not
BH, gates}. Everything in T/A/X beyond the named tests is exploratory census, labeled. Headline
numbers from confirmation halves where a split exists; discovery values never headline.

## 8. Threats

| threat | bound |
|---|---|
| typing rediscovers content labels one level up | types must transfer across model pairs and survive readout-subset resampling; the transfer test is the guard |
| battery too coarse to separate types | MDE fails loudly first (that is its job) |
| intervention interactions break ddmin monotonicity | monotonicity audited and reported; group structure + restarts; witness families |
| M's recipe-dependence (costs are recipe-conditional) | scoped claim: "under the frozen recipe"; the axiom *pattern* (not levels) is the estimand |
| annotation subjectivity in mirror-v2 | annotation frozen pre-data with authorship; permutation test; a second independent annotation (different session) reported as sensitivity |
| screen-scale multiplicity | screens are census; only §7's m=4 carries confirmatory weight |
| cost overrun | §12 cut order; screens batch on L40S; M protected last (it is the theory's sharpest leg) |
| fork recurrence | §0 governance: executor-worktree authority + freeze sha-compare + coverage enumeration |

## 9. Runbook (autonomous)

1. Worktree + sync + freeze (sha-compare; coverage enumeration per probe family). 2. Offline
gate: weight-free dry-runs of clusterer, commutator math, ddmin on planted diff, grammar on
planted edit, cost-matrix stats on synthetic metrics — each replaying a known event. 3. MDE (P1).
4. T screen ∥ D search. 5. A. 6. X (P3 first, annotation already frozen). 7. M with B riding
(P4 first; CORE-PROVENANCE gate consumed). 8. G. 9. Aggregate → MAP cells (verdict+pointer) →
figures (complete-sweep rule: every screen cell plotted; fingerprint atlas F1, commutator matrix
F2, compatibility matrix F3, cost matrix + violations F4, witness map F5, compression table F6).
10. **Critic pass (different model, S3 access verified BEFORE dispatch)** → fold/rebut →
registries + verdict memory. Pivots: any instrument VOID → its arm terminates as VOID (cells
recorded); M pool-dry → g6e fallback; nothing waits idle.

## 12. Budget & cut order

T ≈ 70 GPU-h (screen forwards, batched) · A ≈ 40 · X ≈ 60 · M ≈ 220 (20 ordered pairs × ladder ×
partial seed-pairs; the heavy arm) · B ≈ +15 rider · D ≈ 45 (≤600 oracle evals) · G ≈ 25 + CPU.
**Cap 500 GPU-h.** Cut order: M's ladder density (2 points → 1 + censoring note), then X's depth
bands (3→2), then A's K (24→16). T's MDE, D, and B are never cut (paradigm core + theory legs).

## 13. Reuse ledger (verify at freeze on `science/erlangen`)

REUSED: lacuna_{core,shell,units} + battery + manifests · sav_cell/savb_unit (cost estimand) ·
specter_core (curvature, fp32) · state-dict surgery conventions + canonical remap · matched-random
null infra (per-matrix seeds) · banked units incl. U3/U3c, seventh-pair crosscoders, FT roster.
NEW: hook-level intervention runner + composed-hook algebra · fingerprint clusterer + stability
harness · transplant grid driver · ddmin searcher · grammar engine v0 · gradient/curvature
training-rider (`@no_grad` ports) · task-composition annotation file (frozen pre-data). Each NEW
verified absent at this writing; re-verify at freeze.

## 14. Self-audit vs the 13 principles

1 four killable theory legs + per-arm falsifiers; the MDE can kill the central paradigm for 8
GPU-h · 2 annotation and all rules frozen pre-data; discovery/confirmation splits held ·
3 planted positive controls for every new instrument; matched nulls with named FAILUREs ·
4 six-attribute estimands per arm · 5 headlines from confirmation halves; screens labeled census ·
6 witness sets, matrices, and programs are banked artifacts with hashes; MAP cells are pointers ·
7 D/X/B are interventional; T/A censuses feeding claims only through frozen tests · 8 §8 incl.
the "content-labels one level up" self-threat · 9 critic mandatory, access pre-verified ·
10 all three metric outcomes and "types don't converge" are first-class results · 11 the MDE is
one pilot; the heavy arm is last and cut first · 12 P1–P6 preflights; offline gate replays known
events · 13 ledger explicit; fork-prevention governance in §0.
