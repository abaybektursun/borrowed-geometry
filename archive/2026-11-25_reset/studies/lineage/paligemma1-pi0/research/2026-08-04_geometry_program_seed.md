# GEOMETRY PROGRAM — seed document (ideas capture, NOT a pre-registration)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Status: IDEAS SEED**, captured 2026-08-04 from the director conversation. Nothing here is
> frozen, funded, or claimed. Before any of it runs, it gets a real spec through the
> research-spec skill, with falsification tables and instrument gates. This file exists so the
> ideas survive verbatim; it also records which parts are already occupied by the literature
> (all named papers require claim-level cite-verify before entering any spec).

## 1. The founding observation (why this program)

The house toolkit — spans, subspaces, covariances, spectra, moments — is **order-2**: every such
tool silently models a representation as a structureless ellipsoid (covariance is the Gaussian's
sufficient statistic). Boundedness, multimodality, curvature, holes, and boundaries are invisible
to it *by construction*. Our own record is the evidence that this ceiling bites: the instrument
graveyard is order-2 (survival predictors, fingerprint clustering, low-rank surgery, rank bands),
while the survivors are interactional (swaps, searches with behavioral oracles, removal ladders,
live gradient probes). The repeated cliffs are boundary-crossing signatures; the LATABLATE
deletion was a *shift* (an offset of the shape — the simplest beyond-subspace object) and it broke
the subspace toolkit. Literature confirms shape content exists: circular features used causally
for modular arithmetic (Engels et al., arXiv:2405.14860), neural-collapse simplex ETFs, layerwise
topology simplification (JMLR 20-345), and Goodfire's 2026 arc (Block-Sparse Featurizers: concepts
are 2–4-dimensional blocks; manifold steering; "SAEs shatter manifolds"). House connection: we
already own a BSF-class instrument — `infra/pg/grain_bsf.py` (GRAIN, with banked lessons:
instrument-null at L14, learned-b_dec voids the cone).

## 2. The formal rule that makes "shape" falsifiable (the program's spine)

**Shape content := whatever survives conditioning on the first two moments.**
Operationally: every shape claim must beat its **moment-matched Gaussian twin** — a synthetic
cloud with identical mean and covariance, same fitting budget, same pipeline. Cluster structure,
curvature, boundary effects, splat-count curves: real vs twin, seeds ≥ 2, or no claim. This is
the matched-null trinity extended one order up, and it is the program's non-negotiable gate.
(A twin-passing result is certified shape; a twin-failing program dissolves the philosophy
honestly — either outcome is a result.)

## 3. The catalog: ten geometric representations of one network

The goal is not one tool; it is the **atlas of views**, each with its own truthfulness tier
(exact / exact-in-parts / certified-lossy) and its own compression ratio.

| # | view | object | tier | status |
|---|---|---|---|---|
| 1 | cell complex | activation-pattern regions + per-cell affine maps (softened for GELU/attention) | exact, unwritable | theory anchor; region-census statistics are the measurable shadow |
| 2 | activation-cloud shapes | the visited set A_ℓ per layer: manifolds, clusters, boundaries | certified-lossy | the splat program (§4) |
| 3 | computation-as-deformation | the layer-to-layer warping of A_ℓ (topology simplification across depth) | certified-lossy | TDA-adjacent; twin-null required |
| 4 | vector fields / flows | π0's action expert IS a flow-matching vector field; residual stream as discrete ODE | **exact for the action expert** | the pre-geometrized piece; unexplored by us |
| 5 | behavior boundaries | input-space surfaces where outputs flip; cliffs = crossings | certified-lossy | connects to every cliff we ever measured |
| 6 | weight-space geometry | θ modulo gauge; basins, canyons, response/reachability structure | partial | ERLANGEN legacy (quasi-metric costs; the deadlocked core) |
| 7 | function-space geometry | f under the pullback (Fisher/GGN) metric | partial | SPECTER's native world |
| 8 | feature/dictionary geometry | directions → blocks → manifolds (SAE → BSF → splats); circles/simplices | certified-lossy | grain_bsf reusable; Goodfire-adjacent |
| 9 | Jacobian field | the per-input linearization J(x) over the input manifold — what the net does to first order at each point | exact-in-parts | unexplored by us |
| 10 | combinatorial structure | reader/writer graph; intervention algebra (24 directed edges banked) | non-metric geometry | ERLANGEN Arm A survivor |

**The Borges number.** For each view: the compression ratio of a *behavior-certified* description
(size of truthful map ÷ size of territory). First data point already banked: ERLANGEN's grammar
arm got ratio ≈ 1.0 on weight-edits (no structured program met fidelity on any real hop) — the
edits resisted compression. Collecting this number across views is itself a finding either way:
compressible views = where understanding is possible; incompressible views = a measured
explanation of why interpretability is hard.

## 4. The splat instrument (the concrete new idea)

Gaussian-splatting the activation cloud = mixture of low-rank local Gaussians (classical ancestor:
GMM / mixture of local PCA). Three deviations from the classical version, all house-flavored:

1. **Fit by behavior, not likelihood** — the battery is the renderer: replace real activations
   with their splat reconstruction mid-forward; the fit is valid iff behavior is preserved
   (item-paired CI). Sidesteps density estimation in d=2048; inherits the FLENS/N4 lesson
   (gate on behavior, never variance-explained).
2. **The splat-count curve as a shape-complexity meter** — K=1 recovers the old toolkit;
   the K needed for behavioral fidelity, vs the twin's K, is the certified shape content
   (and an MDL bridge to the grammar/compression loop).
3. **Twin-certification** (§2) plus seed-stability (≥2 seeds; the crosscoder identity-band
   lesson: a null that cannot fail certifies nothing).

**First experiment (cheap):** PG1's stream at one site, banked harvests (millions of vectors),
K-vs-behavior curve, real vs twin, 2 seeds; ~CPU + one small GPU job. One plot answers "does the
shape program have content."

**The payoff experiment: lineage shape-diffing.** Fit atlases for PG1 / π0 / π0.5 on the same
items; diff them — which splats died, moved, merged? Makes "present-but-unread" *geometric*: are
π0's splats intact while its readout points off-shape? Nobody (Goodfire included) has diffed
shapes across a fine-tuning lineage. The unclaimed lane after their 2026 work is exactly:
lineage diffing × twin-null discipline × production-VLA scale × behavioral certification.

## 5. π0-specific: the pre-geometrized half (view #4, unexplored)

π0's action expert generates actions by integrating a learned vector field (flow matching).
That field and its flow are exact geometric objects *by construction* — no interpretive step.
Candidate questions no one has asked: the field's fixed points/attractors vs task structure;
how U3's field develops during the film (checkpointed trajectories are banked); whether the
VL-co-training (U3c) shapes the field differently. This is the one place "represent the network
geometrically" is free.

## 6. Standing connections to open program threads

- The **deadlocked core** (ERLANGEN H_repelled, pending the q/k split): the shape view predicts
  the deadlock is a *boundary phenomenon* — batches on opposite sides of a shape boundary pull
  the reading rule opposite ways. A splat-level look at what straddles the core directions is a
  natural mechanism probe.
- **Present-but-unread** (TESSERA R6, FIX-scoped): shape-diffing is the geometric formulation.
- **Compute-saving projector** (the DOME-adjacent idea, spec pending): the contested subspace
  and the shape boundaries may be the same object seen in weight vs activation space.
- **CORE-PROVENANCE** (still open, 4 misses): unchanged priority; runs before any of this.

## 7. Occupied vs open (cite-verify all before use)

Occupied: concept manifolds in single models (Goodfire BSF, manifold steering; Engels circles;
neural collapse; TDA layerwise simplification; DOME's nuisance subspace). Open: the twin-null as
standard discipline · behavior-certified shape extraction · lineage/fine-tune shape-diffing ·
VLA-scale streams · the Borges-number census across representation views · the action-expert
flow-field geometry.
