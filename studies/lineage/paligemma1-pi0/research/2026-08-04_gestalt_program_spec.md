# GESTALT — program pre-registration: certified shapes, the lineage shape-diff, and the flow field

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **The question.** Our toolkit is order-2 (spans, covariances — every such tool silently models a
> representation as an ellipsoid). The seed document (`2026-08-04_geometry_program_seed.md`)
> collects the evidence that the phenomena we keep hitting are shape-phenomena (cliffs = boundary
> crossings; the LATABLATE shift; the order-2 instrument graveyard vs the interactional survivors)
> and the literature that shapes are real (circular features used causally; simplex collapse;
> Goodfire's 2–4D concept blocks). GESTALT is the seed made falsifiable: (1) certify whether our
> streams contain **shape content beyond the second moment** at all; (2) if yes, run the
> unclaimed experiment — **shape-diffing across the fine-tuning lineage**; (3) map the one exact
> geometric object in the fleet, **π0's flow-matching vector field**, which is geometry by
> construction and independent of (1). Every claim in this program must beat its
> **moment-matched Gaussian twin** — the program's spine and its honest exit.

## 0. Status, provenance, and the executor's mandate

### 0.1 THE EXECUTOR'S SUCCESS METRIC (read first; this governs your run)

**The research outcome belongs to the research director. Your success is measured by exactly one
thing: the absence of bugs, wrong assumptions, and mistakes.** Every scientific outcome — shape
everywhere, shape nowhere, atlases identical, atlases unrecognizable, every hypothesis dead — is
a **win** if and only if it is *true*: measured by a validated instrument, against a null that
could have fired, with every number traceable to its artifact. You are not the advocate of any
hypothesis, including the program's founding intuition; H_no-shape ("the twin explains
everything") is a first-class, fully successful deliverable. Attach your professional pride to:
gates that ran, controls that could fail, per-cell provenance, disclosed deviations, retractions
made the moment an artifact disagrees with prose. The failure modes that count against you are
never null results — they are: a number in a doc that matches no artifact; a null that cannot
fail; a claim wider than its measurement; a silent deviation; an uncommitted code path behind a
reported result. (Every one of these has occurred in this program's history and was caught by
critics; the standing per-program defect ledger is your model — the previous executor's
"27 catalogued defects, zero wrong measurements" is the bar.) **Truth is the biggest win we can
ask for; you are its custodian, not its author.**

### 0.2 Mechanics

- **Type:** program pre-registration (confirmatory where sealed; census/discovery where marked).
  **NOT YET FROZEN.**
- **Governance (inherited from the CORE-PROVENANCE addendum §5, all three clauses):** the
  authoritative spec copy lives in the executor worktree (`../ntm-frozen-gemma-gestalt`, branch
  `science/gestalt` from current `main`); freeze **sha-compares** executor copy vs director copy
  and HALTS on mismatch; every dispatched question carries a **`claimed-by`** marker (one
  question, one execution owner — verify-and-cross-reference, never re-run a claimed question);
  every probe family **enumerates coverage** against the UNITS table at freeze (measured /
  impossible / VOID-expected / pending — no silently absent cells).
- **Parents (verdicts only; recompute everything):** the seed doc (ideas, not results) ·
  TESSERA R6 as FIX-scoped (π0 features present-but-largely-unread; LOST real vs the sibling
  band; erasure wording scope-capped — the source of Arm 2's sealed prediction) · LACUNA
  (ladder shell + battery + manifests + Δ_perception) · GRAIN/REGRAIN (`grain_bsf.py`; the
  b_dec lesson; em-calibrated behavioral gates) · ERLANGEN (the order-2 graveyard; grammar-arm
  compression ratio ≈ 1.0 = the first Borges number; the crosscoder identity-band lesson: a
  null that cannot fail certifies nothing) · FLENS/N4 (gate on behavior, never
  variance-explained) · U3/U3c film checkpoints + `lacuna_units` (banked) · Goodfire BSF /
  Engels circles / neural collapse / TDA (**cite-verify each at claim level before any doc
  references them as support**).
- **House rules verbatim:** baseline discipline (digit-exact ppl anchors, recompute-never-quote);
  generation firewall; eager attention; no-Modal; quota defaults (g6e.2xlarge; CPU 2xlarge);
  `HF_HUB_DISABLE_XET=1`; base-matrix-class controls on any spectral statistic; flags computed
  last; **critic pass (different model) mandatory before DONE, S3 read access verified BEFORE
  dispatch** (`AWS_PROFILE=fuelos`); registries and verdict memory only after the critic fold.
- **Compute cap: 120 GPU-h.** Arms are cheap by design; §12 cut order.

## 1. Hypotheses + falsification (each can lose; registered priors stated)

### 1.1 The spine rule (applies to every arm)

**Shape content := structure that survives conditioning on the first two moments.** Every shape
statistic is computed twice: on the real activations, and on a **moment-matched Gaussian twin**
(same mean, same covariance, same sample count, same pipeline, fresh RNG per seed). A claim
exists only where real beats twin with seed-stable CIs. The twin is the achievable null; "the
twin explains everything" is the program's pre-registered honest exit, not a failure.

### 1.2 Arm S — does the stream have certified shape content? (the program MDE)

| id | hypothesis | killed by |
|---|---|---|
| **H_shape** | at matched behavioral fidelity, the real stream needs a larger/better-arranged splat budget than its twin (K_real > K_twin), or at matched K the real fit preserves behavior better | the K-vs-fidelity curves of real and twin are indistinguishable (CI overlap at every K) |
| **H_no-shape** | order-2 suffices on this stream; the twin matches | real−twin separation beyond the seed band at any K |

Registered prior: **abstained** (the founding intuition is the director's; the executor holds
neither side). H_no-shape terminates Arms S/D as "order-2 suffices, program closed with a
certified negative" — Arm F proceeds regardless (it does not depend on splats).

### 1.3 Arm D — the lineage shape-diff (runs only if H_shape)

| id | hypothesis | killed by |
|---|---|---|
| **H_shape-preserved (π0)** | π0's atlas largely matches PG1's (splat survival high) while its behavior floors — the geometric form of present-but-unread; **sealed prediction: survival HIGH** (from TESSERA R6/FIX) | π0 splat survival at/below the twin-derived floor (shape destroyed → the storage-loss reading returns, and R6's scope-cap gets geometric support in the other direction) |
| **H_shape-graded (π0.5)** | π0.5's atlas sits between PG1's and π0's, tracking its faculty-selective retention | π0.5 indistinguishable from π0, or from PG1 (no gradation) |
| **H_boundary-cliffs** (exploratory rider) | behavioral cliff items sit near splat-atlas gaps (low-density boundaries) | cliff items uniformly distributed over the atlas |

### 1.4 Arm F — the flow field (independent of Arms S/D; π0's exact geometric object)

| id | hypothesis | killed by |
|---|---|---|
| **H_field-develops** | U3c's action-expert field differs from U3's beyond the seed-pair null at matched training step (the co-training recipe shapes the field) | field-diff(U3c−U3) inside the seed band |
| **H_field-compressible** | a behavior-certified low-complexity surrogate of π0's field exists (Borges ratio ≪ 1 on the field view) | no surrogate meets the behavioral fidelity gate at any tested budget (ratio ≈ 1 — reported as the field's Borges number, a result either way) |

## 2. Estimands (population · contrast · variable · intercurrent · summary · instrument)

**Arm S (MDE).** *Population:* PG1 residual-stream activations at L9 and L14 (the crosscoder
sites, for cross-reference), harvested under the LACUNA shell on the frozen **discovery-half**
manifests (confirmation halves stay unseen by any fitted object); n ≥ 10⁶ token-vectors per
site. *Contrast:* mixture-of-low-rank-Gaussians fits ("splats": K components, rank r frozen at
dry-run on synthetic data BEFORE any real fit, full-rank diagonal floor per component) vs the
identical fit on the moment-matched twin. *Variable:* the K-vs-fidelity curve, where fidelity =
battery score under **splat-swap** (replace h with its deterministic mixture reconstruction —
posterior-weighted component projection, rule frozen in the module docstring — mid-forward at
the fitted site; item-paired CI vs the unswapped forward). *Intercurrent:* EM divergence → one
retry at halved step, then that K is VOID; a component collapsing to zero weight → recorded,
not resampled. *Summary:* real-vs-twin curve separation with seed-pair (≥2) bands.
*Instrument:* NEW `gestalt_splat.py` (pure core, weight-free-testable) + the LACUNA shell
patch-hook (REUSED pattern); positive controls §5.

**Arm D.** *Population:* atlases (the Arm-S winning K, refit per model) for {PG1, π0-reshell,
π0.5-reshell, ft-max, ft-min} at both sites, same items, same shell. *Contrast:* splat
correspondence across model pairs (assignment by transport cost between component
means/subspaces, rule frozen pre-data); per-splat survival / moved / merged / died labels.
*Variable/summary:* survival fractions with twin-derived floors (the twin of the DIFF: two
independent fits on split-halves of the SAME model define the correspondence noise band — the
identity-pair lesson applied here: the null must have nonzero width). *Sealed predictions*
(written before any Arm-D fit): π0 survival HIGH, π0.5 intermediate, committed with hashes.
*Intercurrent:* a model whose forward fails its validity gate (ppl anchor + Δ_perception where
mm) → its atlas cells VOID, never interpreted. *Instrument:* Arm-S fitter + NEW correspondence
module.

**Arm F.** *Population:* π0's (and U3/U3c film checkpoints') action-expert vector field
evaluated on a frozen probe set: (observation-embedding, noised-action, t) triples drawn from
banked LIBERO episodes (manifest hashed; same probes for every checkpoint). *Contrast:*
(F1) field difference U3c vs U3 at matched step vs the seed-pair band; (F2) behavior-certified
surrogate: fit low-complexity approximations (rank/spline budget ladder) to the field, fidelity
= closed-loop-free proxy first (field MSE quantiles) then the **behavioral gate**: swap the
surrogate field into the policy for action generation on the frozen probe episodes; success =
action distribution within frozen tolerance (rule set at dry-run on a self-swap positive
control). *Summary:* field-diff CIs; the field's Borges ratio (surrogate size ÷ expert size at
gate-passing fidelity). *Intercurrent:* checkpoint load failure → that point VOID.
*Instrument:* `ctrliface_lerobot` + `lacuna_units` (REUSED) + NEW `gestalt_field.py` probe/swap
module. **Coverage note (§0 rule):** π0.5's field is enumerated `impossible` for F1 (no film;
no matched counterpart) and `measured` for the census; the coverage table at freeze lists every
(unit × view) cell.

## 3. Design — MDE, ordering, independence

**Program MDE = Arm S at one site (~8 GPU-h).** One plot — K-vs-fidelity, real vs twin, 2 seeds
— decides whether certified shape content exists. Registered branches: H_shape → Arms D + S-site-2;
H_no-shape → Arms S/D close with the certified negative; **Arm F runs in either branch** (its
object is exact geometry, not statistical shape). Order: offline gate → MDE → {D ∥ F} → riders →
aggregate → critic → registries. The boundary-cliffs rider and the deadlock-boundary rider
(§6 census) are exploratory and never gate anything.

## 4. Data & units

Frozen manifests: LACUNA item manifests (discovery halves for all fitting; confirmation halves
only for final frozen scoring of Arm-D labels), banked activation shards where reusable
(sha-asserted), LIBERO episode manifest for Arm F probes. Checkpoints: the map's bindings
(REUSED); U3/U3c films (banked, sha-asserted); re-shells via `lacuna_shell` with their validity
gates. New artifacts: splat atlases (component means/bases/weights, content-hashed), twin
specifications (mean/cov hashes + RNG seeds), correspondence tables, field probe banks, all with
per-cell provenance.

## 5. Controls (each with its FAILURE signature)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 planted-shape recovery: synthetic streams with a planted circle, two-cluster split, and a curved 2-manifold — the fitter must recover each (component arrangement test), and the SAME plants fitted on their twins must NOT appear | Arm S instrument | plant missed, or twin "recovers" a plant → fitter VOID |
| P2 twin-identity: fitting the twin itself must reproduce twin-baseline curves within seed bands | the null's own health | twin fits drift → twin generator bug, halt |
| P3 splat-swap self-test: swapping reconstructions fitted at K→∞ proxy (high K) must preserve behavior on the fitted model | the swap hook | behavior moves under a near-perfect fit → hook bug, halt |
| P4 split-half correspondence band (Arm D): two fits of the SAME model define the diff-noise floor — **must have nonzero width** | Arm D labels | zero-width band → the identity-band failure mode; Arm D VOID until rebuilt |
| P5 field self-swap (Arm F): swapping π0's own field reproduces π0's actions exactly | Arm F gate | non-zero delta → probe/swap bug, halt |
| P6 sealed predictions committed with hashes before any Arm-D fit | blind discipline | prediction file postdates any atlas artifact → those predictions carry no weight, disclosed |
| seeds ≥ 2 on every stochastic fit; item-paired CIs on every behavioral number | all | sign/band flips → unstable, no verdict |

## 6. Census riders (exploratory, labeled, never confirmatory)

Region-census statistics (view #1's measurable shadow: activation-pattern entropy at the fitted
sites); the deadlock-boundary probe (do items with opposing core-gradient signs occupy different
splat components — connects GESTALT to the ERLANGEN H_repelled thread; priced, run only if Arm S
lands H_shape and budget remains); per-view Borges-number table (splats, field, plus the banked
grammar ratio) — assembled into the seed doc's census format at closeout.

## 7. SAP

Families (BH q=0.05, m disclosed): **F-shape** {S twin-separation (site 1), S twin-separation
(site 2, if run), D π0-survival vs sealed prediction, D π0.5-gradation, F1 field-diff} m ≤ 5,
members VOID-adjusted with disclosure. F2's Borges ratio and all riders are census (no BH).
Headline numbers: confirmation-half scores for Arm D labels; discovery-half fitting throughout.
CIs by item-pairing and seed-pairing; no pooling across sites without sign agreement.

## 8. Threats

| threat | bound |
|---|---|
| splat fidelity gate too lax/strict makes H_shape unfalsifiable one way | gate calibrated on P3's self-test + the twin's own curve — both sides anchored before real data |
| EM/mixture instability masquerades as shape | seeds ≥ 2, P2, divergence → VOID not resample |
| the twin under-specifies the null (shape in the mean/cov themselves) | the twin matches EXACTLY the two moments; anything beyond is the claim — that is the definition, stated |
| re-shell OOD contaminates π0's atlas | forward validity gates inherited (ppl anchor, Δ_perception); VOID rows never interpreted |
| correspondence rule shapes the diff | rule frozen pre-data; P4 nonzero-width noise band; transport-cost ties reported unbroken |
| field surrogate fidelity proxy ≠ closed-loop truth | two-stage gate (proxy then behavioral swap); closed-loop full eval priced as a census rider only |
| literature-support claims lean on unverified papers | every named paper carries a cite-verify flag; none is load-bearing for any frozen rule |
| executor outcome-attachment (the §0.1 risk, made explicit) | registered priors are abstained where genuinely open; H_no-shape is a first-class exit; the defect ledger is the executor's scoreboard |

## 9. Runbook (autonomous; strict order)

1. Worktree + sync + **sha-compare freeze** + coverage enumeration + `claimed-by` markers.
2. Offline gate (weight-free): splat fitter on tiny planted tensors (P1 logic), twin generator
   determinism, swap-hook algebra, correspondence assignment on synthetic atlases, field-probe
   bookkeeping — each replaying a known event; `py_compile` everything.
3. P1–P3 on synthetic + smoke slices. 4. **MDE** (journal the abstained prior + branch rules
   before unblinding). 5. Branch per §3; P6 seals before any Arm-D fit; P4/P5 before their arms'
   real data. 6. Riders if funded. 7. Aggregate → MAP cells (verdict + pointer, never numbers)
   → figures (complete-sweep rule: every K, every checkpoint, every pair plotted; twin curves
   always overlaid). 8. **Critic pass** (different model; S3 access verified first) → fold/rebut
   → regenerate downstream artifacts → registries + verdict memory.
   Pivots: any instrument VOID → its arm terminates as VOID (cells recorded, §0.1 applies — a
   VOIDed arm executed cleanly is a success); pool dry → house fallback ladder; never idle.

## 10. Prediction grid (filled at unblind, whatever lands)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | S: real-vs-twin K-curve separation (site 1) | H_shape / H_no-shape | | |
| 2 | S: site 2 replication | same / split | | |
| 3 | D: π0 splat survival vs sealed HIGH prediction | preserved / destroyed / VOID | | |
| 4 | D: π0.5 gradation | graded / not | | |
| 5 | F1: U3c−U3 field diff vs seed band | develops / inside band | | |
| 6 | F2: field Borges ratio | ≪1 / ≈1 (both results) | | |
| 7 | riders (boundary-cliffs; deadlock-boundary) | exploratory notes | | |
| 8 | gates + VOIDs fired | enumerated | | |
| 9 | defect ledger count + classes (the executor's scoreboard) | reported | | |

## 11. Reuse ledger (verify at freeze on `science/gestalt`)

REUSED: `lacuna_{core,shell,units}` + battery + manifests + validity gates · patch-hook patterns
(LATLOC/ERLANGEN interventions) · `ctrliface_lerobot` + film checkpoints + LIBERO manifests ·
`grain_bsf.py` (adjacent instrument, its b_dec and gate lessons bind) · twin-null discipline
(house). NEW (each weight-free-testable in isolation): `gestalt_splat.py` (mixture fitter +
deterministic reconstruction rule) · twin generator · splat-swap hook · correspondence module ·
`gestalt_field.py` (probe + surrogate + swap). Verified absent at this writing; re-verify at
freeze.

## 12. Budget + cut order

MDE ≈ 8 GPU-h · S site-2 ≈ 6 · D ≈ 35 (5 models × 2 sites atlases + swaps + diffs) · F ≈ 30
(probe banks across checkpoints + surrogate ladder + behavioral swaps) · riders ≤ 12 ·
**cap 120 GPU-h.** Cut order: riders → D's ft-max/ft-min units (lineage trio is contractual) →
F's surrogate ladder density. The MDE and the twin machinery are never cut.

## 13. Self-audit vs the 13 principles

1 opposite-prediction tables; H_no-shape is a full member, not a strawman · 2 abstained priors
registered; sealed Arm-D predictions hashed pre-fit; frozen reconstruction/correspondence rules ·
3 the twin is the achievable null and P1 proves it can fail in BOTH directions; P4 mandates
nonzero width · 4 six-attribute estimands; instrument identity + frozen rules in module
docstrings · 5 discovery-half fitting, confirmation-half scoring · 6 atlases/probes/twins all
hashed artifacts; MAP cells are pointers · 7 splat-swap and field-swap are interventions;
riders labeled census · 8 §8 including the executor-attachment threat · 9 critic mandatory with
access pre-verified; §0.1 makes process-truth the executor's only scoreboard · 10 VOID and
H_no-shape are reportable terminal states · 11 the MDE is one plot; the exact-geometry arm is
independent of the speculative one · 12 P1–P5 preflights; offline gate replays known events ·
13 ledger explicit; every NEW module weight-free-testable; governance clauses inherited.
