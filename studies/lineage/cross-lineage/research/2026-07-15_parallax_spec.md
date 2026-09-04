# PARALLAX — a paired, two-parent study of how multimodal models inherit, fuse, and specialize

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Design frozen as `parallax-design-v1` after offline audit.** One dedicated Vast.ai H100-80GB, run sequentially. This
program studies two related but firewalled lineages:

```
SigLIP-So400m + Gemma-1-2B  -> PaliGemma-1 -> pi0 -> pi0.5
       |             |
       | shared or coordinate-compatible vision parent (Gate G0 decides)
       |
SigLIP-So400m + Gemma-2-2B  -> PaliGemma-2-pt -> PaliGemma-2-mix
```

The central object is not only the language-model fine-tune. Each PaliGemma checkpoint is the result
of a **two-parent fusion**: a vision encoder and a language model are joined through a learned
connector and trained into a cross-modal system. The later checkpoints then specialize that fused
system in different ways. PARALLAX asks what is inherited from each parent, what is created only by
fusion, what later specialization preserves, and which of our measured laws survive a generation
change.

This is not a symmetry exercise and not an attempt to make every old result replicate. It creates a
new, matched population in both lineages, measures it in a common dimensionless language, and lets
the common structure and the boundaries emerge.

---

## 0. Status, scope, and binding truth rules

- **Status:** authored 2026-07-15; design-stage pre-registration; **not yet design-frozen and not
  authorized to read confirmation data**. Freeze is staged as defined in section 0.2.
- **Proposed branch/worktree:** `science/parallax`, made from the then-current integrated science
  tip. It must not share a worktree with the active STENCIL run.
- **Compute:** exactly one dedicated H100-80GB on Vast.ai. No `pg`, Modal, AWS training fleet, or
  other research GPU. CPU-side manifest building and analysis may run locally, but every GPU result
  in this program comes from the one recorded device.
- **Models:** public frozen checkpoints only. Revisions are resolved and content-hashed at Gate G0;
  names in this document are repo identifiers, never substitutes for revision hashes.
- **STENCIL firewall:** STENCIL is an independent PG1 intervention study already in progress. Its
  confirmation data may not choose PARALLAX tasks, thresholds, ranks, or operator settings. If it
  lands before PARALLAX freezes, its result is an external comparison row; if it lands later,
  PARALLAX has no dependency on it.
- **Generation firewall:** language weights, hidden vectors, and learned features are compared
  directly only within a lineage. Across Gemma generations we compare dimensionless spectra,
  normalized curves, causal verdicts, and effect sizes. The sole possible coordinate bridge is the
  SigLIP vision tower, and even that bridge is enabled only if Gate G0 proves identical architecture,
  token geometry, and a common public-parent coordinate system.
- **No favored landing:** each study has several pre-written worlds. “Same law,” “same direction but
  different magnitude,” “different law,” “task-conditional,” and “instrument void” are distinct
  outcomes. None is renamed after seeing the answer.
- **Claims are local to their evidence:** an instrument failure is `VOID`, never a refutation; an
  analogous result is not a replication; a raw-rank match is not a scaling law.
- **Expensive-to-recreate artifacts are banked before interpretation.** Figures and prose are
  reproducible views of the bank, not the bank itself.

### 0.1 Why this program is scientifically discriminating

The two lineages vary three things at once in the historical record: Gemma generation, fusion
training, and later specialization. That history gave us depth but not a clean comparison. PARALLAX
adds the missing controls:

1. the same task grammar and behavioral views in both PaliGemma generations;
2. lineage-native sensitivity operators certified against the same mathematical identities;
3. identical fine-tuning recipes and log-spaced training snapshots;
4. two-parent tower interventions, including the common-SigLIP natural experiment if G0 permits it;
5. within-lineage causal surgery and cross-lineage comparison only after normalization;
6. a matched access/recovery surface that separates content, readout, and general text use.

This makes it possible to discover a universal law, a generation boundary, a stage boundary, or a
task-dependent family without changing the experiment after the fact.

### 0.2 Staged freeze mechanics and gate checklist

There are three distinct freezes; conflating them would let hardware debugging contaminate the
science.

1. **Design freeze — `parallax-design-v1`, before the H100 rental.** Freezes the questions, candidate
   order, data splits/hashes, measurement definitions, outcome branches, MDEs, big-run law, and
   72-hour schedule. Offline G5/G6 and all weight-free tests must be green. No GPU science starts
   without it.
2. **Arm freeze — `parallax-freeze-<arm>-<UTC>`, after discovery/range calibration but before that
   arm's first confirmation item is read.** Freezes the promoted cells permitted by the registered
   range rule, numeric calibration fields, exclusions, predictions, analysis code hash, and
   adjudicator. Mechanical fixes are allowed only before this tag and are journaled. After it, a
   wiring failure yields repair under a new version with the old arm formally VOID; no silent rerun.
3. **Integrated release — `parallax-v1`.** Created only after completed arms, VOIDs, audit, and
   artifact hashes are assembled. It is a provenance release, not retroactive preregistration.

Discovery and pilots may never support a headline. Confirmation paths are unreadable until their
arm tag exists. The following gates determine whether an arm may freeze and run:

| Gate | Required evidence | Failure response |
|---|---|---|
| **G0 genealogy** | resolved checkpoint SHAs; architecture manifests; vision-parent repo and patch geometry; parent/fused tensor-key maps; honest `exact`, `coordinate-compatible`, or `unproven` provenance label per edge | do not call a displacement a training update; disable direct vision-vector comparison if coordinates differ |
| **G1 forward parity** | eager, `use_cache=False` scoring anchors for every checkpoint; identity hooks; token/image counts; blank-image and real-image paths; π wrapper parity | fix wiring; no scientific run before green |
| **G2 operator** | KL-quadratic, PSD, symmetry, epsilon-stability, split-half, and PG1 replay gates in section 4 | operator-dependent studies `VOID`; behavioral and tower studies continue |
| **G3 task range** | at least one promoted task in each required mechanism class for both fused bases, using only discovery items/seeds | replace from the frozen candidate order; if a class has no shared range, report that class boundary |
| **G4 surgery** | identity reconstruction, exact subspace containment, matched norm/rank, random and shuffle controls, full-model key audit | fix or void the affected surgery family |
| **G5 storage** | local NVMe capacity, durable remote target, checksum round-trip, atomic upload, restart test, disk-pressure alarm | do not rent or start the H100 |
| **G6 adjudicator** | synthetic fixtures exercise every verdict and every VOID branch | fix before design/arm freeze as applicable |

### 0.3 The no-big-run law

A **big run** is any stage expected to consume more than 6 H100-hours, produce more than 100 GB, or
launch more than 8 training/intervention cells. It is mechanically forbidden unless a signed,
content-hashed `launch_packet.json` exists and every field below is green:

1. **Question:** one estimand, its strongest rival explanation, all outcome branches, and the exact
   claim scope are written.
2. **Range:** the positive control moves, the null stays in its band, the readout is not at floor or
   ceiling, and the intended treatment arms differ on the manipulated quantity.
3. **Confounds:** the arm-specific checklist in section 11.1 is complete; unresolved confounds either
   block launch or narrow the estimand before launch.
4. **Mechanics:** weight-free unit tests, planted fixtures, identity reconstruction, and one real
   forward smoke pass.
5. **One-cell rehearsal:** one complete representative cell has run end-to-end, including training,
   evaluation, artifact upload, adjudication, figure stub, interruption/resume, and remote restore.
6. **Numerics:** dtype, attention path, cache behavior, optimizer update floor, NaN/overflow checks,
   and deterministic seed replay are verified on the actual H100.
7. **Resources:** measured—not guessed—GPU-hours/cell, peak memory, bytes/cell, upload rate, projected
   total, 30% contingency, and disk headroom are recorded.
8. **Analysis:** confirmation paths remain unread; synthetic data exercise every verdict/VOID branch;
   exclusion and multiplicity rules are executable.
9. **Stop rule:** the exact conditions for `PROCEED`, `REDESIGN`, `VOID`, and `ABORT` are machine
   readable. “Promising result” is never a proceed condition.
10. **Review:** the launch packet is included in a stage-level GO/NO-GO report. Absence of an explicit
    `GO` makes the orchestrator refuse the stage.

The threshold applies to cumulative stages as well as individual commands; a grid cannot evade it by
being split into many small jobs. Pilot results are labeled `PILOT` and cannot support a scientific
headline.

### 0.4 Minimum-decisive-experiment rule

Every study first runs the smallest experiment capable of changing the next scientific decision:

- **fusion:** zero-shot native/parent/cross-graft plus one connector-only micro-curve before the 2x2
  training grid;
- **susceptibility:** behavioral directional-range cells, then scalar KL-curvature certification,
  then top-8 Lanczos at one site; no all-site operator map before all three succeed;
- **fine-tuning:** task-range triage, then one fully instrumented anchor fine-tune per lineage, then a
  two-task/two-seed paired mini-population before the broad population;
- **shared write/storage:** one discovery basis and one held-out install before the full task matrix;
- **causal adaptation:** Q-high vs Sigma-high vs random on one task/rank/seed before the full arm set;
- **recovery:** one rank, a three-budget bracket, and intact/scratch controls before the adaptive
  surface;
- **compression:** one weight and one activation budget with uniform/variance/Q/hybrid controls
  before any rate ladder.

Failure of an MDE redirects or voids its descendants. It never triggers a larger diagnostic grid by
default.

---

## 1. The questions

### Q1 — Parentage: what did each parent contribute to PaliGemma?

For each lineage, measure the transition from standalone SigLIP and Gemma into the fused checkpoint
at four surfaces: vision tower, connector, language tower, and end-to-end behavior. Separate:

- **preserved:** the parent component remains causally interchangeable or cheaply realignable;
- **rotated:** information survives but its coordinate readout changes;
- **repurposed:** the component remains competent on its native task but its contribution to the
  fused behavior changes;
- **new-at-fusion:** a computation requires the trained pairing or connector and is absent from both
  parents under matched adaptation;
- **co-adapted:** each component works best only with its own partner.

The especially valuable natural experiment is the vision side. If both generations use the same
coordinate-compatible SigLIP parent, the same vision substrate was trained beside two different
Gemma generations. We can then ask whether the two vision towers move in a shared direction, remain
near the parent, or co-adapt differently to their language partners.

### Q2 — Susceptibility: do the models have the same kind of behavioral geometry?

Measure a lineage-native Fisher/Gauss–Newton susceptibility operator at:

1. late SigLIP residuals before projection;
2. connector output / image-token embeddings;
3. early, middle, and late language residuals;
4. both blank-image language loss and real-image task loss.

Compare normalized spectrum, effective rank, spike gaps, sequence-mode dependence, depth profile,
and its relationship to activation covariance. Do not compare raw eigenvectors across Gemma
generations.

### Q3 — Natural writing: where do controlled fine-tunes put knowledge and skill?

Create a matched population of fine-tunes from both PaliGemma bases across perception, cross-modal
reasoning, stored content, new fact binding, output-interface remapping, and generation style. At
log-spaced checkpoints, measure:

- gradient and update geometry;
- alignment with susceptibility, activation energy, shared-write, and untouched subspaces;
- task gain, collateral change, and access through multiple behavioral views;
- whether a shared task-entry structure exists in each lineage;
- whether the rank/gain curve collapses under a dimensionless coordinate such as cumulative
  susceptibility mass.

### Q4 — Dynamics: does fine-tuning first choose a route and then spread?

Endpoints cannot reveal when structure appears. Track the first optimizer step through convergence.
Ask whether gradients enter sensitive directions before updates do; whether a common write backbone
appears early; whether task-specific structure branches later; whether the susceptibility operator
rotates; and whether forgetting begins at route selection, at update spread, or only after a readout
transition.

### Q5 — Causality: is susceptibility a risk map, a writing affordance, both, or neither?

After range is demonstrated, constrain otherwise matched updates into susceptibility, activation-
energy, shared-write, low-susceptibility, and random subspaces. Read the full task-gain/collateral
frontier and compare at equal task gain and equal update norm. A direction can be dangerous to
perturb without being useful to learn through; those are different estimands.

### Q6 — Access: when behavior disappears, what exactly became expensive?

Evaluate the same semantic items through recognition, answer selection, answer text, free
generation, passage reading, and new-fact recall. Measure recovery as a surface over data, rank, and
training steps, with fair-scratch and intact controls. This separates content loss, readout loss,
general text-interface loss, and increased access price.

### Q7 — Later specialization: what survives after fusion?

Use the same observatory on `PaliGemma-1 -> pi0 -> pi0.5` and `PaliGemma-2-pt ->
PaliGemma-2-mix`, while explicitly retaining their different meanings. Compare which fusion-era
objects persist, rotate, or become inaccessible. π additionally receives its own robot-control
readout; PG2-mix receives its native multimodal task battery. These are stage studies, not matched
fine-tunes.

---

## 2. Outcome worlds — the program learns something in every branch

| World | Observable pattern | Scientific meaning |
|---|---|---|
| **shared normalized law** | sealed tasks in both lineages collapse under the same dimensionless coordinate; lineage interaction is inside its equivalence band | architecture changes the units, not the mechanism |
| **same ordering, different scale** | effects have the same sign/order but a clear lineage interaction or different curve parameter | a conserved mechanism with generation-specific gain |
| **fusion-stage law** | both PaliGemmas agree, later endpoints depart | the law belongs to multimodal fusion, not fine-tuning in general |
| **generation boundary** | matched fused-base experiments land in different branches with valid instruments and range | Gemma generation changes the mechanism |
| **task-family law** | within-lineage effects cluster by perception/content/interface rather than lineage | “fine-tuning” was too coarse a category |
| **co-adapted fusion** | native tower pairs outperform cross-grafts; connector-only repair is incomplete | fusion creates partner-specific computation |
| **portable vision inheritance** | base or cross-lineage SigLIP towers are interchangeable after a small connector repair | vision computation is broadly inherited and the connector absorbs pairing |
| **risk-only susceptibility** | Q predicts matched-size damage, but Q-constrained learning is not more efficient | the map diagnoses fragility but does not prescribe learning |
| **affordance-and-risk** | Q predicts damage and supplies the best iso-gain adaptation frontier | the same directions are both leverage points and liabilities |
| **operator boundary** | numerical gates fail on one lineage/site despite the alternate construction | no geometry claim there; the failure localizes what instrument must change |
| **no shared task range** | a task class cannot produce held-out gain in one lineage under admissible recipes | an interface/capacity boundary, retained as data rather than silently replaced |

No omnibus “PARALLAX succeeded” statistic will combine these worlds. Each question has its own
estimand and adjudication family.

### 2.1 Coverage of the current research spine

PARALLAX does not rerun every historical implementation, but every load-bearing scientific claim is
either tested in both lineages or explicitly scoped out:

| Current claim/tool family | Historical asymmetry | PARALLAX paired test |
|---|---|---|
| vision vs language contribution to fusion | strong PG2 tower assay; no matched PG1 assay | Study B factorial + shared-SigLIP graft |
| representations survive while behavior changes | extensive PG2 geometry/features; limited PG1 counterpart | Study B causal representation atlas + common feature lens |
| raw update geometry is not function | partial cross-generation replication | Study C full update census + functional install/remove |
| install and forgetting are entangled | replicated at a coarse level | Study C/E task-resolved component and subspace surgery |
| matched-size perturbations require a direction-sensitive law | validated PG1; PG2 energy law landed flat and operator was VOID | Study A valid paired operator + frozen perturbation grammar |
| real fine-tunes use sensitive directions | PG1 only | Study C matched fine-tune population |
| skill storage is broad/graded | PG1 only | Study C rank/trace ladders in both |
| shared write and universally untouched space | PG1 only | Study C leave-one-task-out discovery and causal test in both |
| a compact portable skill module does not exist | tested PG1 | Study C cross-task install matrix in both |
| sensitivity-only compression is not useful | scoped PG1 negative | Study E paired quantization/allocation comparison after G2 |
| apparent behavioral deletion may be access/readout loss | deep PG2 evidence; π evidence uses different instruments | Study F matched interface cube and localization |
| recovery price reveals latent construction | both lineages, unmatched protocols | Study F matched rank/data/scratch surface |
| later specialization preserves its deployed interface | π robot result; PG2-mix is a different endpoint | Study F endpoint-native readouts, explicitly analogous only |

Historical nulls whose purpose was only to reject a specific implementation—individual SAE recipes,
failed gauges, or obsolete adapter scaling conventions—are not exhaustively mirrored. Their general
lessons are carried by stronger common controls.

---

## 3. Shared measurement language

Raw ranks, depths, eigenvalues, losses, and accuracies are not comparable across architectures. All
cross-lineage plots and tests use the following coordinates; raw values are always retained beside
them.

| Quantity | Within-lineage raw value | Cross-lineage coordinate |
|---|---|---|
| depth | layer index `l` | `l / (L - 1)` and residual-site role |
| rank | `k` | `k/d` and cumulative operator trace captured |
| operator eigenvalue | `lambda_i` | `lambda_i / mean(lambda)` at that site/loss/mode |
| operator concentration | trace ladder | effective rank, participation ratio, top-trace fractions |
| update size | Frobenius norm | `||delta W|| / ||W_base||` and activation-scaled output norm |
| task gain | score difference | `(score - base) / (reachable_ceiling - base)` |
| collateral change | metric-specific delta | range-normalized signed change plus every component raw |
| recovery | score after relearning | fraction of intact-to-floor range recovered |
| access price | examples/steps to threshold | ratio to the intact or within-lineage reference |
| subspace relation | principal angles | overlap excess over architecture-matched Haar null |
| spectrum relation | raw curve | Wasserstein distance, spectral entropy, spike gap |

Three mathematical objects are computed at every measured residual site:

1. **Susceptibility `Q`:** the pullback Fisher/Gauss–Newton form for the chosen behavioral loss.
2. **Activity `Sigma`:** centered and uncentered activation covariance, both retained and labeled.
3. **Natural write `G`:** covariance of residual-facing gradients/updates across controlled
   fine-tunes.

Their relationships are described by more than top-k overlap:

- normalized commutator `||Q Sigma - Sigma Q||_F / (||Q||_F ||Sigma||_F)`;
- generalized eigenvalues of `Q v = lambda (Sigma + eta I) v`, with `eta` fixed from discovery;
- trace captured by the other object's eigenspaces;
- canonical angles against matched-Haar and spectrum-matched nulls;
- triadic overlap among Q, Sigma, and G;
- curve collapse of installed task gain against cumulative Q mass, G mass, raw rank, and update
  energy.

These quantities let a “same mechanism in different units” result exist without pretending the
hidden spaces are directly alignable.

---

## 4. Study A — certify genealogy and repair the paired operator

### 4.1 Genealogy certificate

For each checkpoint, record:

- repo id, exact revision SHA, model config, tokenizer/processor SHA;
- resolved submodule paths and tensor-key manifests;
- number of vision/language layers, hidden widths, head structure, positional scheme, attention
  implementation, soft-capping, normalization, vocabulary, image patch geometry;
- public parent candidate and provenance evidence;
- for every purported parent edge: `exact-init-proven`, `coordinate-compatible-public-parent`, or
  `init-family-only`.

The last label is binding. In particular, existing evidence says the Gemma-1 edge is init-family,
not byte-identical. Such quantities are called **parent displacements**, not recovered training
updates. The same discipline is applied to SigLIP unless stronger evidence is obtained.

If both vision towers have the same architecture and public-parent coordinates, enable the
**shared-SigLIP bridge**:

- compare `V_pg1 - V_parent` with `V_pg2 - V_parent` layer-by-layer;
- compute cosine, spectrum, shared-subspace, and sign-agreement against layerwise rotation and
  norm-matched random controls;
- cross-graft PG1 and PG2 vision towers after shape and preprocessing parity asserts.

If the gate fails, retain the within-lineage vision analyses and compare verdicts only.

### 4.2 PaliGemma-2-native operator repair

The previous PG2 operator attempt was invalid: its analytic quadratic form and finite-difference
check disagreed by orders of magnitude even in fp32. PARALLAX does not reuse that number. It builds a
second-order object from first-order pieces:

1. inject a residual direction `v` with eager attention and `use_cache=False`;
2. estimate the logit JVP by an epsilon ladder of central differences,
   `Jv = [z(x+eps v)-z(x-eps v)]/(2 eps)`;
3. apply the streaming categorical Fisher, `u = (diag(p)-p p^T) Jv`;
4. compute `J^T u` by an ordinary first-order VJP through the unperturbed forward;
5. average over items and sequence envelopes to obtain a matrix-free `Qv`.

This avoids the fragile double-backward path while preserving the Fisher/GGN estimand. The same
implementation is run on PG1 and compared with the existing SPECTER construction, so the repair is
not accepted merely because it emits plausible PG2 values.

### 4.3 Operator gates

All are required per architecture before a spectrum is interpreted:

- **KL quadratic identity:** for at least 8 registered directions and 3 usable epsilon values,
  `2 KL(p0 || p_eps)/eps^2` agrees with `v^T Q v`; median relative error <= 0.05 and 90th percentile
  <= 0.10 after excluding only predeclared floating-point floor/saturation cells.
- **epsilon stability:** the selected central-difference region has slope approximately two on
  log-KL vs log-epsilon and the JVP changes by <= 5% across adjacent accepted epsilons.
- **PSD:** negative Rayleigh quotients may not exceed the numerical tolerance calibrated on a
  planted PSD toy and identity hooks.
- **bilinear symmetry:** `|u^TQv-v^TQu|` divided by the larger scale is <= 0.03 on 16 pairs.
- **linearity:** `Q(a u+b v)` agrees with `aQu+bQv` within 0.03 relative error.
- **split-half:** promoted spikes reproduce across disjoint item halves and held-out Rayleigh tests.
- **PG1 replay:** operator verdicts and normalized leading spectrum agree with existing PG1 banks
  within a discovery-frozen tolerance. Failure means the new construction is not trusted on PG2.
- **path cross-check:** on a small fp64 cell, compare finite-difference-JVP/VJP, autograd JVP/VJP,
  and direct KL curvature. Disagreement is banked, not averaged away.

The operator is then measured at normalized depths near 0.0, 0.33, 0.67, and 0.92, plus late vision
and connector-output sites, for blank-image language and real-image task losses. A dense all-layer
trace profile is cheaper and complements the detailed spectra.

**Validity is site x loss x sequence-mode local.** A green early-language/blank-image operator does
not credential a connector/task operator, and one failed site does not void all others. Each cell
gets its own gate label. Full Lanczos follows this ladder: scalar quadratic checks -> 8-direction
bilinear block -> top-8 spectrum -> split-half replay -> only then top-32/all-site mapping.

### 4.4 Matched perturbation grammar

After G2, run the identical dimensionless perturbation grammar in both fused bases at vision,
connector, and language sites:

- coherent field, token-wise white field, low/high sequence-frequency fields;
- Gaussian, spectrum-matched rotation, sign/permutation, quantization residual, and adversarial
  operator-spike directions;
- amplitude ladder expressed as a fraction of site activation RMS;
- matched per-token energy and construction-specific random bands;
- blank-image language and real-image task readouts.

For every cell, compare energy-only, measured-Q, Q+nonlinear amplitude, and task-conditional
predictors on sealed constructions. This directly rematches the PG1 two-regime law against PG2 with
a valid instrument. “Flat on PG2” remains a live result: it would mean the architecture changed the
field geometry, not that the original invalid operator had refuted it.

The carrier hunt is also paired: test whether coherent-damage variation is ordered by energy in the
top stable spike space, by total Q, by activation covariance, or by none. Candidate ranking and the
sealed perturbation draws are frozen separately.

The first behavioral MDE precedes the expensive operator map: at one early-language site, calibrate
an unsaturated amplitude on discovery items, then run coherent vs white vs rotated controls at
matched per-token energy on sealed items in each lineage. If no construction-separated damage range
exists, the directional prediction arm at that site is `NO-RANGE`; an operator spectrum may still be
measured as instrumentation science, but it cannot justify a large predictive battery there.

### 4.5 Primary readouts from Study A

- two-parent genealogy map with provenance strength;
- shared-SigLIP displacement similarity and cross-graft compatibility, if enabled;
- Q spectrum, spikes, bulk, effective rank, and Q–Sigma relation by site/mode/loss;
- perturbation damage surfaces and energy-vs-Q sealed predictive comparison;
- coherent-damage carrier identity or a named “none of the registered candidates” branch;
- a replication scoreboard with four labels: `equivalent`, `same-order-different-scale`,
  `lands-elsewhere`, `VOID`;
- a complete numerical diagnostic bank even if PG2 remains VOID.

---

## 5. Study B — the two-parent fusion experiment

### 5.1 Factorial tower assay within each lineage

At each generation define `V0` = public SigLIP parent, `V1` = PaliGemma vision tower, `L0` = Gemma
parent, and `L1` = PaliGemma language tower. Run the full 2x2 pairing:

**Exact component boundary.** Every cell is built inside the same generation's PaliGemma shell.
`V0/V1` replaces only the resolved vision-tower tensor keys. `L0/L1` replaces only the
shape-compatible Gemma decoder blocks and their internal norms under a frozen key map; the
PaliGemma image-token embedding, vocabulary extension, LM head, processor, prefix-LM mask, and shell
remain fixed. The connector is either freshly initialized under the registered envelope or the
explicit native-connector control. Therefore the factorial estimates the contribution of tower
states **under the PaliGemma interface**, not the behavior of two standalone parents. Any base-Gemma
key that cannot be mapped one-to-one is listed and held fixed rather than silently approximated.

| Cell | Vision | Language | Question |
|---|---|---|---|
| `00` | V0 | L0 | what can the two parents do under the transfer recipe? |
| `10` | V1 | L0 | what did vision-side fusion training contribute? |
| `01` | V0 | L1 | what did language-side fusion training contribute? |
| `11` | V1 | L1 | native fused towers / ceiling |

Run two registered adaptation envelopes:

1. **connector-only:** freshly initialized connector, both towers frozen;
2. **connector + fixed LM LoRA:** identical target modules, normalized rank fraction, optimizer,
   data order, and stopping rule.

Connector-only is the primary parentage assay. Connector+LoRA is a recoverability envelope and may
not overturn it: a sufficiently expressive LM adapter can learn around a defective vision tower.
All four cells receive the same connector initialization per seed, parameter count, examples,
updates, stopping rule, and output-token budget. The factorial is reported separately per recipe;
the interaction is recipe-conditional.

The estimands are the main effects of V1 and L1 and their interaction on held-out task gain,
sample efficiency, and final ceiling. The interaction is the direct measurement of fusion synergy:
whether the trained parts provide more together than the sum of their isolated contributions.

Native-connector `11` and identity-reconstructed `11` are positive controls. Scrambled image-token
pairing and random connector are negative controls. Every cell banks its full learning trajectory;
endpoint-only comparisons are insufficient.

### 5.2 Shared-SigLIP cross-graft

If G0 enables it, run this compatibility matrix before and after a small connector-only repair:

| Host shell | parent SigLIP | PG1 vision | PG2 vision | shuffled image features |
|---|---:|---:|---:|---:|
| PG1 connector + LM | yes | native | cross-graft | null |
| PG2 connector + LM | yes | cross-graft | native | null |

Readouts:

- zero-shot retained fraction relative to the native host;
- examples and steps needed for connector-only recovery;
- connector-output CKA/CCA and image-token geometry;
- downstream task and collateral language metrics;
- item-level agreement: do the towers fail on the same images?

Possible worlds are portable vision inheritance, connector-remappable rotation, and genuinely
partner-specific co-adaptation. A raw zero-shot graft failure alone cannot distinguish the latter
two; the connector-only recovery leg is mandatory.

The connector-repair curve includes two capacity controls: an orthogonally rotated native vision
output (information preserved, coordinates broken) and a shuffled/wrong-image output (information
destroyed). Recovery no better than the rotation control means “remappable coordinates”; recovery
toward the wrong-image control supports genuine donor insufficiency. Connector capacity, early
stopping, and data are identical across donors. Direct weight-displacement similarity remains
descriptive because neuron permutation/gauge can hide functional correspondence; activation and
graft results carry the parentage claim.

### 5.3 Representation and causal atlas of the fusion jump

On a fixed, content-hashed probe panel, capture paired activations for parent and fused components:

- every vision block output on a stratified image subset;
- pre- and post-connector image tokens;
- early/mid/late LM residuals under blank image, correct image, and wrong-image controls;
- attention summaries, MLP outputs, RMSNorm inputs, and top-k logits/candidate logits.

Compute geometry preservation, linear predictability, Procrustes residual, neighborhood retention,
and probe transfer. A representation metric can only support a parentage label if its corresponding
tower swap or activation replacement has causal range. This preserves the program's existing lesson
that geometric similarity and behavioral necessity are distinct.

### 5.4 Common feature lens — secondary, never load-bearing by itself

The dense activation bank permits one common feature analysis in both lineages. Train the same
capacity-controlled dictionary/crosscoder family separately within each lineage and evaluate on
held-out activations with reconstruction, sparsity, feature matching stability, and behavioral
patch fidelity. Compare only dimensionless statistics and verdicts across generations.

The lens may label candidate features as retained, reweighted, or emergent only when:

- the label is stable across dictionary seeds and capacity-matched PCA/random baselines;
- reconstruction is adequate on the held-out split;
- an activation replacement or feature intervention changes the named behavior beyond its matched
  null.

Otherwise it is reported as a descriptive lens. This adds a PG1 counterpart to the historical PG2
feature work without allowing dictionary non-identifiability to control the main story.

---

## 6. Study C — a matched fine-tuning observatory in both fused bases

### 6.1 Task grammar

Tasks are chosen for mechanism coverage, not benchmark prestige. The frozen candidate order contains
two candidates in each class so range failures do not invite ad hoc replacement:

| Class | Candidate A | Candidate B | What it isolates |
|---|---|---|---|
| visual recognition | balanced object/category classification | fine-grained visual category | perception and label readout |
| visual relation | RefCOCO-style spatial selection | CLEVR-style relation/comparison | cross-modal routing/composition |
| OCR / grounded reading | short TextVQA subset | rendered synthetic text QA | visual token-to-text binding |
| passage reading | answer present in supplied passage | compositional passage query | general text use without stored facts |
| stored content | answer-text MMLU/cloze | curated common-fact cloze | existing content access |
| new content | nonce entity-fact binding with held-out templates | image-to-nonce-name binding | acquisition rather than readout |
| interface remap | the same semantic items with permuted A-D codes | stable nonce output codes | output-interface change with content fixed |
| generation style | caption to structured short record | caption style/length transform | distributed generation behavior |

Each semantic item has an **interface cube** where applicable: forced-choice letter, answer text,
cloze likelihood, free generation, and passage-supported answer. This allows the same learned content
to be observed through multiple interfaces.

All datasets are materialized before GPU use with license, source revision, content hashes,
deduplication, train/discovery/confirmation splits, exact prompts, images, token ids, and answer
normalization. No live dataset drift is permitted.

### 6.2 Range promotion — blind to the scientific contrasts

Discovery uses only free-LoRA and a small full-fine-tune reference, never Q-constrained arms. A task
is promoted independently per lineage when:

- the training objective moves and the held-out task-gain CI excludes zero;
- gain clears a discovery-frozen minimum relative to its reachable ceiling and seed-noise band;
- the task is neither base-saturated nor floor-limited;
- the item-level metric and at least one alternate interface view are valid;
- contamination and label-shuffle controls pass.

Promotion requires at least two independent discovery training seeds per lineage. The truth sprint's
one-seed triage is only a **provisional screen**; it may choose which candidate receives the second
range seed, but cannot promote a task or justify a large training stage. The second-seed range cell is
itself a sub-6-hour micro-stage and must be in the launch packet.

For the paired primary, a task must have range in both lineages. Lineage-only range failures remain in
the atlas and are scientifically reported. At least one promoted task is required from perception,
cross-modal integration, content, and interface classes; otherwise that class is `NO-SHARED-RANGE`.

Promotion creates a selected population, so the scope is explicit: paired causal estimates apply to
**tasks with demonstrated range in both bases**, not to all tasks or all fine-tuning. The unselected
candidate census is always shown, including failure reasons and per-lineage range. A second summary
uses the full frozen candidate grammar with failures encoded as censored/no-range outcomes; this
prevents the shared-range filter from manufacturing apparent cross-lineage agreement. Promotion may
read only gain/range controls—never Q alignment, forgetting, shared-write, or the scientific arm
contrasts.

Before promotion, output-format parity is checked: candidate answer entropy, answer-token count,
tokenization fragmentation, prompt length, image-token count, and evaluation normalization. Tasks
with irreducibly different interfaces remain valid within-lineage studies but cannot enter a numeric
paired effect without an interface-cube normalization.

### 6.3 Training population

For each promoted task and lineage:

- **free-LoRA:** 3 seeds, ranks at matched fractions near 0.5%, 2%, and 8% of residual width;
- **full fine-tune:** 2 seeds for one discovery and one confirmation task per class;
- same data order, optimizer family, number of examples, token budget, and evaluation schedule;
- architecture-specific learning rates calibrated only by a frozen stability sweep, then fixed;
- targets include vision-only, connector-only, LM residual writers, and all-trainable variants on a
  small factorial subset. The broad population uses LM residual writers + connector so it is
  affordable and comparable.

Two capacity views are required because `k/d` alone is not fair when PG1 has 18 decoder layers and
PG2 has 26:

1. **ecological scope:** all native target layers, rank matched by `k/d`; answers how each model is
   naturally adapted;
2. **controlled scope:** the same number of normalized-depth target sites with trainable parameter
   counts matched within 5%; answers the cross-lineage mechanistic comparison.

Examples, non-padding target tokens, optimizer steps, and estimated training FLOPs are all reported;
none substitutes silently for another. Cross-lineage causal claims use the controlled scope. The
ecological scope is an external-validity overlay.

Snapshots occur at optimizer steps `{0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, final}` or the
corresponding log-spaced subset for short runs. Every snapshot records behavior before any geometry
is used to select it.

Training writes checkpoints asynchronously and evaluation runs from the frozen checkpoints after
training; repeated evaluation may not alter RNG, optimizer state, batch order, or wall-time behavior.
A paired replay verifies that instrumented and minimally instrumented training produce the same
updates through an early milestone. Full fine-tunes use fp32 master weights or must demonstrate a
nonzero, numerically resolved update on every targeted parameter class.

### 6.4 Measurements at every snapshot

- task loss/gain and every interface-cube readout;
- collateral battery: other promoted tasks, broad language perplexity, blank-image language,
  VQA/grounding, calibration, and generation samples;
- exact LoRA factors or full selected deltas;
- per-layer/matrix update norm, stable rank, singular spectrum, residual-facing subspaces;
- gradient norms and randomized gradient sketches before the optimizer update;
- projection mass into Q, Sigma, shared-write candidates, low-susceptibility, and matched random;
- activation sufficient statistics on the fixed probe panel;
- optimizer state at registered milestone snapshots;
- wall time, GPU time, memory high-water mark, numerical events, and software provenance.

### 6.5 Shared-write and untouched-space discovery

Discovery tasks estimate, separately within each lineage:

- the mean-projector shared write;
- leave-one-task-out shared bases;
- the bottom eigenspaces of the adaptation Gram (candidate universally untouched space);
- task-specific residuals after removing the shared component.

LoRA and full-fine-tune populations are analyzed separately before any pooled shared-write estimate.
A “shared write” that exists only under a common low-rank parameterization is labeled
`parameterization-shared`, not model-shared. At least one held-out full-fine-tune install must support
the object before the stronger label is used.

Confirmation tasks are then projected into bases that were frozen without them. Existence is judged
against rank-, spectrum-, matrix-type-, and layer-matched random rotations. Function is tested by
swap-shell installation and removal; geometry alone never earns “shared backbone” or “preserved
core.”

At the discovery-frozen rank/trace budget, form the complete task-by-task **module matrix**: install
each task's shared and task-specific component into the base and score every other task. Diagonal
dominance, broad cross-task transfer, antagonism, and null behavior are all explicit branches. This
tests portability in PG2 and retests it on a fresh PG1 population without assuming a compact module
exists.

### 6.6 The curve-collapse test

For each update, install nested slices ordered by Q, G, update energy, activation energy, and random
controls. Plot recovered task gain against:

- raw rank `k`;
- rank fraction `k/d`;
- cumulative Q trace;
- cumulative G trace;
- captured update energy.

Fit the curve family on discovery tasks and predict sealed tasks. The scientific result is which
coordinate, if any, removes task and lineage dependence. A universal curve is claimed only if:

1. sealed prediction beats raw rank and update-energy baselines;
2. the lineage interaction on residuals lies inside a discovery-calibrated equivalence band;
3. leave-one-task-out and leave-one-lineage-out diagnostics agree;
4. the random-order and within-Q shuffle controls fail to produce the same collapse.

Otherwise the residual structure tells us whether the shape is generation-, task-, site-, or
training-stage-specific.

---

## 7. Study D — training dynamics and operator drift

Study D uses a representative subset chosen by task class and range before any trajectory geometry
is examined: one perception task, one new-content task, one interface-remap task, both lineages, two
seeds.

### 7.1 Route-before-spread analysis

At every registered snapshot compute:

- gradient fraction and cumulative update fraction in top-Q, bottom-Q, Sigma, and shared-write
  spaces;
- subspace velocity: principal-angle change per optimizer step;
- participation ratio and rank of the cumulative update;
- emergence time of the shared component and task-specific residual;
- task gain, forgetting, and interface transitions on the same time axis.

Change points are detected by one frozen algorithm on discovery trajectories and evaluated on sealed
trajectories. The ordering of events—not only their correlation—is the estimand: e.g. Q-entry before
gain, shared-write before task branching, or forgetting after rank expansion.

### 7.2 Does the map itself move?

At `{base, first-clear-gain, half-gain, final}`:

- remeasure a top-16 operator spectrum at one early and one late language site;
- evaluate the base operator's eigenvectors under the adapted operator and vice versa;
- track eigenvalue change, subspace rotation, kernel stability, and Q–Sigma commutator;
- repeat the fixed perturbation battery on the adapted checkpoint.

This distinguishes learning **through a fixed terrain** from learning that **reshapes the terrain**.
The latter would explain why endpoint-only maps can predict damage yet fail as training
prescriptions.

### 7.3 Trajectory worlds

- **route-then-spread:** early gradients concentrate in a shared/high-Q route, later updates broaden;
- **diffuse-from-step-one:** broad storage is present immediately;
- **task-first/shared-later:** shared structure is an averaging artifact of converged solutions;
- **map-rotates:** Q changes materially before or with gain;
- **map-stable:** the base geometry remains predictive throughout;
- **interface transition:** content views remain stable while production/selection changes abruptly.

All are reported with cross-task and cross-lineage timing distributions.

---

## 8. Study E — causal triangulation

This study runs only for task/lineage cells that pass range and contrast gates. It does not rescue a
dead task by changing the metric.

### 8.1 Adaptation arms

Constrain the residual-facing side of otherwise identical updates into:

| Arm | Basis | Question |
|---|---|---|
| `Q-high` | top susceptibility directions | high behavioral leverage as an affordance? |
| `Q-low` | low susceptibility directions, matched rank | can low-risk space learn efficiently? |
| `Sigma-high` | top activation-energy directions | standard energetic rival |
| `G-shared` | discovery-frozen shared-write basis | is the natural common route prescriptive? |
| `Q-shuffle` | random directions from the same Q spectral region | does ordering matter? |
| `random` | Haar matched rank | does any structured basis matter? |
| `free-LoRA` | unconstrained residual-facing factor | practical reference |
| `full` | full fine-tune on representative cells | reachable ceiling |

Run at a discovery-selected rank fraction with 3 confirmation seeds. Also implement gradient
projection for one task in each lineage so a result cannot be attributed only to fixed-basis LoRA.

Q has two separately labeled versions: a **generic base Q** measured on a task-independent corpus and
a **task-conditioned Q** measured only on that task's training/discovery items. Confirmation labels,
items, and outcomes never enter either. Generic-Q supports the transferable-map claim;
task-conditioned Q is a local upper-bound/diagnostic and cannot be described as a no-label tool.

All fixed-basis arms use orthonormal output factors, identical alpha/scale convention, optimizer, and
target sites. Free-LoRA is a reference envelope, not a step-size-matched causal arm unless its initial
function-space update norm is calibrated to the fixed-basis arms. The gradient-projection replicate
uses the same per-step norm budget.

### 8.2 Two distinct causal estimands

1. **Affordance:** update norm or examples needed to reach a common task-gain target.
2. **Risk:** collateral change at equal task gain and at equal activation-scaled update norm.

The same arm need not win both. “Q is prescriptive” is decomposed into four honest labels:

- `affordance+risk` — efficient gain and better iso-gain collateral;
- `affordance-only` — efficient learning but correspondingly dangerous;
- `risk-only` — Q predicts damage but is not a useful route for learning;
- `neither` — natural fine-tunes align with Q for a reason not captured by the intervention.

Reachability is part of the result: an arm unable to hit the common gain target is shown at its
ceiling and excluded only from the iso-gain contrast, never from the report.

Iso-gain comparisons interpolate only inside an arm's observed monotone envelope; they never
extrapolate. If trajectories are non-monotone, the primary is the empirical Pareto frontier and the
common-gain contrast uses the conservative worst-collateral crossing, with the full trajectory shown.

### 8.3 Fusion-component interventions

For representative tasks, repeat the causal partition at the late-vision and connector-output sites:

- perturb or constrain vision updates along end-to-end vision susceptibility vs vision energy;
- train connector-only in high/low connector-output susceptibility directions;
- wrong-image and cross-graft controls determine whether an apparent vision law is really a
  connector or language readout law.

This is the direct answer to the two-parent reminder: susceptibility may reside in the parent tower,
the fusion interface, the language decoder, or a distributed combination.

### 8.4 Compression and error-allocation boundary

Only after G2 is green in a lineage, compare weight/activation compression policies at equal bit or
error budget:

- uniform allocation;
- activation-variance allocation;
- sensitivity-only allocation;
- hybrid generalized-eigenvalue allocation using Q relative to Sigma;
- rotation/whitening followed by each allocation;
- random and shuffled-importance controls.

Read reconstruction error, perplexity/language, multimodal tasks, the interface cube, and latency/
memory. The paired question is not whether sensitivity “wins,” but which regime controls compression
in each component and lineage. The hybrid arm is essential: PG1's sensitivity-only negative may mean
Q is irrelevant to compression, or merely that risk must be normalized by where activations and
quantization error actually live.

Large unmatched compression errors and small matched perturbations are analyzed separately. A law
may validly govern one and not the other.

---

## 9. Study F — matched behavior, access, and recovery

### 9.1 The behavioral interface cube

Build one content-hashed item bank whose semantics are rendered through:

1. cloze/recognition score;
2. multiple-choice answer identity;
3. answer-letter selection;
4. short answer text;
5. free generation;
6. answer-from-supplied-passage;
7. learned nonce-code output.

Run the cube at the parent Gemma shell where technically meaningful, fused PaliGemma, and later
specialized endpoint. Every rendering uses its own positive-control model and chance/floor estimate.
Absolute raw accuracy across tokenizers is descriptive; normalized retained fraction is the paired
estimand.

### 9.2 Recovery surface

For behavior that demonstrably drops relative to its within-lineage reference, train matched
adapters over an adaptive grid:

- rank fractions near `{0.1%, 0.5%, 2%, 8%}` of hidden width;
- examples `{64, 256, 1k, 4k, 16k, 64k}` with successive-halving after discovery;
- 3 seeds at promoted boundary cells;
- identical semantic items and held-out templates;
- intact, deleted/specialized, random-decoder, and fairly-trained scratch controls.

Primary outputs are the data and step price to recover 50% and 80% of the available range, with
right-censoring shown explicitly. Training fit without held-out generalization cannot count as
recovery.

### 9.3 Causal localization of the access change

Within each lineage, patch correct-item and wrong-item residuals between the reference and changed
checkpoint across normalized depth. Use replacement, corruption, and matched random donor controls.
Then test whether the causal difference is removable by a fixed low-rank projector or only by
replacement. This reproduces the strongest PG2 logic on PG1/π without assuming the same outcome.

The paired story categories are:

- content retained / selection lost;
- recognition retained / production lost;
- all free-standing text use lost while passage reading also fails;
- content genuinely unavailable under every validated view;
- behavior retained but calibration/format changed;
- localization differs by interface view.

### 9.4 Endpoint-specific readouts

- **π0/π0.5:** text/VQA cube plus a predeclared LIBERO subset with enough episodes to estimate
  uncertainty, action-distribution summaries, and robot success. Language interventions must be
  checked for robot collateral.
- **PG2-mix:** its native multimodal task battery, text cube, and pt-to-mix recovery/localization.

These rows are never called direct replications of each other; they reveal how two different later
specializations consume the structures created at fusion.

---

## 10. Statistics, blinding, and adjudication

### 10.1 Splits

There are four independent firewalls:

- **item split:** discovery and confirmation item hashes;
- **task split:** tasks that estimate shared bases/curve shapes and held-out tasks that test them;
- **seed split:** recipe-stability seeds and fresh confirmation seeds;
- **lineage analysis split:** no PG2 threshold is copied numerically from PG1; normalized functional
  forms may transfer, but PG2 range/null bands are intrinsic.

Confirmation item outputs are encrypted or path-blocked from exploratory notebooks until the
prediction ledger is signed. A single unblind command produces immutable tables and the adjudicator
output.

### 10.2 Units and uncertainty

- behavioral interventions: hierarchical bootstrap over task, seed, then paired item;
- tower factorial: mixed model or hierarchical bootstrap with tower main effects and interaction,
  paired by task/seed;
- spectra: split-half and held-out Rayleigh uncertainty, plus stochastic-probe variation;
- trajectories: seed-level change-point distributions; no pseudo-replication over steps;
- recovery: interval-censored threshold estimates with per-seed curves;
- cross-lineage comparison: standardized within-lineage effect and explicit lineage interaction.

Report median and mean where skew matters, 95% intervals, raw per-task values, and the null/reference
band. Multiplicity is controlled separately within predeclared question families using BH q=0.10;
there is no multiplicity laundering through one giant family or many unlabeled “primary” panels.

### 10.3 Equality and difference

Failure to reject a lineage interaction is not equivalence. Equivalence bands are calibrated on
discovery from repeated-seed and construction-null variation, then frozen. The scoreboard labels are:

- `equivalent` — same verdict and interaction within the equivalence band;
- `same-order-different-scale` — same ordered effect, interaction outside the band;
- `lands-elsewhere` — opposite/qualitatively distinct valid branch;
- `task-conditional` — heterogeneous with a predeclared task-class moderator;
- `VOID` — invalid instrument or absent range.

### 10.4 Critic-before-belief

Before prose is written, a separate audit must:

- recompute every headline from raw tables;
- verify all item/task/seed counts and exclusions;
- inspect the strongest alternative explanation and its named control;
- check that no cross-lineage vector comparison crossed the firewall;
- verify that curve-collapse baselines received identical flexibility;
- trace every figure to input hashes and code SHA;
- list corrections against prior lineage claims plainly.

---

## 11. Control system

| Threat | Required control |
|---|---|
| parent checkpoint is only architecture-compatible | provenance-strength label; “displacement,” not “training update” |
| vision graft shape-compatible but preprocessing-incompatible | processor/image normalization and patch-token parity; identity native graft |
| connector absorbs every tower difference | connector-only and connector+LoRA envelopes; learning curves, not endpoint only |
| representation similarity mistaken for function | swap, correct/wrong activation patch, and behavioral range |
| PG2 operator emits plausible nonsense | KL identity, PG1 replay, symmetry/PSD/linearity, epsilon ladder |
| Q and Sigma bases barely differ | subspace contrast-range gate before causal comparison |
| task can memorize but not generalize | held-out templates/entities/images and fair-scratch controls |
| output format masquerades as content | interface cube on identical semantics |
| cross-lineage task difficulty differs | within-lineage range normalization and reachable ceilings |
| rank means different capacity | rank fraction plus parameter count and cumulative trace |
| shared basis is an averaging/projection artifact | leave-one-task-out estimation, matched-spectrum Haar null, functional install/remove |
| time points treated as independent samples | seed/task is the inferential unit; trajectory is repeated measure |
| constrained adapter optimization unfair | identical residual scope, alpha convention, optimizer; gradient-projection replication |
| full fine-tune numerically under-updates bf16 weights | fp32 master weights or verified update floor |
| checkpoint/data loss on Vast | atomic durable sync and checksum round-trip after every stage |
| exploratory task replacement becomes cherry-picking | candidate order and range-only promotion rule frozen before GPU |

### 11.1 Arm-specific confound audit required in every launch packet

| Arm | Questions that must be answered before GO |
|---|---|
| genealogy/displacement | Is the parent edge exact, coordinate-compatible, or family-only? Could gauge/permutation explain low weight alignment? Is the claim supported by function? |
| tower factorial | What exact keys move? Are embeddings/head/masks/processors fixed? Does the native identity reconstruct? Is connector capacity identical? Is the interaction explicitly recipe-local? |
| vision graft | Are patch count, normalization, dtype, position embeddings, and output width identical? Do rotation and wrong-image controls bracket connector repair? |
| behavioral perturbation | Is amplitude unsaturated and above seed noise? Are per-token energy, affected positions, and construction covariance matched? Does the identity hook reproduce base? |
| operator | Does the exact site/loss/mode pass KL, PSD, symmetry, linearity, epsilon, and split-half gates? Is the confirmation set absent from Q construction? |
| task promotion | Is gain held-out rather than training fit? Are tokenization/output entropy comparable? Is promotion blind to forgetting and geometry? Are all rejected tasks retained? |
| fine-tuning | Are ecological and controlled scopes separated? Are parameter count, target depth, tokens, steps, and FLOPs reported? Does instrumentation leave training invariant? |
| shared write/module | Is the basis leave-one-task-out? Does it survive parameterization separation? Are install/removal ranges valid and metrics normalized across tasks? |
| trajectory | Were snapshots evaluated after training from frozen states? Are change points fit only on discovery? Is seed/task—not checkpoint—the inferential unit? |
| causal adaptation | Do bases have contrast range? Are fixed arms function-step matched? Is Q generic or task-conditioned? Is iso-gain interpolation in-range only? |
| compression | Are weight and activation compression separate? Are realized bit/error budgets equal? Are latency runs warmed and hardware-identical? Is the hybrid arm numerically stable? |
| access/recovery | Do interface views share semantics? Are prompts/tokenizers validated within lineage? Does scratch fit training data? Is held-out generalization required? |
| π/PG2-mix overlay | Is the comparison labeled analogous rather than replicated? Are endpoint-native positive controls valid? Is robot/task collateral measured? |
| artifact harvest | Is the shard size measured, compression loss disclosed, upload/restore tested, and disk projection below the 80% stop line? |

Any row answered “unknown” is not automatically fatal, but it must become either a blocking gate, a
new control, or an explicit scope reduction **before** launch. It cannot remain a discussion-only
caveat.

---

## 12. Artifact bank — designed for future questions, not only today's figures

### 12.1 Directory contract

```
parallax/
  MANIFEST.json
  gates/                 genealogy, forward, operator, task-range, surgery, storage
  env/                   git bundle, lockfiles, CUDA/driver/device, package inventory
  models/                resolved refs, configs, key maps; no redundant HF cache upload
  data/                  immutable item/image/prompt/token manifests and split hashes
  baselines/             per-item outputs for every checkpoint and interface view
  operators/             Lanczos, traces, probes, eigenpairs, eps diagnostics, Q/Sigma banks
  parentage/             displacements, tower cells, grafts, connector trajectories
  runs/<cell_id>/         config, events, metrics, train trajectory, factors/deltas, eval tables
  activations/            chunked Zarr harvests and streaming sufficient statistics
  interventions/         projection/swap/patch cells and per-item effects
  recovery/              learning surfaces, checkpoints, scratch controls
  tables/                 immutable analysis-ready Parquet
  figures/                PNG, PDF, SVG where appropriate, registry and captions
  audit/                  exclusions, checksum ledger, adjudicator, critic report
```

`cell_id = sha256(canonical_json(config))[:16]`. A cell is never identified only by a human name.

### 12.2 Bank for every training/intervention cell

- canonical config, parent cell ids, git SHA, spec SHA, model/data hashes, seed;
- stdout/stderr, append-only `events.jsonl`, exit status, start/end UTC, GPU seconds;
- per-step loss, LR, gradient norm, update norm, memory, throughput, numerical warnings;
- exact adapter factors and pinned bases; optimizer state at milestone snapshots;
- full per-item evaluation table: ids, targets, candidate logits, top-64 logits, decoded output,
  score components, latency;
- per-layer/matrix norms, spectra or randomized sketches, projection fractions;
- base-relative deltas and enough metadata to reconstruct every intervention exactly;
- all failed/VOID cells with the same manifest quality as successful cells.

### 12.3 Dense harvest panel

For every base checkpoint and registered representative snapshots, bank fp16/bf16 chunked tensors on
a fixed stratified panel:

- all vision block residuals;
- connector inputs/outputs and image-token indices;
- every LM residual stream; attention and MLP outputs at detailed sites;
- q/k/v summaries, attention probabilities for a bounded token panel, RMSNorm statistics;
- logits: full candidate sets plus top-64; full-vocabulary logits only for the small diagnostic panel;
- gradients with respect to registered residual sites and selected weights.

For all other cells, bank streaming means, second moments, covariance sketches, activation norms,
quantiles, and deterministic random projections. This is the principled boundary: raw activations
for every token of every run would be petabyte-scale and would reduce, not increase, reproducibility.
The exact subset rule is frozen before training.

### 12.4 Full-update retention

- LoRA/fixed-basis cells: exact factors for every step checkpoint; lossless reconstruction.
- full fine-tunes: exact full delta at final and registered representative milestones; rank-512 SVD,
  residual norm, and randomized sketches for the remaining milestones.
- operator studies: every Lanczos vector, tridiagonal, residual, stochastic probe seed, per-item
  Rayleigh value, epsilon sweep, and failed restart.
- tower studies: full compatible tower state or content-addressed pointer plus exact swap key list.

### 12.5 Artifact durability on AWS S3

- versioned, private, encrypted AWS S3 under profile `fuelos` in `us-east-1` is the sole durable
  system of record;
- Vast persistent volumes and storage gateways are forbidden. Vast supplies compute plus only the
  disposable instance filesystem required while a job is running;
- the instance filesystem holds the active model, runtime cache, in-progress checkpoint, and one
  upload bundle. It is scratch, never the only completed copy;
- every job freezes an exact scratch request from a measured peak plus 30% contingency. A generic
  1 TB allowance is not a request and cannot authorize a launch; the current seed-17 range-cell
  class is pinned to 80 GB;
- after every completed cell, and at registered bounded intervals in a long cell, write locally
  atomically and upload to a content-addressed/versioned S3 key with size, SHA-256, encryption, and
  version-ID verification;
- on success, the worker may destroy itself only after S3 returns the immutable version. If upload
  fails, stop GPU compute and preserve scratch only for bounded recovery;
- never delete the local completed artifact before the immutable S3 version verifies, and never
  retain the instance after durability and cleanup checks make it unnecessary;
- reserve 20% disk headroom; disk pressure pauses work rather than dropping artifacts;
- produce a final content-addressed S3 inventory and restore-test one run, one operator bank, one
  activation shard, and one checkpoint.

The projected **1.5–3 TB** is an S3 artifact-budget estimate, not Vast capacity to rent. Actual S3
retention and lifecycle tiering are revised from measured bytes per cell. No Vast capacity is
pre-provisioned for that estimate.

---

## 13. Figure and visualization suite

Every figure is generated from immutable Parquet/Zarr inputs, includes uncertainty and nulls where
applicable, and has a registry entry mapping panel -> script -> hashes.

1. **Two-parent lineage map:** SigLIP and Gemma contributions into each PaliGemma, then later
   specialization; edge thickness encodes causal retained fraction, not weight norm.
2. **Shared-SigLIP displacement map:** layer x metric heatmap comparing the two public-parent
   displacements, with provenance strength shown prominently.
3. **Vision cross-graft compatibility matrix:** zero-shot and connector-repaired performance.
4. **Fusion factorial:** V0/V1 x L0/L1 learning curves and interaction, one panel per generation.
5. **Parent-to-fused representation atlas:** geometry and causal replacement aligned by normalized
   depth.
6. **Paired susceptibility spectra:** ridge/ladder plots across vision, connector, and LM sites.
7. **Q–Sigma–G triangle:** overlap excess, commutator, and generalized-eigenvalue summaries.
8. **Training phase portraits:** task gain vs collateral change, colored by step, with geometry
   milestones overlaid.
9. **Route-before-spread movie:** time x depth x subspace fraction for gradients and updates.
10. **Storage curve collapse:** gain vs raw rank, rank fraction, Q mass, G mass, and update energy;
    sealed predictions visibly distinguished.
11. **Shared-write anatomy:** task x task functional install matrix with matched null.
12. **Causal adaptation frontier:** gain vs collateral for Q/Sigma/G/random/free arms in each lineage.
13. **Interface cube:** semantic item views x checkpoint heatmap separating recognition, selection,
    production, and passage reading.
14. **Recovery surface:** data x rank x recovered fraction, with censoring and scratch controls.
15. **Causal locus map:** normalized depth x interface view for correct-minus-wrong patch effects.
16. **Law scoreboard:** rows = scientific laws, columns = PG1/PG2/fusion/later specialization;
    cells = equivalent / scaled / elsewhere / conditional / VOID with evidence links.

Interactive HTML views are secondary; the archival outputs are static PNG/PDF plus tables.

---

## 14. Sequential H100 execution plan and compute budget

The single device is an advantage for provenance: no hardware heterogeneity and no silent concurrent
jobs. GPU jobs run one at a time. CPU packaging/upload may overlap only if it does not affect GPU
throughput or memory.

### 14.1 Before renting the H100 — offline readiness gate

The GPU clock must not start while preventable CPU/control-plane work remains. Complete locally:

- freeze the candidate task manifests, item hashes, prompts, processors, and licenses;
- implement weight-free tests, planted adjudicator fixtures, schema validation, and figure stubs;
- build the container/environment lock and download inventory;
- create the branch/worktree and stamp the spec/config hashes;
- provision the dedicated durable store and test upload/restore with representative synthetic shard
  sizes;
- generate launch-packet templates and make the orchestrator refuse missing GO files;
- estimate model-cache and artifact disk use from actual tensor shapes;
- prepare a one-command H100 preflight that does no science and exits within 30 minutes after models
  are cached.

If these are incomplete, the correct action is to delay the rental, not debug expensively on H100.

### 14.2 The first 72 H100-hours — the truth sprint

The first three days are deliberately arranged to answer the highest-leverage branching questions.
No stage in this sprint exceeds the big-run threshold; every row consists of gated micro-stages.

| H100 hour | Micro-stage | Immediate scientific decision | Required exit artifact |
|---:|---|---|---|
| 0–4 | device/env/cache verification and durable round-trip | can this box preserve a complete cell? | G5 packet + restored shard |
| 4–6 | genealogy configs and model-key inventories | is the shared vision bridge even legal? | G0 packet |
| 6–10 | eager PG1/parents/π forward parity and component map | is lineage 1 mechanically defined? | PG1 G1 anchors |
| 10–14 | eager PG2/parents/mix forward parity and component map | is lineage 2 mechanically defined? | PG2 G1 anchors |
| 14–18 | discovery native/parent/cross vision grafts and range | does the graft assay have usable range? | graft discovery table |
| 18–22 | rotation/wrong-image/identity controls, graft-arm freeze, then sealed graft items | portable, remappable, co-adapted, or bridge-disabled? | graft MDE adjudication |
| 22–26 | one-task connector-only repair micro-curves in both hosts | portable, remappable, or co-adapted? | repair curves |
| 26–30 | one 2x2 factorial rehearsal cell plus interrupt/upload/restore | is the fusion training pipeline safe to scale? | fusion pilot + restored cell |
| 30–34 | discovery perturbation amplitude/saturation calibration and perturb-arm freeze | is there a readable matched-energy level? | frozen amplitude packet + arm tag |
| 34–40 | sealed coherent/white/rotated confirmation MDE in both lineages | does directional behavioral range exist? | paired perturbation MDE |
| 40–44 | PG2 scalar KL-curvature/JVP-VJP gates and epsilon ladder | is the repaired route locally valid? | PG2 scalar G2 packet |
| 44–48 | PG1 replay, fp64 cross-route cell, symmetry/linearity | does the new route reproduce a trusted operator? | paired scalar G2 packet |
| 48–52 | PG1 top-8 anchor spectrum if locally green | are known stable extremes recovered? | PG1 top-8 or VOID |
| 52–56 | PG2 top-8 anchor spectrum if locally green | are PG2 extremes worth a map? | PG2 top-8 or VOID |
| 56–61 | one-seed perception and cross-modal range screen in both bases | which fusion-skill candidate deserves a second range seed? | first provisional census |
| 61–66 | one-seed new-content and interface-remap range screen in both bases | which knowledge/interface candidate deserves a second range seed? | full provisional census |
| 66–70 | one fully instrumented anchor fine-tune per lineage, including resume and upload | does the observatory preserve training and capture usable trajectories? | paired anchor trajectories |
| 70–72 | recomputation, confound review, resource extrapolation, 72-hour decision memo | which Tier-1 stages deserve compute? | signed GO/NO-GO packets |

The 72-hour memo must report results even if every ambitious branch is killed. It includes:

1. genealogy/provenance and whether the shared-SigLIP bridge is legal;
2. zero-shot and repaired graft worlds;
3. paired matched-energy perturbation result;
4. PG2 operator `VALID`, site-local `VOID`, or `REDESIGN` with diagnostics;
5. provisional task-range map, including every failed candidate and required second-seed cells;
6. two anchor training trajectories and artifact restoration proof;
7. measured time/memory/storage per cell and revised full-program budget;
8. GO/NO-GO decisions for every stage larger than 6 H100-hours.

These are substantive results, not merely setup. The first full operator atlas and broad training grid
cannot start inside the sprint.

The instrumented anchor may count as a task's second range seed only if its recipe, data split,
stopping rule, and evaluation are exactly the frozen range protocol and the minimally instrumented
replay matches. Otherwise it certifies infrastructure only.

### 14.3 Branch table after the truth sprint

| Landing | Proceed | Do not spend |
|---|---|---|
| shared-SigLIP bridge green + graft has range | complete connector-only factorial and graft repair | no LM-LoRA rescue grid until connector result is understood |
| shared-SigLIP bridge disabled | within-lineage factorial and activation comparison | no direct displacement/vector or cross-graft claims |
| directional behavioral range + G2 green | limited paired operator map at predeclared sites | no all-layer/all-mode map yet |
| directional range absent but G2 green | small instrumentation/spectrum study labeled structural | no damage-prediction fleet at that site |
| G2 remains invalid | behavioral perturbation and empirical random-sketch analyses | no Q projection, Q-constrained training, Q compression, or Q curve claims |
| >=2 mechanism classes have replicated two-seed shared range | two-task/two-seed paired mini-population | no broad 8-class population yet |
| only lineage-specific range | analyze range boundary and within-lineage observatories | no forced paired numeric effect |
| anchor instrumentation changes training or restore fails | repair and replay anchor | no training population |

### 14.4 Tier 1 — core science, released in small decisions

Tier 1 begins only from green 72-hour launch packets. Its aim is the smallest publishable paired
science package, not the full wishlist.

| Stage | Work | H100-hours | Internal MDE before scale |
|---|---|---:|---|
| T1-A | complete connector-only 2x2 factorial, 2 tasks x 2 seeds; cross-graft repair | 24–36 | sprint graft/repair range |
| T1-B | paired operator at anchor + one fusion site, top-16, two losses only where locally green | 18–30 | scalar + top-8 gates |
| T1-C | two-task x two-lineage x two-seed controlled mini-population, exact trajectories | 24–36 | paired anchor fine-tunes |
| T1-D | one shared-write held-out install + one rank/Q-mass ladder per lineage | 18–28 | geometry existence + surgery gate |
| T1-E | matched interface cube at fused bases and one later endpoint each | 12–20 | view-specific positive controls |
| **Tier 1 after sprint** | | **96–150** | about 4–6 additional days |

At Tier-1 close, write a second decision memo. A broad fine-tune population is justified only if the
mini-population has behavioral range, between-task heterogeneity worth explaining, usable functional
surgery, and measured storage within budget.

### 14.5 Tier 2 — gated extensions

The remaining studies are conditional extensions, each with its own launch packet:

| Extension | Estimated H100-hours | Prerequisite |
|---|---:|---|
| broad matched fine-tune population | 45–74 | T1-C heterogeneity/range + storage green |
| full geometry/module/curve-collapse matrix | 28–45 | T1-D functional range |
| trajectory operator drift | 25–40 | locally valid Q + stable anchor trajectories |
| causal adaptation | 35–55 | Q-vs-Sigma contrast range + one-cell causal rehearsal |
| compression boundary | 17–27 | local G2 + equal-budget compression pilot |
| recovery/localization surface | 33–55 | interface drop with valid intact/scratch controls |
| feature lens | 12–24 | dense activation quality + seed-stable pilot dictionary |
| endpoint/robot overlays and final audit | 20–35 | endpoint-native positive controls |

Together with the truth sprint and Tier 1, executing every listed extension is approximately
**383–577 H100-hours**, but most weak branches should end earlier for scientific reasons. Compute saved by a
falsified premise is reallocated only after a new spec amendment and launch packet, never
automatically to a larger neighboring grid.

### 14.6 Runtime discipline

- persistent `tmux`/systemd supervisor; one top-level orchestrator with resumable stage DAG;
- every stage checks prerequisite gate hashes and its launch packet, then writes `green` last;
- every command declares a wall-time and byte budget; 125% over either pauses after the current safe
  checkpoint and changes the stage to `REVIEW`, not silent continuation;
- CUDA OOM, NaN, or interrupted cells remain recorded and resume from the last verified milestone;
- no automatic exception swallowing or “best effort” continuation across a failed gate;
- no concurrency on the GPU; CPU upload/analysis yields if GPU utilization or dataloader timing moves;
- periodic device telemetry and power/thermal history are banked;
- no remote instance termination until the final restoration audit is green.

---

## 15. Frozen prediction and curiosity ledger

Before each confirmation unblind, the researcher records probabilities—not just favorite prose—for
all registered worlds. The ledger includes:

| Study | Required pre-unblind entries |
|---|---|
| genealogy/fusion | vision main effect, LM main effect, interaction, cross-graft recovery world |
| operator | valid/VOID; spectrum world; Q–Sigma relation; depth/mode pattern |
| natural writing | Q/G/Sigma ordering; shared-write existence; untouched-space function |
| curve collapse | winning coordinate or no collapse; expected lineage interaction |
| dynamics | ordering of route, gain, spread, and collateral change; Q drift world |
| causal | affordance and risk labels separately per lineage |
| access | retained interface views; recovery price order; localization world |
| later specialization | which fusion-era objects survive at π and PG2-mix |

The ledger is scored for calibration but never used to grade the science. Surprises receive the same
artifact and replication effort as expected outcomes.

---

## 16. Deliverables and completion criteria

PARALLAX is complete only when:

1. the offline readiness gate, 72-hour truth-sprint memo, and every big-stage launch packet are
   present and auditable;
2. both two-parent genealogies have provenance-strength certificates;
3. the operator is valid or formally VOID per lineage/site, with complete numerical diagnostics;
4. the fusion factorial is complete in both lineages and the shared-SigLIP graft is completed or
   formally disabled by G0;
5. a matched controlled fine-tune population exists in both lineages with complete trajectories;
6. shared/untouched/susceptibility/energy relations have geometric and functional tests;
7. the curve-collapse test has been run on sealed tasks with all baselines;
8. causal affordance and risk have been tested wherever range exists;
9. the interface/access study is matched across lineages and later endpoints are clearly labeled;
10. the artifact bank passes checksum and restoration audits;
11. every planned figure is generated or has a logged, scientifically justified `NOT-APPLICABLE`;
12. an independent critic recomputes the headline tables and the research index is updated;
13. limitations distinguish single-device, checkpoint, task-family, and instrument scope.

No subset of already-positive results satisfies these criteria.

---

## 17. Reuse and new implementation surfaces

**Reuse after verification:** entity resolution and submodule introspection; PG1 eager loader and
behavior harnesses; PG2 tower swap and connector training; SPECTER operator algebra; Q/Sigma
materialization; COMWRITE/HANDLE projection and swap-shell utilities; REPRICE/FAIRSCRATCH recovery
scoring; LATLOC correct-vs-wrong patching; π wrappers and LIBERO evaluator.

**New code required:**

- `parallax_entities.py` — paired genealogy and coordinate-bridge certificate;
- `parallax_operator.py` — finite-difference-JVP + first-order-VJP Fisher operator and all gates;
- `parallax_tasks.py` — immutable task grammar, interface cube, split and contamination builder;
- `parallax_towers.py` — two-generation factorial and guarded cross-grafts;
- `parallax_train.py` — one-H100 sequential trajectory trainer and snapshot hooks;
- `parallax_harvest.py` — tiered activation/gradient bank to Zarr;
- `parallax_geometry.py` — Q/Sigma/G measurements and dimensionless curve analysis;
- `parallax_causal.py` — constrained adaptation and fusion-component interventions;
- `parallax_access.py` — matched interface/recovery/localization surfaces;
- `parallax_adjudicate.py` — synthetic-fixture-tested verdicts;
- `infra/vast/parallax_run.py` — resumable DAG, upload/checksum, telemetry, and restoration audit.

Every new mathematical primitive gets a weight-free planted test and at least one real-model identity
gate before it can emit a scientific artifact.

---

**One sentence.** PARALLAX treats both PaliGemmas as the fusion of the same kind of vision parent with
two different language generations, follows each fused system into later specialization, and builds
the first matched causal and longitudinal atlas of where multimodal knowledge and skill come from,
where fine-tuning writes them, how access changes, and which laws survive when the architecture does.
