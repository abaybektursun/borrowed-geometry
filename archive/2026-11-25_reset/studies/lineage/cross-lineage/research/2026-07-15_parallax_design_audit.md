# PARALLAX design audit — high-leverage revision

**Date:** 2026-07-15
**Object audited:** `2026-07-15_parallax_spec.md` and `config/parallax_matrix.yaml`
**Verdict before correction:** scientifically rich, but not launch-ready. The original plan could
spend 30–50 H100-hours on operator mapping before settling cheaper branching questions, and several
cross-lineage comparisons were not mechanically narrow enough.
**Verdict after correction:** design sound and frozen as `parallax-design-v1` after the task/data,
refusal, environment-recipe, market, and durable-store offline gates. Actual H100 runtime smoke
evidence remains required before science.

## 1. Highest-severity findings and corrections

| Severity | Finding | Why it mattered | Correction now binding |
|---|---|---|---|
| critical | full operator work preceded a behavioral range test | a valid spectrum can still have no predictive range at the tested amplitude/task | matched-energy behavioral MDE first; scalar Q gate; top-8; only then selected mapping |
| critical | no universal definition of a “big run” | a large Cartesian grid could begin after only generic preflight prose | >6 H100-h, >100 GB, or >8 cells requires a signed launch packet and one-cell restore rehearsal |
| critical | first decisive results arrived too late | days could pass before the shared-SigLIP and task-range decisions | 72-hour truth sprint with graft, perturbation, operator, range, and anchor-trajectory results |
| critical | tower `L0/L1` boundary was ambiguous | swapping embeddings/head/vocabulary along with decoder blocks would mix architecture/interface with learned tower state | same PaliGemma shell; only shape-compatible decoder blocks/internal norms swap; all shell/interface keys fixed |
| critical | `k/d` matching ignored 18-vs-26-layer parameter count | PG2 would receive more trainable capacity and target sites | ecological all-layer view separated from controlled normalized-depth, parameter-matched view |
| high | connector repair could absorb a deficient donor | a powerful connector/LM adapter can make any tower look reusable | connector-only primary; LM-LoRA secondary; rotation and wrong-image repair controls |
| high | shared-range task promotion selects an easy/common subset | filtering to tasks both models learn can manufacture apparent agreement | full candidate census retained; failures are censored outcomes; paired scope explicitly conditional on shared range |
| high | task promotion could peek at the main effects | choosing tasks based on forgetting/Q alignment would bias every downstream contrast | promotion may read only held-out gain, ceiling, seed noise, contamination, and label-shuffle controls |
| high | one-seed truth-sprint range cells were insufficient for promotion | optimizer luck could choose the entire training population | sprint screen is provisional; two independent discovery seeds per lineage are required before promotion/GO |
| high | operator validity looked global | one green site/mode could incorrectly credential a failed connector or task operator | validity and VOID are lineage x site x loss x mode local |
| high | task-conditioned Q could leak the target | a task-specific map might be mislabeled as generic/no-label | generic-Q and task-conditioned-Q split; confirmation data barred; claim scopes distinct |
| high | LoRA could manufacture a shared write | common parameterization can create common low-rank geometry | LoRA/full-FT analyzed separately; held-out full-FT functional install needed for “model-shared” |
| critical | early sealed reads and the global freeze were inconsistent | a confirmation result could land before its rules were immutably tagged | design freeze before rental plus per-arm freezes after discovery and before any confirmation read |
| high | snapshots might alter training behavior | in-loop evaluation changes RNG/timing/memory and can confound dynamics | checkpoints written during training; evaluation occurs afterward; minimally instrumented replay required |
| medium | iso-gain interpolation could extrapolate or hide non-monotonicity | an invented operating point can reverse collateral comparisons | no extrapolation; empirical Pareto frontier primary when non-monotone |
| medium | direct SigLIP displacement cosine could be overinterpreted | gauge/permutation can erase weight alignment while function survives | weight comparison descriptive; activation and cross-graft causality carry the claim |
| medium | storage estimate was not a launch measurement | remote bandwidth/disk failure could destroy the research asset | synthetic large-shard round trip before rental; measured bytes/cell and 80% disk pause |

## 2. What the first 72 hours now buy

The revised sprint yields five independent scientific decisions before a fleet-sized stage is legal:

1. **Whether the shared SigLIP coordinate bridge is legitimate.** This can enable or kill the most
   novel cross-generation vision comparison immediately.
2. **Whether cross-grafted vision is portable, merely rotated, or co-adapted.** Zero-shot grafts plus
   connector repair and rotation/wrong-image controls are already a useful result.
3. **Whether PG2 really differs on the matched-energy field law.** A small behavioral perturbation
   battery answers this before operator complexity enters.
4. **Whether the repaired PG2 operator is mathematically valid at one anchor site.** The answer is
   valid, localized VOID, or redesign—with no broad mapping sunk cost.
5. **Where a paired fine-tune population has real held-out range.** One fully instrumented anchor per
   lineage also certifies the trajectory/artifact pipeline.

The sprint ends with an explicit pause and a stage-by-stage GO/NO-GO memo. No broad operator atlas or
training population may start before it.

## 3. Launch-packet audit standard

Every large stage must prove four things independently:

- **scientific identifiability:** treatment, estimand, rival, dynamic range, scope;
- **mechanical validity:** unit/planted/identity/positive/null tests and one real cell;
- **resource safety:** measured time, memory, disk, upload, contingency, resume/restore;
- **analysis integrity:** sealed confirmation, executable adjudicator, exclusions, multiplicity,
  explicit stop branches.

An unresolved confound must become a blocker, an added control, or a narrower estimand. Listing it in
“limitations” is not enough to launch.

## 4. Remaining pre-freeze risks

These cannot be resolved by document editing and must stay open:

1. Exact SigLIP/Gemma parent provenance may remain weaker than byte-identical initialization.
2. The finite-difference-JVP/VJP operator may still fail on PG2 or at fusion sites.
3. Some task classes may have no held-out shared range under admissible recipes.
4. Exact full-fine-tune capacity matching may be too expensive; the controlled LoRA population may
   remain the only clean paired training population.
5. π endpoint evaluation may require environment/version work beyond the language-shell analyses.
6. A 1.5–3 TB artifact plan depends on measured bytes per cell and durable S3 upload bandwidth;
   it does not authorize a Vast volume or a blanket scratch allocation.

Each already has a predeclared failure branch. None should be “solved” by relaxing a gate after data
are visible.

## 5. Final audit judgment

The revised plan is high leverage because it spends the first GPU days on decisions that remove
entire invalid branches. It is conservative about claims but aggressive about measurement. The full
383–577 H100-hour exhaustive program remains available, yet no part of that number is an entitlement: every
extension must earn its compute through range, valid instrumentation, functional controls, and a
successful artifact rehearsal.

The plan is ready for implementation of offline gates and launch packets. It is **not ready to rent
the H100 or freeze `parallax-v1`** until those implementations are green.
