# ERLANGEN — pre-freeze amendment ledger

> Companion to `2026-08-03_erlangen_program_spec.md`. Every entry is a defect found in the spec
> **before any data**, its decision, and the frozen rule that replaces it. Nothing here loosens an
> evidence standard; four entries make a gate ABLE TO FAIL that could not, one removes a
> commutator that was zero by construction, one removes a blocking dependency that does not bind.
> Authored by the executor (assistant) 2026-08-03, on `science/erlangen`, before the freeze tag.
>
> Governance (spec §0): the executor copy of the spec is sha-identical to the director copy —
> `03b20cc06e6ca29ce040560f85caabd3c5ddeb9ca3bfb12df441b8fb75d82489` — verified at
> `../ntm-frozen-gemma-erlangen` and `../ntm-frozen-gemma`. The freeze job re-checks this and HALTS
> on mismatch.

---

## A1 — P1 (the MDE gate) had no scoring key

**Defect.** §5-P1 gates the whole typing paradigm on "interface / knowledge / addressing not
separable → typing VOID", but the spec names no component→known-type map, no separability
statistic, and no threshold. As written the gate is adjudicated *after* seeing the dendrogram —
the `feedback_signals_that_cannot_fail` pattern on the one gate the program cannot do without.

**Decision — frozen before data.**

*Primary grid (12 components, the spec's three types), each label with its in-program provenance:*

| type | components | provenance (verdict-level; numbers recomputed, never quoted) |
|---|---|---|
| **addressing** | `q_proj@L4`, `q_proj@L9`, `k_proj@L4`, `k_proj@L9` | invariant_core-FUNC (the universally-untouched q/k **input** subspace is load-bearing) + conserved-core (that core preferentially carries position/addressing) |
| **knowledge** | `mlp.down_proj@L4`, `mlp.down_proj@L9`, `mlp.gate_proj@L4`, `mlp.gate_proj@L9` | forgetting-locus (the catastrophic VL forgetting sits in the **complement** of q/k — q/k-recoverable share mostly <12%, bulk in v/o/mlp/embed) |
| **interface** | `multi_modal_projector.linear`, `language_model.embed_tokens`, `vision_tower.layers.0`, `vision_tower.layers.26` | W11-B (the connector is the vision→language interface) + OWN-EMBED/PCR/LACUNA AMENDMENT-2 (the embedding table is the readout interface) |

*Statistic.* 3-cluster agglomerative partition (Ward, correlation distance) of the **magnitude-
normalized** fingerprints, scored by adjusted Rand index (ARI) against the frozen labels.

*Why magnitude-normalized is primary.* An unnormalized fingerprint clusters by *how much damage the
component does*, which recovers the labels for a reason that has nothing to do with invariance
structure — the "content labels one level up" threat (§8) wearing a different hat. The headline
statistic is therefore computed on unit-norm fingerprints (pattern, not size); the raw-fingerprint
ARI is reported beside it as a disclosed sensitivity.

*Rule (two-sided, VOID branch named).*
- **PASS** iff ARI ≥ 0.50 **and** permutation p < 0.05 (10,000 label permutations) **and** split-half
  stability ARI ≥ 0.50 (fingerprints recomputed on random halves of the readout axis, 200 splits,
  median).
- **VOID** iff the instrument cannot see the grid at all: any component whose fingerprint norm does
  not exceed the repeat-measurement noise floor (same config, two seeds) — an unmeasurable
  component is not a failed cluster, and the count is reported.
- **FAIL** otherwise → typing VOID, §1.2-1 (`H_types-converge`) dead, program pivots to D/M/B.

*Secondary grid (harder; reported either way, cannot change the P1 verdict).* 12 **LM-internal**
components only — `q_proj/k_proj` (addressing) vs `mlp.down/gate` (knowledge) vs `v_proj/o_proj`
(routing; W12 "routing carries forgetting") at L4/L9 — where compartment identity, shape and
parameter count are unavailable as a shortcut. This is the test that says whether the types are
real structure or compartment bookkeeping. Both grids run in the MDE (measured cost, §A7).

---

## A2 — Arm A's commutator is identically zero for weight interventions

**Defect.** §2-A defines the intervention set as "the T-battery's ablations at 8 loci × 3 kinds" and
the estimand as ‖b(i∘j) − b(j∘i)‖. T's ablations are **weight-space** edits. Two weight edits on
disjoint matrices produce the *same state-dict in either order*, so the commutator is exactly 0 by
construction for every disjoint pair, and P2's positive control ("layer ℓ before ℓ+1 must
non-commute in the known direction") **cannot fire**. The arm would have reported a guaranteed null
that measures nothing about mechanism order.

**Decision.** Arm A's K interventions are **state-dependent activation-space** interventions, and
composition is sequential with re-derivation:

- an intervention `i = (L, kind, k)` mean-ablates span(Q) → h̄ on the residual **entering layer L**
  (`inherit_pg1.ablate_at` / `harvest`, the invcore-FUNC contract, REUSED), where **both `Q` and `h̄`
  are harvested from the model as currently configured**;
- `i∘j` := harvest+install `j` on the base model, then harvest `i` **under j**, then evaluate with
  both hooks live. Order is meaningful exactly when information flows between the loci — which is
  the quantity the arm exists to measure.
- 8 loci = layers {0, 2, 4, 6, 9, 12, 15, 17}; 3 kinds = {top-k principal directions of the residual
  second moment at L, the banked invariant-core basis at L, matched-random k-subspace}; k = 32
  frozen. K = 24.

**P2 as frozen.** *Positive control:* over layer-ordered pairs (ℓ < ℓ′) the commutator norm must
exceed the pipeline-noise floor, and the **directed** asymmetry must carry the flow sign (the
downstream member's parameters move when harvested under the upstream intervention; not
conversely). *Null-1 (exact):* two **orthogonal** random subspaces at the same locus with
parameters harvested once from the base commute to numerical precision — the floor. *Null-2
(saturation guard, NEW and load-bearing):* the same orthogonal same-locus pair **with re-harvest**.
If Null-2 is as large as the positive control, re-harvest alone manufactures non-commutation and
the arm is **VOID** — without this, the positive control could not fail.

---

## A3 — Arm M: gauge, noise model, censoring, and where the practical leg lives

**A3a — the triangle inequality is not gauge-invariant.** A monotone reparameterization of cost can
create or destroy triangle violations (a metric squared need not satisfy it). "Computation-space is
non-geometric" therefore cannot be asserted from one cost scale. *Decision:* the verdict is computed
in the **primary gauge** (curve-AUC to criterion, as speced — no rule swap), and a pre-registered
secondary gauge `log(1+d)` is computed at the same time. A non-geometric verdict is **scoped in its
wording**: "non-geometric in the AUC gauge (survives / does not survive the log gauge)". The label is
unchanged; the claim is bounded.

**A3b — the noise band must include seed variance.** Symmetry and triangle are judged "within
bootstrap noise", but seeds run on only 6 of 20 pairs; item-bootstrap alone understates
adaptation-curve variance, which biases the test *toward* violations and toward killing H_metric.
*Decision:* the noise model is item-bootstrap ⊕ a **pooled seed-variance term** estimated on the
6 replicated pairs and applied to all 20. The seed term is reported; if it cannot be estimated
(fewer than 2 usable replicate pairs) the axiom tests are **VOID**, not run on the item term alone.

**A3c — censoring.** A pair that fails to reach criterion at max budget is a **lower bound**, and
censoring hits large-d pairs preferentially — exactly the cells that decide the triangle. *Decision:*
a triple is **EVALUABLE** iff its inequality verdict is identical when censored cells take their
lower bound and when they take +∞. Non-evaluable triples are counted and reported as their own
category; they never enter the violation statistic in either direction.

**A3d — the practical leg (registered, exploratory).** A triangle violation
`d(A→C) > d(A→B) + d(B→C)` **is** an intermediate-task shortcut — measured compute saved by routing.
The theory-friendly outcome (axioms hold) is practically null; the theory-killing outcome is the
program's clearest candidate for the practical leg. *Decision:* every violating triple banks its
argmin path and realized saving. Labeled exploratory (it is not in the §7 confirmatory family), but
it is banked so the outcome is legible either way.

---

## A4 — Arm B's dependency on CORE-PROVENANCE does not bind (and its failure branch is named)

**Defect.** §9-7 says B consumes CORE-PROVENANCE's correspondence gate, with no branch if that gate
fails or has not landed.

**Decision.** The gate is required only for measurements that transport a basis **across the install
hop** (PG1 ↔ gemma-2b coordinates). Every ERLANGEN B row rides an M training run whose start point is
a `google/paligemma-3b-ft-*-224` checkpoint — a fine-tune of PG1, i.e. **PG1 coordinates**, the same
coordinates as the banked invariant-core basis. No transport occurs, so the prerequisite does not
bind and B is executable now. Any row that would cross the install hop is recorded `pending-gate`
and never interpreted. This is a scope statement, not a waiver.

---

## A5 — the T fingerprint readout: teacher-forced NLL, with a construct-validity gate

**Defect/necessity.** T's grid (≈140 components × 7 interventions × 8 readouts × 5 units) is ~4·10⁴
evaluations. The LACUNA battery scores by greedy decode; at that cell count it does not fit 70 GPU-h.
Worse, decode-accuracy **floors** — LACUNA's own finding is that the policy rows sit at floor on every
task, and a fingerprint built from floored scores has no dynamic range in exactly the units the
program cares about.

**Decision.** The fingerprint readout is the **per-item teacher-forced mean NLL of the task target**
on the *same manifests, prompts and targets* as the battery (`battery_tasks`/`projector_ablation`
bindings, REUSED) — dense, unbounded below, one batched forward per cell.

**Construct-validity gate (the instrument-validity discipline: gate what adjudicates the decision).**
On the MDE grid, NLL-damage and generation-battery damage must agree in **rank** across components:
Spearman ρ ≥ 0.5 with a bootstrap CI excluding 0. **FAILURE:** CI includes 0 → the NLL readout is not
measuring the damage the battery measures; T is re-scoped to the generation battery on a reduced
grid (pre-registered cut order, §A7) and the re-scope is reported.

---

## A6 — curiosity reserve (CLAUDE.md commitment 4)

§12 allocates 475 of 500 GPU-h with no reserve. **Decision:** 50 GPU-h is reserved, funded first from
M's ladder density. Its first call is named now, pre-data: **does the untouched core have a type?** —
run the T fingerprint with the banked invariant-core subspace itself as the "component" (an
activation-space unit rather than a matrix), asking whether the thing every adaptation refuses to
touch clusters with addressing, with interface, or with nothing. Cheap (bases are banked), central,
and may well return nothing.

---

## A7 — cost derivation and the pre-registered cut order

§12 prices T at 70 GPU-h without a cell-count derivation, and T is on the never-cut list. **Decision:**
the MDE measures per-cell wall time and T is re-priced **before launch**; if the measured cost implies
>70 GPU-h the grid is cut in this frozen order: (1) per-head q/k/v slices, (2) vision-tower blocks,
(3) layer stride 1→2. Every cut is logged as an explicit `dropped` coverage cell, never a silent
absence (§0 coverage enumeration).

Spec §10 and §11 do not exist (the document jumps §9 → §12). Recorded so the numbering gap is not
mistaken for a lost section.

---

## A9 — one shell for every unit (so a fingerprint dimension means one thing)

**Defect.** §2-T's unit list mixes architectures: PG1 and the FTs are PaliGemma VLMs, π0.5 is a
policy, and `gemma-2b` is a text-only LM with no vision tower or projector. Measured natively, the
`gemma-2b` row can only carry the 4 text readouts while the others carry 10 — the fingerprints then
live in different spaces and the cross-unit **transfer test** (the guard §8 relies on) is undefined.

**Decision.** Every unit is measured through the SAME PG1 VLM shell (the house one-shell IO
convention, `lacuna_shell`): units differ only in which weights are installed —

| unit | construction |
|---|---|
| `pg1` | PG1 native (the reference; also fixes the column scaling, §A1) |
| `pi05` | π0.5 re-shell, own tied head as embedding (`build_row_policy`, AMENDMENT-2) |
| `ft_max` / `ft_min` | the FT checkpoint loaded directly (identical architecture) |
| `gemma1` | PG1 shell with **gemma-2b's decoder** installed (LM-only swap; PG1 vision + projector + embedding retained as the fixed IO, LACUNA AMENDMENT-4) |

Consequence: all 10 readouts apply to all 5 units and every fingerprint is 7 × 10 = 70-dimensional.

**Donors are also fixed across units** for the same reason: `swap_pg1` and `swap_gemma1` (for
vision/projector components, whose gemma-2b counterpart does not exist, the `swap_gemma1` donor is
the SigLIP release tower and a Frobenius-matched random projector — STITCH-0's construction). This
buys a free positive control: `swap_pg1` on the `pg1` unit and `swap_gemma1` on the `gemma1` unit
are **identity**, so every component carries an in-line P3 self-transplant check that must read
exactly zero.

## A8 — frozen bindings that the spec left to "at freeze"

**M's 5 tasks** (behaviorally-distinct extremes + control), each with a published PG1 fine-tune that
supplies its `ft-A` start point, and each with data already plumbed in-house:

| task | ft start point | distinct in |
|---|---|---|
| `cococap` | `google/paligemma-3b-ft-cococap-224` | open-ended generation |
| `refcoco` | `google/paligemma-3b-ft-refcoco-seg-224` | `<loc>` output space / localization |
| `textvqa` | `google/paligemma-3b-ft-textvqa-224` | scene-text (OCR) demand |
| `vqav2` | `google/paligemma-3b-ft-vqav2-224` | short perception VQA |
| `okvqa` | `google/paligemma-3b-ft-okvqa-224` | external world knowledge |

Fallback order if a dataset binding fails at Gate-0 (pre-registered, so the choice is never
post-hoc): `okvqa` → `gqa` → `ai2d` → `science-qa`.

**ft-max / ft-min** (T and X unit rows) := argmax / argmin of total LM ΔW Frobenius **over these five
FT checkpoints**, computed from weights at Gate-0 — not from any prior narrative.

**mirror-v2 annotation.** A frozen task × sub-process incidence matrix over
{OCR/scene-text, spatial localization, open-ended generation, short-answer classification,
external world knowledge, object recognition}, authored by the executor (assistant) on 2026-08-03
**before any transplant runs**, banked as `erlangen_annotation.json` with author + UTC + sha. A
second, independently-derived annotation (from the published task definitions alone, no reference to
the first) is banked at the same time and reported as the sensitivity.

**Arm D oracle.** 4-way forced-choice VQA scored by teacher-forced NLL over 4 candidate answers
(chance floor 0.25 known exactly), plus the ppl anchor as the sanity leg. ≤600 oracle evals, frozen.
