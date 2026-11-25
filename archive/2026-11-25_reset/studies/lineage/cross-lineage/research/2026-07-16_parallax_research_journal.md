# PARALLAX science journal

This journal records scientific questions, preregistered contrasts, confounds, observations,
verdicts, and implications. It deliberately excludes provisioning, packaging, storage, shutdown,
cost, provider, and runtime-engineering details. Those belong under
`infra/aws_parallax/operations/`. Frozen specifications, raw result packets, and independent
recomputations remain authoritative.

Journal rules:

- Keep the two lineages separate. The primary lineage is
  `SigLIP + Gemma 1 -> PaliGemma 1 -> pi0` (with pi0.5 optional); the supporting lineage is
  `SigLIP + Gemma 2 -> PaliGemma 2-pt -> PaliGemma 2-mix`.
- Both `SigLIP + Gemma -> PaliGemma` fusion jumps are part of the research. PaliGemma 1 and
  PaliGemma 2 are not consecutive steps in one causal chain.
- Share experimental grammar, controls, splits, and normalized verdicts where valid; never compare
  raw Gemma-generation weights, hidden coordinates, or language-scale effects without a separate
  compatibility gate.
- Preserve registered verdicts when post-hoc analysis finds a better explanation.
- A failed positive control yields `VOID`, not evidence for the scientific null.
- No readiness result is a scientific result.

## 2026-07-15 — Program question and priority

PARALLAX asks how the two independently fused PaliGemma bases differ, what controlled fine-tuning
writes into each, and what survives later specialization. The primary scientific arc follows
PaliGemma 1 into pi0. PaliGemma 2 is a supporting model used for matched tests and scope boundaries,
not a replacement primary and not an intermediate ancestor of pi0.

The frozen design and adversarial audit are
[`2026-07-15_parallax_spec.md`](2026-07-15_parallax_spec.md) and
[`2026-07-15_parallax_design_audit.md`](2026-07-15_parallax_design_audit.md).

## 2026-07-16 — Shared-SigLIP graft assay is uninterpretable

The first fusion-jump experiment tested native, public-parent, cross-generation-donor, and shuffled
vision states in both PaliGemma hosts. The required native image-dependent range failed in every
task for both hosts. The registered verdict is `VOID_NO_NATIVE_RANGE`.

Therefore the experiment establishes neither portability nor non-portability, remappability, or
co-adaptation. Connector repair and graft confirmation were canceled under the registered branch
rule. The fusion jumps remain part of both genealogies, but their zero-shot behavioral portability
is unanswered.

Evidence: [`2026-07-16_parallax_graft_discovery_result.md`](2026-07-16_parallax_graft_discovery_result.md)
and [`../results/parallax_graft_discovery_v1/independent_recompute.json`](../results/parallax_graft_discovery_v1/independent_recompute.json).

## 2026-07-16 — The early behavioral field separates the lineages

The sealed, independently calibrated layer-0 intervention compared a learned sensitive coherent
direction with matched-energy rotated and token-wise white controls. Each lineage froze its own
amplitude and minimum detectable effect.

- Primary PaliGemma 1: `NO_RANGE`. Both contrasts were positive, but only 0.52 and 0.60 of its
  frozen MDE.
- Supporting PaliGemma 2: `GREEN_DIRECTIONAL_RANGE`. The contrasts were 1.42 and 1.29 of its frozen
  MDE and both familywise lower bounds were positive.

This is a real lineage boundary, not a general ranking. It proves that identical experimental
grammar does not imply one shared mechanistic story. It says nothing yet about pi0.

Evidence:
[`2026-07-16_parallax_behavioral_boundary_result.md`](2026-07-16_parallax_behavioral_boundary_result.md)
and [`../results/parallax_behavioral_confirmation_v1/independent_recompute.json`](../results/parallax_behavioral_confirmation_v1/independent_recompute.json).

## 2026-07-16 — Supporting-lineage localization remains distributed or unresolved

The first PG2 prefix-position localization cell voided when its full-prefix positive control failed.
A separately frozen higher-amplitude rescue restored full-prefix range, but image slots and
prompt/BOS slots were each positive and sub-MDE; neither dominated. The honest verdict is
`DISTRIBUTED_OR_UNRESOLVED_POSITION_RANGE`.

This does not license image-semantic language, transfer to PG1 or pi0, or a broad operator atlas.

Evidence:
[`../results/parallax_pg2_localization_rescue_confirmation_v1/independent_recompute.json`](../results/parallax_pg2_localization_rescue_confirmation_v1/independent_recompute.json).

## 2026-07-16 — PG2 scalar-operator escalation fails its measurement identity

The one licensed PG2 scalar instrumentation cell reached a BF16 KL floor on orthogonal controls.
The divided finite-difference estimates therefore failed the frozen KL/VJP identity by orders of
magnitude. The verdict is `REDESIGN_KL_QUADRATIC_IDENTITY`; no bilinear block, spectrum, top-k,
PG1 replay, or atlas is licensed from this instrument.

Evidence:
[`../results/parallax_pg2_scalar_operator_confirmation_v1/independent_recompute.json`](../results/parallax_pg2_scalar_operator_confirmation_v1/independent_recompute.json).

## 2026-07-18 — The first controlled fine-tuning interface contained a token confound

The initial PG2 fine-tuning interface appeared to improve the registered semantic labels, but its
answer strings had unequal token lengths. Equal character length did not remove the problem: the
candidate token identities themselves had unequal baseline preferences. The original shared-range
claim therefore remains red and cannot be used as evidence about PG1 or a shared rule.

Evidence:
[`../results/parallax_training_interface_control_pg2_v3/token_identity_audit.json`](../results/parallax_training_interface_control_pg2_v3/token_identity_audit.json).

## 2026-07-18 — PG2 learns image-conditioned associations, but not uniformly across codebooks

A frozen replay removed global A/B/C preference with a token-prior-invariant interaction estimand.
The mapping-marginalized gain is `+0.059944` nats, with paired stratified 95% interval
`[+0.044339, +0.076174]` and balanced permutation `p=0.0001`. All three semantic classes are
positive.

The codebook gate still fails. Two rotations improve (`+0.116501`, `+0.103888`), while the rotation
with the strongest initial association regresses (`-0.040556`). The discovery verdict is
`RED_CODEBOOK_NONUNIFORM`; it does not overwrite the registered red result.

The live supporting-lineage hypothesis is that fine-tuning compresses unequal starting codebook
affinities rather than acquiring every equally valid interface uniformly. Three mappings in one
PG2 cell cannot distinguish active normalization from ceiling effects or regression to the mean.

Evidence:
[`2026-07-18_parallax_interface_interaction_result.md`](2026-07-18_parallax_interface_interaction_result.md)
and [`../results/parallax_training_interface_control_pg2_v3/interaction_metric_audit_v1.json`](../results/parallax_training_interface_control_pg2_v3/interaction_metric_audit_v1.json).

## 2026-07-18 — The matched primary interface result is still unseen

PaliGemma 1 has a clean equal-token, distinct, context-stable A/B/C interface. No scientific output
has yet been observed from its seed-17 discovery cell. This missing primary result is the shortest
test of whether PG2's aggregate-positive but codebook-nonuniform behavior is supporting-only or the
first example of a broader fusion-era learning phenomenon.

Until it runs, no paired task-range claim is licensed and the PaliGemma-1-to-pi0 story cannot borrow
PG2's positive interaction effect.

Evidence:
[`../results/parallax_scientific_coverage_audit_v1.json`](../results/parallax_scientific_coverage_audit_v1.json).

## 2026-07-18 — pi0 is an endpoint question, not a replication row

The later primary-lineage experiment asks two separate questions: whether pi0's internal PaliGemma
retains a valid text/VQA readout, and whether instruction changes measurably affect robot-native
actions under a valid task-adapted positive control. Neither question has a scientific observation
yet. Input identity, static contracts, and runner readiness do not count as endpoint evidence.

Any future pi0 result is a within-primary-lineage specialization result. It is not a direct
replication of PaliGemma 2 and must not be placed on a PG1-to-PG2 causal chain.

Design: [`2026-07-18_parallax_pi0_endpoint_gate_spec.md`](2026-07-18_parallax_pi0_endpoint_gate_spec.md).

## Current scientific state

The two lineages share several experimental forms, but they do not currently share one result
story. We have one sealed early-field separation, an uninterpretable paired graft assay, a failed
PG2 scalar instrument, and a real but nonuniform PG2 fine-tuning interaction. The clean matched PG1
fine-tuning result and every pi0 endpoint result remain unseen.

The program is incomplete. The highest-leverage next observation remains the clean primary PG1
equal-token discovery cell. Only after that result should a matched population study or later pi0
specialization claim compete for large scientific runs.

## 2026-07-19 — Artifact-level priority audit preserves the primary next cell

The frozen spec, design audit, matrix, primary-cell registration, and raw independent adjudications
were re-audited after separating the scientific record from operations. No later artifact contains a
PG1 equal-token model outcome or a pi0 endpoint observation. The earlier decision therefore stands:
the smallest experiment capable of changing the primary-lineage direction is the PaliGemma 1
seed-17 equal-token discovery cell.

The audit closes the scientific confounds before observation: processor suffix lengths are equal;
the interaction estimand removes global token preference and class difficulty; negative codebook or
semantic-class effects cannot hide inside a positive average; per-example loss removes token-count
weighting; and the fused base resets between codebooks. One seed and previously seen task items keep
every green branch discovery-only and nonpromotional.

PG2 remains a supporting boundary: its aggregate image-conditioned gain is real, but its nonuniform
codebook result cannot be copied into PG1 or used to prohibit a within-primary measurement. No broad
population is licensed by any branch of the next cell.

Evidence:
[`../results/parallax_scientific_coverage_audit_v2.json`](../results/parallax_scientific_coverage_audit_v2.json),
[`2026-07-19_parallax_science_decision_audit.md`](2026-07-19_parallax_science_decision_audit.md),
and
[`../visuals/parallax_scientific_decision_map_2026-07-19_v1.svg`](../visuals/parallax_scientific_decision_map_2026-07-19_v1.svg).

## 2026-07-19 — Primary prediction frozen before the result

Before any PG1 equal-token model output exists, the branch probabilities are frozen: 0.40 green
provisional range, 0.30 codebook-nonuniform red, 0.10 semantic-nonuniform red, 0.15 no-reliable-gain
red, and 0.05 instrument VOID. The modal prediction is green, but its combined probability is lower
than the alternatives; this is not a confident favorite.

The green world's kill observations are explicit: a nonpositive bootstrap lower endpoint,
permutation `p>0.05`, any nonpositive codebook gain, any nonpositive semantic gain, or any structural
input failure. The ledger is
[`../results/parallax_pg1_primary_prediction_ledger_v1.json`](../results/parallax_pg1_primary_prediction_ledger_v1.json).

## 2026-07-19 — Missing experiments enumerated without forcing symmetry

The full spec was mapped into fifteen experiment families across the primary fused base, supporting
fused base, and later endpoints. Only two families currently have valid observations in both fused
bases: genealogy/fusion mechanics and the early matched-energy field. Neither supplies one shared
valid scientific story—the former agrees only mechanically, while the latter explicitly separates
the lineages. The graft assay is the sole same-branch result, but that branch is `VOID` in both and
therefore cannot establish equivalence.

Ten families remain missing or unseen for program completion. Several others are correctly
`NOT_LICENSED` until range or operator gates change. This distinction prevents “not run because a
prerequisite died” from being reported as either a result or an accidental omission.

Evidence:
[`../results/parallax_experiment_coverage_matrix_v1.json`](../results/parallax_experiment_coverage_matrix_v1.json)
and
[`../visuals/parallax_experiment_coverage_matrix_2026-07-19_v1.svg`](../visuals/parallax_experiment_coverage_matrix_2026-07-19_v1.svg).
