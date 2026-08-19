# Cross-lineage studies

PARALLAX studies two related but firewalled model lineages:

- Primary: `SigLIP + Gemma 1 -> PaliGemma 1 -> pi0`, with pi0.5 optional.
- Supporting: `SigLIP + Gemma 2 -> PaliGemma 2-pt -> PaliGemma 2-mix`.

Both `SigLIP + Gemma -> PaliGemma` fusion jumps are part of the science. PaliGemma 1 and
PaliGemma 2 are not consecutive models in a single causal chain. The lineages may share question
grammar, task construction, controls, and normalized verdicts; direct cross-generation comparisons
of language weights, hidden coordinates, or raw effect scales are prohibited unless separately
licensed.

## Scientific record

- [`research/2026-07-15_parallax_spec.md`](research/2026-07-15_parallax_spec.md) — frozen questions,
  branch rules, and claim gates.
- [`research/2026-07-15_parallax_design_audit.md`](research/2026-07-15_parallax_design_audit.md) —
  adversarial confound audit and minimum-decisive ordering.
- [`research/2026-07-16_parallax_research_journal.md`](research/2026-07-16_parallax_research_journal.md)
  — science-only chronological journal.
- [`results/parallax_scientific_coverage_audit_v2.json`](results/parallax_scientific_coverage_audit_v2.json)
  — evidence-bound coverage and missing-result audit.
- [`visuals/parallax_scientific_decision_map_2026-07-19_v1.svg`](visuals/parallax_scientific_decision_map_2026-07-19_v1.svg)
  — primary/supporting evidence and next-decision map.
- [`visuals/parallax_experiment_coverage_matrix_2026-07-19_v1.svg`](visuals/parallax_experiment_coverage_matrix_2026-07-19_v1.svg)
  — experiment-by-experiment lineage coverage and missing-science matrix.

Infrastructure, cloud lifecycle, durability, packaging, and cost records are deliberately excluded
from this directory's narrative. They are maintained under `infra/aws_parallax/operations/` and do
not count as scientific progress.

## Results so far

### Fusion jump

The paired shared-SigLIP graft assay is `VOID_NO_NATIVE_RANGE` in both hosts. Neither host supplied
the native image-dependent positive-control range required to interpret graft performance.
Portability, non-portability, remappability, and co-adaptation are therefore unresolved.

Evidence:
[`research/2026-07-16_parallax_graft_discovery_result.md`](research/2026-07-16_parallax_graft_discovery_result.md).

### Early behavioral field

The sealed, independently calibrated layer-0 assay separates the lineages:

- PaliGemma 1 primary: `NO_RANGE` at its frozen cell.
- PaliGemma 2 supporting: `GREEN_DIRECTIONAL_RANGE` at its frozen cell.

This is a scope boundary, not a general model ranking. The raw effects are not on one shared
Gemma-generation scale.

Evidence:
[`research/2026-07-16_parallax_behavioral_boundary_result.md`](research/2026-07-16_parallax_behavioral_boundary_result.md).

### Supporting PG2 mechanism

The PG2 localization rescue is `DISTRIBUTED_OR_UNRESOLVED_POSITION_RANGE`: full-prefix range is
present, but image and prompt/BOS partitions are each sub-MDE and neither dominates. Its scalar
operator escalation is `REDESIGN_KL_QUADRATIC_IDENTITY` because the BF16 KL floor invalidates the
finite-difference identity.

The controlled fine-tuning interface contains a token-prior-invariant image-conditioned gain of
`+0.059944` nats (95% interval `[+0.044339, +0.076174]`, permutation `p=0.0001`). Acquisition is
not uniform across the three admissible codebooks: two improve and one regresses. The preserved
verdict is `RED_CODEBOOK_NONUNIFORM`, not a promoted shared-range result.

Evidence:
[`research/2026-07-18_parallax_interface_interaction_result.md`](research/2026-07-18_parallax_interface_interaction_result.md).

### Primary PG1 and pi0

The matched clean PG1 equal-token interface has no observed scientific outcome yet. No paired
fine-tuning rule may be claimed until that primary result exists.

The pi0 endpoint is a later-specialization question on the primary lineage. Its text/VQA-retention
and robot-native instruction-sensitivity outcomes are both unseen. Mechanical preparation does not
count as endpoint evidence, and pi0 is not a PG2 replication row.

Design:
[`research/2026-07-18_parallax_pi0_endpoint_gate_spec.md`](research/2026-07-18_parallax_pi0_endpoint_gate_spec.md).

## Highest-leverage next science

The next decisive observation is the unchanged PaliGemma 1 seed-17 equal-token discovery cell. It
tests the clean primary-lineage counterpart before any matched population expansion or pi0 endpoint
claim. It is discovery-only and cannot by itself promote a general law.

Current program status: incomplete. The two lineages share experimental forms, but the observed
scientific stories already differ and must remain separately stated.
