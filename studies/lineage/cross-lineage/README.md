# Cross-lineage studies

This directory holds studies whose scientific unit is the relationship between the two firewalled
PaliGemma lineages. Direct language-weight or hidden-vector comparisons across Gemma generations are
not permitted. Cross-lineage results compare normalized quantities, causal verdicts, and effect
sizes, except where an explicit coordinate-compatibility gate authorizes a shared vision-tower
analysis.

Current design:

- [`research/2026-07-15_parallax_spec.md`](research/2026-07-15_parallax_spec.md) — paired two-parent
  fusion, controlled fine-tuning, susceptibility, dynamics, causal adaptation, and access/recovery.
- [`research/2026-07-15_parallax_design_audit.md`](research/2026-07-15_parallax_design_audit.md) —
  adversarial audit, corrected confounds, 72-hour truth sprint, and big-run launch standard.
- [`config/parallax_matrix.yaml`](config/parallax_matrix.yaml) — machine-readable execution matrix
  for the one-H100 Vast.ai run.
- [`config/parallax_launch_packet.template.yaml`](config/parallax_launch_packet.template.yaml) —
  mandatory evidence packet for any stage above the big-run threshold; defaults to `NO_GO`.
- [`research/figs/parallax_lineage_gate.svg`](research/figs/parallax_lineage_gate.svg) — visual
  genealogy/firewall checkpoint: both fusion shells are config-compatible, while exact ancestry and
  forward parity remain unproven until the gated H100 preflight.
- [`research/figs/parallax_state_after_lifecycle_audit.svg`](research/figs/parallax_state_after_lifecycle_audit.svg)
  — current two-lineage scientific state, highest-value missing results, and the paid-compute safety
  wall after the Vast lifecycle audit.
- [`research/figs/parallax_lifecycle_v6_failure_anatomy.svg`](research/figs/parallax_lifecycle_v6_failure_anatomy.svg)
  — the one-shot v6 sequence, exact $0.08 invoice, four named lifecycle seams, and the locked v3
  remediation stack.
- [`visuals/parallax_lineage_scoreboard_2026-07-18_v1.svg`](visuals/parallax_lineage_scoreboard_2026-07-18_v1.svg)
  — current primary/supporting lineage scoreboard, observed differences, missing shared-range gate,
  and the market-blocked next decisive PG1 cell.

The PARALLAX design is frozen as `parallax-design-v1`. It runs only in its dedicated
`science/parallax` worktree and may not read STENCIL confirmation outputs while choosing tasks or
thresholds. H100 science remains separately gated by the runtime smoke and launch packets.

Executed state on 2026-07-16:

- paired G1 is green for the primary `SigLIP + Gemma-1 -> PaliGemma-1 -> pi0` rail (with pi0.5 as
  an extension) and the supporting `SigLIP + Gemma-2 -> PaliGemma-2-pt -> PaliGemma-2-mix` rail;
- the shared-SigLIP zero-shot graft discovery is `VOID_NO_NATIVE_RANGE` in both hosts, so no
  portability, remappability, or co-adaptation verdict is licensed;
- connector repair, graft confirmation, and shared-vision bridge extensions are canceled under the
  frozen branch rule;
- the independently calibrated, sealed behavioral-MDE assay separates the rails at early language
  layer 0: primary PaliGemma-1 is `NO_RANGE`, while supporting PaliGemma-2 is
  `GREEN_DIRECTIONAL_RANGE` after beating both matched-energy nulls by its own frozen MDE;
- the primary prediction fleet is canceled at that site. The supporting result licenses only a
  limited, locally validated localization test—not a shared operator atlas or a cross-Gemma raw
  comparison;
- that PG2-only prefix-position localization assay is `VOID_NO_FULL_PREFIX_REPLICATION` at its
  independently selected `0.0003` amplitude: the full-prefix positive control failed both frozen
  null gates, so no image-slot or prompt/BOS location claim and no G2 escalation is licensed;
- this VOID does not reverse the earlier PG2 green result at `0.001`. One separately frozen
  `0.001` rescue on a wholly fresh panel was the only licensed way to reopen localization;
- that one-shot rescue is now `DISTRIBUTED_OR_UNRESOLVED_POSITION_RANGE`: full-prefix sensitive
  perturbations beat both nulls above the conservative MDE, while image slots and prompt/BOS slots
  are each positive but sub-MDE and neither dominates;
- this supporting-lineage result licenses one full-prefix scalar G2 instrumentation cell only. It
  does not reopen PG1, transfer to pi, license image-semantic language, or authorize an operator
  atlas.
- that one scalar cell is now `REDESIGN_KL_QUADRATIC_IDENTITY`: all mechanics passed, but the seven
  orthogonal controls sit on an approximately constant BF16 KL floor, so divided finite
  differences fail the frozen KL/VJP identity by orders of magnitude;
- the sensitive direction's upper-amplitude Fisher/VJP agreement is a useful redesign clue, not a
  passed result. Under the frozen branch rule the operator escalation closes here: no bilinear
  block, PG1 replay, spectrum, top-k extraction, or atlas is licensed.

The result packet, independent recomputation, and visual gate are under
[`results/parallax_graft_discovery_v1`](results/parallax_graft_discovery_v1/).
The behavioral calibration, arm freeze, raw confirmation, independent recomputation, and normalized
visual are under [`results/parallax_behavioral_calibration_v1`](results/parallax_behavioral_calibration_v1/)
and [`results/parallax_behavioral_confirmation_v1`](results/parallax_behavioral_confirmation_v1/).
The latter also contains a provenance audit correcting “items read” to 128 metadata rows parsed and
32 images/items evaluated; the result remains sealed, but the other 96 rows cannot be reused as a
new confirmation reserve.
The PG2 localization calibration, frozen arms, sealed confirmation, independent recomputation,
result memo, and visual are under
[`results/parallax_pg2_localization_calibration_v1`](results/parallax_pg2_localization_calibration_v1/)
and
[`results/parallax_pg2_localization_confirmation_v1`](results/parallax_pg2_localization_confirmation_v1/).
The fixed-`0.001` rescue preflights, raw confirmation, independent recomputation, result memo, and
visual are under
[`results/parallax_pg2_localization_rescue_preflight_v1`](results/parallax_pg2_localization_rescue_preflight_v1/)
and
[`results/parallax_pg2_localization_rescue_confirmation_v1`](results/parallax_pg2_localization_rescue_confirmation_v1/).
The scalar design/freeze, RTX and H100 no-science gates, raw sealed result, independent
recomputation, diagnostic visual, and result memo are under
[`results/parallax_pg2_scalar_operator_preflight_v1`](results/parallax_pg2_scalar_operator_preflight_v1/)
and
[`results/parallax_pg2_scalar_operator_confirmation_v1`](results/parallax_pg2_scalar_operator_confirmation_v1/).

Current state after execution freeze v119:

- PG2's clean equal-token interface cell has aggregate token-prior-invariant association gain
  `+0.059944` (`p=0.0001`), but one of three codebooks moves backward; the honest discovery verdict
  is `RED_CODEBOOK_NONUNIFORM`, and the original registered result remains red/nonpromotable;
- PG1's processor-only gate proves a clean equal-token interface, but two exact H100 attempts ended
  in provider faults before job release. Its scientific outcome is still `UNSEEN`;
- the next decisive cell remains the unchanged primary PG1 seed-17 discovery cell. Launch packet v5
  is mechanically valid but unlicensed because the live cheapest eligible non-quarantined H100 was
  `$2.57111/h`, above the frozen `$2.25/h` ceiling;
- AWS S3 is the sole durable store, Vast persistent volumes are forbidden, and live state is zero
  instances and zero volumes. Any future attempt requires a fresh complete no-create green plus a
  separate one-shot execution freeze.

While that paid gate remains red, the weight-free π0 endpoint P0 is now green. Its frozen design,
pure-Python instrument, all-branch fixtures, and readiness receipt are respectively
[`research/2026-07-18_parallax_pi0_endpoint_gate_spec.md`](research/2026-07-18_parallax_pi0_endpoint_gate_spec.md),
`infra/vast/parallax/pi_endpoint_instrument.py`, and
[`results/readiness/parallax_pi0_endpoint_gate_p0_readiness_v1.json`](results/readiness/parallax_pi0_endpoint_gate_p0_readiness_v1.json).
It separates the internal text/VQA route from the robot-native route and authorizes no model read,
simulator, H100, endpoint claim, or paid action. The current teaching view is
[`visuals/parallax_pi0_endpoint_gate_v1.svg`](visuals/parallax_pi0_endpoint_gate_v1.svg).

The π0 P1/P1b static contract is now exact. The robot-control alias resolves to immutable
`lerobot/pi0_libero_finetuned_v044@45dcc8fc...`; the exact `hf-libero 0.1.4` wheel passes all 469
`RECORD` identities; exact live source wiring proves ten ordered task IDs in each of four suites;
and both normalization sidecars decode to the same 90 finite tensors. No upstream source commit is
invented—the wheel is the runtime identity—and the checkpoint remains an instrument control, not a
primary-lineage edge. The deterministic P2 robot task, donor instruction, and hash-derived seeds are
frozen. Exact S3 model inputs are now green; P2 remains locked on a transitive runtime build,
text/VQA discovery items, and the real-model runner. Raw P1 and P1b evidence is under
[`results/parallax_pi0_endpoint_metadata_p1_v2`](results/parallax_pi0_endpoint_metadata_p1_v2/) and
[`results/parallax_pi0_endpoint_artifact_p1b_v1`](results/parallax_pi0_endpoint_artifact_p1b_v1/);
the current adjudication and teaching view are
[`results/readiness/parallax_pi0_endpoint_artifact_p1b_v1_adjudication.json`](results/readiness/parallax_pi0_endpoint_artifact_p1b_v1_adjudication.json)
and [`visuals/parallax_pi0_artifact_p1b_v1.svg`](visuals/parallax_pi0_artifact_p1b_v1.svg).

The latest read-only primary PG1 market recheck is still NO-GO: after exact suitability and
quarantine filtering, the literal cheapest all-region H100 was `$2.69778/h`, above the unchanged
`$2.25/h` ceiling. No resource or claim was created; the receipt is
[`results/readiness/parallax_pg1_primary_interface_control_market_gate_v6.json`](results/readiness/parallax_pg1_primary_interface_control_market_gate_v6.json).

The π0 P2 model inputs are now exact and durable: 13 immutable S3 versions / 21,017,202,151 bytes.
The one-shot CPU worker validated all frozen source identities, used managed multipart upload for
the 14.0 GB and 7.0 GB weights, deleted source scratch, downloaded every exact S3 version in full,
and proved the same 21,017,202,151 bytes by SHA-256 recovery. A separate 13-version audit passed;
the prefix has zero delete markers and zero incomplete multipart uploads. The worker shut down
immediately, AWS and Vast returned to zero, no GPU/model/simulator/output was touched, and compute
was approximately `$0.00331` (`$0.00931` including the whole frozen root-disk upper bound). The
input audit, spec, plants, no-create, raw result, independent recomputation, and adjudication are
[`results/readiness/parallax_pi0_p2_dependency_inventory_audit_v1.json`](results/readiness/parallax_pi0_p2_dependency_inventory_audit_v1.json),
[`config/parallax_pi0_p2_model_s3_stage_v1.json`](config/parallax_pi0_p2_model_s3_stage_v1.json),
[`results/readiness/parallax_pi0_p2_model_stage_planted_tests_v1.json`](results/readiness/parallax_pi0_p2_model_stage_planted_tests_v1.json),
[`results/readiness/parallax_pi0_p2_model_stage_no_create_v1.json`](results/readiness/parallax_pi0_p2_model_stage_no_create_v1.json),
[`results/parallax_pi0_p2_model_s3_stage_v1`](results/parallax_pi0_p2_model_s3_stage_v1/),
[`results/readiness/parallax_pi0_p2_model_stage_v1_independent_recomputation.json`](results/readiness/parallax_pi0_p2_model_stage_v1_independent_recomputation.json),
and
[`results/readiness/parallax_pi0_p2_model_stage_v1_adjudication.json`](results/readiness/parallax_pi0_p2_model_stage_v1_adjudication.json).
This is input readiness only. P2 is still locked on the exact π0+LIBERO runtime, text/VQA manifest,
real-model runner, non-H100 rehearsal, and a separate execution freeze. The current teaching view
is [`visuals/parallax_pi0_staging_gate_v1.svg`](visuals/parallax_pi0_staging_gate_v1.svg).

The P2 text/VQA semantic panel is now independently frozen: one lowest-hash Fashion-MNIST discovery
item from each of ten pre-existing labels, with a task-local cross-label cyclic image-donor
bijection. Independent code streamed all 3,072 physically separated train/discovery rows and
reproduced the ten selected items and all three panel hashes exactly. No image body, confirmation
item, endpoint output, model, simulator, GPU, or paid resource was opened. Exact Linux image bodies
and immutable S3 versions remain pending before H100 use; the adjudication and teaching view are
[`results/readiness/parallax_pi0_p2_text_discovery_manifest_v1_adjudication.json`](results/readiness/parallax_pi0_p2_text_discovery_manifest_v1_adjudication.json)
and [`visuals/parallax_pi0_text_panel_freeze_v1.svg`](visuals/parallax_pi0_text_panel_freeze_v1.svg).

The one-shot ten-image cloud stager completed mechanically, but its registered byte-identity gate is
red. Pinned Linux/Pillow produced ten durable PNGs totaling 128,190 bytes versus the historical
manifest's 126,855; zero of ten byte counts or PNG SHA-256s match. The run is therefore preserved as
`RED_PRE_REGISTERED_PNG_BYTE_IDENTITY_GATE`, not rewritten after output. All three dependency and ten
image versions nevertheless passed source integrity, deletion, exact-version recovery, service
checksum, encryption, and metadata gates; the worker terminated immediately and both clouds are
zero. An independent body-free metadata audit verifies all thirteen immutable versions and retains
the narrower verdict
`RED_REGISTERED_PNG_BYTES_GREEN_DURABLE_LINUX_CANDIDATE_PIXEL_EQUIVALENCE_UNPROVEN`. The complete
suite is now 630/630. No endpoint may consume the candidates until a separately frozen cloud body
audit independently recomputes raw and decoded RGB hashes. Evidence is
[`config/parallax_pi0_p2_text_image_s3_stage_v1.json`](config/parallax_pi0_p2_text_image_s3_stage_v1.json),
[`results/readiness/parallax_pi0_p2_text_image_stage_planted_tests_v1.json`](results/readiness/parallax_pi0_p2_text_image_stage_planted_tests_v1.json),
[`results/readiness/parallax_pi0_p2_text_image_stage_no_create_v1.json`](results/readiness/parallax_pi0_p2_text_image_stage_no_create_v1.json),
[`results/readiness/parallax_pi0_p2_text_image_stage_v1_independent_metadata_audit.json`](results/readiness/parallax_pi0_p2_text_image_stage_v1_independent_metadata_audit.json),
and [`visuals/parallax_pi0_png_packaging_boundary_v1.svg`](visuals/parallax_pi0_png_packaging_boundary_v1.svg).

The evidence-bound coverage audit is
[`results/parallax_scientific_coverage_audit_v1.json`](results/parallax_scientific_coverage_audit_v1.json).
