# π0 text-image pixel audit operations

Operational record only. Scientific interpretation belongs outside this file.

## 2026-07-19 readiness

- Run ID: `parallax-pi0-p2-text-image-pixel-audit-v1`
- Provider envelope: one `t3a.small` EC2 Spot CPU, 8 GB encrypted ephemeral root,
  ten-minute OS shutdown, fifteen-minute independent reaper, no automatic retry.
- Input envelope: 13 exact existing S3 versions, 33,621,125 body bytes; no public dataset,
  wheel, or candidate-image body request and no laptop body transfer.
- Output envelope: one immutable pixel-audit receipt plus small control/log/status objects; zero
  image object creation or rewrite.
- Worker implementation imports neither the image producer nor its first controller. The launcher
  imports only the shared, pre-existing EC2/S3 lifecycle controller.
- Corrected before live rehearsal: exact-version readback and full-hash verification of the audit
  receipt are now required inside the worker before terminal status and shutdown.
- Corrected before live rehearsal: the compact control document is deterministically gzip-compressed
  before user-data embedding. Rendered user data is 14,040 bytes, leaving 2,344 bytes below the EC2
  raw limit.
- Focused planted suite: 36/36 passed.
- Full PARALLAX suite: 666/666 passed.
- Paid authorization remains off under execution freeze v133. No instance or schedule was created.

## 2026-07-19 live no-create

- Receipt: `infra/aws_parallax/operations/readiness/parallax_pi0_text_image_pixel_audit_no_create_v1.json`
- Status: `GREEN_PI0_TEXT_IMAGE_PIXEL_AUDIT_NO_CREATE`.
- 13/13 exact-version S3 HEADs passed size, full-object checksum, encryption, and metadata checks;
  aggregate bytes were 33,621,125 and body bytes read were zero.
- Destination prefix had zero prior object or delete-marker history.
- Existing worker role and bucket protections passed without IAM, SSM, or S3 mutation.
- Live `t3a.small` Spot price was $0.0084/hour under the frozen $0.012/hour ceiling.
- Rendered shell syntax and the exact EC2 construction DryRun passed.
- Mutation counters were all zero. Post-checks found zero PARALLAX AWS instances, zero PARALLAX
  schedules, zero Vast instances, and zero Vast volumes.

## 2026-07-19 one-shot terminal state

- The single authorized attempt is terminal `VOID_INSTRUMENT_COMPACT_DEPENDENCY_ROW_INDEX`.
- All 13 exact input versions passed recovery before the embedded auditor failed. No pixel comparison
  ran and no pixel-audit receipt was created, so the runtime image package remains unlicensed.
- Root cause: the compressed control redesign changed dependency rows to five fields while one
  independent Python consumer still selected positional field index five. The correct local-path
  field was index four.
- No image object was created or rewritten. No confirmation, model, simulator, GPU, or Vast operation
  occurred. The instance terminated and the independent reaper was deleted; AWS and Vast are zero.
- The consumed one-shot was not retried.
- The control schema has since been converted from positional arrays to named compact fields on both
  sides. The corrected focused suite is 36/36 and the corrected full suite is 666/666. This correction
  does not authorize another paid attempt.
- Terminal adjudication: `infra/aws_parallax/operations/results/parallax_pi0_text_image_pixel_audit_v1/controller-adjudication.json`.
