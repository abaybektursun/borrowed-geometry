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

## 2026-07-19 corrected v2 no-paid readiness

- The predecessor is classified as a mechanical auditor defect: it failed while decoding a compact
  dependency control row, before any semantic, raw-pixel, or decoded-pixel comparison began.
- Fresh run identity: `parallax-pi0-p2-text-image-pixel-audit-v2`; the consumed v1 prefix and claim
  are not reused.
- The semantic manifest, ten item IDs, donor map, exact Fashion-MNIST train indices, first-worker raw
  hashes, decoded-RGB hashes, transform, and packaging estimand are byte-identical to v1.
- Compact control rows now use named fields on producer and consumer sides. No positional dependency
  index remains.
- Corrected focused suites: 43/43 passed. Complete PARALLAX suite: 682/682 passed.
- Paid action remains off. The next permitted action is a live no-create rehearsal only.

## 2026-07-19 corrected v2 live no-create

- Status: `GREEN_PI0_TEXT_IMAGE_PIXEL_AUDIT_NO_CREATE`.
- 13/13 exact input-version HEADs passed size, full SHA-256 checksum, AES256, and metadata checks;
  aggregate bytes were 33,621,125 and body reads were zero.
- The fresh v2 S3 prefix has zero version or delete-marker history.
- The exact rendered named-field worker is syntax-green at 14,289 bytes, leaving a 2,095-byte EC2
  user-data margin.
- Live `t3a.small` Spot was `$0.0084/hour`, below the frozen `$0.012/hour` ceiling; the exact EC2
  construction DryRun passed.
- Every mutation counter is zero. AWS and Vast are zero.
- The package remains unlicensed until a separately frozen, successful exact-body v2 audit. No such
  paid authority was created here.
