# Storage rehearsal incident — 2026-07-15

Status: **RED / account clean / no H100 rented**.

Three paid rehearsal attempts were made against a disposable 15 GB Vast local volume. All stopped
before an instance attachment:

1. Mutation `--raw` emitted an empty body under Vast CLI 0.5.0. The control plane was changed to use
   raw JSON only for read calls and parse the documented `Created./Started.` mutation forms.
2. Vast rejected the volume label because it contained hyphens. It was changed to an
   underscore-only label.
3. Volume creation succeeded, but Vast returned `{"success": true, "volume_name": "V.45040105"}`
   rather than `new_contract`. The parser did not recognize the ID, so its first cleanup report was
   incorrectly green. A direct account audit found the unattached volume and it was immediately
   deleted; a second audit verified zero owned instances and zero owned volumes.

Corrective control:

- parse both `new_contract` and `V.<id>` forms;
- snapshot baseline volume and instance IDs before mutation;
- after `finally`, query the account and delete any newly created rehearsal-labeled orphan even if
  response parsing failed;
- mark cleanup red if the account-level verification cannot prove absence.

The bytes-persist-across-re-attachment claim remains **UNTESTED**. The durable-store gate and H100
launch remain `NO_GO` until a fresh rehearsal completes two attach cycles and exact restore.
