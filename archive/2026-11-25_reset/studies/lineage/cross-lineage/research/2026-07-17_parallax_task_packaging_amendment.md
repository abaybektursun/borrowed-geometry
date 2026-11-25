# PARALLAX task packaging amendment — pre-science

Status: **FROZEN BEFORE ANY PARALLAX SCIENCE RUN**  
Scope: task payload serialization only; task semantics, splits, sources, and confirmation firewall unchanged.

The original task bank was serialized on macOS. Two independent Linux cloud materializations from
the exact pinned dataset revisions reproduced the same 4,096 item identities, split counts,
confirmation seal, and leakage audit, but not the original optimized-PNG file bytes. Replaying the
original Pillow 12.1.1 version in an isolated Linux overlay produced the same Linux bytes as Pillow
12.3.0, isolating the difference to platform packaging rather than task selection.

The admissible cloud package is therefore frozen by two separate layers:

1. Logical task identity: semantic items SHA-256
   `61cbd91498c0a6d16c8bcdf724bf9c978dd003d4d2aad7a3bd6f9394d4d93455`.
   This is computed from every original JSONL row after removing only `image_sha256` and
   `image_bytes`; image paths, item IDs, prompts, targets, candidates, source identities, and all
   extra fields remain bound.
2. Linux cloud package identity: the exact content, audit, items JSONL, and decoded-pixel hashes
   captured by `parallax-task-cache-v5`. A fresh independent materialization must reproduce every
   hash before atomic promotion to the persistent volume.

Frozen cloud fingerprints for the promotion gate:

- content: `849d96729ce30c05771d7ec262c62f868b3c2cf0632e734f031506564d10f34f`
- audit: `388bdcdf07ad8044f94313b05fb04571006bb777081a247603e3321c6224eadb`
- items JSONL: `bfca446090da9d3ed66cd041ad38d1a953b7f2876c8f32c348ebef887c80f3ae`
- decoded pixels: `4132cee97a1a081846c958aa51f7cba3d6abeaf989df1297dbb374ac7ab36bd6`
- total items/images/image bytes: `4096 / 2560 / 50080067`

This amendment does not retroactively treat the original and Linux PNG files as byte-identical. It
explicitly records a platform repackaging boundary while preserving logical task identity. No
confirmation item has been evaluated, no model has been loaded, and no scientific invocation has
occurred. Any failure of the independent promotion replay remains a hard H100 NO-GO.
