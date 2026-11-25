# PARALLAX π0 P2 text-image packaging amendment v2

Status: frozen before independent pixel-body audit  
Scope: runtime packaging identity only  
Scientific selection, prompts, labels, candidates, donors, and split: unchanged

## Why this amendment exists

The one-shot Linux materializer falsified the registered prediction that ten historical manifest
PNGs would reproduce byte-for-byte. Zero of ten compressed byte counts or PNG SHA-256s matched.
That result remains red and cannot be rewritten.

The mismatch separates three identities that the historical manifest had bundled together:

1. semantic identity: task, split, source repository/revision/index, prompt, target, candidates;
2. decoded image identity: the 224×224 RGB pixel tensor supplied to the processor;
3. container identity: the exact compressed PNG bytes.

PARALLAX behavior depends on the first two. The third remains essential provenance and durability
metadata, but platform-dependent PNG compression must not silently stand in for decoded pixels.

## Frozen successor question

Do the ten already-durable Linux candidate PNG versions exactly encode the pixels independently
reconstructed from the frozen official Fashion-MNIST train IDX versions under the frozen transform?

This is a new packaging-adjudication question. It does not rescue or rerun the failed byte gate.

## Independent audit contract

The auditor must import none of the producer or first controller code. On a fresh bounded cloud CPU,
it must read only these exact immutable S3 versions:

- the official train-images IDX gzip recovered by the first worker;
- the official train-labels IDX gzip recovered by the first worker;
- the exact Pillow 12.1.1 CPython 3.12 Linux wheel recovered by the first worker;
- the ten candidate PNG versions recovered by the first worker.

It must verify every version ID, byte count, full-body SHA-256, and encryption before use. It must
install Pillow only from the recovered exact wheel with no index and no dependencies. It must never
request the Fashion-MNIST test source, confirmation data, a model, a simulator, or a GPU.

For each of the ten pre-output-frozen semantic items, independently written code must:

1. recompute the item ID from the exact task, split, source identity, prompt, target, and candidates;
2. verify the source label at the frozen train index;
3. compute the raw 28×28 byte SHA-256;
4. independently apply `L → RGB → 224×224 BICUBIC` with Pillow 12.1.1;
5. compute the reconstructed decoded-RGB SHA-256;
6. open the exact candidate PNG version, convert it to RGB, and compute its decoded-RGB SHA-256;
7. compare all three hashes with the first worker receipt without importing its implementation.

## Precommitted verdicts

`GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT` requires all of the following:

- 13/13 exact S3 input versions pass size, SHA-256, and encryption checks;
- 10/10 semantic item IDs, labels, and source indices recompute exactly;
- 10/10 independently recomputed raw 28×28 SHA-256s equal the banked first-worker values;
- 10/10 independently reconstructed decoded-RGB SHA-256s equal both the exact candidate PNG decode
  and the banked first-worker decoded-RGB values;
- confirmation, model, simulator, GPU, laptop-body, and retry counters are zero;
- the audit result becomes an immutable encrypted S3 version before immediate shutdown;
- the controller reads back the small result, verifies it independently, terminates the instance,
  deletes the reaper, and proves AWS and Vast zero.

Any failed identity, hash, readback, firewall, durability, or cleanup condition is `RED`; the ten
candidate images remain unlicensed and no replacement job is automatic. A missing instrument or
cloud/provider failure is `VOID`, also with no automatic retry.

## Claim boundary if green

A green audit licenses one new runtime image manifest binding the ten Linux candidate PNG keys,
version IDs, compressed SHA-256s, raw-pixel SHA-256s, and decoded-RGB SHA-256s. It does not make the
historical PNG byte prediction green. It does not authorize model loading, π0 evaluation, LIBERO,
confirmation, H100 creation, training, preservation, transfer, or any scientific endpoint claim.

The historical manifest remains the semantic-selection provenance record. The new manifest becomes
the exact Linux runtime-package record. Both are retained; neither overwrites the other.
