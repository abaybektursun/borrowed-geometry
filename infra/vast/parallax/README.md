# PARALLAX on Vast.ai

This is a new, self-contained execution stack for PARALLAX. It does not import,
build on, or modify the repository's Modal or AWS MLOps. The only compute
provider is Vast.ai and the only accelerator selected by this control plane is
one all-region, on-demand H100.

## Refusal boundary

- The market audit is read-only and writes a sanitized decision record.
- H100-local disk is disposable scratch. The persistent Vast volume is the
  system of record for large artifacts.
- A 15 GB disposable volume rehearsal must prove create, attach, write,
  checksum, detach/re-attach, restore, and delete behavior before the durable
  research volume is created.
- The first two truth-sprint stages form a hard six-H100-hour preflight
  envelope. Crossing hour six requires a valid, content-hashed `GO` packet.
- Startup installs nothing. Any package or CUDA mismatch is a failed image and
  stops before a model or dataset is loaded.
- The dashboard remains `NO_GO_H100` until the active 4 TB Vast volume contains
  both the hashed Linux runtime and the complete, exact-revision model cache.

## Local read-only audit

```bash
python -m infra.vast.parallax.live_audit \
  --output studies/lineage/cross-lineage/results/readiness/vast_market.json
```

The command searches every region and chooses the lowest current Vast
`dph_total` among verified, reliable, available one-H100 offers with at least
500 GB scratch. The offer is always re-queried immediately before creation;
offer IDs are observations, never configuration.

## Immutable image

The Dockerfile pins the Vast CUDA image by OCI digest and every PARALLAX
top-level dependency exactly. The Vast SSH-capable CUDA base itself is
pinned by its linux/amd64 digest; dependencies are delivered either in the
built OCI image or as one content-addressed bundle built once on the persistent
gateway. Installing or downloading packages on the H100 is forbidden. The runtime is not launchable until
its digest, full `pip freeze`, `pip check`, H100 smoke output, and PG1/PG2 model
contract checks are captured in readiness evidence.

The one-command H100 action is deliberately limited to environment, mounted
storage, and already-cached model verification:

```bash
python -m infra.vast.parallax_run \
  --matrix studies/lineage/cross-lineage/config/parallax_matrix.yaml \
  --lock infra/vast/parallax/requirements.lock \
  --cache-root /parallax/cache/huggingface \
  --transfer-receipt /workspace/parallax/evidence/inbound-transfer.json \
  --model-cache-manifest /workspace/parallax/evidence/model_cache_2026-07-15.json \
  --instance-id "$VAST_CONTAINER_ID" \
  --output /parallax/evidence/h100-preflight.json \
  --require-h100
```

It has a hard 30-minute ceiling, performs no science, and contains no download
path. A cache miss is a refusal, not a reason to install on the H100.

Vast volumes are machine-local. The cheapest all-region H100 is therefore fed
from the volume through a temporary cheap same-machine gateway and Vast's
instance-to-instance copy. The preflight re-hashes every copied model file; its
output is copied back and verified on the durable volume before the smoke can
turn green.
