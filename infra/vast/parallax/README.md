# PARALLAX on Vast.ai

This is a new, self-contained execution stack for PARALLAX. It does not import,
build on, or modify the repository's Modal or AWS MLOps. The only compute
provider is Vast.ai and the only accelerator selected by this control plane is
one all-region, on-demand H100.

## Refusal boundary

As of execution freeze v6, every older manual launch path is revoked. Research
compute is `NO_GO` until the lifecycle live rehearsal is green. The guarded
launcher selects the live offer itself; it does not accept offer IDs from a
caller, and future H100 scopes therefore use the literal cheapest suitable
all-region H100 visible at the moment of creation.

Both execution-freeze-v8 claims were consumed by lifecycle v6. The proof failed
closed and its diagnostic reattach recovered the exact receipt, but normal
durable teardown did not pass. Execution freeze v9 therefore revokes launch,
inspection, retry, research, inference, training, and optimizer work.

The locked v3 design readies the cheap volume gateway before creating any H100,
uses an exact-ID dedicated relay key accepted by Vast's SSH proxy, reads the
per-instance API credentials injected inside each container, probes both keys
read-only before emitting a supervisor heartbeat, tolerates fewer than 30
seconds of transient lease failure, and gives the paid worker a nonrenewable
120-second pre-arm deadline. These controls are locally planted, not yet live-
proven.
The historical `storage_rehearsal` module is also hard-revoked at its function
and low-level mutation boundaries, so its old phrase cannot bypass this gate.

Every created instance gets two provider-side guards in its on-start command:
a 90-second bootstrap orphan guard and an absolute runtime TTL. Both retry their
bounded provider API request until it succeeds. Once SSH is genuinely ready,
the local launcher renews a five-second bootstrap lease; a stale lease triggers
the provider action, while a permanent sentinel is written only after the cheap
persistent-volume gateway arms its detached supervisor. While the job runs,
atomic artifacts are mirrored to the volume every 0.5--5 seconds and an
independent process watches a heartbeat that does not share the artifact-copy
thread.

The terminal ordering is fixed:

1. Verify required sentinels and a content-addressed manifest on the volume.
2. Request worker `STOP` so compute billing ends.
3. Request worker `DESTROY` to remove scratch storage.
4. Fsync the lifecycle receipt to the volume.
5. Destroy the gateway from its per-instance API key.

If durability is unproven, the system never destroys the only copy: it stops
the worker and preserves its disk. If the supervisor hangs or dies, the
detached watchdog stops the worker and destroys the gateway. If both control
processes fail, the provider guards act without a laptop or account-wide API
key. An unexpected Python exception requests `STOP` immediately rather than
waiting for either fallback.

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
  --cache-hydration-receipt /workspace/parallax/evidence/cache-hydration.json \
  --model-cache-manifest /workspace/parallax/evidence/model_cache_2026-07-15.json \
  --instance-id "$VAST_CONTAINER_ID" \
  --output /parallax/evidence/h100-preflight.json \
  --require-h100
```

It has a hard 30-minute ceiling, performs no science, and contains no download
path. A cache miss is a refusal, not a reason to install on the H100.

The measured direct-SSH rate would take hours to move the complete cache. After
the runtime and small immutable inputs arrive from the durable gateway, a
separate no-science command may hydrate only the exact pinned revisions from
Hugging Face into H100 scratch. It verifies every byte against the durable
manifest. Successful preflight writes `.parallax_cache_gate.json`; hydration
refuses to run if that marker exists, enforcing the frozen ban on downloads
after the cache gate.

Vast volumes are machine-local. The cheapest all-region H100 is therefore fed
through a temporary cheap gateway on the volume's machine. A one-GiB,
cross-machine, direct-SSH round trip must match by SHA-256 before H100 rental.
The Vast copy helper is forbidden because rehearsal produced false `Done`
reports and altered effective SSH access. Instance bootstrap uses one existing,
exact-ID Vast account key that is verified read-only before creation. The
launcher creates no account SSH keys. It installs an unregistered per-run
public key directly on the worker over that bootstrap connection, sends only
the matching per-run private key to the gateway, and deletes the local private
copy at handoff. The stable bootstrap private key never leaves the local
machine. The preflight re-hashes every local model file; its output returns by
direct SSH and must be verified on the durable volume before the smoke can turn
green.

## Frozen G1 sequence

The first scientific action is one sequential, stop-on-error G1 sequence on the
same Vast H100 that passed its instance-bound preflight. The sequence runs the
primary core rail, the isolated native pi rail, the supporting core rail, and
only then the paired adjudicator. Core and pi subprocesses receive mutually
exclusive `PYTHONPATH` values; neither runtime can see the other's packages.

```bash
python -m infra.vast.parallax.g1_sequence \
  --root /workspace/parallax/source \
  --matrix /workspace/parallax/source/studies/lineage/cross-lineage/config/parallax_matrix.yaml \
  --anchors /workspace/parallax/source/studies/lineage/cross-lineage/config/parallax_g1_anchors_v2.yaml \
  --cache-root /workspace/.hf_home/hub \
  --task-root /workspace/parallax/tasks/parallax_tasks_v1 \
  --core-site /workspace/parallax/runtime/core/site-packages \
  --pi-site /workspace/parallax/runtime/pi/site-packages \
  --instance-id "$VAST_CONTAINER_ID" \
  --output-dir /workspace/parallax/results/paired-g1
```

Any failed hook, strict weight load, cache contract, prompt/image contract, or
preprocessing comparison stops the sequence and still produces a hashed failure
packet. A green result licenses only the registered shared-SigLIP bridge. It
does not merge the Gemma-1 primary lineage and Gemma-2 supporting lineage, and
it never compares their raw language weights or logits.
