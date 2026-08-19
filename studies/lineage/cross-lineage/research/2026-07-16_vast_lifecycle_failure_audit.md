# Vast lifecycle failure audit

## Finding

The user-reported spend exceeded ten GPU-hours without a commensurate
scientific result. The immediate scientific confound was the PG1 pilot's
unstable learning rate, but the operational failure was broader: result
salvage and instance teardown still depended on the active operator noticing a
terminal state and running cleanup. Successful manual cleanup does not make
that design acceptable.

All paid instances were removed before this redesign began. Execution freeze
v7 revokes paid launch, paid inspection, the previously authorized optimizer
microgate, and every other research launch. Reauthorization requires a new
content-hashed freeze after the remaining lifecycle evidence is adequate.

## Required control layers

| Layer | Independent failure covered | Terminal action |
|---|---|---|
| Guarded local launcher | create/provision/stage exception | destroy every instance it still owns |
| Bootstrap orphan guard in each on-start command | laptop or launcher disappears before arm | worker STOP; gateway DESTROY after 90 seconds |
| Detached volume-gateway supervisor | normal completion or handled exception | durable manifest, worker STOP then DESTROY, receipt, gateway DESTROY |
| Detached watchdog | supervisor crash, signal, hang, or blocking transfer | worker STOP and gateway DESTROY |
| Absolute provider TTL | loss of both gateway control processes | worker STOP; gateway DESTROY |

Only per-instance Vast API keys are copied remotely. The account-wide key never
leaves the local Vast CLI configuration. A destroy request is never allowed to
precede a green persistent-volume manifest. Conversely, a green manifest is
followed by STOP before DESTROY so teardown latency cannot consume useful GPU
seconds.

## Promotion boundary

Local planted fixtures cover success, failed jobs, unproven durability,
runtime timeout, destroy failure, unsafe contracts, and unexpected supervisor
exceptions. The frozen live rehearsal writes multiple atomic artifacts over
time on a cheap non-H100 worker. H100 research remains forbidden until those
bytes restore exactly from the volume and both live instances disappear
without the local controller performing teardown.

## Live attempt v1

The first cheap live rehearsal was correctly refused before its job ran. Vast
reported the gateway as `running`, but real SSH connections were refused; the
worker remained in image `loading`. The gateway's provider bootstrap guard did
destroy it, and final account cleanup left zero instances and no unexpected
SSH key. The attempt exposed three assumptions that local fixtures could not:
provider `running` is not service readiness, cleanup output is not always JSON,
and a non-research worker should finish its unbilled image-loading phase before
the gateway is rented.

Version 2 requires a successful SSH command, treats a previously observed
instance disappearing as terminal, explicitly requests `cancel-unavail`, makes
cleanup parsing nonthrowing, and creates the non-research worker before the
gateway. This does not relax any durability or teardown gate.

## Live attempts v2--v5 and stop decision

V2 rejected an `offline` bargain worker before creating a gateway. V3 proved
the provider bootstrap guard live: after an unbilled image load, a worker that
never accepted SSH was STOPPED at the 90-second pre-arm boundary and then
destroyed by launcher cleanup. V4 used the literal cheapest suitable H100 and
reached both machines, but exposed a minimal-archive import error before the
job began; a guarded volume reattach retrieved the exact traceback. An
extract-and-import plant now covers that packaging seam. V5's H100 again never
accepted SSH and was STOPPED at the same bound.

At that point further paid retries were stopped. The failure paths are
live-proven, but the normal artifact-to-manifest-to-STOP-to-DESTROY path is not.
Execution freeze v7 therefore sets both `paid_launch_authorized` and
`paid_inspection_authorized` false inside the launcher-validated lifecycle
spec. No research or optimizer microgate is authorized.

## Post-attempt hardening under the paid lock

The live traces exposed a narrow pre-arm race: a fixed 90-second provider guard
could fire while a healthy local launcher was still staging a genuinely
reachable pair. The guard is now a renewable lease. Once real SSH succeeds,
the launcher touches a remote lease every five seconds; staleness is detected
inside the instance and triggers STOP for a worker or DESTROY for a gateway.
Only a detached-supervisor heartbeat permits the permanent armed sentinel.
Lease-renewal failure is fatal to the launcher, so its local cleanup path and
the remote stale-lease path converge rather than disagree.

The absolute TTL and stale-lease actions use bounded network attempts but retry
the provider request until it succeeds. This removes a single transient curl
failure as a route around teardown while retaining the independent absolute
TTL as the final bound.

The launcher also no longer mutates the Vast account SSH-key set. It verifies
the exact pre-existing bootstrap public key by ID, generates an unregistered
per-run key, installs that public key directly on the worker, and sends only the
per-run private key to the gateway. The stable bootstrap private key never
leaves the local machine. A fully mocked arm-to-handoff path now plants the
normal launcher transition, in addition to the existing failure plants.

These are local design results, not a live happy-path proof. Paid modes remain
false and the next legal action remains evidence review followed, only if
justified, by a new explicit lifecycle-only freeze.

A final bypass audit found the historical disposable-volume rehearsal still
contained direct Vast mutation code guarded only by a command-line phrase. Its
public rehearsal function and its low-level mutation wrapper now refuse before
any subprocess call. Historical evidence remains readable, but the old command
can no longer create an instance or volume.

## Live attempt v6

V6 consumed an atomic one-shot launch claim and selected the literal cheapest
non-quarantined all-region H100. The worker reached real SSH and the persistent-
volume gateway started, but the normal path did not pass. Diagnostic reattach
recovered a durable failure receipt and job log:

1. The unregistered relay public key appended inside the worker was rejected by
   Vast's `ssh7` proxy, so the gateway never reached the four-second Python
   plant.
2. The worker credential copied from the instance-create response returned HTTP
   401 on four STOP attempts. A create response field is therefore not accepted
   as remote teardown evidence.
3. One transient bootstrap-lease SSH error aborted handoff even though the
   provider-side stale threshold was 30 seconds.
4. Lifecycle-H100 scope still followed the nonresearch worker-first branch, so
   the H100 waited while the gateway image loaded.

The invoice was $0.075 for the H100, $0.003 for the launch gateway, and $0.002
for diagnostic reattach: $0.080 total. No GPU workload or science ran. Launcher
and inspector cleanup returned the account to zero instances, and both one-shot
claims now prevent reuse.

The v3 local remediation readies the gateway before H100 creation, binds a
dedicated pre-registered relay key, retrieves teardown credentials from the
container-injected environment, probes both credentials before heartbeat/arm,
requires three consecutive lease failures while staying below remote staleness,
and adds a nonrenewable 120-second paid-worker pre-arm deadline. Fifty-seven
lifecycle tests pass. Execution freeze v9 nevertheless keeps every paid mode
false because none of those new seams has a live happy-path proof.

## Credential controls v1--v4 and guardian replacement

Four gateway-only cells ($0.009 total, no H100 and no GPU work) isolated the
remaining teardown seam. The registered relay key passed every time. The first
cell used GET as an invalid gate for an action-scoped key and was void. The
second and third showed that `CONTAINER_API_KEY` never appeared in
`/etc/environment`, even after a bounded wait. The fourth deliberately left
STOP to an on-instance guard using Vast's documented restricted-key
regeneration formula; the instance remained running through both the
120-second deadline and a 180-second observation window. Local finally cleanup
returned the account to zero after every cell. Self-issued restricted-key
guards are therefore retired rather than described as protection.

The replacement is gateway-first and uses one dedicated Vast API key scoped
exactly to `instance_read` plus `instance_write`. The launcher now refuses paid
scope without that exact permission declaration, registered key ID, 0600 local
secret, and a hash-bound green control receipt. Before the H100 create call can
occur, a detached guardian must already be heartbeating from the persistent
volume. It discovers only the exact run label and requests STOP on three
independent conditions: failure to arm, stale supervisor heartbeat, or absolute
hard runtime. After H100 SSH, a second local deadman receives the same scoped
key and fixed deadlines. The normal supervisor still mirrors stable artifacts
at most one second apart, performs final sync passes, writes and verifies the
SHA-256 manifest, then stops before destroy. Unproven durability stops without
destroying local disk.

Sixty-nine local lifecycle tests pass, including an executable assertion that
the guardian starts before the mocked H100 create call. This is not yet a live
green claim: no dedicated scoped key has been created, and all paid modes remain
false under execution freeze v18. The next legal mutation is a separately
frozen API-key creation with no instance, followed by a cheap no-H100 guardian
control. H100 authorization cannot follow unless that control is green.

## PG invariants and endpoint-scoped key

The AWS `pg` implementation was inspected only for provider-independent
invariants. Four were retained: an external reaper must be armed before paid
worker creation, the run contract must be registered durably before launch,
incremental checkpoints are the durability mechanism, and final upload failure
must never hold compute open. EC2 scheduling, S3, AMIs, and Modal mechanics were
not imported into the Vast path.

The resulting Vast implementation writes `launch-registry.json` and validates
a fresh, run-ID-matched guardian heartbeat before the H100 create call. Remote
scan and copy passes have explicit deadlines, and the entire post-job salvage
window is capped at 30 seconds. A timeout requests STOP and preserves the worker
disk; final sync cannot wait indefinitely. Seventy-four local tests now pass.

The permissions audit also found that coarse `instance_write: {}` includes
volume creation and deletion. That scope was rejected. Vast canonicalizes the
narrow form to `instance_read.api.instances` and
`instance_write.api.instances`; a dedicated key using exactly that endpoint
scope is now stored outside the repository as mode 0600. It can list the empty
instance account, while the volume endpoint returns HTTP 401. The redacted
receipt is hash-bound in lifecycle spec v13. No live STOP has yet been proven,
so execution freeze v24 still forbids every instance, H100, GPU, and science
action.

## Endpoint-scoped STOP live proof v1

The first endpoint-scoped live proof rented only the cheapest gateway offer on
the persistent-volume machine: RTX 3060 instance `45110588` at
`$0.1001481481/hour`. No H100 or workload was created. SSH and the registered
relay key passed, the detached deadman was installed, and the scoped key could
list instances while the volume endpoint returned HTTP 401. Vast did not,
however, transition the instance to stopped before the registered deadline.
The receipt is RED. Finally cleanup destroyed the instance and independently
returned the account to zero.

A same-key PUT against nonexistent instance `999999999` also returned HTTP 401,
localizing the failure to the permission name rather than the remote shell.
`instance_write.api.instances` is therefore not accepted as authority for the
manage-instance route despite being preserved in the key-creation response.
Coarse `instance_write: {}` remains forbidden because it includes volume
deletion. Execution freeze v25 permits only temporary, auto-revoked endpoint
candidate keys and PUTs against the nonexistent ID; it permits no instance or
compute creation.

## Corrected endpoint and live STOP v2

The zero-compute permission diagnostic tested endpoint names against nonexistent
instance `999999999`. The first candidate, `api.instance`, returned HTTP 404
for PUT: authorization passed and only the resource was absent. The temporary
key was immediately revoked. This establishes Vast's asymmetric permission
boundary: `api.instances` lists; `api.instance` manages and deletes.

Lifecycle key v2 was created with only those two endpoint permissions. Before
retiring v1, v2 passed four checks: instance list allowed, nonexistent STOP and
DELETE both returned 404, and volume access remained HTTP 401. V1 was then
revoked and its local secret removed.

The second live control used the same cheapest RTX 3060 gateway class and no
H100 or workload. Relay SSH passed, the detached 10-second deadman fired, and
Vast independently reported instance `45111196` stopped after four
observations. Finally cleanup destroyed the stopped instance and the account
returned to zero. Receipt v2 is GREEN and hash-bound in lifecycle spec v16.
All paid actions are refrozen under execution freeze v28. The remaining gate is
one lifecycle-only H100 plant proving the full gateway guardian, persistent
volume mirror, bounded finalization, and normal durable teardown before any
science can run.
