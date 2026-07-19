# PARALLAX legacy mixed research/execution log (archived)

This file is preserved for chronology only. It mixed scientific reasoning with infrastructure and
is no longer the active research journal. The science-only journal remains at its original path;
new operational records belong under `infra/aws_parallax/operations/`.

This is the append-only narrative journal for PARALLAX. Machine-readable freezes, manifests,
receipts, raw logs, and result packets remain authoritative; this file records why decisions changed,
which confounds were found, and what is or is not licensed next.

Journal policy:

- Never rewrite an earlier entry to make a later result look anticipated.
- Mark reconstructed entries as backfilled and cite the committed evidence used to reconstruct them.
- Record mechanical changes before the next paid experiment.
- Keep discovery, pilot, confirmation, and lifecycle evidence visibly distinct.
- A result may redirect the next experiment but may not silently change a frozen estimand.
- No absence of an entry grants launch authority. Only a current content-hashed freeze can do that.

## 2026-07-16 22:55 UTC — journal established and provenance backfill

Status: `BACKFILLED_FROM_COMMITTED_EVIDENCE`

This journal was created after the user correctly noticed that PARALLAX had no single designated
narrative notebook. The program did preserve immutable specs, receipts, result memos, manifests,
execution freezes, and Git history, but that is not a substitute for a chronological explanation of
mechanical changes and decisions. The entries below reconstruct the state from those artifacts. They
must not be read as contemporaneous notes.

### Scientific frame and lineage boundary

The program contains two related but non-identical lineages, not one chain across two models:

1. Primary: `SigLIP + Gemma 1 -> PaliGemma 1 -> pi0` (`pi0.5` remains optional).
2. Supporting: `SigLIP + Gemma 2 -> PaliGemma 2-pt -> PaliGemma 2-mix`.

Both parent-to-fused jumps are part of the design: the SigLIP and Gemma contributions to each
PaliGemma generation must be measured rather than treating PaliGemma as the starting point. The
primary lineage carries the main mechanistic claim. The PaliGemma 2 lineage tests a generation
boundary and replication. Direct comparisons of raw weight coordinates across the two language
models are not licensed; comparison is through normalized effects and lineage-native verdicts.

Authoritative design:

- `research/2026-07-15_parallax_spec.md`
- `research/2026-07-15_parallax_design_audit.md`
- `config/parallax_matrix.yaml`
- `config/parallax_launch_packet.template.yaml`

### Results reconstructed through the current sprint

1. G0 genealogy is green at the honest `coordinate-compatible public parent` level.
2. G1 forward parity is green on both causal rails.
3. The shared-SigLIP graft discovery branch is `VOID_NO_NATIVE_RANGE`; this is not evidence for or
   against shared causal structure.
4. Behavioral calibration differs by lineage at the tested layer-0 site:
   - PaliGemma 1: `NO_RANGE`.
   - PaliGemma 2: `GREEN_DIRECTIONAL_RANGE`.
5. PaliGemma 2 localization adjudicated `DISTRIBUTED_OR_UNRESOLVED_POSITION_RANGE`.
6. The attempted PaliGemma 2 scalar operator failed its identity test and adjudicated
   `REDESIGN_KL_QUADRATIC_IDENTITY`; operator-dependent claims remain unlicensed.
7. The task bank is mechanically green: eight tasks and 4,096 items with discovery/confirmation
   separation.
8. Weight-free training plants, the real zero/one-update gate, restore/resume mechanics, and resource
   mechanics are green. These are mechanical gates, not scientific findings.

Current compact state packet:

- `results/readiness/parallax_mid_sprint_state_2026-07-16.json`

### Training pilot confound

The first full PaliGemma 1 pilot completed mechanically but is scientifically red because optimizer
scale is confounded. At learning rate `0.001`, the objective moved from `0.702474` at step 0 to
`158.225` at step 2; maximum gradient norm was `2683.353`. The final objective was `1.86563` and the
held-out gain was `-0.01383`. This is optimizer explosion, not evidence of `NO_RANGE` and not a
lineage result.

The run itself used about 69.39 seconds, but staging the approximately 11.715 GB PaliGemma 1 cache
from the machine-local volume gateway to the H100 took about 924 paid seconds. That staging path is
an MLOps confound and is forbidden for the next H100 launch. The next scientific blocker is a tiny
train-only optimizer-scale bracket at learning rates `[3e-4, 1e-4, 3e-5, 1e-5]`, followed by a clean
pilot at the selected scale. It is not promotion-eligible and reads no confirmation data.

Bindings:

- `config/parallax_training_optimizer_scale_gate_v1.yaml`
- `config/parallax_training_optimizer_scale_source_contract_v1.json`
- `infra/vast/parallax/training_optimizer_scale_gate.py`

### Vast lifecycle result and zero-idle mechanism

The v13 lifecycle plant is green on the normal path and under independent exact-volume reattachment.
Three artifacts totaling 2,752,640 bytes were manifested and verified. STOP was confirmed 0.643195
seconds after the durable manifest; STOP and DESTROY each succeeded on their first attempt. The
final account audit contained zero active instances.

The mechanism is deliberately redundant:

1. A cheap same-machine volume gateway runs a detached guardian with a narrowly scoped Vast key.
2. The worker has non-renewable provider-side pre-arm and hard-stop deadlines.
3. The supervisor continuously mirrors stable atomic artifacts to the persistent volume.
4. The supervisor proves size and SHA-256 before issuing STOP, then DESTROY.
5. A local bootstrap reaper covers loss of the launcher before the remote guardian is armed.
6. Independent reattachment re-verifies the receipt and durable manifest.
7. Every paid path now requires a final account-zero audit.

Evidence:

- `results/readiness/parallax_lifecycle_live_v13_green.json`
- `config/parallax_execution_freeze_v48.json`

All paid launch, inspection, control, H100, GPU-work, and science permissions were revoked after the
green proof. There are currently zero Vast instances.

### PG launcher audit: adopted invariants, rejected mechanisms

The older AWS `pg` tool was inspected only as inspiration. Four invariants transfer cleanly:

- teardown authority independent of the worker process;
- a durable active-run record that survives the local controller;
- periodic artifact checkpointing while the job is alive;
- terminal state remains actionable until results are handled.

EventBridge, S3, EC2 tags, AMIs, and EBS semantics do not transfer to Vast. Vast continues to use its
machine-local persistent volume, gateway guardian, scoped endpoint key, and exact receipts.

### Mechanical fix: bounded local retrieval after volume reattachment

Audit found that independent reattachment copied lifecycle receipts and verified the volume
manifest, but did not retrieve the manifest-listed result bytes themselves. This would leave small
terminal outputs durable but inconveniently stranded on the Vast volume.

The launcher now:

- requires paid inspection jobs to declare `required_local_artifacts`;
- plans retrieval only from safe, unique manifest-relative paths;
- prioritizes required artifacts;
- caps each local file at 10,000,000 bytes and total retrieval at 50,000,000 bytes;
- leaves larger artifacts on the persistent volume with explicit skip reasons;
- copies to `.partial`, verifies exact bytes and SHA-256, then atomically promotes locally;
- marks inspection red if any selected or required retrieval fails;
- still refuses success unless Vast returns to zero active instances.

Planted tests cover traversal, unsafe names, duplicate or missing paths, file/total limits, hash and
size mismatch, atomic publication, green retrieval, and account-nonzero cleanup. The complete
PARALLAX Vast test suite is green: 107 passed.

Frozen revoked baseline:

- `config/parallax_vast_lifecycle_spec_v31.json`
- `config/parallax_execution_freeze_v49.json`

### Runtime-image staging decision

No H100 may be used to discover whether a runtime image works. The exact public candidate is:

`pytorch/pytorch@sha256:db80a41f8428644cebcb3d75b0b62df334ab6c0e75785951eb25f48bfbd42407`

Registry metadata establishes Linux/amd64, PyTorch 2.13.0, CUDA 13.0, and 3,037,857,720 compressed
bytes. It does not establish the required commands or Python imports. The next permitted experiment
is therefore a cheap non-H100, no-GPU, no-model, no-data compatibility probe under the full v13
lifecycle. If it fails, no automatic paid retry occurs. If it passes, missing non-Torch dependencies
will be bundled off-H100 before any optimizer microgate. Direct H100 staging from the volume gateway
is not allowed.

Registry evidence:

- `results/readiness/parallax_pytorch_2_13_cuda13_registry_v1.json`

### Current decision

`NO-GO_H100`. The immediate order is:

1. keep this journal current;
2. freeze and statically validate the cheap exact-image compatibility probe;
3. execute it once on the cheapest suitable non-H100 Vast offer;
4. inspect and retrieve its small result under bounded exact verification;
5. build and test any missing dependency bundle off-H100;
6. only then consider a separately frozen PaliGemma 1 optimizer-scale H100 microgate;
7. use the selected scale in a clean pilot before paired fusion science.

No big run is authorized.

## 2026-07-16 23:08 UTC — durability journal requirement closed

Status: `GREEN_MECHANICAL_NO_PAID_RUN`

The separate section 12.5 requirement for a local upload journal and two retained manifest
generations was audited after the narrative journal was established. Exact artifact manifests and
mirror-pass receipts existed, but there was no dedicated append-only upload ledger and no explicit
manifest rotation. This was a real compliance gap.

The gateway supervisor now appends one fsynced JSONL `COPY_COMMITTED` event after each artifact has
been copied, size-checked, SHA-256 hashed, and atomically promoted on the persistent volume.
Durability remains `UNPROVEN` unless the journal contains an exact path/size/hash commit for every
manifested artifact. Before a new current manifest is written, any existing current manifest is
atomically retained as `manifest.previous.json`. On independent reattachment, the receipt must bind
the current manifest, previous generation when present, and upload journal. A planted journal
tamper turns reattachment red.

The complete PARALLAX Vast test suite remains green at 107 passed. A command-line attempt to launch
through the current baseline was also planted and refused with `paid Vast launch is revoked`; Vast
reported zero active instances afterward.

Current frozen revoked baseline:

- `config/parallax_vast_lifecycle_spec_v32.json`

Decision remains `NO-GO_H100`. The next possible paid action is still only a separately frozen,
cheap non-H100 exact-runtime-image probe.

## 2026-07-16 22:43 UTC — exact runtime probe frozen after driver-confound rejection

Status: `GO_ONE_CHEAP_NON_H100_PROBE_NO_AUTOMATIC_RETRY`

The exact `pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime` image is pinned by its amd64 manifest
digest and measures 3,037,857,720 compressed bytes. A no-GPU/no-model/no-data probe was frozen to
check the commands `bash`, `python3`, `rsync`, `ssh`, and `sha256sum`, followed by exact imports and
versions for Torch, Transformers, PEFT, Pillow, PyYAML, and safetensors.

The first read-only all-region market query selected a cheaper worker whose host driver reported
`cuda_max_good=12.2`. Launch was withheld: a CUDA 13 image failure on that host would be confounded
between image contents and host-driver compatibility. The launcher now requires and independently
filters `cuda_max_good>=13` for this scope. The requery selected the literal cheapest qualifying
non-H100 offer at preflight: an RTX A2000 at $0.06148148/hour with driver 580.82.09 and
`cuda_max_good=13.0`. The actual guarded launch will requery rather than trust the preflight offer.

Capability-gate failure is now a durable result: before execution release it writes a structured
local RED packet, performs STOP-before-DESTROY for every created instance, waits for account zero,
and records that automatic retry is false. The complete Vast suite is green at 111 tests.

Frozen artifacts:

- `config/parallax_runtime_image_probe_job_v1.json`
- `config/parallax_vast_lifecycle_spec_v33.json`
- `results/readiness/parallax_runtime_image_probe_market_preflight_v1.json`
- `results/readiness/parallax_runtime_image_probe_preauthorization_v1.json`

The one-shot launch claim is absent at freeze time. This authorization licenses one cheap
non-H100 compatibility probe only. It licenses no H100, model, data, training, science, or retry.

## 2026-07-16 22:52 UTC — public runtime image cold-pull path rejected

Status: `RED_PROVIDER_LOADING_TIMEOUT_NO_RUNTIME_ADJUDICATION`

The guarded launcher consumed the one-shot claim and reselected the same cheapest qualifying
all-region worker: offer 26497017, an RTX A2000 in Denmark at $0.06148148/hour with
`cuda_max_good=13.0`. The volume gateway was instance 45123679; the worker was 45123693.

The exact 3,037,857,720-byte compressed image did not become runnable inside the frozen 600-second
provider-loading window. The dominant 2,874,255,856-byte layer downloaded and reached `Verifying
Checksum`, but the instance remained in `loading`. The gateway guardian set the worker's intended
state to stopped at the deadline. The launcher observed no running state and made zero SSH attempts.

This result does **not** say the Python runtime is incompatible. The command gate was never reached,
the probe script never ran, and no import was adjudicated. The exact conclusion is narrower and
operationally important: cold-pulling this public 3.04 GB image on the cheapest qualifying Vast host
is not a viable next staging mechanism under the frozen zero-waste bound.

Safety behavior was green:

- execution release was never reached;
- GPU work, model reads, and data reads were all zero;
- the structured failure packet was written locally;
- automatic retry remained false and the claim is consumed;
- STOP-before-DESTROY cleanup ran for worker and gateway;
- the final Vast account audit returned zero active instances.

Claim-to-final-packet wall time was 707.17 seconds. Estimated gateway elapsed cost is about $0.01967.
The worker remained in provider `loading`; no exact worker or bandwidth invoice is available, so no
exact total-cost claim is made.

Evidence and revoked baseline:

- `results/readiness/parallax_runtime_image_probe_v1_launch.json`
- `results/readiness/parallax_runtime_image_probe_v1_launch.market.json`
- `results/readiness/parallax_runtime_image_probe_v1_red.json`
- `config/parallax_vast_lifecycle_spec_v34.json`

Decision: do not replay v1 or merely extend its timeout. The next design must materially change the
staging mechanism: a substantially smaller runtime payload or a runtime/model image prepositioned
outside paid compute, with qualification off-H100. `NO-GO_H100` remains in force.

## 2026-07-16 23:06 UTC — local execution safety incident

Status: `RED_LOCAL_SAFETY_INCIDENT_RESEARCH_HALTED`

A local Docker pull of the exact Vast stock image was started while investigating its runtime
contents. This violated the intended cloud-only operating boundary. The pull filled the laptop's
disk during layer extraction, Docker reported buffer I/O errors and an aborted ext4 journal, and
cleanup of extraction snapshot `extract-295795304-OvGc` failed. Docker was then stopped. No further
research execution is permitted locally.

Permanent project rules now state that the laptop is a lightweight control plane only: no local
container pulls/builds, dependency resolution, model/data downloads, archive work, large
checksums, training, inference, or local VMs. AWS work may use only the explicit `fuelos` profile;
GPU science remains on Vast.ai unless explicitly changed. Heavy cleanup is treated separately from
research and must not destroy Docker state that predates this incident without user approval.

The user subsequently confirmed that local Docker state was not used and explicitly authorized
full deletion. `Docker.raw` was deleted, recovering approximately 11 GiB (free space rose from
175 MiB to 11 GiB). Docker remains disabled for this project.

## 2026-07-16 23:21 UTC — exact Vast base image inspected on bounded AWS CPU

Status: `GREEN_BASE_INVENTORY_NO_GPU_MODEL_OR_DATA`

The exact stock image was pulled and inspected on an ephemeral AWS `t3a.medium` using only the
`fuelos` profile. The payload was gated on an S3 release bound to the EC2 instance ID and written
only after an independent EventBridge termination schedule was armed. Logs streamed to versioned,
non-public S3; terminal status and hashes were durable before shutdown. The successful run exited
zero and PARALLAX-tagged AWS instances returned to zero.

The base is Linux/amd64, 3,676,586,047 uncompressed bytes, Python 3.12.3. It already contains
Pillow 12.2.0, NumPy 2.4.6, and PyYAML 6.0.3, plus bash, pip, rsync, git, curl, wget, and sha256sum.
It does not contain Torch, Transformers, PEFT, or safetensors; `ssh` is also absent. Therefore a
supplement cannot omit Torch, but it can omit the already-present Pillow/NumPy/PyYAML and the
unrelated analysis/data stack. The next cloud-only test is the smallest functional Torch +
Transformers + PEFT + safetensors closure against this exact base, followed by a CPU import/model
class smoke and exact compressed-size measurement. No H100 is authorized yet.

Evidence: `results/readiness/parallax_aws_runtime_base_inspect_v3/`.

## 2026-07-17 00:15 UTC — compact runtime built in AWS and one bounded Vast probe frozen

Status: `GREEN_REGISTRY_BUILD_PENDING_VAST_RUNTIME_ADJUDICATION`

Five bounded CPU-only AWS build iterations produced an immutable compact runtime image without
using the laptop for containers or substantive computation. Every builder used the literal
`fuelos` profile, streamed logs to versioned private S3, required an independently armed EC2
termination schedule before payload release, shut itself down after durable results, and returned
PARALLAX-tagged AWS instances to zero.

The final candidate is pinned at
`sha256:04373f00e4c7f751a7b0729fa879194f01a990fe9debe34e13f10ca9afd26bdd`.
It is 1,925,654,692 compressed bytes, 36.61% smaller than the rejected public image, with no
single 2.87 GB layer. Exact Python requirements are present. CPU import is honestly VOID because
the CUDA Torch wheel requires NVIDIA runtime libraries unavailable on the CPU builder; only a
real Vast NVIDIA host can adjudicate linkage. ECR scanning completed and reported 80 critical,
257 high, 314 medium, 20 low, and 5 undefined inherited/unadjudicated findings. No security claim
is made.

Lifecycle v35 now resolves an expiring ECR credential only in memory through AWS profile `fuelos`,
never stores it, suppresses it from create failures and timeouts, and rejects every other registry
auth contract. The full PARALLAX Vast suite is green at 116 tests. Vast was at zero instances at
freeze time. Execution freeze v52 authorizes exactly one all-region cheapest suitable non-H100
probe: command/import checks plus one two-element CUDA forward/backward tensor. It authorizes no
H100, weights, data, training, scientific claim, or retry. The one-shot claim is absent.

Frozen artifacts:

- `config/parallax_vast_lifecycle_spec_v35.json`
- `config/parallax_runtime_image_probe_job_v2.json`
- `config/parallax_execution_freeze_v52.json`
- `results/readiness/parallax_runtime_minimal_ecr_registry_v1.json`
- `results/readiness/parallax_runtime_image_probe_market_preflight_v2.json`
- `results/readiness/parallax_runtime_image_probe_preauthorization_v2.json`

## 2026-07-17 00:21 UTC — compact image loads; v2 runtime adjudication blocked by controller

Status: `RED_CONTROLLER_RENDER_GATE_NO_RUNTIME_ADJUDICATION`

The v2 one-shot selected the cheapest qualifying all-region worker at launch time: an RTX A2000
in Poland at $0.05437/hour. Private ECR authentication succeeded, the exact compact image pulled,
and the worker became runnable. This closes the v1 provider-loading obstacle: the materially
smaller image can start on the cheapest qualifying Vast tier.

The scientific/runtime probe did not run. Before execution release, the controller's runtime
renderer treated ordinary braces in Python dictionary literals as unresolved placeholders. The
job command had been syntax-compiled before launch, but the exact full runtime object had not been
passed through this renderer. That missing preflight is the proximate process failure. The guardian
requested STOP, cleanup DESTROYED both instances, the final account audit returned zero, GPU work
was never released, and model/data reads remained zero. The v2 claim is consumed and is not being
silently replayed.

The renderer now recognizes only uppercase frozen placeholder tokens, leaving ordinary Python
syntax intact. A regression test renders the exact v2 runtime, verifies `{RUN_ID}` is resolved,
verifies dictionary braces survive, and compiles the resulting command. The full suite is green at
117 tests. Execution freeze v53 revokes every paid path while a separately versioned one-shot
packet is audited.

Evidence:

- `results/readiness/parallax_runtime_image_probe_v2_red.json`
- `results/readiness/parallax_runtime_image_probe_v2_launch.json`
- `results/readiness/parallax_runtime_image_probe_v2_launch.market.json`
- `config/parallax_execution_freeze_v53.json`

## 2026-07-17 00:38 UTC — v3 schema gate reproduced; production contract preflight added

Status: `RED_RUNTIME_CONTRACT_SCHEMA_GATE_NO_EXECUTION_RELEASE`

V3 failed before execution release because its descriptive execution-site label
`cheap_non_h100_vast_worker` violated the lifecycle schema's legacy worker label requirement
(`h100`, even when the actual selected hardware is explicitly non-H100). Both instances were
STOPPED/DESTROYED, Vast returned to zero, and no GPU/model/data work occurred. The v3 claim is
consumed and all paid paths were revoked in execution freeze v55.

The deeper process defect was that preflight had tested rendered job syntax, not the complete
detached runtime contract accepted by the production supervisor. Runtime-contract construction is
now a shared pure function used by the paid launcher and the test suite. The historical v3 job
reproduces the exact schema failure through that function. The v4 job changes only the schema label
to `h100`; the actual selection remains hard-gated to non-H100 hardware. V4 passes the production
builder, production validator, placeholder rendering, final embedded-command compilation, exact
authorization/run/claim consistency, and the complete 121-test suite. Vast is zero and the v4
claim is absent. Execution freeze v56 separately authorizes one v4 attempt; no H100, model, data,
training, science, or retry is authorized.

Evidence:

- `results/readiness/parallax_runtime_image_probe_v3_red.json`
- `results/readiness/parallax_runtime_image_probe_v3_launch.json`
- `results/readiness/parallax_runtime_image_probe_v3_launch.market.json`
- `config/parallax_execution_freeze_v55.json`
- `config/parallax_runtime_image_probe_job_v4.json`
- `config/parallax_vast_lifecycle_spec_v37.json`
- `config/parallax_execution_freeze_v56.json`

## 2026-07-17 00:52 UTC — compact runtime v4 adjudicated: CUDA user-space closure missing

Status: `RED_RUNTIME_INCOMPATIBLE_MISSING_CUDA_USERSPACE_LIBRARIES`

V4 crossed every controller gate and executed on a cheapest qualifying non-H100 RTX A2000. The
exact private image became runnable and all five required commands were present. Pillow 12.2.0,
Transformers 5.5.4, PyYAML 6.0.3, and safetensors 0.8.0 imported at exact versions. Torch failed
at dynamic link time because `libcublasLt.so` was absent; PEFT and the PaliGemma class import then
failed through Torch. CUDA availability/autograd were therefore not reached. This establishes the
boundary cleanly: Vast supplies the NVIDIA driver but does not supply the CUDA user-space closure
deliberately omitted from the compact image.

The probe loaded no model or data and made no job network reads. It finished in 3.20 seconds;
durability was proven at 6.66 seconds and the entire worker lifecycle completed in 8.15 seconds.
The single 3,026-byte result was atomically mirrored, manifest-bound, and journaled before STOP;
STOP and DESTROY each succeeded on the first attempt. This is the first direct live proof that the
new lifecycle eliminates idle GPU tail after a terminal result.

The first volume-inspection attempt hit a provider `no space left on device` error before SSH and
was interrupted immediately instead of waiting out its bootstrap bound. The volume was preserved
and Vast returned to zero. The redesigned inspection used the exact 1.313 GB stock image and a
20 GB gateway disk. It retrieved `probe.json` with exact size and SHA-256 checks and again returned
Vast to zero. Its generic wrapper status is RED only because a compatibility probe has no
precomputable expected bytes and the generic verifier labels the real artifact “unexpected”; the
probe, durability receipt, manifest, and local retrieval are independently hash-verified.

Execution freeze v60 revokes every paid Vast path. Before another probe, the exact minimum CUDA
13 user-space dependency closure must be resolved and built on bounded AWS CPU using `fuelos`.
No H100, model, dataset, training, or scientific run is authorized.

Evidence:

- `results/readiness/parallax_runtime_image_probe_v4_red.json`
- `results/readiness/parallax_runtime_image_probe_v4_inspection_v2/artifacts/runtime-probe/probe.json`
- `results/readiness/parallax_runtime_image_probe_v4_inspection_v2/receipt.json`
- `results/readiness/parallax_runtime_image_probe_v4_inspection_v2/manifest.json`
- `config/parallax_execution_freeze_v60.json`

Teaching figure: `figs/parallax_runtime_readiness_funnel_v2.svg` separates the two scientific
lineages, the proven zero-idle lifecycle, the rejected image paths, and the remaining CUDA closure
gate so runtime progress cannot be mistaken for H100 or scientific readiness.

## 2026-07-17 01:02 UTC — exact Torch CUDA 13 userspace closure resolved on bounded AWS CPU

Status: `GREEN_CUDA_CLOSURE_RESOLVED_PENDING_IMAGE_BUILD`

The resolver completed with exit code zero and no GPU, model, or dataset access. Pip selected 29
Linux/x86_64 wheels totaling 2,733,104,782 bytes for `torch==2.13.0`. The CUDA/Triton subset is 19
exactly pinned wheels totaling 2,196,085,887 bytes. The full metadata, wheel filenames, sizes, and
hashes reached versioned S3 before the builder terminated; the independent EventBridge reaper was
removed only after EC2 reported `terminated`. PARALLAX AWS compute returned to zero.

The closure is frozen in `infra/vast/parallax/cuda13_torch_closure.lock`. The corrected image build
installs one large wheel per layer and must pass strict `pip check`, Torch/Transformers/PEFT and
PaliGemma imports, CUDA build-version inspection, and CPU autograd. This does not authorize H100,
model/data access, or a scientific claim.

## 2026-07-17 01:19 UTC — corrected CUDA 13 runtime built, smoked, scanned, and published

Status: `GREEN_REGISTRY_BUILD_PENDING_VAST_GPU_LINKAGE`

The corrected image passed strict `pip check`, imported Torch 2.13.0+cu130, Transformers 5.5.4,
PEFT 0.19.1, and `PaliGemmaForConditionalGeneration`, and returned the expected gradient 4.0 from
a CPU autograd smoke. It is immutably published at
`sha256:e30143429c80fe75b1bc5aa2fc4e3c076c93a98aca6bad12605c9e32b2e08de0`.

The registry reports 4,133,936,899 compressed bytes across 60 layers. The 22 incremental layers
total 2,208,274,776 bytes and their largest is 423,744,250 bytes, so the resolved closure did not
recreate the rejected multi-gigabyte monolithic layer. Basic scanning completed with 80 critical,
257 high, 314 medium, 20 low, and 5 undefined findings—the same inherited/unadjudicated counts as
the compact predecessor. No security claim is made.

All build evidence reached versioned S3 before termination. The CPU builder exited zero, EC2 now
reports terminated, the independent reaper was removed afterward, and active PARALLAX AWS compute
is zero. The remaining question is narrowly bounded: can this exact digest link and execute one
two-element CUDA autograd operation on a cheap non-H100 Vast worker? No H100, weights, data,
training, or scientific run is authorized by this build result.

## 2026-07-17 01:35 UTC — corrected runtime live GPU linkage is GREEN

Status: `GREEN_RUNTIME_COMPATIBLE`

The exact corrected digest loaded on the cheapest suitable all-region worker selected at launch,
an RTX A2000 in Poland at $0.05437/hour. Every required command and exact package version passed;
Torch reported CUDA 13.0 available; AutoProcessor, PaliGemma, PEFT, and safetensors class imports
passed without loading weights. A two-element tensor produced sum-of-squares 5.0 and gradients
`[2.0, 4.0]` on CUDA. Pip check returned zero. There were no model, dataset, or job-network reads.

The job exited zero at 6.13 seconds, durability was proven at 9.32 seconds, and worker teardown
completed at 10.70 seconds. The 1,992-byte result was manifest-bound and hash-verified; STOP and
DESTROY each succeeded on the first attempt. The worker's provider-running billable interval was
61.29 seconds including live preflight and handoff. The gateway and worker were both destroyed and
the final Vast account audit is zero.

The bounded retrieval wrapper reports generic RED because no byte list existed before a
compatibility probe, so it calls the real `runtime-probe/probe.json` “unexpected.” Its independent
retrieval gate is GREEN: exact 1,992 bytes, exact SHA-256, no missing required file, and no retrieval
error. This administrative label does not change the probe's `GREEN_COMPATIBLE` adjudication.

This closes the CUDA userspace/linkage boundary that blocked v4. It does not authorize H100 science:
the qualified artifact is the corrected core runtime, not yet the full scientific dependency
image, model cache, dataset cache, or lineage-specific anchor preflight.

## 2026-07-17 01:47 UTC — first full-lock rehearsal is controller RED before pip

Status: `RED_CONTROLLER_CONTAINER_NOT_STARTED`

The first bounded AWS CPU rehearsal pulled the exact qualified core image and created the disposable
container, but the controller omitted `docker start -a` before inspecting the expected pip report.
It exited 2 with no pip transaction, dependency result, GPU, model/data read, or image push. The
instance was already shutting down when the controller issued immediate termination.

The fix adds the missing explicit start and two regression tests: create must precede start, start
must precede inspect, publishing remains forbidden, shell syntax must parse, the full lock hash must
be present, and both shutdown backstops must remain. This is a mechanical pre-science repair; the
failed attempt is preserved and is not interpreted as evidence about the dependency lock.

## 2026-07-17 01:56 UTC — full scientific dependency lock rehearses GREEN on CPU

Status: `GREEN_FULL_SCIENCE_CPU_REHEARSAL`

The corrected disposable rehearsal applied the full 17-package top-level lock to the live-qualified
CUDA core. Pip made 31 installs or changes: nine requested packages/upgrades and 22 transitives. The
only notable replacement beyond the requested versions was `fsspec` 2026.6.0 → 2026.4.0, required by
Datasets 5.0.0. Strict `pip check` is green. Torchvision, Datasets, scikit-learn, SciPy, Matplotlib,
Zarr, PyArrow, PaliGemma, PEFT, and every frozen top-level version imported at the exact registered
version. CPU autograd returned gradient 6.0; Torch retained CUDA build 13.0 with CUDA unavailable on
the CPU host as expected.

The source lock and the comment-stripped lock used inside the container differ only by comments and
blank lines; their normalized pin sets are byte-identical at SHA-256
`fb23f8959892e0b29cd5e4dd861ee2ab7e8047278231eb0a62d9dc09458dff4f`.
The disposable writable layer was 659,121,682 bytes, taking rootfs from 8.66 GB to 9.32 GB. No image
was pushed, and there were no GPU, model, or dataset reads. The instance exited zero, terminated,
its independent reaper was removed afterward, and PARALLAX AWS compute returned to zero.

This authorizes an immutable full-image build on bounded AWS CPU. It still does not authorize a Vast
worker, H100, model/data cache read, training cell, or scientific claim.
## 2026-07-17 02:02 UTC — Full science image build released on bounded AWS CPU Spot

The commit-keyed scientific source packet was staged privately at
`s3://pg-lineage-769063704696/parallax/source/ea8c94aa04e2723be8bd5d22abb2b1979e0f58be/`:
271 small source/config objects totaling 1,516,339 bytes. No model, dataset, dependency, container,
or scientific artifact touched the laptop. The builder independently hashes every staged file and
embeds that manifest and the source commit in the image.

The on-demand `t3a.large` request was rejected before instance creation because another account
workload occupied the standard-instance vCPU quota. An otherwise identical `t3a.large` Spot builder
was created instead. Its payload remained inert until the independent EventBridge Scheduler
termination action for `i-0b2a41165ac5ee9d7` was armed and verified; only then was the instance-bound
S3 release receipt written. The image build is CPU-only and still cannot make a GPU, model, data, or
scientific claim. H100 remains NO-GO pending image publication and a separate cheap live probe.

The first builder attempt then stopped before image pull or dependency installation: the scoped role
could read exact objects but could not list the bucket, so recursive S3 copy correctly failed closed.
Its red status and log were durable before immediate termination, and the external schedule was
removed after termination. The correction does not expand IAM. The controller staged an exact
271-line key manifest under a separate commit-keyed manifest prefix; the builder now downloads only
those named objects and rejects count, prefix, traversal, or size drift before build.

The second builder attempt also failed before image pull: its scoped role intentionally could not
read the separate source-manifest prefix. Again, status/log persistence preceded termination and
the schedule was removed only after the instance was gone. The least-privilege correction is to
copy the already-recorded exact key manifest into each builder's authorized run prefix before
payload release. No IAM capability changes.

The third attempt proved the run manifest itself readable but confirmed the role cannot read source
objects outside `parallax/cloud-builder/*`. It also ended before image pull. The final containment
pattern is therefore controller-side S3-to-S3 copying of exactly the manifest's 271 objects into
`<run>/source/` before release. The worker can list/read only its existing authorized namespace and
must byte-compare expected versus observed relative path lists before it hashes or builds anything.

## 2026-07-17 02:21 UTC — Full science image published green; H100 still locked

Builder v4 was the first attempt to cross the full source boundary and it completed cleanly. Source
was staged S3-to-S3 before instance creation, exact path sets matched 271/271, and the already
rehearsed scientific lock installed without broken requirements. The image's weight-free PaliGemma
1/Gemma and PaliGemma 2/Gemma2 contracts both passed, as did the operator symmetry fixture and the
18-stage DAG parse at zero H100 hours. The immutable digest is
`sha256:f7407a831951f4c744a9afecf59d248bfadd31d44d012f200bc5055b6d4d4ed6`.
Only nine new layers (207,510,875 compressed bytes total) sit above the live-qualified core.

All evidence reached S3 before exit code 0. The Spot builder ran 470 seconds from launch, entered
shutdown itself, was controller-confirmed terminated, left no EBS volume, and left no schedule or
active PARALLAX compute. ECR's basic scan completed with nonzero findings, recorded as inventory only;
there is no security claim and triage is separate from scientific runtime qualification. The image
still has no live GPU, model, data, or scientific validity claim. Next and only allowed spend is a
cheap non-H100 probe of this exact digest; H100 remains NO-GO.

At 02:27 UTC a fresh read-only all-region Vast query found four suitable non-H100 workers below the
$0.08/h ceiling; the literal cheapest was a verified 12 GB RTX A2000 in Poland at $0.05437037/h.
The frozen one-shot probe runs only the full image's exact-version checks, weight-free PG1/Gemma and
PG2/Gemma2 config contracts, and one 256x256 BF16 CUDA matmul. It permits no model, data, training,
or science reads and no retry. The existing lifecycle implementation validates the new frozen image,
registry, market, and job bindings without mutation; all 126 lifecycle/runtime tests are green.

The one-shot launch selected the same cheapest RTX A2000 price, pulled the exact full-image digest,
passed the worker command preflight, and handed control to the remote guardian. Both gateway and
worker then disappeared from the Vast account, returning it to zero. A separate one-shot inspection
freeze now permits only bounded retrieval and hash verification from the persistent volume; it
cannot create a worker or run GPU/model/data/science work.

Inspection recovered and SHA256-verified the 1,429-byte probe. The exact full image is live-GPU
GREEN on an RTX A2000: CUDA 13 available, BF16 supported, 17/17 frozen package versions exact,
PG1/Gemma and PG2/Gemma2 weight-free contracts green, operator symmetry error exactly zero, and the
single BF16 matrix finite. The job finished in 6.34 seconds, durability was proven at 9.63 seconds,
STOP and DESTROY each succeeded on the first attempt, and the final account audit is zero. The
generic inspection wrapper reports RED only because this non-planted scientific-runtime artifact did
not have a predeclared exact byte list; bounded required-artifact retrieval itself is green and that
wrapper result does not alter runtime adjudication. All paid paths are revoked again. H100 remains
NO-GO until separate model and dataset cache preflights are designed, frozen, and passed.

## 2026-07-17 03:06 UTC — Exact PG1 model cache re-audited GREEN; H100 still locked

The first cache-audit authorization failed closed before any cache read because the unique volume
host rejected the older account bootstrap SSH key for 81 attempts over the frozen 300-second
window. The controller requested STOP then DESTROY, account zero was proven, and the failed attempt
is retained. It performed no hash, model load, data read, network read, GPU work, training, or
science. No automatic retry occurred.

A separate five-second control qualification then tested the dedicated PARALLAX relay key on the
same volume host. SSH was GREEN, the endpoint-scoped STOP fired and was observed, the gateway was
destroyed, and the Vast account returned to zero. Only after that cheap qualification passed was a
new one-shot cache audit frozen to the proven key.

The qualified audit hashed only the exact PaliGemma 1 snapshot needed by the first scientific cell:
12 files and 11,715,866,017 bytes. All sizes and SHA-256 digests match the 2026-07-15 cache manifest;
there are zero errors. Hashing took 36.33 seconds. The small receipt was atomically written under
`/volume/parallax/cache-audits/parallax-pg1-cache-audit-v2/` before retrieval. A receipt-triggered
STOP watcher was armed with a three-second salvage grace, with the 900-second provider deadman only
as a crash backstop. Final STOP/DESTROY cleanup returned the account to zero.

This is an input-integrity result, not a model or scientific result: no model was loaded, no network
or dataset was read, no worker or H100 was created, and GPU utilization was not used. It removes the
PG1 weight-cache uncertainty from the first-cell path. The remaining blockers are the exact task
subset on cloud storage and a measured gateway-to-worker staging preflight on a cheap non-H100.

## 2026-07-17 03:47 UTC — Task semantics exact; platform packaging boundary isolated

Three cheap CPU-only volume-gateway attempts resolved the remaining task-cache ambiguity without
creating a worker or reading a model. The first canonical repository replay reproduced both exact
dataset commits, all 4,096 item identities and split counts, the confirmation seal, and a GREEN
zero-leakage audit, but rejected the package because optimized PNG bytes differed from the original
macOS serialization. The second replay forced the original Pillow 12.1.1 release and produced the
same Linux hashes and byte totals as Pillow 12.3.0. This rules out Python package-version drift and
isolates a platform serialization boundary.

The third attempt added two predeclared fingerprints. Its semantic manifest hash removes only the
serialized image SHA and byte-count fields while retaining every item ID, path, prompt, target,
candidate set, source identity, and task-specific field. It matched the original exactly at
`61cbd91498c0a6d16c8bcdf724bf9c978dd003d4d2aad7a3bd6f9394d4d93455`. The attempt also captured
the decoded-pixel hash and all exact Linux package hashes before deliberately rejecting and deleting
staging. This supports a narrow pre-science packaging amendment, not a claim that the macOS and
Linux PNG files are byte-identical.

Each attempt persisted its receipt before STOP, requested STOP before DESTROY, and ended with a
read-only Vast account audit of zero active instances. Gateway price was $0.1016296296/h and GPU
utilization stayed zero. No confirmation item, model, training step, or scientific invocation was
read. One independent reproduction of all amended semantic, decoded-pixel, and package fingerprints
is now required before atomic promotion; H100 remains NO-GO until it passes.

## 2026-07-17 03:51 UTC — Independent task replay GREEN and atomically promoted

`parallax-task-cache-v6` independently reproduced every amended gate: semantic items
`61cbd914…`, decoded pixels `4132cee9…`, content `849d9672…`, audit `388bdcdf…`, and items JSONL
`bfca4460…`. All 14 verification checks passed, including exact 4,096/2,560 cardinalities,
50,080,067 image bytes, payload ceiling, and all three zero-leakage split firewalls. Only then was
the staging directory atomically renamed to `/volume/parallax/task-cache/parallax_tasks_v1`.

The durable bank occupies 52,744,480 bytes. Materialization plus hashing took 73.29 seconds. The
receipt-triggered STOP path fired, STOP preceded DESTROY, and the final Vast account audit is zero.
The gateway GPU remained unused; no worker, model, training, confirmation evaluation, or scientific
invocation occurred. This closes task input identity. The remaining pre-H100 blocker is a bounded
gateway-to-worker staging rehearsal using a cheap non-H100 worker; H100 remains NO-GO.

## 2026-07-17 04:05 UTC — First-cell staging plan audited and frozen

The staging audit caught a firewall mistake before rental: transferring the newly durable full task
bank would put confirmation-capable files on accelerator scratch. The frozen rehearsal instead
routes the canonical compact JSONL by the `split` field without deserializing confirmation prompts or
targets, emits all 3,072 train/discovery rows, and copies only the exact 120 bean images registered
for the PG1 optimizer-scale panel. `items.jsonl`, `confirmation.sha256`, and every confirmation image
are structurally forbidden from the package.

The other payload is exactly the 12-file, 11,715,866,017-byte PaliGemma-1 snapshot re-audited in
`parallax-pg1-cache-audit-v2`. The gateway will dereference cache symlinks during direct rsync; the
worker then verifies the exact file set, sizes, and SHA-256 values before publishing a small atomic
result. No worker command can load the model or run GPU work. The result is mirrored to the volume
before STOP and DESTROY, and both independent lifecycle deadmen remain armed.

A read-only all-region market preflight found 77 eligible CUDA-13 non-H100 workers. The literal
cheapest was an RTX A2000 at $0.0552963/h; the unique volume gateway was $0.1016296/h. Runtime is
hard-capped at 2,400 seconds with no retry. All 140 lifecycle and staging tests pass, including the
physical confirmation-exclusion fixture. H100 remains NO-GO.

## 2026-07-17 04:26 UTC — Cross-region serial staging rejected; teardown path proven

The bounded rehearsal selected the frozen cheapest eligible non-H100 worker, an RTX A2000 in
Poland at $0.0552963/h, while the local-volume gateway remained in Norway at $0.1016296/h. The task
router created the registered discovery-only subset before transfer: confirmation-capable package
files were forbidden, and the worker received no command capable of model loading or GPU work.

The transfer path itself failed the economic gate. A direct worker byte sample rose from
3,102,358,917 to 3,266,985,349 bytes over 39 seconds: 164,626,432 bytes, or 4.03 MiB/s. Even a
conservative remaining-payload estimate was 8,448,880,668 bytes, requiring 2,001.54 more seconds at
that rate. Only 1,435 seconds remained under the frozen 2,400-second cap. The projected overrun was
566.54 seconds, so the rsync process was terminated rather than spending the rest of the allowance
on a run that could not complete. No retry occurred.

The failure path behaved correctly. The gateway converted rsync's SIGTERM into a 641-byte atomic
RED result recording zero confirmation reads, zero science evaluations, no model load, and no GPU
work. The supervisor proved the artifact durable 3.32 seconds after job finalization, requested
STOP then DESTROY, and both actions succeeded on their first attempts. An independently authorized
volume reattachment reproduced the receipt, manifest, upload journal, result size, and result
SHA-256; its inspection packet is GREEN. The inspection gateway also destroyed itself and the final
Vast account audit reports zero active instances.

This is a clean infrastructure boundary, not scientific evidence: serial cross-region transfer
from a machine-local Vast volume is inadmissible for H100 first-cell staging. Vast's own current
documentation states that instance copy remains subject to the same single-link constraints and
recommends high-bandwidth cloud storage for substantial multi-instance movement. The next gate is
therefore an exact content-addressed object-store mirror plus a tiny cheap non-H100 download-rate
and hash test. The Vast volume remains the large-artifact system of record. H100 remains NO-GO.

## 2026-07-17 04:40 UTC — Co-located input volume unavailable; one-object S3 gate frozen

A read-only all-region join tested the only route that could eliminate accelerator staging
entirely: create a temporary local volume on the eventual H100 machine, copy inputs before renting
the GPU, then attach the already-populated volume at launch. Eleven H100 offers and 87 eligible
local-volume offers were live, but their machine-ID intersection was empty. The cheapest H100 was a
$1.74028/h H100 SXM in Washington; even the 8.8–9.1 Gbps advertised H100 machines exposed no local
volume. The route is unavailable under current supply and no resource was created.

Vast's current documentation identifies object storage as the cross-host equivalent and recommends
pulling weights from S3/R2/GCS on boot. A deliberately tiny write-side gate is now frozen before any
full mirror: one real 17,549,604-byte PG1 `tokenizer.json`, already covered by the exact GREEN cache
audit, uploads to a private content-addressed key in the existing versioned PARALLAX S3 bucket.
The S3 service must validate the registered SHA-256 checksum and report SSE-S3 AES256. The object
must be absent before the one-shot authorization is consumed.

AWS signing stays on the control plane and uses only `--profile fuelos --region us-east-1`. The
gateway receives a single-object, short-lived presigned PUT URL; no AWS credential leaves the
laptop, and the URL is deleted before network I/O and excluded from every result and log. Only the
cheapest same-machine volume gateway may run, with no worker, model load, GPU work, science, or
confirmation read. A durable result triggers STOP, DESTROY follows, the account must return to
zero, and the absolute lifecycle ceiling is $0.039. Passing this write test still authorizes only a
separate cheap non-H100 download-rate probe, not the full model and not H100 science.

## 2026-07-17 04:43 UTC — First object-mirror release failed closed before cache read

The v56 one-shot created the cheapest unique volume gateway, then stopped at the controller's
closed SSH control-socket role map: `object-mirror` had not been registered to a short socket
prefix. No source file was read, no network upload began, no S3 object was created, no AWS
credential was transmitted, and no worker or science process existed. The controller's `finally`
path requested cleanup and the final Vast account audit is zero; the destination still returns S3
404. The consumed authorization is retained and will not be reused.

The correction registers exactly `object-mirror` → `po` in the existing closed role-to-prefix map
and adds it to the short-path regression test. All 157 tests pass. A separate v57 lifecycle freeze
and v2 mirror contract bind only that mechanical correction; the object, cache source, byte count,
SHA-256, bucket, key, price ceiling, deadmen, and zero-science boundary are unchanged. This is an
explicitly reviewed new one-shot, not an automatic retry. H100 remains NO-GO.

## 2026-07-17 04:47 UTC — Package-coupling failure isolated before source or S3 access

The v57 correction passed the control-socket boundary and staged the remote command, then failed
before entering the uploader: Python module mode imported `infra.vast.parallax.__init__`, which in
turn requires unrelated DAG and launch-packet modules that were intentionally absent from the
minimal upload bundle. The command returned 1, no durable job result was produced, the controller
destroyed the gateway, account zero was proven, and the S3 destination remains 404. Again there was
no cache read, AWS credential transmission, upload, worker, GPU work, or science.

The correct minimal boundary is not to copy the package dependency tree. The v58 correction copies
only the standalone `s3_object_mirror.py` file and invokes it directly by absolute path. A new
regression test executes that exact file as a standalone CLI; the full suite is 158/158 green. The
v3 mirror contract and v58 lifecycle preserve every object, hash, cost, security, and no-science
binding while naming this sole mechanical correction. No prior authorization is reused and no
automatic retry exists. H100 remains NO-GO.

## 2026-07-17 04:50 UTC — One-object S3 mirror mechanism GREEN

The direct-entrypoint gate completed. The gateway independently hashed the registered real PG1
`tokenizer.json`, deleted its short-lived signed URL before network I/O, and uploaded exactly
17,549,604 bytes in 2.0501 seconds (8,560,388 B/s, 8.16 MiB/s). S3 returned the same base64 SHA-256
checksum supplied in the frozen contract. A separate control-plane `HeadObject` with checksum mode
enabled reproduced the exact byte count, checksum, hex SHA metadata, AES256 server-side encryption,
and immutable version ID.

The durable Vast result records zero AWS credentials on the gateway, zero URL persistence, zero
confirmation reads, zero science evaluations, zero model loads, and zero GPU work. Result-triggered
STOP was armed, the controller destroyed gateway 45140902, and the final Vast account audit is
zero. No worker was created.

This proves a secure exact write path, not a performant first-cell read path. Norway-to-S3 upload
throughput is not evidence about S3-to-worker throughput and cannot authorize a full 11.716 GB
mirror. The next admissible action is a separate cheap non-H100 probe that downloads the small real
object repeatedly with the same parallelism planned for the three model shards, verifies exact
bytes and SHA-256, and projects the full-cache staging window from measured worker-side throughput.
H100 remains NO-GO.

## 2026-07-17 05:12 UTC — Worker-side object-store rate gate frozen

The read-side gate uses the immutable S3 version already qualified above. A version-bound presigned
GET is generated locally from the literal `fuelos` profile in `us-east-1`; no AWS credential is sent
to Vast, the URL travels only over stdin, and its gateway secret file is deleted before download.
The cheapest all-region eligible non-H100 worker must meet reliability 0.99, CUDA 13, and an
advertised 500 Mbps downlink floor. No H100 is eligible.

The worker downloads the real 17,549,604-byte `tokenizer.json` 48 times through three parallel
streams, writes and fsyncs every copy, and independently verifies every SHA-256 before deleting the
842,380,992-byte scratch set. The measured aggregate rate projects the exact 11,715,866,017-byte PG1
cache. Promotion requires all 48 hashes and a projected full-cache window of at most 300 seconds;
anything slower is RED and cannot authorize a full mirror. Runtime is capped at 150 seconds inside
a 180-second job window and 290-second worker hard stop, with no retry.

The laptop stages only the small registered source files individually. The launch path no longer
creates or extracts a local archive. The detached gateway supervisor must persist the atomic worker
result to the volume before STOP then DESTROY; a separate one-shot volume reattachment may retrieve
only that small content-addressed result after account zero. The complete suite is 168/168 green and
both launch and inspection freezes validate against exact source, job, market, and prior S3 receipts.
This is network/storage instrumentation only: no model, task data, confirmation item, GPU work, or
scientific evaluation is permitted. H100 remains NO-GO.

## 2026-07-17 05:10 UTC — First read-gate release failed closed at proxy SSH

The v1 release created only the volume gateway. Vast reported its proxy endpoint running, but that
endpoint rejected the exact registered SSH key for all 95 attempts in the frozen 300-second
bootstrap window. The local reaper and controller cleanup destroyed gateway 45141651 and the final
account audit is zero. No worker, S3 GET, source byte, model, task item, GPU operation, or science
process existed.

Before changing code, the same key was tested against the same live instance's provider-published
direct `22/tcp` mapping. It authenticated immediately, isolating the failure to Vast's proxy
endpoint rather than the key, image, host, or volume. The v2 release now deterministically prefers
the advertised direct public-IP/host-port mapping and falls back to the proxy only when no direct
mapping exists. Both SSH and SCP, including gateway-to-worker relay coordinates, share that single
endpoint resolver. Two regressions cover direct preference and proxy fallback; the full suite is
170/170 green. The scientific and rate contracts are unchanged, and the failed one-shot is retained
rather than reused. H100 remains NO-GO.

The v2 launch then armed successfully, released the detached supervisor, and created only the
frozen RTX A2000 worker. Both gateway and worker reported zero GPU utilization. After the supervisor
finished, both instances disappeared and the account returned to zero before inspection. The first
inspection authorization failed before creating a gateway because a generic budget check required a
positive worker ceiling even for the gateway-only inspection path. The correction applies the
already-existing gateway-only budget validator to inspection and adds a regression proving that an
uncreated worker's market price is irrelevant. The suite is 171/171 green. A fresh inspection-only
authorization is required; the consumed pre-mutation claim is retained.

## 2026-07-17 05:24 UTC — Exact S3 read path RED on rate; full mirror rejected

Independent inspection recovered the 1,161-byte atomic result and verified its content-addressed
SHA-256 against the durable manifest and reattachment receipt. All 48 downloads completed with zero
errors: 842,380,992 bytes were written, fsynced, hashed, and deleted through three parallel streams.
The mechanism is exact.

The rate gate failed decisively. The Poland RTX A2000 worker sustained 12,168,158 B/s (11.60 MiB/s)
over 69.23 seconds. At that measured aggregate rate, the exact 11,715,866,017-byte PG1 cache would
take 962.83 seconds, 3.21 times the frozen 300-second ceiling. S3 improved materially over the prior
4.03 MiB/s serial Vast path, but not enough to make the first-cell staging window admissible. The
full S3 model mirror is therefore not authorized, and neither is H100 science or an automatic retry.

The safety result is GREEN: the version-bound object and every copy matched; no AWS credential or
URL persisted; model loads, task reads, confirmation reads, GPU work, and science evaluations were
all zero. Both live GPUs were observed at zero utilization. The supervisor proved durability 73.43
seconds after release, STOP preceded DESTROY, independent inspection passed with no verification
errors, and the final Vast account audit is zero. The next gate must change topology materially
rather than repeat either known slow path.

## 2026-07-17 05:29 UTC — Representative H100 network-only gate frozen

The A2000 result cannot estimate the actual H100 topology: its Poland host advertised 817 Mbps but
delivered 97 Mbps from S3 us-east-1. A fresh read-only all-region query found seven H100s compatible
with the exact CUDA-13 runtime and at least 500 Mbps advertised downlink. The literal cheapest is a
US H100 PCIe at $1.96694/h with 3,064 Mbps advertised downlink, a materially different topology.

One representative network-only gate is therefore admissible before abandoning object storage. It
reuses the exact immutable object, 48-copy/three-stream/842,380,992-byte workload, all hash checks,
and 300-second projection boundary. The H100's GPU is disabled and must remain at zero utilization;
model, task, confirmation, and science reads remain forbidden. The exact runtime driver floor is
enforced before price sorting. Runtime is still 150 seconds, the worker hard stop is 290 seconds,
the price ceiling is $2/h, and no retry exists. Passing would authorize only design of the full
mirror, not science; failing would kill this topology. The suite is 172/172 green and the Vast
account is zero before launch.

## 2026-07-17 07:14 UTC — Batch cache-mirror rehearsal frozen

The four authoritative PARALLAX artifacts were re-audited against current evidence. The next
unmet load-bearing requirement is G5 storage publication, not another H100 probe. The persistent
volume already contains the exact PG1 snapshot: 12 files and 11,715,866,017 bytes, all independently
hashed. The H100 download topology projects that cache at 237 seconds and clears its frozen gate.

The full-mirror mechanism now uses one content-addressed, versioned, atomic S3 PUT per file. It
rehashes every source on the volume, permits reuse only after an exact versioned HEAD, generates
single-use URLs with literal `fuelos`/`us-east-1`, deletes the URL file before source reads, verifies
every destination HEAD afterward, writes its result durably, and triggers immediate STOP then
DESTROY. AWS credentials never leave the control plane. Failed PUTs publish no partial object;
successful content-addressed objects remain auditable for a separately frozen continuation.

Before weight shards, the exact code path must mirror all nine non-weight files: 21,918,641 bytes,
three streams, eight absent uploads plus one exact tokenizer reuse. The deadman is 300 seconds and
there is no retry, worker, GPU, model load, confirmation read, or science action. Only a GREEN batch,
exact nine-object S3 manifest and account zero authorize the three large shards. The suite is
184/184 green, the lifecycle/spec validations pass, and the Vast account is zero before mutation.

The first rehearsal authorization failed after gateway SSH but before any source read or S3
mutation: the new `cache-mirror` SSH control-socket role had not been registered in the launcher's
short-path allowlist. Final account audit was zero and an independent S3 listing still contained
only the previously proven tokenizer object. The consumed attempt and its read-only preflight are
retained. The repair registers a dedicated `pm` socket prefix and adds it to the existing portable
path regression. A separately frozen v2 changes no transfer semantics, still covers only the 21.9 MB
non-weight batch, and remains mandatory before any weight shard.

## 2026-07-17 06:31 UTC — Managed-template private-runtime gate GREEN

The exact composition passed on the frozen Romanian RTX 3060 at $0.05393/h. Vast retained the
official template's Jupyter-direct, SSH-direct, and SSH-proxy launch modes while resolving the exact
private ECR digest. SSH became usable and all five required commands passed. CUDA remained hidden;
the job used no GPU, model, dataset, task, or science input.

The deterministic plant exited successfully at 5.02 seconds. All three artifacts, exactly 2,752,649
bytes, were durable at 7.32 seconds, and the complete worker lifecycle ended at 8.71 seconds. STOP
and DESTROY each succeeded on attempt one. The first later inspection authorization hit a transient
volume-host create rejection before any instance existed and proved account zero. A separately
frozen inspection after detach settled reattached successfully, reproduced all three exact hashes,
verified the manifest and receipt with zero errors, destroyed its gateway, and again proved account
zero.

This closes the infrastructure diagnosis: the private runtime itself is not the blocker. The
failure boundary is the raw `--image --ssh --direct` construction; managed-template launch mode can
carry the exact private image. The only untested composition is that exact construction on H100.
The next gate is therefore one tiny H100 run with no download and no GPU work. It must pass before
the H100 network-rate gate or any science is authorized.

## 2026-07-17 06:36 UTC — Exact H100 composition gate frozen

A fresh read-only all-region query found ten eligible CUDA-13 H100s. The literal cheapest is a US
H100 PCIe at $1.96889/h on machine 141956—the same machine where the raw private-runtime launch
previously failed before SSH. That makes this a strong paired boundary test: hardware, private
digest, and registry path recur; only the now-proven managed-template construction changes.

The gate permits no download, GPU work, model, data, task, or science input. It produces only three
deterministic artifacts totaling 2,752,654 bytes. Provider loading is bounded at 600 seconds; paid
pre-arm time is 60 seconds, runtime 30 seconds, and worker hard stop 140 seconds. A pass authorizes
only the H100 network-rate gate; a fail stops before download or science. No retry exists. The exact
spec and job validate, 174/174 tests pass, and the Vast account is zero.

## 2026-07-17 06:47 UTC — Paired H100 composition gate GREEN

The decisive paired test passed. On machine 141956—the exact H100 host where the private runtime
previously exited before SSH under raw `--image --ssh --direct` mode—the managed template plus the
same immutable private digest reached SSH and passed all five required commands. The tiny job exited
at 7.27 seconds; 2,752,654 exact bytes were durable at 12.08 seconds; the complete lifecycle ended
at 13.36 seconds. STOP and DESTROY succeeded on attempt one. Independent volume reattachment found
3/3 artifacts, zero errors, and final account zero. GPU work remained zero.

This is stronger than an across-host comparison: hardware and image recur, while launch construction
changes. The raw launch construction is therefore the causal pre-SSH failure boundary. The exact
runtime path needed for research is now operational on H100. The pre-registered next gate is the
842,380,992-byte S3 rate probe on this managed construction; only its 300-second projection boundary
can authorize a full input mirror.

## 2026-07-17 06:51 UTC — H100 network-rate gate frozen

The fresh all-region market still selects paired machine 141956 at $1.96889/h; nine H100s clear the
CUDA-13 and 500 Mbps advertised-downlink floors. The exact GREEN managed-template/private-runtime
construction is mandatory. The immutable, version-bound S3 object and instrument are unchanged:
48 hash-verified copies across three streams, 842,380,992 bytes maximum, projected onto the full
11,715,866,017-byte cache. The pre-registered threshold remains 300 seconds.

CUDA is hidden and GPU, model, task, confirmation, and science work are all zero. The presigned GET
is generated with literal `fuelos`/`us-east-1`; AWS credentials never reach Vast and the URL is not
persisted. Runtime is 180 seconds, the worker hard stop 290 seconds, and no retry exists. Full mirror
and science remain forbidden unless the projection passes. The exact spec/job validate, 174/174
tests pass, and the Vast account is zero.

## 2026-07-17 06:58 UTC — H100 network-rate gate GREEN

The exact H100 topology crossed the frozen boundary. All 48 version-bound downloads completed and
matched the immutable SHA-256, totaling 842,380,992 bytes in 17.04 seconds: 49,433,825 bytes/s
(47.14 MiB/s). Projecting the full 11,715,866,017-byte input cache gives 237.00 seconds, 63.00
seconds under the pre-registered 300-second ceiling. The observed rate is 1.266× the minimum needed
and 4.06× the cheap A2000 topology that projected 962.83 seconds.

The result artifact was durable before teardown and independently reattached. STOP and DESTROY each
succeeded on attempt one; final account audit is zero. AWS credentials were absent on Vast, the
presigned URL was not persisted, and GPU/model/task/confirmation/science work were all zero.

The honest boundary is topology, not S3 itself: the cheap worker path is too slow, while the actual
H100 research path clears the cache window. This authorizes design and audit of the full immutable
input mirror with per-object hashes and atomic publication. It does not authorize an unaudited bulk
run or science yet.

The selected US H100 PCIe pulled the full pinned runtime image but never opened either published SSH
endpoint; Vast then moved it to terminal `exited` during worker qualification. The launcher never
released GPU work or the S3 download, destroyed both gateway and worker, and proved final account
zero. This is a host/runtime startup failure, not a rate adjudication. The exact offer and machine
must be excluded. No automatic retry is permitted; a new release may target only the newly cheapest
compatible host after a fresh market read.

The fresh read found a newly available, cheaper compatible H100 NVL in Iowa at $1.95479/h with
27,887 Mbps advertised downlink. Excluding only the exited machine leaves seven candidates. A v2
one-shot binds that exact exclusion and otherwise leaves every byte, hash, timeout, adjudication,
and no-GPU/no-science control unchanged. The account is zero and 172/172 tests pass.

The Iowa H100 independently reproduced the startup boundary. The full pinned image completed its
provider pull/build and Vast briefly reported `running` with zero GPU utilization, but neither direct
nor proxy SSH became usable before the instance transitioned to terminal `exited`. The lifecycle
controller released no download or GPU work, destroyed the gateway, and proved final account zero.
Two distinct CUDA-13-compatible H100 hosts have now failed before SSH while the same image passed the
earlier A2000 runtime qualification. A third blind full-image retry is forbidden. The next admissible
instrument is a tiny stock-image H100 access control that separates Vast H100 host readiness from
the custom runtime image; only after that result may the image boundary be redesigned.

## 2026-07-17 05:46 UTC — Stock-image H100 access control frozen

The control changes exactly one load-bearing variable: the worker image. It replaces the 4.34 GB
custom runtime with the independently registered 1.313 GB Vast stock image digest. The two exited
custom-runtime machines are excluded. A fresh read-only all-region market query leaves eight
eligible CUDA-13 H100s; the literal cheapest is a US H100 PCIe at $1.93380/h with 7,432 Mbps
advertised downlink.

Success requires SSH readiness, the five required live commands, and 2,752,643 exact deterministic
plant bytes mirrored durably before STOP then DESTROY. `CUDA_VISIBLE_DEVICES` is empty and the job
has no model, dataset, S3, package-install, or science command. The runtime window is 30 seconds,
worker hard stop 140 seconds, and no retry exists. Passing isolates the custom runtime image;
failing isolates the Vast H100 host/access path. It cannot authorize science. The frozen spec and
job validate against the exact market, stock registry, and two-host boundary receipts; 172/172 tests
pass and the account is zero.

The stock digest reached provider `running` on a third H100 machine with GPU utilization zero, but
again neither SSH endpoint became ready before Vast changed the instance to terminal `exited`.
No planted job was released. The launcher destroyed the gateway and proved account zero. Because
this reproduces across two custom-runtime hosts and one stock-digest host, the custom runtime image
as sole cause is rejected. The shared remaining factor is the raw CLI `--image --ssh --direct`
construction or H100 host access itself.

Current Vast documentation recommends its managed NVIDIA CUDA template with automatic
machine-compatible tag selection and Jupyter+SSH launch configuration. That template is materially
different from another image retry. One exact current-template control may distinguish launch-mode
construction from host access; another raw image-mode H100 attempt is forbidden.

## 2026-07-17 05:58 UTC — Official-template H100 control frozen

The current official NVIDIA CUDA template was queried read-only and bound by template hash
`a49dfc59f765f8c5b9c1e0c3a318a486`. Vast marks it recommended and cached; it uses the managed
automatic CUDA tag, Jupyter launch mode, direct Jupyter, and direct SSH. Current Vast documentation
explicitly recommends managed templates and direct SSH for reliable access.

All three raw-image failed machines are excluded. With the template's required 32 GB disk, seven
H100s remain; the literal cheapest is an H100 NVL in Florida at $2.14222/h. The controller passes
only the official template hash, disk, label, and cancel-unavailable flag, so it cannot accidentally
override the template's startup script or launch mode. After SSH only, it persists the instance
label needed by the existing scoped lifecycle deadmen.

The same tiny deterministic no-GPU plant remains: 2,752,646 exact bytes, 30-second runtime, and a
140-second worker hard stop. A pass isolates raw launch-mode construction. A fail isolates current
H100 supply/access beyond our image choice. Neither result authorizes science. The full suite is
173/173 green, the frozen spec and job validate, and the Vast account is zero.

## 2026-07-17 06:06 UTC — H100 access GREEN; raw launch mode isolated

The official-template control reached SSH on the frozen Florida H100 NVL. Vast resolved the managed
automatic tag to `vastai/base-image:cuda-13.0.3-auto` and exposed Jupyter-direct, SSH-direct, and
SSH-proxy modes. All five required commands passed before release. The tiny job finished in 6.92
seconds and produced all three exact artifacts, 2,752,646 bytes with zero manifest errors.

Durability was proven at 11.32 seconds, post-job finalization took 4.39 seconds, and the complete
lifecycle ended at 14.20 seconds. STOP and DESTROY each succeeded on their first attempt. Independent
volume reattachment reproduced the manifest, receipt, journal, and all three artifact hashes; the
inspection packet is GREEN and final account audit is zero. GPU work, model/data/network reads, and
science evaluations were all zero.

The causal infrastructure result is now narrow and useful: H100 availability is not the blocker,
and the custom runtime image is not the sole cause. Three raw `--image --ssh --direct` constructions
failed across custom and stock digests; the managed official-template construction passed. The next
gate must therefore run cheaply on non-H100: inherit the GREEN official launch mode while overriding
only its image with the exact private full runtime plus ephemeral ECR login. No raw image-mode H100
retry and no science are authorized.

## 2026-07-17 06:12 UTC — Managed-template private-runtime gate frozen

The highest-leverage remaining launch variable is now isolated on the cheapest suitable non-H100.
The worker inherits the exact GREEN official NVIDIA CUDA template hash and overrides only its image
with the immutable 4.34 GB private ECR runtime. Registry credentials come ephemerally from literal
AWS profile `fuelos` in `us-east-1`; they are neither written to a spec nor persisted on either
instance. The managed startup script, Jupyter+SSH launch mode, and direct-access settings remain
untouched.

A read-only all-region query found 84 CUDA-13 nonresearch candidates. The literal cheapest at query
time is an RTX 3060 in Romania at $0.05393/h, below the frozen $0.08/h ceiling. The gate disables
CUDA and permits only the three deterministic plant artifacts, exactly 2,752,649 bytes. It reads no
model, dataset, task, or science input. Provider loading is bounded at 600 seconds; after readiness,
the worker has a 60-second pre-arm ceiling, 30-second runtime, and 140-second hard stop. There is one
authorization and no retry. A pass authorizes only the same tiny construction on H100; a fail stops
before H100. The implementation and exact spec/job validate, 174/174 tests pass, and the Vast
account is zero before launch.

## 2026-07-17 07:29 UTC — Batch mirror rehearsal GREEN; full PG1 mirror frozen

The corrected gateway-only rehearsal mirrored every non-weight PG1 cache file: nine files and
21,918,641 exact bytes. Eight absent objects were atomically published; the pre-existing tokenizer
object was reused only after an exact versioned HEAD. The remote deleted its presigned-URL secret
before reading the source, received no AWS credentials, performed no automatic retry, and used no
worker, GPU, model load, confirmation item, or science item. The durable result triggered STOP then
DESTROY and the independent final account audit is zero.

The promotion gate now cryptographically binds four rehearsal receipts and checks their semantics,
not merely their presence. The separately frozen full mirror covers all 12 audited files and exactly
11,715,866,017 bytes. Nine immutable versions must be reused, so only the three weight shards can be
uploaded. They use three parallel single-PUT streams, source-side SHA-256 revalidation, versioned
post-upload HEAD verification, a 1,200-second per-file timeout, a 1,200-second lifecycle deadman,
and a maximum frozen gateway exposure of $0.064. The full 184-test suite is GREEN and the Vast
account is zero. This remains input infrastructure only; it cannot authorize H100 science.

## 2026-07-17 07:36 UTC — Full PG1 input mirror GREEN

The one-shot full mirror completed in 233.58 seconds. It reused the nine exact rehearsal versions
(21,918,641 bytes) and atomically published only the three weight shards (11,693,947,376 bytes).
The controller's post-publication manifest is GREEN for all 12 files and 11,715,866,017 bytes with
no errors. A separate control-plane adjudication repeated version-qualified HEADs for every object
and matched content length, SHA-256 checksum, immutable version ID, AES256 server-side encryption,
and SHA-256 metadata on all 12.

The gateway received no AWS credentials, deleted the URL file before source reads, persisted no
URL, loaded no model, evaluated no confirmation or science item, and performed no GPU work or
automatic retry. Its durable receipt triggered STOP then DESTROY; both controller and independent
account queries report zero active Vast instances. The H100 hydration gate may now be designed and
frozen against these exact versions. Science remains locked until hydration itself passes.

## 2026-07-17 07:47 UTC — Full H100 hydration gate frozen after tiny local rehearsal

The new hydration instrument binds all 12 immutable S3 versions and the exact 11,715,866,017-byte
total. It sends version-bound presigned URLs through the gateway without AWS credentials, deletes
the URL file before download, streams exactly three files concurrently, verifies SHA-256 while
writing, and atomically renames the complete snapshot into the exact Hugging Face revision path
only after every file passes. A failure removes the partial snapshot and cannot release science.

Before any H100 release, a tiny 12-file local fixture exercised the actual remote hydration body,
including concurrent downloads, per-file hashes, whole-snapshot atomic publication, and partial
cleanup. The complete suite is 190/190 GREEN. A fresh all-region read found eight compatible H100s;
the literal cheapest is the previously controlled H100 PCIe machine 141956 at $1.96889/h. The exact
managed-template/private-runtime construction already passed on that machine. The H100 window is
600 seconds, hard STOP is 700 seconds, GPU visibility is disabled, and no model load, task data,
confirmation item, science item, or retry is permitted. The Vast account is zero before release.

## 2026-07-17 07:58 UTC — Full H100 hydration GREEN in 140.66 seconds

The exact H100 gate hydrated all 12 immutable PG1 versions and 11,715,866,017 bytes into the frozen
Hugging Face snapshot path in 140.66 seconds (79.43 MiB/s aggregate). Every per-file size, SHA-256,
and version matched, and the whole snapshot became visible only through the final atomic rename.
This clears the frozen 300-second input boundary with more than half the window remaining.

The foreground job finished at 145.90 seconds, durability was proven at 148.17 seconds, and the
complete lifecycle ended at 149.68 seconds. STOP and DESTROY each succeeded on attempt one. A
separate volume reattachment reproduced the one 3,472-byte receipt and its manifest hash; the
inspection and independent account query are GREEN with zero active Vast instances. H100 GPU work,
model loads, confirmation and science items, AWS credentials, URL persistence, and retries were all
zero. This authorizes only a separately frozen tiny model-load plus one frozen discovery anchor;
confirmation remains sealed and the science matrix remains locked.

## 2026-07-17 08:09 UTC — PG1 offline synthetic forward smoke frozen

The confirmation firewall was re-audited before implementation: no confirmation or discovery item
may be consumed for runtime smoke. The corrected gate therefore rehydrates the exact 12-file PG1
snapshot, forces offline mode, loads exactly one model in bfloat16 with eager attention and
`use_cache=false`, and runs one fixed synthetic 224×224 RGB anchor with a fixed caption prompt and
suffix. It checks processor keys, suffix alignment, finite loss/logits, the component inventory,
decoder depth, parameter count, device/dtype, peak memory, and exact snapshot provenance.

The actual remote hydration body is reused unchanged. Five model-smoke scope tests plus the full
195-test suite are GREEN; discovery and confirmation counts are both zero by validator. A fresh
all-region read again selects the controlled H100 PCIe machine 141956 at $1.96889/h. The combined
hydrate-plus-load window is 840 seconds with a tight 940-second worker hard stop and no retry. A
pass authorizes only PG1 G0/G1 discovery anchors; it cannot authorize a confirmation read or matrix.

The v1 authorization consumed correctly but became infrastructure-VOID before H100 creation: Vast
removed offer 43059435 between the launcher's fresh all-region selection and create call. Only the
gateway existed; the guarded launcher destroyed it and proved account zero. GPU work, model bytes,
secrets logged, discovery, confirmation, and science were all zero. There is no automatic retry. A
v2 may change only the run identity and bind the newly cheapest live compatible offer.

The v2 fresh selection changed at launch to a cheaper H100 SXM on machine 59184 at $2.08222/h. The
private image layer downloaded and checksum-verified, but Vast never transitioned the instance from
provider `loading` to SSH-ready within the frozen window. The launcher released no URLs, model
bytes, GPU work, or data and destroyed both instances; final account audit is zero. This is a second
consecutive supply/bootstrap VOID, not a model-smoke result. One final v3 may exclude the two failed
offers/host under a fresh all-region cheapest-compatible read. A third identical boundary stops
paid retries pending an external supply change.

The final v3 stopped before creating even the gateway: the fresh live cheapest compatible H100 was
$2.14222/h, above the frozen $2.10/h ceiling. The one-shot claim was consumed, no instance or secret
was created, and the account remained zero. Across v1–v3 the repeated boundary is current Vast H100
supply/bootstrap, not model execution: unavailable offer, provider-loading timeout, then price
ceiling. Paid retries are stopped pending supply change. A controller gap was also closed: future
post-claim market/budget failures now atomically persist a pre-create RED receipt with account audit,
rather than relying on terminal output. Confirmation remains sealed.

## 2026-07-18 05:26 UTC — Vast persistent storage retired; S3-only durability GREEN

The cost audit corrected an earlier GPU-only accounting error. Posted Vast charges for the audited
window total $50.752: $17.471 GPU, $31.153 storage, and $2.128 transfer. The dominant storage mistake
was the 4 TB volume `45042496`, billed at $0.5926/h despite only 96 GB being used. Zero instances had
therefore not meant zero recurring cost.

One final bounded RTX 3060 attachment inventoried the volume with CUDA disabled. Of 102,561,652,736
used bytes, 101,801,455,616 were reproducible model/runtime caches, duplicate source trees, or
synthetic transfer payloads. The 760,197,120 bytes of unique results, checkpoints, evidence, and
lifecycle receipts were packed into a 500,540,005-byte archive with 613 entries and SHA-256
`a51fe232777c0c6082857b39015dabcf26488020b86bbca75c6ec1c35cfa885f`.

The archive was uploaded without AWS credentials on the gateway to the private versioned PARALLAX
bucket under its content hash. AWS control-plane HEAD verified exact length, full-object checksum,
SHA-256 metadata, AES256 encryption, and immutable version
`9TQwOLvr8i2qeMgBzzAFUrPXkMOklnrx`. A full streamed restore of that exact version reproduced the
archive hash, and `zstd` verified archive integrity. Nothing heavy was downloaded to the laptop.

Only after that restore proof did the gateway stop and destroy and the 4 TB volume delete. Vast now
reports zero instances and zero volumes, so recurring Vast storage cost is exactly zero. The legacy
volume-backed mutation CLI is hard-retired. The frozen successor policy uses AWS S3 as the sole
durable system of record and allows at most 1 TB of ephemeral Vast scratch destroyed with each
instance. Infrastructure work is closed; no paid compute is authorized until a separately frozen
science gate passes a cheap or synthetic preflight.

## 2026-07-18 05:56 UTC — S3-first disposable-worker rehearsal frozen

The storage correction exposed one remaining lifecycle gap before science can resume: a worker can
self-stop after it starts, but a laptop/controller loss while Vast still reports provider loading
would precede any worker-side deadman. The replacement mechanism uses no Vast volume and no durable
Vast disk. A literal-cheapest non-H100 disposable guardian is armed on a different machine before
the worker is created. It can list/manage instances but cannot touch volumes; it owns provider-
loading and hard-runtime deadlines and destroys itself when the worker becomes terminal.

The worker's success path is now ordered around durability: atomic terminal JSON, encrypted PUT to
an exact private versioned S3 key, required HTTP 200 plus version ID, then immediate worker self-
DESTROY. The controller later downloads that immutable version and verifies full SHA-256, size,
encryption, and run/instance identity. A planted upload failure instead preserves the terminal file
and self-STOPS the worker, ending GPU billing while leaving bounded recovery possible. There is no
automatic paid retry.

Thirty focused tests are GREEN, including the planted S3 failure, result-key/signature scope,
different-machine offer exclusion, and absence of all volume flags. Live AWS checks under only the
`fuelos` profile show bucket versioning enabled, all public access blocked, and default AES256.
Vast reports zero instances and zero volumes. The live all-region non-H100 market is well inside the
frozen $0.12/h ceilings; the rehearsal's combined worst-case paid budget is $0.04. The exact one-shot
rehearsal is mechanical only: no H100, model, task data, training, or science read. A pass may only
authorize a separately frozen H100 gate.

## 2026-07-18 06:06 UTC — Rehearsal v1 RED; guardian liveness race caught cheaply

The one-shot rehearsal did its job and is RED. The $0.0561/h GTX 1660 Super guardian reached
running, accepted SSH, and wrote its armed marker. Only then did the controller create a $0.0579/h
RTX A2000 worker on a different machine. While that worker was still provider-loading, an
independent account query showed that the guardian had disappeared. The controller was interrupted
immediately; its `finally` cleanup destroyed the worker. Final Vast state is zero instances and zero
volumes, and the exact S3 result key is absent. No job, H100, model, data, training, or science read
started.

The guardian's own ephemeral receipt disappeared with it, so its exact terminal reason cannot be
claimed from direct evidence. Source audit nevertheless found a concrete unsafe branch compatible
with the timing: after first discovering a worker, one successfully returned but transiently
incomplete instance list was treated as proof that the worker had gone, causing guardian self-
destroy. The controller also checked the guardian only at arm time, not continuously through worker
provider-loading and SSH bootstrap. Both are real defects independent of which one fired first.

The correction requires ten consecutive successful absent observations, never counts API/listing
errors as absence, and injects guardian-liveness checks into every worker bootstrap poll. V1's
authorization remains consumed; any corrected rehearsal must have a new frozen identity and still
cannot authorize H100 or science without a clean pass.

## 2026-07-18 06:16 UTC — Rehearsal v2 RED at the bootstrap budget; runaway billing guard works

V2 fixed the v1 race in live conditions. The guardian remained running while a different-machine
RTX A2000 worker moved through provider loading and eventually accepted SSH. The controller staged
and launched the terminal worker. At the frozen 240-second boundary, however, the guardian set the
worker's intended state to stopped and self-destroyed. The S3 terminal key remained absent. The
controller's final cleanup destroyed the stopped worker; Vast is again zero instances and zero
volumes. There was no H100, model, data, training, or science read.

This is RED overall because S3 publication plus worker self-destroy was not reached. It is also a
positive live safety result: guardian liveness, different-machine independence, provider-loading
coverage, and hard STOP all worked, ending billing without laptop intervention. No claim is made
about whether the tiny remote job began executing before STOP because its ephemeral log was not
durable.

The budget clock itself was too coarse: it began at first worker discovery, charging provider-
loading time against the running-job deadline even though loading already has its own separate
timeout. Future code starts hard runtime at the first provider `running` observation. The controller
also now exits S3 polling immediately if Vast reports stopped rather than waiting out a result that
cannot appear. Both changes are unit-tested only; a third paid rehearsal is not authorized. The
infrastructure is left fail-closed, and H100/science remain locked pending a separately justified
fresh gate rather than an automatic retry.

The teaching-state map is `visuals/parallax_s3_ephemeral_lifecycle_state_v1.svg`: it distinguishes
the green live STOP boundary from the still-amber combined S3-publication/self-destroy boundary and
records execution freeze v71 directly in the graphic.

## 2026-07-18 06:25 UTC — Stock transport isolation gate frozen

The two RED rehearsals answered the runaway-billing question but not the terminal-publication
question. Both target workers pulled the 4.34 GB private science runtime even though the mechanical
job needed only Python and `nvidia-smi`; v2 consumed its startup budget before S3 durability. The
next gate removes that confound rather than extending a timeout or repeating the same run.

The exact S3 terminal worker and different-machine guardian are unchanged. Only the target startup
surface changes to the already-proven 1.31 GB stock image, direct SSH, and 10 GB ephemeral disk; ECR
login and the managed-template override are absent. The gate reads no model or task data and cannot
select H100. Its sole question is whether a live worker receives S3 HTTP 200 plus a version ID before
self-DESTROY, followed by control-plane hash/encryption/identity verification and account zero.

Thirty-four focused tests, overlay validation, live `fuelos` S3 safety checks, and zero Vast
instances/volumes are GREEN. The two cheapest eligible different-machine offers are currently
$0.0561/h and $0.0694/h; the one-shot total ceiling remains $0.04. Execution freeze v72 authorizes
only this stock transport gate. A pass clears transport only, never H100 or science.

## 2026-07-18 06:31 UTC — Stock transport gate RED; missing runtime directory named

The isolated gate is RED before S3. The different-machine guardian and stock worker both reached
running, and an independent direct SSH command succeeded on the worker. Remote inspection found no
terminal-worker process and no files under `/workspace/parallax`; the controller later entered S3
polling anyway, then the guardian stopped the nondurable worker at its hard deadline. S3 remained
404 and final Vast state returned to zero instances/zero volumes. No H100, model, data, training, or
science read occurred.

The root cause is exact: the detached shell redirected `worker.log` into `/workspace/parallax`
before that directory existed. Shell redirection failed before Python started, while the parent SSH
shell still returned zero for the detached command. This is why removing the private-image confound
did not produce a terminal result and why S3 itself still has no live adjudication.

The correction creates the runtime directory before redirection and verifies the spawned PID. The
audit also caught a deeper cleanup bug: the controller's unconditional `finally` DESTROY contradicted
the worker's promised STOP-and-preserve behavior after S3 failure. Cleanup now marks release before
SSH, DESTROYs only before release or after S3 proof, and otherwise STOPs while preserving scratch.
Thirty-seven focused tests are GREEN, including both the command-order plant and the
nondurable-scratch preservation plant. No further paid action is implied by this correction.

## 2026-07-18 06:35 UTC — Corrected stock transport v2 frozen

A new run is justified because stock v1 never started the terminal worker and therefore supplied no
S3 verdict. The v2 overlay is bound to that exact RED receipt. Its only changes are a fresh one-shot
identity/key, runtime-directory creation before redirection, spawned-PID verification, and
STOP-preserve cleanup after release without durability. Image, provider, prices, deadlines,
different-machine guardian, job, S3 contract, and zero scientific scope are unchanged.

All 37 focused tests and schema-4 overlay validation are GREEN. Vast is zero/zero and the current
two cheapest distinct-machine offers are both $0.0561/h. Execution freeze v74 authorizes exactly one
corrected stock transport gate under the same $0.04 ceiling. It is not an automatic retry and cannot
promote H100 or science; it exists only because the previous run provably never exercised the
registered transport question.

## 2026-07-18 06:40 UTC — Corrected stock transport GREEN; full cloud terminal order proven

The missing lifecycle boundary is now live-GREEN. The literal-cheapest guardian and worker were
both $0.0561/h on distinct machines. The worker completed its atomic mechanical result in 0.115
seconds, uploaded the 1,178-byte terminal JSON to private versioned S3, received the required
version response, and self-DESTROYed. The guardian observed terminal worker absence and also left.
The complete lifecycle took 99.28 seconds and independent Vast queries returned zero instances and
zero volumes.

AWS HEAD and a second full GET of immutable version `BGUs7E9w22iFPBf9X3cqP05Ne1x2acqQ` verified
AES256, exact length, and SHA-256
`3bfd583f3acc284b6f3011e0fd85c678f7a15d6b7d8648a5dd3a95dc2d94d419`; the restored bytes are
identical to the committed terminal payload. The job itself records RTX 2070, zero model reads,
zero data reads, and `science=false`. No retry occurred.

This promotes only the cloud transport/lifecycle mechanism. It does not retroactively green the
private science runtime, H100, input hydration, optimizer gate, or any scientific cell. Execution
freeze v75 therefore returns paid authorization to OFF while the registered PG1 optimizer-scale
microgate receives a fresh read-only source/data/image/market audit and separate freeze.

## 2026-07-18 06:50 UTC — Persistent Vast storage removed from the pending science contract

There is no remaining reason to buy storage from Vast. The H100 requires local working space, but
that is disposable instance scratch rather than a durable volume. Private, versioned AWS S3 is the
sole system of record for model inputs, task payloads, checkpoints, results, receipts, and restore
proofs. The scratch ceiling is 1 TB and each job must request only its measured need; all scratch
disappears with the worker. No AWS credential is placed on Vast: inputs and the one terminal output
use exact-scope presigned URLs.

The registered optimizer-scale source contract was frozen before this correction and still names
deleted Vast volume `45042496` in a descriptive destination field. Rewriting that source contract
would change its hash-bound bytes without changing the experiment. Instead,
`parallax_optimizer_scale_s3_execution_amendment_v1.json` explicitly supersedes only the storage
and post-run transport clauses. The matrix, task split, optimizer, thresholds, and claim boundary
remain byte-identical. The amendment itself authorizes no paid action: H100 remains OFF until a
separate current-market execution freeze binds the S3-only job wrapper. The persistent-volume and
gateway paths remain forbidden, not fallback options.

## 2026-07-18 07:12 UTC — PG1 optimizer-scale S3 microgate frozen one-shot

The registered next question is deliberately mechanical: the first PG1 pilot at learning rate
`1e-3` passed attachment, trainability, gradient, frozen-byte, and lifecycle mechanics but exploded
its objective. It did not establish that the task has no learnable range. The smallest decisive
follow-up is the already frozen four-arm scale gate (`3e-4`, `1e-4`, `3e-5`, `1e-5`; four updates
per arm; the same six train images; seed 17). It is non-promotion and evaluates neither discovery
nor confirmation items.

The S3-only wrapper now fails cheap work first. It downloads and verifies the 12.6 MB source bundle,
checks the exact 155-file archive receipt, safely extracts and rehashes every source, and only then
hydrates the 11,715,866,017-byte PG1 snapshot. The no-science H100 preflight verifies the exact
runtime, cache, source, task payload, free disk, and planted training mechanics. The bundle contains
24 discovery images because it was packaged for the later pilot; after preflight the wrapper
physically deletes those 24 files before importing/loading the model. The optimizer opens six train
images and zero discovery or confirmation images. This makes the firewall a terminally reported
fact rather than an inference from the split filter.

Sixty focused tests pass. They plant immutable-version tampering, archive traversal, confirmation
payload drift, source-before-model ordering, discovery deletion, H100 memory/host suitability,
literal-cheapest selection, price refusal, one-shot result collisions, S3 PUT failure, lifecycle
ordering, guardian listing errors, identical starts, and all optimizer adjudication branches. The
read-only readiness audit then independently verified all 36 frozen source hashes; all 13 S3 input
versions by byte count, checksum, metadata hash, and AES256; the exact private ECR runtime and its
prior H100 linkage; bucket safety; and zero Vast instances/volumes.

At the audit instant, six H100 offers passed the exact gate. The cheapest was an H100 NVL in
Colorado at `$2.0148148148/h`, with 193,215 MB host RAM, 64 effective CPU cores, 2,778.4 MB/s disk,
and 744.3 Mbps advertised download. Offer IDs are observations only: the launcher requeries all
regions immediately after the different-machine guardian is armed and selects the literal cheapest
then. The worker hard job window is 900 seconds, the independent guardian stops it at 960 seconds
from first `running`, and the absolute price-ceiling envelope is `$0.65` including the guardian.
There is no automatic retry.

Execution freeze v76 authorizes exactly this one claim/run identity and nothing downstream. Every
terminal packet must reach private versioned S3 with HTTP 200 plus a version ID before worker
self-destroy; the controller then restores that exact version and proves zero instances and zero
volumes. An S3 failure STOPs the worker and preserves scratch only for bounded recovery. Either
scientific branch is honest: `GREEN_SELECTED_SCALE` selects the lowest passing registered learning
rate for a later separately frozen pilot; `RED_NO_STABLE_SCALE` kills this optimizer-scale rescue
without rerunning it.

## 2026-07-18 07:30 UTC — One-shot VOID before release; failed H100 host quarantined

The one-shot did not reach the registered optimizer question. The guardian armed first on machine
52447 at `$0.0561/h`. The live all-region requery then found a cheaper eligible H100 than the audit
snapshot: an H100 PCIe on machine 81035 at `$1.9348/h`. The exact managed-template/private-runtime
construction reached provider `running`, but the registered SSH key was repeatedly rejected with
`Permission denied (publickey)`. The launcher was still inside `wait_ssh`: it had not generated or
staged presigned input URLs, released the worker process, downloaded the 12.6 MB source, downloaded
any of the 11.7 GB model, opened a task image, loaded a model, or executed a GPU operation.

Continuing to the frozen 600-second bootstrap maximum would only have burned H100 time after a
repeated hard access denial. The worker was therefore destroyed before release. The launcher
observed the disappearance, entered its fail-closed cleanup, and the guardian also left. Independent
Vast queries prove zero instances and zero volumes. The exact S3 terminal key has zero versions and
zero delete markers. The claim remains consumed and there is no automatic retry.

Vast's posted invoice reports 0.069 H100 hours (`$0.133`) and 0.122 guardian hours (`$0.007`), for
`$0.140` total—inside the `$0.65` deadman ceiling but still pure access cost. This is reported as
`VOID_NO_JOB_RELEASE_H100_SSH_DENIED`, not as a negative optimizer result. Machine 81035 is now
quarantined for PARALLAX because the exact qualified construction reached running but never
accepted the account key. Execution freeze v77 returns every paid and scientific authorization to
OFF. The optimizer-scale question is completely unanswered.

A future action, if separately audited and frozen, may exclude only failed machine 81035 and keep
every source, task, optimizer, threshold, runtime, S3 object version, firewall, cost bound, and
one-shot rule unchanged. Such an action would be a new adjudication of an unexercised question, not
an automatic retry; it still requires a fresh run identity/key, current all-region market audit,
updated plants, and explicit freeze.

## 2026-07-18 07:47 UTC — Eligibility process miss corrected; S3 remains the sole durable store

The post-VOID audit found a process error that the preceding entry did not yet capture. Machine
81035 was already named in `parallax_h100_pre_ssh_boundary_v1.json` as a raw-mode pre-SSH failure.
That raw failure alone should not have excluded it from the later managed construction: machine
141956 failed raw mode and then passed the exact managed-template/private-runtime construction and
full PG1 hydration. The error was that the v1 selector consulted no consolidated, mode-specific
evidence registry at all. It therefore could not distinguish active exact-construction failures
from raw-only failures or later rehabilitation. Selecting 81035 as “cheapest eligible” was wrong and
the resulting `$0.14` access-only spend was avoidable.

The complete audit also corrects the phrase “exclude only machine 81035” above. Two other machines
have exact managed-template/private-runtime failures that remain unrequalified: machine 141549
exited before SSH during the S3 H100 probe, and machine 59184 never entered running during the PG1
forward-smoke attempt. The frozen registry therefore actively excludes `[59184, 81035, 141549]`
before price ordering and records machine 141956 as rehabilitated and eligible. Every registry row
is backed by a content-hashed receipt; a missing registry, changed registry, inconsistent active-id
index, or changed evidence hash refuses the launch before instance creation.

The access clock is now split into two bounds. Provider loading retains its 600-second maximum, but
once Vast first reports `running`, the registered key has only 60 seconds to succeed. Continued
public-key denial automatically raises, and the existing `finally` cleanup destroys the unreleased
worker while the different-machine guardian remains independently armed. This removes the manual
judgment that stopped v1 after 248 billed H100 seconds. The source bundle, all model versions, task,
four learning rates, update count, thresholds, and firewall are unchanged.

Sixty-four focused plants pass, including missing/hash-drift registry refusal, active-before-price
exclusion, rehabilitated-host admission, post-running SSH cutoff, and success inside that cutoff.
The read-only v2 readiness audit independently re-HEADed the 13 exact S3 inputs, rechecked the ECR
runtime linkage and bucket safety, proved zero Vast instances and zero Vast volumes, and applied the
registry to a live all-region market read. At that instant the true cheapest eligible offer was
machine 54285, an H100 NVL at `$2.0148148148/h`; this is an observation only and must be requeried
after the guardian arms.

AWS S3 is still the only durable store. Vast contributes no storage service: only an H100 and up to
1 TB of disposable instance scratch. Inputs are exact version-pinned S3 GETs. A terminal result is
durable only after S3 returns HTTP 200 plus a version ID and the controller restores that exact
version; only then does the worker self-destroy. An S3 upload failure STOPs rather than destroys so
scratch can be recovered inside the guardian's bound. Freeze v78 authorizes one fresh v2 identity
for the still-unexercised mechanical optimizer gate, with no automatic retry and no scientific or
promotion claim.

## 2026-07-18 07:58 UTC — v2 VOID before H100 creation; infrastructure work stops

The v2 one-shot failed before creating an H100. The cheap guardian armed and the corrected selector
completed its market read, but the imported worker argument builder rejected the wrapper's exact
`managed_template_private_runtime` label because that older helper accepted only the legacy
`managed_private_runtime` literal. The exception occurred while constructing create arguments,
before `_create_instance` for the worker. Therefore no H100 existed, no presigned input URL was
created, no source or model byte moved, no task item opened, and no GPU operation or training update
ran. The optimizer question remains wholly unanswered.

The launcher's `finally` path destroyed the guardian. Independent terminal queries prove zero Vast
instances and zero Vast volumes; the S3 terminal key has zero versions and zero delete markers.
Vast initially posted a provisional `$0.001` guardian line, then finalized it at 0.054 billed hours
at `$0.0533/h`, rounded to `$0.003`. This is small, but the failure was avoidable and is recorded as
a process miss rather than excused by its cost. The offer selected
in memory was not durably written before the mismatch, another limitation explicitly preserved in
the failure receipt; no worker was created from it.

The missing plant was exact: the wrapper validator tested its label, and the argument-builder tests
tested their own older label, but no test passed the frozen wrapper spec through the imported
argument builder. That seam now has a planted integration test. The helper accepts the registered
managed-template literal, and 65 focused tests pass. This correction does not authorize another
attempt. Freeze v79 returns every paid, H100, model, data, training, and science permission to OFF.
Infrastructure work stops here; any future execution must begin with a deliberate research review,
not another automatic or momentum-driven retry.

## 2026-07-18 08:06 UTC — Authoritative reconciliation returns the program to science

The deliberate review reconciled the frozen spec, design audit, matrix, launch template, truth-sprint
v3 execution order, and all load-bearing receipts through freeze v79. It confirms that PARALLAX is
not one cross-model chain: the primary causal rail is SigLIP + Gemma 1 → PaliGemma 1 → π0, while the
PaliGemma 2 rail supports scope and generation-boundary tests. Both fusion jumps remain first-class;
shared experiments reuse grammar, splits, controls, and normalized verdicts rather than raw language
vectors or thresholds.

The current shared story is mixed and already informative. G0 genealogy and G1 forward parity are
green in both rails. The shared-SigLIP graft agrees only in being uninformative because native range
was absent. The registered perturbation assay lands differently—PG1 `NO_RANGE`, PG2
`GREEN_DIRECTIONAL_RANGE`. PG2's positive effect remains distributed or unresolved across position,
and the scalar Q construction fails its quadratic-identity gate. The graft-repair and Q-dependent
descendants are formally closed, not experiments we still owe.

Most completion criteria remain unmet. Both within-lineage fusion factorials, G3 task range, the
matched controlled fine-tune population, functional G/energy storage tests, the interface/access
cube, and the π0 and PG2-mix native overlays are still missing. The most important dependency is G3.
The existing PG1 pilot cannot answer it because LR 1e-3 exploded; the four-scale bracket remains
unanswered after two infrastructure VOIDs. Therefore the smallest legal next science is unchanged:
first prove the whole launch construction without creating an instance, then run the frozen PG1-only
four-LR/four-update bracket, and run one clean non-promotion pilot only if a scale passes. PG2
training and paired perception range remain unlicensed until that primary instrument is clean.

The review also makes the storage override program-wide. The frozen 15 July documents still contain
historical Vast-volume clauses. `parallax_s3_execution_amendment_v1.json` supersedes those clauses
without changing any scientific byte: AWS S3 is the sole durable store; Vast volumes and gateways
are forbidden; Vast contributes only disposable compute and at most 1 TB scratch. Freeze v79 still
keeps every paid permission OFF. The teaching view is
`visuals/parallax_authoritative_state_v1.svg`.

## 2026-07-18 08:28 UTC — Full no-create gate GREEN; one microgate frozen

The exact v3 launch packet has now crossed the whole construction path without mutating either
cloud. The rehearsal validated every content hash; proved the one-shot claim and exact S3 result key
absent; re-HEADed all 13 immutable S3 input versions; reconstructed the guardian and managed private
H100 create arguments; built the ephemeral ECR login; minted version-pinned GET and result PUT URLs
only in memory; and passed those exact contracts through the real optimizer-job and terminal-worker
validators. It persisted neither credentials nor URLs. Initial and terminal Vast state were both
zero instances and zero volumes. The mutation ledger is exactly zero instances, volumes, claims,
and S3 writes, with no model/data download and no GPU work.

The live rehearsal found four eligible H100 offers after applying the mode-specific quarantine.
At that observation, the literal cheapest was machine 52300, an H100 NVL in Florida at
`$2.1555555556/h`, with 95,830 MB GPU RAM, 201,453 MB host RAM, 30 effective CPU cores,
5,011 MB/s disk, and 932.3 Mbps advertised download. This is not a reserved host: the paid launcher
must requery all regions after its cheap different-machine guardian is armed, and must refuse if the
then-current cheapest eligible offer exceeds `$2.25/h`.

The audit tightened the paid boundary after the rehearsal. The launcher now independently requires
the entire zero-mutation dictionary—not merely zero instances—plus exact initial/terminal account
state, absent claim and terminal key, both sanitized create constructions, all three contract
validations, no persisted secret/URL, no retry, and the unchanged promotion boundary. It also binds
the exact 69-test planted receipt and refuses any implementation hash drift. The stop list and next
authorized action are literal, not prose carried beside executable code.

Execution freeze v80 therefore authorizes exactly one PG1 fused-model, train-only optimizer-scale
microgate: four registered learning rates (`3e-4`, `1e-4`, `3e-5`, `1e-5`), four updates each, on the
same six train images. It authorizes no Vast volume, automatic retry, discovery/confirmation
evaluation, promotion, PG2 work, or scientific claim. AWS S3 remains the sole durable store. The
teaching view is `visuals/parallax_paid_boundary_v80.svg`. This is readiness to ask one small
scientific-mechanics question, not evidence about its answer and not authorization for a big run.

## 2026-07-18 08:51 UTC — Optimizer confound resolved; LR 1e-5 selected

The one-shot v3 microgate executed on the literal cheapest eligible H100 after the guardian armed:
machine 52300, one H100 NVL in Florida at a quoted `$2.1555555556/h`. The guardian ran independently
on machine 141057 in Romania at `$0.0467777778/h`. The H100 passed access, exact model hydration,
source verification, runtime preflight, and the registered four-arm optimizer gate. The terminal
packet uploaded to private versioned S3, the controller restored that exact version, and the worker
self-destroyed. Independent post-run checks prove zero Vast instances and zero Vast volumes. There
was no retry.

The optimizer result is `GREEN_SELECTED_SCALE`. All arms began from the same frozen and trainable
hashes, used the same six train items, and delivered gradients to all 254 trainable tensors on every
update. Frozen parameters remained hash-identical. No arm produced a nonfinite value or hard stop;
the largest gradient norm was 4.640 against the registered 500 limit. Discovery and confirmation
reads were exactly zero, and 24 discovery images packaged for the later pilot were physically
deleted before model load.

The registered four-update final-objective ratios were:

- LR `3e-4`: `0.0861` — below the registered 0.5 floor, so too aggressive for this bounded target.
- LR `1e-4`: `0.1867` — also below the floor.
- LR `3e-5`: `0.5790` — inside the registered `[0.5, 0.9]` window.
- LR `1e-5`: `0.8262` — inside the window and selected by the pre-registered rule: the lowest
  learning rate that passes.

This resolves the optimizer-scale confound that invalidated the LR `1e-3` pilot. It does not show
task gain, task range, or anything about discovery/confirmation performance because the gate was
train-only by construction. The next high-leverage question is therefore exactly one separately
frozen PG1 nonpromotion pilot at LR `1e-5`, with every other registered scientific byte held fixed.
That pilot—not this bracket—can decide whether the primary perception task has usable discovery
range. PG2 training remains unlicensed until that primary pilot is clean.

AWS S3 remains the sole durable store. The exact terminal object is 51,145 bytes at version
`RL0euSL0sJmVHhUZb69y8v8BYPG_rE42`, SHA-256
`5a1155631ba0d2c27ebffe94000c529dfe8e996097e52a17c4c518599df23512`, AES256. Provider invoice
posting is still pending; the deliberately loose rate-times-full-launch-wall upper bound is
`$0.4642` for Vast compute/storage before variable network or AWS charges, not an exact cost claim.
Freeze v81 returns every paid permission to OFF. The teaching view is
`visuals/parallax_optimizer_scale_result_v1.svg`.

## 2026-07-18 09:07 UTC — Large-result path proven with AWS as the only store

The clean pilot will produce roughly 467 MB of checkpoints, so its terminal packet alone cannot
carry the scientific record. The worker-to-S3 archive path has now been exercised independently,
without Vast, a GPU, model bytes, or task data. A short-lived SigV4 POST policy fixed one exact
private S3 key, AES256, SHA-256, and byte bounds while allowing the worker to supply the checksum it
computes only after the archive exists. AWS credentials stayed on the control plane; neither those
credentials nor the signed policy were persisted.

S3 accepted the 40-byte stock artifact only after validating its SHA-256 and returned version
`aqJ8J1xUrBO6FuagDnVyxSp2SFb04iWI`. A separate controller `HeadObject`, using literal profile
`fuelos` in `us-east-1`, matched that exact version, 40 bytes, AES256, checksum
`/jvgWoRR65YjAtLGOFBzCs9a9EdqNMYevf1LjnEh75w=`, and metadata SHA-256
`fe3be05a8451eb962302d2c63850730acf5af4476a34c61ebdfd4b8e7121ef9c`. Independent Vast queries
remained zero instances and zero volumes throughout.

This resolves the storage question mechanically: PARALLAX uses no Vast volume, gateway, or durable
storage product. A future H100 receives at most 1 TB of disposable instance scratch only because
the model and checkpoint files must exist somewhere while the process is running. On green, the
archive reaches versioned S3, the small terminal names its exact archive proof, the controller
independently verifies both, and the worker is destroyed. If S3 is unreachable after job release,
the GPU is stopped rather than burned; scratch is only an emergency recovery copy until evacuation
to S3, never the system of record. Paid compute and pilot execution remain OFF under freeze v81.
The teaching view is `visuals/parallax_aws_only_artifact_path_v1.svg`.

## 2026-07-18 09:40 UTC — Clean PG1 pilot construction is green with zero cloud mutation

The one clean primary pilot is now scientifically and operationally frozen, but not yet paid or
executed. Relative to the failed LR `1e-3` pilot, the complete configuration diff has five leaves:
date, freeze identity, provider/storage prohibitions, S3 output wording, and learning rate. Exactly
one is scientific: LR `1e-3 → 1e-5`, selected by the registered optimizer gate. Task, train and
discovery splits, all 120 exact items, seed 17, rank-4 adapter plus connector, batch size 6, 16
updates, snapshots `[0,1,2,4,8,16]`, runtime, mechanical thresholds, zero confirmation reads, and
nonpromotion status are byte- or semantic-identical.

The existing 12.6 MB source bundle is reused; no new archive was built on the laptop. Four tiny
text overlays totaling 15,770 bytes were uploaded through literal AWS profile `fuelos` to exact
content-addressed, versioned S3 objects and independently HEAD-verified. The future result path is
also S3-only: all six checkpoints, pilot JSON, preflight, and deterministic SVG enter one
uncompressed manifest-bound tar; S3 validates its worker-computed SHA-256; the controller HEADs the
exact returned version; only then may the worker be destroyed. A missing archive proof stops the
worker immediately instead, releasing the GPU while preserving scratch for recovery.

The full PARALLAX planted suite passes `269/269` in 6.83 seconds. The exact no-create rehearsal then
re-HEADed 17 immutable inputs totaling 11,728,508,043 bytes; proved the claim and both result keys
absent; reconstructed the guardian and private-runtime H100 arguments; generated all GET, POST, and
terminal PUT contracts only in memory; and validated the real job and lifecycle workers. Its
mutation ledger is zero instances, volumes, claims, S3 writes, downloads, and GPU operations. Vast
began and ended at zero instances and zero volumes.

At the market-read instant, four H100s passed the exact gate. The cheapest was machine 138989, one
H100 SXM in the Netherlands at `$2.1245925926/h`, 81,559 MB GPU RAM, 241,611 MB host RAM, 20
effective CPU cores, 5,706 MB/s disk, and 54,687 Mbps advertised download. This is an observation,
not a reservation; any paid launcher must requery all regions after the different-machine guardian
arms and must refuse above `$2.25/h`. No paid authorization exists yet. The next boundary is one
separate execution freeze binding the exact launch spec, 269-test receipt, and zero-mutation
rehearsal. The teaching view is `visuals/parallax_pg1_clean_pilot_ready_v1.svg`.

## 2026-07-18 10:00 UTC — Primary PG1 range appears cleanly, but G3 is not green

The one-shot selected-scale pilot executed cleanly and landed in the registered
`GREEN_MECHANICAL` branch. LR `1e-5` moved the fixed-anchor objective from `0.70247` to `0.45964`,
an objective drop of `0.24283` against the registered `0.01` minimum. On the frozen 24-item
discovery panel, mean target probability rose from `0.34860` to `0.44715`, a gain of `0.09855`
against the registered `0.01` minimum. The label-shuffle plant remained at `-0.00592`, far below
the `0.25` maximum. Baseline probability was neither floor- nor ceiling-limited.

This is not the old confounded pilot with a kinder interpretation. The checkpoint identity, 96
train item IDs, 24 discovery item IDs, complete deterministic batch schedule, step-0 objective,
step-0 discovery evaluation, step-0 trainable parameter hash, and step-0 frozen parameter hash all
match the LR `1e-3` run exactly. The step-0 optimizer hash differs only as expected because the
registered learning rate is part of optimizer state. Attachment was bit-exact at zero delta, all
254 trainable tensors received gradients at every update, the largest gradient norm was `6.4205`,
all six frozen-parameter hashes remained exact, eager attention held at all three checked configs,
and confirmation reads were zero. The prior pilot ended with objective drop `-1.16316` and held-out
gain `-0.01383`; the selected-scale pilot resolves that optimizer confound rather than hiding it.

The response is also broader than a single lucky accuracy flip, descriptively. Target probability
improved on 21 of 24 items. All eight angular-leaf-spot items improved (mean `+0.19791`), all eight
bean-rust items improved (mean `+0.07892`), and five of eight healthy items improved (mean
`+0.01881`). Accuracy moved only from 8/24 to 9/24, so the honest result is usable behavioral range,
not good task performance. Those item/class summaries were not registered verdict inputs and are
reported as description only.

Durability and shutdown behaved exactly as frozen. Six checkpoints totaling 466,589,456 bytes,
pilot JSON, preflight, and SVG entered a nine-entry tar. S3 validated archive SHA-256
`37050dc12b9bfdbd9e9e2a3a8dd898b8fde99ed5ad6232818befd7160a3003d1` and returned version
`.9cOws5SJEjl3Zmg5cJMv9tPOogHT8TF`; an independent `fuelos` HEAD matched 466,892,800 bytes, checksum,
metadata hash, and AES256. The small terminal is exact version
`YU4sk.r0FZz2PHtsUMyZIE2GWsJKj_0S`, 355,095 bytes, AES256. The worker self-destroyed only after the
archive was durable; the guardian left; independent Vast queries show zero instances and zero
volumes. There was no retry. Exact provider invoice posting is pending; the deliberately loose
rate-times-entire-launch-wall upper bound is `$0.3143`, excluding variable network and AWS charges.

The crucial claim boundary is equally clear. This one-seed pilot is a provisional visual-recognition
range screen, not G3 task promotion and not a headline. The authoritative spec requires two
independent discovery training seeds per lineage, a discovery-frozen gain CI/seed-noise comparison,
at least one valid alternate interface view, matched range in the supporting PG2 base, and coverage
of every required mechanism class. None can be inferred from this clean single cell. What changed is
that the primary instrument finally has range. The next design must add an independent PG1 seed and
calibrate PG2's optimizer separately—never import LR `1e-5` across Gemma generations by assumption.
Paid execution returns to OFF. The teaching view is
`visuals/parallax_pg1_provisional_range_result_v1.svg`.

## 2026-07-18 10:14 UTC — PG2 first is the least-waste path to paired range

A read-only dependency audit resolved the order of the two remaining immediate choices. Running
PG1 seed 29 next would test primary-lineage stability, but it cannot establish paired range and is
wasted for this candidate if PG2 seed 17 has no range. The higher-information order is therefore:
stage the exact PG2 fused checkpoint to S3 on bounded AWS CPU, calibrate PG2's optimizer on train
items only, then run one non-promotion PG2 seed-17 range screen. If that screen ranges, buy seed 29
in both lineages plus the frozen alternate interface; if it does not, retain the honest
lineage-specific PG1 result and screen visual candidate B without buying PG1 seed 29 for candidate
A.

This ordering preserves the two-lineage firewall. It does not treat PG1 and PG2 as one causal chain,
and it explicitly forbids importing PG1's selected LR `1e-5` into the Gemma 2 fused base. The same
task items, images, prompt normalization, adapter rank, batch, and update schedule will be held fixed;
only architecture-specific optimizer scale is calibrated separately. No paid action was authorized.

The infrastructure audit also found the exact prerequisite: the nine-file, 6,099,504,596-byte PG2
checkpoint is no longer in a content-addressed S3 cache because reproducible model caches were
correctly excluded when the Vast volume was retired. It must be downloaded on disposable AWS CPU
directly into versioned S3; no model byte may traverse or land on the laptop, and no H100 minute may
be spent staging it. The decision record is
`results/readiness/parallax_next_range_dependency_audit_v1.json`; the teaching view is
`visuals/parallax_next_range_dependency_v1.svg`.

## 2026-07-18 10:32 UTC — Exact PG2 S3 staging frozen after zero-create proof

The staging prerequisite is now frozen as a single non-GPU AWS action. An authenticated read-only
HEAD reached all nine files at exact revision `96eeb174da13ca1a2b247e4d0867436296c36420`; every size
matched, all 18 temporary/final keys were absent, the exact `t3a.small` Spot construction returned
AWS `DryRunOperation`, and AWS/Vast both remained at zero. The final lightweight PARALLAX suite is
277/277 green. The instance cannot leave its inert wait until an independent EventBridge terminate
schedule is armed; it has its own 35-minute shutdown and a 45-minute external reaper. It receives
the existing Hugging Face credential only through a temporary encrypted SSM parameter and an
exact-resource temporary policy; neither the token nor model bytes enter user data, S3 logs, Git, or
the laptop.

Execution freeze v84 authorizes one `t3a.small` Spot worker in `us-east-1f`, observed at `$0.0084/h`,
with a 16 GB encrypted delete-on-termination root disk and an absolute compute/disk envelope of
`$0.02`. It authorizes no Vast instance, H100, model load, training, evaluation, confirmation read,
or retry. The worker hashes each file before a full-object-checksummed versioned S3 PUT; only after
the controller verifies all nine immutable versions may S3 copy them server-side to their
content-addressed final keys and remove the temporary model versions.

## 2026-07-18 10:38 UTC — Staging v1 VOID before create; exact SSM transport corrected

Execution freeze v84 was consumed but created no instance. The AWS CLI rejected
`file:///dev/stdin` as the JSON input transport for the temporary encrypted parameter, before the
parameter or any paid resource existed. The controller's finally path verified zero PARALLAX AWS
instances and schedules, zero Vast instances and volumes, no temporary parameter or IAM policy, no
S3 object history under the one-shot prefix, and zero model bytes. This is
`VOID_PRECREATE_SSM_CLI_INPUT_REJECTED`, with no scientific interpretation and no cost.

The correction changes only that operational byte path: v2 writes the CLI input document to a
mode-0600 control-plane temporary file, keeps the token out of process arguments, and deletes the
file immediately. A new planted test inspects the live file's mode, contents, argument boundary, and
deletion. A live stock gate then created the exact encrypted SecureString, read it back exactly in
controller memory, deleted it, and proved it absent—with zero instances and zero model bytes. The
fresh all-suite result is 278/278; a fresh no-create gate re-proved the nine exact HEADs, 18 absent
keys, exact EC2 DryRun, and all cloud accounts at zero. Freeze v85 authorizes the fresh v2 run ID
under the unchanged `$0.02`, CPU-only, zero-retry envelope.

## 2026-07-18 10:52 UTC — PG2 checkpoint exact in S3; immutable duplicate honestly retained

The corrected AWS CPU worker completed successfully. It downloaded the exact nine-file
`google/paligemma2-3b-pt-224` revision
`96eeb174da13ca1a2b247e4d0867436296c36420`, verified all 6,099,504,596 bytes against the frozen
per-file SHA-256 values, and PUT every file with an S3 full-object SHA-256, AES256, and immutable
version. The controller independently verified those nine versions, copied them inside S3 to the
registered content-addressed keys, and independently re-HEADed every final size, SHA-256 checksum,
metadata hash, encryption value, and version. PG2's exact H100 hydration manifest is now green.
No model was loaded, no task or confirmation item was read, no GPU existed, and no byte landed on
the laptop.

The controller then exited 1 in a post-durability cleanup step. The reason is protective, not data
loss: the bucket policy `DenyPermanentDataLoss` explicitly denies `s3:DeleteObjectVersion` to every
principal. Therefore the nine already-verified temporary versions could not be permanently deleted.
The final nine versions are exact and usable; an additional immutable 6,099,504,596-byte staging
copy remains, for 12,199,009,192 PG2 model bytes stored in total. I did not weaken the bucket policy.
Future objects whose hashes are known before upload must go directly to their content-addressed
final key, eliminating the second copy without relying on deletion. PG2 must not be redownloaded.

The worker terminated, the EventBridge schedule was deleted, the temporary encrypted parameter and
IAM policy are absent, and AWS/Vast both returned to zero. The honest adjudication is
`GREEN_PG2_CHECKPOINT_READY_AMBER_DUPLICATE_STORAGE`: the scientific prerequisite is complete;
the controller's cleanup assumption was wrong and is reported. Exact invoice cost is pending, with
the frozen CPU/disk upper bound still `$0.02`. Paid execution returns to OFF in freeze v86. The next
gate is the separately calibrated, train-only PG2 optimizer microgate—not a PG1 LR transfer and not
a range claim.

## 2026-07-18 11:40 UTC — PG2 optimizer microgate ready after source-first and zero-create proof

The supporting-lineage optimizer scale is now independently frozen. It uses the same candidate
ladder as PG1 (`3e-4`, `1e-4`, `3e-5`, `1e-5`) but explicitly does not import PG1's selected
`1e-5` as the PG2 answer. The exact same six train items, rank-4 adapter plus native connector,
seed 17, four updates per arm, and dimensionless adjudication thresholds are retained. Raw
objectives across Gemma generations may not be compared; only within-lineage normalized arm
verdicts may cross the firewall. This is a mechanical calibration, not promotion or a scientific
claim.

The confound audit recovered strong exact prerequisite evidence rather than buying a redundant
model load. This exact PG2 checkpoint already passed the real H100 one-update gate under the same
training code and runtime: zero-delta attachment was bit-exact, eager attention held, every required
LoRA/connector class existed, and the gradient norm was finite and positive (`41.3836`). That result
and its source contract are now immutable inputs. The actual optimizer's first arm still repeats
the H100, revision, attention, trainable allowlist, zero-delta, gradient, and frozen-byte checks
before it can update.

All small failure modes run before the 6.1 GB model hydration. The worker verifies the existing
12.6 MB base bundle, six tiny PG2 overlays, the new source contract, the nine-object hydration
manifest, the prior dynamic gate, and equality of shared training/task hashes first. The six
overlays total 107,766 bytes and were written directly to final content-addressed, versioned S3
keys using literal AWS profile `fuelos`; all six independent HEAD checks match size, full-object
SHA-256, metadata hash, AES256, and version. No Vast resource or GPU was involved.

The final control-plane suite passes 305/305. The live no-create rehearsal independently HEADed all
16 inputs totaling 6,112,238,618 bytes, rebuilt the presigned worker/guardian contracts in memory,
proved the claim and terminal key absent, and began and ended with zero Vast instances and volumes.
Its mutation ledger is exactly zero instances, volumes, claims, S3 writes, downloads, and GPU work.
At the last read-only market observation the literal cheapest eligible all-region H100 was machine
142009, one H100 PCIE in the UAE at `$1.8888888889/h`; that is not reserved and must be requeried
after the different-machine guardian arms.

Freeze v87 authorizes exactly one cheap guardian followed by one H100, 80 GB of disposable scratch,
and this PG2 train-only microgate. It authorizes no Vast volume, automatic retry, discovery or
confirmation evaluation, promotion, primary-chain inference, or scientific claim. Terminal JSON
must reach exact versioned S3 and pass controller readback before self-destruction; upload failure
stops the worker instead of burning GPU or discarding the only recovery copy.

## 2026-07-18 11:53 UTC — PG2 v1 VOID before SSH; lifecycle defect contained without science

The one-shot PG2 optimizer attempt is operationally void and scientifically empty. The cheap
guardian was initially live; the H100 worker was created on machine 142009 at the quoted
`$1.8888888889/h` and remained in provider `loading`. Before worker SSH, input presigning, contract
staging, model hydration, task reads, model load, or any optimizer update, the controller's guardian
health check observed the guardian absent and stopped the launch. There is no PG2 optimizer result
to interpret: model loads, task/confirmation reads, and training updates are all exactly zero, and
the terminal S3 key has zero versions and zero delete markers. The consumed v1 claim cannot be
reused and there is no automatic retry.

The incident audit found a second, independent controller defect during unwinding. Pre-release
cleanup first consulted one provider listing; that listing transiently returned no row, so cleanup
mistook the still-billable loading H100 for an already-absent instance and suppressed the destroy
request. A direct idempotent destroy was then issued and independent Vast queries returned zero
instances and zero volumes. The exact provider invoice has not posted, so no exact cost is claimed.
The reason the guardian itself disappeared is not proven because its receipt existed only on the
destroyed guardian. Label-only discovery failing or timing out before binding the loading worker is
a mechanism to test, not a causal claim. Freeze v88 turns every paid action off.

## 2026-07-18 12:21 UTC — Cleanup hardened; only a $0.02-ceiling non-H100 proof is frozen

The lifecycle path now binds the exact worker instance ID to the already-live guardian immediately
after worker creation. Assignment publication is atomic, and the controller cannot proceed merely
because it can see the file it wrote: the guardian process must publish an exact ID-bound
acknowledgement. An assigned worker that remains invisible through provider listings stays guarded
until the bounded loading timeout. Controller guardian liveness requires three confirmed absences,
not one. Pre-release and post-durability cleanup issue destroy without a preceding listing; a
released nondurable worker receives stop without that gate. Both actions are reissued until three
targeted terminal observations land, followed by three whole-account-zero observations. Provider
native destroy deadmen remain independent backups.

The full lightweight suite is 328/328. Consumed PG1, PG1-pilot, and PG2 launch packets are explicitly
tested to reject the new implementation hashes rather than being rewritten after execution. A fresh
zero-create rehearsal then rechecked S3 versioning, encryption, public blocking, an absent claim and
terminal key, three-observation zero Vast state at both ends, and the exact two-instance create
construction. The observed cheap candidates were non-H100 GPUs on different machines; both use the
pinned stock image, 10 GB disposable scratch, direct SSH, and a 300-second destroy deadman. No
instance, volume, claim, S3 object, model byte, task byte, or GPU operation was created.

Freeze v89 authorizes only that exact live pre-SSH lifecycle proof: one cheapest eligible non-H100
guardian followed by one cheapest eligible non-H100 worker on another machine, each at or below
`$0.12/h`. It forbids H100s, models, data, training, inference, Vast volumes, and retries. The loose
rate-times-deadman ceiling for both instances together is `$0.02`; expected execution is much
shorter. Its small terminal must be checksum-verified in versioned S3 through literal profile
`fuelos` in `us-east-1` after both instances are repeatedly confirmed absent. No fresh PG2 H100 is
authorized by this freeze.

## 2026-07-18 12:24 UTC — Exact-ID guardian and repeated cleanup pass live

The cheap live lifecycle proof is green. The literal cheapest eligible guardian at mutation time
was an RTX 3060 on machine 141057 at `$0.0467777778/h`; after excluding that machine, the literal
cheapest eligible worker was an RTX 3060 on machine 21103 at `$0.0525185185/h`. Both used 10 GB of
disposable instance scratch and the stock direct-SSH image. No H100, Vast volume, model, task data,
worker SSH, training, or inference was involved.

The already-live guardian acknowledged exact worker instance `45234778` under the frozen run ID and
label. The controller then exercised the real pre-release failure path: it issued unconditional
destroy for worker `45234778` and guardian `45234741`, confirmed each absent three times, and then
confirmed the entire Vast account at zero instances and zero volumes three consecutive times. No
destroy had to be reissued in this clean live draw, while the transient-listing plant proves that it
would be. End-to-end wall time was `65.60 s`; the exact invoice has not posted. A deliberately loose
full-deadman envelope remains `$0.02`; rate-times-total-wall for both quoted instances is about
`$0.00181`, which is only an upper-bound estimate, not the provider invoice.

The controller wrote a 3,537-byte terminal, uploaded it to private versioned S3, and independently
read back version `wgjxwjW0FNOrS2QYL3Q8.Rpq1oVBjmFI`. Local and S3 SHA-256 are both
`224815f90f0c385bf22000fde3aa4a571210568c77f4386e0aae5f8ca4c75bbc`; S3 reports AES256 and the
matching full-object checksum. This closes the lifecycle prerequisite only. It does not answer the
PG2 optimizer question or authorize a retry. Freeze v90 returns all paid action to OFF until a fresh
v2 launch packet, full suite, zero-create rehearsal, and separate one-shot execution freeze are
green.

## 2026-07-18 12:36 UTC — Fresh PG2 v2 packet frozen after exact no-create proof

The supporting-lineage optimizer question is ready again under a genuinely new one-shot identity,
not a retry of v1. The scientific bytes are unchanged: exact PaliGemma 2 revision
`96eeb174da13ca1a2b247e4d0867436296c36420`, the same six train items, seed 17, four updates per
arm, candidate LRs `[3e-4, 1e-4, 3e-5, 1e-5]`, rank-4/alpha-8 language-only LoRA plus native
connector, and the same within-lineage dimensionless thresholds. PG1's selected `1e-5` is still not
transferred as PG2's answer, raw objectives still cannot be compared across generations, and the
result remains a supporting mechanical calibration with no primary-chain or promotion authority.

The only semantic changes from the consumed v1 shell are operational: fresh claim/result paths,
exact worker-ID assignment, guardian-process acknowledgement before H100 SSH wait, assigned-worker
survival through provider invisibility, unconditional stop/destroy, and repeated targeted and
whole-account terminal proof. The v2 spec binds the v1 no-science incident, the 328-test lifecycle
hardening receipt, the live two-instance lifecycle proof and its exact S3 terminal, and the
post-proof all-paid-off freeze. The PG2-specific tests are 29/29 and the full lightweight suite is
329/329.

The fresh no-create rehearsal re-HEADed all 16 immutable S3 inputs totaling 6,112,238,618 bytes,
proved the v2 claim and terminal key absent, applied the frozen machine quarantine before price
ordering, rebuilt the exact guardian/H100/job/result contracts, and began and ended with three
consecutive zero-account observations. Mutation remained zero instances, volumes, claims, S3
writes, downloads, and GPU work. The cheapest eligible all-region observation at that instant was
an H100 NVL on machine 54285 at `$2.0148148148/h`; the paid launcher must requery after arming a
different-machine guardian and refuse above `$2.25/h`.

Freeze v91 authorizes one guardian followed by one H100 for this exact train-only microgate, with no
Vast volume and no retry. It is now the only paid authorization. The H100 may not proceed past
creation until the guardian has acknowledged its exact instance ID; all small source/confound and
16-object checks still precede model hydration; terminal S3 version/checksum/readback still precede
destruction; and every terminal billing state requires repeated confirmation.

## 2026-07-18 12:40 UTC — PG2 v2 VOID before H100; cheap guardian stage exposed one missing retry

The v2 one-shot is consumed, again with no PG2 science—but this time the H100 was never created.
The cheap guardian reached SSH and accepted the guardian source file. The next small stage, the
scoped lifecycle key, returned nonzero; the controller raised `remote staging failed` before the
guardian process, H100 market selection, H100 creation, worker assignment, input presigning, model
hydration, task reads, model load, or training. The v2 terminal S3 key still has zero versions and
zero delete markers; no local result receipt exists. Independent Vast queries after the hardened
finally path show zero instances and zero volumes. H100 cost is exactly zero. The exact cheap
guardian cost is pending provider invoice posting.

The transport cause is not proven because v2 did not persist the sanitized SSH return code/stderr.
The exact engineering defect is narrower and proven: small remote staging made one attempt even
though overwriting these pre-release control files is idempotent. A transient SSH failure therefore
consumed the one-shot unnecessarily. The same draw also exposed an audit gap: the controller kept
the guardian instance ID and sanitized market row only in memory, so the postmortem can prove at
most one cheap non-H100 guardian was created but cannot name it after destruction.

Freeze v92 returns all paid action to OFF. Before any v3 action, small staging must have a bounded
idempotent retry plant, the PG2 controller must persist sanitized incremental phase/instance/market
and cleanup state, the full suite must pass, and a fresh v3 spec/no-create/freeze chain must be
issued. This is not an H100 or scientific failure, and v2 will not be retried.

## 2026-07-18 13:00 UTC — V3 infrastructure closes with AWS as the only durable store

The v2 pre-H100 transport defect is closed without another paid rehearsal. Every small pre-release
SSH stage now makes at most three bounded, idempotent attempts; the first-failure/second-success
plant proves that the identical bytes are replayed, and the persistent-failure plant proves that
the controller stops after three. This is retry inside one pre-H100 launch, not automatic paid-run
retry. The PG2 controller now atomically records a sanitized incremental launch state before and
after each irreversible phase, including exact guardian and worker instance IDs, public market
fields, guardian acknowledgement, release, S3 durability, failure, and cleanup. It persists the
final cleanup state even when the launch raises, while refusing fields outside the fixed schema.

The storage boundary is now unambiguous. Versioned, encrypted S3 under literal AWS profile `fuelos`
in `us-east-1` is the sole durable store. Persistent Vast volumes and gateways are forbidden. The
guardian requests 10 GB and the H100 requests 80 GB of disposable instance scratch; neither is a
checkpoint store, and both disappear with instance destruction. The program-wide 1 TB value is a
maximum permitted ephemeral-scratch cap, not this run's allocation. No model, dataset, container,
or archive byte is placed on the laptop.

The focused transport-plus-PG2 suite is 53/53, the PG2 suite is 32/32, and the full lightweight
control-plane suite is 335/335. The fresh v3 no-create rehearsal independently re-HEADed all 16
immutable S3 inputs totaling 6,112,238,618 bytes, proved the new claim and terminal key absent,
rebuilt the exact 10 GB guardian and 80 GB H100 constructions, and began and ended with three
consecutive observations of zero Vast instances and zero Vast volumes. Mutation remained exactly
zero instances, volumes, claims, S3 writes, downloads, and GPU work. At the read-only market
observation, the cheapest eligible H100 was an H100 NVL on machine 54285 at `$2.0148148148/h`; it
was not reserved.

Freeze v93 binds the exact v3 spec, no-create receipt, planted tests, live exact-ID lifecycle proof,
AWS-only amendment, and post-v2 all-paid-off freeze. It authorizes only a separate one-shot PG2
train-only optimizer microgate, with no Vast volume, retry, discovery/confirmation evaluation,
promotion, primary-chain inference, or scientific claim. No paid resource was created while
closing this infrastructure package.

## 2026-07-18 13:23 UTC — PG2 independently selects 1e-5; its safe profile is narrower

The supporting-lineage optimizer microgate completed green on the literal cheapest eligible
all-region offer at launch time: one H100 NVL on machine 54285 at `$2.0148148148/h`. The exact
PaliGemma 2 checkpoint and 16 bound inputs came from versioned S3; 6,099,504,596 model bytes
hydrated in `392.85 s`, and the four train-only arms completed in `103.10 s`. The complete worker
job took `499.74 s`; controller wall time including guardian/H100 bootstrap and repeated cleanup was
`870.05 s`. The currently posted provider rows total `$0.361`: `$0.012` guardian GPU, `$0.330`
H100 GPU, `$0.003` disposable instance storage, and `$0.016` network download. This is a posted
subtotal, not a claim that later provider adjustments are impossible.

Only learning rate `1e-5` landed inside the frozen final-objective-ratio window `[0.5, 0.9]`, at
`0.5291694`. The `3e-5`, `1e-4`, and `3e-4` arms ended at `0.1886585`, `0.0507141`, and
`0.0590007`: all finite, all below the registered lower bound, and none hard-stopped. Every required
trainable tensor had a gradient, all frozen-parameter hashes remained unchanged, and the maximum
gradient norm was `39.3903` against the `500` pass ceiling. The mechanical verdict is therefore
`GREEN_SELECTED_SCALE` at `1e-5`.

That agreement with PG1 is real but must be stated carefully. PG2 was calibrated independently;
PG1's answer was never imported. The normalized profiles are not identical: PG1 admitted both
`3e-5` and `1e-5`, while PG2 admitted only `1e-5`. Thus the endpoint agrees but the PG2 registered
safe window is narrower. Only this within-lineage normalized pass pattern may be compared across
the firewall—raw objectives may not—and PG2 remains a supporting boundary/replication model, not a
second segment of one causal chain.

Before model load, all 24 discovery images were physically removed; discovery evaluations and
confirmation reads were both zero. The worker uploaded one 64,659-byte AES256 terminal to versioned
S3 as version `Gf8bDf5Zk.wAqdKgz0r5ipHSFFDQi4_9`, with local/readback SHA-256
`25062e4659b0f26b1590c37f41a051736b39cfbf8fdeb165b20ddc4198a42e09`. The guardian and worker
were then destroyed, each was observed absent three times, and the full Vast account was observed
at zero instances and zero volumes three times. No persistent Vast volume existed.

This answers only PG2 optimizer scale. It unlocks exactly one PG2 seed-17 nonpromotion range screen
at independently selected LR `1e-5`. It does not yet justify PG1 seed 29, G3, promotion, or any
cross-model causal claim. Freeze v94 returns all paid action to OFF while that next source contract,
confound audit, planted tests, no-create rehearsal, and separate one-shot freeze are prepared. The
teaching view is `visuals/parallax_pg2_optimizer_scale_result_v1.svg`.

## 2026-07-18 13:43 UTC — No blanket Vast storage allowance; 80 GB is disposable scratch

The earlier language that retained a program-wide 1 TB scratch ceiling was needlessly permissive
and could be mistaken for a storage plan. It is retired. PARALLAX needs no Vast durable storage:
versioned, encrypted AWS S3 under profile `fuelos` is the sole system of record. The old spec section
that still called a Vast volume the artifact system of record is corrected, and the projected
1.5–3 TB footprint is explicitly an S3 retention estimate, not capacity to rent from Vast.

Vast contributes only the filesystem a live process cannot avoid: space for the runtime, the exact
model currently loaded, in-progress checkpoints, and one verified upload bundle. Future launches
must freeze the exact request from measured peak use plus 30% contingency; an unmeasured or blanket
request is forbidden. The current seed-17 range-cell class remains exactly 80 GB, not 1 TB. The
last H100 run demonstrates the distinction: durable inputs and its terminal lived in S3, Vast
ephemeral storage cost `$0.003`, and the run ended at zero instances and zero volumes.

## 2026-07-18 14:02 UTC — PG2 seed-17 infrastructure closed; exact 80 GB scratch, zero-create green

The supporting PG2 seed-17 range screen now reuses the exact PG1 scientific cell rather than a
cloned implementation. A fail-closed parity gate proves the task, selected items, prompts,
normalization, rank-4/alpha-8 adapter, seed 17, batch/update schedule, snapshots, mechanical
thresholds, and required outputs are identical. The checkpoint, Gemma generation, supporting role,
independent optimizer evidence, and result namespace remain separate. PG2's `1e-5` endpoint is
bound to its own optimizer run; PG1's answer is not imported, raw objectives cannot be compared,
and this screen cannot promote or join the primary SigLIP+Gemma1→PG1→π0 causal chain.

Eight tiny source overlays are now content-addressed in private versioned S3. The worker accepts
only nine exact PG2 checkpoint objects, the proven 155-entry no-confirmation source bundle, and
those eight overlays. Two shared scientific files may replace their older bundled versions only
after the old bytes match registered hashes and the new download has independently verified, then
the replacement is atomic. The complete control-plane suite is 357/357, including explicit plants
for a 1 TB request, wrong-lineage model, imported optimizer, confirmation read, non-atomic source
replacement, missing exact-worker-ID guardian acknowledgement, and incomplete repeated cleanup.

The full zero-create rehearsal is green. It HEAD-verified 18 immutable S3 inputs totaling
`6,112,185,468` bytes, proved both output keys and the one-shot claim absent, built exact 10 GB
guardian and 80 GB H100 disposable-disk arguments with no volume flag, and observed three
consecutive zero-instance/zero-volume account states at both ends. Mutation was zero instances,
volumes, claims, S3 writes, downloads, and GPU operations. The read-only cheapest eligible H100
observation was an H100 SXM on machine `138989` at `$1.8579259/h`; it was not rented.

Freeze v95 authorizes only that one tested PG2 seed-17 range screen. The already-live-proven
lifecycle is embedded in the actual launcher: an armed guardian must acknowledge the exact worker
instance ID before H100 SSH, results and the artifact archive must become immutable S3 versions,
and cleanup requires three known-instance absences plus three whole-account-zero observations.
No persistent Vast storage exists, no blanket scratch allowance remains, and no paid action or
automatic retry occurred while closing this infrastructure package.

## 2026-07-18 14:12 UTC — PG2 seed-17 v1 VOID before SSH; cleanup and cost containment worked

The v1 one-shot produced no scientific evidence. The fresh all-region mutation-time query selected
an H100 PCIe on machine `142009` in the UAE at `$1.8888889/h`; the separate guardian was an RTX
3060 on machine `21746` in Poland at `$0.0525185/h`. The guardian armed and acknowledged exact
worker instance `45239408` before the controller attempted H100 access. Vast then reported the
worker running, but all 13 direct-SSH probes timed out inside the frozen 60-second post-running
deadline. The controller did not extend the gate or release the job.

Consequently, no input contract was presigned, no source/model/task byte reached the worker, no
model loaded, and no train, discovery, or confirmation item was read. Both artifact and terminal S3
keys still have zero versions and zero delete markers. The one-shot claim is consumed, so v1 cannot
be reused. Machine `142009` is now active in quarantine v2 for this exact managed-template/private-
runtime construction; this is a host-access boundary, not evidence against PG2 or the range assay.

The failure path did what it was built to do: worker and guardian were destroyed without a listing
gate, both were confirmed absent three times, and the full account was confirmed at zero instances
and zero volumes three times. The currently posted provider subtotal is `$0.066`: `$0.003`
guardian GPU, `$0.062` H100 GPU, and `$0.001` disposable scratch. There is no durable Vast storage
charge. Freeze v96 returns every paid action to OFF. A fresh identity, if issued, must change only
the operational namespace and quarantine binding, pass a new zero-create rehearsal, and receive a
separate one-shot freeze; automatic retry remains forbidden.

## 2026-07-18 14:45 UTC — PG2 seed 17 completes; the registered aggregate is mechanically green

The fresh v2 identity completed on the literal cheapest eligible nonquarantined all-region offer at
mutation time: one H100 NVL on machine `54285` at `$2.0148148/h`, with the cheap guardian on machine
`21746`. The guardian acknowledged exact worker instance `45240269` before release. Controller wall
time was `580.85 s`; the worker job was `505.97 s`, including `374.03 s` to hydrate nine exact PG2
checkpoint objects totaling `6,099,504,596` bytes from versioned S3. The scientific pilot itself
took `105.32 s`. Peak allocated CUDA memory was `19,265,303,552` bytes.

All six registered checkpoints at steps `[0, 1, 2, 4, 8, 16]` were banked in a `504,995,840`-byte
archive. The archive became immutable S3 version `703T9ModPSOuJ4khmNDe9wT89kWwj8Lp`, encrypted
with AES256 and controller-HEAD verified at SHA-256
`0404bf593455036d13801526db9f513de0442e57201f919387701d30acb9a08e`. The terminal became S3
version `SrZ27mSVved7BTLCW_8wZz3q2sb.BvQ9`, SHA-256
`0e5661f5b4f03f0891321514d3d10e99abd99f97a2c5e562d5ebf8b4580db836`. Only after both proofs did
the controller destroy the worker and guardian. Each was confirmed absent three times, the full
account was confirmed at zero instances and zero volumes three times, and a later independent query
again found zero of both. No persistent Vast storage existed.

Under the registered metric, PG2's objective moved from `1.4640942` to `0.4053132`, while held-out
mean target probability moved from `0.3681038` to `0.4507367`, a gain of `0.0826328` against the
frozen `0.01` mechanical threshold. Accuracy moved from `8/24` to `12/24`. The registered verdict is
therefore preserved exactly as `GREEN_MECHANICAL`, explicitly nonpromotional. The corresponding PG1
seed-17 registered gain on the same exact item population and schedule was `0.0985451`; raw
objectives are not compared across Gemma generations. The currently posted provider subtotal for
v2 is `$0.320`: `$0.008` guardian GPU, `$0.294` H100 GPU, `$0.002` disposable scratch, and `$0.016`
download. Durable Vast storage cost is zero.

## 2026-07-18 14:45 UTC — Confound gate fires: PG2 does not yet establish clean shared range

The registered aggregate concealed an interface asymmetry that the frozen spec required us to
check before promotion. In both lineages the three answer strings contain unequal suffix-token
counts: `angular_leaf_spot=6`, `bean_rust=4`, and `healthy=2`. Training computes mean cross-entropy
over every active suffix token in a batch, so longer target strings receive more token weight.
Evaluation then forms candidate probabilities from summed suffix log-likelihood, which penalizes
longer answer strings. Item balance is therefore not token balance, and train/eval normalization is
not aligned.

An independent audit exactly reproduces every registered summed-score snapshot, then applies a
post-hoc diagnostic rescore using the already-banked mean log-likelihood fields. This diagnostic is
not preregistered, does not replace the registered result, and cannot promote anything. It is
decisive as a sensitivity check: PG1 still clears the registered `0.01` gain scale (`+0.032769`,
`23/24` items improve), but PG2 does not (`+0.002566`, `14/24` improve). PG2 is also nonmonotone in
that view. Under the registered PG2 score, `16/24` items improve and all eight worsening items are
healthy; angular probability rises `0.148→0.376`, bean-rust rises `0.022→0.181`, and healthy falls
`0.935→0.796`. Accuracy gains come only from angular-leaf-spot items; bean-rust remains `0/8`.

The honest adjudication is `VOID_SHARED_RANGE_LABEL_LENGTH_CONFOUND`: PG1 and PG2 both moved under
the registered mechanical screen, but clean shared task range and class-uniform PG2 range are not
licensed. G3 is not green, seed 29 is forbidden, and all paid action returns OFF. Before another
range seed, the smallest useful experiment is an interface-control cell with equal-token
verbalizers, explicit per-example training normalization, a single frozen evaluation statistic and
statistic-calibrated threshold, and planted proof that candidate ranking is length-invariant. The
teaching view is `visuals/parallax_pg2_seed17_label_length_confound_v1.svg`; the machine-readable
audit is in the v2 result directory.

## 2026-07-18 15:52 UTC — Equal-token control frozen; two infrastructure defects die before GPU

The minimal adjudication is now frozen as a three-cell Latin-square control, PG2 first. Each cell
uses the exact seed-17 images, item order, schedule hash, rank-4/alpha-8 adapter, 16 updates, and
independently selected PG2 learning rate `1e-5`; only the prompt/output codebook and explicit
per-example suffix-loss reduction change. `angular_leaf_spot`, `bean_rust`, and `healthy` each map
once to A, B, and C across the three cycles. The processor must prove actual A/B/C suffix counts
equal and context-stable before any weight shard can be downloaded. Summed candidate likelihood is
the registered score, mean likelihood remains diagnostic, and their candidate rankings—not their
probabilities—must agree. PG1 is forbidden unless PG2 first passes and receives a separate freeze.

Planted failures caught two real engineering defects before paid action. First, the tokenizer-red
path deleted the presigned input file and then cleared the same in-memory dictionary needed to
write its phase and terminal. That would have stranded a failed H100 without a complete teardown
report. The scrub now removes URLs while retaining nonsecret execution fields, and a plant proves a
red processor gate reaches neither weights nor science and publishes before destroy. Second, the
initial 2.1 GB archive allowance widened shared S3 helpers, invalidating the hash-bound
implementation of the already-banked PG2 range run. The shared helpers are restored byte-for-byte;
the 18-checkpoint envelope now lives in two interface-only transport modules. The full regression
suite is `404/404`, including the historical launch validation.

Seven tiny text overlays totaling `60,695` bytes are immutable in versioned S3. The corrected
zero-create rehearsal HEAD-verified 17 exact inputs totaling `6,112,191,547` bytes, found both
result keys and the one-shot claim absent, built an exact 80 GB disposable H100 request with no
volume flag, and began and ended with three consecutive zero-instance/zero-volume observations.
Mutation was zero instances, volumes, claims, result writes, downloads, and GPU operations. The
read-only cheapest eligible H100 was an H100 NVL at `$2.162963/h`; it was not reserved.

Freeze v99 authorizes one PG2 supporting control only. S3 is the sole durable store. Any
pre-science terminal is uploaded then the instance is destroyed because no research state exists
to recover. Once science starts, an archive-upload failure stops GPU billing while preserving
disposable scratch for manual S3 recovery. Success requires the exact 18-checkpoint archive and
terminal to become versioned, encrypted S3 objects before destruction and repeated account-zero
proof. There is no automatic retry, persistent Vast storage, confirmation read, PG1 run, G3, seed
29, promotion, or single PG1→PG2 causal chain in this authorization.

## 2026-07-18 16:02 UTC — V1 consumed before paid mutation; exact state plant closes V2

The v1 interface-control identity is VOID operationally before any paid mutation. After the
one-shot claim was atomically created, the controller's first incremental state write rejected a
new `pre_science_terminal_durable` field because the reused recorder has an exact fixed schema.
The exception occurred before guardian offer selection, guardian creation, H100 selection or
creation, presigning, download, model load, data read, or GPU work. Independent checks found zero
Vast instances, zero volumes, and zero versions or delete markers at both v1 result keys. Posted
and incurred paid cost are zero. The v1 claim is preserved and will never be reused.

The fix is deliberately smaller than the failure. Pre-science durability remains local controller
state and final receipt evidence but is not inserted into the shared incremental schema; the
existing `s3_durable` field already carries the lifecycle decision. A new plant passes the exact
initial interface state through the actual recorder and reads it back. The fresh v2 identity
changes only run/result/claim namespaces and binds the post-v1 all-paid-off freeze; all three
scientific source hashes are unchanged. Focused tests are `42/42` and the full suite is `406/406`.

The fresh v2 zero-create rehearsal is green: 17 exact immutable inputs totaling `6,112,186,773`
bytes were HEAD-verified, both v2 result keys and the v2 claim were absent, and the Vast account
began and ended with three consecutive zero-instance/zero-volume observations. Mutation remained
exactly zero. Freeze v101 authorizes only this fresh PG2 control, with the same processor-before-
weights, AWS-only durability, 80 GB disposable scratch, phase-aware teardown, no-retry, and
nonpromotion boundaries.

## 2026-07-18 16:18 UTC — V2 stops at source closure; V3 proves the complete set before H100

V2 is VOID before processor hydration or science. Its H100 and guardian reached the released job,
but the worker stopped in `SOURCE_STAGING`: the source contract required the PG2 hydration manifest
and optimizer adjudication, while neither existed in the older 155-file bundle or the seven-object
overlay set. The first missing artifact fired; an immediate set audit showed the optimizer evidence
would have failed next. No processor/model file hydrated, no weight shard downloaded, no model
loaded, and no train/discovery/confirmation evaluation began. The 2,100-byte red terminal became
AES256 S3 version `v2mKVwnvAuZSttxI5WNKhWjNpdN6qJUD` before destroy. Both known instances and the
whole account returned to zero; the provider cost row is not yet posted.

The missing gate is now explicit set equality, not another file-by-file hope. For V3, all 21 source-
contract artifacts must resolve exactly from the union of 13 matching base-bundle artifacts and 8
artifact overlays; the source contract itself is a ninth overlay. The PG2 hydration manifest and
optimizer adjudication are now those additional exact overlays. A missing path and a wrong overlay
hash both fail locally, and the fresh zero-create rehearsal HEAD-verified all 19 immutable inputs
totaling `6,112,197,829` bytes. Focused tests are `43/43`; the full suite is `407/407`; the account
remained zero and zero mutation occurred. Scientific files remain byte-identical. Freeze v103
authorizes only the source-closed fresh V3 identity under the unchanged S3-only, processor-first,
phase-aware, no-retry, PG2-supporting boundary.

## 2026-07-18 16:35 UTC — Equal length passes; token identity kills the PG2 gate

The V3 execution is mechanically green and scientifically red. The actual PG2 processor proved A,
B, and C are each exactly two suffix tokens in every frozen context before either weight shard was
downloaded. All 21 source artifacts resolved exactly; the same seed-17 images, schedule, learning
rate, 16 updates, per-example suffix-loss reduction, and fused-base reset ran across the three
cyclic codebooks. The registered mapping-marginalized probability gain is `+0.02440`, and all three
objectives moved, but bean rust is `-0.00556` after mapping marginalization. The frozen verdict is
therefore `RED_SEMANTIC_NONUNIFORM`, exactly as specified rather than promoted from the aggregate.

The rotation reveals the confound more sharply than a generic red. In cycle 0 bean rust maps to B
and loses `-0.14977`; in cycle 1 angular leaf spot maps to B and loses `-0.05956`; in cycle 2 healthy
maps to B and loses `-0.09836`. Averaged across rotations, A gains `+0.05252`, B loses `-0.10256`,
and C gains `+0.12324`. B begins as the dominant answer—91.7% mean class accuracy—then the default
swings toward C, which ends at 79.2%. Equal length removed the original suffix-count problem, but
answer-token identity and codebook interaction still dominate enough to make task range unsafe.

A deliberately post-hoc token-bias-canceling diagnostic does not rescue the registration. After
subtracting each token's global mean log likelihood within codebook and snapshot, cycles 1 and 2
improve while cycle 0 worsens. That is useful instrument diagnosis, not confirmation. The original
PG2 seed-17 range result remains VOID for a clean shared-range claim; under this admissible PG2
recipe the supporting gate is dead. PG1 was not run and its primary lineage remains unchanged. No
single PG1→PG2 causal chain, G3, seed 29, confirmation read, or promotion is licensed.

The lifecycle itself closed cleanly. The exact 1,515,048,960-byte archive is AES256, versioned S3
object `X481v7DAQUWKEqlTDY78uC5e45fSTy8K` with full-object SHA-256
`76ce7fb259d9cd08129910e1f3156e3c601e694f55c87c7f58a7cc1a9ea781d0`; an independent version-pinned
checksum HEAD matches. The terminal is S3 version `w2BNw63c475_1KjAV6gsBcMhRTr8WBAm`. Only after
both durability gates did the controller destroy worker `45246271` and guardian `45246249`; three
known-instance absences and an independent account check show zero instances and zero volumes.
Launcher wall time was 628.9 seconds; the conservative listed-rate upper bound is `$0.3871` while
the exact provider invoice remains pending. Freeze v104 returns every paid action OFF. The next
work is no-GPU metric design and confound planting from the already banked snapshots. The audit is
`results/parallax_training_interface_control_pg2_v3/token_identity_audit.json`; the teaching view
is `visuals/parallax_pg2_interface_token_identity_v1.svg`.

## 2026-07-18 17:00 UTC — The regression suite prevents a historical rewrite

The named 2026-07-15 control documents contained stale operational instructions: 500 GB fixed Vast
scratch, a four-terabyte remote minimum, a persistent Vast volume as system of record, the retired
gateway/continuous-mirror launch path, and language implying one long-lived H100. I first corrected
those fields in place. The focused policy tests passed, but the full suite failed 11 historical
source-contract checks because completed runs bind the frozen spec and matrix hashes. That failure
is correct and load-bearing. Rewriting old source contracts to make the new story pass would destroy
reproducibility.

The in-place edits were therefore fully reverted: the frozen spec, design audit, matrix, and v1
launch template are byte-identical at their banked hashes again. The safe policy now lives in a
separate execution amendment and S3-v2 launch overlay. A new validator proves all five historical
inputs, refuses any paid authorization, and rejects planted historical-hash rewrite, persistent
Vast volume, paid-action, and retired-mirror regressions. The focused suite is 5/5 and the complete
PARALLAX suite is 412/412.

The effective policy is now unambiguous without falsifying history: one cheapest eligible
all-regions H100 per gated micro-stage, exact device record, measured scratch plus 30% (80 GB for the
rehearsed range-cell class), versioned/encrypted AWS S3 under `fuelos` in `us-east-1` as the sole
durable store, the tested private ECR manifest, guardian exact-ID/TTL protection, immutable archive
and terminal versions before destroy, three absence checks, no automatic paid retry, and zero laptop
model/data/container/archive bytes. The current S3 planning allocation is 1 TB; the conditional
1.5–3 TB full-program forecast is not an entitlement.

Freeze v105 keeps all paid action OFF. Vast is independently zero instances and zero volumes. The
next work remains no-GPU: freeze and attack a token-prior-canceling image-conditioned metric using
the already banked PG2 snapshots.

## 2026-07-18 17:25 UTC — Image learning survives token-prior cancellation, but acquisition depends on the codebook

The no-GPU instrument is now frozen for future held-out use. For each checkpoint it forms the exact
3×3 semantic-class × output-token mean summed-log-likelihood table, double-centers rows and columns,
scores the mapped cells, and differences final from fused base. This removes additive class
difficulty, additive A/B/C preference, and fixed base codebook affinity. Its synthetic attacks prove
that pure row shifts, pure token shifts, and their combination create exactly zero gain; a bad
semantic or codebook cannot hide behind a positive mean; unequal lengths, missing candidates, item
drift, mapping drift, and nonfinite values void. The omnibus gate also requires a positive paired
bootstrap lower endpoint and a balanced image-label permutation `p≤0.05`. Focused tests are 11/11
and the complete suite is 423/423.

The registration boundary is deliberately explicit: the PG2 V3 candidate rows and an exploratory
centering diagnostic were seen before this freeze. Its replay is therefore post-hoc instrument
discovery only. The first replay adapter looked for the banked run ID in the control block rather
than the artifact manifest and stopped before scoring or writing output. V106 remains preserved;
the scientific metric did not change. A terminal-schema plant caught the corrected path, V107 bound
the repaired adapter, and all paid/cloud action stayed zero.

The exact replay finds a real aggregate image-conditioned association gain after token-prior
cancellation: `ΔS=+0.059944`, paired bootstrap 95% `[+0.044339,+0.076174]`, and `p=0.0001` under
9,999 balanced semantic-label permutations. Angular leaf spot, bean rust, and healthy are all
positive (`+0.056630`, `+0.021931`, `+0.101271`). The raw interface's semantic negative was thus
largely output-token identity, not absence of visual learning.

The honest red moves one level deeper. Cycle 0 loses `−0.040556`, while cycles 1 and 2 gain
`+0.116501` and `+0.103888`; the frozen post-hoc verdict is `RED_CODEBOOK_NONUNIFORM`. Yet cycle 0
also starts far ahead. Absolute interaction scores move from `[+0.128988,−0.051511,−0.050537]` to
`[+0.088432,+0.064990,+0.053351]`, compressing the codebook span from `0.180499` to `0.035081`, or
`80.56%`. The new discovery hypothesis is normalization: fine-tuning may improve mappings the fused
base does not naturally parse while partially eroding the already-favored mapping. With three
already-seen PG2 rotations, this remains separable neither from mean reversion nor ceiling effects.

The registered PG2 verdict stays `RED_SEMANTIC_NONUNIFORM`; no rescue, confirmation, promotion, G3,
seed 29, or PG1→PG2 causal chain appears. PG1 was not run and its primary-lineage state is unchanged.
The machine audit is
`results/parallax_training_interface_control_pg2_v3/interaction_metric_audit_v1.json`; the result
memo is `research/2026-07-18_parallax_interface_interaction_result.md`; the teaching view is
`visuals/parallax_pg2_token_prior_invariant_interaction_v1.svg`.

## 2026-07-18 17:39 UTC — Next paid science returns to the primary PG1→π0 rail

The next-cell audit rejects three tempting but low-value moves. A PG1 seed 29 under the original
labels would repeat the known 6/4/2-token confound. Another PG2 candidate would spend on the
supporting rail before the primary rail has one clean task anchor. A first PG1→π0 access cell is more
central but currently lacks frozen π text/VQA extraction and robot-native positive-control/data
gates, so it would mix a new instrument with the later-specialization question. The registered graft
assay has no range and cannot justify a factorial scale-up.

The selected proposal is one primary-only PG1 equal-token seed-17 discovery cell. It reuses the
independently selected PG1 LR `1e-5`, exact 96/24 items, schedule `1ddf37c…`, rank-4/alpha-8 adapter,
16 updates, three cyclic codebooks, and fused-base reset. Its primary verdict is the frozen
token-prior-invariant interaction metric; raw probability is diagnostic. The old PG2-first stop rule
remains true for the closed paired bean-range branch, but it is not allowed to erase or prohibit a
new PG1 within-lineage question. PG2 remains supporting, and no raw comparison or single chain is
licensed.

The cell is not answerable from existing artifacts: prior PG1 snapshots were trained on semantic
answer strings, never on the A/B/C codebooks. Because the source items and original response are
already known, this new outcome is discovery transfer, not confirmation. Even a green result cannot
promote G3; it only supplies a clean primary positive-control population for either a fresh
replication or the first PG1→π0 retained-access MDE.

The primary adapter leaves the hash-frozen PG2-first training implementation untouched, replaces its
probability verdict only in the new packet, restores the historical allowed-role contract after both
success and planted failure, and refuses hidden PG2 dependency, paid authority, confirmation reads,
missing endpoints, and positive averages hiding a bad codebook. Focused tests are 28/28 and the full
suite is 430/430. Freeze v109 keeps every paid action OFF. Before an H100 can exist, the exact PG1
processor gate must run on cheap cloud CPU, all source/S3/lifecycle plants and the full no-create
rehearsal must pass, and a fresh one-shot execution freeze must be written.

## 2026-07-18 18:05 UTC — The H100 is now physically downstream of the confound gate

The PG1 processor gate has been split out of the science worker. It receives only eight immutable
processor objects totaling `21,856,089` bytes and the already banked `12,626,256`-byte source/task
bundle. No safetensors object, weight URL, model load, GPU operation, confirmation item, training
authority, H100 selector, or H100 create call exists in this executable. The actual processor work
runs with `CUDA_VISIBLE_DEVICES` empty on the CPU of the literal cheapest eligible non-H100 Vast
instance. This is a disposable control host, not durable storage and not a science GPU.

The storage distinction is now encoded rather than explained by convention. AWS S3 under literal
`fuelos/us-east-1` is the only durable store. The control host requests 30 GB of ordinary instance
scratch so the prebuilt runtime can start and the 34.5 MB exact input set can be exercised; it creates
no Vast volume and keeps nothing after success. Its versioned encrypted S3 terminal must exist before
destroy. If terminal upload fails, billing is stopped while scratch is preserved only for bounded
manual recovery. A provider-side hard destroy fires 600 seconds after runtime start even if the
controller disappears. Automatic paid retry is absent.

The planted path is green: 16/16 processor-control tests, 41/41 combined terminal/lifecycle tests,
and 446/446 PARALLAX tests. The zero-create rehearsal builds the exact signed contracts with zero
instances, volumes, claims, S3 writes, downloads, GPU operations, or H100 selections. Read-only cloud
checks found three consecutive zero-instance/zero-volume observations, S3 versioning/AES256/public
block green, and all nine immutable input versions HEAD-exact. The illustrative cheapest eligible
offer was an RTX A2000 host at `$0.05622/h` with 30 GB scratch; the paid executable must discard that
observation and re-query the all-region market immediately before create. A `$0.12/h` ceiling refuses
an abnormal market rather than spending through it.

Freeze v110 authorizes exactly one such cheap processor-only control and nothing else. H100 selection,
weight presigning, model loading, and training remain OFF. A green durable processor receipt is a
prerequisite for building the primary H100 source closure; a red or void terminal creates no path to
the H100 and cannot trigger a retry.

## 2026-07-18 18:16 UTC — PG1 clears the external interface gate for under one cent

The actual PG1 processor is green. Across three semantic anchors, three cyclic codebooks, and all
three candidate answers, A/B/C are each exactly two suffix tokens with distinct stable IDs:
`A=[235280,1]`, `B=[235305,1]`, and `C=[235288,1]`. Every call has exactly 302 prefix tokens, 256
image tokens, and a `1×3×224×224` pixel tensor. The gate made 27 processor calls and zero model loads,
weight URL requests, GPU operations, science evaluations, or confirmation reads. Thus the PG1
equal-token study is mechanically answerable; unlike the old semantic answers, answer length cannot
decide this run.

The control host was Vast instance `45251609`, the literal cheapest eligible live offer at
`$0.05622/h`. Most of the 569-second controller wall time was private-image loading while Vast
reported GPU cost zero. Once released, the exact processor work took 12.65 seconds with observed GPU
utilization `0.0%`. The deliberately conservative full-wall listed-rate upper bound is `$0.0089`.

The 25,760-byte terminal is immutable S3 version `DcMFOhnKRi9raBdh8723ZeDUX2wqjXwC`, AES256, with
download-verified SHA-256 `f751ef90…b2ba9`. Only after that version was read back did the worker
disappear. Three repeated known-instance checks and a second independent whole-account audit show
zero Vast instances and zero volumes. No H100 was selected or created.

This green closes only the processor confound. It does not reveal whether PG1 learns the clean
interface and does not authorize weights or training by itself. Freeze v111 returns every paid action
OFF while the primary source/job/lifecycle set is built and attacked. The next H100 can exist only
after that complete zero-create rehearsal and a fresh one-shot freeze.
The teaching view is `visuals/parallax_pg1_processor_gate_v1.svg`.

## 2026-07-18 18:50 UTC — The primary PG1 H100 packet is exact, rehearsed, and still unspent

The external green processor result now closes into one exact H100 source graph. Twenty-six frozen
artifacts resolve to 13 byte-identical entries in the old sealed source bundle and 13 new overlay
artifacts; the source contract itself makes 14 overlay objects. Their versioned encrypted S3 staging
totals only `120,538` bytes. Twelve objects required new content-addressed versions and two reused
existing exact versions. This staging created no Vast resource, volume, GPU second, or paid-compute
authority. The PG1 model side binds exactly 12 immutable S3 objects totaling `11,715,866,017` bytes
at fused revision `35e4f464…50687c`.

The science worker does not rediscover the tokenizer condition. It verifies the exact 25,760-byte
processor terminal, its SHA-256, and original S3 version `DcMFOhnKRi9raBdh8723ZeDUX2wqjXwC`, writes
the already-green preflight payload into the job record, and repeats zero processor calls on the
H100. Only then may the three weight shards finish hydration. The job remains one primary
`SigLIP+Gemma1→PaliGemma1→π0` discovery cell: PG2 dependency none, no paired claim, confirmation zero,
promotion false, fused-base reset across the three cyclic codebooks, and the registered
token-prior-invariant association as primary metric.

The mature PG2 transport and lifecycle implementation remains byte-identical and is reused through
restore-tested PG1 adapters. The paid construction stages both the historical transport entrypoints
and explicit primary job/worker entrypoints. Deliberate failures prove every patched global is
restored. Registry credentials are ephemeral; complete binding-label inventories are mandatory;
the claim and output paths are exact. AWS S3 is the sole durable store. The H100 requests exactly
80 GB of disposable instance scratch, and both construction tests and the live rehearsal prove no
`--volume` argument exists.

The live no-create rehearsal is green. It independently HEAD-verified 27 immutable inputs (12 model,
one sealed bundle, 14 overlays), found both result keys and the one-shot claim absent, constructed
the guardian and worker without creating them, and observed zero instances and zero volumes three
times both before and after. At rehearsal time the literal cheapest eligible all-region H100 was an
H100 SXM offer in Taiwan at `$2.10472/h`; this is illustrative only and must be discarded in favor
of a fresh market query immediately before create. The complete planted suite passes `476/476` in
6.22 seconds after storage, lineage, confirmation, lifecycle, binding-removal, registry-secret,
adapter-failure, and automatic-retry attacks.

Freeze v112 now authorizes exactly one guardian plus one cheapest eligible H100 for this cell. It
forbids Vast volumes, PG2, confirmation, promotion, a paired/shared-range claim, a broad run, and
automatic retry. A versioned S3 archive plus terminal permits immediate destroy; a post-science
nondurable result stops billing and preserves disposable scratch only for bounded recovery. No paid
mutation has occurred under v112 at the time of this entry.

## 2026-07-18 18:58 UTC — A worker-side closure attack supersedes the unspent packet

The pre-launch audit found one defense-in-depth gap: the worker required every named overlay but
derived the complete expected overlay set from the same signed input contract. The exact controller
and live no-create path were already correct, yet a compromised contract could add an unregistered
overlay and make that larger set self-consistent. No guardian, H100, volume, claim, result object, or
GPU operation existed when this was found.

The staged primary job now carries all 14 path/hash identities independently and requires exact set
equality, including the exact source-contract digest. Plants add a duplicate object, an extra object,
a hash drift, and a source-contract substitution; all fail closed. The unspent v1 claim path is
consumed by an explicit `SUPERSEDED_BEFORE_PAID_MUTATION` record, so its old launcher cannot execute.
Nothing historical was rewritten.

A fresh v2 launch packet and no-create receipt repeat the 27 immutable S3 HEADs and six account-zero
observations. The focused primary suite is 34/34 and the complete suite is 480/480. Freeze v113 is
the only live one-shot authority; it retains every v112 storage, lineage, durability, teardown, and
nonpromotion boundary while binding the worker-independent overlay inventory.

## 2026-07-18 19:17 UTC — The provider voids the one-shot before a single science byte moves

Freeze v113 selected the fresh literal-cheapest eligible all-region worker: H100 SXM instance
`45254936` on machine `58747` in Taiwan at listed total rate `$2.10472/h`, with exactly 80 GB
disposable scratch and no Vast volume. Guardian `45254904` in Poland cost `$0.05252/h` and
acknowledged that exact worker ID before H100 SSH was attempted. The worker downloaded the private
runtime layer but remained in Vast's `loading`/checksum-verification state. It never entered provider
`running`, so there were zero SSH attempts after running. At the frozen 600-second bootstrap bound,
the controller declared a provider failure rather than extending an idle booking.

This is a clean pre-science VOID, not a failed experiment. The job was never released. Zero signed
model URLs left the controller; zero model objects or bytes were downloaded; zero processor calls,
model loads, task reads, training steps, GPU science operations, confirmation reads, or science
artifacts occurred. The entire S3 result prefix has zero versions and zero delete markers. The PG1
primary outcome remains unseen.

The failure-finally path destroyed both known IDs with no reissued request. Three consecutive
known-instance absences and a separate three-observation whole-account audit show zero instances and
zero volumes. The consumed v2 claim prevents accidental reuse and automatic retry remains false.
The provider invoice query was still empty at adjudication. Charging both listed rates over the full
observed wall intervals gives a deliberately conservative upper bound of `$0.36775`; actual cost may
be lower because the H100 never left provider loading.

Machine `58747` is now a quarantine candidate for `provider_bootstrap_timeout_before_running`.
Freeze v114 returns every paid action OFF and forbids a same-machine retry. Any new attempt requires
a new quarantine artifact, launch spec, absent claim, live no-create rehearsal, complete planted
suite, and separate one-shot freeze. The exact v3 registry now excludes `58747`; three planted
postmortem tests pass and the complete suite is `483/483`. The teaching view is
`visuals/parallax_pg1_provider_void_v1.svg`.

## 2026-07-18 19:26 UTC — A quarantined replacement is rehearsed, not authorized

The v3 machine registry excludes failed provider machine `58747` before price ordering. A fresh live
no-create rehearsal re-HEADed all 27 immutable S3 inputs, found the science result prefix and new v3
claim absent, and observed zero instances and zero volumes three times before and after. It created
nothing. With `58747` excluded, the illustrative literal-cheapest eligible worker became H100 NVL
machine `59352` in India at `$2.16296/h`; this offer must still be discarded and re-queried before any
future create. This machine class previously completed the supporting PG2 interface cell, but that
history is operational evidence only—not a guarantee or a scientific dependency.

The focused primary path is 38/38 and the complete suite is 484/484. Superseded v1 and consumed v2
packets both refuse the current implementation. Freeze v115 binds the v3 launch packet, quarantine,
no-create receipt, and plants while keeping every paid authorization false. The replacement is now
mechanically ready but deliberately unlicensed; a separate explicit one-shot execution freeze is
required before another guardian or H100 can exist.

## 2026-07-18 19:38 UTC — The local ledger gets the same no-overwrite guarantee as S3

The final pre-create audit caught a non-scientific collision: the first provider VOID already owns
the canonical local `launch-state.json`, while the candidate retry still pointed at that directory.
The transport recorder would atomically overwrite it. S3 was safe and empty, but losing the local
attempt history would violate the same durability principle.

No v116 hardware or paid action existed. Its v3 claim is consumed as
`SUPERSEDED_BEFORE_PAID_MUTATION`. The current launcher now requires the receipt, launch-state, and
terminal paths all to be absent before it permits the claim or enters the paid transport. The
no-create rehearsal executes the same check. Attempt v4 writes to its own local result directory
while retaining the scientific run ID and still-empty immutable S3 destination.

The fresh v4 live rehearsal is green: exact 27-input HEADs, fresh claim absent, all three local paths
absent, failed machine `58747` excluded, and six account-zero observations. Focused primary tests are
40/40 and the full suite is 486/486. Historical provider-VOID evidence remains byte-identical.

## 2026-07-18 19:49 UTC — A second provider fault ends upstream of science; all paid action is off

The separately authorized v4 attempt selected H100 NVL instance `45256956` on machine `59352` in
India at `$2.16296/h`, plus guardian `45256925` in Poland at `$0.05252/h`. Vast reported a fatal OCI
runtime-create failure before the worker ran or accepted SSH. The job-release firewall therefore
stayed closed: zero signed model URLs, model bytes, model loads, task reads, training steps,
confirmation reads, processor replays, or GPU science operations. The registered PG1 outcome is
still unseen, and the S3 result prefix still has zero versions and zero delete markers.

The worker was destroyed immediately after the fatal provider telemetry was captured; the guardian
then disappeared through the launcher's failure-finally path. Three known-ID absence checks and
three independent account-wide observations show zero instances and zero volumes. The consumed v4
claim prevents reuse. The invoice query was empty at adjudication; charging both listed rates over
the complete claim-to-cleanup interval gives the conservative upper ceiling `$0.12804`. Machine
`59352` joins `58747` in the exact-construction quarantine.

This failure exposed a useful lifecycle distinction, not a storage requirement. AWS S3 remains the
only durable store. The Vast worker requested 80 GB of disposable instance scratch only so its
runtime could hydrate the 11.7 GB immutable input graph and stage output before an atomic S3 upload;
it created and retained no Vast persistent volume. A 1 TB Vast allocation is neither required nor
authorized. The invariant is immutable/versioned S3 archive plus read-back verification before
destroy, followed by zero-instance and zero-volume confirmation.

Fatal provider bootstrap signatures are now part of the controller health check, so the same OCI
class will raise immediately into the existing two-instance cleanup path rather than consuming the
remainder of the bootstrap allowance. No new paid packet or execution freeze was minted for this
changed implementation. Freeze v118 leaves every paid action OFF and forbids automatic retry. The
focused lifecycle/postmortem suite is 28/28 and the complete PARALLAX suite is 491/491. The teaching
view is `visuals/parallax_pg1_two_provider_voids_v1.svg`.

## 2026-07-18 20:04 UTC — The clean primary cell is ready but the market says NO-GO

The effective-policy audit is green and resolves the apparent contradiction in the frozen historical
matrix without rewriting it. The original 500 GB/Vast-volume clauses remain byte-identical evidence;
execution-safety amendment v2 is binding and makes AWS S3 the sole durable store, forbids a fixed
scratch minimum, and pins this cell class to 80 GB disposable scratch. No Vast persistent volume or
storage gateway is licensed.

The provider-fatal health check, attempt-specific local ledger, and expanded machine quarantine are
now bound into fresh launch packet v5. Historical packets v1–v4 refuse the current implementation.
The scientific cell is unchanged: primary PG1 equal-token seed 17, discovery only, no confirmation,
no promotion, no PG2 dependency, and the already-frozen token-prior-invariant association verdict.
The packet is deliberately unlicensed; it has no execution freeze or claim.

The complete live no-create path rechecked account zero, S3 safety, source closure, fresh claim and
output absence, result-key absence, the immutable 27-input graph, quarantine, and then the fresh
all-region market. It stopped at the price gate and emitted no green receipt. After excluding the six
active bad machines, three eligible offers remained; the cheapest was H100 SXM machine `120008` in
the US at `$2.57111/h`, `14.27%` above the frozen `$2.25/h` ceiling. Relaxing a cost gate after seeing
the market would make the gate decorative, so the correct decision is `NO_GO`.

There was no claim, instance, volume, S3 write, model/data download, or GPU operation. Three fresh
account-wide observations again show zero instances and zero volumes. Freeze v119 keeps every paid
action OFF. A future attempt requires the entire live no-create rehearsal to pass at or below the
ceiling and then a separate one-shot execution freeze; it cannot arise from automatic retry.

The simultaneous scientific coverage audit makes the research boundary explicit. The lineages share
grammar, controls, splits, and normalized verdicts—not weight space, thresholds, or causal history.
Their observed stories already differ: PG1 is `NO_RANGE` at its frozen behavioral cell while PG2 is
directional; PG2's operator needs redesign; PG2's interface acquisition is aggregate-positive but
codebook-nonuniform; the clean PG1 interface outcome is still unseen. G3 is not green, no paired task
population or later-endpoint claim is licensed, and zero of the 13 completion criteria are fully
closed. The next decisive fact remains the clean PG1 interface cell, not another supporting or broad
experiment. Focused tests are 31/31 and the complete suite is 494/494. The teaching view is
`visuals/parallax_lineage_scoreboard_2026-07-18_v1.svg`.

## 2026-07-18 20:27 UTC — π0 gets two honest instruments while the H100 gate remains closed

A third complete live no-create pass repeated the same market branch before mutation: the literal
cheapest eligible nonquarantined all-region H100 still exceeded the frozen `$2.25/h` ceiling. The
rehearsal emitted no green receipt and created no claim, instance, volume, S3 object, download, or
GPU operation. An independent three-observation audit again found zero Vast instances and zero
volumes. Freeze v119 therefore remains the only execution policy and keeps every paid action off;
there is no automatic retry and no ceiling relaxation after observation.

The useful no-GPU question was the missing π0 endpoint positive control. The exact pinned LeRobot
source reveals a promising but unproven route: π0 stores a custom PiGemma-decoder PaliGemma inherited
from the conditional-generation class at
`policy.model.paligemma_with_expert.paligemma`, while the action expert and action head are sibling
modules. That makes text logits mechanically plausible, not valid. The new frozen gate requires the
inherited forward logits to equal a manual `lm_head(last_hidden_state)` route, requires the intact
PG1 scorer and tokenizer to replay, and requires text/VQA hooks to call the VLM while the action
expert and action projections fire exactly zero times. A failure is `VOID_TEXT_ROUTE_CONTRACT`, never
evidence that π forgot language.

The robot rail is deliberately independent. The studied endpoint remains the immutable
`lerobot/pi0_base` revision. The official LIBERO-finetuned π0 checkpoint may be used only as an
instrument control proving that the exact simulator, preprocessing, postprocessing, and success
predicate have range; it cannot enter the primary lineage or substitute for the endpoint. Its alias,
the exact LIBERO revision, task IDs, and observation/action contract remain unresolved and block any
rollout until a cloud-only metadata freeze. A base-policy zero will therefore not be misreported as
specialization loss merely because the base checkpoint was dropped into a foreign task suite.

The pure-Python P0 instrument now validates exact VLM resolution, head/embedding dimensions,
action-isolated traces, logit identity, causal suffix scoring, paired action contrasts, Wilson
intervals, and every GREEN/RED/PENDING/VOID branch. The focused suite is 18/18 and the full PARALLAX
suite is 512/512. One planted boundary caught and fixed noncanonical floating-point serialization of
a perfect-success Wilson upper bound. The readiness bank explicitly authorizes no AWS job, Vast
instance, H100, model or data read, simulator, endpoint science, confirmation, promotion, π0.5, or
automatic retry. The next legal π boundary is a separate AWS CPU metadata packet using only literal
`--profile fuelos --region us-east-1`; the clean PG1 interface cell remains the next paid science.

The teaching view is `visuals/parallax_pi0_endpoint_gate_v1.svg`.

## 2026-07-18 20:54 UTC — The π0 metadata packet proves its bounds and finds a storage hole for free

The P1 packet is now mechanically closed before any paid CPU exists. Its worker is pure standard
library and can reach only eight exact small metadata/source endpoints plus an exact-tag Git tree
and bounded benchmark Python files discovered from that tree. HTTPS authority, host/path/query,
redirect count, response bytes, cumulative bytes, request count, MIME class, and source revision are
all independently bounded. Hugging Face `resolve` routes, Python distribution bodies, model files,
datasets, simulator assets, archives, containers, and every nonallowlisted redirect fail before a
second request. The disposable AWS worker needs no package installation and carries an 8 GB
encrypted delete-on-terminate disk, an eight-minute OS shutdown, and a twelve-minute independent
EventBridge reaper. It cannot leave its inert wait until the launcher has armed that reaper and
written an instance-bound release.

The planted review caught a genuine selector defect before cloud use: the first implementation
recognized every numeric `0.1.x` release even though the pinned LeRobot constraint begins at
`0.1.4`. The parser now rejects `0.1.0`–`0.1.3` and `>=0.2.0`, rejects nonhex artifact digests, and
freezes the highest non-yanked compatible release under a declared deterministic rule. A second
narrative shortcut was removed: merely finding any literal in benchmark source no longer counts as
task-order evidence. Exact ordered sequences must be keyed by all four runtime suites. The focused
probe/lifecycle suite is 31/31 and the complete PARALLAX suite is 543/543.

The live no-create rehearsal then inspected only headers. It found all twelve immutable PG1 objects
at their exact S3 version IDs, byte counts, SHA-256 checksums, and AES256 encryption. It found none of
the four content-addressed `pi0_base` candidates reconstructed from the 15 July cache census. This
is an operational result, not endpoint science: the former Vast cache was never a durable π0 bank,
and P2 must not assume otherwise. No object body, public metadata body, model, package, dataset, or
simulator was read; no S3 object was written; EC2 DryRun passed; and AWS/Vast remained at zero.

P1 still has no paid authority. The next step is a separately committed one-shot CPU freeze binding
the exact spec, source, 543-test receipt, and this live no-create receipt. Only that freeze may stage
the two small text inputs, create one spot `t3a.small`, archive/checksum/read back its metadata result,
shut it down immediately, and prove account zero. No outcome can license P2 automatically.

## 2026-07-18 21:03 UTC — P1 v1 dies at its release firewall; three billed minutes, zero metadata

The one-shot v1 worker was healthy, spot-priced at `$0.0084/h`, and protected by both shutdown
paths, but it never left `WAITING_FOR_EXTERNAL_REAPER_RELEASE`. The exact cause is now verified from
the live IAM document: the inherited `parallax-cloud-builder-role` permits S3 object access only
under `parallax/cloud-builder/*`, while v1 deliberately chose `parallax/metadata-probes/*`. The
controller could write the release through the `fuelos` profile; the instance role could not read
it. This was a no-create blind spot because EC2 DryRun proves role attachment, not resource-level
permission for an eventual object key.

The instance was terminated manually at 181 seconds rather than allowed to burn its eight-minute OS
window. Its compute upper bound is `$0.000423`. The independent schedule was deleted, the disposable
root volume is gone, and AWS plus Vast are again exactly zero. S3 contains only three small,
versioned objects: the exact spec, exact probe, and unreadable release token. There is no worker log,
result, checksum manifest, or terminal status. Console order proves that no public endpoint request,
metadata byte, model/package/dataset/simulator read, GPU operation, or science item occurred.

This is `VOID_AWS_IAM_PREFIX_BEFORE_METADATA_PAYLOAD`, not P1 evidence. Freeze v120 is consumed and
automatic retry is forbidden. Freeze v121 turns every paid action off. The correction will not
widen or mutate the shared role: a fresh v2 packet must use the already-authorized
`parallax/cloud-builder/*` namespace, add an explicit role-policy/key compatibility gate to the
no-create path, rerun every plant, and obtain a separate one-shot freeze.

## 2026-07-18 21:18 UTC — P1 v2 closes the alias and distribution, then stops at provenance

The corrected v2 role/key gate passed live without mutating IAM. Its one-shot spot CPU left the
release wait, made nine allowlisted requests totaling 143,372 bytes, durably uploaded result,
checksum manifest, log, and terminal status, and was terminated after 111 seconds. The controller
read every small output back, recomputed the result/spec/probe hashes, checked S3 encryption and
version IDs, deleted the reaper, and proved AWS and Vast zero. It read zero model, checkpoint
sidecar, Python distribution, dataset, simulator, container, or archive bodies.

The official checkpoint alias is now exact:
`lerobot/pi0_libero_finetuned_v044@45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`, with a nine-file
manifest and a 7,011,579,889-byte known total. This checkpoint remains an instrument control only;
it is not part of the primary PG1→π0 causal lineage. The exact pinned LeRobot source declares
`hf-libero>=0.1.4,<0.2.0`; PyPI exposes exactly one compatible non-yanked release, so the frozen
selection rule lands on `hf-libero 0.1.4`, wheel size 3,169,084 bytes and SHA-256
`207f76e2f28bff30f78132223d8592fe8f64b1f8fd90ce7024948ada0d7e2c27`. The pinned LeRobot static
source also verifies camera order, observation dimensions and state fields, 7-D action bounds,
suite horizons, reset mechanics, and success aggregation with zero missing evidence needles.

P1 does not get rounded up to green. The official `lerobot-libero` tag API returned the exact empty
list `[]`; there is no tag tying version 0.1.4 to a Git commit, and without inspecting the exact
wheel we do not yet own runtime task-ID order. The control's small pre/postprocessor and
normalization sidecars were intentionally not read, task IDs/seeds are not frozen, and S3 still has
zero of four historical `pi0_base` candidates. The honest verdict is
`GREEN_P1_METADATA_CAPTURED_P1B_REQUIRED_P2_LOCKED`.

The minimum next action is a new P1b packet: on bounded AWS CPU, download and hash only the exact
3.17 MB wheel plus the exact small control configuration/normalization sidecars, inspect them
without installing or importing the simulator, and freeze task order and normalization contracts.
The exact wheel digest can be the reproducible runtime identity even if upstream source provenance
is unavailable. Model weights, simulator execution, GPU, rollout, endpoint science, and P2 remain
off. The teaching view is `visuals/parallax_pi0_metadata_p1_v1.svg`.

## 2026-07-18 21:48 UTC — P1b closes task order and normalization; P2 remains honestly locked

The exact artifact inspection completed on one spot `t3a.small` in 38.76 controller seconds. It
made 13 requests including redirects and read exactly 3,194,781 public bytes: the content-pinned
3,169,084-byte `hf-libero 0.1.4` wheel plus four tiny JSON controls and two 7,668-byte safetensors
sidecars. It read zero model/checkpoint bytes, installed or imported zero packages, extracted
nothing to disk, started no simulator, loaded no model, ran no rollout or GPU operation, and read no
confirmation item. Every required output was uploaded to versioned encrypted S3, then read back by
exact version with checksum verification. The reaper was armed before release; the instance
terminated at 21:42:35 UTC; AWS and Vast both returned to zero. At the observed `$0.0084/h` spot
rate, the 60-second compute upper is `$0.00014`.

The wheel is now a complete executable-source identity even though there is still no upstream Git
tag: all 469 members, 13,507,258 uncompressed bytes, and the wheel `RECORD` agree exactly with
SHA-256 `207f76e2...d7e2c27`. No source commit is inferred. The task-order audit also caught a subtle
epistemic issue in our own raw probe: a literal suite map is not by itself proof that the runtime
uses it. Here the banked exact source closes the chain independently. `benchmark/__init__.py`
imports and iterates `libero_task_map`, Python insertion order carries that sequence into
`task_maps`, `_make_benchmark()` reads `tasks.values()`, and default `task_orders[0]` is exactly
`[0,1,...,9]`. All four suites therefore have ten proven runtime task IDs. P2 discovery is frozen
without output peeking to LIBERO Object task 0, “pick up the alphabet soup and place it in the basket,”
with task 1 as the within-suite shuffled-instruction donor and environment/noise seeds derived from
the exact wheel/checkpoint identities by a written SHA-256 rule.

The control pipeline is also exact. The 7-D action and 8-D state use mean/std normalization with
epsilon `1e-8`; visuals are identity-normalized; the tokenizer is configured for 48 right-padded
tokens; action chunks have 50 steps; diffusion uses 10 inference steps; and all 90 statistics
tensors decoded to finite values. Preprocessor and postprocessor sidecars are byte-identical. One
important boundary emerged: the checkpoint config names a third-party pretrained path and an
unpinned training-dataset revision. The checkpoint is reproducible as an immutable evaluation
control, but its training history is not a primary PG1→π0 lineage edge and is not claimed as one.

This is `GREEN_P1B_ARTIFACT_CONTRACT_CAPTURED_P2_STILL_LOCKED`, not endpoint range. P2 still lacks
immutable S3 copies of `pi0_base` and the robot-control weights, an exact transitive LIBERO runtime
build and smoke, the text/VQA discovery-item manifest, and a tested real-model runner plus one-shot
freeze. No paid action is licensed by this result. The teaching view is
`visuals/parallax_pi0_artifact_p1b_v1.svg`; the raw result, adjudication, and deterministic selection
packet retain the complete evidence.

## 2026-07-18 21:55 UTC — Primary PG1 market remains NO-GO at `$2.69778/h`

After returning P1b to an all-paid-action-off freeze, a read-only all-region Vast query reapplied
the exact primary PG1 v5 suitability contract and the six-machine active quarantine before price
ordering. Three eligible H100 offers remained. The literal cheapest was H100 SXM offer `36444807`
on machine `74835` at `$2.6977777778/h`, 19.90% above the frozen `$2.25/h` ceiling. The ceiling was
not relaxed after observation. No full no-create receipt, claim, instance, volume, S3 write, model
read, or GPU operation occurred; Vast remained zero. The transient refusal is banked as
`results/readiness/parallax_pg1_primary_interface_control_market_gate_v6.json` and all paid action
remains off.

## 2026-07-18 22:30 UTC — π0 staging is exact and rehearsed; a 5 GB trap dies before transfer

The prerequisite audit now names the whole missing object rather than saying only “weights absent.”
The endpoint and positive-control snapshots contain 13 files and exactly 21,017,202,151 bytes:
14,005,622,262 bytes for `pi0_base` and 7,011,579,889 bytes for the LIBERO mechanical control.
Seven rows already have frozen SHA-256 destinations; a corrected live `HEAD` audit found all seven
absent from `input-staging`. The other six are ordinary Git objects whose frozen identity is a Git
blob SHA-1, so their SHA-256 may only be assigned after cloud staging validates the exact bytes. An
initial shell audit was explicitly discarded when zsh preserved each quoted “digest filename” pair
as one token and produced malformed keys containing spaces. The corrected seven requests used
explicit prefix/suffix extraction, read zero bodies, and are the only S3-absence evidence banked.

The runtime gap is independent and real. The surviving core image has no importable LeRobot. The
historical 4.204 GB π sidecar was valid for native π inference, but its retired Vast volume is gone,
the S3 retirement archive intentionally excluded reproducible runtime caches, and its
`lerobot[pi]` lock does not include the exact `hf-libero 0.1.4` dependency family. A new exact
π0+LIBERO build and smoke remains required after model staging; neither old environment is silently
relabelled sufficient.

The first staging design failed its adversarial audit before any paid action. It inherited PG2's
single-request `PutObject` and server-side `CopyObject` promotion, but the two weight files are
14.0 GB and 7.0 GB, both beyond the 5 GB single-request ceiling. The corrected design uses AWS CLI
managed multipart upload directly to collision-free, run-scoped durable S3 keys. Each source is
downloaded and processed sequentially on a 30 GB encrypted delete-on-terminate root disk; exact
bytes and either SHA-256/LFS SHA-256 or Git-blob SHA-1 must pass before upload. The source scratch is
then deleted, the exact immutable S3 `VersionId` is downloaded in full, and its full SHA-256 is
recomputed before scratch is deleted and the next file begins. Multipart SHA-256 is correctly
treated as a composite S3 service checksum, never confused with the full-body SHA-256; the exact
version readback supplies the latter proof. The durable version is retained directly, avoiding a
second impossible large-object copy. AWS's own multipart/checksum documentation confirms the
composite checksum semantics and exact-version `HeadObject` verification:
`https://docs.aws.amazon.com/AmazonS3/latest/userguide/tutorial-s3-mpu-additional-checksums.html`.

The worker carries no Hugging Face credential, performs no package install, uses one public exact
revision at a time, cannot leave its inert wait before an independent EventBridge reaper is armed,
has both a 90-minute OS shutdown and 100-minute external termination bound, and self-shuts down as
soon as its durable terminal is written. The live CPU price ceiling is `$0.012/h`, the maximum
one-shot infrastructure envelope is `$0.03`, and there is no automatic paid retry.

Focused adversarial tests are 20/20 and the complete PARALLAX suite is 586/586. The live no-create
rehearsal is also green: all 13 public exact-revision header checks passed with zero body bytes, all
13 durable run keys and the prefix are unused, S3 is versioned/encrypted/private, the existing role
matches the exact prefix without IAM mutation, EC2 construction DryRun passes, AWS and Vast are
both zero, and `t3a.small` spot is `$0.0084/h` under the frozen ceiling. This is staging readiness,
not a model or scientific result. All paid action remains off until a separately hash-bound
one-shot freeze is committed.

## 2026-07-18 23:05 UTC — Exact π0 inputs survive scratch destruction; model bytes are no longer the blocker

Freeze v127 released one spot `t3a.small` at `$0.0084/h`. The independent EventBridge reaper was
armed before the instance-bound release, and the payload processed exactly one file at a time on a
30 GB encrypted delete-on-terminate root. All 13 frozen source identities passed: seven direct
SHA-256/LFS SHA-256 rows and six regular Git-blob SHA-1 rows. The two large objects used managed
multipart upload exactly as designed: `pi0_base/model.safetensors` is 14,005,618,584 bytes with a
1,670-part composite service checksum; the LIBERO-control weight is 7,011,548,640 bytes with 836
parts. Eleven small objects have full-object S3 SHA-256 service checksums.

The durability result does not rest on those service checksums. After every upload, the worker
deleted its source scratch, downloaded the exact immutable S3 `VersionId` in full, recomputed the
full-body SHA-256, and deleted that readback scratch before continuing. It therefore read exactly
21,017,202,151 public source bytes and exactly 21,017,202,151 S3 recovery bytes. A fresh independent
controller audit then compared the frozen spec, worker receipt, and controller receipt as sets and
made 13 new version-pinned `HeadObject` calls. All version IDs, sizes, encryption, source-revision
metadata, content SHA metadata, and S3 service checksums matched. The model prefix contains exactly
13 immutable versions, 21,017,202,151 bytes, zero delete markers, and zero incomplete multipart
uploads.

The durable receipt landed at 22:59:43 UTC. The worker shut down immediately, the controller
confirmed termination, removed the reaper, and proved zero active PARALLAX AWS instances,
schedules, or tagged volumes plus zero Vast instances and volumes. Controller wall time was
1,417.04 seconds. Observed compute is approximately `$0.003306`; compute plus the entire frozen
root-disk upper bound is `$0.009306`, below the `$0.03` one-shot envelope. No model was loaded, no
simulator was started, no GPU existed, no endpoint or confirmation output was read, no laptop model
byte moved, and no retry occurred.

The honest result is `GREEN_PI0_P2_MODEL_INPUTS_DURABLE_RUNTIME_AND_RUNNER_STILL_LOCKED`. The exact
`pi0_base` endpoint is now a reproducible primary-lineage input. The exact LIBERO checkpoint is now
a reproducible mechanical control, still not a primary-lineage edge. This is not text range, robot
range, preservation, transfer, or behavior. P2 remains locked on an exact π0+`hf-libero 0.1.4`
runtime build and smoke, the text/VQA discovery manifest, the real-model runner, a non-H100
rehearsal, and a separate execution freeze. The updated teaching view is
`visuals/parallax_pi0_staging_gate_v1.svg`.

## 2026-07-18 23:20 UTC — P2 text selection is frozen before semantic rows are opened

The P2 text positive control cannot simply inherit the earlier graft panel. That 44-item registered
panel already established no PG1 native-image range across beans, spatial selection, and binary
relations; reusing it would knowingly build a rehearsal around a failed reference instrument. The
other image-bearing discovery task, image-nonce binding, has one unique target per item and no
candidate set, so it cannot certify the frozen candidate-suffix scorer. These exclusions are based
only on already-banked pre-endpoint evidence and task contracts.

Before parsing any discovery row, the exact replacement was frozen: Fashion-MNIST discovery only,
one lexicographically lowest item ID from each of the ten pre-existing target labels. The resulting
panel must therefore contain exactly ten items with one common prompt and candidate set. Shuffled
images are a cyclic bijection inside that single task stratum but must cross target label and image
hash, so the prompt, target candidates, and token sequence remain fixed while only the pixels
change. No result can alter this selection rule.

The selector is standard-library-only and opens only the physically separated
`items.discovery.jsonl` after verifying SHA-256 `12a8c184...03902`. It rejects any split other than
train/discovery, every missing label, candidate drift, unsafe image path, same-pixel donor, token
change, or broad/reusable execution freeze. It deliberately does not open image bodies. The exact
Linux image bodies and immutable S3 versions remain a separate cloud-only stage; the local
manifest freezes semantic identity, paths, prompts, targets, candidates, and pre-existing manifest
hashes, not cloud packaging bytes.

The first focused run caught a lowercase-Python-boolean typo before any discovery row was parsed or
output existed. After correction, the focused suite is 10/10 and the complete PARALLAX suite is
596/596. Only a hash-only read of the tracked metadata manifest occurred while binding the contract;
zero semantic rows, image bodies, endpoint outputs, models, simulators, GPUs, or paid resources were
opened. The next legal step is a committed, nonreusable local-read freeze that authorizes exactly
one deterministic semantic selection and nothing else.

## 2026-07-18 23:25 UTC — Ten semantic items and their donor ring reproduce exactly

The committed one-shot selection freeze returned exactly the panel the contract predicted: 160
Fashion-MNIST discovery rows, ten labels, and the lexicographically lowest item ID in each label.
The ten selected image identities are unique. Sorted by selected item ID, a cyclic shift produces
ten unique donors; every donor stays within Fashion-MNIST but crosses target label and manifest
image hash. The common prompt and ten-candidate list are byte-for-byte identical across all rows.
The second producer invocation refused to overwrite the existing output before opening the source.

Trust does not rest on the producer. A separately written auditor imports none of its code and ran
under its own committed, nonreusable freeze. It streamed all 3,072 physically separated
train/discovery rows, independently found the 160 eligible discovery rows and ten minima, rebuilt
the donor ring, and exactly reproduced the full item objects. The item-ID hash
`8bd6a9bb...e9879d9f7`, donor-map hash `beb4290a...685c8ba1`, and item-payload hash
`41fb4307...6a65108b` all agree. The verdict is `GREEN_INDEPENDENT_EXACT` with zero errors.

This closes semantic selection only. No image body was opened on the laptop, and the local manifest
hashes bind the historical macOS PNG serialization rather than pretending it equals the frozen
Linux cloud package. Before P2 can use these items, a small cloud-only job must reproduce exactly
the ten selected source identities, verify decoded pixels and semantic item IDs, stage each Linux
PNG to versioned encrypted S3, delete scratch, read every exact version back, and bind its full-body
SHA-256. Freeze v131 turns every paid action back off until that stage has plants, a no-create
receipt, and its own one-shot authorization. The teaching checkpoint is
`visuals/parallax_pi0_text_panel_freeze_v1.svg`.

## 2026-07-18 23:56 UTC — Ten-image cloud stager is green without creating anything

The exact-body stage is now narrow enough to audit directly. Its only public inputs are the
official Fashion-MNIST train-images and train-labels IDX gzip objects plus the exact CPython 3.12
Linux x86-64 Pillow 12.1.1 wheel. Their frozen total is 33,492,935 bytes. The future worker may
download and verify those complete compressed objects, but it requests no Fashion-MNIST test file,
decompresses only through the highest selected train source index 488, and constructs exactly the
ten pre-output-frozen discovery images. It recomputes every semantic item ID and label before
serialization. The historical manifest PNG byte count and SHA remain controller gates rather than
being supplied to the producer, so the job cannot manufacture agreement with them.

Every dependency must become a private encrypted S3 version and survive deletion plus exact-version
full-body readback before it can be used. Every generated PNG records compressed SHA-256, raw 28×28
pixel SHA-256, and decoded 224×224 RGB SHA-256; it too must survive deletion and exact-version
compressed and decoded readback. Only small receipts and logs may return to the controller. An
independent EventBridge reaper must exist before release, the worker carries a 15-minute OS shutdown,
and both worker and controller request termination immediately after durable terminal status. There
is no Docker, Vast volume, GPU, model, simulator, confirmation item, automatic retry, or laptop body
path.

The first live no-create attempt caught a useful HTTP assumption. The 26,421,880-byte Fashion image
object has multipart ETag `2fc3c69b...-4`, not its published MD5 `8d4fb7e6...bf0d`. Treating an S3
multipart ETag as a content MD5 would have been false proof. The corrected contract freezes the
observed transport ETags for the body-free HEAD gate, while only the future isolated worker may call
the full body verified after computing the published MD5 or frozen SHA-256. No output or
cloud mutation existed from the stopped attempt.

After correction, focused plants pass 23/23 and the complete PARALLAX suite passes 623/623. The live
no-create path observes AWS and Vast zero, versioned/private/AES256 S3, exact existing-role access,
all thirteen durable keys and the whole one-shot prefix unused, all three direct source HEADs exact,
`t3a.small` spot at `$0.0084/h`, 15,409 rendered user-data bytes below EC2's 16,384-byte limit, and
EC2 `DryRunOperation`. Its mutation ledger is entirely zero. This is execution readiness only;
freeze v131 still leaves every paid action off. A separately committed, hash-bound one-shot freeze
is required before the sub-cent CPU worker may read any dependency body.

## 2026-07-19 00:10 UTC — The byte gate fires; durable Linux candidates are not silently promoted

Freeze v132 released one spot `t3a.small`. The EventBridge reaper existed before release, all three
dependencies passed their frozen source size and MD5/SHA checks, and each dependency survived local
deletion plus exact-S3-version full-body readback before use. Pillow installed only from its recovered
exact wheel. The worker requested no Fashion-MNIST test object, decompressed train only through index
488, recomputed all ten semantic item IDs, and generated ten images. All ten PNGs survived deletion,
exact-version compressed readback, and decoded-RGB self-readback. The durable terminal landed at
00:02:20 UTC; the worker's shutdown trap and controller termination both fired. AWS schedules and
instances plus Vast instances and volumes are again zero. There was no GPU, model, simulator,
confirmation item, endpoint output, or retry.

The registered packaging prediction failed exactly as designed. The historical manifest totals
126,855 PNG bytes; pinned Linux/Pillow produced 128,190, a net `+1,335` bytes. Zero of ten images
matches the historical compressed byte count or PNG SHA-256. The controller therefore produced no
green receipt and freeze v133 immediately returned all paid action off. The original run is
`RED_PRE_REGISTERED_PNG_BYTE_IDENTITY_GATE`; its run ID is consumed and cannot be retried or
reinterpreted as green.

The red does not authorize the opposite claim. An independently written metadata auditor imports no
producer code and makes only version-pinned S3 HEAD calls. Its 7/7 focused plants and the complete
630/630 PARALLAX suite pass. Live, it verifies all three dependency and ten image versions, sizes,
service checksums, AES256 encryption, and identity metadata; finds zero delete markers or incomplete
multipart uploads; and reconfirms AWS zero. It deliberately reads zero bodies. Its honest verdict is
`RED_REGISTERED_PNG_BYTES_GREEN_DURABLE_LINUX_CANDIDATE_PIXEL_EQUIVALENCE_UNPROVEN`.

This cleanly separates three objects that the original manifest conflated: semantic identity,
decoded RGB pixels, and PNG container bytes. Semantic identity and current-object durability are
green. Historical compressed identity is red. Independent decoded-pixel equivalence is unseen.
Before any endpoint can consume the candidates, a separately frozen, non-producing cloud audit must
read the exact dependency and image versions, independently recompute the raw and resized pixels,
and compare their hashes. The teaching view is
`visuals/parallax_pi0_png_packaging_boundary_v1.svg`.
