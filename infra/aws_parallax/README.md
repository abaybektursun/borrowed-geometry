# PARALLAX AWS CPU preparation

This directory is only for bounded, non-GPU preparation work. Local machines are control planes
only. Every local AWS CLI call must include `--profile fuelos --region us-east-1`; in-instance AWS
calls use the scoped instance role and explicit region.

`runtime_image_inspect_user_data.sh` waits for an S3 release receipt bound to its EC2 instance ID.
The launcher may write that receipt only after an independent EventBridge one-shot termination
schedule exists. The instance also has `InstanceInitiatedShutdownBehavior=terminate`, an OS-local
25-minute shutdown, continuous S3 log streaming, final S3 status, and a launcher-side immediate
terminate after durable status.

`cuda_closure_resolve_user_data.sh` is a non-GPU resolver for the exact Torch CUDA dependency
closure. It pulls the immutable candidate image on AWS, records Torch's installed distribution
metadata, downloads the Linux/amd64 wheel closure only to ephemeral EBS, writes wheel sizes and
hashes to versioned S3, deletes the wheel payload, and shuts down. It never downloads containers or
dependencies to the laptop. Like every PARALLAX AWS payload, it remains inert until an independent
termination schedule is armed and an instance-bound S3 release receipt exists.

`runtime_cuda13_build_user_data.sh` builds the resolved closure on top of the immutable compact
candidate. Each large CUDA package is a separate layer. The build must pass strict `pip check`,
Torch/Transformers/PEFT/PaliGemma imports, and CPU autograd before it can be pushed. This is still a
CPU image-construction gate; only a separately frozen cheap Vast probe may adjudicate GPU linkage.

`full_science_resolve_user_data.sh` rehearses the complete frozen scientific dependency lock in a
disposable container based on the live-qualified CUDA core. It records pip's exact resolver report,
strict `pip check`, every scientific import, CPU autograd, and the writable-layer size before the
container is discarded. It cannot publish an image or access a GPU, model, or dataset.

`full_science_build_user_data.sh` turns only that rehearsed lock and a commit-keyed, bounded source
prefix into an immutable full science image. It verifies the staged file count and size, records a
per-file source manifest inside both the image and S3 evidence, runs the DAG and weight-free PG1/PG2
image smoke gates before push, and retains the same three independent termination paths.

`pg2_model_stage_user_data.sh` was the one-shot CPU path that placed the exact PG2 fused checkpoint
in versioned S3 without laptop model bytes or H100 staging. Its v2 worker and all nine final objects
are green. The post-copy cleanup correctly could not permanently delete the first nine versions,
because the bucket-wide `DenyPermanentDataLoss` policy forbids `DeleteObjectVersion`. Do not weaken
that policy and do not rerun the stage. Future known-hash inputs must be PUT directly to their final
content-addressed keys, verified there, and never create a temporary full-size copy.
