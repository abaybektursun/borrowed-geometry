# PARALLAX AWS CPU preparation

This directory is only for bounded, non-GPU preparation work. Local machines are control planes
only. Every local AWS CLI call must include `--profile fuelos --region us-east-1`; in-instance AWS
calls use the scoped instance role and explicit region.

`runtime_image_inspect_user_data.sh` waits for an S3 release receipt bound to its EC2 instance ID.
The launcher may write that receipt only after an independent EventBridge one-shot termination
schedule exists. The instance also has `InstanceInitiatedShutdownBehavior=terminate`, an OS-local
25-minute shutdown, continuous S3 log streaming, final S3 status, and a launcher-side immediate
terminate after durable status.
