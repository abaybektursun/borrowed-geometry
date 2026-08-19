"""One-shot AWS CPU lifecycle for the bounded pi0 endpoint artifact probe.

The proven metadata-probe lifecycle is reused under a temporary explicit profile:
versioned S3 staging, external reaper before release, immutable readback, immediate
termination, and terminal whole-account zero.  The profile is restored after each
operation so the historical P1 launcher remains immutable in meaning.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from infra.aws_parallax import pi0_endpoint_artifact_probe as probe
from infra.aws_parallax import pi0_endpoint_metadata_launch as lifecycle


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = probe.RUN_ID
SPEC_PATH = Path("studies/lineage/cross-lineage/config/parallax_pi0_endpoint_artifact_p1b_v1.json")
PROBE_PATH = Path("infra/aws_parallax/pi0_endpoint_artifact_probe.py")
LAUNCHER_PATH = Path("infra/aws_parallax/pi0_endpoint_artifact_launch.py")
USER_DATA_PATH = Path("infra/aws_parallax/pi0_endpoint_artifact_user_data.sh")
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
PREFIX = f"parallax/cloud-builder/{RUN_ID}"
INSTANCE_ROLE = "parallax-cloud-builder-role"
INSTANCE_POLICY = "parallax-cloud-builder"

LaunchError = lifecycle.LaunchError
_sha256 = lifecycle._sha256
_atomic_json = lifecycle._atomic_json
_bound = lifecycle._bound


@contextmanager
def _lifecycle_profile() -> Iterator[None]:
    """Temporarily bind the generic proven lifecycle helpers to this one-shot identity."""

    replacements = {
        "RUN_ID": RUN_ID,
        "SPEC_PATH": SPEC_PATH,
        "PROBE_PATH": PROBE_PATH,
        "USER_DATA_PATH": USER_DATA_PATH,
        "SCHEDULE_NAME": SCHEDULE_NAME,
        "PREFIX": PREFIX,
    }
    previous = {name: getattr(lifecycle, name) for name in replacements}
    for name, value in replacements.items():
        setattr(lifecycle, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(lifecycle, name, value)


def validate_spec(root: Path, spec_path: Path) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        probe.validate_spec(spec)
    except probe.ProbeError as exc:
        raise LaunchError(str(exc)) from exc
    expected_compute = {
        "provider": "aws_ec2",
        "gpu": False,
        "instance_type": "t3a.small",
        "market": "spot",
        "availability_zone": "us-east-1f",
        "subnet_id": "subnet-0f8f8a2f0d08df4b5",
        "ami": "ami-0fd6240f599091088",
        "root_disk_gb": 8,
        "root_disk_type": "gp3",
        "root_disk_encrypted": True,
        "root_disk_delete_on_termination": True,
        "instance_initiated_shutdown_behavior": "terminate",
        "os_shutdown_minutes": 8,
        "independent_reaper_minutes": 12,
        "automatic_retry": False,
    }
    if spec.get("compute") != expected_compute:
        raise LaunchError("P1b compute contract changed")
    if spec.get("durability") != {
        "bucket": BUCKET,
        "prefix": PREFIX,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "result_checksum_required": True,
        "status_uploaded_last": True,
        "immediate_shutdown_after_upload": True,
    }:
        raise LaunchError("P1b durability contract changed")
    if spec.get("instance_role_contract") != {
        "role": INSTANCE_ROLE,
        "inline_policy": INSTANCE_POLICY,
        "exact_object_resource": f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*",
        "required_object_actions": ["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"],
        "exact_list_prefix": "parallax/cloud-builder/*",
        "policy_mutation": False,
    }:
        raise LaunchError("P1b instance-role contract changed")
    if spec.get("bound_artifacts") != {
        "P1_adjudication": {
            "path": "studies/lineage/cross-lineage/results/readiness/"
            "parallax_pi0_endpoint_metadata_p1_v2_adjudication.json",
            "sha256": "2e8411c29231dd939c98597f5c95d5ff151eceddc5a28ef73b5b036a8ad4743b",
        },
        "post_P1_freeze": {
            "path": "studies/lineage/cross-lineage/config/parallax_execution_freeze_v123.json",
            "sha256": "293012b2c2dd4c01145c4bca6b34b8e76561eeaaec04b5b591fad37df79ceaee",
        },
        "execution_safety_amendment": {
            "path": "studies/lineage/cross-lineage/config/"
            "parallax_execution_safety_amendment_v2.yaml",
            "sha256": "3987704d5884ce47d22644b033b2e4d5576314b920223ef0bdb030c7bbc220de",
        },
        "cloud_storage_policy": {
            "path": "studies/lineage/cross-lineage/config/parallax_cloud_storage_policy_v3.json",
            "sha256": "4e86827cdcd731b4be8ab77e57820764dfbd1e82412d92b6e6464b49d4da9a12",
        },
    }:
        raise LaunchError("P1b predecessor/amendment bindings changed")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    return spec


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise LaunchError(f"refusing to overwrite no-create receipt: {output}")
    spec = validate_spec(root, spec_path)
    with _lifecycle_profile():
        state = lifecycle._account_state()
        lifecycle._require_zero(state)
        s3_safety = lifecycle._require_s3_safety()
        role_compatibility = lifecycle._require_instance_role_prefix()
        lifecycle._require_prefix_never_used()
        user_data = lifecycle._with_rendered_user_data(root, spec_path)
        try:
            syntax = lifecycle._run(["bash", "-n", str(user_data)]).returncode == 0
            lifecycle._dry_run_instance(spec, user_data)
        finally:
            user_data.unlink(missing_ok=True)
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_PI0_ENDPOINT_ARTIFACT_P1B_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "probe": {"path": str(PROBE_PATH), "sha256": _sha256(root / PROBE_PATH)},
        "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(root / LAUNCHER_PATH)},
        "user_data": {
            "path": str(USER_DATA_PATH),
            "sha256": _sha256(root / USER_DATA_PATH),
            "rendered_bytes": len(
                _render_user_data(root, spec_path).encode("utf-8")
            ),
            "bash_syntax_green": syntax,
        },
        "s3_safety": s3_safety,
        "instance_role_prefix_compatibility": role_compatibility,
        "AWS_EC2_dry_run": "GREEN_DRY_RUN_OPERATION",
        "account_before": state,
        "mutation": {
            "AWS_instances_created": 0,
            "AWS_schedules_created": 0,
            "S3_objects_written": 0,
            "external_body_bytes_read": 0,
            "model_or_checkpoint_bodies_read": 0,
            "package_installs_or_imports": 0,
            "laptop_heavy_bytes": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
        },
        "paid_authorization": False,
        "claim_boundary": spec["claim_boundary"],
    }
    _atomic_json(output, packet)
    return packet


def _render_user_data(root: Path, spec_path: Path) -> str:
    with _lifecycle_profile():
        return lifecycle._render_user_data(root, spec_path)


def _validate_freeze(root: Path, spec_path: Path, freeze_path: Path) -> dict[str, Any]:
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    expected_authorization = {
        "paid_action": True,
        "AWS_CPU_create": True,
        "Vast_create": False,
        "H100": False,
        "exact_wheel_body_read": True,
        "exact_small_control_sidecar_body_read": True,
        "model_or_checkpoint_body_read": False,
        "dataset_read": False,
        "package_install_or_import": False,
        "simulator_start": False,
        "model_load": False,
        "training": False,
        "rollout": False,
        "confirmation_items_read": False,
        "automatic_retry": False,
    }
    if (
        freeze.get("status") != "FROZEN_ONE_SHOT_PI0_ARTIFACT_P1B_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization") != expected_authorization
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
    ):
        raise LaunchError("exact one-shot P1b AWS CPU freeze is absent")
    for label, expected_status in (
        ("no_create", "GREEN_PI0_ENDPOINT_ARTIFACT_P1B_NO_CREATE"),
        ("planted_tests", "GREEN"),
    ):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") != expected_status or packet.get("paid_authorization") not in {False, None}:
            raise LaunchError(f"bound {label} is not green and inert")
    for label, relative in (
        ("probe", PROBE_PATH),
        ("launcher", LAUNCHER_PATH),
        ("user_data", USER_DATA_PATH),
    ):
        if freeze.get("source", {}).get(label, {}).get("sha256") != _sha256(root / relative):
            raise LaunchError(f"freeze source binding changed: {label}")
    return freeze


def _download_versioned_small(
    key: str,
    output: Path,
    *,
    max_bytes: int,
    require_checksum: bool,
) -> dict[str, Any]:
    head_result = lifecycle._aws(
        "s3api",
        "head-object",
        "--bucket",
        BUCKET,
        "--key",
        key,
        "--checksum-mode",
        "ENABLED",
        "--output",
        "json",
        check=False,
    )
    if head_result.returncode != 0:
        error = head_result.stderr + head_result.stdout
        if any(token in error for token in ("Not Found", "404", "NoSuchKey")):
            head = None
        else:
            raise LaunchError(f"S3 HEAD failed unexpectedly: {error[-1000:]}")
    else:
        try:
            head = json.loads(head_result.stdout)
        except json.JSONDecodeError as exc:
            raise LaunchError("S3 HEAD returned malformed JSON") from exc
    if head is None:
        raise LaunchError(f"durable output is absent: {key}")
    size = head.get("ContentLength", 0)
    version_id = head.get("VersionId")
    if (
        not 0 < size <= max_bytes
        or head.get("ServerSideEncryption") != "AES256"
        or not isinstance(version_id, str)
        or not version_id
    ):
        raise LaunchError(f"durable output exceeds bounds or lacks immutable encryption proof: {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    lifecycle._aws(
        "s3api",
        "get-object",
        "--bucket",
        BUCKET,
        "--key",
        key,
        "--version-id",
        version_id,
        str(output),
    )
    if output.stat().st_size != size:
        raise LaunchError(f"version-pinned readback size mismatch: {key}")
    sha = _sha256(output)
    if require_checksum:
        encoded = base64.b64encode(bytes.fromhex(sha)).decode("ascii")
        if head.get("ChecksumSHA256") != encoded or head.get("Metadata", {}).get("sha256") != sha:
            raise LaunchError(f"version-pinned readback checksum mismatch: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": size,
        "sha256": sha,
        "checksum_verified": require_checksum,
        "server_side_encryption": "AES256",
    }


def _verify_outputs(output_dir: Path, spec_path: Path, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    durable = {
        "result": _download_versioned_small(
            f"{PREFIX}/result.json", output_dir / "result.json", max_bytes=8_000_000, require_checksum=True
        ),
        "checksums": _download_versioned_small(
            f"{PREFIX}/checksums.json",
            output_dir / "checksums.json",
            max_bytes=20_000,
            require_checksum=True,
        ),
        "status": _download_versioned_small(
            f"{PREFIX}/STATUS.json", output_dir / "STATUS.json", max_bytes=20_000, require_checksum=True
        ),
        "log": _download_versioned_small(
            f"{PREFIX}/job.log", output_dir / "job.log", max_bytes=2_000_000, require_checksum=False
        ),
    }
    checksums = json.loads((output_dir / "checksums.json").read_text(encoding="utf-8"))
    result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    status = json.loads((output_dir / "STATUS.json").read_text(encoding="utf-8"))
    expected = {
        "result": {
            "bytes": (output_dir / "result.json").stat().st_size,
            "sha256": _sha256(output_dir / "result.json"),
        },
        "spec": {"bytes": spec_path.stat().st_size, "sha256": _sha256(spec_path)},
        "probe": {
            "bytes": (root / PROBE_PATH).stat().st_size,
            "sha256": _sha256(root / PROBE_PATH),
        },
    }
    execution = result.get("execution", {})
    network = result.get("network", {})
    if checksums != {"schema_version": 1, **expected}:
        raise LaunchError("worker checksum manifest does not bind exact result/spec/probe")
    if (
        status.get("status") != "GREEN_P1B_ARTIFACT_INSPECTION_COMPLETE"
        or status.get("exit_code") != 0
        or status.get("body_count_accounting_complete") is not True
        or result.get("status") != "GREEN_P1B_ARTIFACT_INSPECTION_COMPLETE"
        or result.get("run_id") != RUN_ID
        or network.get("total_bytes", 3_500_001) > 3_500_000
        or network.get("python_distribution_wheel_bodies_read") != 1
        or network.get("small_control_JSON_bodies_read") != 4
        or network.get("small_control_safetensors_bodies_read") != 2
        or network.get("model_weight_or_checkpoint_bodies_read", 1) != 0
        or execution.get("package_installs", 1) != 0
        or execution.get("package_imports", 1) != 0
        or execution.get("wheel_disk_extractions", 1) != 0
        or execution.get("simulator_starts", 1) != 0
        or execution.get("model_loads", 1) != 0
        or execution.get("GPU_operations", 1) != 0
        or execution.get("rollouts", 1) != 0
        or execution.get("confirmation_items_read", 1) != 0
        or result.get("P2_licensed") is not False
        or result.get("science_claim") is not None
    ):
        raise LaunchError("AWS P1b worker did not return an exact green bounded result")
    return result, durable


def launch(root: Path, spec_path: Path, freeze_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise LaunchError(f"refusing to overwrite P1b output: {output_dir}")
    spec = validate_spec(root, spec_path)
    _validate_freeze(root, spec_path, freeze_path)
    with _lifecycle_profile():
        lifecycle._require_zero(lifecycle._account_state())
        s3_safety = lifecycle._require_s3_safety()
        role_compatibility = lifecycle._require_instance_role_prefix()
        lifecycle._require_prefix_never_used()
        output_dir.mkdir(parents=True)
        instance_id: str | None = None
        reaper_deadline: str | None = None
        started = time.monotonic()
        try:
            staged = lifecycle._stage_inputs(root, spec_path)
            user_data = lifecycle._with_rendered_user_data(root, spec_path)
            try:
                instance_id = lifecycle._create_instance(spec, user_data)
            finally:
                user_data.unlink(missing_ok=True)
            reaper_deadline = lifecycle._arm_reaper(
                instance_id, spec["compute"]["independent_reaper_minutes"]
            )
            release = lifecycle._put_release(instance_id, reaper_deadline)
            status = lifecycle._wait_status(instance_id)
            if status.get("status") != "GREEN_P1B_ARTIFACT_INSPECTION_COMPLETE":
                try:
                    _download_versioned_small(
                        f"{PREFIX}/STATUS.json",
                        output_dir / "STATUS.json",
                        max_bytes=20_000,
                        require_checksum=True,
                    )
                    _download_versioned_small(
                        f"{PREFIX}/job.log",
                        output_dir / "job.log",
                        max_bytes=2_000_000,
                        require_checksum=False,
                    )
                finally:
                    raise LaunchError(f"P1b worker returned terminal red status: {status}")
            result, durable = _verify_outputs(output_dir, spec_path, root)
            wheel = result["hf_libero_wheel"]
            control = result["robot_control"]
            packet = {
                "schema_version": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": "GREEN_PI0_ENDPOINT_ARTIFACT_P1B_DURABLE",
                "run_id": RUN_ID,
                "instance_id": instance_id,
                "provider": "aws_ec2_spot_CPU",
                "instance_type": spec["compute"]["instance_type"],
                "wall_seconds": time.monotonic() - started,
                "reaper_armed_before_release": True,
                "reaper_deadline_utc": reaper_deadline,
                "staged_inputs": staged,
                "release": release,
                "durable_outputs": durable,
                "s3_safety": s3_safety,
                "instance_role_prefix_compatibility": role_compatibility,
                "artifact_result_summary": {
                    "wheel_sha256": wheel["sha256"],
                    "wheel_member_count": wheel["member_count"],
                    "wheel_record_exact_coverage": wheel["record_exact_coverage"],
                    "runtime_task_order_proven": wheel["runtime_task_order_evidence"][
                        "all_four_runtime_suite_orders_proven"
                    ],
                    "bddl_counts_by_suite": wheel["bddl_counts_by_suite"],
                    "normalization_tensor_count": control["preprocessor_stats"]["tensor_count"],
                    "paired_normalization_stats_exactly_equal": control["paired_stats_exactly_equal"],
                    "unresolved_fields": result["unresolved_fields"],
                    "network_request_count": result["network"]["request_count"],
                    "network_total_bytes": result["network"]["total_bytes"],
                },
                "python_distribution_wheel_bodies_read": 1,
                "small_control_sidecar_bodies_read": 6,
                "model_weight_or_checkpoint_bodies_read": 0,
                "package_installs_or_imports": 0,
                "laptop_heavy_bytes": 0,
                "Vast_instances_created": 0,
                "Vast_volumes_created": 0,
                "GPU_operations": 0,
                "P2_licensed": False,
                "science_claim": None,
                "automatic_retry": False,
                "claim_boundary": spec["claim_boundary"],
            }
            _atomic_json(output_dir / "receipt.json", packet)
            return packet
        finally:
            lifecycle._terminate(instance_id)
            lifecycle._cleanup_schedule()
            terminal = lifecycle._account_state()
            lifecycle._require_zero(terminal)
            if output_dir.exists():
                _atomic_json(output_dir / "terminal-account.json", terminal)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    no = sub.add_parser("no-create")
    no.add_argument("--output", type=Path, required=True)
    go = sub.add_parser("launch")
    go.add_argument("--freeze", type=Path, required=True)
    go.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    spec_path = args.spec if args.spec.is_absolute() else root / args.spec
    if args.command == "no-create":
        output = args.output if args.output.is_absolute() else root / args.output
        packet = no_create(root, spec_path, output)
    else:
        freeze = args.freeze if args.freeze.is_absolute() else root / args.freeze
        output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
        packet = launch(root, spec_path, freeze, output)
    print(json.dumps(packet, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
