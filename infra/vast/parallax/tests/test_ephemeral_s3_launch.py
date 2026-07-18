from __future__ import annotations

from unittest.mock import patch

import pytest

from infra.vast.parallax.ephemeral_s3_launch import (
    EphemeralLaunchError,
    _create_arguments,
    _require_guardian_live,
    _require_worker_can_still_publish,
    _terminal_worker_cleanup,
    _worker_start_command,
    select_cheapest_offer,
)


def _offer_contract():
    return {
        "disk_gb": 16,
        "minimum_reliability": 0.98,
        "minimum_inet_down_mbps": 100,
        "minimum_cuda": 12,
        "price_ceiling_dph": 0.2,
    }


def test_offer_selection_filters_h100_and_takes_literal_cheapest_non_h100():
    rows = [
        {"id": 1, "gpu_name": "H100 NVL", "dph_total": 0.01, "reliability": 0.999},
        {"id": 2, "gpu_name": "RTX 4090", "dph_total": 0.12, "reliability": 0.99},
        {"id": 3, "gpu_name": "RTX 3090", "dph_total": 0.08, "reliability": 0.99},
    ]
    with patch("infra.vast.parallax.ephemeral_s3_launch._vast", return_value=rows):
        packet = select_cheapest_offer(role="worker", contract=_offer_contract())
    assert packet["selected"]["id"] == 3
    assert packet["candidate_count"] == 2


def test_offer_selection_fails_closed_above_price_ceiling():
    with patch(
        "infra.vast.parallax.ephemeral_s3_launch._vast",
        return_value=[{"id": 3, "gpu_name": "RTX 3090", "dph_total": 0.21, "reliability": 0.99}],
    ):
        with pytest.raises(EphemeralLaunchError, match="price ceiling"):
            select_cheapest_offer(role="worker", contract=_offer_contract())


def test_worker_offer_excludes_the_guardian_machine():
    rows = [
        {"id": 2, "machine_id": 10, "gpu_name": "RTX 4090", "dph_total": 0.05, "reliability": 0.99},
        {"id": 3, "machine_id": 11, "gpu_name": "RTX 3090", "dph_total": 0.08, "reliability": 0.99},
    ]
    with patch("infra.vast.parallax.ephemeral_s3_launch._vast", return_value=rows):
        packet = select_cheapest_offer(
            role="worker", contract=_offer_contract(), excluded_machine_ids={10}
        )
    assert packet["selected"]["id"] == 3
    assert packet["excluded_machine_ids"] == [10]


def test_worker_create_arguments_have_no_volume_and_arm_provider_destroy():
    spec = {
        "worker": {
            "disk_gb": 32,
            "hard_destroy_seconds": 300,
            "template_hash": "template-hash",
            "image": "private/image@sha256:digest",
        }
    }
    with patch(
        "infra.vast.parallax.ephemeral_s3_launch._ephemeral_worker_registry_login",
        return_value="-u AWS -p token registry",
    ):
        arguments = _create_arguments(role="worker", spec=spec, run_id="rehearsal-run")
    rendered = " ".join(arguments)
    assert "--onstart-cmd" in arguments
    assert "--link-volume" not in arguments
    assert "--create-volume" not in arguments
    assert "--template_hash template-hash" in rendered
    assert "private/image@sha256:digest" in rendered


def test_stock_transport_worker_has_no_registry_or_managed_template():
    spec = {
        "worker": {
            "launch_mode": "stock_direct_ssh",
            "disk_gb": 10,
            "hard_destroy_seconds": 300,
            "image": "vastai/base-image@sha256:stock",
        }
    }
    with patch(
        "infra.vast.parallax.ephemeral_s3_launch._ephemeral_worker_registry_login"
    ) as registry:
        arguments = _create_arguments(role="worker", spec=spec, run_id="transport-run")
    assert "--ssh" in arguments and "--direct" in arguments
    assert "--template_hash" not in arguments
    assert "--login" not in arguments
    registry.assert_not_called()


def test_controller_fails_worker_bootstrap_if_guardian_disappears():
    with patch("infra.vast.parallax.ephemeral_s3_launch._show_instance", return_value=None):
        with pytest.raises(EphemeralLaunchError, match="guardian is not live"):
            _require_guardian_live(11)


def test_controller_does_not_wait_for_s3_after_guardian_stops_worker():
    with patch(
        "infra.vast.parallax.ephemeral_s3_launch._show_instance",
        return_value={"actual_status": "running", "intended_status": "stopped"},
    ):
        with pytest.raises(EphemeralLaunchError, match="terminal before S3"):
            _require_worker_can_still_publish(22)


def test_worker_start_creates_runtime_directory_before_shell_redirection():
    command = _worker_start_command()
    assert command.index("mkdir -p /workspace/parallax") < command.index(">/workspace/parallax/worker.log")
    assert "kill -0 $worker_pid" in command


def test_released_nondurable_worker_is_stopped_and_never_destroyed():
    row = {"actual_status": "running", "intended_status": "running"}
    with patch("infra.vast.parallax.ephemeral_s3_launch._show_instance", return_value=row), patch(
        "infra.vast.parallax.ephemeral_s3_launch._vast"
    ) as vast:
        packet = _terminal_worker_cleanup(22, job_released=True, s3_durable=False)
    assert packet["action"] == "stop_preserve"
    vast.assert_called_once_with("stop", "instance", "22", check=False)


def test_pre_release_or_durable_worker_is_destroyed():
    row = {"actual_status": "running", "intended_status": "running"}
    with patch("infra.vast.parallax.ephemeral_s3_launch._show_instance", return_value=row), patch(
        "infra.vast.parallax.ephemeral_s3_launch._vast"
    ) as vast:
        first = _terminal_worker_cleanup(22, job_released=False, s3_durable=False)
        second = _terminal_worker_cleanup(23, job_released=True, s3_durable=True)
    assert first["action"] == second["action"] == "destroy"
    assert vast.call_count == 2
