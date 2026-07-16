from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path

import pytest

from infra.vast.parallax.lifecycle_guardian import GuardianPolicy, run_guardian
from infra.vast.parallax.lifecycle_supervisor import LifecycleError


class Clock:
    def __init__(self):
        self.value = 0.0

    def monotonic(self) -> float:
        return self.value

    def wall(self) -> float:
        return 1000.0 + self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


def policy(tmp_path: Path, **overrides) -> GuardianPolicy:
    secret = tmp_path / "lifecycle.key"
    secret.write_text("scoped-lifecycle-key\n")
    secret.chmod(0o600)
    values = {
        "run_id": "test-run",
        "worker_label": "parallax-worker-test-run",
        "state_root": tmp_path / "state",
        "api_key_file": secret,
        "discovery_timeout_seconds": 30,
        "prearm_timeout_seconds": 30,
        "heartbeat_timeout_seconds": 5,
        "hard_runtime_seconds": 60,
        "poll_seconds": 1.0,
    }
    values.update(overrides)
    return GuardianPolicy(**values)


def test_guardian_stops_discovered_worker_if_supervisor_never_arms(tmp_path: Path):
    clock = Clock()
    actions = []

    def action(**kwargs):
        actions.append(kwargs)
        return {"status": "STOPPED"}

    packet = run_guardian(
        policy(tmp_path),
        list_instances=lambda _key: [{"id": 123, "label": "parallax-worker-test-run"}],
        action=action,
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["status"] == "STOPPED" and packet["reason"] == "prearm_timeout"
    assert actions == [{"instance_id": 123, "api_key": "scoped-lifecycle-key", "action": "stop"}]
    assert json.loads((policy(tmp_path).state_root / "guardian-receipt.json").read_text())["worker_id"] == 123
    registry = json.loads((policy(tmp_path).state_root / "launch-registry.json").read_text())
    assert registry["status"] == "STOPPED" and registry["run_id"] == "test-run"


def test_guardian_stops_on_stale_supervisor_heartbeat(tmp_path: Path):
    clock = Clock()
    current = policy(tmp_path)
    current.state_root.mkdir(parents=True)
    (current.state_root / "armed.marker").touch()
    heartbeat = current.state_root / "heartbeat.json"
    heartbeat.write_text("{}\n")
    os.utime(heartbeat, (0, 0))
    packet = run_guardian(
        current,
        list_instances=lambda _key: [{"id": 123, "label": current.worker_label}],
        action=lambda **_kwargs: {"status": "STOPPED"},
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["reason"] == "stale_supervisor_heartbeat"


def test_guardian_stops_after_arm_when_supervisor_heartbeat_never_appears(tmp_path: Path):
    clock = Clock()
    current = policy(tmp_path)
    current.state_root.mkdir(parents=True)
    armed = current.state_root / "armed.marker"
    armed.touch()
    os.utime(armed, (0, 0))
    packet = run_guardian(
        current,
        list_instances=lambda _key: [{"id": 123, "label": current.worker_label}],
        action=lambda **_kwargs: {"status": "STOPPED"},
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["reason"] == "missing_supervisor_heartbeat"


def test_guardian_races_supervisor_on_durable_normal_stop_intent(tmp_path: Path):
    clock = Clock()
    current = policy(tmp_path)
    current.state_root.mkdir(parents=True)
    (current.state_root / "armed.marker").touch()
    (current.state_root / "heartbeat.json").write_text("{}\n")
    (current.state_root / "worker-stop-intent.json").write_text(json.dumps({
        "schema_version": 1,
        "status": "DURABILITY_GREEN_STOP_PENDING",
        "run_id": current.run_id,
        "worker_id": 123,
    }))
    actions = []
    packet = run_guardian(
        current,
        list_instances=lambda _key: [{"id": 123, "label": current.worker_label}],
        action=lambda **kwargs: actions.append(kwargs) or {"status": "STOPPED"},
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["reason"] == "durability_green_stop_intent"
    assert actions[0]["action"] == "stop"


def test_guardian_never_relists_after_exact_worker_discovery(tmp_path: Path):
    clock = Clock()
    current = policy(tmp_path)
    current.state_root.mkdir(parents=True)
    (current.state_root / "worker-stop-intent.json").write_text(json.dumps({
        "status": "DURABILITY_GREEN_STOP_PENDING",
        "run_id": current.run_id,
        "worker_id": 123,
    }))
    calls = 0

    def list_once(_key):
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("guardian relisted a bound worker")
        return [{"id": 123, "label": current.worker_label}]

    packet = run_guardian(
        current,
        list_instances=list_once,
        action=lambda **_kwargs: {"status": "STOPPED"},
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["reason"] == "durability_green_stop_intent" and calls == 1


def test_guardian_retries_transient_429_before_discovery(tmp_path: Path):
    clock = Clock()
    current = policy(tmp_path)
    calls = 0

    def transient(_key):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError("https://vast.invalid", 429, "limited", {}, None)
        return [{"id": 123, "label": current.worker_label}]

    packet = run_guardian(
        current,
        list_instances=transient,
        action=lambda **_kwargs: {"status": "STOPPED"},
        monotonic=clock.monotonic,
        wall_time=clock.wall,
        sleep=clock.sleep,
    )
    assert packet["reason"] == "prearm_timeout" and calls == 2


def test_guardian_rejects_duplicate_run_labels(tmp_path: Path):
    current = policy(tmp_path)
    with pytest.raises(LifecycleError, match="duplicate"):
        run_guardian(
            current,
            list_instances=lambda _key: [
                {"id": 1, "label": current.worker_label},
                {"id": 2, "label": current.worker_label},
            ],
        )
