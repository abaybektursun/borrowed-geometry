"""Tests for config.py (strict accelerator validation, VRAM/CU auto-selection) and driver.py."""
from __future__ import annotations

import pathlib
import subprocess

import pytest

from infra.colab.config import (
    ACCELERATORS,
    estimate_cu,
    ranked_by_vram_per_cu,
    select_accelerators,
    should_use_high_mem,
    validate_accelerator,
    validate_accelerator_list,
)
from infra.colab.driver import (
    ColabAuthError,
    ColabCommandError,
    ColabDriver,
    ColabQuotaError,
    parse_sessions_output,
    parse_usage_output,
)


class _FakeRunner:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[list[str]] = []
        self.inputs: list[str | None] = []

    def __call__(self, cmd, *, input_text=None, timeout=None, env=None):
        self.calls.append(list(cmd))
        self.inputs.append(input_text)
        rc, out, err = self.responses.pop(0)
        return subprocess.CompletedProcess(list(cmd), rc, out, err)


class TestStrictAcceleratorValidator:
    """Registered failing inputs proving unrecognized GPUs are rejected before invoking `colab`."""

    @pytest.mark.parametrize("bad", ["A100-80GB", "H200", "V100", "RTX4090", "t5", "", "   ", "GPU"])
    def test_rejects_unrecognized_accelerator_loudly(self, bad):
        with pytest.raises(ValueError, match="Unsupported|Empty"):
            validate_accelerator(bad)

    @pytest.mark.parametrize("good", ["G4", "a100", "L4", "H100", "t4", "v5e1", "V6E1", "cpu"])
    def test_accepts_verified_colab_accelerators(self, good):
        spec = validate_accelerator(good)
        assert spec.name == good.upper()

    def test_validate_list_rejects_any_bad_member(self):
        with pytest.raises(ValueError, match="A100-80GB"):
            validate_accelerator_list("G4,A100-80GB")

    def test_vram_per_cu_ranking_and_selection(self):
        ranked = [s.name for s in ranked_by_vram_per_cu()]
        assert ranked[-1] == "CPU"
        assert ranked[0] == "T4"
        assert ACCELERATORS["A100"].vram_per_cu > ACCELERATORS["G4"].vram_per_cu > ACCELERATORS["H100"].vram_per_cu

        assert select_accelerators(min_vram_gb=80) == ["G4", "A100", "H100"]
        assert select_accelerators(tier="best-vram") == ["G4", "A100", "H100"]
        assert select_accelerators(min_vram_gb=48) == ["A100", "G4", "H100"]
        assert select_accelerators(min_vram_gb=20) == ["L4", "A100", "G4"]
        assert select_accelerators(min_vram_gb=12) == ["L4", "T4", "A100"]
        assert select_accelerators(tier="fastest") == ["H100", "G4", "A100"]
        assert select_accelerators(min_vram_gb=0) == ["CPU"]

    def test_select_rejects_impossible_vram_and_unknown_tier(self):
        with pytest.raises(ValueError, match="exceeds maximum"):
            select_accelerators(min_vram_gb=128)
        with pytest.raises(ValueError, match="min_vram_gb must be >= 0"):
            select_accelerators(min_vram_gb=-1)
        with pytest.raises(ValueError, match="Unknown tier"):
            select_accelerators(tier="mega-gpu")

    def test_high_mem_default_for_a100_80gb(self):
        assert should_use_high_mem("A100", None) is True
        assert should_use_high_mem("A100", False) is False
        assert should_use_high_mem("T4", True) is True
        assert should_use_high_mem("CPU", True) is True

    @pytest.mark.parametrize("accel", ["G4", "H100", "L4", "V5E1", "V6E1"])
    def test_single_shape_accelerators_never_pass_high_mem(self, accel, tmp_path):
        """Regression: G4/H100/L4/V5E1/V6E1 reject shape=hm (HTTP 400); never pass --high-mem."""
        assert ACCELERATORS[accel].supports_high_mem is False
        assert ACCELERATORS[accel].high_mem_default is False
        assert should_use_high_mem(accel, None) is False
        assert should_use_high_mem(accel, True) is False
        assert should_use_high_mem(accel, False) is False

        runner = _FakeRunner([(0, "created\n", ""), (0, "ran\n", "")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        drv.new("s-hm-guard", accelerator=accel, high_mem=True)
        assert "--high-mem" not in runner.calls[0]

        script = tmp_path / "job.py"
        script.write_text("print(1)\n", encoding="utf-8")
        drv.run_script(script, accelerator=accel, high_mem=True)
        assert "--high-mem" not in runner.calls[1]

    def test_estimate_cu_rejects_non_positive_hours(self):
        with pytest.raises(ValueError, match="hours must be > 0"):
            estimate_cu("A100", 0.0)


class TestDriverParsingAndIsolation:
    def test_parse_usage_valid_and_invalid(self):
        text = (
            "Current balance: 3054.77 compute units\n"
            "Usage rate: 7.00/hr\n"
            "Active assignments: 1\n"
        )
        u = parse_usage_output(text)
        assert u.balance == 3054.77
        assert u.usage_rate == 7.0
        assert u.active_assignments == 1

        with pytest.raises(ValueError, match="Could not parse"):
            parse_usage_output("garbage output")

    def test_parse_sessions_detects_tracked_and_orphans(self):
        assert parse_sessions_output("[colab] No active sessions found on server.\n") == []

        sample = (
            "╭────────────┬─────────────┬──────────┬─────────╮\n"
            "│ Session    │ Accelerator │ Shape    │ Status  │\n"
            "├────────────┼─────────────┼──────────┼─────────┤\n"
            "│ cb-job-1   │ A100        │ HIGHMEM  │ RUNNING │\n"
            "│ [?] m-s-9z │ G4          │ STANDARD │ RUNNING │\n"
            "╰────────────┴─────────────┴──────────┴─────────╯\n"
        )
        rows = parse_sessions_output(sample)
        assert len(rows) == 2
        assert rows[0].name == "cb-job-1" and rows[0].accelerator == "A100" and not rows[0].is_orphan
        assert rows[1].name == "m-s-9z" and rows[1].accelerator == "G4" and rows[1].is_orphan

    def test_driver_passes_isolated_config_before_subcommand(self, tmp_path):
        cfg = tmp_path / "state" / "job1.json"
        runner = _FakeRunner([(0, "created\n", "")])
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg, runner=runner)
        drv.new("job1", accelerator="A100")
        assert runner.calls[0] == [
            "/fake/colab",
            "--config",
            str(cfg),
            "new",
            "-s",
            "job1",
            "--gpu",
            "A100",
            "--high-mem",
        ]

    def test_driver_rejects_invalid_gpu_without_invoking_subprocess(self):
        runner = _FakeRunner([])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ValueError, match="silently falls back to A100"):
            drv.new("job1", accelerator="A100-80GB")
        assert runner.calls == []

    def test_driver_classifies_quota_and_auth_and_redacts_env_secrets(self):
        runner = _FakeRunner([
            (1, "", "HTTP 400 Bad Request: quota exceeded for G4"),
            (1, "", "HTTP 401 Unauthorized: invalid credentials"),
            (1, "", "failed with hf_SuperSecretToken123456"),
        ])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabQuotaError):
            drv.new("s1", accelerator="G4")
        with pytest.raises(ColabAuthError):
            drv.usage()
        with pytest.raises(ColabCommandError) as exc_info:
            drv.exec_code("s1", "print(1)", env={"HF_TOKEN": "hf_SuperSecretToken123456"}, check=True)
        msg = str(exc_info.value)
        assert "hf_SuperSecretToken123456" not in msg
        assert "HF_TOKEN=[REDACTED]" in msg
