"""Unit tests for infra/preflight_gpu.py, infra/remote_worker.py, and infra/vast/provision.py."""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest

from infra import preflight_gpu, remote_worker
from infra.vast import provision


class TestPreflightGpu:
    def test_local_check_cli_emits_valid_json_and_enforces_blas_env(self, tmp_path):
        report_file = tmp_path / "preflight_report.json"
        proc = subprocess.run(
            [
                sys.executable,
                "infra/preflight_gpu.py",
                "--local-check",
                "--work-dir",
                str(tmp_path),
                "--min-disk-gb",
                "0.01",
                "--bench-hf-url",
                "https://example.invalid/never-fetched.bin",
                "--min-mbps",
                "9999",
                "--report",
                str(report_file),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        data = json.loads(proc.stdout)
        assert data["ok"] is True
        assert data["mode"] == "local_check"
        assert data["env_enforced"] == {
            "OPENBLAS_NUM_THREADS": "8",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
        }
        assert data["checks"]["disk"]["ok"] is True
        assert data["checks"]["hf_ingress"]["skipped"] is True
        assert "hf_xet" in data["checks"]["hf_accelerators"]
        assert "hf_transfer" in data["checks"]["hf_accelerators"]
        assert report_file.is_file()
        assert json.loads(report_file.read_text(encoding="utf-8"))["ok"] is True

    def test_disk_gate_and_dryrun_cmd_pass_and_fail_loudly(self, tmp_path):
        # Disk threshold too large -> fails loudly
        rc_disk = preflight_gpu.main(
            [
                "--local-check",
                "--work-dir",
                str(tmp_path),
                "--min-disk-gb",
                "99999999",
                "--json",
            ]
        )
        assert rc_disk == 1

        # Dryrun hook sees enforced OPENBLAS_NUM_THREADS=6 and passes
        ok_rep = preflight_gpu.run_preflight(
            blas_threads=6,
            work_dir=tmp_path,
            local_check=True,
            skip_transformers=True,
            dryrun_cmd='python3 -c "import os, sys; assert os.environ[\'OPENBLAS_NUM_THREADS\'] == \'6\'; print(\'SYNTH_OK\')"',
        )
        assert ok_rep["ok"] is True
        assert ok_rep["checks"]["dryrun"]["returncode"] == 0
        assert "SYNTH_OK" in ok_rep["checks"]["dryrun"]["stdout_tail"]

        # Failing dryrun hook fails overall preflight with non-zero exit
        bad_rep = preflight_gpu.run_preflight(
            work_dir=tmp_path,
            local_check=True,
            skip_transformers=True,
            dryrun_cmd="echo BOOM >&2; exit 7",
        )
        assert bad_rep["ok"] is False
        assert bad_rep["checks"]["dryrun"]["returncode"] == 7
        assert "BOOM" in bad_rep["checks"]["dryrun"]["stderr_tail"]

    def test_transformers_torchvision_abi_error_and_auto_fix(self):
        calls = {"probe": 0, "uninstall": 0}

        def fake_probe(_env):
            calls["probe"] += 1
            if calls["probe"] == 1:
                return subprocess.CompletedProcess(
                    ["python3"],
                    1,
                    "",
                    "RuntimeError: operator torchvision::nms does not exist",
                )
            return subprocess.CompletedProcess(["python3"], 0, "5.24.1\n", "")

        def fake_uninstall(_env):
            calls["uninstall"] += 1
            return subprocess.CompletedProcess(["pip"], 0, "Successfully uninstalled torchvision\n", "")

        # Without --fix-torchvision: fails and flags ABI error
        fail_res = preflight_gpu.check_transformers(
            fix_torchvision=False,
            probe_fn=lambda _env: subprocess.CompletedProcess(
                ["python3"], 1, "", "RuntimeError: operator torchvision::nms does not exist"
            ),
            uninstall_fn=fake_uninstall,
        )
        assert fail_res["ok"] is False
        assert fail_res["abi_error_detected"] is True
        assert fail_res["fix_attempted"] is False
        assert calls["uninstall"] == 0

        # With --fix-torchvision: uninstalls & re-verifies cleanly
        fixed_res = preflight_gpu.check_transformers(
            fix_torchvision=True,
            probe_fn=fake_probe,
            uninstall_fn=fake_uninstall,
        )
        assert fixed_res["ok"] is True
        assert fixed_res["abi_error_detected"] is True
        assert fixed_res["fix_attempted"] is True
        assert fixed_res["fix_succeeded"] is True
        assert fixed_res["version"] == "5.24.1"
        assert calls == {"probe": 2, "uninstall": 1}

    def test_torch_version_and_vram_checks_with_mock_cuda(self, monkeypatch):
        fake_torch = types.ModuleType("torch")
        fake_torch.__version__ = "2.5.1+cu124"
        fake_torch.version = types.SimpleNamespace(cuda="12.4")

        class _FakeProps:
            name = "NVIDIA L4"
            total_memory = int(24.0 * (1024**3))
            major = 8
            minor = 9

        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _idx: _FakeProps(),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        # Warns on torch 2.5.1 < 2.6.0, passes VRAM 24 >= 20
        r_warn = preflight_gpu.check_torch_and_cuda(min_vram_gb=20.0, min_torch="2.6.0", strict_torch=False)
        assert r_warn["ok"] is True
        assert r_warn["torch_version_ok"] is False
        assert r_warn["primary_gpu_name"] == "NVIDIA L4"
        assert r_warn["primary_vram_gb"] == 24.0
        assert any("older than recommended" in w for w in r_warn["warnings"])

        # Strict torch gate fails on 2.5.1 < 2.6.0
        r_strict = preflight_gpu.check_torch_and_cuda(min_vram_gb=20.0, min_torch="2.6.0", strict_torch=True)
        assert r_strict["ok"] is False

        # VRAM gate fails when requiring 80 GB on a 24 GB GPU
        r_vram = preflight_gpu.check_torch_and_cuda(min_vram_gb=80.0, min_torch="2.5.0")
        assert r_vram["ok"] is False
        assert "VRAM" in r_vram["error"]

    def test_hf_ingress_benchmark_mocked(self):
        payload = b"A" * (2 * 1024 * 1024)  # 2 MB

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        captured_headers = {}

        def fake_urlopen(req, timeout=60.0):
            captured_headers.update(dict(req.header_items()))
            return _FakeResp(payload)

        ok_res = preflight_gpu.benchmark_hf_ingress(
            "https://huggingface.co/example/model.safetensors",
            target_mb=2.0,
            min_mbps=1.0,
            urlopen_fn=fake_urlopen,
        )
        assert ok_res["ok"] is True
        assert ok_res["bytes_read"] == len(payload)
        assert ok_res["mbps"] >= 1.0
        assert captured_headers.get("Range") == f"bytes=0-{len(payload) - 1}"

        slow_res = preflight_gpu.benchmark_hf_ingress(
            "https://huggingface.co/example/model.safetensors",
            target_mb=2.0,
            min_mbps=1e12,
            urlopen_fn=fake_urlopen,
        )
        assert slow_res["ok"] is False
        assert "Slow ingress" in slow_res["error"]


class TestRemoteWorker:
    def test_two_step_success_updates_keepalive_env_progress_and_all_done(self, tmp_path):
        state_dir = tmp_path / "state"
        touch_file = tmp_path / ".cb_idle_touch"
        env_out = tmp_path / "env_dump.json"

        cmd1 = (
            f"python3 -c \"import json, os, time; "
            f"open({str(env_out)!r}, 'w').write(json.dumps({{"
            f"'PYTHONUNBUFFERED': os.environ.get('PYTHONUNBUFFERED'), "
            f"'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'), "
            f"'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'), "
            f"'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS')"
            f"}})); time.sleep(0.25); print('STEP1_OK')\""
        )
        cmd2 = "python3 -c \"import time; time.sleep(0.25); print('STEP2_OK')\""

        rc = remote_worker.main(
            [
                "--state-dir",
                str(state_dir),
                "--touch-path",
                str(touch_file),
                "--touch-interval",
                "0.1",
                "--step-name",
                "env_check",
                "--cmd",
                cmd1,
                "--step-name",
                "sleep_step",
                "--cmd",
                cmd2,
            ]
        )
        assert rc == 0
        assert touch_file.is_file()

        dumped_env = json.loads(env_out.read_text(encoding="utf-8"))
        assert dumped_env == {
            "PYTHONUNBUFFERED": "1",
            "OPENBLAS_NUM_THREADS": "8",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
        }

        prog = json.loads((state_dir / "progress.json").read_text(encoding="utf-8"))
        assert prog["status"] == "ALL_DONE"
        assert prog["exit_code"] == 0
        assert prog["current_step"] is None
        assert prog["completed_steps"] == ["env_check", "sleep_step"]
        assert prog["failed_step"] is None
        assert prog["step_timings_sec"]["env_check"] >= 0.2
        assert prog["step_timings_sec"]["sleep_step"] >= 0.2
        assert prog["touch_count"] >= 3
        assert prog["utc_started"] and prog["utc_updated"] and prog["utc_finished"]
        assert (state_dir / "ALL_DONE").is_file()
        assert not (state_dir / "FAILED").exists()

    def test_failure_propagation_stops_sequence_and_writes_failed_sentinel(self, tmp_path):
        state_dir = tmp_path / "state_fail"
        marker_step3 = tmp_path / "step3_should_not_exist"
        # Also verify missing touch parent dir (like /content on Vast/AWS) is silently ignored!
        missing_touch = tmp_path / "no_content_dir" / ".cb_idle_touch"

        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "steps": [
                        {"name": "s1", "cmd": "echo first"},
                        {"name": "s2_boom", "cmd": "exit 42"},
                        {"name": "s3_never", "cmd": f"touch {marker_step3}"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        rc = remote_worker.main(
            [
                "--manifest",
                str(manifest),
                "--state-dir",
                str(state_dir),
                "--touch-path",
                str(missing_touch),
                "--touch-interval",
                "0.1",
            ]
        )
        assert rc == 42
        assert not marker_step3.exists()
        assert not missing_touch.exists()

        prog = json.loads((state_dir / "progress.json").read_text(encoding="utf-8"))
        assert prog["status"] == "FAILED"
        assert prog["failed_step"] == "s2_boom"
        assert prog["exit_code"] == 42
        assert prog["completed_steps"] == ["s1"]
        assert prog["step_exit_codes"] == {"s1": 0, "s2_boom": 42}
        assert (state_dir / "FAILED").is_file()
        assert "exit_code=42" in (state_dir / "FAILED").read_text(encoding="utf-8")
        assert not (state_dir / "ALL_DONE").exists()


class TestVastProvisionDryRun:
    @pytest.mark.parametrize("preset", ["a100_80g", "h100_80g", "h200"])
    def test_dry_run_builds_hard_filters_and_bootstrap_without_calling_vast_api(
        self, preset, monkeypatch, capsys
    ):
        def _forbid_subprocess(*args, **kwargs):
            raise AssertionError(f"Dry-run must NEVER invoke subprocess/vastai: {args}")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

        rc = provision.main(
            [
                "--mode",
                "launch",
                "--preset",
                preset,
                "--offer-id",
                "999999",
                "--dryrun-cmd",
                "python3 -m studies.keygraft.run_v4_exp12 --dryrun-synthetic --device cuda --dtype bfloat16",
                "--cmd",
                "python3 -m studies.keygraft.run_v4_exp12 --out results/out",
                "--dry-run",
                "--json",
            ]
        )
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["dry_run"] is True
        assert plan["preset"] == preset
        assert plan["disk_gb"] == 180
        assert plan["image"] == provision.DEFAULT_IMAGE
        assert "2.6." in plan["image"]

        q = plan["query"]
        for required_term in (
            "verified=True",
            "rentable=True",
            "inet_down>=2000",
            "disk_space>=180",
            "reliability>=0.98",
        ):
            assert required_term in q

        boot = plan["bootstrap_cmd"]
        idx_pre = boot.index("infra/preflight_gpu.py")
        idx_wrk = boot.index("infra/remote_worker.py")
        assert idx_pre < idx_wrk
        assert "{ python3 -c 'import hf_transfer' >/dev/null 2>&1 || python3 -m pip install -q hf_transfer; }" in boot
        assert "OPENBLAS_NUM_THREADS=8" in boot
        assert "HF_HUB_ENABLE_HF_TRANSFER=1" in boot
        assert "--fix-torchvision" in boot
        assert "--dryrun-synthetic --device cuda --dtype bfloat16" in boot

        assert plan["create_cmd"][0:4] == ["vastai", "create", "instance", "999999"]
        assert "--disk" in plan["create_cmd"] and "180" in plan["create_cmd"]

    def test_rejects_pytorch_2_5_image_by_default(self):
        with pytest.raises(ValueError, match="PyTorch < 2.6"):
            provision.validate_image_tag("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel")
        assert (
            provision.validate_image_tag(
                "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel", allow_old_image=True
            )
            == "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"
        )

    def test_cli_dry_run_subprocess_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, "infra/vast/provision.py", "--preset", "a100_80g", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["dry_run"] is True
        assert "verified=True rentable=True inet_down>=2000 disk_space>=180 reliability>=0.98" in data["query"]
