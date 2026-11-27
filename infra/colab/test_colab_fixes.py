"""Unit tests for Colab driver HTTP 503/502/504 fallback, binary SSH pull, and SSH idle-touch."""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time

import pytest

from infra.colab import cli
from infra.colab.driver import (
    ColabAuthError,
    ColabCommandError,
    ColabDriver,
    ColabQuotaError,
    ExecResult,
    _default_runner,
)
from infra.colab.session_server import (
    IDLE_TOUCH_PATH,
    build_ssh_idle_touch_cmd,
    session_ssh,
    session_up,
)


class _TextAndBinaryRunner:
    """Mock subprocess runner tracking `text=` kwargs and returning text or raw bytes."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, cmd, *, input_text=None, timeout=None, env=None, text=True):
        self.calls.append({"cmd": list(cmd), "input_text": input_text, "text": text})
        rc, out, err = self.responses.pop(0)
        return subprocess.CompletedProcess(list(cmd), rc, out, err)


class TestHttp503AndTransientAvailabilityClassification:
    @pytest.mark.parametrize(
        "err_msg",
        [
            "HTTP 503 Service Unavailable",
            "Error creating assignment: status code 503 Service Unavailable (oauth2 token refreshed, trace=940312)",
            "503: backend temporarily unavailable while checking credentials",
            "HTTP/1.1 502 Bad Gateway",
            "API returned 504 Gateway Timeout",
            "Service Unavailable: no G4 backend ready",
        ],
    )
    def test_503_502_504_on_new_raises_quota_error_not_auth_error(self, err_msg):
        runner = _TextAndBinaryRunner([(1, "", err_msg)])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabQuotaError):
            drv.new("s-503", accelerator="G4")

    def test_503_on_run_script_raises_quota_error(self, tmp_path):
        script = tmp_path / "job.py"
        script.write_text("print('hi')\n", encoding="utf-8")
        runner = _TextAndBinaryRunner([(1, "", "HTTP 503 Service Unavailable")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabQuotaError):
            drv.run_script(script, accelerator="G4", check=True)

    @pytest.mark.parametrize(
        "err_msg",
        [
            "HTTP 401 Unauthorized: invalid credentials",
            "HTTP 403 Forbidden: missing OAuth scope (elapsed 503ms)",
            "line 503: 401 Unauthorized",
            "token expired; login required",
        ],
    )
    def test_genuine_auth_errors_still_raise_auth_error(self, err_msg):
        runner = _TextAndBinaryRunner([(1, "", err_msg)])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabAuthError):
            drv.new("s-auth", accelerator="G4")

    def test_non_allocation_503_raises_command_error_not_auth_error(self):
        runner = _TextAndBinaryRunner([(1, "", "HTTP 503 Service Unavailable (trace_id=140399)")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabCommandError):
            drv.status("s1")

    def test_session_up_falls_back_g4_to_a100_to_l4_on_503_and_502(self, tmp_path):
        usage_out = (
            "Current balance: 2941.29 compute units\n"
            "Usage rate: 0.00/hr\n"
            "Active assignments: 0\n"
        )
        runner = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),                                        # usage()
                (1, "", "HTTP 503 Service Unavailable (oauth trace 4031)"), # new G4 -> ColabQuotaError
                (1, "", "HTTP 502 Bad Gateway"),                           # new A100 -> ColabQuotaError
                (0, "created kg-fb on L4\n", ""),                          # new L4 -> OK!
                (0, "CB_IDLE_WATCHDOG_ARMED pid=99 idle_min=20\n", ""),    # watchdog exec
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        rec = session_up(
            lambda _cfg: drv,
            "kg-fb",
            gpu="G4,A100,L4",
            idle_min=20,
            sessions_dir=tmp_path / "sessions",
            state_dir=tmp_path / "state",
        )
        assert rec["accelerator"] == "L4"
        assert rec["state"] == "ACTIVE"
        new_accels = [c["cmd"][c["cmd"].index("--gpu") + 1] for c in runner.calls if "--gpu" in c["cmd"]]
        assert new_accels == ["G4", "A100", "L4"]


class TestBinarySshPull:
    @staticmethod
    def _make_tar_gz_bytes() -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            payload = b"\x00\xff\xfe\x80\x81KEYGRAFT_BINARY_PAYLOAD\n"
            ti = tarfile.TarInfo(name="results/sample.bin")
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
        raw = buf.getvalue()
        # Sanity check: gzip stream genuinely fails UTF-8 decoding!
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8")
        return raw

    def test_ssh_cmd_binary_and_text_false_preserve_raw_tar_gz(self):
        raw_tar = self._make_tar_gz_bytes()
        runner = _TextAndBinaryRunner(
            [
                (0, raw_tar, b""),
                (0, raw_tar, b""),
                (0, raw_tar, b""),
                (0, "plain text ok\n", ""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)

        res_bin = drv.ssh_cmd("s1", ["tar", "-czf", "-", "/content/results"], binary=True)
        assert isinstance(res_bin.stdout, bytes)
        assert res_bin.stdout == raw_tar
        assert runner.calls[0]["text"] is False

        res_text_false = drv.ssh_cmd("s1", ["tar", "-czf", "-", "/content/results"], text=False)
        assert res_text_false.stdout == raw_tar
        assert runner.calls[1]["text"] is False

        pulled = drv.ssh_pull_bytes("s1", ["tar", "-czf", "-", "/content/results"])
        assert pulled == raw_tar
        with tarfile.open(fileobj=io.BytesIO(pulled), mode="r:gz") as tf:
            assert tf.extractfile("results/sample.bin").read() == b"\x00\xff\xfe\x80\x81KEYGRAFT_BINARY_PAYLOAD\n"

        # Default text=True remains backward-compatible and returns str
        res_default = drv.ssh_cmd("s1", ["echo", "ok"])
        assert isinstance(res_default.stdout, str)
        assert res_default.stdout == "plain text ok\n"

    def test_ssh_cmd_rejects_conflicting_binary_and_text_true(self):
        drv = ColabDriver(colab_bin="/fake/colab", runner=_TextAndBinaryRunner([]))
        with pytest.raises(ValueError, match="Conflicting arguments"):
            drv.ssh_cmd("s1", ["echo", "hi"], binary=True, text=True)

    def test_default_runner_handles_real_non_utf8_bytes_without_unicode_error(self):
        raw_tar = self._make_tar_gz_bytes()
        code = f"import sys; sys.stdout.buffer.write({raw_tar!r})"
        proc = _default_runner([sys.executable, "-c", code], text=False)
        assert proc.returncode == 0
        assert isinstance(proc.stdout, bytes)
        assert proc.stdout == raw_tar


class TestSshIdleTouchConstructionAndMetalBehavior:
    def test_build_ssh_idle_touch_cmd_for_bash_and_direct_commands(self):
        wrapped_bash = build_ssh_idle_touch_cmd(["bash", "-lc", "cat /content/STATUS"])
        assert wrapped_bash[0:2] == ["bash", "-lc"]
        assert f"touch {IDLE_TOUCH_PATH} >/dev/null 2>&1 || true; cat /content/STATUS" == wrapped_bash[2]

        wrapped_direct = build_ssh_idle_touch_cmd(["tar", "-czf", "-", "/content/my results"])
        assert wrapped_direct[0:2] == ["sh", "-c"]
        assert wrapped_direct[2].startswith(f"touch {IDLE_TOUCH_PATH} >/dev/null 2>&1 || true; exec ")
        assert "'/content/my results'" in wrapped_direct[2]

    def test_metal_execution_updates_touch_preserves_binary_stdout_and_exit_code(self, tmp_path):
        touch_file = tmp_path / ".cb_idle_touch"
        raw_bytes = b"\x1f\x8b\x08\x00\xff\xfe\x00RAW_TAR_STREAM\n"
        py_cmd = [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({raw_bytes!r})"]

        wrapped = build_ssh_idle_touch_cmd(py_cmd, touch_path=str(touch_file))
        proc = subprocess.run(wrapped, capture_output=True, text=False, check=False)
        assert proc.returncode == 0
        assert proc.stdout == raw_bytes
        assert proc.stderr == b""
        assert touch_file.is_file()

        # Verify touch updates mtime on subsequent calls
        old_mtime = time.time() - 120.0
        os.utime(touch_file, (old_mtime, old_mtime))
        proc2 = subprocess.run(wrapped, capture_output=True, text=False, check=False)
        assert proc2.returncode == 0
        assert touch_file.stat().st_mtime > old_mtime + 60.0

        # Missing parent dir must never corrupt stdout/stderr or fail command
        missing_touch = tmp_path / "does_not_exist" / ".cb_idle_touch"
        wrapped_missing = build_ssh_idle_touch_cmd(py_cmd, touch_path=str(missing_touch))
        proc3 = subprocess.run(wrapped_missing, capture_output=True, text=False, check=False)
        assert proc3.returncode == 0
        assert proc3.stdout == raw_bytes
        assert proc3.stderr == b""

        # Exit code must be preserved accurately
        wrapped_fail = build_ssh_idle_touch_cmd(["bash", "-c", "exit 42"], touch_path=str(touch_file))
        proc4 = subprocess.run(wrapped_fail, capture_output=True, text=True, check=False)
        assert proc4.returncode == 42

    def test_session_ssh_wraps_cmd_and_supports_binary_mode(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s1.json"
        (sessions_dir / "s1.json").write_text(
            json.dumps(
                {
                    "name": "s1",
                    "accelerator": "L4",
                    "idle_min": 20,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-11-27T00:00:00Z",
                    "last_activity_utc": "2026-11-27T00:00:00Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )

        raw_payload = b"\x1f\x8b\x08\x00\xff\xfe"
        runner = _TextAndBinaryRunner(
            [
                (0, "status ok\n", ""),
                (0, raw_payload, b""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)

        res1 = session_ssh(lambda _p: drv, "s1", ["nvidia-smi"], sessions_dir=sessions_dir)
        assert res1.returncode == 0
        assert res1.stdout == "status ok\n"
        assert runner.calls[0]["text"] is True
        assert any(IDLE_TOUCH_PATH in tok for tok in runner.calls[0]["cmd"])

        res2 = session_ssh(
            lambda _p: drv,
            "s1",
            ["tar", "-czf", "-", "/content/results"],
            sessions_dir=sessions_dir,
            binary=True,
        )
        assert res2.returncode == 0
        assert res2.stdout == raw_payload
        assert runner.calls[1]["text"] is False
        assert any(IDLE_TOUCH_PATH in tok for tok in runner.calls[1]["cmd"])

        updated = json.loads((sessions_dir / "s1.json").read_text(encoding="utf-8"))
        assert updated["last_activity_utc"] != "2026-11-27T00:00:00Z"

    def test_cli_session_ssh_binary_flag_parses_and_writes_raw_bytes(self, tmp_path, monkeypatch):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s2.json"
        (sessions_dir / "s2.json").write_text(
            json.dumps(
                {
                    "name": "s2",
                    "accelerator": "L4",
                    "idle_min": 20,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-11-27T00:00:00Z",
                    "last_activity_utc": "2026-11-27T00:00:00Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        raw_payload = b"\x1f\x8b\x08\x00\xff\xfeBIN"
        runner = _TextAndBinaryRunner([(0, raw_payload, b"")])
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)

        buf = io.BytesIO()

        class _FakeStdout:
            def __init__(self, bio):
                self.buffer = bio

            def write(self, s):
                raise AssertionError(f"Expected binary buffer write, got text write: {s!r}")

        monkeypatch.setattr(sys, "stdout", _FakeStdout(buf))
        rc = cli.main(
            ["session", "ssh", "s2", "--binary", "--", "tar", "-czf", "-", "/content/results"],
            driver_factory=lambda _c: drv,
            sessions_dir=sessions_dir,
        )
        assert rc == 0
        assert buf.getvalue() == raw_payload
