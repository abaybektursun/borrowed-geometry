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
from infra.colab import remote_runner  # noqa: F401
from infra import remote_worker
from infra.colab.driver import (
    ColabAuthError,
    ColabCommandError,
    ColabDriver,
    ColabQuotaError,
    ColabTimeoutError,
    ExecResult,
    _default_runner,
)
from infra.colab.session_server import (
    DEFAULT_SSH_TIMEOUT_S,
    IDLE_TOUCH_PATH,
    _watchdog_bootstrap_code,
    build_ssh_idle_touch_cmd,
    session_exec,
    session_keepalive,
    session_ssh,
    session_up,
)


class _TextAndBinaryRunner:
    """Mock subprocess runner tracking `text=`, `timeout=`, and `env=` kwargs."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, cmd, *, input_text=None, timeout=None, env=None, text=True):
        self.calls.append(
            {
                "cmd": list(cmd),
                "input_text": input_text,
                "timeout": timeout,
                "env": env,
                "text": text,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        rc, out, err = item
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
        empty_sessions = "[colab] No active sessions found on server.\n"
        runner = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),                                        # usage()
                (0, empty_sessions, ""),                                   # before snapshot (G4)
                (1, "", "HTTP 503 Service Unavailable (oauth trace 4031)"), # new G4 -> ColabQuotaError
                (0, empty_sessions, ""),                                   # post-503 reconcile (G4)
                (0, empty_sessions, ""),                                   # before snapshot (A100)
                (1, "", "HTTP 502 Bad Gateway"),                           # new A100 -> ColabQuotaError
                (0, empty_sessions, ""),                                   # post-502 reconcile (A100)
                (0, empty_sessions, ""),                                   # before snapshot (L4)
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


class TestHttp412FastFallbackAndOrphanPrevention:
    def test_412_precondition_failed_raises_quota_error(self):
        runner = _TextAndBinaryRunner([(1, "", "HTTP 412 Precondition Failed")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabQuotaError):
            drv.new("s-412", accelerator="L4")

    def test_session_up_multi_candidate_sets_fast_fail_retries_for_scarce_and_bounded_for_l4(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
        monkeypatch.delenv("COLAB_CLI_RETRY_BACKOFF", raising=False)
        usage_out = (
            "Current balance: 1527.06 compute units\n"
            "Usage rate: 0.00/hr\n"
            "Active assignments: 0\n"
        )
        empty_sessions = "[colab] No active sessions found on server.\n"
        runner = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),
                (0, empty_sessions, ""),
                (1, "", "HTTP 503 Service Unavailable"),
                (0, empty_sessions, ""),
                (0, empty_sessions, ""),
                (0, "created s-fast on L4\n", ""),
                (0, "CB_IDLE_WATCHDOG_ARMED pid=77 idle_min=30\n", ""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        rec = session_up(
            lambda _cfg: drv,
            "s-fast",
            gpu="G4,L4",
            idle_min=30,
            sessions_dir=tmp_path / "sessions",
            state_dir=tmp_path / "state",
        )
        assert rec["accelerator"] == "L4"
        assert "last_kernel_activity_utc" in rec
        new_calls = [c for c in runner.calls if "new" in c["cmd"]]
        assert len(new_calls) == 2
        # Scarce G4 fast-fails in multi-GPU fallback (0 retries); L4 gets 1 bounded retry; backoff >= 10s.
        assert new_calls[0]["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
        assert new_calls[1]["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "1"
        assert all(float(c["env"]["COLAB_CLI_RETRY_BACKOFF"]) >= 10.0 for c in new_calls)

    def test_session_up_cleans_up_on_assign_timeout_or_watchdog_failure(self, tmp_path):
        usage_out = (
            "Current balance: 1527.06 compute units\n"
            "Usage rate: 0.00/hr\n"
            "Active assignments: 0\n"
        )
        empty_sessions = "[colab] No active sessions found on server.\n"
        # Case 1: driver.new() times out and reconciliation finds no new VM -> best-effort stop before re-raising
        runner1 = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),
                (0, empty_sessions, ""),
                subprocess.TimeoutExpired(["colab", "new"], 300.0),
                (0, empty_sessions, ""),
                (0, "[colab] Session terminated.\n", ""),
            ]
        )
        drv1 = ColabDriver(colab_bin="/fake/colab", runner=runner1)
        with pytest.raises(ColabTimeoutError):
            session_up(
                lambda _cfg: drv1,
                "s-timeout",
                gpu="L4",
                idle_min=30,
                sessions_dir=tmp_path / "sessions",
                state_dir=tmp_path / "state",
            )
        assert any("stop" in c["cmd"] and "s-timeout" in c["cmd"] for c in runner1.calls)

        # Case 2: watchdog exec fails AND stop fails -> original error is preserved, not masked
        runner2 = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),
                (0, empty_sessions, ""),
                (0, "created s-wd\n", ""),
                subprocess.TimeoutExpired(["colab", "exec"], 120.0),
                (1, "", "stop failed"),
            ]
        )
        drv2 = ColabDriver(colab_bin="/fake/colab", runner=runner2)
        with pytest.raises(ColabTimeoutError):
            session_up(
                lambda _cfg: drv2,
                "s-wd",
                gpu="L4",
                idle_min=30,
                sessions_dir=tmp_path / "sessions",
                state_dir=tmp_path / "state",
            )
        assert any("stop" in c["cmd"] and "s-wd" in c["cmd"] for c in runner2.calls)


class TestKernelKeepaliveTimeoutsAndDeadRuntimeHandling:
    def test_watchdog_and_remote_worker_touch_paths_match_and_have_pid_guard(self):
        assert IDLE_TOUCH_PATH == remote_worker.DEFAULT_TOUCH_PATH == "/content/.cb_idle_touch"
        wd_code = _watchdog_bootstrap_code(30)
        assert "/content/.cb_idle_touch" in wd_code
        assert "/content/.cb_idle_watchdog.pid" in wd_code

    def test_session_ssh_auto_pings_stale_kernel_without_breaking_binary_stream(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-ka.json"
        (sessions_dir / "s-ka.json").write_text(
            json.dumps(
                {
                    "name": "s-ka",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-12-19T00:00:00Z",
                    "last_activity_utc": "2026-12-19T00:00:00Z",
                    "last_kernel_activity_utc": "2026-12-19T00:00:00Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        raw_payload = b"\x1f\x8b\x08\x00\xff\xfeOK"
        runner = _TextAndBinaryRunner(
            [
                (0, "", ""),          # automatic kernel keepalive exec_code
                (0, raw_payload, b""),  # actual binary ssh_cmd
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)
        res = session_ssh(
            lambda _p: drv,
            "s-ka",
            ["tar", "-czf", "-", "/content/results"],
            sessions_dir=sessions_dir,
            binary=True,
            process_timeout=45.0,
            kernel_keepalive_s=480.0,
        )
        assert res.returncode == 0
        assert res.stdout == raw_payload
        assert "exec" in runner.calls[0]["cmd"]
        assert runner.calls[0]["timeout"] == 15.0
        assert "ssh" in runner.calls[1]["cmd"]
        assert runner.calls[1]["timeout"] == 45.0
        assert runner.calls[1]["text"] is False

        updated = json.loads((sessions_dir / "s-ka.json").read_text(encoding="utf-8"))
        assert updated["last_kernel_activity_utc"] != "2026-12-19T00:00:00Z"
        assert updated["last_kernel_keepalive_attempt_utc"]
        assert updated["last_activity_utc"] != "2026-12-19T00:00:00Z"

    def test_session_ssh_keepalive_timeout_cap_cooldown_and_malformed_ts(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-busy.json"
        (sessions_dir / "s-busy.json").write_text(
            json.dumps(
                {
                    "name": "s-busy",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-12-19T00:00:00Z",
                    "last_activity_utc": "2026-12-19T00:00:00Z",
                    "last_kernel_activity_utc": 12345,  # malformed non-str -> TypeError/AttributeError
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        runner = _TextAndBinaryRunner(
            [
                subprocess.TimeoutExpired(["colab", "exec"], 5.0),
                (0, "gpu 99%\n", ""),
                (0, "gpu 99% poll2\n", ""),  # 2nd SSH skips keepalive due to attempt cooldown
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)

        # First SSH with --timeout 10 caps keepalive process_timeout to min(15, 10*0.5) = 5.0
        res1 = session_ssh(
            lambda _p: drv,
            "s-busy",
            ["nvidia-smi"],
            sessions_dir=sessions_dir,
            process_timeout=10.0,
        )
        assert res1.returncode == 0
        assert res1.stdout == "gpu 99%\n"
        assert "exec" in runner.calls[0]["cmd"]
        assert runner.calls[0]["timeout"] == 5.0
        assert "ssh" in runner.calls[1]["cmd"]
        assert runner.calls[1]["timeout"] == 10.0

        # Cooldown was recorded even though keepalive timed out -> 2nd poll goes straight to SSH
        res2 = session_ssh(
            lambda _p: drv,
            "s-busy",
            ["nvidia-smi"],
            sessions_dir=sessions_dir,
            process_timeout=10.0,
        )
        assert res2.returncode == 0
        assert res2.stdout == "gpu 99% poll2\n"
        assert len(runner.calls) == 3
        assert "ssh" in runner.calls[2]["cmd"]

    def test_session_exec_does_not_convert_idle_timeout_to_wall_clock_process_timeout(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-stream.json"
        (sessions_dir / "s-stream.json").write_text(
            json.dumps(
                {
                    "name": "s-stream",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-12-19T00:00:00Z",
                    "last_activity_utc": "2026-12-19T00:00:00Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        runner = _TextAndBinaryRunner(
            [
                (0, "", ""),             # pre-exec _TOUCH_SNIPPET (bounded 30s)
                (0, "streamed ok\n", ""),  # user code with --timeout 30 (idle), no process_timeout
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)
        res = session_exec(
            lambda _p: drv,
            "s-stream",
            code="print('streamed ok')",
            timeout=30.0,
            sessions_dir=sessions_dir,
        )
        assert res.returncode == 0
        assert runner.calls[0]["timeout"] == 30.0
        assert runner.calls[1]["timeout"] is None
        assert "--timeout" in runner.calls[1]["cmd"]
        assert runner.calls[1]["cmd"][runner.calls[1]["cmd"].index("--timeout") + 1] == "30.0"

    def test_session_ssh_http_404_does_not_bump_activity_and_prints_hint(self, tmp_path, capsys):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-dead.json"
        orig_ts = "2026-12-19T02:43:20Z"
        (sessions_dir / "s-dead.json").write_text(
            json.dumps(
                {
                    "name": "s-dead",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": orig_ts,
                    "last_activity_utc": orig_ts,
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        err_404 = (
            "[colab] Endpoint not found (HTTP 404): this runtime does not expose "
            "the /colab/ssh endpoint.\n"
        )
        runner = _TextAndBinaryRunner([(255, "", err_404)])
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)
        rc = cli.main(
            ["session", "ssh", "s-dead", "--timeout", "30", "--", "nvidia-smi"],
            driver_factory=lambda _c: drv,
            sessions_dir=sessions_dir,
        )
        assert rc == 255
        assert runner.calls[0]["timeout"] == 30.0
        stderr = capsys.readouterr().err
        assert "HTTP 404/lost runtime" in stderr
        updated = json.loads((sessions_dir / "s-dead.json").read_text(encoding="utf-8"))
        assert updated["last_activity_utc"] == orig_ts
        assert updated["last_ssh_error"] == "runtime_lost_or_404"

    def test_cli_session_ssh_and_exec_return_124_on_timeout(self, tmp_path, capsys):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-to.json"
        (sessions_dir / "s-to.json").write_text(
            json.dumps(
                {
                    "name": "s-to",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-12-19T02:43:20Z",
                    "last_activity_utc": "2026-12-19T02:43:20Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )

        # SSH default timeout = DEFAULT_SSH_TIMEOUT_S, returns 124 on TimeoutExpired
        runner_ssh = _TextAndBinaryRunner([subprocess.TimeoutExpired(["colab", "ssh"], 60.0)])
        drv_ssh = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner_ssh)
        rc_ssh = cli.main(
            ["session", "ssh", "s-to", "--", "sleep", "999"],
            driver_factory=lambda _c: drv_ssh,
            sessions_dir=sessions_dir,
        )
        assert rc_ssh == 124
        assert runner_ssh.calls[0]["timeout"] == DEFAULT_SSH_TIMEOUT_S
        assert "TIMEOUT" in capsys.readouterr().err

        # Exec explicit --process-timeout returns 124 on TimeoutExpired
        runner_exec = _TextAndBinaryRunner(
            [
                (0, "", ""),  # pre-exec touch
                subprocess.TimeoutExpired(["colab", "exec"], 12.0),
            ]
        )
        drv_exec = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner_exec)
        rc_exec = cli.main(
            ["session", "exec", "s-to", "-c", "import time; time.sleep(99)", "--process-timeout", "12"],
            driver_factory=lambda _c: drv_exec,
            sessions_dir=sessions_dir,
        )
        assert rc_exec == 124
        assert runner_exec.calls[1]["timeout"] == 12.0
        assert "TIMEOUT" in capsys.readouterr().err

    def test_cli_session_keepalive_updates_timestamps(self, tmp_path):
        sessions_dir = tmp_path / "sessions"
        sessions_dir.mkdir(parents=True)
        cfg_path = tmp_path / "state" / "session-s-ping.json"
        (sessions_dir / "s-ping.json").write_text(
            json.dumps(
                {
                    "name": "s-ping",
                    "accelerator": "L4",
                    "idle_min": 30,
                    "config_path": str(cfg_path),
                    "created_utc": "2026-12-19T00:00:00Z",
                    "last_activity_utc": "2026-12-19T00:00:00Z",
                    "last_kernel_activity_utc": "2026-12-19T00:00:00Z",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        runner = _TextAndBinaryRunner([(0, "", "")])
        drv = ColabDriver(colab_bin="/fake/colab", config_path=cfg_path, runner=runner)
        rc = cli.main(
            ["session", "keepalive", "s-ping", "--timeout", "15"],
            driver_factory=lambda _c: drv,
            sessions_dir=sessions_dir,
        )
        assert rc == 0
        assert runner.calls[0]["timeout"] == 15.0
        updated = json.loads((sessions_dir / "s-ping.json").read_text(encoding="utf-8"))
        assert updated["last_kernel_activity_utc"] != "2026-12-19T00:00:00Z"


class TestAuditIsolatedConfigAndFailLoudOrphanReap:
    def test_audit_recognizes_tracked_isolated_config_endpoint_and_flags_external_orphan(
        self, tmp_path, capsys
    ):
        sessions_dir = tmp_path / "sessions"
        state_dir = tmp_path / "state"
        sessions_dir.mkdir(parents=True)
        state_dir.mkdir(parents=True)

        # Live tracked session with isolated --config state file
        live_cfg = state_dir / "session-bg_exp1.json"
        live_cfg.write_text(
            json.dumps({"bg_exp1": {"endpoint": "gpu-l4-s-ut-ass1b0-1q2u4o0yjseva"}}),
            encoding="utf-8",
        )
        (sessions_dir / "bg_exp1.json").write_text(
            json.dumps(
                {
                    "name": "bg_exp1",
                    "accelerator": "L4",
                    "config_path": str(live_cfg),
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        # Stale pruned session (empty {} state file) must not inflate tracked_count
        stale_cfg = state_dir / "session-stale.json"
        stale_cfg.write_text("{}", encoding="utf-8")
        (sessions_dir / "stale.json").write_text(
            json.dumps(
                {
                    "name": "stale",
                    "accelerator": "G4",
                    "config_path": str(stale_cfg),
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )

        usage_out = (
            "Current balance: 1526.43 compute units\n"
            "Usage rate: 2.73/hr\n"
            "Active assignments: 1\n"
        )
        sessions_tracked_only = (
            "[?] gpu-l4-s-ut-ass1b0-1q2u4o0yjseva | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        runner1 = _TextAndBinaryRunner([(0, usage_out, ""), (0, sessions_tracked_only, "")])
        drv1 = ColabDriver(colab_bin="/fake/colab", runner=runner1)
        rc1 = cli.main(
            ["audit", "--json"],
            driver_factory=lambda _c: drv1,
            runs_dir=tmp_path / "runs",
            sessions_dir=sessions_dir,
        )
        assert rc1 == 0
        rep1 = json.loads(capsys.readouterr().out)
        assert rep1["tracked_count"] == 1
        assert rep1["orphans"] == []

        # External endpoint NOT in any isolated state file IS flagged, and --reap fails loudly
        # if `colab stop -s <endpoint>` reports "not found" instead of falsely reporting reaped.
        sessions_external = (
            "[?] gpu-l4-s-ut-ass1a0-3v9eqldiep2fy | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        runner2 = _TextAndBinaryRunner(
            [
                (0, usage_out, ""),
                (0, sessions_external, ""),
                (0, "[colab] Session 'gpu-l4-s-ut-ass1a0-3v9eqldiep2fy' not found.\n", ""),
                (0, usage_out, ""),
            ]
        )
        drv2 = ColabDriver(colab_bin="/fake/colab", runner=runner2)
        rc2 = cli.main(
            ["audit", "--reap", "--json"],
            driver_factory=lambda _c: drv2,
            runs_dir=tmp_path / "runs",
            sessions_dir=sessions_dir,
        )
        assert rc2 == 1
        rep2 = json.loads(capsys.readouterr().out)
        assert [o["name"] for o in rep2["orphans"]] == ["gpu-l4-s-ut-ass1a0-3v9eqldiep2fy"]
        assert rep2["reaped"] == []
        assert len(rep2["reap_errors"]) == 1
        assert "not found" in rep2["reap_errors"][0]["error"].lower()

    def test_audit_does_not_trust_record_endpoint_when_state_file_missing_or_lacks_session(
        self, tmp_path, capsys
    ):
        sessions_dir = tmp_path / "sessions"
        state_dir = tmp_path / "state"
        sessions_dir.mkdir(parents=True)
        state_dir.mkdir(parents=True)

        # Case A: config_path does not exist on disk, even though session record has `endpoint`
        missing_cfg = state_dir / "session-missing.json"
        (sessions_dir / "missing.json").write_text(
            json.dumps(
                {
                    "name": "missing",
                    "accelerator": "L4",
                    "config_path": str(missing_cfg),
                    "endpoint": "gpu-l4-s-ut-missing-111",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )
        # Case B: config_path exists with another session, lacking "other"
        partial_cfg = state_dir / "session-other.json"
        partial_cfg.write_text(
            json.dumps({"unrelated": {"endpoint": "gpu-l4-s-ut-unrelated-999"}}),
            encoding="utf-8",
        )
        (sessions_dir / "other.json").write_text(
            json.dumps(
                {
                    "name": "other",
                    "accelerator": "L4",
                    "config_path": str(partial_cfg),
                    "endpoint": "gpu-l4-s-ut-other-222",
                    "state": "ACTIVE",
                }
            ),
            encoding="utf-8",
        )

        usage_out = (
            "Current balance: 1525.00 compute units\n"
            "Usage rate: 5.46/hr\n"
            "Active assignments: 2\n"
        )
        live_out = (
            "[?] gpu-l4-s-ut-missing-111 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
            "[?] gpu-l4-s-ut-other-222 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        runner = _TextAndBinaryRunner([(0, usage_out, ""), (0, live_out, "")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        rc = cli.main(
            ["audit", "--json"],
            driver_factory=lambda _c: drv,
            runs_dir=tmp_path / "runs",
            sessions_dir=sessions_dir,
        )
        assert rc == 1
        rep = json.loads(capsys.readouterr().out)
        assert [o["name"] for o in rep["orphans"]] == [
            "gpu-l4-s-ut-missing-111",
            "gpu-l4-s-ut-other-222",
        ]
