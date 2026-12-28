"""Comprehensive tests for Colab allocation fixes, post-error reconciliation, attach, and doctor."""
from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
from typing import Any

import pytest

from infra.colab import cli
from infra.colab.config import ACCELERATORS
from infra.colab.driver import (
    MIN_RETRY_BACKOFF_S,
    ColabAuthError,
    ColabCommandError,
    ColabDriver,
    ColabError,
    ColabQuotaError,
    ColabTimeoutError,
    ExecResult,
    LiveSession,
    PublicApiStatus,
    ServerAssignment,
    UsageInfo,
    WhoamiInfo,
    parse_public_api_output,
    parse_sessions_output,
    parse_whoami_output,
    resolve_assign_retry_policy,
)
from infra.colab.session_server import session_reap, session_up


def _init_git_repo(tmp_path: pathlib.Path, *, dirty: bool = False) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    if dirty:
        (repo / "hello.py").write_text("print('dirty')\n", encoding="utf-8")
    return repo


class _RecordingRunner:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, cmd, *, input_text=None, timeout=None, env=None, text=True):
        self.calls.append(
            {
                "cmd": list(cmd),
                "input_text": input_text,
                "timeout": timeout,
                "env": dict(env) if env is not None else None,
                "text": text,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        rc, out, err = item
        return subprocess.CompletedProcess(list(cmd), rc, out, err)


class TestTransientConnectionDropsAndPublicApiFlags:
    @pytest.mark.parametrize(
        "err_text",
        [
            "urllib3.exceptions.ProtocolError: ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))",
            "requests.exceptions.ConnectionError: Connection reset by peer (oauth2 AuthorizedSession)",
            "requests.exceptions.ChunkedEncodingError: ('Connection broken: IncompleteRead',)",
            "ssl.SSLEOFError: EOF occurred in violation of protocol (credentials refresh)",
            "requests.exceptions.ReadTimeout: HTTPSConnectionPool read timed out",
        ],
    )
    def test_transient_connection_errors_on_allocation_raise_quota_error(self, err_text):
        runner = _RecordingRunner([(1, "", err_text)])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabQuotaError):
            drv.new("s-conn", accelerator="A100")

    def test_transient_connection_error_on_non_allocation_raises_command_error(self):
        runner = _RecordingRunner(
            [(1, "", "urllib3.exceptions.ProtocolError: RemoteDisconnected")]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        with pytest.raises(ColabCommandError):
            drv.status("s-conn")

    def test_public_api_and_auth_flags_in_build_cmd(self, tmp_path):
        cfg = tmp_path / "state.json"
        runner = _RecordingRunner(
            [
                (0, "Current balance: 100.0 compute units\nUsage rate: 0.0/hr\nActive assignments: 0\n", ""),
                (0, "Current balance: 100.0 compute units\nUsage rate: 0.0/hr\nActive assignments: 0\n", ""),
                (0, "Current balance: 100.0 compute units\nUsage rate: 0.0/hr\nActive assignments: 0\n", ""),
            ]
        )
        drv_pub = ColabDriver(
            colab_bin="/fake/colab", config_path=cfg, auth="adc", public_api=True, runner=runner
        )
        drv_pub.usage()
        assert runner.calls[0]["cmd"] == [
            "/fake/colab",
            "--auth",
            "adc",
            "--public-api",
            "--config",
            str(cfg),
            "usage",
        ]

        drv_tun = ColabDriver(
            colab_bin="/fake/colab", auth="oauth2", public_api=False, runner=runner
        )
        drv_tun.usage()
        assert runner.calls[1]["cmd"] == [
            "/fake/colab",
            "--auth",
            "oauth2",
            "--no-public-api",
            "usage",
        ]

        drv_default = ColabDriver(colab_bin="/fake/colab", runner=runner)
        drv_default.usage()
        assert runner.calls[2]["cmd"] == ["/fake/colab", "usage"]

    def test_parse_sessions_handles_named_and_orphan_v08_lines(self):
        text = (
            "[colab] Pruned 1 stale local session(s).\n"
            "[my-a100] gpu-a100-s-usc1b0-aaa111 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
            "[?] gpu-g4-s-usc1b0-bbb222 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        rows = parse_sessions_output(text)
        assert len(rows) == 2
        assert rows[0].name == "my-a100"
        assert rows[0].endpoint == "gpu-a100-s-usc1b0-aaa111"
        assert rows[0].accelerator == "A100"
        assert rows[0].is_orphan is False
        assert rows[1].name == "gpu-g4-s-usc1b0-bbb222"
        assert rows[1].endpoint == "gpu-g4-s-usc1b0-bbb222"
        assert rows[1].accelerator == "G4"
        assert rows[1].is_orphan is True

    def test_whoami_and_test_public_api_parsing(self):
        whoami_raw = (
            "Auth provider: oauth2\n"
            "Email:         researcher@example.com\n"
            "Audience:      764086051850-example.apps.googleusercontent.com\n"
            "Expires in:    58m\n"
            "Scopes:\n"
            "  - https://www.googleapis.com/auth/cloud-platform\n"
            "  - https://www.googleapis.com/auth/colaboratory\n"
            "  - openid\n"
        )
        pub_raw = (
            "Public API (colaboratory.googleapis.com): FAILED\n"
            "Tunnel API (colab.research.google.com):   OK\n"
        )
        runner = _RecordingRunner(
            [
                (0, "Version: 0.8.1\n", ""),
                (0, whoami_raw, ""),
                (0, pub_raw, ""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)
        assert drv.version() == "0.8.1"
        wi = drv.whoami()
        assert wi.ok is True
        assert wi.auth_provider == "oauth2"
        assert wi.email == "researcher@example.com"
        assert wi.expires_in == "58m"
        assert "https://www.googleapis.com/auth/colaboratory" in wi.scopes

        pa = drv.test_public_api()
        assert pa.supported is True
        assert pa.public_api_ok is False
        assert pa.tunnel_api_ok is True

        pa_err = parse_public_api_output("No such command 'test-public-api'", returncode=2)
        assert pa_err.supported is False and pa_err.public_api_ok is False
        wi_err = parse_whoami_output("[colab] whoami: failed", returncode=1)
        assert wi_err.ok is False


class TestAdoptAssignmentAndStateSchema:
    def test_adopt_assignment_writes_0600_state_store_schema_and_preserves_siblings(self, tmp_path):
        cfg = tmp_path / "state" / "sessions.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(
            json.dumps({"existing": {"name": "existing", "endpoint": "gpu-t4-s-old", "token": "oldtok", "url": "https://old"}}),
            encoding="utf-8",
        )
        secret_tok = "tok_SUPER_SECRET_PROXY_TOKEN_XYZ"
        fetcher = lambda: [
            {
                "endpoint": "gpu-a100-s-usc1b0-adopted1",
                "accelerator": "A100",
                "variant": 1,
                "machineShape": 1,
                "runtimeProxyInfo": {
                    "token": secret_tok,
                    "url": "https://8080-gpu-a100-s-usc1b0-adopted1.prod.r.colab.dev",
                    "tokenExpiresInSeconds": 3600,
                },
            }
        ]
        runner = _RecordingRunner([])
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=cfg,
            runner=runner,
            assignment_fetcher=fetcher,
        )
        meta = drv.adopt_assignment("gpu-a100-s-usc1b0-adopted1", "my-a100")

        # Zero subprocess calls (never POST /tun/m/assign)
        assert runner.calls == []
        # Returned summary metadata must NOT leak the raw runtime proxy token
        assert "token" not in meta
        assert secret_tok not in json.dumps(meta)
        assert meta["endpoint"] == "gpu-a100-s-usc1b0-adopted1"
        assert meta["accelerator"] == "A100"
        assert meta["machine_shape"] == "HIGH_RAM"

        # State file has strict 0600 permissions and exact colab_cli.state.SessionState schema
        mode = stat.S_IMODE(cfg.stat().st_mode)
        assert mode == 0o600
        stored = json.loads(cfg.read_text(encoding="utf-8"))
        assert "existing" in stored
        entry = stored["my-a100"]
        assert entry["name"] == "my-a100"
        assert entry["token"] == secret_tok
        assert entry["url"] == "https://8080-gpu-a100-s-usc1b0-adopted1.prod.r.colab.dev"
        assert entry["endpoint"] == "gpu-a100-s-usc1b0-adopted1"
        assert entry["token_expires_at"] is not None
        assert entry["variant"] == "GPU"
        assert entry["accelerator"] == "A100"
        assert entry["machine_shape"] == "HIGH_RAM"
        assert entry["kernel_id"] is None
        assert entry["session_id"] is None
        assert entry["last_execution"] is None
        assert entry["running"] is None

    def test_adopt_assignment_raises_if_endpoint_missing_without_leaking_tokens(self, tmp_path):
        secret_tok = "tok_OTHER_SECRET_999"
        fetcher = lambda: [
            ServerAssignment(
                endpoint="gpu-t4-s-other",
                token=secret_tok,
                url="https://other.colab.dev",
                variant="GPU",
                accelerator="T4",
                machine_shape="STANDARD",
            )
        ]
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=tmp_path / "s.json",
            runner=_RecordingRunner([]),
            assignment_fetcher=fetcher,
        )
        with pytest.raises(ColabError, match="Cannot adopt endpoint") as exc_info:
            drv.adopt_assignment("gpu-a100-s-missing", "s1")
        assert secret_tok not in str(exc_info.value)


class TestRetryPolicyAndBackoffClamping:
    def test_retry_policy_defaults_overrides_and_10s_backoff_clamp(self, monkeypatch):
        monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
        monkeypatch.delenv("COLAB_CLI_RETRY_BACKOFF", raising=False)

        # Multi-GPU fallback: scarce GPUs fast-fail (0), L4/T4 get 1 bounded retry
        assert resolve_assign_retry_policy("G4", num_candidates=3) == (0, 10.0)
        assert resolve_assign_retry_policy("A100", num_candidates=3) == (0, 10.0)
        assert resolve_assign_retry_policy("H100", num_candidates=3) == (0, 10.0)
        assert resolve_assign_retry_policy("L4", num_candidates=3) == (1, 10.0)
        assert resolve_assign_retry_policy("T4", num_candidates=3) == (1, 10.0)

        # Single-GPU request: always 1 bounded retry even for scarce GPUs
        assert resolve_assign_retry_policy("G4", num_candidates=1) == (1, 10.0)
        assert resolve_assign_retry_policy("A100", num_candidates=1) == (1, 10.0)
        assert resolve_assign_retry_policy("L4", num_candidates=1) == (1, 10.0)

        # Explicit assign_retries overrides env and default; backoff < 10s clamped to 10.0
        assert resolve_assign_retry_policy(
            "G4", num_candidates=3, assign_retries=2, retry_backoff=1.5
        ) == (2, MIN_RETRY_BACKOFF_S)
        assert resolve_assign_retry_policy(
            "G4", num_candidates=3, assign_retries=2, retry_backoff=25.0
        ) == (2, 25.0)

        # Env var respected when explicit arg is None; aggressive env backoff clamped >= 10s
        monkeypatch.setenv("COLAB_CLI_ASSIGN_RETRIES", "2")
        monkeypatch.setenv("COLAB_CLI_RETRY_BACKOFF", "0.5")
        assert resolve_assign_retry_policy("G4", num_candidates=3) == (2, 10.0)
        assert resolve_assign_retry_policy("G4", num_candidates=3, assign_retries=0) == (0, 10.0)

    def test_driver_new_clamps_retry_backoff_in_arg_and_env(self, monkeypatch):
        runner = _RecordingRunner([(0, "created\n", ""), (0, "created\n", "")])
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)

        drv.new("s1", accelerator="L4", assign_retries=1, retry_backoff=2.0)
        assert runner.calls[0]["env"]["COLAB_CLI_RETRY_BACKOFF"] == "10.0"

        monkeypatch.setenv("COLAB_CLI_RETRY_BACKOFF", "1.0")
        drv.new("s2", accelerator="L4", assign_retries=1)
        assert runner.calls[1]["env"]["COLAB_CLI_RETRY_BACKOFF"] == "10.0"

    def test_cli_run_assign_retries_and_clamped_backoff_propagate_to_driver(self, tmp_path):
        repo = _init_git_repo(tmp_path)
        usage_out = "Current balance: 1500.0 compute units\nUsage rate: 0.0/hr\nActive assignments: 0\n"
        empty_sessions = "[colab] No active sessions found on server.\n"
        runner = _RecordingRunner(
            [
                (0, usage_out, ""),                        # usage before
                (0, empty_sessions, ""),                   # before snapshot (G4)
                (1, "", "HTTP 503 Service Unavailable"),   # new G4 -> 503
                (0, empty_sessions, ""),                   # reconcile (G4)
                (0, empty_sessions, ""),                   # before snapshot (L4)
                (0, "created cb-ret\n", ""),               # new L4 -> OK
                (0, "uploaded\n", ""),                     # upload runner
                (0, "uploaded\n", ""),                     # upload code tar
                (0, "CB_REMOTE_EXIT=0\n", ""),             # exec
                (1, "", "skip STATUS"),                    # download STATUS
                (1, "", "skip hb"),                        # download hb
                (1, "", "skip log"),                       # download log
                (1, "", "skip out"),                       # download out
                (0, "stopped\n", ""),                      # stop
                (0, usage_out, ""),                        # usage after
            ]
        )
        rc = cli.main(
            [
                "run",
                "--gpu",
                "G4,L4",
                "--assign-retries",
                "2",
                "--retry-backoff",
                "1.5",
                "--hours",
                "0.25",
                "--no-s3",
                "--job-id",
                "cb-ret",
                "--cmd",
                "echo ok",
            ],
            driver_factory=lambda cfg: ColabDriver(colab_bin="/fake/colab", config_path=cfg, runner=runner),
            repo_root=repo,
            runs_dir=tmp_path / "runs",
            state_dir=tmp_path / "state",
        )
        assert rc == 0
        new_calls = [c for c in runner.calls if "new" in c["cmd"]]
        assert len(new_calls) == 2
        assert all(c["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "2" for c in new_calls)
        assert all(c["env"]["COLAB_CLI_RETRY_BACKOFF"] == "10.0" for c in new_calls)


class TestPostFailureReconciliation:
    def test_provision_with_fallback_adopts_late_booting_vm_after_503_and_ignores_preexisting(
        self, tmp_path, capsys
    ):
        cfg = tmp_path / "state" / "cb-reconcile.json"
        preexisting = "[?] gpu-t4-s-preexisting | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        after_503 = (
            preexisting
            + "[?] gpu-a100-s-lateboot | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
        )
        runner = _RecordingRunner(
            [
                (0, preexisting, ""),                          # before snapshot (G4)
                (1, "", "HTTP 503 Service Unavailable"),       # new G4 -> 503
                (0, preexisting, ""),                          # after snapshot (G4) -> no G4 appeared
                (0, preexisting, ""),                          # before snapshot (A100)
                (1, "", "HTTP 503 Service Unavailable"),       # new A100 -> 503 at 30.0s!
                (0, after_503, ""),                            # after snapshot (A100) -> A100 booted at 30.5s!
            ]
        )
        fetcher = lambda: [
            ServerAssignment(
                endpoint="gpu-t4-s-preexisting",
                token="tok-t4",
                url="https://t4.colab.dev",
                variant="GPU",
                accelerator="T4",
                machine_shape="STANDARD",
            ),
            ServerAssignment(
                endpoint="gpu-a100-s-lateboot",
                token="tok-a100-reconciled",
                url="https://a100-late.colab.dev",
                token_expires_at="2026-12-28T07:00:00Z",
                variant="GPU",
                accelerator="A100",
                machine_shape="HIGH_RAM",
            ),
        ]
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=cfg,
            runner=runner,
            assignment_fetcher=fetcher,
        )

        allocated = cli.provision_with_fallback(
            drv,
            "cb-reconcile",
            ["G4", "A100", "T4"],
            hours=1.0,
        )
        assert allocated == "A100"
        # Never fell back to T4!
        new_gpus = [c["cmd"][c["cmd"].index("--gpu") + 1] for c in runner.calls if "new" in c["cmd"]]
        assert new_gpus == ["G4", "A100"]

        # Adopted into 0600 StateStore file!
        stored = json.loads(cfg.read_text(encoding="utf-8"))
        assert stored["cb-reconcile"]["endpoint"] == "gpu-a100-s-lateboot"
        assert stored["cb-reconcile"]["token"] == "tok-a100-reconciled"
        assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
        err = capsys.readouterr().err
        assert "[cb] Reconciled post-error assignment gpu-a100-s-lateboot (A100)" in err

    def test_provision_with_fallback_adopts_after_timeout_error_without_stopping(self, tmp_path, capsys):
        cfg = tmp_path / "state" / "cb-to-rec.json"
        runner = _RecordingRunner(
            [
                (0, "[colab] No active sessions found on server.\n", ""),
                subprocess.TimeoutExpired(["colab", "new"], 300.0),
                (0, "[?] gpu-l4-s-booted | Hardware: L4 | Shape: Standard | Variant: GPU\n", ""),
            ]
        )
        fetcher = lambda: [
            ServerAssignment(
                endpoint="gpu-l4-s-booted",
                token="tok-l4",
                url="https://l4.colab.dev",
                variant="GPU",
                accelerator="L4",
                machine_shape="STANDARD",
            )
        ]
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=cfg,
            runner=runner,
            assignment_fetcher=fetcher,
        )
        allocated = cli.provision_with_fallback(drv, "cb-to-rec", ["L4"], hours=1.0)
        assert allocated == "L4"
        assert not any("stop" in c["cmd"] for c in runner.calls)
        stored = json.loads(cfg.read_text(encoding="utf-8"))
        assert stored["cb-to-rec"]["endpoint"] == "gpu-l4-s-booted"
        assert "[cb] Reconciled post-error assignment gpu-l4-s-booted (L4)" in capsys.readouterr().err

    def test_provision_does_not_adopt_preexisting_vm_if_before_snapshot_failed(self, tmp_path):
        cfg = tmp_path / "state" / "cb-nosnap.json"
        runner = _RecordingRunner(
            [
                (1, "", "transient sessions error"),           # before snapshot fails!
                (1, "", "HTTP 503 Service Unavailable"),       # new A100 fails
            ]
        )
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=cfg,
            runner=runner,
            assignment_fetcher=lambda: [
                ServerAssignment(
                    endpoint="gpu-a100-s-preexisting",
                    token="tok",
                    url="https://a100.colab.dev",
                    variant="GPU",
                    accelerator="A100",
                    machine_shape="HIGH_RAM",
                )
            ],
        )
        with pytest.raises(ColabQuotaError):
            cli.provision_with_fallback(drv, "cb-nosnap", ["A100"], hours=1.0)
        assert not cfg.exists()

    def test_session_up_reconciles_post_503_assignment_and_arms_watchdog(self, tmp_path):
        state_dir = tmp_path / "state"
        sessions_dir = tmp_path / "sessions"
        cfg = state_dir / "session-rec1.json"
        usage_out = "Current balance: 1500.0 compute units\nUsage rate: 0.0/hr\nActive assignments: 0\n"
        runner = _RecordingRunner(
            [
                (0, usage_out, ""),
                (0, "[colab] No active sessions found on server.\n", ""),
                (1, "", "RemoteDisconnected('closed')"),
                (0, "[?] gpu-g4-s-rescued | Hardware: G4 | Shape: Standard | Variant: GPU\n", ""),
                (0, "CB_IDLE_WATCHDOG_ARMED pid=55 idle_min=20\n", ""),
            ]
        )
        fetcher = lambda: [
            ServerAssignment(
                endpoint="gpu-g4-s-rescued",
                token="tok-g4-rescued",
                url="https://g4.colab.dev",
                variant="GPU",
                accelerator="G4",
                machine_shape="STANDARD",
            )
        ]
        drv = ColabDriver(
            colab_bin="/fake/colab",
            config_path=cfg,
            runner=runner,
            assignment_fetcher=fetcher,
        )
        rec = session_up(
            lambda _p: drv,
            "rec1",
            gpu="G4",
            idle_min=20,
            sessions_dir=sessions_dir,
            state_dir=state_dir,
        )
        assert rec["accelerator"] == "G4"
        assert rec["endpoint"] == "gpu-g4-s-rescued"
        assert rec["state"] == "ACTIVE"
        assert json.loads(cfg.read_text(encoding="utf-8"))["rec1"]["endpoint"] == "gpu-g4-s-rescued"


class TestAttachAndRunAttachMode:
    def test_cb_attach_auto_picks_unique_and_writes_state_and_session_record(self, tmp_path, capsys):
        state_dir = tmp_path / "state"
        sessions_dir = tmp_path / "sessions"
        secret_tok = "tok_BROWSER_A100_SECRET"
        live_assignment = ServerAssignment(
            endpoint="gpu-a100-s-usc1b0-web12345",
            token=secret_tok,
            url="https://8080-gpu-a100-s-usc1b0-web12345.prod.r.colab.dev",
            token_expires_at="2026-12-28T07:30:00Z",
            variant="GPU",
            accelerator="A100",
            machine_shape="HIGH_RAM",
        )
        runner = _RecordingRunner([])
        rc = cli.main(
            ["attach", "-s", "browser-a100", "--json"],
            driver_factory=lambda cfg: ColabDriver(
                colab_bin="/fake/colab",
                config_path=cfg,
                runner=runner,
                assignment_fetcher=lambda: [live_assignment],
            ),
            state_dir=state_dir,
            sessions_dir=sessions_dir,
        )
        assert rc == 0
        assert runner.calls == []  # ZERO POST /tun/m/assign!
        raw_out = capsys.readouterr().out
        assert secret_tok not in raw_out
        payload = json.loads(raw_out)
        assert payload["session"] == "browser-a100"
        assert payload["endpoint"] == "gpu-a100-s-usc1b0-web12345"
        assert payload["accelerator"] == "A100"
        assert payload["attached"] is True

        cfg_path = pathlib.Path(payload["config_path"])
        assert cfg_path == state_dir / "browser-a100.json"
        assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
        stored = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert stored["browser-a100"]["token"] == secret_tok
        assert stored["browser-a100"]["endpoint"] == "gpu-a100-s-usc1b0-web12345"

        # Session record is written with attached=True and is protected from auto-reap
        sess_rec = json.loads((sessions_dir / "browser-a100.json").read_text(encoding="utf-8"))
        assert sess_rec["attached"] is True
        import datetime as dt
        reaped = session_reap(
            lambda cfg: ColabDriver(colab_bin="/fake/colab", config_path=cfg, runner=runner),
            now_utc=dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5),
            sessions_dir=sessions_dir,
        )
        assert reaped == []

    def test_cb_attach_matches_unique_orphan_or_explicit_substring_and_custom_config(self, tmp_path, capsys):
        custom_cfg = tmp_path / "custom" / "my_colab.json"
        sessions_dir = tmp_path / "sessions"
        a_tracked = ServerAssignment(
            endpoint="gpu-t4-s-tracked1",
            token="tok-t4",
            url="https://t4.colab.dev",
            variant="GPU",
            accelerator="T4",
            machine_shape="STANDARD",
        )
        a_orphan = ServerAssignment(
            endpoint="gpu-g4-s-orphan99",
            token="tok-g4",
            url="https://g4.colab.dev",
            variant="GPU",
            accelerator="G4",
            machine_shape="STANDARD",
        )
        sessions_out = (
            "[existing] gpu-t4-s-tracked1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
            "[?] gpu-g4-s-orphan99 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        runner = _RecordingRunner([(0, sessions_out, "")])

        # Auto-select picks the unique [?] orphan when another tracked session exists
        rc = cli.main(
            ["attach", "--config", str(custom_cfg), "-s", "adopted-g4", "--json"],
            driver_factory=lambda cfg: ColabDriver(
                colab_bin="/fake/colab",
                config_path=cfg,
                runner=runner,
                assignment_fetcher=lambda: [a_tracked, a_orphan],
            ),
            state_dir=tmp_path / "state",
            sessions_dir=sessions_dir,
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["endpoint"] == "gpu-g4-s-orphan99"
        assert out["config_path"] == str(custom_cfg)
        assert json.loads(custom_cfg.read_text(encoding="utf-8"))["adopted-g4"]["endpoint"] == "gpu-g4-s-orphan99"

        # Explicit substring match selects the T4 cleanly
        rc2 = cli.main(
            ["attach", "tracked1", "--config", str(custom_cfg), "-s", "adopted-t4", "--json"],
            driver_factory=lambda cfg: ColabDriver(
                colab_bin="/fake/colab",
                config_path=cfg,
                runner=_RecordingRunner([]),
                assignment_fetcher=lambda: [a_tracked, a_orphan],
            ),
            state_dir=tmp_path / "state",
            sessions_dir=sessions_dir,
        )
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["endpoint"] == "gpu-t4-s-tracked1"
        stored = json.loads(custom_cfg.read_text(encoding="utf-8"))
        assert set(stored.keys()) == {"adopted-g4", "adopted-t4"}

    def test_cb_run_attach_skips_new_and_leaves_runtime_alive_by_default(self, tmp_path, capsys):
        repo = _init_git_repo(tmp_path)
        runs_dir = tmp_path / "runs"
        state_dir = tmp_path / "state"
        live_a100 = ServerAssignment(
            endpoint="gpu-a100-s-web999",
            token="tok-web-a100",
            url="https://a100-web.colab.dev",
            token_expires_at="2026-12-28T09:00:00Z",
            variant="GPU",
            accelerator="A100",
            machine_shape="HIGH_RAM",
        )

        class _AttachableDriver(ColabDriver):
            def __init__(self, config_path):
                super().__init__(
                    colab_bin="/fake/colab",
                    config_path=config_path,
                    runner=_RecordingRunner([]),
                    assignment_fetcher=lambda: [live_a100],
                )
                self.new_called = False
                self.stop_called = False
                self.exec_sessions: list[str] = []

            def usage(self, *, process_timeout=45.0):
                return UsageInfo(balance=2000.0, usage_rate=7.0, active_assignments=1, raw="")

            def new(self, *args, **kwargs):
                self.new_called = True
                raise AssertionError("driver.new() MUST NOT be called in --attach mode!")

            def upload(self, session, local_path, remote_path, *, process_timeout=180.0):
                return "ok"

            def download(self, session, remote_path, local_path, *, process_timeout=180.0):
                p = pathlib.Path(local_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("/STATUS"):
                    p.write_text("exit=0\n", encoding="utf-8")
                return "ok"

            def exec_code(self, session, code, *, timeout=0.0, env=None, process_timeout=None, check=False, cancel_event=None):
                self.exec_sessions.append(session)
                # Confirm state file was written BEFORE execution!
                assert self.config_path is not None and self.config_path.is_file()
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                assert data[session]["endpoint"] == "gpu-a100-s-web999"
                return ExecResult(0, "CB_REMOTE_EXIT=0\n", "")

            def stop(self, session, *, process_timeout=60.0, fail_if_not_found=False):
                self.stop_called = True
                return "stopped"

        drivers: list[_AttachableDriver] = []

        def factory(cfg):
            d = _AttachableDriver(cfg)
            drivers.append(d)
            return d

        # Default --attach leaves attached runtime ALIVE!
        rc = cli.main(
            [
                "run",
                "--attach",
                "--hours",
                "1.0",
                "--no-s3",
                "--job-id",
                "cb-att-keep",
                "--cmd",
                "echo ok",
            ],
            driver_factory=factory,
            repo_root=repo,
            runs_dir=runs_dir,
            state_dir=state_dir,
        )
        assert rc == 0
        assert drivers[0].new_called is False
        assert drivers[0].stop_called is False
        assert drivers[0].exec_sessions == ["cb-att-keep"]
        rec = json.loads((runs_dir / "cb-att-keep.json").read_text(encoding="utf-8"))
        assert rec["attached"] is True
        assert rec["attached_endpoint"] == "gpu-a100-s-web999"
        assert rec["stop_attached"] is False
        assert rec["accelerator"] == "A100"
        assert rec["high_mem"] is True
        assert "Leaving attached runtime gpu-a100-s-web999 alive" in capsys.readouterr().err

        # Explicit --stop-attached DOES stop the attached runtime on exit!
        rc2 = cli.main(
            [
                "run",
                "--attach",
                "gpu-a100-s-web999",
                "--stop-attached",
                "--hours",
                "1.0",
                "--no-s3",
                "--job-id",
                "cb-att-stop",
                "--cmd",
                "echo ok",
            ],
            driver_factory=factory,
            repo_root=repo,
            runs_dir=runs_dir,
            state_dir=state_dir,
        )
        assert rc2 == 0
        assert drivers[1].new_called is False
        assert drivers[1].stop_called is True

    def test_cb_run_attach_dry_run_and_max_cu_refusal(self, tmp_path, capsys):
        repo = _init_git_repo(tmp_path)
        rc = cli.main(
            ["run", "--attach", "--hours", "1.0", "--dry-run", "--cmd", "echo ok"],
            driver_factory=lambda _c: (_ for _ in ()).throw(AssertionError("should not construct driver in dry-run")),
            repo_root=repo,
        )
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["attach"] == "auto"
        assert plan["stop_attached"] is False

        # Over-budget attached H100 (18 CU for 1h > --max-cu 5) refuses cleanly without stopping VM
        live_h100 = ServerAssignment(
            endpoint="gpu-h100-s-web",
            token="tok-h100",
            url="https://h100.colab.dev",
            variant="GPU",
            accelerator="H100",
            machine_shape="STANDARD",
        )
        stop_called = False

        class _Drv(ColabDriver):
            def usage(self, *, process_timeout=45.0):
                return UsageInfo(balance=500.0, usage_rate=18.0, active_assignments=1, raw="")

            def stop(self, *args, **kwargs):
                nonlocal stop_called
                stop_called = True
                return ""

        with pytest.raises(ValueError, match="exceeds cap"):
            cli.main(
                ["run", "--attach", "--hours", "1.0", "--max-cu", "5.0", "--no-s3", "--cmd", "echo ok"],
                driver_factory=lambda cfg: _Drv(
                    colab_bin="/fake/colab",
                    config_path=cfg,
                    runner=_RecordingRunner([]),
                    assignment_fetcher=lambda: [live_h100],
                ),
                repo_root=repo,
                runs_dir=tmp_path / "runs",
                state_dir=tmp_path / "state",
            )
        assert stop_called is False


class TestAuthPublicApiPassThroughAndDoctor:
    @pytest.mark.parametrize(
        "argv",
        [
            ["usage", "--auth", "adc", "--public-api"],
            ["audit", "--auth", "adc", "--public-api"],
            ["doctor", "--auth", "adc", "--public-api"],
            ["attach", "--auth", "adc", "--public-api"],
            ["run", "--auth", "adc", "--public-api", "--gpu", "T4", "--dry-run", "--cmd", "echo ok"],
            ["session", "up", "s1", "--auth", "adc", "--public-api", "--gpu", "T4", "--dry-run"],
            ["usage", "--auth", "oauth2", "--no-public-api"],
        ],
    )
    def test_auth_and_public_api_flags_parse_and_wire_to_colab_driver(self, argv, tmp_path, monkeypatch):
        repo = _init_git_repo(tmp_path)
        created_kwargs: list[dict[str, Any]] = []

        class _StubDriver(ColabDriver):
            def __init__(self, colab_bin=None, config_path=None, auth=None, public_api=None, **kw):
                created_kwargs.append({"auth": auth, "public_api": public_api, "config_path": config_path})
                super().__init__(
                    colab_bin="/fake/colab",
                    config_path=config_path,
                    auth=auth,
                    public_api=public_api,
                    runner=_RecordingRunner([]),
                    assignment_fetcher=lambda: [
                        ServerAssignment(
                            endpoint="gpu-t4-s-1",
                            token="tok",
                            url="https://t4.colab.dev",
                            variant="GPU",
                            accelerator="T4",
                            machine_shape="STANDARD",
                        )
                    ],
                )

            def usage(self, *, process_timeout=45.0):
                return UsageInfo(balance=100.0, usage_rate=0.0, active_assignments=0, raw="")

            def sessions(self, *, process_timeout=45.0):
                return []

            def version(self, *, process_timeout=15.0):
                return "0.8.1"

            def whoami(self, *, process_timeout=30.0):
                return WhoamiInfo("adc", "u@example.com", "aud", "50m", ("openid",), "", True, 0)

            def test_public_api(self, *, process_timeout=30.0):
                return PublicApiStatus(True, True, True, "", 0)

        monkeypatch.setattr(cli, "ColabDriver", _StubDriver)
        rc = cli.main(
            argv,
            repo_root=repo,
            runs_dir=tmp_path / "runs",
            state_dir=tmp_path / "state",
            sessions_dir=tmp_path / "sessions",
        )
        assert rc == 0
        if "--dry-run" not in argv:
            assert created_kwargs, f"expected ColabDriver to be constructed for {argv}"
            expected_auth = "adc" if "adc" in argv else "oauth2"
            expected_pub = True if "--public-api" in argv else False
            assert all(k["auth"] == expected_auth for k in created_kwargs)
            assert all(k["public_api"] is expected_pub for k in created_kwargs)

    def test_cb_doctor_reports_full_diagnostics_and_pr260_instructions_when_public_api_failed(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setattr(cli.shutil, "which", lambda name: None)
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

        whoami_out = (
            "Auth provider: oauth2\n"
            "Email:         dev@example.com\n"
            "Audience:      client-id\n"
            "Expires in:    45m\n"
            "Scopes:\n"
            "  - https://www.googleapis.com/auth/colaboratory\n"
            "  - https://www.googleapis.com/auth/cloud-platform\n"
        )
        pub_out = (
            "Public API (colaboratory.googleapis.com): FAILED\n"
            "Tunnel API (colab.research.google.com):   OK\n"
        )
        usage_out = (
            "Current balance: 1200.50 compute units\n"
            "Usage rate: 1.30/hr\n"
            "Active assignments: 1\n"
        )
        sessions_out = (
            "[?] gpu-t4-s-orphan1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        )
        runner = _RecordingRunner(
            [
                (0, "Version: 0.8.1\n", ""),
                (0, whoami_out, ""),
                (0, pub_out, ""),
                (0, usage_out, ""),
                (0, sessions_out, ""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", runner=runner)

        rc = cli.main(
            ["doctor"],
            driver_factory=lambda _cfg: drv,
            runs_dir=tmp_path / "runs",
            sessions_dir=tmp_path / "sessions",
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "0.8.1" in out
        assert "dev@example.com" in out
        assert "Public API:       UNAVAILABLE" in out
        assert "Tunnel API:       OK" in out
        assert "gpu-t4-s-orphan1" in out
        assert "sethtroisi/google-colab-cli.git@public_api_impl" in out
        assert "colaboratory.googleapis.com" in out
        assert "cb attach" in out
        # Purely read-only: never called new or stop!
        called_subcmds = [c["cmd"][-1] for c in runner.calls]
        assert "new" not in called_subcmds and "stop" not in called_subcmds

    def test_cb_doctor_json_when_public_api_ok_omits_migration_needed(self, tmp_path, capsys):
        runner = _RecordingRunner(
            [
                (0, "Version: 0.9.0\n", ""),
                (0, "Auth provider: adc\nEmail: u@example.com\nExpires in: 59m\nScopes:\n  - https://www.googleapis.com/auth/colaboratory\n", ""),
                (0, "Public API (colaboratory.googleapis.com): OK\nTunnel API (colab.research.google.com):   OK\n", ""),
                (0, "Current balance: 500.0 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", ""),
                (0, "[colab] No active sessions found on server.\n", ""),
            ]
        )
        drv = ColabDriver(colab_bin="/fake/colab", auth="adc", public_api=True, runner=runner)
        rc = cli.main(
            ["doctor", "--json"],
            driver_factory=lambda _cfg: drv,
            runs_dir=tmp_path / "runs",
            sessions_dir=tmp_path / "sessions",
        )
        assert rc == 0
        report = json.loads(capsys.readouterr().out)
        assert report["colab_version"] == "0.9.0"
        assert report["api_access"]["public_api_ok"] is True
        assert report["public_api_migration_needed"] is False
        assert report["orphans"] == []
