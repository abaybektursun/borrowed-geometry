"""Tests for cli.py and session_server.py gates, auto-fallback, guaranteed stop, kill guard, audit."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import subprocess

import pytest

from infra.colab import cli
from infra.colab.driver import ColabDriver, ColabQuotaError, ExecResult, LiveSession, UsageInfo
from infra.colab.session_server import session_exec, session_reap, session_stop, session_up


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


class _FakeDriver:
    """In-memory mock ColabDriver capturing every lifecycle call."""

    def __init__(
        self,
        *,
        usage_seq: list[UsageInfo] | None = None,
        live_sessions: list[LiveSession] | None = None,
        quota_fail_accels: set[str] | None = None,
        exec_exc: BaseException | None = None,
        exec_rc: int = 0,
        status_text: str = "IDLE",
    ):
        self.usage_seq = list(
            usage_seq
            or [
                UsageInfo(balance=3000.0, usage_rate=0.0, active_assignments=0, raw=""),
                UsageInfo(balance=2999.9, usage_rate=0.0, active_assignments=0, raw=""),
            ]
        )
        self.live_sessions = list(live_sessions or [])
        self.quota_fail_accels = set(quota_fail_accels or set())
        self.exec_exc = exec_exc
        self.exec_rc = exec_rc
        self.status_text = status_text

        self.new_calls: list[tuple[str, str, bool | None]] = []
        self.upload_calls: list[tuple[str, str]] = []
        self.exec_calls: list[tuple[str, dict | None]] = []
        self.stop_calls: list[str] = []

    def usage(self) -> UsageInfo:
        if len(self.usage_seq) > 1:
            return self.usage_seq.pop(0)
        return self.usage_seq[0]

    def sessions(self) -> list[LiveSession]:
        return list(self.live_sessions)

    def new(self, session: str, *, accelerator: str = "CPU", high_mem: bool | None = None, timeout=300.0) -> str:
        self.new_calls.append((session, accelerator, high_mem))
        if accelerator in self.quota_fail_accels:
            raise ColabQuotaError(f"400 quota unavailable for {accelerator}")
        return f"created {session} ({accelerator})"

    def upload(self, session: str, local_path, remote_path: str) -> str:
        self.upload_calls.append((session, remote_path))
        return "uploaded"

    def download(self, session: str, remote_path: str, local_path) -> str:
        p = pathlib.Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith("/STATUS"):
            p.write_text(f"exit={self.exec_rc}\n", encoding="utf-8")
        elif remote_path.endswith("/heartbeat.jsonl"):
            p.write_text('{"utc":"2026-11-24T00:00:00Z","pid":"1","cpu_seconds":1}\n', encoding="utf-8")
        elif remote_path.endswith("/job.log"):
            p.write_text("ok log\n", encoding="utf-8")
        return "downloaded"

    def exec_code(self, session: str, code: str, *, timeout=0.0, env=None, process_timeout=None, check=False):
        self.exec_calls.append((session, env))
        if self.exec_exc is not None:
            raise self.exec_exc
        return ExecResult(returncode=self.exec_rc, stdout="CB_REMOTE_EXIT=0\n", stderr="")

    def exec_file(self, session: str, file_path, *, timeout=0.0, env=None, process_timeout=None, check=False):
        self.exec_calls.append((session, env))
        return ExecResult(returncode=self.exec_rc, stdout="ran file\n", stderr="")

    def ssh_cmd(self, session: str, cmd, *, process_timeout=None, check=False):
        return ExecResult(returncode=0, stdout="ssh ok\n", stderr="")

    def status(self, session: str | None = None) -> str:
        return self.status_text

    def stop(self, session: str) -> str:
        self.stop_calls.append(session)
        self.live_sessions = [s for s in self.live_sessions if s.name != session]
        return f"stopped {session}"


class TestPreFlightGates:
    def test_dirty_tree_rejected_unless_allow_dirty(self, tmp_path):
        repo = _init_git_repo(tmp_path, dirty=True)
        drv = _FakeDriver()
        with pytest.raises(RuntimeError, match="Working tree is dirty"):
            cli.main(
                ["run", "--gpu", "CPU", "--dry-run", "--cmd", "echo ok"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
                runs_dir=tmp_path / "runs",
                state_dir=tmp_path / "state",
            )
        rc = cli.main(
            ["run", "--gpu", "CPU", "--dry-run", "--allow-dirty", "--cmd", "echo ok"],
            driver_factory=lambda _c: drv,
            repo_root=repo,
            runs_dir=tmp_path / "runs",
            state_dir=tmp_path / "state",
        )
        assert rc == 0
        assert drv.new_calls == []

    def test_smoke_gate_enforces_15min_and_5cu_caps_and_stamps_smoke_only(self, tmp_path, capsys):
        repo = _init_git_repo(tmp_path, dirty=False)
        drv = _FakeDriver()

        # Registered failing input 1: --smoke with --hours > 0.25 (15 min)
        with pytest.raises(ValueError, match="--smoke caps duration"):
            cli.main(
                ["run", "--gpu", "CPU", "--smoke", "--hours", "0.5", "--dry-run", "--cmd", "echo hi"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
            )

        # Registered failing input 2: --smoke with --max-cu > 5.0
        with pytest.raises(ValueError, match="--smoke caps compute spend"):
            cli.main(
                ["run", "--gpu", "A100", "--smoke", "--max-cu", "10", "--dry-run", "--cmd", "echo hi"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
            )

        # Passing smoke run stamps SMOKE_ONLY in dry-run plan and defaults hours=0.25
        rc = cli.main(
            ["run", "--gpu", "L4", "--smoke", "--dry-run", "--cmd", "echo hi"],
            driver_factory=lambda _c: drv,
            repo_root=repo,
        )
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["smoke_only"] is True
        assert plan["hours"] == 0.25
        assert plan["max_cu"] == 5.0

    def test_max_cu_and_balance_preflight_refusal(self, tmp_path):
        repo = _init_git_repo(tmp_path, dirty=False)
        drv = _FakeDriver(usage_seq=[UsageInfo(balance=3.0, usage_rate=0.0, active_assignments=0, raw="")])

        # Registered failing input: estimated CU (H100 * 1h = 18 CU) exceeds --max-cu 5
        with pytest.raises(ValueError, match="exceeds --max-cu|exceeds cap"):
            cli.main(
                ["run", "--gpu", "H100", "--hours", "1.0", "--max-cu", "5.0", "--dry-run", "--cmd", "echo hi"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
            )

        # Registered failing input: estimated CU (A100 * 1h = 7 CU) exceeds live balance (3.0 CU)
        with pytest.raises(ValueError, match="Insufficient Colab CU balance"):
            cli.main(
                ["run", "--gpu", "A100", "--hours", "1.0", "--no-s3", "--cmd", "echo hi"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
                runs_dir=tmp_path / "runs",
                state_dir=tmp_path / "state",
            )
        assert drv.new_calls == []


class TestFallbackAndGuaranteedTeardown:
    def test_auto_fallback_on_400_quota_error(self, tmp_path):
        repo = _init_git_repo(tmp_path, dirty=False)
        drv = _FakeDriver(quota_fail_accels={"G4"})
        runs_dir = tmp_path / "runs"
        rc = cli.main(
            ["run", "--min-vram", "80", "--hours", "0.25", "--no-s3", "--job-id", "cb-fb", "--cmd", "echo ok"],
            driver_factory=lambda _c: drv,
            repo_root=repo,
            runs_dir=runs_dir,
            state_dir=tmp_path / "state",
        )
        assert rc == 0
        assert [c[1] for c in drv.new_calls] == ["G4", "A100"]
        assert drv.stop_calls == ["cb-fb"]
        rec = json.loads((runs_dir / "cb-fb.json").read_text(encoding="utf-8"))
        assert rec["accelerator"] == "A100"
        assert rec["high_mem"] is True

    @pytest.mark.parametrize("boom", [RuntimeError("kernel exploded"), KeyboardInterrupt()])
    def test_try_finally_always_calls_stop_on_exception_or_interrupt(self, tmp_path, boom):
        repo = _init_git_repo(tmp_path, dirty=False)
        drv = _FakeDriver(exec_exc=boom)
        with pytest.raises(type(boom)):
            cli.main(
                ["run", "--gpu", "CPU", "--hours", "0.1", "--no-s3", "--job-id", "cb-boom", "--cmd", "echo ok"],
                driver_factory=lambda _c: drv,
                repo_root=repo,
                runs_dir=tmp_path / "runs",
                state_dir=tmp_path / "state",
            )
        assert drv.stop_calls == ["cb-boom"]


class TestKillGuardAndAuditReap:
    def test_kill_refuses_computing_without_force_and_allows_with_force(self, tmp_path, capsys):
        runs_dir = tmp_path / "runs"
        job_dir = runs_dir / "cb-work"
        job_dir.mkdir(parents=True)
        (runs_dir / "cb-work.json").write_text(
            json.dumps({"job_id": "cb-work", "session": "cb-work", "state": "RUNNING", "s3_prefix": None}),
            encoding="utf-8",
        )
        (job_dir / "heartbeat.jsonl").write_text(
            '{"utc":"2026-11-24T00:00:00Z","pid":"99","cpu_seconds":10,"net_rx_bytes":0,"read_bytes":0,"write_bytes":0}\n'
            '{"utc":"2026-11-24T00:00:30Z","pid":"99","cpu_seconds":40,"net_rx_bytes":0,"read_bytes":0,"write_bytes":0}\n',
            encoding="utf-8",
        )
        drv = _FakeDriver()

        # Without --force: refused!
        rc_refuse = cli.main(
            ["kill", "cb-work"],
            driver_factory=lambda _c: drv,
            runs_dir=runs_dir,
            sessions_dir=tmp_path / "sessions",
        )
        assert rc_refuse == 2
        assert drv.stop_calls == []
        assert "REFUSED killing cb-work" in capsys.readouterr().err

        # With --force: stopped!
        rc_force = cli.main(
            ["kill", "cb-work", "--force"],
            driver_factory=lambda _c: drv,
            runs_dir=runs_dir,
            sessions_dir=tmp_path / "sessions",
        )
        assert rc_force == 0
        assert drv.stop_calls == ["cb-work"]

    def test_audit_detects_orphans_and_reap_stops_them(self, tmp_path, capsys):
        orphans = [
            LiveSession("m-s-zombie1", "A100", "HIGHMEM", "ORPHAN", True, ""),
            LiveSession("cb-stray", "L4", "STANDARD", "RUNNING", False, ""),
        ]
        drv = _FakeDriver(
            usage_seq=[
                UsageInfo(balance=3000.0, usage_rate=9.0, active_assignments=2, raw=""),
                UsageInfo(balance=3000.0, usage_rate=9.0, active_assignments=2, raw=""),
                UsageInfo(balance=3000.0, usage_rate=0.0, active_assignments=0, raw=""),
            ],
            live_sessions=orphans,
        )
        # Dry audit flags orphans and returns exit 1.
        rc = cli.main(
            ["audit", "--json"],
            driver_factory=lambda _c: drv,
            runs_dir=tmp_path / "runs",
            sessions_dir=tmp_path / "sessions",
        )
        assert rc == 1
        report = json.loads(capsys.readouterr().out)
        assert [o["name"] for o in report["orphans"]] == ["m-s-zombie1", "cb-stray"]
        assert drv.stop_calls == []

        # Audit --reap stops both orphans and exits 0.
        rc2 = cli.main(
            ["audit", "--reap", "--json"],
            driver_factory=lambda _c: drv,
            runs_dir=tmp_path / "runs",
            sessions_dir=tmp_path / "sessions",
        )
        assert rc2 == 0
        report2 = json.loads(capsys.readouterr().out)
        assert report2["reaped"] == ["m-s-zombie1", "cb-stray"]
        assert drv.stop_calls == ["m-s-zombie1", "cb-stray"]


class TestWarmSessionServer:
    def test_session_lifecycle_busy_guard_and_idle_reap(self, tmp_path):
        drv = _FakeDriver(status_text="Status: BUSY")
        sessions_dir = tmp_path / "sessions"
        state_dir = tmp_path / "state"

        rec = session_up(
            lambda _p: drv,
            "warm1",
            gpu="L4",
            idle_min=15,
            sessions_dir=sessions_dir,
            state_dir=state_dir,
        )
        assert rec["accelerator"] == "L4"
        assert rec["state"] == "ACTIVE"
        assert len(drv.exec_calls) == 1  # watchdog bootstrap

        res = session_exec(lambda _p: drv, "warm1", code="x = 42", sessions_dir=sessions_dir)
        assert res.returncode == 0

        # Refuse stopping BUSY session without --force
        with pytest.raises(RuntimeError, match="REFUSED stopping session"):
            session_stop(lambda _p: drv, "warm1", force=False, sessions_dir=sessions_dir)
        assert drv.stop_calls == []

        # Reap when clock is 20 minutes past last activity
        future = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=25)
        reaped = session_reap(lambda _p: drv, now_utc=future, sessions_dir=sessions_dir)
        assert [r["name"] for r in reaped] == ["warm1"]
        assert drv.stop_calls == ["warm1"]


class TestStudyScopedPackaging:
    def test_excludes_results_and_includes_target_study_and_infra_colab(self, tmp_path):
        import tarfile

        repo = _init_git_repo(tmp_path, dirty=False)
        for rel, body in {
            "infra/__init__.py": "",
            "infra/colab/helper.py": "x = 1\n",
            "studies/__init__.py": "",
            "studies/alpha/jobs/run.py": "print('ok')\n",
            "studies/alpha/results/huge.json": '{"a": 1}\n',
            "studies/beta/jobs/other.py": "print('other')\n",
        }.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        subprocess.run(["git", "add", "infra", "studies"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "add studies"], cwd=repo, check=True)

        out_tar = tmp_path / "pkg.tar.gz"
        cli.package_repo_tarball(repo, out_tar, allow_dirty=False, module="studies.alpha.jobs.run")
        with tarfile.open(out_tar, "r:gz") as tf:
            names = set(tf.getnames())
        assert "infra/colab/helper.py" in names
        assert "studies/alpha/jobs/run.py" in names
        assert "studies/alpha/results/huge.json" not in names
        assert "studies/beta/jobs/other.py" not in names


class _MemS3:
    def __init__(self, objects: dict[str, str] | None = None):
        self.objects: dict[str, str] = dict(objects or {})

    def presign_job_uploads(self, prefix: str, *, expires_s: int = 3600) -> dict[str, str]:
        return {k: f"https://s3.example/{prefix}/{k}" for k in ("job.log", "heartbeat.jsonl", "dmon.log", "out.tar.gz", "STATUS")}

    def presign_get(self, key: str, *, expires_s: int = 3600) -> str:
        return f"https://s3.example/get/{key}"

    def upload_file(self, local_path: pathlib.Path, key: str) -> None:
        self.objects[key] = "uploaded"

    def download_text(self, key: str) -> str | None:
        return self.objects.get(key)


class TestAntiHangWatchdog:
    def test_upload_and_download_have_finite_default_timeouts(self, tmp_path: pathlib.Path):
        seen_timeouts: list[float | None] = []

        def fake_runner(cmd, *, input_text=None, timeout=None, env=None, text=True):
            seen_timeouts.append(timeout)
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        drv = ColabDriver(colab_bin="/usr/bin/colab", runner=fake_runner)
        f = tmp_path / "a.txt"
        f.write_text("hi", encoding="utf-8")
        drv.upload("s1", f, "/content/a.txt")
        drv.download("s1", "/content/a.txt", tmp_path / "b.txt")
        assert len(seen_timeouts) == 2
        assert all(t is not None and t > 0 for t in seen_timeouts)

    def test_boot_watchdog_kills_hung_exec_and_stops_vm(self, tmp_path: pathlib.Path, capsys):
        import time

        repo = _init_git_repo(tmp_path)
        runs_dir = tmp_path / "runs"
        state_dir = runs_dir / ".state"
        bridge = _MemS3()  # Never populates heartbeat.jsonl!

        class HungBootDriver(_FakeDriver):
            def __init__(self):
                super().__init__()
                self.saw_cancel = False
                self.seen_process_timeout = None
                self.seen_jupyter_timeout = None

            def exec_code(self, session, code, *, timeout=0.0, env=None, process_timeout=None, check=False, cancel_event=None):
                self.seen_jupyter_timeout = timeout
                self.seen_process_timeout = process_timeout
                assert cancel_event is not None
                self.saw_cancel = cancel_event.wait(timeout=5.0)
                return ExecResult(125 if self.saw_cancel else 0, "", "killed by watchdog")

        drv = HungBootDriver()
        t0 = time.monotonic()
        rc = cli.main(
            [
                "run", "--cmd", "echo never-boots", "--gpu", "T4", "--hours", "1.0",
                "--boot-timeout-s", "0.25", "--heartbeat-stale-s", "0.0", "--watchdog-poll-s", "0.05",
                "--job-id", "cb-boot-hang",
            ],
            driver_factory=lambda _cfg: drv,
            s3_factory=lambda: bridge,
            repo_root=repo,
            runs_dir=runs_dir,
            state_dir=state_dir,
        )
        elapsed = time.monotonic() - t0
        assert rc == 125
        assert drv.saw_cancel is True
        assert drv.seen_process_timeout is not None and drv.seen_process_timeout >= 3600.0
        assert drv.seen_jupyter_timeout is not None and drv.seen_jupyter_timeout >= 3600.0
        assert "cb-boot-hang" in drv.stop_calls
        assert elapsed < 3.0
        err = capsys.readouterr().err
        assert "WATCHDOG: no S3 heartbeat" in err

    def test_stale_heartbeat_watchdog_kills_midrun_hang(self, tmp_path: pathlib.Path, capsys):
        import time

        repo = _init_git_repo(tmp_path)
        runs_dir = tmp_path / "runs"
        state_dir = runs_dir / ".state"
        bridge = _MemS3({"results/colab/cb-stale/heartbeat.jsonl": '{"ts": 1, "gpu_util": 0}\n'})

        class StaleExecDriver(_FakeDriver):
            def __init__(self):
                super().__init__()
                self.saw_cancel = False

            def exec_code(self, session, code, *, timeout=0.0, env=None, process_timeout=None, check=False, cancel_event=None):
                assert cancel_event is not None
                self.saw_cancel = cancel_event.wait(timeout=5.0)
                return ExecResult(125 if self.saw_cancel else 0, "", "killed stale")

        drv = StaleExecDriver()
        t0 = time.monotonic()
        rc = cli.main(
            [
                "run", "--cmd", "echo freezes", "--gpu", "T4", "--hours", "1.0",
                "--boot-timeout-s", "5.0", "--heartbeat-stale-s", "0.25", "--watchdog-poll-s", "0.05",
                "--job-id", "cb-stale",
            ],
            driver_factory=lambda _cfg: drv,
            s3_factory=lambda: bridge,
            repo_root=repo,
            runs_dir=runs_dir,
            state_dir=state_dir,
        )
        elapsed = time.monotonic() - t0
        assert rc == 125
        assert drv.saw_cancel is True
        assert "cb-stale" in drv.stop_calls
        assert elapsed < 3.0
        err = capsys.readouterr().err
        assert "WATCHDOG: S3 heartbeat" in err and "stale" in err

    def test_cancellable_default_runner_kills_real_hung_subprocess(self):
        import sys
        import threading
        import time
        from infra.colab.driver import _default_runner

        ev = threading.Event()
        threading.Timer(0.25, ev.set).start()
        t0 = time.monotonic()
        proc = _default_runner([sys.executable, "-c", "import time; time.sleep(30)"], cancel_event=ev)
        elapsed = time.monotonic() - t0
        assert proc.returncode == 125
        assert elapsed < 3.0

