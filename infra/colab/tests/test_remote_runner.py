"""Local dry-run integration tests for remote_runner.py (real subprocesses, exit codes, deadline kill)."""
from __future__ import annotations

import base64
import json
import pathlib
import tarfile
import time

from infra.colab import remote_runner
from infra.colab.liveness import parse_jsonl


def _make_code_tar(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    src = tmp_path / "src_repo"
    for rel, content in files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    tar_path = tmp_path / "code.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in files:
            tf.add(src / rel, arcname=rel)
    return tar_path


def test_remote_runner_module_exec_artifacts_and_exit_code(tmp_path):
    code_tar = _make_code_tar(
        tmp_path,
        {
            "studies/__init__.py": "",
            "studies/demo.py": (
                "import json, os, pathlib, sys, time\n"
                "out = pathlib.Path(os.environ['OUT_DIR'])\n"
                "time.sleep(0.15)\n"
                "payload = {'job_id': os.environ['JOB_ID'], 'argv': sys.argv[1:], 'shard': os.environ.get('CB_SHARD')}\n"
                "(out / 'result.json').write_text(json.dumps(payload), encoding='utf-8')\n"
                "print('DEMO_OK', payload['job_id'], flush=True)\n"
            ),
        },
    )
    workdir = tmp_path / "work_ok"
    mod_args_b64 = base64.urlsafe_b64encode(json.dumps(["--alpha", "7"]).encode()).decode()
    rc = remote_runner.main(
        [
            "--job-id",
            "cb-local-ok",
            "--workdir",
            str(workdir),
            "--code-tar",
            str(code_tar),
            "--module",
            "studies.demo",
            "--module-args-b64",
            mod_args_b64,
            "--hours",
            "0.1",
            "--heartbeat-s",
            "0.05",
            "--shard",
            "1/4",
            "--smoke",
        ]
    )
    assert rc == 0
    assert (workdir / "STATUS").read_text(encoding="utf-8").strip() == "exit=0"
    assert (workdir / "out" / "SMOKE_ONLY").is_file()

    hw = json.loads((workdir / "out" / "hardware.json").read_text(encoding="utf-8"))
    assert hw["cpu_count"] >= 1
    assert isinstance(hw["gpus"], list)

    res = json.loads((workdir / "out" / "result.json").read_text(encoding="utf-8"))
    assert res == {"job_id": "cb-local-ok", "argv": ["--alpha", "7"], "shard": "1/4"}

    hb_rows = parse_jsonl((workdir / "heartbeat.jsonl").read_text(encoding="utf-8"))
    assert len(hb_rows) >= 2
    assert (workdir / "out.tar.gz").is_file()


def test_remote_runner_propagates_nonzero_exit_code(tmp_path):
    code_tar = _make_code_tar(tmp_path, {"README.txt": "ok\n"})
    workdir = tmp_path / "work_fail"
    cmd_b64 = base64.urlsafe_b64encode(b"echo failing_now; exit 17").decode()
    rc = remote_runner.main(
        [
            "--job-id",
            "cb-local-fail",
            "--workdir",
            str(workdir),
            "--code-tar",
            str(code_tar),
            "--cmd-b64",
            cmd_b64,
            "--hours",
            "0.1",
            "--heartbeat-s",
            "0.05",
        ]
    )
    assert rc == 17
    assert (workdir / "STATUS").read_text(encoding="utf-8").strip() == "exit=17"
    run_meta = json.loads((workdir / "out" / "run.json").read_text(encoding="utf-8"))
    assert run_meta["exit_code"] == 17
    assert run_meta["timed_out"] is False


def test_remote_runner_enforces_hard_deadline_sigkill(tmp_path):
    code_tar = _make_code_tar(tmp_path, {"README.txt": "ok\n"})
    workdir = tmp_path / "work_timeout"
    # Spawn a child sleep inside bash to prove process-group SIGKILL kills the whole tree promptly.
    cmd_b64 = base64.urlsafe_b64encode(b"python3 -c 'import time; time.sleep(30)'").decode()
    t0 = time.monotonic()
    rc = remote_runner.main(
        [
            "--job-id",
            "cb-local-timeout",
            "--workdir",
            str(workdir),
            "--code-tar",
            str(code_tar),
            "--cmd-b64",
            cmd_b64,
            "--hours",
            str(0.35 / 3600.0),  # 0.35 seconds
            "--heartbeat-s",
            "0.05",
        ]
    )
    elapsed = time.monotonic() - t0
    assert rc == 124
    assert elapsed < 5.0
    assert "exit=124 timeout" in (workdir / "STATUS").read_text(encoding="utf-8")
    run_meta = json.loads((workdir / "out" / "run.json").read_text(encoding="utf-8"))
    assert run_meta["timed_out"] is True
