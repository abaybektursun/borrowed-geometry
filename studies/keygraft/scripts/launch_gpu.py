#!/usr/bin/env python3
"""Zero-Friction Colab Ultra GPU Launcher for KEYGRAFT (following meta/HARNESS.md).

Workflow:
  1. Packages `studies/keygraft/` runtime Python files + `studies/scaleregime/lib/orth.py`
     into a compact tarball strictly verified `< 200 KB` (zero `.md` docs, zero bloated
     `__init__.py` side-imports, zero laptop launcher self-copy).
  2. Provisions a warm persistent Colab Ultra session (`./infra/colab/cb session up`),
     wrapped in `try/finally` BEFORE allocation so even Ctrl-C mid-startup triggers teardown.
  3. Uploads the tarball & launches a detached worker (`start_new_session=True`, emitting
     `worker.pid`, `worker.log`, `heartbeat.jsonl`, sentinel `STATUS`) via
     `./infra/colab/cb session exec --file` (NEVER embeds `HF_TOKEN` in uploaded scripts;
     all primary roster models are ungated!).
  4. Monitors liveness via `./infra/colab/cb session ssh <name> -- bash -lc ...` using an
     explicit sentinel (`KEYGRAFT_STATUS=RUNNING|DONE:<rc>|FAILED`), detects stale
     heartbeats, AND refreshes the Colab idle watchdog every `--keepalive-min` minutes via
     `cb session exec <name> -c "pass"` (plus on-VM `/content/.cb_idle_touch` touches) so
     multi-hour runs (>45 min) are NEVER killed by `session_server.py`.
  5. Pulls ONLY lightweight artifacts (JSON summaries, `.npz` per-fact metrics,
     `samples/*.jsonl`, `figures/*.png`, `worker.log`, `heartbeat.jsonl`, `STATUS`) —
     STRICTLY EXCLUDING multi-hundred-MB `*.pt` weight caches — with SHA-256 verification.
     On timeout or Ctrl-C, always attempts a partial pull BEFORE tearing down the VM!
  6. Enforces zero-leak teardown (`cb session stop --force`) AND verifies `cb audit --json`
     reports `active_assignments == 0` AND `live_count == 0` (failing loudly if any VM
     remains alive!).

Includes `--dry-run` to build/verify the real `<200 KB` tarball and print the exact
launch plan locally without allocating any cloud VM.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[3]
CB_BIN = REPO_ROOT / "infra" / "colab" / "cb"
MAX_TARBALL_BYTES = 200 * 1024  # Strict < 200 KB cap

PHASE_MODULES: dict[str, str] = {
    "0": "studies.keygraft.run_phase0",
    "1": "studies.keygraft.run_phase1",
    "2": "studies.keygraft.run_phase2",
    "dryrun": "studies.keygraft.dryrun",
}

EXCLUDE_DIRS = frozenset({"__pycache__", "results", ".git", ".pytest_cache", ".mypy_cache"})
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".pt", ".pth", ".npz", ".npy", ".png", ".jpg", ".tar", ".gz", ".DS_Store")

# Never pull multi-hundred-MB weight caches back to the laptop control plane!
PULL_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "*.pt",
    "*.pth",
    "*.bin",
    "*.safetensors",
    "donor_full_mlp_cache.pt",
    "donor_pass1_aux.pt",
    "donor_wdown.pt",
    "donor_graft_bundle.pt",
    "align_maps.pt",
    "donor_phase0.npz",
    "recip_acts.npz",
)


# ---------------------------------------------------------------------------
# Compact Code Tarball Builder (< 200 KB)
# ---------------------------------------------------------------------------


def build_code_tarball(repo_root: Path = REPO_ROOT, max_bytes: int = MAX_TARBALL_BYTES) -> tuple[bytes, list[str]]:
    """Tar studies/keygraft/ runtime files + standalone studies/scaleregime/lib/orth.py into <200 KB tar.gz.

    Deliberately excludes `studies/scaleregime/lib/__init__.py` from disk (replacing it with
    an empty package marker inside the archive so importing `studies.scaleregime.lib.orth`
    never triggers missing sibling scaleregime imports!) and excludes `launch_gpu.py` itself.
    """
    include_files: list[Path] = []

    orth_path = repo_root / "studies" / "scaleregime" / "lib" / "orth.py"
    if not orth_path.is_file():
        raise FileNotFoundError(f"Required orthogonal transform module missing: {orth_path}")
    include_files.append(orth_path)

    studies_init = repo_root / "studies" / "__init__.py"
    if studies_init.is_file():
        include_files.append(studies_init)

    keygraft_dir = repo_root / "studies" / "keygraft"
    if not keygraft_dir.is_dir():
        raise FileNotFoundError(f"Missing study directory: {keygraft_dir}")

    for path in sorted(keygraft_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(keygraft_dir).parts
        if any(part in EXCLUDE_DIRS for part in rel_parts):
            continue
        if path.name.startswith(".") or path.name.endswith(EXCLUDE_SUFFIXES):
            continue
        # Exclude laptop-only launcher script from the GPU worker tarball
        if rel_parts == ("scripts", "launch_gpu.py"):
            continue
        if path.suffix in (".py", ".txt", ".json", ".yaml", ".yml"):
            include_files.append(path)

    unique_files = sorted({p.resolve(): p for p in include_files}.values(), key=lambda p: str(p.relative_to(repo_root)))

    buf = io.BytesIO()
    manifest: list[str] = []
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        for fpath in unique_files:
            arcname = fpath.relative_to(repo_root).as_posix()
            raw = fpath.read_bytes()
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(raw)
            ti.mtime = 0
            ti.mode = 0o755 if os.access(fpath, os.X_OK) else 0o644
            tf.addfile(ti, io.BytesIO(raw))
            manifest.append(arcname)

        # Clean empty package markers for studies/ and studies/scaleregime/lib/ (no side-imports!)
        for marker in ("studies/__init__.py", "studies/scaleregime/__init__.py", "studies/scaleregime/lib/__init__.py"):
            if marker not in manifest:
                ti = tarfile.TarInfo(name=marker)
                ti.size = 0
                ti.mtime = 0
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(b""))
                manifest.append(marker)

    payload = buf.getvalue()
    if len(payload) >= max_bytes:
        raise RuntimeError(
            f"Packaged code tarball is {len(payload) / 1024.0:.1f} KB, exceeding strict "
            f"{max_bytes / 1024.0:.0f} KB limit! Files: {manifest}"
        )
    return payload, manifest


# ---------------------------------------------------------------------------
# Remote Bootstrap & Detached Worker Generator (Zero Secret Embedding!)
# ---------------------------------------------------------------------------


def build_remote_bootstrap_script(
    *,
    tarball_bytes: bytes,
    remote_dir: str,
    module_name: str,
    module_args: Sequence[str],
    install_reqs: bool,
) -> str:
    """Generate the Python file passed to `./infra/colab/cb session exec --file`.

    NEVER embeds HF_TOKEN or credentials in script text!
    Fails loudly if pip install exits non-zero.
    Heartbeat thread touches `/content/.cb_idle_touch` every 15s while worker is running.
    """
    b64_tar = base64.b64encode(tarball_bytes).decode("ascii")
    tar_sha = hashlib.sha256(tarball_bytes).hexdigest()
    cmd_list = [sys.executable, "-u", "-m", module_name, *list(module_args)]
    # Use "python3" on remote Linux VM instead of macOS sys.executable path!
    cmd_list[0] = "python3"

    return f'''"""Auto-generated KEYGRAFT remote bootstrapper for Colab warm session (zero credentials)."""
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REMOTE_DIR = Path({remote_dir!r})
REMOTE_DIR.mkdir(parents=True, exist_ok=True)
TAR_B64 = {b64_tar!r}
EXPECTED_SHA = {tar_sha!r}
CMD = {cmd_list!r}
INSTALL_REQS = {bool(install_reqs)!r}

raw = base64.b64decode(TAR_B64.encode("ascii"))
actual_sha = hashlib.sha256(raw).hexdigest()
assert actual_sha == EXPECTED_SHA, f"Tarball SHA mismatch: {{actual_sha}} != {{EXPECTED_SHA}}"

with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tf:
    tf.extractall(path=REMOTE_DIR)

if INSTALL_REQS:
    req_file = REMOTE_DIR / "studies" / "keygraft" / "requirements_colab.txt"
    if req_file.is_file():
        # Fail loudly if dependency installation fails!
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
            check=True,
        )

# Clear stale STATUS/heartbeat from any prior run in REMOTE_DIR
for stale in ("STATUS", "heartbeat.jsonl", "worker.pid"):
    (REMOTE_DIR / stale).unlink(missing_ok=True)

worker_wrapper = REMOTE_DIR / "_keygraft_worker.py"
worker_code = """import json, os, subprocess, sys, threading, time
from pathlib import Path

remote_dir = Path(sys.argv[1])
cmd = json.loads(sys.argv[2])
log_path = remote_dir / "worker.log"
hb_path = remote_dir / "heartbeat.jsonl"
status_path = remote_dir / "STATUS"
idle_touch = Path("/content/.cb_idle_touch")
stop_ev = threading.Event()

def _hb_loop(proc):
    while not stop_ev.is_set():
        now = time.time()
        try:
            idle_touch.write_text(str(now), encoding="utf-8")
        except Exception:
            pass
        rec = {{"ts": now, "pid": proc.pid, "alive": proc.poll() is None}}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip()
            rec["gpu"] = out
        except Exception:
            rec["gpu"] = "n/a"
        with open(hb_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\\\\n")
        stop_ev.wait(15.0)

env = os.environ.copy()
env["PYTHONPATH"] = str(remote_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
env["PYTHONUNBUFFERED"] = "1"

with open(log_path, "wb") as lf:
    proc = subprocess.Popen(cmd, cwd=str(remote_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
    t = threading.Thread(target=_hb_loop, args=(proc,), daemon=True)
    t.start()
    rc = proc.wait()
    stop_ev.set()
    t.join(timeout=2.0)

status_path.write_text(f"KEYGRAFT_STATUS=DONE:{{int(rc)}}\\\\n", encoding="utf-8")
sys.exit(rc)
"""
compile(worker_code, str(worker_wrapper), "exec")
worker_wrapper.write_text(worker_code, encoding="utf-8")

# Launch detached worker (start_new_session=True) so cb session exec returns immediately!
proc = subprocess.Popen(
    [sys.executable, str(worker_wrapper), str(REMOTE_DIR), json.dumps(CMD)],
    cwd=str(REMOTE_DIR),
    env=os.environ.copy(),
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
(REMOTE_DIR / "worker.pid").write_text(str(proc.pid) + "\\n", encoding="utf-8")
print(json.dumps({{"launched": True, "pid": proc.pid, "remote_dir": str(REMOTE_DIR), "tar_bytes": len(raw)}}))
'''


# ---------------------------------------------------------------------------
# Subprocess Helpers Around ./infra/colab/cb
# ---------------------------------------------------------------------------


def _run_cb(args: Sequence[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [str(CB_BIN), *list(args)]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=check,
        text=True,
        capture_output=capture,
    )


def _cb_ssh(session_name: str, remote_cmd: str, *, check: bool = False) -> subprocess.CompletedProcess[str]:
    """Invoke `./infra/colab/cb session ssh <name> -- bash -lc <cmd>` matching infra/colab/cli.py."""
    return _run_cb(
        ["session", "ssh", session_name, "--", "bash", "-lc", remote_cmd],
        check=check,
        capture=True,
    )


def _parse_sentinel_status(stdout_text: str) -> tuple[str, int | None]:
    """Parse explicit KEYGRAFT_STATUS sentinel line (immune to SSH MOTD banners!).

    Returns ("DONE", rc), ("RUNNING", None), or ("EMPTY", None).
    """
    for line in reversed(stdout_text.splitlines()):
        s = line.strip()
        if s.startswith("KEYGRAFT_STATUS=DONE:"):
            rc_str = s.split("KEYGRAFT_STATUS=DONE:", 1)[1].strip()
            return "DONE", int(rc_str)
        if s == "KEYGRAFT_STATUS=RUNNING":
            return "RUNNING", None
    return "EMPTY", None


def _pull_results_over_ssh(session_name: str, remote_dir: str, local_out_dir: Path) -> None:
    """Tar lightweight results + logs (STRICTLY excluding *.pt weight caches!), verify SHA-256, unpack."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_tar = f"{remote_dir}/_results_pull.tar.gz"
    exclude_flags = " ".join(f"--exclude={shlex.quote(pat)}" for pat in PULL_EXCLUDE_PATTERNS)
    pack_cmd = (
        f"cd {shlex.quote(remote_dir)} && "
        f"TARGETS=$(for p in results worker.log heartbeat.jsonl STATUS; do [ -e \"$p\" ] && echo \"$p\"; done) && "
        f"if [ -z \"$TARGETS\" ]; then echo 'KEYGRAFT_PULL_EMPTY'; exit 0; fi && "
        f"tar {exclude_flags} -czf {shlex.quote(remote_tar)} $TARGETS && "
        f"echo \"KEYGRAFT_PULL_SHA=$(sha256sum {shlex.quote(remote_tar)} | awk '{{print $1}}')\""
    )
    res_pack = _cb_ssh(session_name, pack_cmd, check=True)
    if "KEYGRAFT_PULL_EMPTY" in res_pack.stdout:
        print("[launch_gpu] Warning: no result files found on remote VM to pull.")
        return

    remote_sha = ""
    for line in res_pack.stdout.splitlines():
        if line.strip().startswith("KEYGRAFT_PULL_SHA="):
            remote_sha = line.strip().split("KEYGRAFT_PULL_SHA=", 1)[1].strip()
    if not remote_sha:
        raise RuntimeError(f"Failed to parse KEYGRAFT_PULL_SHA from remote output: {res_pack.stdout!r}")

    res_b64 = _cb_ssh(
        session_name,
        f"echo 'KEYGRAFT_B64_START'; base64 -w 0 {shlex.quote(remote_tar)}; echo ''; echo 'KEYGRAFT_B64_END'",
        check=True,
    )
    lines = res_b64.stdout.splitlines()
    try:
        s_idx = next(i for i, ln in enumerate(lines) if ln.strip() == "KEYGRAFT_B64_START")
        e_idx = next(i for i, ln in enumerate(lines) if i > s_idx and ln.strip() == "KEYGRAFT_B64_END")
    except StopIteration as exc:
        raise RuntimeError("Missing KEYGRAFT_B64_START/END sentinels in SSH pull stream") from exc

    b64_payload = "".join(ln.strip() for ln in lines[s_idx + 1 : e_idx])
    raw_tar = base64.b64decode(b64_payload.encode("ascii"))
    local_sha = hashlib.sha256(raw_tar).hexdigest()
    if local_sha != remote_sha:
        raise RuntimeError(f"Pulled results SHA-256 mismatch: local={local_sha} vs remote={remote_sha}")

    tar_out = local_out_dir / "results_pull.tar.gz"
    tar_out.write_bytes(raw_tar)
    with tarfile.open(tar_out, mode="r:gz") as tf:
        tf.extractall(path=local_out_dir)
    print(f"[launch_gpu] Pulled & verified {len(raw_tar) / 1024.0:.1f} KB (sha256={local_sha[:12]}, *.pt excluded) -> {local_out_dir}")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="launch_gpu",
        description="Zero-friction Colab Ultra warm-session GPU launcher for KEYGRAFT",
    )
    p.add_argument("--phase", choices=("0", "1", "2", "dryrun", "custom"), default="2")
    p.add_argument("--module", default=None, help="Explicit Python module (used when --phase custom)")
    p.add_argument("--session-name", default=None, help="Warm Colab session name (auto-generated if omitted)")
    p.add_argument("--gpu", default=None, help="Explicit Colab GPU (e.g. G4, A100, L4)")
    p.add_argument("--min-vram", type=int, default=80, help="Minimum GPU VRAM in GB (default 80)")
    p.add_argument("--tier", default=None, help="Colab tier (e.g. best-vram, fastest)")
    p.add_argument("--idle-min", type=int, default=45, help="Session idle timeout minutes")
    p.add_argument("--keepalive-min", type=int, default=10, help="Idle-watchdog refresh interval via `cb session exec`")
    p.add_argument("--poll-interval", type=int, default=30, help="SSH monitor poll interval in seconds")
    p.add_argument("--max-wait-min", type=int, default=720, help="Max monitor wait duration in minutes (default 720 = 12h)")
    p.add_argument("--stale-heartbeat-min", type=int, default=15, help="Fail if heartbeat stops updating for this many minutes")
    p.add_argument("--remote-dir", default="/content/keygraft_run", help="Remote working directory on Colab VM")
    p.add_argument("--out-dir", default=None, help="Local directory to pull results into")
    p.add_argument("--no-install-reqs", action="store_true", help="Skip pip install requirements_colab.txt")
    p.add_argument("--keep-session", action="store_true", help="Keep warm session alive after completion (default: tear down)")
    p.add_argument("--dry-run", action="store_true", help="Package tarball & print exact launch plan without allocating a VM")
    return p


def _split_passthrough(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    raw = list(argv)
    if "--" in raw:
        idx = raw.index("--")
        return raw[:idx], raw[idx + 1 :]
    return raw, []


def main(argv: Sequence[str] | None = None) -> int:
    head, extra_args = _split_passthrough(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(head)

    if args.phase == "custom":
        if not args.module:
            parser.error("--module is required when --phase custom")
        module_name = args.module
    else:
        module_name = PHASE_MODULES[args.phase]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    session_name = args.session_name or f"keygraft-p{args.phase}-{ts}"
    local_out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "keygraft" / "colab_runs" / session_name)

    # Step 1: Build & verify compact <200 KB tarball (runs in BOTH real and --dry-run modes!)
    tarball_bytes, manifest = build_code_tarball(REPO_ROOT, max_bytes=MAX_TARBALL_BYTES)
    tar_kb = len(tarball_bytes) / 1024.0
    tar_sha = hashlib.sha256(tarball_bytes).hexdigest()

    up_args = ["session", "up", session_name, "--idle-min", str(args.idle_min)]
    if args.gpu:
        up_args.extend(["--gpu", args.gpu])
    elif args.tier:
        up_args.extend(["--tier", args.tier])
    else:
        up_args.extend(["--min-vram", str(args.min_vram)])

    bootstrap_code = build_remote_bootstrap_script(
        tarball_bytes=tarball_bytes,
        remote_dir=args.remote_dir,
        module_name=module_name,
        module_args=extra_args,
        install_reqs=not args.no_install_reqs,
    )

    plan = {
        "dry_run": bool(args.dry_run),
        "session_name": session_name,
        "module": module_name,
        "module_args": extra_args,
        "tarball_kb": round(tar_kb, 2),
        "tarball_limit_kb": MAX_TARBALL_BYTES // 1024,
        "tarball_sha256": tar_sha,
        "tarball_file_count": len(manifest),
        "includes_scaleregime_orth": "studies/scaleregime/lib/orth.py" in manifest,
        "excludes_pt_on_pull": list(PULL_EXCLUDE_PATTERNS),
        "keepalive_min": int(args.keepalive_min),
        "max_wait_min": int(args.max_wait_min),
        "embeds_hf_token": False,
        "cb_bin": str(CB_BIN),
        "cb_bin_exists": CB_BIN.is_file(),
        "local_out_dir": str(local_out_dir),
        "remote_dir": args.remote_dir,
        "commands": [
            f"{CB_BIN} {' '.join(up_args)}",
            f"{CB_BIN} session exec {session_name} --file <tmp_bootstrap.py> --timeout 180",
            f"{CB_BIN} session exec {session_name} -c 'pass' --timeout 30  # every {args.keepalive_min} min keepalive",
            f"{CB_BIN} session ssh {session_name} -- bash -lc 'cat {args.remote_dir}/STATUS 2>/dev/null || echo KEYGRAFT_STATUS=RUNNING'",
            f"{CB_BIN} session stop {session_name} --force" if not args.keep_session else "(keep-session enabled)",
            f"{CB_BIN} audit --json",
        ],
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        print(f"[launch_gpu] DRY-RUN OK: tarball={tar_kb:.2f} KB (< 200 KB), {len(manifest)} files, zero VMs allocated.")
        return 0

    if not CB_BIN.is_file():
        raise FileNotFoundError(f"Colab CLI wrapper not found at {CB_BIN}")

    session_attempted = False
    worker_launched = False
    pulled_already = False
    worker_rc = 1

    try:
        # Guard `session up` INSIDE try/finally so Ctrl-C during startup still tears down!
        print(f"[launch_gpu] Packaging OK ({tar_kb:.1f} KB, {len(manifest)} files). Provisioning {session_name}...")
        session_attempted = True
        _run_cb(up_args, check=True)

        with tempfile.NamedTemporaryFile("w", suffix="_bootstrap.py", delete=False, encoding="utf-8") as tf:
            tf.write(bootstrap_code)
            bootstrap_path = Path(tf.name)

        try:
            print("[launch_gpu] Uploading tarball & launching detached worker via cb session exec --file...")
            _run_cb(["session", "exec", session_name, "--file", str(bootstrap_path), "--timeout", "180"], check=True)
            worker_launched = True
        finally:
            bootstrap_path.unlink(missing_ok=True)

        # Monitor heartbeat + sentinel STATUS + periodic idle-watchdog keepalive
        deadline = time.monotonic() + float(args.max_wait_min) * 60.0
        keepalive_sec = max(60.0, float(args.keepalive_min) * 60.0)
        last_keepalive = time.monotonic()
        last_hb_ts = time.time()
        consecutive_empty_polls = 0

        while True:
            # Periodic keepalive via `cb session exec <name> -c "pass"` so session_server.py
            # never kills long runs (>45 min) for kernel idleness!
            if (time.monotonic() - last_keepalive) >= keepalive_sec:
                ka = _run_cb(["session", "exec", session_name, "-c", "pass", "--timeout", "30"], check=False, capture=True)
                if ka.returncode == 0:
                    last_keepalive = time.monotonic()
                else:
                    print(f"[launch_gpu] Warning: keepalive exec returned {ka.returncode}: {ka.stderr.strip()}", file=sys.stderr)

            st = _cb_ssh(
                session_name,
                f"if [ -f {shlex.quote(args.remote_dir)}/STATUS ]; then cat {shlex.quote(args.remote_dir)}/STATUS; else echo 'KEYGRAFT_STATUS=RUNNING'; fi",
                check=False,
            )
            state, rc = _parse_sentinel_status(st.stdout)
            if state == "DONE":
                worker_rc = int(rc if rc is not None else 1)
                print(f"[launch_gpu] Worker finished with exit_code={worker_rc}")
                break
            if state == "EMPTY":
                consecutive_empty_polls += 1
                print(
                    f"[launch_gpu] Warning: empty/unparseable SSH status poll #{consecutive_empty_polls} "
                    f"(rc={st.returncode})",
                    file=sys.stderr,
                )
                if consecutive_empty_polls >= 5:
                    raise RuntimeError("5 consecutive empty/failed SSH status polls — remote session likely unreachable.")
            else:
                consecutive_empty_polls = 0

            hb = _cb_ssh(
                session_name,
                f"tail -n 1 {shlex.quote(args.remote_dir)}/heartbeat.jsonl 2>/dev/null; "
                f"echo '---LOG---'; tail -n 5 {shlex.quote(args.remote_dir)}/worker.log 2>/dev/null",
                check=False,
            )
            hb_text = hb.stdout.strip()
            # Parse heartbeat timestamp to catch dead/hung workers cleanly
            for line in hb_text.splitlines():
                if line.startswith("{") and '"ts"' in line:
                    try:
                        rec = json.loads(line)
                        if "ts" in rec:
                            last_hb_ts = float(rec["ts"])
                    except Exception:
                        pass
            print(f"[launch_gpu] heartbeat/tail @ {datetime.now(timezone.utc).strftime('%H:%M:%SZ')}:\n{hb_text}")

            if (time.time() - last_hb_ts) > float(args.stale_heartbeat_min) * 60.0:
                raise RuntimeError(
                    f"Remote worker heartbeat stale for > {args.stale_heartbeat_min} min; aborting & pulling partial results."
                )

            if time.monotonic() > deadline:
                raise TimeoutError(f"Remote worker exceeded --max-wait-min={args.max_wait_min}")
            time.sleep(max(5, int(args.poll_interval)))

        _pull_results_over_ssh(session_name, args.remote_dir, local_out_dir)
        pulled_already = True
    except BaseException as exc:
        # On timeout, Ctrl-C, or worker error: ALWAYS attempt best-effort partial pull BEFORE stopping VM!
        if worker_launched and not pulled_already:
            print(f"[launch_gpu] Interrupted/errored ({type(exc).__name__}: {exc}); attempting partial results pull...", file=sys.stderr)
            try:
                _pull_results_over_ssh(session_name, args.remote_dir, local_out_dir)
            except Exception as pull_exc:
                print(f"[launch_gpu] Partial pull failed: {pull_exc}", file=sys.stderr)
        raise
    finally:
        teardown_failed = False
        if session_attempted and not args.keep_session:
            print(f"[launch_gpu] Tearing down warm session {session_name}...")
            stop_res = _run_cb(["session", "stop", session_name, "--force"], check=False, capture=True)
            if stop_res.returncode != 0:
                teardown_failed = True
                print(
                    f"[launch_gpu] ERROR: `cb session stop {session_name} --force` exited {stop_res.returncode}: "
                    f"{(stop_res.stderr or stop_res.stdout).strip()}",
                    file=sys.stderr,
                )

        print("[launch_gpu] Running zero-leak audit (`./infra/colab/cb audit --json`)...")
        aud = _run_cb(["audit", "--json"], check=False, capture=True)
        if aud.stdout:
            print(aud.stdout.strip())
        if not args.keep_session:
            try:
                aud_json = json.loads(aud.stdout)
                active_cnt = int(aud_json.get("active_assignments", -1))
                live_cnt = int(aud_json.get("live_count", -1))
                if active_cnt != 0 or live_cnt != 0:
                    teardown_failed = True
                    print(
                        f"[launch_gpu] ERROR: ZERO-LEAK AUDIT FAILED! active_assignments={active_cnt}, "
                        f"live_count={live_cnt} (expected both 0). Run `./infra/colab/cb audit --reap` immediately!",
                        file=sys.stderr,
                    )
            except Exception as parse_exc:
                teardown_failed = True
                print(f"[launch_gpu] ERROR: Could not parse `cb audit --json` output: {parse_exc}", file=sys.stderr)

        if teardown_failed and worker_rc == 0:
            worker_rc = 2

    return worker_rc


if __name__ == "__main__":
    raise SystemExit(main())
