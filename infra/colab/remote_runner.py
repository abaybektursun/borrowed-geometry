#!/usr/bin/env python3
"""Self-contained pure-stdlib remote job runner executed on the Colab VM.

Responsibilities:
1. Collect allocated hardware facts (`out/hardware.json`).
2. Extract uploaded git archive into `<workdir>/repo`.
3. Optionally install Python requirements (`uv pip install --system` or `pip`).
4. Run payload (`python3 -m <module> ...` or `bash -c <cmd>`) in its own process group.
5. Sample full process-tree CPU/RSS/IO + network + GPU utilization every 30 s into
   `heartbeat.jsonl` and `out/dmon.log`, stream periodic uploads to presigned S3 PUT URLs,
   and enforce the on-VM hard deadline (`--hours`) + optional silent-hang guard.
6. Flush final `out.tar.gz`, `run.json`, `job.log`, `heartbeat.jsonl`, `dmon.log`, and
   `STATUS` even if the laptop disconnects.

Zero third-party dependencies so it runs cleanly on any Colab VM and in local dry-run tests.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request


_PRESIGNED_QUERY_RE = re.compile(
    r"(https?://[^\s'\"<>?]+)\?([^\s'\"<>]*(?:AWSAccessKeyId|X-Amz-Algorithm|X-Amz-Signature|X-Amz-Credential|Signature=)[^\s'\"<>]*)",
    re.IGNORECASE,
)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _redact(text: str, secrets: list[str]) -> str:
    out = text
    for sec in secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "[REDACTED]")
    out = _PRESIGNED_QUERY_RE.sub(r"\1?[REDACTED_QUERY]", out)
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    return out


def collect_hardware(workdir: pathlib.Path) -> dict:
    """Collect real GPU, CPU, RAM, and disk facts from the current host."""
    gpus: list[dict] = []
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for raw in proc.stdout.split("\n"):
                line = raw.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append(
                        {
                            "name": parts[0],
                            "memory_total": parts[1],
                            "driver_version": parts[2],
                        }
                    )

    ram_total_mb: int | None = None
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.is_file():
        for raw in meminfo.read_text(encoding="utf-8", errors="replace").split("\n"):
            if raw.startswith("MemTotal:"):
                parts = raw.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_total_mb = int(parts[1]) // 1024
                break
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                ram_total_mb = (pages * page_size) // (1024 * 1024)
        except (ValueError, OSError):
            ram_total_mb = None

    disk = shutil.disk_usage(workdir)
    return {
        "utc": _utc_now(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 0,
        "ram_total_mb": ram_total_mb,
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpus": gpus,
    }


def _safe_extract_tar(tar_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    """Extract a tar archive into `dest_dir`, rejecting path traversal members."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            target = (dest_resolved / member.name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Refusing unsafe tar member path: {member.name!r}")
        tf.extractall(dest_resolved, members=members)


def _download_url(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def _upload_presigned_put(url: str, file_path: pathlib.Path) -> None:
    if not file_path.is_file():
        return
    data = file_path.read_bytes()
    req = urllib.request.Request(url, data=data, method="PUT")
    req.add_header("Content-Length", str(len(data)))
    req.add_header("Content-Type", "application/octet-stream")
    with urllib.request.urlopen(req, timeout=300) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Presigned PUT failed with HTTP {resp.status}")


def _tar_directory(src_dir: pathlib.Path, out_tar_gz: pathlib.Path) -> pathlib.Path:
    tmp_tar = out_tar_gz.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for item in sorted(src_dir.rglob("*")):
            rel = item.relative_to(src_dir)
            tf.add(item, arcname=str(rel), recursive=False)
    tmp_tar.replace(out_tar_gz)
    return out_tar_gz


def _read_proc_tree_linux(root_pid: int, root_pgid: int) -> tuple[float, int, int, int, int]:
    """Sum CPU seconds, RSS KB, read_bytes, write_bytes across all PIDs in process tree/group."""
    clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
    proc_root = pathlib.Path("/proc")
    if not proc_root.is_dir():
        return 0.0, 0, 0, 0, 0

    children_map: dict[int, list[int]] = {}
    pgid_members: set[int] = set()
    stat_cache: dict[int, tuple[int, int, int]] = {}  # pid -> (ppid, pgid, jiffies)

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rparen = stat_text.rfind(")")
        if rparen < 0:
            continue
        fields = stat_text[rparen + 2 :].split()
        if len(fields) < 13:
            continue
        try:
            ppid = int(fields[1])
            pgid = int(fields[2])
            utime = int(fields[11])
            stime = int(fields[12])
        except ValueError:
            continue
        stat_cache[pid] = (ppid, pgid, utime + stime)
        children_map.setdefault(ppid, []).append(pid)
        if pgid == root_pgid:
            pgid_members.add(pid)

    # BFS from root_pid combined with all members of root_pgid.
    target_pids: set[int] = set(pgid_members)
    queue = [root_pid]
    while queue:
        cur = queue.pop()
        if cur in stat_cache and cur not in target_pids:
            target_pids.add(cur)
        for ch in children_map.get(cur, ()):
            if ch not in target_pids:
                queue.append(ch)

    total_jiffies = 0
    total_rss_kb = 0
    total_rb = 0
    total_wb = 0
    for pid in target_pids:
        if pid in stat_cache:
            total_jiffies += stat_cache[pid][2]
        status_file = proc_root / str(pid) / "status"
        try:
            for ln in status_file.read_text(encoding="utf-8", errors="replace").split("\n"):
                if ln.startswith("VmRSS:"):
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        total_rss_kb += int(parts[1])
                    break
        except OSError:
            pass
        io_file = proc_root / str(pid) / "io"
        try:
            for ln in io_file.read_text(encoding="utf-8", errors="replace").split("\n"):
                if ln.startswith("read_bytes:"):
                    total_rb += int(ln.split()[1])
                elif ln.startswith("write_bytes:"):
                    total_wb += int(ln.split()[1])
        except (OSError, ValueError, IndexError):
            pass

    return round(total_jiffies / clk_tck, 3), total_rss_kb, total_rb, total_wb, len(target_pids)


def _parse_ps_cpu_seconds(time_str: str) -> float:
    """Parse `ps` CPU time (`MM:SS.ss` or `HH:MM:SS` or `D-HH:MM:SS`) to seconds."""
    s = time_str.strip()
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part)
    parts = s.split(":")
    if len(parts) == 2:
        return days * 86400 + int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return days * 86400 + int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return 0.0


def _read_proc_tree_posix_fallback(root_pid: int, root_pgid: int) -> tuple[float, int, int, int, int]:
    """Portable fallback for macOS local tests using `ps` across the process group."""
    proc = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,pgid=,rss=,time="],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return 0.0, 0, 0, 0, 0
    rows: dict[int, tuple[int, int, int, float]] = {}
    children_map: dict[int, list[int]] = {}
    pgid_members: set[int] = set()
    for raw in proc.stdout.split("\n"):
        parts = raw.split()
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            rss = int(parts[3])
            cpu_s = _parse_ps_cpu_seconds(parts[4])
        except ValueError:
            continue
        rows[pid] = (ppid, pgid, rss, cpu_s)
        children_map.setdefault(ppid, []).append(pid)
        if pgid == root_pgid:
            pgid_members.add(pid)
    target_pids: set[int] = set(pgid_members)
    queue = [root_pid]
    while queue:
        cur = queue.pop()
        if cur in rows and cur not in target_pids:
            target_pids.add(cur)
        for ch in children_map.get(cur, ()):
            if ch not in target_pids:
                queue.append(ch)
    cpu_total = sum(rows[p][3] for p in target_pids if p in rows)
    rss_total = sum(rows[p][2] for p in target_pids if p in rows)
    return round(cpu_total, 3), rss_total, 0, 0, len(target_pids)


def _read_net_dev() -> tuple[int, int]:
    net_file = pathlib.Path("/proc/net/dev")
    if not net_file.is_file():
        return 0, 0
    rx = 0
    tx = 0
    for idx, raw in enumerate(net_file.read_text(encoding="utf-8", errors="replace").split("\n")):
        if idx < 2 or ":" not in raw:
            continue
        iface, rest = raw.split(":", 1)
        if iface.strip() == "lo":
            continue
        cols = rest.split()
        if len(cols) >= 10:
            rx += int(cols[0])
            tx += int(cols[8])
    return rx, tx


def _sample_gpu() -> list[tuple[float, float, float]]:
    """Return list of (util_pct, mem_used_mb, mem_total_mb) per GPU."""
    if not shutil.which("nvidia-smi"):
        return []
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    out: list[tuple[float, float, float]] = []
    for raw in proc.stdout.split("\n"):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                out.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    return out


def _kill_process_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _install_requirements(req_path: pathlib.Path, log_fh, secrets: list[str]) -> float:
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--system", "-q", "-r", str(req_path)]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_path)]
    msg = f"[remote_runner] installing requirements: {' '.join(cmd)}\n"
    log_fh.write(msg)
    log_fh.flush()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.stdout:
        log_fh.write(_redact(proc.stdout, secrets))
    if proc.stderr:
        log_fh.write(_redact(proc.stderr, secrets))
    log_fh.flush()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Requirement install failed (exit {proc.returncode}): {_redact(proc.stderr or proc.stdout, secrets)}"
        )
    return round(time.monotonic() - t0, 2)


def run_job(args: argparse.Namespace) -> int:
    utc_start = _utc_now()
    workdir = pathlib.Path(args.workdir).resolve()
    repo_dir = workdir / "repo"
    out_dir = workdir / "out"
    workdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = workdir / "job.log"
    hb_path = workdir / "heartbeat.jsonl"
    dmon_path = out_dir / "dmon.log"
    status_path = workdir / "STATUS"
    out_tar_path = workdir / "out.tar.gz"
    run_json_path = out_dir / "run.json"

    # Load presigned URL manifest if provided, then unlink it so URLs never sit on disk.
    presign_puts: dict[str, str] = {}
    presign_gets: list[dict] = []
    manifest_code_url: str | None = None
    secrets: list[str] = []
    if os.environ.get("HF_TOKEN"):
        secrets.append(os.environ["HF_TOKEN"])

    if args.presign_file:
        pf = pathlib.Path(args.presign_file)
        if not pf.is_file():
            raise FileNotFoundError(f"Presigned URL manifest not found: {pf}")
        manifest = json.loads(pf.read_text(encoding="utf-8"))
        presign_puts = dict(manifest.get("puts", {}))
        presign_gets = list(manifest.get("gets", []))
        manifest_code_url = manifest.get("code_url")
        secrets.extend(presign_puts.values())
        if manifest_code_url:
            secrets.append(manifest_code_url)
        for g in presign_gets:
            if g.get("url"):
                secrets.append(g["url"])
        pf.unlink()

    if args.smoke:
        (out_dir / "SMOKE_ONLY").write_text("SMOKE_ONLY\n", encoding="utf-8")

    # 1. Hardware facts.
    hw = collect_hardware(workdir)
    (out_dir / "hardware.json").write_text(json.dumps(hw, indent=2) + "\n", encoding="utf-8")

    # 2. Extract code tarball (or fetch from presigned GET URL).
    effective_code_url = args.code_url or manifest_code_url
    if effective_code_url:
        secrets.append(effective_code_url)
        fetched_tar = workdir / "code_fetched.tar.gz"
        _download_url(effective_code_url, fetched_tar)
        _safe_extract_tar(fetched_tar, repo_dir)
    elif args.code_tar:
        _safe_extract_tar(pathlib.Path(args.code_tar), repo_dir)
    else:
        repo_dir.mkdir(parents=True, exist_ok=True)

    # Fetch any extra presigned GET artifacts.
    for item in presign_gets:
        dest = pathlib.Path(item["dest"])
        if not dest.is_absolute():
            dest = workdir / dest
        _download_url(item["url"], dest)

    setup_seconds = 0.0
    job_seconds = 0.0
    exit_code = 1
    timed_out = False
    hung = False
    upload_errors: list[str] = []

    def _flush_uploads(*, include_status: bool = False) -> None:
        if not presign_puts:
            return
        try:
            _tar_directory(out_dir, out_tar_path)
        except Exception as exc:
            upload_errors.append(f"tar out/: {exc}")
        order = ["heartbeat.jsonl", "dmon.log", "job.log", "run.json", "out.tar.gz"]
        file_map = {
            "heartbeat.jsonl": hb_path,
            "dmon.log": dmon_path,
            "job.log": log_path,
            "run.json": run_json_path,
            "out.tar.gz": out_tar_path,
            "STATUS": status_path,
        }
        if include_status:
            order.append("STATUS")
        for name in order:
            url = presign_puts.get(name)
            fp = file_map[name]
            if not url or not fp.is_file():
                continue
            try:
                _upload_presigned_put(url, fp)
            except Exception as exc:
                upload_errors.append(f"PUT {name}: {_redact(str(exc), secrets)}")

    log_fh = log_path.open("w", encoding="utf-8")
    try:
        log_fh.write(f"[remote_runner] job_id={args.job_id} utc={utc_start} host={hw['hostname']}\n")
        if hw["gpus"]:
            log_fh.write(f"[remote_runner] gpus={json.dumps(hw['gpus'])}\n")
        log_fh.flush()

        # 3. Optional requirements install.
        if args.requirements:
            req_p = pathlib.Path(args.requirements)
            if not req_p.is_absolute():
                req_p = repo_dir / req_p
            if not req_p.is_file():
                raise FileNotFoundError(f"Requirements file not found: {req_p}")
            setup_seconds = _install_requirements(req_p, log_fh, secrets)
            log_fh.write(f"[remote_runner] setup_seconds={setup_seconds}\n")
            log_fh.flush()

        # 4. Build payload command & env.
        env = dict(os.environ)
        env["OUT_DIR"] = str(out_dir)
        env["JOB_ID"] = args.job_id
        env["PYTHONUNBUFFERED"] = "1"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_dir}:{existing_pp}" if existing_pp else str(repo_dir)
        if args.shard:
            k_str, n_str = args.shard.split("/", 1)
            env["CB_SHARD"] = args.shard
            env["CB_SHARD_INDEX"] = k_str
            env["CB_SHARD_TOTAL"] = n_str
        if args.smoke:
            env["CB_SMOKE_ONLY"] = "1"

        if args.module:
            mod_args = json.loads(base64.urlsafe_b64decode(args.module_args_b64).decode("utf-8")) if args.module_args_b64 else []
            payload_cmd = [sys.executable, "-m", args.module, *mod_args]
        elif args.cmd_b64:
            shell_cmd = base64.urlsafe_b64decode(args.cmd_b64).decode("utf-8")
            payload_cmd = ["bash", "-c", shell_cmd]
        else:
            raise ValueError("Either --module or --cmd-b64 must be provided.")

        job_t0 = time.monotonic()
        deadline_mono = job_t0 + (float(args.hours) * 3600.0)

        proc = subprocess.Popen(
            payload_cmd,
            cwd=str(repo_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        root_pid = proc.pid
        root_pgid = os.getpgid(root_pid)

        stop_event = threading.Event()
        state_lock = threading.Lock()
        monitor_state = {"timed_out": False, "hung": False}

        def _sample_once(prev_counters: tuple[float, int, int, int, int] | None) -> tuple[float, int, int, int, int]:
            if pathlib.Path("/proc").is_dir():
                cpu_s, rss_kb, rb, wb, n_procs = _read_proc_tree_linux(root_pid, root_pgid)
            else:
                cpu_s, rss_kb, rb, wb, n_procs = _read_proc_tree_posix_fallback(root_pid, root_pgid)
            rx, tx = _read_net_dev()
            gpu_samples = _sample_gpu()
            max_gpu_util = max((g[0] for g in gpu_samples), default=0.0)
            now_utc = _utc_now()
            if gpu_samples:
                with dmon_path.open("a", encoding="utf-8") as df:
                    for util, used, total in gpu_samples:
                        df.write(f"{now_utc},{util:.1f},{used:.1f},{total:.1f}\n")
            log_bytes = log_path.stat().st_size if log_path.is_file() else 0
            row = {
                "utc": now_utc,
                "pid": str(root_pid) if proc.poll() is None else "exited",
                "n_procs": n_procs,
                "cpu_seconds": cpu_s,
                "rss_kb": rss_kb,
                "read_bytes": rb,
                "write_bytes": wb,
                "net_rx_bytes": rx,
                "net_tx_bytes": tx,
                "gpu_util_pct": max_gpu_util,
                "log_bytes": log_bytes,
            }
            with hb_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(row) + "\n")
            return (cpu_s, rb, wb, rx, log_bytes)

        def _monitor_loop() -> None:
            last_upload = time.monotonic()
            last_progress_mono = time.monotonic()
            prev_counters = _sample_once(None)
            poll_step = min(max(0.05, float(args.heartbeat_s)), 1.0)
            last_hb = time.monotonic()

            while not stop_event.is_set():
                now_m = time.monotonic()
                if now_m >= deadline_mono:
                    with state_lock:
                        monitor_state["timed_out"] = True
                    _kill_process_group(root_pgid)
                    break

                if now_m - last_hb >= float(args.heartbeat_s):
                    cur = _sample_once(prev_counters)
                    last_hb = now_m
                    if cur != prev_counters:
                        last_progress_mono = now_m
                        prev_counters = cur
                    if args.hang_timeout_s > 0 and (now_m - last_progress_mono) >= float(args.hang_timeout_s):
                        with state_lock:
                            monitor_state["hung"] = True
                        _kill_process_group(root_pgid)
                        break

                if presign_puts and (now_m - last_upload) >= float(args.upload_s):
                    _flush_uploads(include_status=False)
                    last_upload = now_m

                stop_event.wait(poll_step)

        mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
        mon_thread.start()

        # Stream payload output to both job.log and stdout (with secret redaction).
        assert proc.stdout is not None
        for line in proc.stdout:
            safe_line = _redact(line, secrets)
            log_fh.write(safe_line)
            log_fh.flush()
            sys.stdout.write(safe_line)
            sys.stdout.flush()

        rc = proc.wait()
        stop_event.set()
        mon_thread.join(timeout=5.0)

        # Write one final heartbeat sample.
        _sample_once(None)
        job_seconds = round(time.monotonic() - job_t0, 2)

        with state_lock:
            timed_out = monitor_state["timed_out"]
            hung = monitor_state["hung"]

        if timed_out:
            exit_code = 124
            log_fh.write(f"[remote_runner] DEADLINE EXCEEDED ({args.hours}h); killed process group\n")
        elif hung:
            exit_code = 125
            log_fh.write(f"[remote_runner] HANG GUARD TRIGGERED ({args.hang_timeout_s}s); killed process group\n")
        else:
            exit_code = int(rc)
    except Exception as exc:
        exit_code = 1
        err_line = f"[remote_runner] FATAL: {_redact(repr(exc), secrets)}\n"
        log_fh.write(err_line)
        sys.stderr.write(err_line)
    finally:
        log_fh.flush()
        log_fh.close()
        utc_end = _utc_now()
        run_meta = {
            "job_id": args.job_id,
            "utc_start": utc_start,
            "utc_end": utc_end,
            "exit_code": exit_code,
            "setup_seconds": setup_seconds,
            "job_seconds": job_seconds,
            "timed_out": timed_out,
            "hung": hung,
            "smoke_only": bool(args.smoke),
            "shard": args.shard,
            "hardware": hw,
            "upload_errors": upload_errors,
        }
        run_json_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
        status_suffix = " timeout" if timed_out else (" hang" if hung else "")
        status_path.write_text(f"exit={exit_code}{status_suffix}\n", encoding="utf-8")
        _tar_directory(out_dir, out_tar_path)
        _flush_uploads(include_status=True)

    return exit_code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab VM job runner")
    p.add_argument("--job-id", required=True)
    p.add_argument("--workdir", required=True)
    p.add_argument("--code-tar", default=None)
    p.add_argument("--code-url", default=None)
    p.add_argument("--module", default=None)
    p.add_argument("--module-args-b64", default="")
    p.add_argument("--cmd-b64", default=None)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--hang-timeout-s", type=float, default=0.0)
    p.add_argument("--requirements", default=None)
    p.add_argument("--presign-file", default=None)
    p.add_argument("--heartbeat-s", type=float, default=30.0)
    p.add_argument("--upload-s", type=float, default=60.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--shard", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_job(args)


if __name__ == "__main__":
    sys.exit(main())
