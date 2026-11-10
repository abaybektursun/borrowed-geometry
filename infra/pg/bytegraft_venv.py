"""The BYTEGRAFT environment. One baked venv on S3, unpacked at job start, then the job re-execs in it.

The AMI holds torch 2.12 and transformers 5.9. Bolmo was tested on transformers 4.57.3, xlstm and an
exact mlstm_kernels, and OLMES needs torch below 2.9, so the study runs in its own venv
(studies/bytegraft/SPEC.md §3.1). infra/aws_pg/jobs/bytegraft_bake.py builds the tarball.

Every apt call of the bytegraft jobs goes through `apt_install`.
"""
from __future__ import annotations

import fcntl
import os
import pathlib
import subprocess
import sys
import time

VENV = "/opt/pg/venv-bg"
TARBALL = "s3://pg-lineage-769063704696/bake/bytegraft-venv-v2.tgz"
# Timers first, so nothing starts again once stopped.
APT_UNITS = ("apt-daily.timer", "apt-daily-upgrade.timer", "apt-daily.service", "apt-daily-upgrade.service",
             "unattended-upgrades.service")
APT_LOCKS = ("/var/lib/dpkg/lock-frontend", "/var/lib/dpkg/lock", "/var/lib/apt/lists/lock")
APT_LOCK_WAIT_S = 1800


def apt_locks_held() -> list[str]:
    """The apt and dpkg lock files another process holds now. Asked the way apt and dpkg take them, a non-blocking fcntl
    write lock on the whole file, and released at once."""
    held = []
    for path in APT_LOCKS:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o640)
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):  # EAGAIN or EACCES: another process holds it, which is the answer
            held.append(path)
        os.close(fd)
    return held


def apt_install(*packages: str) -> None:
    """Install apt packages on an instance whose boot-time unattended-upgrade may hold the dpkg lock.

    Stopping the units alone does not free the lock: apt-daily-upgrade.service has KillMode=process, so a stop leaves
    its running unattended-upgrade alive (results/bytegraft/smoke/rehearsal_2/r2_1 waited 600 s on it after the stop),
    and a timer left running can start another (results/bytegraft/explore/matched_1m_1 met one at its second install).
    So: stop the timers and units, send SIGTERM to any unattended-upgrade (it stops after the package it is on), wait for
    the locks, run `dpkg --configure -a` in case an upgrade was cut off between unpack and configure, then install.
    Raises if a lock is still held after APT_LOCK_WAIT_S; a failed command raises CalledProcessError."""
    for unit in APT_UNITS:
        done = subprocess.run(["systemctl", "stop", unit], capture_output=True, text=True)
        if done.returncode != 0 and "not loaded" not in done.stderr:
            raise RuntimeError(f"systemctl stop {unit} exited {done.returncode}: {done.stderr.strip()}")
    term = subprocess.run(["pkill", "--signal", "TERM", "-f", "/usr/bin/unattended-upgrade"])
    assert term.returncode in (0, 1), f"pkill exited {term.returncode}"  # 1: no unattended-upgrade was running
    t0 = time.monotonic()
    while held := apt_locks_held():
        if time.monotonic() - t0 > APT_LOCK_WAIT_S:
            ps = subprocess.run(["pgrep", "-a", "-f", "apt|dpkg|unattended-upgrade"], capture_output=True, text=True).stdout
            raise RuntimeError(f"{held} still held {APT_LOCK_WAIT_S} s after the apt units were stopped; apt and dpkg processes:\n{ps}")
        time.sleep(5)
    print(f"[apt] locks free after {time.monotonic() - t0:.0f} s; installing {' '.join(packages)}", flush=True)
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    for argv in (["dpkg", "--configure", "-a"], ["apt-get", "update", "-q"], ["apt-get", "install", "-y", "-q", *packages]):
        subprocess.run(argv, check=True, env=env)


def ensure() -> None:
    """Call first in a job's main. Returns only inside the study venv, or at once on a machine with no /opt/pg, which is a
    laptop dry run: nothing there may reach AWS."""
    if sys.prefix == VENV or not pathlib.Path("/opt/pg").is_dir():
        return
    if not pathlib.Path(VENV, "bin", "python").exists():
        subprocess.run(f"aws s3 cp {TARBALL} - --region us-east-1 | tar xzf - -C /opt/pg", shell=True, check=True)
    assert pathlib.Path(VENV, "bin", "python").exists(), f"{TARBALL} did not unpack to {VENV}"
    if not pathlib.Path("/usr/include/python3.12/Python.h").exists():  # Triton compiles cuda_utils.c against it
        apt_install("python3.12-dev")
    os.environ["CUDA_HOME"] = VENV  # xlstm's unused sLSTM extension reads it at import
    os.execv(f"{VENV}/bin/python", [f"{VENV}/bin/python", "-m", sys.modules["__main__"].__spec__.name, *sys.argv[1:]])
