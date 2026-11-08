"""BYTEGRAFT kernel: one persistent Python namespace behind JSON lines (SPEC 9.1, 9.2, ENGINEERING.md).

Run as a module this file is the worker. It reads requests on stdin and writes replies on a private dup of
stdout, while a cell's fd 1 and 2 go to a capture file:

    request : {"cell": n, "code": "...", "limit_s": 3300}
    reply   : {"cell": n, "stdout": "...", "error": null, "seconds": 12.1}

`KernelHost` is the side that owns the pipes, in the loop process. It holds the clock and the signals, since a
cell can hang in C code and can ignore SIGINT: at the limit SIGINT, 30 s later SIGKILL, then a restart with
variables lost. Seconds always come from the host's clock, never from the worker's reply.

Between cells the kernel is paused (cgroup freezer), so nothing a cell left running can use the GPU uncharged or run beside
the scorer. `CgroupControl` is the real control. `ProcessControl` is the same four verbs on a process group,
for the laptop dry run, which has no cgroups.

This file imports only the standard library at the top: the loop process has no torch.
"""
from __future__ import annotations

import argparse
import ast
import errno
import importlib
import json
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

OUTPUT_CAP = 10_000       # characters, SPEC 9.2
GRACE_S = 30              # SIGINT to SIGKILL
START_LIMIT_S = 600       # a kernel that is not ready by then raises
MAX_LINE = 1 << 21        # a reply line over 2 MiB is a broken protocol


class Refused(Exception):
    """A request refused by a fixed rule. `code` is a fixed string the editor reads; `detail` holds no secrets."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def open_under(root, rel: str) -> int:
    """Read-only fd of the regular file `rel` under `root`, with O_NOFOLLOW at every step of the path."""
    parts = Path(rel).parts
    if not parts or Path(rel).is_absolute() or ".." in parts:
        raise Refused("bad_path", rel)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    for part in parts[:-1]:
        try:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.ELOOP, errno.ENOTDIR):
                raise Refused("symlink", rel) from e
            if e.errno == errno.ENOENT:
                raise Refused("missing", rel) from e
            raise
        os.close(fd)
        fd = child
    try:
        out = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise Refused("symlink", rel) from e
        if e.errno == errno.ENOENT:
            raise Refused("missing", rel) from e
        raise
    finally:
        os.close(fd)
    st = os.fstat(out)
    if not stat.S_ISREG(st.st_mode):
        os.close(out)
        raise Refused("not_regular", rel)
    if st.st_nlink != 1:
        os.close(out)
        raise Refused("hardlink", rel)
    return out


def cut(text: str, cap: int = OUTPUT_CAP) -> str:
    """text with its middle removed so that the result holds at most `cap` characters."""
    if len(text) <= cap:
        return text
    mark = f"\n[output cut, {len(text):,} characters in all]\n"
    keep = cap - len(mark)
    return text[: keep * 6 // 10] + mark + text[-(keep - keep * 6 // 10):]


def read_capture(fd: int, cap: int = OUTPUT_CAP) -> str:
    """Head and tail of an open capture file, without reading a huge file whole."""
    size = os.fstat(fd).st_size
    if size <= 4 * cap:
        text = os.pread(fd, size, 0).decode("utf-8", "replace")
    else:
        head = os.pread(fd, 2 * cap, 0).decode("utf-8", "replace")
        tail = os.pread(fd, 2 * cap, size - 2 * cap).decode("utf-8", "replace")
        text = head + "\n" * 2 + tail
    return cut(text, cap)


def load_core(name: str):
    """The core modules as one namespace: models, items, score, fit, free_gpu_gb, free_gpu.

    "real" imports the ENGINEERING.md modules. "module:attr" names a fake for tests; attr is a function that
    returns the namespace. Scorer and helper library reach core through this and nothing else."""
    if name != "real":
        module, attr = name.split(":")
        return getattr(importlib.import_module(module), attr)()
    import torch
    from infra.pg import bytegraft_fit, bytegraft_items, bytegraft_models, bytegraft_score

    return SimpleNamespace(models=bytegraft_models, items=bytegraft_items, score=bytegraft_score, fit=bytegraft_fit,
                           free_gpu_gb=lambda: torch.cuda.mem_get_info()[0] / 2**30, free_gpu=torch.cuda.empty_cache)


# --- the tool-use record (adoptions A10) --------------------------------------------------------------------

def _int_dtype(value) -> bool:
    return str(getattr(value, "dtype", "")).replace("torch.", "").startswith(("int", "uint"))


def _integer_like(value) -> bool:
    """A Python int, or a numpy or torch integer scalar (a 0-d array or tensor of an integer dtype)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (getattr(value, "shape", None) == () and _int_dtype(value))


def summary(value):
    """A call argument as the record keeps it: numbers, short strings and lists of numbers as they are (layer and neuron
    lists), an item as its id, a list of items as its length, a tensor or array of floats as its type and shape only. A 0-d array
    or tensor is its number, and a list of numpy or torch integers is a list of ints (review of 2026-11-08, C5)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, dict):
        return {"id": value["id"]} if "id" in value else f"dict of {len(value)}"
    shape = getattr(value, "shape", None)
    if shape is not None:
        if len(shape) == 0:
            return summary(value.item())
        if len(shape) == 1 and _int_dtype(value):
            return [int(v) for v in value.tolist()]
        return f"{type(value).__name__} {list(shape)}"
    if isinstance(value, (list, tuple, range, set)):
        rows = list(value)
        if all(isinstance(v, (bool, int, float)) for v in rows):
            return rows
        if all(_integer_like(v) for v in rows):
            return [int(v) for v in rows]
        if all(isinstance(v, dict) and "id" in v for v in rows):
            return f"{len(rows)} items"
        return f"{type(value).__name__} of {len(rows)}"
    return type(value).__name__


def record_calls(namespace: dict, names, path: str, module=None) -> None:
    """Replaces each named function in `namespace` (the editor's) and, when `module` is given, the module's attribute of that name
    (calls written `bytegraft_lib.<fn>`) with one wrapper that appends {"fn", "args_summary", "time"} to `path` and then runs it.
    A depth counter keeps the calls the library makes inside itself, which go through the module's attributes, out of the record:
    only a call made while no recorded function is running is written (review of 2026-11-08, C5)."""
    import functools
    import inspect

    depth = {"n": 0}

    def wrap(name, fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def call(*args, **kwargs):
            if depth["n"] == 0:
                bound = sig.bind(*args, **kwargs)
                row = {"fn": name, "args_summary": {k: summary(v) for k, v in bound.arguments.items()},
                       "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                with open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
            depth["n"] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                depth["n"] -= 1
        return call

    for name in names:
        fn = getattr(module, name, None) if module is not None else namespace.get(name)
        if not inspect.isfunction(fn):
            continue
        wrapped = wrap(name, fn)
        if namespace.get(name) is fn:
            namespace[name] = wrapped
        if module is not None:
            setattr(module, name, wrapped)


# --- worker -----------------------------------------------------------------------------------------------

def exec_cell(code: str, ns: dict) -> None:
    """Run a cell. If its last statement is an expression, print the repr of a value that is not None."""
    tree = ast.parse(code, "<cell>")
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<cell>", "exec"), ns)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
        if value is not None:
            print(repr(value))


def fresh_capture(path: Path) -> None:
    """The last cell owned this path and may have left anything there. A restart must still come up."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def worker(capture: str, startup: str) -> None:
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    fresh_capture(Path(capture))
    out = os.open(capture, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
    reader = os.open(capture, os.O_RDONLY | os.O_NOFOLLOW)
    os.dup2(out, 1)
    os.dup2(out, 2)
    sys.stdout = sys.stderr = open(1, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # outside a cell a late SIGINT must not end the worker

    ns: dict = {"__name__": "__main__"}
    if startup:
        exec(startup, ns)
    proto.write(json.dumps({"ready": True, "pid": os.getpid()}) + "\n")

    for line in requests:
        req = json.loads(line)
        os.ftruncate(out, 0)
        t0 = time.monotonic()
        error = None
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            exec_cell(req["code"], ns)
        except BaseException:                         # a cell's failure of any kind is the editor's to read
            error = traceback.format_exc()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        sys.stdout.flush()
        proto.write(json.dumps({"cell": req["cell"], "stdout": read_capture(reader),
                                "error": None if error is None else cut(error),
                                "seconds": time.monotonic() - t0}) + "\n")


# --- host -------------------------------------------------------------------------------------------------

class ProcessControl:
    """Interrupt, kill, pause and resume (the cgroup freeze and thaw) on the worker's process group. The laptop's stand-in for a cgroup."""

    def __init__(self):
        self.pgid = None

    def attach(self, proc) -> None:
        self.pgid = proc.pid

    def _send(self, sig) -> None:
        """A group that is already gone is not an error here: the next read of the pipe reports the crash."""
        try:
            os.killpg(self.pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def interrupt(self) -> None:
        self._send(signal.SIGINT)

    def kill(self) -> None:
        self._send(signal.SIGKILL)

    def freeze(self) -> None:
        self._send(signal.SIGSTOP)

    def thaw(self) -> None:
        self._send(signal.SIGCONT)

    def cpu_seconds(self):
        """CPU seconds of the worker from `ps`, so a cell's progress can be read on the laptop too."""
        out = subprocess.run(["ps", "-o", "cputime=", "-p", str(self.pgid)], capture_output=True, text=True).stdout.strip()
        if not out:
            return None
        h, m, s = (["0", "0"] + out.replace("-", ":").split(":"))[-3:]
        return int(h) * 3600 + int(m) * 60 + float(s)


class CgroupControl:
    """The same verbs on a cgroup v2 directory. Everything the sandbox holds is in it, including `bwrap`."""

    def __init__(self, path):
        self.path = Path(path)

    def attach(self, proc) -> None:
        pass

    def pids(self) -> list[int]:
        return [int(x) for x in (self.path / "cgroup.procs").read_text().split()]

    def interrupt(self) -> None:
        """SIGINT to everything but `bwrap`: it does not forward signals, and SIGINT would end it."""
        for pid in self.pids():
            if Path(f"/proc/{pid}/comm").read_text().strip() != "bwrap":
                os.kill(pid, signal.SIGINT)

    def kill(self) -> None:
        (self.path / "cgroup.kill").write_text("1")

    def freeze(self) -> None:
        (self.path / "cgroup.freeze").write_text("1")
        deadline = time.monotonic() + 30
        while "frozen 1" not in (self.path / "cgroup.events").read_text():
            if time.monotonic() > deadline:
                raise RuntimeError(f"{self.path} did not pause (cgroup freeze) in 30 s")
            time.sleep(0.05)

    def thaw(self) -> None:
        (self.path / "cgroup.freeze").write_text("0")

    def cpu_seconds(self) -> float:
        usage = (self.path / "cpu.stat").read_text().split("\n")[0].split()
        if usage[0] != "usage_usec":
            raise RuntimeError(f"unexpected cpu.stat line {usage}")
        return int(usage[1]) / 1e6


def make_control(spec: dict):
    return CgroupControl(spec["path"]) if spec["kind"] == "cgroup" else ProcessControl()


class KernelHost:
    """Owns the worker's pipes. run_cell() is the only way code reaches the kernel."""

    def __init__(self, argv: list[str], capture_dir, control, env=None, cwd=None, stderr_path=None,
                 grace_s: float = GRACE_S, tick_s: float = 10.0, capture_name: str = ".cell_output"):
        self.argv, self.env, self.cwd = argv, env, cwd
        self.capture_dir, self.capture_name = str(capture_dir), capture_name
        self.control = control
        self.stderr_path = stderr_path
        self.grace_s, self.tick_s = grace_s, tick_s
        self.proc = None
        self.buffer = b""
        self.cell = 0
        self.restarts = 0

    def start(self) -> None:
        """Start the worker and pause it. `start_new_session` gives the process group ProcessControl needs."""
        stderr = open(self.stderr_path, "ab") if self.stderr_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                     env=self.env, cwd=self.cwd, start_new_session=True)
        if self.stderr_path:
            stderr.close()
        self.buffer = b""
        self.control.attach(self.proc)
        how, reply = self._wait(None, time.monotonic() + START_LIMIT_S, None)
        if how != "reply" or not reply.get("ready"):
            raise RuntimeError(f"kernel did not start ({how}); see {self.stderr_path}")
        self.control.freeze()

    def _wait(self, cell, deadline: float, tick):
        """("reply", dict), ("timeout", None), ("idle", reason) when `tick` returns one, or ("dead", None)."""
        fd = self.proc.stdout.fileno()
        next_tick = time.monotonic() + self.tick_s
        while True:
            if b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                try:
                    reply = json.loads(line)
                except json.JSONDecodeError:
                    return "dead", None                # a cell wrote on the private pipe
                if cell is None or reply.get("cell") == cell:
                    return "reply", reply
                continue                               # a stale reply from a cell that was interrupted
            now = time.monotonic()
            if now >= deadline:
                return "timeout", None
            ready, _, _ = select.select([fd], [], [], min(deadline - now, 0.25))
            if ready:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return "dead", None
                self.buffer += chunk
                if len(self.buffer) > MAX_LINE:
                    return "dead", None
            if tick is not None and time.monotonic() >= next_tick:
                why = tick()
                if why:
                    return "idle", why
                next_tick = time.monotonic() + self.tick_s

    def _send(self, req: dict) -> bool:
        try:
            self.proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError:
            return False
        return True

    def _captured(self) -> str:
        """What a killed cell printed. The kernel owns that file, so it is read under the O_NOFOLLOW rule."""
        try:
            fd = open_under(self.capture_dir, self.capture_name)
        except Refused as e:
            return f"[output not read: {e.code}]"
        text = read_capture(fd)
        os.close(fd)
        return text

    def run_cell(self, code: str, limit_s: float, tick=None) -> dict:
        """One cell, thawed for its length. `limit_s` is what the allotment has left; `tick` runs every tick_s and may
        return a reason to stop the cell (the health check). Returns the wire reply plus `outcome` (ok, error, interrupted,
        killed, crash), `why` (what stopped it) and `restarted`. `seconds` is the host's clock from send to the kernel paused
        again."""
        self.cell += 1
        n = self.cell
        t0 = time.monotonic()
        self.control.thaw()
        sent = self._send({"cell": n, "code": code, "limit_s": limit_s})
        how, reply = self._wait(n, t0 + limit_s, tick) if sent else ("dead", None)
        why = reply if how == "idle" else (f"passed its limit, the {limit_s:.0f} s left of the allotment" if how == "timeout" else None)
        interrupted = how in ("timeout", "idle")
        if interrupted:
            self.control.interrupt()
            how, reply = self._wait(n, time.monotonic() + self.grace_s, None)

        if how == "reply":
            self.control.freeze()
            outcome = "interrupted" if interrupted else ("error" if reply["error"] else "ok")
            return {"cell": n, "stdout": reply["stdout"], "error": reply["error"], "restarted": False,
                    "outcome": outcome, "why": why, "seconds": time.monotonic() - t0}

        killed = how == "timeout"
        self.control.kill()
        code_out = self.proc.wait()
        stdout = self._captured()
        self.restarts += 1
        self.start()
        outcome = "killed" if killed else "crash"
        error = (f"cell {why} and did not stop on SIGINT; killed" if killed
                 else f"kernel exited with code {code_out}")
        return {"cell": n, "stdout": stdout, "error": error, "restarted": True, "outcome": outcome, "why": why,
                "seconds": time.monotonic() - t0}

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.control.thaw()
            self.control.kill()
            self.proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True, help="capture file, at KernelHost's capture_dir/capture_name")
    ap.add_argument("--startup", default="", help="code run once in the namespace before the first cell")
    a = ap.parse_args()
    worker(a.capture, a.startup)


if __name__ == "__main__":
    main()
