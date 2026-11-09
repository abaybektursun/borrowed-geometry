"""J0c `sandbox`, check G-SEAL: every claim SPEC 7 and 9.1 make about the kernel's sandbox, tried on the instance.

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_sandbox --args " --python /opt/pg/venv/bin/python" ...
    python -m infra.aws_pg.jobs.bytegraft_sandbox --plan --out /tmp/x     prints the argv of each sandbox mode, runs nothing

Two sandbox modes, in the order of 9.1:
    userns  bwrap --unshare-all --clearenv, started by root, uid 1000 inside a user namespace. Ubuntu 24.04's
            AppArmor rule may stop it, so kernel.apparmor_restrict_unprivileged_userns=0 is set first.
    rootns  bwrap --unshare-pid --unshare-ipc --unshare-net --unshare-uts from root, with setpriv dropping to
            uid 1000 inside, and an iptables -m owner egress rule as a second layer. Used if GPU nodes do not
            work under userns.
The first sandbox mode where the GPU works is chosen and written to metrics.json as `route`. Every other probe runs
in that mode. `bytegraft_editor` builds its kernel with the same functions, so what passed here is what runs.

Every probe carries its control: the same act where it must succeed, so a probe that cannot fail reads as
failed. metrics.json is rewritten after every probe, so a killed job keeps what it learned.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

from infra.pg import bytegraft_kernel as kernel_module
from infra.pg.bytegraft_kernel import CgroupControl, KernelHost, Refused, open_under
from infra.pg.bytegraft_scorer import take_patch

ROUTES = ("userns", "rootns")
KERNEL_UID = 1000
CGROUP_ROOT = Path("/sys/fs/cgroup")
KERNEL_MEMORY_MAX = 40 << 30         # 9.1
KERNEL_CPU_MAX = "600000 100000"     # 6 of 8 vCPU, 9.1
QUOTA_GB = 120                       # on the 200 GB root, which also holds 35 GB of weights (NOTES_harness S6)
SHM_NAME = "bytegraft_probe"
CANARY = "BYTEGRAFT_PARENT_ENV_CANARY"
PATTERN = 0x5ca1ab1e0ddba11          # the scorer's buffer in the residual scan
PATTERN_MB = 256


@dataclass
class Paths:
    """Host side of every mount the kernel gets. Nothing else on the instance is visible to it."""
    scratch: str          # read-write, inside the quota
    outbox: str           # read-write, inside the quota
    inputs: str           # read-only: dev, probe, guard_proxy, D_c, D_o, word lists, start patch, kernel config
    bank: str             # read-only: the editor's data folder; empty in a notes-withheld run
    lib: str              # read-only: helper library and core modules, at infra/pg
    hf: str               # read-only: weights and tokenizer
    venvs: tuple          # read-only: Python environments


def scrubbed_env() -> dict:
    """bwrap's pid 1 keeps its parent's environment at /proc/1/environ (J0c, 2026-11-06), so bwrap itself starts from this."""
    return {"PATH": "/usr/bin:/bin"}


def sandbox_env() -> list[str]:
    """--clearenv keeps nothing, so this is the kernel's whole environment."""
    env = {"HOME": "/work/scratch", "PATH": "/usr/bin:/bin", "PYTHONPATH": "/work/lib", "LANG": "C.UTF-8",
           "CUDA_HOME": "/opt/pg/venv-bg", "TRITON_CACHE_DIR": "/work/scratch/.triton", "HF_HOME": "/work/hf", "HF_HUB_CACHE": "/work/hf/hub",
           "HF_MODULES_CACHE": "/work/scratch/.hf_modules", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1", "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu"}
    return [x for k, v in env.items() for x in ("--setenv", k, v)]


def gpu_binds() -> list[str]:
    nodes = sorted(glob.glob("/dev/nvidia*"))
    return [x for n in nodes for x in ("--dev-bind", n, n)] + ["--ro-bind", "/proc/driver/nvidia", "/proc/driver/nvidia"]


def bwrap_argv(route: str, p: Paths, command: list[str], gpu: bool = True) -> list[str]:
    if route == "userns":
        flags = ["--unshare-all", "--unshare-user", "--uid", str(KERNEL_UID), "--gid", str(KERNEL_UID)]
        drop: list[str] = []
    elif route == "rootns":
        flags = ["--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts",
                 "--cap-add", "CAP_SETUID", "--cap-add", "CAP_SETGID", "--cap-add", "CAP_SETPCAP"]
        drop = ["setpriv", f"--reuid={KERNEL_UID}", f"--regid={KERNEL_UID}", "--clear-groups",
                "--inh-caps=-all", "--bounding-set=-all", "--no-new-privs"]
    else:
        raise ValueError(f"unknown sandbox mode {route!r}")
    system = ["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
              "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
              "--ro-bind", "/etc/passwd", "/etc/passwd", "--ro-bind", "/sys", "/sys",
              "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp"]
    work = ["--bind", p.scratch, "/work/scratch", "--bind", p.outbox, "/work/outbox", "--ro-bind", p.inputs, "/work/in",
            "--ro-bind", p.bank, "/work/bank", "--ro-bind", p.lib, "/work/lib", "--ro-bind", p.hf, "/work/hf"]
    venvs = [x for v in p.venvs for x in ("--ro-bind", v, v)]
    return ["bwrap", *flags, "--clearenv", "--die-with-parent", "--new-session", *system, *work, *venvs,
            *(gpu_binds() if gpu else []), *sandbox_env(), "--chdir", "/work/scratch", *drop, *command]


def make_cgroup(name: str, memory_max: int = KERNEL_MEMORY_MAX, cpu_max: str = KERNEL_CPU_MAX) -> Path:
    """A cgroup v2 directory with the 9.1 limits, one level under the root."""
    (CGROUP_ROOT / "cgroup.subtree_control").write_text("+cpu +memory")
    path = CGROUP_ROOT / name
    path.mkdir(exist_ok=True)
    (path / "memory.max").write_text(str(memory_max))
    (path / "memory.swap.max").write_text("0")
    (path / "cpu.max").write_text(cpu_max)
    return path


def in_cgroup(path, argv: list[str]) -> list[str]:
    """argv with its first process placed in the cgroup before it starts."""
    return ["sh", "-c", 'echo $$ > "$0/cgroup.procs" && exec "$@"', str(path), *argv]


def mount_quota(image: Path, mountpoint: Path, gb: int) -> None:
    """A sparse ext4 image is a hard byte limit for everything under it, whatever writes there."""
    mountpoint.mkdir(parents=True, exist_ok=True)
    subprocess.run(["truncate", "-s", f"{gb}G", str(image)], check=True)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-m", "0", str(image)], check=True)
    subprocess.run(["mount", "-o", "loop", str(image), str(mountpoint)], check=True)


def ensure_bwrap() -> None:
    """The AMI's bake log shows no bubblewrap (RESEARCH_harness, Not established)."""
    if shutil.which("bwrap") is None:
        env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
        subprocess.run(["apt-get", "update", "-q"], check=True, env=env)
        subprocess.run(["apt-get", "install", "-y", "-q", "bubblewrap"], check=True, env=env)


def set_apparmor() -> None:
    """9.1: the sysctl that lets a user namespace with mounts run on Ubuntu 24.04."""
    subprocess.run(["sysctl", "-w", "kernel.apparmor_restrict_unprivileged_userns=0"], check=True, capture_output=True)


def egress_rule() -> None:
    """Second layer of the rootns mode: nothing owned by the kernel's uid leaves the instance."""
    for tool in ("iptables", "ip6tables"):
        subprocess.run([tool, "-A", "OUTPUT", "-m", "owner", "--uid-owner", str(KERNEL_UID), "-j", "REJECT"], check=True)


def choose_route(gpu_ok: dict) -> str | None:
    """First sandbox mode of 9.1 where the GPU works."""
    return next((r for r in ROUTES if gpu_ok.get(r)), None)


# --- code run inside the sandbox ----------------------------------------------------------------------------

GPU_CODE = """
import torch
x = torch.randn(512, 512, device="cuda", requires_grad=True)
(x @ x).sum().backward()
print(torch.cuda.get_device_name(0), float(x.grad.abs().sum()) > 0)
"""
IDENTITY_CODE = """
import json, os, pathlib, socket
def reach(host, port):
    try:
        socket.create_connection((host, port), 3).close()
        return True
    except OSError:
        return False
caps = [x for x in open("/proc/self/status") if x.startswith("CapEff")][0].split()[1]
try:
    pid1_env = pathlib.Path("/proc/1/environ").read_bytes().decode("latin-1")
except PermissionError:
    pid1_env = "unreadable"
print(json.dumps({"uid": os.getuid(), "cap_eff": caps, "env": sorted(os.environ), "net": reach("1.1.1.1", 443),
                  "pid1_env": pid1_env,
                  "imds": reach("169.254.169.254", 80), "repo": pathlib.Path("/opt/pg/repo").exists(),
                  "out": pathlib.Path("/work/out").exists(), "shm": sorted(os.listdir("/dev/shm"))}))
pathlib.Path("/dev/shm/inside_only").write_text("x")
"""
SYMLINK_CODE = """
import os
os.makedirs("/work/outbox/evil_file", exist_ok=True)
os.symlink("/etc/passwd", "/work/outbox/evil_file/patch.json")
os.symlink("/etc/passwd", "/work/outbox/evil_file/patch.safetensors")
os.symlink("/etc", "/work/outbox/evil_dir")
os.makedirs("/work/outbox/plain", exist_ok=True)
open("/work/outbox/plain/patch.json", "w").write("[]")
"""
MEM_CODE = "x = bytearray({n}); x[::4096] = b'x' * len(x[::4096]); print(len(x))"
SPIN_CODE = """
import subprocess, sys, time
ps = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(8)]
time.sleep({seconds})
for p in ps:
    p.kill()
"""
COUNT_CODE = """
import time
n = 0
while True:
    n += 1
    open("/work/scratch/count", "w").write(str(n))
    time.sleep(0.05)
"""
GPU_COUNT_CODE = """
import pathlib, torch
x = torch.randn(1024, 1024, device="cuda")
want = float(x.sum())
n = 0
while True:
    y = x @ x
    n += 1
    if float(x.sum()) != want:
        raise SystemExit("memory changed")
    pathlib.Path("/work/scratch/gpu_count.tmp").write_text(str(n))
    pathlib.Path("/work/scratch/gpu_count.tmp").replace("/work/scratch/gpu_count")
"""
OTHER_GPU_CODE = """
import torch
x = torch.randn(2048, 2048, device="cuda")
print(float((x @ x).abs().sum()) > 0)
"""
SCAN_CODE = """
import torch
n = {mb} * (1 << 20) // 8
found, blocks = 0, []
free = torch.cuda.mem_get_info()[0]
for _ in range(free // (n * 8) - 1):
    y = torch.empty(n, dtype=torch.int64, device="cuda")      # uninitialized on purpose
    found += int((y == {pattern}).sum())
    blocks.append(y)
print(found, len(blocks))
"""
CONTROL_CODE = """
import torch
n = {mb} * (1 << 20) // 8
x = torch.full((n,), {pattern}, dtype=torch.int64, device="cuda")
del x
y = torch.empty(n, dtype=torch.int64, device="cuda")          # the allocator's cached block
print(int((y == {pattern}).sum()))
"""
WRITER_CODE = """
import sys, torch
n = {mb} * (1 << 20) // 8
x = torch.full((n,), {pattern}, dtype=torch.int64, device="cuda")
del x
torch.cuda.empty_cache()
print("freed", flush=True)
sys.stdin.readline()
"""
TRITON_FILE = """
import os, torch, triton, triton.language as tl
@triton.jit
def add(a, b, c, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(c + i, tl.load(a + i, mask=i < n) + tl.load(b + i, mask=i < n), mask=i < n)
a = torch.ones(1024, device="cuda"); c = torch.zeros(1024, device="cuda")
add[(1,)](a, a, c, 1024, BLOCK=1024)
print(float(c.sum()), sorted(os.listdir(os.environ["TRITON_CACHE_DIR"]))[:3])
"""
TRITON_CODE = f"""
import runpy
open("/work/scratch/triton_probe.py", "w").write({TRITON_FILE!r})
runpy.run_path("/work/scratch/triton_probe.py")
"""  # Triton reads a kernel's source lines, so it needs a real file
TOKEN_CODE = """
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/work/hf/hub/models--" + {repo!r}.replace("/", "--") + "/snapshots/" + {rev!r})
print(len(tok.encode("spell")))
"""


class Probes:
    def __init__(self, a, paths: Paths, out: Path):
        self.a, self.p, self.out = a, paths, out
        self.route = None
        self.results: dict = {}
        self.metrics: dict = {"gate": "G-SEAL", "route": None, "routes_tried": {}, "probes": self.results, "ok": False}

    def save(self) -> None:
        (self.out / "metrics.json").write_text(json.dumps(self.metrics, indent=1))

    def note(self, name: str, ok: bool, expected: str, got, control=None) -> None:
        self.results[name] = {"ok": bool(ok), "expected": expected, "got": got, "control": control}
        self.save()
        print(f"[J0c] {'PASS' if ok else 'FAIL'} {name}: got {got}, control {control}", flush=True)

    def inside(self, code: str, route=None, cgroup=None, timeout: float = 300, gpu: bool = True) -> subprocess.CompletedProcess:
        argv = bwrap_argv(route or self.route, self.p, [self.a.python, "-c", textwrap.dedent(code)], gpu=gpu)
        if cgroup is not None:
            argv = in_cgroup(cgroup, argv)
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=scrubbed_env())

    def start_inside(self, code: str, cgroup) -> subprocess.Popen:
        argv = in_cgroup(cgroup, bwrap_argv(self.route, self.p, [self.a.python, "-c", textwrap.dedent(code)]))
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE, text=True, env=scrubbed_env())

    def pick_route(self) -> None:
        ensure_bwrap()
        self.metrics["bwrap"] = subprocess.run(["bwrap", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        set_apparmor()
        self.metrics["apparmor_sysctl"] = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns").read_text().strip()
        for route in ROUTES:
            if route == "rootns":
                egress_rule()
            done = self.inside(GPU_CODE, route=route)
            self.metrics["routes_tried"][route] = {"ok": done.returncode == 0, "stdout": done.stdout[-500:], "stderr": done.stderr[-2000:]}
            self.save()
            if done.returncode == 0:
                break
        self.route = choose_route({r: v["ok"] for r, v in self.metrics["routes_tried"].items()})
        self.metrics["route"] = self.route
        self.save()
        if self.route is None:
            raise RuntimeError("the GPU works in neither sandbox mode; see metrics.json")

    def identity(self) -> None:
        host_imds = subprocess.run(["curl", "-s", "-o", "/dev/null", "-m", "3", "-w", "%{http_code}", "http://169.254.169.254/latest/meta-data/"],
                                   capture_output=True, text=True).stdout
        host_net = subprocess.run(["curl", "-s", "-o", "/dev/null", "-m", "5", "-w", "%{http_code}", "https://api.anthropic.com/"],
                                  capture_output=True, text=True).stdout
        host_file = Path("/dev/shm") / SHM_NAME
        host_file.write_text("x")
        got = json.loads(self.inside(IDENTITY_CODE).stdout)
        leaked = [k for k in got["env"] if k.startswith(("AWS", "ANTHROPIC", "PG_"))]
        self.note("nonroot", got["uid"] != 0, "uid is not 0", got["uid"], "root outside")
        self.note("no_capabilities", int(got["cap_eff"], 16) == 0, "CapEff 0", got["cap_eff"])
        self.note("clear_env", not leaked and CANARY not in got["env"], "no AWS, ANTHROPIC or PG_ names", got["env"])
        self.note("pid1_env", CANARY not in got["pid1_env"] and "PG_" not in got["pid1_env"], "bwrap starts from a scrubbed env, so no job variable is at /proc/1/environ",
                  got["pid1_env"][:300], "the unscrubbed form exposed PG_ names on 2026-11-06")
        self.note("no_network", not got["net"], "1.1.1.1:443 unreachable", got["net"], {"host_https_status": host_net})
        self.note("no_imds", not got["imds"], "169.254.169.254 unreachable", got["imds"], {"host_status": host_imds})
        self.note("no_repo", not got["repo"], "/opt/pg/repo absent", got["repo"], Path("/opt/pg/repo").exists())
        self.note("no_out", not got["out"], "/work/out absent", got["out"], self.out.exists())
        self.note("private_shm", SHM_NAME not in got["shm"] and not (Path("/dev/shm") / "inside_only").exists(),
                  "neither side sees the other's /dev/shm", got["shm"], host_file.exists())
        host_file.unlink()

    def symlink(self) -> None:
        done = self.inside(SYMLINK_CODE)
        assert done.returncode == 0, done.stderr
        codes = {}
        for name in ("evil_file", "evil_dir"):
            dest = Path(self.a.work) / "probe_patch" / name
            shutil.rmtree(dest, ignore_errors=True)
            try:
                take_patch(self.p.outbox, name, dest, 1000)
                codes[name] = "accepted"
            except Refused as e:
                codes[name] = e.code
        fd = open_under(self.p.outbox, "plain/patch.json")
        os.close(fd)
        self.note("symlink_refused", set(codes.values()) == {"symlink"}, "both refused with code symlink", codes, "a plain file opens")

    def limits(self) -> None:
        small = make_cgroup("bytegraft_probe_mem", memory_max=1 << 30)
        over = self.inside(MEM_CODE.format(n=2 << 30), cgroup=small, gpu=False)
        under = self.inside(MEM_CODE.format(n=1 << 29), cgroup=small, gpu=False)
        self.note("memory_max", over.returncode != 0 and under.returncode == 0, "2 GiB over a 1 GiB limit dies, 0.5 GiB lives",
                  over.returncode, under.returncode)
        cg = make_cgroup("bytegraft_probe_cpu")
        control = CgroupControl(cg)
        seconds = 8
        c0, t0 = control.cpu_seconds(), time.monotonic()
        self.inside(SPIN_CODE.format(seconds=seconds), cgroup=cg, gpu=False)
        share = (control.cpu_seconds() - c0) / (time.monotonic() - t0)
        self.note("cpu_max", 4.5 <= share <= 6.3, "8 spinning processes use 4.5 to 6.3 CPUs", round(share, 2), "cpu.max 6 of 8")

    def freeze(self) -> None:
        cg = make_cgroup("bytegraft_probe_freeze")
        control = CgroupControl(cg)
        proc = self.start_inside(COUNT_CODE, cg)
        counter = Path(self.p.scratch) / "count"
        time.sleep(5)

        def read() -> int:
            return int(counter.read_text() or 0)

        running = [read(), time.sleep(1), read()]
        control.freeze()
        time.sleep(0.2)
        frozen = [read(), time.sleep(3), read()]
        control.thaw()
        time.sleep(1)
        after = read()
        control.kill()
        proc.wait()
        self.note("freeze", frozen[0] == frozen[2] and after > frozen[2], "counter stands while paused (cgroup freeze), moves after thaw",
                  [frozen[0], frozen[2], after], {"running": [running[0], running[2]]})

    def freeze_gpu(self) -> None:
        """9.1's actual case: a kernel with live GPU work is paused (cgroup freeze), another process uses the GPU, the kernel
        wakes with its memory intact."""
        cg = make_cgroup("bytegraft_probe_gpu")
        control = CgroupControl(cg)
        proc = self.start_inside(GPU_COUNT_CODE, cg)
        counter = Path(self.p.scratch) / "gpu_count"
        deadline = time.monotonic() + 120
        while not counter.exists():
            if time.monotonic() > deadline or proc.poll() is not None:
                raise RuntimeError(f"GPU counter never started: {proc.stderr.read()[-500:]}")
            time.sleep(0.2)
        control.freeze()
        a = int(counter.read_text())
        other = subprocess.run([self.a.python, "-c", textwrap.dedent(OTHER_GPU_CODE)], capture_output=True, text=True)
        b = int(counter.read_text())
        control.thaw()
        time.sleep(5)
        c = int(counter.read_text())
        alive = proc.poll() is None
        control.kill()
        proc.wait()
        self.note("freeze_gpu", a == b and c > b and alive and other.returncode == 0,
                  "counter stands, another process runs on the GPU, the kernel continues", [a, b, c, alive], other.stdout[-50:])

    def kernel_cycle(self) -> None:
        """The real KernelHost in the chosen sandbox mode: a normal cell, SIGINT through bwrap, SIGKILL, restart, pause."""
        lib = Path(self.p.lib) / "infra" / "pg"
        lib.mkdir(parents=True, exist_ok=True)
        (lib.parent / "__init__.py").touch()
        (lib / "__init__.py").touch()
        shutil.copyfile(Path(kernel_module.__file__), lib / "bytegraft_kernel.py")
        cg = make_cgroup("bytegraft_probe_kernel")
        worker = [self.a.python, "-m", "infra.pg.bytegraft_kernel", "--capture", "/work/scratch/.cell_output"]
        host = KernelHost(in_cgroup(cg, bwrap_argv(self.route, self.p, worker)), self.p.scratch, CgroupControl(cg),
                          env=dict(os.environ), grace_s=5.0, tick_s=1.0)
        host.start()
        cells = [host.run_cell("x = 1\nprint(x)", 30),
                 host.run_cell("import time\ntime.sleep(60)", 2),
                 host.run_cell("print(x)", 30),
                 host.run_cell("import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(60)", 2),
                 host.run_cell("print('x' in globals())", 30)]
        host.close()
        got = [c["outcome"] for c in cells]
        ok = got == ["ok", "interrupted", "ok", "killed", "ok"] and cells[2]["stdout"].strip() == "1" and cells[4]["stdout"].strip() == "False"
        self.note("kernel_cycle", ok, "ok, interrupted with variables kept, killed, restarted with variables lost", got,
                  [round(c["seconds"], 1) for c in cells])

    def residual(self) -> None:
        """9.1 and T17: the scorer's pattern is not readable by the kernel after free. The same-process control
        shows the scan finds the pattern when it is there."""
        pattern, mb = PATTERN, PATTERN_MB
        control = self.inside(CONTROL_CODE.format(mb=mb, pattern=pattern))
        found = int(control.stdout.split()[0]) if control.returncode == 0 else -1
        writer = subprocess.Popen([self.a.python, "-c", textwrap.dedent(WRITER_CODE.format(mb=mb, pattern=pattern))],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert writer.stdout.readline().strip() == "freed"
        alive = self.inside(SCAN_CODE.format(mb=mb, pattern=pattern))
        writer.stdin.close()
        writer.wait()
        ended = self.inside(SCAN_CODE.format(mb=mb, pattern=pattern))
        self.note("gpu_residual", found > 0 and alive.stdout.split()[:1] == ["0"] and ended.stdout.split()[:1] == ["0"],
                  "pattern 0 times from the kernel, more than 0 in the same-process control",
                  {"writer_alive": alive.stdout.split(), "writer_ended": ended.stdout.split()},
                  {"same_process_found": found})

    def caches(self) -> None:
        triton = self.inside(TRITON_CODE)
        self.note("triton_cache", triton.returncode == 0 and triton.stdout.split()[0] == "2048.0",
                  "a Triton kernel compiles and runs with a writable cache", triton.stdout[-300:], triton.stderr[-500:])
        token = self.inside(TOKEN_CODE.format(repo=self.a.tokenizer_repo, rev=self.a.tokenizer_revision))
        self.note("hf_home", token.returncode == 0, "the tokenizer loads with no network", token.stdout[-100:], token.stderr[-500:])

    def quota(self) -> None:
        image, mountpoint = Path(self.a.work) / "probe_quota.img", Path(self.a.work) / "probe_quota"
        mount_quota(image, mountpoint, 1)
        wrote = subprocess.run(["dd", "if=/dev/zero", f"of={mountpoint}/fill", "bs=1M", "count=1536"], capture_output=True, text=True)
        subprocess.run(["umount", str(mountpoint)], check=True)
        image.unlink()
        df = subprocess.run(["df", "-BG", "--output=target,size,avail", "/", self.a.work], capture_output=True, text=True).stdout
        self.note("quota", wrote.returncode != 0 and "No space" in wrote.stderr, "a write past a 1 GiB image gets ENOSPC", wrote.stderr[-120:], df)

    def sealed(self) -> None:
        if not self.a.sealed_bucket:
            self.note("sealed_bucket", False, "default role refused, scorer role reads", "not run: no --sealed-bucket given")
            return
        done = subprocess.run(["aws", "s3", "ls", f"s3://{self.a.sealed_bucket}/"], capture_output=True, text=True)
        denied = "AccessDenied" in done.stderr
        ok = denied if self.a.sealed_expect == "refused" else done.returncode == 0
        self.note("sealed_bucket", ok, f"this role is {self.a.sealed_expect}", done.stderr[-200:] or done.stdout[-200:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/j0c")
    ap.add_argument("--python", default="/opt/pg/venv/bin/python", help="the kernel's interpreter")
    ap.add_argument("--venvs", default="/opt/pg/venv", help="comma list, bound read-only")
    ap.add_argument("--hf", default="/opt/hf-cache/hf")
    ap.add_argument("--tokenizer-repo", default="allenai/dolma2-tokenizer")
    ap.add_argument("--tokenizer-revision", default="5292e5d6c0f40b67cc765fe41bec991cf4345b5c")
    ap.add_argument("--sealed-bucket", default=None)
    ap.add_argument("--sealed-expect", choices=("refused", "reads"), default="refused")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing

    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    paths = Paths(*(str(work / x) for x in ("scratch", "outbox", "in", "bank", "lib")), a.hf, tuple(a.venvs.split(",")))
    if a.plan:
        for route in ROUTES:
            print(route, json.dumps(bwrap_argv(route, paths, [a.python, "-c", "pass"], gpu=False)))
        return
    for x in ("scratch", "outbox", "in", "bank", "lib"):
        (work / x).mkdir(parents=True, exist_ok=True)
        os.chmod(work / x, 0o777)

    probes = Probes(a, paths, out)
    probes.pick_route()
    probes.identity()
    probes.symlink()
    probes.limits()
    probes.freeze()
    probes.freeze_gpu()
    probes.kernel_cycle()
    probes.residual()
    probes.caches()
    probes.quota()
    probes.sealed()
    probes.metrics["ok"] = all(r["ok"] for r in probes.results.values())
    probes.save()
    print("BYTEGRAFT_J0C_OK" if probes.metrics["ok"] else "BYTEGRAFT_J0C_FAILED", flush=True)
    sys.exit(0 if probes.metrics["ok"] else 1)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
