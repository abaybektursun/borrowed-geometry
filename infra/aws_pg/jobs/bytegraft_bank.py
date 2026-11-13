"""BYTEGRAFT scripted jobs: one context and one way to save an entry (SPEC.md §3.6, §4.3, §5.4, §6).

A `Job` boots the helper library as the kernel does, holds `dev` and one `check` file, and saves each candidate through `bank`, which
writes the data contract inside the job's loop, adds the results-table row, and pushes both, so a killed job keeps what it read and a
relaunch skips what is in the results table.

    <out>/metrics.json                  poll this
    <out>/board/                        the results-table root (bytegraft_board.py)
    <out>/board/archive/<id>/           patch.*, patch_meta.json, entry.json, env.json, items_dev.parquet, items_check.parquet,
                                        items_fold.parquet, fit.parquet, fit.json, fit_ids.json, tensors.parquet, layers.parquet, neurons.npz
    <out>/samples/<id>.jsonl            one right and one wrong `dev` row per task, never a `check` item

`check` and the held-out guards stay under `--work`, which the job's sync never reaches. Item-level `check` rows sit in `archive/`, and
`build_mount` copies only patches, `tensors.parquet` and `neurons.npz` from there. `happened`, `taught` and `next` hold `dev` numbers only,
since they reach `BOARD_editor.md`.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import pickle
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from infra.aws_pg.jobs.bytegraft_env import jsonable, samples
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_fold as O
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

REGION = "us-east-1"
ARMS_FILE = pathlib.Path(__file__).resolve().parents[2] / "pg" / "bytegraft_arms.py"
LADDER = [100, 316, 1000, 3160, 10_000, 31_600, 100_000, 316_000, 1_000_000, 3_160_000, 10_000_000, 31_600_000, 100_000_000]
RUNGS = LADDER[2:]
GRADIENT_ITEMS = 16        # `dev` items behind each entry's gradient norms
BIG_N = 1_000_000          # past this, 20 draws of the shuffled comparison for carry, since each draw shuffles whole tensors
PROBE_LAYER = re.compile(r"\.mlp\.down_proj$")
SET_FILES = {"dev": "dev.jsonl", "probe": "probe.jsonl", "guard_proxy": "guard_proxy.jsonl", "d_c": "d_c.jsonl", "d_o": "d_o.jsonl",
             "train_words": "train_words.txt", "train_rand_words": "train_rand_words.txt", "vocab": "vocab.txt"}


def git_blob(path) -> str:
    """git's blob hash of one file, with no git on the instance."""
    data = pathlib.Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


RECIPE_FILES = (ARMS_FILE, ARMS_FILE.parent / "bytegraft_lib.py", ARMS_FILE.parent / "bytegraft_fit.py")


def recipe_blob(paths=RECIPE_FILES) -> str:
    """§4.2's recipe hash (an entry's `recipe_blob`, which `bytegraft_board.class_of` looks up in the tag's blobs): sha1 over each file's
    name and git blob hash, in order: bytegraft_arms.py, whose recipes call the library's fits, then bytegraft_lib.py (fit, factor_fit,
    gains, solve, prune) and bytegraft_fit.py (their loop). Until 2026-11-10 it was bytegraft_arms.py's git blob alone; entries stored
    before then hold that value."""
    h = hashlib.sha1()
    for path in paths:
        h.update(f"{pathlib.Path(path).name}\0{git_blob(path)}\n".encode())
    return h.hexdigest()


DEV_SCORERS = ("decode", "tf")


def add_args(ap) -> None:
    ap.add_argument("--dev-scorer", choices=DEV_SCORERS, default="decode",
                    help="v2.5: `dev` and search reads by decode_both, or by the teacher-forced scorer once the agreement check G-TWIN passed; check stays on decode")
    ap.add_argument("--bit-at", choices=("same", "next"), default="next", help='the teacher-forced scorer\'s bit convention; `decode_tf` refuses "same" since 948262231')
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/job", help="off the job's S3 sync; check and guards sit here")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--bank-s3", default=None, help="s3://.../results/bytegraft/bank/season_<k>/")
    ap.add_argument("--bank", default=None, help="a local folder with the same layout, for a dry run")
    ap.add_argument("--board-s3", default=None, help="the results-table root on S3")
    ap.add_argument("--board", default=None, help="a local results table to start from, for a dry run")
    ap.add_argument("--core", default="real", help="real, or module:function for a fake")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--guards", choices=("all", "picks"), default="all", help="§3.6 reads every entry that reaches check; picks is a budget lever")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rungs", default=None, help="comma list in place of the ladder, for a tiny model")
    ap.add_argument("--fit-json", default="{}", help="overrides on every fit's settings, for a dry run")
    ap.add_argument("--fit-steps", type=int, default=None, help="rehearsal only: steps of every fit")
    ap.add_argument("--fit-tokens", type=int, default=None, help="rehearsal only: tokens of every fit")
    ap.add_argument("--decode-procs", type=int, default=1, help="processes for a `decode` read, the job and the rest workers (`Readers`); round 1 sets 4")
    ap.add_argument("--state-dir", default="/dev/shm", help="where a multi-process read writes the state its processes load")


def s3(*args) -> None:
    subprocess.run(["aws", "s3", *args, "--only-show-errors", "--region", REGION], check=True)


@dataclass
class Cand:
    """One results-table entry to read. A reference has a `state` and no `patch`, and N counts all entries."""
    id: str
    chain: list
    tools: list
    family: str
    patch: M.Patch | None = None
    state: dict | None = None
    N: int | None = None
    cap: int | None = None
    parents: list = field(default_factory=list)
    record: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)      # extra results-table fields
    pick: bool = True                               # read by the guards under --guards picks


READER_SCORERS = {"decode": Z.decode, "decode_both": Z.decode_both}     # the reads `Readers` takes; any other scorer runs in the job
WORKER_GB = 6.5            # one read worker's S model: on the GPU during a read, parked in host memory between reads (C48)
SPARE_GPU_GB = 4           # GPU memory left free beside the job and the workers of one read


def read_workers(started: int, free_gb: float) -> int:
    """Workers one read takes: min(started, floor((free − SPARE_GPU_GB) / WORKER_GB)); 0 means the job reads alone."""
    return min(started, max(0, math.floor((free_gb - SPARE_GPU_GB) / WORKER_GB)))


def host_rss_gb() -> float:
    """This process's resident host memory now, in GB (2^30 bytes), as `ps` reports it."""
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True).stdout) / 2 ** 20


def memory_now() -> dict:
    """The job process's memory now, in GB (2^30 bytes): torch's allocated and reserved GPU memory, the GPU's free memory as the driver
    and nvidia-smi see it, and the process's resident host memory. The GPU fields are None on a CPU."""
    gpu = torch.cuda.is_available()
    return {"gpu_allocated_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 3) if gpu else None,
            "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 3) if gpu else None,
            "gpu_free_gb": round(torch.cuda.mem_get_info()[0] / 2 ** 30, 3) if gpu else None, "host_rss_gb": round(host_rss_gb(), 3)}


class Readers:
    """`n` processes for one `decode` read at batch 1, the pattern of `bytegraft_look2 --part worker` (look2/1/twin `throughput`: 8.69
    items/s at four processes against 4.48 at one): the job and n − 1 worker processes. Each worker boots the helper library from the
    job's lib.json and holds its own S model. Per read the job writes the whole state to one safetensors file under `--state-dir`;
    each worker loads it tensor by tensor, moves its model to the GPU, decodes items k, k + n, ..., and moves it back to the CPU, so
    between reads the GPU holds only the job's models and a fit never meets an idle worker there. The job reads items 0, n, ... on
    its own working model. Every process appends each row to its own part file as it goes, so a killed job keeps what it read.

    Before each read the job returns its allocator's free blocks to the driver and reads the GPU's free memory, and only as many workers
    as fit then take part (WORKER_GB each, SPARE_GPU_GB left over); the rest sit the read out. The count chosen at boot (C48) is the most
    started: the job's own GPU use grows after boot (fits, the SVD of Δ), so a count read once cannot hold for the whole job (GPU smoke
    test 1, 2026-11-09). A worker that exits fails the read with its exit code and the tail of its stderr, and the pool is marked broken:
    it is never read again, and `Job.readers` starts a fresh one."""

    def __init__(self, job, n: int):
        repo = pathlib.Path(__file__).resolve().parents[3]
        self.n, self.dir, self.serial, self.free_gb, self.used, self.broken = n, pathlib.Path(job.a.state_dir), 0, [], [], None
        self.current, self.last = None, None     # the state file of the read under way; the latest read's workers and free memory
        self.errs = [job.work / f"read_worker_{os.getpid()}_{time.time_ns()}_{k}.stderr" for k in range(1, n)]
        self.err_files = [open(err, "w") for err in self.errs]
        self.procs = [subprocess.Popen([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_bank", "--reader", str(job.work / "lib.json")],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f, text=True, cwd=repo,
                                       env={**os.environ, "PYTHONPATH": str(repo)})
                      for f in self.err_files]
        for k, p in enumerate(self.procs):
            self.reply(k, p)

    def died(self, k: int, p) -> RuntimeError:
        """The pool is broken: the error naming worker k's exit code and the tail of its stderr."""
        self.broken = f"read worker {k + 1} exited with code {p.wait()}; the tail of its stderr ({self.errs[k]}):\n{self.errs[k].read_text()[-3000:]}"
        return RuntimeError(self.broken)

    def reply(self, k: int, p) -> dict:
        line = p.stdout.readline()
        if not line:
            raise self.died(k, p)
        return json.loads(line)

    def workers_now(self) -> tuple:
        """(workers that fit on the GPU for this read, the GPU's free memory in GB), after the job's free cached blocks went back to the
        driver: min(started workers, floor((free − SPARE_GPU_GB) / WORKER_GB)), 0 meaning the job reads alone. All of them on a CPU."""
        if not torch.cuda.is_available():
            return len(self.procs), None
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        return read_workers(len(self.procs), free), round(free, 3)

    def read(self, model, tok, state: dict, items: list, scorer: str, folder: pathlib.Path, label: str) -> list:
        """The rows of `items` in their order; `model` is the job's working model, already holding `state`. The part files go once
        the rows are back. `free_gb` keeps the free GPU memory each worker saw at the end of each read (None on a CPU); `used` the
        workers each read took."""
        if self.broken:
            raise RuntimeError(f"this read pool is broken and is not read again: {self.broken}")
        for k, p in enumerate(self.procs):
            if p.poll() is not None:
                raise self.died(k, p)
        use, free = self.workers_now()
        self.last = {"workers": use, "free_gpu_gb_before": free, "started": len(self.procs),
                     "note": "the job read alone: no worker fit on the GPU" if use == 0 and self.procs else None}
        procs = self.procs[:use]
        n = len(procs) + 1
        self.serial += 1
        path = self.current = self.dir / f"bytegraft_read_{os.getpid()}_{self.serial}.safetensors"
        save_file({k: v.contiguous() for k, v in state.items()}, str(path))
        parts = [folder / f"items_{label}.part{k}.pkl" for k in range(n)]
        for k, p in enumerate(procs, start=1):
            try:
                p.stdin.write(json.dumps({"state": str(path), "items": items[k::n], "scorer": scorer, "rows": str(parts[k])}) + "\n")
                p.stdin.flush()
            except BrokenPipeError as e:        # re-raised with the worker's exit code and stderr, nothing hidden
                raise self.died(k - 1, p) from e
        with open(parts[0], "wb") as f:
            for x in items[0::n]:
                pickle.dump(READER_SCORERS[scorer](model, tok, x), f)
                f.flush()
        replies = [self.reply(k, p) for k, p in enumerate(procs)]
        self.free_gb += [r["free_gpu_gb"] for r in replies]
        peaks = [r["peak_gpu_gb"] for r in replies if r["peak_gpu_gb"] is not None]
        self.last["worker_peak_gpu_gb_max"] = max(peaks) if peaks else None     # review U3: the worker's own peak, against WORKER_GB
        self.used.append(len(procs))
        path.unlink()
        self.current = None
        chunks = [pickled_rows(part) for part in parts]
        rows = [chunks[i % n][i // n] for i in range(len(items))]
        assert [r["id"] for r in rows] == [x["id"] for x in items] and sum(map(len, chunks)) == len(items), "the processes' rows do not match the items"
        for part in parts:
            part.unlink()
        return rows

    def kill(self) -> None:
        """A broken pool's workers, ended, and the state file of the read that raised removed (it sits in host RAM under /dev/shm)."""
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        if self.current is not None and self.current.exists():
            self.current.unlink()
        for f in self.err_files:
            f.close()

    def close(self) -> None:
        for p in self.procs:
            p.stdin.close()
        codes = [p.wait() for p in self.procs]
        for f in self.err_files:
            f.close()
        assert all(c == 0 for c in codes), f"read workers exited with {codes}"


def pickled_rows(path: pathlib.Path) -> list:
    rows = []
    with open(path, "rb") as f:
        while f.peek(1):
            rows.append(pickle.load(f))
    return rows


def load_into(model, path: str) -> None:
    """A state file written by `Readers.read` into `model`, tensor by tensor, so a worker never holds a second whole state. Its tensor
    names must be the model's."""
    held = model.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if keys != set(held):
            raise ValueError(f"the state file's tensors differ from the model's: {sorted(keys ^ set(held))[:5]}")
        with torch.no_grad():
            for k in sorted(keys):
                held[k].copy_(f.get_tensor(k))


def strict_fields(rows_dev: list, rows_chk: list) -> dict:
    """Adoption B5 (Yang et al. 2502.11177): C by `decode_strict` on `dev` and on `check`, the answer followed by its closing bytes, as
    the published format ends (`score.closing`), from the same generate as `decode` (`decode_both` reads gold plus closing, so no
    generation is added); and `stops_dev`, the share in percent of the `decode`-correct `dev` items whose bytes after the answer stop:
    the closing bytes, or a stop class within the bytes generated past L (`strict_stop` not "L"). None where the rows hold no strict read
    (a `decode_tf` dev scorer) or no item is correct."""
    if "strict_correct" not in rows_dev[0] or "strict_correct" not in rows_chk[0]:
        return {"C_strict_dev": None, "C_strict_check": None, "stops_dev": None}
    strict = lambda rows: Z.totals([{**r, "correct": bool(r["strict_correct"])} for r in rows])["C"]      # noqa: E731
    right = [r for r in rows_dev if r["correct"]]
    stopped = sum(bool(r["strict_correct"]) or r["strict_stop"] != "L" for r in right)
    return {"C_strict_dev": strict(rows_dev), "C_strict_check": strict(rows_chk), "stops_dev": 100.0 * stopped / len(right) if right else None}


def stable_fields(dev: dict) -> dict:
    """The teacher-forced scorer's C over the items whose parse reached a fixed point and the count of the others, as results-table
    fields when the `dev` totals hold them (`decode_tf` rows; stage A review N4); nothing for `decode` totals."""
    return {"C_stable_dev": dev["C_stable"], "unstable_dev": dev["unstable"]} if "C_stable" in dev else {}


def reader_main(lib_json: str) -> None:
    """One read worker: requests on stdin, one reply line per request on a private copy of stdout; anything else printed goes to
    stderr. Its S model waits on the CPU and is on the GPU only during a read."""
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    lib.boot(lib_json)
    model = lib.core.models.load(lib.KEYS["S"], device="cpu")
    tok = lib.core.models.tokenizer_for(lib.KEYS["S"], model)
    proto.write(json.dumps({"ready": True}) + "\n")
    for line in sys.stdin:
        req = json.loads(line)
        load_into(model, req["state"])
        model.to(lib.cfg["device"])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with open(req["rows"], "wb") as f:
            for x in req["items"]:
                pickle.dump(READER_SCORERS[req["scorer"]](model, tok, x), f)
                f.flush()
        free = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else None
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        proto.write(json.dumps({"done": len(req["items"]), "free_gpu_gb": free, "peak_gpu_gb": peak}) + "\n")


# Record versions (2026-11-09, after the rehearsal's r1a_3 met r1a_2's A18 record, written before the margin fields existed): one integer
# per saved read, raised by hand whenever that read's record changes shape or meaning. On load, a saved record of another version is not
# used: it is moved aside under a name that says its version and the read runs again, and the new record lists what it replaced. A
# record with no version is version 1. A name not in the table is at version 1.
RECORD_VERSIONS = {"attribution": 2, "copy_effect": 2, "neuron_map": 2}


def record_version(name: str) -> int:
    return RECORD_VERSIONS.get(name, 1)


def set_aside(job, path: pathlib.Path, name: str, found: int) -> dict:
    """Moves the saved record at `path`, of version `found`, to rounds/R<k>/stage_a/replaced/<its path under the results-table root, with
    "__" for "/">.v<found><suffix>, where no pattern of the editor's data folder reaches; a name already taken raises. Returns what the
    new record lists as replaced, also kept in the job's metrics under `records_replaced`."""
    flat = "__".join(path.relative_to(job.root).with_suffix("").parts)
    aside = job.round_file("stage_a") / "replaced" / f"{flat}.v{found}{path.suffix}"
    if aside.exists():
        raise FileExistsError(f"{aside} already holds a set-aside record")
    aside.parent.mkdir(parents=True, exist_ok=True)
    path.rename(aside)
    out = {"read": name, "version": found, "now": record_version(name), "moved_to": str(aside.relative_to(job.root))}
    job.metrics.setdefault("records_replaced", []).append(out)
    print(f"[round] {name}: saved record of version {found} moved to {out['moved_to']}; read again at version {out['now']}", flush=True)
    return out


def load_record(job, path: pathlib.Path, name: str) -> tuple:
    """(record, replaced) for a saved dict record at `path`: the record without its version keys when its version (`__version__`, 1 when
    absent) is the code's, with the `__replaced__` it carried; (None, what was moved aside) when it is another version; (None, None) when
    there is no file."""
    if not path.exists():
        return None, None
    saved = json.loads(path.read_text())
    found = saved.pop("__version__", 1)
    carried = saved.pop("__replaced__", None)
    if found == record_version(name):
        return saved, carried
    return None, set_aside(job, path, name, found)


def versioned(name: str, rec: dict, replaced=None) -> dict:
    """A dict record as saved: the read's version, what it replaced if anything, then its own keys."""
    return {"__version__": record_version(name), **({"__replaced__": replaced} if replaced else {}), **rec}


class Job:
    def __init__(self, a, name: str, round_k: int):
        self.a, self.name, self.round = a, name, round_k
        self.t0 = time.time()
        if a.core == "real":        # before any import of transformers or datasets, as `hf_online_setup` asks
            from infra.pg.diff_harvest import hf_online_setup
            hf_online_setup()
        self.out, self.work = pathlib.Path(a.out), pathlib.Path(a.work)
        from infra.aws_pg.jobs.bytegraft_args import write_args
        write_args(a)          # the command, beside the output, first thing
        self.root = self.out / "board"
        self.bank_dir = pathlib.Path(a.bank) if a.bank else self.work / "bank"
        self.reads: collections.Counter = collections.Counter()
        self.seconds: collections.Counter = collections.Counter()
        self.items_read: collections.Counter = collections.Counter()
        self.metrics = {"job": name, "round": round_k, "status": "running", "entries": 0, "last": None}
        for d in (self.out, self.work, self.root / "archive", self.root / "rounds" / f"R{round_k}", self.out / "samples"):
            d.mkdir(parents=True, exist_ok=True)
        self.overrides = json.loads(a.fit_json)
        if a.fit_steps:
            self.overrides["steps"] = a.fit_steps
        if a.fit_tokens:
            self.overrides["max_tokens"] = a.fit_tokens
        self.rungs = [int(x) for x in a.rungs.split(",")] if a.rungs else RUNGS
        self.ladder = sorted(set(LADDER) | set(self.rungs)) if a.rungs else LADDER
        self.pull()
        self.boot()
        self.memo = {r["state_root"]: r for r in W.entries(self.root) if r["round"] == round_k}    # a repeated state is one read
        self.units: dict = {}
        self.rows_check: dict = {}
        self.base = None           # S's reads, once saved
        self.base_rows = None      # S's item rows on `dev` and `check`, for the break rates
        self.top = None            # S's 100 largest entries, for the super-weight count
        self.env = self.environment()
        self.dev_scorer = Z.decode_both if a.dev_scorer == "decode" else (lambda m, t, it: Z.decode_tf(m, t, it, bit_at=a.bit_at))
        self.read_procs: dict = {}  # processes behind each read label
        self.memory: dict = {}      # memory_now() before and after the latest read of each label
        self._readers = None

    # --- inputs ------------------------------------------------------------------------------------------------------
    def pull(self) -> None:
        a = self.a
        if a.board:
            shutil.copytree(a.board, self.root, dirs_exist_ok=True)
        if a.board_s3:
            s3("sync", a.board_s3.rstrip("/") + "/", str(self.root), "--exclude", "archive/*", "--exclude", "mount/*")
        if a.bank_s3:
            prefix = a.bank_s3.rstrip("/") + "/"
            s3("sync", prefix, str(self.bank_dir), "--exclude", "*", *[x for f in SET_FILES.values() for x in ("--include", f)],
               "--include", "manifest.json", "--include", "published.jsonl")
            s3("cp", f"{prefix}scorer/check_r{self.round}.jsonl", str(self.bank_dir / "scorer" / f"check_r{self.round}.jsonl"))
            for f in ("guards.json", "rand_round.jsonl", "execute_round.jsonl", "lambada_round.jsonl", "revisions.json"):
                s3("cp", f"{prefix}scorer/{f}", str(self.bank_dir / "scorer" / f))

    def boot(self) -> None:
        a = self.a
        empty = self.work / "start"
        M.Patch().write(empty)
        (self.work / "scratch").mkdir(exist_ok=True)
        cfg = {name: str(self.bank_dir / f) for name, f in SET_FILES.items()}
        cfg.update({"core": a.core, "seed": a.seed, "device": a.device, "outbox": str(self.work / "outbox"), "scratch": str(self.work / "scratch"),
                    "start_patch": str(empty)})
        path = self.work / "lib.json"
        path.write_text(json.dumps(cfg))
        lib.boot(str(path))
        self.s, self.f = lib.state("S"), lib.state("F")
        self.shapes = M.keys_shapes(self.s)
        self.tok = lib.tokenizer()
        self.dev = lib.dev_items()
        check_path = self.bank_dir / "scorer" / f"check_r{self.round}.jsonl"
        self.check = I.load_set(check_path) if check_path.exists() else None
        self.blob = recipe_blob()
        self.s_root = M.state_root(self.s)
        scorer = self.bank_dir / "scorer"
        self.guard_ids = json.loads((scorer / "guards.json").read_text())
        self.guard_sets = {name: I.load_set(scorer / f"{name}_round.jsonl") for name in ("rand", "execute", "lambada")}
        revisions = scorer / "revisions.json"
        self.fold = None
        self.fold_revisions = json.loads(revisions.read_text()) if revisions.exists() else {}

    def reader(self):
        """The one working model, whatever it holds: a read takes the state the caller put there."""
        if self.fold is None:
            if self.a.core != "real":
                self.fold = lib.core.fold_reader(lib._bare_model(), self.fold_revisions)
            else:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(M.snapshot_path(M.PINS["stage1_1b"]), trust_remote_code=True)
                self.fold = O.FoldReader(lib._bare_model(), tok, self.fold_revisions)
        return self.fold

    def environment(self) -> dict:
        names = ("torch", "numpy", "transformers", "xlstm", "mlstm_kernels", "lm_eval", "datasets")
        versions = {}
        for n in names:
            if self.a.core == "real":
                versions[n] = importlib.metadata.version(n)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        return {"python": platform.python_version(), "versions": versions, "gpu": gpu, "arms_blob": git_blob(ARMS_FILE), "recipe_blob": self.blob, "season": self.a.season}

    def folder_of(self, entry: str) -> pathlib.Path:
        """An entry's folder. Only entries a job needs come down from the results table."""
        folder = self.root / "archive" / entry
        if self.a.board_s3 and not folder.exists():
            s3("sync", f"{self.a.board_s3.rstrip('/')}/archive/{entry}/", str(folder))
        return folder

    def patch_of(self, entry: str) -> M.Patch:
        return M.Patch.read(self.folder_of(entry))

    def existing(self, entry: str):
        """The results-table row of an entry an earlier attempt read, with its rows, or None. A relaunch skips the fit too."""
        row = self.board_rows().get(entry)
        if row:
            self.ensure_rows(entry)
        return row

    # --- reads -------------------------------------------------------------------------------------------------------
    def count(self, label: str, n: int, t0: float) -> None:
        self.reads[label] += 1
        self.items_read[label] += n
        self.seconds[label] += time.time() - t0

    def readers(self) -> Readers:
        if self._readers is not None and self._readers.broken:
            self._readers.kill()            # a pool with a dead worker is never read again
            self._readers = None
        if self._readers is None:
            self._readers = Readers(self, self.a.decode_procs)
        return self._readers

    def read(self, items: list, state, label: str, folder: pathlib.Path, scorer=Z.decode_both) -> tuple:
        """One read at batch 1, rows saved inside the loop. The row file becomes parquet when the read ends. A `decode` read
        (READER_SCORERS) runs in `--decode-procs` worker processes when that is above 1 and no hook is set on the working model,
        whose state the read loads as before; a read under hooks (an added direction) or by another scorer (a position graft, the
        teacher-forced scorer) runs here. `read_procs` in metrics.json says which."""
        t0, before = time.time(), memory_now()
        model = lib._use(state)
        folder.mkdir(parents=True, exist_ok=True)
        name = next((k for k, v in READER_SCORERS.items() if v is scorer), None)
        hooked = any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        pool = None                     # the pool's record of this read: workers taken, free GPU memory before it
        if self.a.decode_procs > 1 and name is not None and not hooked:
            readers = self.readers()
            rows = readers.read(model, self.tok, state if isinstance(state, dict) else M.apply(self.s, state), items, name, folder, label)
            totals = Z.totals(rows)
            pool = readers.last
            self.read_procs[label] = readers.used[-1] + 1
            known = [x for x in readers.free_gb if x is not None]
            self.metrics["reader_free_gpu_gb_min"] = min(known) if known else None
        else:
            live = folder / f"items_{label}.jsonl"
            with open(live, "w") as f:
                def on_row(row):
                    f.write(json.dumps(jsonable(row)) + "\n")
                    f.flush()
                rows, totals = Z.score_set(model, self.tok, items, scorer, on_row)
            live.unlink()
            self.read_procs[label] = 1
        write_rows(rows, folder / f"items_{label}.parquet")
        self.count(label, len(items), t0)
        self.memory[label] = {"before": before, "after": memory_now(), "pool": pool}
        return rows, totals

    def dev_score(self, patch, items=None) -> float:
        """C on `dev` or a part of it, with nothing saved, for a search."""
        items = self.dev if items is None else items
        t0 = time.time()
        _, totals = Z.score_set(lib._use(patch), self.tok, items, self.dev_scorer)
        self.count("dev_search", len(items), t0)
        return totals["C"]

    def read_dev(self, model) -> float:
        """`fit`'s reads at 25%, 50%, 100%."""
        t0 = time.time()
        _, totals = Z.score_set(model, self.tok, self.dev, self.dev_scorer)
        self.count("dev_fit", len(self.dev), t0)
        return totals["C"]

    def guards(self, state, folder: pathlib.Path) -> dict:
        """§3.6, on S + patch, against the same reads on S. None of these reach an editor or a selection."""
        t0 = time.time()
        lib._use(state)
        reader = self.reader()
        fold_rows = []
        for name in O.RETAINED:
            fold_rows += reader.read(name, self.guard_ids[name]["round"])
        write_rows(fold_rows, folder / "items_fold.parquet")
        retained = {name: 100.0 * np.mean([r["correct"] for r in fold_rows if r["task"] == name]) for name in O.RETAINED}
        self.count("fold", len(fold_rows), t0)
        out = {"retained": retained, "parse": parse_read(lib._use(state), self.tok, lib._ordinary())}
        for name, key in (("lambada", "lambada_decode"), ("execute", "execute"), ("rand", "rand")):
            _, totals = self.read(self.guard_sets[name], state, name, folder, Z.decode)
            out[key] = totals["C"]
        return out

    def fit_cfg(self, **kw) -> dict:
        """`fit` settings for this job: defaults, plus the pre-registered KL line once pre-registration 2 has set one."""
        cfg = {"read_dev": self.read_dev, "seed": self.a.seed, **self.overrides}
        line = self.root / "freeze2.json"
        if line.exists():
            cfg["kl_line"] = json.loads(line.read_text())["kl_line"]
        return {**cfg, **kw}

    # --- saving -----------------------------------------------------------------------------------------------------
    def board_rows(self) -> dict:
        return {r["id"]: r for r in W.entries(self.root)}

    def fit_units(self, ids: set) -> set:
        """The quoted strings of the D_c documents in `ids`, for `in_fit`, each also with its spaces out."""
        if not self.units:
            self.units = {r["id"]: r["ids"] for r in lib._fit_rows("d_c", B.cute_style_row)}
        out: set = set()
        for i in ids & self.units.keys():
            text = bytes(x - Z.OFFSET for x in self.units[i][1:]).decode("utf-8", errors="ignore")
            found = re.findall(r'" (.*?) "', text)
            out |= set(found) | {x.replace(" ", "") for x in found}
        return out

    def ensure_rows(self, *ids) -> None:
        """Item-level `check` rows of entries saved in an earlier stage."""
        for i in ids:
            if i not in self.rows_check:
                self.rows_check[i] = load_rows(self.folder_of(i) / "items_check.parquet")

    def lineage_ids(self, c: Cand) -> set:
        ids = set(c.record.get("data_ids", []))
        for p in c.parents:
            path = self.root / "archive" / p / "fit_ids.json"
            if path.exists():
                ids |= set(json.loads(path.read_text()))
        return ids

    def flag_in_fit(self, rows: list, ids: set) -> None:
        seen = self.fit_units(ids) if ids else set()
        for r in rows:
            r["in_fit"] = int(str(r["unit"]) in seen)

    def bank(self, c: Cand, reread: bool = False) -> dict:
        """Reads one candidate and writes every level of §6 inside the loop. A repeated state returns the row that holds it, and a
        results-table row from an earlier attempt is reused, so a relaunch costs no read."""
        done = self.existing(c.id)
        if done:
            self.base = self.base or base_of(done)
            self.base_rows = self.base_rows or {k: load_rows(self.folder_of(c.id) / f"items_{k}.parquet") for k in ("dev", "check")}
            return done
        t0 = time.time()
        state = c.state if c.state is not None else M.apply(self.s, c.patch)
        root = M.state_root(state)
        if root in self.memo and not reread:
            return self.memo[root]
        folder = self.root / "archive" / c.id
        folder.mkdir(parents=True, exist_ok=True)
        n = c.N
        if c.patch is not None:
            n = M.validate(c.patch, self.shapes, c.patch.size() if c.cap is None else c.cap)
            c.patch.write(folder)
        ids = self.lineage_ids(c)
        rows_dev, dev = self.read(self.dev, state, "dev", folder, self.dev_scorer)
        self.flag_in_fit(rows_dev, ids)
        write_rows(rows_dev, folder / "items_dev.parquet")
        (self.out / "samples" / f"{c.id}.jsonl").write_text("".join(json.dumps(jsonable(r)) + "\n" for r in samples(rows_dev)))
        rows_chk, chk = self.read(self.check, state, "check", folder)
        self.flag_in_fit(rows_chk, ids)
        write_rows(rows_chk, folder / "items_check.parquet")
        self.rows_check[c.id] = rows_chk
        self.base = self.base or {"dev": dev, "check": chk}
        self.base_rows = self.base_rows or {"dev": rows_dev, "check": rows_chk}
        self.top = self.top or W.super_weights(self.s)
        guards = self.guards(state, folder) if self.a.guards == "all" or c.pick else {}
        row = self.entry_row(c, state, n, dev, chk, self.base, guards, root, time.time() - t0)
        reference_f = self.board_rows().get(f"R{self.round}.F", {})      # F's row of this round, for its stop share beside each entry's
        row.update(strict_fields(rows_dev, rows_chk), stops_dev_F=reference_f.get("stops_dev"))
        if c.id == f"R{self.round}.F":
            row["stops_dev_F"] = row["stops_dev"]
        row.update(break_dev=W.break_rate(self.base_rows["dev"], rows_dev), break_check=W.break_rate(self.base_rows["check"], rows_chk),
                   super_weights=W.super_weight_count(self.s, state, self.top))
        self.write_levels(c, state, folder, row, ids)
        W.add_entry(self.root, row)
        self.memo[root] = row
        self.after_entry(c.id)
        return row

    def entry_row(self, c: Cand, state: dict, n: int, dev: dict, chk: dict, base: dict, guards: dict, root: str, seconds: float) -> dict:
        real = M.realized(self.s, state)
        draws = 100 if (n or 0) <= BIG_N else 20
        carry = W.carry(self.s, state, self.f, n_null=draws) if c.patch is not None else {"carry": None, "null_q95": None, "reads": "reference"}
        g_dev, g_chk = dev["C"] - base["dev"]["C"], chk["C"] - base["check"]["C"]
        return {"id": c.id, "season": self.a.season, "round": self.round, "parents": c.parents, "chain": c.chain, "tools": c.tools, "family": c.family,
                "N": n, "reference": c.patch is None, "recipe_blob": self.blob, "state_root": root, "changed_entries": real["changed_entries"],
                "norm": real["frobenius"], "neurons_touched": real["neurons_touched"], "tensors_touched": len(real["tensors_touched"]),
                "bits": c.patch.bits() if c.patch is not None else None, "carry": carry["carry"], "carry_null_q95": carry["null_q95"], "carry_reads": carry["reads"],
                "C_dev": dev["C"], "C_check": chk["C"], "tasks_dev": dev["tasks"], "tasks_check": chk["tasks"], "adjusted_check": chk["adjusted"], "stops_check": chk["stops"],
                "G_dev": g_dev, "G_check": g_chk, "drop": g_dev - g_chk, "per_task": {t: chk["tasks"][t] - base["check"]["tasks"][t] for t in chk["tasks"]},
                **stable_fields(dev), **{k: guards.get(k) for k in ("retained", "lambada_decode", "execute", "rand", "parse")}, "gpu_s": seconds, "tokens": 0, "dollars": 0.0,
                "tried": f"{' > '.join(c.chain)} at N {n}", "happened": f"dev {g_dev:+.2f} points, {real['changed_entries']} entries changed",
                "taught": "a reference column" if c.patch is None else f"{carry['reads']}, cos² with Δ {carry['carry']}", "next": f"LESSONS.md of round {self.round}", **c.fields}

    def write_levels(self, c: Cand, state: dict, folder: pathlib.Path, row: dict, ids: set) -> None:
        """Entry, tensor, layer and neuron levels, §6."""
        meters = lib.meters(c.patch if c.patch is not None else state)
        probe = [x for x in lib.probe_items() if x["gold"] is not None]
        row["meters"] = {"kl_to_s_bits": meters["kl_to_s_bits"], "variance_ratio_max": max(abs(v - 1) for v in meters["variance_ratio"].values()),
                         "off_language_max": max(abs(v - 1) for v in meters["off_language"].values()),
                         "kl_dev_bits": lib.local_kl(state, self.dev),
                         "residual_change": {**lib.realized_change(state, probe), "item_set": "probe items with a gold answer",
                                             "item_ids_sha256": hashlib.sha256("\n".join(x["id"] for x in probe).encode()).hexdigest()}}
        record = {k: v for k, v in c.record.items() if k not in ("rows", "data_ids")}
        (folder / "entry.json").write_text(json.dumps({"row": row, "meters": meters, "config": c.config, "seeds": {"job": self.a.seed},
                                                       "prompt_hash": None, "fit": record}, indent=1, sort_keys=True, default=str))
        (folder / "env.json").write_text(json.dumps(self.env, indent=1))
        (folder / "fit_ids.json").write_text(json.dumps(sorted(ids)))
        if c.record.get("rows"):
            write_rows([{**r, "grad_norm_tensor": json.dumps(r.get("grad_norm_tensor"))} for r in c.record["rows"]], folder / "fit.parquet")
        tensors_table(self.s, state, self.f, c.patch is not None, self.dev, lib.cfg["device"]).to_parquet(folder / "tensors.parquet")
        layers_table(self.s, state).to_parquet(folder / "layers.parquet")
        neuron_means(lib._use(state), lib.probe_items(), folder / "neurons.npz")
        lib.forget_loaded()             # the candidate's whole state can leave host memory once its entry is written

    def after_entry(self, entry: str) -> None:
        self.metrics.update({"entries": self.metrics["entries"] + 1, "last": entry})
        self.dump()
        self.push(entry)

    def dump(self, **kw) -> None:
        self.metrics.update({"reads": dict(self.reads), "items": dict(self.items_read), "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
                             "read_procs": dict(self.read_procs), "memory": dict(self.memory), "elapsed_s": round(time.time() - self.t0, 1), **kw})
        tmp = self.out / "metrics.tmp"
        tmp.write_text(json.dumps(self.metrics, indent=1, sort_keys=True))
        tmp.replace(self.out / "metrics.json")

    def push(self, entry=None) -> None:
        """Results-table rows and the entry's folder go to the results-table root at once. `run_job.sh` keeps `out/` in sync too."""
        target = self.a.board_s3
        if not target:
            return
        s3("sync", str(self.root), target.rstrip("/") + "/", "--exclude", "archive/*", "--exclude", "mount/*")
        if entry:
            s3("sync", str(self.root / "archive" / entry), f"{target.rstrip('/')}/archive/{entry}/")

    def round_file(self, name: str):
        return self.root / "rounds" / f"R{self.round}" / name

    def once(self, name: str, read):
        """A read with no results-table row. Its result stays in the round's folder, so a relaunch takes it and does not repeat it, when
        its version is the code's (`RECORD_VERSIONS`). The version sits beside it in <name>.version.json, since the file's own shape is
        read by the editor's data folder and the reader; no version file is version 1. A record of another version is set aside and read
        again, and the new version file lists what it replaced."""
        path, tag = self.round_file(f"{name}.json"), self.round_file(f"{name}.version.json")
        replaced = None
        if path.exists():
            found = json.loads(tag.read_text())["version"] if tag.exists() else 1
            if found == record_version(name):
                return json.loads(path.read_text())
            replaced = set_aside(self, path, name, found)
        out = read()
        path.write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
        tag.write_text(json.dumps({"read": name, "version": record_version(name), "replaced": replaced}, indent=1, sort_keys=True))
        self.push()
        return out

    def write_json(self, name: str, value) -> pathlib.Path:
        path = self.round_file(name)
        path.write_text(json.dumps(value, indent=1, sort_keys=True, default=str))
        return path

    def close(self, status: str = "finished", **kw) -> None:
        """Results tables, then the last metrics. The editor's results table waits for the round's η, since it shows `check` through the Ladder."""
        W.board_md(self.root)
        if {e["round"] for e in W.entries(self.root)} <= {r["round"] for r in W.read_jsonl(self.root / "eta.jsonl")}:
            W.board_editor_md(self.root)
        if self._readers is not None:
            self._readers.close()
            self._readers = None        # a later read in this process starts new workers (the GPU smoke test runs stage B after stage A)
        self.dump(status=status, **kw)
        self.push()


def eta_for(rows_a: list, rows_b: list, k: float) -> float:
    """§5.4 η for a pair. A pair with no discordant item takes one item's width, since η must stay above 0."""
    return W.ladder_eta(max(R.discordance(rows_a, rows_b), 1 / len(rows_a)), len(rows_a), k)


def base_of(row: dict) -> dict:
    """S's totals from its results-table row, on a relaunch or in a later stage of a round."""
    return {"dev": {"C": row["C_dev"], "tasks": row["tasks_dev"]}, "check": {"C": row["C_check"], "tasks": row["tasks_check"]}}


def write_rows(rows: list, path) -> None:
    pd.DataFrame(rows).to_parquet(path)


def load_rows(path) -> list:
    return pd.read_parquet(path).to_dict("records")


def parse_read(model, tok, items: list) -> float:
    """Percent of positions where the head's boundary call on the true byte differs from the predictor's parse, on ordinary text."""
    wrong, total = 0, 0
    with torch.no_grad():
        for item in items:
            x = torch.tensor([Z.prompt_ids(tok, item["context"]) + [Z.NEWLINE_ID]], device=model.device)
            z = Z.predictor_mask(model, x)
            logits = model(x, boundary_mask=z, use_cache=False).logits[0]
            at = torch.arange(x.shape[1] - 2, device=x.device)
            byte = x[0, at + 1]
            head = logits[at, byte + Z.BOUNDARY] > logits[at, byte]
            wrong += int((head != z[0, at + 1]).sum())
            total += int(at.numel())
    return 100.0 * wrong / total


def rank_sketch(d: torch.Tensor, device: str) -> list:
    """Top 8 singular values of one tensor's change, by a randomized SVD. A vector has none."""
    if d.ndim != 2 or min(d.shape) < 2:
        return []
    return torch.svd_lowrank(d.to(device), q=min(8, *d.shape), niter=2)[1].cpu().tolist()


def tensors_table(s: dict, p: dict, f: dict, gradient: bool, dev: list, device: str) -> pd.DataFrame:
    """Per tensor that moved: change, cos² with Δ on its support, rank sketch, and gradient norms on `dev` on and off the support.
    A whole-state reference has no support to speak of, so its gradient columns stay empty."""
    names = [k for k in sorted(s) if bool((s[k].to(torch.float32) != p[k].to(torch.float32)).any())]
    grads = lib.gradient(dev[:GRADIENT_ITEMS], p, names) if gradient and names else {}
    rows = []
    for k in names:
        d = p[k].to(torch.float32) - s[k].to(torch.float32)
        on = d != 0
        dd = (f[k].to(torch.float32) - s[k].to(torch.float32))[on].double()
        pp = d[on].double()
        cos2 = float((pp @ dd) ** 2 / ((pp @ pp) * (dd @ dd))) if bool(dd.any()) else None
        g = grads.get(k)
        rows.append({"tensor": k, "part": M.part_of(k), "changed": int(on.sum()), "norm": float(pp.norm()), "carry": cos2, "rank_sketch": rank_sketch(d, device),
                     "grad_on": None if g is None else float(g[on].norm()), "grad_off": None if g is None else float(g[~on].norm())})
    return pd.DataFrame(rows, columns=["tensor", "part", "changed", "norm", "carry", "rank_sketch", "grad_on", "grad_off"])


def layers_table(s: dict, p: dict) -> pd.DataFrame:
    """Per body layer, ‖h_patch − h_S‖ on `probe`, summed over items on the same parse length, with the count of items compared."""
    items = lib.probe_items()
    layers = lib._layers()
    a, b = lib.capture(items, layers, s), lib.capture(items, layers, p)
    rows = []
    for x in layers:
        same = [(u, v) for u, v in zip(a[x], b[x]) if u.shape == v.shape]
        rows.append({"layer": x, "gap": float(sum((u - v).norm() for u, v in same)), "items": len(same)})
    return pd.DataFrame(rows)


def neuron_means(model, items: list, path) -> None:
    """§6: per `down_proj` input, per 13 groups (12 tasks plus ordinary text), mean and mean absolute activation."""
    groups = sorted({x["task"] for x in items})
    index = {g: i for i, g in enumerate(groups)}
    layers = [n for n, _ in model.named_modules() if PROBE_LAYER.search(n)]
    mods = dict(model.named_modules())
    sums, counts, handles, now = {}, np.zeros(len(groups)), [], {"g": 0}

    def hook(name):
        def fn(_, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])     # local layers batch by patch, the body does not
            mean, absolute = x.mean(0).cpu().numpy(), x.abs().mean(0).cpu().numpy()
            if name not in sums:
                sums[name] = (np.zeros((len(groups), mean.size), np.float32), np.zeros((len(groups), mean.size), np.float32))
            sums[name][0][now["g"]] += mean
            sums[name][1][now["g"]] += absolute
        return fn

    for n in layers:
        handles.append(mods[n].register_forward_pre_hook(hook(n)))
    for item in items:
        now["g"] = index[item["task"]]
        counts[now["g"]] += 1
        lib._logits(model, item)
    for h in handles:
        h.remove()
    arrays = {"groups": np.array(groups), "items": counts}
    for n, (mean, absolute) in sums.items():
        arrays[f"mean::{n}"], arrays[f"abs::{n}"] = mean / counts[:, None], absolute / counts[:, None]
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    assert sys.argv[1:2] == ["--reader"] and len(sys.argv) == 3, "run as a module this file is a read worker: --reader <lib.json>"
    reader_main(sys.argv[2])
