"""BYTEGRAFT `bench_1`, the laptop side, and the transport both sides use. No torch, no models.

A session is one store: a local folder (the dry run) or an S3 prefix under results/bytegraft/bench/ (the instance). Keys:
    in/<request_id>.json   the request, a JSON list of operations (`infra/aws_pg/jobs/bytegraft_bench.py` names them)
    in/<request_id>.npz    the request's vectors, when it has any; written before the .json, so a listed request is whole
    in/stop.json           ends the server once the requests listed before it are served
    out/<request_id>/result.json, result.npz   written by the server, the .npz first
    STATUS                 written by run_job.sh when the server process exits (the client stops waiting then)

    from infra.pg.bytegraft_bench_client import session
    c = session("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1")
    r = c.ask([{"op": "spans", "model": "F", "prompt": text}])     # r["results"][0]["spans"]; r["arrays"] holds the result's npz
    c.stop()

S3 goes through the aws CLI with an explicit profile ("fuelos" on the laptop, the instance role on the instance) and region us-east-1 on
every call: bytegraft jobs read S3 with the CLI, and the job venv is not known to hold boto3.
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import subprocess
import time

import numpy as np

BUCKET = "pg-lineage-769063704696"
ROOT = f"s3://{BUCKET}/results/bytegraft/bench/"       # every write of bench_1 goes under this prefix
REGION = "us-east-1"
PROFILE = "fuelos"                                    # the laptop's AWS profile; the instance uses its role (profile None)
POLL_S = 3.0                                        # the client lists the outbox at most this often
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")    # a request id, and a result named by reference


class Folder:
    """A local folder as the store. A write goes to a temporary name and is renamed, so a reader never sees half a file."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    def put(self, key: str, data: bytes) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(data)
        tmp.rename(p)

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def has(self, key: str) -> bool:
        return (self.root / key).is_file()

    def list(self, prefix: str) -> list:
        """(time written, name) of the files directly under `prefix`, oldest first; ties by name."""
        d = self.root / prefix
        return sorted((p.stat().st_mtime_ns, p.name) for p in d.iterdir() if p.is_file() and not p.name.endswith(".part")) if d.is_dir() else []


class Bucket:
    """An S3 prefix under ROOT as the store, through the aws CLI. `profile` is "fuelos" on the laptop and None on the instance (its role)."""

    def __init__(self, uri: str, profile):
        assert uri.startswith(ROOT) and len(uri) > len(ROOT), f"{uri}: a session is a prefix under {ROOT}"
        self.uri = uri.rstrip("/")
        self.prefix = self.uri[len(f"s3://{BUCKET}/"):]
        self.cli = ["aws"] + (["--profile", profile] if profile else []) + ["--region", REGION]

    def put(self, key: str, data: bytes) -> None:
        subprocess.run(self.cli + ["s3", "cp", "-", f"{self.uri}/{key}", "--only-show-errors"], input=data, check=True)

    def get(self, key: str) -> bytes:
        return subprocess.run(self.cli + ["s3", "cp", f"{self.uri}/{key}", "-", "--only-show-errors"], check=True, capture_output=True).stdout

    def _objects(self, prefix: str) -> list:
        out = subprocess.run(self.cli + ["s3api", "list-objects-v2", "--bucket", BUCKET, "--prefix", prefix, "--output", "json"],
                             check=True, capture_output=True, text=True).stdout
        return json.loads(out).get("Contents", []) if out.strip() else []     # the CLI prints nothing, or no Contents, when no object matches

    def has(self, key: str) -> bool:
        return any(x["Key"] == f"{self.prefix}/{key}" for x in self._objects(f"{self.prefix}/{key}"))

    def list(self, prefix: str) -> list:
        """(time written, name) of the objects directly under `prefix`, oldest first; ties by name (LastModified has whole seconds)."""
        p = f"{self.prefix}/{prefix}/"
        return sorted((x["LastModified"], x["Key"][len(p):]) for x in self._objects(p) if "/" not in x["Key"][len(p):])


def open_store(where: str, profile):
    """An s3:// URI under ROOT is a Bucket, anything else a local Folder."""
    return Bucket(where, profile) if where.startswith("s3://") else Folder(where)


def read_uri(uri: str, profile) -> bytes:
    """A file on S3 (read with the CLI, the profile and region explicit) or on disk."""
    if uri.startswith("s3://"):
        cli = ["aws"] + (["--profile", profile] if profile else []) + ["--region", REGION]
        return subprocess.run(cli + ["s3", "cp", uri, "-", "--only-show-errors"], check=True, capture_output=True).stdout
    return pathlib.Path(uri).read_bytes()


def npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ the server's side of the store
def inbox(store) -> list:
    """Request ids waiting in in/, oldest first ("stop" for in/stop.json)."""
    return [name[:-5] for _, name in store.list("in") if name.endswith(".json")]


def take_request(store, rid: str) -> tuple:
    """(the request's bytes, its npz bytes or None)."""
    has_npz = any(name == f"{rid}.npz" for _, name in store.list("in"))
    return store.get(f"in/{rid}.json"), (store.get(f"in/{rid}.npz") if has_npz else None)


def put_result(store, rid: str, folder: pathlib.Path) -> None:
    """The server's local result folder out/<rid>/ into the store, the npz before the json."""
    for name in ("result.npz", "result.json"):
        if (folder / name).exists():
            store.put(f"out/{rid}/{name}", (folder / name).read_bytes())


# ------------------------------------------------------------------------------------------------ the client
class Client:
    def __init__(self, store):
        self.store = store

    def ask(self, batch: list, tensors=None) -> dict:
        """Puts one request (a list of operations, with `tensors` {key: array} as its npz) and waits for its result, listing the outbox at
        most every POLL_S seconds. Returns the result record with "arrays" {key: array} from its npz. A request the server failed raises
        with the server's traceback; the server has stopped then. Stops waiting when STATUS appears (the server process exited)."""
        assert isinstance(batch, list) and batch, "a request is a non-empty list of operations"
        rid = f"r{time.time_ns()}"
        if tensors:
            self.store.put(f"in/{rid}.npz", npz_bytes(tensors))
        self.store.put(f"in/{rid}.json", json.dumps(batch).encode())
        while True:
            names = {name for _, name in self.store.list(f"out/{rid}")}
            if "result.json" in names:
                break
            if self.store.has("STATUS"):
                raise RuntimeError(f"request {rid}: the server exited before answering ({self.store.get('STATUS').decode().strip()})")
            time.sleep(POLL_S)
        rec = json.loads(self.store.get(f"out/{rid}/result.json"))
        rec["arrays"] = dict(np.load(io.BytesIO(self.store.get(f"out/{rid}/result.npz")))) if "result.npz" in names else {}
        if rec["error"] is not None:
            raise RuntimeError(f"request {rid} failed on the server, which has stopped:\n{rec['error']}")
        return rec

    def stop(self) -> None:
        self.store.put("in/stop.json", b"{}")


def session(where: str) -> Client:
    """The laptop's client of one session: an s3:// prefix under ROOT (profile PROFILE), or a local folder (the dry run)."""
    return Client(open_store(where, PROFILE))
