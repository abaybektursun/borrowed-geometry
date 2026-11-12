"""BYTEGRAFT `bench_1`, the laptop side, and the transport both sides use. No torch, no models.

A session is one store: a local folder (the dry run) or an S3 prefix under results/bytegraft/bench/ (the instance). Keys:
    in/<request_id>.json   the request, a JSON list of operations (`infra/aws_pg/jobs/bytegraft_bench.py` names them)
    in/<request_id>.npz    the request's vectors, when it has any; written before the .json, so a listed request is whole
    in/stop.json           ends the server once the requests listed before it are served
    out/<request_id>/result.json, result.npz   written by the server alone, the .npz first; the json declares the npz's names and shapes
                           under "arrays" (run_job.sh's 30 s upload of --out never touches out/<request_id>/, review W1)
    STATUS                 written by run_job.sh when the server process exits (the client stops waiting then)
    heartbeat.jsonl        written by run_job.sh every 30 s while the instance lives; out/alive, the server's file under --out rewritten
                           every poll and uploaded every 30 s: the client waits while one of them is younger than LIVE_S (review C7)

    from infra.pg.bytegraft_bench_client import session
    c = session("s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1")
    r = c.ask([{"op": "spans", "model": "F", "prompt": text}])     # r["results"][0]["spans"]; r["tensors"] holds the result's npz
    c.stop()

S3 goes through the aws CLI with an explicit profile ("fuelos" on the laptop, the instance role on the instance) and region us-east-1 on
every call: bytegraft jobs read S3 with the CLI, and the job venv is not known to hold boto3.
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import datetime
import subprocess
import time
import uuid

import numpy as np

BUCKET = "pg-lineage-769063704696"
ROOT = f"s3://{BUCKET}/results/bytegraft/bench/"       # every write of bench_1 goes under this prefix
REGION = "us-east-1"
TRIES, PAUSE_S = 5, 3.0         # a failed aws CLI call (a transient S3 error) is tried this many times, PAUSE_S x the attempt apart
PROFILE = "fuelos"                                    # the laptop's AWS profile; the instance uses its role (profile None)
POLL_S = 3.0                                        # the client lists the outbox at most this often
LIVE_S = 300.0                                      # `ask` raises when the session has shown no life for this long (review C7)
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

    def list(self, prefix: str) -> list:
        """(time written in seconds since the epoch, name) of the files directly under `prefix` ("" the root), oldest first; ties by name."""
        d = self.root / prefix
        return sorted((p.stat().st_mtime, p.name) for p in d.iterdir() if p.is_file() and not p.name.endswith(".part")) if d.is_dir() else []


class Bucket:
    """An S3 prefix under ROOT as the store, through the aws CLI. `profile` is "fuelos" on the laptop and None on the instance (its role)."""

    def __init__(self, uri: str, profile):
        assert uri.startswith(ROOT) and len(uri) > len(ROOT), f"{uri}: a session is a prefix under {ROOT}"
        self.uri = uri.rstrip("/")
        self.prefix = self.uri[len(f"s3://{BUCKET}/"):]
        self.cli = ["aws"] + (["--profile", profile] if profile else []) + ["--region", REGION]

    def put(self, key: str, data: bytes) -> None:
        aws(self.cli + ["s3", "cp", "-", f"{self.uri}/{key}", "--only-show-errors"], data)

    def get(self, key: str) -> bytes:
        return aws(self.cli + ["s3", "cp", f"{self.uri}/{key}", "-", "--only-show-errors"])

    def list(self, prefix: str) -> list:
        """(time written in seconds since the epoch, name) of the objects directly under `prefix` ("" the session's root), oldest first;
        ties by name (LastModified has whole seconds). The delimiter keeps the listing to that level."""
        p = f"{self.prefix}/{prefix}/" if prefix else f"{self.prefix}/"
        out = aws(self.cli + ["s3api", "list-objects-v2", "--bucket", BUCKET, "--prefix", p, "--delimiter", "/", "--output", "json"]).decode()
        objects = json.loads(out).get("Contents", []) if out.strip() else []     # the CLI prints nothing, or no Contents, when no object matches
        return sorted((datetime.datetime.fromisoformat(x["LastModified"].replace("Z", "+00:00")).timestamp(), x["Key"][len(p):]) for x in objects)


def open_store(where: str, profile):
    """An s3:// URI under ROOT is a Bucket, anything else a local Folder."""
    return Bucket(where, profile) if where.startswith("s3://") else Folder(where)


def read_uri(uri: str, profile) -> bytes:
    """A file on S3 (read with the CLI, the profile and region explicit) or on disk."""
    if uri.startswith("s3://"):
        cli = ["aws"] + (["--profile", profile] if profile else []) + ["--region", REGION]
        return aws(cli + ["s3", "cp", uri, "-", "--only-show-errors"])
    return pathlib.Path(uri).read_bytes()


def aws(cmd: list, data: bytes = None) -> bytes:
    """An aws CLI call's stdout. A failed call is tried again, TRIES times in all, PAUSE_S x the attempt apart; then it raises with the
    exit status and the last stderr."""
    for k in range(1, TRIES + 1):
        r = subprocess.run(cmd, input=data, capture_output=True)
        if r.returncode == 0:
            return r.stdout
        if k < TRIES:
            time.sleep(PAUSE_S * k)
    raise RuntimeError(f"{' '.join(cmd[:5])} ... {cmd[-1]}: exit {r.returncode} after {TRIES} tries: {r.stderr.decode(errors='replace').strip()[-2000:]}")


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
    """The server's local result folder <rid>/ into the store's out/<rid>/, the npz before the json; the server is its only writer."""
    for name in ("result.npz", "result.json"):
        if (folder / name).exists():
            store.put(f"out/{rid}/{name}", (folder / name).read_bytes())


# ------------------------------------------------------------------------------------------------ the client
def new_id() -> str:
    """A request id: the time in nanoseconds (so ids sort by when they were made, and before "stop") and a random suffix (review C5)."""
    return f"r{time.time_ns()}_{uuid.uuid4().hex[:8]}"


def read_result(store, rid: str, sent: list) -> dict:
    """The result record of `rid`, once its result.json is listed: it must echo the request id and the request `sent` (review C5); the npz
    must hold exactly the arrays the json declares, by name and shape, or be absent when it declares none (review W1). Adds "tensors"
    {name: array}."""
    rec = json.loads(store.get(f"out/{rid}/result.json"))
    assert rec["request_id"] == rid and rec["request"] == json.loads(json.dumps(sent)), f"result {rid} does not echo the request sent"
    has_npz = any(name == "result.npz" for _, name in store.list(f"out/{rid}"))
    got = dict(np.load(io.BytesIO(store.get(f"out/{rid}/result.npz")))) if has_npz else {}
    shapes = {k: list(v.shape) for k, v in got.items()}
    assert shapes == rec["arrays"], f"result {rid} declares arrays {rec['arrays']}, its npz holds {shapes}"
    rec["tensors"] = got
    return rec


def last_life(store) -> float | None:
    """When the session last showed life (seconds since the epoch): heartbeat.jsonl at its root or out/alive, whichever is newer; None
    when neither exists yet."""
    times = [t for t, name in store.list("") if name == "heartbeat.jsonl"] + [t for t, name in store.list("out") if name == "alive"]
    return max(times) if times else None


class Client:
    def __init__(self, store):
        self.store = store

    def ask(self, batch: list, tensors=None, timeout=None) -> dict:
        """Puts one request (a list of operations, with `tensors` {key: array} as its npz) and waits for its result, listing the outbox at
        most every POLL_S seconds (`read_result` checks it). It waits while the server lives: it raises when STATUS appears (the server
        process exited), or when the session has shown no life for LIVE_S seconds (`last_life`; before its first sign, counted from this
        call), or after `timeout` seconds when one is given. A request the server failed raises with the server's traceback."""
        assert isinstance(batch, list) and batch, "a request is a non-empty list of operations"
        rid, t0 = new_id(), time.time()
        if tensors:
            self.store.put(f"in/{rid}.npz", npz_bytes(tensors))
        self.store.put(f"in/{rid}.json", json.dumps(batch).encode())
        while not any(name == "result.json" for _, name in self.store.list(f"out/{rid}")):
            if any(name == "STATUS" for _, name in self.store.list("")):
                raise RuntimeError(f"request {rid}: the server exited before answering ({self.store.get('STATUS').decode().strip()})")
            life = last_life(self.store)
            quiet = time.time() - (t0 if life is None else life)
            if quiet > LIVE_S:
                raise RuntimeError(f"request {rid}: the session has shown no life for {quiet:.0f} s (heartbeat.jsonl, out/alive)")
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError(f"request {rid}: no result after {timeout} s")
            time.sleep(POLL_S)
        rec = read_result(self.store, rid, batch)
        if rec["error"] is not None:
            raise RuntimeError(f"request {rid} failed on the server, which has stopped:\n{rec['error']}")
        return rec

    def stop(self) -> None:
        self.store.put("in/stop.json", b"{}")


def session(where: str) -> Client:
    """The laptop's client of one session: an s3:// prefix under ROOT (profile PROFILE), or a local folder (the dry run)."""
    return Client(open_store(where, PROFILE))
