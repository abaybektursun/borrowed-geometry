"""BYTEGRAFT scorer: the only writer of commits, the meter (accounting) and the record of one editor run (SPEC 6, 9.1 to 9.3).

One process, JSON lines on stdin and stdout. Only the loop talks to it, and no socket reaches the kernel.
    {"op": "check", "patch": "<name in outbox>"}                     rounded totals, 3 calls per run
    {"op": "commit", "patch": "...", "forecast": x, "evidence": "..."} validate, replay fresh, score dev
    {"op": "charge", "seconds": s}                                   kernel seconds
    {"op": "usage", "row": {...}}                                    one API reply: its usage row, a turn, dollars
    {"op": "record", "file": "...", "row": ...}                      one record row or file
    {"op": "meter"}, {"op": "resume"}, {"op": "final", "reason": r}, {"op": "close"}
Every reply carries "ok". A refusal is {"ok": false, "error": <fixed code>, "detail": ...}.

`check` items live only in this process's memory and item-level results only under the job's out directory,
which the kernel cannot see. `commit` writes nothing the kernel can reach except the copy it restores on resume.

A replay is a fresh process: `python -m infra.pg.bytegraft_scorer --replay ...`. It applies the patch to S on
CPU, hashes, and scores `dev`. What it prints is what stands; the kernel's memory plays no part.

The top of this file imports only the standard library, because the loop imports `first_limit` and
`budget_line` from here and has no torch.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from infra.pg.bytegraft_items import jsonl_lines, read_jsonl
from infra.pg.bytegraft_kernel import Refused, load_core, open_under

MIN_GPU_GB = 10            # SPEC 9.1
MAX_JSON_BYTES = 1 << 20
MAX_LOG_BYTES = 256 << 20  # tool_use.jsonl and patch_reasons.jsonl in the kernel's scratch; a row is about 150 bytes
META_FILE = "patch_meta.json"
TOOL_LABELS = {"LLM-written", "LLM-selected", "closed-form", "gradient", "structure"}
TASK_ROUND = 5             # per-task totals are rounded to 5 points, SPEC 5.4
DONOR_KEY = "final_1b"     # F, the donor (bytegraft_lib.KEYS)
R1_WITHIN = 2.0            # SPEC §8, R1: pass is a commit within 2 points of C(F), at or under the planted N
REPO = Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prices() -> dict:
    """PRICES of the file the spend rule reads, so the meter and `analyze.py usage` use one table."""
    path = REPO / "infra" / "operations" / "anthropic-direct" / "analyze.py"
    spec = importlib.util.spec_from_file_location("bytegraft_analyze", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PRICES


def row_dollars(row: dict, table: dict) -> float:
    """List price of one usage row, the formula of analyze.py usage_summary. A refusal before any output in an
    unbilled category is counted too, so the meter can stand above the bill, never below it."""
    p = table[row["model"]]
    return (row["prompt_tokens"] * p["input"] + row["cache_creation_input_tokens"] * p["cache_write"]
            + row["cache_read_input_tokens"] * p["cache_read"] + row["completion_tokens"] * p["output"]) / 1e6


# what the kernel writes in its scratch; reads.json is the output of the reads script (infra/pg/bytegraft_reads_script.json), components.json
# and components_rows.parquet that of the components script (infra/pg/bytegraft_components_script.json), components_refit.json and
# components_refit_rows.parquet that of its refit mode (infra/pg/bytegraft_components_refit_script.json)
KERNEL_LOGS = ("fit_log.jsonl", "tool_use.jsonl", "patch_reasons.jsonl", "reads.json", "components.json", "components_rows.parquet",
               "components_refit.json", "components_refit_rows.parquet")


def copy_logs(scratch, out) -> dict:
    """The kernel's own logs from its scratch to out/, each read under the path rule and replaced whole, so out/'s 30 s sync carries
    them while the run goes on and a dead run keeps them. {file: file, or "not read: <code>"}."""
    logs = {}
    for file in KERNEL_LOGS:
        try:
            fd = open_under(scratch, file)
        except Refused as e:
            logs[file] = f"not read: {e.code}"
            continue
        tmp = Path(out) / f"{file}.tmp"
        with os.fdopen(fd, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(Path(out) / file)
        logs[file] = file
    return logs


def first_limit(meter: dict, limits: dict):
    """Name of the first limit reached, or None."""
    for name, used in (("seconds", meter["seconds"]), ("turns", meter["turns"]), ("dollars", meter["dollars"])):
        if used >= limits[name]:
            return name
    return None


def budget_line(meter: dict, limits: dict) -> str:
    return (f"[budget: seconds {meter['seconds']:,.0f}/{limits['seconds']:,.0f}; check {meter['checks']}/{limits['checks']}; "
            f"${meter['dollars']:.2f}/{limits['dollars']:g}; turn {meter['turns']}/{limits['turns']}]")


def ladder(score: float, best, eta: float) -> float:
    """Ladder rule (1502.04585), SPEC 5.4: a new number only when it beats the last shown by eta, on eta's grid."""
    if best is not None and score < best + eta:
        return best
    return round(score / eta) * eta


def rounded_tasks(tasks: dict) -> dict:
    return {t: TASK_ROUND * round(v / TASK_ROUND) for t, v in tasks.items()}


# --- the handoff --------------------------------------------------------------------------------------------

def check_ops(path: Path) -> None:
    """patch.json is a list of objects holding names and integers only (SPEC 3.2)."""
    try:
        ops = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused("bad_json", "patch.json does not parse") from e
    if not isinstance(ops, list) or not all(isinstance(op, dict) for op in ops):
        raise Refused("bad_json", "patch.json is not a list of objects")
    for op in ops:
        for key, value in op.items():
            if not (isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))):
                raise Refused("number_in_json", f"field {key!r} holds {type(value).__name__}")


def check_safetensors(path: Path) -> None:
    """The file is one header and dense arrays that cover it exactly, before any library parses it."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise Refused("bad_safetensors", "shorter than its length field")
        n = struct.unpack("<Q", head)[0]
        if n > min(size - 8, 100 << 20):
            raise Refused("bad_safetensors", "header length out of range")
        raw = f.read(n)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused("bad_safetensors", "header does not parse") from e
    if not isinstance(header, dict):
        raise Refused("bad_safetensors", "header is not an object")
    spans = sorted(tuple(v["data_offsets"]) for k, v in header.items() if k != "__metadata__"
                   and isinstance(v, dict) and isinstance(v.get("data_offsets"), list) and len(v["data_offsets"]) == 2)
    if len(spans) != sum(k != "__metadata__" for k in header):
        raise Refused("bad_safetensors", "an entry has no offsets")
    at = 0
    for lo, hi in spans:
        if lo != at or hi < lo:
            raise Refused("bad_safetensors", "arrays are not dense")
        at = hi
    if at != size - 8 - n:
        raise Refused("bad_safetensors", "arrays do not cover the file")


def copy_under(outbox, rel: str, dest: Path, limit: int) -> None:
    fd = open_under(outbox, rel)
    with os.fdopen(fd, "rb") as src:
        if os.fstat(src.fileno()).st_size > limit:
            raise Refused("too_large", f"{dest.name} is over {limit:,} bytes")
        with open(dest, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)


def check_meta(path: Path, n_ops: int) -> None:
    """patch_meta.json holds one known tool class or `null` per op. It labels ops for the TOOLS rollback and no more."""
    try:
        meta = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused("bad_json", f"{META_FILE} does not parse") from e
    tools = meta.get("tools") if isinstance(meta, dict) else None
    if not isinstance(tools, list) or len(tools) != n_ops or not all(t is None or t in TOOL_LABELS for t in tools):
        raise Refused("bad_meta", f"{META_FILE} needs one known tool class per op")


def take_patch(outbox, name: str, dest: Path, cap: int) -> Path:
    """Copy one patch out of the outbox under the path rule and the size cap, and check its formats.
    A value takes 4 bytes and its index at most 8, so 12 bytes per stored number plus 1 MiB of header.
    `patch_meta.json` is optional, and when present it passes the same path rule."""
    dest.mkdir(parents=True)
    copy_under(outbox, f"{name}/patch.json", dest / "patch.json", MAX_JSON_BYTES)
    copy_under(outbox, f"{name}/patch.safetensors", dest / "patch.safetensors", 12 * cap + MAX_JSON_BYTES)
    check_ops(dest / "patch.json")
    check_safetensors(dest / "patch.safetensors")
    try:
        copy_under(outbox, f"{name}/{META_FILE}", dest / META_FILE, MAX_JSON_BYTES)
    except Refused as e:
        if e.code != "missing":
            raise
    else:
        check_meta(dest / META_FILE, len(json.loads((dest / "patch.json").read_text())))
    return dest


# --- scoring ------------------------------------------------------------------------------------------------

def row_dict(row) -> dict:
    return dict(row) if isinstance(row, dict) else dict(vars(row))


def write_rows(rows: list, path: Path) -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row_dict(r) for r in rows]).to_parquet(path)


def score_state(core, cfg: dict, state: dict, items: list) -> tuple[list, dict]:
    """One read at batch 1 by `decode` on a fresh model. GPU memory goes back before this returns."""
    model = core.models.load(cfg["s_key"], device=cfg["device"])
    core.models.load_state(model, state)
    tok = core.models.tokenizer_for(cfg["s_key"], model)
    rows, totals = core.score.score_set(model, tok, items, core.score.decode)
    del model
    core.free_gpu()
    return rows, totals


def replay_main(a) -> None:
    """Fresh process: apply on CPU with 1 thread, hash, then score `dev` if asked."""
    import torch
    with open(a.config) as f:
        cfg = json.load(f)
    core = load_core(cfg["core"])
    torch.set_num_threads(1)
    s_state = core.models.state_of(core.models.load(cfg["s_key"], device="cpu"))
    if cfg.get("s_override"):
        s_state = core.models.with_override(s_state, cfg["s_override"])
    patch = core.models.Patch.read(a.patch)
    state = core.models.apply(s_state, patch)
    out = {"state_root": core.models.state_root(state), "N": patch.size()}
    torch.set_num_threads(cfg["threads"])
    if a.score:
        rows, totals = score_state(core, cfg, state, core.items.load_set(cfg["dev"]))
        write_rows(rows, Path(a.result).with_suffix(".parquet"))
        out["dev"] = totals
    Path(a.result).write_text(json.dumps(out))


class Scorer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.core = load_core(cfg["core"])
        self.out = Path(cfg["out"])
        self.private = Path(cfg["private"])       # root only, off S3: patches on their way in
        self.outbox = Path(cfg["outbox"])
        self.limits = cfg["limits"]
        self.table = prices()
        if cfg["model"] not in self.table:     # before any request: an unpriced reply would stop the meter after it was billed
            raise KeyError(f"{cfg['model']} has no row in analyze.py PRICES, so the meter cannot price its replies")
        self.t0 = time.monotonic()
        self.private.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.meter = {"seconds": 0.0, "checks": 0, "dollars": 0.0, "turns": 0, "wall_s": 0.0, "commits": 0,
                      "attempt": cfg["attempt"], "ladder": cfg.get("ladder_best")}
        self.wall_base = 0.0
        loaded = self.core.models.load(cfg["s_key"], device="cpu")
        attn = dict(loaded.named_modules()).get("model.layers.0.self_attn")
        self.head_dim = None if attn is None else int(attn.head_dim)    # for the commit's head accounting; None: no attention heads
        s = self.core.models.state_of(loaded)
        del loaded, attn
        if cfg.get("s_override"):
            s = self.core.models.with_override(s, cfg["s_override"])
        self.keys_shapes = self.core.models.keys_shapes(s)
        self.s_state = s
        self.check_items = self._load_check()     # in this process's memory and nowhere else on the instance
        self.staged = 0
        self.base_rows: dict = {}                 # S's item rows on `dev` and `check`, read once, for the break rates
        self.top = None                           # S's largest entries, for the super-weight count
        if cfg.get("s_check_rows"):               # S's rows on this `check` from an earlier run, so the first `check` skips that read
            self.base_rows["check"] = self.given_rows(cfg["s_check_rows"])
            write_rows(self.base_rows["check"], self.out / "S_check" / "items.parquet")
        self.r1 = self.r1_bases() if cfg.get("r1") else None

    def _load_check(self) -> list:
        """The item-set build job's prepared `check` file, which goes once read. No seed reaches this instance, so it has no way to
        derive held-out words (NOTES_harness S1)."""
        path = self.cfg["check"]["file"]
        out = self.core.items.load_set(path)
        os.remove(path)
        return out

    # --- the record ---------------------------------------------------------------------------------------

    def stamp(self, row: dict) -> dict:
        return {"run": self.cfg["run"], "attempt": self.cfg["attempt"], "goal_sha256": self.cfg["goal_sha256"],
                "utc": utc_now(), **row}

    def append(self, file: str, row: dict) -> None:
        path = self.out / file
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.stamp(row), ensure_ascii=False) + "\n")

    def write(self, file: str, body: str) -> None:
        path = self.out / file
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(path)

    def save_meter(self) -> None:
        self.meter["wall_s"] = self.wall_base + time.monotonic() - self.t0
        self.write("meter.json", json.dumps(self.meter, indent=1))
        self.write("metrics.json", json.dumps({"status": "running", "attempt": self.cfg["attempt"], "meter": self.meter}))

    def reply(self, **kw) -> dict:
        self.save_meter()
        return {"ok": True, "meter": self.meter, **kw}

    # --- ops ----------------------------------------------------------------------------------------------

    def stage(self, name: str):
        """Take a patch from the outbox into private space, read it and validate it. Costs nothing."""
        self.staged += 1
        dest = take_patch(self.outbox, name, self.private / f"staged_{self.staged}", self.cfg["cap"])
        patch = self.core.models.Patch.read(dest)
        self.core.models.validate(patch, self.keys_shapes, self.cfg["cap"])
        return dest, patch

    def gpu_room(self) -> None:
        free = self.core.free_gpu_gb()
        if free < MIN_GPU_GB:
            raise Refused("free_gpu_memory", f"{free:.1f} GB free, {MIN_GPU_GB} needed; free memory in the kernel")

    def base(self, name: str) -> list:
        """S's rows on `dev` or `check`, read once by `decode` and kept under out/S_<name>/. Not charged to the editor."""
        if name not in self.base_rows:
            items = self.check_items if name == "check" else self.core.items.load_set(self.cfg["dev"])
            self.base_rows[name], _ = score_state(self.core, self.cfg, self.s_state, items)
            write_rows(self.base_rows[name], self.out / f"S_{name}" / "items.parquet")
        return self.base_rows[name]

    def r1_bases(self) -> dict:
        """The known-answer run R1 (SPEC §8): F and S (here F_def) read by `decode` on this run's `dev` before the kernel starts, so the
        pass rule compares the standing commit's `dev` score with F's on the same items, and the goal text quotes the same reads. Kept
        under out/F_dev/, out/S_dev/ and out/r1_dev.json. Not charged to the editor. R1 starts from the empty patch."""
        if self.core.models.Patch.read(self.cfg["start_patch"]).size():
            raise ValueError("R1 starts from the empty patch: its start is S, the defective F")
        items = self.core.items.load_set(self.cfg["dev"])
        f_rows, f = score_state(self.core, self.cfg, self.core.models.state_of(self.core.models.load(DONOR_KEY, device="cpu")), items)
        write_rows(f_rows, self.out / "F_dev" / "items.parquet")
        self.base_rows["dev"], s = score_state(self.core, self.cfg, self.s_state, items)
        write_rows(self.base_rows["dev"], self.out / "S_dev" / "items.parquet")
        rec = {"C_F_dev": f["C"], "C_S_dev": s["C"], "gap_dev": f["C"] - s["C"], "within": R1_WITHIN, "items": len(items),
               "tasks_F": f["tasks"], "tasks_S": s["tasks"]}
        self.write("r1_dev.json", json.dumps(rec, indent=1))
        for name, rows in (("F", f_rows), ("S", self.base_rows["dev"])):     # for the kernel too: /work/in, read-only there (goal text v4)
            write_rows(rows, Path(self.cfg["dev"]).parent / f"dev_rows_{name}.parquet")
        return rec

    def given_rows(self, given: dict) -> list:
        """S's `check` rows read by an earlier run (`--s-check-rows`), taken only when that run's S is this run's S (the same pin, no
        override on either side) and its rows hold this `check` file's items, id and gold bytes, in its order; else it raises."""
        import pandas as pd
        earlier = json.loads(Path(given["config"]).read_text())
        if earlier["s_key"] != self.cfg["s_key"] or earlier["s_override"] or self.cfg.get("s_override"):
            raise ValueError(f"--s-check-rows: S differs (s_key {earlier['s_key']}, override {earlier['s_override']})")
        rows = pd.read_parquet(given["rows"]).to_dict("records")
        if [(r["id"], bytes(r["gold"])) for r in rows] != [(x["id"], x["gold"].encode("utf-8")) for x in self.check_items]:
            raise ValueError("--s-check-rows: those rows hold other check items than this run's check file")
        return rows

    def scratch_rows(self, file: str, need) -> list:
        """Rows of a JSON-lines file the kernel wrote in scratch (tool_use.jsonl, patch_reasons.jsonl), read under the path rule.
        No file means no call has written one yet; a row that does not parse refuses the commit, and so does a row that is not an
        object holding each field of `need` with its type ("bad_row"). `need` is one dict of fields, or a tuple of them, of which a
        row must match one (patch_reasons.jsonl holds `write_neuron`'s rows and `write_head`'s)."""
        kinds = need if isinstance(need, tuple) else (need,)
        try:
            fd = open_under(self.cfg["scratch"], file)
        except Refused as e:
            if e.code != "missing":
                raise
            return []
        with os.fdopen(fd, "rb") as f:
            raw = f.read(MAX_LOG_BYTES + 1)
        if len(raw) > MAX_LOG_BYTES:
            raise Refused("too_large", f"{file} is over {MAX_LOG_BYTES:,} bytes")
        try:
            rows = [json.loads(x) for x in jsonl_lines(raw.decode("utf-8"))]
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise Refused("bad_json", f"{file} does not parse") from e
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not any(all(isinstance(row.get(k), t) and not isinstance(row.get(k), bool) for k, t in kind.items())
                                                    for kind in kinds):
                raise Refused("bad_row", f"{file} row {i + 1} lacks one of {' or '.join(str(sorted(k)) for k in kinds)} or holds another type")
        return rows

    def entry_fields(self, patch, dev_rows: list) -> dict:
        """The commit's fields of adoptions A8, A10, A14, A15 and the reasons of its neurons: the break rate on `dev`, the
        super-weight count, the tensors changed outside the body MLPs, and for an editor run the tool-use counts and read shares,
        the rows of patch_reasons.jsonl for the support's neurons whose written slices the commit keeps, and the support neurons
        with no such row (`unexplained`; review of 2026-11-08, C6), the same for attention heads (`head_reasons`, `head_unexplained`)
        and for rank-1 terms (`lowrank_reasons`, `lowrank_unexplained`). Neurons and heads are read on S with the patch's other ops
        alone, so a term on a projection is accounted as a term, not as every neuron or head it touches."""
        from infra.pg import bytegraft_board as W
        state = self.core.models.apply(self.s_state, patch)
        rest = [op for op in patch.ops if op["op"] != "lowrank"]
        units = state if len(rest) == len(patch.ops) else self.core.models.apply(self.s_state, self.core.models.Patch(
            rest, {op[f]: patch.arrays[op[f]] for op in rest for f in ("idx", "values") if f in op}))
        if self.top is None:
            self.top = W.super_weights(self.s_state)
        neurons = W.neurons_of(self.s_state, units)
        out = {"break_dev": W.break_rate(self.base("dev"), dev_rows), "super_weights": W.super_weight_count(self.s_state, state, self.top),
               "changed_outside_neurons": W.changed_outside(self.s_state, state), "wall_s": self.wall_base + time.monotonic() - self.t0}
        if self.cfg.get("scratch"):
            tools = self.scratch_rows("tool_use.jsonl", W.TOOL_ROW)
            out["tool_use"] = W.tool_use(tools, neurons)
            reasons = self.scratch_rows("patch_reasons.jsonl", (W.REASON_ROW, W.HEAD_REASON_ROW, W.LOWRANK_REASON_ROW))
            out.update(W.reason_fields(reasons, neurons, state, tools))
            out.update(W.head_reason_fields(reasons, state, self.s_state, self.head_dim, tools, units=units))
            out.update(W.lowrank_reason_fields(reasons, patch, tools))
        return out

    def op_check(self, req: dict) -> dict:
        if self.meter["checks"] >= self.limits["checks"]:
            raise Refused("check_limit", f"{self.limits['checks']} calls per run")
        _, patch = self.stage(req["patch"])
        self.gpu_room()
        base = self.base("check")
        self.meter["checks"] += 1                 # charged first: a lost read stays counted
        self.save_meter()
        n = self.meter["checks"]
        t0 = time.monotonic()
        state = self.core.models.apply(self.s_state, patch)
        rows, totals = score_state(self.core, self.cfg, state, self.check_items)
        write_rows(rows, self.out / "check" / str(n) / "items.parquet")
        shown = ladder(totals["C"], self.meter["ladder"], self.cfg["eta"])
        self.meter["ladder"] = shown
        from infra.pg.bytegraft_board import break_rate
        broken = break_rate(base, rows)           # recorded, not shown: the editor reads rounded totals only
        self.write(f"check/{n}/totals.json", json.dumps({"totals": totals, "shown": shown, "break_rate": broken,
                                                         "state_root": self.core.models.state_root(state)}))
        self.append("manifest.jsonl", {"kind": "check", "n": n, "patch": req["patch"], "break_rate": broken})
        return self.reply(totals={"C": shown, "tasks": rounded_tasks(totals["tasks"])}, checks_left=self.limits["checks"] - n,
                          seconds=time.monotonic() - t0)

    def replay(self, patch_dir: Path, tag: str, score: bool) -> dict:
        """Fresh process. A crash there is the editor's to read, with its log in the record."""
        result = self.private / f"replay_{tag}.json"
        argv = [*self.cfg["python"], "-m", "infra.pg.bytegraft_scorer", "--replay", "--config", self.cfg["config"],
                "--patch", str(patch_dir), "--result", str(result)] + (["--score"] if score else [])
        log = self.out / "replay" / f"{tag}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as f:
            done = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=self.cfg["repo"], env=self.cfg["env"])
        if done.returncode != 0:
            raise Refused("replay_failed", f"replay exited with code {done.returncode}")
        return json.loads(result.read_text())

    def op_commit(self, req: dict) -> dict:
        self.base("dev")                          # S's own read, once, before the clock starts
        t0 = time.monotonic()
        staged, patch = self.stage(req["patch"])
        self.gpu_room()
        n = self.meter["commits"] + 1
        dest = self.out / "commits" / str(n)
        shutil.copytree(staged, dest)
        self.append("commits.jsonl", {"event": "intent", "n": n, "patch": req["patch"], "forecast": req["forecast"],
                                      "evidence": req["evidence"], "seconds_at_call": self.meter["seconds"]})
        try:
            res = self.replay(dest, f"commit_{n}", score=True)
        except Refused:
            self.meter["seconds"] += time.monotonic() - t0
            self.save_meter()
            shutil.rmtree(dest)
            raise
        items = self.private / f"replay_commit_{n}.parquet"
        shutil.move(items, dest / "items.parquet")
        seconds = time.monotonic() - t0
        import pandas as pd
        try:
            fields = self.entry_fields(patch, pd.read_parquet(dest / "items.parquet").to_dict("records"))
        except Refused:
            self.meter["seconds"] += seconds
            self.save_meter()
            shutil.rmtree(dest)
            raise
        self.meter["commits"] = n
        self.meter["seconds"] += seconds
        row = {"kind": "commit", "n": n, "patch": req["patch"], "state_root": res["state_root"], "N": res["N"],
               "dev": res["dev"], "forecast": req["forecast"], "evidence": req["evidence"], "seconds": seconds,
               "seconds_cum": self.meter["seconds"], "dollars_cum": self.meter["dollars"], **fields}
        self.append("manifest.jsonl", row)
        self.append("commits.jsonl", {"event": "result", **row})
        return self.reply(commit=n, N=res["N"], dev=res["dev"], state_root=res["state_root"], seconds=seconds)

    def op_charge(self, req: dict) -> dict:
        self.meter["seconds"] += req["seconds"]
        return self.reply()

    def op_usage(self, req: dict) -> dict:
        """One reply: a turn. Priced and written to the usage log only when an API answered it: the script backend's stand-in replies
        (`msg_script_*`) cost nothing and leave no usage row, so `analyze.py usage` cannot price them either (2026-11-10: every scripted
        run had metered $0.008 to $0.018 for key 1). `price_script` in the config prices them anyway, for the harness's meter tests."""
        row = req["row"]
        self.meter["turns"] += 1
        if self.cfg["backend"] != "script" or self.cfg.get("price_script"):
            self.append(f"explain/responses/{self.cfg['run']}.usage.jsonl", row)
            self.meter["dollars"] += row_dollars(row, self.table)
        return self.reply()

    def op_record(self, req: dict) -> dict:
        if isinstance(req["row"], str):
            self.write(req["file"], req["row"])
        elif req["file"].endswith(".jsonl"):
            self.append(req["file"], req["row"])
        else:
            self.write(req["file"], json.dumps(self.stamp(req["row"]), ensure_ascii=False, indent=1))
        return {"ok": True}

    def op_meter(self, req: dict) -> dict:
        return self.reply()

    def op_logs(self, req: dict) -> dict:
        """After every tool call: the kernel's logs into out/ (copy_logs). A run with no kernel has no scratch."""
        return {"ok": True, "logs": copy_logs(self.cfg["scratch"], self.out) if self.cfg.get("scratch") else {}}

    def op_r1(self, req: dict) -> dict:
        return {"ok": True, "r1": self.r1}

    def commits(self) -> list[dict]:
        path = self.out / "manifest.jsonl"
        if not path.exists():
            return []
        return [r for r in read_jsonl(path) if r["kind"] == "commit"]

    def op_commits(self, req: dict) -> dict:
        return {"ok": True, "commits": [{k: c[k] for k in ("n", "N", "dev", "patch")} for c in self.commits()]}

    def op_resume(self, req: dict) -> dict:
        """attempt_2 and later: take the record of the last attempt, replay the manifest, restore the counters.
        A hash or `dev` result that differs raises: a run does not go on from a record it cannot reproduce."""
        old = Path(self.cfg["resume_from"])
        shutil.copytree(old, self.out, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("status.json", "metrics.json", "job.log"))
        prior = json.loads((old / "meter.json").read_text())
        self.meter.update({k: prior[k] for k in ("seconds", "checks", "dollars", "turns", "commits", "ladder")})
        self.wall_base = prior["wall_s"]
        self.t0 = time.monotonic()
        commits = self.commits()
        replayed = []
        for c in commits:
            last = c is commits[-1]
            patch_dir = self.out / "commits" / str(c["n"])
            res = self.replay(patch_dir, f"resume{self.cfg['attempt']}_{c['n']}", score=last)
            if res["state_root"] != c["state_root"]:
                raise RuntimeError(f"replay of commit {c['n']}: hash {res['state_root']} != {c['state_root']}")
            if last:
                self.same_dev(c, patch_dir, res)
            restored = self.outbox / f"commit_{c['n']}"
            restored.mkdir(parents=True)
            for file in ("patch.json", "patch.safetensors"):
                shutil.copyfile(patch_dir / file, restored / file)
            replayed.append(c["n"])
        self.append("manifest.jsonl", {"kind": "resume", "replayed": replayed})
        return self.reply(replayed=replayed)

    def same_dev(self, commit: dict, patch_dir: Path, res: dict) -> None:
        """Replay equality on `dev`: the same results item by item, or under FLOAT-DRIFT at least 99.9% of them."""
        import pandas as pd
        a = pd.read_parquet(patch_dir / "items.parquet").set_index("id")
        tag = f"resume{self.cfg['attempt']}_{commit['n']}"
        b = pd.read_parquet(self.private / f"replay_{tag}.parquet").set_index("id").reindex(a.index)
        same = float(((a["generated"] == b["generated"]) & (a["correct"] == b["correct"])).mean())
        need = 0.999 if self.cfg["float_drift"] else 1.0
        if same < need or (not self.cfg["float_drift"] and res["dev"] != commit["dev"]):
            raise RuntimeError(f"replay of commit {commit['n']}: {same:.4%} of dev items equal, {need:.1%} needed")
        self.append("replay.jsonl", {"commit": commit["n"], "state_root": res["state_root"], "dev_items_equal": same})

    def op_final(self, req: dict) -> dict:
        """The last commit stands. With no commit the result is the start patch (SPEC 9.3)."""
        commits = self.commits()
        result = {"reason": req["reason"], "commits": len(commits), "meter": self.meter}
        if req.get("failed_step"):            # a scripted step that failed ended the run (bytegraft_loop.EXIT_SCRIPT_FAILED)
            result["failed_step"] = req["failed_step"]
        if commits:
            last = commits[-1]
            result.update(patch=f"commits/{last['n']}", state_root=last["state_root"], N=last["N"], dev=last["dev"])
        else:
            start = self.core.models.apply(self.s_state, self.core.models.Patch.read(self.cfg["start_patch"]))
            result.update(patch="start", state_root=self.core.models.state_root(start))
        if self.r1:
            dev = result["dev"]["C"] if commits else None
            result["r1_pass"] = {"C_F_dev": self.r1["C_F_dev"], "C_S_dev": self.r1["C_S_dev"], "within": R1_WITHIN, "commit_dev": dev,
                                 "N": result.get("N"), "cap": self.cfg["cap"],
                                 "pass": bool(commits) and dev >= self.r1["C_F_dev"] - R1_WITHIN and result["N"] <= self.cfg["cap"]}
        self.close_tables()
        self.write("result.json", json.dumps(self.stamp(result), indent=1))
        return self.reply(result=result)

    def op_close(self, req: dict) -> dict:
        self.close_tables()
        return self.reply()

    def close_tables(self) -> None:
        import pandas as pd
        cells = self.out / "cells.jsonl"
        if cells.exists():
            pd.read_json(cells, lines=True).to_parquet(self.out / "cells.parquet")

    def handle(self, req: dict) -> dict:
        try:
            return getattr(self, f"op_{req['op']}")(req)
        except (Refused, self.core.models.PatchError) as e:
            code = e.code
            detail = e.detail if isinstance(e, Refused) else str(e)
            return {"ok": False, "error": code, "detail": detail, "meter": self.meter}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--patch")
    ap.add_argument("--result")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.replay:
        replay_main(a)
        return
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    with open(a.config) as f:
        cfg = json.load(f)
    scorer = Scorer(cfg)
    proto.write(json.dumps({"ok": True, "ready": True}) + "\n")
    for line in sys.stdin:
        proto.write(json.dumps(scorer.handle(json.loads(line))) + "\n")


if __name__ == "__main__":
    main()
