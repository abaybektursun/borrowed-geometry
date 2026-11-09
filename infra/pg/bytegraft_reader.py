"""BYTEGRAFT reader run (SPEC.md §8 "Reader run R-A" and "Reader controls"; studies/bytegraft/scripts/READER_BRIEF.md): text in,
text out, through the API, with no GPU, from the laptop.

Readings: R-A after round 1 stage A, R-B after stage B (R-3 and R-4 get their rows before round 3). The inputs, READINGS below and
the brief's "Inputs" table, come from two places, each synced read-only from S3 (only the files a reading names) or read from a local
folder: the editor's data folder of round 1 as build_mount builds it (SPEC §9.2; `--mount-s3` or `--mount`), and the stage job's own
out/ (`--job-out-s3` or `--job-out`) for what the folder does not hold: the samples and LESSONS.md of stage A; stage_b.json, the
samples and LESSONS.md of stage B. Sample rows enter, for R-A, only for R1.S, R1.F, R1.empty, every R1.swap.*, the R1.keep.* entries at
S50 (the largest patch size read when S50 is null) and every R1.slice.*; for R-B, for every stage B entry; only rows whose id begins
`dev:`, the others counted as dropped; the `boundaries` field left out. The folder's first-divergence table
(`rounds/R1/first_errors.jsonl`, SPEC C52) enters both readings as its per-task counts and up to 40 S-wrong `dev` rows per task, drawn
by FIRST_ERRORS_SEED, the same in the three runs; the manifest names the rows sent.
`check` values follow SPEC §5.4 as in the editor's data folder: a record from the job's out/ named in bytegraft_board.CHECK_FIELDS
(stage_b.json) is rounded with `round_check` and the round's η from eta.jsonl at the results-table root (`--board-s3` or `--board`;
a record to round with no η stops the run before any request), and each LESSONS.md's S50 row has its ratio, drawn from `check`,
replaced by "[removed: a check-derived ratio]"; the manifest records both. Nothing else from `check` may enter: every request text is
searched for every drawn `check` word and sentence with bytegraft_board's leak pattern before any request is sent, and a hit raises
without printing the word.

Two phases, since the neuron map does not fit one request:
  1. Job lines. One request per neuron: the 50 neurons of neurons.json "chosen" with the most gain (copy effect, `score` = gained -
     lost) and the 50 of "uniform_comparison". Each request holds that neuron's layer, index and contexts on S and on F, both signs,
     and nothing else about it, so the list it came from does not reach its line. The reply is one JSON job line (brief section 5).
  2. The diagnosis. One request holding the brief, MISSION.md's words table, the reading's inputs except the contexts, and the job
     lines; the reply is DIAGNOSIS.md. Its input tokens are counted (count-tokens endpoint) before phase 1 is sent. Over the
     model's context window less the reply's tokens, per-item arrays (keys `rows`, `items`, `per_item`) leave the JSON records, named
     in the manifest; if it is still over, the run stops before any request is billed.

Runs (adoption A12): `reader`, as the brief says; `shuffled`, each neuron's contexts given under another neuron's layer and index by
a seeded permutation of the 100; `mixed`, round(0.7 x n) of each neuron's n contexts per sign and model (a half rounds up) replaced
by contexts of other neurons of the same file and sign, by seeded draw, the list then ordered by |value|. The prompt text is the same
in the three runs apart from the contexts. Which contexts went where is written to controls/<run>_mapping.json, which no request reads.

The model id is SPEC §9.4's, used only after the API's model list shows it. Effort high, adaptive thinking with its summaries kept,
no `fallbacks` (SPEC §9.4), no prompt caching. Retries: neurons_llm.call_with_retry on HTTP 408, 429, 5xx and connection errors.
`--max-dollars` (default MAX_DOLLARS, SPEC §16's planned figure per run) stops the run once its billed replies, summed at list prices
from usage.jsonl, reach it: in phase 1 after the reply that reaches it (requests in flight finish and are billed), and before the
diagnosis request.

    PYTHONPATH=. <python> -m infra.pg.bytegraft_reader --reading R-A --mount-s3 s3://.../round1/<attempt>/board/mount/R1/ \
        --job-out-s3 s3://.../round1/<attempt>/A/out/ --board-s3 s3://.../round1/<attempt>/board/ --run reader --publish --seed 20261108 \
        --key-env ANTHROPIC_API_KEY_2 --key-name "key 2" --check-words <check_r1.jsonl> ... <check_r5.jsonl> --out <dir> \
        --out-s3 s3://.../reader/<attempt>/R-A/reader/
                                                                                     (studies/bytegraft/scripts/launch_reader.sh)

Under --out: requests/ (each request body as sent), phase1/job_lines.jsonl (a row per neuron as its reply arrives; a rerun into the
same folder sends only the neurons it lacks, and raises if a stored row came from another request), phase2/response.json,
DIAGNOSIS.md or DIAGNOSIS.rejected.md, usage.jsonl (one row per billed reply, the editor's fields, SPEC §9.4), controls/<run>_mapping.json,
manifest.json. Exit 1 when DIAGNOSIS.md fails its check: the seven headings of the brief in order, section 7 not empty, no `check` word.
With `--publish` (R-A's reader run only; launch_reader.sh passes it for that run alone), a DIAGNOSIS.md that passed its check is copied
to rounds/R1/DIAGNOSIS.md under the results-table root, after the outputs are synced; a file already there is never overwritten. That
is the file build_mount's rounds/R*/DIAGNOSIS.md row copies into the editors' data folder.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_items as I
from infra.pg.bytegraft_loop import retryable_status
from infra.pg.bytegraft_scorer import prices, row_dollars, utc_now
from infra.pg.neurons_llm import Retryable, anthropic_usage, call_with_retry, message_problem

REPO = pathlib.Path(__file__).resolve().parents[2]
STUDY = REPO / "studies" / "bytegraft"
BRIEF, MISSION, SPEC = STUDY / "scripts" / "READER_BRIEF.md", STUDY / "MISSION.md", STUDY / "SPEC.md"
AWS = ("--profile", "fuelos", "--region", "us-east-1")
RUNS = ("reader", "shuffled", "mixed")
# READER_BRIEF.md "Inputs", per reading: (row, where it comes from, path). FOLDER paths are in the editor's data folder of round 1, which
# keeps the results-table layout (build_mount); JOB paths are in the stage job's out/, whose results table sits under board/. Every row
# must match at least one file. The contexts go to phase 1, the rest to phase 2. The O reads are stage_a.json's `o_reads` key; the keep
# and slice entries are rows of BOARD_editor.md, with check rounded, and the slices are slice_keep.json.
FOLDER, JOB = "the editor's data folder", "the stage job's out/"
NEURON_MAP = (("the neuron map's neurons", FOLDER, "neurons_topk/neurons.json"),
              ("the neuron map's contexts on S", FOLDER, "neurons_topk/S.json"),
              ("the neuron map's contexts on F", FOLDER, "neurons_topk/F.json"))
READINGS = {"R-A": (("the round's record, the O reads under o_reads", FOLDER, "rounds/R1/stage_a.json"),
                    ("the swap map", FOLDER, "swap_map.json"),
                    ("the layer map", FOLDER, "layer_map.json"),
                    ("every entry's row, check rounded (the keep and slice entries among them)", FOLDER, "BOARD_editor.md"),
                    ("the slices kept alone", FOLDER, "rounds/R1/slice_keep.json"),
                    ("stage A's opening reads", FOLDER, "rounds/R1/stage_a_*.json"),
                    *NEURON_MAP,
                    ("the samples", JOB, "samples/*.jsonl"),
                    ("the lessons", JOB, "LESSONS.md"),
                    ("the first-divergence table", FOLDER, "rounds/R1/first_errors.jsonl")),
            "R-B": (("the stage B record, check rounded here", JOB, "board/rounds/R1/stage_b.json"),
                    ("every entry's row, check rounded", FOLDER, "BOARD_editor.md"),
                    ("the lesson rows", FOLDER, "lessons.jsonl"),
                    ("R-A's diagnosis", FOLDER, "rounds/R1/DIAGNOSIS.md"),
                    *NEURON_MAP,
                    ("the samples", JOB, "samples/*.jsonl"),
                    ("the lessons", JOB, "LESSONS.md"),
                    ("the first-divergence table", FOLDER, "rounds/R1/first_errors.jsonl"))}
ROUND = {"R-A": 1, "R-B": 1}       # the round whose η rounds the reading's raw `check` values
PUBLISH = {"R-A": "rounds/R1/DIAGNOSIS.md"}   # where a reader run's DIAGNOSIS.md goes under the results-table root (--publish)
RATIO = re.compile(r"(\bratio )-?\d+(?:\.\d+)?")   # LESSONS.md's S50 row, `ratio {ratio:.2f}` (bytegraft_routes.s50_read), from check
RATIO_MARK = "[removed: a check-derived ratio]"
FIRST_ERRORS_PER_TASK = 40     # S-wrong `dev` rows of the first-divergence table per task, by a seeded draw (the same in the three runs)
FIRST_ERRORS_SEED = 20261109
CONTEXT_FILES = ("neurons_topk/S.json", "neurons_topk/F.json")
SAMPLE_ENTRIES = ("R1.S", "R1.F", "R1.empty")   # with every R1.swap.*, R1.keep.* at S50 and every R1.slice.*
SAMPLE_SET = "dev"          # a sample row's set is its id's prefix, `dev:<task>:<n>`
SAMPLE_LEFT_OUT = "boundaries"
MODELS, SIGNS = ("S", "F"), ("+", "-")
CHOSEN_TOP = 50             # brief section 5: the 50 neurons that give the most gain
MIX_TENTHS = 7              # adoption A12: 70% of each neuron's contexts from other neurons
DROP_KEYS = ("rows", "items", "per_item")
JOB_LINE_TOKENS = 400       # assumed: tokens kept free per job line when phase 2 is counted before phase 1; the real count follows
EFFORT = "high"             # SPEC §9.4
MAX_TOKENS = {"phase1": 16000, "phase2": 64000}
MAX_DOLLARS = 8.0           # SPEC §16: a reader run, or a reader control run, is planned at $3 to $8 of list-price tokens
JOBS = ("adjacent", "not adjacent", "unresolved")
JOB_FIELDS = ("fires_in_S", "changed_in_F", "job")
JOB_SCHEMA = {"type": "object", "additionalProperties": False, "required": list(JOB_FIELDS),
              "properties": {"fires_in_S": {"type": "string"}, "changed_in_F": {"type": "string"},
                             "job": {"type": "string", "enum": list(JOBS)}}}

SYSTEM_1 = """You write the job line of one neuron of a byte-level language model. Model S is allenai/Bolmo-1B-Stage1. Model F is allenai/Bolmo-1B, the same model trained further; F can edit text at the word and character level (delete, insert, substitute, swap, spell) and S mostly cannot. A neuron is one coordinate of the MLP of one body layer: one row of the gate projection, one row of the up projection and one column of the down projection.

You get the neuron's strongest contexts on S and on F, for each sign: "+" where its input to the down projection is largest, "-" where it is most negative. The body reads bytes in patches. Each context is the patch ("at"), up to 128 bytes before it ("before") and 16 bytes after it ("after"), with the activation ("value"), the document ("doc") and the text set ("set": "d_c" is CUTE-style character text, "d_o" is ordinary text). A list can hold fewer than 20 contexts.

Write three fields:
- fires_in_S: what the neuron fires on in S, for each sign, in plain words, quoting bytes from the contexts.
- changed_in_F: what changed in F: the same job, a different job, a sign that appeared or went away, or nothing.
- job: "adjacent" if the job is adjacent to the skill (quoted strings, instruction words, letters, copying), "not adjacent" if it is not, "unresolved" if the contexts do not let you name a job. An unresolved neuron is counted as unresolved, never dropped, so write "unresolved" rather than guess.
Name only what the contexts show. Use plain words: neuron, layer, byte, patch, sign. No analogies."""
USER_1 = "Neuron {key}: layer {layer}, neuron {index}.\n<contexts>\n{contexts}\n</contexts>\nWrite the job line of neuron {key}."
CONTEXTS_OPEN, CONTEXTS_CLOSE = "<contexts>\n", "\n</contexts>"

SYSTEM_2 = """You are the reader of BYTEGRAFT. You read the stored files of one round and write one file, DIAGNOSIS.md, by READER_BRIEF.md, which is given below in full with the words table of MISSION.md. Use only the files below. Every number names the file and key it came from."""
JOB_LINES = """<job_lines>
One line per neuron, written by this run's job-line step from that neuron's contexts on S and on F alone (neurons_topk/S.json and F.json), with no other file. "list" is "chosen" for the {n_chosen} neurons of neurons_topk/neurons.json "chosen" with the most gain ("score", gained - lost on the copy-effect set; "gain_rank" 1 is the most), and "uniform" for the {n_uniform} neurons of "uniform_comparison", drawn uniformly from all body neurons.
{lines}
</job_lines>"""
CLOSE = """Write DIAGNOSIS.md now, under 200 lines, with these seven headings exactly as written and in this order:
{headings}
Section 7 is required: when it holds nothing, write "none seen" under its heading. Return only the text of the file."""


class ReaderError(RuntimeError):
    """A missing input, a request too large for the model, a model the API does not list, or a stored row from another request."""


# ------------------------------------------------------------------------------------------------ files
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(body: dict) -> str:
    return sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def read_jsonl(path: pathlib.Path) -> list:
    return I.read_jsonl(path) if path.exists() else []


def append_jsonl(path: pathlib.Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")


def aws(*args: str, capture: bool = False) -> bytes:
    return subprocess.run(["aws", *args, *AWS], check=True, stdout=subprocess.PIPE if capture else None).stdout


def sync_inputs(uri: str, local: pathlib.Path, reading: str, source: str) -> None:
    """The files the reading names from one source only, so no patch or tensor file reaches the laptop."""
    patterns = [arg for _, src, p in READINGS[reading] if src == source for arg in ("--include", p)]
    aws("s3", "sync", uri.rstrip("/") + "/", str(local), "--exclude", "*", *patterns)


def check_pattern(sources: list) -> tuple:
    """bytegraft_board's leak pattern over every drawn `check` word and sentence of the named check files (local paths, or S3 URIs read
    through `aws s3 cp <uri> -`, so the words stay in this process), with each file's sha256 and the word count for the record."""
    words, hashes = set(), {}
    for src in sources:
        data = aws("s3", "cp", src, "-", capture=True) if src.startswith("s3://") else pathlib.Path(src).read_bytes()
        hashes[src] = sha256(data)
        words |= {json.loads(line)["word_or_sentence"] for line in I.jsonl_lines(data.decode("utf-8"))}
    if not words:
        raise ReaderError("the check files hold no word or sentence, so the leak scan would pass anything")
    return W.leak_pattern(sorted(words)), {"files": hashes, "words": len(words)}


def scan(pattern, texts: dict) -> None:
    """Raises on the first text that holds a drawn `check` word or sentence. The message names the text and the offset, not the word."""
    for name, text in texts.items():
        hit = pattern.search(text)
        if hit:
            raise W.BoardError(f"{name} holds a drawn check word or sentence at character {hit.start()}; nothing was sent")


def inputs(roots: dict, reading: str) -> dict:
    """{brief row: (source, [paths relative to that source's root])}; a row with no file raises, naming every such row."""
    found, missing = {}, []
    for row, source, pattern in READINGS[reading]:
        found[row] = (source, sorted(str(p.relative_to(roots[source])) for p in roots[source].glob(pattern) if p.is_file()))
        if not found[row][1]:
            missing.append(f"{row} ({pattern} in {source}, {roots[source]})")
    if missing:
        raise ReaderError(f"{reading} lacks {len(missing)} input(s) of the brief's table: {'; '.join(missing)}")
    return found


def sample_entries(stage_a: dict, names: list) -> tuple:
    """(entries, patch size, where the size came from): the entries whose samples phase 2 holds, named in stage_a.json's terms."""
    s50 = stage_a["s50"]["S50"]
    size, why = ((s50, "s50.S50") if s50 is not None else
                 (max(int(k) for k in stage_a["s50"]["by_rung"]), "the largest patch size read (s50.by_rung), since s50.S50 is null"))
    picked = sorted(n for n in names if n in SAMPLE_ENTRIES or n.startswith(("R1.swap.", "R1.slice."))
                    or (n.startswith("R1.keep.") and n.rsplit(".", 1)[1] == str(size)))
    absent = [n for n in ("R1.S", "R1.F") if n not in picked]
    if absent:
        raise ReaderError(f"the stage job's out/ holds no samples for {absent}")
    return picked, size, why


def eta_of(board: pathlib.Path | None, reading: str, raw: list) -> float | None:
    """The round's η from eta.jsonl at the results-table root, when the reading holds `raw`, records of the job's out/ with `check`
    values to round; None when it holds none. A record to round with no η raises before any request."""
    if not raw:
        return None
    etas = {r["round"]: r["eta"] for r in read_jsonl(board / "eta.jsonl")} if board is not None else {}
    if ROUND[reading] not in etas:
        raise ReaderError(f"{raw} hold raw check values and round {ROUND[reading]} has no η in eta.jsonl at the results-table root "
                          f"({board}); nothing was sent")
    return etas[ROUND[reading]]


def sample_text(path: pathlib.Path) -> tuple:
    """(text, rows kept, rows dropped): the `dev` rows of one samples file without the `boundaries` field."""
    rows = read_jsonl(path)
    kept = [{k: v for k, v in r.items() if k != SAMPLE_LEFT_OUT} for r in rows if r["id"].split(":", 1)[0] == SAMPLE_SET]
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), len(kept), len(rows) - len(kept)


# ------------------------------------------------------------------------------------------------ neurons and contexts
def neurons(mount: pathlib.Path) -> list:
    """The CHOSEN_TOP neurons of "chosen" with the most gain (score, then gained), then every neuron of "uniform_comparison"."""
    table = json.loads((mount / "neurons_topk" / "neurons.json").read_text())
    if not isinstance(table, dict) or not {"chosen", "uniform_comparison"} <= set(table):
        raise ReaderError("neurons_topk/neurons.json is not the three-list map of round 1 stage A (chosen, uniform_comparison)")
    chosen = sorted(table["chosen"], key=lambda r: (-r["score"], -r["gained"], r["layer"], r["neuron"]))[:CHOSEN_TOP]
    rows = [{"neuron": f"L{r['layer']}N{r['neuron']}", "layer": r["layer"], "index": r["neuron"], "list": "chosen", "gain_rank": i + 1,
             "score": r["score"]} for i, r in enumerate(chosen)]
    rows += [{"neuron": f"L{r['layer']}N{r['neuron']}", "layer": r["layer"], "index": r["neuron"], "list": "uniform", "gain_rank": None,
              "score": None} for r in table["uniform_comparison"]]
    keys = [r["neuron"] for r in rows]
    if not chosen or len(keys) == len(chosen) or len(set(keys)) < len(keys):
        raise ReaderError(f"the job-line lists need chosen and uniform neurons with no neuron on both: {len(chosen)} chosen, "
                          f"{len(keys) - len(chosen)} uniform, {len(keys) - len(set(keys))} on both")
    return rows


def assign(rows: list, tables: dict, run: str, seed: int) -> tuple:
    """({label: {"S": {"+": [...], "-": [...]}, "F": {...}}}, mapping): the contexts each label's request holds, and for a control
    which contexts went where (None for the reader run)."""
    labels = [r["neuron"] for r in rows]
    for m in MODELS:
        absent = [key for key in labels if key not in tables[m]]
        if absent:
            raise ReaderError(f"neurons_topk/{m}.json has no contexts for {len(absent)} neuron(s), first {absent[0]}")
    own = {key: {m: tables[m][key] for m in MODELS} for key in labels}
    if run == "reader":
        return own, None
    rng = random.Random(seed)
    if run == "shuffled":
        order = list(range(len(labels)))
        rng.shuffle(order)
        source = {labels[i]: labels[j] for i, j in enumerate(order)}
        return ({lab: own[src] for lab, src in source.items()},
                {"run": run, "seed": seed, "contexts_of": source, "fixed_points": sum(i == j for i, j in enumerate(order))})
    given, sources = {}, {}
    for key in labels:
        given[key], sources[key] = {m: {} for m in MODELS}, {m: {} for m in MODELS}
        for m in MODELS:
            for sign in SIGNS:
                n = len(tables[m][key][sign])
                foreign = (MIX_TENTHS * n + 5) // 10
                pool = [(other, j) for other in sorted(tables[m]) if other != key for j in range(len(tables[m][other][sign]))]
                where = set(rng.sample(range(n), foreign))
                drawn = iter(rng.sample(pool, foreign))
                picked = [next(drawn) if i in where else (key, i) for i in range(n)]
                picked.sort(key=lambda s: -abs(tables[m][s[0]][sign][s[1]]["value"]))
                given[key][m][sign] = [tables[m][src][sign][j] for src, j in picked]
                sources[key][m][sign] = picked
    return given, {"run": run, "seed": seed, "share": MIX_TENTHS / 10, "rounding": "half up", "sources": sources}


# ------------------------------------------------------------------------------------------------ requests
def body(model: str, phase: str, system: str, user: str, schema: dict | None = None) -> dict:
    out = {"model": model, "max_tokens": MAX_TOKENS[phase], "system": system, "messages": [{"role": "user", "content": user}],
           "thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": EFFORT}}
    if schema is not None:
        out["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    return out


def text_of(b: dict) -> str:
    return b["system"] + "\n" + b["messages"][0]["content"]


def contexts_text(ctx: dict) -> str:
    lines = []
    for m in MODELS:
        for sign in SIGNS:
            lines.append(f"{m}, sign {sign}: {len(ctx[m][sign])} contexts")
            lines += [json.dumps(c, ensure_ascii=False) for c in ctx[m][sign]]
    return "\n".join(lines)


def phase1_bodies(model: str, rows: list, given: dict) -> dict:
    return {r["neuron"]: body(model, "phase1", SYSTEM_1, USER_1.format(key=r["neuron"], layer=r["layer"], index=r["index"],
                                                                         contexts=contexts_text(given[r["neuron"]])), JOB_SCHEMA)
            for r in rows}


def headings(brief: str) -> list:
    """The seven numbered section titles of the brief's "Output", as the headings DIAGNOSIS.md must hold."""
    output = brief.split("\n## Output", 1)[1].split("\n## ", 1)[0]
    titles = re.findall(r"^(\d)\. \*\*(.+?)\.?\*\*", output, re.M)
    if [int(n) for n, _ in titles] != list(range(1, 8)):
        raise ReaderError(f"READER_BRIEF.md's Output holds sections {[n for n, _ in titles]}, not 1 to 7")
    return [f"## {n}. {t}" for n, t in titles]


def words_table(mission: str) -> str:
    return "## The words we use" + mission.split("\n## The words we use", 1)[1].split("\n## ", 1)[0]


def drop_rows(obj, path: str = "") -> list:
    """Removes, in place, every list held under a key named in DROP_KEYS; returns the dotted paths removed."""
    gone = []
    if isinstance(obj, dict):
        for key in list(obj):
            here = f"{path}.{key}" if path else key
            if key in DROP_KEYS and isinstance(obj[key], list):
                del obj[key]
                gone.append(here)
            else:
                gone += drop_rows(obj[key], here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            gone += drop_rows(v, f"{path}[{i}]")
    return gone


def phase2_files(roots: dict, found: dict, drop: bool, reading: str, eta: float | None) -> tuple:
    """([(path, source, note, text)] of the phase-2 inputs, {path: [dotted paths dropped]}, the samples record, what was changed so
    `check` values follow §5.4). The samples are, for R-A, the subset of sample_entries, for R-B every stage B entry; `dev` rows only,
    without `boundaries`. A record of the job's out/ named in CHECK_FIELDS is rounded with `eta`; each LESSONS.md loses its ratios."""
    files, dropped, samples, shown = [], {}, None, {"check_rounded": {}, "ratios_removed": {}, "first_errors": None}
    for row, (source, paths) in found.items():
        if row == "the first-divergence table":
            rel = paths[0]
            table = read_jsonl(roots[source] / rel)
            tasks = sorted({r["task"] for r in table})
            wrong = {t: sorted((r for r in table if r["task"] == t and r["set"] == "dev" and not r["S_correct"]), key=lambda r: r["id"]) for t in tasks}
            rng = random.Random(FIRST_ERRORS_SEED)
            sent = [r for t in tasks for r in sorted(rng.sample(wrong[t], min(FIRST_ERRORS_PER_TASK, len(wrong[t]))), key=lambda r: r["id"])]
            counts = {t: {s_: {"rows": sum(r["task"] == t and r["set"] == s_ for r in table),
                               "S_wrong": sum(r["task"] == t and r["set"] == s_ and not r["S_correct"] for r in table)} for s_ in ("dev", "published")}
                      for t in tasks}
            shown["first_errors"] = {"rows_sent": [r["id"] for r in sent], "per_task_counts": counts}
            text = json.dumps({"per_task_counts_of_the_whole_table": counts}, ensure_ascii=False) + "\n" + \
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sent)
            files.append((rel, source, f"up to {FIRST_ERRORS_PER_TASK} S-wrong dev rows per task by a seeded draw, after the per-task counts "
                                       "of the whole table", text))
            continue
        if row == "the samples":
            names = [pathlib.Path(rel).stem for rel in paths]
            if reading == "R-A":
                stage_a = json.loads((roots[FOLDER] / "rounds/R1/stage_a.json").read_text())
                entries, size, why = sample_entries(stage_a, names)
            else:
                entries, size, why = sorted(names), None, "every stage B entry"
            samples = {"entries": entries, "patch_size": size, "patch_size_from": why, "rows": 0, "dropped_not_dev": 0, "files": []}
            for entry in entries:
                rel = f"samples/{entry}.jsonl"
                text, kept, gone = sample_text(roots[source] / rel)
                samples["rows"] += kept
                samples["dropped_not_dev"] += gone
                samples["files"].append(rel)
                files.append((rel, source, f"rows whose id begins {SAMPLE_SET}:, without {SAMPLE_LEFT_OUT}", text))
            continue
        for rel in paths:
            if rel in CONTEXT_FILES:
                continue
            text = (roots[source] / rel).read_text(encoding="utf-8")
            name = pathlib.Path(rel).name
            if source == JOB and name in W.CHECK_FIELDS:
                text = json.dumps(W.round_check(json.loads(text), W.CHECK_FIELDS[name], eta), indent=1, ensure_ascii=False)
                shown["check_rounded"][rel] = eta
            if name == "LESSONS.md":
                text, shown["ratios_removed"][rel] = RATIO.subn(r"\g<1>" + RATIO_MARK, text)
            if drop and rel.endswith(".json"):
                obj = json.loads(text)
                gone = drop_rows(obj)
                if gone:
                    text, dropped[rel] = json.dumps(obj, indent=1, ensure_ascii=False), gone
            files.append((rel, source, None, text))
    return files, dropped, samples, shown


def job_line_text(row: dict, line: dict) -> str:
    return json.dumps({"neuron": row["neuron"], "list": row["list"], "gain_rank": row["gain_rank"], "score": row["score"],
                       **{k: line[k] for k in JOB_FIELDS}}, ensure_ascii=False)


def phase2_body(model: str, brief: str, mission: str, files: list, rows: list, lines: dict | None) -> dict:
    """The diagnosis request. With `lines` None it is the size check before phase 1, never sent."""
    parts = [f'<file path="studies/bytegraft/scripts/READER_BRIEF.md">\n{brief}\n</file>',
             f'<file path="studies/bytegraft/MISSION.md" part="the words we use">\n{words_table(mission)}\n</file>']
    parts += [f'<file path="{rel}" from="{source}"' + (f' rows="{note}"' if note else "") + f'>\n{text}\n</file>'
              for rel, source, note, text in files]
    parts.append(JOB_LINES.format(n_chosen=sum(r["list"] == "chosen" for r in rows), n_uniform=sum(r["list"] == "uniform" for r in rows),
                                  lines="(counted before the job lines exist)" if lines is None else
                                  "\n".join(job_line_text(r, lines[r["neuron"]]) for r in rows)))
    parts.append(CLOSE.format(headings="\n".join(headings(brief))))
    return body(model, "phase2", SYSTEM_2, "\n\n".join(parts))


def validate(text: str, heads: list, pattern) -> list:
    """Why DIAGNOSIS.md cannot stand, or []: every heading on a line of its own, in order; section 7 not empty; no check word."""
    lines = [line.rstrip() for line in text.splitlines()]
    reasons, last = [], -1
    for h in heads:
        at = [i for i, line in enumerate(lines) if line == h]
        if not at:
            reasons.append(f"heading {h!r} is missing")
            continue
        if at[0] < last:
            reasons.append(f"heading {h!r} is out of order")
        last = at[0]
    if heads[-1] in lines:
        after = lines[lines.index(heads[-1]) + 1:]
        end = next((i for i, line in enumerate(after) if re.match(r"#{1,2} ", line)), len(after))
        if not "\n".join(after[:end]).strip():
            reasons.append('section 7, Openings, is empty (the brief asks for "none seen" when nothing was seen)')
    hit = pattern.search(text)
    if hit:
        reasons.append(f"a drawn check word or sentence at character {hit.start()}")
    return reasons


# ------------------------------------------------------------------------------------------------ the API
def spec_model() -> str:
    """The editor's model id as SPEC §9.4 names it. It is used only after the API's model list shows it."""
    m = re.search(r"^### 9\.4 Editor\s+Model id `([^`]+)`", SPEC.read_text(), re.M)
    if m is None:
        raise ReaderError("SPEC.md §9.4 names no model id in the form: Model id `<id>`")
    return m.group(1)


def model_window(api, model: str) -> int:
    listed = api.models()
    if model not in listed:
        raise ReaderError(f"SPEC §9.4 names {model!r}, which the API's model list does not show. The list: {sorted(listed)}")
    return listed[model]


class Api:
    """The Messages API through the anthropic SDK, the key read from the env var `key_env` and never written. `client` replaces the
    SDK client in the dry run, so every other line here runs there too."""

    def __init__(self, key_env: str | None = None, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ[key_env], max_retries=0, timeout=anthropic.Timeout(1800.0, connect=30.0))
        self.client = client

    def models(self) -> dict:
        return {m.id: m.max_input_tokens for m in self.client.models.list()}

    def count(self, b: dict) -> int:
        return self.client.messages.count_tokens(**{k: v for k, v in b.items() if k != "max_tokens"}).input_tokens

    def call(self, req: dict) -> tuple:
        """One streamed request. HTTP 408, 429, 5xx and connection errors raise Retryable for call_with_retry. A reply that is not an
        answer (another model, a stop other than end_turn) comes back with its `problem`, so its usage row is written before the run stops."""
        import anthropic
        import httpx2
        t0 = time.monotonic()
        try:
            with self.client.messages.stream(**req["body"]) as stream:
                msg = stream.get_final_message()
                request_id = stream.request_id
        except (anthropic.APIConnectionError, httpx2.TransportError) as e:
            raise Retryable(f"{req['id']}: {type(e).__name__}: {e}") from e
        except anthropic.APIStatusError as e:
            if retryable_status(e):
                raise Retryable(f"{req['id']}: {e.status_code} {e.type}: {e.api_message}") from e
            raise
        usage = {**anthropic_usage(req["id"], msg, round(time.monotonic() - t0, 3), utc_now()), "request_id": request_id,
                 "cache_1h_tokens": msg.usage.cache_creation.ephemeral_1h_input_tokens if msg.usage.cache_creation else 0}
        for key in ("cache_creation_input_tokens", "cache_read_input_tokens"):   # a refusal's usage can leave these out
            usage[key] = usage[key] or 0
        reply = {"id": req["id"], "message_id": msg.id, "model": msg.model, "stop_reason": msg.stop_reason,
                 "stop_details": msg.stop_details.to_dict() if msg.stop_details else None,
                 "thinking": [b.thinking for b in msg.content if b.type == "thinking"],
                 "text": "".join(b.text for b in msg.content if b.type == "text"),
                 "problem": message_problem({"id": req["id"], "model": req["body"]["model"]}, msg)}
        return reply, usage


def job_line(reply: dict) -> tuple:
    """(line, None) or (None, why the reply is not a job line)."""
    if reply["problem"]:
        return None, reply["problem"]
    line = json.loads(reply["text"])      # output_config.format: valid JSON on end_turn
    if set(line) != set(JOB_FIELDS) or line["job"] not in JOBS:
        return None, f"not the job-line schema: {line}"
    return line, None


def spent(out: pathlib.Path) -> float:
    """List-price dollars of every billed reply in this run's usage.jsonl, a stopped earlier attempt into the same --out included."""
    table = prices()
    return sum(row_dollars(r, table) for r in read_jsonl(out / "usage.jsonl"))


def cap_reached(out: pathlib.Path, dollars: float, cap: float) -> ReaderError:
    return ReaderError(f"the dollar cap ${cap:g} is reached: ${dollars:.4f} at list prices in {out / 'usage.jsonl'}; nothing more is sent. "
                       "A rerun into the same --out with a higher --max-dollars goes on from the replies kept.")


def phase1(api, out: pathlib.Path, bodies: dict, concurrency: int, max_dollars: float = MAX_DOLLARS) -> dict:
    """{label: job line}. Each reply's usage row and line are written as it arrives. At most `concurrency` requests are in flight, and a
    new one is sent only while nothing has failed and the replies are under `max_dollars`; once either happens no request is sent, those
    in flight finish and are billed (so the cap is passed by at most `concurrency` replies), every finished reply is kept, and the run
    raises. A rerun into the same folder sends only the labels it lacks."""
    path = out / "phase1" / "job_lines.jsonl"
    done = {r["neuron"]: r for r in read_jsonl(path)}
    for key, row in done.items():
        if key not in bodies or row["prompt_sha256"] != digest(bodies[key]):
            raise ReaderError(f"{path} holds a job line of {key} from another request; write to a new --out")
    queue = [(key, {"id": f"p1-{key}", "body": b}) for key, b in bodies.items() if key not in done]
    dollars, table = spent(out), prices()
    if queue and dollars >= max_dollars:
        raise cap_reached(out, dollars, max_dollars)
    errors, running = [], {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while queue or running:
            while queue and len(running) < concurrency and not errors:
                key, req = queue.pop(0)
                running[pool.submit(call_with_retry, api.call, req)] = key
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                key = running.pop(fut)
                if fut.exception() is not None:
                    errors.append(fut.exception())
                    continue
                reply, usage = fut.result()
                append_jsonl(out / "usage.jsonl", usage)
                dollars += row_dollars(usage, table)
                line, why = job_line(reply)
                if why:
                    write_json(out / "phase1" / "failed" / f"{key}.json", reply)
                    errors.append(ReaderError(f"{key}: {why}"))
                else:
                    append_jsonl(path, {"neuron": key, "prompt_sha256": digest(bodies[key]), **line, "message_id": reply["message_id"],
                                        "thinking": reply["thinking"]})
                    done[key] = line
                if dollars >= max_dollars and not errors:
                    errors.append(cap_reached(out, dollars, max_dollars))
    if errors:
        raise ReaderError(f"phase 1 stopped ({len(errors)} reason(s)); the finished lines are kept in {path} and a rerun into the same "
                          f"--out sends the rest. First: {errors[0]}") from errors[0]
    return {key: {k: done[key][k] for k in JOB_FIELDS} for key in bodies}


def job_counts(rows: list, lines: dict) -> dict:
    """Brief section 5's count on each list: the control runs are scored by the same count (adoption A12)."""
    out = {}
    for name in ("chosen", "uniform"):
        jobs = [lines[r["neuron"]]["job"] for r in rows if r["list"] == name]
        out[name] = {**{j: jobs.count(j) for j in JOBS}, "n": len(jobs), "adjacent_share": jobs.count("adjacent") / len(jobs)}
    return out


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def spend_line(key_name: str, kind: str, reading: str, model: str, n: int, record: str, dollars: float) -> str:
    """One row for the spend log of infra/operations/credits/ANTHROPIC_KEYS.md, in the editor's form (bytegraft_loop.finish)."""
    now = datetime.now().astimezone()
    when = f"{now:%Y-%m-%d %H:%M} {now:%Z} ({datetime.now(timezone.utc):%H:%M}Z)"
    return (f"| {when} | {key_name} | BYTEGRAFT reader {reading}, {kind} run, {model} effort {EFFORT}, {n} requests (usage log "
            f"`{record}usage.jsonl`, manifest `{record}manifest.json`) | **{dollars:.3f}** (list prices, usage log) | fill in |")


# ------------------------------------------------------------------------------------------------ the run
def run(api, mount: pathlib.Path, job_out: pathlib.Path, reading: str, kind: str, seed: int, out: pathlib.Path, check_files: list,
        concurrency: int = 8, count_only: bool = False, key_name: str = "", refs: dict | None = None, record: str | None = None,
        board: pathlib.Path | None = None, max_dollars: float = MAX_DOLLARS) -> int:
    """One reader run. Returns 0 when DIAGNOSIS.md stands (or after the counts alone with `count_only`), 1 when it was rejected. It stops
    once its billed replies reach `max_dollars` at list prices (`phase1`, and before the diagnosis request)."""
    started = utc_now()
    if kind not in RUNS or reading not in READINGS:
        raise ReaderError(f"run is one of {RUNS} and reading one of {tuple(READINGS)}, not {kind!r} and {reading!r}")
    if (out / "phase2" / "response.json").exists():
        raise ReaderError(f"{out} already holds a phase-2 reply; write to a new --out")
    pattern, check_record = check_pattern(check_files)
    roots = {FOLDER: mount, JOB: job_out}
    found = inputs(roots, reading)
    eta = eta_of(board, reading, [rel for _, (source, paths) in found.items() if source == JOB for rel in paths
                                  if pathlib.Path(rel).name in W.CHECK_FIELDS])
    rows = neurons(mount)
    tables = {m: json.loads((mount / "neurons_topk" / f"{m}.json").read_text()) for m in MODELS}
    given, mapping = assign(rows, tables, kind, seed)
    brief, mission, model = BRIEF.read_text(), MISSION.read_text(), spec_model()
    bodies = phase1_bodies(model, rows, given)
    files, dropped, samples, shown = phase2_files(roots, found, False, reading, eta)
    pre = phase2_body(model, brief, mission, files, rows, None)
    scan(pattern, {**{f"the job-line request of {key}": text_of(b) for key, b in bodies.items()}, "the diagnosis request": text_of(pre)})

    window = model_window(api, model)
    budget, reserve = window - MAX_TOKENS["phase2"], JOB_LINE_TOKENS * len(rows)
    counted = {"phase2_before_job_lines": api.count(pre)}
    if counted["phase2_before_job_lines"] + reserve > budget:
        files, dropped, samples, shown = phase2_files(roots, found, True, reading, eta)
        pre = phase2_body(model, brief, mission, files, rows, None)
        counted["phase2_before_job_lines_after_drop"] = api.count(pre)
        if counted["phase2_before_job_lines_after_drop"] + reserve > budget:
            raise ReaderError(f"the diagnosis request holds {counted['phase2_before_job_lines_after_drop']:,} input tokens after dropping "
                              f"{sum(map(len, dropped.values()))} per-item arrays, and {reserve:,} more are kept for the job lines: over "
                              f"{budget:,} (the model's {window:,} less {MAX_TOKENS['phase2']:,} for the reply). Nothing was sent.")
    counted["phase1"] = {key: api.count(b) for key, b in bodies.items()}
    p = prices()[model]
    estimate = (sum(counted["phase1"].values()) + counted.get("phase2_before_job_lines_after_drop", counted["phase2_before_job_lines"])
                + reserve) * p["input"] / 1e6
    print(f"[reader] {reading}, {kind} run: {len(bodies)} job-line requests, {sum(counted['phase1'].values()):,} input tokens; the diagnosis "
          f"request {counted.get('phase2_before_job_lines_after_drop', counted['phase2_before_job_lines']):,} before the job lines; "
          f"input at list price about ${estimate:.2f} (${p['input']:.2f}/M), output billed on top at ${p['output']:.2f}/M; the run stops at "
          f"${max_dollars:g}", flush=True)
    for key, b in bodies.items():
        write_json(out / "requests" / "phase1" / f"{key}.json", b)
    if mapping is not None:
        write_json(out / "controls" / f"{kind}_mapping.json", mapping)
    used = [(source, rel) for row, (source, paths) in found.items() for rel in (samples["files"] if row == "the samples" else paths)]
    manifest = {"reader": "infra/pg/bytegraft_reader.py", "git_commit": git_commit(), "reading": reading, "run": kind, "seed": seed,
                "model": model, "context_window": window, "effort": EFFORT, "max_tokens": MAX_TOKENS,
                "sources": refs or {FOLDER: str(mount), JOB: str(job_out)},
                "inputs": {f"{'folder' if source == FOLDER else 'job_out'}/{rel}": sha256((roots[source] / rel).read_bytes()) for source, rel in used},
                "samples": samples, "check_shown": {**shown, "eta_source": None if eta is None else str(board / "eta.jsonl")},
                "repo_files": {str(f.relative_to(REPO)): sha256(f.read_bytes()) for f in (BRIEF, MISSION, SPEC)},
                "check_scan": check_record, "neurons": {name: sum(r["list"] == name for r in rows) for name in ("chosen", "uniform")},
                "controls": None if mapping is None else {"mapping": f"controls/{kind}_mapping.json", "fixed_points": mapping.get("fixed_points")},
                "dropped": dropped, "tokens": {"counted": counted}, "dollars": {"estimate_input_list": round(estimate, 4), "max": max_dollars,
                "prices": "infra/operations/anthropic-direct/analyze.py PRICES (list, USD per million tokens)", "rates": p},
                "started": started}
    if count_only:
        write_json(out / "manifest.json", {**manifest, "count_only": True, "finished": utc_now()})
        return 0

    lines = phase1(api, out, bodies, concurrency, max_dollars)
    if spent(out) >= max_dollars:
        raise cap_reached(out, spent(out), max_dollars)
    final = phase2_body(model, brief, mission, files, rows, lines)
    scan(pattern, {"the diagnosis request": text_of(final)})
    counted["phase2"] = api.count(final)
    if counted["phase2"] > budget:
        raise ReaderError(f"the diagnosis request holds {counted['phase2']:,} input tokens with the job lines, over {budget:,}; the job "
                          f"lines are kept in {out / 'phase1'}. Nothing more was sent.")
    write_json(out / "requests" / "phase2.json", final)
    reply, usage = call_with_retry(api.call, {"id": "p2-diagnosis", "body": final})
    append_jsonl(out / "usage.jsonl", usage)
    write_json(out / "phase2" / "response.json", reply)
    heads = headings(brief)
    reasons = ([f"the reply is not an answer: {reply['problem']}"] if reply["problem"] else []) + validate(reply["text"], heads, pattern)
    name = "DIAGNOSIS.rejected.md" if reasons else "DIAGNOSIS.md"
    (out / name).write_text(reply["text"], encoding="utf-8")

    rows_used = read_jsonl(out / "usage.jsonl")
    dollars = sum(row_dollars(r, prices()) for r in rows_used)
    billed = {f: sum(r[f] for r in rows_used) for f in ("prompt_tokens", "completion_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
    manifest.update({"tokens": {"counted": counted, "billed": billed, "replies": len(rows_used)},
                     "dollars": {**manifest["dollars"], "list": round(dollars, 4)}, "job_lines": job_counts(rows, lines),
                     "diagnosis": {"file": name, "lines": len(reply["text"].splitlines()), "reasons": reasons}, "finished": utc_now()})
    write_json(out / "manifest.json", manifest)
    print(f"[reader] {name}: {len(reply['text'].splitlines())} lines" + (f"; rejected: {'; '.join(reasons)}" if reasons else ""), flush=True)
    print(spend_line(key_name, kind, reading, model, len(rows_used), record or f"{out}/", dollars), flush=True)
    return 1 if reasons else 0


def publish(src: pathlib.Path, root: str, rel: str) -> str:
    """Copies `src` to `rel` under the results-table root, a local folder or an S3 prefix. A file already there raises; nothing is
    overwritten."""
    if root.startswith("s3://"):
        uri = root.rstrip("/") + "/" + rel
        ls = subprocess.run(["aws", "s3", "ls", uri, *AWS], capture_output=True, text=True)
        if ls.returncode == 0:
            raise ReaderError(f"{uri} already exists; DIAGNOSIS.md is not copied over it")
        if ls.returncode != 1 or ls.stderr.strip():
            raise ReaderError(f"aws s3 ls {uri} failed with exit {ls.returncode}: {ls.stderr.strip()}")
        aws("s3", "cp", str(src), uri)
        return uri
    dst = pathlib.Path(root) / rel
    if dst.exists():
        raise ReaderError(f"{dst} already exists; DIAGNOSIS.md is not copied over it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return str(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--reading", choices=tuple(READINGS), required=True)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--mount-s3", help="the editor's data folder of round 1, an S3 prefix; only the reading's inputs are synced")
    where.add_argument("--mount", help="the editor's data folder of round 1, a local folder")
    job = ap.add_mutually_exclusive_group(required=True)
    job.add_argument("--job-out-s3", help="the stage job's out/ (A for R-A, B for R-B), an S3 prefix; only the reading's inputs are synced")
    job.add_argument("--job-out", help="the stage job's out/, a local folder")
    board_at = ap.add_mutually_exclusive_group(required=True)
    board_at.add_argument("--board-s3", help="the results-table root of round 1's attempt, an S3 prefix: eta.jsonl is synced from it, and "
                                             "--publish copies DIAGNOSIS.md under it")
    board_at.add_argument("--board", help="the results-table root, a local folder")
    ap.add_argument("--run", choices=RUNS, required=True)
    ap.add_argument("--publish", action="store_true", help=f"R-A's reader run only: a DIAGNOSIS.md that passed its check goes to "
                                                            f"{PUBLISH['R-A']} under the results-table root, never over a file there")
    ap.add_argument("--seed", type=int, required=True, help="the controls' seed, written into the record (unused by the reader run)")
    ap.add_argument("--key-env", required=True, help="the env var that holds the API key; the key is never written or printed")
    ap.add_argument("--key-name", required=True, help="the key's name in infra/operations/credits/ANTHROPIC_KEYS.md, for the spend line")
    ap.add_argument("--check-words", nargs="+", required=True, help="every drawn check file (local or s3://), as build_mount reads them")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-s3", help="S3 prefix the outputs are synced to at the end")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--count-only", action="store_true", help="count every request's input tokens and stop; nothing is billed")
    ap.add_argument("--max-dollars", type=float, default=MAX_DOLLARS, help="stop once the billed replies reach this many list-price dollars "
                                                                          "(SPEC §16 plans $3 to $8 per run)")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    if a.publish and (a.run != "reader" or a.reading not in PUBLISH):
        raise ReaderError(f"--publish is for the reader run of {sorted(PUBLISH)}, not the {a.run} run of {a.reading}")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mount = out / "mount" if a.mount_s3 else pathlib.Path(a.mount)
    job_out = out / "job_out" if a.job_out_s3 else pathlib.Path(a.job_out)
    if a.mount_s3:
        sync_inputs(a.mount_s3, mount, a.reading, FOLDER)
    if a.job_out_s3:
        sync_inputs(a.job_out_s3, job_out, a.reading, JOB)
    board = out / "board" if a.board_s3 else pathlib.Path(a.board)
    if a.board_s3:
        aws("s3", "sync", a.board_s3.rstrip("/") + "/", str(board), "--exclude", "*", "--include", "eta.jsonl")
    record = a.out_s3.rstrip("/") + "/" if a.out_s3 else None
    refs = {FOLDER: a.mount_s3 or str(mount.resolve()), JOB: a.job_out_s3 or str(job_out.resolve())}
    code = run(Api(a.key_env), mount, job_out, a.reading, a.run, a.seed, out, a.check_words, a.concurrency, a.count_only, a.key_name,
               refs, record, board, a.max_dollars)
    if a.out_s3 and not a.count_only:
        aws("s3", "sync", str(out), record, "--exclude", "mount/*", "--exclude", "job_out/*", "--exclude", "board/*")
    if a.publish and code == 0 and not a.count_only:
        print(f"[reader] DIAGNOSIS.md copied to {publish(out / 'DIAGNOSIS.md', a.board_s3 or a.board, PUBLISH[a.reading])}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
