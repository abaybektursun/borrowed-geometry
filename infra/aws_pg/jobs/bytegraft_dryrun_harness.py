"""T1 of ENGINEERING.md: loop, kernel and scorer as real separate processes, on the laptop, with no sandbox.

    python -m infra.aws_pg.jobs.bytegraft_dryrun_harness [--work DIR] [--only name,name]

The `script` backend replaces the API and `bytegraft_fakecore` replaces core. No weights, no GPU, no network. The
last line is BYTEGRAFT_DRYRUN_HARNESS_OK. Each scenario asserts on the record the run left on disk, since
that is what the program will read. An assertion stops the dry run with its traceback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import time
from pathlib import Path

import numpy as np

from infra.aws_pg.jobs import bytegraft_fakecore as fc
from infra.aws_pg.jobs import bytegraft_sandbox as sandbox
from infra.aws_pg.jobs.bytegraft_editor import CAPTURE_NAME, dev_rows_match, fill_script, folder_given, kernel_startup, run_config
from infra.pg import bytegraft_kernel as bk
from infra.pg.bytegraft_items import read_jsonl
from infra.pg import bytegraft_loop as bl
from infra.pg import bytegraft_scorer as bs

REPO = Path(__file__).resolve().parents[3]
CORE = "infra.aws_pg.jobs.bytegraft_fakecore:fake"
WORK: Path = Path()
CAP = 200
PATCH = """
idx = sorted({{core.score.table_index(x["id"]) for x in dev_items()[:{n}]}})
save_patch(sparse_patch({{"lm_head.weight": (idx, [5.0] * len(idx))}}), {name!r})
print(len(idx))
"""


def patch_cell(name: str, n: int) -> str:
    return PATCH.format(n=n, name=name)


def make(name: str, steps: list, attempt: int = 1, resume_from=None, env=None, earlier_notes: str = "",
         bank_paths: str = "", withheld: bool = False, start_entries=(), angle: str = "none", goal_version: int = 2, r1: bool = False,
         **over) -> dict:
    """One run's directories, data and config, shaped as bytegraft_editor shapes them."""
    base = WORK / name / f"attempt_{attempt}"
    out, private, inputs, scratch, outbox = (base / x for x in ("out", "private", "in", "scratch", "outbox"))
    for d in (out, private, inputs, scratch, outbox):
        d.mkdir(parents=True)
    words = [f"word{i}" for i in range(20)]
    fc.write_set(inputs / "dev.jsonl", fc.build_set("dev", 5))
    fc.write_set(inputs / "check.jsonl", fc.build_set("chk", 10))
    ordinary = [{"id": f"probe:ordinary:{i:04d}", "task": "ordinary", "word_or_sentence": None, "context": f"An ordinary passage number {i} of text.",
                 "gold": None, "word_rank": None, "stratum": "probe"} for i in range(4)]
    fc.write_set(inputs / "probe.jsonl", fc.build_set("prb", 1) + ordinary)
    fc.write_set(inputs / "guard_proxy.jsonl", fc.build_set("grd", 1))
    (inputs / "d_c.jsonl").write_text("".join(json.dumps({"id": f"dc{i}", "text": f"Question: spell\nAnswer: \"word{i}\"."}) + "\n" for i in range(3)))
    (inputs / "d_o.jsonl").write_text("".join(json.dumps({"id": f"do{i}", "text": f"Ordinary text {i}."}) + "\n" for i in range(3)))
    (inputs / "train_words.txt").write_text("\n".join(words))
    (inputs / "train_rand_words.txt").write_text("xkcdq\n")
    (inputs / "vocab.txt").write_text("apple\n")
    start = inputs / "start"
    start.mkdir()
    fc.Patch([{"op": "sparse", "tensor": "lm_head.weight", "idx": "i", "values": "v"}] if start_entries else [],
             {"i": np.array(start_entries, np.int64), "v": np.full(len(start_entries), 7.0, np.float32)} if start_entries else {}).write(start)
    kernel_json = inputs / "kernel.json"
    kernel_json.write_text(json.dumps({**{k: str(inputs / f"{k}.jsonl") for k in ("dev", "probe", "guard_proxy", "d_c", "d_o")},
                                       **{k: str(inputs / f"{k}.txt") for k in ("train_words", "train_rand_words", "vocab")},
                                       "core": CORE, "seed": 1, "device": "cpu", "outbox": str(outbox), "scratch": str(scratch),
                                       "start_patch": str(start)}))
    (base / "script.json").write_text(json.dumps(steps))
    child_env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1", **(env or {})}
    worker = [sys.executable, "-m", "infra.pg.bytegraft_kernel", "--capture", str(scratch / CAPTURE_NAME),
              "--startup", kernel_startup(str(kernel_json))]
    kernel = {"argv": worker, "capture_dir": str(scratch), "control": {"kind": "process"}, "env": child_env, "cwd": str(scratch),
              "stderr": str(out / "kernel.stderr.log")}
    goal = {"cap": CAP, "C_F": 57.2, "C_S": 26.2, "chain": "scripted top neurons", "C_P0": 30.1, "t_dev": 120, "t_fit": 900}
    cfg = run_config(run=name, attempt=attempt, out=out, private=private, outbox=outbox, config_path=base / "config.json",
                     goal=goal, cap=CAP, core=CORE, backend="script", script=str(base / "script.json"), dev=str(inputs / "dev.jsonl"),
                     start_patch=str(start), check={"file": str(inputs / "check.jsonl")}, kernel=kernel, python=[sys.executable],
                     env=child_env, earlier_notes=earlier_notes, bank_paths=bank_paths, notes_withheld=withheld, eta=2.0,
                     resume_from=str(resume_from) if resume_from else None, device="cpu", goal_version=goal_version, r1=r1,
                     threads=1, gpu_sampler=False, key_name="dry run", scratch=scratch, angle=angle)
    cfg.update({"grace_s": 1.0, "tick_s": 0.2, "api_wait_s": 0.0, "retry_base_s": 0.0005, **over})
    (base / "config.json").write_text(json.dumps(cfg))
    return cfg


def loop_argv(cfg: dict) -> list:
    return [sys.executable, "-m", "infra.pg.bytegraft_loop", "--config", cfg["config"]]


def run(cfg: dict) -> int:
    return subprocess.run(loop_argv(cfg), cwd=REPO, env=cfg["env"], stdout=subprocess.DEVNULL).returncode


def rows(cfg: dict, file: str) -> list:
    path = Path(cfg["out"]) / file
    return read_jsonl(path) if path.exists() else []


def load(cfg: dict, file: str) -> dict:
    return json.loads((Path(cfg["out"]) / file).read_text())


def results(cfg: dict) -> list:
    """Tool results in order, as the editor read them."""
    return [r for r in rows(cfg, "calls.jsonl") if r["event"] == "result"]


def outputs(cfg: dict) -> list:
    return [r["output"] for r in results(cfg)]


def replies(cfg: dict) -> list:
    return [json.loads(x["output"]) for x in results(cfg) if x["tool"] in ("check", "commit")]


def turn_files(cfg: dict) -> list:
    return [json.loads(p.read_text()) for p in sorted((Path(cfg["out"]) / "turns").glob("*.json"))]


def last_user_text(cfg: dict, turn: int) -> str:
    """Everything the editor was sent before the reply of `turn`."""
    return json.dumps(turn_files(cfg)[turn]["new_messages"])


# --- scenarios ----------------------------------------------------------------------------------------------

def goal_text() -> None:
    """The template is SPEC 9.5 byte for byte, and the budget line is the spec's line."""
    spec = (REPO / "studies" / "bytegraft" / "SPEC.md").read_text()
    block = re.search(r"### 9\.5 Goal text v2\n\n[^\n]*\n\n```\n(.*?)```", spec, re.S).group(1)
    assert block == bl.GOAL_V2, "GOAL_V2 differs from SPEC 9.5"
    assert len(set(bl.GOALS.values())) == len(set(bl.GOAL_SHA256.values())) == 7, "seven versions, seven hashes"
    known = {4: "cec4182af4847ea4725959ee80884b9966ece531bcbae3b74ccf64636b63d843"}     # m1m_lora_lr1e-4_1's metrics.json goal_sha256
    assert all(bl.GOAL_SHA256[v] == h for v, h in known.items()), "an earlier version's hash moved"
    assert "surgeon" not in bl.GOAL_V3 and "data folder" not in bl.GOAL_V3 and "editor" in bl.GOAL_V3, "v3, R1's text, uses MISSION.md's words and names no folder"
    assert folder_given(2, False, True) and not folder_given(3, False, False) and not folder_given(3, True, True), "the goal text names a folder only when one is given"
    assert raised(lambda: folder_given(2, False, False), ValueError) and raised(lambda: folder_given(2, True, True), ValueError), "v2 names a folder in its body"
    assert not folder_given(4, False, False) and folder_given(4, False, True), "v4 runs with or without a folder"
    # goal text v4: under about 5,000 characters before its tool reference, MISSION.md's words, every tool it relies on in its text and
    # in the library, and a tool reference whose every line names a function of the library's __all__
    import infra.pg.bytegraft_lib as lib
    filled = bl.GOAL_V4 + bl.V4_ITEMS_FOLDER + bl.V4_ITEMS_ROWS + bl.V4_ITEMS_SCORE + bl.V4_FOLDER_READS
    assert len(bl.GOAL_V4.replace("{tools}", "")) + len(bl.V4_ITEMS_FOLDER + bl.V4_ITEMS_ROWS + bl.V4_FOLDER_READS) < 5200, "v4 is short"
    assert "surgeon" not in filled and all(re.search(rf"\b{n}\b", filled) for n in bl.V4_TOOLS), "v4 names its tools"
    assert all(n in lib.__all__ and callable(getattr(lib, n)) for n in bl.V4_TOOLS + ("top_contexts",)), "v4's tools exist"
    assert all(re.search(rf"\b{n}\b", filled.replace(bl.GOAL_V4, bl.GOAL_V5)) for n in bl.V5_TOOLS) and all(n in lib.__all__ for n in bl.V5_TOOLS), "v5 names write_reasons"
    assert "{beat}" in bl.GOAL_V5 and "That is the score to beat" not in bl.GOAL_V5 and "needs a reason" in bl.GOAL_V5
    v6 = filled.replace(bl.GOAL_V4, bl.GOAL_V6)
    assert all(re.search(rf"\b{n}\b", v6) for n in bl.V6_TOOLS) and all(n in lib.__all__ and callable(getattr(lib, n)) for n in bl.V6_TOOLS), "v6 names its tools"
    assert bl.GOAL_V6 == bl.GOAL_V5.replace(bl.V5_REPEAT, bl.V5_REPEAT + bl.V6_UNITS + bl.V6_RECIPE) and all(s in bl.GOAL_V6 for s in (
        "6,144", "1,048,832", "4,096", "10,240", "flat 2,048", "theta 500,000", "i + 64", "post_attention_layernorm")), "v6 is v5 with the units and the attention facts"
    assert all(s in bl.V6_RECIPE for s in ("2510.00553 App. E", "2602.09870", "after k_norm and before rotary", "k cos θδ - rotate_half(k) sin θδ",
                                           "divided entry by entry by q_norm's weight", "a positive multiple raises", "random d of equal norm", "v shuffled")) \
        and len(bl.V6_RECIPE) < 10 * 135 and "Lee et al." not in bl.V6_RECIPE and "from 0.00035 to 0.00074" in bl.V6_RECIPE, \
        "v6's QK recipe: the key side, q_proj's frame, the sign, the controls, GPU test 6's example, at most ten lines"
    # goal text v7 (2026-11-10): v6 (amended) with five parts replaced (review of 2026-11-10 on the term tools: W1, C4 to C7, G4, N6 to N8), so
    # every other sentence of v6 is v7's too; its tools in the text and in the library; the curve from the beat file. v6's hash is the one
    # explore_pre_3 was launched with (its beat uploaded at 02:40Z), so v6 is not changed again
    known.update({6: "964655ffbcd5"})
    assert all(bl.GOAL_SHA256[v].startswith(h) for v, h in known.items()), "an earlier version's hash moved"
    v7 = filled.replace(bl.GOAL_V4, bl.GOAL_V7)
    assert all(re.search(rf"\b{n}\b", v7) for n in bl.V7_TOOLS) and all(n in lib.__all__ and callable(getattr(lib, n)) for n in bl.V7_TOOLS), "v7 names its tools"
    rest = bl.GOAL_V6
    for part in (bl.V6_FIRST, bl.V6_START, bl.V6_METHOD, bl.V6_FIT_BEAT, bl.V6_DOSE):
        rest = rest.replace(part, "\0")
    assert all(piece in bl.GOAL_V7 for piece in rest.split("\0")) and rest.count("\0") == 5, "v7 keeps every other part of v6 verbatim"
    assert bl.V6_UNITS in bl.GOAL_V7 and bl.V4_MEASURED in bl.GOAL_V7 and bl.GOAL_V7.endswith(bl.V4_TAIL) and all(
        k in bl.GOAL_V7 for k in ("{items}", "{folder_reads}", "{tools}", "{beat}", "{curve}")), "v7 keeps v6's facts and v4's facts and tail"
    assert all(s in bl.GOAL_V7 for s in (
        "112 terms, 753,664 stored numbers", "term_effect(tensor, item)", "term_reads(tensor, items)", "reset(), then write_lowrank(tensor, u, v, reason)",
        'fit_terms({"max_tokens": M, "seed": s, "lr": 1e-4}, alpha=32)', 'no alpha and no "lr" trains at scale 1 and rate 1e-5',
        "a head-to-head at a fixed size", "P0 itself is over the cap", "Reach a higher score than that scripted patch at or under its size; the same "
        "score with fewer numbers also counts", "ablate on P0 scores all of dev once per term", "components refit mode",
        "plus cross entropy on the gold bytes and a KL anchor to S", "read on a stand-in model only")) and "surgeon" not in bl.GOAL_V7
    assert "in proportion" not in bl.GOAL_V7 and "the query row's q norm" not in bl.GOAL_V7 and "step(item)" not in bl.GOAL_V7 \
        and "Your fits will be matched afterwards by a scripted run" not in bl.GOAL_V7, "v7 drops the unrun dose claim, the q norm wording, step and the old match line"
    assert len(bl.GOAL_V7.replace("{tools}", "")) < len(bl.GOAL_V6.replace("{tools}", "")) + 1800, "v7 is about v6's length"
    curve = {"run": "components_1", "items": 480, "subset_seed": 20261105, "per_task": 40, "S": 15.0, "P0": 35.21, "refit_tokens": 1500000,
             "points": [{"kind": "top", "k": 4, "seed": None, "refit": False, "N": 20480, "C": 18.5},
                        {"kind": "top", "k": 32, "seed": None, "refit": True, "N": 200704, "C": 30.25},
                        {"kind": "random", "k": 16, "seed": 0, "refit": False, "N": 90112, "C": 16.0}]}
    assert bl.curve_text({"curve": curve}) == (
        "The scripted comparison (components_1, no LLM) ranked P0's terms by how far the gold byte's log-odds fall when each one alone is removed, "
        "kept the top k and scored them by decode on 480 dev items (40 per task, drawn by numpy.random.default_rng(20261105).choice per task in "
        "dev's order), where S scores 15.00 and P0 35.21. Top k with no refit: 4 (20,480 numbers) 18.50. "
        "Refitted in P0's form with 1,500,000 tokens: 32 (200,704 numbers) 30.25. k terms at random, no refit: 16 (90,112 numbers, seed 0) 16.00."), bl.curve_text({"curve": curve})
    assert raised(lambda: bl.curve_text({"name": "P0"}), KeyError), "v7's beat file must carry the curve"
    assert bl.beat_text({"name": "P0", "dev": 27.1, "N": 8537341, "check_gain": 11.12}) == ("The patch to beat is P0: 27.1 on dev with 8,537,341 "
                                                                                              "numbers, +11.12 points over S on check. A higher score counts, and so does the same score with fewer numbers.")
    assert bl.beat_text({"name": "R", "dev": 20.0, "N": 995328, "check_gain": None, "context": "The test is at 1,000,000."}).startswith(
        "The test is at 1,000,000. The patch to beat is R: 20.0 on dev with 995,328 numbers. ")
    for attribution, folder in ((False, False), (True, True)):
        ref = bl.tool_reference(REPO / bl.LIBRARY, attribution, folder)
        listed = re.findall(r"^- (\w+)\(", ref, re.M)
        want = [n for n in lib.__all__ if callable(getattr(lib, n)) and not isinstance(getattr(lib, n), type(lib))]
        want = [n for n in want if (attribution or n != "attribution") and (folder or n != "top_contexts")]
        assert listed == want and all(not line.endswith(": ") for line in ref.splitlines()[1:]), (listed, want)
    meter = {"seconds": 1240.4, "checks": 1, "dollars": 3.1, "turns": 41, "wall_s": 0.0}
    limits = {"seconds": 7200.0, "checks": 3, "dollars": 25.0, "turns": 250}
    line = bs.budget_line(meter, limits)
    assert line == "[budget: seconds 1,240/7,200; check 1/3; $3.10/25; turn 41/250]", line


def ladder_rule() -> None:
    """SPEC 5.4: a number moves only when it beats the last shown by eta, and it lands on eta's grid."""
    assert bs.ladder(50.7, None, 2.0) == 50.0 and bs.ladder(51.1, None, 2.0) == 52.0
    assert bs.ladder(51.9, 50.0, 2.0) == 50.0, "under best + eta holds the last number"
    assert bs.ladder(47.0, 50.0, 2.0) == 50.0, "a worse read holds the last number"
    assert bs.ladder(52.0, 50.0, 2.0) == 52.0 and bs.ladder(56.9, 50.0, 2.0) == 56.0
    assert bs.rounded_tasks({"a": 12.4, "b": 13.0, "c": 99.0}) == {"a": 10, "b": 15, "c": 100}


def prices() -> None:
    assert bs.prices()["claude-opus-5-5"] == {"input": 4.0, "output": 20.0, "cache_write": 8.0, "cache_read": 0.2}
    assert run_config(run="m", attempt=1, out="o", private="p", outbox="b", config_path="c", goal={}, cap=1, core=CORE, backend="script",
                      dev="d", start_patch="s", check={}, kernel={}, python=[], env={})["model"] == spec_model_id(), "--model defaults to SPEC 9.4's id"
    cfg = make("unpriced", [{"text": ""}, {"text": ""}], model="unpriced-id")
    done = subprocess.run(loop_argv(cfg), cwd=REPO, env=cfg["env"], capture_output=True, text=True)
    assert done.returncode not in (0, bl.EXIT_RESUMABLE) and "no row in analyze.py PRICES" in done.stderr and not turn_files(cfg), "a model with no price must stop before any request"


def spec_model_id() -> str:
    spec = (REPO / "studies" / "bytegraft" / "SPEC.md").read_text()
    return re.search(r"^### 9\.4 Editor\s+Model id `([^`]+)`", spec, re.M).group(1)


def full_run() -> None:
    steps = [{"python": "x = 41"}, {"python": "x + 1"},
             {"python": "# hyp: h1\n" + patch_cell("p1", 10)},
             {"check": "p1"},
             {"commit": {"patch": "p1", "forecast": 3.0, "evidence": "ten table entries set"}},
             {"python": patch_cell("p2", 30)},
             {"commit": {"patch": "p2", "forecast": 5.0, "evidence": "thirty table entries set"}},
             {"python": "import infra.pg.bytegraft_lib as L\nprint(json_dump := score_dev(L.core.models.Patch.read(cfg['outbox'] + '/p2'))['totals']['C'])"},
             {"python": "load_patch(core.models.Patch.read(cfg['outbox'] + '/p2'))\nprint(bool((work_model().lm_head.weight == model('S').lm_head.weight).all()))"},
             {"reset": True},
             {"python": "print(bool((work_model().lm_head.weight == model('S').lm_head.weight).all()))"},
             {"text": "I stopped by mistake"}, {"python": "1 + 1"},
             {"text": "going to stop"}, {"text": "Final notes: table entries work."}]
    cfg = make("full_run", steps, price_script=True)       # the meter and the usage log, priced as an API run's
    assert run(cfg) == 0
    out = Path(cfg["out"])
    res = load(cfg, "result.json")
    assert res["patch"] == "commits/2" and res["reason"] == "editor_finished", res
    assert outputs(cfg)[1] == "42", outputs(cfg)[1]
    kernel_dev = float(outputs(cfg)[7].split()[-1])
    assert abs(kernel_dev - res["dev"]["C"]) < 1e-9, "the kernel's read and the fresh-process read of one patch differ"
    assert outputs(cfg)[-1] == "2" and outputs(cfg)[8] == "False" and outputs(cfg)[10] == "True", outputs(cfg)[8:11]

    s = fc.state_of(fc.load("stage1_1b"))
    want = fc.state_root(fc.apply(s, fc.Patch.read(out / "commits" / "2")))
    assert res["state_root"] == want, "state root of the commit differs from one computed here"
    assert res["dev"]["C"] > replies(cfg)[1]["dev"]["C"], "a larger patch of positive entries must score higher"

    turns = turn_files(cfg)
    assert len(turns) == len(steps) and all(t["goal_sha256"] == bl.GOAL_SHA256[2] for t in turns)
    assert any(b["type"] == "thinking" and b["thinking"] for b in turns[0]["response"]["content"]), "thinking not recorded"
    assert all("[budget: seconds" in json.dumps(t["new_messages"]) for t in turns), "a turn went out with no budget line"
    for file in ("calls.jsonl", "cells.jsonl", "manifest.jsonl", "commits.jsonl"):
        assert rows(cfg, file) and all(r["goal_sha256"] == bl.GOAL_SHA256[2] for r in rows(cfg, file)), file
    calls = rows(cfg, "calls.jsonl")
    assert [r["event"] for r in calls[:2]] == ["intent", "result"] and calls[0]["args"]["code"] == "x = 41"
    import pandas as pd
    cells = pd.read_parquet(out / "cells.parquet")
    assert len(cells) == 9 and cells["hypothesis"].dropna().tolist() == ["h1"], cells
    assert set(cells.columns) >= {"cell", "seconds", "cpu_util", "gpu_util", "kind", "hypothesis", "outcome", "calls_backward"}
    assert pd.read_parquet(out / "commits" / "2" / "items.parquet").shape[0] == 60
    assert (out / "notes" / "final.md").read_text() == "Final notes: table entries work."
    assert "scripted top neurons" in (out / "conversations" / "1.json").read_text()
    first = json.loads((out / "conversations" / "1.json").read_text())["text"]
    assert "A suggested first angle, yours to drop after your first read: none; choose your own after your first read.\n" in first and "{angle}" not in first

    check_row = next(r for r in rows(cfg, "manifest.jsonl") if r["kind"] == "check")
    assert check_row["break_rate"] == load(cfg, "check/1/totals.json")["break_rate"] and 0 <= check_row["break_rate"] <= 1
    assert "break_rate" not in replies(cfg)[0], "the break rate is recorded, not shown to the editor"
    assert (out / "S_check" / "items.parquet").exists() and (out / "S_dev" / "items.parquet").exists()
    c1, c2 = [r for r in rows(cfg, "manifest.jsonl") if r["kind"] == "commit"]
    assert c1["tool_use"]["counts"] == {"dev_items": 1, "save_patch": 1, "sparse_patch": 1}, c1["tool_use"]
    assert c2["tool_use"]["counts"] == {"dev_items": 2, "save_patch": 2, "sparse_patch": 2}, "counts are of every call before the commit"
    assert c2["tool_use"]["support_neurons"] == 0 and c2["tool_use"]["read_share"]["any"] is None and c2["reasons"] == []
    assert c1["super_weights"] == c2["super_weights"] == 0, "a head-only patch holds none of S's largest body entries"
    s_dev = pd.read_parquet(out / "S_dev" / "items.parquet")
    p2 = pd.read_parquet(out / "commits" / "2" / "items.parquet").set_index("id").reindex(s_dev["id"])
    assert c2["break_dev"] == float((s_dev["correct"].values & ~p2["correct"].values).mean())
    assert 0 < c1["wall_s"] < c2["wall_s"] and c2["dollars_cum"] >= c1["dollars_cum"]
    tools = read_jsonl(Path(cfg["kernel"]["capture_dir"]) / "tool_use.jsonl")
    assert [t["fn"] for t in tools][:3] == ["dev_items", "sparse_patch", "save_patch"] and tools[1]["args_summary"]["entries"] == "dict of 1"

    usage = rows(cfg, f"explain/responses/{cfg['run']}.usage.jsonl")
    meter = load(cfg, "meter.json")
    cell_s = sum(c["seconds"] for c in rows(cfg, "cells.jsonl"))
    commit_s = sum(r["seconds"] for r in rows(cfg, "manifest.jsonl") if r["kind"] == "commit")
    assert commit_s > 0 and abs(meter["seconds"] - cell_s - commit_s) < 1e-6, "seconds are cells plus commits"
    assert meter["checks"] == 1 and meter["commits"] == 2 and meter["turns"] == len(steps)

    assert len(usage) == len(steps) and {"prompt_tokens", "completion_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"} <= set(usage[0])
    done = subprocess.run([sys.executable, "infra/operations/anthropic-direct/analyze.py", "usage", "--explain", str(out / "explain"),
                           "--batches", cfg["run"]], cwd=REPO, capture_output=True, text=True, check=True)
    dollars = json.loads(done.stdout)["dollars"]
    assert abs(dollars - load(cfg, "meter.json")["dollars"]) < 1e-9, (dollars, load(cfg, "meter.json")["dollars"])
    assert "BYTEGRAFT editor full_run" in (out / "spend_row.md").read_text()
    assert load(cfg, "status.json")["status"] == "finished"


def helpers() -> None:
    """Every helper runs on the fake, and each one's failing input raises."""
    cell = r"""
import numpy as np, torch
def raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    return False

p = sparse_patch({"lm_head.weight": ([1, 2, 3], [1.0, 2.0, 3.0]), "model.layers.0.mlp.down_proj.weight": ([5, 6], [0.5, 0.5])})
lr = core.models.Patch(ops=[{"op": "lowrank", "tensor": "lm_head.weight", "U": "u", "V": "v"}],
                       arrays={"u": np.ones((520, 2), np.float32), "v": np.ones((8, 2), np.float32)})
items = dev_items()[:4]
r = rank_delta("norm", 3); assert len(r) == 3 and r[0]["score"] >= r[1]["score"]
assert len(rank_delta("grad", 3, items=items)) == 3 and len(rank_delta("random", 3)) == 3 and len(rank_delta("svd", 3)) == 3
assert raises(lambda: rank_delta("nope", 3), ValueError)

record = fit({"lm_head.weight": [0, 1, 2]}, {"steps": 2})
assert record["data_ids"] and record["patch"].size() == 3
reset()
assert size(p)["N"] == 5 and size(p)["changed_entries"] == 5 and len(size(p)["tensors_touched"]) == 2 and size(p)["neurons_touched"] == 2
assert size(lr)["N"] == (520 + 8) * 2

g = gains([0])
assert g.size() == 16, g.size()
assert isinstance(gains([0], method="fit", fit_cfg={"steps": 1}), dict)
reset()
assert raises(lambda: gains([0], method="nope"), ValueError)

w = state("S")["model.layers.0.mlp.down_proj.weight"]
keys = torch.randn(64, 16)
targets = keys @ (w + 0.3).T
fix = solve("model.layers.0.mlp.down_proj.weight", [0, 1, 2], keys, targets, ridge=0.01)
assert fix.size() == 8 * 3
new = core.models.apply(state("S"), fix)["model.layers.0.mlp.down_proj.weight"]
assert (keys @ new.T - targets).norm() < (keys @ w.T - targets).norm()
assert raises(lambda: solve("model.layers.0.mlp.down_proj.weight", [0], keys[:, :4], targets), ValueError)
assert raises(lambda: solve("model.layers.0.mlp.down_proj.weight", [0], keys, targets, ridge=0.0), ValueError)

c = contrast(items[:2], items[2:4], "model.layers.0", k=3)
assert len(c["neurons"]) == 3 and raises(lambda: contrast(items[:1], items[1:2], "model.layers.0"), ValueError)
d = disagree(items[:1])
assert d[0]["positions"][0]["S"]["entropy"] >= 0
assert len(capture(items[:2], ["model.layers.0"])["model.layers.0"]) == 2
assert raises(lambda: capture(items, ["no.such.module"]), KeyError)

totals = score_dev(p)["totals"]
assert set(score_many({"a": p, "b": p}, items)) == {"a", "b"} and raises(lambda: score_many({}), ValueError)
t = trace(items[0], p)
assert set(t) == {"S", "patch", "layer_gap"} and len(t["layer_gap"]) == 2
a = ablate(p, items=items)
assert set(a) == {"full", "0", "1"} and raises(lambda: ablate(p, {"x": [9]}), ValueError)
assert guard_proxy(p)["totals"]["C"] >= 0

small, log = prune(p, "ddmin", items=items, tol=100.0)
assert log["kept"] == 1 and small.size() == 1, log
hit = sparse_patch({"lm_head.weight": (sorted({core.score.table_index(x["id"]) for x in items}), [9.0] * len(items))})
kept, log = prune(hit, "ddmin", items=items, tol=0.0, max_tests=30)
assert score_dev(kept, items)["totals"]["C"] >= score_dev(hit, items)["totals"]["C"], log
small, log = prune(p, "gates", items=items, steps=3, penalty=1.0, lr=0.5)
assert log["atoms"] == 5 and log["open_gates"][-1] < log["open_gates"][0], log
small, log = prune(lr, "gates", items=items, steps=2)
assert log["atoms"] == 2
assert raises(lambda: prune(p, "nope", items=items), ValueError)
assert raises(lambda: prune(core.models.Patch(ops=[], arrays={}), "ddmin", items=items), ValueError)

m = meters(p)
assert set(m) == {"realized", "variance_ratio", "kl_to_s_bits", "off_language"} and len(m["variance_ratio"]) == 2 and m["kl_to_s_bits"] >= 0
i = meters(core.models.Patch(ops=[], arrays={}))
assert abs(i["kl_to_s_bits"]) < 1e-6 and all(abs(v - 1) < 1e-6 for v in i["variance_ratio"].values()), i

assert len(gen_items("char0", ["word1", "xkcdq", "dev0"])) == 3
assert len(gen_items("word0", ["dev s0"])) == 1
assert raises(lambda: gen_items("char0", ["unseen"]), ValueError) and raises(lambda: gen_items("nope", ["word1"]), ValueError)
assert raises(lambda: sparse_patch({"lm_head.weight": ([1], [1.0, 2.0])}), ValueError)
assert raises(lambda: save_patch(p, "same") and save_patch(p, "same"), FileExistsError)
print("helpers ok")
"""
    cfg = make("helpers", [{"python": cell}, {"text": ""}, {"text": ""}])
    assert run(cfg) == 0
    assert outputs(cfg)[0].endswith("helpers ok"), outputs(cfg)[0]


def reasons() -> None:
    """write_neuron's rows reach the commit that holds the neuron, with the tool-use counts and read shares; the angle reaches the
    goal text."""
    cell = r"""
row = write_neuron(0, 3, gate_row="F", reason="harness: F's gate row of neuron 3")
try:
    write_neuron(0, 4, gate_row="F")
except ValueError:
    print("refused")
r = copy_effect(0, [3], bytegraft_lib.dev_items()[:2])
save_patch(work_patch(), "pn")
print(r["gained"], r["lost"], row["neuron"])
"""
    steps = [{"python": cell}, {"commit": {"patch": "pn", "forecast": 0.0, "evidence": "neuron 3's gate row from F"}}, {"text": ""}, {"text": ""}]
    cfg = make("reasons", steps, angle="late")
    assert run(cfg) == 0
    assert outputs(cfg)[0] == "refused\n0 0 3", outputs(cfg)[0]
    commit = next(r for r in rows(cfg, "manifest.jsonl") if r["kind"] == "commit")
    assert [x["reason"] for x in commit["reasons"]] == ["harness: F's gate row of neuron 3"] and commit["reasons"][0]["neuron"] == 3
    assert commit["unexplained"] == {"count": 0, "neurons": []} and commit["changed_outside_neurons"] == [], "work_patch commits the written neuron alone, with its reason"
    # a call through `bytegraft_lib.<fn>` is recorded, and the library's calls inside copy_effect, work_patch and save_patch are not (review C5)
    assert commit["tool_use"]["counts"] == {"copy_effect": 1, "dev_items": 1, "save_patch": 1, "work_patch": 1, "write_neuron": 2}, commit["tool_use"]
    assert commit["tool_use"]["support_neurons"] == 1 and commit["tool_use"]["read_share"]["copy_effect"] == 1.0 and commit["tool_use"]["read_share"]["top_contexts"] == 0.0
    logged = read_jsonl(Path(cfg["kernel"]["capture_dir"]) / "patch_reasons.jsonl")
    assert len(logged) == 1, "a refused write leaves no row"
    first = json.loads((Path(cfg["out"]) / "conversations" / "1.json").read_text())["text"]
    assert f"yours to drop after your first read: {bl.ANGLES['late']}.\n" in first
    assert raised(lambda: make("reasons_bad_angle", [], angle="sideways"), ValueError), "an unknown angle is refused"


def r1_run() -> None:
    """The known-answer run R1: goal text v3 with no data folder; F and S read on the run's own `dev` before the first turn; the goal
    text quoting those reads; the pass rule on the same items. A run with no commit fails the rule."""
    items = fc.load_set(make("r1_items", [])["dev"])
    want = {m: fc.score_set(fc.load(key), None, items, fc.decode)[1]["C"] for m, key in (("F", "final_1b"), ("S", "stage1_1b"))}
    assert want["F"] != want["S"], "the fake's F and S must differ for this check to have teeth"
    steps = [{"python": patch_cell("p1", 60)}, {"commit": {"patch": "p1", "forecast": 10.0, "evidence": "every dev entry set"}}, {"text": ""}, {"text": ""}]
    cfg = make("r1_run", steps, goal_version=3, r1=True)
    assert run(cfg) == 0
    rec = load(cfg, "r1_dev.json")
    assert (rec["C_F_dev"], rec["C_S_dev"], rec["items"]) == (want["F"], want["S"], len(items)), rec
    assert (Path(cfg["out"]) / "F_dev" / "items.parquet").exists() and (Path(cfg["out"]) / "S_dev" / "items.parquet").exists()
    text = load(cfg, "conversations/1.json")["text"]
    assert f"it scores {round(want['F'], 1)} on these tasks, and S scores {round(want['S'], 1)}." in text, text[:400]
    assert "surgeon" not in text and "data folder" not in text and "{angle}" not in text
    assert all(t["goal_sha256"] == bl.GOAL_SHA256[3] for t in turn_files(cfg))
    res = load(cfg, "result.json")
    rule = res["r1_pass"]
    assert rule["commit_dev"] == res["dev"]["C"] == 100.0 and rule["C_F_dev"] == want["F"] and rule["pass"] is True, rule
    none = make("r1_none", [{"text": ""}, {"text": ""}], goal_version=3, r1=True)
    assert run(none) == 0
    assert load(none, "result.json")["r1_pass"]["pass"] is False and load(none, "result.json")["r1_pass"]["commit_dev"] is None
    bad = make("r1_start", [{"text": ""}], goal_version=3, r1=True, start_entries=[1, 2])
    done = subprocess.run(loop_argv(bad), cwd=REPO, env=bad["env"], capture_output=True, text=True)
    assert done.returncode not in (0, bl.EXIT_RESUMABLE) and "R1 starts from the empty patch" in done.stderr, done.stderr[-500:]


def v4_run() -> None:
    """Goal text v4 as the editor reads it: the tool reference in the text; with --dev-bases (r1) the dev rows of S and F in the kernel's
    inputs and named in the text; the folder sentences only with a folder; without --dev-bases the score_dev sentence."""
    steps = [{"python": "import pandas as pd, pathlib\nprint(len(pd.read_parquet(pathlib.Path(cfg['dev']).parent / 'dev_rows_F.parquet')))"},
             {"text": ""}, {"text": ""}]
    cfg = make("v4_run", steps, goal_version=4, r1=True)
    assert run(cfg) == 0 and outputs(cfg)[0] == "60", outputs(cfg)
    text = load(cfg, "conversations/1.json")["text"]
    assert "Tool reference, from the library's docstrings" in text and "\n- head_patch(item, layer, heads," in text and "/work/in/dev_rows_S.parquet" in text
    assert "top_contexts(" not in text and "data folder" not in text and "{" + "tools}" not in text and "surgeon" not in text
    assert all(t["goal_sha256"] == bl.GOAL_SHA256[4] for t in turn_files(cfg))
    import pandas as pd
    kernel_rows = pd.read_parquet(Path(cfg["dev"]).parent / "dev_rows_S.parquet")
    assert kernel_rows["id"].tolist() == pd.read_parquet(Path(cfg["out"]) / "S_dev" / "items.parquet")["id"].tolist()
    folder = make("v4_folder", [{"text": ""}, {"text": ""}], goal_version=4, bank_paths="Your data folder, read-only, at /work/bank: ...")
    assert run(folder) == 0
    text = load(folder, "conversations/1.json")["text"]
    assert "first_errors.jsonl" in text and "top_contexts(layer, neuron, model)" in text and "\n- top_contexts(" in text
    assert 'score_dev(state("S"))' in text and "dev_rows_S" not in text, "without --dev-bases the editor reads S and F on dev itself"
    # --dev-rows-from: an earlier run's dev rows are taken only for the same S and the same dev items
    earlier = json.loads(Path(cfg["config"]).read_text())
    s_dev, dev = Path(cfg["out"]) / "S_dev" / "items.parquet", Path(cfg["dev"])
    dev_rows_match(s_dev, dev, earlier, earlier["s_key"])
    bad = pd.read_parquet(s_dev)
    bad.loc[0, "gold"] = b"other"
    bad.to_parquet(WORK / "dev_rows_bad.parquet")
    assert raised(lambda: dev_rows_match(WORK / "dev_rows_bad.parquet", dev, earlier, earlier["s_key"]), ValueError), "other items"
    assert raised(lambda: dev_rows_match(s_dev, dev, {**earlier, "s_override": "/work/in/s_override.safetensors"}, earlier["s_key"]), ValueError)
    with_rows = make("v4_dev_rows", [{"text": ""}, {"text": ""}], goal_version=4, dev_rows=True)
    assert run(with_rows) == 0 and "/work/in/dev_rows_S.parquet" in load(with_rows, "conversations/1.json")["text"]


def reasons_fitted() -> None:
    """Reasons survive a fit (2026-11-10): a unit given its reason by write_reasons and a neuron written with one, both then fitted, are
    explained in the commit, marked as such; a neuron the fit changed with no reason is unexplained; R1's scores read them. Goal text
    v5 names the patch to beat from the run's --beat."""
    cell = r"""
import torch
S_ = state("S"); I, H = S_["model.layers.0.mlp.gate_proj.weight"].shape
write_reasons(neurons=[(0, 3)], reason="harness: a patch on one item moved the margin through neuron 3")
write_neuron(0, 5, down_col="F", reason="harness: F's down column of neuron 5")
sup = {}
for n in (3, 5, 7):
    for t, idx in (("model.layers.0.mlp.gate_proj.weight", n * H + torch.arange(H)), ("model.layers.0.mlp.up_proj.weight", n * H + torch.arange(H)),
                   ("model.layers.0.mlp.down_proj.weight", torch.arange(H) * I + n)):
        sup.setdefault(t, []).append(idx)
rec = fit({t: torch.cat(v) for t, v in sup.items()}, {"steps": 3, "lr": 0.01})
save_patch(work_patch(), "pf")
print("ok")
"""
    steps = [{"python": cell}, {"commit": {"patch": "pf", "forecast": 0.0, "evidence": "harness"}}, {"text": ""}, {"text": ""}]
    cfg = make("reasons_fitted", steps, goal_version=5, beat={"name": "P0", "dev": 27.1, "N": 8537341, "check_gain": 11.12})
    assert run(cfg) == 0 and outputs(cfg)[0].endswith("ok"), outputs(cfg)[0]
    commit = next(r for r in rows(cfg, "manifest.jsonl") if r["kind"] == "commit")
    kept = {r["neuron"]: r.get("kept_as") for r in commit["reasons"]}
    assert kept == {3: "reasoned by the editor, then fitted", 5: "written by the editor, then fitted"}, kept
    assert commit["unexplained"] == {"count": 1, "neurons": [[0, 7]]}, commit["unexplained"]
    from infra.pg import bytegraft_board as W
    r1 = W.r1_reasons(rows(cfg, "manifest.jsonl"), read_jsonl(Path(cfg["kernel"]["capture_dir"]) / "patch_reasons.jsonl"), [[0, 3], [0, 5]])
    assert (r1["standing_commit"]["precision"], r1["standing_commit"]["recall"]) == (1.0, 1.0), r1
    text = load(cfg, "conversations/1.json")["text"]
    assert "The patch to beat is P0: 27.1 on dev with 8,537,341 numbers, +11.12 points over S on check." in text and "write_reasons(" in text
    assert all(t["goal_sha256"] == bl.GOAL_SHA256[5] for t in turn_files(cfg))


def matched_script() -> None:
    """The scripted matched comparison (infra/pg/bytegraft_matched_grad_script.json, `launch_editor.sh matched`) end to end on the fake,
    sized down, for its two neuron arms: whole neurons ranked by rank_delta("grad"), or drawn by rank_delta("random") under a seed, at F's
    values, three fits, one check and one commit, no API; the commit's N is the validator's and at most SIZE, and the seed changes the
    random arm's neurons. The fake has no attention and a fit of its own, so the low-rank arms run in the arms dry run (`test_matched_script`)."""
    script = json.loads((REPO / "infra" / "pg" / "bytegraft_matched_grad_script.json").read_text())
    full = ["SIZE=72", "FITS=400:0,400:0,400:1", "ARM=grad", "SEED=0", "FP32=0", "KINDS=all", "LAYERS=all"]
    assert raised(lambda: fill_script(script, full[:2]), ValueError) and raised(lambda: fill_script(script, full + ["K=3"]), ValueError)
    assert raised(lambda: fill_script(script, full[:5]), ValueError), "KINDS and LAYERS must be given (launch_editor.sh gives all and all)"
    assert 8_537_341 // 6144 == 1389 and 1_000_000 // 6144 == 162, "whole Bolmo neurons under explore_pre_2's commit 3 and under 1,000,000"
    neurons = {}
    for arm, seed in (("grad", 0), ("random", 0), ("random", 1)):
        # sized down for the fake (24 numbers a neuron); fits of 400 tokens, a step or two each
        cfg = make(f"matched_script_{arm}_{seed}", fill_script(script, full[:2] + [f"ARM={arm}", f"SEED={seed}", "FP32=0", "KINDS=all", "LAYERS=all"]),
                   goal_version=4, r1=True)
        assert run(cfg) == 0
        o = outputs(cfg)
        # F differs from S in layer 0's MLP only on this fake, so F's values written into a random layer-1 neuron change nothing until the fit
        head = o[0].split()
        assert head[:3] == [arm, "3", "72"] and int(head[3]) <= 72 and (arm != "grad" or head[3] == "72"), o[0]
        assert o[1].count("'seed'") == 3, o[1]
        res = load(cfg, "result.json")
        committed = json.loads(o[4])
        assert res["commits"] == 1 and json.loads(o[3])["ok"] and committed["ok"], (res, o[3:5])
        assert committed["N"] == res["N"] == int(o[2].split()[-1]) <= 72, (committed, res, o[2])
        written = read_jsonl(Path(cfg["out"]) / "patch_reasons.jsonl")
        assert len(written) == 3 and (Path(cfg["out"]) / "check" / "1" / "items.parquet").exists()
        assert all(f"arm {arm}: rank" in r["reason"] for r in written), written[0]["reason"]
        neurons[arm, seed] = {(r["layer"], r["neuron"]) for r in written}
    assert neurons["random", 0] != neurons["random", 1], neurons


def reads_script() -> None:
    """The reads script (infra/pg/bytegraft_reads_script.json, `launch_editor.sh reads`) through the editor job's script mode on the fake,
    with S's and F's dev rows read first (r1): no check and no commit, the run ends on the editor's two messages with no tool call, the
    result is the start patch, and reads.json reaches out/ with every state read on each dev item S gets wrong and F gets right. The fake's
    two layers make BLOCKS 0-0,1-1, a 2 × 2 table. The known-answer checks (an additive fake reads interaction 0; a fake that needs both
    parts reads a positive cell only there) are in the arms dry run (`test_reads_script`), on a fake with attention in 16 layers."""
    import pandas as pd
    script = json.loads((REPO / "infra" / "pg" / "bytegraft_reads_script.json").read_text())
    assert raised(lambda: fill_script(script, []), ValueError), "BLOCKS must be given"
    cfg = make("reads_script", fill_script(script, ["BLOCKS=0-0,1-1"]), goal_version=4, r1=True)
    assert run(cfg) == 0
    res, meter = load(cfg, "result.json"), load(cfg, "meter.json")
    assert res["commits"] == 0 and res["patch"] == "start" and res["reason"] == "editor_finished" and meter["checks"] == 0, (res, meter)
    assert [r["tool"] for r in results(cfg)] == ["python", "python"] and all(r["ok"] for r in results(cfg)), outputs(cfg)
    rows = {n: pd.read_parquet(Path(cfg["dev"]).parent / f"dev_rows_{n}.parquet") for n in ("S", "F")}
    want = sorted(rows["S"]["id"][~rows["S"]["correct"].values & rows["F"]["correct"].values])
    out = load(cfg, "reads.json")
    assert sorted(x["id"] for x in out["items"]) == want and want, (len(out["items"]), len(want))
    assert out["checks"]["identity_max_abs"] == 0.0 and len(out["states"]) == 1 + 30 + 2 + 2 + 4 and len(out["interaction"]) == 2
    assert all(len(v["logodds"]) == len(want) for v in out["states"].values()) and "reads.json written" in outputs(cfg)[1]


def lowrank_commit() -> None:
    """A rank-1 write through the editor job on the fake (2026-11-10): write_lowrank on a body weight with a reason, work_patch, one commit.
    The scorer accepts the term's reason row, the commit's N is m + n, the term is explained by its row, and its tensor's neurons are not
    listed as unexplained (they are read without the term); a term loaded back from the committed patch stays one lowrank op. Then a term
    that starts at zero change, as LoRA's do (`write_lowrank_init`: u = 0, v drawn): the state stays S, and the term is kept as one lowrank
    op of m + n through work_patch, save_patch, check and commit, with its reason row. Goal text v6 names the tools and the cost."""
    cell = r"""
import torch
t = "model.layers.0.mlp.gate_proj.weight"
m, n = state("S")[t].shape
g = torch.Generator().manual_seed(0)
write_lowrank(t, torch.randn(m, generator=g), torch.randn(n, generator=g), reason="harness: one rank-1 term on gate_proj")
P = work_patch()
save_patch(P, "lr1")
load_patch(P)
print(size(P)["N"], m + n, [op["op"] for op in P.ops], size(work_patch())["N"])
"""
    zero = r"""
reset()
t0 = "model.layers.1.mlp.up_proj.weight"
write_lowrank_init(t0, "harness: a term that starts at zero change, for fit_terms")
P0 = work_patch()
save_patch(P0, "lr0")
m0, n0 = state("S")[t0].shape
U0, V0 = P0.arrays[P0.ops[0]["U"]], P0.arrays[P0.ops[0]["V"]]
print(size(P0)["N"], m0 + n0, [op["op"] for op in P0.ops], float(abs(U0).sum()), bool(abs(V0).min() > 0),
      bool(torch.equal(core.models.apply(state("S"), P0)[t0], state("S")[t0].float())))
"""
    steps = [{"python": cell}, {"commit": {"patch": "lr1", "forecast": 0.0, "evidence": "harness: a rank-1 term"}},
             {"python": zero}, {"check": "lr0"}, {"commit": {"patch": "lr0", "forecast": 0.0, "evidence": "harness: a term at zero change"}},
             {"text": ""}, {"text": ""}]
    cfg = make("lowrank_commit", steps, goal_version=6, beat={"name": "P0", "dev": 27.1, "N": 8537341, "check_gain": 11.12})
    assert run(cfg) == 0
    o = outputs(cfg)
    assert o[0].split()[:2] == ["24", "24"] and "['lowrank']" in o[0] and o[0].split()[-1] == "24", o[0]
    commit, zero_commit = [r for r in rows(cfg, "manifest.jsonl") if r["kind"] == "commit"]
    assert commit["N"] == 24 and commit["lowrank_unexplained"] == {"count": 0, "terms": []} and len(commit["lowrank_reasons"]) == 1, commit
    assert commit["unexplained"] == {"count": 0, "neurons": []} and commit["changed_outside_neurons"] == [], commit
    assert o[2].splitlines()[-1].split() == ["24", "24", "['lowrank']", "0.0", "True", "True"] and json.loads(o[3])["ok"], o[2:4]
    assert zero_commit["N"] == 24 and zero_commit["lowrank_unexplained"] == {"count": 0, "terms": []} and [
        (r["tensor"], r["term_in_commit"], r["reason"]) for r in zero_commit["lowrank_reasons"]] == [
        ("model.layers.1.mlp.up_proj.weight", 0, "harness: a term that starts at zero change, for fit_terms")], zero_commit
    text = load(cfg, "conversations/1.json")["text"]
    assert "write_lowrank(" in text and "write_lowrank_init(" in text and all(t["goal_sha256"] == bl.GOAL_SHA256[6] for t in turn_files(cfg))


def v7_run() -> None:
    """Goal text v7 through the editor job on the fake (2026-11-10): the start patch is one rank-1 term on layer 0's gate_proj, which the fake's
    forward reads; the kernel holds it as a term (work_patch gives one lowrank op of m + n); term_effect's "with" and "without" equal the
    working state and S (the patch without its only term) loaded whole and read on S's parse (review N2: a term of u = 0 would read 0 for a
    wrong removal too), and the term moves the log-odds; term_reads reads v·x at every row; both logged in tool_use.jsonl; the goal text holds
    the term tools, the beat file's patch, its curve and the costs of a call that would burn the allotment, under v7's hash. No commit, so
    the result is the start patch."""
    beat = {"name": "the top 32 refitted (scripted run components_1)", "dev": 30.1, "N": 200704, "check_gain": 14.5,
            "curve": {"run": "components_1", "items": 480, "subset_seed": 20261105, "per_task": 40, "S": 15.0, "P0": 35.21, "refit_tokens": 1500000,
                      "points": [{"kind": "top", "k": 4, "seed": None, "refit": False, "N": 20480, "C": 18.5}]}}
    cell = r"""
t = "model.layers.0.mlp.gate_proj.weight"
m, n = state("S")[t].shape
x = dev_items()[0]
e = term_effect(t, x)
r = term_reads(t, [x], top=2)
N = size(work_patch())["N"]
d = bytegraft_lib._deciding(x)
ids, mask, _ = bytegraft_lib._decide(model("S"), x, d["deciding_offset"])
read = lambda: bytegraft_lib._gold_logodds(bytegraft_lib._forward(work_model(), ids, mask, ids.shape[1] - d["deciding_offset"])[ids.shape[1] - 1], d["class"])
whole_with = read()
load_patch(core.models.Patch([], {}))
whole_without = read()
print(N, m + n, e["with"] == whole_with, e["without"] == whole_without, abs(e["change"]) > 1e-3, len(r["items"][0]["work"]) > 0, r["term"])
"""
    steps = [{"python": cell}, {"text": ""}, {"text": ""}]
    cfg = make("v7_run", steps, goal_version=7, beat=beat)
    start = Path(cfg["start_patch"])
    fc.Patch([{"op": "lowrank", "tensor": "model.layers.0.mlp.gate_proj.weight", "U": "u0", "V": "v0"}],
             {"u0": np.full((fc.I, 1), 0.5, np.float32), "v0": np.ones((fc.H, 1), np.float32)}).write(start)
    assert run(cfg) == 0, (Path(cfg["out"]) / "kernel.stderr.log").read_text()[-2000:]
    o = outputs(cfg)[0].split()
    assert o == [str(fc.I + fc.H)] * 2 + ["True"] * 4 + ["0"], outputs(cfg)[0]
    used = {r["fn"] for r in read_jsonl(Path(cfg["out"]) / "tool_use.jsonl")}
    assert {"term_effect", "term_reads"} <= used, used
    text = load(cfg, "conversations/1.json")["text"]
    assert "term_effect(tensor, item)" in text and "The patch to beat is the top 32 refitted (scripted run components_1): 30.1 on dev with 200,704" in text
    assert "P0 35.21. Top k with no refit: 4 (20,480 numbers) 18.50. Your fits" in text and "- term_reads(" in text and all(t["goal_sha256"] == bl.GOAL_SHA256[7] for t in turn_files(cfg))
    assert re.search(r"^- ablate\(.*\[cost on this run: default groups, one per op of the start patch \(1\), are 2 reads of all of dev, about 240 s\]", text, re.M) is None \
        and re.search(r"^- prune\(.*\[cost on this run: ddmin's defaults are up to 41 reads of 400 dev items, about 4,920 s\]$", text, re.M) \
        and re.search(r"^- fit_terms\(.*\[cost on this run: its default is 5,000,000 tokens, about 900 s\]$", text, re.M), \
        "the tool reference states the cost of each call whose defaults pass 600 s here (ablate on one op, 240 s, does not)"
    res = load(cfg, "result.json")
    assert res["commits"] == 0 and res["patch"] == "start", res


def script_unbilled() -> None:
    """A run on the script backend makes no API call, so it prices nothing (2026-11-10: every scripted run had metered $0.008 to $0.018 for
    key 1 from its stand-in replies): the meter ends at exactly $0 with its turns counted, no usage log is written for analyze.py to price,
    and spend_row.md says script backend, no API call. The registered failing input: with price_script set (the harness's meter tests)
    the same replies price above 0 and write the usage log."""
    steps = [{"python": "print(1)"}, {"text": "done"}, {"text": ""}]
    cfg = make("script_unbilled", steps)
    assert run(cfg) == 0
    meter, out = load(cfg, "meter.json"), Path(cfg["out"])
    assert meter["dollars"] == 0.0 and meter["turns"] == 3 and not (out / "explain" / "responses").exists(), meter
    assert "script backend, no API call" in (out / "spend_row.md").read_text() and "| key" not in (out / "spend_row.md").read_text()
    priced = make("script_priced", steps, price_script=True)
    assert run(priced) == 0 and load(priced, "meter.json")["dollars"] > 0 and (Path(priced["out"]) / "explain" / "responses").exists()


def script_step_failed() -> None:
    """A scripted run stops at its first step that fails and exits 1, naming the step in result.json and status.json (components_3,
    2026-11-10: every step failed and the run exited 0). A cell that raises, then a check of a patch the outbox lacks; each later step
    never runs. The registered passing input: the same raising cell marked "may_fail" runs on to the end and exits 0."""
    for name, steps, tool, says in (
            ("script_cell_raises", [{"python": "x = 1"}, {"python": "raise ValueError('planted failure')"}, {"python": "print(x)"},
                                    {"text": ""}, {"text": ""}], "python", "planted failure"),
            ("script_check_refused", [{"python": "x = 1"}, {"check": "absent"}, {"python": "print(x)"}, {"text": ""}, {"text": ""}],
             "check", '"error": "missing"')):
        cfg = make(name, steps)
        assert run(cfg) == bl.EXIT_SCRIPT_FAILED == 1, name
        res, status = load(cfg, "result.json"), load(cfg, "status.json")
        assert res["reason"] == "script_step_failed" and res["failed_step"]["step"] == 2 and res["failed_step"]["seq"] == 2 \
            and res["failed_step"]["tool"] == tool and says in res["failed_step"]["output"], res
        assert status["status"] == "failed" and len(results(cfg)) == 2 and res["patch"] == "start", (status, results(cfg))
    marked = make("script_may_fail", [{"python": "x = 1"}, {"python": "raise ValueError('expected')", "may_fail": "the test raises"},
                                      {"python": "print(x)"}, {"text": ""}, {"text": ""}])
    assert run(marked) == 0 and outputs(marked)[2] == "1" and "failed_step" not in load(marked, "result.json")


def s_check_rows() -> None:
    """An earlier run's S rows on `check` stand in for that read when S and the items match; other items or another S raise."""
    first = make("s_check_first", [{"python": patch_cell("p1", 10)}, {"check": "p1"}, {"text": ""}, {"text": ""}])
    assert run(first) == 0
    import pandas as pd
    rows = pd.read_parquet(Path(first["out"]) / "S_check" / "items.parquet")
    rows["correct"] = ~rows["correct"]                    # marked, so the second run's base rows show where they came from
    marked = WORK / "s_check_marked.parquet"
    rows.to_parquet(marked)
    given = {"rows": str(marked), "config": first["config"]}
    second = make("s_check_second", [{"python": patch_cell("p1", 10)}, {"check": "p1"}, {"text": ""}, {"text": ""}], s_check_rows=given)
    assert run(second) == 0
    base = pd.read_parquet(Path(second["out"]) / "S_check" / "items.parquet")
    assert base["correct"].tolist() == rows["correct"].tolist(), "the given rows are the run's S rows on check, not a new read"
    bad = rows.copy()
    bad.loc[0, "gold"] = b"other"
    bad.to_parquet(WORK / "s_check_bad.parquet")
    other_s = WORK / "s_check_other_s.json"
    other_s.write_text(json.dumps({**json.loads(Path(first["config"]).read_text()), "s_override": "/work/in/s_override.safetensors"}))
    for tag, g, why in (("items", {"rows": str(WORK / "s_check_bad.parquet"), "config": first["config"]}, "other check items"),
                        ("s", {"rows": str(marked), "config": str(other_s)}, "S differs")):
        cfg = make(f"s_check_refused_{tag}", [{"text": ""}], s_check_rows=g)
        done = subprocess.run(loop_argv(cfg), cwd=REPO, env=cfg["env"], capture_output=True, text=True)
        assert done.returncode not in (0, bl.EXIT_RESUMABLE) and why in done.stderr and not turn_files(cfg), (tag, done.stderr[-400:])


def raised(fn, kind) -> bool:
    try:
        fn()
    except kind:
        return True
    return False


def check_over_limit() -> None:
    dense = 'save_patch(sparse_patch({"lm_head.weight": (list(range(4160)), [5.0] * 4160)}), "p2")'
    steps = [{"python": patch_cell("p1", 20)}, {"check": "p1"}, {"check": "p1"}, {"python": dense}, {"check": "p2"},
             {"check": "p2", "may_fail": "the fourth check is over the limit"}, {"text": ""}, {"text": ""}]
    cfg = make("check_over_limit", steps, cap=5000)
    assert run(cfg) == 0
    r = replies(cfg)
    assert [x["ok"] for x in r] == [True, True, True, False] and r[3]["error"] == "check_limit", r
    assert r[0]["checks_left"] == 2 and load(cfg, "meter.json")["checks"] == 3
    assert all(v % bs.TASK_ROUND == 0 for x in r[:3] for v in x["totals"]["tasks"].values()), r
    assert all(x["totals"]["C"] % cfg["eta"] == 0 for x in r[:3]), "the shown total is not on the Ladder's grid"
    assert r[1]["totals"]["C"] == r[0]["totals"]["C"], "the Ladder moved with no new best"
    assert r[2]["totals"]["C"] > r[1]["totals"]["C"], "the Ladder did not move on a better patch"
    exact = load(cfg, "check/1/totals.json")["totals"]["C"]
    assert exact != r[0]["totals"]["C"] or exact % 2 == 0
    text = json.dumps(r)
    assert "chk" not in text, "item-level check data reached the editor"
    box = [p for d in (cfg["outbox"], cfg["kernel"]["capture_dir"]) for p in Path(d).rglob("*") if p.is_file()]
    assert not any(b"chk0" in p.read_bytes() for p in box), "a check word reached the kernel's disk"
    assert (Path(cfg["out"]) / "check" / "1" / "items.parquet").exists()
    assert not Path(cfg["check"]["file"]).exists(), "the check file must go once it is in the scorer's memory"


BAD_PATCHES = r"""
import json, numpy as np, os, pathlib, shutil
from safetensors.numpy import save_file
def write(name, ops, arrays):
    d = pathlib.Path(cfg["outbox"]) / name
    d.mkdir()
    (d / "patch.json").write_text(json.dumps(ops))
    save_file(arrays, str(d / "patch.safetensors"))
ok_arrays = {"i": np.array([1, 2], np.int64), "v": np.array([1.0, 2.0], np.float32)}
ok_op = {"op": "sparse", "tensor": "lm_head.weight", "idx": "i", "values": "v"}
write("over_cap", [{**ok_op}], {"i": np.arange(201, dtype=np.int64), "v": np.ones(201, np.float32)})
write("donor", [{**ok_op, "tensor": "lm_head.weight", "from": "donor"}], ok_arrays)
write("shared", [ok_op, {**ok_op}], ok_arrays)
write("numbers", [{**ok_op, "alpha": 0.5}], ok_arrays)
write("short", [ok_op], {"i": np.arange(50, dtype=np.int64), "v": np.ones(1, np.float32)})
write("f64", [ok_op], {"i": ok_arrays["i"], "v": np.array([1.0, 2.0], np.float64)})
write("outside", [{**ok_op, "tensor": "not.a.key"}], ok_arrays)
"""


def commit_over_cap() -> None:
    """SPEC 3.2's failing inputs reach the scorer through the outbox, and the earlier commit keeps standing."""
    names = {"over_cap": "over_cap", "donor": "names_donor", "shared": "shared_key", "numbers": "number_in_json",
             "short": "length_mismatch", "f64": "not_f32", "outside": "unknown_tensor"}
    steps = [{"python": patch_cell("good", 10)}, {"commit": {"patch": "good", "forecast": 1.0, "evidence": "first"}}, {"python": BAD_PATCHES}]
    steps += [{"commit": {"patch": n, "forecast": 1.0, "evidence": "bad"}, "may_fail": "a patch the validator refuses"} for n in names] + [{"text": ""}, {"text": ""}]
    cfg = make("commit_over_cap", steps)
    assert run(cfg) == 0
    r = replies(cfg)[1:]
    assert [x.get("error") for x in r] == list(names.values()), r
    res = load(cfg, "result.json")
    assert res["patch"] == "commits/1" and res["commits"] == 1, res


def commit_symlink() -> None:
    """The outbox path rule. Each hostile shape gets its fixed code, and nothing is read through a link."""
    cell = BAD_PATCHES.split("write(\"over_cap\"")[0] + r"""
write("real", [ok_op], ok_arrays)
box = pathlib.Path(cfg["outbox"])
secret = pathlib.Path(cfg["scratch"]) / "secret"; secret.write_text("[]")
(box / "file_link").mkdir()
(box / "file_link" / "patch.json").symlink_to(secret)
(box / "file_link" / "patch.safetensors").symlink_to(box / "real" / "patch.safetensors")
(box / "dir_link").symlink_to(box / "real")
os.mkfifo((box / "real2").mkdir() or box / "real2" / "patch.json")
(box / "hard").mkdir()
os.link(box / "real" / "patch.json", box / "hard" / "patch.json")
shutil.copy(box / "real" / "patch.safetensors", box / "hard" / "patch.safetensors")
(box / "trunc").mkdir(); shutil.copy(box / "real" / "patch.json", box / "trunc" / "patch.json")
(box / "trunc" / "patch.safetensors").write_bytes((box / "real" / "patch.safetensors").read_bytes()[:-3])
(box / "garbage").mkdir(); shutil.copy(box / "real" / "patch.json", box / "garbage" / "patch.json")
(box / "garbage" / "patch.safetensors").write_bytes(b"\xff" * 64)
(box / "badjson").mkdir(); (box / "badjson" / "patch.json").write_text("{not json")
shutil.copy(box / "real" / "patch.safetensors", box / "badjson" / "patch.safetensors")
(box / "big").mkdir(); shutil.copy(box / "real" / "patch.json", box / "big" / "patch.json")
(box / "big" / "patch.safetensors").write_bytes(b"\0" * ((1 << 20) + 12 * 200 + 1))
"""
    want = {"file_link": "symlink", "dir_link": "symlink", "../real": "bad_path", "/etc": "bad_path", "absent": "missing",
            "real2": "not_regular", "hard": "hardlink", "trunc": "bad_safetensors", "garbage": "bad_safetensors",
            "badjson": "bad_json", "big": "too_large"}
    steps = [{"python": cell}] + [{"commit": {"patch": n, "forecast": 0.0, "evidence": "hostile"}, "may_fail": "a hostile outbox shape"} for n in want] \
        + [{"text": ""}, {"text": ""}]
    cfg = make("commit_symlink", steps)
    assert run(cfg) == 0
    assert results(cfg)[0]["ok"], outputs(cfg)[0]
    r = replies(cfg)
    assert [x.get("error") for x in r] == list(want.values()), r
    assert all(set(x) == {"ok", "error", "detail"} for x in r), "a refusal left the fixed error schema"
    assert load(cfg, "result.json")["patch"] == "start"


def cell_error() -> None:
    """A cell that fails is the editor's to read. The kernel lives on with its variables."""
    raises = "the scenario's failing cell"
    steps = [{"python": "x = 5\nprint('partial')\nraise ValueError('boom')", "may_fail": raises}, {"python": "print(x)"},
             {"python": "import sys\nsys.exit(3)", "may_fail": raises}, {"python": "print(x + 1)"}, {"python": "1 +", "may_fail": raises},
             {"python": "print(x + 2)"}, {"text": ""}, {"text": ""}]
    cfg = make("cell_error", steps)
    assert run(cfg) == 0
    o = outputs(cfg)
    assert "partial" in o[0] and "ValueError: boom" in o[0] and not results(cfg)[0]["ok"], o[0]
    assert o[1] == "5" and "SystemExit" in o[2] and o[3] == "6" and "SyntaxError" in o[4] and o[5] == "7", o
    cells = rows(cfg, "cells.jsonl")
    assert [c["outcome"] for c in cells] == ["error", "ok", "error", "ok", "error", "ok"], cells


def start_patch() -> None:
    """P0 is loaded at the start, reset() leaves it, and with no commit P0 is the result."""
    steps = [{"python": "print(float(work_model().lm_head.weight.detach().reshape(-1)[3]))"}, {"reset": True},
             {"python": "print(float(work_model().lm_head.weight.detach().reshape(-1)[3]) == float(state('S')['lm_head.weight'].reshape(-1)[3]))"},
             {"text": ""}, {"text": ""}]
    cfg = make("start_patch", steps, start_entries=[3, 4])
    assert run(cfg) == 0
    o = outputs(cfg)
    assert o[0] == "7.0" and o[2] == "True", o
    res = load(cfg, "result.json")
    s = fc.state_of(fc.load("stage1_1b"))
    want = fc.state_root(fc.apply(s, fc.Patch.read(cfg["start_patch"])))
    assert res["patch"] == "start" and res["state_root"] == want != fc.state_root(s), res


def history_rules() -> None:
    """A silent cell and an empty reply must leave a history the API accepts. check_history stands in for its 400."""
    cfg = make("history_rules", [{"python": "x = 1"}, {"empty": True}, {"python": "print(x)"}, {"text": ""}, {"text": ""}])
    assert run(cfg) == 0
    assert outputs(cfg)[1] == "1", outputs(cfg)
    for bad in ([{"role": "user", "content": "a"}, {"role": "assistant", "content": []}, {"role": "user", "content": "b"}],
                [{"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "text", "text": "x"}]}],
                [{"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}]}, {"role": "user", "content": "b"}],
                [{"role": "user", "content": "a"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": ""}]}]):
        try:
            bl.check_history(bad)
        except ValueError:
            continue
        raise AssertionError(f"check_history let this pass: {bad}")


def kernel_crash() -> None:
    crash = "the scenario's kernel crash"
    steps = [{"python": "x = 1"}, {"python": "import os\nprint('before')\nos._exit(3)", "may_fail": crash}, {"python": "print('x' in globals())"},
             {"python": "x = 2"}, {"python": "import os\nos.kill(os.getpid(), 9)", "may_fail": crash}, {"python": "print('x' in globals())"},
             {"python": "x = 3\nimport os\nfor fd in range(3, 40):\n    try:\n        os.write(fd, b'not json\\n')\n    except OSError:\n        pass",
              "may_fail": crash},
             {"python": "print('x' in globals())"},
             {"text": ""}, {"text": ""}]
    cfg = make("kernel_crash", steps)
    assert run(cfg) == 0
    o = outputs(cfg)
    assert "before" in o[1] and "exited with code 3" in o[1] and "variables are lost" in o[1], o[1]
    assert o[2] == "False" and o[5] == "False" and "code -9" in o[4], o
    assert "variables are lost" in o[6] and o[7] == "False", "a broken protocol line must restart the kernel"
    cells = rows(cfg, "cells.jsonl")
    assert [c["outcome"] for c in cells[:8]] == ["ok", "crash", "ok", "ok", "crash", "ok", "crash", "ok"], cells
    assert all(c["seconds"] > 0 for c in cells), "a crash went uncharged"


def cell_idle() -> None:
    """No fixed cap (v2.5): a cell with no CPU progress over 3 checks is interrupted, a deaf one killed, and a cell that
    computes for longer than those checks runs to its end."""
    idle = "the scenario's idle cell, stopped"
    steps = [{"python": "x = 1\nimport time\nprint('working', flush=True)\ntime.sleep(100)", "may_fail": idle},
             {"python": "print(x)"},
             {"python": "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nprint('deaf', flush=True)\ntime.sleep(100)", "may_fail": idle},
             {"python": "print('x' in globals())"},
             {"python": "import os, time, pathlib\ns = pathlib.Path(cfg['scratch'])\n(s / 'secret').write_text('SECRET')\n"
                        "c = s / '.cell_output'\nc.unlink()\nc.symlink_to(s / 'secret')\nimport signal\n"
                        "signal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(100)", "may_fail": idle},
             {"python": "import time\nt = time.time()\nwhile time.time() - t < 1.5:\n    pass\nprint('busy done')"},
             {"text": ""}, {"text": ""}]
    cfg = make("cell_idle", steps, health_check_s=0.3, idle_checks=3)
    t0 = time.monotonic()
    assert run(cfg) == 0
    assert time.monotonic() - t0 < 60, "a cell ran past its idle checks"
    o = outputs(cfg)
    assert "working" in o[0] and "KeyboardInterrupt" in o[0] and "Variables are kept" in o[0], o[0]
    assert o[1] == "1", o[1]
    assert "deaf" in o[2] and "did not stop on SIGINT" in o[2] and "variables are lost" in o[2], o[2]
    assert o[3] == "False", o[3]
    assert "SECRET" not in o[4] and "output not read: symlink" in o[4], o[4]
    assert o[5] == "busy done", o[5]
    cells = rows(cfg, "cells.jsonl")
    assert [c["outcome"] for c in cells[:6]] == ["interrupted", "ok", "killed", "ok", "killed", "ok"], cells
    assert 0.9 < cells[0]["seconds"] < 3 and 1.9 < cells[2]["seconds"] and cells[5]["seconds"] >= 1.5, cells
    assert load(cfg, "meter.json")["seconds"] >= sum(c["seconds"] for c in cells) - 1e-6, "time not charged"


def output_cap() -> None:
    steps = [{"python": "print('a' * 50000)\nprint('END')"}, {"python": "import sys\nsys.stderr.write('e' * 25)\nraise ValueError('z' * 30000)",
                                                                  "may_fail": "the scenario's long traceback"},
             {"text": ""}, {"text": ""}]
    cfg = make("output_cap", steps)
    assert run(cfg) == 0
    o = outputs(cfg)
    assert len(o[0]) <= 10_000 and "output cut" in o[0] and o[0].endswith("END"), len(o[0])
    assert len(o[1]) <= 10_000 and "ValueError" in o[1], len(o[1])


def budget_exhausted() -> None:
    out_of_time = "the seconds limit is reached"
    steps = [{"python": patch_cell("p1", 10)}, {"python": "import time\ntime.sleep(20)", "may_fail": out_of_time},
             {"python": "print('must not run')", "may_fail": out_of_time}, {"reset": True, "may_fail": out_of_time},
             {"commit": {"patch": "p1", "forecast": 1.0, "evidence": "the last turns"}},
             {"check": "p1"}, {"text": "last notes"}, {"python": "print('past the end')"}]
    limits = {**make("budget_limits", [])["limits"], "seconds": 3.0}
    cfg = make("budget_exhausted", steps, limits=limits)
    t0 = time.monotonic()
    assert run(cfg) == 0
    assert time.monotonic() - t0 < 40, "the cell was not cut at the seconds left"
    assert load(cfg, "result.json")["reason"] == "budget"
    o = outputs(cfg)
    assert "passed its limit" in o[1], o[1]
    assert json.loads(o[2])["error"] == "budget_exhausted" and json.loads(o[3])["error"] == "budget_exhausted"
    assert json.loads(o[4])["ok"] and json.loads(o[5])["ok"], "a last commit and an open check must work"
    assert "must not run" not in "".join(o) and "past the end" not in "".join(o)
    assert load(cfg, "result.json")["patch"] == "commits/1"
    assert (Path(cfg["out"]) / "notes" / "final.md").read_text() == "last notes"
    assert "no compute" in last_user_text(cfg, 2), "the editor was not told"
    assert len(turn_files(cfg)) == 7, "five turns follow the limit"

    # the window closes after exactly 5 turns even if the editor keeps calling tools
    steps = [{"python": "import time\ntime.sleep(4)", "may_fail": out_of_time}] + [{"python": "print(1)", "may_fail": out_of_time}] * 9
    cfg = make("budget_window", steps, limits=limits)
    assert run(cfg) == 0
    assert len(turn_files(cfg)) == 6 and load(cfg, "result.json")["reason"] == "budget", len(turn_files(cfg))


def other_limits() -> None:
    base = make("limit_base", [])["limits"]
    step = {"python": "1", "may_fail": "no compute once the limit is reached"}
    for name, over in (("turns", {"turns": 2}), ("dollars", {"dollars": 0.0001})):
        cfg = make(f"limit_{name}", [step] * 12, limits={**base, **over}, price_script=True)
        assert run(cfg) == 0
        assert load(cfg, "result.json")["reason"] == "budget", name
        assert any(f"The {name} limit is reached" in json.dumps(t["new_messages"]) for t in turn_files(cfg)), name


def no_commit() -> None:
    cfg = make("no_commit", [{"python": "print(1)"}, {"text": "nothing worked yet"}, {"text": "nothing worked: the table is deep"}])
    assert run(cfg) == 0
    res = load(cfg, "result.json")
    assert res["patch"] == "start" and res["commits"] == 0, res
    assert res["state_root"] == fc.state_root(fc.state_of(fc.load("stage1_1b"))), "the start patch here is empty, so the root is S's"


def refusal() -> None:
    steps = [{"refusal": "reasoning_extraction"}, {"refusal": None}, {"python": patch_cell("p1", 10)},
             {"commit": {"patch": "p1", "forecast": 1.0, "evidence": "ok"}},
             {"refusal": "cyber"}, {"refusal": "cyber"}, {"refusal": "cyber"}, {"python": "print('fourth was not reached')"},
             {"refusal": "bio"}, {"refusal": "bio"}, {"refusal": "bio"}, {"refusal": "bio"}, {"python": "print('past the end')"}]
    cfg = make("refusal", steps, price_script=True)
    assert run(cfg) == 0
    res = load(cfg, "result.json")
    assert res["reason"] == "refusals" and res["patch"] == "commits/1", res
    assert "fourth was not reached" in "".join(outputs(cfg)) and "past the end" not in "".join(outputs(cfg))
    assert [r["n"] for r in rows(cfg, "refusals.jsonl")] == [1, 2, 1, 2, 3, 1, 2, 3, 4]
    turns = turn_files(cfg)
    told = json.dumps(turns[1]["new_messages"])
    assert "declined by a safety classifier" in told and "reasoning_extraction" in told and "1 of 4" in told, told
    assert all(m["role"] == "user" for t in turns[:2] for m in t["new_messages"]), "a refused turn entered the history"
    assert len(rows(cfg, f"explain/responses/{cfg['run']}.usage.jsonl")) == len(turns), "a refused reply lost its usage row"


def cut_reply() -> None:
    steps = [{"cut": True}, {"python": "print('after the cut')"}, {"text": ""}, {"text": ""}]
    cfg = make("cut_reply", steps)
    assert run(cfg) == 0
    assert outputs(cfg) == ["after the cut"], outputs(cfg)
    assert "output token limit" in last_user_text(cfg, 1)


def handoff() -> None:
    big = {"input_tokens": 300_000}
    long_notes = "n" * 25_000
    steps = [{"python": "x = 7"}, {"python": "print(x)", "usage": big}, {"text": "NOTE-ONE: x holds seven."},
             {"python": "print(x + 1)"}, {"python": "print(x + 2)", "usage": big}, {"text": long_notes},
             {"python": "print(x + 3)", "usage": big}, {"python": "print(x + 4)"}, {"python": "print(x + 5)"}, {"python": "print(x + 6)"},
             {"text": ""}, {"text": ""}]
    cfg = make("handoff", steps)
    assert run(cfg) == 0
    out = Path(cfg["out"])
    two = load(cfg, "conversations/2.json")["text"]
    assert "NOTE-ONE: x holds seven." in two and "You are editing the weights" in two and "The kernel is the same one" in two, two
    three = load(cfg, "conversations/3.json")["text"]
    assert "NOTE-ONE" not in three and "notes cut at 20,000 characters" in three, "the newest notes replace the older ones"
    assert len((out / "notes" / "conversation_02.md").read_text()) <= 20_000 + 40
    assert outputs(cfg)[2] == "8" and outputs(cfg)[6] == "12", "the kernel must keep its variables across a handoff"
    four = load(cfg, "conversations/4.json")["text"]
    assert "12" in four.split("Result of your last call:")[1], "a forced handoff must carry the last result"
    turns = turn_files(cfg)
    assert [t["conversation"] for t in turns][:6] == [1, 1, 1, 2, 2, 2], [t["conversation"] for t in turns]
    assert [t["turn"] for t in turns] == list(range(1, len(steps) + 1)), "turn numbers restart at a handoff"
    assert len(turns[3]["new_messages"]) == 1, "a new conversation must not carry the old history"
    assert all(t["goal_sha256"] == bl.GOAL_SHA256[2] for t in turns)


def resume() -> None:
    steps = [{"python": "x = 1"}, {"python": patch_cell("p1", 10)}, {"check": "p1"},
             {"commit": {"patch": "p1", "forecast": 1.0, "evidence": "first"}}, {"python": patch_cell("p2", 30)},
             {"commit": {"patch": "p2", "forecast": 2.0, "evidence": "second"}}, {"text": "state: p2 is best so far"},
             {"error": 429, "times": 7}, {"python": "print('never')"}]
    first = make("resume", steps, price_script=True)
    assert run(first) == bl.EXIT_RESUMABLE, "a long 429 must exit resumable"
    status = load(first, "status.json")
    assert status["status"] == "resumable" and "api_outage" in status["reason"], status
    meter1 = load(first, "meter.json")
    dev1 = rows(first, "manifest.jsonl")[-1]["dev"]
    assert not (Path(first["out"]) / "result.json").exists()

    second_steps = [{"python": "print('x' in globals())"}, {"check": "commit_2"}, {"commit": {"patch": "commit_2", "forecast": 0.0, "evidence": "same"}},
                    {"text": ""}, {"text": "closed on attempt 2"}]
    second = make("resume", second_steps, attempt=2, resume_from=first["out"], price_script=True)
    assert run(second) == 0
    assert load(second, "status.json")["status"] == "finished"
    meter2 = load(second, "meter.json")
    assert meter2["checks"] == 2 == meter1["checks"] + 1 and meter2["turns"] == meter1["turns"] + len(second_steps), (meter1, meter2)
    assert meter2["seconds"] > meter1["seconds"] and meter2["dollars"] > meter1["dollars"] and meter2["wall_s"] > meter1["wall_s"]
    equal = rows(second, "replay.jsonl")
    assert equal[0]["commit"] == 2 and equal[0]["dev_items_equal"] == 1.0, equal
    first_text = load(second, "conversations/2.json")["text"]
    assert "attempt 2" in first_text and "state: p2 is best so far" in first_text and "Commits so far" in first_text, first_text
    o = outputs(second)
    assert o[-3] == "False" and json.loads(o[-2])["ok"], o[-3:]
    res = load(second, "result.json")
    assert res["patch"] == "commits/3" and res["commits"] == 3, res
    assert res["dev"] == dev1, "the same patch must read the same dev"
    roots = [c["state_root"] for c in rows(second, "manifest.jsonl") if c["kind"] == "commit"]
    assert roots[1] == roots[2], "a replay of one patch gave two roots"
    usage = rows(second, f"explain/responses/{second['run']}.usage.jsonl")
    assert sorted({u["attempt"] for u in usage}) == [1, 2], "usage rows of attempt 1 must carry over"

    # registered failing inputs: one changed value, one changed dev result
    for tag, edit in (("hash", _flip_value), ("dev", _flip_row)):
        old = WORK / f"resume_copy_{tag}"
        subprocess.run(["cp", "-R", first["out"], str(old)], check=True)
        edit(old / "commits" / "2")
        cfg = make(f"resume_tamper_{tag}", [{"text": ""}], attempt=2, resume_from=old)
        done = subprocess.run(loop_argv(cfg), cwd=REPO, env=cfg["env"], capture_output=True, text=True)
        assert done.returncode not in (0, bl.EXIT_RESUMABLE), f"{tag}: a tampered record passed replay"
        assert "replay of commit 2" in done.stderr, done.stderr[-800:]


def _flip_value(commit: Path) -> None:
    p = fc.Patch.read(commit)
    key = next(k for k, v in p.arrays.items() if v.dtype.kind == "f")
    p.arrays[key] = p.arrays[key].copy()
    p.arrays[key][0] += 1.0
    p.write(commit)


def _flip_row(commit: Path) -> None:
    import pandas as pd
    t = pd.read_parquet(commit / "items.parquet")
    t.loc[0, "generated"] = "tampered"
    t.to_parquet(commit / "items.parquet")


def resume_lost_intent() -> None:
    """The instance dies mid-cell. Attempt 2 tells the editor the call was lost, and charges the last recorded time. The reason the
    first cell wrote is already in out/, copied after that call, so the dead attempt keeps it."""
    steps = [{"python": 'write_neuron(0, 3, gate_row="F", reason="harness: written before the instance died")\nprint(1)'},
             {"python": "import os, pathlib, time\npathlib.Path(cfg['scratch'], 'kernel.pid').write_text(str(os.getpid()))\ntime.sleep(300)"}]
    first = make("lost", steps)
    loop = subprocess.Popen(loop_argv(first), cwd=REPO, env=first["env"], stdout=subprocess.DEVNULL, start_new_session=True)
    pid_file = Path(first["kernel"]["capture_dir"]) / "kernel.pid"
    deadline = time.monotonic() + 60
    while not (pid_file.exists() and pid_file.read_text() and (Path(first["out"]) / "live.json").exists()):
        assert time.monotonic() < deadline, "the cell never started"
        time.sleep(0.1)
    time.sleep(0.5)
    os.killpg(loop.pid, signal.SIGKILL)
    loop.wait()
    os.kill(int(pid_file.read_text()), signal.SIGKILL)
    meter1 = load(first, "meter.json")
    kept = read_jsonl(Path(first["out"]) / "patch_reasons.jsonl")
    assert [r["reason"] for r in kept] == ["harness: written before the instance died"], kept
    second = make("lost", [{"python": "print(2)"}, {"text": ""}, {"text": ""}], attempt=2, resume_from=first["out"])
    assert run(second) == 0
    text = load(second, "conversations/2.json")["text"]
    assert "Lost: python call 2 has no recorded result" in text, text
    assert load(second, "meter.json")["seconds"] > meter1["seconds"] + 0.1, "the lost cell went uncharged"
    assert load(second, "result.json")["patch"] == "start"


def spend_limit() -> None:
    cfg = make("spend_limit", [{"python": "print(1)"}, {"error": "spend_cap"}])
    assert run(cfg) == bl.EXIT_RESUMABLE
    assert "spend_cap" in load(cfg, "status.json")["reason"]


def retry_recovers() -> None:
    """Fewer failures than call_with_retry allows: the turn goes through and the usage row says how many attempts."""
    cfg = make("retry_recovers", [{"error": 529, "times": 3}, {"python": "print('through')"}, {"text": ""}, {"text": ""}], price_script=True)
    assert run(cfg) == 0
    assert outputs(cfg) == ["through"]
    assert rows(cfg, f"explain/responses/{cfg['run']}.usage.jsonl")[0]["attempts"] == 4


def notes_withheld() -> None:
    notes, bank = "EARLIER-NOTES-TEXT", "Your data folder, read-only, at /work/bank"
    steps = [{"text": ""}, {"text": ""}]
    shown = make("notes_shown", steps, earlier_notes=notes, bank_paths=bank)
    assert run(shown) == 0
    text = load(shown, "conversations/1.json")
    assert notes in text["text"] and bank in text["text"] and text["notes_withheld"] is False
    held = make("notes_held", steps, earlier_notes=notes, bank_paths=bank, withheld=True)
    assert run(held) == 0
    text = load(held, "conversations/1.json")
    assert notes not in text["text"] and bank not in text["text"] and text["notes_withheld"] is True
    assert load(held, "result.json")["goal_sha256"] == load(shown, "result.json")["goal_sha256"] == bl.GOAL_SHA256[2]


def free_gpu_memory() -> None:
    low = "too little free GPU memory"
    steps = [{"python": patch_cell("p1", 10)}, {"check": "p1", "may_fail": low}, {"commit": {"patch": "p1", "forecast": 1.0, "evidence": "x"}, "may_fail": low},
             {"text": ""}, {"text": ""}]
    cfg = make("free_gpu_memory", steps, env={"FAKE_FREE_GB": "5"})
    assert run(cfg) == 0
    assert [x["error"] for x in replies(cfg)] == ["free_gpu_memory", "free_gpu_memory"]
    meter = load(cfg, "meter.json")
    assert meter["checks"] == 0 and meter["commits"] == 0
    assert meter["seconds"] == sum(c["seconds"] for c in rows(cfg, "cells.jsonl")), "the refusal must be free of charge"
    assert load(cfg, "metrics.json")["status"] == "running", "metrics.json must be there for the poller during a run"


def freeze() -> None:
    """Between cells nothing runs, not even a thread the editor left behind."""
    base = WORK / "freeze"
    base.mkdir()
    counter = base / "count"
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    argv = [sys.executable, "-m", "infra.pg.bytegraft_kernel", "--capture", str(base / CAPTURE_NAME)]
    host = bk.KernelHost(argv, base, bk.ProcessControl(), env=env, cwd=base, grace_s=1.0, tick_s=0.2)
    host.start()
    code = f"""
import os, threading, time
def tick():
    n = 0
    while True:
        n += 1
        open({str(counter)!r} + '.tmp', 'w').write(str(n))
        os.replace({str(counter)!r} + '.tmp', {str(counter)!r})
        time.sleep(0.01)
threading.Thread(target=tick, daemon=True).start()
time.sleep(0.3)
"""
    assert host.run_cell(code, 5)["outcome"] == "ok"
    a = int(counter.read_text())
    time.sleep(0.7)
    b = int(counter.read_text())
    assert a == b > 0, (a, b)
    assert host.run_cell("time.sleep(0.3)", 5)["outcome"] == "ok"
    assert int(counter.read_text()) > b, "the thread must run again inside a cell"
    host.close()
    host.proc.wait()


def wire() -> None:
    """The real SDK and the real request path, over a mock transport. Nothing leaves the laptop."""
    import anthropic
    import httpx2

    def sse(events: list) -> bytes:
        return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)

    def reply_events(blocks: list, stop: str, details=None, bare_usage: bool = False) -> list:
        usage = {"input_tokens": 11, "output_tokens": 1}
        if not bare_usage:
            usage.update({"cache_creation_input_tokens": 100, "cache_read_input_tokens": 900,
                          "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100}})
        start = {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "claude-opus-5-5", "stop_reason": None,
                 "stop_sequence": None, "usage": usage}
        ev = [{"type": "message_start", "message": start}]
        for i, b in enumerate(blocks):
            if b["type"] == "thinking":
                ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
                       {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": b["thinking"]}},
                       {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": b["signature"]}}]
            elif b["type"] == "text":
                ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                       {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}}]
            else:
                ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}},
                       {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}}]
            ev.append({"type": "content_block_stop", "index": i})
        ev.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None, "stop_details": details}, "usage": {"output_tokens": 77}})
        return ev + [{"type": "message_stop"}]

    plan: list = []
    bodies: list = []

    def handler(request):
        bodies.append(json.loads(request.content))
        step = plan.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, tuple):
            status, body = step
            return httpx2.Response(status, json=body, headers={"request-id": "req_1"})
        return httpx2.Response(200, content=sse(step), headers={"content-type": "text/event-stream", "request-id": "req_1"})

    client = anthropic.Anthropic(api_key="dry-run-not-a-key", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    cfg = {"api_wait_s": 0.0, "retry_base_s": 0.0005, "model": "claude-opus-5-5", "effort": "high", "max_tokens": 64000,
           "out": str(Path(tempfile.mkdtemp(prefix="bg_backend_", dir=WORK))), "attribution_offered": False}
    backend = bl.AnthropicBackend(cfg, client=client)

    blocks = [{"type": "thinking", "thinking": "a summary", "signature": "sig-abc"},
              {"type": "tool_use", "id": "toolu_1", "name": "python", "input": {"code": "print(1)"}}]
    plan.append(reply_events(blocks, "tool_use"))
    messages = [{"role": "user", "content": "goal"}]
    reply = backend.create("r-1", messages)
    body = bodies[-1]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 64000 and body["stream"] is True
    assert body["output_config"] == {"effort": "high"}, body["output_config"]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}, body["thinking"]
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}, body.get("cache_control")
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert "fallbacks" not in body and "temperature" not in body
    assert [t["name"] for t in body["tools"]] == ["python", "check", "commit", "reset"] and all(t["strict"] for t in body["tools"])
    assert "attribution" not in body["tools"][0]["description"] and "copy_effect" in body["tools"][0]["description"], "with no stage A record the TOOLS text leaves attribution out"
    assert "attribution" in bl.AnthropicBackend({**cfg, "attribution_offered": True}, client=client).request(messages)["tools"][0]["description"]
    assert reply["stop_reason"] == "tool_use" and reply["usage"]["cache_1h_tokens"] == 100 and reply["usage"]["attempts"] == 1
    assert reply["usage"]["prompt_tokens"] == 11 and reply["usage"]["completion_tokens"] == 77, reply["usage"]
    assert reply["usage"]["cache_read_input_tokens"] == 900 and reply["usage"]["request_id"] == "req_1", reply["usage"]
    assert reply["content"][0] == blocks[0], reply["content"][0]
    assert reply["content"][1]["input"] == {"code": "print(1)"}

    # the assistant turn goes back unchanged, thinking block included
    messages += [{"role": "assistant", "content": reply["content"]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "1", "is_error": False},
                                              {"type": "text", "text": "[budget]"}]}]
    plan.append(reply_events([{"type": "text", "text": "done"}], "end_turn"))
    backend.create("r-2", messages)
    sent = bodies[-1]["messages"][1]["content"]
    assert sent[0] == blocks[0] and set(sent[1]) >= {"type", "id", "name", "input"}, sent

    # a refusal: empty content, category read, no exception
    details = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    plan.append(reply_events([], "refusal", details, bare_usage=True))     # the docs' refusal shows no cache fields
    reply = backend.create("r-3", messages)
    assert reply["stop_reason"] == "refusal" and reply["content"] == [] and reply["stop_details"]["category"] == "cyber", reply
    assert bs.row_dollars(reply["usage"], bs.prices()) > 0, "a bare usage row must price"

    error = lambda kind, text, **extra: {"type": "error", "error": {"type": kind, "message": text, **extra}, "request_id": "req_2"}  # noqa: E731
    ok = reply_events([{"type": "text", "text": "ok"}], "end_turn")

    # retried: 429, 500, 529, a dropped connection and a mid-stream error event; each attempt is counted
    plan[:] = [(429, error("rate_limit_error", "slow down")), (500, error("api_error", "boom")), (529, error("overloaded_error", "busy")),
               httpx2.ConnectError("down"), [{"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}], ok]
    assert backend.create("r-4", messages)["usage"]["attempts"] == 6

    # six failures in a row exhaust call_with_retry, and with the wait window over the run is resumable
    plan[:] = [(529, error("overloaded_error", "busy"))] * 6
    n = len(bodies)
    try:
        backend.create("r-5", messages)
    except bl.Resumable as e:
        assert "api_outage" in str(e) and len(bodies) - n == 6, (str(e), len(bodies) - n)
    else:
        raise AssertionError("an outage did not exit resumable")

    # spend limits stop at once, with no retry
    cap = error("rate_limit_error", "You have reached your API usage limits", details={"error_code": "enforced_spend_limit_reached"})
    for step, word in (((429, cap), "spend_cap"), ((400, error("invalid_request_error", "You have reached your specified API usage limits")), "spend_limit"),
                       ((402, error("billing_error", "credit")), "billing")):
        plan[:] = [step]
        n = len(bodies)
        try:
            backend.create("r-6", messages)
        except bl.Resumable as e:
            assert word in str(e) and len(bodies) - n == 1, (str(e), word)
        else:
            raise AssertionError(f"{word} did not stop")

    # any other 400 is a bug in this code and raises
    plan[:] = [(400, error("invalid_request_error", "messages: bad"))]
    try:
        backend.create("r-7", messages)
    except anthropic.BadRequestError:
        pass
    else:
        raise AssertionError("a plain 400 did not raise")


def sandbox_plan() -> None:
    """J0c needs Linux and a GPU. Here: the rule that picks the sandbox mode, and what each mode binds and leaves out."""
    assert sandbox.choose_route({"userns": True, "rootns": True}) == "userns"
    assert sandbox.choose_route({"userns": False, "rootns": True}) == "rootns"
    assert sandbox.choose_route({"userns": False, "rootns": False}) is None
    done = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_sandbox", "--plan", "--out", str(WORK / "plan")], cwd=REPO,
                          capture_output=True, text=True, check=True)
    argv = {line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1]) for line in done.stdout.splitlines()}
    assert set(argv) == set(sandbox.ROUTES)
    for route, a in argv.items():
        text = " ".join(a)
        assert "--clearenv" in a and "--unshare-net" in text.replace("--unshare-all", "--unshare-net") and "--die-with-parent" in a
        assert "/opt/pg/repo" not in text and not re.search(r"/work/out(\s|$)", text) and "ANTHROPIC" not in text, route
        assert a[a.index("--tmpfs") + 1] == "/dev/shm" and "TRITON_CACHE_DIR" in a and "HF_HOME" in a and "LD_LIBRARY_PATH" in a
    assert "--unshare-all" in argv["userns"] and "--uid" in argv["userns"] and "setpriv" not in argv["userns"]
    assert all(f in argv["rootns"] for f in ("--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts", "setpriv"))
    assert "--unshare-all" not in argv["rootns"] and "--unshare-user" not in argv["rootns"]


FAKE_AWS = """#!/bin/sh
# stand-in for aws in launch_args: records the call, prints a canned object for a read, reaches nothing
echo "$*" >> "$FAKE_AWS_LOG"
case "$*" in
  "s3 cp - "*) cat > /dev/null ;;
  *"/metrics.json - "*) cat "$FAKE_METRICS" ;;
  *"/result.json - "*) cat "$FAKE_RESULT" ;;
  *"/STATUS - "*) echo exit=0 ;;
esac
"""


def fake_components_out(d: Path, run_name: str = "components_1", n: int = 200704) -> Path:
    """A components run's out/ as `beat_from_run.py --curve` reads it (the keys of components_1's own components.json, from 5cc34a8f3):
    result.json, components.json, check/1 and S_check items; its commit is the top 32 refitted with 1,500,000 tokens at N `n`."""
    import pandas as pd
    out = d / run_name
    (out / "check" / "1").mkdir(parents=True, exist_ok=True)
    (out / "S_check").mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"run": run_name, "commits": 1, "dev": {"C": 30.25}, "N": n}))
    pd.DataFrame({"task": ["a", "a", "b", "b"], "correct": [True, True, True, False]}).to_parquet(out / "check" / "1" / "items.parquet")
    pd.DataFrame({"task": ["a", "a", "b", "b"], "correct": [False, True, False, False]}).to_parquet(out / "S_check" / "items.parquet")
    point = lambda kind, k, N, C, refit=False, seed=None: {"kind": kind, "k": k, "seed": seed, "refit": refit, "N": N, "C": C}   # noqa: E731
    (out / "components.json").write_text(json.dumps({
        "subset": {"seed": 20261105, "per_task": 40, "ids": [f"dev:x:{i}" for i in range(480)], "S": {"C": 15.0}}, "reproduce": {"C_here": 35.21},
        "refit_cfg": {"max_tokens": 1500000, "seed": 2, "lr": 1e-4, "alpha": 32}, "committed": {"patch": "components_top32_refit", "k": 32, "N": n},
        "curve": [point("top", 4, 20480, 18.5), point("top", 32, n, 27.0), point("random", 32, 190464, 17.0, seed=0)],
        "refit": [point("top", 32, n, 30.75, refit=True)]}))
    return out


def launch_args() -> None:
    """Every launch script in studies/bytegraft/scripts that calls bg_launch.sh, run with its defaults, BG_DRY=1, a stand-in `aws` and
    no AWS profile: each reaches bg_launch.sh, which refuses a job argument naming a repo file outside config.SHIPPED (what pg.py ships).
    The registered failure is matched_1m_2's argument (2026-11-09), --beat studies/bytegraft/results/explore_pre_1/beat.json. Under
    BG_DRY=1 launch_editor.sh uploads no beat or notes file and prints the upload it would make."""
    d = WORK / "launch"
    (d / "bin").mkdir(parents=True, exist_ok=True)
    (d / "bin" / "aws").write_text(FAKE_AWS)
    (d / "bin" / "aws").chmod(0o755)
    (d / "none").write_text("")
    (d / "metrics.json").write_text(json.dumps({"steps": {"R1_defect": {"chosen": 300, "300": {"C_F": 54.3, "C_Fdef": 30.0, "planted_N": 1843200,
                                                                                               "neurons": [[0, 1]]}},
                                                          "twin_S": {"s_per_item_decode": 0.22}}}))
    log = d / "log.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith("BG_") and k not in ("BOARD", "STEPS", "BANK")}
    env.update({"PATH": f"{d / 'bin'}:{env['PATH']}", "BG_DRY": "1", "BG_LOG": str(log), "FAKE_AWS_LOG": str(d / "aws.txt"),
                "FAKE_METRICS": str(d / "metrics.json"), "FAKE_RESULT": str(d / "components_1" / "result.json"), "AWS_CONFIG_FILE": str(d / "none"),
                "AWS_SHARED_CREDENTIALS_FILE": str(d / "none")})

    def sh(argv: list, **extra) -> subprocess.CompletedProcess:
        log.unlink(missing_ok=True)
        return subprocess.run(["bash", *argv], cwd=REPO, env={**env, **extra}, capture_output=True, text=True, timeout=120)

    def job_args(path: Path) -> str:
        lines = path.read_text().splitlines()
        assert '"dry_run"' in lines[-1], lines[-3:]
        return lines[lines.index("--args") + 1]

    beat = "studies/bytegraft/results/explore_pre_1/beat.json"
    assert (REPO / beat).is_file()
    launch = ["infra/aws_pg/bg_launch.sh", "1", "0", "infra.aws_pg.jobs.bytegraft_editor", "--s3-prefix", "results/x", "--args"]
    bad = sh([*launch, f" --beat {beat}"])
    assert bad.returncode == 4 and beat in bad.stderr and not log.exists(), (bad.returncode, bad.stderr)
    good = sh([*launch, " --beat s3://b/beat.json --script infra/pg/bytegraft_matched_grad_script.json"])
    assert good.returncode == 0 and job_args(log) == " --beat s3://b/beat.json --script infra/pg/bytegraft_matched_grad_script.json", good.stderr
    missing = sh(["studies/bytegraft/scripts/launch_editor.sh", "dry_e", "explore"], BG_BEAT="studies/bytegraft/results/none/beat.json")
    assert missing.returncode == 2 and "does not exist" in missing.stderr and not log.exists(), (missing.returncode, missing.stderr)

    # W1 (review of 2026-11-10 on the term tools): the compress beat, built with the command launch_editor.sh's header documents, on a
    # components run's out/, names that run's top-32 refit and its N; beat_from_run.py --curve refuses a missing or wrong name
    comp_out = fake_components_out(d)
    header = (REPO / "studies/bytegraft/scripts/launch_editor.sh").read_text()
    name_arg, context_arg = (re.search(rf'^#\s+--{k} "([^"]*)"', header, re.M).group(1) for k in ("name", "context"))
    build = lambda *extra: subprocess.run([sys.executable, "studies/bytegraft/scripts/beat_from_run.py", str(comp_out), "--curve", *extra],   # noqa: E731
                                          cwd=REPO, capture_output=True, text=True)
    made = build("--name", name_arg, "--context", context_arg)
    assert made.returncode == 0, made.stderr[-500:]
    built = d / "beat_components_1.json"
    built.write_text(made.stdout)
    b = json.loads(made.stdout)
    text = bl.beat_text(b) + " " + bl.curve_text(b)
    assert b["N"] == 200704 and b["curve"]["run"] == "components_1" and "the top 32 of P0's 112 rank-1 terms" in text and "200,704 numbers" in text \
        and "1,500,000 tokens" in text and "gradient ranking" not in text and "1,000,000 numbers" not in text and "40 per task" in text, text
    assert build("--context", "x").returncode != 0 and build("--name", "x").returncode != 0, "--curve takes no default name or context"
    wrong = build("--name", "the gradient ranking at this size (scripted run components_1), 1,500,000 tokens", "--context", "x")
    assert wrong.returncode != 0 and "top 32" in wrong.stderr, "a name that does not name the top 32 is refused"

    bank = "s3://pg-lineage-769063704696/results/bytegraft/bank/mini_8/season_1/"
    notes = "studies/bytegraft/results/explore_pre_2/notes_for_explore_1.md"
    runs = {"launch_editor.sh": [["dry_m", "matched"], ["dry_rd", "reads"], ["dry_c", "components"], ["dry_rf", "refit"], ["dry_e", "explore"],
                                 ["dry_x", "compress"], ["dry_s", "script"], ["dry_a", "anthropic"]],
            "launch_r1.sh": [["dry_r1", "1", "1"]], "launch_gpu_smoke.sh": [["dry", bank]], "launch_look2.sh": [["dry", "twin"]],
            "launch_round1.sh": [["dry", "A", bank]], "rehearse.sh": [[str(d / "rehearse"), "r1a_dry", "r1b_dry", "r2_dry"]]}
    scripts = sorted(p.name for p in (REPO / "studies/bytegraft/scripts").glob("*.sh") if "bg_launch.sh" in p.read_text())
    assert sorted(runs) == scripts, scripts
    seen, told = {}, {}
    for name, calls in runs.items():
        for a in calls:
            done = sh([f"studies/bytegraft/scripts/{name}", *a], **{"explore": {"BG_NOTES": notes}, "compress": {"BG_BEAT": str(built)}}.get(a[1], {}))
            assert done.returncode == 0, (name, a, done.stdout[-500:], done.stderr[-500:])
            told[(name, a[0])] = done.stderr
            logs = sorted((d / "rehearse").glob("launch_*.txt")) if name == "rehearse.sh" else [log]
            assert len(logs) == (3 if name == "rehearse.sh" else 1), logs
            for path in logs:
                text = job_args(path)
                assert not any(t.startswith("studies/") for t in text.split()), (name, a, text)
                seen[(name, a[0], path.name)] = text
    explore = "s3://pg-lineage-769063704696/results/bytegraft/explore"
    assert f"--beat {explore}/dry_e/in/beat.json" in seen[("launch_editor.sh", "dry_e", "log.txt")]
    matched = seen[("launch_editor.sh", "dry_m", "log.txt")]       # the script modes take goal text v4 and no --beat (2026-11-10)
    assert "--goal-version 4" in matched and "--beat" not in matched and "--script-set ARM=grad --script-set SEED=0" in matched, matched
    assert "--script-set FP32=0 --script-set KINDS=all --script-set LAYERS=all" in matched, matched
    assert f"--notes {explore}/dry_e/in/notes.md" in seen[("launch_editor.sh", "dry_e", "log.txt")]
    reads = seen[("launch_editor.sh", "dry_rd", "log.txt")]
    assert "--script infra/pg/bytegraft_reads_script.json --script-set BLOCKS=0-3,4-7,8-11,12-15" in reads and "--goal-version 4" in reads \
        and "--beat" not in reads and "--dev-bases" in reads, reads
    comp = seen[("launch_editor.sh", "dry_c", "log.txt")]          # the components script from the rank-1 LoRA commit (2026-11-10)
    lora = "s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out"
    assert ("--script infra/pg/bytegraft_components_script.json --script-set PER_TASK=40 --script-set REFIT=1500000:2:1e-4" in comp
            and f"--start-patch {lora}/commits/1/ --chain m1m_lora_lr1e-4_1 --C-F 48.58 --C-S 15.25 --C-P0 35.08 --dev-rows-from {lora}/" in comp
            and "--goal-version 4" in comp and "--beat" not in comp and "--dev-bases" not in comp and "--cap 1000000" in comp), comp
    refit = seen[("launch_editor.sh", "dry_rf", "log.txt")]         # the components refit mode, components_2 by default (C2, C3)
    c1 = "s3://pg-lineage-769063704696/results/bytegraft/explore/components_1/out"
    assert ("--script infra/pg/bytegraft_components_refit_script.json --script-set SETS=top112,random32:0,random32:1 --script-set FITS=1500000:2:1e-4"
            f" --script-input {c1}/components.json --script-input {c1}/components_rows.parquet" in refit and "--cap 1000000" in refit
            and f"--start-patch {lora}/commits/1/" in refit and f"--dev-rows-from {lora}/" in refit and "--goal-version 4" in refit), refit
    compress = seen[("launch_editor.sh", "dry_x", "log.txt")]      # an editor with goal text v7, the cap read from components_1's result.json (C6)
    assert ("--backend anthropic" in compress and f"--goal-version 7 --beat {explore}/dry_x/in/beat.json" in compress and "--cap 200704 " in compress
            and f"--start-patch {lora}/commits/1/ --chain m1m_lora_lr1e-4_1 --C-F 48.58 --C-S 15.25 --C-P0 35.08 --dev-rows-from {lora}/" in compress
            and "--dev-bases" not in compress), compress
    one = sh(["studies/bytegraft/scripts/launch_editor.sh", "dry_rf", "refit"], BG_SETS="top32", BG_FITS="1500000:0:1e-4")
    assert one.returncode == 2 and "three sets, one check read each and one commit of the first, not ['top32']" in one.stderr \
        and "nothing launched" in one.stderr and not log.exists(), (one.returncode, one.stderr[-400:])   # components_3's BG_SETS, refused by the script's own lines
    bare = sh(["studies/bytegraft/scripts/launch_editor.sh", "dry_x", "compress"])
    assert bare.returncode != 0 and "compress needs BG_BEAT" in bare.stderr and not log.exists(), (bare.returncode, bare.stderr[-300:])
    for other, why in ((beat, "curve run None"), (str(built), "is 190464")):
        held = env["FAKE_RESULT"]
        if other == str(built):         # the right beat against another components run's result.json, whose commit has another N
            env["FAKE_RESULT"] = str(fake_components_out(d / "other", "components_9", 190464) / "result.json")
        refused = sh(["studies/bytegraft/scripts/launch_editor.sh", "dry_x", "compress"], BG_BEAT=other)
        env["FAKE_RESULT"] = held
        assert refused.returncode != 0 and why in refused.stderr and "nothing launched" in refused.stderr and not log.exists(), (other, refused.stderr[-400:])
    calls = (d / "aws.txt").read_text()
    # BG_DRY=1: launch_editor.sh uploads nothing (it copied the beat and notes files to S3 under BG_DRY=1 until 2026-11-10) and says what it
    # would upload
    assert "dry_e/in/" not in calls and "dry_m/in/" not in calls, calls
    assert f"would upload {beat} to {explore}/dry_e/in/beat.json" in told[("launch_editor.sh", "dry_e")] \
        and f"would upload {notes} to {explore}/dry_e/in/notes.md" in told[("launch_editor.sh", "dry_e")], told[("launch_editor.sh", "dry_e")]
    assert "dry_x/in/" not in calls and "dry_c/in/" not in calls and f"would upload {built} to {explore}/dry_x/in/beat.json" in told[("launch_editor.sh", "dry_x")], told[("launch_editor.sh", "dry_x")]


SCENARIOS = (goal_text, ladder_rule, prices, full_run, helpers, reasons, start_patch, history_rules, check_over_limit, commit_over_cap, commit_symlink, cell_error,
             kernel_crash, cell_idle, output_cap,
             budget_exhausted, other_limits, no_commit, r1_run, v4_run, s_check_rows, script_step_failed, matched_script, reads_script, lowrank_commit, v7_run, script_unbilled, reasons_fitted, refusal, cut_reply, handoff, resume, resume_lost_intent, spend_limit, retry_recovers,
             notes_withheld, free_gpu_memory, freeze, wire, sandbox_plan, launch_args)


def main() -> None:
    global WORK
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    WORK = DRY.start("bytegraft_dryrun_harness", a.work)
    chosen = [f for f in SCENARIOS if a.only is None or f.__name__ in a.only.split(",")]
    for f in chosen:
        t0 = time.monotonic()
        f()
        print(f"[ok] {f.__name__} ({time.monotonic() - t0:.1f} s)", flush=True)
    print(f"{len(chosen)} scenarios passed, {hashlib.sha256(bl.GOAL_V1.encode()).hexdigest()[:12]} goal, work in {WORK}", flush=True)
    DRY.done(WORK)
    if a.only is None:
        print("BYTEGRAFT_DRYRUN_HARNESS_OK", flush=True)


if __name__ == "__main__":
    main()
