"""BYTEGRAFT GPU smoke test (SPEC §13.3, the sample check every round runs first): every helper of the editor's library, every scorer,
and every read of round 1's stage A, stage B and round 2, once, at tiny size, on the real core, so that a first contact with the GPU
shows many faults in one launch, not one fault per launch.

    BG_LOG=<log> bash studies/bytegraft/scripts/launch_gpu_smoke.sh <attempt> <item-set folder>

It is a test runner. Each call is one named test. When a test raises, the runner writes its full traceback, its seconds and its
inputs into out/metrics.json, marks every test that needs it "not run: prerequisite failed", and goes on; the job exits 1 when any
test failed. This is the one place in the study where a broad `except Exception` is right: it records and reports every traceback, and
the job still fails. No number it writes is a result. The round jobs it calls write their own results table under out/job/board/.

Sizes. The item-set folder is cut before the job boots: `dev` and each `check` file to whole units (words and sentences, each with all
its tasks, so the paired bootstrap keeps every task; `by_units`), TINY_SETS items per task of the other sets (the published items are
look2's own, the first of each task in look2's draw), the first TINY_DOCS rows of D_c and D_o, and two documents per retained task for
the guards.
Sizes that are module constants are set by `tiny()` from TINY and restored after it; the others go through the functions' own
parameters, named in each test's inputs. Where a stage cannot be called piecewise without a rewrite, it is called whole after its
pieces, which takes their saved reads and does not read them again: `stage_a` (the record, the S50 read, the swap map, LESSONS.md)
and `stage_b` (F′, pre-registration 2, stage_b.json). Stage B reads the smoke's one patch size: stage_a.json's `stage_b_rungs` is set
to it in the smoke's own results table, recorded in that test's inputs.

Fail loud everywhere else: the item-set cut, the job's boot and the final status raise as any job does.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import pathlib
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs import bytegraft_look2 as LOOK2
from infra.aws_pg.jobs import bytegraft_round1 as R1
from infra.aws_pg.jobs import bytegraft_round2 as R2
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_fold as O
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_neuronmap as NM
from infra.pg import bytegraft_reader as RD
from infra.pg import bytegraft_routes as R
from infra.pg import bytegraft_score as Z

# The sizes `tiny()` sets, each restored after: (module, name, tiny value, what it sizes).
TINY = (
    (R1, "COPY_SET", 4, "the copy-effect set: 4 dev items F gets right and S wrong (A2, A18)"),
    (R1, "CANDIDATES", 3, "A2's candidates: 3 by ||Δ(n)|| and 3 by the second list, 6 in all"),
    (R1, "A18_ITEMS", 1, "A18 reads one item, then the same item under ieee"),
    (R1, "A18_NEURONS", 64, "A18 ablates the first 64 neurons of the last layer (8,192 on the real model)"),
    (R1, "FIT_NEURONS", 8, "A4 fits 8 neurons' multipliers"),
    (R1, "DIRECTION_DOCS", 40, "A5's mean direction over 40 D_o documents"),
    (R1, "KEYSTONE_TOP", 20, "A13's neurons per family prompt before the intersection"),
    (R1, "D_O_DOCS", 4, "A13's loss on 4 D_o documents"),
    (R1, "SCALAR_ITEMS", 12, "scalar's dev items"),
    (R1, "KL_ROWS", 8, "kl_line's D_o rows"),
    (R1, "CHECK_ITEMS", 1, "A3's check: 1 item per task"),
    (R1, "DIAGNOSTIC_PER_TASK", 2, "the ieee diagnostic and O10's F checks: 2 items per task"),
    (R1, "LAYER_MAP_LAYERS", 2, "the layer map: single layers 0 and 1 and the last 1 and 2, four states (A16 needs two layers)"),
    (R1, "NEURON_MAP_TOP", 1, "the neuron map's chosen neurons by copy effect"),
    (R1, "NEURON_MAP_DOCS", 50, "the neuron map's documents per set (D_c, D_o)"),
    (NM, "TOP_DELTA", 2, "the neuron map's comparison by ||Δ(n)||"),
    (NM, "TOP_CONTRAST", 1, "the neuron map's comparison by task contrast"),
    (NM, "UNIFORM", 1, "the neuron map's uniform comparison: about 4 neurons in all"),
    (LOOK2, "PER_TASK", 2, "the published items stage A reads: 2 per task, look2's own"),
    (O, "PUBLISHED_PER_TASK", 2, "OLMES `fold` on published CUTE: the first 2 documents of each task"),
    (A, "SELECTORS", ("svd", "grad"), "the Keep curve's and stage B's selectors: two"),
    (A, "SCALAR_TOP", 1, "scalar: one entry of each tensor"),
    (A, "SCALAR_DOSES", (1.0,), "scalar: one dose per sign, so 2 candidates"),
    (A, "ALPHAS", (0.0, 0.5, 1.0), "the α lines: two points read (α = 0 is S by hash)"),
    (A, "ARMS", ("none", "masked_ce", "masked_kl", "masked_kl_anchor"), "round 2's arms: the four its reads compare"),
    (B, "LR_GRID", (1e-5,), "round 2's learning-rate grid: one rate"),
)
TINY_SETS = {"dev": 2, "published": 2, "probe": 2}   # items per task (probe: A2's contrast needs 2 ordinary passages); every other set 1
TINY_DOCS = 64                            # rows of D_c and of D_o
TINY_GUARD_DOCS = 2                       # documents per retained task in guards.json's round list
SET_FILES_PER_TASK = ("dev.jsonl", "probe.jsonl", "guard_proxy.jsonl", "published.jsonl")
SCORER_PER_TASK = ("rand_round.jsonl", "execute_round.jsonl", "lambada_round.jsonl")
READER_COUNT = 16                         # items of the Readers comparison (stage A review U3)
LOWRANK_COMMIT = "s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"   # term tests' default patch


@contextlib.contextmanager
def tiny():
    """Sets every size of TINY and restores the values it found, also when a test raises inside."""
    held = [(mod, name, getattr(mod, name)) for mod, name, _, _ in TINY]
    for mod, name, value, _ in TINY:
        setattr(mod, name, value)
    try:
        yield
    finally:
        for mod, name, value in held:
            setattr(mod, name, value)


def short(value, width: int = 300) -> str:
    """One line on what a test returned."""
    if isinstance(value, dict):
        parts = []
        for k, v in list(value.items())[:12]:
            parts.append(f"{k}={v!r}"[:60] if isinstance(v, (int, float, str, bool, type(None))) else f"{k}=<{type(v).__name__}>")
        text = "{" + ", ".join(parts) + (", ..." if len(value) > 12 else "") + "}"
    elif isinstance(value, (list, tuple)):
        text = f"{type(value).__name__} of {len(value)}" + (f", first {short(value[0], 120)}" if value else "")
    elif torch.is_tensor(value):
        text = f"tensor {tuple(value.shape)} {value.dtype} on {value.device}"
    else:
        text = repr(value)
    return text[:width]


class Runner:
    """Named tests, each recorded in out/metrics.json as it ends, with the job process's memory before and after it (`memory_now`).

    With `only` (--tests) the registration runs twice: a first pass collects every test's name and needs without running anything, the
    second runs the named tests and every test they need, transitively, and marks the rest "not selected". `release` drops an object
    the runner holds in `got` once its last consumer has run, so a host or GPU fault in a later test is not caused by the runner keeping
    an earlier test's object; the summary lists what was held and when it went."""

    def __init__(self, out: pathlib.Path, plant: str | None, args: dict, only: list | None = None):
        self.out, self.plant, self.args, self.t0, self.only = out, plant, args, time.time(), only
        self.tests: dict = {}
        self.status = "running"
        self.collecting, self.selected, self.graph, self.released, self.last = False, None, {}, [], None

    def select(self) -> list:
        """The named tests and every test they need, transitively, from the collecting pass; an unknown name raises."""
        unknown = [n for n in self.only if n not in self.graph]
        assert not unknown, f"--tests names tests that do not exist: {unknown}"
        chosen, todo = {"boot"}, list(self.only)          # boot ran before the collecting pass
        while todo:
            n = todo.pop()
            if n not in chosen:
                chosen.add(n)
                todo += self.graph[n]
        return sorted(chosen)

    def test(self, name: str, fn, needs=(), inputs=None):
        assert name not in self.tests, f"two tests named {name}"
        unknown = [n for n in needs if n not in self.tests]
        assert not unknown, f"{name} needs tests that were never registered: {unknown}"
        if self.collecting:
            self.graph[name], self.tests[name] = list(needs), {"status": "collected"}
            return None
        if self.selected is not None and name not in self.selected:
            self.tests[name] = {"status": "not selected", "needs": list(needs)}
            return None
        failed = [n for n in needs if self.tests[n]["status"] != "passed"]
        if failed:
            self.tests[name] = {"status": "not run: prerequisite failed", "needs": list(needs), "failed_prerequisites": failed, "inputs": inputs}
            self.save()
            print(f"[smoke] not run  {name} (needs {failed})", flush=True)
            return None
        t0, before = time.time(), J.memory_now()
        self.last = name
        try:
            if name == self.plant:
                raise RuntimeError(f"planted failure of {name} (--plant-failure, the dry run's registered failing input)")
            value = fn()
        except Exception as e:      # the one broad except of the study: recorded with its traceback, and the job exits 1 (docstring)
            self.tests[name] = {"status": "failed", "seconds": round(time.time() - t0, 2), "needs": list(needs), "inputs": inputs,
                                "memory": {"before": before, "after": J.memory_now()},
                                "error": f"{type(e).__name__}: {e}"[:2000], "traceback": traceback.format_exc()}
            self.save()
            print(f"[smoke] FAILED   {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            return None
        self.tests[name] = {"status": "passed", "seconds": round(time.time() - t0, 2), "needs": list(needs), "inputs": inputs, "summary": short(value),
                            "memory": {"before": before, "after": J.memory_now()}}
        self.save()
        print(f"[smoke] passed   {name} ({self.tests[name]['seconds']} s): {self.tests[name]['summary'][:160]}", flush=True)
        return value

    def release(self, got: dict, *keys) -> None:
        """Drops the runner's own references once their last consumer has run, recorded in the summary."""
        if self.collecting:
            return
        for key in keys:
            if key in got:
                del got[key]
                self.released.append({"object": key, "after": self.last})

    def counts(self) -> dict:
        out = {"passed": 0, "failed": 0, "not run: prerequisite failed": 0, "not selected": 0}
        for t in self.tests.values():
            out[t["status"]] += 1
        return out

    def save(self) -> None:
        body = {"job": "gpu_smoke", "status": self.status, "elapsed_s": round(time.time() - self.t0, 1), "counts": self.counts(),
                "failed": [n for n, t in self.tests.items() if t["status"] == "failed"], "tests": self.tests, "args": self.args,
                "selected": self.selected, "released": self.released, "held_at_end": getattr(self, "held_at_end", None),
                "tiny": [{"module": mod.__name__, "name": name, "value": value, "sizes": why} for mod, name, value, why in TINY],
                "tiny_sets": {"per_task": TINY_SETS, "other_sets_per_task": 1, "d_c_d_o_rows": TINY_DOCS, "guard_docs_per_task": TINY_GUARD_DOCS}}
        tmp = self.out / "metrics.tmp"
        tmp.write_text(json.dumps(body, indent=1, default=str))
        tmp.replace(self.out / "metrics.json")


# ------------------------------------------------------------------------------------------------ the tiny item-set folder
def pull(a, full: pathlib.Path) -> None:
    """The whole item-set folder into `full`: from S3 with the files a round job pulls and every check file, or a local copy."""
    if a.bank_s3:
        prefix = a.bank_s3.rstrip("/") + "/"
        J.s3("sync", prefix, str(full), "--exclude", "*", *[x for f in J.SET_FILES.values() for x in ("--include", f)],
             "--include", "manifest.json", "--include", "published.jsonl", "--include", "scorer/*")
    else:
        shutil.copytree(a.bank, full)


def per_task(rows: list, k: int) -> list:
    """The first `k` items of each task, in file order. A Yes/No task keeps at least two, its first Yes and its first No, since its score
    (adjusted, §10) needs both."""
    out, by = [], {}
    for x in rows:
        by.setdefault(x["task"], []).append(x)
    for task, xs in by.items():
        if task in Z.YES_NO:
            firsts = list({x["gold"]: x for x in reversed(xs)}.values())[::-1]
            xs = firsts + [x for x in xs if x not in firsts]
            out += xs[:max(k, 2)]
        else:
            out += xs[:k]
    order = {x["id"]: i for i, x in enumerate(rows)}
    return sorted(out, key=lambda x: order[x["id"]])


def by_units(rows: list, k: int) -> list:
    """Every item of the first units (a unit is a word, which holds one item of each character task, or a sentence, which holds one of
    each word task): at least `k` words and `k` sentences, and more until each Yes/No task holds a Yes and a No (where the file holds
    both). The paired bootstrap
    resamples units with all their tasks, so a cut by task would lose tasks in its draws; adjusted (§10) needs both answers."""
    units: dict = {}
    for x in rows:
        units.setdefault(x["word_or_sentence"], []).append(x)
    yes_no = sorted({x["task"] for x in rows if x["task"] in Z.YES_NO})
    kept, counts, golds = [], {False: 0, True: 0}, {t: set() for t in yes_no}
    need = {t: min(2, len({x["gold"] for x in rows if x["task"] == t})) for t in yes_no}     # both answers, where the file holds both

    def done() -> bool:
        return counts[False] >= k and counts[True] >= k and all(len(golds[t]) >= need[t] for t in yes_no)
    for unit, xs in units.items():
        if done():
            break
        is_sentence = " " in str(unit)
        adds = any(x["task"] in golds and x["gold"] not in golds[x["task"]] for x in xs)
        if counts[is_sentence] < k or adds:
            kept.append(unit)
            counts[is_sentence] += 1
            for x in xs:
                if x["task"] in golds:
                    golds[x["task"]].add(x["gold"])
    assert done(), f"the item file holds too few units for {k} words, {k} sentences and both answers of each Yes/No task"
    chosen = set(kept)
    return [x for x in rows if x["word_or_sentence"] in chosen]


def cut(full: pathlib.Path, small: pathlib.Path, dev_per_task: int) -> dict:
    """`small`: the folder the job reads, cut from `full` by TINY_SETS (with `dev_per_task` for `dev`), TINY_DOCS and TINY_GUARD_DOCS.
    Returns the counts."""
    (small / "scorer").mkdir(parents=True)
    counts = {}
    for name in SET_FILES_PER_TASK:
        rows = I.load_set(full / name)
        if name == "published.jsonl":
            rows = LOOK2.select_published(rows, 100)      # look2's 1,200 by look2's seed, then the first of each task in that draw
        kept = by_units(rows, dev_per_task) if name == "dev.jsonl" else per_task(rows, TINY_SETS.get(name.split(".")[0], 1))
        I.write_set(small / name, kept)
        counts[name] = len(kept)
    for name in ("d_c.jsonl", "d_o.jsonl"):
        rows = I.read_jsonl(full / name)[:TINY_DOCS]
        (small / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[name] = len(rows)
    for name in ("train_words.txt", "train_rand_words.txt", "vocab.txt", "manifest.json"):
        if (full / name).exists():
            shutil.copyfile(full / name, small / name)
    for path in sorted((full / "scorer").glob("check_r*.jsonl")):
        kept = by_units(I.load_set(path), 1)
        I.write_set(small / "scorer" / path.name, kept)
        counts[f"scorer/{path.name}"] = len(kept)
    for name in SCORER_PER_TASK:
        kept = per_task(I.load_set(full / "scorer" / name), 2)
        I.write_set(small / "scorer" / name, kept)
        counts[f"scorer/{name}"] = len(kept)
    guards = json.loads((full / "scorer" / "guards.json").read_text())
    (small / "scorer" / "guards.json").write_text(json.dumps({k: {**v, "round": v["round"][:TINY_GUARD_DOCS]} for k, v in guards.items()}))
    if (full / "scorer" / "revisions.json").exists():
        shutil.copyfile(full / "scorer" / "revisions.json", small / "scorer" / "revisions.json")
    return counts


# ------------------------------------------------------------------------------------------------ comparisons the tests make
def compare_rows(mine: list, theirs: list) -> dict:
    """Every field of two lists of `decode` rows: per field the items that differ and, for float lists, the largest difference. Raises
    when a field other than a float list differs, or a float differs by more than SPEC C53's 1e-4 in probability."""
    assert [r["id"] for r in mine] == [r["id"] for r in theirs], "the rows are not the same items in the same order"
    fields, bad = {}, []
    for key in sorted(set(mine[0]) | set(theirs[0])):
        differ, largest = 0, 0.0
        for a, b in zip(mine, theirs):
            u, v = a.get(key), b.get(key)
            if isinstance(u, (list, tuple, np.ndarray)) and len(u) and isinstance(u[0], (float, np.floating)):
                if len(u) != len(v):
                    differ += 1
                    bad.append(key)
                    continue
                gap = float(np.max(np.abs(np.asarray(u, dtype=np.float64) - np.asarray(v, dtype=np.float64))))
                largest = max(largest, gap)
                differ += gap > 0
                if gap > R1.DECIDE_TOL:
                    bad.append(key)
            elif isinstance(u, float) and isinstance(v, float):
                largest = max(largest, abs(u - v))
                differ += u != v
                if abs(u - v) > R1.DECIDE_TOL:
                    bad.append(key)
            else:
                same = np.array_equal(u, v) if isinstance(u, np.ndarray) or isinstance(v, np.ndarray) else u == v
                differ += not same
                if not same:
                    bad.append(key)
        fields[key] = {"differ": differ, "largest": largest}
    if bad:
        raise AssertionError(f"fields that differ between the job's decode and the workers': {sorted(set(bad))}; {fields}")
    return {"items": len(mine), "fields": fields}


def reader_inputs(mount: pathlib.Path, job_out: pathlib.Path, board: pathlib.Path, reading: str, check_files: list) -> dict:
    """The reader's input assembly for one reading, through its own functions, with no API call: the brief's inputs, η, the job-line
    requests and the diagnosis request, scanned for drawn `check` words. Returns the sizes in characters."""
    pattern, record = RD.check_pattern(check_files)
    roots = {RD.FOLDER: mount, RD.JOB: job_out}
    found = RD.inputs(roots, reading)
    eta = RD.eta_of(board, reading, [rel for _, (source, paths) in found.items() if source == RD.JOB for rel in paths
                                     if pathlib.Path(rel).name in W.CHECK_FIELDS])
    rows = RD.neurons(mount)
    tables = {m: json.loads((mount / "neurons_topk" / f"{m}.json").read_text()) for m in RD.MODELS}
    given, _ = RD.assign(rows, tables, "reader", 20261108)
    model = RD.spec_model()
    bodies = RD.phase1_bodies(model, rows, given)
    files, dropped, samples, shown = RD.phase2_files(roots, found, False, reading, eta)
    pre = RD.phase2_body(model, RD.BRIEF.read_text(), RD.MISSION.read_text(), files, rows, None)
    RD.scan(pattern, {**{f"the job-line request of {k}": RD.text_of(b) for k, b in bodies.items()}, "the diagnosis request": RD.text_of(pre)})
    return {"reading": reading, "inputs": {row: len(paths) for row, (_, paths) in found.items()}, "eta": eta, "job_line_requests": len(bodies),
            "job_line_chars": sum(len(RD.text_of(b)) for b in bodies.values()), "diagnosis_chars": len(RD.text_of(pre)), "files": len(files),
            "check_words": record["words"], "first_errors_sent": None if shown["first_errors"] is None else len(shown["first_errors"]["rows_sent"])}


# ------------------------------------------------------------------------------------------------ the tests
def library_tests(run: Runner, job, got: dict, commit_dir: pathlib.Path) -> None:
    """Each helper the editor's TOOLS text offers, on one or two real items."""
    gen = [x for x in job.dev if x["task"] not in Z.YES_NO]
    tasks = sorted({x["task"] for x in gen})
    x1 = next(x for x in gen if x["task"] == tasks[0])
    x2 = next(x for x in gen if x["task"] == tasks[1])
    two_a = [x for x in gen if x["task"] == tasks[0]][:2]
    two_b = [x for x in gen if x["task"] == tasks[1]][:2]
    layer = A.layer_count(job.shapes) - 1
    module = lib._layers()[0]
    one, pair = {"item": x1["id"]}, {"items": [x1["id"], x2["id"]]}
    nl = {"item": x1["id"], "layer": layer, "neurons": [0, 1]}
    got["items"] = (x1, x2)
    t = run.test
    t("tool.rank_delta", lambda: got.setdefault("rank_rows", lib.rank_delta("norm", 8)), needs=("boot",), inputs={"selector": "norm", "k": 8})
    t("tool.rank_delta_grad", lambda: lib.rank_delta("grad", 4, items=[x1, x2]), needs=("boot",), inputs={"selector": "grad", "k": 4, **pair})
    t("tool.fit", lambda: got.setdefault("fit", lib.fit(A.neuron_support(got["rank_rows"][:1], job.shapes), job.fit_cfg())),
      needs=("tool.rank_delta",), inputs={"support": "the top neuron by ||Δ(n)||", "fit_cfg": "the job's, --fit-steps and --fit-tokens"})
    patch = lambda: got["fit"]["patch"]     # noqa: E731
    run.release(got, "rank_rows")
    t("tool.reset_after_fit", lib.reset, needs=("tool.fit",))
    t("tool.gains_repair", lambda: lib.gains(layers=[0], method="repair"), needs=("boot",), inputs={"layers": [0], "method": "repair"})

    def solve():
        name = A.BODY_NEURON.format(layer, "down_proj")
        w = lib.state("S")[name].float()
        keys = torch.randn(4, w.shape[1], generator=torch.Generator().manual_seed(0))
        return lib.solve(name, [0, 1], keys, keys @ w.T + 0.01)
    t("tool.solve", solve, needs=("boot",), inputs={"tensor": f"layer {layer} down_proj", "columns": [0, 1], "keys": "4 drawn by seed 0, targets W k + 0.01"})
    t("tool.contrast", lambda: lib.contrast(two_a, two_b, module, k=4), needs=("boot",), inputs={"layer": module, "a": [x["id"] for x in two_a], "b": [x["id"] for x in two_b]})
    t("tool.disagree", lambda: lib.disagree([x1, x2]), needs=("boot",), inputs=pair)
    t("tool.prune", lambda: lib.prune(patch(), "ddmin", items=[x1, x2], max_tests=2), needs=("tool.fit",), inputs={"method": "ddmin", "max_tests": 2, **pair})
    t("tool.meters", lambda: lib.meters(patch()), needs=("tool.fit",))
    t("tool.size", lambda: lib.size(patch()), needs=("tool.fit",))
    t("tool.score_dev", lambda: lib.score_dev(patch(), [x1, x2])["totals"], needs=("tool.fit",), inputs=pair)
    t("tool.capture", lambda: lib.capture([x1], [module]), needs=("boot",), inputs={**one, "layers": [module]})
    t("tool.trace", lambda: lib.trace(x1, patch()), needs=("tool.fit",), inputs=one)
    t("tool.score_many", lambda: lib.score_many({"fit": patch()}, [x1, x2]), needs=("tool.fit",), inputs=pair)
    t("tool.ablate", lambda: lib.ablate(patch(), items=[x1, x2]), needs=("tool.fit",), inputs=pair)
    words = (job.bank_dir / "train_words.txt").read_text().split()[:2]
    t("tool.gen_items", lambda: lib.gen_items("spell", words), needs=("boot",), inputs={"task": "spell", "words": words})
    t("tool.guard_proxy", lambda: lib.guard_proxy(patch())["totals"], needs=("tool.fit",))
    run.release(got, "fit")
    t("tool.acts", lambda: lib.acts("S", x1, layer), needs=("boot",), inputs={**one, "layer": layer})
    t("tool.patch", lambda: lib.patch(x1, layer, [0, 1]), needs=("boot",), inputs=nl)
    t("tool.ablate_effect", lambda: lib.ablate_effect(x1, layer, [0, 1]), needs=("boot",), inputs=nl)

    def attribution():
        lib.cfg["attribution_check_read"] = True          # the A18 child's flag (round 1 stage A); no editor config holds it
        try:
            return lib.attribution("F", x1, layer)
        finally:
            del lib.cfg["attribution_check_read"]        # the later reads of this process run without it, as the job's do
    t("tool.attribution_under_the_A18_flag", attribution, needs=("boot",), inputs={**one, "layer": layer, "model": "F"})
    t("tool.step", lambda: lib.step(x1), needs=("boot",), inputs=one)
    t("tool.copy_effect", lambda: lib.copy_effect(layer, [0], [x1, x2]), needs=("boot",), inputs={"layer": layer, "neurons": [0], **pair})
    t("tool.write_neuron", lambda: lib.write_neuron(layer, 0, gate_row="F", reason="GPU smoke test"), needs=("boot",), inputs={"layer": layer, "neuron": 0, "gate_row": "F"})
    t("tool.work_patch", lambda: got.setdefault("work_patch", lib.work_patch()), needs=("tool.write_neuron",))
    t("tool.realized_change", lambda: lib.realized_change(lib.state("F"), [x1, x2]), needs=("boot",), inputs={"theta": "F", **pair})
    t("tool.sparse_sample", lambda: M.state_root(lib.sparse_sample(0.001, 0)), needs=("boot",), inputs={"fraction": 0.001, "seed": 0})
    t("tool.save_patch", lambda: got.setdefault("saved", lib.save_patch(got["work_patch"], "smoke_work_patch")), needs=("tool.work_patch",))
    t("tool.load_patch", lambda: lib.load_patch(got["work_patch"]), needs=("tool.save_patch",))
    run.release(got, "work_patch", "saved")
    t("tool.reset", lib.reset, needs=("boot",))
    head_tests(run, x1, x2, layer)
    lowrank_tests(run, job, x1, layer)
    term_tests(run, job, gen, commit_dir)


def head_tests(run: Runner, x1: dict, x2: dict, layer: int) -> None:
    """The five per-head tools on the real model, each timed, each with an assertion that fails when the tool is wrong
    (studies/bytegraft/NOTES_attention.md; review of 2026-11-09 on the head tools, G1 and Q7). Slices are read here by index arithmetic on
    the head's span, not through `bytegraft_models.head_slice`. The arms fake's `generate` reads a table and never runs the body, so there
    `tool.head_patch_one_row` (0 patched calls) and `tool.head_patch_from_F` (no room) fail by construction."""
    t = run.test
    attn = lambda: lib.model("S").get_submodule(lib.ATTN.format(layer))      # noqa: E731
    pair = {"items": [x1["id"], x2["id"]], "layer": layer}
    prefix = lib.ATTN.format(layer)

    def gap(a: list, b: list) -> float:
        return max((abs(u - v) for u, v in zip(a, b)), default=0.0)

    def patch_identity():
        lib.reset()
        heads, out = range(lib._head_shape(attn())[1]), {}
        for x in (x1, x2):
            r = lib.head_patch(x, layer, heads, donor="S", host=None)
            g = gap(r["gold_prob_after"], r["gold_prob_before"])
            if r["generated"] != Z.decode(lib.work_model(), lib.tokenizer(), x)["generated"] or g > R1.GRAFT_TOL:
                raise AssertionError(f"S's heads into the working S at every row moved {x['id']}: largest gold probability change {g}")
            out[x["id"]] = g
        return out
    t("tool.head_patch_identity", patch_identity, needs=("boot",), inputs={**pair, "heads": "all", "donor": "S", "host": "the working model, S", "rows": "all"})

    def patch_one_row():
        lib.reset()
        heads, out = range(lib._head_shape(attn())[1]), {}
        for x in (x1, x2):
            r = lib.head_patch(x, layer, heads, donor="S", host=None, rows="deciding")
            g, row = gap(r["gold_prob_after"], r["gold_prob_before"]), r["deciding_row"]
            if row["patched_calls"] != 1 or row["read_after"] is not True or g > R1.GRAFT_TOL:
                raise AssertionError(f"{x['id']}: the one-row patch landed in {row['patched_calls']} body calls (1 on the cached generate), read_after "
                                     f"{row['read_after']} (S writes gold[:j] itself, so True), gold probability change {g}")
            out[x["id"]] = {"gap": g, "deciding_row": row}
        return out
    t("tool.head_patch_one_row", patch_one_row, needs=("boot",), inputs={**pair, "heads": "all", "donor": "S", "host": "the working model, S", "rows": "deciding"})

    def patch_from_f():
        """Head 0's v rows from F in the working model, the donor; host S. v rows pass through no norm, so patching head 0 from that donor at
        every row makes S compute the donor's forward (its decode), and patching head 1, which the donor shares with S, leaves S's. The
        donor must differ from S on one item by more than 10 x GRAFT_TOL, so a wrong column layout has room to show."""
        lib.reset()
        lib.write_head(layer, 0, v_rows="F", reason="GPU smoke test: head 0's v rows from F")
        out, room = {}, 0.0
        try:
            for x in (x1, x2):
                donor, s_row = Z.decode(lib.work_model(), lib.tokenizer(), x), Z.decode(lib.model("S"), lib.tokenizer(), x)
                h0, h1 = lib.head_patch(x, layer, [0], donor=None, host="S"), lib.head_patch(x, layer, [1], donor=None, host="S")
                g0, g1, apart = gap(h0["gold_prob_after"], donor["gold_prob"]), gap(h1["gold_prob_after"], s_row["gold_prob"]), gap(donor["gold_prob"], s_row["gold_prob"])
                if h0["generated"] != donor["generated"] or g0 > R1.GRAFT_TOL or h1["generated"] != s_row["generated"] or g1 > R1.GRAFT_TOL:
                    raise AssertionError(f"{x['id']}: head 0 from the donor gives the donor's decode within {g0}, head 1 gives S's within {g1}")
                room = max(room, apart)
                out[x["id"]] = {"head_0_vs_donor": g0, "head_1_vs_S": g1, "donor_vs_S": apart}
        finally:
            lib.reset()
        if room <= 10 * R1.GRAFT_TOL:
            raise AssertionError(f"no room: F's v rows of head 0 move S's gold probability by {room} at most, so the head layout is not tested")
        return out
    t("tool.head_patch_from_F", patch_from_f, needs=("boot",), inputs={**pair, "donor": "the working model, S with F's v rows of head 0", "heads": "[0], then [1]"})

    def ablate_identity():
        D = lib._head_shape(attn())[0]
        r = lib.head_ablate_effect(x1, layer, [1], rows="all")
        d = lib._deciding(x1)
        x, mask, _ = lib._decide(lib.model("S"), x1, d["deciding_offset"])
        name, s = f"{prefix}.o_proj.weight", lib.state("S")
        zeroed = {**s, name: s[name].clone()}
        zeroed[name][:, D:2 * D] = 0.0
        p = float(lib._fold(lib._forward(lib._use(zeroed), x, mask, x.shape[1] - d["deciding_offset"])[x.shape[1] - 1])[d["class"]].exp())
        lib.forget_loaded()
        if abs(r["after"] - p) > R1.GRAFT_TOL:
            raise AssertionError(f"head 1 zeroed at every row gives {r['after']}, S with o_proj columns {D} to {2 * D} zeroed gives {p}")
        return {"head_1_all_rows": {k: r[k] for k in ("change", "logit_change", "margin_change", "after")}, "o_proj_columns_zeroed": p}
    t("tool.head_ablate_effect", ablate_identity, needs=("boot",), inputs={"item": x1["id"], "layer": layer, "heads": [1], "rows": "all"})

    def pattern():
        out = {f"S L{layer} h{h}": lib.head_pattern("S", x1, layer, h) for h in range(lib._head_shape(attn())[1])}   # each raises past its tolerance
        out["F L0 h0"] = lib.head_pattern("F", x2, 0, 0)
        return {k: {"check_max_abs": r["check_max_abs"], "check_scale": r["check_scale"], "check_null": r["check_null"], "top": r["top"][:3]} for k, r in out.items()}
    t("tool.head_pattern", pattern, needs=("boot",), inputs={"items": [x1["id"], x2["id"]], "S": f"every head of layer {layer} on the first item", "F": "layer 0 head 0 on the second"})

    def copy():
        D = lib._head_shape(attn())[0]
        lib.head_copy_effect(layer, [0], [x1, x2])          # reads S's rows once, so the second call's forwards all run under the copy
        s, f, seen = lib.state("S"), lib.state("F"), []
        good = lib._forward

        def spy(m, *args, **kw):
            if m is lib.model("S"):
                params = dict(m.named_parameters())
                ok = True
                for part in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                    name = f"{prefix}.{part}.weight"
                    w, want = params[name].detach().cpu(), s[name].clone()
                    if part == "o_proj":
                        want[:, :D] = f[name][:, :D]
                    else:
                        want[:D] = f[name][:D]
                    ok = ok and torch.equal(w, want)
                seen.append(ok)
            return good(m, *args, **kw)
        lib._forward = spy
        try:
            r = lib.head_copy_effect(layer, [0], [x1, x2])
        finally:
            lib._forward = good
        root = M.state_root(M.state_of(lib.model("S")))
        if not seen or not all(seen) or root != lib._S_CHECK["root"]:
            raise AssertionError(f"under the copy S's model held S with F's head 0 slices in {sum(seen)} of {len(seen)} forwards; after, S's hash "
                                 f"{root[:12]} against {lib._S_CHECK['root'][:12]}")
        return {**r, "forwards_checked": len(seen)}
    t("tool.head_copy_effect", copy, needs=("boot",), inputs={**pair, "heads": [0]})

    def write():
        lib.reset()
        D = lib._head_shape(attn())[0]
        row = lib.write_head(layer, 0, q_rows="F", k_rows="F", v_rows="F", o_cols="F", q_gain="F", k_gain="F", reason="GPU smoke test")
        s, f, w = lib.state("S"), lib.state("F"), lib._start_state()
        moved = 0
        for part in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            name = f"{prefix}.{part}.weight"
            want = s[name].clone()
            if part == "o_proj":
                want[:, :D] = f[name][:, :D]
                moved += int((s[name][:, :D] != f[name][:, :D]).sum())
            else:
                want[:D] = f[name][:D]
                moved += int((s[name][:D] != f[name][:D]).sum())
            if not torch.equal(w[name], want):
                raise AssertionError(f"{name}: the working state is not S with F's head 0 slice")
        n = M.validate(lib.work_patch(), M.keys_shapes(s), 10 ** 7)
        lib.reset()
        if n != moved:
            raise AssertionError(f"the patch of one written head counts {n}, the head's slices differ from S's in {moved} entries")
        return {"N": n, "row": row}
    t("tool.write_head", write, needs=("boot",), inputs={"layer": layer, "head": 0, "slices": "all six, F's"})


def _rot(y: np.ndarray, cos: np.ndarray, sin: np.ndarray, back: bool = False) -> np.ndarray:
    """Bolmo's rotary turn on the last axis (modeling_bolmo.py:175-176; rotate_half :180-184 is (-y[D/2:], y[:D/2])): y cos + rotate_half(y)
    sin, the model's turn by +θ·index; with `back`, its inverse y cos - rotate_half(y) sin."""
    half = y.shape[-1] // 2
    turned = np.concatenate([-y[..., half:], y[..., :half]], axis=-1)
    return y * cos - turned * sin if back else y * cos + turned * sin


def qk_reads(m, item: dict, layer: int, head: int) -> dict:
    """What goal text v6's QK recipe reads on one item, from the forward of the working model m (its deciding-row parse, hooks on self_attn as
    `head_pattern` reads): the layer input h [P, H], each row's rotary cos and sin [P, D], q_proj's output [P, 16·D], each row's key of
    `head` after k_norm and before rotary [P, D] (float64 numpy), the head's q_norm gain entries, and `head_pattern`'s weights and row."""
    attn = m.get_submodule(lib.ATTN.format(layer))
    D = lib._head_shape(attn)[0]
    held: dict = {}
    pre = attn.register_forward_pre_hook(lambda _, args, kwargs: held.update(
        h=kwargs["hidden_states"].detach(), pe=tuple(z.detach() for z in kwargs["position_embeddings"])), with_kwargs=True)
    try:
        lib._decide(m, item, lib._deciding(item)["deciding_offset"])
    finally:
        pre.remove()
    hf = held["h"].float()
    with torch.no_grad():
        q, k = attn.q_proj(hf)[0], attn.k_norm(attn.k_proj(hf))[0]
    pattern = lib.head_pattern(None, item, layer, head)
    num = lambda z: z.detach().double().cpu().numpy()      # noqa: E731
    span = slice(head * D, (head + 1) * D)
    return {"h": num(hf[0]), "cos": num(held["pe"][0][0]), "sin": num(held["pe"][1][0]), "q": num(q), "k": num(k.view(q.shape[0], -1, D)[:, head]),
            "gain": num(attn.q_norm.weight)[span], "w": pattern["weights"].double().numpy(), "row": pattern["decides"], "D": D, "head": head, "span": span}


def qk_recipe(r: dict, target: int, turn: int = -1, pairs=None, d=None, size: float = 0.05) -> tuple:
    """u and v of goal text v6's QK recipe (bytegraft_loop.V6_RECIPE) for the query row r["row"] and one wanted key row `target`, step by
    step: (1) each row's key after k_norm and before rotary, turned into the query's frame by turn·δ, δ = query row - key row: turn -1 is
    R(-θδ) k, the frame Bolmo's score reads (rotate each key by its own row, then back by the query's row, with the forward's own cos and
    sin), turn +1 the wrong sign; `pairs`, a boolean mask over the head's coordinates, keeps only those; (2) d = the wanted row's turned key
    minus the attention-weighted mean of the other rows' turned keys (or `d` given: control (a)); (3) u = d ÷ q_norm's gain × the query row's
    RMS in the head's rows of q_proj, made orthogonal to the query row's q_proj output, scaled to `size` × that output's norm in the head
    (or × RMS·√D where it is 0); v = h_row / ‖h_row‖², so vᵀh = 1 at the query row. Returns (u, v, the smallest |gain| divided by)."""
    row, D, span = r["row"], r["D"], r["span"]
    if d is None:
        keys, cos, sin = r["k"][:row + 1], r["cos"][:row + 1], r["sin"][:row + 1]
        turned = (_rot(_rot(keys, cos, sin), r["cos"][row], r["sin"][row], back=True) if turn == -1
                  else _rot(_rot(keys, cos, sin, back=True), r["cos"][row], r["sin"][row]))
        w = r["w"][:row + 1] * (np.arange(row + 1) != target)
        d = turned[target] - (w[:, None] * turned).sum(0) / w.sum()
    if pairs is not None:
        d = d * pairs
    keep = d != 0
    q_row = r["q"][row]
    rms = float(np.sqrt((q_row ** 2).mean()))
    u_h = np.zeros(D)
    u_h[keep] = rms * d[keep] / r["gain"][keep]
    q_h = q_row[span]
    if q_h @ q_h > 0:
        u_h = u_h - (u_h @ q_h) / (q_h @ q_h) * q_h
    u_h = u_h * size * (np.linalg.norm(q_h) or rms * np.sqrt(D)) / np.linalg.norm(u_h)
    u = np.zeros_like(q_row)
    u[span] = u_h
    h_row = r["h"][row]
    return u, h_row / (h_row @ h_row), float(np.abs(r["gain"][keep]).min())


def sign_pairs(r: dict, target: int) -> np.ndarray:
    """The head's coordinates whose rotary turn between the query row and `target`, θ_i δ, has |sin| at least 0.71: where the sign of the
    turn decides the direction (both coordinates of a pair share the angle, `emb = cat(freqs, freqs)`, modeling_bolmo.py:941)."""
    row = r["row"]
    return np.abs(r["sin"][row] * r["cos"][target] - r["cos"][row] * r["sin"][target]) >= 0.71


def lowrank_tests(run: Runner, job, x1: dict, layer: int) -> None:
    """The rank-1 write on the real model (studies/bytegraft/NOTES_lowrank.md), each with an assertion that fails when the tool is wrong."""
    t = run.test
    prefix = lib.ATTN.format(layer)
    q_name, k_name, g_name = f"{prefix}.q_proj.weight", f"{prefix}.k_proj.weight", f"model.layers.{layer}.mlp.gate_proj.weight"

    def qk():
        """Goal text v6's QK recipe on a real item, layer 13 head 4 where the model has them (the heads explore_pre_2's editor named),
        else the last layer and head: a write built by the recipe (`qk_recipe`) raises the head's weight on one wanted key row at the
        deciding row; the deciding row's q_proj output moves by exactly u; and the weight does not rise by 30% of that for (a) the mean of
        four random d of equal norm through the same steps, (b) the transposed write v uᵀ, (c) the same u in another head's rows, made
        orthogonal to that head's q as the recipe's step (3) does; and on the
        coordinates where the turn's sign matters (`sign_pairs`), the recipe's turn raises the weight while (d) the opposite turn does not
        reach 30% of it; at twice the gain the target's log-odds move about twice as far (between 1.5 and 2.5 times: the score is linear
        in the term's size, the weight is not). Records the smallest q_norm gain the recipe divides by (review G1), first in the record,
        since the record is cut at 300 characters. The target is the lowest-weight row 1 to row - 2 with at least one such coordinate."""
        lib.reset()
        m = lib.work_model()
        n_layers, (D, n_heads) = A.layer_count(job.shapes), lib._head_shape(m.get_submodule(lib.ATTN.format(0)))
        L_, h_ = min(13, n_layers - 1), min(4, n_heads - 1)
        name = f"{lib.ATTN.format(L_)}.q_proj.weight"
        x = next(y for y in (x1, *job.dev) if lib.head_pattern("S", y, L_, h_)["decides"] >= 4)
        r = qk_reads(m, x, L_, h_)
        row = r["row"]
        cands = [t_ for t_ in range(1, row - 1) if sign_pairs(r, t_).any()]
        if not cands:
            raise AssertionError(f"no room: no row 1 to {row - 2} of {x['id']} has a coordinate where the turn's sign matters")
        target = min(cands, key=lambda t_: r["w"][t_])

        def rise(u, v, label: str) -> tuple:
            lib.reset()
            lib.write_lowrank(name, u, v, reason=f"GPU smoke test: the QK recipe, {label}")
            a = qk_reads(lib.work_model(), x, L_, h_)
            if a["row"] != row:
                raise AssertionError(f"{label}: the parse moved, deciding row {a['row']} against {row}")
            return float(a["w"][target] - r["w"][target]), a
        u, v, gmin = qk_recipe(r, target)
        up, after = rise(u, v, "the recipe")
        up2 = rise(*qk_recipe(r, target, size=0.1)[:2], "the recipe at twice the gain")[0]
        logit = lambda p: float(np.log(p / (1 - p)))      # noqa: E731
        w0 = float(r["w"][target])
        gain_ratio = (logit(w0 + up2) - logit(w0)) / (logit(w0 + up) - logit(w0))
        moved_q = float(np.abs(after["q"][row] - r["q"][row] - u).max() / np.abs(u).max())
        gen = np.random.default_rng(0)
        rand = float(np.mean([rise(*qk_recipe(r, target, d=gen.standard_normal(D))[:2], f"control (a), random d {i}")[0] for i in range(4)]))
        transposed = rise(v, u, "control (b), transposed")[0]
        other = (h_ + 1) % n_heads
        u_c, q_o = np.zeros_like(u), r["q"][row][other * D:(other + 1) * D]
        moved_u = u[r["span"]] - (u[r["span"]] @ q_o) / (q_o @ q_o) * q_o           # the same steps there: orthogonal to that head's q
        u_c[other * D:(other + 1) * D] = moved_u * np.linalg.norm(u[r["span"]]) / np.linalg.norm(moved_u)
        moved_head = rise(u_c, v, f"control (c), head {other}'s rows")[0]
        mask = sign_pairs(r, target)
        up_hf = rise(*qk_recipe(r, target, pairs=mask)[:2], "the recipe where the sign matters")[0]
        wrong = rise(*qk_recipe(r, target, turn=1, pairs=mask)[:2], "control (d), the opposite turn")[0]
        lib.reset()
        out = {"smallest_gain": gmin, "weight_before": w0, "rise": up, "log_odds_ratio_at_twice_the_gain": gain_ratio, "largest_control_share":
               max(rand, transposed, moved_head) / up, "opposite_turn_share": wrong / up_hf, "item": x["id"], "layer": L_, "head": h_, "target_row": target,
               "deciding_row": row, "q_moved_by_u_rel_err": moved_q, "random_mean": rand, "transposed": transposed, "other_head": moved_head,
               "sign_coordinates": int(mask.sum()), "rise_sign_coordinates": up_hf, "opposite_turn": wrong, "rise_at_twice_the_gain": up2}
        if not (up > 0 and moved_q < 1e-4 and max(rand, transposed, moved_head) < 0.3 * up and up_hf > 0 and wrong < 0.3 * up_hf and 1.5 < gain_ratio < 2.5):
            raise AssertionError(f"the recipe does not separate from its controls: {out}")
        return out
    t("tool.qk_recipe", qk, needs=("boot",), inputs={"item": "the first dev item with 4 or more rows", "layer": "13, or the last", "head": "4, or the last", "tensor": "q_proj"})

    def exact():
        """Terms on q_proj and gate_proj, an edit by write_neuron on gate_proj, then a second term there: the patch replays the working
        state bit for bit, the validator counts each term as m + n and the edited row once, and loading the patch back gives the same
        state and the same patch size (a loaded patch's terms stay terms)."""
        lib.reset()
        s, gen = lib.state("S"), torch.Generator().manual_seed(0)

        def term(name: str) -> None:
            rows, cols = s[name].shape
            lib.write_lowrank(name, 1e-3 * torch.randn(rows, generator=gen), torch.randn(cols, generator=gen), reason="GPU smoke test: exactness")
        term(q_name)
        term(g_name)
        lib.write_neuron(layer, 0, gate_row="F", reason="GPU smoke test: an edit on a tensor with a term")
        term(g_name)
        work, wp = lib._start_state(), lib.work_patch()
        root, replay = M.state_root(work), M.state_root(M.apply(s, wp))
        n, want = M.validate(wp, M.keys_shapes(s), 10 ** 8), sum(s[q_name].shape) + 2 * sum(s[g_name].shape) + s[g_name].shape[1]
        lib.load_patch(wp)
        again = (M.state_root(lib._start_state()), lib.work_patch().size())
        lib.reset()
        if replay != root or n != want or again != (root, n):
            raise AssertionError(f"replay {replay[:12]} against the working state {root[:12]}; N {n} against {want}; loaded back {again[0][:12]}, N {again[1]}")
        return {"N": n, "state_root": root[:12]}
    t("tool.lowrank_state_exact", exact, needs=("boot",), inputs={"tensors": [q_name, g_name], "edit": "write_neuron gate row 0 from F"})

    def terms_fit():
        """Two terms on q_proj and k_proj and, inside q_proj, head 0's rows written to F's (entries a fit of the terms must hold); then
        fit_terms at one step of rate 1e-4 in F32, and again at rate 0 from the result on the same first batch: the lowrank ops keep their
        size, the factors move, the held rows stay F's bit for bit, the patch replays the working state bit for bit, and the loss on that
        batch fell (review N4: a transposed gradient fits a square tensor and would not lower it). The sparse part can only shrink: a held
        entry that equals S plus the fitted terms after the cast needs no sparse entry (GPU test 6: 270,336 then 270,335, one of F's
        262,144 held values equal to S's where the term rounds to nothing); so every held entry is emitted or equals S plus the terms."""
        lib.reset()
        s, gen = lib.state("S"), torch.Generator().manual_seed(1)
        for name in (q_name, k_name):
            rows, cols = s[name].shape
            lib.write_lowrank(name, 1e-3 * torch.randn(rows, generator=gen), torch.randn(cols, generator=gen), reason="GPU smoke test: fit_terms")
        D = lib._head_shape(lib.model("S").get_submodule(prefix))[0]
        lib.write_head(layer, 0, q_rows="F", reason="GPU smoke test: entries held inside a term's tensor")
        wp = lib.work_patch()
        one = {**job.fit_cfg(), "steps": 1, "max_tokens": 10 ** 9, "lr": 1e-4, "warmup": 0.0, "amp": False, "read_dev": None}
        rec = lib.fit_terms(one)
        again = lib.fit_terms({**one, "lr": 0.0})
        after, work = lib.work_patch(), lib._start_state()
        c = rec["cfg"]
        loss = lambda row: c["w_kl"] * row["kl"] + c["w_ce"] * row["ce"] + c["w_anchor"] * row.get("anchor", 0.0)     # noqa: E731
        before_l, after_l = loss(rec["rows"][0]), loss(again["rows"][0])
        moved = [not (np.array_equal(after.arrays[op["U"]], wp.arrays[op["U"]]) and np.array_equal(after.arrays[op["V"]], wp.arrays[op["V"]]))
                 for op in wp.ops if op["op"] == "lowrank"]
        held = torch.equal(work[q_name][:D], lib.state("F")[q_name][:D])
        exact_ = M.state_root(M.apply(s, after)) == M.state_root(work)
        low_size = lambda p: sum(M._op_size(op, p.arrays) for op in p.ops if op["op"] == "lowrank")     # noqa: E731
        base = M.apply(s, M.Patch([op for op in after.ops if op["op"] == "lowrank"], {k: v for k, v in after.arrays.items() if k.startswith("t")}))[q_name]
        emitted = np.zeros(s[q_name].numel(), dtype=bool)
        for op in after.ops:
            if op["op"] == "sparse" and op["tensor"] == q_name:
                emitted[after.arrays[op["idx"]]] = True
        in_rows = np.zeros(s[q_name].numel(), dtype=bool)
        in_rows[:D * s[q_name].shape[1]] = True
        quiet = in_rows & ~emitted
        settled = bool(torch.equal(work[q_name].reshape(-1)[torch.as_tensor(quiet)], base.reshape(-1)[torch.as_tensor(quiet)]))
        lib.reset()
        ok = (low_size(after) == low_size(wp) and after.size() <= wp.size() and not (emitted & ~in_rows).any() and settled
              and [op["op"] for op in after.ops] == [op["op"] for op in wp.ops] and all(moved) and held and exact_ and after_l < before_l)
        if not ok:
            raise AssertionError(f"N {wp.size()} then {after.size()} (lowrank {low_size(wp)} then {low_size(after)}); sparse entries outside the held rows: "
                                 f"{int((emitted & ~in_rows).sum())}; held entries not emitted all equal S plus the terms: {settled}; moved {moved}; held rows F's: "
                                 f"{held}; replays: {exact_}; loss {before_l} then {after_l}")
        return {"N_before": wp.size(), "N_after": after.size(), "held_equal_to_base": int(quiet.sum()), "loss_before": before_l, "loss_after": after_l,
                "held_entries": rec["held_entries"], "optimizer": rec["optimizer"]}
    t("tool.fit_terms", terms_fit, needs=("boot",), inputs={"tensors": [q_name, k_name], "held": "head 0's q rows from F", "fit_cfg": "1 step at 1e-4 in F32, then rate 0"})


def _logodds(row: torch.Tensor, gold: int) -> float:
    """The components script's readout, written here again so the test does not read it through the tool it checks: logsumexp of the gold
    byte's two class logits minus logsumexp of the other 518, in float64."""
    r = row.double()
    rest = r.clone()
    rest[[gold, gold + Z.BOUNDARY]] = -float("inf")
    return float(torch.logsumexp(r[[gold, gold + Z.BOUNDARY]], 0) - torch.logsumexp(rest, 0))


def term_tests(run: Runner, job, gen: list, commit_dir: pathlib.Path) -> None:
    """term_effect and term_reads (goal text v7) on a real stored low-rank commit (--lowrank-commit; default the rank-1 LoRA commit of
    m1m_lora_lr1e-4_1, one rank-1 term on every 2-D body weight), each against the same quantity computed another way, with seconds per
    call (review of 2026-11-10 on the term tools, G2, G3)."""
    t = run.test
    n_layers = A.layer_count(job.shapes)
    L = min(8, n_layers - 1)
    q_name, down_name = f"{lib.ATTN.format(L)}.q_proj.weight", f"model.layers.{L}.mlp.down_proj.weight"
    items = gen[:3]

    def parse(x):
        d = lib._deciding(x)
        ids, mask, _ = lib._decide(lib.model("S"), x, d["deciding_offset"])
        return d, ids, mask

    def effect():
        """term_effect's "with" and "without" for the q_proj and down_proj terms of layer L on three items equal the working state with
        all of the commit's terms, and with all but that one (load_patch of the commit without that op), loaded whole and read on S's parse
        with the readout written in this file: the components script's difference, by another path. The gap must be at most 1e-4 and at
        most 1% of the largest change, and some change must be above 0 (a tool that removes nothing reads exactly 0 everywhere)."""
        P = M.Patch.read(commit_dir)
        lib.load_patch(P)
        got, seconds = {}, []
        for name in (q_name, down_name):
            for x in items:
                t0 = time.time()
                got[name, x["id"]] = lib.term_effect(name, x)
                seconds.append(time.time() - t0)
        parsed = {x["id"]: parse(x) for x in items}

        def reads(patch) -> dict:
            lib.load_patch(patch)
            m, out = lib.work_model(), {}
            for x in items:
                d, ids, mask = parsed[x["id"]]
                out[x["id"]] = _logodds(lib._forward(m, ids, mask, ids.shape[1] - d["deciding_offset"])[ids.shape[1] - 1], d["class"])
            return out
        whole = reads(P)
        gap, changes = 0.0, []
        for name in (q_name, down_name):
            without = reads(P.select([i for i, op in enumerate(P.ops) if op["tensor"] != name]))
            for x in items:
                e = got[name, x["id"]]
                gap = max(gap, abs(e["with"] - whole[x["id"]]), abs(e["without"] - without[x["id"]]))
                changes.append(e["change"])
        lib.reset()
        out = {"max_abs_gap": gap, "seconds_per_call": float(np.mean(seconds)), "seconds": seconds, "changes": changes, "layer": L,
               "items": [x["id"] for x in items], "terms": len(P.ops)}
        if not (gap <= 1e-4 and gap <= 0.01 * max(abs(c) for c in changes) and max(abs(c) for c in changes) > 0):
            raise AssertionError(f"term_effect against the whole states: {out}")
        return out
    t("tool.term_effect", effect, needs=("boot",), inputs={"commit": str(commit_dir), "tensors": [q_name, down_name], "items": [x["id"] for x in items]})

    def reads_check():
        """term_reads' v·x at every row on S and on the working model equals v·x on an input captured another way: for layer L's q_proj, the
        output of layer L - 1 (a forward hook on the layer before; Bolmo's self_attn takes the layer input with no norm before it, so this
        also checks that claim); for its down_proj, the neurons' activations read by bytegraft_neuronmap.down_inputs. Both on S's parse.
        Within 1e-4 of the largest |v·x|."""
        P = M.Patch.read(commit_dir)
        lib.load_patch(P)
        x = items[0]
        d, ids, mask = parse(x)
        n_prompt = ids.shape[1] - d["deciding_offset"]
        gaps, seconds = {}, []
        for name in (q_name, down_name):
            t0 = time.time()
            r = lib.term_reads(name, [x])
            seconds.append(time.time() - t0)
            v = lib._terms[name][0][1]
            for side, m in (("S", lib.model("S")), ("work", lib.work_model())):
                if name == q_name:
                    held = []
                    h = m.get_submodule(f"model.layers.{L - 1}").register_forward_hook(lambda _, __, o: held.append((o[0] if isinstance(o, tuple) else o).detach()))
                    try:
                        lib._forward(m, ids, mask, n_prompt)
                    finally:
                        h.remove()
                    xin = held[0][0].float()
                else:
                    xin = NM.down_inputs(m, lambda: lib._forward(m, ids, mask, n_prompt), [L])[L].float()
                want = (xin @ v.to(device=xin.device, dtype=xin.dtype)).cpu()
                got_ = torch.tensor(r["items"][0][side])
                gaps[f"{name.split('.')[-2]}:{side}"] = float((got_ - want).abs().max() / want.abs().max().clamp_min(1e-12))
        lib.reset()
        out = {"rel_gap": gaps, "seconds_per_call": float(np.mean(seconds)), "rows": len(r["items"][0]["S"]), "layer": L, "item": x["id"]}
        if L < 1 or max(gaps.values()) > 1e-4:
            raise AssertionError(f"term_reads against the captured inputs: {out}")
        return out
    t("tool.term_reads", reads_check, needs=("boot",), inputs={"commit": str(commit_dir), "tensors": [q_name, down_name], "item": items[0]["id"]})


def scorer_tests(run: Runner, job, got: dict) -> None:
    x1, _ = got["items"]
    s = lambda: lib.model("S")      # noqa: E731
    t = run.test
    t("scorer.decode", lambda: Z.decode(s(), job.tok, x1), needs=("boot",), inputs={"item": x1["id"]})
    t("scorer.decode_both", lambda: Z.decode_both(s(), job.tok, x1), needs=("boot",), inputs={"item": x1["id"]})
    t("scorer.decode_forced", lambda: Z.decode_forced(s(), job.tok, x1, 0), needs=("boot",), inputs={"item": x1["id"], "through": 0})
    t("scorer.decode_tf", lambda: Z.decode_tf(s(), job.tok, x1), needs=("boot",), inputs={"item": x1["id"]})
    for name in O.RETAINED:
        t(f"scorer.fold.{name}", lambda name=name: job.reader().read(name, [0, 1]), needs=("boot",), inputs={"task": name, "documents": [0, 1]})
    first = I.read_jsonl(job.bank_dir / "d_o.jsonl")[0]
    t("scorer.joint", lambda: Z.joint(s(), job.tok, first["text"][:256]), needs=("boot",), inputs={"d_o row": first["id"], "bytes": 256})

    def o_read():
        o = lib.model("O")
        if job.a.core == "real":
            out = Z.token_decode(o, lib.core.models.tokenizer_for("token_1b", o), x1)
        else:
            out = Z.decode(o, job.tok, x1)          # the fake's O is Bolmo-shaped, as `o_reads` reads it
        del o
        lib._models.pop("O")                       # O leaves the GPU and host memory here, as `o_reads` frees it in the round job
        lib._states.pop("O", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out
    t("scorer.token_decode_on_O", o_read, needs=("boot",), inputs={"item": x1["id"], "note": "token_decode on the real core, decode on a fake"})


def reader_process_tests(run: Runner, job) -> None:
    items = (job.dev + job.check)[:READER_COUNT]
    folder = job.work / "smoke_readers"
    folder.mkdir(parents=True, exist_ok=True)

    def against(n: int):
        model = lib._use(job.s)
        mine = [Z.decode(model, job.tok, x) for x in items]
        readers = J.Readers(job, n)
        theirs = readers.read(model, job.tok, job.s, items, "decode", folder, f"readers_{n}")
        readers.close()
        return {"workers": n - 1, **compare_rows(mine, theirs)}
    for n in (2, 4):
        run.test(f"readers.{n - 1}_workers_against_the_job", lambda n=n: against(n), needs=("boot",), inputs={"items": len(items), "processes": n})


def stage_a_tests(run: Runner, job, got: dict) -> None:
    """Stage A's reads in the job's order, through their own functions, then `stage_a` whole for the record."""
    t = run.test
    t("stageA.choose_readers", lambda: R1.choose_readers(job), needs=("boot",))
    t("stageA.refs", lambda: got.setdefault("refs", R1.refs(job)), needs=("stageA.choose_readers",), inputs="R1.S, R1.empty, R1.F, R1.F2 with --guards picks")
    t("stageA.published_1200", lambda: got.setdefault("pub", R1.published_1200(job)), needs=("boot",))
    pub = lambda: got["pub"]         # noqa: E731

    def bases():
        lib.known_s_rows(job.base_rows["dev"])
        out = R1.published_bases(job, pub())
        lib.known_s_rows(R1.rows_at(job, "bases", "S"))
        return out
    t("stageA.bases", bases, needs=("stageA.refs", "stageA.published_1200"))
    t("stageA.deciding_row_check", lambda: R1.deciding_row_check(job, pub()), needs=("stageA.bases",))
    t("stageA.keystones", lambda: got.setdefault("keys", R1.keystones(job)), needs=("stageA.bases",))
    t("stageA.A1_ulp", lambda: R1.ulp_read(job, {"published": (pub(), R1.rows_at(job, "bases", "S"), False), "dev": (job.dev, job.base_rows["dev"], False),
                                                "check": (job.check, job.rows_check["R1.S"], True)}), needs=("stageA.bases",))
    t("stageA.look2_comparison", lambda: R1.look2_comparison(job, pub()), needs=("stageA.bases",), inputs={"twin": job.a.twin})
    t("stageA.ieee_diagnostic", lambda: R1.rounding_diagnostic(job, pub()), needs=("stageA.bases",), inputs="2 items per task, the child under TRITON_F32_DEFAULT=ieee")
    t("stageA.O10_forced_first_divergence", lambda: R1.forced_first_divergence(job, pub()), needs=("stageA.bases",))
    t("stageA.O13_parse_swap", lambda: R1.parse_swap(job, pub()), needs=("stageA.bases",), inputs="S under F's parse and F under S's, on the F-right S-wrong items")
    t("stageA.first_error_table", lambda: R1.first_error_table(job, pub()), needs=("stageA.O10_forced_first_divergence",))
    t("stageA.delta_unchanged", lambda: R1.delta_unchanged(job.s, job.f), needs=("boot",))
    keys = lambda: got["keys"]       # noqa: E731
    t("stageA.A17_dare", lambda: got.setdefault("dare", R1.dare_read(job, pub(), keys())), needs=("stageA.keystones",))
    t("stageA.copy_set", lambda: got.setdefault("copy_set", R1.copy_set(job)), needs=("stageA.refs",))
    t("stageA.A18_attribution", lambda: got.setdefault("a18", R1.attribution_read(job, got["copy_set"])), needs=("stageA.copy_set",),
      inputs="one item, 64 neurons, in its default and ieee children")
    t("stageA.A2_copy_map", lambda: R1.copy_map(job, got["copy_set"], got["a18"]["check"]["attribution_offered"]), needs=("stageA.A18_attribution",),
      inputs="6 candidates on 4 items")
    t("stageA.A3_position_graft", lambda: R1.graft_read(job, pub()), needs=("stageA.bases",), inputs="with its check, 1 item per task")
    t("stageA.O17_body_split", lambda: R1.body_split_read(job, pub()), needs=("stageA.bases",),
      inputs="S with F's body attention tensors, and with its MLP tensors, on the cut published items")
    t("stageA.A4_scaling_fit", lambda: got.setdefault("scale", R1.scaling_read(job, keys())), needs=("stageA.keystones",), inputs="8 neurons, the job's fit steps")
    t("stageA.A5_direction", lambda: R1.direction_read(job), needs=("stageA.refs",), inputs="40 D_o documents")
    t("stageA.A6_gate_rows", lambda: got.setdefault("gate", R1.gate_read(job, pub(), keys())), needs=("stageA.keystones",), inputs={"planted": job.a.planted})
    t("stageA.A13_keystone", lambda: got.setdefault("keystone", R1.keystone_read(job)), needs=("stageA.keystones",))
    t("stageA.O1_O2", lambda: R1.opening_reads(job, pub()), needs=("stageA.bases",))
    t("stageA.published_reads", lambda: job.once("published_reads", lambda: R1.published_reads(job)), needs=("stageA.refs",),
      inputs="fold on the first 2 published documents of each task against look2's 2 items: fold_agree compares different items here, its value is not read")
    t("stageA.swaps", lambda: got.setdefault("swaps", R1.swaps(job)), needs=("stageA.refs",))
    t("stageA.alpha_all", lambda: R1.alpha_line(job, "all", M.PARTS), needs=("stageA.refs",), inputs="α 0.5 and 1.0")
    t("stageA.alpha_body", lambda: R1.alpha_line(job, "body", ["body"]), needs=("stageA.refs",), inputs="α 0.5 and 1.0")
    t("stageA.scalar", lambda: R1.scalar(job), needs=("stageA.refs",), inputs="2 candidates on 12 dev items")
    t("stageA.row", lambda: R1.row_reference(job), needs=("stageA.refs",))
    t("stageA.gains", lambda: R1.gains_reference(job, 10 ** 12, "all", job.fit_cfg()), needs=("stageA.refs",))
    t("stageA.forced_read", lambda: job.once("forced_reads", lambda: R1.forced_read(job, I.load_set(job.bank_dir / "published.jsonl"))),
      needs=("stageA.refs",), inputs="the 24 published items of the cut folder")
    t("stageA.rankings", lambda: got.setdefault("rank", A.Rankings(job.s, job.f, job.rungs[-1], job.a.device, seed=job.a.seed, items=None)), needs=("boot",))
    t("stageA.keep_curve", lambda: R1.keep_curve(job, got["rank"], job.rungs), needs=("stageA.rankings", "stageA.refs"), inputs={"rungs": job.rungs, "selectors": "svd, grad"})
    t("stageA.save_svd", lambda: R1.save_svd(job, got["rank"]), needs=("stageA.rankings",))
    t("stageA.layer_map", lambda: got.setdefault("layers", job.once("layer_map", lambda: R1.layer_map(job))), needs=("stageA.refs",), inputs="single 0, 1 and last 1, 2")
    t("stageA.A16_layer_line", lambda: R1.layer_line(job, got["layers"]), needs=("stageA.layer_map",))

    def slices():
        smallest = min(r for r in job.ladder if got["rank"].neurons("norm", r) is not None)
        return job.once("slice_keep", lambda: R1.slice_keep(job, got["rank"], smallest))
    t("stageA.slice_keep", slices, needs=("stageA.rankings", "stageA.refs"), inputs="one patch size, the smallest that holds a neuron")
    run.release(got, "rank")
    t("stageA.o_reads", lambda: job.once("o_reads", lambda: R1.o_reads(job)), needs=("stageA.refs",))
    t("stageA.neuron_map", lambda: job.once("neuron_map", lambda: R1.neuron_map(job)), needs=("stageA.A2_copy_map",), inputs="about 4 neurons, 50 documents per set")
    t("stageA.disagreement", lambda: R1.disagreement(job), needs=("boot",))
    t("stageA.rates", lambda: R1.rates(job), needs=("boot",))
    t("stageA.kl_line", lambda: R1.kl_line(job), needs=("boot",), inputs="8 D_o rows")
    t("stageA.A13_keystone_counts", lambda: R1.keystone_counts(job, got["keystone"]["keystones"], {"A17_dare": got["dare"], "A6_gate_rows": got["gate"],
                                                                                                    "A13_keystone": got["keystone"], "A4_scaling_fit": got["scale"]}),
      needs=("stageA.A17_dare", "stageA.A6_gate_rows", "stageA.A13_keystone", "stageA.A4_scaling_fit"))
    run.release(got, "dare", "gate", "keystone", "scale", "a18", "copy_set", "layers", "swaps")
    t("tool.top_contexts", lambda: lib.top_contexts(*next((r["layer"], r["neuron"]) for r in json.loads((job.root / "neurons_topk" / "neurons.json").read_text())["chosen"]),
                                                    model="S", k=3, root=str(job.root / "neurons_topk")), needs=("stageA.neuron_map",))
    pieces = [n for n in run.tests if n.startswith("stageA.")]
    t("stageA.whole", lambda: R1.stage_a(job), needs=tuple(pieces), inputs="stage_a: the record, the S50 read, the swap map and LESSONS.md, taking the saved reads")


def stage_b_tests(run: Runner, job) -> None:
    def rung_override():
        path = job.round_file("stage_a.json")
        a = json.loads(path.read_text())
        a["stage_b_rungs"] = [job.rungs[0]]
        path.write_text(json.dumps(a, indent=1, sort_keys=True, default=str))
        return a["stage_b_rungs"]
    t = run.test
    t("stageB.read_the_smoke_rung", rung_override, needs=("stageA.whole",), inputs="stage_a.json's stage_b_rungs set to the smoke's one patch size, in the smoke's own table")

    def setup():
        a = json.loads(job.round_file("stage_a.json").read_text())
        job.base = J.base_of(job.board_rows()["R1.S"])
        job.ensure_rows("R1.S", "R1.F")
        return a, job.fit_cfg(kl_line=a["kl_line"]), A.Rankings(job.s, job.f, job.rungs[-1], job.a.device, seed=job.a.seed)

    def fits():
        a, cfg, rank = setup()
        return R1.fit_rows(job, a["stage_b_rungs"][0], rank, cfg)

    def gains():
        a, cfg, _ = setup()
        s50 = a["s50"]["S50"] or a["stage_b_rungs"][-1]
        return {name: R1.gains_reference(job, cap, str(cap), cfg) for name, cap in (("cap", s50), ("cap10", R.caps_of(s50, job.ladder)[-1]))}
    t("stageB.fit_rows", fits, needs=("stageB.read_the_smoke_rung",), inputs="reset on each of the two selectors and the fit with no Δ, the job's fit steps")
    t("stageB.gains", gains, needs=("stageB.read_the_smoke_rung",))
    t("stageB.whole", lambda: R1.stage_b(job), needs=("stageB.fit_rows", "stageB.gains"), inputs="stage_b: F′ (the dense fit), freeze, stage_b.json, taking the saved fits")


def mount_tests(run: Runner, job, check_files: list) -> dict:
    t, paths = run.test, {}
    words = sorted({x["word_or_sentence"] for p in check_files for x in I.load_set(p)})
    t("mount.build_mount", lambda: paths.setdefault("mount", W.build_mount(job.root, 1, words)), needs=("stageB.whole",),
      inputs={"check words": len(words), "from": "the whole item-set folder's check files"})
    t("reader.R-A_inputs", lambda: reader_inputs(paths["mount"], job.out, job.root, "R-A", [str(p) for p in check_files]), needs=("mount.build_mount",))

    def r_b():
        mount = job.work / "mount_for_R-B"
        if mount.exists():
            shutil.rmtree(mount)
        shutil.copytree(paths["mount"], mount)
        (mount / "rounds" / "R1" / "DIAGNOSIS.md").write_text("# Reader run R-A\nA stand-in the GPU smoke test writes; no reader ran.\n")
        if not (mount / "lessons.jsonl").exists():
            W.append_jsonl(mount / "lessons.jsonl", {"id": "smoke", "claim": "a stand-in lesson the GPU smoke test writes"})
        return reader_inputs(mount, job.out, job.root, "R-B", [str(p) for p in check_files])
    t("reader.R-B_inputs", r_b, needs=("mount.build_mount",), inputs="a copy of the folder with a stand-in DIAGNOSIS.md and lessons row, which only a reader run and the round boundary write")
    return paths


def round2_tests(run: Runner, a, holder: dict) -> None:
    def boot2():
        b = copy.copy(a)
        holder["job2"] = J.Job(b, "round2", R2.ROUND)
        return {"check": len(holder["job2"].check)}
    t = run.test
    t("round2.boot", boot2, needs=("stageB.whole",))

    def refs2():
        job2 = holder["job2"]
        job2.bank(J.Cand("R2.S", ["reference:S"], ["closed-form"], "reference:S", state=job2.s, N=0))
        return job2.bank(J.Cand("R2.F", ["reference:F"], ["closed-form"], "reference:F", state=job2.f, N=A.all_entries(job2.s)))["G_check"]
    t("round2.references", refs2, needs=("round2.boot",))

    def one_cap():
        job2 = holder["job2"]
        freeze = json.loads((job2.root / "freeze2.json").read_text())
        cap = next(c for c in freeze["caps"] if freeze["p0"][str(c)])
        return R2.one_cap(job2, cap, freeze["p0"][str(cap)], freeze["kl_line"], R2.KEPT_ARMS, R2.KEPT_TWINS)
    t("round2.one_cap", one_cap, needs=("round2.references",), inputs="the first cap with a P0: the kept arms of 2026-11-09 and the default step's shuffled-support copy, the job's fit steps")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--twin", default=None, help="look2's stored decode rows of S and F, as round 1 takes them")
    ap.add_argument("--planted", default=None, help="look2's metrics.json, as round 1 takes it")
    ap.add_argument("--plant-failure", default=None, help="dry run only: the named test raises, the registered failing input of the runner")
    ap.add_argument("--dev-per-task", type=int, default=TINY_SETS["dev"], help="`dev` items per task in the cut folder; the copy-effect set needs "
                    "items F gets right and S wrong among them")
    ap.add_argument("--tests", default=None, help="comma list: run these tests and every test they need, the rest marked not selected")
    ap.add_argument("--lowrank-commit", default=LOWRANK_COMMIT, help="a stored low-rank commit for tool.term_effect and tool.term_reads: an S3 "
                    "prefix ending in /, or a local folder")
    ap.set_defaults(decode_procs=None)
    a = ap.parse_args()
    out, work = pathlib.Path(a.out), pathlib.Path(a.work)
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    full, small = work / "full_bank", work / "bank"
    for d in (full, small):
        if d.exists():
            shutil.rmtree(d)
    pull(a, full)
    counts = cut(full, small, a.dev_per_task)
    commit_dir = pathlib.Path(a.lowrank_commit)
    if a.lowrank_commit.startswith("s3://"):
        commit_dir = work / "lowrank_commit"
        J.s3("sync", a.lowrank_commit.rstrip("/") + "/", str(commit_dir), "--exclude", "*", "--include", "patch.json", "--include", "patch.safetensors",
             "--include", "patch_meta.json")
    check_files = sorted((full / "scorer").glob("check_r*.jsonl"))
    job_args = copy.copy(a)
    job_args.out, job_args.bank, job_args.bank_s3 = str(out / "job"), str(small), None
    run = Runner(out, a.plant_failure, {k: v for k, v in vars(a).items()}, a.tests.split(",") if a.tests else None)
    holder: dict = {}
    got: dict = {}
    def boot():
        holder["job"] = J.Job(job_args, "round1_A", R1.ROUND)
        return {"dev": len(holder["job"].dev), "check": len(holder["job"].check)}
    run.test("boot", boot, inputs={"cut": counts})
    job = holder.get("job")
    before = [getattr(mod, name) for mod, name, _, _ in TINY]

    def register() -> None:
        library_tests(run, job, got, commit_dir)
        scorer_tests(run, job, got)
        reader_process_tests(run, job)
        stage_a_tests(run, job, got)
        stage_b_tests(run, job)
        mount_tests(run, job, check_files)
        if not run.collecting:
            job.fold = None                          # the fold reader holds the working model of round 1's job
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        round2_tests(run, job_args, holder)
    with tiny():
        if job is not None:
            if run.only:
                run.collecting = True
                register()                           # names and needs only; nothing runs
                run.collecting = False
                run.selected = run.select()
                run.tests = {"boot": run.tests["boot"]}
            register()
    assert [getattr(mod, name) for mod, name, _, _ in TINY] == before, "tiny() did not restore every size"
    run.held_at_end = sorted(k for k in got if k != "items")
    counts_now = run.counts()
    run.status = "failed" if counts_now["failed"] or job is None else "finished"
    run.save()
    print(f"[smoke] {counts_now}", flush=True)
    if run.status == "failed":
        print("BYTEGRAFT_GPU_SMOKE_FAILED", flush=True)
        sys.exit(1)
    print("BYTEGRAFT_GPU_SMOKE_OK", flush=True)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
