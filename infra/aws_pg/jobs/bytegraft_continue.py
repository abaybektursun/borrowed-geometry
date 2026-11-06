"""BYTEGRAFT class N continuations and `default_replay` (SPEC.md §8, §10, §9.3).

    ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_continue --type g6e.2xlarge --budget-min 300 --weights ... \
        --s3-prefix results/bytegraft/R3/N.fit_swap.1/1 --json --detach \
        --args " --out /work/out --season 1 --bank-s3 s3://.../bank/season_1/ --board-s3 s3://.../board/ --round 3 --run N.fit_swap.1 \
                 --method fit_swap --run-seed 1 --cap 1000000 --start-entry R2.1000000.masked_kl_anchor --eta 1.4 --f 2.4"

Same start, cap and seconds as an editor run, on the same meter: this job holds the scorer of `bytegraft_scorer.py` in its own process,
so `check` goes through the same rounding and the 3-call limit, `commit` through the same fresh-process replay, and every step is
charged by clock. The recipe reads its top 3 by `dev` through 3 `check` calls and commits the leader. Methods:

    fit_swap, drop_grow     the 2 frozen methods of the round 3 block, a seed each
    default_replay          §10: fit, prune, gains from P0, 3 × f GPU-h per cap
    prune_ddmin, prune_gates
    reduce                  round 5's start: `prune` down to --cap

Records land in `--out` in the shape of an editor run: `commits/<n>/`, `manifest.jsonl`, `check/<n>/`, `meter.json`, `result.json`, plus
`run.json` and `candidates.jsonl`. `bytegraft_reads --mode run` puts the entry on the board.

Fail loud: no try/except that hides an error, no fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import time

from infra.aws_pg.jobs import bytegraft_bank as J
from infra.aws_pg.jobs import bytegraft_editor as ED
from infra.pg import bytegraft_arms as A
from infra.pg import bytegraft_lib as lib
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_scorer as SC

SEARCH_ITEMS = 400          # §8: search reads start at 400 `dev` items, stratified by task
ITERATIVE = ("fit_swap", "drop_grow")
METHODS = (*ITERATIVE, "default_replay", "prune_ddmin", "prune_gates", "reduce")
REPLAY_GPU_H = 3.0          # §10, × f, per cap
COMMIT_ROOM = 3.5           # a commit's replay takes a fresh load and a full `dev`, against one search read
STOP_MARGIN_MIN = 15        # as `bytegraft_editor --stop-margin-min`


class Run:
    """The scorer, the working patches, and the clock. A step is charged from the moment the last one ended."""

    def __init__(self, job, a, cap: int, seconds: float):
        self.job, self.a = job, a
        out = pathlib.Path(a.out) / "run"
        private = pathlib.Path(a.work) / "private"
        self.outbox = pathlib.Path(a.work) / "outbox"
        for d in (out, private, self.outbox):
            d.mkdir(parents=True, exist_ok=True)
        check = private / "check.jsonl"
        shutil.copyfile(job.bank_dir / "scorer" / f"check_r{a.round}.jsonl", check)
        start_dir = private / "start"
        job.start_patch.write(start_dir)
        config = private / "config.json"
        cfg = ED.run_config(run=a.run, attempt=1, out=out, private=private / "scorer", outbox=self.outbox, config_path=config, goal={}, cap=cap, core=a.core,
                            backend="script", dev=str(job.bank_dir / "dev.jsonl"), start_patch=str(start_dir), check={"file": str(check)}, kernel={},
                            python=[sys.executable], env=dict(os.environ), deadline_epoch=time.time() + 60 * (a.budget_min - STOP_MARGIN_MIN), f=a.f, eta=a.eta,
                            ladder_best=a.ladder_best, device=a.device, gpu_sampler=False)
        cfg["limits"]["seconds"] = seconds
        config.write_text(json.dumps(cfg))
        self.cfg = cfg
        self.scorer = SC.Scorer(cfg)
        self.out = out
        self.names = 0
        self.t = time.time()
        self.search_s = 0.0

    def call(self, op: str, **kw) -> dict:
        reply = self.scorer.handle({"op": op, **kw})
        assert reply["ok"], reply
        return reply

    def charge(self) -> None:
        now = time.time()
        self.call("charge", seconds=now - self.t)
        self.t = now

    def left(self) -> float:
        return self.scorer.limits["seconds"] - self.scorer.meter["seconds"]

    def save(self, patch: M.Patch) -> str:
        self.names += 1
        return lib.save_patch(patch, f"c{self.names}")

    def finish(self, reason: str) -> dict:
        return self.call("final", reason=reason)["result"]


def search_score(job, items: list):
    """C on the search items. One patch is read once, since `fit_swap` and the loop both ask for it."""
    last = {"patch": None, "value": None}

    def score(patch) -> float:
        if last["patch"] is not patch:
            t0 = time.time()
            last.update(patch=patch, value=lib.score_dev(patch, items)["totals"]["C"])
            job.count("dev_search", len(items), t0)
        return last["value"]
    return score


def iterate(run: Run, stream, score, base: float) -> list:
    """Takes fits until the seconds left would not hold one more fit and a commit. Returns candidates, best first."""
    out = []
    for patch, record in stream:
        t0 = time.time()
        value = score(patch)
        run.search_s = max(run.search_s, time.time() - t0)
        name = run.save(patch)
        out.append({"name": name, "score": value, "N": patch.size(), "stopped": record.get("stopped")})
        with open(run.out / "candidates.jsonl", "a") as f:
            f.write(json.dumps(out[-1]) + "\n")
        step_s = time.time() - run.t
        run.charge()
        if run.left() < step_s + COMMIT_ROOM * run.search_s or time.time() >= run.cfg["deadline_epoch"]:
            break
    return sorted(out, key=lambda c: (-c["score"], c["N"], c["name"]))


def leader_of(shown: list) -> dict:
    return max(shown, key=lambda c: (c["shown"], c["score"]))


def read_and_commit(run: Run, candidates: list, base: float) -> dict:
    """§8: the top 3 by `dev` through 3 `check` calls, then a commit of the leader. Ties go to the `dev` read."""
    shown = []
    for c in candidates[:run.cfg["limits"]["checks"]]:
        reply = run.call("check", patch=c["name"])
        shown.append({**c, "shown": reply["totals"]["C"]})
    leader = leader_of(shown)
    run.t = time.time()
    run.call("commit", patch=leader["name"], forecast=leader["score"] - base, evidence=f"recipe {run.a.method}, seed {run.a.run_seed}, leader of {len(shown)} check reads")
    return leader


def commit_only(run: Run, patch: M.Patch, base: float, score) -> dict:
    name = run.save(patch)
    value = score(patch)
    run.charge()
    run.call("commit", patch=name, forecast=value - base, evidence=f"recipe {run.a.method}")
    return {"name": name, "score": value, "N": patch.size()}


def run_method(job, run: Run, a, begin: M.Patch, cap: int) -> dict:
    items = lib._stratified(SEARCH_ITEMS)
    cfg = {**job.fit_cfg(), "lr": a.lr, "read_dev": None}
    score = search_score(job, items)
    base = score(begin)
    if a.method in ITERATIVE:
        stream = A.drop_grow(begin, job.s, cfg, a.run_seed) if a.method == "drop_grow" else A.fit_swap(begin, job.s, cfg, a.run_seed, score)
        return read_and_commit(run, iterate(run, stream, score, base), base)
    if a.method == "default_replay":
        leader = iterate(run, A.default_replay(begin, job.s, cap, job.shapes, cfg, items), score, base)[0]
        run.t = time.time()
        run.call("commit", patch=leader["name"], forecast=leader["score"] - base, evidence="recipe default_replay")
        return leader
    if a.method == "reduce":
        patch, log = A.reduce_to(begin, job.s, cap, items)
        (run.out / "reduce.json").write_text(json.dumps(log, default=str))
    else:
        patch, log = lib.prune(begin, a.method.removeprefix("prune_"), items=items)
        (run.out / "prune.json").write_text(json.dumps(log, default=str))
    return commit_only(run, patch, base, score)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    J.add_args(ap)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--run-seed", type=int, default=1)
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--start-entry", required=True, help="board id of the patch to start from")
    ap.add_argument("--eta", type=float, required=True, help="Ladder step, SPEC 5.4")
    ap.add_argument("--ladder-best", type=float, default=None)
    ap.add_argument("--f", type=float, required=True, help="L40S slowdown from J0b")
    ap.add_argument("--seconds", type=float, default=None, help="kernel seconds; default 7200 × f, or 3 h × f for default_replay")
    ap.add_argument("--lr", type=float, default=1e-5, help="round 2's best LR at this cap")
    ap.add_argument("--budget-min", type=float, required=True, help="the same value given to pg run")
    a = ap.parse_args()
    seconds = a.seconds or (REPLAY_GPU_H * 3600 * a.f if a.method == "default_replay" else 7200.0 * a.f)
    job = J.Job(a, f"continue_{a.method}", a.round)
    job.start_patch = job.patch_of(a.start_entry)
    run = Run(job, a, a.cap, seconds)
    A.start(job.start_patch)
    leader = run_method(job, run, a, job.start_patch, a.cap)
    result = run.finish("recipe")
    (run.out / "run.json").write_text(json.dumps({"run": a.run, "method": a.method, "seed": a.run_seed, "cap": a.cap, "start": a.start_entry, "seconds": seconds,
                                                              "recipe_blob": job.blob, "leader": leader, "result": result}, indent=1, default=str))
    job.dump(status="finished", run=a.run, committed=leader["name"], meter=run.scorer.meter)
    print("BYTEGRAFT_CONTINUE_OK", a.method)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
