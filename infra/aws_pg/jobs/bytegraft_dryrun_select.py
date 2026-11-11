"""BYTEGRAFT `select_1` dry run (`bytegraft_select.py`, `bytegraft_select_client.py`) on the join dry run's fakes (`diff_core`: F's two
planted heads make `main` write 'Q'). Fit and test items are CUTE word-edit prompts built by the bank's `word_items`, with gold "QQ", so
`main` alone departs at the first token and F writes it. No weights, no GPU, no network.
    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_select [--out <dir>]
The service runs as a process with a local folder as its store; the test is its client (requests, the budget, an invalid set, the same
set twice, both baselines, stop.json), then the idle limit, then the final job and its registered failing input. Prints
BYTEGRAFT_DRYRUN_SELECT_OK.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
from infra.aws_pg.jobs import bytegraft_dryrun_join as D
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, check
from infra.pg import bytegraft_bench_client as BC
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_score as Z
from infra.pg import bytegraft_select_client as C

REPO = pathlib.Path(__file__).resolve().parents[3]
CORE = "infra.aws_pg.jobs.bytegraft_dryrun_join:diff_core"
DEV = ("The dog ran home.", "A cat sat on the mat.", "We like warm bread.")
TEST = ("She sang a long song.", "He read the old map.")


def edit_items(name: str, sentences) -> list:
    mt, md = I.moses()
    return [dict(x, gold="QQ") for x in I.word_items(name, list(sentences), "dry", name, ["apple", "river"], mt, md) if x["task"] in SEL.EDIT]


def files(tmp: pathlib.Path) -> dict:
    """dev and published sets, join_3-like rows (main alone) and metrics, join_4-like rows (the deciding join), all from the fakes."""
    root = tmp / "files"
    root.mkdir(parents=True)
    dev, test = edit_items("dev", DEV), edit_items("published", TEST)
    I.write_set(root / "dev.jsonl", dev)
    I.write_set(root / "published.jsonl", test)
    lib = D.boot(tmp, "diff_core", D.dev_items())
    J = D.joiner(lib)
    r3, r4 = [], []
    for x in test:
        sx = BJ.strictify(x, Z)
        for c, dst in (("O", r3), ("deciding", r4)):
            r = J.decode(sx, c)
            dst.append({"id": x["id"], "task": x["task"], "condition": c, "generated": r["generated"], "correct": r["correct"], "tokens": r["tokens"],
                        "stop": r["stop"]})
            J.memo.clear()
    (root / "j3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r3))
    (root / "j4.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r4))
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in test]}}}))
    return {"root": root, "dev": dev, "test": test}


def job(fx: dict, mode: str, out: pathlib.Path, extra: list, wait: bool = True):
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_select", "--mode", mode, "--core", CORE, "--out", str(out), "--work", str(out.parent / f"work_{out.name}"),
           "--published", str(fx["root"] / "published.jsonl"), "--items-from", str(fx["root"] / "j3.jsonl"), "--ids-from", str(fx["root"] / "j3_metrics.json"),
           "--per-task", "2"] + extra
    kw = {"cwd": REPO, "env": {**os.environ, "PYTHONPATH": str(REPO)}, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    return subprocess.run(cmd, **kw) if wait else subprocess.Popen(cmd, **kw)


def test_service(tmp: pathlib.Path) -> dict:
    """The service end to end in its three places (public store, private run prefix, evidence copy), the test as its client: requests, the
    budget, an invalid set, the same set twice, refused requesters, `used`, both baselines, stop.json; then the idle limit."""
    fx = files(tmp)
    public, run, evid = tmp / "public", tmp / "run", tmp / "evidence"
    out = run / "out"                                                # as run_job.sh uploads --out to <run prefix>/out (liveness: out/alive)
    serve_args = lambda pub, ctl, ev, idle: ["--dev", str(fx["root"] / "dev.jsonl"), "--store", str(pub), "--control", str(ctl), "--evidence-to", str(ev), "--idle-s", idle]  # noqa: E731
    proc = job(fx, "serve", out, serve_args(public, run, evid, "120"), wait=False)
    t0 = time.time()
    while not (out / "references.json").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the service did not finish its start-up"
        time.sleep(1)
    store, rs = BC.Folder(public), BC.Folder(run)
    ranks = json.loads((out / "rankings.json").read_text())
    planted = [[4, 5], [10, 11]]
    res = C.ask(store, "agent_a", [planted, planted, [[0, 0], [0, 0]], [[L, 0] for L in range(16)] + [[0, 1]], ranks["gradient"]["top16"]], rs)["results"]
    check("select service: a request answers each set with score, share and the requester's running count; the same set twice gives the "
          "same score and counts twice; a set with a repeated head and one of 17 heads come back with the reason and are not counted",
          res[0]["score"] == res[1]["score"] and [r.get("count") for r in res] == [1, 2, None, None, 3] and "error" in res[2] and "at most 16" in res[3]["error"]
          and 0.0 <= res[0]["share"] <= 1.0, res)
    r2 = C.ask(store, "agent_b", [[[L, h]] for L in range(4) for h in range(15)], rs)
    r3 = C.ask(store, "agent_b", [planted], rs)
    check("select service: a registered requester's 61st set is refused (the budget of 60), the first 60 scored; `used` reads 60 for agent_b "
          "and 3 for agent_a", r2["used"] == 60 and len([r for r in r2["results"] if "score" in r]) == 60 and "refused" in r3["results"][0]
          and r3["used"] == 60 and C.used(store, "agent_b") == 60 and C.used(store, "agent_a") == 3, (r2["used"], r3))
    r4, r5 = C.ask(store, "agent_c", [planted], rs), C.ask(store, "reference", [[list(p) for p in [(L, h) for L in range(16) for h in range(16)]]], rs)
    check("select service: a request from a name outside agent_a, agent_b, random, surrogate is refused and logged, and so is one named "
          "reference (its sets are scored only in process); neither gets a score", "refused" in r4 and "refused" in r5 and "results" not in r4
          and "results" not in r5, (r4, r5))
    base = C.baselines(store, rs)
    rs.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    log = [json.loads(z) for z in (out / "scored.jsonl").read_text().splitlines()]
    refused = [json.loads(z) for z in (out / "refused.jsonl").read_text().splitlines()]
    per = {k: sum(z["requester"] == k for z in log) for k in ("reference", "agent_a", "agent_b", "agent_c", "random", "surrogate")}
    refs = json.loads((out / "references.json").read_text())
    ev = (out / "evidence.csv").read_text().splitlines()
    pub_root = sorted(p.name for p in public.iterdir())
    check("select service: exits 0 on stop.json (read from the private prefix) with its marker; known answers 1 to 3 true; the evidence "
          "table (256 rows, README) also in the third place; the three top-16 lists; 258 reference sets, none exactly 0, all 256 above it; "
          "every scored set logged with its requester, the refused names logged apart; the public store holds requests/ and responses/ only",
          proc.returncode == 0 and "BYTEGRAFT_SELECT_SERVE_OK stopped: stop.json" in so and all(m["steps"]["summary"]["gates"].values())
          and len(m["steps"]["summary"]["gates"]) == 3 and len(ev) == 257 and (out / "evidence_README.md").exists()
          and (evid / "evidence.csv").read_text() == (out / "evidence.csv").read_text() and (evid / "evidence_README.md").exists()
          and all(len(ranks[k]["top16"]) == 16 for k in ("gradient", "direct_effect")) and len(json.loads((out / "rankings.json").read_text())["single_head"]["top16"]) == 16
          and per == {"reference": 258, "agent_a": 3, "agent_b": 60, "agent_c": 0, "random": 60, "surrogate": 60} and refs["none"]["score"] == 0.0
          and refs["all_256"]["score"] > 0 and [z["requester"] for z in refused] == ["agent_c", "reference"] and pub_root == ["requests", "responses"]
          and "relative logit effect" in (out / "evidence_README.md").read_text(), (per, pub_root, so[-500:], se[-2000:]))
    check("select baselines: random's final set is its best of 60 by fit score; the surrogate's is chosen by the stated rule from its 60; "
          "both deterministic in their seed (the same draws again)", base["random"]["scored"] == 60 and base["surrogate"]["scored"] == 60
          and base["random"]["fit_score"] == max(z["score"] for z in log if z["requester"] == "random")
          and base["surrogate"]["fit_score"] == max(z["score"] for z in log if z["requester"] == "surrogate")
          and C.draw(C.np.random.default_rng([C.SEED, 1])) == log[[z["requester"] for z in log].index("random")]["set"], base["surrogate"]["final_rule"])
    ri = job(fx, "serve", tmp / "run_idle" / "out", serve_args(tmp / "public_idle", tmp / "run_idle", tmp / "evidence_idle", "1"))
    check("select service: with no request it ends at its idle limit, exit 0", ri.returncode == 0 and "idle: no request" in ri.stdout, ri.stderr[-2000:])
    return {"fx": fx, "ranks": ranks, "base": base, "scored": out / "scored.jsonl", "log": log}


def final_args(fx: dict, sets_path: pathlib.Path, scored: pathlib.Path, j4: str = "j4.jsonl", extra: list = ()) -> list:
    return ["--final-sets", str(sets_path), "--scored-from", str(scored), "--join4-from", str(fx["root"] / j4)] + list(extra)


def test_final(tmp: pathlib.Path, svc: dict) -> None:
    fx, ranks, base, scored, log = svc["fx"], svc["ranks"], svc["base"], svc["scored"], svc["log"]
    sets = {"agent_a": {"set": [[4, 5], [10, 11]]}, "agent_b": {"set": [[0, 0]]}, "random": base["random"], "surrogate": base["surrogate"],
            "gradient_top16": {"set": ranks["gradient"]["top16"]}, "direct_top16": {"set": ranks["direct_effect"]["top16"]}, "all_256": {"set": "all"},
            "none": {"set": []}, "single_top16": {"set": ranks["single_head"]["top16"]}}
    sp = fx["root"] / "final_sets.json"
    sp.write_text(json.dumps(sets))
    out = tmp / "final" / "out"
    res = job(fx, "final", out, final_args(fx, sp, scored))
    st = json.loads((out / "metrics.json").read_text())["steps"]
    r = st.get("results", {}).get("select", {}).get("strict", {})
    rows = [json.loads(z) for z in (out / "decodes.jsonl").read_text().splitlines()] if (out / "decodes.jsonl").exists() else []
    check("select final: exits 0 with its marker; the scored-log gates 3 to 5 and known answers 1 and 2 true; A against BB in GRAFT's words, "
          "A against each ranking in its own words without 'at equal evaluations'; every method's accuracy; rows for the seven decoded sets",
          res.returncode == 0 and "BYTEGRAFT_SELECT_FINAL_OK" in res.stdout and len(st["summary"]["gates"]) == 5 and all(st["summary"]["gates"].values())
          and r["A_vs_BB"] in (SEL.ABOVE, SEL.BELOW, SEL.LEVEL) and r["A_vs_gradient"] in (SEL.GRAD_ABOVE, SEL.GRAD_BELOW, SEL.LEVEL)
          and r["A_vs_direct"] in (SEL.DIRECT_ABOVE, SEL.DIRECT_BELOW, SEL.LEVEL) and "equal evaluations" not in r["A_vs_gradient"] + r["A_vs_direct"]
          and set(r["accuracy"]) == set(SEL.FINAL_NAMES) and {z["condition"] for z in rows} == set(SEL.DECODED), (r, res.stderr[-3000:]))
    pa, pb = tmp / "final_a" / "out", tmp / "final_b" / "out"
    ra = job(fx, "final", pa, final_args(fx, sp, scored, extra=["--names", ",".join(SEL.FIRST_PART)]))
    rb = job(fx, "final", pb, final_args(fx, sp, scored, extra=["--names", ",".join(n for n in SEL.DECODED if n not in SEL.FIRST_PART)]))
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_select", "--mode", "combine", "--out", str(tmp / "combine" / "out"), "--work", str(tmp / "work_combine"),
           "--published", str(fx["root"] / "published.jsonl"), "--items-from", str(fx["root"] / "j3.jsonl"), "--ids-from", str(fx["root"] / "j3_metrics.json"),
           "--per-task", "2", "--parts", f"{pa / 'decodes.jsonl'},{pb / 'decodes.jsonl'}"] + final_args(fx, sp, scored)
    rc = subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True)
    rcm = json.loads((tmp / "combine" / "out" / "metrics.json").read_text())["steps"]["results"]["select"] if rc.returncode == 0 else {}
    check("select final as two jobs: each part exits 0 with its decodes; combine (no model) gives the same sentences and accuracies as the "
          "single job", ra.returncode == 0 and rb.returncode == 0 and rc.returncode == 0 and "BYTEGRAFT_SELECT_COMBINE_OK" in rc.stdout
          and rcm.get("strict") == st["results"]["select"]["strict"] and rcm.get("lenient") == st["results"]["select"]["lenient"], (rc.stderr[-2000:], ra.stderr[-500:]))
    bad = {}
    lines = scored.read_text().splitlines()
    for key, text, sets_ in (("3", lines + [json.dumps({**log[0], "requester": "agent_c"})], sets),
                             ("4", lines + [json.dumps(next(z for z in log if z["requester"] == "agent_a"))] * 58, sets),
                             ("5a", lines, {**sets, "agent_a": {"set": [[1, 1]]}}),
                             ("5b", lines, {**sets, "random": {**sets["random"], "fit_score": sets["random"]["fit_score"] + 1.0}})):
        lp, sp2 = fx["root"] / f"scored_{key}.jsonl", fx["root"] / f"sets_{key}.json"
        lp.write_text("\n".join(text) + "\n")
        sp2.write_text(json.dumps(sets_))
        rr = job(fx, "final", tmp / f"final_{key}" / "out", final_args(fx, sp2, lp))
        bad[key] = (rr.returncode, json.loads((tmp / f"final_{key}" / "out" / "metrics.json").read_text())["status"])
    j4 = [json.loads(z) for z in (fx["root"] / "j4.jsonl").read_text().splitlines()]
    j4[0]["generated"] = j4[0]["generated"][:-1] + "x"
    (fx["root"] / "j4_bad.jsonl").write_text("".join(json.dumps(z) + "\n" for z in j4))
    r1 = job(fx, "final", tmp / "final_bad" / "out", final_args(fx, sp, scored, j4="j4_bad.jsonl"))
    bad["1"] = (r1.returncode, json.loads((tmp / "final_bad" / "out" / "metrics.json").read_text())["status"])
    check("select final registered inputs, each a stop before any decode but the last: a requester outside the four and reference (3); a "
          "method above 60 scored sets (4); an agent's final set that is not one of its own scored sets (5); random's stated fit score unlike "
          "its logged one (5); a stored deciding row that differs (1)", all(rc_ != 0 for rc_, _ in bad.values())
          and {k: v for k, (_, v) in bad.items()} == {"3": "stopped: known answer 3", "4": "stopped: known answer 4", "5a": "stopped: known answer 5",
                                                      "5b": "stopped: known answer 5", "1": "stopped: known answer 1"}, bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_select", a.out)
    svc = test_service(tmp)
    test_final(tmp, svc)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_SELECT_OK")


if __name__ == "__main__":
    main()
