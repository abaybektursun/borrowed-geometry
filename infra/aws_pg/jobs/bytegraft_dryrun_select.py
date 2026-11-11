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
    """The service end to end: start-up products, requests through the client, the budget, the baselines, stop.json; then the idle limit."""
    fx = files(tmp)
    store_dir = tmp / "store"
    out = store_dir / "out"                                          # as run_job.sh uploads --out to <prefix>/out (the client reads out/alive)
    proc = job(fx, "serve", out, ["--dev", str(fx["root"] / "dev.jsonl"), "--store", str(store_dir), "--idle-s", "120"], wait=False)
    t0 = time.time()
    while not (out / "references.json").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the service did not finish its start-up"
        time.sleep(1)
    store = BC.Folder(store_dir)
    ranks = json.loads((out / "rankings.json").read_text())
    planted = [[4, 5], [10, 11]]
    r1 = C.ask(store, "agent_a", [planted, planted, [[0, 0], [0, 0]], [[L, 0] for L in range(16)] + [[0, 1]], ranks["gradient"]["top16"]])
    res = r1["results"]
    check("select service: a request answers each set with score, share and the requester's running count; the same set twice gives the "
          "same score; a set with a repeated head and one of 17 heads come back with the reason and are not counted",
          res[0]["score"] == res[1]["score"] and [r.get("count") for r in res] == [1, 2, None, None, 3] and "error" in res[2] and "at most 16" in res[3]["error"]
          and 0.0 <= res[0]["share"] <= 1.0, res)
    r2 = C.ask(store, "agent_b", [[[L, h]] for L in range(4) for h in range(15)])
    r3 = C.ask(store, "agent_b", [planted])
    check("select service: a requester's 61st set is refused (the budget of 60), the first 60 scored", r2["used"] == 60 and len([r for r in r2["results"] if "score" in r]) == 60
          and "refused" in r3["results"][0] and r3["used"] == 60, (r2["used"], r3))
    base = C.baselines(store)
    store.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    log = [json.loads(z) for z in (out / "scored.jsonl").read_text().splitlines()]
    per = {k: sum(z["requester"] == k for z in log) for k in ("reference", "agent_a", "agent_b", "random", "surrogate")}
    refs = json.loads((out / "references.json").read_text())
    ev = (out / "evidence.csv").read_text().splitlines()
    check("select service: exits 0 on stop.json with its marker; known answers 1 to 3 true; the evidence table has 256 rows and its README; "
          "the gradient, direct-effect and single-head top 16; the 258 reference sets logged as reference, all 256 heads above no heads "
          "(exactly 0); every scored set logged with its requester (agent_a 3, agent_b 60, random 60, surrogate 60)",
          proc.returncode == 0 and "BYTEGRAFT_SELECT_SERVE_OK stopped: stop.json" in so and all(m["steps"]["summary"]["gates"].values())
          and len(m["steps"]["summary"]["gates"]) == 3 and len(ev) == 257 and (out / "evidence_README.md").exists()
          and all(len(ranks[k]["top16"]) == 16 for k in ("gradient", "direct_effect")) and len(json.loads((out / "rankings.json").read_text())["single_head"]["top16"]) == 16
          and per == {"reference": 258, "agent_a": 3, "agent_b": 60, "random": 60, "surrogate": 60} and refs["none"]["score"] == 0.0
          and refs["all_256"]["score"] > 0, (per, so[-500:], se[-2000:]))
    check("select baselines: random's final set is its best of 60 by fit score; the surrogate's is chosen by the stated rule from its 60; "
          "both deterministic in their seed (the same draws again)", base["random"]["scored"] == 60 and base["surrogate"]["scored"] == 60
          and base["random"]["fit_score"] == max(z["score"] for z in log if z["requester"] == "random")
          and base["surrogate"]["fit_score"] == max(z["score"] for z in log if z["requester"] == "surrogate")
          and C.draw(C.np.random.default_rng([C.SEED, 1])) == log[[z["requester"] for z in log].index("random")]["set"], base["surrogate"]["final_rule"])
    idle_out = tmp / "store_idle" / "out"
    ri = job(fx, "serve", idle_out, ["--dev", str(fx["root"] / "dev.jsonl"), "--store", str(tmp / "store_idle"), "--idle-s", "1"])
    check("select service: with no request it ends at its idle limit, exit 0", ri.returncode == 0 and "idle: no request" in ri.stdout, ri.stderr[-2000:])
    return {"fx": fx, "ranks": json.loads((out / "rankings.json").read_text()), "base": base}


def test_final(tmp: pathlib.Path, svc: dict) -> None:
    fx, ranks, base = svc["fx"], svc["ranks"], svc["base"]
    sets = {"agent_a": {"set": ranks["gradient"]["top16"], "fit_score": 1.0}, "agent_b": {"set": [[4, 5], [10, 11]], "fit_score": 2.0},
            "random": base["random"], "surrogate": base["surrogate"], "gradient_top16": {"set": ranks["gradient"]["top16"]},
            "direct_top16": {"set": ranks["direct_effect"]["top16"]}, "all_256": {"set": "all"}, "none": {"set": []},
            "single_top16": {"set": ranks["single_head"]["top16"]}}
    (fx["root"] / "final_sets.json").write_text(json.dumps(sets))
    out = tmp / "final" / "out"
    res = job(fx, "final", out, ["--final-sets", str(fx["root"] / "final_sets.json"), "--join4-from", str(fx["root"] / "j4.jsonl")])
    m = json.loads((out / "metrics.json").read_text())
    st = m["steps"]
    r = st.get("results", {}).get("select", {}).get("strict", {})
    rows = [json.loads(z) for z in (out / "decodes.jsonl").read_text().splitlines()] if (out / "decodes.jsonl").exists() else []
    check("select final: exits 0 with its marker; known answers 1 (all 256 heads reproduce join_4's deciding texts) and 2 (no heads "
          "reproduce main alone's) true; the three sentences in their frozen words; every method's accuracy; rows for the seven decoded sets",
          res.returncode == 0 and "BYTEGRAFT_SELECT_FINAL_OK" in res.stdout and len(st["summary"]["gates"]) == 2 and all(st["summary"]["gates"].values())
          and r["A_vs_BB"] in (SEL.ABOVE, SEL.BELOW, SEL.LEVEL) and set(r["accuracy"]) == set(SEL.FINAL_NAMES)
          and {z["condition"] for z in rows} == {f"{n}" for n in SEL.FINAL_NAMES if n not in ("all_256", "none")} and "[select final] agent_a" in res.stdout,
          (r, res.stderr[-3000:]))
    j4 = [json.loads(z) for z in (fx["root"] / "j4.jsonl").read_text().splitlines()]
    j4[0]["generated"] = j4[0]["generated"][:-1] + "x"
    (fx["root"] / "j4_bad.jsonl").write_text("".join(json.dumps(z) + "\n" for z in j4))
    out2 = tmp / "final_bad" / "out"
    res2 = job(fx, "final", out2, ["--final-sets", str(fx["root"] / "final_sets.json"), "--join4-from", str(fx["root"] / "j4_bad.jsonl")])
    m2 = json.loads((out2 / "metrics.json").read_text())
    check("select final registered input: a stored deciding row that differs stops the job at known answer 1", res2.returncode != 0 and m2["status"] == "stopped: known answer 1", m2["status"])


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
