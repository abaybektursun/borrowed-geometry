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
import collections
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
FRESH = ("Birds fly south now.", "Our team won today.")


def edit_items(name: str, sentences) -> list:
    mt, md = I.moses()
    return [dict(x, gold="QQ") for x in I.word_items(name, list(sentences), "dry", name, ["apple", "river"], mt, md) if x["task"] in SEL.EDIT]


def files(tmp: pathlib.Path) -> dict:
    """dev and published sets, join_3-like rows (main alone) and metrics, join_4-like rows (the deciding join), all from the fakes."""
    root = tmp / "files"
    root.mkdir(parents=True)
    dev, test, fresh = edit_items("dev", DEV), edit_items("published", TEST), edit_items("fresh", FRESH)
    I.write_set(root / "dev.jsonl", dev)
    I.write_set(root / "published.jsonl", test + fresh)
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
    p1 = []
    for x in fresh:                                                  # pair_1's main-alone rows on its fresh items, strict
        r = J.decode(BJ.strictify(x, Z), "O")
        p1.append({"id": x["id"], "task": x["task"], "condition": "O", "generated": r["generated"], "correct": r["correct"], "tokens": r["tokens"], "stop": r["stop"]})
        J.memo.clear()
    (root / "pair1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in p1))
    (root / "pair1_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in fresh]}}}))
    return {"root": root, "dev": dev, "test": test, "fresh": fresh}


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
    check("select service: a registered requester's 61st set is refused (the budget of 60), the first 60 scored; `used` reads 60 of 60 for agent_b "
          "and 3 of 60 for agent_a, the limit taken from the service's responses, and no limit before any response", r2["used"] == 60 and len([r for r in r2["results"] if "score" in r]) == 60 and "refused" in r3["results"][0]
          and r3["used"] == 60 and C.used(store, "agent_b") == (60, 60) and C.used(store, "agent_a") == (3, 60) and C.used(store, "random") == (0, None), (r2["used"], r3))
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
    return {"fx": fx, "ranks": ranks, "base": base, "scored": out / "scored.jsonl", "log": log, "out": out}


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
    svc.update(sets_path=sp, decodes=out / "decodes.jsonl", final_st=st, sets=sets)


def test_final_rest(tmp: pathlib.Path, svc: dict) -> None:
    """select_1's final read as two jobs with combine, and its registered inputs (not needed by select_2 or select_3)."""
    fx, scored, log, sp, st, sets = svc["fx"], svc["scored"], svc["log"], svc["sets_path"], svc["final_st"], svc["sets"]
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


# ------------------------------------------------------------------------------------------------ select_2
def synthetic_table() -> list:
    rows = []
    for L in range(16):
        for h in range(16):
            i = 16 * L + h
            r = {"layer": L, "head": h, "direct_effect": float(i), "diff_norm": float(255 - i), "F_out_norm": float(h == 3), "main_out_norm": float(h == 7)}
            for c, hh in zip(C.COLS, (0, 1, 2, 4, 5)):
                r[f"F_{c}"], r[f"main_{c}"] = float(h == hh), 0.0
            rows.append(r)
    return rows


def test_scripted() -> None:
    """The ten rankings on a synthetic table; both arms on a fake scorer: no set scored twice, exactly 60 each, deterministic."""
    rows = synthetic_table()
    got = C.rankings(rows)
    col = lambda hh: [[L, hh] for L in range(16)]      # noqa: E731
    want = [[[15, h] for h in range(16)], [[0, h] for h in range(16)], col(3), col(7), col(0), col(1), col(2), col(4), col(5),
            [[L, h] for L in range(3) for h in (0, 1, 2, 4, 5)] + [[3, 0]]] + [[[L, h] for h in range(16)] for L in range(6, 16)]
    check("select_2 rankings: on a synthetic table each of the ten rankings gives its expected top 16 (direct effect layer 15, diff norm "
          "layer 0, each norm and |F − main| column its planted head index, the sum its ties broken by (layer, head)), then layers 6 to 15",
          got == [sorted(w) for w in want], [g[:3] for g in got])
    good = {(15, h) for h in range(8)} | {(14, h) for h in range(8)}
    asked = {}

    def ask_fn(req, sets):
        asked.setdefault(req, []).extend(sets)
        return [{"set": s_, "score": len({tuple(p) for p in s_} & good) + 0.001 * sum(p[0] for p in s_), "share": 0.0} for s_ in sets]
    one = C.scripts(rows, ask_fn)
    two = C.scripts(rows, lambda req, sets: [{"set": s_, "score": len({tuple(p) for p in s_} & good) + 0.001 * sum(p[0] for p in s_), "share": 0.0} for s_ in sets])
    uniq = {k: len({tuple(map(tuple, s_)) for s_ in v}) for k, v in asked.items()}
    check("select_2 scripted arms on a fake scorer: each scores exactly 60 sets, none twice; script_columns drops its one repeated round-1 "
          "set (layer 15 is also the direct-effect top 16) and makes it up in round 3; each final set is its best scored set; deterministic",
          {k: len(v) for k, v in asked.items()} == {"script_direct": 60, "script_columns": 60} and uniq == {"script_direct": 60, "script_columns": 60}
          and one["script_columns"]["round1_duplicates"] == 1 and one == two
          and all(one[k]["fit_score"] == max(r["score"] for r in one[k]["sets"]) for k in one), (uniq, one["script_columns"]["round1_duplicates"]))


def test_select2(tmp: pathlib.Path, svc: dict) -> None:
    """select_2's service from select_1's files (known answers 6 to 8), both scripted arms through it, its registered input; the read."""
    fx, out1 = svc["fx"], svc["out"]
    public, run, evid = tmp / "public2", tmp / "run2", tmp / "evidence2"
    out = run / "out"
    args = lambda pub, ctl, ev, frm: ["--dev", str(fx["root"] / "dev.jsonl"), "--store", str(pub), "--control", str(ctl), "--evidence-to", str(ev),      # noqa: E731
                                      "--idle-s", "120", "--from-run", str(frm)]
    proc = job(fx, "serve", out, args(public, run, evid, out1), wait=False)
    t0 = time.time()
    while not (out / "references.json").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the select_2 service did not finish its start-up"
        time.sleep(1)
    store, rs = BC.Folder(public), BC.Folder(run)
    rows = C.read_table((out / "evidence.csv").read_text())
    arms = C.scripts(rows, lambda req, sets: C.scored(C.ask(store, req, sets, rs)))
    rs.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    log = [json.loads(z) for z in (out / "scored.jsonl").read_text().splitlines()]
    per = collections.Counter(z["requester"] for z in log)
    dup = {k: len([z for z in log if z["requester"] == k]) - len({tuple(map(tuple, z["set"])) for z in log if z["requester"] == k}) for k in C_ARMS}
    check("select_2 service: from select_1's files, known answers 1 to 3 and 6 to 8 true (fit_items.json and evidence.csv equal byte for "
          "byte, ten reference sets scored again equal); both scripted arms through it, 60 scored sets each, none twice, each final among "
          "its own; the log holds the ten reference checks and the two arms only; exit 0 on stop.json",
          proc.returncode == 0 and len(m["steps"]["summary"]["gates"]) == 6 and all(m["steps"]["summary"]["gates"].values())
          and dict(per) == {"reference": 10, "script_direct": 60, "script_columns": 60} and dup == {"script_direct": 0, "script_columns": 0}
          and all(arms[k]["set"] in [z["set"] for z in log if z["requester"] == k] for k in C_ARMS), (dict(per), dup, se[-2000:]))
    bad_dir = tmp / "from_bad"
    bad_dir.mkdir()
    for name in ("fit_items.json", "references.json"):
        (bad_dir / name).write_bytes((out1 / name).read_bytes())
    ev = (out1 / "evidence.csv").read_text()
    (bad_dir / "evidence.csv").write_text(ev[:-2] + ("1" if ev[-2] != "1" else "2") + ev[-1])
    rb = job(fx, "serve", tmp / "run_bad" / "out", args(tmp / "public_bad", tmp / "run_bad", tmp / "evidence_bad", bad_dir))
    mb = json.loads((tmp / "run_bad" / "out" / "metrics.json").read_text())
    check("select_2 service registered input: an evidence.csv that differs from the recomputed one stops the service at known answer 7",
          rb.returncode != 0 and mb["status"] == "stopped: known answer 7", mb["status"])
    s1 = json.loads(svc["sets_path"].read_text())
    sets2 = {k: {"set": arms[k]["set"], "fit_score": arms[k]["fit_score"]} for k in C_ARMS} | {k: s1[k] for k in SEL.S2_FROM1}
    sp2 = fx["root"] / "final_sets2.json"
    sp2.write_text(json.dumps(sets2))
    f2 = lambda sp, o: job(fx, "final2", o, ["--final-sets", str(sp), "--scored-from", str(out / "scored.jsonl"), "--join4-from", str(fx["root"] / "j4.jsonl"),     # noqa: E731
                                             "--select1-sets", str(svc["sets_path"]), "--select1-decodes", str(svc["decodes"]),
                                             "--fresh-from", str(fx["root"] / "pair1_metrics.json"), "--pair1-decodes", str(fx["root"] / "pair1.jsonl")])
    o2 = tmp / "final2" / "out"
    r2 = f2(sp2, o2)
    st = json.loads((o2 / "metrics.json").read_text())["steps"]
    res = st.get("results", {}).get("select2", {}).get("strict", {})
    rows2 = [json.loads(z) for z in (o2 / "decodes.jsonl").read_text().splitlines()] if (o2 / "decodes.jsonl").exists() else []
    words = (SEL.T_ABOVE, SEL.T_MATCH, SEL.T_BELOW)
    check("select_2 read: exits 0 with its marker; known answers 3 to 5 and 9 to 12 true; the sentence on the test and on the fresh items in "
          "their frozen words, the joined line only when both are the first, A against the gradient top 16 on the fresh items; rows: the "
          "two arms on the test items, five sets on the fresh items, with set labels; the overlaps printed",
          r2.returncode == 0 and "BYTEGRAFT_SELECT_FINAL2_OK" in r2.stdout and len(st["summary"]["gates"]) == 7 and all(st["summary"]["gates"].values())
          and res["test"]["A_vs_S"] in words and res["fresh"]["A_vs_S"] in words and res["fresh"]["A_vs_gradient"] in (SEL.GRAD_ABOVE, SEL.GRAD_BELOW, SEL.LEVEL)
          and (res["joined"] == SEL.T_JOINED) == (res["test"]["A_vs_S"] == res["fresh"]["A_vs_S"] == SEL.T_ABOVE)
          and collections.Counter((z["set"], z["condition"]) for z in rows2) == collections.Counter(
              {**{("test", k): len(fx["test"]) for k in C_ARMS}, **{("fresh", k): len(fx["fresh"]) for k in C_ARMS + SEL.S2_FROM1}})
          and "heads in common with agent_a" in r2.stdout, (res, r2.stderr[-3000:]))
    bad = {**sets2, "agent_a": {**sets2["agent_a"], "set": [[1, 2]]}}
    spb = fx["root"] / "final_sets2_bad.json"
    spb.write_text(json.dumps(bad))
    rb2 = f2(spb, tmp / "final2_bad" / "out")
    mb2 = json.loads((tmp / "final2_bad" / "out" / "metrics.json").read_text())
    check("select_2 read registered input: an agent's set unlike select_1's final set stops the read at known answer 9",
          rb2.returncode != 0 and mb2["status"] == "stopped: known answer 9", mb2["status"])
    svc.update(sets2=sp2, decodes2=o2 / "decodes.jsonl")


# ------------------------------------------------------------------------------------------------ select_3
def test_select3_pure() -> None:
    """select_3's sentences on every branch; greedy on a synthetic additive scorer with a known best path and a tie; greedy_path read back
    from the log equal to the client's path; script_raw's round 1 and its 60 sets."""
    v = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}      # noqa: E731
    up, zero_, down = v(0.1, 0.05, 0.15), v(0.0, -0.05, 0.05), v(-0.1, -0.15, -0.05)
    check("select_3 sentences: room when (greedy − A) is above 0 on both item sets, no room found when it holds 0 on both, greedy below the "
          "agents when below 0 on both, else mixed; the raw script above on both, matching when it holds 0 on both, else mixed",
          SEL.room_word(up, up) == SEL.ROOM_YES and SEL.room_word(zero_, zero_) == SEL.ROOM_NONE and SEL.room_word(down, down) == SEL.ROOM_BELOW
          and SEL.room_word(zero_, down) == SEL.MIXED and SEL.room_word(up, zero_) == SEL.MIXED
          and SEL.raw_word(up, up) == SEL.RAW_ABOVE and SEL.raw_word(zero_, zero_) == SEL.RAW_MATCH and SEL.raw_word(zero_, down) == SEL.MIXED
          and SEL.raw_word(up, zero_) == SEL.MIXED)
    w = {(L, h): ((L * 16 + h) * 7919 % 251) / 251 for L in range(16) for h in range(16)}
    w[(3, 4)] = w[(2, 9)] = 2.0                                       # a tie at the top: the lower (layer, head), (2, 9), goes first
    singles = [{"set": [[L, h]], "score": w[(L, h)]} for (L, h) in w]
    asked = []

    def ask_fn(req, sets):
        asked.extend(sets)
        return [{"set": s_, "score": sum(w[tuple(p)] for p in s_), "share": 0.0, "requester": req} for s_ in sets]
    g = C.greedy(singles, ask_fn)
    order = sorted(w, key=lambda k: (-w[k], k))[:16]
    rec = SEL.greedy_path([{"requester": "greedy", **r} for r in g["sets"]])
    check("select_3 greedy on a synthetic additive scorer: 904 scored sets, none twice; it adds the heads in the order of their weights, the "
          "tie to the lower (layer, head); the kept score never decreases; its final set is the last step's; greedy_path read back from the "
          "log gives the same path", g["scored"] == 904 and len({tuple(map(tuple, s_)) for s_ in asked}) == 904
          and [tuple(q["added"]) for q in g["path"]] == order and order[0] == (2, 9)
          and all(g["path"][k]["score"] >= g["path"][k - 1]["score"] for k in range(1, 16)) and g["set"] == g["path"][-1]["set"] and g["prefix"]["steps"] == 16
          and [(tuple(q["added"]), q["score"]) for q in rec] == [(tuple(q["added"]), q["score"]) for q in g["path"]], g["path"][:3])
    w2 = {k: (1.0 + 0.01 * i if i < 10 else 0.0 if i == 10 else -1.0 - 0.01 * i) for i, k in enumerate(sorted(w, key=lambda k: (-w[k], k)))}
    s2 = [{"set": [list(k)], "score": w2[k]} for k in w2]
    g2 = C.greedy(s2, lambda req, sets: [{"set": s_, "score": sum(w2[tuple(p)] for p in s_), "share": 0.0} for s_ in sets])
    falls = [q["step"] for k, q in enumerate(g2["path"]) if k and q["score"] < g2["path"][k - 1]["score"]]
    low = sorted(w, key=lambda k: (w[k], k))[:3]                       # three heads far outside the 64 best singles
    g3 = C.greedy(singles, lambda req, sets: [{"set": s_, "score": sum(w[tuple(p)] for p in s_), "share": 0.0} for s_ in sets], [[list(k) for k in low]])
    check("select_3 greedy's final set is the shortest best-scoring prefix: with ten positive heads, one at zero and the rest negative, the "
          "path rises for ten steps, holds at step 11 and falls after; the prefix chosen is the shorter of the tie, 10 heads; the path keeps "
          "all 16. The pool adds the compared sets' heads outside the 64 best singles: three more, 67 heads, 952 scored sets (73 heads give 1,048)",
          len(g2["path"]) == 16 and g2["prefix"]["steps"] == 10 and len(g2["set"]) == 10 and g2["set"] == g2["path"][9]["set"]
          and g2["fit_score"] == g2["path"][10]["score"] == g2["path"][9]["score"] and falls == list(range(12, 17))
          and g3["added"] == sorted([list(k) for k in low]) and len(g3["candidates"]) == 67 and g3["scored"] == C.greedy_count(67) == 952 and C.greedy_count(73) == 1048
          and g3["path"][0]["scored"] == 67, (g2["prefix"], falls, g3["added"]))
    rows = synthetic_table()
    asked2 = []
    r = C.script_raw(rows, lambda req, sets: asked2.extend(sets) or [{"set": s_, "score": sum(w[tuple(p)] for p in s_), "share": 0.0} for s_ in sets])
    fixed = C.rankings(rows)
    check("select_3 script_raw: round 1 is the four raw rankings, the ten whole layers (the repeated layer 15 dropped) and six random sets; "
          "60 scored sets in all, none twice; its final set is its best", r["scored"] == 60 and len({tuple(map(tuple, s_)) for s_ in asked2}) == 60
          and asked2[:4] == fixed[:4] and asked2[4:13] == fixed[10:19] and r["round1_duplicates"] == 1 and r["fit_score"] == max(z["score"] for z in r["sets"]),
          r["round1_duplicates"])


def test_select3(tmp: pathlib.Path, svc: dict) -> None:
    """select_3's service from select_1's files with greedy and script_raw through it; the read and its registered inputs."""
    fx, out1 = svc["fx"], svc["out"]
    public, run, evid = tmp / "public3", tmp / "run3", tmp / "evidence3"
    out = run / "out"
    s1, s2 = json.loads(svc["sets_path"].read_text()), json.loads(svc["sets2"].read_text())
    extra = [s1[n]["set"] for n in SEL.S2_FROM1] + [s2[n]["set"] for n in SEL.S2_ARMS]
    singles = json.loads((out1 / "references.json").read_text())["singles"]
    pool, added = C.greedy_pool(singles, extra)
    budget = C.greedy_count(len(pool))
    proc = job(fx, "serve", out, ["--dev", str(fx["root"] / "dev.jsonl"), "--store", str(public), "--control", str(run), "--evidence-to", str(evid),
                                  "--idle-s", "120", "--from-run", str(out1), "--greedy-budget", str(budget)], wait=False)
    t0 = time.time()
    while not (out / "references.json").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the select_3 service did not finish its start-up"
        time.sleep(1)
    store, rs = BC.Folder(public), BC.Folder(run)
    ask_fn = lambda req, sets: C.scored(C.ask(store, req, sets, rs))      # noqa: E731
    g = C.greedy(singles, ask_fn, extra)
    raw = C.script_raw(C.read_table((out / "evidence.csv").read_text()), ask_fn)
    rs.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    log = [json.loads(z) for z in (out / "scored.jsonl").read_text().splitlines()]
    per = collections.Counter(z["requester"] for z in log)
    check("select_3 service: greedy's sets (the count its pool gives, passed as its budget) and script_raw's 60 through it, the log holding the "
          "ten reference checks and the two arms only; exit 0 on stop.json", proc.returncode == 0 and dict(per) == {"reference": 10, "greedy": budget, "script_raw": 60}
          and g["scored"] == budget and len(g["candidates"]) == len(pool) and raw["scored"] == 60, (dict(per), budget, se[-2000:]))
    sets3 = {"greedy": {"set": g["set"], "fit_score": g["fit_score"], "path": g["path"], "prefix": g["prefix"]}, "script_raw": {"set": raw["set"], "fit_score": raw["fit_score"]}}
    sp3 = fx["root"] / "final_sets3.json"
    sp3.write_text(json.dumps(sets3))
    f3 = lambda sp, lg, o: job(fx, "final3", o, ["--final-sets", str(sp), "--scored-from", str(lg), "--join4-from", str(fx["root"] / "j4.jsonl"),      # noqa: E731
                                                 "--select1-sets", str(svc["sets_path"]), "--select1-decodes", str(svc["decodes"]),
                                                 "--select2-sets", str(svc["sets2"]), "--select2-decodes", str(svc["decodes2"]),
                                                 "--fresh-from", str(fx["root"] / "pair1_metrics.json"), "--pair1-decodes", str(fx["root"] / "pair1.jsonl"),
                                                 "--references-from", str(out1 / "references.json")])
    o3 = tmp / "final3" / "out"
    r3 = f3(sp3, out / "scored.jsonl", o3)
    st = json.loads((o3 / "metrics.json").read_text())["steps"]
    res = st.get("results", {}).get("select3", {}).get("strict", {})
    rows3 = [json.loads(z) for z in (o3 / "decodes.jsonl").read_text().splitlines()] if (o3 / "decodes.jsonl").exists() else []
    check("select_3 read: exits 0 with its marker; known answers 3, 4, 10, 12 and 14 to 16 true; the room and raw-script sentences in their "
          "frozen words; greedy's path, whether its score fell, its prefix and the overlaps printed; rows for greedy and script_raw on both "
          "item sets with set labels", r3.returncode == 0 and "BYTEGRAFT_SELECT_FINAL3_OK" in r3.stdout and len(st["summary"]["gates"]) == 7
          and all(st["summary"]["gates"].values()) and "final set the best prefix" in r3.stdout
          and res["room"] in (SEL.ROOM_YES, SEL.ROOM_NONE, SEL.ROOM_BELOW, SEL.MIXED) and res["raw"] in (SEL.RAW_ABOVE, SEL.RAW_MATCH, SEL.MIXED)
          and "greedy's path: 1: +" in r3.stdout and "heads in common with agent_a" in r3.stdout
          and collections.Counter((z["set"], z["condition"]) for z in rows3) == collections.Counter(
              {("test", "greedy"): len(fx["test"]), ("test", "script_raw"): len(fx["test"]), ("fresh", "greedy"): len(fx["fresh"]), ("fresh", "script_raw"): len(fx["fresh"])}),
          (res.get("room"), r3.stderr[-3000:]))
    other = next(q["set"] for q in g["path"] if q["set"] != g["set"])
    bad_sets = {**sets3, "greedy": {**sets3["greedy"], "set": other}}
    spb = fx["root"] / "final_sets3_bad.json"
    spb.write_text(json.dumps(bad_sets))
    rb = f3(spb, out / "scored.jsonl", tmp / "final3_bad" / "out")
    shift = g["path"][1]["score"] - (g["path"][0]["score"] - 1.0)     # every step-2 score lowered by one amount: same order, the winner below step 1's
    lg = [dict(z, score=z["score"] - shift) if z["requester"] == "greedy" and len(z["set"]) == 2 else z for z in log]
    lgp = fx["root"] / "scored3_decreasing.jsonl"
    lgp.write_text("".join(json.dumps(z) + "\n" for z in lg))
    rp = SEL.greedy_path(lg)
    pre = rp[max(range(16), key=lambda k: (rp[k]["score"], -k))]
    spd = fx["root"] / "final_sets3_dec.json"
    spd.write_text(json.dumps({**sets3, "greedy": {"set": pre["set"], "fit_score": pre["score"]}}))
    rd = f3(spd, lgp, tmp / "final3_dec" / "out")
    st_b = json.loads((tmp / "final3_bad" / "out" / "metrics.json").read_text())["status"]
    st_d = json.loads((tmp / "final3_dec" / "out" / "metrics.json").read_text())
    no1 = next(k for k, z in enumerate(log) if z["requester"] == "greedy" and len(z["set"]) == 1 and z["set"] != g["path"][0]["set"])
    lp4 = fx["root"] / "scored3_no_step1_row.jsonl"
    lp4.write_text("".join(json.dumps(z) + "\n" for k, z in enumerate(log) if k != no1))
    r4 = f3(sp3, lp4, tmp / "final3_pool" / "out")
    st4 = json.loads((tmp / "final3_pool" / "out" / "metrics.json").read_text())["status"]
    win = {tuple(map(tuple, q["set"])) for q in g["path"][1:3]}
    lt = [z if z["requester"] != "greedy" or len(z["set"]) == 1 else dict(z, score=10.0 if tuple(map(tuple, z["set"])) in win else z["score"] - 100.0) for z in log]
    lpt = fx["root"] / "scored3_tie.jsonl"
    lpt.write_text("".join(json.dumps(z) + "\n" for z in lt))
    spt = fx["root"] / "final_sets3_tie.json"
    spt.write_text(json.dumps({**sets3, "greedy": {"set": g["path"][1]["set"], "fit_score": 10.0}}))
    rt = f3(spt, lpt, tmp / "final3_tie" / "out")
    stt = json.loads((tmp / "final3_tie" / "out" / "metrics.json").read_text())
    check("select_3 read, gate 4 and the tie rule: a log with one of greedy's step-1 rows removed stops at known answer 4; a log whose best "
          "fit score is tied at steps 2 and 3 is read with the shorter prefix, 2 heads, as the final set", r4.returncode != 0
          and st4 == "stopped: known answer 4" and rt.returncode == 0 and stt["status"] == "ok" and stt["steps"]["checks"]["greedy_prefix_steps"] == 2,
          (st4, stt["status"], rt.stderr[-1500:]))
    check("select_3 read: a greedy final set unlike the best-scoring prefix of its path stops at known answer 15; a log whose step-2 sets all "
          "score below step 1's winner is not a stop: the read runs and prints that the kept score fell at step 2",
          rb.returncode != 0 and st_b == "stopped: known answer 15" and rd.returncode == 0 and st_d["status"] == "ok"
          and 2 in st_d["steps"]["checks"]["greedy_falls"] and "fell at steps [2" in rd.stdout, (st_b, st_d["status"], rd.stderr[-1500:]))


C_ARMS = SEL.S2_ARMS


PARTS = {"select_1": ("service", "final", "final_rest"), "select_2": ("service", "final", "scripted", "select2"),
         "select_3": ("service", "final", "select2", "select3_pure", "select3"),
         "all": ("service", "final", "final_rest", "scripted", "select2", "select3_pure", "select3")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    ap.add_argument("--part", choices=tuple(PARTS), default="all", help="one part with what it needs, or all (the default)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_select", a.out)
    svc, t_all, times = {}, time.time(), {}
    steps = {"service": lambda: svc.update(test_service(tmp)), "final": lambda: test_final(tmp, svc), "final_rest": lambda: test_final_rest(tmp, svc),
             "scripted": test_scripted, "select2": lambda: test_select2(tmp, svc), "select3_pure": test_select3_pure, "select3": lambda: test_select3(tmp, svc)}
    for name in PARTS[a.part]:
        t0 = time.time()
        steps[name]()
        times[name] = round(time.time() - t0, 1)
        print(f"[{name}] {times[name]} s, {COUNT['checks']} checks so far", flush=True)
    print(f"part {a.part}: {round(time.time() - t_all, 1)} s; per step {json.dumps(times)}")
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_SELECT_OK")


if __name__ == "__main__":
    main()
