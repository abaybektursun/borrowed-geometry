"""BYTEGRAFT `wire` dry run (`bytegraft_wire.py`, `bytegraft_wire_client.py`), runnable alone, on the join dry run's fakes (the stage-1-end
revision is `NearHost`; `wire_core` adds a head whose output reaches the answer through its attention weights). The stored rows known answers 2 and 4 compare against are made here by the join's own conditions (dF_U,
P1H_proc, dR_11, with maps fitted as the service fits them) and by route_1's own `w_only` cell (`RouteJoin`, which replaces o_proj's
output where `WeightsSwap` replaces its input), so the check is that the composed parts equal those conditions. The service runs on H with
the client (sweep with weights and stacked parts, decode, greedy, match, candidates, stop, invalid specs) and on main (known answers 3 and
4); the registered failing inputs are an altered stored row (2, 4), an altered reference (3), a non-empty spec under known answer 1's rule
and F's weights under the cosine's identity rule. Prints BYTEGRAFT_DRYRUN_WIRE_OK.
    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_wire [--out <dir>]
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

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
from infra.aws_pg.jobs import bytegraft_dryrun_join as D
from infra.aws_pg.jobs import bytegraft_dryrun_select as SD
from infra.aws_pg.jobs import bytegraft_jeopardy as JQ
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs import bytegraft_wire as W
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, check
from infra.pg import bytegraft_bench_client as BC
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_score as Z
from infra.pg import bytegraft_select_client as SC
from infra.pg import bytegraft_wire_client as WC

REPO = pathlib.Path(__file__).resolve().parents[3]
# the real shapes for the cache budget: OLMo-2-1B's 16 layers of 16 heads of 128 and width 2048; 80 fit items; the longest dev item is
# 608 bytes of context and gold (256 tokens bounds it) and the longest gold 74 bytes (26 deciding rows bound it); on H, two maps and 16
# residual rotations
REAL = {"nL": 16, "nh": 16, "hd": 128, "hidden": 2048, "rows": 26, "T_len": 256, "n_maps": 2, "rot": True}
REAL_ITEMS = 80
CORE = "infra.aws_pg.jobs.bytegraft_dryrun_join:wire_core"
FIT = ["--fit-prompts", "8", "--heldout-prompts", "4", "--dev-per-task", "2", "--fit-per-task", "2"]


def fixture(tmp: pathlib.Path) -> dict:
    """The select dry run's files, a question bank, the stored dF_U, P1H_proc and dR_11 rows at the fake H (the join's own conditions,
    the maps fitted as the service fits them), main's reference scores (select's scorer) and route_1's w_only rows on main."""
    fx = SD.files(tmp)
    root = fx["root"]
    I.write_set(root / "questions.jsonl", JQ.build(D.fake_jeopardy(root / "jeopardy.parquet"), 12)[0][5])
    lib = D.boot(tmp / "boot", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o, f = lib.model("O"), lib.model("F")
    J = BJ.Join(lib, {"S": s, "F": f, "O": o}, o.tok, D.order())
    pub = {x["id"]: x for x in I.load_set(root / "published.jsonl")}
    ids, _ = BJ.join2_items([json.loads(x) for x in (root / "j3.jsonl").read_text().splitlines() if x.strip()], pub, 2)
    word = [pub[i] for i in ids if pub[i]["task"] in BJ.WORD_TASKS]
    test = [x for x in word if x["task"] in BJ.EDIT_TASKS]
    dev = I.load_set(root / "dev.jsonl")
    SEL.FIT_PER_TASK = 2                             # as the service is started here (--fit-per-task 2), leaving dev items to decode
    fit = SEL.fit_items(J, dev, {x["word_or_sentence"] for x in test})[0]
    sc = SEL.Scorer(J, fit, tmp / "ref_scored.jsonl")
    (root / "references.json").write_text(json.dumps({"all_256": {"score": sc.score(J.heads)["score"]}, "singles": [{"set": [[12, 6]], "score": sc.score([(12, 6)])["score"]}]}))
    rj = R.RouteJoin(lib, {"S": s, "F": f, "O": o}, o.tok, D.order())
    rj.templates = {x["id"]: BJ.template_bytes(x) for x in test}
    r1 = []
    for x in test:
        r = rj.decode(BJ.strictify(x, Z), "w_only")
        r1.append({"id": x["id"], "task": x["task"], "condition": "w_only", "set": "test", "host": "main", "generated": r["generated"],
                   "correct": r["correct"], "tokens": r["tokens"]})
        rj.memo.clear()
    (root / "route1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r1))
    host = lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0])
    BJ.as_host(J, host)
    qs = I.load_set(root / "questions.jsonl")
    held, fitp = qs[8:12], qs[:8] + BJ.dev_prompts({x["id"]: x for x in dev}, word, 2)
    BJ.u_map(J, o, host, held, BJ.final_rms(o, held, J.otok))
    J.diff_maps["proc"] = BJ.proc_maps(BJ.map_moments(o, host, fitp + held, J.otok, len(fitp), BJ.landed_outputs, "main")[0])
    J.diff_maps["rot11"] = {11: BJ.resid_rotation(BJ.map_moments(o, host, fitp + held, J.otok, len(fitp), lambda m, i: BJ.residual_outputs(m, i, (11,)), "main")[0], 11)[0]}
    J.keep_resid = (11,)
    rows = {"dF_U": [], "P1H_proc": [], "dR_11": []}
    for x in word:
        sx = BJ.strictify(x, Z)
        for c in rows:
            r = J.decode(sx, c)
            rows[c].append({"id": x["id"], "task": x["task"], "condition": c, "generated": r["generated"], "correct": r["correct"], "tokens": r["tokens"],
                            "stop": r["stop"], "host": BJ.MAP_HOST})
            J.memo.clear()
    (root / "diff1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows["dF_U"]))
    (root / "diff3h.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows["P1H_proc"] + rows["dR_11"]))
    return {**fx, "word": word, "edit": test}


def serve(fx: dict, tmp: pathlib.Path, name: str, extra: list, wait: bool):
    root, run = fx["root"], tmp / name
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_wire", "--core", CORE, "--out", str(run / "out"), "--work", str(run / "work"),
           "--dev", str(root / "dev.jsonl"), "--published", str(root / "published.jsonl"), "--items-from", str(root / "j3.jsonl"),
           "--ids-from", str(root / "j3_metrics.json"), "--per-task", "2", "--store", str(tmp / f"{name}_public"), "--control", str(run)] + FIT + extra
    kw = {"cwd": REPO, "env": {**os.environ, "PYTHONPATH": str(REPO)}, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    return subprocess.run(cmd, **kw) if wait else subprocess.Popen(cmd, **kw)


def h_args(fx: dict, diff1: str = "diff1.jsonl") -> list:
    root = fx["root"]
    return ["--host", "H", "--questions", str(root / "questions.jsonl"), "--diff1-from", str(root / diff1), "--diff3h-from", str(root / "diff3h.jsonl")]


def main_args(fx: dict, refs: str = "references.json", route1: str = "route1.jsonl") -> list:
    root = fx["root"]
    return ["--host", "main", "--references-from", str(root / refs), "--route1-from", str(root / route1)]


def test_service(tmp: pathlib.Path, fx: dict) -> None:
    proc = serve(fx, tmp, "h", h_args(fx) + ["--idle-s", "120"], wait=False)
    out, t0 = tmp / "h" / "out", time.time()
    while "serving" not in (json.loads((out / "metrics.json").read_text())["steps"] if (out / "metrics.json").exists() else {}) and not (out / "alive").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 600, "the wire service did not finish its start-up"
        time.sleep(1)
    store, run = BC.Folder(tmp / "h_public"), BC.Folder(tmp / "h")
    wp = {"part": "weights", "pairs": [[12, 6, 12, 6], [3, 1, 5, 2]]}
    w_all = {"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in D.order()]}
    specs = [[], [{"part": "out", "map": "U", "layers": [15], "scale": 1.0}], [{"part": "direct", "map": "proc", "scale": 2.0}],
             [{"part": "rot", "layer": 11, "scale": 1.0}, {"part": "out", "map": "proc", "layers": [3, 4], "scale": 0.5}], [w_all],
             [wp, {"part": "out", "map": "U", "layers": [15], "scale": 1.0}],
             [{"part": "nope"}], [wp, {"part": "weights", "pairs": [[12, 6, 0, 0]]}], [{"part": "heads", "set": [[12, 6]]}]]
    sw = WC.request(store, run, "laptop", "score", specs)
    dec = WC.request(store, run, "laptop", "decode", [specs[1], [wp]])
    mt = SC.ask(store, "laptop", {"kind": "match"}, run)["results"][0]
    cands = WC.candidates(mt, "S", 2)
    path = WC.greedy(store, run, [{"part": "out", "map": "U", "layers": [L], "scale": 1.0} for L in (12, 13, 14, 15)] + [{"part": "rot", "layer": 11, "scale": 1.0}] + cands[:6], [], "laptop")
    run.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    board = [json.loads(z) for z in (out / "board.jsonl").read_text().splitlines()]
    g = m["steps"]["summary"]["gates"]
    n_h = len(D.order())
    kept_h = layout_ok(m)
    check("wire on H: known answers 1 and 2a to 2c true (the empty spec is the host alone; out U on every layer, direct proc and rot 11 "
          "reproduce the join's own dF_U, P1H_proc and dR_11 texts); a sweep scores composed specs, weights alone and stacked (the empty one "
          "exactly 0), and answers with its reason an invalid part, a host head given two F heads across parts, and heads on H; decode gives a "
          "strict and a lenient accuracy; match gives two square matrices over every head with cosines in [0, 1]; candidates gives k one-pair "
          "parts per donor head; greedy's path, candidates of every kind, never falls; every scored or decoded spec is on the board; exit 0 "
          "on stop.json", proc.returncode == 0 and "BYTEGRAFT_WIRE_OK stopped: stop.json" in so
          and set(k.split()[0] for k in g) == {"1", "2a", "2b", "2c", "17", "18"} and all(g.values()) and sw[0]["score"] == 0.0
          and all("score" in r for r in sw[:6]) and sw[4]["score"] != 0.0 and all("error" in r for r in sw[6:])
          and all(d["decode"]["items"] > 0 and 0.0 <= d["decode"]["strict"] <= 1.0 for d in dec)
          and all(len(mt[k]) == n_h and all(len(r) == n_h and all(-1e-9 <= v <= 1 + 1e-9 for v in r) for r in mt[k]) for k in ("F", "S")) and mt["rows"] > 0
          and len(cands) == 2 * n_h and all(W.spec_reason([c], False) is None for c in cands)
          and all(path[k]["score"] > path[k - 1]["score"] for k in range(1, len(path)))
          and len(board) == m["steps"]["summary"]["scored"] and "seconds_per_scored_spec" in m["steps"]["known_answers"]
          and kept_h and "memory" in m["steps"]["known_answers"], (sw, kept_h, se[-2000:]))
    ra = serve(fx, tmp, "main", main_args(fx) + ["--idle-s", "1"], wait=True)
    mm = json.loads((tmp / "main" / "out" / "metrics.json").read_text())
    extra = json.loads(json.dumps(mm))
    extra["steps"]["fit"]["cache_bytes"]["states cpu"] = 1
    check("wire on main and H: the fit items' cache holds exactly the tensors `cache_layout` lists for each item's rows and tokens (on "
          "H with the maps and rotations, on main without), by kind, and nothing else; a saved count with one more key fails the rule",
          layout_ok(mm) and kept_h and not layout_ok(extra), (mm["steps"]["fit"]["cache_bytes"], m["steps"]["fit"]["cache_bytes"]))
    check("wire on main: known answers 1, 3 and 4 true (heads all 256 and head 12 6 reproduce select's reference scores; identity weights "
          "pairs for every head reproduce route_1's w_only texts); out, direct and rot are refused there",
          ra.returncode == 0 and all(mm["steps"]["summary"]["gates"].values()) and {k.split()[0] for k in mm["steps"]["summary"]["gates"]} == {"1", "3", "4"}
          and all(W.spec_reason([p_], True) is not None for p_ in ({"part": "out", "map": "U", "layers": [1]}, {"part": "direct", "map": "U"}, {"part": "rot", "layer": 3})),
          ra.stderr[-2000:])


def layout_ok(m: dict) -> bool:
    """A session's saved cache bytes equal `cache_layout`'s for its items' rows and tokens, kind by kind, with no other key."""
    f = m["steps"]["fit"]
    lay, (nL, nh, hd) = f["layout"], f["layout"]["geo"]
    want = collections.Counter()
    for rows, T_len in f["items_rows_tokens"]:
        for k, (n, shape, b) in W.cache_layout(nL, nh, hd, lay["hidden"], rows, T_len, lay["n_maps"], lay["rot"]).items():
            want[f"{k} cpu"] += n * int(np.prod(shape)) * b
    got = {k: v for k, v in f["cache_bytes"].items() if k != "total"}
    return got == {k: v for k, v in want.items() if v} and f["cache_bytes"]["total"] == sum(want.values())


def test_cache_budget(tmp: pathlib.Path, fx: dict) -> None:
    """The cache at the real shapes against its budget, and on the fakes no kept tensor outside the listed kinds or carrying a graph."""
    per_item = W.layout_bytes(W.cache_layout(**REAL))
    lib = D.boot(tmp / "k0", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.keep_resid = tuple(range(16))
    fit = SEL.fit_items(J, I.load_set(fx["root"] / "dev.jsonl"), {x["word_or_sentence"] for x in fx["test"]})[0][:4]
    W.fit_states(J, fit)
    loose = [k for it in fit for k, v in it["vec"].items() if k not in W.CACHE_KINDS and (torch.is_tensor(v) or (isinstance(v, dict) and any(torch.is_tensor(x) for x in v.values())))]
    graphs = [k for it in fit for k in W.CACHE_KINDS for t in it["vec"].get(k, {}).values() if t.requires_grad or t.grad_fn is not None]
    check(f"wire cache: at the real shapes (16 layers, 16 heads, 26 deciding rows, 256 tokens, 80 items, H's maps) it takes "
          f"{REAL_ITEMS * per_item / 2 ** 30:.2f} GiB, within the {W.CACHE_BUDGET / 2 ** 30:.0f} GiB budget; on the fakes every tensor an item "
          f"keeps is of a listed kind, none carries a graph, and the items' select parses are gone",
          REAL_ITEMS * per_item <= W.CACHE_BUDGET and not loose and not graphs and all("states" not in it for it in fit), (per_item, loose, graphs))


def test_registered(tmp: pathlib.Path, fx: dict) -> None:
    root = fx["root"]
    rows = [json.loads(z) for z in (root / "diff1.jsonl").read_text().splitlines()]
    rows[0]["generated"] = rows[0]["generated"][:-1] + ("x" if rows[0]["generated"][-1:] != "x" else "y")
    (root / "diff1_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    r2 = serve(fx, tmp, "bad2", h_args(fx, "diff1_bad.jsonl") + ["--idle-s", "1"], wait=True)
    refs = json.loads((root / "references.json").read_text())
    refs["all_256"]["score"] += 0.01
    (root / "references_bad.json").write_text(json.dumps(refs))
    r3 = serve(fx, tmp, "bad3", main_args(fx, refs="references_bad.json") + ["--idle-s", "1"], wait=True)
    rows = [json.loads(z) for z in (root / "route1.jsonl").read_text().splitlines()]
    rows[0]["generated"] = rows[0]["generated"][:-1] + ("x" if rows[0]["generated"][-1:] != "x" else "y")
    (root / "route1_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    r4 = serve(fx, tmp, "bad4", main_args(fx, route1="route1_bad.jsonl") + ["--idle-s", "1"], wait=True)
    st2, st3, st4 = (json.loads((tmp / n_ / "out" / "metrics.json").read_text())["status"] for n_ in ("bad2", "bad3", "bad4"))
    lib = D.boot(tmp / "k1", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.keep_resid = tuple(range(16))
    pub = {x["id"]: x for x in I.load_set(root / "published.jsonl")}
    fit = SEL.fit_items(J, I.load_set(root / "dev.jsonl"), {x["word_or_sentence"] for x in fx["test"]})[0][:4]
    W.fit_states(J, fit)
    base = W.score(J, fit, [], None)["logodds"]
    hh, n_ = W.cosines(J, fit, "hw", "hw")
    hf, _ = W.cosines(J, fit, "hw", "fw")
    eye = torch.eye(hh.shape[0], dtype=hh.dtype)
    check("wire registered inputs: an altered stored dF_U row stops the service at known answer 2a, an altered reference score at 3, an "
          "altered route_1 w_only row at 4; known answer 1's rule (score 0 for the empty spec) reads a non-empty spec as failing, the heads of "
          "select and every head's identity weights pair on main alike (so known answer 4 compares a join that moves main's logits); the cosine "
          "of the host's weights with themselves is 1 on the diagonal, and with F's it is not",
          r2.returncode != 0 and st2 == "stopped: known answer 2a" and r3.returncode != 0 and st3 == "stopped: known answer 3"
          and r4.returncode != 0 and st4 == "stopped: known answer 4"
          and W.score(J, fit, [], base)["score"] == 0.0 and W.score(J, fit, [{"part": "heads", "set": [list(h_) for h_ in J.heads]}], base)["score"] != 0.0
          and W.score(J, fit, [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}], base)["score"] != 0.0
          and n_ > 0 and float((hh.diagonal() - 1).abs().max()) <= 1e-6 and float((hf.diagonal() - 1).abs().max()) > 1e-3, (st2, st3, st4, r4.stderr[-1500:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_wire", a.out)
    t0 = time.time()
    fx = fixture(tmp / "fx")
    test_cache_budget(tmp, fx)
    test_service(tmp, fx)
    test_registered(tmp, fx)
    print(f"checks: {COUNT['checks']}; {round(time.time() - t0, 1)} s")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_WIRE_OK")


if __name__ == "__main__":
    main()
