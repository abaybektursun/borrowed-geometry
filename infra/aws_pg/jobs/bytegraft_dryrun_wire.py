"""BYTEGRAFT `wire` dry run (`bytegraft_wire.py`, `bytegraft_wire_client.py`), runnable alone, on the join dry run's fakes (the stage-1-end
revision is `NearHost`; `wire_core` adds a head whose output reaches the answer through its attention weights). The stored rows known answers 2 and 4 compare against are made here by the join's own conditions (dF_U,
P1H_proc, dR_11, with maps fitted as the service fits them) and by route_1's own `w_only` cell (`RouteJoin`, which replaces o_proj's
output where `WeightsSwap` replaces its input), so the check is that the composed parts equal those conditions. The service runs on H with
the client (sweep with weights and stacked parts, decode, greedy, match, candidates, stop, invalid specs) and on main (known answers 3 and
4; 6, a crossed weights pair against an independent recomputation, and 7, one decode list outside the fit items, on both); known
answer 5 (the screen against the central difference of the score in the weights scale) runs on a tiny random OLMo-2 built from
transformers' own code, because the fakes' readout saturates (softplus at KEY near -6) and their scores sit at float32 resolution for
it. The registered failing inputs are an altered stored row (2, 4), an altered reference (3), a non-empty spec under known answer 1's
rule, the screen with its sign flipped (5), the crossed pair read in the wrong order (6), a decode list reaching into the fit items (7),
F's weights under the cosine's identity rule, a transposed cosine matrix and a transposed matrix given to `candidates`.
Prints BYTEGRAFT_DRYRUN_WIRE_OK.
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
from types import SimpleNamespace

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
from infra.aws_pg.jobs import bytegraft_dryrun_host_llama as HL
from infra.aws_pg.jobs import bytegraft_dryrun_join as D
from infra.aws_pg.jobs import bytegraft_dryrun_select as SD
from infra.aws_pg.jobs import bytegraft_jeopardy as JQ
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs import bytegraft_tails as T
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
REAL = {"nL": 16, "nh": 16, "hd": 128, "hidden": 2048, "rows": 26, "T_len": 256, "n_maps": 2, "rot": True, "P": 256,      # P: the prefix cache's rows, bounded by the tokens
        "rows_seq": 26, "T_seq": 256}                                                                     # the seq view: the whole answer
REAL_ITEMS = 80
CORE = "infra.aws_pg.jobs.bytegraft_dryrun_join:wire_core"
FIT = ["--fit-prompts", "8", "--heldout-prompts", "4", "--dev-per-task", "2", "--fit-per-task", "2", "--decode-per-task", "1", "--select-per-task", "2"]
EXTRA = ("The sun is warm today.", "Kids play ball outside.", "Rain fell all day long.")      # more dev items per task, for two decode lists


def fixture(tmp: pathlib.Path) -> dict:
    """The select dry run's files, a question bank, the stored dF_U, P1H_proc and dR_11 rows at the fake H (the join's own conditions,
    the maps fitted as the service fits them), main's reference scores (select's scorer) and route_1's w_only rows on main."""
    fx = SD.files(tmp)
    root = fx["root"]
    I.write_set(root / "dev.jsonl", SD.edit_items("dev", SD.DEV + EXTRA))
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


def serve(fx: dict, tmp: pathlib.Path, name: str, extra: list, wait: bool, cache: str = "cache", core: str = None):
    root, run = fx["root"], tmp / name
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_wire", "--core", core or CORE, "--out", str(run / "out"), "--work", str(run / "work"),
           "--dev", str(root / "dev.jsonl"), "--published", str(root / "published.jsonl"), "--items-from", str(root / "j3.jsonl"),
           "--ids-from", str(root / "j3_metrics.json"), "--per-task", "2", "--store", str(tmp / f"{name}_public"), "--control", str(run),
           "--cache-root", str(tmp / cache)] + FIT + extra
    kw = {"cwd": REPO, "env": {**os.environ, "PYTHONPATH": str(REPO)}, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    return subprocess.run(cmd, **kw) if wait else subprocess.Popen(cmd, **kw)


RO = [{"name": "out U on every layer", "spec": [{"part": "out", "map": "U", "layers": list(range(16)), "scale": 1.0}], "decoded": 0.3},
      {"name": "rot 11", "spec": [{"part": "rot", "layer": 11, "scale": 1.0}], "decoded": 0.2},
      {"name": "a weights pair", "spec": [{"part": "weights", "pairs": [[10, 3, 12, 6]]}], "decoded": 0.1}]     # made-up decoded numbers


EXACT_H = {"exact_h.json": [{"part": "out", "map": "U", "layers": list(range(16)), "scale": 1.0}],      # right on the fakes' items (`QQQuote`)
           "exact_h_proc.json": [{"part": "direct", "map": "proc", "scale": 1.0}]}                      # also right there, and U-free


def h_args(fx: dict, diff1: str = "diff1.jsonl", exact: str = "exact_h.json") -> list:
    root = fx["root"]
    (root / "readout.json").write_text(json.dumps(RO))
    (root / exact).write_text(json.dumps(EXACT_H[exact]))
    return ["--host", "H", "--questions", str(root / "questions.jsonl"), "--diff1-from", str(root / diff1), "--diff3h-from", str(root / "diff3h.jsonl"),
            "--readout-specs", str(root / "readout.json"), "--fresh-from", str(root / "pair1_metrics.json"), "--exact-spec", str(root / exact)]


def main_args(fx: dict, refs: str = "references.json", route1: str = "route1.jsonl") -> list:
    root = fx["root"]
    return ["--host", "main", "--references-from", str(root / refs), "--route1-from", str(root / route1)]


SCORE_KEYS = {"first", "share", "seq", "exact", "other_tokens", "path", "score_gold", "host_alone"}      # what the client and the board read
COUNT_KEYS = {"list", "items", "right", "share", "other_tokens", "right_per_task"}
DECODE_KEYS = {"list", "items", "right", "strict", "lenient", "right_per_task"}


def every_kind(store, run, sweep_path: pathlib.Path, geo: tuple, matrices: bool, batched: bool) -> tuple:
    """One request of every kind the client sends, on a serving run, each checked for the fields the client reads: a sweep (the
    client's `sweep`) of BATCH + 1 single-pair specs in one request, which on a host with the key-value cache (`batched`) runs one full
    batch and a remainder through `score_batch` (every row's path kv_batch; the start lost on wire_2q_h); a score of the empty spec alone
    (first and seq 0, share and exact the host alone's); a count and a decode of a two-pair wiring on the check list; that wiring with an F
    head switched off (donor_off); an oracle count (uses_gold); the greedy inside the service (the client's `sgreedy`) and the progress
    file the client's `progress` reads; match and screen (served where the host has them, refused on a host of another family).
    (passed, the record)."""
    heads = [(L, h) for L in range(geo[0]) for h in range(geo[1])]
    pairs = [[{"part": "weights", "pairs": [[L, h, 12, 6]]}] for L, h in heads[:W.BATCH + 1]]
    swept = WC.sweep(store, run, pairs, str(sweep_path), "laptop", 2 * W.BATCH)
    alone = WC.request(store, run, "laptop", "score", [[]])[0]
    wiring = [{"part": "weights", "pairs": [[L, h, 12, 6] for L, h in heads[:2]]}]
    cnt = WC.request(store, run, "laptop", "count", [wiring], "check")[0]
    dec = WC.request(store, run, "laptop", "decode", [wiring], "check")[0]
    off = WC.request(store, run, "laptop", "score", [wiring + [{"part": "donor_off", "heads": [[3, 1]], "mlps": [], "with": "mean"}]])[0]
    orc = WC.request(store, run, "laptop", "count", [[{"part": "weights", "pairs": [[L, h, 0, 0] for L, h in heads[:2]], "donor": "oracle"}]], "check")[0]
    gname, g = WC.ask(store, run, "laptop", {"kind": "greedy", "candidates": [p_[0] for p_ in pairs[:3]], "start": [], "by": "seq", "lead": None, "every": 5})
    prog = json.loads(run.get(f"out/greedy/{gname}.json"))
    mats = [WC.ask(store, run, "laptop", {"kind": k_})[1] for k_ in ("match", "screen")]
    ok = (len(swept) == len(pairs) and sorted(r_["i"] for r_ in swept) == list(range(len(pairs)))
          and all(SCORE_KEYS <= set(r_) and set(r_["host_alone"]) == {"share", "exact"} for r_ in swept + [alone, off])
          and all(r_["path"] == ("kv_batch" if batched else "full") for r_ in swept)
          and (alone["first"], alone["seq"]) == (0.0, 0.0) and (alone["share"], alone["exact"]) == (alone["host_alone"]["share"], alone["host_alone"]["exact"])
          and COUNT_KEYS <= set(cnt["count"]) and "rows" in cnt and COUNT_KEYS <= set(orc["count"]) and orc["uses_gold"] is True
          and DECODE_KEYS <= set(dec["decode"]) and "rows" in dec
          and {"path", "spec", "progress", "specs_scored"} <= set(g) and {"step", "done", "scored", "seconds", "path", "spec"} <= set(prog) and prog["done"]
          and (({"F", "S", "rows"} <= set(mats[0]["results"][0]) and "F" in mats[1]["results"][0]) if matrices else all("refused" in m_ for m_ in mats)))
    return ok, {"swept_paths": sorted({r_["path"] for r_ in swept}), "alone": alone, "count": cnt, "decode": dec, "donor_off": off, "oracle": orc,
                "greedy": g, "matrices": [sorted(m_) for m_ in mats]}


def site_kinds(store, run, n_host: int) -> tuple:
    """A site part (step 42) through every request kind that takes it, on a serving run: a score of three site pairs (S's residual into the
    final norm's input as F minus S, F's attention write into the host's at layer 2 as F's value, S's MLP write into the residual entering
    layer 3), the first with S in F's place (exactly 0), and the third on top of a weights pair; a count of the host alone, the first,
    the first with S in F's place (the host alone's count, exactly) and with another item; a greedy over two site candidates; refused: a
    decode, other in a score, a residual source at layer 0, a map other than fit. (passed, the record)."""
    p1, p2, p3 = W.site_part("resid", 12, "F-S", "resid", n_host), W.site_part("attn", 8, "F", "attn", 2), W.site_part("mlp", 15, "F-S", "resid", 3)
    sc = WC.request(store, run, "laptop", "score", [[p1], [p2], [p3], [dict(p1, donor="S")], [{"part": "weights", "pairs": [[0, 1, 12, 6]]}, p3]])
    cnt = WC.request(store, run, "laptop", "count", [[], [p1], [dict(p1, donor="S")], [dict(p1, other=True)]], "check")
    gname, g = WC.ask(store, run, "laptop", {"kind": "greedy", "candidates": [p2, p3], "start": [], "by": "seq", "lead": None, "every": 5})
    bad = WC.request(store, run, "laptop", "decode", [[p1]], "check") + WC.request(store, run, "laptop", "score", [
        [dict(p1, other=True)], [W.site_part("resid", 0, "F", "resid", 1)], [dict(p1, map="U")]])
    ok = (all(SCORE_KEYS <= set(r_) for r_ in sc) and (sc[3]["first"], sc[3]["seq"]) == (0.0, 0.0)
          and all(COUNT_KEYS <= set(c_["count"]) for c_ in cnt) and cnt[2]["count"]["right"] == cnt[0]["count"]["right"]
          and {"path", "spec", "progress", "specs_scored"} <= set(g) and all("error" in r_ for r_ in bad))
    return ok, {"score": sc, "count": [c_["count"] for c_ in cnt], "greedy": g, "refused": bad}


def test_service(tmp: pathlib.Path, fx: dict) -> None:
    r0 = serve(fx, tmp, "h0", h_args(fx) + ["--idle-s", "1"], wait=True)          # fits the maps and the screen and stores them
    m0 = json.loads((tmp / "h0" / "out" / "metrics.json").read_text())
    proc = serve(fx, tmp, "h", h_args(fx) + ["--idle-s", "120", "--tasks", "del_word,ins_word,sub_word,swap_word"], wait=False)      # loads them; the default tasks named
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
             [{"part": "weights", "pairs": [[10, 3, [[12, 6, 0.25], [4, 1, 0.75]], 0.5], [12, 6, 12, 6, 0.3]]}],
             [{"part": "weights", "pairs": [[10, 3, [[12, 6, 1.0]]]]}],
             [{"part": "weights", "pairs": [[10, 3, 12, 6], [13, 2, 12, 6, 0.5]], "donor": "S"}],
             [{"part": "nope"}], [wp, {"part": "weights", "pairs": [[12, 6, 0, 0]]}], [{"part": "heads", "set": [[12, 6]]}],
             [{"part": "weights", "pairs": [[10, 3, [[12, 6, 0.5], [4, 1, 0.4]]]]}], [{"part": "weights", "pairs": [[10, 3, [[12, 6, 0.5], [12, 6, 0.5]]]]}],
             [{"part": "weights", "pairs": [[10, 3, 12, 6]], "donor": "X"}], [{"part": "weights", "pairs": [[10, 3, 12, 6]], "other": True}]]
    n_ok = 9
    sw = WC.request(store, run, "laptop", "score", specs)
    sp_path = tmp / "sweep.jsonl"
    WC.sweep(store, run, specs[:5], str(sp_path), "laptop", 2)                     # three requests
    sp_path.write_text("".join(x + "\n" for x in sp_path.read_text().splitlines()[:3]))   # a lost connection after the second
    n_req = len(store.list("requests"))
    again = WC.sweep(store, run, specs[:5], str(sp_path), "laptop", 2)
    resumed = len(store.list("requests")) - n_req == 1 and sorted(r["i"] for r in again) == list(range(5)) \
        and [r["first"] for r in sorted(again, key=lambda r: r["i"])] == [r["first"] for r in sw[:5]]
    mixed = []                                       # the registered inputs: rows that read seq and exact another way must stop the client
    (tmp / "sweep_old.jsonl").write_text(json.dumps({"i": 0, "first": 0.0, "seq": 0.0, "exact": 0.0, "score_gold": "gold+closing"}) + "\n")
    old_run = BC.Folder(tmp / "old_run")
    old_run.put("out/metrics.json", json.dumps({"steps": {"fit": {"score_gold": W.SCORE_GOLD}}}).encode())
    old_run.put("out/board.jsonl", (json.dumps({"seq": 0.1, "exact": 0.0, "first": 0.0, "spec": [], "score_gold": "gold+closing"}) + "\n").encode())
    for call in (lambda: WC.sweep(store, run, specs[:2], str(tmp / "sweep_old.jsonl"), "laptop", 2), lambda: WC.top(old_run, 3)):
        try:
            call()
        except AssertionError as e:
            mixed.append(str(e))
    tops = WC.top(run, 3)
    ap = WC.all_pairs()
    dec = WC.request(store, run, "laptop", "decode", [specs[1], [wp]])
    dec_s = WC.request(store, run, "laptop", "decode", [specs[1]], "select")
    dec_o = WC.request(store, run, "laptop", "decode", [[{"part": "weights", "pairs": [[10, 3, 12, 6]], "other": True}],
                                                     [{"part": "weights", "pairs": [[10, 3, 12, 6]], "other": True}, {"part": "out", "map": "U", "layers": [15]}]], "check")
    tid, tresp = WC.ask(store, run, "final", {"kind": "decode", "specs": [specs[1]], "items": "test"})
    dec_t = tresp["results"]
    dec_f = WC.request(store, run, "final", "decode", [specs[1]], "fresh")
    cmp_same = WC.request(store, run, "final", "decode", [specs[1]], "test", tid)
    alt = json.loads(json.dumps(tresp))
    alt["results"][0]["decode"]["strict"] = (alt["results"][0]["decode"]["right"] + 1) / alt["results"][0]["decode"]["items"]   # one more right
    BC.Folder(tmp / "cmp_store").put("responses/alt.json", json.dumps(alt).encode())
    cmp_bad = WC.request(store, run, "final", "decode", [specs[1]], "test", f"{tmp / 'cmp_store'}/responses/alt.json")
    cmp_none = WC.ask(store, run, "laptop", {"kind": "decode", "specs": [specs[1]], "items": "test", "compare": "laptop--never"})[1]
    rows_t = [json.loads(z) for z in (tmp / "h" / dec_t[0]["rows"]).read_text().splitlines()]
    rows_o = [json.loads(z) for z in (tmp / "h" / dec_o[0]["rows"]).read_text().splitlines()]
    raw = {x["id"]: x for x in I.load_set(fx["root"] / "published.jsonl")}
    rows_ok = len(rows_t) == dec_t[0]["decode"]["items"] and sum(r_["strict"] for r_ in rows_t) == dec_t[0]["decode"]["right"] \
        and all(r_["gold"] == raw[r_["id"]]["gold"] and r_["lenient"] == (BJ.Q.answer_of(r_["generated"]).strip() == raw[r_["id"]]["gold"].strip())
                and r_["strict"] <= r_["lenient"] and r_["spec_index"] == 0 and r_["list"] == "test" and r_["other"] is None and r_["n_steps"] > 0 for r_ in rows_t) \
        and all(r_["other"] is not None and r_["other"] != r_["id"] for r_ in rows_o) \
        and all(sum(v[0] for v in d_[0]["decode"]["right_per_task"].values()) == d_[0]["decode"]["right"] for d_ in (dec, dec_s, dec_t, dec_f))
    fid, fresp = WC.ask(store, run, "laptop", {"kind": "score", "specs": [[]]})
    fetched = WC.fetch(store, fid, str(tmp / "fetched.json"))
    missing = None
    try:                                             # the registered input: fetching a request that was never submitted must raise
        WC.fetch(store, "laptop--never", str(tmp / "never.json"))
    except AssertionError as e:
        missing = str(e)
    path_d = WC.greedy(store, run, [{"part": "out", "map": "U", "layers": [L], "scale": 1.0} for L in (13, 15)] + [{"part": "rot", "layer": 11, "scale": 2.0}],
                       [], "laptop", "decode", "select")
    mt = SC.ask(store, "laptop", {"kind": "match"}, run)["results"][0]
    scr = SC.ask(store, "laptop", {"kind": "screen"}, run)["results"][0]
    cands = WC.candidates(mt, "S", 2)
    top5 = WC.candidates(scr, "F", top=5)
    last3 = WC.candidates(mt, "F_last_line", top=3)
    gc = [{"part": "out", "map": "U", "layers": [L], "scale": 1.0} for L in (12, 13, 14, 15)] + [{"part": "rot", "layer": 11, "scale": 1.0}] + cands[:6]
    path = WC.greedy(store, run, gc, [], "laptop")
    gid, sg = WC.ask(store, run, "laptop", {"kind": "greedy", "candidates": gc, "start": [], "by": "seq", "lead": None})      # the same, in the service
    gid2, sg2 = WC.ask(store, run, "laptop", {"kind": "greedy", "candidates": gc, "start": [], "by": "seq", "lead": 2, "every": 3})
    g_bad = [WC.ask(store, run, "laptop", b_)[1] for b_ in ({"kind": "greedy", "candidates": gc, "by": "decode"}, {"kind": "greedy", "candidates": gc, "by": "count"},
                                                          {"kind": "greedy", "candidates": []}, {"kind": "greedy", "candidates": gc, "lead": 0},
                                                          {"kind": "greedy", "candidates": gc, "by": "count", "items": "test"})]
    prog2 = json.loads((out / "greedy" / f"{gid2}.json").read_text())
    ek_ok, ek = every_kind(store, run, tmp / "h_every.jsonl", (16, 16), True, False)
    sk_ok, sk = site_kinds(store, run, 16)
    run.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    board = [json.loads(z) for z in (out / "board.jsonl").read_text().splitlines()]
    g = m["steps"]["summary"]["gates"]
    n_h = len(D.order())
    check("wire on H, every request kind the client sends (`every_kind`; the fake H takes no key-value cache, so its sweep runs unbatched)",
          ek_ok, ek)
    check("wire on H, a site part through every request kind that takes it (`site_kinds`)", sk_ok, sk)
    kept_h = layout_ok(m)
    check("wire on H: known answers 1 and 2a to 2c true (the empty spec is the host alone; out U on every layer, direct proc and rot 11 "
          "reproduce the join's own dF_U, P1H_proc and dR_11 texts); a sweep scores composed specs, weights alone and stacked (the empty one "
          "exactly 0), a scaled mixture and a scale per pair, and answers with its reason an invalid part, a host head given two F heads "
          "across parts, heads on H, a mixture whose weights sum to 0.9 and one with an F head twice; decode gives a "
          "strict and a lenient accuracy; match gives six square matrices over every head (F and S; every key, without BOS, the last line) "
          "with cosines in [0, 1]; candidates gives k one-pair parts per donor head, or the top n of any matrix; greedy's path, candidates of "
          "every kind, never falls; every scored or decoded spec is on the board; exit 0 on stop.json; known answers 6 and 7 true; a sweep "
          "in chunks writes each result as it arrives and, rerun after losing the last chunk, sends only that chunk and ends with every "
          "index once and the same scores; pairs lists all 65,536 single pairs; responses carry first, seq and exact, the empty spec's seq 0 "
          "and exact the host's teacher-forced rate; the start-up readout scores the readout file's specs with all three and their rank "
          "correlation with the decoded numbers; greedy by seq (ties by exact) never falls; decode runs on the check list (4 here) or the select list "
          "(8 here) by name with the right count per task, and greedy by decoded accuracy on the select list never falls; a decode with "
          "the donors on another item of the task (other) runs, and other beside another part, other in a score request, and a donor that "
          "is not F or S are answered with a reason; S's weights score (a different number from F's); decode on test and fresh (route_1's final-read "
          "lists) runs and the board marks exactly those uses with their requester; each decode writes one row per item (generated, the "
          "unstrictified gold, strict, lenient, steps, the other item) and on test lenient is the answer against the unstrictified gold "
          "(it was 0 against the strictified one) and never below strict; right_per_task sums to the right count on all four lists; a "
          "re-decode compared with the earlier response says equal, compared with an altered one says not, and a missing one is refused; fetch writes a submitted request's response and "
          "refuses one never submitted; a first start fits the maps and the screen and stores "
          "them, this start loads both under the same key and its known answers 2a to 2c pass on the loaded maps; the fit items' states "
          "are made by the first start and loaded by this one under the same key, with the same readout scores; the greedy inside the "
          "service with every candidate rescored at every step gives the client's greedy path exactly, and with the two leading candidates "
          "rescored (all every third step) it writes each step to the board and its progress file; a greedy by decode, by count without a "
          "list, with no candidates or a lead of 0, or by count on the final-read list test, is refused, and greedy board rows name their list; "
          "the client's sweep and top stop on rows whose score_gold is not the run's, "
          "and top reads this run's board; this start names the four word edits as --tasks and holds the default start's fit items and "
          "every list, id for id",
          proc.returncode == 0 and "BYTEGRAFT_WIRE_OK stopped: stop.json" in so
          and set(k.split()[0] for k in g) == {"1", "1b", "2a", "2b", "2c", "6", "7", "10", "12", "13", "14", "15a", "15b", "16", "17", "18", "22", "23", "24a", "24b", "24c", "24d", "25", "26a", "26b", "26d",
                                               "27a", "27b", "27c", "27e", "27f"} and all(g.values())
          and m0["steps"]["site_maps"]["records"][0]["how"] == "made" and m["steps"]["site_maps"]["records"][0]["how"] == "loaded"
          and len(m["steps"]["known_answer_27"]["d"]["per_layer"]) == 16
          and m["steps"]["fit"]["score_gold"] == W.SCORE_GOLD and all(b_.get("score_gold") == W.SCORE_GOLD for b_ in board)
          and (sw[0]["first"], sw[0]["seq"]) == (0.0, 0.0) and sw[0]["exact"] == m["steps"]["known_answer_1"]["host_exact_teacher_forced"]
          and all({"first", "seq", "exact", "share"} <= set(r) for r in sw[:n_ok]) and sw[4]["first"] != 0.0 and sw[4]["seq"] != 0.0
          and all("error" in r for r in sw[n_ok:])
          and [r_["name"] for r_ in m["steps"]["seq_readout"]["specs"]] == [r_["name"] for r_ in RO] and m["steps"]["seq_readout"]["rank_correlation_with_decoded"] is not None
          and all(isinstance(r_["seq"], float) for r_ in m["steps"]["seq_readout"]["specs"])
          and all(d["decode"]["items"] == 4 and d["decode"]["list"] == "check" and 0.0 <= d["decode"]["strict"] <= 1.0 for d in dec)
          and dec_s[0]["decode"]["items"] == 8 and dec_s[0]["decode"]["list"] == "select"
          and sum(v[0] for v in dec_s[0]["decode"]["right_per_task"].values()) == round(dec_s[0]["decode"]["strict"] * 8)
          and sorted(dec_s[0]["decode"]["right_per_task"]) == sorted(SEL.EDIT) and all(v[1] == 2 for v in dec_s[0]["decode"]["right_per_task"].values())
          and dec_o[0]["decode"]["items"] == 4 and "error" in dec_o[1] and sw[8]["first"] != sw[4]["first"]
          and dec_t[0]["decode"]["items"] == len(m["steps"]["fit"]["decode_ids"]["test"]) > 0 and dec_f[0]["decode"]["items"] == len(fx["fresh"])
          and [(b_["requester"], b_["final_read"]) for b_ in board if "final_read" in b_] == [("final", "test"), ("final", "fresh"), ("final", "test"), ("final", "test")]
          and rows_ok and cmp_same[0]["compare"] == {"found": True, "earlier_list": "test", "earlier_right": dec_t[0]["decode"]["right"],
                                                     "right": dec_t[0]["decode"]["right"], "equal": True}
          and cmp_bad[0]["compare"]["equal"] is False and "refused" in cmp_none
          and fetched == fresp and json.loads((tmp / "fetched.json").read_text()) == fresp and missing is not None and "no response yet" in missing
          and all(path_d[k]["value"] > path_d[k - 1]["value"] for k in range(1, len(path_d)))
          and all(len(mt[k]) == n_h and all(len(r) == n_h and all(-1e-9 <= v <= 1 + 1e-9 for v in r) for r in mt[k])
                  for k in ("F", "S", "F_no_bos", "S_no_bos", "F_last_line", "S_last_line")) and mt["rows"] > 0 and mt["F"] != mt["F_no_bos"]
          and len(last3) == 3
          and len(cands) == 2 * n_h and all(W.spec_reason([c], False) is None for c in cands)
          and len(scr["F"]) == n_h and len(top5) == 5 and scr["F"][top5[0]["pairs"][0][0] * 16 + top5[0]["pairs"][0][1]][top5[0]["pairs"][0][2] * 16 + top5[0]["pairs"][0][3]] == max(map(max, scr["F"]))
          and len(m["steps"]["screen_readout"]["pairs"]) == W.READ_PAIRS
          and all(path[k]["value"] > path[k - 1]["value"] for k in range(1, len(path))) and len(path[0]["value"]) == 2
          and len([b_ for b_ in board if b_["kind"] != "greedy"]) + sg["specs_scored"] + sg2["specs_scored"] + ek["greedy"]["specs_scored"] + sk["greedy"]["specs_scored"] == m["steps"]["summary"]["scored"]
          and "seconds_per_scored_spec" in m["steps"]["known_answers"]
          and [(x["added"], x["value"]) for x in sg["path"]] == [(x["added"], x["value"]) for x in path] and len(path) > 1
          and sg2["path"][0]["value"] == path[0]["value"] and prog2["done"] and prog2["stopped"] is False and prog2["path"] == sg2["path"] and prog2["spec"] == sg2["spec"]
          and all(b_["items"] is None for b_ in board if b_["kind"] == "greedy")
          and len([b_ for b_ in board if b_.get("request") == gid2 and b_["kind"] == "greedy"]) == len(sg2["path"]) - 1 and all("refused" in r_ for r_ in g_bad)
          and m0["steps"]["fit"]["states"] == "made" and m["steps"]["fit"]["states"] == "loaded" and m0["steps"]["fit"]["key"] == m["steps"]["fit"]["key"]
          and len(mixed) == 2 and all("cannot be mixed" in e for e in mixed) and len(tops) == 3
          and m0["steps"]["fit"]["fit_ids"] == m["steps"]["fit"]["fit_ids"] and m0["steps"]["fit"]["decode_ids"] == m["steps"]["fit"]["decode_ids"]
          and [r_["seq"] for r_ in m0["steps"]["seq_readout"]["specs"]] == [r_["seq"] for r_ in m["steps"]["seq_readout"]["specs"]]
          and kept_h and "memory" in m["steps"]["known_answers"]
          and r0.returncode == 0 and (m0["steps"]["maps"]["how"], m0["steps"]["screen"]["how"]) == ("made", "made")
          and (m["steps"]["maps"]["how"], m["steps"]["screen"]["how"]) == ("loaded", "loaded") and m["steps"]["maps"]["key"] == m0["steps"]["maps"]["key"]
          and json.loads((tmp / "h" / "out" / "screen.json").read_text()) == json.loads((tmp / "h0" / "out" / "screen.json").read_text())
          and resumed and len(ap) == 65536 and ap[1] == [{"part": "weights", "pairs": [[0, 0, 0, 1]]}] and ap[-1][0]["pairs"] == [[15, 15, 15, 15]],
          (sw, kept_h, resumed, se[-2000:]))
    pm, t0 = serve(fx, tmp, "main", main_args(fx) + ["--idle-s", "120"], wait=False), time.time()
    while not (tmp / "main" / "out" / "alive").exists():
        assert pm.poll() is None, pm.communicate()[1][-3000:]
        assert time.time() - t0 < 600, "the main service did not finish its start-up"
        time.sleep(1)
    em_ok, em = every_kind(BC.Folder(tmp / "main_public"), BC.Folder(tmp / "main"), tmp / "main_every.jsonl", (16, 16), True, False)
    m_site = WC.request(BC.Folder(tmp / "main_public"), BC.Folder(tmp / "main"), "laptop", "score", [[W.site_part("resid", 12, "F-S", "resid", 16)]])
    em_ok = em_ok and "not main" in m_site[0].get("error", "")
    BC.Folder(tmp / "main").put("stop.json", b"{}")
    ra = SimpleNamespace(returncode=None, stderr=pm.communicate(timeout=300)[1])
    ra.returncode = pm.returncode
    check("wire on main, every request kind the client sends (`every_kind`; the fake main takes no key-value cache, so its sweep runs unbatched)",
          em_ok, em)
    mm = json.loads((tmp / "main" / "out" / "metrics.json").read_text())
    extra = json.loads(json.dumps(mm))
    extra["steps"]["fit"]["cache_bytes"]["states cpu"] = 1
    check("wire on main and H: the fit items' cache holds exactly the tensors `cache_layout` lists for each item's rows and tokens (on "
          "H with the maps and rotations, on main without), by kind, and nothing else; a saved count with one more key fails the rule",
          layout_ok(mm) and kept_h and not layout_ok(extra), (mm["steps"]["fit"]["cache_bytes"], m["steps"]["fit"]["cache_bytes"]))
    dm, dh = ({k: f_["steps"]["fit"]["decode_ids"][k] for k in ("check", "select", "test")} for f_ in (mm, m))
    two = len(dm["check"]) == 4 and len(dm["select"]) == 8 and not set(dm["check"]) & set(dm["select"])
    check("wire on main: known answers 1, 3, 4, 6 and 7 true (heads all 256 and head 12 6 reproduce select's reference scores; identity "
          "weights pairs for every head reproduce route_1's w_only texts); both decode lists (check 4, select 8, disjoint) are the same as on H "
          "though the fit items differ; "
          "out, direct and rot are refused there", ra.returncode == 0 and all(mm["steps"]["summary"]["gates"].values())
          and {k.split()[0] for k in mm["steps"]["summary"]["gates"]} == {"1", "1b", "3", "4", "6", "7", "10", "12", "13", "14", "15a", "15b", "16", "22", "23", "24a", "24b", "24c", "24d", "25", "26a", "26b", "26d"} and dm == dh and two
          and len(mm["steps"]["seq_readout"]["specs"]) == 1 and isinstance(mm["steps"]["seq_readout"]["specs"][0]["exact"], float)
          and all(W.spec_reason([p_], True) is not None for p_ in ({"part": "out", "map": "U", "layers": [1]}, {"part": "direct", "map": "U"}, {"part": "rot", "layer": 3})),
          ra.stderr[-2000:])


def layout_ok(m: dict) -> bool:
    """A session's saved cache bytes equal `cache_layout`'s for its items' rows and tokens, kind by kind, with no other key."""
    f = m["steps"]["fit"]
    lay, (nL, nh, hd) = f["layout"], f["layout"]["geo"]
    want = collections.Counter()
    for rows, T_len, P, rows_seq, T_seq in f["items_rows_tokens"]:
        for k, (n, shape, b) in W.cache_layout(nL, nh, hd, lay["hidden"], rows, T_len, lay["n_maps"], lay["rot"], P, rows_seq, T_seq,
                                               tuple(lay["host_geo"])).items():
            want[f"{k} cpu"] += n * int(np.prod(shape)) * b
    got = {k: v for k, v in f["cache_bytes"].items() if k != "total"}
    return got == {k: v for k, v in want.items() if v} and f["cache_bytes"]["total"] == sum(want.values())


def test_cache_budget(tmp: pathlib.Path, fx: dict) -> None:
    """The cache at the real shapes against its budget, and on the fakes no kept tensor outside the listed kinds or carrying a graph."""
    per_item = W.layout_bytes(W.cache_layout(**REAL))
    per_item_p = W.layout_bytes(W.cache_layout(**(REAL | {"n_maps": 1, "rot": False, "hgeo": (24, 16, 128)})))      # Pythia 1.4B: U, 24 layers
    lib = D.boot(tmp / "k0", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.keep_resid = tuple(range(16))
    fit = SEL.fit_items(J, I.load_set(fx["root"] / "dev.jsonl"), {x["word_or_sentence"] for x in fx["test"]})[0][:4]
    W.fit_states(J, fit)
    loose = [k for it in fit for vw in ("vec", "vseq") for k, v in it[vw].items()
             if k not in W.CACHE_KINDS and (torch.is_tensor(v) or (isinstance(v, dict) and any(torch.is_tensor(x) for x in v.values())))]
    graphs = [k for it in fit for vw in ("vec", "vseq") for k in W.CACHE_KINDS for t in it[vw].get(k, {}).values() if t.requires_grad or t.grad_fn is not None]
    check(f"wire cache: at the real shapes (16 layers, 16 heads, 26 deciding rows, 256 tokens, a 256-row prefix cache, the same for the whole-answer view, 80 items, H's maps) it takes "
          f"{REAL_ITEMS * per_item / 2 ** 30:.2f} GiB, within the {W.CACHE_BUDGET / 2 ** 30:.0f} GiB budget; on the fakes every tensor an item "
          f"keeps is of a listed kind, none carries a graph, and the items' select parses are gone; on Pythia 1.4B (24 layers, U alone) "
          f"{REAL_ITEMS * per_item_p / 2 ** 30:.2f} GiB",
          REAL_ITEMS * max(per_item, per_item_p) <= W.CACHE_BUDGET and not loose and not graphs and all("states" not in it for it in fit), (per_item, loose, graphs))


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
    import shutil
    shutil.copytree(tmp / "cache", tmp / "cache_bad")
    mk = next((tmp / "cache_bad" / "maps").rglob("tensors.pt"))
    mp = torch.load(mk)
    mp["U"] = {L: -v for L, v in mp["U"].items()}
    torch.save(mp, mk)
    shutil.rmtree(tmp / "cache_bad" / "fit")            # the fit states are made under the flipped map (stored ones would stop at 25, out of step)
    rm = serve(fx, tmp, "bad_maps", h_args(fx, exact="exact_h_proc.json") + ["--idle-s", "1"], wait=True, cache="cache_bad")
    r22 = serve(fx, tmp, "bad22", h_args(fx) + ["--idle-s", "1"], wait=True, cache="cache_bad")       # out U on the flipped map: no right item
    shutil.copytree(tmp / "cache", tmp / "cache_fit_bad")                 # stored fit states with one item's moved weights scaled by 0.9
    fk, = (tmp / "cache_fit_bad" / "fit" / BJ.HOST_REVISIONS[BJ.MAP_HOST][0]).rglob("tensors.pt")      # H's (main's sits beside it)
    items_ = torch.load(fk)
    k_ = max(i_ for i_, it_ in enumerate(items_) if it_["vec"]["rows"])
    items_[k_]["vec"]["fw"][0] = items_[k_]["vec"]["fw"][0] * 0.9
    torch.save(items_, fk)
    rf = serve(fx, tmp, "bad_fit", h_args(fx) + ["--idle-s", "1"], wait=True, cache="cache_fit_bad")
    shutil.copytree(tmp / "cache", tmp / "cache_td_bad")                  # stored fit states with the seq view's mapped vectors negated
    fk, = (tmp / "cache_td_bad" / "fit" / BJ.HOST_REVISIONS[BJ.MAP_HOST][0]).rglob("tensors.pt")
    items_ = torch.load(fk)
    k25 = next(i_ for i_, it_ in enumerate(items_) if it_["vec"]["rows"])      # the item known answer 25 recomputes keeps its own
    for i_, it_ in enumerate(items_):
        if i_ != k25:
            it_["vseq"]["td"] = {k: -v for k, v in it_["vseq"]["td"].items()}
    torch.save(items_, fk)
    r16 = serve(fx, tmp, "bad16", h_args(fx) + ["--idle-s", "1"], wait=True, cache="cache_td_bad")
    shutil.copytree(tmp / "cache", tmp / "cache_stale")                   # that one item's seq vectors negated: a stale load
    fk, = (tmp / "cache_stale" / "fit" / BJ.HOST_REVISIONS[BJ.MAP_HOST][0]).rglob("tensors.pt")
    items_ = torch.load(fk)
    items_[k25]["vseq"]["td"] = {k: -v for k, v in items_[k25]["vseq"]["td"].items()}
    torch.save(items_, fk)
    r25 = serve(fx, tmp, "bad25", h_args(fx) + ["--idle-s", "1"], wait=True, cache="cache_stale")
    r_task = serve(fx, tmp, "bad_task", h_args(fx) + ["--idle-s", "1", "--tasks", "del_word,nope"], wait=True)
    hf = h_args(fx)
    hf = hf[:hf.index("--fresh-from")] + hf[hf.index("--fresh-from") + 2:]      # the fakes' fresh items are word edits only, which stops the start first
    r_none = serve(fx, tmp, "no_fit", hf + ["--idle-s", "1", "--tasks", "spell"], wait=True)      # the fake dev set holds only the four word edits
    r_yn = serve(fx, tmp, "no_yes_no", hf + ["--idle-s", "1", "--tasks", "contains_word"], wait=True)      # no contains_word item: nothing to balance
    st2, st3, st4, stm, st22, stf, st16, st25 = (json.loads((tmp / n_ / "out" / "metrics.json").read_text())["status"]
                                                 for n_ in ("bad2", "bad3", "bad4", "bad_maps", "bad22", "bad_fit", "bad16", "bad25"))
    lib = D.boot(tmp / "k1", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.keep_resid = tuple(range(16))
    pub = {x["id"]: x for x in I.load_set(root / "published.jsonl")}
    fit = SEL.fit_items(J, I.load_set(root / "dev.jsonl"), {x["word_or_sentence"] for x in fx["test"]})[0][:4]
    W.fit_states(J, fit)
    c_ok, c_bad, c_s, c_m, c_sbad, c_add, c_addbad, c_sd = W.crossed_first(J, fit, [(W.CROSS, W.CROSS), (W.CROSS[2:] + W.CROSS[:2], W.CROSS), (W.CROSS_ALL[1], W.CROSS_ALL[1]),
                                                                             (W.CROSS_ALL[2], W.CROSS_ALL[2]), (W.CROSS_ALL[1], W.CROSS), (W.CROSS_ADD, W.CROSS_ADD, True),
                                                                             (W.CROSS_ADD, W.CROSS_ADD, True, False), (W.CROSS_ALL[1], W.CROSS_ALL[1], False, None, "S")])
    add_bad = W.spec_reason([{"part": "weights", "pairs": [W.CROSS], "add": "yes"}], False)
    devd = {x["id"]: x for x in I.load_set(root / "dev.jsonl")}
    lists = {"check": [x for x in devd.values() if x["task"] in SEL.EDIT]}
    oth = {"check": {i: devd[v["id"]] for i, v in BJ.pick_others(lists["check"], {}, devd, Z.YES_NO).items()}}
    selfish = {"check": dict(oth["check"], **{lists["check"][0]["id"]: lists["check"][0]})}
    base = W.baselines(J, fit)
    s_f, s_s = (W.score(J, fit, [{"part": "weights", "pairs": [[10, 3, 13, 11]], "donor": d_}], base)["score"] for d_ in ("F", "S"))   # the fakes' F and S differ from layer 13
    mix1, single, other = (W.score(J, fit, [{"part": "weights", "pairs": [q]}], base)["logodds"] for q in
                           ([10, 3, [[12, 6, 1.0]]], [10, 3, 12, 6], [10, 3, [[12, 7, 1.0]]]))
    reasons = [W.pair_reason(q) for q in ([10, 3, [[12, 6, 0.5], [4, 1, 0.4]]], [10, 3, [[12, 6, -0.5], [4, 1, 1.5]]], [10, 3, [[12, 6, 0.5], [12, 6, 0.5]]],
                                         [10, 3, 12], [10, 3, 12, 6, "x"], [10, 3, [[12, 6]]])]
    fine = [W.pair_reason(q) for q in ([10, 3, 12, 6], [10, 3, 12, 6, 0.4], [10, 3, [[12, 6, 1.0]]], [10, 3, [[12, 6, 0.5], [4, 1, 0.5]], 2.0])]
    i, j = 10 * 16 + 3, 12 * 16 + 6                 # host head 10 3 (the writer) from F head 12 6
    one = W.one_pair(i, j, 16)
    s1, s1x, s0 = (W.score(J, fit, sp, base)["score"] for sp in (one, [{"part": "weights", "pairs": one[0]["pairs"]}], W.one_pair(i, j, 16, 0.0)))
    hh, n_ = W.cosines(J, fit, "hw", "hw")
    hf, _ = W.cosines(J, fit, "hw", "fw")
    fh, _ = W.cosines(J, fit, "fw", "hw")
    ci, cj = 13 * 16 + 2, 12 * 16 + 6
    direct = []
    for x in fit:
        for r in range(len(x["vec"]["rows"])):
            a, b = x["vec"]["hw"][13][2, r], x["vec"]["fw"][12][6, r]
            direct.append(float(a @ b / (a.norm() * b.norm())))
    direct = sum(direct) / len(direct)
    asym = [[0, 9, 1, 2], [3, 0, 8, 1], [2, 7, 0, 5], [6, 1, 4, 0]]          # rows host heads, columns donor heads, two heads per layer
    k1, t2 = WC.candidates({"M": asym}, "M", k=1), WC.candidates({"M": asym}, "M", top=2)
    k1t = WC.candidates({"M": [list(r) for r in zip(*asym)]}, "M", k=1)
    Jr = R.RouteJoin(lib, {n_: J.models[n_] for n_ in ("S", "F", "O")}, J.otok, D.order())
    items15 = [BJ.strictify(x, Z) for x in I.load_set(root / "dev.jsonl") if x["task"] in SEL.EDIT][:2]
    Jr.templates = {x["id"]: BJ.template_bytes(x) for x in items15}
    g15, b15 = W.route_outputs(J, Jr, items15, W.ROUTE_PAIRS), W.route_outputs(J, Jr, items15, W.ROUTE_PAIRS, swap=True)
    Jr.pairs = W.route_pairs([[10, 3, 13, 11]], swap=False)
    w15 = W.route_outputs(J, Jr, items15, [[10, 3, 13, 11]])
    units = {x["word_or_sentence"] for x in fx["test"]}
    dev_all = I.load_set(root / "dev.jsonl")
    per = min(collections.Counter(x["task"] for x in dev_all if x["task"] in SEL.EDIT and x["word_or_sentence"] not in units).values())
    dec_all = W.decode_items(dev_all, units, Z, per)
    check("wire mixtures and scales: a crossed pair with scale 0.3, and a mixture of two F heads with scale 0.5, write into the host head "
          "(1 − s) times its own weights, recomputed from its attention input, plus s times the c-weighted F weights, times its values "
          "(known answer 6), from S's weights too (which score differently from F's); every decode item's other item is another item of its task and an item given itself "
          "fails the rule (known answer 12); in add mode (s 0.5) it writes its own weights plus s times F's, and checked as a replacement it fails; an add "
          "flag that is not true or false is answered with a reason; the scaled pair checked as if unscaled fails; a mixture with one weight of 1 gives exactly the single pair's "
          "log-odds and one on another F head does not (known answer 10); invalid mixtures and forms are answered with a reason, valid ones not",
          c_s["passed"] and c_m["passed"] and not c_sbad["passed"] and c_add["passed"] and not c_addbad["passed"] and add_bad is not None
          and c_sd["passed"] and s_f != s_s and W.others_ok(lists, oth) and not W.others_ok(lists, selfish)
          and mix1 == single and mix1 != other
          and all(r_ is not None for r_ in reasons) and all(r_ is None for r_ in fine), (c_s, c_m, c_sbad, c_add, c_addbad, add_bad, mix1 == single, mix1 != other, reasons, fine))
    check("wire indices: a crossed weights pair (host 13 2 from F 12 6) writes F's moved weights times the host head's values into that "
          "head, recomputed independently, and read in the wrong order it does not (known answer 6); one off-diagonal cosine (host 13 2 "
          "against F 12 6) equals its direct computation and the transposed matrix's entry does not; the cosine of F's weights against the "
          "host's is the transpose; candidates on an asymmetric 4 x 4 matrix gives the known pairs, and on its transpose others; a decode "
          "list of every dev item reaches into the fit items (known answer 7's rule); scale 1 is the part without a scale and scale 0 "
          "scores exactly 0; a crossed weights spec (and one on the writer head) writes the same o_proj outputs at the deciding rows through "
          "WeightsSwap as through route_1's path, and with the pairs read in the wrong order on route_1's side it does not (known answer 15)", c_ok["passed"] and not c_bad["passed"] and abs(float(hf[ci, cj]) - direct) <= 1e-6 and abs(float(hf[cj, ci]) - direct) > 1e-4
          and float((fh - hf.T).abs().max()) <= 1e-9
          and [c["pairs"][0] for c in k1] == [[1, 1, 0, 0], [0, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1]] and [c["pairs"][0] for c in t2] == [[0, 0, 0, 1], [0, 1, 1, 0]]
          and [c["pairs"][0] for c in k1t] != [c["pairs"][0] for c in k1]
          and bool({x["id"] for x in dec_all} & {x["id"] for x in fit}) and s1 == s1x and s0 == 0.0 and s1 != 0.0
          and g15 <= R.TOL and b15 > 1e-2 and w15 <= R.TOL,
          (c_ok, c_bad, float(hf[ci, cj]), float(hf[cj, ci]), direct, s1, s1x, s0, g15, b15, w15))
    check("wire registered inputs: an altered stored dF_U row stops the service at known answer 2a, an altered reference score at 3, an "
          "altered route_1 w_only row at 4, stored maps with the U map's sign flipped (loaded, not refitted) at 2a (under a U-free exact "
          "spec, direct proc) and at 22 under the out U exact spec, which then decodes no right check item (known answer 22's and the "
          "right-item rule's registered input; 22 runs before 16; the fit states are made under the flipped map, since stored ones would "
          "stop at 25); stored fit states with one item's moved weights scaled by 0.9 (loaded, not "
          "made) at 14, with the seq view's mapped vectors negated on every item but one at 16 (the teacher-forced flags then disagree with "
          "the decodes), and on that one item at 25 (recomputed at start, it no longer equals the stored states: a stale load); a task name "
          "not in the bank stops the start, and so does a task with no dev item that qualifies as a fit item, and a Yes or No task whose "
          "dev items cannot give a balanced fit set (here none); "
          "known answer 1's rule (score 0 for the empty spec) reads a non-empty spec as failing, the heads of "
          "select and every head's identity weights pair on main alike (so known answer 4 compares a join that moves main's logits); the cosine "
          "of the host's weights with themselves is 1 on the diagonal, and with F's it is not",
          r2.returncode != 0 and st2 == "stopped: known answer 2a" and r3.returncode != 0 and st3 == "stopped: known answer 3"
          and r4.returncode != 0 and st4 == "stopped: known answer 4" and rm.returncode != 0 and stm == "stopped: known answer 2a"
          and r22.returncode != 0 and st22 == "stopped: known answer 22" and rf.returncode != 0 and stf == "stopped: known answer 14"
          and r16.returncode != 0 and st16 == "stopped: known answer 16" and r25.returncode != 0 and st25 == "stopped: known answer 25"
          and r_task.returncode != 0 and "--tasks names the bank's tasks" in r_task.stderr
          and r_none.returncode != 0 and "qualify as fit items" in r_none.stderr
          and r_yn.returncode != 0 and "balance the fit items" in r_yn.stderr
          and W.score(J, fit, [], base)["score"] == 0.0 and W.score(J, fit, [{"part": "heads", "set": [list(h_) for h_ in J.heads]}], base)["score"] != 0.0
          and W.score(J, fit, [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}], base)["score"] != 0.0
          and n_ > 0 and float((hh.diagonal() - 1).abs().max()) <= 1e-6 and float((hf.diagonal() - 1).abs().max()) > 1e-3, (st2, st3, st4, stm, st22, stf, st16, st25))


def tiny_olmo2(use_kv: bool):
    """A tiny random OLMo-2 (transformers' Olmo2ForCausalLM from a config, no weights; 3 layers of 4 heads of 8, width 32) as a host,
    with a `J` that carries what `WireJoin.run`, `score` and `screen` read."""
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    O = Olmo2ForCausalLM(Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                     num_key_value_heads=4, max_position_embeddings=64, initializer_range=0.1, eos_token_id=None)).eval()
    O.requires_grad_(False)
    J = SimpleNamespace(models={"O": O}, geo=(3, 4, 8), forwards=collections.Counter(), use_kv=use_kv, heads=[(L, h) for L in range(3) for h in range(4)],
                        to_bytes={i: bytes([i]) for i in range(64)},
                        hostA=W.OlmoHost(), hgeo=(3, 4, 8))
    J.run = lambda ids, vec, spec, cache=None, last=1: W.WireJoin.run(J, ids, vec, spec, cache, last)
    return J


def tiny_items(n: int, T_len: int, rows: list, seed: int) -> list:
    """Made-up items: F weight rows drawn at random over the causal keys of each deciding row, and mapped and rotated vectors (td, rot)
    drawn at random, as `vectors` would hold them."""
    g, fit = torch.Generator().manual_seed(seed), []
    for _ in range(n):
        fw = {}
        for L in range(3):
            a = torch.rand(4, len(rows), T_len, generator=g) ** 4
            for i, r in enumerate(rows):
                a[:, i, r + 1:] = 0
            fw[L] = a / a.sum(-1, keepdim=True)
        td = {(M, L): 0.3 * torch.randn(len(rows), 32, generator=g, dtype=torch.float64) for M in W.MAPS for L in range(3)}
        rot = {L: 0.3 * torch.randn(len(rows), 32, generator=g, dtype=torch.float64) for L in range(3)}
        ids, target = torch.randint(0, 64, (T_len,), generator=g).tolist(), int(torch.randint(0, 64, (1,), generator=g))
        n_prompt = rows[0] + 1 if rows else T_len                   # the seq view: the same tokens and rows, read at every gold row
        sw = {L: fw[(L + 1) % 3].flip(0) for L in range(3)}         # S's weights: other made-up rows of the same shape
        vec = {"rows": rows, "fw": fw, "sw": sw, "td": td, "rot": rot}
        fit.append({"ids": ids, "target": target, "n_prompt": n_prompt, "vec": vec, "ids_seq": ids, "gold_ids": ids[n_prompt:] + [target], "vseq": vec})
    return fit


def test_retry(tmp: pathlib.Path) -> None:
    """Store calls retry a failed aws CLI call: a command that fails twice and then answers is answered; one that always fails raises
    after the tries with its stderr (run with a short pause)."""
    count, script = tmp / "count", tmp / "flaky.py"
    script.write_text("import sys, pathlib\np = pathlib.Path(sys.argv[1]); n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n))\n"
                      "if sys.argv[2] == 'always' or n < 3:\n    sys.stderr.write('An error occurred (SlowDown)'); sys.exit(255)\nprint('answered')\n")
    pause, BC.PAUSE_S = BC.PAUSE_S, 0.01
    got = BC.aws([sys.executable, str(script), str(count), "twice"])
    count.unlink()
    err = None
    try:                                             # the registered input: a call that never succeeds must raise
        BC.aws([sys.executable, str(script), str(count), "always"])
    except RuntimeError as e:
        err = str(e)
    BC.PAUSE_S = pause
    check("wire store retries: an aws call that fails twice is answered on its third try; one that always fails raises after "
          f"{BC.TRIES} tries with its exit status and stderr", got == b"answered\n" and err is not None and f"after {BC.TRIES} tries" in err
          and "SlowDown" in err and "exit 255" in err and count.read_text() == str(BC.TRIES), (got, err))


def test_screen_olmo2() -> None:
    """Known answer 5 on the tiny OLMo-2, three made-up items deciding at their last three rows."""
    J = tiny_olmo2(False)
    fit = tiny_items(3, 12, [9, 10, 11], 1)
    base = W.baselines(J, fit)
    est = W.screen(J, fit)
    many = lambda specs: [W.score(J, fit, sp, base)["score"] for sp in specs]      # noqa: E731
    ok5, rows5 = W.fd_check(J, est, many)
    bad5, _ = W.fd_check(J, -est, many)
    check("wire screen on a tiny OLMo-2: the first-order estimate equals the central difference of the score in the weights scale at its 3 "
          "pairs of largest estimate, with room for the rule to fail, and with its sign flipped it does not (known answer 5)", ok5 and not bad5, rows5)


def test_kv_olmo2() -> None:
    """Known answer 8 on the tiny OLMo-2 with transformers' own cache: four made-up items deciding at rows 10, 12 and 13 of 14 (row 11
    is not deciding, so the rows counted from the prefix have a gap), ten specs of every part but heads; the registered failing input
    gives each item another item's cache."""
    J = tiny_olmo2(True)
    fit = tiny_items(4, 14, [10, 12, 13], 2)
    for it in fit:
        it["kv"] = W.kv_prefix(J, it)
    w = lambda *q, s=1.0: {"part": "weights", "pairs": [list(x) for x in q], "scale": s}      # noqa: E731
    specs = [[], [w([2, 1, 0, 3])], [w([1, 0, 1, 0], s=0.5)], [{"part": "weights", "pairs": [[L, h, L, h] for L in range(3) for h in range(4)]}],
             [{"part": "out", "map": "U", "layers": [0, 2], "scale": 1.0}], [{"part": "out", "map": "proc", "layers": [0, 1, 2], "scale": 0.5}],
             [{"part": "direct", "map": "U", "scale": 1.0}], [{"part": "rot", "layer": 1, "scale": 1.0}],
             [w([0, 3, 2, 2], s=-1.0), {"part": "out", "map": "U", "layers": [1], "scale": 1.0}, {"part": "rot", "layer": 0, "scale": 0.5},
              {"part": "direct", "map": "proc", "scale": 1.0}], [w([2, 2, 1, 1]), w([0, 1, 0, 2])]]
    ok8, rows8 = W.kv_check(J, fit, specs)
    base = W.baselines(J, fit)
    moved = [abs(W.score(J, fit, sp, base)["score"]) for sp in specs[1:]]
    kept = all(it["kv"].get_seq_length() == 10 for it in fit)
    crossed = [dict(it, kv=fit[(k + 1) % len(fit)]["kv"]) for k, it in enumerate(fit)]
    bad8, _ = W.kv_check(J, crossed, specs[:3])
    wonly = [sp for sp in specs if W.weights_only(sp)]
    fl_ok = W.noise_floor(J, fit, specs[:5], wonly)
    O = J.models["O"].double()                       # the registered input: an RMS norm left as it is rounds to float32 inside a float64 host
    m = next(x for x in O.modules() if type(x).__name__.endswith("RMSNorm"))
    xx = torch.randn(5, m.weight.shape[0], dtype=torch.float64, generator=torch.Generator().manual_seed(9)) * 3
    raw = m(xx)
    patched = W.float64_norms(O)
    fixed = m(xx)
    for m_ in patched:
        del m_.forward
    O.float()
    want = m.weight.double() * (xx * torch.rsqrt(xx.pow(2).mean(-1, keepdim=True) + m.variance_epsilon))
    float64_ok = fl_ok["exact_cached"] <= W.EXACT64 and fl_ok["exact_batched"] <= W.EXACT64 and fl_ok["rms_norms_run_in_float64"] == 13 \
        and float((raw - fixed).abs().max()) > 1e-10 and float((fixed - want).abs().max()) < 1e-14 and all(p_.dtype == torch.float32 for p_ in O.parameters())
    check("wire prefix cache on a tiny OLMo-2: with transformers' own cache over the rows before the first deciding row, every part's "
          "gold log-odds equal the full forward's within 1e-4 on ten specs that move the score; the caches are back at their prefix after "
          "every forward; with each item given another item's cache the rule fails (known answer 8); with the whole host in float64 the "
          "cached path equals the full forward within 1e-9 with OLMo-2's 13 RMS norms (which cast to float32 inside) run in float64; an "
          "RMS norm left as it is returns float32-rounded values inside a float64 host, and the patched one the float64 formula exactly",
          ok8 and not bad8 and kept and min(moved) > 1e-3 and float64_ok,
          (rows8, moved, {k: v for k, v in fl_ok.items() if k != "specs"}, float((raw - fixed).abs().max())))


def test_batch_olmo2() -> None:
    """Known answer 9 on the tiny OLMo-2: 40 weights-only specs (past one batch of 32; single, crossed, scaled and two-pair) on three
    made-up items with prefix caches and one item without deciding rows; the registered failing input compares the batch with the specs
    scored alone in reverse order."""
    J = tiny_olmo2(True)
    fit = tiny_items(3, 14, [10, 12, 13], 3)
    for it in fit:
        it["kv"] = W.kv_prefix(J, it)
    fit.append(dict(tiny_items(1, 14, [], 4)[0]))
    g = torch.Generator().manual_seed(5)
    pick = lambda: [int(v) for v in torch.randint(0, 3, (1,), generator=g)] + [int(torch.randint(0, 4, (1,), generator=g))]      # noqa: E731
    specs = []
    for k in range(40):
        q = [pick() + pick() for _ in range(1 + k % 2)]
        q = [x for n_, x in enumerate(q) if (x[0], x[1]) not in {(y[0], y[1]) for y in q[:n_]}]
        if k % 5 == 3:                               # a scale per pair
            q = [q[0] + [0.4]]
        if k % 5 == 4:                               # a scaled mixture of two F heads
            f1, f2 = pick(), pick()
            f2 = f2 if f2 != f1 else [(f1[0] + 1) % 3, f1[1]]
            q = [q[0][:2] + [[f1 + [0.6], f2 + [0.4]], 0.7]]
        specs.append([{"part": "weights", "pairs": q, "scale": [1.0, 0.5, -1.0, 2.0][k % 4]} | ({"add": True} if k % 3 == 2 else {})
                      | ({"donor": "S"} if k % 4 == 1 else {})])
    assert all(W.spec_reason(sp, False) is None for sp in specs)
    ok9, rows9 = W.batch_check(J, fit, specs)
    got = W.score_batch(J, fit, specs, None)
    rev = [W.score(J, fit, sp, None, "kv")["logodds"] for sp in reversed(specs)]
    bad9 = all(max(abs(x - y) for x, y in zip(a_["logodds"], b_)) <= W.KV_TOL for a_, b_ in zip(got, rev))
    kept = all(it["kv"].get_seq_length() == 10 and it["kv"].layers[0].keys.shape[0] == 1 for it in fit if "kv" in it)
    own = [dict(it) for it in fit]                   # known answer 11's rule: S's weights equal to the host's own leave the scores at 0
    for it in own:
        if it["vec"]["rows"]:
            held = SEL.capture_attention(J.models["O"], lambda: J.models["O"](torch.tensor([it["ids"]]), use_cache=False))
            hw = {L: W.moved_weights(T.body(J.models["O"])[L].self_attn, (held[L]["h"][0], tuple(t[0] for t in held[L]["pe"])), 4, it["vec"]["rows"],
                                     it["vec"]["rows"], list(range(len(it["ids"]))), len(it["ids"])) for L in range(3)}
            it["vec"] = it["vseq"] = dict(it["vec"], sw=hw)
    ok11, r11 = W.s_identity(J, own, W.baselines(J, own))
    bad11, _ = W.s_identity(J, fit, W.baselines(J, fit))
    check("wire S-identity rule on a tiny OLMo-2: S's weights on every identity pair, when they are the host's own weights, leave first "
          "and seq within 1e-4 of 0; with other weights they do not (known answer 11's rule; the real check runs on main)", ok11 and not bad11, (r11,))
    check("wire batch on a tiny OLMo-2: 40 weights-only specs (scales per part and per pair, scaled mixtures, add mode, S's weights) scored 32 to a forward give each item's gold log-odds within 1e-4 of the "
          "same specs scored alone on the prefix cache; the caches are back at batch 1 and their prefix; against the specs in reverse "
          "order the rule fails (known answer 9)", ok9 and not bad9 and kept, rows9[:3])


def tiny_neox_host(use_kv: bool):
    """A tiny random GPT-NeoX (`bytegraft_dryrun_join.tiny_neox`: 5 layers here, 16 heads of 4, rotary on half of each head, parallel
    residual) as the host through `NeoXHost`, with the made-up donor weights of `tiny_items` (3 layers of 4 heads)."""
    O = D.tiny_neox(vocab=64, layers=5).eval()
    O.requires_grad_(False)
    A_ = W.NeoXHost()
    J = SimpleNamespace(models={"O": O}, geo=(3, 4, 8), forwards=collections.Counter(), use_kv=use_kv, heads=[(L, h) for L in range(3) for h in range(4)],
                        to_bytes={i: bytes([i]) for i in range(64)},
                        hostA=A_, hgeo=A_.geometry(O))
    J.run = lambda ids, vec, spec, cache=None, last=1: W.WireJoin.run(J, ids, vec, spec, cache, last)
    return J


def neox_pair_check(J, it: dict, pair: list, s_: float, look: int = None) -> float:
    """The host side of known answer 6 on the tiny GPT-NeoX: the slice of `dense`'s input of host head (hl, hh) at the deciding rows after
    the one-pair spec, against (1 − s) · the head's own softmax (recomputed from its attention input) plus s · F's made-up weights, times
    its values; `look` reads another head's slice in place of hh (the registered input). The relative gap."""
    hl, hh, fl, fh = pair
    look = hh if look is None else look
    A_, O, got = J.hostA, J.models["O"], {}
    at = A_.attn(A_.layers(O)[hl])

    def keep(a, kw):
        h_, pe_ = A_.attn_input(a, kw)
        got.update(h=h_[0], pe=tuple(t[0] for t in pe_))
    hs = [at.register_forward_pre_hook(lambda m, a, kw: keep(a, kw), with_kwargs=True),
          A_.out_proj(at).register_forward_hook(lambda m, a, o: got.__setitem__("z", a[0][0]))]
    J.run(it["ids"], it["vec"], [{"part": "weights", "pairs": [pair + [s_]]}])
    for h_ in hs:
        h_.remove()
    q, k, v = A_.qkv(at, got["h"].float(), got["pe"], J.hgeo[1])
    d, rows = J.hgeo[2], it["vec"]["rows"]
    want = torch.stack([((1 - s_) * torch.cat([R.weights(q, k, r, d)[hh], torch.zeros(len(it["ids"]) - r - 1)]) + s_ * it["vec"]["fw"][fl][fh, i]) @ v[hh]
                        for i, r in enumerate(rows)])
    mine = got["z"][rows, look * d:(look + 1) * d]
    return float((mine - want).abs().max()) / float(want.abs().max())


def neox_ref_gap(J, it: dict, pair: list, look: int = None) -> float:
    """`dense`'s output at the deciding rows of host layer hl after WeightsSwap with one pair, against the host's own forward with that
    head's output replaced inside transformers' sdpa by the same weights (`reference_attention`); `look` puts them on another head (the
    registered input). The relative gap."""
    hl, hh, fl, fh = pair
    O, A_, got = J.models["O"], J.hostA, {}
    dense = A_.out_proj(A_.attn(A_.layers(O)[hl]))
    h1 = dense.register_forward_hook(lambda m, a, o: got.__setitem__("w", o[0].detach()))
    J.run(it["ids"], it["vec"], [{"part": "weights", "pairs": [pair]}])
    h1.remove()
    h2 = dense.register_forward_hook(lambda m, a, o: got.__setitem__("r", o[0].detach()))
    with W.reference_attention(O, {hl: {hh if look is None else look: it["vec"]["fw"][fl][fh]}}, it["vec"]["rows"]), torch.no_grad():
        O(torch.tensor([it["ids"]]), use_cache=False)
    h2.remove()
    rows = it["vec"]["rows"]
    return W.rel(got["w"][rows], got["r"][rows])


def test_neox() -> None:
    """The GPT-NeoX adapter on a tiny random GPT-NeoX from transformers' own code (run under transformers 5.22 here and 4.57.3, the
    instance's, in a side environment): known answer 13 (the identity pair at every layer), the host side of known answer 6 (a crossed,
    scaled pair), known answers 8 and 9 (cache and batch), 14 (moved weights sum to 1), each with its failing input."""
    J = tiny_neox_host(True)
    fit = tiny_items(4, 14, [10, 12, 13], 6)
    g = torch.Generator().manual_seed(9)
    for it in fit:
        it["kv"] = W.kv_prefix(J, it)
        it["vec"]["td"] = {("U", L): 0.3 * torch.randn(len(it["vec"]["rows"]), 64, generator=g, dtype=torch.float64) for L in range(3)}     # the host's width

    class RolledValues(W.NeoXHost):                  # the registered input for 13: every head reads the next head's values
        def qkv(self, attn, h, pe, nh):
            q, k, v = super().qkv(attn, h, pe, nh)
            return q, k, v.roll(1, 0)

    class NoRotary(W.NeoXHost):                      # and q, k without rotary
        def qkv(self, attn, h, pe, nh):
            return self.split(attn, h, nh)
    ok13, r13 = W.identity_check(J, [it["ids"] for it in fit])
    bad13 = []
    for wrong in (RolledValues(), NoRotary()):
        Jw = SimpleNamespace(**{**vars(J), "hostA": wrong})
        bad13.append(W.identity_check(Jw, [it["ids"] for it in fit])[0])
    pair_gap, pair_bad = neox_pair_check(J, fit[0], [4, 1, 2, 3], 0.3), neox_pair_check(J, fit[0], [4, 1, 2, 3], 0.3, look=0)
    ref_gap, ref_bad = neox_ref_gap(J, fit[0], [4, 1, 2, 3]), neox_ref_gap(J, fit[0], [4, 1, 2, 3], look=0)
    specs = [[], [{"part": "out", "map": "U", "layers": [[0, 1], [2, 4], [1, 1]], "scale": 0.7}], [{"part": "direct", "map": "U", "scale": 1.3}],
             [{"part": "weights", "pairs": [[4, 1, 2, 3]]}, {"part": "out", "map": "U", "layers": [[2, 3]]}, {"part": "direct", "map": "U", "scale": -0.5}],
             [{"part": "weights", "pairs": [[4, 1, 2, 3]]}], [{"part": "weights", "pairs": [[0, 15, 0, 0, 0.5]]}],
             [{"part": "weights", "pairs": [[2, 7, 1, 2], [3, 9, 0, 1]], "scale": 2.0}], [{"part": "weights", "pairs": [[1, 4, 2, 2, -1.0]]}]]
    assert all(W.spec_reason(sp, "pythia", "score", 5) is None for sp in specs)
    ok8, rows8 = W.kv_check(J, fit, specs)
    bad8, _ = W.kv_check(J, [dict(it, kv=fit[(k + 1) % len(fit)]["kv"]) for k, it in enumerate(fit)], specs[:3])
    g = torch.Generator().manual_seed(8)
    many = [[{"part": "weights", "pairs": [[int(torch.randint(0, 5, (1,), generator=g)), int(torch.randint(0, 16, (1,), generator=g)),
                                              int(torch.randint(0, 3, (1,), generator=g)), int(torch.randint(0, 4, (1,), generator=g))]],
              "scale": [1.0, 0.5, -1.0][k % 3]}] for k in range(40)]
    ok9, rows9 = W.batch_check(J, fit, many)
    okg8, okg9, rg = W.cache_gates(J, fit, specs, many)
    ok14, gap14 = W.sum_check(fit)
    off = [dict(it) for it in fit]
    off[0] = dict(off[0], vec=dict(off[0]["vec"], fw={**off[0]["vec"]["fw"], 0: off[0]["vec"]["fw"][0] * 0.9}))
    off[0]["vseq"] = off[0]["vec"]
    bad14, _ = W.sum_check(off)
    reasons = [W.spec_reason(sp, "pythia", "score", 5) for sp in ([{"part": "out", "map": "U", "layers": [1]}], [{"part": "weights", "pairs": [[4, 1, [[2, 3, 1.0]]]]}],
                                                                  [{"part": "weights", "pairs": [[4, 1, 2, 3]], "add": True}], [{"part": "weights", "pairs": [[5, 1, 2, 3]]}],
                                                                  [{"part": "out", "map": "proc", "layers": [[0, 1]]}], [{"part": "direct", "map": "proc"}],
                                                                  [{"part": "rot", "layer": 1}], [{"part": "out", "map": "U", "layers": [[0, 5]]}],
                                                                  [{"part": "out", "map": "U", "layers": [[16, 1]]}], [{"part": "direct", "map": "U", "layers": [[0, 1]]}])]
    spec21 = [{"part": "out", "map": "U", "layers": [q for q in W.proportional_layers(3, 5) if q[1] >= 1], "scale": 0.7}, {"part": "direct", "map": "U", "scale": 1.3}]
    r21 = W.write_check(J, fit, spec21)
    leak = []                                        # the rows before the first deciding row see nothing of a write at the deciding rows
    for it in fit[:1]:
        a_ = J.run(it["ids"], it["vec"], [{"part": "out", "map": "U", "layers": [[0, 1]]}], None, len(it["ids"]))
        b_ = J.run(it["ids"], {"rows": []}, [], None, len(it["ids"]))
        leak.append(float((a_[:it["vec"]["rows"][0]] - b_[:it["vec"]["rows"][0]]).abs().max()))
    check("wire GPT-NeoX adapter on a tiny random GPT-NeoX: the host's own weights and values through the adapter equal its attention "
          "output at every layer (known answer 13: in float64 against the module's own float64 re-run within 1e-9, in float32 within the fixed "
          "ceiling 0.01, and the three wrong readings miss by 10 times that ceiling), and with values rolled "
          "across heads or q and k without rotary they do not; a crossed "
          "pair at scale 0.3 writes (1 − s) own + s F's weights times the head's values into that head's slice of dense's input, and another "
          "head's slice does not hold it; cached and full forwards agree, and not with another item's cache; 40 specs batched agree with "
          "alone; known answers 8 and 9 (the host in float64: cached equals full and batched equals alone within 1e-9; in float32 within the "
          "fixed ceiling 0.01, and another item's cache and the specs in reverse order miss by 10 times that ceiling); the reference's attention override (the host's own sdpa with a listed head's output replaced inside it) writes the "
          "same dense output as WeightsSwap, and with the weights put on another head it does not; moved weights sum to 1, and scaled by 0.9 "
          "they do not; out with bare layers, proc, rot, mixtures, add, host layer 5 (of 5) and F layer 16 are refused on pythia; out and direct "
          "through U (NeoXWrites) score the same with the prefix cache as without (also exactly in float64, within the probe), and not with "
          "another item's cache; known answer 21: in float64 they equal the reference from the parallel-residual layer's definition within 1e-9, "
          "and the reference one layer earlier misses by 100 times that; a write at the deciding rows leaves the rows before them unchanged",
          okg8 and okg9 and rg["floor"]["exact_cached"] <= W.EXACT64 and rg["floor"]["exact_batched"] <= W.EXACT64
          and rg["kv"]["another_items_cache"] >= W.NOISE_ROOM * W.ITEM_CEIL and rg["batch"]["specs_in_reverse_order"] >= W.NOISE_ROOM * W.ITEM_CEIL
          and ref_gap <= 1e-5 and ref_bad > 1e-3 and ok13 and not any(bad13) and r13["failing_readings_have_room"] and len(r13["per_layer"]) == 5
          and all(r_["adapter64_vs_forward64"] <= W.IDENT64_TOL for r_ in r13["per_layer"]) and pair_gap <= W.CROSS_TOL and pair_bad > 1e-3 and ok8 and not bad8 and ok9 and ok14 and not bad14
          and all(r_ is not None for r_ in reasons) and all(W.spec_reason(sp, "pythia", "score", 5) is None for sp in specs)
          and r21["largest_relative_gap"] <= W.EXACT64 and r21["one_layer_earlier"] >= W.RULE_ROOM * W.EXACT64 and leak == [0.0],
          (r21, leak, {k: v for k, v in rg["floor"].items() if k != "specs"}, rg["allowance"], rg["kv"]["largest_gap"], rg["kv"]["another_items_cache"],
                                                      rg["batch"]["largest_gap"], rg["batch"]["specs_in_reverse_order"], r13["failing_readings"], bad13, pair_gap, pair_bad, gap14, reasons))


def test_other_map(tmp: pathlib.Path, fx: dict) -> None:
    """The U map between two tokenizers (`other_u_map`, known answer 19's rule `map_gate`) on the fakes: main against `related_neox`, whose
    output rows on the shared tokens are a linear image of main's (the positive control), and against the plain random tiny GPT-NeoX (the
    registered input: no relation)."""
    lib = D.boot(tmp / "um", "wire_core", D.dev_items())
    o = lib.model("O")
    held = I.load_set(fx["root"] / "questions.jsonl")[:6]
    A_ = W.NeoXHost()
    maps, rec = W.other_u_map(o, o.tok, D.related_neox(o), D.FakeNeoXTok(), A_, held, Z, 16)
    _, plain = W.other_u_map(o, o.tok, D.tiny_neox(), D.FakeNeoXTok(), A_, held, Z, 16)
    pairs, twice = W.shared_tokens(Z.token_byte_map(o.tok), Z.token_byte_map(D.FakeNeoXTok(), added_text=True))
    check("wire U map between tokenizers: main and the fake GPT-NeoX share 257 tokens (the 256 bytes and \" the\"; the host's run of three "
          "spaces and main's added token are not shared); with a host whose output rows on them are a linear image of main's, the held-out "
          "error is below 1e-3 and known answer 19 holds (below the mean predictor's and the shuffled fit's, and the same rule rejects the map "
          "fitted and tested with the tokens paired at random); with the plain random host it fails; the map is one matrix for every F layer, main's width by the "
          "host's, and rho comes from the host's centered standard deviation (a layer norm)",
          len(pairs) == 257 and twice == 0 and rec["shared_tokens"] == 257 and rec["token_fit_rows"] + rec["token_heldout_rows"] == 257
          and rec["heldout_error"] < 1e-3 and W.map_gate(rec) and not W.map_gate(plain) and set(maps["U"]) == set(range(16))
          and tuple(maps["U"][0].shape) == (BJ.unembed(o).shape[1], 64) and "standard deviation" in rec["rho_from"],
          ({k: v for k, v in rec.items() if k != "rows"}, {k: plain[k] for k in ("heldout_error", "mean_predictor", "shuffled", "paired_at_random")}))


class SpacesFirst(torch.nn.Module):
    """A host that writes the added run-of-spaces token (303) as the first answer token of a prompt of `n` rows, else as `m` does."""

    def __init__(self, m, n: int):
        super().__init__()
        self.m, self.n = m, n

    @property
    def device(self):
        return self.m.device

    def forward(self, input_ids, **kw):
        out = self.m(input_ids, **kw)
        if input_ids.shape[1] == self.n:
            out.logits[:, -1, 303] += 1e4
        return out


def test_spaces(tmp: pathlib.Path, fx: dict) -> None:
    """Review N1: on a host of another family a generated run of spaces (an added token that is not special) is text, not a stop; with
    the old byte map, which left every added token out, the same decode stops at it."""
    lib = D.boot(tmp / "sp", "wire_neox_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    ph = lib.core.models.load("pythia_1b4")
    tok = lib.core.models.tokenizer_for("pythia_1b4", ph)
    W.as_other_host(J, ph, tok, W.NeoXHost())
    x = BJ.strictify(next(y for y in I.load_set(fx["root"] / "dev.jsonl") if y["task"] in SEL.EDIT), Z)
    J.models["O"] = SpacesFirst(ph, 1 + len(tok.encode(x["context"])))
    rec = J.decode(x, "O")
    J.to_bytes = lib.core.score.token_byte_map(tok)      # the old map (the registered input): every added token left out
    old = J.decode(x, "O")
    check("wire byte map on a host of another family: the added run-of-spaces token maps to its three spaces and the specials stay out; "
          "a decode whose first token is that run goes on past it; with the old map, which left every added token out, it stops there "
          "with nothing generated", J.Z.token_byte_map(tok, added_text=True)[303] == b"   " and 301 not in J.Z.token_byte_map(tok, added_text=True)
          and rec["tokens"][0] == 303 and rec["generated"][:3] == "   " and old["tokens"] == [303] and old["generated"] == "", (rec["generated"], rec["stop"], old["stop"]))


class ForcedText(torch.nn.Module):
    """A host that writes `script` (token ids) from the row after a prompt of `n` rows on, teacher-forced or decoding, else as `m` does."""

    def __init__(self, m, n: int, script: list):
        super().__init__()
        self.m, self.n, self.script = m, n, script

    @property
    def device(self):
        return self.m.device

    def forward(self, input_ids, **kw):
        out = self.m(input_ids, **kw)
        for p_ in range(self.n - 1, input_ids.shape[1]):
            if p_ - (self.n - 1) < len(self.script):
                out.logits[:, p_, self.script[p_ - (self.n - 1)]] += 1e4
        return out


def test_greedy() -> None:
    """The greedy inside the service (`greedy_path`) on made-up values (each candidate's gain, and a penalty for some pairs): with every
    candidate rescored at every step it gives the client's `greedy` path exactly (through its `ask`); with the leading candidates only,
    it scores fewer specs; and when the leading candidate raises nothing it rescores all of them before stopping (A, then B raises nothing
    after A, C does: a leading-only rule would stop after A)."""
    gain, pen = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, -1.0], {frozenset({0, 1}): 4.5, frozenset({2, 3}): 2.5, frozenset({0, 4}): 0.8}
    cand = [{"part": "weights", "pairs": [[i, 0, 0, 0]]} for i in range(len(gain))]
    calls = [0]

    def value(spec):
        ids = {p["pairs"][0][0] for p in spec}
        return [sum(gain[i] for i in ids) - sum(v for k, v in pen.items() if k <= ids)]

    def value_of(specs):
        calls[0] += len(specs)
        return [value(sp) for sp in specs]
    full = W.greedy_path(value_of, cand, [], None)
    n_full = calls[0]
    client = WC.greedy(None, None, cand, [], "t", "seq", None, ask=lambda kind, specs: [{"seq": value(sp)[0], "exact": 0.0} for sp in specs])
    calls[0] = 0
    lead = W.greedy_path(value_of, cand, [], 2, 3)
    n_lead = calls[0]
    abc = [{"part": "weights", "pairs": [[i, 0, 0, 0]]} for i in range(3)]
    vals = {frozenset(): 0.0, frozenset({0}): 3.0, frozenset({1}): 2.0, frozenset({2}): 1.0, frozenset({0, 1}): 2.5, frozenset({0, 2}): 4.0,
            frozenset({0, 1, 2}): 3.5}
    stop_rule = W.greedy_path(lambda specs: [[vals[frozenset(p["pairs"][0][0] for p in sp)]] for sp in specs], abc, [], 1, 10)
    asked = [0]

    def halt_after_one():                            # stop.json seen once the first step has been taken
        asked[0] += 1
        return asked[0] > 1
    halted = W.greedy_path(value_of, cand, [], None, halted=halt_after_one)
    check("wire greedy inside the service, on made-up values: with every candidate rescored at every step its path is the client's greedy "
          "path exactly; with the two leading candidates rescored (all every third step) it scores fewer specs and every step raises the "
          "value; when the leading candidate raises nothing it rescores every candidate before stopping (A, then C, which a leading-only "
          "rule would miss); a stop read after the first step ends the search with that one step",
          [(x["added"], [x["value"][0]]) for x in full] == [(x["added"], [x["value"][0]]) for x in client] and len(full) > 2
          and n_lead < n_full and all(lead[k]["value"] > lead[k - 1]["value"] for k in range(1, len(lead)))
          and [x["added"]["pairs"][0][0] for x in stop_rule[1:]] == [0, 2] and stop_rule[2]["rescored"] == 2
          and len(halted) == 2 and halted[1]["added"] == full[1]["added"],
          (full, client, lead, n_full, n_lead, stop_rule, halted))


def test_oracle_pointer() -> None:
    """The oracle's pointer (`oracle_pointer`) on a toy with word tokens: a copied word points at its row in the sentence, an inserted
    word at its row in the instruction, the closing at the sentence's closing quote; a piece found nowhere leaves the row unset; another
    item's gold gives another pointer (26c's rule); a host that has left the gold gets no pointer."""
    vocab = ["x", "\n", "Insert", ' "', " apple", " after", " cat", " in", " A", " sat", ".", " Answer", ":", " dog", " the", "Swap", " big", " and",
             " a", " fat"]
    to_bytes = {i + 1: w.encode("utf-8") for i, w in enumerate(vocab)}
    ids_of = {w: i + 1 for i, w in enumerate(vocab)}

    def encode(text: str, add_special_tokens: bool = False) -> list:
        out = []
        while text:
            w = max((w for w in vocab if text.startswith(w)), key=len)
            out.append(ids_of[w])
            text = text[len(w):]
        return out
    J = SimpleNamespace(to_bytes=to_bytes, otok=SimpleNamespace(encode=encode))
    context = 'x\nInsert " apple " after " cat " in " A cat sat. ". Answer: "'
    prompt = [0] + encode(context)
    to_bytes[0] = b""
    gold = ' A cat apple sat. "'
    g = encode(gold)
    ids = prompt + g[:-1]
    rows = list(range(len(prompt) - 1, len(ids)))
    o = W.oracle_pointer(J, ids, len(prompt), context, gold.encode(), rows)
    row_of = lambda k, w: [r for r, t in enumerate(prompt) if t == ids_of[w]][k]      # noqa: E731
    want = [row_of(1, " A") if False else [r for r, t in enumerate(prompt) if t == ids_of[" A"]][0], row_of(1, " cat"), row_of(0, " apple"), row_of(0, " sat"),
            [r for r, t in enumerate(prompt) if t == ids_of["."]][0], [r for r, t in enumerate(prompt) if t == ids_of[' "']][-2]]
    other = W.oracle_pointer(J, ids, len(prompt), context, ' A dog sat. "'.encode(), rows)
    left = W.oracle_pointer(J, prompt + encode(" A the"), len(prompt), context, gold.encode(), list(range(len(prompt) - 1, len(prompt) + 2)))
    sw_ctx = 'x\nSwap " big " and " dog " in " the big a fat dog. ". Answer: "'     # a swap: the cursor passes " big"; " a" is a prefix of " and"
    sw_prompt = [0] + encode(sw_ctx)
    sw_gold = ' the dog a fat big. "'
    sw_ids = sw_prompt + encode(sw_gold)[:-1]
    sw = W.oracle_pointer(J, sw_ids, len(sw_prompt), sw_ctx, sw_gold.encode(), list(range(len(sw_prompt) - 1, len(sw_ids))))
    sent = len(sw_prompt) - 1 - list(reversed(sw_prompt)).index(ids_of[" the"])        # the sentence's first row
    sw_want = [sent, sent + 4, sent + 2, sent + 3, sent + 1, sent + 5, sent + 6]           # the, dog, a, fat, big, ., closing: all in the sentence
    check("wire oracle pointer on a toy with word tokens: the copied words ' A', ' cat', ' sat' and '.' point at their rows in the sentence, "
          "the inserted ' apple' at its row in the instruction, the closing ' \"' at the sentence's closing quote; another item's gold gives "
          "another pointer and leaves unset the row whose piece (' dog') is nowhere in the prompt; a host that has left the gold gets no "
          "pointer after it leaves; on a swap both exchanged words and the middle words point into the sentence, the middle ' a' not into "
          "the instruction's ' and' (the review of f2cb45be1)",
          o["set"] == list(range(len(rows))) and o["to"] == want and o["piece"] == [" A", " cat", " apple", " sat", ".", ' "']
          and (other["set"], other["to"]) != (o["set"], o["to"]) and 1 not in other["set"] and left["set"] == [0, 1]
          and sw["to"] == sw_want and sw["set"] == list(range(7)),
          (o, want, other, left, sw, sw_want))


def test_yes_no() -> None:
    """A count on a Yes or No task stores the Yes golds, the Yes answers written and the right count on Yes golds and on No golds beside
    its right count (`count_result`, `yes_no_marks`); the oracle is refused on a service of contains_word, spell or spell_inverse and
    served on the word edits (`task_reason`)."""
    rows = [{"task": "contains_word", "right": r, "other_tokens": False, "gold_yes": g, "wrote_yes": w} for r, g, w in
            ((True, True, True), (False, False, True), (True, True, True), (False, False, True))]
    c = W.count_result(rows, "check")["count"]
    flip = W.count_result([dict(r_, right=not r_["right"], wrote_yes=False) for r_ in rows], "check")["count"]      # the default flipped to No
    edit = W.count_result([{"task": "del_word", "right": True, "other_tokens": False}], "check")["count"]
    orc = [{"part": "weights", "pairs": [[4, 3, 0, 0]], "donor": "oracle"}]
    check("wire Yes or No counts: on contains_word the count stores the Yes golds, the Yes answers and the right count per answer beside the "
          "right count (a host that says Yes to everything: 2 right of 4, 2 Yes golds, 4 Yes written, right on Yes 2 and on No 0; flipped to "
          "No: the same 2 right, now 0 on Yes and 2 on No); an edit task's count has no such fields; the oracle is refused on a service of "
          "contains_word, spell or spell_inverse and served on the word edits",
          (c["right"], c["yes_no_items"], c["yes_golds"], c["yes_written"], c["right_on_yes_golds"], c["right_on_no_golds"]) == (2, 4, 2, 4, 2, 0)
          and (flip["right"], flip["yes_written"], flip["right_on_yes_golds"], flip["right_on_no_golds"]) == (2, 0, 0, 2) and "yes_golds" not in edit
          and all(W.task_reason(orc, (t_,)) is not None for t_ in ("contains_word", "spell", "spell_inverse"))
          and W.task_reason(orc, ("del_word", "ins_word")) is None
          and W.task_reason([{"part": "weights", "pairs": [[4, 3, 12, 6]]}], ("contains_word",)) is None, (c, flip, edit))


def failure(fn):
    """The message of the AssertionError `fn()` raises, or None (a registered input that must stop)."""
    try:
        fn()
    except AssertionError as e:
        return str(e)
    return None


def test_yes_no_fit(tmp: pathlib.Path) -> None:
    """The fit items of a Yes or No task (`yes_no_fit`; the review of 2828f39cb, B1) on the fake models, with six contains_word items, the
    golds alternating Yes, No in select's seeded order. The fake F writes only Q, so it writes no gold: the start stops with the counts.
    With F's greedy check replaced by a rule (F writes every Yes gold and every No gold but the first), FIT_PER_TASK 4 keeps 2 Yes and 2
    No golds, the first F-right ones of each answer in select's order; the host alone's teacher-forced right count stored beside them
    equals the share an empty spec reads on them through the service's own path (`fit_states`, `baselines`, `score`; the gain is 0); a
    count on them as a strictified list carries the per-answer marks. The registered inputs: the last item left to the decode lists
    (`reserved` 1) leaves F right on 1 No item and stops; F right on Yes golds only stops."""
    lib = D.boot(tmp / "yn", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.full, J.keep_resid = False, ()
    mt, md = I.moses()
    items = [x for x in I.word_items("dev", list(SD.DEV + EXTRA), "dry", "dev", ["apple", "river"], mt, md) if x["task"] == "contains_word"]
    seeded = lambda xs: W.random.Random(f"{SEL.SEED}:select:contains_word").sample(xs, len(xs))      # noqa: E731  select's order
    gold_at = {x["id"]: ("Yes", "No")[k % 2] for k, x in enumerate(seeded(items))}      # positions 0 2 4 Yes, 1 3 5 No
    items = [dict(x, gold=gold_at[x["id"]]) for x in items]
    order = seeded(items)
    per_task, real = SEL.FIT_PER_TASK, SEL.f_writes
    SEL.FIT_PER_TASK = 4
    stop_q = failure(lambda: W.yes_no_fit(J, items, set(), "contains_word", 0))     # the fake F writes only Q
    rule = lambda yes_only: (lambda J_, x, prefix, want: (x["gold"] == "Yes" or (not yes_only and x["id"] != order[1]["id"]), SEL.parse(J_, "F", x, prefix)))  # noqa: E731
    SEL.f_writes = rule(False)
    fit, counts = W.yes_no_fit(J, items, set(), "contains_word", 0)
    stop_r = failure(lambda: W.yes_no_fit(J, items, set(), "contains_word", 1))
    SEL.f_writes = rule(True)
    stop_y = failure(lambda: W.yes_no_fit(J, items, set(), "contains_word", 0))
    SEL.f_writes, SEL.FIT_PER_TASK = real, per_task
    c = counts["contains_word"]
    J.full, J.keep_resid = True, tuple(range(16))
    W.fit_states(J, fit)
    base = W.baselines(J, fit)
    empty = W.score(J, fit, [], base)
    rows = W.count_items(J, [BJ.strictify(it["item"], Z) for it in fit], [[]])[0]
    cnt = W.count_result(rows, "check")["count"]
    want = [order[k]["id"] for k in (0, 2, 3, 5)]
    check("wire Yes or No fit items: balanced, 2 Yes and 2 No golds on which F writes the gold, the first of each answer in select's "
          "order, the host alone right or not; its teacher-forced right count equals the share an empty spec reads on them (gain 0); a "
          "count carries the marks per answer; stops with the counts when the fake F writes no gold, when the decode lists' item is left "
          "out and F is right on 1 No item, and when F is right on Yes golds only",
          [it["id"] for it in fit] == want and c["fit_golds"] == {"Yes": 2, "No": 2} and c["f_right"] == {"Yes": 3, "No": 2}
          and c["candidates"] == 6 and all(it["ids"] == it["ids"][:it["n_prompt"]] and len(it["ids"]) == it["n_prompt"] for it in fit)
          and empty["score"] == 0.0 and empty["seq"] == 0.0 and empty["share"] == sum(c["host_right_teacher_forced"].values()) / 4
          and cnt["yes_no_items"] == 4 and cnt["yes_golds"] == 2 and cnt["right_on_yes_golds"] + cnt["right_on_no_golds"] == cnt["right"]
          and stop_q is not None and "{'Yes': 0, 'No': 0}" in stop_q and "balance the fit items" in stop_q
          and stop_r is not None and "{'Yes': 3, 'No': 1}" in stop_r and stop_y is not None and "{'Yes': 3, 'No': 0}" in stop_y,
          (c, [it["id"] for it in fit], want, empty, cnt, stop_q, stop_r, stop_y))


def test_edit_fit(tmp: pathlib.Path) -> None:
    """The fit items of a task with a written answer come only from the dev items before the check and select lists' (`edit_fit`; the
    stop of wire_2t_h at known answer 7). On the fake models and the fake del_word items, with as many fit items asked as qualify in
    select's order and the lists reserving the items from the last qualifying one on: the fit set is every qualifying item but that one,
    none reserved, its counts stored; the registered input, select's rule over the whole order (`SEL.fit_items`), takes the reserved
    item; with the minimum above what qualifies the start stops with the counts."""
    lib = D.boot(tmp / "ef", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    J.full, J.keep_resid = False, ()
    t = "del_word"
    items = SD.edit_items("dev", SD.DEV + EXTRA)
    xs = [x for x in items if x["task"] == t]
    order = W.random.Random(f"{SEL.SEED}:select:{t}").sample(xs, len(xs))
    q = [k for k, x in enumerate(order) if (d := SEL.departure(J, x)) is not None and SEL.f_writes(J, x, d[3], d[4])[0]]
    assert len(q) >= 2, ("the fake del_word items need two that qualify", q)
    reserved = len(order) - q[-1]                    # the lists reserve the items from the last qualifying one on
    per, fmin, edit = SEL.FIT_PER_TASK, W.FIT_MIN, SEL.EDIT
    SEL.FIT_PER_TASK, W.FIT_MIN, SEL.EDIT = len(q), 1, (t,)
    old = SEL.fit_items(J, items, set())[0]
    new, c = W.edit_fit(J, items, set(), t, reserved)
    W.FIT_MIN = len(q)
    stop = failure(lambda: W.edit_fit(J, items, set(), t, reserved))
    right_pos = [k for k in range(len(order)) if k not in q][:1] or [q[0]]      # the host made right there (a stubbed departure)
    dep_pos = [k for k in q if k not in right_pos]
    real_dep = SEL.departure
    SEL.departure = lambda J_, x: None if x["id"] in {order[k]["id"] for k in right_pos} else real_dep(J_, x)      # noqa: E731
    SEL.FIT_PER_TASK = len(dep_pos)
    both, cb = W.edit_fit(J, items, set(), t, 0)
    SEL.departure = real_dep
    SEL.FIT_PER_TASK, W.FIT_MIN, SEL.EDIT = per, fmin, edit
    check("wire fit items with right items: beside the departing items (the host departs, F writes the departing token) as many items on "
          "which the host is right and F writes the whole gold, from the same candidates in select's order, marked by kind, both counts "
          "stored; select's rule has none (the registered input)",
          [it["id"] for it in both if it["kind"] == "departs"] == [order[k]["id"] for k in dep_pos]
          and [it["id"] for it in both if it["kind"] == "right"] == [order[k]["id"] for k in right_pos]
          and all(it["ids"] == it["ids"][:it["n_prompt"]] for it in both if it["kind"] == "right")
          and (cb[t]["fit_departing"], cb[t]["fit_right"], cb[t]["right_available"]) == (len(dep_pos), 1, 1) and "kind" not in old[0],
          (q, right_pos, [(it["id"], it["kind"]) for it in both], cb))
    held = {x["id"] for x in order[len(order) - reserved:]}
    check("wire fit items outside the check and select lists: with too few qualifying before them, a smaller fit set (every qualifying "
          "item but the reserved one, in select's order) and no overlap, its counts stored; select's rule over the whole order takes the "
          "reserved item (the registered input); a minimum above what qualifies stops the start with the counts",
          [it["id"] for it in new] == [order[k]["id"] for k in q[:-1]] and not {it["id"] for it in new} & held
          and len(old) == len(q) and {it["id"] for it in old} & held
          and (c[t]["fit"], c[t]["qualify"], c[t]["asked"], c[t]["candidates"], c[t]["reserved_left_out"]) == (len(q) - 1, len(q) - 1, len(q), q[-1], reserved)
          and stop is not None and "the start needs" in stop, (q, reserved, [it["id"] for it in new], [it["id"] for it in old], c, stop))


def test_site_specs() -> None:
    """The site part's rules (`spec_reason`, `site_reason`) and the client's grid (`site_grid`)."""
    p = W.site_part("resid", 12, "F-S", "resid", 24)
    w = {"part": "weights", "pairs": [[0, 1, 12, 6]]}
    good = [W.spec_reason(sp, "pythia", k_, 24, 16) for sp, k_ in (([p], "score"), ([p], "count"), ([w, p], "score"), ([dict(p, other=True)], "count"),
                                                                   ([dict(w, other=True), dict(p, other=True)], "count"), ([W.site_part("mlp", 0, "F", "attn", 23, 0.5, "S")], "score"))]
    bad = [W.spec_reason([p], "main", "score"), W.spec_reason([p], "pythia", "decode", 24, 16),
           W.spec_reason([p, {"part": "out", "map": "U", "layers": [[1, 2]]}], "pythia", "score", 24, 16),
           W.spec_reason([W.site_part("resid", 0, "F", "resid", 3)], "pythia", "score", 24, 16), W.spec_reason([W.site_part("attn", 16, "F", "resid", 3)], "pythia", "score", 24, 16),
           W.spec_reason([W.site_part("resid", 4, "F", "resid", 25)], "pythia", "score", 24, 16), W.spec_reason([W.site_part("resid", 4, "F", "attn", 24)], "pythia", "score", 24, 16),
           W.spec_reason([dict(p, map="U")], "pythia", "score", 24, 16), W.spec_reason([dict(p, donor="X")], "pythia", "score", 24, 16),
           W.spec_reason([dict(p, other=True)], "pythia", "score", 24, 16), W.spec_reason([p, p], "pythia", "score", 24, 16),
           W.spec_reason([dict(p, what="F")], "H", "score")]
    grid = WC.site_grid([{"kind": "resid", "layer": 4, "what": "F-S"}, {"kind": "resid", "layer": 16, "what": "F"}], [{"kind": "resid", "layer": 6}, {"kind": "resid", "layer": 24}],
                        [0.25, 1.0], [w], True)
    check("wire site part: valid alone, on top of a weights pair, with S in F's place and with another item in a count; refused on main, in a "
          "decode, beside out, from a residual at layer 0 or an attention write at 16, onto a residual past the final norm's input or an "
          "attention write at the layer count, with another map or donor, with other in a score, twice in a spec, with an unknown key; the "
          "grid writes one spec per donor site, host site and scale on top of the wiring, each followed by its two controls, all valid for a count",
          all(g_ is None for g_ in good) and all(isinstance(b_, str) for b_ in bad) and len(grid) == 2 * 2 * 2 * 3
          and all(W.spec_reason(sp, "pythia", "count", 24, 16) is None for sp in grid) and grid[0] == [w, dict(grid[0][1])] and grid[1][-1]["donor"] == "S"
          and all(q_.get("other") is True for q_ in grid[2]) and grid[3][-1]["scale"] == 1.0, (good, bad, grid[:3]))


def test_right_items() -> None:
    """Why the fit set holds right items (the spell search, wire_2u_h): on a toy host (`score`'s own path; two tokens and the closing), a
    wiring that turns two departing items right and breaks two items the host had right climbs on the departing items alone (the old fit
    set: seq above 0, the registered input) and falls on the fit set with the right items (seq below 0, and below the old set's), whose
    host alone's exact is 0.5, carried as host_alone beside every score result."""
    tb = {0: b"a", 1: b"b", 2: b'"'}
    J = SimpleNamespace(to_bytes=tb, use_kv=False)
    good, bad = torch.tensor([4.0, 0.0, 0.0]), torch.tensor([0.0, 4.0, 0.0])          # a row whose argmax is the gold token "a" or not

    def run(ids, vec, spec, cache=None, last=1):
        right = (ids[0] == 1) == bool(spec)      # ids[0] 1: a departing item (right only with the wiring); 2: a right item (broken by it)
        first = (good if right else bad) * (2.0 if ids[0] == 2 else 1.0)              # the wiring breaks a right item harder than it mends a departing one
        rows = torch.stack([first, torch.tensor([0.0, 0.0, 4.0])])
        return rows[0] if last == 1 else rows
    J.run = run
    item = lambda k: {"ids": [k, 9], "vec": {"rows": [1]}, "target": 0, "ids_seq": [k, 9], "vseq": {"rows": [1]}, "gold_ids": [0, 2]}      # noqa: E731
    old, new, w = [item(1), item(1)], [item(1), item(1), item(2), item(2)], [{"part": "weights", "pairs": [[0, 0, 0, 0]]}]
    s_old, s_new = W.score(J, old, w, W.baselines(J, old)), W.score(J, new, w, W.baselines(J, new))
    b_new = W.baselines(J, new)
    check("wire fit set with right items: a wiring that breaks items the host had right climbs on the departing items alone (seq above 0, "
          "the registered input) and falls on the set with the right items (seq below 0 and below the old set's); the host alone's exact "
          "there is 0.5",
          s_old["seq"] > 0 and s_new["seq"] < 0 and s_new["seq"] < s_old["seq"] and s_new["host_alone"]["exact"] == 0.5 == b_new["exact"]["full"],
          (s_old, s_new))


def test_off_lists() -> None:
    """The client's standard list of F's parts switched off (`off_list`: 273 specs, each valid for the service) and its cumulative specs
    (`off_steps`) on made-up results: the parts ordered by how little their removal changed the value, in growing sets."""
    wiring = [{"part": "weights", "pairs": [[12, 6, 12, 6], [13, 2, 13, 12]]}]
    specs = WC.off_list(wiring, "S")
    val = [0.5] + [0.5 - 0.001 * ((7 * i) % 13) for i in range(1, 273)]
    res = [{"count": {"share": v}} for v in val]
    steps = WC.off_steps(specs, res, "count", [1, 3, 272])
    order = sorted(range(1, 273), key=lambda i: (abs(val[i] - 0.5), i))
    off = lambda sp: next(p for p in sp if p["part"] == "donor_off")      # noqa: E731
    check("wire donor_off lists: the standard list holds the wiring with nothing off, then each of F's 256 body heads and 16 body MLPs alone "
          "(273 specs, each valid for a score or count request and refused in a decode); the cumulative specs switch off the parts that "
          "changed the value least first, together, in sets of the given sizes, with the list's replacement",
          len(specs) == 273 and all(W.spec_reason(sp, False, "score") is None and W.spec_reason(sp, False, "count") is None for sp in specs)
          and W.spec_reason(specs[1], False, "decode") is not None and off(specs[0])["heads"] == [] and off(specs[1])["heads"] == [[0, 0]]
          and off(specs[-1])["mlps"] == [15] and [len(off(sp)["heads"]) + len(off(sp)["mlps"]) for sp in steps] == [1, 3, 272]
          and off(steps[0]) == {"part": "donor_off", "heads": off(specs[order[0]])["heads"], "mlps": off(specs[order[0]])["mlps"], "with": "S"}
          and all(p_ in steps[2] for p_ in wiring), (order[:3], [off(sp) for sp in steps[:2]]))


def test_llama_adapter() -> None:
    """`bytegraft_dryrun_host_llama`'s checks of `LlamaHost` on three tiny random LlamaForCausalLM configs (the second builder's test)."""
    res = [r_ for name, kw in HL.CONFIGS.items() for r_ in HL.run(name, kw)]
    check(f"wire Llama adapter (bytegraft_dryrun_host_llama, {len(res)} checks on SmolLM2's and DeepSeek-Coder's configs in miniature): known "
          "answer 13, the rotary terms, the attention output, each head's slice, every head's own weights through WeightsSwap with and "
          "without a prefix cache, and the moved weights' sums, each with its failing input", all(ok for _, ok in res), [k for k, ok in res if not ok])


def test_llama_service(tmp: pathlib.Path, fx: dict) -> None:
    """The service on a Llama-type host (`--host smollm2`, `wire_llama_core`: a tiny random LlamaForCausalLM of 20 layers and 32 heads of
    2, its output rows a linear image of main's on the shared tokens, the quote rule `QQQuote`), with no --exact-spec (an unseen host):
    its known answers, the loud line that counts are not yet tied to decodes, the host heads past F's 16, and a stop read between the
    specs of a decode request."""
    proc = serve(fx, tmp, "llama", ["--host", "smollm2", "--idle-s", "120", "--fresh-from", str(fx["root"] / "pair1_metrics.json"),
                                    "--questions", str(fx["root"] / "questions.jsonl"), "--stop-every-s", "0", "--kv"], wait=False,
                 core="infra.aws_pg.jobs.bytegraft_dryrun_join:wire_llama_core")
    out, t0 = tmp / "llama" / "out", time.time()
    while not (out / "alive").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the llama service did not finish its start-up"
        time.sleep(1)
    store, run = BC.Folder(tmp / "llama_public"), BC.Folder(tmp / "llama")
    specs = [[], [{"part": "weights", "pairs": [[19, 31, 12, 6]]}], [{"part": "out", "map": "U", "layers": [[3, 4], [15, 19]]}],
             [{"part": "direct", "map": "U", "scale": 0.5}], [{"part": "weights", "pairs": [[19, 32, 12, 6]]}], [{"part": "out", "map": "U", "layers": [[3, 20]]}],
             [{"part": "rot", "layer": 3}]]
    sw = WC.request(store, run, "laptop", "score", specs)
    el_ok, el = every_kind(store, run, tmp / "llama_every.jsonl", (20, 32), False, True)
    sl_ok, slk = site_kinds(store, run, 20)
    check("wire on a Llama-type host, a site part through every request kind that takes it (`site_kinds`), on the key-value cache path", sl_ok, slk)
    check("wire on a Llama-type host with the key-value cache (--kv), every request kind the client sends (`every_kind`): the sweep of "
          "BATCH + 1 single pairs runs one full batch and a remainder through score_batch", el_ok, el)
    dspecs = [[{"part": "weights", "pairs": [[13, 2 + k, 12, 6]]}] for k in range(6)]
    name = SC.submit(store, "laptop", {"kind": "decode", "specs": dspecs, "items": "select"})
    rows_f = out / "decodes" / f"{name}.jsonl"
    while not (rows_f.exists() and rows_f.read_text().strip()):          # the first spec is under way: stop.json now
        assert proc.poll() is None and time.time() - t0 < 1500, "the decode request did not start"
        time.sleep(0.05)
    run.put("stop.json", b"{}")
    dres = SC.wait_for(store, name, run)["results"]
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    g = m["steps"]["summary"]["gates"]
    check("wire on a Llama-type host (a tiny LlamaForCausalLM of 20 layers and 32 heads through LlamaHost, F's fakes of 16 as donors, no "
          "exact-spec file, the key-value cache on): known answers 1, 1b, 6, 7, 8, 9, 12, 13, 14, 15a, 15b, 16 and 22 (on the host alone), 19 (the U map between the "
          "tokenizers), 20 and 21 (the writes at o_proj's output against the sequential layer's definition in float64) true; the step "
          "counts_tied says counts are not yet tied to decodes; 23 and the map readout are not run on an unseen host; host head 31 scores "
          "and head 32 is refused, out onto host layer 19 scores and onto 20 is refused, rot is refused; the host step records the adapter, "
          "the geometry and row 0's token; a stop.json written while a decode request runs ends it after the spec under way, whose rows are "
          "whole, the rest answered as stopped, and the service then ends",
          proc.returncode == 0 and set(k.split()[0] for k in g) == {"1", "1b", "6", "7", "8", "9", "12", "13", "14", "15a", "15b", "16", "19", "20", "21", "22", "24a", "24b", "24c", "24d", "25", "26a", "26b", "26d",
                                                                   "27a", "27b", "27c", "27e", "27f"}
          and all(g.values()) and m["steps"]["counts_tied"]["tied_to_decodes"] is False and "NOT YET TIED" in m["steps"]["counts_tied"]["why"]
          and "known_answer_23" not in m["steps"] and "map_readout" not in m["steps"] and set(m["steps"]["known_answer_16"]["specs"]) == {"the host alone"}
          and m["steps"]["host"]["adapter"] == "llama" and m["steps"]["host"]["geometry"] == [20, 32, 2] and m["steps"]["host"]["row0_token"] == "<|endoftext|>"
          and m["steps"]["known_answer_21"]["largest_relative_gap"] <= W.EXACT64 and m["steps"]["known_answer_21"]["one_layer_earlier"] >= W.RULE_ROOM * W.EXACT64
          and all({"first", "seq", "exact"} <= set(r_) and r_["tied_to_decodes"] is False for r_ in sw[:4]) and all("error" in r_ for r_ in sw[4:])
          and all("host alone only" in k for k in g if k.split()[0] in ("16", "22"))
          and dres[0]["decode"]["items"] == 8 and all(r_.get("stopped") for r_ in dres[1:]) and len(rows_f.read_text().splitlines()) == 8
          and m["steps"]["summary"]["why"] == "stopped: stop.json, read during a request",
          (sw, dres, g, m["steps"].get("summary"), se[-2000:]))


def test_exact_closing(tmp: pathlib.Path, fx: dict) -> None:
    """Known answer 16's rule and its registered inputs on toy hosts (`ForcedText`, the fakes' byte vocabulary with two tokens added: 298
    spells "Q", 299 the closing quote and a newline together, as dolma2's ` "\n`). (a) The gold answer and then a newline: strict wrong,
    exact by bytes false (agree); over the gold alone exact is true (disagree, the seq view before gold + closing). (b) The gold and then
    token 299: strict right, exact by bytes true (agree), seq's last position the log-sum-exp over the tokens that begin with the closing;
    the token-equality rule is false (disagree, the registered input of the by-bytes rule; H's exact read 0.0 for every wiring by it).
    (c) "Q" as token 298, then the rest: strict right, by bytes wrong and counted apart as other tokens. The count (`count_items`) gives
    the same flags and records. Known answers 16 and 22 need a right item: a wiring whose items are all wrong, (a), fails them."""
    lib = D.boot(tmp / "ex", "wire_core", D.dev_items())
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = W.WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, D.order())
    x = next(y for y in I.load_set(fx["root"] / "dev.jsonl") if y["task"] in SEL.EDIT)
    prompt = [J.otok.bos_token_id] + J.otok.encode(x["context"], add_special_tokens=False)
    gold, closed = J.otok.encode(x["gold"]), J.otok.encode(x["gold"] + Z.closing(x))
    J.models["O"] = ForcedText(o, len(prompt), gold + [ord("\n")] * 8)
    entry = lambda g: {"decode_item": BJ.strictify(x, Z), "ids_seq": prompt + g[:-1], "gold_ids": g, "vseq": {"rows": []}}      # noqa: E731
    J.to_bytes = dict(J.to_bytes) | {298: b"Q", 299: b'"\n'}
    with_closing, without = W.exact_against_decode(J, [entry(closed)], []), W.exact_against_decode(J, [entry(gold)], [])
    J.models["O"] = ForcedText(o, len(prompt), gold + [299] + [ord("\n")] * 8)
    merged = W.exact_against_decode(J, [entry(closed)], [])
    logits_b = J.run(prompt + closed[:-1], {"rows": []}, [], None, len(closed))
    seq_b, token_rule = W.measure(J, "seq", logits_b, closed)[0], logits_b.argmax(-1).tolist() == closed
    seq_token = float(torch.log_softmax(logits_b.double(), -1)[torch.arange(len(closed)), torch.tensor(closed)].mean())
    count_b = W.count_items(J, [BJ.strictify(x, Z)], [[]])[0][0]
    J.models["O"] = ForcedText(o, len(prompt), [298] + gold[1:] + [ord('"')] + [ord("\n")] * 8)
    split = W.exact_against_decode(J, [entry(closed)], [])
    count_c = W.count_items(J, [BJ.strictify(x, Z)], [[]])[0][0]
    check("wire exact by bytes on toy hosts: (a) the gold answer and then a newline: strict wrong, exact by bytes over gold + closing false "
          "(agree), over the gold alone true (disagree, known answer 16's input before gold + closing); (b) the gold and then the closing "
          "and a newline in one token: strict right, exact by bytes true (agree), and the token-equality rule false (the registered input of "
          "the by-bytes rule), seq's last position read over every token that begins with the closing (above the gold token's alone); "
          "(c) 'Q' in another token: strict right, by bytes wrong, counted apart as other tokens (first failing position 0, argmax 'Q'); the "
          "count gives (b) right and (c) wrong with its other-tokens record; known answers 16 and 22 need a right item: (a) alone fails them, "
          "(b) passes; the decoded token ids are kept",
          with_closing["rows"][0]["kind"] == "agree" and not with_closing["rows"][0]["strict"] and without["disagree"] == 1
          and without["rows"][0]["exact"] and with_closing["rows"][0]["generated"].startswith(x["gold"])
          and merged["rows"][0]["kind"] == "agree" and merged["rows"][0]["strict"] and merged["rows"][0]["exact"] and not token_rule and seq_b > seq_token + 100
          and split["rows"][0]["kind"] == "other_tokens" and split["apart"] == 1 and split["rows"][0]["strict"] and not split["rows"][0]["exact"]
          and split["rows"][0]["fail"] == 0 and split["rows"][0]["argmax_bytes"] == "Q"
          and count_b["right"] and not count_c["right"] and count_c["other_tokens"] and count_c["fail"] == 0 and count_c["argmax_bytes"] == "Q"
          and not W.seen_right({"the host alone": with_closing, "the exact-spec file": with_closing}) and W.seen_right({"the host alone": with_closing, "the exact-spec file": merged})
          and merged["rows"][0]["tokens"][:3] == gold + [299],
          (with_closing, without, merged, split, count_b, count_c, seq_b, seq_token))


def test_pythia_service(tmp: pathlib.Path, fx: dict) -> None:
    """The service with the host of another family (`--host pythia`) on the fakes, the host a tiny random GPT-NeoX of 18 layers
    (`wire_neox_core`): its known answers, a score, the refusals, a decode with stored rows."""
    exact = [{"part": "out", "map": "U", "layers": W.proportional_layers(16, 18), "scale": 1.0}]       # right on the fakes' items (the quote rule `QQQuote`)
    (fx["root"] / "exact_spec.json").write_text(json.dumps(exact))
    proc = serve(fx, tmp, "pythia", ["--host", "pythia", "--idle-s", "120", "--fresh-from", str(fx["root"] / "pair1_metrics.json"),
                                     "--exact-spec", str(fx["root"] / "exact_spec.json"), "--questions", str(fx["root"] / "questions.jsonl"), "--kv"], wait=False,
                 core="infra.aws_pg.jobs.bytegraft_dryrun_join:wire_neox_core")
    out, t0 = tmp / "pythia" / "out", time.time()
    while not (out / "alive").exists():
        assert proc.poll() is None, proc.communicate()[1][-3000:]
        assert time.time() - t0 < 900, "the pythia service did not finish its start-up"
        time.sleep(1)
    store, run = BC.Folder(tmp / "pythia_public"), BC.Folder(tmp / "pythia")
    specs = [[], [{"part": "weights", "pairs": [[17, 3, 12, 6]]}], [{"part": "weights", "pairs": [[10, 3, 13, 11, 0.5], [0, 0, 15, 15]], "scale": 2.0}],
             [{"part": "weights", "pairs": [[17, 3, 13, 11], [10, 3, 13, 11, 0.5]], "donor": "S"}],
             [{"part": "out", "map": "U", "layers": [1]}], [{"part": "weights", "pairs": [[10, 3, [[12, 6, 1.0]]]]}],
             [{"part": "weights", "pairs": [[10, 3, 12, 6]], "add": True}], [{"part": "weights", "pairs": [[18, 3, 12, 6]]}],
             [{"part": "weights", "pairs": [[10, 3, 12, 6]], "other": True}], [{"part": "weights", "pairs": [[10, 3, 12, 6]], "donor": "X"}],
             [{"part": "out", "map": "U", "layers": [[3, 4], [15, 17]]}], [{"part": "weights", "pairs": [[17, 3, 12, 6]]}, {"part": "direct", "map": "U", "scale": 0.5}],
             [{"part": "out", "map": "proc", "layers": [[3, 4]]}], [{"part": "rot", "layer": 3}], [{"part": "out", "map": "U", "layers": [[3, 18]]}]]
    sw = WC.request(store, run, "laptop", "score", specs)
    dec = WC.request(store, run, "laptop", "decode", [specs[1]], "check")
    dec_o = WC.request(store, run, "laptop", "decode", [[{"part": "weights", "pairs": [[17, 3, 12, 6]], "other": True}]], "check")
    dec_tf = [WC.request(store, run, "final", "decode", [specs[1]], k_)[0] for k_ in ("test", "fresh")]
    refused = [WC.ask(store, run, "laptop", {"kind": k_})[1] for k_ in ("match", "screen")]
    cspecs = [exact, [], [{"part": "weights", "pairs": [[17, 3, 12, 6]], "donor": "S"}, {"part": "direct", "map": "U"}],
              [{"part": "weights", "pairs": [[17, 3, 12, 6]], "other": True}]]
    cnt, dec_c = WC.request(store, run, "laptop", "count", cspecs, "check"), WC.request(store, run, "laptop", "decode", cspecs, "check")
    wiring = [{"part": "weights", "pairs": [[10, 7, 12, 8], [13, 2, 12, 6]]}]                  # donor_off: F's parts switched off under a wiring
    ospecs = [wiring + [{"part": "donor_off", "heads": [], "mlps": [], "with": "mean"}], wiring + [{"part": "donor_off", "heads": [[12, 6]], "mlps": [], "with": "mean"}],
              wiring + [{"part": "donor_off", "heads": [[3, 1]], "mlps": [11], "with": "S"}]]
    osc, ocnt = WC.request(store, run, "laptop", "score", [wiring] + ospecs), WC.request(store, run, "laptop", "count", [wiring] + ospecs, "check")
    orc = [{"part": "weights", "pairs": [[4, 3, 0, 0], [10, 7, 0, 0]], "donor": "oracle"}]                 # the oracle (step 41)
    o_sc, o_cnt, o_dec = (WC.request(store, run, "laptop", k_, [orc], *(["check"] if k_ != "score" else [])) for k_ in ("score", "count", "decode"))
    o_bad = WC.request(store, run, "laptop", "score", [[{"part": "weights", "pairs": [[4, 3, 12, 6]], "donor": "oracle"}],
                                                       [{"part": "weights", "pairs": [[4, 3, 0, 0]], "donor": "oracle", "add": True}]])
    o_greedy = WC.ask(store, run, "laptop", {"kind": "greedy", "candidates": orc, "by": "seq"})[1]
    obad = WC.request(store, run, "laptop", "decode", ospecs[:1], "check") + WC.request(store, run, "laptop", "score", [
        wiring + [{"part": "donor_off", "heads": [[16, 0]], "with": "mean"}], [{"part": "out", "map": "U", "layers": [[3, 4]]}, {"part": "donor_off", "with": "S"}],
        wiring + [{"part": "donor_off", "with": "zero"}]])
    ep_ok, ep = every_kind(store, run, tmp / "pythia_every.jsonl", (18, 16), False, True)
    sp_ok, spk = site_kinds(store, run, 18)
    check("wire on pythia, a site part through every request kind that takes it (`site_kinds`), on the key-value cache path", sp_ok, spk)
    check("wire on pythia with the key-value cache (--kv), every request kind the client sends (`every_kind`): the sweep of BATCH + 1 "
          "single pairs runs one full batch and a remainder through score_batch", ep_ok, ep)
    cnt_rows = [json.loads(z) for z in (tmp / "pythia" / cnt[0]["rows"]).read_text().splitlines()]
    dec_rows = [json.loads(z) for z in (tmp / "pythia" / dec_c[0]["rows"]).read_text().splitlines()]      # one file per request
    cnt_flags = sorted((r_["spec_index"], r_["id"], r_["right"]) for r_ in cnt_rows if not r_["other_tokens"])
    dec_flags = sorted((r_["spec_index"], r_["id"], r_["strict"]) for r_ in dec_rows if (r_["spec_index"], r_["id"]) in {(c_[0], c_[1]) for c_ in cnt_flags})
    run.put("stop.json", b"{}")
    so, se = proc.communicate(timeout=300)
    m = json.loads((out / "metrics.json").read_text())
    g = m["steps"]["summary"]["gates"]
    rows = [json.loads(z) for z in (tmp / "pythia" / dec[0]["rows"]).read_text().splitlines()]
    geo = WC.host_geometry(BC.Folder(tmp / "pythia"))
    ap = WC.all_pairs(geo)
    check("wire on pythia (a tiny GPT-NeoX of 18 layers through NeoXHost, F's fakes of 16 as donors, with the key-value cache: known answers 8 "
          "and 9 run): known answers 1, 1b (the empty spec's "
          "texts are the host's own), 6 (crossed pairs, from S too), 7, 12, 13 (the identity pair at every layer), 14 (moved weights sum to "
          "1) and 15a, 15b (a crossed spec through WeightsSwap against the reference from the definition) true; S's weights score; a decode "
          "with another item's donors and the final-read lists test and fresh run; other in a score request and donor X are refused; the "
          "host step records the geometry and row 0; scores of weights pairs on host layers past F's 16 come back with first, seq and exact, "
          "the empty spec 0; out with bare layers, a mixture, add and host layer 18 are refused with a reason, and out through proc, rot and "
          "out onto host layer 18; out U with [F layer, host layer] pairs and direct U beside a weights pair score; known answers 19 (the U "
          "map between the tokenizers: 257 shared tokens, held-out error below the mean predictor's and the shuffled fit's), 20 (S minus S "
          "leaves the gold log-odds, F minus S moves them) and 21 (the writes against the layer's definition in float64) true, and the map "
          "readout decodes the check list for out U and direct U; known answers 16 and 22 (the exact flag by bytes and the count's flags "
          "against strict decodes, each seeing a right item under the exact-spec file, out U) true, with the decoded token ids stored; a count "
          "request on the check list (out U, the host alone, S's weights beside direct U, another item's donors) gives per item the flags "
          "a decode of the same specs gives, with rows stored and the other item recorded; donor_off (24a to 24d true): a wiring with nothing "
          "of F switched off scores and counts as the wiring itself, one of its own heads switched off scores differently, a head and an MLP "
          "given S's run; donor_off in a decode, on F layer 16, beside out, or with a replacement that is not mean or S is refused; the board "
          "records the donor_off part; the oracle (26a, 26b, 26d true) scores, counts and decodes with uses_gold marked, refuses donor head "
          "fields and add, and is refused as a greedy's candidate; a decode stores its rows; match and screen are "
          "refused; the host alone's decoded counts and the fit counts are saved, with the fit items that have no deciding row; the cache "
          "holds what cache_layout says for the host's geometry; the client's pairs, from the run's geometry, list all 18 x 16 host heads "
          "against F's 256 (review C1)",
          proc.returncode == 0 and set(k.split()[0] for k in g) == {"1", "1b", "6", "7", "8", "9", "12", "13", "14", "15a", "15b", "16", "19", "20", "21", "22", "23", "24a", "24b", "24c", "24d", "25", "26a", "26b", "26d",
                                                                   "27a", "27b", "27c", "27e", "27f"} and all(g.values())
          and m["steps"]["known_answer_16"]["specs"]["the exact-spec file"]["right"] > 0 and m["steps"]["known_answer_22"]["specs"]["the exact-spec file"]["right"] > 0
          and all(len(r_["tokens"]) > 0 for r_ in m["steps"]["known_answer_16"]["specs"]["the exact-spec file"]["rows"])
          and cnt_flags == dec_flags and [c_["count"]["items"] for c_ in cnt] == [4] * len(cnt) and sum(c_["count"]["right"] for c_ in cnt) > 0
          and all(r_["other"] not in (None, r_["id"]) for r_ in cnt_rows if r_["spec_index"] == 3) and m["steps"]["fit"]["score_gold"] == "gold+closing by bytes"
          and (osc[1]["first"], osc[1]["seq"]) == (osc[0]["first"], osc[0]["seq"]) and osc[2]["first"] != osc[0]["first"] and all({"first", "seq"} <= set(r_) for r_ in osc)
          and ocnt[1]["count"]["right"] == ocnt[0]["count"]["right"] and all("count" in r_ for r_ in ocnt) and all("error" in r_ for r_ in obad)
          and o_sc[0]["uses_gold"] is True and o_cnt[0]["uses_gold"] is True and o_dec[0]["uses_gold"] is True and "seq" in o_sc[0]
          and o_dec[0]["decode"]["items"] == 4 and all("error" in r_ for r_ in o_bad) and "refused" in o_greedy
          and m["steps"]["known_answer_26"]["share_set"] > 0
          and any(any(p_.get("part") == "donor_off" for p_ in b_["spec"]) for b_ in (json.loads(z) for z in (out / "board.jsonl").read_text().splitlines()))
          and m["steps"]["maps"]["u_map"]["shared_tokens"] == 257 and m["steps"]["maps"]["how"] == "made"
          and m["steps"]["known_answer_20"]["largest_s_minus_s"] == 0.0 and m["steps"]["known_answer_21"]["largest_relative_gap"] <= W.EXACT64
          and set(m["steps"]["map_readout"]) == {"host_alone", "items", "out U", "direct U", "seconds"} and m["steps"]["map_readout"]["items"] == 4
          and m["steps"]["map_readout"]["out U"]["spec"][0]["layers"][-1] == [15, 17]
          and all({"first", "seq", "exact"} <= set(r_) for r_ in sw[10:12]) and all("error" in r_ for r_ in sw[12:])
          and set(m["steps"]["known_answer_16"]["specs"]) == {"the host alone", "the exact-spec file"}
          and len(m["steps"]["known_answer_6"]["checks"]) == 3 and m["steps"]["known_answer_6"]["checks"][2]["donor"] == "S"
          and sw[3]["first"] != sw[1]["first"] and dec_o[0]["decode"]["items"] == 4
          and all(r_["other"] not in (None, r_["id"]) for r_ in (json.loads(z) for z in (tmp / "pythia" / dec_o[0]["rows"]).read_text().splitlines()))
          and [d_["decode"]["list"] for d_ in dec_tf] == ["test", "fresh"] and dec_tf[1]["decode"]["items"] == len(fx["fresh"])
          and m["steps"]["host"]["geometry"] == [18, 16, 4] and "row 0" in m["steps"]["host"]["row0"]
          and (sw[0]["first"], sw[0]["seq"]) == (0.0, 0.0) and all({"first", "seq", "exact"} <= set(r_) for r_ in sw[1:4]) and all("error" in r_ for r_ in sw[4:10])
          and len(rows) == dec[0]["decode"]["items"] and all("refused" in r_ for r_ in refused)
          and set(m["steps"]["host_alone"]["decoded"]) == {"check", "select"} and m["steps"]["host_alone"]["fit_counts"]["fit_items"] > 0
          and layout_ok(m) and geo == (18, 16) and len(m["steps"]["known_answer_13"]["per_layer"]) == 18
          and m["steps"]["known_answer_13"]["forward"]["parameter_dtypes"] == ["torch.float32"] and "worst" in m["steps"]["known_answer_13"] and len(ap) == 18 * 16 * 256 and ap[-1][0]["pairs"] == [[17, 15, 15, 15]]
          and {sp[0]["pairs"][0][0] for sp in ap} == set(range(18)) and set(m["steps"]["fit"]["no_deciding_row"]) == {"first", "seq"},
          (sw, refused, g, se[-2000:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_wire", a.out)
    t0 = time.time()
    fx = fixture(tmp / "fx")
    test_cache_budget(tmp, fx)
    test_retry(tmp)
    test_greedy()
    test_off_lists()
    test_oracle_pointer()
    test_yes_no()
    test_yes_no_fit(tmp)
    test_edit_fit(tmp)
    test_site_specs()
    test_right_items()
    test_llama_adapter()
    test_neox()
    test_screen_olmo2()
    test_kv_olmo2()
    test_batch_olmo2()
    test_service(tmp, fx)
    test_spaces(tmp, fx)
    test_exact_closing(tmp, fx)
    test_other_map(tmp, fx)
    test_pythia_service(tmp, fx)
    test_llama_service(tmp, fx)
    test_registered(tmp, fx)
    print(f"checks: {COUNT['checks']}; {round(time.time() - t0, 1)} s")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_WIRE_OK")


if __name__ == "__main__":
    main()
