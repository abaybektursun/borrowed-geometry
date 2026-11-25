"""Question q_token_rows (bench_3): F (allenai/Bolmo-1B) as the host; O's (allenai/OLMo-2-0425-1B) residual-stream rows written in place of
F's prompt rows at one early point, rows matched by byte span (no map); F then generates; both task sets scored.

1. Conventional version: stitch the better model's hidden states into the weaker model at a layer where the two were trained to agree
   (model stitching), and score both task sets.
2. Doing it: yes, as a bench question in GPU-minutes.
3. Intention: a single joined system above both parents on the two-set mean. Surprise: questions rise to O's level and CUTE stays. If
   both hold, composite items come next; if the questions do not rise, F's deficit is not in its reading of the prompt; if CUTE falls,
   which rows must stay F's is the next search problem.

Items: pair_1's 400 Jeopardy questions (5-shot; F decodes 48 bytes; the answer is the text before the first double quote, closed within
48 bytes, headline SQuAD-normalized exact match: `bytegraft_jeopardy.flags` of research/bytegraft-tails, copied below) and its 240 CUTE
items (strict: the decode runs to len(gold + closing quote) bytes and must equal them, as `bytegraft_score.decode_strict`).

Points (bytegraft_bench.py:45, `Interchange` bytegraft_pointer.py:243-252): "input" is the stream entering body layer 0 (F: the pooled patch
embedding after out_projection; O: the token embedding; S: as F); "3" is body layer 3's output, after 4 of 16 layers (Bolmo stage 1 trained
the byte encoder so that O's first four layers give O's states, GRAFT.md:63); "7" is body layer 7's output, after 8 of 16 (the middle).

Rows. F's prompt rows are BOS, then one per patch that ends at a boundary at or before the last prompt byte (`prompt_boundaries`); O's are
BOS, then one per token. A host row is written when its byte span equals a donor row's (BOS left out, as pointer_1's donor rows and
q_emergent_contains). F's last prompt row (the patch ending at the last prompt byte) runs on the first cached step, after the forced step
decided that boundary from the prefill rows (bytegraft_score.py:6-8); a write on the prefill rows can remove it, and a requested row that is
not a prompt row fails the request, which stops the server (bytegraft_bench.py:340). So every edited decode whose last row is matched
follows a one-byte decode with the same prefill writes (the same computation through that step), and the last row is written only when
that decode keeps the boundary. The donor vectors stay on the server: each edit names a capture by request id; the laptop never downloads
an npz.

Known answers, each stops the script: (a) F alone reproduces pair_1's stored F records (questions: answer text, closed and normalized flags,
and the stored text, which ends at the closing quote, is a prefix of ours; CUTE: the text and the strict flag); (b) F's own rows captured
and written back at the same rows and the three points change no text (24 questions, 24 CUTE items); (c) every written row has the same
byte span in the donor's rows and in the parse of the host decode that wrote it (asserted on every decode); shares recorded per item.

Design: the 400 questions split by a fixed seed into 100 fit and 300 test; all three points on the fit half; the point with the highest fit
accuracy (ties: the earliest) is read on the test half, with two controls (O's rows from another test question by a fixed derangement,
rows matched by the host row's O index from the start; S's rows from the same question, matched by span), and on all 240 CUTE items.
Readings (frozen; paired bootstrap over items, 2,000 draws, 95% percentile interval): R1, R2, R3 in `readings`.

    PYTHONPATH=. python3 studies/bytegraft/bench/q_token_rows.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_3
    PYTHONPATH=. python3 studies/bytegraft/bench/q_token_rows.py --selftest     (weight-free: scorer, split, bootstrap, rows, request checks)
"""
import argparse
import json
import pathlib
import random
import re
import string
import sys
import time

import numpy as np

from infra.aws_pg.jobs.bytegraft_bench import EDITS, OPS, POINTS as BENCH_POINTS
from infra.pg import bytegraft_bench_client as T

R = "s3://pg-lineage-769063704696/results/bytegraft/"
ITEMS, PAIR, PUBLISHED = (R + "bank/jeopardy_1/out/jeopardy_items_5shot.jsonl", R + "pair/pair_1/out/decodes.jsonl",
                          R + "bank/smoke_7/season_1/published.jsonl")
OUT = pathlib.Path("studies/bytegraft/results/bench_q3")
POINTS = ["input", "3", "7"]
MEANING = {"input": "the stream entering body layer 0 (F, S: pooled patch embedding after out_projection; O: token embedding)",
           "3": "body layer 3's output, after 4 of 16 layers (the stage-1 agreement point)",
           "7": "body layer 7's output, after 8 of 16 layers (the middle of the body)"}
Q_BYTES, N_FIT, N_ID, SEED, DRAWS = 48, 100, 24, 20261110, 2000
MODELS = ("S", "S+P0", "F", "O", "O+P0")
ARTICLES = re.compile(r"\b(a|an|the)\b")


# ------------------------------------------------------------------------------------------------ scoring (copied from bytegraft_jeopardy)
def normalize(s: str) -> str:
    """SQuAD's answer normalization: lower case, punctuation removed, the articles a, an, the removed, spaces collapsed."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(ARTICLES.sub(" ", s).split())


def flags(generated: str, gold: str) -> dict:
    """A question's record from its decoded text (latin-1): the answer before the first double quote, strict and normalized exact match,
    closed (a quote within the decoded bytes)."""
    answer = generated.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]
    closed = b'"' in generated.encode("latin-1")
    return {"answer": answer, "strict": closed and answer == gold, "normalized": closed and normalize(answer) == normalize(gold), "closed": closed}


def closing(gold: str) -> str:
    """`bytegraft_score.closing`: ` "` after a spaced answer, `"` otherwise."""
    return ' "' if gold.startswith(" ") else '"'


def score(it: dict, res: dict) -> dict:
    """A decode's record: the text, and for a question its flags (`right` = normalized), for CUTE strict (`right`, checked against the
    server's `correct`)."""
    if it["set"] == "q":
        f = flags(res["generated"], it["gold"])
        return {"generated": res["generated"], **f, "right": f["normalized"]}
    strict = res["generated"].encode("latin-1") == (it["gold"] + closing(it["gold"])).encode("utf-8")
    assert strict == bool(res["correct"]), (it, res["generated"], res["correct"])
    return {"generated": res["generated"], "right": strict}


# ------------------------------------------------------------------------------------------------ split, statistics, readings
def split(ids: list) -> tuple:
    order = sorted(ids)
    random.Random(f"{SEED}:q3:split").shuffle(order)
    return order[:N_FIT], order[N_FIT:]


def derangement(ids: list) -> dict:
    """Host id to donor id: a seeded order, each item's donor the next one (cyclic); no item is its own donor."""
    order = sorted(ids)
    random.Random(f"{SEED}:q3:derange").shuffle(order)
    return {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}


def boot(sets: list) -> dict:
    """The mean over the sets of each set's mean, and its 95% percentile interval over DRAWS draws that resample each set's items with
    replacement (seeded). A set of per-item differences gives the paired interval."""
    rng = np.random.default_rng(SEED)
    arrs = [np.asarray(s, dtype=float) for s in sets]
    assert all(len(a) for a in arrs)
    draws = np.mean([a[rng.integers(0, len(a), (DRAWS, len(a)))].mean(1) for a in arrs], axis=0)
    return {"mean": float(np.mean([a.mean() for a in arrs])), "interval": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "n": [len(a) for a in arrs]}


def readings(q: dict, c: dict) -> dict:
    """q: {condition: 0/1 per test question}, conditions F (alone), FO (with O's rows), O (alone, pair_1's stored), and controls; c: the same on
    the 240 CUTE items for F, FO, O. The frozen rules (design item 5)."""
    dq, dc = [a - b for a, b in zip(q["FO"], q["F"])], [a - b for a, b in zip(c["FO"], c["F"])]
    r1, r2, r3 = boot([dq]), boot([dc]), boot([dq, dc])
    donor_gap = float(np.mean(q["O"]) - np.mean(q["F"]))
    said = []
    if r1["mean"] > donor_gap + 0.05:
        said.append("above the donor: read the samples")
    elif r1["interval"][0] > 0:
        said.append("F reads the questions better through the token model's rows")
    if r2["interval"][0] > -0.05:
        said.append("CUTE is kept")
    if r2["interval"][1] < 0:
        said.append("CUTE falls")
    if r3["interval"][0] > 0:
        said.append("above both parents on the two-set mean")
    return {"sentences": said, "R1_questions_FO_minus_F": r1, "O_minus_F_on_test": donor_gap, "R2_cute_FO_minus_F": r2,
            "R3_two_set_mean_FO_minus_F": r3,
            "two_set_mean": {k: float((np.mean(q[k]) + np.mean(c[k])) / 2) for k in ("F", "FO", "O")},
            "questions": {k: boot([v]) for k, v in q.items()}, "cute": {k: boot([v]) for k, v in c.items()},
            "controls_minus_F": {k: boot([[a - b for a, b in zip(v, q["F"])]]) for k, v in q.items() if k not in ("F", "FO", "O")}}


# ------------------------------------------------------------------------------------------------ rows
def f_rows(sp: dict, prompt: str) -> list:
    """Bolmo's prompt rows from a spans or decode result: BOS [0, 0), then one patch per pair of consecutive prompt boundaries (a boundary
    at id position e ends text byte e-1); the patch ending at the last prompt byte is a row only when a boundary sits there."""
    n, ends = len(prompt.encode("utf-8")), sp["prompt_boundaries"]
    assert ends and ends[0] == 0 and ends == sorted(set(ends)) and ends[-1] <= n and len(ends) == sp["prompt_rows"], (ends[:5], n, sp["prompt_rows"])
    rows = [[0, 0]] + [[a, b] for a, b in zip(ends, ends[1:])]
    assert sp["spans"] == (rows if ends[-1] == n else None), "the server's spans disagree with its boundaries"
    return rows


def o_rows(sp: dict, prompt: str) -> list:
    rows = sp["spans"]
    assert rows[0] == [0, 0] and rows[1][0] == 0 and all(a[1] == b[0] for a, b in zip(rows[1:], rows[2:])), "O's rows do not tile the prompt"
    assert rows[-1][1] == len(prompt.encode("utf-8")) and len(rows) == sp["prompt_rows"]
    return rows


def match(host: list, donor: list, n: int) -> dict:
    """Host rows (F's) to donor rows by equal byte span, BOS left out. "pre": [host row, donor row] for the matched rows that end before the
    last prompt byte (the prefill); "last": the pair for the host row that ends at it, when matched (it is then the donor's last row)."""
    where = {tuple(s): i for i, s in enumerate(donor) if i > 0}
    m = {r: where[tuple(s)] for r, s in enumerate(host) if r > 0 and tuple(s) in where}
    last = len(host) - 1 if host[-1][1] == n and len(host) - 1 in m else None
    assert last is None or m[last] == len(donor) - 1
    return {"pre": [[r, m[r]] for r in sorted(m) if r != last], "last": None if last is None else [last, m[last]],
            "host_rows": len(host) - 1, "donor_rows": len(donor) - 1, "boundary_at_end": host[-1][1] == n}


def deranged(plan: dict, donor_rows: int) -> dict:
    """The derangement's rows: each host row of `plan` gets the other question's O row with the same index from the start, when that
    index is one of its prompt rows (`donor_rows` counts BOS)."""
    ok = lambda hd: hd[1] < donor_rows       # noqa: E731
    return {"pre": [hd for hd in plan["pre"] if ok(hd)], "last": plan["last"] if plan["last"] and ok(plan["last"]) else None}


def n_written(pl: dict) -> int:
    return len(pl["pre"]) + (pl["last"] is not None)


# ------------------------------------------------------------------------------------------------ requests
def check(ops: list, arrays: dict) -> None:
    """The server's request rules (bytegraft_bench.py:99-103, :224-293), checked before sending, since one failed request stops the server:
    keys, models, lengths, capture and edit rows, no (point, row) written twice, and each edit's vectors a declared capture of shape
    [len(rows), H]."""
    for i, op in enumerate(ops):
        need, extra = OPS[op["op"]]
        assert need <= set(op) <= need | extra and op["model"] in MODELS and isinstance(op["prompt"], str) and op["prompt"], (i, sorted(op))
        if op["op"] == "decode":
            assert type(op["max_bytes"]) is int and op["max_bytes"] >= 1 and ("gold" not in op or len(op["gold"].encode("utf-8")) == op["max_bytes"])
        cap = op.get("capture")
        if cap is not None:
            assert set(cap) == {"points", "rows"} and cap["points"] and cap["rows"] and set(cap["points"]) <= set(BENCH_POINTS), (i, cap)
            assert len(set(cap["points"])) == len(cap["points"]) and len(set(cap["rows"])) == len(cap["rows"]) and all(type(r) is int and r >= 0 for r in cap["rows"])
        if "edits" in op:
            assert op["edits"], f"op {i}: an empty edit list"
        seen = set()
        for e in op.get("edits", []):
            assert e["kind"] == "replace" and set(e) == EDITS["replace"] and e["point"] in BENCH_POINTS and e["rows"], (i, e)
            assert all(type(r) is int and r >= 0 for r in e["rows"]), (i, e["rows"])
            for r in e["rows"]:
                assert (e["point"], r) not in seen, f"op {i}: row {r} at {e['point']} written twice"
                seen.add((e["point"], r))
            ref = e["vectors"]
            assert set(ref) == {"result", "key"} and T.NAME.match(ref["result"]), ref
            shape = arrays[ref["result"]][ref["key"]]
            assert len(shape) == 2 and shape[0] == len(e["rows"]), f"op {i}: {len(e['rows'])} rows against vectors {shape}"


class Session:
    """Requests to the bench, each logged with its id and server seconds. `ask` waits as `bytegraft_bench_client.Client.ask` does (STATUS,
    LIVE_S, the echoed request) but leaves the result's npz on S3: it checks that the npz exists exactly when arrays are declared and keeps
    the declared shapes, which the edits' checks read."""

    def __init__(self, where: str):
        self.store, self.log, self.arrays = T.open_store(where, T.PROFILE), [], {}

    def ask(self, tag: str, ops: list) -> dict:
        check(ops, self.arrays)
        rid, t0 = T.new_id(), time.time()
        self.store.put(f"in/{rid}.json", json.dumps(ops).encode())
        while not any(name == "result.json" for _, name in self.store.list(f"out/{rid}")):
            assert not any(name == "STATUS" for _, name in self.store.list("")), f"[{tag}] the server exited: {self.store.get('STATUS').decode().strip()}"
            life = T.last_life(self.store)
            quiet = time.time() - (t0 if life is None else life)
            assert quiet <= T.LIVE_S, f"[{tag}] the session has shown no life for {quiet:.0f} s"
            time.sleep(T.POLL_S)
        rec = json.loads(self.store.get(f"out/{rid}/result.json"))
        assert rec["request_id"] == rid and rec["request"] == json.loads(json.dumps(ops)), f"[{tag}] the result does not echo the request"
        assert rec["error"] is None, f"[{tag}] {rid} failed on the server, which has stopped:\n{rec['error']}"
        assert any(name == "result.npz" for _, name in self.store.list(f"out/{rid}")) == bool(rec["arrays"]), f"[{tag}] npz against declared arrays"
        assert len(rec["results"]) == len(ops)
        self.arrays[rid] = rec["arrays"]
        self.log.append({"tag": tag, "request_id": rid, "ops": len(ops), "seconds": rec["seconds"], "wall": round(time.time() - t0, 1),
                         "commit": rec["commit"]})
        print(f"[{tag}] {rid}: {len(ops)} ops, {rec['seconds']:.1f} server s", flush=True)
        return rec


def decode(model: str, it: dict, edits=None, capture=None, one=False) -> dict:
    """One byte (a parse or a capture), or the scored length: a question 48 bytes with no gold (the answer runs to its quote), a CUTE item
    gold + closing quote (strict)."""
    op = {"op": "decode", "model": model, "prompt": it["prompt"]}
    if one:
        op["max_bytes"] = 1
    elif it["set"] == "q":
        op["max_bytes"] = Q_BYTES
    else:
        g = it["gold"] + closing(it["gold"])
        op.update(max_bytes=len(g.encode("utf-8")), gold=g)
    if edits:
        op["edits"] = edits
    if capture:
        op["capture"] = capture
    return op


def captures(plans: dict, keys: list, points: list) -> tuple:
    """Per plan, op "pre" (the donor rows of the prefill rows) and op "last" (the donor row of the last row), each a one-byte decode of the
    donor's prompt that captures those rows at `points`; returns (ops, {key: {"pre": op index or None, "last": ...}})."""
    ops, where = [], {}
    for k in keys:
        pl, w = plans[k], {"pre": None, "last": None}
        for part, rows in (("pre", [d for _, d in pl["pre"]]), ("last", [pl["last"][1]] if pl["last"] else [])):
            if rows:
                w[part] = len(ops)
                ops.append({"op": "decode", "model": pl["donor"], "prompt": pl["prompt"], "max_bytes": 1, "capture": {"points": points, "rows": rows}})
        where[k] = w
    return ops, where


def replace(point: str, hd: list, rid: str, op_index: int) -> dict:
    return {"kind": "replace", "point": point, "rows": [h for h, _ in hd], "vectors": {"result": rid, "key": f"{op_index}.{point}"}}


# ------------------------------------------------------------------------------------------------ the run
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    out = pathlib.Path(a.out)
    read = lambda uri: [json.loads(x) for x in T.read_uri(uri, T.PROFILE).decode().splitlines() if x.strip()]    # noqa: E731
    qs, pair, pub = read(ITEMS), read(PAIR), {x["id"]: x for x in read(PUBLISHED)}
    stored = {(r["id"], r["condition"]): r for r in pair}
    cute = sorted({r["id"] for r in pair if r["task"] != "jeopardy"})
    assert len(qs) == 400 and len(cute) == 240 and len(stored) == len(pair)
    items = {x["id"]: {"set": "q", "prompt": x["context"], "gold": x["gold"], "task": "jeopardy"} for x in qs}
    items.update({i: {"set": "c", "prompt": pub[i]["context"], "gold": pub[i]["gold"], "task": pub[i]["task"]} for i in cute})
    ids, qids = list(items), [x["id"] for x in qs]
    fit, test = split(qids)
    der = derangement(test)
    id_items = fit[:N_ID] + [i for t in sorted({items[i]["task"] for i in cute}) for i in [j for j in cute if items[j]["task"] == t][:2]]
    nb = {i: len(items[i]["prompt"].encode("utf-8")) for i in ids}
    s, res = Session(a.session), {"question": "q_token_rows", "session": a.session, "points": POINTS, "point_meaning": MEANING,
                                  "split": {"seed": SEED, "fit": fit, "test": test}, "derangement": der, "identity_items": id_items, "known": {}}
    out.mkdir(parents=True, exist_ok=True)

    def save(why=None):
        res.update(requests=s.log, server_seconds=round(sum(x["seconds"] for x in s.log), 1), stopped=why)
        (out / "q_token_rows.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"stopped: {why}" if why else "saved", f"; {len(s.log)} requests, {res['server_seconds']} server seconds", flush=True)
        return 1 if why else 0

    # ---- spans; the row map (known answer c, first half)
    r = s.ask("spans", [{"op": "spans", "model": x, "prompt": items[i]["prompt"]} for x in ("F", "O") for i in ids]
              + [{"op": "spans", "model": "S", "prompt": items[i]["prompt"]} for i in test])
    n = len(ids)
    F = {i: f_rows(x, items[i]["prompt"]) for i, x in zip(ids, r["results"][:n])}
    O = {i: o_rows(x, items[i]["prompt"]) for i, x in zip(ids, r["results"][n:2 * n])}
    S = {i: f_rows(x, items[i]["prompt"]) for i, x in zip(test, r["results"][2 * n:])}
    fb = {i: x["prompt_boundaries"] for i, x in zip(ids, r["results"][:n])}
    plans = {("FO", i): {"donor": "O", "donor_id": i, "prompt": items[i]["prompt"], **match(F[i], O[i], nb[i])} for i in ids}
    plans.update({("S", i): {"donor": "S", "donor_id": i, "prompt": items[i]["prompt"], **match(F[i], S[i], nb[i])} for i in test})
    plans.update({("D", i): {"donor": "O", "donor_id": der[i], "prompt": items[der[i]]["prompt"], **deranged(plans[("FO", i)], len(O[der[i]]))} for i in test})
    donor_rows = lambda pl: O[pl["donor_id"]] if pl["donor"] == "O" else S[pl["donor_id"]]     # noqa: E731
    for (c, i), pl in plans.items():
        dr = donor_rows(pl)
        for h, d in pl["pre"] + ([pl["last"]] if pl["last"] else []):     # each written row's span in the host's parse and the donor's
            assert h > 0 and d > 0 and (c == "D" or F[i][h] == dr[d]), (c, i, h, d)
        assert all(F[i][h][1] < nb[i] for h, _ in pl["pre"]) and (pl["last"] is None or F[i][pl["last"][0]][1] == nb[i])
        assert pl["pre"] or pl["last"], f"{c} {i}: no row to write"
    rowmap = {i: {"F_rows": len(F[i]) - 1, "O_rows": len(O[i]) - 1, "boundary_at_end": plans[("FO", i)]["boundary_at_end"],
                  "matched": n_written(plans[("FO", i)]), "share_of_F_rows": n_written(plans[("FO", i)]) / (len(F[i]) - 1),
                  "share_of_O_rows": n_written(plans[("FO", i)]) / (len(O[i]) - 1), "last_matched": plans[("FO", i)]["last"] is not None,
                  **({"S_matched": n_written(plans[("S", i)]), "S_share_of_F_rows": n_written(plans[("S", i)]) / (len(F[i]) - 1),
                      "S_last_matched": plans[("S", i)]["last"] is not None, "D_written_share": n_written(plans[("D", i)]) / n_written(plans[("FO", i)]),
                      "D_last_written": plans[("D", i)]["last"] is not None, "D_donor": der[i]} if i in S else {})} for i in ids}
    summ = lambda key, sel: float(np.mean([rowmap[i][key] for i in sel]))     # noqa: E731
    res["row_map"] = {"request_id": r["request_id"], "items": rowmap, "summary": {
        st: {"share_of_F_rows": summ("share_of_F_rows", sel), "share_of_O_rows": summ("share_of_O_rows", sel),
             "min_share_of_F_rows": min(rowmap[i]["share_of_F_rows"] for i in sel), "boundary_at_end": summ("boundary_at_end", sel),
             "last_matched": summ("last_matched", sel)} for st, sel in (("questions", qids), ("cute", cute))}
        | {"test_S_share_of_F_rows": summ("S_share_of_F_rows", test), "test_S_last_matched": summ("S_last_matched", test),
           "test_D_written_share": summ("D_written_share", test), "test_D_last_written": summ("D_last_written", test)}}
    print("row map", json.dumps(res["row_map"]["summary"]), flush=True)
    n_full = len(ids) + len(id_items) + 3 * N_FIT + 3 * len(test) + len(cute)
    full_bytes = sum((Q_BYTES if items[i]["set"] == "q" else len((items[i]["gold"] + closing(items[i]["gold"])).encode())) * k
                     for i, k in [(i, 1) for i in ids] + [(i, 1) for i in id_items] + [(i, 3) for i in fit] + [(i, 3) for i in test] + [(i, 1) for i in cute])
    res["plan"] = {"F_full_decodes": n_full, "F_answer_bytes": full_bytes, "F_one_byte_decodes_at_most": len(ids) + 3 * N_FIT + 3 * len(test) + len(cute)}
    print("plan", res["plan"], flush=True)
    save()

    # ---- F alone (known answer a); F's own rows captured on the identity items
    own = {i: [h for h, _ in plans[("FO", i)]["pre"]] + ([plans[("FO", i)]["last"][0]] if plans[("FO", i)]["last"] else []) for i in id_items}
    r = s.ask("plain", [decode("F", items[i], capture={"points": POINTS, "rows": own[i]} if i in own else None) for i in ids])
    rid_plain, plain = r["request_id"], dict(zip(ids, r["results"]))
    H = {tuple(v)[1] for v in s.arrays[rid_plain].values()}
    assert len(H) == 1 and all(s.arrays[rid_plain][f"{ids.index(i)}.{p}"] == [len(own[i]), next(iter(H))] for i in own for p in POINTS), "plain captures"
    assert all(plain[i]["prompt_boundaries"] == fb[i] for i in ids), "the full decode's parse differs from the one-byte decode's"
    alone = {i: score(items[i], plain[i]) for i in ids}
    differ = []
    for i in qids:
        st, me = stored[(i, "F")], alone[i]
        if not (me["answer"] == st["answer"] and me["closed"] == st["closed"] and me["normalized"] == st["normalized"]
                and plain[i]["generated"].startswith(st["generated"])):
            differ.append({"id": i, "ours": plain[i]["generated"], "stored": st["generated"]})
    for i in cute:
        st = stored[(i, "F")]
        if not (plain[i]["generated"] == st["generated"] and alone[i]["right"] == bool(st["correct"])):
            differ.append({"id": i, "ours": plain[i]["generated"], "stored": st["generated"]})
    res["known"]["a"] = {"request_id": rid_plain, "questions": len(qids), "cute": len(cute), "differ": differ,
                         "F_alone_questions": float(np.mean([alone[i]["right"] for i in qids])), "F_alone_cute": float(np.mean([alone[i]["right"] for i in cute])),
                         "pass": not differ}
    res["F_alone"] = alone
    print("known a:", res["known"]["a"]["pass"], len(differ), "differ; F alone", res["known"]["a"]["F_alone_questions"], res["known"]["a"]["F_alone_cute"], flush=True)
    if differ:
        return save("known answer (a): F alone does not reproduce pair_1")

    # ---- identity (known answer b)
    r = s.ask("identity", [decode("F", items[i], edits=[{"kind": "replace", "point": p, "rows": own[i], "vectors": {"result": rid_plain, "key": f"{ids.index(i)}.{p}"}}
                                                       for p in POINTS]) for i in id_items])
    changed = [i for i, x in zip(id_items, r["results"]) if x["generated"] != plain[i]["generated"]]
    unwritten = [i for i, x in zip(id_items, r["results"]) if x["written"] != sorted([p, h] for p in POINTS for h in own[i])]
    res["known"]["b"] = {"request_id": r["request_id"], "items": len(id_items), "rows_written": sum(len(own[i]) for i in id_items) * len(POINTS),
                         "changed": changed, "written_differs": unwritten, "pass": not changed and not unwritten}
    print("known b:", res["known"]["b"]["pass"], flush=True)
    if changed or unwritten:
        return save("known answer (b): F's own rows written back changed a text")

    def condition(tag: str, keys: list, point: str, cap_rid: str, where: dict, cuts: list) -> dict:
        """The one-byte checks, then the scored decodes, of plans `keys` at `point`; `cuts` splits the scored decodes into requests.
        Known answer (c) on each decode: the written rows are the plan's, the prefill parse is the plain one, and each written row's span
        in this decode's own parse is the span it was matched on."""
        need = [k for k in keys if plans[k]["last"] and plans[k]["pre"]]
        keep = {k: plans[k]["last"] is not None for k in keys}
        if need:
            rr = s.ask(f"{tag}_check", [decode("F", items[k[1]], edits=[replace(point, plans[k]["pre"], cap_rid, where[k]["pre"])], one=True) for k in need])
            for k, x in zip(need, rr["results"]):
                i = k[1]
                assert [b for b in x["prompt_boundaries"] if b < nb[i]] == [b for b in fb[i] if b < nb[i]], f"{k}: the prefill parse moved"
                keep[k] = nb[i] in x["prompt_boundaries"]
        out = {}
        for part in cuts:
            ops = []
            for k in part:
                pl = plans[k]
                ed = ([replace(point, pl["pre"], cap_rid, where[k]["pre"])] if pl["pre"] else []) + \
                     ([replace(point, [pl["last"]], cap_rid, where[k]["last"])] if keep[k] else [])
                ops.append(decode("F", items[k[1]], edits=ed))
            rr = s.ask(f"{tag}_run", ops)
            for k, x in zip(part, rr["results"]):
                i, pl = k[1], plans[k]
                rows = pl["pre"] + ([pl["last"]] if keep[k] else [])
                assert x["written"] == sorted([point, h] for h, _ in rows), f"{k}: written {x['written'][:4]}"
                assert [b for b in x["prompt_boundaries"] if b < nb[i]] == [b for b in fb[i] if b < nb[i]], f"{k}: the prefill parse moved"
                assert not keep[k] or nb[i] in x["prompt_boundaries"]
                mine = f_rows(x, items[i]["prompt"])
                assert all(mine[h] == F[i][h] for h, _ in rows), f"{k}: a written row's span moved"
                out[k] = {**score(items[i], x), "rows_written": len(rows), "last_written": keep[k], "boundary_at_end": nb[i] in x["prompt_boundaries"],
                          "request_id": rr["request_id"], **({"gold_prob": x["gold_prob"]} if items[i]["set"] == "c" else {})}
        return out

    def capture_req(tag: str, keys: list, points: list) -> tuple:
        ops, where = captures(plans, keys, points)
        rr = s.ask(tag, ops)
        for k in keys:
            pl = plans[k]
            for part, rows in (("pre", [d for _, d in pl["pre"]]), ("last", [pl["last"][1]] if pl["last"] else [])):
                if where[k][part] is None:
                    continue
                x, w = rr["results"][where[k][part]], where[k][part]
                got = o_rows(x, pl["prompt"]) if pl["donor"] == "O" else f_rows(x, pl["prompt"])
                assert got == donor_rows(pl), f"{tag} {k}: the donor's parse differs from its spans"
                assert all(s.arrays[rr["request_id"]][f"{w}.{p}"] == [len(rows), next(iter(H))] for p in points), f"{tag} {k}: capture shape"
        return rr["request_id"], where

    # ---- fit: all three points on the fit half
    keys = [("FO", i) for i in fit]
    cap_rid, where = capture_req("fit_capture", keys, POINTS)
    fitrec = {p: condition(f"fit_{p}", keys, p, cap_rid, where, [keys]) for p in POINTS}
    table = {p: float(np.mean([fitrec[p][k]["right"] for k in keys])) for p in POINTS}
    best = max(POINTS, key=lambda p: (table[p], -POINTS.index(p)))
    res["fit"] = {"items": len(fit), "F_alone": float(np.mean([alone[i]["right"] for i in fit])), "O_alone": float(np.mean([stored[(i, "O")]["normalized"] for i in fit])),
                  "table": table, "chosen": best, "chosen_meaning": MEANING[best], "capture_request": cap_rid,
                  "records": {p: {k[1]: v for k, v in fitrec[p].items()} for p in POINTS}}
    print("fit", table, "chosen", best, flush=True)
    save()

    # ---- test half and CUTE at the chosen point
    tq, tc, td, ts = [("FO", i) for i in test], [("FO", i) for i in cute], [("D", i) for i in test], [("S", i) for i in test]
    rid_o, where_o = capture_req("test_capture_o", tq + tc + td, [best])
    rid_s, where_s = capture_req("test_capture_s", ts, [best])
    rec = {}
    for tag, keys, rid, wh in (("test_FO", tq, rid_o, where_o), ("cute_FO", tc, rid_o, where_o), ("test_D", td, rid_o, where_o), ("test_S", ts, rid_s, where_s)):
        rec[tag] = condition(tag, keys, best, rid, wh, [keys])
        res.setdefault("test", {})[tag] = {k[1]: v for k, v in rec[tag].items()}
        save()

    # ---- readings, samples
    q = {"F": [alone[i]["right"] for i in test], "FO": [rec["test_FO"][("FO", i)]["right"] for i in test], "O": [stored[(i, "O")]["normalized"] for i in test],
         "D": [rec["test_D"][("D", i)]["right"] for i in test], "S": [rec["test_S"][("S", i)]["right"] for i in test]}
    c = {"F": [alone[i]["right"] for i in cute], "FO": [rec["cute_FO"][("FO", i)]["right"] for i in cute], "O": [bool(stored[(i, "O")]["correct"]) for i in cute]}
    res["readings"] = readings(q, c)

    def sample(i):
        return {"id": i, "prompt": items[i]["prompt"], "gold": items[i]["gold"], "F_alone": plain[i]["generated"], "F_with_O_rows": rec["test_FO"][("FO", i)]["generated"],
                "derangement": rec["test_D"][("D", i)]["generated"], "derangement_donor": der[i], "S_rows": rec["test_S"][("S", i)]["generated"],
                "O_alone": stored[(i, "O")]["generated"], "right": {"F_alone": alone[i]["right"], "F_with_O_rows": rec["test_FO"][("FO", i)]["right"],
                                                                     "derangement": rec["test_D"][("D", i)]["right"], "S_rows": rec["test_S"][("S", i)]["right"],
                                                                     "O_alone": stored[(i, "O")]["normalized"]}}
    fixed = [i for i in test if not alone[i]["right"] and rec["test_FO"][("FO", i)]["right"]]
    broke = [i for i in test if alone[i]["right"] and not rec["test_FO"][("FO", i)]["right"]]
    res["samples"] = {"fixed_count": len(fixed), "broke_count": len(broke), "fixed": sample(fixed[0]) if fixed else None, "broke": sample(broke[0]) if broke else None}
    runs = [x for x in s.log if x["tag"].endswith("_run")]
    res["seconds_per_full_F_decode"] = {x["tag"]: round(x["seconds"] / x["ops"], 3) for x in runs}
    rd = res["readings"]
    for name, d in (("questions (test, 300)", rd["questions"]), ("CUTE (240)", rd["cute"])):
        print(name, {k: f"{v['mean']:.4f} [{v['interval'][0]:.4f}, {v['interval'][1]:.4f}]" for k, v in d.items()})
    for key in ("R1_questions_FO_minus_F", "R2_cute_FO_minus_F", "R3_two_set_mean_FO_minus_F"):
        print(key, f"{rd[key]['mean']:.4f} [{rd[key]['interval'][0]:.4f}, {rd[key]['interval'][1]:.4f}]")
    print("O minus F on test:", round(rd["O_minus_F_on_test"], 4), "| two-set means:", rd["two_set_mean"], "| controls minus F:",
          {k: round(v["mean"], 4) for k, v in rd["controls_minus_F"].items()})
    print("sentences:", rd["sentences"] or ["none"], "| fixed", len(fixed), "broke", len(broke))
    code = save()
    s.store.put("q3/q_token_rows.json", (out / "q_token_rows.json").read_bytes())
    print("uploaded", f"{a.session}/q3/q_token_rows.json", flush=True)
    return code


# ------------------------------------------------------------------------------------------------ weight-free checks
def selftest() -> int:
    """Scorer against pair_1's stored flags, split and derangement, bootstrap, readings, rows, request checks (each with an input that
    must fail)."""
    read = lambda uri: [json.loads(x) for x in T.read_uri(uri, T.PROFILE).decode().splitlines() if x.strip()]    # noqa: E731
    qs, pair, pub = {x["id"]: x for x in read(ITEMS)}, read(PAIR), {x["id"]: x for x in read(PUBLISHED)}
    bad = [r for r in pair if r["task"] == "jeopardy" and any(flags(r["generated"], qs[r["id"]]["gold"])[k] != r[k] for k in ("answer", "strict", "normalized", "closed"))]
    assert not bad and sum(r["task"] == "jeopardy" for r in pair) == 2000, len(bad)
    cf = [r for r in pair if r["task"] != "jeopardy" and r["condition"] == "F"]
    assert len(cf) == 240 and all(score({"set": "c", "gold": pub[r["id"]]["gold"]}, {"generated": r["generated"], "correct": r["correct"]})["right"] == r["correct"] for r in cf)
    f_q = np.mean([r["normalized"] for r in pair if r["task"] == "jeopardy" and r["condition"] == "F"])
    f_c = np.mean([r["correct"] for r in cf])
    assert (round(f_q, 4), round(f_c, 4)) == (0.3825, 0.5375), (f_q, f_c)
    assert flags('Octagon"\n\n', "octogon")["normalized"] is False and flags('The Octogon"', "octogon")["normalized"] is True
    assert flags("Octogon and more", "octogon")["normalized"] is False     # unclosed
    fit, test = split(list(qs))
    assert len(fit) == 100 and len(test) == 300 and not set(fit) & set(test) and (fit, test) == split(list(qs)[::-1])
    der = derangement(test)
    assert sorted(der) == sorted(der.values()) == sorted(test) and all(k != v for k, v in der.items())
    z = boot([[0.0] * 50])
    assert z["mean"] == 0.0 and z["interval"] == [0.0, 0.0]
    assert boot([[1.0] * 300, [0.0] * 240])["interval"] == [0.5, 0.5]
    x = np.random.default_rng(1).integers(0, 2, 300).astype(float)
    b = boot([x])
    assert b["interval"][0] < x.mean() < b["interval"][1] and 0.08 < b["interval"][1] - b["interval"][0] < 0.14
    # readings: the rules on constructed inputs
    q0 = {"F": [0] * 200 + [1] * 100, "O": [0] * 150 + [1] * 150}
    c0 = {"F": [0] * 100 + [1] * 140, "O": [0] * 200 + [1] * 40}
    rd = readings({**q0, "FO": [0] * 160 + [1] * 140}, {**c0, "FO": list(c0["F"])})
    assert rd["sentences"] == ["F reads the questions better through the token model's rows", "CUTE is kept", "above both parents on the two-set mean"], rd["sentences"]
    rd = readings({**q0, "FO": [0] * 100 + [1] * 200}, {**c0, "FO": [0] * 200 + [1] * 40})
    assert rd["sentences"] == ["above the donor: read the samples", "CUTE falls"], rd["sentences"]
    rd = readings({**q0, "FO": list(q0["F"])}, {**c0, "FO": [0] * 102 + [1] * 138})
    assert rd["sentences"] == ["CUTE is kept"], rd["sentences"]
    rd = readings({**q0, "FO": list(q0["F"])}, {**c0, "FO": [0] * 106 + [1] * 134})     # 6 of 240 lost: both CUTE sentences print
    assert rd["sentences"] == ["CUTE is kept", "CUTE falls"], rd["sentences"]
    # rows: a host whose last patch matches, one with no boundary at the end, one whose last span differs
    prompt = 'ab cd"'
    O = o_rows({"spans": [[0, 0], [0, 2], [2, 5], [5, 6]], "prompt_rows": 4}, prompt)
    F1 = f_rows({"prompt_boundaries": [0, 2, 3, 5, 6], "prompt_rows": 5, "spans": [[0, 0], [0, 2], [2, 3], [3, 5], [5, 6]]}, prompt)
    m1 = match(F1, O, 6)
    assert m1["pre"] == [[1, 1]] and m1["last"] == [4, 3] and n_written(m1) == 2 and m1["host_rows"] == 4
    F2 = f_rows({"prompt_boundaries": [0, 2, 5], "prompt_rows": 3, "spans": None}, prompt)
    m2 = match(F2, O, 6)
    assert m2["pre"] == [[1, 1], [2, 2]] and m2["last"] is None and not m2["boundary_at_end"]
    F3 = f_rows({"prompt_boundaries": [0, 2, 4, 6], "prompt_rows": 4, "spans": [[0, 0], [0, 2], [2, 4], [4, 6]]}, prompt)
    assert match(F3, O, 6)["last"] is None and match(F3, O, 6)["pre"] == [[1, 1]]
    assert deranged(m1, 3) == {"pre": [[1, 1]], "last": None} and deranged(m1, 4) == {"pre": [[1, 1]], "last": [4, 3]}
    for broken in ({"prompt_boundaries": [0, 2, 5], "prompt_rows": 3, "spans": [[0, 0], [0, 2], [2, 5]]},       # spans given with no end boundary
                   {"prompt_boundaries": [2, 5, 6], "prompt_rows": 3, "spans": None}):                         # no BOS boundary
        try:
            f_rows(broken, prompt)
            raise RuntimeError(f"f_rows accepted {broken}")
        except AssertionError:
            pass
    # requests: built ops pass `check`; each broken form fails
    it = {"set": "q", "prompt": prompt, "gold": "x"}
    plans = {("FO", "a"): {"donor": "O", "prompt": prompt, **m1}}
    ops, where = captures(plans, [("FO", "a")], POINTS)
    assert where == {("FO", "a"): {"pre": 0, "last": 1}} and [o["capture"]["rows"] for o in ops] == [[1], [3]]
    check(ops, {})
    arrays = {"r1_a": {f"{w}.{p}": [len(o["capture"]["rows"]), 2048] for w, o in enumerate(ops) for p in POINTS}}
    good = decode("F", it, edits=[replace("3", m1["pre"], "r1_a", 0), replace("3", [m1["last"]], "r1_a", 1)])
    check([good, decode("F", {"set": "c", "prompt": prompt, "gold": " ab"}, one=False)], arrays)
    assert decode("F", {"set": "c", "prompt": prompt, "gold": " ab"})["gold"] == ' ab "' and good["max_bytes"] == Q_BYTES
    for broken in (decode("F", it, edits=[replace("3", m1["pre"], "r1_a", 1)] * 2),                                  # a row written twice
                   decode("F", it, edits=[replace("3", m1["pre"] + [m1["last"]], "r1_a", 0)]),                       # rows against the vectors' shape
                   {**decode("F", it), "edits": []},                                                                  # an empty edit list
                   {**decode("F", it), "extra": 1},                                                                   # an unknown key
                   decode("F", it, capture={"points": ["16"], "rows": [1]})):                                         # no such point
        try:
            check([broken], arrays)
            raise RuntimeError(f"check accepted {broken}")
        except (AssertionError, KeyError):
            pass
    print(f"selftest ok: scorer reproduces pair_1 (F {f_q:.4f}, CUTE {f_c:.4f}); split, derangement, bootstrap, readings, rows, request checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
