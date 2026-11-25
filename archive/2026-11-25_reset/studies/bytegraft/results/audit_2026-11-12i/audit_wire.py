"""Audit of the `wire` held-out read on H (AUDIT_2026-11-12i). Standard library only.

python3 -I audit_wire.py <wire copy dir> <stored runs dir> <published.jsonl> <dev.jsonl> <chosen_pairs_15.json> <out.json>

<wire copy dir>: S3's bench/ layout for wire_2_h, wire_2b_h, wire_2c_h, wire_2e_h, wire_2f_h, wire_2g_h, wire_2h_h, wire_2i_h (out/ files)
and wire_2e_h_requests, wire_2f_h_requests, wire_2g_h_requests, wire_2h_h_requests, wire_2i_h_requests. <stored runs dir>: S3's
results/bytegraft/ layout for join/join_3, join/diff_1, join/diff_2a, join/diff_3h, pair/pair_1 ({metrics.json, decodes.jsonl}).
Strict and lenient are re-scored from the row's text and the bank's gold. Intervals: 10,000 paired draws, items resampled within task,
independently per task, mean of the four task means, seed 20261112, percentiles in exact rational arithmetic.
"""
import collections
import glob
import json
import os
import random
import sys
from fractions import Fraction

wd, sd, pub_p, dev_p, pairs_p, out_p = sys.argv[1:7]
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
H_REV = "stage1-step1907359-tokens4001B"


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def lenient(text, gold):
    return answer(text).strip() == gold.strip()


bank = {x["id"]: x for x in jl(pub_p)}
dev = {x["id"]: x for x in jl(dev_p)}
pairs15 = json.load(open(pairs_p))
res = {}

# ---- 1. the specs of the three read sessions, labelled and checked against the chosen pairs


def label(spec):
    if spec == []:
        return "H alone"
    parts = [p["part"] for p in spec]
    w = [p for p in spec if p["part"] == "weights"]
    u = [p for p in spec if p["part"] == "out"]
    if parts == ["out"] and u[0]["map"] == "U" and u[0]["layers"] == list(range(16)) and u[0].get("scale", 1) == 1:
        return "out U"
    if parts == ["direct"] and spec[0]["map"] == "proc" and spec[0].get("scale", 1) == 1:
        return "direct proc"
    assert len(w) == 1 and w[0]["pairs"] == pairs15 and w[0].get("scale", 1) == 1 and not w[0].get("add", False), json.dumps(spec)[:200]
    extra = set(w[0]) - {"part", "pairs", "scale", "donor", "other", "add"}
    assert not extra, extra
    name = "15 pairs" + (" (S's weights)" if w[0].get("donor", "F") == "S" else "") + (" (another item)" if w[0].get("other", False) else "")
    if u:
        assert parts == ["weights", "out"] and u[0]["map"] == "U" and u[0]["layers"] == list(range(16)) and u[0].get("scale", 1) == 1
        name += " + out U"
    return name


reads = collections.defaultdict(dict)        # (session, list) -> label -> {"right": n, "per_task": {...}}
req_times = {}
for s in ("wire_2g_h", "wire_2h_h", "wire_2i_h"):
    for f in sorted(glob.glob(f"{wd}/{s}_requests/requests/*.json")):
        q, r = json.load(open(f)), json.load(open(f.replace("/requests/", "/responses/")))
        for sp, rr in zip(q["specs"], r["results"]):
            d = rr["decode"]
            n = d.get("right", round(d["strict"] * d["items"]))
            reads[(s, q["items"])][label(sp)] = {"right": n, "items": d["items"], "per_task": {t: v[0] for t, v in d.get("right_per_task", {}).items()} or None}
res["responses"] = {f"{s} {lst}": v for (s, lst), v in reads.items()}

# ---- 2. the re-read's rows: recount from text and gold
rows = collections.defaultdict(dict)         # (list, label) -> id -> row
for f in sorted(glob.glob(f"{wd}/wire_2i_h/out/decodes/*.jsonl")):
    name = os.path.basename(f)[:-6]
    q = json.load(open(f"{wd}/wire_2i_h_requests/requests/{name}.json"))
    for r in jl(f):
        rows[(r["list"], label(q["specs"][r["spec_index"]]))][r["id"]] = r
test_ids = [i for i in json.load(open(f"{sd}/join/join_3/metrics.json"))["steps"]["items"]["ids"] if bank[i]["task"] in EDIT]
fresh_ids = [i for i in json.load(open(f"{sd}/pair/pair_1/metrics.json"))["steps"]["items"]["ids"] if bank.get(i, {}).get("task") in EDIT]
IDS = {"test": test_ids, "fresh": fresh_ids}
recount = {}
for (lst, lab), rr in sorted(rows.items()):
    ids = IDS[lst]
    assert sorted(rr) == sorted(ids), (lst, lab)
    st = {i: strict(rr[i]["generated"], bank[i]["gold"]) for i in ids}
    recount[f"{lst} | {lab}"] = {
        "right": sum(st.values()), "per_task": {t: sum(st[i] for i in ids if bank[i]["task"] == t) for t in EDIT},
        "lenient": sum(lenient(rr[i]["generated"], bank[i]["gold"]) for i in ids),
        "row_strict_differs": sum(st[i] != rr[i]["strict"] for i in ids), "row_lenient_differs": sum(lenient(rr[i]["generated"], bank[i]["gold"]) != rr[i]["lenient"] for i in ids),
        "row_gold_differs_from_bank": sum(rr[i]["gold"] != bank[i]["gold"] for i in ids),
        "response_right": reads[("wire_2i_h", lst)][lab]["right"], "first_read_right": (reads.get(("wire_2g_h", lst), {}).get(lab) or reads.get(("wire_2h_h", lst), {}).get(lab) or {}).get("right")}
res["recount"] = recount

# ---- 3. the stored runs on the same items: counts and texts item by item
stored = collections.defaultdict(dict)
for r in jl(f"{sd}/join/diff_1/decodes.jsonl"):
    if r.get("host") == H_REV and r["condition"] == "dF_U":
        stored[("test", "out U")][r["id"]] = r
for r in jl(f"{sd}/join/diff_3h/decodes.jsonl"):
    if r.get("host") == H_REV and r["condition"] in ("O", "P1H_proc"):
        stored[("test", {"O": "H alone", "P1H_proc": "direct proc"}[r["condition"]])][r["id"]] = r
fs = set(fresh_ids)
for r in jl(f"{sd}/join/diff_2a/decodes.jsonl"):
    if r.get("host") == H_REV and r["id"] in fs and r["condition"] in ("O", "dF_U"):
        stored[("fresh", {"O": "H alone", "dF_U": "out U"}[r["condition"]])][r["id"]] = r
for r in jl(f"{sd}/join/join_3/decodes.jsonl"):
    if r["condition"] == "F" and r["id"] in set(test_ids):
        stored[("test", "F alone")][r["id"]] = r
for r in jl(f"{sd}/pair/pair_1/decodes.jsonl"):
    if r["condition"] == "F" and r["id"] in fs:
        stored[("fresh", "F alone")][r["id"]] = r
cmp = {}
for (lst, lab), sr in sorted(stored.items()):
    ids = IDS[lst]
    assert all(i in sr for i in ids), (lst, lab)
    st = {i: strict(sr[i]["generated"], bank[i]["gold"]) for i in ids}
    e = {"stored_right": sum(st.values()), "per_task": {t: sum(st[i] for i in ids if bank[i]["task"] == t) for t in EDIT}}
    if (lst, lab) in rows:
        wr = rows[(lst, lab)]
        e.update(texts_equal_to_wire=sum(sr[i]["generated"] == wr[i]["generated"] for i in ids), wire_right=sum(strict(wr[i]["generated"], bank[i]["gold"]) for i in ids))
    cmp[f"{lst} | {lab}"] = e
res["stored_runs"] = cmp

# ---- 4. paired intervals (independent draws per task, exact percentiles)
FL = {lst: {lab: {i: float(strict(rr[i]["generated"], bank[i]["gold"])) for i in IDS[lst]} for (l2, lab), rr in rows.items() if l2 == lst} for lst in IDS}
for (lst, lab), sr in stored.items():
    if lab == "F alone":
        FL[lst][lab] = {i: float(strict(sr[i]["generated"], bank[i]["gold"])) for i in IDS[lst]}


def draws(ids, n, seed):
    rng = random.Random(seed)
    bt = {t: [i for i in ids if bank[i]["task"] == t] for t in EDIT}
    return bt, [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT} for _ in range(n)]


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


DR = {lst: draws(ids, 10000, 20261112) for lst, ids in IDS.items()}


def interval(lst, x, y):
    bt, dr = DR[lst]
    f = {i: int(FL[lst][x][i] - FL[lst][y][i]) for i in IDS[lst]}
    n_t = len(bt[EDIT[0]])
    vals = [Fraction(sum(sum(f[bt[t][k]] for k in d[t]) for t in EDIT), 4 * n_t) for d in dr]
    mean = Fraction(sum(f.values()), 4 * n_t)
    return {"mean": round(float(mean), 5), "lo": round(float(pct(vals, Fraction(5, 2))), 5), "hi": round(float(pct(vals, Fraction(195, 2))), 5),
            "x_right_y_wrong": sum(FL[lst][x][i] > FL[lst][y][i] for i in IDS[lst]), "y_right_x_wrong": sum(FL[lst][x][i] < FL[lst][y][i] for i in IDS[lst])}


PAIRS = [("15 pairs + out U", "F alone"), ("15 pairs", "F alone"), ("15 pairs", "H alone"), ("15 pairs", "15 pairs (S's weights)"),
         ("15 pairs", "15 pairs (another item)"), ("15 pairs", "out U"), ("15 pairs", "direct proc"), ("15 pairs + out U", "out U"),
         ("15 pairs + out U", "15 pairs"), ("15 pairs (S's weights)", "H alone"), ("out U", "H alone")]
res["intervals"] = {lst: {f"{x} - {y}": interval(lst, x, y) for x, y in PAIRS} for lst in IDS}

# ---- 5. item sets: which ids each session's search, scores and decodes touched; overlaps by id and by word or sentence
sets = {}
for s in ("wire_2_h", "wire_2b_h", "wire_2c_h", "wire_2e_h", "wire_2f_h", "wire_2g_h", "wire_2h_h", "wire_2i_h"):
    f = json.load(open(f"{wd}/{s}/out/metrics.json"))["steps"]["fit"]
    d = f["decode_ids"] if isinstance(f["decode_ids"], dict) else {"check": f["decode_ids"]}
    sets[s] = {"fit": sorted(f["fit_ids"]), **{k: sorted(v) for k, v in d.items()}}
ref = sets["wire_2i_h"]
res["sets_equal_across_sessions"] = {s: {k: v == ref[k] for k, v in d.items()} for s, d in sets.items()}
res["test_fresh_lists_equal_join3_pair1"] = {"test": ref["test"] == sorted(test_ids), "fresh": ref["fresh"] == sorted(fresh_ids)}
unit = lambda i: (bank[i] if i in bank else dev[i])["word_or_sentence"]      # noqa: E731
names = ("fit", "check", "select", "test", "fresh")
res["overlap_ids"] = {f"{a}-{b}": len(set(ref[a]) & set(ref[b])) for k, a in enumerate(names) for b in names[k + 1:]}
res["overlap_units"] = {f"{a}-{b}": len({unit(i) for i in ref[a]} & {unit(i) for i in ref[b]}) for k, a in enumerate(names) for b in names[k + 1:]}
dev_units = {x["word_or_sentence"] for x in dev.values()}
res["any_dev_item_shares_a_unit_with"] = {k: len({unit(i) for i in ref[k]} & dev_units) for k in ("test", "fresh")}
res["lists_decoded_per_session"] = {}
for s in sets:
    c = collections.Counter()
    for r in jl(f"{wd}/{s}/out/board.jsonl"):
        if r.get("kind") == "decode":
            c[(r.get("decode") or {}).get("list", "check (only list in this code)")] += 1
        else:
            c[r.get("kind")] += 1
    res["lists_decoded_per_session"][s] = dict(c)

# ---- 6. the controls: other items, and what the texts are
oc = rows[("test", "15 pairs (another item)")] | {}
oth = {}
for lst in IDS:
    rr = rows[(lst, "15 pairs (another item)")]
    ids = IDS[lst]
    o_ids = {i: rr[i]["other"] for i in ids}
    oth[lst] = {"other_same_task": sum(bank[o]["task"] == bank[i]["task"] for i, o in o_ids.items()), "other_is_itself": sum(o == i for i, o in o_ids.items()),
                "other_in_same_list": sum(o in set(ids) for o in o_ids.values()), "distinct_others": len(set(o_ids.values())),
                "text_starts_with_other_gold": sum(strict(rr[i]["generated"], bank[o_ids[i]]["gold"]) for i in ids),
                "answer_equals_other_gold": sum(lenient(rr[i]["generated"], bank[o_ids[i]]["gold"]) for i in ids),
                "answer_empty": sum(answer(rr[i]["generated"]).strip() == "" for i in ids),
                "texts_equal_H_alone": sum(rr[i]["generated"] == rows[(lst, "H alone")][i]["generated"] for i in ids),
                "first_bytes": dict(collections.Counter(rr[i]["generated"][:3] for i in ids).most_common(8)),
                "mean_steps": sum(rr[i]["n_steps"] for i in ids) / len(ids), "mean_steps_H_alone": sum(rows[(lst, "H alone")][i]["n_steps"] for i in ids) / len(ids)}
    rs = rows[(lst, "15 pairs (S's weights)")]
    oth[lst]["S_control_texts_equal_H_alone"] = sum(rs[i]["generated"] == rows[(lst, "H alone")][i]["generated"] for i in ids)
    oth[lst]["S_control_other_field_null"] = all(rs[i]["other"] is None for i in ids)
res["controls"] = oth


def tail(i):
    return bank[i]["context"].split("\n")[-1]


def sample(lst, i, labs):
    return {"id": i, "prompt_last_line": tail(i), "gold": bank[i]["gold"], **{lab: rows[(lst, lab)][i]["generated"] for lab in labs}}


T = "test"
gain = [i for i in test_ids if FL[T]["15 pairs"][i] and not FL[T]["H alone"][i]]
miss = [i for i in test_ids if not FL[T]["15 pairs"][i]]
pick = lambda xs: [xs[k] for k in sorted({0, len(xs) // 2, len(xs) - 1})]      # noqa: E731
res["samples"] = {"pairs_right_H_wrong": [sample(T, i, ("15 pairs", "H alone")) for i in pick(gain)],
                  "pairs_wrong": [sample(T, i, ("15 pairs", "H alone")) for i in pick(miss)],
                  "another_item": [dict(sample(T, i, ("15 pairs (another item)", "H alone")), other=rows[(T, "15 pairs (another item)")][i]["other"],
                                        other_gold=bank[rows[(T, "15 pairs (another item)")][i]["other"]]["gold"]) for i in pick(test_ids)],
                  "counts": {"pairs_right_H_wrong": len(gain), "pairs_wrong": len(miss)}}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("recount", "stored_runs", "intervals", "sets_equal_across_sessions", "test_fresh_lists_equal_join3_pair1", "overlap_ids", "overlap_units",
          "any_dev_item_shares_a_unit_with", "lists_decoded_per_session", "controls"):
    print(k, json.dumps(res[k], ensure_ascii=False))
