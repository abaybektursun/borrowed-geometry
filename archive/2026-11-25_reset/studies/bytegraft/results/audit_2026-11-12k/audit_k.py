"""AUDIT k: five results of 2026-11-12 afternoon recounted from stored rows. Standard library only.

python3 -I audit_k.py <copy dir> <results dir> <published.jsonl> <dev.jsonl> <wire_3d_pythia decodes dir> <out.json>

<copy dir>: S3's bench/ layout for wire_3i_pythia, wire_5_dscoder, wire_4b_smollm2, wire_3h_pythia, wire_2s_h, wire_3e_pythia,
wire_3f_pythia (out/ files) and the small files of their request stores (requests/ and responses/). <results dir>: the study's
results/ (spec files and their *_names.json). Count rows are summed from their `right`; decode rows are re-scored by the strict rule
from text and bank gold (the first len(gold + closing) bytes equal gold + closing; closing ' "' after a gold that starts with a
space, else '"'). Paired intervals: 10,000 draws, items resampled within task, independently per task, mean of task
means, seed 20261112, exact percentiles; <wire_3d_pythia decodes dir>: AUDIT j's checked copy of the 15-pair read's rows. Yes/No: gold Yes from the bank; written Yes from a right Yes item or a wrong item whose first argmax is Yes.
"""
import collections
import glob
import json
import os
import random
import re
import sys
from fractions import Fraction

cd, rd, pub_p, dev_p, d3d, out_p = sys.argv[1:7]
SESSIONS = ("wire_3i_pythia", "wire_5_dscoder", "wire_4b_smollm2", "wire_3h_pythia", "wire_2s_h", "wire_3e_pythia", "wire_3f_pythia")
NAMES_BY_COUNT = {("wire_3h_pythia", 96): "wire_pythia/step40_B_names.json", ("wire_3h_pythia", 5): "wire_pythia/step40_C_names.json"}


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def closing(g):
    return ' "' if g.startswith(" ") else '"'


def strict(text, gold):
    t = (gold + closing(gold)).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


bank = {x["id"]: x for x in jl(pub_p)} | {x["id"]: x for x in jl(dev_p)}
specfiles = {}
for nf in glob.glob(f"{rd}/wire_*/*_names.json"):
    sf = nf[:-11] + ".json"
    if os.path.exists(sf):
        specfiles[os.path.relpath(nf, rd)] = json.load(open(sf))
res = {"cells": {}, "rows_files": {}}

# ---- 1. every rows file: its request, its specs' names, the recount against the response
for s in SESSIONS:
    for f in sorted(glob.glob(f"{cd}/{s}/out/*/*.jsonl")):
        name, kind_dir = os.path.basename(f)[:-6], f.split("/")[-2]
        q = json.load(open(f"{cd}/{s}_requests/requests/{name}.json"))
        resp = json.load(open(f"{cd}/{s}_requests/responses/{name}.json"))
        nf = next((k for k, v in specfiles.items() if v == q["specs"]), NAMES_BY_COUNT.get((s, len(q["specs"]))))
        names = json.load(open(f"{rd}/{nf}")) if nf else ["the pairs (one decode)"] * len(q["specs"])
        rows = jl(f)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["spec_index"]].append(r)
        res["rows_files"][f"{s}/{kind_dir}/{name}"] = {"list": q["items"], "specs": len(q["specs"]), "names_from": nf, "rows": len(rows)}
        for k, rr in sorted(by.items()):
            if kind_dir == "decodes":
                ok = {r["id"]: strict(r["generated"], bank[r["id"]]["gold"]) for r in rr}
                flag_differs = sum(ok[r["id"]] != r["strict"] for r in rr)
            else:
                ok = {r["id"]: bool(r["right"]) for r in rr}
                flag_differs = None
            tasks = sorted({r["task"] for r in rr}, key=lambda t: ["del_word", "ins_word", "sub_word", "swap_word"].index(t) if t in
                           ["del_word", "ins_word", "sub_word", "swap_word"] else 9)
            out = res["cells"][f"{s} | {q['items']} | {kind_dir} | {names[k]}"] = {
                "items": len(rr), "right": sum(ok.values()), "per_task": {t: sum(ok[r["id"]] for r in rr if r["task"] == t) for t in tasks},
                "decode_flag_differs": flag_differs, "gold_differs": sum(r.get("gold", bank[r["id"]]["gold"]) != bank[r["id"]]["gold"] for r in rr)}
            p_ = resp["results"][k]
            pr = p_.get("count") or p_.get("decode") or {}
            out["printed"] = pr.get("right", round(pr["strict"] * pr["items"]) if "strict" in pr else None)
            out["printed_per_task"] = {t: (v[0] if isinstance(v, list) else v) for t, v in pr.get("right_per_task", {}).items()} or None
            if tasks == ["contains_word"]:
                gy = {r["id"]: bank[r["id"]]["gold"].strip() == "Yes" for r in rr}
                wy = {}
                for r in rr:
                    if kind_dir == "decodes":
                        wy[r["id"]] = r["generated"].lstrip().startswith("Yes")
                    else:
                        wy[r["id"]] = gy[r["id"]] if r["right"] else (r["argmax_bytes"] or "").strip().startswith("Yes")
                out.update(gold_yes=sum(gy.values()), wrote_yes=sum(wy.values()), right_on_yes=sum(ok[i] for i in ok if gy[i]),
                           right_on_no=sum(ok[i] for i in ok if not gy[i]),
                           row_flags_agree={"gold_yes": all(r.get("gold_yes", gy[r["id"]]) == gy[r["id"]] for r in rr),
                                            "wrote_yes": all(r.get("wrote_yes", wy[r["id"]]) == wy[r["id"]] for r in rr)},
                           printed_yes={k2: pr.get(k2) for k2 in pr if "yes" in k2.lower() or "no" in k2.lower()})

# ---- 2. lists and fit items on every session; overlaps by id, word or sentence, prompt last line and gold
last = lambda i: bank[i]["context"].split("\n")[-1]      # noqa: E731
lists = {}
for s in SESSIONS:
    f = json.load(open(f"{cd}/{s}/out/metrics.json"))["steps"].get("fit")
    if not f:
        continue
    L = {"fit": f["fit_ids"], **(f["decode_ids"] if isinstance(f["decode_ids"], dict) else {"check": f["decode_ids"]})}
    ks = list(L)
    ov = {}
    for a_i, a in enumerate(ks):
        for b in ks[a_i + 1:]:
            A, B = set(L[a]), set(L[b])
            ov[f"{a}-{b}"] = [len(A & B), len({bank[i]["word_or_sentence"] for i in A} & {bank[i]["word_or_sentence"] for i in B}),
                              len({last(i) for i in A} & {last(i) for i in B}), len({bank[i]["gold"] for i in A if bank[i]["gold"].strip() not in ("Yes", "No")} &
                                                                                   {bank[i]["gold"] for i in B if bank[i]["gold"].strip() not in ("Yes", "No")})]
    shots = {bank[i]["context"][:bank[i]["context"].rindex("\n") + 1] for k in ks for i in L[k]}
    blob = "".join(shots)
    lists[s] = {"sizes": {k: len(v) for k, v in L.items()}, "tasks": sorted({bank[i]["task"] for k in ks for i in L[k]}),
                "overlap_id_unit_lastline_gold": ov, "few_shot_blocks": len(shots),
                "items_whose_unit_is_in_a_few_shot_block": {k: sum(f" {bank[i]['word_or_sentence']} " in blob or f'"{bank[i]["word_or_sentence"]}"' in blob
                                                                    for i in L[k]) for k in ks},
                "yes_golds": {k: sum(bank[i]["gold"].strip() == "Yes" for i in L[k]) for k in ks} if any(bank[i]["task"] == "contains_word" for i in L["fit"]) else None}
res["lists"] = lists

# ---- 3. step 41's specs: the same host heads for F's weights and for the pointer
q41 = json.load(open(glob.glob(f"{cd}/wire_3i_pythia_requests/requests/*.json")[0]))
heads = [sorted((q[0], q[1]) for p in sp for q in p.get("pairs", [])) for sp in q41["specs"]]
res["step41_specs"] = {"donors": [[p.get("donor", "F") for p in sp] for sp in q41["specs"]], "host_heads_15_equal": heads[1] == heads[2],
                       "host_heads_27_equal": heads[3] == heads[4], "n_heads": [len(h) for h in heads],
                       "pointer_pairs_donor_fields": sorted({(q[2], q[3]) for p in q41["specs"][2] for q in p["pairs"]})}

# ---- 4. step 40's specs: what each switched off; the wiring's own F heads
q40 = {json.load(open(f))["items"] + str(len(json.load(open(f))["specs"])): json.load(open(f)) for f in glob.glob(f"{cd}/wire_3h_pythia_requests/requests/*.json")}
wired = set()
off_layers = {}
for key, q in q40.items():
    for k, sp in enumerate(q["specs"]):
        w = [p for p in sp if p["part"] == "weights"]
        wired |= {(t[2], t[3]) for p in w for t in p["pairs"]}
        off = [p for p in sp if p["part"] == "donor_off"]
        for p in off:
            hs = {tuple(h) for h in p.get("heads", [])}
            assert not (hs & wired), (key, k)
            if key.startswith("select"):
                lay = collections.Counter(h[0] for h in hs)
                off_layers[f"{key} spec {k}"] = {"heads": len(hs), "per_layer": dict(sorted(lay.items())), "mlps": p.get("mlps"), "with": p.get("with")}
res["step40"] = {"wired_F_heads": sorted(wired), "wired_heads_never_off": True, "select_specs": off_layers}

# ---- 5. rows to read: 15 per cell of step 41 (count rows) and of step 36 (count rows; the decode on test)
read = {}
for f in glob.glob(f"{cd}/wire_3i_pythia/out/counts/*.jsonl"):
    rows = jl(f)
    names = json.load(open(f"{rd}/wire_pythia/step41_oracle_names.json"))
    ids = []
    for t in ("del_word", "ins_word", "sub_word"):          # five items of each task read, in list order
        ids += list(dict.fromkeys(r["id"] for r in rows if r["task"] == t))[:5]
    by = {(r["spec_index"], r["id"]): r for r in rows}
    read["step41"] = [{"id": i, "line": last(i), "gold": bank[i]["gold"], **{names[k]: (lambda r: "right" if r["right"] else f"wrong at token {r['fail']}, wrote {r['argmax_bytes']!r}")(by[(k, i)])
                                                                         for k in range(len(names))}} for i in ids]
    kinds = {}
    for k, nm in enumerate(names):
        wrong = [r for r in rows if r["spec_index"] == k and not r["right"] and r["task"] != "swap_word"]
        kinds[nm] = {"wrong": len(wrong), "fail_at_first_token": sum(r["fail"] == 0 for r in wrong), "other_tokens": sum(r["other_tokens"] for r in wrong)}
    read["step41_wrong"] = kinds
for f in sorted(glob.glob(f"{cd}/wire_2s_h/out/counts/*.jsonl")):
    rows = jl(f)
    if rows[0]["list"] != "test":
        continue
    names = json.load(open(f"{rd}/wire_h_contains_word/final_names.json"))
    ids = list(dict.fromkeys(r["id"] for r in rows))[:15]
    by = {(r["spec_index"], r["id"]): r for r in rows}
    read["step36_test"] = [{"id": i, "line": last(i), "gold": bank[i]["gold"], **{names[k]: ("right" if by[(k, i)]["right"] else f"wrong, wrote {by[(k, i)]['argmax_bytes']!r}")
                                                                                 for k in range(len(names))}} for i in ids]
dec = jl(glob.glob(f"{cd}/wire_2s_h/out/decodes/*.jsonl")[0])
read["step36_decode_texts"] = dict(collections.Counter(r["generated"] for r in dec).most_common(6))
res["read"] = read

# ---- 6. the pointer's byte matching (token_sources at f2cb45be1) simulated with word-level pieces on step 41's select list


def token_sources(line, target, ends):
    import difflib
    m = difflib.SequenceMatcher(None, line, target, autojunk=False).find_longest_match(0, len(line), 0, len(target))
    q = line.rfind(b'"', 0, m.a)
    cur, out, at = (q + 1 if q >= 0 else max(0, m.a - m.b)), [], 0
    for e in ends:
        piece = target[at:e]
        k = line.find(piece, cur)
        if k >= 0:
            out.append(k)
            cur = k + len(piece)
        else:
            k = line.find(piece)
            out.append(k if k >= 0 else None)
        at = e
    return out


sim = collections.defaultdict(lambda: [0, 0, 0])
sel41 = json.load(open(f"{cd}/wire_3i_pythia/out/metrics.json"))["steps"]["fit"]["decode_ids"]["select"]
for i in sel41:
    it = bank[i]
    line = it["context"].split("\n")[-1].encode("utf-8")
    target = (it["gold"] + closing(it["gold"])).encode("utf-8")
    pieces = re.findall(rb" ?[A-Za-z0-9']+| ?[^A-Za-z0-9' ]| ", target)
    assert b"".join(pieces) == target, i
    ends, at = [], 0
    for pc in pieces:
        at += len(pc)
        ends.append(at)
    srcs = token_sources(line, target, ends)
    wrong = 0
    for pc, k in zip(pieces, srcs):
        if k is None:
            continue
        after = line[k + len(pc):k + len(pc) + 1]
        if pc[-1:].isalnum() and after[:1].isalnum():          # the piece ends inside a longer word of the line
            wrong += 1
    t = it["task"]
    sim[t][0] += 1
    sim[t][1] += wrong > 0
    sim[t][2] += sum(k is None for k in srcs)
res["pointer_simulation"] = {t: {"items": v[0], "items_with_a_piece_inside_a_longer_word": v[1], "pieces_without_source": v[2]} for t, v in sim.items()}

# ---- 7. paired intervals on the cells' own flags (same items, same request unless named)
flags = {}
for s_ in SESSIONS:
    for f in sorted(glob.glob(f"{cd}/{s_}/out/*/*.jsonl")):
        name, kind_dir = os.path.basename(f)[:-6], f.split("/")[-2]
        q = json.load(open(f"{cd}/{s_}_requests/requests/{name}.json"))
        nf = next((k for k, v in specfiles.items() if v == q["specs"]), NAMES_BY_COUNT.get((s_, len(q["specs"]))))
        names = json.load(open(f"{rd}/{nf}")) if nf else ["the pairs (one decode)"] * len(q["specs"])
        for r in jl(f):
            ok = strict(r["generated"], bank[r["id"]]["gold"]) if kind_dir == "decodes" else bool(r["right"])
            flags.setdefault((s_, q["items"], kind_dir, names[r["spec_index"]]), {})[r["id"]] = int(ok)
j_names = ["pairs_15", "host_alone", "pairs_15_from_S", "pairs_15_other_item"]
for f in sorted(glob.glob(f"{d3d}/*.jsonl")):
    for r in jl(f):
        flags.setdefault(("wire_3d_pythia", r["list"], "decodes", j_names[r["spec_index"]]), {})[r["id"]] = int(strict(r["generated"], bank[r["id"]]["gold"]))


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def paired(a, b, tasks=None):
    fa, fb = flags[a], flags[b]
    ids = [i for i in fa if i in fb and (tasks is None or bank[i]["task"] in tasks)]
    bt = collections.defaultdict(list)
    for i in ids:
        bt[bank[i]["task"]].append(i)
    ts = sorted(bt)
    rng = random.Random(20261112)
    d = {i: fa[i] - fb[i] for i in ids}
    vals = []
    for _ in range(10000):
        vals.append(sum(Fraction(sum(d[bt[t][rng.randrange(len(bt[t]))]] for _ in bt[t]), len(bt[t])) for t in ts) / len(ts))
    mean = sum(Fraction(sum(d[i] for i in bt[t]), len(bt[t])) for t in ts) / len(ts)
    return {"items": len(ids), "a_right": sum(fa[i] for i in ids), "b_right": sum(fb[i] for i in ids), "mean": round(float(mean), 5),
            "lo": round(float(pct(vals, Fraction(5, 2))), 5), "hi": round(float(pct(vals, Fraction(195, 2))), 5)}


C3, C3f, D = "wire_3i_pythia", "wire_3f_pythia", "wire_2s_h"
DIS = ("del_word", "ins_word", "sub_word")
res["intervals"] = {
    "A select: 15 heads, pointer - F's weights (del, ins, sub)": paired((C3, "select", "counts", "15 heads, hand-made pointer"), (C3, "select", "counts", "15 heads, F's weights"), DIS),
    "A select: 15 heads, pointer - F's weights (all four)": paired((C3, "select", "counts", "15 heads, hand-made pointer"), (C3, "select", "counts", "15 heads, F's weights")),
    "A select: 15 heads, F's weights - Pythia alone (del, ins, sub)": paired((C3, "select", "counts", "15 heads, F's weights"), (C3, "select", "counts", "host alone"), DIS),
    "E test: 27 pairs - 15 pairs (wire_3e against wire_3d)": paired(("wire_3e_pythia", "test", "decodes", "start15_plus_12"), ("wire_3d_pythia", "test", "decodes", "pairs_15")),
    "E fresh: 27 pairs - 15 pairs": paired(("wire_3e_pythia", "fresh", "decodes", "start15_plus_12"), ("wire_3d_pythia", "fresh", "decodes", "pairs_15")),
    "E test: out U x0.25 stack - its weights part alone": paired((C3f, "test", "decodes", "pairs_15+out_U x0.25"), (C3f, "test", "decodes", "pairs_15+out_U x0.25 | weights part alone")),
    "E fresh: out U x0.25 stack - its weights part alone": paired((C3f, "fresh", "decodes", "pairs_15+out_U x0.25"), (C3f, "fresh", "decodes", "pairs_15+out_U x0.25 | weights part alone")),
    "D test: pairs - H alone": paired((D, "test", "counts", "pairs_7"), (D, "test", "counts", "host_alone")),
    "D test: pairs - S's weights": paired((D, "test", "counts", "pairs_7"), (D, "test", "counts", "pairs_7 from S")),
    "D test: pairs - another item's weights": paired((D, "test", "counts", "pairs_7"), (D, "test", "counts", "pairs_7 other item")),
    "B dscoder test: pairs - S's weights": paired(("wire_5_dscoder", "test", "counts", "pairs_15"), ("wire_5_dscoder", "test", "counts", "pairs_15 from S")),
    "B smollm2 test: pairs - S's weights": paired(("wire_4b_smollm2", "test", "counts", "pairs_15"), ("wire_4b_smollm2", "test", "counts", "pairs_15 from S")),
    "B smollm2 fresh: pairs - S's weights": paired(("wire_4b_smollm2", "fresh", "counts", "pairs_15"), ("wire_4b_smollm2", "fresh", "counts", "pairs_15 from S"))}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k, v in res["cells"].items():
    print(k, json.dumps({x: v[x] for x in v if x not in ("printed_yes",)}, ensure_ascii=False))
for k in ("lists", "step41_specs", "step40", "pointer_simulation", "intervals"):
    print(k, json.dumps(res[k], ensure_ascii=False))
print("read41_wrong", json.dumps(res["read"]["step41_wrong"]))
