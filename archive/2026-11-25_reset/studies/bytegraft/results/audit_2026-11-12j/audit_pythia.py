"""Audit of `wire` on Pythia 1.4B (AUDIT_2026-11-12j). Standard library only.

python3 -I audit_pythia.py <copy dir> <c store listing> <published.jsonl> <dev.jsonl> <wire_pythia results dir> <pair_1 metrics.json> <join_3 metrics.json>
    <join_3 decodes.jsonl> <pair_1 decodes.jsonl> <out.json>

<copy dir>: S3's bench/ layout for wire_3c_pythia, wire_3d_pythia (out/ files), wire_3d_pythia_requests and the small files of
wire_3c_pythia_requests. <c store listing>: `aws s3api list-objects-v2` text output (key, last modified, size, ETag) of
wire_3c_pythia_requests, for the request times. Strict is re-scored from the row's text and the bank's gold: the first
len(gold + closing) bytes equal gold + closing, closing ' "' after a gold that starts with a space, else '"'. Paired intervals: 10,000
draws, items resampled within task, independently per task, mean of the four task means, seed 20261112, exact percentiles.
"""
import collections
import glob
import json
import os
import random
import re
import sys
from fractions import Fraction

cd, clist, pub_p, dev_p, wp, p1m_p, j3m_p, j3d_p, p1d_p, out_p = sys.argv[1:11]
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def closing(g):
    return ' "' if g.startswith(" ") else '"'


def strict(text, gold):
    t = (gold + closing(gold)).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def starts_gold(text, gold):
    t = gold.encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


bank = {x["id"]: x for x in jl(pub_p)} | {x["id"]: x for x in jl(dev_p)}
chosen = json.load(open(f"{wp}/chosen_pairs_15.json"))
path35 = json.load(open(f"{wp}/greedy_path_35.json"))
gseq = json.load(open(f"{wp}/greedy_seq.json"))
res = {}

# ---- 1. the read: specs, rows, recount
names = json.load(open(f"{wp}/final_names.json"))
finals = json.load(open(f"{wp}/final.json"))
res["specs_check"] = {"chosen_equals_path_first_15": chosen == path35[:15], "pairs_15": finals[0] == [{"part": "weights", "pairs": chosen}],
                      "host_alone_empty": finals[1] == [], "from_S_differs_only_by_donor": finals[2] == [{"part": "weights", "pairs": chosen, "donor": "S"}],
                      "other_differs_only_by_other": finals[3] == [{"part": "weights", "pairs": chosen, "other": True}]}
rows, recount, reqs = {}, {}, {}
for f in sorted(glob.glob(f"{cd}/wire_3d_pythia/out/decodes/*.jsonl")):
    name = os.path.basename(f)[:-6]
    q = json.load(open(f"{cd}/wire_3d_pythia_requests/requests/{name}.json"))
    assert q["specs"] == finals, name
    rp = f"{cd}/wire_3d_pythia_requests/responses/{name}.json"
    resp = json.load(open(rp)) if os.path.exists(rp) else None
    for r in jl(f):
        rows.setdefault((r["list"], names[r["spec_index"]]), {})[r["id"]] = r
    reqs[name] = {"list": q["items"], "response": resp is not None}
for (lst, lab), rr in sorted(rows.items()):
    ids = list(rr)
    st = {i: strict(rr[i]["generated"], bank[i]["gold"]) for i in ids}
    resp = next((json.load(open(f"{cd}/wire_3d_pythia_requests/responses/{n}.json")) for n, v in reqs.items() if v["list"] == lst and v["response"]), None)
    printed = resp["results"][names.index(lab)]["decode"] if resp else None
    recount[f"{lst} | {lab}"] = {"items": len(ids), "right": sum(st.values()), "per_task": {t: sum(st[i] for i in ids if bank[i]["task"] == t) for t in EDIT},
                                 "row_strict_differs": sum(st[i] != rr[i]["strict"] for i in ids), "row_gold_differs": sum(rr[i]["gold"] != bank[i]["gold"] for i in ids),
                                 "printed_right": printed["right"] if printed else None,
                                 "printed_per_task": {t: v[0] for t, v in printed["right_per_task"].items()} if printed else None,
                                 "begins_with_gold": sum(starts_gold(rr[i]["generated"], bank[i]["gold"]) for i in ids)}
res["requests"] = reqs
res["recount"] = recount

# ---- 2. lists, overlaps by id, word or sentence, prompt last line and gold; the few-shot lines
m3d = json.load(open(f"{cd}/wire_3d_pythia/out/metrics.json"))["steps"]["fit"]
m3c = json.load(open(f"{cd}/wire_3c_pythia/out/metrics.json"))["steps"]["fit"]
L = {"fit": m3d["fit_ids"], **m3d["decode_ids"]}
res["lists_equal_3c_3d"] = {"fit": sorted(m3c["fit_ids"]) == sorted(m3d["fit_ids"]), **{k: m3c["decode_ids"].get(k) == v for k, v in m3d["decode_ids"].items()}}
res["test_equals_join_3_edit"] = L["test"] == [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if bank[i]["task"] in EDIT]
res["fresh_equals_pair_1_edit"] = L["fresh"] == [i for i in json.load(open(p1m_p))["steps"]["items"]["ids"] if bank.get(i, {}).get("task") in EDIT]
res["rows_cover_lists"] = {f"{lst} | {lab}": sorted(rr) == sorted(L[lst]) for (lst, lab), rr in rows.items()}
last = lambda i: bank[i]["context"].split("\n")[-1]      # noqa: E731
shots = lambda i: bank[i]["context"][:bank[i]["context"].rindex("\n") + 1]      # noqa: E731
ks = list(L)
over = {}
for a_i, a in enumerate(ks):
    for b in ks[a_i + 1:]:
        A, B = set(L[a]), set(L[b])
        over[f"{a}-{b}"] = {"ids": len(A & B), "word_or_sentence": len({bank[i]["word_or_sentence"] for i in A} & {bank[i]["word_or_sentence"] for i in B}),
                            "prompt_last_line": len({last(i) for i in A} & {last(i) for i in B}), "gold": len({bank[i]["gold"] for i in A} & {bank[i]["gold"] for i in B})}
res["overlaps"] = over
blocks = collections.defaultdict(set)
for k in ks:
    for i in L[k]:
        blocks[bank[i]["task"]].add(shots(i))
res["few_shot_blocks_per_task"] = {t: len(v) for t, v in blocks.items()}
allshots = "".join(b for v in blocks.values() for b in v)
res["items_whose_text_is_in_a_few_shot_block"] = {k: {"word_or_sentence": sum(f" {bank[i]['word_or_sentence']} " in allshots for i in L[k]),
                                                      "gold_with_quotes": sum(f'"{bank[i]["gold"]}{closing(bank[i]["gold"])}' in allshots for i in L[k])} for k in ks}

# ---- 3. the greedy rebuilt from the search's board; request times
times = {}
for line in open(clist):
    k_, t_, *_ = line.split("\t")
    if "/requests/" in k_:
        times[k_.rsplit("/", 1)[1][:-5]] = t_
by_k = collections.defaultdict(list)
for line in open(f"{cd}/wire_3c_pythia/out/board.jsonl"):
    r = json.loads(line)
    if r.get("kind") != "score":
        continue
    if all(p["part"] == "weights" and set(p) == {"part", "pairs"} for p in r["spec"]):       # the search sends one weights part per pair
        flat = tuple(tuple(q) for p in r["spec"] for q in p["pairs"])
        by_k[len(flat)].append((flat, r["seq"], r["request"]))
prefix, rebuilt, steps = (), [], []
for k in range(1, len(path35) + 1):
    cand = [(p, s_, rq) for p, s_, rq in by_k[k] if set(prefix) < set(p) and len(set(p) - set(prefix)) == 1]
    if not cand:
        break
    best = max(cand, key=lambda c: c[1])
    add = next(iter(set(best[0]) - set(prefix)))
    rebuilt.append(list(add))
    steps.append({"step": k, "added": list(add), "seq": best[1], "candidates": len(cand), "request_time": times.get(best[2])})
    prefix = best[0]
res["greedy"] = {"rebuilt_equals_path_35": rebuilt == path35, "rebuilt_steps": len(rebuilt), "seq_equals_stored": [round(s["seq"], 12) for s in steps] ==
                 [round(x["value"][0], 12) for x in gseq[1:len(steps) + 1]], "steps": steps}

# ---- 4. the controls
oth = {}
for lst in ("select", "test", "fresh"):
    rr = rows.get((lst, "pairs_15_other_item"))
    if rr is None:
        continue
    o = {i: rr[i]["other"] for i in rr}
    oth[lst] = {"items": len(rr), "same_task": sum(bank[v]["task"] == bank[i]["task"] for i, v in o.items()), "itself": sum(v == i for i, v in o.items()),
                "in_same_list": sum(v in set(L[lst]) for v in o.values()), "distinct": len(set(o.values())),
                "answer_is_other_gold": sum(answer(rr[i]["generated"]).strip() == bank[o[i]]["gold"].strip() for i in rr)}
    rs = rows.get((lst, "pairs_15_from_S"))
    oth[lst]["S_rows_other_null"] = all(rs[i]["other"] is None for i in rs) if rs else None
res["controls"] = oth

# ---- 5. what the texts are, every row of the test list, by kind


def sentence(i):
    m_ = re.search(r' in " (.*) "\. Answer: "$', last(i))
    return m_.group(1) if m_ else None


def kind(i, text):
    g = bank[i]["gold"]
    a = answer(text)
    if strict(text, g):
        return "right"
    if starts_gold(text, g):
        return "gold, then not the closing quote"
    if a.strip() == "":
        return "empty answer"
    s_ = sentence(i)
    if s_ is not None and a.strip() == s_.strip():
        return "the sentence unedited"
    if s_ is not None and '"' not in text and s_.strip().startswith(a.strip()):
        return "the sentence unedited, cut at the length limit"
    words = a.split()
    if len(words) >= 6 and len(set(words)) <= len(words) / 2:
        return "a loop (half the words or fewer distinct)"
    if s_ is not None:
        sw, k = s_.split(), 0
        for w_ in words:
            while k < len(sw) and sw[k] != w_:
                k += 1
            k += 1
        if words and k <= len(sw):
            return "words of the sentence in order, the wrong ones dropped or kept"
    return "another wrong answer"


kinds = {}
for (lst, lab), rr in sorted(rows.items()):
    kinds[f"{lst} | {lab}"] = dict(collections.Counter(kind(i, rr[i]["generated"]) for i in rr).most_common())
res["kinds"] = kinds
first20 = {}
for lab in names:
    rr = rows[("test", lab)]
    first20[lab] = [{"id": i, "kind": kind(i, rr[i]["generated"]), "sentence": sentence(i), "gold": bank[i]["gold"], "text": rr[i]["generated"]} for i in L["test"][:20]]
res["test_first_20"] = first20


def kind20(i, text):
    """The coarse kinds used for the 20 rows read per cell."""
    g, a, s_ = bank[i]["gold"], answer(text), sentence(i)
    if strict(text, g):
        return "right"
    if s_ is not None and (a.strip() == s_.strip() or ('"' not in text and s_.strip().startswith(a.strip()))):
        return "the sentence unedited (whole, or cut at the length limit)"
    if '"' in text:
        return "a closed answer with the wrong words"
    return "no closing quote, not the sentence"


res["test_first_20_kinds"] = {lab: dict(collections.Counter(kind20(x["id"], x["text"]) for x in first20[lab]).most_common()) for lab in names}

# ---- 6. the search's full path on the select list (wire_3c_pythia), and what follows the gold
cdec = {}
for f in sorted(glob.glob(f"{cd}/wire_3c_pythia/out/decodes/*.jsonl")):
    name = os.path.basename(f)[:-6]
    for r in jl(f):
        cdec.setdefault((name, r["spec_index"]), {})[r["id"]] = r
path_names = json.load(open(f"{wp}/select_path_names.json"))
key35 = next(k for k in cdec if k[0].endswith("d6e2ba71") and k[1] == path_names.index("pairs_35"))
r35 = cdec[key35]
after = collections.Counter()
for i, r in r35.items():
    g = bank[i]["gold"]
    if starts_gold(r["generated"], g) and not strict(r["generated"], g):
        after[repr(r["generated"].encode("latin-1")[len(g.encode("utf-8")):][:6].decode("latin-1"))] += 1
res["path_35_select"] = {"items": len(r35), "right": sum(strict(r["generated"], bank[i]["gold"]) for i, r in r35.items()),
                         "begins_with_gold": sum(starts_gold(r["generated"], bank[i]["gold"]) for i, r in r35.items()),
                         "what_follows_the_gold_when_not_closed": dict(after.most_common(10)),
                         "examples": [{"id": i, "gold": bank[i]["gold"], "text": r["generated"]} for i, r in list(r35.items())[:4]]}

# ---- 7. paired intervals against Pythia alone, the controls and F alone (join_3's F rows on test, pair_1's on fresh)
fa = {"test": {r["id"]: r for r in jl(j3d_p) if r["condition"] == "F"}, "fresh": {r["id"]: r for r in jl(p1d_p) if r["condition"] == "F"}}


def flags(lst, lab):
    rr = fa[lst] if lab == "F alone" else rows[(lst, lab)]
    return {i: int(strict(rr[i]["generated"], bank[i]["gold"])) for i in L[lst]}


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


ivs = {}
for lst in ("test", "fresh"):
    if any((lst, lab) not in rows or len(rows[(lst, lab)]) != len(L[lst]) for lab in names):
        continue
    rng = random.Random(20261112)
    bt = {t: [i for i in L[lst] if bank[i]["task"] == t] for t in EDIT}
    n_t = len(bt[EDIT[0]])
    dr = [{t: [rng.randrange(n_t) for _ in range(n_t)] for t in EDIT} for _ in range(10000)]
    ivs[lst] = {"F alone right": sum(flags(lst, "F alone").values())}
    for x, y in (("pairs_15", "host_alone"), ("pairs_15", "pairs_15_from_S"), ("pairs_15", "pairs_15_other_item"), ("pairs_15_from_S", "host_alone"),
                 ("pairs_15", "F alone")):
        fx, fy = flags(lst, x), flags(lst, y)
        d = {i: fx[i] - fy[i] for i in L[lst]}
        vals = [Fraction(sum(sum(d[bt[t][k]] for k in dd[t]) for t in EDIT), 4 * n_t) for dd in dr]
        ivs[lst][f"{x} - {y}"] = {"mean": round(sum(d.values()) / (4 * n_t), 5), "lo": round(float(pct(vals, Fraction(5, 2))), 5),
                                  "hi": round(float(pct(vals, Fraction(195, 2))), 5), "x_only": sum(v > 0 for v in d.values()), "y_only": sum(v < 0 for v in d.values())}
res["intervals"] = ivs
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("specs_check", "requests", "recount", "lists_equal_3c_3d", "test_equals_join_3_edit", "fresh_equals_pair_1_edit", "rows_cover_lists", "overlaps",
          "few_shot_blocks_per_task", "items_whose_text_is_in_a_few_shot_block", "controls", "kinds", "test_first_20_kinds", "path_35_select", "intervals"):
    print(k, json.dumps(res[k], ensure_ascii=False))
print("greedy", json.dumps({k: v for k, v in res["greedy"].items() if k != "steps"}))
for s in res["greedy"]["steps"][:18]:
    print("  ", json.dumps(s))
