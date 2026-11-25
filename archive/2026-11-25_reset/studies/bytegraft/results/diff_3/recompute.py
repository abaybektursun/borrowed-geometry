"""diff_3 Run M: the numbers of the journal entry recomputed from the stored rows, asserted equal to metrics.json.

python3 -I recompute.py <diff_3m metrics.json> <diff_3m decodes.jsonl> <join_4 decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/diff_3m/out/{metrics.json,decodes.jsonl}; results/bytegraft/join/join_4/out/decodes.jsonl (the three
joins `deciding`, `deciding_early`, `deciding_late`, read from there, on the 200 word-task items); bank/smoke_7/season_1/published.jsonl.
Host `main` throughout. Conditions from diff_3m's rows: `main` alone (`O`), the direct-write controls PD, PD_early, PD_late, and P2
(proxy tuning on body outputs); the 20 re-decoded rows of each join (known answer 40) are checked against join_4's.
1. Strict flags re-scored from text and gold (the first len(gold + closing quote) bytes); lenient: the text before the first double
   quote, stripped, equals the stripped gold.
2. Per condition: right counts per task; the mean of the four edit-task means (del_word, ins_word, sub_word, swap_word), both reads;
   stops at end of text; contains_word's Yes and No; texts, fixed and broken against `main` alone. Asserted equal to `accuracy`, `counts`.
3. Paired differences on the edit tasks (2,000 draws within task, random.Random(20261111)), fixed and broken; means asserted equal to
   `differences`, the job's intervals beside. The share (control − alone) / (join − alone) per layer set, from the same draws.
4. End of text: per condition, the edit items scored wrong by the strict rule whose text ends at end of text before any closing quote,
   and how many of those the lenient rule scores right.
5. Samples: an edit item the join gets right and PD wrong; one PD_early leaves as `main` alone while `deciding_early` fixes it.
"""
import collections
import json
import random
import sys

metrics, decodes, j4, published, out = sys.argv[1:6]
m = json.load(open(metrics))
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 16
R = m["steps"]["results"]["diff3"]
ids = m["steps"]["items"]["ids"]
assert len(ids) == 200
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
rows = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        assert r["host"] == "main" and r["id"] not in rows[r["condition"]]
        rows[r["condition"]][r["id"]] = r
JOINS = ["deciding", "deciding_early", "deciding_late"]
for line in open(j4, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["condition"] in JOINS and r["id"] in set(ids):
            rows[r["condition"]][r["id"]] = r
CONDS = ["O", "PD", "PD_early", "PD_late", "P2"] + JOINS
assert all(set(rows[c]) == set(ids) for c in CONDS)
repro = {c: sum(rows[c + "_reproduced"][i]["generated"] == rows[c][i]["generated"] for i in rows[c + "_reproduced"]) for c in JOINS}
assert all(v == 20 == len(rows[c + "_reproduced"]) for c, v in repro.items()), repro
tasks = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
EDIT = tasks[1:]


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()


reads = {"strict": {}, "lenient": {}}
for c in CONDS:
    reads["strict"][c] = {i: flag(rows[c][i]["correct"]) for i in ids}
    assert {i: strict(rows[c][i]["generated"], bank[i]["gold"]) for i in ids} == reads["strict"][c], c
    reads["lenient"][c] = {i: answer(rows[c][i]["generated"]) == bank[i]["gold"].strip() for i in ids}


def mean_of(v, xs=ids):
    per = [[v[i] for i in xs if bank[i]["task"] == t] for t in EDIT]
    return sum(sum(p) / len(p) for p in per) / len(EDIT)


edit = [i for i in ids if bank[i]["task"] in EDIT]
conds = {}
for c in CONDS:
    cw = [answer(rows[c][i]["generated"]) for i in ids if bank[i]["task"] == "contains_word"]
    eos_wrong = [i for i in edit if rows[c][i]["stop"] == "eos" and not reads["strict"][c][i]]
    conds[c] = {**{r: {"right_per_task": {t: sum(reads[r][c][i] for i in ids if bank[i]["task"] == t) for t in tasks},
                       "edit_mean": mean_of(reads[r][c])} for r in reads},
                "stopped_at_end_of_text": sum(rows[c][i]["stop"] == "eos" for i in ids),
                "edit_items_stopped_at_end_of_text": sum(rows[c][i]["stop"] == "eos" for i in edit),
                "edit_wrong_strict_and_stopped": len(eos_wrong),
                "of_those_right_lenient": sum(reads["lenient"][c][i] for i in eos_wrong),
                "contains_word_yes_no": [cw.count("Yes"), cw.count("No")]}
    if c != "O":
        conds[c].update({"texts_differ_from_alone": sum(rows[c][i]["generated"] != rows["O"][i]["generated"] for i in ids),
                         "fixed_vs_alone": sum(reads["strict"][c][i] and not reads["strict"]["O"][i] for i in ids),
                         "broken_vs_alone": sum(reads["strict"]["O"][i] and not reads["strict"][c][i] for i in ids)})
        ck = R["counts"][c]
        assert [conds[c]["texts_differ_from_alone"], conds[c]["fixed_vs_alone"], conds[c]["broken_vs_alone"],
                conds[c]["stopped_at_end_of_text"], conds[c]["contains_word_yes_no"]] == \
            [ck["texts_differ"], ck["fixed"], ck["broken"], ck["stopped_at_end_of_text"], ck["contains_word_yes_no"]], (c, ck)
    for r in reads:
        assert abs(conds[c][r]["edit_mean"] - R["accuracy"][c]["edit"][r]["mean"]["mean"]) < 1e-12, (c, r)

rng = random.Random(20261111)
pos = {t: [i for i in ids if bank[i]["task"] == t] for t in EDIT}
DR = [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def boot(d):
    return [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in EDIT) / len(EDIT) for dr in DR]


def paired(x, y, rule="strict"):
    d = {i: reads[rule][x][i] - reads[rule][y][i] for i in ids}
    b = boot(d)
    return {"mean": mean_of(d), "lo": pct(b, 2.5), "hi": pct(b, 97.5),
            "fixed": sum(reads[rule][x][i] and not reads[rule][y][i] for i in edit),
            "broken": sum(reads[rule][y][i] and not reads[rule][x][i] for i in edit)}


PAIRS = {"deciding-PD": ("deciding", "PD"), "deciding-O": ("deciding", "O"), "PD-O": ("PD", "O"),
         "deciding_early-PD_early": ("deciding_early", "PD_early"), "deciding_early-O": ("deciding_early", "O"),
         "PD_early-O": ("PD_early", "O"), "deciding_late-PD_late": ("deciding_late", "PD_late"), "deciding_late-O": ("deciding_late", "O"),
         "PD_late-O": ("PD_late", "O"), "deciding-P2": ("deciding", "P2"), "P2-O": ("P2", "O")}
differences = {}
for name, (x, y) in PAIRS.items():
    j = R["differences"][name]["edit"]
    differences[name] = {r: {**paired(x, y, r), "job_interval": [j[r]["mean"]["lo"], j[r]["mean"]["hi"]]} for r in reads}
    for r in reads:
        assert abs(differences[name][r]["mean"] - j[r]["mean"]["mean"]) < 1e-12, (name, r)
shares = {}
for jn, ctl in (("deciding", "PD"), ("deciding_early", "PD_early"), ("deciding_late", "PD_late")):
    dc = {i: reads["strict"][ctl][i] - reads["strict"]["O"][i] for i in ids}
    dj = {i: reads["strict"][jn][i] - reads["strict"]["O"][i] for i in ids}
    bc, bj = boot(dc), boot(dj)
    ratios = [a / b for a, b in zip(bc, bj) if b > 0]
    shares[jn] = {"share": mean_of(dc) / mean_of(dj), "lo": pct(ratios, 2.5), "hi": pct(ratios, 97.5), "draws": len(ratios),
                  "job": R["sentences"][jn]["share"]}
    assert abs(shares[jn]["share"] - R["sentences"][jn]["share"]["share"]) < 1e-12, jn


def sample(i, cs):
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": rows[c][i]["generated"], "strict": reads["strict"][c][i], "stop": rows[c][i]["stop"]} for c in cs}}


samples = {"join_right_PD_wrong": sample(next(i for i in edit if reads["strict"]["deciding"][i] and not reads["strict"]["PD"][i]),
                                         ["O", "deciding", "PD", "P2"]),
           "early_join_fixes_PD_early_does_not": sample(next(i for i in edit if reads["strict"]["deciding_early"][i]
                                                             and not reads["strict"]["O"][i] and not reads["strict"]["PD_early"][i]),
                                                        ["O", "deciding_early", "PD_early"])}
result = {"items": len(ids), "conditions": conds, "differences_edit_tasks": differences, "shares": shares, "reproduced_of_20": repro,
          "samples": samples, "copied_from_metrics": {"sentences": m["steps"]["summary"]["sentences"]},
          "checks": "16 gates true; strict flags re-scored equal the stored ones in every condition, the joins' join_4 rows included; the "
                    "20 re-decoded rows of each join equal join_4's texts; every accuracy, count, difference mean and share equals "
                    "metrics.json; intervals are this file's own draws, the job's beside"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for c in CONDS:
    v = conds[c]
    print(c, [v["strict"]["right_per_task"][t] for t in tasks], round(v["strict"]["edit_mean"], 4), "len", round(v["lenient"]["edit_mean"], 4),
          "eos", v["stopped_at_end_of_text"], "edit eos", v["edit_items_stopped_at_end_of_text"], "wrong&eos", v["edit_wrong_strict_and_stopped"],
          "lenient-right of those", v["of_those_right_lenient"], "cw", v["contains_word_yes_no"])
for n, v in differences.items():
    print(n, {r: [round(v[r][k], 4) for k in ("mean", "lo", "hi")] + [v[r]["fixed"], v[r]["broken"]] for r in reads})
print(json.dumps({k: [round(v["share"], 3), round(v["lo"], 3), round(v["hi"], 3)] for k, v in shares.items()}), repro)
