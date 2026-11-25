"""map_1: the numbers of the journal entry recomputed from the stored rows, asserted equal to metrics.json where it stores them.

python3 -I recompute.py <metrics.json> <decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/map_1/out/{metrics.json,decodes.jsonl}; bank/smoke_7/season_1/published.jsonl (gold, prompt),
the file `args.json` names in `--published`. Every row carries host stage1-step1907359-tokens4001B (H). Conditions: H alone (`O`),
F_map, S_map, main_map, F_mapT, S_mapT on the 200 items; F_shuffled and F_procrustes on a 100-item subset (20 per task).
1. Strict flags: the stored `correct`, and re-scored from text and gold (the first len(gold + closing quote) bytes equal them; the
   closing quote is ` "` after a gold that starts with a space, `"` otherwise, as bytegraft_score.closing).
2. Lenient read: the text before the first double quote, stripped, equals the stripped gold (bytegraft_jeopardy.answer_of).
3. Per condition and task, right counts and accuracy, and the mean of the five task means, under both reads; for the subset
   conditions on their 100 items, with H alone on the same items beside them.
4. Paired differences (x - y on the items x was decoded on), mean of task means, with a paired bootstrap interval: 2,000 draws,
   items resampled within task with one set of draws per item set shared by every condition (random.Random(20261111)), 2.5th and
   97.5th percentiles. The job's intervals use numpy draws of their own, so they differ in the last digits; the means are asserted.
5. Texts equal to and different from H alone's; fixed and broken against H alone; on contains_word, the answers Yes, No and other
   per condition, the gold's Yes and No counts, the answers that are "The" alone and the texts whose first bytes are "The", and the
   texts right by the lenient read but not by the strict one.
6. On the four edit tasks, the texts (before the first double quote) that hold a lower-case word of 4 or more letters [a-z] of the
   item's sentence (`word_or_sentence`), as in dist_1's recompute.py.
7. Samples: the first item of each task in item order with every condition's text and both reads; the first contains_word item
   F_mapT gets right by the lenient read and wrong by the strict one.
Not recomputable here (not in the rows): the maps' errors, coverage and relative pass, λ and its edges, the texts against join_3's;
they are copied from metrics.json.
"""
import collections
import json
import random
import re
import sys

metrics, decodes, published, out = sys.argv[1:5]
m = json.load(open(metrics))
R, SUM = m["steps"]["results"]["map"], m["steps"]["summary"]
ids = m["steps"]["items"]["ids"]
assert len(ids) == 200 and m["status"] == "ok"
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
by = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        assert r["host"] == "stage1-step1907359-tokens4001B", r["host"]
        assert r["id"] not in by[r["condition"]], (r["condition"], r["id"])
        by[r["condition"]][r["id"]] = r
FULL = ["O", "F_map", "S_map", "main_map", "F_mapT", "S_mapT"]
SUB = ["F_shuffled", "F_procrustes"]
CONDS = FULL + SUB
assert set(by) == set(CONDS)
assert all(set(by[c]) == set(ids) for c in FULL)
sub = [i for i in ids if i in by["F_shuffled"]]
assert len(sub) == 100 and set(by["F_procrustes"]) == set(sub)
tasks = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
assert sorted({bank[i]["task"] for i in ids}) == tasks
assert all(sum(bank[i]["task"] == t for i in sub) == 20 for t in tasks)


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()


def lenient(text, gold):
    return answer(text) == gold.strip()


items_of = {c: (sub if c in SUB else ids) for c in CONDS}
reads = {"strict": {}, "lenient": {}}
for c in CONDS:
    xs = items_of[c]
    reads["strict"][c] = {i: flag(by[c][i]["correct"]) for i in xs}
    assert {i: strict(by[c][i]["generated"], bank[i]["gold"]) for i in xs} == reads["strict"][c], c
    reads["lenient"][c] = {i: lenient(by[c][i]["generated"], bank[i]["gold"]) for i in xs}


def counts(read, c, xs):
    return {t: sum(reads[read][c][i] for i in xs if bank[i]["task"] == t) for t in tasks}


def mean_of_task_means(v, xs):
    per = {t: [v[i] for i in xs if bank[i]["task"] == t] for t in tasks}
    return sum(sum(p) / len(p) for p in per.values()) / len(tasks)


accuracy = {}
for r in reads:
    accuracy[r] = {}
    for c in CONDS:
        xs = items_of[c]
        n = len(xs) // len(tasks)
        cnt = counts(r, c, xs)
        accuracy[r][c] = {"items": len(xs), "right_of_per_task": n, "right": cnt,
                          "by_task": {t: cnt[t] / n for t in tasks}, "mean": mean_of_task_means(reads[r][c], xs)}
    accuracy[r]["O_on_subset"] = {"items": len(sub), "right_of_per_task": 20, "right": counts(r, "O", sub),
                                  "mean": mean_of_task_means(reads[r]["O"], sub)}
for c in CONDS:
    for t in tasks:
        assert abs(accuracy["strict"][c]["by_task"][t] - R["accuracy"][c][t]["mean"]) < 1e-12, (c, t)
    assert abs(accuracy["strict"][c]["mean"] - SUM["accuracy"][c]["mean"]) < 1e-12, c

rng = random.Random(20261111)
DRAWS = 2000


def task_draws(xs):
    pos = {t: [i for i in xs if bank[i]["task"] == t] for t in tasks}
    return [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(DRAWS)]


draws = {"full": task_draws(ids), "sub": task_draws(sub)}


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def paired(read, x, y):
    xs = items_of[x]
    d = {i: reads[read][x][i] - reads[read][y][i] for i in xs}
    boot = [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in tasks) / len(tasks) for dr in draws["sub" if x in SUB else "full"]]
    return {"mean": mean_of_task_means(d, xs), "lo": pct(boot, 2.5), "hi": pct(boot, 97.5), "items": len(xs)}


PAIRS = [("F_map", "S_map"), ("F_mapT", "S_mapT"), ("main_map", "O"), ("F_map", "O"), ("S_map", "O"), ("F_mapT", "O"),
         ("S_mapT", "O"), ("F_shuffled", "O"), ("F_procrustes", "O")]
differences = {r: {f"{x}_minus_{y}": paired(r, x, y) for x, y in PAIRS} for r in reads}
interval_vs_job = {}
for x, y in PAIRS:
    k = f"{x}_minus_{y}"
    job = SUM["differences"][k]
    assert abs(differences["strict"][k]["mean"] - job["mean"]) < 1e-12, k
    interval_vs_job[k] = {"here": [differences["strict"][k]["lo"], differences["strict"][k]["hi"]], "job": [job["lo"], job["hi"]]}

texts = {"equal_to_H_alone": {}, "differ_from_H_alone": {}}
fixed_broken = {r: {} for r in reads}
for c in CONDS[1:]:
    xs = items_of[c]
    eq = sum(by[c][i]["generated"] == by["O"][i]["generated"] for i in xs)
    texts["equal_to_H_alone"][c], texts["differ_from_H_alone"][c] = eq, len(xs) - eq
    for r in reads:
        fixed_broken[r][c] = {"fixed": sum(reads[r][c][i] and not reads[r]["O"][i] for i in xs),
                              "broken": sum(reads[r]["O"][i] and not reads[r][c][i] for i in xs)}
assert texts["differ_from_H_alone"] == R["texts_differ_from_alone"], texts
assert texts["equal_to_H_alone"]["main_map"] == R["main_map_equals_host_alone"]
assert fixed_broken["strict"] == R["fixed_broken_vs_alone"], fixed_broken["strict"]

cw = [i for i in ids if bank[i]["task"] == "contains_word"]
contains_word = {"gold": dict(collections.Counter(bank[i]["gold"].strip() for i in cw))}
for c in CONDS:
    xs = [i for i in cw if i in by[c]]
    a = collections.Counter(answer(by[c][i]["generated"]) for i in xs)
    contains_word[c] = {"items": len(xs), "Yes": a["Yes"], "No": a["No"], "other": len(xs) - a["Yes"] - a["No"],
                        "answer_The": a["The"], "starts_with_The": sum(by[c][i]["generated"].startswith("The") for i in xs),
                        "lenient_right_strict_wrong": sum(reads["lenient"][c][i] and not reads["strict"][c][i] for i in xs),
                        "most_common_answers": a.most_common(4)}


def words4(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4}


edit_items = {c: [i for i in items_of[c] if bank[i]["task"] != "contains_word"] for c in CONDS}
sentence_word = {c: {"edit_items": len(edit_items[c]),
                     "texts_holding_a_word_of_4_or_more_letters_of_the_sentence": sum(
                         bool(words4(answer(by[c][i]["generated"])) & words4(bank[i]["word_or_sentence"])) for i in edit_items[c])}
                 for c in CONDS}


def sample(i):
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": by[c][i]["generated"], "strict": reads["strict"][c][i], "lenient": reads["lenient"][c][i]}
               for c in CONDS if i in by[c]}}


samples = {t: sample(next(i for i in ids if bank[i]["task"] == t)) for t in tasks}
samples["F_mapT_lenient_right_strict_wrong"] = sample(next(i for i in cw if reads["lenient"]["F_mapT"][i] and not reads["strict"]["F_mapT"][i]))
copied = {k: R[k] for k in ("reading", "reading_task", "shuffled", "notes", "reference_skill_part", "heldout_error_mean",
                            "items_error_mean", "heldout_error_mean_task_format", "items_error_mean_task_format",
                            "F_map_equals_main_F_join_join_3", "main_map_equals_main_alone_join_3", "layers", "layers_task_format")}
copied["lambda_edges"] = m["steps"]["map_fit"]["lambda_edges"]
copied["gates"] = SUM["gates"]
result = {"items": len(ids), "subset_items": len(sub), "accuracy": accuracy, "differences": differences,
          "interval_vs_job_strict": interval_vs_job, "texts": texts, "fixed_broken_vs_H_alone": fixed_broken,
          "contains_word": contains_word, "sentence_words_edit_tasks": sentence_word, "samples": samples, "copied_from_metrics": copied,
          "checks": "strict flags re-scored from text and gold equal the stored ones for every condition; per-task and mean strict "
                    "accuracy, every difference's mean, texts differing from H alone, main_map's texts equal to H alone's, fixed and "
                    "broken against H alone equal metrics.json; intervals are this file's own draws"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for r in reads:
    print(r, {c: [accuracy[r][c]["right"][t] for t in tasks] + [round(accuracy[r][c]["mean"], 4)] for c in CONDS})
    print("  ", {k: [round(v["mean"], 4), round(v["lo"], 4), round(v["hi"], 4)] for k, v in differences[r].items()})
print(json.dumps(texts), json.dumps(fixed_broken))
print(json.dumps(sentence_word))
print(json.dumps({c: {k: v for k, v in contains_word[c].items() if k != "most_common_answers"} if c != "gold" else contains_word[c]
                  for c in contains_word}))
