"""pair_1: two readouts from the stored rows (no model run).

python3 -I readouts.py <pair_1 decodes.jsonl> <pair_1 metrics.json> <jeopardy_items_5shot.jsonl> <published.jsonl>
                       <join_3 decodes.jsonl> <join_1 decodes.jsonl> <dev.jsonl> <out.json>
Inputs: s3 results/bytegraft/pair/pair_1/out/{decodes.jsonl,metrics.json}; bank/jeopardy_1/out/jeopardy_items_5shot.jsonl;
bank/smoke_7/season_1/{published,dev}.jsonl; join/join_3/out/decodes.jsonl; join/join_1/out/decodes.jsonl.

(a) Questions. Each condition's stored `answer` (the text before the first closing quote) under SQuAD's normalization, as
`bytegraft_jeopardy.normalize`: whose answer the join's equals (O's, F's, both, neither), the no-skill join's agreement with O, and
the right/wrong patterns of O, F and the join by the stored `normalized` flag. O is the step path (`O`), which the readings use.
(b) contains_char by word length: the item's word is `word_or_sentence` in published.jsonl (dev.jsonl for join_1), stripped; 1 to 3
letters against 4 or more; the stored `correct` flags of O, the F join (`all`) and F, in pair_1 (20 fresh items, strict), join_3
(40 items, strict) and join_1 (20 dev items, scored on the first len(gold) bytes; no F rows); "Yes" counted on the text before the
first quote.
Asserts: every recomputed normalized flag equals the stored one; pair_1's accuracies recomputed here equal metrics.json.
"""
import collections
import json
import re
import string
import sys

pair_dec, pair_met, questions, published, j3_dec, j1_dec, dev, out = sys.argv[1:9]
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(ARTICLES.sub(" ", s).split())


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8").read().split("\n") if line]


def by_item(rows, task):
    d = collections.defaultdict(dict)
    for r in rows:
        if r["task"] == task:
            d[r["id"]][r["condition"]] = r
    return d


rows = jsonl(pair_dec)
assert len(rows) == 3200
met = json.load(open(pair_met))["steps"]["results"]
gold_q = {x["id"]: x["gold"] for x in jsonl(questions)}
assert len(gold_q) == 400

# (a) questions
q = by_item(rows, "jeopardy")
assert len(q) == 400 and all(set(c) == {"O_plain", "O", "all", "S", "F"} for c in q.values())
conds = ["O_plain", "O", "all", "S", "F"]
right = {c: 0 for c in conds}
for i, c in q.items():
    g = normalize(gold_q[i])
    for k in conds:
        r = c[k]
        assert r["normalized"] == (r["closed"] and normalize(r["answer"]) == g), (i, k)
        right[k] += r["normalized"]
for k in conds:
    assert right[k] == round(400 * met["pair"]["questions"]["accuracy"][k]["mean"]["mean"]), k

n = {k: {i: normalize(c[k]["answer"]) for i, c in q.items()} for k in conds}
ok = {k: {i: c[k]["normalized"] for i, c in q.items()} for k in conds}
ids = sorted(q)
assert all(n["O_plain"][i] == n["O"][i] for i in ids)

join_equals = collections.Counter()
where_parents_differ = collections.Counter()
for i in ids:
    o, f, j = n["O"][i], n["F"][i], n["all"][i]
    join_equals["both" if j == o and j == f else "O_only" if j == o else "F_only" if j == f else "neither"] += 1
    if o != f:
        where_parents_differ["follows_O" if j == o else "follows_F" if j == f else "neither"] += 1
where_parents_differ["n"] = sum(n["O"][i] != n["F"][i] for i in ids)

patterns = {}
for name, sel in [("both_parents_right", lambda i: ok["O"][i] and ok["F"][i]),
                  ("O_only_right", lambda i: ok["O"][i] and not ok["F"][i]),
                  ("F_only_right", lambda i: ok["F"][i] and not ok["O"][i]),
                  ("both_parents_wrong", lambda i: not ok["O"][i] and not ok["F"][i])]:
    s = [i for i in ids if sel(i)]
    patterns[name] = {"n": len(s), "join_right": sum(ok["all"][i] for i in s), "S_join_right": sum(ok["S"][i] for i in s)}
assert sum(p["n"] for p in patterns.values()) == 400

readout_a = {
    "right_of_400": right,
    "join_answer_equals": dict(join_equals),
    "where_O_and_F_answers_differ": dict(where_parents_differ),
    "S_join_answer_equals_O": sum(n["S"][i] == n["O"][i] for i in ids),
    "join_answer_equals_O": sum(n["all"][i] == n["O"][i] for i in ids),
    "O_plain_answer_equals_O": sum(n["O_plain"][i] == n["O"][i] for i in ids),
    "right_wrong_patterns_O_F": patterns,
    "text_after_first_quote": {k: dict(collections.Counter(c[k]["generated"].split('"', 1)[1] for c in q.values() if c[k]["closed"]))
                               for k in conds},
    "join_answer_text_equals_O": sum(q[i]["all"]["answer"] == q[i]["O"]["answer"] for i in ids),
    "of_these_tokens_differ": sum(q[i]["all"]["answer"] == q[i]["O"]["answer"] and q[i]["all"]["tokens"] != q[i]["O"]["tokens"]
                                  for i in ids),
}

# (b) contains_char by word length
bank = [x for x in jsonl(published) + jsonl(dev) if x["task"] == "contains_char"]
word = {x["id"]: x["word_or_sentence"].strip() for x in bank}
gold_c = {x["id"]: x["gold"] for x in bank}


def by_length(dec_rows, n_items, conds):
    c = by_item(dec_rows, "contains_char")
    assert len(c) == n_items
    res = {}
    for name, sel in [("1_to_3_letters", lambda w: len(w) <= 3), ("4_or_more_letters", lambda w: len(w) >= 4)]:
        s = [i for i in c if sel(word[i])]
        assert all(word[i].isalpha() for i in s)
        yes = [i for i in s if c[i]["all"]["generated"].split('"')[0].strip() == "Yes"]
        res[name] = {"n": len(s), "gold_yes": sum(gold_c[i] == "Yes" for i in s),
                     "right": {k: sum(c[i][k]["correct"] for i in s) for k in conds},
                     "join_says_yes": len(yes), "join_says_yes_right": sum(c[i]["all"]["correct"] for i in yes)}
    assert sum(v["n"] for v in res.values()) == n_items
    res["right_all_items"] = {k: sum(c[i][k]["correct"] for i in c) for k in conds}
    return res


j3, j1 = jsonl(j3_dec), jsonl(j1_dec)
assert len(j3) == 3840 and len(j1) == 2380
readout_b = {"pair_1": by_length(rows, 20, ("O", "all", "F")), "join_3": by_length(j3, 40, ("O", "all", "F")),
             "join_1_dev_first_len_gold_bytes": by_length(j1, 20, ("O", "all"))}
for k in ("O", "all", "F"):
    assert readout_b["pair_1"]["right_all_items"][k] == round(20 * met["accuracy"]["all"][k]["contains_char"]["mean"]), k
for names, key in [(("pair_1", "join_3"), "pooled_4_or_more_letters_pair_1_join_3"),
                   (("pair_1", "join_3", "join_1_dev_first_len_gold_bytes"), "pooled_4_or_more_letters_with_join_1")]:
    long_ = [readout_b[r]["4_or_more_letters"] for r in names]
    conds = ("O", "all", "F") if len(names) == 2 else ("O", "all")
    readout_b[key] = {"n": sum(x["n"] for x in long_), "right": {k: sum(x["right"][k] for x in long_) for k in conds}}

result = {"a_questions_normalized_answers": readout_a, "b_contains_char_by_word_length": readout_b}
json.dump(result, open(out, "w"), indent=1)
print(json.dumps(result, indent=1))
