"""dist_1: the per-host numbers of the journal entry recomputed from the stored rows, asserted equal to metrics.json.

python3 -I recompute.py <metrics.json> <decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/dist_1/out/{metrics.json,decodes.jsonl}; bank/smoke_7/season_1/published.jsonl (gold, prompt,
the item's sentence `word_or_sentence`). Rows without `host` are main's; the earlier hosts' rows carry `host`.
1. Per host, per condition (alone `O`, joined to F `all`, joined to S `S`) and per task: accuracy from the stored strict flag, and
   re-scored from text and gold (the first len(gold + closing quote) bytes equal them; ` "` after a gold that starts with a space,
   `"` otherwise); gain = all - O, skill part = all - S, S - O; items whose tokens differ from the host alone. All asserted equal to
   `steps.results.dist.<host>` and `steps.summary.dist.<host>`. Main's O_plain text equals its O text on every item.
2. Earlier host alone against main alone: items whose text differs (review N4 of the dist_1 review).
3. Unrelated text, counted: an item's text (before the first double quote, as bytegraft_jeopardy.answer_of) holds a word of the
   item's sentence when the two share a lower-case word of letters [a-z]+; counted for any such word and for words of 4 or more
   letters, over the 200 items and over the 160 items of the four edit tasks (on contains_word the right answer is Yes or No).
4. Four samples per earlier host, the same items for every host: the first item of contains_word, del_word, ins_word and sub_word
   in item order (main's texts beside).
Not recomputable here: the distances and the first-token accuracy (not in the rows); they are copied from metrics.json.
"""
import collections
import json
import re
import sys

metrics, decodes, published, out = sys.argv[1:5]
m = json.load(open(metrics))
R, SUM = m["steps"]["results"]["dist"], m["steps"]["summary"]["dist"]
ids = m["steps"]["items"]["ids"]
assert len(ids) == 200
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
by = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        key = (r.get("host", "main"), r["condition"])
        assert r["id"] not in by[key], (key, r["id"])
        by[key][r["id"]] = r
HOSTS = ["main", "stage1-step1907359-tokens4001B", "stage1-step970000-tokens2035B", "stage1-step190000-tokens399B"]
EARLIER = HOSTS[1:]
assert list(R) == HOSTS and list(SUM) == HOSTS
assert set(by) == {("main", c) for c in ("O_plain", "O", "all", "S", "F")} | {(h, c) for h in EARLIER for c in ("O", "all", "S")}
assert all(set(v) == set(ids) for v in by.values())
CONDS = ["O", "all", "S"]
tasks = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
assert sorted({bank[i]["task"] for i in ids}) == tasks


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def words(text, least=1):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= least}


right = {}
for (h, c), rows in by.items():
    right[h, c] = {i: flag(rows[i]["correct"]) for i in ids}
    assert {i: strict(rows[i]["generated"], bank[i]["gold"]) for i in ids} == right[h, c], (h, c)
assert all(by["main", "O_plain"][i]["generated"] == by["main", "O"][i]["generated"] for i in ids)


def mean(h, c, task=None):
    sel = [i for i in ids if task is None or bank[i]["task"] == task]
    return sum(right[h, c][i] for i in sel) / len(sel)


edit = [i for i in ids if bank[i]["task"] != "contains_word"]
assert len(edit) == 160
hosts = {}
for h in HOSTS:
    acc = {c: {**{t: mean(h, c, t) for t in tasks}, "mean": mean(h, c)} for c in CONDS}
    for c in CONDS:
        for t in tasks:
            assert abs(acc[c][t] - R[h]["accuracy"][c][t]["mean"]) < 1e-12, (h, c, t)
        assert abs(acc[c]["mean"] - R[h]["accuracy"][c]["mean"]["mean"]) < 1e-12, (h, c)
    gain, skill, s_minus = acc["all"]["mean"] - acc["O"]["mean"], acc["all"]["mean"] - acc["S"]["mean"], acc["S"]["mean"] - acc["O"]["mean"]
    assert abs(acc["O"]["mean"] - SUM[h]["alone"]) < 1e-12
    assert abs(gain - SUM[h]["gain"]["mean"]) < 1e-12 and abs(skill - SUM[h]["skill_part"]["mean"]) < 1e-12
    assert abs(s_minus - SUM[h]["S_minus_alone"]["mean"]) < 1e-12
    tok = {c: sum(by[h, c][i]["tokens"] != by[h, "O"][i]["tokens"] for i in ids) for c in ("all", "S")}
    assert tok == R[h]["tokens_differ_from_alone"], (h, tok)
    overlap = {}
    for c in CONDS:
        hit = {i: words(answer(by[h, c][i]["generated"])) & words(bank[i]["word_or_sentence"]) for i in ids}
        overlap[c] = {"any_word_200": sum(bool(hit[i]) for i in ids), "any_word_edit_160": sum(bool(hit[i]) for i in edit),
                      "word_4plus_200": sum(any(len(w) >= 4 for w in hit[i]) for i in ids),
                      "word_4plus_edit_160": sum(any(len(w) >= 4 for w in hit[i]) for i in edit)}
    hosts[h] = {"accuracy": acc, "gain": gain, "skill_part": skill, "S_minus_alone": s_minus, "tokens_differ_from_alone": tok,
                "alone_text_differs_from_main_alone": sum(by[h, "O"][i]["generated"] != by["main", "O"][i]["generated"] for i in ids),
                "joined_texts_holding_a_word_of_the_sentence": overlap,
                "copied_from_metrics": {k: R[h][k] for k in ("steps", "fraction_of_main_steps", "distance", "first_token_accuracy",
                                                            "landed_relative_to_own", "reading", "gain_reading")}}

pick = [next(i for i in ids if bank[i]["task"] == t) for t in tasks[:4]]
samples = {h: [{"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
                **{c: by[h, c][i]["generated"] for c in CONDS}} for i in pick] for h in HOSTS}
result = {"items": len(ids), "hosts": hosts, "samples": samples,
          "checks": "strict flags re-scored from text and gold equal the stored ones in every host and condition; main's O_plain "
                    "text equals O's; per-task and mean accuracy, gain, skill part, S - alone, tokens differing from alone equal "
                    "metrics.json"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
for h in HOSTS:
    v = hosts[h]
    print(h, {c: v["accuracy"][c]["mean"] for c in CONDS}, "differs from main alone:", v["alone_text_differs_from_main_alone"])
    print("   ", json.dumps(v["joined_texts_holding_a_word_of_the_sentence"]))
