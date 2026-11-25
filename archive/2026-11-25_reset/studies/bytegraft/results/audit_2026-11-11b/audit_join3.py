"""Audit of join_3 from the stored rows (no model run).

python3 -I audit_join3.py <join_3 decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>

1. Strict and old flags re-scored from `generated` and the gold (closing quote `"` after Yes/No, ` "` after a spaced gold);
   flags that differ from the stored ones counted per condition.
2. What a right text looks like per condition: the bytes after gold + closing quote.
3. Means (12 tasks, five word tasks), paired differences, fixed/broken, own bootstrap (10,000 draws within task, seed 7).
4. "Follows the other item" under four measures, for every join and for O alone (the null).
5. The other items: unit, target word, stem, gold.
6. The size match: S_scaled's landed size against the F join's own run, from the per-step records.
"""
import collections
import difflib
import json
import random
import re
import sys

dec_path, met_path, pub_path, out_path = sys.argv[1:5]
rows = [json.loads(x) for x in open(dec_path, encoding="utf-8") if x.strip()]
met = json.load(open(met_path))["steps"]
pub = {x["id"]: x for x in (json.loads(y) for y in open(pub_path, encoding="utf-8") if y.strip())}
by = collections.defaultdict(dict)
for r in rows:
    by[r["id"]][r["condition"]] = r
ids = sorted(by)
assert len(ids) == 480 and all(len(v) == 8 for v in by.values())
assert ids == sorted(met["items"]["ids"])
COND = ["O", "all", "S", "S_scaled", "other", "F", "O+P0"]
task = {i: by[i]["O"]["task"] for i in ids}
TASKS = sorted(set(task.values()))
WORD = [t for t in TASKS if t.endswith("_word")]
assert len(WORD) == 5 and len(TASKS) == 12


def closing(g):
    return ' "' if g.startswith(" ") else '"'


# 1. re-score
diff = collections.Counter()
diff_old = collections.Counter()
flag = {c: {} for c in COND + ["O_plain"]}
tail = {c: collections.Counter() for c in COND}
short_wrong = collections.Counter()
for i in ids:
    gold = pub[i]["gold"]
    g = (gold + closing(gold)).encode("utf-8")
    for c in COND + ["O_plain"]:
        r = by[i][c]
        b = r["generated"].encode("latin-1")
        f = b[:len(g)] == g
        fo = b[:len(gold.encode("utf-8"))] == gold.encode("utf-8")
        flag[c][i] = f
        diff[c] += f != bool(r["correct"])
        diff_old[c] += fo != bool(r["correct_old"])
        if c in COND:
            if f:
                tail[c][repr(b[len(g):].decode("latin-1"))] += 1
            elif len(b) < len(g):
                short_wrong[c] += 1


# 3. means and bootstrap
def mean_of(cond_flags, items, group):
    per = collections.defaultdict(list)
    for i in items:
        per[task[i]].append(cond_flags[i])
    return sum(sum(per[t]) / len(per[t]) for t in group) / len(group)


per_task_ids = {t: [i for i in ids if task[i] == t] for t in TASKS}
rng = random.Random(7)
DRAWS = 10000
samples = [[rng.choice(per_task_ids[t]) for t in TASKS for _ in per_task_ids[t]] for _ in range(DRAWS)]


def ci(fn):
    v = sorted(fn(s) for s in samples)
    return [round(v[int(0.025 * DRAWS)], 4), round(v[int(0.975 * DRAWS) - 1], 4)]


means = {}
for c in COND:
    means[c] = {}
    for gname, group in (("12", TASKS), ("word", WORD)):
        means[c][gname] = {"mean": round(mean_of(flag[c], ids, group), 4),
                           "ci": ci(lambda s, c=c, group=group: mean_of(flag[c], s, group))}
per_task = {c: {t: sum(flag[c][i] for i in per_task_ids[t]) for t in TASKS} for c in COND}
stored = met["results"]["accuracy"]
equal_stored = {c: abs(means[c]["12"]["mean"] - stored["all"][c]["mean"]["mean"]) < 1e-4
                and abs(means[c]["word"]["mean"] - stored["word"][c]["mean"]["mean"]) < 1e-4 for c in COND}
DIFFS = {"all-O": ("all", "O"), "all-S": ("all", "S"), "all-S_scaled": ("all", "S_scaled"), "all-other": ("all", "other"),
         "S_scaled-O": ("S_scaled", "O"), "other-O": ("other", "O")}
diffs = {}
for name, (a, b) in DIFFS.items():
    diffs[name] = {}
    for gname, group in (("12", TASKS), ("word", WORD)):
        fn = lambda s, a=a, b=b, group=group: mean_of(flag[a], s, group) - mean_of(flag[b], s, group)
        diffs[name][gname] = {"mean": round(fn(ids), 4), "ci": ci(fn)}
fixed_broken = {c: {"fixed": sum(flag[c][i] and not flag["O"][i] for i in ids),
                    "broken": sum(flag["O"][i] and not flag[c][i] for i in ids)} for c in COND if c != "O"}
tokens_differ = {c: sum(by[i][c]["tokens"] != by[i]["O"]["tokens"] for i in ids) for c in ("all", "S", "S_scaled", "other")}
# contains_word S_scaled per-task difference and its interval (reading 2)
cw = per_task_ids["contains_word"]
rng2 = random.Random(8)
cw_d = sorted(sum(flag["S_scaled"][j] - flag["O"][j] for j in [rng2.choice(cw) for _ in cw]) / len(cw) for _ in range(DRAWS))
yes_cw = {c: sum(by[i][c]["generated"].split('"')[0].strip() == "Yes" for i in cw) for c in ("O", "all", "S_scaled", "other")}


# 4. follows
def lev(a, b):
    prev = list(range(len(b) + 1))
    for x, ca in enumerate(a, 1):
        cur = [x]
        for y, cb in enumerate(b, 1):
            cur.append(min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_of(r):
    return r["generated"].split('"')[0].strip()


def words(s):
    return set(re.findall(r"[a-z]+", s.lower()))


others = met["items"]["others"]


def follow(c, measure):
    cnt = collections.Counter()
    by_t = collections.defaultdict(collections.Counter)
    for i in ids:
        own, oth = pub[i]["gold"].strip(), others[i]["gold"].strip()
        t = text_of(by[i][c])
        if measure == "difflib":
            a, b = difflib.SequenceMatcher(None, t, oth).ratio(), difflib.SequenceMatcher(None, t, own).ratio()
        elif measure == "exact":
            a, b = float(t == oth), float(t == own)
        elif measure == "levenshtein_nospace":
            n = lambda s: s.replace(" ", "").lower()    # noqa: E731
            a, b = -lev(n(t), n(oth)), -lev(n(t), n(own))
        elif measure == "unit_words":
            # words of the text found in one item's unit (word or sentence) and not in the other's; Yes/No tasks by answer
            if task[i] in ("contains_char", "contains_word"):
                a, b = float(t == oth), float(t == own)
            else:
                uo, uw = words(pub[others[i]["id"]]["word_or_sentence"]), words(pub[i]["word_or_sentence"])
                tw = words(t) if task[i] not in ("spell", "spell_inverse") else {t.replace(" ", "").lower()}
                if task[i] in ("spell", "spell_inverse", "del_char", "ins_char", "sub_char", "swap_char"):
                    a, b = -lev(t.replace(" ", "").lower(), pub[others[i]["id"]]["word_or_sentence"].strip().lower()), \
                           -lev(t.replace(" ", "").lower(), pub[i]["word_or_sentence"].strip().lower())
                else:
                    a, b = len(tw & (uo - uw)), len(tw & (uw - uo))
        k = "other" if a > b else "own" if b > a else "tie"
        cnt[k] += 1
        by_t[task[i]][k] += 1
    return {"total": dict(cnt), "by_task_other": {t: by_t[t]["other"] for t in TASKS}}


MEAS = ["difflib", "exact", "levenshtein_nospace", "unit_words"]
follows = {c: {m: follow(c, m) for m in MEAS} for c in ("O", "S", "S_scaled", "all", "other")}
yn = ("contains_char", "contains_word")
follows_non_yes_no = {c: {m: sum(v for t, v in follows[c][m]["by_task_other"].items() if t not in yn) for m in MEAS}
                      for c in follows}
other_yes = {}
for t in yn:
    s = per_task_ids[t]
    other_yes[t] = {c: {"other_gold_yes": sum(text_of(by[i][c]) == "Yes" for i in s if others[i]["gold"] == "Yes"),
                        "other_gold_no": sum(text_of(by[i][c]) == "Yes" for i in s if others[i]["gold"] == "No")}
                    for c in ("O", "all", "S_scaled", "other")}


# 5. the other items
def last_line(i):
    return pub[i]["context"].split("\n")[-1]


def quoted(i):
    return re.findall(r'" ([^"]*?) "', last_line(i))


oth_check = collections.Counter()
share_target = []
for i in ids:
    j = others[i]["id"]
    assert j in pub and pub[j]["task"] == task[i] and pub[j]["gold"] == others[i]["gold"]
    oth_check["in_sample"] += j in by
    oth_check["same_unit"] += pub[j]["word_or_sentence"] == pub[i]["word_or_sentence"]
    if task[i] in yn:
        oth_check["yes_no_same_gold"] += pub[j]["gold"] == pub[i]["gold"]
    if task[i] in WORD and task[i] != "contains_word" or task[i] == "contains_word":
        qi, qj = quoted(i), quoted(j)
        # the quoted operands other than the sentence: the target word(s)
        ti = set(x.strip().lower() for x in qi if x.strip() != pub[i]["word_or_sentence"].strip())
        tj = set(x.strip().lower() for x in qj if x.strip() != pub[j]["word_or_sentence"].strip())
        if ti & tj:
            share_target.append([i, j, sorted(ti & tj)])
        ws = words(pub[i]["word_or_sentence"]) & words(pub[j]["word_or_sentence"])
        oth_check["word_task_sentences_share_a_word"] += bool(ws)
    else:
        oth_check["char_task_same_letter_operand"] += quoted(i)[:1] == quoted(j)[:1]

# 6. the size match, from per-step records
first = {c: [] for c in ("S", "S_scaled", "other")}
first_sum = {c: [] for c in ("S", "S_scaled", "other")}
ratio_own, k_all = [], []
late_steps = {c: [] for c in ("S_scaled",)}
for i in ids:
    fa = by[i]["all"]["steps"][0]["landed"]
    for c in first:
        lc = by[i][c]["steps"][0]["landed"]
        first[c] += [lc[L] / fa[L] for L in range(len(fa)) if fa[L] > 0]
        first_sum[c].append(sum(lc) / sum(fa))
    for st in by[i]["S_scaled"]["steps"]:
        ratio_own += [x for x in st["ratio"] if x is not None]
        k_all.append(st["k"])
    # landed size summed over layers and steps, S_scaled against the F join (texts can differ after the first step)
    late_steps["S_scaled"].append(sum(sum(s["landed"]) for s in by[i]["S_scaled"]["steps"]) /
                                  sum(sum(s["landed"]) for s in by[i]["all"]["steps"]))


def pct(v, qs=(5, 50, 95)):
    v = sorted(v)
    return {str(q): round(v[min(len(v) - 1, int(q / 100 * len(v)))], 4) for q in qs}


size = {"first_step_per_layer_over_F": {c: pct(v) for c, v in first.items()},
        "first_step_sum_over_layers_over_F": {c: pct(v) for c, v in first_sum.items()},
        "S_scaled_first_step_share_layers_above_F": round(sum(x > 1 for x in first["S_scaled"]) / len(first["S_scaled"]), 4),
        "S_scaled_ratio_in_own_forward": pct(ratio_own, (0, 5, 50, 95, 100)),
        "n_layer_steps": len(ratio_own),
        "S_scaled_over_all_summed_over_steps_and_layers": pct(late_steps["S_scaled"]),
        "k_max_seen": round(max(max(k) for k in k_all), 3)}

# the F join on its own item: whose text it equals where O's and F's texts differ (the measure of pair_1's readout (a))
same_item = collections.Counter()
for i in ids:
    o, f, j = text_of(by[i]["O"]), text_of(by[i]["F"]), text_of(by[i]["all"])
    if o != f:
        same_item["n"] += 1
        same_item["equals_O" if j == o else "equals_F" if j == f else "neither"] += 1
        if task[i] not in yn:
            same_item["non_yes_no_n"] += 1
            same_item["non_yes_no_equals_O" if j == o else "non_yes_no_equals_F" if j == f else "non_yes_no_neither"] += 1

# the note under join_3: (a) items both O and F miss; (b) the F join's text against F's own
both_wrong = [i for i in ids if not flag["O"][i] and not flag["F"][i]]
note_a = {"n": len(both_wrong), **{c: sum(flag[c][i] for i in both_wrong) for c in ("all", "S", "S_scaled", "other", "O+P0")},
          "all_right_contains_char_yes": sum(flag["all"][i] for i in both_wrong if task[i] == "contains_char"),
          "all_right_cc_short_words": sum(flag["all"][i] for i in both_wrong if task[i] == "contains_char"
                                          and len(pub[i]["word_or_sentence"].strip()) <= 3),
          "O+P0_says_yes_contains_char": sum(text_of(by[i]["O+P0"]) == "Yes" for i in per_task_ids["contains_char"])}
fr = [i for i in ids if flag["F"][i]]
fw = [i for i in ids if not flag["F"][i]]
gen = lambda i, c: by[i][c]["generated"].split('"')[0].strip()    # noqa: E731
note_b = {"F_right": len(fr), "join_same_text_as_F": sum(gen(i, "all") == gen(i, "F") for i in fr),
          "join_right_where_F_right": sum(flag["all"][i] for i in fr),
          "F_wrong": len(fw), "join_same_wrong_text_as_F": sum(gen(i, "all") == gen(i, "F") for i in fw),
          "of_these_also_O_text": sum(gen(i, "all") == gen(i, "F") == gen(i, "O") for i in fw),
          "join_O_text_not_F": sum(gen(i, "all") == gen(i, "O") != gen(i, "F") for i in fw),
          "join_right_where_F_wrong": sum(flag["all"][i] for i in fw)}

# the strict rule also tests format: the text before the first quote, stripped, against the stripped gold
lenient = {c: {i: text_of(by[i][c]) == pub[i]["gold"].strip() for i in ids} for c in COND}
lenient_out = {c: {"right": sum(lenient[c].values()), "strict_right": sum(flag[c].values()),
                   "mean_12": round(mean_of(lenient[c], ids, TASKS), 4),
                   "tasks_that_differ": {t: [sum(flag[c][i] for i in per_task_ids[t]), sum(lenient[c][i] for i in per_task_ids[t])]
                                         for t in TASKS if any(flag[c][i] != lenient[c][i] for i in per_task_ids[t])}} for c in COND}
no_space = [i for i in per_task_ids["spell_inverse"] if not flag["S_scaled"][i] and lenient["S_scaled"][i]]
lenient_out["S_scaled_spell_inverse_right_word_wrong_format"] = {"n": len(no_space),
                                                                 "examples": [[pub[i]["gold"], by[i]["S_scaled"]["generated"]] for i in no_space[:4]]}

result = {"lenient_text_before_quote": lenient_out, "note_a": note_a, "note_b": note_b, "F_join_text_where_O_and_F_differ": dict(same_item), "rescore_strict_flags_differ": dict(diff), "rescore_old_flags_differ": dict(diff_old),
          "right_text_tail_after_gold_and_quote": {c: dict(tail[c].most_common(6)) for c in COND},
          "wrong_and_shorter_than_gold_plus_quote": dict(short_wrong),
          "means": means, "means_equal_metrics_json": equal_stored, "per_task_right_of_40": per_task,
          "differences": diffs, "fixed_broken_vs_O": fixed_broken, "tokens_differ_from_O": tokens_differ,
          "contains_word_S_scaled_minus_O": {"mean": round(sum(flag["S_scaled"][j] - flag["O"][j] for j in cw) / 40, 4),
                                             "ci": [round(cw_d[int(0.025 * DRAWS)], 4), round(cw_d[int(0.975 * DRAWS) - 1], 4)]},
          "contains_word_says_yes": yes_cw,
          "follows": follows, "follows_other_on_the_ten_non_yes_no_tasks": follows_non_yes_no, "yes_no_answers_by_other_gold": other_yes,
          "other_items": dict(oth_check), "other_items_sharing_target_word": {"n": len(share_target), "examples": share_target[:8]},
          "size_match": size}
json.dump(result, open(out_path, "w"), indent=1)
print(json.dumps({k: result[k] for k in ("rescore_strict_flags_differ", "rescore_old_flags_differ", "means_equal_metrics_json",
                                         "follows_other_on_the_ten_non_yes_no_tasks", "other_items", "size_match")}, indent=1))
