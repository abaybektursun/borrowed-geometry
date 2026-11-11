"""Audit of pair_1 from the stored rows (no model run).

python3 -I audit_pair1.py <pair_1 decodes.jsonl> <pair_1 metrics.json> <jeopardy_items_5shot.jsonl> <published.jsonl>
                          <rulings.json or -> <out.json> [<candidates_out.json>]

Questions: the answer is re-extracted from `generated` (latin-1 bytes -> UTF-8, text before the first double quote; closed when a
double quote was written) and scored by an own implementation of SQuAD's normalization (str.translate, not the job's code), and by a
second variant that also folds accents and removes Unicode punctuation. Every table number of the entry with an own bootstrap
(10,000 draws, seed 11). Whose answer the join takes, and the same count restricted to items where both parents are wrong and differ.
S - O by category under both flags. Overlap of each item's gold with its own shots. CUTE strict re-scored from text and gold.
`rulings.json` (optional): the auditor's item-by-item rulings on answers scored wrong that are right in substance.
"""
import collections
import difflib
import json
import random
import re
import sys
import unicodedata

dec_path, met_path, q_path, pub_path, rulings_path, out_path = sys.argv[1:7]
cand_path = sys.argv[7] if len(sys.argv) > 7 else None
rows = [json.loads(x) for x in open(dec_path, encoding="utf-8") if x.strip()]
met = json.load(open(met_path))["steps"]["results"]
items = {x["id"]: x for x in (json.loads(y) for y in open(q_path, encoding="utf-8") if y.strip())}
pub = {x["id"]: x for x in (json.loads(y) for y in open(pub_path, encoding="utf-8") if y.strip())}
assert len(rows) == 3200 and len(items) == 400
PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
TABLE = str.maketrans("", "", PUNCT)


def squad(s):
    s = s.lower().translate(TABLE)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_unicode(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch) and not unicodedata.category(ch).startswith("P"))
    return squad(s)


def answer(gen):
    b = gen.encode("latin-1")
    return b.decode("utf-8", "replace").split('"', 1)[0], b'"' in b


Q = collections.defaultdict(dict)
C = collections.defaultdict(dict)
for r in rows:
    (Q if r["task"] == "jeopardy" else C)[r["id"]][r["condition"]] = r
ids = sorted(Q)
assert len(ids) == 400 and len(C) == 240
CONDS = ["O", "F", "all", "S"]
gold = {i: items[i]["gold"] for i in ids}
norm, strict, uni, ans = {}, {}, {}, {}
flag_diff = collections.Counter()
for c in CONDS + ["O_plain"]:
    norm[c], strict[c], uni[c], ans[c] = {}, {}, {}, {}
    for i in ids:
        r = Q[i][c]
        a, closed = answer(r["generated"])
        ans[c][i] = a
        norm[c][i] = closed and squad(a) == squad(gold[i])
        strict[c][i] = closed and a == gold[i]
        uni[c][i] = closed and squad_unicode(a) == squad_unicode(gold[i])
        flag_diff[c + ":normalized"] += norm[c][i] != bool(r["normalized"])
        flag_diff[c + ":strict"] += strict[c][i] != bool(r["strict"])
        flag_diff[c + ":answer_text"] += a != r["answer"]

rng = random.Random(11)
DRAWS = 10000
qsamp = [[rng.choice(ids) for _ in ids] for _ in range(DRAWS)]


def ci(fn, samples):
    v = sorted(fn(s) for s in samples)
    return [round(v[int(0.025 * DRAWS)], 4), round(v[int(0.975 * DRAWS) - 1], 4)]


def acc(f, s):
    return sum(f[i] for i in s) / len(s)


questions = {}
for name, f in (("normalized", norm), ("strict", strict), ("unicode_variant", uni)):
    questions[name] = {c: {"mean": round(acc(f[c], ids), 4), "ci": ci(lambda s, c=c: acc(f[c], s), qsamp)} for c in CONDS}
    questions[name]["differences"] = {
        f"{a}-{b}": {"mean": round(acc(f[a], ids) - acc(f[b], ids), 4), "ci": ci(lambda s, a=a, b=b: acc(f[a], s) - acc(f[b], s), qsamp)}
        for a, b in (("O", "F"), ("all", "F"), ("all", "O"), ("S", "O"), ("S", "F"))}
    questions[name]["fixed_broken_vs_O"] = {c: [sum(f[c][i] and not f["O"][i] for i in ids), sum(f["O"][i] and not f[c][i] for i in ids)]
                                            for c in ("F", "all", "S")}
stored_q = met["pair"]["questions"]["accuracy"]
questions["normalized_equal_metrics"] = {c: abs(questions["normalized"][c]["mean"] - stored_q[c]["mean"]["mean"]) < 1e-9 for c in CONDS}

# whose answer the join takes
n = {c: {i: squad(ans[c][i]) for i in ids} for c in CONDS}
follow = collections.Counter()
follow_wrong = collections.Counter()
follow_by_right = collections.defaultdict(collections.Counter)
for i in ids:
    o, f, j = n["O"][i], n["F"][i], n["all"][i]
    follow["both" if j == o == f else "O_only" if j == o else "F_only" if j == f else "neither"] += 1
    if o != f:
        k = "O" if j == o else "F" if j == f else "neither"
        follow["differ:" + k] += 1
        pat = ("O_right" if norm["O"][i] else "O_wrong") + "," + ("F_right" if norm["F"][i] else "F_wrong")
        follow_by_right[pat][k] += 1
        follow_by_right[pat]["n"] += 1
        if not norm["O"][i] and not norm["F"][i]:
            follow_wrong[k] += 1
# a sign test on the both-wrong items: follows O against follows F
kO, kF = follow_wrong["O"], follow_wrong["F"]
from math import comb
m_ = kO + kF
p_two = min(1.0, 2 * sum(comb(m_, x) for x in range(0, min(kO, kF) + 1)) / 2 ** m_) if m_ else None
# the same counts for the no-skill join
followS = collections.Counter()
for i in ids:
    o, f, s = n["O"][i], n["F"][i], n["S"][i]
    if o != f:
        followS["O" if s == o else "F" if s == f else "neither"] += 1

# S - O by category
cats = sorted({items[i]["stratum"] for i in ids})
by_cat = {}
for cat in cats:
    s_ = [i for i in ids if items[i]["stratum"] == cat]
    by_cat[cat] = {"n": len(s_), **{f"{fl}:{c}": sum(f[c][i] for i in s_) for fl, f in (("norm", norm), ("strict", strict))
                                     for c in CONDS}}

# shots overlap: the item's gold inside its own prompt (shots or question)
ov = collections.Counter()
ov_ids = collections.defaultdict(list)
for i in ids:
    ctx = items[i]["context"]
    blocks = ctx.split("\n\n")
    assert len(blocks) == 6, i
    shot_answers = [re.search(r'Answer: "(.*)"$', b).group(1) for b in blocks[:5]]
    g = squad(gold[i])
    if any(squad(a) == g for a in shot_answers):
        ov["shot_answer_equals_gold"] += 1
        ov_ids["shot_answer_equals_gold"].append(i)
    if g and any(re.search(r"\b" + re.escape(g) + r"\b", squad(b)) for b in blocks[:5]):
        ov["gold_words_inside_a_shot"] += 1
        ov_ids["gold_words_inside_a_shot"].append(i)
    if g and re.search(r"\b" + re.escape(g) + r"\b", squad(blocks[5])):
        ov["gold_inside_own_question"] += 1
        ov_ids["gold_inside_own_question"].append(i)
    if any(set(g.split()) & set(squad(a).split()) - {"of", "and", "in"} for a in shot_answers):
        ov["shot_answer_shares_a_word_with_gold"] += 1

# CUTE strict re-scored
cute = collections.defaultdict(dict)
cdiff = collections.Counter()
for i, cs in C.items():
    g = pub[i]["gold"]
    gg = (g + (' "' if g.startswith(" ") else '"')).encode("utf-8")
    for c in CONDS + ["O_plain"]:
        f = cs[c]["generated"].encode("latin-1")[:len(gg)] == gg
        cute[c][i] = f
        cdiff[c] += f != bool(cs[c]["correct"])
ctasks = sorted({pub[i]["task"] for i in C})
cword = [t for t in ctasks if t.endswith("_word")]
cids = {t: [i for i in C if pub[i]["task"] == t] for t in ctasks}
assert all(len(v) == 20 for v in cids.values())
csamp = [[(t, rng.choice(cids[t])) for t in ctasks for _ in cids[t]] for _ in range(DRAWS)]


def cmean(c, s, group):
    per = collections.defaultdict(list)
    for t, i in s:
        per[t].append(cute[c][i])
    return sum(sum(per[t]) / len(per[t]) for t in group) / len(group)


cfull = [(t, i) for t in ctasks for i in cids[t]]
cute_out = {c: {g: {"mean": round(cmean(c, cfull, grp), 4), "ci": ci(lambda s, c=c, grp=grp: cmean(c, s, grp), csamp)}
                for g, grp in (("12", ctasks), ("word", cword))} for c in CONDS}
cute_out["per_task_right_of_20"] = {c: {t: sum(cute[c][i] for i in cids[t]) for t in ctasks} for c in CONDS}
cute_out["diffs"] = {f"{a}-{b}": {"mean": round(cmean(a, cfull, ctasks) - cmean(b, cfull, ctasks), 4),
                                  "ci": ci(lambda s, a=a, b=b: cmean(a, s, ctasks) - cmean(b, s, ctasks), csamp)}
                     for a, b in (("all", "O"), ("all", "F"), ("S", "O"))}
cute_out["word_all_minus_O"] = {"mean": round(cmean("all", cfull, cword) - cmean("O", cfull, cword), 4),
                                "ci": ci(lambda s: cmean("all", s, cword) - cmean("O", s, cword), csamp)}
cute_out["fixed_broken_vs_O"] = {c: [sum(cute[c][i] and not cute["O"][i] for i in C), sum(cute["O"][i] and not cute[c][i] for i in C)]
                                 for c in ("all", "S", "F")}
cute_same = collections.Counter()
for i, cs in C.items():
    o, f, j = (cs[c]["generated"].split('"')[0].strip() for c in ("O", "F", "all"))
    if o != f:
        cute_same["n"] += 1
        cute_same["equals_O" if j == o else "equals_F" if j == f else "neither"] += 1
cute_out["F_join_text_where_O_and_F_differ"] = dict(cute_same)
two_set = {c: round((cmean(c, cfull, ctasks) + acc(norm[c], ids)) / 2, 4) for c in CONDS}
better_parent = round((max(cmean("O", cfull, ctasks), cmean("F", cfull, ctasks)) + max(acc(norm["O"], ids), acc(norm["F"], ids))) / 2, 4)
# the same with the auditor's lenient question scoring (see rulings)
rulings = json.load(open(rulings_path)) if rulings_path != "-" else None
lenient = None
if rulings:
    lenient = {}
    for c in ("O", "F", "all", "S"):
        extra = {r["id"] for r in rulings["right_in_substance"] if r["condition"] == c}
        assert all(not norm[c][i] for i in extra), c
        lenient[c] = {i: norm[c][i] or i in extra for i in ids}
    lenient_out = {c: {"right": sum(lenient[c].values()), "added": sum(lenient[c][i] and not norm[c][i] for i in ids)} for c in lenient}
    lenient_out["differences"] = {f"{a}-{b}": {"mean": round(acc(lenient[a], ids) - acc(lenient[b], ids), 4),
                                               "ci": ci(lambda s, a=a, b=b: acc(lenient[a], s) - acc(lenient[b], s), qsamp)}
                                  for a, b in (("O", "F"), ("all", "O"), ("all", "F"), ("S", "O"))}
    lenient = lenient_out

# candidates for the manual read: wrong under normalized match but sharing a word with the gold or close in spelling
cands = []
for i in ids:
    g = squad(gold[i])
    gt = set(g.split())
    for c in ("O", "F", "all", "S"):
        if norm[c][i]:
            continue
        a = squad(ans[c][i])
        at = set(a.split())
        if a and (gt & at or difflib.SequenceMatcher(None, a, g).ratio() >= 0.75):
            cands.append({"id": i, "condition": c, "gold": gold[i], "answer": ans[c][i], "question": items[i]["context"].split("\n\n")[-1]})
if cand_path:
    json.dump(cands, open(cand_path, "w"), indent=0)
sample40 = random.Random(40).sample(ids, 40)
result = {"flag_differences": dict(flag_diff), "questions": questions,
          "join_answer_follows": dict(follow), "where_parents_differ_by_right_wrong": {k: dict(v) for k, v in follow_by_right.items()},
          "both_parents_wrong_and_differ": {**dict(follow_wrong), "sign_test_two_sided_p_O_vs_F": p_two},
          "S_join_where_parents_differ": dict(followS), "by_category": by_cat, "shots_overlap": dict(ov),
          "shots_overlap_ids": {k: v[:10] for k, v in ov_ids.items()},
          "cute_flag_differences": dict(cdiff), "cute": cute_out, "two_set_mean": two_set, "better_parent_two_set_mean": better_parent,
          "lenient_questions": lenient, "n_candidates_for_manual_read": collections.Counter(x["condition"] for x in cands),
          "random_40_for_full_read": [{"id": i, "gold": gold[i], **{c: ans[c][i] for c in ("O", "F", "all")}} for i in sorted(sample40)]}
json.dump(result, open(out_path, "w"), indent=1)
print(json.dumps({k: result[k] for k in ("flag_differences", "join_answer_follows", "both_parents_wrong_and_differ",
                                         "where_parents_differ_by_right_wrong", "shots_overlap", "cute_flag_differences",
                                         "two_set_mean", "better_parent_two_set_mean", "lenient_questions")}, indent=1))
