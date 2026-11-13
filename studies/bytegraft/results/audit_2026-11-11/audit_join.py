"""Audit of join_1 and join_2 from their stored decodes (no model). Re-scores every decode that banks its text with the job's rule
(`bytegraft_join.Join.decode`: correct = generated[:len(gold)] == gold, bytes; F as `bytegraft_score.decode`: generated == gold),
recomputes the tables with an independent bootstrap, checks the item sets, and prints samples.

Data (S3 reads, copied to DATA): results/bytegraft/join/join_{1,2}/out/{decodes.jsonl,metrics.json}; bank/smoke_7/season_1/
{dev,published}.jsonl; explore/explore_pre_3/out/F_dev/items.parquet (F on dev, join_1's F column); heads/heads_1/out/metrics.json;
bench/bench_1/wires/match_contains_o.npz.
    python audit_join.py <DATA> <out.json>
"""
import collections
import json
import re
import sys

import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
WORD = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
DRAWS, SEED = 10000, 7
rng = np.random.default_rng(SEED)


def load(p):
    return [json.loads(x) for x in open(p)]


dev = {x["id"]: x for x in load(f"{DATA}/bank/dev.jsonl")}
pub = {x["id"]: x for x in load(f"{DATA}/bank/published.jsonl")}
heads = json.load(open(f"{DATA}/heads/heads_1/out/metrics.json"))["steps"]
out = {}


def boot(flags_by_cond, items, conds, tasks):
    """Per task resample items with replacement (one draw shared by all conditions), mean over `tasks`; 95% percentile interval."""
    idx = {t: np.array([k for k, x in enumerate(items) if x["task"] == t]) for t in tasks}
    draws = {t: rng.integers(0, len(v), (DRAWS, len(v))) for t, v in idx.items()}
    res = {}
    for c in conds:
        v = np.asarray(flags_by_cond[c], dtype=float)
        per = np.stack([v[idx[t]][draws[t]].mean(1) for t in tasks])
        res[c] = {"mean": float(np.mean([v[idx[t]].mean() for t in tasks])), "lo": float(np.percentile(per.mean(0), 2.5)),
                  "hi": float(np.percentile(per.mean(0), 97.5))}
    return res, idx, draws


def diff_ci(a, b, idx, draws, tasks):
    v = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    per = np.stack([v[idx[t]][draws[t]].mean(1) for t in tasks]).mean(0)
    return {"mean": float(np.mean([v[idx[t]].mean() for t in tasks])), "lo": float(np.percentile(per, 2.5)), "hi": float(np.percentile(per, 97.5))}


def noop(x):
    """The gold equals the source unit (an edit that changes nothing: a copy of the input is right)."""
    return x["gold"].strip(" ") == x["word_or_sentence"] and x["task"] not in ("spell", "spell_inverse", "contains_char", "contains_word")


def gold_in_shots(x):
    """The item's own question is among the few-shot lines, or (for tasks other than Yes/No) its whole answer is a few-shot answer."""
    lines = x["context"].split("\n")
    q = lines[-1]
    closing = ' "' if x["gold"].startswith(" ") else '"'
    return any(l.startswith(q) for l in lines[:-1]) or (x["gold"] not in ("Yes", "No") and any(f'Answer: "{x["gold"]}{closing}' in l for l in lines[:-1]))


def audit(run, items_src, f_rows):
    rows = load(f"{DATA}/join/{run}/out/decodes.jsonl")
    met = json.load(open(f"{DATA}/join/{run}/out/metrics.json"))["steps"]
    ids = met["items"]["ids"]
    items = [items_src[i] for i in ids]
    by = collections.defaultdict(dict)
    for r in rows:
        assert r["id"] not in by[r["condition"]], (run, r["condition"], r["id"])
        by[r["condition"]][r["id"]] = r
    rec = {"n_rows": len(rows), "conditions": {c: len(v) for c, v in by.items()}, "n_items": len(ids),
           "by_task": dict(collections.Counter(x["task"] for x in items)), "duplicate_ids": len(ids) - len(set(ids))}
    # re-score
    flags, rescore = {}, {}
    for c, d in by.items():
        assert set(d) == set(ids), (run, c)
        stored = [bool(d[i]["correct"]) for i in ids]
        flags[c] = stored
        if "generated" in d[ids[0]]:
            mine = []
            for i in ids:
                g, gold = d[i]["generated"].encode("latin-1"), items_src[i]["gold"].encode("utf-8")
                mine.append(g == gold if c == "F" else g[:len(gold)] == gold)
            rescore[c] = {"n": len(ids), "differ": [i for i, a, b in zip(ids, mine, stored) if a != b],
                          "exact_length_correct": sum(m and len(d[i]["generated"].encode("latin-1")) == len(items_src[i]["gold"].encode()) for i, m in zip(ids, mine)),
                          "correct_with_extra_bytes": sum(m and len(d[i]["generated"].encode("latin-1")) > len(items_src[i]["gold"].encode()) for i, m in zip(ids, mine))}
        else:
            rescore[c] = "no generated text banked; flag only"
    if f_rows is not None:            # join_1: F's column from its stored dev rows
        fr = {r["id"]: r for r in f_rows.to_dict("records")}
        mine = [bytes(fr[i]["generated"]) == items_src[i]["gold"].encode() for i in ids]
        flags["F"] = [bool(fr[i]["correct"]) for i in ids]
        rescore["F"] = {"n": len(ids), "differ": [i for i, a, b in zip(ids, mine, flags["F"]) if a != b],
                        "source": "explore_pre_3 F_dev items.parquet"}
        by["F"] = {i: {"generated": bytes(fr[i]["generated"]).decode("latin-1"), "correct": fr[i]["correct"]} for i in ids}
    rec["rescore"] = rescore
    tasks = sorted(set(x["task"] for x in items))
    words = [t for t in tasks if t in WORD]
    conds = list(flags)
    acc_all, idx, draws = boot(flags, items, conds, tasks)
    acc_word, idxw, drawsw = boot(flags, items, conds, words)
    rec["accuracy_12"] = acc_all
    rec["accuracy_word"] = acc_word
    rec["per_task"] = {c: {t: round(float(np.mean([flags[c][k] for k in idx[t]])), 3) for t in tasks} for c in conds}
    rec["stored_means"] = {g: {c: met["summary"]["means"][g][c]["mean"] for c in met["summary"]["means"][g]} for g in ("all", "word")}
    rec["differences"] = {"all_minus_O_12": diff_ci(flags["all"], flags["O"], idx, draws, tasks),
                          "all_minus_O_word": diff_ci(flags["all"], flags["O"], idxw, drawsw, words),
                          "all_minus_S_12": diff_ci(flags["all"], flags["S"], idx, draws, tasks),
                          "all_minus_S_word": diff_ci(flags["all"], flags["S"], idxw, drawsw, words)}
    if "assembled" in flags:
        rec["differences"]["assembled_minus_all_12"] = diff_ci(flags["assembled"], flags["all"], idx, draws, tasks)
    rec["paired"] = {f"{c}_vs_{b}": {"fixed": sum(x and not y for x, y in zip(flags[c], flags[b])),
                                    "broken": sum(y and not x for x, y in zip(flags[c], flags[b]))}
                     for b in ("O", "O+P0") for c in conds if c not in ("O", "O_plain", "O+P0", "F")}
    rec["o_step_equals_plain"] = flags["O"] == flags["O_plain"]
    rec["tokens_differ_from_O"] = {c: sum(by[c][i]["tokens"] != by["O"][i]["tokens"] for i in ids) for c in by if "tokens" in by[c][ids[0]] and c != "O"}
    # items: exclusions
    fit = set(heads["items"]["part1"]["F"]["fit"]) | set(heads["items"]["part1"]["S+P0"]["fit"])
    fit_units = {dev[i]["word_or_sentence"] for i in fit}
    p2 = {r["id"] for r in load(f"{DATA}/heads/heads_1/out/part2_items.jsonl")}
    rec["items_check"] = {"share_heads_fit_unit": sum(x["word_or_sentence"] in fit_units for x in items),
                          "heads_fit_ids_in_sample": len(fit & set(ids)), "heads_part2_ids_in_sample": len(p2 & set(ids)),
                          "heads_part2_units_in_sample": sum(x["word_or_sentence"] in {dev[i]["word_or_sentence"] for i in p2} for x in items),
                          "noop_items": {t: sum(noop(x) for x in items if x["task"] == t) for t in tasks},
                          "gold_in_fewshot_lines": [x["id"] for x in items if gold_in_shots(x)],
                          "yes_share": {t: float(np.mean([x["gold"] == "Yes" for x in items if x["task"] == t])) for t in ("contains_char", "contains_word")}}
    # no-op items: what each condition scores on them
    nk = [k for k, x in enumerate(items) if noop(x)]
    rec["items_check"]["accuracy_on_noop_items"] = {c: (round(float(np.mean([flags[c][k] for k in nk])), 3) if nk else None) for c in conds}
    # Yes/No answers per condition on contains tasks
    yn = {}
    for t in ("contains_char", "contains_word"):
        ks = [i for i in ids if items_src[i]["task"] == t]
        yn[t] = {c: dict(collections.Counter(by[c][i]["generated"][:3].rstrip('"\n') for i in ks)) for c in by if "generated" in by[c][ks[0]]}
    rec["yes_no_answers"] = yn
    # samples
    samp = {}
    for c in [c for c in by if "generated" in by[c][ids[0]]]:
        right = [i for i in ids if by[c][i]["correct"]]
        wrong = [i for i in ids if not by[c][i]["correct"]]
        pick = lambda v: [v[k] for k in np.random.default_rng(1).choice(len(v), min(5, len(v)), replace=False)] if v else []    # noqa: E731
        samp[c] = {"right": [{"id": i, "prompt": items_src[i]["context"].split("\n")[-1], "gold": items_src[i]["gold"],
                              "generated": by[c][i]["generated"]} for i in pick(right)],
                   "wrong": [{"id": i, "prompt": items_src[i]["context"].split("\n")[-1], "gold": items_src[i]["gold"],
                              "generated": by[c][i]["generated"]} for i in pick(wrong)]}
    rec["samples"] = samp
    return rec, items, flags, by


out["join_1"], items1, flags1, by1 = audit("join_1", dev, pd.read_parquet(f"{DATA}/rows/F_dev.parquet"))
out["join_2"], items2, flags2, by2 = audit("join_2", pub, None)

# join_2 specifics
z = np.load(f"{DATA}/bench_wires/match_contains_o.npz")
test_ids, fit_words = set(z["test_ids"].tolist()), set(z["read_fit_words"].tolist())
dev_units = {x["word_or_sentence"] for x in dev.values()}
ids2 = [x["id"] for x in items2]
units2 = [x["word_or_sentence"] for x in items2]


sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0] if "/" in sys.argv[0] else ".")
from audit_common import stem     # noqa: E402

q5_units = {pub[i]["word_or_sentence"] for i in test_ids}
stems = {k: {stem(u) for u in v if " " not in u} for k, v in (("dev", dev_units), ("q5_test", q5_units), ("q5_fit", fit_words))}
chk = {"in_dev_units": sum(u in dev_units for u in units2), "q5_test_items": len(test_ids & set(ids2)),
       "q5_test_units": sum(u in q5_units for u in units2), "q5_read_fit_words": sum(u in fit_words for u in units2),
       "stem_hits": {k: sum(" " not in u and stem(u) in v for u in units2) for k, v in stems.items()}}
# items decoded before by stored rows
fpub = pd.read_parquet(f"{DATA}/rows/F_pub_bases.parquet")
opub = pd.read_parquet(f"{DATA}/rows/otransfer_O.parquet")
chk["decoded_before_by_F_stored_rows"] = len(set(fpub.id) & set(ids2))
chk["decoded_before_by_O_stored_rows"] = len(set(opub.id) & set(ids2))
chk["decoded_before_either"] = len((set(fpub.id) | set(opub.id)) & set(ids2))
# word lengths of the character tasks
CHAR = ["contains_char", "del_char", "ins_char", "spell", "spell_inverse", "sub_char", "swap_char"]
lens = collections.Counter("1-3" if len(x["word_or_sentence"]) <= 3 else "4+" for x in items2 if x["task"] in CHAR)
chk["char_task_word_lengths"] = dict(lens)
chk["char_units_distinct"] = len({x["word_or_sentence"] for x in items2 if x["task"] in CHAR})
# contains_char by word length and Yes/No
cc = [k for k, x in enumerate(items2) if x["task"] == "contains_char"]
split = {}
for b, f in (("1-3", lambda u: len(u) <= 3), ("4+", lambda u: len(u) > 3)):
    ks = [k for k in cc if f(items2[k]["word_or_sentence"])]
    split[b] = {"n": len(ks), **{c: round(float(np.mean([flags2[c][k] for k in ks])), 3) for c in flags2}}
for g in ("Yes", "No"):
    ks = [k for k in cc if items2[k]["gold"] == g]
    split[f"gold_{g}"] = {"n": len(ks), **{c: round(float(np.mean([flags2[c][k] for k in ks])), 3) for c in flags2}}
chk["contains_char_split"] = split
# is the letter asked about the word's only/first letter, or the word a single letter (trivial cases)
triv = []
for k in cc:
    x = items2[k]
    letter = re.findall(r'Is there a " (.) " in', x["context"].split("\n")[-1])[0]
    triv.append({"id": x["id"], "word": x["word_or_sentence"], "letter": letter, "gold": x["gold"],
                 "joined": by2["all"][x["id"]]["generated"][:3], "O": by2["O"][x["id"]]["generated"][:3], "F": by2["F"][x["id"]]["generated"][:3],
                 "first_letter": x["word_or_sentence"][0] == letter})
chk["contains_char_items"] = triv
chk["contains_char_first_letter_items"] = {"n": sum(t["first_letter"] for t in triv),
                                           "joined_right": sum(t["first_letter"] and flags2["all"][cc[j]] for j, t in enumerate(triv))}
# interference: tokens differ between assembled and all outside contains_char
changed = [i for i in ids2 if pub[i]["task"] != "contains_char" and by2["assembled"][i]["tokens"] != by2["all"][i]["tokens"]]
acted = collections.Counter(pub[i]["task"] for i in ids2 if by2["assembled"][i].get("acts"))
chk["assembled_vs_all_changed_outside_cc"] = changed
chk["assembled_acted_by_task"] = dict(acted)
chk["match_acted_by_task"] = dict(collections.Counter(pub[i]["task"] for i in ids2 if by2["match"][i].get("acts")))
out["join_2"]["items_check"].update(chk)
# join_1 vs join_2 sets: overlap by unit
out["cross"] = {"join1_join2_shared_units": len({x["word_or_sentence"] for x in items1} & set(units2))}

json.dump(out, open(OUT, "w"), indent=1, default=str)
for run in ("join_1", "join_2"):
    r = out[run]
    print(run, r["n_items"], r["by_task"])
    print(" rescore differ:", {c: (len(v["differ"]) if isinstance(v, dict) else v) for c, v in r["rescore"].items()})
    print(" correct with extra bytes:", {c: v.get("correct_with_extra_bytes") for c, v in r["rescore"].items() if isinstance(v, dict)})
    print(" 12:", {c: (round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3)) for c, v in r["accuracy_12"].items()})
    print(" word:", {c: (round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3)) for c, v in r["accuracy_word"].items()})
    print(" diffs:", {k: (round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in r["differences"].items()})
    print(" paired:", r["paired"])
    print(" items:", {k: v for k, v in r["items_check"].items() if k not in ("contains_char_items",)})
    print(" yes/no:", r["yes_no_answers"])
print(out["cross"])
