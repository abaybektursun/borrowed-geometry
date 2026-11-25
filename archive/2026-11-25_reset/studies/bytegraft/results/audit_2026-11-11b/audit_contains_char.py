"""Audit of the contains_char correction (pair_1 reading 5) from the stored rows (no model run).

python3 -I audit_contains_char.py <join_1 decodes.jsonl> <join_3 decodes.jsonl> <pair_1 decodes.jsonl> <F_dev.parquet>
                                  <olora_2 lr3e-4 decodes.jsonl> <dev.jsonl> <published.jsonl> <out.json>

Three groups of words: 1 to 3 letters (join_3); 4 or more letters from the dev items (join_1; dev words are drawn from a frequency
pool, `word_rank`); 4 or more letters from the published items (join_3 and pair_1). Per group and sample: right counts of the join
(`all`), O and F, and the gold "Yes" count; strict (first len(gold) + 1 bytes equal gold + '"') where the stored text allows it, and the
old rule (first len(gold) bytes) always. Paired interval for join - O on the pooled published words of 4 or more letters (bootstrap
10,000, seed 3); Fisher's exact test for join_3's 16 of 21 against pair_1's 10 of 20. The LoRA of olora_2 on its 100 dev items.
"""
import collections
import json
import random
import sys
from math import comb

import pandas as pd

j1_p, j3_p, p1_p, fdev_p, lora_p, dev_p, pub_p, out_p = sys.argv[1:9]


def jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


bank = {x["id"]: x for x in jsonl(dev_p) + jsonl(pub_p)}


def rows_cc(p, conds):
    d = collections.defaultdict(dict)
    for r in jsonl(p):
        if r["task"] == "contains_char" and r["condition"] in conds:
            d[r["id"]][r["condition"]] = r["generated"]
    return d


def score(text, gold, rule):
    b = text.encode("latin-1")
    g = (gold + '"').encode() if rule == "strict" else gold.encode()
    return b[:len(g)] == g


j1 = rows_cc(j1_p, ("O", "all"))
j3 = rows_cc(j3_p, ("O", "all", "F"))
p1 = rows_cc(p1_p, ("O", "all", "F"))
fdev = pd.read_parquet(fdev_p)
fdev = {r.id: r.generated.decode("latin-1") for r in fdev.itertuples() if r.task == "contains_char"}
lora = {r["id"]: r["generated"] for r in jsonl(lora_p) if r["task"] == "contains_char"}
assert len(j1) == 20 and len(j3) == 40 and len(p1) == 20 and len(fdev) == 100 and len(lora) == 100
for i in j1:
    j1[i]["F"] = fdev[i]          # F's stored dev rows, cut at len(gold) bytes: old rule only
word = {i: bank[i]["word_or_sentence"].strip() for i in bank}
assert all(word[i].isalpha() for i in list(j1) + list(j3) + list(p1) + list(lora))


def cell(sample, ids, rule):
    out = {"n": len(ids), "gold_yes": sum(bank[i]["gold"] == "Yes" for i in ids)}
    for c in ("all", "O", "F"):
        if rule == "strict" and sample == "join_1":
            out[c] = None     # join_1's stored texts end at len(gold) bytes when they match, so the strict rule cannot be applied
            continue
        out[c] = sum(score(sample_rows[sample][i][c], bank[i]["gold"], rule) for i in ids)
    out["join_says_yes"] = sum(sample_rows[sample][i]["all"].startswith("Yes") for i in ids)
    return out


sample_rows = {"join_1": j1, "join_3": j3, "pair_1": p1}
groups = {"1_to_3_letters": [("join_3", [i for i in j3 if len(word[i]) <= 3])],
          "4_plus_dev_rare": [("join_1", [i for i in j1 if len(word[i]) >= 4])],
          "4_plus_published": [("join_3", [i for i in j3 if len(word[i]) >= 4]), ("pair_1", [i for i in p1 if len(word[i]) >= 4])]}
assert sum(len(v) for g in groups.values() for _, v in g) == 80
table = {rule: {g: {s: cell(s, ids, rule) for s, ids in v} for g, v in groups.items()} for rule in ("strict", "old")}
ranks = {g: sorted(bank[i]["word_rank"] for s, ids in v for i in ids if bank[i]["word_rank"] is not None) for g, v in groups.items()}
lengths = {g: collections.Counter(len(word[i]) for s, ids in v for i in ids) for g, v in groups.items()}

# pooled published 4+: join - O, paired by item, strict
pooled = [(s, i) for s, ids in groups["4_plus_published"] for i in ids]
J = {k: score(sample_rows[k[0]][k[1]]["all"], bank[k[1]]["gold"], "strict") for k in pooled}
O = {k: score(sample_rows[k[0]][k[1]]["O"], bank[k[1]]["gold"], "strict") for k in pooled}
rng = random.Random(3)
d = sorted(sum(J[k] - O[k] for k in s) / len(s) for s in ([rng.choice(pooled) for _ in pooled] for _ in range(10000)))
discord = {"join_right_O_wrong": sum(J[k] and not O[k] for k in pooled), "O_right_join_wrong": sum(O[k] and not J[k] for k in pooled)}
b, c_ = discord["join_right_O_wrong"], discord["O_right_join_wrong"]
mcnemar_p = min(1.0, 2 * sum(comb(b + c_, x) for x in range(0, min(b, c_) + 1)) / 2 ** (b + c_))


def fisher_two_sided(a, n1, b_, n2):
    # P(table) for fixed margins; two-sided by summing tables no more probable than the observed one
    tot, k = n1 + n2, a + b_
    p = lambda x: comb(n1, x) * comb(n2, k - x) / comb(tot, k)    # noqa: E731
    obs = p(a)
    return sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= obs * (1 + 1e-9))


j3_long = table["strict"]["4_plus_published"]["join_3"]
p1_long = table["strict"]["4_plus_published"]["pair_1"]
fisher = fisher_two_sided(j3_long["all"], j3_long["n"], p1_long["all"], p1_long["n"])
# join minus O within each sample (paired), long published words
within = {s: {"join": table["strict"]["4_plus_published"][s]["all"], "O": table["strict"]["4_plus_published"][s]["O"],
              "n": table["strict"]["4_plus_published"][s]["n"]} for s in ("join_3", "pair_1")}

# the LoRA on olora_2's 100 dev items; its 20 join_1 items
lora_old = {i: score(lora[i], bank[i]["gold"], "old") for i in lora}
lora_len = collections.Counter(len(word[i]) >= 4 for i in lora)
on_j1 = [i for i in j1 if i in lora]
lora_out = {"n": len(lora), "right_old_rule": sum(lora_old.values()), "words_4_plus": lora_len[True], "words_1_to_3": lora_len[False],
            "gold_yes": sum(bank[i]["gold"] == "Yes" for i in lora), "says_yes": sum(lora[i].startswith("Yes") for i in lora),
            "join_1_items_inside": len(on_j1), "lora_right_on_join_1_items": sum(lora_old[i] for i in on_j1),
            "join_right_on_join_1_items_old": sum(score(j1[i]["all"], bank[i]["gold"], "old") for i in on_j1),
            "texts_end_at_len_gold": all(len(lora[i].encode("latin-1")) <= len(bank[i]["gold"]) for i in lora),
            "F_dev_right_old_rule": sum(score(fdev[i], bank[i]["gold"], "old") for i in fdev)}
# do the two rules differ on the stored contains_char texts that allow both
rule_diff = {s: sum(score(r[c], bank[i]["gold"], "old") != score(r[c], bank[i]["gold"], "strict")
                    for i, r in sample_rows[s].items() for c in ("O", "all")) for s in ("join_3", "pair_1")}
j1_right_texts_end_at_gold = all(r[c] == bank[i]["gold"] for i, r in j1.items() for c in ("O", "all")
                                 if score(r[c], bank[i]["gold"], "old"))
dev_ids = groups["4_plus_dev_rare"][0][1]
dJ = {i: score(j1[i]["all"], bank[i]["gold"], "old") for i in dev_ids}
dO = {i: score(j1[i]["O"], bank[i]["gold"], "old") for i in dev_ids}
db, dc = sum(dJ[i] and not dO[i] for i in dev_ids), sum(dO[i] and not dJ[i] for i in dev_ids)
dev_paired = {"join_right_O_wrong": db, "O_right_join_wrong": dc,
              "mcnemar_exact_p": round(min(1.0, 2 * sum(comb(db + dc, x) for x in range(0, min(db, dc) + 1)) / 2 ** (db + dc)), 4),
              "O_says_no_on_all": all(j1[i]["O"].startswith("No") for i in dev_ids)}
# every word of 4 or more letters in the three samples (join_1 by the old rule, the others strict; the two rules give the same flags
# on join_3's and pair_1's contains_char texts): join against O, paired
b61, c61 = discord["join_right_O_wrong"] + db, discord["O_right_join_wrong"] + dc
pooled61 = {"n": len(pooled) + len(dev_ids), "join": sum(J.values()) + sum(dJ.values()), "O": sum(O.values()) + sum(dO.values()),
            "join_right_O_wrong": b61, "O_right_join_wrong": c61,
            "mcnemar_exact_p": round(min(1.0, 2 * sum(comb(b61 + c61, x) for x in range(0, min(b61, c61) + 1)) / 2 ** (b61 + c61)), 4)}
result = {"table": table, "pooled_all_4_plus_three_samples": pooled61, "word_rank_published_is_null": ranks["4_plus_published"] == [],
          "dev_rare_word_rank_median": ranks["4_plus_dev_rare"][len(ranks["4_plus_dev_rare"]) // 2],
          "word_lengths": {g: dict(sorted(v.items())) for g, v in lengths.items()},
          "pooled_published_4_plus_join_minus_O": {"join": sum(J.values()), "O": sum(O.values()), "n": len(pooled),
                                                   "diff": round((sum(J.values()) - sum(O.values())) / len(pooled), 4),
                                                   "ci": [round(d[250], 4), round(d[9749], 4)], **discord, "mcnemar_exact_p": round(mcnemar_p, 4)},
          "within_sample_long_published": within,
          "join_3_16_of_21_vs_pair_1_10_of_20_fisher_two_sided_p": round(fisher, 4),
          "old_vs_strict_flags_differ_O_and_join": rule_diff,
          "join_1_right_texts_end_at_gold": j1_right_texts_end_at_gold, "dev_rare_paired_old_rule": dev_paired, "lora_olora_2": lora_out}
json.dump(result, open(out_p, "w"), indent=1)
print(json.dumps(result, indent=1))
