"""Claim 6: rand_1 from rows.jsonl (generated L bytes vs gold). Spell F rand vs word, paired bootstrap over pairs (10000 draws, seed 0).
Extra: del_char targets that are the last letter: gold = (' ' + word)[:L], so a copy of the word cut at L bytes scores right; rows bank
only L bytes (no strict decode, no closing quote), so the two cannot be told apart. The copy rate on not-last targets is measured as the
reference: generated == (' ' + word)[:L]."""
import json, collections
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/rand/rand_1"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_rand_1.json"
rows = [json.loads(l) for l in open(f"{D}/fetched/rows.jsonl")]
items = {x["id"]: x for x in map(json.loads, open(f"{D}/out/items.jsonl"))}
metrics = json.load(open(f"{D}/out/metrics.json"))
out = {"fields": sorted(rows[0].keys()), "rescore_mismatch": 0, "spell": {}, "del_char": {}, "examples": {}}


def gen_bytes(r):
    return r["generated"].encode("latin-1") if all(ord(c) < 256 for c in r["generated"]) else r["generated"].encode("utf-8")


for r in rows:
    g = r["gold"].encode("utf-8")
    mine = gen_bytes(r)[:len(g)] == g and len(gen_bytes(r)) >= len(g)
    r["mine"] = mine
    if mine != r["correct"]:
        out["rescore_mismatch"] += 1
    assert items[r["id"]]["gold"] == r["gold"]
fewshot = {"alphabet", "hello", "zebra", "tongue"}
out["dev_units_in_fewshot"] = sorted({r["unit"] for r in rows} & fewshot)
out["stops"] = dict(collections.Counter(r["stop"] for r in rows))

for model in ("F", "S+P0", "S", "O"):
    w = {r["pair"]: r for r in rows if r["model"] == model and r["task"] == "spell" and r["condition"] == "word"}
    z = {r["pair"]: r for r in rows if r["model"] == model and r["task"] == "spell" and r["condition"] == "rand"}
    keys = sorted(w)
    assert sorted(z) == keys
    a = np.array([w[k]["mine"] for k in keys], float); b = np.array([z[k]["mine"] for k in keys], float)
    idx = np.random.default_rng(0).integers(0, len(keys), (10000, len(keys)))
    out["spell"][model] = {"n": len(keys), "word": 100 * a.mean(), "rand": 100 * b.mean(), "diff_word_minus_rand": 100 * (a - b).mean(),
                           "diff_ci_paired_10000_seed0": [float(x) for x in np.percentile(100 * (a[idx] - b[idx]).mean(1), [2.5, 97.5])],
                           "same_length_all": all(len(w[k]["unit"]) == len(z[k]["unit"]) for k in keys)}
    if model == "F":
        out["examples"]["F_spell"] = {c: {"right": [(r["unit"], r["generated"]) for r in d.values() if r["mine"]][:5],
                                          "wrong": [(r["unit"], r["gold"], r["generated"]) for r in d.values() if not r["mine"]][:5]}
                                      for c, d in (("word", w), ("rand", z))}

# del_char split, recomputed, and the copy check
for model in ("F", "S+P0", "S", "O"):
    for cond in ("word", "rand"):
        cells = collections.defaultdict(lambda: {"n": 0, "right": 0, "copy": 0, "right_and_copy": 0})
        for r in rows:
            if r["model"] != model or r["task"] != "del_char" or r["condition"] != cond:
                continue
            u, g = r["unit"], r["gold"].strip()
            gone = [ch for ch in set(u) if u.replace(ch, "") == g]
            assert len(gone) == 1
            ks = [i for i, ch in enumerate(u) if ch == gone[0]]
            L = len(r["gold"].encode())
            copy = gen_bytes(r)[:L] == (" " + u).encode()[:L]
            if len(ks) != 1:
                key = "occurs_more_than_once"
            else:
                k = ks[0]
                last = k == len(u) - 1
                ends = r["source_ends"] or []
                single = k in ends and (k == 0 or (k - 1) in ends)
                key = "last" if last else ("not_last|single_patch" if single else "not_last|shared_patch")
            for kk in ([key, "not_last"] if key.startswith("not_last") else [key]):
                c = cells[kk]
                c["n"] += 1; c["right"] += r["mine"]; c["copy"] += copy; c["right_and_copy"] += (r["mine"] and copy)
        out["del_char"][f"{model}|{cond}"] = dict(cells)
        if model == "F":
            out["examples"][f"F_del_char_{cond}_last"] = [(r["unit"], r["gold"], r["generated"]) for r in rows if r["model"] == "F" and r["task"] == "del_char"
                                                          and r["condition"] == cond and r["unit"].count(r["unit"][-1]) == 1 and r["unit"][:-1] == r["gold"].strip()][:5]
json.dump(out, open(OUT, "w"), indent=1)
print("fields", out["fields"], "rescore mismatches", out["rescore_mismatch"], "stops", out["stops"], "fewshot", out["dev_units_in_fewshot"])
for m, v in out["spell"].items():
    print("spell", m, v)
for k, v in out["del_char"].items():
    print("del_char", k, v)
for k, v in out["examples"].items():
    print(k, v)
