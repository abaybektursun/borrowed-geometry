"""Claim 1: connector_1 free running, recomputed from decodes.jsonl texts against gold (byte rule: generated[:L] == gold, L = len(gold))."""
import json, collections, sys
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/connector/connector_1/out"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_connector_1.json"
TO_Y = ("ies", "ied", "ier", "ily")
SUFFIXES = ("ings", "ness", "ers", "est", "ing", "es", "ed", "er", "ly", "s")


def stem(word):
    for suf in TO_Y:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[:-len(suf)] + "y"
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word


def score(text, gold):
    g = gold.encode("utf-8")
    return text.encode("latin-1")[:len(g)] == g


def boot_diff(a, b, draws=10000, seed=0):
    a, b = np.array(a, float), np.array(b, float)
    idx = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    d = (b[idx] - a[idx]).sum(1)
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


dec = [json.loads(l) for l in open(f"{D}/decodes.jsonl")]
items = {x["id"]: x for x in map(json.loads, open(f"{D}/items.jsonl"))}
metrics = json.load(open(f"{D}/metrics.json"))
out = {"cells": {}, "mismatch_flags": [], "examples": {}}
for host in ("S+P0", "F"):
    for kind in ("real", "rand"):
        ds = [d for d in dec if d["host"] == host and d["kind"] == kind]
        p = [score(d["plain"], d["gold"]) for d in ds]
        c = [score(d["connector"], d["gold"]) for d in ds]
        for d, pp, cc in zip(ds, p, c):
            if pp != d["plain_correct"] or cc != d["connector_correct"]:
                out["mismatch_flags"].append([host, d["item"]])
            # gold must match the item file, and the item must be test half
            assert items[d["item"]]["gold"] == d["gold"] and items[d["item"]]["half"] == "test"
        m = metrics["steps"][f"{host}_free_running"]["by_kind"][kind]
        out["cells"][f"{host}|{kind}"] = {
            "n": len(ds), "plain": sum(p), "connector": sum(c),
            "fixed": sum((not a) and b for a, b in zip(p, c)), "broken": sum(a and (not b) for a, b in zip(p, c)),
            "diff_count_95_paired_boot_10000_seed0": boot_diff(p, c),
            "metrics_plain_pct": m["plain"]["mean"], "metrics_connector_pct": m["connector"]["mean"],
            "own_vector_share_min": min(d["own_vector_share"] for d in ds if d["own_vector_share"] is not None),
            "length_of_texts_ok": all(len(d["plain"].encode("latin-1")) >= 1 for d in ds)}
        ex = {"right": [], "wrong": []}
        for d, pp, cc in zip(ds, p, c):
            key = "right" if cc else "wrong"
            if len(ex[key]) < 5:
                ex[key].append({"item": d["item"], "word": items[d["item"]]["word_or_sentence"], "prompt_tail": items[d["item"]]["context"][-60:],
                                "gold": d["gold"], "plain": d["plain"], "connector": d["connector"]})
        out["examples"][f"{host}|{kind}"] = ex

# items: overlap checks
test = [x for x in items.values() if x.get("half") == "test"]
fithalf = [x for x in items.values() if x.get("half") == "fit"]
fitwords = [x for x in items.values() if x["id"].startswith("conn_fit")]
fewshot = {"alphabet", "hello", "zebra", "tongue"}
real_test = [x["word_or_sentence"] for x in test if x["kind"] == "real"]
real_fithalf = [x["word_or_sentence"] for x in fithalf if x["kind"] == "real"]
out["items"] = {
    "test_counts": dict(collections.Counter(x["kind"] for x in test)),
    "test_words_shared_with_fit_half_words": sorted(set(real_test) & set(real_fithalf)),
    "test_stems_shared_with_fit_half_stems": sorted({stem(w) for w in real_test} & {stem(w) for w in real_fithalf}),
    "test_stems_shared_with_900_fit_words": sorted({stem(w) for w in real_test} & {stem(x["word_or_sentence"]) for x in fitwords}),
    "test_words_in_fewshot": sorted(set(real_test + [x["word_or_sentence"] for x in test]) & fewshot),
    "rand_test_strings_shared_with_rand_fit_half": sorted({x["word_or_sentence"] for x in test if x["kind"] == "rand"} & {x["word_or_sentence"] for x in fithalf if x["kind"] == "rand"}),
    "decoded_items_all_test_half": True,
}
# trivial-right check: plain right items where the word's letters appear spaced in the few-shot lines
json.dump(out, open(OUT, "w"), indent=1)
for k, v in out["cells"].items():
    print(k, {a: v[a] for a in ("n", "plain", "connector", "fixed", "broken", "diff_count_95_paired_boot_10000_seed0", "metrics_plain_pct", "metrics_connector_pct", "own_vector_share_min")})
print("mismatches", out["mismatch_flags"])
print(json.dumps(out["items"], indent=0))
for k in ("S+P0|real",):
    for kk in ("right", "wrong"):
        for e in out["examples"][k][kk]:
            print(kk, e["word"], "| gold", repr(e["gold"]), "| plain", repr(e["plain"]), "| conn", repr(e["connector"]))
