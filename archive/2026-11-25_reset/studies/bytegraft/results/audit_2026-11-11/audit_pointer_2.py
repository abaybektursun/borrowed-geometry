"""Claim 4: pointer_2 del_word at point 9, test half, k = 1, same-task direction; outcomes classified here from runs.jsonl generated
text with strings built here (stay = base gold; no_edit = ' ' + sentence; moved = sentence without the third word; both = base gold
without the third word); full rows (Btest) follow = generated starts with the source prompt's gold. Also the halves, rebuilt."""
import json, collections, random, re
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/pointer"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_pointer_2.json"
SEED = 20261105
P = json.load(open(f"{D}/pointer_2/out/pairs.json"))
P1 = json.load(open(f"{D}/pointer_1/out/pairs.json"))
assert P["pairs"] == P1["pairs"] and P["prompts"] == P1["prompts"], "pointer_2's pairs equal pointer_1's"
pr, pairs = P["prompts"], {p["id"]: p for p in P["pairs"]}
runs = [json.loads(l) for l in open(f"{D}/pointer_2/out/runs.jsonl")]
sent_of = {pid: pr[p["base"]]["word_or_sentence"] for pid, p in pairs.items()}

# halves as the job builds them (split): sentence texts sorted, seeded shuffle, first half fit
sents = sorted({pr[p["base"]]["word_or_sentence"] for p in P["pairs"]})
random.Random(f"{SEED}:pointer2:half").shuffle(sents)
half = {s: "fit" if i < len(sents) // 2 else "test" for i, s in enumerate(sents)}
HALF_STORED = P["half"]
STRINGS_STORED = P["strings"]


def drop(text, w):
    out, n = re.subn(r" " + re.escape(w) + r"(?=[^A-Za-z]|$)", "", text, count=1)
    assert n == 1, (text, w)
    return out


def classify(r):
    p = pairs[r["pair"]]
    s, gb = " " + sent_of[r["pair"]], pr[p["base"]]["gold"]
    strings = {"stay": gb, "no_edit": s, "moved": drop(s, r["third"]), "both": drop(gb, r["third"])}
    hits = [o for o, x in strings.items() if r["generated"].startswith(x)]
    return max(hits, key=lambda o: len(strings[o])) if hits else "other"


def share_ci(rs, pred, draws=10000, seed=0):
    groups = sorted({sent_of[r["pair"]] for r in rs})
    cnt = np.array([sum(sent_of[r["pair"]] == g for r in rs) for g in groups])
    hit = np.array([sum(sent_of[r["pair"]] == g and pred(r) for r in rs) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(hit[idx].sum(1) / cnt[idx].sum(1), [2.5, 97.5])
    return {"k": int(hit.sum()), "n": len(rs), "sentences": len(groups), "share": float(hit.sum() / len(rs)), "ci_10000_seed0": [float(lo), float(hi)]}


out = {"cells": {}, "halves": {}, "examples": {}, "mismatch_with_stored_outcome": []}
for host in ("F", "S+P0", "O+P0"):
    C = [r for r in runs if r["part"] == "C" and r["host"] == host and r["task"] == "del_word" and r.get("dir_task") == "del_word" and r["k"] == 1]
    for r in C:
        r["mine"] = classify(r)
        if r["mine"] != r["outcome"]:
            out["mismatch_with_stored_outcome"].append([host, r["arm"], r["pair"], r["mine"], r["outcome"]])
    bt = [r for r in runs if r["part"] == "Btest" and r["host"] == host and r["task"] == "del_word"]
    cell = {"variant": sorted({r["variant"] for r in C}), "point": sorted({r["point"] for r in C})}
    cell["full_rows_follow"] = share_ci(bt, lambda r: r["generated"].startswith(pr[pairs[r["pair"]]["source"]]["gold"]))
    for arm, cls in (("move", "moved"), ("move_random", "moved"), ("move_words", "moved"), ("clear", "no_edit"), ("set", "both")):
        cell[f"{arm}:{cls}"] = share_ci([r for r in C if r["arm"] == arm], lambda r, cls=cls: r["mine"] == cls)
    cell["clear_outcomes"] = dict(collections.Counter(r["mine"] for r in C if r["arm"] == "clear"))
    cell["set_outcomes"] = dict(collections.Counter(r["mine"] for r in C if r["arm"] == "set"))
    cell["move_outcomes"] = dict(collections.Counter(r["mine"] for r in C if r["arm"] == "move"))
    cell["move_random_outcomes"] = dict(collections.Counter(r["mine"] for r in C if r["arm"] == "move_random"))
    cell["change_norm_move_median"] = float(np.median([v for r in C if r["arm"] == "move" for v in r["change"].values()]))
    cell["change_norm_random_median"] = float(np.median([v for r in C if r["arm"] == "move_random" for v in r["change"].values()]))
    cell["same_pairs_btest_and_move"] = sorted(r["pair"] for r in bt) == sorted(r["pair"] for r in C if r["arm"] == "move")
    out["cells"][host] = cell
    # halves: every fit-side part on fit sentences, every C/Btest read on test sentences
    fit_parts = {r["part"] for r in runs if r["host"] == host and "pair" in r and r["part"] in ("B", "variant", "A1")}
    out["halves"][host] = {
        "B_variant_A1_halves": sorted({half[sent_of[r["pair"]]] for r in runs if r["host"] == host and r.get("part") in ("B", "variant", "A1")}),
        "C_Btest_halves": sorted({half[sent_of[r["pair"]]] for r in runs if r["host"] == host and r.get("part") in ("C", "Btest")}),
        "C_del_word_test_sentences": sorted({sent_of[r["pair"]] for r in C})}
    ex = {"moved": [], "not_moved": []}
    for r in C:
        if r["arm"] != "move":
            continue
        k = "moved" if r["mine"] == "moved" else "not_moved"
        if len(ex[k]) < 5:
            ex[k].append({"pair": r["pair"], "sentence": sent_of[r["pair"]], "w1": pairs[r["pair"]]["w1"], "third": r["third"], "generated": r["generated"], "class": r["mine"]})
    out["examples"][host] = ex

# pointer_1 part-1 sentences (which motivated point 9 and the word-row reading) against pointer_2's test half
p1runs = [json.loads(l) for l in open(f"{D}/pointer_1/out/runs.jsonl")]
p1_sents = {pr[pairs[r["pair"]]["base"]]["word_or_sentence"] for r in p1runs if r["part"] == "part1"}
p2_test_del = {sent_of[r["pair"]] for r in runs if r.get("part") == "C" and r["task"] == "del_word"}
out["pointer1_part1_sentences_in_pointer2_test"] = sorted(p1_sents & {s for s, h in half.items() if h == "test"})
out["pointer1_part1_sentences_in_pointer2_C_del_word"] = sorted(p1_sents & p2_test_del)
diff_strings = []
for pid, st in STRINGS_STORED.items():
    if pairs[pid]["task"] != "del_word" or st is None:
        continue
    sx, gb = " " + sent_of[pid], pr[pairs[pid]["base"]]["gold"]
    third = P["third"][pid]
    mine = {"stay": gb, "no_edit": sx, "moved": drop(sx, third), "both": drop(gb, third)}
    if mine != st:
        diff_strings.append(pid)
out["del_word_strings_differ_from_stored"] = diff_strings
out["stored_half_type"] = str(type(HALF_STORED))[:40]
out["half_equal_stored"] = (HALF_STORED == half) if isinstance(HALF_STORED, dict) else None
json.dump(out, open(OUT, "w"), indent=1)
for host, c in out["cells"].items():
    print(host, {k: (v if not isinstance(v, dict) or "share" not in v else (v["k"], v["n"], round(v["share"], 2), [round(x, 2) for x in v["ci_10000_seed0"]], v["sentences"])) for k, v in c.items()})
print("mismatch", out["mismatch_with_stored_outcome"])
print("halves", {h: {k: v for k, v in x.items() if k != "C_del_word_test_sentences"} for h, x in out["halves"].items()})
print("p1 part1 sentences in p2 test half:", len(out["pointer1_part1_sentences_in_pointer2_test"]), "in p2 C del_word:", out["pointer1_part1_sentences_in_pointer2_C_del_word"])
for e in out["examples"]["F"]["moved"] + out["examples"]["F"]["not_moved"]:
    print(e)
