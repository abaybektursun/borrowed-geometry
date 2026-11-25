"""Claim 9: bench question 7 from the raw bench_2 files (plain request 2dfa7366, conditions request 7ee092a0) and join_2's decodes.
Gap items, harm items and halves rebuilt with the script's seeds (SEED 20261110). Token rule generated[:L] == gold."""
import json, random, collections

S = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_bench_q7.json"
R = "/Users/abaybektursun/projects/interp_research-bytegraft-audit2/studies/bytegraft/results/bench_q2/letter_rows.json"
SEED, TASKS, POINTS = 20261110, ("spell", "spell_inverse", "contains_word"), ["input", "1", "3", "5"]
pub = {x["id"]: x for x in map(json.loads, open(f"{S}/bank/published.jsonl"))}
j2 = collections.defaultdict(dict)
for x in map(json.loads, open(f"{S}/join/join_2/out/decodes.jsonl")):
    j2[x["id"]][x["condition"]] = x
gap = {t: sorted(i for i, v in j2.items() if v["F"]["task"] == t and v["F"]["correct"] and not v["all"]["correct"]) for t in TASKS}
harm = {t: random.Random(f"{SEED}:q7:harm:{t}").sample(sorted(i for i, v in j2.items() if v["F"]["task"] == t and v["F"]["correct"] and v["all"]["correct"]), 15) for t in TASKS}
ids = [i for t in TASKS for i in gap[t] + harm[t]]
items, n = [pub[i] for i in ids], len(ids)
pin, pout = json.load(open(f"{S}/bench/bench_2/in_r1794363997043799000_2dfa7366.json")), json.load(open(f"{S}/bench/bench_2/out_r1794363997043799000_2dfa7366.json"))["results"]
cin, cout = json.load(open(f"{S}/bench/bench_2/in_r1794364062201410000_7ee092a0.json")), json.load(open(f"{S}/bench/bench_2/out_r1794364062201410000_7ee092a0.json"))["results"]
assert [q["prompt"] for q in pin[:n]] == [x["context"] for x in items], "plain request holds the rebuilt items in order"


def ok(q, r):
    g = q["gold"].encode()
    gen = r["generated"].encode("latin-1") if all(ord(c) < 256 for c in r["generated"]) else r["generated"].encode()
    return gen[:len(g)] == g


right = {"O_alone": {k: ok(pin[k], pout[k]) for k in range(n)}}
gen = {"O_alone": {k: pout[k]["generated"] for k in range(n)}}
mism = sum(ok(pin[k], pout[k]) != bool(pout[k]["correct"]) for k in range(n))
# conditions: n identity write-backs, then h in (F, S) x points x items (source rows), then h x items (wide at the input)
order = [(f"{h}@{p}", k) for h in ("F", "S") for p in POINTS for k in range(n)] + [(f"{h}_wide@input", k) for h in ("F", "S") for k in range(n)]
assert len(cin) == n + len(order), (len(cin), n + len(order))
for (c, k), q, r in zip(order, cin[n:], cout[n:]):
    assert q["prompt"] == items[k]["context"] and q["edits"][0]["point"] == c.split("@")[1]
    right.setdefault(c, {})[k] = ok(q, r); gen.setdefault(c, {})[k] = r["generated"]
    mism += ok(q, r) != bool(r["correct"])
out = {"rescore_mismatch": mism, "gap": {t: len(gap[t]) for t in TASKS}, "tasks": {}}
for t in TASKS:
    ks = [ids.index(i) for i in gap[t]]
    words = sorted({items[k]["word_or_sentence"] for k in ks})
    random.Random(f"{SEED}:q7:half:{t}").shuffle(words)
    fitw = set(words[:len(words) // 2])
    fit = [k for k in ks if items[k]["word_or_sentence"] in fitw]
    test = [k for k in ks if k not in fit]
    fixes = lambda c, kk: sum(right[c][k] and not right["O_alone"][k] for k in kk)
    breaks = lambda c, kk: sum(right["O_alone"][k] and not right[c][k] for k in kk)
    best = max([f"F@{p}" for p in POINTS], key=lambda c: (fixes(c, fit), -POINTS.index(c[2:])))
    hk = [ids.index(i) for i in harm[t]]
    out["tasks"][t] = {"fit": len(fit), "test": len(test), "test_O_already_right": sum(right["O_alone"][k] for k in test),
                       "best_on_fit": best, "fit_fixes_by_point": {c: fixes(c, fit) for c in right if c.startswith("F@")},
                       "test_fixes": {c: fixes(c, test) for c in right}, "test_breaks": {c: breaks(c, test) for c in right},
                       "harm_broken_max": max(breaks(c, hk) for c in right if c != "O_alone"),
                       "harm_broken": {c: breaks(c, hk) for c in right if c != "O_alone"},
                       "test_examples": [{"id": items[k]["id"], "last_line": items[k]["context"].split("\n")[-1][-60:], "gold": items[k]["gold"],
                                          "O_alone": gen["O_alone"][k], best: gen[best][k], "S" + best[1:]: gen["S" + best[1:]][k]} for k in test]}
stored = json.load(open(R))
out["equal_to_stored_test_fixes"] = {t: out["tasks"][t]["test_fixes"] == stored["tasks"][t]["fixes_test"] for t in TASKS}
json.dump(out, open(OUT, "w"), indent=1)
print("mismatch", mism, out["gap"], out["equal_to_stored_test_fixes"])
for t, v in out["tasks"].items():
    print(t, {k: v[k] for k in ("fit", "test", "test_O_already_right", "best_on_fit", "fit_fixes_by_point", "harm_broken_max")})
    print("  fixes", v["test_fixes"]); print("  breaks", v["test_breaks"])
    for e in v["test_examples"]:
        print("  ", e)
