"""Claim 8: bench question 6 from the raw bench_2 files (plain/capture request 2fa5ed96, conditions request c6521471). Token rule
generated[:L] == gold. Halves by word rebuilt (random.Random('20261110:q6:half')). Own bootstrap over words, 10000 draws, seed 0."""
import json, random, collections
import numpy as np

S = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/bench/bench_2"
PUB = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/bank/published.jsonl"
R = "/Users/abaybektursun/projects/interp_research-bytegraft-audit2/studies/bytegraft/results/bench_q2/emergent_contains.json"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_bench_q6.json"
POINTS = ["input", "1", "3", "5", "7", "9", "11", "13", "15"]
pub = {x["context"]: x for x in map(json.loads, open(PUB))}
stored = json.load(open(R))
pin, pout = json.load(open(f"{S}/in_r1794363793476925000_2fa5ed96.json")), json.load(open(f"{S}/out_r1794363793476925000_2fa5ed96.json"))["results"]
cin, cout = json.load(open(f"{S}/in_r1794363865815705000_c6521471.json")), json.load(open(f"{S}/out_r1794363865815705000_c6521471.json"))["results"]


def ok(q, r):
    g = q["gold"].encode()
    return r["generated"].encode("latin-1")[:len(g)] == g


m = 100
prompts = [q["prompt"] for q in pin[:m]]
items = [pub[p] for p in prompts]
right = collections.defaultdict(dict)
gens = collections.defaultdict(dict)
mism = 0
for i, (q, r) in enumerate(zip(pin[:3 * m], pout[:3 * m])):
    h = ("O_alone", "F_alone", "S_alone")[i // m]
    assert q["model"] == h[0] and "edits" not in q and q["prompt"] == prompts[i % m]
    right[h][i % m] = ok(q, r); gens[h][i % m] = r["generated"]
    mism += ok(q, r) != bool(r["correct"])
for q, r in zip(cin, cout):
    e = q["edits"]; assert len(e) == 1 and q["model"] == "O"
    k = prompts.index(q["prompt"])
    idx = int(e[0]["vectors"]["key"].split(".")[0])
    c = f"wide@{e[0]['point']}" if len(e[0]["rows"]) > 1 or idx >= 3 * m else f"{'OFS'[idx // m]}@{e[0]['point']}"
    assert c not in right or k not in right[c]
    right[c][k] = ok(q, r); gens[c][k] = r["generated"]
    mism += ok(q, r) != bool(r["correct"])
words = sorted({x["word_or_sentence"] for x in items})
random.Random("20261110:q6:half").shuffle(words)
fitw = set(words[:len(words) // 2])
fit = [k for k in range(m) if items[k]["word_or_sentence"] in fitw]
test = [k for k in range(m) if k not in fit]


def boot(vals, ks, draws=10000, seed=0):
    g = collections.defaultdict(list)
    for v, k in zip(vals, ks):
        g[items[k]["word_or_sentence"]].append(float(v))
    groups = list(g.values()); sums = np.array([sum(x) for x in groups]); cnt = np.array([len(x) for x in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
    return float(sums.sum() / cnt.sum()), [float(x) for x in np.percentile(sums[idx].sum(1) / cnt[idx].sum(1), [2.5, 97.5])]


out = {"rescore_mismatch": mism, "n_fit": len(fit), "n_test": len(test),
       "words_shared_fit_test": len({items[k]["word_or_sentence"] for k in fit} & {items[k]["word_or_sentence"] for k in test}),
       "test_yes_share": float(np.mean([items[k]["gold"] == "Yes" for k in test])),
       "generated_values": dict(collections.Counter(v for c in gens for v in gens[c].values())),
       "test": {}, "fit": {}}
for c in right:
    if all(k in right[c] for k in test):
        out["test"][c] = boot([right[c][k] for k in test], test)
        out["fit"][c] = float(np.mean([right[c][k] for k in fit]))
out["wide13_minus_O_test"] = boot([float(right["wide@13"][k]) - float(right["O_alone"][k]) for k in test], test)
out["stored_test_means"] = {c: v["mean"] for c, v in stored["test"].items()}
out["equal_to_stored"] = all(abs(out["test"][c][0] - stored["test"][c]["mean"]) < 1e-9 for c in stored["test"])
out["wide_answers_test"] = {c: dict(collections.Counter(gens[c][k] for k in test)) for c in ("wide@5", "wide@9", "wide@13", "O_alone", "F_alone")}
out["examples_wide13_test"] = {"right": [], "wrong": []}
for k in test:
    key = "right" if right["wide@13"][k] else "wrong"
    if len(out["examples_wide13_test"][key]) < 5:
        out["examples_wide13_test"][key].append({"tail": items[k]["context"][-40:], "gold": items[k]["gold"], "O_alone": gens["O_alone"][k], "F_alone": gens["F_alone"][k], "wide@13": gens["wide@13"][k]})
json.dump(out, open(OUT, "w"), indent=1)
print({k: v for k, v in out.items() if k not in ("test", "fit", "stored_test_means", "examples_wide13_test")})
for c in sorted(out["test"]):
    print(c, "test", round(out["test"][c][0], 2), [round(x, 2) for x in out["test"][c][1]], "fit", round(out["fit"][c], 2))
for kk, v in out["examples_wide13_test"].items():
    for e in v:
        print(kk, e)
