"""Claim 2: connector_o_1 free running (decodes.jsonl texts vs gold, token rule generated[:L] == gold) and the share-of-own column
(rows.jsonl: mean over test-half letters of exact_bolmo minus its random direction, over the same for own exact, layer 15)."""
import json, collections
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/connector/connector_o_1"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_connector_o_1.json"


def score(text, gold):
    g = gold.encode("utf-8")
    return text.encode("latin-1")[:len(g)] == g


def boot_mean(groups, draws=2000, seed=20261105):
    sums = np.array([sum(g) for g in groups]); cnt = np.array([len(g) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(sums[idx].sum(1) / cnt[idx].sum(1), [2.5, 97.5])
    return float(sums.sum() / cnt.sum()), [float(lo), float(hi)]


dec = [json.loads(l) for l in open(f"{D}/out/decodes.jsonl")]
items = {x["id"]: x for x in map(json.loads, open(f"{D}/out/items.jsonl"))}
metrics = json.load(open(f"{D}/out/metrics.json"))
out = {"free": {}, "mismatch": [], "examples": {}, "share": {}}
for host in ("O", "O+P0"):
    fr = metrics["steps"][f"{host}_free_running"]["by_kind"]
    for kind in ("real", "rand"):
        ds = [d for d in dec if d["host"] == host and d["kind"] == kind]
        p = [score(d["plain"], d["gold"]) for d in ds]
        cell = {"n": len(ds), "plain": sum(p), "metrics": fr[kind]}
        for src in ("own", "bolmo"):
            c = [score(d[src]["generated"], d["gold"]) for d in ds]
            for d, a, b in zip(ds, p, c):
                if a != d["plain_correct"] or b != d[src]["correct"]:
                    out["mismatch"].append([host, kind, src, d["item"]])
                assert items[d["item"]]["half"] == "test" and items[d["item"]]["gold"] == d["gold"]
            cell[src] = {"correct": sum(c), "fixed": sum((not a) and b for a, b in zip(p, c)), "broken": sum(a and not b for a, b in zip(p, c))}
        out["free"][f"{host}|{kind}"] = cell
        ex = {"right": [], "wrong": []}
        for d in ds:
            k = "right" if score(d["own"]["generated"], d["gold"]) else "wrong"
            if len(ex[k]) < 5:
                ex[k].append({"word": items[d["item"]]["word_or_sentence"], "gold": d["gold"], "plain": d["plain"], "own": d["own"]["generated"], "bolmo": d["bolmo"]["generated"]})
        out["examples"][f"{host}|{kind}"] = ex

# share of own from rows
rows = collections.defaultdict(dict)
n_rows = 0
for line in open(f"{D}/fetched/rows.jsonl"):
    r = json.loads(line)
    n_rows += 1
    if r["half"] != "test" or r["layer"] not in (None, 15):
        continue
    rows[(r["host"], r["item"], r["i"])][(r["condition"], r["layer"])] = r
for host in ("O", "O+P0"):
    for kind in ("real", "rand"):
        g_own, g_bol, g_bol_none, g_own_none = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        npos = 0
        for (h, item, i), recs in rows.items():
            if h != host or ("exact", 15) not in recs:
                continue
            some = recs[("exact", 15)]
            if some["kind"] != kind or some["o_token_end"]:
                continue
            npos += 1
            none = recs[("none", None)]["logodds"]
            e, re_ = recs[("exact", 15)]["logodds"], recs[("random_exact", 15)]["logodds"]
            b, rb = recs[("exact_bolmo", 15)]["logodds"], recs[("random_exact_bolmo", 15)]["logodds"]
            g_own[item].append(e - re_); g_bol[item].append(b - rb)
            g_own_none[item].append(e - none); g_bol_none[item].append(b - none)
        own_m, own_ci = boot_mean(list(g_own.values()))
        bol_m, bol_ci = boot_mean(list(g_bol.values()))
        out["share"][f"{host}|{kind}|inside"] = {"letters": npos, "own_exact_over_random": [own_m, own_ci], "bolmo_exact_over_random": [bol_m, bol_ci],
                                                 "share": bol_m / own_m,
                                                 "share_over_none": boot_mean(list(g_bol_none.values()))[0] / boot_mean(list(g_own_none.values()))[0]}
out["n_rows"] = n_rows
json.dump(out, open(OUT, "w"), indent=1)
for k, v in out["free"].items():
    print(k, "plain", v["plain"], "own", v["own"], "bolmo", v["bolmo"], "| metrics", v["metrics"])
print("mismatch", out["mismatch"])
for k, v in out["share"].items():
    print(k, v)
for k in ("O|real", "O+P0|rand"):
    for kk in ("right", "wrong"):
        for e in out["examples"][k][kk]:
            print(k, kk, e)
