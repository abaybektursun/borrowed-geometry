"""INSTRUMENTS E3 items (studies/instruments/SPEC_instruments.md §5.2 and amendments 15 to 19). Offline: JSON, npz and the local corpus copy's
tokens and tokenizer; no model, no API.

    <harvest venv python> studies/instruments/scripts/build_items_e3.py     # writes studies/instruments/inputs/e3_items.json and manifest_e3_<sha12>.json

Poles: the union of the primary set (primary_items.json jobs), the fresh set (birth_items.json fresh), the third set (birthobject_items.json cases),
the dating set (dating_items.json cases; it holds every primary and fresh pole) and the low-layer set (the low-layer clusterer's 128 poles). A pole at
layer 0 has no upstream MLP neuron (A has L x W = 0 columns), so it is listed under dropped_layer0 and not captured.
Per pole: the clusterer partition C (sample 0) and, where the bank holds it, sample 1, each a list of (c, name, ranks, echo) covering ranks 0..49
exactly (asserted); clusters from the low-layer bank for the low-layer poles, from W4 o7_s_v2 for the rest. The 50 T_15 contexts from the grid's
topk (tok[neuron, 0 for + / 1 for -, rank]) with the topk activation a, checked equal to the clusterer's positions.npz row; per context the document
(doc_offsets), the token id and the marked-token string (judge_items.one_line of the tokenizer's decode of the one token, as E0).
Known number (§5.3): 20 primary poles of SPEC10's T_15 bank (studies/reuse/results/sharedinputs/1/t15), chosen as the sorted primary poles at
indices round(linspace(0, n - 1, 20)); per pole its first primary case by cluster index: J's ranks (the own npz's tok mapped to the 50, asserted equal
to primary_items' J_ranks) and the banked D'(J) (own_direct_m50 set, 50 members, B_t of that load excluded), with that load's B_t member list.
B_t for the mask of V (amendment 16): SPEC4's T_15 high_background.json (studies/reuse/results/birth/1/t15). Samples: 5 poles, rng seed 0, 2 from
layers 1 to 3 and 3 from layers 4 to 31.
"""
import collections
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import judge_items as JI  # noqa: E402

HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest")
EX = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-explain")
W4 = EX / "bank/w4/o7_s_v2/explain"
LOW = REPO / "studies/reuse/results/lowlayer/clusters/explain"
GRID_T15 = HV / "bank/neurons/w3/grid/1/out/t15_step1413814"
CORPUS = HV / "bank/neurons/w1/q4b/1/out/corpus/corpus"
INP = REPO / "studies/reuse/inputs"
LISTS = {"primary": (INP / "primary_items.json", "jobs"), "fresh": (INP / "birth_items.json", "fresh"),
         "third": (INP / "birthobject_items.json", "cases"), "dating": (INP / "dating_items.json", "cases")}
BT = REPO / "studies/reuse/results/birth/1/t15/high_background.json"
SPEC10 = REPO / "studies/reuse/results/sharedinputs/1/t15"
OUT = REPO / "studies/instruments/inputs"
N_CTX, N_KNOWN, N_SAMPLE, SEED = 50, 20, (2, 3), 0
POLE = re.compile(r"L(\d+)N(\d+)([+-])")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def parse(pole: str) -> tuple[int, int, str]:
    L, n, s = POLE.fullmatch(pole).groups()
    return int(L), int(n), s


def read_jsonl(p) -> list:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def partitions(path) -> dict:
    """{pole: {sample: [cluster, ...]}}; every sample's clusters cover ranks 0..49 exactly once."""
    out = collections.defaultdict(dict)
    for r in read_jsonl(path):
        s = int(r["sample"])
        assert s not in out[r["pole"]], (path, r["pole"], s, "two rows for one sample")
        cl = [{"c": int(c["c"]), "name": c["name"], "ranks": sorted(int(x) for x in c["exemplar_ranks"]), "echo": bool(c["echo"])} for c in r["clusters"]]
        assert sorted(x for c in cl for x in c["ranks"]) == list(range(N_CTX)), (path, r["pole"], s, "the clusters do not partition ranks 0..49")
        assert len({c["c"] for c in cl}) == len(cl), (path, r["pole"], s, "a cluster index twice")
        out[r["pole"]][s] = cl
    return out


def main():
    corpus = JI.Corpus(CORPUS, 64, 16)
    tok_string = lambda t: JI.one_line(corpus.tok.decode([int(corpus.tokens[t])]))
    grid = {}

    def grid_row(pole):
        L, n, s = parse(pole)
        if L not in grid:
            with np.load(GRID_T15 / "topk" / f"layer_{L:02d}.npz") as z:
                grid[L] = {"tok": z["tok"], "a": z["a"]}
        return grid[L]["tok"][n, "+-".index(s)], grid[L]["a"][n, "+-".index(s)]

    # ------------------------------------------------------------------ the pole lists
    member = collections.defaultdict(set)
    for name, (path, key) in LISTS.items():
        for c in json.loads(path.read_text())[key]:
            member[c["pole"]].add(name)
    low, w4 = partitions(LOW / "clusters.jsonl"), partitions(W4 / "clusters.jsonl")
    assert len(low) == 128 and not set(low) & set(member), (len(low), "a low-layer pole is also in a W4 list")
    for p in low:
        member[p].add("lowlayer")
    assert set(member) - set(low) <= set(w4), sorted(set(member) - set(low) - set(w4))[:5]
    positions = {}
    for bank in (LOW, W4):
        positions.update(dict(zip(json.loads((bank / "positions_poles.json").read_text()), np.load(bank / "positions.npz")["tok"])))

    # ------------------------------------------------------------------ per pole
    poles, dropped0 = [], []
    for p in sorted(member, key=lambda q: (parse(q)[0], parse(q)[1], parse(q)[2])):
        L, n, s = parse(p)
        if L == 0:
            dropped0.append(p)
            continue
        part = low[p] if p in low else w4[p]
        tk, a = grid_row(p)
        assert tk.shape == (N_CTX,) and (tk >= 0).all() and np.array_equal(tk, positions[p]), (p, "the clusterer's positions differ from the grid's T_15 topk")
        assert len(set(tk.tolist())) == N_CTX, (p, "a context twice")
        ctx = [{"rank": r, "tok": int(t), "doc": int(np.searchsorted(corpus.offsets, t, side="right") - 1), "token_id": int(corpus.tokens[t]),
                "token_string": tok_string(int(t)), "a_bank": float(a[r])} for r, t in enumerate(tk)]
        poles.append({"pole": p, "layer": L, "neuron": n, "sign": s, "band": "low" if L <= 3 else "deep", "sources": sorted(member[p]),
                      "cluster_bank": "lowlayer" if p in low else "w4", "C": part[0], "C1": part.get(1), "contexts": ctx})
    by_pole = {r["pole"]: r for r in poles}

    # ------------------------------------------------------------------ known number: SPEC10's banked D'(J) on 20 primary poles
    m10 = json.loads((SPEC10 / "metrics.json").read_text())
    prim_jobs = {j["job"]: j for j in json.loads(LISTS["primary"][0].read_text())["jobs"]}
    prim = sorted({v["pole"] for v in m10["cases"].values() if v["set"] == "primary"})
    pick = sorted({int(round(x)) for x in np.linspace(0, len(prim) - 1, N_KNOWN)})
    assert len(pick) == N_KNOWN, pick
    known = []
    for i in pick:
        p = prim[i]
        c = min(v["c"] for v in m10["cases"].values() if v["set"] == "primary" and v["pole"] == p)
        f = SPEC10 / "falls" / f"{p}__c{c}__own.npz"
        with np.load(f) as z:
            assert str(z["arm"][0]) == "own_direct_m50" and int(z["m"][0]) == 50 and str(z["pole"]) == p and int(z["read_c"]) == c, f
            D = [[int(l), int(k)] for l, k in zip(z["set_layer"][0][:50], z["set_neuron"][0][:50])]
            assert (z["set_layer"][0][50:] == -1).all() and not z["set_in_B"][0][:50].any(), f
            rank_of = {x["tok"]: x["rank"] for x in by_pole[p]["contexts"]}
            J = [rank_of[int(t)] for t in z["tok"]]
        assert J == prim_jobs[f"{p}:c{c}"]["J_ranks"][:12], (p, c, J, "SPEC10's J differs from primary_items' capped J_ranks")
        known.append({"pole": p, "c": c, "J_ranks": J, "D": D, "bank": JI.rel(f), "bank_sha256": sha256(f)})
    hb10 = json.loads((SPEC10 / "high_background.json").read_text())
    hb4 = json.loads(BT.read_text())
    assert hb4["t"] == "T_15" and hb4["count"] == len(hb4["members"]) == 3412 and hb10["count"] == len(hb10["members"]) == 3412

    # ------------------------------------------------------------------ samples
    rng = np.random.default_rng(SEED)
    sample = []
    for band, k in zip(("low", "deep"), N_SAMPLE):
        cand = [r["pole"] for r in poles if r["band"] == band]
        sample += sorted(cand[i] for i in rng.choice(len(cand), k, replace=False))

    # ------------------------------------------------------------------ counts, sources, write
    cnt = lambda f: dict(sorted(collections.Counter(f(r) for r in poles).items()))
    counts = {"poles": len(poles), "poles_in_union_with_layer0": len(member), "dropped_layer0": len(dropped0),
              "by_source": {s: sum(s in r["sources"] for r in poles) for s in ("primary", "fresh", "third", "dating", "lowlayer")},
              "by_source_band": {f"{s}/{b}": sum(s in r["sources"] and r["band"] == b for r in poles) for s in ("primary", "fresh", "third", "dating", "lowlayer")
                                 for b in ("low", "deep")},
              "by_band": cnt(lambda r: r["band"]), "by_cluster_bank_band": cnt(lambda r: f"{r['cluster_bank']}/{r['band']}"),
              "by_layer": {str(k): v for k, v in cnt(lambda r: r["layer"]).items()},
              "with_sample1": sum(r["C1"] is not None for r in poles), "with_sample1_by_bank": cnt(lambda r: f"{r['cluster_bank']}/{r['C1'] is not None}"),
              "k_C_quantiles_0_25_50_75_100": [float(x) for x in np.quantile([len(r["C"]) for r in poles], [0, .25, .5, .75, 1])],
              "k_C_1": sum(len(r["C"]) == 1 for r in poles), "poles_with_echo": sum(any(c["echo"] for c in r["C"]) for r in poles),
              "captures": len(poles) * N_CTX, "known_poles": len(known)}
    inputs = [LOW / "clusters.jsonl", LOW / "positions.npz", LOW / "positions_poles.json", W4 / "clusters.jsonl", W4 / "positions.npz",
              W4 / "positions_poles.json", *[p for p, _ in LISTS.values()], BT, SPEC10 / "high_background.json", SPEC10 / "metrics.json",
              CORPUS / "manifest.json", CORPUS / "tok/olmo3/tokens.npy", CORPUS / "tok/olmo3/doc_offsets.npy", CORPUS / "tok/olmo3/tokenizer/tokenizer.json",
              CORPUS / "tok/olmo3/tokenizer/tokenizer_config.json", GRID_T15 / "manifest.json", *[GRID_T15 / "topk" / f"layer_{L:02d}.npz" for L in sorted(grid)],
              *[REPO / k["bank"] for k in known]]
    sources = {JI.rel(p): sha256(p) for p in inputs}
    rules = {"poles": "union of primary, fresh, third, dating and low-layer poles; layer-0 poles dropped (no upstream MLP neuron)",
             "C": "clusterer sample 0 (low-layer bank for the low-layer poles, W4 o7_s_v2 otherwise); C1 sample 1 where the bank holds it",
             "contexts": "grid T_15 topk rank 0..49 (tok, a), equal to the clusterer's positions row; doc by doc_offsets; marked-token string "
                         "judge_items.one_line(decode([token id]))",
             "known": f"{N_KNOWN} primary poles of SPEC10's T_15 bank at round(linspace) indices of the sorted primary poles, first primary case by c; "
                      "D'(J) the own_direct_m50 set; exclusion SPEC10's own load's B_t (known.B_t_members)",
             "B_t": "SPEC4 T_15 high_background.json members: the V mask and the per-column flag",
             "samples": f"rng seed {SEED}: {N_SAMPLE[0]} poles of layers 1-3, {N_SAMPLE[1]} of layers 4-31"}
    obj = {"spec": "studies/instruments/SPEC_instruments.md §5.2 (E3), amendments 15-19", "script": "studies/instruments/scripts/build_items_e3.py",
           "t": "T_15", "grid": "t15_step1413814", "n_contexts": N_CTX, "rules": rules, "counts": counts, "sources_sha256": sources,
           "corpus": {"tokens_sha256": corpus.sha["tokens.npy"], "manifest_sha256": corpus.sha["manifest.json"]},
           "B_t": {"path": JI.rel(BT), "sha256": sha256(BT), "cut": hb4["cut"], "count": hb4["count"], "n_up": hb4["n_up"],
                   "members": [[int(l), int(k)] for l, k, _ in hb4["members"]]},
           "known": {"cases": known, "B_t_path": JI.rel(SPEC10 / "high_background.json"), "B_t_sha256": sha256(SPEC10 / "high_background.json"),
                     "B_t_members": [[int(l), int(k)] for l, k, _ in hb10["members"]], "m": 50, "line": 0.9},
           "sample_poles": sample, "dropped_layer0": dropped0, "poles": poles}
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    sha = hashlib.sha256(body).hexdigest()
    sha12 = hashlib.sha256(b"e3_items.json\0" + hashlib.sha256(body).digest()).hexdigest()[:12]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e3_items.json").write_bytes(body)
    man = {"sha12": sha12, "script": obj["script"], "files": {"e3_items.json": {"sha256": sha, "bytes": len(body)}}, "counts": counts,
           "sources_sha256": sources, "rules": rules, "poles": [r["pole"] for r in poles], "known_poles": [k["pole"] for k in known], "sample_poles": sample}
    (OUT / f"manifest_e3_{sha12}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("known poles:", " ".join(f"{k['pole']}:c{k['c']}(|J|={len(k['J_ranks'])})" for k in known))
    print("sample poles:", " ".join(sample))
    print("sha256", sha)
    print("E3_ITEMS_OK", sha12, f"{len(poles)} poles, {counts['captures']} captures, {len(dropped0)} layer-0 poles dropped")


if __name__ == "__main__":
    main()
