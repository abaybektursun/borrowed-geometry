"""INSTRUMENTS E3 reader stage, E3r (studies/instruments/SPEC_instruments.md §5.2 the reader paragraph, §5.4 R3; "After freeze 0b": the
same-token-same-document positive control adopted). Offline: JSON only; no model, no API, no corpus read (the request builder renders and checks).

    <harvest venv python> studies/instruments/scripts/build_items_e3r.py     # writes studies/instruments/inputs/e3r_items.json and manifest_e3r_<sha12>.json

Poles: every E3 pole that partitions.json includes (`excluded` null; 351 of 353). Contexts: e3_items.json's 50 per pole (rank, tok, doc, token id,
marked-token string), partitions.json's items_sha256 asserted equal to that file.
Real sets (driver sets): every cluster of the driver partition V (partitions.json poles[p].masked.V, 50 labels by rank) with at least 6 contexts;
  contexts in rank order, read ranks the first 12 (E0's cap). Recorded per set: pole, band (low = layers 1 to 3, deep = 4 to 31; amendment 26), the V
  cluster id, size, the read set's marked-token strings and their number of distinct strings (and the same over all contexts), the Jaccard of the
  cluster's ranks with every cluster of C, the best (ties to the smallest c), whether it coincides (Jaccard >= 0.5), and whether its read ranks equal
  a clusterer set's read ranks (the same passages: an identity pair with the clusterer's label).
Clusterer sets (not sent; labels from the banks): every C cluster (sample 0, the clusterer bank E3 used) with at least 6 contexts, labelled by E0's
  batch (results/e0/keys/inst0-coherence.jsonl, kind real, by set id) or, for the 150 sets E0 dropped as read in SPEC3 Stage 1, by SPEC3's batch
  (e0_items.json dedup_dropped -> phase0 key, kind J). Each label id's passages (tok) are asserted equal to the cluster's read ranks.
Controls, blind in the same batch, one numpy default_rng(seed 3):
  same_doc  E0b group ii's construction on this batch's real sets: a driver set's (all contexts) most frequent (marked-token string, document) pair
            with at least 6 passages (ties by first rank) gives one set of those passages, rank order, cap 12; 30 drawn, at most one per pole, per-band
            quotas as even as the candidate poles allow (build_items_e0.even_quota); per band (low, then deep) one permutation of the candidates sorted
            by set id, read twice: first taking only poles not used in E0b's group ii, then any pole not yet taken.
  mixed     E0's (SPEC3's) construction on this batch's real sets: per band 15 pairs of driver sets from two different neurons of the band, no pole
            used twice, the two first-6-by-rank passage lists sharing no marked-token string; per band one permutation of the band's sets sorted by
            set id, each untaken set paired with the first later qualifying set; the 12 passages permuted within the set.
"""
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import build_items_e0 as B0  # noqa: E402

INST = REPO / "studies/instruments"
PARTITIONS = INST / "results/e3/partitions.json"
E3_ITEMS = INST / "inputs/e3_items.json"
E0_ITEMS = INST / "inputs/e0_items.json"
E0_KEYS = INST / "results/e0/keys/inst0-coherence.jsonl"
E0B_ITEMS = INST / "inputs/e0b_items.json"
PHASE0_KEYS = B0.PHASE0_KEYS
OUT = INST / "inputs"
MIN_N, CAP, SEED, N_CONTROL, N_MIXED_SIDE, JACCARD = 6, 12, 3, 30, 6, 0.5
BANDS = B0.BANDS


def main():
    part = json.loads(PARTITIONS.read_text())
    assert part["inputs"]["items_sha256"] == B0.sha256(E3_ITEMS), "partitions.json was computed on another e3_items.json"
    e3 = json.loads(E3_ITEMS.read_text())
    e3p = {p["pole"]: p for p in e3["poles"]}
    e0 = json.loads(E0_ITEMS.read_text())
    assert e0["corpus_sha256"] == {"manifest.json": e3["corpus"]["manifest_sha256"], "tokens.npy": e3["corpus"]["tokens_sha256"]}, "E0 and E3 corpora differ"
    e0_set = {s["set_id"]: s for s in e0["sets"]}
    e0_drop = {d["set_id"]: d for d in e0["dedup_dropped"]}
    e0_key = {k["set_id"]: k for k in B0.read_jsonl(E0_KEYS) if k["kind"] == "real"}
    assert len(e0_key) == len(e0_set), (len(e0_key), len(e0_set))
    p0_key = {k["id"]: k for k in B0.read_jsonl(PHASE0_KEYS)}
    e0b = json.loads(E0B_ITEMS.read_text())
    e0b_poles = {s["pole"] for s in e0b["same_doc"]}
    e0b_tok = {s["pole"]: tuple(x["tok"] for x in s["contexts"]) for s in e0b["same_doc"]}

    # ------------------------------------------------------------------ per pole: clusterer sets (labels from the banks) and driver sets
    poles = sorted(p for p, v in part["poles"].items() if v["excluded"] is None)
    excluded = {p: v["excluded"] for p, v in part["poles"].items() if v["excluded"] is not None}
    sets, clusterer, small = [], {}, collections.Counter()
    for p in poles:
        P, it = part["poles"][p], e3p[p]
        ctx = it["contexts"]
        assert [x["rank"] for x in ctx] == list(range(50)) and P["band"] == ("low" if it["layer"] <= 3 else "deep"), p
        C, V = P["C"], P["masked"]["V"]
        assert len(C) == len(V) == 50
        c_ranks = {c: [r for r in range(50) if C[r] == c] for c in sorted(set(C))}
        assert c_ranks == {c["c"]: c["ranks"] for c in it["C"]}, (p, "partitions.json C differs from e3_items' sample 0")
        src = "lowlayer" if it["cluster_bank"] == "lowlayer" else "w4"
        cl = []
        for c, ranks in c_ranks.items():
            if len(ranks) < MIN_N:
                continue
            sid, read = f"{src}:{p}:c{c}", ranks[:CAP]
            want_tok = [ctx[r]["tok"] for r in read]
            if sid in e0_set:
                k = e0_key[sid]
                assert e0_set[sid]["exemplar_ranks"] == ranks and k["tok"] == want_tok, (sid, "E0's set differs from C's cluster")
                frm, lid = "e0", k["id"]
            else:
                d = e0_drop[sid]
                assert d["read_ranks"] == read and len(d["phase0"]) == 1 and d["phase0"][0]["kind"] == "J", sid
                lid = d["phase0"][0]["id"]
                assert sorted(p0_key[lid]["tok"]) == sorted(want_tok), (sid, lid, "SPEC3's J set differs from C's cluster")
                frm = "spec3"
            ts = [ctx[r]["token_string"] for r in read]
            name = next(x["name"] for x in it["C"] if x["c"] == c)
            echo = next(x["echo"] for x in it["C"] if x["c"] == c)
            cl.append({"set_id": sid, "c": c, "name": name, "echo": echo, "n_contexts": len(ranks), "read_ranks": read, "label_from": frm,
                       "label_id": lid, "token_strings": ts, "n_distinct_token_strings": len(set(ts))})
        assert cl, (p, "no clusterer set with at least 6 contexts")
        clusterer[p] = cl
        by_read = {tuple(x["read_ranks"]): x for x in cl}
        for v in sorted(set(V)):
            ranks = [r for r in range(50) if V[r] == v]
            if len(ranks) < MIN_N:
                small[P["band"]] += 1
                continue
            jac = {c: len(set(ranks) & set(rc)) / len(set(ranks) | set(rc)) for c, rc in c_ranks.items()}
            best = min(jac, key=lambda c: (-jac[c], c))
            same = by_read.get(tuple(ranks[:CAP]))
            ts = [ctx[r]["token_string"] for r in ranks[:CAP]]
            sets.append({"set_id": f"driver:{p}:v{v}", "pole": p, "layer": it["layer"], "neuron": it["neuron"], "sign": it["sign"], "band": P["band"],
                         "cluster_bank": it["cluster_bank"], "sources": it["sources"], "v": int(v), "n_contexts": len(ranks), "ranks": ranks,
                         "read_ranks": ranks[:CAP], "contexts": [ctx[r] for r in ranks], "token_strings": ts, "n_distinct_token_strings": len(set(ts)),
                         "n_distinct_token_strings_all": len({ctx[r]["token_string"] for r in ranks}),
                         "jaccard_C": {str(c): j for c, j in jac.items()}, "best_c": best, "best_jaccard": jac[best],
                         "coincides": jac[best] >= JACCARD, "coincides_with": [c for c in sorted(jac) if jac[c] >= JACCARD],
                         "coincides_with_labelled_set": next((x["set_id"] for x in cl if x["c"] == best), None) if jac[best] >= JACCARD else None,
                         "identical_read_set": same["set_id"] if same else None})
    assert len({s["set_id"] for s in sets}) == len(sets)
    assert {s["pole"] for s in sets} <= set(clusterer)

    # ------------------------------------------------------------------ controls (one rng, seed 3)
    rng = np.random.default_rng(SEED)
    cands = []
    for s in sets:
        cnt = collections.Counter((x["token_string"], x["doc"]) for x in s["contexts"])
        (ts, d), n_top = cnt.most_common(1)[0]
        if n_top >= MIN_N:
            cands.append({"set_id": s["set_id"], "pole": s["pole"], "layer": s["layer"], "band": s["band"], "token_string": ts, "doc": d,
                          "n_matching": n_top, "n_cluster": s["n_contexts"],
                          "contexts": [x for x in s["contexts"] if (x["token_string"], x["doc"]) == (ts, d)][:CAP]})
    cand_poles = {b: len({c["pole"] for c in cands if c["band"] == b}) for b in BANDS}
    cand_poles_new = {b: len({c["pole"] for c in cands if c["band"] == b and c["pole"] not in e0b_poles}) for b in BANDS}
    sd_quota = B0.even_quota(cand_poles, N_CONTROL)
    controls = []
    for b in BANDS:
        cb, used = sorted((c for c in cands if c["band"] == b), key=lambda c: c["set_id"]), set()
        perm = rng.permutation(len(cb))
        for fresh_only in (True, False):
            for i in perm:
                if len(used) == sd_quota[b]:
                    break
                c = cb[i]
                if c["pole"] in used or (fresh_only and c["pole"] in e0b_poles):
                    continue
                used.add(c["pole"])
                gaps = np.diff(sorted(x["tok"] for x in c["contexts"]))
                controls.append({"kind": "same_doc", "constructed": "coherent", "band": b, "from_sets": [c["set_id"]], "pole": c["pole"],
                                 "token_string": c["token_string"], "doc": c["doc"], "n_matching": c["n_matching"], "n_cluster": c["n_cluster"],
                                 "contexts": c["contexts"], "min_gap_tokens": int(gaps.min()), "pole_in_e0b_group_ii": c["pole"] in e0b_poles,
                                 "equal_to_e0b_set": e0b_tok.get(c["pole"]) == tuple(x["tok"] for x in c["contexts"])})
        assert len(used) == sd_quota[b], (b, len(used), sd_quota[b])
    assert all(len({x["doc"] for x in c["contexts"]}) == 1 and len({x["token_string"] for x in c["contexts"]}) == 1 and MIN_N <= len(c["contexts"]) <= CAP
               for c in controls)
    mx_quota = B0.even_quota({b: len({s["pole"] for s in sets if s["band"] == b}) // 2 for b in BANDS}, N_CONTROL)
    for b in BANDS:
        sb, used, pairs = sorted((s for s in sets if s["band"] == b), key=lambda s: s["set_id"]), set(), []
        perm = list(rng.permutation(len(sb)))
        for ii, i in enumerate(perm):
            if len(pairs) == mx_quota[b]:
                break
            a = sb[i]
            if a["pole"] in used:
                continue
            sa = {x["token_string"] for x in a["contexts"][:N_MIXED_SIDE]}
            for j in perm[ii + 1:]:
                o = sb[j]
                if o["pole"] in used or (o["layer"], o["neuron"]) == (a["layer"], a["neuron"]):
                    continue
                if sa & {x["token_string"] for x in o["contexts"][:N_MIXED_SIDE]}:
                    continue
                used |= {a["pole"], o["pole"]}
                pairs.append((a, o))
                break
        assert len(pairs) == mx_quota[b], (b, len(pairs), mx_quota[b])
        for a, o in pairs:
            ctx = [{**x, "side": "A", "pole": a["pole"]} for x in a["contexts"][:N_MIXED_SIDE]] + \
                  [{**x, "side": "B", "pole": o["pole"]} for x in o["contexts"][:N_MIXED_SIDE]]
            ctx = [ctx[i] for i in rng.permutation(len(ctx))]
            controls.append({"kind": "mixed", "constructed": "mixed", "band": b, "from_sets": [a["set_id"], o["set_id"]], "pole": None,
                             "token_string": None, "contexts": ctx})

    # ------------------------------------------------------------------ counts, sources, write
    cnt = lambda rows, f: dict(sorted(collections.Counter(f(r) for r in rows).items()))
    cl_all = [x | {"band": part["poles"][p]["band"]} for p, v in clusterer.items() for x in v]
    tok_bin = lambda n: "1" if n == 1 else "2-3" if n <= 3 else "4+"
    sd = [c for c in controls if c["kind"] == "same_doc"]
    counts = {"poles_included": len(poles), "poles_excluded": excluded, "driver_sets": len(sets), "driver_sets_by_band": cnt(sets, lambda s: s["band"]),
              "driver_poles_by_band": {b: len({s["pole"] for s in sets if s["band"] == b}) for b in BANDS},
              "driver_sets_per_pole": cnt([[s for s in sets if s["pole"] == p] for p in poles], len),
              "driver_clusters_under_min_by_band": dict(small),
              "driver_n_contexts_quantiles_0_33_67_100": [float(x) for x in np.quantile([s["n_contexts"] for s in sets], [0, 1 / 3, 2 / 3, 1])],
              "driver_sets_capped": sum(s["n_contexts"] > CAP for s in sets),
              "driver_sets_coinciding_with_a_C_cluster_by_band": cnt([s for s in sets if s["coincides"]], lambda s: s["band"]),
              "driver_sets_coinciding_with_a_labelled_clusterer_set": sum(s["coincides_with_labelled_set"] is not None for s in sets),
              "driver_sets_with_read_set_identical_to_a_clusterer_set": sum(s["identical_read_set"] is not None for s in sets),
              "driver_sets_by_distinct_token_strings": cnt(sets, lambda s: tok_bin(s["n_distinct_token_strings"])),
              "clusterer_sets": len(cl_all), "clusterer_sets_by_band": cnt(cl_all, lambda x: x["band"]),
              "clusterer_sets_by_label_source": cnt(cl_all, lambda x: x["label_from"]),
              "clusterer_sets_by_distinct_token_strings": cnt(cl_all, lambda x: tok_bin(x["n_distinct_token_strings"])),
              "poles_with_both_kinds_by_band": {b: len({s["pole"] for s in sets if s["band"] == b} & set(clusterer)) for b in BANDS},
              "controls": cnt(controls, lambda c: f"{c['kind']}/{c['band']}"), "same_doc_candidates": len(cands),
              "same_doc_candidate_poles_by_band": cand_poles, "same_doc_candidate_poles_not_in_e0b_by_band": cand_poles_new,
              "same_doc_poles_in_e0b_group_ii_by_band": cnt([c for c in sd if c["pole_in_e0b_group_ii"]], lambda c: c["band"]),
              "same_doc_equal_to_e0b_set": sum(c["equal_to_e0b_set"] for c in sd),
              "same_doc_sets_with_overlapping_windows_gap_under_81": sum(c["min_gap_tokens"] < 81 for c in sd)}
    inputs = [PARTITIONS, E3_ITEMS, E0_ITEMS, E0_KEYS, E0B_ITEMS, PHASE0_KEYS, pathlib.Path(B0.__file__)]
    sources = {B0.rel(p): B0.sha256(p) for p in inputs}
    rules = {"poles": "every E3 pole partitions.json includes (excluded null)",
             "real": f"every cluster of V (masked) with at least {MIN_N} contexts; contexts in rank order, read ranks the first {CAP}; band low = "
                     "layers 1 to 3, deep = 4 to 31",
             "clusterer": f"every C cluster (sample 0) with at least {MIN_N} contexts; label id from E0's keys (kind real) or, for E0's dedup-dropped "
                          "sets, SPEC3 Stage 1's J key; passages asserted equal to the cluster's read ranks; not sent",
             "coincides": f"Jaccard of the V cluster's ranks with a C cluster's ranks at least {JACCARD} (best c, ties to the smallest c)",
             "identical_read_set": "the V cluster's read ranks equal a clusterer set's read ranks (the same passages)",
             "same_doc": f"E0b group ii's construction on the driver sets; {N_CONTROL} drawn, at most one per pole, even per-band quotas; per band one "
                         "permutation of the candidates sorted by set id, read first for poles not in E0b's group ii, then for any untaken pole",
             "mixed": f"E0's construction on the driver sets: per band {N_CONTROL // 2} pairs, different neurons, no pole twice, the first-"
                      f"{N_MIXED_SIDE}-by-rank lists sharing no marked-token string; the {2 * N_MIXED_SIDE} passages permuted",
             "rng": f"one numpy default_rng(seed {SEED}): the same_doc draw (low, then deep), then the mixed draw (low, then deep: the band's "
                    "permutation, then one permutation per pair)"}
    obj = {"spec": "studies/instruments/SPEC_instruments.md §5.2, §5.4 R3; After freeze 0b (E3r)", "script": "studies/instruments/scripts/build_items_e3r.py",
           "seed": SEED, "cap": CAP, "min_contexts": MIN_N, "jaccard_line": JACCARD, "rules": rules, "counts": counts, "sources_sha256": sources,
           "corpus_sha256": e0["corpus_sha256"], "sets": sets, "clusterer_sets": clusterer, "controls": controls}
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    sha = hashlib.sha256(body).hexdigest()
    h = hashlib.sha256()
    h.update(b"e3r_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    (OUT / "e3r_items.json").write_bytes(body)
    man = {"sha12": sha12, "script": obj["script"], "files": {"e3r_items.json": {"sha256": sha, "bytes": len(body)}}, "counts": counts,
           "sources_sha256": sources, "rules": rules, "set_ids": [s["set_id"] for s in sets]}
    (OUT / f"manifest_e3r_{sha12}.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("sha256", sha)
    print("E3R_ITEMS_OK", sha12, f"{len(sets)} driver sets on {len({s['pole'] for s in sets})} poles, {len(controls)} controls, "
          f"{len(cl_all)} clusterer sets labelled from the banks")


if __name__ == "__main__":
    main()
