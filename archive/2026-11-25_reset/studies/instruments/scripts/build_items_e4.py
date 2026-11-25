"""INSTRUMENTS E4 items (studies/instruments/SPEC_instruments.md §6 and amendment 40: E4 under the Ward partition, exploratory). Offline: JSON and
the E3 bank's npz; no model, no API.

    uv run --no-project --with numpy python studies/instruments/scripts/build_items_e4.py \
        --bank <E3's step dir: e3/<pole>.npz, metrics.json>     # writes studies/instruments/inputs/e4_items.json

Cases. Every pole of results/e3/partitions_ward.json with a Ward partition (driver_partition.py --linkage ward; the two poles whose C has one
cluster have none). Per Ward cluster: its contexts in rank order, then the first context of each document (documents from e3_items.json), so that
no two contexts of a side share a document; the cluster qualifies when that leaves at least 6 contexts; its side is the first 12 by rank. The
qualifying clusters are ordered by raw size (largest first; ties by the smaller first rank); side A is the first, side B the second. A pole with
fewer than two qualifying clusters gives no case. One case per pole. Per side: the Ward cluster id, its raw size, its distinct documents, and per
context rank, document, corpus position (tok), token id and marked-token string. Sides A and B may share a document (the rule is within a side).
Known number (amendment 40's job gate): 20 cases on poles with a SPEC10 T_15 read (a falls file under studies/reuse/results/sharedinputs/1/t15/
falls/), at indices round(linspace(0, n - 1, 20)) of those cases sorted by (layer, pole). Per known case D'_bank(A) = the top 50 of the sum over
side A's ranks of the E3 bank's A on U (A_U x A_U_scale: A on the union of the per-context top-200 lists) with E1's B_t columns removed, and the
failing input D'_bank(rev) the same over the reversed ranks (rank r read as 49 - r). The job's D'(A) must overlap D'_bank(A) at >= 0.9 (median).
B_t: E1's T_15 high_background.json (results/e1/1/t15; 3,412 members [layer, neuron, ā]); the job recomputes B_t from its own ā and asserts the
member set equal. SPEC4's B_t members (e3_items.json B_t) ride along as the verdict's failing input for that comparison (6 members differ).
The parent's activation gate (jobs.reuse_ablate.Job.known): e1_items.json's known block, copied. Samples: 3 cases, numpy default_rng(0).
"""
import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
INP = REPO / "studies/instruments/inputs"
E3_ITEMS = INP / "e3_items.json"
E1_ITEMS = INP / "e1_items.json"
WARD = REPO / "studies/instruments/results/e3/partitions_ward.json"
E1_BT = REPO / "studies/instruments/results/e1/1/t15/high_background.json"
SPEC10_FALLS = REPO / "studies/reuse/results/sharedinputs/1/t15/falls"
OUT = INP / "e4_items.json"
MIN_SIDE, CAP, M, N_KNOWN, N_SAMPLE, SEED, N_CTX = 6, 12, 50, 20, 3, 0, 50


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sides(W: list, ctx: list) -> list:
    """The qualifying Ward clusters of one pole, ordered: (cluster id, raw size, distinct documents, side ranks)."""
    lab = np.asarray(W)
    out = []
    for j in np.unique(lab):
        ranks = np.flatnonzero(lab == j).tolist()
        seen, keep = set(), []
        for r in ranks:
            if ctx[r]["doc"] not in seen:
                seen.add(ctx[r]["doc"])
                keep.append(r)
        if len(keep) >= MIN_SIDE:
            out.append((int(j), len(ranks), len(keep), keep[:CAP]))
    return sorted(out, key=lambda x: (-x[1], x[3][0]))


def side_record(w: tuple, ctx: list) -> dict:
    j, size, ndoc, ranks = w
    assert len({ctx[r]["doc"] for r in ranks}) == len(ranks) and ranks == sorted(ranks), (j, ranks)
    return {"w": j, "size": size, "n_docs": ndoc, "ranks": ranks, "doc": [ctx[r]["doc"] for r in ranks], "tok": [ctx[r]["tok"] for r in ranks],
            "token_id": [ctx[r]["token_id"] for r in ranks], "token_string": [ctx[r]["token_string"] for r in ranks]}


def bank_top(z, ranks: list, flagB: np.ndarray) -> list:
    """Top M of the sum over `ranks` of A on U, B_t columns removed: [[layer, neuron], ...], largest first."""
    A = z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None]
    U, W = z["U"].astype(np.int64), int(z["width"])
    s = A[ranks].sum(0)
    s[flagB[U]] = -np.inf
    i = np.argsort(-s, kind="stable")[:M]
    assert np.isfinite(s[i]).all(), "fewer than M columns of U outside B_t"
    return [[int(U[x] // W), int(U[x] % W)] for x in i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, help="E3's step dir (e3/<pole>.npz and metrics.json)")
    a = ap.parse_args()
    bank = pathlib.Path(a.bank)
    e3, ward, e1 = json.loads(E3_ITEMS.read_text()), json.loads(WARD.read_text()), json.loads(E1_ITEMS.read_text())
    assert ward["inputs"]["items_sha256"] == sha256(E3_ITEMS) and ward["reader_check"]["pass"], "partitions_ward.json is not from these items or failed its check"
    hb = json.loads(E1_BT.read_text())
    assert hb["t"] == "T_15" and hb["count"] == len(hb["members"]) == 3412 and hb["n_up"] == 31, (hb["t"], hb["count"])
    W_ = 11008
    flagB = np.zeros(hb["n_up"] * W_, bool)
    for l, k, _ in hb["members"]:
        flagB[int(l) * W_ + int(k)] = True

    cases, no_case = [], []
    for p in e3["poles"]:
        r = ward["poles"][p["pole"]]
        if r["excluded"]:
            continue
        assert r["doc"] == [c["doc"] for c in p["contexts"]] and [c["rank"] for c in p["contexts"]] == list(range(N_CTX)), p["pole"]
        q = sides(r["W"], p["contexts"])
        if len(q) < 2:
            no_case.append({"pole": p["pole"], "n_qualifying": len(q)})
            continue
        cases.append({"pole": p["pole"], "layer": p["layer"], "neuron": p["neuron"], "sign": p["sign"], "band": p["band"], "sources": p["sources"],
                      "cluster_bank": p["cluster_bank"], "k_W": int(max(r["W"]) + 1), "n_qualifying": len(q),
                      "A": side_record(q[0], p["contexts"]), "B": side_record(q[1], p["contexts"])})

    spec10 = sorted({f.name.split("__")[0] for f in SPEC10_FALLS.glob("*.npz")})
    cand = sorted([c for c in cases if c["pole"] in spec10], key=lambda c: (c["layer"], c["pole"]))
    assert len(cand) >= N_KNOWN, len(cand)
    known, bank_files = [], []
    for i in np.round(np.linspace(0, len(cand) - 1, N_KNOWN)).astype(int):
        c = cand[i]
        f = bank / "e3" / f"{c['pole']}.npz"
        with np.load(f) as z:
            assert str(z["pole"]) == c["pole"] and np.array_equal(z["tok"], [x["tok"] for x in e3["poles"][[q["pole"] for q in e3["poles"]].index(c["pole"])]["contexts"]])
            D = bank_top(z, c["A"]["ranks"], flagB)
            Dr = bank_top(z, [N_CTX - 1 - r for r in c["A"]["ranks"]], flagB)
        known.append({"pole": c["pole"], "D_bank": D, "D_bank_reversed": Dr, "overlap_bank_vs_reversed": len({tuple(x) for x in D} & {tuple(x) for x in Dr}) / M,
                      "bank": rel(f), "bank_sha256": sha256(f)})
        bank_files.append(f)
    known_set = {k["pole"] for k in known}
    by_pole = {c["pole"]: c for c in cases}
    cases = [by_pole[k["pole"]] for k in known] + [c for c in cases if c["pole"] not in known_set]
    sample = sorted(np.random.default_rng(SEED).choice([c["pole"] for c in cases], N_SAMPLE, replace=False).tolist())

    cnt = lambda f: dict(sorted(collections.Counter(f(c) for c in cases).items()))
    q = lambda xs: [float(x) for x in np.quantile(xs, [0, .25, .5, .75, 1])]
    counts = {"cases": len(cases), "neurons": len({c["pole"][:-1] for c in cases}), "by_band": cnt(lambda c: c["band"]),
              "by_layer": {str(k): v for k, v in cnt(lambda c: c["layer"]).items()}, "poles_with_ward": sum(not r["excluded"] for r in ward["poles"].values()),
              "poles_without_two_sides": len(no_case), "poles_by_n_qualifying": dict(sorted(collections.Counter([x["n_qualifying"] for x in no_case] + [c["n_qualifying"] for c in cases]).items())),
              "side_A_n_quantiles": q([len(c["A"]["ranks"]) for c in cases]), "side_B_n_quantiles": q([len(c["B"]["ranks"]) for c in cases]),
              "captures": sum(len(c["A"]["ranks"]) + len(c["B"]["ranks"]) for c in cases), "contexts_read_A": sum(len(c["A"]["ranks"]) for c in cases),
              "known_cases": len(known), "known_candidates_on_spec10_poles": len(cand),
              "sides_sharing_a_document": sum(bool(set(c["A"]["doc"]) & set(c["B"]["doc"])) for c in cases)}
    inputs = [E3_ITEMS, WARD, E1_BT, E1_ITEMS, bank / "metrics.json", *bank_files]
    rules = {"partition": "Ward linkage on the L2-normalized masked driver vectors, k = |C| (driver_partition.py --linkage ward; equal to the reader's "
                          "recount_e3.py on all 351 poles)",
             "sides": f"per Ward cluster the first context of each document in rank order; qualifies with >= {MIN_SIDE}; side = the first {CAP} by rank; "
                      "A = the largest qualifying cluster by raw size (ties: smaller first rank), B the second; one case per pole",
             "known": f"{N_KNOWN} cases on SPEC10 T_15 poles at round(linspace) indices of those cases sorted by (layer, pole); D'_bank(A) = top {M} of the "
                      "E3 bank's A_U summed over A's ranks, E1's B_t removed; failing input the reversed ranks (49 - r)",
             "B_t": "E1's T_15 high_background.json; the job recomputes it and asserts equality",
             "order": "the known cases first in known_cases order, then the rest in e3_items.json pole order", "samples": f"{N_SAMPLE} cases, numpy default_rng({SEED})"}
    obj = {"spec": "studies/instruments/SPEC_instruments.md §6 and amendment 40 (E4 under the Ward partition, exploratory)",
           "script": "studies/instruments/scripts/build_items_e4.py", "t": "T_15", "grid": "t15_step1413814", "revision": "stage1-step1413814",
           "m": M, "cap": CAP, "min_side": MIN_SIDE, "rules": rules, "counts": counts, "sources_sha256": {rel(p): sha256(p) for p in inputs},
           "corpus": e3["corpus"], "sources": {"grid": e1["sources"]["grid"]},
           "B_t": {"path": rel(E1_BT), "sha256": sha256(E1_BT), "cut": hb["cut"], "count": hb["count"], "n_up": hb["n_up"], "members": hb["members"]},
           "B_t_spec4": {"path": e3["B_t"]["path"], "sha256": e3["B_t"]["sha256"], "members": e3["B_t"]["members"]},
           "known": e1["known"], "known_cases": known, "sample_cases": sample, "no_case": no_case, "cases": cases}
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    OUT.write_bytes(body)
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("known cases:", " ".join(f"{k['pole']}(bank vs reversed {k['overlap_bank_vs_reversed']:.2f})" for k in known))
    print("sample cases:", " ".join(sample))
    print("sha256", hashlib.sha256(body).hexdigest())
    print("E4_ITEMS_OK", f"{len(cases)} cases on {counts['neurons']} neurons; by band {counts['by_band']}")


if __name__ == "__main__":
    main()
