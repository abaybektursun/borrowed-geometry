"""INSTRUMENTS E3r verdict: gate coh and rule R3 (H_read; studies/instruments/SPEC_instruments.md §5.3, §5.4; After freeze 0b). Offline, 0 GPU,
0 API. Run once on the collected batch.

    <harvest venv python> studies/instruments/scripts/verdict_e3r.py                            # results/e3r/{keys,explain} -> results/e3r/verdict_e3r.json
    <harvest venv python> studies/instruments/scripts/verdict_e3r.py --failing-input permuted   # gate coh must fail
    --explain, --keys, --requests, --items, --out name other files (the dry run: --explain results/e3r/dryrun/explain --out results/e3r/dryrun/out).

Reads the responses neurons_llm collect-batch writes (responses/inst3r-coherence.jsonl and .declined.jsonl) with verdict_e0.labels (imported). A
decline (a refusal) is not a label: it is in the gate's denominator and a declined set is not coherent.
Known number first: E0's gate counts recomputed from E0's bank with the same reader and gate code (same-token 20 of 30 coherent, mixed 28 of 30
mixed), and Result 19 from SPEC3 Stage 1's bank (verdict_e0.known_number), whose J labels are clusterer labels here.
Gate coh: at least 0.85 of the 30 same_doc sets (same token, same document; the control adopted after E0b) labelled coherent and at least 0.85 of the
30 mixed sets labelled mixed, declines in the denominator. Failing input "permuted": this batch's answered labels permuted together with E0's 1,186
collected labels (judge_verdict.permuted over the union, seed 0, as E0b), this batch's ids read; the gate must fail. The permutation within this
batch alone is printed as the room check.
Clusterer labels (not re-sent): each pole's C clusters with at least 6 contexts, labelled by E0's batch or SPEC3's J batch (e3r_items.json
clusterer_sets, label ids checked against the banks' passages by the items builder).
Rule R3 (H_read): a pole's share is the mean over its sets of [labelled coherent]; D = mean over poles with sets of both kinds of (driver share -
clusterer share); bootstrap over poles, 2,000 draws, seed 0, 95% percentile interval. Interval above +0.10 -> driver sets more readable; entirely
below -0.10 -> driver sets less readable; otherwise not separated. Cancelled if gate coh fails. The median of the per-pole differences is reported
beside the mean (amendments 2 and 25 read means of small fractions).
Reported, deciding nothing: R3's difference per band; driver-set shares by band, for sets that coincide with a C cluster (Jaccard >= 0.5) and those
that do not, by cluster-size tercile, by the number of distinct marked-token strings in the read set (1, 2 to 3, 4 or more; clusterer sets beside);
the identity pairs (driver sets whose passages equal a clusterer set's): label agreement with the bank's label.
Exit codes: 0 full read; 4 R3 cancelled (gate coh failed; with --failing-input the expected outcome); 5 incomplete bank; 1 a failing input that does
not fail; 3 a known number that does not reproduce.
Samples: <out>/samples/e3r.jsonl: per band the first driver set by id labelled coherent and the first labelled otherwise, the first same_doc and
the first mixed control by id: passages as rendered, marked tokens, the reader's label and sentence.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import verdict_e0 as V0  # noqa: E402
import build_items_e0b as BB  # noqa: E402

JV = V0.JV
BATCH = "inst3r-coherence"
INST = REPO / "studies/instruments"
E3R, E0 = INST / "results/e3r", INST / "results/e0"
GROUPS = (("same_doc", "coherent"), ("mixed", "mixed"))
LINE, N_BOOT, SEED = 0.10, 2000, 0
KNOWN_E0 = {"same_token": [20, 30], "mixed": [28, 30]}
BANDS = ("low", "deep")
READ = {"more": "driver sets more readable", "less": "driver sets less readable", "none": "not separated"}
PRED = {"driver": 0.25, "clusterer": 0.18}


def tok_bin(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def known_e0() -> dict:
    keys = V0.read_jsonl(E0 / "keys/inst0-coherence.jsonl")
    ans, _ = V0.labels(E0 / "explain", keys, "inst0-coherence")
    lab = {k["id"]: ans.get(k["id"], "declined") for k in keys}
    g = JV.control_gate(keys, lab, V0.GROUPS, lambda kind, n: n == JV.N_CONTROL)
    got = {kind: [g[kind]["labelled_as_constructed"], g[kind]["n"]] for kind, _ in V0.GROUPS}
    return {"want": KNOWN_E0, "got": got, "reproduces": got == KNOWN_E0, "artifact": [str(E0 / "keys/inst0-coherence.jsonl"),
                                                                                        str(E0 / "explain/responses/inst0-coherence.jsonl")]}


def clusterer_rows(items: dict) -> list:
    """Every clusterer set of e3r_items.json with its label from E0's or SPEC3's bank (a decline is not coherent)."""
    bank = {}
    for frm, explain, keys_path, batch in (("e0", E0 / "explain", E0 / "keys/inst0-coherence.jsonl", "inst0-coherence"),
                                           ("spec3", V0.PHASE0 / "explain", V0.PHASE0 / "keys/reuse3-coherence.jsonl", "reuse3-coherence")):
        keys = V0.read_jsonl(keys_path)
        ans, _ = V0.labels(explain, keys, batch)
        bank[frm] = {k["id"]: ans.get(k["id"], "declined") for k in keys}
    band = {s["pole"]: s["band"] for s in items["sets"]}
    rows = []
    for p, cl in sorted(items["clusterer_sets"].items()):
        for x in cl:
            lab = bank[x["label_from"]][x["label_id"]]
            rows.append({"pole": p, "band": band[p], "set_id": x["set_id"], "label_from": x["label_from"], "label_id": x["label_id"],
                         "n_contexts": x["n_contexts"], "n_distinct_token_strings": x["n_distinct_token_strings"], "label": lab, "coherent": lab == "coherent"})
    return rows


def paired(drv: list, clu: list) -> dict:
    """Mean over poles with both kinds of (driver share - clusterer share); bootstrap over poles, 2,000 draws, seed 0."""
    d, c = V0.pole_shares(drv), V0.pole_shares(clu)
    poles = sorted(set(d) & set(c))
    ds, cs = np.array([d[p] for p in poles]), np.array([c[p] for p in poles])
    diff = ds - cs
    idx = np.random.default_rng(SEED).integers(0, len(poles), (N_BOOT, len(poles)))
    lo, hi = V0.pct(diff[idx].mean(1))
    return {"value": float(diff.mean()), "lo": lo, "hi": hi, "median": float(np.median(diff)), "n_poles": len(poles),
            "driver": {"share": float(ds.mean()), "ci": V0.pct(ds[idx].mean(1))}, "clusterer": {"share": float(cs.mean()), "ci": V0.pct(cs[idx].mean(1))},
            "poles_driver_only": sorted(set(d) - set(c)), "poles_clusterer_only": sorted(set(c) - set(d)),
            "reading": READ["more"] if lo > LINE else READ["less"] if hi < -LINE else READ["none"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", default=str(E3R / "explain"))
    ap.add_argument("--keys", default=str(E3R / "keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--requests", default=str(E3R / "explain/requests" / f"{BATCH}.jsonl"))
    ap.add_argument("--items", default=str(INST / "inputs/e3r_items.json"))
    ap.add_argument("--out", default=str(E3R))
    ap.add_argument("--failing-input", choices=("permuted",), default=None)
    a = ap.parse_args()
    explain, keys_path, req_path = pathlib.Path(a.explain), pathlib.Path(a.keys), pathlib.Path(a.requests)
    out = pathlib.Path(a.out) / ("failing_input_permuted" if a.failing_input else "")

    # ------------------------------------------------------------------ known numbers
    K0, K19 = known_e0(), V0.known_number()
    print(f"KNOWN E0's gate recounted from E0's bank: {K0['got']} (want {K0['want']}) -> {'reproduces' if K0['reproduces'] else 'DOES NOT REPRODUCE'}")
    print(f"KNOWN Result 19 recount from SPEC3 Stage 1's bank: {K19['got']} -> {'reproduces' if K19['reproduces'] else 'DOES NOT REPRODUCE'}")
    if not (K0["reproduces"] and K19["reproduces"]):
        sys.exit(3)

    # ------------------------------------------------------------------ completeness and labels
    keys = V0.read_jsonl(keys_path)
    items = json.loads(pathlib.Path(a.items).read_text())
    assert len({k["id"] for k in keys}) == len(keys), "duplicate key ids"
    assert sorted(k["set_id"] for k in keys if k["kind"] == "real") == sorted(s["set_id"] for s in items["sets"]), "keys and items differ"
    resp_path, decl_path = explain / "responses" / f"{BATCH}.jsonl", explain / "responses" / f"{BATCH}.declined.jsonl"
    seen = {r["id"] for r in V0.read_jsonl(resp_path)} if resp_path.exists() else set()
    seen |= {r["id"] for r in V0.read_jsonl(decl_path)} if decl_path.exists() else set()
    missing = {k["id"] for k in keys} - seen
    if missing:
        print(f"BANK_INCOMPLETE: {len(missing)} of {len(keys)} items neither answered nor declined in {resp_path.parent}, e.g. {sorted(missing)[:3]}")
        sys.exit(5)
    answered, declined = V0.labels(explain, keys, BATCH)
    responses = V0.read_jsonl(resp_path)
    why = {r["id"]: json.loads(r["text"])["why"] for r in responses}
    room = None
    if a.failing_input:
        alone = JV.permuted(answered)
        room = JV.control_gate(keys, {k["id"]: alone.get(k["id"], "declined") for k in keys}, GROUPS, lambda kind, n: n == JV.N_CONTROL)
        e0_keys = V0.read_jsonl(E0 / "keys/inst0-coherence.jsonl")
        e0_ans, _ = V0.labels(E0 / "explain", e0_keys, "inst0-coherence")
        assert not set(e0_ans) & set(answered)
        union = JV.permuted({**e0_ans, **answered})
        answered = {i: union[i] for i in answered}
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}

    # ------------------------------------------------------------------ gate coh
    gate = JV.control_gate(keys, lab, GROUPS, lambda kind, n: n == JV.N_CONTROL)
    gate["rule"] = ("at least 0.85 of the same_doc sets labelled coherent and 0.85 of the mixed sets labelled mixed, declines in the denominator "
                    "(SPEC_instruments §5.3; the same_doc control adopted after E0b)")
    for kind, want in GROUPS:
        gate[kind]["ci"] = V0.control_ci(keys, lab, kind, want)
        gate[kind]["coherent_share"] = gate[kind]["counts"].get("coherent", 0) / gate[kind]["n"]
        gate[kind]["coherent_ci"] = V0.control_ci(keys, lab, kind, "coherent")
        gate[kind]["by_band"] = {b: {"labelled_as_constructed": sum(lab[k["id"]] == want for k in keys if k["kind"] == kind and k["band"] == b),
                                     "n": sum(k["kind"] == kind and k["band"] == b for k in keys)} for b in BANDS}

    # ------------------------------------------------------------------ rows, shares, R3
    drv = [{**k, "label": lab[k["id"]], "coherent": lab[k["id"]] == "coherent"} for k in keys if k["kind"] == "real"]
    clu = clusterer_rows(items)
    cuts = [float(x) for x in np.quantile([r["n_contexts"] for r in drv], [1 / 3, 2 / 3])]
    tercile = lambda n: "t0" if n <= cuts[0] else "t1" if n <= cuts[1] else "t2"
    shares = {"driver_band": {b: V0.group([r for r in drv if r["band"] == b]) for b in BANDS},
              "clusterer_band": {b: V0.group([r for r in clu if r["band"] == b]) for b in BANDS},
              "driver_coincides": {name: V0.group([r for r in drv if r["coincides"] == v]) for name, v in (("coincides", True), ("does_not", False))},
              "driver_size_tercile": {t: V0.group([r for r in drv if tercile(r["n_contexts"]) == t]) for t in ("t0", "t1", "t2")},
              "driver_size_tercile_cuts": {"n_contexts_cuts": cuts, "rule": "t0: n <= cut 1; t1: cut 1 < n <= cut 2; t2: n > cut 2 (the V cluster's uncapped size)"},
              "driver_distinct_tokens": {t: V0.group([r for r in drv if tok_bin(r["n_distinct_token_strings"]) == t]) for t in ("1", "2-3", "4+")},
              "clusterer_distinct_tokens": {t: V0.group([r for r in clu if tok_bin(r["n_distinct_token_strings"]) == t]) for t in ("1", "2-3", "4+")},
              "driver_all": V0.group(drv), "clusterer_all": V0.group(clu)}
    clu_by_set = {r["set_id"]: r for r in clu}
    ident = [{"id": r["id"], "set_id": r["set_id"], "clusterer_set": r["identical_read_set"], "driver_label": r["label"],
              "clusterer_label": clu_by_set[r["identical_read_set"]]["label"], "clusterer_label_from": clu_by_set[r["identical_read_set"]]["label_from"]}
             for r in drv if r["identical_read_set"]]
    identity = {"what": "driver sets whose 12 read passages equal a clusterer set's: this batch's label against the bank's label on the same request text",
                "n": len(ident), "agree": sum(x["driver_label"] == x["clusterer_label"] for x in ident),
                "driver_coherent": sum(x["driver_label"] == "coherent" for x in ident), "clusterer_coherent": sum(x["clusterer_label"] == "coherent" for x in ident),
                "pairs": ident}
    if gate["pass"]:
        R3 = paired(drv, clu)
        R3["by_band"] = {b: paired([r for r in drv if r["band"] == b], [r for r in clu if r["band"] == b]) for b in BANDS}
        R3.update({"line": LINE, "n_boot": N_BOOT, "seed": SEED,
                   "rule": "D = mean over poles with sets of both kinds of (driver share - clusterer share), a pole's share the mean of [labelled "
                           "coherent] over its sets; bootstrap over poles, 2,000 draws, seed 0, 95% percentile; interval above +0.10 -> driver sets "
                           "more readable, entirely below -0.10 -> less readable, otherwise not separated (SPEC_instruments §5.4 R3)"})
    else:
        R3 = {"reading": "cancelled", "why": "gate coh failed: the reader's labels are not used (SPEC_instruments §5.3)"}
    d_pole, c_pole = V0.pole_shares(drv), V0.pole_shares(clu)
    per_pole = [{"pole": p, "band": next(r["band"] for r in drv if r["pole"] == p), "n_driver_sets": sum(r["pole"] == p for r in drv),
                 "driver_share": d_pole[p], "n_clusterer_sets": sum(r["pole"] == p for r in clu), "clusterer_share": c_pole.get(p)} for p in sorted(d_pole)]
    preds = [{"row": "coherent share, driver sets (§5.5, stated before E0 in the job unit)", "predicted": PRED["driver"], "observed": R3.get("driver", {}).get("share")},
             {"row": "coherent share, clusterer sets (§5.5)", "predicted": PRED["clusterer"], "observed": R3.get("clusterer", {}).get("share")},
             {"row": "R3 D", "refuting_observation": "interval above 0.10 or below -0.10 (H_read)", "observed": [R3["value"], R3["lo"], R3["hi"]] if "value" in R3 else None,
              "reading": R3["reading"]}]
    V = {"mode": "failing input: this batch's labels permuted together with E0's collected labels, seed 0" if a.failing_input else "as collected",
         "inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined),
                    "response_models": dict(collections.Counter(r["model"] for r in responses)),
                    "label_counts_by_kind": {kind: dict(collections.Counter(lab[k["id"]] for k in keys if k["kind"] == kind)) for kind in ("real", "same_doc", "mixed")},
                    "clusterer_label_counts_by_source": {f: dict(collections.Counter(r["label"] for r in clu if r["label_from"] == f)) for f in ("e0", "spec3")},
                    "artifact": {str(p): V0.sha256(p) for p in (keys_path, resp_path, req_path, pathlib.Path(a.items)) + ((decl_path,) if decl_path.exists() else ())}},
         "known_number": {"e0_gate": K0, "result19": K19}, "gate_coh": gate, "R3": R3, "shares": shares, "identity": identity, "predictions": preds,
         **({"room_check_permuted_within_batch": room} if room else {}), "per_pole": per_pole,
         "driver_sets": [{k: r[k] for k in ("id", "set_id", "pole", "band", "n_contexts", "n_distinct_token_strings", "coincides", "identical_read_set", "label")} for r in drv],
         "controls": [{k: x.get(k) for k in ("id", "kind", "band", "from_sets", "pole", "token_string")} | {"label": lab[x["id"]]} for x in keys if x["kind"] != "real"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e3r.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    requests = {r["id"]: r for r in V0.read_jsonl(req_path)}
    picks = []
    for b in BANDS:
        ks = sorted((k for k in keys if k["kind"] == "real" and k["band"] == b), key=lambda k: k["id"])
        picks += [k for k in (next((k for k in ks if lab[k["id"]] == "coherent"), None), next((k for k in ks if lab[k["id"]] != "coherent"), None)) if k]
    picks += [min((k for k in keys if k["kind"] == kind), key=lambda k: k["id"]) for kind, _ in GROUPS]
    samples = [{"id": k["id"], "kind": k["kind"], "band": k["band"], "pole": k.get("pole"), "set_id": k.get("set_id"), "from_sets": k.get("from_sets"),
                "passages_as_rendered": BB.split_passages(requests[k["id"]]["user"]), "marked_tokens": k["token_strings"], "doc": k["doc"], "tok": k["tok"],
                "label": lab[k["id"]], "why": why.get(k["id"]), "decline": declined.get(k["id"])} for k in picks]
    for s in samples:
        assert len(s["passages_as_rendered"]) == len(s["marked_tokens"]), s["id"]
    (out / "samples").mkdir(exist_ok=True)
    (out / "samples" / "e3r.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8")

    # ------------------------------------------------------------------ report
    print(f"MODE {V['mode']}; {len(keys)} items, {len(answered)} answered, {len(declined)} declined; response models {V['inputs']['response_models']}")
    for kind, _ in GROUPS:
        g = gate[kind]
        print(f"GATE coh {kind}: {g['labelled_as_constructed']} of {g['n']} labelled {g['constructed']} ({g['share']:.3f}, declined {g['declined']}) "
              f"-> {'pass' if g['pass'] else 'FAIL'}")
    for name in ("driver_band", "clusterer_band", "driver_coincides", "driver_size_tercile", "driver_distinct_tokens", "clusterer_distinct_tokens"):
        print(f"shares {name}: " + "; ".join(f"{k} {v['k_coherent']}/{v['n_sets']} ({v['set_share']:.3f}), pole mean {v['pole_mean_share']:.3f} over "
                                             f"{v['n_poles']}" for k, v in shares[name].items()))
    print(f"IDENTITY {identity['n']} driver sets equal to a clusterer set: {identity['agree']} labels agree; coherent {identity['driver_coherent']} "
          f"(this batch) against {identity['clusterer_coherent']} (bank)")
    if "value" in R3:
        bb = "; ".join(f"{b} {R3['by_band'][b]['value']:+.3f} [{R3['by_band'][b]['lo']:+.3f}, {R3['by_band'][b]['hi']:+.3f}] over {R3['by_band'][b]['n_poles']}"
                       for b in BANDS)
        print(f"RULE R3: driver - clusterer coherent share {R3['value']:+.3f} [{R3['lo']:+.3f}, {R3['hi']:+.3f}] over {R3['n_poles']} poles (driver "
              f"{R3['driver']['share']:.3f}, clusterer {R3['clusterer']['share']:.3f}; median {R3['median']:+.3f}; lines +-{LINE}) -> {R3['reading']}; by band {bb}")
    else:
        print(f"RULE R3: cancelled ({R3['why']})")
    print("VERDICT_E3R", out / "verdict_e3r.json")
    if a.failing_input:
        print(f"ROOM CHECK labels permuted within this batch only: same_doc {room['same_doc']['share']:.3f}, mixed {room['mixed']['share']:.3f} -> "
              f"{'pass' if room['pass'] else 'fail'}")
        if gate["pass"]:
            print("BROKEN: the permuted labels passed gate coh")
            sys.exit(1)
        print("FAILING_INPUT permuted: gate coh failed, as it must; R3 cancelled")
        sys.exit(4)
    sys.exit(0 if gate["pass"] else 4)


if __name__ == "__main__":
    main()
