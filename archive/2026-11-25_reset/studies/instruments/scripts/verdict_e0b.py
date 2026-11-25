"""INSTRUMENTS E0b verdict (SPEC_instruments.md, "After freeze 0: E0 unblinded", E0b rules (i) and (ii)). Offline, 0 GPU, 0 API. Run once on the
collected batch.

    <harvest venv python> studies/instruments/scripts/verdict_e0b.py                            # results/e0b/{keys,explain} -> results/e0b/verdict_e0b.json
    <harvest venv python> studies/instruments/scripts/verdict_e0b.py --failing-input permuted   # both rules must fail
    --explain, --keys, --requests, --out name other files (the dry run: --explain results/e0b/dryrun/explain --out results/e0b/dryrun/out).

Reads the responses neurons_llm collect-batch writes (responses/inst0b-retest.jsonl and .declined.jsonl) with verdict_e0.labels (imported). A decline
(a refusal) is not a label and counts as not coherent in both rules.
Known number first: SPEC3 Stage 1's own labels on the same 30 group i sets, read with the same reader, must give 27 of 30 coherent.
Rule (i), group i (SPEC3's 30 same-token sets re-sent verbatim): at least 25 of 30 labelled coherent -> "reader stable"; otherwise "reader drifted;
  E3's reader stage cancelled".
Rule (ii), group ii (30 same-token, same-document sets from the E0 pool): share labelled coherent at least 0.85 -> "construction adopted"; otherwise
  "E3's reader stage cancelled".
E3's reader stage proceeds under the same-document positive control only when both rules pass.
Failing input "permuted": every set in this batch is constructed coherent, so a permutation of this batch's labels alone keeps each group's expected
  share and cannot fail (printed as the room check). The failing input permutes this batch's answered labels together with E0's 1,186 collected
  labels (judge_verdict.permuted over the union, seed 0) and reads this batch's ids; both rules must then fail.
Exit codes: 0 both rules read (with --failing-input: both failed, as they must); 5 incomplete bank; 1 a failing input that did not fail; 3 a known
number that does not reproduce.
Samples: <out>/samples/e0b.jsonl, per group the first set by id labelled coherent and the first labelled otherwise: passages as rendered, the marked
tokens, the reader's label and sentence.
"""
import argparse
import collections
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import verdict_e0 as V0  # noqa: E402
import build_items_e0b as BB  # noqa: E402

JV = V0.JV
BATCH = "inst0b-retest"
E0B = REPO / "studies/instruments/results/e0b"
E0 = REPO / "studies/instruments/results/e0"
LINE_I, LINE_II, N_GROUP = 25, 0.85, 30
KNOWN_SPEC3 = (27, 30)
READ_I = {True: "reader stable", False: "reader drifted; E3's reader stage cancelled"}
READ_II = {True: "construction adopted", False: "E3's reader stage cancelled"}
PRED = {"i": "26 [23, 29] of 30", "ii": "0.93 [0.83, 1.00]"}


def rules(keys: list, lab: dict) -> dict:
    g = {x: [k for k in keys if k["group"] == x] for x in ("i", "ii")}
    assert len(g["i"]) == len(g["ii"]) == N_GROUP, {x: len(v) for x, v in g.items()}
    c = {x: collections.Counter(lab[k["id"]] for k in v) for x, v in g.items()}
    k1, k2 = c["i"]["coherent"], c["ii"]["coherent"]
    r1 = {"k_coherent": k1, "n": N_GROUP, "declined": c["i"]["declined"], "counts": dict(c["i"]), "line": f"at least {LINE_I} of {N_GROUP}",
          "pass": k1 >= LINE_I, "reading": READ_I[k1 >= LINE_I], "predicted": PRED["i"]}
    r2 = {"k_coherent": k2, "n": N_GROUP, "share": k2 / N_GROUP, "declined": c["ii"]["declined"], "counts": dict(c["ii"]), "line": f"share at least {LINE_II}",
          "pass": k2 / N_GROUP >= LINE_II, "reading": READ_II[k2 / N_GROUP >= LINE_II], "predicted": PRED["ii"],
          "by_band": {b: {"k_coherent": sum(lab[k["id"]] == "coherent" for k in g["ii"] if k["band"] == b), "n": sum(k["band"] == b for k in g["ii"])}
                      for b in ("low", "deep")}}
    e3 = "proceeds; positive control: same token, same document" if r1["pass"] and r2["pass"] else \
         "cancelled (" + " and ".join(x for x, r in (("rule i", r1), ("rule ii", r2)) if not r["pass"]) + " failed)"
    return {"rule_i": r1, "rule_ii": r2, "e3_reader_stage": e3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", default=str(E0B / "explain"))
    ap.add_argument("--keys", default=str(E0B / "keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--requests", default=str(E0B / "explain/requests" / f"{BATCH}.jsonl"))
    ap.add_argument("--out", default=str(E0B))
    ap.add_argument("--failing-input", choices=("permuted",), default=None)
    a = ap.parse_args()
    explain, keys_path, req_path = pathlib.Path(a.explain), pathlib.Path(a.keys), pathlib.Path(a.requests)
    out = pathlib.Path(a.out) / ("failing_input_permuted" if a.failing_input else "")
    keys = V0.read_jsonl(keys_path)
    assert len({k["id"] for k in keys}) == len(keys) == 2 * N_GROUP, len(keys)

    # ------------------------------------------------------------------ known number: SPEC3's own labels on the group i sets
    p0_keys = V0.read_jsonl(V0.PHASE0 / "keys/reuse3-coherence.jsonl")
    p0_ans, _ = V0.labels(V0.PHASE0 / "explain", p0_keys, "reuse3-coherence")
    spec3_lab = {k["spec3_id"]: p0_ans.get(k["spec3_id"], "declined") for k in keys if k["group"] == "i"}
    got = (sum(v == "coherent" for v in spec3_lab.values()), len(spec3_lab))
    print(f"KNOWN SPEC3 Stage 1's labels on the 30 group i sets: {got[0]} of {got[1]} coherent (want {KNOWN_SPEC3[0]} of {KNOWN_SPEC3[1]}) -> "
          f"{'reproduces' if got == KNOWN_SPEC3 else 'DOES NOT REPRODUCE'}")
    if got != KNOWN_SPEC3:
        sys.exit(3)

    # ------------------------------------------------------------------ completeness and labels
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
        room = rules(keys, {k["id"]: alone.get(k["id"], "declined") for k in keys})
        e0_keys = V0.read_jsonl(E0 / "keys/inst0-coherence.jsonl")
        e0_ans, _ = V0.labels(E0 / "explain", e0_keys, "inst0-coherence")
        assert not set(e0_ans) & set(answered)
        union = JV.permuted({**e0_ans, **answered})
        answered = {i: union[i] for i in answered}
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    R = rules(keys, lab)

    # ------------------------------------------------------------------ retest agreement, sets against construction, samples
    gi = sorted((k for k in keys if k["group"] == "i"), key=lambda k: k["spec3_id"])
    retest = {"agree": sum(lab[k["id"]] == spec3_lab[k["spec3_id"]] for k in gi), "n": len(gi),
              "table": [{"spec3_id": k["spec3_id"], "id": k["id"], "source": k["source"], "token_string": k["token_string"],
                         "spec3_label": spec3_lab[k["spec3_id"]], "e0b_label": lab[k["id"]]} for k in gi]}
    against = [{"id": k["id"], "group": k["group"], "kind": k["kind"], "band": k["band"], "pole": k["pole"],
                "set": k.get("spec3_id") or k.get("from_set"), "token_strings": sorted(set(k["token_strings"])), "n_docs": len(set(k["doc"])),
                "label": lab[k["id"]], "why": why.get(k["id"]), "decline": declined.get(k["id"], {}).get("reason")}
               for k in sorted(keys, key=lambda k: (k["group"], k["id"])) if lab[k["id"]] != "coherent"]
    requests = {r["id"]: r for r in V0.read_jsonl(req_path)}
    picks = []
    for g in ("i", "ii"):
        ks = sorted((k for k in keys if k["group"] == g), key=lambda k: k["id"])
        picks += [k for k in [next((k for k in ks if lab[k["id"]] == "coherent"), None), next((k for k in ks if lab[k["id"]] != "coherent"), None)] if k]
    samples = [{"id": k["id"], "group": k["group"], "kind": k["kind"], "band": k["band"], "pole": k["pole"], "set": k.get("spec3_id") or k.get("from_set"),
                "passages_as_rendered": BB.split_passages(requests[k["id"]]["user"]), "marked_tokens": k["token_strings"], "doc": k["doc"], "tok": k["tok"],
                "label": lab[k["id"]], "why": why.get(k["id"]), "decline": declined.get(k["id"])} for k in picks]
    for s in samples:
        assert len(s["passages_as_rendered"]) == len(s["marked_tokens"]), s["id"]

    V = {"mode": "failing input: this batch's labels permuted together with E0's collected labels, seed 0" if a.failing_input else "as collected",
         "inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined),
                    "response_models": dict(collections.Counter(r["model"] for r in responses)),
                    "artifact": {str(p): V0.sha256(p) for p in (keys_path, resp_path, req_path) + ((decl_path,) if decl_path.exists() else ())}},
         "known_number": {"what": "SPEC3 Stage 1's labels on the 30 group i sets", "want": KNOWN_SPEC3, "got": got},
         **R, "retest_agreement_with_spec3": retest, "against_construction": against,
         **({"room_check_permuted_within_batch": room} if room else {})}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e0b.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "samples").mkdir(exist_ok=True)
    (out / "samples" / "e0b.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8")

    # ------------------------------------------------------------------ report
    r1, r2 = R["rule_i"], R["rule_ii"]
    print(f"MODE {V['mode']}; {len(keys)} items, {len(answered)} answered, {len(declined)} declined; response models {V['inputs']['response_models']}")
    for x in against:
        print(f"AGAINST group {x['group']} {x['id']} {x['band']} {x['pole']} {x['set']} tokens {x['token_strings']} docs {x['n_docs']}: "
              f"{x['label']} | {x['why'] if x['why'] is not None else x['decline']}")
    print(f"RETEST group i: {retest['agree']} of {retest['n']} labels equal SPEC3 Stage 1's")
    print(f"RULE (i) SPEC3 same-token sets: {r1['k_coherent']} of {r1['n']} coherent (declined {r1['declined']}; line {LINE_I}; predicted {PRED['i']}) "
          f"-> {r1['reading']}")
    print(f"RULE (ii) same-token same-document sets: {r2['k_coherent']} of {r2['n']} coherent, share {r2['share']:.3f} (declined {r2['declined']}; "
          f"low {r2['by_band']['low']['k_coherent']}/{r2['by_band']['low']['n']}, deep {r2['by_band']['deep']['k_coherent']}/{r2['by_band']['deep']['n']}; "
          f"line {LINE_II}; predicted {PRED['ii']}) -> {r2['reading']}")
    print(f"E3 READER STAGE: {R['e3_reader_stage']}")
    print("VERDICT_E0B", out / "verdict_e0b.json")
    if a.failing_input:
        print(f"ROOM CHECK labels permuted within this batch only: rule (i) {room['rule_i']['k_coherent']} of 30 -> {room['rule_i']['reading']}; "
              f"rule (ii) {room['rule_ii']['share']:.3f} -> {room['rule_ii']['reading']}")
        if r1["pass"] or r2["pass"]:
            print("BROKEN: a rule passed on the permuted labels")
            sys.exit(1)
        print("FAILING_INPUT permuted: both rules failed, as they must")
    sys.exit(0)


if __name__ == "__main__":
    main()
