"""INSTRUMENTS E0 verdict (studies/instruments/SPEC_instruments.md §5.2 to §5.5, rule R0). Offline, 0 GPU, 0 API. Run once on the collected batch.

    <harvest venv python> studies/instruments/scripts/verdict_e0.py                            # results/e0/{keys,explain/responses} -> results/e0/verdict_e0.json
    <harvest venv python> studies/instruments/scripts/verdict_e0.py --failing-input permuted   # labels permuted within the batch -> gate coh must fail
    --explain, --keys, --requests, --out name other files (the dry run: --explain results/e0/dryrun/explain --out results/e0/dryrun/out).

Reads the responses neurons_llm collect-batch writes (responses/inst0-coherence.jsonl and .declined.jsonl) with judge_verdict.judge_labels' logic
(copied as labels(), reading lines as neurons_llm does) and judge_verdict.control_gate and .permuted (imported); a decline is not a label (in the
gate's denominator; a declined real set is not coherent).
Known number first: the same reader on SPEC3 Stage 1's banked batch must give same-token 27 of 30 coherent, mixed 30 of 30 mixed, O* jobs with both
halves coherent 20 of 129 (Result 19's 0.155) and J sets 43 of 150.
Gate coh: at least 0.85 of the 30 same-token sets labelled coherent and 0.85 of the 30 mixed sets labelled mixed, declines in the denominator.
Rule R0 (H_depth): a pole's share is the mean over its sets of [labelled coherent]; D = mean pole share of the low band (layers 0 to 3) minus the deep
band (4 to 31); bootstrap over poles within each band, 2,000 draws, seed 0, 95% percentile interval. Interval above 0.15 -> holds; entirely below
0.15 -> refuted; otherwise not separated. Cancelled if gate coh fails. Reported: shares per band, per source, per source and band, per cluster-size
tercile; Result 19's 0.155 and the single-set shares of SPEC3 Stage 1 as references; the §5.5 and §14 prediction rows.
Exit codes: 0 full read; 4 a cancelled rule (gate coh failed; with --failing-input this is the expected outcome); 5 incomplete bank; 1 a failing
input that does not fail; 3 a known number that does not reproduce.
Samples: <out>/samples/e0.jsonl, 6 sets (per band the first real set by id labelled coherent and the first labelled mixed, the first same-token and
the first mixed control by id): the passages as rendered in the request, the marked tokens, the reader's label and sentence.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import judge_verdict as JV  # noqa: E402

BATCH = "inst0-coherence"
E0 = REPO / "studies/instruments/results/e0"
PHASE0 = REPO / "studies/reuse/results/phase0/coherence"
KNOWN = {"same_token_coherent": (27, 30), "mixed_mixed": (30, 30), "O_star_both_halves_coherent": (20, 129), "J_coherent": (43, 150)}
LINE, N_BOOT, SEED = 0.15, 2000, 0
RESULT19_DEEP = 0.155
BANDS = ("low", "deep")
GROUPS = (("same_token", "coherent"), ("mixed", "mixed"))


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def read_jsonl(p) -> list:
    """One JSON object per newline-terminated line, as neurons_llm.read_jsonl reads (file iteration). judge_verdict.read_jsonl uses str.splitlines,
    which also splits at U+2029, U+2028 and U+0085; E0's requests hold U+2029 inside passages, and a reader's sentence may quote one."""
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def labels(explain: pathlib.Path, keys: list, batch: str) -> tuple[dict, dict]:
    """judge_verdict.judge_labels with the reader above: {id: label} answered, {id: decline row} declined; every key id in exactly one."""
    answered = {}
    for r in read_jsonl(explain / "responses" / f"{batch}.jsonl"):
        obj = json.loads(r["text"])
        assert obj["label"] in JV.COH_LABELS and isinstance(obj.get("why"), str), (r["id"], obj)
        assert r["id"] not in answered, r["id"]
        answered[r["id"]] = obj["label"]
    dp = explain / "responses" / f"{batch}.declined.jsonl"
    declined = {r["id"]: r for r in read_jsonl(dp)} if dp.exists() else {}
    ids = {k["id"] for k in keys}
    assert set(answered) <= ids and set(declined) <= ids, "a response id is not in the keys"
    assert not set(answered) & set(declined), sorted(set(answered) & set(declined))[:5]
    missing = ids - set(answered) - set(declined)
    assert not missing, f"BATCH_INCOMPLETE: {len(missing)} items neither answered nor declined, e.g. {sorted(missing)[:3]}"
    return answered, declined


def known_number() -> dict:
    """Result 19 recounted from SPEC3 Stage 1's banked batch with the reader and gate this script uses."""
    keys = read_jsonl(PHASE0 / "keys/reuse3-coherence.jsonl")
    answered, declined = labels(PHASE0 / "explain", keys, "reuse3-coherence")
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    gate = JV.control_gate(keys, lab, GROUPS, lambda kind, n: n == JV.N_CONTROL)
    halves = collections.defaultdict(list)
    for k in keys:
        if k["kind"] == "ceiling_half":
            halves[k["source"]].append(lab[k["id"]])
    js = [lab[k["id"]] for k in keys if k["kind"] == "J"]
    got = {"same_token_coherent": (gate["same_token"]["labelled_as_constructed"], gate["same_token"]["n"]),
           "mixed_mixed": (gate["mixed"]["labelled_as_constructed"], gate["mixed"]["n"]),
           "O_star_both_halves_coherent": (sum(h == ["coherent", "coherent"] for h in halves.values()), len(halves)),
           "J_coherent": (js.count("coherent"), len(js))}
    half_labels = [x for h in halves.values() for x in h]
    single = {"ceiling_half_sets": (half_labels.count("coherent"), len(half_labels)), "J_sets": got["J_coherent"],
              "all_real_sets": (half_labels.count("coherent") + js.count("coherent"), len(half_labels) + len(js))}
    return {"want": KNOWN, "got": got, "reproduces": got == KNOWN, "single_set_shares": {k: {"k": a, "n": b, "share": a / b} for k, (a, b) in single.items()},
            "artifact": [str(PHASE0 / "keys/reuse3-coherence.jsonl"), str(PHASE0 / "explain/responses/reuse3-coherence.jsonl")]}


def pct(x) -> list:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def pole_shares(rows: list) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["pole"]].append(r["coherent"])
    return {p: float(np.mean(by[p])) for p in sorted(by)}


def group(rows: list) -> dict:
    ps = pole_shares(rows)
    k = sum(r["coherent"] for r in rows)
    return {"n_sets": len(rows), "k_coherent": k, "set_share": k / len(rows) if rows else float("nan"), "n_poles": len(ps),
            "pole_mean_share": float(np.mean(list(ps.values()))) if ps else float("nan")}


def r0(real: list) -> dict:
    """D = mean pole share (low) - mean pole share (deep); bootstrap over poles within each band, 2,000 draws, seed 0."""
    low = np.array(list(pole_shares([r for r in real if r["band"] == "low"]).values()))
    deep = np.array(list(pole_shares([r for r in real if r["band"] == "deep"]).values()))
    rng = np.random.default_rng(SEED)
    ml, md = np.empty(N_BOOT), np.empty(N_BOOT)
    for i in range(N_BOOT):
        ml[i] = low[rng.integers(0, low.size, low.size)].mean()
        md[i] = deep[rng.integers(0, deep.size, deep.size)].mean()
    d = float(low.mean() - deep.mean())
    lo, hi = pct(ml - md)
    reading = "holds" if lo > LINE else "refuted" if hi < LINE else "not separated"
    return {"value": d, "lo": lo, "hi": hi, "reading": reading, "low": {"share": float(low.mean()), "ci": pct(ml), "n_poles": int(low.size)},
            "deep": {"share": float(deep.mean()), "ci": pct(md), "n_poles": int(deep.size)}, "line": LINE, "n_boot": N_BOOT, "seed": SEED,
            "rule": "D = mean pole share of coherent sets, low band (layers 0 to 3) minus deep band (4 to 31); bootstrap over poles within each band, "
                    "2,000 draws, seed 0, 95% percentile; interval above 0.15 -> holds, entirely below 0.15 -> refuted, otherwise not separated "
                    "(SPEC_instruments §5.4 R0)"}


def control_ci(keys: list, lab: dict, kind: str, want: str) -> list:
    x = np.array([lab[k["id"]] == want for k in keys if k["kind"] == kind], float)
    rng = np.random.default_rng(SEED)
    return pct([x[rng.integers(0, x.size, x.size)].mean() for _ in range(N_BOOT)])


def passages(user: str) -> list:
    body = user.split("\n\nRecord A:\n", 1)[1]
    return [x[2:] for x in body.splitlines() if x.startswith("- ")]


def samples(keys: list, lab: dict, why: dict, declined: dict, requests: dict) -> list:
    picks = []
    for b in BANDS:
        real = sorted((k for k in keys if k["kind"] == "real" and k["band"] == b), key=lambda k: k["id"])
        for want in ("coherent", "mixed"):
            hit = [k for k in real if lab[k["id"]] == want and k not in picks]
            picks.append(hit[0] if hit else next(k for k in real if k not in picks))
    for kind in ("same_token", "mixed"):
        picks.append(min((k for k in keys if k["kind"] == kind), key=lambda k: k["id"]))
    out = []
    for k in picks:
        ps = passages(requests[k["id"]]["user"])
        assert len(ps) == k["n"], (k["id"], len(ps), k["n"])
        out.append({"id": k["id"], "kind": k["kind"], "constructed": k["constructed"], "band": k["band"], "pole": k.get("pole"), "set_id": k.get("set_id"),
                    "name": k.get("name"), "from_sets": k.get("from_sets"), "passages_as_rendered": ps, "marked_tokens": k["token_strings"],
                    "doc": k["doc"], "tok": k["tok"], "label": lab[k["id"]], "why": why.get(k["id"]), "decline": declined.get(k["id"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", default=str(E0 / "explain"))
    ap.add_argument("--keys", default=str(E0 / "keys" / f"{BATCH}.jsonl"))
    ap.add_argument("--requests", default=str(E0 / "explain/requests" / f"{BATCH}.jsonl"))
    ap.add_argument("--out", default=str(E0))
    ap.add_argument("--failing-input", choices=("permuted",), default=None)
    a = ap.parse_args()
    explain, keys_path, req_path = pathlib.Path(a.explain), pathlib.Path(a.keys), pathlib.Path(a.requests)
    out = pathlib.Path(a.out) / ("failing_input_permuted" if a.failing_input else "")

    # ------------------------------------------------------------------ known number
    K = known_number()
    print(f"KNOWN Result 19 recount from SPEC3 Stage 1's bank: {K['got']} (want {K['want']}) -> {'reproduces' if K['reproduces'] else 'DOES NOT REPRODUCE'}")
    if not K["reproduces"]:
        sys.exit(3)

    # ------------------------------------------------------------------ completeness
    keys = read_jsonl(keys_path)
    assert len({k["id"] for k in keys}) == len(keys), "duplicate key ids"
    resp_path, decl_path = explain / "responses" / f"{BATCH}.jsonl", explain / "responses" / f"{BATCH}.declined.jsonl"
    got = {r["id"] for r in read_jsonl(resp_path)} if resp_path.exists() else set()
    got |= {r["id"] for r in read_jsonl(decl_path)} if decl_path.exists() else set()
    missing = {k["id"] for k in keys} - got
    if missing:
        print(f"BANK_INCOMPLETE: {len(missing)} of {len(keys)} items neither answered nor declined in {resp_path.parent}, e.g. {sorted(missing)[:3]}")
        sys.exit(5)
    answered, declined = labels(explain, keys, BATCH)
    responses = read_jsonl(resp_path)
    why = {r["id"]: json.loads(r["text"])["why"] for r in responses}
    if a.failing_input:
        answered = JV.permuted(answered)
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}

    # ------------------------------------------------------------------ gate coh
    gate = JV.control_gate(keys, lab, GROUPS, lambda kind, n: n == JV.N_CONTROL)
    gate["rule"] = "at least 0.85 of the same-token sets labelled coherent and 0.85 of the mixed sets labelled mixed, declines in the denominator (SPEC3 §3)"
    for kind, want in GROUPS:
        gate[kind]["ci"] = control_ci(keys, lab, kind, want)
        gate[kind]["coherent_share"] = gate[kind]["counts"].get("coherent", 0) / gate[kind]["n"]
        gate[kind]["coherent_ci"] = control_ci(keys, lab, kind, "coherent")

    # ------------------------------------------------------------------ shares and R0
    real = [{**k, "coherent": lab[k["id"]] == "coherent"} for k in keys if k["kind"] == "real"]
    cuts = [float(x) for x in np.quantile([r["n_contexts"] for r in real], [1 / 3, 2 / 3])]
    tercile = lambda n: 0 if n <= cuts[0] else 1 if n <= cuts[1] else 2
    shares = {"band": {b: group([r for r in real if r["band"] == b]) for b in BANDS},
              "source": {s: group([r for r in real if r["source"] == s]) for s in sorted({r["source"] for r in real})},
              "source_band": {f"{s}/{b}": group([r for r in real if (r["source"], r["band"]) == (s, b)])
                              for s in sorted({r["source"] for r in real}) for b in BANDS if any((r["source"], r["band"]) == (s, b) for r in real)},
              "size_tercile": {f"t{t}": group([r for r in real if tercile(r["n_contexts"]) == t]) for t in (0, 1, 2)},
              "size_tercile_cuts": {"n_contexts_cuts": cuts, "rule": "t0: n <= cut 1; t1: cut 1 < n <= cut 2; t2: n > cut 2 (the cluster's uncapped size)"},
              "all": group(real)}
    if gate["pass"]:
        R0 = r0(real)
    else:
        R0 = {"reading": "cancelled", "why": "gate coh failed: the reader's labels are not used (SPEC_instruments §5.3)"}
    preds = [{"row": "E0 low-layer coherent share", "predicted": "0.45 [0.25, 0.65]", "observed": R0.get("low", {}).get("share")},
             {"row": "E0 deeper coherent share", "predicted": "0.15 [0.08, 0.25]", "observed": R0.get("deep", {}).get("share")},
             {"row": "E0 R0 low - deeper", "predicted": "0.30 [0.10, 0.50]", "refuted_when": "difference below 0.15",
              "observed": [R0["value"], R0["lo"], R0["hi"]] if "value" in R0 else None, "reading": R0["reading"]},
             {"row": "same-token sets labelled coherent", "predicted": 0.95, "observed": gate["same_token"]["share"]},
             {"row": "mixed sets labelled mixed", "predicted": 0.95, "observed": gate["mixed"]["share"]}]
    V = {"mode": "failing input: labels permuted over the answered items, seed 0" if a.failing_input else "as collected",
         "inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined),
                    "response_models": dict(collections.Counter(r["model"] for r in responses)),
                    "label_counts_by_kind": {kind: dict(collections.Counter(lab[k["id"]] for k in keys if k["kind"] == kind)) for kind in ("real", "same_token", "mixed")},
                    "artifact": {str(p): sha256(p) for p in (keys_path, resp_path, req_path) + ((decl_path,) if decl_path.exists() else ())}},
         "known_number": K, "gate_coh": gate, "R0": R0, "shares": shares,
         "references": {"result19_O_star_both_halves": RESULT19_DEEP, "spec3_single_set_shares": K["single_set_shares"],
                        "note": "Result 19's 0.155 counts an O* job coherent when both of its halves are; an E0 set is one set, so the single-set "
                                "shares of SPEC3 Stage 1 are the same-unit comparison"},
         "predictions": preds,
         "real": [{k: r[k] for k in ("id", "set_id", "pole", "layer", "band", "source", "n_contexts", "coherent")} | {"label": lab[r["id"]]} for r in real],
         "controls": [{"id": k["id"], "kind": k["kind"], "band": k["band"], "from_sets": k["from_sets"], "label": lab[k["id"]]}
                      for k in keys if k["kind"] != "real"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e0.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    requests = {r["id"]: r for r in read_jsonl(req_path)}
    (out / "samples").mkdir(exist_ok=True)
    (out / "samples" / "e0.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples(keys, lab, why, declined, requests)),
                                              encoding="utf-8")

    # ------------------------------------------------------------------ report
    print(f"MODE {V['mode']}; {len(keys)} items, {len(answered)} answered, {len(declined)} declined; response models {V['inputs']['response_models']}")
    for kind, _ in GROUPS:
        g = gate[kind]
        print(f"GATE coh {kind}: {g['labelled_as_constructed']} of {g['n']} labelled {g['constructed']} ({g['share']:.3f}, declined {g['declined']}) "
              f"-> {'pass' if g['pass'] else 'FAIL'}")
    for name in ("band", "source", "source_band", "size_tercile"):
        print(f"shares by {name}: " + "; ".join(f"{k} {v['k_coherent']}/{v['n_sets']} sets ({v['set_share']:.3f}), pole mean {v['pole_mean_share']:.3f} "
                                                 f"over {v['n_poles']}" for k, v in shares[name].items()))
    s = K["single_set_shares"]
    print(f"REFERENCE Result 19 O* both halves {RESULT19_DEEP}; SPEC3 single-set shares: halves {s['ceiling_half_sets']['share']:.3f}, "
          f"J {s['J_sets']['share']:.3f}, all {s['all_real_sets']['share']:.3f}")
    if "value" in R0:
        print(f"RULE R0: low - deep coherent share {R0['value']:.3f} [{R0['lo']:.3f}, {R0['hi']:.3f}] (low {R0['low']['share']:.3f} over "
              f"{R0['low']['n_poles']} poles, deep {R0['deep']['share']:.3f} over {R0['deep']['n_poles']}; line {LINE}) -> {R0['reading']}")
    else:
        print(f"RULE R0: cancelled ({R0['why']})")
    print("VERDICT_E0", out / "verdict_e0.json")
    if a.failing_input:
        if gate["pass"]:
            print("BROKEN: the permuted labels passed gate coh")
            sys.exit(1)
        print("FAILING_INPUT permuted: gate coh failed, as it must; R0 cancelled")
        sys.exit(4)
    sys.exit(0 if gate["pass"] else 4)


if __name__ == "__main__":
    main()
