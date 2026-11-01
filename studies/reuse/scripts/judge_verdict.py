"""REUSE amendment 2, R4c: R4 under judge labels (SPEC2 §4, SPEC §12). Offline, 0 GPU, 0 API. Run once on the collected batch.

    python3 studies/reuse/scripts/judge_verdict.py                      # reads results/amend2/judge/{keys,explain/responses}, writes verdict_judge.json
    python3 studies/reuse/scripts/judge_verdict.py --shuffle-labels     # failing input: judge labels permuted over the 210 items; the gate must fail
    python3 studies/reuse/scripts/judge_verdict.py --dry-run DIR        # fabricated answers (controls as constructed, primary as the clusterer): gate passes,
                                                                        # R4c equals the frozen R4; then the shuffle on it must fail. Prints JUDGE_DRY_OK.
    --batch NAME (default reuse2-judge) names the response, declined and default keys files; the v2 judge is reuse2-judge-v2 with --explain, --keys
    and --out under results/amend2/judge_v2 (JOURNAL "judge instrument v2").

Gate judge: at least 0.85 of the 30 planted sides labelled unrelated and 0.85 of the 30 ceiling sides labelled related, declines counted in the
denominator (a decline is not a label as constructed). If the gate fails the labels are not used and R4c is "not read".
Rule R4c: median I at birth over live jobs labelled related minus the same over unrelated, under the judge's labels, bootstrap over neurons, 2,000
draws, seed 0; interval above 0 -> holds. Declined primary items leave R4c's rows. I and the cancel rule are recomputed from falls/*.npz through
second_review.falls, nothing from verdict.json. Reported: agreement with the clusterer over the answered primary items, the confusion counts, and
R4 on the pairs where both label sources agree.
"""
import argparse
import collections
import json
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "review"))
import second_review as SR  # noqa: E402

BATCH = "reuse2-judge"
GATE_SHARE, N_CONTROL = 0.85, 30
LABELS = ("related", "unrelated")


def read_jsonl(p: pathlib.Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def judge_labels(explain: pathlib.Path, keys: list, batch: str) -> tuple[dict, dict]:
    """{id: label} for answered items and {id: decline row} for declined ones; every key id is in exactly one of them."""
    answered = {}
    for r in read_jsonl(explain / "responses" / f"{batch}.jsonl"):
        obj = json.loads(r["text"])
        assert obj["label"] in LABELS and isinstance(obj.get("why"), str), (r["id"], obj)
        assert r["id"] not in answered, r["id"]
        answered[r["id"]] = obj["label"]
    dp = explain / "responses" / f"{batch}.declined.jsonl"
    declined = {r["id"]: r for r in read_jsonl(dp)} if dp.exists() else {}
    ids = {k["id"] for k in keys}
    assert set(answered) <= ids and set(declined) <= ids, "a response id is not in the keys"
    assert not set(answered) & set(declined), sorted(set(answered) & set(declined))[:5]
    missing = ids - set(answered) - set(declined)
    assert not missing, f"BATCH_INCOMPLETE: {len(missing)} items neither answered nor declined, e.g. {sorted(missing)[:3]}; run collect-batch first"
    return answered, declined


def birth_rows() -> dict:
    """job -> {neuron, I, cancelled, label_clusterer} at the birth load, from falls/*.npz (second_review.falls)."""
    items = json.loads((SR.ROOT / "inputs/primary_items.json").read_text())
    out = {}
    for j in items["jobs"]:
        d = SR.LOADS[int(j["birth"])]
        m = json.loads((SR.P / d / "metrics.json").read_text())
        f = SR.falls(np.load(SR.P / d / m["jobs"][j["job"]]["falls_path"]))
        out[j["job"]] = {"job": j["job"], "neuron": SR.neuron_of(j["job"]), "I": f["I"], "label_clusterer": j["label"],
                         "cancelled": (f["own"] < 2 * abs(f["random"])) or (f["n_pos"] < 3)}
    assert len(out) == 150
    return out


def r4(rows: list) -> float:
    x, y = [r["I"] for r in rows if r["label"] == "related"], [r["I"] for r in rows if r["label"] == "unrelated"]
    return float(np.median(x) - np.median(y)) if x and y else float("nan")


def verdict(keys: list, answered: dict, declined: dict, B: dict, art: list) -> dict:
    out = {"inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined), "artifact": art}}
    # ------------------------------------------------------------------ gate
    gate = {}
    for kind, want in (("planted", "unrelated"), ("ceiling", "related")):
        ks = [k for k in keys if k["kind"] == kind]
        assert len(ks) == N_CONTROL and all(k["constructed"] == want for k in ks), kind
        got = collections.Counter(answered.get(k["id"], "declined") for k in ks)
        share = got[want] / len(ks)
        gate[kind] = {"constructed": want, "n": len(ks), "labelled_as_constructed": got[want], "declined": got["declined"], "share": share,
                      "pass": share >= GATE_SHARE, "counts": dict(got)}
    gate["pass"] = gate["planted"]["pass"] and gate["ceiling"]["pass"]
    gate["rule"] = f"at least {GATE_SHARE} of each control group labelled as constructed, declines in the denominator (SPEC §12, SPEC2 §4)"
    out["gate_judge"] = gate
    # ------------------------------------------------------------------ labels on the primary items
    prim = [k for k in keys if k["kind"] == "primary"]
    assert len(prim) == 150 and {k["source"] for k in prim} == set(B)
    rows = []
    for k in prim:
        b = B[k["source"]]
        rows.append({**b, "label": answered.get(k["id"]), "declined": k["id"] in declined})
    live = [r for r in rows if not r["cancelled"] and r["label"] is not None]
    agree_rows = [r for r in rows if r["label"] is not None]
    conf = collections.Counter((r["label_clusterer"], r["label"]) for r in agree_rows)
    agreement = sum(r["label"] == r["label_clusterer"] for r in agree_rows) / len(agree_rows) if agree_rows else float("nan")
    out["agreement_with_clusterer"] = {"value": agreement, "n_answered_primary": len(agree_rows), "n_declined_primary": sum(r["declined"] for r in rows),
                                       "confusion_clusterer_judge": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
                                       "judge_label_counts": dict(collections.Counter(r["label"] for r in agree_rows)),
                                       "prediction_row": "judge agreement with clusterer | >= 0.75 | under 0.65",
                                       "outcome": "landed" if agreement >= 0.75 else "refuted" if agreement < 0.65 else "between the prediction and its refutation"}
    # ------------------------------------------------------------------ R4c
    if gate["pass"]:
        b = SR.boot(live, r4)
        med = {lab: float(np.median([r["I"] for r in live if r["label"] == lab])) for lab in LABELS}
        n = {lab: sum(r["label"] == lab for r in live) for lab in LABELS}
        v = "holds: the interval is above 0" if b["lo"] > 0 else "refuted: the interval contains 0 or lies below it"
        out["R4c"] = {**b, "medians": med, "n_by_label": n, "verdict": v, "rule": "R4 as frozen (SPEC §6) under the judge labels; interval above 0 -> holds (SPEC2 §4)",
                      "prediction_row": "R4c | holds | interval contains 0", "outcome": "landed" if b["lo"] > 0 else "refuted"}
        both = [r for r in live if r["label"] == r["label_clusterer"]]
        out["R4_where_both_agree"] = {**SR.boot(both, r4), "n_by_label": {lab: sum(r["label"] == lab for r in both) for lab in LABELS}}
        clus = [{**r, "label": r["label_clusterer"]} for r in rows if not r["cancelled"]]
        out["R4_clusterer_recomputed"] = SR.boot(clus, r4)
    else:
        out["R4c"] = {"verdict": "not read: the judge gate failed, the labels are not used (SPEC2 §4)", "outcome": "not read"}
    out["rows"] = [{k: r[k] for k in ("job", "neuron", "I", "cancelled", "label_clusterer", "label", "declined")} for r in rows]
    return out


def report(V: dict):
    g = V["gate_judge"]
    for kind in ("planted", "ceiling"):
        print(f"GATE judge {kind}: {g[kind]['labelled_as_constructed']} of {g[kind]['n']} labelled {g[kind]['constructed']} "
              f"({g[kind]['share']:.3f}, declined {g[kind]['declined']}) -> {'pass' if g[kind]['pass'] else 'FAIL'}")
    a = V["agreement_with_clusterer"]
    print(f"agreement with the clusterer: {a['value']:.3f} over {a['n_answered_primary']} answered primary items ({a['n_declined_primary']} declined); "
          f"confusion {a['confusion_clusterer_judge']} -> {a['outcome']}")
    r = V["R4c"]
    if "value" in r:
        print(f"RULE R4c: median I related - unrelated under judge labels {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (related {r['n_by_label']['related']} at "
              f"{r['medians']['related']:.3f}, unrelated {r['n_by_label']['unrelated']} at {r['medians']['unrelated']:.3f}; {r['n_groups']} neurons) -> {r['verdict']}")
        w, c = V["R4_where_both_agree"], V["R4_clusterer_recomputed"]
        print(f"      where both label sources agree: {w['value']:.3f} [{w['lo']:.3f}, {w['hi']:.3f}] on {w['n']} jobs; clusterer labels recomputed: "
              f"{c['value']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")
    else:
        print(f"RULE R4c: {r['verdict']}")


def fabricate(keys: list, B: dict, explain: pathlib.Path, batch: str):
    """Dry-run answers: controls as constructed, primary as the clusterer; one planted item declined to exercise the decline path."""
    rows, declined = [], []
    for i, k in enumerate(keys):
        lab = k["constructed"] if k["kind"] != "primary" else B[k["source"]]["label_clusterer"]
        if k["kind"] == "planted" and not declined:
            declined.append({"id": k["id"], "role": "judge", "cause": "refusal", "attempts": 8})
            continue
        rows.append({"id": k["id"], "model": "claude-sonnet-5-5", "text": json.dumps({"label": lab, "why": "dry run"}), "utc": "2026-11-01T00:00:00Z"})
    (explain / "responses").mkdir(parents=True, exist_ok=True)
    (explain / "responses" / f"{batch}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (explain / "responses" / f"{batch}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in declined))


def run(explain: pathlib.Path, keys_path: pathlib.Path, out: pathlib.Path, shuffle: bool, batch: str) -> dict:
    keys = read_jsonl(keys_path)
    assert len(keys) == 210 and len({k["id"] for k in keys}) == 210, len(keys)
    answered, declined = judge_labels(explain, keys, batch)
    if shuffle:
        ids = sorted(answered)
        labs = [answered[i] for i in ids]
        rng = np.random.default_rng(0)
        answered = dict(zip(ids, [labs[i] for i in rng.permutation(len(labs))]))
    art = [str(keys_path), str(explain / "responses" / f"{batch}.jsonl"), str(explain / "responses" / f"{batch}.declined.jsonl"),
           str(SR.P / "t*/metrics.json"), str(SR.P / "t*/falls/*.npz")]
    V = verdict(keys, answered, declined, birth_rows(), art)
    V["mode"] = "failing input: judge labels permuted over the answered items, seed 0" if shuffle else "as collected"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_judge.json").write_text(json.dumps(V, indent=1))
    report(V)
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explain", default=str(SR.ROOT / "results/amend2/judge/explain"))
    ap.add_argument("--batch", default=BATCH)
    ap.add_argument("--keys", default=None, help="default results/amend2/judge/keys/<batch>.jsonl")
    ap.add_argument("--out", default=str(SR.ROOT / "results/amend2/judge"))
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--dry-run", default=None, metavar="DIR")
    a = ap.parse_args()
    keys = pathlib.Path(a.keys or SR.ROOT / "results/amend2/judge/keys" / f"{a.batch}.jsonl")
    if a.dry_run:
        d = pathlib.Path(a.dry_run)
        if d.exists():
            shutil.rmtree(d)
        B = birth_rows()
        fabricate(read_jsonl(keys), B, d / "explain", a.batch)
        V = run(d / "explain", keys, d / "out", shuffle=False, batch=a.batch)
        frozen = json.loads((SR.ROOT / "results/primary/verdict.json").read_text())["rules"]["R4"]["value"]
        assert V["gate_judge"]["pass"] and abs(V["R4c"]["value"] - frozen) <= 1e-6, (V["gate_judge"]["pass"], V["R4c"].get("value"), frozen)
        print("--- failing input on the fabricated answers")
        Vs = run(d / "explain", keys, d / "out_shuffled", shuffle=True, batch=a.batch)
        assert not Vs["gate_judge"]["pass"], "BROKEN: the shuffled labels passed the judge gate"
        print(f"JUDGE_DRY_OK {d}: gate passes and R4c equals the frozen R4 {frozen:.4f} on fabricated answers; the shuffle fails the gate")
        return
    out = pathlib.Path(a.out) / ("failing_input_shuffle" if a.shuffle_labels else "")
    V = run(pathlib.Path(a.explain), keys, out, a.shuffle_labels, a.batch)
    if a.shuffle_labels:
        if V["gate_judge"]["pass"]:
            print("BROKEN: the shuffled labels passed the judge gate")
            sys.exit(3)
        print("FAILING_INPUT shuffle_labels: the judge gate failed, as it must")
        sys.exit(1)
    print("JUDGE_VERDICT_OK", out / "verdict_judge.json")


if __name__ == "__main__":
    main()
