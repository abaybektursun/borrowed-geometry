"""REUSE amendment 2, R4c: R4 under judge labels (SPEC2 §4, SPEC §12). Offline, 0 GPU, 0 API. Run once on the collected batch.

    python3 studies/reuse/scripts/judge_verdict.py                      # reads results/amend2/judge/{keys,explain/responses}, writes verdict_judge.json
    python3 studies/reuse/scripts/judge_verdict.py --shuffle-labels     # failing input: judge labels permuted over the 210 items; the gate must fail
    python3 studies/reuse/scripts/judge_verdict.py --dry-run DIR        # fabricated answers (controls as constructed, primary as the clusterer): gate passes,
                                                                        # R4c equals the frozen R4; then the shuffle on it must fail. Prints JUDGE_DRY_OK.
    --batch NAME (default reuse2-judge) names the response, declined and default keys files; the v2 judge is reuse2-judge-v2 with --explain, --keys
    and --out under results/amend2/judge_v2 (JOURNAL "judge instrument v2").
    --stage amend2 (the default) is all of the above. SPEC3 Phase 0 (studies/reuse/SPEC3_phase0.md §3):
    python3 studies/reuse/scripts/judge_verdict.py --stage coherence    # reads results/phase0/coherence/{keys,explain/responses}, writes results/phase0/verdict_coherence.json
    python3 studies/reuse/scripts/judge_verdict.py --stage relatedness  # reads results/phase0/relatedness/... and --coherence (default results/phase0/
                                                                        # verdict_coherence.json), writes results/phase0/verdict_relatedness.json
    --shuffle-labels and --dry-run DIR work on both stages; the dry runs print JUDGE3_DRY_OK.

Gate judge: at least 0.85 of the 30 planted sides labelled unrelated and 0.85 of the 30 ceiling sides labelled related, declines counted in the
denominator (a decline is not a label as constructed). If the gate fails the labels are not used and R4c is "not read".
Rule R4c: median I at birth over live jobs labelled related minus the same over unrelated, under the judge's labels, bootstrap over neurons, 2,000
draws, seed 0; interval above 0 -> holds. Declined primary items leave R4c's rows. I and the cancel rule are recomputed from falls/*.npz through
second_review.falls, nothing from verdict.json. Reported: agreement with the clusterer over the answered primary items, the confusion counts, and
R4 on the pairs where both label sources agree.
Stage coherence. Gate coh: at least 0.85 of the 30 same-token sets labelled coherent and 0.85 of the 30 mixed sets labelled mixed, declines in the
denominator. An O* job is coherent when both halves of its ceiling split are labelled coherent, J when its set is; a declined set is not coherent.
Reported: per-split and per-J labels, coherent_O and coherent_J per primary job, the shares by tercile, the SPEC3 §4 rows Stage 1 answers.
Stage relatedness. Gate rel: at least 0.85 of the 30 two-neuron sides labelled unrelated and of the (up to 30) ceiling splits of coherent O* jobs
labelled related, declines in the denominator. Rule R4d: R4 as frozen over the live coherent pairs under the judge's labels (second_review.boot,
2,000 draws, seed 0); interval above 0 -> holds; read only if gate rel passes. Reported: agreement with the clusterer on the coherent pairs, R4 where
both agree, R4 under the clusterer's labels restricted to the coherent pairs, the SPEC3 §4 rows Stage 2 answers.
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
COH_LABELS = ("coherent", "mixed")
PHASE0 = SR.ROOT / "results/phase0"
STAGES = {"coherence": ("reuse3-coherence", PHASE0 / "coherence", "gate_coh"), "relatedness": ("reuse3-relatedness", PHASE0 / "relatedness", "gate_rel")}
DRY_COHERENT = 0.65                # dry run: share of ceiling halves and of J sets fabricated coherent (seed 0)


def read_jsonl(p: pathlib.Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def judge_labels(explain: pathlib.Path, keys: list, batch: str, labels: tuple = LABELS) -> tuple[dict, dict]:
    """{id: label} for answered items and {id: decline row} for declined ones; every key id is in exactly one of them."""
    answered = {}
    for r in read_jsonl(explain / "responses" / f"{batch}.jsonl"):
        obj = json.loads(r["text"])
        assert obj["label"] in labels and isinstance(obj.get("why"), str), (r["id"], obj)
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


def permuted(answered: dict) -> dict:
    """Failing input: the answered labels permuted over the answered ids (sorted), rng seed 0."""
    ids = sorted(answered)
    labs = [answered[i] for i in ids]
    rng = np.random.default_rng(0)
    return dict(zip(ids, [labs[i] for i in rng.permutation(len(labs))]))


def run(explain: pathlib.Path, keys_path: pathlib.Path, out: pathlib.Path, shuffle: bool, batch: str) -> dict:
    keys = read_jsonl(keys_path)
    assert len(keys) == 210 and len({k["id"] for k in keys}) == 210, len(keys)
    answered, declined = judge_labels(explain, keys, batch)
    if shuffle:
        answered = permuted(answered)
    art = [str(keys_path), str(explain / "responses" / f"{batch}.jsonl"), str(explain / "responses" / f"{batch}.declined.jsonl"),
           str(SR.P / "t*/metrics.json"), str(SR.P / "t*/falls/*.npz")]
    V = verdict(keys, answered, declined, birth_rows(), art)
    V["mode"] = "failing input: judge labels permuted over the answered items, seed 0" if shuffle else "as collected"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_judge.json").write_text(json.dumps(V, indent=1))
    report(V)
    return V


# ====================================================================== SPEC3 Phase 0 (studies/reuse/SPEC3_phase0.md §3)
def control_gate(keys: list, lab: dict, groups: tuple, n_ok) -> dict:
    """Share of each constructed control group labelled as constructed, declines in the denominator; n_ok(kind, n) checks the group size."""
    gate = {}
    for kind, want in groups:
        ks = [k for k in keys if k["kind"] == kind]
        assert n_ok(kind, len(ks)) and all(k["constructed"] == want for k in ks), (kind, len(ks))
        got = collections.Counter(lab[k["id"]] for k in ks)
        share = got[want] / len(ks)
        gate[kind] = {"constructed": want, "n": len(ks), "labelled_as_constructed": got[want], "declined": got["declined"], "share": share,
                      "pass": share >= GATE_SHARE, "counts": dict(got)}
    gate["pass"] = all(gate[kind]["pass"] for kind, _ in groups)
    return gate


def fmt(x) -> str:
    return f"{x:.3f}" if isinstance(x, float) else "[" + ", ".join(f"{v:.3f}" for v in x) + "]" if isinstance(x, list) else str(x)


def shares(rows: list, key: str) -> dict:
    one = lambda rs: {"n": len(rs), "k": sum(r[key] for r in rs), "share": sum(r[key] for r in rs) / len(rs)}
    return {"all": one(rows), "by_tercile": {t: one([r for r in rows if r["tercile"] == t]) for t in (0, 1, 2)}}


def verdict_coherence(keys: list, answered: dict, declined: dict, art: list) -> dict:
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    out = {"inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined), "artifact": art,
                      "label_counts_by_kind": {kind: dict(collections.Counter(lab[k["id"]] for k in keys if k["kind"] == kind))
                                               for kind in ("ceiling_half", "J", "same_token", "mixed")}}}
    gate = control_gate(keys, lab, (("same_token", "coherent"), ("mixed", "mixed")), lambda kind, n: n == N_CONTROL)
    gate["rule"] = (f"at least {GATE_SHARE} of the same-token sets labelled coherent and {GATE_SHARE} of the mixed sets labelled mixed, declines in the "
                    "denominator (SPEC3 §3 Stage 1)")
    out["gate_coh"] = gate
    # ------------------------------------------------------------------ per split, per J, per primary job
    halves = collections.defaultdict(dict)
    for k in keys:
        if k["kind"] == "ceiling_half":
            assert k["side"] not in halves[k["source"]] and k["split"] == k["source"], k["id"]
            halves[k["source"]][k["side"]] = (lab[k["id"]], k["tercile"])
    splits = {}
    for s, h in sorted(halves.items()):
        assert set(h) == {1, 2} and h[1][1] == h[2][1], s
        splits[s] = {"tercile": h[1][1], "side1": h[1][0], "side2": h[2][0], "coherent": h[1][0] == h[2][0] == "coherent"}
    J = {k["source"]: lab[k["id"]] for k in keys if k["kind"] == "J"}
    items = json.loads((SR.ROOT / "inputs/primary_items.json").read_text())
    jobs = []
    for j in items["jobs"]:
        s = f"{j['pole']}__c{j['ceiling']['c']}"
        r = {"job": j["job"], "pole": j["pole"], "tercile": j["tercile"], "split": s, "label_clusterer": j["label"], "J_label": J[j["job"]],
             "split_labels": [splits[s]["side1"], splits[s]["side2"]], "coherent_J": J[j["job"]] == "coherent", "coherent_O": splits[s]["coherent"]}
        r["coherent_pair"] = r["coherent_J"] and r["coherent_O"]
        jobs.append(r)
    assert len(J) == len(jobs) == 150 and set(J) == {r["job"] for r in jobs} and set(splits) == {r["split"] for r in jobs}, (len(J), len(splits))
    sh = {"O_star_jobs": {"what": f"O* jobs with both halves labelled coherent, over the {len(splits)} distinct O* jobs (ceiling splits)",
                          **shares(list(splits.values()), "coherent")},
          "primary_jobs_coherent_O": {"what": "primary jobs whose O* job is coherent, over the 150 primary jobs", **shares(jobs, "coherent_O")},
          "J": {"what": "primary jobs whose J set is labelled coherent, over the 150 primary jobs", **shares(jobs, "coherent_J")},
          "coherent_pairs": {"what": "primary jobs with J and both O* halves coherent (Stage 2's primary items)", **shares(jobs, "coherent_pair")}}
    out["shares"] = sh
    s_o = sh["O_star_jobs"]["all"]["share"]
    out["predictions"] = [
        {"row": "share of O* jobs coherent (both halves)", "predicted": 0.65, "refuted_when": "under 0.50 (H_coh, SPEC3 §2)", "observed": s_o,
         "outcome": ("refuted" if s_o < 0.50 else "not refuted") if gate["pass"] else "not read: gate coh failed"},
        {"row": "same-token sets labelled coherent", "predicted": 0.95, "refuted_when": None, "observed": gate["same_token"]["share"]},
        {"row": "mixed sets labelled mixed", "predicted": 0.95, "refuted_when": None, "observed": gate["mixed"]["share"]}]
    out["stage2"] = {"run": gate["pass"], "coherent_pairs": sh["coherent_pairs"]["all"]["k"], "coherent_O_star_jobs": sh["O_star_jobs"]["all"]["k"],
                     "rule": "Stage 2 runs only if gate coh passes; its items are the coherent pairs and the ceiling splits of coherent O* jobs (SPEC3 §3)"}
    out["controls"] = [{"id": k["id"], "kind": k["kind"], "source": k["source"], "tercile": k["tercile"], "label": lab[k["id"]],
                        **({"token_string": k["token_string"]} if k["kind"] == "same_token" else {})}
                       for k in keys if k["kind"] in ("same_token", "mixed")]
    out["splits"], out["J"], out["jobs"] = splits, J, jobs
    return out


def report_coherence(V: dict):
    g = V["gate_coh"]
    for kind in ("same_token", "mixed"):
        print(f"GATE coh {kind}: {g[kind]['labelled_as_constructed']} of {g[kind]['n']} labelled {g[kind]['constructed']} "
              f"({g[kind]['share']:.3f}, declined {g[kind]['declined']}) -> {'pass' if g[kind]['pass'] else 'FAIL'}")
    for name, s in V["shares"].items():
        bt = ", ".join(f"t{t} {v['k']}/{v['n']}" for t, v in s["by_tercile"].items())
        print(f"{name}: {s['all']['k']} of {s['all']['n']} ({s['all']['share']:.3f}; {bt})")
    for p in V["predictions"]:
        print(f"PREDICTION | {p['row']} | {p['predicted']} | {p['refuted_when']} | observed {fmt(p['observed'])}" + (f" -> {p['outcome']}" if "outcome" in p else ""))
    st = V["stage2"]
    print(f"STAGE 2: {'runs' if st['run'] else 'does not run (gate coh failed)'}; coherent pairs {st['coherent_pairs']}, coherent O* jobs {st['coherent_O_star_jobs']}")


def verdict_relatedness(keys: list, answered: dict, declined: dict, B: dict, coh: dict, art: list) -> dict:
    assert coh["gate_coh"]["pass"] and not coh["mode"].startswith("failing input"), ("Stage 2 reads a coherence verdict whose gate passed", coh["mode"])
    pairs = {r["job"] for r in coh["jobs"] if r["coherent_pair"]}
    coherent_splits = {s for s, v in coh["splits"].items() if v["coherent"]}
    lab = {k["id"]: answered.get(k["id"], "declined") for k in keys}
    out = {"inputs": {"n_items": len(keys), "n_answered": len(answered), "n_declined": len(declined), "artifact": art,
                      "coherent_pairs": len(pairs), "coherent_O_star_jobs": len(coherent_splits)}}
    gate = control_gate(keys, lab, (("planted", "unrelated"), ("ceiling", "related")),
                        lambda kind, n: n == N_CONTROL if kind == "planted" else n == min(N_CONTROL, len(coherent_splits)))
    assert {k["source"] for k in keys if k["kind"] == "ceiling"} <= coherent_splits, "a ceiling control is not a coherent O* job's split"
    gate["rule"] = (f"at least {GATE_SHARE} of each control group labelled as constructed (two-neuron sides unrelated, ceiling splits of coherent O* jobs "
                    "related), declines in the denominator (SPEC3 §3 Stage 2)")
    out["gate_rel"] = gate
    # ------------------------------------------------------------------ labels on the coherent primary pairs
    prim = [k for k in keys if k["kind"] == "primary"]
    assert len(prim) == len(pairs) and {k["source"] for k in prim} == pairs, "the primary items are not the coherence verdict's coherent pairs"
    rows = [{**B[k["source"]], "label": answered.get(k["id"]), "declined": k["id"] in declined} for k in prim]
    live = [r for r in rows if not r["cancelled"] and r["label"] is not None]
    agree_rows = [r for r in rows if r["label"] is not None]
    conf = collections.Counter((r["label_clusterer"], r["label"]) for r in agree_rows)
    agreement = sum(r["label"] == r["label_clusterer"] for r in agree_rows) / len(agree_rows) if agree_rows else float("nan")
    h_rel = "refuted" if not gate["pass"] or not agreement >= 0.65 else "not refuted"
    out["agreement_with_clusterer"] = {"value": agreement, "n_answered_primary": len(agree_rows), "n_declined_primary": sum(r["declined"] for r in rows),
                                       "confusion_clusterer_judge": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
                                       "judge_label_counts": dict(collections.Counter(r["label"] for r in agree_rows))}
    by_lab = lambda rs: {lab_: sum(r["label"] == lab_ for r in rs) for lab_ in LABELS}
    clus = [{**r, "label": r["label_clusterer"]} for r in rows if not r["cancelled"]]
    out["R4_clusterer_coherent"] = {**SR.boot(clus, r4), "n_by_label": by_lab(clus),
                                    "what": "R4 under the clusterer's labels over the live coherent pairs (the restriction's own effect)"}
    allc = [{**r, "label": r["label_clusterer"]} for r in B.values() if not r["cancelled"]]
    out["R4_clusterer_all"] = {**SR.boot(allc, r4), "n_by_label": by_lab(allc), "what": "the frozen R4 recomputed: clusterer labels, all live jobs"}
    if gate["pass"]:
        b = SR.boot(live, r4)
        med = {lab_: float(np.median([r["I"] for r in live if r["label"] == lab_])) if by_lab(live)[lab_] else float("nan") for lab_ in LABELS}
        v = "holds: the interval is above 0" if b["lo"] > 0 else "refuted: the interval contains 0 or lies below it"
        out["R4d"] = {**b, "medians": med, "n_by_label": by_lab(live), "verdict": v,
                      "rule": "R4 as frozen (SPEC §6) over the live coherent pairs under the judge's labels; interval above 0 -> holds (SPEC3 §3)"}
        both = [r for r in live if r["label"] == r["label_clusterer"]]
        out["R4_where_both_agree"] = {**SR.boot(both, r4), "n_by_label": by_lab(both)}
    else:
        out["R4d"] = {"verdict": "not read: gate rel failed, the labels are not used (SPEC3 §1, §3)", "outcome": "not read"}
    r4d = out["R4d"]
    out["predictions"] = [
        {"row": "ceiling splits of coherent O* jobs labelled related", "predicted": 0.90, "refuted_when": None, "observed": gate["ceiling"]["share"]},
        {"row": "gate rel", "predicted": "passes", "refuted_when": "fails (H_rel, SPEC3 §2)", "observed": "passes" if gate["pass"] else "fails"},
        {"row": "agreement with the clusterer on coherent pairs", "predicted": 0.75, "refuted_when": "under 0.65 or gate rel fails (H_rel, SPEC3 §2)",
         "observed": agreement, "outcome": h_rel},
        {"row": "R4d", "predicted": "0.25 [0.10, 0.40]", "refuted_when": "the interval contains 0 (H_R4, SPEC3 §2)",
         "observed": [r4d["value"], r4d["lo"], r4d["hi"]] if "value" in r4d else None,
         "outcome": ("not refuted" if r4d["lo"] > 0 else "refuted") if "value" in r4d else "not read"},
        {"row": "R4 under clusterer labels on coherent pairs", "predicted": 0.25, "refuted_when": None,
         "observed": [out["R4_clusterer_coherent"][x] for x in ("value", "lo", "hi")]}]
    out["rows"] = [{k: r[k] for k in ("job", "neuron", "I", "cancelled", "label_clusterer", "label", "declined")} for r in rows]
    return out


def report_relatedness(V: dict):
    g = V["gate_rel"]
    for kind in ("planted", "ceiling"):
        print(f"GATE rel {kind}: {g[kind]['labelled_as_constructed']} of {g[kind]['n']} labelled {g[kind]['constructed']} "
              f"({g[kind]['share']:.3f}, declined {g[kind]['declined']}) -> {'pass' if g[kind]['pass'] else 'FAIL'}")
    a = V["agreement_with_clusterer"]
    print(f"agreement with the clusterer on coherent pairs: {a['value']:.3f} over {a['n_answered_primary']} answered ({a['n_declined_primary']} declined); "
          f"confusion {a['confusion_clusterer_judge']}")
    r = V["R4d"]
    if "value" in r:
        print(f"RULE R4d: median I related - unrelated under judge labels, coherent pairs {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (related "
              f"{r['n_by_label']['related']} at {r['medians']['related']:.3f}, unrelated {r['n_by_label']['unrelated']} at {r['medians']['unrelated']:.3f}; "
              f"{r['n_groups']} neurons) -> {r['verdict']}")
        w = V["R4_where_both_agree"]
        print(f"      where both label sources agree: {w['value']:.3f} [{w['lo']:.3f}, {w['hi']:.3f}] on {w['n']} jobs")
    else:
        print(f"RULE R4d: {r['verdict']}")
    c, f = V["R4_clusterer_coherent"], V["R4_clusterer_all"]
    print(f"      clusterer labels on the coherent pairs: {c['value']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] on {c['n']} live jobs; clusterer labels on all "
          f"live jobs: {f['value']:.3f} [{f['lo']:.3f}, {f['hi']:.3f}] on {f['n']}")
    for p in V["predictions"]:
        print(f"PREDICTION | {p['row']} | {p['predicted']} | {p['refuted_when']} | observed {fmt(p['observed'])}" + (f" -> {p['outcome']}" if "outcome" in p else ""))


def fabricate_coherence(keys: list, explain: pathlib.Path, batch: str):
    """Dry-run answers: controls as constructed; with rng seed 0, round(0.65 n) of the ceiling halves and of the J sets coherent, the rest mixed;
    the first mixed set (by id) declined to exercise the decline path."""
    rng = np.random.default_rng(0)
    coherent = set()
    for kind in ("ceiling_half", "J"):
        ids = sorted(k["id"] for k in keys if k["kind"] == kind)
        coherent |= {ids[i] for i in rng.choice(len(ids), round(DRY_COHERENT * len(ids)), replace=False)}
    rows, declined = [], []
    for k in keys:
        if k["kind"] == "mixed" and not declined:
            declined.append({"id": k["id"], "role": "judge", "cause": "refusal", "attempts": 8})
            continue
        lab = k["constructed"] or ("coherent" if k["id"] in coherent else "mixed")
        rows.append({"id": k["id"], "model": "claude-sonnet-5-5", "text": json.dumps({"label": lab, "why": "dry run"}), "utc": "2026-11-01T00:00:00Z"})
    (explain / "responses").mkdir(parents=True, exist_ok=True)
    (explain / "responses" / f"{batch}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (explain / "responses" / f"{batch}.declined.jsonl").write_text("".join(json.dumps(r) + "\n" for r in declined))


def run_phase0(stage: str, explain: pathlib.Path, keys_path: pathlib.Path, out: pathlib.Path, shuffle: bool, batch: str, coh_path) -> dict:
    keys = read_jsonl(keys_path)
    assert len({k["id"] for k in keys}) == len(keys), "duplicate key ids"
    if stage == "coherence":
        assert len(keys) == 258 + 150 + 2 * N_CONTROL, len(keys)
    answered, declined = judge_labels(explain, keys, batch, COH_LABELS if stage == "coherence" else LABELS)
    if shuffle:
        answered = permuted(answered)
    art = [str(keys_path), str(explain / "responses" / f"{batch}.jsonl"), str(explain / "responses" / f"{batch}.declined.jsonl")]
    if stage == "coherence":
        V = verdict_coherence(keys, answered, declined, art)
    else:
        art += [str(coh_path), str(SR.P / "t*/metrics.json"), str(SR.P / "t*/falls/*.npz")]
        V = verdict_relatedness(keys, answered, declined, birth_rows(), json.loads(pathlib.Path(coh_path).read_text()), art)
    V["mode"] = "failing input: judge labels permuted over the answered items, seed 0" if shuffle else "as collected"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"verdict_{stage}.json").write_text(json.dumps(V, indent=1))
    (report_coherence if stage == "coherence" else report_relatedness)(V)
    return V


def main_phase0(a):
    batch0, d0, gate_key = STAGES[a.stage]
    batch = a.batch or batch0
    explain, keys = pathlib.Path(a.explain or d0 / "explain"), pathlib.Path(a.keys or d0 / "keys" / f"{batch}.jsonl")
    coh = pathlib.Path(a.coherence or PHASE0 / "verdict_coherence.json") if a.stage == "relatedness" else None
    if a.dry_run:
        d = pathlib.Path(a.dry_run)
        if d.exists():
            shutil.rmtree(d)
        if a.stage == "coherence":
            fabricate_coherence(read_jsonl(keys), d / "explain", batch)
        else:
            fabricate(read_jsonl(keys), birth_rows(), d / "explain", batch)
        V = run_phase0(a.stage, d / "explain", keys, d / "out", False, batch, coh)
        assert V[gate_key]["pass"], f"BROKEN: gate {gate_key[5:]} failed on answers fabricated as constructed"
        if a.stage == "coherence":
            assert V["stage2"]["coherent_pairs"] > 0 and V["stage2"]["coherent_O_star_jobs"] > 0, V["stage2"]
            done = f"gate coh passes, Stage 2 has {V['stage2']['coherent_pairs']} coherent pairs and {V['stage2']['coherent_O_star_jobs']} coherent O* jobs"
        else:
            B, c = birth_rows(), json.loads(coh.read_text())
            frozen = json.loads((SR.ROOT / "results/primary/verdict.json").read_text())["rules"]["R4"]["value"]
            assert abs(r4([{**r, "label": r["label_clusterer"]} for r in B.values() if not r["cancelled"]]) - frozen) <= 1e-6, "R4 does not reproduce"
            want = r4([{**B[r["job"]], "label": B[r["job"]]["label_clusterer"]} for r in c["jobs"] if r["coherent_pair"] and not B[r["job"]]["cancelled"]])
            assert abs(V["R4d"]["value"] - want) <= 1e-6, (V["R4d"]["value"], want)
            done = (f"gate rel passes and R4d {V['R4d']['value']:.4f} equals the frozen R4 (recomputed {frozen:.4f} on all live jobs) restricted to the "
                    f"{len(V['rows'])} fabricated coherent pairs, {want:.4f}")
        print("--- failing input on the fabricated answers")
        Vs = run_phase0(a.stage, d / "explain", keys, d / "out_shuffled", True, batch, coh)
        assert not Vs[gate_key]["pass"], f"BROKEN: the shuffled labels passed gate {gate_key[5:]}"
        print(f"JUDGE3_DRY_OK {a.stage} {d}: {done} on fabricated answers; the shuffle fails the gate")
        return
    out = pathlib.Path(a.out or PHASE0) / ("failing_input_shuffle" if a.shuffle_labels else "")
    V = run_phase0(a.stage, explain, keys, out, a.shuffle_labels, batch, coh)
    if a.shuffle_labels:
        if V[gate_key]["pass"]:
            print(f"BROKEN: the shuffled labels passed gate {gate_key[5:]}")
            sys.exit(3)
        print(f"FAILING_INPUT shuffle_labels: gate {gate_key[5:]} failed, as it must")
        sys.exit(1)
    print("JUDGE3_VERDICT_OK", out / f"verdict_{a.stage}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("amend2", "coherence", "relatedness"), default="amend2")
    ap.add_argument("--explain", default=None, help="default results/amend2/judge/explain; SPEC3 stages results/phase0/<stage>/explain")
    ap.add_argument("--batch", default=None, help="default reuse2-judge; SPEC3 stages reuse3-coherence, reuse3-relatedness")
    ap.add_argument("--keys", default=None, help="default results/amend2/judge/keys/<batch>.jsonl; SPEC3 stages results/phase0/<stage>/keys/<batch>.jsonl")
    ap.add_argument("--out", default=None, help="default results/amend2/judge; SPEC3 stages results/phase0")
    ap.add_argument("--coherence", default=None, help="stage relatedness: Stage 1's verdict_coherence.json (default results/phase0/verdict_coherence.json)")
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--dry-run", default=None, metavar="DIR")
    a = ap.parse_args()
    assert a.coherence is None or a.stage == "relatedness", "--coherence is the input of --stage relatedness only"
    if a.stage != "amend2":
        return main_phase0(a)
    a.explain, a.batch, a.out = a.explain or str(SR.ROOT / "results/amend2/judge/explain"), a.batch or BATCH, a.out or str(SR.ROOT / "results/amend2/judge")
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
