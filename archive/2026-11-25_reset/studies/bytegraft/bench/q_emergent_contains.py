"""Question 6: does F's last prompt row hold the contains_char answer F does not give? Host O decodes question 5's 100 published items with
F's last prompt row (the patch whose span equals O's last token's) written in place of O's last prompt row at one point (input, 1, ..., 15),
S's row as the no-skill control, and the wide version (every F prompt row whose span equals an O row's, at 5, 9 and 13). Side number: a
ridge probe from F's (and S's) last prompt row to the gold, per point. Halves by word, fixed seed; the point is chosen on the fit half.
Readings (frozen by the coordinator): "F's body holds the answer it does not give": at the fit-chosen point, test accuracy with F's row
>= 0.70, >= O alone + 0.15 with the paired interval above 0, and S's row <= O alone + 0.05. "F's last layer drops it": at 15, F's row
within 0.05 of F's own accuracy. "not in the last row": no point passes and the wide version passes the first two lines at some point.

    PYTHONPATH=. python studies/bytegraft/bench/q_emergent_contains.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_2
"""
import argparse
import json
import pathlib
import random
import sys

import numpy as np

from infra.aws_pg.jobs import bytegraft_connector as K
from infra.aws_pg.jobs.bytegraft_probe import LAMBDAS
from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session
from studies.bytegraft.bench.q_match_contains import SEED, Run
from studies.bytegraft.bench.q_match_contains2 import BANK, boot

Q1, OUT = pathlib.Path("studies/bytegraft/results/bench_q1"), pathlib.Path("studies/bytegraft/results/bench_q2")
POINTS, WIDE, DONORS = ["input", "1", "3", "5", "7", "9", "11", "13", "15"], ["5", "9", "13"], ("F", "S")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    pub = {x["id"]: x for x in map(json.loads, read_uri(f"{BANK}/published.jsonl", PROFILE).decode().splitlines())}
    ids = list(np.load(Q1 / "wire" / "match_contains_o.npz")["test_ids"])
    items = [pub[i] for i in ids]
    stored = {"O": {x["id"]: x["none"]["generated"] for x in json.loads((Q1 / "match_contains_o.json").read_text())["test"]["O/own"]["items"]},
              "F": {x["id"]: x["none"]["generated"] for x in json.loads((Q1 / "match_contains2.json").read_text())["test"]["F/sp"]["items"]}}
    words = sorted({x["word_or_sentence"] for x in items})
    random.Random(f"{SEED}:q6:half").shuffle(words)
    fitw = set(words[:len(words) // 2])
    n, run, res = len(items), Run(session(a.session)), {}
    OUT.mkdir(parents=True, exist_ok=True)

    def save(why=None):
        res.update(requests=run.log, server_seconds=round(sum(x["seconds"] for x in run.log), 1), stopped=why)
        (OUT / "emergent_contains.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"stopped: {why}" if why else "done", f"; {len(run.log)} requests, {res['server_seconds']} server seconds")
        return 1 if why else 0

    dc = lambda h, x, e=None, cap=None: {"op": "decode", "model": h, "prompt": x["context"], "max_bytes": len(x["gold"]), "gold": x["gold"],   # noqa: E731
                                         **({"edits": e} if e else {}), **({"capture": cap} if cap else {})}
    r = run.ask("spans", [{"op": "spans", "model": h, "prompt": x["context"]} for h in ("O",) + DONORS for x in items])
    sp = {(h, k): r["results"][i * n + k]["spans"] for i, h in enumerate(("O",) + DONORS) for k in range(n)}
    ok_last = {h: [sp[(h, k)] is not None and sp[(h, k)][-1] == sp[("O", k)][-1] for k in range(n)] for h in DONORS}
    use = [k for k in range(n) if all(ok_last[h][k] for h in DONORS)]
    pos = {k: {tuple(s): i for i, s in enumerate(sp[("O", k)])} for k in range(n)}
    wide = {k: [(i, pos[k][tuple(s)]) for i, s in enumerate(sp[("F", k)] or []) if i > 0 and tuple(s) in pos[k]] for k in range(n)}
    res["spans"] = {"request_id": r["request_id"], "last_span_differs": {h: n - sum(ok_last[h]) for h in DONORS}, "used": len(use),
                    "wide_rows_matched_share_of_O_rows": float(np.mean([len(wide[k]) / (len(sp[("O", k)]) - 1) for k in range(n)]))}
    print(res["spans"], flush=True)
    last = {(h, k): len(sp[(h, k)]) - 1 for h in ("O",) + DONORS for k in use}

    # known answer: plain decodes; capture the last rows (O, F, S) at every point and F's matched rows at 5, 9, 13
    r = run.ask("plain_and_capture", [dc(h, items[k], cap={"points": POINTS, "rows": [last[(h, k)]]}) for h in ("O",) + DONORS for k in use]
                + [dc("F", items[k], cap={"points": WIDE, "rows": [f for f, _ in wide[k]]}) for k in use if wide[k]])
    m, rid_cap, T = len(use), r["request_id"], r["tensors"]
    wj = {k: 3 * m + i for i, k in enumerate([k for k in use if wide[k]])}
    plain = {(h, k): r["results"][i * m + j] for i, h in enumerate(("O",) + DONORS) for j, k in enumerate(use)}
    differ = [[h, items[k]["id"]] for h in ("O", "F") for k in use if plain[(h, k)]["generated"] != stored[h][items[k]["id"]]]
    res["known_plain"] = {"request_id": rid_cap, "differ": differ}
    if differ:
        return save("plain decodes differ from the stored answers")
    ref = lambda h, j, p: {"result": rid_cap, "key": f"{(('O',) + DONORS).index(h) * m + j}.{p}"}   # noqa: E731
    put = lambda p, rows, v: {"kind": "replace", "point": p, "rows": rows, "vectors": v}   # noqa: E731
    r = run.ask("known_identity", [dc("O", items[k], [put(p, [last[("O", k)]], ref("O", j, p)) for p in POINTS]) for j, k in enumerate(use)])
    res["known_identity"] = {"request_id": r["request_id"], "changed": [items[k]["id"] for k, x in zip(use, r["results"]) if x["generated"] != plain[("O", k)]["generated"]]}
    if res["known_identity"]["changed"]:
        return save("O's own last row written back changed an output")

    # the conditions
    jobs = [(f"{h}@{p}", k, [put(p, [last[("O", k)]], ref(h, j, p))]) for h in DONORS for p in POINTS for j, k in enumerate(use)]
    jobs += [(f"wide@{p}", k, [put(p, [o for _, o in wide[k]], {"result": rid_cap, "key": f"{wj[k]}.{p}"})]) for p in WIDE for k in use if wide[k]]
    r = run.ask("conditions", [dc("O", items[k], e) for _, k, e in jobs])
    right = {"O_alone": {k: plain[("O", k)]["correct"] for k in use}, "F_alone": {k: plain[("F", k)]["correct"] for k in use}}
    gen = {}
    for (c, k, _), x in zip(jobs, r["results"]):
        right.setdefault(c, {})[k], gen[(c, k)] = bool(x["correct"]), x["generated"]
    res["conditions_request"] = r["request_id"]

    # probe, per point: ridge from the donor's last prompt row to the gold, fit half to test half
    fit = [k for k in use if items[k]["word_or_sentence"] in fitw]
    test = [k for k in use if k not in fit]
    yes = {k: int(items[k]["gold"] == "Yes") for k in use}
    val = set(np.random.default_rng(SEED).permutation(len(fit))[:round(K.VAL_FRAC * len(fit))].tolist())
    probe = {}
    for h in DONORS:
        for p in POINTS:
            X = np.stack([T[f"{(('O',) + DONORS).index(h) * m + use.index(k)}.{p}"][0] for k in fit + test])
            rr = K.ridge_fit(X[:len(fit)], np.array([yes[k] for k in fit]), np.array([i for i in range(len(fit)) if i not in val]), np.array(sorted(val)), LAMBDAS)
            probe[f"{h}@{p}"] = float(np.mean(K.ridge_out(rr, X[len(fit):])[:, :2].argmax(1) == np.array([yes[k] for k in test])))

    # readings
    tw = [items[k]["word_or_sentence"] for k in test]
    acc = lambda c, ks: float(np.mean([right[c][k] for k in ks]))   # noqa: E731
    tab = {c: {**boot([right[c][k] for k in test], tw), "minus_O": boot([float(right[c][k]) - float(right["O_alone"][k]) for k in test], tw)}
           for c in right if all(k in right[c] for k in test)}
    best = max(POINTS, key=lambda p: acc(f"F@{p}", fit))
    o, f = tab["O_alone"]["mean"], tab["F_alone"]["mean"]
    passes = lambda c: tab[c]["mean"] >= 0.70 and tab[c]["mean"] >= o + 0.15 and tab[c]["minus_O"]["interval"][0] > 0   # noqa: E731
    readings = []
    if passes(f"F@{best}") and tab[f"S@{best}"]["mean"] <= o + 0.05:
        readings.append("F's body holds the answer it does not give")
    if abs(tab["F@15"]["mean"] - f) <= 0.05:
        readings.append("F's last layer drops it")
    if not any(passes(f"F@{p}") for p in POINTS) and any(passes(f"wide@{p}") for p in WIDE if f"wide@{p}" in tab):
        readings.append("not in the last row")
    res.update(fit_items=len(fit), test_items=len(test), best_point_on_fit=best, fit_acc={c: acc(c, fit) for c in right if all(k in right[c] for k in fit)},
               test=tab, probe=probe, readings=readings or ["no"])
    k0 = test[0]
    res["sample"] = {"id": items[k0]["id"], "prompt_tail": items[k0]["context"][-45:], "gold": items[k0]["gold"], "O_alone": plain[("O", k0)]["generated"],
                     "F_alone": plain[("F", k0)]["generated"], **{c: gen[(c, k0)] for c in (f"F@{best}", f"S@{best}", "F@15") if (c, k0) in gen}}
    for c, t in tab.items():
        print(f"{c:10s} {t['mean']:.2f} [{t['interval'][0]:.2f}, {t['interval'][1]:.2f}]  probe {probe.get(c, '')}")
    print("best point on the fit half:", best, "| readings:", res["readings"], "| sample:", res["sample"])
    return save()


if __name__ == "__main__":
    sys.exit(main())
