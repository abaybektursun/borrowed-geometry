"""Version 2 of `q_match_contains.py` on items version 1 never read (the coordinator's rule, written before the run). The read: ridge on the
host's encoder states of connector_1's 900 fit words (`bytegraft_connector` construction and seed), minus any word sharing a stem with a
dev or test contains_char word. Threshold and strength: set on all 100 dev contains_char items, whose words the read never saw. Test: the 100
published contains_char items (drawn with a fixed seed from the 1,000 the published set holds), minus any sharing a stem with a dev word. Conditions as in version 1; F under S + P0's d and under its own d.
Reading: "gives the answer" when accuracy >= 0.85, >= none + 0.10, >= constant + 0.05, and permuted read and other word <= none + 0.05;
"partly" when the paired difference against none has its 95% interval above 0 but a line fails; "no" otherwise. Bootstrap over words.

    PYTHONPATH=. python studies/bytegraft/bench/q_match_contains2.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 \\
      --out studies/bytegraft/results/bench_q1
"""
import argparse
import io
import json
import pathlib
import random
import sys

import numpy as np
import pandas as pd

from infra.aws_pg.jobs import bytegraft_connector as K
from infra.aws_pg.jobs.bytegraft_probe import pick_words, split_words, stem
from infra.aws_pg.jobs.bytegraft_rand import bank_files
from infra.pg import bytegraft_items as I
from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session
from studies.bytegraft.bench.q_match_contains import DRAWS, HOSTS, LAST, POINT, R, SEED, SPELL, STORED, STRENGTHS, SWAP_MIN, Run, offsets

BANK, CONN_ITEMS = R + "bank/smoke_7/season_1", R + "connector/connector_o_1/out/items.jsonl"
COMBOS, N_TEST = (("S+P0", "sp"), ("F", "sp"), ("F", "own")), 100
CONDS = ("match", "exact", "permuted_read", "other_word", "constant", "random_direction")


def boot(vals, words):
    g = {}
    for v, w in zip(vals, words):
        g.setdefault(w, []).append(float(v))
    return K.boot(list(g.values()), DRAWS, SEED)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd, load = (lambda u: read_uri(u, PROFILE)), (lambda b: [json.loads(x) for x in b.decode().splitlines()])
    files = bank_files(BANK, ("dev.jsonl", "published.jsonl", "vocab.txt", "train_words.txt"), rd)
    dev_all = load(files["dev.jsonl"])
    S = {"dev": [x for x in dev_all if x["task"] == "contains_char"]}
    cw = [x for x in dev_all if x["task"] == "contains_word"]
    words = [w for w, _ in pick_words(files["vocab.txt"].decode().split(), files["train_words.txt"].decode().split(), K.N_WORDS)]
    fit_all = K.spell_items(I, [w for w, f in zip(words, split_words(words, K.FIT_FRAC, K.SEED)) if f], "conn_fit")
    assert {x["id"]: x["context"] for x in fit_all} == {x["id"]: x["context"] for x in load(rd(CONN_ITEMS)) if x["id"].startswith("conn_fit")}
    st = lambda xs: {stem(x["word_or_sentence"]) for x in xs}   # noqa: E731
    pub_all = sorted((x for x in load(files["published.jsonl"]) if x["task"] == "contains_char"), key=lambda x: x["id"])
    pub_cc = random.Random(f"{SEED}:published").sample(pub_all, N_TEST)          # the published set holds 1,000 contains_char items
    S["test"] = [x for x in pub_cc if stem(x["word_or_sentence"]) not in st(S["dev"])]
    rfit = [x for x in fit_all if stem(x["word_or_sentence"]) not in st(S["dev"]) | st(S["test"])]
    assert not st(rfit) & (st(S["dev"]) | st(S["test"])) and not st(S["test"]) & st(S["dev"])
    yes = {s: np.array([x["gold"] == "Yes" for x in S[s]]) for s in S}
    tw = [x["word_or_sentence"] for x in S["test"]]
    stored = {h: dict(zip(d.id, d.generated)) for h, d in ((h, pd.read_parquet(io.BytesIO(rd(u)))) for h, u in STORED.items())}
    res = {"items": {"published_contains_char": len(pub_all), "read_fit_words": len(rfit), "read_fit_dropped": len(fit_all) - len(rfit), "test": len(S["test"]), "test_dropped": len(pub_cc) - len(S["test"]),
                     "test_words": len(set(tw)), "test_yes": int(yes["test"].sum()), "test_no": int((~yes["test"]).sum()), "dev_yes": int(yes["dev"].sum())}}
    print(res["items"], flush=True)
    run = Run(session(a.session))
    out = pathlib.Path(a.out)

    def save(why=None):
        res.update(requests=run.log, server_seconds=round(sum(x["seconds"] for x in run.log), 1), stopped=why)
        (out / "match_contains2.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"stopped: {why}" if why else "done", f"; {len(run.log)} requests, {res['server_seconds']} server seconds")
        return 1 if why else 0

    op = lambda kind, h, x, e=None, cap=None: {"op": kind, "model": h, "prompt": x["context"], "gold": x["gold"],   # noqa: E731
                                               **({"j": 0} if kind == "readout" else {"max_bytes": len(x["gold"])}), **({"edits": e} if e else {}), **({"capture": cap} if cap else {})}
    P = [(s, h, k) for s in ("dev", "test") for h in HOSTS for k in range(len(S[s]))]
    TP = [p for p in P if p[0] == "test"]
    X = lambda p: S[p[0]][p[2]]   # noqa: E731

    # known answer: plain decodes (dev against the stored rows); the last prompt byte ends a patch
    r = run.ask("plain_decode", [op("decode", h, X((s, h, k))) for s, h, k in P])
    dec = dict(zip(P, r["results"]))
    res["known_plain"] = {"request_id": r["request_id"], "differ": [[p[1], X(p)["id"]] for p in P if p[0] == "dev" and dec[p]["generated"].encode("latin-1") != stored[p[1]][X(p)["id"]]]}
    if res["known_plain"]["differ"] or any(d["spans"] is None for d in dec.values()):
        return save("plain decodes differ from the stored rows, or a last prompt byte ends no patch")
    last = {p: dec[p]["prompt_rows"] - 1 for p in P}

    # encoder states: the read's fit words (one request per host), then the named letter and the word of every dev and test item
    fit_enc = {h: run.ask(f"read_fit_{h}", [op("readout", h, x, cap={"encoder": offsets(x["context"], SPELL)[1]}) for x in rfit]) for h in HOSTS}
    offs = {p: offsets(X(p)["context"], LAST) for p in P}
    r = run.ask("readout_encoder", [op("readout", p[1], X(p), cap={"encoder": [offs[p][0]] + offs[p][1]}) for p in P] + [op("readout", "F", x) for x in cw])
    ro, enc, ro_cw = dict(zip(P, r["results"])), {p: r["tensors"][f"{i}.encoder"] for i, p in enumerate(P)}, r["results"][len(P):]
    bad = [p for p in P if not ro[p]["deciding_row"] == ro[p]["rows"] - 1 == ro[p]["prompt_rows"] - 1 == last[p]] + [x for x in ro_cw if x["deciding_row"] != x["rows"] - 1]
    res["known_deciding_row"] = {"request_id": r["request_id"], "mismatch": len(bad)}
    if bad:
        return save("the readout's deciding row is not the last prompt row")

    # rows at layer 15; known answers on the test items: own row written back, and a zero write, change nothing
    cap = lambda rw: {"points": [POINT], "rows": [rw]}   # noqa: E731
    r = run.ask("capture_rows", [op("readout", p[1], X(p), cap=cap(last[p])) for p in P] + [op("readout", "F", x, cap=cap(y["deciding_row"])) for x, y in zip(cw, ro_cw)]
                + [op("decode", p[1], X(p), cap=cap(last[p])) for p in TP])
    rid_cap, rows = r["request_id"], {p: r["tensors"][f"{i}.{POINT}"][0] for i, p in enumerate(P)}
    cw_rows = np.stack([r["tensors"][f"{len(P) + i}.{POINT}"][0] for i in range(len(cw))])
    ref = lambda i: {"result": rid_cap, "key": f"{i}.{POINT}"}   # noqa: E731
    ed = lambda kind, p, v: [{"kind": kind, "point": POINT, "rows": [last[p]], "vectors": v}]   # noqa: E731
    H = rows[P[0]].shape[0]
    base = len(P) + len(cw)
    r = run.ask("known_identity", [op("readout", p[1], X(p), ed("replace", p, ref(P.index(p)))) for p in TP] + [op("decode", p[1], X(p), ed("replace", p, ref(base + i))) for i, p in enumerate(TP)]
                + [op("readout", p[1], X(p), ed("add", p, {"npz": "zero"})) for p in TP] + [op("decode", p[1], X(p), ed("add", p, {"npz": "zero"})) for p in TP], {"zero": np.zeros((1, H), np.float32)})
    g, n = r["results"], len(TP)
    changed = [p for i, p in enumerate(TP) if g[i]["logodds"] != ro[p]["logodds"] or g[2 * n + i]["logodds"] != ro[p]["logodds"]
               or g[n + i]["generated"] != dec[p]["generated"] or g[3 * n + i]["generated"] != dec[p]["generated"] or [POINT, last[p]] not in g[n + i]["written"]]
    res["known_identity"] = {"request_id": r["request_id"], "changed": changed}
    if changed:
        return save("a write-back or a zero write changed an output")

    # the read, the match, the threshold on dev, the match as a classifier on test, the directions
    M, info = {}, {}
    perm26 = K.derangement(26, SEED)
    for h in HOSTS:
        read, _, y = K.fit_read([{"enc": fit_enc[h]["tensors"][f"{i}.encoder"]} for i in range(len(rfit))], rfit)
        Pk = {s: [K.ridge_out(read, enc[(s, h, k)]) for k in range(len(S[s]))] for s in S}
        letters = lambda s: [ord(c) - 97 for k, x in enumerate(S[s]) for c in x["word_or_sentence"]]   # noqa: E731
        mt = lambda q, W: float((W @ q).max())   # noqa: E731
        m = {s: np.array([mt(p[0], p[1:]) for p in Pk[s]]) for s in S}
        tk = list(range(len(S["test"])))
        other = K.derangement(len(tk), SEED)
        m["perm"] = np.array([mt(p[0], p[1:][:, perm26]) for p in Pk["test"]])
        m["other"] = np.array([mt(Pk["test"][k][0], Pk["test"][other[k]][1:]) for k in tk])
        srt = np.sort(m["dev"])
        cand = [((m["dev"] > t) == yes["dev"]).mean() for t in (srt[:-1] + srt[1:]) / 2]
        b = max(range(len(cand)), key=lambda i: (cand[i], srt[i + 1] - srt[i]))
        theta = float((srt[b] + srt[b + 1]) / 2)
        my, mn = m["test"][yes["test"]], m["test"][~yes["test"]]
        M[h] = {**m, "theta": theta}
        info[h] = {"letters_fitted": len(y), "lam": read["lam"], "theta": theta, "dev_classifier_acc": float(cand[b]),
                   **{f"{s}_letter_acc_word": float(np.mean([int(p[1 + i].argmax()) == c for p, x in zip(Pk[s], S[s]) for i, c in enumerate(ord(ch) - 97 for ch in x["word_or_sentence"])])) for s in S},
                   **{f"{s}_letter_acc_named": float(np.mean([int(p[0].argmax()) == ord(X((s, h, k))["context"][offs[(s, h, k)][0]]) - 97 for k, p in enumerate(Pk[s])])) for s in S},
                   "test_classifier_acc": float(((m["test"] > theta) == yes["test"]).mean()),
                   "test_auc": float(((my[:, None] > mn[None]) + 0.5 * (my[:, None] == mn[None])).mean()), "dev_letters": len(letters("dev"))}
        print(h, info[h], flush=True)
    unit = lambda v: v / np.linalg.norm(v)   # noqa: E731
    Rd = np.stack([rows[("dev", "S+P0", k)] for k in range(len(S["dev"]))])
    fy, fn = (np.array([stored["F"][x["id"]][:1] == c for x in cw]) for c in (b"Y", b"N"))
    dirs = {"sp": unit(Rd[yes["dev"]].mean(0) - Rd[~yes["dev"]].mean(0)), "own": unit(cw_rows[fy].mean(0) - cw_rows[fn].mean(0)),
            "random": unit(np.random.default_rng(SEED).standard_normal(H))}
    info["directions"] = {"F_contains_word_Y_N": [int(fy.sum()), int(fn.sum())], "cos_sp_own": float(dirs["sp"] @ dirs["own"])}
    vec = lambda p, sc, d, s: (s * np.linalg.norm(rows[p]) * sc * dirs[d])[None].astype(np.float32)   # noqa: E731
    res["info"] = info

    # dev: the strength, by teacher-forced accuracy of the match connection
    jobs = [(h, d, s, k) for h, d in COMBOS for s in STRENGTHS for k in range(len(S["dev"]))]
    r = run.ask("dev_sweep", [op("readout", h, S["dev"][k], ed("add", ("dev", h, k), {"npz": f"v{i}"})) for i, (h, d, s, k) in enumerate(jobs)],
                {f"v{i}": vec(("dev", h, k), M[h]["dev"][k] - M[h]["theta"], d, s) for i, (h, d, s, k) in enumerate(jobs)})
    sweep = {f"{h}/{d}": {s: float(np.mean([x["top"]["id"] == x["gold_class"] for j, x in zip(jobs, r["results"]) if j[:3] == (h, d, s)])) for s in STRENGTHS} for h, d in COMBOS}
    chosen = {key: max(STRENGTHS, key=lambda s: (v[s], -s)) for key, v in sweep.items()}
    res["dev"] = {"request_id": r["request_id"], "sweep": sweep, "chosen": chosen, "none": {h: float(np.mean([ro[("dev", h, k)]["top"]["id"] == ro[("dev", h, k)]["gold_class"] for k in range(len(S["dev"]))])) for h in HOSTS}}
    print(json.dumps(res["dev"]), flush=True)

    # test: the conditions, one request per (host, d); the row swap with S + P0's d request of each host
    rng, res["test"] = random.Random(f"{SEED}:swap"), {}
    for h, d in COMBOS:
        mh, th, s, tk = M[h], M[h]["theta"], chosen[f"{h}/{d}"], range(len(S["test"]))
        sc = {"match": mh["test"] - th, "exact": np.where(yes["test"], 1.0, -1.0) * np.mean(np.abs(mh["dev"] - th)), "permuted_read": mh["perm"] - th,
              "other_word": mh["other"] - th, "constant": np.full(len(tk), np.mean(mh["test"] - th)), "random_direction": mh["test"] - th}
        jobs = [(c, k, ed("add", ("test", h, k), {"npz": f"{c}{k}"})) for c in CONDS for k in tk]
        tens = {f"{c}{k}": vec(("test", h, k), sc[c][k], "random" if c == "random_direction" else d, s) for c in CONDS for k in tk}
        donor = {}
        if d == "sp":
            top = lambda k: ro[("test", h, k)]["top"]["id"]   # noqa: E731
            for k in tk:
                og = [j for j in tk if yes["test"][j] != yes["test"][k]]
                donor[k] = rng.choice([j for j in og if top(j) != top(k)] or og)
            jobs += [("swap", k, ed("replace", ("test", h, k), ref(P.index(("test", h, donor[k]))))) for k in tk]
        r = run.ask(f"test_{h}_{d}", [op("readout", h, S["test"][k], e) for _, k, e in jobs] + [op("decode", h, S["test"][k], e) for _, k, e in jobs], tens)
        J = len(jobs)
        got = {"none": {k: (ro[("test", h, k)], dec[("test", h, k)]) for k in tk}}
        for i, (c, k, _) in enumerate(jobs):
            got.setdefault(c, {})[k] = (r["results"][i], r["results"][J + i])
        T = {"request_id": r["request_id"], "strength": s, "theta": th}
        for name, ok in (("teacher_forced", lambda x: x[0]["top"]["id"] == x[0]["gold_class"]), ("free_running", lambda x: bool(x[1]["correct"]))):
            v = {c: [ok(got[c][k]) for k in tk] for c in got}
            tab = {c: {**boot(x, tw), "fixed": sum(b and not a for a, b in zip(v["none"], x)), "broken": sum(a and not b for a, b in zip(v["none"], x)),
                       "minus_none": boot([float(b) - float(a) for a, b in zip(v["none"], x)], tw)} for c, x in v.items()}
            mm, none = tab["match"]["mean"], tab["none"]["mean"]
            lines = {"at_least_0.85": mm >= 0.85, "none_plus_0.10": mm >= none + 0.10, "constant_plus_0.05": mm >= tab["constant"]["mean"] + 0.05,
                     "controls_within_0.05": all(tab[c]["mean"] <= none + 0.05 for c in ("permuted_read", "other_word"))}
            reading = "the match connection gives the answer" if all(lines.values()) else "partly" if tab["match"]["minus_none"]["interval"][0] > 0 else "no"
            T[name] = {"table": tab, "lines": lines, "reading": reading}
            print(f"{h} d={d} {name}: " + ", ".join(f"{c} {t['mean']:.2f} [{t['interval'][0]:.2f}, {t['interval'][1]:.2f}] +{t['fixed']}/-{t['broken']}" for c, t in tab.items()) + f"\n  reading: {reading} {lines}", flush=True)
        if donor:
            sw = ["uninformative" if top(donor[k]) == top(k) else "follow" if got["swap"][k][0]["top"]["id"] == top(donor[k]) else "stay" if got["swap"][k][0]["top"]["id"] == top(k) else "other" for k in tk]
            ninf = sum(x != "uninformative" for x in sw)
            T["swap"] = {"outcomes": {o: sw.count(o) for o in set(sw)}, "follow_share": sw.count("follow") / ninf if ninf else None,
                         "reading": "too few informative swaps" if ninf < SWAP_MIN else "the row sets the answer" if sw.count("follow") / ninf >= 0.5 else "the row does not set the answer"}
            print(f"  swap: {T['swap']}", flush=True)
        T["items"] = [{"id": S["test"][k]["id"], "gold": S["test"][k]["gold"], "match_value": float(mh["test"][k]), "prompt_tail": S["test"][k]["context"][-45:],
                       **{c: {"top": got[c][k][0]["top"]["byte"], "top_prob": got[c][k][0]["top"]["prob"], "logodds": got[c][k][0]["logodds"], "generated": got[c][k][1]["generated"]} for c in got}} for k in tk]
        for want in (True, False):
            x = next((x for x in T["items"] if (x["match"]["generated"] == x["gold"]) == want), None)
            key = f"sample_match_{'right' if want else 'wrong'}"
            T[key] = x and {f: x[f] for f in ("id", "prompt_tail", "gold", "match_value", "none", "match")}
            print(f"  {key}: {T[key]}", flush=True)
        res["test"][f"{h}/{d}"] = T
    return save()


if __name__ == "__main__":
    sys.exit(main())
