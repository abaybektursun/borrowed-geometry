"""A connection that computes contains_char through the bench server: a ridge read from the host's encoder state at a byte to its letter;
match = max over the source word's bytes i of p_i . q (q the read at the named letter's byte); a write at the last prompt row (the deciding
row of the first answer byte), body layer 15: strength x row norm x (match - threshold) x d, d the unit difference of the mean rows before
"Yes" and before "No". Hosts F and S + P0, no training of any model; threshold and strength chosen on a fit half of the words; conditions
on the test half, teacher-forced (`readout`) and free-running (`decode`). Known answers first: plain decodes equal the stored rows; the
own row written back and a zero write change nothing.

    PYTHONPATH=. python studies/bytegraft/bench/q_match_contains.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 \\
      --out studies/bytegraft/results/bench_q1
"""
import argparse
import io
import json
import pathlib
import random
import re
import sys

import numpy as np
import pandas as pd

from infra.aws_pg.jobs import bytegraft_connector as K
from infra.aws_pg.jobs.bytegraft_probe import LAMBDAS
from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session

R = "s3://pg-lineage-769063704696/results/bytegraft/"
DEV, STORED = R + "bank/smoke_7/season_1/dev.jsonl", {"F": R + "explore/explore_pre_3/out/F_dev/items.parquet",
                                                      "S+P0": R + "explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet"}
HOSTS, SEED, POINT, DRAWS = ("F", "S+P0"), 20261110, "15", 2000
STRENGTHS, BETTER_SINGLE, SWAP_MIN = (0.125, 0.25, 0.5, 1.0, 2.0), 0.72, 10
LAST = re.compile(r'Is there a " ([a-z]) " in " ([a-z]+) "\? Answer: "')
SPELL = re.compile(r'Spell out the word " ([a-z]+) "\. Answer: "')


def offsets(prompt: str, rx) -> tuple:
    """(byte offset of the named letter or None, byte offsets of the source word) in the prompt's last line."""
    ls = prompt.rindex("\n") + 1
    m = rx.fullmatch(prompt[ls:])
    assert m and prompt.isascii(), prompt[ls:]
    w = m.lastindex
    return (ls + m.start(1) if w == 2 else None), [ls + m.start(w) + i for i in range(len(m[w]))]


class Run:
    def __init__(self, c):
        self.c, self.log = c, []

    def ask(self, tag, ops, tensors=None):
        r = self.c.ask(ops, tensors)
        self.log.append({"tag": tag, "request_id": r["request_id"], "seconds": r["seconds"], "ops": len(ops)})
        print(f"[{tag}] {r['request_id']}: {len(ops)} ops, {r['seconds']:.1f} s", flush=True)
        return r


def acc(v):
    return K.boot([[float(x)] for x in v], DRAWS, SEED)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    def save(code=0, why=None):
        res.update(requests=run.log, server_seconds=round(sum(x["seconds"] for x in run.log), 1), stopped=why)
        (out / "match_contains.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"stopped: {why}" if why else "done", f"; {len(run.log)} requests, {res['server_seconds']} server seconds")
        return code

    dev = [json.loads(x) for x in read_uri(DEV, PROFILE).decode().splitlines()]
    cc = [x for x in dev if x["task"] == "contains_char"]
    words = sorted({x["word_or_sentence"] for x in cc})
    random.Random(f"{SEED}:half").shuffle(words)
    fitw = set(words[:len(words) // 2])
    fit = [k for k, x in enumerate(cc) if x["word_or_sentence"] in fitw]
    test = [k for k in range(len(cc)) if k not in fit]
    spell = [x for x in dev if x["task"] == "spell" and x["word_or_sentence"] in fitw]
    cw = [x for x in dev if x["task"] == "contains_word"]
    yes = np.array([x["gold"] == "Yes" for x in cc])
    stored = {h: dict(zip(d.id, d.generated)) for h, d in ((h, pd.read_parquet(io.BytesIO(read_uri(u, PROFILE)))) for h, u in STORED.items())}
    res["items"] = {"n": len(cc), "words": len(words), "fit": len(fit), "test": len(test), "gold_yes": int(yes.sum()), "gold_no": int((~yes).sum()),
                    "fit_yes": int(yes[fit].sum()), "test_yes": int(yes[test].sum()), "test_ids": [cc[k]["id"] for k in test]}
    print(res["items"])
    run = Run(session(a.session))
    n = len(cc)
    split = lambda rs, m: {h: rs[i * m:(i + 1) * m] for i, h in enumerate(HOSTS)}   # noqa: E731

    # known answer: plain decodes against the stored rows
    r = run.ask("plain_decode", [{"op": "decode", "model": h, "prompt": x["context"], "max_bytes": len(x["gold"]), "gold": x["gold"]} for h in HOSTS for x in cc])
    dec = split(r["results"], n)
    differ = {h: [x["id"] for x, d in zip(cc, dec[h]) if d["generated"].encode("latin-1") != stored[h][x["id"]]] for h in HOSTS}
    res["known_plain"] = {"request_id": r["request_id"], "differ": differ, "correct": {h: sum(d["correct"] for d in dec[h]) for h in HOSTS}}
    if any(differ.values()) or any(d["spans"] is None for h in HOSTS for d in dec[h]):
        return save(1, "plain decodes differ from the stored rows, or a last prompt byte ends no patch")
    last = {h: [d["prompt_rows"] - 1 for d in dec[h]] for h in HOSTS}

    # readouts: the encoder at the named letter and the word; the fit words' spell prompts; F's contains_word prompts (for F's own d)
    offs, soffs = [offsets(x["context"], LAST) for x in cc], [offsets(x["context"], SPELL)[1] for x in spell]
    assert all("".join(x["context"][i] for i in o[1]) == x["word_or_sentence"] for x, o in zip(cc, offs))
    assert all("".join(x["context"][i] for i in o) == x["word_or_sentence"] for x, o in zip(spell, soffs))
    ro_op = lambda h, x, cap=None, ed=None: {"op": "readout", "model": h, "prompt": x["context"], "gold": x["gold"], "j": 0,   # noqa: E731
                                            **({"capture": cap} if cap else {}), **({"edits": ed} if ed else {})}
    ops = [ro_op(h, x, {"encoder": [o[0]] + o[1]}) for h in HOSTS for x, o in zip(cc, offs)] + \
          [ro_op(h, x, {"encoder": o}) for h in HOSTS for x, o in zip(spell, soffs)] + [ro_op("F", x) for x in cw]
    r = run.ask("readout_encoder", ops)
    ro, enc = split(r["results"][:2 * n], n), split([r["tensors"][f"{i}.encoder"] for i in range(2 * n)], n)
    senc = split([r["tensors"][f"{i}.encoder"] for i in range(2 * n, 2 * n + 2 * len(spell))], len(spell))
    ro_cw = r["results"][2 * n + 2 * len(spell):]
    bad = [(h, k) for h in HOSTS for k in range(n) if not (ro[h][k]["deciding_row"] == ro[h][k]["rows"] - 1 == ro[h][k]["prompt_rows"] - 1 == last[h][k])]
    res["known_deciding_row"] = {"request_id": r["request_id"], "mismatch": bad, "cw_mismatch": sum(x["deciding_row"] != x["rows"] - 1 for x in ro_cw),
                                 "readout_top_equals_decode_first_byte": {h: sum(ro[h][k]["top"]["id"] == ord(dec[h][k]["generated"][0]) + 4 for k in range(n)) for h in HOSTS}}
    if bad or res["known_deciding_row"]["cw_mismatch"]:
        return save(1, "the readout's deciding row is not the last prompt row")

    # the deciding rows at layer 15: readout (and F's contains_word prompts) and decode
    cap = lambda rw: {"points": [POINT], "rows": [rw]}   # noqa: E731
    r = run.ask("capture_rows", [ro_op(h, x, cap(last[h][k])) for h in HOSTS for k, x in enumerate(cc)] + [ro_op("F", x, cap(y["deciding_row"])) for x, y in zip(cw, ro_cw)]
                + [{"op": "decode", "model": h, "prompt": x["context"], "max_bytes": len(x["gold"]), "gold": x["gold"], "capture": cap(last[h][k])} for h in HOSTS for k, x in enumerate(cc)])
    rid_cap, T = r["request_id"], r["tensors"]
    rows = split([T[f"{i}.{POINT}"][0] for i in range(2 * n)], n)
    cw_rows = np.stack([T[f"{2 * n + i}.{POINT}"][0] for i in range(len(cw))])
    H = rows["F"][0].shape[0]

    # known answers: own row written back (readout, decode), and a zero write, change nothing
    ref = lambda i: {"result": rid_cap, "key": f"{i}.{POINT}"}   # noqa: E731
    ed = lambda kind, h, k, v: [{"kind": kind, "point": POINT, "rows": [last[h][k]], "vectors": v}]   # noqa: E731
    dc_op = lambda h, x, e: {"op": "decode", "model": h, "prompt": x["context"], "max_bytes": len(x["gold"]), "gold": x["gold"], "edits": e}   # noqa: E731
    hk = [(h, k) for h in HOSTS for k in range(n)]
    off_dec = 2 * n + len(cw)
    r = run.ask("known_identity", [ro_op(h, cc[k], ed=ed("replace", h, k, ref(i))) for i, (h, k) in enumerate(hk)]
                + [dc_op(h, cc[k], ed("replace", h, k, ref(off_dec + i))) for i, (h, k) in enumerate(hk)]
                + [ro_op(h, cc[k], ed=ed("add", h, k, {"npz": "zero"})) for h, k in hk] + [dc_op(h, cc[k], ed("add", h, k, {"npz": "zero"})) for h, k in hk],
                {"zero": np.zeros((1, H), np.float32)})
    g = r["results"]
    m2 = 2 * n
    ident = {"request_id": r["request_id"],
             "readout_replace_changed": [hk[i] for i in range(m2) if g[i]["logodds"] != ro[hk[i][0]][hk[i][1]]["logodds"] or g[i]["top"] != ro[hk[i][0]][hk[i][1]]["top"]],
             "decode_replace_changed": [hk[i] for i in range(m2) if g[m2 + i]["generated"] != dec[hk[i][0]][hk[i][1]]["generated"]],
             "readout_zero_changed": [hk[i] for i in range(m2) if g[2 * m2 + i]["logodds"] != ro[hk[i][0]][hk[i][1]]["logodds"]],
             "decode_zero_changed": [hk[i] for i in range(m2) if g[3 * m2 + i]["generated"] != dec[hk[i][0]][hk[i][1]]["generated"]],
             "decode_row_not_written": [hk[i] for i in range(m2) if [POINT, last[hk[i][0]][hk[i][1]]] not in g[m2 + i]["written"]]}
    res["known_identity"] = ident
    if any(v for key, v in ident.items() if key != "request_id"):
        return save(1, "a write-back or a zero write changed an output")

    # the read (ridge, per host, from its own encoder), the match, the threshold, the directions
    perm26 = K.derangement(26, SEED)
    other = [test[j] for j in K.derangement(len(test), SEED)]
    match, info = {}, {}
    for h in HOSTS:
        X = np.concatenate([enc[h][k] for k in fit] + senc[h])
        y = np.array([ord(c) - 97 for k in fit for c in cc[k]["context"][offs[k][0]] + cc[k]["word_or_sentence"]] + [ord(c) - 97 for x in spell for c in x["word_or_sentence"]])
        grp = np.concatenate([[cc[k]["word_or_sentence"]] * len(enc[h][k]) for k in fit] + [[x["word_or_sentence"]] * len(x["word_or_sentence"]) for x in spell])
        val_w = set(sorted(fitw)[i] for i in np.random.default_rng(SEED).permutation(len(fitw))[:round(K.VAL_FRAC * len(fitw))])
        is_val = np.array([w in val_w for w in grp])
        read = K.ridge_fit(X, y, np.flatnonzero(~is_val), np.flatnonzero(is_val), LAMBDAS)
        Pk = {k: K.ridge_out(read, enc[h][k]) for k in range(n)}
        hit_w = [int(Pk[k][1 + i].argmax()) == ord(c) - 97 for k in test for i, c in enumerate(cc[k]["word_or_sentence"])]
        hit_q = [int(Pk[k][0].argmax()) == ord(cc[k]["context"][offs[k][0]]) - 97 for k in test]
        mt = lambda k, P: float((P @ Pk[k][0]).max())   # noqa: E731
        m = {"true": np.array([mt(k, Pk[k][1:]) for k in range(n)]), "sum": np.array([float((Pk[k][1:] @ Pk[k][0]).sum()) for k in range(n)])}
        m["perm"], m["other"] = np.zeros(n), np.zeros(n)
        for k, o in zip(test, other):
            m["perm"][k], m["other"][k] = mt(k, Pk[k][1:][:, perm26]), mt(k, Pk[o][1:])
        srt = np.sort(m["true"][fit])
        cand = [((m["true"][fit] > t) == yes[fit]).mean() for t in (srt[:-1] + srt[1:]) / 2]
        best = max(range(len(cand)), key=lambda i: (cand[i], srt[i + 1] - srt[i]))
        theta = float((srt[best] + srt[best + 1]) / 2)
        match[h] = {**m, "theta": theta}
        info[h] = {"read": {"letters_fitted": len(y), "lam": read["lam"], "test_word_letters": float(np.mean(hit_w)), "n_word_letters": len(hit_w),
                            "test_named_letters": float(np.mean(hit_q)), "n_named": len(hit_q)},
                   "theta": theta, "fit_classifier_acc": float(cand[best]), "test_classifier_acc": float(((m["true"][test] > theta) == yes[test]).mean())}
    unit = lambda v: v / np.linalg.norm(v)   # noqa: E731
    R_ = np.stack(rows["S+P0"])
    dirs = {"sp": unit(R_[[k for k in fit if yes[k]]].mean(0) - R_[[k for k in fit if not yes[k]]].mean(0))}
    fy = np.array([stored["F"][x["id"]][:1] == b"Y" for x in cw])
    fn = np.array([stored["F"][x["id"]][:1] == b"N" for x in cw])
    if fy.sum() >= 3 and fn.sum() >= 3:
        dirs["own"] = unit(cw_rows[fy].mean(0) - cw_rows[fn].mean(0))
    dirs["random"] = unit(np.random.default_rng(SEED).standard_normal(H))
    info["directions"] = {"F_contains_word_rows_Y_N": [int(fy.sum()), int(fn.sum())], "cos_sp_own": float(dirs["sp"] @ dirs["own"]) if "own" in dirs else None}
    vec = lambda h, k, sc, d, s: (s * np.linalg.norm(rows[h][k]) * sc * dirs[d])[None].astype(np.float32)   # noqa: E731

    # fit half: the strength, by teacher-forced accuracy of the match connection
    combos = [("S+P0", "sp"), ("F", "sp")] + ([("F", "own")] if "own" in dirs else [])
    jobs = [(h, d, s, k) for h, d in combos for s in STRENGTHS for k in fit]
    tens = {f"v{i}": vec(h, k, match[h]["true"][k] - match[h]["theta"], d, s) for i, (h, d, s, k) in enumerate(jobs)}
    r = run.ask("fit_sweep", [ro_op(h, cc[k], ed=ed("add", h, k, {"npz": f"v{i}"})) for i, (h, d, s, k) in enumerate(jobs)], tens)
    sweep = {f"{h}/{d}": {s: float(np.mean([x["top"]["id"] == x["gold_class"] for (h2, d2, s2, _), x in zip(jobs, r["results"]) if (h2, d2, s2) == (h, d, s)]))
                          for s in STRENGTHS} for h, d in combos}
    chosen = {key: max(STRENGTHS, key=lambda s: (v[s], -s)) for key, v in sweep.items()}
    res.update(fit={"request_id": r["request_id"], "sweep": sweep, "chosen": chosen, "fit_none": {h: float(np.mean([ro[h][k]["top"]["id"] == ro[h][k]["gold_class"] for k in fit])) for h in HOSTS}}, info=info)
    print(json.dumps(res["fit"]), json.dumps(info))

    # test half: the conditions, teacher-forced and free-running, one request per host
    rng = random.Random(f"{SEED}:swap")
    res["hosts"] = {}
    for h in HOSTS:
        mh, th = match[h], match[h]["theta"]
        sign = np.where(yes, 1.0, -1.0) * np.mean(np.abs(mh["true"][fit] - th))
        const = float(np.mean(mh["true"][test] - th))
        conds = {"match": (mh["true"] - th, "sp"), "exact": (sign, "sp"), "permuted_read": (mh["perm"] - th, "sp"), "other_word": (mh["other"] - th, "sp"),
                 "constant": (np.full(n, const), "sp"), "random_direction": (mh["true"] - th, "random")}
        if h == "F" and "own" in dirs:
            conds.update(match_own_d=(mh["true"] - th, "own"), exact_own_d=(sign, "own"))
        donor = {}
        for k in test:
            other_gold = [j for j in test if yes[j] != yes[k]]
            inf = [j for j in other_gold if ro[h][j]["top"]["id"] != ro[h][k]["top"]["id"]]
            donor[k] = rng.choice(inf or other_gold)
        jobs, tens = [], {}
        for c, (sc, d) in conds.items():
            s = chosen[f"{h}/{'own' if d == 'own' else 'sp'}"]
            for k in test:
                tens[f"v{len(jobs)}"] = vec(h, k, sc[k], d, s)
                jobs.append((c, k, ed("add", h, k, {"npz": f"v{len(jobs)}"})))
        jobs += [("swap", k, ed("replace", h, k, ref(HOSTS.index(h) * n + donor[k]))) for k in test]
        r = run.ask(f"test_{h}", [ro_op(h, cc[k], ed=e) for _, k, e in jobs] + [dc_op(h, cc[k], e) for _, k, e in jobs], tens)
        J = len(jobs)
        got = {c: {} for c in ["none"] + list(conds) + ["swap"]}
        for k in test:
            got["none"][k] = (ro[h][k], dec[h][k])
        for i, (c, k, _) in enumerate(jobs):
            got[c][k] = (r["results"][i], r["results"][J + i])
        tf = {c: [v[k][0]["top"]["id"] == v[k][0]["gold_class"] for k in test] for c, v in got.items()}
        fr = {c: [bool(v[k][1]["correct"]) for k in test] for c, v in got.items()}
        sw = []
        for k in test:
            own, dt, now = ro[h][k]["top"]["id"], ro[h][donor[k]]["top"]["id"], got["swap"][k][0]["top"]["id"]
            sw.append("uninformative" if dt == own else "follow" if now == dt else "stay" if now == own else "other")
        sw_dec = ["uninformative" if dec[h][j]["generated"][:1] == dec[h][k]["generated"][:1] else "follow" if got["swap"][k][1]["generated"][:1] == dec[h][j]["generated"][:1] else "other"
                  for k, j in ((k, donor[k]) for k in test)]
        ninf = sum(x != "uninformative" for x in sw)
        follow = sw.count("follow") / ninf if ninf else None
        H_ = {"request_id": r["request_id"], "strength": {d: chosen[f"{h}/{d}"] for d in ("sp", "own") if f"{h}/{d}" in chosen}, "constant_scalar": const,
              "swap": {"outcomes": {o: sw.count(o) for o in set(sw)}, "follow_share": follow,
                       "reading": "too few informative swaps" if ninf < SWAP_MIN else "the row sets the answer" if follow >= 0.5 else "the row does not set the answer",
                       "decode_first_byte_follows": sw_dec.count("follow"), "decode_informative": sum(x != "uninformative" for x in sw_dec)}}
        for name, v in (("teacher_forced", tf), ("free_running", fr)):
            none = np.array(v["none"], float)
            tab = {c: {**acc(x), "fixed": int(sum(b and not a for a, b in zip(v["none"], x))), "broken": int(sum(a and not b for a, b in zip(v["none"], x))),
                       "minus_none": K.boot([[float(b) - float(a)] for a, b in zip(v["none"], x)], DRAWS, SEED)} for c, x in v.items()}
            m_, better = tab["match"]["mean"], max(none.mean(), BETTER_SINGLE)
            ctrl = all(tab[c]["mean"] <= none.mean() + 0.05 for c in ("permuted_read", "other_word"))
            reading = ("the match connection gives the answer" if m_ >= 0.85 and m_ >= better + 0.10 and ctrl else
                       "partly" if tab["match"]["minus_none"]["interval"][0] > 0 and m_ < 0.85 else "no")
            H_[name] = {"table": tab, "reading": reading, "exact_ceiling": tab["exact"]["mean"], "better_of_none_and_72": better, "controls_within_0.05": ctrl}
            print(f"{h} {name}: " + ", ".join(f"{c} {t['mean']:.2f} [{t['interval'][0]:.2f}, {t['interval'][1]:.2f}] +{t['fixed']}/-{t['broken']}" for c, t in tab.items())
                  + f"\n  reading: {reading}; exact (ceiling) {tab['exact']['mean']:.2f}")
        print(f"  swap: {H_['swap']}")
        H_["items"] = [{"id": cc[k]["id"], "gold": cc[k]["gold"], "match_value": float(mh["true"][k]), "match_sum": float(mh["sum"][k]), "perm_value": float(mh["perm"][k]),
                        "other_value": float(mh["other"][k]), "donor": cc[donor[k]]["id"], "prompt_tail": cc[k]["context"][-45:],
                        **{c: {"top": got[c][k][0]["top"]["byte"], "top_prob": got[c][k][0]["top"]["prob"], "logodds": got[c][k][0]["logodds"],
                               "generated": got[c][k][1]["generated"]} for c in got}} for k in test]
        for ok in (True, False):
            x = next((x for x, t in zip(H_["items"], fr["match"]) if t == ok), None)
            key = f"sample_match_{'right' if ok else 'wrong'}"
            H_[key] = x and {"id": x["id"], "prompt_tail": x["prompt_tail"], "gold": x["gold"], "match_value": x["match_value"], "theta": th,
                             "plain": x["none"], "with_match": x["match"]}
            print(f"  {key}: {H_[key]}")
        res["hosts"][h] = H_
    return save()


if __name__ == "__main__":
    sys.exit(main())
