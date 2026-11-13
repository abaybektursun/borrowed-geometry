"""Question 7: does F's early rows over the source text close the join's gap on spell, spell_inverse and contains_word? Host O plain (no
join; the server has no attention-level operation) decodes the items of `join_2` that F answered and the join did not, with F's rows whose
byte spans equal O rows' written in place of them: rows inside the last line's quoted source span at one point (input, 1, 3, 5), and every
matched prompt row at the input (the wide version); S's rows the same as the no-skill control; 15 items per task that both answered as the
harm check. Readings per task (frozen by the coordinator): "F's early rows carry it" when the best single-point condition, chosen on a fit
half of the items, fixes at least half of the test-half items and S's rows at that point fix at most a quarter as many; "partly" when it
fixes at least a fifth with the paired interval above 0; "no" otherwise.

    PYTHONPATH=. python studies/bytegraft/bench/q_letter_rows.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_2
"""
import argparse
import collections
import json
import random
import re
import sys

from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session
from studies.bytegraft.bench.q_emergent_contains import OUT
from studies.bytegraft.bench.q_match_contains import R, SEED, Run
from studies.bytegraft.bench.q_match_contains2 import BANK, boot

TASKS, POINTS, HARM_N = ("spell", "spell_inverse", "contains_word"), ["input", "1", "3", "5"], 15
JOIN2 = R + "join/join_2/out/decodes.jsonl"


def source_bytes(context: str) -> tuple:
    """[start, end) byte offsets of the last line's last quoted string (`bytegraft_rand.source_span` on bytes; sentences may be non-ASCII)."""
    b = context.encode("utf-8")
    l0 = b.rfind(b"\n") + 1
    m = list(re.finditer(rb'" (.*?) "', b[l0:]))[-1]
    return l0 + m.start(1), l0 + m.end(1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    pub = {x["id"]: x for x in map(json.loads, read_uri(f"{BANK}/published.jsonl", PROFILE).decode().splitlines())}
    j2 = collections.defaultdict(dict)
    for x in map(json.loads, read_uri(JOIN2, PROFILE).decode().splitlines()):
        j2[x["id"]][x["condition"]] = x
    gap = {t: sorted(i for i, v in j2.items() if v["F"]["task"] == t and v["F"]["correct"] and not v["all"]["correct"]) for t in TASKS}
    harm = {t: random.Random(f"{SEED}:q7:harm:{t}").sample(sorted(i for i, v in j2.items() if v["F"]["task"] == t and v["F"]["correct"] and v["all"]["correct"]), HARM_N) for t in TASKS}
    ids = [i for t in TASKS for i in gap[t] + harm[t]]
    items, n = [pub[i] for i in ids], len(ids)
    run, res = Run(session(a.session)), {"gap_items": {t: len(gap[t]) for t in TASKS}, "harm_items": HARM_N}
    OUT.mkdir(parents=True, exist_ok=True)

    def save(why=None):
        res.update(requests=run.log, server_seconds=round(sum(x["seconds"] for x in run.log), 1), stopped=why)
        (OUT / "letter_rows.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"stopped: {why}" if why else "done", f"; {len(run.log)} requests, {res['server_seconds']} server seconds")
        return 1 if why else 0

    dc = lambda h, x, e=None, cap=None: {"op": "decode", "model": h, "prompt": x["context"], "max_bytes": len(x["gold"].encode("utf-8")), "gold": x["gold"],   # noqa: E731
                                         **({"edits": e} if e else {}), **({"capture": cap} if cap else {})}
    r = run.ask("spans", [{"op": "spans", "model": h, "prompt": x["context"]} for h in ("O", "F", "S") for x in items])
    sp = {(h, k): r["results"][i * n + k]["spans"] for i, h in enumerate(("O", "F", "S")) for k in range(n)}
    src, wide, share = {}, {}, collections.defaultdict(list)
    for k, x in enumerate(items):
        s0, s1 = source_bytes(x["context"])
        pos = {tuple(s): i for i, s in enumerate(sp[("O", k)])}
        over = [i for i, (b, e) in enumerate(sp[("O", k)]) if b < s1 and e > s0]
        for h in ("F", "S"):
            wide[(h, k)] = [(i, pos[tuple(s)]) for i, s in enumerate(sp[(h, k)] or []) if i > 0 and tuple(s) in pos]
            src[(h, k)] = [(f, o) for f, o in wide[(h, k)] if o in over]
            share[f"{h}/{x['task']}"].append(len(src[(h, k)]) / len(over))
    res["spans"] = {"request_id": r["request_id"], "source_rows_matched_share": {key: sum(v) / len(v) for key, v in share.items()},
                    "items_without_source_match": {h: sum(not src[(h, k)] for k in range(n)) for h in ("F", "S")}}
    print(res["spans"], flush=True)

    # captures: F's and S's matched rows (source rows at the four points, every matched row at the input); O's own rows the same, for the
    # write-back; O's plain decode is the known answer against join_2's stored O-alone text
    caps = [(h, k, kind) for h in ("F", "S") for k in range(n) for kind in ("src", "wide") if (src if kind == "src" else wide)[(h, k)]]
    rows_of = lambda h, k, kind, side: [pair[side] for pair in (src if kind == "src" else wide)[(h, k)]]   # noqa: E731
    capF = [dc(h, items[k], cap={"points": POINTS if kind == "src" else ["input"], "rows": rows_of(h, k, kind, 0)}) for h, k, kind in caps]
    capO = [dc("O", items[k], cap={"points": POINTS if kind == "src" else ["input"], "rows": rows_of(h, k, kind, 1)}) for h, k, kind in caps if h == "F"]
    r = run.ask("plain_and_capture", [dc("O", x) for x in items] + capF + capO)
    rid, plain = r["request_id"], r["results"][:n]
    ref = {c: n + i for i, c in enumerate(caps)} | {("O",) + c[1:]: n + len(caps) + i for i, c in enumerate([c for c in caps if c[0] == "F"])}
    differ = [x["id"] for x, d in zip(items, plain) if d["generated"] != j2[x["id"]]["O_plain"]["generated"]]
    res["known_plain"] = {"request_id": rid, "differ": differ}
    if differ:
        return save("O's plain decodes differ from join_2's stored O-alone texts")
    put = lambda p, rows, i: {"kind": "replace", "point": p, "rows": rows, "vectors": {"result": rid, "key": f"{i}.{p}"}}   # noqa: E731
    back = [(k, [put("input", rows_of("F", k, "wide", 1), ref[("O", k, "wide")])] + ([put(p, rows_of("F", k, "src", 1), ref[("O", k, "src")]) for p in POINTS[1:]] if src[("F", k)] else []))
            for k in range(n) if wide[("F", k)]]
    jobs = [(f"{h}@{p}", k, [put(p, rows_of(h, k, "src", 1), ref[(h, k, "src")])]) for h in ("F", "S") for p in POINTS for k in range(n) if src[(h, k)]]
    jobs += [(f"{h}_wide@input", k, [put("input", rows_of(h, k, "wide", 1), ref[(h, k, "wide")])]) for h in ("F", "S") for k in range(n) if wide[(h, k)]]
    r = run.ask("identity_and_conditions", [dc("O", items[k], e) for k, e in back] + [dc("O", items[k], e) for _, k, e in jobs])
    changed = [items[k]["id"] for (k, _), x in zip(back, r["results"]) if x["generated"] != plain[k]["generated"]]
    res["known_identity"] = {"request_id": r["request_id"], "items": len(back), "changed": changed}
    if changed:
        return save("O's own rows written back changed an output")
    right = {"O_alone": {k: bool(plain[k]["correct"]) for k in range(n)}} | {f"{h}@{p}": {} for h in ("F", "S") for p in POINTS} | {f"{h}_wide@input": {} for h in ("F", "S")}
    gen = {}
    for (c, k, _), x in zip(jobs, r["results"][len(back):]):
        right.setdefault(c, {})[k], gen[(c, k)] = bool(x["correct"]), x["generated"]

    # per task: the gap items in halves by word, the point chosen on the fit half, readings on the test half; the harm check
    res["tasks"] = {}
    for t in TASKS:
        ks = [ids.index(i) for i in gap[t]]
        words = sorted({items[k]["word_or_sentence"] for k in ks})
        random.Random(f"{SEED}:q7:half:{t}").shuffle(words)
        fit = [k for k in ks if items[k]["word_or_sentence"] in set(words[:len(words) // 2])]
        test = [k for k in ks if k not in fit]
        fixes = lambda c, kk: sum(right[c].get(k, right["O_alone"][k]) and not right["O_alone"][k] for k in kk)   # noqa: E731
        best = max([f"F@{p}" for p in POINTS], key=lambda c: (fixes(c, fit), -POINTS.index(c[2:])))
        tw = [items[k]["word_or_sentence"] for k in test]
        diff = boot([float(right[best].get(k, right["O_alone"][k])) - float(right["O_alone"][k]) for k in test], tw)
        sbest = "S@" + best[2:]
        reading = ("F's early rows carry it" if fixes(best, test) >= len(test) / 2 and fixes(sbest, test) <= fixes(best, test) / 4 else
                   "partly" if fixes(best, test) >= len(test) / 5 and diff["interval"][0] > 0 else "no")
        hk = [ids.index(i) for i in harm[t]]
        conds = list(right)
        res["tasks"][t] = {"fit": len(fit), "test": len(test), "best_on_fit": best, "reading": reading, "best_minus_O_test": diff,
                           "fixes_test": {c: fixes(c, test) for c in conds}, "wide_fixes_test": fixes("F_wide@input", test),
                           "gap_all": {c: {**boot([right[c].get(k, right["O_alone"][k]) for k in ks], [items[k]["word_or_sentence"] for k in ks]),
                                           "applied": sum(k in right[c] for k in ks), "fixed": fixes(c, ks),
                                           "broken": sum(right["O_alone"][k] and not right[c].get(k, True) for k in ks)} for c in conds},
                           "harm": {c: {"right": sum(right[c].get(k, right["O_alone"][k]) for k in hk), "of": len(hk),
                                        "broken": sum(right["O_alone"][k] and not right[c].get(k, True) for k in hk)} for c in conds}}
        k0 = next((k for k in ks if (best, k) in gen and right[best][k] != right["O_alone"][k]), ks[0])
        res["tasks"][t]["sample"] = {"id": items[k0]["id"], "last_line": items[k0]["context"].split("\n")[-1], "gold": items[k0]["gold"],
                                     "O_alone": plain[k0]["generated"], best: gen.get((best, k0)), "F_joined_stored": j2[items[k0]["id"]]["all"]["generated"]}
        g = res["tasks"][t]
        print(f"{t}: fit {len(fit)} test {len(test)}, best {best}, test fixes {g['fixes_test']}, reading: {reading}; wide fixes {g['wide_fixes_test']}")
        print("  gap items, all:", {c: (round(v["mean"], 2), v["fixed"], v["broken"], v["applied"]) for c, v in g["gap_all"].items()})
        print("  harm:", {c: (v["right"], v["broken"]) for c, v in g["harm"].items()}, "| sample:", g["sample"], flush=True)
    return save()


if __name__ == "__main__":
    sys.exit(main())
