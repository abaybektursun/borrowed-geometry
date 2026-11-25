"""Claim 7: bench question 1 (text route), from the raw bench_1 request/result files of text_route.json's request ids. Token rule:
generated[:L] == gold. Also: is the gold present verbatim in the spaced prompt (the last line's quoted string)?"""
import json, re
S = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/bench/bench_1"
R = "/Users/abaybektursun/projects/interp_research-bytegraft-audit2/studies/bytegraft/results/bench_q1/text_route.json"
C = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/connector/connector_o_1/out"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_bench_q1.json"
res = json.load(open(R))
items = {x["id"]: x for x in map(json.loads, open(f"{C}/items.jsonl"))}
dec = [json.loads(l) for l in open(f"{C}/decodes.jsonl")]
LAST = re.compile(r'Spell out the word " ([a-z ]+) "\. Answer: "$')
out = {"cells": {}, "mismatch_with_stored_correct": 0, "examples": {}}
for host, h in res["hosts"].items():
    ds = [d for d in dec if d["host"] == host]
    for way, rid in h["request_ids"].items():
        req = json.load(open(f"{S}/in_{rid}.json"))
        got = json.load(open(f"{S}/out_{rid}.json"))
        assert got["request_id"] == rid and got["error"] in (None, "", []) and len(req) == len(got["results"]) == 50
        for kind in ("real", "rand"):
            n = right = verbatim = copy_of_quoted = 0
            for d, q, r in zip(ds, req, got["results"]):
                assert q["model"] == host and q["gold"] == d["gold"]
                if d["kind"] != kind:
                    continue
                g = q["gold"].encode()
                gen = r["generated"].encode("latin-1") if all(ord(c) < 256 for c in r["generated"]) else r["generated"].encode()
                ok = gen[:len(g)] == g
                n += 1; right += ok
                quoted = LAST.search(q["prompt"])[1]
                verbatim += (" " + quoted) == q["gold"]
                copy_of_quoted += gen[:len(g)] == (" " + quoted).encode()[:len(g)]
                if bool(r.get("correct", ok)) != ok:
                    out["mismatch_with_stored_correct"] += 1
                if way == "last_spaced" and host == "O":
                    out["examples"].setdefault(f"{host}|{kind}", []).append({"tail": q["prompt"][-45:], "gold": q["gold"], "wrote": r["generated"]}) if len(out["examples"].get(f"{host}|{kind}", [])) < 3 else None
            out["cells"][f"{host}|{way}|{kind}"] = {"n": n, "right": right, "gold_verbatim_in_prompt": verbatim, "output_equals_quoted_string": copy_of_quoted}
json.dump(out, open(OUT, "w"), indent=1)
for k, v in out["cells"].items():
    print(k, v)
print("mismatch", out["mismatch_with_stored_correct"])
for k, v in out["examples"].items():
    print(k, v)
