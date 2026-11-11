"""The text route for connector_O's free-running result: O and O + P0 decode connector_O's 25 real and 25 random test items three ways,
through the bench server's `decode`: the stored prompt; the last line's quoted source word written with a space between letters; and
also every few-shot line's source word written so. Correct is `token_decode`'s own rule (the server's `correct`). Known answer: the
stored prompt's text equals connector_O's stored plain decode on every item, else the script stops before the two new prompts.

    PYTHONPATH=. python studies/bytegraft/bench/q_text_route.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 \\
      --conn s3://pg-lineage-769063704696/results/bytegraft/connector/connector_o_1/out --out studies/bytegraft/results/bench_q1
"""
import argparse
import json
import pathlib
import re
import sys

from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session

LINE = re.compile(r'^(Spell out the word " )([a-z]+)( "\. Answer: ".*)$')


def spaced(prompt: str, every: bool) -> str:
    """The prompt with the last line's source word (and, when `every`, each few-shot line's) written with a space between letters."""
    lines = prompt.split("\n")
    out = []
    for k, ln in enumerate(lines):
        m = LINE.match(ln)
        assert m, f"line {k} is not the spell template: {ln!r}"
        out.append(m[1] + " ".join(m[2]) + m[3] if (every or k == len(lines) - 1) else ln)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--conn", required=True, help="connector_o_1's out/ (decodes.jsonl, items.jsonl)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {x["id"]: x for x in map(json.loads, read_uri(f"{a.conn}/items.jsonl", PROFILE).decode().splitlines())}
    decs = [json.loads(x) for x in read_uri(f"{a.conn}/decodes.jsonl", PROFILE).decode().splitlines()]
    c = session(a.session)
    res = {"conn": a.conn, "hosts": {}}
    for host in ("O", "O+P0"):
        ds = [d for d in decs if d["host"] == host]
        assert [d["kind"] for d in ds].count("real") == 25 and [d["kind"] for d in ds].count("rand") == 25, host
        prompts = {"stored": [items[d["item"]]["context"] for d in ds]}
        prompts["last_spaced"] = [spaced(p, False) for p in prompts["stored"]]
        prompts["all_spaced"] = [spaced(p, True) for p in prompts["stored"]]
        golds = [items[d["item"]]["gold"] for d in ds]
        assert golds == [d["gold"] for d in ds], host
        got, rid, sec = {}, {}, {}
        for way in ("stored", "last_spaced", "all_spaced"):
            r = c.ask([{"op": "decode", "model": host, "prompt": p, "max_bytes": len(g.encode("utf-8")), "gold": g}
                       for p, g in zip(prompts[way], golds)])
            got[way], rid[way], sec[way] = r["results"], r["request_id"], r["seconds"]
            if way == "stored":
                differ = [(d["item"], x["generated"], d["plain"]) for d, x in zip(ds, r["results"]) if x["generated"] != d["plain"]]
                res["hosts"][host] = {"known_stored_plain": {"items": len(ds), "differ": differ, "request_id": rid[way]}}
                print(f"{host}: stored prompt reproduces connector_O's plain decode on {len(ds) - len(differ)} of {len(ds)} items")
                if differ:
                    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
                    (pathlib.Path(a.out) / "text_route.json").write_text(json.dumps(res, indent=1))
                    print(f"known answer failed: {differ[:3]}")
                    return 1
        h = res["hosts"][host]
        h["request_ids"], h["server_seconds"] = rid, sec
        h["items"] = [{"item": d["item"], "kind": d["kind"], "gold": d["gold"], "stored_plain": d["plain"], "stored_plain_correct": d["plain_correct"],
                       "stored_own": d["own"]["generated"], "stored_own_correct": d["own"]["correct"],
                       "stored_bolmo": d["bolmo"]["generated"], "stored_bolmo_correct": d["bolmo"]["correct"],
                       **{w: got[w][k]["generated"] for w in got}, **{f"{w}_correct": bool(got[w][k]["correct"]) for w in got},
                       "prompt_last_spaced_tail": prompts["last_spaced"][k][-60:]} for k, d in enumerate(ds)]
        for kind in ("real", "rand"):
            its = [x for x in h["items"] if x["kind"] == kind]
            plain = [x["stored_plain_correct"] for x in its]
            cell = {"items": len(its), "stored_plain": sum(plain), "stored_joined_own": sum(x["stored_own_correct"] for x in its),
                    "stored_joined_bolmo": sum(x["stored_bolmo_correct"] for x in its), "stored_prompt": sum(x["stored_correct"] for x in its)}
            for w in ("last_spaced", "all_spaced"):
                ok = [x[f"{w}_correct"] for x in its]
                cell[w] = {"right": sum(ok), "fixed": sum(o and not p for o, p in zip(ok, plain)), "broken": sum(p and not o for o, p in zip(ok, plain))}
            cell["joined_own_fixed_broken"] = [sum(x["stored_own_correct"] and not x["stored_plain_correct"] for x in its),
                                               sum(x["stored_plain_correct"] and not x["stored_own_correct"] for x in its)]
            h[kind] = cell
            print(f"{host} {kind}: plain {cell['stored_plain']}/25 (ours {cell['stored_prompt']}), last word spaced {cell['last_spaced']}, "
                  f"all words spaced {cell['all_spaced']}, connector own {cell['stored_joined_own']}, Bolmo directions {cell['stored_joined_bolmo']}")
        for w in ("last_spaced", "all_spaced"):
            for ok in (True, False):
                x = next((x for x in h["items"] if x[f"{w}_correct"] == ok), None)
                if x:
                    print(f"  sample {w} {'right' if ok else 'wrong'}: {x['item']} prompt ...{x['prompt_last_spaced_tail']!r} gold {x['gold']!r} wrote {x[w]!r}")
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(a.out) / "text_route.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
