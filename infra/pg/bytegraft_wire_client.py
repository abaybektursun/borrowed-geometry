"""`wire`'s laptop side (no torch, no models): score or decode specs through the service, sweep a list, forward selection over candidate
parts, the board's best. The store is the service's public prefix; <run prefix> is the run's own (its liveness, out/board.jsonl, stop.json).
Requests go through `bytegraft_select_client.ask`.

    python -m infra.pg.bytegraft_wire_client sweep <store> <specs.json> --run <run prefix> [--requester <name>] [--out <json>]
    python -m infra.pg.bytegraft_wire_client decode <store> <specs.json> --run <run prefix> [--requester <name>] [--out <json>]
    python -m infra.pg.bytegraft_wire_client greedy <store> <candidates.json> --run <run prefix> [--start <spec.json>] [--requester <name>]
    python -m infra.pg.bytegraft_wire_client match <store> --run <run prefix> --out <match.json> [--requester <name>]
    python -m infra.pg.bytegraft_wire_client screen <store> --run <run prefix> --out <screen.json> [--requester <name>]
    python -m infra.pg.bytegraft_wire_client candidates <match.json|screen.json> --of <matrix> (--k <k> | --top <n>) --out <candidates.json>
    python -m infra.pg.bytegraft_wire_client top <run prefix> [N]
    python -m infra.pg.bytegraft_wire_client stop <run prefix>

A spec is a JSON list of parts (`bytegraft_wire`'s docstring); specs.json is a list of specs; candidates.json is a list of parts of any
kind (greedy adds one per step). `candidates` turns a match or screen matrix (rows host heads, columns donor heads) into one-pair weights
parts [host layer, host head, F layer, F head]: with --k, for every donor head the k host heads of largest value; with --top, the n
pairs of largest value overall. <matrix> is a key of the file: a match file has F, S, F_no_bos, S_no_bos, F_last_line, S_last_line
(an S matrix's head j stands for F's head j); a screen file has F.
"""
from __future__ import annotations

import argparse
import json

from infra.pg import bytegraft_select_client as SC


def request(store, run, requester: str, kind: str, specs: list) -> list:
    resp = SC.ask(store, requester, {"kind": kind, "specs": specs}, run)
    assert "results" in resp, resp
    return resp["results"]


def greedy(store, run, candidates: list, start: list, requester: str) -> list:
    """Forward selection: from `start`, score every remaining candidate added to the current spec in one request; keep the best while it
    raises the fit score; the path [(added part, score)]."""
    cur = list(start)
    base = request(store, run, requester, "score", [cur])[0]["score"]
    path, left = [{"added": None, "score": base}], list(candidates)
    while left:
        res = request(store, run, requester, "score", [cur + [c] for c in left])
        assert not any("refused" in r for r in res), f"greedy stops at step {len(path)}: the run's cap refused specs ({next(r['refused'] for r in res if 'refused' in r)})"
        k = max(range(len(left)), key=lambda i: (res[i].get("score", float("-inf")), -i))
        if "score" not in res[k] or res[k]["score"] <= path[-1]["score"]:
            break
        cur.append(left.pop(k))
        path.append({"added": cur[-1], "score": res[k]["score"]})
        print(f"step {len(path) - 1}: +{json.dumps(cur[-1])} -> {res[k]['score']:.4f}", flush=True)
    return path


def candidates(mt: dict, of: str, k: int = None, top: int = None) -> list:
    """One-pair weights parts from a matrix (rows host heads i, columns donor heads j): for each j the k i of largest value, or the
    `top` (i, j) of largest value overall."""
    assert of in mt and isinstance(mt[of], list), f"{of}: not a matrix of this file ({sorted(k_ for k_, v in mt.items() if isinstance(v, list))})"
    m, nh = mt[of], int(len(mt[of]) ** 0.5)
    assert (k is None) != (top is None), "give k or top"
    part = lambda i, j: {"part": "weights", "pairs": [[i // nh, i % nh, j // nh, j % nh]]}      # noqa: E731
    if top is not None:
        return [part(i, j) for i, j in sorted(((i, j) for i in range(len(m)) for j in range(len(m))), key=lambda q: (-m[q[0]][q[1]], q))[:top]]
    return [part(i, j) for j in range(len(m)) for i in sorted(range(len(m)), key=lambda i: (-m[i][j], i))[:k]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "decode", "greedy"):
        p = sub.add_parser(name)
        p.add_argument("store")
        p.add_argument("file")
        p.add_argument("--run", required=True)
        p.add_argument("--requester", default="laptop")
        p.add_argument("--out")
        if name == "greedy":
            p.add_argument("--start")
    for name in ("match", "screen"):
        mp = sub.add_parser(name)
        mp.add_argument("store")
        mp.add_argument("--run", required=True)
        mp.add_argument("--out", required=True)
        mp.add_argument("--requester", default="laptop")
    cp = sub.add_parser("candidates")
    cp.add_argument("file")
    cp.add_argument("--of", required=True)
    cp.add_argument("--k", type=int)
    cp.add_argument("--top", type=int)
    cp.add_argument("--out", required=True)
    t = sub.add_parser("top")
    t.add_argument("run")
    t.add_argument("n", nargs="?", type=int, default=10)
    s = sub.add_parser("stop")
    s.add_argument("run")
    a = ap.parse_args()
    if a.cmd in ("sweep", "decode", "greedy"):
        store, run, items = SC.store_of(a.store), SC.store_of(a.run), json.loads(open(a.file).read())
        if a.cmd == "greedy":
            res = greedy(store, run, items, json.loads(open(a.start).read()) if a.start else [], a.requester)
        else:
            res = request(store, run, a.requester, "score" if a.cmd == "sweep" else "decode", items)
        text = json.dumps(res, indent=1)
        print(text) if not a.out else open(a.out, "w").write(text)
    elif a.cmd in ("match", "screen"):
        resp = SC.ask(SC.store_of(a.store), a.requester, {"kind": a.cmd}, SC.store_of(a.run))
        assert "results" in resp, resp
        open(a.out, "w").write(json.dumps(resp["results"][0]))
        print(f"{a.cmd}: written to {a.out}")
    elif a.cmd == "candidates":
        c = candidates(json.loads(open(a.file).read()), a.of, a.k, a.top)
        open(a.out, "w").write(json.dumps(c))
        print(f"{len(c)} candidate parts written to {a.out}")
    elif a.cmd == "top":
        rows = [json.loads(x) for x in SC.store_of(a.run).get("out/board.jsonl").decode().splitlines() if x.strip()]
        for r in sorted([r for r in rows if r.get("score") is not None], key=lambda r: -r["score"])[:a.n]:
            print(f"{r['score']:.4f} share {r['share']:.3f}  {json.dumps(r['spec'])}")
    else:
        SC.store_of(a.run).put("stop.json", b"{}")


if __name__ == "__main__":
    main()
