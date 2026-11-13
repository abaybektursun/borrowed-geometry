"""`wire`'s laptop side (no torch, no models): score or decode specs through the service, sweep a list, forward selection over candidate
parts, the board's best. The store is the service's public prefix; <run prefix> is the run's own (its liveness, out/board.jsonl, stop.json).
Requests go through `bytegraft_select_client.ask`.

    python -m infra.pg.bytegraft_wire_client sweep <store> <specs.json> --run <run prefix> --out <results.jsonl> [--chunk 2048] [--requester <name>]
    python -m infra.pg.bytegraft_wire_client pairs --out <specs.json> [--host-layers N --host-heads N | --run <run prefix>]
    python -m infra.pg.bytegraft_wire_client count <store> <specs.json> --run <run prefix> [--items check|select|test|fresh] [--requester <name>] [--out <file>]
    python -m infra.pg.bytegraft_wire_client decode <store> <specs.json> --run <run prefix> [--items check|select|test|fresh] [--compare <request id | store/responses/id.json>] [--requester <name>] [--out <json>]
    python -m infra.pg.bytegraft_wire_client greedy <store> <candidates.json> --run <run prefix> [--start <spec.json>] [--by seq|exact|first|decode|count] [--items check|select] [--requester <name>]
    python -m infra.pg.bytegraft_wire_client sgreedy <store> <candidates.json> --run <run prefix> [--start <spec.json>] [--by seq|exact|first|count] [--items check|select] [--lead N|all] [--every N] [--requester <name>] [--out <file>]
    python -m infra.pg.bytegraft_wire_client offlist --wiring <spec.json> --with mean|S --out <specs.json>
    python -m infra.pg.bytegraft_wire_client grid --from <kind:layer:what,...> --to <kind:layer,...> [--scales 0.25,0.5,1] [--wiring <spec.json>] [--controls] --out <specs.json>
    python -m infra.pg.bytegraft_wire_client offsteps <specs.json> <results.json|results.jsonl> --by count|seq [--sizes 1,2,4,...] --out <specs.json>
    python -m infra.pg.bytegraft_wire_client progress <run prefix> <request id>
    python -m infra.pg.bytegraft_wire_client match <store> --run <run prefix> --out <match.json> [--requester <name>]
    python -m infra.pg.bytegraft_wire_client screen <store> --run <run prefix> --out <screen.json> [--requester <name>]
    python -m infra.pg.bytegraft_wire_client candidates <match.json|screen.json> --of <matrix> (--k <k> | --top <n>) --out <candidates.json>
    python -m infra.pg.bytegraft_wire_client fetch <store> <request id> --out <file>
    python -m infra.pg.bytegraft_wire_client top <run prefix> [N]
    python -m infra.pg.bytegraft_wire_client stop <run prefix>

A spec is a JSON list of parts (`bytegraft_wire`'s docstring); specs.json is a list of specs. `count` reads a decode list by one
teacher-forced pass per item and spec, the target's bytes read as `bytegraft_wire.by_bytes` reads them (right counts per spec and task,
one row per item at the run's out/counts/<request id>.jsonl); it takes "donor": "S" and "other": true, and replaces most list decodes.
`offlist` writes the standard list of F's parts switched off for a wiring (weights parts from F): the wiring with nothing switched off,
then each of F's 256 body heads alone and each of its 16 body MLPs alone (273 specs, each with a donor_off part; `bytegraft_wire.
off_reason`). `offsteps` reads that list's results (a score or count response's results in the list's order, or a sweep's JSONL) and
writes the cumulative specs: the parts ordered by how little switching each off alone changed the value (|value − the wiring's with
nothing off|, count's share or seq; ties in list order), switched off together in growing sets of --sizes parts (default 1, 2, 4, ...
and all). `sgreedy` runs the greedy inside the service (`bytegraft_wire.greedy_path`): each step rescores the --lead candidates of largest value
at their last scoring (default 40), and all of them at the first step, every --every steps (default 5) and before it stops; --lead all
rescores every candidate at every step, as `greedy` here does. Each step goes to the board and to the run's out/greedy/<request id>.json,
which `progress` prints while the request runs. On Pythia, out and direct take map U, and out
names its layers as [F layer, host layer] pairs; the default is `bytegraft_wire.proportional_layers`, F layer l to host layer
floor(l * 24 / 16 + 1/2) (0 to 0, 1 to 2, ..., 15 to 23), and the run's metrics.json step `map_readout` holds that spec. `sweep` sends the list --chunk specs per
request and appends each result, with its index i in the list, to results.jsonl as each response arrives; indices already in the file
are not sent again, so the same command after a lost connection resumes; rows already there and the board rows `top` reads must carry
the run's score_gold (what seq and exact read), or the command stops. `pairs` writes every single-pair weights spec (256 x 256). The
service scores weights-only specs several to a forward, so a sweep or a greedy step over weights parts takes that path. `pairs` lists
every host head against every F head: the host's geometry from --host-layers and --host-heads, or from the run's metrics.json (step
`fit`, `host_geo`), 16 x 16 when neither is given (Pythia: 24 x 16 host heads x 256 F heads, 98,304 specs); candidates.json is a list of parts of any
kind (greedy adds one per step, choosing by seq, the whole teacher-forced answer's mean gold log-probability over the host alone's,
ties by exact, the share of fit items with every gold token the argmax (the default); by exact, ties by seq; by first, the gain in gold
log-odds at the host's first departure (the score so far, named first in responses and on the board); or by strict decoded accuracy on
the named list, or by count on it). Decode
lists: check, the 40 dev items every decode used so far; select, 120 more (30 per task), outside both hosts' fit items and the 40;
test and fresh, route_1's 160 published and 80 fresh edit items, for the final read of a chosen wiring (the board marks each use with
the requester). A decode writes its per-item rows to the run's out/decodes/<request id>.jsonl as each item finishes (the response gives the path);
with --compare it also says, per spec, whether its strict count equals an earlier response's. Every command that submits prints each
request's id first; `fetch` collects a response later without resubmitting.
Store calls retry a failed aws CLI call (`bytegraft_bench_client.aws`). `candidates` turns a match or screen matrix (rows host heads, columns donor heads) into one-pair weights
parts [host layer, host head, F layer, F head]: with --k, for every donor head the k host heads of largest value; with --top, the n
pairs of largest value overall. <matrix> is a key of the file: a match file has F, S, F_no_bos, S_no_bos, F_last_line, S_last_line
(an S matrix's head j stands for F's head j); a screen file has F.
"""
from __future__ import annotations

import argparse
import json
import os

from infra.pg import bytegraft_select_client as SC


def ask(store, run, requester: str, body: dict) -> tuple:
    """Submits one request, prints its id first (`fetch` collects its response later), and waits for the response. (id, response)."""
    name = SC.submit(store, requester, body)
    print(f"request {name}", flush=True)
    return name, SC.wait_for(store, name, run)


def fetch(store, name: str, out_path: str) -> dict:
    """The response to a request submitted earlier, written to `out_path`; raises when it is not there yet."""
    assert any(n_ == f"{name}.json" for _, n_ in store.list("responses")), f"{name}: no response yet"
    resp = json.loads(store.get(f"responses/{name}.json"))
    open(out_path, "w").write(json.dumps(resp, indent=1))
    return resp


def request(store, run, requester: str, kind: str, specs: list, items: str = None, compare: str = None) -> list:
    _, resp = ask(store, run, requester, {"kind": kind, "specs": specs} | ({"items": items} if items else {}) | ({"compare": compare} if compare else {}))
    assert "results" in resp, resp
    return resp["results"]


def run_score_gold(run):
    """What the run's seq and exact read (`score_gold` of its metrics.json step fit; None for a run from before it was recorded)."""
    return json.loads(run.get("out/metrics.json"))["steps"]["fit"].get("score_gold")


def same_gold(rows: list, gold, what: str) -> list:
    """`rows`, after checking that each carries `gold` as its score_gold: rows that read seq and exact another way cannot be mixed."""
    bad = [r for r in rows if r.get("score_gold") != gold]
    assert not bad, f"{what}: {len(bad)} rows read seq and exact as {bad[0].get('score_gold')!r}, this run as {gold!r}; they cannot be mixed"
    return rows


def top(run, n: int) -> list:
    """The board's n best scored rows by seq (ties by exact); every board row must carry the run's score_gold. Rows that use the gold (the
    oracle, a control) are left out: they are not wirings."""
    rows = same_gold([json.loads(x) for x in run.get("out/board.jsonl").decode().splitlines() if x.strip()], run_score_gold(run), "the board")
    rows = [r for r in rows if not r.get("uses_gold")]
    return sorted([r for r in rows if r.get("seq") is not None], key=lambda r: (-r["seq"], -r["exact"]))[:n]


def sweep(store, run, specs: list, out_path: str, requester: str, chunk: int) -> list:
    """Scores `specs` `chunk` per request, appending each result as {"i": index, ...} to `out_path` as its response arrives; indices
    already there are skipped, and they must carry the run's score_gold. Stops with a message when the run's cap refuses a spec (the
    refused ones are not written)."""
    old = [json.loads(x) for x in open(out_path) if x.strip()] if os.path.exists(out_path) else []
    done = {r["i"] for r in same_gold(old, run_score_gold(run), out_path)}
    left = [i for i in range(len(specs)) if i not in done]
    print(f"sweep: {len(done)} of {len(specs)} already in {out_path}; {len(left)} to score", flush=True)
    for c0 in range(0, len(left), chunk):
        idx = left[c0:c0 + chunk]
        res = request(store, run, requester, "score", [specs[i] for i in idx])
        assert len(res) == len(idx), (len(res), len(idx))
        with open(out_path, "a") as fh:
            fh.write("".join(json.dumps({"i": i, **r}) + "\n" for i, r in zip(idx, res) if "refused" not in r))
        assert not any("refused" in r for r in res), f"sweep stops: the run's cap refused specs ({next(r['refused'] for r in res if 'refused' in r)})"
        print(f"sweep: {len(done) + c0 + len(idx)} of {len(specs)}", flush=True)
    return [json.loads(x) for x in open(out_path) if x.strip()]


def all_pairs(host: tuple = (16, 16), donor: tuple = (16, 16)) -> list:
    """Every single-pair spec, host heads (layers, heads) `host` against F's heads `donor`: [hl, hh, fl, fh]."""
    (hL, hnh), (dL, dnh) = host, donor
    return [[{"part": "weights", "pairs": [[i // hnh, i % hnh, j // dnh, j % dnh]]}] for i in range(hL * hnh) for j in range(dL * dnh)]


def host_geometry(run) -> tuple:
    """(layers, heads) of the run's host, from its metrics.json (step `fit`, `host_geo`)."""
    return tuple(json.loads(run.get("out/metrics.json"))["steps"]["fit"]["layout"]["host_geo"][:2])


KEYS = {"seq": lambda r: (r["seq"], r["exact"]), "exact": lambda r: (r["exact"], r["seq"]), "first": lambda r: (r["first"],),
        "decode": lambda r: (r["decode"]["strict"],), "count": lambda r: (r["count"]["share"],)}


def greedy(store, run, candidates: list, start: list, requester: str, by: str = "seq", items: str = None, ask=None) -> list:
    """Forward selection: from `start`, value (`KEYS[by]`, compared in order) every remaining candidate added to the current spec in one
    request (score, or decode or count on the list `items`); keep the best (ties to the earlier candidate) while it raises the value; the
    path [(added part, value)]. `ask(kind, specs)` answers in place of a request (the service's known answer 23 runs this in its own
    process)."""
    value, kind = KEYS[by], by if by in ("decode", "count") else "score"
    req = ask or (lambda kind_, specs_: request(store, run, requester, kind_, specs_, items))
    cur = list(start)
    base = list(value(req(kind, [cur])[0]))
    path, left = [{"added": None, "value": base}], list(candidates)
    while left:
        res = req(kind, [cur + [c] for c in left])
        assert not any("refused" in r for r in res), f"greedy stops at step {len(path)}: the run's cap refused specs ({next(r['refused'] for r in res if 'refused' in r)})"
        vals = [list(value(r)) if "error" not in r else [float("-inf")] for r in res]
        k = max(range(len(left)), key=lambda i: (vals[i], -i))
        if vals[k] <= path[-1]["value"]:
            break
        cur.append(left.pop(k))
        path.append({"added": cur[-1], "value": vals[k]})
        print(f"step {len(path) - 1}: +{json.dumps(cur[-1])} -> {by} {vals[k]}", flush=True)
    return path


def site_grid(froms: list, tos: list, scales: list, wiring: list = None, controls: bool = False) -> list:
    """One spec per (donor site, host site, scale), in that order: a site part (`bytegraft_wire.site_reason`; map fit), after `wiring`'s
    parts when given. With `controls` each is followed by the same spec with S in F's place (donor S) and with the donors on another item
    of the task (other true on every part: count only). froms: [{kind, layer, what}]; tos: [{kind, layer}]."""
    out = []
    for f in froms:
        for t in tos:
            for sc in scales:
                p = {"part": "site", "from": dict(f), "to": dict(t), "map": "fit", "scale": sc}
                out.append(list(wiring or []) + [p])
                if controls:
                    out += [list(wiring or []) + [dict(p, donor="S")], [dict(w, other=True) for w in wiring or []] + [dict(p, other=True)]]
    return out


def off_list(wiring: list, with_: str) -> list:
    """The standard list: `wiring` with nothing of F switched off, then each of F's 256 body heads alone and each of its 16 body MLPs alone
    switched off (`with_`: mean or S), 273 specs."""
    assert with_ in ("mean", "S") and wiring and all(p["part"] == "weights" for p in wiring), "a wiring of weights parts; with is mean or S"
    off = lambda heads, mlps: wiring + [{"part": "donor_off", "heads": heads, "mlps": mlps, "with": with_}]      # noqa: E731
    return [off([], [])] + [off([[L, h]], []) for L in range(16) for h in range(16)] + [off([], [L]) for L in range(16)]


def off_steps(specs: list, results: list, by: str, sizes: list) -> list:
    """The cumulative specs from the standard list (`off_list`) and its results in the same order: the parts ordered by how little switching
    each off alone changed the value (|value − the wiring's with nothing off|; count's share or seq; ties in list order), switched off
    together in sets of the first k parts for each k in `sizes`."""
    assert len(specs) == len(results) == 273, (len(specs), len(results))
    assert not [r for r in results if "error" in r or "refused" in r or "stopped" in r], "every spec of the list needs a result"
    value = (lambda r: r["count"]["share"]) if by == "count" else (lambda r: r["seq"])      # noqa: E731
    offs = [next(p for p in sp if p["part"] == "donor_off") for sp in specs]
    assert offs[0]["heads"] == [] and offs[0]["mlps"] == [] and len({o["with"] for o in offs}) == 1, "the standard list: nothing off first, one replacement"
    clean, wiring = value(results[0]), [p for p in specs[0] if p["part"] != "donor_off"]
    order = sorted(range(1, 273), key=lambda i: (abs(value(results[i]) - clean), i))
    return [wiring + [{"part": "donor_off", "heads": [h for i in order[:k] for h in offs[i]["heads"]], "mlps": [m for i in order[:k] for m in offs[i]["mlps"]],
                       "with": offs[0]["with"]}] for k in sizes]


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
    for name in ("sweep", "decode", "count", "greedy"):
        p = sub.add_parser(name)
        p.add_argument("store")
        p.add_argument("file")
        p.add_argument("--run", required=True)
        p.add_argument("--requester", default="laptop")
        p.add_argument("--out", required=name == "sweep")
        if name == "greedy":
            p.add_argument("--start")
            p.add_argument("--by", choices=tuple(KEYS), default="seq")
        if name in ("greedy", "decode", "count"):
            p.add_argument("--items", choices=("check", "select", "test", "fresh"))
        if name == "decode":
            p.add_argument("--compare")
        if name == "sweep":
            p.add_argument("--chunk", type=int, default=2048)
    pp = sub.add_parser("pairs")
    pp.add_argument("--out", required=True)
    pp.add_argument("--host-layers", type=int)
    pp.add_argument("--host-heads", type=int)
    pp.add_argument("--run")
    gp = sub.add_parser("sgreedy")
    gp.add_argument("store")
    gp.add_argument("file")
    gp.add_argument("--run", required=True)
    gp.add_argument("--requester", default="laptop")
    gp.add_argument("--out")
    gp.add_argument("--start")
    gp.add_argument("--by", choices=("seq", "exact", "first", "count"), default="seq")
    gp.add_argument("--items", choices=("check", "select"))         # a greedy selects: never on the final-read lists test and fresh
    gp.add_argument("--lead", default="40")
    gp.add_argument("--every", type=int, default=5)
    ol = sub.add_parser("offlist")
    ol.add_argument("--wiring", required=True)
    ol.add_argument("--with", dest="with_", choices=("mean", "S"), required=True)
    ol.add_argument("--out", required=True)
    os_ = sub.add_parser("offsteps")
    os_.add_argument("specs")
    os_.add_argument("results")
    os_.add_argument("--by", choices=("count", "seq"), required=True)
    os_.add_argument("--sizes", default="1,2,4,8,16,32,64,128,256,272")
    os_.add_argument("--out", required=True)
    gr = sub.add_parser("grid")
    gr.add_argument("--from", dest="froms", required=True)
    gr.add_argument("--to", dest="tos", required=True)
    gr.add_argument("--scales", default="1")
    gr.add_argument("--wiring")
    gr.add_argument("--controls", action="store_true")
    gr.add_argument("--out", required=True)
    pg_ = sub.add_parser("progress")
    pg_.add_argument("run")
    pg_.add_argument("name")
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
    fp = sub.add_parser("fetch")
    fp.add_argument("store")
    fp.add_argument("name")
    fp.add_argument("--out", required=True)
    t = sub.add_parser("top")
    t.add_argument("run")
    t.add_argument("n", nargs="?", type=int, default=10)
    s = sub.add_parser("stop")
    s.add_argument("run")
    a = ap.parse_args()
    if a.cmd in ("sweep", "decode", "count", "greedy"):
        store, run, items = SC.store_of(a.store), SC.store_of(a.run), json.loads(open(a.file).read())
        if a.cmd == "sweep":
            res = sweep(store, run, items, a.out, a.requester, a.chunk)
            print(f"sweep: {len(res)} results in {a.out}")
            return
        if a.cmd == "greedy":
            res = greedy(store, run, items, json.loads(open(a.start).read()) if a.start else [], a.requester, a.by, a.items)
        elif a.cmd == "count":
            res = request(store, run, a.requester, "count", items, a.items)
        else:
            res = request(store, run, a.requester, "decode", items, a.items, a.compare)
        text = json.dumps(res, indent=1)
        print(text) if not a.out else open(a.out, "w").write(text)
    elif a.cmd == "pairs":
        assert a.run is None or (a.host_layers is None and a.host_heads is None), "give --run or the host's geometry, not both"
        host = host_geometry(SC.store_of(a.run)) if a.run else (a.host_layers or 16, a.host_heads or 16)
        ps = all_pairs(host)
        print(f"host heads {host[0]} x {host[1]} against F's 16 x 16")
        open(a.out, "w").write(json.dumps(ps))
        print(f"{len(ps)} single-pair specs written to {a.out}")
    elif a.cmd == "sgreedy":
        body = {"kind": "greedy", "candidates": json.loads(open(a.file).read()), "start": json.loads(open(a.start).read()) if a.start else [], "by": a.by,
                "lead": None if a.lead == "all" else int(a.lead), "every": a.every} | ({"items": a.items} if a.items else {})
        _, resp = ask(SC.store_of(a.store), SC.store_of(a.run), a.requester, body)
        assert "path" in resp, resp
        text = json.dumps(resp, indent=1)
        print(text) if not a.out else open(a.out, "w").write(text)
    elif a.cmd == "offlist":
        specs = off_list(json.loads(open(a.wiring).read()), a.with_)
        open(a.out, "w").write(json.dumps(specs))
        print(f"{len(specs)} specs written to {a.out}")
    elif a.cmd == "offsteps":
        specs, text = json.loads(open(a.specs).read()), open(a.results).read()
        results = [r for r in sorted((json.loads(x) for x in text.splitlines() if x.strip()), key=lambda r: r["i"])] if a.results.endswith(".jsonl") else json.loads(text)
        steps = off_steps(specs, results, a.by, [int(k) for k in a.sizes.split(",")])
        open(a.out, "w").write(json.dumps(steps))
        print(f"{len(steps)} cumulative specs written to {a.out}")
    elif a.cmd == "progress":
        pr = json.loads(SC.store_of(a.run).get(f"out/greedy/{a.name}.json"))
        print(f"step {pr['step']} ({'done' if pr['done'] else 'running'}), {pr['scored']} specs scored in {pr['seconds']:.0f} s; value {pr['path'][-1]['value']}; "
              f"spec {json.dumps(pr['spec'])}")
    elif a.cmd in ("match", "screen"):
        _, resp = ask(SC.store_of(a.store), SC.store_of(a.run), a.requester, {"kind": a.cmd})
        assert "results" in resp, resp
        open(a.out, "w").write(json.dumps(resp["results"][0]))
        print(f"{a.cmd}: written to {a.out}")
    elif a.cmd == "grid":
        froms = [{"kind": k, "layer": int(l_), "what": w} for k, l_, w in (x.split(":") for x in a.froms.split(","))]
        tos = [{"kind": k, "layer": int(l_)} for k, l_ in (x.split(":") for x in a.tos.split(","))]
        specs = site_grid(froms, tos, [float(v) for v in a.scales.split(",")], json.loads(open(a.wiring).read()) if a.wiring else None, a.controls)
        open(a.out, "w").write(json.dumps(specs))
        print(f"{len(specs)} site specs written to {a.out}")
    elif a.cmd == "candidates":
        c = candidates(json.loads(open(a.file).read()), a.of, a.k, a.top)
        open(a.out, "w").write(json.dumps(c))
        print(f"{len(c)} candidate parts written to {a.out}")
    elif a.cmd == "fetch":
        fetch(SC.store_of(a.store), a.name, a.out)
        print(f"{a.name}: response written to {a.out}")
    elif a.cmd == "top":
        for r in top(SC.store_of(a.run), a.n):
            print(f"seq {r['seq']:+.4f} exact {r['exact']:.3f} first {r['first']:+.4f}  {json.dumps(r['spec'])}")
    else:
        SC.store_of(a.run).put("stop.json", b"{}")


if __name__ == "__main__":
    main()
