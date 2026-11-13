"""bench_1's acceptance test: pointer_1's part 1 for F at point 9, sites w1 and w2, on its stored pairs, through three requests to the
bench server (spans, the other prompt's rows captured, the rows written); every generated text must equal pointer_1's runs.jsonl.

    PYTHONPATH=. python3 studies/bytegraft/bench/q_pointer1_repro.py --session s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1 \\
      --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out

Exit 0 when every text is equal, 1 otherwise. Prints one equal and one differing sample with its prompt.
"""
import argparse
import json
import sys

from infra.aws_pg.jobs.bytegraft_pointer import sites
from infra.pg.bytegraft_bench_client import PROFILE, read_uri, session


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="the bench session: an s3:// prefix under results/bytegraft/bench/, or a local folder")
    ap.add_argument("--pointer", required=True, help="pointer_1's out/ folder (runs.jsonl, pairs.json)")
    a = ap.parse_args()
    pj = json.loads(read_uri(f"{a.pointer}/pairs.json", PROFILE))
    prompts, pairs = pj["prompts"], {p["id"]: p for p in pj["pairs"]}
    runs = [r for r in map(json.loads, read_uri(f"{a.pointer}/runs.jsonl", PROFILE).decode().splitlines())
            if r["part"] == "part1" and r["host"] == "F" and r["point"] == "9" and r["site"] in ("w1", "w2")]
    c = session(a.session)

    pids = sorted({pairs[r["pair"]][side] for r in runs for side in ("base", "source")})
    got = c.ask([{"op": "spans", "model": "F", "prompt": prompts[p]["context"]} for p in pids])["results"]
    span = {p: g["spans"] for p, g in zip(pids, got)}
    rows, length, base, source = [], [], [], []
    for r in runs:
        pr = pairs[r["pair"]]
        st, why = sites(prompts[pr["base"]]["geom"], prompts[pr["source"]]["geom"], pr["w1"], pr["w2"], span[pr["base"]], span[pr["source"]], pr["id"])
        assert st is not None, f"{pr['id']}: {why}"
        rows.append(st[r["site"]])
        length.append(max(len(prompts[pr[side]]["gold"].encode("utf-8")) for side in ("base", "source")))
        base.append(prompts[pr["base"]]["context"])
        source.append(prompts[pr["source"]]["context"])

    cap = c.ask([{"op": "decode", "model": "F", "prompt": s, "max_bytes": n, "capture": {"points": ["9"], "rows": rw}}
                 for s, n, rw in zip(source, length, rows)])
    swap = c.ask([{"op": "decode", "model": "F", "prompt": b, "max_bytes": n,
                   "edits": [{"kind": "replace", "point": "9", "rows": rw, "vectors": {"result": cap["request_id"], "key": f"{k}.9"}}]}
                  for k, (b, n, rw) in enumerate(zip(base, length, rows))])

    ours = [x["generated"].encode("latin-1").decode("utf-8", "replace") for x in swap["results"]]
    same = [o == r["generated"] for o, r in zip(ours, runs)]
    print(f"{sum(same)} of {len(runs)} generated texts equal pointer_1's ({len({r['pair'] for r in runs})} pairs, sites w1 and w2, point 9); "
          f"server seconds {swap['seconds'] + cap['seconds']:.1f}; outcomes stored {dict((o, [r['outcome'] for r in runs].count(o)) for o in ('follow', 'stay', 'other'))}")
    for k in [same.index(True)] if True in same else []:
        print(f"equal: {runs[k]['pair']} {runs[k]['site']}, prompt {base[k][-90:]!r}, wrote {ours[k]!r}")
    for k in [same.index(False)] if False in same else []:
        print(f"differs: {runs[k]['pair']} {runs[k]['site']}, prompt {base[k][-90:]!r}, ours {ours[k]!r}, stored {runs[k]['generated']!r}")
    return 0 if runs and all(same) else 1


if __name__ == "__main__":
    sys.exit(main())
