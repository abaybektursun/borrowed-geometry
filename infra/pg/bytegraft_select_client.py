"""select_1's laptop side (no torch, no models): submit a request of head sets to the scoring service and wait for its answer; run the two
black-box baselines through the same service; stop the service. The store is the service's S3 prefix (or a local folder in the dry run),
through `bytegraft_bench_client`'s transport (aws CLI, profile and region explicit).

    python -m infra.pg.bytegraft_select_client ask <store> <requester> <sets.json> [--out <response.json>]
    python -m infra.pg.bytegraft_select_client baselines <store> --out <baselines.json>
    python -m infra.pg.bytegraft_select_client stop <store>

A sets file is a JSON list of sets, each a list of [layer, head] (at most 16, both in 0..15). The response lists each set's score (the
mean gain in the gold token's log-odds on the fit items), share (fit items whose gold token becomes the top token) and the requester's
running count; sets beyond the requester's budget of 60 come back marked refused.

Baselines (seeded, deterministic; 60 scored sets each). Random: 60 uniformly random sets of 16; final = the best by fit score. Surrogate:
round 1, 20 random sets of 16; a ridge regression (λ = RIDGE, centered) from head membership to score; rounds 2 and 3, 20 sets each drawn
with head probabilities proportional to the positive part of the coefficients plus FLOOR times their mean (uniform when no coefficient
is positive), refitting on all sets so far; final = the best scored set, except that the 16 heads with the largest coefficients after
the 60 are taken when that set was itself among the scored sets with the best score (no 61st evaluation).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from infra.pg import bytegraft_bench_client as BC

SEED, RIDGE, FLOOR, ROUND = 20261111, 1.0, 0.1, 20
HEADS = [(L, h) for L in range(16) for h in range(16)]


def store_of(where: str):
    return BC.open_store(where, BC.PROFILE)


def ask(store, requester: str, sets: list, timeout=None) -> dict:
    """Puts requests/<requester>--<id>.json and waits for responses/<same>.json while the service lives (STATUS absent, life within
    LIVE_S as `bytegraft_bench_client.last_life` reads it)."""
    name, t0 = f"{requester}--{BC.new_id()}", time.time()
    store.put(f"requests/{name}.json", json.dumps(sets).encode())
    while not any(n == f"{name}.json" for _, n in store.list("responses")):
        if any(n == "STATUS" for _, n in store.list("")):
            raise RuntimeError(f"{name}: the service exited before answering ({store.get('STATUS').decode().strip()})")
        life = BC.last_life(store)
        quiet = time.time() - (t0 if life is None else life)
        if quiet > BC.LIVE_S:
            raise RuntimeError(f"{name}: the service has shown no life for {quiet:.0f} s")
        if timeout is not None and time.time() - t0 > timeout:
            raise TimeoutError(f"{name}: no response after {timeout} s")
        time.sleep(BC.POLL_S)
    resp = json.loads(store.get(f"responses/{name}.json"))
    assert "error" not in resp, resp
    return resp


def member(s: list) -> np.ndarray:
    v = np.zeros(len(HEADS))
    for L, h in s:
        v[L * 16 + h] = 1.0
    return v


def ridge(X: list, y: list) -> np.ndarray:
    X, y = np.asarray(X), np.asarray(y)
    Xc, yc = X - X.mean(0), y - y.mean()
    return np.linalg.solve(Xc.T @ Xc + RIDGE * np.eye(X.shape[1]), Xc.T @ yc)


def draw(rng, p=None) -> list:
    return sorted([list(HEADS[i]) for i in rng.choice(len(HEADS), 16, replace=False, p=p)])


def scored(resp: dict) -> list:
    bad = [r for r in resp["results"] if "score" not in r]
    assert not bad, f"refused or invalid sets: {bad}"
    return resp["results"]


def baselines(store, seed: int = SEED) -> dict:
    rng_r, rng_s = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    rand = scored(ask(store, "random", [draw(rng_r) for _ in range(3 * ROUND)]))
    best_r = max(rand, key=lambda r: r["score"])
    seen, X, y, coefs = [], [], [], []
    for k in range(3):
        if k == 0:
            sets = [draw(rng_s) for _ in range(ROUND)]
        else:
            w = ridge(X, y)
            pos = np.clip(w, 0.0, None)
            p = pos + FLOOR * pos.mean() if pos.sum() > 0 else np.ones_like(pos)
            sets = [draw(rng_s, p / p.sum()) for _ in range(ROUND)]
        for r in scored(ask(store, "surrogate", sets)):
            seen.append(r)
            X.append(member(r["set"]))
            y.append(r["score"])
        coefs.append(ridge(X, y).tolist())
    w = np.asarray(coefs[-1])
    coef_set = sorted([list(HEADS[i]) for i in np.argsort(-w, kind="stable")[:16]])
    best_s = max(seen, key=lambda r: r["score"])
    hit = [r for r in seen if r["set"] == coef_set and r["score"] >= best_s["score"]]
    final_s = hit[0] if hit else best_s
    return {"random": {"set": best_r["set"], "fit_score": best_r["score"], "share": best_r["share"], "scored": len(rand)},
            "surrogate": {"set": final_s["set"], "fit_score": final_s["score"], "share": final_s["share"], "scored": len(seen),
                          "final_rule": "coefficient top 16, scored and best" if hit else "best scored set", "coefficient_top16": coef_set,
                          "coefficients": coefs[-1]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("ask")
    a1.add_argument("store")
    a1.add_argument("requester")
    a1.add_argument("sets")
    a1.add_argument("--out")
    a2 = sub.add_parser("baselines")
    a2.add_argument("store")
    a2.add_argument("--out", required=True)
    a3 = sub.add_parser("stop")
    a3.add_argument("store")
    a = ap.parse_args()
    store = store_of(a.store)
    if a.cmd == "ask":
        resp = ask(store, a.requester, json.loads(open(a.sets).read()))
        text = json.dumps(resp, indent=1)
        open(a.out, "w").write(text) if a.out else sys.stdout.write(text + "\n")
    elif a.cmd == "baselines":
        open(a.out, "w").write(json.dumps(baselines(store), indent=1))
    else:
        store.put("stop.json", b"{}")


if __name__ == "__main__":
    main()
