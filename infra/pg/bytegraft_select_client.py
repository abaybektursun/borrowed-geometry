"""select_1's laptop side (no torch, no models): submit a request of head sets to the scoring service and wait for its answer; run the two
black-box baselines through the same service; stop the service. The store is the service's S3 prefix (or a local folder in the dry run),
through `bytegraft_bench_client`'s transport (aws CLI, profile and region explicit).

    python -m infra.pg.bytegraft_select_client ask <store> <requester> <sets.json> --run <run prefix> [--out <response.json>]
    python -m infra.pg.bytegraft_select_client used <store> <requester>
    python -m infra.pg.bytegraft_select_client baselines <store> --run <run prefix> --out <baselines.json>
    python -m infra.pg.bytegraft_select_client scripts <store> --run <run prefix> --evidence <evidence.csv> --out <scripts.json>
    python -m infra.pg.bytegraft_select_client select3 <store> --run <run prefix> --evidence <evidence.csv> --references <references.json>
        --select1-sets <select_1_final_sets.json> --select2-sets <select_2_final_sets.json> --out <select3.json>
    python -m infra.pg.bytegraft_select_client stop <run prefix>

<store> is the service's public prefix (requests/ and responses/ only); <run prefix> is the run's own (private) prefix, read only for
whether the service lives (its STATUS, heartbeat and out/alive) and written only for stop.json. The requester is one of agent_a, agent_b,
random, surrogate; the agents have no bucket access: their sets are relayed under their name and the response handed back.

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


def ask(store, requester: str, sets: list, run, timeout=None) -> dict:
    """Puts requests/<requester>--<id>.json in the public store and waits for responses/<same>.json (`submit`, `wait_for`)."""
    return wait_for(store, submit(store, requester, sets), run, timeout)


def submit(store, requester: str, body) -> str:
    """Puts requests/<requester>--<id>.json in the public store; the request's name <requester>--<id>."""
    name = f"{requester}--{BC.new_id()}"
    store.put(f"requests/{name}.json", json.dumps(body).encode())
    return name


def wait_for(store, name: str, run, timeout=None) -> dict:
    """Waits for responses/<name>.json while the service lives (no STATUS under the run prefix, life within LIVE_S as
    `bytegraft_bench_client.last_life` reads it there)."""
    t0 = time.time()
    while not any(n == f"{name}.json" for _, n in store.list("responses")):
        if any(n == "STATUS" for _, n in run.list("")):
            raise RuntimeError(f"{name}: the service exited before answering ({run.get('STATUS').decode().strip()})")
        life = BC.last_life(run)
        quiet = time.time() - (t0 if life is None else life)
        if quiet > BC.LIVE_S:
            raise RuntimeError(f"{name}: the service has shown no life for {quiet:.0f} s")
        if timeout is not None and time.time() - t0 > timeout:
            raise TimeoutError(f"{name}: no response after {timeout} s")
        time.sleep(BC.POLL_S)
    return json.loads(store.get(f"responses/{name}.json"))


def used(store, requester: str) -> tuple:
    """(scored sets used, the limit the service enforces for the requester), both from the requester's own latest response, where the
    service states them ("used", "budget"); (0, None) before any response."""
    resp = [r for r in (json.loads(store.get(f"responses/{n}")) for _, n in store.list("responses") if n.startswith(f"{requester}--")) if "used" in r]
    if not resp:
        return 0, None
    last = max(resp, key=lambda r: r["used"])
    return last["used"], last["budget"]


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


def baselines(store, run, seed: int = SEED) -> dict:
    rng_r, rng_s = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    rand = scored(ask(store, "random", [draw(rng_r) for _ in range(3 * ROUND)], run))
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
        for r in scored(ask(store, "surrogate", sets, run)):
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


# ------------------------------------------------------------------------------------------------ select_2's scripted arms
COLS = ("operand", "verb_quotes", "sentence", "previous", "first")


def read_table(text: str) -> list:
    rows = [dict(zip(text.splitlines()[0].split(","), line.split(","))) for line in text.splitlines()[1:] if line]
    return [{k: (int(v) if k in ("layer", "head", "F_items") else float(v)) for k, v in r.items()} for r in rows]


def top_by(rows: list, key, n: int = 16) -> list:
    """The n heads with the largest value of `key` (a column name or a function of a row), ties by (layer, head) ascending."""
    f = key if callable(key) else (lambda r: r[key])
    return sorted([[r["layer"], r["head"]] for r in sorted(rows, key=lambda r: (-f(r), r["layer"], r["head"]))[:n]])


def rankings(rows: list) -> list:
    """script_columns' 20 fixed sets: the top 16 by direct_effect, diff_norm, F_out_norm, main_out_norm, |F − main| of each attention
    column, the sum of those five; then the whole layers 6 to 15."""
    absd = {c: (lambda r, c=c: abs(r[f"F_{c}"] - r[f"main_{c}"])) for c in COLS}
    keys = ["direct_effect", "diff_norm", "F_out_norm", "main_out_norm"] + [absd[c] for c in COLS] + [lambda r: sum(absd[c](r) for c in COLS)]
    return [top_by(rows, k) for k in keys] + [[[L, h] for h in range(16)] for L in range(6, 16)]


def swap_order(n_non: int) -> list:
    """(i, j): replace the i-th lowest-coefficient member by the j-th best non-member; first (k, k) for k = 0, 1, ..., then every other
    pair in (i, j) order."""
    return [(k, k) for k in range(min(16, n_non))] + [(i, j) for i in range(16) for j in range(n_non) if i != j]


def next_round(cands: list, log: list, n: int, rng) -> list:
    """n sets for the next round: ridge over the candidates' membership on every scored set so far; the top 16 by coefficient, then its
    single swaps in `swap_order`, skipping any set already scored or already in the round; seeded random sets of 16 from the candidates if
    the swaps run out."""
    idx = {tuple(c): k for k, c in enumerate(cands)}
    X = [[1.0 if tuple(c) in {tuple(p) for p in r["set"]} else 0.0 for c in cands] for r in log]
    w = ridge(X, [r["score"] for r in log])
    order = sorted(range(len(cands)), key=lambda k: (-w[k], k))
    top = [cands[k] for k in order[:16]]
    members = sorted(top, key=lambda c: (w[idx[tuple(c)]], idx[tuple(c)]))
    non = [cands[k] for k in order[16:]]
    seen = {tuple(map(tuple, r["set"])) for r in log}
    out = []
    for s_ in [top] + [[c for c in top if c != members[i]] + [non[j]] for i, j in swap_order(len(non))]:
        key = tuple(map(tuple, sorted(s_)))
        if key not in seen and len(out) < n:
            seen.add(key)
            out.append(sorted(s_))
    while len(out) < n:
        s_ = sorted([cands[k] for k in rng.choice(len(cands), 16, replace=False)])
        if tuple(map(tuple, s_)) not in seen:
            seen.add(tuple(map(tuple, s_)))
            out.append(s_)
    return out


def best_of(log: list) -> dict:
    return max(enumerate(log), key=lambda t: (t[1]["score"], -t[0]))[1]


def script_direct(rows: list, ask_fn, seed: int = SEED) -> dict:
    """Candidates the 32 heads with the largest direct_effect; round 1, 20 seeded random sets of 16 of them (no repeat); rounds 2 and 3,
    `next_round`; final = the best scored set by fit score."""
    rng = np.random.default_rng([seed, 3])
    cands = top_by(rows, "direct_effect", 32)
    first, seen = [], set()
    while len(first) < ROUND:
        s_ = sorted([cands[k] for k in rng.choice(len(cands), 16, replace=False)])
        if tuple(map(tuple, s_)) not in seen:
            seen.add(tuple(map(tuple, s_)))
            first.append(s_)
    log = ask_fn("script_direct", first)
    for _ in range(2):
        log = log + ask_fn("script_direct", next_round(cands, log, ROUND, rng))
    return {"sets": log, "final": best_of(log), "candidates": cands}


def script_columns(rows: list, ask_fn, seed: int = SEED) -> dict:
    """Round 1, the 20 fixed sets of `rankings` (a set equal to an earlier one is dropped and the last round grows by one, so the arm
    uses 60); candidates the union of its five best round-1 sets; rounds 2 and 3, `next_round`; final = the best scored set."""
    rng = np.random.default_rng([seed, 4])
    first, seen = [], set()
    for s_ in rankings(rows):
        if tuple(map(tuple, s_)) not in seen:
            seen.add(tuple(map(tuple, s_)))
            first.append(s_)
    log = ask_fn("script_columns", first)
    five = sorted(range(len(log)), key=lambda k: (-log[k]["score"], k))[:5]
    cands = sorted({tuple(p) for k in five for p in log[k]["set"]})
    cands = [list(c) for c in cands]
    log = log + ask_fn("script_columns", next_round(cands, log, ROUND, rng))
    log = log + ask_fn("script_columns", next_round(cands, log, 3 * ROUND - len(log), rng))
    return {"sets": log, "final": best_of(log), "candidates": cands, "round1_duplicates": ROUND - len(first)}


EXPECTED_ADDED = [[10, 11], [11, 3], [11, 7], [12, 2], [13, 9], [13, 10], [14, 10], [14, 12], [15, 8]]    # measured by the coordinator (review C1)


def greedy_pool(singles: list, extra_sets: list) -> tuple:
    """greedy's candidates: the 64 heads with the largest single-head scores (ties by (layer, head)), then every head of the compared
    sets (`extra_sets`) not among them, in (layer, head) order; (pool, the added heads)."""
    top = [r["set"][0] for r in sorted(singles, key=lambda r: (-r["score"], tuple(r["set"][0])))[:64]]
    added = sorted({tuple(p) for s_ in extra_sets for p in s_} - {tuple(p) for p in top})
    return top + [list(p) for p in added], [list(p) for p in added]


def greedy_count(n_pool: int) -> int:
    """Scored sets over 16 steps from a pool of n_pool: n_pool + (n_pool − 1) + … + (n_pool − 15)."""
    return sum(n_pool - k for k in range(16))


def greedy(singles: list, ask_fn, extra_sets: list = ()) -> dict:
    """Forward selection on the fit score over `greedy_pool` (the 64 best single heads of select_1's stored references and every head of
    the compared sets outside them): from the empty set, step k (1 to 16) scores every remaining candidate added to the current set in one
    request and keeps the one with the highest fit score (ties: the lower (layer, head) added); `greedy_count(len(pool))` scored sets. The
    output states the 16-step path and the chosen prefix: the final set is the shortest prefix of the path with the highest fit score."""
    cands, added = greedy_pool(singles, list(extra_sets))
    cur, path, log = [], [], []
    for k in range(1, 17):
        left = [c for c in cands if c not in cur]
        res = ask_fn("greedy", [sorted(cur + [c]) for c in left])
        log += res
        win = max(range(len(left)), key=lambda i: (res[i]["score"], tuple(-v for v in left[i])))
        cur = res[win]["set"]
        path.append({"step": k, "added": left[win], "set": cur, "score": res[win]["score"], "scored": len(left)})
    best = path[max(range(len(path)), key=lambda k: (path[k]["score"], -k))]       # the shortest prefix with the highest fit score
    return {"sets": log, "path": path, "prefix": {"steps": best["step"], "set": best["set"], "fit_score": best["score"]},
            "set": best["set"], "fit_score": best["score"], "scored": len(log), "candidates": cands, "added": added}


def script_raw(rows: list, ask_fn, seed: int = SEED) -> dict:
    """script_columns without the six attention-difference rankings: round 1 is the four raw-column rankings, the ten whole layers 6 to
    15 and six seeded random sets of 16 from all 256 heads (a repeat of an earlier set is drawn again; a raw ranking equal to an earlier
    set is dropped and round 3 grows by one); candidates the union of its five best round-1 sets; then `next_round` twice."""
    rng = np.random.default_rng([seed, 5])
    fixed = rankings(rows)
    first, seen = [], set()
    for s_ in fixed[:4] + fixed[10:]:
        if tuple(map(tuple, s_)) not in seen:
            seen.add(tuple(map(tuple, s_)))
            first.append(s_)
    drawn = 0
    while drawn < 6:
        s_ = draw(rng)
        if tuple(map(tuple, s_)) not in seen:
            seen.add(tuple(map(tuple, s_)))
            first.append(s_)
            drawn += 1
    log = ask_fn("script_raw", first)
    five = sorted(range(len(log)), key=lambda k: (-log[k]["score"], k))[:5]
    cands = [list(c) for c in sorted({tuple(p) for k in five for p in log[k]["set"]})]
    log = log + ask_fn("script_raw", next_round(cands, log, ROUND, rng))
    log = log + ask_fn("script_raw", next_round(cands, log, 3 * ROUND - len(log), rng))
    fin = best_of(log)
    return {"sets": log, "set": fin["set"], "fit_score": fin["score"], "scored": len(log), "candidates": cands, "round1_duplicates": ROUND - len(first)}


def scripts(rows: list, ask_fn, seed: int = SEED) -> dict:
    out = {}
    for name, fn in (("script_direct", script_direct), ("script_columns", script_columns)):
        r = fn(rows, ask_fn, seed)
        out[name] = {**r, "set": r["final"]["set"], "fit_score": r["final"]["score"], "scored": len(r["sets"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("ask")
    a1.add_argument("store")
    a1.add_argument("requester")
    a1.add_argument("sets")
    a1.add_argument("--run", required=True)
    a1.add_argument("--out")
    a2 = sub.add_parser("baselines")
    a2.add_argument("store")
    a2.add_argument("--run", required=True)
    a2.add_argument("--out", required=True)
    a3 = sub.add_parser("stop")
    a3.add_argument("run")
    a5 = sub.add_parser("scripts")
    a5.add_argument("store")
    a5.add_argument("--run", required=True)
    a5.add_argument("--evidence", required=True)
    a5.add_argument("--out", required=True)
    a6 = sub.add_parser("select3")
    a6.add_argument("store")
    a6.add_argument("--run", required=True)
    a6.add_argument("--evidence", required=True)
    a6.add_argument("--references", required=True)
    a6.add_argument("--select1-sets", required=True)
    a6.add_argument("--select2-sets", required=True)
    a6.add_argument("--out", required=True)
    a4 = sub.add_parser("used")
    a4.add_argument("store")
    a4.add_argument("requester")
    a = ap.parse_args()
    if a.cmd == "ask":
        resp = ask(store_of(a.store), a.requester, json.loads(open(a.sets).read()), store_of(a.run))
        text = json.dumps(resp, indent=1)
        open(a.out, "w").write(text) if a.out else sys.stdout.write(text + "\n")
    elif a.cmd == "baselines":
        open(a.out, "w").write(json.dumps(baselines(store_of(a.store), store_of(a.run)), indent=1))
    elif a.cmd == "scripts":
        st, rn = store_of(a.store), store_of(a.run)
        rows = read_table(BC.read_uri(a.evidence, BC.PROFILE).decode())
        open(a.out, "w").write(json.dumps(scripts(rows, lambda req, sets: scored(ask(st, req, sets, rn))), indent=1))
    elif a.cmd == "select3":
        st, rn = store_of(a.store), store_of(a.run)
        ask_fn = lambda req, sets: scored(ask(st, req, sets, rn))      # noqa: E731
        rows = read_table(BC.read_uri(a.evidence, BC.PROFILE).decode())
        singles = json.loads(BC.read_uri(a.references, BC.PROFILE))["singles"]
        s1, s2 = (json.loads(BC.read_uri(x, BC.PROFILE)) for x in (a.select1_sets, a.select2_sets))
        extra = [s1[n]["set"] for n in ("agent_a", "agent_b", "gradient_top16")] + [s2[n]["set"] for n in ("script_columns", "script_direct")]
        pool, added = greedy_pool(singles, extra)
        print(f"greedy's pool: {len(pool)} heads ({greedy_count(len(pool))} scored sets); added to the 64 best single heads: {added}", flush=True)
        assert added == EXPECTED_ADDED and len(pool) == 73, f"the pool is not the measured one: {added}"
        open(a.out, "w").write(json.dumps({"greedy": greedy(singles, ask_fn, extra), "script_raw": script_raw(rows, ask_fn)}, indent=1))
    elif a.cmd == "used":
        n, limit = used(store_of(a.store), a.requester)
        print(f"{a.requester}: {n} of {limit} scored sets used" if limit is not None else f"{a.requester}: no response yet, so the service's limit is not known")
    else:
        store_of(a.run).put("stop.json", b"{}")


if __name__ == "__main__":
    main()
