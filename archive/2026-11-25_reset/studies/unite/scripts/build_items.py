"""Build the items file of every UNITE job from banks (GPU_QUEUE_2026-10-31.md §2). Extends birthcount.py. No model.

    PYTHONDONTWRITEBYTECODE=1 python3 studies/unite/scripts/build_items.py --out studies/unite/inputs

Stops if a count differs from the queue: 1,049 jobs, 108 flagged, 451 poles, 278 neurons, primary 841 with 77 flagged,
35,089 contexts; gate 40 poles, 81 late-born jobs on 31 poles, t_before equal to judgments.jsonl.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import re
import sys

import numpy as np

HOME = pathlib.Path.home() / "projects"
EX = HOME / "interp_research-neurons-explain"
HV = HOME / "interp_research-neurons-harvest"
S_DIR = EX / "bank/w4/o7_s_v2/explain"
GATE_DIR = EX / "bank/w4/o7_gate_v2_sonnet_js/explain"
Q2 = EX / "bank/w5/verdict/samples/q2_clusters.jsonl"
GRID = sorted([*(HV / "bank/neurons/w3/grid/1/out").glob("t*"), *(HV / "bank/neurons/w3/grid/1b/out").glob("t*")], key=lambda p: p.name)
T15_TOPK = HV / "bank/neurons/w1/o7_t15/1/out/o7_t15/topk"
CORPUS = HV / "bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3"
LIBERO = pathlib.Path(__file__).resolve().parents[3] / "studies/lineage/cross-lineage/results/parallax_pi0_endpoint_artifact_p1b_v1/result.json"
KNOWN_POLES = ["L05N4410+", "L15N9012+", "L25N475+"]      # three gate poles spread over depth, frozen in PREREG §4
PILOT = (7, 10, 13, 15)
PLANT_LAYERS = (5, 15, 26)
PLANT_PRIMARY, PLANT_RESERVE = 20, 40
ID_PRIOR, ID_CAP = 64, 200
SEED = 0


def expect(name, got, want):
    print(f"{name}: {got}")
    assert got == want, f"{name}: {got}, queue says {want}"


def verdict_module():
    sys.dont_write_bytecode = True                 # the explain worktree is a read-only input
    sys.path.insert(0, str(EX))
    spec = importlib.util.spec_from_file_location("neurons_verdict_read_only", EX / "infra/pg/neurons_verdict.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def tok_set(pole_tok, ranks, tokens):
    return set(np.asarray(tokens[pole_tok[ranks]]).tolist())


def ceiling_split(ranks, pole_tok, tokens, offsets):
    """Split a job into two sides that share no marked token id and no document, each with at least 3 contexts: connected
    components over 'same token id or same document', largest first, each onto the currently smaller side. None if impossible."""
    if len(ranks) < 6:
        return None
    t = pole_tok[ranks]
    ids, docs = np.asarray(tokens[t]), np.searchsorted(offsets, t, "right")
    parent = list(range(len(ranks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(ranks)):
        for j in range(i):
            if ids[i] == ids[j] or docs[i] == docs[j]:
                parent[find(i)] = find(j)
    comps = collections.defaultdict(list)
    for i, r in enumerate(ranks):
        comps[find(i)].append(int(r))
    sides = [[], []]
    for c in sorted(comps.values(), key=lambda c: (-len(c), c[0])):
        sides[len(sides[0]) > len(sides[1])] += c
    return None if min(map(len, sides)) < 3 else [sorted(sides[0]), sorted(sides[1])]


def job_records(rows_by_pole, pole_tok, tokens, offsets):
    """One record per late-born job with at least 3 contexts and at least one older job present at t_before with at least 3
    contexts sharing no marked token. O* is the largest such older job (ties: lower c). Its ceiling is the split of the largest
    clean older job that has one."""
    out = []
    for pole, rows in sorted(rows_by_pole.items()):
        pt = pole_tok[pole]
        for r in rows:
            if r["status"] != "late_primary" or len(r["ranks"]) < 3:
                continue
            tb = r["t_before"]
            older = [o for o in rows if o is not r and not o["echo"] and o["present_pct"][tb] and len(o["ranks"]) >= 3]
            mine = tok_set(pt, r["ranks"], tokens)
            clean = sorted((o for o in older if not (tok_set(pt, o["ranks"], tokens) & mine)), key=lambda o: (-len(o["ranks"]), o["c"]))
            if not clean:
                continue
            ceil = None
            for o in clean:
                s = ceiling_split(o["ranks"], pt, tokens, offsets)
                if s is not None:
                    ceil = {"c": o["c"], "sides": s}
                    break
            out.append({"job": r["cluster"], "pole": pole, "c": r["c"], "ranks": r["ranks"], "birth": r["birth_pct"], "t_before": tb,
                        "flagged": bool(r.get("flagged")), "primary": r["birth_pct"] <= 13, "main_older": any(o["is_main"] for o in clean),
                        "older": [{"c": o["c"], "ranks": o["ranks"], "is_main": o["is_main"]} for o in clean], "o_star": clean[0]["c"], "ceiling": ceil})
    return out


def neuron_of(pole):
    return pole[:-1]


def halves(poles):
    neurons = sorted({neuron_of(p) for p in poles})
    perm = np.random.default_rng(SEED).permutation(len(neurons))
    a = {neurons[i] for i in perm[:len(neurons) // 2]}
    return {p: ("A" if neuron_of(p) in a else "B") for p in poles}


def known_block(GRID_DIRS, grid_poles, ts):
    """The harvest's own values for the three known-number poles at each load, and a different checkpoint's as the failing input."""
    idx = [grid_poles.index(p) for p in KNOWN_POLES]
    tok = np.load(GRID_DIRS[15] / "poles/positions.npz")["tok"][idx]
    bank = {t: np.load(GRID_DIRS[t] / "poles/exemplar_a.npz")["a"][idx] for t in range(16)}
    return {"poles": KNOWN_POLES, "tok": tok.tolist(),
            "a_bank": {f"T_{t}": bank[t].tolist() for t in ts},
            "a_wrong": {f"T_{t}": bank[t - 1 if t > 0 else 1].tolist() for t in ts}, "wrong_rule": "the previous grid checkpoint's exemplar_a"}


def identity_pairs(gate_poles, grid_poles, tokens, offsets):
    top = np.load(GRID[15] / "poles/top1000.npz")["tok"]
    pairs = []
    for p in gate_poles:
        toks = top[grid_poles.index(p)]
        seen = collections.defaultdict(list)
        for t in toks[toks >= 0]:
            t = int(t)
            if t % 2048 >= ID_PRIOR:
                seen[np.asarray(tokens[t - ID_PRIOR:t + 1]).tobytes()].append(t)
        n_p = 0
        for ts in seen.values():
            ts = sorted(ts)
            docs = np.searchsorted(offsets, ts, "right")
            for i in range(len(ts)):
                j = next((j for j in range(i + 1, len(ts)) if docs[j] != docs[i]), None)
                if j is not None and n_p < 20:
                    pairs.append({"pole": p, "tok": [ts[i], ts[j]]})
                    n_p += 1
    rng = np.random.default_rng(SEED)
    rng.shuffle(pairs)
    return pairs[:ID_CAP]


def planted(excluded):
    rng = np.random.default_rng(SEED)
    out = []
    for L in PLANT_LAYERS:
        v = np.load(T15_TOPK / f"layer_{L:02d}.npz")["a"][:, 0, 24]              # 25th-ranked value of the + pole, T_15
        ok = np.flatnonzero(np.nan_to_num(v) > 0)
        ok = np.array([n for n in ok if (L, int(n)) not in excluded])
        draw = rng.choice(ok, size=2 * (PLANT_PRIMARY + PLANT_RESERVE), replace=False)
        for i in range(PLANT_PRIMARY + PLANT_RESERVE):
            a, b = int(draw[2 * i]), int(draw[2 * i + 1])
            out.append({"unit": f"PL{L:02d}_{i:02d}", "layer": L, "a": a, "b": b, "lam": float(v[a] / v[b]),
                        "reserve": i >= PLANT_PRIMARY, "half": "AB"[i % 2], "order": i})
    return out


def libero_list():
    d = json.loads(LIBERO.read_text())["hf_libero_wheel"]["bddl_by_suite_in_wheel_member_order"]
    seen = []
    for suite, rows in sorted(d.items()):
        seen += [r["language"] for r in rows if r["language"] not in seen]
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    NV = verdict_module()
    assert [g.name for g in GRID] == [f"t{i:02d}_step{s}" for i, s in enumerate(NV.GRID_STEPS)], [g.name for g in GRID]
    tokens = np.load(CORPUS / "tokens.npy", mmap_mode="r")
    offsets = np.load(CORPUS / "doc_offsets.npy")
    grid_poles = json.loads((GRID[15] / "poles/poles.json").read_text())
    expect("grid poles", len(grid_poles), 640)

    # ------------------------------------------------------------------------ S
    s_tok = np.load(S_DIR / "positions.npz")["tok"]
    expect("S tok shape", s_tok.shape, (600, 50))
    s_poles = json.loads((S_DIR / "positions_poles.json").read_text())
    rows = [json.loads(x) for x in Q2.read_text().split("\n") if x.strip()]
    expect("S clusters", len(rows), 2465)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["pole"]].append(r)
    s_pt = {p: s_tok[i] for i, p in enumerate(s_poles)}
    S = job_records(by, s_pt, tokens, offsets)
    expect("jobs", len(S), 1049)
    expect("flagged", sum(j["flagged"] for j in S), 108)
    expect("poles", len({j["pole"] for j in S}), 451)
    expect("neurons", len({neuron_of(j["pole"]) for j in S}), 278)
    prim = [j for j in S if j["primary"]]
    expect("primary", len(prim), 841)
    expect("primary flagged", sum(j["flagged"] for j in prim), 77)
    ctx = collections.Counter()
    for j in S:
        ctx[j["birth"]] += len(j["ranks"]) + sum(len(o["ranks"]) for o in j["older"])
    expect("contexts", sum(ctx.values()), 35089)
    expect("births", dict(sorted(collections.Counter(j["birth"] for j in S).items())),
           {4: 2, 5: 6, 6: 12, 7: 19, 8: 50, 9: 66, 10: 102, 11: 145, 12: 203, 13: 236, 14: 182, 15: 26})

    # sample 1 of the clusterer: the same birth rules with the samples exchanged, for the secondary repeat. Only poles with a Gram can be scored.
    orig = NV.clusters_by_pole
    NV.clusters_by_pole = lambda e: {p: {0: x[1], 1: x[0]} for p, x in orig(e).items()}
    t1 = NV.grid_cluster_tables([str(g) for g in GRID], S_DIR)
    NV.clusters_by_pole = orig
    s1 = [{"pole": j["pole"], "ranks": j["ranks"], "birth": j["birth"], "o_ranks": next(o for o in j["older"] if o["c"] == j["o_star"])["ranks"]} for j in job_records(t1, s_pt, tokens, offsets)]
    print("sample 1 jobs:", len(s1))

    # ------------------------------------------------------------------------ gate
    g_poles = json.loads((GATE_DIR / "positions_poles.json").read_text())
    expect("gate poles", len(g_poles), 40)
    g_tok = np.load(GATE_DIR / "positions.npz")["tok"]
    g_rows = [json.loads(x) for x in (GATE_DIR / "clusters.jsonl").read_text().split("\n") if x.strip()]
    expect("gate cluster rows", len(g_rows), 80)
    tables = NV.grid_cluster_tables([str(g) for g in GRID], GATE_DIR)
    late = [r for t in tables.values() for r in t if r["status"] == "late_primary"]
    expect("gate late-born", len(late), 81)
    expect("gate late poles", len({r["pole"] for r in late}), 31)
    judged = {}
    for x in (GATE_DIR / "judgments.jsonl").read_text().split("\n"):
        if x.strip():
            d = json.loads(x)
            if not d["control"]:
                judged[d["cluster"]] = d["t_before"]
    for r in late:
        assert judged[r["cluster"]] == f"T_{r['t_before']}", (r["cluster"], judged.get(r["cluster"]), r["t_before"])
    print("gate t_before match judgments.jsonl:", len(late))
    g_pt = {p: g_tok[i] for i, p in enumerate(g_poles)}
    G = job_records(tables, g_pt, tokens, offsets)
    half = halves(g_poles)
    print("gate items after filters:", len(G), collections.Counter(j["birth"] for j in sorted(G, key=lambda j: j["birth"])),
          "half B:", sum(half[j["pole"]] == "B" for j in G))
    print("before filters at T_7, T_10, T_13:", [sum(r["birth_pct"] == t for r in late) for t in (7, 10, 13)])
    # the room ceiling: per gate pole, the largest job with a valid split at T_15
    room_ceiling = {}
    for p, t in tables.items():
        for r in sorted((r for r in t if not r["echo"]), key=lambda r: (-len(r["ranks"]), r["c"])):
            s = ceiling_split(r["ranks"], g_pt[p], tokens, offsets)
            if s is not None:
                room_ceiling[p] = {"c": r["c"], "sides": s}
                break
    print("gate poles with a room ceiling:", len(room_ceiling), "half B:", sum(half[p] == "B" for p in room_ceiling))

    excluded = {(int(m[1]), int(m[2])) for p in grid_poles + s_poles + g_poles for m in [re.match(r"L(\d+)N(\d+)", p)]}
    plants = planted(excluded)
    ids = identity_pairs(g_poles, grid_poles, tokens, offsets)
    print("identity pairs:", len(ids), "distinct poles:", len({x["pole"] for x in ids}))

    S_half = halves(sorted({j["pole"] for j in S}))
    job_counts = [[len(j["ranks"]), max(len(o["ranks"]) for o in j["older"])] for j in S]

    # ------------------------------------------------------------------------ files
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_of = lambda pt, ps: {p: pt[p].tolist() for p in ps}
    pilot_units = {f"T_{t}": sorted({j["pole"] for j in G if j["birth"] == t}) for t in (7, 10, 13)}
    pilot_units["T_15"] = list(g_poles)
    files = {
        "j0_items.json": {"poles": KNOWN_POLES, "known": known_block(GRID, grid_poles, [15])},
        "j1_items.json": {"tok": tok_of(g_pt, g_poles), "half": half, "jobs": G, "units": pilot_units, "room_ceiling": room_ceiling, "planted": plants,
                          "identity": ids, "job_counts": job_counts, "known": known_block(GRID, grid_poles, list(PILOT)),
                          "exemplar_t15": {p: np.load(GRID[15] / "poles/exemplar_a.npz")["a"][grid_poles.index(p)].tolist() for p in g_poles}},
        "j2_items.json": {"libero": libero_list(), "libero_source": str(LIBERO.relative_to(LIBERO.parents[4])), "hops": ["H4", "H5", "H5p"]},
        "j5_items.json": {"hops": ["H5", "H5p", "H4"], "k": [10, 100, 1000, 10000]},
    }
    all_poles_t = collections.defaultdict(set)
    for j in S:
        all_poles_t[j["birth"]].add(j["pole"])
    all_poles_t[15] |= {j["pole"] for j in S}
    n_ctx = {t: int((s_tok[[s_poles.index(p) for p in ps]] >= 0).sum()) for t, ps in sorted(all_poles_t.items())}
    print("J4 pole-checkpoint pairs and contexts per checkpoint (all 50 ranks):", {f"T_{t}": (len(all_poles_t[t]), n_ctx[t]) for t in n_ctx}, "total", sum(n_ctx.values()))
    for name, ts in (("j4a", range(4, 11)), ("j4b", range(11, 14)), ("j4c", (14, 15))):
        ps = sorted({p for t in ts for p in all_poles_t[t]})
        files[f"{name}_items.json"] = {"s1_jobs": s1 if name == "j4c" else [], "tok": tok_of(s_pt, ps), "half": {p: S_half[p] for p in ps}, "jobs": [j for j in S if j["birth"] in ts or (15 in ts)],
                                       "units": {f"T_{t}": sorted(all_poles_t[t]) for t in ts}, "known": known_block(GRID, grid_poles, list(ts))}
    print("LIBERO instructions:", len(files["j2_items.json"]["libero"]))
    h = hashlib.sha256()
    for name in sorted(files):
        body = json.dumps(files[name], sort_keys=True).encode()
        h.update(name.encode() + b"\0" + hashlib.sha256(body).digest())
    sha = h.hexdigest()[:12]
    d = out / sha
    d.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, obj in files.items():
        body = json.dumps(obj, sort_keys=True).encode()
        (d / name).write_bytes(body)
        manifest[name] = {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
    (d / "manifest.json").write_text(json.dumps({"sha12": sha, "files": manifest, "grid": [g.name for g in GRID]}, indent=1))
    print("ITEMS_OK", sha, d)


if __name__ == "__main__":
    main()
