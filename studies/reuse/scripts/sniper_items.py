"""Items of the REUSE sniper jobs S1-S2 (studies/reuse/SPEC.md §7). No model; banks and UNITE's items only.

    python3 studies/reuse/scripts/sniper_items.py --j4c <j4c_items.json> --out studies/reuse/inputs

Six primary jobs, two per depth tercile (L 0-10, 11-21, 22-31), under the filters of SPEC §4: L >= 4, |J| >= 6, |O*| >= 6, J and O* share no
document and no marked token. Preferred: born at T_10 (so S2 at T_10 is their birth), O* has a ceiling split, and another item pole has P's
layer and sign (so D_foreign has a Q). Two per tercile drawn with seed 0 from the preferred pool, distinct neurons. J is capped at its first 12
contexts by rank. Plus the first kept planted pair per planted layer in listed order, and the known-number block at T_10 and T_15.
The chosen job ids go into the file, so the primary set can exclude them.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re

import numpy as np

HOME = pathlib.Path.home() / "projects"
HV = HOME / "interp_research-neurons-harvest"
EX = HOME / "interp_research-neurons-explain"
UN = HOME / "interp_research-unite"
CORPUS = HV / "bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3"
S_DIR = EX / "bank/w4/o7_s_v2/explain"
GRID = sorted([*(HV / "bank/neurons/w3/grid/1/out").glob("t*"), *(HV / "bank/neurons/w3/grid/1b/out").glob("t*")], key=lambda p: p.name)
PLANTED = UN / "studies/unite/results/j1/1/t15/planted_contexts.json"
J4C_SHA256 = "96d8a72a4fef2a5a425f3a13e09c96a98b5d3d2efeea0b6ac7ef70676eea9a62"
KNOWN_POLES = ["L05N4410+", "L15N9012+", "L25N475+"]
TS = (10, 15)
PLANT_LAYERS = (5, 15, 26)
J_CAP, MIN_SIDE, MIN_L, BIRTH = 12, 6, 4, 10
SEED = 0
POLE_RE = re.compile(r"^L(\d+)N(\d+)([+-])$")


def parse(p):
    m = POLE_RE.match(p)
    assert m, p
    return int(m[1]), int(m[2]), m[3]


def tercile(L):
    return int(L >= 11) + int(L >= 22)


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def known_block(grid_poles, ts=TS):
    """UNITE's known block (build_items.known_block) at the checkpoints `ts` (default T_10 and T_15): the grid's own exemplar_a, and the previous grid
    checkpoint's as the failing input."""
    assert min(ts) >= 1, "T_0 has no previous grid checkpoint for the failing input"
    idx = [grid_poles.index(p) for p in KNOWN_POLES]
    tok = np.load(GRID[15] / "poles/positions.npz")["tok"][idx]
    bank = {t: np.load(GRID[t] / "poles/exemplar_a.npz")["a"][idx] for t in range(16)}
    return {"poles": KNOWN_POLES, "tok": tok.tolist(), "a_bank": {f"T_{t}": bank[t].tolist() for t in ts},
            "a_wrong": {f"T_{t}": bank[t - 1].tolist() for t in ts}, "wrong_rule": "the previous grid checkpoint's exemplar_a"}


def clusters_of(items, pole):
    """Every cluster of a pole that the items name, as job or as older job: {c: ranks}."""
    out = {}
    for j in items["jobs"]:
        if j["pole"] == pole:
            out[j["c"]] = j["ranks"]
            for o in j["older"]:
                out[o["c"]] = o["ranks"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j4c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert sha256(a.j4c) == J4C_SHA256, "j4c_items.json is not the UNITE items file"
    items = json.loads(pathlib.Path(a.j4c).read_text())
    tokens = np.load(CORPUS / "tokens.npy", mmap_mode="r")
    offsets = np.load(CORPUS / "doc_offsets.npy")
    s_tok = np.load(S_DIR / "positions.npz")["tok"]
    s_poles = json.loads((S_DIR / "positions_poles.json").read_text())
    for p, t in items["tok"].items():
        assert t == s_tok[s_poles.index(p)].tolist(), f"{p}: items tok differs from positions.npz"
    print("items tok equal to positions.npz for", len(items["tok"]), "poles")
    pt = {p: np.asarray(t) for p, t in items["tok"].items()}
    doc = lambda t: set(np.searchsorted(offsets, t, "right").tolist())
    ids = lambda t: set(np.asarray(tokens[t]).tolist())
    by_ls = collections.defaultdict(list)
    for p in sorted(items["tok"]):
        L, _, s = parse(p)
        by_ls[(L, s)].append(p)

    # ------------------------------------------------------------------------ the SPEC §4 pool, then the preferred pool
    pool, pref = collections.defaultdict(list), collections.defaultdict(list)
    for j in items["jobs"]:
        if not j["primary"]:
            continue
        L, n, s = parse(j["pole"])
        o = next(o for o in j["older"] if o["c"] == j["o_star"])
        if L < MIN_L or len(j["ranks"]) < MIN_SIDE or len(o["ranks"]) < MIN_SIDE:
            continue
        tj, to = pt[j["pole"]][j["ranks"]], pt[j["pole"]][o["ranks"]]
        if doc(tj) & doc(to) or ids(tj) & ids(to):
            continue
        pool[tercile(L)].append(j)
        q = [p for p in by_ls[(L, s)] if p != j["pole"]]
        ceil_of_ostar = j["ceiling"] is not None and j["ceiling"]["c"] == j["o_star"]
        if j["birth"] == BIRTH and ceil_of_ostar and q:
            pref[tercile(L)].append(j)
    print("SPEC §4 pool (primary, L >= 4, |J| >= 6, |O*| >= 6, no shared document or marked token):", {k: len(v) for k, v in sorted(pool.items())}, "total", sum(map(len, pool.values())))
    print("preferred (born T_10, O* has a ceiling split, a foreign pole exists):", {k: len(v) for k, v in sorted(pref.items())})

    rng = np.random.default_rng(SEED)
    chosen = []
    for ter in (0, 1, 2):
        cand = sorted(pref[ter], key=lambda j: j["job"])
        assert len(cand) >= 2, f"tercile {ter}: {len(cand)} preferred jobs"
        picked, neurons = [], set()
        for i in rng.permutation(len(cand)):
            nrn = cand[i]["pole"][:-1]
            if nrn not in neurons:
                picked.append(cand[i])
                neurons.add(nrn)
            if len(picked) == 2:
                break
        assert len(picked) == 2, ter
        chosen += picked

    jobs = []
    for j in chosen:
        L, n, s = parse(j["pole"])
        o = next(o for o in j["older"] if o["c"] == j["o_star"])
        J = sorted(j["ranks"])[:J_CAP]
        side = j["ceiling"]["sides"]
        foreign = []
        for q in by_ls[(L, s)]:
            if q == j["pole"]:
                continue
            cl = clusters_of(items, q)
            c = min(cl, key=lambda c: (-len(cl[c]), c))
            foreign.append({"pole": q, "c": c, "ranks": sorted(cl[c]), "tok": pt[q][sorted(cl[c])].tolist()})
        jobs.append({"job": j["job"], "pole": j["pole"], "layer": L, "neuron": n, "sign": s, "tercile": tercile(L), "c": j["c"], "birth": j["birth"],
                     "t_before": j["t_before"], "flagged": j["flagged"], "o_star": j["o_star"],
                     "J_ranks": J, "J_tok": pt[j["pole"]][J].tolist(), "n_J_uncapped": len(j["ranks"]),
                     "O_ranks": sorted(o["ranks"]), "O_tok": pt[j["pole"]][sorted(o["ranks"])].tolist(),
                     "ceiling": {"c": j["ceiling"]["c"], "sides_ranks": side, "sides_tok": [pt[j["pole"]][x].tolist() for x in side]},
                     "foreign_candidates": foreign})
        print(f"{j['job']}: L{L} tercile {tercile(L)} birth T_{j['birth']} |J| {len(j['ranks'])} (capped {len(J)}) |O*| {len(o['ranks'])} "
              f"ceiling sides {[len(x) for x in side]} foreign candidates {len(foreign)}")
    # three ceiling splits in S1: per tercile, the chosen job whose split has the larger smaller side (ties: the first drawn)
    for ter in (0, 1, 2):
        js = [x for x in jobs if x["tercile"] == ter]
        best = max(js, key=lambda x: min(map(len, x["ceiling"]["sides_ranks"])))
        for x in js:
            x["ceiling"]["in_s1"] = x is best
    print("ceiling splits in S1:", [x["job"] for x in jobs if x["ceiling"]["in_s1"]])

    # ------------------------------------------------------------------------ planted pairs and the known block
    pl = json.loads(PLANTED.read_text())
    planted = []
    for L in PLANT_LAYERS:
        r = next(v for v in pl.values() if v["kept"] and v["layer"] == L)
        J, O = r["J"][:J_CAP], r["O"]
        planted.append({"unit": r["unit"], "layer": L, "a": r["a"], "b": r["b"], "lam": r["lam"], "J_idx": J, "O_idx": O,
                        "J_tok": [r["tok"][i] for i in J], "O_tok": [r["tok"][i] for i in O], "n_J_uncapped": len(r["J"])})
        print(f"planted {r['unit']}: |J| {len(r['J'])} (capped {len(J)}) |O| {len(O)}")
    grid_poles = json.loads((GRID[15] / "poles/poles.json").read_text())
    known = known_block(grid_poles)
    assert known["tok"] == items["known"]["tok"] and known["a_bank"]["T_15"] == items["known"]["a_bank"]["T_15"], "the T_15 known block differs from UNITE's"
    print("known block: T_15 equal to j4c's; T_10 from", GRID[10].name)

    obj = {"jobs": jobs, "planted": planted, "known": known,
           "selection": {"chosen_job_ids": [j["job"] for j in chosen], "seed": SEED,
                         "rule": "SPEC §4 filters; preferred: birth T_10, O*'s ceiling split, a foreign pole of P's layer and sign; two per tercile from the preferred pool, distinct neurons",
                         "pool_by_tercile": {str(k): len(v) for k, v in sorted(pool.items())}, "preferred_by_tercile": {str(k): len(v) for k, v in sorted(pref.items())},
                         "j_cap": J_CAP},
           "sources": {"j4c_items_sha256": J4C_SHA256, "planted_contexts": str(PLANTED.relative_to(HOME)), "planted_contexts_sha256": sha256(PLANTED),
                       "positions": str((S_DIR / "positions.npz").relative_to(HOME)), "doc_offsets": str((CORPUS / "doc_offsets.npy").relative_to(HOME)),
                       "grid_t10": GRID[10].name, "grid_t15": GRID[15].name}}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(obj, sort_keys=True).encode()
    (out / "sniper_items.json").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    print("chosen:", obj["selection"]["chosen_job_ids"])
    print("SNIPER_ITEMS_OK", sha, f"s3://pg-lineage-769063704696/results/reuse/inputs/{sha[:12]}/sniper_items.json")


if __name__ == "__main__":
    main()
