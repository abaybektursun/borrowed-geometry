"""Primary and setting items of REUSE (studies/reuse/SPEC.md §4). No model; banks and UNITE's items only.

    python3 studies/reuse/scripts/build_items.py --j4c <j4c_items.json> --out studies/reuse/inputs

Pool: UNITE's REUSE candidates (312 jobs, `reuse_candidates.json`), sorted by job id. The 6 sniper jobs are excluded from the draw first. From the
jobs whose O* has a ceiling split, 50 per depth tercile are drawn with numpy.random.default_rng(0), terciles in order 0, 1, 2: the primary set. The
other pool jobs with a split (the 6 sniper jobs among them) are the setting set; their ceiling splits are read once each in S3.
Sides are capped at their first 12 contexts by rank: J, O*, each ceiling side, each planted side, each foreign job.
Relatedness of J against O*: the clusterer's sample-0 pair marks, read as `labels_inventory.py` reads them.
Writes primary_items.json, setting_items.json and manifest_<sha12>.json into --out; the three are uploaded to the manifest's `s3` prefix.
"""
import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np

import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
POOL = SI.UN / "studies/unite/results/reuse_candidates.json"
CLUSTERS = SI.S_DIR / "clusters.jsonl"
LABELS_SCRIPT = SI.UN / "studies/unite/scripts/labels_inventory.py"
SNIPER_ITEMS = REPO / "studies/reuse/inputs/sniper_items.json"
SNIPER_IDS = ["L09N7823+:c3", "L07N7004-:c0", "L21N3982+:c2", "L12N8337-:c1", "L27N8796+:c2", "L27N7794+:c4"]   # SPEC §4
N_PER_TERCILE, CAP, SEED = 50, 12, 0
KNOWN_TS = tuple(range(1, 16))
BUCKET = "s3://pg-lineage-769063704696/results/reuse/inputs"


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def label(cl, pole, c, o):
    """labels_inventory.lab on sample 0: the pair mark between clusters c and o of the pole."""
    if c == o:
        return "same cluster"
    d = {(min(x[0], x[1]), max(x[0], x[1])): x[2] for x in cl[(pole, 0)]["pairs"]}
    return d.get((min(c, o), max(c, o)), "missing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j4c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert SI.sha256(a.j4c) == SI.J4C_SHA256, "j4c_items.json is not the UNITE items file"
    items = json.loads(pathlib.Path(a.j4c).read_text())
    pool_file = json.loads(POOL.read_text())
    assert pool_file["items_sha256"] == SI.J4C_SHA256 and pool_file["n_pool"] == len(pool_file["pool"]) == 312, "the pool is not the 312-job pool of SPEC §4"
    sniper = json.loads(SNIPER_ITEMS.read_text())
    assert sorted(sniper["selection"]["chosen_job_ids"]) == sorted(SNIPER_IDS), "sniper_items.json names other sniper jobs than SPEC §4"
    pt = {p: np.asarray(t) for p, t in items["tok"].items()}
    by_job = {j["job"]: j for j in items["jobs"] if j["primary"]}
    by_ls = collections.defaultdict(list)
    for p in sorted(items["tok"]):
        L, _, s = SI.parse(p)
        by_ls[(L, s)].append(p)
    cl = {(r["pole"], r["sample"]): r for r in jl(CLUSTERS)}

    # ------------------------------------------------------------------------ the pool, sorted by job id, and the draw
    pool = sorted(pool_file["pool"], key=lambda r: r["job"])
    for r in pool:
        j = by_job[r["job"]]
        assert r["has_ceiling"] == bool(j["ceiling"] and j["ceiling"]["c"] == j["o_star"]), r["job"]
        assert r["tercile"] == SI.tercile(r["layer"]) and r["o_star"] == j["o_star"], r["job"]
    assert all(s in {r["job"] for r in pool} for s in SNIPER_IDS), "a sniper job is not in the pool"
    split = [r for r in pool if r["has_ceiling"]]
    cand = {t: [r for r in split if r["tercile"] == t and r["job"] not in SNIPER_IDS] for t in (0, 1, 2)}
    print("pool", len(pool), "by tercile", [sum(r["tercile"] == t for r in pool) for t in (0, 1, 2)], "| with a split", [sum(r["tercile"] == t for r in split) for t in (0, 1, 2)],
          "| with a split, sniper jobs excluded", [len(cand[t]) for t in (0, 1, 2)])
    rng = np.random.default_rng(SEED)
    drawn = []
    for t in (0, 1, 2):
        assert len(cand[t]) >= N_PER_TERCILE, f"tercile {t}: {len(cand[t])} candidates"
        idx = rng.choice(len(cand[t]), N_PER_TERCILE, replace=False)
        drawn += [cand[t][i]["job"] for i in sorted(idx)]
    drawn_set = set(drawn)
    setting_ids = [r["job"] for r in split if r["job"] not in drawn_set]
    assert len(drawn_set) == 150 and not drawn_set & set(SNIPER_IDS)

    def capped(ranks):
        return sorted(ranks)[:CAP]

    def ceiling_of(j):
        sides = [capped(s) for s in j["ceiling"]["sides"]]
        return {"c": j["ceiling"]["c"], "sides_ranks": sides, "sides_tok": [pt[j["pole"]][s].tolist() for s in sides],
                "n_sides_uncapped": [len(s) for s in j["ceiling"]["sides"]]}

    def lab(j):
        s0 = {x["c"]: x for x in cl[(j["pole"], 0)]["clusters"]}
        assert sorted(s0[j["c"]]["exemplar_ranks"]) == sorted(j["ranks"]), j["job"]
        return label(cl, j["pole"], j["c"], j["o_star"])

    # ------------------------------------------------------------------------ primary jobs
    primary = []
    for jid in drawn:
        j = by_job[jid]
        L, n, s = SI.parse(j["pole"])
        o = next(o for o in j["older"] if o["c"] == j["o_star"])
        J, O = capped(j["ranks"]), capped(o["ranks"])
        foreign = []
        for q in by_ls[(L, s)]:
            if q == j["pole"]:
                continue
            cq = SI.clusters_of(items, q)
            c = min(cq, key=lambda c: (-len(cq[c]), c))
            foreign.append({"pole": q, "c": c, "ranks": capped(cq[c]), "tok": pt[q][capped(cq[c])].tolist(), "n_uncapped": len(cq[c])})
        lb = lab(j)
        assert lb in ("related", "unrelated"), (jid, lb)
        primary.append({"job": jid, "pole": j["pole"], "layer": L, "neuron": n, "sign": s, "tercile": SI.tercile(L), "c": j["c"], "birth": j["birth"],
                        "t_before": j["t_before"], "flagged": j["flagged"], "o_star": j["o_star"],
                        "J_ranks": J, "J_tok": pt[j["pole"]][J].tolist(), "n_J_uncapped": len(j["ranks"]),
                        "O_ranks": O, "O_tok": pt[j["pole"]][O].tolist(), "n_O_uncapped": len(o["ranks"]),
                        "ceiling": ceiling_of(j), "label": lb, "foreign_candidates": foreign})
    job_counts = [[len(p["J_ranks"]), len(p["O_ranks"])] for p in primary]

    # ------------------------------------------------------------------------ the setting set: each distinct ceiling split once
    primary_splits = {(p["pole"], p["ceiling"]["c"]) for p in primary}
    setting_jobs, splits = [], {}
    for jid in setting_ids:
        j = by_job[jid]
        L, n, s = SI.parse(j["pole"])
        key = f"{j['pole']}__c{j['ceiling']['c']}"
        setting_jobs.append({"job": jid, "pole": j["pole"], "layer": L, "tercile": SI.tercile(L), "sniper": jid in SNIPER_IDS, "split": key, "label": lab(j)})
        if key not in splits:
            splits[key] = {"split": key, "pole": j["pole"], "layer": L, "neuron": n, "sign": s, "tercile": SI.tercile(L), "jobs": [],
                           "shared_with_primary": (j["pole"], j["ceiling"]["c"]) in primary_splits, **ceiling_of(j)}
        splits[key]["jobs"].append(jid)
    for v in splits.values():
        assert min(len(x) for x in v["sides_ranks"]) >= 3, v["split"]

    # ------------------------------------------------------------------------ planted pairs and the known block
    pl = json.loads(SI.PLANTED.read_text())
    planted = []
    for r in pl.values():
        if not r["kept"]:
            continue
        assert r["J"] == sorted(r["J"]) and r["O"] == sorted(r["O"]) and bool(np.all(np.diff(r["a_plant"]) <= 0)), r["unit"]
        J, O = r["J"][:CAP], r["O"][:CAP]
        planted.append({"unit": r["unit"], "layer": r["layer"], "tercile": SI.tercile(r["layer"]), "order": r["order"], "half": r["half"], "a": r["a"], "b": r["b"],
                        "lam": r["lam"], "J_idx": J, "O_idx": O, "J_tok": [r["tok"][i] for i in J], "O_tok": [r["tok"][i] for i in O],
                        "n_J_uncapped": len(r["J"]), "n_O_uncapped": len(r["O"])})
    assert len(planted) == 56, len(planted)
    grid_poles = json.loads((SI.GRID[15] / "poles/poles.json").read_text())
    known = SI.known_block(grid_poles, KNOWN_TS)
    assert known["tok"] == items["known"]["tok"] and known["a_bank"]["T_15"] == items["known"]["a_bank"]["T_15"], "the T_15 known block differs from UNITE's"
    assert known["a_bank"]["T_10"] == sniper["known"]["a_bank"]["T_10"], "the T_10 known block differs from the sniper's"

    # ------------------------------------------------------------------------ files and the manifest
    sources = {"j4c_items_sha256": SI.J4C_SHA256, "pool": str(POOL.relative_to(SI.HOME)), "pool_sha256": SI.sha256(POOL),
               "clusters": str(CLUSTERS.relative_to(SI.HOME)), "clusters_sha256": SI.sha256(CLUSTERS), "label_rule": str(LABELS_SCRIPT.relative_to(SI.HOME)) + " lab(), sample 0",
               "planted_contexts": str(SI.PLANTED.relative_to(SI.HOME)), "planted_contexts_sha256": SI.sha256(SI.PLANTED),
               "positions": str((SI.S_DIR / "positions.npz").relative_to(SI.HOME)), "grid": [g.name for g in SI.GRID],
               "sniper_items": str(SNIPER_ITEMS.relative_to(REPO)), "sniper_items_sha256": SI.sha256(SNIPER_ITEMS)}
    draw = {"rule": "pool sorted by job id; sniper jobs excluded; O* has a ceiling split; 50 per tercile, terciles 0, 1, 2 in order, rng.choice(n, 50, replace=False) on one rng",
            "seed": SEED, "cap": CAP, "excluded_sniper_jobs": SNIPER_IDS}
    files = {"primary_items.json": {"jobs": primary, "known": known, "job_counts": job_counts, "draw": draw, "sources": sources},
             "setting_items.json": {"setting_jobs": setting_jobs, "ceilings": [splits[k] for k in sorted(splits)], "planted": planted, "known": known,
                                    "job_counts": job_counts, "draw": draw, "sources": sources}}
    h = hashlib.sha256()
    bodies = {}
    for name in sorted(files):
        bodies[name] = json.dumps(files[name], sort_keys=True).encode()
        h.update(name.encode() + b"\0" + hashlib.sha256(bodies[name]).digest())
    sha12 = h.hexdigest()[:12]

    lab_p = collections.Counter(p["label"] for p in primary)
    counts = {"pool": len(pool), "pool_by_tercile": [sum(r["tercile"] == t for r in pool) for t in (0, 1, 2)],
              "pool_with_split_by_tercile": [sum(r["tercile"] == t for r in split) for t in (0, 1, 2)],
              "candidates_by_tercile": [len(cand[t]) for t in (0, 1, 2)],
              "primary": len(primary), "primary_by_tercile": [sum(p["tercile"] == t for p in primary) for t in (0, 1, 2)],
              "primary_related": lab_p["related"], "primary_unrelated": lab_p["unrelated"],
              "primary_related_by_tercile": [sum(p["tercile"] == t and p["label"] == "related" for p in primary) for t in (0, 1, 2)],
              "primary_neurons": len({p["pole"][:-1] for p in primary}),
              "primary_birth": dict(sorted(collections.Counter(f"T_{p['birth']}" for p in primary).items(), key=lambda x: int(x[0][2:]))),
              "job_counts_J": dict(sorted(collections.Counter(c[0] for c in job_counts).items())),
              "job_counts_O": dict(sorted(collections.Counter(c[1] for c in job_counts).items())),
              "setting_jobs": len(setting_jobs), "setting_jobs_sniper": sum(s["sniper"] for s in setting_jobs),
              "setting_jobs_by_tercile": [sum(s["tercile"] == t for s in setting_jobs) for t in (0, 1, 2)],
              "setting_splits": len(splits), "setting_splits_by_tercile": [sum(v["tercile"] == t for v in splits.values()) for t in (0, 1, 2)],
              "setting_splits_neurons": len({v["pole"][:-1] for v in splits.values()}),
              "setting_splits_shared_with_primary": sum(v["shared_with_primary"] for v in splits.values()),
              "planted_pairs": len(planted), "planted_by_layer": dict(collections.Counter(str(p["layer"]) for p in planted)),
              "known_poles": known["poles"], "known_checkpoints": sorted(known["a_bank"], key=lambda x: int(x[2:]))}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_items.py", "s3": f"{BUCKET}/{sha12}/",
                "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in bodies.items()},
                "counts": counts, "excluded_sniper_jobs": SNIPER_IDS, "primary_job_ids": drawn, "setting_job_ids": setting_ids, "draw": draw, "sources": sources}
    for name, b in bodies.items():
        (out / name).write_bytes(b)
    (out / f"manifest_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("BUILD_ITEMS_OK", sha12, f"{BUCKET}/{sha12}/")


if __name__ == "__main__":
    main()
