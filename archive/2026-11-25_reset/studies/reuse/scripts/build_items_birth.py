"""Items of SPEC4 BIRTH (studies/reuse/SPEC4_birth.md §4). No model; UNITE's items, the REUSE pool and the frozen REUSE inputs only.

    python3 studies/reuse/scripts/build_items_birth.py --j4c <j4c_items.json> --out studies/reuse/inputs

Primary set: the 150 jobs of primary_items.json (manifest b972b00ceff4), rebuilt here from UNITE's items with build_items.py's rules and asserted
equal to primary_items.json's records, then copied from that file unchanged. Fresh set: every pool case (reuse_candidates.json, 312) that is not a
primary or sniper case and whose neuron (the pole without its sign, as build_items counts primary_neurons) carries no primary case. Each fresh record
carries a primary record's fields, built with the same rules: J and O* capped at 12 contexts by rank, the ceiling split of O* when the pool says
has_ceiling (else null), the clusterer's sample-0 label (descriptive only), foreign candidates = the item poles of P's layer and sign.
The planted pairs are setting_items.json's 56. The known block holds T_5, T_6..T_13 and T_15 (sniper_items.known_block; T_5's failing input is the
T_4 bank). The builder stops if a count differs from SPEC4 §4 or if a fresh case shares a neuron with a primary case.
Writes birth_items.json and manifest_birth_<sha12>.json into --out; the coordinator uploads both.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

import build_items as BI
import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
INPUTS = REPO / "studies/reuse/inputs"
PRIMARY_MANIFEST = INPUTS / "manifest_b972b00ceff4.json"
PRIMARY_ITEMS = INPUTS / "primary_items.json"
SETTING_ITEMS = INPUTS / "setting_items.json"
KNOWN_TS = (5, 6, 7, 8, 9, 10, 11, 12, 13, 15)
BUCKET = "s3://pg-lineage-769063704696/results/mdl/reuse_birth/inputs"
EXPECT = {"fresh": 93, "fresh_neurons": 59, "fresh_by_tercile": [24, 33, 36], "fresh_with_ceiling": 35,
          "fresh_birth": {"T_6": 2, "T_7": 3, "T_8": 3, "T_9": 4, "T_10": 16, "T_11": 10, "T_12": 25, "T_13": 30}}   # SPEC4 §4, counted 2026-11-02


def neuron(pole: str) -> str:
    return pole[:-1]


def disjoint_or_stop(primary: list, fresh: list):
    """SPEC4 §4: no fresh case may share a neuron with a primary case. Prints the cases that do and exits 1."""
    pn = {neuron(p["pole"]) for p in primary}
    shared = [f["job"] for f in fresh if neuron(f["pole"]) in pn]
    if shared:
        print(f"BUILD_ITEMS_STOP: {len(shared)} fresh cases share a neuron with a primary case: {shared[:10]}", file=sys.stderr)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j4c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert SI.sha256(a.j4c) == SI.J4C_SHA256, "j4c_items.json is not the UNITE items file"
    items = json.loads(pathlib.Path(a.j4c).read_text())
    pool_file = json.loads(BI.POOL.read_text())
    assert pool_file["items_sha256"] == SI.J4C_SHA256 and pool_file["n_pool"] == len(pool_file["pool"]) == 312, "the pool is not the 312-job pool of SPEC §4"
    pman = json.loads(PRIMARY_MANIFEST.read_text())
    assert sorted(pman["excluded_sniper_jobs"]) == sorted(BI.SNIPER_IDS), "the primary manifest names other sniper jobs than build_items.py"
    pitems, setting = json.loads(PRIMARY_ITEMS.read_text()), json.loads(SETTING_ITEMS.read_text())
    assert pman["files"]["primary_items.json"]["sha256"] == SI.sha256(PRIMARY_ITEMS), "primary_items.json is not the file the manifest names"
    assert pman["files"]["setting_items.json"]["sha256"] == SI.sha256(SETTING_ITEMS), "setting_items.json is not the file the manifest names"
    assert [j["job"] for j in pitems["jobs"]] == pman["primary_job_ids"], "primary_items.json's jobs are not the manifest's primary_job_ids"
    pt = {p: np.asarray(t) for p, t in items["tok"].items()}
    by_job = {j["job"]: j for j in items["jobs"] if j["primary"]}
    by_ls = collections.defaultdict(list)
    for p in sorted(items["tok"]):
        L, _, s = SI.parse(p)
        by_ls[(L, s)].append(p)
    cl = {(r["pole"], r["sample"]): r for r in BI.jl(BI.CLUSTERS)}

    def capped(ranks):
        return sorted(ranks)[:BI.CAP]

    def ceiling_of(j):
        sides = [capped(s) for s in j["ceiling"]["sides"]]
        return {"c": j["ceiling"]["c"], "sides_ranks": sides, "sides_tok": [pt[j["pole"]][s].tolist() for s in sides],
                "n_sides_uncapped": [len(s) for s in j["ceiling"]["sides"]]}

    def lab(j):
        s0 = {x["c"]: x for x in cl[(j["pole"], 0)]["clusters"]}
        assert sorted(s0[j["c"]]["exemplar_ranks"]) == sorted(j["ranks"]), j["job"]
        return BI.label(cl, j["pole"], j["c"], j["o_star"])

    def record(jid: str, has_ceiling: bool) -> dict:
        """build_items.py's primary record, with the ceiling split of O* only when the pool says has_ceiling."""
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
        assert has_ceiling == bool(j["ceiling"] and j["ceiling"]["c"] == j["o_star"]), jid
        return {"job": jid, "pole": j["pole"], "layer": L, "neuron": n, "sign": s, "tercile": SI.tercile(L), "c": j["c"], "birth": j["birth"],
                "t_before": j["t_before"], "flagged": j["flagged"], "o_star": j["o_star"],
                "J_ranks": J, "J_tok": pt[j["pole"]][J].tolist(), "n_J_uncapped": len(j["ranks"]),
                "O_ranks": O, "O_tok": pt[j["pole"]][O].tolist(), "n_O_uncapped": len(o["ranks"]),
                "ceiling": ceiling_of(j) if has_ceiling else None, "label": lb, "foreign_candidates": foreign}

    # ------------------------------------------------------------------------ the primary set, rebuilt and checked, then copied unchanged
    pool = {r["job"]: r for r in pool_file["pool"]}
    rebuilt = [record(x, pool[x]["has_ceiling"]) for x in pman["primary_job_ids"]]
    assert json.dumps(rebuilt, sort_keys=True) == json.dumps(pitems["jobs"], sort_keys=True), "the rebuilt primary records differ from primary_items.json's"
    primary = pitems["jobs"]

    # ------------------------------------------------------------------------ the fresh set: the whole remainder on new neurons
    taken = set(pman["primary_job_ids"]) | set(pman["excluded_sniper_jobs"])
    pn = {neuron(p["pole"]) for p in primary}
    fresh_ids = sorted(r["job"] for r in pool_file["pool"] if r["job"] not in taken and neuron(r["pole"]) not in pn)
    fresh = [record(x, pool[x]["has_ceiling"]) for x in fresh_ids]
    for f in fresh:
        r = pool[f["job"]]
        assert (r["pole"], r["layer"], r["tercile"], r["birth"], r["o_star"]) == (f["pole"], f["layer"], f["tercile"], f["birth"], f["o_star"]), f["job"]
        assert f["t_before"] == f["birth"] - 1, (f["job"], f["birth"], f["t_before"], "t_before is not birth - 1")
        assert f["ceiling"] is None or min(len(x) for x in f["ceiling"]["sides_ranks"]) >= 3, f["job"]
    disjoint_or_stop(primary, fresh)
    lab_f = collections.Counter(f["label"] for f in fresh)
    counts = {"fresh": len(fresh), "fresh_neurons": len({neuron(f["pole"]) for f in fresh}), "fresh_poles": len({f["pole"] for f in fresh}),
              "fresh_by_tercile": [sum(f["tercile"] == t for f in fresh) for t in (0, 1, 2)],
              "fresh_with_ceiling": sum(f["ceiling"] is not None for f in fresh),
              "fresh_birth": dict(sorted(collections.Counter(f"T_{f['birth']}" for f in fresh).items(), key=lambda x: int(x[0][2:]))),
              "fresh_related": lab_f["related"], "fresh_unrelated": lab_f["unrelated"],
              "fresh_without_foreign_candidate": sum(not f["foreign_candidates"] for f in fresh),
              "fresh_ceiling_splits": len({(f["pole"], f["ceiling"]["c"]) for f in fresh if f["ceiling"]}),
              "primary": len(primary), "primary_neurons": len(pn),
              "primary_birth": dict(sorted(collections.Counter(f"T_{p['birth']}" for p in primary).items(), key=lambda x: int(x[0][2:]))),
              "primary_splits": len({(p["pole"], p["ceiling"]["c"]) for p in primary}), "pool": len(pool), "sniper_excluded": len(pman["excluded_sniper_jobs"])}
    for k, want in EXPECT.items():
        assert counts[k] == want, (k, counts[k], want, "the fresh set differs from SPEC4 §4's count")

    # ------------------------------------------------------------------------ planted pairs and the known block
    planted = setting["planted"]
    assert len(planted) == 56, len(planted)
    grid_poles = json.loads((SI.GRID[15] / "poles/poles.json").read_text())
    known = SI.known_block(grid_poles, KNOWN_TS)
    for t in (6, 7, 8, 9, 10, 11, 12, 13, 15):
        assert known["a_bank"][f"T_{t}"] == pitems["known"]["a_bank"][f"T_{t}"] and known["a_wrong"][f"T_{t}"] == pitems["known"]["a_wrong"][f"T_{t}"], t
    assert known["tok"] == pitems["known"]["tok"] and known["a_wrong"]["T_5"] == pitems["known"]["a_bank"]["T_4"], "the T_5 known block is not the grid's"
    counts["planted_pairs"] = len(planted)
    counts["known_checkpoints"] = sorted(known["a_bank"], key=lambda x: int(x[2:]))

    # ------------------------------------------------------------------------ the file and the manifest
    sources = {"j4c_items": str(pathlib.Path(a.j4c).resolve()), "j4c_items_sha256": SI.J4C_SHA256,
               "pool": str(BI.POOL.relative_to(SI.HOME)), "pool_sha256": SI.sha256(BI.POOL),
               "primary_manifest": str(PRIMARY_MANIFEST.relative_to(REPO)), "primary_manifest_sha256": SI.sha256(PRIMARY_MANIFEST),
               "primary_items": str(PRIMARY_ITEMS.relative_to(REPO)), "primary_items_sha256": SI.sha256(PRIMARY_ITEMS),
               "setting_items": str(SETTING_ITEMS.relative_to(REPO)), "setting_items_sha256": SI.sha256(SETTING_ITEMS),
               "clusters": str(BI.CLUSTERS.relative_to(SI.HOME)), "clusters_sha256": SI.sha256(BI.CLUSTERS),
               "label_rule": str(BI.LABELS_SCRIPT.relative_to(SI.HOME)) + " lab(), sample 0 (descriptive only)",
               "known_grid": [SI.GRID[t].name for t in (4,) + KNOWN_TS], "grid": pitems["sources"]["grid"]}
    rule = ("pool cases not in primary_job_ids or excluded_sniper_jobs whose neuron (pole without its sign) carries no primary case; sorted by job id; "
            "J and O* capped at 12 by rank; ceiling of O* when has_ceiling; foreign candidates the item poles of P's layer and sign")
    obj = {"primary": primary, "fresh": fresh, "planted": planted, "known": known, "job_counts": pitems["job_counts"], "sources": sources, "counts": counts,
           "fresh_rule": rule}
    body = json.dumps(obj, sort_keys=True).encode()
    h = hashlib.sha256()
    h.update(b"birth_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "birth_items.json").write_bytes(body)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_items_birth.py", "s3": f"{BUCKET}/birth_items.json",
                "files": {"birth_items.json": {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}}, "counts": counts,
                "fresh_job_ids": fresh_ids, "primary_job_ids": [p["job"] for p in primary], "fresh_rule": rule, "sources": sources}
    (out / f"manifest_birth_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    for k, v in counts.items():
        print(f"{k}: {v}")
    print("BUILD_ITEMS_OK", sha12)


if __name__ == "__main__":
    main()
