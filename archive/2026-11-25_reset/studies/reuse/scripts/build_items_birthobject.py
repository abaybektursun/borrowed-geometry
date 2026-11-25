"""Items of SPEC8 BIRTHOBJECT (studies/reuse/SPEC8_birthobject.md §3, §4). No model; UNITE's items, SPEC4's items and the harvest's banks only.

    python3 studies/reuse/scripts/build_items_birthobject.py --j4c <j4c_items.json> --out studies/reuse/inputs

The third case set. Candidates: UNITE's primary jobs (j4c_items.json, primary true: birth at T_13 or earlier, dated by UNITE's rule) whose neuron (the
pole without its sign) carries no case of SPEC4's primary set (104 neurons) or fresh set (59 neurons), as birth_items.json lists them.
Filters. SPEC4's fresh cases came from the REUSE pool (reuse_candidates.json: J and O* share no document and no marked token, |J| >= 6, |O*| >= 6,
L >= 4). The pool's 163 neurons are exactly SPEC4's primary and fresh neurons, so that rule leaves no case (BUILD_NOTES_birthobject.md). Kept here:
|J| >= 6, |O*| >= 6 and no shared marked token (SPEC8 §2 reads 6 to 12 contexts per side). Dropped: L >= 4 and the shared-document filter, which
REUSE set for its ablation (upstream layers to ablate; a document feeding both sides of an ablated pair); SPEC8 runs no ablation. Added: L <= 30, so
the pole's layer has a row in the ā pass (layers 0..n_layers-2), which sets g_l(t). Whether J and O* share a document is recorded per case.
Fields as build_items_birth.record (J and O* capped at 12 by rank) and build_items_dating (scale_tok: the pole's 50 top contexts; s_P["T_<t>"]: the
median over them of sign * the harvest's exemplar_a at T_t), set "third". Known block: build_items_dating.known_block_all (T_0..T_15), asserted equal to
dating_items.json's. SPEC8 §3's target is 150 cases on at least 80 neurons; it gives no draw rule, so every qualifying case is taken and the builder
stops if more than 150 qualify. Order: by job id, except that the first case by job id with L >= 1 and |J| + |O*| >= 20 goes first, because the job's
capture identity reads the first case's first 20 contexts and its failing input the layer below (reuse_dating.Job.identity).
Writes birthobject_items.json and manifest_birthobject_<sha12>.json into --out; prints the file's sha256 and the set's counts, births and layers
against SPEC4's primary and fresh sets.
"""
import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np

import build_items_dating as BD
import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
INPUTS = REPO / "studies/reuse/inputs"
BIRTH_ITEMS, DATING_ITEMS = INPUTS / "birth_items.json", INPUTS / "dating_items.json"
BIRTH_MANIFEST = INPUTS / "manifest_birth_31706fd1fdbe.json"
CORPUS = SI.CORPUS
BUCKET = "s3://pg-lineage-769063704696/results/reuse/birthobject/inputs"
TS = tuple(range(16))
CAP, MIN_SIDE, MAX_L = 12, 6, 30
TARGET, MIN_NEURONS = 150, 80
N_SCALE = 50
KNOWN_CTX, N_ID, ABAR_POS = 16, 20, 200        # the job's known contexts per pole, identity contexts per call, ā positions


def neuron(pole: str) -> str:
    return pole[:-1]


def dist(rows, key) -> dict:
    return dict(sorted(collections.Counter(r[key] for r in rows).items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--j4c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert SI.sha256(a.j4c) == SI.J4C_SHA256, "j4c_items.json is not the UNITE items file"
    items = json.loads(pathlib.Path(a.j4c).read_text())
    man = json.loads(BIRTH_MANIFEST.read_text())
    assert man["files"]["birth_items.json"]["sha256"] == SI.sha256(BIRTH_ITEMS), "birth_items.json is not the file manifest_birth_31706fd1fdbe names"
    bi, di = json.loads(BIRTH_ITEMS.read_text()), json.loads(DATING_ITEMS.read_text())
    assert [g.name for g in SI.GRID] == bi["sources"]["grid"] == di["sources"]["grid"], ("the local grid is not the birth items' grid", [g.name for g in SI.GRID])
    used = {neuron(j["pole"]) for j in bi["primary"]} | {neuron(j["pole"]) for j in bi["fresh"]}
    assert len({neuron(j["pole"]) for j in bi["primary"]}) == 104 and len({neuron(j["pole"]) for j in bi["fresh"]}) == 59 and len(used) == 163, "SPEC4's sets are not 104 + 59 neurons"

    grid_poles = json.loads((SI.GRID[15] / "poles/poles.json").read_text())
    for t in TS:
        assert json.loads((SI.GRID[t] / "poles/poles.json").read_text()) == grid_poles, f"the pole list at {SI.GRID[t].name} differs from T_15's"
    bank = {t: np.load(SI.GRID[t] / "poles/exemplar_a.npz")["a"] for t in TS}
    for t in TS:
        assert bank[t].shape == (len(grid_poles), N_SCALE), (t, bank[t].shape)
    g15_tok = np.load(SI.GRID[15] / "poles/positions.npz")["tok"]
    s_tok = np.load(SI.S_DIR / "positions.npz")["tok"]
    s_poles = json.loads((SI.S_DIR / "positions_poles.json").read_text())
    for p, t in items["tok"].items():
        assert t == s_tok[s_poles.index(p)].tolist(), f"{p}: items tok differs from positions.npz"
    tokens = np.load(CORPUS / "tokens.npy", mmap_mode="r")
    offsets = np.load(CORPUS / "doc_offsets.npy")
    doc = lambda t: set(np.searchsorted(offsets, t, "right").tolist())
    ids = lambda t: set(np.asarray(tokens[t]).tolist())

    # ------------------------------------------------------------------------ candidates and filters
    prim = [j for j in items["jobs"] if j["primary"]]
    assert len(prim) == 841, len(prim)
    drop = collections.Counter()
    cases = []
    new = [j for j in prim if neuron(j["pole"]) not in used]
    for j in sorted(new, key=lambda j: j["job"]):
        p = j["pole"]
        L, n, s = SI.parse(p)
        o = next(o for o in j["older"] if o["c"] == j["o_star"])
        tok50 = s_tok[s_poles.index(p)]
        tj, to = tok50[j["ranks"]], tok50[o["ranks"]]
        reasons = [r for r, bad in (("J_under_6", len(j["ranks"]) < MIN_SIDE), ("O_under_6", len(o["ranks"]) < MIN_SIDE), ("shares_marked_token", bool(ids(tj) & ids(to))),
                                    ("L_over_30", L > MAX_L)) if bad]
        for r in reasons:
            drop[r] += 1
        if reasons:
            continue
        assert p in grid_poles, (j["job"], "the pole is not in the harvest's pole list")
        gi = grid_poles.index(p)
        assert np.array_equal(g15_tok[gi], tok50), (p, "the harvest's T_15 exemplar contexts differ from the positions file's row")
        assert j["t_before"] == j["birth"] - 1 and 2 <= j["birth"] <= 13, (j["job"], j["birth"], j["t_before"])
        J, O = sorted(j["ranks"])[:CAP], sorted(o["ranks"])[:CAP]
        sign = 1.0 if s == "+" else -1.0
        cases.append({"job": j["job"], "pole": p, "c": j["c"], "layer": L, "neuron": n, "sign": s, "tercile": SI.tercile(L), "birth": j["birth"],
                      "t_before": j["t_before"], "set": "third", "flagged": j["flagged"], "o_star": j["o_star"],
                      "J_ranks": J, "J_tok": tok50[J].tolist(), "n_J_uncapped": len(j["ranks"]), "O_ranks": O, "O_tok": tok50[O].tolist(), "n_O_uncapped": len(o["ranks"]),
                      "shares_document": bool(doc(tj) & doc(to)), "scale_tok": tok50.tolist(),
                      "s_P": {f"T_{t}": float(np.median(sign * bank[t][gi].astype(np.float64))) for t in TS}})
    assert len({c["job"] for c in cases}) == len(cases), "a job id repeats"
    assert not {neuron(c["pole"]) for c in cases} & used, "a third-set case sits on a SPEC4 neuron"
    assert len(cases) <= TARGET, (len(cases), "more than 150 qualify: SPEC8 §3 gives no draw rule")
    first = next(i for i, c in enumerate(cases) if c["layer"] >= 1 and len(c["J_tok"]) + len(c["O_tok"]) >= N_ID)
    cases.insert(0, cases.pop(first))

    known = BD.known_block_all(grid_poles)
    assert known == di["known"], "the known block differs from dating_items.json's"

    # ------------------------------------------------------------------------ counts, against SPEC4's two sets
    S = np.array([[c["s_P"][f"T_{t}"] for t in TS] for c in cases])
    poles = sorted({c["pole"] for c in cases})
    n_ctx = int(sum(len(c["J_tok"]) + len(c["O_tok"]) for c in cases))
    n_known = len(known["poles"]) * KNOWN_CTX
    sets = {"third": cases, "primary": bi["primary"], "fresh": bi["fresh"]}
    counts = {"cases": len(cases), "neurons": len({neuron(c["pole"]) for c in cases}), "distinct_poles": len(poles), "target_cases": TARGET,
              "target_neurons": MIN_NEURONS, "meets_target": len(cases) >= TARGET and len({neuron(c["pole"]) for c in cases}) >= MIN_NEURONS,
              "candidates_on_new_neurons": len(new), "candidate_neurons": len({neuron(j["pole"]) for j in new}), "dropped_by_filter_overlapping": dict(drop),
              "by_tercile": [sum(c["tercile"] == t for c in cases) for t in (0, 1, 2)], "shares_document": sum(c["shares_document"] for c in cases),
              "flagged": sum(c["flagged"] for c in cases), "J_capped_counts": dist([{"n": len(c["J_tok"])} for c in cases], "n"),
              "O_capped_counts": dist([{"n": len(c["O_tok"])} for c in cases], "n"),
              "birth": {k: {f"T_{t}": v for t, v in dist(rs, "birth").items()} for k, rs in sets.items()},
              "layer": {k: dist(rs, "layer") for k, rs in sets.items()},
              "tercile": {k: [sum(r["tercile"] == t for r in rs) for t in (0, 1, 2)] for k, rs in sets.items()},
              "neurons_by_set": {k: len({neuron(r["pole"]) for r in rs}) for k, rs in sets.items()},
              "cases_by_set": {k: len(rs) for k, rs in sets.items()},
              "checkpoints": len(TS), "known_checkpoints": sorted(known["a_bank"], key=lambda x: int(x[2:])),
              "scales_nonpositive_by_t": {f"T_{t}": int((S[:, k] <= 0).sum()) for k, t in enumerate(TS)},
              "scales_nonpositive_T15": int((S[:, -1] <= 0).sum()),
              "captures_per_load": {"dating_stage": n_ctx + n_known + 2 * N_ID, "dating_stage_T15_extra": len(poles) * N_SCALE + ABAR_POS,
                                    "scale_stage_abar": len(poles) * N_SCALE + n_known + 2 * N_ID + ABAR_POS,
                                    "total_per_load": n_ctx + len(poles) * N_SCALE + 2 * (n_known + 2 * N_ID) + ABAR_POS,
                                    "note": "known 3 x 16 and identity 2 x 20 in each stage; ā 200 positions in the scale stage; the T_15 dating stage adds its own scale "
                                            "capture, ā and the 1M-token pass (2,000 windows of 512 tokens)"}}

    # ------------------------------------------------------------------------ the file and the manifest
    rel = lambda p: str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p.relative_to(SI.HOME))
    files = {"birth_items.json": BIRTH_ITEMS, "dating_items.json": DATING_ITEMS, "positions.npz": SI.S_DIR / "positions.npz",
             "positions_poles.json": SI.S_DIR / "positions_poles.json", "poles.json": SI.GRID[15] / "poles/poles.json",
             "positions_T15.npz": SI.GRID[15] / "poles/positions.npz", "doc_offsets.npy": CORPUS / "doc_offsets.npy",
             **{f"exemplar_a_T{t}.npz": SI.GRID[t] / "poles/exemplar_a.npz" for t in TS}}
    sources = {k: {"path": rel(p), "sha256": SI.sha256(p)} for k, p in files.items()}
    sources.update(j4c_items={"path": str(pathlib.Path(a.j4c).resolve()), "sha256": SI.J4C_SHA256}, grid=bi["sources"]["grid"],
                   birth_manifest={"path": rel(BIRTH_MANIFEST), "sha12": man["sha12"]})
    rule = ("UNITE primary jobs whose neuron carries no case of SPEC4's primary or fresh set; |J| >= 6, |O*| >= 6, no shared marked token, L <= 30; "
            "the REUSE pool's L >= 4 and shared-document filters dropped (ablation-only); sorted by job id, the first case with L >= 1 and |J| + |O*| >= 20 moved "
            "first (the job's capture identity); J and O* capped at 12 by rank; every qualifying case")
    scale_rule = ("s_P(t) = median over the pole's 50 top contexts (positions.npz row) of sign * exemplar_a[t] (the harvest's a = silu(g) u at T_t on the T_15 "
                  "exemplar contexts), as build_items_dating")
    obj = {"cases": cases, "known": known, "sources": sources, "counts": counts, "case_rule": rule, "scale_rule": scale_rule, "grid_ts": list(TS)}
    body = json.dumps(obj, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    h = hashlib.sha256()
    h.update(b"birthobject_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "birthobject_items.json").write_bytes(body)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_items_birthobject.py", "s3": f"{BUCKET}/birthobject_items.json",
                "files": {"birthobject_items.json": {"sha256": sha, "bytes": len(body)}}, "counts": counts, "sources": sources, "case_rule": rule,
                "scale_rule": scale_rule, "job_ids": [c["job"] for c in cases]}
    (out / f"manifest_birthobject_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    print("first case (the capture identity's):", cases[0]["job"], "layer", cases[0]["layer"], "contexts", len(cases[0]["J_tok"]) + len(cases[0]["O_tok"]))
    for k in ("cases", "neurons", "distinct_poles", "meets_target", "candidates_on_new_neurons", "candidate_neurons", "dropped_by_filter_overlapping",
              "shares_document", "flagged", "J_capped_counts", "O_capped_counts", "scales_nonpositive_T15", "captures_per_load"):
        print(f"{k}: {counts[k]}")
    print("set     | cases | neurons | terciles | births")
    for k in sets:
        print(f"{k:7s} | {counts['cases_by_set'][k]:5d} | {counts['neurons_by_set'][k]:7d} | {counts['tercile'][k]} | {counts['birth'][k]}")
    for k in sets:
        print(f"layers {k}: {counts['layer'][k]}")
    if not counts["meets_target"]:
        print(f"TARGET_NOT_MET: the harvest supplies {counts['cases']} cases on {counts['neurons']} neurons under this rule (target {TARGET} on {MIN_NEURONS})")
    print("sha256", sha)
    print("BIRTHOBJECT_ITEMS_OK", sha12, f"cases {counts['cases']} on {counts['neurons']} neurons, {counts['distinct_poles']} poles")


if __name__ == "__main__":
    main()
