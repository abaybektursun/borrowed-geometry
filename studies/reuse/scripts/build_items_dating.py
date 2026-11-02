"""Items of SPEC5 DATING (studies/reuse/SPEC5_dating.md §2, §4). No model; SPEC4's items and the UNITE harvest's banks only.

    python3 studies/reuse/scripts/build_items_dating.py --out studies/reuse/inputs

Cases: the 243 cases of birth_items.json (150 primary, 93 fresh) with J and O* as banked there (at most 12 contexts each, by rank).
Scale: for each case, s_P(t) at every grid checkpoint t = 0..15 (s_P["T_<t>"]) is the median over P's 50 top contexts of a_P = sign * a, where a is the harvest's
exemplar activation, np.load(GRID[t] / "poles/exemplar_a.npz")["a"], row of P in GRID[15] / "poles/poles.json" (a raw silu(g) u, so the sign of the
pole is applied here). The 50 contexts are S_DIR / "positions.npz"["tok"], row of P in positions_poles.json; they are asserted equal to the harvest's
own T_15 exemplar contexts and to the rows J and O* index (J_tok = tok50[J_ranks], O_tok = tok50[O_ranks]).
Known block: sniper_items.known_block at T_1..T_15 (failing input the previous checkpoint's bank) and T_0 added here with T_1's bank as its failing
input (SPEC5 §2); known_block itself asserts min(ts) >= 1 and is left byte-identical.
Writes dating_items.json and manifest_dating_<sha12>.json into --out. Prints DATING_ITEMS_OK with the counts.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np

import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
INPUTS = REPO / "studies/reuse/inputs"
BIRTH_ITEMS = INPUTS / "birth_items.json"
BIRTH_MANIFEST = INPUTS / "manifest_birth_31706fd1fdbe.json"
BUCKET = "s3://pg-lineage-769063704696/results/reuse/dating/inputs"
TS = tuple(range(16))
N_SCALE = 50
CAP = 12
EXPECT = {"cases": 243, "primary": 150, "fresh": 93}


def known_block_all(grid_poles: list) -> dict:
    """The known block at T_0..T_15: sniper_items.known_block at T_1..T_15, and T_0 with T_1's bank as the failing input."""
    k = SI.known_block(grid_poles, ts=TS[1:])
    idx = [grid_poles.index(p) for p in SI.KNOWN_POLES]
    a0, a1 = (np.load(SI.GRID[t] / "poles/exemplar_a.npz")["a"][idx] for t in (0, 1))
    assert k["a_bank"]["T_1"] == a1.tolist(), "T_1's bank differs between known_block and the grid"
    k["a_bank"] = {"T_0": a0.tolist(), **k["a_bank"]}
    k["a_wrong"] = {"T_0": a1.tolist(), **k["a_wrong"]}
    k["wrong_rule"] = "the previous grid checkpoint's exemplar_a; at T_0 the next one's (T_1)"
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads(BIRTH_MANIFEST.read_text())
    assert man["files"]["birth_items.json"]["sha256"] == SI.sha256(BIRTH_ITEMS), "birth_items.json is not the file manifest_birth_31706fd1fdbe names"
    bi = json.loads(BIRTH_ITEMS.read_text())
    assert [g.name for g in SI.GRID] == bi["sources"]["grid"], ("the local grid is not the birth items' grid", [g.name for g in SI.GRID])
    grid_poles = json.loads((SI.GRID[15] / "poles/poles.json").read_text())
    for t in TS:
        assert json.loads((SI.GRID[t] / "poles/poles.json").read_text()) == grid_poles, f"the pole list at {SI.GRID[t].name} differs from T_15's"
    bank = {t: np.load(SI.GRID[t] / "poles/exemplar_a.npz")["a"] for t in TS}
    for t in TS:
        assert bank[t].shape == (len(grid_poles), N_SCALE), (t, bank[t].shape)
    g15_tok = np.load(SI.GRID[15] / "poles/positions.npz")["tok"]
    s_tok = np.load(SI.S_DIR / "positions.npz")["tok"]
    s_poles = json.loads((SI.S_DIR / "positions_poles.json").read_text())

    cases = []
    for tag in ("primary", "fresh"):
        for j in bi[tag]:
            p = j["pole"]
            assert p in grid_poles and p in s_poles, (j["job"], "the pole is not in both the harvest's pole list and the positions file")
            gi, si = grid_poles.index(p), s_poles.index(p)
            tok50 = s_tok[si]
            assert np.array_equal(g15_tok[gi], tok50), (p, "the harvest's T_15 exemplar contexts differ from the positions file's row")
            assert len(j["J_tok"]) <= CAP and len(j["O_tok"]) <= CAP, (j["job"], len(j["J_tok"]), len(j["O_tok"]))
            assert tok50[j["J_ranks"]].tolist() == j["J_tok"] and tok50[j["O_ranks"]].tolist() == j["O_tok"], (j["job"], "J or O* is not the ranks' rows of the 50")
            sign = 1.0 if p.endswith("+") else -1.0
            cases.append({"job": j["job"], "pole": p, "c": j["c"], "layer": j["layer"], "neuron": j["neuron"], "sign": j["sign"], "tercile": j["tercile"],
                          "birth": j["birth"], "t_before": j["t_before"], "set": tag, "J_ranks": j["J_ranks"], "J_tok": j["J_tok"],
                          "O_ranks": j["O_ranks"], "O_tok": j["O_tok"], "scale_tok": tok50.tolist(),
                          "s_P": {f"T_{t}": float(np.median(sign * bank[t][gi].astype(np.float64))) for t in TS}})
    assert len({c["job"] for c in cases}) == len(cases), "a job id repeats"
    known = known_block_all(grid_poles)
    for t, v in bi["known"]["a_bank"].items():
        assert known["a_bank"][t] == v and known["a_wrong"][t] == bi["known"]["a_wrong"][t], (t, "the known block differs from the birth items'")
    assert known["tok"] == bi["known"]["tok"], "the known block's contexts differ from the birth items'"

    S = np.array([[c["s_P"][f"T_{t}"] for t in TS] for c in cases])
    poles = sorted({c["pole"] for c in cases})
    counts = {"cases": len(cases), "primary": sum(c["set"] == "primary" for c in cases), "fresh": sum(c["set"] == "fresh" for c in cases),
              "distinct_poles": len(poles), "checkpoints": len(TS), "known_checkpoints": sorted(known["a_bank"], key=lambda x: int(x[2:])),
              "scale_contexts_per_pole": N_SCALE, "scale_captures_T15": len(poles) * N_SCALE,
              "captures_per_load": int(sum(len(c["J_tok"]) + len(c["O_tok"]) for c in cases)),
              "scales_nonpositive": int((S <= 0).sum()), "scales_nonpositive_by_t": {f"T_{t}": int((S[:, t] <= 0).sum()) for t in TS},
              "cases_with_a_nonpositive_scale": int((S <= 0).any(1).sum()), "scale_median_by_t": {f"T_{t}": float(np.median(S[:, t])) for t in TS}}
    for k, want in EXPECT.items():
        assert counts[k] == want, (k, counts[k], want)

    files = {"birth_items.json": BIRTH_ITEMS, "positions.npz": SI.S_DIR / "positions.npz", "positions_poles.json": SI.S_DIR / "positions_poles.json",
             "poles.json": SI.GRID[15] / "poles/poles.json", "positions_T15.npz": SI.GRID[15] / "poles/positions.npz",
             **{f"exemplar_a_T{t}.npz": SI.GRID[t] / "poles/exemplar_a.npz" for t in TS}}
    rel = lambda p: str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p.relative_to(SI.HOME))
    sources = {k: {"path": rel(p), "sha256": SI.sha256(p)} for k, p in files.items()}
    sources["grid"] = bi["sources"]["grid"]
    sources["birth_manifest"] = {"path": rel(BIRTH_MANIFEST), "sha12": man["sha12"]}
    rule = ("s_P(t) = median over the pole's 50 top contexts (positions.npz row) of sign * exemplar_a[t] (the harvest's a = silu(g) u at T_t on the T_15 "
            "exemplar contexts); J and O* as birth_items.json banks them")
    obj = {"cases": cases, "known": known, "sources": sources, "counts": counts, "scale_rule": rule, "grid_ts": list(TS)}
    body = json.dumps(obj, sort_keys=True).encode()
    h = hashlib.sha256()
    h.update(b"dating_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dating_items.json").write_bytes(body)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_items_dating.py", "s3": f"{BUCKET}/dating_items.json",
                "files": {"dating_items.json": {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}}, "counts": counts, "sources": sources,
                "scale_rule": rule, "job_ids": [c["job"] for c in cases]}
    (out / f"manifest_dating_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    for k, v in counts.items():
        print(f"{k}: {v}")
    pos = "all positive" if counts["scales_nonpositive"] == 0 else f"{counts['scales_nonpositive']} non-positive of {S.size}"
    print("DATING_ITEMS_OK", sha12, f"cases {counts['cases']} ({counts['primary']} primary, {counts['fresh']} fresh); checkpoints {counts['checkpoints']}; scales {pos}")


if __name__ == "__main__":
    main()
