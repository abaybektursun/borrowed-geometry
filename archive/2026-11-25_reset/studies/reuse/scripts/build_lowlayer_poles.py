"""Poles of SPEC12 LOWLAYER, the harvest stage (studies/reuse/SPEC12_lowlayer.md §2, §4). No model; the ALREADY-CLEAN banks only.

    python3 studies/reuse/scripts/build_lowlayer_poles.py --out studies/reuse/inputs

The draw. One generator, numpy default_rng(12); for each layer 0, 1, 2, 3 in that order one rng.permutation(11008) of the layer's neurons; the
layer's 16 new neurons are the first 16 in that order that are (a) not among the 40 neurons the ALREADY-CLEAN draw placed in layers 0-3 (37 of S,
3 of S_gate: bank/w3/o7/draw/S.json and S_gate.json, the poles draw-s wrote from the split recorded in bank/w1/o7_split/split.json) and (b) not RARE.
RARE is the harvest's W1 rule as neurons_verdict.is_rare applies it (neurons_verdict.py L267-269, RARE_DENSITY = 50 at L54): a pole is RARE when
max_abs = 0 or density < 50, read from the grid's T_15 stats/layer_<L>.npz; a neuron is excluded when either of its poles is RARE, so all 128 new
poles are non-RARE. Each layer consumes exactly one permutation, so a layer's draw does not depend on another layer's exclusions.
Per new pole: the 50 T_15 top positions (topk/layer_<L>.npz tok[n, sign], rank order) with a, g, u, the T_15 q999, max_abs and density, and the
corpus document id of every position (doc_offsets.npy, searchsorted right - 1).
Known poles: the first two poles of each layer 0-3 in the grid's poles.json order (8), with their positions (poles/positions.npz, asserted equal to
topk) and their banked exemplar_a at all 16 loads; for those with a SPEC8 third-set case, the case's banked dating capture at every load
(studies/reuse/results/birthobject/1/t<nn>/dating/<pole>__c<c>.npz: side, tok, aP), which reuse_lowlayer's second known number reads.
Order of `poles`: layer, then draw order, + pole before - pole. The job's capture identity reads poles[0], a layer-0 pole, and its failing input
the layer above.
Writes lowlayer_poles.json and manifest_lowlayer_<sha12>.json into --out; prints the counts per layer and the exclusions, and the file's sha256.
"""
import argparse
import hashlib
import json
import pathlib

import numpy as np

import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
EX_BANK = SI.EX / "bank"
DRAW_DIR = EX_BANK / "w3/o7/draw"
SPLIT = EX_BANK / "w1/o7_split/split.json"
VERDICT_PY = SI.EX / "infra/pg/neurons_verdict.py"
HARVEST_PY = SI.HV / "infra/pg/neurons_harvest.py"
SPEC8_RUN = REPO / "studies/reuse/results/birthobject/1"
BUCKET = "s3://pg-lineage-769063704696/results/reuse/lowlayer/inputs"
LAYERS = (0, 1, 2, 3)
PER_LAYER, WIDTH, SEED, K = 16, 11008, 12, 50
N_KNOWN_PER_LAYER = 2
RARE_DENSITY = 50          # neurons_verdict.py L54
HARVEST_WINDOW = 2048
TS = tuple(range(16))
STEPS = (0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814)
RARE_RULE = ("neurons_verdict.is_rare (neurons_verdict.py L267-269): a pole is RARE when max_abs == 0 or density < RARE_DENSITY = 50 (L54), "
             "density = tokens in the log10|a| bin holding 0.01 max_abs and above (neurons_harvest.finalize_layer); read from the grid's T_15 "
             "stats/layer_<L>.npz; a neuron is excluded when either of its poles is RARE")
DRAW_RULE = ("one numpy default_rng(12); layers 0, 1, 2, 3 in order, one rng.permutation(11008) per layer; the first 16 neurons in that order that are "
             "neither among the 40 ALREADY-CLEAN neurons of layers 0-3 (37 S + 3 S_gate) nor RARE; both poles of each")


def parse(p):
    L, n, s = SI.parse(p)
    return L, n, "+-".index(s)


def pole_id(L, n, s):
    return f"L{L:02d}N{n}{'+-'[s]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = SI.GRID
    assert [g.name for g in grid] == [f"t{t:02d}_step{s}" for t, s in zip(TS, STEPS)], [g.name for g in grid]
    for g, s in zip(grid, STEPS):
        assert json.loads((g / "manifest.json").read_text())["branch"] == f"stage1-step{s}", g
    t15 = grid[15]
    read = {}                                                     # every bank file read -> sha256

    def load(p):
        read[str(p)] = SI.sha256(p)
        return np.load(p) if p.suffix in (".npz", ".npy") else json.loads(p.read_text())

    # ------------------------------------------------------------------------ the 40 neurons already drawn in layers 0-3
    S, S_gate = load(DRAW_DIR / "S.json"), load(DRAW_DIR / "S_gate.json")
    split, draw = load(SPLIT), load(DRAW_DIR / "draw.json")
    assert draw["counts"]["S"] == len(S) == 600 and draw["counts"]["S_gate"] == len(S_gate) == 40, draw["counts"]
    drawn = {L: {"S": sorted({parse(p)[1] for p in S if parse(p)[0] == L}), "S_gate": sorted({parse(p)[1] for p in S_gate if parse(p)[0] == L})}
             for L in LAYERS}
    n_S, n_G = sum(len(d["S"]) for d in drawn.values()), sum(len(d["S_gate"]) for d in drawn.values())
    assert (n_S, n_G) == (37, 3), (n_S, n_G)
    grid_poles = load(t15 / "poles/poles.json")
    low = [p for p in grid_poles if parse(p)[0] in LAYERS]
    assert {(parse(p)[0], parse(p)[1]) for p in low} == {(L, n) for L in LAYERS for k in ("S", "S_gate") for n in drawn[L][k]}, \
        "the grid's layer 0-3 poles are not the 40 drawn neurons"

    # ------------------------------------------------------------------------ the draw
    topk = {L: load(t15 / f"topk/layer_{L:02d}.npz") for L in LAYERS}
    stats = {L: load(t15 / f"stats/layer_{L:02d}.npz") for L in LAYERS}
    tokens_dir = SI.CORPUS
    offsets = load(tokens_dir / "doc_offsets.npy")
    n_windowed = json.loads((t15 / "manifest.json").read_text())["n_tokens_windowed"]
    rng = np.random.default_rng(SEED)
    chosen, excl, rare_all = {}, {}, {}
    for L in LAYERS:
        st = stats[L]
        rare = (st["max_abs"] == 0) | (st["density"] < RARE_DENSITY)            # [11008, 2], is_rare per pole
        assert rare.shape == (WIDTH, 2), rare.shape
        rare_all[L] = sorted(int(n) for n in np.flatnonzero(rare.any(1)))
        before = set(drawn[L]["S"]) | set(drawn[L]["S_gate"])
        order = rng.permutation(WIDTH)
        pick, skip_drawn, skip_rare = [], [], []
        for n in order.tolist():
            if len(pick) == PER_LAYER:
                break
            if n in before:
                skip_drawn.append(n)
            elif rare[n].any():
                skip_rare.append({"neuron": n, "density": [int(x) for x in st["density"][n]], "max_abs": [float(x) for x in st["max_abs"][n]]})
            else:
                pick.append(n)
        assert len(pick) == PER_LAYER, (L, len(pick))
        chosen[L] = pick
        excl[L] = {"skipped_in_order_as_drawn": skip_drawn, "skipped_in_order_as_rare": skip_rare, "n_permutation_entries_read": len(pick) + len(skip_drawn) + len(skip_rare)}

    def positions(L, n, s):
        tok = topk[L]["tok"][n, s].astype(np.int64)
        assert tok.shape == (K,) and (tok >= 0).all(), (L, n, s, "a top-50 slot is empty")
        assert (tok % HARVEST_WINDOW != 0).all() and (tok < n_windowed).all(), (L, n, s, "a position at window position 0 or past the windowed tokens")
        doc = (np.searchsorted(offsets, tok, side="right") - 1).astype(np.int64)
        assert ((offsets[doc] <= tok) & (tok < offsets[doc + 1])).all()
        return tok, doc

    poles = []
    for L in LAYERS:
        for n in chosen[L]:
            for s in (0, 1):
                tok, doc = positions(L, n, s)
                st = stats[L]
                vals = {k: topk[L][k][n, s].astype(np.float64) for k in ("a", "g", "u")}
                assert all(np.isfinite(v).all() for v in vals.values())
                sign = 1.0 if s == 0 else -1.0
                assert (sign * vals["a"] > 0).all() and (np.diff(sign * vals["a"]) <= 0).all(), (L, n, s, "topk.a not in rank order of the pole's sign")
                poles.append({"pole": pole_id(L, n, s), "layer": L, "neuron": n, "sign": "+-"[s], "tok": tok.tolist(), "doc": doc.tolist(),
                              "a": vals["a"].tolist(), "g": vals["g"].tolist(), "u": vals["u"].tolist(), "q999_T15": float(st["q999"][n, s]),
                              "max_abs_T15": float(st["max_abs"][n, s]), "density_T15": int(st["density"][n, s]),
                              "n_docs": int(len(set(doc.tolist())))})

    # ------------------------------------------------------------------------ the 8 known poles
    known_ids = [p for L in LAYERS for p in [q for q in grid_poles if parse(q)[0] == L][:N_KNOWN_PER_LAYER]]
    row = {p: i for i, p in enumerate(grid_poles)}
    pos15 = load(t15 / "poles/positions.npz")["tok"]
    ex = {t: load(grid[t] / "poles/exemplar_a.npz")["a"] for t in TS}
    known = []
    for p in known_ids:
        L, n, s = parse(p)
        tok, doc = positions(L, n, s)
        assert np.array_equal(pos15[row[p]], tok), (p, "positions.npz differs from topk")
        assert np.array_equal(ex[15][row[p]], topk[L]["a"][n, s]), (p, "T_15 exemplar_a differs from topk.a")
        bank = {f"T_{t}": ex[t][row[p]].astype(np.float64).tolist() for t in TS}
        assert all(np.isfinite(v).all() for v in bank.values()), p
        cases = []
        for c in sorted({int(f.name.split("__c")[1][:-4]) for f in (SPEC8_RUN / "t15/dating").glob(f"{p}__c*.npz")}):
            per_t = {}
            for t in TS:
                z = load(SPEC8_RUN / f"t{t:02d}/dating/{p}__c{c}.npz")
                assert str(z["pole"]) == p and str(z["t"]) == f"T_{t}", (p, c, t)
                per_t[f"T_{t}"] = {"side": z["side"].tolist(), "tok": z["tok"].tolist(), "aP": z["aP"].astype(np.float64).tolist()}
            first = per_t["T_15"]
            assert all(v["tok"] == first["tok"] and v["side"] == first["side"] for v in per_t.values()), (p, c, "contexts differ between loads")
            cases.append({"c": c, "side": first["side"], "tok": first["tok"], "aP": {t: v["aP"] for t, v in per_t.items()},
                          "sha256": {t: read[str(SPEC8_RUN / f"t{int(t[2:]):02d}/dating/{p}__c{c}.npz")] for t in per_t}})
        known.append({"pole": p, "layer": L, "neuron": n, "sign": "+-"[s], "tok": tok.tolist(), "doc": doc.tolist(), "a_bank": bank, "spec8_cases": cases})
    new_neurons = {(q["layer"], q["neuron"]) for q in poles}
    assert not new_neurons & {(k["layer"], k["neuron"]) for k in known}
    assert len(poles) == 2 * PER_LAYER * len(LAYERS) == 128 and len(known) == 8 and len({q["pole"] for q in poles + known}) == 136

    # ------------------------------------------------------------------------ corpus and code records
    man = json.loads((t15 / "manifest.json").read_text())
    tokens_sha = SI.sha256(tokens_dir / "tokens.npy")
    assert tokens_sha == man["tokens_sha256"], "tokens.npy is not the corpus the grid scored"
    read[str(tokens_dir / "tokens.npy")] = tokens_sha
    for g in grid:
        read[str(g / "manifest.json")] = SI.sha256(g / "manifest.json")
    code = {str(VERDICT_PY): SI.sha256(VERDICT_PY), str(HARVEST_PY): SI.sha256(HARVEST_PY)}
    rel = lambda p: str(pathlib.Path(p).relative_to(REPO)) if pathlib.Path(p).is_relative_to(REPO) else str(pathlib.Path(p).relative_to(SI.HOME))
    counts = {"new_poles": len(poles), "new_neurons": len(new_neurons), "known_poles": len(known), "poles_total": len(poles) + len(known),
              "per_layer": {str(L): len(chosen[L]) for L in LAYERS},
              "excluded_drawn_in_order": {str(L): len(excl[L]["skipped_in_order_as_drawn"]) for L in LAYERS},
              "excluded_rare_in_order": {str(L): len(excl[L]["skipped_in_order_as_rare"]) for L in LAYERS},
              "rare_neurons_in_layer": {str(L): len(rare_all[L]) for L in LAYERS},
              "known_with_spec8_case": {k["pole"]: [c["c"] for c in k["spec8_cases"]] for k in known if k["spec8_cases"]},
              "positions_total": K * (len(poles) + len(known)),
              "distinct_windows": int(len({t // HARVEST_WINDOW for q in poles + known for t in q["tok"]})),
              "median_docs_per_pole": float(np.median([q["n_docs"] for q in poles]))}
    obj = {"spec": "studies/reuse/SPEC12_lowlayer.md §2, §4", "script": "studies/reuse/scripts/build_lowlayer_poles.py",
           "draw": {"seed": SEED, "rule": DRAW_RULE, "rare_rule": RARE_RULE, "rare_code": {"file": rel(VERDICT_PY), "lines": "L54 RARE_DENSITY = 50; L267-269 is_rare",
                                                                                        "sha256": code[str(VERDICT_PY)]},
                    "rare_stats": rel(t15 / "stats"), "chosen": {str(L): chosen[L] for L in LAYERS}, "exclusions": {str(L): excl[L] for L in LAYERS},
                    "rare_neurons_in_layer": {str(L): rare_all[L] for L in LAYERS},
                    "already_drawn": {str(L): drawn[L] for L in LAYERS}, "already_drawn_sources": {"S": rel(DRAW_DIR / "S.json"), "S_gate": rel(DRAW_DIR / "S_gate.json"),
                                                                                               "split": rel(SPLIT), "draw": rel(DRAW_DIR / "draw.json"),
                                                                                               "split_rule": split["rule"], "draw_rule": draw["rule"]}},
           "forward_condition": {"harvest": rel(HARVEST_PY), "harvest_sha256": code[str(HARVEST_PY)], "window": HARVEST_WINDOW, "bos_first": True, "dtype": "bfloat16",
                                 "a": "act(g) * u in fp32 from the bf16 outputs of mlp.gate_proj and mlp.up_proj (neurons_harvest.run on_layer)",
                                 "excluded": "window position 0 (the topk never holds it; asserted)"},
           "known_rule": f"the first {N_KNOWN_PER_LAYER} poles of each layer 0-3 in the grid's poles.json order",
           "corpus": {"tokens_sha256": tokens_sha, "doc_offsets_sha256": read[str(tokens_dir / "doc_offsets.npy")], "n_tokens_windowed": n_windowed,
                      "s3": "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus"},
           "grid": {f"T_{t}": g.name for t, g in zip(TS, grid)}, "upto_layer": max(LAYERS), "poles": poles, "known": known, "counts": counts,
           "sources": {rel(p): s for p, s in sorted(read.items())}}
    body = json.dumps(obj, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    h = hashlib.sha256()
    h.update(b"lowlayer_poles.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lowlayer_poles.json").write_bytes(body)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_lowlayer_poles.py", "s3": f"{BUCKET}/lowlayer_poles.json",
                "files": {"lowlayer_poles.json": {"sha256": sha, "bytes": len(body)}}, "counts": counts, "draw_rule": DRAW_RULE, "rare_rule": RARE_RULE,
                "sources": obj["sources"], "code": {rel(p): s for p, s in code.items()}, "poles": [q["pole"] for q in poles], "known": known_ids}
    (out / f"manifest_lowlayer_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    for L in LAYERS:
        print(f"layer {L}: chosen {chosen[L]}")
        print(f"  skipped as already drawn (in permutation order): {excl[L]['skipped_in_order_as_drawn']}")
        print(f"  skipped as RARE (in permutation order): {[(x['neuron'], x['density']) for x in excl[L]['skipped_in_order_as_rare']]}")
        print(f"  RARE neurons in the layer: {len(rare_all[L])}; already drawn: {len(drawn[L]['S'])} S + {len(drawn[L]['S_gate'])} S_gate")
    print("known poles:", known_ids, "with a SPEC8 case:", counts["known_with_spec8_case"])
    for k in ("new_poles", "new_neurons", "known_poles", "poles_total", "positions_total", "distinct_windows", "median_docs_per_pole"):
        print(f"{k}: {counts[k]}")
    print("sha256", sha)
    print("LOWLAYER_POLES_OK", sha12)


if __name__ == "__main__":
    main()
