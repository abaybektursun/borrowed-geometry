"""READ of the MECHANICS screen, run 1: the samples opened (SPEC §3 samples gate; the coordinator's three questions). Own code, offline, numpy
only, read-only; writes check_samples.json beside this file.

    python3 -I studies/mechanics/results/screen/1/read/check_samples.py [--npz DIR] [--harvest DIR]
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parent
NPZ_DEFAULT = "/Users/abaybektursun/projects/interp_research-clean-neurons/studies/mechanics/results/screen/1"
HARVEST_DEFAULT = "/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814"
HALF = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=NPZ_DEFAULT)
    ap.add_argument("--harvest", default=HARVEST_DEFAULT)
    a = ap.parse_args()
    S = dict(np.load(pathlib.Path(a.npz) / "signatures.npz"))
    FG = dict(np.load(pathlib.Path(a.npz) / "flagged.npz"))
    HARV = pathlib.Path(a.harvest)
    rows = [json.loads(x) for x in (BANK / "samples" / "mechanics.jsonl").read_text().splitlines()]
    out = {"kinds": {k: sum(r["kind"] == k for r in rows) for k in ("sequence", "natural", "pole")}}

    # ---------------------------------------------------------- sequences
    seq = []
    narrow = set(FG["narrow_ids"].tolist())
    for r in rows:
        if r["kind"] not in ("sequence", "natural"):
            continue
        ids = np.array(r["ids"])
        e = {"set": r["set"], "index": r["index"], "len": int(ids.size), "pass2_equals_pass1": bool(np.array_equal(ids[:HALF], ids[HALF:])),
             "n_positions_equal_between_halves": int((ids[:HALF] == ids[HALF:]).sum()), "bos_inside": bool((ids == 100257).any()),
             "max_id": int(ids.max()), "n_distinct": int(np.unique(ids).size)}
        if r["set"] == "narrow":
            e["all_ids_in_narrow_subset"] = bool(set(ids.tolist()) <= narrow)
        pos = r["positions"]
        e["tokens_at_pass1_equal_pass2"] = r["tokens_at"][:4] == r["tokens_at"][4:] if pos[4:] == [p + HALF for p in pos[:4]] else None
        nb = []
        for n in r["neurons"]:
            L, k = n["layer"], n["neuron"]
            nb.append({"name": n["name"], "s_equal_bank": bool(np.float32(n["s"]) == S["s"][L, k]),
                       "a_over_s_consistent": float(np.max(np.abs(np.array(n["a"]) / n["s"] - np.array(n["a_over_s"])))),
                       "E_equal_bank": bool(np.float32(n["E"]) == S["E"][L, k]), "a": [round(x, 4) for x in n["a"]]})
        e["neurons"] = nb
        seq.append(e)
    out["sequence_rows"] = seq
    rep = [e for e in seq if e["set"] == "rep"]
    out["sequence_summary"] = {"n_rep": len(rep), "rep_all_pass2_equal_pass1": all(e["pass2_equals_pass1"] for e in rep),
                               "non_rep_any_pass2_equal_pass1": any(e["pass2_equals_pass1"] for e in seq if e["set"] != "rep"),
                               "non_rep_max_positions_equal": max(e["n_positions_equal_between_halves"] for e in seq if e["set"] != "rep"),
                               "A_row0_differs_B_row0": [e for e in seq if e["set"] == "A"][0]["n_distinct"] > 0 and
                               rows[[i for i, r in enumerate(rows) if r.get("set") == "A"][0]]["ids"] != rows[[i for i, r in enumerate(rows) if r.get("set") == "B"][0]]["ids"]}

    # ---------------------------------------------------------- poles
    pol = []
    for r in rows:
        if r["kind"] != "pole":
            continue
        ctx = [json.loads(x) for x in (BANK / "contexts" / f"{r['pole']}.jsonl").read_text().splitlines()[:len(r["contexts"])]]
        L = int(r["pole"][1:3])
        k = int(r["pole"][4:-1])
        same = all(all(c[f] == d[f] for f in ("rank", "before", "token", "after", "a", "repeat")) for c, d in zip(r["contexts"], ctx))
        sig = {f: bool(np.float32(r[f]) == S[f][L, k]) for f in ("E", "E_early", "E_abl", "P", "T", "U", "F", "R")}
        pol.append({"pole": r["pole"], "families": r["families"], "n_contexts": len(r["contexts"]), "contexts_equal_jsonl": same, "signatures_equal_bank": sig,
                    "repeat": [c["repeat"] for c in r["contexts"]], "E": r["E"], "E_abl": r["E_abl"],
                    "first_context": (r["contexts"][0]["before"][-80:] + "[[" + r["contexts"][0]["token"] + "]]" + r["contexts"][0]["after"][:40])})
    out["pole_rows"] = pol

    # ---------------------------------------------------------- known activation
    K = json.loads((BANK / "samples" / "known_activation.json").read_text())
    ka = []
    for pole, cs in K.items():
        L, k, g = int(pole[1:3]), int(pole[4:-1]), "+-".index(pole[-1])
        with np.load(HARV / "topk" / f"layer_{L:02d}.npz") as t:
            tk, ak = t["tok"][k, g], t["a"][k, g]
        for c in cs:
            ka.append({"pole": pole, "rank": c["rank"], "tok_equal_harvest": int(tk[c["rank"]]) == c["tok"],
                       "a_bank_equal_harvest": bool(np.float32(c["a_bank"]) == ak[c["rank"]]), "a_job": c["a_job"], "a_bank": c["a_bank"],
                       "rel_diff": abs(c["a_job"] - c["a_bank"]) / abs(c["a_bank"])})
    out["known_activation"] = ka
    out["known_activation_max_rel_diff"] = max(x["rel_diff"] for x in ka)
    (HERE / "check_samples.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("sequence_rows",)}, indent=1))
    for e in seq:
        print(e["set"], e["index"], "pass2==pass1", e["pass2_equals_pass1"], "equal positions", e["n_positions_equal_between_halves"], "tokens_at p1==p2",
              e["tokens_at_pass1_equal_pass2"], "narrow subset", e.get("all_ids_in_narrow_subset"), "bos", e["bos_inside"],
              [(n["name"], n["s_equal_bank"], n["E_equal_bank"], round(n["a_over_s_consistent"], 9)) for n in e["neurons"]][:5])
    print("top_E a on rep rows (positions 5,40,80,120 | 133,168,208,248):", [e["neurons"][0]["a"] for e in rep])


if __name__ == "__main__":
    main()
