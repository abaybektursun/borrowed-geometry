"""Reader 1: two E3 sample poles against the grid bank's T_15 topk, the job's npz and the items; and the driver clusters against C and K.
Writes recount_e3_samples.json beside this script.  <harvest venv python> recount_e3_samples.py"""
import json
import pathlib
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
GRID = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814/topk")
BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e3/1/t15/e3")
items = {p["pole"]: p for p in json.loads((HERE.parents[2] / "inputs/e3_items.json").read_text())["poles"]}
samples = {json.loads(x)["pole"]: json.loads(x) for x in (HERE.parent / "samples/e3.jsonl").read_text().split("\n") if x.strip()}
out = {}
for pole in ("L02N10963-", "L03N6696+"):
    p, s = items[pole], samples[pole]
    t = np.load(GRID / f"layer_{p['layer']:02d}.npz")
    si = 0 if p["sign"] == "+" else 1
    gt, ga = t["tok"][p["neuron"], si], t["a"][p["neuron"], si]
    it = np.array([c["tok"] for c in p["contexts"]])
    z = np.load(BANK / f"{pole}.npz")
    st = np.array([c["tok"] for c in s["contexts"]])
    names = {int(k): v for k, v in s["C"]["names"].items()}
    clusters = []
    for dc in s["driver_clusters"]:
        clusters.append({"V": dc["V"], "size": len(dc["ranks"]), "C_names": dict(Counter(names[c] for c in dc["C_labels"]).most_common()),
                         "tokens": dict(Counter(dc["token_strings"]).most_common(6)), "top200_overlap_first_two": dc.get("top200_overlap_first_two"),
                         "first_context_top5": [(d["layer"], d["neuron"], round(d["A"], 4), d["in_B_t"]) for d in dc["contexts"][0]["top5"]]})
    C = np.array(s["C"]["labels"])
    Cc = {names[j]: dict(Counter(np.array([c["token_string"] for c in s["contexts"]])[C == j]).most_common(4)) for j in sorted(set(C.tolist()))}
    out[pole] = {"items_tok_equal_grid_topk": bool(np.array_equal(it, gt)), "sample_tok_equal_items": bool(np.array_equal(st, it)),
                 "bank_tok_equal_items": bool(np.array_equal(z["tok"], it)),
                 "items_a_bank_vs_grid_a_max_abs": float(np.max(np.abs(np.array([c["a_bank"] for c in p["contexts"]]) - ga))),
                 "job_aP_vs_grid_a": {"sign_agree": bool(np.all(np.sign(z["aP"]) == np.sign(ga))), "median_ratio": float(np.median(z["aP"] / ga)),
                                      "max_rel_diff": float(np.max(np.abs(z["aP"] - ga) / np.abs(ga)))},
                 "C_clusters_tokens": Cc, "driver_clusters": clusters}
(HERE / "recount_e3_samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
