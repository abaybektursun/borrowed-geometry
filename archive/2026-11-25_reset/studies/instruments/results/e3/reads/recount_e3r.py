"""Reader 1: independent recount of E3r (gate coh, the retest, R3 with seeds 0 and 1, by band, by distinct marked-token strings with a
composition split, the median beside the mean). Reads the blinding keys, the collected answers and the clusterer labels' banks (E0, SPEC3).
Writes recount_e3r.json beside this script.   python3 recount_e3r.py   (numpy)"""
import json
import pathlib
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
INST = HERE.parents[2]
REPO = INST.parents[1]


def jl(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]


def answers(resp, declined):
    out = {r["id"]: json.loads(r["text"])["label"] for r in jl(resp)}
    if pathlib.Path(declined).exists():
        out.update({r["id"]: "declined" for r in jl(declined)})
    return out


lab = answers(INST / "results/e3r/explain/responses/inst3r-coherence.jsonl", INST / "results/e3r/explain/responses/inst3r-coherence.declined.jsonl")
lab0 = answers(INST / "results/e0/explain/responses/inst0-coherence.jsonl", INST / "results/e0/explain/responses/inst0-coherence.declined.jsonl")
lab3 = answers(REPO / "studies/reuse/results/phase0/coherence/explain/responses/reuse3-coherence.jsonl",
               REPO / "studies/reuse/results/phase0/coherence/explain/responses/reuse3-coherence.declined.jsonl")
keys = jl(INST / "results/e3r/keys/inst3r-coherence.jsonl")
items = json.loads((INST / "inputs/e3r_items.json").read_text())
assert len(lab) == len(keys) == 798
out = {"n_answers": len(lab), "labels": {k: sum(v == k for v in lab.values()) for k in ("coherent", "mixed", "declined")}}
# gate coh
sd = [k for k in keys if k["kind"] == "same_doc"]
mx = [k for k in keys if k["kind"] == "mixed"]
out["gate_coh"] = {"same_doc_coherent": [sum(lab[k["id"]] == "coherent" for k in sd), len(sd)], "mixed_mixed": [sum(lab[k["id"]] == "mixed" for k in mx), len(mx)]}
# clusterer labels
cl = {}
for pole, sets in items["clusterer_sets"].items():
    cl[pole] = [{**s, "label": (lab0 if s["label_from"] == "e0" else lab3)[s["label_id"]]} for s in sets]
cl_by_id = {s["set_id"]: s for ss in cl.values() for s in ss}
real = [k for k in keys if k["kind"] == "real"]
# retest
idp = [k for k in real if k.get("identical_read_set")]
agree = [lab[k["id"]] == cl_by_id[k["identical_read_set"]]["label"] for k in idp]
out["retest"] = {"n": len(idp), "agree": int(sum(agree)), "share": float(np.mean(agree)), "both_coherent": int(sum(lab[k["id"]] == "coherent" and cl_by_id[k["identical_read_set"]]["label"] == "coherent" for k in idp)),
                 "n_one_token_string": int(sum(k["n_distinct_token_strings"] == 1 for k in idp)),
                 "n_by_distinct_strings": {b: int(sum((k["n_distinct_token_strings"] == 1 and b == "1") or (2 <= k["n_distinct_token_strings"] <= 3 and b == "2-3") or (k["n_distinct_token_strings"] >= 4 and b == "4+") for k in idp)) for b in ("1", "2-3", "4+")}}
# R3
dr = defaultdict(list)
for k in real:
    dr[k["pole"]].append(k)
poles = sorted(set(dr) & set(cl))
band = {p: dr[p][0]["band"] for p in poles}
dsh = {p: float(np.mean([lab[k["id"]] == "coherent" for k in dr[p]])) for p in poles}
csh = {p: float(np.mean([s["label"] == "coherent" for s in cl[p]])) for p in poles}
d = np.array([dsh[p] - csh[p] for p in poles])


def boot(x, seed, stat=np.mean):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(len(x), size=(2000, len(x)))
    b = stat(x[idx], axis=1)
    return {"value": float(stat(x)), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "n": len(x)}


out["R3"] = {f"seed{s}": boot(d, s) for s in (0, 1)}
out["R3"]["median"] = float(np.median(d))
out["R3"]["share_poles_d_eq_0"] = float(np.mean(d == 0))
out["R3"]["share_poles_both_0"] = float(np.mean([(dsh[p] == 0 and csh[p] == 0) for p in poles]))
out["R3"]["share_poles_d_lt_0"], out["R3"]["share_poles_d_gt_0"] = float(np.mean(d < 0)), float(np.mean(d > 0))
out["R3"]["driver_pole_mean"], out["R3"]["clusterer_pole_mean"] = float(np.mean([dsh[p] for p in poles])), float(np.mean([csh[p] for p in poles]))
out["R3"]["by_band"] = {b: {"seed1": boot([dsh[p] - csh[p] for p in poles if band[p] == b], 1), "median": float(np.median([dsh[p] - csh[p] for p in poles if band[p] == b])),
                            "driver": float(np.mean([dsh[p] for p in poles if band[p] == b])), "clusterer": float(np.mean([csh[p] for p in poles if band[p] == b]))}
                        for b in ("low", "deep")}


def tb(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


dsets = [(tb(k["n_distinct_token_strings"]), lab[k["id"]] == "coherent", k["pole"]) for k in real]
csets = [(tb(s["n_distinct_token_strings"]), s["label"] == "coherent", p) for p in poles for s in cl[p]]
bins = ("1", "2-3", "4+")
tab = {}
for name, S in (("driver", dsets), ("clusterer", csets)):
    tab[name] = {b: {"n": sum(x[0] == b for x in S), "coherent": sum(x[0] == b and x[1] for x in S)} for b in bins}
    for b in bins:
        tab[name][b]["share"] = tab[name][b]["coherent"] / tab[name][b]["n"]
    tab[name]["all"] = {"n": len(S), "share": float(np.mean([x[1] for x in S]))}
    tab[name]["composition"] = {b: tab[name][b]["n"] / len(S) for b in bins}
# composition split of the set-level gap: clusterer composition x driver within-bin shares
cf = sum(tab["clusterer"]["composition"][b] * tab["driver"][b]["share"] for b in bins)
gap = tab["clusterer"]["all"]["share"] - tab["driver"]["all"]["share"]
tab["set_level_gap"] = gap
tab["driver_shares_at_clusterer_composition"] = cf
tab["gap_from_composition"] = cf - tab["driver"]["all"]["share"]
tab["gap_from_within_bin"] = tab["clusterer"]["all"]["share"] - cf
tab["ratio_clusterer_over_driver_multi"] = {b: tab["clusterer"][b]["share"] / tab["driver"][b]["share"] for b in ("2-3", "4+")}
# per-pole R3 restricted to multi-token sets of both kinds
dm = defaultdict(list)
cm = defaultdict(list)
for b_, c_, p in dsets:
    if b_ != "1":
        dm[p].append(c_)
for b_, c_, p in csets:
    if b_ != "1":
        cm[p].append(c_)
pp = sorted(set(dm) & set(cm))
tab["R3_multi_token_sets_only"] = boot([np.mean(dm[p]) - np.mean(cm[p]) for p in pp], 1)
out["by_distinct_strings"] = tab
# coincides
co = defaultdict(list)
for k in real:
    co[bool(k["coincides"])].append(lab[k["id"]] == "coherent")
out["coincides_set_share"] = {str(c): {"n": len(v), "share": float(np.mean(v))} for c, v in co.items()}
pc = defaultdict(lambda: defaultdict(list))
for k in real:
    pc[bool(k["coincides"])][k["pole"]].append(lab[k["id"]] == "coherent")
out["coincides_pole_mean_share"] = {str(c): float(np.mean([np.mean(v) for v in pc[c].values()])) for c in pc}
vd = json.loads((INST / "results/e3r/verdict_e3r.json").read_text())
out["compare_with_verdict"] = {"R3": [vd["R3"]["value"], vd["R3"]["lo"], vd["R3"]["hi"], vd["R3"]["median"]], "gate": [vd["gate_coh"]["same_doc"]["labelled_as_constructed"], vd["gate_coh"]["mixed"]["labelled_as_constructed"]],
                               "retest": [vd["identity"]["agree"], vd["identity"]["n"]]}
(HERE / "recount_e3r.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
