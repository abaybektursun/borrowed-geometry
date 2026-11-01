"""Write PREREG_FREEZE2.json from the J1 and J1g readings. The decisive values are the primary readout's. The energy band on a real job's own ||mean A|| is exploratory (PREREG §3 reference was defective) and decides nothing.

    PYTHONDONTWRITEBYTECODE=1 python3 studies/unite/scripts/freeze2.py --items <j1_items.json> --out studies/unite/PREREG_FREEZE2.json
"""
import argparse
import json
import pathlib

import numpy as np

from infra.pg import unite_analysis as UA
from infra.pg import unite_stats as US

R = pathlib.Path("studies/unite/results")


def own_energy_band(items, pilot, d, sub):
    g = UA.Grams(d, sub)
    jobs = {j["job"]: j for j in items["jobs"]}
    out = {}
    for ter in (0, 1, 2):
        real = []
        for r in pilot["t15_job_rows"]:
            if US.tercile(r["layer"]) != ter or r["half"] != "A":
                continue
            z = g.get(r["pole"])
            j = jobs[r["job"]]
            real += [US.mean_energy(z["M"], [z["idx"][x] for x in j["ranks"]]), US.mean_energy(z["M"], [z["idx"][x] for x in UA.o_star(j)["ranks"]])]
        ref = float(np.median(real))
        rows = [r for r in pilot["planted_rows"] if US.tercile(r["layer"]) == ter and abs(r["energy_J"] - ref) <= UA.ENERGY_TOL * ref and abs(r["energy_O"] - ref) <= UA.ENERGY_TOL * ref]
        v = np.array([r["T_count_matched"] for r in rows])
        all_e = [r[k] for r in pilot["planted_rows"] if US.tercile(r["layer"]) == ter for k in ("energy_J", "energy_O")]
        out[str(ter)] = {"real_job_median_mean_A": ref, "planted_median_mean_A": float(np.median(all_e)), "n_pairs_within_25_percent": int(v.size), "lo": float(np.percentile(v, 5)) if v.size else None, "hi": float(np.percentile(v, 95)) if v.size else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = json.loads(pathlib.Path(a.items).read_text())
    direct, grad = json.loads((R / "j1/pilot.json").read_text()), json.loads((R / "j1g/pilot_grad.json").read_text())
    window = json.loads((R / "j1/1/t15/window.json").read_text())["window"]
    mlp = direct["gates"]["MLP_share"]
    assert mlp["share"] < US.MLP_LINE and mlp["failing_input_failed"] and not mlp["cancelled"], mlp
    assert grad["gates"]["room"]["pass"] and grad["gates"]["W_noise"]["pass"], "the gradient readout did not clear room or W noise"
    obj = {"frozen_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()), "rule": "GPU_QUEUE §4, amended §8: MLP share 0.408 under 0.50, so the gradient readout is primary and passed room",
           "primary_readout": "gradient", "window": window, "m": grad["freeze2"]["m"], "W_noise": grad["freeze2"]["W_noise"], "band_edges": grad["freeze2"]["band_edges"],
           "secondary_direct": {"m": direct["freeze2"]["m"], "W_noise": direct["freeze2"]["W_noise"], "band_edges": direct["freeze2"]["band_edges"]},
           "gates": {"gradient_room": grad["gates"]["room"], "gradient_W_noise": grad["gates"]["W_noise"], "direct_room": direct["gates"]["room"], "direct_W_noise": direct["gates"]["W_noise"], "MLP_share": mlp},
           "exploratory_energy_band_real_job_reference": {"gradient": own_energy_band(items, grad, R / "j1g/1/t15", "grams_grad"), "direct": own_energy_band(items, direct, R / "j1/1/t15", "grams")},
           "artifacts": {"direct": "results/unite/j1/1", "gradient": "results/unite/j1g/1"}, "items": "results/unite/inputs/7076e7e5407b"}
    pathlib.Path(a.out).write_text(json.dumps(obj, indent=1))
    print(json.dumps(obj["exploratory_energy_band_real_job_reference"], indent=0))


if __name__ == "__main__":
    main()
