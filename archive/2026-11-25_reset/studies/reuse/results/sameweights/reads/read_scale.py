"""Different-model read of SPEC9: per case, the swapped sets' top attribution score over J's, and s_swap_k on the swaps with r >= 0.05 and r >= 0.02
(r = the pole's mean a_P on the swap over its mean a_P on J). Reads read_null.json and the bank.

    python3 studies/reuse/results/sameweights/read/read_scale.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parent / "1/t15"
items = json.loads((HERE.parents[2] / "inputs/birth_items.json").read_text())
ratio = []
for c in items["primary"] + items["fresh"]:
    z = np.load(BANK / "sets" / f"{c['pole']}__c{c['c']}.npz")
    for k in (1, 2, 3):
        ratio.append(float(z[f"top_A_swap_{k}"][0] / z["top_A_J"][0]))
print("swap top score / J top score, per set: median", round(float(np.median(ratio)), 4), "q90", round(float(np.percentile(ratio, 90)), 4), "max", round(max(ratio), 3))
# rebuild the per-swap rows from read_null's inputs
rows = []
for c in items["primary"] + items["fresh"]:
    z = np.load(BANK / "sets" / f"{c['pole']}__c{c['c']}.npz")
    J = set(zip(z["D_layer_J"].tolist(), z["D_neuron_J"].tolist()))
    O = set(zip(z["D_layer_O"].tolist(), z["D_neuron_O"].tolist()))
    aJ = float(np.mean(z["aP_J"]))
    for k in (1, 2, 3):
        S = set(zip(z[f"D_layer_swap_{k}"].tolist(), z[f"D_neuron_swap_{k}"].tolist()))
        rows.append((float(np.mean(z[f"aP_swap_{k}"])) / aJ, len(J & S) / 50, len(J & O) / 50))
for lo in (0.02, 0.05):
    v = [(s, so) for r, s, so in rows if r >= lo]
    print(f"r >= {lo}: n {len(v)}, s_swap_k mean {np.mean([x[0] for x in v]):.3f} median {np.median([x[0] for x in v]):.3f}; s_O on the same cases mean {np.mean([x[1] for x in v]):.3f}; "
          f"share s_swap_k >= s_O {np.mean([x[0] >= x[1] for x in v]):.3f}")
