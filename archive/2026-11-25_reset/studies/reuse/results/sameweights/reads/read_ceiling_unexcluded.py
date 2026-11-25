"""Different-model read of SPEC9: B_t members in the unexcluded top 50 of the 258 ceiling sets (the exclusion gate's failing input, ceiling part).

    python3 studies/reuse/results/sameweights/read/read_ceiling_unexcluded.py
"""
import glob
import json
import pathlib

import numpy as np

BANK = pathlib.Path(__file__).resolve().parents[1] / "1/t15"
W = 11008
hb = json.loads((BANK / "high_background.json").read_text())
B = {(int(l), int(k)) for l, k, _ in hb["members"]}
n = sets = 0
for f in sorted(glob.glob(str(BANK / "ceiling/*.npz"))):
    z = np.load(f)
    for s in ("side1", "side2"):
        n += sum((int(i // W), int(i % W)) in B for i in z[f"top_idx_{s}"][:50])
        sets += 1
print("ceiling sets", sets, "B_t members in unexcluded top 50", n)
