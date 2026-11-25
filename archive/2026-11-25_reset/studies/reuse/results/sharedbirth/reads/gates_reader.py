"""SPEC11 sharedbirth: the reader's gate checks (Opus 5.5, 2026-11-02). Per load: B_t rebuilt as the round(0.01 n) largest |abar| from abar.npz
against high_background.json; every banked set (own, crossO, crossK, Kown, reverse, random) against B_t; every ranked set against the first 50
entries of its top-200 bank outside B_t; the exclusion's failing input (the first 50 of each top-200 bank against B_t). Output: gates_reader.json."""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RUN = HERE.parent / "1"
out = {}
tot_fi = 0
for d in sorted(RUN.glob("t*")):
    h = json.loads((d / "high_background.json").read_text())
    ab = np.load(d / "abar.npz")["abar"].astype(np.float64)
    n_up, W = ab.shape
    n = round(0.01 * ab.size)
    flat = np.abs(ab).ravel()
    top = set(np.argsort(-flat, kind="stable")[:n].tolist())
    mem = {int(l) * W + int(k) for l, k, _ in h["members"]}
    mask = np.zeros(ab.size, bool)
    mask[list(mem)] = True
    in_B = not_first = fi = n_sets = 0
    for f in sorted((d / "falls").glob("*.npz")):
        if f.name.endswith("__identity.npz"):
            continue
        z = np.load(f)
        lk = [int(l) * W + int(k) for l, k in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0]
        n_sets += 1
        in_B += int(mask[lk].sum())
        if not f.name.endswith("__random.npz"):
            ti = z["top_idx"].tolist()
            outside = [i for i in ti if not mask[i]][:50]
            not_first += int(sorted(outside) != sorted(lk))
            fi += int(mask[ti[:50]].sum())
    tot_fi += fi
    out[d.name] = {"B_count": len(mem), "B_expected": n, "B_equals_top_abs_abar": mem == top, "B_symdiff": len(mem ^ top), "sets": n_sets,
                   "members_in_B": in_B, "sets_not_first_50_outside_B": not_first, "failing_input_members_in_top50": fi}
out["failing_input_total"] = tot_fi
(HERE / "gates_reader.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
