"""Exact-arithmetic check of the verdict's weighted 95th percentiles (inverted CDF, tercile weight 1/3 split equally over its pairs), for the
four A1 cells of OLMo-2: a float tie at 0.95 (erratum E1b-g) would make the float value differ from the exact one.
Run from the main worktree root: uv run --no-project --with numpy python <this file>"""
import json
import pathlib
from fractions import Fraction

import numpy as np

R = pathlib.Path("studies/instruments/results")
it = json.loads((R / "e6/b/1/items/e6b_items.json").read_text())["models"]["o2"]["planted"]
v = json.loads((R / "e6/verdict_e6b.json").read_text())["reported"]["A1"]
ARMS = {"mean__u": ("cross_u__mean", "own_u__mean"), "mean__e": ("cross_e__mean", "own_e__mean"),
        "zero__u": ("cross_u__zero", "own_u__zero"), "zero__e": ("cross_e__zero", "own_e__zero")}
nt = {t: sum(p["tercile"] == t for p in it) for t in (0, 1, 2)}


def fall(z, arm):
    n = [str(x) for x in z["J_arms"]].index(arm)
    b, a = z["J_a_before"].astype(np.float64), z["J_a_after"][n].astype(np.float64)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean())


for k, (c, o) in ARMS.items():
    rows = []
    for p in it:
        z = np.load(R / "e6/b/1/e1b/e1b/o2/pairs" / f"{p['unit']}.npz")
        rows.append((fall(z, c) / fall(z, o), Fraction(1, 3 * nt[p["tercile"]])))
    rows.sort(key=lambda x: x[0])
    cum, exact = Fraction(0), None
    for val, w in rows:
        cum += w
        if cum >= Fraction(95, 100):
            exact = val
            break
    print(f"{k}: verdict p95 {v[k]['p95']:.6f}, exact inverted-CDF p95 {exact:.6f}, equal {abs(exact - v[k]['p95']) < 1e-12}")
