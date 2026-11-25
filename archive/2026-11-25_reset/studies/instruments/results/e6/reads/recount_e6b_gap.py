"""OLMo-2 (E6b) minus Olmo-3 under E1b's rule (E5 T4), the verdict's statistic (inverted-CDF tercile medians, thirds), side J, side O and the
mean of the two sides, mean value, unexcluded; independent bootstraps over pairs within tercile (OLMo-2 seed 0, Olmo-3 seed 1), 2,000 draws.
Run from the main worktree root: uv run --no-project --with numpy python <this file>"""
import json
import pathlib

import numpy as np

R = pathlib.Path("studies/instruments/results")
B = {"o2": (R / "e6/b/1/e1b/e1b/o2/pairs", R / "e6/b/1/items/e6b_items.json", "o2"),
     "o7": (R / "e5/1/t4/e1b/o7/pairs", pathlib.Path("studies/instruments/inputs/e5_items.json"), "o7")}


def fall(z, s, arm):
    n = [str(x) for x in z[f"{s}_arms"]].index(arm)
    b, a = z[f"{s}_a_before"].astype(np.float64), z[f"{s}_a_after"][n].astype(np.float64)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean())


def lowmed(v):
    v = np.sort(v)
    return float(v[(v.size + 1) // 2 - 1])


def stat_draws(I, ter, seed):
    rng = np.random.default_rng(seed)
    pt, d = 0.0, np.zeros(2000)
    for t in (0, 1, 2):
        V = np.array([I[u] for u in sorted(I) if ter[u] == t])
        pt += lowmed(V) / 3
        idx = rng.integers(0, V.size, (2000, V.size))
        d += np.array([lowmed(V[i]) for i in idx]) / 3
    return pt, d


vals = {}
for k, (pdir, ip, mk) in B.items():
    planted = json.loads(ip.read_text())["models"][mk]["planted"]
    ter = {p["unit"]: p["tercile"] for p in planted}
    IJ, IO = {}, {}
    for u in ter:
        z = np.load(pdir / f"{u}.npz")
        IJ[u] = fall(z, "J", "cross_u__mean") / fall(z, "J", "own_u__mean")
        IO[u] = fall(z, "O", "cross_u__mean") / fall(z, "O", "own_u__mean")
    vals[k] = {"J": (IJ, ter), "O": (IO, ter), "both": ({u: 0.5 * (IJ[u] + IO[u]) for u in ter}, ter)}
for side in ("J", "O", "both"):
    p2, d2 = stat_draws(*vals["o2"][side], 0)
    p7, d7 = stat_draws(*vals["o7"][side], 1)
    g = d2 - d7
    print(f"side {side}: OLMo-2 {p2:.4f}, Olmo-3 (T4) {p7:.4f}, ratio {p2 / p7:.3f}, difference {p2 - p7:.4f} "
          f"[{np.percentile(g, 2.5):.4f}, {np.percentile(g, 97.5):.4f}]")
