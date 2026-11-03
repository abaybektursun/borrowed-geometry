"""S5a: time the cell's layer_stats (arm_stats on C and D, G-GEN quantities) for one synthetic layer at n = 5120
with 10 bases, for the full-cell projection of the phase-B stats thread.
Usage, from the worktree root: python3 -I studies/realizednull/results/q14_construct_timing/time_stats.py <out.json>"""
import json
import pathlib
import sys
import time

WT = pathlib.Path(__file__).resolve().parents[4]          # the worktree root
sys.path.insert(0, str(WT))
import numpy as np  # noqa: E402

from infra.vast.cells import realizednull_q14 as Q  # noqa: E402

n, K, nb = 5120, 32, 10
rng = np.random.default_rng(0)
O = np.linalg.qr(rng.standard_normal((n, n)))[0]
lam = 1.0 / np.arange(1, n + 1)
SC = (O * lam) @ O.T
SD = (O * lam[::-1]) @ O.T
W = rng.standard_normal((n, n)) * np.arange(1, n + 1) ** -0.3
U = {f"b{i}": [np.linalg.qr(rng.standard_normal((n, K)))[0]] for i in range(nb)}
mu = rng.standard_normal((2, n))
means = {"mu": [mu], "counts": [np.array([64.0, 64.0 * 511])], "text": [1], "T_sum": [mu.sum(0)],
         "T_count": [64 * 512]}
gen_keys = {"b0|N_T": ("b0", "N_T"), "b1|E_T": ("b1", "E_T")}
t = time.perf_counter()
Q.layer_stats(0, U, SC, SD, O, W, means, gen_keys)
dt = time.perf_counter() - t
res = {"n": n, "bases": nb, "layer_stats_s": dt, "s_per_basis_layer": dt / nb, "numpy": np.__version__}
pathlib.Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print(res)
