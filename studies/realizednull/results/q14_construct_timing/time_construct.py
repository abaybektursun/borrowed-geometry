"""S5a decision 3: time the cell's construct_all on one synthetic layer (numpy only, the laptop).

Usage, from the worktree root, one process at a time (S5a ran each under a 600 s alarm):
  python3 -I studies/realizednull/results/q14_construct_timing/time_construct.py <n> <out.json> [<cell id> <rank>]
n = 5120 is the decision measurement; n = 2048 is the calibration against pg1's grid stage; cell q14_smoke with
rank 2048 is the smoke's 4-window Gram (2048 positions).
One layer: a synthetic Gram (full rank unless <rank> is given), a synthetic W_q, a band frame drawn in the top-(n/5)
eigenspace.
Families and draws: the full cell's (q14_full in the manifest: rt 40, rthalf 3, rt2x 3, emt 40), through the
cell's own construct_all (N3's band_targets, quantity_grids, construct_family; N1's reach_grid, construct_draw).
Also timed, for the full-cell projection only: eigencoords (fp64, CPU), em_fresh (37 draws), spec_fresh (3 draws).
"""
import json
import pathlib
import sys
import time

WT = pathlib.Path(__file__).resolve().parents[4]          # the worktree root
sys.path.insert(0, str(WT))

import numpy as np  # noqa: E402

from infra.pg import realizednull_core as R  # noqa: E402
from infra.vast.cells import realizednull_q14 as Q  # noqa: E402

n, out = int(sys.argv[1]), pathlib.Path(sys.argv[2])
cell_id = sys.argv[3] if len(sys.argv) > 3 else "q14_full"
rank = int(sys.argv[4]) if len(sys.argv) > 4 else n
K = Q.K
rng = np.random.default_rng(0)
t = time.perf_counter()
O = np.linalg.qr(rng.standard_normal((n, n)))[0]
lam = 1.0 / np.arange(1, n + 1)
lam[:8] *= 30.0                                       # a few outlier directions
lam[rank:] = 0.0                                      # rank < n: the smoke's 4-window Gram (2048 positions)
S = (O * lam) @ O.T
S = (S + S.T) / 2.0
W = rng.standard_normal((n, n)) * np.arange(1, n + 1) ** -0.3
M = W.T @ W
band = np.linalg.qr(O[:, : n // 5] @ rng.standard_normal((n // 5, K)))[0]
t_setup = time.perf_counter() - t
assert rank < n or np.linalg.eigvalsh(S).min() > 0, "Gram not full rank"

t = time.perf_counter()
ec = R.eigencoords(S, M, S)
t_eig = time.perf_counter() - t

fam_in = {"N_T": ([ec["Mp"]], [ec["Sp"]], [ec["V"]]), "E_T": ([np.eye(n)], [ec["Sp"]], [ec["V"]])}
manifest = json.loads((WT / "infra/vast/manifests/realizednull_q14.json").read_text())
cell = next(c for c in manifest["cells"] if c["id"] == cell_id)
a = Q.cell_args(cell)
sl = Q.slots(a)
t = time.perf_counter()
built = Q.construct_all(fam_in, [band], sl)
t_all = time.perf_counter() - t
t_grids = built["t_grid"] * len(fam_in)              # targets + both grid scans, one layer

fams = {}
for fam in Q.FAMS:
    names = built["fam_draws"][fam]
    recs = [built["cons"][x] for x in names]
    fams[fam] = {"n": len(names), "matched": sum(r["matched"] for r in recs),
                 "exhausted": sum(r["exhausted"] for r in recs),
                 "draws_total": int(sum(int(np.sum(r["draws"])) for r in recs)),
                 "wall_s": sum(r["wall_seconds"] for r in recs),
                 "m": sorted({r["m"][0] for r in recs if r["m"][0] is not None}),
                 "family": sorted({r["family"][0] for r in recs if r["family"][0] is not None}),
                 "fail_reasons": sorted({r["fail_reason"] for r in recs if r["fail_reason"]})}

e_tgt = float(np.sum((S @ band) * band) / np.trace(S))
em_slots = [s for s in sl["em"] if s not in Q.GB3_EM]
t = time.perf_counter()
for s in em_slots:
    Q.em_fresh([ec["V"]], [ec["mu"]], [e_tgt], s)
t_em = time.perf_counter() - t
spec_slots = [s for s in sl["spec"] if s not in Q.GB3_SPEC]
t = time.perf_counter()
for s in spec_slots:
    Q.spec_fresh([ec["V"]], [band], s)
t_spec = time.perf_counter() - t

res = {"n": n, "rank": rank, "cell": cell_id, "layers": 1, "setup_s": t_setup, "eigencoords_s": t_eig,
       "construct_all_s": t_all, "grids_s": t_grids, "t_grid_per_quantity_layer": built["t_grid"],
       "construct_draws_s": built["t_con_s"], "n_draws": sum(f["n"] for f in fams.values()),
       "targets": {q: float(v[0]) for q, v in built["tgt"].items()}, "families": fams,
       "em_fresh_s": t_em, "n_em_fresh": len(em_slots), "spec_fresh_s": t_spec, "n_spec_fresh": len(spec_slots),
       "projection_48_layers_construct_all_min": 48 * t_all / 60.0,
       "numpy": np.__version__}
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
