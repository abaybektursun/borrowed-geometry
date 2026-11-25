"""Reader's tail and tercile-0 checks for E1b (own code; uses recount_e1b.py beside this file). Writes recount_e1b_tail.json.
  the weighted p95 of I(mean, u) minus that of I(mean, e), paired bootstrap within tercile (2,000 draws, seeds 0 and 1);
  the number of pairs with I(mean, u) and I(mean, e) above 0.1;
  tercile 0's N(mean, u) (lower median) with a bootstrap interval: Olmo's layer-5 pairs carry no B_t member, so this is the non-member null."""
import importlib.util
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rc", HERE / "recount_e1b.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

out = {}
for mk in ("g4", "q4b", "o7"):
    P = rc.load(mk)
    units = sorted(P)
    ter = {u: P[u]["ter"] for u in units}
    tt = np.array([ter[u] for u in units])
    Iu = np.array([rc.I_of(P, "mean", "u")[u] for u in units])
    Ie = np.array([rc.I_of(P, "mean", "e")[u] for u in units])
    r = {"p95_u": rc.p95_ter(Iu, tt), "p95_e": rc.p95_ter(Ie, tt), "n_I_u_over_0.1": int((Iu > 0.1).sum()), "n_I_e_over_0.1": int((Ie > 0.1).sum())}
    r["p95_u_minus_e"] = r["p95_u"] - r["p95_e"]
    for seed in (0, 1):
        d = [rc.p95_ter(Iu[ix], tt[ix]) - rc.p95_ter(Ie[ix], tt[ix]) for ix in rc.boot_idx(units, ter, seed, True)]
        r[f"p95_u_minus_e_ci_seed{seed}"] = rc.ci(d)
    m = tt == 0
    x = Iu[m]
    rng = np.random.default_rng(0)
    r["tercile0_N_mean_u"] = {"value": rc.lower_median(x), "ci_seed0": rc.ci([rc.lower_median(x[rng.integers(0, m.sum(), m.sum())]) for _ in range(rc.NB)]),
                              "pole_layers": sorted({P[u]["layer"] for u in units if ter[u] == 0})}
    out[mk] = r
    print(mk, json.dumps(r))
(HERE / "recount_e1b_tail.json").write_text(json.dumps(out, indent=1))
