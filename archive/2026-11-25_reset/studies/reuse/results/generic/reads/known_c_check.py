"""Task C: is known_c (the unexcluded free null 0.163 against before_nulls.json) a recomputation or a copy? Compares the generic bank's
planted own/cross (none, free) a_after and sets with the SPEC2 sniper bank (results/sniper/2/t15/falls/PL*__planted.npz) that before_nulls.json
was computed from.

    python3 studies/reuse/results/generic/read/known_c_check.py
"""
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
G = REPO / "studies/reuse/results/generic/1/generic/t15/falls"
S = REPO / "studies/reuse/results/sniper/2/t15/falls"


def main():
    n, same_before, same_after, same_set, maxd = 0, 0, 0, 0, 0.0
    for p in sorted(S.glob("PL*__planted.npz")):
        u = p.name.split("__")[0]
        z = np.load(p)
        arms = [str(a) for a in z["arm"]]
        g_own = np.load(G / f"{u}__planted__own__none__free.npz")
        g_cross = np.load(G / f"{u}__planted__cross__none__free.npz")
        assert np.array_equal(z["tok"], g_own["tok"]), u
        n += 1
        same_before += int(np.array_equal(z["a_before"], g_own["a_before"]))
        # find the sniper arms whose set equals the generic own and cross sets (m 50, direct ranking)
        for g in (g_own, g_cross):
            gs = set(zip(g["set_layer"].tolist(), g["set_neuron"].tolist()))
            hit = None
            for i in range(len(arms)):
                m = int(z["m"][i])
                ss = set(zip(z["set_layer"][i][:m].tolist(), z["set_neuron"][i][:m].tolist()))
                if ss == gs:
                    hit = i
            if hit is not None:
                same_set += 1
                d = float(np.abs(z["a_after"][hit].astype(np.float64) - g["a_after"].astype(np.float64)).max())
                maxd = max(maxd, d)
                same_after += int(d == 0.0)
    print(f"pairs {n}: a_before bit-identical in {same_before}; generic own/cross sets found among the sniper arms {same_set}/{2 * n}; "
          f"a_after bit-identical for {same_after} of those; max |a_after difference| {maxd:.3g}")
    print("sniper arms:", [str(a) for a in np.load(next(S.glob('PL*__planted.npz')))["arm"]])


if __name__ == "__main__":
    main()
