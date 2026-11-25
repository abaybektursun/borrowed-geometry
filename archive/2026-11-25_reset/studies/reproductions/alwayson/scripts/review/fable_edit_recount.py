"""Coordinator's independent recount for ALWAYSON SPEC2 from generations/<arm>.jsonl alone (seed 1 against the verdict's seed 0).

    python studies/reproductions/alwayson/scripts/review/fable_edit_recount.py --run <job out dir> [--verdict <verdict_edit.json>] [--seed 1]

Recomputes rep (a 10-gram at three equal-interval positions within 100 tokens), cut (cap hit and no \\boxed{ after the first </think>),
loop = rep or cut, from each answer's ids, text and n_new; asserts equality with the banked flags; the loop shares L_a, R_a = L_0 - L_a,
rho = R_2 / R_1 and R_2 - R_3 with a 95% percentile bootstrap over problems (2,000 draws); the rep and cut shares, the boxed share, the
token counts. Shares no code with studies/reproductions/alwayson/code/pg/alwayson_edit.py.
"""
import argparse
import json
import pathlib

import numpy as np

ARMS = ("A0", "A1", "A2", "A3", "A4")


def rep_mine(ids, n=10, times=3, window=100):
    L = len(ids)
    for p in range(L):
        for d in range(n, window):
            last = p + (times - 1) * d
            if last + n > min(L, p + window):
                break
            g = ids[p:p + n]
            if all(ids[p + k * d:p + k * d + n] == g for k in range(1, times)):
                return True
    return False


def cut_mine(text, n_new, cap):
    after = text.split("</think>", 1)[1] if "</think>" in text else ""
    return n_new >= cap and "\\boxed{" not in after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--verdict"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run = pathlib.Path(a.run); items = json.load(open(run / "items_edit.json")); cap = items["generation"]["max_new_tokens"] if "generation" in items else items["decoding"]["max_new_tokens"]
    recs = {}
    for arm in ARMS:
        f = run / "generations" / f"{arm}.jsonl"
        if not f.exists():
            print(f"{arm}: missing"); continue
        rows = [json.loads(l) for l in open(f)]
        rows.sort(key=lambda r: r["problem_index"])
        mism = 0
        for r in rows:
            rep = rep_mine(list(r["ids"])); cut = cut_mine(r["text"], r["n_new"], cap)
            if rep != r["rep"] or cut != r["cut"] or (rep or cut) != r["loop"]:
                mism += 1
        assert mism == 0, f"{arm}: {mism} of {len(rows)} flags disagree with the bank"
        recs[arm] = rows
        print(f"{arm}: n {len(rows)}, loop {np.mean([r['loop'] for r in rows]):.3f}, rep {np.mean([r['rep'] for r in rows]):.3f}, cut {np.mean([r['cut'] for r in rows]):.3f}, boxed {np.mean([r['boxed'] for r in rows]):.3f}, cap_hit {np.mean([r['cap_hit'] for r in rows]):.3f}, n_new median {np.median([r['n_new'] for r in rows]):.0f}, flags agree {len(rows)}/{len(rows)}")
    if not all(k in recs for k in ("A0", "A1", "A2")):
        print("E1 not readable: A0, A1 or A2 missing"); return
    n = min(len(recs[k]) for k in recs)
    loop = {k: np.array([r["loop"] for r in v[:n]], float) for k, v in recs.items()}
    rng = np.random.default_rng(a.seed); idx = rng.integers(0, n, size=(a.n_boot, n))
    def stats(sel):
        L = {k: v[sel].mean() for k, v in loop.items()}
        R = {k: L["A0"] - L[k] for k in L if k != "A0"}
        return L, R
    L, R = stats(np.arange(n))
    if R["A1"] < 0.15 or L["A0"] < 0.5:
        print(f"E1 not read: positive control R_1 {R['A1']:.3f} (floor 0.15) or room L_0 {L['A0']:.3f} (floor 0.5) fails"); return
    rho = R["A2"] / R["A1"]
    rhos, d23 = [], []
    for s in idx:
        _, Rb = stats(s)
        rhos.append(Rb["A2"] / Rb["A1"] if Rb["A1"] != 0 else np.nan)
        if "A3" in Rb: d23.append(Rb["A2"] - Rb["A3"])
    rhos = np.array(rhos); fin = np.isfinite(rhos)
    lo, hi = np.percentile(rhos[fin], [2.5, 97.5])
    side = "above 0.5: H_contrast refuted" if lo > 0.5 else ("below 0.5: H_const refuted" if hi < 0.5 else "contains 0.5: not separated")
    print(f"L: {{{', '.join(f'{k} {v:.3f}' for k, v in L.items())}}}; R: {{{', '.join(f'{k} {v:.3f}' for k, v in R.items())}}}")
    print(f"E1 rho = {rho:.3f} [{lo:.3f}, {hi:.3f}] (seed {a.seed}; {int((~fin).sum())} draws with R_1 = 0 dropped) -> {side}")
    if d23:
        d = R["A2"] - R["A3"]; l2, h2 = np.percentile(d23, [2.5, 97.5])
        side2 = "above 0.05" if l2 > 0.05 else ("below 0.05" if h2 < 0.05 else "contains 0.05: not separated")
        print(f"E2 R_2 - R_3 = {d:.3f} [{l2:.3f}, {h2:.3f}] -> {side2}")
    if "A4" in R:
        print(f"R_4 = {R['A4']:.3f}")
    if a.verdict:
        v = json.load(open(a.verdict)); print("VERDICT:", {k: (x.get("verdict"), round(x["rho"], 3) if x.get("rho") is not None else None, x.get("interval")) for k, x in v["rules"].items()})


if __name__ == "__main__":
    main()
