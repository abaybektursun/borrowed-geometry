"""Independent recount of the ALWAYSON bank (studies/reproductions/alwayson/SPEC_qwen_alwayson.md §2, §5, §6) for the review: from abar.npz and items.json alone,
with its own sets, counts, controls, Spearman bootstrap (seed 1) and gates; shares no code with verdict_alwayson.py.

    python3 studies/reproductions/alwayson/scripts/review/fable_alwayson_recount.py --run <bank dir> --items items.json [--verdict verdict.json]
"""
import argparse
import json
import pathlib

import numpy as np

NB, SEED = 2000, 1


def top_k(x, k):
    return set(np.argsort(-x, kind="stable")[:k].tolist())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a, kind="stable")), np.argsort(np.argsort(b, kind="stable"))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_spearman(a, b, seed=SEED):
    rng = np.random.default_rng(seed); n = len(a); vals = []
    for _ in range(NB):
        i = rng.integers(0, n, n); vals.append(spearman(a[i], b[i]))
    return float(spearman(a, b)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    it = json.load(open(a.items)); z = np.load(pathlib.Path(a.run) / "abar.npz")
    V = json.load(open(a.verdict)) if a.verdict else None
    ab, mabs, cn = np.abs(z["abar"].astype(np.float64)), z["mabs"].astype(np.float64), z["colnorm"].astype(np.float64)
    nb, W = ab.shape; r = it["rules"]; line = r["a_line"]
    k_block, k_global = r["k1"], r["k2"]
    blocks = [int(b) for b in it["blocks"]]; L = {int(b): sorted(int(x) for x in v) for b, v in it["loop_set"].items()}
    T1 = {b: top_k(ab[b], k_block) for b in range(nb)}
    g = top_k(ab.ravel(), k_global); T2 = {b: {j % W for j in g if j // W == b} for b in range(nb)}
    A1 = sum(len(set(L[b]) & T1[b]) for b in blocks); A2 = sum(len(set(L[b]) & T2[b]) for b in blocks)
    room = sum(min(len(L[b]), len(T2[b])) for b in blocks)
    cnorm = {b: top_k(cn[b], len(L[b])) for b in blocks}; c_norm = sum(len(cnorm[b] & T1[b]) for b in blocks)
    rng_counts = []
    for s in range(100):
        rng = np.random.default_rng(s); rng_counts.append(sum(len(set(rng.choice(W, len(L[b]), replace=False).tolist()) & T1[b]) for b in blocks))
    sp = {b: {"colnorm": boot_spearman(np.arange(W, dtype=float), cn[b]), "abs_abar": boot_spearman(np.arange(W, dtype=float), ab[b])} for b in blocks}
    jac = {b: len(top_k(np.abs(z["abar_half1"][b]), k_block) & top_k(np.abs(z["abar_half2"][b]), k_block)) / len(top_k(np.abs(z["abar_half1"][b]), k_block) | top_k(np.abs(z["abar_half2"][b]), k_block)) for b in range(nb)}
    ident = float(np.abs(z["abar_id_first"] - z["abar_id_second"]).max()); ident_fi = float(np.abs(z["abar_id_first"] - z["abar_id_upproj"]).max())
    rng_cut = {b: float(np.sort(ab[b])[-k_block] / np.median(ab[b])) for b in blocks}
    pct = {b: sorted(round(float((ab[b] < ab[b][j]).mean()), 3) for j in L[b]) for b in blocks}
    print(f"RECOUNT: k_block {k_block} k_global {k_global}; A1 {A1} (line {line}) A2 {A2} (room bound {room}); C_norm in T1 {c_norm}; C_rand in T1 mean {np.mean(rng_counts):.2f} max {max(rng_counts)}")
    for b in blocks:
        print(f"  block {b}: T2 members {len(T2[b])}; cut/median {rng_cut[b]:.1f}; Jaccard {jac[b]:.3f}; Spearman(index, colnorm) {sp[b]['colnorm'][0]:.3f} [{sp[b]['colnorm'][1]:.3f}, {sp[b]['colnorm'][2]:.3f}]; Spearman(index, |abar|) {sp[b]['abs_abar'][0]:.3f} [{sp[b]['abs_abar'][1]:.3f}, {sp[b]['abs_abar'][2]:.3f}]; loop set percentile ranks by |abar|: median {np.median(pct[b]):.3f}, top {pct[b][-3:]}")
    print(f"  identity max diff {ident:.2e} (failing input {ident_fi:.2e}); Jaccard all blocks min {min(jac.values()):.3f}")
    if V:
        print("VERDICT:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in V["rules"].items()}, "| counts", V.get("counts"))


if __name__ == "__main__":
    main()
