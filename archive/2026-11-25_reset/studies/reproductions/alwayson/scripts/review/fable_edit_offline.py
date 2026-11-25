"""Offline gate for SPEC2 (the loop-direction edit on the 64 largest-background columns), from the ALWAYSON bank alone.

    python studies/reproductions/alwayson/scripts/review/fable_edit_offline.py --abar studies/reproductions/alwayson/results/1/abar.npz \
        --items studies/reproductions/alwayson/inputs/items.json --out studies/reproductions/alwayson/results/edit/offline_fable.json

Per block (15, 19): the 64 columns with the largest |abar| (S_on), the editor's 64 (S_ed), the 64 largest |u . W| (C_dir), the 64
largest column norms (C_norm) and 100 random 64-sets: each set's share of sum_n (u . W_n)^2 (the loop direction's weight-space
writing), of sum_n |abar_n (u . W_n)| and of sum_n mabs_n |u . W_n| (activation-weighted on ordinary text); the Frobenius norm of
the edit W <- W - 6 u (u^T W) on S_on and on S_ed; the overlap of S_on with S_ed and C_dir. No rule; the numbers feed SPEC2 section 0.
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abar", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.abar); items = json.load(open(a.items))
    abar, mabs, cn, u, up = z["abar"], z["mabs"], z["colnorm"], z["u"], z["u_proj"]
    out = {"source": a.abar, "blocks": {}}
    for bi, b in enumerate((15, 19)):
        loop = np.array(items["loop_set"][str(b)]); order = np.argsort(-np.abs(abar[b]))
        S = {"S_on_64": order[:64], "T1_36": order[:36], "S_ed_64": loop, "C_dir_64": np.argsort(-np.abs(up[bi]))[:64], "C_norm_64": np.argsort(-cn[b])[:64]}
        tot = {"sq": float((up[bi] ** 2).sum()), "abs_abar": float(np.abs(abar[b] * up[bi]).sum()), "mabs": float((mabs[b] * np.abs(up[bi])).sum())}
        def share(idx):
            return {"sq": float((up[bi][idx] ** 2).sum() / tot["sq"]), "abs_abar": float(np.abs(abar[b][idx] * up[bi][idx]).sum() / tot["abs_abar"]),
                    "mabs": float((mabs[b][idx] * np.abs(up[bi][idx])).sum() / tot["mabs"])}
        rng = np.random.default_rng(0); rand = np.array([[share(rng.choice(3584, 64, replace=False))[k] for k in ("sq", "abs_abar", "mabs")] for _ in range(100)])
        blk = {"totals": tot, "sets": {k: {**share(v), "indices": sorted(int(i) for i in v)} for k, v in S.items()},
               "random_64_100_seeds": {k: {"mean": float(rand[:, j].mean()), "p95": float(np.percentile(rand[:, j], 95))} for j, k in enumerate(("sq", "abs_abar", "mabs"))},
               "edit_frobenius_strength6": {k: float(6 * np.sqrt((up[bi][v] ** 2).sum())) for k, v in S.items() if k in ("S_on_64", "S_ed_64", "C_dir_64")},
               "overlap_S_on": {"with_S_ed": int(len(set(S["S_on_64"].tolist()) & set(loop.tolist()))), "with_C_dir": int(len(set(S["S_on_64"].tolist()) & set(S["C_dir_64"].tolist())))},
               "column_norm_percentile_median": {k: float(np.median([(cn[b] < cn[b][i]).mean() for i in v])) for k, v in S.items() if k in ("S_on_64", "S_ed_64")},
               "abs_abar_median": {k: float(np.median(np.abs(abar[b][v]))) for k, v in S.items() if k in ("S_on_64", "S_ed_64")}, "abs_abar_block_median": float(np.median(np.abs(abar[b])))}
        out["blocks"][str(b)] = blk
    json.dump(out, open(a.out, "w"), indent=1)
    for b, blk in out["blocks"].items():
        print(f"block {b}: S_on share of sum(u.W)^2 {blk['sets']['S_on_64']['sq']:.3f} (editor {blk['sets']['S_ed_64']['sq']:.3f}, random {blk['random_64_100_seeds']['sq']['mean']:.3f} p95 {blk['random_64_100_seeds']['sq']['p95']:.3f}); "
              f"abs_abar-weighted {blk['sets']['S_on_64']['abs_abar']:.3f} (editor {blk['sets']['S_ed_64']['abs_abar']:.3f}); ||dW||_F on S_on {blk['edit_frobenius_strength6']['S_on_64']:.3f} vs editor {blk['edit_frobenius_strength6']['S_ed_64']:.3f}; overlap S_on with editor {blk['overlap_S_on']['with_S_ed']}")
    print("OFFLINE_EDIT_OK", a.out)


if __name__ == "__main__":
    main()
