"""Write data.js for the 'Which columns were edited' page from the E2 ranking bank, and print the checks.

Reads results/e2/1/rank/rankings.npz and results/e2/verdict_e2.json (no model, no network). Run: python3 extract.py
"""
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INST = HERE.parents[1]  # studies/instruments
NPZ = INST / "results/e2/1/rank/rankings.npz"
VERDICT = INST / "results/e2/verdict_e2.json"
BLOCKS = ["15", "19"]  # the verdict's E_formula_vs_released keys, in the bank's block order
N = 3584
ARMS = {"E": 64, "D": 64, "A": 64, "P16": 16, "P64": 64, "P256": 256, "R": 64}
# Expected values: verdict_e2.json reported.recovery (totals) and READ_e2.md items 9 and 19 (per block, shares).
EXP_TOTAL = {"D": 49, "A": 47, "P16": 26, "P64": 72, "P256": 106}
EXP_BLOCK = {"D": [31, 18], "P64": [43, 29]}
EXP_E_SHARE_OF_MAX = [0.69, 0.64]
EXP_SHARED_SHARE_OF_E = [0.889, 0.744]


def sig5(a):
    return [float(f"{v:.5g}") for v in np.asarray(a, np.float64)]


def top(score, k):
    return set(np.argsort(-score, kind="stable")[:k].tolist())


def hypergeom_pmf(k):
    """Overlap of a uniform random k-set with a fixed 64-set among N columns, one block."""
    return np.array([comb(64, j) * comb(N - 64, k - j) / comb(N, k) for j in range(min(k, 64) + 1)])


def two_block_chance(k):
    pmf = np.convolve(hypergeom_pmf(k), hypergeom_pmf(k))
    cdf = np.cumsum(pmf)
    mean = float((np.arange(len(pmf)) * pmf).sum())
    return {"mean": round(mean, 3), "lo": int(np.searchsorted(cdf, 0.025)), "hi": int(np.searchsorted(cdf, 0.975))}


z = np.load(NPZ)
up, da = z["u_proj"].astype(np.float64), z["delta_a"].astype(np.float64)
assert up.shape == da.shape == (2, N), (up.shape, da.shape)
assert (z["cols_R_norm"] == z["cols_R_KL"]).all(), "R_norm and R_KL are expected to be the same columns at two strengths"
cols = {a: z["cols_R_norm" if a == "R" else f"cols_{a}"] for a in ARMS}
for a, k in ARMS.items():
    assert cols[a].shape == (2, k), (a, cols[a].shape)
    assert all(len(set(c.tolist())) == k for c in cols[a]), a

print(f"bank: {NPZ.relative_to(INST.parents[1])}")
print(f"blocks (first axis): {BLOCKS}; columns per block: {N}")

# 1. The rules re-ranked from the banked scores equal the banked sets (top-k by absolute value, as infra/pg/instruments_e2.rankings).
rerank = {"D": lambda b: np.abs(up[b]), "A": lambda b: np.abs(da[b]), "P16": lambda b: np.abs(up[b] * da[b]),
          "P64": lambda b: np.abs(up[b] * da[b]), "P256": lambda b: np.abs(up[b] * da[b])}
for a, f in rerank.items():
    same = [top(f(b), ARMS[a]) == set(cols[a][b].tolist()) for b in range(2)]
    print(f"CHECK re-rank {a:5s} from u_proj and delta_a equals the bank: {same}")
    assert all(same), a

# 2. Overlap of each method's columns with the agent's 128.
verdict = json.loads(VERDICT.read_text())["reported"]["recovery"]
overlap = {}
for a in ARMS:
    per = [len(set(cols[a][b].tolist()) & set(cols["E"][b].tolist())) for b in range(2)]
    overlap[a] = {"per_block": per, "total": sum(per)}
print("CHECK overlap with the agent's 128 (recomputed | verdict reported.recovery | READ_e2 per block):")
for a in ARMS:
    v = verdict.get(f"{a}_and_E", "-")
    print(f"  {a:5s} {overlap[a]['total']:4d} per block {overlap[a]['per_block']} | verdict {v} | READ {EXP_BLOCK.get(a, '-')}")
for a, e in EXP_TOTAL.items():
    assert overlap[a]["total"] == e == verdict[f"{a}_and_E"], (a, overlap[a], e)
for a, e in EXP_BLOCK.items():
    assert overlap[a]["per_block"] == e, (a, overlap[a], e)

# 3. Summed squared projection (u . W[:, n])^2: D's 64 hold the maximum any 64 can; E's share of it; the shared columns' share of E's.
shares = {"D_of_max": [], "E_of_max": [], "shared_of_E": []}
for b in range(2):
    sq = up[b] ** 2
    smax = np.sort(sq)[-64:].sum()
    e, d = set(cols["E"][b].tolist()), set(cols["D"][b].tolist())
    s = lambda idx: sq[sorted(idx)].sum()
    shares["D_of_max"].append(round(float(s(d) / smax), 4))
    shares["E_of_max"].append(round(float(s(e) / smax), 4))
    shares["shared_of_E"].append(round(float(s(e & d) / s(e)), 4))
print(f"CHECK share of summed squared projection, D's 64 of the maximum any 64 can hold: {shares['D_of_max']} (expected [1.0, 1.0])")
print(f"CHECK E's 64 of that maximum: {shares['E_of_max']} (READ_e2 item 19: {EXP_E_SHARE_OF_MAX})")
print(f"CHECK the columns E shares with D, of E's own sum: {shares['shared_of_E']} (READ_e2 item 19: {EXP_SHARED_SHARE_OF_E})")
assert shares["D_of_max"] == [1.0, 1.0]
assert np.allclose(shares["E_of_max"], EXP_E_SHARE_OF_MAX, atol=0.005), shares
assert np.allclose(shares["shared_of_E"], EXP_SHARED_SHARE_OF_E, atol=0.0005), shares

# 4. Chance overlap: a uniform random k-set per block against the agent's 64 per block, exact (hypergeometric, two blocks summed).
chance = {k: two_block_chance(k) for k in (16, 64, 256)}
print(f"CHECK chance overlap of uniform random columns with the agent's 128, exact, mean [2.5%, 97.5%]: "
      + "; ".join(f"{2 * k} columns {c['mean']} [{c['lo']}, {c['hi']}]" for k, c in chance.items()))
print(f"  the bank's own random 64 per block share {overlap['R']['total']} (per block {overlap['R']['per_block']})")
v = verdict["null"]
print(f"  the verdict's recovery line: {v['mean']} [{v['lo']}, {v['hi']}] of {v['of']} (SPEC_instruments.md section 4.3, recovery row)")
print("  NOTE that line is a different quantity: SPEC1's index-matched count of loop neurons inside the top 1 percent by |abar| "
      "(studies/alwayson/results/read/READ_alwayson.md, line 48), not the overlap of random columns with the agent's set. "
      "The page uses the exact chance overlap above.")

# 5. Where each rule's cut falls (midpoint between the last chosen and the first unchosen score), for the boundary lines.
cut = []
for b in range(2):
    c = {}
    for a, k in (("D", 64), ("A", 64), ("P16", 16), ("P64", 64), ("P256", 256)):
        s = np.sort(rerank[a](b))[::-1]
        c[a] = float(f"{(s[k - 1] + s[k]) / 2:.5g}")
    cut.append(c)
print(f"cuts per block: {cut}")

# 6. Two sample columns per block: one chosen by both the agent and the direction-only rule, one chosen by the agent only.
for b in range(2):
    e, d = set(cols["E"][b].tolist()), set(cols["D"][b].tolist())
    both, only = max(e & d, key=lambda n: abs(up[b][n])), max(e - d, key=lambda n: abs(da[b][n]))
    for tag, n in (("agent and direction-only", both), ("agent only", only)):
        print(f"SAMPLE block {BLOCKS[b]} column {n} ({tag}): projection {up[b][n]:+.5f}, firing difference {da[b][n]:+.5f}")

data = {
    "model": "Qwen/Qwen3.5-0.8B",
    "matrix": "mlp.down_proj.weight [1024, 3584]",
    "n_cols": N,
    "blocks": [{"name": BLOCKS[b], "u_proj": sig5(up[b]), "delta_a": sig5(da[b]),
                "cols": {a: sorted(cols[a][b].tolist()) for a in ARMS}, "cut": cut[b]} for b in range(2)],
    "chance": {str(k): v for k, v in chance.items()},
    "shares": shares,
}
out = HERE / "data.js"
out.write_text("// Written by extract.py from results/e2/1/rank/rankings.npz. Do not edit by hand.\nwindow.COLS_DATA = "
               + json.dumps(data, separators=(",", ":")) + ";\n")
print(f"wrote {out} ({out.stat().st_size:,} bytes)")
