"""Sample check for the different-model read of SPEC5 amendment 5b: three live cases opened from the banks.

    python3 studies/reuse/results/dating/read/samples_read.py > studies/reuse/results/dating/read/samples_read.txt

Case A: the first live primary case (items order) with a doubling pair ending at t_b.
Case B: the first live fresh case with no doubling pair.
Case C: the first live case with b_act = T_0.
Per case: r_J, r_O, raw means, s_P(t) (5b median), validity, J's and the scale contexts' token ids, the T_15 banked prompt of J's first
context, and checks that the npz contexts are the items' and that the scored mean is the mean of the bank's a_P.
"""
import json
import pathlib

import numpy as np

R = pathlib.Path(__file__).resolve().parents[3]
items = json.loads((R / "inputs/dating_items.json").read_text())
cases = items["cases"]
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
V5 = {r["job"]: r for r in json.loads((R / "results/dating/amend5b/verdict_dating.json").read_text())["cases"]}
prompts = {}
for line in (R / "results/dating/1/t15/samples/prompts.jsonl").read_text().split("\n"):
    if not line:
        continue
    p = json.loads(line)
    prompts.setdefault((p["job"], p["side"]), []).append(p)


def a_P(z, pole):
    s = 1.0 if pole[-1] == "+" else -1.0
    g, u = z["gP"].astype(np.float64), z["uP"].astype(np.float64)
    return s * (g / (1.0 + np.exp(-g))) * u


def open_case(c):
    nJ = len(c["J_tok"])
    mJ, mO, S, aJ0 = np.zeros(16), np.zeros(16), np.zeros(16), []
    for t in range(16):
        z = np.load(R / f"results/dating/1/t{t:02d}/dating/{c['pole']}__c{c['c']}.npz")
        assert z["tok"].tolist() == c["J_tok"] + c["O_tok"] and str(z["t"]) == f"T_{t}"
        a = a_P(z, c["pole"])
        assert np.allclose(a, z["aP"], rtol=1e-12, atol=0)
        mJ[t], mO[t] = a[:nJ].mean(), a[nJ:].mean()
        aJ0.append(a[0])
        zs = np.load(R / f"results/dating/2/t{t:02d}/scale/{c['pole']}.npz")
        assert zs["tok"].tolist() == c["scale_tok"]
        S[t] = np.median(a_P(zs, c["pole"]))
    valid = S > 0.01 * S[15]
    rJ = np.where(valid, mJ / np.where(valid, S, 1), np.nan)
    rO = np.where(valid, mO / np.where(valid, S, 1), np.nan)
    return mJ, mO, S, valid, rJ, rO, aJ0


def pairs_of(rJ, valid):
    return [t for t in range(15) if valid[t] and valid[t + 1] and rJ[t] > 0 and rJ[t + 1] >= 2 * rJ[t] and rJ[t + 1] >= 0.1]


def b_act_of(rJ, valid):
    vt = np.flatnonzero(valid)
    return int(vt[np.argmax(rJ[vt] >= 0.5 * np.nanmax(rJ[vt]))])


live = [c for c in cases if not cancelled[c["job"]]]
opened = {c["job"]: open_case(c) for c in live}
pick = {}
for c in live:
    mJ, mO, S, valid, rJ, rO, _ = opened[c["job"]]
    pr, ba = pairs_of(rJ, valid), b_act_of(rJ, valid)
    if "A" not in pick and c["set"] == "primary" and (c["birth"] - 1) in pr:
        pick["A"] = c
    if "B" not in pick and c["set"] == "fresh" and not pr:
        pick["B"] = c
    if "C" not in pick and ba == 0:
        pick["C"] = c
fmt = lambda xs: "[" + ", ".join("nan" if not np.isfinite(x) else f"{x:.3f}" for x in xs) + "]"
for lab in ("A", "B", "C"):
    c = pick[lab]
    mJ, mO, S, valid, rJ, rO, aJ0 = opened[c["job"]]
    v = V5[c["job"]]
    print(f"=== case {lab}: {c['job']} set {c['set']} birth T_{c['birth']} (t_b-1 T_{c['t_before']}), n_J {len(c['J_tok'])}, n_O {len(c['O_tok'])}")
    print("  s_P(t) 5b median      ", fmt(S))
    print("  s_P(t) harvest bank   ", fmt([c["s_P"][f"T_{t}"] for t in range(16)]))
    print("  valid                 ", [int(x) for x in valid])
    print("  mean a_P on J         ", fmt(mJ))
    print("  mean a_P on O*        ", fmt(mO))
    print("  r_J                   ", fmt(rJ))
    print("  r_O                   ", fmt(rO))
    print("  a_P on J's first context", fmt(aJ0))
    pr, ba = pairs_of(rJ, valid), b_act_of(rJ, valid)
    print(f"  doubling pairs (first checkpoint) {pr}; b_act T_{ba}; |b_act - t_b| = {abs(ba - c['birth'])}; "
          f"D2 ratios r_J {rJ[c['birth']] / rJ[c['birth'] - 2]:.3f}, r_O {rO[c['birth']] / rO[c['birth'] - 2]:.3f}")
    same = (np.allclose(np.array(v["r_J"], float)[valid], rJ[valid], rtol=0, atol=1e-12) and v["doubling_pairs"] == pr and v["b_act"] == ba)
    print(f"  verdict's per-case record equal to this read: {same}")
    print(f"  J tokens {c['J_tok']}; J ranks among the 50 {c['J_ranks']}")
    print(f"  O* ranks among the 50 {c['O_ranks']}")
    print(f"  scale tokens (50) {c['scale_tok']}")
    print(f"  J and O* inside the 50 scale contexts: {set(c['J_tok']) <= set(c['scale_tok']) and set(c['O_tok']) <= set(c['scale_tok'])}")
    for side in ("J", "O"):
        for p in prompts.get((c["job"], side), [])[:1]:
            print(f"  T_15 banked prompt, side {side}, tok {p['tok']} (in items: {p['tok'] in (c['J_tok'] if side == 'J' else c['O_tok'])}), n_tokens {p['n_tokens']}, "
                  f"marked token {p['marked_token']!r}; last 160 characters: {p['prompt'][-160:]!r}")
    print()
