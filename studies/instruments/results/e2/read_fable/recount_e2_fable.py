"""Coordinator's independent recount of E2's rules from the banked generations (rep share per arm, paired over problems)."""
import json, glob, os, random, sys
root = sys.argv[1]  # dir holding gen_<arm>/generations/<arm>.jsonl across the three manifests (merged locally)
arms = ["base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL"]
rep = {}
for a in arms:
    fs = glob.glob(f"{root}/*/gen_{a}/generations/{a}.jsonl")
    if not fs: print("missing arm", a); continue
    rows = [json.loads(l) for l in open(fs[0])]
    rep[a] = {r["problem_index"]: (1.0 if r["rep"] else 0.0, r.get("onset_first"), r.get("accuracy"), r.get("cut")) for r in rows}
    print(f"{a}: n {len(rows)} rep {sum(v[0] for v in rep[a].values())/len(rows):.3f} cut {sum(1 for v in rep[a].values() if v[3])/len(rows):.3f} acc {sum(1 for v in rep[a].values() if v[2])/len(rows):.3f}")
P = sorted(set.intersection(*(set(rep[a]) for a in rep)))
print("paired problems", len(P))
def R(a): return [rep["base"][p][0] - rep[a][p][0] for p in P]
m = lambda x: sum(x)/len(x)
rng = random.Random(0)
def boot(f, n=2000):
    out = []
    for _ in range(n):
        idx = [rng.randrange(len(P)) for _ in P]; out.append(f(idx))
    out.sort(); return out[int(0.025*n)], out[int(0.975*n)-1]
for a in arms:
    if a in rep and a != "base":
        d = R(a); lo, hi = boot(lambda idx: m([d[i] for i in idx])); print(f"R_{a} = {m(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
if all(a in rep for a in ("E","P64","D","A")):
    dE, dP, dD, dA = R("E"), R("P64"), R("D"), R("A")
    q = boot(lambda idx: m([dP[i] for i in idx]) / m([dE[i] for i in idx])); print(f"R2 Q = R_P64/R_E {m(dP)/m(dE):.3f} [{q[0]:.3f}, {q[1]:.3f}] (line 0.8)")
    d3 = [dP[i] - max(m(dD), m(dA)) for i in range(len(P))]  # paired against the better single factor (by its mean)
    best = "D" if m(dD) >= m(dA) else "A"; dB = dD if best == "D" else dA
    x = [dP[i] - dB[i] for i in range(len(P))]; b = boot(lambda idx: m([x[i] for i in idx])); print(f"R3 D = R_P64 - R_{best} {m(x):+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] (line 0.05)")
    y = [dE[i] - dD[i] for i in range(len(P))]; b = boot(lambda idx: m([y[i] for i in idx])); print(f"R4 D = R_E - R_D {m(y):+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] (below 0.05 direction suffices; above 0.10 refuted)")
if all(a in rep for a in ("R_KL","R_norm")):
    z = [rep["R_norm"][p][0] - rep["R_KL"][p][0] for p in P]; b = boot(lambda idx: m([z[i] for i in idx])); print(f"R6 D = R_KL - R_norm {m(z):+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] (above 0 holds)")
