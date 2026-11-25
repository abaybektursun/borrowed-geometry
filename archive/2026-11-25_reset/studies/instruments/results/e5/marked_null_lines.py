"""The marked-token null lines of E6 (pre-registered 2026-11-04 13:40 CST): cross/own under the marked-token write on E1's 56 pairs
(E5's T2 bank), median and plain 95th percentile, unexcluded and excluded. Reproduces results/e5/marked_null_lines.json."""
import numpy as np, glob, statistics as st, sys, json
sys.path.insert(0, "."); from infra.pg import reuse_ablate as RA
files=[f for f in sorted(glob.glob("studies/instruments/results/e5/1/t12/e5/**/*.npz", recursive=True)) if "J_arms" in np.load(f, allow_pickle=True).files]
def fall(z, arm): i=list(z["J_arms"]).index(arm); return RA.job_fall(z["J_a_before"], z["J_a_after"][i])["mean"]
out={}
for e, name in (("u","marked_null_unexcluded"),("e","marked_null_excluded")):
    rs=[]
    for f in files:
        z=np.load(f, allow_pickle=True); c=fall(z, f"marked__cross_{e}"); o=fall(z, f"marked__own_{e}"); rs.append(c/o if o>0 else np.nan)
    rs=[r for r in rs if np.isfinite(r)]; out[name]={"median": st.median(rs), "p95": float(np.percentile(rs,95)), "n": len(rs)}
print(json.dumps(out, indent=1))
