"""The FULL CO-A1 reading, recomputed from the banked per-window rows — whatever the verdict.

§6.1.4 requires that when the decisive k falls, "BOTH readings are journaled"; §6.1.5 branch 5
requires the full ordering with CIs; §5 forbids a maximum travelling without its distribution. On a
VOID-INSTRUMENT path the job stops before computing the decisive-k contrasts, so this recovers them
from the artifact instead of re-running two GPU-hours to obtain a table that is already implied by
the banked data.

It changes NO decision. The verdict stands as the job recorded it; this only prints the ordering,
the contrasts and their paired CIs at every k, so a reader can see what the run saw.

    PYTHONPATH=. python3 scripts/copernicus_a1_reading.py --prefix copernicus_a1
"""
import argparse
import json
import subprocess

import numpy as np

from infra.pg import copernicus_core as C

BUCKET = "pg-lineage-769063704696"
ADJUDICATED = ("core", "anti", "topenergy")


def s3_json(uri):
    r = subprocess.run(["aws", "s3", "cp", uri, "-", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="copernicus_a1")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    d = s3_json(f"s3://{BUCKET}/results/{a.prefix}/out/copernicus_a1.json")
    assert d is not None, f"no artifact at results/{a.prefix}/out/copernicus_a1.json"
    assert "C" in d, "artifact has no C half yet — the run has not reached the confirmation pass"

    C_arms = d["C"]["arms"]
    C2_arms = d.get("C2", {}).get("arms", {})
    allC = {**C_arms, **C2_arms}
    pw = {n: np.asarray(v["per_window"]) for n, v in allC.items() if "per_window" in v}
    k_grid = d["k_grid"]
    n_rand = len([n for n in C_arms if n.startswith("random") and n.endswith(f"/{k_grid[0]}")])

    out = {"prefix": a.prefix, "verdict_as_recorded": d.get("verdict"),
           "decisive_k_used": d.get("decisive_k_used"),
           "clean_ppl_C": d["C"]["clean_ppl"], "n_windows_C": d["C"]["n_windows"],
           "saturation_flags": d.get("saturation_flags"), "per_k": {}}

    print(f"prefix={a.prefix} verdict_as_recorded={d.get('verdict')} "
          f"decisive_k_used={d.get('decisive_k_used')} clean_ppl_C={d['C']['clean_ppl']:.4f}")
    print(f"{'k':>5} {'bank':<12} {'dNLL':>9} {'ppl':>12} {'sat':>4}  {'vs random: point [95% CI]':>34}")
    for k in k_grid:
        rand_arms = [f"random{i}/{k}" for i in range(n_rand) if f"random{i}/{k}" in pw]
        rand_avg = np.mean([pw[n] for n in rand_arms], axis=0) if rand_arms else None
        row = {}
        for b in ADJUDICATED:
            name = f"{b}/{k}"
            if name not in allC:
                continue
            arm = allC[name]
            ci = (C.paired_log_ratio_ci(pw[name], rand_avg, seed=a.seed)
                  if rand_avg is not None else None)
            row[b] = {"dnll": arm["dnll"], "ppl": arm["ppl"], "cap_sat": arm["cap_sat"],
                      "vs_random": ci}
            s = f"[{ci['lo']:+.4f},{ci['hi']:+.4f}]" if ci else "n/a"
            print(f"{k:>5} {b:<12} {arm['dnll']:>+9.4f} {arm['ppl']:>12.3f} "
                  f"{'SAT' if arm['cap_sat'] else '':>4}  {(ci['point'] if ci else 0):>+9.4f} {s:>22}")
        # the pairwise orderings the verdict clauses read, computed at EVERY k
        for x, y in (("core", "topenergy"), ("core", "anti"), ("anti", "core")):
            nx, ny = f"{x}/{k}", f"{y}/{k}"
            if nx in pw and ny in pw:
                row[f"{x}_minus_{y}"] = C.paired_log_ratio_ci(pw[nx], pw[ny], seed=a.seed)
        out["per_k"][str(k)] = row

    st2 = d.get("stage2") or {}
    if st2:
        sd_dim = st2.get("set_difference_dim")
        pairs = [(f"core_minus_topenergy/{sd_dim}", f"topenergy_minus_core/{sd_dim}")]
        for nx, ny in pairs:
            if nx in pw and ny in pw:
                out["set_difference"] = {
                    "dim": sd_dim,
                    "core_minus_te_dnll": allC[nx]["dnll"], "te_minus_core_dnll": allC[ny]["dnll"],
                    "contrast": C.paired_log_ratio_ci(pw[nx], pw[ny], seed=a.seed)}
                print(f"\nset difference (dim {sd_dim}): core-te dNLL={allC[nx]['dnll']:+.4f} "
                      f"te-core dNLL={allC[ny]['dnll']:+.4f} "
                      f"contrast={out['set_difference']['contrast']['point']:+.4f} "
                      f"[{out['set_difference']['contrast']['lo']:+.4f},"
                      f"{out['set_difference']['contrast']['hi']:+.4f}]")
        kb = st2.get("k_b")
        if kb and f"kb_topenergy/{kb}" in pw and f"core/{d.get('decisive_k', 128)}" in pw:
            ci = C.paired_log_ratio_ci(pw[f"core/{d.get('decisive_k', 128)}"],
                                       pw[f"kb_topenergy/{kb}"], seed=a.seed)
            out["equal_energy"] = {"k_b": kb, "k_b_energy_D": st2.get("k_b_energy_D"),
                                   "core_energy_D": st2.get("core_energy_D"), "contrast": ci}
            print(f"equal-ENERGY (k_b={kb}): core - kb_topenergy = {ci['point']:+.4f} "
                  f"[{ci['lo']:+.4f},{ci['hi']:+.4f}]")

    # §6.1.7's SCORED small-k gate lives inside the branch a VOID skips, so on that path the §11
    # prediction loses its verdict slot entirely. Every quantity it needs is banked — the
    # set-difference arm, its matched-DIMENSION null draws, and the frozen margin — so recompute it
    # here rather than leave a pre-registered gate unscored.
    thr_doc = s3_json(f"s3://{BUCKET}/results/{a.prefix}/out/thresholds.json")
    if thr_doc and st2:
        thr = thr_doc["thresholds"]
        sdim = st2.get("small_k_set_difference_dim")
        arm_name = f"core_minus_topenergy_smallk/{sdim}"
        rnd = [f"randdim_sd_small{i}/{sdim}" for i in range(n_rand)
               if f"randdim_sd_small{i}/{sdim}" in pw]
        mkey, bkey = f"sd_small_dim{sdim}", f"sd_small_dim{sdim}"
        if arm_name in pw and rnd and mkey in thr.get("margins", {}):
            ci = C.paired_log_ratio_ci(pw[arm_name], np.mean([pw[n] for n in rnd], axis=0),
                                       seed=a.seed)
            m_sup = thr["margins"][mkey]["m_sup"]
            fired = C.ci_separated(ci, m_sup)
            out["small_k_gate"] = {
                "k": 8, "realised_dim": sdim, "dnll": allC[arm_name]["dnll"],
                "contrast_vs_matched_dim_random": ci, "m_sup": m_sup, "fires": bool(fired),
                "band": thr["bands"][bkey]["construction"],
                "prediction": "fires — a residual sink-specific component at small k (§11, low-mid)",
                "note": ("recomputed from banked per-window rows because the in-job gate is inside "
                         "the branch a VOID verdict skips; the rule and margin are the frozen ones")}
            print(f"\n§6.1.7 small-k gate (core⊖topenergy at k=8, dim {sdim}): "
                  f"dNLL={allC[arm_name]['dnll']:+.4f} contrast={ci['point']:+.4f} "
                  f"lo95_1s={ci['lo_one_sided']:+.4f} vs m_sup={m_sup:.4f} -> FIRES={fired}")

    for n in ("scope_core", "scope_topenergy"):
        hit = [k for k in allC if k.startswith(n)]
        if hit:
            out.setdefault("scope", {})[hit[0]] = allC[hit[0]]["dnll"]
    if out.get("scope"):
        print("\nSCOPE (full residual stream):",
              {k: round(v, 4) for k, v in out["scope"].items()})

    import pathlib
    p = pathlib.Path("studies/lineage/paligemma1-pi0/research/copernicus_a1_reading.json")
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
