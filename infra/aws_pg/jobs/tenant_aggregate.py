"""TENANT aggregate — the frozen SAP applied once (spec §7, adjusted with disclosure for the
MDE-fired Wing-P closure). CPU-only, reads banks from S3.

F-placement: the 2 run members (in-core vs leverage, in-core vs random — cococap, the MDE
task), one-sided item-paired bootstrap p (registered direction in-core > control), worst of
2 seeds, BH q=0.05 at m=2 (of the 7 planned; tasks beyond the MDE never ran per the frozen
branch — disclosed, not silently shrunk).
F-mechanism m=3, categorical per the frozen discriminators; the take-revert member carries
the TN-E8 disclosure (matched-random lag reference not banked; the signature test is
sign-based and does not need it).

    python -m infra.aws_pg.jobs.tenant_aggregate --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

BUCKET = "s3://pg-lineage-769063704696/results"
N_BOOT = 10000
BOOT_SEED = 20260806
SEEDS = (1337, 1338)
MDE_PREFIX = {"incore": "tenant_mde_s{s}/out/incore",
              "leverage": "tenant_mde2_s{s}/out/leverage",
              "random": "tenant_mde2_s{s}/out/random"}
X_STEPS = ("adamw_s0", "sgd_s0", "adamw_s1", "sgd_s1")


def _pull(rel, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", f"{BUCKET}/{rel}", str(dest),
                    "--region", "us-east-1"], check=True, capture_output=True)
    return json.loads(dest.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np

    rep = {"n_boot": N_BOOT, "boot_seed": BOOT_SEED, "families": {}}

    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=1, default=str))

    cells = {(arm, s): _pull(f"{MDE_PREFIX[arm].format(s=s)}/metrics.json",
                             out / f"in/{arm}_s{s}.json")
             for arm in MDE_PREFIX for s in SEEDS}

    # ---- F-placement (m=2 of 7 planned; Wing-P closed at the MDE, disclosed) ---------------
    members = []
    for ctrl in ("leverage", "random"):
        ps, det = [], []
        for s in SEEDS:
            A = np.asarray(cells[("incore", s)]["endpoint"]["per_item"], float)
            B = np.asarray(cells[(ctrl, s)]["endpoint"]["per_item"], float)
            m = ~(np.isnan(A) | np.isnan(B))
            d = A[m] - B[m]
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
            boots = d[idx].mean(axis=1)
            p = float((1 + (boots <= 0).sum()) / (N_BOOT + 1))
            det.append({"seed": s, "d": float(d.mean()),
                        "lo95": float(np.percentile(boots, 2.5)),
                        "hi95": float(np.percentile(boots, 97.5)), "n": int(d.size), "p": p})
            ps.append(p)
        members.append({"name": f"incore_vs_{ctrl}_cococap", "p": max(ps), "seeds": det})
    bh = {}
    srt = sorted((m["p"], m["name"]) for m in members)
    k_star = sum(1 for i, (p, _) in enumerate(srt, 1) if p <= 0.05 * i / len(srt))
    for m in members:
        bh[m["name"]] = m["name"] in {n for _, n in srt[:k_star]}
    rep["families"]["F-placement"] = {
        "members": members, "m_run": 2, "m_planned": 7,
        "disclosure": "tasks beyond the MDE never ran (frozen branch 3: task-specificity)",
        "bh": bh}
    _w()

    # ---- F-mechanism (m=3, categorical per frozen discriminators) --------------------------
    X = {st: _pull(f"tenant_x_full3/out/{st}/metrics.json", out / f"in/x_{st}.json")
         for st in X_STEPS}
    adam_disp = [X[f"adamw_s{i}"]["summary"]["disp_core_over_rand_median"] for i in (0, 1)]
    sgd_disp = [X[f"sgd_s{i}"]["summary"]["disp_core_over_rand_median"] for i in (0, 1)]
    adam_grad = [X[f"adamw_s{i}"]["summary"]["grad_core_over_rand_median"] for i in (0, 1)]
    supp = all(s > 10 * a_ for s, a_ in zip(sgd_disp, adam_disp))
    lag1 = {st: {k.split("__")[2]: v[0] for k, v in X[st]["lag_autocorr"].items()}
            for st in X_STEPS}
    lag_min = min(v for d in lag1.values() for v in d.values())
    qk_means = {}
    for st in X_STEPS:
        vals = [v["mean"] for row in X[st]["qk_index"] for v in row.values()
                if isinstance(v, dict) and v.get("mean") is not None]
        qk_means[st] = float(np.mean(vals))
    rep["families"]["F-mechanism"] = {
        "adam_suppression": {"adam_disp": adam_disp, "sgd_disp": sgd_disp,
                             "adam_grad": adam_grad,
                             "kill": "SGD replicates the freeze", "kill_fired": not supp,
                             "VERDICT": "SUPPORTED" if supp else "not supported"},
        "take_revert": {"lag1": lag1, "lag1_min": lag_min,
                        "kill": "autocorr ~ matched-random (TN-E8: reference not banked; "
                                "the signature is SIGN-based — take-revert needs strongly "
                                "NEGATIVE lag-1, observed strongly positive)",
                        "VERDICT": "KILLED" if lag_min > 0.5 else "open"},
        "qk_cancel": {"qk_mean_by_run": qk_means,
                      "kill": "product motion ~ individual motion (index near 1)",
                      "VERDICT": "not supported" if min(qk_means.values()) > 0.5
                      else "supported"}}
    # censuses
    rep["census"] = {
        "q5_captured_share": {f"{arm}_s{s}": cells[(arm, s)].get("q5_captured_share")
                              for arm in MDE_PREFIX for s in SEEDS},
        "confinement_final": {f"{arm}_s{s}": (cells[(arm, s)]["confinement"][-1]
                                              if cells[(arm, s)]["confinement"] else None)
                              for arm in MDE_PREFIX for s in SEEDS},
        "ppl": {f"{arm}_s{s}": cells[(arm, s)]["ppl"] for arm in MDE_PREFIX for s in SEEDS},
        "sgd_grad_ratio_drop_exploratory": {"adam": adam_grad,
                                            "sgd": [X[f"sgd_s{i}"]["summary"]
                                                    ["grad_core_over_rand_median"]
                                                    for i in (0, 1)]}}
    _w()
    print("TENANT_AGGREGATE_OK", json.dumps(
        {m["name"]: round(m["p"], 4) for m in members}
        | {k: v["VERDICT"] for k, v in rep["families"]["F-mechanism"].items()}), flush=True)


if __name__ == "__main__":
    main()
