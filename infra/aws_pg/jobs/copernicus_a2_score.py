"""CO-A2 scoring — the §6.2 decision procedure over the artifacts `copernicus_a2.py` banked.

CPU-only and separate from the training job on purpose: the fit, the prediction intervals and the
permutation test are cheap and iterating on them must never cost GPU time. It takes the producer's
prefix as an ARGUMENT and asserts on an empty dependency (M-D99), and it re-reads thresholds.json
by hash so the admissibility band it scores against is provably the one frozen before any ladder
arm's delivery was read.

Also fills the CO-B3 (item 24) depth gate from the per-layer rows the training job banked.

    pg run infra.aws_pg.jobs.copernicus_a2_score \
        --args "--a2-s3 s3://.../results/copernicus_a2/out --thresholds-sha256 <sha>" \
        --no-weights --type r7i.2xlarge --s3-prefix results/copernicus_a2_score --budget-min 30
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np

from infra.pg import copernicus_core as C

ARM = "CO-A2"
QUEUE_ITEM = "86"
WAVE = "W0"
BANK = "core32"
INTERIOR = tuple(range(1, 17))          # §6.3 CO-B3: interior = L1..L16
BOUNDARY_HI = 17                        # boundary = {L0, L17}; the depth gate reads L17
PHI_LOW, PHI_HIGH = 0.25, 0.75          # §2.2 REPORTING bands only, never CI gates


def fetch(a2_s3: str, dest: pathlib.Path):
    assert a2_s3.startswith("s3://"), f"--a2-s3 must be an s3 uri, got {a2_s3!r}"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", a2_s3, str(dest), "--region", "us-east-1"], check=True)
    main_j = dest / "copernicus_a2.json"
    assert main_j.exists(), f"A2 dependency empty at {a2_s3}"
    rep = json.loads(main_j.read_text())
    assert rep.get("rows"), "A2 artifact carries no rows — nothing to score"
    return rep, dest


def by_arm(rows):
    d = {}
    for r in rows:
        d.setdefault(r["arm"], []).append(r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--a2-s3", required=True)
    ap.add_argument("--thresholds-sha256", required=True)
    ap.add_argument("--mq2-anchor-s3",
                    default="s3://pg-lineage-769063704696/results/mercator_mq2/out/M-Q_stage2_result.json")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rep_a2, dest = fetch(a.a2_s3, out / "_a2")
    thr = C.load_thresholds(dest / "thresholds.json", a.thresholds_sha256)
    rows = rep_a2["rows"]
    arms = by_arm(rows)
    assert "unrotated" in arms and "hadamard" in arms, sorted(arms)

    exp = C.Expectations(dest / "copernicus_expectations.jsonl")
    at = C.Atlas(out, arm=ARM, run_id="copernicus_a2_score", wave=WAVE, queue_item=QUEUE_ITEM,
                 expected_ref=exp.require(ARM, "primary"))
    gates = C.Gates(out)
    rep = {"object": "copernicus_a2_score_v1", "arm": ARM, "program": C.PROGRAM,
           "a2_s3": a.a2_s3, "thresholds_sha256": a.thresholds_sha256,
           "provenance": C.provenance(), "utc": C.utc_now()}

    # ---- §6.2.1 anchor recompute -------------------------------------------------------
    anchor = json.loads(subprocess.run(
        ["aws", "s3", "cp", a.mq2_anchor_s3, "-", "--region", "us-east-1"],
        check=True, capture_output=True, text=True).stdout)
    anc_rows = [r for r in anchor["rows"] if r["bank"] == BANK]
    anc = {g: [r["delivery_ratio"] for r in anc_rows if r["gauge"] == g]
           for g in ("unrotated", "hadamard")}
    got = {g: [s["delivery_net"][BANK] for s in arms[g]] for g in ("unrotated", "hadamard")}
    anchor_ok = True
    anchor_detail = {}
    for g in ("unrotated", "hadamard"):
        lo, hi = min(anc[g]), max(anc[g])              # §9.1c: seed-band = band over ALL banked seeds
        span = hi - lo
        ok = all(lo - span <= v <= hi + span for v in got[g])
        anchor_detail[g] = {"banked_band": [lo, hi], "recomputed": got[g], "ok": bool(ok),
                            "band": "banked seed range, widened by its own width"}
        anchor_ok = anchor_ok and ok
    gates.record("a2_anchor_recompute", bool(anchor_ok), **{k: v for k, v in anchor_detail.items()})
    rep["anchor"] = {**anchor_detail, "ok": bool(anchor_ok), "s3": a.mq2_anchor_s3}

    # ---- §6.2.3 admissibility, and the positive control that must FAIL on hadamard -----
    disp_band = thr["admissibility"]["dispersion_band"]
    lev_band = thr["admissibility"]["leverage_share_band"]
    sp_band = thr["admissibility"]["spearman_band"]

    def admissible(arm_name):
        """§6.2.3 — all three axis-aligned v̂ statistics inside the reference arm's OWN spread.
        Every bound is read from the frozen file; nothing is invented here."""
        st = arms[arm_name]
        disp = [s["vhat"]["dispersion_core_mean"] for s in st]
        lev = [s["vhat"]["leverage_share_core_mean"] for s in st]
        sp = [s["vhat"]["spearman_mean"] for s in st if s["vhat"]["spearman_mean"] is not None]
        d_ok = all(disp_band["lo"] <= x <= disp_band["hi"] for x in disp)
        l_ok = all(lev_band["lo"] <= x <= lev_band["hi"] for x in lev)
        s_ok = (not sp) or all(x >= sp_band["lo"] for x in sp)
        return {"ok": bool(d_ok and l_ok and s_ok), "dispersion": disp, "leverage_share": lev,
                "spearman": sp, "dispersion_ok": d_ok, "leverage_ok": l_ok, "spearman_ok": s_ok,
                "bands": {"dispersion": [disp_band["lo"], disp_band["hi"]],
                          "leverage_share": [lev_band["lo"], lev_band["hi"]],
                          "spearman_lo": sp_band["lo"]}}

    adm = {name: admissible(name) for name in arms}
    hadamard_fails = not adm["hadamard"]["ok"]
    gates.record("a2_vhat_gate_fails_on_hadamard", bool(hadamard_fails), **adm["hadamard"],
                 band=("the composite denominator-intactness gate MUST fail on the rotated arm; "
                       "a validity gate that cannot fail is a defect (§6.5)"))
    rep["admissibility"] = adm
    if not hadamard_fails:
        rep["verdict"] = C.VOID_INSTRUMENT
        rep["verdict_reason"] = ("§6.2.3 positive control: the v-hat admissibility gate did NOT "
                                 "fail on hadamard, so it cannot discriminate and no admissibility "
                                 "claim ships")
        (out / "copernicus_a2_score.json").write_text(json.dumps(rep, indent=2, default=float))
        at.close()
        print(f"COPERNICUS_A2_SCORE_OK verdict={C.VOID_INSTRUMENT} (gate cannot fail)", flush=True)
        return

    # ---- ladders: bracketing, fit, prediction interval ---------------------------------
    had_ppl = float(np.mean([s["ppl"] for s in arms["hadamard"]]))
    unr_S = {k: float(np.mean([s[k] for s in arms["unrotated"]])) for k in ("S_net", "S_path")}
    had_S = {k: float(np.mean([s[k] for s in arms["hadamard"]])) for k in ("S_net", "S_path")}
    release_gap = {k: abs(had_S[k] - unr_S[k]) for k in ("S_net", "S_path")}

    # VOID-FOR-CONFOUND: an arm whose whole eight-bank battery rose together is a global-motion
    # artifact and is removed BEFORE anything else is evaluated (§6.2.4 branch 1).
    unr_delivery = {b: float(np.mean([s["delivery_net"][b] for s in arms["unrotated"]]))
                    for b in rep_a2["banks"]}
    void_confound = [n for n in arms if n not in ("unrotated",)
                     and C.whole_battery_rose(
                         {b: float(np.mean([s["delivery_net"][b] for s in arms[n]]))
                          for b in rep_a2["banks"]}, unr_delivery)]
    rep["void_for_confound"] = void_confound

    ladders = {}
    for mech in ("lr", "noise"):
        pts = [s for n, st in arms.items() for s in st
               if s["kind"] == mech and n not in void_confound]
        pts += [s for s in arms["unrotated"]]          # the reference is a point on every ladder
        names = sorted({s["arm"] for s in pts})
        adm_names = [n for n in names if adm[n]["ok"]]
        pts = [s for s in pts if s["arm"] in adm_names]
        ppls = [s["ppl"] for s in pts]
        brackets = bool(pts and min(ppls) <= had_ppl <= max(ppls))
        entry = {"mechanism": mech, "arms": names, "admissible_arms": adm_names,
                 "n_points": len(pts), "ppl_range": [min(ppls), max(ppls)] if pts else None,
                 "hadamard_ppl": had_ppl, "brackets": brackets}
        if len(pts) >= 4 and brackets:
            for key in ("S_net", "S_path"):
                pi = C.linear_prediction_interval([s["ppl"] for s in pts],
                                                  [s[key] for s in pts], x0=had_ppl)
                entry[key] = {**pi, "hadamard": had_S[key],
                              "above": bool(had_S[key] > pi["pi_hi"]),
                              "inside": bool(pi["pi_lo"] <= had_S[key] <= pi["pi_hi"])}
            # §2.2 precision floor: a PI wider than the effect it must adjudicate cannot decide.
            entry["pi_ok"] = bool(entry["S_net"]["half_width"] <= release_gap["S_net"])
        else:
            entry["pi_ok"] = False
            entry["reason"] = ("fewer than 4 admissible points" if len(pts) < 4
                               else "ladder does not bracket hadamard's ppl")
        entry["admissible"] = bool(adm_names)
        ladders[mech] = entry
        print(f"[a2-score] ladder {mech}: n={entry['n_points']} brackets={brackets} "
              f"pi_ok={entry['pi_ok']}", flush=True)

    # ---- seed layer: exact 3-vs-3 permutation vs the nearest-ppl admissible arm --------
    cands = [n for n in arms if n not in ("unrotated", "hadamard") and adm[n]["ok"]
             and n not in void_confound]
    perm = {"complete_separation": False, "note": "no admissible comparator arm"}
    if cands:
        near = min(cands, key=lambda n: abs(float(np.mean([s["ppl"] for s in arms[n]])) - had_ppl))
        perm = C.exact_permutation_p([s["S_net"] for s in arms["hadamard"]],
                                     [s["S_net"] for s in arms[near]])
        perm["comparator"] = near
    rep["permutation"] = perm

    vd = C.a2_verdict({"anchor_ok": anchor_ok, "ladders": ladders, "permutation": perm,
                       "void_for_confound": void_confound})
    rep["verdict"] = vd["verdict"]
    rep["verdict_detail"] = vd
    rep["ladders"] = ladders
    rep["release"] = {"unrotated_S": unr_S, "hadamard_S": had_S, "gap": release_gap,
                      "phi_reporting_band": [PHI_LOW, PHI_HIGH],
                      "note": "phi bands are REPORTING only, never CI gates (§2.2)"}
    gates.record("a2_primary", vd["verdict"] == C.A2_MECHANISM_CLEAN, verdict=vd["verdict"],
                 surviving=vd.get("surviving", []), hadamard_S=had_S, unrotated_S=unr_S,
                 band="per-ladder 95% prediction interval at hadamard's own ppl (§2.2)")

    # ---- ladder-shape row: mandatory whichever verdict lands (§6.2.5) -------------------
    rep["ladder_shape"] = [{"arm": s["arm"], "kind": s["kind"], "seed": s["seed"], "ppl": s["ppl"],
                            "S_net": s["S_net"], "S_path": s["S_path"],
                            "core_delivery": s["delivery_net"][BANK],
                            "admissible": adm[s["arm"]]["ok"]} for s in rows]

    # ---- CO-B3 (item 24): the depth gate, from the per-layer rows ----------------------
    pl_path = dest / "a2_per_layer_rows.json"
    if pl_path.exists():
        pl = json.loads(pl_path.read_text())
        core_pl = [r for r in pl if r["bank"] == BANK]
        def dl(arm_name, seed, L):
            hit = [r["delivery_ratio"] for r in core_pl
                   if r["arm"] == arm_name and r["seed"] == seed and r["layer"] == L]
            return hit[0] if hit and hit[0] is not None else None
        seeds = sorted({r["seed"] for r in core_pl})
        per_seed_counts = []
        for sd in seeds:
            l17 = dl("hadamard", sd, BOUNDARY_HI)
            u17 = dl("unrotated", sd, BOUNDARY_HI)
            if l17 is None or u17 is None:
                continue
            rel17 = l17 - u17
            n_above = 0
            for L in INTERIOR:
                h, u = dl("hadamard", sd, L), dl("unrotated", sd, L)
                if h is not None and u is not None and (h - u) > rel17:
                    n_above += 1
            per_seed_counts.append(n_above)
        depth_fires = bool(per_seed_counts and all(c >= 12 for c in per_seed_counts))
        gates.record("b3_depth_nonuniform", depth_fires, per_seed_interior_above_L17=per_seed_counts,
                     n_interior=len(INTERIOR), required="=>12 of 16 in ALL seeds",
                     band="sign-test construction; no seed bootstrap at n=3",
                     prediction="release strong interior, weak L17 (§11, mid)")
        rep["b3"] = {"per_seed_interior_above_L17": per_seed_counts, "fires": depth_fires}
        at.add("b3_interior_release_count", value=float(np.mean(per_seed_counts))
               if per_seed_counts else 0.0, bank_id=BANK, n=len(per_seed_counts),
               flags={"rider": "CO-B3 (item 24)", "per_seed": per_seed_counts})

    (out / "copernicus_a2_score.json").write_text(json.dumps(rep, indent=2, default=float))
    at.close()
    at.to_parquet()
    print("=" * 78, flush=True)
    print(f"COPERNICUS_A2_SCORE_OK verdict={vd['verdict']} surviving={vd.get('surviving')} "
          f"void_for_confound={void_confound}", flush=True)


if __name__ == "__main__":
    main()
