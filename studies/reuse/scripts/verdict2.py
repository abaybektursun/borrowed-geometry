"""REUSE amendment 2 verdict (studies/reuse/SPEC2.md §3, §5). Offline, NumPy only, on the amend2 bank and the primary bank.

    python3 studies/reuse/scripts/verdict2.py --amend2-run studies/reuse/results/amend2/<n>
    python3 studies/reuse/scripts/verdict2.py --dry-run-s3 --out <scratch>      (SPEC2 §3 dry run: the B1 reader on the S3 bank at T_15)
    failing inputs, each must make the verdict fail: --shuffle-planted (room-b) | --swap own rj (the positive control, R_J in place of own)

Banks. The amend2 bank: <amend2-run>/t15 (stage amend2, arm set amend2_t15) and <amend2-run>/t<nn> for every birth checkpoint in the items (arm set
amend2_birth). The primary bank: <primary-run>/t15 and t<nn>, read through verdict.py's reader (every fall, I, s and cancel flag recomputed from
falls/*.npz and equal to metrics.json within 1e-6). S3: <s3-run>/t15 for the T_15 planted reference and the 15 splits S3 read at T_15. Before any
number, every amend2 load must say stage amend2, the right arm set, status done, the items' and setting's sha256, and hold every unit and arm SPEC2 §3
names; otherwise the script stops with exit 4 and writes nothing. Every amend2 fall and I is recomputed from its npz and must equal metrics.json.
Live = live at that load in the primary bank (SPEC §2 cancel rule). Bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0, 95%
percentile; the planted reference at birth over pairs within tercile.
  B1  planted reference at birth: every pair's full-side I (cross D(side 2) / own D(side 1), read on side 1) at every birth load. Weights: each birth
      load carries the primary set's live-job count there, each tercile its share of the primary jobs (one third each). Point: the sum over terciles
      of share x the weighted median within the tercile; 95th percentile over all (pair, load) with weight share / pairs in tercile x load count.
      Weighted quantiles are the inverted CDF (the smallest value whose cumulative weight reaches q of the total).
      room-b = median I_ceil over the own ceiling splits read at birth (primary bank) - that 95th percentile, line 0.200; failing input: the same
      with the shuffled-label I. R1b: R1 as frozen with this reference if room-b passes, else "cannot separate at birth".
  B2  R2b: median over jobs live at birth of cross fall (primary) - R_J fall (amend2), bootstrap over neurons. Gate positive_control_rj: median own
      fall at birth >= 0.25, failing input R_J in place of own (median R_J fall at birth must be under 0.25).
  B3  R3b: joint bootstrap over neurons of (median I_T15 - I_birth over jobs live at both) - (median I_ceil(T_15) - I_ceil(birth) over the birth
      ceiling reads), each birth read paired with its split's T_15 read.
Cross-stage gates: a_before of every amend2 job read equals the primary bank's (median known ratio <= 1e-2; failing input: the other checkpoint's
bank); D(J) and D(O*) recomputed in amend2 equal the primary bank's own and cross sets (failing input: the other checkpoint's sets); the 15 splits S3
read at T_15 read again here (median known ratio of a_before <= 1e-2; failing input: the split's birth read).
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its target failed as it must; 3 a failing-input flag's target
passed (the verdict cannot fail: broken); 4 the amend2 bank is incomplete, nothing computed or written.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402  (this directory: the primary reader, bootstrap and fall conventions of verdict.py, unchanged)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

M = V.M
N_BOOT, SEED = V.N_BOOT, V.SEED
RJ = f"rj_direct_m{M}"
ROOM_LINE = US.ROOM_FLOOR          # SPEC2 §3 room-b: >= 0.200
PRED = [  # SPEC2 §5 rows the GPU job answers, verbatim; each is asserted to be in SPEC2.md
    ("planted_birth", "| planted median at birth, pooled | 0.14 [0.09, 0.19] | outside [0.05, 0.25] |"),
    ("room_b", "| room-b | 0.25 | under 0.20 |"),
    ("R1b", "| R1b | refuted (overlap) | not refuted |"),
    ("rj_fall", "| R_J fall median | 0.02 | over 0.06 |"),
    ("R2b", "| R2b | specific beyond activity | interval contains 0 |"),
    ("ceiling_rise", "| ceiling rise over 138, paired median | 0.10 [0.05, 0.16] | under 0.03 or over 0.20 |"),
    ("R3b", "| R3b | generic | reuse grows beyond |")]


def npz(p):
    q = pathlib.Path(p)
    return np.load(q if q.is_absolute() else REPO / q)


def wq(v, w, q: float) -> float:
    """Weighted quantile, inverted CDF: the smallest value whose cumulative weight reaches q of the total weight."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def stop(missing: list):
    print("AMEND2_BANK_INCOMPLETE: the amend2 bank lacks what SPEC2 §3 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


# ------------------------------------------------------------------------------------------ the amend2 bank: complete or stop
def check_complete(run, steps, by_job, splits, units, items_sha, setting_sha) -> list:
    miss = []
    for s, n in steps:
        d = run / s
        p = d / "metrics.json"
        if not p.exists():
            miss.append(f"{rel(p)}: no metrics.json")
            continue
        mt = json.loads(p.read_text())
        arms = "amend2_t15" if n == 15 else "amend2_birth"
        for k, want in (("stage", "amend2"), ("arms", arms), ("t", f"T_{n}"), ("status", "done"), ("items_sha256", items_sha), ("setting_sha256", setting_sha)):
            if mt.get(k) != want:
                miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
        jobs = {x for x, j in by_job.items() if n == 15 or j["birth"] == n}
        got = mt.get("jobs", {})
        miss += [f"{rel(p)}: job {x}" for x in sorted(jobs - set(got))]
        miss += [f"{rel(p)}: job {x} has no {RJ} arm or no npz" for x in sorted(jobs & set(got))
                 if RJ not in got[x].get("falls", {}) or not (d / got[x].get("falls_path", "-")).exists()]
        if n == 15:
            cg = mt.get("ceiling", {})
            miss += [f"{rel(p)}: ceiling split {k}" for k in sorted(set(splits) - set(cg))]
            miss += [f"{rel(p)}: ceiling split {k} lacks side 2 identity, own or cross at m {M}" for k in sorted(set(splits) & set(cg))
                     if not {V.arm_key(x, M) for x in ("identity", "own", "cross")} <= set(cg[k].get("side2", {}).get("falls", {}))]
        else:
            pg = mt.get("planted", {})
            miss += [f"{rel(p)}: planted pair {u}" for u in sorted(set(units) - set(pg))]
            for u in sorted(set(units) & set(pg)):
                lab, sh = pg[u].get("labels", {}).get("falls", {}), pg[u].get("shuffled", {}).get("falls", {})
                if not {V.arm_key(x, M) for x in ("identity", "own", "cross", "random")} <= set(lab) or not {V.arm_key(x, M) for x in ("own", "cross")} <= set(sh):
                    miss.append(f"{rel(p)}: planted pair {u} lacks an arm at m {M}")
    return miss


# ------------------------------------------------------------------------------------------ readers
def read_planted(d, mt: dict) -> dict:
    """B1 reader, one load (the amend2 birth bank or S3's T_15): full-side I and shuffled-label I at m 50, each recomputed from its npz."""
    out = {}
    for u, v in mt["planted"].items():
        lab, s_lab = V.read_arms(d, v["labels"]["falls"], v["labels"]["falls_path"], ("identity", "own", "cross", "random"), M, f"{d}:{u}")
        sh, _ = V.read_arms(d, v["shuffled"]["falls"], v["shuffled"]["falls_path"], ("own", "cross"), M, f"{d}:{u} shuffled")
        I_full, I_sh = V.SF.ratio(lab["cross"]["mean"], lab["own"]["mean"]), V.SF.ratio(sh["cross"]["mean"], sh["own"]["mean"])
        assert V.close(I_full, v["labels"]["I_m"][f"m{M}"]) and V.close(I_sh, v["shuffled"]["I_m"][f"m{M}"]) and V.close(s_lab, v["labels"]["s_m"][f"m{M}"]), (d, u)
        out[u] = {"unit": u, "layer": v["layer"], "tercile": US.tercile(v["layer"]), "I_full": I_full, "I_sh": I_sh, "s": s_lab,
                  "own": lab["own"]["mean"], "cross": lab["cross"]["mean"], "random": lab["random"]["mean"], "n_pos": lab["own"]["n_pos"],
                  "would_cancel": V.cancel(lab["own"]["mean"], lab["random"]["mean"], lab["own"]["n_pos"])["cancelled"],
                  "artifact": [rel(d / v["labels"]["falls_path"]), rel(d / v["shuffled"]["falls_path"])]}
    return out


def read_rj(d, jid: str, v: dict) -> dict:
    """B2 reader: the R_J fall recomputed from the npz and checked against metrics.json; D(J), D(O*), R_J and the energies from the npz."""
    z = np.load(d / v["falls_path"])
    assert list(z["arm"]) == [RJ], (d, jid, list(z["arm"]))
    st = V.fall_stats(z["a_before"], z["a_after"][0])
    for f in V.FALL_FIELDS:
        assert V.close(st[f], v["falls"][RJ][f]), (d, jid, f, st[f], v["falls"][RJ][f], "npz and metrics.json disagree")
    DJ = list(zip(z["own_layer"].tolist(), z["own_neuron"].tolist()))
    DO = list(zip(z["cross_layer"].tolist(), z["cross_neuron"].tolist()))
    R = [(int(l), int(k)) for l, k in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0]
    assert len(set(DJ)) == len(set(DO)) == len(set(R)) == len(R) == M, (d, jid, len(DJ), len(DO), len(R))
    assert not set(R) & (set(DJ) | set(DO)) and [l for l, _ in R] == [l for l, _ in DO], (d, jid, "R_J is not matched to D(O*) outside D(J) and D(O*)")
    e, ek = z["rj_energy"].astype(np.float64), z["match_energy"].astype(np.float64)
    assert np.allclose(e, np.abs(z["set_a"][0, :, :M]).astype(np.float64).mean(0), rtol=1e-4, atol=1e-6), (d, jid, "rj_energy is not mean |a| over J")
    return {"job": jid, "rj": st, "tok": z["tok"], "a_before": z["a_before"].astype(np.float64), "D_J": set(DJ), "D_O": set(DO), "falls_path": rel(d / v["falls_path"]),
            "energy_rel_gap_median": float(np.median(np.abs(e - ek) / ek)), "energy_rj_median": float(np.median(e)), "energy_k_median": float(np.median(ek))}


def primary_npz(row: dict) -> dict:
    z = npz(row["falls_path"])
    names = list(z["arm"])
    return {"tok": z["tok"], "a_before": z["a_before"].astype(np.float64), "own": V.set_of(z, names.index(V.arm_key("own", M))),
            "cross": V.set_of(z, names.index(V.arm_key("cross", M)))}


def ceiling_a_before(path) -> np.ndarray:
    return npz(path)["a_before"].astype(np.float64)


def load_gates(d, mt: dict) -> dict:
    kn, co, idn = mt["known_number"], mt["completeness"], mt["identity"]
    rc = V.identity_recomputed(d, M)
    for k in rc:
        assert V.close(rc[k], idn[k]), (d, "identity recomputed from falls/ differs from metrics.json", k, rc[k], idn[k])
    return {"known_number": kn, "completeness": co, "identity": idn, "identity_recomputed": rc}


# ------------------------------------------------------------------------------------------ the B1 reference
def planted_ref(pairs: dict, w_load: dict, w_ter: dict, key: str, art) -> dict:
    """pairs {unit: {"tercile", key: {step: I}}}. Point and draws (pairs resampled within tercile, seed 0) of the weighted planted median; weighted p95."""
    steps = sorted(w_load)
    wl = np.array([w_load[s] for s in steps], float)
    rng = np.random.default_rng(SEED)
    point, draws, allv, allw, by_ter, n_nonfinite = 0.0, np.zeros(N_BOOT), [], [], {}, 0
    for t in (0, 1, 2):
        P = sorted(u for u, p in pairs.items() if p["tercile"] == t)
        if w_ter[t] == 0:
            continue
        assert P, f"no planted pair in tercile {t}, which holds primary jobs"
        Vt = np.array([[pairs[u][key][s] for s in steps] for u in P], float)
        Wt = np.broadcast_to(wl, Vt.shape)
        ok = np.isfinite(Vt)
        n_nonfinite += int((~ok).sum())
        mt_ = wq(Vt[ok], Wt[ok], 0.5)
        point += w_ter[t] * mt_
        idx = rng.integers(0, len(P), (N_BOOT, len(P)))
        for b in range(N_BOOT):
            Vb, Wb = Vt[idx[b]], Wt[idx[b]]
            okb = np.isfinite(Vb)
            draws[b] += w_ter[t] * wq(Vb[okb], Wb[okb], 0.5)
        allv.append(Vt[ok])
        allw.append(w_ter[t] / len(P) * Wt[ok])
        by_ter[str(t)] = {"weighted_median": mt_, "n_pairs": len(P), "per_load_median": {s: float(np.nanmedian(Vt[:, i])) for i, s in enumerate(steps)}}
    return {"key": key, "value": point, "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "draws": draws,
            "p95": wq(np.concatenate(allv), np.concatenate(allw), 0.95), "by_tercile": by_ter, "n_nonfinite": n_nonfinite,
            "weights_load": {s: float(w_load[s]) for s in steps}, "weights_tercile": {str(t): w for t, w in w_ter.items()}, "n_boot": N_BOOT, "seed": SEED,
            "artifact": art}


def joint_rise(jobs: list, ceils: list, art) -> dict:
    """(median d over jobs) - (median d over ceiling reads), neurons resampled jointly (union of both sets' neurons), 2,000 draws, seed 0."""
    jb, cb = V.by_neuron(jobs), V.by_neuron(ceils)
    keys = sorted(set(jb) | set(cb))
    rng = np.random.default_rng(SEED)
    draws = np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        j, c = [r["d"] for k in pick for r in jb.get(k, [])], [r["d"] for k in pick for r in cb.get(k, [])]
        if j and c:
            draws[b] = np.median(j) - np.median(c)
    ok = draws[np.isfinite(draws)]
    return {"value": float(np.median([r["d"] for r in jobs]) - np.median([r["d"] for r in ceils])), "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)),
            "n_jobs": len(jobs), "n_ceiling_reads": len(ceils), "n_neurons": len(keys), "n_nonfinite_draws": int(N_BOOT - ok.size), "n_boot": N_BOOT, "seed": SEED, "artifact": art}


def gate(value, passes: bool, fi_value, fi_failed: bool, fi_input: str, identity, reason: str, art, **kw) -> dict:
    return {"value": value, **kw, "failing_input": {"input": fi_input, "value": fi_value}, "identity": {"value": identity, "reason": reason},
            "pass": bool(passes), "failing_input_failed": bool(fi_failed), "ok": bool(passes and fi_failed), "artifact": art}


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amend2-run", default=None, help="<dir>/t15 and <dir>/t<nn>: the amend2 bank")
    ap.add_argument("--primary-run", default=str(REPO / "studies/reuse/results/primary/1"))
    ap.add_argument("--primary-verdict", default=str(REPO / "studies/reuse/results/primary/verdict.json"))
    ap.add_argument("--s3-run", default=str(REPO / "studies/reuse/results/sniper/2"))
    ap.add_argument("--s3-json", default=str(REPO / "studies/reuse/results/sniper/S3.json"))
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/primary_items.json"))
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--spec2", default=str(REPO / "studies/reuse/SPEC2.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/amend2"))
    ap.add_argument("--dry-run-s3", action="store_true", help="the B1 reader on S3's T_15 planted pairs; must reproduce S3.json's full-side median within 0.01")
    ap.add_argument("--swap", nargs=2, default=None, metavar=("ARM", "ARM"))
    ap.add_argument("--shuffle-planted", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    swap = tuple(a.swap) if a.swap else None
    assert swap is None or set(swap) == {"own", "rj"}, f"--swap takes own rj, not {swap}"
    assert not (swap and a.shuffle_planted), "one failing input at a time"
    assert a.dry_run_s3 or a.amend2_run, "--amend2-run is required outside --dry-run-s3"
    assert not (a.dry_run_s3 and (swap or a.shuffle_planted or a.amend2_run)), "--dry-run-s3 reads the S3 bank alone, with no failing-input flag"
    mode = "swap_own_rj" if swap else "shuffle_planted" if a.shuffle_planted else None
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    items, setting = json.loads(pathlib.Path(a.items).read_text()), json.loads(pathlib.Path(a.setting).read_text())
    spec2 = pathlib.Path(a.spec2).read_text()
    for _, row in PRED:
        assert row in spec2, ("SPEC2 §5 row not found verbatim", row)
    by_job = {j["job"]: j for j in items["jobs"]}
    N = len(by_job)
    labels = {x: j["label"] for x, j in by_job.items()}
    items_sha, setting_sha = sha256(a.items), sha256(a.setting)
    w_ter = {t: sum(j["tercile"] == t for j in items["jobs"]) / N for t in (0, 1, 2)}
    births = sorted({j["birth"] for j in items["jobs"]})
    steps = [("t15", 15)] + [(f"t{n:02d}", n) for n in births]
    splits = {}
    for j in items["jobs"]:
        splits.setdefault(f"{j['pole']}__c{j['ceiling']['c']}", j["ceiling"]["sides_tok"])
    units = [p["unit"] for p in setting["planted"]]
    s3dir = pathlib.Path(a.s3_run) / "t15"
    s3mt = json.loads((s3dir / "metrics.json").read_text())
    s3j = json.loads(pathlib.Path(a.s3_json).read_text())["by_m"][f"m{M}"]
    pv = json.loads(pathlib.Path(a.primary_verdict).read_text())

    # ------------------------------------------------------------------------ the amend2 bank is complete, or nothing is computed
    run = pathlib.Path(a.amend2_run) if a.amend2_run else None
    if run is not None:
        miss = check_complete(run, steps, by_job, splits, units, items_sha, setting_sha)
        if miss:
            stop(miss)

    # ------------------------------------------------------------------------ the primary bank, through verdict.py's reader
    prun = pathlib.Path(a.primary_run)
    P = {s: V.read_load(prun / s, s, n, M, by_job, labels, None, s != "t15", True, items_sha) for s, n in steps}
    assert all(P[s]["ok"] for s, _ in steps), {s: P[s]["why"] for s, _ in steps if not P[s]["ok"]}
    B = {x: r for s, _ in steps[1:] for x, r in P[s]["rows"].items()}
    T = P["t15"]["rows"]
    run_b = [B[x] for x in by_job]
    live_b = [r for r in run_b if not r["cancelled"]]
    live_t = [T[x] for x in by_job if not T[x]["cancelled"]]
    both = [{"job": x, "neuron": B[x]["neuron"], "d": T[x]["I"] - B[x]["I"]} for x in by_job if not B[x]["cancelled"] and not T[x]["cancelled"]]
    ceils_b = [{**c, "step": s} for s, _ in steps[1:] for c in P[s]["ceilings"].values()]
    p_art = [P[s]["metrics"] for s, _ in steps] + [rel(prun / s) + "/falls/*.npz" for s, _ in steps]
    pb_art = [P[s]["metrics"] for s, _ in steps[1:]] + [rel(prun / s) + "/falls/*.npz" for s, _ in steps[1:]]
    w_load = {s: sum(1 for r in live_b if r["birth"] == n) for s, n in steps[1:]}
    assert sum(w_load.values()) == len(live_b) == pv["count"]["live_at_birth"], (w_load, len(live_b), pv["count"])
    r1 = V.boot(live_b, V.med_of("I"), pb_art)
    r3 = V.boot(both, V.med_of("d"), p_art)
    for got, want, what in ((r1, pv["rules"]["R1"], "R1"), (r3, pv["rules"]["R3"], "R3")):
        assert all(abs(got[k] - want[k]) <= V.EQ_TOL for k in ("value", "lo", "hi")) and got["n_rows"] == want["n_rows"], (what, "differs from the primary verdict.json")
    ceil_b_I = np.array([c["I"] for c in ceils_b if np.isfinite(c["I"])])
    ceil_b_med = float(np.median(ceil_b_I))
    ceil_art = [rel(prun / s) + "/falls/*_ceiling_side2.npz" for s, _ in steps[1:]]

    # ------------------------------------------------------------------------ the T_15 reference (S3), as verdict.py reads it
    ref15 = V.references(s3dir, setting, w_ter, M)
    pl15 = V.planted_block(ref15["pairs"], "I_cm", w_ter)
    for got, want, what in ((pl15["point"], s3j["planted"]["weighted_median"], "median"), (pl15["lo"], s3j["planted"]["weighted_median_lo"], "lo"),
                            (pl15["hi"], s3j["planted"]["weighted_median_hi"], "hi")):
        assert abs(got - want) <= V.FROZEN_TOL, ("T_15 planted reference vs S3.json", what, got, want)
    ref15_art = [ref15["metrics"], rel(s3dir) + "/falls/*__planted_draws.npz", rel(a.s3_json)]
    t15b = V.boot(live_t, V.med_of("I"), [P["t15"]["metrics"]])
    t15_comparison = {"I_T15": {k: t15b[k] for k in ("value", "lo", "hi", "n_rows", "n_neurons")}, "planted_T15": {"value": pl15["point"], "lo": pl15["lo"], "hi": pl15["hi"]},
                      "comparison": V.vs_planted(t15b, {"lo": pl15["lo"], "hi": pl15["hi"]}), "artifact": [P["t15"]["metrics"]] + ref15_art}

    # ------------------------------------------------------------------------ dry run: the B1 reader on S3's T_15 planted pairs
    if a.dry_run_s3:
        pairs = read_planted(s3dir, s3mt)
        full = np.array([p["I_full"] for p in pairs.values() if np.isfinite(p["I_full"])])
        sh = np.array([p["I_sh"] for p in pairs.values() if np.isfinite(p["I_sh"])])
        checks = {k: {"recomputed": got, "s3_json": s3j["planted"][k], "match": abs(got - s3j["planted"][k]) <= V.FROZEN_TOL}
                  for k, got in (("median_full_sides", float(np.median(full))), ("p95_full_sides", float(np.percentile(full, 95))),
                                 ("median_shuffled", float(np.median(sh))), ("p95_shuffled", float(np.percentile(sh, 95))))}
        art = [rel(s3dir / "metrics.json"), rel(s3dir) + "/falls/*__planted.npz", rel(s3dir) + "/falls/*__planted_shuffled.npz", rel(a.s3_json)]
        stand = {"t15_S3": 1}
        pd = {u: {"tercile": p["tercile"], "I_full": {"t15_S3": p["I_full"]}, "I_sh": {"t15_S3": p["I_sh"]}} for u, p in pairs.items()}
        lab, shu = planted_ref(pd, stand, w_ter, "I_full", art), planted_ref(pd, stand, w_ter, "I_sh", art)
        res = {"mode": "dry_run_s3", "n_pairs": len(pairs), "checks": checks, "s3_json": rel(a.s3_json),
               "B1_on_S3_T15_as_one_load": {"planted_median": {k: lab[k] for k in ("value", "lo", "hi", "p95", "by_tercile")},
                                            "room_b": ceil_b_med - lab["p95"], "room_b_shuffled": ceil_b_med - shu["p95"], "line": ROOM_LINE,
                                            "ceiling_median_birth": ceil_b_med, "n_ceiling_reads": int(ceil_b_I.size), "artifact": art + ceil_art,
                                            "note": "S3's T_15 pairs stand in for the birth loads; the gates are reported here, not enforced"},
               "pairs": list(pairs.values())}
        out.mkdir(parents=True, exist_ok=True)
        (out / "verdict2_dry_s3.json").write_text(json.dumps(res, indent=1, default=float))
        for k, c in checks.items():
            print(f"CHECK {k}: recomputed {c['recomputed']:.4f} vs S3.json {c['s3_json']:.4f} -> {'match' if c['match'] else 'MISMATCH'}")
        b1 = res["B1_on_S3_T15_as_one_load"]
        print(f"B1 on S3 T_15 as one load: planted median {lab['value']:.3f} [{lab['lo']:.3f}, {lab['hi']:.3f}], p95 {lab['p95']:.3f}; room-b {b1['room_b']:.3f} "
              f"(ceilings at birth {ceil_b_med:.3f} over {ceil_b_I.size}), shuffled {b1['room_b_shuffled']:.3f}, line {ROOM_LINE:.3f} (reported, not enforced)")
        assert all(c["match"] for c in checks.values()), checks
        print("DRY_RUN_S3_OK", rel(out / "verdict2_dry_s3.json"))
        return

    # ------------------------------------------------------------------------ the amend2 bank, recomputed from its npz
    A = {}
    for s, n in steps:
        d = run / s
        mt = json.loads((d / "metrics.json").read_text())
        A[s] = {"metrics": rel(d / "metrics.json"), "dir": rel(d), "gates": load_gates(d, mt), "pg_git_sha": mt.get("pg_git_sha"), "forwards": mt["forwards"],
                "rj": {x: read_rj(d, x, v) for x, v in mt["jobs"].items()},
                "planted": read_planted(d, mt) if n != 15 else {},
                "ceilings": {k: V.read_ceiling(d, k, mt["ceiling"][k], M) for k in splits} if n == 15 else {}}
    rjB = {x: r for s, _ in steps[1:] for x, r in A[s]["rj"].items()}
    rjT = A["t15"]["rj"]
    assert set(rjB) == set(rjT) == set(by_job), "B2 did not read every job at its birth load and at T_15"
    a_art = [A[s]["metrics"] for s, _ in steps] + [A[s]["dir"] + "/falls/*.npz" for s, _ in steps]
    ab_art = [A[s]["metrics"] for s, _ in steps[1:]] + [A[s]["dir"] + "/falls/*.npz" for s, _ in steps[1:]]

    # ------------------------------------------------------------------------ gates
    gates = {}
    for s, n in steps:
        g = A[s]["gates"]
        kn, co, idn, rc = g["known_number"], g["completeness"], g["identity"], g["identity_recomputed"]
        gates[f"known_number {s}"] = gate(kn["ratio"], kn["pass"], kn["wrong_ratio"], kn["failing_input_failed"], kn["failing_input"], 0.0, "the bank against itself",
                                          [A[s]["metrics"]], tol=US.KNOWN_TOL)
        gates[f"completeness {s}"] = gate(co["median_err_over_pole_max"], co["pass"], co["wrong_layer"], co["failing_input_failed"], "the column from the wrong layer",
                                          None, "no identity input is banked for completeness", [A[s]["metrics"]], tol=US.COMPLETE_TOL)
        gates[f"identity {s}"] = gate(rc["max_abs_fall"], idn["pass"], idn["failing_input_n_over_tol"], idn["failing_input_failed"], f"own drivers, m {M} direct (contexts over 1e-3)",
                                      None, "the gate is read on the identity arm itself; its value is the identity value", [A[s]["metrics"], A[s]["dir"] + "/falls/*.npz"],
                                      tol=V.ID_TOL, n_contexts=idn["n_contexts"], failing_input_n=idn["failing_input_n"])
    # the amend2 job reads against the primary bank: a_before, and the driver sets
    kr, kr_fail, n_diff, n_diff_fail, n_pairs = [], [], 0, 0, 0
    for s, n in steps:
        for x, r in A[s]["rj"].items():
            here = primary_npz(T[x] if n == 15 else B[x])
            other = primary_npz(B[x] if n == 15 else T[x])
            assert np.array_equal(r["tok"], here["tok"]) and np.array_equal(r["tok"], other["tok"]), (s, x, "the amend2 read is not on the primary read's contexts")
            kr.append(US.known_ratio(r["a_before"], here["a_before"]))
            kr_fail.append(US.known_ratio(r["a_before"], other["a_before"]))
            n_diff += int(r["D_J"] != here["own"] or r["D_O"] != here["cross"])
            n_diff_fail += int(r["D_J"] != other["own"] or r["D_O"] != other["cross"])
            n_pairs += 1
    gates["b2_a_before_reproduces"] = gate(float(np.median(kr)), float(np.median(kr)) <= US.KNOWN_TOL, float(np.median(kr_fail)), float(np.median(kr_fail)) > US.KNOWN_TOL,
                                           "the same job's a_before at the other checkpoint (birth <-> T_15) in the primary bank", 0.0, "a bank against itself",
                                           a_art + p_art, tol=US.KNOWN_TOL, max_value=float(np.max(kr)), n_reads=n_pairs)
    gates["b2_drivers_reproduce"] = gate(n_diff, n_diff == 0, n_diff_fail, n_diff_fail > 0, "the primary bank's own and cross sets at the other checkpoint", 0,
                                         "a set against itself", a_art + p_art, rule="reads whose D(J) or D(O*) differs from the primary bank's own or cross set: must be 0",
                                         n_reads=n_pairs)
    # the 15 splits S3 read at T_15, read again here
    shared = [c["split"] for c in setting["ceilings"] if c["shared_with_primary"]]
    for c in setting["ceilings"]:
        if c["shared_with_primary"]:
            assert [x[:12] for x in c["sides_tok"]] == [x[:12] for x in splits[c["split"]]], (c["split"], "S3's sides differ from the primary item's")
    agree = []
    for k in shared:
        s3c = V.read_ceiling(s3dir, k, s3mt["ceiling"][k], M)
        am = A["t15"]["ceilings"][k]
        ab, sb = ceiling_a_before(am["falls_path"]), ceiling_a_before(s3c["falls_path"])
        fails = [US.known_ratio(ab, ceiling_a_before(c["falls_path"])) for c in ceils_b if c["split"] == k]
        agree.append({"split": k, "known_ratio": US.known_ratio(ab, sb), "known_ratio_vs_birth": float(np.median(fails)), "I_amend2": am["I"], "I_S3": s3c["I"],
                      "own_amend2": am["falls"]["own"]["mean"], "own_S3": s3c["falls"]["own"]["mean"], "cross_amend2": am["falls"]["cross"]["mean"], "cross_S3": s3c["falls"]["cross"]["mean"],
                      "artifact": [am["falls_path"], s3c["falls_path"]]})
    kv, kf = float(np.median([x["known_ratio"] for x in agree])), float(np.median([x["known_ratio_vs_birth"] for x in agree]))
    gates["b3_s3_splits_agree"] = gate(kv, kv <= US.KNOWN_TOL, kf, kf > US.KNOWN_TOL, "the same split's side-2 a_before at its birth load (primary bank)", 0.0, "a bank against itself",
                                       [A["t15"]["metrics"], ref15["metrics"]] + ceil_art, tol=US.KNOWN_TOL, n_splits=len(agree),
                                       max_abs_I_diff=float(np.max([abs(x["I_amend2"] - x["I_S3"]) for x in agree])),
                                       max_abs_own_diff=float(np.max([abs(x["own_amend2"] - x["own_S3"]) for x in agree])),
                                       max_abs_cross_diff=float(np.max([abs(x["cross_amend2"] - x["cross_S3"]) for x in agree])), splits=agree)

    # ------------------------------------------------------------------------ B1: planted reference at birth, room-b, R1b
    pairs = {}
    for s, _ in steps[1:]:
        assert set(A[s]["planted"]) == set(units), (s, "planted units differ from the setting's")
        for u, p in A[s]["planted"].items():
            q = pairs.setdefault(u, {"tercile": p["tercile"], "layer": p["layer"], "I_full": {}, "I_sh": {}, "would_cancel": {}})
            assert q["tercile"] == p["tercile"], u
            q["I_full"][s], q["I_sh"][s], q["would_cancel"][s] = p["I_full"], p["I_sh"], p["would_cancel"]
    b1_art = [A[s]["metrics"] for s, _ in steps[1:]] + [A[s]["dir"] + "/falls/*__planted*.npz" for s, _ in steps[1:]]
    pl_lab, pl_sh = planted_ref(pairs, w_load, w_ter, "I_full", b1_art), planted_ref(pairs, w_load, w_ter, "I_sh", b1_art)
    pl = pl_sh if a.shuffle_planted else pl_lab
    room = ceil_b_med - pl["p95"]
    room_fail = ceil_b_med - pl_sh["p95"]
    gates["room_b"] = gate(room, room >= ROOM_LINE, room_fail, room_fail < ROOM_LINE, "planted side labels shuffled within pair at the same loads (own and cross)",
                           None, "the identity arm gives own and cross falls of 0, so I is 0/0", b1_art + pb_art + ceil_art, line=ROOM_LINE,
                           ceiling_median_birth=ceil_b_med, n_ceiling_reads=int(ceil_b_I.size), planted_p95=pl["p95"], planted_used=pl["key"],
                           rule="median I_ceil over the own ceiling splits read at birth - weighted 95th percentile of planted I at birth >= 0.200")
    plr = {k: pl[k] for k in ("value", "lo", "hi")}
    if gates["room_b"]["pass"]:
        c1 = V.vs_planted(r1, pl)
        r1b_v = ("refuted: the interval overlaps the birth planted median's" if c1["overlap"] else "not refuted: no overlap and real I is higher"
                 if c1["side"] == "real T higher" else "lower than planted, does not support H_reuse")
    else:
        c1 = None
        r1b_v = "cannot separate at birth: room-b fails; the T_15 comparison is the only reading with room"
    R1b = {"I_birth": {k: r1[k] for k in ("value", "lo", "hi", "n_rows", "n_neurons")}, "planted_birth": plr, "comparison": c1, "verdict": r1b_v,
           "t15_comparison": t15_comparison, "artifact": pb_art + b1_art}

    # ------------------------------------------------------------------------ B2: R2b and the positive control with R_J in place of own
    f = {x: {"own": B[x]["falls"]["own"]["mean"], "rj": rjB[x]["rj"]["mean"]} for x in by_job}
    if swap:
        f = {x: {"own": v["rj"], "rj": v["own"]} for x, v in f.items()}
    own_b = float(np.median([f[r["job"]]["own"] for r in run_b]))
    rj_b = float(np.median([f[r["job"]]["rj"] for r in run_b]))
    gates["positive_control_rj"] = gate(own_b, own_b >= V.FLOOR, rj_b, rj_b < V.FLOOR, "R_J in place of own: median fall at birth must be under 0.25",
                                        float(np.median([r["falls"]["identity"]["mean"] for r in run_b])), "median identity-arm fall at birth (primary bank)",
                                        ab_art + pb_art, floor=V.FLOOR, n_jobs=len(run_b))
    d2 = [{"job": r["job"], "neuron": r["neuron"], "d": r["falls"]["cross"]["mean"] - f[r["job"]]["rj"]} for r in live_b]
    R2b = V.boot(d2, V.med_of("d"), ab_art + pb_art)
    R2b["verdict"] = ("cannot be read: interval undefined" if not V.readable(R2b) else "specific beyond activity: the interval is above 0" if R2b["lo"] > 0
                      else "not specific beyond activity: R2 is reported as 'beats random and foreign only'")
    R2b["stamp"] = None if gates["positive_control_rj"]["failing_input_failed"] else "R_J in place of own passes the positive control: R_J is not a null here"
    d2t = [{"job": r["job"], "neuron": r["neuron"], "d": r["falls"]["cross"]["mean"] - rjT[r["job"]]["rj"]["mean"]} for r in live_t]
    rj_live_b = [{"neuron": r["neuron"], "x": f[r["job"]]["rj"]} for r in live_b]
    rep_b2 = {"rj_fall_birth_live": V.boot(rj_live_b, V.med_of("x"), ab_art), "rj_fall_T15_live": float(np.median([rjT[r["job"]]["rj"]["mean"] for r in live_t])),
              "random_fall_birth_live": float(np.median([r["falls"]["random"]["mean"] for r in live_b])),
              "foreign_fall_birth_live": float(np.median([r["falls"]["foreign"]["mean"] for r in live_b])),
              "cross_minus_rj_T15_live": V.boot(d2t, V.med_of("d"), [A["t15"]["metrics"], P["t15"]["metrics"]]),
              "energy_rel_gap_median_over_reads": float(np.median([r["energy_rel_gap_median"] for s, _ in steps for r in A[s]["rj"].values()])),
              "rj_fall_birth_by_label": {lb: float(np.median([f[r["job"]]["rj"] for r in live_b if r["label"] == lb])) for lb in ("related", "unrelated")},
              "artifact": ab_art + pb_art}

    # ------------------------------------------------------------------------ B3: ceilings at T_15 against birth, R3b
    c3 = [{"split": c["split"], "step": c["step"], "neuron": c["neuron"], "I_birth": c["I"], "I_T15": A["t15"]["ceilings"][c["split"]]["I"],
           "d": A["t15"]["ceilings"][c["split"]]["I"] - c["I"]} for c in ceils_b]
    for c in ceils_b:
        assert np.array_equal(npz(c["falls_path"])["tok"], npz(A["t15"]["ceilings"][c["split"]]["falls_path"])["tok"]), (c["split"], c["step"], "T_15 and birth read other side-2 contexts")
    c3 = [c for c in c3 if np.isfinite(c["d"])]
    b3_art = [A["t15"]["metrics"], A["t15"]["dir"] + "/falls/*_ceiling_side2.npz"] + ceil_art
    rise = V.boot(c3, V.med_of("d"), b3_art)
    R3b = joint_rise(both, c3, b3_art + p_art)
    R3b.update({"R3_jobs_rise": {k: r3[k] for k in ("value", "lo", "hi", "n_rows")}, "ceiling_rise": {k: rise[k] for k in ("value", "lo", "hi", "n_rows", "n_neurons")}})
    R3b["verdict"] = ("reuse grows beyond the same-job rise: the interval is above 0" if R3b["lo"] > 0 else "the same-job rise is larger: the interval is below 0"
                      if R3b["hi"] < 0 else "generic: the interval contains 0")
    rep_b3 = {"I_ceil_T15_median_over_splits": float(np.median([c["I"] for c in A["t15"]["ceilings"].values() if np.isfinite(c["I"])])),
              "I_ceil_birth_median": ceil_b_med, "n_rises": int(sum(c["d"] > 0 for c in c3)), "n_reads": len(c3), "n_splits_T15": len(A["t15"]["ceilings"]),
              "ceiling_rise": rise, "reads": c3}

    # ------------------------------------------------------------------------ SPEC2 §5 rows
    def outcome(name):
        if name == "planted_birth":
            v = pl["value"]
            return f"{v:.3f} [{pl['lo']:.3f}, {pl['hi']:.3f}]", "landed" if 0.05 <= v <= 0.25 else "refuted"
        if name == "room_b":
            return f"{room:.3f}", "landed" if room >= 0.20 else "refuted"
        if name == "R1b":
            return r1b_v, "landed" if r1b_v.startswith("refuted") else "refuted" if r1b_v.startswith("not refuted") else f"neither: {r1b_v.split(':')[0]}"
        if name == "rj_fall":
            v = rep_b2["rj_fall_birth_live"]["value"]
            return f"{v:.3f} at birth over {len(live_b)} live jobs", "landed" if v <= 0.06 else "refuted"
        if name == "R2b":
            iv = f"{R2b['value']:.3f} [{R2b['lo']:.3f}, {R2b['hi']:.3f}]"
            return iv, "landed" if R2b["lo"] > 0 else "refuted"
        if name == "ceiling_rise":
            return f"{rise['value']:.3f} [{rise['lo']:.3f}, {rise['hi']:.3f}] over {rise['n_rows']} reads", "landed" if 0.03 <= rise["value"] <= 0.20 else "refuted"
        if name == "R3b":
            v = R3b["verdict"]
            return f"{R3b['value']:.3f} [{R3b['lo']:.3f}, {R3b['hi']:.3f}]: {v.split(':')[0]}", ("landed" if v.startswith("generic") else "refuted"
                                                                                           if v.startswith("reuse grows") else "neither: the same-job rise is larger")
    preds = [{"row": row, "observed": outcome(k)[0], "outcome": outcome(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"n_jobs": N, "live_at_birth": len(live_b), "live_at_T15": len(live_t), "live_at_both": len(both), "live_at_birth_by_load": w_load,
             "ceiling_reads_at_birth": len(ceils_b), "ceiling_splits_T15": len(A["t15"]["ceilings"]), "planted_pairs": len(units),
             "planted_nonfinite_I": pl_lab["n_nonfinite"], "planted_would_cancel": {s: int(sum(p["would_cancel"][s] for p in pairs.values())) for s, _ in steps[1:]},
             "forwards_by_load": {s: A[s]["forwards"] for s, _ in steps}, "artifact": [A[s]["metrics"] for s, _ in steps] + [P[s]["metrics"] for s, _ in steps]}
    res = {"inputs": {"amend2_run": rel(run), "primary_run": rel(prun), "primary_verdict": rel(a.primary_verdict), "s3_run": rel(a.s3_run), "s3_json": rel(a.s3_json),
                      "items": rel(a.items), "items_sha256": items_sha, "setting": rel(a.setting), "setting_sha256": setting_sha, "spec2": rel(a.spec2), "m": M,
                      "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode, "pg_git_sha": {s: A[s]["pg_git_sha"] for s, _ in steps}},
           "count": count, "gates": gates,
           "rules": {"R1b": R1b, "R2b": R2b, "R3b": R3b},
           "reported": {"planted_birth": {k: v for k, v in pl_lab.items() if k != "draws"}, "planted_birth_shuffled": {k: v for k, v in pl_sh.items() if k != "draws"},
                        "B2": rep_b2, "B3": rep_b3, "t15_comparison": t15_comparison},
           "predictions": preds, "pairs": pairs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict2.json").write_text(json.dumps(res, indent=1, default=lambda x: sorted(x) if isinstance(x, set) else float(x)))
    (out / "GRID2.md").write_text(grid(res, rel(out / "verdict2.json")))

    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])}"
              f"{'' if g['identity']['value'] is not None else ' (' + g['identity']['reason'] + ')'} -> {'pass' if g['ok'] else 'FAIL'}"
              f"{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"RULE R1b: median I at birth {iv(r1)} on {r1['n_rows']} live jobs vs planted at birth {iv(plr)} (p95 {pl['p95']:.3f}), room-b {room:.3f} -> {r1b_v}")
    print(f"     T_15 comparison: I_T15 {iv(t15b)} vs planted T_15 {f3(pl15['point'])} [{f3(pl15['lo'])}, {f3(pl15['hi'])}] -> {t15_comparison['comparison']['side']}")
    print(f"RULE R2b: median cross - R_J at birth {iv(R2b)} on {R2b['n_rows']} live jobs -> {R2b['verdict']}{'; ' + R2b['stamp'] if R2b['stamp'] else ''}")
    print(f"RULE R3b: (R3 rise {iv(r3)}) - (ceiling rise {iv(rise)} over {rise['n_rows']} reads) = {iv(R3b)} -> {R3b['verdict']}")
    print(f"REPORTED: R_J fall at birth {iv(rep_b2['rj_fall_birth_live'])}, at T_15 {f3(rep_b2['rj_fall_T15_live'])}; random {f3(rep_b2['random_fall_birth_live'])}, "
          f"foreign {f3(rep_b2['foreign_fall_birth_live'])}; R_J energy relative gap median {g4(rep_b2['energy_rel_gap_median_over_reads'])}")
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        target = {"swap_own_rj": [("gate positive_control_rj failed", not gates["positive_control_rj"]["ok"])],
                  "shuffle_planted": [("gate room_b failed", not gates["room_b"]["ok"])]}[mode]
        if all(hit for _, hit in target):
            print(f"FAILING_INPUT {mode}: {', '.join(n for n, _ in target)}, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, hit in target if not hit)}; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT2_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT2_OK", rel(out / "verdict2.json"))


def count_line(c: dict) -> str:
    return (f"Jobs over {c['n_jobs']}: live at birth {c['live_at_birth']} (by load {c['live_at_birth_by_load']}), live at T_15 {c['live_at_T15']}, live at both {c['live_at_both']}; "
            f"ceiling reads at birth {c['ceiling_reads_at_birth']}, splits at T_15 {c['ceiling_splits_T15']}; planted pairs {c['planted_pairs']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    g, R, c = r["gates"], r["rules"], r["count"]
    mode = r["inputs"]["failing_input_mode"]
    L = [count_line(c), "", f"# REUSE amendment 2 verdict: SPEC2 §5 rows the GPU job answers{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; the planted "
         "median's over pairs within tercile. m 50, direct ranking, mean replacement.", "",
         "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "| rule | observed | verdict |", "|---|---|---|"]
    r1 = R["R1b"]
    L.append(f"| R1b | median I at birth {f3(r1['I_birth']['value'])} [{f3(r1['I_birth']['lo'])}, {f3(r1['I_birth']['hi'])}] against planted at birth "
             f"{f3(r1['planted_birth']['value'])} [{f3(r1['planted_birth']['lo'])}, {f3(r1['planted_birth']['hi'])}]; T_15: I {f3(r1['t15_comparison']['I_T15']['value'])} "
             f"[{f3(r1['t15_comparison']['I_T15']['lo'])}, {f3(r1['t15_comparison']['I_T15']['hi'])}] against {f3(r1['t15_comparison']['planted_T15']['value'])} "
             f"[{f3(r1['t15_comparison']['planted_T15']['lo'])}, {f3(r1['t15_comparison']['planted_T15']['hi'])}] | {r1['verdict']} |")
    L.append(f"| R2b | median cross − R_J at birth {f3(R['R2b']['value'])} [{f3(R['R2b']['lo'])}, {f3(R['R2b']['hi'])}] on {R['R2b']['n_rows']} live jobs | "
             f"{R['R2b']['verdict']}{'; ' + R['R2b']['stamp'] if R['R2b']['stamp'] else ''} |")
    L.append(f"| R3b | R3 rise {f3(R['R3b']['R3_jobs_rise']['value'])} − ceiling rise {f3(R['R3b']['ceiling_rise']['value'])} = {f3(R['R3b']['value'])} "
             f"[{f3(R['R3b']['lo'])}, {f3(R['R3b']['hi'])}] | {R['R3b']['verdict']} |")
    L += ["", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for name, x in g.items():
        L.append(f"| {name} | {x['value']} | {x['failing_input']['input']}: {x['failing_input']['value']} | {x['identity']['value']} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
