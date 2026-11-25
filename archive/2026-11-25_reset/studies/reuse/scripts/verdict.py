"""REUSE primary verdict (studies/reuse/SPEC.md §5, §6, §11, §13.1 item 2, §13.2). Offline, NumPy only, on the banked primary falls.

    python3 studies/reuse/scripts/verdict.py --primary-run studies/reuse/results/primary/<n>
    python3 studies/reuse/scripts/verdict.py --primary-run studies/reuse/results/sniper/1 --dry-run-s1s2 --out <scratch>     (SPEC §13.1 item 3)
    failing inputs, each must make the verdict fail (§13.1 item 3b): --swap own random | --swap cross foreign | --shuffle-planted

Loads: <primary-run>/t15 and <primary-run>/t<nn> for every birth checkpoint in the items (T_6..T_13 for the primary set). --dry-run-s1s2 reads
<primary-run>/s1 as t15 and <primary-run>/s2 as t10 (the sniper banks, m 50 direct), labels from setting_items.json -> setting_jobs, and checks the
per-load medians against SNIPER.md and S3.md (S3's T_10 step at m 20 through the same reader).
Every fall, I, s, cancel flag and cross - foreign is recomputed from falls/<key>.npz (a_before, a_after, arm, set_layer, set_neuron) and must equal
metrics.json within 1e-6; the identity gate is recomputed over every falls/*.npz of a load. A load counts when its metrics.json says done and its
known-number, completeness and identity gates passed with their failing inputs failing; jobs born at a load that does not count are not run.
Live = read at that load and not cancelled (SPEC §2: own < 2 |random| or fewer than 3 contexts with a_P > 0).
Rules (SPEC §6): bootstrap over neurons (unite_stats.boot_neurons, the neuron is the pole without its sign), 2,000 draws, seed 0, 95% percentile.
The planted median is recomputed from the S3 bank exactly as s3_freeze.py does at m 50 and must equal the frozen 0.174 [0.116, 0.223] within 0.01.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed (named), or under a failing-input flag its targets failed as they must; 3 a failing-input flag's
target passed (the verdict cannot fail: broken).
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import s3_freeze as SF  # noqa: E402  (this directory: draws_I, finite_median, ratio, as the S3 freeze read them)
from infra.pg import unite_analysis as UA  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

M = 50
N_BOOT, SEED = 2000, 0
FLOOR = 0.25                      # SPEC §5 positive control
CANCEL_RATIO, MIN_POS = 2.0, 3    # SPEC §2 cancel rule, as infra/pg/reuse_ablate.cancel
ID_TOL = 1e-3
EQ_TOL = 1e-6
FROZEN_TOL = 0.01
ARMS = ("identity", "own", "cross", "random", "foreign")
FALL_FIELDS = ("mean", "median", "n_pos", "n", "a_before_mean", "a_after_mean")
EXPECTED_S1S2 = {  # SPEC §7, SNIPER.md §3-4, S3.md §3: medians over the 6 sniper jobs
    "t15": ({"own": 0.548, "cross": 0.326, "random": 0.030, "foreign": 0.120, "I_median": 0.66}, "S1, T_15, m 50 direct (SNIPER.md, SPEC §7)"),
    "t10": ({"own": 0.610, "cross": 0.276, "random": 0.005, "foreign": 0.016, "I_median": 0.46}, "S2, T_10, m 50 direct (SNIPER.md, SPEC §7)"),
    "s3_t10_m20": ({"own": 0.388, "cross": 0.184, "random": 0.014, "foreign": 0.020, "I_median": 0.46}, "S3, T_10, m 20 direct (S3.md §3)")}


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def close(x, y) -> bool:
    if isinstance(x, (int, np.integer)) and isinstance(y, (int, np.integer)):
        return int(x) == int(y)
    x, y = float(x), float(y)
    return (np.isnan(x) and np.isnan(y)) or abs(x - y) <= EQ_TOL


def fall_stats(before, after) -> dict:
    """infra/pg/reuse_ablate.job_fall plus the job record's a_P means: the fall over contexts with a_P > 0."""
    b, a = np.asarray(before, np.float64), np.asarray(after, np.float64)
    pos = b > 0
    f = (b[pos] - a[pos]) / b[pos]
    return {"mean": float(f.mean()) if pos.any() else float("nan"), "median": float(np.median(f)) if pos.any() else float("nan"),
            "n_pos": int(pos.sum()), "n": int(b.size), "a_before_mean": float(np.asarray(before).mean()), "a_after_mean": float(np.asarray(after).mean())}


def cancel(own: float, rand: float, n_pos: int) -> dict:
    room = not (own >= CANCEL_RATIO * abs(rand))
    few = n_pos < MIN_POS
    return {"no_room": bool(room), "under_3_positive": bool(few), "cancelled": bool(room or few)}


def arm_key(x: str, m: int) -> str:
    return "identity" if x == "identity" else f"{x}_direct_m{m}"


def set_of(z, i: int) -> set:
    return {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}


def read_arms(d, rec_falls: dict, path: str, arms, m: int, where: str):
    """Falls of `arms` recomputed from the npz and checked against the metrics record; s = |own & cross| / m from the banked sets."""
    z = np.load(d / path)
    names = list(z["arm"])
    out = {}
    for x in arms:
        k = arm_key(x, m)
        st = fall_stats(z["a_before"], z["a_after"][names.index(k)])
        for f in FALL_FIELDS:
            assert close(st[f], rec_falls[k][f]), (where, k, f, st[f], rec_falls[k][f], "npz and metrics.json disagree")
        out[x] = st
    s = len(set_of(z, names.index(arm_key("own", m))) & set_of(z, names.index(arm_key("cross", m)))) / m
    return out, s


# ------------------------------------------------------------------------------------------ one load
def read_job(d, jid: str, v: dict, m: int, label: str, swap) -> dict:
    bank, s = read_arms(d, v["falls"], v["falls_path"], ARMS, m, f"{d}:{jid}")
    k = f"direct_m{m}"
    I = SF.ratio(bank["cross"]["mean"], bank["own"]["mean"])
    c = cancel(bank["own"]["mean"], bank["random"]["mean"], bank["own"]["n_pos"])
    cf = bank["cross"]["mean"] - bank["foreign"]["mean"]
    assert close(I, v["I"][k]) and close(s, v["s"][k]) and c == v["cancel"][k], (d, jid, I, v["I"][k], s, v["s"][k], c, v["cancel"][k])
    assert close(cf, v["foreign_contrast"]["direct"][f"cross_minus_foreign_m{m}"]), (d, jid, cf)
    assert v.get("label", label) == label, (d, jid, v.get("label"), label)
    f = dict(bank)
    if swap:
        f[swap[0]], f[swap[1]] = bank[swap[1]], bank[swap[0]]
    n_pos = bank["own"]["n_pos"]
    cc = cancel(f["own"]["mean"], f["random"]["mean"], n_pos)
    return {"job": jid, "pole": v["pole"], "neuron": UA.neuron_of(v["pole"]), "layer": v["layer"], "tercile": v["tercile"], "birth": v["birth"], "label": label,
            "falls": f, "I": SF.ratio(f["cross"]["mean"], f["own"]["mean"]), "s": s, "cross_minus_foreign": f["cross"]["mean"] - f["foreign"]["mean"],
            "cancel": cc, "cancelled": cc["cancelled"], "cancelled_own_random_swapped": cancel(f["random"]["mean"], f["own"]["mean"], n_pos)["cancelled"],
            "n_pos": n_pos, "n": bank["own"]["n"], "falls_path": rel(d / v["falls_path"]), "foreign_pole": v["foreign"]["pole"],
            "ceiling_split": v.get("ceiling_split"), "bank": {"falls": bank, "I": I, "s": s, "cancelled": c["cancelled"], "cross_minus_foreign": cf}}


def read_ceiling(d, name: str, v: dict, m: int) -> dict:
    """A ceiling split read on side 2: I_ceil = cross D(side 1) / own D(side 2)."""
    f, s = read_arms(d, v["side2"]["falls"], v["side2"]["falls_path"], ("identity", "own", "cross"), m, f"{d}:{name}")
    I = SF.ratio(f["cross"]["mean"], f["own"]["mean"])
    assert close(I, v["I_ceil_m"][f"m{m}"]) and close(s, v["s_m"][f"m{m}"]), (d, name, I, s)
    L = UA.layer_of(v["pole"])
    return {"split": name, "pole": v["pole"], "neuron": UA.neuron_of(v["pole"]), "layer": L, "tercile": US.tercile(L), "I": I, "s": s, "falls": f,
            "n_sides": v["n_sides"], "falls_path": rel(d / v["side2"]["falls_path"])}


def identity_recomputed(d, m: int) -> dict:
    """The identity gate over every falls/*.npz of a load: max |fall| of the identity arm, and own drivers at m (its failing input) over 1e-3."""
    mx, n, nf, nfo = 0.0, 0, 0, 0
    for p in sorted((d / "falls").glob("*.npz")):
        z = np.load(p)
        if "arm" not in z.files:        # count-matched draws: no arms
            continue
        names, b = list(z["arm"]), z["a_before"].astype(np.float64)
        if "identity" in names:
            x = np.abs((b - z["a_after"][names.index("identity")]) / b)
            mx, n = max(mx, float(np.nanmax(x))), n + x.size
        if arm_key("own", m) in names:
            x = np.abs((b - z["a_after"][names.index(arm_key("own", m))]) / b)
            nf, nfo = nf + x.size, nfo + int((x > ID_TOL).sum())
    return {"max_abs_fall": mx, "n_contexts": n, "failing_input_n": nf, "failing_input_n_over_tol": nfo}


def read_load(d, step: str, t: int, m: int, by_job: dict, labels: dict, swap, birth_load: bool, expect_ceilings: bool, items_sha: str) -> dict:
    p = d / "metrics.json"
    out = {"step": step, "t": f"T_{t}", "dir": rel(d), "metrics": rel(p), "rows": {}, "ceilings": {}}
    if not p.exists():
        return {**out, "ok": False, "why": "missing: no metrics.json"}
    mt = json.loads(p.read_text())
    kn, co, idn = mt.get("known_number"), mt.get("completeness"), mt.get("identity")
    out.update({"status": mt.get("status"), "revision": mt.get("revision"), "pg_git_sha": mt.get("pg_git_sha"), "items_sha256": mt.get("items_sha256"),
                "known_number": kn, "completeness": co, "identity": idn, "linearity": mt.get("linearity")})
    why = [w for w, bad in (("status is not done", mt.get("status") != "done"), ("known number failed or absent", not (kn and kn["pass"] and kn["failing_input_failed"])),
                            ("completeness failed or absent", not (co and co["pass"] and co["failing_input_failed"])),
                            ("identity failed or absent", not (idn and idn["pass"] and idn["failing_input_failed"]))) if bad]
    if why:
        return {**out, "ok": False, "why": "; ".join(why)}
    assert mt["t"] == f"T_{t}", (p, mt["t"], t)
    assert mt["items_sha256"] == items_sha, (p, "the load read other items than --items", mt["items_sha256"], items_sha)
    rec = identity_recomputed(d, m)
    for k in rec:
        assert close(rec[k], idn[k]), (p, "identity recomputed from falls/ differs from metrics.json", k, rec[k], idn[k])
    rows = {}
    for jid, v in mt["jobs"].items():
        j = by_job[jid]
        assert (v["pole"], v["layer"], v["birth"]) == (j["pole"], j["layer"], j["birth"]) and v["tercile"] == j["tercile"] == US.tercile(v["layer"]), (p, jid)
        assert not birth_load or j["birth"] == t, (p, jid, "a job read at a birth load is not born there")
        rows[jid] = read_job(d, jid, v, m, labels[jid], swap)
    want = {x for x, j in by_job.items() if j["birth"] == t} if birth_load else set(by_job)
    assert set(rows) == want, (p, "jobs read differ from the jobs this load must read", sorted(set(rows) ^ want)[:5])
    ceil = {}
    if birth_load and expect_ceilings:
        for jid, r in rows.items():
            key = f"{r['pole']}__c{by_job[jid]['ceiling']['c']}"
            assert r["ceiling_split"] == key and key in mt["ceiling"], (p, jid, r["ceiling_split"], "ceiling_split does not resolve")
            if key not in ceil:
                ceil[key] = read_ceiling(d, key, mt["ceiling"][key], m)
            r["I_ceil"] = ceil[key]["I"]
        assert set(ceil) == set(mt["ceiling"]), (p, "ceiling splits read that no job names")
    b = [r["bank"] for r in rows.values()]
    med = {x: float(np.nanmedian([x_["falls"][x]["mean"] for x_ in b])) for x in ("own", "cross", "random", "foreign")}
    med.update({"I_median": float(np.nanmedian([x["I"] for x in b])), "s_median": float(np.nanmedian([x["s"] for x in b])),
                "cross_minus_foreign": float(np.nanmedian([x["cross_minus_foreign"] for x in b])), "n_cancelled": sum(x["cancelled"] for x in b), "n_jobs": len(b)})
    summ = mt["summary"]["by_ranking_m"][f"direct_m{m}"]
    for k in ("own", "cross", "random", "foreign", "I_median", "s_median", "cross_minus_foreign", "n_cancelled"):
        assert close(med[k], summ[k]), (p, "median over the load's jobs differs from metrics.json summary", k, med[k], summ[k])
    return {**out, "ok": True, "why": None, "rows": rows, "ceilings": ceil, "medians": med, "identity_recomputed": rec}


# ------------------------------------------------------------------------------------------ the S3 references
def references(d, setting: dict, weights: dict, m: int) -> dict:
    """Planted and setting-ceiling references at T_15 from the S3 bank, as s3_freeze.py reads them; each recomputed from its npz."""
    p = d / "metrics.json"
    mt = json.loads(p.read_text())
    assert mt["status"] == "done" and mt["known_number"]["pass"] and mt["identity"]["pass"] and mt["identity"]["failing_input_failed"], p
    shared = {c["split"]: c["shared_with_primary"] for c in setting["ceilings"]}
    assert set(mt["ceiling"]) == set(shared), "the S3 bank's ceilings are not the setting set's splits"
    pairs = []
    for u, v in mt["planted"].items():
        z = np.load(d / v["count_matched"]["falls_path"])
        I_d = SF.draws_I(z, m)
        assert np.allclose(I_d, np.asarray(v["count_matched"]["I_draws"][f"m{m}"], float), rtol=1e-5, atol=1e-7, equal_nan=True), (u, "draw I differs")
        I_cm = SF.finite_median(I_d)
        assert close(I_cm, v["count_matched"]["I_median"][f"m{m}"]), (u, I_cm)
        lab, s_lab = read_arms(d, v["labels"]["falls"], v["labels"]["falls_path"], ("own", "cross"), m, f"{d}:{u}")
        sh, _ = read_arms(d, v["shuffled"]["falls"], v["shuffled"]["falls_path"], ("own", "cross"), m, f"{d}:{u} shuffled")
        I_full, I_sh = SF.ratio(lab["cross"]["mean"], lab["own"]["mean"]), SF.ratio(sh["cross"]["mean"], sh["own"]["mean"])
        assert close(I_full, v["labels"]["I_m"][f"m{m}"]) and close(I_sh, v["shuffled"]["I_m"][f"m{m}"]) and close(s_lab, v["labels"]["s_m"][f"m{m}"]), u
        pairs.append({"unit": u, "layer": v["layer"], "tercile": US.tercile(v["layer"]), "I_cm": I_cm, "I_full": I_full, "I_shuffled": I_sh, "s": s_lab,
                      "artifact": [rel(d / v["count_matched"]["falls_path"]), rel(d / v["labels"]["falls_path"]), rel(d / v["shuffled"]["falls_path"])]})
    ceil = [{**read_ceiling(d, n, v, m), "shared_with_primary": shared[n]} for n, v in mt["ceiling"].items()]
    return {"metrics": rel(p), "pairs": pairs, "ceilings": ceil, "weights": weights}


def planted_block(pairs: list, key: str, weights: dict) -> dict:
    by_ter = {t: np.array([r[key] for r in pairs if r["tercile"] == t and np.isfinite(r[key])]) for t in (0, 1, 2)}
    pv = np.concatenate([by_ter[t] for t in (0, 1, 2)])
    point, draws = UA.planted_median(by_ter, weights, N_BOOT, SEED)
    return {"key": key, "point": point, "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "draws": draws, "by_ter": by_ter, "pv": pv,
            "bands": {t: (float(np.percentile(v, 5)), float(np.percentile(v, 95))) for t, v in by_ter.items() if v.size},
            "tercile_medians": {t: float(np.median(v)) for t, v in by_ter.items() if v.size}, "p95": float(np.percentile(pv, 95)), "n_pairs": int(pv.size)}


def room_block(ceil: list, pv, shuf) -> dict:
    cby = {}
    for c in ceil:
        if np.isfinite(c["I"]):
            cby.setdefault(c["neuron"], []).append(c["I"])
    cv = np.concatenate([np.array(v) for v in cby.values()])
    m_r = UA.room_margin({n: np.array(v) for n, v in cby.items()}, pv, N_BOOT, SEED)
    cns = np.array([c["I"] for c in ceil if not c["shared_with_primary"] and np.isfinite(c["I"])])
    cb = US.boot_neurons(cby, lambda rs: float(np.median(rs)), N_BOOT, SEED)
    return {"room": UA.delta(cv, pv), "m_r": m_r, "line": max(US.ROOM_FLOOR, m_r), "failing_input_shuffled": UA.delta(cv, shuf),
            "room_not_shared": UA.delta(cns, pv), "n_splits": len(ceil), "n_not_shared": int(cns.size), "n_neurons": len(cby),
            "ceiling_median": float(np.median(cv)), "ceiling_lo": cb["lo"], "ceiling_hi": cb["hi"], "ceiling_median_not_shared": float(np.median(cns))}


# ------------------------------------------------------------------------------------------ statistics over jobs
def by_neuron(rows: list) -> dict:
    out = {}
    for r in rows:
        out.setdefault(r["neuron"], []).append(r)
    return out


def boot(rows: list, stat, artifact) -> dict:
    """Percentile bootstrap over neurons of stat(rows); None-valued when no row exists."""
    if not rows:
        return {"value": None, "lo": None, "hi": None, "n_rows": 0, "n_neurons": 0, "reason": "no row", "artifact": artifact}
    b = US.boot_neurons(by_neuron(rows), stat, N_BOOT, SEED)
    return {"value": b["point"], "lo": b["lo"], "hi": b["hi"], "n_rows": b["n_rows"], "n_neurons": b["n_units"], "n_nonfinite_draws": b["n_nonfinite_draws"],
            "n_boot": N_BOOT, "seed": SEED, "artifact": artifact}


def med_of(key):
    return lambda rs: float(np.median([r[key] for r in rs]))


def readable(b: dict) -> bool:
    return b["value"] is not None and b["lo"] is not None and np.isfinite(b["lo"]) and np.isfinite(b["hi"])


def quart(xs) -> dict:
    v = np.asarray([x for x in xs if np.isfinite(x)], float)
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)), "n": int(v.size)} if v.size else {"median": None, "n": 0}


def abs_falls(rows: list, artifact) -> dict:
    return {"n_jobs": len(rows), "artifact": artifact, **{x: {"fall": quart([r["falls"][x]["mean"] for r in rows]), "a_before_mean": quart([r["falls"][x]["a_before_mean"] for r in rows]),
                                                             "a_after_mean": quart([r["falls"][x]["a_after_mean"] for r in rows])} for x in ARMS}}


def vs_planted(b: dict, pl: dict) -> dict:
    if not readable(b):
        return {"overlap": None, "side": "cannot be read: interval undefined"}
    return US.rule_median(b["lo"], b["hi"], pl["lo"], pl["hi"])


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-run", required=True, help="<dir>/t15, <dir>/t<nn> (or s1, s2 with --dry-run-s1s2)")
    ap.add_argument("--s3-run", default=str(REPO / "studies/reuse/results/sniper/2"), help="<dir>/t15: the planted and setting-ceiling references")
    ap.add_argument("--s3-json", default=str(REPO / "studies/reuse/results/sniper/S3.json"))
    ap.add_argument("--items", default=None, help="default primary_items.json (sniper_items.json with --dry-run-s1s2)")
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--manifest", default=str(REPO / "studies/reuse/inputs/manifest_b972b00ceff4.json"))
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC.md"))
    ap.add_argument("--frozen-planted", default="0.174,0.116,0.223", help="SPEC §3: planted median, lo, hi at m 50")
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/primary"))
    ap.add_argument("--dry-run-s1s2", action="store_true")
    ap.add_argument("--swap", nargs=2, default=None, metavar=("ARM", "ARM"))
    ap.add_argument("--shuffle-planted", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    swap = tuple(a.swap) if a.swap else None
    assert swap is None or set(swap) in ({"own", "random"}, {"cross", "foreign"}), f"--swap takes own random or cross foreign, not {swap}"
    assert not (swap and a.shuffle_planted), "one failing input at a time"
    mode = f"swap_{'_'.join(sorted(swap))}" if swap else "shuffle_planted" if a.shuffle_planted else None
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    items_path = a.items or str(REPO / ("studies/reuse/inputs/sniper_items.json" if a.dry_run_s1s2 else "studies/reuse/inputs/primary_items.json"))
    items, setting = json.loads(pathlib.Path(items_path).read_text()), json.loads(pathlib.Path(a.setting).read_text())
    by_job = {j["job"]: j for j in items["jobs"]}
    N = len(by_job)
    if a.dry_run_s1s2:
        lab = {j["job"]: j["label"] for j in setting["setting_jobs"]}
        labels = {x: lab[x] for x in by_job}
        label_source = f"{rel(a.setting)} -> setting_jobs[].label (build_items.py lab(), sample 0); the sniper items carry no label"
        manifest_check = None
    else:
        labels = {x: j["label"] for x, j in by_job.items()}
        label_source = f"{rel(items_path)} -> jobs[].label"
        cnt = collections.Counter(labels.values())
        mc = json.loads(pathlib.Path(a.manifest).read_text())["counts"]
        assert (N, cnt["related"], cnt["unrelated"]) == (mc["primary"], mc["primary_related"], mc["primary_unrelated"]), (N, cnt, mc)
        manifest_check = {"n": N, "related": cnt["related"], "unrelated": cnt["unrelated"], "artifact": rel(a.manifest)}
    assert set(labels.values()) <= {"related", "unrelated"}, collections.Counter(labels.values())
    items_sha = sha256(items_path)
    weights = {t: sum(j["tercile"] == t for j in items["jobs"]) / N for t in (0, 1, 2)}
    births = sorted({j["birth"] for j in items["jobs"]})
    assert births and max(births) < 15, births
    steps = [("t15", 15)] + [(f"t{n:02d}", n) for n in births]
    run = pathlib.Path(a.primary_run)
    dirs = {"t15": run / "s1", "t10": run / "s2"} if a.dry_run_s1s2 else {s: run / s for s, _ in steps}
    assert set(dirs) == {s for s, _ in steps}, (sorted(dirs), steps)
    loads = {s: read_load(dirs[s], s, n, M, by_job, labels, swap, s != "t15", not a.dry_run_s1s2, items_sha) for s, n in steps}
    metrics_paths = [loads[s]["metrics"] for s, _ in steps]
    falls_glob = [rel(dirs[s]) + "/falls/*.npz" for s, _ in steps]
    ART = metrics_paths + falls_glob
    birth_art = [loads[s]["metrics"] for s, _ in steps[1:]] + [rel(dirs[s]) + "/falls/*.npz" for s, _ in steps[1:]]

    # ------------------------------------------------------------------------ references, checked against S3.json and the frozen values
    s3dir = pathlib.Path(a.s3_run) / "t15"
    ref = references(s3dir, setting, weights, M)
    s3 = json.loads(pathlib.Path(a.s3_json).read_text())["by_m"][f"m{M}"]
    pl_lab = planted_block(ref["pairs"], "I_cm", weights)
    shuf = np.array([r["I_shuffled"] for r in ref["pairs"] if np.isfinite(r["I_shuffled"])])
    room_lab = room_block(ref["ceilings"], pl_lab["pv"], shuf)
    fz = [float(x) for x in a.frozen_planted.split(",")]
    for got, want, what in ((pl_lab["point"], s3["planted"]["weighted_median"], "planted median vs S3.json"), (pl_lab["lo"], s3["planted"]["weighted_median_lo"], "planted lo vs S3.json"),
                            (pl_lab["hi"], s3["planted"]["weighted_median_hi"], "planted hi vs S3.json"), (pl_lab["point"], fz[0], "planted median vs frozen"),
                            (pl_lab["lo"], fz[1], "planted lo vs frozen"), (pl_lab["hi"], fz[2], "planted hi vs frozen"),
                            (room_lab["room"], s3["room"]["room"], "room vs S3.json"), (room_lab["failing_input_shuffled"], s3["room"]["failing_input_shuffled"], "room failing input vs S3.json"),
                            (room_lab["room_not_shared"], s3["room"]["room_not_shared_with_primary"], "room on splits not shared vs S3.json"),
                            (room_lab["m_r"], s3["room"]["m_r"], "m_r vs S3.json"), (room_lab["ceiling_median"], s3["ceiling"]["median"], "ceiling median vs S3.json")):
        assert abs(got - want) <= FROZEN_TOL, (what, got, want)
    pl = planted_block(ref["pairs"], "I_shuffled", weights) if a.shuffle_planted else pl_lab
    room = room_block(ref["ceilings"], pl["pv"], shuf) if a.shuffle_planted else room_lab
    ref_art = [ref["metrics"], rel(s3dir) + "/falls/*__planted_draws.npz", rel(s3dir) + "/falls/*__planted.npz", rel(s3dir) + "/falls/*_ceiling_side2.npz"]

    # ------------------------------------------------------------------------ jobs at birth and at T_15
    B = {x: r for s, _ in steps[1:] if loads[s]["ok"] for x, r in loads[s]["rows"].items()}
    T = loads["t15"]["rows"] if loads["t15"]["ok"] else {}
    for x in set(B) & set(T):
        assert B[x]["foreign_pole"] == T[x]["foreign_pole"], (x, "the birth load did not read T_15's foreign choice")
    run_b = [B[x] for x in by_job if x in B]
    live_b = [r for r in run_b if not r["cancelled"]]
    live_t = [T[x] for x in by_job if x in T and not T[x]["cancelled"]]
    both = [{"job": x, "neuron": B[x]["neuron"], "I_birth": B[x]["I"], "I_T15": T[x]["I"], "d": T[x]["I"] - B[x]["I"]}
            for x in by_job if x in B and not B[x]["cancelled"] and x in T and not T[x]["cancelled"]]
    for r in live_b + live_t:
        assert np.isfinite(r["I"]), (r["job"], "a live job with a non-finite I")
    ceils = [{**c, "step": s} for s, _ in steps[1:] if loads[s]["ok"] for c in loads[s]["ceilings"].values()]
    not_run = {s: {"why": loads[s]["why"], "n_jobs": sum(j["birth"] == n for j in by_job.values())} for s, n in steps[1:] if not loads[s]["ok"]}
    count = {"n_jobs": N, "run": len(run_b), "not_run": N - len(run_b), "not_run_by_load": not_run, "cancelled_at_birth": len(run_b) - len(live_b),
             "live_at_birth": len(live_b), "read_at_T15": len(T), "live_at_T15": len(live_t), "live_at_both": len(both), "artifact": metrics_paths}

    # ------------------------------------------------------------------------ gates
    gates = {}
    for s, n in steps:
        L = loads[s]
        kn, co, idn = L.get("known_number"), L.get("completeness"), L.get("identity")
        kb = [np.asarray(x, float) for x in items["known"]["a_bank"][f"T_{n}"]]
        gates[f"known_number {s}"] = {"value": kn["ratio"] if kn else None, "tol": US.KNOWN_TOL,
                                      "failing_input": {"input": kn["failing_input"] if kn else "the previous grid checkpoint's bank", "value": kn["wrong_ratio"] if kn else None},
                                      "identity": {"value": float(np.median([US.known_ratio(x, x) for x in kb])), "reason": "the bank against itself"},
                                      "pass": bool(kn and kn["pass"]), "failing_input_failed": bool(kn and kn["failing_input_failed"]),
                                      "load_counts": L["ok"], "why": L["why"], "artifact": [L["metrics"], rel(items_path)]}
        gates[f"completeness {s}"] = {"value": co["median_err_over_pole_max"] if co else None, "tol": US.COMPLETE_TOL,
                                      "failing_input": {"input": "the column from the wrong layer", "value": co["wrong_layer"] if co else None},
                                      "identity": {"value": None, "reason": "no identity input is banked for completeness"},
                                      "pass": bool(co and co["pass"]), "failing_input_failed": bool(co and co["failing_input_failed"]), "artifact": [L["metrics"]]}
        rc = L.get("identity_recomputed")
        gates[f"identity {s}"] = {"value": rc["max_abs_fall"] if rc else (idn["max_abs_fall"] if idn else None), "n_contexts": idn["n_contexts"] if idn else None, "tol": ID_TOL,
                                  "failing_input": {"input": f"own drivers, m {M} direct", "value": idn["failing_input_n_over_tol"] if idn else None, "n": idn["failing_input_n"] if idn else None,
                                                    "median_abs_fall": idn["failing_input_median_abs_fall"] if idn else None},
                                  "identity": {"value": None, "reason": "the gate is read on the identity arm itself; its value is the identity value"},
                                  "recomputed_from_falls": rc is not None, "pass": bool(idn and idn["pass"]), "failing_input_failed": bool(idn and idn["failing_input_failed"]),
                                  "artifact": [L["metrics"], L["dir"] + "/falls/*.npz"]}
    own_b = float(np.median([r["falls"]["own"]["mean"] for r in run_b])) if run_b else None
    rnd_b = float(np.median([r["falls"]["random"]["mean"] for r in run_b])) if run_b else None
    gates["positive_control"] = {"value": own_b, "n_jobs": len(run_b), "floor": FLOOR, "rule": "median own fall at m 50 over the jobs read at their birth load >= 0.25",
                                 "failing_input": {"input": "random-matched R in place of own: median fall must be under half of own", "value": rnd_b},
                                 "identity": {"value": float(np.median([r["falls"]["identity"]["mean"] for r in run_b])) if run_b else None, "reason": "median identity-arm fall at birth"},
                                 "pass": bool(run_b and own_b >= FLOOR), "failing_input_failed": bool(run_b and rnd_b < 0.5 * own_b), "artifact": birth_art}
    gates["room"] = {"value": room["room"], "line": room["line"], "m_r": room["m_r"], "value_not_shared": room["room_not_shared"], "n_splits": room["n_splits"],
                     "n_not_shared": room["n_not_shared"], "planted_used": pl["key"],
                     "failing_input": {"input": "planted side labels shuffled within pair (S3's shuffled arms, full sides)", "value": room["failing_input_shuffled"]},
                     "identity": {"value": None, "reason": "the identity arm gives own and cross falls of 0, so I is 0/0"},
                     "pass": bool(room["room"] >= room["line"]), "failing_input_failed": bool(room["failing_input_shuffled"] < room["line"]),
                     "s3_json_agreement": {"room": s3["room"]["room"], "failing_input": s3["room"]["failing_input_shuffled"], "tol": FROZEN_TOL, "artifact": rel(a.s3_json)},
                     "artifact": ref_art + [rel(a.setting)]}
    sh_c = sum(r["cancelled"] for r in run_b) / len(run_b) if run_b else None
    sh_f = sum(r["cancelled_own_random_swapped"] for r in run_b) / len(run_b) if run_b else None
    gates["cancel_share"] = {"value": sh_c, "n_cancelled": len(run_b) - len(live_b), "n_jobs": len(run_b), "line": US.CANCEL_MAX,
                             "failing_input": {"input": "own and random arms swapped in the bank (SPEC §5's sets of 7 contexts from no job were not run)", "value": sh_f},
                             "identity": {"value": None, "reason": "the cancel rule compares the own and random arms; the identity arm is neither"},
                             "pass": bool(run_b and sh_c < US.CANCEL_MAX), "failing_input_failed": bool(run_b and sh_f >= US.CANCEL_MAX), "artifact": birth_art}
    for g in gates.values():
        g["ok"] = bool(g["pass"] and g["failing_input_failed"])

    # ------------------------------------------------------------------------ rules
    plr = {"value": pl["point"], "lo": pl["lo"], "hi": pl["hi"], "artifact": ref_art}
    r2 = boot(live_b, med_of("cross_minus_foreign"), birth_art)
    specific = readable(r2) and r2["lo"] > 0
    r2["verdict"] = ("cannot be read: interval undefined" if not readable(r2) else "specific: the interval excludes 0 and is positive" if specific
                     else "not specific: the interval is not above 0")
    r1 = boot(live_b, med_of("I"), birth_art)
    c1 = vs_planted(r1, pl)
    r1.update({"planted": plr, "comparison": c1})
    r1["verdict"] = ("cannot be read: interval undefined" if c1["overlap"] is None else "refuted: the interval overlaps the planted median's" if c1["overlap"]
                     else "not refuted: no overlap and real I is higher" if c1["side"] == "real T higher" else "lower than planted, does not support H_reuse")
    r1["stamp"] = None if specific else "uninterpretable about reuse: R2 is not specific"
    r3 = boot(both, med_of("d"), ART)
    r3["verdict"] = ("cannot be read: interval undefined" if not readable(r3) else "consolidation: the interval is above 0" if r3["lo"] > 0
                     else "separation: the interval is below 0" if r3["hi"] < 0 else "no change: the interval includes 0")

    def rel_minus_unrel(rs):
        x, y = [r["I"] for r in rs if r["label"] == "related"], [r["I"] for r in rs if r["label"] == "unrelated"]
        return float(np.median(x) - np.median(y)) if x and y else float("nan")
    r4 = boot(live_b, rel_minus_unrel, birth_art + [label_source])
    rl, ul = [r for r in live_b if r["label"] == "related"], [r for r in live_b if r["label"] == "unrelated"]
    r4.update({"n_related_live": len(rl), "n_unrelated_live": len(ul), "median_I_related": float(np.median([r["I"] for r in rl])) if rl else None,
               "median_I_unrelated": float(np.median([r["I"] for r in ul])) if ul else None, "labels": label_source, "manifest_counts": manifest_check})
    r4["verdict"] = ("cannot be read: interval undefined" if not readable(r4) else "holds: the interval is above 0" if r4["lo"] > 0 else "refuted: the interval includes 0 or is below it")
    rules = {"R1": r1, "R2": r2, "R3": r3, "R4": r4}

    # ------------------------------------------------------------------------ reported, no rule
    band = pl["bands"]
    inside = lambda r, key: r["tercile"] in band and US.in_band(r[key], band[r["tercile"]])
    ceil_art = [rel(dirs[s]) + "/falls/*_ceiling_side2.npz" for s, _ in steps[1:]] + [loads[s]["metrics"] for s, _ in steps[1:]]
    rep = {}
    rep["s"] = {"jobs_at_birth": boot(live_b, med_of("s"), birth_art), "planted_median": float(np.median([r["s"] for r in ref["pairs"]])),
                "ceiling_median_setting": float(np.median([c["s"] for c in ref["ceilings"]])), "artifact_references": ref_art}
    if ceils:
        tagged = {}
        for r in live_b:
            tagged.setdefault(r["neuron"], []).append(("job", r))
        for c in ceils:
            tagged.setdefault(c["neuron"], []).append(("ceil", c))

        def p_stat(xs):
            j, c = [r for k, r in xs if k == "job"], [r for k, r in xs if k == "ceil" and np.isfinite(r["I"])]
            if not j or not c:
                return float("nan")
            f, fc = float(np.mean([inside(r, "I") for r in j])), float(np.mean([inside(r, "I") for r in c]))
            return US.packed_share(f, fc) if fc < 1 else float("nan")
        pb = US.boot_neurons(tagged, p_stat, N_BOOT, SEED)
        ceil_live = [c for c in ceils if np.isfinite(c["I"])]
        f = float(np.mean([inside(r, "I") for r in live_b])) if live_b else None
        fc = float(np.mean([inside(c, "I") for c in ceil_live]))
        rep["band_share"] = {"f_jobs_inside": f, "f_ceilings_inside": fc, "packed_share": {"value": pb["point"], "lo": pb["lo"], "hi": pb["hi"], "n_nonfinite_draws": pb["n_nonfinite_draws"]},
                             "bands": {str(t): v for t, v in band.items()}, "n_ceiling_splits": len(ceil_live), "artifact": birth_art + ceil_art + ref_art}
        rep["I_ceil_own_birth_ceilings"] = boot(ceil_live, med_of("I"), ceil_art)
        med_c = float(np.median([c["I"] for c in ceil_live]))
        jb, cb_ = by_neuron(live_b), by_neuron(ceil_live)
        keys = sorted(set(jb) | set(cb_))
        rng = np.random.default_rng(SEED)
        rat = np.full(N_BOOT, np.nan)
        for b in range(N_BOOT):
            pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
            j, c = [r["I"] for k in pick for r in jb.get(k, [])], [r["I"] for k in pick for r in cb_.get(k, [])]
            if j and c:
                rat[b] = (np.median(j) - pl["draws"][b]) / (np.median(c) - pl["draws"][b])
        ok = rat[np.isfinite(rat)]
        rep["position_own_ceilings"] = {"value": (r1["value"] - pl["point"]) / (med_c - pl["point"]) if r1["value"] is not None else None,
                                        "lo": float(np.percentile(ok, 2.5)) if ok.size > 1 else None, "hi": float(np.percentile(ok, 97.5)) if ok.size > 1 else None,
                                        "median_I_ceil": med_c, "rule": "(median I at birth - planted median) / (median I_ceil - planted median); neurons of jobs and ceilings resampled together, planted draws paired by draw number",
                                        "artifact": birth_art + ceil_art + ref_art}
    else:
        why = "no ceiling split was read at a birth load in this bank"
        rep["band_share"] = {"f_jobs_inside": float(np.mean([inside(r, "I") for r in live_b])) if live_b else None, "f_ceilings_inside": None, "packed_share": None,
                             "bands": {str(t): v for t, v in band.items()}, "reason": why, "artifact": birth_art + ref_art}
        rep["I_ceil_own_birth_ceilings"] = {"value": None, "reason": why}
        rep["position_own_ceilings"] = {"value": None, "reason": why}
    rep["position_setting_ceilings"] = {"value": (r1["value"] - pl["point"]) / (room["ceiling_median"] - pl["point"]) if r1["value"] is not None else None,
                                        "median_I_ceil_setting": room["ceiling_median"], "interval": None, "reason_no_interval": "point only: the setting ceilings are on other neurons than the jobs",
                                        "artifact": birth_art + ref_art}
    rep["I_by_tercile"] = {str(t): boot([r for r in live_b if r["tercile"] == t], med_of("I"), birth_art) for t in (0, 1, 2)}
    rep["absolute_falls"] = {"birth_run": abs_falls(run_b, birth_art), "birth_live": abs_falls(live_b, birth_art), "T15_run": abs_falls(list(T.values()), [loads["t15"]["metrics"]])}
    rep["linearity"] = {s: {"d_a_vs_sum_A_c": loads[s]["linearity"]["d_a_vs_sum_A_c"], "d_a_vs_sum_A": loads[s]["linearity"]["d_a_vs_sum_A"], "artifact": loads[s]["metrics"]}
                        if loads[s].get("linearity") else {"value": None, "reason": loads[s]["why"]} for s, _ in steps}
    un = boot(ul, med_of("I"), birth_art + [label_source])
    rep["I_unrelated_vs_planted"] = {**un, "planted": plr, "comparison": vs_planted(un, pl)}
    t15b = boot(live_t, med_of("I"), [loads["t15"]["metrics"]])
    rep["I_T15"] = {**t15b, "comparison": vs_planted(t15b, pl), "median_I_T15_live_at_both": float(np.median([r["I_T15"] for r in both])) if both else None,
                    "median_I_birth_live_at_both": float(np.median([r["I_birth"] for r in both])) if both else None}
    rep["medians_by_load"] = {s: {**loads[s]["medians"], "artifact": loads[s]["metrics"]} if loads[s]["ok"] else {"value": None, "reason": loads[s]["why"]} for s, _ in steps}
    references_out = {"planted": {"median": plr, "frozen": fz, "s3_json": {k: s3["planted"][k] for k in ("weighted_median", "weighted_median_lo", "weighted_median_hi")},
                                  "used": pl["key"], "weights": {str(t): w for t, w in weights.items()}, "tercile_medians": {str(t): v for t, v in pl["tercile_medians"].items()},
                                  "bands": {str(t): v for t, v in band.items()}, "p95": pl["p95"], "n_pairs": pl["n_pairs"], "pairs": ref["pairs"]},
                      "ceilings_setting": {"median": room["ceiling_median"], "lo": room["ceiling_lo"], "hi": room["ceiling_hi"], "median_not_shared": room["ceiling_median_not_shared"],
                                           "n_splits": room["n_splits"], "n_neurons": room["n_neurons"],
                                           "splits": [{k: c[k] for k in ("split", "pole", "tercile", "I", "s", "shared_with_primary", "falls_path")} for c in ref["ceilings"]]},
                      "room": {k: room[k] for k in ("room", "m_r", "line", "failing_input_shuffled", "room_not_shared")}, "artifact": ref_art}

    # ------------------------------------------------------------------------ dry run on the sniper banks: medians against SNIPER.md and S3.md
    checks = {}
    if a.dry_run_s1s2:
        meds = {s: loads[s]["medians"] for s in ("t15", "t10")}
        s3t10 = read_load(pathlib.Path(a.s3_run) / "t10", "s3_t10", 10, 20, by_job, labels, None, True, False, items_sha)
        meds["s3_t10_m20"] = s3t10["medians"]
        for k, (want, src) in EXPECTED_S1S2.items():
            checks[k] = {"source": src, "artifact": s3t10["metrics"] if k == "s3_t10_m20" else loads[k]["metrics"],
                         **{x: {"recomputed": meds[k][x], "expected": w, "match": abs(meds[k][x] - w) <= FROZEN_TOL} for x, w in want.items()}}
            assert all(v["match"] for v in checks[k].values() if isinstance(v, dict)), (k, checks[k])

    # ------------------------------------------------------------------------ outputs
    def strip(r):
        return {k: v for k, v in r.items() if k != "bank"}
    jobs_out = [{"job": x, "label": labels[x], "tercile": by_job[x]["tercile"], "birth": by_job[x]["birth"],
                 "birth_load": strip(B[x]) if x in B else None, "T15": strip(T[x]) if x in T else None} for x in by_job]
    res = {"inputs": {"primary_run": rel(run), "layout": "s1 as t15, s2 as t10 (sniper banks)" if a.dry_run_s1s2 else "t15 and t<nn> per birth", "items": rel(items_path),
                      "items_sha256": items_sha, "setting": rel(a.setting), "manifest": rel(a.manifest), "s3_run": rel(a.s3_run), "s3_json": rel(a.s3_json), "spec": rel(a.spec),
                      "m": M, "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode, "labels": label_source},
           "count": count, "loads": {s: {k: v for k, v in loads[s].items() if k not in ("rows", "ceilings", "linearity")} for s, _ in steps},
           "gates": gates, "rules": rules, "reported": rep, "references": references_out, "dry_run_checks": checks, "jobs": jobs_out,
           "ceilings_at_birth": ceils}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "GRID.md").write_text(grid(res, a.spec, rel(out / "verdict.json")))

    # ------------------------------------------------------------------------ one line per gate and rule
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])}"
              f"{'' if g['identity']['value'] is not None else ' (' + g['identity']['reason'] + ')'} -> {'pass' if g['ok'] else 'FAIL'}"
              f"{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"RULE R1: median I at birth {iv(r1)} on {r1['n_rows']} live jobs vs planted {iv(plr)} -> {r1['verdict']}{'; ' + r1['stamp'] if r1['stamp'] else ''}")
    print(f"RULE R2: median cross - foreign at birth {iv(r2)} -> {r2['verdict']}")
    print(f"RULE R3: median I_T15 - I_birth {iv(r3)} on {r3['n_rows']} jobs live at both -> {r3['verdict']}")
    print(f"RULE R4: median I related - unrelated {iv(r4)} ({r4['n_related_live']} related, {r4['n_unrelated_live']} unrelated live) -> {r4['verdict']}")
    for k, c in checks.items():
        print(f"CHECK {k} ({c['source']}): " + ", ".join(f"{x} {v['recomputed']:.3f} vs {v['expected']:.3f}" for x, v in c.items() if isinstance(v, dict)) + " -> match")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        target = {"swap_own_random": [("gate positive_control failed", not gates["positive_control"]["ok"]), ("gate cancel_share failed", not gates["cancel_share"]["ok"])],
                  "shuffle_planted": [("gate room failed", not gates["room"]["ok"])],
                  "swap_cross_foreign": [("rule R2 read not specific", r2["verdict"].startswith("not specific"))]}[mode]
        if all(hit for _, hit in target):
            print(f"FAILING_INPUT {mode}: {', '.join(n for n, _ in target)}, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, hit in target if not hit)}; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_OK", rel(out / "verdict.json"))


def count_line(c: dict) -> str:
    nr = "; ".join(f"{s}: {v['n_jobs']} jobs, {v['why']}" for s, v in c["not_run_by_load"].items())
    return (f"Jobs over {c['n_jobs']}: run {c['run']}, not run {c['not_run']}{' (' + nr + ')' if nr else ''}, cancelled at birth {c['cancelled_at_birth']}, "
            f"live at birth {c['live_at_birth']}, live at both checkpoints {c['live_at_both']}.")


def grid(r: dict, spec_path: str, json_path: str) -> str:
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, c = r["gates"], r["rules"], r["count"]
    spec = pathlib.Path(spec_path).read_text().split("\n\n")
    quote = [p for p in spec if p.startswith("Coordinator's expectation at freeze")]
    assert len(quote) == 1, "SPEC §11's freeze expectation paragraph is not found exactly once"
    kn = {k: v for k, v in g.items() if k.startswith("known_number")}
    co = {k: v for k, v in g.items() if k.startswith("completeness")}
    idn = {k: v for k, v in g.items() if k.startswith("identity")}
    pv = lambda x: "pass" if x else "FAIL"
    vals = lambda d, k: [v[k] for v in d.values() if v[k] is not None]
    fi = lambda d: [v["failing_input"]["value"] for v in d.values() if v["failing_input"]["value"] is not None]
    pc, rm, cs = g["positive_control"], g["room"], g["cancel_share"]
    L = [count_line(c), "", f"# REUSE primary verdict: SPEC §11 and §13.2 filled{' (failing input: ' + r['inputs']['failing_input_mode'] + ')' if r['inputs']['failing_input_mode'] else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Live = read at the load and not cancelled. Intervals: 95% percentile bootstrap over neurons, "
         f"2,000 draws, seed 0; the planted median's over pairs within tercile. m 50, direct ranking, mean replacement.", "",
         "| prediction | predicted | observed | verdict |", "|---|---|---|---|"]
    r1 = R["R1"]
    L.append(f"| R1 H_reuse | no point registered | median I at birth {iv(r1)} on {r1['n_rows']} live jobs ({r1['n_neurons']} neurons) against planted median {iv(r1['planted'])} | "
             f"{r1['verdict']}{'; ' + r1['stamp'] if r1['stamp'] else ''} |")
    L.append(f"| R2 H_generic | no point registered | median cross − foreign at birth {iv(R['R2'])} | {R['R2']['verdict']} |")
    L.append(f"| R3 H_consolidate | no point registered | median I_T15 − I_birth {iv(R['R3'])} on {R['R3']['n_rows']} jobs live at both | {R['R3']['verdict']} |")
    L.append(f"| Positive control floor | ≥ 0.25 at frozen m | median own fall at birth {f3(pc['value'])} on {pc['n_jobs']} jobs; failing input median random {f3(pc['failing_input']['value'])}; "
             f"identity {f3(pc['identity']['value'])} | {pv(pc['ok'])} |")
    L.append(f"| Room | ≥ 0.20 | {f3(rm['value'])} on {rm['n_splits']} setting splits ({f3(rm['value_not_shared'])} on the {rm['n_not_shared']} not shared with a primary ceiling), "
             f"line {f3(rm['line'])} (m_r {f3(rm['m_r'])}); failing input, planted labels shuffled: {f3(rm['failing_input']['value'])}; identity null | {pv(rm['ok'])} |")
    r4 = R["R4"]
    L.append(f"| R4 H_related-share | no point registered; coordinator's expectation at freeze: near 0.1, interval may include 0 | median I related − unrelated {iv(r4)} "
             f"({r4['n_related_live']} related, {r4['n_unrelated_live']} unrelated live; medians {f3(r4['median_I_related'])}, {f3(r4['median_I_unrelated'])}) | {r4['verdict']} |")
    L.append(f"| Cancel share at birth | under 40% of 150 | {cs['n_cancelled']} of {cs['n_jobs']} = {f3(cs['value'])}; failing input, own and random swapped: {f3(cs['failing_input']['value'])}; "
             f"identity null; sets of 7 contexts from no job not run | {pv(cs['ok'])} |")
    nid = sum(v["n_contexts"] for v in idn.values() if v["n_contexts"] is not None)
    nfo = sum(fi(idn))
    nfn = sum(v["failing_input"]["n"] for v in idn.values() if v["failing_input"]["n"] is not None)
    L.append(f"| Identity | `\\|Δ\\| ≤ 1e-3` on every context at every load | max \\|Δ\\| {max(vals(idn, 'value')) if vals(idn, 'value') else 'null'} over {nid} contexts at "
             f"{len(idn)} loads; failing input (own drivers, m 50) over 1e-3 on {nfo} of {nfn} contexts | {pv(all(v['ok'] for v in idn.values()))} |")
    fe = lambda xs, f: "null" if not xs else f"{f(xs):.2e}"
    L.append(f"| Known number | ≤ 1e-2 at each of 11 loads; the failing input fails at each | {len(kn)} loads ({', '.join(k.split()[1] for k in kn)}; a checkpoint where "
             f"no job is born is not loaded); max ratio {fe(vals(kn, 'value'), max)}; min failing-input ratio {fe(fi(kn), min)}; completeness max {fe(vals(co, 'value'), max)}; "
             f"loads that count {sum(v['load_counts'] for v in kn.values())} of {len(kn)} | "
             f"{pv(all(v['ok'] for v in kn.values()) and all(v['ok'] for v in co.values()))} |")
    L += ["", f"> {quote[0].strip()}", "", "(SPEC §11, the coordinator's expectation at freeze, quoted unchanged; no rule attached.)", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
