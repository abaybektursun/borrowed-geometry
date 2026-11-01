"""REUSE S3 freeze numbers (studies/reuse/SPEC.md §2, §3, §5, §7). Offline, NumPy only, on the banked S3 outputs.

    python3 studies/reuse/scripts/s3_freeze.py --run studies/reuse/results/sniper/2 --s1 studies/reuse/results/sniper/1/s1/metrics.json \
        --primary studies/reuse/inputs/primary_items.json --setting studies/reuse/inputs/setting_items.json --out studies/reuse/results/sniper

At each m in (20, 50), T_15, direct ranking, mean replacement, sides capped at 12:
  planted I per pair: full sides (12 / 12), and count-matched: the median over the instance's 40 draws, each draw subsampling both sides to a primary
      job's (|J|, |O*|) and taking D from the subsampled sides (recomputed here from falls/<unit>__planted_draws.npz and checked against metrics.json).
      Reported beside it: a read-side-only count match (drivers from the full sides, J read set subsampled, 200 draws, seed 0), which needs no forward.
  planted band per tercile: 5th-95th percentile of count-matched planted I.
  planted median: tercile medians weighted by the primary set's tercile job counts; 95% interval from a bootstrap over pairs within tercile
      (2,000 draws, seed 0), unite_analysis.planted_median.
  ceiling median I_ceil over the setting set's splits; 95% interval from a bootstrap over neurons (2,000 draws, seed 0), unite_stats.boot_neurons.
  room = median I_ceil - 95th percentile of count-matched planted I (unite_analysis.delta); failing input: the same with planted I from the shuffled
      side labels; m_r = 2 x bootstrap SD of room, neurons for ceilings and pairs for planted (unite_analysis.room_margin, 2,000 draws, seed 0).
T_10, m 20: the 6 sniper jobs' medians of own, cross, random, foreign and I.
The m the rule picks (SPEC §2): the smallest of 20 and 50 with S1 median own fall >= 0.25 and room >= max(0.20, m_r).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from infra.pg import unite_analysis as UA  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

MS = (20, 50)
FLOOR, ROOM_FLOOR = 0.25, US.ROOM_FLOOR
N_BOOT, SEED, N_READ_DRAWS = 2000, 0, 200


def job_mean_fall(before, after) -> float:
    """reuse_ablate.job_fall: the mean fall over contexts with a_P > 0."""
    b, a = np.asarray(before, np.float64), np.asarray(after, np.float64)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan")


def ratio(x, y):
    return x / y if y != 0 else float("nan")


def finite_median(v):
    v = np.asarray(v, float)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")


def draws_I(z, m: int) -> np.ndarray:
    """I per draw from a planted draws bank: cross / own over the draw's subsampled J contexts."""
    b = z["a_before"]
    return np.array([ratio(job_mean_fall(b[j], z[f"cross_after_m{m}"][d][j]), job_mean_fall(b[j], z[f"own_after_m{m}"][d][j])) for d, j in enumerate(z["j"])])


def read_side_I(lab, m: int, counts, nO: int) -> float:
    """Count match of the read side only: drivers from the full sides (the planted unit's own and cross arms), J subsampled as
    unite_stats.planted_count_matched draws it (one rng per pair, seed 0, (n_J, n_O) from the primary counts), median over 200 draws."""
    names = list(lab["arm"])
    b, own, cross = lab["a_before"], lab["a_after"][names.index(f"own_direct_m{m}")], lab["a_after"][names.index(f"cross_direct_m{m}")]
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(N_READ_DRAWS):
        nj, no = counts[rng.integers(len(counts))]
        j = rng.choice(len(b), min(nj, len(b)), replace=False)
        rng.choice(nO, min(no, nO), replace=False)
        out.append(ratio(job_mean_fall(b[j], cross[j]), job_mean_fall(b[j], own[j])))
    return finite_median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="the pulled S3 run: <run>/t15 and <run>/t10")
    ap.add_argument("--s1", required=True)
    ap.add_argument("--primary", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, out = pathlib.Path(a.run), pathlib.Path(a.out)
    rel = lambda p: str(pathlib.Path(p).resolve().relative_to(REPO)) if pathlib.Path(p).resolve().is_relative_to(REPO) else str(p)
    t15p, t10p = run / "t15" / "metrics.json", run / "t10" / "metrics.json"
    m15, m10, s1 = (json.loads(pathlib.Path(p).read_text()) for p in (t15p, t10p, a.s1))
    primary, setting = json.loads(pathlib.Path(a.primary).read_text()), json.loads(pathlib.Path(a.setting).read_text())
    for m in (m15, m10):
        assert m["status"] == "done", m.get("status")
        assert m["known_number"]["pass"] and m["known_number"]["failing_input_failed"], m["known_number"]
        assert m["identity"]["pass"] and m["identity"]["failing_input_failed"], m["identity"]
    counts = primary["job_counts"]
    weights = {t: sum(j["tercile"] == t for j in primary["jobs"]) / len(primary["jobs"]) for t in (0, 1, 2)}
    shared = {c["split"]: c["shared_with_primary"] for c in setting["ceilings"]}
    assert set(m15["ceiling"]) == set(shared), "the run's ceilings are not the setting set's splits"
    assert len(m15["planted"]) == len(setting["planted"]), "the run did not read every planted pair"
    P15 = rel(t15p)
    res = {"inputs": {"t15": P15, "t10": rel(t10p), "s1": rel(a.s1), "primary": rel(a.primary), "setting": rel(a.setting),
                      "t15_items_sha256": m15["items_sha256"], "t10_items_sha256": m10["items_sha256"]},
           "weights": weights, "by_m": {}}

    # ------------------------------------------------------------------------ planted pairs
    plant = {}
    for u, v in m15["planted"].items():
        z = np.load(run / "t15" / v["count_matched"]["falls_path"])
        lab = np.load(run / "t15" / v["labels"]["falls_path"])
        row = {"unit": u, "layer": v["layer"], "tercile": US.tercile(v["layer"])}
        for m in MS:
            k = f"m{m}"
            I_d = draws_I(z, m)
            banked = np.asarray(v["count_matched"]["I_draws"][k], float)
            assert np.allclose(I_d, banked, rtol=1e-5, atol=1e-7, equal_nan=True), (u, m, "draw I recomputed from the npz differs from metrics.json")
            fl = v["labels"]["falls"]
            row[k] = {"I_full": v["labels"]["I_m"][k], "I_cm": finite_median(I_d), "I_cm_metrics": v["count_matched"]["I_median"][k],
                      "I_read_side": read_side_I(lab, m, counts, v["labels"]["n_O"]), "I_shuffled": v["shuffled"]["I_m"][k],
                      "own": fl[f"own_direct_m{m}"]["mean"], "cross": fl[f"cross_direct_m{m}"]["mean"], "random": fl[f"random_direct_m{m}"]["mean"],
                      "n_nonfinite_draws": int((~np.isfinite(I_d)).sum()), "s": v["labels"]["s_m"][k]}
            assert abs(row[k]["I_cm"] - row[k]["I_cm_metrics"]) < 1e-9 or (np.isnan(row[k]["I_cm"]) and np.isnan(row[k]["I_cm_metrics"])), (u, m)
        plant[u] = row

    # ------------------------------------------------------------------------ ceilings
    ceil = {}
    for name, v in m15["ceiling"].items():
        fl = v["side2"]["falls"]
        ceil[name] = {"pole": v["pole"], "neuron": v["pole"][:-1], "n_sides": v["n_sides"], "shared_with_primary": shared[name],
                      **{f"m{m}": {"I": v["I_ceil_m"][f"m{m}"], "own": fl[f"own_direct_m{m}"]["mean"], "cross": fl[f"cross_direct_m{m}"]["mean"],
                                   "random": fl[f"random_direct_m{m}"]["mean"], "s": v["s_m"][f"m{m}"]} for m in MS}}

    # ------------------------------------------------------------------------ per m: band, planted median, ceiling median, room, m_r
    s1_own = {m: s1["summary"]["by_ranking_m"][f"direct_m{m}"]["own"] for m in MS}
    for m in MS:
        k = f"m{m}"
        by_ter = {t: np.array([r[k]["I_cm"] for r in plant.values() if r["tercile"] == t and np.isfinite(r[k]["I_cm"])]) for t in (0, 1, 2)}
        pv = np.concatenate([by_ter[t] for t in (0, 1, 2)])
        shuf = np.array([r[k]["I_shuffled"] for r in plant.values() if np.isfinite(r[k]["I_shuffled"])])
        full = np.array([r[k]["I_full"] for r in plant.values() if np.isfinite(r[k]["I_full"])])
        rs = np.array([r[k]["I_read_side"] for r in plant.values() if np.isfinite(r[k]["I_read_side"])])
        point, draws = UA.planted_median(by_ter, weights, N_BOOT, SEED)
        cby = {}
        for c in ceil.values():
            if np.isfinite(c[k]["I"]):
                cby.setdefault(c["neuron"], []).append(c[k]["I"])
        cby = {n: np.array(v) for n, v in cby.items()}
        cv = np.concatenate(list(cby.values()))
        cb = US.boot_neurons({n: list(v) for n, v in cby.items()}, lambda rs_: float(np.median(rs_)), N_BOOT, SEED)
        room = UA.delta(cv, pv)
        m_r = UA.room_margin(cby, pv, N_BOOT, SEED)
        line = max(ROOM_FLOOR, m_r)
        fail = UA.delta(cv, shuf)
        cns = np.array([c[k]["I"] for c in ceil.values() if not c["shared_with_primary"] and np.isfinite(c[k]["I"])])
        res["by_m"][k] = {
            "planted": {"n_pairs": int(pv.size), "n_pairs_by_tercile": {str(t): int(by_ter[t].size) for t in (0, 1, 2)},
                        "band_by_tercile": {str(t): {"p5": float(np.percentile(by_ter[t], 5)), "p95": float(np.percentile(by_ter[t], 95)), "median": float(np.median(by_ter[t]))}
                                            for t in (0, 1, 2) if by_ter[t].size},
                        "weighted_median": point, "weighted_median_lo": float(np.percentile(draws, 2.5)), "weighted_median_hi": float(np.percentile(draws, 97.5)),
                        "p95_count_matched": float(np.percentile(pv, 95)), "median_count_matched": float(np.median(pv)),
                        "median_full_sides": float(np.median(full)), "p95_full_sides": float(np.percentile(full, 95)),
                        "median_read_side_only": float(np.median(rs)), "p95_read_side_only": float(np.percentile(rs, 95)),
                        "median_shuffled": float(np.median(shuf)), "p95_shuffled": float(np.percentile(shuf, 95)), "n_shuffled": int(shuf.size),
                        "median_own": float(np.median([r[k]["own"] for r in plant.values()])), "median_cross": float(np.median([r[k]["cross"] for r in plant.values()])),
                        "median_random": float(np.median([r[k]["random"] for r in plant.values()])),
                        "n_nonfinite_draws": int(sum(r[k]["n_nonfinite_draws"] for r in plant.values())),
                        "n_count_matched_equal_full": int(sum(abs(r[k]["I_cm"] - r[k]["I_full"]) < 1e-9 for r in plant.values())),
                        "n_read_side_equal_full": int(sum(abs(r[k]["I_read_side"] - r[k]["I_full"]) < 1e-9 for r in plant.values()))},
            "ceiling": {"n_splits": len(ceil), "n_finite": int(cv.size), "n_neurons": len(cby), "median": float(np.median(cv)), "lo": cb["lo"], "hi": cb["hi"],
                        "median_own": float(np.median([c[k]["own"] for c in ceil.values()])), "median_cross": float(np.median([c[k]["cross"] for c in ceil.values()])),
                        "median_random": float(np.median([c[k]["random"] for c in ceil.values()])),
                        "n_own_under_2_random": int(sum(not (c[k]["own"] >= 2 * abs(c[k]["random"])) for c in ceil.values())),
                        "median_not_shared_with_primary": float(np.median(cns)), "n_not_shared_with_primary": int(cns.size)},
            "room": {"room": room, "m_r": m_r, "line": line, "pass": bool(room >= line), "failing_input_shuffled": fail, "failing_input_failed": bool(fail < line),
                     "room_not_shared_with_primary": UA.delta(cns, pv), "room_full_sides": UA.delta(cv, full), "room_read_side_only": UA.delta(cv, rs)},
            "s1_median_own": s1_own[m], "s1_own_pass": bool(s1_own[m] >= FLOOR)}
    pick = next((m for m in MS if res["by_m"][f"m{m}"]["s1_own_pass"] and res["by_m"][f"m{m}"]["room"]["pass"]), None)
    res["rule"] = {"m": pick, "rule": "smallest of 20 and 50 with S1 median own fall >= 0.25 and S3 room >= max(0.20, m_r)",
                   "why": "no m clears both: the study stops with this report" if pick is None else f"m {pick} clears both"}

    # ------------------------------------------------------------------------ T_10, m 20, the sniper jobs
    t10 = m10["summary"]["by_ranking_m"]["direct_m20"]
    res["t10_m20"] = {**{x: t10[x] for x in ("own", "cross", "random", "foreign", "I_median", "s_median", "n_cancelled", "cross_minus_foreign")},
                      "jobs": {jid: {"own": v["falls"]["own_direct_m20"]["mean"], "cross": v["falls"]["cross_direct_m20"]["mean"], "random": v["falls"]["random_direct_m20"]["mean"],
                                     "foreign": v["falls"]["foreign_direct_m20"]["mean"], "I": v["I"]["direct_m20"], "s": v["s"]["direct_m20"],
                                     "cancelled": v["cancel"]["direct_m20"]["cancelled"], "n_J": v["n_J"], "n_O": v["n_O"], "foreign_pole": v["foreign"]["pole"]}
                               for jid, v in m10["jobs"].items()}}
    res["gates"] = {s: {"known_number": m["known_number"]["ratio"], "known_failing_input": m["known_number"]["wrong_ratio"],
                        "completeness": m["completeness"]["median_err_over_pole_max"], "completeness_failing_input": m["completeness"]["wrong_layer"],
                        "identity_max_abs_fall": m["identity"]["max_abs_fall"], "identity_n": m["identity"]["n_contexts"], "identity_failing_input": m["identity"]["failing_input"],
                        "identity_failing_input_n_over_tol": m["identity"]["failing_input_n_over_tol"], "identity_failing_input_n": m["identity"]["failing_input_n"],
                        "identity_failing_input_median_abs_fall": m["identity"]["failing_input_median_abs_fall"]} for s, m in (("t15", m15), ("t10", m10))}
    res["planted_pairs"], res["ceilings"] = plant, ceil
    run_info = run / "run.json"
    res["run"] = json.loads(run_info.read_text()) if run_info.exists() else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "S3.json").write_text(json.dumps(res, indent=1))
    (out / "S3.md").write_text(report(res, rel(out / "S3.json")))
    for m in MS:
        b = res["by_m"][f"m{m}"]
        print(f"m {m}: planted weighted median {b['planted']['weighted_median']:.3f} [{b['planted']['weighted_median_lo']:.3f}, {b['planted']['weighted_median_hi']:.3f}],"
              f" p95 {b['planted']['p95_count_matched']:.3f}; ceiling median {b['ceiling']['median']:.3f} [{b['ceiling']['lo']:.3f}, {b['ceiling']['hi']:.3f}];"
              f" room {b['room']['room']:.3f}, m_r {b['room']['m_r']:.3f}, line {b['room']['line']:.3f}, failing input {b['room']['failing_input_shuffled']:.3f}")
    print("rule:", res["rule"])
    print("S3_FREEZE_OK", rel(out / "S3.md"))


def f3(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3f}"


def report(r: dict, json_path: str) -> str:
    P, P10 = r["inputs"]["t15"], r["inputs"]["t10"]
    b20, b50 = r["by_m"]["m20"], r["by_m"]["m50"]
    pick = r["rule"]["m"]
    run = r["run"] or {}
    L = []
    L.append("# REUSE S3: room and the planted and ceiling references at m 20 and m 50, T_15; the sniper jobs at m 20, T_10\n")
    L.append(f"**The rule picks m = {pick}.**" if pick is not None else "**No m clears the rule: the study stops with this report.**")
    L.append(f" Room at m 20 is {f3(b20['room']['room'])} against the line {f3(b20['room']['line'])} (m_r {f3(b20['room']['m_r'])}); at m 50 it is "
             f"{f3(b50['room']['room'])} against {f3(b50['room']['line'])} (m_r {f3(b50['room']['m_r'])}). S1 median own fall: {f3(b20['s1_median_own'])} at m 20, "
             f"{f3(b50['s1_median_own'])} at m 50 (`{r['inputs']['s1']}` → `summary.by_ranking_m.direct_m<m>.own`). Rule: {r['rule']['rule']}.\n")
    L.append(f"Every number below is computed by `studies/reuse/scripts/s3_freeze.py` from `{P}` (T_15, `stage1-step1413814`) and its `falls/`, and from "
             f"`{P10}` (T_10, `stage1-step100000`); all of them are also in `{json_path}`. Direct ranking, mean replacement, every side capped at 12 contexts "
             "by rank. These are control and sniper numbers; they decide no hypothesis.\n")
    if run:
        L.append(f"Run: instance `{run.get('instance')}`, prefix `{run.get('prefix')}`, launched {run.get('launched_utc')}, STATUS `{run.get('status')}` at "
                 f"{run.get('status_utc')}: **{run.get('gpu_h')} GPU-h** (`{r['inputs']['t15'].rsplit('/', 2)[0]}/run.json`).\n")
    L.append("## 1. Gates, each with its failing input\n")
    L.append("| gate | T_15 step | T_10 step | failing input, T_15 / T_10 | artifact |")
    L.append("|---|---|---|---|---|")
    g15, g10 = r["gates"]["t15"], r["gates"]["t10"]
    L.append(f"| Known number, ≤ 1e-2 | {g15['known_number']:.2e} | {g10['known_number']:.2e} | previous grid checkpoint's bank: {f3(g15['known_failing_input'])} / {f3(g10['known_failing_input'])} | `metrics.json → known_number` |")
    L.append(f"| Completeness, ≤ 1e-2 | {g15['completeness']:.2e} | {g10['completeness']:.2e} | wrong layer: {f3(g15['completeness_failing_input'])} / {f3(g10['completeness_failing_input'])} | `→ completeness` |")
    L.append(f"| Identity, \\|Δ\\| ≤ 1e-3 on every context | max \\|Δ\\| {g15['identity_max_abs_fall']} on {g15['identity_n']} | {g10['identity_max_abs_fall']} on {g10['identity_n']} | "
             f"`{g15['identity_failing_input']}`: {g15['identity_failing_input_n_over_tol']}/{g15['identity_failing_input_n']} over 1e-3, median {f3(g15['identity_failing_input_median_abs_fall'])}; "
             f"`{g10['identity_failing_input']}`: {g10['identity_failing_input_n_over_tol']}/{g10['identity_failing_input_n']}, median {f3(g10['identity_failing_input_median_abs_fall'])} | `→ identity` |")
    for k, b in (("m20", b20), ("m50", b50)):
        ro = b["room"]
        L.append(f"| Room at {k[1:]}, ≥ max(0.20, m_r) | {f3(ro['room'])} (line {f3(ro['line'])}, {'pass' if ro['pass'] else 'fail'}) | — | planted side labels shuffled: {f3(ro['failing_input_shuffled'])} "
                 f"({'fails, as it must' if ro['failing_input_failed'] else 'PASSES: the gate cannot fail'}) | `{json_path} → by_m.{k}.room` |")
    L.append("")
    L.append("## 2. References at T_15\n")
    L.append(f"Planted: {b20['planted']['n_pairs']} pairs (layers 5, 15, 26 = terciles 0, 1, 2), `{P} → planted.<unit>`. Count-matched I is the median over 40 draws per pair; each "
             "draw takes a primary job's (|J|, |O*|) from `primary_items.json → job_counts`, subsamples both planted sides to it, takes D from the subsampled sides and reads the "
             "subsampled J contexts (`falls/<unit>__planted_draws.npz`, recomputed here and equal to `planted.<unit>.count_matched.I_draws`). Ceilings: the setting set's "
             f"{b20['ceiling']['n_splits']} distinct splits on {b20['ceiling']['n_neurons']} neurons, read on side 2 (`{P} → ceiling.<split>.I_ceil_m`).\n")
    L.append("| quantity | m 20 | m 50 | source |")
    L.append("|---|---|---|---|")
    row = lambda name, f, src: L.append(f"| {name} | {f(b20)} | {f(b50)} | {src} |")
    J = f"`{json_path} → by_m.<m>"
    row("planted median, weighted by primary tercile counts, [95% bootstrap over pairs within tercile]",
        lambda b: f"{f3(b['planted']['weighted_median'])} [{f3(b['planted']['weighted_median_lo'])}, {f3(b['planted']['weighted_median_hi'])}]", J + ".planted.weighted_median`")
    for t in sorted(b20["planted"]["band_by_tercile"]):
        row(f"planted band, tercile {t}, 5th–95th percentile (median)",
            lambda b, t=t: f"{f3(b['planted']['band_by_tercile'][t]['p5'])} – {f3(b['planted']['band_by_tercile'][t]['p95'])} ({f3(b['planted']['band_by_tercile'][t]['median'])})", J + f".planted.band_by_tercile.{t}`")
    row("planted I, 95th percentile over pairs, count-matched", lambda b: f3(b["planted"]["p95_count_matched"]), J + ".planted.p95_count_matched`")
    row("planted I, median / 95th percentile, full sides 12 / 12", lambda b: f"{f3(b['planted']['median_full_sides'])} / {f3(b['planted']['p95_full_sides'])}", J + ".planted.median_full_sides`")
    row("planted I, median / 95th percentile, read side only (drivers from full sides, 200 draws)", lambda b: f"{f3(b['planted']['median_read_side_only'])} / {f3(b['planted']['p95_read_side_only'])}", J + ".planted.median_read_side_only`")
    row("pairs whose count-matched / read-side median equals the full-side I within 1e-9 (draws that keep a full side return the full-side value, and the "
        "other draws fall on both sides of it)", lambda b: f"{b['planted']['n_count_matched_equal_full']} / {b['planted']['n_read_side_equal_full']} of {b['planted']['n_pairs']}",
        J + ".planted.n_count_matched_equal_full`")
    row("planted I, shuffled side labels, median / 95th percentile", lambda b: f"{f3(b['planted']['median_shuffled'])} / {f3(b['planted']['p95_shuffled'])}", J + ".planted.p95_shuffled`")
    row("planted falls, median own / cross / random (full sides)", lambda b: f"{f3(b['planted']['median_own'])} / {f3(b['planted']['median_cross'])} / {f3(b['planted']['median_random'])}", J + ".planted.median_own`")
    row("ceiling median I_ceil, [95% bootstrap over neurons]", lambda b: f"{f3(b['ceiling']['median'])} [{f3(b['ceiling']['lo'])}, {f3(b['ceiling']['hi'])}]", J + ".ceiling.median`")
    row("ceiling falls, median own / cross / random", lambda b: f"{f3(b['ceiling']['median_own'])} / {f3(b['ceiling']['median_cross'])} / {f3(b['ceiling']['median_random'])}", J + ".ceiling.median_own`")
    row("ceilings with own < 2 \\|random\\| (would be cancelled as a job)", lambda b: f"{b['ceiling']['n_own_under_2_random']} of {b['ceiling']['n_splits']}", J + ".ceiling.n_own_under_2_random`")
    row("**room** = median I_ceil − p95 count-matched planted I", lambda b: f"**{f3(b['room']['room'])}**", J + ".room.room`")
    row("m_r = 2 × bootstrap SD of room (neurons, pairs)", lambda b: f3(b["room"]["m_r"]), J + ".room.m_r`")
    row("room's failing input: planted labels shuffled", lambda b: f3(b["room"]["failing_input_shuffled"]), J + ".room.failing_input_shuffled`")
    row(f"room on the {b20['ceiling']['n_not_shared_with_primary']} splits not shared with a primary job", lambda b: f3(b["room"]["room_not_shared_with_primary"]), J + ".room.room_not_shared_with_primary`")
    row("room with planted I at full sides / read side only", lambda b: f"{f3(b['room']['room_full_sides'])} / {f3(b['room']['room_read_side_only'])}", J + ".room.room_full_sides`")
    row("S1 median own fall (T_15, 6 sniper jobs)", lambda b: f3(b["s1_median_own"]), f"`{r['inputs']['s1']} → summary.by_ranking_m.direct_m<m>.own`")
    L.append("")
    t = r["t10_m20"]
    L.append("## 3. T_10, m 20, the 6 sniper jobs (their birth checkpoint)\n")
    L.append(f"Medians over jobs (`{P10} → summary.by_ranking_m.direct_m20`): own **{f3(t['own'])}**, cross {f3(t['cross'])}, random {f3(t['random'])}, foreign {f3(t['foreign'])}, "
             f"I {f3(t['I_median'])}, s {f3(t['s_median'])}, cross − foreign {f3(t['cross_minus_foreign'])}, cancelled {t['n_cancelled']} of 6. O* and Q's job capped at 12 by rank; "
             "Q is S1's choice (`results/sniper/1/s1/foreign.json`).\n")
    L.append("| job | n_J | n_O | own | cross | random | foreign (Q) | I | s | cancelled |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for jid, v in t["jobs"].items():
        L.append(f"| {jid} | {v['n_J']} | {v['n_O']} | {f3(v['own'])} | {f3(v['cross'])} | {f3(v['random'])} | {f3(v['foreign'])} ({v['foreign_pole']}) | {f3(v['I'])} | {f3(v['s'])} | {'yes' if v['cancelled'] else 'no'} |")
    L.append(f"\nPer job: `{P10} → jobs.<job>.falls.<arm>_direct_m20.mean`, `.I.direct_m20`, `.cancel.direct_m20`.\n")
    L.append("## 4. Per reference\n")
    L.append(f"Planted pairs (`{P} → planted.<unit>`; count-matched from `falls/<unit>__planted_draws.npz`):\n")
    L.append("| pair | layer | I full m 20 | I count-matched m 20 | I shuffled m 20 | I full m 50 | I count-matched m 50 | I shuffled m 50 | own m 20 | own m 50 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for u, v in r["planted_pairs"].items():
        L.append(f"| {u} | {v['layer']} | {f3(v['m20']['I_full'])} | {f3(v['m20']['I_cm'])} | {f3(v['m20']['I_shuffled'])} | {f3(v['m50']['I_full'])} | {f3(v['m50']['I_cm'])} | "
                 f"{f3(v['m50']['I_shuffled'])} | {f3(v['m20']['own'])} | {f3(v['m50']['own'])} |")
    L.append(f"\nCeiling splits (`{P} → ceiling.<split>`; side 2 read, own D(side 2), cross D(side 1)):\n")
    L.append("| split | sides | shared with a primary job | I_ceil m 20 | own / cross / random m 20 | I_ceil m 50 | own / cross / random m 50 |")
    L.append("|---|---|---|---|---|---|---|")
    for name, v in r["ceilings"].items():
        L.append(f"| {name} | {v['n_sides'][0]} / {v['n_sides'][1]} | {'yes' if v['shared_with_primary'] else 'no'} | {f3(v['m20']['I'])} | {f3(v['m20']['own'])} / {f3(v['m20']['cross'])} / {f3(v['m20']['random'])} | "
                 f"{f3(v['m50']['I'])} | {f3(v['m50']['own'])} / {f3(v['m50']['cross'])} / {f3(v['m50']['random'])} |")
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
