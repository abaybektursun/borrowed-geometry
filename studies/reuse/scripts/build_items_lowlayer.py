"""Items of SPEC12 LOWLAYER (studies/reuse/SPEC12_lowlayer.md §2, §5 "Dating known number"). No model; the capture bank, the clusterer's answers,
the grid's stats and the harvest's banks only.

    python3 studies/reuse/scripts/build_items_lowlayer.py --run studies/reuse/results/lowlayer/1 --clusters <clusters.jsonl> --out studies/reuse/inputs
    python3 studies/reuse/scripts/build_items_lowlayer.py --known-only          (the dating known number alone, on the 80 existing low-layer poles)

Dating (UNITE's rule, reproduced from ../interp_research-neurons-explain/infra/pg/neurons_verdict.py at HEAD dce6f9810; constants RAW_PRESENCE L60,
T_FIRST_TRAINED L50): per pole, mag[t, r] = max(sign * a_t(r), 0) (signed_magnitude L329-333) for the pole's 50 T_15 positions r at the 16 loads; per
sample-0 cluster, med(t) = median over its exemplar ranks; present at t when med > 0 and med >= q999_t (percentile reading) and, separately, med > 0
and med >= 0.3 max_abs_t (raw reading) (presence L336-341); birth = the first t present at t and t + 1, T_15 alone counts (birth L344-351); echo
clusters take no part; late = birth after the pole's earliest birth (late_flags L354-360); status as cluster_table L369-429: never_born, earliest,
formed_before_step_1000 (birth T_1), readings_disagree (the raw reading not late), unmatched_in_sample_1 (no sample-1 non-echo cluster holds more
than half the exemplars, majority_matched L363-366), else late_primary with t_before = birth - 1; is_main = the non-echo cluster with the largest
T_15 maximum (ties: lower c). a_t: the capture's a_h (harvest condition) at T_0 to T_14; at T_15 the poles file's a per position (poles[i].a, the
grid's topk.a, which the harvest's exemplar_a equals at T_15); the capture's T_15 a_h is what the known-number gate checks, and the clusters whose
birth would differ if it were used at T_15 are counted (t15_dating in the items and the manifest); q999_t, max_abs_t: the grid's
stats/layer_<LL>.npz at load t. Poles with a declined sample leave the dating (neurons_verdict.clusters_by_pole L490-500).
Jobs: UNITE's job_records (../interp_research-unite/studies/unite/scripts/build_items.py L83-108, imported read-only): late_primary, |J| >= 3,
older = non-echo clusters present at t_before with >= 3 contexts, clean = no marked-token id shared with J, O* = the largest clean (ties: lower c);
primary = birth <= T_13 (L106). Cases (SPEC12 §2, REUSE's filters): primary, |J| >= 6, |O*| >= 6, no marked-token id shared (asserted again), J
and O* (all their ranks, before the cap) in separate documents by `doc`; J and O* capped at 12 by rank. Several cases per pole (different J)
are kept, as SPEC8. Fields as build_items_birthobject (no `flagged`: no judge ran on these poles) plus doc_J, doc_O (capped sides); s_P["T_<t>"]
= median over the pole's 50 positions of the banked aP at load t (recomputed from gP, uP; verdict_dating.a_of); scale_tok = the 50 positions.
Known number (§5): the same functions re-date the 80 existing low-layer grid poles' clusters from W4's clusters.jsonl (S, sample 0 and 1), their
banked exemplar_a and the grid stats, against q2_clusters.jsonl's birth_pct and late_primary status, 0 mismatches asserted; failing input: q999
read from the next checkpoint (T_15: T_14), which must change at least one birth. Poles of S_gate have no q2 rows (q2 ran on S) and are counted.
Writes lowlayer_items.json and manifest_lowlayer_items_<sha12>.json into --out (with --known-only: results/lowlayer/dating_known.json).
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sniper_items as SI  # noqa: E402  (HOME, HV, EX, UN, CORPUS, GRID, S_DIR, sha256, parse, tercile)
import verdict_dating as VD  # noqa: E402  (a_of)

REPO = pathlib.Path(__file__).resolve().parents[3]
INPUTS = REPO / "studies/reuse/inputs"
POLES = INPUTS / "lowlayer_poles.json"
Q2 = SI.EX / "bank/w5/verdict/samples/q2_clusters.jsonl"
W4_CLUSTERS = SI.S_DIR / "clusters.jsonl"
NV_FILE = SI.EX / "infra/pg/neurons_verdict.py"
UNITE_ITEMS = SI.UN / "studies/unite/scripts/build_items.py"
KNOWN_OUT = REPO / "studies/reuse/results/lowlayer/dating_known.json"
TS = tuple(range(16))
CAP, MIN_SIDE, PRIMARY_LAST = 12, 6, 13
RAW_PRESENCE, T_FIRST_TRAINED = 0.3, 1          # neurons_verdict.py L60, L50
LOW = (0, 1, 2, 3)


# ------------------------------------------------------------------------------------------ UNITE's dating rule (neurons_verdict.py, reproduced)
def signed_magnitude(a, sign: str) -> np.ndarray:
    """L329-333: max(a, 0) on the positive pole, max(-a, 0) on the negative pole."""
    return np.maximum((1.0 if sign == "+" else -1.0) * np.asarray(a, dtype=float), 0.0)


def presence(med, q999, max_abs):
    """L336-341: (percentile reading, raw reading), both requiring med > 0."""
    med, q999, max_abs = (np.asarray(x, dtype=float) for x in (med, q999, max_abs))
    alive = med > 0
    return alive & (med >= q999), alive & (med >= RAW_PRESENCE * max_abs)


def birth(present):
    """L344-351: the first t present at t and t + 1; at the last point presence alone."""
    p = [bool(x) for x in present]
    for t in range(len(p)):
        if p[t] and (t == len(p) - 1 or p[t + 1]):
            return t
    return None


def late_flags(births: list) -> list:
    """L354-360."""
    defined = [b for b in births if b is not None]
    if not defined:
        return [False] * len(births)
    first = min(defined)
    return [b is not None and b > first for b in births]


def majority_matched(ranks: list, others: list) -> bool:
    """L363-366."""
    return any(2 * len(set(ranks) & set(o)) > len(ranks) for o in others)


def date_pole(pole: str, clusters0: list, clusters1: list, mag: np.ndarray, q999, max_abs) -> list:
    """cluster_table L369-429 (without the B2 alt, r_at_birth and growth fields, which no rule here reads). mag [16, 50]."""
    assert mag.shape == (len(TS), 50) and np.all(np.isfinite(mag)), (pole, mag.shape)
    max_abs = np.asarray(max_abs, dtype=float)
    others = [d["exemplar_ranks"] for d in clusters1 if not d["echo"]]
    rows = []
    for c in clusters0:
        ranks = list(c["exemplar_ranks"])
        sub = mag[:, ranks]
        med = np.median(sub, axis=1)
        pct, raw = presence(med, q999, max_abs)
        rows.append({"cluster": f"{pole}:c{c['c']}", "pole": pole, "c": c["c"], "name": c.get("name"), "echo": c["echo"], "ranks": ranks,
                     "med": med.tolist(), "present_pct": pct.tolist(), "present_raw": raw.tolist(), "birth_pct": birth(pct), "birth_raw": birth(raw),
                     "matched": majority_matched(ranks, others), "peak_end": float(sub[-1].max()), "is_main": False, "late_pct": False,
                     "late_raw": False, "status": "echo", "t_before": None})
    jobs = [r for r in rows if not r["echo"]]
    if not jobs:
        return rows
    max(jobs, key=lambda r: (r["peak_end"], -r["c"]))["is_main"] = True
    late_pct, late_raw = late_flags([r["birth_pct"] for r in jobs]), late_flags([r["birth_raw"] for r in jobs])
    for i, r in enumerate(jobs):
        b = r["birth_pct"]
        r["late_pct"], r["late_raw"] = late_pct[i], late_raw[i]
        if b is not None:
            assert max_abs[b] > 0, (r["cluster"], "present where max|a| is not positive: the stats and the activations disagree")
        r["status"] = ("never_born" if b is None else "earliest" if not late_pct[i] else "formed_before_step_1000" if b == T_FIRST_TRAINED
                       else "readings_disagree" if not late_raw[i] else "unmatched_in_sample_1" if not r["matched"] else "late_primary")
        r["t_before"] = b - 1 if r["status"] == "late_primary" else None
    return rows


# ------------------------------------------------------------------------------------------ inputs
def read_clusters(path) -> tuple:
    """({pole: {0: clusters, 1: clusters}} for poles clustered twice, {pole: reason} for declined poles), as neurons_verdict.clusters_by_pole."""
    rows = [json.loads(x) for x in pathlib.Path(path).read_text().split("\n") if x.strip()]
    gone = collections.defaultdict(list)
    for r in rows:
        if "declined" in r:
            gone[r["pole"]].append(f"sample {r['sample']}: {r['declined']}")
    by = collections.defaultdict(dict)
    for r in rows:
        if r["pole"] not in gone:
            assert r["sample"] not in by[r["pole"]], (r["pole"], r["sample"], "a sample repeats")
            by[r["pole"]][r["sample"]] = r["clusters"]
    for p, s in by.items():
        assert set(s) == {0, 1}, (p, sorted(s), "clustering samples must be 0 and 1")
    return dict(by), {p: "; ".join(v) for p, v in gone.items()}


def stats_of(dirs: list, L: int, key: str) -> np.ndarray:
    """[16, width, 2] of one stats key of layer L at every load."""
    return np.stack([np.load(pathlib.Path(d) / "stats" / f"layer_{L:02d}.npz")[key] for d in dirs])


def unite_job_records():
    """UNITE's build_items.job_records, loaded read-only (the module defines constants and functions only)."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("unite_build_items_read_only", UNITE_ITEMS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.job_records


def git_head(path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


# ------------------------------------------------------------------------------------------ the known number
def dating_known(grid=None, q999_shift: bool = False) -> dict:
    """Re-date the 80 low-layer grid poles' clusters (W4 S sample 0 and 1) from exemplar_a and the grid stats; compare with q2_clusters.jsonl.
    q999_shift: the failing input, q999 read from the next checkpoint (T_15: T_14)."""
    grid = grid or SI.GRID
    assert [g.name.split("_")[0] for g in grid] == [f"t{t:02d}" for t in TS], [g.name for g in grid]
    poles = json.loads((grid[15] / "poles/poles.json").read_text())
    for g in grid:
        assert json.loads((g / "poles/poles.json").read_text()) == poles, g
    low = [p for p in poles if SI.parse(p)[0] in LOW]
    ex = np.stack([np.load(g / "poles/exemplar_a.npz")["a"] for g in grid])                 # [16, P, 50]
    by, gone = read_clusters(W4_CLUSTERS)
    q2 = collections.defaultdict(dict)
    for line in Q2.read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            q2[r["pole"]][r["cluster"]] = r
    st = {L: (stats_of(grid, L, "q999"), stats_of(grid, L, "max_abs")) for L in LOW}
    shift = [min(t + 1, 15) if t < 15 else 14 for t in TS]
    rows_out, mism, n_cl = [], [], 0
    not_in_s = [p for p in low if p not in by and p not in gone]
    for p in low:
        if p not in by:
            continue
        L, n, s = SI.parse(p)
        si = 0 if s == "+" else 1
        q, mx = st[L][0][:, n, si], st[L][1][:, n, si]
        rows = date_pole(p, by[p][0], by[p][1], signed_magnitude(ex[:, poles.index(p), :], s), q[shift] if q999_shift else q, mx)
        assert set(q2[p]) == {r["cluster"] for r in rows}, (p, "q2's clusters are not W4's sample-0 clusters")
        for r in rows:
            n_cl += 1
            ref = q2[p][r["cluster"]]
            d = {k: (r[k], ref[k]) for k in ("birth_pct", "status", "t_before") if r[k] != ref[k]}
            if (r["status"] == "late_primary") != (ref["status"] == "late_primary"):
                d["late_primary"] = (r["status"] == "late_primary", ref["status"] == "late_primary")
            dmed = float(np.max(np.abs(np.asarray(r["med"]) - np.asarray(ref["med"]))))
            if d:
                mism.append({"cluster": r["cluster"], **{k: list(v) for k, v in d.items()}})
            rows_out.append({"cluster": r["cluster"], "birth": r["birth_pct"], "status": r["status"], "max_abs_diff_med": dmed})
    n_birth = sum("birth_pct" in m for m in mism)
    n_late = sum("late_primary" in m for m in mism)
    return {"n_low_grid_poles": len(low), "n_dated_poles": len({r["cluster"].split(":")[0] for r in rows_out}), "n_declined_in_w4": sum(p in gone for p in low),
            "poles_without_w4_s_clusters": not_in_s, "n_clusters_compared": n_cl, "mismatch_birth": n_birth, "mismatch_late_primary": n_late,
            "mismatch_any": len(mism), "mismatches": mism, "max_abs_diff_med": max(r["max_abs_diff_med"] for r in rows_out),
            "n_late_primary": sum(r["status"] == "late_primary" for r in rows_out), "q999": "next checkpoint (T_15: T_14)" if q999_shift else "own checkpoint"}


def known_record(grid=None) -> dict:
    own, fail = dating_known(grid), dating_known(grid, q999_shift=True)
    files = {"q2_clusters.jsonl": Q2, "w4_clusters.jsonl": W4_CLUSTERS, "neurons_verdict.py": NV_FILE, "unite_build_items.py": UNITE_ITEMS}
    return {"own": own, "failing_input": {k: fail[k] for k in ("mismatch_birth", "mismatch_late_primary", "mismatch_any", "n_clusters_compared", "q999")},
            "pass": own["mismatch_birth"] == 0 and own["mismatch_late_primary"] == 0, "failing_input_failed": fail["mismatch_birth"] >= 1,
            "sources": {k: {"path": str(p), "sha256": SI.sha256(p)} for k, p in files.items()},
            "heads": {"neurons-explain": git_head(SI.EX), "unite": git_head(SI.UN)},
            "grid": [g.name for g in (grid or SI.GRID)]}


def print_known(k: dict):
    o = k["own"]
    print(f"DATING_KNOWN: {o['n_low_grid_poles']} low-layer grid poles; {o['n_dated_poles']} dated (W4 S, both samples), {o['n_declined_in_w4']} declined, "
          f"{len(o['poles_without_w4_s_clusters'])} without W4 S clusters ({', '.join(o['poles_without_w4_s_clusters'])}); {o['n_clusters_compared']} clusters "
          f"against q2_clusters.jsonl: {o['mismatch_birth']} birth mismatches, {o['mismatch_late_primary']} late_primary mismatches, {o['mismatch_any']} rows "
          f"differing in birth, status or t_before; {o['n_late_primary']} late_primary; max |med - q2 med| {o['max_abs_diff_med']:.3g}")
    f = k["failing_input"]
    print(f"DATING_KNOWN failing input (q999 {f['q999']}): {f['mismatch_birth']} births changed, {f['mismatch_late_primary']} late_primary flags changed")
    for m in o["mismatches"][:20]:
        print("  mismatch:", json.dumps(m))


# ------------------------------------------------------------------------------------------ the items
def build(a, poles_file: dict, known: dict) -> dict:
    run = pathlib.Path(a.run)
    new = poles_file["poles"]
    by, gone = read_clusters(a.clusters)
    tokens = np.load(pathlib.Path(a.corpus) / "tokens.npy", mmap_mode="r")
    offsets = np.load(pathlib.Path(a.corpus) / "doc_offsets.npy")
    stats_dirs = [pathlib.Path(a.stats_root) / f"t{t:02d}" for t in TS] if a.stats_root else SI.GRID
    st = {L: (stats_of(stats_dirs, L, "q999"), stats_of(stats_dirs, L, "max_abs")) for L in LOW}
    unknown = sorted((set(by) | set(gone)) - {p["pole"] for p in new})
    assert not unknown, ("clusters.jsonl holds poles outside the poles file", unknown[:5])
    rows_by_pole, pole_tok, aP_med, missing, t15_diff = {}, {}, {}, [], []
    for p in new:
        pid = p["pole"]
        tok = np.asarray(p["tok"], np.int64)
        A, S = np.zeros((len(TS), len(tok))), np.zeros(len(TS))
        for t in TS:
            z = np.load(run / f"t{t:02d}" / "lowlayer" / f"{pid}.npz")
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == pid and np.array_equal(z["tok"], tok) and np.array_equal(z["doc"], p["doc"]), (pid, t)
            A[t], S[t] = z["a_h"].astype(np.float64), float(np.median(VD.a_of(z, pid)))
        assert len(p["a"]) == len(tok), (pid, len(p["a"]))
        A_cap = A.copy()
        A[15] = np.asarray(p["a"], np.float64)                       # T_15: the banked harvest value (topk.a), not the capture
        aP_med[pid] = S
        pole_tok[pid] = tok
        if pid not in by:
            missing.append(pid) if pid not in gone else None
            continue
        L, n, s = p["layer"], p["neuron"], p["sign"]
        si = 0 if s == "+" else 1
        rows_by_pole[pid] = date_pole(pid, by[pid][0], by[pid][1], signed_magnitude(A, s), st[L][0][:, n, si], st[L][1][:, n, si])
        alt = date_pole(pid, by[pid][0], by[pid][1], signed_magnitude(A_cap, s), st[L][0][:, n, si], st[L][1][:, n, si])
        t15_diff += [{"cluster": r["cluster"], "birth_topk_a": r["birth_pct"], "birth_capture_a_h": x["birth_pct"]}
                     for r, x in zip(rows_by_pole[pid], alt) if r["birth_pct"] != x["birth_pct"]]
    jobs = unite_job_records()(rows_by_pole, pole_tok, tokens, offsets)
    rec = {p["pole"]: p for p in new}
    drop, cases = collections.Counter(), []
    ids = lambda t: set(np.asarray(tokens[t]).tolist())
    for j in sorted(jobs, key=lambda j: j["job"]):
        p = rec[j["pole"]]
        tok50, doc50 = np.asarray(p["tok"], np.int64), np.asarray(p["doc"], np.int64)
        o = next(o for o in j["older"] if o["c"] == j["o_star"])
        reasons = [r for r, bad in (("not_primary", not j["primary"]), ("J_under_6", len(j["ranks"]) < MIN_SIDE), ("O_under_6", len(o["ranks"]) < MIN_SIDE),
                                    ("shares_marked_token", bool(ids(tok50[j["ranks"]]) & ids(tok50[o["ranks"]]))),
                                    ("shares_document", bool(set(doc50[j["ranks"]]) & set(doc50[o["ranks"]])))) if bad]
        for r in reasons:
            drop[r] += 1
        if reasons:
            continue
        assert j["t_before"] == j["birth"] - 1 and 2 <= j["birth"] <= PRIMARY_LAST, (j["job"], j["birth"])
        J, O = sorted(j["ranks"])[:CAP], sorted(o["ranks"])[:CAP]
        assert not set(doc50[J]) & set(doc50[O])
        cases.append({"job": j["job"], "pole": p["pole"], "c": j["c"], "layer": p["layer"], "neuron": p["neuron"], "sign": p["sign"],
                      "tercile": SI.tercile(p["layer"]), "birth": j["birth"], "t_before": j["t_before"], "set": "lowlayer", "o_star": j["o_star"],
                      "J_ranks": J, "J_tok": tok50[J].tolist(), "n_J_uncapped": len(j["ranks"]), "O_ranks": O, "O_tok": tok50[O].tolist(),
                      "n_O_uncapped": len(o["ranks"]), "shares_document": False, "doc_J": doc50[J].tolist(), "doc_O": doc50[O].tolist(),
                      "scale_tok": tok50.tolist(), "s_P": {f"T_{t}": float(aP_med[p["pole"]][t]) for t in TS}})
    neurons = sorted({(p["layer"], p["neuron"]) for p in new})
    per_n = collections.Counter((c["layer"], c["neuron"]) for c in cases)
    status = collections.Counter(r["status"] for rs in rows_by_pole.values() for r in rs)
    counts = {"cases": len(cases), "neurons_with_cases": len(per_n), "neurons_drawn": len(neurons), "distinct_poles": len({c["pole"] for c in cases}),
              "poles": len(new), "poles_dated": len(rows_by_pole), "poles_declined": len(gone), "declined": gone, "poles_without_clusters": missing,
              "clusters_dated": sum(map(len, rows_by_pole.values())), "status": dict(status), "jobs_unite_rule": len(jobs),
              "jobs_primary": sum(j["primary"] for j in jobs), "dropped_by_filter_overlapping": dict(drop),
              "yield_per_neuron": {f"L{L:02d}N{n}": per_n.get((L, n), 0) for L, n in neurons},
              "yield_per_neuron_distribution": dict(sorted(collections.Counter(per_n.get(x, 0) for x in neurons).items())),
              "yield_per_layer": {L: sum(c["layer"] == L for c in cases) for L in LOW},
              "neurons_with_cases_per_layer": {L: len({n for (l, n) in per_n if l == L}) for L in LOW},
              "birth": {f"T_{t}": v for t, v in sorted(collections.Counter(c["birth"] for c in cases).items())},
              "J_capped_counts": dict(sorted(collections.Counter(len(c["J_tok"]) for c in cases).items())),
              "O_capped_counts": dict(sorted(collections.Counter(len(c["O_tok"]) for c in cases).items())),
              "scales_nonpositive_T15": sum(c["s_P"]["T_15"] <= 0 for c in cases)}
    rel = lambda p: str(pathlib.Path(p).resolve().relative_to(REPO)) if pathlib.Path(p).resolve().is_relative_to(REPO) else str(pathlib.Path(p).resolve())
    bg = {f"T_{t}": REPO / f"studies/reuse/results/birthobject/1/t{t:02d}/scale_stage/background.json" for t in TS}
    sources = {"poles_file": {"path": rel(a.poles), "sha256": SI.sha256(a.poles)}, "clusters": {"path": rel(a.clusters), "sha256": SI.sha256(a.clusters)},
               "run": rel(run), "metrics_sha256": {f"T_{t}": SI.sha256(run / f"t{t:02d}" / "metrics.json") for t in TS},
               "corpus": {"path": rel(a.corpus), "doc_offsets_sha256": SI.sha256(pathlib.Path(a.corpus) / "doc_offsets.npy")},
               "stats": {f"T_{t}": {"dir": rel(d), **{f"layer_{L:02d}": SI.sha256(pathlib.Path(d) / "stats" / f"layer_{L:02d}.npz") for L in LOW}}
                         for t, d in zip(TS, stats_dirs)},
               "spec8_background": {k: {"path": rel(p), "sha256": SI.sha256(p)} for k, p in bg.items()},
               "unite_build_items": {"path": str(UNITE_ITEMS), "sha256": SI.sha256(UNITE_ITEMS)}, "neurons_verdict": {"path": str(NV_FILE), "sha256": SI.sha256(NV_FILE)}}
    t15 = {"rule": "dating at T_15 on the poles file's a (topk.a); the alternative dates T_15 on the capture's a_h, everything else equal",
           "n_clusters_dated": sum(map(len, rows_by_pole.values())), "n_births_differ_if_capture_T15_a_h": len(t15_diff), "differing": t15_diff}
    rule = ("UNITE's dating (neurons_verdict.py L329-429, reproduced) on the capture's a_h at T_0 to T_14 and the poles file's a (topk.a) at T_15, with "
            "the grid's q999 and max_abs; UNITE's job rule "
            "(unite build_items.py job_records L83-108, imported); primary (birth <= T_13), |J| >= 6, |O*| >= 6, no shared marked-token id, J and O* (uncapped) "
            "in separate documents; sides capped at 12 by rank; sorted by job id")
    scale_rule = "s_P(t) = median over the pole's 50 positions of the capture's aP (sign silu(gP) uP, float64) at load t"
    return {"cases": cases, "sources": sources, "counts": counts, "case_rule": rule, "scale_rule": scale_rule, "grid_ts": list(TS), "dating_known": known,
            "t15_dating": t15,
            "harvest_window": int(json.loads((run / "t15" / "metrics.json").read_text())["harvest_window"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="<dir>/t<nn>/lowlayer/<pole>.npz for every load")
    ap.add_argument("--clusters", help="the clusterer's clusters.jsonl for the new poles")
    ap.add_argument("--out", default=str(INPUTS))
    ap.add_argument("--poles", default=str(POLES))
    ap.add_argument("--corpus", default=str(SI.CORPUS), help="tokens.npy and doc_offsets.npy")
    ap.add_argument("--stats-root", default=None, help="<root>/t<nn>/stats/layer_<LL>.npz in place of the grid's (the dry run's synthetic stats)")
    ap.add_argument("--known-only", action="store_true", help="the dating known number alone; writes results/lowlayer/dating_known.json")
    a = ap.parse_args()
    known = known_record()
    print_known(known)
    assert known["pass"], "the dating known number failed: the re-dating does not reproduce q2_clusters.jsonl"
    assert known["failing_input_failed"], "the dating known number's failing input (q999 of the next checkpoint) changed no birth"
    if a.known_only:
        KNOWN_OUT.parent.mkdir(parents=True, exist_ok=True)
        KNOWN_OUT.write_text(json.dumps(known, indent=1))
        print("DATING_KNOWN_OK", KNOWN_OUT.relative_to(REPO))
        return
    assert a.run and a.clusters, "--run and --clusters are required (or --known-only)"
    poles_file = json.loads(pathlib.Path(a.poles).read_text())
    obj = build(a, poles_file, known)
    body = json.dumps(obj, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    h = hashlib.sha256()
    h.update(b"lowlayer_items.json\0" + hashlib.sha256(body).digest())
    sha12 = h.hexdigest()[:12]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lowlayer_items.json").write_bytes(body)
    manifest = {"sha12": sha12, "script": "studies/reuse/scripts/build_items_lowlayer.py", "files": {"lowlayer_items.json": {"sha256": sha, "bytes": len(body)}},
                "counts": obj["counts"], "sources": obj["sources"], "case_rule": obj["case_rule"], "scale_rule": obj["scale_rule"], "dating_known": known,
                "t15_dating": obj["t15_dating"],
                "job_ids": [c["job"] for c in obj["cases"]]}
    (out / f"manifest_lowlayer_items_{sha12}.json").write_text(json.dumps(manifest, indent=1))
    c = obj["counts"]
    for k in ("cases", "neurons_with_cases", "neurons_drawn", "distinct_poles", "poles_dated", "poles_declined", "poles_without_clusters", "status",
              "jobs_unite_rule", "jobs_primary", "dropped_by_filter_overlapping", "yield_per_layer", "yield_per_neuron_distribution", "birth",
              "scales_nonpositive_T15"):
        print(f"{k}: {c[k]}")
    t = obj["t15_dating"]
    print(f"t15_dating: {t['n_births_differ_if_capture_T15_a_h']} of {t['n_clusters_dated']} cluster births would differ if the capture's T_15 a_h were used")
    print("sha256", sha)
    print("LOWLAYER_ITEMS_OK", sha12, f"cases {c['cases']} on {c['neurons_with_cases']} neurons")


if __name__ == "__main__":
    main()
