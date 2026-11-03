"""Different-model reader's checks for SPEC12 LOWLAYER: the clusterer bank, the dating re-derived, and exploratory readings (every one of
them exploratory; none is a frozen rule). Uses recount_reader.py (this directory) for the per-case readouts; no study code imported.

    .venv/bin/python -I studies/reuse/results/lowlayer/read/explore_reader.py   (run from the worktree root)

Writes studies/reuse/results/lowlayer/read/explore_reader.json.
"""
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import recount_reader as RR  # noqa: E402

ROOT, R, TS = RR.ROOT, RR.R, RR.TS
OUT = R / "lowlayer/read/explore_reader.json"
CL = R / "lowlayer/clusters/explain"
HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w3/grid")
GRID = [HV / ("1" if t <= 6 or t == 15 else "1b") / "out" / f"t{t:02d}_step{s}" for t, s in zip(TS, RR.STEPS)]


def jl(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text().split("\n") if x.strip()]


# ------------------------------------------------------------------------------------------ clusterer bank
def clusterer_bank(poles):
    plans = jl(CL / "plans/llc-clusterer.jsonl")
    clusters = jl(CL / "clusters.jsonl")
    calls = jl(CL / "calls.jsonl")
    resp = {r["id"]: r for s in (0, 1) for r in jl(CL / f"responses/llc-clusterer-s{s}.jsonl")}
    req = {r["id"]: r for s in (0, 1) for r in jl(CL / f"requests/llc-clusterer-s{s}.jsonl")}
    plan_ids = collections.Counter(p["id"] for p in plans)
    call_ids = collections.Counter(c["id"] for c in calls)
    by = collections.defaultdict(dict)
    for c in clusters:
        assert c["sample"] not in by[c["pole"]], (c["pole"], c["sample"])
        by[c["pole"]][c["sample"]] = c
    bad = []
    for p in plans:
        pid, s = p["pole"], int(p["sample"])
        r = resp[p["id"]]
        ans = json.loads(r["text"])
        cl = by[pid][s]["clusters"]
        if [(x["c"], x["echo"], sorted(x["exemplar_ranks"])) for x in ans["clusters"]] != [(x["c"], x["echo"], sorted(x["exemplar_ranks"])) for x in cl]:
            bad.append(f"{p['id']}: response differs from clusters.jsonl")
        ranks = sorted(x for c in cl for x in c["exemplar_ranks"])
        if ranks != list(range(int(p["n_valid"]))):
            bad.append(f"{p['id']}: not a partition")
        echo = [sorted(c["exemplar_ranks"]) for c in cl if c["echo"]]
        dn = sorted(p["double_negative_ranks"])
        if (echo != [dn]) if dn else echo:
            bad.append(f"{p['id']}: echo {echo} vs double-negative {dn}")
        assert req[p["id"]]["user"].startswith(f"Pole {pid}:"), p["id"]
    names = [x["name"] for c in clusters for x in c["clusters"]]
    n_cl = collections.Counter(len(c["clusters"]) for c in clusters)
    return {"n_plans": len(plans), "plan_ids_unique": len(plan_ids) == len(plans), "n_responses": len(resp), "n_clusters_rows": len(clusters),
            "n_calls": len(calls), "call_ids_unique": max(call_ids.values()) == 1, "calls_equal_plans": set(call_ids) == set(plan_ids),
            "poles_with_both_samples": sum(set(v) == {0, 1} for v in by.values()), "poles_in_file": len(poles), "violations": bad,
            "clusters_per_answer": dict(sorted(n_cl.items())),
            "share_answers_with_misc_cluster": float(np.mean([any("misc" in x["name"].lower() or "mixed" in x["name"].lower() for x in c["clusters"])
                                                              for c in clusters])),
            "calls_models": dict(collections.Counter(c["model"] for c in calls)), "n_cluster_names": len(names)}


# ------------------------------------------------------------------------------------------ dating re-derived for every case pole
def redate(items, poles):
    clusters = {(c["pole"], c["sample"]): c["clusters"] for c in jl(CL / "clusters.jsonl")}
    q = {L: np.stack([np.load(g / "stats" / f"layer_{L:02d}.npz")["q999"] for g in GRID]) for L in range(4)}
    mx = {L: np.stack([np.load(g / "stats" / f"layer_{L:02d}.npz")["max_abs"] for g in GRID]) for L in range(4)}
    out, rows = [], {}
    for c in items["cases"]:
        p = poles[c["pole"]]
        if c["pole"] not in rows:
            A = np.zeros((16, 50))
            for t in range(15):
                A[t] = np.load(RR.RUN / f"t{t:02d}/lowlayer/{c['pole']}.npz")["a_h"].astype(np.float64)
            A[15] = np.asarray(p["a"], np.float64)
            s = 1.0 if p["sign"] == "+" else -1.0
            mag = np.maximum(s * A, 0.0)
            si = 0 if p["sign"] == "+" else 1
            qq, mm = q[p["layer"]][:, p["neuron"], si], mx[p["layer"]][:, p["neuron"], si]
            others = [x["exemplar_ranks"] for x in clusters[(c["pole"], 1)] if not x["echo"]]
            rs = []
            for x in clusters[(c["pole"], 0)]:
                med = np.median(mag[:, x["exemplar_ranks"]], axis=1)
                pct = (med > 0) & (med >= qq)
                raw = (med > 0) & (med >= 0.3 * mm)
                bp = next((t for t in TS if pct[t] and (t == 15 or pct[t + 1])), None)
                br = next((t for t in TS if raw[t] and (t == 15 or raw[t + 1])), None)
                matched = any(2 * len(set(x["exemplar_ranks"]) & set(o)) > len(x["exemplar_ranks"]) for o in others)
                rs.append({"c": x["c"], "echo": x["echo"], "n": len(x["exemplar_ranks"]), "birth": bp, "birth_raw": br, "matched": matched,
                           "med": med, "q999": qq})
            jobs = [r for r in rs if not r["echo"]]
            first = min(r["birth"] for r in jobs if r["birth"] is not None)
            first_raw = min(r["birth_raw"] for r in jobs if r["birth_raw"] is not None)
            for r in jobs:
                r["late"] = r["birth"] is not None and r["birth"] > first
                r["late_raw"] = r["birth_raw"] is not None and r["birth_raw"] > first_raw
                r["late_primary"] = r["late"] and r["birth"] != 1 and r["late_raw"] and r["matched"]
            rows[c["pole"]] = rs
        rs = rows[c["pole"]]
        J = next(r for r in rs if r["c"] == c["c"])
        O = next(r for r in rs if r["c"] == c["o_star"])
        b = J["birth"]
        out.append({"job": c["job"], "layer": c["layer"], "items_birth": c["birth"], "reader_birth": b, "late_primary": J["late_primary"],
                    "O_present_at_t_before": bool(O["med"][c["t_before"]] > 0 and O["med"][c["t_before"]] >= O["q999"][c["t_before"]]),
                    "J_med_over_q999_tb_minus_1": float(J["med"][b - 1] / J["q999"][b - 1]), "J_med_over_q999_tb": float(J["med"][b] / J["q999"][b]),
                    "J_med_ratio_tb_over_tb_minus_1": float(J["med"][b] / J["med"][b - 1]) if J["med"][b - 1] > 0 else None,
                    "q999_ratio_tb_over_tb_minus_1": float(J["q999"][b] / J["q999"][b - 1]),
                    "J_present_pct_series": [int(x) for x in ((J["med"] > 0) & (J["med"] >= J["q999"]))],
                    "J_birth_raw": J["birth_raw"], "pole_first_birth": min(r["birth"] for r in rs if not r["echo"] and r["birth"] is not None)})
    return out


# ------------------------------------------------------------------------------------------ exploratory readings
def boot_vals(vals, neurons, stat=np.mean, seed=RR.SEED):
    by = collections.defaultdict(list)
    for v, n in zip(vals, neurons):
        by[n].append(v)
    ks = sorted(by)
    rng = np.random.default_rng(seed)
    d = np.array([stat([x for i in rng.integers(0, len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(RR.NB)])
    return d, float(stat(vals))


def iv(d, v):
    return {"value": v, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def cal_e1(rows):
    """Calendar-matched E1: per case, own I(|break - t_b| <= 1) minus the share of cases born >= 3 steps away whose break lies within one
    step of this case's t_b."""
    rs = [r for r in rows if r["break"] is not None]
    out = []
    for r in rs:
        b = r["birth"]
        oth = [abs(x["break"] - b) <= 1 for x in rs if x is not r and abs(x["birth"] - b) >= 3]
        if len(oth) >= 5:
            out.append({"neuron": r["neuron"], "own": float(abs(r["break"] - b) <= 1), "other": float(np.mean(oth)),
                        "d": float(abs(r["break"] - b) <= 1) - float(np.mean(oth))})
    res = {}
    for k in ("own", "other", "d"):
        d, v = boot_vals([x[k] for x in out], [x["neuron"] for x in out])
        res[k] = iv(d, v)
    res["n"] = len(out)
    return res


def stats_of(rows):
    """The four quantities as functions of a list of rows (for the two-set bootstrap)."""
    e1 = [float(abs(r["break"] - r["birth"]) <= 1) for r in rows if r["break"] is not None]
    gn = [r["gain"] for r in rows if "gain" in r]
    e2 = [r["diff"] for r in rows if "diff" in r]
    lk = [r["lock"] for r in rows if "lock" in r]
    return {"E1": np.mean(e1), "gain": np.median(gn), "E2": np.mean(e2), "locking": np.mean(lk)}


def two_set(rows_a, rows_b, seed=RR.SEED):
    def groups(rows):
        by = collections.defaultdict(list)
        for r in rows:
            by[r["neuron"]].append(r)
        return [by[k] for k in sorted(by)]
    ga, gb = groups(rows_a), groups(rows_b)
    rng = np.random.default_rng(seed)
    pa, pb = stats_of(rows_a), stats_of(rows_b)
    D = collections.defaultdict(list)
    for _ in range(RR.NB):
        sa = stats_of([r for i in rng.integers(0, len(ga), len(ga)) for r in ga[i]])
        sb = stats_of([r for i in rng.integers(0, len(gb), len(gb)) for r in gb[i]])
        for k in sa:
            D[k].append(sa[k] - sb[k])
    return {k: iv(np.array(D[k]), float(pa[k] - pb[k])) for k in pa}


def gain_variants(rows):
    """SPEC8's original rule: the J/O*(t_b - 2) <= 0 cases ranked below every fall (ratio 0); and the opposite bound (ratio +inf)."""
    ent = [r for r in rows if "gain" in r]
    ex = [r for r in rows if r.get("gain_excl") == "J/O*(t_b-2) <= 0"]
    res = {}
    for name, val in (("excluded_below_every_fall", 0.0), ("excluded_as_largest", np.inf)):
        vals = [r["gain"] for r in ent] + [val] * len(ex)
        d, v = boot_vals(vals, [r["neuron"] for r in ent] + [r["neuron"] for r in ex], np.median)
        res[name] = {**iv(d, v), "n": len(vals)}
    return res


def window_sens(rows):
    res = {}
    for w in (0, 1, 2):
        dd, ll, nn = [], [], []
        rng = np.random.default_rng(RR.SEED)
        for r in rows:
            if "jJ" not in r:
                continue
            jJ, jO = np.array(r["jJ"]), np.array(r["jO"])
            cw = lambda js: float(np.mean(np.abs(np.asarray(js) - np.median(js)) <= w))
            mix = [cw(list(rng.choice(jJ, 3, replace=False)) + list(rng.choice(jO, 3, replace=False))) for _ in range(2000)]
            dd.append(cw(jJ) - float(np.mean(mix)))
            ll.append(float(np.mean(np.abs(jJ - r["birth"]) <= w) - np.mean(np.abs(jO - r["birth"]) <= w)))
            nn.append(r["neuron"])
        d1, v1 = boot_vals(dd, nn)
        d2, v2 = boot_vals(ll, nn)
        res[f"window_{w}"] = {"E2": iv(d1, v1), "locking": iv(d2, v2), "n": len(dd)}
    return res


def gain_profile(rows):
    """exp(log j(t_b+k)/j(t_b+k-2) - median of the case's other two-step log gains), k = -2..+2; median over cases with both ends positive."""
    res = {}
    for k in (-3, -2, -1, 0, 1, 2):
        vals, nn = [], []
        for r in rows:
            j, e = r["j"], r["birth"] + k
            if e in j and e - 2 in j and j[e] > 0 and j[e - 2] > 0:
                oth = [np.log(j[t + 2] / j[t]) for t in range(14) if t in j and t + 2 in j and t + 2 != e and j[t] > 0 and j[t + 2] > 0]
                if oth:
                    vals.append(float(np.exp(np.log(j[e] / j[e - 2]) - np.median(oth))))
                    nn.append(r["neuron"])
        d, v = boot_vals(vals, nn, np.median)
        res[k] = {**iv(d, v), "n": len(vals)}
    return res


def break_offset(rows):
    """Share of cases with the break within one step of t_b + k (where does the break concentrate relative to the birth)."""
    rs = [r for r in rows if r["break"] is not None]
    return {k: float(np.mean([abs(r["break"] - r["birth"] - k) <= 1 for r in rs])) for k in range(-4, 4)}


def per_layer(rows):
    res = {}
    for L in (0, 1, 2, 3):
        rs = [r for r in rows if r["layer"] == L]
        if len(rs) < 3:
            continue
        e = RR.e1(rs)
        gn = [r for r in rs if "gain" in r]
        e2 = [r for r in rs if "diff" in r]
        res[L] = {"n": len(rs), "n_neurons": len({r["neuron"] for r in rs}),
                  "E1": {k: e[k] for k in ("value", "lo", "hi", "null_p95", "n_within1")},
                  "gain": RR.boot(gn, "gain", np.median) if gn else None, "E2": RR.boot(e2, "diff") if e2 else None,
                  "locking": RR.boot(e2, "lock") if e2 else None,
                  "births": dict(sorted(collections.Counter(r["birth"] for r in rs).items()))}
    return res


def per_neuron(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    nm = []
    for n, rs in by.items():
        e1 = [float(abs(r["break"] - r["birth"]) <= 1) for r in rs if r["break"] is not None]
        g = [np.log(r["gain"]) for r in rs if "gain" in r]
        nm.append({"neuron": n, "n_cases": len(rs), "E1": np.mean(e1), "loggain": np.median(g) if g else None,
                   "E2": np.mean([r["diff"] for r in rs if "diff" in r]), "lock": np.mean([r["lock"] for r in rs if "lock" in r])})
    rng = np.random.default_rng(RR.SEED)
    res = {"n_neurons": len(nm), "cases_by_neuron_top": sorted([(x["neuron"], x["n_cases"]) for x in nm], key=lambda x: -x[1])[:6]}
    for k, st in (("E1", np.mean), ("E2", np.mean), ("lock", np.mean), ("loggain", np.median)):
        v = np.array([x[k] for x in nm if x[k] is not None], float)
        d = np.array([st(v[rng.integers(0, len(v), len(v))]) for _ in range(RR.NB)])
        r_ = iv(d, float(st(v)))
        if k == "loggain":
            r_ = {kk: float(np.exp(vv)) for kk, vv in r_.items()}
        res[f"neuron_equal_weight_{k}"] = r_
    loo = {}
    for n, _ in res["cases_by_neuron_top"][:4]:
        rs = [r for r in rows if r["neuron"] != n]
        s = stats_of(rs)
        loo[n] = {k: float(v) for k, v in s.items()}
    res["leave_one_neuron_out"] = loo
    return res


def dedup_e2(cs, items_by_job, use_docs, orig=None):
    """E2 and the locking after keeping one context per document (use_docs, low-layer set) or per identical 16-load aP series (both sets),
    the lowest rank kept; cases need >= min_side jump times a side (6 as frozen, and 3)."""
    res = {}
    for min_side in (6, 3):
        rows, n_dup_J, n_dup_O = [], [], []
        rng = np.random.default_rng(RR.SEED)
        for c in cs:
            def keep(A, docs):
                seen, idx = set(), []
                for i in range(A.shape[1]):
                    key = docs[i] if use_docs else tuple(np.round(A[:, i], 12))
                    if key not in seen:
                        seen.add(key)
                        idx.append(i)
                return idx
            dJ = items_by_job[c["job"]]["doc_J"] if use_docs else [None] * c["AJ"].shape[1]
            dO = items_by_job[c["job"]]["doc_O"] if use_docs else [None] * c["AO"].shape[1]
            kJ, kO = keep(c["AJ"], dJ), keep(c["AO"], dO)
            n_dup_J.append(c["AJ"].shape[1] - len(kJ))
            n_dup_O.append(c["AO"].shape[1] - len(kO))
            jJ, jO = RR.jumps(c["AJ"][:, kJ], c["g"], c["valid"]), RR.jumps(c["AO"][:, kO], c["g"], c["valid"])
            if len(jJ) < min_side or len(jO) < min_side or c["g"] is None:
                continue
            mix = [RR.conc([jJ[x] for x in rng.choice(len(jJ), 3, replace=False)] + [jO[x] for x in rng.choice(len(jO), 3, replace=False)]) for _ in range(2000)]
            b = c["birth"]
            rows.append({"job": c["job"], "neuron": c["neuron"], "diff": RR.conc(jJ) - float(np.mean(mix)),
                         "lock": float(np.mean(np.abs(np.array(jJ) - b) <= 1) - np.mean(np.abs(np.array(jO) - b) <= 1))})
        res[f"min_side_{min_side}"] = {"E2": RR.boot(rows, "diff"), "locking": RR.boot(rows, "lock"), "n_cases": len(rows)}
        if orig is not None:
            js = {r["job"] for r in rows}
            same = [r for r in orig if r["job"] in js and "diff" in r]
            res[f"min_side_{min_side}"]["same_cases_without_dedup"] = {"E2": RR.boot(same, "diff"), "n": len(same)}
        res["cases_with_dup_J"] = int(sum(x > 0 for x in n_dup_J))
        res["cases_with_dup_O"] = int(sum(x > 0 for x in n_dup_O))
        res["dup_J_contexts_total"], res["dup_O_contexts_total"] = int(sum(n_dup_J)), int(sum(n_dup_O))
    return res


def main():
    items = json.loads((ROOT / "studies/reuse/inputs/lowlayer_items.json").read_text())
    poles = {p["pole"]: p for p in json.loads((ROOT / "studies/reuse/inputs/lowlayer_poles.json").read_text())["poles"]}
    g = RR.G()
    cs, _ = RR.lowlayer_cases(g)
    rng = np.random.default_rng(RR.SEED)
    rows = [RR.per_case(c, rng) for c in cs]
    c5 = RR.spec5_cases(g)
    rng = np.random.default_rng(RR.SEED)
    r5 = [RR.per_case(c, rng) for c in c5]
    out = {"note": "every reading here is exploratory (reader, 2026-11-03); no frozen rule reads it"}
    out["clusterer_bank"] = clusterer_bank(poles)
    dat = redate(items, poles)
    out["dating"] = {"n_cases": len(dat), "birth_mismatch": [d["job"] for d in dat if d["items_birth"] != d["reader_birth"]],
                     "not_late_primary": [d["job"] for d in dat if not d["late_primary"]],
                     "O_not_present_at_t_before": [d["job"] for d in dat if not d["O_present_at_t_before"]],
                     "births_by_q999_drop_with_J_flat_or_falling": [d["job"] for d in dat if d["J_med_ratio_tb_over_tb_minus_1"] is not None
                                                                    and d["J_med_ratio_tb_over_tb_minus_1"] <= 1.0],
                     "J_med_over_q999_tb_median": float(np.median([d["J_med_over_q999_tb"] for d in dat])),
                     "J_med_over_q999_tb_within_10pct": sum(d["J_med_over_q999_tb"] < 1.1 for d in dat),
                     "J_med_over_q999_tb_minus_1_within_10pct": sum(d["J_med_over_q999_tb_minus_1"] > 0.9 for d in dat),
                     "J_med_ratio_median": float(np.median([d["J_med_ratio_tb_over_tb_minus_1"] for d in dat if d["J_med_ratio_tb_over_tb_minus_1"]])),
                     "q999_ratio_median": float(np.median([d["q999_ratio_tb_over_tb_minus_1"] for d in dat])),
                     "flicker_after_birth": [d["job"] for d in dat if not all(d["J_present_pct_series"][d["reader_birth"]:])],
                     "rows": dat}
    out["calendar_matched_E1"] = {"lowlayer": cal_e1(rows), "deeper_SPEC5": cal_e1(r5)}
    out["strata_difference_low_minus_deeper"] = two_set(rows, r5)
    out["per_layer"] = per_layer(rows)
    out["gain_variants"] = {"lowlayer": gain_variants(rows), "deeper_SPEC5": gain_variants(r5)}
    out["window_sensitivity"] = {"lowlayer": window_sens(rows), "deeper_SPEC5": window_sens(r5)}
    out["gain_profile"] = {"lowlayer": gain_profile(rows), "deeper_SPEC5": gain_profile(r5)}
    out["break_offset_share"] = {"lowlayer": break_offset(rows), "deeper_SPEC5": break_offset(r5)}
    out["per_neuron"] = per_neuron(rows)
    ibj = {c["job"]: c for c in items["cases"]}
    c5g = [c for c in c5 if c["g"] is not None]
    out["dedup_E2"] = {"lowlayer_by_document": dedup_e2(cs, ibj, True, rows), "lowlayer_by_identical_series": dedup_e2(cs, ibj, False),
                       "deeper_SPEC5_by_identical_series": dedup_e2(c5g, None, False)}
    OUT.write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    s = json.dumps({k: v for k, v in out.items() if k != "dating"}, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(s[:6000])
    print("DATING", json.dumps({k: v for k, v in out["dating"].items() if k != "rows"}))
    print("EXPLORE_READER_OK", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
