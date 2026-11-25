"""Different-model reader's exploratory checks for ALWAYSON SPEC2 (every number here is EXPLORATORY; nothing pre-registered).

    python3 -I studies/alwayson/results/edit/read/explore_reader.py --run studies/alwayson/results/edit/1 \
        --out studies/alwayson/results/edit/read/explore_reader.json

Reads generations/<arm>.jsonl, pilot/generations.jsonl and problems.json only. Paired bootstrap: default_rng(2), 2,000 draws of 200
problems, every arm on the same rows; permutation tests: default_rng(2), 10,000 permutations. Sections:
  rules        the repetition rule varied: frozen (10-gram, 3 times, stride 10..45, inside 100 tokens), stricter (20-gram; five
               occurrences), looser (5-gram; overlapping occurrences allowed, stride >= 1; a 200-token window); per rule the shares,
               R_a^rep, rho^rep = R_2/R_1 and R_2 - R_3 with intervals.
  truncation   the frozen rule on the first t generated tokens, t = 512 .. 4096 (repetition completed by t); shares, R, rho, E2 at 2,048;
               the ratio rep_1(t)/rep_0(t) per t (constant ratio = fewer answers repeat, no shift in time; rising ratio = a delay).
  split        rho^rep and R_2 - R_3 on odd/even problem index and per batch of 50 (one seed per batch).
  batch        between-batch variance of per-problem values against random partitions of the 200 problems into four groups of 50.
  divergence   the first token at which each arm's ids differ from A0's for the same problem (the arms share the batch seed and the
               prompt, so they share a prefix); the A0 repetitions completed before the divergence are forced to agree.
  freed        among A0's repeating answers, those an arm frees (no repetition in the arm) against those it keeps: the A0 completion
               position, the subject from unique_id, and the arm's divergence point; per arm including the random-column control.
  delay        among problems that repeat in both A0 and the arm and that diverged before A0's completion, the sign of the arm's
               completion position minus A0's.
Fails loud: asserts, no try/except.
"""
import argparse
import json
import pathlib
from collections import Counter, defaultdict

import numpy as np

ARMS = ("A0", "A1", "A2", "A3", "A4")
CAP = 4096


def first_completion(ids, n=10, times=3, window=100, min_d=None):
    """(onset p, completion end e) of the qualifying triple with the smallest end e = p + (times-1)d + n; (None, None) if none.
    Also returns the smallest onset over all qualifying triples. Qualifying: equal n-grams at p, p+d, ..., min_d <= d,
    (times-1)d + n <= window."""
    min_d = n if min_d is None else min_d
    max_d = (window - n) // (times - 1)
    pos = defaultdict(list)
    for p in range(len(ids) - n + 1):
        pos[tuple(ids[p:p + n])].append(p)
    best_end, best_on = None, None
    for ps in pos.values():
        if len(ps) < times:
            continue
        s = set(ps)
        for p in ps:
            for d in range(min_d, max_d + 1):
                if all(p + k * d in s for k in range(1, times)):
                    e = p + (times - 1) * d + n
                    best_end = e if best_end is None or e < best_end else best_end
                    best_on = p if best_on is None or p < best_on else best_on
                    break
    return best_on, best_end


def pct(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def rstats(flags, M, idx=None):
    """flags {arm: 0/1 array}; idx restricts to a subset of problems (bootstrap within it)."""
    f = {a: (v if idx is None else v[idx]) for a, v in flags.items()}
    n = len(f["A0"])
    if M is None or M.shape[1] != n:
        M = np.random.default_rng(2).integers(0, n, size=(2000, n))
    s = {a: float(f[a].mean()) for a in ARMS}
    sb = {a: f[a][M].mean(1) for a in ARMS}
    R = {a: s["A0"] - s[a] for a in ARMS[1:]}
    Rb = {a: sb["A0"] - sb[a] for a in ARMS[1:]}
    nz = Rb["A1"] != 0
    return {"n": n, "share": s, "R": R, "R_interval": {a: pct(Rb[a]) for a in ARMS[1:]},
            "rho": (R["A2"] / R["A1"]) if R["A1"] != 0 else None, "rho_interval": pct(Rb["A2"][nz] / Rb["A1"][nz]) if nz.sum() > 1 else None,
            "rho_dropped": int((~nz).sum()), "R2_minus_R3": R["A2"] - R["A3"], "R2_minus_R3_interval": pct(Rb["A2"] - Rb["A3"]),
            "R4_over_R1": (R["A4"] / R["A1"]) if R["A1"] != 0 else None}


def perm_between_batch(values, groups, rng, n_perm=10000):
    """Variance of the group means of values; p = share of random equal-size partitions with variance >= observed."""
    g = np.asarray(groups)
    labs = np.unique(g)
    obs = float(np.var([values[g == k].mean() for k in labs]))
    cnt = 0
    for _ in range(n_perm):
        gp = rng.permutation(g)
        cnt += np.var([values[gp == k].mean() for k in labs]) >= obs - 1e-15
    return {"group_means": [float(values[g == k].mean()) for k in labs], "var_of_means": obs, "p_perm": (cnt + 1) / (n_perm + 1)}


def subject(uid):
    parts = uid.split("/")
    assert len(parts) == 3 and parts[0] == "test", uid
    return parts[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows = {arm: [json.loads(x) for x in (run / "generations" / f"{arm}.jsonl").read_text().splitlines()] for arm in ARMS}
    for arm in ARMS:
        assert [r["problem_index"] for r in rows[arm]] == list(range(200)), arm
        assert [r["unique_id"] for r in rows[arm]] == [r["unique_id"] for r in rows["A0"]], arm
    ids = {arm: [r["ids"] for r in rows[arm]] for arm in ARMS}
    M = np.random.default_rng(2).integers(0, 200, size=(2000, 200))
    out = {"status": "exploratory (different-model read); decides nothing pre-registered", "seed": 2}

    # ---------------------------------------------------------------- rules
    variants = {"frozen_n10_t3_w100": dict(n=10, times=3, window=100), "strict_n20_t3_w100": dict(n=20, times=3, window=100),
                "strict_n10_t5_w100": dict(n=10, times=5, window=100), "loose_n5_t3_w100": dict(n=5, times=3, window=100),
                "loose_n10_t3_w100_overlap": dict(n=10, times=3, window=100, min_d=1), "loose_n10_t3_w200": dict(n=10, times=3, window=200)}
    comp = {}
    out["rules"] = {}
    for name, kw in variants.items():
        res = {arm: [first_completion(x, **kw) for x in ids[arm]] for arm in ARMS}
        flags = {arm: np.array([e is not None for _, e in res[arm]], float) for arm in ARMS}
        out["rules"][name] = {"rule": kw, **rstats(flags, M)}
        if name == "frozen_n10_t3_w100":
            comp = res
        print(name, {k: round(v, 3) for k, v in out["rules"][name]["share"].items()}, "rho", round(out["rules"][name]["rho"], 3),
              [round(x, 3) for x in out["rules"][name]["rho_interval"]], "E2", round(out["rules"][name]["R2_minus_R3"], 3),
              [round(x, 3) for x in out["rules"][name]["R2_minus_R3_interval"]], "R1", round(out["rules"][name]["R"]["A1"], 3))
    end = {arm: np.array([np.nan if e is None else e for _, e in comp[arm]], float) for arm in ARMS}
    onset = {arm: np.array([np.nan if p is None else p for p, _ in comp[arm]], float) for arm in ARMS}
    rep = {arm: (~np.isnan(end[arm])).astype(float) for arm in ARMS}
    for arm in ARMS:
        assert [bool(x) for x in rep[arm]] == [bool(r["rep"]) for r in rows[arm]], f"{arm}: frozen-rule flags differ from the bank"

    # ---------------------------------------------------------------- truncation
    out["truncation"] = {}
    for t in (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096):
        fl = {arm: (np.nan_to_num(end[arm], nan=1e9) <= t).astype(float) for arm in ARMS}
        st = rstats(fl, M)
        out["truncation"][str(t)] = {"share": st["share"], "ratio_rep1_over_rep0": st["share"]["A1"] / st["share"]["A0"],
                                     "ratio_rep2_over_rep0": st["share"]["A2"] / st["share"]["A0"], "ratio_rep3_over_rep0": st["share"]["A3"] / st["share"]["A0"],
                                     "ratio_rep4_over_rep0": st["share"]["A4"] / st["share"]["A0"],
                                     **{k: st[k] for k in ("R", "R_interval", "rho", "rho_interval", "rho_dropped", "R2_minus_R3", "R2_minus_R3_interval")}}
        print("trunc", t, {k: round(v, 3) for k, v in st["share"].items()}, "ratio A1/A0", round(st["share"]["A1"] / st["share"]["A0"], 3))
    # proportional-hazard reference: A1's hazard = k times A0's at every token, k fitted at 4,096; predicted rep_1(t)/rep_0(t)
    F0 = {t: out["truncation"][t]["share"]["A0"] for t in out["truncation"]}
    k = np.log(1 - out["truncation"]["4096"]["share"]["A1"]) / np.log(1 - F0["4096"])
    out["truncation_proportional_hazard_reference"] = {"k": float(k), "predicted_ratio_rep1_over_rep0": {t: float((1 - (1 - f) ** k) / f) for t, f in F0.items()},
                                                       "observed_ratio_rep1_over_rep0": {t: out["truncation"][t]["ratio_rep1_over_rep0"] for t in F0}}
    print("PH reference", json.dumps(out["truncation_proportional_hazard_reference"]))
    for t in out["truncation"]:
        x = out["truncation"][t]
        print("trunc", t, "R", {kk: round(v, 3) for kk, v in x["R"].items()}, "rho", round(x["rho"], 3), [round(v, 3) for v in x["rho_interval"]],
              "E2", round(x["R2_minus_R3"], 3), [round(v, 3) for v in x["R2_minus_R3_interval"]])
    t2 = out["truncation"]["2048"]
    print("t2048 R", {k: round(v, 3) for k, v in t2["R"].items()}, "rho", round(t2["rho"], 3), [round(x, 3) for x in t2["rho_interval"]],
          "E2", round(t2["R2_minus_R3"], 3), [round(x, 3) for x in t2["R2_minus_R3_interval"]])

    # ---------------------------------------------------------------- split halves and batches
    out["split"] = {}
    idx = np.arange(200)
    subsets = {"even_index": idx[idx % 2 == 0], "odd_index": idx[idx % 2 == 1], **{f"batch{b}": idx[idx // 50 == b] for b in range(4)}}
    for name, sub in subsets.items():
        st = rstats(rep, None, sub)
        out["split"][name] = {k: st[k] for k in ("n", "share", "R", "rho", "rho_interval", "rho_dropped", "R2_minus_R3", "R2_minus_R3_interval")}
        print("split", name, "R", {k: round(v, 3) for k, v in st["R"].items()}, "rho", None if st["rho"] is None else round(st["rho"], 3),
              "E2", round(st["R2_minus_R3"], 3))

    # ---------------------------------------------------------------- batch (= seed and problem subset) variance
    rng = np.random.default_rng(2)
    grp = idx // 50
    out["batch"] = {"rep_A0": perm_between_batch(rep["A0"], grp, rng), "R1_per_problem": perm_between_batch(rep["A0"] - rep["A1"], grp, rng),
                    "R2_per_problem": perm_between_batch(rep["A0"] - rep["A2"], grp, rng), "R3_per_problem": perm_between_batch(rep["A0"] - rep["A3"], grp, rng),
                    "R2_minus_R3_per_problem": perm_between_batch(rep["A3"] - rep["A2"], grp, rng)}
    print("batch", json.dumps({k: (v["group_means"], round(v["p_perm"], 4)) for k, v in out["batch"].items()}))

    # ---------------------------------------------------------------- divergence from A0
    div = {}
    for arm in ARMS[1:]:
        d = []
        for x, y in zip(ids["A0"], ids[arm]):
            k = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
            d.append(min(len(x), len(y)) if k is None else k)
        div[arm] = np.array(d, float)
    out["divergence"] = {}
    for arm in ARMS[1:]:
        a0 = rep["A0"].astype(bool)
        forced = a0 & (end["A0"] <= div[arm])
        out["divergence"][arm] = {"median": float(np.median(div[arm])), "quartiles": [float(np.percentile(div[arm], 25)), float(np.percentile(div[arm], 75))],
                                  "identical_answers": int(sum(x == y for x, y in zip(ids["A0"], ids[arm]))),
                                  "share_diverged_by_100": float((div[arm] < 100).mean()), "share_diverged_by_1000": float((div[arm] < 1000).mean()),
                                  "A0_rep_completed_before_divergence": int(forced.sum()),
                                  "of_those_rep_in_arm": int((forced & rep[arm].astype(bool)).sum())}
        assert out["divergence"][arm]["A0_rep_completed_before_divergence"] == out["divergence"][arm]["of_those_rep_in_arm"], arm
    out["divergence"]["paired_A2_vs_A3"] = {"A2_earlier": int((div["A2"] < div["A3"]).sum()), "A3_earlier": int((div["A3"] < div["A2"]).sum()), "tie": int((div["A2"] == div["A3"]).sum())}
    out["divergence"]["paired_A2_vs_A4"] = {"A2_earlier": int((div["A2"] < div["A4"]).sum()), "A4_earlier": int((div["A4"] < div["A2"]).sum()), "tie": int((div["A2"] == div["A4"]).sum())}
    out["divergence"]["paired_A4_vs_A3"] = {"A4_earlier": int((div["A4"] < div["A3"]).sum()), "A3_earlier": int((div["A3"] < div["A4"]).sum()), "tie": int((div["A4"] == div["A3"]).sum())}
    pil = [json.loads(x) for x in (run / "pilot" / "generations.jsonl").read_text().splitlines()]
    pdiv = {}
    for x in pil:
        y = rows[x["arm"]][x["problem_index"]]
        pdiv[f"{x['arm']}:{x['problem_index']}"] = next((i for i, (u, v) in enumerate(zip(x["ids"], y["ids"])) if u != v), None)
    out["divergence"]["pilot_vs_full_same_arm_first_diff"] = pdiv
    print("divergence", json.dumps({k: v for k, v in out["divergence"].items() if k != "pilot_vs_full_same_arm_first_diff"}))

    # ---------------------------------------------------------------- freed answers
    subj = [subject(r["unique_id"]) for r in rows["A0"]]
    out["freed"] = {}
    a0 = rep["A0"].astype(bool)
    for arm in ARMS[1:]:
        aa = rep[arm].astype(bool)
        freed, kept = a0 & ~aa, a0 & aa
        e_f, e_k = end["A0"][freed], end["A0"][kept]
        # permutation p for the difference in median A0 completion between freed and kept
        pool = np.concatenate([e_f, e_k]); nf = len(e_f)
        obs = float(np.median(e_f) - np.median(e_k))
        r2 = np.random.default_rng(2)
        cnt = sum(abs(np.median(q[:nf]) - np.median(q[nf:])) >= abs(obs) - 1e-12 for q in (r2.permutation(pool) for _ in range(10000)))
        # subjects: chi-square-like statistic against permutation of the freed label within A0-rep answers
        S = sorted(set(subj))
        lab = freed[a0]
        sa = np.array(subj)[a0]
        def stat(l):
            t = 0.0
            for s_ in S:
                m = sa == s_
                if m.sum() == 0:
                    continue
                exp = m.sum() * l.mean()
                t += (l[m].sum() - exp) ** 2 / exp + ((~l[m]).sum() - m.sum() * (1 - l.mean())) ** 2 / (m.sum() * (1 - l.mean()))
            return t
        so = stat(lab)
        cs = sum(stat(r2.permutation(lab)) >= so - 1e-12 for _ in range(10000))
        out["freed"][arm] = {"n_freed": int(freed.sum()), "n_kept": int(kept.sum()),
                             "A0_completion_median_freed": float(np.median(e_f)), "A0_completion_median_kept": float(np.median(e_k)),
                             "A0_completion_quartiles_freed": pct_q(e_f), "A0_completion_quartiles_kept": pct_q(e_k),
                             "diff_median_p_perm": (cnt + 1) / 10001,
                             "share_freed_by_A0_completion_quartile": quartile_share(end["A0"][a0], freed[a0]),
                             "subjects_freed": dict(Counter(np.array(subj)[freed])), "subjects_kept": dict(Counter(np.array(subj)[kept])),
                             "subject_stat": so, "subject_p_perm": (cs + 1) / 10001,
                             "divergence_median_freed": float(np.median(div[arm][freed])), "divergence_median_kept": float(np.median(div[arm][kept]))}
        print("freed", arm, json.dumps({k: v for k, v in out["freed"][arm].items() if not k.startswith("subjects")}))

    # ---------------------------------------------------------------- delay among both-repeating problems
    out["delay"] = {}
    for arm in ARMS[1:]:
        both = a0 & rep[arm].astype(bool) & (div[arm] < end["A0"])
        dlt = end[arm][both] - end["A0"][both]
        out["delay"][arm] = {"n": int(both.sum()), "later_in_arm": int((dlt > 0).sum()), "earlier_in_arm": int((dlt < 0).sum()),
                             "median_shift_tokens": float(np.median(dlt)) if both.sum() else None}
    print("delay", json.dumps(out["delay"]))
    out["subjects_all200"] = dict(Counter(subj))
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print("EXPLORE_READER_OK", a.out)


def pct_q(x):
    return [float(np.percentile(x, 25)), float(np.percentile(x, 75))]


def quartile_share(e, freed):
    q = np.percentile(e, [25, 50, 75])
    bins = np.digitize(e, q)
    return {f"Q{b + 1}": [int(freed[bins == b].sum()), int((bins == b).sum())] for b in range(4)}


if __name__ == "__main__":
    main()
