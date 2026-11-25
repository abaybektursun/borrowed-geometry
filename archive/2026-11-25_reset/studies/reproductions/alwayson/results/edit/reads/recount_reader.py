"""Different-model reader's recount for ALWAYSON SPEC2 from generations/<arm>.jsonl alone (no job, verdict or coordinator code imported).

    python3 -I studies/alwayson/results/edit/read/recount_reader.py --run studies/alwayson/results/edit/1 \
        --out studies/alwayson/results/edit/read/recount_reader.json

rep (the spec's statement of Hiraoka and Inui's rule): a 10-gram of token ids that occurs at three positions p < p+d < p+2d, the
occurrences not overlapping (d >= 10), all three inside one 100-token window (p+2d+10 <= p+100, so d <= 45). Implemented with a
dictionary from each 10-gram to its positions (a different algorithm from the job's cumulative-sum scan and from the coordinator's
brute force). onset = the smallest p of any qualifying triple. cut: n_new == 4096 (cap hit) and no "\\boxed{" in the text after the
first "</think>" ("" when it never closes). loop = rep or cut. Bootstrap: numpy default_rng(2), 2,000 draws of 200 problem indices
with replacement, every arm resampled on the same rows (paired), 2.5 and 97.5 percentiles; ratio draws with a zero denominator dropped
and counted. Fails loud: asserts, no try/except.
"""
import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np

ARMS = ("A0", "A1", "A2", "A3", "A4")
CAP = 4096


def rep_onset(ids, n=10, times=3, window=100, min_d=None, max_span=None):
    """Smallest p such that ids[p:p+n] == ids[p+d:p+d+n] == ... (times occurrences, equal stride d), min_d <= d, and
    (times-1)*d + n <= window (all occurrences inside one window). None when no such p."""
    min_d = n if min_d is None else min_d
    max_d = (window - n) // (times - 1)
    pos = defaultdict(list)
    for p in range(len(ids) - n + 1):
        pos[tuple(ids[p:p + n])].append(p)
    best = None
    for g, ps in pos.items():
        if len(ps) < times:
            continue
        s = set(ps)
        for p in ps:
            if best is not None and p >= best:
                break
            for d in range(min_d, max_d + 1):
                if all(p + k * d in s for k in range(1, times)):
                    best = p
                    break
    return best


def after_think(text):
    return text.split("</think>", 1)[1] if "</think>" in text else ""


def load(run):
    rows = {}
    for arm in ARMS:
        rows[arm] = [json.loads(x) for x in (run / "generations" / f"{arm}.jsonl").read_text().splitlines()]
        assert len(rows[arm]) == 200, (arm, len(rows[arm]))
        assert [r["problem_index"] for r in rows[arm]] == list(range(200)), arm
        assert all(r["arm"] == arm for r in rows[arm]), arm
    for arm in ARMS[1:]:
        assert [r["unique_id"] for r in rows[arm]] == [r["unique_id"] for r in rows["A0"]], arm
    return rows


def pct(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def paired_stats(flags, M):
    """flags {arm: 0/1 array of 200}; M the draw matrix. Shares, R_a = s_0 - s_a with intervals, rho = R_2/R_1, R_2 - R_3, R_2 - R_4, R_4/R_1."""
    s = {a: float(flags[a].mean()) for a in ARMS}
    sb = {a: flags[a][M].mean(1) for a in ARMS}
    R = {a: s["A0"] - s[a] for a in ARMS[1:]}
    Rb = {a: sb["A0"] - sb[a] for a in ARMS[1:]}
    out = {"share": s, "share_interval_own": {a: pct(sb[a]) for a in ARMS}, "R": R, "R_interval": {a: pct(Rb[a]) for a in ARMS[1:]}}
    nz = Rb["A1"] != 0
    out["rho"] = R["A2"] / R["A1"] if R["A1"] != 0 else None
    out["rho_interval"] = pct(Rb["A2"][nz] / Rb["A1"][nz]) if nz.sum() >= 2 else None
    out["rho_draws_dropped_R1_zero"] = int((~nz).sum())
    out["R2_minus_R3"] = R["A2"] - R["A3"]
    out["R2_minus_R3_interval"] = pct(Rb["A2"] - Rb["A3"])
    out["R2_minus_R4"] = R["A2"] - R["A4"]
    out["R2_minus_R4_interval"] = pct(Rb["A2"] - Rb["A4"])
    out["R4_over_R1"] = R["A4"] / R["A1"] if R["A1"] != 0 else None
    out["R4_over_R1_interval"] = pct(Rb["A4"][nz] / Rb["A1"][nz]) if nz.sum() >= 2 else None
    return out


def side(iv, line):
    return "above" if iv[0] > line else "below" if iv[1] < line else "containing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows = load(run)
    problems = json.loads((run / "problems.json").read_text())["problems"]
    checks = {}
    flags = {k: {} for k in ("rep", "cut", "loop", "boxed", "cap_hit", "think_closed", "capped_inside_think", "exact_bank")}
    onset, disagree, ngram_bad, consistency = {}, {}, {}, {}
    for arm in ARMS:
        R = rows[arm]
        on = [rep_onset(r["ids"]) for r in R]
        rep = np.array([o is not None for o in on], float)
        cap = np.array([len(r["ids"]) == CAP for r in R], float)
        boxed = np.array(["\\boxed{" in after_think(r["text"]) for r in R], float)
        closed = np.array(["</think>" in r["text"] for r in R], float)
        cut = cap * (1 - boxed)
        loop = np.maximum(rep, cut)
        flags["rep"][arm], flags["cut"][arm], flags["loop"][arm] = rep, cut, loop
        flags["boxed"][arm], flags["cap_hit"][arm], flags["think_closed"][arm] = boxed, cap, closed
        flags["capped_inside_think"][arm] = cap * (1 - closed)
        flags["exact_bank"][arm] = np.array([r["exact"] for r in R], float)
        onset[arm] = on
        disagree[arm] = {k: int(sum(bool(x) != bool(r[k]) for x, r in zip(v, R))) for k, v in
                         (("rep", rep), ("cut", cut), ("loop", loop), ("boxed", boxed), ("cap_hit", cap), ("think_closed", closed))}
        # rep_ngram: the banked 10-gram must be ids[onset:onset+10] and occur at p, p+d, p+2d with 10 <= d <= 45
        bad = 0
        for o, r in zip(on, R):
            if o is None:
                bad += r["rep_ngram"] is not None
                continue
            g = r["rep_ngram"]
            ok_first = g == r["ids"][o:o + 10]
            ok_triple = any(r["ids"][o + d:o + d + 10] == g and r["ids"][o + 2 * d:o + 2 * d + 10] == g for d in range(10, 46))
            bad += not (ok_first and ok_triple)
        ngram_bad[arm] = bad
        consistency[arm] = {
            "len_ids_eq_n_new": int(sum(len(r["ids"]) == r["n_new"] for r in R)),
            "eos_iff_under_cap": int(sum(r["eos"] == (len(r["ids"]) < CAP) for r in R)),
            "seed_rule": int(sum(r["seed"] == 1000 + (r["problem_index"] // 50) * 50 and r["batch"] == r["problem_index"] // 50 for r in R)),
            "unique_id_answer_row_match_problems": int(sum(r["unique_id"] == problems[i]["unique_id"] and r["answer"] == problems[i]["answer"]
                                                           and r["row"] == problems[i]["row"] for i, r in enumerate(R))),
            "nonempty_text": int(sum(r["text"] != "" for r in R)),
            "distinct_problem_index": len({r["problem_index"] for r in R}),
            "capped_and_think_closed": int(sum(len(r["ids"]) == CAP and "</think>" in r["text"] for r in R)),
            "boxed_inside_think_only_capped": int(sum(len(r["ids"]) == CAP and "\\boxed{" in r["text"] and "\\boxed{" not in after_think(r["text"]) for r in R)),
        }
    checks["flag_disagreements_vs_bank"] = disagree
    checks["rep_ngram_not_at_onset_or_not_equal_interval"] = ngram_bad
    checks["consistency_counts_of_200"] = consistency
    for arm in ARMS:
        assert all(v == 0 for v in disagree[arm].values()), (arm, disagree[arm])
    M = np.random.default_rng(a.seed).integers(0, 200, size=(a.n_boot, 200))
    counts = {k: {arm: int(v[arm].sum()) for arm in ARMS} for k, v in flags.items()}
    loopst = paired_stats(flags["loop"], M)
    repst = paired_stats(flags["rep"], M)
    paired = {}
    for arm in ARMS[1:]:
        a0, aa = flags["rep"]["A0"].astype(bool), flags["rep"][arm].astype(bool)
        paired[arm] = {"rep_in_A0_not_in_arm": int((a0 & ~aa).sum()), "rep_in_arm_not_in_A0": int((~a0 & aa).sum()),
                       "rep_in_both": int((a0 & aa).sum()), "rep_in_neither": int((~a0 & ~aa).sum())}
    descr = {}
    for arm in ARMS:
        on = np.array([o for o in onset[arm] if o is not None], float)
        descr[arm] = {"n_rep": int(len(on)), "onset_median": float(np.median(on)), "onset_quartiles": [float(np.percentile(on, 25)), float(np.percentile(on, 75))],
                      "onset_under_2048_share_of_all": float((on < 2048).sum() / 200),
                      "n_new_mean": float(np.mean([len(r["ids"]) for r in rows[arm]])), "n_new_median": float(np.median([len(r["ids"]) for r in rows[arm]]))}
    rules = {"E1_frozen_loop": {"note": "positive control R_1 = %.3f under 0.15: not read; computed only to compare with the verdict" % loopst["R"]["A1"]},
             "E1_rep": {"rho": repst["rho"], "interval": repst["rho_interval"], "side_of_0.5": side(repst["rho_interval"], 0.5)},
             "E2_rep": {"value": repst["R2_minus_R3"], "interval": repst["R2_minus_R3_interval"], "side_of_0.05": side(repst["R2_minus_R3_interval"], 0.05)},
             "gates_rep": {"R1_rep": repst["R"]["A1"], "R1_rep_ge_0.15": repst["R"]["A1"] >= 0.15, "rep0": repst["share"]["A0"], "rep0_ge_0.5": repst["share"]["A0"] >= 0.5}}
    out = {"seed": a.seed, "n_boot": a.n_boot, "rule": "10-gram, 3 occurrences, stride 10..45, all inside 100 tokens", "checks": checks, "counts": counts,
           "loop": loopst, "rep": repst, "rules": rules, "paired_vs_A0": paired, "descriptives": descr,
           "onsets": {arm: onset[arm] for arm in ARMS}}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print("counts", json.dumps(counts))
    print("checks", json.dumps(checks))
    for name, st in (("loop", loopst), ("rep", repst)):
        print(name, "shares", {k: round(v, 3) for k, v in st["share"].items()})
        print(name, "own intervals", {k: [round(x, 3) for x in v] for k, v in st["share_interval_own"].items()})
        print(name, "R", {k: (round(v, 3), [round(x, 3) for x in st["R_interval"][k]]) for k, v in st["R"].items()})
        print(name, "rho", st["rho"], st["rho_interval"], "dropped", st["rho_draws_dropped_R1_zero"])
        print(name, "R2-R3", round(st["R2_minus_R3"], 3), [round(x, 3) for x in st["R2_minus_R3_interval"]],
              "R2-R4", round(st["R2_minus_R4"], 3), [round(x, 3) for x in st["R2_minus_R4_interval"]],
              "R4/R1", st["R4_over_R1"], st["R4_over_R1_interval"])
    print("paired", json.dumps(paired))
    print("descr", json.dumps(descr))
    print("RECOUNT_READER_OK", a.out)


if __name__ == "__main__":
    main()
