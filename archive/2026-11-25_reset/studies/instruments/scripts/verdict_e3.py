"""INSTRUMENTS E3 verdict (studies/instruments/SPEC_instruments.md §5.3, §5.4, §5.5, §8; amendments 16 to 18 and 23 to 27). Offline, 0 GPU, 0 API.
Run once after driver_partition.py on the complete bank.

    uv run --no-project --with numpy python studies/instruments/scripts/verdict_e3.py [--items ...] [--bank ...] [--partitions ...] [--samples ...] [--out ...]
    ... verdict_e3.py --failing-input {known,ac,sanity,ceiling,samples}      # writes under <out>/failing_input_<name>/

Completeness first (exit 5): the job's metrics.json status done, an e3/<pole>.npz and a partitions.json record for every item pole. On an incomplete
bank whose metrics.json holds the known number (the frozen job asserts after the 20 known poles, so a known-number failure stops it there), the known
number gate is still read from the banked known poles and written to <out>/known_number_e3.json before exit 5.
Gates (each with its failing input):
  known number   the job's per-case overlaps of the recomputed D'(J) with SPEC10's bank (metrics.json known_cases): median >= 0.9, and the failing
                 input failing (median < 0.9). The failing input is the job's reversed-rank-order read; if its median is >= 0.9 (amendment 27), it is
                 reported as a finding and the failing input becomes the contexts of a different pole. The job banked no different-pole read, so the
                 verdict computes it from the banked A_U (A on U, fp16 times the row scale): for known case i, the pole Q of case i + 1 (cyclic, items'
                 order), the top 50 of the sum over Q's J ranks of Q's A_U with SPEC10's load's B_t excluded, overlap with case i's banked D'(J). The
                 same route on each pole's own J ranks is the positive control (it must reach 0.9 for the different-pole input to count) and is
                 reported against the job's exact overlaps. Failing input: the failing input's overlaps in place of the overlaps. Exit 3.
  A = a * c      recomputed from the bank: per context max |top_A - top_a top_c| / max |top_A| <= 1e-5 on every context, and the job's full-row record
                 passing. Failing input: top_c_wrong (c with d_k from layer l + 1). Fails -> every rule cancelled (exit 4).
  partition sanity   on every included pole, both variants: ARI(V, V) = AMI(V, V) = 1 (to 1e-9) and the mean over 2,000 random partitions with V's sizes of
                 ARI(V, random) and AMI(V, random) within [-0.05, 0.05]; the median over poles of the null's median ARI(C, random) within
                 [-0.05, 0.05]. Failing input: V against V in reversed rank order in place of V against V. Fails -> every rule cancelled (exit 4).
  ceiling        on the low-layer poles: median ARI(C sample 0, C sample 1) above the median of their null 95th percentiles. Failing input: each pole's
                 ARI with one random partition of C1's sizes in place of ARI(C0, C1). Fails -> R1 (H_input) cancelled (exit 4).
  samples        <samples>: the 5 sample poles, each with 50 contexts, C, K and V filled and its driver clusters listed. Failing input: a path that
                 does not exist. Fails -> every rule cancelled (exit 4).
Rules over the included poles (a pole whose C has under 2 clusters is excluded and listed), bootstrap over poles (2,000 draws, numpy
default_rng(0), 95% percentile interval):
  R1  D = ARI(V, C) - ARI(K, C), V masked (B_t columns removed), median over poles. Interval above 0.05 -> H_input holds; entirely below -0.05 ->
      H_token holds (amendment 23); else not separated. Reported: AMI's D read on the same lines (decides nothing), the unmasked V's D, the
      echo-removed D, the share of poles with ARI(V, C) above their own null 95th percentile (H_boring refuted if above 0.15), median ARI(V, C)
      against the median null 95th percentile, ARI(K, C), the ceiling, each with AMI beside it.
  R2  D = held-out accuracy (driver) - (token), MEAN over poles (amendment 25). Interval above 0.05 -> holds; entirely below 0 -> refuted; else not
      separated. Reported: the median of D (accuracies over 10 contexts make the per-pole D a multiple of 0.1), the three accuracies (median and mean).
  detector (amendment 24)   a pole is flagged when its best silhouette over k = 2..8 exceeds its column-shuffle null's 95th percentile and ARI(V, C)
      exceeds its permutation null's 95th percentile. The flagged share by layer band (layers 1 to 3, the low band of amendment 26, and 4 to 31; mean
      of flags, bootstrap over poles) and by layer; each clause's share; the exploratory flag (best silhouette >= 0.25 and ARI above its null).
Exit codes: 0 full read; 4 a cancelled rule; 5 incomplete bank; 1 a failing input that does not fail; 3 the known number not reproduced.
Writes <out>/verdict_e3.json and <out>/GRID_e3.md. R3 (the reader) is studies/instruments/scripts/verdict_e3_r3.py.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
E3 = REPO / "studies/instruments/results/e3"
N_BOOT, SEED, KNOWN_LINE, AC_TOL, SANITY_TOL, BORING_LINE = 2000, 0, 0.9, 1e-5, 0.05, 0.15
R1_LINES, R2_LINES = (0.05, -0.05), (0.05, 0.0)
VARIANTS = ("masked", "unmasked")
FAILING = ("known", "ac", "sanity", "ceiling", "samples")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def boot(x, stat=np.median) -> dict:
    x = np.asarray(x, np.float64)
    assert x.size > 0 and np.isfinite(x).all(), x.size
    idx = np.random.default_rng(SEED).integers(x.size, size=(N_BOOT, x.size))
    b = stat(x[idx], axis=1)
    return {"value": float(stat(x)), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "n": int(x.size)}


def three_way(iv: dict, up: float, down: float, names: tuple) -> str:
    return names[0] if iv["lo"] > up else names[1] if iv["hi"] < down else "not separated"


def fmt(iv: dict) -> str:
    return f"{iv['value']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}] (n {iv['n']})"


def cell(x) -> str:
    if isinstance(x, dict) and "lo" in x:
        return fmt(x)
    if isinstance(x, dict):
        return x.get("reading", "")
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def known_reads(items: dict, bank: pathlib.Path) -> dict:
    """D'(J) recomputed here from the banked A_U of the known poles (SPEC10's load's B_t excluded, top m by signed sum): `own` on each pole's own J
    ranks (the positive control of this route) and `different_pole` (case i's banked D'(J) against the read of case i + 1's pole on its J ranks)."""
    k = items["known"]
    B = {(int(l), int(n)) for l, n in k["B_t_members"]}

    def top(case: dict) -> set:
        with np.load(bank / "e3" / f"{case['pole']}.npz") as z:
            W, U = int(z["width"]), z["U"]
            A = z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None]
        cols = [(int(u // W), int(u % W)) for u in U]
        keep = np.array([c not in B for c in cols])
        assert keep.sum() >= k["m"], (case["pole"], int(keep.sum()))
        order = np.argsort(-np.where(keep, A[case["J_ranks"]].sum(0), -np.inf), kind="stable")[:k["m"]]
        return {cols[i] for i in order}

    cases = k["cases"]
    assert len({c["pole"] for c in cases}) == len(cases) >= 2, "the known cases need at least two distinct poles"
    tops = [top(c) for c in cases]
    D = [{(int(l), int(n)) for l, n in c["D"]} for c in cases]
    nxt = [(i + 1) % len(cases) for i in range(len(cases))]
    return {"own": [len(t & d) / k["m"] for t, d in zip(tops, D)], "different_pole": [len(tops[j] & D[i]) / k["m"] for i, j in enumerate(nxt)],
            "pairs": [[cases[i]["pole"], cases[j]["pole"]] for i, j in enumerate(nxt)]}


def gate_known(m: dict, items: dict, bank: pathlib.Path, failing: bool) -> dict:
    names = [c["pole"] for c in items["known"]["cases"]]
    ov = np.array([m["known_cases"][p]["overlap"] for p in names])
    rev = np.array([m["known_cases"][p]["failing_input_overlap"] for p in names])
    reads = known_reads(items, bank)
    rev_failed, own_med = bool(np.median(rev) < KNOWN_LINE), float(np.median(reads["own"]))
    fi = rev if rev_failed else np.array(reads["different_pole"])
    valid = rev_failed or own_med >= KNOWN_LINE
    rec = {"median_overlap": float(np.median(ov)), "min_overlap": float(np.min(ov)), "line": KNOWN_LINE, "n_cases": len(ov),
           "reversed_order": {"median_overlap": float(np.median(rev)), "min_overlap": float(np.min(rev)), "failed": rev_failed,
                              "finding": None if rev_failed else f"the reversed-rank-order contexts reproduce D'(J) at median overlap {np.median(rev):.3f} "
                                                                 "(amendment 27): D'(J) depends little on which of the pole's contexts are summed"},
           "different_pole": {"median_overlap": float(np.median(reads["different_pole"])), "overlaps": reads["different_pole"], "pairs": reads["pairs"],
                              "source": "computed by the verdict from the banked A_U; the job banked no different-pole read"},
           "own_from_A_U": {"median_overlap": own_med, "overlaps": reads["own"], "max_abs_diff_vs_job": float(np.max(np.abs(np.array(reads["own"]) - ov))),
                            "role": "positive control of the A_U route; must reach the line for the different-pole input to count"},
           "failing_input": "the contexts in reversed rank order (the job's read)" if rev_failed else "the contexts of a different pole (amendment 27)",
           "failing_input_median_overlap": float(np.median(fi)), "failing_input_valid": bool(valid),
           "job_record": {k: m["known_number"][k] for k in ("median_overlap", "failing_input_median_overlap", "pass", "failing_input_failed")}}
    rec["failing_input_failed"] = bool(rec["failing_input_median_overlap"] < KNOWN_LINE and valid)
    x = fi if failing else ov
    rec["fed_median_overlap"] = float(np.median(x))
    rec["pass"] = bool(np.median(x) >= KNOWN_LINE and valid and (failing or rec["failing_input_failed"]))
    return rec


def print_known(k: dict):
    r, d, o = k["reversed_order"], k["different_pole"], k["own_from_A_U"]
    print(f"GATE known number: median overlap {k['fed_median_overlap']:.3f} fed (job's {k['median_overlap']:.3f}, min {k['min_overlap']:.3f}, line {KNOWN_LINE}, "
          f"{k['n_cases']} cases); failing input: {k['failing_input']}, median {k['failing_input_median_overlap']:.3f} -> {'pass' if k['pass'] else 'FAIL'}")
    print(f"  known number reads: reversed order {r['median_overlap']:.3f}{' (FINDING: ' + r['finding'] + ')' if r['finding'] else ''}; different pole "
          f"(A_U) {d['median_overlap']:.3f}; own J from A_U {o['median_overlap']:.3f} (max |diff| vs job {o['max_abs_diff_vs_job']:.3f})")


def gate_ac(bank: pathlib.Path, poles: list, m: dict, failing: bool) -> dict:
    worst = 0.0
    for p in poles:
        with np.load(bank / "e3" / f"{p['pole']}.npz") as z:
            c = z["top_c_wrong" if failing else "top_c"].astype(np.float64)
            A = z["top_A"].astype(np.float64)
            worst = max(worst, float((np.abs(A - z["top_a"].astype(np.float64) * c).max(1) / np.abs(A).max(1)).max()))
    return {"max_rel_banked_top200": worst, "tol": AC_TOL, "job_full_row": m["ac"], "pass": bool(worst <= AC_TOL and m["ac"]["pass"])}


def gate_sanity(inc: list, failing: bool) -> dict:
    bad = []
    for r in inc:
        for v in VARIANTS:
            s = r[v]["sanity"]
            vv = (s["ari_V_reversed"], s["ami_V_reversed"]) if failing else (s["ari_VV"], s["ami_VV"])
            if max(abs(vv[0] - 1.0), abs(vv[1] - 1.0)) > 1e-9 or abs(s["ari_V_random_mean"]) > SANITY_TOL or abs(s["ami_V_random_mean"]) > SANITY_TOL:
                bad.append(f"{r['pole']}/{v}")
    null_med = float(np.median([r["masked"]["null"]["ari_median"] for r in inc]))
    return {"n_poles": len(inc), "n_bad": len(bad), "bad_first": bad[:5], "median_null_median_ari": null_med,
            "max_abs_random_mean_ari": max(abs(r[v]["sanity"]["ari_V_random_mean"]) for r in inc for v in VARIANTS),
            "median_random_median_ari_reported": float(np.median([r["masked"]["sanity"]["ari_V_random_median"] for r in inc])),
            "tol": SANITY_TOL, "pass": bool(not bad and abs(null_med) <= SANITY_TOL)}


def gate_ceiling(parts: dict, failing: bool) -> dict:
    low = [r for r in parts.values() if r["cluster_bank"] == "lowlayer" and r["ceiling"] is not None]
    assert low, "no low-layer pole with two clusterer samples"
    c = np.array([r["ceiling"]["shuffled_ari" if failing else "ari"] for r in low])
    p95 = np.array([r["ceiling"]["null_ari_p95"] for r in low])
    rec = {"n_poles": len(low), "median_ari_s0_s1": float(np.median(c)), "median_null_p95": float(np.median(p95)),
           "median_ami_s0_s1": float(np.median([r["ceiling"]["shuffled_ami" if failing else "ami"] for r in low])),
           "median_null_ami_p95": float(np.median([r["ceiling"]["null_ami_p95"] for r in low]))}
    rec["pass"] = bool(rec["median_ari_s0_s1"] > rec["median_null_p95"])
    return rec


def gate_samples(path: pathlib.Path, items: dict) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False, "pass": False}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
    ok = sorted(r["pole"] for r in rows) == sorted(items["sample_poles"]) and all(
        len(r["contexts"]) == 50 and r["C"] is not None and r["K"] is not None and (r.get("excluded") or (r["V"] is not None and r["driver_clusters"])) for r in rows)
    return {"path": str(path), "exists": True, "n_rows": len(rows), "pass": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e3_items.json"))
    ap.add_argument("--bank", default=str(E3 / "bank"))
    ap.add_argument("--partitions", default=str(E3 / "partitions.json"))
    ap.add_argument("--samples", default=str(E3 / "samples" / "e3.jsonl"))
    ap.add_argument("--out", default=str(E3))
    ap.add_argument("--failing-input", choices=FAILING, default=None)
    a = ap.parse_args()
    fi = a.failing_input
    items, bank = json.loads(pathlib.Path(a.items).read_text()), pathlib.Path(a.bank)
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    samples = pathlib.Path(a.samples) if fi != "samples" else pathlib.Path(a.samples).with_name("missing_by_failing_input.jsonl")

    # ------------------------------------------------------------------ completeness
    mpath, ppath = bank / "metrics.json", pathlib.Path(a.partitions)
    m = json.loads(mpath.read_text()) if mpath.exists() else {}
    parts = json.loads(ppath.read_text())["poles"] if ppath.exists() else {}
    missing = [p["pole"] for p in items["poles"] if not (bank / "e3" / f"{p['pole']}.npz").exists() or p["pole"] not in parts]
    if m.get("status") != "done" or missing:
        print(f"BANK_INCOMPLETE: status {m.get('status')}; {len(missing)} of {len(items['poles'])} poles without a bank or a partition, e.g. {missing[:3]}")
        if "known_number" in m and all((bank / "e3" / f"{c['pole']}.npz").exists() for c in items["known"]["cases"]):
            k = gate_known(m, items, bank, fi == "known")
            out.mkdir(parents=True, exist_ok=True)
            (out / "known_number_e3.json").write_text(json.dumps({"mode": "bank incomplete: the known number only", "status": m.get("status"),
                                                                   "known_number": k}, indent=1) + "\n", encoding="utf-8")
            print_known(k)
            print("KNOWN_NUMBER_E3", out / "known_number_e3.json")
        sys.exit(5)
    inc = [parts[p["pole"]] for p in items["poles"] if not parts[p["pole"]]["excluded"]]
    excluded = sorted(p["pole"] for p in items["poles"] if parts[p["pole"]]["excluded"])

    # ------------------------------------------------------------------ gates
    G = {"known_number": gate_known(m, items, bank, fi == "known"), "ac": gate_ac(bank, items["poles"], m, fi == "ac"), "sanity": gate_sanity(inc, fi == "sanity"),
         "ceiling": gate_ceiling(parts, fi == "ceiling"), "samples": gate_samples(samples, items)}
    every_rule_cancelled = not (G["ac"]["pass"] and G["sanity"]["pass"] and G["samples"]["pass"] and G["known_number"]["pass"])

    # ------------------------------------------------------------------ R1 and its reported quantities
    col = lambda f: np.array([f(r) for r in inc], np.float64)
    rep = {}
    for v in VARIANTS:
        rep[v] = {"D_ari": boot(col(lambda r: r[v]["D_ari"])), "D_ami": boot(col(lambda r: r[v]["D_ami"])),
                  "ari_VC": boot(col(lambda r: r[v]["ari_VC"])), "ami_VC": boot(col(lambda r: r[v]["ami_VC"])),
                  "null_ari_p95_median": float(np.median(col(lambda r: r[v]["null"]["ari_p95"]))),
                  "null_ami_p95_median": float(np.median(col(lambda r: r[v]["null"]["ami_p95"]))),
                  "share_above_null_ari": boot(col(lambda r: r[v]["above_null_ari"]), np.mean),
                  "share_above_null_ami": boot(col(lambda r: r[v]["above_null_ami"]), np.mean),
                  "echo_removed_D_ari": boot([r[v]["echo_removed"]["D_ari"] for r in inc if r[v]["echo_removed"]["D_ari"] is not None]),
                  "echo_removed_D_ami": boot([r[v]["echo_removed"]["D_ami"] for r in inc if r[v]["echo_removed"]["D_ami"] is not None]),
                  "heldout": {k: boot(col(lambda r: r[v]["heldout"][k])) for k in ("driver", "token", "majority")},
                  "heldout_mean": {k: boot(col(lambda r: r[v]["heldout"][k]), np.mean) for k in ("driver", "token", "majority")},
                  "R2_D": boot(col(lambda r: r[v]["heldout"]["driver"] - r[v]["heldout"]["token"])),
                  "R2_D_mean": boot(col(lambda r: r[v]["heldout"]["driver"] - r[v]["heldout"]["token"]), np.mean)}
    ceil_all = [r["ceiling"] for r in parts.values() if r["ceiling"] is not None]
    rep["ari_KC"], rep["ami_KC"] = boot(col(lambda r: r["ari_KC"])), boot(col(lambda r: r["ami_KC"]))
    rep["ceiling_all_poles"] = {"ari": boot([c["ari"] for c in ceil_all]), "ami": boot([c["ami"] for c in ceil_all]),
                                "null_ari_p95_median": float(np.median([c["null_ari_p95"] for c in ceil_all]))}
    share = rep["masked"]["share_above_null_ari"]["value"]
    boring = "H_boring refuted" if share > BORING_LINE else "H_boring not refuted"
    if every_rule_cancelled or not G["ceiling"]["pass"]:
        why = "a gate of the instrument failed (known number, A = a * c, partition sanity or samples)" if every_rule_cancelled else "the ceiling gate failed"
        R1 = {"reading": "cancelled", "why": why}
    else:
        R1 = {**rep["masked"]["D_ari"], "lines": {"holds_above": R1_LINES[0], "H_token_below": R1_LINES[1]},
              "reading": three_way(rep["masked"]["D_ari"], *R1_LINES, ("H_input holds", "H_token holds"))}
    R1_ami = {**rep["masked"]["D_ami"], "role": "reported beside R1 (amendment 23); decides nothing",
              "reading": "cancelled with R1" if R1["reading"] == "cancelled" else three_way(rep["masked"]["D_ami"], *R1_LINES, ("H_input holds", "H_token holds"))}
    if every_rule_cancelled:
        R2 = {"reading": "cancelled", "why": "a gate of the instrument failed"}
    else:
        R2 = {**rep["masked"]["R2_D_mean"], "statistic": "mean over poles (amendment 25)", "lines": {"holds_above": R2_LINES[0], "refuted_below": R2_LINES[1]},
              "reading": three_way(rep["masked"]["R2_D_mean"], *R2_LINES, ("H_predict holds", "H_predict refuted"))}
    R2_median = {**rep["masked"]["R2_D"], "role": "the median, reported beside R2 (amendment 25); decides nothing",
                 "reading": "cancelled with R2" if R2["reading"] == "cancelled" else three_way(rep["masked"]["R2_D"], *R2_LINES, ("H_predict holds", "H_predict refuted"))}

    # ------------------------------------------------------------------ the detector
    bands = {"layers 1-3": [r for r in inc if r["layer"] <= 3], "layers 4-31": [r for r in inc if r["layer"] >= 4]}
    det = {"flag_by_band": {b: boot([r["masked"]["flag"] for r in rs], np.mean) if rs else None for b, rs in bands.items()},
           "sil_above_null_by_band": {b: boot([r["masked"]["sil_above_null"] for r in rs], np.mean) if rs else None for b, rs in bands.items()},
           "ari_above_null_by_band": {b: boot([r["masked"]["above_null_ari"] for r in rs], np.mean) if rs else None for b, rs in bands.items()},
           "flag_sil_floor_by_band_exploratory": {b: boot([r["masked"]["flag_sil_floor"] for r in rs], np.mean) if rs else None for b, rs in bands.items()},
           "flag_by_layer": {str(L): float(np.mean([r["masked"]["flag"] for r in inc if r["layer"] == L])) for L in sorted({r["layer"] for r in inc})},
           "n_by_layer": {str(L): sum(r["layer"] == L for r in inc) for L in sorted({r["layer"] for r in inc})},
           "k_sil_counts": {str(k): sum(r["masked"]["k_sil"] == k for r in inc) for k in range(2, 9)},
           "flag": "best silhouette over k = 2..8 above its column-shuffle null's p95 and ARI(V, C) above its permutation null's p95 (amendment 24)",
           "exploratory": "best silhouette >= 0.25 and ARI(V, C) above its permutation null's p95",
           "bands": "layers 1-3 (the low band; layer 0 has no driver vector, amendment 26) and layers 4-31"}

    pred = [{"row": "median ARI(V, C)", "predicted": "0.12 [0.05, 0.25]", "observed": rep["masked"]["ari_VC"]},
            {"row": "null 95th percentile (median over poles)", "predicted": "0.08", "observed": rep["masked"]["null_ari_p95_median"]},
            {"row": "ceiling ARI(s0, s1), low-layer poles", "predicted": "0.35 [0.20, 0.50]", "observed": G["ceiling"]["median_ari_s0_s1"]},
            {"row": "ARI(K, C)", "predicted": "0.10 [0.03, 0.20]", "observed": rep["ari_KC"]},
            {"row": "R1 D", "predicted": "+0.03 [-0.05, 0.12] -> not separated", "refuted_when": "below 0", "observed": R1},
            {"row": "R2 D (mean over poles, amendment 25)", "predicted": "+0.05 [-0.05, 0.15] -> not separated", "refuted_when": "below 0", "observed": R2},
            {"row": "flagged share, layers 1-3 (amendments 18, 24, 26; §5.5 says 0 to 3)", "predicted": "0.30 [0.10, 0.50]", "observed": det["flag_by_band"]["layers 1-3"]},
            {"row": "flagged share, layers 4-31 (amendments 18, 24)", "predicted": "0.55 [0.35, 0.75]", "observed": det["flag_by_band"]["layers 4-31"]},
            {"row": "R3 (reader)", "predicted": "+0.07 -> not separated", "observed": "not read here: verdict_e3_r3.py"}]
    V = {"mode": f"failing input: {fi}" if fi else "as banked", "spec": "studies/instruments/SPEC_instruments.md §5.3-§5.5, amendments 16-18 and 23-27",
         "inputs": {"items_sha256": sha256(a.items), "metrics_sha256": sha256(mpath), "partitions_sha256": sha256(ppath), "n_poles": len(items["poles"]),
                    "n_included": len(inc), "excluded": excluded, "excluded_rule": "C has fewer than 2 clusters"},
         "gates": G, "R1": R1, "R1_ami": R1_ami, "R2": R2, "R2_median": R2_median, "H_boring": {"share_above_null": rep["masked"]["share_above_null_ari"], "line": BORING_LINE, "reading": boring},
         "reported": rep, "detector": det, "predictions": pred, "bootstrap": {"draws": N_BOOT, "seed": SEED, "interval": "2.5 and 97.5 percentiles"}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e3.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    grid = ["# GRID_e3 (studies/instruments/SPEC_instruments.md §14 and §5.5 rows for E3)", "", f"Mode: {V['mode']}. Verdict: `{out / 'verdict_e3.json'}`.", "",
            "| row | prediction | outcome | reading |", "|---|---|---|---|"]
    grid += [f"| {r['row']} | {r['predicted']} | {cell(r['observed'])} | {r['observed'].get('reading', '') if isinstance(r['observed'], dict) else ''} |" for r in pred]
    (out / "GRID_e3.md").write_text("\n".join(grid) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ report
    print(f"MODE {V['mode']}; {len(items['poles'])} poles, {len(inc)} included, excluded {excluded}")
    print_known(G["known_number"])
    print(f"GATE A = a * c: banked top-200 max rel {G['ac']['max_rel_banked_top200']:.2e}, job full rows max rel {m['ac']['max_rel']:.2e} (tol {AC_TOL}) "
          f"-> {'pass' if G['ac']['pass'] else 'FAIL'}")
    s = G["sanity"]
    print(f"GATE partition sanity: {s['n_bad']} bad of {s['n_poles']} poles x 2 variants; median null median ARI {s['median_null_median_ari']:+.4f}; "
          f"max |mean ARI(V, random)| {s['max_abs_random_mean_ari']:.4f} -> {'pass' if s['pass'] else 'FAIL'}")
    c = G["ceiling"]
    print(f"GATE ceiling: median ARI(s0, s1) {c['median_ari_s0_s1']:.3f} vs median null p95 {c['median_null_p95']:.3f} over {c['n_poles']} low-layer poles "
          f"(AMI {c['median_ami_s0_s1']:.3f} vs {c['median_null_ami_p95']:.3f}) -> {'pass' if c['pass'] else 'FAIL'}")
    print(f"GATE samples: {G['samples']} ")
    for v in VARIANTS:
        r = rep[v]
        print(f"{v}: D_ari {fmt(r['D_ari'])}; D_ami {fmt(r['D_ami'])}; ARI(V,C) {fmt(r['ari_VC'])} vs null p95 {r['null_ari_p95_median']:.3f}; "
              f"above null {r['share_above_null_ari']['value']:.3f}; echo-removed D {fmt(r['echo_removed_D_ari'])}")
        print(f"{v}: held-out mean driver {r['heldout_mean']['driver']['value']:.3f} token {r['heldout_mean']['token']['value']:.3f} majority "
              f"{r['heldout_mean']['majority']['value']:.3f}; R2 D mean {fmt(r['R2_D_mean'])}, median {fmt(r['R2_D'])}")
    print(f"ARI(K, C) {fmt(rep['ari_KC'])}; AMI(K, C) {fmt(rep['ami_KC'])}; ceiling over all poles with two samples {fmt(rep['ceiling_all_poles']['ari'])}")
    print(f"RULE R1: {fmt(R1) if 'lo' in R1 else ''} -> {R1['reading']}{'' if 'lo' in R1 else ' (' + R1['why'] + ')'} | AMI beside it: {fmt(R1_ami)} -> {R1_ami['reading']}")
    print(f"RULE R2 (mean): {fmt(R2) if 'lo' in R2 else ''} -> {R2['reading']}{'' if 'lo' in R2 else ' (' + R2['why'] + ')'} | median beside it: "
          f"{fmt(R2_median)} -> {R2_median['reading']}")
    print(f"H_boring: share above null {share:.3f} (line {BORING_LINE}) -> {boring}")
    print("DETECTOR flagged share: " + "; ".join(f"{b} {fmt(x) if x else 'none'}" for b, x in det["flag_by_band"].items()))
    print("  silhouette above its null: " + "; ".join(f"{b} {x['value']:.3f}" for b, x in det["sil_above_null_by_band"].items() if x)
          + " | exploratory flag (silhouette >= 0.25): " + "; ".join(f"{b} {fmt(x)}" for b, x in det["flag_sil_floor_by_band_exploratory"].items() if x))
    print("VERDICT_E3", out / "verdict_e3.json")
    code = 3 if not G["known_number"]["pass"] else 4 if (every_rule_cancelled or not G["ceiling"]["pass"]) else 0
    if fi:
        gate = {"known": "known_number", "ac": "ac", "sanity": "sanity", "ceiling": "ceiling", "samples": "samples"}[fi]
        if G[gate]["pass"]:
            print(f"BROKEN: the failing input {fi} passed gate {gate}")
            sys.exit(1)
        print(f"FAILING_INPUT {fi}: gate {gate} failed, as it must; exit {code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
