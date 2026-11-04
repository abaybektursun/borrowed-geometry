"""INSTRUMENTS E4 verdict, EXPLORATORY (studies/instruments/SPEC_instruments.md §6, §8, §16; amendment 40: the Ward partition was chosen after
E3's unblinding, so every reading carries the label). Offline, on the E4 bank; NumPy (unite_stats.boot_neurons, unchanged, for the intervals).

    uv run --no-project --with numpy python studies/instruments/scripts/verdict_e4.py --run <the job's step dir: metrics.json, e4/, samples/, high_background.json>
        [--items studies/instruments/inputs/e4_items.json] [--out studies/instruments/results/e4]
    failing inputs, each must make its target gate fail: --failing-input known_reversed | activation_wrong | completeness_wrong_layer | bt_spec4 |
        identity_one | exclusion_unexcluded | own_other | planted_same_layer | samples_missing

Bank. metrics.json (stage instruments_e4, t T_15, status done, the items' sha256), high_background.json, every case's e4/<pole>.npz holding every
arm the job plans (arm_names: identity, identity_fail, own, cross, random under zero and mean, other__zero when set_other is banked, the four
planted arms when set_planted is banked). Otherwise exit 5 and nothing is written. Every arm's fall is recomputed from the npz (job_fall: the mean
over side A's contexts with a_P > 0) and asserted equal to metrics.json within 1e-9; s_true = |D'(A) & D'(B)| / 50, s_proxy = |P(A) & P(B)| / 50
and the proxy overlaps are recomputed from the banked sets and asserted equal to the banked scalars.
Per case: I_v = fall(cross, v) / fall(own, v), v in zero (primary, amendment 40) and mean (beside it); live under v = SPEC4's cancel rule
(own >= 2 |random| and at least 3 contexts with a_P > 0) and I_v finite. Neuron = the pole without its sign; one case per pole.
Gates, each with its value, its failing input and its identity value; under --failing-input the input replaces the value:
  known_number      median over the items' 20 known cases of |D'(A) & D'_bank(A)| / 50 >= 0.9 (D'_bank from the E3 bank). Failing input
                    known_reversed: D'_bank of the reversed ranks. Exit 3 when it fails.
  known_activation  the parent's gate (the bank's activation reproduced at 16 contexts of 3 poles), read from metrics.json; failing input
                    activation_wrong: the previous checkpoint's exemplar a. Exit 3 when it fails.
  completeness      the parent's decomposition gate from metrics.json; failing input completeness_wrong_layer. Exit 3 when it fails.
  B_t               the run's high_background.json member set equal to the items' (E1's); failing input bt_spec4: SPEC4's member set.
  identity          max over cases and contexts of |a_P(identity) - a_P before| / max |a_P before| <= 1e-6; failing input identity_one: the
                    identity_fail arm (D'(A)'s first member at ā).
  exclusion         members of own, cross, random, other and the proxy sets in the items' B_t: 0; failing input exclusion_unexcluded: own_u and cross_u.
  own_room          median over cases of the own fall under zero >= 0.3; failing input own_other: other__zero (the sets of a different pole).
  planted           amendment 20: share of the cases with a planted member where |Δa_P(10)| > |Δa_P(1)| > 10 x 1e-6, >= 0.9; |Δa_P| = mean |a_P after -
                    a_P before| / max |a_P before|; failing input planted_same_layer: the same-layer writes.
  samples           samples/e4.jsonl holds the items' sample cases with side A's contexts (prompt, marked token, a_P per arm); failing input samples_missing.
A failed gate cancels both rules.
Rules (§6, read as written, labelled EXPLORATORY): R1 Pearson r(I_zero, s_proxy) over live cases, bootstrap over neurons (2,000 draws, seed 0):
  interval entirely above 0.3 -> "the forecast holds"; entirely below 0 -> "refuted"; otherwise "not separated". R2 least squares I_zero = intercept
  + slope s_true over live cases, bootstrap over neurons: "the program's fit generalizes" when the slope's interval contains 1.45 and the
  intercept's contains 0.08, otherwise "the program's fit does not generalize".
Reported: r(I_zero, s_true); r(I_mean, s_proxy), r(I_mean, s_true), the mean-value fit and R2's criteria read on it, printed beside R2
(R2_under_mean: mean is the value behind the program's 0.08 + 1.45 s; amendment 40 wrote zero, which decides R2); median I under each value
against SPEC10's 0.24 to 0.33; median s_true against 0.12; the proxy's overlap with the true set (per case the mean over sides) against 0.64;
the |ā| variant of the proxy: r(I_zero, s_proxy_abar), the median overlap of its two sides with each other (median_s_proxy_abar) and with the
true sets (median_proxy_abar_overlap_with_true, per case the mean over sides); R1 on the cases whose sides share no document; counts by band.
Exit: 5 incomplete bank (nothing written); 1 a failing input that does not fail; 3 a known number that does not reproduce; 4 a cancelled rule;
0 a full read. Under --failing-input the outputs go to <out>/failing_input_<name>/.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from infra.pg import unite_stats as US  # noqa: E402

LABEL = "EXPLORATORY"
N_BOOT, SEED, M = 2000, 0, 50
VALUES, SETS = ("zero", "mean"), ("own", "cross", "random")
PLANTED_ARMS = ("planted_dose1", "planted_dose10", "planted_same_layer_dose1", "planted_same_layer_dose10")
EXCLUDED_SETS = ("own", "cross", "random", "proxy_A", "proxy_B", "proxy_abar_A", "proxy_abar_B", "other")
R1_HOLD, R1_REFUTE = 0.3, 0.0
FIT = {"slope": 1.45, "intercept": 0.08}
SPEC10_I, S_TRUE_REF, PROXY_REF = (0.24, 0.33), 0.12, 0.64
KNOWN_LINE, ID_TOL, OWN_LINE, PLANTED_SHARE = 0.9, 1e-6, 0.3, 0.9
FAILING = {"known_reversed": "known_number", "activation_wrong": "known_activation", "completeness_wrong_layer": "completeness", "bt_spec4": "B_t",
           "identity_one": "identity", "exclusion_unexcluded": "exclusion", "own_other": "own_room", "planted_same_layer": "planted", "samples_missing": "samples"}
KNOWN_GATES = ("known_number", "known_activation", "completeness")
PRED = {"R1": "r(I, s_proxy) 0.5 [0.25, 0.7] -> holds", "R2": "the slope's interval contains 1.45", "r_true": "r(I, s_true) 0.7",
        "median_I": "0.28 [0.20, 0.36]", "s_true": "0.12 (the eighth-shared median)", "proxy_overlap": "0.64 (s4_sameweights, known)"}


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def arm_names(has_other: bool, has_member: bool) -> list:
    """jobs.instruments_e4.arm_names (the dry run asserts the two equal)."""
    return ["identity", "identity_fail"] + [f"{x}__{v}" for x in SETS for v in VALUES] + (["other__zero"] if has_other else []) \
        + (list(PLANTED_ARMS) if has_member else [])


def job_fall(b, a) -> dict:
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    pos = b > 0
    return {"mean": float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan"), "n_pos": int(pos.sum())}


def ratio(x: float, y: float) -> float:
    return x / y if y != 0 else float("nan")


def overlap(A: list, B: list) -> float:
    assert len(set(A)) == len(A) == M and len(set(B)) == len(B) == M, (len(A), len(B))
    return len(set(A) & set(B)) / M


def response(b, a) -> float:
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    return float(np.abs(a - b).mean() / np.abs(b).max())


# ------------------------------------------------------------------------------------------ the bank
def stop(missing: list):
    print(f"{LABEL} E4_BANK_INCOMPLETE: the E4 bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def check_complete(run: pathlib.Path, items: dict, isha: str) -> list:
    p = run / "metrics.json"
    if not p.exists():
        return [f"{p}: no metrics.json"]
    m = json.loads(p.read_text())
    miss = [f"metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "instruments_e4"), ("t", "T_15"), ("status", "done"), ("items_sha256", isha))
            if m.get(k) != w]
    miss += [f"{x} absent" for x in ("high_background.json",) if not (run / x).exists()]
    for c in items["cases"]:
        f = run / "e4" / f"{c['pole']}.npz"
        if c["pole"] not in m.get("cases", {}) or not f.exists():
            miss.append(f"case {c['pole']}: record or npz")
            continue
        with np.load(f) as z:
            want = arm_names("set_other_layer" in z.files, "set_planted_layer" in z.files)
            if [str(x) for x in z["arms"]] != want:
                miss.append(f"case {c['pole']}: arms {[str(x) for x in z['arms']]} != {want}")
    return miss


def read_case(c: dict, z, rec: dict) -> dict:
    names = [str(x) for x in z["arms"]]
    b, A = z["a_before"].astype(np.float64), z["a_after"].astype(np.float64)
    F = {n: job_fall(b, A[i]) for i, n in enumerate(names)}
    for n, f in F.items():
        g = rec["falls"][n]["mean"]
        assert (np.isnan(f["mean"]) and np.isnan(g)) or abs(f["mean"] - g) <= 1e-9, (c["pole"], n, f["mean"], g)
    sets = {k[4:-6]: [(int(l), int(n)) for l, n in zip(z[k], z[k.replace("_layer", "_neuron")])] for k in z if k.startswith("set_") and k.endswith("_layer")}
    s = {"s_true": overlap(sets["own"], sets["cross"]), "s_proxy": overlap(sets["proxy_A"], sets["proxy_B"]),
         "s_proxy_abar": overlap(sets["proxy_abar_A"], sets["proxy_abar_B"]), "proxy_overlap_A": overlap(sets["proxy_A"], sets["own"]),
         "proxy_overlap_B": overlap(sets["proxy_B"], sets["cross"])}
    abar_true = 0.5 * (overlap(sets["proxy_abar_A"], sets["own"]) + overlap(sets["proxy_abar_B"], sets["cross"]))
    for k, v in s.items():
        assert v == float(z[k]) == rec[k], (c["pole"], k, v, float(z[k]), rec[k])
    I = {v: ratio(F[f"cross__{v}"]["mean"], F[f"own__{v}"]["mean"]) for v in VALUES}
    live = {v: bool(np.isfinite(I[v]) and F[f"own__{v}"]["mean"] >= 2 * abs(F[f"random__{v}"]["mean"]) and F[f"own__{v}"]["n_pos"] >= 3) for v in VALUES}
    return {"pole": c["pole"], "neuron": c["pole"][:-1], "layer": c["layer"], "band": c["band"], "names": names, "b": b, "A": A, "F": F, "sets": sets, "I": I,
            "live": live, **s, "proxy_overlap": 0.5 * (s["proxy_overlap_A"] + s["proxy_overlap_B"]), "proxy_abar_overlap_with_true": abar_true,
            "shared_doc": bool(set(c["A"]["doc"]) & set(c["B"]["doc"]))}


# ------------------------------------------------------------------------------------------ gates
def gate(value, passes, fi_input, fi_value, fi_failed, identity, reason, **kw) -> dict:
    return {"value": value, "pass": bool(passes), "failing_input": {"input": fi_input, "value": fi_value}, "failing_input_failed": bool(fi_failed),
            "identity": {"value": identity, "reason": reason}, **kw}


def gates(m: dict, rows: list, items: dict, run: pathlib.Path, fi: str | None) -> dict:
    G = {}
    by = {r["pole"]: r for r in rows}
    kn = [overlap(by[k["pole"]]["sets"]["own"], [tuple(x) for x in k["D_bank"]]) for k in items["known_cases"]]
    kr = [overlap(by[k["pole"]]["sets"]["own"], [tuple(x) for x in k["D_bank_reversed"]]) for k in items["known_cases"]]
    v, vr = float(np.median(kn)), float(np.median(kr))
    used = vr if fi == "known_reversed" else v
    G["known_number"] = gate(used, used >= KNOWN_LINE, "D'_bank of the reversed ranks (49 - r)", vr, not vr >= KNOWN_LINE, None, "none",
                             line=KNOWN_LINE, n_cases=len(kn), min_overlap=float(min(kn)), job_median=m["gates"]["known_number"]["median_overlap"])
    ka, cp = m["known_number"], m["completeness"]
    G["known_activation"] = gate(ka["wrong_ratio"] if fi == "activation_wrong" else ka["ratio"], (not ka["failing_input_failed"]) if fi == "activation_wrong" else ka["pass"],
                                 ka["failing_input"], ka["wrong_ratio"], ka["failing_input_failed"], None, "the job's gate", tol=ka["tol"])
    G["completeness"] = gate(cp["wrong_layer"] if fi == "completeness_wrong_layer" else cp["median_err_over_pole_max"],
                             (not cp["failing_input_failed"]) if fi == "completeness_wrong_layer" else cp["pass"], "the wrong layer's columns", cp["wrong_layer"],
                             cp["failing_input_failed"], None, "the job's gate", tol=cp["tol"])
    ours = {(int(l), int(k)) for l, k, _ in json.loads((run / "high_background.json").read_text())["members"]}
    e1 = {(int(l), int(k)) for l, k, _ in items["B_t"]["members"]}
    s4 = {(int(l), int(k)) for l, k in items["B_t_spec4"]["members"]}
    d, d4 = len(ours ^ e1), len(ours ^ s4)
    used = d4 if fi == "bt_spec4" else d
    G["B_t"] = gate(used, used == 0, "SPEC4's B_t member set", d4, d4 > 0, 0, "a set against itself", rule="symmetric difference of the run's B_t and E1's")
    delta = lambda r, n: float(np.abs(r["A"][r["names"].index(n)] - r["b"]).max() / np.abs(r["b"]).max())
    idv, idf = max(delta(r, "identity") for r in rows), max(delta(r, "identity_fail") for r in rows)
    used = idf if fi == "identity_one" else idv
    G["identity"] = gate(used, used <= ID_TOL, "D'(A)'s first member written at ā (identity_fail)", idf, idf > ID_TOL, idv, "the identity arm itself", tol=ID_TOL)
    nB = lambda xs: sum(int((l, k) in e1) for r in rows for x in xs if x in r["sets"] for l, k in r["sets"][x])
    ex, exu = nB(EXCLUDED_SETS), nB(("own_u", "cross_u"))
    used = exu if fi == "exclusion_unexcluded" else ex
    G["exclusion"] = gate(used, used == 0, "the unexcluded top 50 of A and B (own_u, cross_u)", exu, exu > 0, None, "none",
                          rule="members of own, cross, random, other and the proxy sets in the items' B_t")
    own = float(np.nanmedian([r["F"]["own__zero"]["mean"] for r in rows]))
    oth_v = [r["F"]["other__zero"]["mean"] for r in rows if "other__zero" in r["F"]]
    oth = float(np.nanmedian(oth_v)) if oth_v else float("nan")
    used = oth if fi == "own_other" else own
    G["own_room"] = gate(used, used >= OWN_LINE, "other__zero: the D'(A) of an earlier case on another neuron (the sets of a different pole)", oth,
                         not oth >= OWN_LINE, None, "none", line=OWN_LINE, n_other=len(oth_v))
    pl = [r for r in rows if "planted_dose1" in r["F"]]
    resp = lambda r, n: response(r["b"], r["A"][r["names"].index(n)])
    share = lambda d1, d10: float(np.mean([resp(r, d10) > resp(r, d1) > 10 * ID_TOL for r in pl])) if pl else float("nan")
    ps, pf = share("planted_dose1", "planted_dose10"), share("planted_same_layer_dose1", "planted_same_layer_dose10")
    used = pf if fi == "planted_same_layer" else ps
    G["planted"] = gate(used, used >= PLANTED_SHARE, "the same two writes into a neuron of the pole's own layer", pf, not pf >= PLANTED_SHARE, None, "none",
                        line=PLANTED_SHARE, n_cases=len(pl), n_without_member=len(rows) - len(pl),
                        dose1_median=float(np.median([resp(r, "planted_dose1") for r in pl])) if pl else float("nan"),
                        dose10_median=float(np.median([resp(r, "planted_dose10") for r in pl])) if pl else float("nan"))
    sp = run / "samples" / "e4.jsonl"
    lines = [json.loads(x) for x in sp.read_text(encoding="utf-8").splitlines() if x.strip()] if sp.exists() and fi != "samples_missing" else []
    ok = sorted(x["pole"] for x in lines) == sorted(items["sample_cases"]) and all(x["A"]["contexts"] and all(("prompt" in q and "marked_token" in q and "a_after" in q)
                                                                                      for q in x["A"]["contexts"]) for x in lines)
    G["samples"] = gate(len(lines), ok, "samples/e4.jsonl absent", 0, True, None, "none", want=len(items["sample_cases"]))
    return G


def exit_code(G: dict, fi: str | None) -> tuple[int, str]:
    if fi:
        t = FAILING[fi]
        if G[t]["pass"]:
            return 1, f"FAILING_INPUT {fi}: gate {t} passed under its failing input: the gate cannot fail"
        return (3 if t in KNOWN_GATES else 4), f"FAILING_INPUT {fi}: gate {t} failed, as it must; rules cancelled"
    bad = [k for k, g in G.items() if not g["failing_input_failed"]]
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    if not all(G[k]["pass"] for k in KNOWN_GATES):
        return 3, f"a known number does not reproduce: {[k for k in KNOWN_GATES if not G[k]['pass']]}"
    failed = [k for k, g in G.items() if not g["pass"]]
    if failed:
        return 4, f"gates failed: {failed}; rules cancelled"
    return 0, "full read"


# ------------------------------------------------------------------------------------------ statistics
def pearson(x, y) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ols(x, y) -> tuple[float, float]:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size < 3 or np.ptp(x) == 0:
        return float("nan"), float("nan")
    slope, icpt = np.polyfit(x, y, 1)
    return float(slope), float(icpt)


def by_neuron(rows: list) -> dict:
    out = {}
    for r in rows:
        out.setdefault(r["neuron"], []).append(r)
    return out


def boot(rows: list, stat) -> dict:
    if not rows:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_units": 0, "n_rows": 0}
    return US.boot_neurons(by_neuron(rows), stat, n_boot=N_BOOT, seed=SEED)


def r_of(rows: list, v: str, s: str) -> dict:
    return boot(rows, lambda rs: pearson([r["I"][v] for r in rs], [r[s] for r in rs]))


def fit_of(rows: list, v: str) -> dict:
    return {"slope": boot(rows, lambda rs: ols([r["s_true"] for r in rs], [r["I"][v] for r in rs])[0]),
            "intercept": boot(rows, lambda rs: ols([r["s_true"] for r in rs], [r["I"][v] for r in rs])[1])}


def r1_reading(d: dict) -> str:
    if not (np.isfinite(d["lo"]) and np.isfinite(d["hi"])):
        return "not read: interval undefined"
    if d["lo"] > R1_HOLD:
        return "the forecast holds"
    if d["hi"] < R1_REFUTE:
        return "refuted"
    return "not separated"


def r2_reading(f: dict) -> str:
    s, i = f["slope"], f["intercept"]
    if not all(np.isfinite([s["lo"], s["hi"], i["lo"], i["hi"]])):
        return "not read: interval undefined"
    ok = s["lo"] <= FIT["slope"] <= s["hi"] and i["lo"] <= FIT["intercept"] <= i["hi"]
    return "the program's fit generalizes" if ok else "the program's fit does not generalize"


def fmt(x) -> str:
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k} {fmt(v)}" for k, v in x.items()) + "}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.4f}" if np.isfinite(x) else "nan"
    return str(x)


def iv(d: dict) -> str:
    return f"{fmt(d['point'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e4_items.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e4"))
    ap.add_argument("--failing-input", default=None, choices=sorted(FAILING))
    return ap


def main():
    a = parser().parse_args()
    run, ip = pathlib.Path(a.run), pathlib.Path(a.items)
    items = json.loads(ip.read_text())
    isha = sha256(ip)
    miss = check_complete(run, items, isha)
    if miss:
        stop(miss)
    fi = a.failing_input
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    m = json.loads((run / "metrics.json").read_text())
    rows = []
    for c in items["cases"]:
        with np.load(run / "e4" / f"{c['pole']}.npz") as z:
            rows.append(read_case(c, {k: z[k] for k in z.files}, m["cases"][c["pole"]]))
    G = gates(m, rows, items, run, fi)
    code, why = exit_code(G, fi)
    cancel = code != 0
    live = {v: [r for r in rows if r["live"][v]] for v in VALUES}
    R1 = r_of(live["zero"], "zero", "s_proxy")
    F0 = fit_of(live["zero"], "zero")
    rules = {"R1": {**R1, "line_holds": R1_HOLD, "line_refuted": R1_REFUTE, "value_written": "zero (with the global exclusion)",
                    "reading": f"{LABEL}: " + ("cancelled: " + why if cancel else r1_reading(R1)), "prediction": PRED["R1"]},
             "R2": {**F0, "program_fit": FIT, "value_written": "zero (with the global exclusion)",
                    "reading": f"{LABEL}: " + ("cancelled: " + why if cancel else r2_reading(F0)), "prediction": PRED["R2"]}}
    med = lambda rs, key: boot(rs, lambda q: float(np.median([key(r) for r in q])) if q else float("nan"))
    fit_mean = fit_of(live["mean"], "mean")
    nos = [r for r in live["zero"] if not r["shared_doc"]]
    reported = {"r_zero_s_true": r_of(live["zero"], "zero", "s_true"), "r_mean_s_proxy": r_of(live["mean"], "mean", "s_proxy"),
                "r_mean_s_true": r_of(live["mean"], "mean", "s_true"), "fit_mean": fit_mean,
                "median_I": {v: med(live[v], lambda r, v=v: r["I"][v]) for v in VALUES}, "spec10_I_range": list(SPEC10_I),
                "median_s_true": med(rows, lambda r: r["s_true"]), "s_true_ref": S_TRUE_REF,
                "median_proxy_overlap": med(rows, lambda r: r["proxy_overlap"]), "proxy_overlap_ref": PROXY_REF,
                "median_s_proxy": med(rows, lambda r: r["s_proxy"]),
                "R2_under_mean": {**fit_mean, "program_fit": FIT, "value": "mean (beside R2; amendment 40 wrote zero)",
                                  "reading": f"{LABEL}: " + ("cancelled: " + why if cancel else r2_reading(fit_mean))},
                "r_zero_s_proxy_abar": r_of(live["zero"], "zero", "s_proxy_abar"), "median_s_proxy_abar": med(rows, lambda r: r["s_proxy_abar"]),
                "median_proxy_abar_overlap_with_true": med(rows, lambda r: r["proxy_abar_overlap_with_true"]),
                "R1_no_shared_document": {**r_of(nos, "zero", "s_proxy"), "n_cases": len(nos)},
                "own_fall_median": {v: float(np.nanmedian([r["F"][f"own__{v}"]["mean"] for r in rows])) for v in VALUES},
                "random_fall_median": {v: float(np.nanmedian([r["F"][f"random__{v}"]["mean"] for r in rows])) for v in VALUES}}
    counts = {"cases": len(rows), "neurons": len(by_neuron(rows)), "live": {v: len(live[v]) for v in VALUES},
              "by_band": {b: sum(r["band"] == b for r in rows) for b in ("low", "deep")},
              "live_zero_by_band": {b: sum(r["band"] == b for r in live["zero"]) for b in ("low", "deep")},
              "cases_sharing_a_document": sum(r["shared_doc"] for r in rows)}
    points = [{"pole": r["pole"], "neuron": r["neuron"], "layer": r["layer"], "band": r["band"], "I_zero": r["I"]["zero"], "I_mean": r["I"]["mean"],
               "live_zero": r["live"]["zero"], "live_mean": r["live"]["mean"], "s_true": r["s_true"], "s_proxy": r["s_proxy"], "s_proxy_abar": r["s_proxy_abar"],
               "proxy_overlap": r["proxy_overlap"], "own_zero": r["F"]["own__zero"]["mean"], "cross_zero": r["F"]["cross__zero"]["mean"],
               "shared_doc": r["shared_doc"]} for r in rows]
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sp = run / "samples" / "e4.jsonl"
    one = json.loads(sp.read_text(encoding="utf-8").splitlines()[0]) if sp.exists() else None
    verdict = {"label": f"{LABEL}: amendment 40 (the Ward partition was chosen after E3's unblinding)",
               "inputs": {"run": rel(run), "items": rel(ip), "items_sha256": isha, "n_boot": N_BOOT, "seed": SEED, "failing_input": fi, "git": git,
                          "spec": "studies/instruments/SPEC_instruments.md §6; amendment 40"},
               "count": counts, "exit": code, "exit_reason": why, "gates": G, "rules": rules, "reported": reported, "predictions": PRED, "points": points,
               "sample": None if one is None else {"pole": one["pole"], "context": {k: one["A"]["contexts"][0][k] for k in ("prompt", "marked_token", "a_before")},
                                                   "a_after_own_zero": one["A"]["contexts"][0]["a_after"]["own__zero"], "falls": one["falls"]}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e4.json").write_text(json.dumps(verdict, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "GRID_e4.md").write_text(grid(verdict))
    for k, g in G.items():
        fi_ = g["failing_input"]
        print(f"{LABEL} GATE {k}: {fmt(g['value'])} -> {'pass' if g['pass'] else 'FAIL'} (failing input {fi_['input']}: {fmt(fi_['value'])} -> "
              f"{'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'})")
    print(f"{LABEL} COUNT {counts['cases']} cases on {counts['neurons']} neurons; live zero {counts['live']['zero']}, mean {counts['live']['mean']}; by band {counts['by_band']}")
    print(f"{LABEL} RULE R1 r(I_zero, s_proxy) {iv(R1)} n {R1['n_rows']} -> {rules['R1']['reading']}")
    print(f"{LABEL} RULE R2 I_zero = {iv(F0['intercept'])} + {iv(F0['slope'])} s_true -> {rules['R2']['reading']}")
    rp = reported
    print(f"{LABEL} BESIDE R2 under the mean (not the written value) I_mean = {iv(rp['R2_under_mean']['intercept'])} + {iv(rp['R2_under_mean']['slope'])} "
          f"s_true -> {rp['R2_under_mean']['reading']}")
    print(f"{LABEL} REPORTED r(I_zero, s_true) {iv(rp['r_zero_s_true'])}; mean: r(I, s_proxy) {iv(rp['r_mean_s_proxy'])}, r(I, s_true) {iv(rp['r_mean_s_true'])}, "
          f"fit {iv(rp['fit_mean']['intercept'])} + {iv(rp['fit_mean']['slope'])} s_true")
    print(f"{LABEL} REPORTED median I zero {iv(rp['median_I']['zero'])}, mean {iv(rp['median_I']['mean'])} (SPEC10 0.24 to 0.33); median s_true "
          f"{iv(rp['median_s_true'])} (0.12); proxy overlap with the true set {iv(rp['median_proxy_overlap'])} (0.64)")
    print(f"{LABEL} REPORTED r(I_zero, s_proxy_abar) {iv(rp['r_zero_s_proxy_abar'])}, its sides' overlap with each other {iv(rp['median_s_proxy_abar'])} and with "
          f"the true sets {iv(rp['median_proxy_abar_overlap_with_true'])}; R1 on {rp['R1_no_shared_document']['n_cases']} cases without a shared document "
          f"{iv(rp['R1_no_shared_document'])}")
    print(f"{LABEL} {why}")
    print(f"{LABEL} VERDICT_E4 exit {code}")
    sys.exit(code)


def grid(v: dict) -> str:
    R, P, rp = v["rules"], v["predictions"], v["reported"]
    rows = [("E4 known number (E3 bank)", "median overlap >= 0.9", fmt(v["gates"]["known_number"]["value"]), "pass" if v["gates"]["known_number"]["pass"] else "FAIL"),
            ("E4 R1 r(I_zero, s_proxy)", P["R1"], iv(R["R1"]), R["R1"]["reading"]),
            ("E4 R2 fit I_zero on s_true", P["R2"], f"intercept {iv(R['R2']['intercept'])}, slope {iv(R['R2']['slope'])}", R["R2"]["reading"]),
            ("R2 beside: fit I_mean on s_true (mean, not the written value)", P["R2"],
             f"intercept {iv(rp['R2_under_mean']['intercept'])}, slope {iv(rp['R2_under_mean']['slope'])}", rp["R2_under_mean"]["reading"]),
            ("r(I_zero, s_true)", P["r_true"], iv(rp["r_zero_s_true"]), "reported"),
            ("median I (zero; mean)", P["median_I"], f"{iv(rp['median_I']['zero'])}; {iv(rp['median_I']['mean'])}", "reported (SPEC10 0.24 to 0.33)"),
            ("median s_true", P["s_true"], iv(rp["median_s_true"]), "reported"),
            ("proxy overlap with the true set", P["proxy_overlap"], iv(rp["median_proxy_overlap"]), "reported"),
            ("abar proxy (s_proxy_abar): overlap with the true set; its two sides with each other", "none",
             f"{iv(rp['median_proxy_abar_overlap_with_true'])}; {iv(rp['median_s_proxy_abar'])}", "reported"),
            ("r(I_mean, s_proxy); r(I_mean, s_true)", "none", f"{iv(rp['r_mean_s_proxy'])}; {iv(rp['r_mean_s_true'])}", "reported")]
    lines = [f"{LABEL} E4 grid (amendment 40, Ward partition chosen after E3's unblinding): {v['count']['cases']} cases on {v['count']['neurons']} neurons, "
             f"{v['count']['live']['zero']} live under zero; exit {v['exit']} ({v['exit_reason']}); bootstrap over neurons 2,000 draws, seed 0; verdict_e4.json at "
             f"{v['inputs']['git']}.", "", "| row | prediction | outcome | reading |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
