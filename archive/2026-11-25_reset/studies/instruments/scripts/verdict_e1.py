"""INSTRUMENTS E1 verdict (studies/instruments/SPEC_instruments.md §3.1-§3.5, §8, §16; amendments 6-8 of "Amendments before freeze 1"). Offline, on
the E1 bank; NumPy (verdict2.planted_ref and unite_stats.boot_neurons, unchanged, for the intervals).

    <harvest venv python> studies/instruments/scripts/verdict_e1.py --run <the job's step dir: metrics.json, values.npz, e1/, samples/>
    failing inputs, each must make its target gate fail: --failing-input known_inverted | identity_one | resample_2abar | planted_same_layer | samples_missing

Bank. metrics.json (stage e1, t T_15, status done, the items' sha256), values.npz, high_background.json, every pair's e1/pairs/<unit>.npz read in
both passes with every arm the job plans (members only where the set is not empty, the inverted sets only where B_t holds a member below the pole),
every case's e1/cases/<pole>__c<c>.npz with every arm. Otherwise exit 5 and nothing is written. Every arm's job fall is recomputed from its npz
(mean over contexts with a_P > 0) and asserted equal to metrics.json within 1e-6.
Quantities. Per pair side and arm the job fall; resample: the mean over the four draws (primary) and their median (amendment 7, reported).
I = cross / own. N(v, e): SPEC4's null on side J (= SPEC4's side 1: cross D(side 2) over own D(side 1)), verdict2.planted_ref with one load,
terciles weighted 1/3 each, pairs resampled within tercile, 2,000 draws, seed 0; restricted to pairs finite in every term of a comparison, so
the draws of G(v) = N(v, u) - N(v, e) and of D1 are paired over the same resampled pairs. Side O (own D(side 2) read on side 2) and both sides (the
mean of the two sides' I) are reported. Cases: live = SPEC4's cancel rule (own >= 2 |random| and at least 3 contexts with a_P > 0) under that
(value, construction); I medians over live cases, differences over cases live under both, bootstrap over neurons (the pole without its sign),
2,000 draws, seed 0.
Gates (§3.3), each with its value, its failing input and its identity value; under --failing-input the input replaces the value:
  known_number   N(mean, u), N(mean, e) within 0.02 of 0.163 and 0.065; the 150 cases' I_e(mean) within 0.02 of 0.294 (--known-targets for the dry
                 run). Failing input known_inverted: the inverted-mask N in place of N(mean, e). Identity: none.
  identity       max over sides and contexts of |a_P after - a_P before| / max |a_P before| on the identity arm <= 1e-6. Failing input identity_one: the
                 arm with own_u's first member written at ā. Identity value: the gate's own value.
  resample_known max |a_P(resample code, constant ā) - a_P(mean)| / max |a_P before| <= 1e-5 on own_u, side J. Failing input resample_2abar: 2ā.
  planted        amendment 20 (replaces §3.3's 100 ā gate): on side J of every pair whose unexcluded cross set holds a B_t member, that set's
                 largest-|ā| member written alone at ā (dose 1) and 10 ā (dose 10); |Δa_P| = mean over the side's contexts of |a_P after - a_P
                 before| / max |a_P before|; passes when the share of such sides with |Δa_P(10)| > |Δa_P(1)| > 10 x 1e-6 is at least 0.9. Sides
                 without such a member (the layer-5 pairs) are counted and left out. Failing input planted_same_layer: the same two writes into
                 neuron (L, (a + 1) mod W) of the pole's own layer, whose activation does not enter a_P (Δ = 0 exactly).
  room           G(mean) >= 0.05. Failing input: none (§3.3).
  samples        samples/e1.jsonl holds 3 pairs x 4 values x 2 constructions (x 2 arms) with contexts, marked tokens, members and a_P. Failing input
                 samples_missing.
  capture, coefficient, exclusion: the job's instrument checks with their failing inputs, from metrics.json.
A failed gate cancels every rule (room cancels R1, R1z, R1m and the regime split only).
Rules (§3.4): R1 D1 = G(mean) - G(resample): interval entirely above 0.049 -> "H_value holds, H_set refuted"; entirely below -> "H_value refuted";
  otherwise "not separated"; R1z, R1m the same with zero and median. R2 D2 = I_u(resample) - I_e(mean) on the cases: inside [-0.05, 0.05] ->
  "the two routes agree"; entirely outside -> "they do not"; otherwise "not separated". Reported: R3 D3 = I_e(v) - I_e(mean) for v resample, zero,
  median; R4 the first-order fit (y the measured job fall, x the predicted fall sum_k (a_k - v_k) c_k / a_P averaged as the job fall; least
  squares slope, Pearson r; bootstrap over pairs) on the members-alone arm, the own_u arm, then pooled, over the four values (amendment 8); the
  members-alone fall under resample over mean (medians over pairs); the A1 table (N and its weighted 95th percentile per value x construction);
  the regime split (amendment 6): pairs grouped by the regime of the B_t members their side-J cross_u set carries (sparse only, dense only,
  mixed), per group D1, N(v, u) for the four values, the zero arm's rank; a group under 10 pairs is reported without a reading; agreement with
  SPEC4 (cases' own' and cross') and SPEC6 (pairs' unexcluded own and cross, ā), when those banks are on disk.
Exit: 5 incomplete bank (nothing written); 1 a failing input that does not fail; 3 the known number does not reproduce; 4 a cancelled rule; 0 a full
read. Under --failing-input the outputs go to <out>/failing_input_<name>/.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "studies/reuse/scripts"))
import verdict2 as V2  # noqa: E402  (planted_ref, unchanged)
from verdict import rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

N_BOOT, SEED = 2000, 0
VALUES = ("mean", "zero", "median", "res0", "res1", "res2", "res3")
DRAWS = VALUES[3:]
SV = ("mean", "zero", "median", "res_mean", "res_median")
CONS = ("u", "e")
CASE_SETS = tuple(f"{x}_{e}" for e in CONS for x in ("own", "cross", "random"))
TARGETS = (0.163, 0.065, 0.294)
KNOWN_TOL, ROOM_LINE, R1_LINE, R2_BAND = 0.02, 0.05, 0.049, 0.05
ID_TOL, RES_TOL, PLANTED_SHARE = 1e-6, 1e-5, 0.9
W_TER = {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
MIN_GROUP = 10
N_SAMPLE_LINES = 48
FAILING = {"known_inverted": "known_number", "identity_one": "identity", "resample_2abar": "resample_known", "planted_same_layer": "planted",
           "samples_missing": "samples"}
SPEC6_T15 = REPO / "studies/reuse/results/generic/1/generic/t15"
PRED = {"N_res_u": "0.09 [0.06, 0.13]; H_value refuted above 0.14", "G_res": "0.03 [0.00, 0.06]; refuted above 0.07", "G_zero": "0.04 [0.00, 0.08]",
        "G_median": "0.03 [0.00, 0.06]", "members_ratio": "0.35 [0.15, 0.6]; refuted above 0.8", "D2": "0.00 [-0.04, 0.04] -> agree",
        "D3": "-0.01 [-0.05, 0.03]", "R4": "r 0.6 [0.3, 0.85], slope 0.7 [0.4, 1.2]", "R1": "D1 0.07 [0.03, 0.10] -> holds", "R1z": "0.06", "R1m": "0.07",
        "known": "0.163, 0.065, 0.294 reproduced", "regime": "D1 carried by the sparse members; on dense-member sets the zero arm's null is the highest of the four"}


# ------------------------------------------------------------------------------------------ the bank
def stop(missing: list):
    print("E1_BANK_INCOMPLETE: the E1 bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def case_key(j: dict) -> str:
    return f"{j['pole']}__c{j['c']}"


def want_arms(z, side: str, pair: bool) -> set:
    has = lambda x: f"set_{x}_layer" in z.files and len(z[f"set_{x}_layer"]) > 0
    out = {"identity"} | {f"{x}__{v}" for x in CASE_SETS for v in VALUES}
    if pair and has(f"{side}_members"):
        out |= {f"members__{v}" for v in VALUES}
    if pair and side == "J":
        out |= {"resconst_abar", "resconst_2abar", "planted_dose1", "planted", "planted_same_layer_dose1", "planted_same_layer_dose10", "identity_fail"}
        if has("J_own_inv"):
            out |= {"own_inv__mean", "cross_inv__mean"}
    return out


def check_complete(run: pathlib.Path, items: dict, items_sha: str) -> list:
    p = run / "metrics.json"
    if not p.exists():
        return [f"{p}: no metrics.json"]
    m = json.loads(p.read_text())
    miss = [f"metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "e1"), ("t", "T_15"), ("status", "done"), ("items_sha256", items_sha))
            if m.get(k) != w]
    miss += [f"{x} absent" for x in ("values.npz", "high_background.json") if not (run / x).exists()]
    for kind, rows, key, pair in (("pairs", items["planted"], lambda r: r["unit"], True), ("cases", items["primary"], case_key, False)):
        for r in rows:
            f = run / "e1" / kind / f"{key(r)}.npz"
            rec = m.get(kind, {}).get(r["unit"] if pair else r["job"])
            if rec is None or not f.exists() or (pair and rec.get("pass") != 2):
                miss.append(f"{kind}: {key(r)} (record, npz or pass 2)")
                continue
            z = np.load(f)
            for s in (("J", "O") if pair else ("J",)):
                got = {str(x) for x in z[f"{s}_arms"]} if f"{s}_arms" in z.files else set()
                lack = want_arms(z, s, pair) - got
                if lack:
                    miss.append(f"{kind}: {key(r)} side {s} lacks {sorted(lack)[:4]}")
    return miss


def job_fall(b, a) -> dict:
    pos = b > 0
    f = (b[pos] - a[pos]) / b[pos]
    return {"mean": float(f.mean()) if pos.any() else float("nan"), "median": float(np.median(f)) if pos.any() else float("nan"), "n_pos": int(pos.sum())}


def ratio(x, y) -> float:
    return x / y if y != 0 and np.isfinite(y) else float("nan")


def read_side(z, s: str, rec: dict) -> dict:
    """Falls per arm from the npz, checked against metrics.json; the resample mean and median over draws; I per (value, construction)."""
    names = [str(x) for x in z[f"{s}_arms"]]
    b, A = z[f"{s}_a_before"].astype(np.float64), z[f"{s}_a_after"].astype(np.float64)
    falls = {n: job_fall(b, A[i]) for i, n in enumerate(names)}
    for n, f in falls.items():
        g = rec["falls"][n]
        for k in ("mean", "median"):
            assert (np.isnan(f[k]) and np.isnan(g[k])) or abs(f[k] - g[k]) <= 1e-6, (s, n, k, f[k], g[k], "npz and metrics.json disagree")
    fv = {}
    for x in {n.split("__")[0] for n in names if "__" in n}:
        for v in ("mean", "zero", "median"):
            if f"{x}__{v}" in falls:
                fv[(x, v)] = falls[f"{x}__{v}"]["mean"]
        if f"{x}__res0" in falls:
            per = [falls[f"{x}__{d}"]["mean"] for d in DRAWS]
            fv[(x, "res_mean")], fv[(x, "res_median")] = float(np.mean(per)), float(np.median(per))
    I = {(v, e): ratio(fv.get((f"cross_{e}", v), np.nan), fv.get((f"own_{e}", v), np.nan)) for v in SV for e in CONS}
    return {"names": names, "b": b, "A": A, "falls": falls, "fv": fv, "I": I}


# ------------------------------------------------------------------------------------------ statistics
def null(vals: dict, ter: dict, units=None) -> dict:
    """verdict2.planted_ref on {unit: value} over `units` (default: the finite ones), terciles present weighted equally (1/3 each when all are)."""
    units = sorted(u for u in vals if np.isfinite(vals[u])) if units is None else sorted(units)
    if not units:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "p95": float("nan"), "n": 0, "draws": np.full(N_BOOT, np.nan)}
    present = sorted({ter[u] for u in units})
    w = {t: (1 / len(present) if t in present else 0.0) for t in W_TER}
    r = V2.planted_ref({u: {"tercile": ter[u], "v": {"t15": vals[u]}} for u in units}, {"t15": 1}, w, "v", [])
    return {"value": r["value"], "lo": r["lo"], "hi": r["hi"], "p95": r["p95"], "n": len(units), "terciles": present, "draws": r["draws"]}


def interval(point: float, draws) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return {"value": float(point), "lo": float(np.percentile(d, 2.5)) if d.size else float("nan"), "hi": float(np.percentile(d, 97.5)) if d.size else float("nan")}


def common(*maps) -> list:
    return sorted(u for u in maps[0] if all(np.isfinite(m.get(u, np.nan)) for m in maps))


def G_of(I: dict, ter: dict, v: str, units=None) -> dict:
    units = units or common(I[(v, "u")], I[(v, "e")])
    nu, ne = null(I[(v, "u")], ter, units), null(I[(v, "e")], ter, units)
    return {**interval(nu["value"] - ne["value"], nu["draws"] - ne["draws"]), "N_u": nu["value"], "N_e": ne["value"], "n": len(units),
            "draws": nu["draws"] - ne["draws"]}


def D1_of(I: dict, ter: dict, v: str, units=None) -> dict:
    units = units or common(I[("mean", "u")], I[("mean", "e")], I[(v, "u")], I[(v, "e")])
    if not units:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    gm, gv = G_of(I, ter, "mean", units), G_of(I, ter, v, units)
    return {**interval(gm["value"] - gv["value"], gm["draws"] - gv["draws"]), "G_mean": gm["value"], "G_v": gv["value"], "n": len(units),
            "terciles": sorted({ter[u] for u in units})}


def r1_reading(d: dict) -> str:
    if not np.isfinite(d["lo"]):
        return "not read: interval undefined"
    if d["lo"] > R1_LINE:
        return "H_value holds, H_set refuted"
    if d["hi"] < R1_LINE:
        return "H_value refuted"
    return "not separated"


def boot_cases(rows: list, stat) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["neuron"], []).append(r)
    if not rows:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "n_neurons": 0}
    b = US.boot_neurons(by, stat, N_BOOT, SEED)
    return {"value": b["point"], "lo": b["lo"], "hi": b["hi"], "n": b["n_rows"], "n_neurons": b["n_units"]}


def fit(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"slope": float("nan"), "intercept": float("nan"), "r": float("nan"), "n": int(x.size)}
    s, c = np.polyfit(x, y, 1)
    return {"slope": float(s), "intercept": float(c), "r": float(np.corrcoef(x, y)[0, 1]), "n": int(x.size)}


def fit_boot(points: list, keep) -> dict:
    """Least squares over the points that `keep` admits; bootstrap over pairs (all of a pair's points together), 2,000 draws, seed 0."""
    pts = [p for p in points if keep(p)]
    f = fit([p["x"] for p in pts], [p["y"] for p in pts])
    units = sorted({p["pair"] for p in pts})
    by = {u: [p for p in pts if p["pair"] == u] for u in units}
    rng = np.random.default_rng(SEED)
    sl, rr = np.full(N_BOOT, np.nan), np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        q = [p for i in rng.integers(0, len(units), len(units)) for p in by[units[i]]] if units else []
        g = fit([p["x"] for p in q], [p["y"] for p in q])
        sl[b], rr[b] = g["slope"], g["r"]
    return {**f, "slope_ci": interval(f["slope"], sl), "r_ci": interval(f["r"], rr), "n_pairs": len(units)}


def r4_points(z, side: str, S: dict, pair: str) -> list:
    """(x predicted, y measured) per arm (own_u, members) x value on one side; resample averaged over the four draws, x and y alike."""
    U = {(int(l), int(k)): i for i, (l, k) in enumerate(zip(z["U_layer"], z["U_neuron"]))}
    Ua, Uc = z[f"{side}_U_a"].astype(np.float64), z[f"{side}_U_c"].astype(np.float64)
    b = S["b"]
    pos = b > 0
    out = []
    for arm, x in (("own_u", f"{side}_own_u"), ("members", f"{side}_members")):
        if f"set_{x}_layer" not in z.files or not len(z[f"set_{x}_layer"]) or f"{arm}__mean" not in S["falls"] or not pos.any():
            continue
        cols = [U[(int(l), int(k))] for l, k in zip(z[f"set_{x}_layer"], z[f"set_{x}_neuron"])]
        a, c = Ua[:, cols], Uc[:, cols]
        tabs = {"mean": z[f"set_{x}_abar"], "zero": np.zeros(len(cols)), "median": z[f"set_{x}_median"], **{d: z[f"set_{x}_draws"][i] for i, d in enumerate(DRAWS)}}
        pf = {v: float((((a - np.asarray(t, float)[None]) * c).sum(1)[pos] / b[pos]).mean()) for v, t in tabs.items()}
        for v in ("mean", "zero", "median"):
            out.append({"pair": pair, "side": side, "arm": arm, "value": v, "x": pf[v], "y": S["fv"][(arm, v)]})
        out.append({"pair": pair, "side": side, "arm": arm, "value": "resample", "x": float(np.mean([pf[d] for d in DRAWS])), "y": S["fv"][(arm, "res_mean")]})
    return out


# ------------------------------------------------------------------------------------------ gates
def gate(value, passes, fi_input, fi_value, fi_failed, identity, reason, **kw) -> dict:
    return {"value": value, "pass": bool(passes), "failing_input": {"input": fi_input, "value": fi_value}, "failing_input_failed": fi_failed,
            "identity": {"value": identity, "reason": reason}, **kw}


def gates(m: dict, pairs: dict, cases: list, ter: dict, run: pathlib.Path, targets: tuple, fi: str | None) -> dict:
    out = {}
    Iu = {u: p["J"]["I"][("mean", "u")] for u, p in pairs.items()}
    Ie = {u: p["J"]["I"][("mean", "e")] for u, p in pairs.items()}
    Iinv = {u: ratio(p["J"]["fv"].get(("cross_inv", "mean"), np.nan), p["J"]["fv"].get(("own_inv", "mean"), np.nan)) for u, p in pairs.items()}
    Nu, Ne, Ninv = null(Iu, ter), null(Ie, ter), null(Iinv, ter)
    live = [r for r in cases if r["live"][("mean", "e")]]
    Ic = float(np.median([r["I"][("mean", "e")] for r in live])) if live else float("nan")
    ok = lambda v, t: bool(np.isfinite(v) and abs(v - t) <= KNOWN_TOL)
    ne_used = Ninv["value"] if fi == "known_inverted" else Ne["value"]
    out["known_number"] = gate({"N_mean_unexcluded": Nu["value"], "N_mean_excluded": ne_used, "I_excluded_mean": Ic},
                               ok(Nu["value"], targets[0]) and ok(ne_used, targets[1]) and ok(Ic, targets[2]),
                               "N(mean, e) with the exclusion mask inverted (sets ranked among B_t members only)", Ninv["value"],
                               not ok(Ninv["value"], targets[1]), None, "none (§3.3)", targets=list(targets), tol=KNOWN_TOL, n_live_cases=len(live),
                               n_inverted_pairs=Ninv["n"], N_mean_excluded_read=Ne["value"])
    idv, idf, rv, rf, pl = [], [], [], [], []
    for u, p in pairs.items():
        for s in ("J", "O"):
            S = p[s]
            scale = np.abs(S["b"]).max()
            dlt = lambda n, ref: float(np.abs(S["A"][S["names"].index(n)] - ref).max() / scale)
            idv.append(dlt("identity", S["b"]))
            if s == "J":
                idf.append(dlt("identity_fail", S["b"]))
                ref = S["A"][S["names"].index("own_u__mean")]
                rv.append(dlt("resconst_abar", ref))
                rf.append(dlt("resconst_2abar", ref))
                z = p["z"]
                mem = len(z["set_J_members_layer"]) > 0
                if mem:
                    first = lambda x: (int(z[f"set_{x}_layer"][0]), int(z[f"set_{x}_neuron"][0]))
                    assert len(z["set_J_single_layer"]) == 1 and first("J_single") == first("J_members"), (u, "the planted member is not the largest-|ā| B_t member")
                resp = {n: float(np.abs(S["A"][S["names"].index(n)] - S["b"]).mean() / scale)
                        for n in ("planted_dose1", "planted", "planted_same_layer_dose1", "planted_same_layer_dose10")}
                d0 = max(float(np.abs(S["A"][S["names"].index(n)] - S["b"]).max()) for n in ("planted_same_layer_dose1", "planted_same_layer_dose10"))
                pl.append({"unit": u, "member": mem, **resp, "max_abs_delta_same_layer": d0})
    for r in cases:
        S = r["S"]
        idv.append(float(np.abs(S["A"][S["names"].index("identity")] - S["b"]).max() / np.abs(S["b"]).max()))
    v_id = max(idf) if fi == "identity_one" else max(idv)
    out["identity"] = gate(v_id, v_id <= ID_TOL, "own_u's first member written at ā in place of the empty set", max(idf), max(idf) > ID_TOL,
                           max(idv), "the gate is read on the identity arm itself", tol=ID_TOL, n_sides=len(idv))
    v_r = max(rf) if fi == "resample_2abar" else max(rv)
    out["resample_known"] = gate(v_r, v_r <= RES_TOL, "the constant vector 2ā in place of ā", max(rf), max(rf) > RES_TOL, max(rv),
                                 "the gate is an identity check", tol=RES_TOL)
    med = lambda x: float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")
    rows = [r for r in pl if r["member"]]
    share = lambda d1, d10: float(np.mean([r[d10] > r[d1] > 10 * ID_TOL for r in rows])) if rows else float("nan")
    v_pl, v_pf = share("planted_dose1", "planted"), share("planted_same_layer_dose1", "planted_same_layer_dose10")
    v_p = v_pf if fi == "planted_same_layer" else v_pl
    out["planted"] = gate(v_p, v_p >= PLANTED_SHARE, "the same two writes into neuron (L, (a + 1) mod W) of the pole's own layer", v_pf,
                          not v_pf >= PLANTED_SHARE, None, "none (§3.3)", line=PLANTED_SHARE, tol_line=10 * ID_TOL, n_sides=len(rows),
                          n_sides_excluded=len(pl) - len(rows), dose1_median=med([r["planted_dose1"] for r in rows]),
                          dose10_median=med([r["planted"] for r in rows]),
                          failing_input_max_abs_delta=max([r["max_abs_delta_same_layer"] for r in rows], default=float("nan")), sides=pl)
    G = Nu["value"] - Ne["value"]
    out["room"] = gate(G, G >= ROOM_LINE, None, None, None, None, "none (§3.3)", line=ROOM_LINE)
    sp = run / "samples" / "e1.jsonl"
    n_ok = 0
    if sp.exists() and fi != "samples_missing":
        for line in sp.read_text().split("\n"):
            if line:
                x = json.loads(line)
                n_ok += bool(x["contexts"] and x["contexts"][0].get("marked_token") is not None and x["members"] is not None and "a_after" in x["contexts"][0])
    out["samples"] = gate(n_ok, n_ok >= N_SAMPLE_LINES, "the samples file absent", 0, True, None, "none (§3.3)", want=N_SAMPLE_LINES)
    hb = json.loads((run / "high_background.json").read_text())
    inB = {(int(l), int(k)) for l, k, _ in hb["members"]}
    n_in = {e: sum((int(l), int(k)) in inB for p in pairs.values() for x in p["z"].files if x.endswith(f"_{e}_layer") and x.startswith("set_")
                   for l, k in zip(p["z"][x], p["z"][x.replace("_layer", "_neuron")])) for e in ("e", "u")}
    out["exclusion"] = gate(n_in["e"], n_in["e"] == 0, "the unexcluded (u) sets in place of the excluded ones", n_in["u"], n_in["u"] > 0, None,
                            "members of the run's high_background.json in the pairs' excluded sets, recounted from the npz", job=m["gates"]["exclusion"])
    for name in ("capture", "coefficient"):
        g = m["gates"][name]
        fi_ = g.get("failing_input")
        out[name] = gate(g.get("value", g.get("max_abs", g.get("n_in_B"))), g["pass"], fi_["input"] if isinstance(fi_, dict) else None,
                         fi_.get("value", fi_.get("max_abs")) if isinstance(fi_, dict) else None, g.get("failing_input_failed"), None, "the job's instrument check")
    return out


def exit_code(G: dict, fi: str | None) -> tuple[int, str]:
    if fi:
        t = FAILING[fi]
        if G[t]["pass"]:
            return 1, f"FAILING_INPUT {fi}: gate {t} passed under its failing input: the gate cannot fail"
        return (3 if t == "known_number" else 4), f"FAILING_INPUT {fi}: gate {t} failed, as it must; rules cancelled"
    bad = [k for k, g in G.items() if g["failing_input_failed"] is False]
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    if not G["known_number"]["pass"]:
        return 3, "the known number does not reproduce"
    failed = [k for k, g in G.items() if not g["pass"]]
    if failed:
        return 4, f"gates failed: {failed}; rules cancelled"
    return 0, "full read"


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e1_items.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e1"))
    ap.add_argument("--known-targets", default=",".join(map(str, TARGETS)), help="N(mean, u), N(mean, e), I_e(mean); the dry run passes its recount")
    ap.add_argument("--failing-input", default=None, choices=sorted(FAILING))
    ap.add_argument("--spec6", default=str(SPEC6_T15))
    return ap


def main():
    a = parser().parse_args()
    run, ip = pathlib.Path(a.run), pathlib.Path(a.items)
    items = json.loads(ip.read_text())
    isha = sha256(ip)
    miss = check_complete(run, items, isha)
    if miss:
        stop(miss)
    targets = tuple(float(x) for x in a.known_targets.split(","))
    fi = a.failing_input
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    m = json.loads((run / "metrics.json").read_text())
    ter = {p["unit"]: p["tercile"] for p in items["planted"]}
    pairs, sets_J = {}, {}
    for p in items["planted"]:
        z = np.load(run / "e1" / "pairs" / f"{p['unit']}.npz")
        rec = m["pairs"][p["unit"]]["sides"]
        pairs[p["unit"]] = {s: read_side(z, s, rec[s]) for s in ("J", "O")}
        pairs[p["unit"]]["z"] = z
        sets_J[p["unit"]] = [(int(l), int(k)) for l, k in zip(z["set_J_members_layer"], z["set_J_members_neuron"])]
    cases = []
    for j in items["primary"]:
        z = np.load(run / "e1" / "cases" / f"{case_key(j)}.npz")
        S = read_side(z, "J", m["cases"][j["job"]]["sides"]["J"])
        live = {}
        for v in SV:
            for e in CONS:
                own, rnd = S["fv"].get((f"own_{e}", v), np.nan), S["fv"].get((f"random_{e}", v), np.nan)
                live[(v, e)] = bool(np.isfinite(own) and own >= 2 * abs(rnd) and S["falls"][f"own_{e}__mean"]["n_pos"] >= 3)
        cases.append({"job": j["job"], "neuron": j["pole"][:-1], "I": S["I"], "live": live, "S": S, "fv": S["fv"], "spec4": j["spec4"]})

    G = gates(m, pairs, cases, ter, run, targets, fi)
    code, why = exit_code(G, fi)
    all_cancel = any(not G[k]["pass"] for k in G if k != "room")
    room_cancel = not G["room"]["pass"]

    I = {(v, e): {u: p["J"]["I"][(v, e)] for u, p in pairs.items()} for v in SV for e in CONS}
    A1 = {f"{v}__{e}": {k: x for k, x in null(I[(v, e)], ter).items() if k != "draws"} for v in SV for e in CONS}
    Gv = {v: {k: x for k, x in G_of(I, ter, v).items() if k != "draws"} for v in SV}
    rules = {}
    for name, v in (("R1", "res_mean"), ("R1z", "zero"), ("R1m", "median")):
        d = D1_of(I, ter, v)
        rd = "cancelled: " + ("a gate failed" if all_cancel else "room failed") if (all_cancel or room_cancel) else r1_reading(d)
        rules[name] = {**d, "line": R1_LINE, "value_written": v, "reading": rd, "prediction": PRED[name]}
    d1med = D1_of(I, ter, "res_median")

    def cdiff(v1, e1, v2, e2):
        rows = [r for r in cases if r["live"][(v1, e1)] and r["live"][(v2, e2)] and np.isfinite(r["I"][(v1, e1)]) and np.isfinite(r["I"][(v2, e2)])]
        return boot_cases(rows, lambda rs: float(np.median([r["I"][(v1, e1)] for r in rs]) - np.median([r["I"][(v2, e2)] for r in rs])))
    d2 = cdiff("res_mean", "u", "mean", "e")
    if all_cancel:
        r2 = "cancelled: a gate failed"
    elif not np.isfinite(d2["lo"]):
        r2 = "not read: interval undefined"
    elif -R2_BAND <= d2["lo"] and d2["hi"] <= R2_BAND:
        r2 = "the two routes agree"
    elif d2["lo"] > R2_BAND or d2["hi"] < -R2_BAND:
        r2 = "the two routes do not agree"
    else:
        r2 = "not separated"
    rules["R2"] = {**d2, "band": [-R2_BAND, R2_BAND], "reading": r2, "prediction": PRED["D2"]}
    R3 = {v: cdiff(v, "e", "mean", "e") for v in ("res_mean", "res_median", "zero", "median")}
    cI = {f"{v}__{e}": boot_cases([r for r in cases if r["live"][(v, e)] and np.isfinite(r["I"][(v, e)])], lambda rs, v=v, e=e: float(np.median([r["I"][(v, e)] for r in rs])))
          for v in SV for e in CONS}

    pts = []
    for u, p in pairs.items():
        for s in ("J", "O"):
            pts += r4_points(p["z"], s, p[s], u)
    R4 = {"members": fit_boot(pts, lambda q: q["arm"] == "members"), "own": fit_boot(pts, lambda q: q["arm"] == "own_u"), "pooled": fit_boot(pts, lambda q: True),
          "points": [{k: q[k] for k in ("pair", "side", "arm", "value", "x", "y")} for q in pts],
          "units": "x and y in units of a_P: (a_P before - after) / a_P before, mean over contexts with a_P > 0; resample averaged over the four draws"}

    mem = {u for u, p in pairs.items() if ("members", "mean") in p["J"]["fv"]}
    mr_pt = lambda us: ratio(float(np.median([pairs[u]["J"]["fv"][("members", "res_mean")] for u in us])), float(np.median([pairs[u]["J"]["fv"][("members", "mean")] for u in us])))
    rng = np.random.default_rng(SEED)
    mus = sorted(mem)
    mdraw = [mr_pt([mus[i] for i in rng.integers(0, len(mus), len(mus))]) for _ in range(N_BOOT)] if mus else []
    members_ratio = {**interval(mr_pt(mus), mdraw), "n_pairs": len(mus), "prediction": PRED["members_ratio"]} if mus else {"value": float("nan"), "n_pairs": 0}

    reg = {(int(x["layer"]), int(x["neuron"])): x["regime"] for x in items["regime"]["members"]}
    groups = {}
    for u in pairs:
        r = {reg.get(k, "unclassified") for k in sets_J[u]}
        g = "none" if not r else ("unclassified" if "unclassified" in r else ("mixed" if len(r) == 2 else r.pop()))
        groups.setdefault(g, []).append(u)
    split = {}
    for g in ("sparse", "dense", "mixed", "unclassified", "none"):
        us = sorted(groups.get(g, []))
        if not us:
            split[g] = {"n_pairs": 0}
            continue
        cu = set(common(*(I[(w, "u")] for w in ("mean", "zero", "median", "res_mean"))))
        Nv = {v: null(I[(v, "u")], ter, [x for x in us if x in cu])["value"] for v in ("mean", "zero", "median", "res_mean")}
        c1 = set(common(I[("mean", "u")], I[("mean", "e")], I[("res_mean", "u")], I[("res_mean", "e")]))
        d = D1_of(I, ter, "res_mean", [x for x in us if x in c1])
        top = max(Nv, key=lambda v: Nv[v] if np.isfinite(Nv[v]) else -np.inf)
        readable = len(us) >= MIN_GROUP and g in ("sparse", "dense", "mixed")
        split[g] = {"n_pairs": len(us), "D1": {k: d[k] for k in ("value", "lo", "hi", "n")}, "N_u": Nv, "highest_of_four": top, "pairs": us,
                    "reading": (("D1 " + r1_reading(d)) + ("; zero highest" if top == "zero" else f"; {top} highest")) if readable and not (all_cancel or room_cancel)
                    else ("no reading: fewer than 10 pairs" if len(us) < MIN_GROUP or g not in ("sparse", "dense", "mixed") else "cancelled")}

    IO = {(v, e): {u: p["O"]["I"][(v, e)] for u, p in pairs.items()} for v in SV for e in CONS}
    Ib = {(v, e): {u: float(np.mean([p["J"]["I"][(v, e)], p["O"]["I"][(v, e)]])) for u, p in pairs.items()} for v in SV for e in CONS}
    sides = {"O": {f"{v}__{e}": null(IO[(v, e)], ter)["value"] for v in SV for e in CONS}, "both": {f"{v}__{e}": null(Ib[(v, e)], ter)["value"] for v in SV for e in CONS},
             "G_O": {v: G_of(IO, ter, v)["value"] for v in SV}, "D1_O": D1_of(IO, ter, "res_mean")["value"], "D1_both": D1_of(Ib, ter, "res_mean")["value"]}

    agree = {"spec4_cases": {"own_e_median_abs_diff": float(np.median([abs(r["fv"][("own_e", "mean")] - r["spec4"]["own"]) for r in cases])),
                             "cross_e_median_abs_diff": float(np.median([abs(r["fv"][("cross_e", "mean")] - r["spec4"]["cross"]) for r in cases]))},
             "spec4_pairs_I_excluded_median_abs_diff": float(np.nanmedian([abs(pairs[p["unit"]]["J"]["I"][("mean", "e")] - p["spec4"]["I_excluded"]) for p in items["planted"]]))}
    s6 = pathlib.Path(a.spec6)
    if (s6 / "abar.npz").exists() and np.load(run / "values.npz")["abar"].shape == np.load(s6 / "abar.npz")["abar"].shape:
        ab, ab6 = np.load(run / "values.npz")["abar"].astype(np.float64), np.load(s6 / "abar.npz")["abar"].astype(np.float64)
        agree["spec6_abar_max_scaled_diff"] = float((np.abs(ab - ab6) / (1 + np.abs(ab6))).max())
        dd = []
        for u, p in pairs.items():
            for x in ("own", "cross"):
                f6 = s6 / "falls" / f"{u}__planted__{x}__none__free.npz"
                if f6.exists():
                    z6 = np.load(f6)
                    dd.append(abs(p["J"]["fv"][(f"{x}_u", "mean")] - job_fall(z6["a_before"].astype(np.float64), z6["a_after"].astype(np.float64))["mean"]))
        agree["spec6_pairs_unexcluded_median_abs_diff"] = float(np.median(dd)) if dd else None
        agree["spec6_pairs_n"] = len(dd)

    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    one = json.loads((run / "samples" / "e1.jsonl").read_text().split("\n")[0]) if (run / "samples" / "e1.jsonl").exists() else None
    verdict = {"inputs": {"run": rel(run), "items": rel(ip), "items_sha256": isha, "n_boot": N_BOOT, "seed": SEED, "failing_input": fi, "known_targets": list(targets),
                          "git": git, "spec": "studies/instruments/SPEC_instruments.md §3; amendments before freeze 1, items 6-8"},
               "count": {"pairs": len(pairs), "cases": len(cases), "cases_live_mean_e": sum(r["live"][("mean", "e")] for r in cases), "pairs_with_members_J": len(mem),
                         "regime_groups": {g: len(v) for g, v in groups.items()}, "B_t_vs_spec4": m.get("B_t_vs_spec4")},
               "exit": code, "exit_reason": why, "gates": G, "rules": rules,
               "reported": {"A1": A1, "G": Gv, "D1_res_median": {k: d1med[k] for k in ("value", "lo", "hi", "n")}, "R3": R3, "cases_I": cI, "R4": R4,
                            "members_ratio": members_ratio, "regime_split": split, "sides": sides, "agreement": agree},
               "predictions": PRED,
               "sample": None if one is None else {"pair": one["pair"], "value": one["value"], "construction": one["construction"], "arm": one["arm"],
                                                   "context": {k: one["contexts"][0][k] for k in ("prompt", "marked_token", "a_before", "a_after", "fall")}}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e1.json").write_text(json.dumps(verdict, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "GRID_e1.md").write_text(grid(verdict))
    for k, g in G.items():
        fi_ = g["failing_input"]
        fs = "none" if fi_["input"] is None else f"{fi_['input']}: {fmt(fi_['value'])} -> {'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'}"
        print(f"GATE {k}: {fmt(g['value'])} -> {'pass' if g['pass'] else 'FAIL'} (failing input {fs})")
    pg = G["planted"]
    print(f"GATE planted sides: {pg['n_sides']} side-J sides with a B_t member in the cross set, {pg['n_sides_excluded']} without (excluded); median |Δa_P| "
          f"dose 1 {pg['dose1_median']:.3e}, dose 10 {pg['dose10_median']:.3e} (line 10 x 1e-6); failing input max |Δa_P| {pg['failing_input_max_abs_delta']!r}")
    for k, r in rules.items():
        print(f"RULE {k}: {fmt(r['value'])} [{fmt(r['lo'])}, {fmt(r['hi'])}] n {r['n']} -> {r['reading']}")
    print(f"REPORTED R4 pooled slope {fmt(R4['pooled']['slope'])} r {fmt(R4['pooled']['r'])}; members slope {fmt(R4['members']['slope'])}; own slope "
          f"{fmt(R4['own']['slope'])}; members ratio {fmt(members_ratio['value'])}; regime groups {verdict['count']['regime_groups']}")
    print(why)
    print(f"VERDICT_E1 exit {code}")
    sys.exit(code)


def fmt(x) -> str:
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k} {fmt(v)}" for k, v in x.items()) + "}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.4f}" if np.isfinite(x) else "nan"
    return str(x)


def grid(v: dict) -> str:
    R, P, rp = v["rules"], v["predictions"], v["reported"]
    iv = lambda d: f"{fmt(d['value'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"
    kn = v["gates"]["known_number"]["value"]
    rows = [("E1 known number", P["known"], fmt(kn), "pass" if v["gates"]["known_number"]["pass"] else "FAIL"),
            ("E1 R1 (H_value)", P["R1"], iv(R["R1"]), R["R1"]["reading"]), ("E1 R1z", P["R1z"], iv(R["R1z"]), R["R1z"]["reading"]),
            ("E1 R1m", P["R1m"], iv(R["R1m"]), R["R1m"]["reading"]), ("E1 R2 (routes)", P["D2"], iv(R["R2"]), R["R2"]["reading"]),
            ("E1 R3", P["D3"], iv(rp["R3"]["res_mean"]), "reported"),
            ("E1 R4", P["R4"], f"r {fmt(rp['R4']['pooled']['r'])}, slope {iv(rp['R4']['pooled']['slope_ci'])}", "reported"),
            ("N(resample, u)", P["N_res_u"], fmt(rp["A1"]["res_mean__u"]["value"]), "reported"),
            ("G(resample)", P["G_res"], iv(rp["G"]["res_mean"]), "reported"), ("G(zero)", P["G_zero"], iv(rp["G"]["zero"]), "reported"),
            ("G(median)", P["G_median"], iv(rp["G"]["median"]), "reported"),
            ("members-alone fall, resample over mean", P["members_ratio"], fmt(rp["members_ratio"].get("value")), "reported"),
            ("regime split (amendment 6)", P["regime"], "; ".join(f"{g} n {s['n_pairs']}" + (f" D1 {fmt(s['D1']['value'])}, {s['highest_of_four']} highest" if s["n_pairs"] else "")
                                                                  for g, s in rp["regime_split"].items()),
             "; ".join(f"{g}: {s['reading']}" for g, s in rp["regime_split"].items() if s["n_pairs"]))]
    lines = [f"E1 grid, {v['count']['pairs']} pairs, {v['count']['cases']} cases ({v['count']['cases_live_mean_e']} live under mean, excluded); exit {v['exit']} "
             f"({v['exit_reason']}); bootstrap 2,000 draws, seed 0; verdict_e1.json at {v['inputs']['git']}.", "",
             "| row | prediction | outcome | reading |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
