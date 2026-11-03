"""INSTRUMENTS E1b verdict (studies/instruments/SPEC_instruments.md §3.6, §3.4 R5, §8; amendments 6, 7, 20-22). Offline, on the two models' banks;
NumPy. The statistics are verdict_e1.py's, imported unchanged (null = verdict2.planted_ref on side J, terciles weighted equally over those present,
pairs resampled within tercile, 2,000 draws, seed 0; G_of and D1_of paired over the same resampled pairs; read_side recomputes every job fall from
the npz and asserts it equal to metrics.json).

    <harvest venv python> studies/instruments/scripts/verdict_e1b.py --run <the pipeline's out dir: g4/ and q4b/ step dirs> [--models g4,q4b]
    failing inputs, each must make its target gate fail on every model read: --failing-input known_wrong | completeness_wrong_layer | own_other |
        random_is_own | highbg_gauss | identity_one | resample_2abar | planted_same_layer | samples_missing

Bank per model <run>/<model>/: metrics.json (stage e1b, the model key, status done, the items' sha256), values.npz, high_background.json,
high_background_per_layer.json, every pair's e1b/<model>/pairs/<unit>.npz with every arm the job plans (E1's want_arms), every single's
e1b/<model>/singles/<pole>.npz with identity, own_u, random_u, other_own_u (mean value). Otherwise exit 5 and nothing is written.
Gates per model, each with its value, its failing input and its identity value:
  known_activation, completeness  the adapter on these weights (the job's numbers): exit 3 when either fails (the known numbers of E1b).
  capture, coefficient            the job's instrument checks with their failing inputs.
  high_background  recomputed from values.npz (asserted equal to the job's): the share of the n_up layers whose top-1% cut is >= 10 x the layer's
                   median |ā|, >= 0.5. Failing input highbg_gauss: ā replaced by Gaussian draws with each layer's standard deviation (seed 0).
  own_fall         median over the 30 singles of the own_u job fall >= 0.3. Failing input own_other: the partner's own_u (the sets of a different pole).
  random_matched   median random_u fall < 0.5 x the median own_u fall. Failing input random_is_own: random_u replaced by own_u (the partner's own_u in
                   place of own_u, §3.6's wording, is reported: it cannot make this gate fail, as the dry run's tiny bank shows).
  identity, resample_known, planted, samples, exclusion  E1's gates on this model's pairs (planted: amendment 20).
A model with a failed gate (or a failing input that does not fail) is stamped cancelled; the other model is read.
Rules per model: R5 D1 = G(mean) - G(resample) (resample: the mean over the four draws), N on side J; the line is half of that model's own G(mean)
point: interval entirely above -> "H_value holds, H_set refuted"; entirely below -> "H_value refuted"; otherwise "not separated"; when G(mean) is
under 0.03 the reading is "no term to remove (G(mean) < 0.03)" (§3.1 H_model's first refuting observation). R5z, R5m the same with zero and median.
Reported per model: the A1 table (N(v, e) with its interval and weighted 95th percentile per value x construction), G(v), D1 under the draws'
median (amendment 7), side O and both sides, the regime split (amendment 6: pairs grouped by the regime of the B_t members their side-J cross_u
set carries, classified from the harvest bank's stats with build_items_e1.regime_of; a group under 10 pairs is reported without a reading), the
high-background members (distinct members entering the unexcluded own sets, their depth profile, their share of the sets' members and of the sets'
summed attribution, members in the per-layer 1% set), the singles, the side purity.
Exit: 5 incomplete bank; 1 a failing input that does not fail; 3 a known number that does not reproduce; 4 a cancelled rule; 0 a full read.
Under --failing-input the outputs go to <out>/failing_input_<name>/.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import build_items_e1 as B1  # noqa: E402  (regime_of, unchanged)
import verdict_e1 as V1  # noqa: E402  (null, G_of, D1_of, read_side, want_arms, job_fall, gate, interval, common, fmt; unchanged)

MODELS = ("g4", "q4b")
NAMES = {"g4": "google/gemma-3-4b-pt", "q4b": "Qwen/Qwen3-4B-Base"}
HV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1")
SV, CONS = V1.SV, V1.CONS
SINGLE_ARMS = ("identity", "own_u__mean", "random_u__mean", "other_own_u__mean")
OWN_LINE, RANDOM_FRAC, HB_RATIO, HB_LAYER_SHARE, HB_FAIL_SEED = 0.3, 0.5, 10.0, 0.5, 0
NO_TERM = 0.03
FRAC = 0.01
N_SAMPLE_LINES = 54
KNOWN_GATES = ("known_activation", "completeness")
FAILING = {"known_wrong": "known_activation", "completeness_wrong_layer": "completeness", "own_other": "own_fall", "random_is_own": "random_matched",
           "highbg_gauss": "high_background", "identity_one": "identity", "resample_2abar": "resample_known", "planted_same_layer": "planted",
           "samples_missing": "samples"}
PRED = {"g4": "G(mean) 0.08 [0.03, 0.15]; D1 above 0.04 -> holds (§3.5, §14)", "q4b": "G(mean) 0.06 [0.02, 0.12]; D1 above 0.03 -> holds (§3.5, §14)",
        "regime": "amendment 6: D1 carried by the sparse members; on dense-member sets the zero arm's null is the highest of the four",
        "members": "Olmo: 6.1 percent of members, median 3 percent of attribution (§3.6)"}


# ------------------------------------------------------------------------------------------ the bank
def stop(missing: list):
    print("E1B_BANK_INCOMPLETE: the E1b bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def check_complete(d: pathlib.Path, mk: str, it: dict, isha: str) -> list:
    p = d / "metrics.json"
    if not p.exists():
        return [f"{p}: no metrics.json"]
    m = json.loads(p.read_text())
    miss = [f"{mk} metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "e1b"), ("model_key", mk), ("status", "done"), ("items_sha256", isha))
            if m.get(k) != w]
    miss += [f"{mk}: {x} absent" for x in ("values.npz", "high_background.json", "high_background_per_layer.json") if not (d / x).exists()]
    for p_ in it["planted"]:
        f = d / "e1b" / mk / "pairs" / f"{p_['unit']}.npz"
        if p_["unit"] not in m.get("pairs", {}) or not f.exists():
            miss.append(f"{mk} pairs: {p_['unit']} (record or npz)")
            continue
        z = np.load(f)
        for s in ("J", "O"):
            got = {str(x) for x in z[f"{s}_arms"]} if f"{s}_arms" in z.files else set()
            lack = V1.want_arms(z, s, True) - got
            if lack:
                miss.append(f"{mk} pairs: {p_['unit']} side {s} lacks {sorted(lack)[:4]}")
    for s in it["singles"]:
        f = d / "e1b" / mk / "singles" / f"{s['pole']}.npz"
        if s["pole"] not in m.get("singles", {}) or not f.exists():
            miss.append(f"{mk} singles: {s['pole']} (record or npz)")
            continue
        lack = set(SINGLE_ARMS) - {str(x) for x in np.load(f)["J_arms"]}
        if lack:
            miss.append(f"{mk} singles: {s['pole']} lacks {sorted(lack)}")
    return miss


def layer_cut_ratio(abar: np.ndarray) -> np.ndarray:
    x = np.abs(np.asarray(abar, np.float64))
    k = int(round(FRAC * x.shape[1]))
    return -np.sort(-x, 1)[:, k - 1] / np.median(x, 1)


# ------------------------------------------------------------------------------------------ gates
def model_gates(d: pathlib.Path, mk: str, m: dict, pairs: dict, singles: dict, fi: str | None) -> dict:
    gate = V1.gate
    out = {}
    for name in KNOWN_GATES:
        g = m["gates"][name]
        wrong = g["failing_input"]["value"]
        v = wrong if fi == {"known_activation": "known_wrong", "completeness": "completeness_wrong_layer"}[name] else g.get("ratio", g.get("median_err_over_pole_max"))
        out[name] = gate(v, v <= g["tol"], g["failing_input"]["input"], wrong, wrong > g["tol"], None, "the job's number on these weights", tol=g["tol"])
    for name in ("capture", "coefficient"):
        g = m["gates"][name]
        fi_ = g.get("failing_input")
        out[name] = gate(g.get("value", g.get("max_abs")), g["pass"], fi_["input"] if isinstance(fi_, dict) else None,
                         fi_.get("value", fi_.get("max_abs")) if isinstance(fi_, dict) else None, g.get("failing_input_failed"), None, "the job's instrument check")
    ab = np.load(d / "values.npz")["abar"].astype(np.float64)
    n_up = int(m["background"]["n_up"])
    r = layer_cut_ratio(ab[:n_up])
    fake = np.random.default_rng(HB_FAIL_SEED).normal(0, 1, ab[:n_up].shape) * ab[:n_up].std(1)[:, None]
    rf = layer_cut_ratio(fake)
    sh, shf = float(np.mean(r >= HB_RATIO)), float(np.mean(rf >= HB_RATIO))
    assert abs(sh - m["gates"]["high_background"]["value"]) < 1e-12, (mk, sh, m["gates"]["high_background"]["value"], "the recount differs from the job's")
    v = shf if fi == "highbg_gauss" else sh
    out["high_background"] = gate(v, v >= HB_LAYER_SHARE, "ā replaced by Gaussian draws with each layer's standard deviation (seed 0)", shf, not shf >= HB_LAYER_SHARE,
                                  None, "none", line=HB_LAYER_SHARE, ratio_line=HB_RATIO, ratio_median=float(np.median(r)), n_layers=n_up,
                                  n_layers_over=int((r >= HB_RATIO).sum()))
    med = lambda arm: float(np.nanmedian([s["falls"][arm]["mean"] for s in singles.values()]))
    own, rnd, oth = med("own_u__mean"), med("random_u__mean"), med("other_own_u__mean")
    idv = max(abs(s["falls"]["identity"]["mean"]) for s in singles.values() if np.isfinite(s["falls"]["identity"]["mean"]))
    v = oth if fi == "own_other" else own
    out["own_fall"] = gate(v, v >= OWN_LINE, "the partner's own_u (the sets of a different pole) in place of own_u", oth, not oth >= OWN_LINE, idv,
                           "the identity arm's fall on the singles", line=OWN_LINE, n=len(singles))
    r_used = own if fi == "random_is_own" else rnd
    out["random_matched"] = gate(r_used, r_used < RANDOM_FRAC * own, "random_u replaced by own_u (a matching that returns the set it matches)", own,
                                 not own < RANDOM_FRAC * own, idv, "the identity arm's fall on the singles", line=RANDOM_FRAC * own, own_median=own, other_median=oth,
                                 partner_in_place_of_own={"value": rnd, "line": RANDOM_FRAC * oth, "pass": bool(rnd < RANDOM_FRAC * oth)})
    # E1's gates on the pairs (identity also on the singles)
    idv_, idf, rv, rf_, pl = [], [], [], [], []
    for u, p in pairs.items():
        for s in ("J", "O"):
            S = p[s]
            scale = np.abs(S["b"]).max()
            dlt = lambda n, ref: float(np.abs(S["A"][S["names"].index(n)] - ref).max() / scale)
            idv_.append(dlt("identity", S["b"]))
            if s == "J":
                idf.append(dlt("identity_fail", S["b"]))
                ref = S["A"][S["names"].index("own_u__mean")]
                rv.append(dlt("resconst_abar", ref))
                rf_.append(dlt("resconst_2abar", ref))
                z = p["z"]
                mem = len(z["set_J_members_layer"]) > 0
                if mem:
                    first = lambda x: (int(z[f"set_{x}_layer"][0]), int(z[f"set_{x}_neuron"][0]))
                    assert len(z["set_J_single_layer"]) == 1 and first("J_single") == first("J_members"), (u, "the planted member is not the largest-|ā| B_t member")
                resp = {n: float(np.abs(S["A"][S["names"].index(n)] - S["b"]).mean() / scale)
                        for n in ("planted_dose1", "planted", "planted_same_layer_dose1", "planted_same_layer_dose10")}
                d0 = max(float(np.abs(S["A"][S["names"].index(n)] - S["b"]).max()) for n in ("planted_same_layer_dose1", "planted_same_layer_dose10"))
                pl.append({"unit": u, "member": mem, **resp, "max_abs_delta_same_layer": d0})
    for s in singles.values():
        b, A = s["b"], s["A"]
        idv_.append(float(np.abs(A[s["names"].index("identity")] - b).max() / np.abs(b).max()))
    v_id = max(idf) if fi == "identity_one" else max(idv_)
    out["identity"] = gate(v_id, v_id <= V1.ID_TOL, "own_u's first member written at ā in place of the empty set", max(idf), max(idf) > V1.ID_TOL, max(idv_),
                           "the gate is read on the identity arm itself", tol=V1.ID_TOL, n_sides=len(idv_))
    v_r = max(rf_) if fi == "resample_2abar" else max(rv)
    out["resample_known"] = gate(v_r, v_r <= V1.RES_TOL, "the constant vector 2ā in place of ā", max(rf_), max(rf_) > V1.RES_TOL, max(rv), "the gate is an identity check",
                                 tol=V1.RES_TOL)
    rows = [x for x in pl if x["member"]]
    share = lambda d1, d10: float(np.mean([x[d10] > x[d1] > 10 * V1.ID_TOL for x in rows])) if rows else float("nan")
    v_pl, v_pf = share("planted_dose1", "planted"), share("planted_same_layer_dose1", "planted_same_layer_dose10")
    v_p = v_pf if fi == "planted_same_layer" else v_pl
    nm = lambda xs: float(np.nanmedian(xs)) if len(xs) and np.isfinite(xs).any() else float("nan")
    out["planted"] = gate(v_p, v_p >= V1.PLANTED_SHARE, "the same two writes into neuron (L, (a + 1) mod W) of the pole's own layer", v_pf,
                          not v_pf >= V1.PLANTED_SHARE, None, "none (§3.3)", line=V1.PLANTED_SHARE, n_sides=len(rows), n_sides_excluded=len(pl) - len(rows),
                          dose1_median=nm([x["planted_dose1"] for x in rows]), dose10_median=nm([x["planted"] for x in rows]),
                          failing_input_max_abs_delta=max([x["max_abs_delta_same_layer"] for x in rows], default=float("nan")), sides=pl)
    sp = d / "samples" / f"e1b_{mk}.jsonl"
    n_ok = 0
    if sp.exists() and fi != "samples_missing":
        for line in sp.read_text().split("\n"):
            if line:
                x = json.loads(line)
                n_ok += bool(x["contexts"] and x["contexts"][0].get("marked_token") is not None and x["members"] is not None and "a_after" in x["contexts"][0])
    out["samples"] = gate(n_ok, n_ok >= N_SAMPLE_LINES, "the samples file absent", 0, True, None, "none (§3.3)", want=N_SAMPLE_LINES)
    hb = json.loads((d / "high_background.json").read_text())
    inB = {(int(l), int(k)) for l, k, _ in hb["members"]}
    n_in = {e: sum((int(l), int(k)) in inB for p in pairs.values() for x in p["z"].files if x.endswith(f"_{e}_layer") and x.startswith("set_")
                   for l, k in zip(p["z"][x], p["z"][x.replace("_layer", "_neuron")])) for e in ("e", "u")}
    out["exclusion"] = gate(n_in["e"], n_in["e"] == 0, "the unexcluded (u) sets in place of the excluded ones", n_in["u"], n_in["u"] > 0, None,
                            "members of the run's high_background.json in the pairs' excluded sets, recounted from the npz", job=m["gates"]["exclusion"])
    return out


# ------------------------------------------------------------------------------------------ reported quantities
def r5_reading(d: dict, g_mean: float) -> str:
    if not np.isfinite(g_mean) or not np.isfinite(d["lo"]):
        return "not read: interval undefined"
    if g_mean < NO_TERM:
        return f"no term to remove (G(mean) {g_mean:.4f} < {NO_TERM})"
    line = 0.5 * g_mean
    if d["lo"] > line:
        return "H_value holds, H_set refuted"
    if d["hi"] < line:
        return "H_value refuted"
    return "not separated"


def members_report(pairs: dict, mask_members: set, pl_members: set, n_up: int) -> dict:
    """§3.6: distinct high-background members entering the unexcluded own sets of both sides, their depth profile, their share of the sets' members
    and of each set's summed attribution (A = a ⊙ c at the side's contexts, summed over contexts), and the members in the per-layer 1% set."""
    seen, n_mem, n_all, shares, seen_pl = set(), 0, 0, [], set()
    for p in pairs.values():
        z = p["z"]
        U = {(int(l), int(k)): i for i, (l, k) in enumerate(zip(z["U_layer"], z["U_neuron"]))}
        for s in ("J", "O"):
            S = [(int(l), int(k)) for l, k in zip(z[f"set_{s}_own_u_layer"], z[f"set_{s}_own_u_neuron"])]
            inb = [x in mask_members for x in S]
            seen |= {x for x, f in zip(S, inb) if f}
            seen_pl |= {x for x in S if x in pl_members}
            n_mem += sum(inb)
            n_all += len(S)
            cols = [U[x] for x in S]
            A = (z[f"{s}_U_a"][:, cols].astype(np.float64) * z[f"{s}_U_c"][:, cols].astype(np.float64)).sum(0)
            tot = A.sum()
            shares.append(float(A[np.array(inb, bool)].sum() / tot) if tot != 0 else float("nan"))
    depth = np.bincount([l for l, _ in seen], minlength=n_up).tolist()
    return {"n_distinct": len(seen), "members_share_of_set_members": n_mem / n_all if n_all else float("nan"), "n_set_members": n_all,
            "attribution_share_median": float(np.nanmedian(shares)) if shares else float("nan"),
            "attribution_share_iqr": [float(np.nanpercentile(shares, 25)), float(np.nanpercentile(shares, 75))] if shares else None,
            "depth_profile": depth, "depth_median_layer": float(np.median([l for l, _ in seen])) if seen else float("nan"),
            "n_distinct_in_per_layer_1pct": len(seen_pl), "prediction": PRED["members"]}


def read_model(d: pathlib.Path, mk: str, it: dict, harvest: pathlib.Path, fi: str | None) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    ter = {p["unit"]: p["tercile"] for p in it["planted"]}
    pairs, sets_J = {}, {}
    for p in it["planted"]:
        z = np.load(d / "e1b" / mk / "pairs" / f"{p['unit']}.npz")
        rec = m["pairs"][p["unit"]]["sides"]
        pairs[p["unit"]] = {s: V1.read_side(z, s, rec[s]) for s in ("J", "O")}
        pairs[p["unit"]]["z"] = z
        sets_J[p["unit"]] = [(int(l), int(k)) for l, k in zip(z["set_J_members_layer"], z["set_J_members_neuron"])]
    singles = {}
    for s in it["singles"]:
        z = np.load(d / "e1b" / mk / "singles" / f"{s['pole']}.npz")
        names = [str(x) for x in z["J_arms"]]
        b, A = z["J_a_before"].astype(np.float64), z["J_a_after"].astype(np.float64)
        falls = {n: V1.job_fall(b, A[i]) for i, n in enumerate(names)}
        for n, f in falls.items():
            g = m["singles"][s["pole"]]["falls"][n]
            assert (np.isnan(f["mean"]) and np.isnan(g["mean"])) or abs(f["mean"] - g["mean"]) <= 1e-6, (mk, s["pole"], n, "npz and metrics.json disagree")
        singles[s["pole"]] = {"names": names, "b": b, "A": A, "falls": falls, "layer": s["layer"], "partner": s["partner"]}
    G = model_gates(d, mk, m, pairs, singles, fi)

    I = {(v, e): {u: p["J"]["I"][(v, e)] for u, p in pairs.items()} for v in SV for e in CONS}
    A1 = {f"{v}__{e}": {k: x for k, x in V1.null(I[(v, e)], ter).items() if k != "draws"} for v in SV for e in CONS}
    Gv = {v: {k: x for k, x in V1.G_of(I, ter, v).items() if k != "draws"} for v in SV}
    rules = {}
    for name, v in (("R5", "res_mean"), ("R5z", "zero"), ("R5m", "median")):
        dd = V1.D1_of(I, ter, v)
        rules[name] = {k: x for k, x in dd.items() if k != "draws"}
        rules[name].update({"line": 0.5 * dd.get("G_mean", float("nan")), "no_term_line": NO_TERM, "value_written": v, "reading_if_read": r5_reading(dd, dd.get("G_mean", float("nan")))})
    d1med = V1.D1_of(I, ter, "res_median")
    IO = {(v, e): {u: p["O"]["I"][(v, e)] for u, p in pairs.items()} for v in SV for e in CONS}
    Ib = {(v, e): {u: float(np.mean([p["J"]["I"][(v, e)], p["O"]["I"][(v, e)]])) for u, p in pairs.items()} for v in SV for e in CONS}
    sides = {"O": {f"{v}__{e}": V1.null(IO[(v, e)], ter)["value"] for v in SV for e in CONS}, "both": {f"{v}__{e}": V1.null(Ib[(v, e)], ter)["value"] for v in SV for e in CONS},
             "G_O": {v: V1.G_of(IO, ter, v)["value"] for v in SV}, "D1_O": V1.D1_of(IO, ter, "res_mean")["value"], "D1_both": V1.D1_of(Ib, ter, "res_mean")["value"]}

    # the regime split (amendment 6), classified from the harvest bank's stats
    need = sorted({k for v in sets_J.values() for k in v})
    reg, stats = {}, {}
    for l, k in need:
        if l not in stats:
            z = np.load(harvest / "stats" / f"layer_{l:02d}.npz")
            stats[l] = ({f: z[f] for f in ("hist", "density", "q999", "n_pole_tokens")}, z["hist_edges"])
        reg[(l, k)] = B1.regime_of(stats[l][0], k, stats[l][1])
    groups = {}
    for u in pairs:
        r = {reg[k]["regime"] for k in sets_J[u]}
        g = "none" if not r else ("mixed" if len(r) == 2 else r.pop())
        groups.setdefault(g, []).append(u)
    split = {}
    for g in ("sparse", "dense", "mixed", "none"):
        us = sorted(groups.get(g, []))
        if not us:
            split[g] = {"n_pairs": 0}
            continue
        cu = set(V1.common(*(I[(w, "u")] for w in ("mean", "zero", "median", "res_mean"))))
        Nv = {v: V1.null(I[(v, "u")], ter, [x for x in us if x in cu])["value"] for v in ("mean", "zero", "median", "res_mean")}
        c1 = set(V1.common(I[("mean", "u")], I[("mean", "e")], I[("res_mean", "u")], I[("res_mean", "e")]))
        dd = V1.D1_of(I, ter, "res_mean", [x for x in us if x in c1])
        top = max(Nv, key=lambda v: Nv[v] if np.isfinite(Nv[v]) else -np.inf)
        split[g] = {"n_pairs": len(us), "D1": {k: dd[k] for k in ("value", "lo", "hi", "n")}, "N_u": Nv, "highest_of_four": top, "pairs": us,
                    "reading": ("reported (no rule): D1 " + V1.r1_reading(dd) + f"; {top} highest") if len(us) >= V1.MIN_GROUP and g != "none"
                    else "no reading: fewer than 10 pairs or no member"}
    hbm = {(int(l), int(k)) for l, k, _ in json.loads((d / "high_background.json").read_text())["members"]}
    plm = {(int(l), int(k)) for l, k, _ in json.loads((d / "high_background_per_layer.json").read_text())["members"]}
    members = members_report(pairs, hbm, plm, int(m["background"]["n_up"]))
    members["regime_of_J_members"] = {f"{l},{k}": {x: reg[(l, k)][x] for x in ("density_share", "regime")} for l, k in need}
    sg = {"own_u": float(np.nanmedian([s["falls"]["own_u__mean"]["mean"] for s in singles.values()])),
          "random_u": float(np.nanmedian([s["falls"]["random_u__mean"]["mean"] for s in singles.values()])),
          "other_own_u": float(np.nanmedian([s["falls"]["other_own_u__mean"]["mean"] for s in singles.values()])),
          "per_single": {p: {k: s["falls"][k]["mean"] for k in SINGLE_ARMS} for p, s in singles.items()}}
    purity = {s: float(np.median([m["pairs"][u]["purity"][s] for u in pairs])) for s in ("J", "O")}
    return {"m": m, "gates": G, "rules": rules, "count": {"pairs": len(pairs), "singles": len(singles), "pairs_with_members_J": sum(bool(v) for v in sets_J.values()),
                                                          "regime_groups": {g: len(v) for g, v in groups.items()}},
            "reported": {"A1": A1, "G": Gv, "D1_res_median": {k: d1med[k] for k in ("value", "lo", "hi", "n")}, "sides": sides, "regime_split": split,
                         "members": members, "singles": sg, "purity_median": purity, "null_mean_job": m.get("null_mean"),
                         "high_background": m["high_background"], "adapter": m["adapter"]},
            "prediction": PRED[mk]}


def exit_code(res: dict, fi: str | None) -> tuple[int, str]:
    if fi:
        t = FAILING[fi]
        passed = [mk for mk, r in res.items() if r["gates"][t]["pass"]]
        if passed:
            return 1, f"FAILING_INPUT {fi}: gate {t} passed under its failing input on {passed}: the gate cannot fail"
        return (3 if t in KNOWN_GATES else 4), f"FAILING_INPUT {fi}: gate {t} failed on every model, as it must; rules cancelled"
    bad = {mk: [k for k, g in r["gates"].items() if g["failing_input_failed"] is False] for mk, r in res.items()}
    bad = {mk: v for mk, v in bad.items() if v}
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    kn = {mk: [k for k in KNOWN_GATES if not r["gates"][k]["pass"]] for mk, r in res.items()}
    kn = {mk: v for mk, v in kn.items() if v}
    if kn:
        return 3, f"a known number does not reproduce: {kn}"
    failed = {mk: [k for k, g in r["gates"].items() if not g["pass"]] for mk, r in res.items()}
    failed = {mk: v for mk, v in failed.items() if v}
    if failed:
        return 4, f"gates failed: {failed}; those models' rules cancelled, the others read"
    return 0, "full read"


def fmt(x) -> str:
    return V1.fmt(x)


def grid(v: dict) -> str:
    lines = [f"E1b grid; exit {v['exit']} ({v['exit_reason']}); bootstrap 2,000 draws over pairs, seed 0; verdict_e1b.json at {v['inputs']['git']}.", "",
             "| row | prediction | outcome | reading |", "|---|---|---|---|"]
    for mk, r in v["models"].items():
        R, rp = r["rules"], r["reported"]
        iv = lambda d: f"{fmt(d['value'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"
        lines.append(f"| E1b R5 {NAMES[mk]} | {r['prediction']} | G(mean) {iv(rp['G']['mean'])}; D1 {iv(R['R5'])}, line {fmt(R['R5']['line'])} | {R['R5']['reading']} |")
        lines.append(f"| R5z, R5m {mk} | reported beside R5 | D1z {iv(R['R5z'])}; D1m {iv(R['R5m'])} | {R['R5z']['reading']}; {R['R5m']['reading']} |")
        lines.append(f"| A1 {mk} N(v, u) / N(v, e) | the false-positive line per value | " + "; ".join(
            f"{x} {fmt(rp['A1'][f'{x}__u']['value'])} / {fmt(rp['A1'][f'{x}__e']['value'])} (p95 {fmt(rp['A1'][f'{x}__u']['p95'])} / {fmt(rp['A1'][f'{x}__e']['p95'])})"
            for x in ("mean", "zero", "median", "res_mean")) + " | reported |")
        sp = rp["regime_split"]
        lines.append(f"| regime split {mk} | {PRED['regime']} | " + "; ".join(f"{g} n {s['n_pairs']}" + (f" D1 {fmt(s['D1']['value'])}, {s['highest_of_four']} highest" if s["n_pairs"] else "")
                                                                         for g, s in sp.items()) + " | reported |")
        mm = rp["members"]
        lines.append(f"| high-background members {mk} | {PRED['members']} | {mm['n_distinct']} distinct, {fmt(mm['members_share_of_set_members'])} of set members, "
                     f"median {fmt(mm['attribution_share_median'])} of attribution, median layer {fmt(mm['depth_median_layer'])} | reported |")
        lines.append(f"| instrument gates {mk} | own >= 0.3, random < 0.5 own, cut >= 10 x median in >= half the layers | own {fmt(r['gates']['own_fall']['value'])}, "
                     f"random {fmt(r['gates']['random_matched']['value'])}, high-background share {fmt(r['gates']['high_background']['value'])} | "
                     f"{'pass' if all(g['pass'] for g in r['gates'].values()) else 'CANCELLED'} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e1b_items.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e1b"))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--harvest-root", default=str(HV), help="<root>/<model>/1/out/<model>/stats: the regime split's bank")
    ap.add_argument("--failing-input", default=None, choices=sorted(FAILING))
    a = ap.parse_args()
    run, ip = pathlib.Path(a.run), pathlib.Path(a.items)
    items = json.loads(ip.read_text())
    isha = V1.sha256(ip)
    mks = [x for x in a.models.split(",") if x]
    assert mks and set(mks) <= set(MODELS), mks
    miss = sum((check_complete(run / mk, mk, items["models"][mk], isha) for mk in mks), [])
    if miss:
        stop(miss)
    fi = a.failing_input
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    res = {mk: read_model(run / mk, mk, items["models"][mk], pathlib.Path(a.harvest_root) / mk / "1" / "out" / mk, fi) for mk in mks}
    code, why = exit_code(res, fi)
    for mk, r in res.items():
        cancel = [k for k, g in r["gates"].items() if not g["pass"] or g["failing_input_failed"] is False]
        for name, rule in r["rules"].items():
            rule["reading"] = f"cancelled: gates {cancel}" if (cancel or fi) else rule["reading_if_read"]
        r["cancelled"] = bool(cancel or fi)
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    models = {}
    for mk, r in res.items():
        sp = run / mk / "samples" / f"e1b_{mk}.jsonl"
        one = next((x for x in (json.loads(l) for l in sp.read_text().split("\n") if l) if x["kind"] == "pair"), None) if sp.exists() else None
        models[mk] = {"repo": NAMES[mk], "count": r["count"], "gates": r["gates"], "rules": r["rules"], "reported": r["reported"], "prediction": r["prediction"],
                      "cancelled": r["cancelled"], "sample": None if one is None else {k: one[k] for k in ("pair", "value", "construction", "arm")} | {
                          "context": {k: one["contexts"][0][k] for k in ("prompt", "marked_token", "a_before", "a_after", "fall")}}}
    verdict = {"inputs": {"run": V1.rel(run), "items": V1.rel(ip), "items_sha256": isha, "models": mks, "n_boot": V1.N_BOOT, "seed": V1.SEED, "failing_input": fi,
                          "git": git, "spec": "studies/instruments/SPEC_instruments.md §3.6, §3.4 R5; amendments 6, 7, 20-22"},
               "exit": code, "exit_reason": why, "models": models}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e1b.json").write_text(json.dumps(verdict, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "GRID_e1b.md").write_text(grid(verdict))
    for mk, r in res.items():
        for k, g in r["gates"].items():
            f_ = g["failing_input"]
            fs = "none" if f_["input"] is None else f"{f_['input']}: {fmt(f_['value'])} -> {'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'}"
            print(f"GATE {mk} {k}: {fmt(g['value'])} -> {'pass' if g['pass'] else 'FAIL'} (failing input {fs})")
        for k, rr in r["rules"].items():
            print(f"RULE {mk} {k}: {fmt(rr['value'])} [{fmt(rr['lo'])}, {fmt(rr['hi'])}] line {fmt(rr['line'])} G(mean) {fmt(rr.get('G_mean', float('nan')))} n {rr['n']} -> {rr['reading']}")
        mm = r["reported"]["members"]
        print(f"REPORTED {mk} N(mean, u) {fmt(r['reported']['A1']['mean__u']['value'])} N(mean, e) {fmt(r['reported']['A1']['mean__e']['value'])}; members {mm['n_distinct']} distinct, "
              f"share {fmt(mm['members_share_of_set_members'])}, attribution {fmt(mm['attribution_share_median'])}; regime groups {r['count']['regime_groups']}")
    print(why)
    print(f"VERDICT_E1B exit {code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
