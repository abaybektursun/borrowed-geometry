"""INSTRUMENTS E5 verdict (studies/instruments/SPEC_instruments.md, section "E5: the cause of Olmo-3's generic term"). Offline, on the pipeline's
three step directories; NumPy. verdict_e1 (job_fall, null, interval, gate, fmt, sha256, rel) and verdict_e1b (check_complete, read_model: T4's gates
and A1 table on the o7 bank) are imported unchanged.

    <harvest venv python> studies/instruments/scripts/verdict_e5.py --run <pipeline out dir: t12/, t4/, t5/>
    failing inputs, each must make its target gate fail: --failing-input known_excluded | hold_shifted | nonfinite_inf | room_t1_identity |
        room_t2_identity | samples_missing | t5_abar_half | t4_known_wrong | t4_completeness_wrong_layer | t4_own_other | t4_random_is_own |
        t4_identity_one | t4_resample_2abar | t4_planted_same_layer | t4_samples_missing

Bank. t12/metrics.json (stage e5_t12, status done, the sha256 of --items-e1), every pair's e5/pairs/<unit>.npz with the arms identity, free__<x>,
held__<x>, held1__<x>, marked__<x> (x in own_u, cross_u, own_e, cross_e), heldclean, heldclean1, heldclean_shift (the first pair also heldclean_inf),
J_a_before and J_a_before2; t4/ = E1b's bank for model key o7 (verdict_e1b.check_complete against --items-e5); t5/metrics.json (stage e5_t5, status
done) with t5/o7.npz, g4.npz, q4b.npz. Otherwise exit 5 and nothing is written. Every job fall is recomputed from the npz (mean over contexts with
a_P > 0) and asserted equal to metrics.json within 1e-6.
Quantities (side J, the mean value). Per pair and condition c in free, held (input hold of the lowest ablated layer .. L), held1 (layer L alone),
marked (the marked token only) the job fall of each set. A median over the 56 pairs; its interval: bootstrap over pairs, 2,000 draws, seed 0,
percentiles 2.5 and 97.5. C_T1 = the median cross_u fall under held; C_T2 = under marked. N_T4 = verdict_e1's null of cross/own (unexcluded, mean)
on the o7 bank (terciles weighted equally, pairs resampled within tercile, 2,000 draws, seed 0), the quantity of E1's 0.163 and E1b's 0.004 / 0.003.
Gates, each with its value, its failing input and its identity value; under --failing-input the input replaces the value:
  known_number   the medians of the free cross_u and own_u falls within 0.005 of 0.0741 and 0.02 of 0.4737 (E1's side-J numbers; --known-targets for
                 the dry run). Failing input known_excluded: the excluded construction's medians in place. Exit 3.
  held_identity  max over pairs of |a_P(held clean) - a_P(clean, recorded)| / max |a_P| for heldclean and heldclean1 <= 1e-4. Failing input
                 hold_shifted: heldclean_shift (the clean rms of position t - 1 at t).
  nonfinite      share of held readouts (held, held1, heldclean, heldclean1, heldclean_shift) with a non-finite a_P <= 0.05. Failing input
                 nonfinite_inf: the held clean forward with the clean rms set to inf (the first pair).
  room_T1        the median own_u fall under held >= 0.3 (the instrument still works under the hold). Failing input room_t1_identity: the identity
                 arm in place of own_u.
  room_T2        the median own_u fall under marked >= 0.10 (twice the 0.05 line, so a cross fall at the line is readable; added by the builder).
                 Failing input room_t2_identity: the identity arm in place of own_u.
  samples        t12's samples/e5.jsonl holds 18 T1/T2 lines and min(3, members) T5 lines for Olmo, t5's min(3, members) per model, with
                 contexts. Failing input samples_missing.
  t5_capture     per model the T5 capture's mean equals the banked ā (Olmo: E1's, all neurons; gemma, Qwen: E1b's, at every member) to 1e-5 (1 + |ā|).
                 Failing input t5_abar_half: the first half's mean. Exit 3.
  T4's gates     verdict_e1b.read_model's on the o7 bank (known_activation and completeness: exit 3; capture, coefficient, own_fall, random_matched,
                 identity, resample_known, planted, samples, exclusion), each failing input prefixed t4_. The high-background gate is reported, not
                 read: erratum E1b-f measured it at 0.387 on Olmo, under its 0.5 line, on the one model with the term.
A failed gate cancels the readings that depend on it: T1 on known_number, held_identity, nonfinite, room_T1, samples; T2 on known_number, room_T2,
samples; T4 on T4's gates; T5 on t5_capture.
Readings (three-way). T1: C_T1 >= 0.05 with its interval's lower end above 0.025 -> "cause 1 refuted"; the interval entirely below 0.025 -> "cause 1
holds"; otherwise "not separated". T2: the same lines -> "the other positions are not the channel (refuted)", "the channel is the other positions
(holds)", "not separated". T4: N_T4 >= 0.10 with its interval's lower end above 0.05 -> "the construction is not the difference"; the interval
entirely below 0.03 -> "the construction is the difference"; otherwise "not separated". T5, reported with no rule: per model the median and 90th
percentile over members of the per-member median write; "cause 5 argued against" when gemma's median is at or above Olmo's.
Reported: every set's median fall under every condition with its interval, the paired differences free - held and free - marked (cross_u), the
per-layer non-finite counts, determinism (pass 2's clean a_P against pass 1's), T4's A1 table and members.
Exit: 5 incomplete bank; 1 a failing input that does not fail; 3 a known number that does not reproduce; 4 a cancelled reading; 0 a full read.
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
import verdict_e1 as V1  # noqa: E402  (job_fall, null, interval, gate, fmt, sha256, rel; unchanged)
import verdict_e1b as V1B  # noqa: E402  (check_complete, read_model; unchanged)

N_BOOT, SEED = 2000, 0
SETS = ("own_u", "cross_u", "own_e", "cross_e")
CONDS = ("free", "held", "held1", "marked")
KNOWN = (0.0741, 0.4737)
KNOWN_TOL = (0.005, 0.02)
ID_TOL, NONFINITE_LINE = 1e-4, 0.05
T1_HI, T1_LO = 0.05, 0.025
T4_HI, T4_MID, T4_LO = 0.10, 0.05, 0.03
ROOM_T1, ROOM_T2 = 0.3, 0.10
N_T12_LINES, N_T5_PER_MODEL = 18, 3
T5_MODELS = ("o7", "g4", "q4b")
NAMES = {"o7": "Olmo-3-1025-7B @ stage1-step1413814", "g4": "gemma-3-4b-pt", "q4b": "Qwen3-4B-Base"}
REF = {"E1 (Olmo-3, SPEC4's pairs)": 0.163, "E1b gemma-3-4b-pt": 0.0042, "E1b Qwen3-4B-Base": 0.0033}
HV_O7 = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/o7_t15/1/out/o7_t15")
T12_GATES = ("known_number", "held_identity", "nonfinite", "room_T1", "room_T2", "samples")
DEPENDS = {"T1": ("known_number", "held_identity", "nonfinite", "room_T1", "samples"), "T2": ("known_number", "room_T2", "samples")}
FAILING = {"known_excluded": ("t12", "known_number"), "hold_shifted": ("t12", "held_identity"), "nonfinite_inf": ("t12", "nonfinite"),
           "room_t1_identity": ("t12", "room_T1"), "room_t2_identity": ("t12", "room_T2"), "samples_missing": ("t12", "samples"),
           "t5_abar_half": ("t5", "t5_capture"), **{f"t4_{k}": ("t4", g) for k, g in V1B.FAILING.items() if g != "high_background"}}
KNOWN_GATES = {("t12", "known_number"), ("t4", "known_activation"), ("t4", "completeness"), ("t5", "t5_capture")}
PRED = {"T1": "C_T1 0.02 [0.00, 0.05] (cause 1 holds or not separated)", "own_held": "0.40 [0.30, 0.50]",
        "T2": "C_T2 0.002 [-0.01, 0.02] (the channel is the other positions)", "own_marked": "0.25 [0.15, 0.40]", "T4": "N_T4 0.12 [0.06, 0.20]",
        "T5": "gemma's median member write above Olmo's"}
V1B.PRED["o7"] = PRED["T4"]
V1B.NAMES["o7"] = NAMES["o7"]


def stop(missing: list):
    print("E5_BANK_INCOMPLETE: the E5 bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def want_arms(first: bool) -> set:
    return ({"identity", "heldclean", "heldclean1", "heldclean_shift"} | {f"{c}__{x}" for c in CONDS for x in SETS}
            | ({"heldclean_inf"} if first else set()))


def check_complete(run: pathlib.Path, it1: dict, sha1: str, it5: dict, sha5: str) -> list:
    miss = []
    d = run / "t12"
    p = d / "metrics.json"
    if not p.exists():
        miss.append(f"{p}: no metrics.json")
    else:
        m = json.loads(p.read_text())
        miss += [f"t12 metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "e5_t12"), ("status", "done"), ("items_sha256", sha1)) if m.get(k) != w]
        for i, q in enumerate(it1["planted"]):
            f = d / "e5" / "pairs" / f"{q['unit']}.npz"
            if q["unit"] not in m.get("pairs", {}) or not f.exists():
                miss.append(f"t12 pairs: {q['unit']} (record or npz)")
                continue
            z = np.load(f)
            lack = want_arms(i == 0) - {str(x) for x in z["J_arms"]}
            if lack or "J_a_before2" not in z.files:
                miss.append(f"t12 pairs: {q['unit']} lacks {sorted(lack)[:4]} or J_a_before2")
    miss += V1B.check_complete(run / "t4", "o7", it5["models"]["o7"], sha5)
    p = run / "t5" / "metrics.json"
    if not p.exists():
        miss.append(f"{p}: no metrics.json")
    else:
        m = json.loads(p.read_text())
        miss += [f"t5 metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "e5_t5"), ("status", "done"), ("items_sha256", sha5)) if m.get(k) != w]
        miss += [f"t5: t5/{mk}.npz absent" for mk in T5_MODELS if not (run / "t5" / "t5" / f"{mk}.npz").exists()]
    return miss


# ------------------------------------------------------------------------------------------ statistics
def boot_median(v: dict) -> dict:
    """The median over pairs and its bootstrap interval (pairs resampled, 2,000 draws, seed 0); non-finite pairs left out and counted."""
    x = np.array([v[u] for u in sorted(v)], np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    idx = np.random.default_rng(SEED).integers(0, x.size, (N_BOOT, x.size))
    d = np.median(x[idx], 1)
    return {"value": float(np.median(x)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n": int(x.size), "n_dropped": len(v) - int(x.size)}


def boot_paired(a: dict, b: dict) -> dict:
    """The median over pairs of a - b and its interval, pairs resampled together."""
    us = sorted(u for u in a if np.isfinite(a[u]) and np.isfinite(b.get(u, np.nan)))
    return boot_median({u: a[u] - b[u] for u in us})


def three_way(d: dict, hi: float, mid: float, lo: float, words: tuple) -> str:
    """words: (above, below, between). above: value >= hi and the interval's lower end > mid; below: the interval's upper end < lo."""
    if not np.isfinite(d["lo"]):
        return "not read: interval undefined"
    if d["value"] >= hi and d["lo"] > mid:
        return words[0]
    if d["hi"] < lo:
        return words[1]
    return words[2]


# ------------------------------------------------------------------------------------------ the t12 bank
def read_t12(d: pathlib.Path, it1: dict) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    pairs = {}
    for q in it1["planted"]:
        z = np.load(d / "e5" / "pairs" / f"{q['unit']}.npz")
        names = [str(x) for x in z["J_arms"]]
        b, b2, A = z["J_a_before"].astype(np.float64), z["J_a_before2"].astype(np.float64), z["J_a_after"].astype(np.float64)
        falls = {n: V1.job_fall(b, A[i]) for i, n in enumerate(names)}
        rec = m["pairs"][q["unit"]]["falls"]
        for n, f in falls.items():
            for k in ("mean", "median"):
                assert (np.isnan(f[k]) and np.isnan(rec[n][k])) or abs(f[k] - rec[n][k]) <= 1e-6, (q["unit"], n, k, f[k], rec[n][k], "npz and metrics.json disagree")
        pairs[q["unit"]] = {"names": names, "b": b, "b2": b2, "A": A, "falls": falls, "z": z}
    return {"m": m, "pairs": pairs}


def t12_gates(T: dict, run: pathlib.Path, targets: tuple, fi: str | None) -> tuple[dict, dict]:
    gate = V1.gate
    P = T["pairs"]
    f = {c: {x: {u: p["falls"][f"{c}__{x}"]["mean"] for u, p in P.items()} for x in SETS} for c in CONDS}
    ident = {u: p["falls"]["identity"]["mean"] for u, p in P.items()}
    med = {c: {x: boot_median(f[c][x]) for x in SETS} for c in CONDS}
    out = {}
    kc, ko = med["free"]["cross_u"]["value"], med["free"]["own_u"]["value"]
    ec, eo = med["free"]["cross_e"]["value"], med["free"]["own_e"]["value"]
    ok = lambda c, o: abs(c - targets[0]) <= KNOWN_TOL[0] and abs(o - targets[1]) <= KNOWN_TOL[1]
    vc, vo = (ec, eo) if fi == "known_excluded" else (kc, ko)
    out["known_number"] = gate({"cross_u": vc, "own_u": vo}, ok(vc, vo), "the excluded construction's medians (cross_e, own_e) in place", {"cross_u": ec, "own_u": eo},
                               not ok(ec, eo), None, "none", targets=list(targets), tol=list(KNOWN_TOL), n=len(P))
    rl = lambda p, n: float(np.abs(p["A"][p["names"].index(n)] - p["b2"]).max() / np.abs(p["b2"]).max())
    idv = max(max(rl(p, "heldclean"), rl(p, "heldclean1")) for p in P.values())
    sh = max(rl(p, "heldclean_shift") for p in P.values())
    jm = T["m"]["gates"]["held_identity"]
    assert abs(idv - jm["value"]) <= 1e-12 and abs(sh - jm["failing_input"]["value"]) <= 1e-12, (idv, sh, jm, "the recount differs from the job's")
    v = sh if fi == "hold_shifted" else idv
    out["held_identity"] = gate(v, v <= ID_TOL, "the held scales from the wrong position (shifted by one)", sh, sh > ID_TOL, idv, "the gate is the hold's identity check",
                                tol=ID_TOL, min_shift=min(rl(p, "heldclean_shift") for p in P.values()))
    heldn = [n for n in want_arms(False) if n.startswith(("held__", "held1__", "heldclean"))]
    nf = [bool((~np.isfinite(p["A"][p["names"].index(n)])).any()) for p in P.values() for n in heldn]
    inf = [bool((~np.isfinite(p["A"][p["names"].index("heldclean_inf")])).any()) for p in P.values() if "heldclean_inf" in p["names"]]
    share, fshare = float(np.mean(nf)), float(np.mean(inf)) if inf else float("nan")
    v = fshare if fi == "nonfinite_inf" else share
    out["nonfinite"] = gate(v, v <= NONFINITE_LINE, "the clean rms set to inf (the first pair's held clean forward)", fshare, bool(fshare > NONFINITE_LINE), None, "none",
                            line=NONFINITE_LINE, n_readouts=len(nf), by_layer=T["m"]["gates"]["nonfinite"]["by_layer"])
    idm = boot_median(ident)["value"]
    for name, c, line, fname in (("room_T1", "held", ROOM_T1, "room_t1_identity"), ("room_T2", "marked", ROOM_T2, "room_t2_identity")):
        v = idm if fi == fname else med[c]["own_u"]["value"]
        out[name] = gate(v, v >= line, "the identity arm (nothing written) in place of own_u", idm, not idm >= line, idm, "the identity arm's median fall", line=line)
    n_mem = {mk: int(len(np.load(run / "t5" / "t5" / f"{mk}.npz")["members_layer"])) for mk in T5_MODELS}
    want = N_T12_LINES + sum(min(N_T5_PER_MODEL, n) for n in n_mem.values())
    n_ok = 0
    if fi != "samples_missing":
        for path, tests in ((run / "t12" / "samples" / "e5.jsonl", ("T1", "T2", "T5")), (run / "t5" / "samples" / "e5.jsonl", ("T5",))):
            if path.exists():
                for line in path.read_text().split("\n"):
                    if line:
                        x = json.loads(line)
                        n_ok += bool(x["test"] in tests and x["contexts"] and x["contexts"][0].get("marked_token") is not None
                                     and ("a_after" in x["contexts"][0] or x["test"] == "T5"))
    out["samples"] = gate(n_ok, n_ok >= want, "the samples files absent", 0, True, None, "none", want=want)
    rep = {"medians": med, "identity_median": idm,
           "paired": {"free_minus_held_cross_u": boot_paired(f["free"]["cross_u"], f["held"]["cross_u"]),
                      "free_minus_held1_cross_u": boot_paired(f["free"]["cross_u"], f["held1"]["cross_u"]),
                      "free_minus_marked_cross_u": boot_paired(f["free"]["cross_u"], f["marked"]["cross_u"])},
           "determinism": T["m"]["gates"]["determinism"]["value"], "free_identity": T["m"]["gates"]["free_identity"]["value"],
           "per_pair": {u: {f"{c}__{x}": f[c][x][u] for c in CONDS for x in SETS} for u in P}}
    return out, rep


# ------------------------------------------------------------------------------------------ the t5 bank
def read_t5(run: pathlib.Path, t12m: dict, fi: str | None) -> tuple[dict, dict]:
    m = json.loads((run / "t5" / "metrics.json").read_text())
    rep, chk = {}, {}
    for mk in T5_MODELS:
        z = np.load(run / "t5" / "t5" / f"{mk}.npz")
        per = np.median(z["write"].astype(np.float64), 0) if z["write"].shape[1] else np.zeros(0)
        s = {"median": float(np.median(per)) if per.size else float("nan"), "p90": float(np.percentile(per, 90)) if per.size else float("nan"), "n_members": int(per.size)}
        js = m["models"][mk]["summary"]
        assert s["n_members"] == js["n_members"] and (not per.size or abs(s["median"] - js["median"]) <= 1e-5 * abs(js["median"]) + 1e-12), (mk, s, js, "npz and metrics.json disagree")
        rep[mk] = {**s, "per_member": per.tolist(), "members": np.stack([z["members_layer"], z["members_neuron"]], 1).tolist(),
                   "dnorm_median": float(np.median(z["dnorm"])), "abar_abs_median": float(np.median(np.abs(z["abar"]))), "name": NAMES[mk]}
        chk[mk] = t12m["gates"]["t5_capture"] if mk == "o7" else m["models"][mk]["check"]
    val = {mk: c["max_abs"] for mk, c in chk.items()}
    half = {mk: c["failing_input"]["max_abs"] for mk, c in chk.items()}
    half_fails = all(c["failing_input_failed"] for c in chk.values())       # the first half's mean misses the rule on every model
    use_half = fi == "t5_abar_half"
    g = V1.gate(half if use_half else val, (not half_fails) if use_half else all(c["pass"] for c in chk.values()), "the mean over the first half of the positions",
                half, half_fails, None, "none", tol=1e-5, per_model=chk)
    return {"t5_capture": g}, rep


# ------------------------------------------------------------------------------------------ the verdict
def exit_code(G: dict, fi: str | None) -> tuple[int, str]:
    if fi:
        grp, t = FAILING[fi]
        if G[grp][t]["pass"]:
            return 1, f"FAILING_INPUT {fi}: gate {grp}.{t} passed under its failing input: the gate cannot fail"
        return (3 if (grp, t) in KNOWN_GATES else 4), f"FAILING_INPUT {fi}: gate {grp}.{t} failed, as it must; readings cancelled"
    bad = [f"{grp}.{k}" for grp, gs in G.items() for k, g in gs.items() if g["failing_input_failed"] is False]
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    kn = [f"{grp}.{k}" for grp, k in sorted(KNOWN_GATES) if not G[grp][k]["pass"]]
    if kn:
        return 3, f"a known number does not reproduce: {kn}"
    failed = [f"{grp}.{k}" for grp, gs in G.items() for k, g in gs.items() if not g["pass"]]
    if failed:
        return 4, f"gates failed: {failed}; the readings that depend on them cancelled, the others read"
    return 0, "full read"


def fmt(x) -> str:
    return V1.fmt(x)


def iv(d: dict) -> str:
    return f"{fmt(d['value'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"


def grid(v: dict) -> str:
    R, rp = v["readings"], v["reported"]
    md = rp["t12"]["medians"]
    t5 = rp["t5"]
    rows = [("T1 C_T1 (cross_u fall, input hold)", PRED["T1"], iv(R["T1"]["C"]), R["T1"]["reading"]),
            ("T1 own_u fall, input hold", PRED["own_held"], iv(md["held"]["own_u"]), "gate room_T1 (>= 0.3)"),
            ("T1 target layer only: cross_u, own_u", "reported", f"{iv(md['held1']['cross_u'])}; {iv(md['held1']['own_u'])}", "reported"),
            ("T2 C_T2 (cross_u fall, marked token only)", PRED["T2"], iv(R["T2"]["C"]), R["T2"]["reading"]),
            ("T2 own_u fall, marked token only", PRED["own_marked"], iv(md["marked"]["own_u"]), "gate room_T2 (>= 0.10)"),
            ("free cross_u, own_u (E1's known 0.0741, 0.4737)", "known", f"{iv(md['free']['cross_u'])}; {iv(md['free']['own_u'])}", "gate known_number"),
            ("T4 N_T4 (E1b's rule on Olmo-3)", PRED["T4"], iv(R["T4"]["N"]), R["T4"]["reading"]),
            ("T5 member write, median / p90", PRED["T5"], "; ".join(f"{mk} {fmt(t5[mk]['median'])} / {fmt(t5[mk]['p90'])} (n {t5[mk]['n_members']})" for mk in T5_MODELS),
             R["T5"]["reading"])]
    lines = [f"E5 grid; exit {v['exit']} ({v['exit_reason']}); bootstrap 2,000 draws over pairs, seed 0; verdict_e5.json at {v['inputs']['git']}.", "",
             "| row | prediction | outcome | reading |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items-e1", default=str(REPO / "studies/instruments/inputs/e1_items.json"))
    ap.add_argument("--items-e5", default=str(REPO / "studies/instruments/inputs/e5_items.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e5"))
    ap.add_argument("--harvest-o7", default=str(HV_O7), help="the o7_t15 harvest bank (stats/ for T4's regime split)")
    ap.add_argument("--known-targets", default=",".join(map(str, KNOWN)), help="cross_u, own_u; the dry run passes its recount")
    ap.add_argument("--failing-input", default=None, choices=sorted(FAILING))
    a = ap.parse_args()
    run, p1, p5 = pathlib.Path(a.run), pathlib.Path(a.items_e1), pathlib.Path(a.items_e5)
    it1, it5 = json.loads(p1.read_text()), json.loads(p5.read_text())
    sha1, sha5 = V1.sha256(p1), V1.sha256(p5)
    miss = check_complete(run, it1, sha1, it5, sha5)
    if miss:
        stop(miss)
    fi = a.failing_input
    targets = tuple(float(x) for x in a.known_targets.split(","))
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    T = read_t12(run / "t12", it1)
    g12, rep12 = t12_gates(T, run, targets, fi)
    fi4 = fi[3:] if fi and fi.startswith("t4_") else None
    r4 = V1B.read_model(run / "t4", "o7", it5["models"]["o7"], pathlib.Path(a.harvest_o7), fi4)
    hb = r4["gates"].pop("high_background")
    g5, rep5 = read_t5(run, T["m"], fi)
    G = {"t12": g12, "t4": r4["gates"], "t5": g5}
    code, why = exit_code(G, fi)
    bad = lambda grp, ks: [k for k in ks if not G[grp][k]["pass"] or G[grp][k]["failing_input_failed"] is False]
    readings = {}
    md = rep12["medians"]
    for t, c, words in (("T1", "held", ("cause 1 refuted", "cause 1 holds", "not separated")),
                        ("T2", "marked", ("the other positions are not the channel (refuted)", "the channel is the other positions (holds)", "not separated"))):
        d = md[c]["cross_u"]
        cancel = bad("t12", DEPENDS[t])
        readings[t] = {"C": d, "lines": [T1_HI, T1_LO], "reading_if_read": three_way(d, T1_HI, T1_LO, T1_LO, words), "cancelled_by": cancel}
    N = {k: r4["reported"]["A1"]["mean__u"][k] for k in ("value", "lo", "hi", "n")}
    readings["T4"] = {"N": N, "lines": [T4_HI, T4_MID, T4_LO], "cancelled_by": bad("t4", list(G["t4"])),
                      "reading_if_read": three_way(N, T4_HI, T4_MID, T4_LO, ("the construction is not the difference", "the construction is the difference", "not separated"))}
    readings["T5"] = {"cancelled_by": bad("t5", ["t5_capture"]), "reading_if_read": "reported, no rule: cause 5 " + (
        "argued against (gemma's median member write is at or above Olmo's)" if rep5["g4"]["median"] >= rep5["o7"]["median"] else
        "not argued against (gemma's median member write is below Olmo's)")}
    for r in readings.values():
        r["reading"] = f"cancelled: gates {r['cancelled_by']}" if (r["cancelled_by"] or fi) else r["reading_if_read"]
    t4_rep = {"A1": r4["reported"]["A1"], "members": r4["reported"]["members"], "singles": r4["reported"]["singles"], "high_background_gate": hb,
              "cross_u_fall_median": float(np.median([v["sides"]["J"]["falls"]["cross_u__mean"]["mean"] for v in r4["m"]["pairs"].values()])),
              "own_u_fall_median": float(np.median([v["sides"]["J"]["falls"]["own_u__mean"]["mean"] for v in r4["m"]["pairs"].values()])),
              "null_mean_job": r4["reported"]["null_mean_job"], "references": REF}
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    one = next((json.loads(l) for l in (run / "t12" / "samples" / "e5.jsonl").read_text().split("\n") if l and json.loads(l)["test"] == "T1"), None) \
        if (run / "t12" / "samples" / "e5.jsonl").exists() else None
    verdict = {"inputs": {"run": V1.rel(run), "items_e1": V1.rel(p1), "items_e1_sha256": sha1, "items_e5": V1.rel(p5), "items_e5_sha256": sha5, "n_boot": N_BOOT,
                          "seed": SEED, "failing_input": fi, "known_targets": list(targets), "git": git,
                          "spec": "studies/instruments/SPEC_instruments.md, section E5"},
               "exit": code, "exit_reason": why, "gates": G, "readings": readings, "predictions": PRED,
               "reported": {"t12": {k: v for k, v in rep12.items() if k != "per_pair"}, "t12_per_pair": rep12["per_pair"], "t4": t4_rep, "t5": rep5},
               "sample": None if one is None else {k: one[k] for k in ("pair", "condition", "set", "job_fall", "job_fall_free")} | {
                   "context": {k: one["contexts"][0][k] for k in ("prompt", "marked_token", "a_before", "a_after", "a_after_free")}}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e5.json").write_text(json.dumps(verdict, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "GRID_e5.md").write_text(grid(verdict))
    for grp, gs in G.items():
        for k, g in gs.items():
            f_ = g["failing_input"]
            fs = "none" if f_["input"] is None else f"{f_['input']}: {fmt(f_['value'])} -> {'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'}"
            print(f"GATE {grp} {k}: {fmt(g['value'])} -> {'pass' if g['pass'] else 'FAIL'} (failing input {fs})")
    print(f"REPORTED t4 high_background (not read, erratum E1b-f): {fmt(hb['value'])} line {hb['line']}")
    for t in ("T1", "T2"):
        print(f"RULE {t}: C {iv(readings[t]['C'])} n {readings[t]['C']['n']} lines 0.05 / 0.025 -> {readings[t]['reading']}")
    print(f"RULE T4: N_T4 {iv(readings['T4']['N'])} n {readings['T4']['N']['n']} lines 0.10 / 0.05 / 0.03 -> {readings['T4']['reading']}")
    print("REPORTED T5: " + "; ".join(f"{mk} median {fmt(rep5[mk]['median'])} p90 {fmt(rep5[mk]['p90'])} n {rep5[mk]['n_members']}" for mk in T5_MODELS)
          + f" -> {readings['T5']['reading']}")
    print(f"REPORTED own_u: held {iv(md['held']['own_u'])}, held1 {iv(md['held1']['own_u'])}, marked {iv(md['marked']['own_u'])}; free cross_u "
          f"{iv(md['free']['cross_u'])}, own_u {iv(md['free']['own_u'])}; free - held cross_u {iv(rep12['paired']['free_minus_held_cross_u'])}")
    print(why)
    print(f"VERDICT_E5 exit {code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
