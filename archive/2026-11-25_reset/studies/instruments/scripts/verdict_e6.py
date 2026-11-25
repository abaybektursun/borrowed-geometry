"""INSTRUMENTS E6 verdict (studies/instruments/SPEC_instruments.md, section "E6: what E5 left open"). Offline; NumPy. verdict_e1 (gate, fmt, sha256,
rel, job_fall, boot_cases), verdict_e1b (check_complete, read_model: E1b's gates and A1 table, FAILING, layer_cut_ratio) and verdict_e5 (three_way)
are imported unchanged; part a runs e6a_writes.py, unchanged, under uv (numpy and matplotlib) and passes its exit code through.

    <harvest venv python> studies/instruments/scripts/verdict_e6.py --part a [--banks <results dir>]
    <harvest venv python> studies/instruments/scripts/verdict_e6.py --part b --run <E6b pipeline out dir: harvest/, items/, e1b/>
    <harvest venv python> studies/instruments/scripts/verdict_e6.py --part c --run <E6c step dir: metrics.json, e6c/cases/, samples/>
    failing inputs, each must make its target gate fail: part a: recompute_next_layer | positive_control_halved; part b: harvest_g0_act |
        t5_abar_half | e1b_known_wrong | e1b_completeness_wrong_layer | e1b_own_other | e1b_random_is_own | e1b_identity_one | e1b_resample_2abar |
        e1b_planted_same_layer | e1b_samples_missing; part c: known_rotated | identity_one | marked_free | room_identity | exclusion_unexcluded |
        samples_missing

Part b (OLMo-2). Bank: harvest/ (manifest.json, metrics.json complete, controls.json, stats/), items/e6b_items.json, e1b/ = E1b's bank for model key
o2 (verdict_e1b.check_complete against the items file's sha256), e1b/t5/o2.npz and e1b/t5/metrics.json (status done); Olmo-3's values.npz from E5's T4
(E1b's job on Olmo-3 at the same 200 positions) for the |ā| profile. Otherwise exit 5 and nothing is written.
  Gates: harvest G0 (the harvest's recomputed a = the model's down_proj input to 1e-2 per layer; failing input harvest_g0_act: the swapped
  activation's ratios; exit 3); E1b's (known_activation, completeness: exit 3; capture, coefficient, own_fall >= 0.3, random_matched < half of own,
  identity, resample_known, planted (amendment 20), samples, exclusion), each failing input prefixed e1b_; high_background is reported, not read
  (amendment 43, erratum E1b-f); t5_capture (the T5 capture's mean equals E1b's ā at every member to 1e-5 (1 + |ā|); failing input t5_abar_half; exit 3).
  Reading: N_O2 = verdict_e1's null of cross/own on side J (unexcluded, mean value; terciles weighted equally, pairs resampled within tercile,
  2,000 draws, seed 0), the quantity of E1's 0.163, E1b's 0.004 and 0.003 and E5's N_T4 0.128. N_O2 >= 0.10 with its interval's lower end above 0.05
  -> "the term is in OLMo-2 too"; the interval's upper end below 0.03 -> "the term is specific to Olmo-3's run or checkpoint"; otherwise "not
  separated". Cancelled by a failed harvest or E1b gate. Reported: N_O2 excluded and under zero (A1), T5's member write on OLMo-2 (E5's statistic and
  ||write|| / ||h|| = it over sqrt(hidden)) beside E5's three models, the per-layer |ā| profile (median |ā|, the top-1% cut, their ratio) of OLMo-2
  and Olmo-3, the references (E1, E1b, E5's N_T4 from their verdict files).
Part c (the marked-token instrument). Bank: metrics.json (stage e6c, status done, the sha256 of --items), every case's e6c/cases/<pole>__c<c>.npz
  with identity and <set>__<value> (set in own, cross, random x u, e; value mean, zero), the three known cases also free__<set>__mean and
  identity_fail. Every job fall is recomputed from the npz and asserted equal to metrics.json within 1e-6. Otherwise exit 5.
  I = fall(cross) / fall(own) per case; live = SPEC4's cancel rule (own >= 2 |random| and at least 3 contexts with a_P > 0) under that (value,
  construction); medians over live cases; bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0 (verdict_e1.boot_cases).
  Gates: known_number (E1's banked I_e(mean) over its live cases within 0.02 of 0.2944, from --e1-metrics; and each known case's free I_e(mean)
  re-read here within 0.02 of E1's banked value for that case; failing input known_rotated: the banked values rotated by one case; exit 3);
  identity (max |a_P after - before| / max |a_P before| on the identity arm <= 1e-6; failing input identity_one: the identity_fail arms); marked_write
  (the job's probe: no entry changed away from the marked position and some changed there; failing input marked_free: the free write's probe);
  room (the median own_e fall under the marked write, mean value, >= 0.10; failing input room_identity: the identity arm); exclusion (no member of
  high_background.json in an excluded set, recounted from the npz; failing input exclusion_unexcluded: the unexcluded sets); samples (6 lines with
  contexts; failing input samples_missing). A failed gate cancels the readings.
  Readings (excluded construction, mean value), lines from results/e5/marked_null_lines.json (E5's T2 bank): I_marked's interval's lower end above
  the marked null's 95th percentile (0.098) -> "the reuse result survives the marked-token instrument"; else the point under 0.03 -> "the reuse was
  the other-positions channel"; else the interval entirely below 0.098 and above the null's median (0.004) -> "it does not separate from the null
  under this instrument"; otherwise "not separated (no registered reading)". Reported with the same rule: zero (excluded), and unexcluded (mean)
  against the unexcluded null's 95th percentile (0.146) and median (0.014); the paired I_marked - I_free over cases live under both (E1's free
  I from --e1-metrics; the difference of the two medians, and the median of per-case differences); the own_e fall under the marked write.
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
import e6a_writes as E6A  # noqa: E402  (run; unchanged)
import verdict_e1 as V1  # noqa: E402  (gate, fmt, sha256, rel, job_fall, boot_cases; unchanged)
import verdict_e1b as V1B  # noqa: E402  (check_complete, read_model, FAILING, layer_cut_ratio; unchanged)
import verdict_e5 as V5  # noqa: E402  (three_way; unchanged)

RES = REPO / "studies/instruments/results"
N_BOOT, SEED = 2000, 0
# ------------------------------------------------------------------ part b
MK, REPO_O2 = "o2", "allenai/OLMo-2-1124-7B"
B_HI, B_MID, B_LO = 0.10, 0.05, 0.03
B_WORDS = ("the term is in OLMo-2 too (the OLMo lineage, architecture or shared recipe, carries it; the Olmo-3-specific-run explanation is refuted)",
           "the term is specific to Olmo-3's run or checkpoint", "not separated")
B_PRED = "N_O2 0.10 [0.04, 0.18], not separated or the lineage"
O3_VALUES = RES / "e5/1/t4/values.npz"
REFS = {"E1 Olmo-3 (SPEC4's pairs)": (RES / "e1/verdict_e1.json", ("reported", "A1", "mean__u")),
        "E1b gemma-3-4b-pt": (RES / "e1b/verdict_e1b.json", ("models", "g4", "reported", "A1", "mean__u")),
        "E1b Qwen3-4B-Base": (RES / "e1b/verdict_e1b.json", ("models", "q4b", "reported", "A1", "mean__u")),
        "E5 T4 Olmo-3 (E1b's rule)": (RES / "e5/verdict_e5.json", ("readings", "T4", "N"))}
E5_T5 = RES / "e5/1/t5/metrics.json"
FAILING_B = {"harvest_g0_act": ("harvest", "G0"), "t5_abar_half": ("t5", "t5_capture"),
             **{f"e1b_{k}": ("e1b", g) for k, g in V1B.FAILING.items() if g != "high_background"}}
KNOWN_B = {("harvest", "G0"), ("e1b", "known_activation"), ("e1b", "completeness"), ("t5", "t5_capture")}
# ------------------------------------------------------------------ part c
VALUES, CONS = ("mean", "zero"), ("u", "e")
CASE_SETS = tuple(f"{x}_{e}" for e in CONS for x in ("own", "cross", "random"))
KNOWN_I, KNOWN_TOL = 0.2944, 0.02
CHANNEL = 0.03
ROOM_LINE, ID_TOL = 0.10, 1e-6
N_SAMPLE_LINES = 6
NULL = RES / "e5/marked_null_lines.json"
E1_METRICS = RES / "e1/1/t15/metrics.json"
C_PRED = {"I_marked": "0.22 [0.12, 0.32], above 0.098 (survives)", "own": "0.30 [0.20, 0.40]", "diff": "-0.07 [-0.15, 0.02]"}
FAILING_C = {"known_rotated": "known_number", "identity_one": "identity", "marked_free": "marked_write", "room_identity": "room",
             "exclusion_unexcluded": "exclusion", "samples_missing": "samples"}


def stop(tag: str, missing: list):
    print(f"{tag}: the bank lacks what the spec names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def exit_code(G: dict, fi: str | None, failing: dict, known: set) -> tuple[int, str]:
    if fi:
        grp, t = failing[fi]
        if G[grp][t]["pass"]:
            return 1, f"FAILING_INPUT {fi}: gate {grp}.{t} passed under its failing input: the gate cannot fail"
        return (3 if (grp, t) in known else 4), f"FAILING_INPUT {fi}: gate {grp}.{t} failed, as it must; readings cancelled"
    bad = [f"{grp}.{k}" for grp, gs in G.items() for k, g in gs.items() if g["failing_input_failed"] is False]
    if bad:
        return 1, f"a failing input did not fail: {bad}"
    kn = [f"{grp}.{k}" for grp, k in sorted(known) if not G[grp][k]["pass"]]
    if kn:
        return 3, f"a known number does not reproduce: {kn}"
    failed = [f"{grp}.{k}" for grp, gs in G.items() for k, g in gs.items() if not g["pass"]]
    if failed:
        return 4, f"gates failed: {failed}; readings cancelled"
    return 0, "full read"


def bad_gates(G: dict) -> list:
    return [f"{grp}.{k}" for grp, gs in G.items() for k, g in gs.items() if not g["pass"] or g["failing_input_failed"] is False]


def iv(d: dict) -> str:
    return f"{V1.fmt(d['value'])} [{V1.fmt(d['lo'])}, {V1.fmt(d['hi'])}]"


def dump(out: pathlib.Path, name: str, obj: dict):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def git() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def print_gates(G: dict):
    for grp, gs in G.items():
        for k, g in gs.items():
            f_ = g["failing_input"]
            fs = "none" if f_["input"] is None else f"{f_['input']}: {V1.fmt(f_['value'])} -> {'fails' if g['failing_input_failed'] else 'DOES NOT FAIL'}"
            print(f"GATE {grp} {k}: {V1.fmt(g['value'])} -> {'pass' if g['pass'] else 'FAIL'} (failing input {fs})")


# ================================================================== part b: OLMo-2
def check_b(run: pathlib.Path, o3_values: pathlib.Path) -> tuple[list, dict | None, str | None]:
    miss = []
    h = run / "harvest"
    for x in ("manifest.json", "metrics.json", "controls.json", "stats"):
        if not (h / x).exists():
            miss.append(f"harvest/{x}")
    if (h / "metrics.json").exists():
        hm = json.loads((h / "metrics.json").read_text())
        if not (hm.get("complete") and hm.get("n_tokens_scored") == hm.get("n_tokens_target")):
            miss.append("harvest/metrics.json: not complete")
    ip = run / "items" / "e6b_items.json"
    if not ip.exists():
        return miss + [str(ip)], None, None
    rec, isha = json.loads(ip.read_text())["models"][MK], V1.sha256(ip)
    miss += V1B.check_complete(run / "e1b", MK, rec, isha)
    t5 = run / "e1b" / "t5"
    if not (t5 / f"{MK}.npz").exists() or not (t5 / "metrics.json").exists() or json.loads((t5 / "metrics.json").read_text()).get("status") != "done":
        miss.append("e1b/t5: o2.npz or metrics.json (status done)")
    if not o3_values.exists():
        miss.append(f"Olmo-3's values.npz (E5's T4): {o3_values}")
    return miss, rec, isha


def harvest_gate(h: pathlib.Path, fi: str | None) -> dict:
    g0 = json.loads((h / "controls.json").read_text())["G0"]
    v, vf = max(g0["ratio"]), max(g0["failing_input"]["ratio"])
    use = fi == "harvest_g0_act"
    return {"G0": V1.gate(vf if use else v, g0["failing_input"]["pass"] if use else g0["pass"],
                          f"the activation swapped to {g0['failing_input']['act']}", vf, not g0["failing_input"]["pass"], None, "none", tol=g0["tol"],
                          failing_input_2=g0["failing_input_2"]["ratio"], rule="max over layers of |act(g) u - a_model| / max |a_model| on the first batch <= 1e-2")}


def t5_gate(t5: pathlib.Path, fi: str | None) -> tuple[dict, dict]:
    m = json.loads((t5 / "metrics.json").read_text())
    c = m["gates"][f"t5_capture_{MK}"]
    z = np.load(t5 / f"{MK}.npz")
    rc = float(np.abs(z["abar"].astype(np.float64) - z["abar_capture"]).max()) if z["abar"].size else 0.0
    assert abs(rc - c["max_abs"]) <= 1e-12, (rc, c["max_abs"], "the npz and metrics.json disagree")
    use = fi == "t5_abar_half"
    g = V1.gate(c["failing_input"]["max_abs"] if use else c["max_abs"], (not c["failing_input_failed"]) if use else c["pass"],
                c["failing_input"]["input"], c["failing_input"]["max_abs"], c["failing_input_failed"], None, "none", tol=c["tol"], n_entries=c["n_entries"])
    per = np.median(z["write"].astype(np.float64), 0)
    d = m["models"][MK]["hidden"]
    rep = {"n_members": int(per.size), "median": float(np.median(per)), "p90": float(np.percentile(per, 90)), "median_over_sqrt_d": float(np.median(per) / np.sqrt(d)),
           "p90_over_sqrt_d": float(np.percentile(per, 90) / np.sqrt(d)), "hidden": d, "per_member": per.tolist(),
           "members": np.stack([z["members_layer"], z["members_neuron"]], 1).tolist()}
    return {"t5_capture": g}, rep


def profile(abar: np.ndarray) -> dict:
    x = np.abs(np.asarray(abar, np.float64))
    r = V1B.layer_cut_ratio(x)
    med = np.median(x, 1)
    return {"median_abs": med.tolist(), "top1pct_cut": (r * med).tolist(), "cut_over_median": r.tolist(), "max_abs": x.max(1).tolist(), "n_layers": int(x.shape[0])}


def get(path: pathlib.Path, keys: tuple) -> dict:
    v = json.loads(path.read_text())
    for k in keys:
        v = v[k]
    return {k: v[k] for k in ("value", "lo", "hi")}


def part_b(a) -> int:
    run, o3 = pathlib.Path(a.run), pathlib.Path(a.olmo3_values)
    miss, rec, isha = check_b(run, o3)
    if miss:
        stop("E6B_BANK_INCOMPLETE", miss)
    fi = a.failing_input
    assert fi is None or fi in FAILING_B, (fi, "not a part b failing input")
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    V1B.PRED[MK], V1B.NAMES[MK] = B_PRED, REPO_O2
    r = V1B.read_model(run / "e1b", MK, rec, run / "harvest", fi[4:] if fi and fi.startswith("e1b_") else None)
    hb = r["gates"].pop("high_background")
    gt, t5 = t5_gate(run / "e1b" / "t5", fi)
    G = {"harvest": harvest_gate(run / "harvest", fi), "e1b": r["gates"], "t5": gt}
    code, why = exit_code(G, fi, FAILING_B, KNOWN_B)
    N = {k: r["reported"]["A1"]["mean__u"][k] for k in ("value", "lo", "hi", "n")}
    cancel = [x for x in bad_gates(G) if not x.startswith("t5.")]
    rd = V5.three_way(N, B_HI, B_MID, B_LO, B_WORDS)
    e5 = json.loads(E5_T5.read_text())
    hid = E6A.hidden_sizes()
    t5_ref = {mk: {"median": e5["models"][mk]["summary"]["median"], "p90": e5["models"][mk]["summary"]["p90"], "n_members": e5["models"][mk]["summary"]["n_members"],
                   "median_over_sqrt_d": e5["models"][mk]["summary"]["median"] / np.sqrt(hid[mk])} for mk in ("o7", "g4", "q4b")}
    v = {"inputs": {"run": V1.rel(run), "items_sha256": isha, "olmo3_values": V1.rel(o3), "n_boot": N_BOOT, "seed": SEED, "failing_input": fi, "git": git(),
                    "spec": "studies/instruments/SPEC_instruments.md, section E6, part E6b"},
         "exit": code, "exit_reason": why, "gates": G,
         "reading": {"N_O2": N, "lines": [B_HI, B_MID, B_LO], "reading_if_read": rd, "cancelled_by": cancel,
                     "reading": f"cancelled: gates {cancel}" if (cancel or fi) else rd, "prediction": B_PRED},
         "reported": {"A1": r["reported"]["A1"], "G": r["reported"]["G"], "high_background_gate": hb, "singles": r["reported"]["singles"],
                      "members": r["reported"]["members"], "null_mean_job": r["reported"]["null_mean_job"], "t5_o2": t5, "t5_e5": t5_ref,
                      "abar_profile": {"o2": profile(np.load(run / "e1b" / "values.npz")["abar"]), "o7_e5_t4": profile(np.load(o3)["abar"])},
                      "references": {k: get(p, ks) for k, (p, ks) in REFS.items()}, "rules_R5": r["rules"]}}
    dump(out, "verdict_e6b.json", v)
    print_gates(G)
    print(f"REPORTED e1b high_background (not read, amendment 43): {V1.fmt(hb['value'])} line {hb['line']}")
    print(f"RULE E6b N_O2 (unexcluded, mean): {iv(N)} n {N['n']} lines 0.10 / 0.05 / 0.03 -> {v['reading']['reading']}")
    A1 = r["reported"]["A1"]
    print(f"REPORTED N_O2 excluded {iv(A1['mean__e'])}; zero unexcluded {iv(A1['zero__u'])}, excluded {iv(A1['zero__e'])}")
    print(f"REPORTED T5 OLMo-2: median {V1.fmt(t5['median'])} p90 {V1.fmt(t5['p90'])} n {t5['n_members']}; ||write|| / ||h|| median {t5['median_over_sqrt_d']:.5f}; "
          + "; ".join(f"{mk} {V1.fmt(x['median'])} ({x['median_over_sqrt_d']:.5f})" for mk, x in t5_ref.items()))
    print(why)
    print(f"VERDICT_E6B exit {code}")
    return code


# ================================================================== part c: the marked-token instrument
def case_key(j: dict) -> str:
    return f"{j['pole']}__c{j['c']}"


def want_arms(known: bool) -> set:
    return {"identity"} | {f"{x}__{v}" for x in CASE_SETS for v in VALUES} | ({f"free__{x}__mean" for x in CASE_SETS} | {"identity_fail"} if known else set())


def check_c(run: pathlib.Path, items: dict, isha: str) -> list:
    p = run / "metrics.json"
    if not p.exists():
        return [f"{p}: no metrics.json"]
    m = json.loads(p.read_text())
    miss = [f"metrics.json: {k} is {m.get(k)!r}, not {w!r}" for k, w in (("stage", "e6c"), ("status", "done"), ("items_sha256", isha)) if m.get(k) != w]
    C = items["primary"]
    kj = [C[i]["job"] for i in (0, len(C) // 3, 2 * len(C) // 3)]
    if m.get("known_jobs") != kj:
        miss.append(f"metrics.json known_jobs {m.get('known_jobs')} are not the items' positions 0, n // 3, 2n // 3 {kj}")
    for j in C:
        f = run / "e6c" / "cases" / f"{case_key(j)}.npz"
        if j["job"] not in m.get("cases", {}) or not f.exists():
            miss.append(f"cases: {j['job']} (record or npz)")
            continue
        lack = want_arms(j["job"] in kj) - {str(x) for x in np.load(f)["J_arms"]}
        if lack:
            miss.append(f"cases: {j['job']} lacks {sorted(lack)[:4]}")
    if not (run / "high_background.json").exists():
        miss.append("high_background.json")
    return miss


def read_c(run: pathlib.Path, items: dict, m: dict) -> list:
    rows = []
    for j in items["primary"]:
        z = np.load(run / "e6c" / "cases" / f"{case_key(j)}.npz")
        names = [str(x) for x in z["J_arms"]]
        b, A = z["J_a_before"].astype(np.float64), z["J_a_after"].astype(np.float64)
        falls = {n: V1.job_fall(b, A[i]) for i, n in enumerate(names)}
        for n, f in falls.items():
            g = m["cases"][j["job"]]["falls"][n]
            assert (np.isnan(f["mean"]) and np.isnan(g["mean"])) or abs(f["mean"] - g["mean"]) <= 1e-6, (j["job"], n, f["mean"], g["mean"], "npz and metrics.json disagree")
        fm = lambda n: falls[n]["mean"]
        I = {(v, e): V1.ratio(fm(f"cross_{e}__{v}"), fm(f"own_{e}__{v}")) for v in VALUES for e in CONS}
        live = {(v, e): bool(np.isfinite(fm(f"own_{e}__{v}")) and fm(f"own_{e}__{v}") >= 2 * abs(fm(f"random_{e}__{v}")) and falls[f"own_{e}__{v}"]["n_pos"] >= 3)
                for v in VALUES for e in CONS}
        r = {"job": j["job"], "neuron": j["pole"][:-1], "layer": j["layer"], "names": names, "b": b, "A": A, "falls": falls, "I": I, "live": live, "z": z}
        if "free__own_e__mean" in names:
            r["I_free"] = V1.ratio(fm("free__cross_e__mean"), fm("free__own_e__mean"))
        rows.append(r)
    return rows


def gates_c(run: pathlib.Path, m: dict, rows: list, e1: dict, anchor_target: float, fi: str | None) -> dict:
    gate, out = V1.gate, {}
    ec = e1["cases"]
    live1 = [v["sides"]["J"]["I"]["mean__e"] for v in ec.values() if not v["cancel"]["mean__e"]["cancelled"]]
    anchor = float(np.median(live1))
    kr = [r for r in rows if "I_free" in r]
    banked = {r["job"]: ec[r["job"]]["sides"]["J"]["I"]["mean__e"] for r in kr}
    ks = list(banked)
    rot = {k: banked[ks[(i + 1) % len(ks)]] for i, k in enumerate(ks)}
    d = max(abs(r["I_free"] - banked[r["job"]]) for r in kr)
    df = max(abs(r["I_free"] - rot[r["job"]]) for r in kr)
    ok_anchor = abs(anchor - anchor_target) <= KNOWN_TOL
    v = df if fi == "known_rotated" else d
    out["known_number"] = gate(v, ok_anchor and v <= KNOWN_TOL, "the banked values rotated by one case", df, df > KNOWN_TOL, None, "none",
                               anchor={"I_excluded_mean_E1_bank": anchor, "target": anchor_target, "n_live": len(live1), "pass": ok_anchor},
                               per_case={r["job"]: {"reread": r["I_free"], "banked": banked[r["job"]]} for r in kr}, tol=KNOWN_TOL,
                               job=m["gates"]["known_number"]["value"])
    rl = lambda r, n: float(np.abs(r["A"][r["names"].index(n)] - r["b"]).max() / np.abs(r["b"]).max())
    idv, idf = max(rl(r, "identity") for r in rows), max(rl(r, "identity_fail") for r in kr)
    v = idf if fi == "identity_one" else idv
    out["identity"] = gate(v, v <= ID_TOL, "own_e's first member written at ā at the marked token (the known cases)", idf, idf > ID_TOL, idv,
                           "read on the identity arm itself", tol=ID_TOL)
    mw = m["gates"]["marked_write"]
    ok = lambda c: c["off_marked"] == 0 and c["on_marked"] > 0
    v = mw["failing_input"]["value"] if fi == "marked_free" else mw["value"]
    out["marked_write"] = gate(v, ok(v), "the free write (every window position)", mw["failing_input"]["value"], not ok(mw["failing_input"]["value"]),
                               mw["value"]["off_marked"], "entries changed away from the marked position (the job's probe on the first case)", layer=mw["layer"])
    own = V1.boot_cases([{"neuron": r["neuron"], "x": r["falls"]["own_e__mean"]["mean"]} for r in rows], lambda rs: float(np.median([q["x"] for q in rs])))
    idm = float(np.median([r["falls"]["identity"]["mean"] for r in rows]))
    v = idm if fi == "room_identity" else own["value"]
    out["room"] = gate(v, v >= ROOM_LINE, "the identity arm (nothing written) in place of own_e", idm, not idm >= ROOM_LINE, idm, "the identity arm's median fall",
                       line=ROOM_LINE, own_e_fall=own)
    hb = {(int(l), int(k)) for l, k, _ in json.loads((run / "high_background.json").read_text())["members"]}
    n_in = {e: sum((int(l), int(k)) in hb for r in rows for x in (f"own_{e}", f"cross_{e}", f"random_{e}")
                   for l, k in zip(r["z"][f"set_J_{x}_layer"], r["z"][f"set_J_{x}_neuron"])) for e in CONS}
    v = n_in["u"] if fi == "exclusion_unexcluded" else n_in["e"]
    out["exclusion"] = gate(v, v == 0, "the unexcluded (u) sets in place of the excluded ones", n_in["u"], n_in["u"] > 0, None,
                            "members of high_background.json in the excluded sets, recounted from the npz", job=m["gates"]["exclusion"])
    n_ok = 0
    sp = run / "samples" / "e6c.jsonl"
    if sp.exists() and fi != "samples_missing":
        for line in sp.read_text().split("\n"):
            if line:
                x = json.loads(line)
                n_ok += bool(x["contexts"] and x["contexts"][0].get("marked_token") is not None and "a_after_marked" in x["contexts"][0])
    out["samples"] = gate(n_ok, n_ok >= N_SAMPLE_LINES, "the samples file absent", 0, True, None, "none", want=N_SAMPLE_LINES)
    return {"e6c": out}


def c_reading(d: dict, p95: float, med: float) -> str:
    if not np.isfinite(d["lo"]):
        return "not read: interval undefined"
    if d["lo"] > p95:
        return "the reuse result survives the marked-token instrument"
    if d["value"] < CHANNEL:
        return "the reuse was the other-positions channel" + (" (the interval also lies between the null's median and its 95th percentile)"
                                                              if d["hi"] < p95 and d["lo"] > med else "")
    if d["hi"] < p95 and d["lo"] > med:
        return "it does not separate from the null under this instrument"
    return "not separated (no registered reading)"


def part_c(a) -> int:
    run, ip = pathlib.Path(a.run), pathlib.Path(a.items)
    items, isha = json.loads(ip.read_text()), V1.sha256(ip)
    miss = check_c(run, items, isha)
    if miss:
        stop("E6C_BANK_INCOMPLETE", miss)
    fi = a.failing_input
    assert fi is None or fi in FAILING_C, (fi, "not a part c failing input")
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    m = json.loads((run / "metrics.json").read_text())
    e1 = json.loads(pathlib.Path(a.e1_metrics).read_text())
    nl = json.loads(pathlib.Path(a.null).read_text())
    p95e, mede = nl["marked_null_excluded"]["p95"], nl["marked_null_excluded"]["median"]
    p95u, medu = nl["marked_null_unexcluded"]["p95"], nl["marked_null_unexcluded"]["median"]
    rows = read_c(run, items, m)
    G = gates_c(run, m, rows, e1, a.known_anchor, fi)
    code, why = exit_code(G, fi, {k: ("e6c", g) for k, g in FAILING_C.items()}, {("e6c", "known_number")})
    cancel = bad_gates(G)
    med_I = lambda v, e: V1.boot_cases([{"neuron": r["neuron"], "x": r["I"][(v, e)]} for r in rows if r["live"][(v, e)] and np.isfinite(r["I"][(v, e)])],
                                       lambda rs: float(np.median([q["x"] for q in rs])))
    I = {f"{v}__{e}": med_I(v, e) for v in VALUES for e in CONS}
    lines = {"mean__e": (p95e, mede), "zero__e": (p95e, mede), "mean__u": (p95u, medu), "zero__u": (p95u, medu)}
    rd = {k: c_reading(I[k], *lines[k]) for k in I}
    stamp = lambda s: f"cancelled: gates {cancel}" if (cancel or fi) else s
    e1c = e1["cases"]
    both = [r for r in rows if r["live"][("mean", "e")] and np.isfinite(r["I"][("mean", "e")]) and not e1c[r["job"]]["cancel"]["mean__e"]["cancelled"]]
    pr = [{"neuron": r["neuron"], "m": r["I"][("mean", "e")], "f": e1c[r["job"]]["sides"]["J"]["I"]["mean__e"]} for r in both]
    diff = V1.boot_cases(pr, lambda rs: float(np.median([q["m"] for q in rs]) - np.median([q["f"] for q in rs])))
    diff_pc = V1.boot_cases(pr, lambda rs: float(np.median([q["m"] - q["f"] for q in rs])))
    own = {v: V1.boot_cases([{"neuron": r["neuron"], "x": r["falls"][f"own_e__{v}"]["mean"]} for r in rows], lambda rs: float(np.median([q["x"] for q in rs])))
           for v in VALUES}
    per_case = [{"job": r["job"], "layer": r["layer"], "I_marked_mean_e": r["I"][("mean", "e")], "live_marked": r["live"][("mean", "e")],
                 "I_free_mean_e": e1c[r["job"]]["sides"]["J"]["I"]["mean__e"], "live_free": not e1c[r["job"]]["cancel"]["mean__e"]["cancelled"],
                 "own_e_marked": r["falls"]["own_e__mean"]["mean"], "own_e_free_E1": e1c[r["job"]]["sides"]["J"]["falls"]["own_e__mean"]["mean"]} for r in rows]
    one = next((json.loads(x) for x in (run / "samples" / "e6c.jsonl").read_text().split("\n") if x), None) if (run / "samples" / "e6c.jsonl").exists() else None
    v = {"inputs": {"run": V1.rel(run), "items": V1.rel(ip), "items_sha256": isha, "e1_metrics": V1.rel(a.e1_metrics), "e1_metrics_sha256": V1.sha256(a.e1_metrics),
                    "null": V1.rel(a.null), "n_boot": N_BOOT, "seed": SEED, "failing_input": fi, "git": git(), "known_anchor": a.known_anchor,
                    "spec": "studies/instruments/SPEC_instruments.md, section E6, part E6c"},
         "exit": code, "exit_reason": why, "gates": G,
         "readings": {"I_marked_mean_e": {"I": I["mean__e"], "lines": {"null_p95": p95e, "null_median": mede, "channel": CHANNEL}, "reading_if_read": rd["mean__e"],
                                          "reading": stamp(rd["mean__e"]), "prediction": C_PRED["I_marked"]}},
         "reported": {"I_marked": I, "readings_same_rule": {k: stamp(x) for k, x in rd.items()}, "lines": {k: list(x) for k, x in lines.items()},
                      "I_marked_minus_I_free": {"difference_of_medians": diff, "median_of_differences": diff_pc, "n_cases": len(pr), "prediction": C_PRED["diff"]},
                      "own_e_fall_marked": {**own, "prediction": C_PRED["own"]}, "I_free_E1": V1.boot_cases([{"neuron": q["neuron"], "x": q["f"]} for q in pr],
                                                                                                         lambda rs: float(np.median([x["x"] for x in rs]))),
                      "per_case": per_case},
         "sample": None if one is None else {k: one[k] for k in ("case", "set", "job_fall_marked", "job_fall_free")} | {
             "context": {k: one["contexts"][0][k] for k in ("prompt", "marked_token", "a_before", "a_after_marked", "a_after_free")}}}
    dump(out, "verdict_e6c.json", v)
    print_gates(G)
    print(f"RULE E6c I_marked (excluded, mean): {iv(I['mean__e'])} n {I['mean__e']['n']} neurons {I['mean__e']['n_neurons']} lines p95 {p95e:.4f} / median "
          f"{mede:.4f} / point {CHANNEL} -> {v['readings']['I_marked_mean_e']['reading']}")
    for k in ("zero__e", "mean__u", "zero__u"):
        print(f"REPORTED I_marked {k}: {iv(I[k])} n {I[k]['n']} lines {lines[k][0]:.4f} / {lines[k][1]:.4f} -> {stamp(rd[k])}")
    print(f"REPORTED I_marked - I_free (excluded, mean; n {len(pr)}): difference of medians {iv(diff)}; median of differences {iv(diff_pc)}")
    print(f"REPORTED own_e fall under the marked write: mean {iv(own['mean'])}, zero {iv(own['zero'])}")
    print(why)
    print(f"VERDICT_E6C exit {code}")
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a", "b", "c"])
    ap.add_argument("--run", default=None)
    ap.add_argument("--banks", default=str(E6A.BANKS), help="part a: the results dir holding E5's T5 bank and the pairs")
    ap.add_argument("--out", default=str(RES / "e6"))
    ap.add_argument("--items", default=str(REPO / "studies/instruments/inputs/e1_items.json"), help="part c: E1's items")
    ap.add_argument("--e1-metrics", default=str(E1_METRICS), help="part c: E1's metrics.json (the known number and I_free per case)")
    ap.add_argument("--known-anchor", type=float, default=KNOWN_I, help="part c: E1's I_excluded(mean); the dry run passes its tiny E1 bank's")
    ap.add_argument("--null", default=str(NULL), help="part c: the marked null's lines")
    ap.add_argument("--olmo3-values", default=str(O3_VALUES), help="part b: Olmo-3's values.npz at E1b's positions (E5's T4)")
    ap.add_argument("--failing-input", default=None, choices=sorted(set(E6A.FAILING) | set(FAILING_B) | set(FAILING_C)))
    a = ap.parse_args()
    if a.part == "a":
        assert a.failing_input is None or a.failing_input in E6A.FAILING, (a.failing_input, "not a part a failing input")
        cmd = ["uv", "run", "--no-project", "--with", "matplotlib", "--with", "numpy", "python", E6A.__file__, "--banks", a.banks, "--out", a.out]
        r = subprocess.run(cmd + (["--failing-input", a.failing_input] if a.failing_input else []), capture_output=True, text=True)
        print(r.stdout, end="")
        print(r.stderr, end="", file=sys.stderr)
        sys.exit(r.returncode)
    sys.exit(part_b(a) if a.part == "b" else part_c(a))


if __name__ == "__main__":
    main()
