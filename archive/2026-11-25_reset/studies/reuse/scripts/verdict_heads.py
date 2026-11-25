"""SPEC B verdict (studies/reuse/SPEC_B_heads.md §3-§6): attention heads as drivers. Offline, NumPy only, on the heads stage of the A/B bank.

    python3 studies/reuse/scripts/verdict_heads.py --run studies/reuse/results/ab_primary/<n>
    python3 studies/reuse/scripts/verdict_heads.py --sniper --run studies/reuse/results/ab_sniper/<n>          (SPEC B §3: freezes h)
    failing inputs, each must make the verdict fail: --swap own random | --swap cross foreign | --swap cross active | --shuffle-planted

Bank: <run>/t15/heads and <run>/t<nn>/heads for every birth checkpoint in the items (stage heads, arm set primary, one h). Before any number every load
must say stage heads, status done, the items' and setting's sha256, the same h, and hold every job, arm, ceiling split and planted pair SPEC B §3 names;
otherwise the script stops with exit 4 and writes nothing. Every fall, I, s, cancel flag and contrast is recomputed from falls/*.npz and must equal
metrics.json within 1e-6 (verdict.py's readers, with m = h); the identity gate is recomputed over every npz of a load. The head capture check is read from
metrics.json (it needs the captures; the npz do not hold them). A load counts when known number, completeness, identity and the head capture check passed
with their failing inputs failing; the jobs born at a load that does not count are not run.
Live = read at that load and not cancelled (SPEC §2 rule on the head arms: own < 2 |random| or fewer than 3 contexts with a_P > 0).
Bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0, 95% percentile; the planted reference over pairs within tercile, each birth load
weighted by its live-job count under the head instrument and each tercile by its share of the items' jobs (verdict2.planted_ref, SPEC2 B1).
  R1h  median I_head at birth vs the head null at birth: overlap -> refuted; real higher -> not refuted; real lower -> its own outcome.
  R2h  median cross - foreign and median cross - activity-matched at birth: both intervals above 0 -> specific; otherwise not specific, naming the control.
  R5h  paired median I_head - I_MLP over the jobs live at birth under both instruments (I_MLP: --primary-verdict jobs[].birth_load): above 0 -> heads
       carry more; below 0 -> less; contains 0 -> alike.
Gates: per load known number, completeness, identity, head capture check; positive control (median own fall at birth >= 0.25; failing input the
random-matched heads, whose median must be under 0.25); room (median head ceiling at birth - the head null's weighted 95th percentile at birth >= 0.20;
failing input the shuffled planted labels); cancel share (under 0.40; failing input own and random swapped in the bank).
--sniper: per h the own-fall medians (nanmedian over jobs, as reuse_ablate.freeze_rule) at T_15 (the rule's input) and T_10, the coarse room at T_15 from the planted pairs and ceiling splits read there
(median I_ceil - 95th percentile of planted I, numpy's), and the freeze rule: the smallest h with median own fall >= 0.25 and room >= 0.20.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed (sniper: and an h was chosen); 1 a gate failed (named) or no h qualifies, or under a failing-input flag its target failed as it
must; 3 a failing-input flag's target passed (the verdict cannot fail: broken); 4 the bank lacks what SPEC B names, nothing computed or written.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402  (readers, bootstrap, fall and cancel conventions of verdict.py, unchanged)
import verdict2 as V2  # noqa: E402  (the birth planted reference, the joint rise, the gate record)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

N_BOOT, SEED = V.N_BOOT, V.SEED
FLOOR, ROOM_LINE, CANCEL_MAX, CHECK_TOL = V.FLOOR, US.ROOM_FLOOR, US.CANCEL_MAX, 1e-2   # the head check's line, infra/pg/reuse_ablate2.HEAD_CHECK_TOL, set at freeze
READER_CHECK_TOL = 1e-3   # the reader check's line, infra/pg/reuse_ablate2.READER_CHECK_TOL
STAGE, CHECK = "heads", "head_check"
PRED = [  # SPEC B §6, each fragment asserted to be in SPEC_B_heads.md
    ("own_fall", "Own head fall at frozen h 0.35"),
    ("null", "head null at birth 0.05"),
    ("ceiling", "head ceiling at birth 0.55"),
    ("I_head", "median I_head at birth 0.15 [0.08, 0.22]"),
    ("R1h", "so R1h not refuted"),
    ("R2h", "R2h specific against foreign, not against activity-matched (interval containing 0)"),
    ("R5h", "R5h: I_head below I_MLP by 0.08 [0.02, 0.14]"),
    ("last4", "H(J) concentrated in the four layers below L for over half the jobs")]


def stop(missing: list, what: str = "HEADS_BANK_INCOMPLETE: the heads bank lacks what SPEC B §3 names; nothing is computed or written."):
    print(what, file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def freeze_rule(xs, own_med: dict, room: dict, name: str) -> dict:
    """SPEC B §3 / SPEC A §3: the smallest candidate whose median own value is >= 0.25 and whose room is >= 0.20."""
    ok = [x for x in xs if own_med[x] >= FLOOR and room[x] >= ROOM_LINE]
    pick = min(ok) if ok else None
    return {"choice": pick, "candidates": list(xs), "own_median": {str(x): own_med[x] for x in xs}, "room": {str(x): room[x] for x in xs},
            "floor": FLOOR, "room_line": ROOM_LINE, "why": (f"smallest {name} with median own >= {FLOOR} and room >= {ROOM_LINE} is {pick}" if ok
                                                          else f"no {name} reaches median own >= {FLOOR} with room >= {ROOM_LINE}")}


# ------------------------------------------------------------------------------------------ readers
def read_job(d, jid: str, v: dict, h: int, label) -> dict:
    """verdict.read_job at m = h (identity, own, cross, random, foreign, each checked against metrics.json) plus the activity-matched arm, the share of
    H(J) in the last four layers below L and the off-layer matches, each recomputed from the npz."""
    r = V.read_job(d, jid, v, h, label, None)
    act, _ = V.read_arms(d, v["falls"], v["falls_path"], ("active",), h, f"{d}:{jid}")
    r["falls"]["active"] = r["bank"]["falls"]["active"] = act["active"]
    r["cross_minus_active"] = r["falls"]["cross"]["mean"] - act["active"]["mean"]
    assert V.close(r["cross_minus_active"], v["active_contrast"]["direct"][f"cross_minus_active_m{h}"]), (d, jid, h)
    z = np.load(d / v["falls_path"])
    names = list(z["arm"])
    own = [(int(l), int(k)) for l, k in zip(z["set_layer"][names.index(f"own_direct_m{h}")], z["set_neuron"][names.index(f"own_direct_m{h}")]) if l >= 0]
    L = v["layer"]
    r["last4"] = float(np.mean([l >= L - 4 for l, _ in own]))
    assert V.close(r["last4"], v["last4_share"][f"direct_m{h}"]), (d, jid, h, r["last4"])
    r["off_layer"] = {x: int(z["off_layer"][names.index(f"{x}_direct_m{h}")]) for x in ("random", "active")}
    assert r["off_layer"] == v["off_layer"][f"direct_m{h}"], (d, jid, h, r["off_layer"])
    return r


def swapped(r: dict, swap) -> dict:
    """The row with two arms exchanged and I, cancel and both contrasts recomputed from the exchanged falls (no swap: the row as read)."""
    f = dict(r["falls"])
    if swap:
        f[swap[0]], f[swap[1]] = r["falls"][swap[1]], r["falls"][swap[0]]
    n_pos = r["falls"]["own"]["n_pos"]
    cc = V.cancel(f["own"]["mean"], f["random"]["mean"], n_pos)
    return {**r, "falls": f, "I": V.SF.ratio(f["cross"]["mean"], f["own"]["mean"]), "cross_minus_foreign": f["cross"]["mean"] - f["foreign"]["mean"],
            "cross_minus_active": f["cross"]["mean"] - f["active"]["mean"], "cancel": cc, "cancelled": cc["cancelled"],
            "cancelled_own_random_swapped": V.cancel(f["random"]["mean"], f["own"]["mean"], n_pos)["cancelled"]}


def read_planted(d, u: str, v: dict, h: int) -> dict:
    """verdict2.read_planted at m = h: full-side I and shuffled-label I, recomputed from the npz and checked against metrics.json."""
    lab, s_lab = V.read_arms(d, v["labels"]["falls"], v["labels"]["falls_path"], ("identity", "own", "cross", "random"), h, f"{d}:{u}")
    sh, _ = V.read_arms(d, v["shuffled"]["falls"], v["shuffled"]["falls_path"], ("own", "cross"), h, f"{d}:{u} shuffled")
    I_full, I_sh = V.SF.ratio(lab["cross"]["mean"], lab["own"]["mean"]), V.SF.ratio(sh["cross"]["mean"], sh["own"]["mean"])
    assert V.close(I_full, v["labels"]["I_m"][f"m{h}"]) and V.close(I_sh, v["shuffled"]["I_m"][f"m{h}"]) and V.close(s_lab, v["labels"]["s_m"][f"m{h}"]), (d, u, h)
    return {"unit": u, "layer": v["layer"], "tercile": US.tercile(v["layer"]), "I_full": I_full, "I_sh": I_sh, "s": s_lab, "own": lab["own"]["mean"],
            "cross": lab["cross"]["mean"], "random": lab["random"]["mean"], "artifact": [rel(d / v["labels"]["falls_path"]), rel(d / v["shuffled"]["falls_path"])]}


def load_ok(mt: dict, check: str = CHECK) -> list:
    """Why a load does not count (empty: it counts). `check`: the stage's capture check (head_check or reader_check)."""
    kn, co, idn, ck = (mt.get(k) for k in ("known_number", "completeness", "identity", check))
    return [w for w, bad in (("status is not done", mt.get("status") != "done"), ("known number failed or absent", not (kn and kn["pass"] and kn["failing_input_failed"])),
                             ("completeness failed or absent", not (co and co["pass"] and co["failing_input_failed"])),
                             ("identity failed or absent", not (idn and idn["pass"] and idn["failing_input_failed"])),
                             (f"{check} failed or absent", not (ck and ck["pass"] and ck["failing_input_failed"]))) if bad]


def read_load(d, step: str, n: int, hs, by_job: dict, labels: dict, birth_load: bool, depth_tercile: bool = True) -> dict:
    """One load at every h of `hs`: jobs, ceilings and planted pairs, each recomputed; the identity gate recomputed over every npz; the per-load medians
    checked against metrics.json -> summary. depth_tercile: each job's tercile must also be its layer's (the primary's weights use it; the sniper's
    rule does not)."""
    p = d / "metrics.json"
    mt = json.loads(p.read_text())
    out = {"step": step, "t": f"T_{n}", "dir": rel(d), "metrics": rel(p), "mt": mt, "rows": {}, "ceilings": {}, "planted": {}}
    why = load_ok(mt)
    if why:
        return {**out, "ok": False, "why": "; ".join(why)}
    id_m = int(mt["identity"]["failing_input"].rsplit("_m", 1)[1])
    rc = V.identity_recomputed(d, id_m)
    for k in rc:
        assert V.close(rc[k], mt["identity"][k]), (p, "identity recomputed from falls/ differs from metrics.json", k, rc[k], mt["identity"][k])
    out["identity_recomputed"] = rc
    for h in hs:
        rows = {}
        for jid, v in mt["jobs"].items():
            j = by_job[jid]
            assert (v["pole"], v["layer"], v["birth"]) == (j["pole"], j["layer"], j["birth"]) and v["tercile"] == j["tercile"], (p, jid)
            assert not depth_tercile or v["tercile"] == US.tercile(v["layer"]), (p, jid, "the job's tercile is not its layer's")
            assert not birth_load or j["birth"] == n, (p, jid, "a job read at a birth load is not born there")
            rows[jid] = read_job(d, jid, v, h, labels[jid])
            if birth_load:
                key = f"{v['pole']}__c{j['ceiling']['c']}"
                assert v["ceiling_split"] == key and key in mt["ceiling"], (p, jid, "ceiling_split does not resolve")
        out["rows"][h] = rows
        out["ceilings"][h] = {k: V.read_ceiling(d, k, v, h) for k, v in mt["ceiling"].items()}
        out["planted"][h] = {u: read_planted(d, u, v, h) for u, v in mt["planted"].items()}
        b = [r["bank"] for r in rows.values()]
        med = {x: float(np.nanmedian([x_["falls"][x]["mean"] for x_ in b])) for x in ("own", "cross", "random", "foreign", "active")}
        med.update({"I_median": float(np.nanmedian([x["I"] for x in b])), "s_median": float(np.nanmedian([x["s"] for x in b])),
                    "cross_minus_foreign": float(np.nanmedian([x["cross_minus_foreign"] for x in b])),
                    "cross_minus_active": float(np.nanmedian([r["cross_minus_active"] for r in rows.values()])), "n_cancelled": sum(x["cancelled"] for x in b)})
        summ = mt["summary"]["by_ranking_m"][f"direct_m{h}"]
        for k, x in med.items():
            assert V.close(x, summ[k]), (p, h, "median over the load's jobs differs from metrics.json summary", k, x, summ[k])
        out.setdefault("medians", {})[h] = med
    return {**out, "ok": True, "why": None}


def load_gates(L: dict) -> dict:
    """Per-load gate records (known number, completeness, identity, the capture check), each with value, failing input and identity value."""
    s, mt = L["step"], L["mt"]
    kn, co, idn, ck = (mt.get(k) for k in ("known_number", "completeness", "identity", CHECK))
    art = [L["metrics"]]
    g = {f"known_number {s}": V2.gate(kn["ratio"], kn["pass"], kn["wrong_ratio"], kn["failing_input_failed"], kn["failing_input"], 0.0, "the bank against itself", art, tol=US.KNOWN_TOL),
         f"completeness {s}": V2.gate(co["median_err_over_pole_max"], co["pass"], co["wrong_layer"], co["failing_input_failed"], "the column from the wrong layer", None,
                                      "no identity input is banked for completeness", art, tol=US.COMPLETE_TOL),
         f"{CHECK} {s}": V2.gate(ck["max_err"], ck["pass"], ck["failing_input_median_err"], ck["failing_input_failed"], ck["failing_input"], None,
                                 "the check compares two readings of one forward; no identity input exists", art, tol=CHECK_TOL, median_err=ck["median_err"],
                                 n_contexts=ck["n_contexts"], rule=ck["rule"])}
    rc = L.get("identity_recomputed")
    g[f"identity {s}"] = V2.gate(rc["max_abs_fall"] if rc else idn["max_abs_fall"], idn["pass"], idn["failing_input_n_over_tol"], idn["failing_input_failed"],
                                 f"{idn['failing_input']} (contexts over 1e-3)", None, "the gate is read on the identity arm itself; its value is the identity value",
                                 art + [L["dir"] + "/falls/*.npz"], tol=V.ID_TOL, n_contexts=idn["n_contexts"], failing_input_n=idn["failing_input_n"])
    return g


# ------------------------------------------------------------------------------------------ completeness of the bank
def check_complete(run, steps, by_job, splits, units, items_sha, setting_sha) -> tuple:
    miss, hs = [], set()
    for s, n in steps:
        p = run / s / STAGE / "metrics.json"
        if not p.exists():
            miss.append(f"{rel(p)}: no metrics.json")
            continue
        mt = json.loads(p.read_text())
        for k, want in (("stage", STAGE), ("arms", "primary"), ("t", f"T_{n}"), ("status", "done"), ("items_sha256", items_sha), ("setting_sha256", setting_sha)):
            if mt.get(k) != want:
                miss.append(f"{rel(p)}: {k} is {mt.get(k)!r}, not {want!r}")
        xs = mt.get("xs", [])
        if len(xs) != 1:
            miss.append(f"{rel(p)}: xs is {xs}, not one frozen h")
            continue
        h = xs[0]
        hs.add(h)
        arms = {"identity"} | {f"{x}_direct_m{h}" for x in ("own", "cross", "random", "foreign", "active")}
        jobs = {x for x, j in by_job.items() if n == 15 or j["birth"] == n}
        got = mt.get("jobs", {})
        miss += [f"{rel(p)}: job {x}" for x in sorted(jobs - set(got))]
        miss += [f"{rel(p)}: job {x} lacks an arm at h {h} or its npz" for x in sorted(jobs & set(got))
                 if not arms <= set(got[x].get("falls", {})) or not (run / s / STAGE / got[x].get("falls_path", "-")).exists()]
        want_splits = set(splits) if n == 15 else {f"{by_job[x]['pole']}__c{by_job[x]['ceiling']['c']}" for x in jobs}
        cg = mt.get("ceiling", {})
        miss += [f"{rel(p)}: ceiling split {k}" for k in sorted(want_splits - set(cg))]
        miss += [f"{rel(p)}: ceiling split {k} lacks side 2 identity, own or cross at h {h}" for k in sorted(want_splits & set(cg))
                 if not {"identity", f"own_direct_m{h}", f"cross_direct_m{h}"} <= set(cg[k].get("side2", {}).get("falls", {}))]
        pg = mt.get("planted", {})
        if n != 15:
            miss += [f"{rel(p)}: planted pair {u}" for u in sorted(set(units) - set(pg))]
            miss += [f"{rel(p)}: planted pair {u} lacks an arm at h {h}" for u in sorted(set(units) & set(pg))
                     if not {"identity", f"own_direct_m{h}", f"cross_direct_m{h}", f"random_direct_m{h}"} <= set(pg[u].get("labels", {}).get("falls", {}))
                     or not {f"own_direct_m{h}", f"cross_direct_m{h}"} <= set(pg[u].get("shuffled", {}).get("falls", {}))]
    if len(hs) > 1:
        miss.append(f"the loads carry different h: {sorted(hs)}")
    return miss, (hs.pop() if len(hs) == 1 else None)


# ------------------------------------------------------------------------------------------ the sniper: freeze h
def sniper(a, items) -> None:
    run = pathlib.Path(a.run)
    swap = tuple(a.swap) if a.swap else None
    assert swap in (None, ("own", "random"), ("random", "own")), f"--sniper takes --swap own random or --shuffle-planted, not {swap}"
    mode = "swap_own_random" if swap else "shuffle_planted" if a.shuffle_planted else None
    out = pathlib.Path(a.out) / (f"failing_input_{mode}" if mode else "")
    by_job = {j["job"]: j for j in items["jobs"]}
    labels = {x: None for x in by_job}
    miss = [f"{rel(run / s / STAGE / 'metrics.json')}" for s in ("t15", "t10") if not (run / s / STAGE / "metrics.json").exists()]
    if miss:
        stop(miss, "HEADS_SNIPER_BANK_INCOMPLETE: the sniper bank lacks a load; nothing is computed or written.")
    hs = json.loads((run / "t15" / STAGE / "metrics.json").read_text())["xs"]
    loads = {s: read_load(run / s / STAGE, s, n, hs, by_job, labels, False, depth_tercile=False) for s, n in (("t15", 15), ("t10", 10))}
    gates = {}
    for s in ("t15", "t10"):
        assert loads[s]["ok"], (s, loads[s]["why"])
        gates.update(load_gates(loads[s]))
    med = {s: {h: {x: float(np.nanmedian([swapped(r, swap)["falls"][x]["mean"] for r in loads[s]["rows"][h].values()])) for x in ("own", "cross", "random", "foreign", "active")}
               for h in hs} for s in loads}
    for s in med:
        for h in hs:
            med[s][h]["I"] = float(np.nanmedian([swapped(r, swap)["I"] for r in loads[s]["rows"][h].values()]))
    L15 = loads["t15"]
    room, room_sh, refs = {}, {}, {}
    for h in hs:
        ce = np.array([c["I"] for c in L15["ceilings"][h].values()], float)
        pl = np.array([p["I_full"] for p in L15["planted"][h].values()], float)
        sh = np.array([p["I_sh"] for p in L15["planted"][h].values()], float)
        assert ce.size and pl.size, "the sniper's T_15 load holds no ceiling split or no planted pair"
        room_sh[h] = float(np.median(ce) - np.percentile(sh, 95))
        room[h] = room_sh[h] if a.shuffle_planted else float(np.median(ce) - np.percentile(pl, 95))
        refs[h] = {"ceiling_I": ce.tolist(), "planted_I": pl.tolist(), "planted_I_shuffled": sh.tolist(), "ceiling_median": float(np.median(ce)),
                   "planted_p95": float(np.percentile(pl, 95)), "planted_shuffled_p95": float(np.percentile(sh, 95))}
    fr = freeze_rule(hs, {h: med["t15"][h]["own"] for h in hs}, room, "h")
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": sha256(a.items), "failing_input_mode": mode},
           "gates": gates, "medians": {s: {str(h): v for h, v in m.items()} for s, m in med.items()}, "room": {str(h): room[h] for h in hs},
           "room_shuffled": {str(h): room_sh[h] for h in hs}, "references_T15": {str(h): v for h, v in refs.items()}, "freeze_rule": fr,
           "artifact": [L15["metrics"], loads["t10"]["metrics"], L15["dir"] + "/falls/*.npz", loads["t10"]["dir"] + "/falls/*.npz"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "sniper_heads.json").write_text(json.dumps(res, indent=1, default=float))
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])} -> {'pass' if g['ok'] else 'FAIL'}")
    for h in hs:
        m15, m10 = med["t15"][h], med["t10"][h]
        print(f"SNIPER h {h}: T_15 own {m15['own']:.3f} cross {m15['cross']:.3f} random {m15['random']:.3f} foreign {m15['foreign']:.3f} active {m15['active']:.3f} I {m15['I']:.3f}; "
              f"T_10 own {m10['own']:.3f} I {m10['I']:.3f}; room at T_15 {room[h]:.3f} (ceiling median {refs[h]['ceiling_median']:.3f} over {len(refs[h]['ceiling_I'])}, "
              f"planted p95 {refs[h]['planted_p95']:.3f} over {len(refs[h]['planted_I'])}; shuffled room {room_sh[h]:.3f})")
    print(f"FREEZE h: {fr['why']} -> {fr['choice']}")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        if fr["choice"] is None:
            print(f"FAILING_INPUT {mode}: no h qualifies, as it must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: h {fr['choice']} still qualifies; the freeze rule cannot fail on this input, broken")
        sys.exit(3)
    if failed or fr["choice"] is None:
        print("HEADS_SNIPER_FAILED:", ", ".join(failed) or "no h qualifies")
        sys.exit(1)
    print("HEADS_SNIPER_OK", rel(out / "sniper_heads.json"))


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="<dir>/t15/heads and <dir>/t<nn>/heads (sniper: t15 and t10)")
    ap.add_argument("--items", default=None, help="default primary_items.json (sniper_items.json with --sniper)")
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--primary-verdict", default=str(REPO / "studies/reuse/results/primary/verdict.json"), help="I_MLP per job (jobs[].birth_load)")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC_B_heads.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/heads"))
    ap.add_argument("--sniper", action="store_true")
    ap.add_argument("--swap", nargs=2, default=None, metavar=("ARM", "ARM"))
    ap.add_argument("--shuffle-planted", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    a.items = a.items or str(REPO / ("studies/reuse/inputs/sniper_items.json" if a.sniper else "studies/reuse/inputs/primary_items.json"))
    swap = tuple(a.swap) if a.swap else None
    assert swap is None or set(swap) in ({"own", "random"}, {"cross", "foreign"}, {"cross", "active"}), f"--swap takes own random, cross foreign or cross active, not {swap}"
    assert not (swap and a.shuffle_planted), "one failing input at a time"
    items = json.loads(pathlib.Path(a.items).read_text())
    spec = pathlib.Path(a.spec).read_text()
    for _, frag in PRED:
        assert frag in spec, ("SPEC B §6 fragment not found verbatim", frag)
    if a.sniper:
        sniper(a, items)
        return
    mode = f"swap_{'_'.join(sorted(swap))}" if swap else "shuffle_planted" if a.shuffle_planted else None
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    setting = json.loads(pathlib.Path(a.setting).read_text())
    by_job = {j["job"]: j for j in items["jobs"]}
    N = len(by_job)
    labels = {x: j["label"] for x, j in by_job.items()}
    items_sha, setting_sha = sha256(a.items), sha256(a.setting)
    w_ter = {t: sum(j["tercile"] == t for j in items["jobs"]) / N for t in (0, 1, 2)}
    births = sorted({j["birth"] for j in items["jobs"]})
    steps = [("t15", 15)] + [(f"t{n:02d}", n) for n in births]
    splits = sorted({f"{j['pole']}__c{j['ceiling']['c']}" for j in items["jobs"]})
    units = [p["unit"] for p in setting["planted"]]
    run = pathlib.Path(a.run)
    miss, h = check_complete(run, steps, by_job, splits, units, items_sha, setting_sha)
    if miss:
        stop(miss)
    pv = json.loads(pathlib.Path(a.primary_verdict).read_text())
    mlp = {j["job"]: j["birth_load"] for j in pv["jobs"] if j["birth_load"] is not None}

    # ------------------------------------------------------------------------ the bank, recomputed from its npz
    loads = {s: read_load(run / s / STAGE, s, n, (h,), by_job, labels, s != "t15") for s, n in steps}
    B = {x: swapped(r, swap) for s, _ in steps[1:] if loads[s]["ok"] for x, r in loads[s]["rows"][h].items()}
    T = {x: swapped(r, swap) for x, r in loads["t15"]["rows"][h].items()} if loads["t15"]["ok"] else {}
    for x in set(B) & set(T):
        assert B[x]["foreign_pole"] == T[x]["foreign_pole"], (x, "the birth load and T_15 read other foreign poles")
    run_b = [B[x] for x in by_job if x in B]
    live_b = [r for r in run_b if not r["cancelled"]]
    live_t = [T[x] for x in by_job if x in T and not T[x]["cancelled"]]
    both = [{"job": x, "neuron": B[x]["neuron"], "I_birth": B[x]["I"], "I_T15": T[x]["I"], "d": T[x]["I"] - B[x]["I"]}
            for x in by_job if x in B and not B[x]["cancelled"] and x in T and not T[x]["cancelled"]]
    for r in live_b + live_t:
        assert np.isfinite(r["I"]), (r["job"], "a live job with a non-finite I")
    ceils_b = [{**c, "step": s} for s, _ in steps[1:] if loads[s]["ok"] for c in loads[s]["ceilings"][h].values()]
    ceils_t = loads["t15"]["ceilings"][h] if loads["t15"]["ok"] else {}
    birth_art = [loads[s]["metrics"] for s, _ in steps[1:]] + [loads[s]["dir"] + "/falls/*.npz" for s, _ in steps[1:]]
    all_art = [loads[s]["metrics"] for s, _ in steps] + [loads[s]["dir"] + "/falls/*.npz" for s, _ in steps]
    ceil_art = [loads[s]["dir"] + "/falls/*_ceiling_side2.npz" for s, _ in steps[1:]]
    w_load = {s: sum(1 for r in live_b if r["birth"] == n) for s, n in steps[1:]}
    not_run = {s: {"why": loads[s]["why"], "n_jobs": sum(j["birth"] == n for j in by_job.values())} for s, n in steps[1:] if not loads[s]["ok"]}

    # ------------------------------------------------------------------------ the head null at birth and the room
    pairs = {}
    for s, _ in steps[1:]:
        if not loads[s]["ok"]:
            continue
        assert set(loads[s]["planted"][h]) == set(units), (s, "planted units differ from the setting's")
        for u, p in loads[s]["planted"][h].items():
            q = pairs.setdefault(u, {"tercile": p["tercile"], "layer": p["layer"], "I_full": {}, "I_sh": {}})
            q["I_full"][s], q["I_sh"][s] = p["I_full"], p["I_sh"]
    pl_art = [loads[s]["metrics"] for s, _ in steps[1:]] + [loads[s]["dir"] + "/falls/*__planted*.npz" for s, _ in steps[1:]]
    wl = {s: w for s, w in w_load.items() if loads[s]["ok"]}
    pl_lab, pl_sh = V2.planted_ref(pairs, wl, w_ter, "I_full", pl_art), V2.planted_ref(pairs, wl, w_ter, "I_sh", pl_art)
    pl = pl_sh if a.shuffle_planted else pl_lab
    ceil_I = np.array([c["I"] for c in ceils_b if np.isfinite(c["I"])])
    ceil_med = float(np.median(ceil_I))
    room, room_fail = ceil_med - pl["p95"], ceil_med - pl_sh["p95"]

    # ------------------------------------------------------------------------ gates
    gates = {}
    for s, _ in steps:
        if loads[s]["ok"]:
            gates.update(load_gates(loads[s]))
        else:
            gates[f"load {s}"] = V2.gate(None, False, None, True, "-", None, loads[s]["why"], [loads[s]["metrics"]])
    own_b = float(np.median([r["falls"]["own"]["mean"] for r in run_b]))
    rnd_b = float(np.median([r["falls"]["random"]["mean"] for r in run_b]))
    gates["positive_control"] = V2.gate(own_b, own_b >= FLOOR, rnd_b, rnd_b < FLOOR, "random-matched heads in place of own: median fall at birth must be under 0.25",
                                        float(np.median([r["falls"]["identity"]["mean"] for r in run_b])), "median identity-arm fall at birth", birth_art,
                                        floor=FLOOR, n_jobs=len(run_b), h=h)
    gates["room"] = V2.gate(room, room >= ROOM_LINE, room_fail, room_fail < ROOM_LINE, "planted side labels shuffled within pair at the same loads (own and cross)", None,
                            "the identity arm gives own and cross falls of 0, so I is 0/0", pl_art + ceil_art, line=ROOM_LINE, ceiling_median_birth=ceil_med,
                            n_ceiling_reads=int(ceil_I.size), planted_p95=pl["p95"], planted_used=pl["key"],
                            rule="median head I_ceil over the own ceiling splits read at birth - weighted 95th percentile of the head null at birth >= 0.200")
    sh_c = sum(r["cancelled"] for r in run_b) / len(run_b)
    sh_f = sum(r["cancelled_own_random_swapped"] for r in run_b) / len(run_b)
    gates["cancel_share"] = V2.gate(sh_c, sh_c < CANCEL_MAX, sh_f, sh_f >= CANCEL_MAX, "own and random head arms swapped in the bank", None,
                                    "the cancel rule compares the own and random arms; the identity arm is neither", birth_art, line=CANCEL_MAX,
                                    n_cancelled=len(run_b) - len(live_b), n_jobs=len(run_b))

    # ------------------------------------------------------------------------ rules
    r1 = V.boot(live_b, V.med_of("I"), birth_art)
    c1 = V.vs_planted(r1, pl)
    r1.update({"planted_birth": {k: pl[k] for k in ("value", "lo", "hi", "p95")}, "comparison": c1})
    r1["verdict"] = ("cannot be read: interval undefined" if c1["overlap"] is None else "refuted: the interval overlaps the head null's" if c1["overlap"]
                     else "not refuted: no overlap and real I_head is higher" if c1["side"] == "real T higher" else "lower than the head null: its own outcome")
    r2f, r2a = V.boot(live_b, V.med_of("cross_minus_foreign"), birth_art), V.boot(live_b, V.med_of("cross_minus_active"), birth_art)
    fails = [nm for nm, b in (("foreign", r2f), ("activity-matched", r2a)) if not (V.readable(b) and b["lo"] > 0)]
    r2 = {"cross_minus_foreign": r2f, "cross_minus_active": r2a, "failed_controls": fails,
          "verdict": "specific: both intervals are above 0" if not fails else f"not specific: the interval against {' and '.join(fails)} is not above 0"}
    pr5 = [{"job": r["job"], "neuron": r["neuron"], "I_head": r["I"], "I_MLP": mlp[r["job"]]["I"], "d": r["I"] - mlp[r["job"]]["I"]}
           for r in live_b if r["job"] in mlp and not mlp[r["job"]]["cancelled"]]
    r5 = V.boot(pr5, V.med_of("d"), birth_art + [rel(a.primary_verdict)])
    r5["n_mlp_rows"] = len(mlp)
    r5["verdict"] = ("cannot be read: interval undefined" if not V.readable(r5) else "heads carry more: the interval is above 0" if r5["lo"] > 0
                     else "heads carry less: the interval is below 0" if r5["hi"] < 0 else "alike: the interval contains 0")
    if not (r1["verdict"].startswith("not refuted") and not fails):
        row1 = "I_head refuted or not specific: reuse is an MLP-input fact; Spec A follows"
    elif r5["value"] is not None and abs(r5["value"]) < 0.15:
        row1 = "I_head within 0.15 of the MLP I: both input channels are reused alike; the next question is the output side (Spec A)"
    elif r5["value"] is not None and r5["value"] >= 0.15:
        row1 = "I_head above the MLP I by 0.15 or more: heads carry the reuse; a joint head-and-neuron ablation spec follows"
    else:
        row1 = "no row of SPEC B §1 matches: I_head below the MLP I by 0.15 or more"
    rules = {"R1h": r1, "R2h": r2, "R5h": r5}

    # ------------------------------------------------------------------------ reported, no rule
    c3 = []
    for c in ceils_b:
        ct = ceils_t.get(c["split"])
        if ct is not None and np.isfinite(ct["I"]) and np.isfinite(c["I"]):
            c3.append({"split": c["split"], "step": c["step"], "neuron": c["neuron"], "I_birth": c["I"], "I_T15": ct["I"], "d": ct["I"] - c["I"]})
    t15b = V.boot(live_t, V.med_of("I"), [loads["t15"]["metrics"]])
    rep = {"I_head_T15": {**t15b, "comparison_with_birth_null": V.vs_planted(t15b, pl)},
           "rise_jobs": V.boot(both, V.med_of("d"), all_art), "rise_ceiling": V.boot(c3, V.med_of("d"), all_art),
           "rise_jobs_minus_ceiling": V2.joint_rise(both, c3, all_art) if both and c3 else {"value": None, "reason": "no job live at both or no paired ceiling read"},
           "I_head_by_label": {lb: V.boot([r for r in live_b if r["label"] == lb], V.med_of("I"), birth_art) for lb in ("related", "unrelated")},
           "label_note": "labels are the clusterer's (descriptive only, SPEC3 Phase 0)",
           "s_head": V.boot(live_b, V.med_of("s"), birth_art),
           "last4_share": {"median": float(np.median([r["last4"] for r in live_b])), "jobs_over_half": int(sum(r["last4"] > 0.5 for r in live_b)), "n_jobs": len(live_b),
                           "fraction_over_half": float(np.mean([r["last4"] > 0.5 for r in live_b])), "artifact": birth_art},
           "off_layer_matches_birth": {x: int(sum(r["off_layer"][x] for r in run_b)) for x in ("random", "active")},
           "absolute_falls_birth": {x: V.quart([r["falls"][x]["mean"] for r in run_b]) for x in ("identity", "own", "cross", "random", "foreign", "active")},
           "planted_birth": {k: v for k, v in pl_lab.items() if k != "draws"}, "planted_birth_shuffled": {k: v for k, v in pl_sh.items() if k != "draws"},
           "ceiling_birth": V.boot([c for c in ceils_b if np.isfinite(c["I"])], V.med_of("I"), ceil_art), "R5h_pairs": pr5}

    # ------------------------------------------------------------------------ SPEC B §6, filled
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"

    def outcome(k):
        if k == "own_fall":
            return f"{own_b:.3f} (median own fall at birth over {len(run_b)} jobs, h {h})", "point only: no range registered"
        if k == "null":
            return f"{pl_lab['value']:.3f} [{pl_lab['lo']:.3f}, {pl_lab['hi']:.3f}]", "point only: no range registered"
        if k == "ceiling":
            return f"{ceil_med:.3f} over {ceil_I.size} reads", "point only: no range registered"
        if k == "I_head":
            return iv(r1), "landed" if r1["value"] is not None and 0.08 <= r1["value"] <= 0.22 else "refuted"
        if k == "R1h":
            return r1["verdict"], "landed" if r1["verdict"].startswith("not refuted") else "refuted"
        if k == "R2h":
            ok = V.readable(r2f) and r2f["lo"] > 0 and V.readable(r2a) and r2a["lo"] <= 0 <= r2a["hi"]
            return f"foreign {iv(r2f)}; activity-matched {iv(r2a)}", "landed" if ok else "refuted"
        if k == "R5h":
            return f"I_head - I_MLP {iv(r5)}", "landed" if r5["value"] is not None and -0.14 <= r5["value"] <= -0.02 else "refuted"
        if k == "last4":
            x = rep["last4_share"]
            return f"{x['jobs_over_half']} of {x['n_jobs']} live jobs ({x['fraction_over_half']:.3f})", "landed" if x["fraction_over_half"] > 0.5 else "refuted"
    preds = [{"key": k, "predicted": frag, "observed": outcome(k)[0], "outcome": outcome(k)[1]} for k, frag in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"n_jobs": N, "read_at_birth": len(run_b), "not_run": N - len(run_b), "not_run_by_load": not_run, "cancelled_at_birth": len(run_b) - len(live_b),
             "live_at_birth": len(live_b), "live_at_birth_by_load": w_load, "live_at_T15": len(live_t), "live_at_both": len(both),
             "live_under_both_instruments": len(pr5), "ceiling_reads_at_birth": len(ceils_b), "ceiling_splits_T15": len(ceils_t), "planted_pairs": len(units), "h": h,
             "artifact": [loads[s]["metrics"] for s, _ in steps]}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": items_sha, "setting": rel(a.setting), "setting_sha256": setting_sha,
                      "primary_verdict": rel(a.primary_verdict), "spec": rel(a.spec), "h": h, "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode,
                      "pg_git_sha": {s: loads[s]["mt"].get("pg_git_sha") for s, _ in steps}},
           "count": count, "gates": gates, "rules": rules, "spec_b_section1_row": row1, "reported": rep, "predictions": preds, "pairs": pairs,
           "jobs": [{"job": x, "label": labels[x], "birth": by_job[x]["birth"], "birth_load": {k: v for k, v in B[x].items() if k != "bank"} if x in B else None,
                     "T15": {k: v for k, v in T[x].items() if k != "bank"} if x in T else None} for x in by_job], "ceilings_at_birth": ceils_b}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_heads.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "GRID_heads.md").write_text(grid(res, rel(out / "verdict_heads.json")))
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])}"
              f"{'' if g['identity']['value'] is not None else ' (' + g['identity']['reason'] + ')'} -> {'pass' if g['ok'] else 'FAIL'}"
              f"{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"RULE R1h: median I_head at birth {iv(r1)} on {r1['n_rows']} live jobs vs head null at birth {f3(pl['value'])} [{f3(pl['lo'])}, {f3(pl['hi'])}] (p95 {pl['p95']:.3f}) -> {r1['verdict']}")
    print(f"RULE R2h: cross - foreign {iv(r2f)}, cross - activity-matched {iv(r2a)} -> {r2['verdict']}")
    print(f"RULE R5h: paired I_head - I_MLP {iv(r5)} on {r5['n_rows']} jobs live under both -> {r5['verdict']}")
    print(f"SPEC B §1: {row1}")
    print(f"REPORTED: I_head at T_15 {iv(t15b)}; s_head {iv(rep['s_head'])}; H(J) in the last four layers below L: median {rep['last4_share']['median']:.3f}, "
          f"{rep['last4_share']['jobs_over_half']} of {len(live_b)} jobs over half")
    for p in preds:
        print(f"PREDICTION {p['predicted']} | observed {p['observed']} -> {p['outcome']}")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        target = {"swap_own_random": [("gate positive_control failed", not gates["positive_control"]["ok"]), ("gate cancel_share failed", not gates["cancel_share"]["ok"])],
                  "shuffle_planted": [("gate room failed", not gates["room"]["ok"])],
                  "swap_cross_foreign": [("rule R2h read not specific against foreign", "foreign" in fails)],
                  "swap_active_cross": [("rule R2h read not specific against activity-matched", "activity-matched" in fails)]}[mode]
        if all(hit for _, hit in target):
            print(f"FAILING_INPUT {mode}: {', '.join(n for n, _ in target)}, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, hit in target if not hit)}; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_HEADS_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_HEADS_OK", rel(out / "verdict_heads.json"))


def count_line(c: dict) -> str:
    nr = "; ".join(f"{s}: {v['n_jobs']} jobs, {v['why']}" for s, v in c["not_run_by_load"].items())
    return (f"Jobs over {c['n_jobs']}: read at birth {c['read_at_birth']}, not run {c['not_run']}{' (' + nr + ')' if nr else ''}, cancelled at birth {c['cancelled_at_birth']}, "
            f"live at birth {c['live_at_birth']} (by load {c['live_at_birth_by_load']}), live at T_15 {c['live_at_T15']}, live at both {c['live_at_both']}, "
            f"live under both instruments {c['live_under_both_instruments']}; ceiling reads at birth {c['ceiling_reads_at_birth']}, splits at T_15 {c['ceiling_splits_T15']}; "
            f"planted pairs {c['planted_pairs']}; h {c['h']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    R, mode = r["rules"], r["inputs"]["failing_input_mode"]
    L = [count_line(r["count"]), "", f"# SPEC B verdict: attention heads as drivers{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; the head "
         f"null's over pairs within tercile, birth loads weighted by their live-job count. h {r['inputs']['h']}, direct head ranking, mean replacement.", "",
         "| SPEC B §6 prediction | observed | outcome |", "|---|---|---|"]
    L += [f"| {p['predicted']} | {p['observed']} | {p['outcome']} |" for p in r["predictions"]]
    L += ["", "| rule | observed | verdict |", "|---|---|---|",
          f"| R1h | median I_head at birth {iv(R['R1h'])} on {R['R1h']['n_rows']} live jobs against the head null at birth {iv(R['R1h']['planted_birth'])} | {R['R1h']['verdict']} |",
          f"| R2h | cross − foreign {iv(R['R2h']['cross_minus_foreign'])}; cross − activity-matched {iv(R['R2h']['cross_minus_active'])} | {R['R2h']['verdict']} |",
          f"| R5h | paired I_head − I_MLP {iv(R['R5h'])} on {R['R5h']['n_rows']} jobs | {R['R5h']['verdict']} |", "",
          f"SPEC B §1 row: {r['spec_b_section1_row']}", "", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    L += [f"| {n} | {g['value']} | {g['failing_input']['input']}: {g['failing_input']['value']} | {g['identity']['value']} | {'pass' if g['ok'] else 'FAIL'} |" for n, g in r["gates"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
