"""SPEC A verdict (studies/reuse/SPEC_A_output.md §3-§6): does a neuron's new job write to the old job's readers? Offline, NumPy only, on the output stage
of the A/B bank.

    python3 studies/reuse/scripts/verdict_output.py --run studies/reuse/results/ab_primary/<n>
    python3 studies/reuse/scripts/verdict_output.py --sniper --run studies/reuse/results/ab_sniper/<n>         (SPEC A §3: freezes r)
    failing inputs, each must make the verdict fail: --swap own random | --swap cross foreign | --shuffle-planted

Bank: <run>/t15/output and <run>/t<nn>/output for every birth checkpoint in the items (stage output, arm set primary, one r). Completeness of the bank as
verdict_heads.py (exit 4, nothing written); a job or split at the model's last layer has no MLP reader, is recorded as skipped by the job, and counts as
not run here. Per read set the job banks, for every reader of every set, a at the marked token in the capture, identity and held forwards, and per context
the total |a_id - a_held| over every MLP neuron above L; every effect is recomputed from these in float64 (reuse_ablate2 job's reader_stats):
    E(S; x) = sum_S |a_id - a_held| / sum_S |a_id|,  share(S; x) = sum_S |a_id - a_held| / total,  a read's effect: the mean over contexts with a_P > 0,
and must equal metrics.json within 1e-6. I_out = E(R(O*); J) / E(R(J); J). The identity gate is recomputed over every npz (per context max over every
reader above L of |a_identity - a_capture| / max |a_capture|, banked per context; the failing input the held forward). The reader capture check is read
from metrics.json. Live = read at that load and not cancelled (E(R(J)) < 2 E(random) or fewer than 3 contexts with a_P > 0).
Bootstrap over neurons, 2,000 draws, seed 0, 95% percentile; the null at birth as verdict_heads.py (verdict2.planted_ref, SPEC2 B1).
  R1o  median I_out at birth vs the two-neuron null at birth: overlap -> refuted; real higher -> not refuted; real lower -> its own outcome.
  R2o  median E(R(O*); J) - E(R_foreign; J) at birth: interval above 0 -> specific.
  R6o  Spearman of I_out with I_MLP (--primary-verdict jobs[].birth_load) over the jobs live at birth under both: interval above 0 -> input and output
       reuse go together; below 0 -> opposite sign; contains 0 -> no sign shown.
Gates: per load known number, completeness, identity, reader capture check; positive control (median own share of the total downstream effect at birth
>= 0.25; failing input the random-matched readers, whose median share must be under 0.25); room (median ceiling I_out at birth - the null's weighted 95th
percentile at birth >= 0.20; failing input the shuffled planted labels); cancel share (under 0.40; failing input own and random swapped in the bank).
--sniper: per r the own-share medians at T_15 (the rule's input) and T_10, the coarse room at T_15, and the freeze rule (smallest r with median own share
>= 0.25 and room >= 0.20).
Exit codes as verdict_heads.py.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402
import verdict2 as V2  # noqa: E402
import verdict_heads as VH  # noqa: E402  (stop, freeze_rule, load_ok and the gate records, shared with SPEC B's verdict)
from verdict import REPO, rel, sha256  # noqa: E402
from infra.pg import unite_stats as US  # noqa: E402

N_BOOT, SEED = V.N_BOOT, V.SEED
FLOOR, ROOM_LINE, CANCEL_MAX = V.FLOOR, US.ROOM_FLOOR, US.CANCEL_MAX
STAGE, CHECK = "output", "reader_check"
FIELDS = ("E_mean", "E_median", "share_mean", "n_pos", "n")
PRED = [  # SPEC A §6, each fragment asserted to be in SPEC_A_output.md
    ("own_share", "Own reader effect at frozen r 0.40 of the total"),
    ("null", "null at birth 0.05"),
    ("ceiling", "ceiling 0.60"),
    ("I_out", "median I_out at birth 0.30 [0.20, 0.40]"),
    ("R1o", "so R1o not refuted"),
    ("R2o", "R2o specific"),
    ("R6o", "R6o positive, Spearman 0.35 [0.15, 0.55]"),
    ("within4", "readers lie within four layers above L for over half the jobs"),
    ("related", "related cases (clusterer's label, descriptive) above unrelated by 0.15")]


def reader_stats(a_before, a_id, a_held, tot_d) -> dict:
    """infra/aws_pg/jobs/reuse_ablate2.reader_stats: the same arithmetic on the banked arrays."""
    a_id, a_held = np.asarray(a_id, np.float64), np.asarray(a_held, np.float64)
    d = np.abs(a_id - a_held).sum(1)
    E, share = d / np.abs(a_id).sum(1), d / np.asarray(tot_d, np.float64)
    pos = np.asarray(a_before) > 0
    nan = float("nan")
    return {"E_mean": float(E[pos].mean()) if pos.any() else nan, "E_median": float(np.median(E[pos])) if pos.any() else nan,
            "share_mean": float(share[pos].mean()) if pos.any() else nan, "n_pos": int(pos.sum()), "n": int(pos.size)}


def rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(x.size)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(rows) -> float:
    if len(rows) < 3:
        return float("nan")
    rx, ry = rank([r["I_out"] for r in rows]), rank([r["I_MLP"] for r in rows])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------------------------------ readers
def read_sets(d, path: str, rec: dict, arms, where: str) -> tuple:
    """Each arm's effects recomputed from the npz and checked against the metrics record; the arm's reader set from the npz."""
    z = np.load(d / path)
    names = list(z["arm"])
    out, sets = {}, {}
    for arm in arms:
        i = names.index(arm)
        k = int((z["set_layer"][i] >= 0).sum())
        st = reader_stats(z["a_before"], z["set_a_id"][i, :, :k], z["set_a_held"][i, :, :k], z["total_abs_delta"])
        for f in FIELDS:
            assert V.close(st[f], rec[arm][f]), (where, arm, f, st[f], rec[arm][f], "npz and metrics.json disagree")
        out[arm], sets[arm] = st, [(int(l), int(n)) for l, n in zip(z["set_layer"][i][:k], z["set_neuron"][i][:k])]
    return out, sets


def read_job(d, jid: str, v: dict, r: int, label) -> dict:
    arms = {x: f"{x}_r{r}" for x in ("own", "cross", "random", "foreign")}
    st, sets = read_sets(d, v["falls_path"], v["reads"], arms.values(), f"{d}:{jid}")
    f = {x: {"mean": st[a]["E_mean"], "share": st[a]["share_mean"], "n_pos": st[a]["n_pos"], "n": st[a]["n"]} for x, a in arms.items()}
    L, own, cross = v["layer"], sets[arms["own"]], sets[arms["cross"]]
    I, s = V.SF.ratio(f["cross"]["mean"], f["own"]["mean"]), len(set(own) & set(cross)) / r
    c = V.cancel(f["own"]["mean"], f["random"]["mean"], f["own"]["n_pos"])
    depth, within4 = float(np.median([l - L for l, _ in own])), float(np.mean([l - L <= 4 for l, _ in own]))
    k = f"r{r}"
    assert V.close(I, v["I"][k]) and V.close(s, v["s"][k]) and c == v["cancel"][k], (d, jid, I, v["I"][k], s, v["s"][k], c, v["cancel"][k])
    assert V.close(f["cross"]["mean"] - f["foreign"]["mean"], v["foreign_contrast"][f"cross_minus_foreign_{k}"]), (d, jid)
    assert V.close(depth, v["depth_median"][k]) and V.close(within4, v["within4_share"][k]), (d, jid, depth, within4)
    assert v.get("label", label) == label, (d, jid, v.get("label"), label)
    return {"job": jid, "pole": v["pole"], "neuron": v["pole"][:-1], "layer": L, "tercile": v["tercile"], "birth": v["birth"], "label": label, "falls": f,
            "I": I, "s": s, "cross_minus_foreign": f["cross"]["mean"] - f["foreign"]["mean"], "cancel": c, "cancelled": c["cancelled"],
            "cancelled_own_random_swapped": V.cancel(f["random"]["mean"], f["own"]["mean"], f["own"]["n_pos"])["cancelled"], "depth": depth, "within4": within4,
            "logit_overlap": v["logit_overlap"], "foreign_pole": v["foreign"]["pole"], "ceiling_split": v.get("ceiling_split"), "falls_path": rel(d / v["falls_path"])}


def swapped(r: dict, swap) -> dict:
    f = dict(r["falls"])
    if swap:
        f[swap[0]], f[swap[1]] = r["falls"][swap[1]], r["falls"][swap[0]]
    n_pos = r["falls"]["own"]["n_pos"]
    cc = V.cancel(f["own"]["mean"], f["random"]["mean"], n_pos)
    return {**r, "falls": f, "I": V.SF.ratio(f["cross"]["mean"], f["own"]["mean"]), "cross_minus_foreign": f["cross"]["mean"] - f["foreign"]["mean"], "cancel": cc,
            "cancelled": cc["cancelled"], "cancelled_own_random_swapped": V.cancel(f["random"]["mean"], f["own"]["mean"], n_pos)["cancelled"]}


def read_ceiling(d, name: str, v: dict, r: int) -> dict:
    st, sets = read_sets(d, v["side2"]["falls_path"], v["side2"]["reads"], (f"own_r{r}", f"cross_r{r}"), f"{d}:{name}")
    I = V.SF.ratio(st[f"cross_r{r}"]["E_mean"], st[f"own_r{r}"]["E_mean"])
    s = len(set(sets[f"own_r{r}"]) & set(sets[f"cross_r{r}"])) / r
    assert V.close(I, v["I_ceil_m"][f"r{r}"]) and V.close(s, v["s_m"][f"r{r}"]), (d, name, I, s)
    return {"split": name, "pole": v["pole"], "neuron": v["pole"][:-1], "I": I, "s": s, "falls_path": rel(d / v["side2"]["falls_path"])}


def read_planted(d, u: str, v: dict, r: int) -> dict:
    lab, ls = read_sets(d, v["labels"]["falls_path"], v["labels"]["reads"], (f"own_r{r}", f"cross_r{r}", f"random_r{r}"), f"{d}:{u}")
    sh, _ = read_sets(d, v["shuffled"]["falls_path"], v["shuffled"]["reads"], (f"own_r{r}", f"cross_r{r}"), f"{d}:{u} shuffled")
    I_full = V.SF.ratio(lab[f"cross_r{r}"]["E_mean"], lab[f"own_r{r}"]["E_mean"])
    I_sh = V.SF.ratio(sh[f"cross_r{r}"]["E_mean"], sh[f"own_r{r}"]["E_mean"])
    assert V.close(I_full, v["labels"]["I_m"][f"r{r}"]) and V.close(I_sh, v["shuffled"]["I_m"][f"r{r}"]), (d, u, r)
    return {"unit": u, "layer": v["layer"], "tercile": US.tercile(v["layer"]), "I_full": I_full, "I_sh": I_sh,
            "s": len(set(ls[f"own_r{r}"]) & set(ls[f"cross_r{r}"])) / r, "artifact": [rel(d / v["labels"]["falls_path"]), rel(d / v["shuffled"]["falls_path"])]}


def identity_recomputed(d) -> dict:
    mx, n, nf, nfo, raw = 0.0, 0, 0, 0, 0.0
    for p in sorted((d / "falls").glob("*.npz")):
        z = np.load(p)
        mx, n = max(mx, float(z["id_max_rel"].max())), n + z["id_max_rel"].size
        nf, nfo = nf + z["held_max_rel"].size, nfo + int((z["held_max_rel"] > V.ID_TOL).sum())
        ok = z["set_layer"][:, None, :] >= 0
        raw = max(raw, float(np.abs(np.where(np.broadcast_to(ok, z["set_a_id"].shape), z["set_a_id"] - z["set_a_cap"], 0)).max()))
    return {"max_rel": mx, "n_contexts": n, "failing_input_n": nf, "failing_input_n_over_tol": nfo, "readers_max_abs_identity_minus_capture": raw}


def read_load(d, step: str, n: int, rs, by_job: dict, labels: dict, birth_load: bool) -> dict:
    p = d / "metrics.json"
    mt = json.loads(p.read_text())
    out = {"step": step, "t": f"T_{n}", "dir": rel(d), "metrics": rel(p), "mt": mt, "rows": {}, "skipped": {}, "ceilings": {}, "planted": {}}
    why = VH.load_ok(mt, CHECK)
    if why:
        return {**out, "ok": False, "why": "; ".join(why)}
    rc = identity_recomputed(d)
    for k in ("n_contexts", "failing_input_n", "failing_input_n_over_tol"):
        assert rc[k] == mt["identity"][k], (p, "identity recomputed from falls/ differs from metrics.json", k, rc[k], mt["identity"][k])
    assert V.close(rc["max_rel"], mt["identity"]["max_rel"]), (p, rc["max_rel"], mt["identity"]["max_rel"])
    out["identity_recomputed"] = rc
    for r in rs:
        rows = {}
        for jid, v in mt["jobs"].items():
            j = by_job[jid]
            assert (v["pole"], v["layer"], v["birth"]) == (j["pole"], j["layer"], j["birth"]) and v["tercile"] == j["tercile"], (p, jid)
            assert not birth_load or j["birth"] == n, (p, jid, "a job read at a birth load is not born there")
            if "skipped" in v:
                assert v["layer"] == mt["n_layers"] - 1, (p, jid, "a job skipped below the last layer")
                out["skipped"][jid] = v["skipped"]
                continue
            rows[jid] = read_job(d, jid, v, r, labels[jid])
            if birth_load:
                assert v["ceiling_split"] == f"{v['pole']}__c{j['ceiling']['c']}" and v["ceiling_split"] in mt["ceiling"], (p, jid)
        out["rows"][r] = rows
        out["ceilings"][r] = {k: read_ceiling(d, k, v, r) for k, v in mt["ceiling"].items() if "skipped" not in v}
        out["planted"][r] = {u: read_planted(d, u, v, r) for u, v in mt["planted"].items() if "skipped" not in v}
        med = {x: float(np.nanmedian([x_["falls"][x]["mean"] for x_ in rows.values()])) for x in ("own", "cross", "random", "foreign")}
        med.update({"own_share": float(np.nanmedian([x["falls"]["own"]["share"] for x in rows.values()])), "I_median": float(np.nanmedian([x["I"] for x in rows.values()])),
                    "s_median": float(np.nanmedian([x["s"] for x in rows.values()])), "n_cancelled": sum(x["cancelled"] for x in rows.values()),
                    "cross_minus_foreign": float(np.nanmedian([x["cross_minus_foreign"] for x in rows.values()]))})
        summ = mt["summary"]["by_r"][f"r{r}"]
        for k, x in med.items():
            assert V.close(x, summ[k]), (p, r, "median over the load's jobs differs from metrics.json summary", k, x, summ[k])
        out.setdefault("medians", {})[r] = med
    return {**out, "ok": True, "why": None}


def load_gates(L: dict) -> dict:
    s, mt = L["step"], L["mt"]
    kn, co, idn, ck = (mt.get(k) for k in ("known_number", "completeness", "identity", CHECK))
    art = [L["metrics"]]
    rc = L["identity_recomputed"]
    return {f"known_number {s}": V2.gate(kn["ratio"], kn["pass"], kn["wrong_ratio"], kn["failing_input_failed"], kn["failing_input"], 0.0, "the bank against itself", art, tol=US.KNOWN_TOL),
            f"completeness {s}": V2.gate(co["median_err_over_pole_max"], co["pass"], co["wrong_layer"], co["failing_input_failed"], "the column from the wrong layer", None,
                                         "no identity input is banked for completeness", art, tol=US.COMPLETE_TOL),
            f"{CHECK} {s}": V2.gate(ck["max_err"], ck["pass"], ck["failing_input_median_err"], ck["failing_input_failed"], ck["failing_input"], None,
                                    "the check compares two computations of one quantity; no identity input exists", art, tol=VH.READER_CHECK_TOL, median_err=ck["median_err"],
                                    n_contexts=ck["n_contexts"], rule=ck["rule"]),
            f"identity {s}": V2.gate(rc["max_rel"], idn["pass"], rc["failing_input_n_over_tol"], idn["failing_input_failed"], f"{idn['failing_input']} (contexts over 1e-3)", None,
                                     "the gate is read on the identity forward itself; its value is the identity value", art + [L["dir"] + "/falls/*.npz"], tol=V.ID_TOL,
                                     n_contexts=rc["n_contexts"], failing_input_n=rc["failing_input_n"], readers_max_abs=rc["readers_max_abs_identity_minus_capture"])}


def check_complete(run, steps, by_job, splits, units, items_sha, setting_sha) -> tuple:
    miss, rs = [], set()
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
            miss.append(f"{rel(p)}: xs is {xs}, not one frozen r")
            continue
        r = xs[0]
        rs.add(r)
        last = mt.get("n_layers", 0) - 1
        arms = {f"{x}_r{r}" for x in ("own", "cross", "random", "foreign")}
        jobs = {x for x, j in by_job.items() if n == 15 or j["birth"] == n}
        got = mt.get("jobs", {})
        miss += [f"{rel(p)}: job {x}" for x in sorted(jobs - set(got))]
        miss += [f"{rel(p)}: job {x} lacks a reader set at r {r} or its npz" for x in sorted(jobs & set(got)) if not ("skipped" in got[x] and by_job[x]["layer"] == last)
                 and (not arms <= set(got[x].get("reads", {})) or not (run / s / STAGE / got[x].get("falls_path", "-")).exists())]
        want_splits = set(splits) if n == 15 else {f"{by_job[x]['pole']}__c{by_job[x]['ceiling']['c']}" for x in jobs}
        cg = mt.get("ceiling", {})
        miss += [f"{rel(p)}: ceiling split {k}" for k in sorted(want_splits - set(cg))]
        miss += [f"{rel(p)}: ceiling split {k} lacks own or cross at r {r}" for k in sorted(want_splits & set(cg))
                 if "skipped" not in cg[k] and not {f"own_r{r}", f"cross_r{r}"} <= set(cg[k].get("side2", {}).get("reads", {}))]
        pg = mt.get("planted", {})
        if n != 15:
            miss += [f"{rel(p)}: planted pair {u}" for u in sorted(set(units) - set(pg))]
            miss += [f"{rel(p)}: planted pair {u} lacks a reader set at r {r}" for u in sorted(set(units) & set(pg)) if "skipped" not in pg[u]
                     and (not {f"own_r{r}", f"cross_r{r}", f"random_r{r}"} <= set(pg[u].get("labels", {}).get("reads", {}))
                          or not {f"own_r{r}", f"cross_r{r}"} <= set(pg[u].get("shuffled", {}).get("reads", {})))]
    if len(rs) > 1:
        miss.append(f"the loads carry different r: {sorted(rs)}")
    return miss, (rs.pop() if len(rs) == 1 else None)


# ------------------------------------------------------------------------------------------ the sniper: freeze r
def sniper(a, items) -> None:
    run = pathlib.Path(a.run)
    swap = tuple(a.swap) if a.swap else None
    assert swap in (None, ("own", "random"), ("random", "own")), f"--sniper takes --swap own random or --shuffle-planted, not {swap}"
    mode = "swap_own_random" if swap else "shuffle_planted" if a.shuffle_planted else None
    out = pathlib.Path(a.out) / (f"failing_input_{mode}" if mode else "")
    by_job = {j["job"]: j for j in items["jobs"]}
    labels = {x: None for x in by_job}
    miss = [rel(run / s / STAGE / "metrics.json") for s in ("t15", "t10") if not (run / s / STAGE / "metrics.json").exists()]
    if miss:
        VH.stop(miss, "OUTPUT_SNIPER_BANK_INCOMPLETE: the sniper bank lacks a load; nothing is computed or written.")
    rs = json.loads((run / "t15" / STAGE / "metrics.json").read_text())["xs"]
    loads = {s: read_load(run / s / STAGE, s, n, rs, by_job, labels, False) for s, n in (("t15", 15), ("t10", 10))}
    gates = {}
    for s in loads:
        assert loads[s]["ok"], (s, loads[s]["why"])
        gates.update(load_gates(loads[s]))
    med = {}
    for s in loads:
        med[s] = {}
        for r in rs:
            rows = [swapped(x, swap) for x in loads[s]["rows"][r].values()]
            med[s][r] = {**{x: float(np.nanmedian([q["falls"][x]["mean"] for q in rows])) for x in ("own", "cross", "random", "foreign")},
                         "own_share": float(np.nanmedian([q["falls"]["own"]["share"] for q in rows])), "I": float(np.nanmedian([q["I"] for q in rows])), "n_jobs": len(rows)}
    L15 = loads["t15"]
    room, room_sh, refs = {}, {}, {}
    for r in rs:
        ce = np.array([c["I"] for c in L15["ceilings"][r].values()], float)
        pl = np.array([p["I_full"] for p in L15["planted"][r].values()], float)
        sh = np.array([p["I_sh"] for p in L15["planted"][r].values()], float)
        assert ce.size and pl.size, "the sniper's T_15 load holds no readable ceiling split or planted pair"
        room_sh[r] = float(np.median(ce) - np.percentile(sh, 95))
        room[r] = room_sh[r] if a.shuffle_planted else float(np.median(ce) - np.percentile(pl, 95))
        refs[r] = {"ceiling_I": ce.tolist(), "planted_I": pl.tolist(), "planted_I_shuffled": sh.tolist(), "ceiling_median": float(np.median(ce)), "planted_p95": float(np.percentile(pl, 95))}
    fr = VH.freeze_rule(rs, {r: med["t15"][r]["own_share"] for r in rs}, room, "r")
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": sha256(a.items), "failing_input_mode": mode}, "gates": gates,
           "medians": {s: {str(r): v for r, v in m.items()} for s, m in med.items()}, "room": {str(r): room[r] for r in rs}, "room_shuffled": {str(r): room_sh[r] for r in rs},
           "references_T15": {str(r): v for r, v in refs.items()}, "skipped_jobs": {s: loads[s]["skipped"] for s in loads}, "freeze_rule": fr,
           "artifact": [L15["metrics"], loads["t10"]["metrics"], L15["dir"] + "/falls/*.npz", loads["t10"]["dir"] + "/falls/*.npz"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "sniper_output.json").write_text(json.dumps(res, indent=1, default=float))
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])} -> {'pass' if g['ok'] else 'FAIL'}")
    for r in rs:
        m15, m10 = med["t15"][r], med["t10"][r]
        print(f"SNIPER r {r}: T_15 own share {m15['own_share']:.3f}, E own {m15['own']:.3f} cross {m15['cross']:.3f} random {m15['random']:.3f} foreign {m15['foreign']:.3f} "
              f"I {m15['I']:.3f} ({m15['n_jobs']} jobs); T_10 own share {m10['own_share']:.3f} I {m10['I']:.3f}; room at T_15 {room[r]:.3f} (ceiling median "
              f"{refs[r]['ceiling_median']:.3f} over {len(refs[r]['ceiling_I'])}, planted p95 {refs[r]['planted_p95']:.3f} over {len(refs[r]['planted_I'])}; shuffled room {room_sh[r]:.3f})")
    print(f"FREEZE r: {fr['why']} -> {fr['choice']}; jobs skipped (no MLP layer above L): {sorted(loads['t15']['skipped'])}")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        if fr["choice"] is None:
            print(f"FAILING_INPUT {mode}: no r qualifies, as it must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: r {fr['choice']} still qualifies; the freeze rule cannot fail on this input, broken")
        sys.exit(3)
    if failed or fr["choice"] is None:
        print("OUTPUT_SNIPER_FAILED:", ", ".join(failed) or "no r qualifies")
        sys.exit(1)
    print("OUTPUT_SNIPER_OK", rel(out / "sniper_output.json"))


# ------------------------------------------------------------------------------------------ the verdict
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="<dir>/t15/output and <dir>/t<nn>/output (sniper: t15 and t10)")
    ap.add_argument("--items", default=None, help="default primary_items.json (sniper_items.json with --sniper)")
    ap.add_argument("--setting", default=str(REPO / "studies/reuse/inputs/setting_items.json"))
    ap.add_argument("--primary-verdict", default=str(REPO / "studies/reuse/results/primary/verdict.json"), help="I_MLP per job (jobs[].birth_load)")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC_A_output.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/output"))
    ap.add_argument("--sniper", action="store_true")
    ap.add_argument("--swap", nargs=2, default=None, metavar=("ARM", "ARM"))
    ap.add_argument("--shuffle-planted", action="store_true")
    return ap


def main():
    a = parser().parse_args()
    a.items = a.items or str(REPO / ("studies/reuse/inputs/sniper_items.json" if a.sniper else "studies/reuse/inputs/primary_items.json"))
    swap = tuple(a.swap) if a.swap else None
    assert swap is None or set(swap) in ({"own", "random"}, {"cross", "foreign"}), f"--swap takes own random or cross foreign, not {swap}"
    assert not (swap and a.shuffle_planted), "one failing input at a time"
    items = json.loads(pathlib.Path(a.items).read_text())
    spec = pathlib.Path(a.spec).read_text()
    for _, frag in PRED:
        assert frag in spec, ("SPEC A §6 fragment not found verbatim", frag)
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
    miss, r = check_complete(run, steps, by_job, splits, units, items_sha, setting_sha)
    if miss:
        VH.stop(miss, "OUTPUT_BANK_INCOMPLETE: the output bank lacks what SPEC A §3 names; nothing is computed or written.")
    pv = json.loads(pathlib.Path(a.primary_verdict).read_text())
    mlp = {j["job"]: j["birth_load"] for j in pv["jobs"] if j["birth_load"] is not None}

    loads = {s: read_load(run / s / STAGE, s, n, (r,), by_job, labels, s != "t15") for s, n in steps}
    B = {x: swapped(q, swap) for s, _ in steps[1:] if loads[s]["ok"] for x, q in loads[s]["rows"][r].items()}
    T = {x: swapped(q, swap) for x, q in loads["t15"]["rows"][r].items()} if loads["t15"]["ok"] else {}
    skipped_b = {x: w for s, _ in steps[1:] if loads[s]["ok"] for x, w in loads[s]["skipped"].items()}
    for x in set(B) & set(T):
        assert B[x]["foreign_pole"] == T[x]["foreign_pole"], (x, "the birth load and T_15 read other foreign poles")
    run_b = [B[x] for x in by_job if x in B]
    live_b = [q for q in run_b if not q["cancelled"]]
    live_t = [T[x] for x in by_job if x in T and not T[x]["cancelled"]]
    both = [{"job": x, "neuron": B[x]["neuron"], "d": T[x]["I"] - B[x]["I"]} for x in by_job if x in B and not B[x]["cancelled"] and x in T and not T[x]["cancelled"]]
    for q in live_b + live_t:
        assert np.isfinite(q["I"]), (q["job"], "a live job with a non-finite I_out")
    ceils_b = [{**c, "step": s} for s, _ in steps[1:] if loads[s]["ok"] for c in loads[s]["ceilings"][r].values()]
    ceils_t = loads["t15"]["ceilings"][r] if loads["t15"]["ok"] else {}
    birth_art = [loads[s]["metrics"] for s, _ in steps[1:]] + [loads[s]["dir"] + "/falls/*.npz" for s, _ in steps[1:]]
    all_art = [loads[s]["metrics"] for s, _ in steps] + [loads[s]["dir"] + "/falls/*.npz" for s, _ in steps]
    ceil_art = [loads[s]["dir"] + "/falls/*_ceiling_side2.npz" for s, _ in steps[1:]]
    w_load = {s: sum(1 for q in live_b if q["birth"] == n) for s, n in steps[1:]}
    not_run = {s: {"why": loads[s]["why"], "n_jobs": sum(j["birth"] == n for j in by_job.values())} for s, n in steps[1:] if not loads[s]["ok"]}

    pairs = {}
    for s, _ in steps[1:]:
        if not loads[s]["ok"]:
            continue
        for u, p in loads[s]["planted"][r].items():
            q = pairs.setdefault(u, {"tercile": p["tercile"], "layer": p["layer"], "I_full": {}, "I_sh": {}})
            q["I_full"][s], q["I_sh"][s] = p["I_full"], p["I_sh"]
    pl_art = [loads[s]["metrics"] for s, _ in steps[1:]] + [loads[s]["dir"] + "/falls/*__planted*.npz" for s, _ in steps[1:]]
    wl = {s: w for s, w in w_load.items() if loads[s]["ok"]}
    pl_lab, pl_sh = V2.planted_ref(pairs, wl, w_ter, "I_full", pl_art), V2.planted_ref(pairs, wl, w_ter, "I_sh", pl_art)
    pl = pl_sh if a.shuffle_planted else pl_lab
    ceil_I = np.array([c["I"] for c in ceils_b if np.isfinite(c["I"])])
    ceil_med = float(np.median(ceil_I))
    room, room_fail = ceil_med - pl["p95"], ceil_med - pl_sh["p95"]

    gates = {}
    for s, _ in steps:
        if loads[s]["ok"]:
            gates.update(load_gates(loads[s]))
        else:
            gates[f"load {s}"] = V2.gate(None, False, None, True, "-", None, loads[s]["why"], [loads[s]["metrics"]])
    own_b = float(np.median([q["falls"]["own"]["share"] for q in run_b]))
    rnd_b = float(np.median([q["falls"]["random"]["share"] for q in run_b]))
    gates["positive_control"] = V2.gate(own_b, own_b >= FLOOR, rnd_b, rnd_b < FLOOR, "random-matched readers in place of own: median share at birth must be under 0.25",
                                        0.0, "the identity forward against itself moves no reader", birth_art, floor=FLOOR, n_jobs=len(run_b), r=r,
                                        rule="median over jobs read at birth of the own readers' share of the total downstream effect >= 0.25")
    gates["room"] = V2.gate(room, room >= ROOM_LINE, room_fail, room_fail < ROOM_LINE, "planted side labels shuffled within pair at the same loads (own and cross)", None,
                            "the identity forward moves no reader, so I_out is 0/0", pl_art + ceil_art, line=ROOM_LINE, ceiling_median_birth=ceil_med,
                            n_ceiling_reads=int(ceil_I.size), planted_p95=pl["p95"], planted_used=pl["key"])
    sh_c = sum(q["cancelled"] for q in run_b) / len(run_b)
    sh_f = sum(q["cancelled_own_random_swapped"] for q in run_b) / len(run_b)
    gates["cancel_share"] = V2.gate(sh_c, sh_c < CANCEL_MAX, sh_f, sh_f >= CANCEL_MAX, "own and random reader sets swapped in the bank", None,
                                    "the cancel rule compares the own and random sets", birth_art, line=CANCEL_MAX, n_cancelled=len(run_b) - len(live_b), n_jobs=len(run_b))

    r1 = V.boot(live_b, V.med_of("I"), birth_art)
    c1 = V.vs_planted(r1, pl)
    r1.update({"planted_birth": {k: pl[k] for k in ("value", "lo", "hi", "p95")}, "comparison": c1})
    r1["verdict"] = ("cannot be read: interval undefined" if c1["overlap"] is None else "refuted: the interval overlaps the null's" if c1["overlap"]
                     else "not refuted: no overlap and real I_out is higher" if c1["side"] == "real T higher" else "lower than the null: its own outcome")
    r2 = V.boot(live_b, V.med_of("cross_minus_foreign"), birth_art)
    r2["verdict"] = ("cannot be read: interval undefined" if not V.readable(r2) else "specific: the interval is above 0" if r2["lo"] > 0 else "not specific: the interval is not above 0")
    p6 = [{"job": q["job"], "neuron": q["neuron"], "I_out": q["I"], "I_MLP": mlp[q["job"]]["I"]} for q in live_b if q["job"] in mlp and not mlp[q["job"]]["cancelled"]]
    r6 = V.boot(p6, spearman, birth_art + [rel(a.primary_verdict)])
    r6["verdict"] = ("cannot be read: interval undefined" if not V.readable(r6) else "input and output reuse go together: the interval is above 0" if r6["lo"] > 0
                     else "opposite sign: the interval is below 0" if r6["hi"] < 0 else "no sign shown: the interval contains 0")
    rules = {"R1o": r1, "R2o": r2, "R6o": r6}

    c3 = []
    for c in ceils_b:
        ct = ceils_t.get(c["split"])
        if ct is not None and np.isfinite(ct["I"]) and np.isfinite(c["I"]):
            c3.append({"split": c["split"], "step": c["step"], "neuron": c["neuron"], "d": ct["I"] - c["I"]})

    def rel_minus_unrel(rows):
        x, y = [q["I"] for q in rows if q["label"] == "related"], [q["I"] for q in rows if q["label"] == "unrelated"]
        return float(np.median(x) - np.median(y)) if x and y else float("nan")
    t15b = V.boot(live_t, V.med_of("I"), [loads["t15"]["metrics"]])
    rep = {"I_out_T15": {**t15b, "comparison_with_birth_null": V.vs_planted(t15b, pl)}, "rise_jobs": V.boot(both, V.med_of("d"), all_art),
           "rise_ceiling": V.boot(c3, V.med_of("d"), all_art),
           "rise_jobs_minus_ceiling": V2.joint_rise(both, c3, all_art) if both and c3 else {"value": None, "reason": "no job live at both or no paired ceiling read"},
           "s_readers": V.boot(live_b, V.med_of("s"), birth_art), "depth": {"median_layer_gap": float(np.median([q["depth"] for q in live_b])),
                                                                         "jobs_median_gap_within_4": int(sum(q["depth"] <= 4 for q in live_b)), "n_jobs": len(live_b),
                                                                         "fraction": float(np.mean([q["depth"] <= 4 for q in live_b])), "artifact": birth_art},
           "logit_readers": {"median_overlap_top50_J_vs_O": float(np.median([q["logit_overlap"] for q in live_b])), "n_jobs": len(live_b),
                             "note": "one neuron's direct logit direction does not depend on the context; the top 50 differ between J and O* only when the sign of the summed write differs",
                             "artifact": [loads[s]["metrics"] for s, _ in steps[1:]]},
           "related_minus_unrelated": {**V.boot(live_b, rel_minus_unrel, birth_art), "note": "labels are the clusterer's (descriptive only)"},
           "absolute_effects_birth": {x: V.quart([q["falls"][x]["mean"] for q in run_b]) for x in ("own", "cross", "random", "foreign")},
           "shares_birth": {x: V.quart([q["falls"][x]["share"] for q in run_b]) for x in ("own", "cross", "random", "foreign")},
           "planted_birth": {k: v for k, v in pl_lab.items() if k != "draws"}, "planted_birth_shuffled": {k: v for k, v in pl_sh.items() if k != "draws"},
           "ceiling_birth": V.boot([c for c in ceils_b if np.isfinite(c["I"])], V.med_of("I"), ceil_art), "R6o_pairs": p6, "skipped_at_birth": skipped_b}

    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"

    def outcome(k):
        if k == "own_share":
            return f"{own_b:.3f} (median own share at birth over {len(run_b)} jobs, r {r})", "point only: no range registered"
        if k == "null":
            return f"{pl_lab['value']:.3f} [{pl_lab['lo']:.3f}, {pl_lab['hi']:.3f}]", "point only: no range registered"
        if k == "ceiling":
            return f"{ceil_med:.3f} over {ceil_I.size} reads", "point only: no range registered"
        if k == "I_out":
            return iv(r1), "landed" if r1["value"] is not None and 0.20 <= r1["value"] <= 0.40 else "refuted"
        if k == "R1o":
            return r1["verdict"], "landed" if r1["verdict"].startswith("not refuted") else "refuted"
        if k == "R2o":
            return f"{iv(r2)}: {r2['verdict']}", "landed" if r2["verdict"].startswith("specific") else "refuted"
        if k == "R6o":
            ok = V.readable(r6) and r6["lo"] > 0 and 0.15 <= r6["value"] <= 0.55
            return f"Spearman {iv(r6)} on {r6['n_rows']} jobs", "landed" if ok else "refuted"
        if k == "within4":
            x = rep["depth"]
            return f"{x['jobs_median_gap_within_4']} of {x['n_jobs']} live jobs ({x['fraction']:.3f})", "landed" if x["fraction"] > 0.5 else "refuted"
        if k == "related":
            return iv(rep["related_minus_unrelated"]), "point only: no range registered"
    preds = [{"key": k, "predicted": frag, "observed": outcome(k)[0], "outcome": outcome(k)[1]} for k, frag in PRED]

    count = {"n_jobs": N, "read_at_birth": len(run_b), "skipped_at_birth": len(skipped_b), "not_run": N - len(run_b), "not_run_by_load": not_run,
             "cancelled_at_birth": len(run_b) - len(live_b), "live_at_birth": len(live_b), "live_at_birth_by_load": w_load, "live_at_T15": len(live_t),
             "live_at_both": len(both), "live_under_both_instruments": len(p6), "ceiling_reads_at_birth": len(ceils_b), "ceiling_splits_T15": len(ceils_t),
             "planted_pairs_read": len(pairs), "planted_pairs": len(units), "r": r, "artifact": [loads[s]["metrics"] for s, _ in steps]}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": items_sha, "setting": rel(a.setting), "setting_sha256": setting_sha,
                      "primary_verdict": rel(a.primary_verdict), "spec": rel(a.spec), "r": r, "n_boot": N_BOOT, "seed": SEED, "failing_input_mode": mode,
                      "pg_git_sha": {s: loads[s]["mt"].get("pg_git_sha") for s, _ in steps}},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds, "pairs": pairs,
           "jobs": [{"job": x, "label": labels[x], "birth": by_job[x]["birth"], "birth_load": B.get(x), "T15": T.get(x)} for x in by_job], "ceilings_at_birth": ceils_b}
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_output.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "GRID_output.md").write_text(grid(res, rel(out / "verdict_output.json")))
    g4 = lambda x: "null" if x is None else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])}"
              f"{'' if g['identity']['value'] is not None else ' (' + g['identity']['reason'] + ')'} -> {'pass' if g['ok'] else 'FAIL'}"
              f"{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"RULE R1o: median I_out at birth {iv(r1)} on {r1['n_rows']} live jobs vs null at birth {f3(pl['value'])} [{f3(pl['lo'])}, {f3(pl['hi'])}] (p95 {pl['p95']:.3f}) -> {r1['verdict']}")
    print(f"RULE R2o: median E(R(O*)) - E(R_foreign) at birth {iv(r2)} -> {r2['verdict']}")
    print(f"RULE R6o: Spearman I_out vs I_MLP {iv(r6)} on {r6['n_rows']} jobs live under both -> {r6['verdict']}")
    print(f"REPORTED: I_out at T_15 {iv(t15b)}; reader overlap s {iv(rep['s_readers'])}; median layer gap of R(J) {rep['depth']['median_layer_gap']:.3f}; "
          f"logit top-50 overlap J vs O* median {rep['logit_readers']['median_overlap_top50_J_vs_O']:.3f}")
    for p in preds:
        print(f"PREDICTION {p['predicted']} | observed {p['observed']} -> {p['outcome']}")
    failed = [n for n, g in gates.items() if not g["ok"]]
    if mode:
        target = {"swap_own_random": [("gate positive_control failed", not gates["positive_control"]["ok"]), ("gate cancel_share failed", not gates["cancel_share"]["ok"])],
                  "shuffle_planted": [("gate room failed", not gates["room"]["ok"])],
                  "swap_cross_foreign": [("rule R2o read not specific", r2["verdict"].startswith("not specific"))]}[mode]
        if all(hit for _, hit in target):
            print(f"FAILING_INPUT {mode}: {', '.join(n for n, _ in target)}, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, hit in target if not hit)}; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_OUTPUT_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_OUTPUT_OK", rel(out / "verdict_output.json"))


def count_line(c: dict) -> str:
    nr = "; ".join(f"{s}: {v['n_jobs']} jobs, {v['why']}" for s, v in c["not_run_by_load"].items())
    return (f"Jobs over {c['n_jobs']}: read at birth {c['read_at_birth']}, skipped at birth (no MLP layer above L) {c['skipped_at_birth']}, not run {c['not_run']}"
            f"{' (' + nr + ')' if nr else ''}, cancelled at birth {c['cancelled_at_birth']}, live at birth {c['live_at_birth']} (by load {c['live_at_birth_by_load']}), "
            f"live at T_15 {c['live_at_T15']}, live at both {c['live_at_both']}, live under both instruments {c['live_under_both_instruments']}; ceiling reads at birth "
            f"{c['ceiling_reads_at_birth']}, splits at T_15 {c['ceiling_splits_T15']}; planted pairs read {c['planted_pairs_read']} of {c['planted_pairs']}; r {c['r']}.")


def grid(res: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    R, mode = res["rules"], res["inputs"]["failing_input_mode"]
    L = [count_line(res["count"]), "", f"# SPEC A verdict: the output side{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; the null's "
         f"over pairs within tercile, birth loads weighted by their live-job count. r {res['inputs']['r']}, direct reader ranking, P held at its background mean.", "",
         "| SPEC A §6 prediction | observed | outcome |", "|---|---|---|"]
    L += [f"| {p['predicted']} | {p['observed']} | {p['outcome']} |" for p in res["predictions"]]
    L += ["", "| rule | observed | verdict |", "|---|---|---|",
          f"| R1o | median I_out at birth {iv(R['R1o'])} on {R['R1o']['n_rows']} live jobs against the null at birth {iv(R['R1o']['planted_birth'])} | {R['R1o']['verdict']} |",
          f"| R2o | median E(R(O*); J) − E(R_foreign; J) {iv(R['R2o'])} | {R['R2o']['verdict']} |",
          f"| R6o | Spearman I_out vs I_MLP {iv(R['R6o'])} on {R['R6o']['n_rows']} jobs | {R['R6o']['verdict']} |", "",
          "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    L += [f"| {n} | {g['value']} | {g['failing_input']['input']}: {g['failing_input']['value']} | {g['identity']['value']} | {'pass' if g['ok'] else 'FAIL'} |" for n, g in res["gates"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
